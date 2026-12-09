# 分布式图分区训练（Distributed Graph-Partitioned Training）

`adjbudget.distributed` 在既有单进程反向自动微分（`Program` / `Executor` /
`ActivationLimit`）之上，提供“一张计算图拆给多个工作端”的整批训练能力。
每个工作端只持有本端托管的节点片段、算子规则子集与参数；跨端中间值与余切
以显式消息在端口间传递，同一个中间值可以广播给多个下游端。

## 交付结果

一次 `DistributedTrainer.run(batch, parameter_version=...)` 返回
`DistributedResult`：

| 字段 | 含义 |
| --- | --- |
| `loss` / `mean_loss` | 有效样本的平均损失 `Σ L_s / V`（填充行不计） |
| `loss_sum` / `valid_count` / `padding_count` | 损失和、有效行数、填充行数 |
| `parameter_gradients` | 命名共享参数的梯度，按有效样本数平均 |
| `input_gradients` | `{sample_id: {input_name: 每样本梯度}}`，样本自身损失的梯度 |
| `gradients_by_worker` / `input_gradients_by_worker` | 按 `Sample.origin` 把每个样本的输入梯度交回其原始工作端的分桶 |
| `worker_work` | 每个工作端本次批次的 `Work`（算子数、淘汰、重算、峰值单元、余切峰值） |
| `messages` | 跨端正/反向消息记录与计数（`MessageReport.records`） |
| `microbatch_count` / `parameter_version` | 微批组数与本批使用的参数版本 |

## 最小示例

```python
from adjbudget import (
    TensorNode as N, Batch, Sample, DistributedTrainer,
)

nodes = (
    N('x', 'input', args=(3,)),      # 逐样本数据输入
    N('b', 'input', args=(3,)),      # 命名共享参数
    N('base', 'add', ('x', 'b')),
    N('clip', 'relu', ('base',)),
    N('squares', 'mul', ('clip', 'clip')),
    N('tail', 'gather', ('squares',), (0, 0, 2)),
    N('combined', 'concat', ('tail', 'base')),
    N('loss', 'sum', ('combined',)),  # 标量损失输出（width=1）
)

# 节点 -> 工作端的放置表；必须覆盖编译后可达的全部节点（含叶子）。
placement = {
    'x': 'w0', 'b': 'w0', 'base': 'w0',
    'clip': 'w1', 'squares': 'w1',
    'tail': 'w2', 'combined': 'w2', 'loss': 'w2',
}

batch = Batch([
    Sample(id='s0', origin='w1', inputs={'x': (1.0, -2.0, 3.0)}),
    Sample(id='s1', origin='w0', inputs={'x': (0.5, 1.5, -1.0)}),
])

trainer = DistributedTrainer(
    nodes, 'loss', placement,
    parameter_names=('b',),                 # 哪些 input 叶子是共享参数
    worker_budgets={'w0': 12, 'w1': 12, 'w2': 12},  # 每端独立激活额度（逻辑浮点单元）
)
result = trainer.run(batch, parameters={'b': (1.0, 0.0, 1.0)},
                     microbatch_size=1)     # 任意微批切分，结果不变

print(result.loss)                                  # 有效样本平均损失
print(result.parameter_gradients['b'])              # 共享参数平均梯度
print(result.input_gradients['s0']['x'])            # s0 的逐样本输入梯度
print(result.gradient_at_worker('w1', 's0', 'x'))   # 已交回 s0 原始所在端 w1
```

也可以用填充矩阵构造批次（`mask=False` 的行即填充行，内容被忽略）：

```python
batch = Batch.from_rows(
    {'x': [(1, -2, 3), (0, 0, 0), (9, 9, 9)]},
    origins=['w0', 'w1', 'w0'],
    mask=[True, False, False],
    ids=['r0', 'pad1', 'pad2'],
)
```

参数版本用 `ParameterVersion` / `ParameterStore` 表达；同一次 `run` 的所有
微批共用同一个快照，优化器更新后再取新版本：

```python
from adjbudget import ParameterStore
store = ParameterStore({'b': (1.0, 0.0, 1.0)}, version=0)
result = trainer.run(batch, parameter_version=store.snapshot(), microbatch_size=2)
store.update({'b': (0.9, 0.1, 1.1)}, version=1)   # 下一批才生效
```

一次性入口：

```python
from adjbudget import run_distributed
result = run_distributed(nodes, 'loss', batch, placement,
                          parameter_names=('b',), parameters={'b': ...},
                          microbatch_size=2)
```

## 语义保证

1. **与整图一致**。分区前向/反传与单进程 `Executor` 走同一套算子规则、
   同一套局部 VJP、同一套共享节点余切累加；`reference_batch(...)` 用持有完整
   图的 `Executor` 逐有效样本计算黄金结果。测试覆盖任意放置（含每节点一端、
   单端）、任意微批大小与显式分组、重复父节点、填充行、1200 层链三段切分。
2. **拆分/微批无关**。聚合按批次规范顺序进行（损失与参数梯度用 `fsum`），
   微批只决定调度分组；`microbatch_size` 或 `groups` 的任何划分都得到相同
   结果（测试要求误差 ≤ 1e-10，多数情形逐位相同）。
3. **填充行不计入**。`valid=False` / mask 为 False 的行不做前向、反传、
   消息与聚合；平均分母是有效样本数。整批无有效样本时抛 `ValueError`。
4. **参数版本一致**。一次 `run` 内所有样本/微批使用同一 `ParameterVersion`
   快照；参数按 `placement` 推送到各自属主工作端，工作端无法接收未托管参数
   （`PermissionError`）。
5. **输入梯度原路返回**。数据输入节点的梯度在其托管端算出后，按
   `Sample.origin` 路由到样本原始工作端的 `Worker.input_gradient_inbox`，
   并出现在 `result.gradients_by_worker`。
6. **端间隔离与额度**。每个 `Worker` 的局部 `Program` 只含本端节点与
   `@port:<全局节点>` 端口叶子，规则注册表只含本端算子；每个样本在本端使用
   独立 `Interpreter` + `Retention` 计划 + `Workspace`，
   `Work.peak_activation_cells` 保证不超过该端 `worker_budgets`；额度小于
   片段必需激活时抛 `ActivationLimit` 且消息点名具体节点。端口收到的跨端
   向量属于边界输入，按项目既有计量约定不计入激活额度（与 fed inputs 同
   类），其流量在 `result.messages` 中单独统计。

## 新增算子

`adjbudget.linear` 提供三父节点扁平矩阵线性层
`y = W @ x + b`（父节点顺序 `(features, weight[row-major, 长度 in*out], bias)`，
均为命名 input 叶子），其 VJP 同时返回对 `x`、`W`、`b` 的梯度，适合把矩阵
参数作为“命名共享参数”放在指定工作端。方向梯度已经中心差分验证
（误差 < 1e-6）。

## 验证命令

```sh
python3 -B -m examples.distributed_training            # 四个场景，JSON 输出+断言
python3 -B -m examples.distributed_training fork      # 分叉图：(9,1,9)、扇出、遍历拆分/微批
python3 -B -m examples.distributed_training padding  # 填充行排除
python3 -B -m examples.distributed_training budget   # 每端额度、超限点名节点
python3 -B -m examples.distributed_training mlp       # linear 参数网络 + 有限差分
python3 -B tests/test_distributed.py                 # 12 项契约测试（无需 pytest）
python3 -m pytest tests/test_distributed.py           # 若环境装有 pytest
```

原有三个工作流保持不变：

```sh
python3 -B -m examples.forked_gradient fork
python3 -B -m examples.forked_gradient normalized
python3 -B -m examples.forked_gradient deep
```
