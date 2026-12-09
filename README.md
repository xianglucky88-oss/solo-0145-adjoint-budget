# Adjoint Budget

面向计算图的 CPU 反向自动微分执行器。输入是命名节点 DAG 和 Python 浮点向量。`Program` 编译输出可达的子图，`Executor` 按激活限制运行，并可只返回选定输入的梯度。对分叉图中重复使用的分支，反传汇总每条路径的贡献。

## 在 Linux 上运行

依赖 Python 3.11.2 的标准库。在仓库根目录编译并运行第一个示例。

```sh
python3 -m compileall -q adjbudget examples
python3 -B -m examples.forked_gradient fork
```

| 场景 | 命令 | 核对结果 |
| --- | --- | --- |
| 分支共享与紧预算 | `python3 -B -m examples.forked_gradient fork` | (9, 1, 9) 梯度保持一致，峰值从 19 个单元降至 12 个，有一次重算 |
| 跨算子的归一化梯度 | `python3 -B -m examples.forked_gradient normalized` | 极端输入的 softmax 输出与仿射层梯度符合手算 |
| 深图编译与迭代反传 | `python3 -B -m examples.forked_gradient deep` | 1200 层链的导数为 1，执行峰值为 2 个单元 |

## 分片双向对比损失

新增 `adjbudget.contrastive`，在不把整批编码或完整 N×N 分数矩阵集中到一个端点的前提下，组合各工作端的单次 `Executor.evaluate` / `Executor.differentiate`：

- 按稳定的 `pair_id` 全局对齐查询与候选；重复、缺失或无法唯一配对时抛出 `PairingError`，且不开始训练调用。
- 分数为 `<q_i, c_j> / temperature`；两个方向均以对侧全部有效记录为 softmax 参照，损失为两个方向等权均值（等价于 2N 个方向项等权）。需要两个方向均值直接相加时可传 `direction_reduction="sum"`，梯度尺度会同步调整。
- 分数块流式计算，两遍块扫描得到稳定 LSE 与编码输出余切；查询余切块完成后立即回送属主端，候选原始贡献只在属主端累加。
- 汇总所有记录对共享命名图输入的梯度，并把每条有效记录的输入梯度放入 `ContrastiveResult.worker_gradients[worker_id][side][pair_id]`。
- 分片、顺序、填充位置和块大小只改变调度，不改变规范化顺序与数学结果。

运行端到端核对（含与全批量 oracle、逐记录 VJP、属主投递和配对失败的对照）：

```sh
python3 -B -m examples.distributed_contrastive
python3 -B -m unittest discover -s tests -v
```

最小调用形态：

```python
from adjbudget import Executor, Program, TensorNode, WorkerShard, PairInput, contrastive_batch

program = Program.compile(nodes, "encoder_output")
workers = [
    WorkerShard("worker-a", Executor(program), pairs=[
        PairInput("pair-1", query_vector_a, candidate_vector_a),
        PairInput("padding", zero_vector, zero_vector, valid=False),
    ], budget=128),
    # 其他工作端……
]
result = contrastive_batch(
    workers,
    temperature=0.07,
    parameters={"shared_parameter": parameter_values},
    record_input="record",
    block_size=16,
)
loss = result.loss
shared_grads = result.parameter_gradients
local_input_grads = result.worker_gradients["worker-a"]
```

[生产模块和维护边界](PROJECT_SPEC.md)
