# Adjoint Budget

面向计算图的 CPU 反向自动微分执行器。输入是命名节点 DAG 和 Python 浮点向量。`Program` 编译输出可达的子图，`Executor` 按激活限制运行，并可只返回选定输入的梯度。对分叉图中重复使用的分支，反传汇总每条路径的贡献。

`Executor.differentiate_batch` 在一批里接收多项损失请求（每项含损失节点、初始梯度与关心的输入），共享前向分支只算一次，并在一次反传中为所有请求求导。结果按提交顺序返回，数值与逐项独立求导一致，无关输入得到零梯度。整批可设前向、求导与中间梯度空间额度，运行后报告实际用量与中间梯度峰值；额度不足时整批失败。原有 `Executor.differentiate` 保持不变。

```python
from adjbudget import Executor, LossRequest, BatchLimits

batch = executor.differentiate_batch(feed, [
    LossRequest('loss_a', wrt=('x',)),
    LossRequest('loss_b', seed=(2.0,), wrt=('x', 'b')),
], limits=BatchLimits(forward=100, reverse=50, gradient=64))
batch[0].value, batch[0].gradients['x']   # 按提交顺序
batch.usage                               # 前向/求导/中间梯度/激活实际用量
```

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
| 批量损失与整批额度 | `python3 -B -m examples.forked_gradient batched` | 合批结果与逐项一致，前向 6 次，额度不足整批失败 |

[生产模块和维护边界](PROJECT_SPEC.md)
