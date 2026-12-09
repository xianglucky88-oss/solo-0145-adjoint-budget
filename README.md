# Adjoint Budget

面向计算图的 CPU 反向自动微分执行器。输入是命名节点 DAG 和 Python 浮点向量。`Program` 编译输出可达的子图，`Executor` 按激活限制运行，并可只返回选定输入的梯度。对分叉图中重复使用的分支，反传汇总每条路径的贡献。

除单进程执行器外，`adjbudget.distributed` 提供**多工作端图分区训练**：把一张图按节点放置表拆给多个工作端，跨端中间值与余切以端口消息传递（同一中间值可扇出到多端），在各端独立的激活额度下完成整批前向/反传，返回有效样本平均损失、命名共享参数梯度和逐样本输入梯度，并把输入梯度交回样本原始所在工作端。填充行不计入，整批共用同一参数版本，任意拆分位置与微批切分都与完整图结果一致。详见 [DISTRIBUTED.md](DISTRIBUTED.md)。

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
| 分布式分区训练（分叉图） | `python3 -B -m examples.distributed_training fork` | 三端拆分 + 多种微批切分与整图逐位一致；`base` 扇出到两端；(9,1,9) 手算核对 |
| 分布式填充行 | `python3 -B -m examples.distributed_training padding` | 2 个填充行被排除，平均损失/参数梯度与仅 4 个有效样本相同 |
| 分布式每端激活额度 | `python3 -B -m examples.distributed_training budget` | 各端峰值不超过片段下界额度；超限时报告节点 `combined` |
| 分布式矩阵参数网络 | `python3 -B -m examples.distributed_training mlp` | `linear` 梯度中心差分误差 < 1e-6；分区结果与整图一致 |

分布式契约测试（无需 pytest）：

```sh
python3 -B tests/test_distributed.py
```

也可一次运行全部分布式场景：

```sh
python3 -B -m examples.distributed_training
```

[生产模块和维护边界](PROJECT_SPEC.md) · [分布式分区训练指南](DISTRIBUTED.md)
