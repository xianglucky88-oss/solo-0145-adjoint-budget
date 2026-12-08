# Adjoint Budget

面向计算图的 CPU 反向自动微分执行器。输入是命名节点 DAG 和 Python 浮点向量。`Program` 编译输出可达的子图，`Executor` 按激活限制运行，并可只返回选定输入的梯度。对分叉图中重复使用的分支，反传汇总每条路径的贡献。

## 在 Linux 上运行

依赖 Python 3.11.2 的标准库。在仓库根目录编译并运行第一个示例。

```sh
python3 -m compileall -q adjbudget examples
python3 -B -m examples.forked_gradient fork
```

也可构建容器。构建时会核对 Python 版本并编译源码，容器的默认命令会运行同一个示例。

```sh
docker build -t adjbudget .
docker run --rm --network none adjbudget
```

| 场景 | 命令 | 核对结果 |
| --- | --- | --- |
| 分支共享与紧预算 | `python3 -B -m examples.forked_gradient fork` | (9, 1, 9) 梯度保持一致，峰值从 19 个单元降至 12 个，有一次重算 |
| 跨算子的归一化梯度 | `python3 -B -m examples.forked_gradient normalized` | 极端输入的 softmax 输出与仿射层梯度符合手算 |
| 深图编译与迭代反传 | `python3 -B -m examples.forked_gradient deep` | 1200 层链的导数为 1，执行峰值为 2 个单元 |

[生产模块和维护边界](PROJECT_SPEC.md)
