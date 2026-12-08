# Adjoint Budget 规格

输入是命名节点 DAG 和 Python 浮点向量。`Program` 编译输出可达的子图，`Executor` 按激活限制运行，并可只返回选定输入的梯度。对分叉图中重复使用的分支，反传汇总每条路径的贡献。

## 模块职责

源码位于 `adjbudget/`，生产入口由 `adjbudget/__init__.py` 导出。

| 模块组 | 职责 | 文件名 |
| --- | --- | --- |
| `graph` | 定义并编译可达计算图，检查输入与张量形状 | `definition`, `graph`, `order`, `shape`, `arity`, `leaf`, `feeds`, `vector` |
| `math` | 定义张量前向算子和局部向量–雅可比积 | `rules`, `primitives`, `affine`, `addition`, `product`, `rectifier`, `reduction`, `normalization`, `joining`, `selection` |
| `memory` | 追踪逻辑激活，选择保留、淘汰与重算动作 | `liveness`, `plan`, `residency`, `eviction`, `execution`, `cost`, `metrics` |
| `gradient` | 确定目标分支，传播并叠加共享节点余切 | `activity`, `targets`, `seed`, `cotangents`, `reverse` |
| `interface` | 运行计算并验证方向梯度 | `__init__`, `analysis`, `engine`, `result`, `checking` |

## 运行契约

- **分支共享与紧预算**。从 `Executor` 进入。(9, 1, 9) 梯度保持一致，峰值从 19 个单元降至 12 个，有一次重算。预算无法容纳必需激活时报告具体节点。
- **跨算子的归一化梯度**。从 `Executor` 进入。极端输入的 softmax 输出与仿射层梯度符合手算。图定义在执行前检查尺寸。
- **深图编译与迭代反传**。从 `Program / Executor` 进入。1200 层链的导数为 1，执行峰值为 2 个单元。存在无效依赖时无法编译计算图。

## 范围

预算按逻辑激活浮点单元计量。输入、公开输出、余切与算子内部临时空间均排除在计量外。保留和淘汰使用现有启发式，执行遇限失败只说明该策略无法继续。支持一阶反向微分、单输出节点与固定形状算子。

支持 Linux 上的 Python 3.11.2。示例使用固定输入并检查结果，便于跨架构重复执行。
