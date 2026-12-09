"""工作端（Worker）边界的兼容入口。

完整实现见 :mod:`adjbudget.distributed`；本模块只做再导出，便于按
``adjbudget.workers`` 这一部署词汇导入。
"""

from .distributed import (
    GraphPartition,
    Worker,
    WorkerFragment,
    WorkerSession,
    partition_from_groups,
)

__all__ = [
    'Worker', 'WorkerFragment', 'WorkerSession', 'GraphPartition',
    'partition_from_groups',
]
