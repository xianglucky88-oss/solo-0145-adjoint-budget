"""图分区（placement）工具的兼容模块。

完整实现见 :mod:`adjbudget.distributed`；本模块只做再导出。
"""

from .distributed import (
    GraphPartition,
    WorkerFragment,
    microbatch_groups,
    partition_from_groups,
)

__all__ = [
    'GraphPartition', 'WorkerFragment', 'partition_from_groups',
    'microbatch_groups',
]
