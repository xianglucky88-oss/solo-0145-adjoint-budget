"""``adjbudget.distributed_training`` 兼容入口。

与 :mod:`adjbudget.distributed` 暴露同一套分布式图分区训练 API。
"""

from .distributed import *  # noqa: F401,F403
from .distributed import __all__ as _distributed_all

__all__ = list(_distributed_all)
