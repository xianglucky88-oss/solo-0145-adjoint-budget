"""分布式训练入口的兼容模块。

完整实现见 :mod:`adjbudget.distributed`；本模块只做再导出。
"""

from .distributed import (
    Batch,
    DistributedResult,
    DistributedTrainer,
    ParameterStore,
    ParameterVersion,
    Sample,
    Trainer,
    run_distributed,
    reference_batch,
)

__all__ = [
    'Batch', 'Sample', 'ParameterVersion', 'ParameterStore',
    'DistributedTrainer', 'Trainer', 'DistributedResult',
    'run_distributed', 'reference_batch',
]
