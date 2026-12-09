"""Compatibility module name for the distributed contrastive entry point."""

from .contrastive import *  # noqa: F401,F403
from .contrastive import (
    ContrastiveError,
    ContrastiveResult,
    DistributedBidirectionalContrastiveLoss,
    DistributedContrastiveLoss,
    PairingError,
    SideRecord,
    WorkerShard,
    contrastive_batch,
    distributed_contrastive_loss,
    run_distributed_contrastive,
    run_distributed_contrastive_batch,
)

__all__ = [
    "ContrastiveError",
    "ContrastiveResult",
    "DistributedBidirectionalContrastiveLoss",
    "DistributedContrastiveLoss",
    "PairingError",
    "SideRecord",
    "WorkerShard",
    "contrastive_batch",
    "distributed_contrastive_loss",
    "run_distributed_contrastive",
    "run_distributed_contrastive_batch",
]
