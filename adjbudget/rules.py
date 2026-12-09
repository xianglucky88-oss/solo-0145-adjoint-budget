from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class Rule:
    shape: Callable
    forward: Callable
    pullback: Callable
    reads: tuple[int, ...] = ()
    # Optional vectorised form: one call applies the local VJP to every seed
    # lane at a node.  It must return one contribution tuple per seed.
    batch_pullback: Callable | None = None


def pull_back_many(rule, seeds, reads, args, widths):
    """Apply a rule's local VJP to several cotangent lanes at one node.

    Rules are linear in their incoming cotangent, so a vectorised override may
    do the shared operand work once.  The default applies the same VJP once per
    lane, which yields exactly the same numbers as separate sweeps.
    """
    if rule.batch_pullback is not None:
        return rule.batch_pullback(seeds, reads, args, widths)
    return tuple(rule.pullback(seed, reads, args, widths) for seed in seeds)
