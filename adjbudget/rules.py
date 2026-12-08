from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class Rule:
    shape: Callable
    forward: Callable
    pullback: Callable
    reads: tuple[int, ...] = ()
