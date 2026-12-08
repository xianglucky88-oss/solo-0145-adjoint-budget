from dataclasses import dataclass
from types import MappingProxyType

from .metrics import Work


@dataclass(frozen=True, slots=True)
class Derivative:
    value: tuple[float, ...]
    gradients: MappingProxyType
    work: Work
