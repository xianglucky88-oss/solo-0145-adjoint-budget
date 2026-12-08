from dataclasses import dataclass


@dataclass(slots=True)
class Work:
    forward_ops: int = 0
    reverse_ops: int = 0
    rematerialized_ops: int = 0
    activation_evictions: int = 0
    peak_activation_cells: int = 0
    peak_gradient_cells: int = 0
