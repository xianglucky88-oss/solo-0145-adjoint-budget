from dataclasses import dataclass

from .liveness import minimum_operator_cells
from .primitives import RULES


@dataclass(frozen=True, slots=True)
class Footprint:
    computed_cells: int
    operator_lower_bound: int
    shared_inputs: tuple[str, ...]


def describe(program):
    operators = [key for key in program.order if program.nodes[key].op in RULES]
    seen = set()
    shared = set()
    for key in operators:
        for parent in program.nodes[key].parents:
            if parent in seen:
                shared.add(parent)
            seen.add(parent)
    return Footprint(sum(program.widths[key] for key in operators),
                     minimum_operator_cells(program), tuple(sorted(shared)))
