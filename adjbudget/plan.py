from dataclasses import dataclass

from .cost import read_frequency, replay_depth
from .primitives import RULES


@dataclass(frozen=True, slots=True)
class Retention:
    budget: int
    preferred: tuple[str, ...]

    @classmethod
    def choose(cls, program, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError('activation budget must be a nonnegative integer')
        counts = read_frequency(program)
        depths = replay_depth(program)
        computed = (key for key in program.order if program.nodes[key].op in RULES)
        ranked = sorted(computed, key=lambda key: (
            -(counts[key] * (1 + depths[key])) / program.widths[key], key,
        ))
        return cls(budget, tuple(ranked))
