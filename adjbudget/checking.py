from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True, slots=True)
class DirectionCheck:
    analytic: float
    central_difference: float

    @property
    def absolute_error(self):
        return abs(self.analytic - self.central_difference)


def verify_direction(executor, inputs, direction, *, step=1e-5, budget=None):
    if not isfinite(step) or step <= 0:
        raise ValueError('step must be finite and positive')
    if set(direction) != set(inputs):
        raise ValueError('direction must cover the same input names')
    result = executor.differentiate(inputs, budget=budget)
    products = []
    displaced = ({}, {})
    for key, values in inputs.items():
        tangent = direction[key]
        products.extend(g * d for g, d in zip(result.gradients[key], tangent, strict=True))
        displaced[0][key] = tuple(x + step * d for x, d in zip(values, tangent, strict=True))
        displaced[1][key] = tuple(x - step * d for x, d in zip(values, tangent, strict=True))
    plus, minus = (executor.evaluate(feed, budget=budget)[0] for feed in displaced)
    return DirectionCheck(fsum(products), (plus - minus) / (2 * step))
