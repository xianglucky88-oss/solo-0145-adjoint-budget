from math import exp, fsum

from .arity import unary_width
from .rules import Rule


def probabilities(parts, args):
    values = parts[0]
    shift = max(values)
    weights = tuple(exp(value - shift) for value in values)
    total = fsum(weights)
    return tuple(weight / total for weight in weights)


def jacobian_product(seed, reads, args, widths):
    weights = reads[0]
    expectation = fsum(weight * g for weight, g in zip(weights, seed))
    return (tuple(weight * (g - expectation) for weight, g in zip(weights, seed)),)


def jacobian_products(seeds, reads, args, widths):
    weights = reads[0]
    lanes = tuple(seeds)
    expectations = tuple(fsum(weight * g for weight, g in zip(weights, seed))
                         for seed in lanes)
    return [(tuple(weight * (g - expectation) for weight, g in zip(weights, seed)),)
            for seed, expectation in zip(lanes, expectations, strict=True)]


SOFTMAX = Rule(unary_width, probabilities, jacobian_product, (-1,),
               jacobian_products)
