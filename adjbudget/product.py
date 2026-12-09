from .arity import same_width
from .rules import Rule


def multiply(left, right):
    return tuple(a * b for a, b in zip(left, right, strict=True))


def evaluate(parts, args):
    return multiply(*parts)


def derivative(seed, reads, args, widths):
    left, right = reads
    return multiply(seed, right), multiply(seed, left)


def derivatives(seeds, reads, args, widths):
    left, right = reads
    return [(multiply(seed, right), multiply(seed, left)) for seed in seeds]


MUL = Rule(same_width, evaluate, derivative, (0, 1), derivatives)
