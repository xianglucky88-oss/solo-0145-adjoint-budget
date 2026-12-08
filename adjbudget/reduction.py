import math

from .arity import unary_width
from .rules import Rule


def scalar_shape(widths, args):
    unary_width(widths, args)
    return 1


def total(parts, args):
    return (math.fsum(parts[0]),)


def broadcast_seed(seed, parts, args, widths):
    return (seed * widths[0],)


SUM = Rule(scalar_shape, total, broadcast_seed)
