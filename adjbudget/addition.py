from .arity import same_width
from .rules import Rule
from .vector import add_vectors


def add(parts, args):
    return add_vectors(*parts)


def split_gradient(seed, reads, args, widths):
    return seed, seed


ADD = Rule(same_width, add, split_gradient)
