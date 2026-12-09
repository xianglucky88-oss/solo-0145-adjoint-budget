from .arity import same_width
from .rules import Rule
from .vector import add_vectors


def add(parts, args):
    return add_vectors(*parts)


def split_gradient(seed, reads, args, widths):
    return seed, seed


def split_gradients(seeds, reads, args, widths):
    return ((seed, seed) for seed in seeds)


ADD = Rule(same_width, add, split_gradient, (), split_gradients)
