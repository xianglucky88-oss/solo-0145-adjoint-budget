from itertools import chain

from .rules import Rule


def joined_width(widths, args):
    if len(widths) < 2 or args:
        raise ValueError('join requires at least two inputs')
    return sum(widths)


def join(parts, args):
    return tuple(chain.from_iterable(parts))


def split(seed, reads, args, widths):
    start = 0
    pieces = []
    for width in widths:
        pieces.append(seed[start:start + width])
        start += width
    return tuple(pieces)


def splits(seeds, reads, args, widths):
    return (split(seed, reads, args, widths) for seed in seeds)


CONCAT = Rule(joined_width, join, split, (), splits)
