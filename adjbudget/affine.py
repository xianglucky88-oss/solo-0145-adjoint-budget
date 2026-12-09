from math import fsum, isfinite

from .rules import Rule


def affine_width(widths, args):
    if (len(widths) != 2 or not args or len(args) != widths[1]
            or any(not isinstance(row, tuple) or len(row) != widths[0] for row in args)
            or not all(isfinite(v) for row in args for v in row)):
        raise ValueError('expected input, bias and frozen matrix of matching shape')
    return widths[1]


def affine_map(parts, args):
    features, bias = parts
    return tuple(fsum(a * b for a, b in zip(row, features)) + shift
                 for row, shift in zip(args, bias))


def transpose_seed(seed, reads, args, widths):
    return tuple(fsum(a * b for a, b in zip(column, seed)) for column in zip(*args)), seed


def transpose_seeds(seeds, reads, args, widths):
    # Fold every lane's dot products into one walk over the matrix columns.
    # Each entry uses the same ``fsum`` order as the single-lane pullback, so
    # the per-request numbers stay bit-for-bit identical.
    lanes = tuple(seeds)
    columns = tuple(tuple(fsum(a * g for a, g in zip(column, seed)) for seed in lanes)
                    for column in zip(*args))
    return [(tuple(columns[column][lane] for column in range(len(columns))), seed)
            for lane, seed in enumerate(lanes)]


AFFINE = Rule(affine_width, affine_map, transpose_seed, (), transpose_seeds)
