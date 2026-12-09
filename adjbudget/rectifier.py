from .arity import unary_width
from .rules import Rule


def apply_rectifier(parts, args):
    return tuple(max(0.0, x) for x in parts[0])


def mask(seed, reads, args, widths):
    return (tuple(g if x > 0 else 0.0 for g, x in zip(seed, reads[0], strict=True)),)


def masks(seeds, reads, args, widths):
    return (mask(seed, reads, args, widths) for seed in seeds)


RELU = Rule(unary_width, apply_rectifier, mask, (0,), masks)
