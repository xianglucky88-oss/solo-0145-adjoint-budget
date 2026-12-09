from .rules import Rule


def gather_width(widths, args):
    if len(widths) != 1 or not args or any(type(i) is not int or not 0 <= i < widths[0] for i in args):
        raise ValueError('invalid gather indices')
    return len(args)


def gather(parts, args):
    return tuple(parts[0][i] for i in args)


def scatter(seed, reads, args, widths):
    result = [0.0] * widths[0]
    for index, value in zip(args, seed, strict=True):
        result[index] += value
    return (tuple(result),)


def scatters(seeds, reads, args, widths):
    return (scatter(seed, reads, args, widths) for seed in seeds)


GATHER = Rule(gather_width, gather, scatter, (), scatters)
