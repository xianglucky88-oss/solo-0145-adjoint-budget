def same_width(widths, args):
    if len(widths) != 2 or widths[0] != widths[1] or args:
        raise ValueError('operator requires two equal width inputs')
    return widths[0]


def unary_width(widths, args):
    if len(widths) != 1 or args:
        raise ValueError('operator requires one input and no attributes')
    return widths[0]
