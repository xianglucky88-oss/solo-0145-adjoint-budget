from .leaf import leaf_width
from .primitives import RULES


def infer_widths(table, order):
    widths = {}
    for key in order:
        node = table[key]
        if node.op in ('input', 'const'):
            widths[key] = leaf_width(node)
        else:
            if node.op not in RULES:
                raise ValueError(f'unknown operator {node.op!r} at {key!r}')
            parents = tuple(widths[parent] for parent in node.parents)
            widths[key] = RULES[node.op].shape(parents, node.args)
    return widths
