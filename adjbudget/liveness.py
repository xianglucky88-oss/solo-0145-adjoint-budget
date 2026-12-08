from .primitives import RULES


def minimum_operator_cells(program):
    maxima = []
    for key in program.order:
        node = program.nodes[key]
        if node.op not in RULES:
            continue
        computed = {parent for parent in node.parents if program.nodes[parent].op in RULES}
        maxima.append(program.widths[key] + sum(program.widths[parent] for parent in computed))
    return max(maxima, default=0)
