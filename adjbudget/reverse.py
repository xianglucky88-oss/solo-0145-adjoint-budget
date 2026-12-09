from .activity import derivative_region
from .cotangents import Cotangents
from .primitives import RULES


def pull_back(program, interpreter, seed, targets, work, spend=None):
    active = derivative_region(program, targets)
    pending = Cotangents(program.widths, work, spend)
    pending.accumulate(program.output, seed)
    for key in reversed(program.order):
        node = program.nodes[key]
        if node.op not in RULES or key not in active:
            continue
        seed_here = pending.withdraw(key)
        if seed_here is None:
            continue
        rule = RULES[node.op]
        live = set()
        reads = []
        for index in rule.reads:
            needed = key if index == -1 else node.parents[index]
            reads.append(interpreter.require(needed, live))
            live.add(needed)
        widths = tuple(program.widths[parent] for parent in node.parents)
        contributions = rule.pullback(seed_here, tuple(reads), node.args, widths)
        for parent, contribution in zip(node.parents, contributions, strict=True):
            if parent in active:
                pending.accumulate(parent, contribution)
        work.reverse_ops += 1
        if spend is not None:
            spend.reverse()
            spend.gradient()
    gradients = {}
    for key in targets:
        value = pending.withdraw(key)
        gradients[key] = value if value is not None else (0.0,) * program.widths[key]
    return gradients
