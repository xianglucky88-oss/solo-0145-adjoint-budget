from collections import Counter

from .primitives import RULES


def read_frequency(program):
    frequency = Counter()
    for key in program.order:
        node = program.nodes[key]
        if node.op not in RULES:
            continue
        for index in RULES[node.op].reads:
            frequency[key if index == -1 else node.parents[index]] += 1
        frequency.update(node.parents)
    return frequency


def replay_depth(program):
    depths = {}
    for key in program.order:
        parent_depth = max((depths[parent] for parent in program.nodes[key].parents), default=-1)
        depths[key] = parent_depth + 1
    return depths
