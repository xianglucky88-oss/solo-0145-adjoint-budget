from .vector import finite_vector


def bind_leaves(program, inputs):
    if set(inputs) != set(program.inputs):
        raise ValueError('input names differ from the reachable program inputs')
    leaves = {key: finite_vector(inputs[key], program.widths[key]) for key in program.inputs}
    for key in program.order:
        node = program.nodes[key]
        if node.op == 'const':
            leaves[key] = finite_vector(node.args, program.widths[key])
    return leaves
