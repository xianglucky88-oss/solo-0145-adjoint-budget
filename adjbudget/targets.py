def input_targets(program, wrt):
    keys = program.inputs if wrt is None else tuple(wrt)
    if len(set(keys)) != len(keys) or not set(keys).issubset(program.inputs):
        raise ValueError('gradient targets must be distinct program inputs')
    return keys
