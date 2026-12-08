from .vector import finite_vector


def leaf_width(node):
    if node.parents:
        raise ValueError('leaf nodes cannot depend on other nodes')
    if node.op == 'input':
        if len(node.args) != 1 or type(node.args[0]) is not int or node.args[0] <= 0:
            raise ValueError('an input requires a positive width')
        return node.args[0]
    if not node.args:
        raise ValueError('a constant cannot have zero width')
    return len(finite_vector(node.args))
