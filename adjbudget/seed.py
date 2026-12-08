from .vector import finite_vector


def output_seed(width, seed):
    if seed is None:
        if width != 1:
            raise ValueError('vector outputs require an explicit cotangent')
        return (1.0,)
    return finite_vector(seed, width)
