import math


def finite_vector(values, size=None):
    result = tuple(float(value) for value in values)
    if (size is not None and len(result) != size) or not all(map(math.isfinite, result)):
        raise ValueError(f'expected finite vector of length {size}')
    return result


def add_vectors(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))
