from math import fsum

from .rules import Rule


def linear_width(widths, args):
    if (len(widths) != 3 or args
            or any(type(width) is not int or width <= 0 for width in widths)):
        raise ValueError('linear expects feature, flat weight and bias leaves')
    features, weight, bias = widths
    if weight != features * bias:
        raise ValueError('flat weight length must be features * outputs')
    return bias


def linear_map(parts, args):
    features, weight, bias = parts
    inputs = len(features)
    outputs = len(bias)
    return tuple(
        fsum(weight[row * inputs + column] * value
             for column, value in enumerate(features)) + shift
        for row, shift in enumerate(bias)
    )


def linear_pullback(seed, reads, args, widths):
    features, weight, _bias = reads
    inputs, _weight, outputs = widths
    gradient_features = tuple(
        fsum(weight[row * inputs + column] * cotangent
             for row, cotangent in enumerate(seed))
        for column in range(inputs)
    )
    gradient_weight = tuple(
        seed[row] * features[column]
        for row in range(outputs)
        for column in range(inputs)
    )
    return gradient_features, gradient_weight, seed


LINEAR = Rule(linear_width, linear_map, linear_pullback, (0, 1, 2))
