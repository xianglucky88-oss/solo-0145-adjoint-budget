from types import MappingProxyType

from .addition import ADD
from .affine import AFFINE
from .joining import CONCAT
from .linear import LINEAR
from .normalization import SOFTMAX
from .product import MUL
from .rectifier import RELU
from .reduction import SUM
from .selection import GATHER

RULES = MappingProxyType({
    'add': ADD, 'affine': AFFINE, 'concat': CONCAT, 'gather': GATHER,
    'linear': LINEAR,
    'mul': MUL, 'relu': RELU, 'softmax': SOFTMAX, 'sum': SUM,
})
