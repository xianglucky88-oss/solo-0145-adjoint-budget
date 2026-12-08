from dataclasses import dataclass
from types import MappingProxyType

from .order import reachable_order
from .shape import infer_widths


@dataclass(frozen=True, slots=True)
class Program:
    nodes: MappingProxyType
    widths: MappingProxyType
    order: tuple[str, ...]
    output: str
    inputs: tuple[str, ...]

    @classmethod
    def compile(cls, nodes, output):
        table = {}
        for node in nodes:
            if node.key in table:
                raise ValueError(f'duplicate node {node.key!r}')
            table[node.key] = node
        order = reachable_order(table, output)
        widths = infer_widths(table, order)
        inputs = tuple(key for key in order if table[key].op == 'input')
        return cls(MappingProxyType({key: table[key] for key in order}),
                   MappingProxyType(widths), order, output, inputs)
