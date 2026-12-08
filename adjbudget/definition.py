from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TensorNode:
    key: str
    op: str
    parents: tuple[str, ...] = ()
    args: tuple = ()

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('node key must be a nonempty string')
        if not isinstance(self.parents, tuple) or not isinstance(self.args, tuple):
            raise TypeError('node parents and attributes must be tuples')
