from .primitives import RULES
from .vector import finite_vector


class Interpreter:
    def __init__(self, program, leaves, workspace, rules=None):
        self.program = program
        self.leaves = leaves
        self.workspace = workspace
        self.rules = RULES if rules is None else rules
        self.seen = set()

    def require(self, key, protected):
        stack = [(key, 0, set(protected))]
        while stack:
            current, index, live = stack[-1]
            if current in self.leaves or current in self.workspace.values:
                stack.pop()
                continue
            node = self.program.nodes[current]
            if index < len(node.parents):
                parent = node.parents[index]
                stack[-1] = (current, index + 1, live)
                already = set(node.parents[:index])
                stack.append((parent, 0, live | already))
                continue
            width = self.program.widths[current]
            self.workspace.make_room(current, width, live | set(node.parents))
            parts = tuple(self.value(parent) for parent in node.parents)
            value = finite_vector(self.rules[node.op].forward(parts, node.args), width)
            self.workspace.store(current, value)
            if current in self.seen:
                self.workspace.work.rematerialized_ops += 1
            else:
                self.workspace.work.forward_ops += 1
                self.seen.add(current)
            stack.pop()
        return self.value(key)

    def value(self, key):
        if key in self.leaves:
            return self.leaves[key]
        return self.workspace.values[key]
