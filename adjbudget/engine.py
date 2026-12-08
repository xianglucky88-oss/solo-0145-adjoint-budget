from types import MappingProxyType

from .execution import Interpreter
from .feeds import bind_leaves
from .metrics import Work
from .plan import Retention
from .primitives import RULES
from .residency import Workspace
from .result import Derivative
from .reverse import pull_back
from .seed import output_seed
from .targets import input_targets


class Executor:
    def __init__(self, program):
        self.program = program

    def _context(self, inputs, budget):
        if budget is None:
            budget = sum(self.program.widths[k] for k in self.program.order
                         if self.program.nodes[k].op in RULES)
        plan = Retention.choose(self.program, budget)
        work = Work()
        return Interpreter(self.program, bind_leaves(self.program, inputs), Workspace(plan, work)), work

    def evaluate(self, inputs, *, budget=None):
        interpreter, _ = self._context(inputs, budget)
        return interpreter.require(self.program.output, set())

    def differentiate(self, inputs, *, budget=None, seed=None, wrt=None):
        targets = input_targets(self.program, wrt)
        cotangent = output_seed(self.program.widths[self.program.output], seed)
        interpreter, work = self._context(inputs, budget)
        value = interpreter.require(self.program.output, set())
        gradients = pull_back(self.program, interpreter, cotangent, targets, work)
        return Derivative(value, MappingProxyType(gradients), work)
