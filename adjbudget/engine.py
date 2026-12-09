"""Executor internals shared by single and batched differentiation."""

from types import MappingProxyType

from .batched import run as run_batch
from .execution import Interpreter
from .feeds import bind_leaves
from .limits import BatchLimits, Spend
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

    def _context(self, inputs, budget, *, spend=None, work=None):
        if budget is None:
            budget = sum(self.program.widths[k] for k in self.program.order
                         if self.program.nodes[k].op in RULES)
        plan = Retention.choose(self.program, budget)
        if work is None:
            work = Work()
        interpreter = Interpreter(self.program, bind_leaves(self.program, inputs),
                                  Workspace(plan, work), spend)
        return interpreter, work

    def evaluate(self, inputs, *, budget=None):
        interpreter, _ = self._context(inputs, budget)
        return interpreter.require(self.program.output, set())

    def differentiate(self, inputs, *, budget=None, seed=None, wrt=None,
                      limits=None):
        """Gradient of the program output for the selected inputs.

        ``limits`` optionally applies whole-run quotas (forward, reverse and
        intermediate gradient cells) through the same :class:`BatchLimits`
        object the batched interface uses; a quota miss raises
        :class:`BatchLimit`.  Plain ``budget`` behaviour is unchanged.
        """
        targets = input_targets(self.program, wrt)
        cotangent = output_seed(self.program.widths[self.program.output], seed)
        limits = BatchLimits.from_value(limits) if limits is not None else None
        if limits is not None and budget is None:
            budget = limits.activation
        work = Work()
        spend = Spend(limits, work) if limits is not None else None
        interpreter, _ = self._context(inputs, budget, spend=spend, work=work)
        value = interpreter.require(self.program.output, set())
        if spend is not None:
            spend.forward()
        gradients = pull_back(self.program, interpreter, cotangent, targets,
                              work, spend)
        return Derivative(value, MappingProxyType(gradients), work)

    def differentiate_batch(self, inputs, requests, *, budget=None, limits=None):
        """Return one loss value and input gradients per request, in order.

        ``requests`` is a sequence of :class:`~adjbudget.batch.LossRequest`
        (or ``(loss, seed, wrt)`` tuples / mappings).  ``limits`` is a
        :class:`~adjbudget.limits.BatchLimits` (or mapping/tuple) capping
        forward work, reverse work, intermediate gradient cells and optionally
        activations for the whole batch.  Any quota failure raises
        :class:`~adjbudget.limits.BatchLimit`; no per-request results are
        returned.
        """
        return run_batch(self, inputs, requests, budget=budget, limits=limits)
