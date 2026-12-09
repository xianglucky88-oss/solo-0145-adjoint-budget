"""Multiple loss requests over one shared forward pass.

A batch seeds several loss nodes (the same node may appear twice with different
initial gradients), evaluates the requested forward branch once, and walks the
reverse order once for the whole group.  At each node every request that still
holds a cotangent there gets its local vector-Jacobian product from a single
node visit, so fork branches shared by several losses are paid for once instead
of once per request.  Each request keeps its own cotangents, so the returned
numbers are identical to differentiating that request on its own.
"""

from types import MappingProxyType

from .activity import derivative_region
from .batch import BatchGradients, LossGradient, LossRequest, _Requested
from .limits import BatchLimit, BatchLimits, BatchPlanLimit, Spend
from .metrics import Work
from .primitives import RULES
from .residency import ActivationLimit
from .rules import pull_back_many
from .seed import output_seed
from .vector import add_vectors, finite_vector


def _coerce(item):
    if isinstance(item, (LossRequest, _Requested)):
        return item
    if isinstance(item, str):
        return LossRequest(item)
    if isinstance(item, dict):
        unknown = set(item) - {'loss', 'seed', 'wrt', 'inputs', 'gradients'}
        if unknown:
            raise TypeError(f'unknown request fields: {sorted(unknown)}')
        if 'loss' not in item:
            raise ValueError('a loss request mapping requires a loss key')
        wrt = item.get('wrt', item.get('inputs', item.get('gradients')))
        return LossRequest(item['loss'], item.get('seed'), wrt)
    if isinstance(item, tuple):
        if not item or len(item) > 3:
            raise ValueError('a request tuple holds a loss, an optional seed '
                             'and optional selected inputs')
        return LossRequest(item[0], item[1] if len(item) > 1 else None,
                           item[2] if len(item) > 2 else None)
    raise TypeError('requests must be LossRequest, str, mapping or tuple')


def _coerce_requests(requests):
    if isinstance(requests, (LossRequest, _Requested, str, dict)):
        requests = [requests]
    prepared = [_coerce(item) for item in requests]
    if not prepared:
        raise ValueError('a batch requires at least one loss request')
    return prepared


def _targets(program, request):
    keys = program.inputs if request.wrt is None else request.wrt
    if len(set(keys)) != len(keys) or not set(keys).issubset(program.inputs):
        raise ValueError('gradient targets must be distinct program inputs')
    return tuple(keys)


def _loss_seed(program, request):
    node = program.nodes.get(request.loss)
    if node is None or node.op not in RULES:
        raise ValueError(f'loss {request.loss!r} is not a computed program node')
    return output_seed(program.widths[request.loss], request.seed)


class _Lane:
    __slots__ = ('index', 'targets', 'active', 'seed_key', 'goes_back', 'work')

    def __init__(self, index, program, request):
        self.index = index
        self.targets = _targets(program, request)
        self.active = derivative_region(program, self.targets)
        self.seed_key = request.loss
        # A loss that does not depend on the selected inputs has a zero
        # gradient; seeding it would only cost a doomed reverse traversal.
        self.goes_back = self.seed_key in self.active
        self.work = Work()


class _LaneCotangents:
    """Per-request cotangent buckets, all counted against one shared budget."""

    def __init__(self, widths, work, lanes, spend):
        self.widths = widths
        self.work = work
        self.lanes = lanes
        self.spend = spend
        self.buckets = {}
        self.cells = 0
        self.lane_cells = [0] * len(lanes)

    def accumulate(self, lane, key, contribution):
        width = self.widths[key]
        value = finite_vector(contribution, width)
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = self.buckets[key] = {}
        previous = bucket.get(lane)
        if previous is None:
            self.cells += len(value)
            self.lane_cells[lane] += len(value)
        else:
            value = finite_vector(add_vectors(previous, value), width)
        bucket[lane] = value
        self._observe_peak()
        if self.spend is not None:
            self.spend.gradient()

    def withdraw(self, key):
        bucket = self.buckets.pop(key, None)
        if bucket:
            self.cells -= sum(len(value) for value in bucket.values())
            for lane in bucket:
                self.lane_cells[lane] -= len(bucket[lane])
        return bucket or {}

    def take(self, key, lane):
        """Remove and return one lane's cotangent at ``key``."""
        bucket = self.buckets.get(key)
        if not bucket or lane not in bucket:
            return None
        value = bucket.pop(lane)
        self.cells -= len(value)
        self.lane_cells[lane] -= len(value)
        if not bucket:
            del self.buckets[key]
        return value

    def _observe_peak(self):
        if self.cells > self.work.peak_gradient_cells:
            self.work.peak_gradient_cells = self.cells
        for lane, cells in enumerate(self.lane_cells):
            work = self.lanes[lane].work
            if cells > work.peak_gradient_cells:
                work.peak_gradient_cells = cells


def _evaluate(interpreter, requests, values):
    for request in requests:
        if request.loss not in values:
            values[request.loss] = interpreter.require(request.loss, set())


def _sweep(program, interpreter, lanes, seeds, work, spend):
    """One shared reverse traversal carrying every lane's cotangents."""
    pending = _LaneCotangents(program.widths, work, lanes, spend)
    for lane, seed in seeds:
        pending.accumulate(lane, lanes[lane].seed_key, seed)
    union = set()
    for lane in lanes:
        union.update(lane.active)
    for key in reversed(program.order):
        if key not in union:
            continue
        node = program.nodes[key]
        if node.op not in RULES:
            continue
        bucket = pending.withdraw(key)
        if not bucket:
            continue
        rule = RULES[node.op]
        live = set()
        reads = []
        for index in rule.reads:
            needed = key if index == -1 else node.parents[index]
            reads.append(interpreter.require(needed, live))
            live.add(needed)
        lane_order = sorted(bucket)
        contributions = pull_back_many(rule, [bucket[lane] for lane in lane_order],
                                       tuple(reads), node.args,
                                       tuple(program.widths[parent]
                                             for parent in node.parents))
        for lane, per_parent in zip(lane_order, contributions, strict=True):
            active = lanes[lane].active
            for parent, contribution in zip(node.parents, per_parent, strict=True):
                if parent in active:
                    pending.accumulate(lane, parent, contribution)
        work.reverse_ops += 1
        for lane in lane_order:
            lanes[lane].work.reverse_ops += 1
        if spend is not None:
            spend.reverse()
            spend.gradient()
    return pending


def _collect(program, lanes, pending):
    results = [None] * len(lanes)
    for lane in lanes:
        gradients = {}
        for key in lane.targets:
            width = program.widths[key]
            base = (0.0,) * width
            value = pending.take(key, lane.index)
            gradients[key] = base if value is None else finite_vector(
                add_vectors(base, value), width)
        results[lane.index] = MappingProxyType(gradients)
    return results


def run(executor, inputs, requests, *, budget, limits):
    program = executor.program
    prepared = _coerce_requests(requests)
    lanes = [_Lane(index, program, request)
             for index, request in enumerate(prepared)]
    seeds = [(_loss_seed(program, request), lanes[lane])
             for lane, request in enumerate(prepared)]
    spent = [(lane.index, seed) for seed, lane in seeds if lane.goes_back]
    limits = BatchLimits.from_value(limits) if limits is not None else None
    if limits is not None and budget is None:
        budget = limits.activation
    shared = Work()
    spend = Spend(limits, shared) if limits is not None else None
    try:
        interpreter, work = executor._context(inputs, budget, spend=spend, work=shared)
        values = {}
        _evaluate(interpreter, prepared, values)
        if spend is not None:
            spend.forward()
        pending = _sweep(program, interpreter, lanes, spent, work, spend)
        gradients = _collect(program, lanes, pending)
    except BatchLimit:
        raise
    except ActivationLimit as error:
        # Infeasible activation plans fail the whole batch on the quota channel,
        # with the node-level detail preserved in the message and cause.
        raise BatchPlanLimit(budget, detail=str(error)) from error
    results = [LossGradient(request.loss, request.seed, request.wrt,
                            values[request.loss], gradients[lane],
                            lanes[lane].work)
               for lane, request in enumerate(prepared)]
    if spend is not None:
        spend.reverse()
        spend.gradient()
    return BatchGradients(results, MappingProxyType(dict(values)), work, limits)
