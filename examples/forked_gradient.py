from dataclasses import asdict
import json
import sys
from math import isclose

from adjbudget import (ActivationLimit, BatchLimit, BatchLimits, Executor,
                       LossRequest, Program, TensorNode as N, describe)
from adjbudget.checking import verify_direction


def forked():
    nodes = (N('x', 'input', args=(3,)), N('b', 'input', args=(3,)),
             N('base', 'add', ('x', 'b')), N('clip', 'relu', ('base',)),
             N('squares', 'mul', ('clip', 'clip')), N('tail', 'gather', ('squares',), (0, 0, 2)),
             N('combined', 'concat', ('tail', 'base')), N('loss', 'sum', ('combined',)))
    return Executor(Program.compile(nodes, 'loss'))


def run():
    engine = forked()
    feed = {'x': (1, -2, 3), 'b': (1, 0, 1)}
    baseline = engine.differentiate(feed)
    limited = engine.differentiate(feed, budget=12)
    assert limited.value == baseline.value == (28.0,)
    assert dict(limited.gradients) == dict(baseline.gradients) == {'x': (9., 1., 9.), 'b': (9., 1., 9.)}
    assert baseline.work.rematerialized_ops == 0 < limited.work.rematerialized_ops
    assert limited.work.peak_activation_cells <= 12 < baseline.work.peak_activation_cells
    check = verify_direction(engine, feed, {'x': (1, 1, -1), 'b': (0, 1, 1)}, budget=12)
    assert check.absolute_error < 1e-7
    try:
        engine.differentiate(feed, budget=8)
    except ActivationLimit:
        pass
    else:
        raise AssertionError('accepted an infeasible tensor footprint')
    subset = engine.differentiate(feed, budget=12, wrt=('b',))
    assert tuple(subset.gradients) == ('b',)
    return {'wide': asdict(baseline.work), 'limited': asdict(limited.work),
            'gradient': limited.gradients['x'], 'direction_error': round(check.absolute_error, 9),
            'footprint': asdict(describe(engine.program))}


def batched():
    """Several losses share one forward branch; quotas cover the whole batch."""
    engine = forked()
    feed = {'x': (1, -2, 3), 'b': (1, 0, 1)}
    requests = [LossRequest('loss', wrt=('x',)),
                LossRequest('loss', wrt=('b',)),
                LossRequest('loss', seed=(2.0,))]
    batch = engine.differentiate_batch(feed, requests,
                                       limits=BatchLimits(forward=6, reverse=6,
                                                          gradient=18))
    singles = [engine.differentiate(feed, seed=q.seed, wrt=q.wrt) for q in requests]
    for got, want in zip(batch, singles):
        assert got.value == want.value
        assert dict(got.gradients) == dict(want.gradients)
    assert batch.work.forward_ops == singles[0].work.forward_ops == 6
    assert batch.work.forward_ops < sum(item.work.forward_ops for item in singles)
    assert batch.usage == {'forward': 6, 'reverse': 6, 'gradient': 18, 'activation': 19}
    assert batch.peak_gradient_cells == 18
    assert batch[2].gradients['x'] == tuple(2 * v for v in batch[0].gradients['x'])
    try:
        engine.differentiate_batch(feed, requests[:1], limits=BatchLimits(forward=5))
    except BatchLimit as error:
        assert error.dimension == 'forward' and error.observed == 6
    else:
        raise AssertionError('accepted a forward quota below actual use')
    try:
        engine.differentiate_batch(feed, requests[:1], limits=BatchLimits(reverse=5))
    except BatchLimit as error:
        assert error.dimension == 'reverse'
    else:
        raise AssertionError('accepted a reverse quota below actual use')
    return {'usage': batch.usage,
            'independent_forward': [item.work.forward_ops for item in singles],
            'gradients': [list(item.gradients['x']) for item in batch[:1]]}

def normalized():
    weight = ((1., -1.), (1., 2.), (0., -2.))
    graph = Program.compile((N('signal', 'input', args=(2,)), N('bias', 'input', args=(3,)),
                             N('dense', 'affine', ('signal', 'bias'), weight),
                             N('probs', 'softmax', ('dense',))), 'probs')
    result = Executor(graph).differentiate({'signal': (1000, -1000), 'bias': (0, 0, 0)},
                                          seed=(0, 1, -1), budget=6)
    assert isclose(sum(result.value), 1) and result.value == (0.5, 0, 0.5)
    assert result.gradients['bias'] == (0.25, 0, -0.25)
    assert result.gradients['signal'] == (0.25, 0.25)
    return {'output': result.value, 'affine_gradient': result.gradients['signal']}


def deep():
    nodes = [N('x', 'input', args=(1,)), N('shift', 'const', args=(1.,))]
    for index in range(1200):
        previous = f'a{index - 1}' if index else 'x'
        nodes.append(N(f'a{index}', 'add', (previous, 'shift')))
    engine = Executor(Program.compile(nodes, 'a1199'))
    result = engine.differentiate({'x': (2.,)}, budget=2)
    assert result.value == (1202.,) and result.gradients['x'] == (1.,)
    assert result.work.peak_activation_cells == 2
    try:
        Program.compile([N('loop', 'sum', ('loop',))], 'loop')
    except ValueError:
        pass
    else:
        raise AssertionError('a cycle reached the interpreter')
    return {'operators': result.work.forward_ops, 'value': result.value[0]}


if __name__ == '__main__':
    workflows = {'fork': run, 'normalized': normalized, 'deep': deep,
                 'batched': batched}
    names = sys.argv[1:] or tuple(workflows)
    print(json.dumps({name: workflows[name]() for name in names}, sort_keys=True))
