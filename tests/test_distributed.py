"""分布式图分区训练的契约测试（stdlib 即可运行，也兼容 pytest）。

运行：
    python3 -B tests/test_distributed.py
    python3 -m pytest tests/test_distributed.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adjbudget import (  # noqa: E402
    ActivationLimit,
    Batch,
    DistributedTrainer,
    ParameterStore,
    Sample,
    TensorNode as N,
    max_abs_difference,
    partition_from_groups,
    reference_batch,
)
from adjbudget.graph import Program  # noqa: E402
from adjbudget.liveness import minimum_operator_cells  # noqa: E402

TOL = 1e-10


# ---------------------------------------------------------------------------
# 图夹具
# ---------------------------------------------------------------------------

def fork_nodes():
    """与 examples.forked_gradient 相同的分叉图：x 为数据，b 为共享参数。"""
    return (
        N('x', 'input', args=(3,)),
        N('b', 'input', args=(3,)),
        N('base', 'add', ('x', 'b')),
        N('clip', 'relu', ('base',)),
        N('squares', 'mul', ('clip', 'clip')),
        N('tail', 'gather', ('squares',), (0, 0, 2)),
        N('combined', 'concat', ('tail', 'base')),
        N('loss', 'sum', ('combined',)),
    )


FORK_PARAMS = {'b': (1.0, 0.0, 1.0)}
FORK_X_ROWS = [
    (1.0, -2.0, 3.0),
    (0.5, 1.5, -1.0),
    (-2.0, 2.0, 0.25),
    (3.0, 0.0, -3.0),
]


def mlp_nodes():
    """带扁平矩阵参数的多层图，含跨端扇出分支。"""
    w1 = tuple(0.1 * (i - 3) for i in range(6))   # 2 -> 3
    b1 = (0.2, -0.1, 0.05)
    w2 = (0.3, -0.2, 0.1)                         # 3 -> 1
    b2 = (0.1,)
    return (
        N('x', 'input', args=(2,)),
        N('w1', 'input', args=(6,)),
        N('b1', 'input', args=(3,)),
        N('d1', 'linear', ('x', 'w1', 'b1')),
        N('h1', 'relu', ('d1',)),
        N('w2', 'input', args=(3,)),
        N('b2', 'input', args=(1,)),
        N('d2', 'linear', ('h1', 'w2', 'b2')),
        N('probe', 'gather', ('h1',), (0, 2)),
        N('joined', 'concat', ('d2', 'probe')),
        N('loss', 'sum', ('joined',)),
    ), {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2}


def normalized_nodes():
    """softmax + affine 图，取一个概率分量的 gather 作为标量损失。"""
    weight = ((1.0, -1.0), (1.0, 2.0), (0.0, -2.0))
    return (
        N('signal', 'input', args=(2,)),
        N('bias', 'input', args=(3,)),
        N('dense', 'affine', ('signal', 'bias'), weight),
        N('probs', 'softmax', ('dense',)),
        N('pick', 'gather', ('probs',), (1,)),
    ), {'bias': (0.25, -0.5, 0.75)}


def make_samples(x_rows, origins, data_name='x', prefix='s'):
    return [
        Sample(id=f'{prefix}{i}', origin=origins[i % len(origins)],
               inputs={data_name: tuple(row)})
        for i, row in enumerate(x_rows)
    ]


def assert_matches_reference(nodes, output, batch, param_names, params, placement,
                             *, budgets=None, microbatch_size=None, groups=None,
                             worker_names=None, tol=TOL):
    trainer = DistributedTrainer(
        nodes, output, placement,
        worker_budgets=budgets, parameter_names=param_names, worker_names=worker_names,
    )
    result = trainer.run(batch, parameters=params,
                         microbatch_size=microbatch_size, groups=groups)
    ref = reference_batch(nodes, output, batch, param_names, params)
    assert abs(result.loss - ref.loss) <= tol * max(1.0, abs(ref.loss)), (
        result.loss, ref.loss)
    assert result.valid_count == ref.valid_count
    assert max_abs_difference(result.parameter_gradients, ref.parameter_gradients) <= tol
    for sample_id, grads in ref.input_gradients.items():
        assert max_abs_difference(result.input_gradients[sample_id], grads) <= tol
    return trainer, result, ref


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def test_fork_single_sample_matches_hand_gradient():
    nodes = fork_nodes()
    batch = Batch([Sample(id='s0', origin='w0', inputs={'x': FORK_X_ROWS[0]})])
    placement = {
        'x': 'w0', 'b': 'w0', 'base': 'w0',
        'clip': 'w1', 'squares': 'w1',
        'tail': 'w2', 'combined': 'w2', 'loss': 'w2',
    }
    _trainer, result, _ref = assert_matches_reference(
        nodes, 'loss', batch, ('b',), FORK_PARAMS, placement)
    assert result.loss == 28.0
    assert result.parameter_gradients['b'] == (9.0, 1.0, 9.0)
    assert result.input_gradients['s0']['x'] == (9.0, 1.0, 9.0)
    # 输入梯度交回样本原始工作端 w0（尽管 x 节点也托管在 w0；另测跨端路由）。
    assert result.gradient_at_worker('w0', 's0', 'x') == (9.0, 1.0, 9.0)


def test_fork_sweep_partitions_and_microbatches():
    nodes = fork_nodes()
    program = Program.compile(nodes, 'loss')
    rows = FORK_X_ROWS
    rng = random.Random(20261209)
    scenarios = [
        ['w0'],
        ['w0', 'w1'],
        ['east', 'west', 'north'],
        [f'n{i}' for i in range(len(program.nodes))],
    ]
    for workers in scenarios:
        if len(workers) == 1:
            placement = {key: workers[0] for key in program.nodes}
        elif workers == ['east', 'west', 'north']:
            placement = {
                'x': 'east', 'b': 'east', 'base': 'east',
                'clip': 'west', 'squares': 'west',
                'tail': 'north', 'combined': 'north', 'loss': 'north',
            }
        else:
            placement = {key: workers[rng.randrange(len(workers))]
                         for key in program.nodes}
        origin_names = tuple(dict.fromkeys(placement.values()))
        batch = Batch(make_samples(rows, origin_names, prefix='s'))
        for mb in (None, 1, 2, 3, 4):
            assert_matches_reference(
                nodes, 'loss', batch, ('b',), FORK_PARAMS, placement,
                microbatch_size=mb)
        # 显式不规则微批分组（含把一行单独成批）。
        assert_matches_reference(
            nodes, 'loss', batch, ('b',), FORK_PARAMS, placement,
            groups=((0, 2), (1,), (3,)))
    # 路由表按样本 origin 分桶，且与 input_gradients 一致。
    placement = {key: f'w{i % 3}' for i, key in enumerate(program.nodes)}
    batch = Batch(make_samples(rows, ['w0', 'w1', 'w2', 'w0'], prefix='s'))
    trainer, result, _ = assert_matches_reference(
        nodes, 'loss', batch, ('b',), FORK_PARAMS, placement)
    for sample in batch.samples:
        routed = result.gradients_by_worker[sample.origin][sample.id]['x']
        assert routed == result.input_gradients[sample.id]['x']
        assert trainer.workers[sample.origin].input_gradient_inbox[sample.id]['x'] == routed


def test_padding_rows_are_excluded():
    nodes = fork_nodes()
    # 6 行：4 个有效 + 2 个填充（全零行 + 任意行，靠 mask 排除）。
    rows = FORK_X_ROWS + [(0.0, 0.0, 0.0), (9.0, 9.0, 9.0)]
    mask = [True, True, True, True, False, False]
    batch = Batch.from_rows(
        {'x': rows}, origins=['w0', 'w1', 'w0', 'w1', 'w0', 'w1'],
        mask=mask, ids=[f'r{i}' for i in range(6)])
    placement = {key: ('w0' if i % 2 == 0 else 'w1')
                 for i, key in enumerate(Program.compile(nodes, 'loss').nodes)}
    trainer, result, ref = assert_matches_reference(
        nodes, 'loss', batch, ('b',), FORK_PARAMS, placement)
    assert result.valid_count == 4 and result.padding_count == 2
    assert result.sample_count == 6 and result.microbatch_count == 1
    # 按 size=2 切（3 个微批，最后一组含填充）结果不变。
    _t2, result2, _r2 = assert_matches_reference(
        nodes, 'loss', batch, ('b',), FORK_PARAMS, placement, microbatch_size=2)
    assert result2.microbatch_count == 3
    # 与“只含有效样本”的批次逐样本一致。
    valid_batch = Batch(make_samples(FORK_X_ROWS, ['w0', 'w1', 'w0', 'w1'], prefix='r'))
    ref_valid = reference_batch(nodes, 'loss', valid_batch, ('b',), FORK_PARAMS)
    assert abs(result.loss - ref_valid.loss) < TOL
    for i in range(4):
        sid = f'r{i}'
        assert max_abs_difference(result.input_gradients[sid],
                                  ref_valid.input_gradients[sid]) <= TOL


def test_mlp_linear_parameters_and_fanout():
    nodes, params = mlp_nodes()
    program = Program.compile(nodes, 'loss')
    rows = [(0.5, -1.0), (-0.75, 2.0), (1.25, 0.25), (0.0, 1.0)]
    param_names = ('w1', 'b1', 'w2', 'b2')
    placements = [
        {key: 'solo' for key in program.nodes},
        {  # 三层切分：输入+第一参数 / 第一线性+relu+第二参数 / 第二线性+分支+损失
            'x': 'w0', 'w1': 'w0', 'b1': 'w0',
            'd1': 'w1', 'h1': 'w1', 'w2': 'w1',
            'b2': 'w2', 'd2': 'w2', 'probe': 'w2', 'joined': 'w2', 'loss': 'w2',
        },
        {key: f'node-{i}' for i, key in enumerate(program.nodes)},
    ]
    for placement in placements:
        origin_names = tuple(dict.fromkeys(placement.values()))
        batch = Batch(make_samples(rows, origin_names, data_name='x', prefix='m'))
        for mb in (None, 1, 2):
            trainer, result, ref = assert_matches_reference(
                nodes, 'loss', batch, param_names, params, placement,
                microbatch_size=mb, tol=1e-9)
        # 参数梯度形状与命名完整。
        for name in param_names:
            assert len(result.parameter_gradients[name]) == program.widths[name]
    # 专门检查扇出消息：把 h1 放 wA，d2 放 wB，probe 放 wC。
    placement = {
        'x': 'wA', 'w1': 'wA', 'b1': 'wA',
        'd1': 'wA', 'h1': 'wA',
        'w2': 'wB', 'b2': 'wB', 'd2': 'wB',
        'probe': 'wC', 'joined': 'wC', 'loss': 'wC',
    }
    batch = Batch(make_samples(rows, ['wA', 'wB', 'wC', 'wA'], data_name='x', prefix='f'))
    trainer, result, _ = assert_matches_reference(
        nodes, 'loss', batch, param_names, params, placement)
    h1_fwd = [r for r in result.messages.records
              if r.direction == 'forward' and r.node == 'h1']
    targets = {(r.source, r.target) for r in h1_fwd}
    assert ('wA', 'wB') in targets and ('wA', 'wC') in targets, targets
    # 反向时 d2 与 probe 两条路径的余切都汇总回 h1 属主端。
    h1_bwd = [r for r in result.messages.records
              if r.direction == 'backward' and r.node == 'h1']
    assert {(r.source, r.target) for r in h1_bwd} >= {('wB', 'wA'), ('wC', 'wA')}
    # 参数梯度交回各自属主工作端信箱。
    assert set(trainer.workers['wA'].parameter_gradients) == {'w1', 'b1'}
    assert set(trainer.workers['wB'].parameter_gradients) == {'w2', 'b2'}
    # 两个样本的输入梯度按 origin 路由到 wA（f0、f3）。
    assert set(trainer.workers['wA'].input_gradient_inbox) == {'f0', 'f3'}
    assert set(trainer.workers['wB'].input_gradient_inbox) == {'f1'}
    assert set(trainer.workers['wC'].input_gradient_inbox) == {'f2'}


def test_normalized_softmax_partition_matches():
    nodes, params = normalized_nodes()
    rows = [(1000.0, -1000.0), (0.1, -0.2), (-1.0, 1.0)]
    batch = Batch(make_samples(rows, ['w0', 'w1', 'w0'], data_name='signal', prefix='z'))
    placement = {
        'signal': 'w0', 'bias': 'w0', 'dense': 'w1',
        'probs': 'w1', 'pick': 'w2',
    }
    _trainer, result, ref = assert_matches_reference(
        nodes, 'pick', batch, ('bias',), params, placement, tol=1e-9)
    # 极端输入的 softmax 数值稳定：第一行概率约 (0.5, 0, 0.5)，pick 取分量1≈0。
    # 分布式结果与整图一致即满足跨算子归一化梯度契约。
    assert abs(result.loss - ref.loss) < TOL


def test_worker_budgets_are_enforced_and_feasible():
    nodes = fork_nodes()
    program = Program.compile(nodes, 'loss')
    single = Batch([Sample(id='s0', origin='w0', inputs={'x': FORK_X_ROWS[0]})])
    multi = Batch(make_samples(FORK_X_ROWS, ['w0', 'w1', 'w0', 'w2'], prefix='b'))
    placement = {
        'x': 'w0', 'b': 'w0', 'base': 'w0',
        'clip': 'w1', 'squares': 'w1',
        'tail': 'w2', 'combined': 'w2', 'loss': 'w2',
    }
    # 每端预算取该片段的算子单元下界：必须可行、峰值不超过预算且梯度仍与整图一致。
    probe = DistributedTrainer(nodes, 'loss', placement, parameter_names=('b',))
    budgets = {name: minimum_operator_cells(worker.program)
               for name, worker in probe.workers.items()}
    trainer, result, _ref = assert_matches_reference(
        nodes, 'loss', multi, ('b',), FORK_PARAMS, placement,
        budgets=budgets, microbatch_size=2)
    for name, work in result.worker_work.items():
        assert work.peak_activation_cells <= budgets[name], (name, work, budgets[name])
    # 单样本手算值在紧预算下不变。
    limited = DistributedTrainer(
        nodes, 'loss', placement, parameter_names=('b',), worker_budgets=budgets)
    res = limited.run(single, parameters=FORK_PARAMS)
    assert res.loss == 28.0
    assert res.parameter_gradients['b'] == (9.0, 1.0, 9.0)
    # 把某端预算压到下界之下：必须抛出 ActivationLimit 且点名具体节点。
    bad_budgets = dict(budgets)
    bad_budgets['w2'] = max(0, budgets['w2'] - 1)
    bad = DistributedTrainer(
        nodes, 'loss', placement, parameter_names=('b',), worker_budgets=bad_budgets)
    try:
        bad.run(single, parameters=FORK_PARAMS)
    except ActivationLimit as exc:
        assert 'combined' in str(exc) or 'loss' in str(exc) or 'tail' in str(exc)
    else:
        raise AssertionError('an infeasible worker budget was accepted')


def test_single_worker_distributed_path_equals_executor():
    nodes = fork_nodes()
    batch = Batch(make_samples(FORK_X_ROWS[:2], ['only'], prefix='q'))
    placement = {key: 'only' for key in Program.compile(nodes, 'loss').nodes}
    trainer, result, ref = assert_matches_reference(
        nodes, 'loss', batch, ('b',), FORK_PARAMS, placement)
    # 单端时没有跨端消息，但仍走分区会话/反传编排。
    assert result.messages.forward_messages == 0
    assert result.messages.backward_messages == 0
    assert trainer.workers['only'].samples_processed == 2


def test_locality_boundaries():
    nodes, params = mlp_nodes()
    program = Program.compile(nodes, 'loss')
    groups = {
        'edge-a': ['x', 'w1', 'b1', 'd1', 'h1'],
        'edge-b': ['w2', 'b2', 'd2'],
        'edge-c': ['probe', 'joined', 'loss'],
    }
    placement = partition_from_groups(program, groups)
    trainer = DistributedTrainer(nodes, 'loss', placement,
                                 parameter_names=('w1', 'b1', 'w2', 'b2'))
    wa, wb, wc = (trainer.workers[n] for n in ('edge-a', 'edge-b', 'edge-c'))
    # 每个工作端的局部程序只含本端节点与端口，不含其他端的算子节点。
    for worker, owned in ((wa, groups['edge-a']), (wb, groups['edge-b']), (wc, groups['edge-c'])):
        for key in owned:
            assert key in worker.program.nodes
        for key in worker.program.nodes:
            assert key in worker.owned_nodes or key in worker.port_keys
        assert all(op in worker.rules for op in
                   {program.nodes[k].op for k in worker.owned_nodes if program.nodes[k].op in {'linear', 'relu', 'gather', 'concat', 'sum'}})
    # edge-b 的 d2 用 linear：其规则表含 linear；edge-c 不含 linear。
    assert 'linear' in wb.rules and 'linear' not in wc.rules
    # 端口把远端父节点带进来（edge-b 的 d2 父节点 h1 在 edge-a）。
    assert '@port:h1' in wb.program.nodes
    # 工作端不能接收不属于自己的参数。
    try:
        wb.push_parameters({'w1': params['w1']})
    except PermissionError:
        pass
    else:
        raise AssertionError('worker accepted a parameter it does not host')
    # 推送本端参数成功。
    wb.push_parameters({'w2': params['w2'], 'b2': params['b2']})
    assert wb.parameter_names == frozenset({'w2', 'b2'})


def test_parameter_version_is_shared_across_microbatches():
    nodes = fork_nodes()
    store = ParameterStore(FORK_PARAMS, version=7)
    batch = Batch(make_samples(FORK_X_ROWS, ['w0'] * 4, prefix='v'))
    placement = {key: 'w0' for key in Program.compile(nodes, 'loss').nodes}
    snap = store.snapshot()
    assert snap.version == 7
    r1 = run_with(nodes, batch, placement, snap, microbatch_size=1)
    r2 = run_with(nodes, batch, placement, snap, microbatch_size=3)
    assert r1.parameter_version == 7 == r2.parameter_version
    assert max_abs_difference(r1.parameter_gradients, r2.parameter_gradients) == 0.0
    assert abs(r1.loss - r2.loss) == 0.0
    # 换一个参数版本（模拟优化器更新）后结果应随之改变。
    store.update({'b': (2.0, -1.0, 0.5)}, version=8)
    r3 = run_with(nodes, batch, placement, store.snapshot(), microbatch_size=2)
    assert r3.parameter_version == 8
    assert max_abs_difference(r1.parameter_gradients, r3.parameter_gradients) > 1e-6


def run_with(nodes, batch, placement, version, microbatch_size):
    return DistributedTrainer(
        nodes, 'loss', placement, parameter_names=('b',)
    ).run(batch, parameter_version=version, microbatch_size=microbatch_size)


def test_error_contracts():
    nodes = fork_nodes()
    batch = Batch([Sample(id='s0', origin='w0', inputs={'x': FORK_X_ROWS[0]})])
    placement = {key: 'w0' for key in Program.compile(nodes, 'loss').nodes}
    # 放置表缺节点。
    bad_placement = dict(placement)
    del bad_placement['loss']
    try:
        DistributedTrainer(nodes, 'loss', bad_placement, parameter_names=('b',))
    except ValueError as exc:
        assert 'loss' in str(exc)
    else:
        raise AssertionError('missing placement accepted')
    # 参数名不是图输入。
    try:
        DistributedTrainer(nodes, 'loss', placement, parameter_names=('nope',))
    except ValueError:
        pass
    else:
        raise AssertionError('unknown parameter accepted')
    # 向量输出不能作为训练损失。
    vec_nodes = (N('signal', 'input', args=(2,)), N('bias', 'input', args=(3,)),
                 N('dense', 'affine', ('signal', 'bias'),
                   ((1.0, -1.0), (1.0, 2.0), (0.0, -2.0))),
                 N('probs', 'softmax', ('dense',)))
    try:
        DistributedTrainer(vec_nodes, 'probs', {'signal': 'w', 'bias': 'w',
                                                'dense': 'w', 'probs': 'w'})
    except ValueError:
        pass
    else:
        raise AssertionError('vector loss output accepted')
    # 全是填充行。
    padded = Batch.from_rows({'x': [(0.0, 0.0, 0.0)]}, origins='w0', mask=[False])
    trainer = DistributedTrainer(nodes, 'loss', placement, parameter_names=('b',))
    try:
        trainer.run(padded, parameters=FORK_PARAMS)
    except ValueError:
        pass
    else:
        raise AssertionError('all-padding batch accepted')
    # 样本来源端不存在。
    bad_origin = Batch([Sample(id='s0', origin='ghost', inputs={'x': FORK_X_ROWS[0]})])
    try:
        trainer.run(bad_origin, parameters=FORK_PARAMS)
    except ValueError as exc:
        assert 'ghost' in str(exc)
    else:
        raise AssertionError('unknown origin worker accepted')
    # 微批分组不覆盖全部行。
    try:
        trainer.run(batch, parameters=FORK_PARAMS, groups=((0,), ()))
    except ValueError:
        pass
    else:
        raise AssertionError('bad microbatch groups accepted')
    # 缺少参数快照。
    try:
        trainer.run(batch)
    except ValueError:
        pass
    else:
        raise AssertionError('missing parameter version accepted')


def test_message_cells_and_routing_structure():
    nodes = fork_nodes()
    batch = Batch(make_samples(FORK_X_ROWS[:3], ['w0', 'w1', 'w0'], prefix='r'))
    placement = {
        'x': 'w0', 'b': 'w0', 'base': 'w0',
        'clip': 'w0', 'squares': 'w1',
        'tail': 'w1', 'combined': 'w2', 'loss': 'w2',
    }
    trainer = DistributedTrainer(nodes, 'loss', placement, parameter_names=('b',))
    result = trainer.run(batch, parameters=FORK_PARAMS, microbatch_size=2)
    # 每个有效样本每条跨端边都有记录；cells 等于向量宽度。
    for record in result.messages.records:
        assert record.cells > 0
        assert record.source != record.target
    assert result.messages.forward_cells == sum(
        r.cells for r in result.messages.records if r.direction == 'forward')
    # 微批数：3 行按 size=2 -> 2 个微批。
    assert result.microbatch_count == 2
    # 每个来源端信箱收到本端样本的全部输入梯度。
    assert set(trainer.workers['w0'].input_gradient_inbox) == {'r0', 'r2'}
    assert set(trainer.workers['w1'].input_gradient_inbox) == {'r1'}


def test_linear_operator_matches_finite_differences():
    from adjbudget import Executor
    from adjbudget.checking import verify_direction

    nodes, params = mlp_nodes()
    program = Program.compile(nodes, 'loss')
    engine = Executor(program)
    feed = {'x': (0.5, -1.0), **params}
    direction = {
        'x': (0.3, -0.7),
        'w1': tuple((i % 5 - 2) * 0.1 for i in range(6)),
        'b1': (0.2, -0.4, 0.1),
        'w2': (0.15, -0.1, 0.25),
        'b2': (0.05,),
    }
    check = verify_direction(engine, feed, direction, step=1e-6)
    assert check.absolute_error < 1e-6, check.absolute_error
    # 紧预算下方向导数同样成立（触发淘汰/重算路径）。
    check_limited = verify_direction(engine, feed, direction, step=1e-6, budget=8)
    assert check_limited.absolute_error < 1e-6, check_limited.absolute_error


def test_groups_style_placement_and_parameter_free_run():
    # placement 写成 {worker: [节点...]} 分组形式也应被接受。
    nodes = fork_nodes()
    groups = {
        'w0': ['x', 'b', 'base'],
        'w1': ['clip', 'squares'],
        'w2': ['tail', 'combined', 'loss'],
    }
    batch = Batch([Sample(id='g0', origin='w1', inputs={'x': FORK_X_ROWS[0]})])
    trainer = DistributedTrainer(nodes, 'loss', groups, parameter_names=('b',))
    assert trainer.worker_names == ('w0', 'w1', 'w2')
    result = trainer.run(batch, parameters=FORK_PARAMS)
    assert result.loss == 28.0
    assert result.parameter_gradients['b'] == (9.0, 1.0, 9.0)
    assert result.gradient_at_worker('w1', 'g0', 'x') == (9.0, 1.0, 9.0)

    # 没有命名参数的纯数据图：run(batch) 不需传参数快照。
    chain = [N('x', 'input', args=(1,)), N('shift', 'const', args=(1.0,))]
    for i in range(5):
        chain.append(N(f'a{i}', 'add', (f'a{i-1}' if i else 'x', 'shift')))
    placement = {n.key: ('w0' if n.key in ('x', 'shift', 'a0', 'a1', 'a2') else 'w1')
                 for n in chain}
    cbatch = Batch([Sample(id='c0', origin='w1', inputs={'x': (2.0,)})])
    ct = DistributedTrainer(tuple(chain), 'a4', placement)
    cres = ct.run(cbatch)
    assert cres.loss == 7.0 and cres.parameter_gradients == {}
    assert cres.input_gradients['c0']['x'] == (1.0,)

    # 显式声明的空闲工作端不应导致构造失败。
    idle = DistributedTrainer(
        nodes, 'loss',
        {'x': 'w0', 'b': 'w0', 'base': 'w0', 'clip': 'w0', 'squares': 'w0',
         'tail': 'w0', 'combined': 'w0', 'loss': 'w0'},
        parameter_names=('b',), worker_names=('w0', 'idle'))
    assert 'idle' in idle.workers and idle.workers['idle'].owned_nodes == frozenset()


def _run_all():
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith('test_') and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f'FAIL {name}')
            import traceback
            traceback.print_exc()
        else:
            print(f'PASS {name}')
    print(f'\n{len(tests) - failed}/{len(tests)} tests passed')
    return failed


if __name__ == '__main__':
    sys.exit(1 if _run_all() else 0)
