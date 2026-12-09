"""分布式图分区训练示例。

演示在“一张图拆给多个工作端、样本可分微批、含填充行、每端有独立激活额度”
的部署下，返回：

* 有效样本的平均损失；
* 命名共享参数的梯度（按有效样本数平均）；
* 每个样本的输入梯度，并按样本原始所在工作端路由回该端信箱。

所有场景都与持有完整图的 ``Executor`` 逐样本黄金结果对照，且遍历多种拆分
位置与微批切分，数值必须一致。

运行：
    python3 -B -m examples.distributed_training fork
    python3 -B -m examples.distributed_training padding
    python3 -B -m examples.distributed_training budget
    python3 -B -m examples.distributed_training mlp
    python3 -B -m examples.distributed_training            # 全部
"""

import json
import sys
from dataclasses import asdict

from adjbudget import (
    ActivationLimit,
    Batch,
    DistributedTrainer,
    Executor,
    ParameterStore,
    Sample,
    TensorNode as N,
    max_abs_difference,
    reference_batch,
)
from adjbudget.checking import verify_direction
from adjbudget.graph import Program
from adjbudget.liveness import minimum_operator_cells


# ---------------------------------------------------------------------------
# 图与固定数据
# ---------------------------------------------------------------------------

def fork_nodes():
    """分叉图：x 是逐样本数据输入，b 是命名共享参数；base/clip 等中间值跨端扇出。"""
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


FORK_PARAMETERS = {'b': (1.0, 0.0, 1.0)}
FORK_ROWS = [
    (1.0, -2.0, 3.0),
    (0.5, 1.5, -1.0),
    (-2.0, 2.0, 0.25),
    (3.0, 0.0, -3.0),
]
FORK_ORIGINS = ('w0', 'w1', 'w0', 'w2')

FORK_PLACEMENT = {
    'x': 'w0', 'b': 'w0', 'base': 'w0',
    'clip': 'w1', 'squares': 'w1',
    'tail': 'w2', 'combined': 'w2', 'loss': 'w2',
}


def mlp_fixture():
    """带扁平矩阵命名参数的小网络：linear(x, w1, b1) -> relu -> linear ->
    与 gather 分支 concat 后 sum 成标量损失。"""
    nodes = (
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
    )
    parameters = {
        'w1': (0.1, -0.3, 0.2, 0.4, -0.1, 0.05),
        'b1': (0.2, -0.1, 0.05),
        'w2': (0.3, -0.2, 0.1),
        'b2': (0.1,),
    }
    rows = [(0.5, -1.0), (-0.75, 2.0), (1.25, 0.25), (0.0, 1.0)]
    return nodes, parameters, rows


def _batch(rows, origins, data_name='x', prefix='s'):
    return Batch([
        Sample(id=f'{prefix}{i}', origin=origins[i % len(origins)],
               inputs={data_name: tuple(row)})
        for i, row in enumerate(rows)
    ])


def _sweep(nodes, output, rows, param_names, parameters, placements, microbatches):
    """对所有拆分 x 微批组合跑分布式与整图对照，返回最大误差。

    每个拆分使用来源端名与该放置方案工作端一致的批次（样本行与 id 固定）。
    """
    worst_param = 0.0
    worst_input = 0.0
    for placement in placements:
        origin_names = tuple(dict.fromkeys(placement.values()))
        batch = _batch(rows, origin_names, prefix='f')
        reference = reference_batch(nodes, output, batch, param_names, parameters)
        for mb in microbatches:
            trainer = DistributedTrainer(nodes, output, placement,
                                         parameter_names=param_names)
            result = trainer.run(batch, parameters=parameters, microbatch_size=mb)
            assert abs(result.loss - reference.loss) < 1e-9
            worst_param = max(worst_param,
                              max_abs_difference(result.parameter_gradients,
                                                reference.parameter_gradients))
            for sample_id, grads in reference.input_gradients.items():
                worst_input = max(
                    worst_input,
                    max_abs_difference(result.input_gradients[sample_id], grads))
    return worst_param, worst_input


# ---------------------------------------------------------------------------
# 场景
# ---------------------------------------------------------------------------

def fork():
    nodes = fork_nodes()
    batch = _batch(FORK_ROWS, FORK_ORIGINS, prefix='f')

    # 单样本手算核对：x=(1,-2,3), b=(1,0,1) 时损失 28，x 与 b 梯度均为 (9,1,9)。
    single = Batch([Sample(id='hand', origin='w0', inputs={'x': FORK_ROWS[0]})])
    trainer = DistributedTrainer(nodes, 'loss', FORK_PLACEMENT,
                                 parameter_names=('b',))
    hand = trainer.run(single, parameters=FORK_PARAMETERS)
    assert hand.loss == 28.0
    assert hand.parameter_gradients['b'] == (9.0, 1.0, 9.0)
    assert hand.input_gradients['hand']['x'] == (9.0, 1.0, 9.0)
    assert hand.gradient_at_worker('w0', 'hand', 'x') == (9.0, 1.0, 9.0)

    # 整批 + 多种拆分/微批切分对照整图。
    program = Program.compile(nodes, 'loss')
    placements = [
        {key: 'w0' for key in program.nodes},
        FORK_PLACEMENT,
        {key: f'node-{i}' for i, key in enumerate(program.nodes)},
    ]
    worst_param, worst_input = _sweep(
        nodes, 'loss', FORK_ROWS, ('b',), FORK_PARAMETERS,
        placements, (None, 1, 2, 3, 4))

    result = trainer.run(batch, parameters=FORK_PARAMETERS, microbatch_size=2)
    reference = reference_batch(nodes, 'loss', batch, ('b',), FORK_PARAMETERS)
    assert max_abs_difference(result.parameter_gradients,
                             reference.parameter_gradients) < 1e-12
    assert all(
        max_abs_difference(result.input_gradients[sid],
                           reference.input_gradients[sid]) < 1e-12
        for sid in reference.input_gradients)
    assert result.valid_count == 4 and result.padding_count == 0
    assert result.microbatch_count == 2

    # 扇出证据：base 同时发往 w1（clip）与 w2（combined）；h... 本图为 base。
    base_fwd = {(r.source, r.target) for r in result.messages.records
                if r.direction == 'forward' and r.node == 'base'}
    assert ('w0', 'w1') in base_fwd and ('w0', 'w2') in base_fwd, base_fwd

    return {
        'single_sample': {
            'loss': hand.loss,
            'parameter_gradient_b': list(hand.parameter_gradients['b']),
            'input_gradient_x': list(hand.input_gradients['hand']['x']),
        },
        'batch': {
            'loss_mean': result.loss,
            'loss_sum': result.loss_sum,
            'valid_samples': result.valid_count,
            'microbatches': result.microbatch_count,
            'parameter_gradient_b_mean': list(result.parameter_gradients['b']),
            'per_sample_input_gradient_x': {
                sid: list(grads['x']) for sid, grads in result.input_gradients.items()
            },
            'input_gradients_routed_by_worker': {
                worker: {sid: list(grads['x']) for sid, grads in samples.items()}
                for worker, samples in result.gradients_by_worker.items()
            },
            'cross_worker_forward_messages': result.messages.forward_messages,
            'cross_worker_backward_messages': result.messages.backward_messages,
            'fanout_edges_base': sorted(f'{s}->{t}' for s, t in base_fwd),
            'max_abs_diff_vs_full_graph': {
                'parameter': worst_param, 'input': worst_input},
            'worker_work': {name: asdict(work)
                            for name, work in result.worker_work.items()},
        },
    }


def padding():
    nodes = fork_nodes()
    # 6 行：前 4 行有效，后 2 行是填充行（内容任意，由 mask 标记）。
    rows = FORK_ROWS + [(0.0, 0.0, 0.0), (7.0, -7.0, 7.0)]
    mask = (True, True, True, True, False, False)
    batch = Batch.from_rows(
        {'x': rows}, origins=('w0', 'w1', 'w0', 'w1', 'w0', 'w1'),
        mask=mask, ids=[f'p{i}' for i in range(6)])
    placement = {
        'x': 'w0', 'b': 'w0', 'base': 'w0', 'clip': 'w1', 'squares': 'w1',
        'tail': 'w2', 'combined': 'w2', 'loss': 'w2',
    }
    trainer = DistributedTrainer(nodes, 'loss', placement,
                                 parameter_names=('b',))
    result = trainer.run(batch, parameters=FORK_PARAMETERS, microbatch_size=2)
    reference = reference_batch(nodes, 'loss', batch, ('b',), FORK_PARAMETERS)

    assert result.valid_count == 4 and result.padding_count == 2
    assert abs(result.loss - reference.loss) < 1e-12
    assert max_abs_difference(result.parameter_gradients,
                              reference.parameter_gradients) < 1e-12
    # 填充行没有任何样本梯度条目。
    assert set(result.input_gradients) == {'p0', 'p1', 'p2', 'p3'}
    # 与“只有 4 个有效样本”的批次结果完全相同。
    clean = _batch(FORK_ROWS, ('w0', 'w1', 'w0', 'w1'), prefix='p')
    clean_result = trainer.run(clean, parameters=FORK_PARAMETERS)
    assert result.loss == clean_result.loss
    assert result.parameter_gradients['b'] == clean_result.parameter_gradients['b']
    for i in range(4):
        assert result.input_gradients[f'p{i}']['x'] == \
               clean_result.input_gradients[f'p{i}']['x']

    return {
        'rows_total': 6,
        'valid': result.valid_count,
        'padding_ignored': result.padding_count,
        'mean_loss': result.loss,
        'parameter_gradient_b': list(result.parameter_gradients['b']),
        'max_abs_diff_vs_full_graph': max(
            max_abs_difference(result.parameter_gradients,
                              reference.parameter_gradients),
            max(max_abs_difference(result.input_gradients[sid],
                                   reference.input_gradients[sid])
                for sid in reference.input_gradients)),
    }


def budget():
    nodes = fork_nodes()
    batch = _batch(FORK_ROWS, FORK_ORIGINS, prefix='b')
    placement = FORK_PLACEMENT
    probe = DistributedTrainer(nodes, 'loss', placement, parameter_names=('b',))
    # 每端额度取该端局部片段的算子激活单元下界（含该端所有算子的
    # “输出 + 本端算子父节点”峰值需求；端口消息按输入计量，不在额度内）。
    budgets = {name: minimum_operator_cells(worker.program)
               for name, worker in probe.workers.items()}

    limited = DistributedTrainer(nodes, 'loss', placement,
                                 parameter_names=('b',), worker_budgets=budgets)
    result = limited.run(batch, parameters=FORK_PARAMETERS, microbatch_size=2)
    reference = reference_batch(nodes, 'loss', batch, ('b',), FORK_PARAMETERS)
    assert abs(result.loss - reference.loss) < 1e-12
    assert max_abs_difference(result.parameter_gradients,
                              reference.parameter_gradients) < 1e-12
    assert all(
        max_abs_difference(result.input_gradients[sid],
                           reference.input_gradients[sid]) < 1e-12
        for sid in reference.input_gradients)
    for name, work in result.worker_work.items():
        assert work.peak_activation_cells <= budgets[name], (name, work, budgets[name])

    # 额度低于该端必需激活时，必须报告具体节点。
    bad_budgets = dict(budgets)
    bad_budgets['w2'] = max(0, budgets['w2'] - 1)
    failing = DistributedTrainer(nodes, 'loss', placement,
                                 parameter_names=('b',), worker_budgets=bad_budgets)
    reported_node = None
    try:
        failing.run(Batch([Sample(id='one', origin='w0', inputs={'x': FORK_ROWS[0]})]),
                    parameters=FORK_PARAMETERS)
    except ActivationLimit as exc:
        text = str(exc)
        for candidate in ('combined', 'loss', 'tail'):
            if candidate in text:
                reported_node = candidate
                break
        assert reported_node is not None, text
    else:
        raise AssertionError('预算无法容纳必需激活时未报告失败')

    return {
        'per_worker_budget_cells': budgets,
        'per_worker_work': {name: asdict(work)
                             for name, work in result.worker_work.items()},
        'peaks_within_quota': all(
            work.peak_activation_cells <= budgets[name]
            for name, work in result.worker_work.items()),
        'infeasible_budget_w2': bad_budgets['w2'],
        'reported_node': reported_node,
        'loss': result.loss,
    }


def mlp():
    nodes, parameters, rows = mlp_fixture()
    program = Program.compile(nodes, 'loss')

    # 新算子 linear 的方向梯度与中心差分一致（走完整 Executor）。
    engine = Executor(program)
    feed = {'x': rows[0], **parameters}
    direction = {
        'x': (0.3, -0.7),
        'w1': tuple((i % 5 - 2) * 0.1 for i in range(6)),
        'b1': (0.2, -0.4, 0.1),
        'w2': (0.15, -0.1, 0.25),
        'b2': (0.05,),
    }
    check = verify_direction(engine, feed, direction, step=1e-6)
    assert check.absolute_error < 1e-6, check.absolute_error

    origins = ('wA', 'wB', 'wC', 'wA')
    batch = _batch(rows, origins, data_name='x', prefix='m')
    param_names = ('w1', 'b1', 'w2', 'b2')
    placement = {
        'x': 'wA', 'w1': 'wA', 'b1': 'wA',
        'd1': 'wA', 'h1': 'wA',
        'w2': 'wB', 'b2': 'wB', 'd2': 'wB',
        'probe': 'wC', 'joined': 'wC', 'loss': 'wC',
    }
    store = ParameterStore(parameters, version='mlp-v1')
    trainer = DistributedTrainer(nodes, 'loss', placement, parameter_names=param_names)
    result = trainer.run(batch, parameter_version=store.snapshot(), microbatch_size=1)
    reference = reference_batch(nodes, 'loss', batch, param_names, parameters)
    assert abs(result.loss - reference.loss) < 1e-9
    assert max_abs_difference(result.parameter_gradients,
                              reference.parameter_gradients) < 1e-9
    assert all(
        max_abs_difference(result.input_gradients[sid],
                           reference.input_gradients[sid]) < 1e-9
        for sid in reference.input_gradients)

    # 同一参数版本下换成不同微批切分，结果逐位一致（聚合与分组无关）。
    other = trainer.run(batch, parameter_version=store.snapshot(), microbatch_size=3)
    assert other.loss == result.loss
    assert dict(other.parameter_gradients) == dict(result.parameter_gradients)

    return {
        'direction_check_absolute_error': check.absolute_error,
        'parameter_version': result.parameter_version,
        'mean_loss': result.loss,
        'parameter_gradients': {
            name: list(value) for name, value in result.parameter_gradients.items()},
        'input_gradient_x_by_sample': {
            sid: list(grads['x']) for sid, grads in result.input_gradients.items()},
        'routed_to_origin_workers': {
            worker: sorted(samples) for worker, samples
            in result.gradients_by_worker.items()},
        'fanout_h1_forward_targets': sorted({
            f'{r.source}->{r.target}' for r in result.messages.records
            if r.direction == 'forward' and r.node == 'h1'}),
        'max_abs_diff_vs_full_graph': {
            'parameter': max_abs_difference(result.parameter_gradients,
                                            reference.parameter_gradients),
            'input': max(max_abs_difference(result.input_gradients[sid],
                                            reference.input_gradients[sid])
                         for sid in reference.input_gradients),
        },
    }


WORKFLOWS = {'fork': fork, 'padding': padding, 'budget': budget, 'mlp': mlp}


if __name__ == '__main__':
    names = sys.argv[1:] or tuple(WORKFLOWS)
    unknown = [name for name in names if name not in WORKFLOWS]
    if unknown:
        raise SystemExit(f'unknown scenario(s): {unknown}; choose from {sorted(WORKFLOWS)}')
    print(json.dumps({name: WORKFLOWS[name]() for name in names},
                     sort_keys=True, indent=2, default=str))
