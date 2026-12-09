"""多工作端图分区训练执行层。

部署模型
--------
训练方持有一张命名节点 DAG（与 :class:`adjbudget.graph.Program` 同构），
并通过 ``placement`` 把每个节点托管给一个工作端。每个 :class:`Worker` 只
拿到本端节点编译出的局部片段：本端算子规则子集、本端参数以及若干**端口
叶子**（代表从其他工作端收到的前向向量）。工作端看不到全局图、其他端的
算子或参数。

一个训练批次由若干 :class:`Sample` 组成；样本可带 ``valid=False`` 的填充
行。整批只使用一个 :class:`ParameterVersion` 快照，微批划分只改变调度分
组，不改变任何数值。

执行方式与单进程 ``Executor`` 完全同构：

* 前向按全局拓扑序驱动；跨端边把父节点向量作为端口消息投递到子节点所在
  工作端，同一个中间值可广播给多个下游端；
* 反传按全局逆拓扑序驱动；每条算子的局部 VJP 仍在托管该算子的工作端内
  执行，共享节点的余切在其属主工作端累加，跨端余切以反向消息回传；
* 每个样本在每个工作端使用独立的 :class:`~adjbudget.execution.Interpreter`
  与会话，激活仍走该端自己的 :class:`~adjbudget.plan.Retention` /
  :class:`~adjbudget.residency.Workspace` 预算机制。

聚合契约
~~~~~~~~
设有效样本数为 V，样本 s 的标量损失为 L_s：

* 平均损失 = ``sum(L_s) / V``（填充行与无效样本完全不参与）；
* 命名共享参数 p 的梯度 = ``sum_s dL_s/dp / V``；
* 每个样本的输入梯度是该样本自身损失对其数据输入的梯度（不除以 V），
  并按 ``Sample.origin`` 交回样本原来所在的工作端信箱。

无论图在哪里拆分、样本如何切微批，结果都与用完整 ``Executor`` 逐样本处理
同一批次（见 :func:`reference_batch`）一致。
"""

from dataclasses import dataclass, field
from math import fsum
from types import MappingProxyType
from typing import Mapping, Sequence

from .activity import derivative_region
from .cotangents import Cotangents
from .definition import TensorNode
from .engine import Executor
from .execution import Interpreter
from .graph import Program
from .metrics import Work
from .plan import Retention
from .primitives import RULES
from .residency import ActivationLimit, Workspace
from .shape import infer_widths
from .vector import finite_vector

PORT_PREFIX = '@port:'


# ---------------------------------------------------------------------------
# 批次、样本与参数版本
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Sample:
    """一个样本。

    ``inputs`` 只包含该样本的数据输入（按图中 input 节点名索引的浮点向量）；
    ``origin`` 是样本原始所在的工作端名，该样本的输入梯度最终交回这里；
    ``valid=False`` 表示填充行，不参与损失与梯度。
    """

    id: str | None = None
    origin: str = 'worker-0'
    inputs: dict[str, tuple[float, ...]] = field(default_factory=dict)
    valid: bool = True


class Batch:
    """一批样本（可含填充行）。构造后样本 id 唯一、输入均规范化为浮点元组。"""

    def __init__(self, samples: Sequence[Sample], name: str = 'batch'):
        if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
            raise TypeError('Batch expects a sequence of Sample')
        normalized = []
        seen = set()
        for index, sample in enumerate(samples):
            if not isinstance(sample, Sample):
                raise TypeError(f'batch row {index} is not a Sample')
            sample_id = sample.id if sample.id is not None else f'sample-{index}'
            if sample_id in seen:
                raise ValueError(f'duplicate sample id {sample_id!r}')
            seen.add(sample_id)
            inputs = {
                name: tuple(float(value) for value in vector)
                for name, vector in sample.inputs.items()
            }
            normalized.append(Sample(sample_id, sample.origin, inputs, sample.valid))
        self.name = name
        self.samples: tuple[Sample, ...] = tuple(normalized)

    def __len__(self):
        return len(self.samples)

    @classmethod
    def from_rows(cls, inputs: Mapping[str, Sequence[Sequence[float]]], *,
                  origins: str | Sequence[str],
                  mask: Sequence[bool] | None = None,
                  ids: Sequence[str] | None = None,
                  name: str = 'padded-batch') -> 'Batch':
        """从按列组织的填充矩阵构造批次。

        ``inputs[name][row]`` 是第 row 行在命名输入 ``name`` 上的向量；
        ``mask[row]`` 为 True 表示有效行，False 表示填充行（对应行内容被
        忽略）。``origins`` 可为单个工作端名（所有行同属一端）或逐行序列。
        """
        columns = {name: list(rows) for name, rows in inputs.items()}
        if not columns:
            raise ValueError('Batch.from_rows requires at least one input column')
        count = len(next(iter(columns.values())))
        if any(len(rows) != count for rows in columns.values()):
            raise ValueError('all input columns must have the same row count')
        if mask is None:
            mask = (True,) * count
        mask = tuple(bool(flag) for flag in mask)
        if len(mask) != count:
            raise ValueError('mask length must match the number of rows')
        if isinstance(origins, str):
            origin_list = [origins] * count
        else:
            origin_list = tuple(origins)
            if len(origin_list) != count:
                raise ValueError('origins length must match the number of rows')
        if ids is not None and len(ids) != count:
            raise ValueError('ids length must match the number of rows')
        samples = []
        for row in range(count):
            samples.append(Sample(
                id=ids[row] if ids is not None else f'row-{row}',
                origin=origin_list[row],
                inputs={name: tuple(column[row]) for name, column in columns.items()},
                valid=mask[row],
            ))
        return cls(samples, name=name)


@dataclass(frozen=True, slots=True)
class ParameterVersion:
    """不可变的参数版本快照；整批所有微批共用同一个对象。"""

    version: object
    values: Mapping[str, tuple[float, ...]]

    @classmethod
    def create(cls, values: Mapping[str, Sequence[float]], version: object = None) -> 'ParameterVersion':
        frozen = MappingProxyType({
            name: tuple(float(value) for value in vector) for name, vector in values.items()
        })
        return cls(version, frozen)


class ParameterStore:
    """按版本持有命名共享参数；训练批次开始时取快照，优化器更新后再开新版本。"""

    def __init__(self, values: Mapping[str, Sequence[float]], version: object = 0):
        self._values = {
            name: tuple(float(value) for value in vector) for name, vector in values.items()
        }
        self.version = version

    def snapshot(self, version: object = None) -> ParameterVersion:
        return ParameterVersion.create(self._values, self.version if version is None else version)

    def update(self, values: Mapping[str, Sequence[float]], version: object = None) -> ParameterVersion:
        self._values = {
            name: tuple(float(value) for value in vector) for name, vector in values.items()
        }
        if version is not None:
            self.version = version
        return self.snapshot()


def coerce_batch(batch: Batch | Sequence[Sample]) -> Batch:
    if isinstance(batch, Batch):
        return batch
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        return Batch(batch)
    raise TypeError('run() expects a Batch or a sequence of Sample')


# ---------------------------------------------------------------------------
# 消息记录与结果
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class MessageRecord:
    sample_id: str
    direction: str          # 'forward' 或 'backward'
    node: str               # 被传输的全局节点（中间值或余切所属节点）
    source: str             # 发送工作端
    target: str             # 接收工作端
    cells: int              # 向量浮点单元数


@dataclass(slots=True)
class MessageReport:
    forward_messages: int = 0
    backward_messages: int = 0
    forward_cells: int = 0
    backward_cells: int = 0
    records: tuple[MessageRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class DistributedResult:
    loss: float
    loss_sum: float
    valid_count: int
    padding_count: int
    sample_count: int
    microbatch_count: int
    parameter_version: object
    parameter_gradients: Mapping[str, tuple[float, ...]]
    input_gradients: Mapping[str, Mapping[str, tuple[float, ...]]]
    gradients_by_worker: Mapping[str, Mapping[str, Mapping[str, tuple[float, ...]]]]
    worker_work: Mapping[str, Work]
    messages: MessageReport

    def input_gradient(self, sample_id: str, name: str) -> tuple[float, ...]:
        return self.input_gradients[sample_id][name]

    @property
    def mean_loss(self) -> float:
        """``loss`` 的语义别名：有效样本的平均损失。"""
        return self.loss

    @property
    def input_gradients_by_worker(self) -> Mapping[str, Mapping[str, Mapping[str, tuple[float, ...]]]]:
        """``gradients_by_worker`` 的语义别名：按样本原始工作端分桶的输入梯度。"""
        return self.gradients_by_worker

    def gradient_at_worker(self, worker: str, sample_id: str, name: str) -> tuple[float, ...]:
        """取交回指定工作端的某个样本输入梯度。"""
        return self.gradients_by_worker[worker][sample_id][name]

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return {
            'loss': self.loss,
            'loss_sum': self.loss_sum,
            'valid_count': self.valid_count,
            'padding_count': self.padding_count,
            'sample_count': self.sample_count,
            'microbatch_count': self.microbatch_count,
            'parameter_version': self.parameter_version,
            'parameter_gradients': {
                name: list(value) for name, value in self.parameter_gradients.items()
            },
            'input_gradients': {
                sample_id: {name: list(value) for name, value in grads.items()}
                for sample_id, grads in self.input_gradients.items()
            },
            'gradients_by_worker': {
                worker: {
                    sample_id: {name: list(value) for name, value in grads.items()}
                    for sample_id, grads in samples.items()
                }
                for worker, samples in self.gradients_by_worker.items()
            },
            'worker_work': {name: asdict(work) for name, work in self.worker_work.items()},
            'messages': asdict(self.messages),
        }


@dataclass(frozen=True, slots=True)
class ReferenceResult:
    """完整图逐样本处理同一批的黄金结果。"""

    loss: float
    loss_sum: float
    valid_count: int
    parameter_gradients: Mapping[str, tuple[float, ...]]
    input_gradients: Mapping[str, Mapping[str, tuple[float, ...]]]


# ---------------------------------------------------------------------------
# 图分区
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class WorkerFragment:
    name: str
    hosted_keys: tuple[str, ...]
    port_local_to_global: Mapping[str, str]   # 本端端口键 -> 全局源节点键
    program: Program


def _topological_order(table: Mapping[str, TensorNode]) -> tuple[str, ...]:
    """对片段内全部节点做拓扑排序并检测环/悬空父节点。"""
    indegree = {key: 0 for key in table}
    children = {key: [] for key in table}
    for key, node in table.items():
        for parent in node.parents:
            if parent not in table:
                raise ValueError(f'fragment node {key!r} references undefined parent {parent!r}')
            indegree[key] += 1
            children[parent].append(key)
    ready = sorted(key for key, degree in indegree.items() if degree == 0)
    order = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
        ready.sort()
    if len(order) != len(table):
        raise ValueError('cycle detected inside a worker fragment')
    return tuple(order)


class GraphPartition:
    """全局节点 -> 工作端放置方案，以及每个工作端的局部编译片段。"""

    def __init__(self, program: Program, placement: Mapping[str, str],
                 worker_names: Sequence[str], fragments: Mapping[str, WorkerFragment]):
        self.program = program
        self.placement = MappingProxyType(dict(placement))
        self.worker_names = tuple(worker_names)
        self.fragments = MappingProxyType(dict(fragments))
        self._port_index = MappingProxyType({
            name: MappingProxyType({
                global_key: local_key
                for local_key, global_key in fragment.port_local_to_global.items()
            })
            for name, fragment in fragments.items()
        })

    @classmethod
    def build(cls, program: Program, placement: Mapping[str, str],
              worker_names: Sequence[str] | None = None) -> 'GraphPartition':
        missing = set(program.nodes) - set(placement)
        extra = set(placement) - set(program.nodes)
        if missing:
            raise ValueError(f'placement does not cover nodes: {sorted(missing)}')
        if extra:
            raise ValueError(f'placement references unknown nodes: {sorted(extra)}')
        if worker_names is None:
            worker_names = tuple(dict.fromkeys(placement[key] for key in program.order))
        else:
            worker_names = tuple(worker_names)
            unknown = set(placement.values()) - set(worker_names)
            if unknown:
                raise ValueError(f'placement references workers not in worker_names: {sorted(unknown)}')
        by_worker = {name: [] for name in worker_names}
        for key in program.order:
            by_worker[placement[key]].append(key)

        fragments = {}
        for name in worker_names:
            hosted = tuple(by_worker[name])
            port_global_to_local: dict[str, str] = {}
            local_nodes = []
            for key in hosted:
                node = program.nodes[key]
                rewritten_parents = []
                for parent in node.parents:
                    if placement[parent] == name:
                        rewritten_parents.append(parent)
                        continue
                    port_key = port_global_to_local.get(parent)
                    if port_key is None:
                        port_key = PORT_PREFIX + parent
                        if port_key in program.nodes or port_key in port_global_to_local.values():
                            raise ValueError(f'port key collision for remote node {parent!r}')
                        port_global_to_local[parent] = port_key
                    rewritten_parents.append(port_key)
                local_nodes.append(TensorNode(
                    key=key, op=node.op, parents=tuple(rewritten_parents), args=node.args,
                ))
            for global_parent, port_key in port_global_to_local.items():
                local_nodes.append(TensorNode(
                    key=port_key, op='input', args=(program.widths[global_parent],),
                ))
            table = {node.key: node for node in local_nodes}
            order = _topological_order(table)
            widths = infer_widths(table, order)
            local_inputs = tuple(key for key in order if table[key].op == 'input')
            # 没有单一根输出：Program.output 只承载元数据，驱动按全局序逐节点进行。
            if hosted:
                local_output = hosted[-1]
            elif port_global_to_local:
                local_output = next(iter(port_global_to_local.values()))
            else:
                local_output = ''  # 显式声明但没有任何节点的空闲工作端
            local_program = Program(
                nodes=MappingProxyType(table),
                widths=MappingProxyType(widths),
                order=order,
                output=local_output,
                inputs=local_inputs,
            )
            fragments[name] = WorkerFragment(
                name=name,
                hosted_keys=hosted,
                port_local_to_global=MappingProxyType(
                    {port_key: global_key for global_key, port_key in port_global_to_local.items()}
                ),
                program=local_program,
            )
        return cls(program, placement, worker_names, fragments)
    def port_key(self, worker: str, global_source: str) -> str:
        """跨端边在目标工作端片段中的端口键。"""
        try:
            return self._port_index[worker][global_source]
        except KeyError:
            raise KeyError(
                f'worker {worker!r} has no inbound port for node {global_source!r}'
            ) from None

    def global_key(self, worker: str, local_key: str) -> str:
        """把工作端局部节点/端口键还原为全局节点键。"""
        return self.fragments[worker].port_local_to_global.get(local_key, local_key)


def partition_from_groups(program: Program,
                          groups: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """由 ``{工作端: [本端节点键...]}`` 分组生成 node->worker 放置表。"""
    placement = {}
    for worker, keys in groups.items():
        for key in keys:
            if key in placement:
                raise ValueError(f'node {key!r} is assigned to multiple workers')
            placement[key] = worker
    return placement


def coerce_placement(program: Program,
                     placement: Mapping[str, str] | Mapping[str, Sequence[str]]) -> dict[str, str]:
    """接受两种放置写法：

    * node -> worker：``{'loss': 'w2', ...}``（规范形式）；
    * worker -> 节点列表：``{'w0': ['x', 'b', 'base'], ...}``（按端分组）。
    """
    if not isinstance(placement, Mapping):
        raise TypeError('placement must be a mapping of node->worker or worker->nodes')
    if placement:
        first_value = next(iter(placement.values()))
        if isinstance(first_value, (tuple, list, set, frozenset)):
            groups = {
                worker: tuple(keys) for worker, keys in placement.items()
            }
            return partition_from_groups(program, groups)
    return dict(placement)


# ---------------------------------------------------------------------------
# 工作端（ locality 边界）与会话
# ---------------------------------------------------------------------------

class WorkerSession:
    """单个样本在一个工作端上的一次前向+反传上下文。"""

    __slots__ = ('worker', 'work', 'interpreter', 'cotangents')

    def __init__(self, worker: 'Worker', work: Work,
                 interpreter: object, cotangents: Cotangents):
        self.worker = worker
        self.work = work
        self.interpreter = interpreter
        self.cotangents = cotangents

    def deliver_port(self, port_key: str, vector: tuple[float, ...]) -> None:
        """投递一条来自其他工作端的前向向量消息。"""
        self.interpreter.leaves[port_key] = vector

    def forward(self, key: str) -> tuple[float, ...]:
        self.interpreter.require(key, set())
        return self.interpreter.value(key)

    def vjp(self, key: str, seed: tuple[float, ...]):
        """在本端执行托管算子的局部向量-雅可比积，返回与（改写后的）父节点
        对齐的 ``(局部父键, 贡献向量)`` 序列。"""
        program = self.worker.program
        node = program.nodes[key]
        rule = self.worker.rules[node.op]
        live = set()
        reads = []
        for index in rule.reads:
            needed = key if index == -1 else node.parents[index]
            reads.append(self.interpreter.require(needed, live))
            live.add(needed)
        widths = tuple(program.widths[parent] for parent in node.parents)
        contributions = rule.pullback(seed, tuple(reads), node.args, widths)
        self.work.reverse_ops += 1
        return tuple(zip(node.parents, contributions, strict=True))

    def leaf_gradient(self, key: str):
        return self.cotangents.withdraw(key)


class Worker:
    """一个工作端：只持有本端片段、本端算子规则子集和本端参数。"""

    def __init__(self, name: str, fragment: WorkerFragment, *,
                 budget: int | None = None,
                 parameter_names: Sequence[str] = (),
                 parameters: Mapping[str, Sequence[float]] | None = None):
        self.name = name
        self.fragment = fragment
        self.program = fragment.program
        self.owned_nodes = frozenset(fragment.hosted_keys)
        self.port_keys = frozenset(fragment.port_local_to_global.keys())
        declared = frozenset(parameter_names)
        self.parameter_names = frozenset(
            key for key in fragment.program.inputs
            if key not in self.port_keys and key in declared
        )
        self.data_names = tuple(
            key for key in fragment.program.inputs
            if key not in self.port_keys and key not in self.parameter_names
        )
        hosted_ops = {
            node.op for key, node in fragment.program.nodes.items()
            if key in self.owned_nodes and node.op in RULES
        }
        # 本端只能调用自己托管的算子规则；远端算子从未进入这个注册表。
        self.rules = MappingProxyType({op: RULES[op] for op in sorted(hosted_ops)})
        self.budget = budget
        self.plan = Retention.choose(self.program, _default_budget(self.program, budget))
        self.work = Work()
        self.samples_processed = 0
        self.messages_sent = 0
        self.messages_received = 0
        self.message_cells = 0
        self.input_gradient_inbox: dict[str, Mapping[str, tuple[float, ...]]] = {}
        self.parameter_gradients: dict[str, tuple[float, ...]] = {}
        self._parameter_values: dict[str, tuple[float, ...]] = {}
        if parameters:
            self.push_parameters(parameters)

    def owns_node(self, key: str) -> bool:
        return key in self.owned_nodes

    def push_parameters(self, values: Mapping[str, Sequence[float]]) -> None:
        """训练批次开始时把该版本中属于本端的参数推送到本端。"""
        for name, vector in values.items():
            if name not in self.parameter_names:
                raise PermissionError(
                    f'worker {self.name!r} is not allowed to host parameter {name!r}'
                )
            self._parameter_values[name] = finite_vector(vector, self.program.widths[name])

    def begin_sample(self, data: Mapping[str, Sequence[float]]) -> WorkerSession:
        leaves = {}
        for key, node in self.program.nodes.items():
            width = self.program.widths[key]
            if node.op == 'const':
                leaves[key] = finite_vector(node.args, width)
            elif node.op == 'input':
                if key in self.port_keys:
                    leaves[key] = None  # 端口消息在调度到该节点前投递
                elif key in self.parameter_names:
                    leaves[key] = finite_vector(self._parameter_values[key], width)
                else:
                    leaves[key] = finite_vector(data[key], width)
        work = Work()
        workspace = Workspace(self.plan, work)
        interpreter = Interpreter(self.program, leaves, workspace, rules=self.rules)
        cotangents = Cotangents(self.program.widths, work)
        return WorkerSession(self, work, interpreter, cotangents)

    def receive_input_gradients(self, sample_id: str,
                                 gradients: Mapping[str, tuple[float, ...]]) -> None:
        self.input_gradient_inbox[sample_id] = MappingProxyType(dict(gradients))

    def store_parameter_gradient(self, name: str, gradient: tuple[float, ...]) -> None:
        if name not in self.parameter_names:
            raise PermissionError(
                f'worker {self.name!r} does not host parameter {name!r}'
            )
        self.parameter_gradients[name] = gradient

    def merge_sample_work(self, work: Work) -> None:
        aggregate_work(self.work, work)
        self.samples_processed += 1


def _default_budget(program: Program, budget: int | None) -> int:
    if budget is not None:
        return budget
    return sum(program.widths[key] for key in program.order
               if program.nodes[key].op in RULES)


def aggregate_work(target: Work, source: Work) -> None:
    """把单样本的 Work 计数并入批次级聚合（峰值取最大）。"""
    target.forward_ops += source.forward_ops
    target.reverse_ops += source.reverse_ops
    target.rematerialized_ops += source.rematerialized_ops
    target.activation_evictions += source.activation_evictions
    target.peak_activation_cells = max(
        target.peak_activation_cells, source.peak_activation_cells)
    target.peak_gradient_cells = max(
        target.peak_gradient_cells, source.peak_gradient_cells)


# ---------------------------------------------------------------------------
# 分布式训练器
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _SampleOutcome:
    loss: float
    parameter_gradients: dict[str, tuple[float, ...]]
    input_gradients: dict[str, tuple[float, ...]]


class DistributedTrainer:
    """把一张图分区到多个 :class:`Worker`，完成整批前向/反传与聚合。"""

    def __init__(self, graph: Program | Sequence[TensorNode], output: str | None = None,
                 placement: Mapping[str, str] | None = None, *,
                 worker_budgets: Mapping[str, int] | None = None,
                 parameter_names: Sequence[str] = (),
                 worker_names: Sequence[str] | None = None):
        if isinstance(graph, Program):
            self.program = graph
            if output is not None and output != graph.output:
                raise ValueError('output does not match the compiled Program output')
        else:
            if output is None:
                raise ValueError('an output node key is required when passing nodes')
            self.program = Program.compile(tuple(graph), output)
        self.output = self.program.output
        if self.program.widths[self.output] != 1:
            raise ValueError(
                'DistributedTrainer requires a scalar loss output (width 1); '
                'wrap vector outputs with a reduction such as sum'
            )
        if placement is None:
            raise ValueError('a node -> worker placement is required')
        placement = coerce_placement(self.program, placement)
        self.placement = MappingProxyType(dict(placement))
        budgets = dict(worker_budgets or {})
        known_workers = set(worker_names) if worker_names is not None else set(placement.values())
        unknown_budget_workers = set(budgets) - known_workers
        if unknown_budget_workers:
            raise ValueError(f'budgets for unknown workers: {sorted(unknown_budget_workers)}')
        self.parameter_names = tuple(dict.fromkeys(parameter_names))
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError('parameter names must be distinct')
        unknown_params = set(self.parameter_names) - set(self.program.inputs)
        if unknown_params:
            raise ValueError(f'parameter names are not graph inputs: {sorted(unknown_params)}')
        parameter_set = frozenset(self.parameter_names)
        self.data_names = tuple(key for key in self.program.inputs if key not in parameter_set)
        self.partition = GraphPartition.build(self.program, self.placement, worker_names)
        self.worker_names = self.partition.worker_names
        self.workers = {
            name: Worker(
                name, self.partition.fragments[name],
                budget=budgets.get(name),
                parameter_names=self.parameter_names,
            )
            for name in self.worker_names
        }
        # 每个命名参数必须恰好由一个工作端托管（placement 覆盖所有节点）。
        for name in self.parameter_names:
            owner = self.placement[name]
            if name not in self.workers[owner].parameter_names:
                raise ValueError(f'parameter {name!r} is not hosted by worker {owner!r}')
        self.active = derivative_region(
            self.program, self.parameter_names + self.data_names
        )

    # -- 批次入口 ----------------------------------------------------------

    def run(self, batch: Batch | Sequence[Sample],
            parameter_version: ParameterVersion | Mapping[str, Sequence[float]] | None = None,
            *, parameters: Mapping[str, Sequence[float]] | None = None,
            microbatch_size: int | None = None,
            groups: Sequence[Sequence[int]] | None = None) -> DistributedResult:
        batch = coerce_batch(batch)
        if parameter_version is None and parameters is None and not self.parameter_names:
            # 图中没有命名共享参数时，使用空快照，调用方无需传参。
            version = ParameterVersion.create({})
        else:
            version = self._resolve_version(parameter_version, parameters)
        self._validate_version(version)
        self._push_version(version)
        groups_index = self._resolve_groups(len(batch), microbatch_size, groups)

        valid_positions = [index for index, sample in enumerate(batch.samples) if sample.valid]
        if not valid_positions:
            raise ValueError('batch contains no valid samples; mean loss is undefined')
        for index in valid_positions:
            sample = batch.samples[index]
            missing = set(self.data_names) - set(sample.inputs)
            if missing:
                raise ValueError(f'sample {sample.id!r} is missing inputs {sorted(missing)}')
            if sample.origin not in self.workers:
                raise ValueError(
                    f'sample {sample.id!r} originates at unknown worker {sample.origin!r}; '
                    f'known workers: {self.worker_names}'
                )

        outcomes: dict[int, _SampleOutcome] = {}
        records: list[MessageRecord] = []
        run_works = {name: Work() for name in self.worker_names}
        for group in groups_index:
            for index in group:
                sample = batch.samples[index]
                if not sample.valid:
                    continue
                outcomes[index] = self._run_sample(sample, records, run_works)

        valid_count = len(valid_positions)
        loss_sum = fsum(outcomes[index].loss for index in valid_positions)
        loss = loss_sum / valid_count

        parameter_gradients = {}
        for name in self.parameter_names:
            width = self.program.widths[name]
            parameter_gradients[name] = tuple(
                fsum(outcomes[index].parameter_gradients[name][component]
                     for index in valid_positions) / valid_count
                for component in range(width)
            )

        input_gradients = {}
        for index in valid_positions:
            sample = batch.samples[index]
            input_gradients[sample.id] = MappingProxyType(dict(outcomes[index].input_gradients))

        gradients_by_worker = {name: {} for name in self.worker_names}
        for index in valid_positions:
            sample = batch.samples[index]
            grads = {name: tuple(values) for name, values in outcomes[index].input_gradients.items()}
            gradients_by_worker[sample.origin][sample.id] = MappingProxyType(grads)
            self.workers[sample.origin].receive_input_gradients(sample.id, grads)

        for name, gradient in parameter_gradients.items():
            owner = self.placement[name]
            self.workers[owner].store_parameter_gradient(name, gradient)

        for record in records:
            sender = self.workers[record.source]
            receiver = self.workers[record.target]
            sender.messages_sent += 1
            receiver.messages_received += 1
            sender.message_cells += record.cells
            receiver.message_cells += record.cells

        forward_records = [record for record in records if record.direction == 'forward']
        backward_records = [record for record in records if record.direction == 'backward']
        messages = MessageReport(
            forward_messages=len(forward_records),
            backward_messages=len(backward_records),
            forward_cells=fsum(record.cells for record in forward_records),
            backward_cells=fsum(record.cells for record in backward_records),
            records=tuple(records),
        )
        return DistributedResult(
            loss=loss,
            loss_sum=loss_sum,
            valid_count=valid_count,
            padding_count=len(batch) - valid_count,
            sample_count=len(batch),
            microbatch_count=len(groups_index),
            parameter_version=version.version,
            parameter_gradients=MappingProxyType({
                name: tuple(value) for name, value in parameter_gradients.items()
            }),
            input_gradients=MappingProxyType(input_gradients),
            gradients_by_worker=MappingProxyType({
                worker: MappingProxyType({
                    sample_id: MappingProxyType(dict(grads))
                    for sample_id, grads in samples.items()
                })
                for worker, samples in gradients_by_worker.items()
            }),
            worker_work=MappingProxyType(dict(run_works)),
            messages=messages,
        )

    # -- 内部实现 -----------------------------------------------------------

    @staticmethod
    def _resolve_version(parameter_version, parameters):
        if isinstance(parameter_version, ParameterVersion):
            return parameter_version
        if isinstance(parameter_version, Mapping):
            return ParameterVersion.create(parameter_version)
        if parameter_version is not None:
            raise TypeError('parameter_version must be a ParameterVersion or mapping')
        if parameters is not None:
            return ParameterVersion.create(parameters)
        raise ValueError('a ParameterVersion (or parameters mapping) is required')

    def _validate_version(self, version: ParameterVersion) -> None:
        for name in self.parameter_names:
            if name not in version.values:
                raise ValueError(f'parameter version is missing named parameter {name!r}')
            finite_vector(version.values[name], self.program.widths[name])

    def _push_version(self, version: ParameterVersion) -> None:
        for worker in self.workers.values():
            worker.push_parameters({
                name: version.values[name] for name in worker.parameter_names
            })

    @staticmethod
    def _resolve_groups(count: int, microbatch_size: int | None,
                        groups: Sequence[Sequence[int]] | None) -> tuple[tuple[int, ...], ...]:
        if groups is not None:
            resolved = tuple(tuple(group) for group in groups)
            if any(len(group) == 0 for group in resolved):
                raise ValueError('microbatch groups must be nonempty')
            flat = [index for group in resolved for index in group]
            if len(flat) != count or sorted(flat) != list(range(count)):
                raise ValueError('microbatch groups must partition every batch row exactly once')
            return resolved
        if microbatch_size is None:
            return (tuple(range(count)),)
        if type(microbatch_size) is not int or microbatch_size <= 0:
            raise ValueError('microbatch_size must be a positive integer')
        return tuple(
            tuple(range(start, min(start + microbatch_size, count)))
            for start in range(0, count, microbatch_size)
        )

    def _data_slice(self, worker: Worker, sample: Sample) -> dict[str, tuple[float, ...]]:
        return {name: sample.inputs[name] for name in worker.data_names}

    def _run_sample(self, sample: Sample, records: list[MessageRecord],
                    run_works: Mapping[str, Work]) -> _SampleOutcome:
        program = self.program
        placement = self.placement
        partition = self.partition
        sessions = {
            name: worker.begin_sample(self._data_slice(worker, sample))
            for name, worker in self.workers.items()
        }
        values: dict[str, tuple[float, ...]] = {}

        # 前向：全局拓扑序驱动；跨端父节点值以端口消息投递。
        for key in program.order:
            node = program.nodes[key]
            owner = placement[key]
            session = sessions[owner]
            for parent in node.parents:
                if placement[parent] != owner:
                    port_key = partition.port_key(owner, parent)
                    vector = values[parent]
                    session.deliver_port(port_key, vector)
                    records.append(MessageRecord(
                        sample.id, 'forward', parent, placement[parent], owner, len(vector),
                    ))
            values[key] = session.forward(key)

        # 反传：全局逆拓扑序；VJP 在属主工作端执行，余切在属主端累加。
        output_owner = placement[self.output]
        sessions[output_owner].cotangents.accumulate(self.output, (1.0,))
        for key in reversed(program.order):
            node = program.nodes[key]
            if node.op not in RULES or key not in self.active:
                continue
            owner = placement[key]
            session = sessions[owner]
            seed_here = session.cotangents.withdraw(key)
            if seed_here is None:
                continue
            pairs = session.vjp(key, seed_here)
            for local_parent, contribution in pairs:
                global_parent = partition.global_key(owner, local_parent)
                if global_parent not in self.active:
                    continue
                parent_owner = placement[global_parent]
                sessions[parent_owner].cotangents.accumulate(global_parent, contribution)
                if parent_owner != owner:
                    records.append(MessageRecord(
                        sample.id, 'backward', global_parent, owner, parent_owner,
                        len(contribution),
                    ))

        parameter_gradients = {}
        for name in self.parameter_names:
            gradient = sessions[placement[name]].leaf_gradient(name)
            parameter_gradients[name] = (
                gradient if gradient is not None else (0.0,) * program.widths[name]
            )
        input_gradients = {}
        for name in self.data_names:
            gradient = sessions[placement[name]].leaf_gradient(name)
            input_gradients[name] = (
                gradient if gradient is not None else (0.0,) * program.widths[name]
            )
        for name, session in sessions.items():
            self.workers[name].merge_sample_work(session.work)
            aggregate_work(run_works[name], session.work)

        return _SampleOutcome(
            loss=values[self.output][0],
            parameter_gradients=parameter_gradients,
            input_gradients=input_gradients,
        )


# ---------------------------------------------------------------------------
# 便捷入口与整图黄金对照
# ---------------------------------------------------------------------------

def run_distributed(nodes: Sequence[TensorNode], output: str,
                    batch: Batch | Sequence[Sample],
                    placement: Mapping[str, str], *,
                    worker_budgets: Mapping[str, int] | None = None,
                    parameter_names: Sequence[str] = (),
                    parameters: Mapping[str, Sequence[float]] | None = None,
                    parameter_version: ParameterVersion | None = None,
                    microbatch_size: int | None = None,
                    groups: Sequence[Sequence[int]] | None = None,
                    worker_names: Sequence[str] | None = None) -> DistributedResult:
    """一次性构造 :class:`DistributedTrainer` 并运行整批。"""
    trainer = DistributedTrainer(
        nodes, output, placement,
        worker_budgets=worker_budgets,
        parameter_names=parameter_names,
        worker_names=worker_names,
    )
    return trainer.run(
        batch, parameter_version=parameter_version, parameters=parameters,
        microbatch_size=microbatch_size, groups=groups,
    )


def reference_batch(nodes: Sequence[TensorNode] | Program, output: str | None,
                     batch: Batch | Sequence[Sample],
                     parameter_names: Sequence[str],
                     parameters: Mapping[str, Sequence[float]], *,
                     budget: int | None = None) -> ReferenceResult:
    """用持有完整图的现有 :class:`Executor` 逐有效样本计算同一批次（黄金基准）。

    参数梯度与损失按有效样本数做同样的平均；每个样本的输入梯度保持逐样本
    形式。任何分区/微批方案都必须与本函数结果在浮点容差内一致。
    """
    batch = coerce_batch(batch)
    if isinstance(nodes, Program):
        program = nodes
    else:
        if output is None:
            raise ValueError('output is required when passing nodes')
        program = Program.compile(tuple(nodes), output)
    engine = Executor(program)
    parameter_names = tuple(parameter_names)
    parameter_set = frozenset(parameter_names)
    data_names = tuple(key for key in program.inputs if key not in parameter_set)
    if set(parameter_names) - set(program.inputs):
        raise ValueError('parameter names must be graph inputs')

    valid = [sample for sample in batch.samples if sample.valid]
    if not valid:
        raise ValueError('batch contains no valid samples')

    losses = []
    parameter_sums = {name: [0.0] * program.widths[name] for name in parameter_names}
    input_gradients = {}
    for sample in valid:
        feed = {name: sample.inputs[name] for name in data_names}
        feed.update({name: parameters[name] for name in parameter_names})
        derivative = engine.differentiate(feed, budget=budget)
        if len(derivative.value) != 1:
            raise ValueError('reference_batch requires a scalar loss output')
        losses.append(derivative.value[0])
        for name in parameter_names:
            for component, value in enumerate(derivative.gradients[name]):
                parameter_sums[name][component] += value
        input_gradients[sample.id] = MappingProxyType({
            name: tuple(derivative.gradients[name]) for name in data_names
        })

    count = len(valid)
    loss_sum = fsum(losses)
    parameter_gradients = MappingProxyType({
        name: tuple(value / count for value in parameter_sums[name])
        for name in parameter_names
    })
    return ReferenceResult(
        loss=loss_sum / count,
        loss_sum=loss_sum,
        valid_count=count,
        parameter_gradients=parameter_gradients,
        input_gradients=MappingProxyType(input_gradients),
    )


def max_abs_difference(left: Mapping, right: Mapping) -> float:
    """比较两层 ``{name: vector}`` 梯度映射的最大绝对差。"""
    worst = 0.0
    for name, left_vector in left.items():
        right_vector = right[name]
        for a, b in zip(left_vector, right_vector, strict=True):
            worst = max(worst, abs(a - b))
    return worst


def microbatch_groups(count: int, microbatch_size: int) -> tuple[tuple[int, ...], ...]:
    """把 ``count`` 行按固定微批大小切成位置索引分组（最后一组可能更短）。"""
    if type(microbatch_size) is not int or microbatch_size <= 0:
        raise ValueError('microbatch_size must be a positive integer')
    return tuple(
        tuple(range(start, min(start + microbatch_size, count)))
        for start in range(0, count, microbatch_size)
    )


# 部署词汇的语义别名，方便按不同习惯调用同一套实现。
Trainer = DistributedTrainer
DistributedExecutor = DistributedTrainer
DistributedRunner = DistributedTrainer
Partition = GraphPartition
GraphPartitioner = GraphPartition
ParameterSet = ParameterStore
train_distributed = run_distributed
run_training_batch = run_distributed
distributed_train = run_distributed


__all__ = [
    'Batch', 'Sample', 'ParameterVersion', 'ParameterStore', 'ParameterSet',
    'MessageRecord', 'MessageReport', 'DistributedResult', 'ReferenceResult',
    'GraphPartition', 'Partition', 'GraphPartitioner',
    'WorkerFragment', 'Worker', 'WorkerSession',
    'DistributedTrainer', 'Trainer', 'DistributedExecutor', 'DistributedRunner',
    'partition_from_groups', 'coerce_placement', 'microbatch_groups',
    'run_distributed', 'train_distributed', 'run_training_batch',
    'distributed_train', 'reference_batch', 'max_abs_difference',
    'ActivationLimit',
]
