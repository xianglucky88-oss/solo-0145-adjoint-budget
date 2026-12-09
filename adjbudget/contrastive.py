"""Sharded bidirectional contrastive training over Adjoint Budget executors.

The public entry point :func:`contrastive_batch` treats each :class:`WorkerShard`
as an independent endpoint.  Raw records and graph activations remain on the
worker; the coordinator only moves bounded embedding/score blocks.  The outer
InfoNCE objective is differentiated analytically with respect to encoder
outputs, and those cotangents are fed back through the ordinary
``Executor.differentiate`` interface one record at a time.

The normalization is the symmetric mean of the two direction-wise losses:

.. math::

    L = \frac{1}{2N}\sum_i
        \left[
          -\log \frac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ij}/\tau)}
          -\log \frac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ji}/\tau)}
        \right],
    \qquad s_{ij}=\langle q_i,c_j\rangle .

Thus every valid directional pair term has equal weight and padding is ignored.
Canonical pair ordering, rather than worker/list/fill ordering, determines block
boundaries and reduction order, making the result invariant to sharding, order
and padding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .engine import Executor

__all__ = [
    "ContrastiveError",
    "PairingError",
    "TemperatureError",
    "SideRecord",
    "PairInput",
    "WorkerShard",
    "RecordGradient",
    "ContrastiveResult",
    "ContrastiveReference",
    "contrastive_batch",
    "distributed_contrastive_loss",
    "run_distributed_contrastive",
    "run_distributed_contrastive_batch",
    "distributed_bidirectional_contrastive",
    "bidirectional_contrastive_reference",
    "contrastive_loss_from_embeddings",
    "DistributedContrastiveLoss",
    "DistributedContrastiveRunner",
    "DistributedBidirectionalContrastiveLoss",
]

Vector = tuple[float, ...]
PairKey = Any


class ContrastiveError(ValueError):
    """Base class for invalid distributed contrastive batches."""


class PairingError(ContrastiveError):
    """Raised when valid query/candidate records cannot be paired uniquely."""


class TemperatureError(ContrastiveError):
    """Raised when the caller supplies a non-positive or non-finite temperature."""


@dataclass(frozen=True, slots=True)
class SideRecord:
    """One query or candidate record owned by a worker.

    ``values`` is either a vector for the sole dynamic graph input or a mapping
    from graph input name to vector when one encoder call has several record
    inputs.  ``pair_id`` is the stable global pairing key shared by a query
    and its positive candidate.
    """

    pair_id: PairKey
    values: Any
    valid: bool = True
    record_id: PairKey | None = None


@dataclass(frozen=True, slots=True)
class PairInput:
    """Convenience pair containing both sides on one worker."""

    pair_id: PairKey
    query: Any
    candidate: Any
    valid: bool = True


@dataclass
class WorkerShard:
    """A logical worker endpoint and its local query/candidate records.

    Each worker owns its ``Executor`` (normally constructed from the same
    compiled :class:`~adjbudget.Program`), its raw inputs and its activation
    budget.  Runtime embedding/cotangent caches are private to the shard and
    are cleared when a batch run finishes.
    """

    worker_id: str
    executor: Executor
    queries: Sequence[SideRecord] = ()
    candidates: Sequence[SideRecord] = ()
    pairs: Sequence[PairInput] = ()
    budget: int | None = None
    _query_embeddings: dict[int, Vector] = field(
        default_factory=dict, repr=False, compare=False
    )
    _candidate_embeddings: dict[int, Vector] = field(
        default_factory=dict, repr=False, compare=False
    )
    _candidate_raw_cotangents: dict[int, list[float]] = field(
        default_factory=dict, repr=False, compare=False
    )
    received_input_gradients: dict[
        str, dict[PairKey, Mapping[str, Vector]]
    ] = field(
        default_factory=lambda: {"query": {}, "candidate": {}},
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id:
            raise ContrastiveError("worker_id must be a nonempty string")
        if not isinstance(self.executor, Executor):
            raise TypeError("WorkerShard.executor must be an adjbudget.Executor")

        queries = tuple(self.queries)
        candidates = tuple(self.candidates)
        for pair in self.pairs:
            if not isinstance(pair, PairInput):
                raise TypeError("worker.pairs must contain PairInput values")
            queries += (SideRecord(pair.pair_id, pair.query, pair.valid),)
            candidates += (
                SideRecord(pair.pair_id, pair.candidate, pair.valid),
            )
        object.__setattr__(self, "queries", queries)
        object.__setattr__(self, "candidates", candidates)

    def reset_runtime(self, dimension: int) -> None:
        self._query_embeddings.clear()
        self._candidate_embeddings.clear()
        self._candidate_raw_cotangents.clear()
        self.received_input_gradients["query"].clear()
        self.received_input_gradients["candidate"].clear()
        for index, record in enumerate(self.candidates):
            if record.valid:
                self._candidate_raw_cotangents[index] = [0.0] * dimension

    def clear_runtime(self) -> None:
        self._query_embeddings.clear()
        self._candidate_embeddings.clear()
        self._candidate_raw_cotangents.clear()


@dataclass(frozen=True, slots=True)
class RecordGradient:
    """Named input gradients for one valid query or candidate record."""

    worker_id: str
    side: str
    pair_id: PairKey
    local_index: int
    gradients: Mapping[str, Vector]


@dataclass(frozen=True, slots=True)
class ContrastiveResult:
    """Whole-batch loss and gradients returned by the coordinator."""

    loss: float
    query_to_candidate_loss: float
    candidate_to_query_loss: float
    valid_count: int
    temperature: float
    parameter_gradients: Mapping[str, Vector]
    input_gradients: tuple[RecordGradient, ...]
    worker_gradients: Mapping[str, Mapping[str, Mapping[PairKey, Mapping[str, Vector]]]]
    evaluate_calls: int
    differentiate_calls: int
    max_score_block_cells: int
    max_embedding_block_cells: int
    max_worker_activation_cells: int | None
    direction_reduction: str = "mean"


@dataclass(frozen=True, slots=True)
class ContrastiveReference:
    """Full-matrix reference result, primarily for tests and small batches."""

    loss: float
    query_to_candidate_loss: float
    candidate_to_query_loss: float
    query_cotangents: tuple[Vector, ...]
    candidate_cotangents: tuple[Vector, ...]
    row_probabilities: tuple[tuple[float, ...], ...]
    column_probabilities: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class _Slot:
    worker: WorkerShard
    side: str
    pair_id: PairKey
    local_index: int
    record: SideRecord


def _temperature(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TemperatureError("temperature must be a finite positive number")
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise TemperatureError("temperature must be a finite positive number")
    return temperature


def _positive_block_size(value: int | None, default: int, name: str) -> int:
    if value is None:
        value = default
    if isinstance(value, bool) or type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _as_vector(value: Any, label: str) -> Vector:
    if isinstance(value, Mapping):
        raise TypeError(f"{label} must be a numeric vector, not a mapping")
    try:
        result = tuple(float(item) for item in value)
    except TypeError as exc:
        raise TypeError(f"{label} must be an iterable of finite numbers") from exc
    if not result or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} must be a nonempty finite vector")
    return result


def _name_tuple(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _resolve_names(
    program_inputs: Sequence[str],
    record_input: str | Sequence[str] | None,
    parameter_names: str | Sequence[str] | None,
    parameters: Mapping[str, Sequence[float]] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    explicit_records = _name_tuple(record_input)
    explicit_parameters = _name_tuple(parameter_names)

    if explicit_parameters:
        parameter_names_resolved = explicit_parameters
    elif parameters is not None:
        parameter_names_resolved = tuple(parameters.keys())
    elif explicit_records:
        parameter_names_resolved = tuple(
            name for name in program_inputs if name not in explicit_records
        )
    else:
        parameter_names_resolved = ()

    if explicit_records:
        record_names = explicit_records
    else:
        parameter_set = set(parameter_names_resolved)
        record_names = tuple(name for name in program_inputs if name not in parameter_set)
        if not record_names:
            # A graph with only parameter inputs is not an encoder graph.
            record_names = tuple(program_inputs)
            parameter_names_resolved = ()

    all_names = (*record_names, *parameter_names_resolved)
    if len(set(all_names)) != len(all_names):
        raise ValueError("record input names and shared parameter names must be distinct")
    unknown = [name for name in all_names if name not in program_inputs]
    if unknown:
        raise ValueError(f"unknown program input(s): {', '.join(map(repr, unknown))}")
    if set(all_names) != set(program_inputs):
        missing = set(program_inputs) - set(all_names)
        raise ValueError(
            "every reachable program input must be classified as a record or "
            f"parameter input; missing: {', '.join(map(repr, sorted(missing)))}"
        )
    return record_names, parameter_names_resolved


def _build_feed(
    record: SideRecord,
    parameters: Mapping[str, Vector],
    record_names: Sequence[str],
) -> dict[str, Vector]:
    feed: dict[str, Vector] = {
        name: _as_vector(value, f"parameter {name!r}")
        for name, value in parameters.items()
    }
    values = record.values
    if isinstance(values, Mapping):
        for name in record_names:
            if name not in values:
                raise ValueError(
                    f"record for pair {record.pair_id!r} is missing input {name!r}"
                )
            feed[name] = _as_vector(values[name], f"record input {name!r}")
        extra = set(values) - set(record_names)
        if extra:
            raise ValueError(
                f"record for pair {record.pair_id!r} has unknown input(s): "
                + ", ".join(map(repr, sorted(extra, key=str)))
            )
    else:
        if len(record_names) != 1:
            raise ValueError(
                "a vector record can only supply one record input; use a mapping "
                f"for record inputs {record_names}"
            )
        feed[record_names[0]] = _as_vector(values, f"record input {record_names[0]!r}")
    return feed


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("encoding vectors have inconsistent dimensions")
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _score_block(
    query_block: Sequence[Vector],
    candidate_block: Sequence[Vector],
    temperature: float,
) -> list[list[float]]:
    return [
        [_dot(query, candidate) / temperature for candidate in candidate_block]
        for query in query_block
    ]


def _pair_sort_key(key: PairKey) -> tuple[str, str]:
    return (type(key).__name__, repr(key))


def _softmax_value(logit: float, log_sum_exp: float) -> float:
    return math.exp(logit - log_sum_exp)


def bidirectional_contrastive_reference(
    query_embeddings: Sequence[Sequence[float]],
    candidate_embeddings: Sequence[Sequence[float]],
    temperature: float,
) -> ContrastiveReference:
    """Compute the full-batch symmetric loss and encoder-output cotangents.

    This is the mathematical oracle used by the local tests.  Production
    sharded execution uses :func:`contrastive_batch` and never materializes the
    full score matrix in the coordinator.
    """

    tau = _temperature(temperature)
    queries = tuple(_as_vector(q, "query embedding") for q in query_embeddings)
    candidates = tuple(
        _as_vector(c, "candidate embedding") for c in candidate_embeddings
    )
    n = len(queries)
    if n == 0 or len(candidates) != n:
        raise ContrastiveError("query and candidate embeddings must be nonempty and aligned")
    dimension = len(queries[0])
    if any(len(q) != dimension for q in queries) or any(
        len(c) != dimension for c in candidates
    ):
        raise ContrastiveError("all encodings must have the same width")

    scores = [
        [_dot(queries[i], candidates[j]) / tau for j in range(n)]
        for i in range(n)
    ]
    row_lse = []
    row_probabilities = []
    for row in scores:
        maximum = max(row)
        lse = maximum + math.log(
            math.fsum(math.exp(value - maximum) for value in row)
        )
        row_lse.append(lse)
        row_probabilities.append(tuple(math.exp(value - lse) for value in row))

    column_lse = []
    column_probabilities = []
    for j in range(n):
        column = [scores[i][j] for i in range(n)]
        maximum = max(column)
        lse = maximum + math.log(
            math.fsum(math.exp(value - maximum) for value in column)
        )
        column_lse.append(lse)
        column_probabilities.append(
            tuple(math.exp(scores[i][j] - lse) for i in range(n))
        )

    query_loss = math.fsum(
        row_lse[i] - scores[i][i] for i in range(n)
    ) / n
    candidate_loss = math.fsum(
        column_lse[i] - scores[i][i] for i in range(n)
    ) / n
    loss = 0.5 * (query_loss + candidate_loss)

    query_cotangents = [ [0.0] * dimension for _ in range(n) ]
    candidate_cotangents = [ [0.0] * dimension for _ in range(n) ]
    scale = 1.0 / (2.0 * n * tau)
    for i in range(n):
        for j in range(n):
            row_prob = row_probabilities[i][j]
            column_prob = column_probabilities[j][i]
            # dL/d s_ij for the symmetric 1/(2N) average over all terms.
            score_cotangent = scale * (
                row_prob
                + column_prob
                - (1.0 if i == j else 0.0)
                - (1.0 if i == j else 0.0)
            )
            for d in range(dimension):
                query_cotangents[i][d] += score_cotangent * candidates[j][d]
                candidate_cotangents[j][d] += score_cotangent * queries[i][d]

    return ContrastiveReference(
        loss=loss,
        query_to_candidate_loss=query_loss,
        candidate_to_query_loss=candidate_loss,
        query_cotangents=tuple(tuple(row) for row in query_cotangents),
        candidate_cotangents=tuple(tuple(row) for row in candidate_cotangents),
        row_probabilities=row_probabilities,
        column_probabilities=tuple(
            tuple(column_probabilities[j][i] for j in range(n))
            for i in range(n)
        ),
    )


def contrastive_loss_from_embeddings(
    query_embeddings: Sequence[Sequence[float]],
    candidate_embeddings: Sequence[Sequence[float]],
    temperature: float,
) -> float:
    """Return only the symmetric bidirectional contrastive loss."""

    return bidirectional_contrastive_reference(
        query_embeddings, candidate_embeddings, temperature
    ).loss


def _worker_budget(worker: WorkerShard, fallback: int | None) -> int | None:
    return worker.budget if worker.budget is not None else fallback


def contrastive_batch(
    workers: Sequence[WorkerShard],
    temperature: float,
    *,
    parameters: Mapping[str, Sequence[float]] | None = None,
    record_input: str | Sequence[str] | None = None,
    parameter_names: str | Sequence[str] | None = None,
    budget: int | None = None,
    block_size: int = 16,
    query_block_size: int | None = None,
    candidate_block_size: int | None = None,
    direction_reduction: str = "mean",
) -> ContrastiveResult:
    """Run the whole sharded batch and return loss plus all gradients.

    Args:
        workers: Logical endpoints.  Their local valid records are flattened
            and paired by ``SideRecord.pair_id``.
        temperature: Positive score divisor supplied by the caller.
        parameters: Current values of shared named graph input parameters.
        record_input: Name or names of the per-record encoder input(s).  When
            omitted, all program inputs not identified as parameters are used.
        parameter_names: Explicit shared parameter input names.  Defaults to
            ``parameters.keys()`` or all remaining program inputs.
        budget: Default activation-cell budget for each worker call.  A
            :class:`WorkerShard.budget` takes precedence.
        block_size: Default bounded row/column score block size.
        query_block_size: Optional query block width.
        candidate_block_size: Optional candidate block width.
        direction_reduction: ``"mean"`` averages the two direction-wise means
            (the default, equivalent to averaging all 2N directional terms);
            ``"sum"`` returns ``query_loss + candidate_loss`` and scales the
            cotangents accordingly.

    Returns:
        A :class:`ContrastiveResult` containing the scalar loss, aggregated
        named parameter gradients and per-record input gradients indexed by
        owning worker.

    Raises:
        PairingError: If valid IDs are duplicated or the query/candidate ID
            sets differ.
        TemperatureError: If ``temperature`` is not positive and finite.
        Adjoint Budget errors: If graph compilation/shape or activation budget
            checks fail.
    """

    tau = _temperature(temperature)
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    query_block = _positive_block_size(query_block_size, block_size, "query_block_size")
    candidate_block = _positive_block_size(
        candidate_block_size, block_size, "candidate_block_size"
    )
    if budget is not None and (
        isinstance(budget, bool) or type(budget) is not int or budget < 0
    ):
        raise ValueError("budget must be a nonnegative integer or None")
    if direction_reduction not in ("mean", "sum"):
        raise ValueError("direction_reduction must be 'mean' or 'sum'")
    direction_scale = 0.5 if direction_reduction == "mean" else 1.0

    if isinstance(workers, Mapping):
        workers = tuple(workers.values())
    if not workers:
        raise ContrastiveError("at least one worker is required")
    worker_tuple = tuple(workers)
    worker_ids = [worker.worker_id for worker in worker_tuple]
    if len(set(worker_ids)) != len(worker_ids):
        raise ContrastiveError("worker_id values must be unique")

    program = worker_tuple[0].executor.program
    dimension = program.widths[program.output]
    if type(dimension) is not int or dimension <= 0:
        raise ContrastiveError("encoder output width must be a positive integer")
    for worker in worker_tuple[1:]:
        other = worker.executor.program
        if (
            other.output != program.output
            or other.inputs != program.inputs
            or other.widths[other.output] != dimension
        ):
            raise ContrastiveError(
                "all workers must encode with the same compiled graph signature"
            )

    parameters_resolved: dict[str, Vector] = {}
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            raise TypeError("parameters must be a mapping from graph input name to vector")
        for name, value in parameters.items():
            parameters_resolved[name] = _as_vector(value, f"parameter {name!r}")

    record_names, parameter_names_resolved = _resolve_names(
        program.inputs, record_input, parameter_names, parameters
    )
    for name in parameter_names_resolved:
        if name not in parameters_resolved:
            raise ContrastiveError(
                f"shared named parameter {name!r} has no current value in parameters"
            )

    query_slots: list[_Slot] = []
    candidate_slots: list[_Slot] = []
    for worker in worker_tuple:
        for local_index, record in enumerate(worker.queries):
            if record.valid:
                query_slots.append(
                    _Slot(worker, "query", record.pair_id, local_index, record)
                )
        for local_index, record in enumerate(worker.candidates):
            if record.valid:
                candidate_slots.append(
                    _Slot(worker, "candidate", record.pair_id, local_index, record)
                )

    query_by_id: dict[PairKey, _Slot] = {}
    candidate_by_id: dict[PairKey, _Slot] = {}
    duplicate_details: list[str] = []
    for slot in query_slots:
        if slot.pair_id in query_by_id:
            duplicate_details.append(f"duplicate query pair {slot.pair_id!r}")
        else:
            query_by_id[slot.pair_id] = slot
    for slot in candidate_slots:
        if slot.pair_id in candidate_by_id:
            duplicate_details.append(f"duplicate candidate pair {slot.pair_id!r}")
        else:
            candidate_by_id[slot.pair_id] = slot

    if duplicate_details:
        raise PairingError(
            "valid records cannot be uniquely paired: " + "; ".join(duplicate_details)
        )

    missing_query = sorted(
        set(candidate_by_id) - set(query_by_id), key=_pair_sort_key
    )
    missing_candidate = sorted(
        set(query_by_id) - set(candidate_by_id), key=_pair_sort_key
    )
    if missing_query or missing_candidate:
        details = []
        if missing_query:
            details.append(
                "candidates without a valid query: " + ", ".join(map(repr, missing_query))
            )
        if missing_candidate:
            details.append(
                "queries without a valid candidate: "
                + ", ".join(map(repr, missing_candidate))
            )
        raise PairingError("valid records cannot be uniquely paired: " + "; ".join(details))

    pair_ids = sorted(query_by_id, key=_pair_sort_key)
    count = len(pair_ids)
    if count == 0:
        raise PairingError("at least one valid paired record is required")

    # Canonical alignment is independent of worker order, local order and
    # padding placement.  Index i on both sides denotes pair_ids[i].
    query_slots = [query_by_id[pair_id] for pair_id in pair_ids]
    candidate_slots = [candidate_by_id[pair_id] for pair_id in pair_ids]

    for worker in worker_tuple:
        worker.reset_runtime(dimension)

    evaluate_calls = 0
    differentiate_calls = 0
    max_score_block_cells = 0
    max_embedding_block_cells = 0
    max_worker_activation_cells: int | None = None
    parameter_accumulators = {
        name: [0.0] * program.widths[name] for name in parameter_names_resolved
    }
    record_gradients: list[RecordGradient] = []

    def encode(slot: _Slot) -> Vector:
        nonlocal evaluate_calls
        cache = (
            slot.worker._query_embeddings
            if slot.side == "query"
            else slot.worker._candidate_embeddings
        )
        cached = cache.get(slot.local_index)
        if cached is not None:
            return cached
        feed = _build_feed(slot.record, parameters_resolved, record_names)
        encoded = tuple(
            slot.worker.executor.evaluate(
                feed, budget=_worker_budget(slot.worker, budget)
            )
        )
        if len(encoded) != dimension:
            raise ContrastiveError(
                f"worker {slot.worker.worker_id!r} encoded width {len(encoded)}, "
                f"expected {dimension}"
            )
        cache[slot.local_index] = encoded
        evaluate_calls += 1
        return encoded

    def backward(slot: _Slot, seed: Vector) -> RecordGradient:
        nonlocal differentiate_calls, max_worker_activation_cells
        feed = _build_feed(slot.record, parameters_resolved, record_names)
        derivative = slot.worker.executor.differentiate(
            feed,
            budget=_worker_budget(slot.worker, budget),
            seed=tuple(seed),
            wrt=(*record_names, *parameter_names_resolved),
        )
        differentiate_calls += 1
        peak = derivative.work.peak_activation_cells
        if peak is not None and (
            max_worker_activation_cells is None or peak > max_worker_activation_cells
        ):
            max_worker_activation_cells = peak

        input_gradients = MappingProxyType(
            {
                name: tuple(derivative.gradients[name])
                for name in record_names
            }
        )
        slot.worker.received_input_gradients[slot.side][slot.pair_id] = input_gradients
        for name in parameter_names_resolved:
            gradient = derivative.gradients[name]
            accumulator = parameter_accumulators[name]
            for index, value in enumerate(gradient):
                accumulator[index] += value

        return RecordGradient(
            worker_id=slot.worker.worker_id,
            side=slot.side,
            pair_id=slot.pair_id,
            local_index=slot.local_index,
            gradients=input_gradients,
        )

    try:
        # Pass 1: stable online row/column log-sum-exp statistics.  Only one
        # score block and its two embedding blocks are live at this point.
        row_max = [-math.inf] * count
        row_sum = [0.0] * count
        column_max = [-math.inf] * count
        column_sum = [0.0] * count
        positive_logit = [0.0] * count

        for query_start in range(0, count, query_block):
            query_end = min(count, query_start + query_block)
            query_block_slots = query_slots[query_start:query_end]
            query_vectors = [encode(slot) for slot in query_block_slots]

            for candidate_start in range(0, count, candidate_block):
                candidate_end = min(count, candidate_start + candidate_block)
                candidate_block_slots = candidate_slots[candidate_start:candidate_end]
                candidate_vectors = [encode(slot) for slot in candidate_block_slots]

                max_embedding_block_cells = max(
                    max_embedding_block_cells,
                    (len(query_vectors) + len(candidate_vectors)) * dimension,
                )
                scores = _score_block(query_vectors, candidate_vectors, tau)
                max_score_block_cells = max(
                    max_score_block_cells,
                    len(scores) * len(scores[0]) if scores else 0,
                )

                for local_row, global_query in enumerate(range(query_start, query_end)):
                    values = scores[local_row]
                    block_max = max(values)
                    old_max = row_max[global_query]
                    new_max = max(old_max, block_max)
                    if math.isinf(old_max):
                        row_sum[global_query] = math.fsum(
                            math.exp(value - new_max) for value in values
                        )
                    else:
                        row_sum[global_query] = (
                            row_sum[global_query] * math.exp(old_max - new_max)
                            + math.fsum(
                                math.exp(value - new_max) for value in values
                            )
                        )
                    row_max[global_query] = new_max

                for local_column, global_candidate in enumerate(
                    range(candidate_start, candidate_end)
                ):
                    values = [
                        scores[local_row][local_column]
                        for local_row in range(len(query_block_slots))
                    ]
                    block_max = max(values)
                    old_max = column_max[global_candidate]
                    new_max = max(old_max, block_max)
                    if math.isinf(old_max):
                        column_sum[global_candidate] = math.fsum(
                            math.exp(value - new_max) for value in values
                        )
                    else:
                        column_sum[global_candidate] = (
                            column_sum[global_candidate] * math.exp(old_max - new_max)
                            + math.fsum(
                                math.exp(value - new_max) for value in values
                            )
                        )
                    column_max[global_candidate] = new_max

                for local_row, global_query in enumerate(range(query_start, query_end)):
                    for local_column, global_candidate in enumerate(
                        range(candidate_start, candidate_end)
                    ):
                        if global_query == global_candidate:
                            positive_logit[global_query] = scores[local_row][
                                local_column
                            ]

        row_lse = [
            maximum + math.log(total)
            for maximum, total in zip(row_max, row_sum, strict=True)
        ]
        column_lse = [
            maximum + math.log(total)
            for maximum, total in zip(column_max, column_sum, strict=True)
        ]
        query_loss = math.fsum(
            row_lse[i] - positive_logit[i] for i in range(count)
        ) / count
        candidate_loss = math.fsum(
            column_lse[i] - positive_logit[i] for i in range(count)
        ) / count
        loss = direction_scale * (query_loss + candidate_loss)

        # Pass 2: recompute score blocks and accumulate encoder-output
        # cotangents.  Query seeds are finalized block by block and immediately
        # passed to their owning workers.  Candidate raw contributions are
        # accumulated in the owning worker's local buffer and finalized after
        # all query blocks have contributed.
        cotangent_scale = direction_scale / (count * tau)

        for query_start in range(0, count, query_block):
            query_end = min(count, query_start + query_block)
            query_block_slots = query_slots[query_start:query_end]
            query_vectors = [encode(slot) for slot in query_block_slots]
            query_raw = [[0.0] * dimension for _ in query_block_slots]

            for candidate_start in range(0, count, candidate_block):
                candidate_end = min(count, candidate_start + candidate_block)
                candidate_block_slots = candidate_slots[candidate_start:candidate_end]
                candidate_vectors = [encode(slot) for slot in candidate_block_slots]
                scores = _score_block(query_vectors, candidate_vectors, tau)
                max_score_block_cells = max(
                    max_score_block_cells,
                    len(scores) * len(scores[0]) if scores else 0,
                )

                for local_row, global_query in enumerate(range(query_start, query_end)):
                    query_vector = query_vectors[local_row]
                    for local_column, global_candidate in enumerate(
                        range(candidate_start, candidate_end)
                    ):
                        logit = scores[local_row][local_column]
                        row_probability = _softmax_value(
                            logit, row_lse[global_query]
                        )
                        column_probability = _softmax_value(
                            logit, column_lse[global_candidate]
                        )
                        coefficient = row_probability + column_probability
                        candidate_vector = candidate_vectors[local_column]
                        candidate_slot = candidate_block_slots[local_column]
                        candidate_raw = (
                            candidate_slot.worker._candidate_raw_cotangents[
                                candidate_slot.local_index
                            ]
                        )
                        for dim in range(dimension):
                            query_raw[local_row][dim] += (
                                coefficient * candidate_vector[dim]
                            )
                            candidate_raw[dim] += (
                                coefficient * query_vector[dim]
                            )

            for local_row, global_query in enumerate(range(query_start, query_end)):
                # Both diagonal NLL corrections act on s_ii = <q_i, c_i>/tau.
                # When propagating dL/dq_i, their VJP multiplier is c_i.
                positive_candidate = encode(candidate_slots[global_query])
                seed = tuple(
                    cotangent_scale
                    * (
                        query_raw[local_row][dim]
                        - 2.0 * positive_candidate[dim]
                    )
                    for dim in range(dimension)
                )
                record_gradients.append(
                    backward(query_block_slots[local_row], seed)
                )

        for global_candidate, candidate_slot in enumerate(candidate_slots):
            candidate_raw = (
                candidate_slot.worker._candidate_raw_cotangents[
                    candidate_slot.local_index
                ]
            )
            # For dL/dc_j the same two diagonal corrections multiply q_j.
            positive_query = encode(query_slots[global_candidate])
            seed = tuple(
                cotangent_scale
                * (candidate_raw[dim] - 2.0 * positive_query[dim])
                for dim in range(dimension)
            )
            record_gradients.append(backward(candidate_slot, seed))

        parameter_gradients = MappingProxyType(
            {
                name: tuple(accumulator)
                for name, accumulator in parameter_accumulators.items()
            }
        )

        worker_gradients: dict[
            str, dict[str, dict[PairKey, Mapping[str, Vector]]]
        ] = {worker.worker_id: {"query": {}, "candidate": {}} for worker in worker_tuple}
        for gradient in record_gradients:
            worker_gradients[gradient.worker_id][gradient.side][
                gradient.pair_id
            ] = gradient.gradients

        frozen_worker_gradients = MappingProxyType(
            {
                worker_id: MappingProxyType(
                    {
                        side: MappingProxyType(side_map)
                        for side, side_map in sides.items()
                    }
                )
                for worker_id, sides in worker_gradients.items()
            }
        )

        return ContrastiveResult(
            loss=loss,
            query_to_candidate_loss=query_loss,
            candidate_to_query_loss=candidate_loss,
            valid_count=count,
            temperature=tau,
            parameter_gradients=parameter_gradients,
            input_gradients=tuple(record_gradients),
            worker_gradients=frozen_worker_gradients,
            evaluate_calls=evaluate_calls,
            differentiate_calls=differentiate_calls,
            max_score_block_cells=max_score_block_cells,
            max_embedding_block_cells=max_embedding_block_cells,
            max_worker_activation_cells=max_worker_activation_cells,
            direction_reduction=direction_reduction,
        )
    finally:
        for worker in worker_tuple:
            worker.clear_runtime()


# Descriptive aliases for callers that prefer the workflow vocabulary.
distributed_contrastive_loss = contrastive_batch
run_distributed_contrastive = contrastive_batch
run_distributed_contrastive_batch = contrastive_batch
distributed_bidirectional_contrastive = contrastive_batch


class DistributedContrastiveLoss:
    """Configurable wrapper around :func:`contrastive_batch`.

    The wrapper stores the shared configuration; :meth:`run` receives the
    current worker shards.  The object is also callable.
    """

    def __init__(
        self,
        temperature: float,
        *,
        parameters: Mapping[str, Sequence[float]] | None = None,
        record_input: str | Sequence[str] | None = None,
        parameter_names: str | Sequence[str] | None = None,
        budget: int | None = None,
        block_size: int = 16,
        query_block_size: int | None = None,
        candidate_block_size: int | None = None,
        direction_reduction: str = "mean",
    ) -> None:
        self.temperature = temperature
        self.parameters = parameters
        self.record_input = record_input
        self.parameter_names = parameter_names
        self.budget = budget
        self.block_size = block_size
        self.query_block_size = query_block_size
        self.candidate_block_size = candidate_block_size
        self.direction_reduction = direction_reduction

    def run(self, workers: Sequence[WorkerShard]) -> ContrastiveResult:
        return contrastive_batch(
            workers,
            self.temperature,
            parameters=self.parameters,
            record_input=self.record_input,
            parameter_names=self.parameter_names,
            budget=self.budget,
            block_size=self.block_size,
            query_block_size=self.query_block_size,
            candidate_block_size=self.candidate_block_size,
            direction_reduction=self.direction_reduction,
        )

    compute = run

    def __call__(self, workers: Sequence[WorkerShard]) -> ContrastiveResult:
        return self.run(workers)


DistributedContrastiveRunner = DistributedContrastiveLoss
DistributedBidirectionalContrastiveLoss = DistributedContrastiveLoss
