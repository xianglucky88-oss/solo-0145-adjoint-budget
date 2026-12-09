"""Runnable sharded bidirectional contrastive example.

Run from the repository root:

    python3 -B -m examples.distributed_contrastive

The scenario encodes six paired records with one shared graph.  It checks that
different worker partitions, canonical orders, padding placements and score
block sizes produce the same loss and gradients as a full-batch reference.
"""

from __future__ import annotations

import json
import math

from adjbudget import (
    PairInput,
    PairingError,
    Program,
    SideRecord,
    TensorNode as N,
    WorkerShard,
    contrastive_batch,
    bidirectional_contrastive_reference,
    Executor,
)

TEMPERATURE = 0.8
SIGNAL_WIDTH = 2
EMBEDDING_WIDTH = 3
AFFINE_WEIGHTS = (
    (0.5, -1.0),
    (1.0, 0.2),
    (-0.4, 0.8),
)
BIAS = (0.1, -0.2, 0.3)
SCALE = (0.8, 1.1, 0.9)
PARAMETERS = {"bias": BIAS, "scale": SCALE}
PARAMETER_NAMES = ("bias", "scale")
BUDGET = 64

# pair_id, query signal, positive candidate signal
PAIRS = (
    ("p0", (0.2, 0.4), (0.7, -0.1)),
    ("p1", (-0.5, 0.3), (0.2, 0.6)),
    ("p2", (0.1, -0.7), (-0.4, 0.2)),
    ("p3", (0.8, 0.1), (0.0, -0.6)),
    ("p4", (-0.2, -0.3), (0.5, 0.4)),
    ("p5", (0.3, 0.6), (-0.6, -0.2)),
)


def build_program() -> Program:
    nodes = (
        N("signal", "input", args=(SIGNAL_WIDTH,)),
        N("bias", "input", args=(EMBEDDING_WIDTH,)),
        N("scale", "input", args=(EMBEDDING_WIDTH,)),
        N("dense", "affine", ("signal", "bias"), AFFINE_WEIGHTS),
        N("activated", "relu", ("dense",)),
        N("encoded", "mul", ("activated", "scale")),
    )
    return Program.compile(nodes, "encoded")


def encode_all(program: Program):
    executor = Executor(program)
    queries = []
    candidates = []
    for _pair_id, query, candidate in PAIRS:
        queries.append(
            executor.evaluate({"signal": query, **PARAMETERS}, budget=BUDGET)
        )
        candidates.append(
            executor.evaluate({"signal": candidate, **PARAMETERS}, budget=BUDGET)
        )
    return queries, candidates


def centralized_gradients(program: Program, reference) -> dict:
    """Oracle: full-batch outer cotangents plus ordinary per-record VJPs."""

    executor = Executor(program)
    parameter_gradients = {
        name: [0.0] * len(value) for name, value in PARAMETERS.items()
    }
    input_gradients = {}

    for index, (pair_id, query, candidate) in enumerate(PAIRS):
        for side, raw, cotangent in (
            ("query", query, reference.query_cotangents[index]),
            ("candidate", candidate, reference.candidate_cotangents[index]),
        ):
            derivative = executor.differentiate(
                {"signal": raw, **PARAMETERS},
                budget=BUDGET,
                seed=cotangent,
                wrt=("signal", *PARAMETER_NAMES),
            )
            input_gradients[(side, pair_id)] = derivative.gradients["signal"]
            for name in PARAMETER_NAMES:
                for dim, value in enumerate(derivative.gradients[name]):
                    parameter_gradients[name][dim] += value

    return {
        "parameters": {name: tuple(value) for name, value in parameter_gradients.items()},
        "inputs": input_gradients,
    }


def make_workers(layout: str, program: Program) -> list[WorkerShard]:
    def pair_input(index: int) -> PairInput:
        pair_id, query, candidate = PAIRS[index]
        return PairInput(pair_id, query, candidate, True)

    def padding(worker_index: int) -> PairInput:
        return PairInput(
            f"padding-{layout}-{worker_index}",
            (9.0, 9.0),
            (-9.0, 9.0),
            False,
        )

    if layout == "three_shards":
        groups = ((0, 3), (1, 4), (2, 5))
        return [
            WorkerShard(
                f"worker-{worker_index}",
                Executor(program),
                pairs=[pair_input(index) for index in indices]
                + ([padding(worker_index)] if worker_index == 0 else []),
                budget=BUDGET,
            )
            for worker_index, indices in enumerate(groups)
        ]

    if layout == "reordered_two_shards":
        groups = ((5, 2, 0), (4, 1, 3))
        workers = []
        for worker_index, indices in enumerate(groups):
            pairs = [pair_input(index) for index in indices]
            if worker_index == 1:
                pairs.append(padding(worker_index))
                pairs.append(PairInput("duplicate-padding", (0, 0), (0, 0), False))
            workers.append(
                WorkerShard(
                    f"reordered-{worker_index}",
                    Executor(program),
                    pairs=pairs,
                    budget=BUDGET,
                )
            )
        return workers

    if layout == "six_single_record_workers":
        return [
            WorkerShard(
                f"solo-{index}",
                Executor(program),
                pairs=[pair_input(index)]
                + ([padding(index)] if index % 2 == 0 else []),
                budget=BUDGET,
            )
            for index in range(len(PAIRS))
        ]

    raise ValueError(f"unknown layout {layout!r}")


def _close_vectors(actual, expected, tolerance: float = 1e-10) -> bool:
    return len(actual) == len(expected) and all(
        math.isclose(a, b, rel_tol=tolerance, abs_tol=1e-12)
        for a, b in zip(actual, expected, strict=True)
    )


def _jsonable(value):
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, float):
        return round(value, 12)
    return value


def run() -> dict:
    program = build_program()
    query_embeddings, candidate_embeddings = encode_all(program)
    reference = bidirectional_contrastive_reference(
        query_embeddings, candidate_embeddings, TEMPERATURE
    )
    expected = centralized_gradients(program, reference)

    layouts = {
        "three_shards_block_2": ("three_shards", 2, None, None),
        "reordered_block_1": ("reordered_two_shards", 1, 1, 1),
        "six_workers_block_3": ("six_single_record_workers", 3, 3, 3),
    }
    observed = {}
    baseline = None

    for name, (layout, block_size, query_block, candidate_block) in layouts.items():
        workers = make_workers(layout, program)
        result = contrastive_batch(
            workers,
            TEMPERATURE,
            parameters=PARAMETERS,
            record_input="signal",
            parameter_names=PARAMETER_NAMES,
            budget=BUDGET,
            block_size=block_size,
            query_block_size=query_block,
            candidate_block_size=candidate_block,
        )

        assert math.isclose(
            result.loss, reference.loss, rel_tol=1e-12, abs_tol=1e-12
        ), (name, result.loss, reference.loss)
        for parameter_name in PARAMETER_NAMES:
            assert _close_vectors(
                result.parameter_gradients[parameter_name],
                expected["parameters"][parameter_name],
            ), (name, parameter_name)

        returned = {
            (gradient.side, gradient.pair_id): gradient.gradients["signal"]
            for gradient in result.input_gradients
        }
        assert len(returned) == 2 * len(PAIRS)
        for key, expected_gradient in expected["inputs"].items():
            assert _close_vectors(returned[key], expected_gradient), (name, key)

        # Every valid gradient is addressed to the worker that owns the record.
        for worker in workers:
            side_records = {
                "query": worker.queries,
                "candidate": worker.candidates,
            }
            for side, records in side_records.items():
                owned_ids = {
                    record.pair_id
                    for record in records
                    if record.valid
                }
                delivered = result.worker_gradients[worker.worker_id][side]
                assert set(delivered) == owned_ids
                for pair_id in owned_ids:
                    assert _close_vectors(
                        delivered[pair_id]["signal"],
                        returned[(side, pair_id)],
                    )

        if baseline is None:
            baseline = result
        else:
            assert math.isclose(result.loss, baseline.loss, abs_tol=1e-12)
            for parameter_name in PARAMETER_NAMES:
                assert _close_vectors(
                    result.parameter_gradients[parameter_name],
                    baseline.parameter_gradients[parameter_name],
                    tolerance=1e-12,
                )

        observed[name] = {
            "loss": result.loss,
            "query_to_candidate_loss": result.query_to_candidate_loss,
            "candidate_to_query_loss": result.candidate_to_query_loss,
            "valid_records": result.valid_count,
            "evaluate_calls": result.evaluate_calls,
            "differentiate_calls": result.differentiate_calls,
            "max_score_block_cells": result.max_score_block_cells,
            "max_embedding_block_cells": result.max_embedding_block_cells,
            "max_worker_activation_cells": result.max_worker_activation_cells,
            "parameter_gradients": dict(result.parameter_gradients),
            "worker_ids": sorted(result.worker_gradients),
        }

    # Whole-batch failure must be explicit and happen before training calls.
    bad_workers = [
        WorkerShard(
            "bad-query",
            Executor(program),
            queries=[SideRecord("missing-positive", (0.0, 0.0))],
        ),
        WorkerShard(
            "bad-candidate",
            Executor(program),
            candidates=[SideRecord("different-id", (0.0, 0.0))],
        ),
    ]
    pairing_failure = None
    try:
        contrastive_batch(
            bad_workers,
            TEMPERATURE,
            parameters=PARAMETERS,
            record_input="signal",
            parameter_names=PARAMETER_NAMES,
        )
    except PairingError as exc:
        pairing_failure = str(exc)
    assert pairing_failure is not None

    return {
        "temperature": TEMPERATURE,
        "reference_loss": reference.loss,
        "reference_query_to_candidate": reference.query_to_candidate_loss,
        "reference_candidate_to_query": reference.candidate_to_query_loss,
        "layouts": observed,
        "pairing_failure": pairing_failure,
        "checks": [
            "loss matches full-batch symmetric InfoNCE",
            "parameter gradients match aggregated per-record VJPs",
            "all input gradients match centralized oracle",
            "sharding, order, padding and block size are invariant",
            "input gradients are returned to owning workers",
            "unpaired batch raises PairingError",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(_jsonable(run()), indent=2, sort_keys=True))
