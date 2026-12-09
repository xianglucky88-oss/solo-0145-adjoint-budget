import math
import unittest

from adjbudget import (
    ContrastiveError,
    DistributedContrastiveLoss,
    Executor,
    PairInput,
    PairingError,
    Program,
    SideRecord,
    TensorNode as N,
    WorkerShard,
    contrastive_batch,
    bidirectional_contrastive_reference,
    TemperatureError,
)


def build_mul_program():
    return Program.compile(
        (
            N("x", "input", args=(2,)),
            N("w", "input", args=(2,)),
            N("encoded", "mul", ("x", "w")),
        ),
        "encoded",
    )


PAIRS = (
    ("a", (1.0, 0.4), (0.5, -0.7)),
    ("b", (-0.6, 0.8), (0.9, 0.2)),
    ("c", (0.2, -0.9), (-0.4, 0.7)),
    ("d", (0.7, -0.3), (0.1, 0.8)),
)
WEIGHT = (0.8, -0.6)
TEMPERATURE = 1.1


def make_workers(program, layout="sharded", block_irrelevant=True):
    if layout == "sharded":
        groups = ((0, 2), (1, 3))
        workers = []
        for worker_id, indices in enumerate(groups):
            pairs = [
                PairInput(PAIRS[i][0], PAIRS[i][1], PAIRS[i][2], True)
                for i in indices
            ]
            if worker_id == 0:
                pairs.append(PairInput("padding", (9.0, 9.0), (9.0, 9.0), False))
            workers.append(
                WorkerShard(
                    f"worker-{worker_id}", Executor(program), pairs=pairs, budget=32
                )
            )
        return workers

    if layout == "reordered":
        groups = ((3, 1), (2, 0))
        workers = []
        for worker_id, indices in enumerate(groups):
            pairs = [
                PairInput(PAIRS[i][0], PAIRS[i][1], PAIRS[i][2], True)
                for i in indices
            ]
            pairs.append(
                PairInput(
                    f"fill-{worker_id}", (1.0, 1.0), (1.0, 1.0), False
                )
            )
            workers.append(
                WorkerShard(
                    f"reordered-{worker_id}", Executor(program), pairs=pairs
                )
            )
        return workers

    if layout == "separate-sides":
        queries = [SideRecord(pid, query) for pid, query, _ in PAIRS]
        candidates = [SideRecord(pid, candidate) for pid, _, candidate in PAIRS]
        return [
            WorkerShard("query-owner", Executor(program), queries=queries),
            WorkerShard("candidate-owner", Executor(program), candidates=candidates),
        ]

    raise ValueError(layout)


def run_batch(layout="sharded", block_size=2, **kwargs):
    program = build_mul_program()
    return contrastive_batch(
        make_workers(program, layout),
        TEMPERATURE,
        parameters={"w": WEIGHT},
        record_input="x",
        block_size=block_size,
        **kwargs,
    )


def reference_oracle():
    query_embeddings = [
        tuple(value * weight for value, weight in zip(query, WEIGHT))
        for _, query, _ in PAIRS
    ]
    candidate_embeddings = [
        tuple(value * weight for value, weight in zip(candidate, WEIGHT))
        for _, _, candidate in PAIRS
    ]
    return bidirectional_contrastive_reference(
        query_embeddings, candidate_embeddings, TEMPERATURE
    )


def assert_vectors_close(testcase, actual, expected, tolerance=1e-10):
    testcase.assertEqual(len(actual), len(expected))
    for actual_value, expected_value in zip(actual, expected, strict=True):
        testcase.assertAlmostEqual(
            actual_value, expected_value, delta=tolerance * max(1.0, abs(expected_value))
        )


class ContrastiveBatchTests(unittest.TestCase):
    def test_loss_and_gradients_match_full_batch_oracle(self):
        reference = reference_oracle()
        result = run_batch("sharded", block_size=2)

        self.assertAlmostEqual(result.loss, reference.loss, places=12)
        self.assertAlmostEqual(
            result.query_to_candidate_loss,
            reference.query_to_candidate_loss,
            places=12,
        )
        self.assertAlmostEqual(
            result.candidate_to_query_loss,
            reference.candidate_to_query_loss,
            places=12,
        )
        self.assertEqual(result.valid_count, len(PAIRS))
        self.assertEqual(result.evaluate_calls, 2 * len(PAIRS))
        self.assertEqual(result.differentiate_calls, 2 * len(PAIRS))

        expected_x = {}
        expected_w = [0.0, 0.0]
        executor = Executor(build_mul_program())
        for i, (pair_id, query, candidate) in enumerate(PAIRS):
            for side, raw, cotangent in (
                ("query", query, reference.query_cotangents[i]),
                ("candidate", candidate, reference.candidate_cotangents[i]),
            ):
                derivative = executor.differentiate(
                    {"x": raw, "w": WEIGHT},
                    seed=cotangent,
                    wrt=("x", "w"),
                )
                expected_x[(side, pair_id)] = derivative.gradients["x"]
                for dim in range(2):
                    expected_w[dim] += derivative.gradients["w"][dim]

        assert_vectors_close(self, result.parameter_gradients["w"], expected_w)
        self.assertEqual(len(result.input_gradients), 2 * len(PAIRS))
        for gradient in result.input_gradients:
            expected = expected_x[(gradient.side, gradient.pair_id)]
            assert_vectors_close(self, gradient.gradients["x"], expected)
            self.assertIn(gradient.worker_id, result.worker_gradients)

    def test_sharding_order_padding_and_block_size_are_invariant(self):
        baseline = run_batch("sharded", block_size=2)
        variants = [
            run_batch("sharded", block_size=1),
            run_batch("sharded", block_size=3),
            run_batch("reordered", block_size=1),
            run_batch("reordered", block_size=4),
            run_batch("separate-sides", block_size=2),
        ]
        for result in variants:
            self.assertAlmostEqual(result.loss, baseline.loss, places=12)
            assert_vectors_close(
                self,
                result.parameter_gradients["w"],
                baseline.parameter_gradients["w"],
                tolerance=1e-12,
            )
            by_key = {
                (gradient.side, gradient.pair_id): gradient.gradients["x"]
                for gradient in result.input_gradients
            }
            baseline_by_key = {
                (gradient.side, gradient.pair_id): gradient.gradients["x"]
                for gradient in baseline.input_gradients
            }
            self.assertEqual(set(by_key), set(baseline_by_key))
            for key in baseline_by_key:
                assert_vectors_close(self, by_key[key], baseline_by_key[key], 1e-12)

    def test_input_and_parameter_gradients_pass_finite_difference(self):
        result = run_batch("sharded", block_size=2)
        step = 1e-5

        def loss_with_weight(weight):
            return contrastive_batch(
                make_workers(build_mul_program(), "sharded"),
                TEMPERATURE,
                parameters={"w": weight},
                record_input="x",
                block_size=2,
            ).loss

        for dim in range(2):
            plus = list(WEIGHT)
            minus = list(WEIGHT)
            plus[dim] += step
            minus[dim] -= step
            numerical = (loss_with_weight(tuple(plus)) - loss_with_weight(tuple(minus))) / (
                2 * step
            )
            self.assertAlmostEqual(
                result.parameter_gradients["w"][dim], numerical, delta=2e-6
            )

        target = next(
            gradient
            for gradient in result.input_gradients
            if gradient.side == "query" and gradient.pair_id == "a"
        )
        pair_index = 0
        for dim in range(2):
            def loss_with_record_delta(delta):
                changed = []
                for index, (pair_id, query, candidate) in enumerate(PAIRS):
                    query_values = list(query)
                    if index == pair_index:
                        query_values[dim] += delta
                    changed.append((pair_id, tuple(query_values), candidate))
                program = build_mul_program()
                workers = []
                for worker_id, indices in ((0, (0, 2)), (1, (1, 3))):
                    pairs = [
                        PairInput(
                            changed[i][0], changed[i][1], changed[i][2], True
                        )
                        for i in indices
                    ]
                    workers.append(
                        WorkerShard(
                            f"worker-{worker_id}",
                            Executor(program),
                            pairs=pairs,
                            budget=32,
                        )
                    )
                return contrastive_batch(
                    workers,
                    TEMPERATURE,
                    parameters={"w": WEIGHT},
                    record_input="x",
                    block_size=2,
                ).loss

            numerical = (
                loss_with_record_delta(step) - loss_with_record_delta(-step)
            ) / (2 * step)
            self.assertAlmostEqual(
                target.gradients["x"][dim], numerical, delta=3e-6
            )

    def test_worker_mailbox_contains_only_owned_records(self):
        program = build_mul_program()
        workers = make_workers(program, "separate-sides")
        result = contrastive_batch(
            workers,
            TEMPERATURE,
            parameters={"w": WEIGHT},
            record_input="x",
            block_size=1,
        )
        query_owner = result.worker_gradients["query-owner"]
        candidate_owner = result.worker_gradients["candidate-owner"]
        self.assertEqual(set(query_owner["query"]), {pair[0] for pair in PAIRS})
        self.assertEqual(query_owner["candidate"], {})
        self.assertEqual(candidate_owner["query"], {})
        self.assertEqual(
            set(candidate_owner["candidate"]), {pair[0] for pair in PAIRS}
        )
        self.assertEqual(result.max_score_block_cells, 1)

        # The same gradient mapping is delivered to the endpoint's mailbox.
        query_worker, candidate_worker = workers
        self.assertIs(
            query_worker.received_input_gradients["query"]["a"],
            query_owner["query"]["a"],
        )
        self.assertIs(
            candidate_worker.received_input_gradients["candidate"]["d"],
            candidate_owner["candidate"]["d"],
        )
        self.assertEqual(set(query_worker.received_input_gradients["candidate"]), set())
        self.assertEqual(set(candidate_worker.received_input_gradients["query"]), set())

    def test_singleton_batch_has_zero_loss_and_gradients(self):
        program = build_mul_program()
        worker = WorkerShard(
            "solo",
            Executor(program),
            pairs=[PairInput("only", (1.0, 0.0), (1.0, 1.0))],
        )
        result = contrastive_batch(
            [worker], 2.0, parameters={"w": WEIGHT}, record_input="x"
        )
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(result.parameter_gradients["w"], (0.0, 0.0))
        for gradient in result.input_gradients:
            self.assertEqual(gradient.gradients["x"], (0.0, 0.0))

    def test_pairing_failures_are_explicit_batch_failures(self):
        program = build_mul_program()

        duplicate_workers = [
            WorkerShard(
                "a",
                Executor(program),
                pairs=[PairInput("p", (1.0, 2.0), (1.0, 2.0))],
            ),
            WorkerShard(
                "b",
                Executor(program),
                pairs=[PairInput("p", (2.0, 2.0), (2.0, 2.0))],
            ),
        ]
        with self.assertRaises(PairingError):
            contrastive_batch(
                duplicate_workers,
                TEMPERATURE,
                parameters={"w": WEIGHT},
                record_input="x",
            )

        mismatched_workers = [
            WorkerShard(
                "queries",
                Executor(program),
                queries=[SideRecord("p", (1.0, 2.0))],
            ),
            WorkerShard(
                "candidates",
                Executor(program),
                candidates=[SideRecord("q", (1.0, 2.0))],
            ),
        ]
        with self.assertRaises(PairingError):
            contrastive_batch(
                mismatched_workers,
                TEMPERATURE,
                parameters={"w": WEIGHT},
                record_input="x",
            )

        with self.assertRaises(TemperatureError):
            contrastive_batch(
                [WorkerShard("a", Executor(program), pairs=[
                    PairInput("p", (1.0, 0.0), (1.0, 0.0))
                ])],
                0.0,
                parameters={"w": WEIGHT},
                record_input="x",
            )

        with self.assertRaises(ContrastiveError):
            contrastive_batch([], TEMPERATURE)

    def test_sum_direction_reduction_uses_unnormalized_direction_total(self):
        mean = run_batch("sharded", block_size=2)
        total = run_batch("sharded", block_size=2, direction_reduction="sum")

        self.assertEqual(mean.direction_reduction, "mean")
        self.assertEqual(total.direction_reduction, "sum")
        self.assertAlmostEqual(
            mean.loss,
            0.5 * (mean.query_to_candidate_loss + mean.candidate_to_query_loss),
            places=12,
        )
        self.assertAlmostEqual(
            total.loss,
            mean.query_to_candidate_loss + mean.candidate_to_query_loss,
            places=12,
        )
        assert_vectors_close(
            self,
            total.parameter_gradients["w"],
            tuple(2.0 * value for value in mean.parameter_gradients["w"]),
            tolerance=1e-12,
        )
        mean_inputs = {
            (gradient.side, gradient.pair_id): gradient.gradients["x"]
            for gradient in mean.input_gradients
        }
        for gradient in total.input_gradients:
            expected = tuple(
                2.0 * value
                for value in mean_inputs[(gradient.side, gradient.pair_id)]
            )
            assert_vectors_close(
                self, gradient.gradients["x"], expected, tolerance=1e-12
            )

        with self.assertRaises(ValueError):
            run_batch(direction_reduction="invalid")

    def test_configurable_wrapper_and_alias(self):
        runner = DistributedContrastiveLoss(
            TEMPERATURE,
            parameters={"w": WEIGHT},
            record_input="x",
            block_size=1,
        )
        result = runner(make_workers(build_mul_program(), "sharded"))
        self.assertEqual(result.valid_count, 4)
        self.assertTrue(callable(runner))


if __name__ == "__main__":
    unittest.main()
