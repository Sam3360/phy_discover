import tempfile
import unittest
from pathlib import Path

import numpy as np

from phy_discover import (
    Config,
    DataBundle,
    Entry,
    Experiment,
    Feature,
    Relation,
    accept,
    analyze,
    discover,
    evaluate_relation,
    score_entry,
    to_experiments,
    terms_match,
)


def experiments(n=120):
    rng = np.random.default_rng(411)
    out = []
    for i, scale in enumerate((0.7, 1.0, 1.8)):
        length = np.exp(rng.uniform(np.log(0.1 * scale), np.log(5 * scale), n))
        gravity = np.exp(rng.uniform(np.log(1.0 / scale), np.log(25.0 / scale), n))
        period = 2 * np.pi * np.sqrt(length / gravity)
        period *= 1 + rng.normal(0, 0.002, n)
        out.append(Experiment(f"run-{i}", {"L": length, "g": gravity, "T": period}))
    return out


class ValidationSplitTests(unittest.TestCase):
    def test_three_or_more_experiments_reserve_a_whole_experiment(self):
        exps = experiments(40)
        bundle = DataBundle(exps, Config(seed=12))
        held_out = np.unique(bundle.test.exp_id)

        self.assertEqual(len(held_out), 1)
        self.assertEqual(bundle.test.n, exps[int(held_out[0])].n)
        self.assertFalse(np.intersect1d(bundle.test.exp_id, bundle.train.exp_id).size)
        self.assertFalse(np.intersect1d(bundle.test.exp_id, bundle.val.exp_id).size)
        self.assertEqual(bundle.validation_strategy, "held-out experiment")

    def test_two_experiments_use_within_experiment_holdout(self):
        bundle = DataBundle(experiments(40)[:2], Config(seed=12))

        self.assertEqual(set(bundle.test.exp_id), {0, 1})
        self.assertEqual(bundle.validation_strategy, "held-out rows within each experiment")

    def test_test_experiment_does_not_change_search_eligibility(self):
        source = [Experiment(f"run-{i}", {"x": np.ones(30), "y": np.arange(30, dtype=float)})
                  for i in range(3)]
        held_out = int(DataBundle(source, Config(seed=12)).test.exp_id[0])
        source[held_out] = Experiment(
            source[held_out].name,
            {"x": np.linspace(1, 3, 30), "y": np.arange(30, dtype=float)},
        )
        bundle = DataBundle(source, Config(seed=12, verbose=False))

        self.assertFalse(analyze(bundle, bundle.cfg)["x"]["varying"])

    def test_final_experiment_is_not_used_to_accept_a_candidate(self):
        original = experiments(50)
        baseline = DataBundle(original, Config(seed=7))
        held_out = int(baseline.test.exp_id[0])
        altered = []
        for i, exp in enumerate(original):
            cols = dict(exp.cols)
            if i == held_out:
                cols["T"] = cols["T"] * 4
            altered.append(Experiment(exp.name, cols))

        bundle = DataBundle(altered, Config(seed=7, accept_err=0.05))
        relation = Relation(Feature.mono({"T": 1}), [(2 * np.pi, Feature.mono({"L": 0.5, "g": -0.5}))])
        stats = evaluate_relation(relation, bundle)

        self.assertGreater(stats["test"], 0.5)
        self.assertLess(stats["max_exp"], 0.01)
        self.assertTrue(accept(stats, bundle.cfg))
        entry = Entry(relation, "test", stats, 0.01, [], [])
        entry.cls = "NOVEL"
        score_entry(entry, bundle)
        validation_score = dict(entry.scores)
        entry.stats["test"] = 0.0
        score_entry(entry, bundle)
        self.assertEqual(entry.scores, validation_score)


class DiscoveryRegressionTests(unittest.TestCase):
    def test_recovers_noisy_pendulum_law_and_reports_holdout_protocol(self):
        result = discover(
            [dict(exp.cols) for exp in experiments(120)],
            outputs=["T"],
            dims={"L": (0, 1, 0), "g": (0, 1, -2), "T": (0, 0, 1)},
            base_dims=["M", "L", "T"],
            seed=42,
            accept_err=0.02,
            log_fit_tol=0.02,
        )
        truth = [
            (1, Feature.mono({"T": 1})),
            (-2 * np.pi, Feature.mono({"L": 0.5, "g": -0.5})),
        ]
        matching = [e for e in result.entries if terms_match(e.rel.terms(), truth)]

        self.assertTrue(matching)
        self.assertLess(matching[0].stats["test"], 0.02)
        self.assertEqual(matching[0].dim, "consistent")
        report = result.to_dict()
        self.assertEqual(report["validation_strategy"], "held-out experiment")
        self.assertFalse(report["final_holdout_used_for_selection"])

    def test_candidate_failing_final_holdout_is_not_saved_as_memory(self):
        source = experiments(120)
        bundle = DataBundle(source, Config(seed=23))
        held_out = int(bundle.test.exp_id[0])
        altered = []
        for i, exp in enumerate(source):
            cols = dict(exp.cols)
            if i == held_out:
                cols["T"] *= 4
            altered.append(cols)

        with tempfile.TemporaryDirectory() as directory:
            memory_path = Path(directory) / "memory.json"
            result = discover(altered, outputs=["T"], seed=23, accept_err=0.05, memory=memory_path)

        self.assertTrue(any(e.stats["test"] > 0.05 for e in result.entries))
        self.assertEqual(result.memory.data["laws"], [])
        self.assertEqual(result.memory.data["constants"], [])
        self.assertEqual(result.memory.data["exponents"], {})

    def test_independent_noise_does_not_produce_an_accepted_law(self):
        rng = np.random.default_rng(9001)
        data = []
        for _ in range(3):
            data.append({
                "x": np.exp(rng.uniform(-2, 2, 120)),
                "z": np.exp(rng.uniform(-2, 2, 120)),
                "Y": np.exp(rng.uniform(-2, 2, 120)),
            })

        result = discover(data, outputs=["Y"], seed=4)

        self.assertEqual(result.entries, [])

    def test_missing_rows_are_reported_and_finite_outliers_are_preserved(self):
        x = np.arange(40, dtype=float)
        y = 2 * x
        x[0] = np.nan
        y[1] = np.nan
        y[2] = 1000.0
        parsed, notes = to_experiments({"x": x, "y": y})

        self.assertEqual(parsed[0].n, 38)
        self.assertIn(1000.0, parsed[0].cols["y"])
        self.assertTrue(any("dropped 2 rows with missing values" in note for note in notes))
        bundle = DataBundle(parsed, Config(seed=4))
        relation = Relation(Feature.mono({"y": 1}), [(2, Feature.mono({"x": 1}))])
        self.assertGreater(evaluate_relation(relation, bundle)["residual_outliers"], 0)

    def test_small_complete_dataset_below_old_cutoff_is_loadable(self):
        x = np.arange(15, dtype=float)
        parsed, _ = to_experiments({"x": x, "y": 2 * x})

        self.assertEqual(parsed[0].n, 15)


if __name__ == "__main__":
    unittest.main()
