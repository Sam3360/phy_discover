import math
import unittest

import numpy as np

from phy_inference import (
    confidence_interval,
    fit_nonlinear_model,
    fit_power_law_candidates,
    linear_uncertainty_propagation,
    rank_experiment_settings,
    robustness_leave_one_out,
    scientific_conclusion,
)


class ScientificInferenceTests(unittest.TestCase):
    def test_linear_uncertainty_propagation_and_missing_covariance(self):
        covariance = np.array([[0.01, 0.0], [0.0, 0.04]])
        result = linear_uncertainty_propagation(
            lambda x, y: x * y,
            {"x": 2.0, "y": 3.0},
            covariance=covariance,
            variable_names=["x", "y"],
            monte_carlo_samples=1000,
            seed=7,
        )
        self.assertGreater(result["standard_uncertainty"], 0)
        self.assertIn("monte_carlo", result)

        missing = linear_uncertainty_propagation(
            lambda x: x ** 2,
            {"x": 2.0},
            covariance=None,
        )
        self.assertEqual(missing["monte_carlo"]["status"], "not_available")

    def test_parameter_estimation_reports_confidence_and_identifiability(self):
        rng = np.random.default_rng(3)
        x = np.linspace(1.0, 5.0, 30)
        y = 2.5 * x + 1.2 + rng.normal(0, 0.05, x.size)

        def linear(columns, slope, intercept):
            return slope * columns[:, 0] + intercept

        result = fit_nonlinear_model(linear, x, y, [2.0, 1.0], bootstrap=30, seed=5)
        slope = result["parameter_values"]["parameter_0"]
        intercept = result["parameter_values"]["parameter_1"]
        self.assertAlmostEqual(slope, 2.5, delta=0.2)
        self.assertAlmostEqual(intercept, 1.2, delta=0.3)
        self.assertIn(result["identifiability"], ("identifiable", "poorly_constrained"))
        self.assertIsNotNone(result["covariance"])
        self.assertIn("AIC", result["information_criteria"])

    def test_power_law_model_comparison_and_cross_validation(self):
        x = np.linspace(1.0, 10.0, 40)
        y = 3.2 * x ** 2
        result = fit_power_law_candidates({"x": x, "y": y}, "y", seed=11)
        self.assertEqual(result["status"], "available")
        self.assertGreaterEqual(len(result["models"]), 2)
        self.assertIn("y = c *", result["best_by_AIC"])
        self.assertIn("cross_validation", result["models"][0])

    def test_leave_one_out_and_experiment_ranking(self):
        x = np.linspace(1.0, 8.0, 12)
        y = 2.0 * x + 0.1

        def linear(columns, slope, intercept):
            return slope * columns[:, 0] + intercept

        robustness = robustness_leave_one_out(linear, x, y, [2.0, 0.1], seed=4)
        self.assertIn(robustness["status"], ("stable", "unstable", "not_performed"))

        ranked = rank_experiment_settings(
            {
                "low_pressure": {"model_a": 1.0, "model_b": 1.2},
                "high_pressure": {"model_a": 4.0, "model_b": 7.0},
            },
            measurement_uncertainties={"low_pressure": 0.1, "high_pressure": 0.2},
            feasibility={"low_pressure": True, "high_pressure": True},
        )
        self.assertEqual(ranked["recommendations"][0]["setting"], "high_pressure")

    def test_scientific_conclusion_fails_closed_for_unknown_independence(self):
        records = [{
            "evidence_id": "e1",
            "evidence_class": "catalogue",
            "outcome": "supporting",
            "independence_assessment": {"status": "unknown"},
        }]
        conclusion = scientific_conclusion(records)
        self.assertEqual(
            conclusion["classification"],
            "insufficient_independent_evidence",
        )
        self.assertFalse(conclusion["new_physics_claimed"])


if __name__ == "__main__":
    unittest.main()
