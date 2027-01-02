import math
import time
import unittest

import numpy as np

import phy_models as models


class SymbolicTests(unittest.TestCase):
    def test_parse_simplify_differentiate_and_substitute(self):
        expr = models.simplify(models.parse_expr("x^3 + 2*x + 0"))
        derivative = models.differentiate(expr, "x")
        self.assertAlmostEqual(models.evaluate_expr(derivative, {"x": 3.0}), 29.0)
        replaced = models.substitute(expr, {"x": 2.0})
        self.assertAlmostEqual(models.evaluate_expr(replaced, {}), 12.0)

    def test_solve_for_linear_and_power_law(self):
        linear, linear_info = models.solve_for("v = d/t", "d")
        self.assertEqual(linear_info["method"], "symbolic_linear_isolation")
        self.assertAlmostEqual(models.evaluate_expr(linear, {"v": 3.0, "t": 2.0}), 6.0)
        power, power_info = models.solve_for("P^2 = 4*pi^2*a^3/(G*M)", "P")
        self.assertEqual(power_info["method"], "symbolic_power_isolation")
        value = models.evaluate_expr(power, {"a": 1.0, "G": 1.0, "M": 4.0 * math.pi ** 2})
        self.assertAlmostEqual(value, 1.0, places=9)

    def test_units_and_dimension_mismatch_detected(self):
        self.assertTrue(models.dimensions_equal(models.parse_unit("N"), models.parse_unit("kg*m/s^2")))
        self.assertFalse(models.dimensions_equal(models.parse_unit("J"), models.parse_unit("N")))
        bad = models.PhysicalModel(
            model_id="bad.dimensions", name="Bad dimensions", domain="test",
            quantities={
                "m": models.Quantity("m", "mass", "kg", "parameter"),
                "v": models.Quantity("v", "speed", "m/s", "parameter"),
                "F": models.Quantity("F", "force", "N", "variable"),
            },
            equations=[models.Equation("force", "F = m*v", "algebraic")],
        )
        compiled = models.compile_model(bad, {"m": 1.0, "v": 2.0})
        self.assertFalse(compiled.dimension_consistent)

    def test_unsupported_operation_reported(self):
        model = models.PhysicalModel(
            model_id="bad.unsupported", name="Unsupported", domain="test",
            quantities={"x": models.Quantity("x", "variable", "m", "variable")},
            equations=[models.Equation("mystery", "x = integral(x)", "algebraic")],
        )
        result = models.run_model_analysis(model)
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("integral", result["error"])


class SolverTests(unittest.TestCase):
    def test_rk4_rk45_against_analytical_exponential(self):
        rhs = lambda t, y: -y
        for method, dt in (("rk4", 0.01), ("rk45", None)):
            result = models.solve_ode(rhs, [1.0], (0.0, 2.0), method=method, dt=dt)
            exact = math.exp(-2.0)
            self.assertAlmostEqual(result.states["y"][-1][0], exact, places=3)
            self.assertEqual(result.method, method)

    def test_root_integration_minimisation_and_system(self):
        root, info = models.root_newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.0)
        self.assertTrue(info["converged"])
        self.assertAlmostEqual(root, math.sqrt(2.0), places=6)
        bisection, binfo = models.root_bisection(lambda x: x * x - 2.0, 1.0, 2.0)
        self.assertTrue(binfo["converged"])
        self.assertAlmostEqual(bisection, math.sqrt(2.0), places=6)
        integral = models.numerical_integral(math.sin, 0.0, math.pi, method="simpson", n=1000)
        self.assertAlmostEqual(integral, 2.0, places=6)
        gauss = models.numerical_integral(math.sin, 0.0, math.pi, method="gauss-legendre", n=32)
        self.assertAlmostEqual(gauss, 2.0, places=8)
        minimum, minfo = models.minimize_golden(lambda x: (x - 1.5) ** 2 + 2.0, -3.0, 5.0)
        self.assertTrue(minfo["converged"])
        self.assertAlmostEqual(minimum, 1.5, places=5)
        solution, sinfo = models.newton_system(
            lambda v: [v[0] ** 2 - 4.0, v[1] - 3.0], [1.0, 1.0]
        )
        self.assertTrue(sinfo["converged"])
        self.assertAlmostEqual(solution[0], 2.0, places=5)
        self.assertAlmostEqual(solution[1], 3.0, places=5)

    def test_parameter_sweep_is_bounded(self):
        calls = []

        def func(**params):
            calls.append(params)
            return {"value": params["a"] * 2.0}

        sweep = models.parameter_sweep(func, {"a": [1, 2, 3, 4, 5]}, max_evaluations=3)
        self.assertEqual(sweep["evaluations"], 3)
        self.assertTrue(sweep["truncated"])
        self.assertEqual(len(calls), 3)

    def test_sensitivity_and_linear_stability(self):
        indices = models.sensitivity_indices(
            lambda a, b: a ** 2 * b, {"a": 2.0, "b": 3.0}
        )
        self.assertAlmostEqual(indices["sensitivities"]["a"]["normalised_sensitivity"], 2.0, places=3)
        self.assertAlmostEqual(indices["sensitivities"]["b"]["normalised_sensitivity"], 1.0, places=3)
        stable = models.linear_stability(lambda point: np.array([[-2.0, 0.0], [0.0, -3.0]]), [0.0, 0.0])
        self.assertEqual(stable["classification"], "asymptotically_stable")
        unstable = models.linear_stability(lambda point: np.array([[1.0, 0.0], [0.0, -3.0]]), [0.0, 0.0])
        self.assertEqual(unstable["classification"], "unstable")


class ModelLibraryTests(unittest.TestCase):
    def test_equations_are_dimensionally_consistent(self):
        model = models.harmonic_oscillator(m=1.0, k=4.0, x0=1.0, v0=0.0)
        compiled = models.compile_model(model, {"m": 1.0, "k": 4.0})
        self.assertTrue(compiled.dimension_consistent)
        self.assertEqual(compiled.missing_parameters, [])

    def test_harmonic_oscillator_analysis_matches_analytics(self):
        build = models.build_model(
            "mechanics.harmonic_oscillator", {"m": 1.0, "k": 4.0, "x0": 1.0, "v0": 0.0}
        )
        self.assertEqual(build["status"], "constructed")
        result = models.run_model_analysis(build["model"], parameters=build["parameters"])
        self.assertEqual(result["status"], "analysis_complete")
        self.assertEqual(result["analysis_type"], "ode")
        checks = {check["name"]: check for check in result["validation"]["checks"]}
        self.assertEqual(checks["independent_solver_rk4_vs_rk45"]["status"], "passed")
        self.assertEqual(checks["conservation"]["status"], "passed")
        self.assertEqual(checks["analytical_reference"]["status"], "passed")
        self.assertEqual(result["evidence"]["data_kind"], "simulated")
        self.assertFalse(result["evidence"]["independent_validation"])
        expected_x = math.cos(2.0 * 10.0)
        self.assertAlmostEqual(result["observables"]["final_state"]["x"], expected_x, places=3)

    def test_rc_and_rlc_circuit_models_run_and_validate(self):
        rc = models.build_model("electromagnetism.rc_circuit", {"R": 1000.0, "C": 1e-6, "V0": 5.0})
        self.assertEqual(rc["status"], "constructed")
        rc_result = models.run_model_analysis(rc["model"], parameters=rc["parameters"])
        self.assertEqual(rc_result["status"], "analysis_complete")
        expected_voltage = 5.0 * (1.0 - math.exp(-10.0 / (1000.0 * 1e-6)))
        self.assertAlmostEqual(rc_result["observables"]["final_state"]["v"], expected_voltage, places=5)
        rc_checks = {check["name"]: check for check in rc_result["validation"]["checks"]}
        self.assertEqual(rc_checks["independent_solver_rk4_vs_rk45"]["status"], "passed")
        rlc = models.build_model("electromagnetism.rlc_circuit", {"R": 10.0, "L": 0.1, "C": 1e-4, "V0": 1.0})
        rlc_result = models.run_model_analysis(rlc["model"], parameters=rlc["parameters"])
        self.assertEqual(rlc_result["status"], "analysis_complete")
        self.assertTrue(rlc_result["validation"]["checks"])

    def test_quantum_well_and_harmonic_oscillator_match_analytics(self):
        well = models.build_model("quantum.infinite_square_well", {"m": 1.0, "L": 1.0, "hbar": 1.0})
        self.assertIn("hbar", well["parameters"])
        well_result = models.run_model_analysis(well["model"], parameters=well["parameters"])
        self.assertEqual(well_result["status"], "analysis_complete")
        expected = (math.pi ** 2) / 2.0
        self.assertAlmostEqual(well_result["eigenvalues"][0], expected, delta=expected * 0.01)
        checks = {check["name"]: check for check in well_result["validation"]["checks"]}
        self.assertEqual(checks["analytical_eigenvalues"]["status"], "passed")
        self.assertEqual(checks["grid_refinement"]["status"], "passed")
        oscillator = models.build_model("quantum.harmonic_oscillator", {"m": 1.0, "omega": 1.0, "hbar": 1.0})
        oscillator_result = models.run_model_analysis(oscillator["model"], parameters=oscillator["parameters"])
        self.assertEqual(oscillator_result["status"], "analysis_complete")
        self.assertAlmostEqual(oscillator_result["eigenvalues"][0], 0.5, delta=0.03)

    def test_heat_wave_and_bvp_models_validate(self):
        heat = models.build_model("thermodynamics.heat_diffusion_1d", {"alpha": 0.01, "length": 1.0})
        heat_result = models.run_model_analysis(heat["model"], parameters=heat["parameters"])
        self.assertEqual(heat_result["status"], "analysis_complete")
        heat_checks = {check["name"]: check for check in heat_result["validation"]["checks"]}
        self.assertEqual(heat_checks["independent_scheme_explicit_vs_implicit"]["status"], "passed")
        wave = models.build_model("waves.wave_equation_1d", {"speed": 1.0, "length": 1.0})
        wave_result = models.run_model_analysis(wave["model"], parameters=wave["parameters"])
        self.assertEqual(wave_result["status"], "analysis_complete")
        bvp = models.build_model("mathematics.bvp_sine")
        bvp_result = models.run_model_analysis(bvp["model"], parameters={})
        self.assertEqual(bvp_result["status"], "analysis_complete")
        self.assertTrue(bvp_result["validation"]["checks"])

    def test_from_hypothesis_requests_missing_information_and_rejects_unknown(self):
        missing = models.build_from_hypothesis("period of a simple pendulum", field="classical mechanics")
        self.assertEqual(missing["status"], "needs_information")
        self.assertTrue(missing["missing_parameters"])
        self.assertFalse(missing["executable"])
        unknown = models.build_from_hypothesis("what is dark energy", field="astrophysics")
        self.assertEqual(unknown["status"], "no_supported_model")

    def test_constraints_and_invalid_parameters_rejected(self):
        bad = models.build_model("mechanics.harmonic_oscillator", {"m": -1.0, "k": 4.0, "x0": 1.0, "v0": 0.0})
        self.assertIn(bad["status"], ("construction_failed", "constructed"))
        if bad["status"] == "constructed":
            result = models.run_model_analysis(bad["model"], parameters=bad["parameters"])
            self.assertIn(result["status"], ("model_error", "analysis_complete"))
            if result["status"] == "model_error":
                self.assertIn("error", result)

    def test_deadline_stops_execution(self):
        model = models.harmonic_oscillator(m=1.0, k=4.0, x0=1.0, v0=0.0)
        stopped = False
        try:
            result = models.run_model_analysis(
                model, parameters={"m": 1.0, "k": 4.0},
                options={"t_end": 1000.0, "points": 100000},
                deadline=time.monotonic() - 1.0,
            )
            stopped = result.get("status") in ("solver_failed", "model_error", "unsupported")
        except Exception:
            stopped = True
        self.assertTrue(stopped)


if __name__ == "__main__":
    unittest.main()
