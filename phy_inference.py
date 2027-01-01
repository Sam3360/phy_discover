"""Reusable scientific inference for phy_discover.

The module intentionally reports failures and missing information.  It is not
calibrated as a substitute for domain-specific statistical analysis.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np


def _finite(array):
    try:
        values = np.asarray(array, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Uncertainty and data values must be numeric") from exc
    if values.ndim != 1:
        raise ValueError("Inference arrays must be one-dimensional")
    return values


def confidence_interval(values, confidence=0.95, method="percentile"):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "status": "not_available",
            "reason": "No finite values were available.",
            "method": method,
        }
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    alpha = (1.0 - confidence) / 2.0
    if method == "percentile":
        lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
        estimate = float(np.mean(values))
    else:
        raise ValueError(f"Unsupported interval method: {method}")
    return {
        "status": "available",
        "estimate": float(estimate),
        "lower": float(lower),
        "upper": float(upper),
        "confidence": float(confidence),
        "method": "percentile",
        "sample_count": int(values.size),
        "limitations": [
            "Bootstrap/Monte Carlo percentiles are not guaranteed to be calibrated.",
            "Correlated observations may reduce effective sample size.",
        ],
    }


def linear_uncertainty_propagation(function, nominal, covariance=None,
                                   variable_names=None, seed=42, monte_carlo_samples=5000):
    """Propagate uncertainty with both an optional covariance linearization and Monte Carlo."""
    nominal_values = np.asarray(list(nominal.values()), dtype=float)
    names = list(variable_names or nominal.keys())
    if covariance is None:
        covariance = np.zeros((len(names), len(names)), dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (len(names), len(names)):
        raise ValueError("covariance dimensions must match the nominal variables")

    base = float(function(**nominal))
    jacobian = []
    epsilon = 1e-6
    for index, name in enumerate(names):
        step = epsilon * max(1.0, abs(nominal_values[index]))
        plus = dict(nominal)
        minus = dict(nominal)
        plus[name] = nominal[name] + step
        minus[name] = nominal[name] - step
        jacobian.append((float(function(**plus)) - float(function(**minus))) / (2.0 * step))
    jacobian = np.asarray(jacobian, dtype=float)
    variance = float(jacobian @ covariance @ jacobian)
    linear = {
        "status": "available",
        "method": "finite_difference_linearization",
        "nominal": base,
        "standard_uncertainty": math.sqrt(max(0.0, variance)),
        "variance": max(0.0, variance),
        "jacobian": dict(zip(names, [float(value) for value in jacobian]))
    }

    if covariance.size and not np.allclose(covariance, 0.0):
        rng = np.random.default_rng(seed)
        try:
            samples = rng.multivariate_normal(nominal_values, covariance,
                                              size=monte_carlo_samples)
        except (ValueError, np.linalg.LinAlgError) as exc:
            linear["covariance_warning"] = str(exc)
            return linear
        outputs = []
        for row in samples:
            kwargs = dict(nominal)
            kwargs.update({name: float(row[index]) for index, name in enumerate(names)})
            try:
                value = float(function(**kwargs))
                if math.isfinite(value):
                    outputs.append(value)
            except (ArithmeticError, OverflowError, TypeError, ValueError):
                continue
        linear["monte_carlo"] = confidence_interval(outputs)
    else:
        linear["monte_carlo"] = {
            "status": "not_available",
            "reason": "No nonzero covariance or uncertainty information was supplied.",
        }
    linear["limitations"] = [
        "Finite-difference linearization may fail for nonlinear functions or discontinuities.",
        "Monte Carlo intervals assume the supplied covariance matrix represents the uncertainty.",
    ]
    return linear


@dataclass
class ParameterEstimate:
    name: str
    value: float
    std: float | None
    lower: float | None
    upper: float | None

    def to_dict(self):
        return {
            "name": self.name,
            "value": self.value,
            "standard_uncertainty": self.std,
            "confidence_interval_95": (
                {"lower": self.lower, "upper": self.upper}
                if self.lower is not None and self.upper is not None
                else None
            ),
        }


def fit_nonlinear_model(model: Callable, x, y, initial, uncertainty=None,
                        bounds=None, seed=42, bootstrap=200, cv_folds=5):
    """Fit a general callable model y=model(x, *parameters).

    Uses NumPy least squares, covariance from the Jacobian, optional weighted
    residuals, bootstrap intervals, cross-validation and stability screens.
    """
    x = np.asarray(x, dtype=float)
    y = _finite(y)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != y.size:
        raise ValueError("Model input rows and observations must have equal lengths")
    initial_array = np.asarray(initial, dtype=float)
    if initial_array.ndim != 1 or initial_array.size == 0:
        raise ValueError("initial parameters must be a nonempty 1D array")
    if uncertainty is not None:
        uncertainty = _finite(uncertainty)
        if uncertainty.size != y.size or np.any(~np.isfinite(uncertainty)) or np.any(uncertainty <= 0):
            raise ValueError("Uncertainties must be positive, finite and aligned with observations")

    def residual(parameters):
        try:
            prediction = np.asarray(model(x, *parameters), dtype=float)
        except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            raise ValueError("Model evaluation failed during fitting") from exc
        if prediction.shape != y.shape:
            raise ValueError("Model predictions must match observation shape")
        residual_values = prediction - y
        if uncertainty is not None:
            residual_values = residual_values / uncertainty
        if not np.all(np.isfinite(residual_values)):
            raise ValueError("Model produced non-finite residuals")
        return residual_values

    try:
        import scipy.optimize
        if bounds is not None:
            lower = np.asarray([
                -np.inf if bound[0] is None else float(bound[0])
                for bound in bounds
            ], dtype=float)
            upper = np.asarray([
                np.inf if bound[1] is None else float(bound[1])
                for bound in bounds
            ], dtype=float)
        else:
            lower = np.full(initial_array.size, -np.inf)
            upper = np.full(initial_array.size, np.inf)
        result = scipy.optimize.least_squares(
            residual, initial_array, bounds=(lower, upper),
            max_nfev=5000,
        )
        parameters = np.asarray(result.x, dtype=float)
        jacobian = np.asarray(result.jac, dtype=float)
    except ImportError:
        # NumPy-only fallback using Gauss-Newton finite differences.
        parameters = initial_array.copy()
        jacobian = None
        for _ in range(100):
            base = residual(parameters)
            numerical_jacobian = []
            for index in range(parameters.size):
                step = 1e-6 * max(1.0, abs(parameters[index]))
                plus = parameters.copy()
                minus = parameters.copy()
                plus[index] += step
                minus[index] -= step
                numerical_jacobian.append((residual(plus) - residual(minus)) / (2.0 * step))
            numerical_jacobian = np.asarray(numerical_jacobian).T
            try:
                delta = np.linalg.lstsq(numerical_jacobian, -base, rcond=None)[0]
            except np.linalg.LinAlgError as exc:
                raise ValueError("Parameter linearization is singular") from exc
            candidate = parameters + delta
            if bounds is not None:
                candidate = np.clip(candidate,
                                     [-np.inf if bound[0] is None else bound[0]
                                      for bound in bounds],
                                     [np.inf if bound[1] is None else bound[1]
                                      for bound in bounds])
            if np.linalg.norm(delta) <= 1e-8 * (1.0 + np.linalg.norm(parameters)):
                parameters = candidate
                jacobian = numerical_jacobian
                break
            parameters = candidate
            jacobian = numerical_jacobian

    prediction = np.asarray(model(x, *parameters), dtype=float)
    residual_values = prediction - y
    if uncertainty is not None:
        standardized = residual_values / uncertainty
    else:
        standardized = residual_values
    rss = float(np.dot(residual_values, residual_values))
    n = int(y.size)
    k = int(parameters.size)
    dof = max(1, n - k)
    sigma2 = max(rss / dof, np.finfo(float).eps)

    covariance = None
    std = np.full(k, np.nan)
    if jacobian is not None:
        try:
            jtj = jacobian.T @ jacobian
            covariance = np.linalg.inv(jtj) * sigma2
            std = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
        except np.linalg.LinAlgError:
            covariance = None
    correlation = None
    poorly_constrained = []
    if covariance is not None:
        correlation = np.zeros_like(covariance)
        for i in range(k):
            for j in range(k):
                denominator = std[i] * std[j]
                correlation[i, j] = covariance[i, j] / denominator if denominator > 0 else 0.0
        poorly_constrained = [
            index for index in range(k)
            if not math.isfinite(std[index]) or std[index] > abs(parameters[index]) or
               (k > 1 and any(abs(correlation[index, other]) >= 0.95
                              for other in range(k) if other != index))
        ]

    bootstrap_values = []
    rng = np.random.default_rng(seed)
    for _ in range(max(0, int(bootstrap))):
        indexes = rng.integers(0, n, n)
        try:
            if bounds is not None:
                import scipy.optimize
                boot_result = scipy.optimize.least_squares(
                    lambda p: np.asarray(residual(p))[indexes],
                    parameters,
                    bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
                    max_nfev=1000,
                )
                bootstrap_values.append(boot_result.x)
            else:
                import scipy.optimize
                boot_result = scipy.optimize.least_squares(
                    lambda p: np.asarray(residual(p))[indexes],
                    parameters,
                    max_nfev=1000,
                )
                bootstrap_values.append(boot_result.x)
        except (ImportError, ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    bootstrap_values = np.asarray(bootstrap_values, dtype=float)

    estimates = []
    for index in range(k):
        interval = None
        if bootstrap_values.ndim == 2 and bootstrap_values.shape[0] >= 10:
            interval = confidence_interval(bootstrap_values[:, index], method="percentile")
            lower = interval["lower"]
            upper = interval["upper"]
        elif covariance is not None:
            lower = float(parameters[index] - 1.96 * std[index])
            upper = float(parameters[index] + 1.96 * std[index])
        else:
            lower = upper = None
        estimates.append(ParameterEstimate(
            name=f"parameter_{index}",
            value=float(parameters[index]),
            std=float(std[index]) if math.isfinite(std[index]) else None,
            lower=lower,
            upper=upper,
        ).to_dict())

    # Leave-one-out fitting screens parameter stability.
    stability = []
    if n >= k + 2:
        for omit in range(n):
            keep = np.arange(n) != omit
            if np.count_nonzero(keep) <= k:
                continue
            try:
                import scipy.optimize
                subset_result = scipy.optimize.least_squares(
                    lambda p: residual(p)[keep],
                    parameters,
                    max_nfev=1000,
                )
                stability.append([float(value) for value in subset_result.x])
            except (ImportError, ValueError, RuntimeError):
                continue
    stability = np.asarray(stability, dtype=float)

    log_likelihood = -0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0)
    aic = 2 * k - 2 * log_likelihood
    bic = k * math.log(n) - 2 * log_likelihood

    # Deterministic K-fold cross-validation.
    cv_errors = []
    if n >= max(3, cv_folds):
        folds = np.array_split(rng.permutation(n), cv_folds)
        for test in folds:
            train = np.setdiff1d(np.arange(n), test)
            if train.size <= k:
                continue
            try:
                import scipy.optimize
                fit_result = scipy.optimize.least_squares(
                    lambda p: residual(p)[train],
                    parameters,
                    max_nfev=1000,
                )
                test_prediction = np.asarray(model(x[test], *fit_result.x), dtype=float)
                test_scale = uncertainty[test] if uncertainty is not None else np.ones(test.size)
                cv_errors.extend(((test_prediction - y[test]) / test_scale).tolist())
            except (ImportError, ValueError, RuntimeError):
                continue
    cv_errors = np.asarray(cv_errors, dtype=float)

    identifiability = "identifiable"
    if covariance is None:
        identifiability = "unidentifiable_or_singular"
    elif poorly_constrained:
        identifiability = "poorly_constrained"

    correlation_matrix = correlation.tolist() if correlation is not None else None
    stability_status = "not_performed"
    stability_ranges = None
    if stability.ndim == 2 and stability.shape[0] >= 2:
        relative_spans = []
        for index in range(k):
            scale = max(1.0, abs(parameters[index]))
            relative_spans.append(float(np.ptp(stability[:, index]) / scale))
        stability_status = "stable" if max(relative_spans) < 0.20 else "unstable"
        stability_ranges = {
            f"parameter_{index}": {
                "min": float(np.min(stability[:, index])),
                "max": float(np.max(stability[:, index])),
                "relative_span": relative_spans[index],
            }
            for index in range(k)
        }

    return {
        "method": "weighted_nonlinear_least_squares" if uncertainty is not None else "nonlinear_least_squares",
        "parameters": estimates,
        "parameter_values": {f"parameter_{index}": float(value) for index, value in enumerate(parameters)},
        "covariance": covariance.tolist() if covariance is not None else None,
        "correlation_matrix": correlation_matrix,
        "identifiability": identifiability,
        "poorly_constrained_parameters": [
            f"parameter_{index}" for index in poorly_constrained
        ],
        "stability": {
            "status": stability_status,
            "leave_one_out_parameter_ranges": stability_ranges,
        },
        "residuals": {
            "raw": [float(value) for value in residual_values],
            "standardized": [float(value) for value in standardized],
            "mean": float(np.mean(residual_values)),
            "median_absolute": float(np.median(np.abs(residual_values))),
            "rss": rss,
        },
        "information_criteria": {
            "AIC": float(aic),
            "BIC": float(bic),
            "parameter_count": k,
            "sample_count": n,
            "limitations": [
                "AIC and BIC assume comparable likelihoods and a regular model.",
                "They do not establish which physical mechanism is correct.",
            ],
        },
        "cross_validation": {
            "status": "available" if cv_errors.size else "not_performed",
            "folds": cv_folds,
            "root_mean_squared_standardized_error": (
                float(np.sqrt(np.mean(cv_errors ** 2))) if cv_errors.size else None
            ),
        },
        "posterior_approximation": {
            "status": "normal_approximation" if covariance is not None else "not_available",
            "configuration": {
                "prior": "implicit locally-flat prior over finite fitted range",
                "likelihood": "Gaussian residual approximation",
                "credible_intervals": "Not a calibrated Bayesian posterior; covariance-based 95% limits.",
            },
        },
        "limitations": [
            "Fit uncertainty assumes regular local linearization and approximately independent residuals.",
            "If scipy is unavailable, NumPy Gauss-Newton is used and stability information may be incomplete.",
            "A fitted parameter does not establish the truth of its physical interpretation.",
        ],
    }


def fit_power_law_candidates(data: Mapping[str, Sequence], dependent: str,
                             uncertainty: Mapping[str, Sequence] | None = None,
                             candidate_exponents: Sequence[Sequence[float]] | None = None,
                             seed=42):
    """Fit generic power-law candidates y=c*product(x_i**p_i)."""
    if dependent not in data:
        raise ValueError(f"Dependent variable {dependent!r} is missing")
    y = _finite(data[dependent])
    independent = [name for name in data if name != dependent]
    if not independent:
        return {"status": "not_testable", "reason": "No independent variables were available."}
    x_columns = []
    names = []
    for name in independent:
        values = _finite(data[name])
        if values.size == y.size and np.all(values > 0) and np.all(np.isfinite(values)):
            x_columns.append(values)
            names.append(name)
    if not x_columns:
        return {
            "status": "not_testable",
            "reason": "No positive finite independent variables are available for power-law fitting.",
            "independent_variables": independent,
        }
    x = np.column_stack(x_columns)
    sigma = None
    if uncertainty and dependent in uncertainty:
        sigma = _finite(uncertainty[dependent])

    exponent_sets = list(candidate_exponents or [])
    if not exponent_sets:
        exponent_sets = [
            tuple([1.0] * len(names)),
            tuple([0.5] * len(names)),
            tuple([2.0] * len(names)),
        ]
    candidates = []
    for exponents in exponent_sets:
        exponents = tuple(float(value) for value in exponents)
        if len(exponents) != len(names):
            continue
        def model(columns, coefficient):
            prediction = np.full(columns.shape[0], float(coefficient))
            for column_index, exponent in enumerate(exponents):
                prediction = prediction * columns[:, column_index] ** exponent
            return prediction
        if len(names) == 1:
            fit = fit_nonlinear_model(model, x, y, [1.0], uncertainty=sigma, seed=seed)
        else:
            fit = fit_nonlinear_model(model, x, y, [1.0], uncertainty=sigma, seed=seed)
        fit["equation"] = f"{dependent} = c * " + " * ".join(
            f"{name}^{exponent:g}" for name, exponent in zip(names, exponents)
        )
        fit["exponents"] = dict(zip(names, exponents))
        candidates.append(fit)
    def estimated_model(columns, coefficient, *exponents):
        prediction = np.full(columns.shape[0], float(coefficient))
        for column_index, exponent in enumerate(exponents):
            prediction = prediction * columns[:, column_index] ** exponent
        return prediction
    try:
        estimated_initial = [1.0] + [1.0] * len(names)
        estimated_bounds = [(1e-12, None)] + [(-10.0, 10.0)] * len(names)
        estimated = fit_nonlinear_model(
            estimated_model,
            x,
            y,
            estimated_initial,
            uncertainty=sigma,
            bounds=estimated_bounds,
            seed=seed,
        )
        estimated["equation"] = f"{dependent} = c * " + " * ".join(
            f"{name}^{estimated['parameter_values'][f'parameter_{index + 1}']:g}"
            for index, name in enumerate(names)
        )
        estimated["exponents"] = {
            name: estimated["parameter_values"][f"parameter_{index + 1}"]
            for index, name in enumerate(names)
        }
        estimated["coefficient"] = estimated["parameter_values"]["parameter_0"]
        candidates.append(estimated)
    except (ValueError, TypeError, OverflowError, FloatingPointError):
        pass
    candidates.sort(key=lambda item: item["information_criteria"]["AIC"])
    return {
        "status": "available",
        "dependent": dependent,
        "independent": names,
        "models": candidates,
        "best_by_AIC": candidates[0]["equation"] if candidates else None,
        "limitations": [
            "Power-law candidates are hypothesis screens, not proof of a physical mechanism.",
            "AIC/BIC rankings require comparable likelihood assumptions.",
            "Uncertainty was not used to weight fits unless aligned positive uncertainties were supplied.",
        ],
    }


def robustness_leave_one_out(model: Callable, x, y, parameters,
                             uncertainty=None, seed=42):
    """Fit repeatedly after removing one observation and classify instability."""
    x = np.asarray(x, dtype=float)
    y = _finite(y)
    uncertainty_values = None if uncertainty is None else _finite(uncertainty)
    if x.ndim == 1:
        x = x[:, None]
    if y.size < 3:
        return {"status": "not_performed", "reason": "At least three observations are required."}
    fits = []
    for omit in range(y.size):
        keep = np.arange(y.size) != omit
        try:
            fit = fit_nonlinear_model(
                model,
                x[keep],
                y[keep],
                parameters,
                uncertainty=(
                    uncertainty_values[keep] if uncertainty_values is not None else None
                ),
                bootstrap=20,
                seed=seed + omit,
            )
            fits.append({
                "omitted_index": omit,
                "parameter_values": fit["parameter_values"],
            })
        except (ValueError, RuntimeError) as exc:
            fits.append({"omitted_index": omit, "error": str(exc)})
    successful = [item for item in fits if "parameter_values" in item]
    unstable = len(successful) < y.size
    if successful:
        first = successful[0]["parameter_values"]
        names = list(first)
        relative_ranges = {}
        for name in names:
            values = [item["parameter_values"][name] for item in successful]
            scale = max(1.0, abs(float(first[name])))
            relative_ranges[name] = float((max(values) - min(values)) / scale)
        unstable = unstable or max(relative_ranges.values()) >= 0.20
        status = "unstable" if unstable else "stable"
    else:
        relative_ranges = {}
        status = "not_performed"
    return {
        "status": status,
        "omitted_observation_fits": fits,
        "relative_parameter_ranges": relative_ranges,
        "interpretation": (
            "A result that changes when one observation is removed is not robust."
        ),
    }


def rank_experiment_settings(hypothesis_predictions, measurement_uncertainties=None,
                             cost=None, feasibility=None, parameter_sensitivity=None):
    """Rank proposed settings by expected separation and feasibility."""
    ranked = []
    for setting, predictions in hypothesis_predictions.items():
        finite = [
            value for value in predictions.values()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        ]
        if len(finite) < 2:
            spread = 0.0
        else:
            scale = max(1.0, float(np.median(np.abs(finite))))
            spread = float((max(finite) - min(finite)) / scale)
        uncertainty = (
            measurement_uncertainties.get(setting)
            if isinstance(measurement_uncertainties, dict)
            else None
        )
        separation = spread
        if uncertainty is not None:
            try:
                separation = spread / (1.0 + float(uncertainty))
            except (TypeError, ValueError):
                separation = spread
        setting_cost = cost.get(setting, 1.0) if isinstance(cost, dict) else 1.0
        setting_feasible = (
            feasibility.get(setting, True) if isinstance(feasibility, dict) else True
        )
        sensitivity = (
            parameter_sensitivity.get(setting, 0.0)
            if isinstance(parameter_sensitivity, dict)
            else 0.0
        )
        if setting_feasible:
            score = separation + 0.25 * float(sensitivity)
        else:
            score = 0.0
        ranked.append({
            "setting": setting,
            "predictions": predictions,
            "relative_prediction_spread": spread,
            "expected_uncertainty": uncertainty,
            "cost": setting_cost,
            "feasible": bool(setting_feasible),
            "parameter_sensitivity": float(sensitivity),
            "expected_information_score": score,
        })
    ranked.sort(key=lambda item: (
        item["feasible"],
        item["expected_information_score"],
        item["cost"],
    ), reverse=True)
    return {
        "status": "ranked" if ranked else "not_generated",
        "recommendations": ranked,
        "limitations": [
            "Scores combine heuristic separation, uncertainty, sensitivity and cost; they are not probabilities.",
            "A high score does not guarantee a feasible or statistically significant experiment.",
        ],
    }


def scientific_conclusion(evidence_records, competing_models=None,
                          inference=None, robustness=None):
    """Classify a complete project conclusion without declaring a new physical law."""
    records = evidence_records if isinstance(evidence_records, list) else []
    independent_support = []
    independent_contradict = []
    unknown = []
    for record in records:
        assessment = record.get("independence_assessment", {})
        status = assessment.get("status", "unknown")
        outcome = record.get("outcome")
        if status == "independent" and outcome == "supporting":
            independent_support.append(record)
        elif status == "independent" and outcome == "contradicting":
            independent_contradict.append(record)
        elif status != "independent":
            unknown.append(record)
    if independent_contradict:
        classification = "contradicted" if not independent_support else "inconclusive"
    elif len(independent_support) >= 2:
        classification = "supported_within_tested_conditions"
    elif len(independent_support) == 1:
        classification = "insufficient_independent_evidence"
    elif not records:
        classification = "not_testable"
    else:
        classification = "insufficient_independent_evidence"

    if robustness and robustness.get("status") == "unstable":
        classification = "inconclusive"
    if inference and inference.get("identifiability") == "unidentifiable_or_singular":
        classification = "not_testable"

    return {
        "classification": classification,
        "supporting_evidence_ids": [
            record.get("evidence_id") for record in independent_support
        ],
        "contradicting_evidence_ids": [
            record.get("evidence_id") for record in independent_contradict
        ],
        "unknown_independence_evidence_ids": [
            record.get("evidence_id") for record in unknown
        ],
        "assumptions": (
            inference.get("limitations", []) if isinstance(inference, dict)
            else []
        ),
        "missing_information": [
            "Independent observational evidence",
            "Uncertainty covariance when correlated measurements are present",
        ],
        "reasoning": (
            "A result is supported only when independent observational evidence agrees; "
            "non-independent, computational, catalogue and simulated records do not establish independence."
        ),
        "competing_models": competing_models or [],
        "new_physics_claimed": False,
    }
