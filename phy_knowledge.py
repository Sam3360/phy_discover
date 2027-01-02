"""Physics knowledge retrieval and explicit equation constraint checks.

This module deliberately distinguishes performed checks from unavailable checks.
It does not infer a physical law or claim validity from a numerical fit.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping


BASE_DIMENSIONS = ("M", "L", "T", "I", "Theta", "N", "J")

_UNIT_DIMENSIONS = {
    "kg": (1, 0, 0, 0, 0, 0, 0),
    "g": (1, 0, 0, 0, 0, 0, 0),
    "m": (0, 1, 0, 0, 0, 0, 0),
    "cm": (0, 1, 0, 0, 0, 0, 0),
    "km": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0),
    "day": (0, 0, 1, 0, 0, 0, 0),
    "a": (0, 0, 1, 0, 0, 0, 0),
    "A": (0, 0, 0, 1, 0, 0, 0),
    "K": (0, 0, 0, 0, 1, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1, 0),
    "cd": (0, 0, 0, 0, 0, 0, 1),
    "rad": (0, 0, 0, 0, 0, 0, 0),
    "1": (0, 0, 0, 0, 0, 0, 0),
    "unknown": None,
}

_DERIVED_UNIT_DIMENSIONS = {
    "Hz": (0, 0, -1, 0, 0, 0, 0),
    "N": (1, 1, -2, 0, 0, 0, 0),
    "Pa": (1, -1, -2, 0, 0, 0, 0),
    "J": (1, 2, -2, 0, 0, 0, 0),
    "W": (1, 2, -3, 0, 0, 0, 0),
    "C": (0, 0, 1, 1, 0, 0, 0),
    "V": (1, 2, -3, -1, 0, 0, 0),
    "ohm": (1, 2, -3, -2, 0, 0, 0),
    "T": (1, 0, -2, -1, 0, 0, 0),
    "GeV": (1, 2, -2, 0, 0, 0, 0),
    "eV": (1, 2, -2, 0, 0, 0, 0),
    "ft": (0, 1, 0, 0, 0, 0, 0),
    "ft3/s": (0, 3, -1, 0, 0, 0, 0),
    "m/s^2": (0, 1, -2, 0, 0, 0, 0),
    "m^3kg^-1s^-2": (-1, 3, -2, 0, 0, 0, 0),
    "Jmol^-1K^-1": (1, 2, -2, 0, -1, -1, 0),
    "Nm^2/C^2": (1, 3, -4, -2, 0, 0, 0),
    "N/m": (1, 0, -2, 0, 0, 0, 0),
    "GeV^2": (2, 4, -4, 0, 0, 0, 0),
}


@dataclass(frozen=True)
class ConstraintCheck:
    name: str
    status: str
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def _multiply(dimensions: Iterable[tuple], powers: Iterable[float]) -> tuple:
    result = [0.0] * len(BASE_DIMENSIONS)
    for dimension, power in zip(dimensions, powers):
        if dimension is not None:
            for index, value in enumerate(dimension):
                result[index] += float(value) * float(power)
    return tuple(result)


def parse_unit(unit: str) -> tuple | None:
    """Parse a small SI-oriented unit expression into base dimensions."""
    if not isinstance(unit, str) or not unit.strip():
        return None
    expression = unit.strip().replace("·", "*").replace(" ", "")
    if expression in _UNIT_DIMENSIONS:
        return _UNIT_DIMENSIONS[expression]
    if expression in _DERIVED_UNIT_DIMENSIONS:
        return _DERIVED_UNIT_DIMENSIONS[expression]

    if "/" in expression:
        numerator, denominator = expression.split("/", 1)
        numerator_result = parse_unit(numerator)
        denominator_result = parse_unit(denominator)
        if numerator_result is None or denominator_result is None:
            return None
        return tuple(n - d for n, d in zip(numerator_result, denominator_result))

    def parse_group(group: str, sign: float) -> tuple | None:
        result = [0.0] * len(BASE_DIMENSIONS)
        for factor in re.split(r"\*", group):
            if not factor:
                continue
            exponent = 1.0
            name = factor
            exponent_match = re.match(r"^(.+?)(?:\^([+-]?\d+(?:\.\d+)?))$", factor)
            if exponent_match:
                name, exponent_text = exponent_match.groups()
                exponent = float(exponent_text)
            else:
                compact_match = re.match(r"^([A-Za-z]+)(\d+(?:\.\d+)?)$", factor)
                if compact_match:
                    name, exponent_text = compact_match.groups()
                    exponent = float(exponent_text)
            dimension = _UNIT_DIMENSIONS.get(name)
            if dimension is None:
                dimension = _DERIVED_UNIT_DIMENSIONS.get(name)
            if dimension is None:
                return None
            for index, value in enumerate(dimension):
                result[index] += sign * value * exponent
        return tuple(result)

    parsed = parse_group(expression, 1.0)
    return parsed


def dimensions_compatible(left: str, right: str) -> bool | None:
    left_dimensions = parse_unit(left)
    right_dimensions = parse_unit(right)
    if left_dimensions is None or right_dimensions is None:
        return None
    return all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
               for a, b in zip(left_dimensions, right_dimensions))


def check_equation(entry: Mapping) -> dict:
    """Check known equation structure without claiming unperformed checks passed."""
    variables = entry.get("variables") if isinstance(entry.get("variables"), dict) else {}
    relation = entry.get("relation")
    checks = []

    if not variables:
        checks.append(ConstraintCheck("variable_documentation", "failed",
                                      "No variables are documented."))
    else:
        missing_units = [
            name for name, definition in variables.items()
            if not isinstance(definition, dict) or not definition.get("unit")
        ]
        if missing_units:
            checks.append(ConstraintCheck("variable_units", "not_performed",
                                          "Units are missing for: " + ", ".join(sorted(missing_units))))
        else:
            unknown_units = [
                name for name, definition in variables.items()
                if parse_unit(definition.get("unit")) is None
            ]
            if unknown_units:
                checks.append(ConstraintCheck("variable_units", "not_performed",
                                              "Units could not be parsed for: " + ", ".join(sorted(unknown_units))))
            else:
                checks.append(ConstraintCheck("variable_units", "passed",
                                              "Every documented variable unit was parsed."))

    if isinstance(relation, dict) and isinstance(relation.get("lhs"), dict) and isinstance(relation.get("rhs"), list):
        lhs_dimensions = [0.0] * len(BASE_DIMENSIONS)
        rhs_dimensions = [0.0] * len(BASE_DIMENSIONS)
        relation_supported = True

        for name, power in relation["lhs"].items():
            definition = variables.get(name)
            unit = definition.get("unit") if isinstance(definition, dict) else None
            dimension = parse_unit(unit)
            if dimension is None:
                relation_supported = False
                break
            for index, value in enumerate(dimension):
                lhs_dimensions[index] += value * float(power)

        if relation_supported:
            for term in relation["rhs"]:
                if not isinstance(term, dict) or not isinstance(term.get("powers"), dict):
                    relation_supported = False
                    break
                coefficient = term.get("coefficient")
                if coefficient is not None and not isinstance(coefficient, (int, float)):
                    relation_supported = False
                    break
                term_dimensions = [0.0] * len(BASE_DIMENSIONS)
                for name, power in term["powers"].items():
                    definition = variables.get(name)
                    unit = definition.get("unit") if isinstance(definition, dict) else None
                    dimension = parse_unit(unit)
                    if dimension is None:
                        relation_supported = False
                        break
                    for index, value in enumerate(dimension):
                        term_dimensions[index] += value * float(power)
                if not relation_supported:
                    break
                for index, value in enumerate(term_dimensions):
                    rhs_dimensions[index] += value

        if relation_supported:
            term_dimensions_list = []
            for term in relation["rhs"]:
                term_dimensions = [0.0] * len(BASE_DIMENSIONS)
                for name, power in term["powers"].items():
                    definition = variables.get(name)
                    unit = definition.get("unit") if isinstance(definition, dict) else None
                    dimension = parse_unit(unit)
                    if dimension is not None:
                        for index, value in enumerate(dimension):
                            term_dimensions[index] += value * float(power)
                term_dimensions_list.append(term_dimensions)
            if all(
                all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                    for a, b in zip(lhs_dimensions, term_dimensions))
                for term_dimensions in term_dimensions_list
            ):
                checks.append(ConstraintCheck("dimensional_consistency", "passed",
                                              "Every documented right-hand term matches the left-hand dimensions."))
            else:
                checks.append(ConstraintCheck("dimensional_consistency", "failed",
                                              "Left- and right-hand side dimensions disagree."))
        else:
            checks.append(ConstraintCheck("dimensional_consistency", "not_performed",
                                          "Relation dimensions could not be parsed from documented units."))
    else:
        checks.append(ConstraintCheck("dimensional_consistency", "not_performed",
                                      "No machine-readable relation is available."))

    assumptions = entry.get("assumptions")
    checks.append(ConstraintCheck(
        "applicable_regime",
        "not_performed" if not entry.get("applicable_regime") else "passed",
        entry.get("applicable_regime")
        or "No structured applicability regime is documented; assumptions and conditions must be reviewed.",
    ))
    checks.append(ConstraintCheck(
        "assumptions",
        "passed" if isinstance(assumptions, list) and assumptions else "not_performed",
        "; ".join(str(item) for item in assumptions) if isinstance(assumptions, list) else
        "No assumptions were provided.",
    ))
    checks.append(ConstraintCheck(
        "boundary_conditions",
        "passed" if entry.get("boundary_conditions") else "not_performed",
        entry.get("boundary_conditions")
        or entry.get("conditions")
        or "No boundary conditions or applicability conditions were provided.",
    ))
    checks.append(ConstraintCheck(
        "limiting_cases",
        "passed" if entry.get("limiting_cases") else "not_performed",
        "; ".join(entry["limiting_cases"]) if isinstance(entry.get("limiting_cases"), list)
        else "No structured limiting cases were provided.",
    ))
    statuses = [check.status for check in checks]
    if "failed" in statuses:
        overall = "failed"
    elif "not_performed" in statuses:
        overall = "incomplete"
    else:
        overall = "passed"
    return {
        "entry_id": entry.get("id") or entry.get("claim_id"),
        "equation": entry.get("equation"),
        "overall_status": overall,
        "checks": [check.to_dict() for check in checks],
        "validation_status": entry.get("validation_status", "not_performed"),
    }


def search_knowledge_entries(repository, query="", field="all", limit=30) -> list[dict]:
    """Adapt the existing repository search into physics-constraint entries."""
    claims = repository.search(query, field, limit=limit)
    return [dict(claim) for claim in claims]


def identify_knowledge_gaps(question: str, literature: dict | None,
                           knowledge_entries: list[dict]) -> dict:
    """Classify gaps without claiming novelty from an empty search result."""
    question = str(question or "").strip()
    papers = (literature or {}).get("papers", []) if isinstance(literature, dict) else []
    established = []
    open_questions = []
    opportunities = []

    for entry in knowledge_entries:
        established.append({
            "claim_id": entry.get("claim_id") or entry.get("id"),
            "title": entry.get("title"),
            "equation": entry.get("equation"),
            "source": entry.get("source"),
            "classification": "established result",
        })

    if papers:
        opportunities.append({
            "classification": "potential research opportunity",
            "basis": "Relevant literature was retrieved, but unresolved statements and conflicts require source-level review.",
            "question": question,
        })
    else:
        opportunities.append({
            "classification": "unverified novelty claim",
            "basis": "No literature records were retrieved; absence of search results is not evidence of a gap.",
            "question": question,
        })

    return {
        "question": question,
        "established_explanations": established,
        "open_questions_in_literature": open_questions,
        "potential_research_opportunities": opportunities,
        "novelty_status": "provisional",
        "limitations": [
            "The gap classification is not a comprehensive literature review.",
            "Conflicting literature and unresolved statements must be read from traceable sources.",
        ],
    }


def build_physics_hypothesis_basis(question: str, literature: dict | None,
                                   knowledge_entries: list[dict]) -> dict:
    """Build a conservative basis; competing entries are established models, not inventions."""
    if knowledge_entries:
        hypotheses = []
        for entry in knowledge_entries[:10]:
            hypotheses.append({
                "type": "established_physics_candidate",
                "claim_id": entry.get("id") or entry.get("claim_id"),
                "title": entry.get("title"),
                "equation": entry.get("equation"),
                "assumptions": entry.get("assumptions", []),
                "applicable_conditions": entry.get("conditions"),
                "prediction": "The documented relation is a fixed prediction within its stated applicability.",
                "falsification_condition": (
                    "Measurements that reproducibly and significantly violate the relation "
                    "outside only if measurement and applicability conditions are validated."
                ),
                "new_hypothesis": False,
                "provenance": entry.get("source"),
            })
        conclusion = {
            "status": "existing_physics_may_explain",
            "detail": (
                "Existing sourced equations are available; no new hypothesis is generated "
                "unless observations show a reproducible relation outside their applicability."
            ),
        }
    else:
        hypotheses = []
        conclusion = {
            "status": "insufficient_physics_basis",
            "detail": "No relevant established equation was retrieved; new hypotheses would be unsupported.",
        }
    return {
        "question": str(question or "").strip(),
        "literature_retrieved": bool(
            isinstance(literature, dict) and literature.get("papers")
        ),
        "hypotheses": hypotheses,
        "conclusion": conclusion,
        "limitations": [
            "A known equation's existence is not proof that it explains new observations.",
            "Hypothesis predictions require suitable variables, units, uncertainty, and independent evidence.",
        ],
    }
