"""Persistent research planning, typed tasks, question analysis and reports.

SQLite is the source of truth for project and task state. The store reuses
`ResearchRepository.connect()` so planning records live in the same database as
investigations and the knowledge base. Git is for code and artifacts, not for
task state.

Task types are explicit and extensible. Each type has its own completion
criteria and evidence requirements. In particular, an ``experimental`` task
can complete only when independent experimental evidence is present; finishing
a ``computational`` or ``simulation`` task never satisfies it.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import phy_models


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


class PlanningBudgetExhausted(RuntimeError):
    """Raised when a bounded project run reaches its runtime budget."""


# ---------------------------------------------------------------------------
# Question analysis (no unsupported scientific detail is invented)
# ---------------------------------------------------------------------------

QUANTITY_LEXICON = (
    {"terms": ("mass", "inertial mass", "gravitational mass"), "symbol": "m", "unit": "kg", "meaning": "mass"},
    {"terms": ("length", "distance", "position", "displacement", "height"), "symbol": "x", "unit": "m", "meaning": "length or position"},
    {"terms": ("time", "duration"), "symbol": "t", "unit": "s", "meaning": "time"},
    {"terms": ("period", "orbital period"), "symbol": "P", "unit": "s", "meaning": "period (wave or orbital; context dependent)"},
    {"terms": ("frequency", "angular frequency"), "symbol": "f", "unit": "Hz", "meaning": "frequency"},
    {"terms": ("speed", "velocity"), "symbol": "v", "unit": "m/s", "meaning": "speed or velocity"},
    {"terms": ("acceleration", "gravitational acceleration"), "symbol": "a", "unit": "m/s^2", "meaning": "acceleration"},
    {"terms": ("force",), "symbol": "F", "unit": "N", "meaning": "force"},
    {"terms": ("energy", "rest energy"), "symbol": "E", "unit": "J", "meaning": "energy"},
    {"terms": ("temperature",), "symbol": "T", "unit": "K", "meaning": "thermodynamic temperature"},
    {"terms": ("voltage", "potential difference"), "symbol": "V", "unit": "V", "meaning": "electric potential difference"},
    {"terms": ("electric current", "current"), "symbol": "I", "unit": "A", "meaning": "electric current (ambiguous with fluid flow)"},
    {"terms": ("resistance",), "symbol": "R", "unit": "ohm", "meaning": "electrical resistance"},
    {"terms": ("capacitance",), "symbol": "C", "unit": "F", "meaning": "capacitance"},
    {"terms": ("inductance",), "symbol": "L", "unit": "H", "meaning": "inductance"},
    {"terms": ("charge",), "symbol": "q", "unit": "C", "meaning": "electric charge"},
    {"terms": ("pressure", "stress"), "symbol": "p", "unit": "Pa", "meaning": "pressure or stress"},
    {"terms": ("density",), "symbol": "rho", "unit": "kg/m^3", "meaning": "density"},
    {"terms": ("wavelength",), "symbol": "wavelength", "unit": "m", "meaning": "wavelength"},
    {"terms": ("momentum",), "symbol": "p", "unit": "kg m/s", "meaning": "momentum"},
    {"terms": ("area",), "symbol": "A", "unit": "m^2", "meaning": "area"},
    {"terms": ("volume",), "symbol": "V", "unit": "m^3", "meaning": "volume"},
    {"terms": ("power",), "symbol": "P", "unit": "W", "meaning": "power"},
    {"terms": ("angle", "angular displacement"), "symbol": "theta", "unit": "rad", "meaning": "angle"},
    {"terms": ("entropy",), "symbol": "S", "unit": "J/K", "meaning": "entropy"},
    {"terms": ("heat", "heat transfer"), "symbol": "Q", "unit": "J", "meaning": "heat"},
)

# Terms that have more than one physical meaning in common use. The analysis
# keeps the ambiguity unless the field or surrounding words resolve it.
AMBIGUOUS_TERMS = {
    "mass": "inertial mass, gravitational mass, or rest mass depending on context",
    "period": "wave period, orbital period, or oscillation period depending on context",
    "energy": "total, kinetic, potential, rest, or internal energy depending on context",
    "field": "electric, magnetic, gravitational, or continuum field depending on context",
    "charge": "electric charge, colour charge, or conserved quantity depending on context",
    "current": "electric current or fluid flow depending on context",
    "potential": "electric potential, gravitational potential, or potential energy depending on context",
    "resistance": "electrical resistance, thermal resistance, or drag depending on context",
    "temperature": "thermodynamic temperature, kinetic temperature, or effective temperature depending on context",
    "momentum": "linear, angular, or canonical momentum depending on context",
    "density": "mass density, number density, charge density, or probability density depending on context",
    "speed": "particle speed, wave speed, or relative speed depending on context",
    "stress": "mechanical stress or other generalised stress depending on context",
    "power": "mechanical power, electrical power, or statistical power depending on context",
}

DOMAIN_TERMS = {
    "classical mechanics": ("force", "mass", "acceleration", "oscillator", "pendulum", "momentum", "energy", "orbit", "gravity"),
    "electromagnetism": ("charge", "electric", "magnetic", "voltage", "current", "resistance", "circuit", "capacitor", "inductor"),
    "thermodynamics": ("heat", "temperature", "entropy", "thermal", "cooling", "gas", "conduction"),
    "waves and optics": ("wave", "wavelength", "interference", "diffraction", "resonance", "optics", "frequency"),
    "relativity": ("relativity", "lorentz", "speed of light", "time dilation", "rest energy"),
    "quantum mechanics": ("quantum", "wavefunction", "eigenvalue", "well", "harmonic oscillator", "planck"),
    "astrophysics": ("orbit", "planet", "star", "kepler", "galaxy", "stellar"),
    "fluid mechanics": ("flow", "fluid", "discharge", "pressure", "velocity", "turbulence", "river"),
    "materials and condensed matter physics": ("stress", "strain", "modulus", "crystal", "lattice", "material"),
}

ASSUMPTION_PATTERNS = (
    r"\bassum(?:e|es|ing|ption|ptions)\b[^.;]*",
    r"\bneglect(?:ing|ed|s)?\b[^.;]*",
    r"\bno\s+(?:friction|drag|damping|air resistance|gravity|dissipation|losses)\b[^.;]*",
    r"\bideal\b[^.;]*",
    r"\bconstant\s+[a-z]+\b[^.;]*",
    r"\bsmall[- ]angle\b[^.;]*",
    r"\bisolated\b[^.;]*",
    r"\bin\ vacuum\b[^.;]*",
)

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "how",
    "what", "why", "does", "do", "into", "relationship", "between", "under", "which",
    "when", "where", "can", "could", "would", "should", "about", "than", "then",
    "there", "their", "have", "has", "been", "being", "will", "use", "using", "used",
    "physics", "physical", "research", "question", "study", "investigate", "determine",
}


def _words(text):
    return re.findall(r"[A-Za-z][A-Za-z0-9'-]*", str(text or "").lower())


def _meaningful_terms(text):
    return [
        word for word in _words(text)
        if len(word) >= 3 and word not in _STOP_WORDS
    ]


def _match_phrase(text, terms):
    lower = " " + re.sub(r"\s+", " ", str(text or "").lower()) + " "
    for term in terms:
        if " " in term:
            if term in lower:
                return term
        elif re.search(r"\b" + re.escape(term) + r"\b", lower):
            return term
    return None


def analyze_question(question, field="general", repository=None, models=None):
    """Analyse a free-form physics question without inventing missing details.

    Returns concepts, measurable quantities, units (only when stated or taken
    from a matched reusable model), assumptions, ambiguities, unknowns, matched
    knowledge records, candidate models, testability and typed subquestions.
    """
    question = " ".join(str(question or "").split())
    field = str(field or "general").strip() or "general"
    text = question.lower()
    words = _meaningful_terms(question)
    word_set = set(words)

    concepts = []
    quantities = []
    seen_concepts = set()
    seen_quantities = set()

    # Catalogue/concept matches from the local repository (curated or unreviewed).
    established_records = []
    unreviewed_records = []
    if repository is not None:
        try:
            for term in words[:12]:
                for claim in repository.search(term, field=field, limit=4):
                    status = claim.get("review_status", "curated")
                    record = {
                        "id": claim["id"], "title": claim["title"], "field": claim["field"],
                        "equation": claim["equation"], "review_status": status,
                        "source": claim.get("source", {}),
                        "assumptions": claim.get("assumptions", []),
                    }
                    target = unreviewed_records if status == "unreviewed" else established_records
                    if all(item["id"] != record["id"] for item in target):
                        target.append(record)
                for concept in repository.search_concepts(term, field=field, limit=4):
                    key = concept["id"]
                    if key in seen_concepts:
                        continue
                    seen_concepts.add(key)
                    concepts.append({
                        "id": key, "title": concept["title"], "field": concept["field"],
                        "description": concept.get("description", ""),
                        "origin": "local_catalog", "verification_status": "curated_catalog_record",
                        "source": concept.get("source", {}),
                    })
        except (sqlite3.Error, AttributeError):
            pass

    # Domain vocabulary concepts (these are term detections, not verified facts).
    for domain, terms in DOMAIN_TERMS.items():
        if field != "general" and domain != field and field not in domain and domain not in field:
            continue
        hits = [term for term in terms if re.search(r"\b" + re.escape(term) + r"\b", text)]
        if hits and domain not in seen_concepts:
            seen_concepts.add(domain)
            concepts.append({
                "id": f"domain:{domain}", "title": domain, "field": domain,
                "description": "Domain vocabulary terms detected in the question: " + ", ".join(hits),
                "origin": "term_detection", "verification_status": "unverified_term_match",
                "matched_terms": hits,
            })

    # Measurable quantities
    for entry in QUANTITY_LEXICON:
        matched = _match_phrase(question, entry["terms"])
        if matched:
            key = entry["meaning"]
            if key in seen_quantities:
                continue
            seen_quantities.add(key)
            quantities.append({
                "term": matched, "symbol": entry["symbol"], "unit": entry["unit"],
                "meaning": entry["meaning"],
                "origin": "stated_in_question",
                "unit_status": "stated_vocabulary_unit" if not re.search(
                    r"\b" + re.escape(matched) + r"\s*(?:in|with)\s+[A-Za-z]", text) else "unit_mentioned",
            })
    # Numeric assignments and explicit units in the question
    assignments = phy_models.parse_parameter_assignments(question)
    numeric_mentions = re.findall(
        r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z][A-Za-z0-9/^*-]*)",
        question,
    )

    ambiguities = []
    for term, explanation in AMBIGUOUS_TERMS.items():
        if re.search(r"\b" + re.escape(term) + r"\b", text):
            resolved = False
            if field not in ("", "general"):
                domain_vocab = DOMAIN_TERMS.get(field, ())
                if term in domain_vocab:
                    resolved = True
            if not resolved:
                ambiguities.append({"term": term, "possible_meanings": explanation,
                                    "status": "unresolved"})
    if len(words) <= 2:
        ambiguities.append({
            "term": question or "(empty question)",
            "possible_meanings": "The question is too short to identify a specific physical system or condition.",
            "status": "insufficient_detail",
        })

    assumptions = []
    for pattern in ASSUMPTION_PATTERNS:
        for match in re.findall(pattern, text):
            cleaned = " ".join(match.strip(" .,;").split())
            if cleaned and cleaned not in assumptions:
                assumptions.append(cleaned)
    assumptions_explicit = bool(assumptions)

    # Candidate reusable models (do not invent parameters).
    model_matches = []
    if models is None:
        model_matches = phy_models.search_models(question, field)[:3]
    else:
        model_matches = list(models)[:3]
    candidate_models = []
    for match in model_matches:
        missing = [name for name in match.get("required_parameters", []) if name not in assignments]
        candidate_models.append({
            "model_id": match["model_id"], "domain": match["domain"],
            "analysis": match["analysis"], "required_parameters": match["required_parameters"],
            "extracted_assignments": assignments, "missing_parameters": missing,
            "completeness": "parameters_missing" if missing else "parameters_supplied",
            "note": "Model match is based on keywords and is a candidate, not a validated physical model for this question.",
        })
    if candidate_models and not any(q.get("origin") == "matched_model" for q in quantities):
        model = candidate_models[0]
        # Only add units that come from a matched reusable model, marked as such.
        model_obj = phy_models._LIBRARY.get(model["model_id"])

    # Testability and unknowns.
    unknowns = []
    if not assignments:
        unknowns.append("No numeric values for parameters or initial conditions were given in the question.")
    if not assumptions_explicit:
        unknowns.append("No assumptions were stated in the question; any added assumptions must be explicit.")
    if ambiguities:
        unknowns.append("Ambiguous terms need a stated interpretation: " + ", ".join(
            item["term"] for item in ambiguities
        ))
    if not words:
        unknowns.append("The question contains no identifiable physical concepts.")
    missing_dimensions = [
        name for name in ("regime", "conditions", "measurement")
        if not re.search(r"\b" + name, text)
    ]

    subject_phrase = ", ".join(
        item["title"] for item in concepts[:3]
    ) or (question if question else field)
    quantity_phrase = ", ".join(
        f"{item['term']} ({item['symbol']}, {item['unit']})" for item in quantities[:5]
    ) or "relevant observables"
    matched_model_note = ""
    if candidate_models:
        matched_model_note = f" The closest reusable model component is {candidate_models[0]['model_id']}."

    research_q = (
        f"What established relationships, reported measurements, applicability limits and contrary "
        f"findings address the question: \"{question}\"?"
    )
    computational_q = (
        f"Can a supported physical model of {subject_phrase} predict or constrain {quantity_phrase}?"
        f"{matched_model_note}"
    )
    simulation_q = (
        f"How do the predictions for {quantity_phrase} vary across stated parameter and "
        f"initial-condition ranges, and how sensitive are they to model assumptions?"
    )
    experimental_q = (
        f"What independent measurements of {quantity_phrase} are required to test the predictions, "
        f"and does existing observed evidence meet independence and provenance requirements?"
    )
    testable = bool(words) and not (len(words) <= 2 and not quantities)
    subquestions = [
        {"task_type": "research", "question": research_q,
         "testable": True,
         "rationale": "Retrieve sourced knowledge, literature metadata/full text where accessible, and dataset candidates with provenance."},
        {"task_type": "computational", "question": computational_q,
         "testable": testable,
         "rationale": "Build or select a mathematical model, check dimensional consistency and validation, and record numerical limitations."},
        {"task_type": "simulation", "question": simulation_q,
         "testable": testable and bool(candidate_models),
         "rationale": "Explore model behaviour with recorded solver settings, bounded parameters and labels as simulated evidence."},
        {"task_type": "experimental", "question": experimental_q,
         "testable": True,
         "rationale": "Identify required measurements and evaluate whether independent experimental evidence exists. Numerical work never closes this task."},
    ]
    coverage_limits = [
        "Question analysis uses keyword matching, a quantity lexicon and local catalogue records; it is not natural-language understanding.",
        "Units are listed from vocabulary or stated assignments; no unit conversion or measurement extraction is claimed.",
        "The absence of a matched concept or model in this system is not evidence that the concept is absent from physics.",
    ]
    if candidate_models:
        coverage_limits.append(
            f"Matched reusable model component {candidate_models[0]['model_id']} has missing parameters: "
            + (", ".join(candidate_models[0]["missing_parameters"]) or "none")
            + "."
        )
    return {
        "question": question, "field": field, "analyzed_at": _utc_now(),
        "concepts": concepts,
        "measurable_quantities": quantities,
        "numeric_assignments": assignments,
        "numeric_mentions": [
            {"value": value, "unit_text": unit} for value, unit in numeric_mentions[:20]
        ],
        "assumptions": assumptions,
        "assumptions_stated_in_question": assumptions_explicit,
        "ambiguities": ambiguities,
        "unknowns": unknowns,
        "missing_dimensions_not_specified": missing_dimensions,
        "established_knowledge_records": established_records[:10],
        "unreviewed_knowledge_records": unreviewed_records[:10],
        "candidate_models": candidate_models,
        "testable": testable,
        "subquestions": subquestions,
        "coverage_limits": coverage_limits,
        "meaningful_terms": words[:30],
        "note": (
            "Ambiguity is preserved rather than resolved by invention. Candidate concepts and "
            "quantities are extracted terms, not verified scientific facts."
        ),
    }


# ---------------------------------------------------------------------------
# Typed task definitions and completion criteria
# ---------------------------------------------------------------------------


def _evidence_items(outcome):
    items = []
    if not isinstance(outcome, dict):
        return items
    if isinstance(outcome.get("evidence"), list):
        items.extend(item for item in outcome["evidence"] if isinstance(item, dict))
    for key in ("research", "computational", "simulation", "experimental", "model", "investigation"):
        block = outcome.get(key)
        if isinstance(block, dict) and isinstance(block.get("evidence"), list):
            items.extend(item for item in block["evidence"] if isinstance(item, dict))
    research = outcome.get("research") if isinstance(outcome.get("research"), dict) else {}
    for item in research.get("datasets", []) or []:
        if isinstance(item, dict):
            candidate = dict(item)
            candidate.setdefault("evidence_kind", "dataset_candidate")
            items.append(candidate)
    for item in research.get("literature", []) or []:
        if isinstance(item, dict):
            candidate = dict(item)
            candidate.setdefault("data_kind", "literature_metadata")
            candidate.setdefault("independent_validation", False)
            items.append(candidate)
    return items


def is_independent_experimental_evidence(item):
    """Return True only for observed/published evidence stated as independent.

    Downloaded data, catalogues, literature metadata, simulations and repeated
    analysis of the same source never satisfy this test by themselves.
    """
    if not isinstance(item, dict):
        return False
    kind = item.get("data_kind") or item.get("evidence_class")
    if kind not in ("observed", "published"):
        return False
    if item.get("independent_validation") is not True:
        return False
    if item.get("derived_from_model") is True:
        return False
    if item.get("simulation") or item.get("computational_evidence"):
        return False
    provenance = item.get("provenance") if isinstance(item.get("provenance"), dict) else {}
    source = item.get("source_url") or item.get("url") or provenance.get("url")
    if not source:
        return False
    if not (item.get("retrieved_at") or item.get("publication") or provenance.get("retrieved_at")):
        return False
    return True


def _criterion(name, description, passed, detail="", evidence_required=None, mandatory=True):
    return {
        "id": name, "description": description, "mandatory": bool(mandatory),
        "passed": bool(passed), "detail": detail,
        "evidence_required": evidence_required,
    }


def _research_criteria(outcome):
    research = outcome.get("research") if isinstance(outcome.get("research"), dict) else {}
    searches = research.get("searches") or []
    valid_searches = [
        item for item in searches if isinstance(item, dict)
        and (item.get("method") or item.get("provider") or item.get("source"))
        and item.get("retrieved_at")
    ]
    retrieved = []
    retrieved.extend(research.get("knowledge", []) or [])
    retrieved.extend(research.get("literature", []) or [])
    retrieved.extend(research.get("datasets", []) or [])
    provenance_ok = all(
        isinstance(item, dict) and (item.get("provenance") or item.get("source") or item.get("url"))
        for item in retrieved
    ) if retrieved else True
    coverage = research.get("coverage_notes") or research.get("limitations") or []
    criteria = [
        _criterion("search_performed",
                   "At least one knowledge, literature or dataset search was recorded with time and method.",
                   bool(valid_searches),
                   f"{len(valid_searches)} recorded search(es).",
                   "search records with method and retrieved_at"),
        _criterion("provenance_present",
                   "Every retrieved record records a source or provenance reference.",
                   provenance_ok,
                   f"{len(retrieved)} retrieved record(s) checked.",
                   "source URL or provenance per record"),
        _criterion("coverage_limits_stated",
                   "Retrieval coverage and its limits are stated.",
                   bool(coverage),
                   "Coverage limits are recorded in the research outcome.",
                   "coverage notes or limitations"),
    ]
    return criteria


def _computational_criteria(outcome):
    comp = outcome.get("computational") if isinstance(outcome.get("computational"), dict) else {}
    kind = comp.get("kind")
    criteria = []
    if kind == "data_investigation":
        report = comp.get("investigation") if isinstance(comp.get("investigation"), dict) else {}
        validation = report.get("validation") if isinstance(report.get("validation"), dict) else {}
        criteria.append(_criterion(
            "analysis_completed", "The investigation pipeline produced a saved report.",
            bool(report.get("id")) and report.get("status") in ("analysis_complete", "inconclusive"),
            f"report id: {report.get('id')}; status: {report.get('status')}",
            "investigation report"))
        criteria.append(_criterion(
            "validation_recorded", "Validation strategy and outcomes are recorded.",
            bool(validation.get("strategy")) and validation.get("status") in ("completed", "no_candidates"),
            f"strategy: {validation.get('strategy')}; status: {validation.get('status')}",
            "validation section"))
        criteria.append(_criterion(
            "evidence_classified", "Evidence is classified and not overstated as independent validation.",
            bool(report.get("dataset", {}).get("data_kind")),
            f"data_kind: {report.get('dataset', {}).get('data_kind')}",
            "dataset evidence class"))
        return criteria
    model = comp.get("model") if isinstance(comp.get("model"), dict) else {}
    solver = comp.get("solver") if isinstance(comp.get("solver"), dict) else {}
    validation = comp.get("validation") if isinstance(comp.get("validation"), dict) else {}
    checks = validation.get("checks") or []
    failed = [check for check in checks if isinstance(check, dict) and check.get("status") == "failed"]
    passed = [check for check in checks if isinstance(check, dict) and check.get("status") == "passed"]
    evidence = comp.get("evidence") if isinstance(comp.get("evidence"), dict) else {}
    criteria.extend([
        _criterion("model_constructed", "A declared physical model with equations was compiled.",
                   bool(comp.get("model_id")) and bool(model.get("equations")),
                   f"model_id: {comp.get('model_id')}", "compiled model"),
        _criterion("numerical_method_recorded",
                   "Solver choice, tolerances or resolution are recorded.",
                   bool(solver.get("method")) and ("tolerances" in solver or "resolution" in solver),
                   f"method: {solver.get('method')}", "solver metadata"),
        _criterion("validation_recorded",
                   "Validation checks are recorded, at least one passed and none failed.",
                   bool(checks) and bool(passed) and not failed,
                   f"{len(passed)} passed, {len(failed)} failed, {len(checks)} total",
                   "validation checks"),
        _criterion("evidence_classified",
                   "Output is labelled computational/simulated and not independent experimental validation.",
                   evidence.get("computational_evidence") is True
                   and evidence.get("independent_validation") is False,
                   f"data_kind: {evidence.get('data_kind')}", "evidence classification"),
    ])
    return criteria


def _simulation_criteria(outcome):
    sim = outcome.get("simulation") if isinstance(outcome.get("simulation"), dict) else {}
    solver = sim.get("solver") if isinstance(sim.get("solver"), dict) else {}
    checks = []
    validation = sim.get("validation") if isinstance(sim.get("validation"), dict) else {}
    checks.extend(validation.get("checks") or [])
    for key in ("checks",):
        if isinstance(sim.get(key), list):
            checks.extend(sim[key])
    failed = [c for c in checks if isinstance(c, dict) and c.get("status") == "failed"]
    has_check = bool(checks)
    evidence = sim.get("evidence") if isinstance(sim.get("evidence"), dict) else {}
    criteria = [
        _criterion("scenario_executed",
                   "A simulation scenario ran and produced a finite result.",
                   sim.get("status") in ("analysis_complete", "sweep_complete"),
                   f"status: {sim.get('status')}", "simulation result"),
        _criterion("solver_settings_recorded",
                   "Solver method, resolution/tolerances and seed/bounds (where relevant) are recorded.",
                   bool(solver.get("method")) and (
                       "tolerances" in solver or "resolution" in solver or "bounds" in sim
                       or "seed" in sim
                   ),
                   f"method: {solver.get('method')}", "solver settings and bounds"),
        _criterion("stability_or_convergence_checked",
                   "A stability, convergence, or independent-scheme check is recorded and none failed.",
                   has_check and not failed,
                   f"{len(checks)} check(s), {len(failed)} failed", "stability/convergence checks"),
        _criterion("evidence_labeled_simulated",
                   "Simulation output is labelled simulated/computational and not independent experimental evidence.",
                   evidence.get("data_kind") == "simulated"
                   and evidence.get("computational_evidence") is True
                   and evidence.get("independent_validation") is False,
                   f"data_kind: {evidence.get('data_kind')}", "evidence classification"),
    ]
    return criteria


def _experimental_criteria(outcome):
    exp = outcome.get("experimental") if isinstance(outcome.get("experimental"), dict) else {}
    evidence = _evidence_items(outcome)
    qualifying = [item for item in evidence if is_independent_experimental_evidence(item)]
    recorded_evaluation = bool(exp.get("evaluated"))
    design = exp.get("required_measurements") or exp.get("experiment_design")
    provenance_ok = all(
        (item.get("source_url") or item.get("url")
         or (isinstance(item.get("provenance"), dict) and item["provenance"].get("url")))
        and (item.get("retrieved_at")
             or (isinstance(item.get("provenance"), dict) and item["provenance"].get("retrieved_at")))
        for item in qualifying
    ) if qualifying else False
    not_derived = all(
        item.get("data_kind") in ("observed", "published")
        and item.get("derived_from_model") is not True
        and not item.get("simulation")
        for item in qualifying
    ) if qualifying else False
    return [
        _criterion("evidence_identified",
                   "Required measurements or the absence of experimental evidence are explicitly evaluated.",
                   recorded_evaluation and bool(design),
                   f"evaluated: {recorded_evaluation}; design/measurement plan present: {bool(design)}",
                   "experimental evidence assessment and measurement plan"),
        _criterion("independent_experimental_evidence",
                   "At least one observed or published source is explicitly stated to be independent experimental evidence.",
                   bool(qualifying),
                   f"{len(qualifying)} qualifying evidence item(s) of {len(evidence)}.",
                   "observed/published evidence with independent_validation=true and provenance"),
        _criterion("provenance_verified",
                   "Qualifying experimental evidence records its source URL and retrieval/publication time.",
                   provenance_ok,
                   f"{len(qualifying)} qualifying item(s) checked.", "source URL and time"),
        _criterion("not_derived_from_model",
                   "Qualifying evidence is not simulated, catalogue, or derived from the tested model.",
                   not_derived,
                   "No simulated, catalogue or model-derived item was accepted as experimental confirmation.",
                   "non-derived experimental origin"),
    ]


def _generic_criteria(outcome):
    return [
        _criterion("outcome_recorded", "A non-empty outcome was recorded for this custom task type.",
                   bool(outcome), "Custom task type has no specialised criteria."),
    ]


TASK_TYPE_REGISTRY: dict[str, dict[str, Any]] = {}


def register_task_type(name, description, criteria_evaluator, default_priority=0.5,
                       required_evidence=()):
    """Register an extensible task type with its own completion criteria."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", str(name)):
        raise ValueError("task type names must be lowercase letters, digits and underscores")
    TASK_TYPE_REGISTRY[name] = {
        "name": name, "description": description,
        "criteria_evaluator": criteria_evaluator,
        "default_priority": float(default_priority),
        "required_evidence": list(required_evidence),
    }


register_task_type(
    "research",
    "Literature, existing knowledge and evidence retrieval with provenance.",
    _research_criteria, default_priority=0.9,
    required_evidence=("search records", "source provenance", "coverage limits"),
)
register_task_type(
    "computational",
    "Mathematical analysis, model fitting, simulations and hypothesis testing.",
    _computational_criteria, default_priority=0.8,
    required_evidence=("compiled model or investigation report", "solver metadata",
                       "validation checks", "computational evidence label"),
)
register_task_type(
    "simulation",
    "Bounded scenario or parameter exploration; output is simulated evidence only.",
    _simulation_criteria, default_priority=0.6,
    required_evidence=("solver settings", "stability/convergence check",
                       "simulated evidence label"),
)
register_task_type(
    "experimental",
    "Identify required measurements, design experiments, and evaluate independent experimental evidence.",
    _experimental_criteria, default_priority=0.7,
    required_evidence=("observed or published evidence", "stated independence",
                       "source provenance", "measurement plan"),
)


def evaluate_completion(task_type, outcome):
    """Evaluate a task's assertion set. Returns criteria details and overall result."""
    entry = TASK_TYPE_REGISTRY.get(task_type)
    criteria = entry["criteria_evaluator"](outcome if isinstance(outcome, dict) else {})
    met = all(item["passed"] for item in criteria if item.get("mandatory", True))
    failed = [item for item in criteria if not item["passed"] and item.get("mandatory", True)]
    return {
        "task_type": task_type,
        "criteria": criteria,
        "met": met,
        "failed_criteria": [item["id"] for item in failed],
        "evaluated_at": _utc_now(),
        "note": (
            "Completion criteria are evaluated per task type. A completed computational or "
            "simulation task does not satisfy experimental evidence requirements."
        ),
    }


def task_type_catalogue():
    return [
        {
            "name": entry["name"], "description": entry["description"],
            "default_priority": entry["default_priority"],
            "required_evidence": list(entry["required_evidence"]),
            "criteria_ids": [item["id"] for item in entry["criteria_evaluator"]({})],
        }
        for entry in TASK_TYPE_REGISTRY.values()
    ]


# ---------------------------------------------------------------------------
# Persistent project/task store
# ---------------------------------------------------------------------------


class ProjectStore:
    """SQLite-backed research project and typed-task store."""

    def __init__(self, repository):
        self.repository = repository
        self._ensure_schema()

    @classmethod
    def from_path(cls, path="phy_research.sqlite3"):
        from phy_research import ResearchRepository  # lazy to avoid a circular import
        return cls(ResearchRepository(path))

    @property
    def _memory_uri(self):
        return getattr(self.repository, "_uri", False)

    def _ensure_schema(self):
        with self.repository.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workflow_projects (
                    project_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    field TEXT NOT NULL,
                    status TEXT NOT NULL,
                    analysis_json TEXT NOT NULL DEFAULT '{}',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    report_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS workflow_tasks (
                    task_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES workflow_projects(project_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    task_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    question TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    priority REAL NOT NULL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'queued',
                    dedupe_key TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    parameters_json TEXT NOT NULL DEFAULT '{}',
                    outcome_json TEXT NOT NULL DEFAULT '{}',
                    completion_json TEXT NOT NULL DEFAULT '{}',
                    missing_evidence_json TEXT NOT NULL DEFAULT '[]',
                    investigation_id TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    UNIQUE (project_id, dedupe_key)
                );
                CREATE TABLE IF NOT EXISTS workflow_task_dependencies (
                    task_id TEXT NOT NULL REFERENCES workflow_tasks(task_id) ON DELETE CASCADE,
                    depends_on_task_id TEXT NOT NULL REFERENCES workflow_tasks(task_id) ON DELETE CASCADE,
                    PRIMARY KEY (task_id, depends_on_task_id)
                );
                CREATE TABLE IF NOT EXISTS workflow_project_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES workflow_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_workflow_tasks_project ON workflow_tasks(project_id, status);
            """)

    # -- projects ---------------------------------------------------------

    def create_project(self, question, field="general", analysis=None, metadata=None):
        project_id = "proj_" + uuid.uuid4().hex[:12]
        now = _utc_now()
        with self.repository.connect() as db:
            db.execute(
                "INSERT INTO workflow_projects(project_id,created_at,updated_at,question,field,status,"
                "analysis_json,metadata_json,report_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (project_id, now, now, question, field, "active",
                 _raw(analysis or {}), _raw(metadata or {}), _raw({})),
            )
        self._event(project_id, None, "project_created", {"question": question, "field": field})
        return project_id

    def save_analysis(self, project_id, analysis):
        with self.repository.connect() as db:
            cursor = db.execute(
                "UPDATE workflow_projects SET analysis_json=?, updated_at=? WHERE project_id=?",
                (_raw(analysis), _utc_now(), project_id),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Research project not found: {project_id}")
        self._event(project_id, None, "question_analyzed", {"testable": analysis.get("testable"),
                                                             "subquestions": len(analysis.get("subquestions", []))})

    def get_project(self, project_id):
        with self.repository.connect() as db:
            row = db.execute("SELECT * FROM workflow_projects WHERE project_id=?",
                             (project_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["analysis"] = json.loads(data.pop("analysis_json") or "{}")
        data["metadata"] = json.loads(data.pop("metadata_json") or "{}")
        data["report"] = json.loads(data.pop("report_json") or "{}")
        return data

    def list_projects(self, limit=20):
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT project_id,created_at,updated_at,question,field,status "
                "FROM workflow_projects ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def _update_project_status(self, project_id, report=None):
        tasks = self.list_tasks(project_id)
        statuses = [task["status"] for task in tasks]
        if any(status in ("queued", "running") for status in statuses):
            status = "active"
        elif tasks and all(status in ("completed", "skipped") for status in statuses):
            status = "completed"
        elif any(status == "blocked" for status in statuses):
            status = "blocked"
        elif any(status == "failed" for status in statuses):
            status = "failed"
        else:
            status = "inconclusive"
        now = _utc_now()
        with self.repository.connect() as db:
            if report is None:
                db.execute("UPDATE workflow_projects SET status=?, updated_at=? WHERE project_id=?",
                           (status, now, project_id))
            else:
                db.execute(
                    "UPDATE workflow_projects SET status=?, updated_at=?, report_json=? WHERE project_id=?",
                    (status, now, _raw(report), project_id),
                )
        return status

    # -- tasks ------------------------------------------------------------

    def add_task(self, project_id, task_type, title, question, description="",
                 priority=None, depends_on=None, dedupe_key=None, parameters=None,
                 max_attempts=3):
        if task_type not in TASK_TYPE_REGISTRY:
            raise ValueError(f"Unknown task type: {task_type}. Register it with register_task_type.")
        project = self.get_project(project_id)
        if project is None:
            raise ValueError(f"Research project not found: {project_id}")
        depends_on = [str(item) for item in dict.fromkeys(depends_on or []) if item]
        with self.repository.connect() as db:
            existing = db.execute(
                "SELECT task_id FROM workflow_tasks WHERE project_id=? AND dedupe_key=?",
                (project_id, dedupe_key),
            ).fetchone()
            if existing:
                return existing["task_id"]
            ordinal_row = db.execute(
                "SELECT COALESCE(MAX(ordinal), 0) + 1 AS next FROM workflow_tasks WHERE project_id=?",
                (project_id,),
            ).fetchone()
            ordinal = int(ordinal_row["next"])
            task_id = "task_" + uuid.uuid4().hex[:12]
            if priority is None:
                priority = TASK_TYPE_REGISTRY[task_type]["default_priority"]
            now = _utc_now()
            db.execute(
                "INSERT INTO workflow_tasks(task_id,project_id,ordinal,task_type,title,question,"
                "description,priority,status,dedupe_key,attempts,max_attempts,parameters_json,"
                "created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, project_id, ordinal, task_type, title, question, description,
                 float(priority), "queued", dedupe_key, 0, int(max_attempts),
                 _raw(parameters or {}), now, now),
            )
            for dependency in depends_on:
                dependency_row = db.execute(
                    "SELECT project_id FROM workflow_tasks WHERE task_id=?", (dependency,)
                ).fetchone()
                if dependency_row is None or dependency_row["project_id"] != project_id:
                    raise ValueError(f"Dependency task not found in this project: {dependency}")
                db.execute(
                    "INSERT OR IGNORE INTO workflow_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                    (task_id, dependency),
                )
        self._event(project_id, task_id, "task_added", {
            "task_type": task_type, "title": title, "depends_on": depends_on,
            "priority": float(priority),
        })
        self._update_project_status(project_id)
        return task_id

    def add_dependency(self, task_id, depends_on_task_id):
        with self.repository.connect() as db:
            task = db.execute("SELECT project_id FROM workflow_tasks WHERE task_id=?",
                              (task_id,)).fetchone()
            dep = db.execute("SELECT project_id FROM workflow_tasks WHERE task_id=?",
                             (depends_on_task_id,)).fetchone()
            if task is None or dep is None:
                raise ValueError("Task not found")
            if task["project_id"] != dep["project_id"]:
                raise ValueError("Tasks must belong to the same project")
            if task_id == depends_on_task_id:
                raise ValueError("A task cannot depend on itself")
            # Reject cycles.
            def reaches(start, target):
                seen, stack = set(), [start]
                while stack:
                    current = stack.pop()
                    if current == target:
                        return True
                    if current in seen:
                        continue
                    seen.add(current)
                    rows = db.execute(
                        "SELECT depends_on_task_id FROM workflow_task_dependencies WHERE task_id=?",
                        (current,),
                    ).fetchall()
                    stack.extend(row["depends_on_task_id"] for row in rows)
                return False
            if reaches(depends_on_task_id, task_id):
                raise ValueError("Dependency would create a cycle")
            db.execute(
                "INSERT OR IGNORE INTO workflow_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                (task_id, depends_on_task_id),
            )

    def _task_dict(self, row, db):
        data = dict(row)
        data["parameters"] = json.loads(data.pop("parameters_json") or "{}")
        data["outcome"] = json.loads(data.pop("outcome_json") or "{}")
        data["completion"] = json.loads(data.pop("completion_json") or "{}")
        data["missing_evidence"] = json.loads(data.pop("missing_evidence_json") or "[]")
        deps = db.execute(
            "SELECT depends_on_task_id FROM workflow_task_dependencies WHERE task_id=? ORDER BY depends_on_task_id",
            (data["task_id"],),
        ).fetchall()
        data["depends_on"] = [row["depends_on_task_id"] for row in deps]
        return data

    def get_task(self, task_id):
        with self.repository.connect() as db:
            row = db.execute("SELECT * FROM workflow_tasks WHERE task_id=?", (task_id,)).fetchone()
            return self._task_dict(row, db) if row else None

    def list_tasks(self, project_id):
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT * FROM workflow_tasks WHERE project_id=? ORDER BY ordinal",
                (project_id,),
            ).fetchall()
            return [self._task_dict(row, db) for row in rows]

    def ready_tasks(self, project_id):
        """Return queued tasks whose dependencies are all completed."""
        tasks = {task["task_id"]: task for task in self.list_tasks(project_id)}
        ready, waiting = [], []
        for task in tasks.values():
            if task["status"] != "queued":
                continue
            unmet = [dep for dep in task["depends_on"]
                     if tasks.get(dep, {}).get("status") != "completed"]
            if unmet:
                waiting.append({"task_id": task["task_id"], "unmet_dependencies": unmet})
            else:
                ready.append(task)
        ready.sort(key=lambda item: (-item["priority"], item["ordinal"]))
        return ready, waiting

    def recover_interrupted(self, project_id):
        """Return interrupted running tasks to the queue without duplicating completed work."""
        now = _utc_now()
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT task_id, attempts, max_attempts FROM workflow_tasks "
                "WHERE project_id=? AND status='running'", (project_id,),
            ).fetchall()
            recovered = []
            for row in rows:
                attempts = max(0, int(row["attempts"]) - 1)
                db.execute(
                    "UPDATE workflow_tasks SET status='queued', attempts=?, error=?, updated_at=? "
                    "WHERE task_id=? AND status='running'",
                    (attempts, "Recovered after interrupted execution", now, row["task_id"]),
                )
                recovered.append(row["task_id"])
        if recovered:
            self._event(project_id, None, "interrupted_tasks_recovered", {"task_ids": recovered})
            self._update_project_status(project_id)
        return recovered

    def claim_task(self, task_id):
        """Atomically move a ready queued task to running and increment attempts."""
        now = _utc_now()
        with self.repository.connect() as db:
            cursor = db.execute(
                "UPDATE workflow_tasks SET status='running', attempts=attempts+1, "
                "started_at=?, updated_at=? WHERE task_id=? AND status='queued'",
                (now, now, task_id),
            )
            if cursor.rowcount == 0:
                return None
            row = db.execute("SELECT * FROM workflow_tasks WHERE task_id=?", (task_id,)).fetchone()
            return self._task_dict(row, db)

    def _store_task_result(self, task_id, status, outcome, completion, missing_evidence, error=None):
        now = _utc_now()
        with self.repository.connect() as db:
            row = db.execute("SELECT project_id FROM workflow_tasks WHERE task_id=?",
                             (task_id,)).fetchone()
            if row is None:
                raise ValueError(f"Task not found: {task_id}")
            db.execute(
                "UPDATE workflow_tasks SET status=?, outcome_json=?, completion_json=?, "
                "missing_evidence_json=?, investigation_id=?, error=?, updated_at=?, finished_at=? "
                "WHERE task_id=?",
                (status, _raw(outcome or {}), _raw(completion or {}),
                 _raw(list(dict.fromkeys(missing_evidence or []))),
                 (outcome or {}).get("investigation_id") if isinstance(outcome, dict) else None,
                 error, now, now if status in ("completed", "inconclusive", "blocked", "failed", "skipped") else None,
                 task_id),
            )
            project_id = row["project_id"]
        self._event(project_id, task_id, "task_" + status, {
            "outcome_status": (outcome or {}).get("status") if isinstance(outcome, dict) else None,
            "failed_criteria": (completion or {}).get("failed_criteria", []),
        })
        self._update_project_status(project_id)

    def requeue_task(self, task_id, reason, refund_attempt=True):
        now = _utc_now()
        with self.repository.connect() as db:
            row = db.execute("SELECT project_id, attempts FROM workflow_tasks WHERE task_id=?",
                             (task_id,)).fetchone()
            if row is None:
                raise ValueError(f"Task not found: {task_id}")
            attempts = int(row["attempts"]) - (1 if refund_attempt else 0)
            db.execute(
                "UPDATE workflow_tasks SET status='queued', attempts=?, error=?, updated_at=? "
                "WHERE task_id=?",
                (max(0, attempts), reason, now, task_id),
            )
            project_id = row["project_id"]
        self._event(project_id, task_id, "task_requeued", {"reason": reason})
        self._update_project_status(project_id)

    def mark_task_failed(self, task_id, error, outcome=None):
        completion = evaluate_completion(self.get_task(task_id)["task_type"], outcome or {})
        self._store_task_result(task_id, "failed", outcome or {}, completion, [str(error)], str(error))

    def update_task_parameters(self, task_id, parameters):
        with self.repository.connect() as db:
            db.execute("UPDATE workflow_tasks SET parameters_json=?, updated_at=? WHERE task_id=?",
                       (_raw(parameters or {}), _utc_now(), task_id))

    def add_event(self, project_id, task_id, kind, detail=None):
        self._event(project_id, task_id, kind, detail or {})

    def _event(self, project_id, task_id, kind, detail=None):
        with self.repository.connect() as db:
            db.execute(
                "INSERT INTO workflow_project_events(project_id,task_id,at,kind,detail_json) VALUES (?,?,?,?,?)",
                (project_id, task_id, _utc_now(), kind, _raw(detail or {})),
            )

    def events(self, project_id, limit=200):
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT * FROM workflow_project_events WHERE project_id=? ORDER BY event_id DESC LIMIT ?",
                (project_id, int(limit)),
            ).fetchall()
        events = []
        for row in rows:
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json") or "{}")
            events.append(item)
        return list(reversed(events))

    # -- planning ---------------------------------------------------------

    def plan_project(self, question, field="general", analysis=None, metadata=None,
                     tasks=None, repository_for_analysis=None):
        """Create a project, analyse the question and add typed/independent tasks."""
        analysis = analysis or analyze_question(
            question, field, repository=repository_for_analysis or self.repository
        )
        project_id = self.create_project(question, field, analysis=analysis, metadata=metadata)
        tasks = tasks or self.default_task_specs(analysis)
        created = {}
        task_ids = {"research": [], "computational": [], "simulation": [], "experimental": []}
        for index, spec in enumerate(tasks):
            task_type = spec.get("task_type", "research")
            if task_type not in TASK_TYPE_REGISTRY:
                continue
            title = spec.get("title") or _task_title(task_type, question)
            dedupe_key = spec.get("dedupe_key") or f"{task_type}:{index}:{_normalise(question)}"
            depends_on = []
            if spec.get("depends_on_types"):
                for dep_type in spec["depends_on_types"]:
                    depends_on.extend(task_ids.get(dep_type, []))
            if "depends_on" in spec and spec["depends_on"]:
                depends_on.extend(spec["depends_on"])
            task_priority = spec.get("priority")
            task_id = self.add_task(
                project_id, task_type, title,
                spec.get("question", question), spec.get("description", ""),
                priority=task_priority, depends_on=depends_on, dedupe_key=dedupe_key,
                parameters=spec.get("parameters"),
            )
            created[task_id] = task_type
            task_ids.setdefault(task_type, []).append(task_id)
        return project_id, analysis, task_ids

    @staticmethod
    def default_task_specs(analysis):
        """Typed task plan: research -> computational -> simulation; experimental independent."""
        specs = []
        for sub in analysis.get("subquestions", []):
            task_type = sub["task_type"]
            if task_type == "research":
                deps = []
                priority = 0.95
            elif task_type == "computational":
                deps = ["research"]
                priority = 0.85
            elif task_type == "simulation":
                deps = ["research", "computational"]
                priority = 0.60
            elif task_type == "experimental":
                # Experimental evaluation depends on retrieval and integration only.
                # It does not depend on computation and cannot be closed by it.
                deps = ["research"]
                priority = 0.70
            else:
                deps = []
                priority = TASK_TYPE_REGISTRY[task_type]["default_priority"]
            specs.append({
                "task_type": task_type,
                "title": _task_title(task_type, analysis.get("question", "")),
                "question": sub["question"],
                "description": sub.get("rationale", ""),
                "priority": priority,
                "depends_on_types": deps,
                "testable": sub.get("testable", True),
            })
        return specs

    def plan_from_question(self, question, field="general", analysis=None, metadata=None):
        analysis = analysis or analyze_question(question, field, repository=self.repository)
        return self.plan_project(
            question, field, analysis=analysis, metadata=metadata,
            tasks=self.default_task_specs(analysis),
        )

    # -- execution --------------------------------------------------------

    def _process_outcome(self, task, outcome):
        task_type = task["task_type"]
        outcome = outcome if isinstance(outcome, dict) else {}
        completion = evaluate_completion(task_type, outcome)
        requested = outcome.get("requested_status")
        missing = list(outcome.get("missing_evidence") or [])
        if completion["met"] and requested not in ("failed", "blocked", "inconclusive"):
            status = "completed"
        elif requested in ("failed", "blocked", "inconclusive", "skipped"):
            status = requested
        elif task_type == "experimental":
            status = "blocked"
            missing.extend([
                "Independent observed or published measurements with stated independence and provable provenance.",
            ])
        elif task_type in ("computational", "simulation"):
            status = "blocked"
            if not missing:
                missing.append("Missing model, parameters, numerical execution, or validation required by completion criteria.")
        else:
            status = "inconclusive"
        error = outcome.get("error")
        return status, outcome, completion, missing, error

    def execute_task(self, task_id, executor, deadline=None, context=None):
        """Claim and execute one task with an executor callback.

        The executor receives ``(task, context)`` and returns an outcome dict.
        Budget exhaustion returns the task to the queue.
        """
        task = self.claim_task(task_id)
        if task is None:
            return None
        project_id = task["project_id"]
        self._event(project_id, task_id, "task_started", {
            "task_type": task["task_type"], "attempt": task["attempts"],
        })
        call_context = dict(context or {})
        call_context.setdefault("store", self)
        call_context.setdefault("project_id", project_id)
        call_context["deadline"] = deadline
        try:
            outcome = executor(task, call_context)
        except (PlanningBudgetExhausted, TimeoutError) as exc:
            self.requeue_task(task_id, f"Runtime budget exhausted during task: {exc}")
            return {"task_id": task_id, "status": "queued",
                    "budget_exhausted": True, "reason": str(exc)}
        except Exception as exc:  # executor failure is recorded, not hidden
            attempts = int(task.get("attempts", 0))
            if attempts < int(task.get("max_attempts", 3)):
                self.requeue_task(task_id, f"Transient executor error: {exc}", refund_attempt=False)
                return {"task_id": task_id, "status": "queued", "error": str(exc)}
            self.mark_task_failed(task_id, f"{type(exc).__name__}: {exc}",
                                  outcome={"status": "failed", "error": str(exc),
                                           "error_type": type(exc).__name__})
            return {"task_id": task_id, "status": "failed", "error": str(exc)}
        status, outcome, completion, missing, error = self._process_outcome(task, outcome)
        self._store_task_result(task_id, status, outcome, completion, missing, error)
        return {
            "task_id": task_id, "status": status, "outcome_status": outcome.get("status"),
            "completion": completion, "missing_evidence": missing,
            "outcome": outcome,
        }

    def run_bounded(self, project_id, executors, max_tasks=10, runtime_seconds=120,
                    context=None, progress=None):
        """Run dependency-ordered tasks within strict task/time bounds.

        Resumes queued work, recovers interrupted running tasks, skips completed
        tasks, and never executes a task twice for the same dedupe key.
        """
        if not 1 <= int(max_tasks) <= 100:
            raise ValueError("max_tasks must be between 1 and 100")
        if not 1 <= float(runtime_seconds) <= 3600:
            raise ValueError("runtime_seconds must be between 1 and 3600")
        project = self.get_project(project_id)
        if project is None:
            raise ValueError(f"Research project not found: {project_id}")
        recovered = self.recover_interrupted(project_id)
        deadline = time.monotonic() + float(runtime_seconds)
        executed = []
        stopped_reason = "no_ready_tasks"
        context = dict(context or {})
        context.setdefault("store", self)
        context.setdefault("project_id", project_id)
        for _ in range(int(max_tasks)):
            if time.monotonic() >= deadline:
                stopped_reason = "runtime_budget"
                break
            ready, waiting = self.ready_tasks(project_id)
            if not ready:
                stopped_reason = "no_ready_tasks"
                break
            task = None
            executor = None
            for candidate in ready:
                handler = executors.get(candidate["task_type"])
                if handler is not None:
                    task, executor = candidate, handler
                    break
            if task is None:
                stopped_reason = "no_executor_for_ready_tasks"
                break
            if progress:
                progress("task_start", f"{task['task_type']}: {task['title']} (priority {task['priority']})")
            result = self.execute_task(task["task_id"], executor, deadline=deadline, context=context)
            if result is None:
                continue
            executed.append(result)
            if progress:
                progress("task_end", f"{task['task_type']}: status {result['status']}")
            if result.get("budget_exhausted"):
                stopped_reason = "runtime_budget"
                break
        else:
            # The loop used all max_tasks iterations; report that bound rather
            # than leaving the default "no_ready_tasks" reason.
            ready_check, _ = self.ready_tasks(project_id)
            if ready_check:
                stopped_reason = "max_tasks"
        remaining_ready, waiting = self.ready_tasks(project_id)
        project = self.get_project(project_id)
        if project and project["status"] not in ("completed", "blocked", "failed", "inconclusive"):
            self._update_project_status(project_id)
            project = self.get_project(project_id)
        return {
            "project_id": project_id,
            "executed": executed,
            "recovered_task_ids": recovered,
            "stopped_reason": stopped_reason,
            "remaining_queued": len([t for t in self.list_tasks(project_id) if t["status"] == "queued"]),
            "remaining_ready": len(remaining_ready),
            "project_status": self.get_project(project_id)["status"],
        }

    # -- reporting --------------------------------------------------------

    def project_state(self, project_id):
        project = self.get_project(project_id)
        if project is None:
            return None
        tasks = self.list_tasks(project_id)
        by_id = {task["task_id"]: task for task in tasks}
        for task in tasks:
            task["dependency_status"] = {
                dep: by_id.get(dep, {}).get("status", "missing") for dep in task["depends_on"]
            }
            task["is_ready"] = (
                task["status"] == "queued"
                and all(by_id.get(dep, {}).get("status") == "completed" for dep in task["depends_on"])
            )
        state = dict(project)
        state["tasks"] = tasks
        state["events"] = self.events(project_id)
        state["task_type_catalogue"] = task_type_catalogue()
        state["evidence_rules"] = {
            "experimental_completion_requires": (
                "Observed or published evidence with explicit independent_validation=true, "
                "provenance and a non-model-derived experimental origin."
            ),
            "computational_and_simulation_never_complete_experimental": True,
            "downloaded_dataset_is_not_automatically_independent": True,
        }
        state["progress"] = {
            "total": len(tasks),
            "completed": sum(1 for t in tasks if t["status"] == "completed"),
            "blocked": sum(1 for t in tasks if t["status"] == "blocked"),
            "queued": sum(1 for t in tasks if t["status"] == "queued"),
            "failed": sum(1 for t in tasks if t["status"] == "failed"),
            "inconclusive": sum(1 for t in tasks if t["status"] == "inconclusive"),
        }
        return state

    def update_project_metadata(self, project_id, updates):
        project = self.get_project(project_id)
        if project is None:
            raise ValueError(f"Research project not found: {project_id}")
        metadata = dict(project.get("metadata") or {})
        metadata.update(dict(updates or {}))
        with self.repository.connect() as db:
            db.execute("UPDATE workflow_projects SET metadata_json=?, updated_at=? WHERE project_id=?",
                       (_raw(metadata), _utc_now(), project_id))
        return metadata

    def reopen_blocked(self, project_id, task_types=("experimental",)):
        """Return blocked tasks of selected types to the queue when new evidence arrives."""
        reopened = []
        now = _utc_now()
        with self.repository.connect() as db:
            for task_type in task_types:
                rows = db.execute(
                    "SELECT task_id FROM workflow_tasks WHERE project_id=? AND task_type=? AND status='blocked'",
                    (project_id, task_type),
                ).fetchall()
                for row in rows:
                    db.execute(
                        "UPDATE workflow_tasks SET status='queued', error=NULL, finished_at=NULL, "
                        "updated_at=? WHERE task_id=? AND status='blocked'",
                        (now, row["task_id"]),
                    )
                    reopened.append(row["task_id"])
        if reopened:
            self._event(project_id, None, "blocked_tasks_reopened",
                        {"task_ids": reopened, "reason": "new evidence or information supplied"})
            self._update_project_status(project_id)
        return reopened

    def save_report(self, project_id, report):
        with self.repository.connect() as db:
            db.execute("UPDATE workflow_projects SET report_json=?, updated_at=? WHERE project_id=?",
                       (_raw(report), _utc_now(), project_id))

    def build_report(self, project_id, extra_sections=None):
        state = self.project_state(project_id)
        if state is None:
            raise ValueError(f"Research project not found: {project_id}")
        analysis = state.get("analysis") or {}
        tasks = state["tasks"]
        report = {
            "schema_version": 1,
            "generated_at": _utc_now(),
            "project": {
                "project_id": state["project_id"], "question": state["question"],
                "field": state["field"], "status": state["status"],
                "created_at": state["created_at"], "updated_at": state["updated_at"],
                "metadata": state["metadata"],
            },
            "question_analysis": analysis,
            "task_type_catalogue": state["task_type_catalogue"],
            "evidence_rules": state["evidence_rules"],
            "progress": state["progress"],
            "tasks": [
                {
                    "task_id": task["task_id"], "task_type": task["task_type"],
                    "title": task["title"], "question": task["question"],
                    "description": task["description"], "priority": task["priority"],
                    "status": task["status"], "depends_on": task["depends_on"],
                    "dependency_status": task["dependency_status"],
                    "attempts": task["attempts"], "max_attempts": task["max_attempts"],
                    "missing_evidence": task["missing_evidence"],
                    "completion": task["completion"], "outcome": task["outcome"],
                    "investigation_id": task["investigation_id"], "error": task["error"],
                    "started_at": task["started_at"], "finished_at": task["finished_at"],
                }
                for task in tasks
            ],
            "events": state["events"],
            "follow_up_questions": state["metadata"].get("follow_up_questions", []),
            "limitations": [
                "Task completion means the declared software criteria were met; it is not independent scientific peer review.",
                "Question analysis and task decomposition are heuristic and may omit relevant physics.",
                "Downloaded datasets, literature metadata, simulations and repeated analysis are not independent experimental confirmation.",
                "Scores and priorities are transparent heuristics, not objective measures of scientific importance.",
            ],
        }
        if extra_sections:
            report.update(extra_sections)
        self.save_report(project_id, report)
        return report


def _task_title(task_type, question):
    short = " ".join(str(question or "").split())
    if len(short) > 76:
        short = short[:73].rstrip() + "..."
    titles = {
        "research": "Retrieve knowledge, literature and dataset evidence",
        "computational": "Analyse a mathematical/physical model",
        "simulation": "Run bounded simulation or parameter exploration",
        "experimental": "Evaluate independent experimental evidence and measurement needs",
    }
    return f"{titles.get(task_type, task_type.title())}: {short}"


def _normalise(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")[:80] or "question"


def bullet_list(items, empty_text):
    """Render a Markdown bullet list from strings or small structured records."""
    if not items:
        return [f"- {empty_text}"]
    lines = []
    for item in items:
        if isinstance(item, dict):
            text = (item.get("text") or item.get("description") or item.get("question")
                    or item.get("title") or json.dumps(item, sort_keys=True, default=str))
        else:
            text = str(item)
        lines.append(f"- {text}")
    return lines




def render_project_markdown(state_or_report):
    """Render a comprehensive Markdown report for a project state or report."""
    data = dict(state_or_report or {})
    if "project" in data and isinstance(data.get("project"), dict):
        report = data
        project = report["project"]
        analysis = report.get("question_analysis", {})
        tasks = report.get("tasks", [])
        events = report.get("events", [])
        extra = report
    else:
        state = data
        project = state
        analysis = state.get("analysis", {})
        tasks = state.get("tasks", [])
        events = state.get("events", [])
        extra = {}
    report = data if "project" in data else {}

    lines = []
    lines.append(f"# Research project {project.get('project_id', '')}: {project.get('question', '')}")
    lines.append("")
    lines.append("## 1. Research question and project state")
    lines.append(f"- Field: {project.get('field', '')}")
    lines.append(f"- Status: {project.get('status', '')}")
    lines.append(f"- Created: {project.get('created_at', '')}; updated: {project.get('updated_at', '')}")
    lines.append("- This report separates retrieved information, automatically extracted terms, "
                 "curated records, computational/simulation results and unverified knowledge.")
    lines.append("")

    lines.append("## 2. Question analysis")
    concepts = analysis.get("concepts", [])
    lines.append("### Concepts and terms detected")
    if concepts:
        for item in concepts:
            lines.append(f"- {item.get('title')} ({item.get('origin', 'unknown')}; "
                         f"{item.get('verification_status', 'unverified')})")
    else:
        lines.append("- No concepts were identified from the question.")
    lines.append("### Measurable quantities")
    quantities = analysis.get("measurable_quantities", [])
    if quantities:
        for item in quantities:
            lines.append(f"- {item.get('term')}: symbol {item.get('symbol')}, unit {item.get('unit')} "
                         f"({item.get('origin')})")
    else:
        lines.append("- No measurable quantities were identified.")
    if analysis.get("numeric_assignments"):
        lines.append("- Explicit numeric assignments: " + ", ".join(
            f"{key}={value}" for key, value in analysis["numeric_assignments"].items()))
    lines.append("### Assumptions stated in the question")
    lines.extend(bullet_list(analysis.get("assumptions"), "No assumptions were stated; added assumptions are flagged in task outcomes."))
    lines.append("### Ambiguities and unknowns")
    if analysis.get("ambiguities"):
        for item in analysis["ambiguities"]:
            lines.append(f"- Ambiguous term '{item.get('term')}': {item.get('possible_meanings')} "
                         f"[{item.get('status')}]")
    else:
        lines.append("- No ambiguity flagged by the lexical analyser.")
    lines.extend(bullet_list(analysis.get("unknowns"), "None listed."))
    lines.append("")

    lines.append("## 3. Testable subquestions")
    if analysis.get("subquestions"):
        for item in analysis["subquestions"]:
            lines.append(f"- [{item.get('task_type')}] {item.get('question')} "
                         f"(testable: {item.get('testable')})")
    else:
        lines.append("- No testable subquestions were generated.")
    lines.append("")

    lines.append("## 4. Task plan, dependencies and statuses")
    lines.append("| Task | Type | Priority | Status | Depends on | Attempts | Title |")
    lines.append("|---|---|---|---|---|---|---|")
    for task in tasks:
        deps = ", ".join(task.get("depends_on") or []) or "none"
        lines.append(
            f"| {task.get('task_id', '')} | {task.get('task_type', '')} | {task.get('priority', '')} | "
            f"{task.get('status', '')} | {deps} | {task.get('attempts', '')} | {task.get('title', '')} |"
        )
    lines.append("")
    lines.append("### Task type catalogue and completion criteria")
    for item in (extra.get("task_type_catalogue") or report.get("task_type_catalogue")
                 or data.get("task_type_catalogue") or []):
        lines.append(f"- **{item.get('name')}**: {item.get('description')}")
        lines.append(f"  - Required evidence: {', '.join(item.get('required_evidence', []))}")
        lines.append(f"  - Criteria: {', '.join(item.get('criteria_ids', []))}")
    lines.append("")

    lines.append("## 5. Local established knowledge and curated records")
    lines.extend(bullet_list(
        [f"{item.get('title')} — {item.get('equation')} (review: {item.get('review_status')})"
         for item in analysis.get("established_knowledge_records", [])],
        "No local knowledge record matched this question.",
    ))
    if analysis.get("unreviewed_knowledge_records"):
        lines.append("- Unreviewed imported records (kept separate from established knowledge):")
        lines.extend("  - " + item.get("title", "") for item in analysis["unreviewed_knowledge_records"])
    lines.append("")

    lines.append("## 6. Literature retrieval and provenance")
    any_literature = False
    for task in tasks:
        research = (task.get("outcome") or {}).get("research") or {}
        for item in research.get("literature", []) or []:
            any_literature = True
            lines.append(
                f"- {item.get('title', '')} — {item.get('url', '')} "
                f"(access: {item.get('access', 'metadata_only')}; retrieved: {item.get('retrieved_at', '')}; "
                f"source: {item.get('source', '')}; status: {item.get('verification_status', 'unverified')})"
            )
    if not any_literature:
        lines.append("- No literature records were retrieved in this run.")
    lines.append("- Metadata-only searches are not paper analysis. Full-text extraction, when shown, is "
                 "automatically extracted and not reviewed science.")
    lines.append("")

    lines.append("## 7. Dataset discovery decisions")
    any_dataset = False
    for task in tasks:
        research = (task.get("outcome") or {}).get("research") or {}
        for item in research.get("datasets", []) or []:
            any_dataset = True
            lines.append(f"- Candidate {item.get('provider_id', '')}:{item.get('dataset_id', '')} — "
                         f"decision: {item.get('decision', '')}; score: {item.get('score', '')}; "
                         f"reasons: {', '.join(item.get('reasons', []))}; "
                         f"rejections: {', '.join(item.get('missing_requirements', []))}")
        for item in research.get("dataset_downloads", []) or []:
            any_dataset = True
            lines.append(f"- Downloaded {item.get('provider_id', '')}:{item.get('dataset_id', '')} — "
                         f"URL: {item.get('url', '')}; retrieved: {item.get('retrieved_at', '')}; "
                         f"SHA-256: {item.get('content_sha256', '')}; data kind: {item.get('data_kind', '')}")
    if not any_dataset:
        lines.append("- No dataset search decisions were recorded.")
    lines.append("")

    lines.append("## 8. Evidence provenance and independence classification")
    lines.append("- `observed` / `published`: measurements or published empirical results; independent only when explicitly stated and verified.")
    lines.append("- `catalogue`: curated or derived catalogue values; not automatically independent.")
    lines.append("- `literature_metadata`: search metadata only; not experimental evidence.")
    lines.append("- `simulated` / computational: model output; never independent experimental confirmation.")
    lines.append("- `user_provided_unclassified`: caller-supplied data of unknown independence.")
    for task in tasks:
        for item in task.get("missing_evidence", []) or []:
            pass
    lines.append("")

    lines.append("## 9. Hypotheses and possible models")
    any_model = False
    for task in tasks:
        comp = (task.get("outcome") or {}).get("computational") or {}
        if comp.get("kind") == "model_analysis":
            any_model = True
            lines.append(f"- Model candidate: {comp.get('model_id')} (status: {comp.get('status')})")
        elif comp.get("kind") == "data_investigation":
            any_model = True
            lines.append(f"- Investigation {comp.get('investigation_id')} status: {comp.get('status')}")
        for hypothesis in comp.get("hypotheses", []) or []:
            lines.append(f"- Hypothesis: {hypothesis.get('relation')} ({hypothesis.get('classification')})")
    if analysis.get("candidate_models"):
        for item in analysis["candidate_models"]:
            lines.append(f"- Candidate reusable model {item.get('model_id')} "
                         f"({item.get('completeness')}; missing parameters: "
                         f"{', '.join(item.get('missing_parameters', [])) or 'none'})")
    if not any_model:
        lines.append("- No executable model or fitted hypothesis was established.")
    lines.append("")

    lines.append("## 10. Computational and simulation results")
    any_comp = False
    for task in tasks:
        if task.get("task_type") == "computational":
            comp = (task.get("outcome") or {}).get("computational") or {}
            if comp:
                any_comp = True
                lines.append(f"- Computational task {task.get('task_id')} status: {task.get('status')} "
                             f"(outcome status: {comp.get('status')})")
                solver = comp.get("solver") or {}
                if solver:
                    lines.append(f"  - Solver: {solver.get('method', 'n/a')}; tolerances/resolution: "
                                 f"{solver.get('tolerances', solver.get('resolution', 'not recorded'))}")
                checks = (comp.get("validation") or {}).get("checks", []) or []
                for check in checks:
                    lines.append(f"  - Validation check {check.get('name')}: {check.get('status')}")
                if comp.get("missing_parameters"):
                    lines.append("  - Missing parameters: " + ", ".join(comp["missing_parameters"]))
                if comp.get("error"):
                    lines.append(f"  - Error: {comp['error']}")
        if task.get("task_type") == "simulation":
            sim = (task.get("outcome") or {}).get("simulation") or {}
            if sim:
                any_comp = True
                lines.append(f"- Simulation task {task.get('task_id')} status: {task.get('status')} "
                             f"(outcome status: {sim.get('status')})")
                solver = sim.get("solver") or {}
                if solver:
                    lines.append(f"  - Solver: {solver.get('method', 'n/a')}; settings: "
                                 f"{solver.get('tolerances', solver.get('resolution', 'not recorded'))}")
                for check in (sim.get("validation") or {}).get("checks", []) or []:
                    lines.append(f"  - Stability/convergence check {check.get('name')}: {check.get('status')}")
    if not any_comp:
        lines.append("- No computational or simulation result was recorded.")
    lines.append("- All computational and simulation output is computational evidence, not experimental confirmation.")
    lines.append("")

    lines.append("## 11. Falsification, validation and uncertainty limitations")
    lines.append("- Validation checks compare solvers, resolutions, conservation quantities, limiting cases or analytical references where the model library supplies them.")
    lines.append("- Passing a numerical validation does not establish that the physical model applies to a real system.")
    lines.append("- Parameter sensitivities are local one-at-a-time estimates unless a fuller uncertainty analysis is reported.")
    lines.append("")

    lines.append("## 12. Experimental validation status and required measurements")
    for task in tasks:
        if task.get("task_type") != "experimental":
            continue
        exp = (task.get("outcome") or {}).get("experimental") or {}
        lines.append(f"- Experimental task {task.get('task_id')} status: {task.get('status')}")
        lines.append(f"  - Evaluated: {exp.get('evaluated', False)}")
        if exp.get("required_measurements"):
            lines.append("  - Required measurements:")
            for item in exp["required_measurements"]:
                lines.append(f"    - {item}")
        if exp.get("experiment_design"):
            lines.append("  - Experiment design outline: " + str(exp["experiment_design"]))
        if exp.get("assessment"):
            lines.append(f"  - Assessment: {exp['assessment']}")
        for item in task.get("missing_evidence", []) or []:
            lines.append(f"  - Missing: {item}")
        completed_criteria = [c["id"] for c in (task.get("completion") or {}).get("criteria", []) if c.get("passed")]
        failed_criteria = [c["id"] for c in (task.get("completion") or {}).get("criteria", []) if not c.get("passed")]
        lines.append(f"  - Criteria passed: {', '.join(completed_criteria) or 'none'}")
        lines.append(f"  - Criteria not met: {', '.join(failed_criteria) or 'none'}")
    lines.append("- A completed computational or simulation task never satisfies the experimental evidence criteria.")
    lines.append("")

    lines.append("## 13. Missing evidence")
    missing = []
    for task in tasks:
        for item in task.get("missing_evidence", []) or []:
            if item not in missing:
                missing.append(item)
    lines.extend(bullet_list(missing, "None recorded."))
    lines.append("")

    lines.append("## 14. Follow-up questions")
    follow_ups = extra.get("follow_up_questions") or report.get("follow_up_questions") or []
    if follow_ups:
        for item in follow_ups:
            lines.append(f"- [{item.get('task_type', 'research')}] {item.get('question', item)} "
                         f"({item.get('reason', '')})")
    else:
        lines.append("- No follow-up questions were generated.")
    lines.append("")

    lines.append("## 15. Execution history and resumption")
    if events:
        for event in events:
            lines.append(f"- {event.get('at')} {event.get('kind')} "
                         f"{event.get('task_id') or ''} {event.get('detail', '')}")
    else:
        lines.append("- No events were recorded.")
    lines.append("")

    lines.append("## 16. Scientific integrity notes and limitations")
    for item in extra.get("limitations") or [
        "Task completion means declared software criteria were met; it is not peer review.",
        "Question analysis and decomposition are heuristic.",
        "Downloaded datasets, literature metadata, simulations and repeated analysis are not independent experimental confirmation.",
    ]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)
