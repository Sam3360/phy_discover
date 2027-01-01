"""Conservative evidence identity, overlap checks, and scientific synthesis."""

from __future__ import annotations

import hashlib
import json
import math
import numbers


INDEPENDENT_EVIDENCE_CLASSES = frozenset({
    "observed", "observational", "experimental", "published_observational",
    "published_experimental",
})


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _plain_value(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        return number.hex() if math.isfinite(number) else "non-finite"
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def hypothesis_key(hypothesis):
    """Return a stable key for the unchanged equation being evaluated."""
    identity = hypothesis.get("relation_model") or hypothesis.get("relation") or hypothesis.get("id")
    if identity is None:
        raise ValueError("hypothesis requires a relation, relation_model, or id")
    digest = hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()
    return f"hypothesis:{digest}"


def observation_fingerprints(experiments, observation_ids=None, max_rows=10000):
    """Hash canonical complete rows without retaining measurement values."""
    if isinstance(experiments, dict):
        experiments = [experiments]
    ids_by_experiment = observation_ids or []
    if observation_ids is not None:
        if not isinstance(observation_ids, (list, tuple)) or not observation_ids:
            raise ValueError("observation_ids must be a list of identifiers")
        if all(isinstance(item, str) for item in observation_ids):
            if len(experiments) != 1:
                raise ValueError("multiple experiments require a list of observation-id lists")
            ids_by_experiment = [list(observation_ids)]
        elif (
            len(observation_ids) != len(experiments)
            or any(not isinstance(item, (list, tuple)) for item in observation_ids)
            or any(
                not isinstance(value, str)
                for item in observation_ids
                for value in item
            )
        ):
            raise ValueError("observation_ids must align with the dataset experiments")
    fingerprints = set()
    total_rows = 0
    schemas = set()
    for experiment_index, columns in enumerate(experiments):
        if not isinstance(columns, dict) or not columns:
            raise ValueError("each experiment must be a non-empty column mapping")
        normalized_columns = {str(name): values for name, values in columns.items()}
        names = sorted(normalized_columns)
        schemas.add(tuple(names))
        lengths = {len(values) for values in normalized_columns.values()}
        if len(lengths) != 1:
            raise ValueError("observation columns must have equal lengths")
        row_count = next(iter(lengths))
        total_rows += row_count
        if total_rows > max_rows:
            return {
                "algorithm": "sha256-canonical-row-v1",
                "complete": False,
                "row_count": total_rows,
                "schema": list(names) if len(schemas) == 1 else None,
                "fingerprints": [],
            }
        experiment_ids = ids_by_experiment[experiment_index] if experiment_index < len(ids_by_experiment) else None
        if experiment_ids is not None and len(experiment_ids) != row_count:
            raise ValueError("observation identifier count must match row count")
        for row_index in range(row_count):
            row = {
                name: _plain_value(normalized_columns[name][row_index])
                for name in names
            }
            encoded = _canonical_json(row).encode("utf-8")
            fingerprints.add(hashlib.sha256(encoded).hexdigest())
    return {
        "algorithm": "sha256-canonical-row-v1",
        "complete": True,
        "row_count": total_rows,
        "schema": list(next(iter(schemas))) if len(schemas) == 1 else None,
        "fingerprints": sorted(fingerprints),
    }


def _dataset_fields(evidence):
    dataset = evidence.get("dataset") if isinstance(evidence.get("dataset"), dict) else {}
    provenance = dataset.get("provenance")
    if not isinstance(provenance, dict):
        provenance = evidence.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    identity = set()
    for value in (
        dataset.get("sha256"), dataset.get("content_sha256"),
        provenance.get("sha256"), provenance.get("content_sha256"),
        provenance.get("source_files_sha256"),
    ):
        if isinstance(value, str) and value:
            identity.add(f"sha256:{value}")
    provider = dataset.get("provider") or provenance.get("provider_id") or provenance.get("provider")
    dataset_id = dataset.get("dataset_id") or provenance.get("dataset_id")
    if dataset_id:
        identity.add(f"dataset_id:{dataset_id}")
        if provider:
            identity.add(f"dataset:{provider}:{dataset_id}")
    for value in (dataset.get("url"), provenance.get("url"),
                  dataset.get("source"), provenance.get("source")):
        if isinstance(value, str) and value.startswith(("https://", "http://")):
            identity.add(f"url:{value}")
    material_id = provenance.get("source_material_id") or dataset.get("source_material_id")
    return dataset, provenance, identity, material_id


def _as_identifiers(values):
    if not isinstance(values, (list, tuple, set)):
        return set()
    flattened = []
    for value in values:
        if isinstance(value, (list, tuple, set)):
            flattened.extend(value)
        else:
            flattened.append(value)
    return {str(value) for value in flattened if value is not None}


def evidence_identity(evidence):
    """Stable per-hypothesis, per-source key for idempotent ledger writes."""
    _, _, identities, _ = _dataset_fields(evidence)
    hypothesis_id = evidence.get("hypothesis_id") or "unassigned"
    if identities:
        source_identity = "\0".join(sorted(identities))
    else:
        stable = {
            key: value for key, value in evidence.items()
            if key not in (
                "created_at", "evidence_id", "identity_key", "independence_assessment",
            )
        }
        source_identity = "record:" + hashlib.sha256(
            _canonical_json(stable).encode("utf-8")
        ).hexdigest()
    method = evidence.get("validation_method")
    method_identity = (
        hashlib.sha256(_canonical_json(method).encode("utf-8")).hexdigest()
        if method is not None else "unspecified-method"
    )
    identity = f"{hypothesis_id}\0{source_identity}\0{method_identity}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def assess_independence(candidate, prior_evidence):
    """Fail closed unless provenance and observation disjointness are established."""
    dataset, provenance, identities, material_id = _dataset_fields(candidate)
    declared = provenance.get(
        "independent_validation", candidate.get("independent_validation")
    )
    if declared is False:
        return {
            "status": "not_independent",
            "reason": provenance.get("independence_reason")
            or "The source was explicitly declared non-independent.",
            "overlap": [],
        }

    hypothesis_id = candidate.get("hypothesis_id")
    comparable = []
    for previous in prior_evidence:
        if previous.get("hypothesis_id") != hypothesis_id:
            continue
        prev_dataset, prev_provenance, prev_identities, prev_material_id = _dataset_fields(previous)
        shared = sorted(identities & prev_identities)
        if shared:
            return {
                "status": "not_independent",
                "reason": "The dataset hash, dataset identity, or source URL matches prior evidence.",
                "overlap": shared,
            }
        if material_id and prev_material_id and material_id == prev_material_id:
            return {
                "status": "not_independent",
                "reason": "The evidence shares the same declared source material.",
                "overlap": [f"source_material_id:{material_id}"],
            }
        candidate_ids = _as_identifiers(provenance.get("observation_ids", []))
        previous_ids = _as_identifiers(prev_provenance.get("observation_ids", []))
        if candidate_ids & previous_ids:
            return {
                "status": "not_independent",
                "reason": "Observation identifiers overlap prior evidence.",
                "overlap": sorted(candidate_ids & previous_ids)[:20],
            }
        candidate_rows = provenance.get("observation_fingerprints") or dataset.get(
            "observation_fingerprints"
        )
        previous_rows = prev_provenance.get("observation_fingerprints") or prev_dataset.get(
            "observation_fingerprints"
        )
        if (isinstance(candidate_rows, dict) and candidate_rows.get("complete")
                and isinstance(previous_rows, dict) and previous_rows.get("complete")
                and candidate_rows.get("schema")
                and candidate_rows.get("schema") == previous_rows.get("schema")):
            candidate_hashes = set(candidate_rows.get("fingerprints", []))
            previous_hashes = set(previous_rows.get("fingerprints", []))
            if candidate_hashes & previous_hashes:
                return {
                    "status": "not_independent",
                    "reason": "Canonical observation fingerprints overlap prior evidence.",
                    "overlap": sorted(candidate_hashes & previous_hashes)[:20],
                }
            comparable.append("complete observation fingerprints are disjoint")
        elif candidate_ids and previous_ids:
            comparable.append("stable observation identifiers are disjoint")

    evidence_class = str(candidate.get("evidence_class", "")).lower()
    if evidence_class not in INDEPENDENT_EVIDENCE_CLASSES:
        return {
            "status": "unknown",
            "reason": f"Evidence class {evidence_class or 'unknown'} is not observational or experimental.",
            "overlap": [],
        }
    if declared is not True:
        return {
            "status": "unknown",
            "reason": "Independence was not explicitly established by source provenance.",
            "overlap": [],
        }
    declared_reason = provenance.get("independence_reason")
    if not isinstance(declared_reason, str) or not declared_reason.strip():
        return {
            "status": "unknown",
            "reason": "The caller declared independence without documenting its basis.",
            "overlap": [],
        }
    if not identities:
        return {
            "status": "unknown",
            "reason": "No stable dataset hash, dataset identity, or source URL was recorded.",
            "overlap": [],
        }
    has_source_lineage = any(
        provenance.get(key) for key in (
            "citation", "url", "source", "source_id", "source_material_id",
            "dataset_id", "provider_id", "provider",
        )
    ) or any(dataset.get(key) for key in ("url", "source", "dataset_id", "provider"))
    if not has_source_lineage:
        return {
            "status": "unknown",
            "reason": "A content hash alone does not establish traceable source provenance.",
            "overlap": [],
        }
    if not comparable:
        return {
            "status": "unknown",
            "reason": "No comparable observation identifiers or complete row fingerprints establish disjoint observations.",
            "overlap": [],
        }
    return {
        "status": "independent",
        "reason": declared_reason.strip() + "; " + "; ".join(comparable) + ".",
        "overlap": [],
    }


def synthesize_evidence(hypotheses, evidence):
    """Synthesize only fixed-prediction outcomes from independent observation classes."""
    unique_evidence = []
    seen = set()
    for item in evidence:
        identity = item.get("evidence_id") or evidence_identity(item)
        if identity not in seen:
            unique_evidence.append(item)
            seen.add(identity)
    per_hypothesis = []
    for hypothesis in hypotheses:
        identifier = hypothesis.get("hypothesis_id") or hypothesis_key(hypothesis)
        records = [
            item for item in unique_evidence
            if item.get("hypothesis_id") == identifier
        ]
        independent = [
            item for item in records
            if item.get("independence_assessment", {}).get("status") == "independent"
            and str(item.get("evidence_class", "")).lower() in INDEPENDENT_EVIDENCE_CLASSES
        ]
        supporting = [item for item in independent if item.get("outcome") == "supporting"]
        contradicting = [item for item in independent if item.get("outcome") == "contradicting"]
        source_sets = {
            tuple(sorted(_dataset_fields(item)[2]))
            for item in supporting
        }
        validation_records = [
            item for item in records if item.get("role") == "heldout_validation"
        ]
        if contradicting and not supporting:
            status = "contradicted"
        elif contradicting and supporting:
            status = "inconclusive"
        elif len(source_sets) >= 2:
            status = "supported"
        elif supporting:
            status = "partially_supported"
        elif validation_records and all(
            item.get("outcome") == "unavailable" for item in validation_records
        ):
            status = "not_testable"
        elif not hypothesis.get("relation") and not hypothesis.get("relation_model"):
            status = "not_testable"
        elif any(item.get("outcome") in ("inconclusive", "unavailable") for item in records):
            status = "inconclusive"
        else:
            status = "insufficient_independent_evidence"
        per_hypothesis.append({
            "hypothesis_id": identifier,
            "relation": hypothesis.get("relation"),
            "status": status,
            "independent_supporting_evidence_ids": [
                item.get("evidence_id") for item in supporting
            ],
            "independent_contradicting_evidence_ids": [
                item.get("evidence_id") for item in contradicting
            ],
            "independent_evidence_count": len(independent),
            "total_evidence_count": len(records),
            "explanation": _hypothesis_explanation(status, supporting, contradicting, records),
        })

    statuses = [item["status"] for item in per_hypothesis]
    if not statuses or all(status == "not_testable" for status in statuses):
        overall = "not_testable"
    elif "contradicted" in statuses and all(
        status in ("contradicted", "not_testable") for status in statuses
    ) and "contradicted" in [status for status in statuses if status != "not_testable"]:
        overall = "contradicted"
    elif "contradicted" in statuses:
        overall = "inconclusive"
    elif any(status == "inconclusive" for status in statuses):
        overall = "inconclusive"
    elif "supported" in statuses:
        overall = "supported"
    elif "partially_supported" in statuses:
        overall = "partially_supported"
    elif all(status == "not_testable" for status in statuses):
        overall = "not_testable"
    else:
        overall = "insufficient_independent_evidence"
    summary = {
        "supported": "Available independent evidence supports the fixed predictions; this does not establish a new physical law.",
        "partially_supported": "Some independent evidence is consistent with the fixed predictions, but it is insufficient for strong support.",
        "contradicted": "Independent evidence contradicts the tested predictions; failed predictions are retained.",
        "inconclusive": "The independent evidence is conflicting or does not yield a determinate result.",
        "insufficient_independent_evidence": "The available records do not establish enough independent evidence to support or reject the predictions.",
        "not_testable": "No testable fixed prediction or suitable dataset is currently available.",
    }[overall]
    return {
        "status": overall,
        "summary": summary,
        "per_hypothesis": per_hypothesis,
        "independent_evidence_count": sum(item["independent_evidence_count"] for item in per_hypothesis),
        "supporting_evidence_ids": [
            evidence_id for item in per_hypothesis
            for evidence_id in item["independent_supporting_evidence_ids"]
        ],
        "contradicting_evidence_ids": [
            evidence_id for item in per_hypothesis
            for evidence_id in item["independent_contradicting_evidence_ids"]
        ],
        "limitations": [
            "Independent evidence means source/observation non-overlap was established; it does not imply statistical independence.",
            "Two or more distinct independent supporting datasets are required for the supported status.",
            "Prediction-error thresholds are heuristic screens, not calibrated statistical tests or measures of practical significance.",
            "A passing held-out screen is not confirmation of a new physical law.",
            "Measurement uncertainty, model uncertainty, dataset coverage, sampling, and selection limitations remain those recorded by each investigation.",
        ],
        "new_physics_claimed": False,
    }


def _hypothesis_explanation(status, supporting, contradicting, records):
    if status == "contradicted":
        return f"{len(contradicting)} independent dataset(s) contradicted the fixed prediction."
    if status == "inconclusive":
        return (
            f"Independent outcomes conflict ({len(supporting)} supporting, "
            f"{len(contradicting)} contradicting), or validation did not complete."
        )
    if status == "supported":
        return f"{len(supporting)} distinct independent dataset(s) supported the fixed prediction."
    if status == "partially_supported":
        return "Only one distinct independent dataset supported the fixed prediction."
    if status == "not_testable":
        unavailable = [
            item.get("result", {}).get("reason")
            for item in records
            if item.get("outcome") == "unavailable"
            and item.get("result", {}).get("reason")
        ]
        if unavailable:
            return "Available validation data were unsuitable: " + "; ".join(unavailable)
        return "No explicit testable equation or fixed prediction was recorded."
    if not records:
        return "No validation evidence was recorded for this hypothesis."
    return "Recorded evidence is not established as independent observational or experimental validation."
