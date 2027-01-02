"""Integrated question-driven research workflow for phy_discover.

The workflow creates a persistent project, analyses and decomposes the question
into typed tasks, retrieves sourced knowledge/literature/dataset candidates,
runs a reusable model or the existing investigation pipeline, records
computational and simulated results, evaluates independent experimental
evidence, saves follow-up questions, updates the knowledge graph and writes
Markdown/JSON reports.

Bounded execution, interruption recovery and resumption are delegated to the
SQLite-backed `ProjectStore`. Completing computational or simulation tasks
never completes the experimental task.
"""
from __future__ import annotations

import itertools
import json
import re
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import phy_datasets as datasets
import phy_discovery as discovery
import phy_knowledge_graph as kg
import phy_literature_engine as literature
import phy_models as models
import phy_workflow_project as project


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _token_set(text):
    words = re.findall(r"[a-z][a-z0-9-]{2,}", str(text or "").lower())
    stop = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
            "does", "what", "how", "which", "under", "between", "into", "have", "has",
            "been", "their", "there", "where", "when", "can", "could"}
    return {word for word in words if word not in stop}


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise project.PlanningBudgetExhausted("Project runtime budget exhausted")


def _find_task_outcomes(store, project_id, task_type):
    return [
        task for task in store.list_tasks(project_id)
        if task["task_type"] == task_type and task.get("outcome")
    ]


def _research_outcome(store, project_id):
    items = _find_task_outcomes(store, project_id, "research")
    if not items:
        return {}
    # Prefer a completed research task, otherwise the latest attempt.
    completed = [task for task in items if task["status"] == "completed"]
    return (completed or items)[-1].get("outcome") or {}


def _compact_investigation(report):
    report = report or {}
    validation = report.get("validation") or {}
    dataset = report.get("dataset") or {}
    provenance = dataset.get("provenance") or {}
    return {
        "id": report.get("id"), "status": report.get("status"),
        "question": report.get("question"), "field": report.get("field"),
        "created_at": report.get("created_at"),
        "gap": report.get("gap"),
        "hypotheses": report.get("hypotheses", []),
        "validation": {
            "status": validation.get("status"), "strategy": validation.get("strategy"),
            "final_holdout_used_for_selection": validation.get("final_holdout_used_for_selection"),
            "independent_dataset_validation": validation.get("independent_dataset_validation"),
            "independence_basis": validation.get("independence_basis"),
            "catalog_model_comparisons": validation.get("catalog_model_comparisons", []),
            "measurement_uncertainty": validation.get("measurement_uncertainty"),
            "rows": validation.get("rows"), "experiments": validation.get("experiments"),
            "counts": validation.get("counts"),
        },
        "dataset": {
            "source": dataset.get("source"), "data_kind": dataset.get("data_kind"),
            "sha256": dataset.get("sha256"), "digest_scope": dataset.get("digest_scope"),
            "rows": dataset.get("rows"), "experiments": dataset.get("experiments"),
            "provenance": {
                "url": provenance.get("url"), "retrieved_at": provenance.get("retrieved_at"),
                "license": provenance.get("license"), "attribution": provenance.get("attribution"),
                "data_kind": provenance.get("data_kind"),
                "independent_validation": provenance.get("independent_validation"),
                "source_type": provenance.get("source_type"),
                "raw_content_sha256": provenance.get("raw_content_sha256"),
            },
        },
        "experiment_plan": report.get("experiment_plan"),
        "limitations": report.get("limitations", []),
        "background": [
            {"id": item.get("id"), "title": item.get("title"), "equation": item.get("equation"),
             "source": item.get("source")}
            for item in report.get("background", [])[:12]
        ],
    }


def _compact_model_result(result):
    """Keep result details needed for reporting without storing huge trajectories."""
    if not isinstance(result, dict):
        return {}
    keep = [
        "status", "model_id", "analysis_type", "model", "parameters", "solver",
        "validation", "observables", "eigenvalues", "outputs", "inputs", "sweep",
        "sensitivity", "compiled", "evidence", "limitations", "error", "missing_parameters",
        "runtime_seconds", "assumptions",
    ]
    compact = {key: result.get(key) for key in keep if key in result}
    trajectory = result.get("trajectory")
    if isinstance(trajectory, dict) and trajectory.get("t"):
        t = trajectory.get("t") or []
        stride = max(1, len(t) // 200)
        compact["trajectory_summary"] = {
            "points": len(t), "t_start": t[0], "t_end": t[-1],
            "sample_t": t[::stride],
            "sample_states": {
                name: values[::stride] for name, values in (trajectory.get("states") or {}).items()
            },
        }
    if compact.get("sweep") and isinstance(compact["sweep"].get("results"), list):
        sweep = dict(compact["sweep"])
        sweep["results"] = sweep["results"][:20]
        sweep["results_stored_note"] = "Results list truncated for storage; counts remain recorded."
        compact["sweep"] = sweep
    compact.setdefault("assumptions", (compact.get("model") or {}).get("assumptions", []))
    return compact


def _decision_from_search_item(item):
    candidate = dict(item.get("candidate") or {})
    assessment = dict(item.get("assessment") or {})
    decision = {
        "provider_id": candidate.get("provider_id"),
        "dataset_id": candidate.get("dataset_id"),
        "title": candidate.get("title"),
        "description": candidate.get("description"),
        "url": candidate.get("url"),
        "license": candidate.get("license"),
        "attribution": candidate.get("attribution"),
        "variables": candidate.get("variables", {}),
        "measurement_type": candidate.get("measurement_type"),
        "reliability": candidate.get("reliability"),
        "has_uncertainties": candidate.get("has_uncertainties", False),
        "derived": candidate.get("derived", False),
        "decision": assessment.get("decision"),
        "score": assessment.get("score"),
        "reasons": assessment.get("reasons", []),
        "warnings": assessment.get("warnings", []),
        "matched_terms": assessment.get("matched_terms", []),
        "variable_matches": assessment.get("variable_matches", {}),
        "missing_requirements": assessment.get("missing_requirements", []),
        "independence": assessment.get("independence", "not_established"),
        "heuristic": True,
        "data_kind": candidate.get("measurement_type") if candidate.get("measurement_type") in ("observed", "published", "catalogue") else "catalogue",
        "independent_validation": False,
        "retrieved_at": _utc_now(),
        "provenance": {
            "source": candidate.get("attribution") or candidate.get("provider_id"),
            "source_url": candidate.get("url"), "method": "dataset_registry_search",
            "retrieved_at": _utc_now(), "license": candidate.get("license"),
        },
    }
    return decision


# ---------------------------------------------------------------------------
# Task executors
# ---------------------------------------------------------------------------


def _research_executor(task, context):
    store = context["store"]
    repository = context["repository"]
    project_state = store.get_project(context["project_id"])
    analysis = project_state.get("analysis") or {}
    field = project_state.get("field") or "general"
    question = project_state.get("question") or task["question"]
    now = _utc_now()
    searches, knowledge, papers, decisions, downloads, download_errors, notes, coverage = (
        [], [], [], [], [], [], [], []
    )
    _check_deadline(context.get("deadline"))

    # 1. Local sourced knowledge base
    terms = list(analysis.get("meaningful_terms") or list(_token_set(question))[:8])
    if not terms:
        terms = [field]
    claims_by_id, concepts_by_id = {}, {}
    for term in terms[:10]:
        _check_deadline(context.get("deadline"))
        found_claims = repository.search(term, field=field if field not in ("all", "general") else None, limit=8)
        found_concepts = repository.search_concepts(term, field=field if field not in ("all", "general") else None, limit=6)
        for claim in found_claims:
            claims_by_id.setdefault(claim["id"], claim)
        for concept in found_concepts:
            concepts_by_id.setdefault(concept["id"], concept)
    if not claims_by_id and field in ("all", "general"):
        for claim in repository.search("", field=None, limit=20):
            claims_by_id.setdefault(claim["id"], claim)
    searches.append({
        "method": "local_knowledge_base", "provider": "sqlite_claims_concepts",
        "query": "; ".join(terms[:10]), "status": "complete",
        "retrieved_at": now, "count": len(claims_by_id) + len(concepts_by_id),
        "note": "Local curated/unreviewed catalogue search; not a literature review.",
    })
    for claim in list(claims_by_id.values())[:20]:
        source = claim.get("source", {})
        knowledge.append({
            "id": claim["id"], "title": claim["title"], "field": claim["field"],
            "equation": claim["equation"], "review_status": claim.get("review_status"),
            "assumptions": claim.get("assumptions", []), "conditions": claim.get("conditions"),
            "source": {"title": source.get("title"), "url": source.get("url"),
                       "organization": source.get("organization"), "type": source.get("type")},
            "provenance": {"source": source.get("title") or source.get("url"),
                           "source_url": source.get("url"), "method": "local_knowledge_base",
                           "record_id": claim["id"], "review_status": claim.get("review_status")},
        })
    concepts = [
        {"id": concept["id"], "title": concept["title"], "field": concept["field"],
         "description": concept.get("description", ""),
         "source": {"title": concept.get("source", {}).get("title"),
                    "url": concept.get("source", {}).get("url")},
         "provenance": {"source": concept.get("source", {}).get("title") or concept.get("source", {}).get("url"),
                        "source_url": concept.get("source", {}).get("url"),
                        "method": "local_knowledge_base", "record_id": concept["id"]}}
        for concept in list(concepts_by_id.values())[:12]
    ]
    coverage.append(
        f"Local knowledge base searched with {len(terms[:10])} terms; matched {len(knowledge)} claims and {len(concepts)} concepts."
    )

    # 2. Literature retrieval / analysis
    lit_engine = context.get("literature")
    live_literature = bool(context.get("live_literature"))
    max_papers = max(0, min(int(context.get("max_papers", 2)), 5))
    if live_literature:
        _check_deadline(context.get("deadline"))
        search = lit_engine.search(question[:240] or field, max_results=max_papers,
                                   live=True, field=field)
        searches.append({
            "method": "literature_metadata", "provider": "arxiv_atom_api",
            "query": question[:240], "status": search.get("status"),
            "retrieved_at": search.get("retrieved_at") or _utc_now(),
            "count": len(search.get("papers", [])),
            "error": search.get("error"), "note": search.get("note"),
        })
        if search.get("status") == "unavailable":
            notes.append(f"Literature retrieval failed: {search.get('error')}")
        for paper in search.get("papers", [])[:max_papers]:
            _check_deadline(context.get("deadline"))
            analysis_result = lit_engine.analyze_paper(paper, field=field, live=True, ingest=True)
            item = {
                "id": paper.get("id"), "title": paper.get("title", ""),
                "url": paper.get("url", ""), "authors": paper.get("authors", []),
                "published": paper.get("published", ""), "summary": paper.get("summary", "")[:1200],
                "access": analysis_result.get("access"),
                "full_text_available": analysis_result.get("full_text_available"),
                "analysis_scope": analysis_result.get("analysis_scope"),
                "claims_extracted": len(analysis_result.get("claims", [])),
                "equations_extracted": len(analysis_result.get("equations", [])),
                "methods_extracted": len(analysis_result.get("methods", [])),
                "limitations_extracted": len(analysis_result.get("limitations", [])),
                "claims_preview": [
                    {"text": claim.get("text"), "extraction_status": "automatically_extracted"}
                    for claim in analysis_result.get("claims", [])[:5]
                ],
                "extraction": analysis_result.get("extraction"),
                "source": paper.get("source", "arXiv API metadata"),
                "verification_status": analysis_result.get("verification_status"),
                "retrieved_at": paper.get("retrieved_at") or _utc_now(),
                "provenance": {
                    "source": paper.get("title"), "source_url": paper.get("url"),
                    "method": "arxiv_metadata_and_accessible_html_extraction",
                    "retrieved_at": paper.get("retrieved_at") or _utc_now(),
                    "extraction_status": analysis_result.get("access"),
                },
                "data_kind": "literature_metadata",
                "independent_validation": False,
            }
            papers.append(item)
        coverage.append(
            f"arXiv metadata search status {search.get('status')}: {len(papers)} paper(s) analysed; "
            "metadata-only and abstract-only analysis are kept distinct from full-text extraction."
        )
    else:
        searches.append({
            "method": "literature_metadata", "provider": "arxiv_atom_api",
            "query": question[:240], "status": "not_requested",
            "retrieved_at": now, "count": 0,
            "note": "Live literature retrieval was not requested; no paper contents were read.",
        })
        notes.append("Live literature retrieval not requested; only local curated knowledge was searched.")
        coverage.append("No live literature retrieval was requested; literature coverage is absent in this run.")

    # 3. Dataset discovery
    if context.get("discover_datasets"):
        registry = context.get("dataset_registry")
        if registry is None:
            registry = datasets.default_registry(cache_dir=context.get("dataset_cache_dir"))
        quantity_vars = {
            item.get("symbol"): item.get("unit")
            for item in analysis.get("measurable_quantities", []) if item.get("symbol")
        }
        query = datasets.DatasetQuery(
            question=question + " " + task["question"], field=field,
            keywords=sorted(_token_set(question + " " + task["question"])),
            variables=quantity_vars, max_results=max(1, min(int(context.get("dataset_limit", 3)), 8)),
        )
        try:
            _check_deadline(context.get("deadline"))
            result = registry.search(query, limit=query.max_results, require_variables=False)
            searches.append({
                "method": "dataset_registry_search",
                "provider": "registered_dataset_providers",
                "query": query.question, "status": "complete", "retrieved_at": _utc_now(),
                "count": len(result.get("candidates", [])),
                "errors": result.get("errors", []),
                "note": "Free-question dataset search; relevance is heuristic and does not require variable matching.",
            })
            for item in result.get("candidates", []):
                decision = _decision_from_search_item(item)
                decisions.append(decision)
                context.setdefault("dataset_decisions", []).append(decision)
            accepted = [decision for decision in decisions if decision["decision"] == "accepted"]
            accepted.sort(key=lambda item: -float(item.get("score") or 0))
            if accepted and context.get("fetch_datasets", True):
                best = accepted[0]
                candidate_payload = None
                for item in result.get("candidates", []):
                    candidate = item.get("candidate", {})
                    if (candidate.get("provider_id") == best["provider_id"]
                            and candidate.get("dataset_id") == best["dataset_id"]):
                        candidate_payload = candidate
                        break
                if candidate_payload is not None:
                    try:
                        _check_deadline(context.get("deadline"))
                        payload = registry.fetch(
                            candidate_payload, cache_dir=context.get("dataset_cache_dir")
                        )
                        validation = datasets.validate_payload(payload)
                        if not validation.get("ok"):
                            download_errors.append({
                                "provider_id": best["provider_id"],
                                "dataset_id": best["dataset_id"],
                                "error": "Structural validation failed: " + "; ".join(validation.get("issues", [])),
                            })
                        else:
                            download_item = {
                                "provider_id": best["provider_id"],
                                "dataset_id": best["dataset_id"],
                                "title": best["title"], "url": best["url"],
                                "retrieved_at": payload.retrieved_at or _utc_now(),
                                "license": payload.license, "attribution": payload.attribution,
                                "content_sha256": payload.content_sha256,
                                "data_kind": payload.data_kind,
                                "independent_validation": False,
                                "rows": validation.get("rows"),
                                "numeric_columns": validation.get("numeric_columns", []),
                                "columns": list((payload.dataset or {}).keys()),
                                "units": dict(payload.units or {}),
                                "limitations": list(payload.limitations or []),
                                "cache_hit": bool(payload.cache_hit),
                                "candidate": candidate_payload,
                                "provenance": {
                                    "source": best.get("attribution") or best["provider_id"],
                                    "source_url": best["url"], "method": "dataset_registry_fetch",
                                    "retrieved_at": payload.retrieved_at or _utc_now(),
                                    "license": payload.license,
                                    "content_sha256": payload.content_sha256,
                                    "provider_id": best["provider_id"],
                                    "dataset_id": best["dataset_id"],
                                },
                                "label": f"Downloaded {best['provider_id']}:{best['dataset_id']} ({payload.data_kind})",
                            }
                            downloads.append(download_item)
                            context.setdefault("dataset_payloads", []).append({
                                "task_id": task["task_id"],
                                "download": download_item,
                                "dataset": payload.dataset,
                                "units": payload.units,
                                "data_kind": payload.data_kind,
                            })
                            coverage.append(
                                f"Selected and downloaded {best['provider_id']}:{best['dataset_id']} "
                                f"({validation.get('rows')} rows; SHA-256 {payload.content_sha256[:16]}...)."
                            )
                    except (datasets.DatasetSourceError, urllib.error.URLError, TimeoutError,
                            OSError, ValueError) as exc:
                        download_errors.append({
                            "provider_id": best["provider_id"],
                            "dataset_id": best["dataset_id"],
                            "error": f"{type(exc).__name__}: {exc}",
                        })
            coverage.append(
                f"Dataset provider search returned {len(decisions)} candidate decision(s) "
                f"({sum(1 for d in decisions if d['decision'] == 'accepted')} accepted, "
                f"{sum(1 for d in decisions if d['decision'] == 'rejected')} rejected); "
                f"downloads: {len(downloads)}, download errors: {len(download_errors)}."
            )
        except (project.PlanningBudgetExhausted, TimeoutError):
            raise
        except Exception as exc:
            searches.append({
                "method": "dataset_registry_search", "provider": "registered_dataset_providers",
                "query": query.question, "status": "unavailable", "retrieved_at": _utc_now(),
                "count": 0, "error": f"{type(exc).__name__}: {exc}",
            })
            notes.append(f"Dataset provider search failed: {type(exc).__name__}: {exc}")
    else:
        searches.append({
            "method": "dataset_registry_search", "provider": "registered_dataset_providers",
            "query": question, "status": "not_requested", "retrieved_at": now, "count": 0,
            "note": "Dataset discovery was not requested for this run.",
        })
        coverage.append("Dataset discovery was not requested; no external dataset candidate was evaluated.")

    evidence = []
    for item in downloads:
        evidence.append({
            "label": item["label"], "data_kind": item["data_kind"],
            "independent_validation": False,
            "independence_reason": "Downloaded public dataset; independence from the tested relationship is not established automatically.",
            "source_url": item["url"], "retrieved_at": item["retrieved_at"],
            "license": item["license"], "attribution": item["attribution"],
            "content_sha256": item["content_sha256"],
            "provenance": item["provenance"],
        })
    for item in papers:
        evidence.append({
            "label": f"Literature record: {item['title'][:140]}",
            "data_kind": "literature_metadata", "independent_validation": False,
            "access": item.get("access"), "source_url": item["url"],
            "retrieved_at": item["retrieved_at"],
            "provenance": item["provenance"],
            "note": "Paper metadata/abstract extraction is not independent experimental validation.",
        })
    for item in knowledge:
        evidence.append({
            "label": f"Curated knowledge record: {item['title'][:140]}",
            "data_kind": "curated_knowledge", "independent_validation": False,
            "source_url": item["source"].get("url"),
            "retrieved_at": item["provenance"].get("recorded_at") or now,
            "provenance": item["provenance"],
            "note": "Local catalogue record; not a new measurement or independent validation.",
        })
    missing = []
    if not downloads:
        missing.append("No accepted and structurally valid dataset was downloaded in this run.")
    if not papers:
        missing.append("No live literature metadata/full-text record was retrieved in this run.")
    coverage.extend([
        "Retrieval coverage is limited to the local curated catalogue and the explicitly requested external sources; it is not a systematic review.",
        "Downloaded datasets and literature metadata are not automatically independent experimental evidence.",
    ])
    return {
        "status": "complete",
        "research": {
            "searches": searches, "knowledge": knowledge, "concepts": concepts,
            "literature": papers, "datasets": decisions,
            "dataset_downloads": downloads, "dataset_download_errors": download_errors,
            "coverage_notes": coverage, "limitations": notes,
        },
        "evidence": evidence,
        "missing_evidence": missing,
    }


def _payload_for_investigation(context, download_item):
    for entry in context.get("dataset_payloads", []):
        if entry["download"].get("content_sha256") == download_item.get("content_sha256"):
            return entry
    registry = context.get("dataset_registry")
    candidate = download_item.get("candidate")
    if registry is None or not candidate:
        return None
    try:
        payload = registry.fetch(candidate, cache_dir=context.get("dataset_cache_dir"))
        validation = datasets.validate_payload(payload)
        if not validation.get("ok"):
            return None
        return {"download": download_item, "dataset": payload.dataset, "units": payload.units}
    except Exception:
        return None


def _computational_executor(task, context):
    store = context["store"]
    project_state = store.get_project(context["project_id"])
    field = project_state.get("field") or "general"
    question = project_state.get("question") or task["question"]
    research = _research_outcome(store, context["project_id"])
    downloads = (research.get("research") or {}).get("dataset_downloads") or []
    _check_deadline(context.get("deadline"))

    # Prefer an accepted real dataset when one was downloaded.
    if downloads:
        download_item = downloads[0]
        payload = _payload_for_investigation(context, download_item)
        if payload is not None:
            database = context.get("database")
            if database and database != ":memory:":
                try:
                    from phy_research import run_investigation, RuntimeBudgetExhausted, _json_safe
                except Exception as exc:  # pragma: no cover
                    raise
                dataset_provenance = {
                    "citation": f"{download_item.get('title')} — {download_item.get('attribution')}",
                    "url": download_item.get("url"),
                    "retrieved_at": download_item.get("retrieved_at"),
                    "license": download_item.get("license"),
                    "attribution": download_item.get("attribution"),
                    "data_kind": download_item.get("data_kind") or "catalogue",
                    "independent_validation": False,
                    "independence_reason": (
                        "A downloaded public dataset is not automatically independent of the tested "
                        "relationship; independence was not established by download."
                    ),
                    "source_label": (
                        f"{download_item.get('provider_id')} dataset ({download_item.get('data_kind')}); "
                        "not automatically independent validation"
                    ),
                    "raw_content_sha256": download_item.get("content_sha256"),
                    "provider_id": download_item.get("provider_id"),
                    "dataset_id": download_item.get("dataset_id"),
                    "dataset_key": f"{download_item.get('provider_id')}:{download_item.get('dataset_id')}",
                }
                try:
                    report = run_investigation(
                        task["question"], field, dataset=payload["dataset"], units=payload.get("units"),
                        database=database, memory=context.get("memory"),
                        seed=int(context.get("seed", 42)),
                        accept_err=float(context.get("accept_err", 0.02)),
                        progress=context.get("progress"),
                        dataset_provenance=dataset_provenance,
                        deadline=context.get("deadline"),
                    )
                except RuntimeBudgetExhausted as exc:
                    raise project.PlanningBudgetExhausted(str(exc)) from exc
                except Exception as exc:
                    comp = {
                        "kind": "data_investigation", "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}", "evidence": [],
                        "hypotheses": [],
                    }
                    return {
                        "status": "failed", "requested_status": "failed",
                        "computational": comp, "error": str(exc),
                        "missing_evidence": [f"Data investigation failed: {exc}"],
                        "limitations": ["The investigation pipeline did not produce a usable report."],
                    }
                compact = _compact_investigation(report)
                hypotheses = compact.get("hypotheses", [])
                provenance = compact.get("dataset", {}).get("provenance") or {}
                data_kind = compact.get("dataset", {}).get("data_kind") or "user_provided_unclassified"
                evidence = [{
                    "label": f"Dataset used for investigation {compact.get('id')}",
                    "data_kind": data_kind,
                    "independent_validation": bool(provenance.get("independent_validation") is True),
                    "source_url": provenance.get("url"),
                    "retrieved_at": provenance.get("retrieved_at"),
                    "provenance": provenance,
                    "note": "Downloaded dataset used by the existing discovery/investigation engine; independence is not established by download.",
                }]
                missing = []
                if compact.get("status") == "inconclusive":
                    missing = (compact.get("gap") or {}).get("missing_evidence", []) or [
                        "The investigation returned inconclusive; more informative or independent evidence is needed."
                    ]
                return {
                    "status": compact.get("status") or "inconclusive",
                    "computational": {
                        "kind": "data_investigation",
                        "status": compact.get("status"),
                        "investigation_id": compact.get("id"),
                        "investigation": compact,
                        "hypotheses": hypotheses,
                        "evidence": evidence,
                        "model_comparison_note": (
                            "Model comparison uses the existing formula-discovery engine and catalogue baselines. "
                            "Automated competing-hypothesis generation beyond these candidate fits is not implemented."
                        ),
                        "limitations": compact.get("limitations", []),
                    },
                    "investigation_id": compact.get("id"),
                    "hypotheses": hypotheses,
                    "evidence": evidence,
                    "missing_evidence": missing,
                }

    # Otherwise construct and analyse a reusable physical model.
    params_override = (task.get("parameters") or {}).get("model_parameters") or context.get("model_parameters")
    options = (task.get("parameters") or {}).get("options") or context.get("model_options") or {}
    build = models.build_from_hypothesis(
        " ".join([question, task["question"]]), field=field, parameters=params_override
    )
    if build["status"] == "constructed":
        model = build["model"]
        result = models.run_model_analysis(
            model, parameters=build["parameters"], options=options, deadline=context.get("deadline")
        )
        compact = _compact_model_result(result)
        model_status = compact.get("status")
        requested = None
        missing = []
        if model_status == "needs_information":
            requested = "blocked"
            missing = [f"Missing model information: {', '.join(compact.get('missing_parameters', []))}"]
        elif model_status in ("solver_failed", "model_error", "unsupported"):
            requested = "failed"
            missing = [f"Model execution did not complete: {compact.get('error', 'unsupported operation')}"]
        elif model_status != "analysis_complete":
            requested = "blocked"
            missing = ["The computational model did not produce a complete validated analysis."]
        if not compact.get("solver"):
            compact["solver"] = {"method": "none", "tolerances": {},
                                 "resolution": {"status": model_status}}
        computational = {
            "kind": "model_analysis",
            **compact,
            "hypotheses": [],
            "competing_model_candidates": [
                match["model_id"] for match in models.search_models(
                    " ".join([question, task["question"]]), field)[:3]
            ],
            "hypothesis_support_note": (
                "This task constructs and validates one reusable model component. It does not perform "
                "automated competing-hypothesis generation; candidate alternatives are listed but not fitted."
            ),
        }
        return {
            "status": model_status,
            "requested_status": requested,
            "computational": computational,
            "evidence": [compact.get("evidence", {})],
            "missing_evidence": missing,
            "limitations": compact.get("limitations", []),
            "assumptions": compact.get("assumptions", []),
        }
    if build["status"] == "needs_information":
        model_plan = {
            "kind": "model_planning", "status": "needs_information",
            "model_id": build.get("model_id"), "domain": build.get("domain"),
            "required_parameters": build.get("required_parameters", []),
            "parameters_supplied": build.get("supplied_parameters", {}),
            "missing_parameters": build.get("missing_parameters", []),
            "extracted_assignments": build.get("extracted_assignments", {}),
            "reason": build.get("reason"),
            "evidence": [],
            "limitations": [
                "Missing parameters were requested rather than invented.",
                "No independent dataset was available to run the investigation pipeline.",
            ],
        }
        return {
            "status": "needs_information", "requested_status": "blocked",
            "computational": model_plan,
            "evidence": [],
            "missing_evidence": [
                "Missing physical parameters for "
                f"{build.get('model_id')}: {', '.join(build.get('missing_parameters', []))}. "
                "Supply explicit values with their units and source."
            ],
            "limitations": model_plan["limitations"],
        }
    reason = build.get("reason") or "No reusable model matched and no accepted dataset was available."
    computational = {
        "kind": "unavailable", "status": "no_supported_model", "reason": reason,
        "evidence": [],
        "limitations": [
            "No executable model or dataset was constructed automatically; no numerical claim is made.",
            "The model library is intentionally small and does not cover every physics domain.",
        ],
    }
    return {
        "status": "no_supported_model", "requested_status": "blocked",
        "computational": computational, "evidence": [],
        "missing_evidence": [
            "No supported reusable model matched the question and no accepted dataset was available for an investigation.",
            reason,
        ],
        "limitations": computational["limitations"],
    }


def _model_for_simulation(store, project_id, project_state, task, context):
    computationals = [
        task_item for task_item in _find_task_outcomes(store, project_id, "computational")
        if (task_item.get("outcome") or {}).get("computational", {}).get("kind") == "model_analysis"
        and (task_item.get("outcome") or {}).get("computational", {}).get("model")
    ]
    if computationals:
        comp = computationals[-1]["outcome"]["computational"]
        try:
            model = models.PhysicalModel.from_dict(comp["model"])
            return model, dict(comp.get("parameters") or {}), comp
        except Exception:
            pass
    params_override = (task.get("parameters") or {}).get("model_parameters") or context.get("model_parameters")
    build = models.build_from_hypothesis(
        " ".join([project_state.get("question") or "", task["question"]]),
        field=project_state.get("field") or "general", parameters=params_override,
    )
    if build["status"] == "constructed":
        return build["model"], dict(build.get("parameters") or {}), None
    return None, {}, None


def _simulation_executor(task, context):
    store = context["store"]
    project_state = store.get_project(context["project_id"])
    field = project_state.get("field") or "general"
    _check_deadline(context.get("deadline"))
    model, params, comp = _model_for_simulation(store, context["project_id"], project_state, task, context)
    if model is None:
        result = {
            "kind": "model_simulation", "status": "needs_model", "evidence": {},
            "note": "No compiled model is available for simulation.",
            "limitations": ["Simulation was not run because no model could be constructed."],
        }
        return {
            "status": "needs_model", "requested_status": "blocked",
            "simulation": result, "evidence": [],
            "missing_evidence": [
                "A compiled computational model with explicit parameters is required before simulation can run."
            ],
        }
    task_parameters = task.get("parameters") or {}
    sweep = task_parameters.get("sweep") or context.get("simulation_sweep")
    base_options = dict(task_parameters.get("options") or context.get("model_options") or {})
    evidence = {
        "data_kind": "simulated", "computational_evidence": True,
        "independent_validation": False,
        "independence_reason": "Simulation output is computational evidence, not an independent measurement.",
    }
    try:
        if sweep:
            names = list(sweep)
            grids = [list(sweep[name]) for name in names]
            total = 1
            for values in grids:
                total *= max(1, len(values))
            max_evaluations = max(1, min(int(task_parameters.get(
                "max_evaluations", context.get("max_sweep_evaluations", 8))), 50))
            evaluations, failures = [], 0
            truncated = total > max_evaluations
            for index, combo in enumerate(itertools.product(*grids)):
                if index >= max_evaluations:
                    break
                _check_deadline(context.get("deadline"))
                run_params = dict(params)
                for name, value in zip(names, combo):
                    # map builder-style names to declared model parameter symbols where possible
                    symbol = name
                    if name not in model.quantities:
                        aliases = {"length": "length", "speed": "speed"}
                        symbol = aliases.get(name, name)
                    if symbol not in model.quantities:
                        failures += 1
                        evaluations.append({
                            "parameters": dict(zip(names, combo)),
                            "status": "model_error",
                            "error": f"Unknown parameter {name}",
                        })
                        continue
                    run_params[symbol] = float(value)
                analysis = models.run_model_analysis(
                    model, parameters=run_params, options=base_options, deadline=context.get("deadline")
                )
                compact = _compact_model_result(analysis)
                if compact.get("status") != "analysis_complete":
                    failures += 1
                evaluations.append({
                    "parameters": dict(zip(names, combo)),
                    "status": compact.get("status"),
                    "observables": compact.get("observables"),
                    "outputs": compact.get("outputs"),
                    "eigenvalues": compact.get("eigenvalues"),
                    "error": compact.get("error"),
                })
            if not evaluations:
                simulation_status = "solver_failed"
                checks = [{"name": "bounded_parameter_sweep", "status": "failed",
                           "detail": "No evaluation ran within the bound."}]
            elif failures == len(evaluations):
                simulation_status = "solver_failed"
                checks = [{"name": "bounded_parameter_sweep", "status": "failed",
                           "evaluations": len(evaluations), "failures": failures}]
            else:
                simulation_status = "sweep_complete"
                checks = [
                    {"name": "bounded_parameter_sweep", "status": "passed",
                     "evaluations": len(evaluations), "total_combinations": total,
                     "truncated": truncated, "failures": failures},
                    {"name": "finite_results",
                     "status": "passed" if failures == 0 else "warning",
                     "finite": failures == 0, "failures": failures},
                ]
            solver = {
                "method": "bounded_parameter_sweep", "bounds": sweep,
                "tolerances": {"max_evaluations": max_evaluations},
                "resolution": {"evaluations": len(evaluations), "total_combinations": total,
                               "truncated": truncated},
                "converged": simulation_status == "sweep_complete",
            }
            simulation = {
                "kind": "model_simulation", "scenario": "bounded_parameter_sweep",
                "model_id": model.model_id, "model": model.to_dict(), "parameters": params,
                "solver": solver, "validation": {"checks": checks},
                "evidence": evidence, "status": simulation_status,
                "sweep": {"bounds": sweep, "evaluations": evaluations[:20],
                          "evaluations_run": len(evaluations),
                          "total_combinations": total, "truncated": truncated,
                          "max_evaluations": max_evaluations},
                "limitations": [
                    "Parameter sweep is bounded and truncated when the grid exceeds max_evaluations.",
                    "Sweep results are simulated model outputs, not observations.",
                ],
            }
            requested = "failed" if failures == len(evaluations) else None
            if failures and failures < len(evaluations):
                requested = "inconclusive"
            return {
                "status": simulation_status, "requested_status": requested,
                "simulation": simulation, "evidence": [evidence],
                "missing_evidence": [] if not failures else [f"{failures} sweep evaluation(s) failed."],
                "limitations": simulation["limitations"],
            }
        # Alternate method/resolution robustness run
        analysis_type = (model.metadata or {}).get("analysis", "algebraic")
        options = dict(base_options)
        comp_solver = (comp or {}).get("solver") or {}
        comp_resolution = comp_solver.get("resolution") or {}
        if analysis_type == "ode":
            t_end = float(options.get("t_end", comp_resolution.get("t_end", 2.0)))
            original_method = comp_solver.get("method", "rk45")
            alt_method = "rk4" if original_method == "rk45" else "rk45"
            options.update({"t_end": t_end, "method": alt_method})
            if alt_method == "rk4":
                options["dt"] = t_end / 1000.0
            else:
                options.setdefault("rtol", 1e-6)
                options.setdefault("atol", 1e-9)
            scenario = f"alternate_solver_{alt_method}"
        elif analysis_type == "pde":
            pde_type = (model.metadata or {}).get("pde_type")
            if pde_type == "heat_1d":
                original_scheme = (model.metadata.get("solver_options") or {}).get("scheme", "implicit")
                alt_scheme = "explicit" if original_scheme == "implicit" else "implicit"
                options["scheme"] = alt_scheme
                scenario = f"alternate_scheme_{alt_scheme}"
            else:
                grid = int(comp_solver.get("grid_points", options.get("nx", 101)))
                options["nx"] = min(401, max(51, grid * 2 - 1))
                scenario = f"refined_grid_nx_{options['nx']}"
        elif analysis_type == "eigenvalue":
            grid = int(comp_solver.get("grid_points", options.get("n_points", 241)))
            options["n_points"] = min(1001, max(101, grid * 2 - 1))
            scenario = f"refined_grid_points_{options['n_points']}"
        elif analysis_type == "bvp":
            options["n"] = int(options.get("n", 200)) * 2
            scenario = f"refined_bvp_grid_{options['n']}"
        elif analysis_type == "algebraic":
            result_before = (comp or {})
            inputs = options.get("inputs") or result_before.get("inputs") or {}
            options["inputs"] = {k: v for k, v in inputs.items() if k not in params}
            options["sensitivity"] = True
            scenario = "algebraic_re_evaluation_with_sensitivity"
        else:
            scenario = "alternate_resolution"
        result = models.run_model_analysis(model, parameters=params, options=options, deadline=context.get("deadline"))
        compact = _compact_model_result(result)
        checks = list((compact.get("validation") or {}).get("checks", []) or [])
        if analysis_type == "algebraic":
            comparison_ok = True
            before_outputs = (comp or {}).get("outputs") or {}
            after_outputs = compact.get("outputs") or {}
            max_diff = 0.0
            for key in set(before_outputs) & set(after_outputs):
                try:
                    scale = max(abs(float(before_outputs[key])), 1e-12)
                    max_diff = max(max_diff, abs(float(after_outputs[key]) - float(before_outputs[key])) / scale)
                except (TypeError, ValueError):
                    pass
            comparison_ok = max_diff < 1e-9
            checks = [
                {"name": "reproducibility_same_inputs",
                 "status": "passed" if comparison_ok else "warning",
                 "max_relative_difference": max_diff},
                {"name": "local_sensitivity_recorded",
                 "status": "passed" if compact.get("sensitivity") or not params else "skipped",
                 "detail": "One-at-a-time local sensitivity of algebraic outputs."},
            ]
            compact["validation"] = {"checks": checks,
                                     "dimensional_consistency": (compact.get("compiled") or {}).get("dimension_consistency")}
            compact["solver"] = {
                "method": "algebraic_evaluation+sensitivity",
                "tolerances": {"inputs_recorded": True},
                "resolution": {"inputs": len(options.get("inputs") or {})},
                "converged": compact.get("status") == "analysis_complete",
            }
        elif compact.get("status") == "analysis_complete" and comp:
            # Compare final state with computational run for ODEs.
            before = ((comp.get("observables") or {}).get("final_state") or {})
            after = ((compact.get("observables") or {}).get("final_state") or {})
            diffs = []
            for key in set(before) & set(after):
                try:
                    scale = max(abs(float(before[key])), 1e-12)
                    diffs.append(abs(float(after[key]) - float(before[key])) / scale)
                except (TypeError, ValueError):
                    pass
            if diffs:
                max_diff = max(diffs)
                checks.append({
                    "name": "agrees_with_computational_run",
                    "status": "passed" if max_diff < 1e-3 else "warning",
                    "max_relative_difference": max_diff,
                })
                compact.setdefault("validation", {})["checks"] = checks
        if not checks and compact.get("status") == "analysis_complete":
            checks = [{"name": "alternate_execution_completed", "status": "passed"}]
            compact.setdefault("validation", {})["checks"] = checks
        compact["solver"] = {**(compact.get("solver") or {}), "scenario": scenario}
        simulation = {
            "kind": "model_simulation", "scenario": scenario,
            "model_id": model.model_id, "model": compact.get("model"),
            "parameters": params, "status": compact.get("status"),
            "solver": compact.get("solver"), "validation": compact.get("validation"),
            "observables": compact.get("observables"), "eigenvalues": compact.get("eigenvalues"),
            "outputs": compact.get("outputs"), "sensitivity": compact.get("sensitivity"),
            "evidence": evidence,
            "limitations": [
                "This is a numerical robustness or method-comparison run using the same physical model; it is not independent experimental evidence.",
                "Re-running a model with another numerical method does not constitute independent confirmation of the physical model.",
            ],
        }
        requested = None
        if compact.get("status") != "analysis_complete":
            requested = "failed" if compact.get("status") in ("solver_failed", "model_error", "unsupported") else "blocked"
        return {
            "status": compact.get("status"), "requested_status": requested,
            "simulation": simulation, "evidence": [evidence],
            "missing_evidence": [] if compact.get("status") == "analysis_complete" else [
                f"Simulation did not complete: {compact.get('error', compact.get('status'))}"
            ],
            "limitations": simulation["limitations"],
        }
    except (project.PlanningBudgetExhausted, TimeoutError):
        raise
    except (models.ModelError, ValueError, KeyError) as exc:
        result = {
            "kind": "model_simulation", "status": "model_error",
            "error": f"{type(exc).__name__}: {exc}", "evidence": evidence,
            "limitations": ["Simulation failed before producing a valid result."],
        }
        return {
            "status": "model_error", "requested_status": "failed",
            "simulation": result, "evidence": [evidence],
            "missing_evidence": [f"Simulation failed: {exc}"],
        }


def _experimental_executor(task, context):
    store = context["store"]
    project_state = store.get_project(context["project_id"])
    analysis = project_state.get("analysis") or {}
    field = project_state.get("field") or "general"
    question = project_state.get("question") or task["question"]
    evidence = []
    research = _research_outcome(store, context["project_id"])
    evidence.extend(research.get("evidence", []) or [])
    comp_items = _find_task_outcomes(store, context["project_id"], "computational")
    comp = (comp_items[-1].get("outcome") or {}).get("computational") if comp_items else {}
    if comp:
        evidence.extend(comp.get("evidence", []) or [])
        if comp.get("kind") == "data_investigation":
            # Include a compact copy of the dataset evidence already in comp evidence.
            pass
    sim_items = _find_task_outcomes(store, context["project_id"], "simulation")
    sim = (sim_items[-1].get("outcome") or {}).get("simulation") if sim_items else {}
    if sim:
        evidence.extend(sim.get("evidence", []) or [])
    for item in context.get("new_evidence", []) or []:
        if isinstance(item, dict):
            evidence.append(item)
    qualifying = [item for item in evidence if project.is_independent_experimental_evidence(item)]
    counts = {}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        key = item.get("data_kind") or "unknown"
        counts[key] = counts.get(key, 0) + 1
    required_measurements = []
    for item in analysis.get("measurable_quantities", []):
        required_measurements.append(
            f"{item.get('term')} ({item.get('symbol')}, unit {item.get('unit')}; origin: {item.get('origin')})"
        )
    if comp.get("kind") == "model_analysis":
        for name, quantity in ((comp.get("model") or {}).get("quantities") or {}).items():
            if isinstance(quantity, dict) and quantity.get("kind") == "variable":
                text = f"{name} ({quantity.get('meaning', '')}, unit {quantity.get('unit', 'unknown')})"
                if all(name not in existing for existing in required_measurements):
                    required_measurements.append(text)
    if not required_measurements:
        required_measurements = [
            "Measurable observables relevant to the question (not yet specified in the question analysis)."
        ]
    experiment_design = {
        "observables": required_measurements[:8],
        "conditions": "State the physical regime, assumptions and control variables explicitly.",
        "uncertainty": "Report per-observation uncertainties, calibration and systematic effects.",
        "independence": (
            "Measurements must be independent of the tested model and inputs; values derived from the same "
            "model or from derived catalogue quantities do not count as independent experimental evidence."
        ),
        "procedure": (
            "Identify or collect independent observed or published measurements of the listed observables under "
            "stated conditions, then compare against model predictions and alternative explanations."
        ),
        "status": "proposed_not_performed",
    }
    if qualifying:
        assessment = (
            "Independent observed/published experimental evidence meeting the declared independence and "
            "provenance criteria was provided. Source review is still required."
        )
        requested = None
    else:
        if any((item.get("data_kind") == "observed") for item in evidence if isinstance(item, dict)):
            assessment = (
                "Observed data were examined, but independence from the tested relationship was not established; "
                "downloaded observed data are not automatically independent experimental validation."
            )
        elif any((item.get("data_kind") == "simulated") or item.get("computational_evidence")
                 for item in evidence if isinstance(item, dict)):
            assessment = (
                "Only computational or simulated evidence is available. This cannot complete experimental validation."
            )
        elif any((item.get("data_kind") == "catalogue") for item in evidence if isinstance(item, dict)):
            assessment = (
                "Only catalogue data were examined, which are not independent experimental confirmation."
            )
        else:
            assessment = "No independent experimental evidence was identified in the retrieved records."
        requested = "blocked"
    missing = []
    if not qualifying:
        missing = [
            f"Independent observed or published measurement of {item.split(' (')[0]} with documented provenance and uncertainty."
            for item in required_measurements[:5]
        ]
        missing.append(
            "Explicit statement and provenance showing the evidence is independent of the tested model or derived quantities."
        )
    outcome = {
        "status": "complete" if qualifying else "evidence_missing",
        "requested_status": requested,
        "experimental": {
            "evaluated": True,
            "assessment": assessment,
            "required_measurements": required_measurements[:10],
            "experiment_design": experiment_design,
            "evidence_counts_by_class": counts,
            "qualifying_evidence_count": len(qualifying),
            "qualifying_evidence": qualifying[:5],
            "independence_requirements": {
                "allowed_data_kinds": ["observed", "published"],
                "requires_explicit_independent_validation_true": True,
                "requires_provenance_url_and_time": True,
                "simulation_or_model_derived_never_accepted": True,
                "catalogue_and_downloaded_data_not_automatically_independent": True,
            },
            "note": (
                "Completing computational or simulation tasks does not satisfy these experimental evidence criteria."
            ),
        },
        "evidence": evidence,
        "missing_evidence": missing,
    }
    return outcome


# ---------------------------------------------------------------------------
# Follow-up generation, report writing and integrated workflow entry points
# ---------------------------------------------------------------------------


def _follow_ups_from_report(report):
    follow_ups = []
    project_info = report.get("project", {})
    question = project_info.get("question", "")
    field = project_info.get("field", "general")
    tasks = report.get("tasks", [])

    def add(text, task_type, reason, priority=0.5):
        text = " ".join(str(text).split())
        if not text or any(item["question"] == text for item in follow_ups):
            return
        follow_ups.append({"question": text, "task_type": task_type,
                           "reason": reason, "field": field, "priority": priority,
                           "status": "proposed_not_started"})

    for task in tasks:
        outcome = task.get("outcome") or {}
        if task["status"] in ("blocked", "failed", "inconclusive"):
            if task["task_type"] == "experimental":
                exp = outcome.get("experimental") or {}
                measurements = exp.get("required_measurements") or []
                measurement_text = "; ".join(measurements[:3]) if measurements else "the model observables"
                add(
                    f"What independent observed or published measurements of {measurement_text} are required to test: {question}?",
                    "experimental", "Experimental task is blocked because independent experimental evidence was not established.",
                    priority=0.85,
                )
                add(
                    f"Which observational dataset or experiment can provide independent measurements for: {question}?",
                    "research", "A research task can look for independent observed or published evidence with provenance.",
                    priority=0.7,
                )
            elif task["task_type"] == "computational":
                comp = outcome.get("computational") or {}
                if comp.get("missing_parameters"):
                    add(
                        f"What documented values and units apply to the missing parameters ({', '.join(comp['missing_parameters'])}) for: {question}?",
                        "computational", "Computational model construction is blocked by missing parameters; values were not invented.",
                        priority=0.75,
                    )
                else:
                    add(
                        f"Which physical model or independent dataset can test: {question}?",
                        "research", f"Computational task did not complete: {comp.get('reason') or comp.get('error') or task['status']}.",
                        priority=0.7,
                    )
            elif task["task_type"] == "simulation":
                add(
                    f"Which validated model parameters and bounded parameter ranges should be used to simulate: {question}?",
                    "simulation", "Simulation task did not complete.",
                    priority=0.5,
                )
            elif task["task_type"] == "research":
                add(
                    f"How can literature and dataset coverage be expanded for: {question}?",
                    "research", "Research retrieval task did not complete or found no evidence.",
                    priority=0.5,
                )
    # Cap and sort by priority
    follow_ups.sort(key=lambda item: (-item["priority"], item["question"]))
    return follow_ups[:5]


def _evidence_summary(report):
    """Count evidence records once, even when referenced by several task outcomes."""
    summary = {}
    seen = set()
    for task in report.get("tasks", []):
        for item in (task.get("outcome") or {}).get("evidence", []) or []:
            if not isinstance(item, dict):
                continue
            provenance = item.get("provenance") if isinstance(item.get("provenance"), dict) else {}
            identity = (
                item.get("data_kind") or "unknown",
                item.get("source_url") or item.get("url") or provenance.get("url") or provenance.get("source_url"),
                item.get("content_sha256") or provenance.get("content_sha256"),
                item.get("label"),
            )
            if identity in seen:
                continue
            seen.add(identity)
            key = item.get("data_kind") or "unknown"
            entry = summary.setdefault(key, {"count": 0, "independent_validation_true": 0,
                                              "independent_validation_false": 0})
            entry["count"] += 1
            if item.get("independent_validation") is True:
                entry["independent_validation_true"] += 1
            else:
                entry["independent_validation_false"] += 1
    return summary


def write_project_reports(report, out_dir, repository=None):
    """Write Markdown/JSON project reports and any linked investigation reports."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    project_id = report["project"]["project_id"]
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", project_id) or "project"
    try:
        from phy_research import _json_safe, render_markdown, _write_visualization_files
        safe_report = _json_safe(report)
    except Exception:
        safe_report = json.loads(json.dumps(report, default=str))
        render_markdown = None
        _write_visualization_files = None
    md_path = out / f"project_{safe_id}.md"
    json_path = out / f"project_{safe_id}.json"
    md_path.write_text(project.render_project_markdown(safe_report), encoding="utf-8")
    investigation_outputs = []
    if repository is not None:
        seen = set()
        for task in report.get("tasks", []):
            investigation_id = task.get("investigation_id")
            if not investigation_id or investigation_id in seen:
                continue
            seen.add(investigation_id)
            inv_report = repository.get_investigation(investigation_id)
            if inv_report is None:
                continue
            if _write_visualization_files is not None:
                try:
                    _write_visualization_files(inv_report, out)
                except Exception:
                    pass
            safe_inv = re.sub(r"[^A-Za-z0-9_-]", "", investigation_id) or "investigation"
            inv_md = out / f"phy_research_{safe_inv}.md"
            inv_json = out / f"phy_research_{safe_inv}.json"
            if render_markdown is not None:
                inv_md.write_text(render_markdown(inv_report), encoding="utf-8")
            inv_json.write_text(json.dumps(inv_report, indent=2, sort_keys=True, default=str),
                                encoding="utf-8")
            investigation_outputs.append({
                "investigation_id": investigation_id, "markdown": str(inv_md), "json": str(inv_json),
            })
    report["outputs"] = {
        "markdown": str(md_path), "json": str(json_path),
        "investigation_reports": investigation_outputs,
    }
    json_path.write_text(json.dumps(safe_report, indent=2, sort_keys=True, allow_nan=False),
                         encoding="utf-8")
    return report["outputs"]


def run_question_workflow(question, field="general", database="phy_research.sqlite3",
                          out_dir=".", live_literature=False, discover_datasets=False,
                          dataset_registry=None, dataset_cache_dir=None, fetch_datasets=True,
                          max_tasks=10, runtime_seconds=120, max_papers=2, dataset_limit=3,
                          resume_project_id=None, analyses=None, progress=None, seed=42,
                          accept_err=0.02, memory=None, model_parameters=None,
                          model_options=None, simulation_sweep=None,
                          max_sweep_evaluations=8, new_evidence=None,
                          write_reports=True):
    """Run or resume the complete question-driven research workflow."""
    if not question and not resume_project_id:
        raise ValueError("A research question is required")
    from phy_research import ResearchRepository  # lazy import avoids circular import

    repository = ResearchRepository(database)
    graph = kg.KnowledgeGraph(repository)
    store = project.ProjectStore(repository)
    lit_engine = literature.LiteratureEngine(graph=graph)
    is_resume = bool(resume_project_id)
    if is_resume:
        existing = store.get_project(resume_project_id)
        if existing is None:
            raise ValueError(f"Research project not found: {resume_project_id}")
        project_id = resume_project_id
        question = existing["question"]
        field = existing["field"]
        reopened = store.reopen_blocked(project_id) if new_evidence else []
    else:
        analysis = project.analyze_question(question, field, repository=repository)
        metadata = {
            "config": {
                "live_literature": bool(live_literature), "discover_datasets": bool(discover_datasets),
                "max_papers": int(max_papers), "dataset_limit": int(dataset_limit),
                "seed": int(seed), "accept_err": float(accept_err),
            },
            "created_by": "run_question_workflow",
        }
        project_id, analysis, task_ids = store.plan_from_question(
            question, field, analysis=analysis, metadata=metadata
        )
        reopened = []
        store.add_event(project_id, None, "workflow_registered", {
            "task_types": list(task_ids), "analysis_testable": analysis.get("testable"),
        })
    kg.ingest_project(graph, store, project_id) if not is_resume else None

    # Ingest supplied literature analyses (e.g. from prior retrieval) into the graph.
    for analysis in analyses or []:
        try:
            kg.ingest_literature_analysis(graph, analysis)
        except Exception:
            pass

    context = {
        "repository": repository, "database": database if database != ":memory:" else None,
        "literature": lit_engine, "live_literature": bool(live_literature),
        "discover_datasets": bool(discover_datasets), "dataset_registry": dataset_registry,
        "dataset_cache_dir": dataset_cache_dir, "fetch_datasets": bool(fetch_datasets),
        "max_papers": int(max_papers), "dataset_limit": int(dataset_limit),
        "seed": int(seed), "accept_err": float(accept_err), "memory": memory,
        "progress": progress, "new_evidence": list(new_evidence or []),
        "model_parameters": model_parameters, "model_options": model_options,
        "simulation_sweep": simulation_sweep, "max_sweep_evaluations": int(max_sweep_evaluations),
        "project_id": project_id,
        # Shared mutable containers so payloads/decisions retrieved by the
        # research task are visible to later executors (each task gets a shallow
        # copy of the context).
        "dataset_payloads": [], "dataset_decisions": [],
    }
    executors = {
        "research": _research_executor,
        "computational": _computational_executor,
        "simulation": _simulation_executor,
        "experimental": _experimental_executor,
    }
    run_result = store.run_bounded(
        project_id, executors, max_tasks=max_tasks, runtime_seconds=runtime_seconds,
        context=context, progress=progress,
    )
    state = store.project_state(project_id)
    # Build a provisional report to derive follow-ups and evidence summary.
    provisional = store.build_report(project_id, extra_sections={
        "evidence_summary": _evidence_summary({"tasks": state.get("tasks", [])}),
    })
    follow_ups = _follow_ups_from_report(provisional)
    store.update_project_metadata(project_id, {"follow_up_questions": follow_ups,
                                               "last_execution": {
                                                   "stopped_reason": run_result["stopped_reason"],
                                                   "executed": [
                                                       {"task_id": item["task_id"], "status": item["status"]}
                                                       for item in run_result["executed"]
                                                   ],
                                                   "recovered_task_ids": run_result["recovered_task_ids"],
                                                   "reopened_task_ids": reopened,
                                                   "resumed": is_resume,
                                               }})
    try:
        kg.ingest_project(graph, store, project_id)
    except Exception:
        pass
    extra = {
        "execution_summary": {
            "stopped_reason": run_result["stopped_reason"],
            "executed": [
                {"task_id": item["task_id"], "status": item["status"],
                 "outcome_status": item.get("outcome_status"),
                 "failed_criteria": (item.get("completion") or {}).get("failed_criteria", [])}
                for item in run_result["executed"]
            ],
            "recovered_task_ids": run_result["recovered_task_ids"],
            "reopened_task_ids": reopened,
            "remaining_queued": run_result["remaining_queued"],
            "resumed": is_resume,
        },
        "evidence_summary": _evidence_summary(state),
        "tasks": state.get("tasks", []),
        "knowledge_graph_summary": graph.stats(),
        "literature_analyses": [
            {
                "title": analysis.get("paper", {}).get("title", analysis.get("title", "")),
                "url": analysis.get("paper", {}).get("url", analysis.get("url", "")),
                "access": analysis.get("access"),
                "claims_extracted": len(analysis.get("claims", [])),
            }
            for analysis in analyses or []
        ],
        "follow_up_questions": follow_ups,
    }
    final_report = store.build_report(project_id, extra_sections=extra)
    final_report["project"]["status"] = store.get_project(project_id)["status"]
    final_report["project"]["metadata"] = store.get_project(project_id)["metadata"]
    if write_reports:
        write_project_reports(final_report, out_dir, repository=repository)
    else:
        store.save_report(project_id, final_report)
    return final_report


def start_investigation_from_report(report, question_id=None, out_dir=".", database="phy_research.sqlite3",
                                    live_literature=False, discover_datasets=False, **kwargs):
    """Start the question workflow from a generated question in a discovery report."""
    questions = report.get("research_questions") or report.get("prioritised_opportunities") or []
    selected = None
    if question_id:
        for item in questions:
            if item.get("question_id") == question_id:
                selected = item
                break
    elif questions:
        selected = questions[0]
    if selected is None:
        raise ValueError("No generated question found in the discovery report")
    question_text = selected.get("question")
    field = selected.get("field") or report.get("domain", {}).get("field") or "general"
    return run_question_workflow(
        question_text, field=field, database=database, out_dir=out_dir,
        live_literature=live_literature, discover_datasets=discover_datasets, **kwargs,
    )
