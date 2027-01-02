"""Autonomous research gap discovery, contradiction analysis and question generation.

Given a physics domain or broad question, this module combines the persistent
knowledge graph, literature analyses, curated local knowledge and previous
project history to propose candidate research gaps, contradictions and
scientifically motivated questions. Every output is labelled as a candidate or
inference. The absence of a retrieved paper is never presented as evidence that
a topic is novel or unexplored.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

import phy_datasets as datasets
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
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "does", "what", "how", "which", "under", "between", "into", "have", "has",
        "been", "their", "there", "where", "when", "can", "could", "should",
    }
    return {word for word in words if word not in stop}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _make_id(prefix, *parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


class DiscoveryEngine:
    """Integrated scientific opportunity discovery over the local platform."""

    def __init__(self, repository, graph=None, project_store=None, literature_engine=None,
                 dataset_registry=None):
        self.repository = repository
        self.graph = graph or kg.KnowledgeGraph(repository)
        self.store = project_store or project.ProjectStore(repository)
        self.literature = literature_engine or literature.LiteratureEngine(graph=self.graph)
        self.dataset_registry = dataset_registry

    # -- graph helpers ----------------------------------------------------

    def seed_catalog(self, field=None):
        return kg.ingest_repository_knowledge(self.graph, self.repository, field=field)

    def _curated_claims(self, field=None):
        return self.repository.search("", field=field, limit=200)

    def _claim_records_from_graph(self, field=None):
        """Reconstruct pseudo paper analyses from automatically extracted graph claims."""
        nodes = self.graph.search_nodes("", node_type="claim", field=field, limit=500)
        by_paper: dict[str, dict] = {}
        for node in nodes:
            if node["verification_status"] != "automatically_extracted":
                continue
            incoming = self.graph.edges("claim", node["node_id"], rel_type="reports", direction="in", limit=5)
            texts = node["attributes"].get("assumptions", []) if isinstance(node["attributes"], dict) else []
            claim = {
                "text": node["attributes"].get("text") or node["label"],
                "assumptions": texts,
                "node_id": node["node_id"],
                "extraction_status": node["verification_status"],
                "topic_terms": node["attributes"].get("topic_terms", []),
            }
            paper_id = None
            for edge in incoming:
                if edge["src_type"] == "paper":
                    paper_id = edge["src_id"]
                    break
            if paper_id is None:
                paper_id = "paper:unknown"
            paper = self.graph.get_node("paper", paper_id) or {
                "node_id": paper_id, "label": "Unknown paper",
                "attributes": {},
            }
            record = by_paper.setdefault(paper_id, {
                "paper": {
                    "url": paper.get("attributes", {}).get("url", ""),
                    "title": paper.get("label", ""),
                    "node_id": paper_id,
                    "access": paper.get("attributes", {}).get("access", "unknown"),
                },
                "field": field, "claims": [], "methods": [], "assumptions": [],
                "uncertainties": [], "limitations": [],
            })
            record["claims"].append(claim)
        for paper_id, record in by_paper.items():
            for edge in self.graph.edges("paper", paper_id, direction="out", limit=100):
                target = self.graph.get_node(edge["dst_type"], edge["dst_id"])
                if not target:
                    continue
                text = (target.get("attributes") or {}).get("text") or target.get("label")
                if edge["rel_type"] == "uses_method":
                    record["methods"].append(text)
                elif edge["rel_type"] == "has_limited_applicability":
                    record["limitations"].append(text)
                elif edge["rel_type"] == "reports_uncertainty":
                    record["uncertainties"].append(text)
        return list(by_paper.values())

    # -- contradiction detection -----------------------------------------

    def detect_contradictions(self, field=None, analyses=None):
        """Identify candidate contradictions and preserve their unresolved status."""
        contradictions = []
        seen_pairs = set()

        def register(record):
            key = tuple(sorted([record.get("claim_a", {}).get("text", ""),
                                record.get("claim_b", {}).get("text", "")]))
            if key in seen_pairs:
                return
            seen_pairs.add(key)
            contradictions.append(record)
            self._persist_contradiction(record, field)

        # 1. Explicit contradicts edges already in the graph.
        for edge in self.graph.edges(rel_type="contradicts", limit=200):
            if edge["src_type"] != "claim" or edge["dst_type"] != "claim":
                continue
            if (edge.get("provenance") or {}).get("method") in ("rule_based_claim_comparison", "automatic_claim_comparison"):
                # Re-generated from claim content below; avoids duplicating a persisted screen.
                continue
            src = self.graph.get_node(edge["src_type"], edge["src_id"])
            dst = self.graph.get_node(edge["dst_type"], edge["dst_id"])
            if not src or not dst:
                continue
            if field and field not in ("all", "general"):
                fields = {src.get("field"), dst.get("field")}
                if field not in fields:
                    continue
            record = self._contradiction_record_from_claims(
                src, dst, edge.get("explanation", ""), edge.get("provenance", {}),
                explicit_edge=True,
            )
            if record:
                register(record)

        # 2. Candidate disagreements among automatically extracted claims.
        records = list(analyses or [])
        graph_records = self._claim_records_from_graph(field)
        existing_urls = {item.get("paper", {}).get("url") for item in records if item.get("paper")}
        graph_nodes = {item.get("paper", {}).get("node_id") for item in records if item.get("paper")}
        for item in graph_records:
            if item.get("paper", {}).get("url") not in existing_urls and \
                    item.get("paper", {}).get("node_id") not in graph_nodes:
                records.append(item)
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                first, second = records[i], records[j]
                node_first = first.get("paper", {}).get("node_id")
                node_second = second.get("paper", {}).get("node_id")
                if node_first and node_first == node_second:
                    continue
                if first.get("paper", {}).get("url") and \
                        first.get("paper", {}).get("url") == second.get("paper", {}).get("url"):
                    continue
                comparisons = self.literature.compare_analyses(first, second)
                for comparison in comparisons:
                    text_a = comparison["claim_a"]["text"]
                    text_b = comparison["claim_b"]["text"]
                    node_a = self._find_claim_node(first, text_a)
                    node_b = self._find_claim_node(second, text_b)
                    record = self._structured_contradiction(
                        comparison, node_a, node_b, first, second, field,
                    )
                    register(record)
        return contradictions

    def _find_claim_node(self, record, text):
        for claim in record.get("claims", []):
            if claim.get("text") == text and claim.get("node_id"):
                return claim["node_id"]
        ingestion = record.get("graph_ingestion") if isinstance(record.get("graph_ingestion"), dict) else {}
        claim_ids = ingestion.get("claim_ids") or []
        for index, claim in enumerate(record.get("claims", [])):
            if claim.get("text") == text and index < len(claim_ids):
                return claim_ids[index]
        return None

    def _contradiction_record_from_claims(self, src, dst, explanation, provenance, explicit_edge=False):
        assumptions_a = (src.get("attributes") or {}).get("assumptions", [])
        assumptions_b = (dst.get("attributes") or {}).get("assumptions", [])
        if isinstance(assumptions_a, str):
            assumptions_a = [assumptions_a]
        if isinstance(assumptions_b, str):
            assumptions_b = [assumptions_b]
        regimes_a = (src.get("attributes") or {}).get("conditions") or ""
        regimes_b = (dst.get("attributes") or {}).get("conditions") or ""
        if assumptions_a and assumptions_b and set(map(str, assumptions_a)) != set(map(str, assumptions_b)):
            assessment = "apparent_possible_difference"
            interpretation = "Stored assumptions differ; the disagreement may be apparent rather than genuine."
        elif regimes_a and regimes_b and regimes_a != regimes_b:
            assessment = "apparent_possible_regime_difference"
            interpretation = "Stored applicability conditions differ; resolve whether the claims apply to different regimes."
        else:
            assessment = "unresolved_may_be_genuine_or_apparent"
            interpretation = "Available records do not settle whether the disagreement is genuine."
        return {
            "contradiction_id": _make_id("contradiction", src["node_id"], dst["node_id"]),
            "status": "unresolved",
            "assessment": assessment,
            "interpretation": interpretation,
            "explanation": explanation or "Explicit contradiction edge recorded in the knowledge graph.",
            "claim_a": {"node_id": src["node_id"], "text": src.get("label", ""),
                        "source": (src.get("attributes") or {}).get("url", ""),
                        "title": (src.get("attributes") or {}).get("title", src.get("label", ""))},
            "claim_b": {"node_id": dst["node_id"], "text": dst.get("label", ""),
                        "source": (dst.get("attributes") or {}).get("url", ""),
                        "title": (dst.get("attributes") or {}).get("title", dst.get("label", ""))},
            "sources": [provenance],
            "assumptions_a": assumptions_a, "assumptions_b": assumptions_b,
            "regimes_a": regimes_a, "regimes_b": regimes_b,
            "methods_a": [], "methods_b": [],
            "uncertainties_a": [], "uncertainties_b": [],
            "needed_observation": "A direct measurement or derivation in a common stated regime comparing the conflicting claims.",
            "requires_human_review": True,
            "verification_status": "inferred",
            "persisted_from": "explicit_graph_edge" if explicit_edge else "inferred_pair",
        }

    def _structured_contradiction(self, comparison, node_a, node_b, first, second, field):
        record = {
            "contradiction_id": _make_id("contradiction", comparison["claim_a"]["text"],
                                          comparison["claim_b"]["text"]),
            "status": "unresolved",
            "assessment": comparison["assessment"],
            "interpretation": comparison["explanation"],
            "claim_a": {**comparison["claim_a"], "node_id": node_a},
            "claim_b": {**comparison["claim_b"], "node_id": node_b},
            "sources": [{
                "source": comparison["claim_a"].get("source", ""),
                "title": comparison["claim_a"].get("title", ""),
                "method": "rule_based_text_extraction",
                "extraction_status": "automatically_extracted",
            }, {
                "source": comparison["claim_b"].get("source", ""),
                "title": comparison["claim_b"].get("title", ""),
                "method": "rule_based_text_extraction",
                "extraction_status": "automatically_extracted",
            }],
            "assumptions_a": comparison.get("assumptions_a", []),
            "assumptions_b": comparison.get("assumptions_b", []),
            "regimes_a": comparison.get("limitations_a", []),
            "regimes_b": comparison.get("limitations_b", []),
            "methods_a": comparison.get("methods_a", []),
            "methods_b": comparison.get("methods_b", []),
            "uncertainties_a": comparison.get("uncertainties_a", []),
            "uncertainties_b": comparison.get("uncertainties_b", []),
            "needed_observation": comparison.get("needed_observation", ""),
            "requires_human_review": True,
            "shared_topic_terms": comparison.get("shared_topic_terms", []),
            "verification_status": "inferred",
            "persisted_from": "automatic_claim_comparison",
        }
        if record["assumptions_a"] and record["assumptions_b"] and record["assumptions_a"] != record["assumptions_b"]:
            record["assessment"] = "apparent_possible_difference"
            record["interpretation"] += " Stored assumptions differ between the two sentences/papers."
        return record

    def _persist_contradiction(self, record, field=None):
        node_id = record["contradiction_id"]
        provenance = {
            "source": "phy_discover contradiction screen",
            "method": "automatic_claim_comparison" if record.get("persisted_from") != "explicit_graph_edge" else "explicit_graph_edge",
            "sources": record.get("sources", []),
            "recorded_at": _utc_now(),
        }
        self.graph.add_node(
            "contradiction", node_id,
            f"Candidate contradiction: {record['claim_a']['text'][:80]}",
            field=field, attributes={
                "status": record["status"], "assessment": record["assessment"],
                "interpretation": record["interpretation"],
                "needed_observation": record.get("needed_observation", ""),
                "requires_human_review": True,
            },
            verification_status="inferred", confidence=0.35, provenance=provenance,
        )
        claim_a, claim_b = record["claim_a"].get("node_id"), record["claim_b"].get("node_id")
        for claim_id, text, source, title in (
            (claim_a, record["claim_a"]["text"], record["claim_a"].get("source", ""), record["claim_a"].get("title", "")),
            (claim_b, record["claim_b"]["text"], record["claim_b"].get("source", ""), record["claim_b"].get("title", "")),
        ):
            if not claim_id:
                claim_id = _make_id("claim", text)
            if not self.graph.node_exists("claim", claim_id):
                self.graph.add_node(
                    "claim", claim_id, text[:180], field=field,
                    attributes={"text": text, "url": source, "title": title,
                                "extraction_status": "automatically_extracted"},
                    verification_status="automatically_extracted", confidence=0.35,
                    provenance={"source": source or title or "contradiction screen",
                                "source_url": source, "method": "claim_record_import"},
                )
        if claim_a and claim_b and self.graph.node_exists("claim", claim_a) and self.graph.node_exists("claim", claim_b):
            edge_provenance = {
                "source": "phy_discover contradiction screen",
                "source_url": record["claim_a"].get("source", ""),
                "method": "rule_based_claim_comparison",
                "snippet": record["interpretation"][:500],
                "extraction_status": "automatically_extracted",
            }
            self.graph.add_edge(
                "claim", claim_a, "contradicts", "claim", claim_b, edge_provenance,
                record["interpretation"][:800], confidence=0.3,
                verification_status="automatically_extracted" if record.get("persisted_from") != "explicit_graph_edge" else "inferred",
            )
            for claim_id in (claim_a, claim_b):
                self.graph.add_edge(
                    "contradiction", node_id, "derived_from", "claim", claim_id, provenance,
                    "Candidate contradiction is derived from these conflicting claims; unresolved and requires review.",
                    confidence=0.35, verification_status="inferred",
                )

    # -- gap discovery ----------------------------------------------------

    def identify_gaps(self, field=None, contradictions=None, analyses=None, live_retrieval_info=None,
                      previous_projects=None, dataset_probe=None):
        """Identify candidate research gaps with explicit retrieval caveats."""
        contradictions = contradictions if contradictions is not None else self.detect_contradictions(
            field=field, analyses=analyses)
        gaps = []
        coverage_note = {
            "field": field,
            "local_catalog_claims_checked": len(self._curated_claims(field)),
            "literature_records_checked": len(analyses or []),
            "note": (
                "Gaps are derived from this installation's retrieved records. Absence of a paper, "
                "dataset or claim here is NOT evidence that the topic is unexplored in the literature."
            ),
            "is_novelty_claim": False,
        }
        if live_retrieval_info:
            coverage_note["retrieval"] = live_retrieval_info

        # A. Conflicting findings
        for item in contradictions:
            gaps.append({
                "gap_id": _make_id("gap", "conflict", item["contradiction_id"]),
                "kind": "conflicting_findings",
                "title": "Possible disagreement between reported claims",
                "field": field,
                "description": item.get("interpretation", ""),
                "supporting_literature": [
                    {"title": src.get("title", ""), "url": src.get("source", ""),
                     "extraction_status": src.get("extraction_status", "automatically_extracted")}
                    for src in item.get("sources", [])
                ],
                "relevant_theories": [field or "general physics"],
                "existing_evidence": [
                    {"claim": item["claim_a"].get("text"), "node_id": item["claim_a"].get("node_id")},
                    {"claim": item["claim_b"].get("text"), "node_id": item["claim_b"].get("node_id")},
                ],
                "why_it_matters": "If genuine, the disagreement identifies where current models or measurements give incompatible answers; if apparent, it identifies the role of assumptions or regimes.",
                "what_is_unknown": "Whether the conflicting claims differ because of different assumptions, regimes, methods or uncertainty levels, or because of a genuine scientific disagreement.",
                "what_research_could_investigate": "Compare assumptions, regimes, methods and uncertainties at the original sources, then test both claims in a common stated regime with comparable measurements or a consistent derivation.",
                "computationally_testable": self._computational_testability(field, item.get("shared_topic_terms", [])),
                "observational_data_needed": [item.get("needed_observation", "Common-regime observations comparing both claims.")],
                "gap_status": "candidate_gap_from_retrieved_literature",
                "verification_status": "unverified_candidate",
                "may_be_retrieval_artifact": False,
                "retrieval_artifact_note": "Based on an explicit candidate disagreement between retrieved sentences; false positives from automatic extraction are possible.",
                "related_contradiction_id": item["contradiction_id"],
                "is_novelty_claim": False,
            })

        # B. Unresolved model limitations and missing measurements from curated claims
        claims = self._curated_claims(field)
        for claim in claims[:10]:
            variables = claim.get("variables", {})
            variable_list = [
                f"{symbol} ({info.get('meaning', '')}, {info.get('unit', 'unit unknown')})"
                for symbol, info in variables.items()
            ]
            conditions = claim.get("conditions", "")
            common = {
                "field": claim.get("field"),
                "supporting_literature": [{
                    "title": claim.get("source", {}).get("title", ""),
                    "url": claim.get("source", {}).get("url", ""),
                    "extraction_status": "curated_catalog_record",
                }],
                "relevant_theories": [claim.get("field", "general physics"), claim.get("title", "")],
                "existing_evidence": [{
                    "equation": claim.get("equation", ""),
                    "assumptions": claim.get("assumptions", []),
                    "review_status": claim.get("review_status"),
                }],
                "computationally_testable": self._computational_testability(claim.get("title", ""), [claim.get("title", "")]),
                "verification_status": "unverified_candidate",
                "may_be_retrieval_artifact": True,
                "retrieval_artifact_note": (
                    "This gap is inferred from applicability limits or missing links in the local catalogue. "
                    "It does not assert that no study exists elsewhere."
                ),
                "is_novelty_claim": False,
            }
            if conditions:
                gaps.append({
                    **common,
                    "gap_id": _make_id("gap", "limitation", claim["id"]),
                    "kind": "unresolved_model_limitation",
                    "title": f"Limited applicability of: {claim['title']}",
                    "description": (
                        f"The curated record states applicability conditions: {conditions} "
                        "The local records do not include an independent test of behaviour outside these conditions."
                    ),
                    "why_it_matters": "Knowing where a standard relation stops applying prevents misapplication and may reveal omitted physics.",
                    "what_is_unknown": (
                        "How the relation behaves outside its stated conditions, and whether deviations are due to "
                        "measurement effects, omitted variables or model inadequacy."
                    ),
                    "what_research_could_investigate": (
                        f"Test {claim['title']} on independent data spanning the boundaries of: {conditions}"
                    ),
                    "observational_data_needed": [
                        f"Independent measurements of {', '.join(variable_list)} with documented conditions and uncertainties."
                    ],
                })
            gaps.append({
                **common,
                "gap_id": _make_id("gap", "measurement", claim["id"]),
                "kind": "missing_measurement",
                "title": f"Required independent observations for: {claim['title']}",
                "description": (
                    f"Testing {claim['title']} ({claim.get('equation', '')}) independently requires measurements of "
                    f"{', '.join(variable_list)} with known provenance and uncertainties. "
                    "The local records do not currently link this claim to an independent experimental dataset."
                ),
                "why_it_matters": "Without independent measurements with documented conditions and uncertainties, the relation cannot be empirically confirmed or bounded.",
                "what_is_unknown": "Values of the listed quantities in the relevant physical regime, their uncertainties, and whether the relation holds without circular derivation.",
                "what_research_could_investigate": (
                    f"Collect or locate independent observational data for {', '.join(variable_list)}."
                ),
                "observational_data_needed": variable_list,
            })

        # C. Unexplained observations / competing explanations from previous investigations
        for project_state in previous_projects or []:
            tasks = project_state.get("tasks", []) if isinstance(project_state, dict) else []
            for task in tasks:
                outcome = task.get("outcome") or {}
                comp = outcome.get("computational") or {}
                report = comp.get("investigation") if isinstance(comp.get("investigation"), dict) else {}
                gap_info = report.get("gap") if isinstance(report.get("gap"), dict) else {}
                status = gap_info.get("status")
                if status in ("candidate_model_discrepancy", "known_model_mismatch_requires_investigation"):
                    kind = "unexplained_observation" if status == "candidate_model_discrepancy" else "competing_explanations"
                    gaps.append({
                        "gap_id": _make_id("gap", project_state.get("project_id"), task.get("task_id"), status),
                        "kind": kind,
                        "title": "Model-data discrepancy from a previous investigation",
                        "field": project_state.get("field"),
                        "description": gap_info.get("summary", ""),
                        "supporting_literature": [{
                            "title": "Previous phy_discover investigation",
                            "url": report.get("dataset", {}).get("provenance", {}).get("url", ""),
                            "extraction_status": "previous_project_report",
                        }],
                        "relevant_theories": report.get("background", [])[:3] if isinstance(report.get("background"), list) else [],
                        "existing_evidence": gap_info.get("evidence", []),
                        "why_it_matters": gap_info.get("why_it_matters", ""),
                        "what_is_unknown": "Whether the discrepancy persists under independent replication and controlled conditions.",
                        "what_research_could_investigate": gap_info.get("testable_question", "Replicate the discrepancy with independent data and controls."),
                        "computationally_testable": self._computational_testability(gap_info.get("testable_question", ""), []),
                        "observational_data_needed": gap_info.get("missing_evidence", []),
                        "gap_status": status,
                        "verification_status": "unverified_candidate",
                        "may_be_retrieval_artifact": False,
                        "retrieval_artifact_note": "Derived from a saved investigation report; the original evidence and limitations still apply.",
                        "related_project_id": project_state.get("project_id"),
                        "related_investigation_id": report.get("id"),
                        "is_novelty_claim": False,
                    })

        # D. Internal coverage gaps from curated claims lacking graph tests
        if not gaps and claims:
            for claim in claims[:5]:
                gaps.append({
                    "gap_id": _make_id("gap", "coverage", claim["id"]),
                    "kind": "poorly_investigated_relationship",
                    "title": f"Limited local evidence linkage for: {claim['title']}",
                    "field": claim.get("field"),
                    "description": (
                        f"The local knowledge graph contains the curated relation {claim['equation']} but no linked "
                        "dataset, experiment or investigation testing it under its stated conditions."
                    ),
                    "supporting_literature": [{
                        "title": claim.get("source", {}).get("title", ""),
                        "url": claim.get("source", {}).get("url", ""),
                    }],
                    "relevant_theories": [claim.get("field", "general physics")],
                    "existing_evidence": [{"equation": claim.get("equation", ""), "conditions": claim.get("conditions", "")}],
                    "why_it_matters": "Linking established relations to independent evidence can expose limits and regime dependence.",
                    "what_is_unknown": "Whether independent measurements support the relation within its stated conditions.",
                    "what_research_could_investigate": f"Identify and analyse independent observational data for {claim['title']}.",
                    "computationally_testable": self._computational_testability(claim.get("title", ""), []),
                    "observational_data_needed": [
                        f"Measurements of {', '.join(claim.get('variables', {}).keys())}."
                    ],
                    "gap_status": "internal_coverage_gap_only",
                    "verification_status": "unverified_candidate",
                    "may_be_retrieval_artifact": True,
                    "retrieval_artifact_note": "This reflects only missing links in this local installation, not absence of prior research.",
                    "is_novelty_claim": False,
                })

        unique = []
        seen = set()
        for gap in gaps:
            if gap["gap_id"] in seen:
                continue
            seen.add(gap["gap_id"])
            unique.append(gap)
        return {"gaps": unique[:24], "coverage": coverage_note}

    def _computational_testability(self, text, topic_terms):
        query = " ".join([str(text or ""), " ".join(topic_terms or [])])
        matches = models.search_models(query)
        if not matches:
            return {
                "level": "unknown",
                "basis": "No reusable model component with a complete mathematical formulation matches this topic in the library.",
                "model_candidates": [],
            }
        best = matches[0]
        return {
            "level": "possible_with_model_library" if best["match_score"] >= 2 else "partial",
            "basis": "Keyword match to reusable model components is a screening hint, not proof that the model applies.",
            "model_candidates": [item["model_id"] for item in matches[:3]],
            "required_parameters": best["required_parameters"],
        }

    # -- question generation ---------------------------------------------

    def generate_questions(self, gaps, field=None, existing_questions=None):
        """Generate specific, structured research questions from gaps without duplicates."""
        existing_tokens = []
        for item in existing_questions or []:
            text = item.get("question") if isinstance(item, dict) else str(item)
            existing_tokens.append((text, _token_set(text)))
        generated = []
        duplicates_avoided = []
        for gap in gaps:
            kind = gap["kind"]
            if kind == "conflicting_findings":
                a = gap["existing_evidence"][0].get("claim", "") if gap.get("existing_evidence") else ""
                b = gap["existing_evidence"][1].get("claim", "") if len(gap.get("existing_evidence", [])) > 1 else ""
                question = (
                    "Do the reported claims \"{}\" and \"{}\" reflect different assumptions or regimes, "
                    "or a genuine disagreement that a common-regime measurement would resolve?"
                ).format(a[:140], b[:140])
                objectives = [
                    "Retrieve and check the original sources and their assumptions, regimes, methods and uncertainties.",
                    "Design or locate a comparable-regime test that distinguishes the two claims.",
                ]
                hypotheses = [
                    "H1: The claims differ because of different assumptions, regimes or measurement methods (apparent disagreement).",
                    "H2: The claims remain inconsistent under a common stated regime and comparable uncertainties (candidate genuine disagreement).",
                ]
                difficulty = {"level": "medium_to_high", "reason": "Requires source review and a common-regime comparison of methods and uncertainties."}
                motivation = gap.get("why_it_matters", "")
            elif kind in ("unresolved_model_limitation", "missing_measurement", "poorly_investigated_relationship"):
                title = gap["title"].split(": ", 1)[-1]
                variables = gap.get("observational_data_needed", [])
                var_text = "; ".join(variables[:2]) if variables else "the stated variables"
                question = (
                    "For {}, what independent observations of {} determine whether the relation holds "
                    "under the stated conditions, and where does it deviate?"
                ).format(title, var_text[:240])
                objectives = [
                    "Retrieve the established relation, its assumptions and applicability conditions.",
                    "Identify independent data with provenance and uncertainties covering the stated conditions.",
                    "Compare the established relation with competing model variants on held-out evidence.",
                ]
                hypotheses = [
                    "H1: The established relation holds within its stated applicability conditions.",
                    "H2: Systematic deviations appear when a condition is relaxed or an omitted variable changes.",
                ]
                difficulty = {"level": "medium", "reason": "Depends on availability of independent data covering the stated conditions."}
                motivation = gap.get("why_it_matters", "")
            elif kind in ("unexplained_observation", "competing_explanations"):
                question = (
                    "Does the previously reported discrepancy ({}) persist with independent evidence, and which "
                    "competing explanation is supported by a controlled test?"
                ).format(gap.get("gap_status", "model-data discrepancy"))
                objectives = [
                    "Re-examine the earlier dataset, assumptions and validation split.",
                    "Test the discrepancy on independent data and compare with the established model.",
                ]
                hypotheses = [
                    "H1: The earlier discrepancy is an artefact of the dataset, split, autocorrelation or model scope.",
                    "H2: The discrepancy persists independently and indicates an omitted effect or limitation.",
                ]
                difficulty = {"level": "high", "reason": "Requires independent replication with documented uncertainties and controls."}
                motivation = gap.get("why_it_matters", "")
            else:
                question = f"What evidence resolves the identified uncertainty: {gap.get('description', '')[:240]}?"
                objectives = ["Retrieve source evidence and test the identified uncertainty."]
                hypotheses = ["H1: Existing evidence resolves the uncertainty.", "H2: New evidence is required."]
                difficulty = {"level": "unknown", "reason": "Gap type does not have a specialised template."}
                motivation = gap.get("why_it_matters", "")

            tokens = _token_set(question + " " + gap.get("title", ""))
            duplicate = False
            for prior_text, prior_tokens in existing_tokens:
                if _jaccard(tokens, prior_tokens) >= 0.72:
                    duplicates_avoided.append({
                        "question": question, "duplicate_of": prior_text,
                        "similarity": round(_jaccard(tokens, prior_tokens), 3),
                    })
                    duplicate = True
                    break
            if duplicate:
                continue
            required_datasets = []
            for requirement in gap.get("observational_data_needed", []):
                required_datasets.append({
                    "description": str(requirement),
                    "availability": "not_probed",
                    "note": "Dataset availability was not checked against live providers in this step.",
                })
            question_record = {
                "question_id": _make_id("question", field, question),
                "question": question,
                "field": field or gap.get("field") or "general",
                "source_gap_id": gap["gap_id"],
                "gap_kind": kind,
                "scientific_motivation": motivation,
                "relevant_physics": {
                    "field": field or gap.get("field"),
                    "theories": gap.get("relevant_theories", []),
                    "equations": [ev.get("equation") for ev in gap.get("existing_evidence", []) if ev.get("equation")],
                },
                "existing_literature": gap.get("supporting_literature", []),
                "research_objectives": objectives,
                "testability_assessment": {
                    **gap.get("computationally_testable", {"level": "unknown", "basis": ""}),
                    "independent_data_required": True,
                    "testable_as_stated": bool(question.strip()),
                },
                "required_datasets": required_datasets,
                "potential_hypotheses": hypotheses,
                "expected_difficulty": difficulty,
                "important_limitations": [
                    gap.get("retrieval_artifact_note", ""),
                    "This question is generated from current retrieved records; it is not a claim of novelty or an unexplored field.",
                ],
                "verification_status": "unverified_candidate",
                "is_novelty_claim": False,
                "created_at": _utc_now(),
            }
            generated.append(question_record)
            existing_tokens.append((question, tokens))
        return {"questions": generated, "duplicates_avoided": duplicates_avoided}

    # -- prioritisation ---------------------------------------------------

    def prioritize_questions(self, questions, dataset_probe_results=None):
        """Rank questions with transparent heuristic factors and explanations.

        The resulting number is only a relative ordering aid for this candidate
        set. It is not an objective measure of scientific importance.
        """
        dataset_probe_results = dataset_probe_results or {}
        priority_items = []
        for question in questions:
            qid = question["question_id"]
            probe = dataset_probe_results.get(qid, {})
            sources = question.get("existing_literature", [])
            source_count = len([s for s in sources if s.get("url") or s.get("title")])
            gap_kind = question.get("gap_kind", "")
            testability = question.get("testability_assessment", {})
            possible_models = testability.get("model_candidates", []) or []
            fields = _token_set(" ".join([question.get("field", ""), question.get("question", "")]))
            catalog_claims = self._curated_claims(question.get("field"))
            local_matches = 0
            for claim in catalog_claims:
                if _jaccard(fields, _token_set(claim.get("title", "") + " " + claim.get("equation", ""))) >= 0.1:
                    local_matches += 1
            relevance = min(1.0, 0.35 + 0.12 * min(local_matches, 3) + (0.1 if question.get("field") else 0.0))
            if gap_kind == "conflicting_findings":
                unresolved = min(1.0, 0.55 + 0.1 * min(source_count, 3))
            elif gap_kind in ("unresolved_model_limitation", "missing_measurement"):
                unresolved = 0.5 + (0.05 if source_count else 0.0)
            elif gap_kind in ("unexplained_observation", "competing_explanations"):
                unresolved = 0.7
            else:
                unresolved = 0.35
            if probe.get("accepted", 0) > 0:
                dataset_availability = min(1.0, 0.6 + 0.1 * min(probe.get("accepted", 0), 3))
                dataset_basis = f"{probe.get('accepted', 0)} accepted candidate(s) from provider search; relevance is heuristic and structural validation is still required."
            elif probe.get("searched"):
                dataset_availability = 0.25
                dataset_basis = "Providers were searched but no accepted candidate matched; independent data may still exist elsewhere."
            else:
                dataset_availability = 0.35
                dataset_basis = "Dataset availability was not probed in this run; registered providers do not cover all physics domains."
            if possible_models:
                computational = 0.55 if testability.get("level") == "possible_with_model_library" else 0.35
                computational_basis = "Matched reusable model components: " + ", ".join(possible_models[:3]) + "; parameter completeness not assumed."
            else:
                computational = 0.25
                computational_basis = "No reusable model component matched automatically; a custom model may still be feasible."
            falsifiability = 0.65 if question.get("potential_hypotheses") else 0.3
            if gap_kind == "conflicting_findings":
                falsifiability = 0.75
            usefulness = 0.45
            if gap_kind in ("unresolved_model_limitation", "missing_measurement"):
                usefulness = 0.55
            elif gap_kind in ("unexplained_observation", "competing_explanations"):
                usefulness = 0.6
            elif gap_kind == "conflicting_findings":
                usefulness = 0.58
            knowledge_uncertainty = unresolved
            difficulty_level = question.get("expected_difficulty", {}).get("level", "unknown")
            cost_complexity = {
                "low": 0.8, "medium": 0.55, "medium_to_high": 0.35, "high": 0.25,
            }.get(difficulty_level, 0.4)
            speculation_penalty = 0.0
            if gap_kind == "poorly_investigated_relationship" or gap_kind == "cross_domain_method_transfer":
                speculation_penalty += 0.15
            if any("internal_coverage_gap" in str(item) for item in question.get("important_limitations", [])):
                speculation_penalty += 0.1
            if not question.get("existing_literature"):
                speculation_penalty += 0.15
            factors = {
                "scientific_relevance": round(relevance, 3),
                "unresolved_problem_evidence": round(unresolved, 3),
                "dataset_availability": round(dataset_availability, 3),
                "computational_feasibility": round(computational, 3),
                "falsifiability": round(falsifiability, 3),
                "potential_scientific_usefulness": round(usefulness, 3),
                "knowledge_uncertainty": round(knowledge_uncertainty, 3),
                "cost_complexity_feasibility": round(cost_complexity, 3),
            }
            weights = {
                "scientific_relevance": 0.15, "unresolved_problem_evidence": 0.2,
                "dataset_availability": 0.1, "computational_feasibility": 0.1,
                "falsifiability": 0.15, "potential_scientific_usefulness": 0.1,
                "knowledge_uncertainty": 0.1, "cost_complexity_feasibility": 0.1,
            }
            score = sum(factors[key] * weights[key] for key in weights) - speculation_penalty
            score = max(0.0, min(1.0, round(score, 3)))
            priority_items.append({
                "question_id": qid, "question": question["question"],
                "ranking_score": score,
                "score_interpretation": (
                    "Relative heuristic ordering for this candidate set only; it is not a calibrated "
                    "probability, does not objectively measure scientific importance, and depends on "
                    "incomplete retrieval and dataset probes."
                ),
                "speculation_penalty": round(speculation_penalty, 3),
                "factors": factors,
                "ranking_explanation": [
                    f"Unresolved-problem evidence {unresolved:.2f}: gap kind {gap_kind} with {source_count} supporting source(s).",
                    f"Dataset availability {dataset_availability:.2f}: {dataset_basis}",
                    f"Computational feasibility {computational:.2f}: {computational_basis}",
                    f"Falsifiability {falsifiability:.2f}: {'competing hypotheses stated' if question.get('potential_hypotheses') else 'weakly stated'}.",
                    f"Cost/complexity feasibility {cost_complexity:.2f} (difficulty {difficulty_level}).",
                    f"Speculation penalty {speculation_penalty:.2f}: applied when evidence is only a local coverage gap or sources are missing.",
                ],
                "dataset_probe": probe,
            })
        priority_items.sort(key=lambda item: (-item["ranking_score"], item["question_id"]))
        for rank, item in enumerate(priority_items, start=1):
            item["rank"] = rank
        return priority_items

    # -- cross-domain connections ----------------------------------------

    def cross_domain_connections(self, field=None):
        """Find mathematical similarities across domains, with careful classification."""
        connections = []
        claims = self._curated_claims(None)
        families = [
            {
                "family": "second_order_linear_oscillator",
                "structure": "Second-order linear oscillator dynamics / quadratic potential",
                "members": [
                    ("model", "mechanics.harmonic_oscillator", "classical mechanics", "Undamped harmonic oscillator: dx/dt=v, dv/dt=-(k/m)x."),
                    ("model", "mechanics.damped_oscillator", "classical mechanics", "Damped harmonic oscillator adds a linear velocity term."),
                    ("model", "mechanics.coupled_oscillators", "classical mechanics", "Coupled linear oscillators with normal modes."),
                    ("model", "electromagnetism.rlc_circuit", "electromagnetism", "Series RLC circuit: dq/dt=i, di/dt=(V0-R*i-q/C)/L."),
                    ("model", "quantum.harmonic_oscillator", "quantum mechanics", "Quantum harmonic oscillator with equally spaced energy levels."),
                ],
                "classification": "mathematical_similarity",
                "explanation": (
                    "These systems share a second-order linear oscillator form. The correspondence is a mathematical "
                    "similarity and modeling analogy, not proof that the physical systems are equivalent: variables, "
                    "forces, energy scales, dissipation and quantum effects differ."
                ),
                "caveat": "Do not claim physical equivalence because the equations have the same form.",
                "testable_direction": (
                    "Compare one numerical solver and one analytic method across the classical oscillator and RLC "
                    "circuit on documented dimensionless parameters, and check where the analogy fails."
                ),
            },
            {
                "family": "first_order_exponential_relaxation",
                "structure": "First-order linear relaxation with exponential solution",
                "members": [
                    ("model", "thermodynamics.newton_cooling", "thermodynamics", "Newton cooling: dT/dt=-k(T-T_env)."),
                    ("model", "electromagnetism.rc_circuit", "electromagnetism", "RC circuit: dv/dt=(V0-v)/(R*C)."),
                    ("claim", "radioactive-decay", "nuclear physics", "Exponential radioactive decay N(t)=N_0 exp(-lambda t)."),
                ],
                "classification": "mathematical_similarity",
                "explanation": (
                    "Each system follows a first-order linear relaxation equation with an exponential solution. "
                    "The time constants have different physical origins (thermal, electrical, nuclear)."
                ),
                "caveat": "Same mathematical form does not imply the same microscopic mechanism.",
                "testable_direction": (
                    "Test whether a single dimensionless relaxation analysis predicts the approach to equilibrium "
                    "across the thermal and electrical systems within their stated applicability limits."
                ),
            },
            {
                "family": "power_law_scaling",
                "structure": "Multiplicative power-law scaling relation",
                "members": [
                    ("claim", "kepler-third-law", "astrophysics", "Kepler's third law relates period, semi-major axis and mass."),
                    ("claim", "coulomb-law", "electromagnetism", "Coulomb's law has an inverse-square distance dependence."),
                    ("claim", "ohms-law", "electromagnetism", "Ohm's law is a linear multiplicative relation."),
                    ("claim", "ideal-gas-law", "thermodynamics", "Ideal gas law is a multiplicative relation among P, V, n, T."),
                    ("claim", "periodic-wave-speed", "waves and oscillations", "Wave speed relates frequency and wavelength."),
                ],
                "classification": "mathematical_similarity",
                "explanation": (
                    "These relations all have multiplicative power-law form, so dimensional analysis and log-linear "
                    "regression methods can transfer. The physical mechanisms and applicability conditions differ."
                ),
                "caveat": "A shared algebraic form is not a physical connection or equivalence.",
                "testable_direction": (
                    "Check whether dimensionless grouping and exponent-recovery diagnostics transfer between two "
                    "of these domains on independent data with documented conditions."
                ),
            },
        ]
        for family in families:
            members = []
            for kind, member_id, domain, note in family["members"]:
                relevant = not field or field in ("all", "general") or field == domain
                exists = (member_id in models._LIBRARY) if kind == "model" else any(
                    claim["id"] == member_id for claim in claims)
                if not exists:
                    continue
                members.append({
                    "kind": kind, "id": member_id, "domain": domain,
                    "note": note, "relevant_to_requested_field": relevant,
                })
            domains = sorted({member["domain"] for member in members})
            if len(domains) < 2:
                continue
            if field and field not in ("all", "general") and not any(
                    member["relevant_to_requested_field"] for member in members):
                continue
            connections.append({
                "connection_id": _make_id("connection", family["family"]),
                "family": family["family"],
                "domains": domains,
                "members": members,
                "shared_structure": family["structure"],
                "connection_type": family["classification"],
                "explanation": family["explanation"],
                "caveats": [
                    family["caveat"],
                    "Connection type is a mathematical similarity here; no source-verified equivalence is claimed.",
                ],
                "testable_direction": family["testable_direction"],
                "verification_status": "inferred_candidate",
            })
        return {"connections": connections, "note": (
            "Connections are classified as mathematical similarities unless a physical correspondence is supported by "
            "reviewed sources. The system does not claim physical equivalence from similar equations."
        )}

    def questions_from_connections(self, connections, field=None):
        questions = []
        for connection in connections:
            question = (
                f"Can the numerical and analytic methods for {connection['shared_structure']} transfer "
                f"between {connection['domains'][0]} and {connection['domains'][-1]} within their stated "
                "applicability limits, and where does the analogy fail?"
            )
            questions.append({
                "question": question,
                "field": field or "cross-domain",
                "question_id": _make_id("connection_question", connection["connection_id"]),
                "gap_kind": "cross_domain_method_transfer",
                "scientific_motivation": connection["explanation"],
                "relevant_physics": {"field": field, "theories": connection["domains"],
                                     "shared_structure": connection["shared_structure"]},
                "existing_literature": [],
                "research_objectives": [
                    "Compare the mathematical structure and assumptions explicitly.",
                    "Test method transfer on a controlled case and check where the analogy breaks.",
                ],
                "testability_assessment": {
                    "level": "possible_computational_test_with_caveats",
                    "basis": "Both domains have supported model components in the library.",
                    "model_candidates": [m["id"] for m in connection["members"] if m["kind"] == "model"],
                    "independent_data_required": True,
                },
                "required_datasets": [{
                    "description": "Synthetic validation cases can test numerical method transfer; independent observational data are still needed for physical claims.",
                    "availability": "simulation_possible",
                }],
                "potential_hypotheses": [
                    "H1: The shared mathematical structure permits method transfer within stated limits.",
                    "H2: Domain-specific constraints break the analogy outside a limited regime.",
                ],
                "expected_difficulty": {"level": "medium", "reason": "Mathematical transfer is tractable; physical equivalence is not established."},
                "important_limitations": [
                    connection["caveats"][0],
                    "A successful method transfer is a mathematical result, not evidence of physical equivalence.",
                    "No supporting reviewed literature was retrieved for the connection in this step.",
                ],
                "connection_type": connection["connection_type"],
                "connection_id": connection["connection_id"],
                "verification_status": "inferred_candidate",
                "is_novelty_claim": False,
                "created_at": _utc_now(),
            })
        return questions

    # -- previous project learning ---------------------------------------

    def previous_project_learning(self, field=None, limit=20):
        entries = []
        unsuccessful = []
        for row in self.store.list_projects(limit):
            if field and field not in ("all", "general") and row["field"] != field:
                continue
            state = self.store.project_state(row["project_id"])
            if not state:
                continue
            try:
                kg.ingest_project(self.graph, self.store, row["project_id"])
            except Exception:
                pass
            tasks = state.get("tasks", [])
            summary = {
                "project_id": row["project_id"], "question": row["question"],
                "field": row["field"], "status": row["status"],
                "created_at": row["created_at"],
                "completed_tasks": [t["task_type"] for t in tasks if t["status"] == "completed"],
                "blocked_tasks": [t["task_type"] for t in tasks if t["status"] == "blocked"],
                "failed_tasks": [t["task_type"] for t in tasks if t["status"] == "failed"],
                "missing_evidence": sorted({
                    item for t in tasks for item in (t.get("missing_evidence") or [])
                }),
                "follow_up_questions": (state.get("metadata") or {}).get("follow_up_questions", []),
                "unanswered_questions": [
                    {"task_id": t["task_id"], "task_type": t["task_type"], "question": t["question"]}
                    for t in tasks if t["status"] in ("blocked", "failed", "inconclusive")
                ],
            }
            entries.append(summary)
            for task in tasks:
                if task["status"] in ("failed", "blocked"):
                    unsuccessful.append({
                        "project_id": row["project_id"], "task_id": task["task_id"],
                        "task_type": task["task_type"], "status": task["status"],
                        "error": task.get("error"),
                        "missing_evidence": task.get("missing_evidence", []),
                        "question": task["question"],
                    })
            if len(entries) >= limit:
                break
        return {"projects": entries, "previously_unsuccessful": unsuccessful,
                "reuse_note": (
                    "Existing project reports, hypotheses and source links are reused through the knowledge graph. "
                    "Earlier conclusions are not treated as established truth without their evidence and limitations."
                )}

    # -- dataset probing --------------------------------------------------

    def probe_datasets_for_questions(self, questions, registry=None, limit=3):
        """Optionally search dataset providers for generated questions."""
        registry = registry or self.dataset_registry
        if registry is None:
            return {}
        results = {}
        for question in questions:
            query_text = question["question"] + " " + " ".join(
                str(item.get("description", "")) for item in question.get("required_datasets", [])
            )
            query = datasets.DatasetQuery(
                question=query_text, field=question.get("field", "general"),
                keywords=_token_set(query_text), max_results=limit,
            )
            try:
                search = registry.search(query, limit=limit, require_variables=False)
                accepted = sum(1 for item in search.get("candidates", [])
                               if item.get("assessment", {}).get("decision") == "accepted")
                results[question["question_id"]] = {
                    "searched": True, "accepted": accepted,
                    "candidates": search.get("candidates", []),
                    "errors": search.get("errors", []),
                    "require_variables": False,
                    "note": "Free-question dataset search; variable matching was not required, so accepted means topic relevance only.",
                }
            except Exception as exc:
                results[question["question_id"]] = {
                    "searched": True, "accepted": 0, "candidates": [],
                    "errors": [{"error": str(exc)}],
                }
        return results

    # -- integrated domain exploration -----------------------------------

    def explore_domain(self, field, query=None, live_literature=False, max_papers=3,
                       analyses=None, dataset_probe=False, reuse_projects=True,
                       existing_questions=None, dataset_registry=None):
        """Run literature -> graph -> contradictions -> gaps -> questions -> ranking."""
        field = str(field or "general")
        query = query or field
        catalog = self.seed_catalog(field if field not in ("all", "general") else None)
        previous_paper_count = self.graph.count_nodes().get("paper", 0)
        retrieval_info = {"live_literature": bool(live_literature), "query": query}
        literature_records = []
        analyses = list(analyses or [])
        if live_literature:
            search = self.literature.search(query, max_results=max_papers, live=True, field=field)
            retrieval_info["literature_search"] = {
                "status": search.get("status"), "count": len(search.get("papers", [])),
                "error": search.get("error"), "coverage": search.get("coverage"),
                "note": search.get("note"),
            }
            literature_records = search.get("papers", [])
            for paper in literature_records[:max_papers]:
                analysis = self.literature.analyze_paper(paper, field=field, live=True, ingest=True)
                analyses.append(analysis)
        else:
            retrieval_info["literature_search"] = {
                "status": "not_requested", "count": 0,
                "note": "Live literature retrieval was not requested. Metadata/full-text analysis is absent; gaps reflect local records only.",
            }
        for analysis in analyses:
            if "graph_ingestion" not in analysis:
                try:
                    analysis["graph_ingestion"] = kg.ingest_literature_analysis(self.graph, analysis)
                except Exception as exc:
                    analysis["graph_ingestion_error"] = str(exc)

        previous = self.previous_project_learning(field) if reuse_projects else {
            "projects": [], "previously_unsuccessful": []}
        project_states = []
        for item in previous.get("projects", []):
            state = self.store.project_state(item["project_id"])
            if state:
                project_states.append(state)
        contradictions = self.detect_contradictions(field=field, analyses=analyses)
        gap_result = self.identify_gaps(
            field=field, contradictions=contradictions, analyses=analyses,
            live_retrieval_info=retrieval_info, previous_projects=project_states,
        )
        gaps = gap_result["gaps"]
        if existing_questions is None:
            existing_questions = self._existing_questions(field)
        else:
            existing_questions = list(existing_questions)
        generated = self.generate_questions(gaps, field=field, existing_questions=existing_questions)
        questions = generated["questions"]
        connections = self.cross_domain_connections(field=field)
        connection_questions_raw = self.questions_from_connections(connections["connections"], field=field)
        existing_tokens = [_token_set(item.get("question", "") if isinstance(item, dict) else str(item))
                           for item in existing_questions]
        connection_questions = []
        for item in connection_questions_raw:
            tokens = _token_set(item["question"])
            duplicate_of = next((prior for prior in existing_questions
                                 if _jaccard(tokens, _token_set(prior.get("question", "") if isinstance(prior, dict) else str(prior))) >= 0.72), None)
            if duplicate_of is not None:
                generated["duplicates_avoided"].append({
                    "question": item["question"],
                    "duplicate_of": duplicate_of.get("question") if isinstance(duplicate_of, dict) else str(duplicate_of),
                    "similarity": round(_jaccard(tokens, _token_set(duplicate_of.get("question") if isinstance(duplicate_of, dict) else str(duplicate_of))), 3),
                })
                continue
            connection_questions.append(item)
            existing_questions.append({"question": item["question"], "source": "connection_question"})
            existing_tokens.append(tokens)
        all_questions = questions + connection_questions
        dataset_results = {}
        if dataset_probe:
            dataset_results = self.probe_datasets_for_questions(
                all_questions, registry=dataset_registry or self.dataset_registry)
            for question in all_questions:
                probe = dataset_results.get(question["question_id"], {})
                if probe.get("searched"):
                    question["required_datasets"] = [
                        {
                            "description": item.get("description", ""),
                            "availability": "accepted_candidates_exist" if probe.get("accepted") else "no_accepted_candidate_in_probe",
                            "dataset_search": probe,
                        }
                        for item in question.get("required_datasets", [])
                    ]
        prioritized = self.prioritize_questions(all_questions, dataset_probe_results=dataset_results)
        by_id = {item["question_id"]: item for item in prioritized}
        for question in all_questions:
            question["priority"] = by_id.get(question["question_id"])
        all_questions.sort(key=lambda item: ((item.get("priority") or {}).get("rank", 999)))
        self._persist_opportunities(field, gaps, all_questions)
        graph_stats = self.graph.stats()
        report = {
            "schema_version": 1,
            "kind": "domain_exploration",
            "generated_at": _utc_now(),
            "domain": {"field": field, "query": query},
            "retrieval_and_coverage": {
                **retrieval_info,
                "local_catalog": catalog,
                "previous_paper_nodes": previous_paper_count,
                "paper_nodes_after_retrieval": self.graph.count_nodes().get("paper", 0),
                "coverage_note": gap_result["coverage"]["note"],
                "is_systematic_review": False,
            },
            "knowledge_graph_summary": graph_stats,
            "literature_records": [
                {"title": paper.get("title", ""), "url": paper.get("url", ""),
                 "authors": paper.get("authors", []), "published": paper.get("published", ""),
                 "access": paper.get("access"), "source": paper.get("source"),
                 "verification_status": paper.get("verification_status")}
                for paper in literature_records
            ],
            "paper_analyses": [
                {
                    "title": analysis.get("paper", {}).get("title", analysis.get("title", "")),
                    "url": analysis.get("paper", {}).get("url", analysis.get("url", "")),
                    "access": analysis.get("access"),
                    "analysis_scope": analysis.get("analysis_scope"),
                    "full_text_available": analysis.get("full_text_available"),
                    "claims_extracted": len(analysis.get("claims", [])),
                    "equations_extracted": len(analysis.get("equations", [])),
                    "methods_extracted": len(analysis.get("methods", [])),
                    "uncertainties_extracted": len(analysis.get("uncertainties", [])),
                    "limitations_extracted": len(analysis.get("limitations", [])),
                    "extraction": analysis.get("extraction"),
                    "claims": analysis.get("claims", [])[:12],
                    "equations": analysis.get("equations", [])[:15],
                    "limitations": analysis.get("limitations", [])[:10],
                    "assumptions": analysis.get("assumptions", [])[:10],
                    "uncertainties": analysis.get("uncertainties", [])[:6],
                    "methods": analysis.get("methods", [])[:6],
                    "full_text_retrieval": analysis.get("full_text_retrieval"),
                }
                for analysis in analyses
            ],
            "contradictions": contradictions,
            "research_gaps": gaps,
            "research_questions": all_questions,
            "prioritised_opportunities": prioritized,
            "duplicates_avoided": generated.get("duplicates_avoided", []),
            "cross_domain_connections": connections,
            "previous_projects": previous,
            "dataset_probe": {
                "requested": bool(dataset_probe),
                "results": dataset_results,
                "note": "Provider search results are relevance screens, not verified dataset suitability.",
            },
            "suggested_actions": [
                {
                    "action": "investigate_question",
                    "question_id": item["question_id"],
                    "question": item["question"],
                    "command_hint": f"phy-discover research question --question \"{item['question'][:120]}\" --field \"{field}\"",
                    "rank": item.get("rank"),
                }
                for item in all_questions[:3]
            ],
            "integrity_notes": [
                "Research gaps and questions are candidates derived from incomplete retrieval; they are not claims of novelty.",
                "Automatically extracted claims and relationships are unreviewed and can contain extraction errors.",
                "Mathematical similarities across domains are not physical equivalence.",
                "Provider dataset search is a heuristic relevance screen, not validation of suitability or independence.",
                "Priority scores are transparent relative heuristics for this candidate set, not objective scientific importance.",
            ],
            "limitations": [
                "Literature search uses arXiv metadata and only accessible HTML full text; inaccessible papers remain metadata-only and PDFs are not parsed.",
                "The local curated catalogue is small and not a systematic literature review.",
                "Contradiction detection is a rule-based candidate screen and requires source review.",
                "No claim is made that any generated question is a novel or unexplored research area.",
            ],
        }
        return report

    def _existing_questions(self, field=None):
        existing = []
        for node in self.graph.search_nodes("", node_type="question", field=field, limit=500):
            text = (node.get("attributes") or {}).get("full_question") or node.get("label")
            if text:
                existing.append({"question": text, "source": "knowledge_graph_question",
                                 "node_id": node["node_id"]})
        for row in self.store.list_projects(limit=200):
            if field and field not in ("all", "general") and row["field"] != field:
                continue
            existing.append({"question": row["question"], "source": "previous_project",
                             "project_id": row["project_id"]})
            state = self.store.project_state(row["project_id"])
            for item in ((state or {}).get("metadata") or {}).get("follow_up_questions", []) or []:
                existing.append({
                    "question": item.get("question") if isinstance(item, dict) else str(item),
                    "source": "previous_follow_up", "project_id": row["project_id"],
                })
        return existing

    def _persist_opportunities(self, field, gaps, questions):
        domain_id = f"domain:{field}"
        provenance = {"source": f"domain_exploration:{field}", "method": "discovery_engine",
                      "recorded_at": _utc_now()}
        self.graph.add_node("domain", domain_id, field, field=field,
                            verification_status="user_supplied", confidence=1.0, provenance=provenance)
        for gap in gaps:
            gap_id = gap["gap_id"]
            self.graph.add_node(
                "finding", gap_id, gap["title"][:180], field=gap.get("field") or field,
                attributes={"kind": gap["kind"], "description": gap["description"],
                            "gap_status": gap.get("gap_status"),
                            "may_be_retrieval_artifact": gap.get("may_be_retrieval_artifact"),
                            "is_novelty_claim": False},
                verification_status="inferred", confidence=0.35,
                provenance={**provenance, "record_id": gap_id},
            )
            self.graph.add_edge("finding", gap_id, "part_of", "domain", domain_id, provenance,
                                "Candidate research gap derived for this domain exploration.",
                                confidence=0.35, verification_status="inferred")
        for question in questions:
            qid = question["question_id"]
            self.graph.add_node(
                "question", qid, question["question"][:180], field=question.get("field") or field,
                attributes={"full_question": question["question"],
                            "gap_kind": question.get("gap_kind"),
                            "verification_status": "unverified_candidate",
                            "is_novelty_claim": False,
                            "priority": (question.get("priority") or {}).get("ranking_score")},
                verification_status="inferred", confidence=0.35,
                provenance={**provenance, "record_id": qid},
            )
            self.graph.add_edge("question", qid, "part_of", "domain", domain_id, provenance,
                                "Generated research question candidate for this domain.",
                                confidence=0.35, verification_status="inferred")
            gap_id = question.get("source_gap_id")
            if gap_id and self.graph.node_exists("finding", gap_id):
                self.graph.add_edge("question", qid, "addresses_gap", "finding", gap_id, provenance,
                                    "This candidate question was generated to investigate the linked gap.",
                                    confidence=0.4, verification_status="inferred")


def render_exploration_markdown(report):
    """Render a structured Markdown report for domain exploration."""
    lines = []
    domain = report.get("domain", {})
    lines.append(f"# Domain exploration: {domain.get('field', '')}")
    lines.append("")
    lines.append(f"Query: {domain.get('query', '')}")
    lines.append(f"Generated: {report.get('generated_at', '')}")
    lines.append("")
    lines.append("## 1. Retrieval and coverage")
    coverage = report.get("retrieval_and_coverage", {})
    lines.append(f"- Live literature retrieval requested: {coverage.get('live_literature')}")
    search = coverage.get("literature_search", {})
    lines.append(f"- Literature search status: {search.get('status')}; records: {search.get('count')}")
    if search.get("error"):
        lines.append(f"- Literature retrieval error: {search['error']}")
    lines.append(f"- {coverage.get('coverage_note', '')}")
    lines.append("- No absence of retrieved papers is treated as evidence of a novel or unexplored area.")
    lines.append("")
    lines.append("## 2. Knowledge graph summary")
    stats = report.get("knowledge_graph_summary", {})
    lines.append(f"- Nodes: {stats.get('node_total', 0)} {stats.get('nodes', {})}")
    lines.append(f"- Edges: {stats.get('edge_total', 0)} {stats.get('edges', {})}")
    lines.append(f"- Edge verification statuses: {stats.get('edge_verification_status', {})}")
    lines.append("")
    lines.append("## 3. Literature records (metadata vs full-text analysis)")
    records = report.get("literature_records", [])
    if records:
        for item in records:
            lines.append(f"- {item.get('title')} — {item.get('url')} (access: {item.get('access')}; status: {item.get('verification_status')})")
    else:
        lines.append("- No live literature metadata records were retrieved in this run.")
    for analysis in report.get("paper_analyses", []):
        lines.append(f"- Analysis of {analysis.get('title')} — access: {analysis.get('access')}; full text available: {analysis.get('full_text_available')}")
        lines.append(f"  - Scope: {analysis.get('analysis_scope')}")
        lines.append(f"  - Extracted: {analysis.get('claims_extracted')} claims, {analysis.get('equations_extracted')} equations, {analysis.get('methods_extracted')} methods, {analysis.get('limitations_extracted')} limitations.")
        for claim in (analysis.get("claims") or [])[:5]:
            lines.append(f"  - Claim (automatically extracted, unreviewed): {claim.get('text')}")
    lines.append("")
    lines.append("## 4. Candidate contradictions and disagreements")
    contradictions = report.get("contradictions", [])
    if contradictions:
        for item in contradictions:
            lines.append(f"- [{item.get('status')}] {item.get('assessment')}: {item.get('interpretation')}")
            lines.append(f"  - Claim A: {item.get('claim_a', {}).get('text')} (source: {item.get('claim_a', {}).get('source')})")
            lines.append(f"  - Claim B: {item.get('claim_b', {}).get('text')} (source: {item.get('claim_b', {}).get('source')})")
            lines.append(f"  - Assumptions A/B: {item.get('assumptions_a')} / {item.get('assumptions_b')}")
            lines.append(f"  - Regimes/limitations A/B: {item.get('regimes_a')} / {item.get('regimes_b')}")
            lines.append(f"  - Methods A/B: {item.get('methods_a')} / {item.get('methods_b')}")
            lines.append(f"  - Uncertainties A/B: {item.get('uncertainties_a')} / {item.get('uncertainties_b')}")
            lines.append(f"  - Needed observation: {item.get('needed_observation')}")
    else:
        lines.append("- No candidate contradiction was identified in the retrieved records.")
    lines.append("")
    lines.append("## 5. Candidate research gaps")
    gaps = report.get("research_gaps", [])
    if gaps:
        for gap in gaps:
            lines.append(f"- [{gap.get('kind')}] {gap.get('title')} (id: {gap.get('gap_id')})")
            lines.append(f"  - Description: {gap.get('description')}")
            lines.append(f"  - Status: {gap.get('gap_status')}; may be retrieval artefact: {gap.get('may_be_retrieval_artifact')}")
            lines.append(f"  - Why it may matter: {gap.get('why_it_matters')}")
            lines.append(f"  - Unknown: {gap.get('what_is_unknown')}")
            lines.append(f"  - What could investigate it: {gap.get('what_research_could_investigate')}")
            lines.append(f"  - Computationally testable: {gap.get('computationally_testable', {}).get('level')}")
            lines.append(f"  - Data needed: {gap.get('observational_data_needed')}")
            lines.append(f"  - Supporting sources: {[s.get('url') or s.get('title') for s in gap.get('supporting_literature', [])]}")
    else:
        lines.append("- No candidate research gap was identified from the available records.")
    lines.append("")
    lines.append("## 6. Generated research questions")
    questions = report.get("research_questions", [])
    if questions:
        for item in questions:
            lines.append(f"### {item.get('question_id')}: {item.get('question')}")
            lines.append(f"- Field: {item.get('field')}; gap kind: {item.get('gap_kind')}")
            lines.append(f"- Motivation: {item.get('scientific_motivation')}")
            lines.append(f"- Relevant physics: {item.get('relevant_physics')}")
            lines.append(f"- Existing literature: {[(s.get('title'), s.get('url')) for s in item.get('existing_literature', [])]}")
            lines.append(f"- Objectives: {item.get('research_objectives')}")
            lines.append(f"- Testability: {item.get('testability_assessment')}")
            lines.append(f"- Required datasets: {item.get('required_datasets')}")
            lines.append(f"- Potential hypotheses: {item.get('potential_hypotheses')}")
            lines.append(f"- Expected difficulty: {item.get('expected_difficulty')}")
            lines.append(f"- Limitations: {item.get('important_limitations')}")
            lines.append(f"- Not a novelty claim: {item.get('is_novelty_claim') is False}")
    else:
        lines.append("- No research question was generated; available evidence was insufficient or duplicates were avoided.")
    lines.append("")
    lines.append("## 7. Prioritisation and explanations")
    priority = report.get("prioritised_opportunities", [])
    if priority:
        for item in priority:
            lines.append(f"{item.get('rank')}. {item.get('question_id')} — score {item.get('ranking_score')}")
            lines.append(f"   - Question: {item.get('question')}")
            for explanation in item.get("ranking_explanation", []):
                lines.append(f"   - {explanation}")
            lines.append(f"   - Interpretation: {item.get('score_interpretation')}")
    else:
        lines.append("- No candidates were ranked.")
    lines.append("")
    lines.append("## 8. Cross-domain connections")
    connections = report.get("cross_domain_connections", {}).get("connections", [])
    if connections:
        for item in connections:
            lines.append(f"- [{item.get('connection_type')}] {item.get('shared_structure')} — domains: {', '.join(item.get('domains', []))}")
            lines.append(f"  - Explanation: {item.get('explanation')}")
            lines.append(f"  - Caveats: {item.get('caveats')}")
            lines.append(f"  - Testable direction: {item.get('testable_direction')}")
    else:
        lines.append("- No cross-domain connection matched the current records.")
    lines.append("")
    lines.append("## 9. Previous projects and reuse")
    previous = report.get("previous_projects", {})
    lines.append(f"- {previous.get('reuse_note', '')}")
    for item in previous.get("projects", []):
        lines.append(f"- {item.get('project_id')} [{item.get('status')}]: {item.get('question')}; completed tasks: {item.get('completed_tasks')}; blocked: {item.get('blocked_tasks')}; failed: {item.get('failed_tasks')}")
    if not previous.get("projects"):
        lines.append("- No previous projects were found for this field.")
    lines.append("")
    lines.append("## 10. Dataset probe")
    probe = report.get("dataset_probe", {})
    lines.append(f"- Requested: {probe.get('requested')}; {probe.get('note')}")
    for qid, result in (probe.get("results") or {}).items():
        lines.append(f"- {qid}: accepted {result.get('accepted')}, errors {result.get('errors')}")
    lines.append("")
    lines.append("## 11. Suggested next actions")
    for item in report.get("suggested_actions", []):
        lines.append(f"- Rank {item.get('rank')}: {item.get('command_hint')}")
    lines.append("")
    lines.append("## 12. Integrity notes and limitations")
    for item in report.get("integrity_notes", []) + report.get("limitations", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)
