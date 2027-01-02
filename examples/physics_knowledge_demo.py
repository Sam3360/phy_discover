#!/usr/bin/env python3
"""Offline-safe end-to-end demonstration of literature, knowledge, constraints, and hypotheses."""

from __future__ import annotations

import json
import urllib.error

from phy_datasets import DatasetQuery, DatasetSourceError, default_registry
from phy_knowledge import (
    build_physics_hypothesis_basis,
    check_equation,
    identify_knowledge_gaps,
)
from phy_literature import search_literature
from phy_research import ResearchRepository


QUESTION = (
    "How does an exoplanet's orbital period relate to its semi-major axis "
    "under Newtonian two-body gravity?"
)


def main() -> int:
    repo = ResearchRepository("phy_research.sqlite3")
    entries = repo.search("Kepler", "astrophysics", limit=10)
    kepler = next(
        (entry for entry in entries if entry.get("id") == "kepler-third-law"),
        entries[0] if entries else None,
    )

    literature = {
        "query": QUESTION,
        "retrieved_at": None,
        "providers": ["arxiv", "crossref", "openalex"],
        "papers": [],
        "errors": [{"provider": "all", "error": "Live retrieval not yet attempted"}],
    }
    try:
        literature = search_literature(
            "Kepler third law exoplanet orbital period",
            max_results=5,
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        literature["errors"] = [{"provider": "all", "error": str(exc)}]

    constraint = check_equation(kepler) if kepler else {
        "entry_id": None,
        "overall_status": "not_performed",
        "checks": [{
            "name": "knowledge_retrieval",
            "status": "not_performed",
            "detail": "No established Kepler entry was retrieved.",
        }],
    }
    gaps = identify_knowledge_gaps(QUESTION, literature, entries)
    basis = build_physics_hypothesis_basis(QUESTION, literature, entries)

    dataset_status = {
        "status": "not_attempted",
        "provider": "nasa-exoplanets",
        "detail": "The script does not claim a discovery from this demonstration.",
    }
    try:
        registry = default_registry()
        search_result = registry.search(
            DatasetQuery(question=QUESTION, field="astrophysics"),
            providers=["nasa-exoplanets"],
            limit=5,
        )
        candidates = search_result.get("candidates", [])
        dataset_status = {
            "status": "provider_search_complete",
            "provider": "nasa-exoplanets",
            "candidate_count": len(candidates),
            "candidate_ids": [
                (
                    candidate.get("candidate", {}).get("dataset_id")
                    if isinstance(candidate, dict)
                    else getattr(candidate, "dataset_id", None)
                )
                for candidate in candidates[:5]
            ],
            "detail": "Candidates require independent variable/validity review before use.",
        }
    except (DatasetSourceError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        dataset_status = {
            "status": "unavailable",
            "provider": "nasa-exoplanets",
            "detail": str(exc),
        }

    report = {
        "question": QUESTION,
        "literature": {
            "retrieval_status": "retrieved" if literature["papers"] else "unavailable_or_not_retrieved",
            "papers": [
                {
                    "title": paper.get("title"),
                    "authors": paper.get("authors"),
                    "published": paper.get("published"),
                    "doi": (paper.get("identifiers") or {}).get("doi"),
                    "url": paper.get("url"),
                    "content_status": paper.get("content_status"),
                    "abstract_claim_count": len(paper.get("abstract_claims", [])),
                }
                for paper in literature["papers"]
            ],
            "provider_errors": literature["errors"],
        },
        "established_physics": {
            "entry": kepler,
            "constraint_check": constraint,
        },
        "research_gap_assessment": gaps,
        "hypothesis_basis": basis,
        "dataset_status": dataset_status,
        "integrity": [
            "Metadata and abstracts are not full-paper reviews.",
            "No literature claim or real observation is fabricated.",
            "A search or download result is not experimental confirmation.",
            "Unknown evidence independence remains unknown.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
