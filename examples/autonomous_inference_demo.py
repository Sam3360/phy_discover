#!/usr/bin/env python3
"""Demonstrate the integrated inference workflow on synthetic and live-provider cases."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from phy_project import (
    create_research_project,
    run_research_project,
)
from phy_datasets import DatasetQuery, default_registry


def run_synthetic_investigation(name, question, field, dataset, units, seed):
    with tempfile.TemporaryDirectory() as directory:
        database = str(Path(directory) / "project.sqlite3")
        project = create_research_project(question, field=field, database=database)
        project = run_research_project(
            project.project_id,
            max_cycles=5,
            runtime_seconds=60,
            discover=False,
            literature=False,
            database=database,
            seed=seed,
            dataset=dataset,
            units=units,
            dataset_provenance={
                "source": "local deterministic synthetic fixture",
                "citation": "phy_discover autonomous inference demonstration",
                "data_kind": "simulated",
                "independent_validation": False,
                "independence_reason": "Synthetic rows do not establish scientific evidence.",
            },
        )
        inference = []
        for task in project.tasks:
            if isinstance(task.result, dict) and task.result.get("inference"):
                inference.append(task.result["inference"])
        return {
            "name": name,
            "data_status": "synthetic_fixture",
            "project_id": project.project_id,
            "question": question,
            "field": project.field,
            "status": project.status,
            "inference": inference,
            "scientific_conclusion": project.conclusion.get("scientific_conclusion", {}),
            "next_useful_investigation": project.conclusion.get("next_useful_investigation"),
            "task_statuses": [
                {
                    "title": task.title,
                    "status": task.status,
                    "failure_reason": task.failure_reason,
                    "result_summary": (
                        {
                            "analysis_complete": task.result.get("analysis_complete"),
                            "inference_status": (
                                task.result.get("inference", {}).get("status")
                                if isinstance(task.result.get("inference"), dict)
                                else None
                            ),
                            "error": task.result.get("error"),
                        }
                        if isinstance(task.result, dict)
                        else {}
                    ),
                }
                for task in project.tasks
            ],
        }


def live_provider_probe():
    registry = default_registry()
    try:
        search = registry.search(
            DatasetQuery(
                question="river discharge and gage height",
                field="fluid mechanics",
                variables={"Q": "ft3/s", "H": "ft"},
            ),
            providers=["usgs-nwis"],
            limit=3,
            require_variables=True,
        )
        candidates = [
            {
                "dataset_id": item["candidate"].get("dataset_id"),
                "url": item["candidate"].get("url"),
                "decision": item["assessment"].get("decision"),
                "reason": item["assessment"].get("reason"),
            }
            for item in search.get("candidates", [])
        ]
        return {
            "data_status": "live_provider_attempt",
            "provider": "usgs-nwis",
            "candidate_count": len(candidates),
            "candidates": candidates,
            "errors": search.get("errors", []),
            "interpretation": (
                "Candidate records indicate retrieval availability, not independent scientific confirmation."
            ),
        }
    except Exception as exc:
        return {
            "data_status": "live_provider_unavailable",
            "provider": "usgs-nwis",
            "error": f"{type(exc).__name__}: {exc}",
            "interpretation": "Network/provider access could not be verified in this run.",
        }


def main():
    rng = np.random.default_rng(2027)
    current = np.exp(rng.uniform(np.log(0.05), np.log(5), 120))
    resistance = np.exp(rng.uniform(np.log(1), np.log(200), 120))
    voltage = current * resistance * np.exp(rng.normal(0, 0.02, 120))
    ohm = run_synthetic_investigation(
        "ohm_law_parameter_fit",
        "How does voltage depend on current and resistance?",
        "electromagnetism",
        {"V": voltage, "I": current, "R": resistance},
        {"V": "V", "I": "A", "R": "ohm"},
        seed=7,
    )

    defect_density = np.linspace(0.01, 1.0, 100)
    conductivity = 1.4 * defect_density ** (-0.35) * np.exp(rng.normal(0, 0.12, 100))
    conductivity_limit = run_synthetic_investigation(
        "defect_conductivity_competing_power_laws",
        "How does crystal defect density affect thermal conductivity?",
        "materials science",
        {"thermal_conductivity": conductivity, "defect_density": defect_density},
        {"thermal_conductivity": "W/m/K", "defect_density": "1"},
        seed=19,
    )

    report = {
        "demonstrations": [ohm, conductivity_limit],
        "live_provider": live_provider_probe(),
        "integrity": [
            "Synthetic datasets are labelled explicitly and are not observational evidence.",
            "A fitted parameter or lower AIC does not establish a physical law.",
            "A live provider candidate requires fetch, provenance, variable coverage and independence review.",
            "Inference uncertainties and limitations remain attached to project reports.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
