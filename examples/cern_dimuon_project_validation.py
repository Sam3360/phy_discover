"""Run a persisted project and fixed-equation check on two CMS data partitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cern_dimuon_investigation import (
    _COMMIT,
    _DATA_URL,
    _NOTEBOOK_URL,
    _UNITS,
    prepare_dataset,
)
from phy_project import (
    create_research_project,
    run_research_project,
    validate_project_hypotheses,
    write_project_reports,
)


_QUESTION = (
    "Does the invariant mass squared of two opposite-sign muons equal "
    "E2 - px2 - py2 - pz2?"
)
_DATASET_ID = "cms-2010-dimuon-mapd2021"


def _provenance(details):
    return {
        "citation": details["source_title"],
        "url": _DATA_URL,
        "citation_url": _NOTEBOOK_URL,
        "repository_commit": _COMMIT,
        "raw_files": details["raw_files"],
        "raw_files_sha256": details["raw_files_sha256"],
        "dataset_id": _DATASET_ID,
        "source_material_id": f"{_DATASET_ID}-observation-source",
        "data_kind": "observed",
        "independent_validation": False,
        "independence_reason": (
            "Both input files are partitions of the same CMS 2010 dimuon sample."
        ),
        "limitations": [
            "M2 is computed algebraically from the same four-momentum components used by the equation.",
            "The two partitions are not independent confirmation.",
            "The public teaching subset is not a full detector-level reanalysis.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path, help="CMS data_*.json development partition")
    parser.add_argument("validation", type=Path, help="different CMS data_*.json validation partition")
    parser.add_argument("--db", default="phy_research.sqlite3")
    parser.add_argument("--out-dir", type=Path, default=Path("research-cern-dimuon-project"))
    args = parser.parse_args(argv)
    try:
        development, development_details = prepare_dataset([args.development])
        validation, validation_details = prepare_dataset([args.validation])
        project = create_research_project(
            _QUESTION,
            field="particle physics",
            database=args.db,
        )
        project = run_research_project(
            project.project_id,
            max_cycles=5,
            runtime_seconds=120,
            discover=False,
            literature=False,
            database=args.db,
            dataset=development,
            units=_UNITS,
            dataset_provenance=_provenance(development_details),
            outputs=["M2"],
            seed=31,
        )
        project = validate_project_hypotheses(
            project.project_id,
            validation,
            units=_UNITS,
            provenance=_provenance(validation_details),
            database=args.db,
            seed=32,
        )
        reports = write_project_reports(project, args.out_dir)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    validation_runs = project.results.get("validation_runs", [])
    latest_results = (
        validation_runs[-1].get("validation_results", [])
        if validation_runs else []
    )
    print(json.dumps({
        "project_id": project.project_id,
        "project_status": project.status,
        "development_files": development_details["raw_files"],
        "development_rows": development_details["selected_opposite_charge_dimuons"],
        "validation_files": validation_details["raw_files"],
        "validation_rows": validation_details["selected_opposite_charge_dimuons"],
        "validation_results": latest_results,
        "conclusion": project.conclusion,
        "reports": reports,
        "scientific_limit": (
            "A zero-error result is only algebraic consistency: M2 was derived from the same "
            "four-momentum data, and both files share one source dataset."
        ),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
