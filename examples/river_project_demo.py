"""Deterministic USGS-shaped research-project demonstration.

This fixture uses a small mock river dataset and no external provider. It demonstrates
project persistence, task execution, report generation, and scientific evidence labels.
It does not represent USGS observations or independent experimental confirmation.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phy_project import (
    create_research_project,
    run_research_project,
    write_project_reports,
)


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        dataset = root / "usgs_mock_discharge_gage.csv"
        with dataset.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["discharge [ft3/s]", "gage_height [ft]"])
            for index in range(40):
                writer.writerow([100.0 + index * 0.5, 2.0 + 0.005 * index])

        project = create_research_project(
            "Investigate whether river discharge and gage height follow a simple relationship",
            field="fluid mechanics",
            database=str(root / "project.sqlite3"),
        )
        literature = {
            "query": project.question,
            "retrieved_at": "2027-01-01T00:00:00+00:00",
            "providers": ["crossref", "openalex"],
            "papers": [],
            "errors": [],
            "review_note": "Mocked metadata-only result; no papers were retrieved or reviewed.",
        }
        with patch("phy_project.search_literature", return_value=literature):
            project = run_research_project(
                project.project_id,
                max_cycles=5,
                runtime_seconds=60,
                discover=False,
                literature=True,
                database=str(root / "project.sqlite3"),
                dataset=[str(dataset)],
                units={"discharge": "ft3/s", "gage_height": "ft"},
                dataset_provenance={
                    "data_kind": "user_provided_unclassified",
                    "source": "deterministic USGS-shaped mock fixture",
                    "source_label": "mocked-demo",
                    "independent_validation": False,
                    "independence_reason": "This fixture is not independent scientific evidence.",
                },
                outputs=["gage_height"],
                seed=11,
            )
        reports = write_project_reports(project, str(root / "reports"))
        print(f"Project {project.project_id}: {project.status}")
        print(f"Stopping condition: {project.results.get('stopping_condition')}")
        print(f"Markdown: {reports['markdown']}")
        print(f"JSON: {reports['json']}")


if __name__ == "__main__":
    main()
