import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import phy_datasets as datasets
import phy_workflow_project as project
import phy_workflow as workflow


class FakeRegistry:
    def __init__(self):
        self.fetch_calls = 0

    def search(self, query, limit=None, require_variables=False, **kwargs):
        candidate = {
            "provider_id": "fake-observatory", "dataset_id": "lake-001",
            "title": "Lake water temperature and density observations",
            "description": "Synthetic test fixture; not real observations.",
            "url": "https://example.invalid/lake-001.csv", "license": "CC0",
            "attribution": "Fixture Observatory",
            "variables": {"temperature": {"unit": "degC"}, "density": {"unit": "kg/m^3"}},
            "measurement_type": "observed", "reliability": "high",
            "has_uncertainties": True, "derived": False, "metadata": {"period": "fixture"},
        }
        assessment = {
            "decision": "accepted", "score": 0.9, "reasons": ["Test fixture match."],
            "warnings": ["Fixture only."], "matched_terms": ["density", "temperature"],
            "variable_matches": {}, "missing_requirements": [], "independence": "not_established",
        }
        return {"candidates": [{"candidate": candidate, "assessment": assessment}],
                "errors": [], "providers_queried": ["fake-observatory"]}

    def fetch(self, candidate, cache_dir=None):
        self.fetch_calls += 1
        x = np.linspace(1.0, 21.0, 50)
        y = 2.5 * x + 0.4 + 0.01 * np.sin(x)
        raw = b"temperature,density\n" + "".join(f"{a},{b}\n" for a, b in zip(x, y)).encode()
        return datasets.DatasetPayload(
            dataset={"temperature": x, "density": y},
            units={"temperature": "degC", "density": "kg/m^3"},
            content_sha256=hashlib.sha256(raw).hexdigest(),
            retrieved_at="2026-01-01T00:00:00+00:00", url=candidate["url"],
            raw_bytes=raw, data_kind="observed", license="CC0",
            attribution="Fixture Observatory",
            limitations=["Synthetic test fixture; not real observations."],
        )


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = str(self.root / "research.sqlite3")
        self.out = str(self.root / "out")

    def tearDown(self):
        self.temp.cleanup()

    def test_model_workflow_reports_resume_and_new_evidence(self):
        question = ("Does a mass on a spring obey simple harmonic motion with "
                    "m=1 k=4 x0=1 v0=0 assuming no damping?")
        report = workflow.run_question_workflow(
            question, field="classical mechanics", database=self.db, out_dir=self.out,
            live_literature=False, discover_datasets=False, max_tasks=10, runtime_seconds=60,
        )
        tasks = {task["task_type"]: task for task in report["tasks"]}
        self.assertEqual(tasks["research"]["status"], "completed")
        self.assertEqual(tasks["computational"]["status"], "completed")
        self.assertEqual(tasks["computational"]["outcome"]["computational"]["kind"], "model_analysis")
        self.assertEqual(tasks["simulation"]["status"], "completed")
        self.assertEqual(tasks["experimental"]["status"], "blocked")
        failed = tasks["experimental"]["completion"]["failed_criteria"]
        self.assertIn("independent_experimental_evidence", failed)
        self.assertIn("provenance_verified", failed)
        self.assertIn("not_derived_from_model", failed)
        self.assertIn("simulated", report["evidence_summary"])
        self.assertFalse(report["evidence_summary"]["simulated"]["independent_validation_true"])
        self.assertTrue(Path(report["outputs"]["markdown"]).exists())
        self.assertTrue(Path(report["outputs"]["json"]).exists())
        self.assertIn("experimental", {item["task_type"] for item in report["follow_up_questions"]})
        project_id = report["project"]["project_id"]

        # Re-running without new evidence executes nothing and preserves state.
        resumed = workflow.run_question_workflow(
            "", database=self.db, out_dir=self.out, resume_project_id=project_id,
            runtime_seconds=60,
        )
        self.assertEqual(resumed["execution_summary"]["executed"], [])
        self.assertEqual(resumed["project"]["status"], "blocked")

        # Supplying qualifying independent observed evidence reopens only the experimental task.
        evidence = {
            "label": "Independent laboratory displacement measurements",
            "data_kind": "observed", "independent_validation": True,
            "source_url": "https://example.invalid/independent-measurements.csv",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "publication": "Example metrology report (fixture)",
            "provenance": {
                "source": "Example lab", "url": "https://example.invalid/independent-measurements.csv",
                "retrieved_at": "2026-01-01T00:00:00+00:00", "method": "user_supplied",
            },
            "derived_from_model": False,
        }
        completed = workflow.run_question_workflow(
            "", database=self.db, out_dir=self.out, resume_project_id=project_id,
            new_evidence=[evidence], runtime_seconds=60,
        )
        self.assertEqual(len(completed["execution_summary"]["reopened_task_ids"]), 1)
        self.assertEqual(completed["project"]["status"], "completed")
        tasks = {task["task_type"]: task for task in completed["tasks"]}
        self.assertEqual(tasks["experimental"]["status"], "completed")
        self.assertEqual(tasks["experimental"]["completion"]["failed_criteria"], [])

    def test_data_workflow_downloads_validates_and_does_not_overclaim(self):
        registry = FakeRegistry()
        report = workflow.run_question_workflow(
            "What relationship describes how water density varies with temperature?",
            field="thermodynamics", database=self.db, out_dir=self.out,
            live_literature=False, discover_datasets=True, dataset_registry=registry,
            max_tasks=10, runtime_seconds=120,
        )
        self.assertEqual(registry.fetch_calls, 1)
        tasks = {task["task_type"]: task for task in report["tasks"]}
        research = tasks["research"]["outcome"]["research"]
        self.assertEqual(len(research["dataset_downloads"]), 1)
        download = research["dataset_downloads"][0]
        self.assertEqual(download["data_kind"], "observed")
        self.assertFalse(download["independent_validation"])
        self.assertEqual(len(download["content_sha256"]), 64)
        self.assertEqual(research["datasets"][0]["decision"], "accepted")
        computational = tasks["computational"]
        self.assertEqual(computational["status"], "completed")
        self.assertEqual(computational["outcome"]["computational"]["kind"], "data_investigation")
        self.assertTrue(computational["outcome"]["computational"]["investigation_id"])
        self.assertEqual(tasks["experimental"]["status"], "blocked")
        self.assertEqual(tasks["simulation"]["status"], "blocked")
        exp = tasks["experimental"]["outcome"]["experimental"]
        self.assertIn("independence", exp["assessment"].lower())
        self.assertEqual(exp["qualifying_evidence_count"], 0)
        self.assertEqual(report["evidence_summary"]["observed"]["independent_validation_true"], 0)
        self.assertTrue(Path(report["outputs"]["markdown"]).exists())
        self.assertEqual(len(report["outputs"]["investigation_reports"]), 1)
        self.assertTrue(Path(report["outputs"]["investigation_reports"][0]["markdown"]).exists())

    def test_missing_parameters_are_requested_not_invented(self):
        report = workflow.run_question_workflow(
            "What is the period of a simple pendulum?", field="classical mechanics",
            database=self.db, out_dir=self.out, max_tasks=10, runtime_seconds=60,
        )
        tasks = {task["task_type"]: task for task in report["tasks"]}
        computational = tasks["computational"]
        self.assertEqual(computational["status"], "blocked")
        outcome = computational["outcome"]["computational"]
        self.assertEqual(outcome["kind"], "model_planning")
        self.assertEqual(outcome["status"], "needs_information")
        self.assertTrue(outcome["missing_parameters"])
        self.assertTrue(any("Missing physical parameters" in item
                            for item in computational["missing_evidence"]))

    def test_bounded_run_can_stop_and_resume_queued_tasks(self):
        report = workflow.run_question_workflow(
            "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?",
            field="classical mechanics", database=self.db, out_dir=self.out,
            max_tasks=1, runtime_seconds=60,
        )
        first = {task["task_type"]: task for task in report["tasks"]}
        self.assertEqual(first["research"]["status"], "completed")
        self.assertIn(first["computational"]["status"], ("queued", "blocked"))
        summary = workflow.run_question_workflow(
            "", database=self.db, out_dir=self.out,
            resume_project_id=report["project"]["project_id"],
            max_tasks=10, runtime_seconds=60,
        )
        self.assertIn("simulation", {task["task_type"]: task for task in summary["tasks"]})
        self.assertEqual({task["task_type"]: task for task in summary["tasks"]}["computational"]["status"],
                         "completed")

    def test_cli_models_and_projects(self):
        model_run = subprocess.run(
            [sys.executable, "phy_discover.py", "models", "run",
             "mechanics.harmonic_oscillator", "--param", "m=1", "--param", "k=4",
             "--param", "x0=1", "--param", "v0=0"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(model_run.returncode, 0, model_run.stderr)
        self.assertIn("analysis_complete", model_run.stdout)
        question_run = subprocess.run(
            [sys.executable, "phy_discover.py", "workflow", "question",
             "--question", "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?",
             "--field", "classical mechanics", "--db", self.db, "--out-dir", self.out],
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(question_run.returncode, 0, question_run.stderr)
        self.assertIn("Research project", question_run.stdout)
        projects_run = subprocess.run(
            [sys.executable, "phy_discover.py", "workflow", "projects", "--db", self.db],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(projects_run.returncode, 0, projects_run.stderr)
        self.assertIn("classical mechanics", projects_run.stdout)
        graph_stats = subprocess.run(
            [sys.executable, "phy_discover.py", "graph", "stats", "--db", self.db, "--json"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(graph_stats.returncode, 0, graph_stats.stderr)
        stats = json.loads(graph_stats.stdout)
        self.assertGreater(stats["node_total"], 0)
        graph_search = subprocess.run(
            [sys.executable, "phy_discover.py", "graph", "search", "harmonic",
             "--db", self.db, "--limit", "5"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(graph_search.returncode, 0, graph_search.stderr)
        self.assertIn("knowledge-graph node", graph_search.stdout)


if __name__ == "__main__":
    unittest.main()
