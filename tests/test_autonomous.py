import contextlib
import io
import json
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phy_discover as engine
import phy_research
from phy_research import (
    ArxivSearch,
    ResearchRepository,
    RuntimeBudgetExhausted,
    main,
    render_autonomous_markdown,
    run_autonomous_research,
    run_investigation,
)


def _write_force_csv(directory, seed=1):
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.2), np.log(20), 90))
    acceleration = np.exp(rng.uniform(np.log(0.1), np.log(30), 90))
    force = mass * acceleration * (1 + rng.normal(0, 0.002, 90))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "force.csv"
    np.savetxt(
        path,
        np.column_stack([force, mass, acceleration]),
        delimiter=",",
        header="F [N],m [kg],a [m/s^2]",
        comments="",
    )
    return force, mass, acceleration


class AutonomousResearchTests(unittest.TestCase):
    def setUp(self):
        arxiv = patch.object(
            ArxivSearch, "search", side_effect=urllib.error.URLError("offline in tests")
        )
        arxiv.start()
        self.addCleanup(arxiv.stop)

    def test_local_dataset_investigation_completes_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_force_csv(root / "data")
            out = root / "out"
            db = str(root / "research.sqlite3")
            summary = run_autonomous_research(
                field="classical mechanics",
                question="newton",
                data_directory=str(root / "data"),
                simulate_missing=False,
                database=db,
                memory=False,
                out_dir=str(out),
                max_cycles=2,
                runtime_seconds=120,
            )
            self.assertEqual(summary["status"], "completed")
            self.assertEqual([task["claim_id"] for task in summary["tasks"]],
                             ["newton-second-law", "newton-second-law"])
            first, second = summary["tasks"]
            self.assertEqual(first["task_kind"], "catalog_check")
            self.assertEqual(first["status"], "completed")
            self.assertEqual(first["selection_kind"], "local_csv")
            self.assertEqual(first["data_kind"], "user_provided_unclassified")
            self.assertFalse(first["independent_dataset_validation"])
            self.assertTrue(first["follow_up_queued"])
            self.assertEqual(first["catalog_models"][0]["id"], "newton-second-law")
            self.assertEqual(
                first["catalog_models"][0]["classification"],
                "known_relationship_supported_on_dataset",
            )
            self.assertEqual(first["hypotheses"][0]["classification"],
                             "rediscovered_relationship")
            # The queued follow-up must not reuse the parent dataset as new evidence.
            self.assertEqual(second["task_kind"], "follow_up")
            self.assertEqual(second["status"], "inconclusive")
            self.assertEqual(second["selection_kind"], "missing_evidence")
            self.assertEqual(second["data_kind"], "none")
            self.assertTrue(second["parent_investigation_id"])
            self.assertNotEqual(second["investigation_id"], first["investigation_id"])
            summary_md = out / f"autonomous_{summary['autonomous_run_id']}.md"
            summary_json = out / f"autonomous_{summary['autonomous_run_id']}.json"
            investigation_md = out / f"phy_research_{first['investigation_id']}.md"
            investigation_json = out / f"phy_research_{first['investigation_id']}.json"
            for path in (summary_md, summary_json, investigation_md, investigation_json):
                self.assertTrue(path.is_file(), path)
            markdown = summary_md.read_text(encoding="utf-8")
            self.assertIn("Catalog model comparison", markdown)
            self.assertIn("user_provided_unclassified", markdown)
            self.assertIn("Follow-up queue", markdown)
            stored = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(stored["data_provenance_categories"],
                             {"user_provided_unclassified": 1, "none": 1})
            # The follow-up report exists and is persisted in the research database.
            repo = ResearchRepository(db)
            self.assertIsNotNone(repo.get_investigation(first["investigation_id"]))
            self.assertIsNotNone(repo.get_investigation(second["investigation_id"]))
            self.assertIsNone(repo.get_investigation("missing-id"))
            report = repo.get_investigation(first["investigation_id"])
            source_digest = (
                report["dataset"]["provenance"]["external_provenance"]
                ["source_files_sha256"]
            )
            self.assertEqual(len(source_digest), 64)

    def test_missing_evidence_is_inconclusive_and_never_simulated_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            db = str(root / "research.sqlite3")
            summary = run_autonomous_research(
                field="electromagnetism",
                question="ohm",
                data_directory=str(root / "empty"),
                simulate_missing=None,
                database=db,
                memory=False,
                out_dir=str(out),
                max_cycles=5,
                runtime_seconds=120,
                max_follow_ups=0,
            )
            self.assertEqual(summary["status"], "inconclusive")
            self.assertEqual(len(summary["tasks"]), 1)
            task = summary["tasks"][0]
            self.assertEqual(task["status"], "inconclusive")
            self.assertEqual(task["selection_kind"], "missing_evidence")
            self.assertEqual(task["data_kind"], "none")
            markdown = (out / f"autonomous_{summary['autonomous_run_id']}.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("missing_evidence", markdown)
            self.assertNotIn("simulated", markdown.lower().split("## limits")[0])
            report = ResearchRepository(db).get_investigation(task["investigation_id"])
            self.assertEqual(report["status"], "inconclusive")
            self.assertEqual(report["dataset"]["data_kind"], "none")
            self.assertIn("No empirical dataset was available", report["gap"]["summary"])

    def test_simulation_mode_is_labelled_and_not_committed_to_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            memory_path = root / "memory.json"
            out = root / "out"
            summary = run_autonomous_research(
                field="electromagnetism",
                question="ohm",
                data_directory=str(root / "empty"),
                simulate_missing=True,
                database=str(root / "research.sqlite3"),
                memory=str(memory_path),
                out_dir=str(out),
                max_cycles=1,
                runtime_seconds=120,
            )
            self.assertEqual(summary["status"], "paused")
            self.assertEqual(summary["stopping_condition"], "maximum cycles reached")
            task = summary["tasks"][0]
            self.assertEqual(task["status"], "completed")
            self.assertEqual(task["selection_kind"], "simulated")
            self.assertEqual(task["data_kind"], "simulated")
            self.assertFalse(task["independent_dataset_validation"])
            self.assertEqual(task["simulation"]["independent_experimental_evidence"], False)
            markdown = (out / f"autonomous_{summary['autonomous_run_id']}.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("simulated data, not experimental evidence", markdown)
            report = ResearchRepository(str(root / "research.sqlite3")).get_investigation(
                task["investigation_id"]
            )
            self.assertEqual(report["dataset"]["data_kind"], "simulated")
            self.assertFalse(report["research_memory"]["updated"])
            self.assertFalse(memory_path.exists())

    def test_resume_recovers_interrupted_task_and_preserves_prior_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_force_csv(root / "data")
            out = root / "out"
            db = str(root / "research.sqlite3")
            first = run_autonomous_research(
                field="classical mechanics",
                data_directory=str(root / "data"),
                simulate_missing=False,
                database=db,
                memory=False,
                out_dir=str(out),
                max_cycles=1,
                runtime_seconds=120,
            )
            run_id = first["autonomous_run_id"]
            self.assertEqual(first["status"], "paused")
            completed_task = first["tasks"][0]
            self.assertEqual(completed_task["status"], "inconclusive")
            self.assertEqual(first["tasks"][1]["status"], "queued")
            # Simulate a process interruption while ordinal 1 was running.
            repo = ResearchRepository(db)
            repo.update_autonomous_task(run_id, 1, "running", increment_attempts=True)
            resumed = run_autonomous_research(
                resume_run_id=run_id, max_cycles=1, runtime_seconds=120,
                database=db, memory=False, out_dir=str(out),
            )
            self.assertEqual(resumed["invocations"], 2)
            self.assertEqual(resumed["status"], "paused")
            self.assertEqual(resumed["stopping_condition"], "maximum cycles reached")
            self.assertEqual(resumed["tasks"][0]["investigation_id"],
                             completed_task["investigation_id"])
            self.assertEqual(resumed["tasks"][0]["attempts"], 1)
            second = resumed["tasks"][1]
            self.assertEqual(second["claim_id"], "newton-second-law")
            self.assertEqual(second["status"], "completed")
            self.assertEqual(second["selection_kind"], "local_csv")
            self.assertEqual(second["attempts"], 2)
            # Resume again: the recovered task was not rerun and no duplicates were added.
            third = run_autonomous_research(
                resume_run_id=run_id, max_cycles=10, runtime_seconds=120,
                database=db, memory=False, out_dir=str(out),
            )
            self.assertEqual(third["invocations"], 3)
            ordinals = [task["ordinal"] for task in third["tasks"]]
            self.assertEqual(ordinals, sorted(set(ordinals)))
            self.assertEqual(third["tasks"][1]["investigation_id"],
                             second["investigation_id"])
            self.assertEqual(third["status"], "completed")

    def test_transient_failure_retries_once_then_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "research.sqlite3")
            with patch.object(
                phy_research, "run_investigation",
                side_effect=urllib.error.URLError("simulated network failure"),
            ) as mocked:
                first = run_autonomous_research(
                    field="classical mechanics", question="newton",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    database=db, memory=False, max_cycles=1, runtime_seconds=30,
                )
                self.assertEqual(first["status"], "failed")
                task = first["tasks"][0]
                self.assertEqual(task["status"], "failed")
                self.assertTrue(task["retryable"])
                self.assertIn("simulated network failure", task["error"])
                second = run_autonomous_research(
                    resume_run_id=first["autonomous_run_id"], max_cycles=1,
                    runtime_seconds=30, database=db, memory=False,
                )
                self.assertEqual(second["tasks"][0]["attempts"], 2)
                self.assertEqual(second["tasks"][0]["status"], "failed")
                third = run_autonomous_research(
                    resume_run_id=first["autonomous_run_id"], max_cycles=1,
                    runtime_seconds=30, database=db, memory=False,
                )
                self.assertEqual(third["status"], "failed")
                self.assertEqual(third["tasks"][0]["attempts"], 2)
                self.assertEqual(mocked.call_count, 2)

    def test_runtime_budget_requeues_the_running_task(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "research.sqlite3")
            with patch.object(
                phy_research, "run_investigation",
                side_effect=RuntimeBudgetExhausted("time budget exhausted"),
            ):
                summary = run_autonomous_research(
                    field="classical mechanics", question="newton",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    database=db, memory=False, max_cycles=5, runtime_seconds=30,
                )
            self.assertEqual(summary["stopping_condition"], "runtime budget exhausted")
            self.assertEqual(summary["status"], "paused")
            task = summary["tasks"][0]
            self.assertEqual(task["status"], "queued")
            self.assertEqual(task["attempts"], 1)
            self.assertIsNone(task["investigation_id"])
            with self.assertRaises(ValueError):
                run_autonomous_research(runtime_seconds=0, database=db)
            with self.assertRaises(ValueError):
                run_autonomous_research(max_cycles=21, database=db)
            with self.assertRaisesRegex(ValueError, "Autonomous research run not found"):
                run_autonomous_research(resume_run_id="missing", database=db)

    def test_engine_deadline_cancels_search_and_investigation_checks_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            force, mass, acceleration = _write_force_csv(root / "data")
            data = {"F": force, "m": mass, "a": acceleration}
            engine.set_deadline(0)
            try:
                with self.assertRaises(engine.DiscoveryCancelled):
                    engine.discover(data)
            finally:
                engine.clear_deadline()
            with self.assertRaises(RuntimeBudgetExhausted):
                run_investigation(
                    "Past deadline.", field="classical mechanics", dataset=data,
                    units={"F": "N", "m": "kg", "a": "m/s^2"}, outputs=["F"],
                    database=str(Path(directory) / "research.sqlite3"), memory=False,
                    deadline=time.monotonic() - 1,
                )
            # A cancelled run does not leave a partial investigation behind.
            self.assertEqual(
                ResearchRepository(
                    str(Path(directory) / "research.sqlite3")
                ).history(), []
            )

    def test_new_run_does_not_duplicate_a_completed_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_force_csv(root / "data")
            db = str(root / "research.sqlite3")
            first = run_autonomous_research(
                field="classical mechanics", question="newton",
                data_directory=str(root / "data"), simulate_missing=False,
                database=db, memory=False, max_cycles=5, runtime_seconds=120,
                max_follow_ups=1,
            )
            self.assertEqual(first["status"], "completed")
            second = run_autonomous_research(
                field="classical mechanics", question="newton",
                data_directory=str(root / "data"), simulate_missing=False,
                database=db, memory=False, max_cycles=5, runtime_seconds=120,
            )
            self.assertEqual(second["tasks"], [])
            self.assertEqual(second["status"], "completed")
            self.assertIn("no eligible", second["stopping_condition"])
            markdown = render_autonomous_markdown(second)
            self.assertIn("No eligible reviewed", markdown)

    def test_evidence_selection_failure_is_recorded_per_task(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "research.sqlite3")
            with patch.object(
                phy_research, "_autonomous_selection", side_effect=OSError("disk error")
            ):
                summary = run_autonomous_research(
                    field="electromagnetism", question="ohm",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    database=db, memory=False, max_cycles=1, runtime_seconds=30,
                )
            self.assertEqual(summary["status"], "failed")
            task = summary["tasks"][0]
            self.assertEqual(task["status"], "failed")
            self.assertIn("disk error", task["error"])
            self.assertFalse(task["retryable"])
            self.assertEqual(task["selection_kind"], "selection_error")
            stored = ResearchRepository(db).get_autonomous_run(summary["autonomous_run_id"])
            self.assertEqual(stored["status"], "failed")
            self.assertEqual(stored["tasks"][0]["status"], "failed")

    def test_claim_autonomous_task_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = ResearchRepository(str(root / "research.sqlite3"))
            repository.create_autonomous_run(
                "run-1", "electromagnetism", {"seed": 42},
                [{"claim_id": "ohms-law", "question": "check ohm"}],
            )
            self.assertTrue(repository.claim_autonomous_task("run-1", 0))
            self.assertFalse(repository.claim_autonomous_task("run-1", 0))
            run = repository.get_autonomous_run("run-1")
            self.assertEqual(run["tasks"][0]["status"], "running")
            self.assertEqual(run["tasks"][0]["attempts"], 1)

    def test_follow_up_uses_only_new_dataset_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_force_csv(root / "first")
            db = str(root / "research.sqlite3")
            first = run_autonomous_research(
                field="classical mechanics", question="newton",
                data_directory=str(root), recursive=True, simulate_missing=False,
                database=db, memory=False, max_cycles=1, runtime_seconds=60,
                max_follow_ups=1,
            )
            self.assertEqual(first["tasks"][0]["status"], "completed")
            self.assertEqual(first["tasks"][1]["status"], "queued")
            _write_force_csv(root / "second", seed=2)
            resumed = run_autonomous_research(
                resume_run_id=first["autonomous_run_id"], max_cycles=3,
                runtime_seconds=60, database=db, memory=False, max_follow_ups=1,
            )
            follow_up = resumed["tasks"][1]
            self.assertEqual(follow_up["task_kind"], "follow_up")
            self.assertEqual(follow_up["status"], "completed")
            self.assertEqual(follow_up["selection_kind"], "local_csv")
            report = ResearchRepository(db).get_investigation(follow_up["investigation_id"])
            external = report["dataset"]["provenance"]["external_provenance"]
            self.assertEqual(len(external["source_files"]), 1)
            self.assertEqual(Path(external["source_files"][0]).parent.name, "second")
            self.assertEqual(len(external["source_file_digests"]), 1)

    def test_remote_csv_url_is_fetched_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_bytes = (
                "F [N],m [kg],a [m/s^2]\n"
                + "\n".join(f"{i + 1},1,{i + 1}" for i in range(20))
                + "\n"
            ).encode("utf-8")

            class Response:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, size=-1):
                    return csv_bytes[:size] if size and size > 0 else csv_bytes

            url = "https://example.org/force.csv"
            with patch("urllib.request.urlopen", return_value=Response()):
                summary = run_autonomous_research(
                    field="classical mechanics", question="newton",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    dataset_urls=[url], database=str(root / "research.sqlite3"),
                    memory=False, max_cycles=1, runtime_seconds=60, max_follow_ups=0,
                )
            task = summary["tasks"][0]
            self.assertEqual(task["selection_kind"], "remote_csv")
            self.assertEqual(task["data_kind"], "user_provided_unclassified")
            report = ResearchRepository(str(root / "research.sqlite3")).get_investigation(
                task["investigation_id"]
            )
            external = report["dataset"]["provenance"]["external_provenance"]
            self.assertEqual(external["url"], url)
            self.assertEqual(external["data_kind"], "user_provided_unclassified")
            self.assertEqual(len(external["source_files_sha256"]), 64)
            markdown = phy_research.render_markdown(report)
            self.assertIn("Evidence class: `user_provided_unclassified`", markdown)
            self.assertIn(url, markdown)

    def test_remote_network_failure_retries_once_then_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "research.sqlite3")
            url = "https://example.org/force.csv"
            with patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError("offline"),
            ) as mocked:
                first = run_autonomous_research(
                    field="classical mechanics", question="newton",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    dataset_urls=[url], database=db, memory=False,
                    max_cycles=1, runtime_seconds=30, max_follow_ups=0,
                )
                self.assertEqual(first["tasks"][0]["status"], "inconclusive")
                self.assertTrue(first["tasks"][0]["retryable"])
                self.assertIn("network error", first["tasks"][0]["detail"])
                second = run_autonomous_research(
                    resume_run_id=first["autonomous_run_id"], max_cycles=1,
                    runtime_seconds=30, database=db, memory=False, max_follow_ups=0,
                )
                self.assertEqual(second["tasks"][0]["attempts"], 2)
                self.assertEqual(second["tasks"][0]["status"], "inconclusive")
                third = run_autonomous_research(
                    resume_run_id=first["autonomous_run_id"], max_cycles=1,
                    runtime_seconds=30, database=db, memory=False, max_follow_ups=0,
                )
                self.assertEqual(third["tasks"][0]["attempts"], 2)
                self.assertEqual(mocked.call_count, 2)
            with self.assertRaises(ValueError):
                run_autonomous_research(dataset_urls=["http://example.org/f.csv"], database=db)

    def test_investigation_markdown_shows_evidence_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = run_autonomous_research(
                field="electromagnetism", question="ohm",
                data_directory=str(root / "empty"), simulate_missing=True,
                database=str(root / "research.sqlite3"), memory=False,
                max_cycles=1, runtime_seconds=60, max_follow_ups=0,
            )
            report = ResearchRepository(str(root / "research.sqlite3")).get_investigation(
                summary["tasks"][0]["investigation_id"]
            )
            markdown = phy_research.render_markdown(report)
            self.assertIn("Evidence class: `simulated`", markdown)
            self.assertIn("Simulated data, not experimental evidence", markdown)
            self.assertIn("Caller-declared independent validation: `false`", markdown)

    def test_cli_autonomous_runs_and_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_force_csv(root / "data")
            out = root / "out"
            args = [
                "research", "autonomous", "--field", "classical mechanics",
                "--question", "newton", "--data-dir", str(root / "data"),
                "--no-simulate", "--max-cycles", "2", "--runtime-seconds", "120",
                "--max-follow-ups", "0", "--db", str(root / "research.sqlite3"),
                "--no-memory", "--out-dir", str(out), "--verbose",
            ]
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                return_code = main(args)
            text = buffer.getvalue()
            self.assertEqual(return_code, 0)
            self.assertIn("[selection]", text)
            self.assertIn("Saved autonomous run", text)
            self.assertEqual(len(list(out.glob("autonomous_*.md"))), 1)
            self.assertEqual(len(list(out.glob("autonomous_*.json"))), 1)
            self.assertEqual(len(list(out.glob("phy_research_*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
