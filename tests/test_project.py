import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phy_project import (
    ResearchProjectRepository,
    analyse_question,
    create_research_project,
    render_project_json,
    render_project_markdown,
    run_research_project,
    validate_project_hypotheses,
)
from phy_research import ResearchRepository, main
from phy_datasets import DatasetPayload


class ResearchProjectTests(unittest.TestCase):
    def test_unfamiliar_question_generates_structured_quantities(self):
        analysis = analyse_question(
            "How does crystal defect density affect thermal conductivity?",
            field="general",
        )
        self.assertIn("crystal defect density", analysis["measurable_variables"][0]["name"]
                      if analysis["measurable_variables"] else "")
        self.assertEqual(analysis["candidate_independent_variables"],
                         ["crystal defect density"])
        self.assertEqual(analysis["candidate_dependent_variables"],
                         ["thermal conductivity"])
        self.assertTrue(analysis["ambiguities"])

    def test_question_analysis_is_structured_and_does_not_invent_units(self):
        analysis = analyse_question(
            "Investigate the relationship between an unknown signal and time",
            field="general",
        )
        self.assertEqual(analysis["original_question"],
                         "Investigate the relationship between an unknown signal and time")
        self.assertIn("ambiguities", analysis)
        self.assertTrue(analysis["ambiguities"])
        self.assertTrue(analysis["testable_subquestions"])
        self.assertNotIn("N", str(analysis["physical_quantities"]))
        self.assertIn("research_objectives", analysis)
        self.assertIn("evidence_requirements", analysis)
        self.assertIn("feasibility", analysis)

    def test_project_persists_and_resumes_task_results(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project(
                "How does force relate to mass and acceleration?",
                field="classical mechanics",
                database=db,
            )
            project_id = project.project_id
            reloaded = ResearchProjectRepository(db).get_project(project_id)
            self.assertEqual(reloaded.project_id, project_id)
            self.assertEqual(reloaded.field, "classical mechanics")
            self.assertIn("force", reloaded.analysis["physical_quantities"])
            self.assertEqual(len(reloaded.tasks), 5)
            self.assertFalse(ResearchProjectRepository(db).detect_cycles(project_id))

            task = next(task for task in reloaded.tasks
                        if task.task_type == "research")
            repo = ResearchProjectRepository(db)
            repo.update_task(
                task.task_id,
                "inconclusive",
                result={"sources_recorded": False},
                satisfied={"knowledge_searched": True, "sources_documented": False},
                failure_reason="No usable sourced knowledge.",
            )
            resumed = ResearchProjectRepository(db).get_project(project_id)
            saved = next(item for item in resumed.tasks if item.task_id == task.task_id)
            self.assertEqual(saved.status, "inconclusive")
            self.assertEqual(saved.attempts, [])

    def test_dependency_cycle_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project(
                "What is the relationship between voltage and current?",
                field="electromagnetism",
                database=db,
            )
            repo = ResearchProjectRepository(db)
            tasks = repo.get_project(project.project_id).tasks
            repo.add_task(
                project.project_id,
                "simulation",
                "Cycle A",
                "Test dependency cycle",
                dependencies=[tasks[0].task_id],
            )
            cycle_project = repo.get_project(project.project_id)
            cycle_tasks = {task.title: task for task in cycle_project.tasks}
            cycle_task = cycle_tasks["Cycle A"]
            with repo.connect() as db_conn:
                db_conn.execute(
                    "INSERT OR IGNORE INTO research_task_dependencies "
                    "(task_id,dependency_task_id) VALUES (?,?)",
                    (tasks[0].task_id, cycle_task.task_id),
                )
            self.assertTrue(repo.detect_cycles(project.project_id))

    def test_bounded_project_loop_executes_without_external_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            project = create_research_project(
                "How does force relate to mass and acceleration?",
                field="classical mechanics",
                database=db,
            )
            executed = run_research_project(
                project.project_id,
                max_cycles=5,
                runtime_seconds=30,
                discover=False,
                literature=False,
                database=db,
                seed=7,
            )
            self.assertIn(executed.status, ("completed", "inconclusive"))
            self.assertTrue(executed.tasks)
            research = next(task for task in executed.tasks if task.task_type == "research")
            self.assertIn(research.status, ("completed", "inconclusive"))
            repo = ResearchProjectRepository(db)
            resumed = run_research_project(
                project.project_id,
                max_cycles=2,
                runtime_seconds=30,
                discover=False,
                literature=False,
                database=db,
                seed=7,
                resume=True,
            )
            self.assertEqual(resumed.project_id, project.project_id)
            self.assertTrue(repo.get_project(project.project_id).history)

    def test_computation_schedules_resumable_fixed_prediction_falsification(self):
        class FakeRegistry:
            def __init__(self, payloads, candidates):
                self.payloads = payloads
                self.candidates = candidates

            def search(self, query, providers=None, limit=None, require_variables=True):
                return {
                    "query": {"question": query.question},
                    "candidates": [
                        {
                            "candidate": candidate,
                            "assessment": {"decision": "accepted", "score": 1.0},
                        }
                        for candidate in self.candidates
                    ],
                    "errors": [],
                }

            def fetch(self, candidate, cache_dir=None):
                return self.payloads[candidate["dataset_id"]]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            x_development = np.linspace(1.0, 40.0, 80)
            development = {"x": x_development, "y": 2.0 * x_development}
            x_validation = np.linspace(100.0, 139.0, 80)
            project = create_research_project(
                "How does x relate to y?", database=db
            )
            candidates = []
            payloads = {}
            for dataset_id, url, validation_data, raw in (
                (
                    "development-fixture",
                    "https://example.test/development.csv",
                    development,
                    b"deterministic development observations",
                ),
                (
                    "overlapping-validation-fixture",
                    "https://example.test/overlap.csv",
                    development,
                    b"same observations, distinct bytes",
                ),
                (
                    "distinct-validation-fixture",
                    "https://example.test/validation.csv",
                    {"x": x_validation, "y": 3.0 * x_validation},
                    b"distinct deterministic validation fixture",
                ),
            ):
                candidate = {
                    "provider_id": "test-provider",
                    "dataset_id": dataset_id,
                    "title": "Synthetic validation test fixture",
                    "description": "Software test fixture only.",
                    "url": url,
                    "license": "test-only",
                    "attribution": "test fixture",
                    "variables": {"x": {"unit": "m"}, "y": {"unit": "m"}},
                    "measurement_type": "simulated",
                    "keywords": ["x", "y"],
                    "metadata": {},
                }
                candidates.append(candidate)
                payloads[dataset_id] = DatasetPayload(
                    dataset=validation_data,
                    units={"x": "m", "y": "m"},
                    content_sha256=hashlib.sha256(raw).hexdigest(),
                    retrieved_at="2027-01-01T00:00:00+00:00",
                    url=url,
                    raw_bytes=raw,
                    data_kind="simulated",
                    license="test-only",
                    attribution="test fixture",
                )
            # The first budget ends immediately after computation. The newly
            # scheduled validation task must survive and use the persisted model
            # result when resumed under a fresh invocation budget.
            with patch(
                "phy_project.default_registry",
                return_value=FakeRegistry(payloads, candidates),
            ):
                project = run_research_project(
                    project.project_id,
                    max_cycles=3,
                    runtime_seconds=60,
                    discover=True,
                    literature=False,
                    database=db,
                    seed=17,
                )
            validation = next(
                (task for task in project.tasks if task.task_type == "validation"),
                None,
            )
            self.assertIsNotNone(validation)
            self.assertEqual(validation.status, "queued")
            computation = next(task for task in project.tasks if task.task_type == "computational")
            self.assertIn(computation.task_id, validation.dependencies)
            self.assertTrue(computation.result["hypotheses"])
            self.assertEqual(
                computation.result["provider"]["selected_candidate"]["candidate"]["dataset_id"],
                "development-fixture",
            )

            with patch(
                "phy_project.default_registry",
                return_value=FakeRegistry(payloads, candidates),
            ):
                resumed = run_research_project(
                    project.project_id,
                    max_cycles=1,
                    runtime_seconds=60,
                    discover=True,
                    literature=False,
                    database=db,
                    seed=17,
                    resume=True,
                )
            validation = next(
                task for task in resumed.tasks if task.task_type == "validation"
            )
            self.assertEqual(validation.status, "completed")
            self.assertTrue(validation.result["validation_run_id"])
            self.assertGreater(validation.result["outcomes"]["contradicting"], 0)
            self.assertEqual(
                validation.result["dataset"]["dataset_id"],
                "distinct-validation-fixture",
                validation.result["dataset_search"],
            )
            self.assertEqual(
                [
                    item["dataset_id"]
                    for item in validation.result["dataset_search"]["rejected"]
                ],
                ["development-fixture", "overlapping-validation-fixture"],
            )
            validation_evidence = [
                item for item in resumed.evidence
                if item.get("role") == "heldout_validation"
            ]
            self.assertTrue(validation_evidence)
            self.assertTrue(all(
                item["independence_assessment"]["status"] != "independent"
                for item in validation_evidence
            ))
            self.assertEqual(
                len([task for task in resumed.tasks if task.task_type == "validation"]),
                1,
            )

    def test_validation_without_discovery_is_explicitly_inconclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            x = np.linspace(1.0, 40.0, 80)
            project = create_research_project("How does x relate to y?", database=db)
            project = run_research_project(
                project.project_id,
                max_cycles=4,
                runtime_seconds=60,
                discover=False,
                literature=False,
                database=db,
                dataset={"x": x, "y": 2.0 * x},
                units={"x": "m", "y": "m"},
                dataset_provenance={
                    "data_kind": "simulated",
                    "source": "deterministic software fixture",
                },
                outputs=["y"],
                seed=19,
            )
            validation = next(
                task for task in project.tasks if task.task_type == "validation"
            )
            self.assertEqual(validation.status, "inconclusive")
            self.assertEqual(validation.result["dataset_search"]["status"], "disabled")
            self.assertIn("no independent evidence", validation.result["no_validation_reason"])
            self.assertFalse(any(
                item.get("role") == "heldout_validation"
                for item in project.evidence
            ))

    def test_reports_are_versioned_and_deterministically_rendered(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project(
                "Investigate orbital period scaling",
                field="astrophysics",
                database=db,
            )
            payload = render_project_json(project)
            markdown = render_project_markdown(project)
            self.assertEqual(payload["schema"], "phy-discover-research-project/v1")
            self.assertEqual(payload["project_id"], project.project_id)
            self.assertIn("Task graph", markdown)
            self.assertIn("Scientific limitations", markdown)

    def test_project_evidence_is_idempotent_and_migrates_existing_json(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project("Question", database=db)
            repository = ResearchProjectRepository(db)
            record = {
                "evidence_class": "simulated",
                "dataset": {"sha256": "fixture-hash"},
                "outcome": "model_development_only",
            }
            first = repository.record_evidence(project.project_id, record)
            second = repository.record_evidence(project.project_id, record)
            self.assertEqual(first["evidence_id"], second["evidence_id"])
            self.assertEqual(len(repository.get_project(project.project_id).evidence), 1)

            legacy = [{"evidence_class": "catalogue", "dataset": {"sha256": "legacy"}}]
            with repository.connect() as connection:
                connection.execute(
                    "UPDATE research_projects SET evidence_json=? WHERE project_id=?",
                    (json.dumps(legacy), project.project_id),
                )
                connection.execute("DROP TABLE research_project_evidence")
            migrated = ResearchProjectRepository(db).get_project(project.project_id)
            self.assertEqual(len(migrated.evidence), 1)
            self.assertEqual(migrated.evidence[0]["evidence_class"], "catalogue")
            self.assertTrue(migrated.evidence[0]["evidence_id"])

    def test_corrupted_legacy_evidence_is_reported_during_migration(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project("Question", database=db)
            repository = ResearchProjectRepository(db)
            with repository.connect() as connection:
                connection.execute(
                    "UPDATE research_projects SET evidence_json='{' WHERE project_id=?",
                    (project.project_id,),
                )
                connection.execute("DROP TABLE research_project_evidence")
            with self.assertRaises(json.JSONDecodeError):
                ResearchProjectRepository(db)

    def test_fixed_validation_is_persisted_and_never_promotes_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            x = np.linspace(1.0, 20.0, 120)
            development = {"x": x, "y": 2.0 * x}
            project = create_research_project(
                "How does force relate to mass and acceleration?", database=db
            )
            project = run_research_project(
                project.project_id,
                max_cycles=5,
                runtime_seconds=60,
                discover=False,
                literature=False,
                database=db,
                dataset=development,
                units={"x": "m", "y": "m"},
                dataset_provenance={"data_kind": "simulated"},
                outputs=["y"],
                seed=11,
            )
            research = next(task for task in project.tasks if task.task_type == "research")
            self.assertEqual(research.status, "completed")
            self.assertEqual(
                research.result["missing_source_coverage_report"]["status"],
                "no_sources_found",
            )
            computational = next(
                task for task in project.tasks if task.task_type == "computational"
            )
            self.assertEqual(computational.status, "completed")
            self.assertTrue(computational.result["hypotheses"])
            self.assertTrue(any(item.get("role") == "development" for item in project.evidence))
            validation_path = root / "validation.csv"
            with validation_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x", "y"])
                writer.writerows(
                    (float(value + 100.0), float(20.0 * (value + 100.0)))
                    for value in x
                )
            provenance_path = root / "provenance.json"
            provenance_path.write_text(json.dumps({
                "citation": "Synthetic deterministic regression fixture",
                "data_kind": "simulated",
                "independent_validation": False,
                "independence_reason": "Generated only for testing software behavior.",
            }), encoding="utf-8")
            units_path = root / "units.json"
            units_path.write_text(json.dumps({"x": "m", "y": "m"}), encoding="utf-8")
            uncertainty_path = root / "uncertainties.json"
            uncertainty_path.write_text(
                json.dumps({"y": [0.1] * len(x)}), encoding="utf-8"
            )
            output_dir = root / "reports"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "research", "project", "validate", project.project_id,
                    "--dataset", str(validation_path),
                    "--units", str(units_path),
                    "--provenance", str(provenance_path),
                    "--uncertainties", str(uncertainty_path),
                    "--db", db,
                    "--out-dir", str(output_dir),
                    "--seed", "12",
                    "--json",
                ])
            self.assertEqual(code, 0)
            report_path = output_dir / f"phy_project_{project.project_id}.json"
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            evidence = [
                item for item in payload["evidence"]
                if item.get("role") == "heldout_validation"
            ]
            self.assertTrue(evidence)
            self.assertTrue(all(item["evidence_class"] == "simulated" for item in evidence))
            self.assertTrue(all(
                item["independence_assessment"]["status"] == "not_independent"
                for item in evidence
            ))
            self.assertTrue(all(
                item["validation_method"]["method"].startswith("fixed-equation")
                for item in evidence
            ))
            self.assertTrue(any(
                item["uncertainty"]["status"] == "diagnostic_only"
                for item in evidence
            ))
            self.assertTrue(payload["results"]["validation_runs"])
            recovered = ResearchProjectRepository(db).get_project(project.project_id)
            self.assertEqual(len(recovered.evidence), len(payload["evidence"]))
            self.assertFalse(recovered.conclusion["new_physics_claimed"])
            self.assertNotEqual(recovered.conclusion["status"], "supported")

    def test_validation_can_test_a_curated_fixed_model_without_a_new_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "project.sqlite3")
            project = create_research_project(
                "Does the invariant mass squared of two opposite-sign muons equal "
                "E2 - px2 - py2 - pz2?",
                field="particle physics",
                database=db,
            )
            model_id = "four-momentum-invariant-mass"
            investigation_id = "fixed-catalog-equation-fixture"
            catalog_relation = {
                "lhs": {"M2": 1},
                "rhs": [
                    {"coefficient": 1, "powers": {"E2": 1}},
                    {"coefficient": -1, "powers": {"px2": 1}},
                    {"coefficient": -1, "powers": {"py2": 1}},
                    {"coefficient": -1, "powers": {"pz2": 1}},
                ],
            }
            ResearchRepository(db).save_investigation({
                "id": investigation_id,
                "created_at": "2025-01-01T00:00:00Z",
                "question": project.question,
                "field": project.field,
                "status": "inconclusive",
                "hypotheses": [],
                "background": [{
                    "id": model_id,
                    "title": "Invariant mass from the total four-momentum",
                    "relation": catalog_relation,
                    "source": {"title": "Deterministic test-fixture catalog entry"},
                }],
                "validation": {
                    "catalog_model_comparisons": [{
                        "id": model_id,
                        "relation": "M2 = E2 - px2 - py2 - pz2",
                    }],
                },
            })
            computational = next(
                task for task in project.tasks if task.task_type == "computational"
            )
            ResearchProjectRepository(db).update_task(
                computational.task_id,
                "completed",
                result={"investigation_id": investigation_id, "hypotheses": []},
            )
            values = np.linspace(1.0, 10.0, 20)
            energy = values + 100.0
            px, py, pz = 0.1 * energy, 0.2 * energy, 0.3 * energy
            validation_dataset = {
                "M2": energy ** 2 - px ** 2 - py ** 2 - pz ** 2,
                "E2": energy ** 2,
                "px2": px ** 2,
                "py2": py ** 2,
                "pz2": pz ** 2,
            }
            validated = validate_project_hypotheses(
                project.project_id,
                validation_dataset,
                units={name: "GeV^2" for name in ("M2", "E2", "px2", "py2", "pz2")},
                provenance={
                    "citation": "Deterministic software test fixture",
                    "data_kind": "simulated",
                    "independent_validation": False,
                    "independence_reason": "Generated only for testing software behavior.",
                },
                database=db,
                seed=22,
            )
            self.assertTrue(validated.results["validation_runs"])
            known_model_results = [
                item for item in validated.results["validation_runs"][-1]["validation_results"]
                if item["relation"] == "M2 = E2 - px2 - py2 - pz2"
            ]
            self.assertTrue(known_model_results)
            self.assertEqual(known_model_results[0]["outcome"], "supporting")
            evidence = [
                item for item in validated.evidence
                if item.get("role") == "heldout_validation"
            ]
            self.assertTrue(evidence)
            self.assertTrue(all(item["evidence_class"] == "simulated" for item in evidence))
            self.assertTrue(all(
                item["independence_assessment"]["status"] == "not_independent"
                for item in evidence
            ))
            self.assertTrue(all(
                item["hypothesis"]["origin"] == "curated_catalog_model"
                for item in evidence
            ))
            self.assertEqual(
                validated.conclusion["status"], "insufficient_independent_evidence"
            )

    def test_cli_question_command_creates_project_and_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            out = root / "reports"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "research", "question",
                    "--question", "How does voltage relate to current?",
                    "--field", "electromagnetism",
                    "--no-discover",
                    "--no-literature",
                    "--max-cycles", "5",
                    "--runtime-seconds", "30",
                    "--db", db,
                    "--out-dir", str(out),
                ])
            self.assertIn(code, (0, 2))
            reports = list(out.glob("phy_project_*.json"))
            self.assertEqual(len(reports), 1)
            payload = json.loads(reports[0].read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "phy-discover-research-project/v1")

    def test_project_question_cli_can_disable_literature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "research", "project", "question",
                    "--question", "How does voltage relate to current?",
                    "--field", "electromagnetism",
                    "--no-discover",
                    "--no-literature",
                    "--max-cycles", "2",
                    "--runtime-seconds", "30",
                    "--db", db,
                    "--out-dir", str(root / "reports"),
                ])
            self.assertIn(code, (0, 2))
            projects = ResearchProjectRepository(db).list_projects(limit=1)
            self.assertEqual(len(projects), 1)
            project = ResearchProjectRepository(db).get_project(projects[0]["project_id"])
            research = next(task for task in project.tasks if task.task_type == "research")
            self.assertEqual(research.status, "completed")
            self.assertFalse(research.result["literature_metadata_attempted"])

    def test_cli_question_accepts_a_local_dataset_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = str(root / "project.sqlite3")
            data_path = root / "development.csv"
            with data_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x", "y"])
                writer.writerows((value, 2 * value) for value in range(1, 41))
            units_path = root / "units.json"
            units_path.write_text(json.dumps({"x": "m", "y": "m"}), encoding="utf-8")
            provenance_path = root / "provenance.json"
            provenance_path.write_text(
                json.dumps({"data_kind": "simulated"}), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "research", "question",
                    "--question", "How does force relate to mass and acceleration?",
                    "--field", "classical mechanics",
                    "--dataset", str(data_path),
                    "--units", str(units_path),
                    "--provenance", str(provenance_path),
                    "--outputs", "y",
                    "--no-discover",
                    "--no-literature",
                    "--max-cycles", "5",
                    "--runtime-seconds", "30",
                    "--db", db,
                    "--out-dir", str(root / "reports"),
                ])
            self.assertIn(code, (0, 2))
            project_id = ResearchProjectRepository(db).list_projects(limit=1)[0]["project_id"]
            project = ResearchProjectRepository(db).get_project(project_id)
            computational = next(
                task for task in project.tasks if task.task_type == "computational"
            )
            self.assertEqual(computational.status, "completed")
            self.assertTrue(computational.result["hypotheses"])


if __name__ == "__main__":
    unittest.main()
