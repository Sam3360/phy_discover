import json
import tempfile
import unittest
from pathlib import Path

import phy_workflow_project as project


class ProjectPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temp.name) / "research.sqlite3")
        self.store = project.ProjectStore.from_path(self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_plan_persistence_and_dependencies(self):
        analysis = project.analyze_question(
            "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?", "classical mechanics"
        )
        project_id, analysis, task_ids = self.store.plan_from_question(
            "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?",
            "classical mechanics", analysis=analysis,
        )
        state = self.store.project_state(project_id)
        self.assertEqual(len(state["tasks"]), 4)
        task_types = {task["task_type"] for task in state["tasks"]}
        self.assertEqual(task_types, {"research", "computational", "simulation", "experimental"})
        by_type = {task["task_type"]: task for task in state["tasks"]}
        self.assertEqual(by_type["computational"]["depends_on"], [by_type["research"]["task_id"]])
        self.assertIn(by_type["research"]["task_id"], by_type["simulation"]["depends_on"])
        self.assertIn(by_type["computational"]["task_id"], by_type["simulation"]["depends_on"])
        self.assertEqual(by_type["experimental"]["depends_on"], [by_type["research"]["task_id"]])
        ready, waiting = self.store.ready_tasks(project_id)
        self.assertEqual([task["task_type"] for task in ready], ["research"])
        # Re-opening the same database preserves state.
        reopened = project.ProjectStore.from_path(self.db)
        self.assertEqual(reopened.get_project(project_id)["question"],
                         "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?")
        self.assertEqual(len(reopened.list_tasks(project_id)), 4)

    def test_claim_once_recovery_and_retry(self):
        project_id, _, task_ids = self.store.plan_project("test question", "general")
        task = self.store.list_tasks(project_id)[0]
        claimed = self.store.claim_task(task["task_id"])
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["status"], "running")
        self.assertIsNone(self.store.claim_task(task["task_id"]))
        with self.store.repository.connect() as db:
            db.execute(
                "UPDATE workflow_tasks SET status='running', started_at='2026-01-01T00:00:00+00:00' "
                "WHERE task_id=? AND status='queued'",
                (task["task_id"],),
            )
        recovered = self.store.recover_interrupted(project_id)
        self.assertEqual(recovered, [task["task_id"]])
        self.assertEqual(self.store.get_task(task["task_id"])["status"], "queued")
        # Executor exception is retried with max_attempts then fails without disappearing.
        def broken_executor(task_dict, context):
            raise RuntimeError("transient provider failure")

        result = self.store.execute_task(task["task_id"], broken_executor)
        self.assertEqual(result["status"], "queued")
        self.assertEqual(self.store.get_task(task["task_id"])["attempts"], 1)
        results = [result]
        for _ in range(4):
            if results[-1]["status"] == "failed":
                break
            results.append(self.store.execute_task(task["task_id"], broken_executor))
        self.assertEqual(results[-1]["status"], "failed")
        self.assertEqual(self.store.get_task(task["task_id"])["status"], "failed")

    def test_planning_budget_requeues_task(self):
        project_id, _, _ = self.store.plan_project("bounded question", "general")
        called = []

        def budget_executor(task, context):
            called.append(task["task_id"])
            raise project.PlanningBudgetExhausted("out of time")

        result = self.store.run_bounded(
            project_id, {"research": budget_executor}, max_tasks=5, runtime_seconds=10
        )
        self.assertEqual(result["stopped_reason"], "runtime_budget")
        self.assertEqual(len(called), 1)
        task = [item for item in self.store.list_tasks(project_id) if item["task_type"] == "research"][0]
        self.assertEqual(task["status"], "queued")

    def test_task_type_criteria_are_extensible(self):
        def custom_criteria(outcome):
            return [{"id": "has_payload", "description": "Payload exists", "mandatory": True,
                     "passed": bool(outcome.get("payload")), "detail": "", "evidence_required": "payload"}]

        project.register_task_type("custom", "test-only task type", custom_criteria)
        try:
            self.assertFalse(project.evaluate_completion("custom", {})["met"])
            self.assertTrue(project.evaluate_completion("custom", {"payload": True})["met"])
            names = {item["name"] for item in project.task_type_catalogue()}
            self.assertIn("custom", names)
        finally:
            project.TASK_TYPE_REGISTRY.pop("custom", None)
        self.assertNotIn("custom", {item["name"] for item in project.task_type_catalogue()})

    def test_evidence_independence_rules(self):
        qualifying = {
            "data_kind": "observed", "independent_validation": True,
            "source_url": "https://example.invalid/measurements.csv",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "provenance": {"source": "Example metrology lab", "url": "https://example.invalid/measurements.csv"},
        }
        self.assertTrue(project.is_independent_experimental_evidence(qualifying))
        for bad in (
            {**qualifying, "independent_validation": False},
            {**qualifying, "data_kind": "catalogue"},
            {**qualifying, "data_kind": "simulated", "computational_evidence": True},
            {**qualifying, "derived_from_model": True},
            {**qualifying, "provenance": {}, "source_url": ""},
            {**qualifying, "provenance": {"source": "no url"}, "source_url": "", "url": ""},
            {**qualifying, "retrieved_at": None, "provenance": {"source": "no time"}},
        ):
            self.assertFalse(project.is_independent_experimental_evidence(bad), bad)

    def test_completion_criteria_and_never_complete_experimental_from_model(self):
        computational = {
            "computational": {
                "kind": "model_analysis", "model_id": "test.model",
                "model": {"equations": [{"name": "e", "expression": "x = 1", "kind": "algebraic"}]},
                "solver": {"method": "rk45", "tolerances": {"rtol": 1e-6}},
                "validation": {"checks": [{"name": "independent", "status": "passed"}]},
                "evidence": {"data_kind": "simulated", "computational_evidence": True,
                             "independent_validation": False},
            },
            "evidence": [{"data_kind": "simulated", "computational_evidence": True,
                          "independent_validation": False}],
        }
        simulation = {
            "simulation": {
                "status": "analysis_complete",
                "solver": {"method": "bounded_parameter_sweep", "tolerances": {"max_evaluations": 4}},
                "validation": {"checks": [{"name": "sweep", "status": "passed"}]},
                "evidence": {"data_kind": "simulated", "computational_evidence": True,
                             "independent_validation": False},
            },
            "evidence": [{"data_kind": "simulated", "computational_evidence": True,
                          "independent_validation": False}],
        }
        self.assertTrue(project.evaluate_completion("computational", computational)["met"])
        self.assertTrue(project.evaluate_completion("simulation", simulation)["met"])
        combined = {
            "evidence": computational["evidence"] + simulation["evidence"],
            "computational": computational["computational"],
            "simulation": simulation["simulation"],
        }
        exp_result = project.evaluate_completion("experimental", combined)
        self.assertFalse(exp_result["met"])
        self.assertIn("independent_experimental_evidence", exp_result["failed_criteria"])
        self.assertIn("provenance_verified", exp_result["failed_criteria"])
        self.assertIn("not_derived_from_model", exp_result["failed_criteria"])
        downloaded = {
            "evidence": [{
                "data_kind": "observed", "independent_validation": False,
                "source_url": "https://example.invalid/data", "retrieved_at": "2026-01-01T00:00:00+00:00",
            }],
        }
        self.assertFalse(project.evaluate_completion("experimental", downloaded)["met"])
        qualified = {
            "experimental": {"evaluated": True, "required_measurements": ["x (m)"]},
            "evidence": [{
                "data_kind": "observed", "independent_validation": True,
                "source_url": "https://example.invalid/independent",
                "retrieved_at": "2026-01-01T00:00:00+00:00",
                "provenance": {"source": "fixture", "url": "https://example.invalid/independent"},
            }],
        }
        self.assertTrue(project.evaluate_completion("experimental", qualified)["met"])

    def test_run_bounded_and_report_rendering(self):
        project_id, analysis, _ = self.store.plan_from_question(
            "What is the period of a simple pendulum?", "classical mechanics"
        )

        def research_executor(task, context):
            return {
                "status": "complete",
                "research": {
                    "searches": [{"method": "local", "provider": "test", "retrieved_at": "2026-01-01T00:00:00+00:00"}],
                    "knowledge": [], "literature": [], "datasets": [],
                    "coverage_notes": ["Test-only coverage note."],
                },
                "evidence": [], "missing_evidence": [],
            }

        result = self.store.run_bounded(project_id, {"research": research_executor}, max_tasks=1)
        self.assertEqual(result["stopped_reason"], "max_tasks")
        research = [task for task in self.store.list_tasks(project_id) if task["task_type"] == "research"][0]
        self.assertEqual(research["status"], "completed")
        report = self.store.build_report(project_id)
        markdown = project.render_project_markdown(report)
        self.assertIn("Research question and project state", markdown)
        self.assertIn("Experimental validation status", markdown)
        self.assertIn("Task type catalogue", markdown)


class QuestionAnalysisTests(unittest.TestCase):
    def test_extracts_quantities_assumptions_and_limits(self):
        analysis = project.analyze_question(
            "Assuming no damping, does a mass on a spring with m=1 k=4 x0=1 obey simple harmonic motion?",
            "classical mechanics",
        )
        self.assertTrue(analysis["assumptions"])
        self.assertTrue(analysis["numeric_assignments"])
        self.assertTrue(analysis["coverage_limits"])
        self.assertIn("testable", analysis)
        self.assertTrue(any(item["model_id"] == "mechanics.harmonic_oscillator"
                            for item in analysis["candidate_models"]))


if __name__ == "__main__":
    unittest.main()
