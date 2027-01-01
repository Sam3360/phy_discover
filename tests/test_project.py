import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from phy_project import (
    ResearchProjectRepository,
    analyse_question,
    create_research_project,
    render_project_json,
    render_project_markdown,
    run_research_project,
)
from phy_research import main


class ResearchProjectTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
