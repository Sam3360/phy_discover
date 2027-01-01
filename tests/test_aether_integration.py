import contextlib
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

from phy_aether import (
    AetherAdapter,
    AetherError,
    AetherUnavailable,
    main as aether_cli,
    make_request,
    validate_request,
    validate_response,
)
from phy_project import (
    ResearchProjectRepository,
    create_research_project,
    run_research_project,
)
from phy_research import main as research_main


class FakeResponse:
    def __init__(self, value):
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, *args):
        return self.payload


class FakeAetherAPI:
    def __init__(self, complete_on_submit=True):
        self.complete_on_submit = complete_on_submit
        self.submissions = 0
        self.payloads = []
        self.experiments = []
        self.fail_path = None

    def open(self, request, timeout=30):
        path = urlparse(request.full_url).path.removeprefix("/api/")
        if self.fail_path == path:
            raise urllib.error.HTTPError(request.full_url, 500, "server failure", {}, None)
        if request.get_method() == "GET" and path == "status":
            return FakeResponse({"version": "0.2.0", "engine": {"state": "running"}})
        if request.get_method() == "GET" and path == "models":
            return FakeResponse([{
                "name": "schwarzschild",
                "parameter": "none",
                "validity": "r > 2M (exterior)",
            }])
        if request.get_method() == "POST" and path == "tasks":
            payload = json.loads(request.data)
            self.submissions += 1
            self.payloads.append(payload)
            if self.complete_on_submit:
                self.experiments.append(self._experiment(payload, "SUCCESS"))
            return FakeResponse({"queued": True, "message": "Queued."})
        if request.get_method() == "GET" and path == "experiments":
            return FakeResponse([
                {key: experiment[key] for key in ("id", "kind", "state", "config", "started_at")}
                for experiment in self.experiments
            ])
        if request.get_method() == "GET" and path.startswith("experiments/"):
            experiment_id = path.split("/", 1)[1]
            row = next(item for item in self.experiments if item["id"] == experiment_id)
            return FakeResponse(row)
        raise AssertionError(f"Unexpected Aether request: {request.get_method()} {path}")

    @staticmethod
    def _experiment(payload, state):
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        return {
            "id": "EXP-test",
            "kind": "theory",
            "state": state,
            "config": {
                "model": payload["model"],
                "values": payload["values"],
                "assumptions": "static and spherical",
                "validity": "exterior solution",
                "limitations": ["mathematical model only"],
            },
            "results": {
                "checks": [{"name": "reference identity", "passed": True}],
                "study": [{"parameter": value, "shadow_b": 5.196} for value in payload["values"]],
            },
            "diagnostics": ["Aether recorded a computational theory experiment."],
            "started_at": now,
            "finished_at": now,
            "conclusion": "Known behaviour reproduced",
            "errors": None,
        }


class AetherAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.token_file = Path(self.temp.name) / "api.token"
        self.token_file.write_text("test-token", encoding="utf-8")
        self.api = FakeAetherAPI()
        self.adapter = AetherAdapter(
            token_file=self.token_file,
            opener=self.api,
            timeout=0.2,
            poll_interval=0.01,
        )
        self.request = make_request(
            "Study Schwarzschild predictions",
            "schwarzschild",
            [0.0],
            "project-1",
            "task-1",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_status_and_capabilities_report_real_api_version_and_models(self):
        status = self.adapter.status()
        self.assertEqual(status["provider_version"], "0.2.0")
        self.assertIn("installed", status)
        capabilities = self.adapter.capabilities()
        self.assertEqual(capabilities["operations"], ["theory"])
        self.assertEqual(capabilities["models"][0]["name"], "schwarzschild")
        self.assertEqual(capabilities["protocol_version"], "1")

    def test_request_validation_rejects_bad_protocol_operation_and_values(self):
        unsupported = dict(self.request, protocol_version="99")
        with self.assertRaisesRegex(ValueError, "protocol version"):
            validate_request(unsupported)
        unsupported = dict(self.request, operation="analyse")
        with self.assertRaisesRegex(ValueError, "only phy_discover theory"):
            validate_request(unsupported)
        invalid = dict(self.request, inputs={"model": "schwarzschild", "values": [float("nan")]})
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_request(invalid)

    def test_successful_theory_execution_preserves_response_and_deduplicates(self):
        first = self.adapter.execute(self.request)
        second = self.adapter.execute(self.request)
        self.assertEqual(first["request_id"], self.request["request_id"])
        self.assertEqual(first["results"]["study"][0]["parameter"], 0.0)
        self.assertEqual(first["provenance"], self.request["provenance"])
        self.assertEqual(first["limitations"], ["mathematical model only"])
        self.assertEqual(first["execution_metadata"]["experiment_id"], "EXP-test")
        self.assertEqual(self.api.submissions, 1)
        self.assertEqual(second["results"], first["results"])
        self.assertTrue(second["execution_metadata"]["aether_request_deduplicated"])

    def test_unsupported_model_is_rejected_without_submission(self):
        request = make_request("Try unsupported model", "kerr", [0.2], "p", "t")
        with self.assertRaisesRegex(AetherError, "does not support"):
            self.adapter.execute(request)
        self.assertEqual(self.api.submissions, 0)

    def test_explicit_rerun_is_a_distinct_request_and_is_forwarded_to_aether(self):
        ordinary = self.request
        rerun_request = make_request(
            "Study Schwarzschild predictions",
            "schwarzschild",
            [0.0],
            "project-1",
            "task-1",
            rerun=True,
        )
        self.assertNotEqual(ordinary["request_id"], rerun_request["request_id"])
        self.adapter.execute(rerun_request, rerun=True)
        self.assertTrue(self.api.payloads[0]["rerun"])

    def test_bad_provider_version_and_process_failure_are_visible(self):
        self.api.fail_path = "models"
        with self.assertRaisesRegex(AetherError, "returned 500"):
            self.adapter.capabilities()
        self.api.fail_path = None
        self.api.open = lambda request, timeout=30: FakeResponse(
            {"version": "0.3.0", "engine": {"state": "running"}}
        ) if urlparse(request.full_url).path.endswith("/status") else FakeResponse([])
        with self.assertRaisesRegex(AetherError, "unsupported Aether version"):
            self.adapter.capabilities()

    def test_timeout_and_disabled_integration_are_explicit(self):
        api = FakeAetherAPI(complete_on_submit=False)
        adapter = AetherAdapter(token_file=self.token_file, opener=api, timeout=0.05, poll_interval=0.01)
        with self.assertRaisesRegex(AetherUnavailable, "timed out"):
            adapter.execute(self.request)
        disabled = AetherAdapter(token_file=self.token_file, enabled=False)
        self.assertFalse(disabled.status()["available"])
        with self.assertRaisesRegex(AetherUnavailable, "disabled"):
            disabled.capabilities()

    def test_missing_token_and_insecure_remote_url_are_rejected(self):
        missing_token = AetherAdapter(
            base_url="http://127.0.0.1:8765",
            token_file=Path(self.temp.name) / "missing.token",
        )
        self.assertFalse(missing_token.status()["available"])
        with self.assertRaisesRegex(AetherUnavailable, "token is unavailable"):
            missing_token.capabilities()
        with self.assertRaisesRegex(ValueError, "require HTTPS"):
            AetherAdapter(base_url="http://aether.example")

    def test_response_validation_rejects_request_mismatch(self):
        response = self.adapter.execute(self.request)
        response["request_id"] = "different"
        with self.assertRaisesRegex(AetherError, "request_id"):
            validate_response(response, self.request)
        response = self.adapter.execute(self.request)
        response["provider_version"] = "0.3.0"
        with self.assertRaisesRegex(AetherError, "unsupported Aether response version"):
            validate_response(response, self.request)
        response["provider_version"] = "0.2.0"
        response["results"] = {"study": [float("nan")]}
        with self.assertRaisesRegex(AetherError, "invalid structured data"):
            validate_response(response, self.request)


class AetherProjectRoutingTests(unittest.TestCase):
    def _project_with_aether_task(self, database):
        project = create_research_project(
            "Study Schwarzschild spacetime parameter predictions",
            field="relativity",
            database=database,
        )
        repository = ResearchProjectRepository(database)
        project = repository.get_project(project.project_id)
        by_type = {}
        for task in project.tasks:
            by_type.setdefault(task.task_type, []).append(task)
        research = by_type["research"][0]
        repository.update_task(
            research.task_id,
            "completed",
            satisfied={item["id"]: True for item in research.required_assertions},
        )
        for task in by_type["experimental"][:1]:
            repository.update_task(
                task.task_id,
                "completed",
                satisfied={item["id"]: True for item in task.required_assertions},
            )
        computational = by_type["computational"][0]
        request = make_request(
            project.question, "schwarzschild", [0.0], project.project_id, computational.task_id
        )
        repository.set_execution_request(project.project_id, computational.task_id, request)
        return project, repository, computational, request

    @staticmethod
    def _response(request):
        return {
            "protocol_version": "1",
            "request_id": request["request_id"],
            "provider": "aether",
            "provider_version": "0.2.0",
            "status": "completed",
            "operation": "theory",
            "results": {
                "checks": [{"name": "built-in model check", "passed": True}],
                "study": [{"parameter": 0.0, "shadow_b": 5.196}],
            },
            "diagnostics": ["validated model operation"],
            "limitations": ["not an experimental measurement"],
            "provenance": request["provenance"],
            "execution_metadata": {
                "experiment_id": "EXP-linked",
                "started_at": "2027-01-01T00:00:00+00:00",
                "completed_at": "2027-01-01T00:00:01+00:00",
                "state": "SUCCESS",
                "conclusion": "Known behaviour reproduced",
                "assumptions": "static and spherical",
                "validity": "outside the horizon",
            },
        }

    def test_explicit_computational_task_is_delegated_and_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            _, repository, task, request = self._project_with_aether_task(database)
            response = self._response(request)
            with patch("phy_aether.AetherAdapter.execute", return_value=response) as execute:
                first = run_research_project(
                    task.project_id, max_cycles=1, runtime_seconds=5,
                    discover=False, literature=False, database=database,
                )
                completed_task = next(item for item in first.tasks if item.task_id == task.task_id)
                repository.update_task(
                    task.task_id, "running", result=completed_task.result,
                    satisfied=completed_task.satisfied_assertions,
                )
                second = run_research_project(
                    task.project_id, max_cycles=1, runtime_seconds=5,
                    discover=False, literature=False, database=database,
                )
            result = next(item for item in second.tasks if item.task_id == task.task_id)
            self.assertEqual(execute.call_count, 1)
            self.assertEqual(result.status, "inconclusive")
            self.assertEqual(result.result["evidence_class"], "computational")
            self.assertFalse(result.result["validation"]["heldout_validation_recorded"])
            self.assertEqual(result.result["aether_execution"]["experiment_id"], "EXP-linked")
            self.assertEqual(repository.get_aether_execution(request["request_id"])["status"], "completed")
            self.assertTrue(any(item.get("provider") == "aether" for item in second.evidence))

    def test_failed_aether_task_is_recorded_without_crashing_the_project_run(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            project, repository, task, request = self._project_with_aether_task(database)
            with patch("phy_aether.AetherAdapter.execute", side_effect=AetherUnavailable("engine stopped")):
                result = run_research_project(
                    task.project_id, max_cycles=1, runtime_seconds=5,
                    discover=False, literature=False, database=database,
                )
            saved = next(item for item in result.tasks if item.task_id == task.task_id)
            self.assertEqual(saved.status, "failed")
            self.assertIn("engine stopped", saved.failure_reason)
            self.assertEqual(repository.get_aether_execution(request["request_id"])["status"], "failed")
            self.assertIsNotNone(repository.get_project(project.project_id))

    def test_aether_request_can_only_be_attached_to_computational_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            project = create_research_project("Question", database=database)
            repository = ResearchProjectRepository(database)
            project = repository.get_project(project.project_id)
            simulation = next(task for task in project.tasks if task.task_type == "simulation")
            request = make_request("Question", "schwarzschild", [0.0], project.project_id, simulation.task_id)
            with self.assertRaisesRegex(ValueError, "only be attached"):
                repository.set_execution_request(project.project_id, simulation.task_id, request)

    def test_execution_history_is_compact_and_does_not_expose_raw_result_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            project, repository, task, request = self._project_with_aether_task(database)
            repository.begin_aether_execution(request)
            row = repository.recent_aether_executions()
            self.assertEqual(row[0]["project_id"], project.project_id)
            self.assertEqual(row[0]["task_id"], task.task_id)
            self.assertNotIn("response_json", row[0])

    def test_existing_database_migration_adds_request_column_without_losing_project(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            project = create_research_project("Keep this project", database=database)
            repository = ResearchProjectRepository(database)
            with repository.connect() as db:
                db.execute("ALTER TABLE research_tasks DROP COLUMN execution_request_json")
            migrated = ResearchProjectRepository(database).get_project(project.project_id)
            self.assertEqual(migrated.question, "Keep this project")
            self.assertTrue(all(task.execution_request is None for task in migrated.tasks))

    def test_cli_attaches_a_valid_request_and_disabled_status_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "projects.sqlite3")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = research_main([
                    "research", "project", "create",
                    "--question", "Study Schwarzschild", "--db", database,
                ])
            self.assertEqual(result, 0)
            created = json.loads(output.getvalue())
            computational = next(task for task in created["tasks"] if task["task_type"] == "computational")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = research_main([
                    "research", "project", "delegate-aether", created["project_id"],
                    computational["task_id"], "--model", "schwarzschild", "--values", "0",
                    "--db", database,
                ])
            self.assertEqual(result, 0)
            saved = ResearchProjectRepository(database).get_project(created["project_id"])
            delegated = next(item for item in saved.tasks if item.task_id == computational["task_id"])
            self.assertEqual(delegated.execution_request["operation"], "theory")
            self.assertFalse(delegated.execution_request["parameters"]["rerun"])
            first_request_id = delegated.execution_request["request_id"]
            with contextlib.redirect_stdout(io.StringIO()):
                result = research_main([
                    "research", "project", "delegate-aether", created["project_id"],
                    computational["task_id"], "--model", "schwarzschild", "--values", "0",
                    "--rerun", "--db", database,
                ])
            self.assertEqual(result, 0)
            saved = ResearchProjectRepository(database).get_project(created["project_id"])
            delegated = next(item for item in saved.tasks if item.task_id == computational["task_id"])
            self.assertTrue(delegated.execution_request["parameters"]["rerun"])
            self.assertNotEqual(delegated.execution_request["request_id"], first_request_id)

        with patch.dict(os.environ, {"PHY_DISCOVER_AETHER_ENABLED": "false"}):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = aether_cli(["status"])
            self.assertEqual(result, 0)
            self.assertFalse(json.loads(output.getvalue())["available"])


if __name__ == "__main__":
    unittest.main()
