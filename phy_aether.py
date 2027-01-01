"""Optional adapter for Aether's authenticated local HTTP API."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import numbers
import os
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


PROTOCOL_VERSION = "1"
SUPPORTED_AETHER_VERSION = (0, 2)
MAX_THEORY_VALUES = 20


class AetherError(RuntimeError):
    """Aether is unavailable, incompatible, or returned an invalid result."""


class AetherUnavailable(AetherError):
    pass


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stable_request_id(request: dict) -> str:
    payload = {key: value for key, value in request.items() if key != "request_id"}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def make_request(question: str, model: str, values: list[float],
                 project_id: str, task_id: str, rerun: bool = False,
                 rerun_key: str | None = None) -> dict:
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, numbers.Real) for value in values
    ):
        raise ValueError("Aether theory values must be finite numbers")
    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Aether theory values must be finite numbers") from exc
    request = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": "",
        "source": "phy_discover",
        "operation": "theory",
        "question": str(question),
        "inputs": {"model": model, "values": values},
        "parameters": (
            {"rerun": True, "rerun_key": rerun_key or uuid.uuid4().hex}
            if rerun else {"rerun": False}
        ),
        "constraints": {},
        "provenance": {"project_id": project_id, "task_id": task_id},
    }
    request["request_id"] = _stable_request_id(request)
    validate_request(request)
    return request


def validate_request(request: object) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Aether request must be a JSON object")
    if request.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"unsupported Aether protocol version: {request.get('protocol_version')!r}")
    if request.get("source") != "phy_discover" or request.get("operation") != "theory":
        raise ValueError("Aether protocol v1 supports only phy_discover theory requests")
    if not isinstance(request.get("request_id"), str) or not request["request_id"]:
        raise ValueError("Aether request_id is required")
    if not isinstance(request.get("question"), str) or not request["question"].strip():
        raise ValueError("Aether request question is required")
    inputs = request.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Aether request inputs must be an object")
    model = inputs.get("model")
    values = inputs.get("values")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Aether theory model is required")
    parameters = request.get("parameters")
    constraints = request.get("constraints")
    if not isinstance(parameters, dict) or not isinstance(constraints, dict):
        raise ValueError("Aether request parameters and constraints must be objects")
    if not isinstance(parameters.get("rerun", False), bool):
        raise ValueError("Aether request rerun parameter must be a boolean")
    if parameters.get("rerun") and not (
        isinstance(parameters.get("rerun_key"), str) and parameters["rerun_key"]
    ):
        raise ValueError("An explicit Aether rerun requires a stable rerun_key")
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_THEORY_VALUES:
        raise ValueError(f"Aether theory requests require 1 to {MAX_THEORY_VALUES} values")
    if any(isinstance(value, bool) or not isinstance(value, numbers.Real) for value in values):
        raise ValueError("Aether theory values must be finite numbers")
    try:
        finite = all(math.isfinite(float(value)) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Aether theory values must be finite numbers") from exc
    if not finite:
        raise ValueError("Aether theory values must be finite numbers")
    provenance = request.get("provenance")
    if not isinstance(provenance, dict) or not all(
        isinstance(provenance.get(key), str) and provenance[key]
        for key in ("project_id", "task_id")
    ):
        raise ValueError("Aether request provenance requires project_id and task_id")
    return request


def validate_response(response: object, request: dict) -> dict:
    if not isinstance(response, dict):
        raise AetherError("Aether response must be a JSON object")
    if response.get("protocol_version") != PROTOCOL_VERSION:
        raise AetherError("Aether response has an unsupported protocol version")
    if response.get("request_id") != request["request_id"]:
        raise AetherError("Aether response request_id does not match the request")
    if response.get("provider") != "aether" or response.get("operation") != request["operation"]:
        raise AetherError("Aether response provider or operation does not match the request")
    if response.get("status") != "completed":
        raise AetherError(f"Aether operation did not complete: {response.get('status')!r}")
    provider_version = response.get("provider_version")
    if not isinstance(provider_version, str) or not isinstance(response.get("results"), dict):
        raise AetherError("Aether response is missing its provider version or structured results")
    try:
        version = tuple(int(part.split("+", 1)[0].split("-", 1)[0]) for part in provider_version.split(".")[:2])
    except ValueError as exc:
        raise AetherError("Aether response provider version is malformed") from exc
    if version != SUPPORTED_AETHER_VERSION:
        raise AetherError(f"unsupported Aether response version {provider_version!r}")
    if not isinstance(response.get("diagnostics"), list) or not isinstance(response.get("limitations"), list):
        raise AetherError("Aether response diagnostics and limitations must be lists")
    if not all(isinstance(item, str) for item in response["diagnostics"] + response["limitations"]):
        raise AetherError("Aether diagnostics and limitations must contain only text")
    if response.get("provenance") != request["provenance"]:
        raise AetherError("Aether response provenance does not match the originating project task")
    metadata = response.get("execution_metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("experiment_id"), str):
        raise AetherError("Aether response is missing its persisted experiment reference")
    try:
        _canonical_json(response)
    except (TypeError, ValueError) as exc:
        raise AetherError(f"Aether response contains invalid structured data: {exc}") from exc
    return response


class AetherAdapter:
    """Calls only Aether's documented local API; no Aether Python imports are required."""

    def __init__(self, base_url: str | None = None, token_file: str | Path | None = None,
                 enabled: bool | None = None, timeout: float = 60.0, poll_interval: float = 0.2,
                 opener=None):
        self.base_url = (base_url or os.environ.get(
            "PHY_DISCOVER_AETHER_URL", "http://127.0.0.1:8765"
        )).rstrip("/")
        self._validate_url(self.base_url)
        home = Path(os.environ.get(
            "PHY_DISCOVER_AETHER_HOME", os.environ.get("AETHER_HOME", Path.cwd())
        )).expanduser()
        token = token_file or os.environ.get("PHY_DISCOVER_AETHER_TOKEN_FILE")
        self.token_file = Path(token).expanduser() if token else home / "data" / "api.token"
        if enabled is None:
            enabled = os.environ.get("PHY_DISCOVER_AETHER_ENABLED", "true").casefold()
            if enabled not in ("true", "false", "1", "0"):
                raise ValueError("PHY_DISCOVER_AETHER_ENABLED must be true or false")
            enabled = enabled in ("true", "1")
        self.enabled = bool(enabled)
        self.timeout = max(0.1, float(timeout))
        self.poll_interval = max(0.01, float(poll_interval))
        handlers = []
        if self.base_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = opener or urllib.request.build_opener(*handlers)

    @staticmethod
    def _validate_url(base_url: str) -> None:
        parsed = urlparse(base_url)
        local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Aether API URL must be an HTTP(S) URL without embedded credentials")
        if parsed.scheme != "https" and not local:
            raise ValueError("Aether API requests over non-local HTTP require HTTPS")

    def _call(self, path: str, body: dict | None = None, timeout: float | None = None,
              deadline: float | None = None):
        if not self.enabled:
            raise AetherUnavailable("Aether integration is disabled")
        try:
            token = self.token_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise AetherUnavailable(f"Aether API token is unavailable at {self.token_file}") from exc
        if not token:
            raise AetherUnavailable("Aether API token file is empty")
        url = f"{self.base_url}/api/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        request = urllib.request.Request(
            url, data=None if body is None else _canonical_json(body).encode("utf-8"), headers=headers,
        )
        request_timeout = min(timeout or self.timeout, max(0.0, deadline - time.monotonic())) \
            if deadline is not None else (timeout or self.timeout)
        if request_timeout <= 0:
            raise AetherUnavailable(f"Aether request deadline expired before {path}")
        try:
            with self._opener.open(request, timeout=request_timeout) as result:
                return json.load(result)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.load(exc).get("error", f"HTTP {exc.code}")
            except (ValueError, AttributeError):
                detail = f"HTTP {exc.code}"
            raise AetherError(f"Aether API {path} returned {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            raise AetherUnavailable(f"Aether API request failed for {path}: {exc}") from exc

    @staticmethod
    def _version_tuple(version: str) -> tuple[int, int, int] | None:
        parts = version.split(".")
        if len(parts) < 2:
            return None
        try:
            return int(parts[0]), int(parts[1]), int(parts[2].split("+")[0].split("-")[0]) if len(parts) > 2 else 0
        except ValueError:
            return None

    def _validate_version(self, version: object) -> str:
        if not isinstance(version, str):
            raise AetherError("Aether status response is missing its version")
        parsed = self._version_tuple(version)
        if parsed is None or parsed[:2] != SUPPORTED_AETHER_VERSION:
            raise AetherError(f"unsupported Aether version {version!r}; expected 0.2.x")
        return version

    @staticmethod
    def _validate_models(models: object) -> list[dict]:
        if not isinstance(models, list):
            raise AetherError("Aether model registry response must be a list")
        validated = []
        seen = set()
        for item in models:
            if not isinstance(item, dict) or not all(
                isinstance(item.get(key), str) and item[key] for key in ("name", "parameter", "validity")
            ):
                raise AetherError("Aether model registry contains a malformed entry")
            if item["name"] in seen:
                raise AetherError(f"Aether model registry repeats {item['name']!r}")
            seen.add(item["name"])
            validated.append(item)
        return validated

    def _read_status(self, deadline: float | None = None) -> tuple[dict, str]:
        status = self._call("status", deadline=deadline)
        if not isinstance(status, dict) or not isinstance(status.get("engine"), dict):
            raise AetherError("Aether status response is malformed")
        version = self._validate_version(status.get("version"))
        return status, version

    def status(self) -> dict:
        try:
            installed_version = importlib.metadata.version("aether-research")
        except importlib.metadata.PackageNotFoundError:
            installed_version = None
        if not self.enabled:
            return {
                "enabled": False, "available": False, "installed": installed_version is not None,
                "installed_version": installed_version, "error": "Aether integration is disabled",
            }
        try:
            status, version = self._read_status()
            return {
                "enabled": True,
                "available": True,
                "installed": installed_version is not None,
                "installed_version": installed_version,
                "provider_version": version,
                "engine": status["engine"],
            }
        except AetherError as exc:
            return {
                "enabled": True, "available": False, "installed": installed_version is not None,
                "installed_version": installed_version, "error": str(exc),
            }

    def capabilities(self, deadline: float | None = None) -> dict:
        _, version = self._read_status(deadline)
        models = self._validate_models(self._call("models", deadline=deadline))
        return {
            "provider": "aether",
            "provider_version": version,
            "protocol_version": PROTOCOL_VERSION,
            "operations": ["theory"],
            "models": models,
            "limits": {"max_values_per_request": MAX_THEORY_VALUES},
        }

    @staticmethod
    def _matches(experiment: object, request: dict) -> bool:
        if not isinstance(experiment, dict) or experiment.get("kind") != "theory":
            return False
        config = experiment.get("config")
        inputs = request["inputs"]
        return (
            isinstance(config, dict)
            and config.get("model") == inputs["model"]
            and config.get("values") == inputs["values"]
        )

    def _find_experiment(self, request: dict, started_after: str | None = None,
                         deadline: float | None = None) -> dict | None:
        rows = self._call("experiments", deadline=deadline)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise AetherError("Aether experiment list response is malformed")
        matches = [row for row in rows if self._matches(row, request)]
        if started_after:
            matches = [row for row in matches if row.get("started_at", "") >= started_after]
        if not matches:
            return None
        return max(matches, key=lambda row: row.get("started_at", ""))

    def execute(self, request: dict, deadline: float | None = None, rerun: bool = False) -> dict:
        request = validate_request(request)
        end = min(deadline, time.monotonic() + self.timeout) if deadline is not None \
            else time.monotonic() + self.timeout
        capabilities = self.capabilities(end)
        models = {item["name"] for item in capabilities["models"]}
        model = request["inputs"]["model"]
        if model not in models:
            raise AetherError(f"Aether does not support theory model {model!r}")
        values = [float(value) for value in request["inputs"]["values"]]
        status, _ = self._read_status(end)
        engine_state = status["engine"].get("state")
        if engine_state != "running":
            raise AetherUnavailable(f"Aether engine is {engine_state or 'unavailable'}; start it before delegation")

        experiment = self._find_experiment(request, deadline=end)
        if rerun and experiment is not None and experiment.get("state") != "RUNNING":
            experiment = None
        reused_existing = experiment is not None
        submitted_at = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        if experiment is None:
            try:
                queued = self._call(
                    "tasks",
                    {
                        "kind": "theory",
                        "model": model,
                        "values": values,
                        "rerun": bool(rerun),
                    },
                    deadline=end,
                )
                if not isinstance(queued, dict):
                    raise AetherError("Aether task submission response must be an object")
                if queued.get("needs_rerun"):
                    experiment = self._find_experiment(request, deadline=end)
                    if experiment is None:
                        raise AetherError(
                            "Aether reports this operation already ran but returned no matching experiment"
                        )
                elif not queued.get("queued"):
                    raise AetherError(f"Aether did not queue the operation: {queued!r}")
            except AetherError as exc:
                if "already queued or running" not in str(exc):
                    raise

        while experiment is None and time.monotonic() < end:
            experiment = self._find_experiment(request, submitted_at, end)
            if experiment is None:
                time.sleep(min(self.poll_interval, max(0, end - time.monotonic())))
        if experiment is None:
            raise AetherUnavailable("timed out waiting for Aether's theory experiment")
        experiment = self._call(f"experiments/{experiment['id']}", deadline=end)
        if not isinstance(experiment, dict):
            raise AetherError("Aether experiment response must be an object")
        if experiment.get("state") == "RUNNING":
            while time.monotonic() < end:
                time.sleep(min(self.poll_interval, max(0, end - time.monotonic())))
                experiment = self._call(f"experiments/{experiment['id']}", deadline=end)
                if not isinstance(experiment, dict):
                    raise AetherError("Aether experiment response must be an object")
                if experiment.get("state") != "RUNNING":
                    break
        if experiment.get("state") == "RUNNING":
            raise AetherUnavailable("timed out while Aether's theory experiment was running")
        if experiment.get("state") == "FAILED":
            raise AetherError(
                f"Aether experiment {experiment.get('id')} failed: {experiment.get('errors') or 'no error details'}"
            )
        results = experiment.get("results")
        if not isinstance(results, dict) or not isinstance(results.get("checks"), list) \
                or not isinstance(results.get("study"), list):
            raise AetherError("Aether theory experiment returned malformed results")
        config = experiment.get("config") or {}
        limitations = config.get("limitations", [])
        if isinstance(limitations, str):
            limitations = [limitations]
        if not isinstance(limitations, list) or not all(isinstance(item, str) for item in limitations):
            raise AetherError("Aether theory limitations are malformed")
        response = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request["request_id"],
            "provider": "aether",
            "provider_version": capabilities["provider_version"],
            "status": "completed",
            "operation": "theory",
            "results": results,
            "diagnostics": experiment.get("diagnostics", []),
            "limitations": limitations,
            "provenance": request["provenance"],
            "execution_metadata": {
                "experiment_id": experiment["id"],
                "started_at": experiment.get("started_at"),
                "completed_at": experiment.get("finished_at"),
                "state": experiment.get("state"),
                "conclusion": experiment.get("conclusion"),
                "assumptions": config.get("assumptions"),
                "validity": config.get("validity"),
                "reference": config.get("reference"),
                "configuration": config,
                "environment": experiment.get("environment"),
                "provider_validations": experiment.get("validations", []),
                "provider_errors": experiment.get("errors"),
                "aether_request_deduplicated": reused_existing,
            },
        }
        return validate_response(response, request)

    def recent(self, database: str | Path = "phy_research.sqlite3", limit: int = 20) -> list[dict]:
        if not 1 <= int(limit) <= 100:
            raise ValueError("recent execution limit must be between 1 and 100")
        from phy_project import ResearchProjectRepository

        return ResearchProjectRepository(database).recent_aether_executions(limit)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="phy-discover integrations aether")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="show Aether API and engine availability")
    actions.add_parser("capabilities", help="show supported Aether operations and models")
    recent = actions.add_parser("recent", help="show recent delegated Aether executions")
    recent.add_argument("--db", default="phy_research.sqlite3")
    recent.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        adapter = AetherAdapter()
    except ValueError as exc:
        parser.error(str(exc))
    if args.action == "status":
        print(json.dumps(adapter.status(), indent=2, sort_keys=True))
    elif args.action == "capabilities":
        try:
            print(json.dumps(adapter.capabilities(), indent=2, sort_keys=True))
        except AetherError as exc:
            parser.exit(1, f"Aether capabilities unavailable: {exc}\n")
    else:
        try:
            executions = adapter.recent(args.db, args.limit)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(executions, indent=2, sort_keys=True))
    return 0
