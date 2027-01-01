"""Persistent, question-driven research projects built on phy_discover subsystems."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
import urllib.error
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from phy_datasets import DatasetQuery, DatasetRegistry, default_registry, validate_payload
from phy_research import ArxivSearch, ResearchRepository, RuntimeBudgetExhausted, run_investigation


TASK_TYPES = ("research", "computational", "simulation", "experimental")
TASK_STATUSES = ("queued", "running", "completed", "failed", "blocked", "inconclusive")
PROJECT_STATUSES = ("queued", "running", "paused", "completed", "inconclusive", "failed")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class ResearchTask:
    task_id: str
    project_id: str
    task_type: str
    title: str
    description: str
    status: str = "queued"
    priority: int = 100
    dependencies: list[str] = field(default_factory=list)
    required_assertions: list[dict] = field(default_factory=list)
    satisfied_assertions: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    failure_reason: str | None = None
    execution_request: dict | None = None
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ResearchProject:
    project_id: str
    question: str
    field: str
    concepts: list[str]
    assumptions: list[str]
    known_information: list[str]
    unknown_information: list[str]
    subquestions: list[str]
    ambiguities: list[str]
    analysis: dict
    status: str
    created_at: str
    updated_at: str
    tasks: list[ResearchTask]
    history: list[dict]
    results: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    conclusion: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["tasks"] = [task.to_dict() if hasattr(task, "to_dict") else dict(task)
                           for task in self.tasks]
        return result


FIELD_KEYWORDS = (
    ("particle physics", ("particle", "cern", "dimuon", "quark", "collider", "invariant mass")),
    ("astrophysics", ("orbit", "planet", "star", "stellar", "exoplanet", "galaxy", "kepler")),
    ("fluid mechanics", ("river", "stream", "discharge", "gage", "water", "fluid", "flow")),
    ("electromagnetism", ("voltage", "current", "resistance", "electric", "magnetic", "ohm")),
    ("thermodynamics", ("temperature", "heat", "entropy", "thermal", "arrhenius")),
    ("classical mechanics", ("force", "mass", "acceleration", "momentum", "spring", "newton")),
    ("quantum physics", ("quantum", "atom", "photon", "energy level", "wave function")),
)

QUANTITY_MAP = {
    "force": ("F", "N"),
    "mass": ("m", "kg"),
    "acceleration": ("a", "m/s^2"),
    "voltage": ("V", "V"),
    "current": ("I", "A"),
    "resistance": ("R", "ohm"),
    "temperature": ("T", "K"),
    "orbital period": ("P", "day"),
    "period": ("P", "unknown"),
    "discharge": ("Q", "ft3/s"),
    "gage height": ("H", "ft"),
    "water level": ("H", "m"),
}


def analyse_question(question: str, field: str = "general") -> dict:
    """Create a transparent, deterministic analysis; unknown quantities stay unknown."""
    text = str(question or "").strip()
    if not text:
        raise ValueError("question must not be empty")
    lowered = text.lower()
    field_name = str(field).strip() or "general"
    if field_name.lower() in ("general", "all"):
        field_name = "general"
        for name, keywords in FIELD_KEYWORDS:
            if any(keyword in lowered for keyword in keywords):
                field_name = name
                break

    quantities = {}
    concepts = []
    for phrase, (symbol, unit) in QUANTITY_MAP.items():
        if phrase in lowered:
            concepts.append(phrase)
            quantities[phrase] = {"symbol": symbol, "unit": unit}

    ambiguities = []
    if "relationship between" not in lowered and "how does" not in lowered:
        ambiguities.append("The dependent and independent quantities are not explicitly identified.")
    if " over " not in lowered and "range" not in lowered and "condition" not in lowered:
        ambiguities.append("Relevant measurement ranges and conditions are not specified.")
    if not quantities:
        ambiguities.append("Physical quantities and units are not identifiable from the question.")

    between = None
    if "relationship between" in lowered:
        tail = text.lower().split("relationship between", 1)[1].strip(" ?.")
        if " and " in tail:
            left, right = tail.split(" and ", 1)
            between = (left.strip(), right.strip())
    independent = []
    dependent = []
    if between:
        independent.append(between[0])
        dependent.append(between[1])
    elif quantities:
        names = list(quantities)
        independent = names[:-1]
        dependent = names[-1:]

    unknown = []
    known = []
    if quantities:
        known.append("Units or symbols are only recorded where present in the local vocabulary.")
    else:
        unknown.append("The measurable physical quantities have not been identified.")
    unknown.extend([
        "Available experimental evidence for this question.",
        "Whether the proposed relationship remains valid outside the measured range.",
    ])
    subquestions = []
    if between:
        subquestions.append(
            f"How are {between[0]} and {between[1]} currently described in established physics?"
        )
        subquestions.append(
            f"What measurements would test a relationship between {between[0]} and {between[1]}?"
        )
    else:
        subquestions.append("What established models describe the quantities and conditions in this question?")
        subquestions.append("What measurements would directly test the proposed hypothesis?")
    subquestions.append("What independent evidence would distinguish competing explanations?")
    subquestions = subquestions[:4]

    return {
        "original_question": text,
        "field": field_name,
        "concepts": concepts,
        "physical_quantities": quantities,
        "candidate_independent_variables": independent,
        "candidate_dependent_variables": dependent,
        "conditions_and_assumptions": ["Only the question text is available; no physical assumptions were added."],
        "known_information": known,
        "unknown_information": unknown,
        "ambiguities": ambiguities,
        "testable_subquestions": subquestions,
        "potential_investigation_approaches": [
            "Search existing knowledge and literature metadata.",
            "Search registered dataset providers for directly relevant measurements.",
            "If evidence exists, compare competing models with held-out validation.",
            "Where evidence is absent, produce an experimental plan rather than a claimed discovery.",
        ],
    }


def assertion(assertion_id: str, description: str) -> dict:
    return {"id": assertion_id, "description": description, "satisfied": False}


DEFAULT_ASSERTIONS = {
    "research": [
        assertion("knowledge_searched", "Existing local knowledge was searched and its scope was recorded."),
        assertion("sources_documented", "Relevant sources or an explicit missing-source/coverage report were recorded."),
    ],
    "computational": [
        assertion("analysis_complete", "A computational analysis completed without an interrupted run."),
        assertion("heldout_validation_recorded", "Validation results, including held-out or inconclusive status, were recorded."),
    ],
    "simulation": [
        assertion("parameters_recorded", "Simulation parameters and assumptions were recorded."),
        assertion("outputs_recorded", "Simulation outputs and limitations were recorded."),
        assertion("simulation_evidence_class", "Any evidence is labelled simulation, never experiment."),
    ],
    "experimental": [
        assertion("plan_recorded", "Required measurements, conditions, uncertainty targets and competing predictions were recorded."),
        assertion("independent_evidence_evaluated", "Independent evidence status was evaluated and reported."),
    ],
}


class ResearchProjectRepository:
    """SQLite persistence for projects and dependency-aware research tasks."""

    def __init__(self, path="phy_research.sqlite3"):
        self.path = ":memory:" if str(path) == ":memory:" else str(Path(path).expanduser())
        self._uri = self.path == ":memory:"
        self._sqlite_target = (
            f"file:phy-project-{uuid.uuid4()}?mode=memory&cache=shared"
            if self._uri else self.path
        )
        self._memory_anchor = sqlite3.connect(self._sqlite_target, uri=True) if self._uri else None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self._sqlite_target, timeout=15, uri=self._uri)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _initialize(self):
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS research_projects (
                    project_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    field TEXT NOT NULL,
                    concepts_json TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL,
                    known_json TEXT NOT NULL,
                    unknown_json TEXT NOT NULL,
                    subquestions_json TEXT NOT NULL,
                    ambiguities_json TEXT NOT NULL,
                    analysis_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    results_json TEXT NOT NULL DEFAULT '{}',
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    conclusion_json TEXT NOT NULL DEFAULT '{}',
                    history_json TEXT NOT NULL DEFAULT '[]',
                    budget_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS research_tasks (
                    task_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES research_projects(project_id) ON DELETE CASCADE,
                    task_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 100,
                    required_assertions_json TEXT NOT NULL DEFAULT '[]',
                    satisfied_assertions_json TEXT NOT NULL DEFAULT '{}',
                    attempts_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    execution_request_json TEXT NOT NULL DEFAULT '{}',
                    failure_reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_task_dependencies (
                    task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
                    dependency_task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
                    PRIMARY KEY (task_id, dependency_task_id)
                );
                CREATE INDEX IF NOT EXISTS research_tasks_project_status
                    ON research_tasks(project_id, status);
                CREATE INDEX IF NOT EXISTS research_task_dependencies_dependency
                    ON research_task_dependencies(dependency_task_id);
            """)
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(research_tasks)")
            }
            if "execution_request_json" not in columns:
                db.execute(
                    "ALTER TABLE research_tasks ADD COLUMN execution_request_json "
                    "TEXT NOT NULL DEFAULT '{}'"
                )
            db.executescript("""
                CREATE TABLE IF NOT EXISTS aether_executions (
                    request_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    provider_version TEXT,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    experiment_id TEXT,
                    response_json TEXT,
                    diagnostics_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT,
                    output_sha256 TEXT
                );
                CREATE INDEX IF NOT EXISTS aether_executions_task
                    ON aether_executions(project_id, task_id);
            """)

    def create_project(self, question: str, field: str = "general",
                       assumptions: Iterable[str] = (), known: Iterable[str] = (),
                       unknown: Iterable[str] = ()) -> ResearchProject:
        analysis = analyse_question(question, field)
        now = _utc_now()
        project_id = str(uuid.uuid4())
        concepts = list(dict.fromkeys(
            [*analysis["concepts"], *analysis["physical_quantities"].keys()]
        ))
        assumptions_list = list(dict.fromkeys([
            *assumptions,
            *analysis["conditions_and_assumptions"],
        ]))
        known_list = list(dict.fromkeys([*known, *analysis["known_information"]]))
        unknown_list = list(dict.fromkeys([*unknown, *analysis["unknown_information"]]))
        with self.connect() as db:
            db.execute(
                """INSERT INTO research_projects
                   (project_id,question,field,concepts_json,assumptions_json,known_json,
                    unknown_json,subquestions_json,ambiguities_json,analysis_json,status,
                    created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?, ?,?)""",
                (project_id, question.strip(), analysis["field"],
                 json.dumps(concepts), json.dumps(assumptions_list),
                 json.dumps(known_list), json.dumps(unknown_list),
                 json.dumps(analysis["testable_subquestions"]),
                 json.dumps(analysis["ambiguities"]), json.dumps(analysis),
                 "queued", now, now),
            )
        project = self.get_project(project_id)
        self._create_default_tasks(project)
        return self.get_project(project_id)

    def _create_default_tasks(self, project: ResearchProject):
        now = _utc_now()
        specs = [
            ("research", "Research established knowledge",
             "Search local sourced knowledge and literature metadata for the question.",
             10, []),
            ("experimental", "Identify measurements and validation gaps",
             "Define required measurements, conditions, uncertainty targets and independent evidence.",
             30, []),
            ("computational", "Test competing mathematical hypotheses",
             "Discover and compare supported model families only after evidence is available.",
             40, ["research"]),
            ("simulation", "Run exploratory simulation",
             "Use simulation only for clearly labelled parameter exploration, never as experimental confirmation.",
             50, ["computational"]),
            ("experimental", "Evaluate independent experimental evidence",
             "Assess actual independent evidence separately from simulation and catalogue-derived data.",
             60, ["computational"]),
        ]
        with self.connect() as db:
            task_ids = {}
            for ordinal, (task_type, title, description, priority, deps) in enumerate(specs):
                task_id = str(uuid.uuid4())
                task_ids[title] = task_id
                assertions = json.dumps(_json_safe(DEFAULT_ASSERTIONS[task_type]))
                db.execute(
                    """INSERT INTO research_tasks
                       (task_id,project_id,task_type,title,description,status,priority,
                        required_assertions_json,created_at,updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (task_id, project.project_id, task_type, title, description, "queued",
                     priority, assertions, now, now),
                )
            title_to_id = {row["title"]: row["task_id"] for row in db.execute(
                "SELECT title,task_id FROM research_tasks WHERE project_id=?",
                (project.project_id,),
            )}
            for task_type, title, description, priority, dep_titles in specs:
                task_id = title_to_id[title]
                for dep_title_fragment in dep_titles:
                    if dep_title_fragment == "research":
                        dependency_id = title_to_id["Research established knowledge"]
                    elif dep_title_fragment == "computational":
                        dependency_id = title_to_id["Test competing mathematical hypotheses"]
                    else:
                        continue
                    db.execute(
                        "INSERT OR IGNORE INTO research_task_dependencies "
                        "(task_id,dependency_task_id) VALUES (?,?)",
                        (task_id, dependency_id),
                    )

    def get_project(self, project_id: str) -> ResearchProject | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM research_projects WHERE project_id=?", (project_id,)
            ).fetchone()
            if row is None:
                return None
            task_rows = db.execute(
                "SELECT * FROM research_tasks WHERE project_id=? ORDER BY priority, created_at",
                (project_id,),
            ).fetchall()
            dependencies = {
                task_row["task_id"]: [
                    dep_row["dependency_task_id"]
                    for dep_row in db.execute(
                        "SELECT dependency_task_id FROM research_task_dependencies "
                        "WHERE task_id=?", (task_row["task_id"],)
                    )
                ]
                for task_row in task_rows
            }
        tasks = []
        for row_task in task_rows:
            tasks.append(ResearchTask(
                task_id=row_task["task_id"],
                project_id=project_id,
                task_type=row_task["task_type"],
                title=row_task["title"],
                description=row_task["description"],
                status=row_task["status"],
                priority=row_task["priority"],
                dependencies=dependencies[row_task["task_id"]],
                required_assertions=json.loads(row_task["required_assertions_json"] or "[]"),
                satisfied_assertions=json.loads(row_task["satisfied_assertions_json"] or "{}"),
                attempts=json.loads(row_task["attempts_json"] or "[]"),
                result=json.loads(row_task["result_json"] or "{}"),
                failure_reason=row_task["failure_reason"],
                execution_request=json.loads(row_task["execution_request_json"] or "{}") or None,
                created_at=row_task["created_at"],
                updated_at=row_task["updated_at"],
            ))
        return ResearchProject(
            project_id=project_id,
            question=row["question"],
            field=row["field"],
            concepts=json.loads(row["concepts_json"]),
            assumptions=json.loads(row["assumptions_json"]),
            known_information=json.loads(row["known_json"]),
            unknown_information=json.loads(row["unknown_json"]),
            subquestions=json.loads(row["subquestions_json"]),
            ambiguities=json.loads(row["ambiguities_json"]),
            analysis=json.loads(row["analysis_json"]),
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            tasks=tasks,
            history=json.loads(row["history_json"]),
            results=json.loads(row["results_json"]),
            evidence=json.loads(row["evidence_json"]),
            sources=json.loads(row["sources_json"]),
            conclusion=json.loads(row["conclusion_json"]),
        )

    def list_projects(self, limit=20) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT project_id,question,field,status,created_at,updated_at "
                "FROM research_projects ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_project(self, project_id: str, status=None, results=None,
                       evidence=None, sources=None, conclusion=None, history=None,
                       budget=None):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM research_projects WHERE project_id=?", (project_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Research project not found: {project_id}")
            def replacement(current, incoming):
                return current if incoming is None else json.dumps(_json_safe(incoming), sort_keys=True)
            db.execute(
                """UPDATE research_projects SET
                   status=?, results_json=?, evidence_json=?, sources_json=?,
                   conclusion_json=?, history_json=?, budget_json=?, updated_at=?
                   WHERE project_id=?""",
                (
                    row["status"] if status is None else status,
                    replacement(row["results_json"], results),
                    replacement(row["evidence_json"], evidence),
                    replacement(row["sources_json"], sources),
                    replacement(row["conclusion_json"], conclusion),
                    replacement(row["history_json"], history),
                    replacement(row["budget_json"], budget),
                    _utc_now(), project_id,
                ),
            )

    def add_task(self, project_id: str, task_type: str, title: str, description: str,
                 dependencies: Iterable[str] = (), required_assertions=None, priority=100):
        if task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task type: {task_type}")
        project = self.get_project(project_id)
        if project is None:
            raise ValueError(f"Research project not found: {project_id}")
        now = _utc_now()
        task_id = str(uuid.uuid4())
        assertions = required_assertions or DEFAULT_ASSERTIONS[task_type]
        with self.connect() as db:
            duplicate = db.execute(
                "SELECT 1 FROM research_tasks WHERE project_id=? AND title=?",
                (project_id, title),
            ).fetchone()
            if duplicate:
                return None
            db.execute(
                """INSERT INTO research_tasks
                   (task_id,project_id,task_type,title,description,status,priority,
                    required_assertions_json,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (task_id, project_id, task_type, title, description, "queued", priority,
                 json.dumps(_json_safe(assertions)), now, now),
            )
            for dependency_id in dependencies:
                db.execute(
                    "INSERT OR IGNORE INTO research_task_dependencies "
                    "(task_id,dependency_task_id) VALUES (?,?)",
                    (task_id, dependency_id),
                )
        return task_id

    def detect_cycles(self, project_id: str) -> list[str]:
        project = self.get_project(project_id)
        if project is None:
            return []
        graph = {task.task_id: task.dependencies for task in project.tasks}
        visiting, visited, cycle = set(), set(), []

        def visit(task_id):
            if task_id in visiting:
                cycle.append(task_id)
                return True
            if task_id in visited:
                return False
            visiting.add(task_id)
            for dependency in graph.get(task_id, []):
                if visit(dependency):
                    return True
            visiting.remove(task_id)
            visited.add(task_id)
            return False

        for task_id in graph:
            if visit(task_id):
                break
        return cycle

    def claim_task(self, project_id: str) -> ResearchTask | None:
        project = self.get_project(project_id)
        if project is None:
            return None
        status_by_id = {task.task_id: task.status for task in project.tasks}
        for task in project.tasks:
            if task.status != "queued":
                continue
            dependencies = task.dependencies
            if any(status_by_id.get(dep) not in ("completed",) for dep in dependencies):
                continue
            with self.connect() as db:
                cursor = db.execute(
                    "UPDATE research_tasks SET status='running',updated_at=? "
                    "WHERE task_id=? AND status='queued'",
                    (_utc_now(), task.task_id),
                )
                if cursor.rowcount == 1:
                    now = _utc_now()
                    db.execute(
                        "UPDATE research_tasks SET attempts_json=? WHERE task_id=?",
                        (json.dumps([*task.attempts, {
                            "attempt": len(task.attempts) + 1,
                            "started_at": now,
                            "outcome": "running",
                        }]), task.task_id),
                    )
                    updated = self.get_project(project_id)
                    for updated_task in updated.tasks:
                        if updated_task.task_id == task.task_id:
                            return updated_task
        return None

    def update_task(self, task_id: str, status: str, result=None, satisfied=None,
                    failure_reason=None):
        if status not in TASK_STATUSES:
            raise ValueError(f"Unknown task status: {status}")
        with self.connect() as db:
            row = db.execute("SELECT * FROM research_tasks WHERE task_id=?", (task_id,))
            row = row.fetchone()
            if row is None:
                raise ValueError(f"Research task not found: {task_id}")
            attempts = json.loads(row["attempts_json"] or "[]")
            if attempts:
                attempts[-1]["outcome"] = status
                attempts[-1]["finished_at"] = _utc_now()
            result_json = json.dumps(_json_safe(
                json.loads(row["result_json"] or "{}") if result is None else result
            ), sort_keys=True)
            satisfied_json = json.dumps(_json_safe(
                json.loads(row["satisfied_assertions_json"] or "{}") if satisfied is None else satisfied
            ), sort_keys=True)
            db.execute(
                """UPDATE research_tasks SET status=?,result_json=?,satisfied_assertions_json=?,
                   attempts_json=?,failure_reason=?,updated_at=? WHERE task_id=?""",
                (status, result_json, satisfied_json, json.dumps(attempts),
                 failure_reason, _utc_now(), task_id),
            )

    def set_execution_request(self, project_id: str, task_id: str, request: dict) -> None:
        from phy_aether import validate_request

        validate_request(request)
        with self.connect() as db:
            row = db.execute(
                "SELECT task_type,status FROM research_tasks WHERE task_id=? AND project_id=?",
                (task_id, project_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"Research task {task_id} was not found in project {project_id}")
            if row["task_type"] != "computational":
                raise ValueError("Aether theory requests can only be attached to computational tasks")
            if row["status"] not in ("queued", "inconclusive", "failed"):
                raise ValueError(f"Cannot change the Aether request for a {row['status']} task")
            db.execute(
                """UPDATE research_tasks SET execution_request_json=?,status='queued',
                   failure_reason=NULL,satisfied_assertions_json='{}',updated_at=? WHERE task_id=?""",
                (json.dumps(_json_safe(request), sort_keys=True), _utc_now(), task_id),
            )

    def begin_aether_execution(self, request: dict) -> dict:
        request_id = request["request_id"]
        now = _utc_now()
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM aether_executions WHERE request_id=?", (request_id,)
            ).fetchone()
            if row:
                if row["status"] == "completed":
                    return dict(row)
                db.execute(
                    "UPDATE aether_executions SET status='running',started_at=?,error=NULL "
                    "WHERE request_id=?",
                    (now, request_id),
                )
            else:
                db.execute(
                    """INSERT INTO aether_executions
                       (request_id,project_id,task_id,operation,request_json,status,started_at)
                       VALUES (?,?,?,?,?,'running',?)""",
                    (request_id, request["provenance"]["project_id"],
                     request["provenance"]["task_id"], request["operation"],
                     json.dumps(_json_safe(request), sort_keys=True), now),
                )
        return self.get_aether_execution(request_id)

    def finish_aether_execution(self, request: dict, response: dict) -> None:
        import hashlib

        results = response["results"]
        output_sha256 = hashlib.sha256(
            json.dumps(_json_safe(results), sort_keys=True, separators=(",", ":"), allow_nan=False)
            .encode("utf-8")
        ).hexdigest()
        metadata = response["execution_metadata"]
        with self.connect() as db:
            db.execute(
                """UPDATE aether_executions SET status='completed',provider_version=?,completed_at=?,
                   experiment_id=?,response_json=?,diagnostics_json=?,output_sha256=?,error=NULL
                   WHERE request_id=?""",
                (response["provider_version"], metadata.get("completed_at") or _utc_now(),
                 metadata["experiment_id"], json.dumps(_json_safe(response), sort_keys=True),
                 json.dumps(_json_safe(response.get("diagnostics", [])), sort_keys=True),
                 output_sha256, request["request_id"]),
            )

    def fail_aether_execution(self, request: dict, error: str, diagnostics=None) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO aether_executions
                   (request_id,project_id,task_id,operation,request_json,status,started_at,
                    completed_at,diagnostics_json,error)
                   VALUES (?,?,?,?,?,'failed',?,?,?,?)
                   ON CONFLICT(request_id) DO UPDATE SET status='failed',completed_at=excluded.completed_at,
                    diagnostics_json=excluded.diagnostics_json,error=excluded.error""",
                (request["request_id"], request["provenance"]["project_id"],
                 request["provenance"]["task_id"], request["operation"],
                 json.dumps(_json_safe(request), sort_keys=True), _utc_now(), _utc_now(),
                 json.dumps(_json_safe(diagnostics or []), sort_keys=True), error),
            )

    def get_aether_execution(self, request_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM aether_executions WHERE request_id=?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for key in ("request_json", "response_json", "diagnostics_json"):
            result[key] = json.loads(result[key]) if result[key] else ([] if key == "diagnostics_json" else None)
        return result

    def recent_aether_executions(self, limit: int = 20) -> list[dict]:
        if not 1 <= int(limit) <= 100:
            raise ValueError("recent execution limit must be between 1 and 100")
        with self.connect() as db:
            rows = db.execute(
                """SELECT request_id,project_id,task_id,operation,provider_version,status,
                          started_at,completed_at,experiment_id,error,output_sha256
                   FROM aether_executions ORDER BY started_at DESC LIMIT ?""",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_attempt_detail(self, task_id: str, detail: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT attempts_json FROM research_tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None:
                return
            attempts = json.loads(row["attempts_json"] or "[]")
            if attempts:
                attempts[-1]["detail"] = detail
            db.execute(
                "UPDATE research_tasks SET attempts_json=? WHERE task_id=?",
                (json.dumps(attempts), task_id),
            )


def _task(project: ResearchProject, task_id: str) -> ResearchTask:
    for task in project.tasks:
        if task.task_id == task_id:
            return task
    raise KeyError(task_id)


ResearchProject._task = _task


class RuntimeBudgetExhaustedProject(RuntimeError):
    pass


def create_research_project(question: str, field: str = "general",
                            assumptions=None, known=None, unknown=None,
                            database="phy_research.sqlite3") -> ResearchProject:
    return ResearchProjectRepository(database).create_project(
        question=question,
        field=field,
        assumptions=assumptions or (),
        known=known or (),
        unknown=unknown or (),
    )


def _check_assertions(task_type: str, result: dict) -> tuple[str, dict, str | None]:
    assertions = {
        item["id"]: False
        for item in DEFAULT_ASSERTIONS[task_type]
    }
    if task_type == "research":
        if result.get("knowledge_search_complete"):
            assertions["knowledge_searched"] = True
        if result.get("sources_recorded"):
            assertions["sources_documented"] = True
        status = "completed" if all(assertions.values()) else "inconclusive"
        reason = None if status == "completed" else "No usable sourced knowledge or literature metadata was available."

    elif task_type == "computational":
        if result.get("analysis_complete"):
            assertions["analysis_complete"] = True
        if result.get("validation_recorded"):
            assertions["heldout_validation_recorded"] = True
        status = "completed" if all(assertions.values()) else "inconclusive"
        reason = None if status == "completed" else "Computational evidence is missing or validation remained inconclusive."

    elif task_type == "simulation":
        if result.get("parameters"):
            assertions["parameters_recorded"] = True
        if result.get("outputs") is not None:
            assertions["outputs_recorded"] = True
        if result.get("evidence_class") == "simulated":
            assertions["simulation_evidence_class"] = True
        status = "completed" if all(assertions.values()) else "inconclusive"
        reason = None if status == "completed" else "No valid simulation was run; this task did not fabricate exploratory evidence."

    else:
        if result.get("plan_recorded"):
            assertions["plan_recorded"] = True
        if result.get("independence_evaluated"):
            assertions["independent_evidence_evaluated"] = True
        status = "completed" if all(assertions.values()) else "inconclusive"
        reason = None if status == "completed" else "Only a proposed experiment or an unevaluated evidence gap is available."

    return status, assertions, reason


def _execute_research_task(project: ResearchProject, task: ResearchTask,
                           literature: bool, arxiv_query: str | None,
                           deadline: float) -> dict:
    if time.monotonic() >= deadline:
        raise RuntimeBudgetExhaustedProject("project runtime budget exhausted")
    repository = ResearchRepository(_active_database)
    claims = repository.search(project.question, project.field, limit=20)
    concepts = repository.search_concepts(project.question, project.field, limit=20)
    sources = []
    seen_urls = set()
    for claim in claims:
        source = claim.get("source") or {}
        url = source.get("url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({
                "title": source.get("title"),
                "url": url,
                "organization": source.get("organization"),
                "type": source.get("type"),
                "retrieval_time": None,
                "review_status": claim.get("review_status", "curated"),
                "scientific_content_reviewed": claim.get("review_status") == "reviewed",
            })
    for concept in concepts:
        source = concept.get("source") or {}
        url = source.get("url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({
                "title": source.get("title"),
                "url": url,
                "organization": source.get("organization"),
                "type": source.get("type"),
                "retrieval_time": None,
                "review_status": "curated",
                "scientific_content_reviewed": False,
            })

    if literature:
        try:
            metadata = ArxivSearch().search(arxiv_query or project.question, max_results=5)
            retrieved_at = _utc_now()
            for paper in metadata.get("papers", []):
                url = paper.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({
                        "title": paper.get("title"),
                        "url": url,
                        "retrieval_time": retrieved_at,
                        "review_status": "unreviewed",
                        "scientific_content_reviewed": False,
                        "content_type": "arxiv_metadata_only",
                        "limitations": ["Metadata and abstract retrieval is not a scientific paper review."],
                    })
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

    knowledge_complete = True
    return {
        "knowledge_search_complete": knowledge_complete,
        "sources_recorded": bool(sources),
        "local_claim_count": len(claims),
        "local_concept_count": len(concepts),
        "sources": sources,
        "literature_metadata_attempted": bool(literature),
        "coverage_limitations": [
            "Local knowledge and arXiv metadata searches are not a complete literature review.",
        ],
    }


def _execute_computational_task(project: ResearchProject, task: ResearchTask,
                                discover: bool, providers, dataset_cache_dir,
                                seed: int, deadline: float) -> dict:
    if time.monotonic() >= deadline:
        raise RuntimeBudgetExhaustedProject("project runtime budget exhausted")
    dataset = None
    units = None
    dataset_provenance = None
    provider_outcome = {"discover_attempted": bool(discover), "providers": list(providers or [])}

    if discover:
        registry = default_registry(dataset_cache_dir)
        query_variables = {
            name: item["unit"]
            for name, item in project.analysis["physical_quantities"].items()
            if item.get("unit") not in (None, "", "unknown")
        }
        query = DatasetQuery(
            question=project.question,
            field=project.field,
            keywords=list(project.concepts),
            variables=query_variables,
            max_results=5,
        )
        try:
            search = registry.search(
                query,
                providers=providers,
                limit=5,
                require_variables=False,
            )
        except Exception as exc:
            search = {"query": {"question": project.question}, "candidates": [],
                      "errors": [{"provider_id": "registry", "error": str(exc), "transient": False}]}
        provider_outcome["search"] = search
        accepted = [
            item for item in search.get("candidates", [])
            if item.get("assessment", {}).get("decision") == "accepted"
        ]
        if accepted:
            candidate_dict = accepted[0]["candidate"]
            try:
                payload = registry.fetch(candidate_dict, cache_dir=dataset_cache_dir)
                validation = validate_payload(payload)
                if validation["ok"]:
                    dataset = payload.dataset
                    units = payload.units
                    dataset_provenance = {
                        "data_kind": payload.data_kind,
                        "source": payload.url,
                        "source_label": accepted[0]["candidate"].get("provider_id"),
                        "provider": accepted[0]["candidate"].get("provider_id"),
                        "dataset_id": accepted[0]["candidate"].get("dataset_id"),
                        "retrieved_at": payload.retrieved_at,
                        "license": payload.license,
                        "attribution": payload.attribution,
                        "sha256": payload.content_sha256,
                        "independent_validation": False,
                        "independence_reason": (
                            "Provider data is downloaded evidence, not independent scientific "
                            "confirmation of the project hypothesis."
                        ),
                        "limitations": list(payload.limitations),
                        "cache_hit": payload.cache_hit,
                    }
                    provider_outcome["selected_candidate"] = accepted[0]
                    provider_outcome["validation"] = validation
            except Exception as exc:
                provider_outcome["fetch_error"] = f"{type(exc).__name__}: {exc}"

    if dataset is None:
        report = run_investigation(
            project.question,
            field=project.field,
            dataset=None,
            units=None,
            database=_active_database,
            memory=False,
            seed=seed,
            deadline=deadline,
        )
    else:
        candidate_variables = list(dataset.keys())
        outputs = []
        dependent_names = project.analysis["candidate_dependent_variables"]
        for name in dependent_names:
            normalized = name.lower()
            for candidate in candidate_variables:
                if normalized in candidate.lower() or candidate.lower() in normalized:
                    outputs.append(candidate)
                    break
        if not outputs:
            if "P" in candidate_variables:
                outputs = ["P"]
            else:
                outputs = [candidate_variables[-1]]
        report = run_investigation(
            project.question,
            field=project.field,
            dataset=dataset,
            units=units,
            outputs=outputs,
            database=_active_database,
            memory=False,
            seed=seed,
            dataset_provenance=dataset_provenance,
            deadline=deadline,
        )

    analysis_complete = report.get("status") not in ("failed",)
    validation_recorded = bool(report.get("validation"))
    return {
        "provider": provider_outcome,
        "investigation_id": report.get("id"),
        "investigation_status": report.get("status"),
        "analysis_complete": analysis_complete,
        "validation_recorded": validation_recorded,
        "hypotheses": report.get("hypotheses", []),
        "validation": report.get("validation", {}),
        "dataset": report.get("dataset", {}),
        "gap": report.get("gap", {}),
    }


def _execute_aether_task(project: ResearchProject, task: ResearchTask,
                         repository: ResearchProjectRepository, deadline: float) -> dict:
    from phy_aether import AetherAdapter, AetherError, make_request, validate_request, validate_response

    saved = task.execution_request or {}
    request = make_request(
        project.question,
        saved.get("inputs", {}).get("model", ""),
        saved.get("inputs", {}).get("values", []),
        project.project_id,
        task.task_id,
        rerun=saved.get("parameters", {}).get("rerun", False),
        rerun_key=saved.get("parameters", {}).get("rerun_key"),
    )
    validate_request(request)
    if saved.get("request_id") != request["request_id"]:
        raise AetherError("The saved Aether request changed; re-register it before execution")

    previous = repository.get_aether_execution(request["request_id"])
    try:
        if previous and previous["status"] == "completed":
            response = validate_response(previous["response_json"], request)
        else:
            repository.begin_aether_execution(request)
            remaining = max(0.1, deadline - time.monotonic())
            adapter = AetherAdapter(timeout=min(300.0, remaining))
            response = adapter.execute(
                request,
                deadline=deadline,
                rerun=bool(request.get("parameters", {}).get("rerun") and previous is None),
            )
            repository.finish_aether_execution(request, response)
    except AetherError as exc:
        repository.fail_aether_execution(request, str(exc), [str(exc)])
        raise

    checks = response["results"].get("checks", [])
    study = response["results"].get("study", [])
    return {
        "provider": "aether",
        "evidence_class": "computational",
        "independent": False,
        "question": project.question,
        "parameters": {
            "operation": "theory",
            "model": request["inputs"]["model"],
            "values": request["inputs"]["values"],
            "assumptions": response["execution_metadata"].get("assumptions"),
            "validity": response["execution_metadata"].get("validity"),
        },
        "outputs": study,
        "analysis_complete": bool(study),
        "validation_recorded": False,
        "validation": {
            "provider_checks": checks,
            "heldout_validation_recorded": False,
            "independent": False,
            "note": (
                "Aether's registered-model checks are computational checks, not held-out "
                "observational validation or independent experimental confirmation."
            ),
        },
        "limitations": response["limitations"],
        "diagnostics": response["diagnostics"],
        "aether_execution": {
            "protocol_version": response["protocol_version"],
            "request_id": response["request_id"],
            "provider_version": response["provider_version"],
            "operation": response["operation"],
            "experiment_id": response["execution_metadata"]["experiment_id"],
            "started_at": response["execution_metadata"].get("started_at"),
            "completed_at": response["execution_metadata"].get("completed_at"),
            "result_sha256": repository.get_aether_execution(request["request_id"])["output_sha256"],
            "provenance": response["provenance"],
            "execution_metadata": response["execution_metadata"],
        },
    }


def _execute_simulation_task(project: ResearchProject, task: ResearchTask) -> dict:
    # The project system does not invent a model or simulated observations merely to
    # fill a section.  It waits for a validated model and explicit parameters.
    return {
        "parameters": None,
        "outputs": None,
        "evidence_class": "simulated",
        "limitations": [
            "No simulation was claimed because no validated parameterised model was established.",
        ],
    }


def _execute_experimental_task(project: ResearchProject, task: ResearchTask,
                               prior_results: dict) -> dict:
    quantities = project.analysis["physical_quantities"]
    independent = project.analysis["candidate_independent_variables"]
    dependent = project.analysis["candidate_dependent_variables"]
    hypotheses = []
    for item in prior_results.get("hypotheses", []):
        hypotheses.append({
            "relation": item.get("relation"),
            "classification": item.get("classification"),
            "status": "candidate_requires_review",
        })
    plan = {
        "independent_variables": independent,
        "dependent_variables": dependent,
        "quantities_and_units": quantities,
        "required_measurements": [
            "Independent measurements of the candidate dependent quantity.",
            "Control and measurement records for each candidate independent quantity.",
        ],
        "uncertainty_target": "Record instrument uncertainty and uncertainty propagation before collection.",
        "conditions": "Pre-register measurement ranges and environmental conditions.",
        "hypotheses_to_distinguish": hypotheses,
        "independent_evidence_status": "none_collected_by_project",
    }
    provider_evidence = prior_results.get("provider", {}).get("selected_candidate")
    evidence_class = None
    if provider_evidence:
        candidate = provider_evidence["candidate"]
        evidence_class = candidate.get("measurement_type")
    return {
        "plan_recorded": True,
        "independence_evaluated": True,
        "evidence_class": evidence_class or "none",
        "proposed_experiment": plan,
        "independent_evidence": [],
        "limitations": [
            "A proposed experiment is not an actual experiment or experimental result.",
        ],
    }


_active_database = "phy_research.sqlite3"


def run_research_project(project_id: str, max_cycles=5, runtime_seconds=180,
                         discover=True, providers=None, dataset_cache_dir=None,
                         literature=True, arxiv_query=None, database="phy_research.sqlite3",
                         seed=42, resume=False) -> ResearchProject:
    global _active_database
    from phy_aether import AetherError

    _active_database = database
    if not 1 <= int(max_cycles) <= 20:
        raise ValueError("max_cycles must be between 1 and 20")
    if not 1 <= float(runtime_seconds) <= 3600:
        raise ValueError("runtime_seconds must be between 1 and 3600")
    repository = ResearchProjectRepository(database)
    project = repository.get_project(project_id)
    if project is None:
        raise ValueError(f"Research project not found: {project_id}")
    if repository.detect_cycles(project_id):
        raise ValueError(f"Research project contains a dependency cycle: {project_id}")

    for task in project.tasks:
        if task.status == "running":
            repository.update_task(
                task.task_id, "queued",
                result=task.result,
                satisfied=task.satisfied_assertions,
                failure_reason="Recovered an interrupted task.",
            )

    deadline = time.monotonic() + float(runtime_seconds)
    budget = {
        "max_cycles_per_invocation": int(max_cycles),
        "runtime_seconds_per_invocation": float(runtime_seconds),
        "discover_datasets": bool(discover),
        "literature_metadata": bool(literature),
        "providers": list(providers or []),
        "dataset_cache_dir": str(dataset_cache_dir) if dataset_cache_dir else None,
        "seed": int(seed),
        "invocations": int(project.history[-1].get("invocations", 0) + 1
                          if project.history else 1),
    }
    history = list(project.history)
    history.append({
        "started_at": _utc_now(),
        "invocations": budget["invocations"],
        "budget": budget,
    })
    repository.update_project(project_id, status="running", budget=budget, history=history)

    executed = 0
    prior_results = {}
    sources = list(project.sources)
    evidence = list(project.evidence)

    while executed < int(max_cycles) and time.monotonic() < deadline:
        project = repository.get_project(project_id)
        cycles_before = executed
        blocked_any = False
        for task in project.tasks:
            if task.status not in ("failed", "inconclusive", "blocked"):
                continue
            for dependent in project.tasks:
                if task.task_id not in dependent.dependencies:
                    continue
                if dependent.status == "queued":
                    reason = (
                        f"Dependency {task.title} ended with status {task.status}; "
                        "downstream work is blocked until that evidence is resolved."
                    )
                    repository.update_task(
                        dependent.task_id, "blocked", result={"blocked_by": task.task_id},
                        satisfied={item["id"]: False for item in dependent.required_assertions},
                        failure_reason=reason,
                    )
                    blocked_any = True

        task = repository.claim_task(project_id)
        if task is None:
            break
        task_result = {}
        try:
            if task.task_type == "research":
                task_result = _execute_research_task(
                    project, task, literature, arxiv_query, deadline
                )
                sources = _merge_sources(sources, task_result.get("sources", []))
            elif task.task_type == "computational":
                if task.execution_request:
                    task_result = _execute_aether_task(project, task, repository, deadline)
                else:
                    task_result = _execute_computational_task(
                        project, task, discover, providers, dataset_cache_dir, seed, deadline
                    )
                prior_results.update(task_result)
                if task_result.get("dataset"):
                    evidence.append({
                        "investigation_id": task_result.get("investigation_id"),
                        "dataset": task_result["dataset"],
                        "provider": task_result["provider"],
                        "evidence_class": task_result["dataset"].get("data_kind")
                        or task_result["dataset"].get("provenance", {}).get("data_kind"),
                        "independent": False,
                    })
                if task_result.get("aether_execution"):
                    evidence.append({
                        "evidence_class": "computational",
                        "independent": False,
                        "provider": "aether",
                        "reference": task_result["aether_execution"],
                        "limitations": task_result["limitations"],
                    })
            elif task.task_type == "simulation":
                task_result = _execute_simulation_task(project, task)
                evidence.append({
                    "evidence_class": "simulated",
                    "independent": False,
                    "limitations": task_result["limitations"],
                })
            else:
                task_result = _execute_experimental_task(project, task, prior_results)
                evidence.append({
                    "evidence_class": "proposed_experiment",
                    "independent": False,
                    "proposed_experiment": task_result["proposed_experiment"],
                })
        except RuntimeBudgetExhaustedProject as exc:
            repository.update_task(
                task.task_id, "queued", result={"retryable": True},
                satisfied={item["id"]: False for item in task.required_assertions},
                failure_reason=str(exc),
            )
            break
        except RuntimeBudgetExhausted as exc:
            repository.update_task(
                task.task_id, "queued", result={"retryable": True},
                satisfied={item["id"]: False for item in task.required_assertions},
                failure_reason=str(exc),
            )
            break
        except (OSError, ValueError, urllib.error.URLError, TimeoutError) as exc:
            repository.update_task(
                task.task_id, "failed", result={"retryable": True, "error": str(exc)},
                satisfied={item["id"]: False for item in task.required_assertions},
                failure_reason=str(exc),
            )
        except AetherError as exc:
            repository.update_task(
                task.task_id, "failed",
                result={"provider": "aether", "error": str(exc)},
                satisfied={item["id"]: False for item in task.required_assertions},
                failure_reason=str(exc),
            )
        else:
            status, satisfied, reason = _check_assertions(task.task_type, task_result)
            repository.update_task(
                task.task_id, status, result=task_result,
                satisfied=satisfied, failure_reason=reason,
            )
        executed += 1

        if executed == cycles_before:
            break

    project = repository.get_project(project_id)
    terminal = [task.status for task in project.tasks]
    if all(status in ("completed",) for status in terminal):
        status = "completed"
        conclusion = "All project tasks satisfied their typed completion criteria."
    else:
        status = "inconclusive"
        if time.monotonic() >= deadline:
            stopping = "runtime limit reached"
        elif executed >= int(max_cycles):
            stopping = "maximum cycles reached"
        else:
            stopping = "no eligible tasks remain"
        conclusion = (
            "The project remains inconclusive or blocked. "
            f"Stopping condition: {stopping}. "
            "No unsupported discovery or experimental result is claimed."
        )

    repository.update_project(
        project_id,
        status=status,
        sources=sources,
        evidence=evidence,
        results={
            "executed_tasks": executed,
            "stopping_condition": (
                "runtime limit reached" if time.monotonic() >= deadline
                else "maximum cycles reached" if executed >= int(max_cycles)
                else "no eligible tasks remain"
            ),
        },
        conclusion={"summary": conclusion, "next_useful_investigation": _next_useful_investigation(project)},
    )
    return repository.get_project(project_id)


def _merge_sources(existing, incoming):
    merged = list(existing)
    urls = {item.get("url") for item in merged if item.get("url")}
    for item in incoming:
        if item.get("url") not in urls:
            merged.append(item)
            if item.get("url"):
                urls.add(item["url"])
    return merged


def _next_useful_investigation(project: ResearchProject) -> str:
    blocked = [task.title for task in project.tasks if task.status in ("blocked", "failed")]
    inconclusive = [task.title for task in project.tasks if task.status == "inconclusive"]
    if blocked:
        return f"Resolve the evidence or task failure behind: {blocked[0]}."
    if inconclusive:
        return f"Provide suitable independent evidence for: {inconclusive[0]}."
    return "Review the completed evidence and compare predictions in an independent experiment."


PROJECT_REPORT_SCHEMA = "phy-discover-research-project/v1"


def render_project_json(project: ResearchProject) -> dict:
    result = project.to_dict()
    result["schema"] = PROJECT_REPORT_SCHEMA
    result["execution_limits"] = project.results.get("stopping_condition")
    return _json_safe(result)


def render_project_markdown(project: ResearchProject) -> str:
    lines = [
        "# Autonomous Physics Research Project",
        "",
        "## Project information",
        f"- Project ID: `{project.project_id}`",
        f"- Status: **{project.status}**",
        f"- Original question: {project.question}",
        f"- Field: {project.field}",
        f"- Created: {project.created_at}",
        f"- Updated: {project.updated_at}",
        f"- Execution stopping condition: {project.results.get('stopping_condition', 'not started')}",
        "",
        "## Question analysis",
        f"- Field: {project.field}",
        "- Concepts: " + (", ".join(project.concepts) if project.concepts else "none identified"),
        "- Physical quantities:",
    ]
    quantities = project.analysis.get("physical_quantities", {})
    if quantities:
        for name, item in quantities.items():
            lines.append(f"  - {name}: symbol `{item.get('symbol')}`, unit `{item.get('unit')}`")
    else:
        lines.append("  - None identifiable from the question.")
    lines += [
        "- Independent variable candidates: " + (
            ", ".join(project.analysis.get("candidate_independent_variables", [])) or "none identified"
        ),
        "- Dependent variable candidates: " + (
            ", ".join(project.analysis.get("candidate_dependent_variables", [])) or "none identified"
        ),
        "- Known information:",
    ]
    lines.extend([f"  - {item}" for item in project.known_information] or ["  - none recorded"])
    lines += ["- Unknown information:"]
    lines.extend([f"  - {item}" for item in project.unknown_information] or ["  - none recorded"])
    lines += ["- Assumptions:"]
    lines.extend([f"  - {item}" for item in project.assumptions])
    lines += ["- Ambiguities:"]
    lines.extend([f"  - {item}" for item in project.ambiguities] or ["  - none recorded"])
    lines += ["- Decomposed subquestions:"]
    lines.extend([f"  - {item}" for item in project.subquestions])
    lines += ["", "## Task graph"]
    for task in project.tasks:
        dependencies = ", ".join(
            next((other.title for other in project.tasks if other.task_id == dep),
                 dep)
            for dep in task.dependencies
        ) or "none"
        lines.extend([
            f"### {task.title}",
            f"- Task type: `{task.task_type}`",
            f"- Status: **{task.status}**",
            f"- Priority: {task.priority}",
            f"- Dependencies: {dependencies}",
            "- Completion criteria:",
        ])
        if task.execution_request:
            lines.append(
                f"- Requested provider: `aether` (`{task.execution_request['operation']}`; "
                f"model `{task.execution_request['inputs']['model']}`)"
            )
        for item in task.required_assertions:
            state = "satisfied" if task.satisfied_assertions.get(item["id"]) else "not satisfied"
            lines.append(f"  - {item['description']} ({state})")
        if task.failure_reason:
            lines.append(f"- Failure/reason: {task.failure_reason}")
        if task.attempts:
            lines.append(f"- Attempts: {len(task.attempts)}")
        if task.result:
            lines.append("- Result summary:")
            lines.append(f"  - `{json.dumps(task.result, sort_keys=True)[:2000]}`")

    lines += ["", "## Sources and literature"]
    if project.sources:
        for source in project.sources:
            lines.append(
                f"- {source.get('title', 'Untitled source')} — {source.get('url', 'no URL')}; "
                f"review status: {source.get('review_status', 'unknown')}"
            )
            if source.get("content_type") == "arxiv_metadata_only":
                lines.append("  - arXiv metadata only; the paper was not reviewed.")
    else:
        lines.append("- No sourced knowledge or literature metadata was recorded.")

    lines += ["", "## Datasets and evidence"]
    if project.evidence:
        for evidence in project.evidence:
            lines.append(
                f"- Evidence class: `{evidence.get('evidence_class', 'unknown')}`; "
                f"independent: {evidence.get('independent', False)}"
            )
            dataset = evidence.get("dataset", {})
            if dataset:
                provenance = dataset.get("provenance", {})
                lines.append(
                    "  - "
                    + json.dumps(_json_safe({
                        "source": dataset.get("source"),
                        "sha256": dataset.get("sha256"),
                        "provider": provenance.get("provider"),
                        "validation": provenance,
                    }), sort_keys=True)
                )
    else:
        lines.append("- No evidence was retrieved.")

    lines += ["", "## Computational analysis"]
    computational = [task for task in project.tasks if task.task_type == "computational"]
    if computational and computational[0].result:
        result = computational[0].result
        lines.append(f"- Investigation ID: `{result.get('investigation_id', 'none')}`")
        lines.append(f"- Investigation status: {result.get('investigation_status', 'unknown')}")
        hypotheses = result.get("hypotheses", [])
        if hypotheses:
            for hypothesis in hypotheses:
                lines.append(
                    f"- Hypothesis: `{hypothesis.get('relation', 'not reported')}` "
                    f"({hypothesis.get('classification', 'unknown')})"
                )
        else:
            lines.append("- No candidate equation was established.")
    else:
        lines.append("- No computational result was recorded.")

    lines += ["", "## Simulations"]
    simulation = [task for task in project.tasks if task.task_type == "simulation"]
    if simulation and simulation[0].result:
        lines.append(f"- Status: {simulation[0].status}")
        lines.append("- Simulation outputs: no validated simulation is claimed.")
        lines.extend([f"- Limitation: {item}" for item in simulation[0].result.get("limitations", [])])
    else:
        lines.append("- No simulation was run.")

    lines += ["", "## Experimental evaluation"]
    experimental = [task for task in project.tasks if task.task_type == "experimental"]
    if experimental:
        for task in experimental:
            lines.append(f"- {task.title}: **{task.status}**")
            plan = task.result.get("proposed_experiment")
            if plan:
                lines.append("- Proposed measurements:")
                for item in plan.get("required_measurements", []):
                    lines.append(f"  - {item}")
    else:
        lines.append("- No experimental evaluation was generated.")

    lines += [
        "", "## Conclusion",
        project.conclusion.get("summary", "No conclusion has been recorded."),
        "",
        "### Next useful investigation",
        project.conclusion.get(
            "next_useful_investigation",
            "Resolve missing evidence or review the existing sources.",
        ),
        "",
        "## Scientific limitations",
        "- Candidate equations are heuristic model outputs, not established physical laws.",
        "- NOVEL classifications do not establish novelty in the physics literature.",
        "- arXiv metadata was not interpreted as a reviewed scientific paper.",
        "- Catalogue, derived, and simulated data are not independent experimental confirmation.",
        "- A proposed experiment is not an actual performed experiment.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def write_project_reports(project: ResearchProject, out_dir=".",
                          filename_prefix=None) -> dict:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = filename_prefix or f"phy_project_{project.project_id}"
    markdown_path = directory / f"{prefix}.md"
    json_path = directory / f"{prefix}.json"
    markdown_path.write_text(render_project_markdown(project), encoding="utf-8")
    json_path.write_text(
        json.dumps(render_project_json(project), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return {"markdown": str(markdown_path), "json": str(json_path)}
