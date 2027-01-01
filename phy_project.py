"""Persistent, question-driven research projects built on phy_discover subsystems."""

from __future__ import annotations

import json
import re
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

from phy_datasets import (
    DatasetQuery,
    DatasetRegistry,
    DatasetSourceError,
    default_registry,
    validate_payload,
)
from phy_evidence import (
    assess_independence,
    evidence_identity,
    hypothesis_key,
    observation_fingerprints,
    synthesize_evidence,
)
from phy_research import (
    ArxivSearch,
    ResearchRepository,
    RuntimeBudgetExhausted,
    run_investigation,
)
from phy_literature import search_literature
from phy_knowledge import (
    build_physics_hypothesis_basis,
    check_equation,
    identify_knowledge_gaps,
)
from phy_inference import (
    fit_power_law_candidates,
    rank_experiment_settings,
    scientific_conclusion,
)


TASK_TYPES = ("research", "computational", "validation", "simulation", "experimental")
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
    elif re.search(r"\bhow does\b", lowered):
        match = re.search(
            r"\bhow does\s+(.+?)\s+(?:affect|depend on|change|influence)\s+(.+?)(?:\?|$)",
            lowered,
        )
        if match:
            between = (match.group(1).strip(), match.group(2).strip(" ?"))
    elif re.search(r"\beffect of\b", lowered):
        match = re.search(r"\beffect of\s+(.+?)\s+on\s+(.+?)(?:\?|$)", lowered)
        if match:
            between = (match.group(1).strip(), match.group(2).strip(" ?"))

    for side in (() if between is None else between):
        name = side.strip()
        if name and name not in quantities:
            concepts.append(name)
            quantities[name] = {"symbol": "unknown", "unit": "unknown"}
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

    measurable_variables = [
        {
            "name": name,
            "symbol": details["symbol"],
            "unit": details["unit"],
            "status": "identified" if details["unit"] != "unknown" else "named_but_unquantified",
        }
        for name, details in quantities.items()
    ]
    objectives = [
        f"Identify established physics predictions relevant to {text}",
        "Find directly measurable variables and independent datasets.",
        "Compare testable competing hypotheses under the stated conditions.",
        "Record contradictory evidence and identify whether the available data can distinguish models.",
    ]
    evidence_requirements = [
        {
            "objective": objectives[0],
            "support": "Source-matched equations or reviewed findings.",
            "contradiction": "A reproducible conflict or an uncited/unsupported assumption.",
        },
        {
            "objective": objectives[1],
            "support": "Unit-compatible observations with provenance and coverage.",
            "contradiction": "Only catalogue, simulated, reused, or otherwise non-independent data.",
        },
        {
            "objective": objectives[2],
            "support": "Held-out observations that distinguish model predictions.",
            "contradiction": "Equal or unavailable predictions, or failed fixed-equation screens.",
        },
    ]
    if ambiguities:
        feasibility = {
            "status": "partially_testable" if quantities else "clarification_needed",
            "reason": "The question identifies a partial test program but unresolved assumptions or quantities remain.",
            "required_clarifications": ambiguities,
        }
    else:
        feasibility = {
            "status": "testable",
            "reason": "The question contains named quantities and a sufficiently explicit comparison.",
            "required_clarifications": [],
        }

    return {
        "original_question": text,
        "field": field_name,
        "concepts": concepts,
        "physical_quantities": quantities,
        "measurable_variables": measurable_variables,
        "candidate_independent_variables": independent,
        "candidate_dependent_variables": dependent,
        "conditions_and_assumptions": ["Only the question text is available; no physical assumptions were added."],
        "known_information": known,
        "unknown_information": unknown,
        "ambiguities": ambiguities,
        "testable_subquestions": subquestions,
        "research_objectives": objectives,
        "evidence_requirements": evidence_requirements,
        "feasibility": feasibility,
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
    "validation": [
        assertion("predictions_frozen", "Development hypotheses were evaluated unchanged."),
        assertion("dataset_search_recorded", "A distinct validation-dataset search or explicit skip was recorded."),
        assertion("falsification_recorded", "Fixed-prediction outcomes or an explicit evidence limitation were recorded."),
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
                CREATE TABLE IF NOT EXISTS research_project_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES research_projects(project_id) ON DELETE CASCADE,
                    identity_key TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (project_id, identity_key)
                );
                CREATE TABLE IF NOT EXISTS research_inference_records (
                    inference_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES research_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    inference_type TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS research_tasks_project_status
                    ON research_tasks(project_id, status);
                CREATE INDEX IF NOT EXISTS research_task_dependencies_dependency
                    ON research_task_dependencies(dependency_task_id);
                CREATE INDEX IF NOT EXISTS research_project_evidence_project
                    ON research_project_evidence(project_id, created_at, evidence_id);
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
            for project_row in db.execute(
                "SELECT project_id,evidence_json FROM research_projects"
            ).fetchall():
                legacy_evidence = json.loads(project_row["evidence_json"] or "[]")
                if not isinstance(legacy_evidence, list):
                    raise ValueError(
                        f"Corrupted evidence ledger for project {project_row['project_id']}: expected a list"
                    )
                for item in legacy_evidence:
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"Corrupted evidence ledger for project {project_row['project_id']}: "
                            "entries must be JSON objects"
                        )
                    self._insert_evidence_row(db, project_row["project_id"], item)
                saved = [
                    json.loads(row["record_json"])
                    for row in db.execute(
                        "SELECT record_json FROM research_project_evidence "
                        "WHERE project_id=? ORDER BY created_at,evidence_id",
                        (project_row["project_id"],),
                    )
                ]
                db.execute(
                    "UPDATE research_projects SET evidence_json=? WHERE project_id=?",
                    (json.dumps(_json_safe(saved), sort_keys=True), project_row["project_id"]),
                )

    @staticmethod
    def _insert_evidence_row(db, project_id, evidence):
        record = dict(evidence)
        identity_key = evidence_identity(record)
        evidence_id = record.get("evidence_id") or uuid.uuid5(
            uuid.NAMESPACE_URL, f"phy-discover:{project_id}:{identity_key}"
        ).hex
        record["evidence_id"] = evidence_id
        record["identity_key"] = identity_key
        db.execute(
            """INSERT OR IGNORE INTO research_project_evidence
               (evidence_id,project_id,identity_key,record_json,created_at)
               VALUES (?,?,?,?,?)""",
            (
                evidence_id, project_id, identity_key,
                json.dumps(_json_safe(record), sort_keys=True), record.get("created_at", _utc_now()),
            ),
        )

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
        feasibility = project.analysis.get("feasibility", {})
        clarification_needed = feasibility.get("status") == "clarification_needed"
        specs = [
            ("research", "Research established knowledge",
             "Search local sourced knowledge and literature metadata for the question.",
             10, []),
            ("experimental", "Identify measurements and validation gaps",
             "Define required measurements, conditions, uncertainty targets and independent evidence.",
             20 if not clarification_needed else 15, []),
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
            evidence_rows = db.execute(
                "SELECT record_json FROM research_project_evidence "
                "WHERE project_id=? ORDER BY created_at,evidence_id",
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
            evidence=[json.loads(item["record_json"]) for item in evidence_rows],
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
            if evidence is not None:
                for item in evidence:
                    if not isinstance(item, dict):
                        raise ValueError("project evidence entries must be JSON objects")
                    self._insert_evidence_row(db, project_id, item)
                evidence = [
                    json.loads(item["record_json"])
                    for item in db.execute(
                        "SELECT record_json FROM research_project_evidence "
                        "WHERE project_id=? ORDER BY created_at,evidence_id",
                        (project_id,),
                    )
                ]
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

    def record_evidence(self, project_id: str, evidence: dict) -> dict:
        if not isinstance(evidence, dict):
            raise TypeError("evidence must be a JSON object")
        with self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM research_projects WHERE project_id=?", (project_id,)
            ).fetchone():
                raise ValueError(f"Research project not found: {project_id}")
            self._insert_evidence_row(db, project_id, evidence)
            rows = db.execute(
                "SELECT evidence_id,identity_key,record_json FROM research_project_evidence "
                "WHERE project_id=? ORDER BY created_at,evidence_id",
                (project_id,),
            ).fetchall()
            all_evidence = [json.loads(row["record_json"]) for row in rows]
            db.execute(
                "UPDATE research_projects SET evidence_json=?,updated_at=? WHERE project_id=?",
                (json.dumps(_json_safe(all_evidence), sort_keys=True), _utc_now(), project_id),
            )
            identity_key = evidence_identity(evidence)
            saved_row = next(row for row in rows if row["identity_key"] == identity_key)
        return json.loads(saved_row["record_json"])

    def record_inference(self, project_id: str, task_id: str | None,
                         inference_type: str, record: dict) -> dict:
        if not isinstance(record, dict):
            raise TypeError("inference record must be a JSON object")
        inference_id = str(uuid.uuid4())
        now = _utc_now()
        with self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM research_projects WHERE project_id=?", (project_id,)
            ).fetchone():
                raise ValueError(f"Research project not found: {project_id}")
            db.execute(
                """INSERT INTO research_inference_records
                   (inference_id,project_id,task_id,inference_type,record_json,created_at)
                   VALUES (?,?,?,?,?,?)""",
                (
                    inference_id, project_id, task_id, inference_type,
                    json.dumps(_json_safe(record), sort_keys=True), now,
                ),
            )
        return {
            "inference_id": inference_id,
            "project_id": project_id,
            "task_id": task_id,
            "inference_type": inference_type,
            "created_at": now,
            "record": record,
        }

    def inference_history(self, project_id: str, limit=50) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT inference_id,project_id,task_id,inference_type,record_json,created_at
                   FROM research_inference_records
                   WHERE project_id=? ORDER BY created_at DESC,inference_id DESC LIMIT ?""",
                (project_id, int(limit)),
            ).fetchall()
        return [
            {
                "inference_id": row["inference_id"],
                "project_id": row["project_id"],
                "task_id": row["task_id"],
                "inference_type": row["inference_type"],
                "created_at": row["created_at"],
                "record": json.loads(row["record_json"]),
            }
            for row in rows
        ]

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
        if result.get("sources_recorded") or result.get("missing_source_coverage_report"):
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

    elif task_type == "validation":
        if result.get("predictions_frozen"):
            assertions["predictions_frozen"] = True
        if result.get("dataset_search") is not None:
            assertions["dataset_search_recorded"] = True
        if result.get("validation_run_id") or result.get("no_validation_reason"):
            assertions["falsification_recorded"] = True
        status = "completed" if all(assertions.values()) and result.get(
            "validation_run_id"
        ) else "inconclusive"
        reason = None if status == "completed" else result.get(
            "no_validation_reason",
            "No held-out validation dataset was available.",
        )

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
            metadata = search_literature(
                arxiv_query or project.question,
                max_results=5,
                cache_dir="phy_literature_cache",
            )
            for paper in metadata.get("papers", []):
                url = paper.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    content_status = paper.get("content_status", "metadata_only")
                    sources.append({
                        "title": paper.get("title"),
                        "url": url,
                        "retrieval_time": paper.get("retrieval_time"),
                        "review_status": paper.get("review_status", "unreviewed"),
                        "scientific_content_reviewed": paper.get(
                            "scientific_content_reviewed", False
                        ),
                        "content_type": f"literature_{content_status}",
                        "provider": paper.get("source"),
                        "identifiers": paper.get("identifiers", {}),
                        "abstract_available": bool(paper.get("abstract")),
                        "abstract_claims": paper.get("abstract_claims", []),
                        "limitations": [
                            "Metadata and abstract retrieval is not a scientific paper review.",
                        ],
                    })
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

    knowledge_complete = True
    literature_metadata = metadata if literature and "metadata" in locals() else None
    constraint_checks = [check_equation(claim) for claim in claims]
    gap_assessment = identify_knowledge_gaps(
        project.question,
        literature_metadata,
        claims,
    )
    hypothesis_basis = build_physics_hypothesis_basis(
        project.question,
        literature_metadata,
        claims,
    )
    return {
        "knowledge_search_complete": knowledge_complete,
        "sources_recorded": bool(sources),
        "missing_source_coverage_report": None if sources else {
            "status": "no_sources_found",
            "detail": (
                "The local knowledge search and optional metadata search found no source records; "
                "this is a coverage gap, not evidence that no relevant literature exists."
            ),
        },
        "local_claim_count": len(claims),
        "local_concept_count": len(concepts),
        "sources": sources,
        "literature_metadata_attempted": bool(literature),
        "literature_metadata": literature_metadata,
        "constraint_checks": constraint_checks,
        "research_gap_assessment": gap_assessment,
        "physics_hypothesis_basis": hypothesis_basis,
        "coverage_limitations": [
            "Local knowledge and arXiv metadata searches are not a complete literature review.",
        ],
    }


def _execute_computational_task(project: ResearchProject, task: ResearchTask,
                                discover: bool, providers, dataset_cache_dir,
                                seed: int, deadline: float, input_dataset=None,
                                input_units=None, input_provenance=None,
                                input_outputs=None) -> dict:
    if time.monotonic() >= deadline:
        raise RuntimeBudgetExhaustedProject("project runtime budget exhausted")
    dataset = input_dataset
    units = input_units
    dataset_provenance = dict(input_provenance or {}) if dataset is not None else None
    provider_outcome = {
        "discover_attempted": bool(discover and dataset is None),
        "providers": list(providers or []) if dataset is None else [],
        "local_dataset_supplied": dataset is not None,
    }

    if discover and dataset is None:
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
        input_tables = _dataset_input_tables(dataset)
        if not input_tables or not input_tables[0]:
            raise ValueError("The supplied project dataset has no numeric columns")
        candidate_variables = list(input_tables[0])
        discovered_outputs = []
        dependent_names = project.analysis["candidate_dependent_variables"]
        for name in dependent_names:
            normalized = name.lower()
            for candidate in candidate_variables:
                candidate_normalized = re.sub(r"[^a-z0-9]+", "", candidate.lower())
                phrase_normalized = re.sub(r"[^a-z0-9]+", "", normalized)
                if (
                    phrase_normalized
                    and (
                        phrase_normalized in candidate_normalized
                        or candidate_normalized in phrase_normalized
                    )
                ):
                    discovered_outputs.append(candidate)
                    break
        if not discovered_outputs:
            if "P" in candidate_variables:
                discovered_outputs = ["P"]
            else:
                discovered_outputs = [candidate_variables[-1]]
        selected_outputs = input_outputs or discovered_outputs
        report = run_investigation(
            project.question,
            field=project.field,
            dataset=dataset,
            units=units,
            outputs=selected_outputs,
            database=_active_database,
            memory=False,
            seed=seed,
            dataset_provenance=dataset_provenance,
            deadline=deadline,
        )

    analysis_complete = report.get("status") not in ("failed",)
    validation_recorded = bool(report.get("validation"))
    if dataset is None:
        input_tables = None
    hypothesis_fingerprints = {}
    if input_tables is not None:
        for hypothesis in report.get("hypotheses", []):
            fingerprints = _fingerprint_hypothesis(hypothesis, input_tables)
            if fingerprints is not None:
                hypothesis_fingerprints[hypothesis_key(hypothesis)] = fingerprints
    inference = None
    if input_tables:
        table = input_tables[0]
        dependent_names = [
            name for name in selected_outputs
            if name in table
        ] if dataset is not None else []
        if not dependent_names:
            dependent_names = [
                name for name in table
                if name in project.analysis.get("candidate_dependent_variables", [])
            ]
        dependent = dependent_names[0] if dependent_names else None
        if dependent:
            try:
                inference = fit_power_law_candidates(
                    table,
                    dependent,
                    uncertainty=None,
                    seed=seed,
                )
                if inference.get("status") == "available":
                    models = inference["models"]
                    plan = report.get("experiment_plan") or {}
                    settings = plan.get("settings", [])
                    prediction_map = {}
                    for setting_index, setting in enumerate(settings):
                        key = json.dumps(setting.get("set", {}), sort_keys=True)
                        prediction_map[key] = setting.get("predictions", {})
                    if prediction_map:
                        inference["experiment_design"] = rank_experiment_settings(
                            prediction_map,
                            parameter_sensitivity={
                                key: len(value)
                                for key, value in prediction_map.items()
                            },
                        )
                    else:
                        inference["experiment_design"] = rank_experiment_settings({
                            "no_discriminating_setting_identified": {
                                model["equation"]: model["information_criteria"]["AIC"]
                                for model in models
                            }
                        })
            except (ValueError, TypeError) as exc:
                inference = {
                    "status": "not_performed",
                    "reason": str(exc),
                }
        else:
            inference = {
                "status": "not_performed",
                "reason": "No dependent variable could be identified for generic inference.",
            }
    return {
        "provider": provider_outcome,
        "investigation_id": report.get("id"),
        "investigation_status": report.get("status"),
        "analysis_complete": analysis_complete,
        "validation_recorded": validation_recorded,
        "inference": inference,
        "hypotheses": report.get("hypotheses", []),
        "validation": report.get("validation", {}),
        "dataset": report.get("dataset", {}),
        "observation_fingerprints": (
            observation_fingerprints(input_tables) if input_tables is not None else None
        ),
        "hypothesis_observation_fingerprints": hypothesis_fingerprints,
        "gap": report.get("gap", {}),
    }


def _execute_validation_task(project: ResearchProject,
                             development_result: dict, discover: bool,
                             providers, dataset_cache_dir, seed: int,
                             deadline: float) -> dict:
    """Search for distinct validation evidence and evaluate frozen predictions."""
    hypotheses = development_result.get("hypotheses") or []
    if not hypotheses:
        return {
            "predictions_frozen": False,
            "dataset_search": {"status": "not_run", "reason": "No hypotheses were generated."},
            "no_validation_reason": "There are no serialized hypotheses to test unchanged.",
            "retryable": False,
        }
    if not discover:
        return {
            "predictions_frozen": True,
            "dataset_search": {"status": "disabled", "errors": []},
            "no_validation_reason": "Dataset discovery is disabled; no independent evidence was supplied.",
            "retryable": False,
        }

    if time.monotonic() >= deadline:
        raise RuntimeBudgetExhaustedProject("project runtime budget exhausted")

    registry = default_registry(dataset_cache_dir)
    query_variables = {
        name: item["unit"]
        for name, item in project.analysis.get("physical_quantities", {}).items()
        if item.get("unit") not in (None, "", "unknown")
    }
    query = DatasetQuery(
        question=project.question,
        field=project.field,
        keywords=list(project.concepts),
        variables=query_variables,
        max_results=10,
    )
    search = registry.search(
        query,
        providers=providers,
        limit=10,
        require_variables=False,
    )

    development_provider = development_result.get("provider", {}).get(
        "selected_candidate", {}
    ).get("candidate", {})
    development_key = (
        f"{development_provider.get('provider_id')}:{development_provider.get('dataset_id')}"
        if development_provider.get("dataset_id") else None
    )
    development_url = development_provider.get("url")
    development_dataset = development_result.get("dataset") or {}
    development_digest = development_dataset.get("sha256")
    used = {
        "dataset_key": development_key,
        "url": development_url,
        "sha256": development_digest,
    }
    rejected = []
    for item in search.get("candidates", []):
        candidate = item.get("candidate") or {}
        if item.get("assessment", {}).get("decision") != "accepted":
            continue
        key = f"{candidate.get('provider_id')}:{candidate.get('dataset_id')}"
        if (development_key and key == development_key) or (
            development_url and candidate.get("url") == development_url
        ):
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": "Candidate is the development dataset and cannot serve as new validation evidence.",
            })
            continue
        if time.monotonic() >= deadline:
            raise RuntimeBudgetExhaustedProject("project runtime budget exhausted")
        try:
            payload = registry.fetch(candidate, cache_dir=dataset_cache_dir)
            validation = validate_payload(payload)
        except (
            DatasetSourceError,
            OSError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
        ) as exc:
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": f"Fetch or parse failed: {type(exc).__name__}: {exc}",
            })
            continue
        if not validation.get("ok"):
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": "Structural validation failed.",
                "validation": validation,
            })
            continue
        available_variables = set(payload.dataset)
        testable_hypotheses = [
            hypothesis for hypothesis in hypotheses
            if hypothesis.get("relation_model")
            and set(hypothesis.get("variables", ())) <= available_variables
        ]
        if not testable_hypotheses:
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": "Dataset lacks the variables needed by every frozen hypothesis.",
            })
            continue
        if development_digest and payload.content_sha256 == development_digest:
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": "Downloaded content hash matches the development dataset.",
            })
            continue
        candidate_fingerprints = observation_fingerprints(payload.dataset)
        development_fingerprints = development_result.get("observation_fingerprints")
        if (
            isinstance(candidate_fingerprints, dict)
            and candidate_fingerprints.get("complete")
            and isinstance(development_fingerprints, dict)
            and development_fingerprints.get("complete")
            and candidate_fingerprints.get("schema")
            and candidate_fingerprints.get("schema")
            == development_fingerprints.get("schema")
        ):
            shared_rows = (
                set(candidate_fingerprints.get("fingerprints", ()))
                & set(development_fingerprints.get("fingerprints", ()))
            )
            if shared_rows:
                rejected.append({
                    "dataset_id": candidate.get("dataset_id"),
                    "reason": (
                        "Canonical observation fingerprints overlap the development "
                        "observations; this dataset was not used for validation."
                    ),
                    "overlapping_observations": len(shared_rows),
                })
                continue

        provenance = {
            "data_kind": payload.data_kind,
            "source": payload.url,
            "url": payload.url,
            "source_label": candidate.get("provider_id"),
            "provider": candidate.get("provider_id"),
            "provider_id": candidate.get("provider_id"),
            "dataset_id": candidate.get("dataset_id"),
            "retrieved_at": payload.retrieved_at,
            "license": payload.license,
            "attribution": payload.attribution,
            "sha256": payload.content_sha256,
            "limitations": list(payload.limitations),
        }
        try:
            validated = validate_project_hypotheses(
                project.project_id,
                payload.dataset,
                units=payload.units,
                provenance=provenance,
                database=_active_database,
                seed=seed,
            )
        except (ValueError, TypeError) as exc:
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": f"Fixed-prediction evaluation unavailable: {exc}",
            })
            continue
        validation_runs = validated.results.get("validation_runs", [])
        if not validation_runs:
            rejected.append({
                "dataset_id": candidate.get("dataset_id"),
                "reason": "Fixed-prediction validation did not persist a validation run.",
            })
            continue
        validation_run = validation_runs[-1]
        records = [
            item for item in validated.evidence
            if item.get("validation_run_id") == validation_run["validation_run_id"]
        ]
        return {
            "predictions_frozen": True,
            "dataset_search": {
                "status": "selected",
                "query": search.get("query"),
                "errors": search.get("errors", []),
                "rejected": rejected,
                "selected_candidate": item,
                "used_development_source": used,
            },
            "validation_run_id": validation_run["validation_run_id"],
            "dataset": {
                "provider_id": candidate.get("provider_id"),
                "dataset_id": candidate.get("dataset_id"),
                "url": payload.url,
                "sha256": payload.content_sha256,
                "retrieved_at": payload.retrieved_at,
                "data_kind": payload.data_kind,
                "license": payload.license,
                "attribution": payload.attribution,
            },
            "validation_results": validation_run["validation_results"],
            "outcomes": {
                outcome: sum(
                    1 for result in validation_run["validation_results"]
                    if result.get("outcome") == outcome
                )
                for outcome in ("supporting", "contradicting", "unavailable")
            },
            "evidence_ids": [record.get("evidence_id") for record in records],
            "independence_summary": {
                status: sum(
                    1 for record in records
                    if record.get("independence_assessment", {}).get("status") == status
                )
                for status in ("independent", "not_independent", "unknown")
            },
            "retryable": False,
        }

    errors = search.get("errors", [])
    reason = (
        "No distinct, structurally valid dataset with the required variables was found."
    )
    if errors:
        reason += " Provider failures are recorded in the dataset search outcome."
    return {
        "predictions_frozen": True,
        "dataset_search": {
            "status": "no_suitable_candidate",
            "query": search.get("query"),
            "errors": errors,
            "rejected": rejected,
            "used_development_source": used,
        },
        "no_validation_reason": reason,
        "retryable": bool(errors),
    }


def _fingerprint_hypothesis(hypothesis, experiments):
    variables = set(hypothesis.get("variables", []))
    if not variables:
        return None
    columns = []
    for experiment in experiments:
        values = experiment.get("cols", experiment) if isinstance(experiment, dict) else experiment.cols
        if not variables <= set(values):
            return None
        columns.append({name: values[name] for name in sorted(variables)})
    return observation_fingerprints(columns)


def _dataset_input_tables(dataset):
    from phy_research import engine

    items = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    tables = []
    for item in items:
        if isinstance(item, (str, Path)):
            raw_table = engine._read_csv_table(str(item))
            table = {}
            for header, values in raw_table.items():
                name, _ = engine.split_header(header)
                table[name] = values
            tables.append(table)
        elif isinstance(item, dict):
            tables.append(item)
        else:
            raw_table = engine._table_from(item)
            tables.append({str(name): values for name, values in raw_table.items()})
    return tables


def _hypothesis_evidence(project_id, task_result):
    dataset = dict(task_result.get("dataset") or {})
    if not dataset.get("sha256") and not dataset.get("provenance"):
        return []
    dataset["observation_fingerprints"] = task_result.get("observation_fingerprints")
    hypotheses = task_result.get("hypotheses") or []
    fingerprints_by_hypothesis = task_result.get(
        "hypothesis_observation_fingerprints", {}
    )
    records = []
    for hypothesis in hypotheses:
        identifier = hypothesis_key(hypothesis)
        hypothesis_dataset = dict(dataset)
        hypothesis_dataset["observation_fingerprints"] = fingerprints_by_hypothesis.get(
            identifier, task_result.get("observation_fingerprints")
        )
        validation = hypothesis.get("validation", {})
        records.append({
            "project_id": project_id,
            "hypothesis_id": identifier,
            "hypothesis": {
                "relation": hypothesis.get("relation"),
                "relation_model": hypothesis.get("relation_model"),
                "classification": hypothesis.get("classification"),
            },
            "prediction": {
                "equation": hypothesis.get("relation"),
                "fixed_coefficients": False,
                "basis": "Candidate equation inferred from this dataset; not an independent test.",
            },
            "evidence_class": dataset.get("data_kind", "user_provided_unclassified"),
            "analysis_class": "computational",
            "role": "development",
            "partition_usage": {
                "training": "used for candidate generation",
                "development": "used for candidate selection",
                "final_holdout": "evaluated but not used for selection",
                "independent_dataset_validation": "not performed",
            },
            "dataset": hypothesis_dataset,
            "validation_method": {
                "method": "candidate discovery with separate training, development, and final holdout partitions",
                "strategy": validation.get("strategy"),
                "final_holdout_used_for_selection": False,
            },
            "result": validation,
            "outcome": "model_development_only",
            "uncertainty": (task_result.get("validation") or {}).get(
                "measurement_uncertainty", {"status": "not_available"}
            ),
            "limitations": list(hypothesis.get("limitations", [])) + [
                "Within-dataset held-out rows are not independent datasets.",
                "Model fit or low prediction error does not establish a physical law.",
            ],
            "independence_assessment": {
                "status": "not_independent",
                "reason": "The dataset was used to generate or select this hypothesis.",
                "overlap": [],
            },
        })
    return records


def _project_hypotheses(project, additional_evidence=()):
    found = {}
    for task in project.tasks:
        for hypothesis in task.result.get("hypotheses", []):
            try:
                identifier = hypothesis_key(hypothesis)
            except ValueError:
                continue
            found.setdefault(identifier, {
                **hypothesis,
                "hypothesis_id": identifier,
            })
    for evidence in (*project.evidence, *additional_evidence):
        hypothesis = evidence.get("hypothesis")
        if isinstance(hypothesis, dict):
            identifier = evidence.get("hypothesis_id")
            if identifier:
                found.setdefault(identifier, {**hypothesis, "hypothesis_id": identifier})
    return list(found.values())


def validate_project_hypotheses(project_id: str, dataset, units=None,
                               provenance=None, database="phy_research.sqlite3",
                               seed=42, accept_err=0.02,
                               measurement_uncertainties=None) -> ResearchProject:
    """Test saved equations unchanged on a new dataset without searching for new models."""
    from phy_research import (
        _align_measurement_uncertainties,
        _dataset_digest,
        ResearchRepository,
        engine,
    )

    if not 0 < float(accept_err) < 1:
        raise ValueError("accept_err must be between 0 and 1")
    provenance = dict(provenance or {})
    if ("independent_validation" in provenance
            and not isinstance(provenance["independent_validation"], bool)):
        raise ValueError("provenance.independent_validation must be boolean when supplied")
    repository = ResearchProjectRepository(database)
    project = repository.get_project(project_id)
    if project is None:
        raise ValueError(f"Research project not found: {project_id}")
    prior_tasks = [
        task for task in project.tasks
        if task.task_type == "computational" and task.result.get("investigation_id")
    ]
    if not prior_tasks:
        raise ValueError("The project has no persisted computational investigation to validate")
    original_task = prior_tasks[-1]
    original_report = ResearchRepository(database).get_investigation(
        original_task.result["investigation_id"]
    )
    if original_report is None:
        raise ValueError("The project's source investigation is missing from persistence")
    hypotheses = list(original_report.get("hypotheses", []))
    background_by_id = {
        model.get("id"): model
        for model in original_report.get("background", [])
        if isinstance(model, dict) and model.get("id")
    }
    known_comparisons = original_report.get("validation", {}).get(
        "catalog_model_comparisons", []
    )
    existing_hypothesis_ids = {
        hypothesis_key(item) for item in hypotheses
    }
    for comparison in known_comparisons:
        if not isinstance(comparison, dict):
            continue
        model = background_by_id.get(comparison.get("id"))
        relation_object = ResearchRepository.relation_for(model) if model else None
        relation_model = (
            engine.relation_to_dict(relation_object) if relation_object is not None else None
        )
        if not isinstance(relation_model, dict):
            continue
        known_hypothesis = {
            "relation": comparison.get("relation"),
            "relation_model": relation_model,
            "classification": "known",
            "title": comparison.get("title") or (model or {}).get("title"),
            "source": (model or {}).get("source"),
            "origin": "curated_catalog_model",
        }
        identifier = hypothesis_key(known_hypothesis)
        if identifier not in existing_hypothesis_ids:
            hypotheses.append(known_hypothesis)
            existing_hypothesis_ids.add(identifier)
    if not hypotheses:
        raise ValueError(
            "The source investigation has no explicit or curated fixed equations to test"
        )

    input_tables = _dataset_input_tables(dataset)
    supplied_ids = provenance.get("observation_ids")
    if "observation_ids" in provenance and not isinstance(supplied_ids, list):
        raise ValueError("provenance.observation_ids must be a list when supplied")
    observation_ids = supplied_ids
    fingerprints = observation_fingerprints(input_tables, observation_ids=observation_ids)
    digest, digest_scope = _dataset_digest(None, dataset)
    parent_dataset = original_report.get("dataset", {})
    if digest and digest == parent_dataset.get("sha256"):
        provenance["independent_validation"] = False
        provenance["independence_reason"] = (
            "The validation dataset has the same content digest as the hypothesis-development dataset."
        )
    data_kind = provenance.get("data_kind", "user_provided_unclassified")
    if data_kind not in (
        "observed", "observational", "experimental", "published",
        "published_observational", "published_experimental", "catalogue",
        "simulated", "user_provided_unclassified",
    ):
        raise ValueError("provenance.data_kind is not a supported evidence classification")
    provenance["observation_fingerprints"] = fingerprints

    experiments, notes = engine.to_experiments(dataset)
    dimensions = {}
    for variable, unit in (units or {}).items():
        dimension = engine.parse_units(unit)
        if dimension is not None:
            dimensions[variable] = dimension
    if len(dimensions) < 2:
        dimensions = None
    config = engine.Config(seed=int(seed), accept_err=float(accept_err), verbose=False)
    bundle = engine.DataBundle(
        experiments,
        config,
        dims=dimensions,
        base_dims=engine.BASE_UNITS if dimensions else None,
    )
    dataset_record = {
        "sha256": digest,
        "digest_scope": digest_scope,
        "source": provenance.get("url") or provenance.get("source"),
        "dataset_id": provenance.get("dataset_id"),
        "provider": provenance.get("provider_id") or provenance.get("provider"),
        "data_kind": data_kind,
        "provenance": provenance,
        "observation_fingerprints": fingerprints,
        "rows": int(bundle.full.n),
        "experiments": int(bundle.full.n_exp),
        "units": dict(units or {}),
        "coverage": {
            "variable_ranges": {
                name: {
                    "minimum": float(np.min(bundle.full.cols[name])),
                    "maximum": float(np.max(bundle.full.cols[name])),
                }
                for name in bundle.variables
                if len(bundle.full.cols[name]) and np.all(np.isfinite(bundle.full.cols[name]))
            },
            "rows": int(bundle.full.n),
            "experiments": int(bundle.full.n_exp),
        },
    }
    aligned_uncertainties = None
    if measurement_uncertainties is not None:
        aligned_uncertainties, _ = _align_measurement_uncertainties(
            dataset, measurement_uncertainties
        )
        if bundle.full.n_exp != 1:
            raise ValueError(
                "measurement_uncertainties currently require one validation experiment"
            )
    results = []
    pending = []
    for hypothesis in hypotheses:
        identifier = hypothesis_key(hypothesis)
        model = hypothesis.get("relation_model")
        fingerprints_for_hypothesis = None
        if not isinstance(model, dict):
            check = {
                "status": "unavailable",
                "reason": "The saved hypothesis has no serialized equation for fixed-model testing.",
            }
        else:
            relation = engine.relation_from_dict(model)
            missing = sorted(relation.variables() - set(bundle.full.cols))
            if missing:
                check = {
                    "status": "unavailable",
                    "missing_variables": missing,
                    "reason": "The validation dataset lacks variables required by the saved equation.",
                }
            else:
                fingerprints_for_hypothesis = _fingerprint_hypothesis(
                    hypothesis, bundle.experiments
                )
                stats = engine.evaluate_relation(relation, bundle)
                dimensions_status = engine.dim_status(relation, bundle)
                dimensional_failure = dimensions_status.startswith("INCONSISTENT")
                passed = (
                    not dimensional_failure
                    and np.isfinite(stats["test"])
                    and stats["test"] <= float(accept_err)
                )
                check = {
                    "status": (
                        "dimensionally_inconsistent" if dimensional_failure else
                        "held_out_screen_pass" if passed else "held_out_screen_fail"
                    ),
                    "held_out_median_relative_error": float(stats["test"]),
                    "maximum_validation_experiment_error": float(stats["max_exp"]),
                    "comparison_threshold": float(accept_err),
                    "dimensions": dimensions_status,
                    "validation_strategy": bundle.validation_strategy,
                    "coefficients_refit": False,
                    "passes_screen": bool(passed),
                }
        hypothesis_provenance = dict(provenance)
        if fingerprints_for_hypothesis is not None:
            hypothesis_provenance["observation_fingerprints"] = fingerprints_for_hypothesis
        hypothesis_dataset = dict(dataset_record)
        hypothesis_dataset["provenance"] = hypothesis_provenance
        hypothesis_dataset["observation_fingerprints"] = (
            fingerprints_for_hypothesis or fingerprints
        )
        outcome = (
            "supporting" if check["status"] == "held_out_screen_pass" else
            "contradicting" if check["status"] in (
                "held_out_screen_fail", "dimensionally_inconsistent",
            ) else "unavailable"
        )
        uncertainty = {
            "status": "unavailable",
            "reason": "No per-observation measurement uncertainty was supplied.",
            "used_for_fit_or_acceptance": False,
        }
        response = relation.lhs_var() if model and check["status"] != "unavailable" else None
        if aligned_uncertainties and response in aligned_uncertainties:
            sigma = np.asarray(aligned_uncertainties[response], dtype=float)
            observed = relation.lhs.eval(bundle.full.cols)
            predicted = relation.rhs_value(bundle.full.cols)
            if len(sigma) == len(observed):
                usable = (
                    np.isfinite(observed) & np.isfinite(predicted)
                    & np.isfinite(sigma) & (sigma > 0)
                )
                if int(usable.sum()) >= 3:
                    standardized = np.abs(observed[usable] - predicted[usable]) / sigma[usable]
                    uncertainty = {
                        "status": "diagnostic_only",
                        "method": "absolute prediction residual divided by supplied response uncertainty",
                        "rows_with_uncertainties": int(usable.sum()),
                        "median_absolute_standardized_residual": float(np.median(standardized)),
                        "fraction_within_one_sigma": float(np.mean(standardized <= 1)),
                        "fraction_within_two_sigma": float(np.mean(standardized <= 2)),
                        "used_for_fit_or_acceptance": False,
                        "limitations": [
                            "Only response uncertainty is included; predictor uncertainty and covariance are not propagated.",
                            "This is not a calibrated goodness-of-fit probability or a test of practical significance.",
                        ],
                    }
                else:
                    uncertainty["reason"] = (
                        "Fewer than three rows had positive finite response uncertainties."
                    )
        record = {
            "project_id": project_id,
            "hypothesis_id": identifier,
            "hypothesis": {
                key: hypothesis.get(key)
                for key in (
                    "relation", "relation_model", "classification",
                    "title", "source", "origin",
                )
            },
            "prediction": {
                "equation": hypothesis.get("relation"),
                "relation_model": hypothesis.get("relation_model"),
                "origin": hypothesis.get("origin", "project_candidate"),
                "coefficients_refit": False,
            },
            "evidence_class": data_kind,
            "analysis_class": "computational",
            "role": "heldout_validation",
            "partition_usage": {
                "training": "not used for fitting",
                "development": "not used for selection",
                "final_holdout": "fixed equation evaluated on this untouched dataset partition",
                "independent_dataset_validation": "assessed from dataset provenance and overlap checks",
            },
            "dataset": hypothesis_dataset,
            "validation_method": {
                "method": "fixed-equation evaluation on a deterministic held-out partition; no fitting or candidate search",
                "strategy": bundle.validation_strategy,
                "final_holdout_used_for_selection": False,
                "threshold": float(accept_err),
                "seed": int(seed),
                "threshold_interpretation": (
                    "Heuristic prediction-error screen, not statistical significance or practical significance."
                ),
            },
            "result": check,
            "outcome": outcome,
            "uncertainty": uncertainty,
            "limitations": list(provenance.get("limitations", [])) + [
                "A passing held-out screen is not experimental confirmation or proof of a physical law.",
                "Statistical dependence among observations, sampling bias, and measurement-systematics require expert assessment.",
                "Dataset coverage is limited to the reported variables and ranges.",
            ],
        }
        record["independence_assessment"] = assess_independence(
            record, [*project.evidence, *pending]
        )
        pending.append(record)
        results.append({
            "hypothesis_id": identifier,
            "relation": hypothesis.get("relation"),
            "outcome": outcome,
            "dataset_suitable": check["status"] != "unavailable",
            "independence": record["independence_assessment"],
            "result": check,
        })
    dataset_record["hypothesis_suitability"] = [
        {
            "hypothesis_id": item["hypothesis_id"],
            "suitable": item["dataset_suitable"],
            "reason": item["result"].get("reason"),
            "missing_variables": item["result"].get("missing_variables", []),
        }
        for item in results
    ]
    validation_run_id = str(uuid.uuid4())
    for record, result in zip(pending, results):
        record["validation_run_id"] = validation_run_id
        record["identity_key"] = evidence_identity(record)
        record["evidence_id"] = uuid.uuid5(
            uuid.NAMESPACE_URL, f"phy-discover:{project_id}:{record['identity_key']}"
        ).hex
        result["evidence_id"] = record["evidence_id"]
    validation_runs = list(project.results.get("validation_runs", []))
    validation_runs.append({
        "validation_run_id": validation_run_id,
        "created_at": _utc_now(),
        "dataset_sha256": digest,
        "validation_results": results,
        "notes": notes,
    })
    project_results = dict(project.results)
    project_results["validation_runs"] = validation_runs
    combined_evidence = [*project.evidence, *pending]
    conclusion = synthesize_evidence(
        _project_hypotheses(project, pending), combined_evidence
    )
    conclusion["next_useful_investigation"] = _next_useful_investigation(project)
    repository.update_project(
        project_id,
        evidence=combined_evidence,
        conclusion=conclusion,
        results=project_results,
    )
    return repository.get_project(project_id)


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
    inference = prior_results.get("inference")
    if isinstance(inference, dict):
        plan["inference_status"] = inference.get("status")
        plan["model_comparison"] = [
            {
                "equation": model.get("equation"),
                "AIC": model.get("information_criteria", {}).get("AIC"),
                "BIC": model.get("information_criteria", {}).get("BIC"),
                "identifiability": model.get("identifiability"),
                "stability": model.get("stability", {}).get("status"),
            }
            for model in inference.get("models", [])
        ]
        plan["recommended_experiment_design"] = (
            inference.get("experiment_design", {}).get("recommendations", [])[:3]
        )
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
                         seed=42, resume=False, dataset=None, units=None,
                         dataset_provenance=None, outputs=None) -> ResearchProject:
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
        if (
            task.task_type == "validation"
            and task.status == "inconclusive"
            and task.result.get("retryable")
        ):
            repository.update_task(
                task.task_id,
                "queued",
                result=task.result,
                satisfied=task.satisfied_assertions,
                failure_reason="Retrying validation after a transient provider failure.",
            )
            continue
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
        "discover_datasets": bool(discover and dataset is None),
        "user_dataset_supplied": dataset is not None,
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
    for existing_task in project.tasks:
        if (existing_task.task_type == "computational"
                and existing_task.status == "completed"):
            prior_results.update(existing_task.result)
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
                        project, task, discover, providers, dataset_cache_dir, seed, deadline,
                        input_dataset=dataset,
                        input_units=units,
                        input_provenance=dataset_provenance,
                        input_outputs=outputs,
                    )
                if task_result.get("inference"):
                    repository.record_inference(
                        project.project_id,
                        task.task_id,
                        "parameter_and_model_inference",
                        task_result["inference"],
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
                    evidence.extend(_hypothesis_evidence(project_id, task_result))
                if task_result.get("aether_execution"):
                    evidence.append({
                        "evidence_class": "computational",
                        "independent": False,
                        "provider": "aether",
                        "reference": task_result["aether_execution"],
                        "limitations": task_result["limitations"],
                    })
            elif task.task_type == "validation":
                task_result = _execute_validation_task(
                    project,
                    prior_results,
                    discover,
                    providers,
                    dataset_cache_dir,
                    seed,
                    deadline,
                )
                if task_result.get("validation_run_id"):
                    validated_project = repository.get_project(project_id)
                    validation_run_id = task_result["validation_run_id"]
                    validation_records = [
                        item for item in validated_project.evidence
                        if item.get("validation_run_id") == validation_run_id
                    ]
                    existing_ids = {
                        item.get("evidence_id") for item in evidence
                    }
                    evidence.extend(
                        item for item in validation_records
                        if item.get("evidence_id") not in existing_ids
                    )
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
            if (
                task.task_type == "computational"
                and status == "completed"
                and task_result.get("hypotheses")
            ):
                repository.add_task(
                    project_id,
                    "validation",
                    "Falsify frozen hypotheses on distinct evidence",
                    "Search for a new suitable source, exclude the development dataset, "
                    "evaluate saved predictions without refitting, and preserve contradictions.",
                    dependencies=[task.task_id],
                    required_assertions=DEFAULT_ASSERTIONS["validation"],
                    priority=45,
                )
                inference = task_result.get("inference")
                if isinstance(inference, dict) and inference.get("status") == "available":
                    current_project = repository.get_project(project_id)
                    if not any(
                        item.title == "Test the highest-information discriminating observation"
                        for item in current_project.tasks
                    ):
                        repository.add_task(
                            project_id,
                            "experimental",
                            "Test the highest-information discriminating observation",
                            "Use the inference-ranked settings to propose an observation that "
                            "separates competing predictions; retain uncertainty and feasibility.",
                            dependencies=[task.task_id],
                            required_assertions=DEFAULT_ASSERTIONS["experimental"],
                            priority=55,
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

    hypotheses = _project_hypotheses(project)
    synthesis = synthesize_evidence(hypotheses, evidence)
    synthesis["next_useful_investigation"] = _next_useful_investigation(project)
    synthesis["execution_summary"] = conclusion
    inference_history = repository.inference_history(project_id, limit=20)
    primary_inference = (
        inference_history[0]["record"] if inference_history else None
    )
    scientific = scientific_conclusion(
        evidence,
        competing_models=(
            primary_inference.get("models", [])
            if isinstance(primary_inference, dict)
            else []
        ),
        inference=(
            primary_inference.get("models", [None])[0]
            if isinstance(primary_inference, dict)
            and primary_inference.get("models")
            else None
        ),
    )
    synthesis["scientific_conclusion"] = scientific
    synthesis["inference_history"] = [
        {
            "inference_id": item["inference_id"],
            "task_id": item["task_id"],
            "inference_type": item["inference_type"],
            "created_at": item["created_at"],
            "status": item["record"].get("status"),
        }
        for item in inference_history
    ]
    results = dict(project.results)
    results.update({
        "executed_tasks": executed,
        "stopping_condition": (
            "runtime limit reached" if time.monotonic() >= deadline
            else "maximum cycles reached" if executed >= int(max_cycles)
            else "no eligible tasks remain"
        ),
    })
    repository.update_project(
        project_id,
        status=status,
        sources=sources,
        evidence=evidence,
        results=results,
        conclusion=synthesis,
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
    inference_results = []
    for task in project.tasks:
        if isinstance(task.result, dict) and isinstance(task.result.get("inference"), dict):
            inference_results.append(task.result["inference"])
    for inference in inference_results:
        if inference.get("status") == "available":
            for model in inference.get("models", []):
                if model.get("identifiability") in ("poorly_constrained", "unidentifiable_or_singular"):
                    return "Schedule additional parameter-estimation observations to improve identifiability."
                if model.get("stability", {}).get("status") == "unstable":
                    return "Perform robustness analysis and independent validation before trusting this model."
            if inference.get("models"):
                return "Select the best-ranked discriminating observation and test competing predictions."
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
        "- Feasibility: " + json.dumps(
            _json_safe(project.analysis.get("feasibility", {})),
            sort_keys=True,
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
    lines += ["- Research objectives:"]
    lines.extend([
        f"  - {item}"
        for item in project.analysis.get("research_objectives", [])
    ] or ["  - none recorded"])
    lines += ["- Evidence requirements:"]
    for requirement in project.analysis.get("evidence_requirements", []):
        lines.append(
            f"  - {requirement['objective']} "
            f"(support: {requirement['support']}; contradiction: {requirement['contradiction']})"
        )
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
            if source.get("content_type") in (
                "arxiv_metadata_only",
                "literature_metadata_only",
            ):
                lines.append(
                    "  - Literature metadata only; the paper and its claims were not reviewed."
                )
            elif source.get("content_type") in (
                "literature_abstract_only",
                "literature_full_text_extracted",
            ):
                lines.append(
                    f"  - Retrieved content level: `{source.get('content_type')}`; "
                    "full-paper review must not be inferred beyond the recorded extraction."
                )
    else:
        lines.append("- No sourced knowledge or literature metadata was recorded.")

    constraint_checks = []
    gap_assessment = None
    hypothesis_basis = None
    for task in project.tasks:
        if isinstance(task.result, dict):
            constraint_checks.extend(task.result.get("constraint_checks", []) or [])
            gap_assessment = task.result.get("research_gap_assessment") or gap_assessment
            hypothesis_basis = task.result.get("physics_hypothesis_basis") or hypothesis_basis
    lines += ["", "## Established physics and constraints"]
    if constraint_checks:
        for check in constraint_checks:
            lines.append(
                f"- `{check.get('entry_id')}`: overall `{check.get('overall_status')}`"
            )
            for item in check.get("checks", []):
                lines.append(
                    f"  - {item['name']}: `{item['status']}` — {item['detail']}"
                )
    else:
        lines.append("- No machine-readable established-physics constraints were retrieved.")
    lines += ["", "## Research-gap assessment"]
    if gap_assessment:
        lines.append(
            f"- Novelty status: `{gap_assessment.get('novelty_status', 'provisional')}`"
        )
        for item in gap_assessment.get("potential_research_opportunities", []):
            lines.append(f"- {item.get('classification')}: {item.get('basis')}")
        for limitation in gap_assessment.get("limitations", []):
            lines.append(f"- Limitation: {limitation}")
    else:
        lines.append("- No research-gap assessment was completed.")

    lines += ["", "## Physics-informed hypothesis basis"]
    if hypothesis_basis:
        conclusion = hypothesis_basis.get("conclusion", {})
        lines.append(f"- Conclusion: `{conclusion.get('status', 'unknown')}` — {conclusion.get('detail', '')}")
        if hypothesis_basis.get("hypotheses"):
            for hypothesis in hypothesis_basis["hypotheses"]:
                lines.append(
                    f"- Established candidate `{hypothesis.get('claim_id')}`: "
                    f"{hypothesis.get('equation')} — {hypothesis.get('prediction')}"
                )
                lines.append(
                    f"  - Falsification condition: {hypothesis.get('falsification_condition')}"
                )
        else:
            lines.append("- No unsupported or newly invented hypothesis was generated.")
    else:
        lines.append("- No physics-informed hypothesis basis was generated.")

    inference_history = project.conclusion.get("inference_history", []) if isinstance(project.conclusion, dict) else []
    lines += ["", "## Scientific inference"]
    if inference_history:
        lines.append(f"- Persistent inference records: {len(inference_history)}")
        for item in inference_history:
            lines.append(
                f"  - `{item.get('inference_id')}`: "
                f"{item.get('inference_type')} — status `{item.get('status')}`"
            )
    else:
        lines.append("- No reusable inference record was persisted.")
    scientific = project.conclusion.get("scientific_conclusion", {}) if isinstance(project.conclusion, dict) else {}
    if scientific:
        lines += [
            "",
            "## Scientific conclusion",
            f"- Classification: `{scientific.get('classification', 'not_testable')}`",
            f"- Supporting independent evidence IDs: "
            f"{', '.join(str(item) for item in scientific.get('supporting_evidence_ids', []) if item) or 'none'}",
            f"- Contradicting independent evidence IDs: "
            f"{', '.join(str(item) for item in scientific.get('contradicting_evidence_ids', []) if item) or 'none'}",
            f"- Unknown-independence evidence IDs: "
            f"{', '.join(str(item) for item in scientific.get('unknown_independence_evidence_ids', []) if item) or 'none'}",
            f"- Reasoning: {scientific.get('reasoning', '')}",
        ]

    lines += ["", "## Datasets and evidence"]
    if project.evidence:
        for evidence in project.evidence:
            independence = evidence.get("independence_assessment", {})
            lines.append(
                f"- Evidence `{evidence.get('evidence_id', 'unassigned')}`: "
                f"class `{evidence.get('evidence_class', 'unknown')}`, "
                f"role `{evidence.get('role', 'unclassified')}`, "
                f"outcome `{evidence.get('outcome', 'not_tested')}`, "
                f"independence `{independence.get('status', 'unknown')}`"
            )
            if evidence.get("hypothesis_id"):
                lines.append(f"  - Hypothesis ID: `{evidence['hypothesis_id']}`")
            hypothesis = evidence.get("hypothesis")
            if isinstance(hypothesis, dict) and hypothesis.get("relation"):
                lines.append(f"  - Hypothesis: `{hypothesis['relation']}`")
                if hypothesis.get("title"):
                    lines.append(f"  - Model: {hypothesis['title']}")
                if hypothesis.get("origin"):
                    lines.append(f"  - Origin: `{hypothesis['origin']}`")
                source = hypothesis.get("source")
                if isinstance(source, dict) and source.get("url"):
                    lines.append(f"  - Model source: {source['url']}")
            dataset = evidence.get("dataset", {})
            if dataset:
                provenance = dataset.get("provenance", {})
                lines.append(
                    "  - "
                    + json.dumps(_json_safe({
                        "source": dataset.get("source"),
                        "dataset_id": dataset.get("dataset_id"),
                        "sha256": dataset.get("sha256"),
                        "provider": provenance.get("provider"),
                        "retrieved_at": provenance.get("retrieved_at"),
                        "attribution": provenance.get("attribution"),
                    }), sort_keys=True)
                )
            if independence.get("reason"):
                lines.append(f"  - Independence assessment: {independence['reason']}")
            method = evidence.get("validation_method")
            if method:
                lines.append(f"  - Validation method: `{json.dumps(_json_safe(method), sort_keys=True)}`")
            partitions = evidence.get("partition_usage")
            if partitions:
                lines.append(f"  - Partition use: `{json.dumps(_json_safe(partitions), sort_keys=True)}`")
            result = evidence.get("result")
            if result:
                lines.append(f"  - Result: `{json.dumps(_json_safe(result), sort_keys=True)}`")
            for limitation in evidence.get("limitations", []):
                lines.append(f"  - Limitation: {limitation}")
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

    lines += ["", "## Automatic falsification and held-out validation"]
    validation_tasks = [
        task for task in project.tasks if task.task_type == "validation"
    ]
    if not validation_tasks:
        lines.append("- No validation task was scheduled; no serialized development hypotheses were available.")
    for task in validation_tasks:
        result = task.result
        lines.append(f"- Task status: **{task.status}**")
        if result.get("dataset"):
            dataset = result["dataset"]
            lines.append(
                f"  - Dataset: {dataset.get('provider_id')} / "
                f"{dataset.get('dataset_id')} ({dataset.get('data_kind')}); "
                f"SHA-256 `{dataset.get('sha256')}`"
            )
            lines.append(
                "  - Fixed-prediction outcomes: "
                + ", ".join(
                    f"{name}={count}"
                    for name, count in result.get("outcomes", {}).items()
                )
            )
            lines.append(
                "  - Independence assessments: "
                + ", ".join(
                    f"{name}={count}"
                    for name, count in result.get("independence_summary", {}).items()
                )
            )
        elif result.get("no_validation_reason"):
            lines.append(f"  - Validation limitation: {result['no_validation_reason']}")
        search = result.get("dataset_search", {})
        for rejection in search.get("rejected", []):
            lines.append(
                f"  - Candidate rejected: {rejection.get('dataset_id', 'unknown')}: "
                f"{rejection.get('reason', 'unspecified reason')}"
            )
        if task.failure_reason:
            lines.append(f"  - Failure/reason: {task.failure_reason}")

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
        f"- Evidence synthesis status: `{project.conclusion.get('status', 'not assessed')}`",
        f"- Independent evidence records counted: `{project.conclusion.get('independent_evidence_count', 0)}`",
    ]
    for item in project.conclusion.get("per_hypothesis", []):
        lines.append(
            f"- Hypothesis `{item.get('hypothesis_id')}`: "
            f"`{item.get('status')}` — {item.get('explanation')}"
        )
    if project.conclusion.get("supporting_evidence_ids"):
        lines.append(
            "- Supporting evidence IDs: "
            + ", ".join(f"`{item}`" for item in project.conclusion["supporting_evidence_ids"])
        )
    if project.conclusion.get("contradicting_evidence_ids"):
        lines.append(
            "- Contradicting evidence IDs: "
            + ", ".join(f"`{item}`" for item in project.conclusion["contradicting_evidence_ids"])
        )
    lines += [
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
        "- Independence assessments identify traceable source/observation overlap; they do not prove statistical independence.",
        "- A supported evidence synthesis is not a claim of discovery or a new physical law.",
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
