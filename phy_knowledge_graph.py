"""Persistent, searchable scientific knowledge graph for phy_discover.

The graph stores typed nodes (papers, authors, claims, equations, variables,
constants, hypotheses, experiments, datasets, observations, projects,
contradictions, evidence, ...) and typed, provenance-bearing edges. Every edge
records how it was established, a confidence value and a verification status.

Automatically extracted and inferred relationships are never marked as
verified scientific facts. The graph shares the SQLite database used by the
local knowledge base and research workflow through
`ResearchRepository.connect()`.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


NODE_TYPES = {
    "paper", "author", "research_group", "claim", "physical_law", "equation",
    "variable", "constant", "hypothesis", "experiment", "dataset", "observation",
    "research_project", "contradiction", "evidence", "concept", "assumption",
    "regime", "model", "task", "question", "domain", "method", "result",
    # extensions
    "condition", "finding",
}

# Relation types from the milestone plus a few necessary typed extensions.
EDGE_TYPES = {
    "supports", "contradicts", "extends", "depends_on", "derived_from",
    "experimentally_tests", "predicts", "uses_dataset", "assumes",
    "generalises", "has_limited_applicability", "limited_to",
    "authored_by", "belongs_to_group", "reports", "has_claim", "has_equation",
    "uses_variable", "has_quantity", "proposes", "has_task", "has_evidence",
    "part_of", "related_to", "studies", "uses_method", "reports_uncertainty",
    "addresses_gap", "resolves", "measured_by", "evaluated_by",
}

VERIFICATION_STATUSES = {
    "curated": "curated record from the local sourced knowledge base",
    "user_supplied": "supplied by a user or caller",
    "retrieved": "retrieved metadata (bibliographic or catalogue)",
    "automatically_extracted": "extracted automatically by a rule or parser; not verified",
    "inferred": "inferred by phy_discover; a candidate relationship, not a verified fact",
    "unverified": "no verification recorded",
}

_VERIFICATION_RANK = {
    "unverified": 0, "automatically_extracted": 1, "retrieved": 2, "inferred": 1,
    "user_supplied": 3, "curated": 4,
}


def _normalise_provenance(provenance, method=None):
    if isinstance(provenance, str):
        provenance = {"source": provenance}
    if not isinstance(provenance, dict):
        raise ValueError("Every graph node/edge needs a provenance object")
    data = dict(provenance)
    data.setdefault("method", method or data.get("method") or "unspecified")
    data.setdefault("recorded_at", _utc_now())
    data.setdefault("extraction_status", data.get("extraction_status") or "not_extracted")
    if not any(data.get(key) for key in ("source", "source_url", "url", "paper_id", "query", "record_id")):
        raise ValueError("Provenance must identify a source, URL, query or record")
    return data


class KnowledgeGraph:
    """SQLite-backed typed knowledge graph with provenance on every edge."""

    def __init__(self, repository):
        self.repository = repository
        self._ensure_schema()

    @classmethod
    def from_path(cls, path="phy_research.sqlite3"):
        from phy_research import ResearchRepository  # lazy import
        return cls(ResearchRepository(path))

    def _ensure_schema(self):
        with self.repository.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS kg_nodes (
                    node_type TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    field TEXT,
                    attributes_json TEXT NOT NULL DEFAULT '{}',
                    verification_status TEXT NOT NULL DEFAULT 'unverified',
                    confidence REAL,
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (node_type, node_id)
                );
                CREATE TABLE IF NOT EXISTS kg_edges (
                    edge_id TEXT PRIMARY KEY,
                    src_type TEXT NOT NULL,
                    src_id TEXT NOT NULL,
                    rel_type TEXT NOT NULL,
                    dst_type TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    provenance_key TEXT NOT NULL,
                    explanation TEXT NOT NULL DEFAULT '',
                    confidence REAL,
                    verification_status TEXT NOT NULL DEFAULT 'unverified',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (src_type, src_id, rel_type, dst_type, dst_id, provenance_key)
                );
                CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(src_type, src_id);
                CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges(dst_type, dst_id);
                CREATE INDEX IF NOT EXISTS idx_kg_nodes_field ON kg_nodes(field, node_type);
            """)

    # -- nodes ------------------------------------------------------------

    def add_node(self, node_type, node_id, label, field=None, attributes=None,
                 verification_status="unverified", confidence=None, provenance=None):
        if node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {node_type}")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unknown verification status: {verification_status}")
        if not node_id:
            raise ValueError("node_id must be non-empty")
        provenance = _normalise_provenance(provenance or {"source": "phy_discover", "method": "unspecified"})
        now = _utc_now()
        with self.repository.connect() as db:
            existing = db.execute(
                "SELECT verification_status, confidence, attributes_json, field "
                "FROM kg_nodes WHERE node_type=? AND node_id=?",
                (node_type, node_id),
            ).fetchone()
            if existing:
                merged_attributes = json.loads(existing["attributes_json"] or "{}")
                for key, value in (attributes or {}).items():
                    if value not in (None, "", [], {}):
                        merged_attributes[key] = value
                status = verification_status
                if _VERIFICATION_RANK.get(existing["verification_status"], 0) > _VERIFICATION_RANK.get(status, 0):
                    status = existing["verification_status"]
                final_confidence = confidence if confidence is not None else existing["confidence"]
                final_field = field or existing["field"]
                db.execute(
                    "UPDATE kg_nodes SET label=?, field=?, attributes_json=?, verification_status=?, "
                    "confidence=?, provenance_json=?, updated_at=? WHERE node_type=? AND node_id=?",
                    (label or node_id, final_field, _raw(merged_attributes), status,
                     final_confidence, _raw(provenance), now, node_type, node_id),
                )
            else:
                db.execute(
                    "INSERT INTO kg_nodes(node_type,node_id,label,field,attributes_json,"
                    "verification_status,confidence,provenance_json,created_at,updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (node_type, str(node_id), str(label), field, _raw(attributes or {}),
                     verification_status, confidence, _raw(provenance), now, now),
                )
        return {"node_type": node_type, "node_id": node_id, "label": label}

    def _node_dict(self, row):
        data = dict(row)
        data["attributes"] = json.loads(data.pop("attributes_json") or "{}")
        data["provenance"] = json.loads(data.pop("provenance_json") or "{}")
        return data

    def get_node(self, node_type, node_id):
        with self.repository.connect() as db:
            row = db.execute(
                "SELECT * FROM kg_nodes WHERE node_type=? AND node_id=?", (node_type, node_id)
            ).fetchone()
        return self._node_dict(row) if row else None

    def node_exists(self, node_type, node_id):
        return self.get_node(node_type, node_id) is not None

    def search_nodes(self, query="", node_type=None, field=None, limit=50):
        query = str(query or "").strip().casefold()
        clauses, args = [], []
        if node_type:
            clauses.append("node_type=?")
            args.append(node_type)
        if field and field.casefold() not in ("all", "general"):
            clauses.append("lower(COALESCE(field,''))=?")
            args.append(field.casefold())
        if query:
            clauses.append(
                "(instr(lower(label),?)>0 OR instr(lower(node_id),?)>0 "
                "OR instr(lower(attributes_json),?)>0 OR instr(lower(COALESCE(field,'')),?)>0)"
            )
            args.extend([query] * 4)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT * FROM kg_nodes" + where + " ORDER BY node_type,node_id LIMIT ?",
                (*args, max(1, min(int(limit), 500))),
            ).fetchall()
        return [self._node_dict(row) for row in rows]

    def count_nodes(self):
        with self.repository.connect() as db:
            rows = db.execute("SELECT node_type, COUNT(*) AS count FROM kg_nodes GROUP BY node_type").fetchall()
        return {row["node_type"]: row["count"] for row in rows}

    # -- edges ------------------------------------------------------------

    def add_edge(self, src_type, src_id, rel_type, dst_type, dst_id, provenance,
                 explanation="", confidence=None, verification_status="inferred"):
        if src_type not in NODE_TYPES or dst_type not in NODE_TYPES:
            raise ValueError("Unknown node type in edge")
        if rel_type not in EDGE_TYPES:
            raise ValueError(f"Unknown relationship type: {rel_type}")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unknown verification status: {verification_status}")
        if not str(explanation or "").strip():
            raise ValueError("Every edge needs an explanation of how it was established")
        if not self.node_exists(src_type, src_id):
            raise ValueError(f"Source node does not exist: {src_type}:{src_id}")
        if not self.node_exists(dst_type, dst_id):
            raise ValueError(f"Target node does not exist: {dst_type}:{dst_id}")
        provenance = _normalise_provenance(provenance)
        provenance_key = hashlib.sha256(_raw({
            "source": provenance.get("source") or provenance.get("source_url") or provenance.get("url"),
            "method": provenance.get("method"),
            "snippet": provenance.get("snippet") or provenance.get("quote"),
        }).encode("utf-8")).hexdigest()[:16]
        now = _utc_now()
        with self.repository.connect() as db:
            existing = db.execute(
                "SELECT edge_id, verification_status, confidence FROM kg_edges "
                "WHERE src_type=? AND src_id=? AND rel_type=? AND dst_type=? AND dst_id=? "
                "AND provenance_key=?",
                (src_type, src_id, rel_type, dst_type, dst_id, provenance_key),
            ).fetchone()
            if existing:
                status = verification_status
                if _VERIFICATION_RANK.get(existing["verification_status"], 0) > _VERIFICATION_RANK.get(status, 0):
                    status = existing["verification_status"]
                db.execute(
                    "UPDATE kg_edges SET explanation=?, confidence=?, verification_status=?, "
                    "provenance_json=?, updated_at=? WHERE edge_id=?",
                    (explanation, confidence if confidence is not None else existing["confidence"],
                     status, _raw(provenance), now, existing["edge_id"]),
                )
                return existing["edge_id"]
            edge_id = "edge_" + uuid.uuid4().hex[:14]
            db.execute(
                "INSERT INTO kg_edges(edge_id,src_type,src_id,rel_type,dst_type,dst_id,"
                "provenance_json,provenance_key,explanation,confidence,verification_status,"
                "created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (edge_id, src_type, src_id, rel_type, dst_type, dst_id, _raw(provenance),
                 provenance_key, str(explanation), confidence, verification_status, now, now),
            )
        return edge_id

    def _edge_dict(self, row):
        data = dict(row)
        data["provenance"] = json.loads(data.pop("provenance_json") or "{}")
        data.pop("provenance_key", None)
        return data

    def get_edge(self, edge_id):
        with self.repository.connect() as db:
            row = db.execute("SELECT * FROM kg_edges WHERE edge_id=?", (edge_id,)).fetchone()
        return self._edge_dict(row) if row else None

    def edges(self, node_type=None, node_id=None, rel_type=None, direction="both", limit=200):
        clauses, args = [], []
        if node_type and node_id:
            if direction == "out":
                clauses.append("(src_type=? AND src_id=?)")
                args.extend([node_type, node_id])
            elif direction == "in":
                clauses.append("(dst_type=? AND dst_id=?)")
                args.extend([node_type, node_id])
            else:
                clauses.append("((src_type=? AND src_id=?) OR (dst_type=? AND dst_id=?))")
                args.extend([node_type, node_id, node_type, node_id])
        if rel_type:
            clauses.append("rel_type=?")
            args.append(rel_type)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.repository.connect() as db:
            rows = db.execute(
                "SELECT * FROM kg_edges" + where + " ORDER BY rel_type, created_at LIMIT ?",
                (*args, max(1, min(int(limit), 1000))),
            ).fetchall()
        return [self._edge_dict(row) for row in rows]

    def edges_between(self, src_type, src_id, dst_type, dst_id):
        return [
            edge for edge in self.edges(src_type, src_id, direction="out", limit=1000)
            if edge["dst_type"] == dst_type and edge["dst_id"] == dst_id
        ]

    def neighbors(self, node_type, node_id, rel_type=None, depth=1, limit=200):
        """Return connected nodes and the edges that connect them."""
        seen = {(node_type, node_id)}
        frontier = [(node_type, node_id)]
        collected_nodes, collected_edges = [], []
        for _ in range(max(1, int(depth))):
            next_frontier = []
            for current_type, current_id in frontier:
                for edge in self.edges(current_type, current_id, rel_type=rel_type, limit=limit):
                    if edge["edge_id"] not in {item["edge_id"] for item in collected_edges}:
                        collected_edges.append(edge)
                    if (edge["src_type"], edge["src_id"]) == (current_type, current_id):
                        other = (edge["dst_type"], edge["dst_id"])
                    else:
                        other = (edge["src_type"], edge["src_id"])
                    if other not in seen and len(collected_nodes) < limit:
                        seen.add(other)
                        node = self.get_node(*other)
                        if node:
                            collected_nodes.append(node)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break
        return {"node": self.get_node(node_type, node_id), "neighbors": collected_nodes,
                "edges": collected_edges}

    def stats(self):
        node_counts = self.count_nodes()
        with self.repository.connect() as db:
            edge_rows = db.execute(
                "SELECT rel_type, verification_status, COUNT(*) AS count FROM kg_edges "
                "GROUP BY rel_type, verification_status"
            ).fetchall()
        edge_counts: dict[str, int] = {}
        verification_counts: dict[str, int] = {}
        for row in edge_rows:
            edge_counts[row["rel_type"]] = edge_counts.get(row["rel_type"], 0) + row["count"]
            verification_counts[row["verification_status"]] = (
                verification_counts.get(row["verification_status"], 0) + row["count"]
            )
        return {
            "nodes": node_counts, "node_total": sum(node_counts.values()),
            "edges": edge_counts, "edge_total": sum(edge_counts.values()),
            "edge_verification_status": verification_counts,
            "note": "Counts describe stored graph records; they do not measure scientific truth.",
        }

    def export_graph(self, limit=2000):
        with self.repository.connect() as db:
            node_rows = db.execute(
                "SELECT * FROM kg_nodes ORDER BY node_type,node_id LIMIT ?", (int(limit),)
            ).fetchall()
            edge_rows = db.execute(
                "SELECT * FROM kg_edges ORDER BY created_at LIMIT ?", (int(limit),)
            ).fetchall()
        return {
            "schema": "phy-discover-knowledge-graph/v1",
            "exported_at": _utc_now(),
            "nodes": [self._node_dict(row) for row in node_rows],
            "edges": [self._edge_dict(row) for row in edge_rows],
            "stats": self.stats(),
        }


# ---------------------------------------------------------------------------
# Ingestion helpers
# ---------------------------------------------------------------------------


def _source_paper_id(url):
    return "paper:" + hashlib.sha256(str(url or "unknown").encode("utf-8")).hexdigest()[:16]


def _node_ref(node_type, node_id, label, field=None, attributes=None,
              verification_status="automatically_extracted", confidence=None,
              provenance=None):
    return {
        "node_type": node_type, "node_id": str(node_id), "label": str(label or node_id),
        "field": field, "attributes": attributes or {},
        "verification_status": verification_status, "confidence": confidence,
        "provenance": provenance,
    }


def _put_node(graph, spec):
    graph.add_node(**spec)


def ingest_repository_knowledge(graph, repository, field=None):
    """Seed the graph from curated local equation and concept records.

    These records are marked ``curated`` because they come from the local
    sourced catalogue; that label reflects catalogue curation, not independent
    verification of the physics.
    """
    claims = repository.search("", field=field, limit=500)
    concepts = repository.search_concepts("", field=field, limit=500)
    added = 0
    for claim in claims:
        source = claim.get("source", {})
        url = source.get("url", "")
        paper_id = _source_paper_id(url)
        provenance = {
            "source": source.get("title") or url or claim["id"],
            "source_url": url, "method": "local_curated_catalog",
            "record_id": claim["id"],
        }
        _put_node(graph, _node_ref(
            "paper", paper_id, source.get("title") or "Unnamed source",
            field=claim.get("field"),
            attributes={"url": url, "organization": source.get("organization"),
                        "source_type": source.get("type")},
            verification_status="curated", confidence=1.0, provenance=provenance,
        ))
        _put_node(graph, _node_ref(
            "claim", f"claim:{claim['id']}", claim["title"], field=claim.get("field"),
            attributes={"equation": claim["equation"], "review_status": claim.get("review_status"),
                        "assumptions": claim.get("assumptions", []),
                        "conditions": claim.get("conditions")},
            verification_status="curated", confidence=1.0, provenance=provenance,
        ))
        graph.add_edge("claim", f"claim:{claim['id']}", "derived_from", "paper", paper_id,
                       provenance, "Claim record cites this source in the local curated catalogue.",
                       confidence=1.0, verification_status="curated")
        equation_id = f"equation:{claim['id']}"
        _put_node(graph, _node_ref(
            "equation", equation_id, claim["equation"], field=claim.get("field"),
            attributes={"variables": claim.get("variables", {})},
            verification_status="curated", confidence=1.0, provenance=provenance,
        ))
        graph.add_edge("claim", f"claim:{claim['id']}", "has_equation", "equation", equation_id,
                       provenance, "Curated claim record lists this equation.",
                       confidence=1.0, verification_status="curated")
        for variable, info in (claim.get("variables") or {}).items():
            variable_id = f"variable:{variable}"
            _put_node(graph, _node_ref(
                "variable", variable_id, variable, field=claim.get("field"),
                attributes={"meaning": info.get("meaning"), "unit": info.get("unit")},
                verification_status="curated", confidence=1.0, provenance=provenance,
            ))
            graph.add_edge("equation", equation_id, "uses_variable", "variable", variable_id,
                           provenance,
                           f"Variable {variable} ({info.get('meaning', '')}, unit {info.get('unit', '')}) appears in the curated equation.",
                           confidence=1.0, verification_status="curated")
        for assumption in claim.get("assumptions", []) or []:
            assumption_id = "assumption:" + hashlib.sha256(str(assumption).encode()).hexdigest()[:12]
            _put_node(graph, _node_ref(
                "assumption", assumption_id, assumption, field=claim.get("field"),
                verification_status="curated", confidence=1.0, provenance=provenance,
            ))
            graph.add_edge("claim", f"claim:{claim['id']}", "assumes", "assumption", assumption_id,
                           provenance, "Curated claim lists this assumption.",
                           confidence=1.0, verification_status="curated")
        if claim.get("conditions"):
            regime_id = "regime:" + hashlib.sha256(
                f"{claim['id']}:{claim['conditions']}".encode()).hexdigest()[:12]
            _put_node(graph, _node_ref(
                "regime", regime_id, str(claim["conditions"])[:160], field=claim.get("field"),
                attributes={"full_text": claim["conditions"]},
                verification_status="curated", confidence=1.0, provenance=provenance,
            ))
            graph.add_edge("claim", f"claim:{claim['id']}", "has_limited_applicability", "regime",
                           regime_id, provenance,
                           "Curated applicability condition limits where the claim applies.",
                           confidence=1.0, verification_status="curated")
        added += 1
    for concept in concepts:
        source = concept.get("source", {})
        url = source.get("url", "")
        provenance = {"source": source.get("title") or url or concept["id"],
                      "source_url": url, "method": "local_curated_catalog",
                      "record_id": concept["id"]}
        _put_node(graph, _node_ref(
            "concept", f"concept:{concept['id']}", concept["title"], field=concept.get("field"),
            attributes={"description": concept.get("description", ""),
                        "metadata": concept.get("metadata", {})},
            verification_status="curated", confidence=1.0, provenance=provenance,
        ))
        for relation in repository.concept_relations(concept["id"]):
            target = relation.get("target", {})
            rel = relation.get("type", "related_to")
            if rel not in EDGE_TYPES:
                rel = "related_to"
            target_id = f"concept:{target.get('id')}"
            if graph.node_exists("concept", target_id):
                graph.add_edge(
                    "concept", f"concept:{concept['id']}", rel, "concept", target_id,
                    provenance, f"Sourced concept relation recorded as '{relation.get('type')}'.",
                    confidence=1.0, verification_status="curated",
                )
    return {"claims": len(claims), "concepts": len(concepts)}


def ingest_paper_metadata(graph, paper, field=None):
    """Add bibliographic metadata for one retrieved paper (metadata only)."""
    url = paper.get("url") or paper.get("id") or ""
    paper_id = _source_paper_id(url)
    provenance = {
        "source": paper.get("source") or "bibliographic metadata",
        "source_url": url, "method": paper.get("retrieval_method", "metadata_api"),
        "retrieved_at": paper.get("retrieved_at") or _utc_now(),
    }
    _put_node(graph, _node_ref(
        "paper", paper_id, paper.get("title") or "Untitled paper", field=field,
        attributes={
            "abstract": paper.get("summary") or paper.get("abstract") or "",
            "published": paper.get("published") or paper.get("year") or "",
            "url": url, "authors": paper.get("authors", []),
            "access": paper.get("access", "metadata_only"),
            "source": paper.get("source", ""),
        },
        verification_status="retrieved", confidence=0.9, provenance=provenance,
    ))
    for author in paper.get("authors", []) or []:
        if not str(author).strip():
            continue
        author_id = re.sub(r"[^a-z0-9]+", "-", str(author).lower()).strip("-")
        _put_node(graph, _node_ref(
            "author", f"author:{author_id}", author, field=field,
            verification_status="retrieved", confidence=0.9, provenance=provenance,
        ))
        graph.add_edge("paper", paper_id, "authored_by", "author", f"author:{author_id}",
                       provenance, "Author list retrieved from bibliographic metadata.",
                       confidence=0.9, verification_status="retrieved")
    return paper_id


def ingest_literature_analysis(graph, analysis):
    """Ingest automatically extracted claims/equations/assumptions from a paper."""
    paper = analysis.get("paper", {})
    url = paper.get("url") or analysis.get("url") or ""
    paper_id = ingest_paper_metadata(graph, paper or {"url": url, "title": analysis.get("title", "")},
                                     field=analysis.get("field"))
    provenance_base = {
        "source": paper.get("title") or analysis.get("title") or url,
        "source_url": url,
        "method": "rule_based_text_extraction",
        "retrieved_at": analysis.get("retrieved_at") or _utc_now(),
        "access": analysis.get("access", "metadata_only"),
    }
    claim_ids = []
    for index, claim in enumerate(analysis.get("claims", []) or []):
        claim_id = f"claim:{paper_id}:{index}"
        snippet = claim.get("text", "")
        provenance = {**provenance_base, "snippet": snippet[:500],
                      "extraction_status": claim.get("extraction_status", "automatically_extracted")}
        _put_node(graph, _node_ref(
            "claim", claim_id, snippet[:180] or f"Extracted claim {index + 1}",
            field=analysis.get("field"),
            attributes={
                "text": snippet, "sentence_index": claim.get("sentence_index"),
                "extraction_status": claim.get("extraction_status", "automatically_extracted"),
                "confidence": claim.get("confidence"),
                "topic_terms": claim.get("topic_terms", []),
            },
            verification_status="automatically_extracted", confidence=claim.get("confidence"),
            provenance=provenance,
        ))
        graph.add_edge(
            "paper", paper_id, "reports", "claim", claim_id, provenance,
            "Claim sentence was extracted automatically from accessible paper text; it is not a verified scientific fact.",
            confidence=claim.get("confidence"), verification_status="automatically_extracted",
        )
        claim_ids.append(claim_id)
        for eq_index, equation in enumerate(claim.get("equations", []) or []):
            equation_id = f"equation:{paper_id}:{index}:{eq_index}"
            _put_node(graph, _node_ref(
                "equation", equation_id, equation[:160], field=analysis.get("field"),
                attributes={"source_text": equation, "extraction_status": "automatically_extracted"},
                verification_status="automatically_extracted", confidence=0.4, provenance=provenance,
            ))
            graph.add_edge("claim", claim_id, "has_equation", "equation", equation_id, provenance,
                           "Equation text appeared in or next to the extracted claim sentence.",
                           confidence=0.4, verification_status="automatically_extracted")
        for assumption_text in claim.get("assumptions", []) or []:
            assumption_id = "assumption:" + hashlib.sha256(str(assumption_text).encode()).hexdigest()[:12]
            _put_node(graph, _node_ref(
                "assumption", assumption_id, assumption_text[:160], field=analysis.get("field"),
                attributes={"text": assumption_text},
                verification_status="automatically_extracted", confidence=0.5,
                provenance=provenance,
            ))
            graph.add_edge("claim", claim_id, "assumes", "assumption", assumption_id, provenance,
                           "Assumption phrase detected automatically in the paper text.",
                           confidence=0.5, verification_status="automatically_extracted")
    for index, equation in enumerate(analysis.get("equations", []) or []):
        equation_id = f"equation:{paper_id}:paper:{index}"
        provenance = {**provenance_base, "extraction_status": "automatically_extracted"}
        _put_node(graph, _node_ref(
            "equation", equation_id, str(equation)[:160], field=analysis.get("field"),
            attributes={"source_text": str(equation)},
            verification_status="automatically_extracted", confidence=0.4, provenance=provenance,
        ))
        graph.add_edge("paper", paper_id, "reports", "equation", equation_id, provenance,
                       "Equation was extracted automatically from paper text; symbols were not semantically verified.",
                       confidence=0.4, verification_status="automatically_extracted")
    for index, method in enumerate(analysis.get("methods", []) or []):
        method_id = f"method:{paper_id}:{index}"
        provenance = {**provenance_base, "extraction_status": "automatically_extracted"}
        _put_node(graph, _node_ref(
            "method", method_id, str(method)[:160], field=analysis.get("field"),
            attributes={"text": method},
            verification_status="automatically_extracted", confidence=0.4, provenance=provenance,
        ))
        graph.add_edge("paper", paper_id, "uses_method", "method", method_id, provenance,
                       "Method sentence was extracted automatically from paper text.",
                       confidence=0.4, verification_status="automatically_extracted")
    for index, limitation in enumerate(analysis.get("limitations", []) or []):
        limitation_id = f"regime:{paper_id}:limitation:{index}"
        provenance = {**provenance_base, "extraction_status": "automatically_extracted"}
        _put_node(graph, _node_ref(
            "regime", limitation_id, str(limitation)[:160], field=analysis.get("field"),
            attributes={"text": limitation, "kind": "limitation"},
            verification_status="automatically_extracted", confidence=0.4, provenance=provenance,
        ))
        graph.add_edge("paper", paper_id, "has_limited_applicability", "regime", limitation_id,
                       provenance, "Limitation sentence was extracted automatically from paper text.",
                       confidence=0.4, verification_status="automatically_extracted")
    for name in ("uncertainties", "statistics"):
        for index, item in enumerate(analysis.get(name, []) or []):
            uncertainty_id = f"evidence:{paper_id}:{name}:{index}"
            provenance = {**provenance_base, "extraction_status": "automatically_extracted"}
            _put_node(graph, _node_ref(
                "evidence", uncertainty_id, str(item)[:160], field=analysis.get("field"),
                attributes={"text": item, "kind": name, "data_kind": "literature_statement",
                            "independent_validation": False},
                verification_status="automatically_extracted", confidence=0.4, provenance=provenance,
            ))
            graph.add_edge("paper", paper_id, "reports_uncertainty", "evidence", uncertainty_id,
                           provenance, f"Automatically extracted {name} statement from paper text.",
                           confidence=0.4, verification_status="automatically_extracted")
    return {"paper_id": paper_id, "claims": len(claim_ids), "claim_ids": claim_ids}


def ingest_dataset_decision(graph, decision, project_id=None, field=None):
    """Record a dataset search candidate decision as a graph node."""
    provider = decision.get("provider_id", "unknown")
    dataset_id = decision.get("dataset_id", "unknown")
    node_id = f"dataset:{provider}:{dataset_id}"
    provenance = {
        "source": decision.get("title") or decision.get("url") or node_id,
        "source_url": decision.get("url", ""), "method": "dataset_registry_search",
        "retrieved_at": decision.get("retrieved_at") or _utc_now(),
        "search_query": decision.get("question"),
    }
    _put_node(graph, _node_ref(
        "dataset", node_id, decision.get("title") or node_id, field=field,
        attributes={
            "provider_id": provider, "dataset_id": dataset_id, "url": decision.get("url", ""),
            "decision": decision.get("decision", ""), "score": decision.get("score"),
            "measurement_type": decision.get("measurement_type"),
            "license": decision.get("license"), "attribution": decision.get("attribution"),
            "data_kind": decision.get("data_kind"),
            "independent_validation": decision.get("independent_validation", False),
        },
        verification_status="retrieved", confidence=0.8, provenance=provenance,
    ))
    if project_id and graph.node_exists("research_project", project_id):
        graph.add_edge("research_project", project_id, "uses_dataset", "dataset", node_id,
                       provenance, f"Dataset candidate was considered during this project ({decision.get('decision', 'unknown')}).",
                       confidence=0.6, verification_status="inferred")
    return node_id


def ingest_project(graph, store, project_id):
    """Connect a persistent project, its tasks, hypotheses and evidence to the graph."""
    state = store.project_state(project_id)
    if state is None:
        return {}
    provenance = {"source": f"research_project:{project_id}", "method": "planner_record",
                  "recorded_at": state.get("created_at")}
    _put_node(graph, _node_ref(
        "research_project", project_id, state["question"][:180], field=state.get("field"),
        attributes={"question": state["question"], "status": state["status"],
                    "progress": state.get("progress")},
        verification_status="user_supplied", confidence=1.0, provenance=provenance,
    ))
    count = {"tasks": 0, "hypotheses": 0, "evidence": 0}
    for task in state.get("tasks", []):
        task_id = task["task_id"]
        _put_node(graph, _node_ref(
            "task", task_id, f"{task['task_type']}: {task['title']}"[:180],
            field=state.get("field"),
            attributes={"task_type": task["task_type"], "status": task["status"],
                        "priority": task["priority"], "question": task["question"],
                        "depends_on": task["depends_on"],
                        "missing_evidence": task["missing_evidence"]},
            verification_status="inferred", confidence=0.6,
            provenance={**provenance, "record_id": task_id},
        ))
        graph.add_edge("research_project", project_id, "has_task", "task", task_id,
                       provenance, f"Task {task_id} is part of this persistent research plan.",
                       confidence=1.0, verification_status="inferred")
        count["tasks"] += 1
        outcome = task.get("outcome") or {}
        comp = outcome.get("computational") or {}
        if comp.get("kind") == "model_analysis" and comp.get("model_id"):
            model_node = "model:" + comp["model_id"]
            _put_node(graph, _node_ref(
                "model", model_node, comp["model_id"], field=state.get("field"),
                attributes={"analysis_type": comp.get("analysis_type"),
                            "solver": comp.get("solver"),
                            "dimension_consistency": (comp.get("validation") or {}).get("dimensional_consistency")},
                verification_status="inferred", confidence=0.6,
                provenance={**provenance, "record_id": task_id},
            ))
            graph.add_edge("research_project", project_id, "depends_on", "model", model_node,
                           provenance, "The project constructed this reusable computational model.",
                           confidence=0.7, verification_status="inferred")
        for index, hypothesis in enumerate(comp.get("hypotheses", []) or []):
            hypothesis_id = f"hypothesis:{project_id}:{task_id}:{index}"
            relation = hypothesis.get("relation", "")
            _put_node(graph, _node_ref(
                "hypothesis", hypothesis_id, relation[:180], field=state.get("field"),
                attributes={"relation": relation,
                            "classification": hypothesis.get("classification"),
                            "confidence": hypothesis.get("confidence")},
                verification_status="inferred", confidence=0.5,
                provenance={**provenance, "record_id": task_id},
            ))
            graph.add_edge("research_project", project_id, "proposes", "hypothesis", hypothesis_id,
                           provenance, f"Hypothesis ({hypothesis.get('classification')}) was produced by the investigation engine.",
                           confidence=0.5, verification_status="inferred")
            count["hypotheses"] += 1
        for index, item in enumerate(outcome.get("evidence", []) or []):
            if not isinstance(item, dict):
                continue
            evidence_id = f"evidence:{project_id}:{task_id}:{index}"
            _put_node(graph, _node_ref(
                "evidence", evidence_id, str(item.get("label") or item.get("source") or evidence_id)[:180],
                field=state.get("field"),
                attributes={**{k: v for k, v in item.items() if k not in ("provenance",)},
                            "provenance": item.get("provenance")},
                verification_status="inferred", confidence=0.5,
                provenance={**provenance, "record_id": task_id},
            ))
            graph.add_edge("research_project", project_id, "has_evidence", "evidence", evidence_id,
                           provenance, f"Evidence record with class {item.get('data_kind', 'unknown')} recorded by project task.",
                           confidence=0.5, verification_status="inferred")
            count["evidence"] += 1
        for index, item in enumerate(outcome.get("research", {}).get("literature", []) or []):
            if isinstance(item, dict) and item.get("url"):
                paper_id = ingest_paper_metadata(graph, item, field=state.get("field"))
                graph.add_edge("research_project", project_id, "depends_on", "paper", paper_id,
                               provenance, "Paper metadata was retrieved by the project literature task.",
                               confidence=0.6, verification_status="retrieved")
        for index, item in enumerate(outcome.get("research", {}).get("datasets", []) or []):
            if isinstance(item, dict):
                ingest_dataset_decision(graph, item, project_id=project_id, field=state.get("field"))
    return {"project_id": project_id, "counts": count}
