import tempfile
import unittest
from pathlib import Path

import phy_discovery as discovery
import phy_literature_engine as literature
import phy_workflow_project as project
from phy_research import ResearchRepository


def _analysis(text, title, url, field="thermodynamics"):
    engine = literature.LiteratureEngine()
    return engine.analyze_paper(
        {"title": title, "url": url, "id": url, "authors": ["Fixture Author"]},
        field=field, live=False, ingest=False, text=text,
    )


class DiscoveryEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repository = ResearchRepository(str(Path(self.temp.name) / "d.sqlite3"))
        self.engine = discovery.DiscoveryEngine(self.repository)

    def tearDown(self):
        self.temp.cleanup()

    def test_contradiction_gap_question_prioritisation_and_connections(self):
        first = _analysis(
            "The thermal conductivity increases with temperature in the measured solid range. "
            "The measurement used a guarded hot plate with uncertainty 2 percent.",
            "Paper A", "https://example.invalid/a",
        )
        second = _analysis(
            "The thermal conductivity decreases with temperature in the measured solid range. "
            "The measurement used a laser flash method with uncertainty 3 percent.",
            "Paper B", "https://example.invalid/b",
        )
        report = self.engine.explore_domain(
            "thermodynamics", live_literature=False, analyses=[first, second],
        )
        self.assertGreaterEqual(len(report["contradictions"]), 1)
        contradiction = report["contradictions"][0]
        self.assertIn(contradiction["status"], ("unresolved", "unresolved_candidate_disagreement"))
        self.assertIn("needed_observation", contradiction)
        self.assertTrue(contradiction.get("claim_a") and contradiction.get("claim_b"))
        self.assertTrue(report["research_gaps"])
        gap_types = {gap["kind"] for gap in report["research_gaps"]}
        self.assertIn("conflicting_findings", gap_types)
        for gap in report["research_gaps"]:
            for key in ("description", "supporting_literature", "existing_evidence",
                        "why_it_matters", "what_is_unknown", "observational_data_needed"):
                self.assertIn(key, gap)
        self.assertTrue(report["research_questions"])
        for question in report["research_questions"]:
            for key in ("question", "scientific_motivation", "relevant_physics",
                        "research_objectives", "testability_assessment", "expected_difficulty",
                        "important_limitations"):
                self.assertIn(key, question)
        self.assertTrue(report["prioritised_opportunities"])
        top = report["prioritised_opportunities"][0]
        self.assertIn("ranking_score", top)
        self.assertIn("ranking_explanation", top)
        self.assertIn("factors", top)
        self.assertIn("not", top["score_interpretation"].lower())
        self.assertTrue(any("not" in note.lower() and "novelty" in note.lower()
                            for note in report["integrity_notes"]))
        self.assertTrue(report["cross_domain_connections"]["connections"])
        for connection in report["cross_domain_connections"]["connections"]:
            self.assertEqual(connection["connection_type"], "mathematical_similarity")
            self.assertTrue(connection["caveats"])
        markdown = discovery.render_exploration_markdown(report)
        self.assertIn("Domain exploration", markdown)
        self.assertIn("research gap", markdown.lower())

    def test_generated_questions_deduplicate_existing_questions(self):
        gap = {
            "gap_id": "gap_test", "kind": "missing_measurement",
            "title": "Missing measured thermal response",
            "description": "Independent measurements of thermal conductivity across the regime are missing.",
            "field": "thermodynamics",
            "computationally_testable": {"level": "unknown", "basis": "No direct dataset probe."},
            "observational_data_needed": ["thermal conductivity measurements"],
            "supporting_literature": [{"title": "Fixture", "url": "https://example.invalid/a"}],
            "relevant_theories": ["thermodynamics"],
            "existing_evidence": [{"equation": "k = q/(A*dT/dx)"}],
            "why_it_matters": "Tests a stated relation under its conditions.",
            "retrieval_artifact_note": "May be a retrieval artefact.",
            "may_be_retrieval_artifact": True,
        }
        first = self.engine.generate_questions([gap], field="thermodynamics", existing_questions=[])
        self.assertEqual(len(first["questions"]), 1)
        text = first["questions"][0]["question"]
        second = self.engine.generate_questions(
            [gap], field="thermodynamics",
            existing_questions=[{"question": text, "source": "fixture"}],
        )
        self.assertEqual(len(second["questions"]), 0)
        self.assertTrue(second["duplicates_avoided"])

    def test_prioritization_penalises_speculative_questions(self):
        robust_gap = {
            "gap_id": "gap_1", "kind": "conflicting_findings",
            "title": "Conflicting thermal conductivity claims",
            "field": "thermodynamics",
            "existing_evidence": [
                {"claim": "The thermal conductivity increases with temperature.",
                 "url": "https://example.invalid/a", "equation": "k(T)"},
                {"claim": "The thermal conductivity decreases with temperature.",
                 "url": "https://example.invalid/b", "equation": "k(T)"},
            ],
            "supporting_literature": [
                {"title": "Paper A", "url": "https://example.invalid/a"},
                {"title": "Paper B", "url": "https://example.invalid/b"},
            ],
            "relevant_theories": ["thermodynamics"],
            "why_it_matters": "Resolve conflicting reports.",
            "computationally_testable": {"level": "possible_with_model_library", "basis": "Heat models exist.", "model_candidates": ["thermodynamics.heat_diffusion_1d"]},
            "observational_data_needed": ["thermal conductivity versus temperature"],
            "retrieval_artifact_note": "Source review needed.",
        }
        speculative_gap = {
            "gap_id": "gap_2", "kind": "poorly_investigated_relationship",
            "title": "Limited local evidence linkage for thermal transport",
            "field": "thermodynamics", "existing_evidence": [], "supporting_literature": [],
            "relevant_theories": ["thermodynamics"],
            "why_it_matters": "Internal coverage only.",
            "computationally_testable": {"level": "unknown", "basis": "No matching model."},
            "observational_data_needed": [],
            "retrieval_artifact_note": "internal_coverage_gap; may be a retrieval artefact.",
        }
        generated = self.engine.generate_questions(
            [robust_gap, speculative_gap], field="thermodynamics", existing_questions=[]
        )
        self.assertEqual(len(generated["questions"]), 2)
        question_by_gap = {item["source_gap_id"]: item for item in generated["questions"]}
        robust = question_by_gap["gap_1"]
        speculative = question_by_gap["gap_2"]
        probe = {robust["question_id"]: {"searched": True, "accepted": 1, "candidates": []}}
        prioritized = self.engine.prioritize_questions(
            [speculative, robust], dataset_probe_results=probe
        )
        by_gap = {item["question_id"]: item for item in prioritized}
        self.assertGreater(by_gap[robust["question_id"]]["ranking_score"],
                           by_gap[speculative["question_id"]]["ranking_score"])
        self.assertTrue(by_gap[robust["question_id"]]["ranking_explanation"])
        self.assertGreater(by_gap[speculative["question_id"]]["speculation_penalty"], 0.0)
        self.assertIn("not a calibrated", by_gap[robust["question_id"]]["score_interpretation"])

    def test_cross_domain_connections_are_labelled_similarity(self):
        connections = self.engine.cross_domain_connections(field=None)
        self.assertGreaterEqual(len(connections["connections"]), 1)
        for item in connections["connections"]:
            self.assertEqual(item["connection_type"], "mathematical_similarity")
            self.assertTrue(any("not" in caveat.lower() or "mathematical" in caveat.lower()
                                for caveat in item["caveats"]))
        questions = self.engine.questions_from_connections(connections["connections"], field="general")
        self.assertTrue(questions)
        for item in questions:
            self.assertIn("important_limitations", item)
            self.assertTrue(item["is_novelty_claim"] is False)

    def test_previous_project_learning_uses_store_and_avoids_truth_claims(self):
        project_id, _, _ = self.engine.store.plan_project(
            "What controls thermal conductivity in solids?", "thermodynamics"
        )
        learning = self.engine.previous_project_learning(field="thermodynamics")
        ids = {item["project_id"] for item in learning["projects"]}
        self.assertIn(project_id, ids)
        self.assertIn("reuse_note", learning)
        self.assertIn("not treated as established truth", learning["reuse_note"])


if __name__ == "__main__":
    unittest.main()
