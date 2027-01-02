import tempfile
import unittest

import phy_knowledge_graph as kg
import phy_literature_engine as literature
import phy_workflow_project as project
from phy_research import ResearchRepository


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repository = ResearchRepository(str(__import__("pathlib").Path(self.temp.name) / "g.sqlite3"))
        self.graph = kg.KnowledgeGraph(self.repository)

    def tearDown(self):
        self.temp.cleanup()

    def test_provenance_and_explanation_required_on_edges(self):
        self.graph.add_node("claim", "claim:a", "Claim A", field="test",
                            provenance={"source": "fixture"})
        self.graph.add_node("claim", "claim:b", "Claim B", field="test",
                            provenance={"source": "fixture"})
        with self.assertRaises(ValueError):
            self.graph.add_edge("claim", "claim:a", "supports", "claim", "claim:b",
                                provenance={}, explanation="Because")
        with self.assertRaises(ValueError):
            self.graph.add_edge("claim", "claim:a", "supports", "claim", "claim:b",
                                provenance={"source": "fixture"}, explanation="")
        edge_id = self.graph.add_edge(
            "claim", "claim:a", "supports", "claim", "claim:b",
            provenance={"source": "fixture", "method": "hand_curated", "recorded_at": "2026-01-01"},
            explanation="A and B share a measured trend.", confidence=0.7,
            verification_status="curated",
        )
        self.assertEqual(self.graph.get_edge(edge_id)["verification_status"], "curated")
        neighbors = self.graph.neighbors("claim", "claim:a")
        self.assertEqual(len(neighbors["neighbors"]), 1)
        self.assertEqual(neighbors["edges"][0]["explanation"], "A and B share a measured trend.")
        self.assertEqual(neighbors["edges"][0]["provenance"]["source"], "fixture")

    def test_paper_analysis_ingestion_and_search_export(self):
        paper = {"title": "Thermal transport fixture", "url": "https://example.invalid/paper",
                 "authors": ["A. Author"], "summary": "Abstract text.", "id": "fixture"}
        engine = literature.LiteratureEngine(graph=self.graph)
        analysis = engine.analyze_paper(
            paper, field="thermodynamics", live=False,
            text=("The thermal conductivity increases with temperature in the measured range. "
                  "We measured thermal conductivity using a guarded hot plate. "
                  "The uncertainty is 2 percent. "
                  "However, the sample purity limits the conclusion."),
            ingest=True,
        )
        self.assertEqual(analysis["access"], "supplied_text")
        self.assertEqual(analysis["verification_status"], "automatically_extracted")
        results = self.graph.search_nodes("thermal", field="thermodynamics", limit=50)
        self.assertTrue(any(node["node_type"] == "paper" for node in results))
        self.assertTrue(any(node["node_type"] == "claim" and
                            node["verification_status"] == "automatically_extracted" for node in results))
        exported = self.graph.export_graph()
        self.assertIn("nodes", exported)
        self.assertTrue(exported["edges"])
        for edge in exported["edges"]:
            self.assertTrue(edge["provenance"], edge)
            self.assertTrue(edge["explanation"], edge)


class LiteratureTests(unittest.TestCase):
    def test_extraction_scope_and_no_invented_full_text(self):
        engine = literature.LiteratureEngine()
        paper = {"title": "Abstract only fixture", "url": "https://example.invalid/a",
                 "summary": "The viscosity increases with concentration in aqueous solutions.",
                 "id": "abstract-fixture"}
        analysis = engine.analyze_paper(paper, field="fluid mechanics", live=False, ingest=False)
        self.assertEqual(analysis["access"], "abstract_only")
        self.assertFalse(analysis["full_text_available"])
        self.assertIn("not full paper analysis", analysis["analysis_scope"])
        metadata_only = engine.analyze_paper(
            {"title": "Metadata only", "url": "https://example.invalid/m", "id": "m"},
            live=False, ingest=False,
        )
        self.assertEqual(metadata_only["access"], "metadata_only")
        self.assertEqual(metadata_only["claims"], [])

    def test_comparison_reports_candidate_disagreement_with_caution(self):
        engine = literature.LiteratureEngine()
        first = engine.analyze_paper(
            {"title": "Paper A", "url": "https://example.invalid/a", "id": "a"},
            field="thermodynamics", live=False, ingest=False,
            text="The thermal conductivity increases with temperature in the measured range.",
        )
        second = engine.analyze_paper(
            {"title": "Paper B", "url": "https://example.invalid/b", "id": "b"},
            field="thermodynamics", live=False, ingest=False,
            text="The thermal conductivity decreases with temperature in the measured range.",
        )
        comparisons = engine.compare_analyses(first, second)
        self.assertTrue(comparisons)
        item = comparisons[0]
        self.assertEqual(item["status"], "unresolved_candidate_disagreement")
        self.assertIn("requires_source_review", item["assessment"])
        self.assertTrue(item.get("needed_observation"))

    def test_abstract_redirect_is_not_treated_as_full_text(self):
        class FakeResponse:
            headers = {"Content-Type": "text/html"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def geturl(self):
                return "https://arxiv.org/abs/1605.01471"

            def read(self, limit):
                return (b"<html><body><h1>Abstract</h1><p>" + b"Abstract page text. " * 40 +
                        b"</p></body></html>")

        def opener(request, timeout=15):
            return FakeResponse()

        engine = literature.LiteratureEngine(opener=opener)
        result = engine.fetch_full_text({"url": "http://arxiv.org/abs/1605.01471v2"})
        self.assertFalse(result["available"])
        self.assertTrue(any("abstract page" in item for item in result["attempted_urls"]))

    def test_search_handles_failures_without_inventing_papers(self):
        import urllib.error

        class FailingClient:
            def search(self, query, max_results=5, timeout=12):
                raise urllib.error.URLError("network offline")

        engine = literature.LiteratureEngine(search_client=FailingClient())
        result = engine.search("thermodynamics", live=True)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["papers"], [])
        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
