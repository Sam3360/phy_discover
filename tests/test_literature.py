import json
import io
import contextlib
import http.client
import tarfile
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from phy_literature import (
    analyze_literature,
    inspect_paper,
    retrieve_arxiv_source,
    search_crossref,
    search_literature,
    search_openalex,
)
from phy_research import main


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.payload


class LiteratureMetadataTests(unittest.TestCase):
    def test_literature_cache_returns_a_safe_cached_result(self):
        paper = {
            "primary_id": "10.1234/cached",
            "title": "Cached result",
            "authors": [],
            "published": "2026",
            "url": "https://doi.org/10.1234/cached",
            "abstract": "We measured a result.",
            "source": "Crossref",
            "identifiers": {"doi": "10.1234/cached"},
            "retrieval_time": "2027-01-01T00:00:00+00:00",
            "review_status": "unreviewed",
            "scientific_content_reviewed": False,
            "content_status": "abstract_only",
            "retrieval": {
                "abstract_retrieved": True,
                "full_text_retrieved": False,
                "full_text_extracted": False,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch("phy_literature.search_crossref", return_value=[paper]), \
                 patch("phy_literature.search_arxiv", return_value=[]), \
                 patch("phy_literature.search_openalex", return_value=[]):
                first = search_literature(
                    "cached result",
                    providers=("crossref",),
                    cache_dir=directory,
                )
            with patch("phy_literature.search_crossref", side_effect=AssertionError("network used")):
                second = search_literature(
                    "cached result",
                    providers=("crossref",),
                    cache_dir=directory,
                )
        self.assertEqual(second["cache_status"], "cache_hit")
        self.assertEqual(second["papers"][0]["primary_id"], "10.1234/cached")

    def test_arxiv_source_extraction_records_hash_and_equations(self):
        archive_buffer = io.BytesIO()
        with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
            tex = b"Abstract text.\n\\begin{equation}E = h f\\end{equation}"
            info = tarfile.TarInfo("paper.tex")
            info.size = len(tex)
            archive.addfile(info, io.BytesIO(tex))
        with patch("urllib.request.urlopen", return_value=_Response(archive_buffer.getvalue())):
            result = retrieve_arxiv_source("2401.00001")
        self.assertEqual(result["extraction_status"], "source_tex_extracted")
        self.assertEqual(result["equations"], ["E = h f"])
        self.assertTrue(result["content_sha256"])
        self.assertFalse(result["scientific_content_reviewed"])

    def test_abstract_claims_have_paper_provenance_and_review_boundary(self):
        paper = {
            "primary_id": "10.1234/provenance",
            "title": "A Measured Result",
            "url": "https://doi.org/10.1234/provenance",
            "identifiers": {"doi": "10.1234/provenance"},
            "abstract": "We measured a clear increase. The result is limited by small sample size.",
            "retrieval_time": "2027-01-01T00:00:00+00:00",
            "source": "Crossref",
        }
        analyzed = analyze_literature([paper])[0]
        self.assertEqual(analyzed["content_status"], "abstract_only")
        self.assertEqual(len(analyzed["abstract_claims"]), 2)
        self.assertEqual(analyzed["abstract_claims"][0]["source_level"], "abstract")
        self.assertEqual(
            analyzed["abstract_claims"][0]["provenance"]["doi"],
            "10.1234/provenance",
        )
        inspected = inspect_paper(analyzed)
        self.assertFalse(inspected["scientific_content_reviewed"])
        self.assertFalse(inspected["retrieval"]["full_text_retrieved"])

    def test_crossref_metadata_is_not_a_reviewed_claim(self):
        payload = json.dumps({
            "message": {
                "items": [{
                    "DOI": "10.1234/example",
                    "URL": "https://doi.org/10.1234/example",
                    "title": ["An Example Physics Result"],
                    "author": [{"given": "Ada", "family": "Lovelace"}],
                    "published-print": {"date-parts": [[2026, 1, 2]]},
                    "abstract": "<jats:p>A retrieved abstract.</jats:p>",
                }],
            },
        }).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_Response(payload)):
            papers = search_crossref("physics", max_results=5)
        self.assertEqual(papers[0]["identifiers"]["doi"], "10.1234/example")
        self.assertEqual(papers[0]["source"], "Crossref")
        self.assertFalse(papers[0]["scientific_content_reviewed"])
        self.assertEqual(papers[0]["content_status"], "abstract_only")

    def test_openalex_reconstructs_abstract_and_identifiers(self):
        payload = json.dumps({
            "results": [{
                "id": "https://openalex.org/W1",
                "display_name": "A Test Model",
                "publication_date": "2025-06-01",
                "doi": "https://doi.org/10.5678/test",
                "ids": {"pmid": "123"},
                "authorships": [{"author": {"display_name": "Grace Hopper"}}],
                "abstract_inverted_index": {"model": [1], "test": [0]},
            }],
        }).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_Response(payload)):
            papers = search_openalex("test model", max_results=5)
        self.assertEqual(papers[0]["abstract"], "test model")
        self.assertEqual(papers[0]["identifiers"]["doi"], "10.5678/test")
        self.assertEqual(papers[0]["identifiers"]["pmid"], "123")

    def test_literature_search_deduplicates_doi_and_records_provider_errors(self):
        crossref = [{
            "primary_id": "10.1234/same",
            "title": "Same",
            "authors": [],
            "published": "2026",
            "url": "https://doi.org/10.1234/same",
            "abstract": "",
            "source": "Crossref",
            "identifiers": {"doi": "https://doi.org/10.1234/same"},
            "retrieval_time": "2027-01-01T00:00:00+00:00",
            "review_status": "unreviewed",
            "scientific_content_reviewed": False,
            "content_status": "metadata_only",
        }]
        openalex = [dict(
            crossref[0],
            source="OpenAlex",
            primary_id="https://openalex.org/W1",
            identifiers={"doi": "10.1234/same"},
        )]
        with patch("phy_literature.search_crossref", return_value=crossref), \
             patch("phy_literature.search_openalex", return_value=openalex), \
             patch("phy_literature.search_arxiv", return_value=[]):
            result = search_literature("same", providers=("arxiv", "crossref", "openalex"))
        self.assertEqual(len(result["papers"]), 1)
        self.assertIn("Metadata and abstracts", result["review_note"])

    def test_literature_search_records_incomplete_http_as_provider_error(self):
        with patch(
            "phy_literature.search_crossref",
            side_effect=http.client.IncompleteRead(b"partial"),
        ), patch("phy_literature.search_arxiv", return_value=[]), patch(
            "phy_literature.search_openalex", return_value=[]
        ):
            result = search_literature(
                "incomplete",
                providers=("arxiv", "crossref", "openalex"),
            )
        error = next(item for item in result["errors"] if item["provider"] == "crossref")
        self.assertTrue(error["transient"])

    def test_knowledge_cli_accepts_literature_providers_and_marks_metadata(self):
        metadata = {
            "query": "river flow",
            "retrieved_at": "2027-01-01T00:00:00+00:00",
            "providers": ["crossref"],
            "papers": [{
                "title": "River Flow",
                "url": "https://doi.org/10.1234/river",
                "source": "Crossref",
                "identifiers": {"doi": "10.1234/river"},
            }],
            "errors": [],
            "review_note": "Metadata and abstracts are not equivalent to reviewing full papers.",
        }
        output = io.StringIO()
        with patch("phy_research.search_literature", return_value=metadata):
            with contextlib.redirect_stdout(output):
                result = main([
                    "knowledge", "river flow", "--providers", "crossref",
                ])
        self.assertEqual(result, 0)
        self.assertIn("Crossref metadata", output.getvalue())
        self.assertIn("10.1234/river", output.getvalue())


if __name__ == "__main__":
    unittest.main()
