import unittest

from phy_evidence import (
    assess_independence,
    evidence_identity,
    observation_fingerprints,
    synthesize_evidence,
)


class EvidenceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.hypothesis_id = "hypothesis:test"
        self.first_rows = observation_fingerprints(
            {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]}
        )

    def _record(self, dataset_id, values, outcome="supporting"):
        fingerprints = observation_fingerprints(
            {"x": values, "y": [2.0 * item for item in values]}
        )
        return {
            "hypothesis_id": self.hypothesis_id,
            "evidence_class": "observed",
            "outcome": outcome,
            "dataset": {
                "sha256": f"hash-{dataset_id}",
                "provider": "usgs",
                "dataset_id": dataset_id,
                "observation_fingerprints": fingerprints,
                "provenance": {
                    "citation": f"Source {dataset_id}",
                    "url": f"https://data.example/{dataset_id}.csv",
                    "dataset_id": dataset_id,
                    "provider_id": "usgs",
                    "independent_validation": True,
                    "independence_reason": "Distinct sampling site and observation window.",
                },
            },
        }

    def test_exact_row_overlap_blocks_independent_evidence(self):
        prior = self._record("site-a", [1.0, 2.0, 3.0])
        candidate = self._record("site-b", [3.0, 4.0, 5.0])
        assessment = assess_independence(candidate, [prior])
        self.assertEqual(assessment["status"], "not_independent")
        self.assertIn("fingerprints overlap", assessment["reason"])

    def test_shared_dataset_id_blocks_independence_across_file_urls(self):
        prior = self._record("first-file", [1.0, 2.0, 3.0])
        candidate = self._record("second-file", [4.0, 5.0, 6.0])
        for item in (prior, candidate):
            item["dataset"].pop("provider")
            item["dataset"]["dataset_id"] = "shared-source-dataset"
            item["dataset"]["provenance"].pop("provider_id")
        assessment = assess_independence(candidate, [prior])
        self.assertEqual(assessment["status"], "not_independent")
        self.assertIn("dataset identity", assessment["reason"])

    def test_non_overlapping_traceable_rows_can_be_independent(self):
        prior = self._record("site-a", [1.0, 2.0, 3.0])
        candidate = self._record("site-b", [4.0, 5.0, 6.0])
        self.assertEqual(
            assess_independence(candidate, [prior])["status"], "independent"
        )

    def test_unknown_or_non_observational_evidence_fails_closed(self):
        prior = self._record("site-a", [1.0, 2.0, 3.0])
        candidate = self._record("site-b", [4.0, 5.0, 6.0])
        del candidate["dataset"]["provenance"]["independent_validation"]
        self.assertEqual(assess_independence(candidate, [prior])["status"], "unknown")
        candidate["dataset"]["provenance"]["independent_validation"] = True
        candidate["evidence_class"] = "computational"
        self.assertEqual(assess_independence(candidate, [prior])["status"], "unknown")

    def test_incomparable_row_schemas_do_not_establish_disjointness(self):
        prior = self._record("site-a", [1.0, 2.0, 3.0])
        candidate = self._record("site-b", [4.0, 5.0, 6.0])
        candidate["dataset"]["observation_fingerprints"] = observation_fingerprints(
            {"x": [4.0, 5.0, 6.0], "temperature": [10.0, 11.0, 12.0]}
        )
        candidate["dataset"]["provenance"]["observation_fingerprints"] = (
            candidate["dataset"]["observation_fingerprints"]
        )
        self.assertEqual(assess_independence(candidate, [prior])["status"], "unknown")

    def test_duplicate_evidence_has_a_stable_idempotency_key(self):
        first = self._record("site-a", [1.0, 2.0, 3.0])
        duplicate = self._record("site-a", [1.0, 2.0, 3.0])
        self.assertEqual(evidence_identity(first), evidence_identity(duplicate))
        revised_method = dict(first, validation_method={"threshold": 0.03})
        first["validation_method"] = {"threshold": 0.02}
        self.assertNotEqual(evidence_identity(first), evidence_identity(revised_method))

    def test_synthesis_keeps_contradictions_and_requires_two_supporting_datasets(self):
        hypothesis = {"hypothesis_id": self.hypothesis_id, "relation": "y = 2*x"}
        first = self._record("site-a", [1.0, 2.0, 3.0])
        second = self._record("site-b", [4.0, 5.0, 6.0])
        first.update(evidence_id="evidence-a", independence_assessment={"status": "independent"})
        second.update(evidence_id="evidence-b", independence_assessment={"status": "independent"})
        partial = synthesize_evidence([hypothesis], [first])
        self.assertEqual(partial["status"], "partially_supported")
        supported = synthesize_evidence([hypothesis], [first, second])
        self.assertEqual(supported["status"], "supported")

        contradiction = self._record("site-c", [7.0, 8.0, 9.0], outcome="contradicting")
        contradiction.update(
            evidence_id="evidence-c",
            independence_assessment={"status": "independent"},
        )
        conflicted = synthesize_evidence([hypothesis], [first, second, contradiction])
        self.assertEqual(conflicted["status"], "inconclusive")
        self.assertEqual(conflicted["contradicting_evidence_ids"], ["evidence-c"])


if __name__ == "__main__":
    unittest.main()
