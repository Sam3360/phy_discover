import contextlib
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phy_datasets as datasets
import phy_research
from phy_datasets import (
    DatasetAdapter,
    DatasetCandidate,
    DatasetPayload,
    DatasetQuery,
    DatasetRegistry,
    DatasetSourceError,
    NasaExoplanetTAPAdapter,
    UsgsNwisAdapter,
    assess_candidate,
    validate_payload,
)
from phy_research import ArxivSearch, ResearchRepository, run_autonomous_research

USGS_RDB = (
    "# comment line\n"
    "#\n"
    "agency_cd\tsite_no\tstation_nm\tsite_tp_cd\tdec_lat_va\tdec_long_va\n"
    "5s\t15s\t50s\t7s\t16s\t16s\n"
    "USGS\t01106000\tADAMSVILLE BROOK AT ADAMSVILLE, RI\tST\t41.558314\t-71.129192\n"
    "USGS\t01109403\tTEN MILE R., PAWTUCKET AVE. AT E. PROVIDENCE, RI\tST\t41.8309\t-71.3503\n"
).encode("utf-8")


def _usgs_iv_json(points=20):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    stamps = [(start + timedelta(minutes=15 * index)).isoformat() for index in range(points)]
    series = []
    for code, name, unit, base in (
        ("00060", "Discharge, cubic feet per second", "ft3/s", 100.0),
        ("00065", "Gage height, feet", "ft", 2.0),
    ):
        values = [
            {"value": str(base + index * 0.5), "dateTime": stamp, "qualifiers": ["P"]}
            for index, stamp in enumerate(stamps)
        ]
        series.append({
            "sourceInfo": {
                "siteName": "ADAMSVILLE BROOK AT ADAMSVILLE, RI",
                "siteCode": [{"value": "01106000"}],
            },
            "variable": {
                "variableCode": [{"value": code}],
                "variableDescription": name,
                "unit": {"unitCode": unit},
            },
            "values": [{"value": values, "method": [{"methodID": 1}]}],
        })
    return json.dumps({"value": {"timeSeries": series}}).encode("utf-8")


class _Response:
    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        if size is None or size < 0:
            return self._data
        return self._data[:size]


class DatasetUnitTests(unittest.TestCase):
    def setUp(self):
        arxiv = patch.object(
            ArxivSearch, "search", side_effect=urllib.error.URLError("offline in tests")
        )
        arxiv.start()
        self.addCleanup(arxiv.stop)

    def test_registry_registration_and_provider_listing(self):
        usgs = UsgsNwisAdapter(min_interval_seconds=0)
        nasa = NasaExoplanetTAPAdapter(min_interval_seconds=0)
        registry = DatasetRegistry([usgs, nasa])
        ids = [item["provider_id"] for item in registry.providers()]
        self.assertEqual(ids, ["usgs-nwis", "nasa-exoplanet-archive"])
        self.assertIs(registry.get("usgs-nwis"), usgs)
        with self.assertRaises(DatasetSourceError):
            registry.get("missing-provider")
        with self.assertRaises(TypeError):
            registry.register(object())

    def test_usgs_search_parses_rdb_and_explains_relevance(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=0)
        registry = DatasetRegistry([adapter])
        query = DatasetQuery(
            question="river discharge and gage height", field="fluid mechanics",
            metadata={"state_cd": "RI"},
        )
        with patch("urllib.request.urlopen", return_value=_Response(USGS_RDB)) as mocked:
            result = registry.search(query, providers=["usgs-nwis"], limit=2)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["candidates"]), 2)
        item = result["candidates"][0]
        candidate = item["candidate"]
        assessment = item["assessment"]
        self.assertEqual(candidate["dataset_id"], "01106000:00060,00065")
        self.assertEqual(candidate["measurement_type"], "observed")
        self.assertIn("Geological Survey", candidate["attribution"])
        self.assertIn("public domain", candidate["license"])
        self.assertEqual(
            set(candidate["variables"]), {"discharge", "gage_height"},
        )
        self.assertEqual(candidate["variables"]["discharge"]["unit"], "ft3/s")
        self.assertEqual(assessment["decision"], "accepted")
        self.assertIn("discharge", assessment["matched_terms"])
        self.assertTrue(assessment["reasons"])
        # No hydrology keywords means no HTTP request at all.
        with patch("urllib.request.urlopen") as never:
            empty = adapter.search(DatasetQuery(question="newton force mass acceleration"))
        self.assertEqual(empty, [])
        never.assert_not_called()

    def test_usgs_fetch_parses_payload_hash_and_units(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=0)
        query = DatasetQuery(
            question="streamflow discharge and water level", field="fluid mechanics",
            metadata={"state_cd": "RI"},
        )
        with patch("urllib.request.urlopen", return_value=_Response(USGS_RDB)):
            candidate = adapter.search(query, limit=1)[0]
        raw = _usgs_iv_json()
        with patch("urllib.request.urlopen", return_value=_Response(raw)):
            payload = adapter.fetch(candidate)
        self.assertEqual(payload.content_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(payload.data_kind, "observed")
        self.assertEqual(payload.units["discharge"], "ft3/s")
        self.assertEqual(payload.units["gage_height"], "ft")
        self.assertEqual(payload.units["elapsed_hours"], "h")
        self.assertEqual(len(payload.dataset["discharge"]), 20)
        self.assertIn("provisional", payload.limitations[0].lower())
        self.assertEqual(validate_payload(payload)["ok"], True)

    def test_cache_hit_and_tamper_refetch(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=0)
        query = DatasetQuery(
            question="streamflow discharge", field="fluid mechanics",
            metadata={"state_cd": "RI"},
        )
        with patch("urllib.request.urlopen", return_value=_Response(USGS_RDB)):
            candidate = adapter.search(query, limit=1)[0]
        registry = DatasetRegistry([adapter])
        raw = _usgs_iv_json()
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=_Response(raw)) as mocked:
                first = registry.fetch(candidate, cache_dir=directory)
                second = registry.fetch(candidate, cache_dir=directory)
            self.assertEqual(mocked.call_count, 1)
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            self.assertEqual(first.content_sha256, second.content_sha256)
            cache_files = list(Path(directory, "usgs-nwis").glob("*.bin"))
            self.assertEqual(len(cache_files), 1)
            cache_files[0].write_bytes(b"tampered")
            with patch("urllib.request.urlopen", return_value=_Response(raw)) as mocked:
                third = registry.fetch(candidate, cache_dir=directory)
            self.assertEqual(mocked.call_count, 1)
            self.assertFalse(third.cache_hit)
            self.assertEqual(third.content_sha256, first.content_sha256)

    def test_nasa_search_fetch_and_unit_mismatch(self):
        adapter = NasaExoplanetTAPAdapter(min_interval_seconds=0)
        registry = DatasetRegistry([adapter])
        query = DatasetQuery(
            question="exoplanet orbital period semi-major axis stellar mass",
            field="astrophysics",
        )
        result = registry.search(query, providers=["nasa-exoplanet-archive"], limit=1)
        self.assertEqual(result["errors"], [])
        assessment = result["candidates"][0]["assessment"]
        self.assertEqual(assessment["decision"], "accepted")
        self.assertTrue(any("catalogue" in warning for warning in assessment["warnings"]))
        mismatched = DatasetQuery(
            question="kepler orbit planet", field="astrophysics",
            variables={"P": "s", "a": "m", "M": "kg"},
        )
        rejected = registry.search(mismatched, providers=["nasa-exoplanet-archive"], limit=1)
        self.assertEqual(rejected["candidates"][0]["assessment"]["decision"], "rejected")
        self.assertIn(
            "unit mismatch",
            " ".join(rejected["candidates"][0]["assessment"]["missing_requirements"]),
        )
        rows = ["pl_name,pl_orbper,pl_orbsmax,st_mass"]
        rows += [f"planet-{index},{10.0 + index},1.0,1.0" for index in range(20)]
        raw = "\n".join(rows).encode("utf-8")
        candidate = adapter.search(query, limit=1)[0]
        with patch("urllib.request.urlopen", return_value=_Response(raw)):
            payload = adapter.fetch(candidate)
        self.assertEqual(payload.data_kind, "catalogue")
        self.assertEqual(payload.units, {"P": "day", "a": "AU", "M": "solar mass"})
        self.assertEqual(len(payload.dataset["P"]), 20)
        self.assertNotEqual(candidate.attribution, "")

    def test_relevance_rejects_missing_variables_or_no_topic(self):
        candidate = DatasetCandidate(
            provider_id="p", dataset_id="d", title="Stream discharge",
            description="Observed river flow", url="https://example.org/x",
            license="CC0", attribution="Example", variables={
                "discharge": {"unit": "ft3/s", "description": "flow"},
            }, measurement_type="observed", keywords=["river", "discharge"],
            reliability="high", spatial_coverage="river site",
        )
        compatible = DatasetQuery(question="river discharge", field="fluid mechanics")
        self.assertEqual(assess_candidate(candidate, compatible)["decision"], "accepted")
        unrelated = DatasetQuery(question="quantum vacuum entanglement", field="quantum physics")
        self.assertEqual(assess_candidate(candidate, unrelated)["decision"], "rejected")
        needs_other = DatasetQuery(
            question="river discharge", field="fluid mechanics",
            variables={"F": "N", "m": "kg"},
        )
        verdict = assess_candidate(candidate, needs_other)
        self.assertEqual(verdict["decision"], "rejected")
        self.assertIn("missing required variables", " ".join(verdict["missing_requirements"]))

    def test_invalid_datasets_raise_or_fail_validation(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=0)
        candidate = DatasetCandidate(
            provider_id="usgs-nwis", dataset_id="01106000:00060,00065",
            title="site", description="", url="https://example.org/iv", license="",
            attribution="", variables={}, measurement_type="observed",
            metadata={"site_no": "01106000", "parameter_codes": ["00060"]},
        )
        with self.assertRaises(DatasetSourceError):
            adapter.parse(candidate, b"not json")
        with self.assertRaises(DatasetSourceError):
            adapter.parse(candidate, _usgs_iv_json(points=3))
        nasa = NasaExoplanetTAPAdapter(min_interval_seconds=0)
        nasa_candidate = nasa.search(
            DatasetQuery(question="exoplanet", field="astrophysics"), limit=1
        )[0]
        with self.assertRaises(DatasetSourceError):
            nasa.parse(nasa_candidate, b"pl_name,pl_orbper,pl_orbsmax,st_mass\np,1,1,1\n")
        payload = DatasetPayload(
            dataset={"only": np.arange(5, dtype=float)},
            units={"only": "m"}, content_sha256="x", retrieved_at="now",
            url="https://example.org", raw_bytes=b"", data_kind="observed",
            license="", attribution="",
        )
        validation = validate_payload(payload)
        self.assertFalse(validation["ok"])
        self.assertTrue(any("fewer than two" in issue for issue in validation["issues"]))

    def test_network_failure_is_reported_and_rate_limit_throttles(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=0)
        query = DatasetQuery(
            question="streamflow discharge", field="fluid mechanics",
            metadata={"state_cd": "RI"},
        )
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            with self.assertRaises(DatasetSourceError):
                adapter.search(query, limit=1)
        registry = DatasetRegistry([adapter, NasaExoplanetTAPAdapter(min_interval_seconds=0)])
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            result = registry.search(
                DatasetQuery(question="river discharge and exoplanet orbit"),
                providers=["usgs-nwis", "nasa-exoplanet-archive"],
            )
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["provider_id"], "usgs-nwis")
        self.assertTrue(result["errors"][0]["transient"])
        # NASA candidate is still returned despite the USGS failure.
        self.assertTrue(any(
            item["candidate"]["provider_id"] == "nasa-exoplanet-archive"
            for item in result["candidates"]
        ))
        throttled = UsgsNwisAdapter(min_interval_seconds=5.0)
        throttled._last_request = time.monotonic()
        with patch("phy_datasets.time.sleep") as sleep:
            throttled._throttle()
        sleep.assert_called_once()
        self.assertGreater(sleep.call_args.args[0], 0)

    def test_autonomous_discovery_and_follow_up_exclusion(self):
        rng = np.random.default_rng(1)
        mass = np.exp(rng.uniform(np.log(0.2), np.log(20), 90))
        acceleration = np.exp(rng.uniform(np.log(0.1), np.log(30), 90))
        force = mass * acceleration * (1 + rng.normal(0, 0.002, 90))

        class FakeAdapter(DatasetAdapter):
            provider_id = "fake-physics"
            provider_label = "Fake physics archive"
            min_interval_seconds = 0

            def search(self, query, limit=5):
                text = " ".join([query.question, *query.keywords]).lower()
                if "newton" not in text:
                    return []
                return [DatasetCandidate(
                    provider_id=self.provider_id,
                    dataset_id="newton-synthetic",
                    title="Fake observed mechanics measurements",
                    description="Observed force, mass, and acceleration rows",
                    url="https://example.org/fake-force.json",
                    license="CC0 test fixture",
                    attribution="Fake Physics Archive",
                    variables={
                        "F": {"unit": "N", "description": "force"},
                        "m": {"unit": "kg", "description": "mass"},
                        "a": {"unit": "m/s^2", "description": "acceleration"},
                    },
                    measurement_type="observed",
                    keywords=["mechanics", "newton", "force", "mass", "acceleration"],
                    spatial_coverage="test fixture",
                    reliability="high",
                    metadata={"fields": ["classical mechanics"]},
                )]

            def download(self, candidate):
                return b"fake-observed-dataset"

            def parse(self, candidate, raw_bytes, retrieved_at=None, url=None):
                return DatasetPayload(
                    dataset={"F": force, "m": mass, "a": acceleration},
                    units={"F": "N", "m": "kg", "a": "m/s^2"},
                    content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                    retrieved_at=retrieved_at or "2026-01-01T00:00:00+00:00",
                    url=url or candidate.url,
                    raw_bytes=raw_bytes,
                    data_kind="observed",
                    license=candidate.license,
                    attribution=candidate.attribution,
                    limitations=["Synthetic test fixture only."],
                    extra={"rows": 90},
                )

        registry = DatasetRegistry([FakeAdapter()])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(phy_research, "default_dataset_registry", return_value=registry):
                summary = run_autonomous_research(
                    field="classical mechanics", question="newton",
                    data_directory=str(root / "empty"), simulate_missing=False,
                    database=str(root / "research.sqlite3"), memory=False,
                    out_dir=str(root / "out"), max_cycles=5, runtime_seconds=120,
                    max_follow_ups=1,
                )
            self.assertEqual(summary["status"], "completed")
            first, second = summary["tasks"]
            self.assertEqual(first["selection_kind"], "discovered_dataset")
            self.assertEqual(first["dataset_provider"], "fake-physics")
            self.assertEqual(first["data_kind"], "observed")
            self.assertEqual(first["status"], "completed")
            discovery = first["dataset_discovery"]
            self.assertEqual(
                discovery["selected"]["dataset_key"], "fake-physics:newton-synthetic"
            )
            report = ResearchRepository(str(root / "research.sqlite3")).get_investigation(
                first["investigation_id"]
            )
            external = report["dataset"]["provenance"]["external_provenance"]
            self.assertEqual(external["provider_id"], "fake-physics")
            self.assertEqual(external["dataset_key"], "fake-physics:newton-synthetic")
            self.assertEqual(external["data_kind"], "observed")
            self.assertEqual(external["license"], "CC0 test fixture")
            self.assertEqual(len(external["source_files_sha256"]), 64)
            self.assertEqual(report["dataset"]["data_kind"], "observed")
            # Follow-up must not reuse the parent's discovered dataset.
            self.assertEqual(second["task_kind"], "follow_up")
            self.assertEqual(second["status"], "inconclusive")
            self.assertEqual(second["selection_kind"], "missing_evidence")
            rejected = [
                entry for entry in second["dataset_discovery"]["candidates"]
                if entry["dataset_id"] == "newton-synthetic"
            ]
            self.assertTrue(rejected)
            self.assertEqual(rejected[0]["decision"], "rejected")
            self.assertIn(
                "already used by the parent investigation",
                " ".join(rejected[0]["missing_requirements"]),
            )
            markdown = (root / "out" / f"autonomous_{summary['autonomous_run_id']}.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Dataset discovery: selected", markdown)
            self.assertIn("already used by the parent investigation", markdown)

    def test_datasets_cli_providers_and_search(self):
        class EmptyAdapter(DatasetAdapter):
            provider_id = "empty-test"
            provider_label = "Empty test provider"

            def search(self, query, limit=5):
                return []

        registry = DatasetRegistry([EmptyAdapter()])
        with patch.object(phy_research, "default_dataset_registry", return_value=registry):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = phy_research.main(["datasets", "providers"])
            self.assertEqual(code, 0)
            self.assertIn("empty-test", buffer.getvalue())
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = phy_research.main([
                    "datasets", "search", "--question", "streamflow discharge",
                    "--field", "fluid mechanics",
                ])
            self.assertEqual(code, 2)
            self.assertIn("No dataset candidates were returned", buffer.getvalue())


@unittest.skipUnless(
    os.environ.get("PHY_LIVE_TESTS") == "1",
    "Set PHY_LIVE_TESTS=1 to run small live network retrieval checks.",
)
class DatasetLiveTests(unittest.TestCase):
    def test_live_usgs_search_and_fetch(self):
        adapter = UsgsNwisAdapter(min_interval_seconds=1.0)
        registry = DatasetRegistry([adapter])
        query = DatasetQuery(
            question="river discharge and gage height", field="fluid mechanics",
            metadata={"state_cd": "RI"},
        )
        result = registry.search(query, providers=["usgs-nwis"], limit=1)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["candidates"])
        candidate = result["candidates"][0]["candidate"]
        payload = registry.fetch(candidate)
        validation = validate_payload(payload)
        self.assertTrue(validation["ok"], validation["issues"])
        self.assertEqual(payload.data_kind, "observed")
        self.assertEqual(len(payload.content_sha256), 64)

    def test_live_nasa_search_and_fetch(self):
        adapter = NasaExoplanetTAPAdapter(min_interval_seconds=0.5)
        registry = DatasetRegistry([adapter])
        query = DatasetQuery(
            question="exoplanet orbital period semi-major axis stellar mass",
            field="astrophysics",
        )
        with patch.object(
            adapter, "_candidate", side_effect=lambda limit=1500: NasaExoplanetTAPAdapter._candidate(
                adapter, limit=60
            )
        ):
            result = registry.search(query, providers=["nasa-exoplanet-archive"], limit=1)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["candidates"])
        candidate = result["candidates"][0]["candidate"]
        payload = registry.fetch(candidate)
        validation = validate_payload(payload)
        self.assertTrue(validation["ok"], validation["issues"])
        self.assertEqual(payload.data_kind, "catalogue")
        self.assertEqual(len(payload.content_sha256), 64)


if __name__ == "__main__":
    unittest.main()
