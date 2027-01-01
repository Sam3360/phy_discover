"""Pluggable scientific dataset discovery for phy_discover.

Provider-specific code lives in adapter classes. The research workflow talks to
`DatasetRegistry` only: it builds a `DatasetQuery`, receives ranked
`DatasetCandidate` records with an explicit relevance assessment, and fetches a
selected candidate through the registry cache with provenance and hashes.

Nothing in this module treats a downloaded dataset as independent evidence.
Adapters record what the source is (observed measurement, catalogue, or other),
its licence and attribution, and its limitations. Suitability is still a
heuristic screening decision; structural validation happens after download.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field as dc_field
from datetime import datetime
from pathlib import Path

import numpy as np


class DatasetSourceError(RuntimeError):
    """Raised when a provider cannot search, download, or parse a dataset."""


def _utc_now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _raw_write(path, data):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


def _http_get(url, *, timeout=25, limit=10_000_000, accept=None):
    """Fetch an HTTPS URL with a size limit and an explicit user agent."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise DatasetSourceError(f"dataset URL must be HTTPS: {url}")
    headers = {"User-Agent": "phy-discover/0.3 (dataset discovery)"}
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(limit + 1)
    except urllib.error.HTTPError as exc:
        raise DatasetSourceError(f"HTTP error {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetSourceError(f"network error for {url}: {exc}") from exc
    if len(raw) > limit:
        raise DatasetSourceError(f"response from {url} exceeds the {limit} byte limit")
    return raw


@dataclass
class DatasetQuery:
    question: str
    field: str = "general"
    keywords: list[str] = dc_field(default_factory=list)
    variables: dict[str, str] = dc_field(default_factory=dict)
    max_results: int = 5
    metadata: dict = dc_field(default_factory=dict)


@dataclass
class DatasetCandidate:
    provider_id: str
    dataset_id: str
    title: str
    description: str
    url: str
    license: str
    attribution: str
    variables: dict[str, dict]
    measurement_type: str
    keywords: list[str] = dc_field(default_factory=list)
    time_coverage: str | None = None
    spatial_coverage: str | None = None
    reliability: str = "unknown"
    has_uncertainties: bool = False
    derived: bool = False
    metadata: dict = dc_field(default_factory=dict)

    def to_dict(self):
        return {
            "provider_id": self.provider_id,
            "dataset_id": self.dataset_id,
            "title": self.title,
            "description": self.description,
            "url": self.url,
            "license": self.license,
            "attribution": self.attribution,
            "variables": self.variables,
            "measurement_type": self.measurement_type,
            "keywords": list(self.keywords),
            "time_coverage": self.time_coverage,
            "spatial_coverage": self.spatial_coverage,
            "reliability": self.reliability,
            "has_uncertainties": bool(self.has_uncertainties),
            "derived": bool(self.derived),
            "metadata": self.metadata,
        }


@dataclass
class DatasetPayload:
    dataset: dict
    units: dict
    content_sha256: str
    retrieved_at: str
    url: str
    raw_bytes: bytes
    data_kind: str
    license: str
    attribution: str
    limitations: list[str] = dc_field(default_factory=list)
    extra: dict = dc_field(default_factory=dict)
    cache_hit: bool = False
    cache_path: str | None = None


class DatasetAdapter:
    """Base class for dataset providers. Subclass and register to add a source."""

    provider_id = "base"
    provider_label = "Base adapter"
    min_interval_seconds = 0.0

    def __init__(self, min_interval_seconds=None):
        if min_interval_seconds is not None:
            self.min_interval_seconds = float(min_interval_seconds)
        self._last_request = 0.0
        self.request_count = 0

    def describe(self):
        return {
            "provider_id": self.provider_id,
            "label": self.provider_label,
            "min_interval_seconds": self.min_interval_seconds,
        }

    def _throttle(self):
        if self.min_interval_seconds > 0:
            wait = self.min_interval_seconds - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
        self._last_request = time.monotonic()
        self.request_count += 1

    def search(self, query, limit=5):
        raise NotImplementedError

    def download(self, candidate):
        """Return the raw bytes for a candidate (no parsing)."""
        raise NotImplementedError

    def parse(self, candidate, raw_bytes, retrieved_at=None, url=None):
        """Turn downloaded bytes into a `DatasetPayload`."""
        raise NotImplementedError

    def fetch(self, candidate):
        self._throttle()
        raw = self.download(candidate)
        return self.parse(candidate, raw)


class NasaExoplanetTAPAdapter(DatasetAdapter):
    """NASA Exoplanet Archive TAP service, Planetary Systems Composite Parameters."""

    provider_id = "nasa-exoplanet-archive"
    provider_label = "NASA Exoplanet Archive TAP (pscomppars)"
    min_interval_seconds = 0.5
    endpoint = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    _TOPIC_TERMS = {
        "exoplanet", "exoplanets", "planet", "planets", "kepler", "orbit", "orbital",
        "star", "stars", "stellar", "astrophysics", "astronomy", "transit", "planetary",
    }

    def _candidate(self, limit=1500):
        query = (
            "select pl_name,pl_orbper,pl_orbsmax,st_mass from pscomppars "
            "where pl_orbper>0 and pl_orbsmax>0 and st_mass>0 order by pl_name"
        )
        url = self.endpoint + "?" + urllib.parse.urlencode(
            {"query": query, "format": "csv", "maxrec": max(1, min(int(limit), 10000))}
        )
        return DatasetCandidate(
            provider_id=self.provider_id,
            dataset_id="pscomppars_P_a_M",
            title="NASA Exoplanet Archive: Planetary Systems Composite Parameters",
            description=(
                "Confirmed-planet composite parameters: orbital period, semi-major axis, "
                "and stellar mass. Catalogue parameters, not raw observations."
            ),
            url=url,
            license="NASA public data; cite NASA Exoplanet Archive (Caltech/IPAC)",
            attribution="NASA Exoplanet Archive, Planetary Systems Composite Parameters",
            variables={
                "P": {"unit": "day", "description": "orbital period (pl_orbper)"},
                "a": {"unit": "AU", "description": "semi-major axis (pl_orbsmax)"},
                "M": {"unit": "solar mass", "description": "stellar mass (st_mass)"},
            },
            measurement_type="catalogue",
            keywords=["astrophysics", "astronomy", "exoplanet", "planet", "orbit", "kepler"],
            time_coverage=None,
            spatial_coverage="all-sky catalogue of confirmed exoplanets",
            reliability="high",
            has_uncertainties=True,
            derived=True,
            metadata={
                "table": "pscomppars",
                "fields": ["astrophysics", "astronomy"],
                "limitations": [
                    "Catalogue values are not raw observations.",
                    "Semi-major axes may be derived from period and stellar mass.",
                ],
            },
        )

    def search(self, query, limit=5):
        text = " ".join([query.question, query.field, " ".join(query.keywords)]).lower()
        terms = set(re.findall(r"[a-z]+", text))
        variable_hit = bool({"p", "a", "m"} & {v.lower() for v in query.variables})
        if not ((terms & self._TOPIC_TERMS) or variable_hit or "astro" in text):
            return []
        return [self._candidate()]

    def download(self, candidate):
        return _http_get(candidate.url, timeout=30, limit=12_000_000)

    def parse(self, candidate, raw_bytes, retrieved_at=None, url=None):
        text = raw_bytes.decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
        period, semimajor, mass = [], [], []
        for row in rows:
            try:
                p, a, m = (float(row[k]) for k in ("pl_orbper", "pl_orbsmax", "st_mass"))
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(value) and value > 0 for value in (p, a, m)):
                period.append(p)
                semimajor.append(a)
                mass.append(m)
        if len(period) < 15:
            raise DatasetSourceError(
                f"NASA TAP returned only {len(period)} usable rows; at least 15 are required"
            )
        return DatasetPayload(
            dataset={
                "P": np.asarray(period, dtype=float),
                "a": np.asarray(semimajor, dtype=float),
                "M": np.asarray(mass, dtype=float),
            },
            units={"P": "day", "a": "AU", "M": "solar mass"},
            content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            retrieved_at=retrieved_at or _utc_now(),
            url=url or candidate.url,
            raw_bytes=raw_bytes,
            data_kind="catalogue",
            license=candidate.license,
            attribution=candidate.attribution,
            limitations=[
                "Catalogued parameters are not raw observations.",
                "Semi-major axes may be derived from period and stellar mass using Kepler's law; "
                "this catalogue cannot independently validate that relationship.",
            ],
            extra={
                "rows": len(period),
                "columns": ["P", "a", "M"],
                "source_table": "pscomppars",
            },
        )


class UsgsNwisAdapter(DatasetAdapter):
    """USGS Water Services NWIS: active sites and instantaneous values."""

    provider_id = "usgs-nwis"
    provider_label = "USGS Water Services / NWIS instantaneous values"
    min_interval_seconds = 1.0
    site_endpoint = "https://waterservices.usgs.gov/nwis/site/"
    value_endpoint = "https://waterservices.usgs.gov/nwis/iv/"
    default_state_cd = "RI"
    period = "P3D"

    PARAMETERS = {
        "00060": {
            "name": "discharge",
            "unit": "ft3/s",
            "description": "Discharge, cubic feet per second",
            "keywords": ["discharge", "streamflow", "stream flow", "river flow", "flow rate"],
        },
        "00065": {
            "name": "gage_height",
            "unit": "ft",
            "description": "Gage height, feet",
            "keywords": ["gage height", "stage", "water level", "water-level", "river level"],
        },
        "00010": {
            "name": "water_temperature",
            "unit": "degC",
            "description": "Temperature, water, degrees Celsius",
            "keywords": ["water temperature", "stream temperature", "river temperature"],
        },
        "00045": {
            "name": "precipitation",
            "unit": "in",
            "description": "Precipitation, cumulative, inches",
            "keywords": ["precipitation", "rainfall", "rain fall"],
        },
    }
    STATE_CODES = {
        "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
        "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
        "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
        "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
        "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
        "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
        "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
        "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
        "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
        "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
        "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
        "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
        "wisconsin": "WI", "wyoming": "WY",
    }

    def _matched_parameters(self, query):
        text = " ".join([
            query.question, query.field, " ".join(query.keywords),
            " ".join(str(v) for v in query.metadata.values()),
        ]).lower()
        matched = []
        for code, definition in self.PARAMETERS.items():
            if any(keyword in text for keyword in definition["keywords"]):
                matched.append(code)
        if not matched and "temperature" in text and any(
            word in text for word in ("water", "river", "stream", "lake", "hydrology")
        ):
            matched.append("00010")
        return matched

    def _state_code(self, query, text):
        explicit = query.metadata.get("state_cd") or query.metadata.get("state")
        if isinstance(explicit, str) and explicit.strip():
            value = explicit.strip()
            if value.upper() in self.STATE_CODES.values():
                return value.upper()
            lowered = value.lower()
            if lowered in self.STATE_CODES:
                return self.STATE_CODES[lowered]
        for name, code in self.STATE_CODES.items():
            if re.search(rf"\b{re.escape(name)}\b", text):
                return code
        for token in re.findall(r"\b[A-Z]{2}\b", " ".join([query.question, " ".join(query.keywords)])):
            if token in self.STATE_CODES.values():
                return token
        return self.default_state_cd

    def _site_search_url(self, codes, state_cd):
        params = urllib.parse.urlencode({
            "format": "rdb", "parameterCd": ",".join(codes),
            "siteStatus": "active", "siteOutput": "basic", "stateCd": state_cd,
        })
        return self.site_endpoint + "?" + params

    def _value_url(self, candidate):
        metadata = candidate.metadata
        params = urllib.parse.urlencode({
            "format": "json", "sites": metadata["site_no"],
            "parameterCd": ",".join(metadata["parameter_codes"]),
            "period": metadata.get("period", self.period),
        })
        return self.value_endpoint + "?" + params

    @staticmethod
    def parse_site_rdb(raw_bytes):
        """Parse USGS RDB: comment lines (#), one header line, one format line, data."""
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        lines = [line for line in text.splitlines() if line and not line.startswith("#")]
        if len(lines) < 3:
            return []
        header = [item.strip() for item in lines[0].split("\t")]
        rows = []
        for row in csv.DictReader(lines[2:], fieldnames=header, delimiter="\t"):
            site_no = (row.get("site_no") or "").strip()
            if not site_no:
                continue
            rows.append(row)
        return rows

    def search(self, query, limit=5):
        codes = self._matched_parameters(query)
        if not codes:
            return []
        text = " ".join([query.question, query.field, " ".join(query.keywords)]).lower()
        state_cd = self._state_code(query, text)
        self._throttle()
        raw = _http_get(self._site_search_url(codes, state_cd), timeout=25, limit=3_000_000)
        rows = self.parse_site_rdb(raw)
        if not rows:
            raise DatasetSourceError(
                f"USGS NWIS returned no active sites for parameters {codes} in state {state_cd}"
            )
        candidates = []
        for row in rows[:max(1, int(limit))]:
            site_no = row.get("site_no", "").strip()
            name = (row.get("station_nm") or "").strip()
            lat = (row.get("dec_lat_va") or "").strip()
            lon = (row.get("dec_long_va") or "").strip()
            variables = {
                self.PARAMETERS[code]["name"]: {
                    "unit": self.PARAMETERS[code]["unit"],
                    "description": self.PARAMETERS[code]["description"],
                    "parameter_code": code,
                }
                for code in codes
            }
            candidate = DatasetCandidate(
                provider_id=self.provider_id,
                dataset_id=f"{site_no}:{','.join(codes)}",
                title=f"USGS NWIS site {site_no}: {name}",
                description=(
                    f"USGS active monitoring site in {state_cd} with provisional instantaneous "
                    f"values for {', '.join(self.PARAMETERS[c]['description'] for c in codes)}."
                ),
                url=self._value_url(DatasetCandidate(
                    self.provider_id, f"{site_no}:{','.join(codes)}", "", "", "",
                    "", "", {}, "", metadata={
                        "site_no": site_no, "parameter_codes": codes, "period": self.period,
                    },
                )),
                license="USGS data are public domain (U.S. Government work); citation requested",
                attribution="U.S. Geological Survey, National Water Information System (NWIS)",
                variables=variables,
                measurement_type="observed",
                keywords=[
                    "hydrology", "water", "fluid", "flow", state_cd.lower(), name.lower(),
                    *[self.PARAMETERS[c]["name"] for c in codes],
                ],
                time_coverage=f"instantaneous values, recent period {self.period} (provisional)",
                spatial_coverage=f"site {site_no}, latitude {lat}, longitude {lon}, state {state_cd}",
                reliability="medium",
                has_uncertainties=False,
                derived=False,
                metadata={
                    "site_no": site_no,
                    "site_name": name,
                    "state_cd": state_cd,
                    "parameter_codes": codes,
                    "period": self.period,
                    "latitude": lat,
                    "longitude": lon,
                    "fields": ["fluid mechanics", "hydrology", "environmental physics"],
                },
            )
            candidates.append(candidate)
        return candidates

    def download(self, candidate):
        url = self._value_url(candidate)
        return _http_get(url, timeout=30, limit=10_000_000)

    def parse(self, candidate, raw_bytes, retrieved_at=None, url=None):
        try:
            document = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DatasetSourceError(f"USGS NWIS response is not valid JSON: {exc}") from exc
        value = document.get("value") if isinstance(document, dict) else None
        series = value.get("timeSeries") if isinstance(value, dict) else None
        if not isinstance(series, list) or not series:
            raise DatasetSourceError("USGS NWIS response contains no time series")
        by_timestamp = {}
        names, units = {}, {}
        site_name = ""
        for item in series:
            source_info = item.get("sourceInfo") or {}
            site_name = site_name or source_info.get("siteName", "")
            variable = item.get("variable") or {}
            code_list = variable.get("variableCode") or []
            code = code_list[0].get("value") if code_list else ""
            name = self.PARAMETERS.get(code, {}).get("name", f"parameter_{code or 'unknown'}")
            unit = (variable.get("unit") or {}).get("unitCode")
            names[code] = name
            units[name] = unit
            for value_block in item.get("values") or []:
                for point in value_block.get("value") or []:
                    timestamp = point.get("dateTime")
                    raw_value = point.get("value")
                    if not timestamp:
                        continue
                    try:
                        number = float(raw_value)
                    except (TypeError, ValueError):
                        number = float("nan")
                    if not math.isfinite(number):
                        number = float("nan")
                    by_timestamp.setdefault(timestamp, {})[name] = number
        if len(by_timestamp) < 15:
            raise DatasetSourceError(
                f"USGS NWIS response has only {len(by_timestamp)} timestamps; at least 15 needed"
            )
        timestamps = sorted(by_timestamp)

        def parse_time(value):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return None

        parsed_times = [parse_time(item) for item in timestamps]
        if any(item is None for item in parsed_times):
            elapsed = np.arange(len(timestamps), dtype=float)
            elapsed_unit = "sample_index"
        else:
            origin = parsed_times[0]
            elapsed = np.asarray(
                [(item - origin).total_seconds() / 3600.0 for item in parsed_times], dtype=float
            )
            elapsed_unit = "h"
        columns = {
            name: np.asarray(
                [by_timestamp[stamp].get(name, float("nan")) for stamp in timestamps], dtype=float
            )
            for name in sorted(set(names.values()))
        }
        if not columns:
            raise DatasetSourceError("USGS NWIS response has no recognised parameter series")
        columns["elapsed_hours"] = elapsed
        units = {name: units.get(name) for name in names.values() if name in columns}
        units["elapsed_hours"] = elapsed_unit
        metadata = candidate.metadata
        return DatasetPayload(
            dataset=columns,
            units=units,
            content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            retrieved_at=retrieved_at or _utc_now(),
            url=url or self._value_url(candidate),
            raw_bytes=raw_bytes,
            data_kind="observed",
            license=candidate.license,
            attribution=candidate.attribution,
            limitations=[
                "USGS instantaneous values are provisional and subject to revision.",
                "Only one monitoring site and the requested recent time period are included.",
                "No per-observation measurement uncertainties are supplied by this endpoint.",
                "elapsed_hours is a derived time index, not a measured physical quantity.",
            ],
            extra={
                "rows": len(timestamps),
                "columns": sorted(columns),
                "site_no": metadata.get("site_no"),
                "site_name": site_name or metadata.get("site_name", ""),
                "parameter_codes": metadata.get("parameter_codes", []),
                "period": metadata.get("period", self.period),
                "first_timestamp": timestamps[0],
                "last_timestamp": timestamps[-1],
                "constants": {"elapsed_hours": "derived time index"},
            },
        )


def tokenize(text):
    return {
        token for token in re.findall(r"[a-z0-9_]+", str(text).lower())
        if len(token) >= 3 and token not in {
            "the", "and", "for", "with", "from", "that", "this", "are", "was",
            "how", "what", "does", "into", "relationship", "between",
        }
    }


def assess_candidate(candidate, query, require_variables=True):
    """Score one candidate against a query and explain the decision.

    This is a transparent heuristic screen, not a statistical or scientific
    validation. A rejected candidate gets the reason in `missing_requirements`.
    """
    reasons, warnings, missing = [], [], []
    question_terms = tokenize(" ".join([
        query.question, query.field, " ".join(query.keywords),
    ]))
    candidate_terms = tokenize(" ".join([
        candidate.title, candidate.description, " ".join(candidate.keywords),
        " ".join(candidate.variables.keys()),
        " ".join(str(item.get("description", "")) for item in candidate.variables.values()),
        " ".join(candidate.metadata.get("fields", [])),
    ]))
    matched = sorted(question_terms & candidate_terms)
    topic_score = 0.0
    if question_terms:
        topic_score = min(0.35, 0.35 * len(matched) / max(1, min(len(question_terms), 5)))
    if matched:
        reasons.append("topic terms matched: " + ", ".join(matched[:8]))
    field_text = str(query.field).lower()
    candidate_fields = [str(item).lower() for item in candidate.metadata.get("fields", [])]
    if field_text and field_text not in ("general", "all") and any(
        field_text == item or field_text in item or item in field_text
        for item in candidate_fields
    ):
        topic_score = min(0.45, topic_score + 0.15)
        reasons.append(f"field matched: {query.field}")

    variable_matches, unit_mismatches, variable_missing = {}, [], []
    required = dict(query.variables or {})
    if require_variables and required:
        for name, unit in required.items():
            match = None
            for candidate_name in candidate.variables:
                if candidate_name.lower() == str(name).lower():
                    match = candidate_name
                    break
            if match is None:
                variable_missing.append(name)
                continue
            candidate_unit = candidate.variables[match].get("unit")
            variable_matches[name] = {
                "candidate_variable": match,
                "candidate_unit": candidate_unit,
                "required_unit": unit,
            }
            if unit and candidate_unit and str(unit) != str(candidate_unit):
                unit_mismatches.append(f"{name}: required {unit}, candidate {candidate_unit}")
    if required:
        if variable_missing:
            missing.append("missing required variables: " + ", ".join(variable_missing))
        if unit_mismatches:
            missing.append("unit mismatch: " + "; ".join(unit_mismatches))
        if not variable_missing and not unit_mismatches:
            topic_score = min(0.75, topic_score + 0.35)
            reasons.append(
                "required variables and units matched: " + ", ".join(sorted(variable_matches))
            )
    elif query.variables:
        reasons.append("claim variables were not required for this free-question search")

    quality_score = 0.0
    if candidate.reliability == "high":
        quality_score += 0.12
        reasons.append("source reliability: high")
    elif candidate.reliability == "medium":
        quality_score += 0.06
        reasons.append("source reliability: medium")
    else:
        warnings.append("source reliability is unknown")
    if candidate.has_uncertainties:
        quality_score += 0.08
        reasons.append("source documents uncertainties")
    else:
        warnings.append("source does not provide per-observation uncertainties")
    if candidate.time_coverage:
        quality_score += 0.04
        reasons.append("time coverage: " + candidate.time_coverage)
    else:
        warnings.append("no time coverage is stated")
    if candidate.spatial_coverage:
        quality_score += 0.03
        reasons.append("spatial coverage: " + candidate.spatial_coverage)
    if candidate.derived:
        warnings.append(
            "source includes derived or catalogue quantities; free of data leakage is not established"
        )
    if candidate.measurement_type == "catalogue":
        warnings.append("catalogue data are not raw observations and are not independent validation")

    score = round(min(1.0, topic_score + quality_score), 3)
    decision = "accepted"
    if require_variables and required and (variable_missing or unit_mismatches):
        decision = "rejected"
    elif not matched and not (required and variable_matches):
        decision = "rejected"
        missing.append("no scientific topic or variable match to the query")
    elif score < 0.15:
        decision = "rejected"
        missing.append("relevance score below 0.15 threshold")
    return {
        "score": score,
        "decision": decision,
        "reasons": reasons,
        "warnings": warnings,
        "matched_terms": matched,
        "variable_matches": variable_matches,
        "missing_requirements": missing,
        "independence": "not_established",
        "heuristic": True,
    }


def validate_payload(payload, minimum_rows=15):
    """Structural checks after download; does not judge scientific truth."""
    issues = []
    if not payload.dataset:
        return {"ok": False, "issues": ["dataset has no columns"]}
    lengths = set()
    numeric_columns = []
    for name, values in payload.dataset.items():
        array = np.asarray(values)
        lengths.add(len(array))
        if array.dtype.kind in "biuf":
            finite = int(np.sum(np.isfinite(array.astype(float))))
            if finite >= minimum_rows:
                numeric_columns.append(name)
            else:
                issues.append(f"column {name} has only {finite} finite numeric values")
    if len(lengths) != 1:
        issues.append("columns have different lengths")
    rows = next(iter(lengths)) if lengths else 0
    if rows < minimum_rows:
        issues.append(f"only {rows} rows; at least {minimum_rows} are required")
    if len(numeric_columns) < 2:
        issues.append("fewer than two usable numeric columns were parsed")
    units = payload.units or {}
    missing_units = [name for name in numeric_columns if not units.get(name)]
    if missing_units:
        issues.append("numeric columns without declared units: " + ", ".join(missing_units))
    return {
        "ok": not issues,
        "rows": rows,
        "numeric_columns": numeric_columns,
        "issues": issues,
    }


def _cache_key(provider_id, dataset_id, url):
    text = f"{provider_id}\0{dataset_id}\0{url}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DatasetRegistry:
    """Register adapters, search them safely, assess relevance, and fetch."""

    def __init__(self, adapters=None, cache_dir=None):
        self._adapters = {}
        for adapter in adapters or ():
            self.register(adapter)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None

    def register(self, adapter):
        if not isinstance(adapter, DatasetAdapter):
            raise TypeError("adapter must be a DatasetAdapter")
        if not adapter.provider_id or adapter.provider_id == "base":
            raise ValueError("adapter must define a unique provider_id")
        self._adapters[adapter.provider_id] = adapter
        return adapter

    def providers(self):
        return [adapter.describe() for adapter in self._adapters.values()]

    def get(self, provider_id):
        adapter = self._adapters.get(provider_id)
        if adapter is None:
            raise DatasetSourceError(f"Unknown dataset provider: {provider_id}")
        return adapter

    def search(self, query, providers=None, limit=None, require_variables=True, claim=None):
        """Search selected providers; failures are returned, never hidden."""
        selected = providers or list(self._adapters)
        results = []
        errors = []
        max_results = int(limit or query.max_results or 5)
        for provider_id in selected:
            adapter = self._adapters.get(provider_id)
            if adapter is None:
                errors.append({"provider_id": provider_id, "error": "provider not registered"})
                continue
            try:
                candidates = adapter.search(query, limit=max_results)
            except DatasetSourceError as exc:
                errors.append({"provider_id": provider_id, "error": str(exc), "transient": True})
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                errors.append({"provider_id": provider_id, "error": str(exc), "transient": True})
                continue
            except Exception as exc:  # provider parsing bug must not hide the rest
                errors.append({
                    "provider_id": provider_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "transient": False,
                })
                continue
            for candidate in candidates:
                if not isinstance(candidate, DatasetCandidate):
                    errors.append({
                        "provider_id": provider_id,
                        "error": "adapter returned a non-candidate item",
                        "transient": False,
                    })
                    continue
                assessment = assess_candidate(
                    candidate, query, require_variables=require_variables
                )
                results.append({
                    "candidate": candidate.to_dict(),
                    "assessment": assessment,
                    "_candidate": candidate,
                })
        results.sort(
            key=lambda item: (
                item["assessment"]["decision"] != "accepted",
                -item["assessment"]["score"],
                item["candidate"]["provider_id"],
                item["candidate"]["dataset_id"],
            )
        )
        results = results[:max(1, max_results)]
        for item in results:
            item.pop("_candidate", None)
        return {"query": {
            "question": query.question, "field": query.field,
            "keywords": list(query.keywords), "variables": dict(query.variables),
        }, "candidates": results, "errors": errors}

    def _candidate_from_dict(self, candidate):
        if isinstance(candidate, DatasetCandidate):
            return candidate
        data = dict(candidate)
        data.setdefault("keywords", [])
        data.setdefault("metadata", {})
        data.setdefault("variables", {})
        data.setdefault("measurement_type", "unknown")
        data.setdefault("reliability", "unknown")
        return DatasetCandidate(**data)

    def fetch(self, candidate, cache_dir=None, refresh=False):
        """Download and parse a candidate, using a hash-verified cache if given."""
        candidate = self._candidate_from_dict(candidate)
        adapter = self.get(candidate.provider_id)
        directory = Path(cache_dir).expanduser() if cache_dir else self.cache_dir
        cache_meta = cache_raw = None
        if directory is not None:
            key = _cache_key(candidate.provider_id, candidate.dataset_id, candidate.url)
            provider_dir = directory / candidate.provider_id
            cache_meta = provider_dir / f"{key}.json"
            cache_raw = provider_dir / f"{key}.bin"
        if not refresh and cache_meta is not None and cache_meta.is_file() and cache_raw.is_file():
            try:
                meta = json.loads(cache_meta.read_text(encoding="utf-8"))
                raw = cache_raw.read_bytes()
                if (hashlib.sha256(raw).hexdigest() == meta.get("content_sha256")
                        and meta.get("url") == candidate.url):
                    payload = adapter.parse(
                        candidate, raw, retrieved_at=meta.get("retrieved_at"),
                        url=meta.get("url"),
                    )
                    payload.cache_hit = True
                    payload.cache_path = str(cache_raw)
                    return payload
            except (OSError, ValueError, DatasetSourceError):
                pass  # corrupt or incomplete cache entry: fetch again
        adapter._throttle()
        raw = adapter.download(candidate)
        retrieved_at = _utc_now()
        payload = adapter.parse(candidate, raw, retrieved_at=retrieved_at, url=candidate.url)
        if directory is not None:
            provider_dir = cache_meta.parent
            provider_dir.mkdir(parents=True, exist_ok=True)
            _raw_write(cache_raw, raw)
            _raw_write(cache_meta, json.dumps({
                "provider_id": candidate.provider_id,
                "dataset_id": candidate.dataset_id,
                "url": candidate.url,
                "retrieved_at": retrieved_at,
                "content_sha256": payload.content_sha256,
                "license": candidate.license,
                "attribution": candidate.attribution,
                "bytes": len(raw),
            }, indent=2, sort_keys=True).encode("utf-8"))
            payload.cache_hit = False
            payload.cache_path = str(cache_raw)
        return payload


def default_registry(cache_dir=None):
    """Return the built-in registry with working public adapters."""
    return DatasetRegistry(
        [UsgsNwisAdapter(), NasaExoplanetTAPAdapter()],
        cache_dir=cache_dir,
    )
