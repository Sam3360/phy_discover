"""Reproduce a known invariant-mass relation on a pinned CMS dimuon sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from phy_research import render_markdown, run_investigation


_COMMIT = "df42c4f61b89e358e3033f355a96ca5c02f4838e"
_DATA_URL = f"https://github.com/Mmiglio/MAPD2021/tree/{_COMMIT}/datasets/lecture2/dimuon"
_NOTEBOOK_URL = f"https://github.com/Mmiglio/MAPD2021/blob/{_COMMIT}/notebooks/Lecture2.ipynb"
_UNITS = {name: "GeV^2" for name in ("M2", "E2", "px2", "py2", "pz2")}


def prepare_dataset(paths):
    columns = {name: [] for name in _UNITS}
    raw_digest = hashlib.sha256()
    total_events = selected_events = invalid_mass_squared = 0
    files = []

    for path in paths:
        path = Path(path)
        payload = path.read_bytes()
        events = json.loads(payload)
        if not isinstance(events, list):
            raise ValueError(f"{path} must contain a JSON list of event records")
        raw_digest.update(path.name.encode("utf-8") + b"\0")
        raw_digest.update(payload)
        files.append(path.name)
        total_events += len(events)

        for event in events:
            if event.get("sample") != "data":
                raise ValueError(f"{path} contains a non-data event; use data_*.json, not mc_*.json")
            muons = event.get("Muons", [])
            if (event.get("nMuon") != 2 or len(muons) != 2
                    or muons[0].get("charge") == muons[1].get("charge")):
                continue
            selected_events += 1
            energy = sum(float(muon["E"]) for muon in muons)
            px = sum(float(muon["px"]) for muon in muons)
            py = sum(float(muon["py"]) for muon in muons)
            pz = sum(float(muon["pz"]) for muon in muons)
            values = {
                "E2": energy * energy,
                "px2": px * px,
                "py2": py * py,
                "pz2": pz * pz,
            }
            values["M2"] = values["E2"] - values["px2"] - values["py2"] - values["pz2"]
            if not all(math.isfinite(value) for value in values.values()) or values["M2"] < 0:
                invalid_mass_squared += 1
                continue
            for name, value in values.items():
                columns[name].append(value)

    if not columns["M2"]:
        raise ValueError("No valid opposite-charge dimuon records were selected")
    provenance = {
        "source_title": "CMS 2010 dimuon data subset distributed with University of Padua MAPD2021",
        "source_url": _DATA_URL,
        "citation_url": _NOTEBOOK_URL,
        "repository_commit": _COMMIT,
        "raw_files": files,
        "raw_files_sha256": raw_digest.hexdigest(),
        "event_rows": total_events,
        "selected_opposite_charge_dimuons": selected_events,
        "invalid_mass_squared_rows": invalid_mass_squared,
        "selection": "nMuon == 2 and opposite-sign muons, following the source notebook",
        "transformation": (
            "Sum the two four-momenta and compute M2 = E2 - px2 - py2 - pz2; "
            "all squared quantities are in GeV^2."
        ),
        "independent_validation": False,
        "independence_reason": (
            "M2 was algebraically computed from the same total four-momentum components "
            "tested by the equation."
        ),
    }
    return {name: np.asarray(values, dtype=float) for name, values in columns.items()}, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Dataset files and source notebook: {_DATA_URL} ; {_NOTEBOOK_URL}",
    )
    parser.add_argument("datasets", nargs="+", type=Path, help="local CERN/MAPD2021 data_*.json files")
    parser.add_argument("--db", default="phy_research.sqlite3")
    parser.add_argument("--out-dir", type=Path, default=Path("research-cern-dimuon"))
    args = parser.parse_args(argv)
    try:
        dataset, provenance = prepare_dataset(args.datasets)
        report = run_investigation(
            "Reproduce the known four-momentum invariant-mass relation on selected CMS dimuon records.",
            field="particle physics",
            dataset=dataset,
            units=_UNITS,
            outputs=["M2"],
            dataset_provenance=provenance,
            database=args.db,
            seed=31,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = args.out_dir / f"phy_research_{report['id']}.md"
    json_path = args.out_dir / f"phy_research_{report['id']}.json"
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    print(f"Status: {report['status']}; gap assessment: {report['gap']['status']}")
    print(
        f"Analyzed {report['dataset']['rows']} selected events. "
        "The tested mass squared is derived from these same momenta; this is a consistency "
        "demonstration, not independent validation or a new discovery."
    )
    print(f"Saved {markdown_path} and {json_path}; run ID {report['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
