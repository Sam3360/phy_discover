"""Reproduce a known invariant-mass relation on a pinned CMS dimuon sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from phy_research import ResearchRepository, render_markdown, run_investigation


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


def mass_histogram(columns, lower=70.0, upper=115.0, bin_width=0.5):
    mass = np.sqrt(np.asarray(columns["M2"], dtype=float))
    edges = np.arange(lower, upper + bin_width / 2, bin_width)
    counts, edges = np.histogram(mass, bins=edges)
    peak_index = int(np.argmax(counts))
    peak_count = int(counts[peak_index])
    return {
        "variable": "dimuon invariant mass",
        "unit": "GeV",
        "range": [float(edges[0]), float(edges[-1])],
        "bin_width": float(bin_width),
        "total_events": int(mass.size),
        "events_in_range": int(counts.sum()),
        "peak_bin_center": (
            float((edges[peak_index] + edges[peak_index + 1]) / 2)
            if peak_count else None
        ),
        "peak_bin_count": peak_count,
        "bin_edges": edges.tolist(),
        "counts": counts.astype(int).tolist(),
    }


def render_mass_histogram_svg(summary):
    width, height = 800, 450
    left, right, top, bottom = 78, 28, 48, 72
    plot_width = width - left - right
    plot_height = height - top - bottom
    counts = summary["counts"]
    maximum = max(counts, default=0)
    y_max = max(1, int(math.ceil(maximum / 5) * 5))
    edges = summary["bin_edges"]
    bar_width = plot_width / len(counts)
    bars = []
    for index, count in enumerate(counts):
        x = left + index * bar_width
        bar_height = count / y_max * plot_height
        y = top + plot_height - bar_height
        bars.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width + 0.4:.2f}" '
            f'height="{bar_height:.2f}" fill="#2878b5"/>'
        )

    y_ticks = range(0, y_max + 1, max(1, y_max // 5))
    grid = []
    for tick in y_ticks:
        y = top + plot_height - tick / y_max * plot_height
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" stroke="#d8dee8"/>'
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="12">{tick}</text>'
        )

    x_ticks = []
    step = max(1, round(5 / summary["bin_width"]))
    for index in range(0, len(counts) + 1, step):
        x = left + index * bar_width
        x_ticks.append(
            f'<line x1="{x:.2f}" y1="{top + plot_height}" '
            f'x2="{x:.2f}" y2="{top + plot_height + 5}" stroke="#222"/>'
            f'<text x="{x:.2f}" y="{top + plot_height + 23}" text-anchor="middle" '
            f'font-size="12">{edges[index]:g}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Selected dimuon invariant-mass histogram">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="400" y="25" text-anchor="middle" font-size="17">'
        'Selected dimuon invariant-mass distribution</text>'
        + "".join(grid)
        + "".join(bars)
        + f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" '
        f'y2="{top + plot_height}" stroke="#222"/>'
        + "".join(x_ticks)
        + f'<text x="{left + plot_width / 2:.2f}" y="{height - 20}" '
        'text-anchor="middle" font-size="14">Invariant mass (GeV)</text>'
        + f'<text x="20" y="{top + plot_height / 2:.2f}" '
        'transform="rotate(-90 20 ' + f'{top + plot_height / 2:.2f})" '
        'text-anchor="middle" font-size="14">Events / 0.5 GeV</text>'
        '</svg>'
    )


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
    histogram = mass_histogram(dataset)
    svg_name = f"phy_research_{report['id']}_invariant_mass.svg"
    report["visualizations"] = [{
        "type": "histogram",
        "title": "Selected dimuon invariant-mass distribution",
        "file": svg_name,
        "description": (
            "Descriptive 0.5 GeV histogram of selected opposite-sign dimuon records; "
            "this is not a background-subtracted significance analysis."
        ),
        "summary": histogram,
    }]
    ResearchRepository(args.db).save_investigation(report)
    svg_path = args.out_dir / svg_name
    svg_path.write_text(render_mass_histogram_svg(histogram), encoding="utf-8")
    markdown_path = args.out_dir / f"phy_research_{report['id']}.md"
    json_path = args.out_dir / f"phy_research_{report['id']}.json"
    markdown = render_markdown(report)
    markdown += (
        "\n## Descriptive visualization\n\n"
        f"![Selected dimuon invariant-mass distribution]({svg_name})\n\n"
        f"Histogram range: {histogram['range'][0]:g}–{histogram['range'][1]:g} GeV; "
        f"bin width: {histogram['bin_width']:g} GeV; "
        f"{histogram['events_in_range']} of {histogram['total_events']} selected events "
        "fall in range.\n"
    )
    if histogram["peak_bin_center"] is not None:
        markdown += (
            f"The largest bin is centered at {histogram['peak_bin_center']:g} GeV "
            f"with {histogram['peak_bin_count']} events. This descriptive count is not "
            "a resonance-significance estimate.\n"
        )
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    print(f"Status: {report['status']}; gap assessment: {report['gap']['status']}")
    print(
        f"Analyzed {report['dataset']['rows']} selected events. "
        "The tested mass squared is derived from these same momenta; this is a consistency "
        "demonstration, not independent validation or a new discovery."
    )
    print(f"Saved {markdown_path}, {json_path}, and {svg_path}; run ID {report['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
