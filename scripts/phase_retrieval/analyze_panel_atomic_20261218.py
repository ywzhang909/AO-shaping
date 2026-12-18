"""Analyze ``panel_atomic/1`` records (offline, no device).

Answers, for a set of captured panels, in the order the bench questions arise:

1. **Is the geometry stable across sessions?** Peak position of each session's
   frame, per panel SHA: the same panel recaptured after another session must
   land on the same peak.
2. **Is the light modulated at all?** The design's peak value and radial profile
   against the all-zero panel's. A zero order that is not moved keeps the
   control's peak and leaves the same share of energy in the core.
3. **Where did the light go?** The radial profile around the peak. A design that
   works pushes energy out of the zero-order core; one that does nothing leaves
   the all-zero profile. The profile is computed here from the ``.npy`` frame
   written beside each record, so it is always the same normalisation: positive
   part of the frame after median subtraction, share inside radius ``r`` of the
   peak. A record that carries a different profile is flagged, not quietly used.

The split of bright pixels into "inside/outside the projected pupil" is **not**
printed: the panel-to-frame pupil map has not been measured, so that split would
be invented. What is printed needs no map.

Everything printed here is a **diagnostic** on the raw frames. None of it is a
frozen-gate metric, and none of it may be quoted as shaping quality.

Usage
-----
::

    .venv\\Scripts\\python.exe scripts/phase_retrieval/analyze_panel_atomic_20261218.py \\
        data/debug/yan2026_phase_retrieval/panel_atomic/*/frame_median.json --json out/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts" / "phase_retrieval", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

from _panel_atomic import PanelError, load_panels, radial_profile


_PROFILE_FIELDS = ("r_le_10", "r_le_30", "r_le_80", "r_le_200")


def _profile_from_frame(rec: dict[str, Any]) -> tuple[dict[str, float] | None, str]:
    """Radial profile of the record's own frame, or ``(None, why)``.

    Recomputing from the pixels is what makes a comparison across sessions valid:
    a record's stored profile may have been produced by an older normalisation.
    """
    path = rec.get("frame_npy") or rec.get("frame_path")
    if not path:
        return None, "no frame path in the record"
    path = Path(path)
    if not path.is_file():
        path = Path.cwd() / path
    if not path.is_file():
        return None, f"frame not found: {path}"
    frame = np.asarray(np.load(path)).astype(np.float64)
    peak = rec.get("peak_yx")
    if frame.ndim != 2 or not peak:
        return None, "frame not 2-D or no peak"
    prof = radial_profile(frame, None, (float(peak[0]), float(peak[1])))
    return {k: float(prof[k]) for k in prof}, "recomputed from frame"


def _rows(panels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for label, rec in sorted(panels.items(), key=lambda kv: kv[1]["captured_at_utc"]):
        prof, prof_src = _profile_from_frame(rec)
        rows.append(
            {
                "label": label,
                "role": rec["label"],
                "kind": rec["panel_kind"],
                "session": rec["session"]["id"],
                "panel_sha256": rec["panel_sha256"][:16],
                "exposure_ms": rec["exposure_ms"],
                "peak_yx": rec["peak_yx"],
                "peak_value": round(float(rec["peak_value"]), 1),
                "frame_median": round(float(rec["frame_median"]), 1),
                "peak_spread_dx": (rec.get("peak_spread_px") or {}).get("dx"),
                "peak_spread_dy": (rec.get("peak_spread_px") or {}).get("dy"),
                "profile_source": prof_src,
                **{k: prof.get(k) if prof else None for k in _PROFILE_FIELDS},
            }
        )
    return rows


def _geometry(panels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per panel SHA: how far the peak lands from the same panel's other runs."""
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for rec in panels.values():
        by_sha.setdefault(rec["panel_sha256"], []).append(rec)
    out: dict[str, Any] = {}
    for sha, recs in by_sha.items():
        peaks = [tuple(r["peak_yx"]) for r in recs]
        entry: dict[str, Any] = {
            "panel_kind": recs[0]["panel_kind"],
            "sessions": len(recs),
            "session_ids": [r["session"]["id"] for r in recs],
            "peaks": peaks,
        }
        if len(recs) >= 2:
            ys = [p[0] for p in peaks]
            xs = [p[1] for p in peaks]
            entry["dx_px"] = max(xs) - min(xs)
            entry["dy_px"] = max(ys) - min(ys)
        out[sha[:16]] = entry
    return out


def _verdicts(panels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare each design against the zero-order control, on the peak alone.

    Only questions the raw frames answer without a panel-to-frame map: does the
    peak survive, and how much energy leaves the core around it. A zero order
    that is not moved keeps the all-zero panel's peak and profile.
    """
    latest = {}
    for rec in panels.values():
        kind = rec["panel_kind"]
        if (
            kind not in latest
            or rec["captured_at_utc"] > latest[kind]["captured_at_utc"]
        ):
            latest[kind] = rec
    out: dict[str, Any] = {"available_kinds": sorted(latest)}
    black = latest.get("black")
    prof_b = _profile_from_frame(black)[0] if black else None
    for kind in ("zerosquare", "gssquare", "design", "flat"):
        cand = latest.get(kind)
        if cand is None or black is None or prof_b is None:
            continue
        prof_c = _profile_from_frame(cand)[0]
        out[f"{kind}_vs_black"] = {
            "peak_value_ratio": round(
                float(cand["peak_value"]) / max(1e-9, float(black["peak_value"])), 3
            ),
            "peak_shift_dx": int(cand["peak_yx"][1]) - int(black["peak_yx"][1]),
            "peak_shift_dy": int(cand["peak_yx"][0]) - int(black["peak_yx"][0]),
            "r_le_30_delta": (
                None
                if prof_c.get("r_le_30") is None or prof_b.get("r_le_30") is None
                else round(float(prof_c["r_le_30"]) - float(prof_b["r_le_30"]), 3)
            ),
            "r_le_80_delta": (
                None
                if prof_c.get("r_le_80") is None or prof_b.get("r_le_80") is None
                else round(float(prof_c["r_le_80"]) - float(prof_b["r_le_80"]), 3)
            ),
            # Both numbers are relative to *this panel's* own brightest pixel, so
            # the delta answers only "did the energy around the peak spread".
            # It does not say the zero order stayed: that would need the light to
            # move, which shows up as peak_value_ratio shrinking, not in a delta
            # measured on a different centre.
            "note": (
                "peak_value_ratio < 1 means light left the peak; the profile deltas "
                "are relative to each frame's own peak, so they measure spreading, "
                "not whether the zero order moved"
            ),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("records", nargs="+", help="panel_atomic/1 json files")
    p.add_argument("--json", type=Path, default=None, help="write the summary here")
    args = p.parse_args(argv)
    try:
        panels = load_panels(args.records)
    except PanelError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    summary = {
        "schema": "panel_atomic_analysis/1",
        "rows": _rows(panels),
        "geometry": _geometry(panels),
        "verdicts": _verdicts(panels),
        "caveat": (
            "diagnostics only: EE/CV/Pearson of the frozen gate are different "
            "denominators and are not computed here"
        ),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
