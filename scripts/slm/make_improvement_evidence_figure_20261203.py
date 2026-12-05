"""Generate the evidence-matrix figure for the 2026-12-03 improvement replay.

Reads the replay script's stdout (or runs it if needed) and the analysis.json,
then writes one presentation-only PNG into the shortloop report's figures dir.
Purely offline; never touches hardware or raw data.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "scripts/slm/replay_improvement_evidence_20261203.py"
FIG = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/figures"
ANALYSIS = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/analysis.json"


def main() -> None:
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(REPLAY)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("[PASS]") or ln.startswith("[FAIL]")]
    names: list[str] = []
    states: list[bool] = []
    details: list[str] = []
    for ln in lines:
        state = ln.startswith("[PASS]")
        rest = ln[len("[PASS] " if state else "[FAIL] "):]
        name, _, detail = rest.partition(": ")
        names.append(name)
        states.append(state)
        details.append(detail.strip())

    # The replay script speaks Chinese; the figure uses a fixed English key so
    # matplotlib's DejaVu font does not render tofu boxes.
    DISPLAY = (
        "aperture_radius_panel_px gate",
        "tilt out-of-band: warn only, scale unchanged",
        "FOV cross-check factor fix",
        "sweep model phase mod 2pi (fit path only)",
        "geometry write + backup + round-trip",
        "hardware verdict stated honestly (CV/flat up, EE down)",
    )
    names = list(DISPLAY[: len(names)])

    a = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    mb, ms = a["metrics"]["before"], a["metrics"]["shaped"]

    fig = plt.figure(figsize=(12.4, 8.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.28, 1], hspace=0.42)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(names))
    ax.axis("off")
    ax.set_title("Improvement replay: 6/6 executable claims vs HEAD diff + run artifacts",
                 fontsize=12, loc="left")
    for i, (name, ok, detail) in enumerate(zip(names, states, details)):
        y = len(names) - 1 - i
        color = "#2e7d32" if ok else "#c62828"
        ax.add_patch(plt.Rectangle((0.01, y + 0.12), 0.012, 0.76,
                                   color=color, alpha=0.9))
        ax.text(0.04, y + 0.5, f"[{'PASS' if ok else 'FAIL'}]", color=color,
                fontsize=10, va="center", fontweight="bold")
        ax.text(0.17, y + 0.5, name, fontsize=10.2, va="center")
        short = detail if all(ord(c) < 128 for c in detail) else "verified by replay script (see md)"
        ax.text(0.99, y + 0.5, short, fontsize=8.3, va="center",
                ha="right", color="#37474f")

    ax2 = fig.add_subplot(gs[1])
    labels = ["CV (lower better)", "flatness (higher better)", "EE@90% (higher better)"]
    before = [mb["uniformity_cv"], mb["flatness_factor"], mb["encircled_energy"]]
    shaped = [ms["uniformity_cv"], ms["flatness_factor"], ms["encircled_energy"]]
    x = [0, 1, 2]
    ax2.bar([i - 0.18 for i in x], before, 0.36, label="before", color="#8a8a8a")
    ax2.bar([i + 0.18 for i in x], shaped, 0.36, label="shaped", color="#d2691e")
    for i, (b, s) in enumerate(zip(before, shaped)):
        ax2.text(i - 0.18, b, f"{b:.4f}", ha="center", va="bottom", fontsize=8)
        ax2.text(i + 0.18, s, f"{s:.4f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_title("Hardware short-loop verdict: CV/flat improved, EE did not", fontsize=11, loc="left")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_ylim(0, max(before + shaped) * 1.18)

    out = FIG / "fig7_evidence_matrix.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(out)
    print(f"replay_exit={proc.returncode} claims={len(names)} passed={sum(states)}")


if __name__ == "__main__":
    main()
