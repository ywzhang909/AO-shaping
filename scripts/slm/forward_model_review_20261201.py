from __future__ import annotations

"""Reproduce the offline figures and source hashes for the ten-day review.

Run: python scripts/slm/forward_model_review_20261201.py
This script never imports hardware drivers or changes model checkpoints.
The narrative is hand-written; numbers in the direction figure come from JSON.
"""

import hashlib
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "report/shape_trials/forward_model_review_20261201"
REPORT = OUTPUT / "forward_model_review_20261201.md"
DIRECTION = ROOT / "report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.json"


def render_roadmap() -> None:
    """Draw the proposed sequence, explicitly distinct from measured results."""
    fig, ax = plt.subplots(figsize=(12, 5.8), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis("off")
    nodes = [
        (2, 4.6, "1  Command & observation contract\nPanel bytes / geometry / CCD units"),
        (6, 4.6, "2  Differential validation\nSame direction, multiple amplitudes"),
        (10, 4.6, "3  Local residual fitting\nLinear / quadratic / small MLP"),
        (10, 2.2, "4  Independent evaluation\nNew commands + new session"),
        (6, 2.2, "5  Device ABBA acceptance\nShape + energy + uncertainty"),
        (2, 2.2, "6  Promote or reject\nKeep measured best phase"),
    ]
    for x, y, text in nodes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10,
                bbox={"boxstyle": "round,pad=0.8", "fc": "#edf4f7", "ec": "#31647c"})
    for start, end in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]:
        x1, y1, _ = nodes[start]
        x2, y2, _ = nodes[end]
        dx, dy = x2 - x1, y2 - y1
        offset_x = np.sign(dx) * 1.8
        offset_y = np.sign(dy) * 0.55
        ax.annotate("", (x2 - offset_x, y2 - offset_y),
                    (x1 + offset_x, y1 + offset_y),
                    arrowprops={"arrowstyle": "->", "color": "#31647c", "lw": 1.8})
    ax.text(6, 0.65, "PROPOSED WORKFLOW — no new acquisition or model training in this review",
            ha="center", fontsize=11, color="#8b4232")
    fig.suptitle("From image agreement to a usable shaping gradient", fontsize=17)
    fig.savefig(OUTPUT / "figures/diagnosis_roadmap.png", dpi=180)
    plt.close(fig)


def render_evidence() -> dict[str, object]:
    """Recompute the normalized response spectrum from all six measured pairs."""
    data = json.loads(DIRECTION.read_text(encoding="utf-8"))
    names = ["E1", "E2", "E3", "M2"]
    gram = np.eye(4)
    pairs = data["decorrelation"]["empirical_pairs"] + data["decorrelation"]["bridge_pairs"]
    for pair in pairs:
        first, second = pair["pair"].split("_")
        i, j = names.index(first), names.index(second)
        gram[i, j] = gram[j, i] = pair["measured"]
    eigenvalues = np.linalg.eigvalsh(gram)[::-1]
    if eigenvalues.min() < -1e-8:
        raise ValueError("Pairwise response Gram matrix is not positive semidefinite")
    # Select the top-level pooled records, not the individual ABBA block records.
    pooled = data["directions"]
    cosines = [next(row["cosine_vs_predicted"] for row in pooled
                    if row["name"] == name) for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    axes[0].bar(["Geometry\nvalidation\n(n=6)", "PSF\nvalidation\n(n=6)",
                 "PSF\nindependent\n(n=3)"], [0.6200, 28.5928, 21.2960],
                color=["#999999", "#367e9a", "#439979"])
    axes[0].set(ylabel="Relative-L2 reduction (%)", ylim=(0, 35), title="A  Image fitting [S01, S02]")
    axes[0].text(0.03, 0.94, "Different endpoints; not a pooled effect",
                 transform=axes[0].transAxes, fontsize=8)
    axes[1].bar(names, cosines, color=["#367e9a", "#367e9a", "#bf6746", "#367e9a"])
    axes[1].set(ylim=(0, 1.1), ylabel="Measured vs predicted cosine",
                title="B  Local directions [S08]")
    for i, value in enumerate(cosines):
        axes[1].text(i, value + 0.025, f"{value:.3f}", ha="center")
    axes[2].bar(range(1, 5), eigenvalues / eigenvalues.sum(), color="#367e9a")
    axes[2].set(xticks=range(1, 5), xlabel="Component", ylabel="Normalized Gram energy fraction",
                title="C  Direction redundancy [S08]")
    axes[2].text(0.08, 0.93, f"Top 2: {sum(eigenvalues[:2]) / sum(eigenvalues):.2%}\nNot a strict rank-2 claim",
                 transform=axes[2].transAxes, va="top", fontsize=9)
    fig.suptitle("Image fit, derivative agreement and redundancy are separate tests", fontsize=14)
    fig.savefig(OUTPUT / "figures/evidence_summary.png", dpi=180)
    plt.close(fig)
    return {"source": DIRECTION.relative_to(ROOT).as_posix(), "directions": names,
            "gram": gram.tolist(), "eigenvalues_descending": eigenvalues.tolist(),
            "singular_values_descending": np.sqrt(np.maximum(eigenvalues, 0)).tolist(),
            "top_two_normalized_energy_fraction": float(sum(eigenvalues[:2]) / sum(eigenvalues)),
            "pooled_cosines": cosines,
            "limitation": "Normalized response geometry only; no noise-based rank threshold or cross-session CI."}


def source_manifest() -> list[dict[str, str]]:
    """Hash cited source files; missing references fail rather than disappearing."""
    text = REPORT.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)]+)\)", text)
    paths = {Path(__file__).resolve(), REPORT}
    for target in targets:
        if target.startswith(("https://", "http://", "#")):
            continue
        path = (OUTPUT / target.split("#", 1)[0]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Source outside repository: {path}")
        if path.suffix not in {".png", ".json"} or not path.is_relative_to(OUTPUT):
            paths.add(path)
    return [{"path": path.relative_to(ROOT).as_posix(),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(paths)]


def main() -> None:
    for child in ("figures", "artifacts"):
        (OUTPUT / child).mkdir(parents=True, exist_ok=True)
    render_roadmap()
    spectrum = render_evidence()
    (OUTPUT / "artifacts/direction_spectrum.json").write_text(
        json.dumps(spectrum, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_path = OUTPUT / "artifacts/source_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text("{}\n", encoding="utf-8")
    manifest = {"scope": "2026-11-22 through 2026-12-01; selected source audit, not raw-frame reanalysis",
                "hardware_used": False, "sources": source_manifest()}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Rendered two figures and audited {} sources in {}", len(manifest["sources"]), OUTPUT)


if __name__ == "__main__":
    main()
