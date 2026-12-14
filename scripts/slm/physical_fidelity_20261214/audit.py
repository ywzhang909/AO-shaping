from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/debug/physical_fidelity_20261214"
REPORT = ROOT / "report/shape_trials/physical_fidelity_audit_20261214"
FROZEN = (
    "scripts/slm/target_phase_net_20261214/core.py",
    "scripts/slm/target_phase_net_20261214/calibrate.py",
    "scripts/slm/target_phase_net_20261214/model.py",
    "scripts/slm/target_phase_net_20261214/train.py",
    "scripts/slm/target_phase_net_20261214/evaluate.py",
    "scripts/slm/target_phase_bench_capture_20261209.py",
    "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
)


def quadrature_demo(grid: int, span: float = 800.0) -> dict[str, float | int]:
    """Integrate a known smooth CCD-plane irradiance, without a hardware model."""
    x = np.linspace(-span / 2, span / 2, grid)
    xx, yy = np.meshgrid(x, x)
    sigma = 70.0
    image = np.exp(-(xx * xx + yy * yy) / (2 * sigma**2))
    analytic = 2 * np.pi * sigma**2
    step = span / (grid - 1)
    integrated = np.trapezoid(np.trapezoid(image, x=x, axis=1), x=x)
    return {
        "grid": grid,
        "step_ccd_px": step,
        "cell_area_ccd_px2": step**2,
        "unweighted_sum": float(image.sum()),
        "integral_ccd_px2": float(integrated),
        "analytic_infinite_plane": float(analytic),
        "relative_integral_error": float(abs(integrated / analytic - 1)),
    }


def cv_demo() -> dict[str, float]:
    """A counterexample to general rank invariance after denominator changes."""
    return {
        "flat_core_mean": 15.0,
        "first_mean": 20.0,
        "first_std": 4.0,
        "second_mean": 40.0,
        "second_std": 5.0,
        "first_per_frame_cv": 4.0 / 20.0,
        "second_per_frame_cv": 5.0 / 40.0,
        "first_fixed_cv": 4.0 / 15.0,
        "second_fixed_cv": 5.0 / 15.0,
    }


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FROZEN}
    rows = [quadrature_demo(n) for n in (192, 221, 401, 801)]
    geometry_paths = (
        "data/model_in_loop_hw/bench_geometry.json",
        "data/model_in_loop_hw_pupil_20261202/bench_geometry.json",
        "data/model_in_loop_hw_shortloop_20261203/bench_geometry.json",
    )
    geometries = {
        p: json.loads((ROOT / p).read_text(encoding="utf-8")) for p in geometry_paths
    }
    payload = {
        "scope": "offline only; synthetic quadrature is not bench improvement",
        "frozen_sha256": hashes,
        "quadrature": rows,
        "cv_rank_counterexample": cv_demo(),
        "bench_geometry": geometries,
        "pupil_panel_area_fraction": float(np.pi * 262**2 / (1920 * 1200)),
        "psf_fwhm_ccd_px": [16, 13],
        "psf_sigma_ccd_px": [16 / 2.354820045, 13 / 2.354820045],
        "accepted_historical_comparison": {
            "model_ee": [0.10, 0.13],
            "bench_ee": [0.26, 0.32],
            "model_cv": [0.10, 0.20],
            "bench_cv": [0.59, 1.24],
            "model_to_bench_peak_ratio": [0.023, 0.061],
            "target_pearson_pair_order": [9, 28],
            "note": "Supplied verified historical facts; not rerun by this script",
        },
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for ax, title, model, bench in (
        (axes[0], "历史EE_ROI范围", (0.10, 0.13), (0.26, 0.32)),
        (axes[1], "历史核心区CV范围", (0.10, 0.20), (0.59, 1.24)),
    ):
        for i, (label, limits, color) in enumerate(
            (("模型", model, "#366a9c"), ("实测", bench, "#b15d36"))
        ):
            ax.plot([i, i], limits, color=color, linewidth=8, solid_capstyle="round")
            ax.text(
                i,
                limits[1],
                f"{limits[0]:.2f}-{limits[1]:.2f}",
                ha="center",
                va="bottom",
            )
        ax.set_xticks([0, 1], ["模型", "实测"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, bench[1] * 1.3)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[2].plot(
        [r["grid"] for r in rows],
        [r["unweighted_sum"] / r["analytic_infinite_plane"] for r in rows],
        "o-",
        label="无权求和/解析积分",
    )
    axes[2].plot(
        [r["grid"] for r in rows],
        [r["integral_ccd_px2"] / r["analytic_infinite_plane"] for r in rows],
        "o-",
        label="面积积分/解析积分",
    )
    axes[2].set(xlabel="单轴采样点数", ylabel="比值", title="合成数据采样审计")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.2)
    fig.savefig(REPORT / "figures/model_bench_sampling_20261214.png", dpi=170)
    plt.close(fig)
    logger.info(
        "Offline audit written to {}; frozen sources hashed: {}", OUT, len(hashes)
    )


if __name__ == "__main__":
    main()
