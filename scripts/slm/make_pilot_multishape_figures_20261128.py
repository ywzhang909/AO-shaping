"""为 pilot 多形状 run 生成图文报告的配图（离线，只读落盘数据）。

五张图：

1. ``fig01_ccd_actual.png`` —— 实测 CCD 窗口图：目标掩膜 / 第 0 次迭代（seed）/
   第 10 次迭代后（final），逐形状一行。
2. ``fig02_iteration_evolution.png`` —— 逐迭代**模型预测**帧条带（实测只在
   seed/final 各采一次，中间迭代没有实拍）。
3. ``fig03_quality_curves.png`` —— 逐迭代整形质量（cv / target_pearson / ee_roi，
   模型侧）＋ 实测 seed/final 点（三帧均值 ± 标准差）。
4. ``fig04_diffopt_curves.png`` —— 平面相位 vs GS 初相起跑的可微优化 cv 曲线，
   含「追平闭环参照」的水平线与首次达标迭代。
5. ``fig05_pred_vs_measured.png`` —— final 帧模型预测 vs 实测三项指标柱图。

用法::

    python scripts/slm/make_pilot_multishape_figures_20261128.py \
        --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes \
        --out report/shape_trials/pilot_multishape_20261128/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(_SCRIPTS))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

from analyze_pilot_run_20261128 import (
    build_forward,
    load_run,
    measured_frame,
    objective_for,
    predict_frame,
)

SHAPES = ("square", "triangle", "circle", "star")
SHAPE_CN = {"square": "方框", "triangle": "三角", "circle": "圆", "star": "星"}
COLORS = {
    "square": "#1f77b4",
    "triangle": "#d62728",
    "circle": "#2ca02c",
    "star": "#9467bd",
}

_AVAILABLE = {face.name for face in font_manager.fontManager.ttflist}
_CJK = [name for name in ("Microsoft YaHei", "SimHei") if name in _AVAILABLE]
plt.rcParams["font.sans-serif"] = [*_CJK, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _log_img(image: np.ndarray) -> np.ndarray:
    """去背景后取 log1p：0 级亮斑与整形区域能在同一张图上共存。"""
    bg = float(np.median(image))
    return np.log1p(np.clip(np.asarray(image, dtype=np.float64) - bg, 0.0, None))


def _window_extent() -> tuple[float, float, float, float]:
    span = 110.0  # 221 采样点 × 2 px / 2
    return (-span, span, span, -span)


def _step_key(item: dict) -> tuple[int, int]:
    return int(item["block"]), int(item["iteration"])


def fig_ccd_actual(data: dict, out: Path) -> Path:
    """实测 CCD：目标掩膜 + seed + final。"""
    manifest = data["manifest"]
    labels = {entry["label"]: entry for entry in manifest}
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 12.2), constrained_layout=True)
    extent = _window_extent()

    for row, shape in enumerate(SHAPES):
        objective = objective_for(data["config"], shape)
        target = np.asarray(objective.target, dtype=np.float64)
        seed = measured_frame(data["captures"][f"{shape}_seed"])
        final = measured_frame(data["captures"][f"{shape}_final"])

        ax = axes[row, 0]
        ax.imshow(target, cmap="gray", extent=extent, origin="upper")
        ax.contour(
            objective.box,
            levels=[0.5],
            colors="#ffcc00",
            linewidths=0.9,
            extent=extent,
            origin="upper",
        )
        ax.set_title(f"{SHAPE_CN[shape]} · 目标掩膜", fontsize=10)
        ax.set_ylabel("相机窗口 y / px")

        ref_vmax = float(np.percentile(_log_img(final), 99.9))
        for col, (img, tag) in enumerate(
            ((seed, "seed（迭代 0）"), (final, "final（迭代 10 后）")), start=1
        ):
            ax = axes[row, col]
            log_img = _log_img(img)
            im = ax.imshow(
                log_img,
                cmap="inferno",
                extent=extent,
                origin="upper",
                vmin=0.0,
                vmax=ref_vmax,
            )
            ax.contour(
                objective.box,
                levels=[0.5],
                colors="#39d0ff",
                linewidths=0.9,
                extent=extent,
                origin="upper",
            )
            m = labels[f"{shape}_{'seed' if col == 1 else 'final'}"]["metrics"]
            ax.set_title(
                f"{tag}\ncv={m['cv']:.3f}  pearson={m['target_pearson']:.3f}"
                f"  ee={m['ee_roi']:.3f}",
                fontsize=9.5,
            )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="log1p(去背景计数)")

    for ax in axes[:, 0]:
        ax.set_xticks([])
    for ax in axes[:, 1:].ravel():
        ax.set_xlabel("相机窗口 x / px")

    fig.suptitle(
        "实测 CCD 窗口图（12-bit，0.2 ms，3 帧均值；蓝框=目标 box，显示为 log 刻度）",
        fontsize=12,
    )
    path = out / "fig01_ccd_actual.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def fig_iteration_evolution(data: dict, out: Path, device: str | None) -> Path:
    """逐迭代模型预测帧条带（明确标注：非实测）。"""
    forward = build_forward(data["config"], device)
    by_shape: dict[str, list[dict]] = {s: [] for s in SHAPES}
    for item in data["iterations"]:
        by_shape[str(item["shape"])].append(item)

    fig, axes = plt.subplots(4, 10, figsize=(13.6, 6.4), constrained_layout=True)
    extent = _window_extent()
    for row, shape in enumerate(SHAPES):
        items = sorted(by_shape[shape], key=_step_key)
        for col, item in enumerate(items):
            ax = axes[row, col]
            log_img = _log_img(predict_frame(forward, item["phase"]))
            ax.imshow(
                log_img,
                cmap="inferno",
                extent=extent,
                origin="upper",
                vmin=0.0,
                vmax=float(np.percentile(log_img, 99.9)),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(
                    f"块{int(item['block']) + 1}-步{int(item['iteration']) + 1}",
                    fontsize=8.6,
                )
            if col == 0:
                ax.set_ylabel(SHAPE_CN[shape], fontsize=11)
    fig.suptitle(
        "逐迭代模型预测帧（冻结物理预测模型重放 iterations.pkl 的相位；不是实测，窗口 220 px）",
        fontsize=12,
    )
    path = out / "fig02_iteration_evolution.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _frame_stats(entry: dict, key: str) -> tuple[float, float, float]:
    """三帧中位 + 到下/上界的距离（与 ``pilot_report.json`` 同口径）。"""
    values = [
        row[key] for row in entry.get("per_frame", []) if row.get(key) is not None
    ]
    if not values:
        value = float(entry["metrics"][key])
        return value, 0.0, 0.0
    median = float(np.median(values))
    return median, median - float(np.min(values)), float(np.max(values)) - median


def fig_quality_curves(run_dir: Path, data: dict, out: Path) -> Path:
    """逐迭代模型侧指标 + 实测 seed/final 点。"""
    analysis_path = run_dir / "offline_analysis.json"
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"缺少 {analysis_path}；先跑 analyze_pilot_run_20261128.py 再出图"
        )
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    by_shape: dict[str, list[dict]] = {s: [] for s in SHAPES}
    for item in analysis["iterations"]:
        by_shape[str(item["shape"])].append(item)
    labels = {entry["label"]: entry for entry in data["manifest"]}

    specs = (
        ("model_cv", "cv（越小越好）", "cv"),
        ("model_pearson", "target_pearson（越大越好）", "target_pearson"),
        ("model_ee_roi", "ee_roi（越大越好）", "ee_roi"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    for ax, (key, title, manifest_key) in zip(axes, specs, strict=True):
        for shape in SHAPES:
            items = sorted(by_shape[shape], key=_step_key)
            xs = list(range(1, len(items) + 1))
            ys = [float(d[key]) for d in items]
            ax.plot(
                xs,
                ys,
                marker="o",
                ms=3.4,
                lw=1.4,
                color=COLORS[shape],
                label=SHAPE_CN[shape],
            )
            seed_stats = _frame_stats(labels[f"{shape}_seed"], manifest_key)
            final_stats = _frame_stats(labels[f"{shape}_final"], manifest_key)
            for x, (median, down, up), marker in (
                (0, seed_stats, "s"),
                (11, final_stats, "D"),
            ):
                ax.errorbar(
                    [x],
                    [median],
                    yerr=[[down], [up]],
                    fmt=marker,
                    ms=6,
                    mfc="none",
                    mec=COLORS[shape],
                    capsize=2.5,
                    lw=1.1,
                )
        ax.axvline(5.5, color="#888888", lw=0.8, ls="--", alpha=0.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("迭代（0=seed 实测，1–5/6–10=两块模型，11=final 实测）")
        ax.set_xlim(-0.8, 11.8)
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].set_ylabel("指标值")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=False, ncol=2)
    fig.suptitle(
        "整形质量逐迭代曲线：实线=模型侧，空心方块/菱形=实测 seed/final（3 帧中位与极值）",
        fontsize=12,
    )
    path = out / "fig03_quality_curves.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def fig_diffopt_curves(run_dir: Path, out: Path) -> Path | None:
    """平面 vs GS 起跑的可微优化 cv 曲线。"""
    plane_path = run_dir / "diffopt_plane_accept1.json"
    gs_path = run_dir / "diffopt_gs_accept1.json"
    if not plane_path.exists() or not gs_path.exists():
        return None
    plane = json.loads(plane_path.read_text(encoding="utf-8"))
    gs = json.loads(gs_path.read_text(encoding="utf-8"))
    plane_by = {item["shape"]: item for item in plane["shapes"]}
    gs_by = {item["shape"]: item for item in gs["shapes"]}

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), constrained_layout=True)
    for ax, shape in zip(axes.ravel(), SHAPES, strict=True):
        ref = float(plane_by[shape]["reference_model_cv"])
        for payload, tag, color, ls in (
            (plane_by[shape], "平面起跑", "#1f77b4", "-"),
            (gs_by[shape], "GS 初相起跑", "#d62728", "--"),
        ):
            steps = payload["steps"]
            xs = [int(s["iteration"]) for s in steps]
            ys = [float(s["cv"]) for s in steps]
            ax.plot(xs, ys, color=color, lw=1.3, ls=ls, label=tag)
            reached = [x for x, y in zip(xs, ys) if y <= ref]
            if reached:
                ax.axvline(reached[0], color=color, lw=0.8, ls=":", alpha=0.7)
                ax.annotate(
                    f"{reached[0]} 步追平",
                    (reached[0], max(ys[0] * 0.5, ref * 3.0)),
                    color=color,
                    fontsize=8.5,
                    rotation=90,
                    va="bottom",
                )
        ax.axhline(ref, color="#444444", lw=1.0, ls="-.")
        ax.text(2, ref * 1.12, f"闭环参照 cv={ref:.3f}", fontsize=8.5, color="#444444")
        ax.set_yscale("log")
        ax.set_title(f"{SHAPE_CN[shape]}（200 步）", fontsize=10.5)
        ax.set_xlabel("迭代")
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=8.5, frameon=False)
    axes[0, 0].set_ylabel("模型侧 cv（log）")
    axes[1, 0].set_ylabel("模型侧 cv（log）")
    fig.suptitle(
        "从平面/GS 初相起跑的可微优化 cv 曲线（--accept-every 1；模型侧，非实测）",
        fontsize=12,
    )
    path = out / "fig04_diffopt_curves.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def fig_pred_vs_measured(run_dir: Path, out: Path) -> Path | None:
    """模型侧 vs 实测三项指标（final）对照柱图。"""
    analysis = run_dir / "offline_analysis.json"
    if not analysis.exists():
        return None
    data = json.loads(analysis.read_text(encoding="utf-8"))
    consistency = data["consistency"]

    specs = (
        ("target_pearson", "target_pearson（越大越好）"),
        ("cv", "cv（越小越好）"),
        ("ee_roi", "ee_roi（越大越好）"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), constrained_layout=True)
    width = 0.36
    x = np.arange(len(SHAPES))
    for ax, (key, title) in zip(axes, specs, strict=True):
        pred = [consistency[f"{s}_final"]["predicted_metrics"][key] for s in SHAPES]
        meas = [consistency[f"{s}_final"]["measured_metrics"][key] for s in SHAPES]
        first = ax is axes[0]
        ax.bar(
            x - width / 2,
            pred,
            width,
            label="模型预测" if first else None,
            color="#8fb9d9",
        )
        ax.bar(
            x + width / 2,
            meas,
            width,
            label="实测" if first else None,
            color="#e08a7a",
        )
        for xs, vals in ((x - width / 2, pred), (x + width / 2, meas)):
            for xi, val in zip(xs, vals):
                ax.text(xi, val, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, [SHAPE_CN[s] for s in SHAPES])
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
    axes[0].set_ylim(0.0, 1.18)
    axes[0].legend(loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(
        "final 帧：模型预测 vs 实测（同口径 ShapeObjective 指标）", fontsize=12
    )
    path = out / "fig05_pred_vs_measured.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="pilot run 目录")
    parser.add_argument("--out", required=True, help="配图输出目录")
    parser.add_argument("--device", default=None, help="物理预测模型推理设备（默认自动）")
    args = parser.parse_args(argv)

    run_dir = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_run(run_dir)
    made = [
        fig_ccd_actual(data, out),
        fig_iteration_evolution(data, out, args.device),
        fig_quality_curves(run_dir, data, out),
        fig_diffopt_curves(run_dir, out),
        fig_pred_vs_measured(run_dir, out),
    ]
    for path in made:
        if path is not None:
            print(f"写出：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
