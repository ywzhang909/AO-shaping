"""刀口第四次复测（v4）扫描结果三联图：半平面剖面 / 窗口能量叠加 / 焦点光斑。

只读产物，不开设备。输入为设备轮目录下的 ``pupil_knife_v4_profiles.json``
（三档窗口能量剖面，已扣零级）与 ``manifest.json``（含冻结判据与门控结论）。
剖面叠加与光斑缩略图一律标为诊断口径，不构成对 G1′–G6′/V1–V8 的改判。

用法：
    .venv\\Scripts\\python.exe scripts/slm/render_pupil_knife_v4_three_panel_20261218.py \\
        --run-dir data/debug/pupil_knife_v4_replan_20261218/device_<UTC时间戳>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
plt.rcParams["font.sans-serif"] = CJK_FONTS
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HALF_COLORS = {32: "#1b9e77", 96: "#d95f02", 160: "#7570b3"}


def _segments(prof: dict) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[str, np.ndarray, np.ndarray]]]:
    halves = [int(h) for h in prof["halves"]]
    x_xs = np.asarray(prof["x_xs"], dtype=np.float64)
    y_xs = np.asarray(prof["y_xs"], dtype=np.float64)
    wx = [("x", x_xs, np.asarray(prof["x_profiles"][str(h)], dtype=np.float64)) for h in halves]
    wy = [("y", y_xs, np.asarray(prof["y_profiles"][str(h)], dtype=np.float64)) for h in halves]
    return wx, wy


def _spot_panel(run_dir: Path, manifest: dict) -> tuple[np.ndarray, tuple[float, float]] | None:
    """取平场参考帧并给出光斑质心（诊断用，仅作焦点光斑缩略图）。"""
    ref = (manifest.get("references") or {}).get("flat_start") or {}
    rel = ref.get("frame") or "references/flat_start.npy"
    p = run_dir / str(rel)
    if not p.is_file():
        return None
    a = np.asarray(np.load(p), dtype=np.float64)
    # 背景取中位数的 3 倍作为阈值，避开相机偏置与本底
    mask = a > max(3.0 * float(np.median(a)), float(np.percentile(a, 99.5)) * 0.05)
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    w = a[ys, xs]
    cy = float((ys * w).sum() / w.sum())
    cx = float((xs * w).sum() / w.sum())
    return a, (cy, cx)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="设备轮输出目录")
    ap.add_argument("--out", default=None, help="默认写到 run-dir/knife_v4_three_panel.png")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    prof = json.loads((run_dir / "pupil_knife_v4_profiles.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    wx, wy = _segments(prof)
    result_file = run_dir / str(manifest.get("result_file") or "pupil_knife_v4_result.json")
    res = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else {}
    gates = res.get("gates", {})
    fit = res.get("fit_diag", {}).get("base", {})
    half_widths = tuple(int(h) for h in prof["halves"])

    fig = plt.figure(figsize=(13.4, 6.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.26)
    gs_left = gs[0, 0].subgridspec(2, 1, hspace=0.34)
    gs_mid = gs[0, 1].subgridspec(2, 1, hspace=0.34)
    gs_right = gs[0, 2].subgridspec(2, 1, height_ratios=[0.9, 1.0], hspace=0.28)

    # 左列：x、y 半平面剖面（各自按峰值归一）；中列：同轴三档窗口能量（不归一）
    for row, axis in enumerate(("x", "y")):
        ax = fig.add_subplot(gs_left[row, 0])
        axr = fig.add_subplot(gs_mid[row, 0])
        xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
        for h in half_widths:
            E = np.asarray(prof[f"{axis}_profiles"][str(h)], dtype=np.float64)
            col = HALF_COLORS.get(h, "#666666")
            ax.plot(xs, E / float(np.max(E)) if float(np.max(E)) > 0 else E, lw=1.3, color=col, label=f"半宽 {h} px")
            axr.plot(xs, np.clip(E, 0.0, None), lw=1.0, color=col, label=f"半宽 {h} px")
        ax.set_ylabel(f"{axis} 轴归一化窗口能量", fontsize=8.5)
        ax.set_xlabel("刀口边缘位置（相机像素）", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.22, ls=":")
        if fit:
            ax.set_title(
                f"{axis} 轴半平面剖面（R={float(fit.get('R', float('nan'))):.1f} px，"
                f"s={float(fit.get('s', float('nan'))):.1f} px）",
                fontsize=8.8,
            )
        else:
            ax.set_title(f"{axis} 轴半平面剖面", fontsize=8.8)
        axr.set_ylabel("窗口能量（相机计数·帧）", fontsize=8.0)
        axr.set_xlabel("刀口边缘位置（相机像素）", fontsize=8.5)
        axr.tick_params(labelsize=7.5)
        axr.grid(alpha=0.22, ls=":")
        axr.set_title(f"{axis} 轴三档窗口能量（未归一）", fontsize=8.8)
        if row == 0:
            ax.legend(fontsize=7.0, loc="lower right", framealpha=0.9)

    # 右列上：冻结门控结论（带框）；右列下：平场焦点光斑
    axg = fig.add_subplot(gs_right[0, 0])
    axg.axis("off")
    axg.set_title("冻结门控结论", fontsize=8.8)
    lines: list[tuple[str, str]] = [
        (f"{'通过' if ok else '未通过'}  {name}", "#1a7f37" if ok else "#b42318")
        for name, ok in gates.items()
    ]
    lines.append((f"V2 判据：{'已判定' if res.get('criteria_judged') else '未判定'}", "#666666"))
    lines.append((f"结论：{res.get('verdict', '（无）')}", "#444444"))
    for finfo in ("R", "s", "se_R", "rms_frac"):
        if fit and finfo in fit:
            lines.append((f"拟合 {finfo}={float(fit[finfo]):.4g}", "#444444"))
    # 按行渲染结论（旧的多行文本块已移除）：未通过标红、通过标绿
    row_h = min(0.115, 0.86 / max(len(lines), 1))
    box_top, box_h = 0.98, row_h * len(lines) + 0.08
    axg.add_patch(plt.Rectangle(
        (0.0, box_top - box_h), 0.99, box_h, transform=axg.transAxes,
        fc="#f7f7f7", ec="#bbbbbb", lw=0.8, zorder=0,
    ))
    ytxt = box_top - 0.045
    for txt, col in lines:
        axg.text(0.04, ytxt, txt, va="top", ha="left", fontsize=6.9,
                 color=col, transform=axg.transAxes)
        ytxt -= row_h

    axs = fig.add_subplot(gs_right[1, 0])
    spot = _spot_panel(run_dir, manifest)
    if spot is not None:
        frame, (cy, cx) = spot
        half = 120
        y0 = max(0, int(round(cy)) - half)
        x0 = max(0, int(round(cx)) - half)
        crop = frame[y0: y0 + 2 * half, x0: x0 + 2 * half]
        im = axs.imshow(crop, cmap="inferno", origin="upper")
        axs.set_title(f"平场焦点光斑（质心 {cx:.0f}, {cy:.0f}；±{half} px，诊断）", fontsize=8.6)
        n = crop.shape[0]
        axs.set_xticks([0, n // 2, n - 1])
        axs.set_yticks([0, n // 2, n - 1])
        axs.set_xticklabels([str(x0), str(x0 + n // 2), str(x0 + n - 1)])
        axs.set_yticklabels([str(y0), str(y0 + n // 2), str(y0 + n - 1)])
        axs.tick_params(labelsize=7.0)
        axs.set_xlabel("相机 x（像素）", fontsize=8.0)
        axs.set_ylabel("相机 y（像素）", fontsize=8.0)
        fig.colorbar(im, ax=axs, fraction=0.046, pad=0.03, label="counts")
    else:
        axs.axis("off")
        axs.text(0.05, 0.5, "未找到平场参考帧", fontsize=8.0)

    fig.suptitle(
        "刀口第四次复测：半平面窗口能量剖面、三档窗口叠加与平场焦点光斑（左中两列为诊断口径，判定以冻结门控表为准）",
        fontsize=10.0,
        y=1.0,
    )
    out = Path(args.out) if args.out else run_dir / "knife_v4_three_panel.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.16)
    print(f"wrote {out}")
    print(json.dumps({"gates": gates, "fit": fit, "verdict": res.get("verdict")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
