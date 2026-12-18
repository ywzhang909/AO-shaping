"""方孔单点诊断图：模型远场 vs 实测光斑（2026-12-18 路线 B 诊断几何）。

只读产物，不开设备。输出到 data/debug/hw_gs_square_scans/routeB_20261218/sides/，
不改动冻结判据，也不构成几何改判。图上每块面板都标注模型/实测属性，
均方根误差一类差异只作为诊断。

用法：
    .venv\\Scripts\\python.exe scripts/slm/render_square100_model_vs_measured_20261218.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIDE_DIR = REPO_ROOT / "data" / "debug" / "hw_gs_square_scans" / "routeB_20261218" / "sides"
SIDE100 = SIDE_DIR / "side_100"

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
plt.rcParams["font.sans-serif"] = CJK_FONTS
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200


def _load_measured() -> tuple[np.ndarray, dict]:
    with np.load(SIDE100 / "frame_000.npz", allow_pickle=False) as z:
        frame = np.asarray(z["frame"], dtype=np.float64)
        params = json.loads(str(z["params"]))
    return frame, params


def _model_field(pupil_phase: np.ndarray, camera_shape: tuple[int, int]) -> np.ndarray:
    """在记录网格上重建 GS 远场强度（傅里叶模平方），再双线性放大到相机尺度。

    只用于与实测口径对看的形状诊断：振幅取光瞳内均匀照明，与采集时
    ``hw_gs_square_scans`` 的模型侧定义一致。
    """
    h, w = pupil_phase.shape
    amp = np.ones_like(pupil_phase)
    field = np.fft.fftshift(np.fft.fft2(amp * np.exp(1j * pupil_phase)))
    intensity = np.abs(field) ** 2
    intensity = intensity / intensity.max()
    # 双线性放大到相机尺度，便于与实测同尺度比较（不改变形状信息）
    ys = np.linspace(0, h - 1, camera_shape[0])
    xs = np.linspace(0, w - 1, camera_shape[1])
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 2)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 2)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    n = intensity
    up = (
        n[np.ix_(y0, x0)] * (1 - fy) * (1 - fx)
        + n[np.ix_(y0 + 1, x0)] * fy * (1 - fx)
        + n[np.ix_(y0, x0 + 1)] * (1 - fy) * fx
        + n[np.ix_(y0 + 1, x0 + 1)] * fy * fx
    )
    return up


def _crop(center_y: float, center_x: float, half: int, shape: tuple[int, int]) -> tuple[slice, slice]:
    h, w = shape
    y0 = int(np.clip(round(center_y) - half, 0, h - 1))
    y1 = int(np.clip(round(center_y) + half, 1, h))
    x0 = int(np.clip(round(center_x) - half, 0, w - 1))
    x1 = int(np.clip(round(center_x) + half, 1, w))
    return slice(y0, y1), slice(x0, x1)


def main() -> int:
    frame, p = _load_measured()
    pupil_phase = np.load(SIDE100 / "pupil_phase.npy")
    model = _model_field(pupil_phase, frame.shape)

    box_cx = float(p["box_center_x"])
    box_cy = float(p["box_center_y"])
    box_side = float(p["box_side_px"])
    half = 200

    sy, sx = _crop(box_cy, box_cx, half, frame.shape)
    meas = frame[sy, sx]
    mfield = model[sy, sx]
    # 实测扣背景：中位数为底，避免把常数偏置画成光
    meas_bg = meas - np.median(meas)

    extent = [
        -half,
        half,
        half,
        -half,
    ]
    box = plt.Rectangle(
        (-box_side / 2, -box_side / 2),
        box_side,
        box_side,
        fill=False,
        ec="white",
        lw=1.2,
        ls="--",
        alpha=0.9,
    )

    fig = plt.figure(figsize=(12.6, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(meas_bg, cmap="inferno", extent=extent, vmin=0, vmax=np.percentile(meas_bg, 99.8))
    ax.add_patch(plt.Rectangle((-box_side / 2, -box_side / 2), box_side, box_side, fill=False, ec="cyan", lw=1.2, ls="--"))
    ax.set_title(
        f"实测远场（0.036 ms，整帧峰 {p['frame_peak']:.1f}）\nCV {p['cv']:.3f}   PIB {p['pib']:.3f}",
        fontsize=9.5,
    )
    ax.set_xlabel("相对框心 x / px", fontsize=8.5)
    ax.set_ylabel("相对框心 y / px", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="counts（扣中位背景）")

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(mfield, cmap="inferno", extent=extent, vmin=0, vmax=1.0)
    ax2.add_patch(plt.Rectangle((-box_side / 2, -box_side / 2), box_side, box_side, fill=False, ec="cyan", lw=1.2, ls="--"))
    ax2.set_title(
        f"GS 模型远场（同网格放大）\nCV {p['model_cv']:.3f}   PIB {p['model_pib']:.3f}",
        fontsize=9.5,
    )
    ax2.set_xlabel("相对框心 x / px", fontsize=8.5)
    ax2.set_ylabel("相对框心 y / px", fontsize=8.5)
    ax2.tick_params(labelsize=7.5)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label="归一化强度")

    ax3 = fig.add_subplot(gs[0, 2])
    prof_mx = meas_bg.mean(axis=0)
    prof_my = meas_bg.mean(axis=1)
    prof_gx = mfield.mean(axis=0)
    x_axis = np.arange(-half, -half + meas_bg.shape[1])
    ax3.plot(x_axis, prof_mx, color="#d95f02", lw=1.4, label="实测横向平均")
    ax3.plot(x_axis, prof_my, color="#7570b3", lw=1.2, ls="-.", label="实测纵向平均")
    ymax = max(float(prof_mx.max()), float(prof_my.max()))
    ax3.set_ylim(0, ymax * 1.35 + 1e-9)
    ax3.set_xlabel("相对框心 px", fontsize=8.5)
    ax3.set_ylabel("实测 counts", fontsize=8.5, color="#d95f02")
    ax3.tick_params(axis="y", labelcolor="#d95f02", labelsize=7.5)
    ax3.tick_params(axis="x", labelsize=7.5)
    ax3.grid(alpha=0.25, ls=":")
    ax3.axvspan(-box_side / 2, box_side / 2, color="cyan", alpha=0.08)
    axb = ax3.twinx()
    axb.plot(x_axis, prof_gx, color="#1b9e77", lw=1.1, ls="--", label="模型横向平均")
    axb.set_ylabel("模型归一化强度", fontsize=8.5, color="#1b9e77")
    axb.tick_params(axis="y", labelcolor="#1b9e77", labelsize=7.5)
    ax3.set_title(
        f"框内强度剖面\n框内质心偏移 ({p['box_centroid_offset_x']:+.1f}, {p['box_centroid_offset_y']:+.1f}) px",
        fontsize=9.5,
    )
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left", framealpha=0.9)

    fig.suptitle(
        f"方孔单点诊断（边长 {box_side:.0f} px，框心 ({box_cx:.0f}, {box_cy:.0f})，整帧峰 {p['frame_peak']:.1f} counts）："
        f"实测框内 PIB {p['pib']:.3f}、模型 {p['model_pib']:.3f}",
        fontsize=10.0,
        y=1.06,
    )
    out = SIDE_DIR / "model_vs_measured_side100_20261218.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    print(f"wrote {out.relative_to(REPO_ROOT)}")

    # 与方孔判读一致性自检：实测 PIB 远低于模型、框内偏移接近
    checks = {
        "cv_measured_higher": p["cv"] > p["model_cv"],
        "pib_measured_lower": p["pib"] < 0.2 * p["model_pib"],
        "offset_reported": abs(p["box_centroid_offset_x"]) < box_side and abs(p["box_centroid_offset_y"]) < box_side,
    }
    print("checks", json.dumps(checks, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
