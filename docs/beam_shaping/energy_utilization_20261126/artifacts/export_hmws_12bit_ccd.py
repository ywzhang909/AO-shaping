# -*- coding: utf-8 -*-
"""离线导出 12-bit 五点模态波前探测（HMWS）三点注入的暗减 a 帧（只读原始 npz，只写本报告 figures/）。

裁剪中心由 6 帧信号共同决定，6 张图共用同一 640×640 px 窗口与同一显示窗；
不重绘、不归一化到各自峰值，避免把样本误读成全帧或逐图拉伸后的图。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FIG = HERE.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SRC = REPO / "data/hmws_zernike_probe/20261126_053859Z"
CROP = 512  # 共同方形窗口边长（px），落在建议的 500–800 px 区间
DPI = 200
NAVY = "#1f3a5f"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def signal_center(frame: np.ndarray) -> tuple[float, float]:
    """单帧信号中位数中心：5% 峰值阈值，抗背景残留与孤立热像素。"""
    peak = float(np.max(frame))
    ys, xs = np.nonzero(frame > 0.05 * peak)
    if ys.size == 0:
        raise ValueError("no pixels above 5% peak threshold")
    return float(np.median(ys)), float(np.median(xs))


def name_for(noll: int, inject: float) -> str:
    tag = f"{abs(inject) * 100:.0f}"
    sign = "p" if inject >= 0 else "m"
    return f"hmws12_n{noll:02d}_{sign}{tag}.png"


def main() -> None:
    summary = json.loads((SRC / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((SRC / "probe_config.json").read_text(encoding="utf-8"))
    if not config["dark"]["matched"] or config["dark"]["entry"]["bit_depth"] != 12:
        raise ValueError("12-bit dark frame not strictly matched")
    if float(config["dark"]["entry"]["full_scale"]) != 4095.0:
        raise ValueError("unexpected full_scale")
    records = sorted(summary["records"], key=lambda r: (r["noll"], r["inject_rad"]))
    if len(records) != 6 or not all(r["valid"] for r in records):
        raise ValueError("expected 6 valid records")

    frames: list[tuple[dict, np.ndarray, np.ndarray]] = []
    for rec in records:
        with np.load(SRC / rec["frame_file"], allow_pickle=True) as z:
            meta = json.loads(str(z["meta"]))
            if not meta.get("dark_subtracted"):
                raise ValueError(f"{rec['frame_file']}: a frame is not dark-subtracted")
            if float(meta.get("full_scale", 0)) != 4095.0:
                raise ValueError(f"{rec['frame_file']}: unexpected full_scale")
            frame = np.asarray(z["a"], dtype=np.float64)
        frames.append((rec, frame, np.asarray(signal_center(frame)).reshape(1, 2)[0]))

    height, width = frames[0][1].shape
    centers = np.stack([c for _, _, c in frames])
    cy = int(round(float(np.median(centers[:, 0]))))
    cx = int(round(float(np.median(centers[:, 1]))))
    y0 = min(max(cy - CROP // 2, 0), height - CROP)
    x0 = min(max(cx - CROP // 2, 0), width - CROP)
    crops = [frame[y0:y0 + CROP, x0:x0 + CROP] for _, frame, _ in frames]

    # 统一显示窗 0–2000 counts，gamma=0.45 压动态范围：读出噪声 (~2 counts) 仍暗，
    # 衍射环与光斑翼可见；6 帧同窗、不做逐图归一化。
    vmin = 0.0
    vmax = float(np.ceil(max(float(np.max(c)) for c in crops) / 100.0) * 100.0)
    norm = PowerNorm(gamma=0.45, vmin=vmin, vmax=vmax)

    for (rec, _, _), crop in zip(frames, crops):
        fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=DPI)
        fig.patch.set_facecolor("white")
        ax.imshow(crop, cmap="inferno", norm=norm, interpolation="nearest")
        ax.set_axis_off()
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(NAVY)
            spine.set_linewidth(1.2)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.03)
        out = FIG / name_for(rec["noll"], rec["inject_rad"])
        fig.savefig(out, dpi=DPI, facecolor="white")
        plt.close(fig)
        print(f"wrote {out.name}: recovered={rec['recovered_rad']:.4f} rad")

    # 额外联片仅用于离线目视复核，PPT 使用上面 6 张单帧图。
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.1), dpi=140, constrained_layout=True)
    for ax, (rec, _, _), crop in zip(axes.ravel(), frames, crops):
        ax.imshow(crop, cmap="inferno", norm=norm, interpolation="nearest")
        ax.set_title(
            f"{'离焦模式 ' if rec['noll'] == 4 else '像散模式 ' if rec['noll'] == 5 else ''}"
            f"Noll {rec['noll']} · 注入系数 {rec['inject_rad']:+.1f} rad · "
            f"恢复系数 {rec['recovered_rad']:.4f} rad",
            fontsize=11,
            color=NAVY,
        )
        ax.set_axis_off()
    sm = plt.cm.ScalarMappable(norm=norm, cmap="inferno")
    sm.set_array([])
    fig.colorbar(
        sm, ax=axes, location="bottom", shrink=0.45, pad=0.02,
        label="暗减后相机数字计数（gamma 0.45，0–%d）" % int(vmax),
    )
    fig.suptitle(
        f"12 位五点模态波前探测（HMWS）· 0.08 ms · 暗减后 a 帧 · 共同裁剪 {CROP} px "
        f"（中心 CCD 行 {cy}，CCD 列 {cx}）",
        fontsize=13,
        color=NAVY,
    )
    out = FIG / "hmws12_contact_sheet.png"
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"wrote {out.name}: center=({cy},{cx}), crop={CROP}, window=({vmin:g},{vmax:g})")


if __name__ == "__main__":
    main()
