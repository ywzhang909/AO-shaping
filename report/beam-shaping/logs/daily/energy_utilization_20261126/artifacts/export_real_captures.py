# -*- coding: utf-8 -*-
"""从归档原始 CCD 帧导出实拍证据图（只读原始文件，只写本目录 figures/）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FIG = HERE.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

EM = REPO / "data/debug/efficiency_match/20261123_050735Z/raw"
ABBA = REPO / "data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/captures"
ANALYSIS = REPO / "data/debug/efficiency_match/20261123_050735Z/analysis.json"

# 级次坐标取自 analysis.json，不手工估读；剖面沿相机 row 方向跨过 +1 / 0 / -1 级。
A = json.loads(ANALYSIS.read_text(encoding="utf-8"))
F0, FB, FS = A["frames"][0], A["frames"][1], A["frames"][2]
ZERO_ROW = float(F0["center"][0])
PLUS_ROW, PLUS_COL = (int(v) for v in FB["plus1_peak"])
MINUS_ROW, MINUS_COL = (int(v) for v in FB["minus1_peak"])
PROFILE_COL = PLUS_COL  # 1230，±1 级所在列；0 级中心 col≈1227
PROFILE_COLS = range(PROFILE_COL - 4, PROFILE_COL + 5)  # 9 列平均，降噪、三态同口径
PROFILE_ROWS = np.arange(1000, 1201)
NAVY, TEAL, ORANGE, GRAY = "#1f3a5f", "#2a9d8f", "#e76f51", "#7f8c8d"

OUTPUT_SIZES = {
    "fig6_real_efficiency_match.png": (1752, 580),
    "fig7_real_abba_frames.png": (1781, 492),
    "fig9_real_lobe_profile.png": (1635, 675),
    "fig10_real_col_profile.png": (1635, 675),
    "fig11_real_metric_windows.png": (2085, 624),
    "fig12_real_abba_profiles.png": (1935, 624),
}


def save(fig, name: str) -> None:
    # 固定画布为既有 PNG 的像素尺寸，避免中文注释长度改变宽高或宽高比。
    width, height = OUTPUT_SIZES[name]
    fig.set_size_inches(width / fig.dpi + 1e-9, height / fig.dpi + 1e-9)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=fig.dpi)
    plt.close(fig)
    print(f"wrote {name}")


def crop(arr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    return arr[y0:y1, x0:x1]


# 图6：同次效率匹配三态实拍（平相位 / 倾斜 / 整形），同一暗减与同一色标
dark = np.load(EM / "dark_library_0.04ms.npy").astype(np.float64)
states = [
    ("平相位帧（全零相位）", "0000_flat_pre.npy"),
    ("倾斜帧", "0001_blaze_grating.npy"),
    ("整形帧", "0002_shaping_target.npy"),
]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
vmax_em = 2100.0
for ax, (title, name) in zip(axs, states):
    frame = np.load(EM / name).astype(np.float64) - dark
    sub = crop(frame, 995, 1215, 1107, 1347)
    im = ax.imshow(sub, cmap="inferno", norm=LogNorm(vmin=1.0, vmax=vmax_em), interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.axvline(PROFILE_COL - 1107, color="cyan", lw=1.0, ls="--")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("同次效率匹配：三态实拍远场（暗减，统一色标 1–2100 相机数字计数；青色竖线为图 9 中 CCD 列 1230 的剖面取样位置）", fontsize=11)
fig.tight_layout()
save(fig, "fig6_real_efficiency_match.png")

# 图7：基线→候选→候选→基线交错四帧实拍，同一裁剪窗口与同一色标
stages = [
    ("0_A 基线首帧 · 目标区不均匀度 CV=1.897", "0_A.npz"),
    ("1_B 候选第 1 帧 · 目标区不均匀度 CV=1.862", "1_B.npz"),
    ("2_B 候选第 2 帧 · 目标区不均匀度 CV=1.843", "2_B.npz"),
    ("3_A 基线末帧 · 目标区不均匀度 CV=1.933", "3_A.npz"),
]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.3))
vmax_abba = 2200.0
for ax, (title, name) in zip(axs, stages):
    frame = np.load(ABBA / name)["frame"].astype(np.float64)
    sub = crop(frame, 1040, 1170, 1160, 1295)
    ax.imshow(sub, cmap="inferno", norm=LogNorm(vmin=1.0, vmax=vmax_abba), interpolation="nearest")
    # 目标区不均匀度统计窗口的外接框（原图 y=1068..1140, x=1191..1263）
    ax.add_patch(Rectangle((1191 - 1160, 1068 - 1040), 1263 - 1191 + 1, 1140 - 1068 + 1,
                           fill=False, edgecolor="cyan", linewidth=1.2, linestyle="--"))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("冻结基线 A / 训练集重拟合候选 B 交错四帧实拍（0.12 ms 非饱和，统一色标 1–2200 相机数字计数，虚线为目标区不均匀度统计窗口）", fontsize=11)
fig.tight_layout()
save(fig, "fig7_real_abba_frames.png")

# 图9：跨 +1 / 0 / -1 级的亮度剖面（沿相机 row，图 6 青色竖线处取样）
fig, ax = plt.subplots(figsize=(11, 4.6))
for (title, name), color in zip(states, (NAVY, TEAL, ORANGE)):
    frame = np.load(EM / name).astype(np.float64) - dark
    profile = frame[np.ix_(PROFILE_ROWS, np.fromiter(PROFILE_COLS, dtype=int))].mean(axis=1)
    ax.plot(PROFILE_ROWS, profile, color=color, lw=1.8, label=title)
for row, label, color in (
    (PLUS_ROW, f"目标 +1 级 · CCD 行={PLUS_ROW}", TEAL),
    (ZERO_ROW, f"零级残余 · CCD 行≈{ZERO_ROW:.1f}", NAVY),
    (MINUS_ROW, f"反向 −1 级 · CCD 行={MINUS_ROW}（弱残余）", ORANGE),
):
    ax.axvline(row, color=color, lw=1.0, ls=":")
    ax.text(row, 0.97, label, transform=ax.get_xaxis_transform(), rotation=90,
            va="top", ha="right", fontsize=9, color=color)
ax.set_xlim(int(PROFILE_ROWS[0]), int(PROFILE_ROWS[-1]))
ax.set_ylim(bottom=0)
ax.set_xlabel("CCD 行 (px)  —  图 6 中的竖直方向")
ax.set_ylabel("暗减后相机数字计数 counts（CCD 列 1226–1234 九列平均）")
ax.set_title("跨零级残余 / 目标 +1 级 / 反向 −1 级的亮度剖面（同次 0.04 ms 曝光，未归一化；级次坐标取自 analysis.json）", fontsize=12)
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "fig9_real_lobe_profile.png")

# 口径窗口几何：全部取自 analysis.json thresholds，不手工估读。
T = A["thresholds"]
R0 = float(T["r0_px"])     # F0 / G0 零级圆盘半径
R1 = float(T["r1_px"])     # ±1 级圆盘半径（旧口径闪耀级份额的三衍射级窗口）
SIDE = float(T["side_px"])  # 目标方框边长（PIB / eta_s 口径）
ZERO_COL = float(F0["center"][1])
# 分析脚本对 blaze/shaping 帧用插值中心；按各帧 reference_center 取，避免混用平相位中心。
BLAZE_CENTER_ROW = float(FB["reference_center"][0])
SHAPING_CENTER_ROW = float(FS["reference_center"][0])

# 图10：沿 col 的横向剖面（与图 9 的 row 剖面正交），三态同口径、同曝光
fig, ax = plt.subplots(figsize=(11, 4.6))
cols = np.arange(1080, 1381)
for (title, name), color in zip(states, (NAVY, TEAL, ORANGE)):
    frame = np.load(EM / name).astype(np.float64) - dark
    prof = frame[1102:1109, :][:, cols].mean(axis=0)
    ax.plot(cols, prof, color=color, lw=1.8, label=title)
ax.axvline(ZERO_COL, color=NAVY, lw=1.0, ls=":")
ax.text(ZERO_COL + 5, 0.30, f"零级残余 CCD 列≈{ZERO_COL:.1f}", transform=ax.get_xaxis_transform(),
        rotation=90, va="bottom", ha="left", fontsize=9, color=NAVY)
for left, right, label, color, y in (
    (ZERO_COL - R0, ZERO_COL + R0, f"平相位零级基准 F0 圆盘 r0={R0:g} px（目标级能量转移率 η 分母）", NAVY, 0.94),
    (ZERO_COL - SIDE / 2, ZERO_COL + SIDE / 2,
     f"目标方框 side={SIDE:g} px（目标框能量占比 PIB / 整形净增量率 η_s 分子）", TEAL, 0.83),
):
    ax.axvspan(left, right, color=color, alpha=0.10, lw=0)
    ax.text((left + right) / 2, y, label, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.5, color=color)
ax.set_xlim(int(cols[0]), int(cols[-1]))
ax.set_ylim(bottom=0)
ax.set_xlabel("CCD 列 (px)  —  与图 9 正交的横向方向")
ax.set_ylabel("暗减后相机数字计数 counts（CCD 行 1102–1108 七行平均）")
ax.set_title("三态横向亮度剖面：目标级能量转移率 η 圆盘口径 vs 目标框能量占比 PIB 方框口径（同次 0.04 ms 曝光，未归一化）", fontsize=12)
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "fig10_real_col_profile.png")

# 图11：三态各自剖面叠加其口径窗口——η 看平相位 F0 圆盘与倾斜 G1 圆盘，
# 旧口径闪耀级份额看倾斜帧三衍射级窗口，PIB / η_s 看目标方框。色带是一维剖面上的窗口穿越区间，
# 不是窗口积分本身；二维圆盘/方框的积分仍以 analysis.json 的 f0/g0/g1/gm1/s 为准。
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
windows = [
    ("平相位帧 · η 分母", "0000_flat_pre.npy",
     [(ZERO_ROW - R0, ZERO_ROW + R0, f"平相位零级基准 F0 圆盘 r0={R0:g}", NAVY)]),
    ("倾斜帧 · η 分子 / 同帧三级次总能量口径", "0001_blaze_grating.npy",
     [(PLUS_ROW - R1, PLUS_ROW + R1, f"目标 +1 级 G1 圆盘 r1={R1:g}", TEAL),
      (BLAZE_CENTER_ROW - R0, BLAZE_CENTER_ROW + R0, f"零级残余 G0 圆盘 r0={R0:g}", NAVY),
      (MINUS_ROW - R1, MINUS_ROW + R1, f"反向 −1 级 G(−1) 圆盘 r1={R1:g}", ORANGE)]),
    ("整形帧 · 目标框能量占比 PIB / 整形净增量率 η_s 口径", "0002_shaping_target.npy",
     [(SHAPING_CENTER_ROW - SIDE / 2, SHAPING_CENTER_ROW + SIDE / 2,
       f"目标方框 side={SIDE:g}", ORANGE)]),
]
for ax, (title, name, wins) in zip(axs, windows):
    frame = np.load(EM / name).astype(np.float64) - dark
    prof = frame[np.ix_(PROFILE_ROWS, np.fromiter(PROFILE_COLS, dtype=int))].mean(axis=1)
    ax.plot(PROFILE_ROWS, prof, color=NAVY, lw=1.7)
    # 窗口边界用竖线 + 顶部文字，不用半透明色带，避免三衍射级窗口重叠区混色误读。
    for idx, (left, right, label, color) in enumerate(wins):
        for edge in (left, right):
            ax.axvline(edge, color=color, lw=0.9, ls="--", alpha=0.8)
        y = 0.96 - idx * 0.085
        ax.text((left + right) / 2, y, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=color,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
    ax.set_title(title, fontsize=10)
    ax.set_xlim(1000, 1200)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("暗减后相机数字计数 counts（CCD 列九列平均）")
fig.suptitle("同一剖面上的三种口径窗口：目标级能量转移率 η 用零级残余圆盘 / 目标 +1 级圆盘，旧口径目标 +1 级份额用同帧三级次总能量，目标框能量占比 PIB 用目标方框\n"
             "（竖线为二维窗口在剖面上的穿越边界，不替代窗口积分；窗口参数取自 analysis.json 的 thresholds）",
             fontsize=10.5)
fig.tight_layout()
save(fig, "fig11_real_metric_windows.png")

# 图12：基线→候选→候选→基线交错四帧的 CCD 行 / 列双向剖面，叠加目标区不均匀度统计窗口外接框区间
mask = np.load(REPO / "data/debug/slm_transfer/ab_session_20261124/abba_core_mask_camera.npz")["mask"]
ys, xs = np.nonzero(mask)
MY0, MY1, MX0, MX1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
abba_rows = np.arange(1030, 1181)
abba_cols = np.arange(1150, 1301)
for ax, axis_name, coords, band, mask_lo, mask_hi in (
    (axs[0], "row", abba_rows, (1224, 1231), MY0, MY1),
    (axs[1], "col", abba_cols, (1101, 1108), MX0, MX1),
):
    axis_cn = "CCD 行" if axis_name == "row" else "CCD 列"
    for (title, name), color in zip(stages, (NAVY, TEAL, ORANGE, GRAY)):
        frame = np.load(ABBA / name)["frame"].astype(np.float64)
        if axis_name == "row":
            prof = frame[coords, band[0]:band[1]].mean(axis=1)
        else:
            prof = frame[band[0]:band[1], coords].mean(axis=0)
        ax.plot(coords, prof, color=color, lw=1.5, label=title.split(" · ")[0])
    ax.axvspan(mask_lo, mask_hi, color=TEAL, alpha=0.12, lw=0)
    for edge in (mask_lo, mask_hi):
        ax.axvline(edge, color=GRAY, lw=0.9, ls=":")
    ax.set_title(f"{axis_cn}方向剖面（目标区不均匀度统计窗口区间 {mask_lo}–{mask_hi}）", fontsize=11)
    ax.set_xlabel(f"{axis_cn} (px)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
axs[0].set_ylabel("相机数字计数 counts（交错四帧未暗减，7 px 带宽平均）")
fig.suptitle("冻结基线 A / 训练集重拟合候选 B 交错四帧双向亮度剖面：灰虚线为目标区不均匀度统计窗口外接框，判定以目标区不均匀度配对判据（paired_decision）为准", fontsize=10.5)
fig.tight_layout()
save(fig, "fig12_real_abba_profiles.png")
