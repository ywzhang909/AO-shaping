# -*- coding: utf-8 -*-
"""从 artifacts/data.json 生成图文报告所需图表 (只读 data.json, 写 figures/)。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)
D = json.loads((HERE / "data.json").read_text(encoding="utf-8"))

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
NAVY, TEAL, ORANGE, RED, GRAY = "#1f3a5f", "#2a9d8f", "#e76f51", "#c0392b", "#7f8c8d"


def save(fig, name: str) -> None:
    # 固定画布为既有 PNG 的像素尺寸：新增的中文注释不应改变宽高或宽高比。
    width, height = OUTPUT_SIZES[name]
    fig.set_size_inches(width / fig.dpi + 1e-9, height / fig.dpi + 1e-9)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=fig.dpi)
    plt.close(fig)
    print("wrote", name)


OUTPUT_SIZES = {
    "fig1_eta_compare.png": (1027, 559),
    "fig2_f0_breakdown.png": (1027, 325),
    "fig3_efficiency_match.png": (923, 533),
    "fig4_pib.png": (1592, 596),
    "fig5_abba_cv.png": (1027, 584),
}


# 图1: 三探针 eta 对比 (新口径 vs 旧口径), 标饱和/合格
# 横坐标写探测实验参数, 不写日期/探针编号 (真源: 各 probe summary.json 的 config)
probes = D["probes"]
axes_cfg = D["probe_axes"]
labels = [axes_cfg[p["name"]]["x"] for p in probes]
eta = [p["eta_pct"] for p in probes]
old = [{"probe_real_20261121": 2.06, "probe_real_20261121_0p1ms": 0.0,
        "probe_real_20261123_gate": 39.78}[p["name"]] for p in probes]
x = range(len(labels))
w = 0.36
fig, ax = plt.subplots(figsize=(8, 4.4))
b1 = ax.bar([i - w / 2 for i in x], eta, w, label="目标级能量转移率 η（目标级÷平相位零级基准）", color=NAVY)
b2 = ax.bar([i + w / 2 for i in x], old, w, label="旧口径目标 +1 级份额（E_blaze 目标 +1 级窗口能量÷S3 同帧三级次总能量）", color=ORANGE)
for i, p in enumerate(probes):
    tag = []
    if p["saturated"]:
        tag.append("饱和")
    if p["qualified"]:
        tag.append("合格")
    if tag:
        ax.text(i - w / 2, eta[i] + 1, " / ".join(tag), ha="center", va="bottom",
                fontsize=8, color=RED if p["saturated"] else TEAL)
    ax.text(i - w / 2, eta[i] / 2, f"{eta[i]:.2f}%", ha="center", va="center",
            fontsize=9, color="white" if eta[i] > 8 else NAVY, fontweight="bold")
    ax.text(i + w / 2, old[i] / 2, f"{old[i]:.2f}%", ha="center", va="center",
            fontsize=9, color="white" if old[i] > 8 else NAVY, fontweight="bold")
ax.set_xticks(list(x), labels)
ax.set_xlabel("探测参数：光栅周期 16 px（图样参数 P16）/ x 轴 / 历史 2π 灰度 993 / 曝光（有效值）")
ax.set_ylabel("目标级能量转移率 (%)")
ax.set_title("图1  空间光调制器倾斜效率：主口径 vs 旧口径（横轴为探测参数）")
ax.legend(fontsize=9)
ax.set_ylim(0, 45)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "fig1_eta_compare.png")

# 图2: 合格探针 F0 能量去向分解 (堆叠条)
p = probes[2]
parts = [p["eta_pct"], p["zero_residual_pct"], p["unaccounted_pct"]]
names = ["目标级能量转移率 η\n19.27%", "零级残余\n29.18%", "+1/0/−1 三级次窗口之外\n（三窗未计入）51.54%"]
colors = [TEAL, NAVY, GRAY]
fig, ax = plt.subplots(figsize=(8, 2.6))
left = 0
for val, name, col in zip(parts, names, colors):
    ax.barh(0, val, left=left, color=col, height=0.5)
    ax.text(left + val / 2, 0, name, ha="center", va="center", fontsize=9,
            color="white", fontweight="bold")
    left += val
ax.set_xlim(0, 100)
ax.set_yticks([])
ax.set_xlabel("平相位零级基准 F0 的去向 (%)")
ax.set_title("图2  合格探针（2026-11-23）的平相位零级基准 F0 能量分解")
ax.spines[["top", "right", "left"]].set_visible(False)
save(fig, "fig2_f0_breakdown.png")

# 图3: 效率匹配口径 eta_d vs eta_s (带判定)
em = D["efficiency_match"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
vals = [em["eta_d_pct"], em["eta_s_pct"]]
bars = ax.bar(["倾斜转移率 η_d\n（目标级 G1÷F0）", "整形净增量率 η_s\n（(S−S0)÷F0）"], vals,
              color=[TEAL, ORANGE], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + (1 if v >= 0 else 3),
            f"{v:.2f}%", ha="center", va="bottom" if v >= 0 else "top",
            fontsize=11, fontweight="bold",
            color="white" if v < 0 else "black")
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("同一平相位零级基准 F0 圆盘口径下的利用率 (%)")
ax.set_title("图3  效率匹配实验：倾斜 vs 整形（趋势参考，数据不足，不可判定）")
ax.text(0.5, 0.05, "判定：数据不足，不可判定；漂移>1 轮、目标 +1 级 G1 组内标准差（SD）超限、能量检查越界",
        transform=ax.transAxes, ha="center", fontsize=8, color=RED)
ax.set_ylim(-25, 65)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "fig3_efficiency_match.png")

# 图4: PIB 随目标边长变化 (两组曝光), 饱和点标红;
# 右栏补充 PIB 与 0 级光斑能量的量级对照 (不同分母, 不做逐尺寸配对)
zref = D["zero_order_refs"]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6),
                              gridspec_kw={"width_ratios": [1.65, 1]})
for grp in D["pib"]:
    pts = grp["points"]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    col = NAVY if grp["exposure_ms"] == 20.0 else ORANGE
    ax.plot(xs, ys, "-o", color=col, ms=4,
            label=f"{grp['group']} ({grp['exposure_ms']:.0f} ms)")
    sx = [p[0] for p in pts if p[2]]
    sy = [p[1] for p in pts if p[2]]
    ax.scatter(sx, sy, s=70, facecolors="none", edgecolors=RED, zorder=5,
               label="饱和点" if grp["exposure_ms"] == 20.0 else None)
ax.set_xlabel("目标方框边长 (px)")
ax.set_ylabel("目标框能量占比 PIB = 方框内能量 / 整帧能量 (%)")
ax.set_title("(a) 目标框能量占比 PIB 随方框尺寸增长（整帧口径）")
ax.legend(fontsize=9, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)

# 零级残余能量参照: 器件地板为同帧三级次总能量窗口归一, 探针残余为 F0 归一, PIB 为整帧归一
ref_names = [
    "目标框能量占比 PIB @1800 px\n20 ms · 整帧",
    "零级残余/F0\n周期 16 px 图样 P16 · 0.02 ms 探针",
    "器件零级地板 eta0\nP=32 · 同帧三级次总能量口径归一",
    "零级地板（历史 2π 灰度 993）\n同帧三级次总能量口径归一",
]
ref_vals = [zref["pib_1800px_pct"], zref["probe_zero_residual_f0_pct"],
            zref["device_floor_p32_pct"], zref["device_floor_ramp993_pct"]]
ref_cols = [NAVY, ORANGE, TEAL, GRAY]
ypos = list(range(len(ref_vals)))[::-1]
ax2.barh(ypos, ref_vals, color=ref_cols, height=0.6)
for y, v in zip(ypos, ref_vals):
    ax2.text(v + 1.2, y, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")
ax2.set_yticks(ypos, ref_names, fontsize=8)
ax2.set_xlim(0, 112)
ax2.set_xlabel("份额 (%)")
ax2.set_title("(b) 目标框能量占比 PIB 与零级残余能量：量级对照")
ax2.text(0.5, -0.2, "分母/条件不同，不可相减或相乘；\n方形扫描 CSV 无逐尺寸零级残余能量列",
         transform=ax2.transAxes, ha="center", va="top", fontsize=8, color=RED)
ax2.spines[["top", "right"]].set_visible(False)
fig.suptitle("图4  方形整形目标框能量占比 PIB 随边长增长 + 零级残余能量参照", fontsize=13,
             color=NAVY, fontweight="bold", y=0.99)
save(fig, "fig4_pib.png")

# 图5: 基线/候选交错四帧目标区不均匀度 CV + 判定
ab = D["abba"]
st = ab["stages"]
xs = [s["index"] for s in st]
cvs = [s["cv"] for s in st]
cols = [NAVY if s["label"] == "A" else TEAL for s in st]
frame_names = ["000_A", "001_B", "002_B", "003_A"]
frame_roles = ["基线首帧", "候选第 1 帧", "候选第 2 帧", "基线末帧"]
fig, ax = plt.subplots(figsize=(8, 4.6))
bars = ax.bar(xs, cvs, color=cols, width=0.6)
for b, s in zip(bars, st):
    ax.text(b.get_x() + b.get_width() / 2, s["cv"] + 0.01,
            f"{s['label']}\n{s['cv']:.3f}", ha="center", va="bottom", fontsize=9,
            fontweight="bold")
dec = ab["decision"]
ax.axhline(dec["baseline"], color=NAVY, ls="--", lw=1.4,
           label=f"冻结基线 A={dec['baseline']:.4f}")
ax.axhline(dec["candidate"], color=TEAL, ls="--", lw=1.4,
           label=f"训练集重拟合候选 B={dec['candidate']:.4f}")
ax.set_xticks(xs, [f"{frame_names[i]}\n{frame_roles[i]}" for i in range(len(st))])
ax.set_ylabel("目标区不均匀度 CV（标准差÷均值，越低越均匀）")
ax.set_title("图5  基线→候选→候选→基线交错四帧目标区不均匀度（0.12 ms 非饱和，目标区不均匀度配对判据通过）", fontsize=10)
ax.legend(fontsize=9, loc="upper left")
ax.set_ylim(1.78, 2.0)
ax.spines[["top", "right"]].set_visible(False)
ax.text(0.68, 0.88,
        f"目标区不均匀度 CV 改善 {dec['improvement']:.4f} > 漂移 {dec['drift']:.4f}  →  采用训练集重拟合候选 B",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
        color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=TEAL, alpha=0.9))
save(fig, "fig5_abba_cv.png")

print("all figures done")
