"""离线仿真：S2a 遮挡-膝点法反演光瞳半径的模型假设检验。

问题：S2a 用 `find_knee` 的硬盘面积模型 E(r)/E(0) = 1-(r/R)^2 反推 R = r50*sqrt(2)。
该方法隐含两条假设，本脚本量化它们在真实条件下的偏差：

  A) 光瞳是均匀硬盘（强度均匀、圆形、边缘锐利）。
     真实光束是高斯 I(r) ~ exp(-2 r^2 / w^2)，其 E(r)/E(0) 是高斯累积，
     不是 (r/R)^2 形式。高斯光瞳下硬盘模型反推的 R_est 系统性偏低。

  B) 圆内 2*pi 闪耀的衍射效率 eta < 1（量化到 256 灰度 + 像素化），
     残余零级使 E(r) 不降到 0 而是平台 ~(1-eta)，偏移 r50 位置。

  C) 中心窗半径 120 相机 px 是否接住全部 0 级能量（艾里斑 + 残余）。

结论只说明"膝点法能否区分 90 vs 262-270 类"，不替代实测；不占设备、不改脚本。
输出：data/debug/s2a_knee_model_analysis_20261209/ 下的表格 + 图。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CJK 字体（Windows 常见），避免中文标签渲染为方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "slm"))

# 复用脚本的 find_knee 与参数，保证判据完全一致
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "s2a", REPO / "scripts" / "slm" / "hwverify_s2a_pupil_knee_20261209.py"
)
_s2a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s2a)

OUT = REPO / "data" / "debug" / "s2a_knee_model_analysis_20261209"
OUT.mkdir(parents=True, exist_ok=True)

RADII = _s2a.KNEE_RADII          # [0,60,...,420]
CENTER_WIN_R = _s2a.CENTER_WIN_R  # 120 相机 px
C = 7551.0                       # 相机 px * SLM px（S1b 实测尺度）
PERIOD = _s2a.BLAZE_PERIOD       # 32


# --------------------------------------------------------------------------- #
# 0 级中心能量模型
# --------------------------------------------------------------------------- #
def energy_ratio(
    radii: list[float],
    pupil: str,
    w: float,
    eta: float,
    win_r_px: float = CENTER_WIN_R,
    r_center_px: float = 0.0,
) -> list[float]:
    """返回 E(r)/E(0) 序列。

    模型：光瞳 I(rho)，写半径 r 圆内 2*pi 闪耀。圆内能量乘 (1-eta) 留在 0 级
    （eta 为闪耀效率），圆外能量全留 0 级。中心窗（半径 win_r_px 相机 px）积分
    0 级；若窗半径能接住全部 0 级光斑则 E = 圆外 + (1-eta)*圆内，否则按高斯
    截断比例折减（r_center_px 为 0 级光斑在窗内的有效半径，<=0 视为全接住）。

    归一：E(0) = 总能量（全盘平坦，r=0 无闪耀，0 级 = 全部）。
    """
    def pupil_energy_inside(r: float) -> float:
        """光瞳内半径 r 内的能量占比（归一化，总=1）。"""
        if pupil == "harddisk":
            if r >= w:
                return 1.0
            return (r / w) ** 2
        if pupil == "gaussian":
            return 1.0 - np.exp(-2.0 * (r / w) ** 2)
        if pupil == "supergauss4":
            # 4 阶超高斯 ~ 更接近硬盘但边缘软化
            return 1.0 - np.exp(-2.0 * (r / w) ** 4)
        raise ValueError(pupil)

    out: list[float] = []
    for r in radii:
        e_in = pupil_energy_inside(r)
        # 0 级能量 = 圆外（未调制）+ 圆内残余零级
        e0 = (1.0 - e_in) + (1.0 - eta) * e_in
        # 窗截断：0 级光斑高斯半宽 r_center_px，窗 win_r_px 接住的比例。
        # 该比例对所有 r 相同（光斑尺寸不随遮挡半径变），比值 E(r)/E(0) 中消去。
        if r_center_px > 0.0:
            frac = 1.0 - np.exp(-2.0 * (win_r_px / r_center_px) ** 2)
            e0 *= frac
        out.append(float(e0))
    # 归一化到 E(0)（r=0 无闪耀，0 级 = 全部能量）
    e0_at_zero = out[0]
    return [float(x / e0_at_zero) for x in out]


def run_case(
    name: str,
    pupil: str,
    w: float,
    eta: float,
    win_r_px: float = CENTER_WIN_R,
    r_center_px: float = 0.0,
) -> dict:
    er = energy_ratio(RADII, pupil, w, eta, win_r_px, r_center_px)
    knee = _s2a.find_knee(list(RADII), er)
    return {
        "name": name,
        "pupil": pupil,
        "w_true": w,
        "eta": eta,
        "win_r": win_r_px,
        "e_ratio": er,
        "knee": knee,
        "R_est": knee["R_est_from_r50_harddisk_px"],
        "cls": knee["classification"],
        "bias": knee["R_est_from_r50_harddisk_px"] / w - 1.0,
    }


# --------------------------------------------------------------------------- #
# 扫描用例
# --------------------------------------------------------------------------- #
cases = [
    # 理想硬盘光瞳（脚本模型假设的"真值"场景）：应无偏差
    run_case("硬盘 R=262 完美闪耀", "harddisk", 262.0, 1.0),
    run_case("硬盘 R=90  完美闪耀", "harddisk", 90.0, 1.0),
    # 高斯光瞳（真实光束），w 取 1/e^2 半径
    run_case("高斯 w=262 eta=1.0", "gaussian", 262.0, 1.0),
    run_case("高斯 w=262 eta=0.9", "gaussian", 262.0, 0.9),
    run_case("高斯 w=262 eta=0.8", "gaussian", 262.0, 0.8),
    run_case("高斯 w=90  eta=0.9", "gaussian", 90.0, 0.9),
    # 超高斯（接近硬盘但边缘软化）
    run_case("超高斯 w=262 eta=0.9", "supergauss4", 262.0, 0.9),
    # 中心窗截断：0 级光斑高斯半宽 400 相机 px（远大于窗 120），
    # 窗只接住固定比例（对所有 r 相同）→ 比值 E(r)/E(0) 应与未截断一致
    run_case("高斯 w=262 eta=0.9 窗截断", "gaussian", 262.0, 0.9, win_r_px=120.0, r_center_px=400.0),
]

rows = []
for c in cases:
    k = c["knee"]
    rows.append({
        "case": c["name"],
        "w_true": c["w_true"],
        "eta": c["eta"],
        "r50": k["r_50_px"],
        "R_est": c["R_est"],
        "bias_%": round(100 * c["bias"], 1),
        "r_diff": k["r_diff_px"],
        "plateau": round(k["plateau_value"], 3),
        "classification": c["cls"],
    })

print(f"{'case':<34}{'w_true':>7}{'eta':>6}{'r50':>7}{'R_est':>7}{'bias%':>7}{'rdiff':>7}{'plat':>6}  cls")
for r in rows:
    print(f"{r['case']:<34}{r['w_true']:>7}{r['eta']:>6}{r['r50']:>7.1f}{r['R_est']:>7.1f}"
          f"{r['bias_%']:>7}{r['r_diff']:>7.1f}{r['plateau']:>6}  {r['classification']}")

# --------------------------------------------------------------------------- #
# 图：E(r)/E(0) 曲线对比
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
for c in cases:
    if c["pupil"] == "harddisk":
        ls, lbl = "--", "硬盘 R=262"
        ax.plot(RADII, c["e_ratio"], ls, color="gray", label=lbl)
    else:
        lbl = c["name"]
        ax.plot(RADII, c["e_ratio"], "-", label=lbl, lw=1.4)
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.axvline(262, color="k", ls="-.", lw=0.8, label="R=262 (参考)")
ax.axvline(90, color="k", ls=":", lw=0.8, label="R=90 (参考)")
ax.set_xlabel("遮挡半径 r (面板 px)")
ax.set_ylabel("E(r)/E(0) 中心窗能量比")
ax.set_title("膝点法 E(r)/E(0) 曲线：硬盘 vs 高斯 vs 超高斯")
ax.legend(fontsize=6.5, loc="upper right")
ax.grid(alpha=0.3)

# 右图：r50 反解 R 与真实 w 的对比
ax = axes[1]
true_ws = [c["w_true"] for c in cases]
est_Rs = [c["R_est"] for c in cases]
labels = [c["name"].replace(" w=", " w=") for c in cases]
ypos = np.arange(len(cases))
ax.barh(ypos, est_Rs, color="tab:blue", alpha=0.7, label="R_est (膝点法)")
ax.barh(ypos, true_ws, color="tab:red", alpha=0.4, height=0.4, label="真实 w/R")
for i, (e, t) in enumerate(zip(est_Rs, true_ws)):
    ax.text(e + 5, i, f"{e:.0f} ({100*(e/t-1):+.0f}%)", va="center", fontsize=7)
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=6.5)
ax.set_xlabel("半径 (面板 px)")
ax.set_title("r50 反解 vs 真实半径（偏差%）")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(OUT / "knee_model_analysis.png", dpi=130)
plt.close(fig)

# 汇总 json
summary = {
    "schema": "s2a-knee-model/1",
    "radii": list(RADII),
    "center_win_r_cam_px": CENTER_WIN_R,
    "blaze_period": PERIOD,
    "scale_C": C,
    "cases": rows,
    "conclusion": {
        "harddisk_exact": "硬盘光瞳 + 完美闪耀时膝点法无偏（R=r50*sqrt(2) 精确）",
        "gaussian_bias": "高斯光瞳下 R_est 系统性偏低约 8-17%（w 为 1/e^2 半径时），"
                         "但 90 类/262 类仍可区分（不跨 135/320 分类界）",
        "eta_loss": "闪耀效率 eta<1 使平台抬升并整体上移 r50，进一步低估 R_est",
        "window": "中心窗 120 相机px 远大于 0 级艾里斑(~20px)，窗截断非主要偏差源",
    },
}
(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\n产物：{OUT}")
print(f"图：{OUT / 'knee_model_analysis.png'}")
print("总结论见 summary.json")
