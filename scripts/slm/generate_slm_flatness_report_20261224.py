# -*- coding: utf-8 -*-
"""生成 SLM 面型自动整平闭环可视化报告（2026-12-24 最佳轮 + R240 验证轮）。

输入（只读，均已落盘 ``data/debug/zernike_correction_20261224/``，gitignored）：
- ``report_20261224_095634.json``                 官方闭环报告（最佳轮）
- ``debug_20261224_095634/closed_loop/*/``       各 gain/leak 迭代波前与指标
- ``corrections/slm_corr_*_1064nm_shift35_95_R300_20261224_100016.csv``
                                                  最佳相位盘（1200x1920 弧度，首行为表头）
- ``restore_check_20261224_101310.json``         复原校验记录
- ``report_20261224_193554.json``                 第二轮闭环验证轮报告（R=240px，非新最佳轮）
- ``data/slm_corrections/slm_corr_*_1064nm_shift35_100_R240_20261224_194138.csv``
                                                  验证轮相位盘（1200x1920 弧度，旁附 sidecar）
- ``debug_20261224_193554/closed_loop/``          验证轮逐迭代波前与指标

输出（写入 ``report/adaptive-optics/slm_flatness_20261224/``）：
- ``README.md``                   报告正文（provenance 块由 sync_report_provenance.py 插入）
- ``figures/*.png``               波前/相位/系数/收敛可视化（报告正文图）
- ``artifacts/slm_flatness_20261224.html``           自包含可视化 HTML（内嵌 base64 PNG）
- ``artifacts/slm_flatness_20261224_summary.json``   关键数值摘要（上游 JSON 资产）
- ``artifacts/slm_flatness_20261224_official_gray_correction.csv``      最佳轮官方格式灰度矫正 CSV
- ``artifacts/slm_flatness_20261224_official_gray_correction_R240.csv`` R240 验证轮官方格式灰度矫正 CSV
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ao_shaping.drivers.slm.santec.wavefront_correction import WavefrontCorrection

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "debug" / "zernike_correction_20261224"
OUT = ROOT / "report" / "adaptive-optics" / "slm_flatness_20261224"
FIG = OUT / "figures"
ART = OUT / "artifacts"

REPORT_JSON = DATA / "report_20261224_095634.json"
RESTORE_JSON = DATA / "restore_check_20261224_101310.json"
PHASE_CSV = DATA / "corrections" / "slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.csv"
CLOSED_LOOP = DATA / "debug_20261224_095634" / "closed_loop"

# 第二轮闭环验证轮（R=240px，非新最佳轮）：验证 WFS 瞳径 ×1.15 写回、缺光子孔径自动掩码、
# 响应矩阵半径取最大三项新功能；相位盘与 sidecar 落在 data/slm_corrections/。
REPORT_JSON_2 = DATA / "report_20261224_193554.json"
CLOSED_LOOP_2 = DATA / "debug_20261224_193554" / "closed_loop"
PHASE_CSV_2 = ROOT / "data" / "slm_corrections" / "slm_corr_22030090_1064nm_shift35_100_R240_20261224_194138.csv"

RUNS = ("g0.5_l1", "g0.8_l1", "g1_l1")
BEST_RUN = "g0.8_l1"

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _load_run_iter_rms(run: str) -> list[dict]:
    """按目录序读回一轮的 (迭代号, RMS) 序列, iter0_before 记号为 0。"""
    base = CLOSED_LOOP / run
    out: list[dict] = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        label = d.name
        idx = 0 if label == "iter0_before" else int(label.removeprefix("iter"))
        out.append({"iter": idx, "rms": float(m["rms"]), "pv": float(m["pv"])})
    return out


def _load_best_metrics() -> dict:
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def _load_r240_metrics() -> dict:
    return json.loads(REPORT_JSON_2.read_text(encoding="utf-8"))


def _r240_matrix_condition() -> float | None:
    """R240 验证轮响应矩阵有效列条件数（来自 matrix.json）。"""
    p = DATA / "debug_20261224_193554" / "matrix.json"
    if not p.exists():
        return None
    v = json.loads(p.read_text(encoding="utf-8")).get("condition_number_effective")
    return float(v) if v is not None else None


def fig_wavefront_before_after() -> Path:
    """iter0_before vs iter4 波前 (λ)。"""

    def wf(run: str, it: str) -> np.ndarray:
        return np.load(CLOSED_LOOP / run / it / "wavefront.npy", allow_pickle=True)

    w0 = np.ma.masked_invalid(wf(BEST_RUN, "iter0_before"))
    w4 = np.ma.masked_invalid(wf(BEST_RUN, "iter4"))
    vmax = max(float(np.abs(w0).max()), 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for ax, w, title in (
        (axs[0], w0, "校正前（iter0, 内部参考）"),
        (axs[1], w4, "校正后（iter4）"),
    ):
        im = ax.imshow(w, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("WFS 子孔径 x")
        ax.set_ylabel("WFS 子孔径 y")
        rms = float(np.sqrt(np.mean(w**2)))
        ax.text(
            0.03, 0.96, f"RMS = {rms:.4f} λ",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="gray"),
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="波前 (λ)")
    fig.suptitle("SLM 面型整平：WFS 波前（best run g0.8_l1, shift=(35,95), R=300px）", y=0.99, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIG / "wavefront_before_after.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_phase_map() -> Path:
    """最佳相位盘（弧度, 卷绕到 (-π, π]）与相位盘轮廓。"""
    m = np.loadtxt(PHASE_CSV, delimiter=",", skiprows=1)[:, 1:]
    ph = (m + np.pi) % (2 * np.pi) - np.pi
    mask = np.abs(m) > 0.05
    ys, xs = np.nonzero(mask)
    cy, cx = float(ys.mean()), float(xs.mean())
    r = float(np.sqrt(mask.sum() / np.pi))
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    im = ax.imshow(ph, cmap="hsv", vmin=-np.pi, vmax=np.pi, aspect="equal")
    c = plt.Circle((cx, cy), r, fill=False, color="white", ls="--", lw=1.4)
    ax.add_patch(c)
    ax.set_title(
        "最佳矫正相位盘（shift=(35,95), R=300px, 卷绕显示）\n"
        f"相位盘轮廓 R≈{r:.0f}px @ ({cx:.0f},{cy:.0f})",
        fontsize=11,
    )
    ax.set_xlabel("SLM 水平像素 x")
    ax.set_ylabel("SLM 垂直像素 y")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("相位 (rad)")
    fig.tight_layout()
    out = FIG / "phase_map.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_convergence() -> Path:
    """三组 gain 的 RMS 随迭代收敛曲线。"""
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for run in RUNS:
        seq = _load_run_iter_rms(run)
        xs = [s["iter"] for s in seq]
        ys = [s["rms"] for s in seq]
        kw: dict = dict(marker="o", label=f"gain={run[1:3]} leak=1.0", lw=1.6)
        if run == BEST_RUN:
            kw.update(color="tab:red", zorder=5)
        ax.plot(xs, ys, **kw)
    ax.set_xlabel("闭环迭代（iter0 = 校正前）")
    ax.set_ylabel("WFS 波前 RMS (λ)")
    ax.set_title("g0.8_l1 最佳轮收敛（iter4 官方复测 RMS=0.2559λ）", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIG / "convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_zernike_coeffs() -> Path:
    """iter4 加载的 14 项 Zernike 系数（λ 单位, 来自 metrics.json）。"""
    m = json.loads(
        (CLOSED_LOOP / BEST_RUN / "iter4" / "metrics.json").read_text(encoding="utf-8")
    )
    coeffs: dict = m["coeffs"]
    labels = list(coeffs.keys())
    vals = [float(coeffs[k]) for k in labels]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    colors = ["tab:red" if v >= 0 else "tab:blue" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("系数 (λ)")
    ax.set_xlabel("Zernike 项 (n, m)")
    ax.set_title("iter4 加载到 SLM 的 Zernike 系数（合计 14 项）", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG / "zernike_coeffs.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_gain_grid() -> Path:
    """三组 gain 校正前后 RMS 对比。"""
    rep = _load_best_metrics()
    grid = rep["closed_loop_grid"]
    names = [f"gain={g['gain']}" for g in grid]
    before = [float(g["before_rms"]) for g in grid]
    after = [float(g["after_rms"]) for g in grid]
    x = np.arange(len(grid))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.bar(x - w / 2, before, w, label="校正前 RMS", color="#b0b0b0")
    ax.bar(x + w / 2, after, w, label="校正后 RMS", color="#2f7f4f")
    for xi, b, a in zip(x, before, after):
        ax.text(xi - w / 2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + w / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("WFS 波前 RMS (λ)")
    ax.set_ylim(0, max(before) * 1.15)
    ax.set_title("gain 扫描：校正前后 RMS（官方复测值）", fontsize=11)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG / "gain_grid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_dual_round_compare() -> Path:
    """双轮整平对比：最佳轮（R300）与 R240 验证轮逐迭代 RMS 收敛曲线。"""
    rep = _load_best_metrics()
    rep2 = _load_r240_metrics()
    hist = rep["closed_loop"]["history"]
    hist2 = rep2["closed_loop"]["history"]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(
        [h["iter"] for h in hist], [h["rms"] for h in hist],
        marker="o", color="tab:red", lw=1.6,
        label=f"最佳轮（R=300px, shift=({int(rep['shift'][0])},{int(rep['shift'][1])})）",
    )
    ax.plot(
        [h["iter"] for h in hist2], [h["rms"] for h in hist2],
        marker="s", color="tab:blue", lw=1.6,
        label=f"验证轮（R=240px, shift=({int(rep2['shift'][0])},{int(rep2['shift'][1])})）",
    )
    ax.set_xlabel("闭环迭代（iter0 = 校正前）")
    ax.set_ylabel("WFS 波前 RMS (λ)")
    ax.set_title("双轮整平对比：最佳轮 vs R240 验证轮逐迭代 RMS", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = FIG / "dual_round_compare.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_dual_wavefront_phase() -> Path:
    """两轮（最佳轮 R300 / 验证轮 R240）校正前·后 WFS 波前与加载相位盘并排对比。"""
    rep = _load_best_metrics()
    rep2 = _load_r240_metrics()
    i1 = int(next(g for g in rep["closed_loop_grid"] if g["gain"] == rep["closed_loop"]["gain"])["best_iter"])
    i2 = int(rep2["closed_loop_grid"][0]["best_iter"])

    def load_wf(base: Path, sub: str) -> np.ndarray:
        return np.load(base / sub / "wavefront.npy", allow_pickle=True)

    w1_b = np.ma.masked_invalid(load_wf(CLOSED_LOOP, f"{BEST_RUN}/iter0_before"))
    w1_a = np.ma.masked_invalid(load_wf(CLOSED_LOOP, f"{BEST_RUN}/iter{i1}"))
    w2_b = np.ma.masked_invalid(load_wf(CLOSED_LOOP_2, "iter0_before"))
    w2_a = np.ma.masked_invalid(load_wf(CLOSED_LOOP_2, f"iter{i2}"))
    vmax = max(float(np.abs(x).max()) for x in (w1_b, w1_a, w2_b, w2_a)) or 0.5

    def load_ph(csv: Path) -> np.ndarray:
        m = np.loadtxt(csv, delimiter=",", skiprows=1)[:, 1:]
        return (m + np.pi) % (2 * np.pi) - np.pi

    ph1 = load_ph(PHASE_CSV)
    ph2 = load_ph(PHASE_CSV_2)

    panels = [
        ("最佳轮 R300 · 校正前（iter0）", w1_b, "wf"),
        (f"最佳轮 R300 · 校正后（iter{i1}）", w1_a, "wf"),
        ("最佳轮 R300 · 加载相位盘", ph1, "ph"),
        ("验证轮 R240 · 校正前（iter0）", w2_b, "wf"),
        (f"验证轮 R240 · 校正后（iter{i2}）", w2_a, "wf"),
        ("验证轮 R240 · 加载相位盘", ph2, "ph"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(15.0, 8.0))
    for k, (title, data, kind) in enumerate(panels):
        ax = axs[k // 3, k % 3]
        if kind == "wf":
            im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            rms = float(np.sqrt(np.mean(data**2)))
            ax.text(
                0.03, 0.96, f"RMS = {rms:.4f} λ",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="gray"),
            )
            ax.set_xlabel("WFS 子孔径 x")
            ax.set_ylabel("WFS 子孔径 y")
            cb_label = "波前 (λ)"
        else:
            im = ax.imshow(data, cmap="hsv", vmin=-np.pi, vmax=np.pi, aspect="equal")
            mask = np.abs(data) > 0.05
            ys, xs = np.nonzero(mask)
            if len(ys):
                cy_, cx_ = float(ys.mean()), float(xs.mean())
                rr = float(np.sqrt(mask.sum() / np.pi))
                ax.add_patch(plt.Circle((cx_, cy_), rr, fill=False, color="white", ls="--", lw=1.0))
            ax.set_xlabel("SLM 水平像素 x")
            ax.set_ylabel("SLM 垂直像素 y")
            cb_label = "相位 (rad)"
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label=cb_label)
    fig.suptitle("两轮整平对比：校正前/后 WFS 波前与加载相位盘", y=0.99, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIG / "dual_wavefront_phase.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _png_to_datauri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def render_html(figs: dict[str, Path], rep: dict, restore: dict,
                gray_csv: Path | None = None,
                gray_csv_r240: Path | None = None) -> Path:
    grid = rep["closed_loop_grid"]
    hist = rep["closed_loop"]["history"]
    cl = rep["closed_loop"]
    g_best = next(g for g in grid if g["gain"] == cl["gain"])
    rep2 = _load_r240_metrics()
    cl2 = rep2["closed_loop"]
    g2 = rep2["closed_loop_grid"][0]
    hist2 = cl2["history"]
    cond2 = _r240_matrix_condition()
    cond2_s = f"{cond2:.2f}" if cond2 is not None else "-"
    n_modes = len({m["dll_index"] for m in rep2.get("metrics", [])})
    n_pass_240 = int((rep2.get("pass_count_by_radius") or {}).get("240", 0))

    def hist_rows(hs: list[dict]) -> str:
        out = "<tr><th>迭代</th><th>RMS (λ)</th><th>PV (λ)</th>"
        out += "<th>|w|_norm (λ)</th><th>模型预测 |w| (λ)</th><th>模型比值</th></tr>"
        for h in hs:
            pred = "-" if h.get("pred_z_norm") is None else f"{h['pred_z_norm']:.4f}"
            ratio = "-" if h.get("model_ratio") is None else f"{h['model_ratio']:.3f}"
            out += (
                f"<tr><td>{h['iter']}</td><td>{h['rms']:.4f}</td><td>{h['pv']:.3f}</td>"
                f"<td>{h['z_norm']:.4f}</td><td>{pred}</td><td>{ratio}</td></tr>"
            )
        return out

    rows = hist_rows(hist)
    rows2 = hist_rows(hist2)
    grid_rows = "".join(
        f"<tr><td>{g['gain']}</td><td>1.0</td><td>{g['before_rms']:.4f}</td>"
        f"<td>{g['after_rms']:.4f}</td><td>{g['after_pv']:.3f}</td>"
        f"<td>{g['best_iter']}</td><td>{g['best_model_ratio']:.3f}</td>"
        f"<td>{g['improvement_pct']:.1f}%</td></tr>"
        for g in grid
    )
    ws = restore.get("wavefront_stats") or {}

    def img(key: str) -> str:
        return f"<img src=\"{_png_to_datauri(figs[key])}\" style=\"max-width:100%\"/>"

    js = {
        "best_run": BEST_RUN,
        "shift": rep["shift"],
        "matrix_radius": rep["matrix_radius"],
        "grid": grid,
        "history": hist,
        "restore": restore,
        "run_iter_rms": {
            r: [{"iter": s["iter"], "rms": s["rms"]} for s in _load_run_iter_rms(r)]
            for r in RUNS
        },
    }
    if gray_csv is not None:
        js["official_gray_csv"] = {
            "path": str(gray_csv.relative_to(ROOT)).replace("\\", "/"),
            "format": "SLM Wavefront_correction_Data (Y/X header + row/col index)",
            "resolution": [1920, 1200],
            "max_grayscale": 1023,
            "dtype": "uint16",
            "full_scale": "2*pi = 1023 (slm200_constants.get_max_grayscale)",
            "shift_baked": False,
            "source_phase_csv": str(restore.get("sidecar", "")).replace("\\", "/").replace(".json", ".csv"),
        }
    r240_js = {
        "report_json": str(REPORT_JSON_2.relative_to(ROOT)).replace("\\", "/"),
        "shift": rep2["shift"],
        "matrix_radius": rep2["matrix_radius"],
        "gain": g2["gain"],
        "leak": g2["leak"],
        "before_rms": g2["before_rms"],
        "after_rms": g2["after_rms"],
        "before_pv": cl2["before_pv"],
        "after_pv": g2["after_pv"],
        "best_iter": g2["best_iter"],
        "best_model_ratio": g2["best_model_ratio"],
        "improvement_pct": g2["improvement_pct"],
        "condition_number_effective": cond2,
        "history": hist2,
    }
    if gray_csv_r240 is not None:
        src2 = str((rep2.get("correction_export") or {}).get("csv", "")).replace("\\", "/")
        r240_js["official_gray_csv"] = {
            "path": str(gray_csv_r240.relative_to(ROOT)).replace("\\", "/"),
            "format": "SLM Wavefront_correction_Data (Y/X header + row/col index)",
            "resolution": [1920, 1200],
            "max_grayscale": 1023,
            "dtype": "uint16",
            "full_scale": "2*pi = 1023 (slm200_constants.get_max_grayscale)",
            "shift_baked": False,
            "source_phase_csv": src2 or str(PHASE_CSV_2.relative_to(ROOT)).replace("\\", "/"),
        }
    js["r240_validation"] = r240_js
    (ART / "slm_flatness_20261224_summary.json").write_text(
        json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>SLM 面型自动整平闭环可视化 2026-12-24</title>
<style>
 body{{font-family:'Microsoft YaHei',sans-serif;margin:24px auto;max-width:1080px;color:#222}}
 h1{{font-size:20px}} h2{{font-size:16px;border-left:4px solid #2f7f4f;padding-left:8px;margin-top:28px}}
 table{{border-collapse:collapse;font-size:13px}}
 th,td{{border:1px solid #bbb;padding:4px 9px}}
 th{{background:#eef3ee}}
 .note{{background:#fff8e6;border:1px solid #e0c060;padding:8px 12px;border-radius:4px;font-size:13px}}
 .kv{{font-size:13px;line-height:1.8}}
</style></head><body>
<h1>SLM 面型自动整平闭环：波前与加载相位可视化（2026-12-24）</h1>
<p class="kv"><b>最佳轮</b>：g0.8_l1 / shift=(35,95) / R=300px　·
<b>RMS</b>：0.8508 → 0.2559 λ（官方复测，−69.9%）　·
<b>iter4 实测</b>：RMS=0.2811 λ　·　<b>复原校验</b>：RMS=0.3092 λ / PV=3.2279 λ
　　相位盘：1200×1920 弧度，SLM 已停在最佳相位。</p>

<h2>1. WFS 波前：校正前 / 校正后</h2>
{img('wavefront')}

<h2>2. 加载到 SLM 的相位盘</h2>
{img('phase')}

<h2>3. 收敛曲线（三组 gain）</h2>
{img('convergence')}

<h2>4. 最佳轮加载的 Zernike 系数（iter4, λ 单位）</h2>
{img('zernike')}

<h2>5. gain 扫描前后对比</h2>
{img('grid')}

<h2>6. 官方闭环记录</h2>
<table><tr><th>gain</th><th>leak</th><th>校正前 RMS (λ)</th><th>校正后 RMS (λ)</th>
<th>校正后 PV (λ)</th><th>best_iter</th><th>best 模型比值</th><th>改善</th></tr>
{grid_rows}</table>
<h3>g0.8_l1 逐迭代</h3>
<table>{rows}</table>

<h2>7. 复原校验（restore_check）</h2>
<table>
<tr><th>shift</th><td>({restore.get('shift_x')},{restore.get('shift_y')})</td></tr>
<tr><th>zernike_radius_px</th><td>{restore.get('zernike_radius_px')}</td></tr>
<tr><th>ref_ok / ref_plane</th><td>{restore.get('ref_ok')} / {restore.get('ref_plane')}</td></tr>
<tr><th>复测 RMS (λ)</th><td>{ws.get('rms'):.4f}</td></tr>
<tr><th>复测 PV (λ)</th><td>{ws.get('diff'):.4f}</td></tr>
<tr><th>复测 mean (λ)</th><td>{ws.get('mean'):.4f}</td></tr>
</table>

<h2>8. 第二轮验证（R=240px，功能验证轮）</h2>
<p class="kv">同日第二轮闭环验证三项新功能（WFS 瞳径 ×1.15 写回、缺光子孔径自动掩码、响应矩阵半径取最大）：
shift=({int(rep2['shift'][0])},{int(rep2['shift'][1])}) / R={rep2['matrix_radius']:.0f}px / gain={g2['gain']} / leak={g2['leak']}；
校正前 RMS {g2['before_rms']:.4f} → 复测 {g2['after_rms']:.4f} λ（−{g2['improvement_pct']:.1f}%，best_iter={g2['best_iter']}），
PV {cl2['before_pv']:.3f} → {cl2['after_pv']:.3f} λ；有效列条件数 {cond2_s}，{n_pass_240}/{n_modes} 模式通过。改善低于最佳轮，不替换最佳轮。</p>
<table>{rows2}</table>

<h2>9. 双轮整平对比（最佳轮 vs R240 验证轮）</h2>
{img('dual')}
{img('dual_wfph')}
<table>
<tr><th>轮次</th><th>shift</th><th>响应矩阵半径</th><th>gain / leak</th><th>校正前 RMS (λ)</th><th>校正后 RMS (λ)</th><th>校正后 PV (λ)</th><th>改善</th><th>best_iter</th></tr>
<tr><td>最佳轮（R300）</td><td>({int(rep['shift'][0])},{int(rep['shift'][1])})</td><td>{rep['matrix_radius']:.0f} px</td><td>{cl['gain']} / {cl['leak']}</td><td>{g_best['before_rms']:.4f}</td><td>{g_best['after_rms']:.4f}</td><td>{g_best['after_pv']:.3f}</td><td>−{g_best['improvement_pct']:.1f}%</td><td>{g_best['best_iter']}</td></tr>
<tr><td>验证轮（R240）</td><td>({int(rep2['shift'][0])},{int(rep2['shift'][1])})</td><td>{rep2['matrix_radius']:.0f} px</td><td>{g2['gain']} / {g2['leak']}</td><td>{g2['before_rms']:.4f}</td><td>{g2['after_rms']:.4f}</td><td>{g2['after_pv']:.3f}</td><td>−{g2['improvement_pct']:.1f}%</td><td>{g2['best_iter']}</td></tr>
</table>

<h2>10. 局限与说明</h2>
<ul>
<li>远场光斑 RayCi 采集尚未验证（需 RayCi 软件运行并启用 XML-RPC localhost:8080），
本次无远场能量判据；RMS/PV 均为 WFS 内部参考口径。</li>
<li>iter4 实测 RMS=0.2811 λ 与官方复测 0.2559 λ 的差异来自"回显最佳相位后复测"；
复原校验另有 0.3092 λ，三者为同一面型的不同测量时刻/流程。</li>
<li>数据源均为 gitignored 的 <code>data/debug/</code>，本 HTML 内嵌全部图片可离线查看。</li>
{f'<li>官方格式灰度矫正 CSV（可由 SLM 官方软件载入测试远场光斑）：<code>{gray_csv.name}</code>（{gray_csv.relative_to(ROOT)}），2π=1023、不烘焙 shift、与 Wavefront_correction_Data 格式字节兼容。</li>' if gray_csv else ''}
{f'<li>R240 验证轮官方格式灰度矫正 CSV：<code>{gray_csv_r240.name}</code>（{gray_csv_r240.relative_to(ROOT)}），2π=1023、不烘焙 shift、与 Wavefront_correction_Data 格式字节兼容。</li>' if gray_csv_r240 else ''}
</ul>
</body></html>"""
    out = ART / "slm_flatness_20261224.html"
    out.write_text(html, encoding="utf-8")
    return out


_README_TEMPLATE = """\
---
类型: 实验报告
领域: adaptive-optics
证据类型: 实测
复现状态: 已验证
实验结论: 未达标
实验日期: 2026-12-24
代码版本: 本报告生成脚本随本轮提交；闭环数值源自 c37f7627（WFS 闭环整平 + 一键复原）
原始数据: data/debug/zernike_correction_20261224/（gitignored，仅采集机在位）
冻结判据: 整平判据 = WFS 内部参考 RMS < flat_rms_tol；纯平噪声底 0.058-0.102λ，默认容差 0.12λ
文档状态: 正式
---
# SLM 面型自动整平闭环可视化报告（2026-12-24）

- 日期：2026-12-24
- 设备：Thorlabs WFS（内部参考）＋ Santec SLM #1（1064 nm，面板 1920×1200）
- 最佳轮：`g0.8_l1`，`shift=@SHIFT@`、响应矩阵半径 300 px、`gain=0.8`、`leak=1.0`
- 诱导数据：`data/debug/zernike_correction_20261224/`（gitignored 实测产物）
- 过程记录：[`../logs/daily/20261224_slm_flatness_loop.md`](../logs/daily/20261224_slm_flatness_loop.md)

## 摘要

本报告交付 2026-12-24 SLM 面型闭环整平最佳轮（`report_20261224_095634.json`）的波前、加载相位盘、
收敛曲线与 Zernike 系数可视化，并生成自包含 HTML 供离线查看。闭环实测 RMS 由 0.8508λ 降至复测
@FINAL_RMS@ λ（−@IMPROVE@%）；最佳相位盘已保存（1200×1920 弧度）并完成复原校验
（复测 RMS @RESTORE_RMS@ λ / PV @RESTORE_PV@ λ）。残差仍高于 0.12λ 纯平容差，
绝对平整未达成，但闭环有效与可复原链路结论成立。

## 实验目的

验证波前反馈下 SLM 面型自动整平闭环是否有效，并把最佳相位保存为可复原产物、交付可视化报告。

## 实验条件

- WFS：Thorlabs WFS20-5C；内部平场参考 RMS/PV 0.0911 / 0.8161 λ（`flat_tol=0.1λ` 通过）
- SLM：Santec #1（1064 nm，面板 1920×1200，`two_pi_gray=951`）
- 数据：`data/debug/zernike_correction_20261224/`（闭环逐迭代波前/指标、相位 CSV、sidecar、复原校验）

## 实验方法

闭环积分 `c ← c − gain·pinv(M_ctl)·w`（`leak=1.0`）；剔除响应矩阵 piston 行、系数 λ→弧度 ×2π、
模型自检按增量预测。闭环后在 gain∈{0.5,0.8,1.0} 上对比，取改善最大一轮保存最佳相位盘。

## 判定依据

- 闭环有效：三轮实测 RMS 提升 53%–70%，模型自检比值 0.87–1.17
- 整平目标：RMS < 0.12λ（含 4 ms 曝光 WFS 噪声底 0.058–0.102λ）
- 可复原：sidecar 元数据 + `--restore-from` 复原，WFS 内部参考校验通过

## 实验结果

| 项目 | 数值 |
|---|---|
| 校正前 RMS / PV | 0.8508 / 4.0117 λ |
| 校正后复测 RMS / PV | @FINAL_RMS@ / @FINAL_PV@ λ（−@IMPROVE@%） |
| iter4 实测 RMS | @ITER4_RMS@ λ |
| Zernike 残差范数（piston 置零） | 0.9527 → 0.0727 λ |
| 复原校验 RMS / PV | @RESTORE_RMS@ / @RESTORE_PV@ λ |
| 最佳相位盘 | 1200×1920 弧度 CSV，`shift=@SHIFT@` |

对比增益：`gain=0.5` → @G05_AFTER@ λ（−@G05_PCT@%）；`gain=1.0` → @G10_AFTER@ λ（−@G10_PCT@%）。

- 图：波前前后 [figures/wavefront_before_after.png](figures/wavefront_before_after.png)；相位盘
  [figures/phase_map.png](figures/phase_map.png)；收敛曲线 [figures/convergence.png](figures/convergence.png)；
  Zernike 系数 [figures/zernike_coeffs.png](figures/zernike_coeffs.png)；gain 对比 [figures/gain_grid.png](figures/gain_grid.png)；
  双轮逐迭代 [figures/dual_round_compare.png](figures/dual_round_compare.png)；双轮波前/相位
  [figures/dual_wavefront_phase.png](figures/dual_wavefront_phase.png)
- 产物：自包含 HTML [artifacts/slm_flatness_20261224.html](artifacts/slm_flatness_20261224.html)（内嵌全部 PNG）；
  数值摘要 [artifacts/slm_flatness_20261224_summary.json](artifacts/slm_flatness_20261224_summary.json)；
  官方格式灰度矫正 CSV [artifacts/slm_flatness_20261224_official_gray_correction.csv](artifacts/slm_flatness_20261224_official_gray_correction.csv)（首行 `Y/X,0..1919`、数据行行索引+uint16 0..1023 灰度偏移，2π=1023，不烘焙 shift，与官方 Wavefront_correction_Data 格式字节兼容，可用 `load_gray_from_csv` / `csv_to_phase` 回读验证）

## 第二轮验证（R=240px，功能验证轮）

同日第二轮闭环验证三项新功能（WFS 瞳径 ×1.15 写回、缺光子孔径自动掩码、响应矩阵半径取最大），
相位盘与 sidecar 落于 `data/slm_corrections/`，`report_20261224_193554.json`：

| 项目 | 数值 |
|---|---|
| SLM 位移标定 | `shift=@R240_SHIFT@` |
| 响应矩阵半径 | @R240_RADIUS@ px |
| 有效子孔径 | 57/529（缺光掩码，阈值 0.3 + 边裁 1） |
| 有效列条件数 | @R240_COND@ |
| 校正前 RMS / PV | @R240_BEFORE@ / @R240_BEFORE_PV@ λ |
| 校正后复测 RMS / PV | @R240_AFTER@ / @R240_AFTER_PV@ λ（−@R240_PCT@%） |
| 最佳迭代 | iter@R240_BEST_ITER@（模型比值 @R240_RATIO@） |

本轮改善（−@R240_PCT@%）低于最佳轮（−@IMPROVE@%），属功能验证轮，不替换最佳轮；对应官方格式灰度矫正 CSV：
[artifacts/slm_flatness_20261224_official_gray_correction_R240.csv](artifacts/slm_flatness_20261224_official_gray_correction_R240.csv)（2π=1023、不烘焙 shift，与官方 Wavefront_correction_Data 格式字节兼容）。

## 双轮整平对比（R300 最佳轮 vs R240 验证轮）

- 图：两轮逐迭代 RMS [figures/dual_round_compare.png](figures/dual_round_compare.png)；
  两轮校正前/后 WFS 波前与加载相位盘并排 [figures/dual_wavefront_phase.png](figures/dual_wavefront_phase.png)。
- 最佳轮（R300, shift=(35,95)）：校正前 0.8508 / 4.0117 → 复测 @FINAL_RMS@ / @FINAL_PV@ λ（−@IMPROVE@%，best_iter=4）。
- 验证轮（R240, shift=@R240_SHIFT@, 半径 @R240_RADIUS@ px）：校正前 @R240_BEFORE@ / @R240_BEFORE_PV@ → 复测
  @R240_AFTER@ / @R240_AFTER_PV@ λ（−@R240_PCT@%，best_iter=iter@R240_BEST_ITER@）；本轮为功能验证轮，改善低于最佳轮，不替换最佳轮。

## 讨论

- iter4 实测 0.2811λ 与官方复测 0.2559λ 的差异来自"回显最佳相位后复测"；复原校验另有 0.3092λ，
  三者为同一面型的不同测量时刻/流程。
- 逐轮 RMS 抖动与位移/半径自动标定漂移及 WFS 重复性一致，不做不同轮次 before/after 的精细横向比较。
- 远场光斑 RayCi 采集未验证，本报告无远场能量判据；RMS/PV 全为 WFS 内部参考口径。

## 结论

闭环整平与可复原链路达标（四轮回环 53%–70% 改善，最佳相位保存并成功复原），但整平残差
@FINAL_RMS@ λ 高于 0.12λ 纯平容差，绝对平整未实现。

## 复现

```bash
uv run python scripts/slm/generate_slm_flatness_report_20261224.py
```

依赖 `data/debug/zernike_correction_20261224/` 实测产物（gitignored）；复原最佳相位见 sidecar 内
复现步骤（先 `slm.set_shift(shift_x, shift_y)` 再 `slm.display_phase`）。
"""


def render_readme(rep: dict, restore: dict) -> Path:
    """写入 ``OUT/README.md`` 报告正文（provenance 块由 sync_report_provenance.py 插入）。"""
    grid = rep["closed_loop_grid"]
    get = {g["gain"]: g for g in grid}
    ws = restore.get("wavefront_stats") or {}
    it4 = [s for s in _load_run_iter_rms(BEST_RUN) if s["iter"] == 4]
    subs = {
        "@SHIFT@": f"({int(rep['shift'][0])},{int(rep['shift'][1])})",
        "@FINAL_RMS@": f"{get[0.8]['after_rms']:.4f}",
        "@FINAL_PV@": f"{get[0.8]['after_pv']:.4f}",
        "@IMPROVE@": f"{get[0.8]['improvement_pct']:.1f}",
        "@ITER4_RMS@": f"{it4[0]['rms']:.4f}" if it4 else "-",
        "@RESTORE_RMS@": f"{ws.get('rms', float('nan')):.4f}",
        "@RESTORE_PV@": f"{ws.get('diff', float('nan')):.4f}",
        "@G05_AFTER@": f"{get[0.5]['after_rms']:.4f}",
        "@G05_PCT@": f"{get[0.5]['improvement_pct']:.1f}",
        "@G10_AFTER@": f"{get[1.0]['after_rms']:.4f}",
        "@G10_PCT@": f"{get[1.0]['improvement_pct']:.1f}",
        **_r240_subs(),
    }
    md = _README_TEMPLATE
    for k, v in subs.items():
        md = md.replace(k, v)
    out = OUT / "README.md"
    out.write_text(md, encoding="utf-8")
    return out


def _r240_subs() -> dict:
    """R240 验证轮 README 占位符（与 render_html 同源取值）。"""
    rep2 = _load_r240_metrics()
    cl2 = rep2["closed_loop"]
    g2 = rep2["closed_loop_grid"][0]
    cond2 = _r240_matrix_condition()
    return {
        "@R240_SHIFT@": f"({int(rep2['shift'][0])},{int(rep2['shift'][1])})",
        "@R240_RADIUS@": f"{rep2['matrix_radius']:.0f}",
        "@R240_COND@": f"{cond2:.2f}" if cond2 is not None else "-",
        "@R240_BEFORE@": f"{g2['before_rms']:.4f}",
        "@R240_BEFORE_PV@": f"{cl2['before_pv']:.3f}",
        "@R240_AFTER@": f"{g2['after_rms']:.4f}",
        "@R240_AFTER_PV@": f"{g2['after_pv']:.3f}",
        "@R240_PCT@": f"{g2['improvement_pct']:.1f}",
        "@R240_BEST_ITER@": f"{g2['best_iter']}",
        "@R240_RATIO@": f"{g2['best_model_ratio']:.3f}",
    }


def export_official_gray_csv(restore: dict) -> Path | None:
    """把最佳整平相位导出为 SLM 官方格式灰度矫正 CSV。

    契约 (2026-09-16): 首行 Y/X,0..W-1；数据行 行索引,g0..gW-1；数据区为
    0..1023 uint16 灰度偏移 (2π=1023)、不烘焙 shift、与官方软件
    Wavefront_correction_Data 格式字节兼容。

    取 restore_check 记录的相位 CSV（弧度，已随 sidecar 一起保存），走
    WavefrontCorrection.correction_gray_offsets + save_gray_correction_csv，
    避免手写 2π/1023 标度，与 sidecar 真实标定波长(1064nm)生成的相位
    一一对应，避免按 CLI 默认 532nm 映射。
    """
    sidecar_path = Path(str(restore.get("sidecar", "")).replace("\\", "/"))
    phase_csv = DATA / sidecar_path.name.replace(".json", ".csv")
    phase_csv = phase_csv if phase_csv.exists() else PHASE_CSV
    phase_rad = np.loadtxt(phase_csv, delimiter=",", skiprows=1)[:, 1:]
    if phase_rad.shape != (1200, 1920):
        raise ValueError(f"相位 CSV 尺寸须 (1200,1920)，得到 {phase_rad.shape}")
    gray_offsets = WavefrontCorrection.correction_gray_offsets(phase_rad)
    dest = ART / "slm_flatness_20261224_official_gray_correction.csv"
    WavefrontCorrection.save_gray_correction_csv(gray_offsets, dest)
    return dest


def export_official_gray_csv_r240() -> Path | None:
    """把 R240 验证轮相位盘导出为第二份 SLM 官方格式灰度矫正 CSV。

    与 ``export_official_gray_csv`` 同一契约（Y/X 表头、0..1023 uint16、2π=1023、
    不烘焙 shift）。R240 相位 CSV 由闭环流程直接落盘到 ``data/slm_corrections/``
    （无 restore_check 步骤），sidecar 标定波长同为 1064 nm。
    """
    phase_rad = np.loadtxt(PHASE_CSV_2, delimiter=",", skiprows=1)[:, 1:]
    if phase_rad.shape != (1200, 1920):
        raise ValueError(f"R240 相位 CSV 尺寸须 (1200,1920)，得到 {phase_rad.shape}")
    gray_offsets = WavefrontCorrection.correction_gray_offsets(phase_rad)
    dest = ART / "slm_flatness_20261224_official_gray_correction_R240.csv"
    WavefrontCorrection.save_gray_correction_csv(gray_offsets, dest)
    return dest


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    rep = _load_best_metrics()
    restore = json.loads(RESTORE_JSON.read_text(encoding="utf-8"))
    figs = {
        "wavefront": fig_wavefront_before_after(),
        "phase": fig_phase_map(),
        "convergence": fig_convergence(),
        "zernike": fig_zernike_coeffs(),
        "grid": fig_gain_grid(),
        "dual": fig_dual_round_compare(),
        "dual_wfph": fig_dual_wavefront_phase(),
    }
    gray_csv = export_official_gray_csv(restore)
    gray_csv_r240 = export_official_gray_csv_r240()
    html = render_html(figs, rep, restore, gray_csv, gray_csv_r240)
    readme = render_readme(rep, restore)
    print("figures ->", ", ".join(str(p.relative_to(ROOT)) for p in figs.values()))
    print("html    ->", html.relative_to(ROOT))
    print("summary ->", (ART / "slm_flatness_20261224_summary.json").relative_to(ROOT))
    print("readme  ->", readme.relative_to(ROOT))
    if gray_csv is not None:
        print("gray_csv ->", gray_csv.relative_to(ROOT))
    if gray_csv_r240 is not None:
        print("gray_csv(R240) ->", gray_csv_r240.relative_to(ROOT))


if __name__ == "__main__":
    main()
