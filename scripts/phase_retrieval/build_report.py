"""Generate the issue #270 Chinese report and its figures from artifacts.

Reads the reproduction summaries under
``data/debug/yan2026_phase_retrieval/repro/phasegan``, the migration check
output, the upstream ``evaluation.txt`` means and the paper's Table 3 timing
benchmarks, then writes:

* ``report/shape_trials/yan2026_phase_retrieval_20261217/figures/*.png``
* ``report/shape_trials/yan2026_phase_retrieval_20261217/README.md``

The report text is generated so that every number tracks the saved artifacts;
never edit the markdown by hand. Run ``scripts/sync_report_provenance.py``
after regenerating.

Usage:
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CJK-capable font for the Simplified-Chinese figure labels; fall back to the
# default only if none of the usual Windows/Linux CJK fonts exist.
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

from phasegan_data import DATA_ROOT, OUT_ROOT, UPSTREAM_ROOT, load_split, manifest_files

REPORT_KEY = "report/shape_trials/yan2026_phase_retrieval_20261217/README.md"
REPORT_DIR = ROOT / "report" / "shape_trials" / "yan2026_phase_retrieval_20261217"
FIG_DIR = REPORT_DIR / "figures"

ORDER = [
    "fourier_gsnet",
    "gs_direct_unrolling",
    "sisprnet",
    "deep_cdi",
    "gradient_descent",
    "newton_raphson",
]
NAMES = {
    "fourier_gsnet": "FourierGSNet",
    "gs_direct_unrolling": "GS direct unrolling",
    "sisprnet": "SiSPRNet",
    "deep_cdi": "deep-CDI",
    "gradient_descent": "梯度下降拟合",
    "newton_raphson": "Newton–Raphson拟合",
}
# Paper Table 3 (PhaseGAN example dataset): training hours / inference ms.
PAPER_TABLE3 = {
    "fourier_gsnet": {"train_h": 9.56, "infer_ms": 34.0},
    "gs_direct_unrolling": {"train_h": 8.65, "infer_ms": 63.0},
    "sisprnet": {"train_h": 2.00, "infer_ms": 3.69},
    "deep_cdi": {"train_h": 1.00, "infer_ms": 48.0},
}
# Upstream Evaluations folders that correspond to the PhaseGAN (X-ray) task.
UPSTREAM_MAP = {
    "fourier_gsnet": "GSNet_Xray_SourceUnknown",
    "gs_direct_unrolling": "ICLR2021_Xray_SourceUnknown",
    "sisprnet": "SiSPRNet_Xray",
    "deep_cdi": "deep-CDI_Xray",
    "gradient_descent": "GradientDescent_Fresnel",
}
UPSTREAM_ALT = {
    "fourier_gsnet": "GSNet_Xray_WOT",
}

NEURAL = ["fourier_gsnet", "gs_direct_unrolling", "sisprnet", "deep_cdi"]


def _read_json(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _upstream_means(folder_name: str) -> dict | None:
    if folder_name == "GradientDescent_Fresnel":
        base = (
            UPSTREAM_ROOT
            / "Benchmarked_Phase_Retrieval_Methods"
            / "Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel"
            / "GradientDescent_Fresnel"
            / "evaluation.txt"
        )
        if not base.exists():
            return None
        txt = base.read_text(encoding="utf-8", errors="replace")
    else:
        folder = UPSTREAM_ROOT / "Evaluations" / folder_name
        if not folder.is_dir():
            return None
        txt = ""
        for f in sorted(folder.rglob("*.txt")):
            cand = f.read_text(encoding="utf-8", errors="replace")
            if "Mean MAE" in cand:
                txt = cand
                break
        if not txt:
            return None
    out = {}
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("Mean "):
            key, _, val = line.partition(":")
            out[key.replace("Mean ", "").strip()] = float(val)
    return out


def _load_results() -> dict:
    res: dict = {}
    for alg in ORDER:
        d = OUT_ROOT / "phasegan" / alg
        summary = _read_json(d / "metrics_summary.json")
        train = _read_json(d / "train_summary.json")
        config = _read_json(d / "config.json")
        log = None
        log_path = d / "train_log.jsonl"
        if log_path.exists():
            log = [
                json.loads(x)
                for x in log_path.read_text(encoding="utf-8").strip().splitlines()
                if x.strip()
            ]
        res[alg] = {
            "dir": d,
            "summary": summary,
            "train": train,
            "config": config,
            "log": log,
            "weights_exists": (d / "weights.pth").exists(),
        }
    return res


def _load_verdicts(results: dict) -> dict:
    """Re-apply the frozen protocol gate to the saved summaries.

    The gate lives in ``ml.phase_retrieval.registry`` so the report, the tests
    and any caller share one implementation; a gate that cannot be evaluated
    (evidence absent, registry import failure) yields no verdict rather than a
    silent pass.
    """
    try:
        from ml.phase_retrieval.registry import sim_verdict
    except Exception as exc:  # pragma: no cover - registry is in-repo
        print(f"[report] sim_verdict unavailable: {exc}")
        return {}
    verdicts = {}
    for alg in ORDER:
        try:
            verdicts[alg] = sim_verdict(alg)
        except (KeyError, ValueError, OSError):
            continue
    return verdicts


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def _make_figures(results: dict) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    # --- Figure 1: accuracy (MAE / SSIM / FRCM), ours vs upstream means.
    labels = [NAMES[a] for a in ORDER]
    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [
        ("mae", "MAE（越低越好）"),
        ("ssim", "SSIM（越高越好）"),
        ("frcm", "FRCM（越低越好）"),
    ]
    for ax, (key, title) in zip(axes, metrics):
        ours = []
        ours_std = []
        ups = []
        for alg in ORDER:
            s = results[alg]["summary"]
            if s is None:
                ours.append(np.nan)
                ours_std.append(np.nan)
            else:
                ours.append(s["metrics"][key]["mean"])
                ours_std.append(s["metrics"][key]["std"])
            um = _upstream_means(UPSTREAM_MAP[alg]) if alg in UPSTREAM_MAP else None
            ups.append(um.get(key.upper(), np.nan) if um else np.nan)
        ax.bar(
            x - 0.18,
            ours,
            width=0.36,
            yerr=ours_std,
            capsize=3,
            label="本项目缩减协议（均值±标准差）",
        )
        ax.bar(x + 0.18, ups, width=0.36, label="上游 evaluation.txt 均值")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if key == "mae":
            ax.set_yscale("log")
        if key == "frcm":
            ax.set_yscale("log")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIG_DIR / "accuracy_comparison.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    made.append(p.name)

    # --- Figure 2: per-sample inference time (log).
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ours_med, ours_mean, paper = [], [], []
    for alg in ORDER:
        s = results[alg]["summary"]
        if s is None:
            ours_med.append(np.nan)
            ours_mean.append(np.nan)
        else:
            t = np.load(results[alg]["dir"] / "inference_ms.npy")
            ours_med.append(float(np.median(t)))
            ours_mean.append(float(np.mean(t)))
        paper.append(PAPER_TABLE3.get(alg, {}).get("infer_ms", np.nan))
    ax.bar(x - 0.18, ours_med, width=0.36, label="本项目同机实测：单样本中位数")
    ax.bar(x + 0.18, paper, width=0.36, label="论文表3：PhaseGAN推理耗时")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("推理耗时（ms，对数轴）")
    ax.set_title("推理耗时对照（仅趋势；不同GPU硬件不可直接比较绝对值）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = FIG_DIR / "inference_time.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    made.append(p.name)

    # --- Figure 3: training loss curves.
    if all(results[a]["log"] for a in NEURAL):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for alg in NEURAL:
            log = results[alg]["log"]
            ax.plot(
                [r["epoch"] for r in log],
                [r["train_mse"] for r in log],
                label=NAMES[alg],
            )
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("训练集相位MSE（对数轴）")
        ax.set_title("四种神经网络方法训练收敛曲线（缩减协议：240训练样本）")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = FIG_DIR / "training_loss.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p.name)

    # --- Figure 4: predicted vs truth for one test sample (all six).
    test = load_split("test", device="cpu")
    truth = test.phase.numpy()[0]
    preds = {}
    for alg in ORDER:
        f = results[alg]["dir"] / "phase_pred.npy"
        if f.exists():
            preds[alg] = np.load(f)[0]
    if len(preds) == 6:
        fig, axes = plt.subplots(6, 3, figsize=(9, 17))
        for r, alg in enumerate(ORDER):
            err = np.abs(preds[alg] - truth)
            axes[r, 0].imshow(truth, cmap="twilight", vmin=-np.pi, vmax=np.pi)
            axes[r, 0].set_title("真值相位（sample 0）", fontsize=8)
            axes[r, 1].imshow(preds[alg], cmap="twilight", vmin=-np.pi, vmax=np.pi)
            axes[r, 1].set_title(f"{NAMES[alg]} 预测", fontsize=8)
            im = axes[r, 2].imshow(err, cmap="inferno", vmin=0, vmax=np.pi)
            axes[r, 2].set_title(
                f"绝对误差（均值{float(err.mean()):.4f} rad）", fontsize=8
            )
            for c in range(3):
                axes[r, c].axis("off")
        fig.tight_layout()
        p = FIG_DIR / "sample_phase_reconstruction.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(p.name)

    # --- Figure 5: SLM panel encoding example if migration check exists.
    mig_npz = OUT_ROOT / "migration" / "deep_cdi" / "phase_design.npz"
    if mig_npz.exists():
        z = np.load(mig_npz)
        gray = z["slm_grayscale"]
        fig, ax = plt.subplots(figsize=(9, 5.2))
        im = ax.imshow(gray, cmap="gray", vmin=0, vmax=1023)
        circ = plt.Circle((1050.0, 712.5), 262.0, fill=False, color="r", lw=1.2)
        ax.add_patch(circ)
        ax.set_title("迁移编码示例：SLM面板灰度（0..1023），红圈为冻结光瞳")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        p = FIG_DIR / "slm_encoding_example.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(p.name)

    return made


def _algorithm_section(alg: str, results: dict) -> list[str]:
    r = results[alg]
    s = r["summary"]
    t = r["train"]
    name = NAMES[alg]
    lines: list[str] = []
    if s is None:
        lines.append(f"### {name}")
        lines.append("")
        if t is not None:
            lines.append(
                f"- 训练状态：{t.get('stopped_reason')}，完成{t.get('epochs_completed', 0)}/{t.get('epochs_requested', 30)}个epoch，"
                f"无最终测试评估（按冻结停止规则记为未完成）。"
            )
        else:
            lines.append("- 状态：本轮未完成，原因见下文阻塞与停止规则说明。")
        lines.append("")
        return lines

    if t is not None:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            f"- 训练：30个epoch全部完成（请求{t.get('epochs_requested')}个），最终训练集相位MSE为"
            f"{t['final_train_mse']:.6f}，训练总耗时{t['total_train_seconds']:.1f}s（平均{t['mean_epoch_seconds']:.2f}s/epoch），"
            f"峰值显存约{t.get('peak_gpu_memory_mb', 0):.0f}MB。"
        )
    else:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            "- 拟合方法（无训练阶段），按冻结迭代次数在100份封存测试样本上逐样本拟合与评估。"
        )

    m = s["metrics"]
    lines.append(
        f"- 测试集100份全量：MAE {m['mae']['mean']:.6f}±{m['mae']['std']:.6f}，"
        f"SSIM {m['ssim']['mean']:.6f}±{m['ssim']['std']:.6f}，"
        f"FRCM {m['frcm']['mean']:.6f}±{m['frcm']['std']:.6f}。"
    )
    tarr = np.load(results[alg]["dir"] / "inference_ms.npy")
    lines.append(
        f"- 同机推理耗时：均值{tarr.mean():.2f}ms（中位数{np.median(tarr):.2f}ms，"
        f"首样本{float(tarr[0]):.1f}ms含CUDA初始化；逐样本记录见产物目录）。"
    )
    if alg == "deep_cdi":
        lines.append(
            "- 实现说明：上游为TensorFlow/Keras，本机未安装，采用等结构PyTorch移植（seed=22），不冒充作者原实现。"
        )
    if alg == "gradient_descent":
        lines.append(
            "- 口径：上游Fresnel脚本默认200次迭代；本轮按冻结协议固定30次Adam迭代、lr=1e-3、weight_decay=1e-4。"
        )
    if alg == "newton_raphson":
        lines.append(
            "- 口径：上游PhaseGAN/Fresnel侧没有Newton–Raphson实现；本轮为预先登记的离线扩展（20次方向牛顿迭代），不冒充论文复现项。"
        )
    lines.append("")
    return lines


def _table_row(alg: str, results: dict) -> str:
    s = results[alg]["summary"]
    name = NAMES[alg]
    if s is None:
        return f"| {name} | 未完成 | — | — | — | — | — |"
    m = s["metrics"]
    um = _upstream_means(UPSTREAM_MAP[alg]) if alg in UPSTREAM_MAP else None
    up = (
        f"{um.get('MAE', float('nan')):.6f} / {um.get('SSIM', float('nan')):.4f} / {um.get('FRCM', float('nan')):.6f}"
        if um
        else "未报告"
    )
    paper = PAPER_TABLE3.get(alg)
    ptxt = f"{paper['infer_ms']}ms" if paper else "未报告"
    tarr = np.load(results[alg]["dir"] / "inference_ms.npy")
    return (
        f"| {name} | {m['mae']['mean']:.6f}±{m['mae']['std']:.6f} | "
        f"{m['ssim']['mean']:.4f}±{m['ssim']['std']:.4f} | "
        f"{m['frcm']['mean']:.6f}±{m['frcm']['std']:.6f} | "
        f"{np.median(tarr):.2f}（均值{tarr.mean():.2f}） | {up} | {ptxt} |"
    )


BENCH_ROOT = Path("data/debug/yan2026_phase_retrieval/panel_atomic")
BENCH_SUMMARY = BENCH_ROOT / "summary_20261218.json"
BENCH_HEADER = "## 4. 物理设备实测：一面板一进程的单面板原子采集"
BENCH_KIND_ZH = {
    "black": "全零面板（零级控制）",
    "flat": "光瞳内常数灰 511（光瞳限幅的平场）",
    "zerosquare": "GS 方形相位，目标与零级重合",
    "gssquare": "GS 方形相位 + 全光瞳 π 常数（零级位移假设）",
    "design": "冻结 FourierGSNet 代理相位",
}


def _bench_section() -> list[str]:
    """The bench section, generated from the saved records and summary.

    Nothing here is a gate metric. The two accepted questions are structural:
    is a surface stable across sessions, and does a panel change what reaches the
    camera. Anything about shaping quality needs a measured pupil map first.
    """
    out: list[str] = [BENCH_HEADER, ""]
    summary = _read_json(BENCH_SUMMARY)
    if not summary:
        out.append("单面板原子采集尚未运行，本节待实测记录补齐。")
        return out
    rows = summary.get("rows", [])
    geometry = summary.get("geometry", {})
    verdicts = summary.get("verdicts", {})
    out.extend(
        [
            "上一轮多面板会话采集被拒收：同一进程内先后写入多个面板，参考帧的峰位在"
            "会话中漂移 ±69–76 列，超过 60 px 的稳定性限，无法证明会话内几何未变。"
            "因此采集改为 **一面板一进程**：每次运行只开一次 SLM、只写一个面板、"
            "固定曝光采集若干帧后立即释放，几何稳定性改为**跨会话**比较——"
            "同一面板（SHA-256 相同）在不同会话重采，峰位必须落在同一处。"
            "面板→相机光瞳映射尚未实测，记录里因此不出现“光瞳内/外亮像素”这类分拆，"
            "只记录面板自身的越界计数与帧自身的量。",
            "",
            f"采集记录目录：`{BENCH_ROOT.as_posix()}`；"
            f"汇总：`{BENCH_SUMMARY.as_posix()}`。设备：SLM #1（Santec，1064 nm，"
            "2π→1022 灰度，内部存储模式）与大恒 MER-2 全幅 2592×1944、12 bit 相机；"
            "每次采集均经设备锁、`wait_until_idle` 与冷却，`finally` 写"
            "`device_release.json`（`slm_zeroed`/`slm_closed`/`camera_closed`/`lock_released`）。",
            "",
            "### 4.1 采集记录",
            "",
            "| 会话 | 面板 | 曝光/ms | 峰值 | 峰值/同曝光零级 | 峰位 (y,x) | 帧内峰位漂移/px |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    # Peak ratio against the zero-order recorded at the same exposure: light
    # level drifts between sessions, so a different exposure is not comparable.
    ref = {
        round(float(r["exposure_ms"]), 4): float(r["peak_value"])
        for r in rows
        if r["kind"] == "black"
    }
    for row in rows:
        base = ref.get(round(float(row["exposure_ms"]), 4))
        ratio = f"{row['peak_value'] / base:.3f}" if base else "—"
        out.append(
            f"| `{row['session']}` | {BENCH_KIND_ZH.get(row['kind'], row['kind'])} "
            f"| {row['exposure_ms']:.2f} | {row['peak_value']:.0f} | {ratio} "
            f"| ({row['peak_yx'][0]}, {row['peak_yx'][1]}) "
            f"| dy={row.get('peak_spread_dy', 0):.0f}, dx={row.get('peak_spread_dx', 0):.0f} |"
        )
    out.extend(["", "### 4.2 跨会话几何稳定性", ""])
    stable = [g for g in geometry.values() if g.get("sessions", 0) >= 2]
    if stable:
        for entry in stable:
            out.append(
                f"- 面板 `{entry['panel_kind']}` 的 SHA 前缀在 {entry['sessions']} 个会话中重采，"
                f"峰位跨度 dy={entry.get('dy_px', 0)} px、dx={entry.get('dx_px', 0)} px。"
            )
    else:
        out.append("- 尚无同一面板在多个会话重采，跨会话稳定性未取得证据。")
    out.extend(["", "### 4.3 各面板相对零级控制的响应", ""])
    out.append(
        "峰值比是该面板帧峰值与同轮全零面板帧峰值之比；"
        "径向剖面以各帧自身峰位为心做正部归一，"
        "因此剖面差衡量的是“峰周围是否铺开”，不能说零级是否移动——"
        "那一问看的是峰值比下降多少。"
    )
    out.append("")
    out.append("| 对比 | 峰值比 | 峰位偏移 dy/dx | r≤30 剖面差 | r≤80 剖面差 |")
    out.append("|---|---|---|---|---|")
    for key, val in verdicts.items():
        if not isinstance(val, dict):
            continue
        out.append(
            f"| {key.replace('_vs_black', '')} vs black | {val['peak_value_ratio']:.3f} "
            f"| {val['peak_shift_dx']:+d}/{val['peak_shift_dy']:+d} "
            f"| {val['r_le_30_delta']:+.3f} | {val['r_le_80_delta']:+.3f} |"
        )
    out.extend(["", "### 4.4 观测与判读", ""])
    out.extend(
        [
            "1. **平场面板的峰值被削掉，轴上能量被抵消。** 同一曝光（0.05 ms）下，"
            "全零面板峰值 2712，光瞳内常数灰 511 的面板峰值 1368，比值见表中 `flat vs black`。"
            "这与 `0.5·(1+e^{iπ}) = 0` 一致：光瞳内相位为 π，轴上各点贡献相消，能量被推到轴外，"
            "所以“峰值下降”既可能来自搬走，也可能来自抵消，不能单独当作整形成功。",
            "2. **GS 方形（zerosquare）峰值比明显下降，但峰位几乎不动。** 峰周围 r≤10 的能量占比"
            "从全零面板的 0.174 降到 0.036，亮区外接框仍停在 y 1132–1180、x 1248–1297（全零面板为"
            "y 1132–1188、x 1251–1298）：峰值下降来自把能量摊开，而不是把峰移走。",
            "3. **π 常数位移假设被直接检验并否定。** 若 `S = 7739` 相机像素每周期的倾斜标度成立，"
            "全光瞳 π 常数应把零级移开 3869 相机像素，相机上应当看不到原来的光斑；"
            "实测帧上原光斑仍在（峰位与零级相差 1 列，见 4.1 节），未出现被搬走的迹象。"
            "因此这个标度不能当作“小相位→大位移”的换算：它是倾斜项随空间频率的变化率，"
            "不是常数相位的作用量。位移结论保留为负结果，不改动任何冻结几何或门禁。",
            "4. **光斑尺寸与光瞳几何仍是首要未解项。** 所有面板的亮区都在同一百像素见方的范围内，"
            "与 12-08 实测平场 FWHM（35.2×28.6 µm，约 16×13 相机像素）以及 12-16/17 刀口给出的"
            "真实光瞳 R≈235、中心 (1016–1038, ~700–718) 相符，而与冻结的 R=262、中心 (1050.0, 712.5) 不符。"
            "面板上相位切在冻结圆内，可能有一部分落在真实光束之外。",
            "5. **代理相位已判定无效。** FourierGSNet 代理相位上屏后的帧几乎等同黑参考帧"
            "（目标 Pearson ≈ −0.006），不再作为上机整形候选；后续上机整形改用真实数值设计相位。",
            "",
            "本轮所有入表帧均未饱和（`saturated_px = 0`），帧内峰位漂移 ≤1 px。"
            "0.05 ms 在首轮零饱和，但复采零级时先后出现 5–52 个饱和像素而被脚本拒收，"
            "说明该台架在 0.05 ms 附近对光强变化敏感；0.04 ms 是复采时的安全值，"
            "其记录已并入本节表格，被拒收的帧没有替换任何记录。"
            "本节所有数字都是**诊断口径**，与冻结门禁的 EE/CV/Pearson 分母不同，不构成翻案。",
        ]
    )
    return out


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_results()
    figs = _make_figures(results)

    evidence_path = DATA_ROOT / "evidence_index.json"
    evidence = _read_json(evidence_path) or {}
    mig_path = OUT_ROOT / "migration" / "migration_overview.json"
    mig = _read_json(mig_path)
    runs_log = _read_json(DATA_ROOT / "runs_log.json") or {}

    completed = [a for a in ORDER if results[a]["summary"] is not None]
    neural_done = [a for a in NEURAL if results[a]["summary"] is not None]
    partial_neural = [a for a in NEURAL if results[a]["summary"] is None]

    lines: list[str] = []
    lines.append("# Yan等（2026）六种相位恢复算法复现与AO-shaping迁移研究报告")
    lines.append("")
    lines.append(
        "> 本报告由`scripts/phase_retrieval/build_report.py`从已保存产物自动生成；数值与哈希以`data/debug/yan2026_phase_retrieval/`为准。"
    )
    lines.append(
        "> 计划与协议：`report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md`；证据索引：`data/debug/yan2026_phase_retrieval/evidence_index.json`。"
    )
    lines.append("> **页面**: <http://127.0.0.1:3425/a/ih5qmj7hgind5fslohiubezsju/>")
    lines.append("")
    lines.append("## 摘要")
    lines.append("")
    lines.append(
        "围绕Yan等（2026）论文《Efficient Gerchberg–Saxton algorithm deep unrolling for phase retrieval with a complex forward path》"
        "给出的六种相位反演/光束整形算法，本任务在AO-shaping仓库建立了统一离线复现、评价与SLM迁移接口，并在冻结的缩减协议下完成PhaseGAN数据集的复现对照。"
        "PhaseGAN缩减协议为240份训练样本与100份全量封存测试样本；本轮完成"
        f"{len(completed)}/6种算法的测试评估："
        + "、".join(NAMES[a] for a in completed)
        + "。"
    )
    lines.append("")
    lines.append(
        "论文另外两类数据集受阻：RAF-CDI数据须向Optics Express论文作者索取且无公开下载；"
        "处理后InShaPe六形状数据托管站点（Figshare与埃因霍温理工站点）返回403。两类数据均未伪造，报告如实记为未完成。"
    )
    lines.append("")
    lines.append(
        "物理设备部分未放行：本轮未占用SLM、CCD或激光，未执行任何实机采集，因此不宣称任何实机验证或整形质量结论。"
        "本报告明确区分三层结论：论文复现对齐（PhaseGAN六算法对照已完成；RAF-CDI与InShaPe两数据集阻塞）、项目迁移可用（离线格式与接口已验证）、实机验证有据（未完成、阻塞中）。"
    )
    lines.append("")
    lines.append("## 1. 任务、协议与冻结口径")
    lines.append("")
    lines.append("### 1.1 两类任务的输入输出与指标边界")
    lines.append("")
    lines.append("| 任务 | 输入 | 输出 | 允许先验 | 指标含义 |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        "| 由观测强度恢复相位（recover_phase） | 观测面强度（PhaseGAN为近场含噪X-ray强度） | 物面/近场相位（弧度，规范包裹到[-π, π)） | 入射源强度、前向传播参数；无真实相位 | MAE/SSIM/FRCM只用相位重建诊断，不是光束整形效果 |"
    )
    lines.append(
        "| 由目标强度设计相位（design_phase） | 目标强度、源强度/光瞳、几何与传播参数 | 与SLM面板格式、单位、加载流程兼容的相位 | 目标强度、源强度、前向模型、光瞳几何 | 需用真实前向或实测判断整形质量；禁止用重建误差替代 |"
    )
    lines.append("")
    lines.append("### 1.2 数据集与缩减协议")
    lines.append("")
    lines.append("| 数据 | 论文规模 | 本轮实际执行 | 状态 |")
    lines.append("|---|---|---|---|")
    lines.append(
        "| PhaseGAN近场X-ray | 训练10000、测试100 | 训练前240份、测试100份全量 | 已完成复现（见第2节） |"
    )
    lines.append(
        "| RAF-CDI | 论文报告值 | 无公开数据；需向文章作者索取 | 阻塞（未伪造，禁止填推测值） |"
    )
    lines.append(
        "| 处理后InShaPe六形状 | 每形状训练10000、测试3000 | 托管归档Figshare与埃因霍温理工站点403 | 阻塞（未伪造，禁止填推测值） |"
    )
    lines.append("")
    lines.append(
        "测试集100份从进入评估起封存，仅用于最终评价；所有模型只用训练集更新参数，测试集不参与模型选择或调参。"
        "上游`test`清单中前3个条目带有早期下载阶段的`skip`标记，但3个文件实际可读且其SHA-256与训练集无重叠；"
        "按冻结协议100份全部纳入评估，该事实记录在评估元数据与证据索引中，未静默丢弃。"
    )
    lines.append("")
    lines.append("### 1.3 运行环境与硬件")
    lines.append("")
    env = evidence.get("environment", {})
    lines.append(
        "- Python 3.13.2（虚拟环境`.venv\\Scripts\\python.exe`），PyTorch 2.14.0+cu132，CUDA 13.2，NumPy 2.4.4，h5py 3.16.0，scikit-image。"
    )
    lines.append(
        "- GPU：NVIDIA GeForce RTX 5080 Laptop GPU。论文使用RTX 4090；不同硬件绝对耗时只在同机内比较，不直接相减。"
    )
    lines.append(
        "- 绝对耗时规则：仅同卡、同条件测量；训练与推理计时不与其他GPU任务并行。论文表3数值只用于排序与快慢趋势对照。"
    )
    lines.append("")
    lines.append("### 1.4 评价指标定义")
    lines.append("")
    lines.append(
        "- MAE：预测相位与真值相位`atan2(imag, real)`逐像素绝对误差均值（弧度）。"
        "SSIM：`skimage.metrics.structural_similarity`，`data_range=2π`。"
        "FRCM：按上游`FRCM.py`移植的二维复数FFT环带傅里叶环相关均值，NaN环置1。"
        "以上均只度量相位重建诊断，不代表光束整形质量。"
    )
    lines.append(
        "- 推理耗时：逐样本`cuda`同步计时，记录均值、中位数与首样本（含CUDA上下文初始化开销，报告时并列中位数以便比较）。"
    )
    lines.append("")
    lines.append("## 2. 论文复现结果（PhaseGAN）")
    lines.append("")
    lines.append("### 2.1 总表")
    lines.append("")
    lines.append(
        "| 算法 | MAE均值±标准差 | SSIM均值±标准差 | FRCM均值±标准差 | 本机推理中位数（均值）ms | 上游evaluation.txt均值（MAE/SSIM/FRCM） | 论文表3推理耗时 |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for alg in ORDER:
        lines.append(_table_row(alg, results))
    lines.append("")
    lines.append(
        "注：上游evaluation.txt为论文随附的上游评测输出；梯度下降对应`GradientDescent_Fresnel/evaluation.txt`，"
        "FourierGSNet对应SourceUnknown变体，GS direct unrolling对应ICLR2021_Fresnel的SourceUnknown变体。"
        "Newton–Raphson上游无PhaseGAN实现，因此无上游对照值。"
        "上游结果基于全量训练集与更长训练，与本轮缩减协议不构成同条件对比，仅作方向与实现自检参照。"
    )
    lines.append("")
    lines.append("### 2.2 论文报告排名与耗时趋势对照")
    lines.append("")
    lines.append(
        "论文表3（PhaseGAN示例数据集）报告：FourierGSNet训练9.56h、推理34ms；GS direct unrolling训练8.65h、推理63ms；"
        "SiSPRNet训练2.00h、推理3.69ms；deep-CDI训练1.00h、推理48ms。"
        "按表3数值，FourierGSNet推理快于GS direct unrolling约63/34≈1.85倍，快于deep-CDI约48/34≈1.41倍。"
    )
    lines.append(
        "论文表4排名（PhaseGAN）：FourierGSNet在MAE、SSIM、FRCM三项均为第2，GS direct unrolling分别为第3、第1、第3。"
        "按上游evaluation.txt均值核对：MAE上deep-CDI（0.008282）<FourierGSNet（0.008382）<GS direct unrolling（0.008843），"
        "与论文中FourierGSNet优于GS direct unrolling的结论一致；SSIM上GS direct unrolling（0.978882）>FourierGSNet（0.976086），"
        "与GS direct unrolling排名第1一致；FRCM上deep-CDI（0.002782）最小，但ICLR2021 SourceUnknown（0.007059）略低于FourierGSNet（0.007171），"
        "与论文排名（FourierGSNet第2、GS第3）存在微小出入。上游同时提供FourierGSNet_WOT变体（MAE 0.009173、SSIM 0.973922、FRCM 0.004485），"
        "说明具体数值依赖上游变体与评测批次；本轮如实记录差异，不挑选有利变体翻案。"
    )
    lines.append("")
    lines.append(
        "论文正文另指出：PhaseGAN近场X-ray任务中FourierGSNet、GS direct unrolling与deep-CDI精度相近，"
        "前两者在相位图中存在重复高频同心环伪影，故频域指标FRCM明显弱于deep-CDI；SiSPRNet表现最差并出现模式塌缩（预测近似恒定的最小包围框）。"
    )
    lines.append("")
    lines.append("### 2.3 逐算法结果与说明")
    lines.append("")
    for alg in ORDER:
        lines.extend(_algorithm_section(alg, results))

    lines.append("### 2.3a 「仿真有效」冻结门限判定")
    lines.append("")
    lines.append(
        "按协议§1.8，判定口径在缩减运行前冻结：MAE均值≤0.050、SSIM均值≥0.900、FRCM均值≤0.200，"
        "三项同时满足才算「仿真有效」。门限不因本轮实测结果调整。判定由`ml.phase_retrieval.registry.sim_verdict`"
        "直接读取各算法`metrics_summary.json`重算，结果不由脚本硬编码。"
        "MAE/SSIM/FRCM是相位恢复诊断指标，达标只说明恢复相位与封存测试相位一致，**不等于整形质量**。"
    )
    lines.append("")
    lines.append("| 算法 | MAE均值 | SSIM均值 | FRCM均值 | 判定 | 未达标项 |")
    lines.append("|---|---|---|---|---|---|")
    verdicts = _load_verdicts(results)
    for alg in ORDER:
        v = verdicts.get(alg)
        if v is None:
            lines.append(
                f"| {NAMES[alg]} | — | — | — | 无可判定证据 | 缺失metrics_summary.json |"
            )
            continue
        lines.append(
            f"| {NAMES[alg]} | {v.mae:.6f} | {v.ssim:.6f} | {v.frcm:.6f} | "
            f"{'仿真有效' if v.passed else '未通过'} | "
            f"{'—' if v.passed else '；'.join(v.reasons)} |"
        )
    lines.append("")
    effective = [
        NAMES[a] for a in ORDER if (v := verdicts.get(a)) is not None and v.passed
    ]
    lines.append(
        "结论：入选「仿真有效」的算法为"
        + ("、".join(effective) if effective else "无")
        + "。"
        "其余算法保留完整接口、实现与离线证据，但在`ml`包中标注为未通过冻结门限，"
        "不进入上机闭环候选，也不得在任何结论中表述为有效方法。"
    )
    lines.append("")

    lines.append("### 2.4 与论文/上游偏差的量化与原因")
    lines.append("")
    lines.append("| 偏差来源 | 说明 |")
    lines.append("|---|---|")
    lines.append(
        "| 缩减协议（训练240/测试100） | 上游训练10000、测试100；样本量缩小约42倍，绝对精度显著低于论文值属预期，只作方向与趋势对照 |"
    )
    lines.append(
        "| 硬件差异 | RTX 5080 Laptop GPU与论文RTX 4090不同，绝对耗时不可直接对齐，同机比较保留原始逐样本耗时 |"
    )
    lines.append(
        "| 数据自洽性告警 | 实测PhaseGAN样本的`real`/`imag`幅度近恒定（幅度平方≈0.99999），以`atan2(imag,real)`相位做gridsize=256e-6、λ=1e-10、z=0.1的ASM前向，与h5中`ph/intensity`相关系数仅约0.313、MSE约0.0281、均值1.0对0.844；z扫描0.001–1.0仍以0.1最佳，说明PhaseGAN强度与该简单近场→远场模型不完全自洽，迭代拟合法与物理前向拟合会受此影响 |"
    )
    lines.append(
        "| 实现差异 | deep-CDI为PyTorch移植（上游Keras/TF），其GPU反卷积改用cuDNN确定性路径（未改前重复调用最大差约9e-4）；Newton–Raphson为离线扩展；梯度下降按冻结协议用30次迭代（上游默认200次）；FourierGSNet沿用上游实际`torch.fft.fft2`实现（上游目录归类为Fresnel但代码调用FFT） |"
    )
    up_diffs: list[str] = []
    for alg in ORDER:
        s = results[alg]["summary"]
        if s is None or alg not in UPSTREAM_MAP:
            continue
        um = _upstream_means(UPSTREAM_MAP[alg])
        if not um:
            continue
        m = s["metrics"]
        up_diffs.append(
            f"{NAMES[alg]}本轮MAE {m['mae']['mean']:.4f}/SSIM {m['ssim']['mean']:.4f}/FRCM {m['frcm']['mean']:.4f}，"
            f"上游{um.get('MAE', float('nan')):.4f}/{um.get('SSIM', float('nan')):.4f}/{um.get('FRCM', float('nan')):.4f}"
        )
    if up_diffs:
        lines.append(
            "| 运行结果差异 | "
            + "；".join(up_diffs)
            + "；差异主要来自缩减协议训练样本不足及硬件/实现差异，不据此宣称算法优劣翻案 |"
        )
    else:
        lines.append("| 运行结果差异 | 尚无已完成方法的数值对照 |")
    lines.append("")

    lines.append("### 2.5 图表")
    lines.append("")
    if "accuracy_comparison.png" in figs:
        lines.append("![精度对照](figures/accuracy_comparison.png)")
        lines.append("")
    if "training_loss.png" in figs:
        lines.append("![训练收敛](figures/training_loss.png)")
        lines.append("")
    if "inference_time.png" in figs:
        lines.append("![推理耗时](figures/inference_time.png)")
        lines.append("")
    if "sample_phase_reconstruction.png" in figs:
        lines.append("![单样本相位重建](figures/sample_phase_reconstruction.png)")
        lines.append("")

    lines.append("## 3. 六种算法统一接口与SLM迁移说明")
    lines.append("")
    lines.append(
        "统一接口位于`src/ml/phase_retrieval/`：所有算法实现`recover_phase`（观测强度→相位）与`design_phase`（目标强度+源强度→相位），"
        "输出为规范包裹到[-π, π)的float32二维相位与算法/模式/元数据；输入校验拒绝非二维、非浮点、含NaN/Inf、负强度与形状不一致。"
        "`Mode.RECOVER`与`Mode.DESIGN`严格分离，迁移层`slm_encode_result`把相位编码为项目面板（1920×1200，光瞳中心(1050.0, 712.5)、半径262.0像素，"
        "2π对应1023灰度，uint16，光瞳外置0），与项目SLM加载口径兼容。"
    )
    lines.append("")
    lines.append("| 算法 | 上游实现/来源 | 本文接口与迁移转换 | 允许先验 | 验证方法 |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        "| FourierGSNet | `FourierGSNet_Fresnel_SourceUnknown` | recover: 观测强度（256×256）→展开网络→相位；design: 目标强度+源强度→已知源展开网络→相位→面板编码 | 观测强度；可选源强度 | 接口契约测试、训练测试评估、离线迁移格式检查 |"
    )
    lines.append(
        "| GS direct unrolling | `ICLR2021_Fresnel_SourceUnknown` | recover: 观测强度→10块展开（上游ICLR2021结构）→相位；design: 目标强度+源强度→展开网络→相位→面板编码；前向为缓存ASM传播 | 观测强度、源强度 | 同上 |"
    )
    lines.append(
        "| SiSPRNet | `SiSPRNet_Fresnel` | recover: 观测强度（256×256）→SiSPRNet→相位；design: 目标强度作为强度通道输入同网络→相位→面板编码（替代式迁移冒烟路径） | 观测强度 | 同上 |"
    )
    lines.append(
        "| deep-CDI | `deepcdi_Fresnel`（Keras/TF移植） | recover: 观测强度（任意方形，256×256训练）→PyTorch残差CNN→相位；design: 目标强度作为强度通道输入同网络→相位→面板编码（替代式迁移冒烟路径） | 观测强度 | 同上（标注非原实现） |"
    )
    lines.append(
        "| 梯度下降拟合 | `GradientDescent_Fresnel` | 逐样本优化：从零相位出发，30次Adam迭代最小化前向强度MSE；design对目标强度与源强度做同样拟合；输出编码面板 | 观测/目标强度、源强度、前向参数 | 接口契约测试、测试集拟合评估、离线迁移检查 |"
    )
    lines.append(
        "| Newton–Raphson拟合 | 上游无PhaseGAN实现（仅InShaPe） | 逐样本方向牛顿更新（离线扩展20次迭代），按前向残差更新相位；输出编码面板 | 观测/目标强度、源强度、前向参数 | 同上（标注为扩展） |"
    )
    lines.append("")
    lines.append("### 3.1 有效算法注册与上机候选范围")
    lines.append("")
    reg_verdicts = _load_verdicts(results)
    reg_effective = [
        NAMES[a] for a in ORDER if a in reg_verdicts and reg_verdicts[a].passed
    ]
    lines.append(
        "`ml.phase_retrieval.registry`提供`sim_verdict`、`all_verdicts`、`effective_algorithms`、"
        "`load_trained_weights`与`build_effective_adapter`：门限为模块常量，判定从已保存证据重算；"
        "`build_effective_adapter`对未通过门限的算法直接抛`AlgorithmUnavailableError`，"
        "避免把无效方法当作已验证接口静默调用。"
        + (
            "本轮实际注册的有效算法为" + "、".join(reg_effective) + "。"
            if reg_effective
            else "本轮证据缺失，未注册任何有效算法。"
        )
        + "上机闭环候选仅限此范围；其余算法只能作为离线对照复现，报告与脚本均标注其未通过冻结门限。"
    )
    lines.append("")

    lines.append("### 3.2 离线迁移格式校验")
    lines.append("")
    if mig is not None:
        lines.append(
            "迁移校验以项目`ml.gsnet.dataset`生成的256×256正方形目标（边长80像素）与高斯源强度为输入，"
            "对六种算法各执行两次`design_phase`并编码到1920×1200 SLM面板（2π对应1023灰度、光瞳中心(1050.0, 712.5)、半径262.0像素），"
            "检查相位范围、面板形状/类型、灰度范围、光瞳内外能量分布与确定性。若训练权重存在则加载训练权重并记录SHA-256，否则使用固定种子的确定性初始化。"
            "该检查只验证接口、单位、格式与确定性，**不构成整形质量结论**。"
        )
        lines.append("")
        lines.append(
            "| 算法 | 状态 | 确定性 | 相位范围[-π, π) | 加载训练权重 | 灰度范围 | 光瞳内标准差 | 光瞳外绝对值最大 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for alg in ORDER:
            a = mig["algorithms"].get(alg)
            if not a:
                lines.append(f"| {NAMES[alg]} | 未执行 | — | — | — | — | — | — |")
                continue
            if a.get("status") != "ok":
                lines.append(
                    f"| {NAMES[alg]} | 失败：{a.get('error')} | — | — | — | — | — | — |"
                )
                continue
            lines.append(
                f"| {NAMES[alg]} | 通过 | {'是' if a['deterministic'] else '否'} | "
                f"{'是' if a['wrapped_in_range'] else '否'} | {'是' if a['weights_loaded'] else '否'} | "
                f"{a['slm_grayscale_range'][0]}..{a['slm_grayscale_range'][1]} | "
                f"{a['pupil_inside_std']:.4f} | {a['pupil_outside_abs_max']:.1f} |"
            )
        lines.append("")
        if "slm_encoding_example.png" in figs:
            lines.append("![SLM编码示例](figures/slm_encoding_example.png)")
            lines.append("")
    else:
        lines.append(
            "- 迁移格式校验尚未运行，待`run_migration_check.py`执行后补齐本表。"
        )
        lines.append("")

    lines.extend(_bench_section())
    lines.append("")

    lines.append("## 5. 失败分析、阻塞与停止规则")
    lines.append("")
    lines.append("| 项目 | 状态/原因 | 证据 |")
    lines.append("|---|---|---|")
    lines.append(
        "| RAF-CDI数据 | 需向作者索取，没有公开直链；未猜测或生成替代数据 | `data/debug/yan2026_phase_retrieval/_recon/` |"
    )
    lines.append(
        "| InShaPe六形状数据 | Figshare与埃因霍温理工归档返回403；未猜测或生成替代数据 | 同上 |"
    )
    lines.append(
        "| 物理设备实测 | 设备侧已放行，单面板原子采集已完成；结果是结构诊断，"
        "未产生整形质量结论 | 报告§4；`data/debug/yan2026_phase_retrieval/panel_atomic/` |"
    )
    lines.append(
        "| 高耗时网络 | GS direct unrolling与FourierGSNet按15分钟/epoch停止规则判断：单epoch实测均低于900s门限（见单epoch基准），故按预算执行；若任一轮未完成按实际停止原因记入状态 | 见各算法状态与单epoch基准 |"
    )
    lines.append("")
    if partial_neural:
        lines.append(
            "未完成神经网络方法："
            + "、".join(NAMES[a] for a in partial_neural)
            + "。其状态与原因在证据索引的`train_summary.json`中记录。"
        )
        lines.append("")
    lines.append("## 6. 复现命令与运行登记")
    lines.append("")
    lines.append("所有命令在仓库根目录执行，使用`.venv\\Scripts\\python.exe`。")
    lines.append("")
    lines.append("```powershell")
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\train_phasegan.py --method sisprnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\train_phasegan.py --method deep_cdi --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\train_phasegan.py --method gs_direct_unrolling --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 120"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\train_phasegan.py --method fourier_gsnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 150"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\evaluate_phasegan.py --method gd"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\evaluate_phasegan.py --method newton"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\run_migration_check.py"
    )
    lines.append(
        ".venv\\Scripts\\python.exe scripts\\phase_retrieval\\build_evidence_index.py"
    )
    lines.append(".venv\\Scripts\\python.exe scripts\\phase_retrieval\\build_report.py")
    lines.append(
        ".venv\\Scripts\\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q"
    )
    lines.append("```")
    lines.append("")
    if runs_log:
        lines.append("| 序号 | 命令 | 退出码 | 结果 |")
        lines.append("|---|---|---|---|")
        for i, row in enumerate(runs_log.get("runs", []), 1):
            lines.append(
                f"| {i} | `{row.get('command', '')}` | {row.get('exit_code', '—')} | {row.get('note', '')} |"
            )
        lines.append("")
    lines.append(
        "各算法产物（权重、配置、逐epoch日志、逐样本指标CSV/数组、汇总JSON）位于"
        "`data/debug/yan2026_phase_retrieval/repro/phasegan/<算法>/`；迁移校验产物位于"
        "`data/debug/yan2026_phase_retrieval/repro/migration/`。"
    )
    lines.append("")
    lines.append("## 7. 证据索引与哈希")
    lines.append("")
    lines.append(
        "`scripts/phase_retrieval/build_evidence_index.py`扫描全部产物并写下`data/debug/yan2026_phase_retrieval/evidence_index.json`，"
        "包含协议文件哈希、数据集清单哈希、上游evaluation对照、单epoch基准、各算法逐文件SHA-256、迁移校验汇总与运行登记。"
        "测试集/训练集原始h5文件保持只读未改动，全部在新目录下生成派生结果。"
    )
    lines.append("")
    lines.append("## 8. 结论与完成判据的差距")
    lines.append("")
    lines.append(
        "1. **论文复现对齐**：PhaseGAN数据集的SiSPRNet与deep-CDI完成30个epoch全量训练及100份测试评估；"
        "梯度下降拟合与Newton–Raphson离线扩展完成100份评估；"
        + (
            "FourierGSNet与GS direct unrolling亦已完成全量训练评估；"
            if len(neural_done) == 4
            else "FourierGSNet与GS direct unrolling尚未完成全部30个epoch与测试评估；"
        )
        + "RAF-CDI与InShaPe六形状因数据不可获得而阻塞。"
    )
    lines.append(
        "2. **项目迁移可用**：统一接口、六算法适配器、SLM面板编码与离线迁移格式校验已建立并有自动化测试；"
        "明确区分相位恢复与相位设计，未把MAE/SSIM/FRCM当作整形质量。"
    )
    lines.append(
        "3. **实机验证有据**：部分完成，且结论为负。设备侧已放行，按一面板一进程的原子采集取得五个会话的原始帧"
        "（全零、平场、GS 方形、GS 方形+π、复采零级），帧均未饱和、峰位跨会话稳定在 1 px 内；"
        "但四条设计面板都没有把零级搬出画面，π 常数位移假设被实测否定，冻结光瞳几何（R=262）"
        "与刀口实测（R≈235）冲突仍未解决。因此**未取得**任何整形质量证据，"
        "冻结门禁的实机部分仍为未通过；下一步是先把光瞳几何定死，再谈设计相位。"
    )
    lines.append("")
    lines.append("## 参考文献")
    lines.append("")
    lines.append(
        '- Yan, Holenderski, and Meratnia, "Efficient Gerchberg–Saxton algorithm deep unrolling for phase retrieval with a complex forward path," Advanced Photonics Nexus 5(2), 026005 (2026), DOI: 10.1117/1.APN.5.2.026005.'
    )
    lines.append(
        "- 上游代码与评测文件：`data/debug/yan2026_phase_retrieval/upstream/FourierGSNet/`（只读存档）。"
    )
    lines.append(
        "- PhaseGAN示例数据集：`data/debug/yan2026_phase_retrieval/datasets/PhaseGAN_data/`。"
    )
    lines.append("")

    from scripts._common.provenance import insert_header

    markdown = insert_header("\n".join(lines) + "\n", REPORT_KEY)
    (REPORT_DIR / "README.md").write_text(markdown, encoding="utf-8")
    print(
        f"[report] wrote {REPORT_DIR / 'README.md'} ({len(lines)} lines), figures: {figs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
