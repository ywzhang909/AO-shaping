"""前向预测精度的离线评价基线（冻结参数、只读数据、不接触设备）。

用途
----
给 ``data/capture/multishape_20261210/`` 落盘即跑的评估骨架：按
``shape × phase 档`` 分层输出「模型预测 vs 实测」，留出形状只打分、不进任何
聚合、不参与阈值选择。

口径
----
* measured：``raw_frames`` 各帧平均后，按数据自带的 ``camera_xy`` 四舍五入
  采样。与 ``pilot_multishape_acceptance_probe_20261128`` 一致（整数像素近似；
  越界直接报错，不补零——补零会伪造黑边并把 Pearson / CV 一起拉偏）。
* model：冻结检查点的 ``FrozenDefocusForward``。输入是该样本 ``panel_phase``
  （1200×1920 面板命令）按 ``grid_size`` 铺满 1920 px 双线性降采样成控制网格；
  ``exposure_ms`` 取该样本采集记录（``bias_counts`` 口径必需）。
  ``--origin-center batch``（默认）把检查点 ``origin_xy`` 换成该批相机窗的中心，
  属于**几何对齐**，不改增益/背景/Zernike/离焦等任何其它参数；
  ``--origin-center checkpoint`` 保留检查点原值，用于跨批对照。
* 指标全部复用 ``analyze_fwdmodel_fit.py``：``pearson`` / ``spearman`` /
  ``nrmse`` / ``affine_fit`` / ``shape_residual``；窗口 EE 与 CV 复用
  ``beam_metrics.masked_energy_fraction`` / ``masked_cv`` 的唯一口径。
* 数据格式：``npz``（capture_records.pkl + capture_*.npz）、``bench_verify``
  （verify_*/ + phases/）、``stage3``（stage3_manifest.json + frames/ + phases/）。
  Stage-3 不落 ``camera_xy`` / ``target`` / ``core``：采样网格按相机窗中心
  与帧尺寸以 2 px 步长重建，目标相关指标（EE、target_pearson）留空，
  **不伪造目标掩膜**。

留出隔离
--------
``HOLDOUT_DIRS`` 是唯一的留出目录常量；``--holdout-shapes`` 声明留出形状；
Stage-3 manifest 的 ``held_out`` 标记直接生效。任一命中的样本只进入「留出」
段落，不进入任何中位数/四分位计算，也不得据此调参。

边界
----
离线精度 ≠ 机上判据通过。本脚本不产生、也不推断任何「机上对齐」结论。

用法
----
    python scripts/slm/eval_forward_prediction_baseline_20261210.py \
        data/debug/slm_transfer/pilot_multishape_20261128_4shapes \
        --holdout-shapes star \
        --output data/debug/forward_baseline_20261210/pilot

    # 只从已落盘的 per_sample.json 重算聚合（不跑模型）
    python scripts/slm/eval_forward_prediction_baseline_20261210.py \
        --analyze-only --output data/debug/forward_baseline_20261210/pilot
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.slm.analyze_fwdmodel_fit import (
    nrmse,
    pearson,
    shape_residual,
    spearman,
)

#: 默认冻结检查点：生产 M3 照明 refit。
DEFAULT_CHECKPOINT = ROOT / "data/slm_models/22030090/latest"

# ---------------------------------------------------------------------------
# 留出集隔离：唯一常量。审查时只看这里 + --holdout-shapes。
# ---------------------------------------------------------------------------
HOLDOUT_DIRS: tuple[Path, ...] = (
    ROOT / "data/capture/multishape_20261210/holdout",
)

#: 正式划分声明文件（可选）。存在时其中 ``holdout_shapes`` 优先于 CLI 缺省值。
SPLIT_FILE = ROOT / "data/capture/multishape_20261210/split.json"

KNOWN_SHAPES = ("square", "triangle", "circle", "star", "cross", "line", "ring")

#: 指标名 → 是否越大越好（仅用于 README/表头标注，不参与任何阈值判断）。
METRIC_ORDER = (
    "pearson",
    "pearson_aligned",
    "spearman",
    "nrmse",
    "shape_residual",
    "affine_gain",
    "ee_roi_model",
    "ee_roi_measured",
    "core_cv_model",
    "core_cv_measured",
    "target_pearson_model",
    "target_pearson_measured",
    "peak_ratio",
)


@dataclass
class Sample:
    """一个「相位 → 实测帧」样本（路径与标签，不缓存大数组）。"""

    dataset: str
    label: str
    shape: str
    tier: str
    exposure_ms: float
    frame_path: str
    phase_path: str
    schema: str = "npz"
    holdout_explicit: bool = False
    window_centre: tuple[float, float] | None = None
    beam_centre: tuple[float, float] | None = None

    @property
    def holdout_by_dir(self) -> bool:
        p = Path(self.frame_path).resolve()
        return any(_is_within(p, d.resolve()) for d in HOLDOUT_DIRS)


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# 数据适配器
# ---------------------------------------------------------------------------
def _shape_tier(label: str) -> tuple[str, str]:
    """``square_seed`` → ``("square", "seed")``；未知形状原样返回。"""
    parts = label.split("_")
    shape = parts[0] if parts and parts[0] in KNOWN_SHAPES else label
    tier = parts[-1] if len(parts) > 1 else "single"
    return shape, tier


def _discover_npz_batch(directory: Path) -> tuple[list[Sample], list[str]]:
    """``capture_*.npz`` + ``capture_records.pkl``（pilot / 正式批次格式）。"""
    records_path = directory / "capture_records.pkl"
    if not records_path.is_file():
        raise FileNotFoundError(f"{directory}: 缺 capture_records.pkl")
    records = pickle.loads(records_path.read_bytes())
    samples: list[Sample] = []
    for rec in records:
        label = str(rec["label"])
        shape, tier = _shape_tier(label)
        frames = rec.get("frames") or []
        exposure = float(frames[0].get("exposure_ms", 0.0)) if frames else 0.0
        samples.append(
            Sample(
                dataset=directory.name,
                label=label,
                shape=shape,
                tier=tier,
                exposure_ms=exposure,
                frame_path=str(directory / str(rec["file"])),
                phase_path=str(directory / str(rec["file"])),
            )
        )
    return samples, []


def _discover_bench_verify(directory: Path) -> tuple[list[Sample], list[str]]:
    """``verify_<ts>/`` 目录：帧 ``{shape}_{variant}.npy`` + 上层 ``phases/``。

    ``phases/{shape}_{variant}.npz`` 提供 ``panel_phase``/``target``/``core``，
    ``phases/camera_xy.npy`` 提供采样网格，``capture_manifest.json`` 提供曝光。
    缺对应相位文件的帧（例如 inverted 相位只存了 gray 面板图、没有完整命令）跳过并告警。
    """
    phases_dir = directory.parent / "phases"
    manifest = json.loads((directory / "capture_manifest.json").read_text(encoding="utf-8"))
    frame_meta = manifest.get("frames") or {}
    samples: list[Sample] = []
    warnings: list[str] = []
    for frame_path in sorted(directory.glob("*.npy")):
        name = frame_path.stem
        if not name.endswith(("_transfer", "_inverted")):
            continue
        shape, _ = _shape_tier(name)
        # ``_transfer`` 帧对应 phases 里的 ``{shape}_final.npz``（transfer 优化器终态）。
        candidates = [phases_dir / f"{name}.npz"]
        if name.endswith("_transfer"):
            candidates.append(phases_dir / f"{shape}_final.npz")
        phase_path = next((p for p in candidates if p.is_file()), None)
        if phase_path is None:
            warnings.append(
                f"{directory.name}/{name}: 无 phases/{name}.npz，跳过（面板命令未随帧落盘）"
            )
            continue
        _, tier = _shape_tier(phase_path.stem)
        meta = frame_meta.get(f"{frame_path.name}") or {}
        samples.append(
            Sample(
                dataset=directory.name,
                label=name,
                shape=shape,
                tier=tier,
                exposure_ms=float(meta.get("exposure_ms", 0.0)),
                frame_path=str(frame_path),
                phase_path=str(phase_path),
            )
        )
    return samples, warnings


def _discover_stage3(directory: Path) -> tuple[list[Sample], list[str]]:
    """``stage3_manifest.json`` 批次：帧/相位/掩膜分目录存放。

    Stage-3 不落 `camera_xy` 与目标掩膜：采样网格由光束中心（平场参考帧峰值）
    与帧尺寸以 2 px 步长重建（最多 221×221），目标相关指标记 `None`，不伪造目标。
    平场/整形帧峰值即 0 级光斑位置，是 Stage-3（纯 mask 相位）里实测能量的
    唯一主要承载；用它对齐模型 origin，几何才与 npz/bench 批同口径。
    """
    manifest_path = directory / "stage3_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    camera = (manifest.get("devices") or {}).get("camera") or {}
    centre = camera.get("window_centre")
    centre = (float(centre[0]), float(centre[1])) if centre else None
    beam: tuple[float, float] | None = None
    refs = manifest.get("references") or {}
    peak = (refs.get("flat_start") or {}).get("peak_xy_cam")
    if isinstance(peak, (list, tuple)) and len(peak) == 2:
        beam = (float(peak[0]), float(peak[1]))
    samples: list[Sample] = []
    warnings: list[str] = []
    for frame in manifest.get("frames") or []:
        if frame.get("status") != "ok" or not frame.get("saved"):
            warnings.append(f"{directory.name}/{frame.get('stem', '?')}: 非有效帧，跳过")
            continue
        shape = str(frame["shape"])
        samples.append(
            Sample(
                dataset=directory.name,
                label=str(frame.get("frame_path") or f"{shape}_A{frame.get('amplitude_index')}"),
                shape=shape,
                tier=f"A{int(frame['amplitude_index']):02d}",
                exposure_ms=float(frame.get("exposure_ms", 0.0)),
                frame_path=str(directory / frame["frame_path"]),
                phase_path=str(directory / frame["phase_path"]),
                schema="stage3",
                holdout_explicit=bool(frame.get("held_out", False)),
                window_centre=centre,
                beam_centre=beam,
            )
        )
    return samples, warnings


def discover(directory: Path, schema: str) -> tuple[list[Sample], list[str]]:
    if schema == "npz" or (schema == "auto" and (directory / "capture_records.pkl").is_file()):
        return _discover_npz_batch(directory)
    if schema == "bench_verify" or (
        schema == "auto" and (directory / "capture_manifest.json").is_file()
    ):
        return _discover_bench_verify(directory)
    if schema == "stage3" or (
        schema == "auto" and (directory / "stage3_manifest.json").is_file()
    ):
        return _discover_stage3(directory)
    raise ValueError(f"{directory}: 无法识别数据格式（试 --schema npz|bench_verify|stage3）")


# ---------------------------------------------------------------------------
# 读样本 → measured / target / core / panel_phase
# ---------------------------------------------------------------------------
def _load_sample(sample: Sample) -> dict[str, Any]:
    frame_file = Path(sample.frame_path)
    xy_offset: tuple[float, float] = (0.0, 0.0)
    if sample.schema == "stage3":
        # 无 camera_xy / target：按 2 px 步长在 ROI 内重建采样网格；目标相关指标留空。
        frames = np.asarray(np.load(frame_file), dtype=np.float64)[None, ...]
        panel_phase = np.asarray(np.load(sample.phase_path), dtype=np.float32)
        h, w = frames.shape[1:]
        n = min(221, (h - 1) // 2 + 1, (w - 1) // 2 + 1)
        # 采样网格中心：光束中心（平场 0 级光斑）优先，回退窗中心/帧中心。
        centre = sample.beam_centre or sample.window_centre or ((w - 1) / 2.0, (h - 1) / 2.0)
        cx, cy = centre
        xs = cx + (np.arange(n) - (n - 1) / 2.0) * 2.0
        ys = cy + (np.arange(n) - (n - 1) / 2.0) * 2.0
        gx, gy = np.meshgrid(xs, ys)
        xy = np.stack((gx, gy), axis=-1)
        # xy 是绝对相机坐标；帧是 ROI 裁剪，取样时需减窗口左上角。
        wcx, wcy = sample.window_centre or ((w - 1) / 2.0, (h - 1) / 2.0)
        xy_offset = (wcx - w // 2, wcy - h // 2)
        target = None
        core = None
    elif frame_file.suffix == ".npz":
        with np.load(frame_file, allow_pickle=True) as saved:
            for key in ("raw_frames", "camera_xy", "target", "core", "panel_phase"):
                if key not in saved.files:
                    raise KeyError(f"{frame_file.name}: 缺 '{key}'")
            frames = np.asarray(saved["raw_frames"], dtype=np.float64)
            xy = np.asarray(saved["camera_xy"], dtype=np.float64)
            target = np.asarray(saved["target"])
            core = np.asarray(saved["core"], dtype=bool)
            panel_phase = np.asarray(saved["panel_phase"], dtype=np.float32)
    else:
        phases_dir = frame_file.parent.parent / "phases"
        with np.load(Path(sample.phase_path), allow_pickle=True) as saved:
            target = np.asarray(saved["target"])
            core = np.asarray(saved["core"], dtype=bool)
            panel_phase = np.asarray(saved["panel_phase"], dtype=np.float32)
        frames = np.asarray(np.load(frame_file, mmap_mode="r"), dtype=np.float64)
        xy = np.asarray(np.load(phases_dir / "camera_xy.npy"), dtype=np.float64)
    if frames.ndim == 2:
        frames = frames[None, ...]
    if target is not None and xy.shape[:2] != target.shape:
        raise ValueError(
            f"{sample.label}: camera_xy {xy.shape[:2]} 与 target {target.shape} 不匹配"
        )
    rows = np.rint(xy[..., 1] - xy_offset[1]).astype(int)
    cols = np.rint(xy[..., 0] - xy_offset[0]).astype(int)
    if (
        rows.min() < 0
        or cols.min() < 0
        or rows.max() >= frames.shape[1]
        or cols.max() >= frames.shape[2]
    ):
        raise ValueError(f"{sample.label}: camera_xy 越出帧范围，不能补零")
    mean_frame = frames.mean(axis=0)
    return {
        "measured": mean_frame[rows, cols],
        "camera_xy": xy,
        "target": target,
        "core": core,
        "panel_phase": panel_phase,
        "peak_counts": float(mean_frame.max()),
        "saturated_px": int((mean_frame >= 4095.0).sum()),
    }


# ---------------------------------------------------------------------------
# 冻结前向预测
# ---------------------------------------------------------------------------
def _control_grid(panel_phase: np.ndarray, grid_size: int) -> np.ndarray:
    """面板命令 → 控制网格：1920×1920 铺满，双线性采样。

    面板为 (1200, 1920)，按模型约定放在 1920×1920 的左上角（行 0–1199）；
    这与 ``PhysicalForwardFit`` 的控制网格几何（pitch = 1920/size px）一致。
    """
    from scipy.ndimage import map_coordinates

    panel = np.asarray(panel_phase, dtype=np.float32)
    padded = np.zeros((1920, 1920), dtype=np.float32)
    h, w = panel.shape
    padded[: min(h, 1920), : min(w, 1920)] = panel[: min(h, 1920), : min(w, 1920)]
    coords_y, coords_x = np.mgrid[:grid_size, :grid_size] * (1920.0 / grid_size)
    return map_coordinates(padded, [coords_y, coords_x], order=1).astype(np.float32)


def _predict(
    params: Any, panel_phase: np.ndarray, xy: np.ndarray, exposure_ms: float, device: str = "cpu"
) -> np.ndarray:
    import torch

    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
    )

    torch.set_num_threads(4)
    forward = FrozenDefocusForward(params, xy, device=device)
    control = _control_grid(panel_phase, int(params.grid_size))
    with torch.no_grad():
        out = forward.predict(torch.as_tensor(control[None]), exposure_ms=float(exposure_ms))
    return out[0].detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _metrics(
    pred: np.ndarray,
    measured: np.ndarray,
    target: np.ndarray | None,
    core: np.ndarray | None,
) -> dict:
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_pearson
    from ao_shaping.utils.image.beam_metrics import masked_cv, masked_energy_fraction

    box = np.asarray(target) > 0.5 if target is not None else None
    mask = (
        core
        if core is not None and core.any()
        else (box if box is not None and box.any() else np.ones_like(pred, dtype=bool))
    )
    residual, gain, offset = shape_residual(pred, measured, mask)
    # 仿射 gain 为负 = 核内模型与实测反相；照搬会把 EE / target_pearson 变成翻符号的
    # 假象，所以只在 gain>0 时用仿射结果，其余指标一律用原始（非负截断）预测。
    use_affine = math.isfinite(residual) and math.isfinite(gain) and gain > 0
    aligned = pred * gain + offset if use_affine else pred
    model_nonneg = np.clip(pred, 0.0, None)

    def _finite(value: float) -> float | None:
        return float(value) if math.isfinite(value) else None

    result: dict[str, float | None] = {
        "pearson": _finite(pearson(pred, measured)),
        "pearson_aligned": _finite(pearson(aligned, measured)) if use_affine else None,
        "spearman": _finite(spearman(pred, measured)),
        "nrmse": _finite(nrmse(pred, measured)),
        "shape_residual": _finite(residual),
        "affine_gain": _finite(gain),
        "affine_offset": _finite(offset),
        "core_cv_model": float(masked_cv(model_nonneg, mask)),
        "core_cv_measured": float(masked_cv(measured, mask)),
        "peak_ratio": _finite(
            float(model_nonneg.max() / max(float(measured.max()), 1e-9))
        ),
    }
    if box is not None:
        # EE 分母 = 该样本整窗能量（模型与实测各自同口径），不是冻结平场。
        result["ee_roi_model"] = float(
            masked_energy_fraction(model_nonneg, box, floor=1e-9, nonnegative=True)
        )
        result["ee_roi_measured"] = float(masked_energy_fraction(measured, box, floor=1e-9))
        result["target_pearson_model"] = _finite(target_pearson(model_nonneg, target))
        result["target_pearson_measured"] = _finite(target_pearson(measured, target))
    else:
        # Stage-3 数据没有目标掩膜：不伪造 target，相关指标留空。
        result.update(
            ee_roi_model=None,
            ee_roi_measured=None,
            target_pearson_model=None,
            target_pearson_measured=None,
        )
    return result


# ---------------------------------------------------------------------------
# 聚合（--analyze-only 只重跑这一段）
# ---------------------------------------------------------------------------
def _quartiles(values: list[float | None]) -> dict[str, float | None]:
    clean = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if clean.size == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    q1, med, q3 = np.percentile(clean, [25, 50, 75])
    return {
        "n": int(clean.size),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["holdout"]:
            continue
        groups.setdefault((row["shape"], row["tier"]), []).append(row)

    def _block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            name: _quartiles([r["metrics"].get(name) for r in subset])
            for name in METRIC_ORDER
        }

    return {
        "n_development": sum(len(v) for v in groups.values()),
        "groups": [
            {"shape": key[0], "tier": key[1], "n": len(subset), "metrics": _block(subset)}
            for key, subset in sorted(groups.items())
        ],
        "pooled_development": _block([r for v in groups.values() for r in v]),
    }


def _write_report(output: Path, payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    holdout = payload["holdout"]
    lines: list[str] = [
        "# 前向预测精度离线基线",
        "",
        f"- 生成时间（UTC）：`{payload['generated_utc']}`",
        f"- 检查点：`{payload['checkpoint']}`",
        f"- 几何对齐：`origin_center={payload['origin_center']}`",
        f"- 留出形状：`{', '.join(payload['holdout_shapes']) or '无（全部为开发数据）'}`",
        f"- 留出目录常量：`{', '.join(payload['holdout_dirs']) or '无'}`",
        "",
        "## 数据审计",
        "",
        f"- 样本总数：{payload['audit']['n_samples']}（开发 {summary['n_development']}，"
        f"留出 {holdout['n_samples']}）",
        f"- 形状：`{', '.join(payload['audit']['shapes'])}`",
        f"- 相位档：`{', '.join(payload['audit']['tiers'])}`",
        f"- 饱和样本数：{payload['audit']['saturated_samples']}",
        f"- 曝光（ms）：`{payload['audit']['exposure_ms']}`",
        "",
        "## 开发数据：shape × 相位档",
        "",
        "| shape | 档 | n | Pearson 中位 [Q1,Q3] | Pearson(仿射) | NRMSE 中位 [Q1,Q3] "
        "| shape_residual 中位 | EE 模型/实测 | CV 模型/实测 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def _fmt(stats: dict[str, Any]) -> str:
        if stats["median"] is None:
            return "—"
        return f"{stats['median']:.3f} [{stats['q1']:.3f},{stats['q3']:.3f}]"

    def _num(stats: dict[str, Any], digits: int = 3) -> str:
        value = stats["median"]
        return "—" if value is None else f"{value:.{digits}f}"

    for group in summary["groups"]:
        m = group["metrics"]
        lines.append(
            f"| {group['shape']} | {group['tier']} | {group['n']} | {_fmt(m['pearson'])} "
            f"| {_num(m['pearson_aligned'])} | {_fmt(m['nrmse'])} "
            f"| {_num(m['shape_residual'])} "
            f"| {_num(m['ee_roi_model'])} / {_num(m['ee_roi_measured'])} "
            f"| {_num(m['core_cv_model'], 2)} / {_num(m['core_cv_measured'], 2)} |"
        )

    pooled = summary["pooled_development"]
    lines += [
        "",
        "### 开发数据合计（含中位/四分位，不只一个好数字）",
        "",
        "| 指标 | n | 中位 | Q1 | Q3 | 最小 | 最大 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in METRIC_ORDER:
        stats = pooled[name]
        if stats["median"] is None:
            continue
        lines.append(
            f"| {name} | {stats['n']} | {stats['median']:.4f} | {stats['q1']:.4f} "
            f"| {stats['q3']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |"
        )

    lines += [
        "",
        "## 留出形状（不参与聚合、不参与调参）",
        "",
    ]
    if holdout["n_samples"] == 0:
        lines.append("本批未声明留出形状；正式评估前必须用 `--holdout-shapes` 或 split.json 固定。")
    else:
        lines += [
            "| shape | 档 | n | Pearson 中位 | NRMSE 中位 | shape_residual 中位 |",
            "|---|---|---|---|---|---|",
        ]
        for group in holdout["groups"]:
            m = group["metrics"]
            lines.append(
                f"| {group['shape']} | {group['tier']} | {group['n']} "
                f"| {_num(m['pearson'])} | {_num(m['nrmse'])} "
                f"| {_num(m['shape_residual'])} |"
            )

    if payload["warnings"]:
        lines += ["", "## 警告", ""] + [f"- {w}" for w in payload["warnings"]]

    lines += [
        "",
        "## 已知局限（边界声明）",
        "",
        "- 离线精度不等于机上判据通过；本表不能用于宣称任何「机上对齐」。",
        "- 模型输入是面板命令相位，未包含数据采集端施加的任何门控/响应修正。",
        "- `--origin-center batch` 只做相机窗几何对齐，不修正增益、背景、Zernike 或离焦；"
        "跨批残余几何差仍会压低 Pearson。",
        "- 相位档（seed/final）按标签划分，不是按相位距离划分；正式批次应改用相位元数据。",
        "- 留出形状样本只列统计量；样本量小时中位数不稳定。",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _resolve_checkpoint(path: Path) -> tuple[Any, Path]:
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        load_frozen_parameters,
    )

    return load_frozen_parameters(path), path


def run(args: argparse.Namespace) -> int:
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        per_sample = json.loads((output / "per_sample.json").read_text(encoding="utf-8"))
        payload = _assemble(per_sample, output)
    else:
        payload = _evaluate(args, output)
    _write_report(output, payload)
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload["summary"]["pooled_development"]["pearson"], ensure_ascii=False))
    print(f"wrote {output / 'summary.md'}")
    return 0


def _evaluate(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    params, checkpoint = _resolve_checkpoint(args.checkpoint)

    samples: list[Sample] = []
    warnings: list[str] = []
    for directory in args.dataset:
        found, skipped = discover(directory, args.schema)
        samples.extend(found)
        warnings.extend(skipped)

    holdout_shapes = tuple(args.holdout_shapes or ())
    if not holdout_shapes and SPLIT_FILE.is_file():
        split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
        holdout_shapes = tuple(split.get("holdout_shapes") or ())

    rows: list[dict[str, Any]] = []
    for sample in samples:
        data = _load_sample(sample)
        data_xy = data["camera_xy"]
        if args.origin_center == "batch":
            centre = data_xy.reshape(-1, 2).mean(axis=0)
            from dataclasses import replace

            sample_params = replace(params, origin_xy=(float(centre[0]), float(centre[1])))
        else:
            sample_params = params
        if sample.exposure_ms <= 0:
            warnings.append(f"{sample.label}: 曝光 ≤ 0，predict 可能失败")
        pred = _predict(
            sample_params,
            data["panel_phase"],
            data_xy,
            max(sample.exposure_ms, 1e-6),
            device=args.device,
        )
        metrics = _metrics(pred, data["measured"], data["target"], data["core"])
        rows.append(
            {
                "dataset": sample.dataset,
                "label": sample.label,
                "shape": sample.shape,
                "tier": sample.tier,
                "exposure_ms": sample.exposure_ms,
                "holdout": (
                    sample.holdout_by_dir
                    or sample.holdout_explicit
                    or sample.shape in holdout_shapes
                ),
                "peak_counts": data["peak_counts"],
                "saturated_px": data["saturated_px"],
                "metrics": metrics,
            }
        )
        print(f"{sample.dataset}/{sample.label}: pearson={metrics['pearson']}", flush=True)

    per_sample = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint),
        "origin_center": args.origin_center,
        "holdout_shapes": list(holdout_shapes),
        "holdout_dirs": [str(p) for p in HOLDOUT_DIRS],
        "samples": rows,
        "warnings": warnings,
    }
    (output / "per_sample.json").write_text(
        json.dumps(per_sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return _assemble(per_sample, output)


def _assemble(per_sample: dict[str, Any], output: Path) -> dict[str, Any]:
    rows = per_sample["samples"]
    development = [r for r in rows if not r["holdout"]]
    holdout_rows = [r for r in rows if r["holdout"]]
    summary = _summarise(rows)
    return {
        "generated_utc": per_sample["generated_utc"],
        "checkpoint": per_sample["checkpoint"],
        "origin_center": per_sample["origin_center"],
        "holdout_shapes": per_sample["holdout_shapes"],
        "holdout_dirs": per_sample["holdout_dirs"],
        "audit": {
            "n_samples": len(rows),
            "shapes": sorted({r["shape"] for r in rows}),
            "tiers": sorted({r["tier"] for r in rows}),
            "saturated_samples": sum(1 for r in rows if r["saturated_px"] > 0),
            "exposure_ms": sorted({round(float(r["exposure_ms"]), 4) for r in rows}),
        },
        "summary": summary,
        "holdout": {
            "n_samples": len(holdout_rows),
            "groups": [
                {
                    "shape": shape,
                    "tier": tier,
                    "n": len(subset),
                    "metrics": {
                        name: _quartiles([r["metrics"].get(name) for r in subset])
                        for name in METRIC_ORDER
                    },
                }
                for (shape, tier), subset in sorted(
                    _group_by(holdout_rows).items()
                )
            ],
        },
        "warnings": per_sample.get("warnings", []),
    }


def _group_by(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["shape"], row["tier"]), []).append(row)
    return groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="*", type=Path, help="批次目录（npz 批次或 verify_<ts>）")
    parser.add_argument(
        "--schema",
        choices=("auto", "npz", "bench_verify", "stage3"),
        default="auto",
        help="stage3 = data/capture/multishape_20261210/ 的 stage3_manifest.json 批次",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--origin-center",
        choices=("batch", "checkpoint"),
        default="batch",
        help="batch: 用该批相机窗中心做几何对齐（默认）；checkpoint: 保留检查点 origin",
    )
    parser.add_argument(
        "--holdout-shapes",
        nargs="*",
        default=None,
        help="留出形状（只打分、不聚合）；缺省读 split.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="cpu",
        help="前向计算设备；默认 cpu，避免与并行车道争用 GPU",
    )
    parser.add_argument("--analyze-only", action="store_true", help="从 per_sample.json 重算聚合")
    args = parser.parse_args(argv)
    if not args.analyze_only and not args.dataset:
        parser.error("需要至少一个数据集目录（除非 --analyze-only）")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
