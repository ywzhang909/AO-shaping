"""Issue #247 ``core_exclude`` 盲区补审（2026-11-24，预注册补审口径）。

背景
----
冻结分析器 ``issue247_waveform_probe_solve_20261122.py`` 在 ``_measure_pattern``
中按 ``core_exclude = max(15, 2 * lobe_radius)`` 排除零级邻域后再取局部极大。
实测 p192 图样的 ``core_exclude_px = 41.0``，会吞掉距零级约 37–40 px、峰值
188–967 counts 的真实波瓣；随后被判成“缺测”（``peak_count = 0``）。证据见
``report/shape_trials/issue247_evidence_summary_20261124/issue247_evidence_summary_20261124.md``
第 97 行。

本脚本是一个**独立的、只读的补审**：它复用冻结分析器的 plan/帧发现/零级参考/
背景/峰结构（通过 ``analyzer.analyze`` 的逐图样记录拿到 ``zero_order``、
``core_exclude_px``、冻结选中的峰），但**逐帧**（而不是 4 帧均值）在一个新的、
预注册的 35–45 px 环带内找最强局部极大，回答一个问题：**旧口径判为缺测的
p192，其实被排除的零级邻域里是否躺着一个真实候选峰。**

预注册补审口径（本脚本常量，**不是**旧窗口阈值的回改）
----------------------------------------------------
- ``BAND_INNER_PX = 35.0`` / ``BAND_OUTER_PX = 45.0``：补审环带。这是为跨会话
  新窗口**预注册**的补审区间，固定不变；本脚本**绝不**为了让缺测通过而自动调
  阈值，也**不回改**冻结分析器的 ``core_exclude`` 或任何门槛。
- 局部极大：``scipy.ndimage.maximum_filter`` 邻域 ``LOCAL_MAX_NEIGHBORHOOD = 5``，
  只在环带内取背景扣除后 ``> 0`` 的局部极大中的最强者。
- 背景与噪声：取**环带像素**的中位数为 ``band_background_median``，
  ``1.4826 * MAD`` 为 ``band_noise_sigma``（MAD = 中位数绝对偏差）。二者同出一
  个环带区域，分母定义无歧义；``band_noise_sigma <= 0`` 时 ``snr`` 记为 ``None``
  （不硬凑分母）。
- 候选峰判定：``peak_minus_background >= MIN_PEAK_ABOVE_BACKGROUND_COUNTS``
  才记 ``strong_candidate = True``，避免把背景噪声当成候选波瓣。

结论边界（硬性）
----------------
- ``frozen_main_verdict`` 与 ``supplemental_audit`` 严格分开。补审在环带内发现
  候选峰，**不改变**旧 verdict，只标注“旧口径不可评估”并给出候选峰证据。
- 本脚本**不写**“根因已定位”“波瓣在物理上消失”“全场复现”这类结论；缺测仍记
  缺测，只多给一份逐帧的候选峰测量。
- 没有 ``_p192`` 图样、缺字段、帧数异常（0 帧或与 ``plan.frames_per_pattern``
  不一致）一律明确拒绝（退出码 3），不静默修补、不丢样本。

只读输入采集目录，输出只写 ``--out-dir``，默认拒绝覆盖；绝不 import 设备驱动、
不打开 SLM/CCD/激光。

用法::

    python scripts/slm/issue247_core_blind_audit_20261124.py \
        --dir data/debug/hw_window_20261124_issue247_reproducibility_v2 \
        --out-dir report/shape_trials/issue247_core_blind_audit_20261124
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter

#: 冻结分析器（只复用其 plan/帧/零级参考/背景/峰结构，不修改它）。
ANALYZER_PATH = Path(__file__).with_name("issue247_waveform_probe_solve_20261122.py")

DEFAULT_JSON_NAME = "issue247_core_blind_audit_20261124.json"
DEFAULT_MD_NAME = "issue247_core_blind_audit_20261124.md"

#: 只审计 id 含该 token 的图样。
P192_TOKEN = "_p192"

#: 预注册补审环带（px）。固定，不回改。
BAND_INNER_PX = 35.0
BAND_OUTER_PX = 45.0
#: 局部极大邻域（maximum_filter 尺寸，奇数）。
LOCAL_MAX_NEIGHBORHOOD = 5
#: 噪声 = 该系数 * 环带像素 MAD（鲁棒 sigma 估计）。
NOISE_MAD_SCALE = 1.4826
#: 候选峰阈值：peak-background 至少该 counts 才算 strong_candidate。
MIN_PEAK_ABOVE_BACKGROUND_COUNTS = 100.0

_ANALYZER: Any | None = None


class AuditError(ValueError):
    """输入不合格；调用方应拒绝，而不是修补。"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def _analyzer() -> Any:
    """按文件路径加载冻结分析器，避免 scripts 包布局差异影响 CLI。"""
    global _ANALYZER
    if _ANALYZER is None:
        spec = importlib.util.spec_from_file_location(
            "issue247_waveform_probe_solve_20261122_core_blind", ANALYZER_PATH
        )
        if spec is None or spec.loader is None:
            raise AuditError(f"无法加载冻结分析器 {ANALYZER_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _ANALYZER = module
    return _ANALYZER


def _read_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"缺少 {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"{path} 不是合法 JSON：{exc}") from exc
    _require(isinstance(payload, dict), f"{path} 不是 JSON 对象")
    return payload


def _band_peak(
    frame: np.ndarray, reference: tuple[float, float], core_exclude: float
) -> dict[str, Any]:
    """在预注册 35–45 px 环带内找最强局部极大（预注册补审口径）。

    返回逐帧测量：位置、半径、原始 counts、环带背景中位数、噪声 sigma、
    peak-background、SNR、是否落在冻结 ``core_exclude`` 内、是否 strong_candidate。
    找不到候选峰时峰字段为 ``None``（不硬凑）。
    """
    height, width = frame.shape
    yy = np.arange(height, dtype=np.float64)[:, None] - float(reference[0])
    xx = np.arange(width, dtype=np.float64)[None, :] - float(reference[1])
    radius = np.hypot(yy, xx)
    band = (radius >= BAND_INNER_PX) & (radius <= BAND_OUTER_PX)

    record: dict[str, Any] = {
        "row": None,
        "col": None,
        "radius_px": None,
        "peak_counts": None,
        "band_background_median": None,
        "band_noise_sigma": None,
        "peak_minus_background": None,
        "snr": None,
        "within_core_exclude": None,
        "strong_candidate": False,
        "band_pixels": int(np.count_nonzero(band)),
    }
    values = frame[band]
    if values.size == 0:
        return record

    background = float(np.median(values))
    mad = float(np.median(np.abs(values - background)))
    noise = NOISE_MAD_SCALE * mad
    record["band_background_median"] = background
    record["band_noise_sigma"] = noise

    work = np.where(band, np.maximum(frame - background, 0.0), 0.0)
    local = maximum_filter(work, size=LOCAL_MAX_NEIGHBORHOOD, mode="nearest")
    mask = band & (work == local) & (work > 0.0)
    if not mask.any():
        return record

    flat = int(np.argmax(np.where(mask, work, -1.0)))
    row, col = (int(i) for i in np.unravel_index(flat, frame.shape))
    peak_counts = float(frame[row, col])
    r = float(radius[row, col])
    pmb = peak_counts - background
    record.update(
        {
            "row": row,
            "col": col,
            "radius_px": r,
            "peak_counts": peak_counts,
            "peak_minus_background": pmb,
            "snr": (pmb / noise) if noise > 0.0 else None,
            "within_core_exclude": bool(r <= core_exclude),
            "strong_candidate": bool(pmb >= MIN_PEAK_ABOVE_BACKGROUND_COUNTS),
        }
    )
    return record


def audit_capture(capture_dir: Path) -> dict[str, Any]:
    """只读审计一个 issue247 采集目录的 ``_p192`` 图样，返回可 JSON 序列化结果。"""
    capture_dir = Path(capture_dir)
    frames_dir = capture_dir / "frames"
    _require(frames_dir.is_dir(), f"{frames_dir} 不存在")
    plan = _read_json(capture_dir / "plan.json")
    summary = _read_json(capture_dir / "summary.json")
    analyzer = _analyzer()

    specs = analyzer.build_specs(plan)
    p192_specs = [spec for spec in specs if P192_TOKEN in spec.pattern_id]
    _require(bool(p192_specs), "采集目录没有 _p192 图样，本补审不适用")

    thresholds, _ = analyzer.resolve_thresholds(plan)
    capture = analyzer.load_capture(capture_dir, plan, summary, thresholds)
    analysis = analyzer.analyze(capture, thresholds)

    flat_reference = analysis.get("flat_reference", {}) or {}
    sigma_est = flat_reference.get("sigma_est_px")
    analysis_patterns = analysis.get("patterns", {}) or {}
    expected_frames = int(plan.get("frames_per_pattern") or 4)

    patterns_out: list[dict[str, Any]] = []
    n_frames_total = 0
    n_frames_with_peak = 0
    n_frames_within_core = 0
    n_frames_strong = 0

    for spec in p192_specs:
        files = analyzer.discover_frames(frames_dir, spec.pattern_id)
        _require(bool(files), f"{spec.pattern_id} 没有任何帧")
        _require(
            len(files) == expected_frames,
            f"{spec.pattern_id} 帧数异常：发现 {len(files)}，"
            f"plan.frames_per_pattern={expected_frames}",
        )
        frozen = analysis_patterns.get(spec.pattern_id)
        _require(frozen is not None, f"冻结分析缺少 {spec.pattern_id} 记录")
        zero = frozen.get("zero_order") or {}
        _require(
            "row" in zero and "col" in zero,
            f"{spec.pattern_id} 冻结记录缺 zero_order.row/col",
        )
        reference = (float(zero["row"]), float(zero["col"]))
        core_exclude = float(frozen["core_exclude_px"])
        frozen_peaks = frozen.get("peaks") or []
        frozen_selected = frozen_peaks[0] if frozen_peaks else None

        frames_out: list[dict[str, Any]] = []
        for path in files:
            array = np.load(path).astype(np.float64)
            measurement = _band_peak(array, reference, core_exclude)
            measurement["frame"] = path.name
            measurement["frozen_selected_peak"] = (
                None
                if frozen_selected is None
                else {
                    "dist_px": float(frozen_selected["dist"]),
                    "peak": float(frozen_selected["peak"]),
                    "source": "frozen_4frame_mean",
                }
            )
            frames_out.append(measurement)

            n_frames_total += 1
            if measurement["peak_counts"] is not None:
                n_frames_with_peak += 1
                if measurement["within_core_exclude"]:
                    n_frames_within_core += 1
            if measurement["strong_candidate"]:
                n_frames_strong += 1

        radii = [
            f["radius_px"] for f in frames_out if f["radius_px"] is not None
        ]
        peaks = [
            f["peak_counts"] for f in frames_out if f["peak_counts"] is not None
        ]
        patterns_out.append(
            {
                "pattern_id": spec.pattern_id,
                "family": spec.family,
                "axis": spec.axis,
                "role": spec.role,
                "core_exclude_px": core_exclude,
                "zero_order": {"row": reference[0], "col": reference[1]},
                "n_frames": len(frames_out),
                "frozen_selected_peak": (
                    None
                    if frozen_selected is None
                    else {
                        "dist_px": float(frozen_selected["dist"]),
                        "peak": float(frozen_selected["peak"]),
                    }
                ),
                "frames": frames_out,
                "counts": {
                    "n_frames": len(frames_out),
                    "n_frames_with_band_peak": sum(
                        1 for f in frames_out if f["peak_counts"] is not None
                    ),
                    "n_frames_band_peak_within_core_exclude": sum(
                        1 for f in frames_out if f["within_core_exclude"]
                    ),
                    "n_frames_strong_candidate": sum(
                        1 for f in frames_out if f["strong_candidate"]
                    ),
                },
                "band_radius_px_median": (
                    float(np.median(radii)) if radii else None
                ),
                "band_peak_counts_median": (
                    float(np.median(peaks)) if peaks else None
                ),
            }
        )

    # 旧口径是否可评估：任一 p192 在环带内发现 strong_candidate 且落在
    # core_exclude 内 → 说明旧 core_exclude 把候选峰吞掉，旧口径不可评估。
    old_assessable = not any(
        p["counts"]["n_frames_band_peak_within_core_exclude"] > 0
        and p["counts"]["n_frames_strong_candidate"] > 0
        for p in patterns_out
    )

    return {
        "schema": "issue247_core_blind_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "capture_dir": str(capture_dir),
        "frozen_main_verdict": analysis.get("verdict"),
        "flat_sigma_est_px": None if sigma_est is None else float(sigma_est),
        "preregistered_supplemental_criterion": {
            "band_inner_px": BAND_INNER_PX,
            "band_outer_px": BAND_OUTER_PX,
            "local_max_neighborhood": LOCAL_MAX_NEIGHBORHOOD,
            "noise": "band_noise_sigma = 1.4826 * MAD(band pixels)",
            "min_peak_above_background_counts": MIN_PEAK_ABOVE_BACKGROUND_COUNTS,
            "note": (
                "预注册补审口径，固定不变；不是旧窗口 core_exclude 阈值的回改，"
                "也不自动调阈值让缺测通过。"
            ),
        },
        "supplemental_audit": {
            "patterns": patterns_out,
            "overall_counts": {
                "n_p192_patterns": len(patterns_out),
                "n_frames": n_frames_total,
                "n_frames_with_band_peak": n_frames_with_peak,
                "n_frames_band_peak_within_core_exclude": n_frames_within_core,
                "n_frames_strong_candidate": n_frames_strong,
            },
            "old_criterion_assessability": (
                "assessable" if old_assessable else "not_assessable"
            ),
        },
        "limitations": [
            "补审只覆盖 _p192 图样，逐帧在新环带内找候选峰；不推翻旧 verdict。",
            "frozen_selected_peak 来自冻结分析器的 4 帧均值选择，逐帧重复列出仅供对比。",
            "缺测仍记缺测；本脚本只多给一份候选峰测量，不改旧主判据。",
        ],
        "conclusion_boundary": [
            "环带内发现候选峰 ⇒ 只能判“旧 core_exclude 口径不可评估”，不能写根因已定位。",
            "不能据此写“波瓣在物理上消失”，也不能写“全场复现”。",
        ],
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    supp = payload["supplemental_audit"]
    overall = supp["overall_counts"]
    criterion = payload["preregistered_supplemental_criterion"]
    lines: list[str] = []
    lines.append("# Issue #247 core_exclude 盲区补审（2026-11-24）")
    lines.append("")
    lines.append(f"- 采集目录：`{payload['capture_dir']}`")
    lines.append(f"- 生成时间（UTC）：{payload['generated_at_utc']}")
    lines.append("")
    lines.append("## 1. 冻结主判据（不作修改）")
    lines.append("")
    lines.append(f"- `frozen_main_verdict` = **{payload['frozen_main_verdict']}**")
    lines.append(f"- flat 核心 sigma 估计 = {payload['flat_sigma_est_px']}")
    lines.append("")
    lines.append("## 2. 预注册补审口径（固定，不回改旧阈值）")
    lines.append("")
    lines.append(
        f"- 环带：{criterion['band_inner_px']}–{criterion['band_outer_px']} px"
        f"；局部极大邻域 {criterion['local_max_neighborhood']}；"
        f"strong_candidate 阈值 peak-background ≥ "
        f"{criterion['min_peak_above_background_counts']} counts。"
    )
    lines.append(f"- {criterion['note']}")
    lines.append("")
    lines.append("## 3. 补审逐帧结果")
    lines.append("")
    for pattern in supp["patterns"]:
        lines.append(
            f"### `{pattern['pattern_id']}`"
            f"（core_exclude={pattern['core_exclude_px']} px，"
            f"frames={pattern['n_frames']}）"
        )
        lines.append("")
        frozen = pattern["frozen_selected_peak"]
        if frozen is None:
            lines.append("- 冻结选中峰：无（缺测）")
        else:
            lines.append(
                f"- 冻结选中峰：dist={frozen['dist_px']:.2f} px，"
                f"peak={frozen['peak']:.2f} counts"
            )
        lines.append("")
        lines.append(
            "| frame | radius(px) | peak(counts) | peak-bg | snr | "
            "within core_exclude | strong |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for f in pattern["frames"]:
            snr = "—" if f["snr"] is None else f"{f['snr']:.2f}"
            pmb = (
                "—"
                if f["peak_minus_background"] is None
                else f"{f['peak_minus_background']:.2f}"
            )
            peak = "—" if f["peak_counts"] is None else f"{f['peak_counts']:.2f}"
            radius = "—" if f["radius_px"] is None else f"{f['radius_px']:.2f}"
            within = (
                "—" if f["within_core_exclude"] is None else str(f["within_core_exclude"])
            )
            lines.append(
                f"| {f['frame']} | {radius} | {peak} | {pmb} | {snr} | "
                f"{within} | {f['strong_candidate']} |"
            )
        lines.append("")
    lines.append("## 4. 整体计数与旧口径可评估性")
    lines.append("")
    lines.append(f"- p192 图样数：{overall['n_p192_patterns']}")
    lines.append(f"- 帧数：{overall['n_frames']}")
    lines.append(f"- 环带内有候选峰的帧数：{overall['n_frames_with_band_peak']}")
    lines.append(
        "- 候选峰落在冻结 core_exclude 内的帧数："
        f"{overall['n_frames_band_peak_within_core_exclude']}"
    )
    lines.append(f"- strong_candidate 帧数：{overall['n_frames_strong_candidate']}")
    lines.append(
        f"- 旧口径可评估性：**{supp['old_criterion_assessability']}**"
    )
    lines.append("")
    lines.append("## 5. 限制与结论边界")
    lines.append("")
    for item in payload["limitations"]:
        lines.append(f"- {item}")
    for item in payload["conclusion_boundary"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #247 core_exclude 盲区补审：逐帧在预注册 35–45 px 环带内找"
            "候选峰，与冻结分析器选中峰对比；不改旧 verdict，不碰设备。"
        )
    )
    parser.add_argument(
        "--dir",
        dest="capture_dir",
        type=Path,
        required=True,
        help="现有 issue247 采集目录（含 plan.json / summary.json / frames/）",
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        type=Path,
        required=True,
        help="只写这里；不得与采集目录相同",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖 out-dir 中已有同名产物（默认拒绝）",
    )
    parser.add_argument("--json-name", default=DEFAULT_JSON_NAME)
    parser.add_argument("--md-name", default=DEFAULT_MD_NAME)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    capture_dir = Path(args.capture_dir)
    out_dir = Path(args.out_dir)

    for label, value in (("json", args.json_name), ("md", args.md_name)):
        _require(
            bool(value) and Path(value).name == value,
            f"--{label}-name 不允许包含路径分隔符：{value!r}",
        )
    if out_dir.resolve() == capture_dir.resolve():
        print("!! --out-dir 不得与采集目录相同", file=sys.stderr)
        return 3

    json_path = out_dir / args.json_name
    md_path = out_dir / args.md_name
    if not args.overwrite and (json_path.exists() or md_path.exists()):
        print(
            f"!! 输出已存在（{json_path} / {md_path}）；默认拒绝覆盖，"
            "确认请加 --overwrite",
            file=sys.stderr,
        )
        return 4

    try:
        payload = audit_capture(capture_dir)
    except AuditError as exc:
        print(f"!! 输入被拒绝：{exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"!! 输入被拒绝（解析失败）：{exc}", file=sys.stderr)
        return 3

    out_dir.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    md_path.write_text(
        _render_markdown(payload) + "\n", encoding="utf-8", newline="\n"
    )
    overall = payload["supplemental_audit"]["overall_counts"]
    print(
        f"frozen_main_verdict={payload['frozen_main_verdict']}；"
        f"p192 图样 {overall['n_p192_patterns']}，帧 {overall['n_frames']}，"
        f"环带候选峰 {overall['n_frames_with_band_peak']}，"
        f"落在 core_exclude 内 {overall['n_frames_band_peak_within_core_exclude']}，"
        f"strong {overall['n_frames_strong_candidate']}"
    )
    print(f"已写出：{json_path} 和 {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
