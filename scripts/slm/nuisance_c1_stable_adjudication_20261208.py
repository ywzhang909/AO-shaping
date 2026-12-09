# -*- coding: utf-8 -*-
"""C1 两条 ``stable=false`` 的只读取证与「纳入/剔除」影响量化（2026-12-08）。

只回答一件事
------------
C1（平坦参考段）落盘了 10 个探针，其中 2 个在 ``settle`` 稳定门超时后被标记
``stable=false``：``c1_flatphase_b01_p2`` 与 ``c1_nophase_b02_p0``。冻结采集路径
**不丢样本**（``src/ao_shaping/tools/slm/transfer/capture.py``：超时只标记，
样本照存），是否接纳由离线判读决定。本脚本不重采、不改历史文件，只做三件事：

1. 把两条 ``stable=false`` 行的 ``settle`` 记录逐字落盘，并给出 ``n_stable``
   字段的真实语义（见 :func:`_settle_field_semantics`）——它在源码里是**门参数
   回显**，不是"已达成连续读数数"，因此 ``n_stable=3`` 不构成"已稳定"的证据。
2. 量化"落盘后仍在松弛"的程度：在 ``64@[582,520]`` 窗口内逐帧算峰值，报
   ``in_probe_rel_range``（逐帧峰值相对中值的最坏偏离）与 ``in_probe_std``。
   这是判"该探针自己是否还在漂移"的**直接证据**，而不是用邻居探针倒推。
3. 对 G3 留一参考 ``rms/range`` 做「纳入 vs 剔除」对照：以 10 个 C1 探针的
   ``monotonic_ns`` 为参考时刻、窗口峰值为慢变标量，跑
   ``ao_shaping.utils.image.nuisance_model.leave_one_reference_out``，给出
   纳入全部 10 行、剔除 2 条标记行两种口径的 ``rms`` / ``range`` / 比值，
   与预注册门槛 ``rms/range <= 0.3`` 对照。

不做的事
--------
* 不缩短 settle 预算、不重设 ``max_wait_s``、不放宽任何冻结阈值。
* 不修改 ``data/capture/nuisance_c1_*`` 下任何历史文件（本脚本只读）。
* 不替 lead 做「纳入/剔除」的决定：只给两种口径的数值与判据出处，决定留给人。

用法
----
``.venv\\Scripts\\python.exe scripts\\slm\\nuisance_c1_stable_adjudication_20261208.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.utils.image.nuisance_model import leave_one_reference_out

REPO_ROOT = Path(__file__).resolve().parents[2]
C1_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c1_flat_20261208T070500Z"
C2_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c2_direction_20261208T081809Z"
C1_LOCK = C1_DIR / "device_lock.json"
C2_LOCK = C2_DIR / "device_lock.json"
OUT_DIR = REPO_ROOT / "data" / "analysis" / "nuisance_recapture_c1_c4_20261208"

# 与 run8 溯源口径一致的 CCD 窗口（半幅帧尺度，不插值）。
WINDOW_ORIGIN_X = 582
WINDOW_ORIGIN_Y = 520
WINDOW_CROP = 64

# 两条被标记的探针（label 逐字取自 C1 manifest）。
FLAGGED_LABELS = ("c1_flatphase_b01_p2", "c1_nophase_b02_p0")

# 预注册 §6 的 G3 留一参考门槛。
G3_RMS_OVER_RANGE_MAX = 0.3

# 事后复查快照（只读，带 UTC 时刻）。
POST_HOC_RECHECK_AT_UTC = "2026-12-08T08:47:20.7302768Z"
POST_HOC_SLM_FUNC_DLL_HOLDERS = []
POST_HOC_PYTHON_EXECUTABLE_COUNT = 12
POST_HOC_BENCH_LOCK_EXISTS = False


def _sha256(path: Path) -> str:
    """只读文件内容的 sha256，用于证明取证未触碰历史文件。"""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _settle_field_semantics() -> dict[str, Any]:
    """说明 ``n_stable`` 是门参数回显，不是"已达成读数数"。"""
    return {
        "field": "n_stable",
        "value_in_both_flagged_rows": 3,
        "meaning": (
            "settle gate 参数的回显，恒等于配置值 n_stable=3；源码 "
            "src/ao_shaping/tools/kernels/bench_kernels.py:469-479 把 "
            "``n_stable=n_stable`` 原样写进 SettleReport，与本次实际凑齐了几次"
            "互相同意的读数无关。"
        ),
        "settled_field": (
            "src/ao_shaping/tools/kernels/bench_kernels.py:456-466 的判据是"
            "连续 3 次读数在 (peak, centroid_x, centroid_y, fwhm) 四项上互相同意"
            "（peak/fwhm 相对 tol、centroid 绝对 tol=0.02）；settled=False 表示"
            "max_wait_s=15.0 s 预算内从未凑齐这 3 次。"
        ),
        "provisional_clause": (
            "src/ao_shaping/tools/kernels/bench_kernels.py:494-503 注释原文："
            "「the frame is still relaxing and must be treated as provisional」。"
            "故两行不是「已稳定但迟到」，而是「未证明稳定」。"
        ),
        "no_silent_drop": (
            "src/ao_shaping/tools/slm/transfer/capture.py:1147-1154 只标记 "
            "stable=false，样本仍保存；是否接纳由离线判读决定。"
        ),
        "conclusion": "n_stable=3 不构成纳入理由；纳入/剔除只能由落盘后的帧内稳定性证据决定。",
    }


def _probe_metrics(probe_dir: Path, file_name: str, exposure_ms: float) -> dict[str, Any]:
    """在窗口内算逐帧峰值的松弛证据：中值、最坏偏离、标准差、质心、FWHM。"""
    with np.load(probe_dir / file_name) as state:
        stack = np.asarray(state["raw_frames"], dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError(f"{file_name}: raw_frames 应为 (n, H, W)，实得 {stack.shape}")
    y0, x0 = WINDOW_ORIGIN_Y, WINDOW_ORIGIN_X
    window = stack[:, y0 : y0 + WINDOW_CROP, x0 : x0 + WINDOW_CROP] / float(exposure_ms)
    per_frame_peak = window.max(axis=(1, 2))
    median_image = np.median(window, axis=0)
    median_peak = float(median_image.max())
    yy, xx = np.mgrid[0:WINDOW_CROP, 0:WINDOW_CROP]
    total = float(median_image.sum())
    centroid_x = float((median_image * xx).sum()) / total
    centroid_y = float((median_image * yy).sum()) / total
    profile_x = median_image.sum(axis=0)
    half = float(profile_x.max()) / 2.0
    above = np.where(profile_x >= half)[0]
    fwhm_px = float(above[-1] - above[0] + 1) if above.size else float("nan")
    deviation = np.abs(per_frame_peak - float(np.median(per_frame_peak)))
    return {
        "frames": int(stack.shape[0]),
        "window": [WINDOW_ORIGIN_X, WINDOW_ORIGIN_Y, WINDOW_CROP],
        "exposure_ms": float(exposure_ms),
        "peak_counts_per_ms_median": median_peak,
        "per_frame_peak_min": float(per_frame_peak.min()),
        "per_frame_peak_max": float(per_frame_peak.max()),
        "in_probe_peak_std": float(per_frame_peak.std(ddof=1)),
        "in_probe_rel_range": float(deviation.max() / median_peak) if median_peak > 0 else float("nan"),
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "fwhm_px_x": fwhm_px,
    }


def _loos_over_peak(times: list[float], values: list[float]) -> dict[str, Any]:
    """留一参考：误差 rms 除以参考值极差。"""
    result = leave_one_reference_out(times, values)
    rms = float(result.get("rms"))
    range_val = float(result.get("range"))
    return {
        "n": int(result.get("n", 0)),
        "rms": rms,
        "range": range_val,
        "rms_over_range": rms / range_val if range_val and range_val > 0 else float("nan"),
        "max_abs": float(result.get("max_abs")),
        "g3_rms_over_range_max": G3_RMS_OVER_RANGE_MAX,
        "g3_pass": (rms / range_val) <= G3_RMS_OVER_RANGE_MAX
        if range_val and range_val > 0
        else None,
    }


def main() -> int:
    if not C1_DIR.is_dir():
        print(f"FAIL: C1 目录不存在 {C1_DIR}", file=sys.stderr)
        return 2
    manifest = json.loads((C1_DIR / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in manifest:
        label = str(entry["label"])
        exposure_ms = float(entry["exposure_ms"])
        metrics = _probe_metrics(C1_DIR, str(entry["file"]), exposure_ms)
        rows.append(
            {
                "label": label,
                "file": str(entry["file"]),
                "kind": str(entry.get("split")),
                "stable": bool(entry.get("stable")),
                "flagged": label in FLAGGED_LABELS,
                "frames_n": int(entry.get("frames_n")),
                "saturation_pixels": int(entry.get("saturation_pixels") or 0),
                "timestamp_utc": entry.get("timestamp_utc"),
                "monotonic_ns": float(entry["monotonic_ns"]),
                "settle": entry.get("settle"),
                "metrics": metrics,
            }
        )
    rows.sort(key=lambda item: item["monotonic_ns"])

    times = [item["monotonic_ns"] / 1e9 for item in rows]
    peaks = [item["metrics"]["peak_counts_per_ms_median"] for item in rows]
    kept = [index for index, item in enumerate(rows) if not item["flagged"]]
    times_kept = [times[index] for index in kept]
    peaks_kept = [peaks[index] for index in kept]

    loo_all = _loos_over_peak(times, peaks)
    loo_kept = _loos_over_peak(times_kept, peaks_kept)

    document = {
        "schema": "nuisance_c1_stable_adjudication/1",
        "generated_at_utc_note": "只读取证；C1 历史文件未改动（见 c1_lock_sha256）",
        "c1_dir": str(C1_DIR),
        "c1_lock_path": str(C1_LOCK),
        "c1_lock_sha256": _sha256(C1_LOCK),
        "c1_manifest_sha256": _sha256(C1_DIR / "manifest.json"),
        "flagged_labels": list(FLAGGED_LABELS),
        "settle_field_semantics": _settle_field_semantics(),
        "probes": rows,
        "g3_leave_one_reference_out": {
            "scalar": "窗口峰值 counts/ms（慢变背景水平代理）",
            "reference_chain": "C1 全部 10 个探针的 monotonic_ns（不外推）",
            "include_all_10": loo_all,
            "exclude_flagged_2": loo_kept,
        },
        "adjudication": {
            "main_diagnostic_rows": (
                "主诊断保留 C1 全部 10 行原始记录及两条 settle 超时标记，不删行、不改标记。"
            ),
            "exclude_flagged_2_role": (
                "剔除两条标记行只用于敏感性分析，不能覆盖 settle 失败，"
                "也不能把两条探针改判为稳定通过。"
            ),
            "prereg_basis": (
                "docs/dev/nuisance_prereg_20261208.md §6 行 92-97 只要求窗口/曝光/灰度可比、"
                "采集后先跑 raw_frozen，未规定可因 G3 通过而排除 stable=false 行；"
                "§7 行 101 禁止事后放宽阈值或以补偿值做历史改判。"
            ),
            "g3_inclusion_note": (
                "纳入 0.1616 / 剔除 0.1346 均 ≤0.3 只证明 G3 该项对两行不敏感，"
                "不是放行依据；本次不批准作为放行参考。"
            ),
        },
        "release_forensics": {
            "snapshot_1_at_collection": {
                "source": "data/capture/.../device_lock.json 的 generated_at_utc",
                "utc": json.loads(C1_LOCK.read_text(encoding="utf-8"))["generated_at_utc"],
                "lock_released_utc": "2026-12-08T07:11:33.123884+00:00",
                "slm_func_dll_holders": ["python.exe pid=22716"],
                "verdict_field": "slm_released=false",
            },
            "snapshot_2_post_hoc_recheck": {
                "utc": POST_HOC_RECHECK_AT_UTC,
                "command": "tasklist /m SLMFunc.dll /fo csv /nh",
                "slm_func_dll_holders": POST_HOC_SLM_FUNC_DLL_HOLDERS,
                "bench_lock_exists": POST_HOC_BENCH_LOCK_EXISTS,
                "python_executable_count": POST_HOC_PYTHON_EXECUTABLE_COUNT,
                "note": (
                    "复查时 12 个 python.exe 在线但无一走 SLMFunc.dll；"
                    "pid 22716 已不在列表中。"
                ),
            },
            "exclusion_logic": (
                "冻结脚本 direction_amplitude_abba_capture_20261201.py:561-589 的 "
                "residual_processes 只统计 pid != os.getpid() 的 DLL 持有者，"
                "本进程（持有 SLMFunc.dll 的解释器子进程）被排除，"
                "故 22716 不是本段自己的进程。"
            ),
            "at_collection_fact": (
                "当时失败：device_lock.json 记 slm_released=false、"
                "residual_processes.count=1（python.exe pid=22716）。"
            ),
            "post_hoc_fact": (
                "事后复查干净：2026-12-08T08:47:20.7302768Z 时 "
                "tasklist /m SLMFunc.dll 无持有者、bench.lock 不存在；"
                "C2 同路径独立核验 slm_released=true、count=0。"
            ),
            "pid_22716_scope": (
                "22716 非本段进程：冻结脚本的 residual_processes 排除 os.getpid()，"
                "而 .venv\\Scripts\\python.exe 是 launcher→解释器两层，"
                "os.getpid() 落在持 DLL 的解释器子进程；22716 是机器上另一个 python.exe。"
            ),
            "verdict": (
                "当时原因未定。不得解释为自身 teardown 瞬态（22716 非本进程），"
                "也不得仅凭事后消失推断无缺陷。保留进程证据与两个时刻快照，不回写历史采集文件。"
            ),
            "remaining_uncertainty": (
                "pid 22716 当时是否持有 SLM #1 的打开句柄无法事后证明："
                "SLMFunc.dll 被映射（模块载入）不等于设备被打开；"
                "独占锁 07:05:09.969746–07:11:33.123884 与事后 0 持有者只说明"
                "本段锁内无第二个会话、复查时已干净，不能反推当时残留成因。"
            ),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "c1_stable_adjudication.json"
    out_json.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"C1 探针 {len(rows)} 行；标记 stable=false {sum(1 for r in rows if r['flagged'])} 行")
    for item in rows:
        metrics = item["metrics"]
        print(
            f"  {item['label']:24s} stable={str(item['stable']):5s} "
            f"peak={metrics['peak_counts_per_ms_median']:9.1f} "
            f"in_probe_rel_range={metrics['in_probe_rel_range']:.4f} "
            f"fwhm_x={metrics['fwhm_px_x']:5.1f} "
            f"centroid=({metrics['centroid_x']:.2f},{metrics['centroid_y']:.2f})"
        )
    print(
        "G3 LOO 峰值 counts/ms：纳入全部 rms/range="
        f"{loo_all['rms_over_range']:.4f}（pass={loo_all['g3_pass']}）；"
        f"剔除标记行 rms/range={loo_kept['rms_over_range']:.4f}"
        f"（pass={loo_kept['g3_pass']}）"
    )
    print(f"写入 {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())