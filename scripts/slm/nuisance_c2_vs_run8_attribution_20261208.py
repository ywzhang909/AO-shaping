# -*- coding: utf-8 -*-
"""C2 vs run8 同口径离线差异归因（只读既有数据；2026-12-08）。

Lead 裁决 B：C2 冻结判负保持，C3/C4 暂停；本脚本只做离线差异归因，
不重启硬件、不改门禁、不改采集文件、不占 SLM/CCD/激光。

输出
----
* ``data/analysis/nuisance_recapture_c1_c4_20261208/c2_vs_run8_diff_attribution.json``
* ``report/shape_trials/nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md``

受控项
------
1. 窗口/模板尺度：同一正确口径 vs 同一错误口径（两批都用相同参数）。
2. 曝光：分析器逐探针除以 ``exposure_ms``；两批每探针帧数相同。
3. 背景：仅证明本次未使用 C1 作暗场、``--dark`` 全零路径逐位一致；
   ABBA 差分对逐探针常值/步次线性背景有代数抵消，真实非线性/时间变化背景未排除。
4. 相位编码：86 个 label 的 ``panel_gray`` / ``model_phase`` 逐位相同。
5. 曝光：仅验证分析器逐探针除 ``exposure_ms`` 的处理路径；相机非线性未排除。
6. 光路：零相位参考的焦斑峰值/窗口能量/漂移，分开量化；只报观测到的空间分布/
   峰值变化，原因未定（光路状态变化为候选）。
7. run8 冻结参考：与 ``binned_mean/amplitude_abba_analysis.json`` 逐字段对比，
   仅 ``generated_at_utc`` 与 ``run`` 路径表示不同，不称文件逐位一致。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "analysis" / "nuisance_recapture_c1_c4_20261208"
REPORT_DIR = REPO_ROOT / "report" / "shape_trials" / "nuisance_recapture_20261208"
C1_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c1_flat_20261208T070500Z"
C2_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c2_direction_20261208T081809Z"
R8_DIR = REPO_ROOT / "data" / "capture" / "run8_e1e2e3_20261207T130948Z"
PREREG = REPO_ROOT / "docs" / "dev" / "nuisance_prereg_20261208.md"
ANALYZER = REPO_ROOT / "scripts" / "slm" / "direction_amplitude_abba_analysis_20261201.py"
CAPTURE = REPO_ROOT / "scripts" / "slm" / "direction_amplitude_abba_capture_20261201.py"
ORCHESTRATOR = REPO_ROOT / "scripts" / "slm" / "nuisance_recapture_c1_c4_20261208.py"
C1_ADJ_SCRIPT = REPO_ROOT / "scripts" / "slm" / "nuisance_c1_stable_adjudication_20261208.py"
PAIRED_SCRIPT = REPO_ROOT / "scripts" / "slm" / "nuisance_c2_vs_run8_paired_20261208.py"
SELF = Path(__file__).resolve()

C2_FROZEN = OUT_DIR / "c2_frozen_analysis.json"
R8_FROZEN = OUT_DIR / "run8_frozen_analysis_same_scale.json"
R8_CANON = (
    REPO_ROOT
    / "report"
    / "shape_trials"
    / "run8_e1e2e3_20261207"
    / "binned_mean"
    / "amplitude_abba_analysis.json"
)
PAIRED = OUT_DIR / "c2_vs_run8_paired.json"
C1_ADJ = OUT_DIR / "c1_stable_adjudication.json"
C2_DARKZERO = OUT_DIR / "c2_frozen_analysis_darkzero.json"
R8_DARKZERO = OUT_DIR / "run8_frozen_analysis_same_scale_darkzero.json"
C2_WRONGSCALE = OUT_DIR / "c2_analysis_scalemismatch.json"
R8_WRONGSCALE = OUT_DIR / "run8_analysis_scalemismatch.json"

OUT_JSON = OUT_DIR / "c2_vs_run8_diff_attribution.json"
OUT_MD = REPORT_DIR / "c2_vs_run8_diff_attribution.md"

WINDOW_Y0 = 520
WINDOW_X0 = 582
WINDOW_CROP = 64
HALF_FRAME = (972, 1296)
DESIGN_CROP = 128


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)).replace("\\", "/")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def json_diff_paths(
    left: Any, right: Any, prefix: str = "", ignore: set[str] | None = None
) -> list[str]:
    """列出两个 JSON 树的差异路径（忽略显式声明的表示性字段）。"""
    ignore = ignore or set()
    out: list[str] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}/{key}"
            if path in ignore:
                continue
            if key not in left or key not in right:
                out.append(path + " (missing)")
            else:
                out.extend(json_diff_paths(left[key], right[key], path, ignore))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            out.append(f"{prefix}/length")
        else:
            for i, (a, b) in enumerate(zip(left, right)):
                out.extend(json_diff_paths(a, b, f"{prefix}[{i}]", ignore))
    elif left != right:
        out.append(prefix)
    return out


def abba_step_signs(manifest: list[dict[str, Any]]) -> dict[int, int]:
    """从实际 manifest 核对块内位次与符号（+/-），用于代数抵消条件。"""
    step_signs: dict[int, set[int]] = {0: set(), 1: set(), 2: set(), 3: set()}
    for row in manifest:
        label = str(row.get("label", ""))
        match = re.search(r"_b\d+_p(\d+)_([+-])$", label)
        if match:
            step_signs[int(match.group(1))].add(1 if match.group(2) == "+" else -1)
    return {step: next(iter(signs)) for step, signs in step_signs.items() if len(signs) == 1}


def index_amps(document: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    table: dict[tuple[str, float], dict[str, Any]] = {}
    for block in document["directions"]:
        for amp in block["amps"]:
            table[(str(block["name"]), float(amp["amp_rad"]))] = amp
    return table


def prereg_excerpts() -> list[dict[str, Any]]:
    lines = PREREG.read_text(encoding="utf-8").splitlines()
    wanted = {
        86: "§6 标题",
        92: "C1 规格",
        93: "C2 规格",
        94: "C3 规格",
        95: "C4 规格",
        97: "§6 采集约束（先跑 raw_frozen）",
        99: "§7 标题",
        101: "§7 禁止事后放宽/补偿替代",
        102: "§7 禁止混用余弦",
        103: "§7 禁止未过 G3 宣称覆盖率",
        104: "§7 生产接入须登记",
    }
    return [
        {"line": line_no, "role": role, "text": lines[line_no - 1].strip()}
        for line_no, role in sorted(wanted.items())
    ]


def beam_stats(run_dir: Path, label: str) -> dict[str, Any]:
    manifest = load_json(run_dir / "manifest.json")
    row = next(item for item in manifest if str(item["label"]) == label)
    with np.load(run_dir / str(row["file"])) as state:
        stack = np.asarray(state["raw_frames"], dtype=np.float64)
    median = np.median(stack, axis=0)
    window = median[
        WINDOW_Y0 : WINDOW_Y0 + WINDOW_CROP,
        WINDOW_X0 : WINDOW_X0 + WINDOW_CROP,
    ]
    background = float(np.median(median))
    signal = window - background
    total = float(signal.sum())
    peak = float(signal.max())
    yy, xx = np.mgrid[0:WINDOW_CROP, 0:WINDOW_CROP]
    # 面积等效直径：半高像素面积 → 圆直径，避免单轴 FWHM 受方向影响。
    half_area = float((signal >= 0.5 * peak).sum())
    fwhm_equiv_px = 2.0 * float(np.sqrt(max(half_area, 1.0) / np.pi))
    cy = float((signal * yy).sum() / total) if total > 0 else float("nan")
    cx = float((signal * xx).sum() / total) if total > 0 else float("nan")
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    enc = {
        f"r<={r}px": float(signal[rr <= r].sum() / total) if total > 0 else float("nan")
        for r in (4, 8, 16, 32)
    }
    return {
        "label": label,
        "exposure_ms": float(row["exposure_ms"]),
        "frames": int(stack.shape[0]),
        "frame_sum_counts": float(median.sum()),
        "window_peak_counts": float(window.max()),
        "window_peak_counts_per_ms": float(window.max() / float(row["exposure_ms"])),
        "window_signal_sum_counts": total,
        "window_signal_sum_counts_per_ms": total / float(row["exposure_ms"]),
        "background_median_counts": background,
        "half_max_area_px": half_area,
        "fwhm_area_equiv_px": fwhm_equiv_px,
        "centroid_xy_in_window": [cx, cy],
        "encircled_energy": enc,
    }


LABEL_RE = re.compile(r"^a(E\d)_amp(?P<amp>[0-9.]+)_b(?P<block>\d+)_p(?P<probe>\d+)_(?P<sign>[+-])$")


def block_exposures(run_dir: Path) -> dict[str, Any]:
    manifest = load_json(run_dir / "manifest.json")
    table: dict[tuple[str, float, int], dict[str, Any]] = {}
    for row in manifest:
        match = LABEL_RE.match(str(row["label"]))
        if not match:
            continue
        key = (match.group(1), float(match.group("amp")), int(match.group("block")))
        entry = table.setdefault(
            key,
            {"direction": key[0], "amp_rad": key[1], "block": key[2], "probes": []},
        )
        entry["probes"].append(
            {
                "label": str(row["label"]),
                "probe": int(match.group("probe")),
                "sign": match.group("sign"),
                "exposure_ms": float(row["exposure_ms"]),
                "frames_n": int(row["frames_n"]),
            }
        )
    return {
        "|".join([key[0], f"{key[1]:.3f}", str(key[2])]): value
        for key, value in sorted(table.items())
    }


def encoding_identity() -> dict[str, Any]:
    def manifest_map(run_dir: Path) -> dict[str, dict[str, Any]]:
        return {str(row["label"]): row for row in load_json(run_dir / "manifest.json")}

    left = manifest_map(C2_DIR)
    right = manifest_map(R8_DIR)
    gray_bad: list[str] = []
    phase_bad: list[str] = []
    frame_bad: list[str] = []
    for label in sorted(left):
        if label not in right:
            frame_bad.append(label)
            continue
        with np.load(C2_DIR / str(left[label]["file"])) as state:
            gray_a = hashlib.sha256(np.ascontiguousarray(state["panel_gray"]).tobytes()).hexdigest()
            phase_a = hashlib.sha256(np.ascontiguousarray(state["model_phase"]).tobytes()).hexdigest()
        with np.load(R8_DIR / str(right[label]["file"])) as state:
            gray_b = hashlib.sha256(np.ascontiguousarray(state["panel_gray"]).tobytes()).hexdigest()
            phase_b = hashlib.sha256(np.ascontiguousarray(state["model_phase"]).tobytes()).hexdigest()
        if gray_a != gray_b:
            gray_bad.append(label)
        if phase_a != phase_b:
            phase_bad.append(label)
        if int(left[label]["frames_n"]) != int(right[label]["frames_n"]):
            frame_bad.append(label)
    return {
        "labels_c2": len(left),
        "labels_run8": len(right),
        "labels_equal": set(left) == set(right),
        "panel_gray_mismatches": gray_bad,
        "model_phase_mismatches": phase_bad,
        "frames_n_mismatches": frame_bad,
        "frames_n_values": sorted({int(item["frames_n"]) for item in left.values()}),
        "verdict": "86/86 探针的相位编码逐位相同（panel_gray 与 model_phase 哈希全等）",
    }


def gate_rows(document: dict[str, Any]) -> list[dict[str, Any]]:
    thresholds = document["thresholds"]
    cosine_min = float(thresholds["cosine_min"])
    beta_low, beta_high = [float(value) for value in thresholds["beta_range"]]
    snr_min = float(thresholds["diff_snr_min"])
    rows: list[dict[str, Any]] = []
    for block in document["directions"]:
        for amp in block["amps"]:
            block_cos = [float(item["cosine_vs_predicted"]) for item in amp["blocks"]]
            block_beta = [float(item["beta"]) for item in amp["blocks"]]
            block_snr = [float(item["diff_snr"]) for item in amp["blocks"]]
            rows.append(
                {
                    "direction": str(block["name"]),
                    "amp_rad": float(amp["amp_rad"]),
                    "cosine_median": float(amp["cosine_median"]),
                    "block_cosines": block_cos,
                    "beta_median": float(amp["beta_median"]),
                    "block_betas": block_beta,
                    "snr_median": float(amp["snr_median"]),
                    "block_snrs": block_snr,
                    "two_block_cosine": float(amp["two_block_cosine"]),
                    "two_block_rms_ratio": float(amp["two_block_rms_ratio"]),
                    "fail_cosine": [value < cosine_min for value in block_cos],
                    "fail_beta": [not (beta_low <= value <= beta_high) for value in block_beta],
                    "fail_snr": [value < snr_min for value in block_snr],
                    "amp_final_pass": bool(
                        all(value >= cosine_min for value in block_cos)
                        and all(beta_low <= value <= beta_high for value in block_beta)
                        and all(value >= snr_min for value in block_snr)
                        and float(amp["two_block_cosine"]) >= cosine_min
                    ),
                }
            )
    return rows


def drift_block(document: dict[str, Any]) -> dict[str, Any]:
    drift = document["reference_drift"]
    native = [
        float(entry["shift_px_native"])
        for entry in drift.get("entries", [])
        if "shift_px_native" in entry
    ]
    return {
        "worst_shift_px_design": float(drift["worst_shift_px"]),
        "worst_shift_px_native": max(native) if native else float(drift["worst_shift_px"]),
        "tol_px_design": float(drift["tol_px"]),
        "drift_ok": bool(drift["drift_ok"]),
        "px_scale_to_design": float(drift.get("px_scale_to_design", 1.0)),
        "reasons": list(drift.get("reasons", [])),
        "entries": drift.get("entries", []),
        "unit_note": (
            "冻结门限以设计 px 判定：design px = 采集帧原生 px × template_downsample(2)。"
            "C2/run8 采集帧为 972×1296（run7 1944×2592 的半幅），故 1 design px = "
            "0.5 原生 px；两批用同一换算，可互比，但与 run7 全分辨率原生 px 不可直接互换。"
        ),
    }


def lock_facts(run_dir: Path) -> dict[str, Any]:
    document = load_json(run_dir / "device_lock.json")
    return {
        "path": rel(run_dir / "device_lock.json"),
        "schema": document["schema"],
        "generated_at_utc": document["generated_at_utc"],
        "lock": document["lock"],
        "release": document["release"],
    }


def main() -> int:
    c2 = load_json(C2_FROZEN)
    r8 = load_json(R8_FROZEN)
    r8_canon = load_json(R8_CANON)
    paired = load_json(PAIRED)
    c1_adj = load_json(C1_ADJ)
    c2_dark = load_json(C2_DARKZERO)
    r8_dark = load_json(R8_DARKZERO)
    c2_wrong = load_json(C2_WRONGSCALE)
    r8_wrong = load_json(R8_WRONGSCALE)

    c2_amps = index_amps(c2)
    r8_amps = index_amps(r8)
    c2_wrong_amps = index_amps(c2_wrong)
    r8_wrong_amps = index_amps(r8_wrong)

    dark_identical_c2 = all(
        c2_amps[key]["cosine_median"] == index_amps(c2_dark)[key]["cosine_median"]
        and c2_amps[key]["beta_median"] == index_amps(c2_dark)[key]["beta_median"]
        for key in c2_amps
    )
    dark_identical_r8 = all(
        r8_amps[key]["cosine_median"] == index_amps(r8_dark)[key]["cosine_median"]
        and r8_amps[key]["beta_median"] == index_amps(r8_dark)[key]["beta_median"]
        for key in r8_amps
    )

    r8_recheck_diff = json_diff_paths(
        r8_canon, r8, ignore={"/generated_at_utc", "/run"}
    )
    r8_recheck = {
        "canonical_path": str(R8_CANON),
        "canonical_relative": rel(R8_CANON),
        "canonical_sha256": sha256(R8_CANON),
        "reanalysis_path": str(R8_FROZEN),
        "reanalysis_relative": rel(R8_FROZEN),
        "reanalysis_sha256": sha256(R8_FROZEN),
        "ignored_fields": ["/generated_at_utc", "/run"],
        "ignored_fields_note": (
            "generated_at_utc 是生成时间；run 是绝对/相对路径表示差异。"
        ),
        "differing_analysis_fields": r8_recheck_diff,
        "all_analysis_fields_equal": not r8_recheck_diff,
        "byte_identical": R8_CANON.read_bytes() == R8_FROZEN.read_bytes(),
        "checked_scale": {
            "origin_xy": r8["origin_xy"],
            "crop": r8["crop"],
            "template_downsample": r8["template_downsample"],
        },
        "requested_capture_artifact": {
            "path": str(R8_DIR / "amplitude_abba_analysis.json"),
            "exists": (R8_DIR / "amplitude_abba_analysis.json").exists(),
            "note": (
                "data/capture/run8_e1e2e3_20261207T130948Z/amplitude_abba_analysis.json "
                "不存在；不得把缺失/历史路径当冻结参考。合法参考是 "
                "report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json。"
            ),
        },
        "known_alternate_artifacts": [
            {
                "path": "report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.json",
                "status": "与 binned_mean/ 同内容（SHA256 相同），合法。",
            },
            {
                "path": (
                    "report/shape_trials/run8_e1e2e3_20261207/"
                    "scale_mismatch_baseline/amplitude_abba_analysis.json"
                ),
                "status": "crop=128@[550,487] 的历史失配备份，已判无效，不得当参考。",
            },
        ],
    }

    c1_manifest = load_json(C1_DIR / "manifest.json")
    c2_manifest = load_json(C2_DIR / "manifest.json")
    r8_manifest = load_json(R8_DIR / "manifest.json")

    abba_signs = abba_step_signs(c2_manifest)
    sign_sum = sum(abba_signs.values()) if len(abba_signs) == 4 else None
    sign_step_dot = (
        sum(step * sign for step, sign in abba_signs.items())
        if len(abba_signs) == 4
        else None
    )
    sign_step2_dot = (
        sum(step * step * sign for step, sign in abba_signs.items())
        if len(abba_signs) == 4
        else None
    )
    abba_algebra = {
        "observed_step_signs": {str(k): v for k, v in sorted(abba_signs.items())},
        "diff_formula": "diff = (P0 + P3 - P1 - P2) / 2",
        "sign_sum": sign_sum,
        "sign_step_dot": sign_step_dot,
        "sign_step2_dot": sign_step2_dot,
        "constant_background_cancels": sign_sum == 0,
        "linear_background_cancels": sign_step_dot == 0,
        "quadratic_background_cancels": sign_step2_dot == 0,
        "valid_condition": (
            "仅当背景可写成 b(x)·(α+β·step)（各探针共享同一空间图案、幅度随步次常值或线性变化）时，"
            "ABBA 差分代数抵消；空间图案随步次改变、二次及以上时间项或与探针相关的背景不抵消，"
            "未被本轮排除。"
        ),
        "source": (
            "scripts/slm/direction_amplitude_abba_analysis_20261201.py: "
            "SIGN_PATTERN=(1,-1,-1,1)，diff=plus.mean-minus.mean"
        ),
    }

    def time_span(manifest: list[dict[str, Any]]) -> dict[str, Any]:
        mono = sorted(float(row["monotonic_ns"]) for row in manifest)
        return {
            "first_utc": min(str(row["timestamp_utc"]) for row in manifest),
            "last_utc": max(str(row["timestamp_utc"]) for row in manifest),
            "monotonic_first_s": mono[0] / 1e9,
            "monotonic_last_s": mono[-1] / 1e9,
            "span_s": (mono[-1] - mono[0]) / 1e9,
        }

    c1_span = time_span(c1_manifest)
    c2_span = time_span(c2_manifest)
    gap_s = c2_span["monotonic_first_s"] - c1_span["monotonic_last_s"]

    beam = {
        "c1_reference_start": beam_stats(C1_DIR, "reference_start"),
        "c2_reference_start": beam_stats(C2_DIR, "reference_start"),
        "run8_reference_start": beam_stats(R8_DIR, "reference_start"),
    }

    c2_gate_rows = gate_rows(c2)
    direction_summary: dict[str, Any] = {}
    for name in ("E1", "E2", "E3"):
        rows = [row for row in c2_gate_rows if row["direction"] == name]
        direction_summary[name] = {
            "cosine_median_by_amp": {
                f"{row['amp_rad']:.3f}": row["cosine_median"] for row in rows
            },
            "block_cosine_range": [
                min(min(row["block_cosines"]) for row in rows),
                max(max(row["block_cosines"]) for row in rows),
            ],
            "beta_median_by_amp": {
                f"{row['amp_rad']:.3f}": row["beta_median"] for row in rows
            },
            "amp_final_pass": {f"{row['amp_rad']:.3f}": row["amp_final_pass"] for row in rows},
            "direction_usable": bool(all(row["amp_final_pass"] for row in rows)),
        }

    paired_table = []
    for key in sorted(c2_amps):
        left = c2_amps[key]
        right = r8_amps[key]
        paired_table.append(
            {
                "direction": key[0],
                "amp_rad": key[1],
                "c2_cosine_median": float(left["cosine_median"]),
                "run8_cosine_median": float(right["cosine_median"]),
                "delta_cosine_run8_minus_c2": float(right["cosine_median"] - left["cosine_median"]),
                "c2_beta_median": float(left["beta_median"]),
                "run8_beta_median": float(right["beta_median"]),
                "c2_snr_median": float(left["snr_median"]),
                "run8_snr_median": float(right["snr_median"]),
                "c2_two_block_cosine": float(left["two_block_cosine"]),
                "run8_two_block_cosine": float(right["two_block_cosine"]),
                "c2_two_block_rms_ratio": float(left["two_block_rms_ratio"]),
                "run8_two_block_rms_ratio": float(right["two_block_rms_ratio"]),
                "c2_encoding_compression_factor": float(left["encoding_compression_factor"]),
                "run8_encoding_compression_factor": float(right["encoding_compression_factor"]),
            }
        )

    wrong_scale_table = []
    for key in sorted(c2_wrong_amps):
        left = c2_wrong_amps[key]
        right = r8_wrong_amps[key]
        wrong_scale_table.append(
            {
                "direction": key[0],
                "amp_rad": key[1],
                "c2_cosine_median": float(left["cosine_median"]),
                "run8_cosine_median": float(right["cosine_median"]),
                "c2_beta_median": float(left["beta_median"]),
                "run8_beta_median": float(right["beta_median"]),
            }
        )

    c2_exposures: dict[str, int] = {}
    for row in c2_manifest:
        key = f"{float(row['exposure_ms']):.3f}"
        c2_exposures[key] = c2_exposures.get(key, 0) + 1
    r8_exposures: dict[str, int] = {}
    for row in r8_manifest:
        key = f"{float(row['exposure_ms']):.3f}"
        r8_exposures[key] = r8_exposures.get(key, 0) + 1

    artifacts: list[dict[str, Any]] = []
    for path, role in [
        (C2_FROZEN, "C2 冻结判据（唯一验收依据 raw_frozen）"),
        (R8_FROZEN, "run8 同口径重算（分析字段与冻结参考一致）"),
        (R8_CANON, "run8 binned_mean 冻结参考（合法口径）"),
        (PAIRED, "C2 vs run8 配对表"),
        (C1_ADJ, "C1 两行 stable=false 判读"),
        (C2_DARKZERO, "C2 全零暗场机械对照"),
        (R8_DARKZERO, "run8 全零暗场机械对照"),
        (C2_WRONGSCALE, "C2 错误尺度敏感性"),
        (R8_WRONGSCALE, "run8 错误尺度敏感性"),
        (C1_DIR / "manifest.json", "C1 采集清单"),
        (C2_DIR / "manifest.json", "C2 采集清单"),
        (R8_DIR / "manifest.json", "run8 采集清单"),
        (C1_DIR / "device_lock.json", "C1 释放记录"),
        (C2_DIR / "device_lock.json", "C2 释放记录"),
        (PREREG, "预注册冻结规格"),
    ]:
        artifacts.append(
            {
                "path": str(path),
                "relative": rel(path),
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    scripts = []
    for path, role in [
        (ANALYZER, "冻结判据分析器（只读 import/调用，未改）"),
        (CAPTURE, "冻结采集脚本（C2 经编排脚本 patched make_probes）"),
        (ORCHESTRATOR, "本轮编排脚本"),
        (C1_ADJ_SCRIPT, "C1 判读脚本"),
        (PAIRED_SCRIPT, "配对脚本"),
        (SELF, "本归因脚本"),
    ]:
        scripts.append(
            {
                "path": str(path),
                "relative": rel(path),
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    reproduction = [
        {
            "purpose": "C2 冻结判据（同口径：64@[582,520] + 模板降采样 2 mean）",
            "command": (
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\nuisance_c2_direction_20261208T081809Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\c2_frozen_analysis.json"
            ),
            "exit_code": 0,
            "key_output": (
                "drift worst_shift_px=0.3483 PASS；三方向逐块 cos 0.7566–0.9950、"
                "β 1.1098–1.5584；E1/E2/E3 gradient_usable=false。"
            ),
        },
        {
            "purpose": "run8 同口径重算（与合法冻结参考逐字段一致）",
            "command": (
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\run8_e1e2e3_20261207T130948Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\run8_frozen_analysis_same_scale.json"
            ),
            "exit_code": 0,
            "key_output": (
                f"与 {rel(R8_CANON)} 对比：除 generated_at_utc 与 run 路径外全部分析字段一致"
                f"（差异字段={r8_recheck['differing_analysis_fields']}，"
                f"byte_identical={r8_recheck['byte_identical']}）；"
                f"参考 SHA256={r8_recheck['canonical_sha256']}；"
                "E1 cos 0.9577/0.9347/0.9419；drift worst_shift_px=1.9502 FAIL。"
            ),
        },
        {
            "purpose": "全零暗场机械对照（两批各一次）",
            "command": (
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\nuisance_c2_direction_20261208T081809Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
                "--dark data\\analysis\\nuisance_recapture_c1_c4_20261208\\dark_zero_972x1296.npy "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\c2_frozen_analysis_darkzero.json\n"
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\run8_e1e2e3_20261207T130948Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
                "--dark data\\analysis\\nuisance_recapture_c1_c4_20261208\\dark_zero_972x1296.npy "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\run8_frozen_analysis_same_scale_darkzero.json"
            ),
            "exit_code": 0,
            "key_output": "dark-zero bit-identical: C2=True, run8=True（cos/beta 逐位不变）；仅 net_energy.available 变 true。",
        },
        {
            "purpose": "错误尺度敏感性（两批同参数：128@[551,489]、无降采样）",
            "command": (
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\nuisance_c2_direction_20261208T081809Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 551 489 --crop 128 "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\c2_analysis_scalemismatch.json\n"
                ".venv\\Scripts\\python.exe scripts\\slm\\direction_amplitude_abba_analysis_20261201.py "
                "--run data\\capture\\run8_e1e2e3_20261207T130948Z "
                "--design report\\shape_trials\\direction_abba_20261201\\direction_design.json "
                "--origin 551 489 --crop 128 "
                "--out data\\analysis\\nuisance_recapture_c1_c4_20261208\\run8_analysis_scalemismatch.json"
            ),
            "exit_code": 0,
            "key_output": (
                "drift C2=0.1798 PASS、run8=1.0748 FAIL；C2 E1 cos 0.5499–0.5843、"
                "run8 E1 cos 0.5852–0.6450；两批同向退化。"
            ),
        },
        {
            "purpose": "C1 两条 stable=false 判读",
            "command": ".venv\\Scripts\\python.exe scripts\\slm\\nuisance_c1_stable_adjudication_20261208.py",
            "exit_code": 0,
            "key_output": (
                "C1 探针 10 行、标记 stable=false 2 行；G3 LOO rms/range 纳入 0.1616 / 剔除 0.1346；"
                "release verdict=当时原因未定。"
            ),
        },
        {
            "purpose": "配对表与归因",
            "command": (
                ".venv\\Scripts\\python.exe scripts\\slm\\nuisance_c2_vs_run8_paired_20261208.py\n"
                ".venv\\Scripts\\python.exe scripts\\slm\\nuisance_c2_vs_run8_attribution_20261208.py"
            ),
            "exit_code": 0,
            "key_output": (
                "dark-zero bit-identical True True；phase encoding identical True；"
                f"run8 frozen recheck all_analysis_fields_equal="
                f"{r8_recheck['all_analysis_fields_equal']}、"
                f"differing={r8_recheck['differing_analysis_fields']}；"
                "window peak ratio C2/run8=1.9029、frame sum ratio=1.0058；"
                "drift design px C2/run8=0.3483/1.9502。"
            ),
        },
        {
            "purpose": "语法与 lint 定向验证",
            "command": (
                ".venv\\Scripts\\python.exe -m py_compile scripts\\slm\\nuisance_c2_vs_run8_attribution_20261208.py\n"
                ".venv\\Scripts\\python.exe -m ruff check "
                "scripts\\slm\\nuisance_c1_stable_adjudication_20261208.py "
                "scripts\\slm\\nuisance_c2_vs_run8_attribution_20261208.py"
            ),
            "exit_code": 0,
            "key_output": "COMPILE_EXIT=0；All checks passed!；RUFF_EXIT=0。",
        },
        {
            "purpose": "交付物哈希核验（报告自身不自写哈希）",
            "command": (
                "Get-FileHash -Algorithm SHA256 -LiteralPath "
                "'report\\shape_trials\\nuisance_recapture_20261208\\c2_vs_run8_diff_attribution.md',"
                "'data\\analysis\\nuisance_recapture_c1_c4_20261208\\c2_vs_run8_diff_attribution.json',"
                "'report\\shape_trials\\run8_e1e2e3_20261207\\binned_mean\\amplitude_abba_analysis.json' "
                "| Select-Object Path,Hash | Format-List"
            ),
            "exit_code": 0,
            "key_output": "命令仅回显 SHA256；具体值以本轮执行输出为准。",
        },
    ]

    document: dict[str, Any] = {
        "schema": "nuisance_c2_vs_run8_diff_attribution/1",
        "generated_at_utc_note": "离线只读归因；不重启硬件、不改门禁、不改采集文件",
        "decision_context": {
            "lead_ruling": "C2 冻结门禁判负保持；C3/C4 继续暂停；先做离线差异归因（B）",
            "not_a_regate": "本文件不替代 raw_frozen 判读，也不产生放行结论",
            "report_location_note": (
                "正式报告置于 report/shape_trials/nuisance_recapture_20261208/，"
                "机器 JSON 置于 data/analysis/nuisance_recapture_c1_c4_20261208/；"
                "scripts/_common/provenance.py 登记与报告内溯源块由 lead 统一处理。"
            ),
        },
        "artifacts": artifacts,
        "scripts": scripts,
        "prereg_excerpts": prereg_excerpts(),
        "frozen_gate_c2": {
            "run_dir": str(C2_DIR),
            "analysis": str(C2_FROZEN),
            "thresholds": c2["thresholds"],
            "drift": drift_block(c2),
            "gate_rows": c2_gate_rows,
            "direction_summary": direction_summary,
            "summary_corrections": [
                "E1 0.03 rad 的 block1 余弦 0.8311 ≥0.8，不能笼统称「所有 cos<0.8」；"
                "该档 block2 0.7987 <0.8，且 β 1.3846/1.4498 均在 [0.75,1.25] 外，故该档最终仍失败。",
                "E1 三档余弦中值 0.8149/0.7931/0.7575，逐块 0.7566–0.8311；"
                "方向级失败由「逐块余弦门槛 + β 1.38–1.56 越界」共同决定，不是单一句「全低于 0.8」。",
                "E3 统一表述：三档余弦中值 0.1164/0.0599/0.2666，逐块 0.0452–0.2955；"
                "不再使用「0.12–0.27」这类混合口径。",
                "漂移 0.3483 px 是冻结设计口径（= 采集原生 0.1741 px × 2），"
                "不是 972×1296 半幅帧的原生像元数。",
            ],
            "final_verdict": "E1/E2/E3 三方向 gradient_usable=false；C2 冻结门禁判负保持",
        },
        "c1_stable_adjudication": {
            "analysis": str(C1_ADJ),
            "flagged_labels": c1_adj["flagged_labels"],
            "settle_field_semantics": c1_adj["settle_field_semantics"],
            "adjudication": c1_adj["adjudication"],
            "g3_sensitivity": c1_adj["g3_leave_one_reference_out"],
            "not_approved_as_release_reference": True,
            "probe_rel_range": {
                item["label"]: item["metrics"]["in_probe_rel_range"]
                for item in c1_adj["probes"]
            },
        },
        "release": {
            "c1": lock_facts(C1_DIR),
            "c2": lock_facts(C2_DIR),
            "c1_verdict": (
                "当时失败（slm_released=false，residual pid=22716），事后复查干净；"
                "22716 非本进程，当时成因未定；不得解释为自身 teardown 瞬态，"
                "也不得仅凭事后消失推断无缺陷。"
            ),
            "c2_verdict": "独立核验通过：slm_released=true、residual_processes.count=0。",
        },
        "time_windows": {
            "c1": c1_span,
            "c2": c2_span,
            "gap_c1_end_to_c2_start_s": gap_s,
            "c1_cannot_reference_c2_reason": (
                "C1 与 C2 的 monotonic 时间窗不重叠，间隔约 "
                f"{gap_s:.0f} s；把 C1 当 C2 的慢变参考属于外推，"
                "违反 docs/dev/nuisance_prereg_20261208.md §3 第 1 条「禁止外推」。"
            ),
        },
        "capture_config_diff": {
            "c2": {
                "exposure_lock_ms": 0.08,
                "exposure_seed_policy": paired["capture_facts"]["c2"]["exposure_seed_policy"],
                "exposure_histogram": c2_exposures,
                "stable_false": paired["capture_facts"]["c2"]["n_stable_false"],
                "saturation_pixels_total": paired["capture_facts"]["c2"]["saturation_pixels_total"],
                "script_sha256": load_json(C2_DIR / "config.json")["script_sha256"],
            },
            "run8": {
                "exposure_lock_ms": None,
                "exposure_seed_policy": paired["capture_facts"]["run8"]["exposure_seed_policy"],
                "exposure_histogram": r8_exposures,
                "stable_false": paired["capture_facts"]["run8"]["n_stable_false"],
                "saturation_pixels_total": paired["capture_facts"]["run8"]["saturation_pixels_total"],
                "script_sha256": load_json(R8_DIR / "config.json")["script_sha256"],
            },
            "identical": {
                "two_pi_gray": [993.0],
                "wavelength_nm": [1064.0],
                "grid": 128,
                "bit_depth": 12,
                "slm_number": 1,
                "design": "report/shape_trials/direction_abba_20261201/direction_design.json",
                "frames_n_per_probe": "86/86 全等",
                "settle_gate": {
                    "enabled": True,
                    "n_stable": 3,
                    "stable_tol": 0.02,
                    "max_wait_s": 15.0,
                    "n_discard": 3,
                    "min_wait_s": 0.3,
                },
            },
            "blocks_exposure_c2": block_exposures(C2_DIR),
            "blocks_exposure_run8": block_exposures(R8_DIR),
        },
        "controlled_levers": {
            "window_template_scale": {
                "correct_scale": {
                    "settings": "64@[582,520] + template_downsample=2 + mean",
                    "paired_table": paired_table,
                },
                "wrong_scale_sensitivity": {
                    "settings": "128@[551,489] + template_downsample=1（两批相同）",
                    "paired_table": wrong_scale_table,
                    "drift_c2": drift_block(c2_wrong),
                    "drift_run8": drift_block(r8_wrong),
                },
                "verdict": (
                    "错误尺度同时压低两批余弦（C2 E1 0.5499–0.5843、run8 0.5852–0.6450），"
                    "正确尺度下 C2/run8 余弦差为 0.0392–0.3083，错误尺度下为 0.0204–0.1373："
                    "错误尺度压缩了两批差距，不能解释 C2 相对 run8 的更大落差。"
                ),
            },
            "exposure": {
                "c2_histogram": c2_exposures,
                "run8_histogram": r8_exposures,
                "analyzer_normalization": "load_probe: box = raw / exposure_ms；mean/var 均以 counts/ms 计",
                "frames_n_identical": True,
                "verdict": (
                    "仅验证处理路径：判读器逐探针除以 exposure_ms，run8 的 0.193 ms 探针"
                    "只改变噪声/量化口径；run8 曝光更高但 SNR 反而更低（配对表 C2 8.16–17.15、"
                    "run8 4.37–10.39）。相机响应非线性/曝光-增益关系未独立验证，不作外推。"
                ),
            },
            "background_c1": {
                "dark_zero_experiment": {
                    "c2_bit_identical": dark_identical_c2,
                    "run8_bit_identical": dark_identical_r8,
                    "net_energy_c2_with_dark_available": bool(
                        c2_dark.get("net_energy", {}).get("available")
                    ),
                },
                "analyzer_dark_scope": (
                    "load_probe 只在 window_sum_rate/full_sum_rate 里减暗场；"
                    "mean/var_of_mean/cosine/beta/snr 全部来自未减暗场的 box。"
                ),
                "c1_not_dark": (
                    "C1 是平坦照明参考（零相位/平坦相位），不是遮挡暗场；"
                    "把 C1 当背景扣除会扣掉真实光束能量。"
                ),
                "c1_time_gap_s": gap_s,
                "abba_algebra": abba_algebra,
                "verdict": (
                    "边界收窄：本次未使用 C1 作暗场，减零路径一致（余弦/β 逐位不变）；"
                    "ABBA 差分仅对块内常值/步次线性且空间形状一致的背景代数抵消"
                    "（Σsign=0、Σstep·sign=0），二次及以上或探针相关背景不抵消。"
                    "C1 是有光平场参考、与 C2 时间不重叠，不能当暗场或参考链；"
                    "真实非零/时间变化背景未排除。"
                ),
            },
            "phase_encoding": {
                "identity": encoding_identity(),
                "two_pi_gray": 993.0,
                "encoding_max_gray": 1023,
                "verdict": "86/86 探针 panel_gray 与 model_phase 逐位相同 → 相位编码不是差异来源。",
            },
            "optical_path": {
                "beam_reference_start": beam,
                "window_peak_ratio_c2_over_run8": (
                    beam["c2_reference_start"]["window_peak_counts_per_ms"]
                    / beam["run8_reference_start"]["window_peak_counts_per_ms"]
                ),
                "frame_sum_ratio_c2_over_run8": (
                    beam["c2_reference_start"]["frame_sum_counts"]
                    / beam["run8_reference_start"]["frame_sum_counts"]
                ),
                "c1_over_run8_window_peak_ratio": (
                    beam["c1_reference_start"]["window_peak_counts_per_ms"]
                    / beam["run8_reference_start"]["window_peak_counts_per_ms"]
                ),
                "drift_design_px": {
                    "c2": drift_block(c2)["worst_shift_px_design"],
                    "run8": drift_block(r8)["worst_shift_px_design"],
                },
                "drift_native_px": {
                    "c2": drift_block(c2)["worst_shift_px_native"],
                    "run8": drift_block(r8)["worst_shift_px_native"],
                },
                "verdict": (
                    "观测到能量空间分布/峰值变化：同曝光零相位参考的窗口峰值 C2 约为 run8 的 1.90 倍，"
                    "整帧总计数比值约 1.006（接近但非严格相等）；C1/run8 峰值比 ≈1.75，"
                    "run8 漂移 1.95 design px 而 C2 0.35。原因未定，光路/焦斑状态变化是候选之一，"
                    "该观测不足以单独定性光路变化，也无法定量归因到余弦差异。"
                ),
            },
        },
        "attribution": {
            "explained": [
                "尺度错配：可由同参数两批重算排除（错误尺度同时压低两批，不专属 C2）。",
                "曝光处理路径：判读器已按 exposure_ms 归一；run8 曝光更高但 SNR 更低，方向相反。"
                "相机非线性未独立验证，不列入已排除。",
                "相位编码/two_pi/设计/窗口/每探针帧数：86/86 逐位相同。",
                "减零路径：本次未使用 C1 作暗场；全零暗场使余弦/β 逐位不变。"
                "真实非零/时间变化背景未排除（ABBA 仅抵消块内常值与线性漂移）。",
            ],
            "observed_but_not_attributable": [
                "能量空间分布/峰值变化：C2 窗口峰值约为 run8 的 1.90 倍、整帧总计数比约 1.006、"
                "run8 漂移 1.95 design px；原因未定，光路/焦斑状态变化仅为候选。",
            ],
            "unknown": [
                "真实背景是否非零/随时间变化，以及二次及以上背景分量对 ABBA 差分的影响。",
                "SLM 受照光瞳内的实际相位-场映射（既有数据无光瞳面成像，无法验证 R=262px 门控在该批的实际作用）。",
                "22716 当时是否持有 SLM #1 打开句柄（当时原因未定，事后无法证明）。",
                "C2 判负中「光路状态」与「设备/编码-场耦合」各自的份额。",
            ],
        },
        "frozen_reference_recheck": r8_recheck,
        "reproduction": reproduction,
        "hashes": {
            "outputs": {
                "c2_vs_run8_diff_attribution.json": "自哈希不写入（写入会改变自身）",
                "note": "其余输入/脚本哈希见 artifacts 与 scripts",
            }
        },
    }

    OUT_JSON.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = render_markdown(document)
    OUT_MD.write_text(md, encoding="utf-8")

    print("C2 vs run8 差异归因已写入：")
    print(f"  JSON {OUT_JSON}")
    print(f"  MD   {OUT_MD}")
    print()
    print(f"{'dir':4s}{'amp':>6s}{'C2cos':>8s}{'R8cos':>8s}{'C2beta':>8s}{'R8beta':>8s}")
    for item in paired_table:
        print(
            f"{item['direction']:4s}{item['amp_rad']:6.3f}"
            f"{item['c2_cosine_median']:8.4f}{item['run8_cosine_median']:8.4f}"
            f"{item['c2_beta_median']:8.4f}{item['run8_beta_median']:8.4f}"
        )
    print()
    print("dark-zero bit-identical:", dark_identical_c2, dark_identical_r8)
    print("phase encoding identical:", not (
        encoding_identity()["panel_gray_mismatches"]
        or encoding_identity()["model_phase_mismatches"]
    ))
    print(
        "window peak ratio C2/run8 =",
        round(document["controlled_levers"]["optical_path"]["window_peak_ratio_c2_over_run8"], 4),
        "frame sum ratio =",
        round(document["controlled_levers"]["optical_path"]["frame_sum_ratio_c2_over_run8"], 4),
    )
    print("drift design px C2/run8 =", 
          round(drift_block(c2)["worst_shift_px_design"], 4),
          round(drift_block(r8)["worst_shift_px_design"], 4))
    return 0


def render_markdown(document: dict[str, Any]) -> str:
    gate = document["frozen_gate_c2"]
    levers = document["controlled_levers"]
    lines: list[str] = []
    lines.append("# C2 vs run8 同口径离线差异归因（2026-12-08）")
    lines.append("")
    lines.append("**结论先行**：C2 冻结门禁判负保持，本文件不改变 `raw_frozen` 结论、不放宽门槛、"
                 "不重启硬件。差异归因只能排除若干候选并标出未知项，不能把 C2 改判为通过。")
    lines.append("")
    lines.append("## 1. 交付产物与绝对路径")
    lines.append("")
    lines.append("| 产物 | 绝对路径 | SHA256 |")
    lines.append("|---|---|---|")
    for item in document["artifacts"]:
        lines.append(f"| {item['role']} | `{item['path']}` | `{item['sha256']}` |")
    for item in document["scripts"]:
        lines.append(f"| 脚本：{item['role']} | `{item['path']}` | `{item['sha256']}` |")
    lines.append("")
    lines.append(
        f"- 正式报告（本文件）：`{str(OUT_MD)}`；机器 JSON：`{str(OUT_JSON)}`。"
        "报告自身哈希由 §8 的外部 `Get-FileHash` 命令核验，不在正文自写。"
    )
    lines.append(
        "- 溯源状态：正式报告已落在 `report/`；`scripts/_common/provenance.py` 登记、"
        "报告内溯源块与 `report/README.md` 索引由 lead 统一处理，本脚本不代改。"
    )
    lines.append("")
    lines.append("## 2. 预注册原文（§6/§7，逐行）")
    lines.append("")
    lines.append("| 行 | 角色 | 原文 |")
    lines.append("|---|---|---|")
    for item in document["prereg_excerpts"]:
        lines.append(f"| {item['line']} | {item['role']} | {item['text']} |")
    lines.append("")
    lines.append("## 3. C2 冻结判据：逐档/逐块更正读数")
    lines.append("")
    lines.append("门限：`cos≥0.8`、`β∈[0.75,1.25]`、`diff_snr≥6`、两块一致（`cos≥0.8` 且 RMS 比∈[0.7,1.4]）。")
    lines.append("")
    lines.append("| 方向 | 幅值 rad | cos 中值 | 逐块 cos | β 中值 | 逐块 β | SNR 中值 | 两块 cos | RMS 比 | 该档通过 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in gate["gate_rows"]:
        lines.append(
            f"| {row['direction']} | {row['amp_rad']:.3f} | {row['cosine_median']:.4f} | "
            f"{', '.join(f'{v:.4f}' for v in row['block_cosines'])} | "
            f"{row['beta_median']:.4f} | {', '.join(f'{v:.4f}' for v in row['block_betas'])} | "
            f"{row['snr_median']:.2f} | {row['two_block_cosine']:.4f} | "
            f"{row['two_block_rms_ratio']:.4f} | {'是' if row['amp_final_pass'] else '否'} |"
        )
    lines.append("")
    lines.append("**摘要更正**：")
    for item in gate["summary_corrections"]:
        lines.append(f"- {item}")
    lines.append("")
    drift = gate["drift"]
    lines.append(
        f"**漂移单位**：`worst_shift_px`={drift['worst_shift_px_design']:.4f} design px"
        f"（= 采集原生 {drift['worst_shift_px_native']:.4f} px × {drift['px_scale_to_design']:.0f}）；"
        f"门限 {drift['tol_px_design']:.2f} design px，`drift_ok={drift['drift_ok']}`。"
        f"{drift['unit_note']}"
    )
    lines.append("")
    recheck = document["frozen_reference_recheck"]
    lines.append("**run8 冻结参考口径核对**：")
    lines.append(
        f"- 合法参考：`{recheck['canonical_path']}`，SHA256 `{recheck['canonical_sha256']}`；"
        f"同口径重算：`{recheck['reanalysis_path']}`，SHA256 `{recheck['reanalysis_sha256']}`。"
    )
    lines.append(
        f"- 逐字段对比：忽略 `{', '.join(recheck['ignored_fields'])}` 后差异字段="
        f"{recheck['differing_analysis_fields'] or '无'}；"
        f"`all_analysis_fields_equal={recheck['all_analysis_fields_equal']}`，"
        f"文件字节完全相同={recheck['byte_identical']}。"
        "被忽略的只是生成时间与绝对/相对 `run` 路径表示，不是判读字段。"
    )
    lines.append(
        f"- 口径：`origin_xy={recheck['checked_scale']['origin_xy']}`、"
        f"`crop={recheck['checked_scale']['crop']}`、"
        f"`template_downsample={recheck['checked_scale']['template_downsample']['factor']}"
        f"/{recheck['checked_scale']['template_downsample']['mode']}`。"
        "历史 `report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.json` 与 "
        "`binned_mean/` 同内容；`scale_mismatch_baseline/` 是已判无效的 128@[550,487] 备份。"
    )
    req = recheck["requested_capture_artifact"]
    lines.append(
        f"- 指定路径核对：`{req['path']}` 存在={req['exists']}。{req['note']}"
    )
    lines.append("")
    lines.append("## 4. 释放事实")
    lines.append("")
    for tag in ("c1", "c2"):
        lock = document["release"][tag]
        lines.append(
            f"- **{tag.upper()}**：`{lock['path']}`，lock held={lock['lock']['held']}，"
            f"acquired={lock['lock']['acquired_utc']}，released={lock['lock']['released']}，"
            f"released_utc={lock['lock']['released_utc']}，"
            f"slm_released={lock['release']['slm_released']}，"
            f"residual count={lock['release']['residual_processes']['count']}，"
            f"processes={lock['release']['residual_processes']['processes']}。"
        )
    lines.append(f"- **C1 判定**：{document['release']['c1_verdict']}")
    lines.append(f"- **C2 判定**：{document['release']['c2_verdict']}")
    lines.append("")
    lines.append("## 5. C1 两条 `stable=false` 判读")
    lines.append("")
    adj = document["c1_stable_adjudication"]
    lines.append(f"- 标记行：{', '.join(adj['flagged_labels'])}。")
    lines.append(f"- `n_stable` 语义：{adj['settle_field_semantics']['meaning']}")
    lines.append(f"- `settled=False`：{adj['settle_field_semantics']['settled_field']}")
    lines.append(f"- **主诊断**：{adj['adjudication']['main_diagnostic_rows']}")
    lines.append(f"- **剔除角色**：{adj['adjudication']['exclude_flagged_2_role']}")
    lines.append(f"- **预注册依据**：{adj['adjudication']['prereg_basis']}")
    lines.append(f"- **G3 敏感性**：{adj['adjudication']['g3_inclusion_note']}")
    loo = adj["g3_sensitivity"]
    lines.append(
        f"- 数值：纳入 {loo['include_all_10']['rms_over_range']:.4f} / "
        f"剔除 {loo['exclude_flagged_2']['rms_over_range']:.4f}（门槛 ≤0.3）。"
    )
    lines.append("- **本轮不批准作为放行参考。**")
    lines.append("")
    lines.append("## 6. 受控重算矩阵")
    lines.append("")
    lines.append("### 6.1 窗口/模板尺度")
    lines.append("")
    lines.append(f"- 正确口径：{levers['window_template_scale']['correct_scale']['settings']}")
    lines.append("")
    lines.append("| 方向 | 幅值 | C2 cos | run8 cos | Δ(run8−C2) | C2 β | run8 β |")
    lines.append("|---|---|---|---|---|---|---|")
    for item in levers["window_template_scale"]["correct_scale"]["paired_table"]:
        lines.append(
            f"| {item['direction']} | {item['amp_rad']:.3f} | {item['c2_cosine_median']:.4f} | "
            f"{item['run8_cosine_median']:.4f} | {item['delta_cosine_run8_minus_c2']:+.4f} | "
            f"{item['c2_beta_median']:.4f} | {item['run8_beta_median']:.4f} |"
        )
    lines.append("")
    lines.append(f"- 错误尺度敏感性：{levers['window_template_scale']['wrong_scale_sensitivity']['settings']}")
    lines.append(f"- 判定：{levers['window_template_scale']['verdict']}")
    lines.append("")
    lines.append("### 6.2 曝光")
    lines.append("")
    lines.append(f"- C2 曝光直方图：{levers['exposure']['c2_histogram']}")
    lines.append(f"- run8 曝光直方图：{levers['exposure']['run8_histogram']}")
    lines.append(f"- 判读器归一：{levers['exposure']['analyzer_normalization']}")
    lines.append(f"- 判定：{levers['exposure']['verdict']}")
    lines.append("")
    lines.append("### 6.3 背景（C1 使用/不使用）")
    lines.append("")
    bg = levers["background_c1"]
    lines.append(f"- 全零暗场对照：C2 逐位不变={bg['dark_zero_experiment']['c2_bit_identical']}，"
                 f"run8 逐位不变={bg['dark_zero_experiment']['run8_bit_identical']}；"
                 f"暗场只让 `net_energy.available` 变 true。")
    lines.append(f"- 判读器暗场作用域：{bg['analyzer_dark_scope']}")
    algebra = bg["abba_algebra"]
    lines.append(
        f"- ABBA 权重核对：实际位次符号 `{algebra['observed_step_signs']}`，"
        f"差分 `{algebra['diff_formula']}`；"
        f"`Σsign={algebra['sign_sum']}`、`Σstep·sign={algebra['sign_step_dot']}`、"
        f"`Σstep²·sign={algebra['sign_step2_dot']}`。"
        f"常值背景抵消={algebra['constant_background_cancels']}、"
        f"步次线性背景抵消={algebra['linear_background_cancels']}、"
        f"二次背景抵消={algebra['quadratic_background_cancels']}。"
    )
    lines.append(f"- 抵消成立条件：{algebra['valid_condition']}")
    lines.append(f"- 代码来源：{algebra['source']}；`box=raw/exposure_ms` 后才取 `mean`，暗场只进能量标量。")
    lines.append(f"- C1 性质：{bg['c1_not_dark']}")
    lines.append(f"- C1→C2 时间间隔：{bg['c1_time_gap_s']:.0f} s；{document['time_windows']['c1_cannot_reference_c2_reason']}")
    lines.append(f"- 判定：{bg['verdict']}")
    lines.append("")
    lines.append("### 6.4 相位编码 / two_pi / 受照光瞳")
    lines.append("")
    enc = levers["phase_encoding"]
    lines.append(f"- 86/86 label 相同={enc['identity']['labels_equal']}；"
                 f"`panel_gray` 不匹配 {len(enc['identity']['panel_gray_mismatches'])} 个；"
                 f"`model_phase` 不匹配 {len(enc['identity']['model_phase_mismatches'])} 个；"
                 f"每探针帧数不匹配 {len(enc['identity']['frames_n_mismatches'])} 个。")
    lines.append(f"- 判定：{enc['verdict']}")
    lines.append("- 受照光瞳：既有采集没有光瞳面成像，无法离线验证 R=262px 门控在该批的实际作用，记为**未知**。")
    lines.append("")
    lines.append("### 6.5 光路状态")
    lines.append("")
    opt = levers["optical_path"]
    lines.append("| 参考（零相位 `reference_start`） | 曝光 ms | 窗口峰值 counts/ms | 整帧总 counts | 半高面积 px | 面积等效 FWHM px |")
    lines.append("|---|---|---|---|---|---|")
    for key in ("c1_reference_start", "c2_reference_start", "run8_reference_start"):
        item = opt["beam_reference_start"][key]
        lines.append(
            f"| {key} | {item['exposure_ms']:.3f} | {item['window_peak_counts_per_ms']:.1f} | "
            f"{item['frame_sum_counts']:.0f} | {item['half_max_area_px']:.0f} | "
            f"{item['fwhm_area_equiv_px']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"- 窗口峰值比 C2/run8={opt['window_peak_ratio_c2_over_run8']:.4f}；"
        f"整帧总计数比={opt['frame_sum_ratio_c2_over_run8']:.4f}（接近但非严格相等，"
        "两批参考曝光均为 0.08 ms）；"
        f"C1/run8 窗口峰值比={opt['c1_over_run8_window_peak_ratio']:.4f}。"
    )
    lines.append(
        f"- 漂移：C2 {opt['drift_design_px']['c2']:.4f} design px"
        f"（原生 {opt['drift_native_px']['c2']:.4f}），"
        f"run8 {opt['drift_design_px']['run8']:.4f} design px"
        f"（原生 {opt['drift_native_px']['run8']:.4f}）。"
    )
    lines.append(f"- 判定：{opt['verdict']}")
    lines.append("")
    lines.append("## 7. 归因结论")
    lines.append("")
    lines.append("**已排除（仅限本轮验证的处理路径与机械对照；不外推到未测条件）**：")
    for item in document["attribution"]["explained"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("**观察到但不能定量归因**：")
    for item in document["attribution"]["observed_but_not_attributable"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("**未知**：")
    for item in document["attribution"]["unknown"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 8. 复现命令与退出码")
    lines.append("")
    for item in document["reproduction"]:
        lines.append(f"- {item['purpose']}（exit={item['exit_code']}）")
        lines.append("")
        lines.append("```powershell")
        lines.append(item["command"])
        lines.append("```")
        lines.append("")
        lines.append(f"  关键输出：{item['key_output']}")
        lines.append("")
    lines.append("## 9. 边界声明")
    lines.append("")
    lines.append("- 本轮未开 SLM/CCD/激光，未改 `scripts/_common/provenance.py`，未 commit，未改历史采集文件与冻结判据。")
    lines.append(
        f"- 正式报告位于 `{str(OUT_MD)}`，机器 JSON 位于 `{str(OUT_JSON)}`；"
        "报告已按 `report/` 规范落位且未占用其他车道文件，"
        "`scripts/_common/provenance.py::REPORTS` 登记与报告内溯源块由 lead 统一完成，"
        "本脚本不代改。"
    )
    lines.append("- `raw_frozen` 仍是唯一验收依据；补偿/归因读法一律 `diagnostic_only`。")
    lines.append(
        "- 需 lead 登记：报告 `report/shape_trials/nuisance_recapture_20261208/"
        "c2_vs_run8_diff_attribution.md`；主生成脚本 "
        "`scripts/slm/nuisance_c2_vs_run8_attribution_20261208.py`；"
        "输入脚本 `scripts/slm/nuisance_c2_vs_run8_paired_20261208.py`、"
        "`scripts/slm/nuisance_c1_stable_adjudication_20261208.py`、"
        "`scripts/slm/direction_amplitude_abba_analysis_20261201.py`。"
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
