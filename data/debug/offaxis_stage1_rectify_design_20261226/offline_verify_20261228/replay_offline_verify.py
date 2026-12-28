"""保光量迭代离线回放：历史 16 帧一致性复核与诊断（纯离线，不碰硬件）。

数据源（只读，不改写）：
- record.json：档位元数据、open_init、逐轮指标、closed_best、ABBA 顺序与均值；
- frames/*.npy：16 帧原始 uint16 证据；
- signals.csv：逐帧冻结指标参考（采集时经 GPU 口径记录）。

工作内容：
1. 按冻结口径复算每帧指标（核心/支持区掩膜、ROI 窗口、背景口径与
   evaluate_roi_metrics 一致），与 record.json / signals.csv 逐字段比对；
2. 逐帧输出冻结判定与适用诊断（保留率、阻尼系数 h、ρ 与 SNR 门、回退判定），
   标明帧角色与不适用项；
3. 历史 8 轮独立筛选（双下界、SNR 门、原分选轮）与敏感性。

约束：不修改冻结判据、不产生新相位、不把下一历史帧当作新试探——回退后缺少
对应新相位实测帧的位置一律标记“轨迹不可观测”。

输出（写到本目录）：
- replay_metrics.csv        逐帧冻结指标（复算）
- replay_diffs.csv          label × field × 参考来源 的差值
- replay_diagnostics.csv    逐帧适用诊断与回退判定
- selection_sensitivity.json 独立筛选、选轮与一致性汇总
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

# 目录结构：本文件位于 data/debug/<lane>/<out>/；parents[4] = 仓库根。
REPO_ROOT = Path(__file__).resolve().parents[4]
LANE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
for _p in (str(LANE_DIR), str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
HISTORY_DEFAULT = (
    REPO_ROOT
    / "dump"
    / "data_debug"
    / "offaxis_stage1_verify_20261225"
    / "stage1_20261226T_squareABBA"
)
SIGNALS_DEFAULT = LANE_DIR / "signals.csv"

# 冻结口径（与历史采集脚本一致）
ROI_ROWS = (1146, 1658)  # 行区间 [1146, 1658)，中心 1402
ROI_COLS = (1100, 1612)  # 列区间 [1100, 1612)，中心 1356
HALF_W_PX = 75.0
HALF_H_PX = 75.0
FULL_SCALE = 4095  # 12bit ADU 饱和电平

RHO_SWEEP = (0.60, 0.75, 0.90, 0.95)
SNR_GATE = 10.0
PEARSON_GATE = 0.75
CV_GATE = 0.35
EE_GATE = 0.35
CV_DROP_MIN = 0.15

FROZEN_FIELDS: tuple[str, ...] = (
    "bg_median",
    "bg_sigma",
    "peak",
    "saturated_px",
    "total_excess",
    "ee_window",
    "target_pearson_roi",
    "core_mean_bgsub",
    "core_cv_bgsub",
    "roi_snr",
    "rel_l2",
    "box_excess",
)
MEANS_FIELDS: tuple[str, ...] = (
    "bg_median",
    "bg_sigma",
    "peak",
    "total_excess",
    "ee_window",
    "target_pearson_roi",
    "core_mean_bgsub",
    "core_cv_bgsub",
    "roi_snr",
    "rel_l2",
)
# signals.csv 列 → 复算字段。csv 的 peak 为全幅峰值（映射到 peak_full）；
# saturated_px/rel_l2 不在 csv 中；score 即原分 composite_score。
CSV_FIELD_MAP: dict[str, str] = {
    "cv": "core_cv_bgsub",
    "pearson": "target_pearson_roi",
    "ee": "ee_window",
    "snr": "roi_snr",
    "core_mean": "core_mean_bgsub",
    "box": "box_excess",
    "sigma": "bg_sigma",
    "bg": "bg_median",
    "roi": "total_excess",
    "peak": "peak_full",
    "score": "composite_score",
}

# 容差：record 存 4 位小数四舍五入的指标；total_excess/box_excess 采集时经
# float32 求和，允许若干 counts 的浮点累计差。实测后依据 replay_diffs 收紧。
TOLERANCES: dict[str, float] = {
    "bg_median": 0.001,
    "bg_sigma": 0.001,
    "peak": 0.0,
    "peak_full": 0.0,
    "saturated_px": 0.0,
    "total_excess": 16.0,
    "ee_window": 2.5e-4,
    "target_pearson_roi": 2.5e-4,
    "core_mean_bgsub": 2.5e-4,
    "core_cv_bgsub": 2.5e-4,
    "roi_snr": 2.5e-4,
    "rel_l2": 2.5e-4,
    "box_excess": 32.0,
    "composite_score": 2.5e-4,
    "cv_drop_ratio": 1.0e-3,
}
DEFAULT_TOL = 2.5e-4
MEAN_TOL = 5.0e-4

_VERDICT_CODE = {
    "accepted": "acc",
    "rejected": "rej",
    "hard_stop_saturation": "hard",
    "stopped": "stop",
    "unobservable": "unobs",
    "reference_invalid": "stop",
}


def _import_metric_api() -> tuple[Any, Any, Any]:
    """惰性导入冻结指标入口（脚本独立运行时补 sys.path，绕开 E402）。"""
    for p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from ao_shaping.utils.image.offaxis_roi import (  # type: ignore
        TargetSpec,
        build_target_mask,
        evaluate_roi_metrics,
    )

    return TargetSpec, build_target_mask, evaluate_roi_metrics


def _round4(v: float) -> float:
    return round(float(v), 4)


@dataclass
class ReplayResult:
    """回放结果：冻结指标复算、一致性差异、诊断、筛选与汇总。"""

    labels: list[str]
    roles: dict[str, str]
    metrics: dict[str, dict[str, float]]
    passes_frozen: dict[str, bool]
    full_saturated: dict[str, bool]
    diffs: list[dict[str, str | float]]
    means: dict[str, dict[str, float]]
    gates: dict[str, Any]
    per_rho: dict[float, dict[str, Any]]
    best_round: dict[str, Any]
    max_abs: dict[str, float]
    record_head: str
    diagnostics_rows: list[dict[str, Any]] = field(default_factory=list)


def _load_record(history_dir: Path) -> dict[str, Any]:
    rec = json.loads((history_dir / "record.json").read_text(encoding="utf-8"))
    if not rec.get("tiers"):
        raise ValueError("record.json 缺少 tiers")
    return rec


def _load_frame(history_dir: Path, label: str) -> np.ndarray:
    arr = np.load(history_dir / "frames" / f"{label}.npy")
    if arr.dtype != np.uint16 or arr.ndim != 2:
        raise ValueError(f"帧 {label} 类型/维度不符合预期: {arr.dtype} {arr.shape}")
    return arr


def _compute_frame_metrics(
    frame: np.ndarray,
    target_norm: np.ndarray,
    core_mask: np.ndarray,
    support_mask: np.ndarray,
    evaluate_roi_metrics: Any,
) -> dict[str, float]:
    roi = np.ascontiguousarray(frame[ROI_ROWS[0] : ROI_ROWS[1], ROI_COLS[0] : ROI_COLS[1]])
    m = evaluate_roi_metrics(roi, target_norm, core_mask)
    bg = float(m.bg_median)
    excess = np.maximum(roi.astype(np.float32) - np.float32(bg), np.float32(0.0))
    box = float(excess[support_mask].sum(dtype=np.float64))
    return {
        "bg_median": float(m.bg_median),
        "bg_sigma": float(m.bg_sigma),
        "peak": float(m.peak),
        "peak_full": float(frame.max()),
        "saturated_px": float(m.saturated_px),
        "total_excess": float(m.total_excess),
        "ee_window": float(m.ee_window),
        "target_pearson_roi": float(m.target_pearson_roi),
        "core_mean_bgsub": float(m.core_mean_bgsub),
        "core_cv_bgsub": float(m.core_cv_bgsub),
        "roi_snr": float(m.roi_snr),
        "rel_l2": float(m.rel_l2),
        "box_excess": box,
        "composite_score": float(m.composite_score()),
        "passes_frozen_gate": bool(
            m.saturated_px == 0 and m.passes_gate(pearson_min=PEARSON_GATE, cv_max=CV_GATE)
        ),
    }


def _role_of(label: str) -> str:
    if label == "align_carrier":
        return "align"
    if label == "open_h75":
        return "open_baseline"
    if label.startswith("closed_h75_r"):
        return "closed_round"
    if label.startswith("abba_h75_A"):
        return "abba_open"
    if label.startswith("abba_h75_B"):
        return "abba_closed"
    return "other"


def _read_signals(signals_csv: Path) -> list[dict[str, Any]]:
    with signals_csv.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"{signals_csv} 为空")
    return rows


def _diff_rows(
    metrics: dict[str, dict[str, float]],
    labels: list[str],
    csv_ref: dict[str, dict[str, str]] | None,
    rec_ref: dict[str, dict[str, str]] | None,
) -> list[dict[str, str | float]]:
    """逐标签产生差异行：record 按冻结字段全集，csv 按 CSV_FIELD_MAP 映射。"""
    rows: list[dict[str, str | float]] = []
    for label in labels:
        vals = metrics[label]
        if rec_ref is not None and label in rec_ref:
            for fld in FROZEN_FIELDS:
                if fld not in rec_ref[label] or fld not in vals:
                    continue
                ref_v = float(rec_ref[label][fld])
                rows.append(
                    {
                        "label": label,
                        "field": fld,
                        "ref_source": "record",
                        "ref": ref_v,
                        "value": float(vals[fld]),
                        "diff": float(vals[fld]) - ref_v,
                    }
                )
        if csv_ref is not None and label in csv_ref:
            for fld, raw in csv_ref[label].items():
                if fld not in vals:
                    continue
                ref_v = float(raw)
                rows.append(
                    {
                        "label": label,
                        "field": fld,
                        "ref_source": "csv",
                        "ref": ref_v,
                        "value": float(vals[fld]),
                        "diff": float(vals[fld]) - ref_v,
                    }
                )
    return rows


def run_replay(
    history_dir: Path | str,
    signals_csv: Path | str | None = None,
    *,
    rho_sweep: tuple[float, ...] = RHO_SWEEP,
) -> ReplayResult:
    """执行离线回放并返回全部结果（不写盘，便于测试复用）。"""
    history = Path(history_dir)
    signals_path = Path(signals_csv) if signals_csv else None
    rec = _load_record(history)
    tiers = rec["tiers"][0]
    labels = [f["label"] for f in rec["frames"]] if rec.get("frames") else []
    if len(labels) != 16:
        raise ValueError(f"record.frames 应含 16 帧，实际 {len(labels)}")

    target_spec, build_target_mask, evaluate_roi_metrics = _import_metric_api()
    spec = target_spec(
        shape="square",
        half_w_px=HALF_W_PX,
        half_h_px=HALF_H_PX,
        offset_x_px=0.0,
        offset_y_px=0.0,
    )
    roi_h = ROI_ROWS[1] - ROI_ROWS[0]
    roi_w = ROI_COLS[1] - ROI_COLS[0]
    target_norm, core_mask = build_target_mask(spec, roi_h, roi_w)
    support_mask = target_norm >= (0.15 * float(target_norm.max()))

    metrics: dict[str, dict[str, float]] = {}
    passes_frozen: dict[str, bool] = {}
    full_saturated: dict[str, bool] = {}
    for label in labels:
        frame = _load_frame(history, label)
        row = _compute_frame_metrics(
            frame, target_norm, core_mask, support_mask, evaluate_roi_metrics
        )
        passes_frozen[label] = bool(row.pop("passes_frozen_gate"))
        full_saturated[label] = bool(np.any(frame >= FULL_SCALE))
        metrics[label] = row

    # 参考值
    csv_ref: dict[str, dict[str, str]] | None = None
    if signals_path is not None and signals_path.exists():
        sig_rows = _read_signals(signals_path)
        if len(sig_rows) != len(labels):
            raise ValueError(f"signals.csv 行数 {len(sig_rows)} 与帧数 {len(labels)} 不一致")
        csv_ref = {}
        for i, label in enumerate(labels):
            row = sig_rows[i]
            csv_ref[label] = {
                target: str(row[src]) for src, target in CSV_FIELD_MAP.items() if src in row
            }

    rec_ref: dict[str, dict[str, str]] = {}
    rec_ref["open_h75"] = {str(k): str(v) for k, v in tiers["open_init"].items()}
    for i in range(len(tiers.get("rounds", []))):
        rec_ref[f"closed_h75_r{i}"] = {
            str(k): str(v) for k, v in tiers["rounds"][i]["metrics"].items()
        }

    diffs = _diff_rows(metrics, labels, csv_ref, rec_ref)

    # 均值（仅 ABBA 帧，与采集口径一致）
    order = list(tiers["abba_order"])
    abba_labels = labels[10:]
    if len(order) != len(abba_labels):
        raise ValueError("abba_order 与 abba 帧数不一致")
    means: dict[str, dict[str, float]] = {"a": {}, "b": {}}
    for letter in ("A", "B"):
        ids = [i for i, x in enumerate(order) if x == letter]
        picked = [metrics[abba_labels[i]] for i in ids]
        for fld in MEANS_FIELDS:
            means[letter.lower()][fld] = float(np.mean([r[fld] for r in picked]))

    cv_a = means["a"]["core_cv_bgsub"]
    cv_b = means["b"]["core_cv_bgsub"]
    cv_drop = (cv_a - cv_b) / cv_a if cv_a > 1e-9 else 0.0

    b_labels = [abba_labels[i] for i, x in enumerate(order) if x == "B"]
    shaping_gate = all(passes_frozen[l] for l in b_labels) and not any(
        full_saturated[l] for l in labels
    )
    uniformity_gate = cv_drop >= CV_DROP_MIN
    record_gates = {
        "shaping_gate": bool(tiers["shaping_gate"]),
        "uniformity_gate": bool(tiers["uniformity_gate"]),
        "tier_pass": bool(tiers["tier_pass"]),
        "zero_saturated": bool(tiers.get("zero_saturated", False)),
        "abba_saturated": tiers.get("abba_saturated"),
        "cv_drop_ratio": float(tiers.get("cv_drop_ratio", float("nan"))),
    }

    # 历史 8 轮独立筛选与选轮
    round_rows: list[dict[str, float | int]] = []
    for i in range(8):
        mrow = metrics[f"closed_h75_r{i}"]
        round_rows.append(
            {
                "round": i,
                "saturated_px": int(mrow["saturated_px"]),
                "core_mean_bgsub": mrow["core_mean_bgsub"],
                "box_excess": mrow["box_excess"],
                "roi_snr": mrow["roi_snr"],
                "target_pearson_roi": mrow["target_pearson_roi"],
                "core_cv_bgsub": mrow["core_cv_bgsub"],
                "ee_window": mrow["ee_window"],
                "composite_score": mrow["composite_score"],
            }
        )

    from light_retention_logic import dual_bound_count, select_round

    m0 = metrics["open_h75"]["core_mean_bgsub"]
    q0 = metrics["open_h75"]["box_excess"]
    per_rho: dict[float, dict[str, Any]] = {}
    verdicts_by_rho: dict[float, list[str]] = {}
    for rho in rho_sweep:
        selected, candidates = select_round(
            round_rows, m0=m0, q0=q0, rho=rho, snr_gate=SNR_GATE
        )
        per_rho[float(rho)] = {
            "m0": m0,
            "q0": q0,
            "dual_bound_count": dual_bound_count(round_rows, m0=m0, q0=q0, rho=rho),
            "candidates": candidates,
            "selected": [[int(r), float(s)] for r, s in selected],
        }
        verdicts_by_rho[float(rho)] = _replay_verdicts(round_rows, m0, q0, rho)
        per_rho[float(rho)]["verdicts"] = verdicts_by_rho[float(rho)]

    sc = [r["composite_score"] for r in round_rows]
    idx_best = int(np.argmax(sc))
    best_round = {
        "round": idx_best,
        "composite": round(float(sc[idx_best]), 6),
        "core_mean": round(round_rows[idx_best]["core_mean_bgsub"], 6),
        "box_excess": round(round_rows[idx_best]["box_excess"], 2),
        "roi_snr": round(round_rows[idx_best]["roi_snr"], 6),
        "core_cv": round(round_rows[idx_best]["core_cv_bgsub"], 6),
        "pearson": round(round_rows[idx_best]["target_pearson_roi"], 6),
        "ee": round(round_rows[idx_best]["ee_window"], 6),
        "matches_closed_best": False,
    }
    closed_best = tiers.get("closed_best") or {}
    if closed_best:
        best_row = metrics[f"closed_h75_r{idx_best}"]
        matched = all(
            abs(best_row.get(f, float("nan")) - float(closed_best[f]))
            <= TOLERANCES.get(f, DEFAULT_TOL)
            for f in FROZEN_FIELDS
            if f in closed_best and best_row.get(f) is not None
        )
        best_round["matches_closed_best"] = bool(matched)

    # 最大逐字段差异
    max_abs: dict[str, float] = {}
    for row in diffs:
        fld = str(row["field"])
        max_abs[fld] = max(max_abs.get(fld, 0.0), abs(float(row["diff"])))
    rec_means = {"a": tiers["open_mean"], "b": tiers["closed_mean"]}
    for letter in ("a", "b"):
        for fld in MEANS_FIELDS:
            if fld in rec_means[letter]:
                diff = abs(means[letter][fld] - float(rec_means[letter][fld]))
                max_abs[f"mean_{fld}"] = max(max_abs.get(f"mean_{fld}", 0.0), diff)
    cv_diff = abs(cv_drop - float(tiers.get("cv_drop_ratio", float("nan"))))
    max_abs["cv_drop_ratio"] = cv_diff

    diagnostics_rows = _build_diagnostics(
        labels, metrics, passes_frozen, full_saturated, m0, q0, rho_sweep, verdicts_by_rho
    )

    return ReplayResult(
        labels=labels,
        roles={l: _role_of(l) for l in labels},
        metrics=metrics,
        passes_frozen=passes_frozen,
        full_saturated=full_saturated,
        diffs=diffs,
        means=means,
        gates={
            "shaping_gate": shaping_gate,
            "uniformity_gate": uniformity_gate,
            "cv_drop": cv_drop,
            "record": record_gates,
            "b_labels": b_labels,
        },
        per_rho=per_rho,
        best_round=best_round,
        max_abs=max_abs,
        record_head=str(rec.get("git_head", "")),
        diagnostics_rows=diagnostics_rows,
    )


def _replay_verdicts(
    round_rows: list[dict[str, float | int]],
    m0: float,
    q0: float,
    rho: float,
) -> list[str]:
    """按保光量验收规则顺序回放历史 8 轮；回退后缺新相位帧即标记不可观测。"""
    from light_retention_logic import LightRetentionRollback

    sm = LightRetentionRollback(rho=rho, m0=m0, q0=q0, snr_gate=SNR_GATE)
    verdicts: list[str] = []
    for row in round_rows:
        if sm.propose() is not None:
            break
        v = sm.trial(
            observable=True,
            saturated=bool(int(row["saturated_px"]) > 0),
            m=float(row["core_mean_bgsub"]),
            q=float(row["box_excess"]),
            snr=float(row["roi_snr"]),
        )
        code = _VERDICT_CODE.get(v.decision, v.decision)
        if code == "rej" and v.reason != "rejected":
            code = "stop"  # 连续三次失败或预算耗尽
        verdicts.append(code)
        if code == "hard":
            break
        if code == "rej":
            sm.trial(observable=False)  # 回退重解无新相位实测帧 → 轨迹不可观测
            verdicts.append("unobs")
            break
        if code == "stop":
            break
    return verdicts


def _build_diagnostics(
    labels: list[str],
    metrics: dict[str, dict[str, float]],
    passes_frozen: dict[str, bool],
    full_saturated: dict[str, bool],
    m0: float,
    q0: float,
    rho_sweep: tuple[float, ...],
    verdicts_by_rho: dict[float, list[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in labels:
        row = metrics[label]
        role = _role_of(label)
        m_ratio = row["core_mean_bgsub"] / m0 if m0 > 0 else float("nan")
        q_ratio = row["box_excess"] / q0 if q0 > 0 else float("nan")
        h_diag = min(1.0, m_ratio, q_ratio) if role != "align" else float("nan")
        snr_ok = row["roi_snr"] >= SNR_GATE
        d: dict[str, Any] = {
            "label": label,
            "role": role,
            "m_ratio": round(m_ratio, 4),
            "q_ratio": round(q_ratio, 4),
            "h_diag": (
                round(h_diag, 4)
                if isinstance(h_diag, float) and not np.isnan(h_diag)
                else h_diag
            ),
            "snr_ok": snr_ok,
            "passes_frozen_gate": passes_frozen[label],
            "full_saturated": full_saturated[label],
        }
        for rho in rho_sweep:
            tag = int(round(rho * 100))
            if role == "closed_round":
                gate = row["saturated_px"] == 0 and snr_ok and m_ratio >= rho and q_ratio >= rho
                d[f"gate{tag:03d}"] = bool(gate)
            else:
                d[f"gate{tag:03d}"] = "na"
            d[f"verdict{tag:03d}"] = _verdict_for(label, role, verdicts_by_rho[float(rho)])
        d["notes"] = _note_for(label, role, passes_frozen)
        rows.append(d)
    return rows


def _verdict_for(label: str, role: str, verdicts: list[str]) -> str:
    if role != "closed_round":
        return "na"
    idx = int(label.rsplit("_", 1)[-1][1:])  # closed_h75_rN → N
    if idx < len(verdicts):
        return verdicts[idx]
    return "unreached"  # 轨迹在前一处不可观测，后续轮次不可达


def _note_for(label: str, role: str, passes_frozen: dict[str, bool]) -> str:
    if role == "align":
        return "对准帧，按同一模板显示指标，不参与判定"
    if role == "open_baseline":
        return "开环初值，保留率分母，不参与闭环判定"
    if role == "closed_round":
        return "历史闭环试探帧；仅第0轮与新增规则同参数（同为从开环初值的一次标准试探），后续轮参数不同"
    if role == "abba_open":
        return "开环复测，仅参与均匀度门均值"
    if role == "abba_closed":
        return (
            "闭环复测帧，须逐帧零饱和且Pearson≥0.75、CV≤0.35、EE≥0.35、SNR≥10"
            if not passes_frozen[label]
            else "闭环复测帧，逐帧达标"
        )
    return label


def _consistency_ok(result: ReplayResult) -> bool:
    for fld, diff in result.max_abs.items():
        if fld in TOLERANCES:
            tol = TOLERANCES[fld]
        else:
            tol = MEAN_TOL if fld.startswith("mean_") else DEFAULT_TOL
        if diff > tol:
            return False
    return True


def write_outputs(
    result: ReplayResult,
    out_dir: Path | str,
    history_dir: Path | str,
    signals_csv: Path | str | None,
) -> dict[str, Any]:
    """写 artifacts：CSV ×3 + JSON 汇总。返回汇总 dict（含一致性结论）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "replay_metrics.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "label",
                "role",
                *FROZEN_FIELDS,
                "composite_score",
                "passes_frozen_gate",
                "full_saturated",
            ]
        )
        for label in result.labels:
            row = result.metrics[label]
            writer.writerow(
                [
                    label,
                    result.roles[label],
                    *[str(_round4(row[f])) for f in FROZEN_FIELDS],
                    str(round(row["composite_score"], 4)),
                    str(result.passes_frozen[label]),
                    str(result.full_saturated[label]),
                ]
            )

    with (out / "replay_diffs.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=["label", "field", "ref_source", "ref", "value", "diff"]
        )
        writer.writeheader()
        writer.writerows(result.diffs)  # type: ignore[arg-type]

    with (out / "replay_diagnostics.csv").open("w", encoding="utf-8", newline="") as fp:
        rows = result.diagnostics_rows
        if rows:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)  # type: ignore[arg-type]

    ok = _consistency_ok(result)
    summary: dict[str, Any] = {
        "history": str(Path(history_dir)),
        "signals": str(Path(signals_csv)) if signals_csv else None,
        "record_git_head": result.record_head,
        "consistency_ok": ok,
        "max_abs_diff": {k: round(v, 6) for k, v in sorted(result.max_abs.items())},
        "means": {
            letter: {k: round(v, 4) for k, v in result.means[letter].items()}
            for letter in ("a", "b")
        },
        "gates": {
            "shaping_gate": result.gates["shaping_gate"],
            "uniformity_gate": result.gates["uniformity_gate"],
            "cv_drop": round(result.gates["cv_drop"], 6),
            "record": {
                k: v for k, v in result.gates["record"].items() if k != "abba_saturated"
            },
        },
        "best_round_by_composite": result.best_round,
        "per_rho": {
            str(rho): {
                "dual_bound_count": v["dual_bound_count"],
                "candidates": v["candidates"],
                "selected": v["selected"],
                "verdicts": v["verdicts"],
            }
            for rho, v in sorted(result.per_rho.items())
        },
        "trajectory_note": (
            "历史轨迹在原验收规则下采集；按保光量规则回放时第0轮即被拒收"
            "（SNR<10且/或M/Q保留门未过），回退重解无新相位实测帧，此后轨迹不可观测；"
            "不得把下一历史帧当作新试探"
        ),
    }
    (out / "selection_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:]) if argv is None else list(argv)
    opts: dict[str, str] = {}
    i = 0
    while i < len(args):
        if args[i].startswith("--") and i + 1 < len(args):
            opts[args[i][2:]] = args[i + 1]
            i += 2
        else:
            i += 1
    history = Path(opts.get("history", str(HISTORY_DEFAULT)))
    signals = Path(opts.get("signals", str(SIGNALS_DEFAULT)))
    out = Path(opts.get("out", str(OUT_DIR)))
    result = run_replay(history, signals)
    summary = write_outputs(result, out, history, signals)
    logger.info("一致性={} 最大差异={}", summary["consistency_ok"], summary["max_abs_diff"])
    logger.info(
        "成形门={} 均匀度门={} cv_drop={}",
        summary["gates"]["shaping_gate"],
        summary["gates"]["uniformity_gate"],
        summary["gates"]["cv_drop"],
    )
    logger.info(
        "原分最优轮 r{} composite={}", result.best_round["round"], result.best_round["composite"]
    )
    for rho, v in sorted(result.per_rho.items()):
        logger.info(
            "ρ={} 双下界={} 候选={} 选中={} 回放判定={}",
            rho,
            v["dual_bound_count"],
            v["candidates"],
            v["selected"],
            v["verdicts"],
        )
    logger.info("输出写入 {}", out)
    return 0 if summary["consistency_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
