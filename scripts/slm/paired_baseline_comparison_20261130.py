"""C0 配对对照重跑（P0-2）：ABBA 窗口在 MDE 下限 margin 下的离线复判。

只读已落盘的 ABBA 捕获（``A → B → B → A``），不重采集、不下发相位、不申请
``DeviceLock``。本脚本只输出判据结果，**禁止自动 accept**：采用与否由人裁定。

C0 口径
-------
- 基线变体与候选变体来自同一次设备会话、同一曝光、同一起点/预算/符号，采集
  顺序由 ``summary.json`` 的 ``sequence`` 记录为交错 ABBA。
- 判据用 ``paired_decision(metric="cv")``：CV 越低越好。
- 两条口径同时给出：
  * 复现口径 ``abs_tol=0.0``（历史判定，用于逐位核对旧结论）；
  * 门禁口径 ``abs_tol = max(MDE(1), MDE_COEFF·σ_window)``。σ_window 优先用
    窗内同相位多帧的组内合并标准差；本批每相位仅 1 帧，退化为已标定
    ``MEASURED_SCORE_FRAME_STD = 0.0458`` 的 ``MDE(1) = 0.1814`` 并标注 ``floor``。

输出
----
``c0_paired_baseline.json`` / ``c0_paired_baseline.md``：逐窗 CV、drift、
effect、margin 消耗 ``drift + margin``、``effect/(drift+margin)``、每个变体帧数 N、
达到当前 effect 所需每个变体帧数 ``N_req``（忽略漂移 / 含本窗漂移两版），以及
多窗 pooled 汇总（效应均值与窗间 SD）。

用法::

    python scripts/slm/paired_baseline_comparison_20261130.py \\
        --abba-run data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2 \\
        --out-dir report/shape_trials/c0_paired_baseline_20261130
    python scripts/slm/paired_baseline_comparison_20261130.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
for _entry in (str(ROOT), str(_SRC)):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

from ao_shaping.tools.slm.transfer.paired import (
    MDE_COEFF,
    MEASURED_SCORE_FRAME_STD,
    mde_min_margin,
    paired_decision,
)

SCHEMA = "c0_paired_baseline/summary/1"
DEFAULT_OUT = ROOT / "report/shape_trials/c0_paired_baseline_20261130"


def git_head() -> str:
    """当前 HEAD 短哈希；失败时返回 ``unknown``。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover - git 不在 PATH
        return "unknown"
    return out.stdout.strip()[:10] or "unknown"


def load_mask(path: Path | None) -> np.ndarray | None:
    """加载掩膜 npz；缺失时返回 ``None``。"""
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"mask not found: {path}")
    with np.load(path) as data:
        key = "mask" if "mask" in data.files else data.files[0]
        mask = np.asarray(data[key])
    return mask.astype(bool)


def frame_cvs(frame: np.ndarray, mask: np.ndarray | None) -> list[float]:
    """一帧或多帧的掩膜内 CV 列表（``raw_frames`` 每帧一个）。"""
    values = np.asarray(frame, dtype=np.float64)
    if values.ndim == 2:
        values = values[None, ...]
    cvs: list[float] = []
    for one in values:
        region = one[mask] if mask is not None else one.ravel()
        mean = float(region.mean())
        if not math.isfinite(mean) or mean <= 0.0:
            cvs.append(math.nan)
        else:
            cvs.append(float(region.std() / mean))
    return cvs


def load_stage_scores(capture: Path, mask: np.ndarray | None) -> list[float]:
    """读取一个捕获文件的所有帧 CV。"""
    with np.load(capture) as store:
        if "raw_frames" in store.files:
            frames = np.asarray(store["raw_frames"])
        elif "frame" in store.files:
            frames = np.asarray(store["frame"])
        else:  # pragma: no cover - 落盘契约之外
            raise KeyError(f"{capture.name}: no frame/raw_frames")
    cvs = frame_cvs(frames, mask)
    if not cvs or not all(math.isfinite(value) for value in cvs):
        raise ValueError(f"{capture.name}: nonfinite CV")
    return cvs


def pooled_sigma(cvs_per_phase: list[list[float]]) -> tuple[float | None, int]:
    """同相位多帧的组内合并标准差（dof = Σ(n_i-1)）；不足时返回 ``(None, 0)``。"""
    ss = 0.0
    dof = 0
    for cvs in cvs_per_phase:
        if len(cvs) < 2:
            continue
        arr = np.asarray(cvs, dtype=np.float64)
        ss += float(((arr - arr.mean()) ** 2).sum())
        dof += len(cvs) - 1
    if dof == 0:
        return None, 0
    return math.sqrt(ss / dof), dof


def frames_per_arm(cvs_per_phase: list[list[float]]) -> int:
    """每个变体帧数；ABBA 每个变体两个相位位，取每个相位位帧数的合计。"""
    if len(cvs_per_phase) != 4:
        return max((len(cvs) for cvs in cvs_per_phase), default=0)
    return len(cvs_per_phase[0]) + len(cvs_per_phase[3])


def required_frames(signal: float, sigma: float, coeff: float = MDE_COEFF) -> int | None:
    """把 MDE(N)=coeff·σ/√N 压到 ``signal`` 以下所需的每个变体帧数（向上取整）。"""
    if not math.isfinite(signal) or signal <= 0.0 or not math.isfinite(sigma) or sigma <= 0.0:
        return None
    return max(1, int(math.ceil((coeff * sigma / signal) ** 2)))


def window_report(run_dir: Path, margin_floor: float, metric: str = "cv") -> dict[str, Any]:
    """对一个 ABBA 会话目录做 C0 配对复判。"""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sequence = [str(label) for label in summary.get("sequence", [])]
    if sequence != ["A", "B", "B", "A"]:
        raise ValueError(f"{run_dir.name}: unexpected sequence {sequence}")
    stages = summary.get("stages", [])
    if len(stages) != 4:
        raise ValueError(f"{run_dir.name}: expected 4 stages, got {len(stages)}")

    mask_path = summary.get("mask_npz")
    mask = load_mask(ROOT / mask_path) if mask_path else None

    cvs_per_phase: list[list[float]] = []
    saturated: list[bool] = []
    for stage in stages:
        capture = run_dir / str(stage["frame_file"])
        cvs_per_phase.append(load_stage_scores(capture, mask))
        saturated.append(bool(stage.get("metrics", {}).get("saturated", False)))

    scores = [float(np.mean(cvs)) for cvs in cvs_per_phase]
    rows = [{"metrics": {"cv": score}} for score in scores]

    sigma_within, dof = pooled_sigma(cvs_per_phase)
    if sigma_within is None:
        sigma_used = MEASURED_SCORE_FRAME_STD
        sigma_source = "calibrated_floor"
    else:
        sigma_used = max(sigma_within, MEASURED_SCORE_FRAME_STD)
        sigma_source = "within_frames" if sigma_within >= MEASURED_SCORE_FRAME_STD else "within_frames_below_floor"

    margin_gate = max(margin_floor, MDE_COEFF * sigma_used)
    repro = paired_decision(*rows, metric=metric, abs_tol=0.0)
    gate = paired_decision(*rows, metric=metric, abs_tol=margin_gate)

    effect = repro["baseline"] - repro["candidate"]
    drift = repro["drift"]
    margin_cost = drift + margin_gate
    sigma_for_n = sigma_used
    return {
        "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "sequence": sequence,
        "exposure_ms_effective": summary.get("exposure_ms_effective"),
        "saturated_any": any(saturated),
        "saturated_by_stage": saturated,
        "cv_by_stage": scores,
        "frames_by_stage": [len(cvs) for cvs in cvs_per_phase],
        "frames_per_arm": frames_per_arm(cvs_per_phase),
        "sigma_window": sigma_within,
        "sigma_dof": dof,
        "sigma_used": sigma_used,
        "sigma_source": sigma_source,
        "margin_floor": margin_floor,
        "margin_gate": margin_gate,
        "baseline": repro["baseline"],
        "candidate": repro["candidate"],
        "effect": effect,
        "drift": drift,
        "margin_cost": margin_cost,
        "effect_over_cost": (effect / margin_cost) if margin_cost > 0 else None,
        "accepted_repro_margin0": repro["accepted"],
        "accepted_gate": gate["accepted"],
        "headroom": effect - margin_cost,
        "n_req_ignore_drift": required_frames(effect, sigma_for_n),
        "n_req_with_drift": required_frames(effect - drift, sigma_for_n),
    }


def pooled_summary(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """多窗汇总：效应均值与窗间 SD（窗数 <2 时 SD 为 ``None``）。"""
    effects = [float(w["effect"]) for w in windows]
    mean_effect = float(np.mean(effects)) if effects else None
    between = float(np.std(effects, ddof=1)) if len(effects) >= 2 else None
    return {
        "n_windows": len(windows),
        "mean_effect": mean_effect,
        "between_window_sd": between,
        "accepted_gate_count": sum(1 for w in windows if w["accepted_gate"]),
        "accepted_repro_count": sum(1 for w in windows if w["accepted_repro_margin0"]),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """渲染 Markdown 报告（数字全部来自同目录 JSON）。"""
    cfg = report["config"]
    pooled = report["summary"]
    lines = [
        "# C0 配对对照重跑（P0-2）：ABBA 窗口 × MDE margin",
        "",
        "## 摘要",
        "",
        f"- 窗数：**{pooled['n_windows']}**；门禁口径接受 **{pooled['accepted_gate_count']}"
        f"/{pooled['n_windows']}** 窗，复现口径（margin=0）接受 "
        f"**{pooled['accepted_repro_count']}/{pooled['n_windows']}** 窗。",
        f"- 门禁 margin：**{cfg['margin_floor']:.4f}**（`mde_min_margin()`，σ_frame="
        f"{MEASURED_SCORE_FRAME_STD}）；本批 σ_window 来源见逐窗表。",
        "- 判据：`paired_decision(metric=\"cv\")`，CV 越低越好；"
        "验收条件 `candidate < baseline − drift − margin`。",
        "- **禁止自动 accept**：本表只记录判据结果与所需帧数，不做采用决定。",
        "",
        "## 逐窗结果",
        "",
        "| 窗 | 每个变体帧数 N | baseline CV | candidate CV | effect | drift | margin | "
        "effect/(drift+margin) | 复现(margin=0) | 门禁 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for index, window in enumerate(report["windows"], start=1):
        ratio = window["effect_over_cost"]
        lines.append(
            "| {i} | {n} | {b:.5f} | {c:.5f} | {e:+.5f} | {d:.5f} | {m:.4f} | "
            "{r} | {repro} | {gate} |".format(
                i=index,
                n=window["frames_per_arm"],
                b=window["baseline"],
                c=window["candidate"],
                e=window["effect"],
                d=window["drift"],
                m=window["margin_gate"],
                r=("n/a" if ratio is None else f"{ratio:.3f}"),
                repro="接受" if window["accepted_repro_margin0"] else "拒绝",
                gate="接受" if window["accepted_gate"] else "拒绝",
            )
        )

    lines.extend(["", "## 噪声估计与边际成本", ""])
    for index, window in enumerate(report["windows"], start=1):
        sigma_window = window["sigma_window"]
        lines.append(
            f"### 窗 {index}：`{window['run_dir']}`"
        )
        lines.append("")
        lines.append(
            "- σ_window（同相位多帧组内 SD）："
            + ("不可估（每相位 1 帧）" if sigma_window is None else f"{sigma_window:.4f}（dof={window['sigma_dof']}）")
        )
        lines.append(
            f"- 采用 σ：{window['sigma_used']:.4f}（来源 `{window['sigma_source']}`）；"
            f"margin = {window['margin_gate']:.4f}"
        )
        lines.append(
            f"- margin 消耗（drift + margin）= {window['margin_cost']:.4f}；"
            f"effect = {window['effect']:+.4f}；headroom = {window['headroom']:+.4f}"
        )
        lines.append(
            f"- 达到本窗 effect 所需每个变体帧数：忽略漂移 **{window['n_req_ignore_drift']}**，"
            f"含本窗漂移 **{window['n_req_with_drift']}**（`MDE(N)=coeff·σ/√N`）"
        )
        lines.append(
            f"- 饱和：{'是' if window['saturated_any'] else '否'}；"
            f"曝光 {window['exposure_ms_effective']} ms；CV 逐级 {['%.5f' % v for v in window['cv_by_stage']]}"
        )
        lines.append("")

    lines.extend(
        [
            "## 边界",
            "",
            "- 本批每个相位位仅 1 帧，**窗内噪声不可从数据估计**：σ 退化为已标定 "
            f"σ_frame={MEASURED_SCORE_FRAME_STD}（2026-11-28 会话，3 帧 × 14 相位，dof=28）。",
            "- 窗间噪声（多轮）需要 ≥2 个独立 ABBA 窗；本次只有 "
            f"{pooled['n_windows']} 个窗，窗间 SD "
            + ("不可估。" if pooled["between_window_sd"] is None else f"= {pooled['between_window_sd']:.4f}。")
            ,
            "- 本脚本未占用 SLM/CCD/激光，未申请 `DeviceLock`；输入仅限已落盘捕获与掩膜。",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--abba-run",
        type=Path,
        nargs="+",
        help="一个或多个 ABBA 会话目录（各含 summary.json 与 captures/）",
    )
    parser.add_argument(
        "--margin-floor",
        type=float,
        default=mde_min_margin(),
        help="margin 下限（缺省 mde_min_margin() = 0.1814）",
    )
    parser.add_argument(
        "--metric",
        choices=["cv", "loss"],
        default="cv",
        help="配对判据 metric（缺省 cv）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="输出目录",
    )
    parser.add_argument("--self-test", action="store_true", help="运行合成自检")
    return parser


def _synthetic_window(a: tuple[float, float], b: tuple[float, float], margin: float) -> dict[str, Any]:
    """自检用：直接给出四个 CV，走与真实数据相同的判据路径。"""
    rows = [{"metrics": {"cv": value}} for value in (a[0], b[0], b[1], a[1])]
    repro = paired_decision(*rows, metric="cv", abs_tol=0.0)
    gate = paired_decision(*rows, metric="cv", abs_tol=margin)
    effect = repro["baseline"] - repro["candidate"]
    return {
        "baseline": repro["baseline"],
        "candidate": repro["candidate"],
        "effect": effect,
        "drift": repro["drift"],
        "margin_gate": margin,
        "margin_cost": repro["drift"] + margin,
        "accepted_repro_margin0": repro["accepted"],
        "accepted_gate": gate["accepted"],
        "n_req_ignore_drift": required_frames(effect, MEASURED_SCORE_FRAME_STD),
        "n_req_with_drift": required_frames(effect - repro["drift"], MEASURED_SCORE_FRAME_STD),
    }


def self_test() -> int:
    """合成自检：margin=0 接受、MDE 门禁拒绝、所需帧数单调。"""
    margin = mde_min_margin()
    if abs(margin - 0.1814) > 5e-4:
        raise AssertionError(f"unexpected MDE margin {margin}")
    window = _synthetic_window((2.00, 2.04), (1.80, 1.82), margin)
    if not window["accepted_repro_margin0"]:
        raise AssertionError("margin=0 should accept the synthetic improvement")
    if window["accepted_gate"]:
        raise AssertionError("MDE gate must reject a 0.21 effect vs 0.22 cost")
    if window["n_req_ignore_drift"] != 1 or window["n_req_with_drift"] != 2:
        raise AssertionError(
            f"unexpected N_req {window['n_req_ignore_drift']}/{window['n_req_with_drift']}"
        )
    # 效果为负时不得给出所需帧数
    worse = _synthetic_window((2.00, 2.04), (2.10, 2.12), margin)
    if worse["n_req_ignore_drift"] is not None:
        raise AssertionError("negative effect must not yield N_req")
    if required_frames(0.5, 0.0458) != 1:
        raise AssertionError("large effect should need one frame")
    if required_frames(0.1, 0.0458) != 4:
        raise AssertionError("N_req formula mismatch")
    print("self-test: all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.abba_run:
        raise SystemExit("必须指定 --abba-run")

    runs = [path.resolve() for path in args.abba_run]
    windows = [window_report(run, args.margin_floor, args.metric) for run in runs]

    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "config": {
            "margin_floor": args.margin_floor,
            "mde_coeff": MDE_COEFF,
            "sigma_frame_calibrated": MEASURED_SCORE_FRAME_STD,
            "metric": args.metric,
            "runs": [window["run_dir"] for window in windows],
        },
        "windows": windows,
        "summary": pooled_summary(windows),
        "device": {
            "used": False,
            "note": "纯离线；只读已落盘 npz 与掩膜，未申请 DeviceLock",
        },
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "c0_paired_baseline.json"
    md_path = out_dir / "c0_paired_baseline.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"写出 {json_path.relative_to(ROOT)} / {md_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
