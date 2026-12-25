"""离轴光瞳门控闭环整形的尺寸离线扫档脚本（纯仿真，不触设备）。

扫档维度：
- 配置档位：(roi_size, eval_size, ctrl_grid, fft_size, patch_slm_px, psf_sigma_px)；
- 目标尺寸：half_w_px = half_h_px = half（方形目标），并记录该档 ROI 的几何余量。

每个（档位, half）组合单独创建一个会话，只跑一个目标；目标进入终态
（``passes_gate`` 达标，或达到 ``max_rounds_per_target`` 轮数上限转入 holding）时
在 ``on_event`` 中调用 ``session.stop()``，每个目标只统计一次终态指标。
单档与总时长均有显式上限，超时也会停止会话并保留已记录结果；每完成一行即增量
写盘，并逐事件打印进度，保证中途失败仍能留下部分结果。

注意：``WSOPMPCSession.run()`` 在目标进入 ``holding`` 后仍会按 ``hold_poll_interval_s``
轮询监测，并把保持轮计入目标轮数；达到 ``max_rounds_per_target`` 后自动停止。本脚本
仍在首次 holding 事件即调用 ``session.stop()``，以便尽快进入下一个组合。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
from ao_shaping.tools.slm.ws_opmpc.session import (
    DynamicShapingEvent,
    WSOPMPCConfig,
    WSOPMPCSession,
)
from ao_shaping.utils.image.offaxis_roi import TargetSpec, max_target_half_px
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

RECORD_PATH = Path("data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json")
OUT_DIR = Path("data/debug/offaxis_size_20261224")
OUT_JSON = OUT_DIR / "offaxis_size_sweep_20261224.json"

DEFAULTS = {
    "ctrl_grid": 256,
    "fft_size": 512,
    "patch_slm_px": 992,
    "psf_sigma_px": 1.5,
}


@dataclass(frozen=True)
class Tier:
    label: str
    roi_size: tuple[int, int]
    eval_size: tuple[int, int]
    ctrl_grid: int = DEFAULTS["ctrl_grid"]
    fft_size: int = DEFAULTS["fft_size"]
    patch_slm_px: int = DEFAULTS["patch_slm_px"]
    psf_sigma_px: float = DEFAULTS["psf_sigma_px"]
    halves: tuple[float, ...] = (75.0,)


def _tiers() -> list[Tier]:
    return [
        Tier("默认 512/128/992", (512, 512), (128, 128), halves=(45.0, 75.0, 100.0, 120.0, 160.0)),
        Tier("ROI640/eval160/992", (640, 640), (160, 160), halves=(75.0, 120.0, 160.0, 220.0)),
        Tier("ROI768/eval192/992", (768, 768), (192, 192), halves=(75.0, 160.0, 240.0, 320.0)),
        Tier("ROI384/eval96/992", (384, 384), (96, 96), halves=(45.0, 75.0, 120.0)),
        Tier("512/eval96/992", (512, 512), (96, 96), halves=(75.0, 120.0)),
        Tier("512/eval160/992", (512, 512), (160, 160), halves=(75.0,)),
        Tier("512/eval128/patch768", (512, 512), (128, 128), patch_slm_px=768, halves=(75.0,)),
        Tier("512/eval128/patch1216", (512, 512), (128, 128), patch_slm_px=1216, halves=(75.0,)),
    ]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _run_row(
    cal: Stage1Calibration,
    tier: Tier,
    half: float,
    *,
    device: str,
    budget_s: float,
    shape: str = "square",
) -> dict[str, Any]:
    bench = SimulatedWSOPMPCBench(
        cal,
        device=device,
        seed=20261224,
        roi_size=tier.roi_size,
        eval_size=tier.eval_size,
        ctrl_grid=tier.ctrl_grid,
        fft_size=tier.fft_size,
        patch_slm_px=tier.patch_slm_px,
        psf_sigma_px=tier.psf_sigma_px,
    )
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        converge_n_avg=1,
        hold_n_avg=1,
        init_steps=6,
        refine_steps=3,
        max_rounds_per_target=4,
        auto_tune_exposure=False,
        use_cuda_graph=False,
        hold_poll_interval_s=0.02,
        roi_size=tier.roi_size,
        eval_size=tier.eval_size,
        ctrl_grid=tier.ctrl_grid,
        fft_size=tier.fft_size,
        patch_size=tier.patch_slm_px,
        psf_sigma_px=tier.psf_sigma_px,
    )
    spec = TargetSpec(shape=shape, half_w_px=half, half_h_px=half)
    holder: dict[str, Any] = {
        "session": None,
        "final": None,
        "last_metrics": None,
        "rounds": 0,
        "timed_out": False,
        "reason": "",
    }

    def _on_event(ev: DynamicShapingEvent) -> None:
        session = holder["session"]
        if session is None:
            return
        m = ev.metrics
        if m is not None and ev.kind in ("target_switched", "round"):
            holder["last_metrics"] = m
            holder["rounds"] = max(holder["rounds"], int(ev.round_index))
            print(
                f"  [{tier.label} half={half:g} {shape}] {ev.kind}/{ev.state} "
                f"round={ev.round_index} P={m.target_pearson_roi:.3f} "
                f"CV={m.core_cv_bgsub:.3f} EE={m.ee_window:.3f} peak={m.peak:.0f} "
                f"SNR={m.roi_snr:.1f}",
                flush=True,
            )
        if ev.state == "holding" and holder["final"] is None and m is not None:
            holder["final"] = {
                "metrics": m,
                "rounds": int(ev.round_index),
                "passed": bool(m.passes_gate(cfg.target_pearson_gate, cfg.target_cv_gate)),
                "terminal": "holding",
            }
            session.stop()

    timer: threading.Timer | None = None
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    error: str | None = None
    try:
        session = WSOPMPCSession(cal, bench, cfg, spec, on_event=_on_event, device=device)
        holder["session"] = session

        def _timeout() -> None:
            holder["timed_out"] = True
            holder["reason"] = f"单档超过 {budget_s:.1f}s 上限，主动 stop()"
            session.stop()

        timer = threading.Timer(max(0.5, budget_s), _timeout)
        timer.daemon = True
        timer.start()
        try:
            summary = session.run()
        finally:
            timer.cancel()
    except Exception as exc:  # 记录失败并保留其余档位
        error = repr(exc)

    elapsed = time.perf_counter() - t0
    final = holder["final"]
    m = final["metrics"] if final is not None else holder["last_metrics"]
    max_half = float(max_target_half_px(tier.roi_size))
    row: dict[str, Any] = {
        "label": tier.label,
        "shape": shape,
        "half_px": float(half),
        "roi_size": list(tier.roi_size),
        "eval_size": list(tier.eval_size),
        "ctrl_grid": tier.ctrl_grid,
        "fft_size": tier.fft_size,
        "patch_slm_px": tier.patch_slm_px,
        "psf_sigma_px": tier.psf_sigma_px,
        "max_half_px": round(max_half, 3),
        "geometry_margin_px": round(max_half - float(half), 3),
        "rounds": int(final["rounds"]) if final else int(holder["rounds"]),
        "terminal": final["terminal"] if final else ("timeout" if holder["timed_out"] else "unknown"),
        "passed": bool(final["passed"]) if final else False,
        "timed_out": bool(holder["timed_out"]),
        "elapsed_s": round(elapsed, 3),
        "session_state": summary.get("state"),
        "error": error,
    }
    if m is not None:
        row.update(
            {
                "pearson": round(float(m.target_pearson_roi), 4),
                "cv": round(float(m.core_cv_bgsub), 4),
                "ee": round(float(m.ee_window), 4),
                "peak": round(float(m.peak), 2),
                "snr": round(float(m.roi_snr), 3),
                "saturated_px": int(m.saturated_px),
            }
        )
    else:
        row.update({"pearson": None, "cv": None, "ee": None, "peak": None, "snr": None})

    print(
        f"  => {tier.label} half={half:g}: P={row['pearson']} CV={row['cv']} "
        f"EE={row['ee']} peak={row['peak']} SNR={row['snr']} "
        f"margin={row['geometry_margin_px']} | passed={row['passed']} "
        f"terminal={row['terminal']} {row['elapsed_s']}s"
        + (f" ERROR={error}" if error else ""),
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="离轴 WS-OPMPC 尺寸离线扫档（纯仿真）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--total-budget-s", type=float, default=540.0)
    parser.add_argument("--per-case-budget-s", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] 请求 cuda 但不可用，回退 cpu 并降低扫档范围", flush=True)
        device = "cpu"

    tiers = _tiers()
    if device == "cpu":
        # CPU 下仅保留轻量档位，保证有限时间完成
        tiers = [
            Tier("默认 512/128/992", (512, 512), (128, 128), halves=(45.0, 75.0)),
            Tier("ROI640/eval160/992", (640, 640), (160, 160), halves=(75.0,)),
        ]

    cal = Stage1Calibration.from_record_file(RECORD_PATH)
    report: dict[str, Any] = {
        "record_path": str(RECORD_PATH),
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "total_budget_s": args.total_budget_s,
        "per_case_budget_s": args.per_case_budget_s,
        "calibration_roi_size": list(cal.roi_size),
        "calibration_roi_center": list(cal.roi_center),
        "defaults": dict(DEFAULTS),
        "rows": [],
        "recommended": None,
        "note": "纯仿真离线扫档，不涉及硬件设备；默认档位应与硬编码 512/128/992 行为逐位一致。",
    }
    _atomic_write_json(args.out, report)

    t_start = time.perf_counter()
    print(f"device={device} tiers={len(tiers)} total_budget={args.total_budget_s:.0f}s", flush=True)

    for tier in tiers:
        for half in tier.halves:
            remaining = args.total_budget_s - (time.perf_counter() - t_start)
            if remaining <= 2.0:
                row = {
                    "label": tier.label,
                    "shape": "square",
                    "half_px": float(half),
                    "roi_size": list(tier.roi_size),
                    "eval_size": list(tier.eval_size),
                    "ctrl_grid": tier.ctrl_grid,
                    "fft_size": tier.fft_size,
                    "patch_slm_px": tier.patch_slm_px,
                    "psf_sigma_px": tier.psf_sigma_px,
                    "max_half_px": round(float(max_target_half_px(tier.roi_size)), 3),
                    "geometry_margin_px": round(float(max_target_half_px(tier.roi_size)) - half, 3),
                    "skipped": True,
                    "reason": "总时长预算已用尽",
                }
                report["rows"].append(row)
                _atomic_write_json(args.out, report)
                print(f"  => {tier.label} half={half:g}: SKIPPED（总预算用尽）", flush=True)
                continue
            row = _run_row(
                cal,
                tier,
                half,
                device=device,
                budget_s=min(args.per_case_budget_s, max(1.0, remaining)),
            )
            report["rows"].append(row)
            _atomic_write_json(args.out, report)

    # 推荐档位：在未超时且无错误的整组档位中，优先默认 512/128/992；要求全部 half 达标。
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for row in report["rows"]:
        by_tier.setdefault(row["label"], []).append(row)

    def _tier_ok(rows: list[dict[str, Any]]) -> bool:
        return bool(rows) and all(
            not r.get("skipped") and not r.get("timed_out") and r.get("error") is None and r.get("passed")
            for r in rows
        )

    def _tier_ok_upto(rows: list[dict[str, Any]], half_limit: float) -> bool:
        considered = [r for r in rows if float(r.get("half_px", 0.0)) <= half_limit]
        return bool(considered) and all(
            not r.get("skipped") and not r.get("timed_out") and r.get("error") is None and r.get("passed")
            for r in considered
        )

    default_label = "默认 512/128/992"
    recommended_label = None
    recommend_reason = ""
    if _tier_ok_upto(by_tier.get(default_label, []), 120.0):
        recommended_label = default_label
        recommend_reason = "默认档位在 half<=120 全部通过门控，保持默认 512/128/992 即可，无需改动尺寸。"
    else:
        for tier in tiers:
            rows = by_tier.get(tier.label, [])
            if _tier_ok(rows):
                recommended_label = tier.label
                recommend_reason = "默认档位未在全档 half 通过门控，推荐首个全档通过的非默认档位。"
                break
    if recommended_label is None:
        # 没有全达标档位时，取平均 pearson 最高且无错误的档位
        scored = []
        for tier in tiers:
            rows = [r for r in by_tier.get(tier.label, []) if r.get("pearson") is not None]
            if rows:
                scored.append((sum(r["pearson"] for r in rows) / len(rows), tier.label))
        if scored:
            recommended_label = max(scored)[1]
            recommend_reason = "没有全档通过的档位，取平均 Pearson 最高者。"
    failed_halves = [
        (r["label"], r["half_px"], r.get("pearson"), r.get("cv"), r.get("ee"), r.get("snr"))
        for r in report["rows"]
        if r.get("half_px") is not None and not r.get("skipped") and not r.get("passed")
    ]
    report["recommended"] = recommended_label
    report["recommended_reason"] = recommend_reason
    report["failed_rows"] = failed_halves
    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 3)
    _atomic_write_json(args.out, report)

    print("\n=== 尺寸扫档摘要 ===", flush=True)
    header = (
        f"{'档位':<22} {'roi':<10} {'eval':<10} {'patch':<6} {'half':<6} "
        f"{'margin':<7} {'Pearson':<8} {'CV':<7} {'EE':<6} {'峰值':<8} {'SNR':<7} "
        f"{'通过':<5} {'终态':<8} {'耗时(s)':<8}"
    )
    print(header, flush=True)
    for row in report["rows"]:
        if row.get("skipped"):
            print(f"{row['label']:<22} SKIPPED: {row.get('reason')}", flush=True)
            continue
        p = f"{row['pearson']:.3f}" if row.get("pearson") is not None else "  -  "
        cv = f"{row['cv']:.3f}" if row.get("cv") is not None else "  -  "
        ee = f"{row['ee']:.3f}" if row.get("ee") is not None else "  -  "
        pk = f"{row['peak']:.0f}" if row.get("peak") is not None else "  -  "
        snr = f"{row['snr']:.1f}" if row.get("snr") is not None else "  -  "
        print(
            f"{row['label']:<22} {row['roi_size'][0]}x{row['roi_size'][1]:<6} "
            f"{row['eval_size'][0]}x{row['eval_size'][1]:<6} {row['patch_slm_px']:<6} "
            f"{row['half_px']:<6g} {row['geometry_margin_px']:<7.1f} "
            f"{p:<8} {cv:<7} {ee:<6} {pk:<8} {snr:<7} "
            f"{'是' if row.get('passed') else '否':<5} {row['terminal']:<8} {row['elapsed_s']:<8.3f}",
            flush=True,
        )
    print(f"\n推荐档位: {report['recommended']}", flush=True)
    print(f"总耗时: {report['total_elapsed_s']}s  完整结果: {args.out}", flush=True)


if __name__ == "__main__":
    main()
