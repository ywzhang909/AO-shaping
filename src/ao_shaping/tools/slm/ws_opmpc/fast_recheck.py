"""在独立仿真台架上固定首轮和反馈相位做同曝光ABBA复测。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
from ao_shaping.tools.slm.ws_opmpc.session import WSOPMPCConfig
from ao_shaping.utils.image.offaxis_roi import TargetSpec, evaluate_mask_support
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


def confirm(
    shaper: OffAxisPhysicalShaper,
    target: TargetSpec | np.ndarray,
    panels: np.ndarray,
    row: dict[str, Any],
    output: Path,
    *,
    legacy: bool = False,
) -> dict[str, Any]:
    """只取首次反馈达标的固定相位，不按复测结果另选。"""
    cfg = WSOPMPCConfig()
    start = perf_counter()
    index = next(i for i, r in enumerate(row["rounds"]) if i and r["gate"])
    ctx = (
        shaper.prepare_target_context(target, shaper.roi_h, shaper.roi_w)
        if isinstance(target, TargetSpec)
        else shaper.prepare_mask_context(target)
    )
    bench = SimulatedWSOPMPCBench(
        shaper.calibration, device=str(shaper.device), seed=row["seed"] + 100000
    )
    frames = []
    events = []
    try:
        bench.open()
        exposure = bench.exposure_ms
        for i in (0, index, index, 0):
            panel = panels[i]
            phase_hash = sha256(panel).hexdigest()
            record = row["rounds"][i]
            if not legacy and (
                phase_hash != record["written_sha256"]
                or exposure != record["exposure_ms"]
                or record["target_version"] != ctx.target_version
            ):
                raise ValueError("复测相位、曝光或目标版本与原始记录不一致")
            frame = bench.push_and_grab(
                panel, settle_s=cfg.settle_s, discard_frames=cfg.discard_frames, n_avg=1
            )
            frames.append(frame)
            metrics, _, _ = shaper.evaluate_roi_gpu(frame, ctx, need_preview=False)
            support = (
                isinstance(target, TargetSpec)
                or evaluate_mask_support(target, frame, geometry=ctx.mask_geometry)[
                    "ok"
                ]
            )
            events.append(
                dict(
                    index=i,
                    phase_sha256=phase_hash,
                    exposure_ms=bench.exposure_ms,
                    gate=bool(
                        metrics.passes_gate()
                        and support
                        and exposure == bench.exposure_ms
                    ),
                    metrics=asdict(metrics),
                )
            )
            if metrics.saturated_px:
                break
    finally:
        bench.close()
    np.save(output, np.stack(frames))
    result = dict(
        name=row["name"],
        repeat=row["repeat"],
        source=row["raw"],
        raw=output.name,
        events=events,
        total_ms=(perf_counter() - start) * 1000,
        passed=False,
    )
    if len(events) == 4:
        cv = np.array([event["metrics"]["core_cv_bgsub"] for event in events])
        a, b = cv[[0, 3]], cv[[1, 2]]
        improvement = float(a.mean() - b.mean())
        # 两对重复帧的组内合并标准差，仅为仿真噪声估计。
        sigma = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
        feedback_ok = all(event["gate"] for event in events[1:3])
        ratio = improvement / a.mean() if a.mean() > 0 else 0.0
        noise_ok = improvement > 3 * sigma
        reasons = []
        if not feedback_ok:
            reasons.append("反馈帧未通过质量门")
        if ratio < 0.15:
            reasons.append("核心CV改善不足15%")
        if not noise_ok:
            reasons.append("核心CV改善未超过3sigma噪声")
        result.update(
            open_cv=float(a.mean()),
            feedback_cv=float(b.mean()),
            sigma=sigma,
            feedback_gate=feedback_ok,
            improvement_ratio=ratio,
            improvement_over_sigma=float(improvement / sigma) if sigma > 0 else None,
            reasons=reasons,
            passed=bool(feedback_ok and ratio >= 0.15 and noise_ok),
        )
    else:
        result["reasons"] = [f"复测帧不足4帧（{len(events)}）"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="只做旧相位诊断，原采集缺少版本、曝光及相位回读证据",
    )
    args = parser.parse_args()
    root = args.directory
    if args.legacy and not args.output:
        parser.error("旧数据只读，请指定独立输出目录")
    data = json.loads((root / "results.json").read_text("utf8"))
    source_path = data["calibration"]["source_path"]
    cal = (
        Stage1Calibration.default_simulated()
        if source_path == "<simulated>"
        else Stage1Calibration.from_record_file(source_path)
    )
    if json.loads(json.dumps(asdict(cal))) != data["calibration"]:
        raise ValueError("复测标定与基准记录不一致")
    shaper = OffAxisPhysicalShaper(cal, device=data["device"])
    dest = args.output or root / "confirmation"
    dest.mkdir(exist_ok=False)
    records = []
    for row in data["methods"]["fast"]["rows"]:
        if not row["block"]:
            continue
        name = row["name"]
        if row["status"] != "passed":
            records.append(
                dict(
                    name=name, repeat=row["repeat"], passed=False, reason=row["status"]
                )
            )
        else:
            spec = data.get("specs", {}).get(name)
            target = (
                TargetSpec(**spec)
                if spec
                else np.load(root / f"{name}.npy", allow_pickle=False)
            )
            with np.load(root / row["raw"], allow_pickle=False) as source:
                records.append(
                    confirm(
                        shaper,
                        target,
                        source["panels"],
                        row,
                        dest / f"{len(records)}.npy",
                        legacy=args.legacy,
                    )
                )
        (dest / "abba.json").write_text(
            json.dumps(
                dict(
                    mode="simulation",
                    hardware_accepted=False,
                    source=str(root),
                    legacy_unverified=args.legacy,
                    rows=records,
                ),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
    print(f"ABBA {sum(r['passed'] for r in records)}/{len(records)}")
    return 0 if records and all(r["passed"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
