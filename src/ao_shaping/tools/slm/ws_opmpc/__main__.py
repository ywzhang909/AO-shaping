"""WS-OPMPC 无界面命令行工具入口（``python -m ao_shaping.tools.slm.ws_opmpc``）。

默认 ``--simulate`` 零硬件依赖运行离线多形状动态切换验证；
仅在显式传入 ``--execute`` 且提供有效 Stage 1 标定 ``record.json`` 时才接触真实硬件。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import click

from ao_shaping.tools.slm.ws_opmpc.bench import RealWSOPMPCBench, SimulatedWSOPMPCBench
from ao_shaping.tools.slm.ws_opmpc.session import (
    DynamicShapingEvent,
    WSOPMPCConfig,
    WSOPMPCSession,
)
from ao_shaping.utils.image.offaxis_roi import SHAPES, TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import (
    Stage1Calibration,
    find_latest_stage1_record,
)


@click.command()
@click.option(
    "--execute",
    is_flag=True,
    default=False,
    help="操作真实硬件（默认关闭，使用离线仿真台架）",
)
@click.option(
    "--stage1-record",
    type=click.Path(path_type=Path),
    default=None,
    help="Stage 1 标定 record.json 路径（真实模式必填或自动定位最新）",
)
@click.option(
    "--shapes",
    type=str,
    default="square,circle,star,ring",
    help=f"逗号分隔的动态切换目标形状序列，可选: {','.join(SHAPES)}",
)
@click.option("--half-size", type=float, default=75.0, help="目标半宽/半高 (ROI px)")
@click.option("--slm-number", type=int, default=1, help="Santec SLM 编号")
@click.option("--cam-id", type=int, default=0, help="Daheng 相机编号")
@click.option("--post-acquire-delay-s", type=int, default=0, help="获锁后额外冷却秒数")
@click.option("--settle-s", type=float, default=0.12, help="SLM 稳定等待时间 (s)")
@click.option("--discard-frames", type=int, default=1, help="稳定后丢弃帧数")
@click.option("--max-rounds", type=int, default=6, help="单目标最大闭环轮数")
@click.option("--device", type=str, default=None, help="计算设备 (cuda / cpu)")
@click.option("--sim-write-s", type=float, default=0.0, help="仿真模式模拟 SLM USB 写入耗时 (s)")
def main(
    execute: bool,
    stage1_record: Path | None,
    shapes: str,
    half_size: float,
    slm_number: int,
    cam_id: int,
    post_acquire_delay_s: int,
    settle_s: float,
    discard_frames: int,
    max_rounds: int,
    device: str | None,
    sim_write_s: float,
) -> None:
    """运行 WS-OPMPC 多形状动态闭环序列（支持无界面仿真基准与实机脚本复用）。"""
    shape_list = [s.strip() for s in shapes.split(",") if s.strip()]
    if not shape_list:
        raise click.BadParameter("至少指定一个有效形状", param_hint="--shapes")
    specs = [TargetSpec(shape=s, half_w_px=half_size, half_h_px=half_size) for s in shape_list]

    if execute:
        rec = stage1_record if stage1_record is not None else find_latest_stage1_record()
        if rec is None or not rec.is_file():
            raise click.ClickException("真实模式需要有效的 Stage 1 record.json，请通过 --stage1-record 指定。")
        cal = Stage1Calibration.from_record_file(rec)
        bench: Any = RealWSOPMPCBench(
            cal,
            slm_number=slm_number,
            cam_id=cam_id,
            post_acquire_delay_s=post_acquire_delay_s,
        )
    else:
        cal = (
            Stage1Calibration.from_record_file(stage1_record)
            if stage1_record is not None and stage1_record.is_file()
            else Stage1Calibration.default_simulated()
        )
        bench = SimulatedWSOPMPCBench(cal, device=device, simulated_slm_write_s=sim_write_s)

    cfg = WSOPMPCConfig(
        settle_s=settle_s if execute or sim_write_s > 0 else 0.0,
        min_settle_s=min(0.10, settle_s) if execute or sim_write_s > 0 else 0.0,
        discard_frames=discard_frames if execute else 0,
        max_rounds_per_target=max_rounds,
        hold_poll_interval_s=0.10,
    )

    idx = 0
    cur_rounds = 0
    t_cur = time.perf_counter()
    results: list[dict[str, Any]] = []
    session: WSOPMPCSession | None = None

    def _on_event(ev: DynamicShapingEvent) -> None:
        nonlocal idx, cur_rounds, t_cur
        assert session is not None
        if ev.kind in ("target_switched", "round") and ev.metrics is not None:
            cur_rounds += 1
            if ev.state == "holding":
                results.append(
                    {
                        "shape": ev.target.shape,
                        "rounds": cur_rounds,
                        "switch_s": round(time.perf_counter() - t_cur, 3),
                        "wall_ms": round(ev.wall_ms, 1),
                        "solve_ms": round(ev.solve_ms, 1),
                        "compose_ms": round(ev.compose_ms, 1),
                        "pearson": round(ev.metrics.target_pearson_roi, 4),
                        "core_cv": round(ev.metrics.core_cv_bgsub, 4),
                        "passed": ev.metrics.passes_gate(cfg.target_pearson_gate, cfg.target_cv_gate),
                    }
                )
                idx += 1
                if idx >= len(specs):
                    session.stop()
                else:
                    cur_rounds = 0
                    t_cur = time.perf_counter()
                    session.set_target(specs[idx])

    session = WSOPMPCSession(cal, bench, cfg, specs[0], on_event=_on_event, device=device)
    t_all = time.perf_counter()
    summary = session.run()
    payload = {
        "mode": "hardware" if execute else "simulated",
        "state": summary.get("state"),
        "total_wall_s": round(time.perf_counter() - t_all, 3),
        "targets": results,
    }
    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
