"""初相消融。默认只跑离线E1，实测按单元独立取锁。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "libs")]

from ao_shaping.tools.slm.init_ablation import run, scan_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--unit", choices=["E1", "E4", "E5"], default="E1")
    parser.add_argument(
        "--ccd-config",
        type=Path,
        help="同轮大恒CCD回读JSON，须含camera=daheng、verified=true、round_id、verified_at_utc、drive_id、ccd_serial、ccd_exposure_ms、ccd_gain_db",
    )
    args = parser.parse_args(argv)
    cfg = None
    if args.execute:
        if not args.ccd_config:
            parser.error(
                "真机必须提供已核实的同轮--ccd-config。固定增益，关闭自动曝光和自动增益，在载波和代表性整形相位上由低至高扫曝光，保留无饱和且信号充分档，逐项回读。禁用WFS曝光和积分增益。"
            )
        try:
            cfg = scan_config(args.ccd_config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.unit != "E1":
        parser.error("预演仅运行E1，E4/E5须实测")
    try:
        result = run(args.unit, cfg)
    except BlockingIOError as exc:
        logger.warning("等待设备 {}", exc)
        raise SystemExit(4) from exc
    logger.info("完成 {}", result)


if __name__ == "__main__":
    main()
