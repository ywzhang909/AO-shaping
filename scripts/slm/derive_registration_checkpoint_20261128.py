"""从已有检查点派生「带配准偏移」的检查点（离线，不占设备）。

为什么需要这一步
----------------
``FrozenDefocusForward`` 的预测是 CCD 像素坐标下的场，而实测帧与它之间存在整体平移。
2026-11-28 首轮闭环实测的 9 组 phase/frame 在 1 px 网格、span 12 上拟合出
``registration_shift_ccd_px = (dy, dx) = (6.6, -2.0)`` px，对齐后模型-实测平均
Pearson corr 由 0.3469 升到 0.9233。该偏移是 ``FrozenDefocusParameters`` 的字段，
所以口径靠**换检查点**传递，不在命令行加旋钮（契约 §10.7）。

本脚本只做两件事：复制上游 ``frozen_parameters.json``、写入偏移与 ``provenance``。
它不重新拟合光学参数。

用法::

    python scripts/slm/derive_registration_checkpoint_20261128.py            # 默认值，幂等
    python scripts/slm/derive_registration_checkpoint_20261128.py --dry-run  # 只打印
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = "data/debug/closed_loop_timing_20261128_cuda/promoted_0016"
DEFAULT_TARGET = "data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128"
DEFAULT_SHIFT = (6.6, -2.0)
DEFAULT_FIT = "data/debug/continuous_shaping_20261128/session_20261128_101201"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="上游检查点目录")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="派生检查点目录")
    parser.add_argument(
        "--shift",
        type=float,
        nargs=2,
        default=list(DEFAULT_SHIFT),
        metavar=("DY", "DX"),
        help="配准偏移（CCD px，(dy, dx)；正 dy 向下）",
    )
    parser.add_argument("--fitted-from", default=DEFAULT_FIT, help="拟合所用会话目录")
    parser.add_argument(
        "--method",
        default=(
            "probe_registration_fit_fine.py: maximise mean Pearson corr of predicted "
            "vs measured field on a 1 px grid"
        ),
    )
    parser.add_argument(
        "--result",
        default=None,
        help="拟合结果 JSON（写入 provenance.result）；缺省为 2026-11-28 的实测值",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印将写入的字段")
    return parser


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = resolve(args.source)
    target = resolve(args.target)
    source_json = source / "frozen_parameters.json"
    if not source_json.is_file():
        print(f"上游检查点缺少 frozen_parameters.json：{source_json}", file=sys.stderr)
        return 2

    payload = json.loads(source_json.read_text(encoding="utf-8"))
    payload["registration_shift_ccd_px"] = [float(v) for v in args.shift]
    result = (
        json.loads(args.result)
        if args.result is not None
        else {
            "mean_corr_no_shift_1px": 0.3469,
            "mean_corr_shifted_1px": 0.9233,
            "mean_corr_no_shift_5x5": 0.5568,
            "mean_corr_shifted_5x5": 0.8737,
        }
    )
    payload["provenance"] = {
        "source_checkpoint": Path(args.source).as_posix(),
        "fitted_utc": "2026-11-28",
        "fitted_from": Path(args.fitted_from).as_posix(),
        "method": str(args.method),
        "result": result,
        "note": (
            "registration_shift_ccd_px is (dy, dx) = displacement of predicted content "
            "on the detector, per defocus_forward_core.registration_sample_grid"
        ),
    }

    if args.dry_run:
        print(json.dumps({"target": str(target), "registration_shift_ccd_px": args.shift,
                          "provenance": payload["provenance"]}, ensure_ascii=False, indent=2))
        return 0

    target.mkdir(parents=True, exist_ok=True)
    (target / "frozen_parameters.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 读回校验：派生检查点必须能被运行脚本同一入口读出来，且偏移逐位一致。
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        load_frozen_parameters,
    )

    params = load_frozen_parameters(target)
    shift = params.registration_shift_ccd_px
    print(f"派生检查点：{target}")
    print(f"registration_shift_ccd_px = {shift}")
    if shift is None or any(abs(a - b) > 1e-12 for a, b in zip(shift, args.shift, strict=True)):
        print("读回值与写入值不一致", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())