"""MIL 数字孪生自检：真实 adapter + 真实 ``refine_phase`` + 真实 refit，假设备。

只替换 Bench（SLM/CCD 事务）：前向用**同一份冻结 transfer 检查点**把下发相位
合成成 CCD 帧，其余链路（会话数据集、门禁、接受/回滚、重拟合、晋级）与
``mil_transfer_rounds_20261130`` 逐字相同。

⚠ 这是**模型自洽仿真**，不是实测证据：它只能回答「闭环代码在模型描述的
世界里会不会在线实现/停滞」，不能替代任何实验结果；**不占用任何硬件**（不导入
设备工厂、不打开 SLM/CCD，``--execute`` 拿到的只是共享文件锁）。

用法
----
``python scripts/slm/mil_transfer_twin_bench_20261130.py \\
    --out <证据目录> --rounds 8 --device cuda``

证据布局与 ``mil_transfer_rounds_20261130`` 一致：
``<out>/rounds.jsonl``（每轮一行）、``<out>/session.json``（
plan/设备回读/政策/结论）、``<out>/session/``（会话数据集，可离线复算）。
无法识别的参数原样透传给 ``mil_transfer_rounds_20261130``（例如
``--shape``/``--side``/``--span``/``--step-lr``）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _entry in (str(SRC), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import numpy as np

from scripts.slm import mil_transfer_rounds_20261130 as mil

#: 默认检查点与开场标定数据集（相对仓库根，可用参数覆盖）。
DEFAULT_CHECKPOINT = str(
    ROOT / "data" / "slm_models" / "22030108" / "latest" / "frozen_parameters.json"
)
DEFAULT_SOURCE_DATASET = str(ROOT / "data" / "debug" / "closed_loop_timing_20261128_cuda")

#: 温度/几何：与 ``mil_transfer_rounds_20261130`` 的 pilot 口径一致。
CENTRE = (1224.56591796875, 1102.684814453125)
SPAN = 110
DEFAULT_EXPOSURE_MS = 0.2
FULL_SCALE = 4095.0
GRID_SIZE = 384


class TwinBench:
    """数字孪生设备：用冻结 transfer 前向把相位渲成 CCD 帧。

    曝光语义与真实相机一致：``set_exposure`` 只改标量并丢掉一帧过渡帧，
    ``capture`` 按 ``exposure_ms / <基准曝光>`` 线性缩放后 clip 到 12 bit
    （``full_scale=4095``）。基准曝光就是构造时给 ``FrozenDefocusForward``
    的曝光，所以初始 ``scale == 1``。
    """

    def __init__(
        self,
        checkpoint: str,
        device: str,
        *,
        exposure_ms: float = DEFAULT_EXPOSURE_MS,
        centre: tuple[float, float] = CENTRE,
        span: int = SPAN,
    ) -> None:
        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            FrozenDefocusForward,
            load_frozen_parameters,
        )

        self.device = str(device)
        self.xy = mil.analysis_grid(centre, span)
        params = load_frozen_parameters(checkpoint)
        self.forward = FrozenDefocusForward(params, self.xy, device=self.device)
        self.background = float(getattr(params, "background", 0.0) or 0.0)
        self.base_exposure_ms = float(exposure_ms)
        self.exposure_ms = float(exposure_ms)
        self._phase = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
        self._frame_id = 0
        self.ys = np.rint(self.xy[..., 1]).astype(int)
        self.xs = np.rint(self.xy[..., 0]).astype(int)
        self.height = int(self.ys.max()) + 20
        self.width = int(self.xs.max()) + 20

    def open(self) -> None:
        return None

    def describe(self) -> dict[str, object]:
        return {
            "name": "digital-twin",
            "note": "冻结 transfer 前向合成帧，非实测",
            "frame_shape": [self.height, self.width],
            "compute_device": self.device,
        }

    def apply_phase(self, phase: np.ndarray) -> str:
        self._phase = np.asarray(phase, dtype=np.float64)
        return "twin-slot"

    def set_exposure(self, exposure_ms: float) -> float:
        """孪生侧「改曝光」：只改标量，帧在 ``capture`` 里按比例缩放（线性响应）。"""
        self.exposure_ms = float(exposure_ms)
        self._frame_id += 1  # 对应真实设备丢掉的过渡帧
        print(f"[twin] set_exposure -> {self.exposure_ms:.3f} ms", flush=True)
        return self.exposure_ms

    def capture(self) -> object:
        from ao_shaping.gui.slm.closed_loop_shaping import CapturedFrame

        started = time.perf_counter()
        predicted = self.forward.predict(self._phase, exposure_ms=self.base_exposure_ms)
        field = predicted.detach().cpu().numpy()
        if field.ndim == 3:
            field = field[0]
        frame = np.full((self.height, self.width), self.background, dtype=np.float64)
        scale = self.exposure_ms / self.base_exposure_ms
        frame[self.ys, self.xs] = np.maximum(field, 0.0) * scale + self.background
        np.clip(frame, 0.0, FULL_SCALE, out=frame)
        self._frame_id += 1
        print(
            f"[twin] capture #{self._frame_id} field[min={field.min():.3f} "
            f"max={field.max():.3f}] {time.perf_counter() - started:.2f}s",
            flush=True,
        )
        return CapturedFrame(
            frame=frame,
            frame_id=self._frame_id,
            exposure_ms=self.exposure_ms,
            full_scale=FULL_SCALE,
            monotonic_ns=time.monotonic_ns(),
        )

    def close(self) -> None:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MIL 数字孪生自检（冻结 transfer 前向合成 CCD 帧）；模型自洽仿真，"
            "不占设备、不是实测证据。无法识别的参数透传给 mil_transfer_rounds_20261130。"
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--out", required=True, type=Path, help="证据目录（每场必须用新目录）")
    parser.add_argument("--rounds", type=int, default=8, help="闭环轮数（默认 8）")
    parser.add_argument("--device", default="cpu", help="torch 设备（cpu/cuda，默认 cpu）")
    parser.add_argument("--step-iters", type=int, default=4, help="候选相位梯度步数（默认 4）")
    parser.add_argument("--fit-iters", type=int, default=4, help="refit 迭代数（默认 4）")
    parser.add_argument(
        "--max-step-rad",
        type=float,
        default=None,
        help="候选单步相位上限（rad）；不给则沿用 mil 默认（0.35）",
    )
    parser.add_argument(
        "--phase-rms-cap",
        type=float,
        default=None,
        help="候选相位 RMS 上限（rad）；不给则沿用 mil 默认（0.2）",
    )
    parser.add_argument("--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS, help="基准曝光（默认 0.2 ms）")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="冻结 transfer 检查点")
    parser.add_argument("--source-dataset", default=DEFAULT_SOURCE_DATASET, help="开场标定数据集")
    return parser


def build_mil_argv(args: argparse.Namespace, extra: Sequence[str]) -> list[str]:
    """把本脚本参数翻译成 ``mil_transfer_rounds_20261130`` 的 argv。"""
    argv = [
        "--out",
        str(args.out),
        "--execute",
        "--wait-until-idle",
        "0",
        "--max-rounds",
        str(int(args.rounds)),
        "--checkpoint",
        str(args.checkpoint),
        "--source-dataset",
        str(args.source_dataset),
        "--compute-device",
        str(args.device),
        "--exposure-ms",
        str(float(args.exposure_ms)),
        "--step-iterations",
        str(int(args.step_iters)),
        "--fit-iterations",
        str(int(args.fit_iters)),
        "--log-level",
        "INFO",
    ]
    if args.max_step_rad is not None:
        argv.extend(["--max-step-rad", str(float(args.max_step_rad))])
    if args.phase_rms_cap is not None:
        argv.extend(["--phase-rms-cap", str(float(args.phase_rms_cap))])
    # 未识别的参数放最后：argparse 里后出现的 store 值覆盖先出现的，与原
    # TWIN_EXTRA_ARGS 的覆盖顺序一致。
    argv.extend(str(item) for item in extra)
    return argv


def twin_factory(args: argparse.Namespace) -> Callable[[], TwinBench]:
    def factory() -> TwinBench:
        return TwinBench(
            str(args.checkpoint),
            str(args.device),
            exposure_ms=float(args.exposure_ms),
        )

    return factory


def main(argv: Sequence[str] | None = None) -> int:
    args, extra = build_parser().parse_known_args(argv)
    started = time.perf_counter()
    code = mil.main(build_mil_argv(args, extra), bench_factory=twin_factory(args))
    print(f"[twin] exit={code} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    session_path = Path(args.out) / "session.json"
    if session_path.is_file():
        session = json.loads(session_path.read_text(encoding="utf-8"))
        print(
            json.dumps(
                {key: session.get(key) for key in ("state", "reason", "adapter")},
                ensure_ascii=False,
                indent=2,
            )
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
