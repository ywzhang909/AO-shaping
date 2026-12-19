"""蚊虫追踪通用图像算子的 CPU/GPU 端到端耗时基准。

仅生成合成数据，不访问相机或其他物理设备。默认在两种灰度尺寸上对各后端
预热一次，再测量 50 次；每次调用均包含必要的 NumPy/CuPy 往返传输。
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ao_shaping.utils.image import background_ops, backend, correlation_ops
from ao_shaping.utils.image import morph_ops, region_ops

OUTPUT_DIR = Path("data/debug/spot_ops_utils_20261219")
SHAPES = ((800, 1280), (1200, 1920))


def _timed(function: Callable[[], Any], repeats: int) -> dict[str, float]:
    """返回首次预热耗时及重复调用的均值、标准差，单位毫秒。"""
    start = time.perf_counter()
    function()
    first_ms = (time.perf_counter() - start) * 1000.0
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "warmup_ms": first_ms,
        "mean_ms": statistics.fmean(samples),
        "std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def _operations(shape: tuple[int, int]) -> list[tuple[str, Callable[[str], Any]]]:
    """构造同一输入上的显式后端调用，避免数据生成进入计时。"""
    height, width = shape
    rng = np.random.default_rng(20261219 + height)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    gray = image.astype(np.float32)
    stack = rng.integers(0, 256, (9, height, width), dtype=np.uint8)
    mask = image > 224
    moving = np.roll(gray, (-2, 3), axis=(0, 1))
    template = moving[32:-32, 32:-32]
    out_shape = (height // 2, width // 2)
    return [
        ("box_mean", lambda be: region_ops.box_mean(gray, 9, backend=be)),
        ("box_std", lambda be: region_ops.box_std(gray, 9, backend=be)),
        ("local_max", lambda be: region_ops.local_max(image, 9, backend=be)),
        ("box_stats", lambda be: region_ops.box_stats(image, 9, backend=be)),
        ("sobel_magnitude", lambda be: region_ops.sobel_magnitude(gray, backend=be)),
        (
            "gradient_quantile",
            lambda be: region_ops.gradient_quantile(gray, 0.9, backend=be),
        ),
        (
            "connected_components",
            lambda be: region_ops.connected_components(mask, backend=be),
        ),
        (
            "morphology_erode",
            lambda be: morph_ops.morphology(image, "erode", 5, backend=be),
        ),
        (
            "morphology_dilate",
            lambda be: morph_ops.morphology(image, "dilate", 5, backend=be),
        ),
        (
            "morphology_open",
            lambda be: morph_ops.morphology(image, "open", 5, backend=be),
        ),
        (
            "morphology_close",
            lambda be: morph_ops.morphology(image, "close", 5, backend=be),
        ),
        (
            "morphology_white_tophat",
            lambda be: morph_ops.morphology(image, "white_tophat", 5, backend=be),
        ),
        (
            "gaussian_blur",
            lambda be: morph_ops.gaussian_blur(image, 1.5, 5, backend=be),
        ),
        (
            "resize_bilinear",
            lambda be: morph_ops.resize_bilinear(image, out_shape, backend=be),
        ),
        ("median_uint8", lambda be: background_ops.median_uint8(stack, backend=be)),
        ("mode_uint8", lambda be: background_ops.mode_uint8(stack, backend=be)),
        (
            "ncc_translation",
            lambda be: correlation_ops.ncc_translation(gray, template, backend=be),
        ),
        (
            "estimate_translation_ncc",
            lambda be: correlation_ops.estimate_translation_ncc(
                gray, moving, 32, backend=be
            ),
        ),
    ]


def run_benchmark(repeats: int) -> dict[str, Any]:
    """执行基准并返回可序列化结果；无 GPU 时只测 CPU。"""
    gpu_available = backend.available()
    device = backend.device_name()
    records = []
    for shape in SHAPES:
        for name, operation in _operations(shape):
            cpu = _timed(partial(operation, "cpu"), repeats)
            gpu = (
                _timed(partial(operation, "gpu"), repeats) if gpu_available else None
            )
            speedup = cpu["mean_ms"] / gpu["mean_ms"] if gpu is not None else None
            records.append(
                {
                    "shape": [shape[1], shape[0]],
                    "operation": name,
                    "cpu": cpu,
                    "gpu": gpu,
                    "speedup": speedup,
                    "auto_recommendation": (
                        "gpu" if speedup is not None and speedup > 1.0 else "cpu"
                    ),
                }
            )
            print(
                f"{shape[1]}x{shape[0]} {name}: CPU={cpu['mean_ms']:.3f}ms "
                + (
                    f"GPU={gpu['mean_ms']:.3f}ms speedup={speedup:.3f}x"
                    if gpu is not None and speedup is not None
                    else "GPU=unavailable"
                ),
                flush=True,
            )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "gpu_available": gpu_available,
        "repeats": repeats,
        "timing_scope": "end_to_end_including_host_device_transfers",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "records": records,
    }


def _markdown(result: dict[str, Any]) -> str:
    """将基准结果渲染为中文表格，数字格式固定以便复核。"""
    lines = [
        "# 通用图像算子耗时基准",
        "",
        f"- 设备：{result['device']}",
        f"- 重复次数：{result['repeats']}，另计首次预热",
        "- 口径：端到端耗时，包含主机与设备间传输；预热不计入均值",
        "- 输入：确定性随机uint8灰度图；背景估计使用9帧同尺寸图栈",
        "",
        "|尺寸|算子|CPU预热/ms|CPU均值/ms|GPU预热/ms|GPU均值/ms|加速比|auto建议|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for record in result["records"]:
        width, height = record["shape"]
        cpu = record["cpu"]
        gpu = record["gpu"]
        speedup = record["speedup"]
        lines.append(
            f"|{width}×{height}|{record['operation']}|{cpu['warmup_ms']:.3f}"
            f"|{cpu['mean_ms']:.3f}|"
            + (
                f"{gpu['warmup_ms']:.3f}|{gpu['mean_ms']:.3f}|{speedup:.3f}×"
                if gpu is not None and speedup is not None
                else "—|—|—"
            )
            + f"|{record['auto_recommendation']}|"
        )
    lines.extend(
        [
            "",
            "说明：auto建议仅依据本次端到端均值，建议显式选择后端；实现中的auto仍按CUDA可用性选择GPU。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """解析参数并写入 JSON 与 Markdown 两类可复核产物。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats必须为正数")
    result = run_benchmark(args.repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "BENCHMARK.md").write_text(_markdown(result), encoding="utf-8")
    print(f"产物目录：{args.output_dir}")


if __name__ == "__main__":
    main()
