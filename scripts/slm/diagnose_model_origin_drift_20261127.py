"""离线诊断：冻结模型 origin_xy 未随光路漂移更新导致模型-实测失配（只读，不开设备）。

2026-11-27 闭环整形失配的决定性根因：
* 冻结 checkpoint 的 ``origin_xy=(1301.6, 939.5)`` 是 2026-11-04 拟合时的零级光斑中心；
* 今日同帧实测零点漂到 ``(1228, 1096)``（约 170 px）；
* driver 用 ``recentre_window`` 把**采样位置** ``camera_xy`` 移到今日光斑，但
  ``FrozenDefocusForward.__init__`` 用 ``params.origin_xy`` 作**光学中心**构采样网格
  （differentiable_defocus_uniformity.py:284,295），该值未更新 → 采样窗与光学中心错位，
  模型在远离零点处评估，零相位 CV≈5e-06（应为 ~1.8），完全丧失判别力。

本脚本纯离线：加载历史最优相位，在「原 origin」与「patch origin 到今日光斑」两种配置下
比较零相位/最优相位的模型 CV，量化错位后果。不 import 设备驱动、不打开硬件。

用法::

    .venv\\\\Scripts\\\\python.exe scripts/slm/diagnose_model_origin_drift_20261127.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

import shape_transition_timing_20261106 as drv
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    target_at,
)

HIST_SPOT = (1307.0, 940.0)
NOW_SPOT = (1228.0, 1096.0)
BEST_PHASE = (
    ROOT / "data/debug/slm_transfer/shape_transition_20261107_randseed"
    / "phase/stage0_square_best_grid.npy"
)


def model_cv(params, spot, side, exposure_ms, phase) -> float:
    """与今日 driver 完全一致的模型侧核心 CV 计算路径。"""
    camera_xy = recentre_window(spot, half_span_px=120.0, step_px=2.0)
    forward = FrozenDefocusForward(params, camera_xy, device="cpu")
    forward.exposure_ms = exposure_ms
    target = target_at(camera_xy, "square", spot, side).astype(np.float32)
    objective = ShapeObjective(target)
    return drv.model_cv(forward, phase, objective.core, exposure_ms)


def main() -> None:
    params = load_frozen_parameters(Path(drv.DEFAULT_CHECKPOINT))
    best = np.load(BEST_PHASE).astype(np.float32)
    zero = np.zeros_like(best)
    patched = dataclasses.replace(params, origin_xy=NOW_SPOT)

    print(f"checkpoint origin_xy = {params.origin_xy}")
    print(f"today spot           = {NOW_SPOT}")
    print(f"drift (px)           = "
          f"({NOW_SPOT[0] - params.origin_xy[0]:.1f}, {NOW_SPOT[1] - params.origin_xy[1]:.1f})")
    print()
    print("=== 原 origin（driver 现状：采样窗今日、光学中心历史）===")
    print(f"  零相位 @今日 spot / 61px / 0.08ms : "
          f"{model_cv(params, NOW_SPOT, 61.032, 0.08, zero):.6f}   (应 ~1.8，实测基线)")
    print(f"  历史最优 @今日 spot / 61px / 0.08ms: "
          f"{model_cv(params, NOW_SPOT, 61.032, 0.08, best):.6f}")
    print(f"  零相位 @历史 spot / 400px / 0.5ms : "
          f"{model_cv(params, HIST_SPOT, 400.0, 0.5, zero):.6f}   (历史成功配置)")
    print(f"  历史最优 @历史 spot / 400px / 0.5ms: "
          f"{model_cv(params, HIST_SPOT, 400.0, 0.5, best):.6f}   (历史模型 CV 0.099)")
    print()
    print("=== patch origin 到今日光斑（两者一致）===")
    print(f"  零相位 @今日 spot / 61px / 0.08ms : "
          f"{model_cv(patched, NOW_SPOT, 61.032, 0.08, zero):.6f}   (恢复判别力)")
    print(f"  历史最优 @今日 spot / 61px / 0.08ms: "
          f"{model_cv(patched, NOW_SPOT, 61.032, 0.08, best):.6f}   (接近历史 0.113)")


if __name__ == "__main__":
    with torch.no_grad():
        main()
