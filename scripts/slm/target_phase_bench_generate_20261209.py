# -*- coding: utf-8 -*-
"""离线生成「目标→相位」采集所需的 10 组相位命令（不占用任何硬件）。

背景：台架采集计划 A 需要 5 个形状（square / circle / triangle / star 已见，
cross 未见）× 2 个相位变体（seed / final）共 10 组相位命令。已见的 4 个形状
直接**精确复用** pilot 批次已落盘的物理相位（``model_phase`` / ``panel_phase``），
不重新求解、不解析语义不明的 ``_best.npy``。未见形状 ``cross`` 用冻结前向的
``gs_seed``（seed）与 ``DifferentiableUniformityOptimizer`` 的模型步（final）
离线生成。

输出（默认 ``data/debug/target_phase_bench_capture_20261209/phases``）::

    camera_xy.npy            (221, 221, 2) float64  冻结采样窗
    {label}.npz              panel_phase(1200,1920) f8 / model_phase(384,384) f8
                             / target(221,221) f4 / core(221,221) bool
    phase_meta.json          每组的来源、形状、变体、sha256、边长、中心

``label`` 形如 ``square_seed``。落盘只写新任务目录，绝不改写 pilot 原始数据；
``--dry-run`` 不写盘、只跑 cross 的少量优化步并打印计划。

口径注意：``panel_phase`` 是**包裹后**的面板相位（rad，1200×1920），采集脚本
直接 ``slm.create_phase_from_array(panel_phase)`` 得到 10-bit 灰度，唯一 wrap
发生在驱动内，与 ``validate.py`` 的 ``to_panel(model_phase)`` 路径逐位一致
（本脚本对已见形状逐条核验这一等价性）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("target_phase_bench_generate")

SEEN_SHAPES = ("square", "triangle", "circle", "star")
N_VARIANTS = ("seed", "final")
DEFAULT_PILOT = REPO_ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
DEFAULT_MODEL = REPO_ROOT / "data/slm_models/22030108/latest"
DEFAULT_OUT = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209/phases"
DEFAULT_CENTRE = (1227.67, 1103.73)
DEFAULT_SIDE = 80.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _load_seen(pilot_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """按 capture_records.pkl 的标签顺序读出 8 个已见相位及其目标/核心。"""
    import pickle

    records = pickle.load(open(pilot_dir / "capture_records.pkl", "rb"))
    files = sorted(p for p in pilot_dir.glob("capture_*.npz"))
    if len(files) != len(records):
        raise ValueError(
            f"pilot npz 数 {len(files)} != 标签数 {len(records)}"
        )
    out: dict[str, dict[str, np.ndarray]] = {}
    for path, row in zip(files, records):
        label = str(row["label"])
        z = np.load(path, allow_pickle=True)
        out[label] = {
            "model_phase": np.asarray(z["model_phase"], dtype=np.float64),
            "panel_phase": np.asarray(z["panel_phase"], dtype=np.float64),
            "panel_gray": np.asarray(z["panel_gray"]),
            "target": np.asarray(z["target"], dtype=np.float32),
            "core": np.asarray(z["core"], dtype=bool),
            "camera_xy": np.asarray(z["camera_xy"], dtype=np.float64),
            "source": path.name,
        }
    return out


def _generate_cross(
    camera_xy: np.ndarray,
    *,
    centre: tuple[float, float],
    side: float,
    model_dir: Path,
    steps: int,
    dry_run: bool,
) -> dict[str, dict[str, np.ndarray]]:
    """用冻结前向离线生成 cross 的 seed（GS）与 final（可微模型步）。"""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        DifferentiableUniformityOptimizer,
        FrozenDefocusForward,
        UniformityObjective,
        load_frozen_parameters,
    )
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
        gs_seed,
        target_at,
    )
    from ao_shaping.tools.slm.transfer.capture import to_panel

    params = load_frozen_parameters(model_dir)
    forward = FrozenDefocusForward(params, camera_xy)
    forward.exposure_ms = 0.2  # 与 pilot 采集曝光一致；仅影响预测尺度

    target = target_at(camera_xy, "cross", centre, side)
    objective_shape = ShapeObjective(target)
    seed = np.asarray(gs_seed(forward, centre, side, "cross"), dtype=np.float64)
    logger.info("cross seed: grid=%s rms=%.4f rad", seed.shape, float(np.std(seed)))

    n_steps = int(steps)
    if dry_run:
        n_steps = min(n_steps, 3)
    objective = UniformityObjective(
        mask_box=objective_shape.box.copy(),
        mask_core=objective_shape.core.copy(),
    )
    optimizer = DifferentiableUniformityOptimizer(
        forward, objective, seed, lr=0.02, step_rms_cap=0.1
    )
    for step in range(n_steps):
        optimizer.update()
        if (step + 1) % 10 == 0:
            last = optimizer.loss_history[-1] if optimizer.loss_history else {}
            loss = last.get("loss", last.get("total", float("nan")))
            logger.info("cross final step %d/%d  loss=%.6g", step + 1, n_steps, float(loss))
    final = np.asarray(optimizer.current_phase, dtype=np.float64)
    logger.info("cross final: grid=%s rms=%.4f rad", final.shape, float(np.std(final)))

    out: dict[str, dict[str, np.ndarray]] = {}
    for variant, grid in (("seed", seed), ("final", final)):
        out[f"cross_{variant}"] = {
            "model_phase": grid,
            "panel_phase": np.asarray(to_panel(grid), dtype=np.float64),
            "target": target.astype(np.float32),
            "core": objective_shape.core.copy(),
            "camera_xy": camera_xy,
            "source": f"generated:grid={grid.shape[0]},steps={n_steps}",
        }
    return out


def _verify_seen(seen: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    """核验已见形状的 panel_phase 与 to_panel(model_phase) 逐点等价。"""
    from ao_shaping.tools.slm.transfer.capture import to_panel

    diffs: dict[str, float] = {}
    for label, row in seen.items():
        rebuilt = np.asarray(to_panel(row["model_phase"]), dtype=np.float64)
        diffs[label] = float(np.max(np.abs(rebuilt - row["panel_phase"])))
    return diffs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--centre", type=float, nargs=2, default=list(DEFAULT_CENTRE))
    p.add_argument("--side", type=float, default=DEFAULT_SIDE)
    p.add_argument("--steps", type=int, default=60, help="cross final 优化步数")
    p.add_argument("--dry-run", action="store_true", help="不写盘，仅校验并打印计划")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    if not args.pilot_dir.is_dir():
        raise FileNotFoundError(f"pilot 目录不存在: {args.pilot_dir}")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"模型目录不存在: {args.model_dir}")

    seen = _load_seen(args.pilot_dir)
    diffs = _verify_seen(seen)
    worst = max(diffs.values()) if diffs else 0.0
    logger.info("已见 panel_phase 与 to_panel(model_phase) 最大偏差: %.3e rad", worst)
    if worst > 1e-9:
        raise RuntimeError(f"已见相位复现不等价: max|dp|={worst:.3e} rad")

    camera_xy = seen["square_seed"]["camera_xy"]
    centre = (float(args.centre[0]), float(args.centre[1]))
    cross = _generate_cross(
        camera_xy, centre=centre, side=float(args.side),
        model_dir=args.model_dir, steps=args.steps, dry_run=args.dry_run,
    )

    groups: dict[str, dict[str, np.ndarray]] = {}
    for label, row in seen.items():
        groups[label] = row
    groups.update(cross)

    expected = {f"{s}_{v}" for s in (*SEEN_SHAPES, "cross") for v in N_VARIANTS}
    missing = expected - set(groups)
    if missing:
        raise RuntimeError(f"缺少相位组: {sorted(missing)}")

    meta: dict[str, dict[str, object]] = {}
    for label in sorted(groups):
        row = groups[label]
        shape, variant = label.rsplit("_", 1)
        meta[label] = {
            "shape": shape,
            "variant": variant,
            "source": row["source"],
            "panel_phase_sha256": _sha256_array(row["panel_phase"]),
            "model_phase_shape": list(row["model_phase"].shape),
            "panel_phase_shape": list(row["panel_phase"].shape),
            "target_shape": list(row["target"].shape),
            "side": float(args.side),
            "centre_xy": list(centre),
        }
        logger.info(
            "%s  source=%s  panel=%s  rms=%.4f rad", label, row["source"],
            row["panel_phase"].shape, float(np.std(row["panel_phase"])),
        )

    if args.dry_run:
        logger.info("[dry-run] 计划写出 %d 组相位到 %s（未写盘）", len(groups), args.out_dir)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "camera_xy.npy", np.asarray(camera_xy, dtype=np.float64))
    for label, row in groups.items():
        np.savez_compressed(
            args.out_dir / f"{label}.npz",
            panel_phase=np.asarray(row["panel_phase"], dtype=np.float64),
            model_phase=np.asarray(row["model_phase"], dtype=np.float64),
            target=np.asarray(row["target"], dtype=np.float32),
            core=np.asarray(row["core"], dtype=bool),
        )
    (args.out_dir / "phase_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("写出 %d 组相位 + camera_xy + phase_meta 到 %s", len(groups), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
