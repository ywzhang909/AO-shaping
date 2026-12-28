"""一次预测模型输入补齐 + 留出形状族离线一次预测（2026-12-28）。

本轮只做一件事：把条件通道的第 10–12 通道从"固定探测相位 + 其观测"改写为
"**当前 SLM 相位盘** cos/sin + **该相位盘下**的远场帧"，并在形状族留出
（三角形 / 六边形 / 环形）上跑**一次**前向（不重训、不迭代优化、不碰设备）。

三件事的口径都在输出里注明：

1. 输入：13 通道，顺序见 ``data.CHANNEL_ORDER``；观测帧由冻结前向在给定当前
   相位盘下渲染（模型空间），不是机上实测帧。
2. 权重：沿用既有的 13 通道检查点（训练时的"当前相位盘"取的是固定探测相位），
   因此新输入口径下的结果属**离线推断**，需与旧输入口径的对照列并读。
3. 指标：冻结三指标（EE_ROI、核心区 CV、目标 Pearson），**未扣减**为主口径，
   平场分母按同曝光、同目标掩膜逐样本计算；净光列仅作诊断。

用法::

    python -m target_phase_net_20261214.predict_joint_holdout \\
        --checkpoint data/debug/target_phase_net_20261214/r3/generator.pt \\
        --out data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from target_phase_net_20261214 import core, data, evaluate, holdout_family
from target_phase_net_20261214.model import carrier_phase
from target_phase_net_20261214.train import signal_zero

KEY_METRICS = ("ee_roi", "core_cv", "target_pearson",
               "ee_roi_light", "core_cv_light", "pedestal")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _current_phase(mode: str, grid: int, device: str) -> torch.Tensor:
    """当前 SLM 相位盘：默认零相位（SLM 未加载相位时的平盘）。"""
    if mode == "zero":
        return torch.zeros(int(grid), int(grid), device=device)
    if mode == "carrier":
        return carrier_phase(int(grid), device=device)
    if mode == "probe":
        return core.probe_phase(int(grid), device=device)
    raise ValueError(f"未知的当前相位盘口径：{mode}")


def _score(forward, params, nu: core.Nuisance, phase: torch.Tensor, *,
           target_cam: torch.Tensor, grid: int, ee_den: float, core_den: float,
           pedestal: float, flat_sig: float) -> dict[str, float]:
    with torch.no_grad():
        image = core.render(forward, phase, nu, params=params, grid=grid)
    return core.frozen_metrics(
        image.detach().cpu().numpy(), target_cam.detach().cpu().numpy(),
        denominator=ee_den, core_denominator=core_den, pedestal=pedestal,
        light_denominator=flat_sig,
    )


def _condition_channels(batch: data.Batch) -> dict[str, object]:
    """记录一次条件张量的通道形态（供数据形态说明落盘）。"""
    cond = data.condition_stack(batch)
    rows = []
    for idx, name in enumerate(data.CHANNEL_ORDER):
        ch = cond[idx].detach().cpu().numpy()
        rows.append({
            "index": idx,
            "name": name,
            "shape": list(ch.shape),
            "dtype": str(ch.dtype),
            "min": float(ch.min()),
            "max": float(ch.max()),
            "mean": float(ch.mean()),
        })
    return {"shape": list(cond.shape), "dtype": str(cond.dtype), "channels": rows}


def run(args: argparse.Namespace) -> dict:
    device = args.device if (args.device != "auto") else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    params = core.load_base_parameters()
    xy = core.camera_window(grid=args.camera_grid)
    forward = core.build_forward(params, xy, device=device)
    generator, blob = evaluate.load_generator(Path(args.checkpoint), device=device)
    sig0 = signal_zero(forward, params, grid=args.grid, exposure_ms=args.exposure_ms)
    assert getattr(generator, "grid", args.grid) == args.grid

    disjoint = holdout_family.holdout_disjoint_report()
    shapes = list(args.shapes)
    rows: list[dict[str, object]] = []
    shape_forms: dict[str, object] = {}

    for shape_idx, shape in enumerate(shapes):
        for i in range(int(args.samples)):
            rng = np.random.default_rng(args.seed + 101 * shape_idx + i)
            nu = core.sample_nuisance(rng, exposure_ms=args.exposure_ms)
            target_cam = torch.as_tensor(
                holdout_family.make_holdout_target(xy, shape, centre=core.TARGET_CENTRE,
                                                   side=args.side),
                device=device,
            )
            current = _current_phase(args.current_phase, args.grid, device)

            # 该当前相位盘下的远场帧（虚拟台架渲染；本函数不做任何设备访问）
            frame_current = data.render_current_phase(
                forward, current, nu, params=params, grid=args.grid,
                noise_counts=args.noise_counts, rng=rng,
            )
            batch_joint = data.build_batch(
                shape, nu, grid=args.grid, camera_grid=args.camera_grid,
                centre=core.TARGET_CENTRE, side=args.side,
                current_phase=current, observation=frame_current,
                target_camera=target_cam, forward=forward, params=params,
            )
            condition_joint = data.condition_stack(batch_joint).to(device)
            with torch.no_grad():
                phase_joint = generator(condition_joint)

            # 旧输入口径对照：固定探测相位 + 其观测（同一权重）
            frame_probe, probe = core.observe(forward, nu, params=params, grid=args.grid,
                                              noise_counts=args.noise_counts, rng=rng)
            batch_legacy = data.build_batch(
                shape, nu, grid=args.grid, camera_grid=args.camera_grid,
                centre=core.TARGET_CENTRE, side=args.side,
                probe=probe, observation=frame_probe,
                target_camera=target_cam, forward=forward, params=params,
            )
            condition_legacy = data.condition_stack(batch_legacy).to(device)
            with torch.no_grad():
                phase_legacy = generator(condition_legacy)

            ee_den, core_den, _, pedestal, flat_sig = evaluate.flat_reference(
                forward, params, nu, grid=args.grid, camera_grid=args.camera_grid,
                target=target_cam, sig0=sig0,
            )
            methods = {
                "current_phase": current,
                "net_joint_input": phase_joint,
                "net_legacy_input": phase_legacy,
            }
            for method, phase in methods.items():
                m = _score(forward, params, nu, phase, target_cam=target_cam, grid=args.grid,
                           ee_den=ee_den, core_den=core_den, pedestal=pedestal,
                           flat_sig=flat_sig)
                rows.append({
                    "shape": shape,
                    "sample": i,
                    "method": method,
                    "exposure_ms": float(nu.exposure_ms),
                    "denominator_ee": float(ee_den),
                    "denominator_core": float(core_den),
                    "flat_signal": float(flat_sig),
                    **{k: float(m[k]) for k in KEY_METRICS if k in m},
                })

            if i == 0:
                shape_forms[shape] = {
                    "target_pixels_on": int((target_cam.detach().cpu().numpy() > 0.5).sum()),
                    "stage_pixels": int(args.camera_grid * args.camera_grid),
                    "joint_condition": _condition_channels(batch_joint),
                    "legacy_condition": _condition_channels(batch_legacy),
                }

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for shape in shapes:
        summary[shape] = {}
        for method in ("current_phase", "net_joint_input", "net_legacy_input"):
            sel = [r for r in rows if r["shape"] == shape and r["method"] == method]
            summary[shape][method] = {
                k: float(np.mean([r[k] for r in sel])) for k in KEY_METRICS if k in sel[0]
            }

    manifest = {
        "schema_version": 1,
        "date": "2026-12-28",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(Path(args.checkpoint)),
        "checkpoint_grid": int(blob["grid"]),
        "checkpoint_train_shapes": list(blob.get("train_shapes", [])),
        "checkpoint_holdout_shapes": list(blob.get("holdout_shapes", [])),
        "in_channels": 13,
        "channel_order": list(data.CHANNEL_ORDER),
        "holdout_family": shapes,
        "holdout_disjoint": disjoint,
        "mode": {
            "one_shot": True,
            "retrained": False,
            "iterations": 1,
            "current_phase": args.current_phase,
            "noise_counts": float(args.noise_counts),
            "exposure_ms": float(args.exposure_ms),
            "grid": int(args.grid),
            "camera_grid": int(args.camera_grid),
            "centre": list(core.TARGET_CENTRE),
            "side": float(args.side),
            "samples_per_shape": int(args.samples),
            "seed": int(args.seed),
            "device": device,
            "observation_source": "frozen_forward_render (model space, not measured)",
        },
        "data_shapes": {
            "condition_shape": [13, int(args.grid), int(args.grid)],
            "target_camera_shape": [int(args.camera_grid), int(args.camera_grid)],
            "current_phase_shape": [int(args.grid), int(args.grid)],
            "observation_shape": [1, int(args.grid), int(args.grid)],
            "resample": "adaptive_avg_pool2d (area average), camera grid -> control grid",
            "observation_normalization": "divide by frame max, clamp [0, 1]",
            "phase_encoding": "cos/sin of the current SLM phase disk on the control grid",
            "per_shape_examples": shape_forms,
        },
        "summary": summary,
        "samples": rows,
    }
    return manifest


def _table(summary: dict, shapes: list[str]) -> str:
    lines = [
        "| 形状族 | 方法 | EE_ROI | 核心区 CV | 目标 Pearson | 净光 EE_ROI（诊断） | 净光 CV（诊断） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    label = {"current_phase": "当前相位（未整形）",
             "net_joint_input": "新输入一次预测",
             "net_legacy_input": "旧输入一次预测（对照）"}
    for shape in shapes:
        for method in ("current_phase", "net_joint_input", "net_legacy_input"):
            m = summary[shape][method]
            lines.append(
                f"| {shape} | {label[method]} | {m['ee_roi']:.4f} | {m['core_cv']:.4f} | "
                f"{m['target_pearson']:.4f} | {m.get('ee_roi_light', float('nan')):.4f} | "
                f"{m.get('core_cv_light', float('nan')):.4f} |"
            )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="留出形状族上的新输入一次离线预测")
    p.add_argument("--checkpoint", type=Path,
                   default=Path("data/debug/target_phase_net_20261214/r3/generator.pt"))
    p.add_argument("--out", type=Path,
                   default=Path("data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout"))
    p.add_argument("--shapes", nargs="+", default=list(holdout_family.HOLDOUT_FAMILY))
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261228)
    p.add_argument("--grid", type=int, default=240)
    p.add_argument("--camera-grid", type=int, default=192)
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--side", type=float, default=core.TARGET_SIDE_PX)
    p.add_argument("--noise-counts", type=float, default=0.0)
    p.add_argument("--current-phase", choices=("zero", "carrier", "probe"), default="zero")
    p.add_argument("--device", default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "joint_input_holdout.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "joint_input_holdout_table.md").write_text(
        _table(result["summary"], list(result["holdout_family"])), encoding="utf-8")
    (out / "joint_input_data_shapes.json").write_text(
        json.dumps({"channel_order": result["channel_order"],
                    "data_shapes": result["data_shapes"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(_table(result["summary"], list(result["holdout_family"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
