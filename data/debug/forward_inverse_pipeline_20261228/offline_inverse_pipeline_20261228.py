#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""冻结前向下的离线反演验证入口（2026-12-28，仅离线，不接触设备）。

复用只读旧入口 ``data/debug/forward_inverse_ready_20261228/frozen_inverse_ready_20261228.py``
的冻结校验、前向链、指标契约与相位盘落盘函数，不改动旧入口与历史产物。

补强点（由对照实验定量确认）：
    * 反演循环内把控制网格相位包裹到 [-π, π]（与可部署 gray993 编码一致），
      因为冻结模型 phase_gain=0.8，未包裹的 2πk 偏移在落盘包裹后不等价；
    * 优化预算 200 步 / lr 0.05 -> 1200 步 / lr 0.20（固定配置，不按目标调参）。

子命令：verify / gradcheck / synthetic / invert / all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "data/debug/forward_inverse_ready_20261228"
for _p in ("", "src", str(OLD)):
    _path = str(ROOT / _p) if _p else str(ROOT)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import frozen_inverse_ready_20261228 as old  # noqa: E402
from ao_shaping.utils.image.target.patterns import create_target_shape  # noqa: E402

TARGET_CENTRE = old.TARGET_CENTRE
TARGET_SIDE_PX = 600.0

#: 全新未见形状（避开 square/triangle/circle/star/cross/annular/rectangle/pentagon）。
NEW_TARGET_SPECS: dict[str, dict[str, Any]] = {
    "grid": {
        "shape": "grid",
        "target_centre_xy": TARGET_CENTRE,
        "side_px": TARGET_SIDE_PX,
        "shape_params": {"nx": 4, "ny": 4, "line_width": 0.12},
    },
    "checkerboard": {
        "shape": "checkerboard",
        "target_centre_xy": TARGET_CENTRE,
        "side_px": TARGET_SIDE_PX,
        "shape_params": {"cells_per_axis": 4},
    },
    "letter_h": {
        "shape": "letter_h",
        "target_centre_xy": TARGET_CENTRE,
        "side_px": TARGET_SIDE_PX,
        "shape_params": {"bar_fraction": 0.18},
    },
}

#: 固定补强配置（由 rectangle 对照实验选定，不按目标分别调参）。
ENHANCED_CONFIG: dict[str, Any] = {
    "name": "wrap_1200_lr0.20",
    "optimizer": "adam",
    "steps": 1200,
    "lr": 0.20,
    "init": "zeros_visible_rows",
    "wrap_in_loop": True,
    "loss": "frozen inversion_loss（归一化 L2 + Pearson 形状项）",
}
OLD_CONFIG: dict[str, Any] = {
    "name": "old_entry_200_lr0.05",
    "optimizer": "adam",
    "steps": old.INVERSION_STEPS,
    "lr": old.INVERSION_LR,
    "init": "zeros_visible_rows",
    "wrap_in_loop": False,
}

ZERO_DISC_RADIUS_PX = 40.0  # 旧零级盘诊断半径（与旧诊断脚本一致）


def _utc_now() -> str:
    return old._utc_now()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    old._write_json(path, payload)


def _target_grid_sampled(xy: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """grid 形状：走规范 create_target_shape，采样映射与 target_at 相同（1 px = 1 CCD px）。"""
    centre = tuple(float(v) for v in spec["target_centre_xy"])
    side = float(spec["side_px"])
    params = dict(spec["shape_params"])
    size = max(512, 2 * int(np.ceil((side + 8) / 2)))
    middle = size / 2.0
    raster = create_target_shape(
        "grid",
        (size, size),
        side=side,
        radius_ratio=side / size,
        center=(middle, middle),
        line_width=float(params["line_width"]),
        nx=int(params["nx"]),
        ny=int(params["ny"]),
    )
    sampled = map_coordinates(
        raster,
        [xy[..., 1] - centre[1] + middle, xy[..., 0] - centre[0] + middle],
        order=1,
        mode="constant",
        cval=0.0,
    )
    return np.asarray(sampled, dtype=np.float32)


def _target_checkerboard(xy: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    centre = tuple(float(v) for v in spec["target_centre_xy"])
    side = float(spec["side_px"])
    n = int(spec["shape_params"]["cells_per_axis"])
    cell = side / n
    x = xy[..., 0] - centre[0]
    y = xy[..., 1] - centre[1]
    u = np.floor((x + side / 2.0) / cell).astype(int)
    v = np.floor((y + side / 2.0) / cell).astype(int)
    inside = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    return (inside & (((u + v) % 2) == 0)).astype(np.float32)


def _target_letter_h(xy: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    centre = tuple(float(v) for v in spec["target_centre_xy"])
    side = float(spec["side_px"])
    bar = side * float(spec["shape_params"]["bar_fraction"])
    x = xy[..., 0] - centre[0]
    y = xy[..., 1] - centre[1]
    h = side / 2.0
    left = (np.abs(x + (h - bar / 2.0)) <= bar / 2.0) & (np.abs(y) <= h)
    right = (np.abs(x - (h - bar / 2.0)) <= bar / 2.0) & (np.abs(y) <= h)
    mid = (np.abs(y) <= bar / 2.0) & (np.abs(x) <= h)
    return (left | right | mid).astype(np.float32)


def build_target(xy: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    shape = str(spec["shape"])
    if shape == "grid":
        return _target_grid_sampled(xy, spec)
    if shape == "checkerboard":
        return _target_checkerboard(xy, spec)
    if shape == "letter_h":
        return _target_letter_h(xy, spec)
    raise ValueError(f"未登记的新目标形状：{shape}")


def _geometry_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "shape": str(spec["shape"]),
        "target_centre_xy": list(spec["target_centre_xy"]),
        "side_px": float(spec["side_px"]),
    }


def _wrapped_control_grid(theta: torch.Tensor, grid_size: int, visible: int) -> torch.Tensor:
    wrapped = torch.remainder(theta + torch.pi, 2.0 * torch.pi) - torch.pi
    tail = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=theta.device)
    return torch.cat([wrapped, tail[visible:]], dim=0)


def invert_wrapped_control_grid(
    forward,
    zero,
    affine: dict[str, float],
    xy: np.ndarray,
    target: np.ndarray,
    *,
    steps: int,
    lr: float,
    log_every: int = 100,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """循环内包裹相位的离线反演（Adam，优化可见控制行）。"""
    grid_size = int(forward.params.grid_size)
    visible = old._visible_rows_for(grid_size)
    theta = torch.zeros(
        (visible, grid_size), dtype=torch.float32, device=forward.device, requires_grad=True
    )
    target_t = torch.as_tensor(np.asarray(target, dtype=np.float32), device=forward.device)
    optimizer = torch.optim.Adam([theta], lr=float(lr))
    history: list[dict[str, float]] = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        grid = _wrapped_control_grid(theta, grid_size, visible)
        cal, _ = old.predict_calibrated(forward, zero, affine, grid, xy)
        loss = old.inversion_loss(cal, target_t)
        loss.backward()
        grad = theta.grad
        if grad is None or not bool(torch.isfinite(grad).all()):
            raise FloatingPointError(f"第 {step} 步梯度非有限")
        if step == 0 or step == int(steps) - 1 or (step + 1) % log_every == 0:
            history.append({"step": int(step + 1), "loss": float(loss.detach().cpu())})
        optimizer.step()
    with torch.no_grad():
        final_grid = _wrapped_control_grid(theta, grid_size, visible)
    result = final_grid.detach().cpu().numpy().astype(np.float64)
    if result.shape != (grid_size, grid_size):
        raise RuntimeError(f"反演输出形状异常：{result.shape}")
    return result, history


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    return old._pearson(a, b)


def diagnostic_metrics(
    cal: np.ndarray,
    raw: np.ndarray,
    target: np.ndarray,
    xy: np.ndarray,
    zero,
    affine: dict[str, float],
) -> dict[str, Any]:
    """冻结口径诊断指标 + 扣台基/扣零级诊断（后者只进诊断表，不构成翻案）。"""
    mask = np.asarray(target, dtype=np.float64) > 0.5
    base = old.target_metrics(cal, target)
    zero_pattern = zero.pattern(xy, old.EXPOSURE_MS)
    zero_cx, zero_cy = (float(v) for v in zero.center_xy_ccd)
    zero_mask = (xy[..., 0] - zero_cx) ** 2 + (xy[..., 1] - zero_cy) ** 2 <= ZERO_DISC_RADIUS_PX**2
    tgt_nz = np.where(zero_mask, 0.0, mask.astype(np.float64))
    cal_nz_disc = np.where(zero_mask, 0.0, np.asarray(cal, dtype=np.float64))
    cal_no_zero_layer = np.clip(cal - zero_pattern * float(affine["scale"]), 0.0, None)
    cal_minus_pedestal = np.clip(cal - float(affine["offset"]), 0.0, None)
    m_nozero = old.target_metrics(cal_no_zero_layer, target)
    m_pedestal = old.target_metrics(cal_minus_pedestal, target)
    l2 = float(
        (
            (
                np.clip(cal, 0.0, None) / (np.clip(cal, 0.0, None).sum() + 1e-12)
                - np.asarray(target, dtype=np.float64) / (np.asarray(target, dtype=np.float64).sum() + 1e-12)
            )
            ** 2
        ).sum()
        * np.asarray(target).size
    )
    return {
        "frozen_caliber": base,
        "frozen_caliber_l2_normalized": l2,
        "frozen_caliber_mean_inside": float(np.asarray(cal)[mask].mean()),
        "frozen_caliber_mean_outside": float(np.asarray(cal)[~mask].mean()),
        "frozen_caliber_raw": old.target_metrics(raw, target),
        "deduction_diagnostics": {
            "pearson_excl_zero_disc": _pearson(cal_nz_disc, tgt_nz),
            "no_zero_layer_ee_roi": float(m_nozero["ee_roi"]),
            "no_zero_layer_core_cv": float(m_nozero["core_cv"]),
            "no_zero_layer_pearson": float(m_nozero["target_pearson"]),
            "minus_pedestal_ee_roi": float(m_pedestal["ee_roi"]),
            "minus_pedestal_core_cv": float(m_pedestal["core_cv"]),
            "minus_pedestal_pearson": float(m_pedestal["target_pearson"]),
            "note": "扣台基/扣零级仅作诊断；冻结判定保持原冻结判据不变，扣减不构成翻案。",
        },
    }


def _describe_npy(path: Path, root: Path) -> dict[str, Any]:
    arr = np.load(path, allow_pickle=False)
    entry: dict[str, Any] = {
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "sha256": old._sha256_file(path),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }
    if np.issubdtype(arr.dtype, np.floating):
        entry["min"] = float(arr.min())
        entry["max"] = float(arr.max())
    else:
        entry["min"] = int(arr.min())
        entry["max"] = int(arr.max())
    return entry


def _metrics_from_reloaded_plate(
    forward, zero, affine, xy: np.ndarray, target: np.ndarray, files: dict[str, Any], out_dir: Path
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    panel = np.load(out_dir / files["phase_rad"]["path"], allow_pickle=False)
    grid = old.panel_grid(np.asarray(panel, dtype=np.float64), old.EXPECTED_GRID_SIZE)
    with torch.no_grad():
        cal_t, raw_t = old.predict_calibrated(forward, zero, affine, grid, xy)
    cal = cal_t.detach().cpu().numpy().astype(np.float64)
    raw = raw_t.detach().cpu().numpy().astype(np.float64)
    return diagnostic_metrics(cal, raw, target, xy, zero, affine), cal_t, raw_t


def mode_invert(device: str, out_dir: Path) -> dict[str, Any]:
    forward, zero, xy, meta, affine = old.build_chain(device)
    checkpoint_sha = old._sha256_file(old.CHECKPOINT)
    if checkpoint_sha != old.EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"冻结检查点 SHA256 不匹配：{checkpoint_sha}")
    targets_out: dict[str, Any] = {}
    old_comparison: dict[str, Any] = {}
    for name, spec in NEW_TARGET_SPECS.items():
        target = build_target(xy, spec)
        geometry = old.geometry_report(xy, target, _geometry_spec(spec), zero, forward)
        if not geometry["all_checks_pass"]:
            _write_json(
                out_dir / "evidence" / f"blocked_{name}.json",
                {
                    "schema": "offline_inverse_pipeline/blocked/1",
                    "created_utc": _utc_now(),
                    "target": name,
                    "geometry": geometry,
                    "note": "几何或契约检查未通过，按指令阻断，未缩放/未伪造相位盘。",
                },
            )
            raise RuntimeError(f"目标 {name} 几何契约检查失败，已阻断：{geometry['checks']}")
        started = time.time()
        control_grid, history = invert_wrapped_control_grid(
            forward,
            zero,
            affine,
            xy,
            target,
            steps=int(ENHANCED_CONFIG["steps"]),
            lr=float(ENHANCED_CONFIG["lr"]),
        )
        elapsed = time.time() - started
        files = old._write_phase_plate(out_dir, name, control_grid, target)
        # manifest 需要的文件条目直接从磁盘读取，保证 sha256/shape/dtype 与磁盘逐字节一致
        phases_dir = out_dir / "phases"
        manifest_files = {
            "phase_rad": _describe_npy(phases_dir / f"{name}_inverted_phase_rad.npy", out_dir),
            "gray993": _describe_npy(phases_dir / f"{name}_inverted_gray993.npy", out_dir),
            "control_grid": _describe_npy(phases_dir / f"{name}_inverted_grid.npy", out_dir),
            "target": _describe_npy(phases_dir / f"{name}_target.npy", out_dir),
        }
        diagnostics, _, _ = _metrics_from_reloaded_plate(
            forward, zero, affine, xy, target, manifest_files, out_dir
        )
        # 旧入口配置（200 步 / lr 0.05，不包裹）在同一目标上的对照，不落盘交付盘
        old_grid_raw, old_history = old.invert_control_grid(
            forward,
            zero,
            affine,
            xy,
            target,
            steps=int(OLD_CONFIG["steps"]),
            lr=float(OLD_CONFIG["lr"]),
        )
        visible = old._visible_rows_for(old.EXPECTED_GRID_SIZE)
        old_wrapped = np.remainder(old_grid_raw, 2.0 * np.pi)
        old_wrapped = np.where(old_wrapped > np.pi, old_wrapped - 2.0 * np.pi, old_wrapped)
        old_wrapped[visible:] = 0.0
        old_panel = old.to_panel(old_wrapped).astype(np.float64)
        old_reloaded = old.panel_grid(old_panel, old.EXPECTED_GRID_SIZE)
        with torch.no_grad():
            old_cal_t, old_raw_t = old.predict_calibrated(
                forward, zero, affine, old_reloaded, xy
            )
        old_cal = old_cal_t.detach().cpu().numpy().astype(np.float64)
        old_raw = old_raw_t.detach().cpu().numpy().astype(np.float64)
        old_metrics = old.target_metrics(old_cal, target)
        old_comparison[name] = {
            "config": OLD_CONFIG,
            "loss_initial": old_history[0]["loss"] if old_history else None,
            "loss_final_history": old_history[-1]["loss"] if old_history else None,
            "frozen_caliber": old_metrics,
            "frozen_caliber_raw": old.target_metrics(old_raw, target),
            "note": "旧入口配置在同目标的对照，仅作诊断，不落盘为交付盘。",
        }
        targets_out[name] = {
            "spec": spec,
            "geometry": geometry,
            "inversion": {
                "config": ENHANCED_CONFIG,
                "elapsed_seconds": elapsed,
                "loss_initial": history[0]["loss"] if history else None,
                "loss_final_history": history[-1]["loss"] if history else None,
                "loss_history": history,
            },
            "diagnostics": diagnostics,
            "files": manifest_files,
            "old_config_comparison": old_comparison[name],
            "note": "离线诊断指标，不构成冻结门禁翻案。",
        }
        m = diagnostics["frozen_caliber"]
        mo = old_metrics
        print(
            f"invert[{name}]: enhanced pearson={m['target_pearson']:.4f} ee_roi={m['ee_roi']:.4f} "
            f"core_cv={m['core_cv']:.4f} l2={diagnostics['frozen_caliber_l2_normalized']:.4f} | "
            f"old_conf pearson={mo['target_pearson']:.4f} ee_roi={mo['ee_roi']:.4f} "
            f"core_cv={mo['core_cv']:.4f} | loss {history[0]['loss']:.2f}->{history[-1]['loss']:.2f} "
            f"t={elapsed:.1f}s"
        )
        sys.stdout.flush()
    manifest = {
        "schema": "offline_inverse_pipeline/manifest/1",
        "created_utc": _utc_now(),
        "device": device,
        "device_touched": False,
        "checkpoint": {
            "path": str(old.CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": checkpoint_sha,
            "expected_sha256": old.EXPECTED_CHECKPOINT_SHA256,
            "matches": checkpoint_sha == old.EXPECTED_CHECKPOINT_SHA256,
        },
        "affine": affine,
        "window": {
            "xy_x_range": [float(xy[..., 0].min()), float(xy[..., 0].max())],
            "xy_y_range": [float(xy[..., 1].min()), float(xy[..., 1].max())],
            "zero_center_xy": [float(v) for v in zero.center_xy_ccd],
            "zero_radius_px": ZERO_DISC_RADIUS_PX,
        },
        "enhanced_config": ENHANCED_CONFIG,
        "old_config": OLD_CONFIG,
        "targets": targets_out,
        "notes": [
            "全部为离线计算，device_touched=false；未实机验证，未与真实 transfer final 对照，不判胜。",
            "冻结参数源 SHA256 已校验；前向链复用 FrozenDefocusForward + 残差层 + bench_gate_psf，未新增第二个 FFT，未重拟合。",
            "target_metrics 等指标为诊断口径，不构成冻结门禁判定；扣台基/扣零级仅入诊断表，不构成翻案。",
        ],
    }
    _write_json(out_dir / "phases" / "manifest.json", manifest)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("verify", "gradcheck", "synthetic", "invert", "all"), default="all"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=HERE)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir: Path = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evidence").mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary: dict[str, Any] = {}
    if args.mode in ("verify", "all"):
        res = old.mode_verify(args.device, out_dir)
        print(
            f"verify: pass={res['pass']} all_within_tolerance={res['all_within_tolerance']} "
            f"all_meta_checks_pass={res['all_meta_checks_pass']}"
        )
        summary["verify"] = res["pass"]
    if args.mode in ("gradcheck", "all"):
        res = old.mode_gradcheck(args.device, out_dir)
        print(
            f"gradcheck: pass={res['pass']} grad_norm={res['grad_l2_norm']:.6g} "
            f"max_rel={max(res['directional_max_rel_error'], res['element_max_rel_error']):.3e}"
        )
        summary["gradcheck"] = res["pass"]
    if args.mode in ("synthetic", "all"):
        res = old.mode_synthetic(args.device, out_dir)
        print(
            f"synthetic: pass={res['pass']} loss {res['loss_initial']:.6f} -> {res['loss_final']:.6f}"
        )
        summary["synthetic"] = res["pass"]
    if args.mode in ("invert", "all"):
        manifest = mode_invert(args.device, out_dir)
        summary["invert_targets"] = list(manifest["targets"])
        summary["invert"] = bool(
            all(row["geometry"]["all_checks_pass"] for row in manifest["targets"].values())
        )
    summary["elapsed_seconds"] = time.time() - started
    summary["created_utc"] = _utc_now()
    summary["mode"] = args.mode
    summary["device"] = args.device
    summary["device_touched"] = False
    check_keys = ("verify", "gradcheck", "synthetic", "invert")
    summary["all_pass"] = bool(all(bool(summary[k]) for k in check_keys if k in summary))
    _write_json(out_dir / "evidence" / f"run_summary_{args.mode}.json", summary)
    if args.mode == "all":
        _write_json(out_dir / "evidence" / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
