"""离线机上对照盘：真正 transfer shaping 算法相位盘 vs 反演相位盘（cross/star）。

用途：为公平机上验证补齐两侧输入——针对同一未见目标（cross 与 star，均未参与
few-shot 拟合），一侧为迁移优化器（``DifferentiableUniformityOptimizer``）真正输出
的 transfer shaping 相位盘，另一侧为本车道反演流程（冻结前向 + few-shot 适配 +
可微反演）输出的反演相位盘。两者同规格：1200×1920 float64 弧度 + 物理 2π=993
灰度侧车（与驱动编码标度 1023 显式区分）。**禁止**用采集批次里的 blaze 几何对照
冒充 transfer。

全部离线（不占 SLM / CCD / 激光）；few-shot 拟合集仍为 square/triangle/circle，
cross 与 star 均严格留出（未参与 nuisance 拟合）。产物写入
``data/debug/target_phase_inversion_20261210/phases_bench/``，每帧独立 .npy、原始
dtype，另附 manifest（sha256、来源、目标形状、规格）与模型空间诊断。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_20261210_bench_plates.py \
        --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# 使本车道主模块可按名导入（复用其数据加载 / 前向 / 适配 / 反演实现）。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import target_phase_inversion_20261210 as tpi  # noqa: E402

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    DifferentiableUniformityOptimizer,
    FrozenDefocusForward,
    UniformityObjective,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    ShapeObjective,
    gs_seed,
    target_at,
)
from ao_shaping.tools.slm.transfer.capture import to_panel  # noqa: E402

BENCH_DIR = tpi.OUT_DIR / "phases_bench"
# 未参与 few-shot 拟合的形状（严格留出）：cross 与 star。
UNSEEN = ("cross", "star")
# few-shot 拟合集（与主脚本缺省一致：前 3 个非留出形状）。
FIT_SHAPES = ("square", "triangle", "circle")
TRANSFER_STEPS = 60        # 与 target_phase_bench_generate_20261209 一致（cross final steps=60）
INVERT_STEPS = 220         # 与主脚本最终反演步数一致


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _gray993(panel: np.ndarray) -> np.ndarray:
    """物理 2π=993 灰度侧车（@1064nm 读数口径），与驱动标度 1023 严格区分。"""
    return np.mod(np.rint(panel / (2 * np.pi) * tpi.TWO_PI_GRAY_1064),
                  tpi.TWO_PI_GRAY_1064 + 1).astype(np.uint16)


def _run_transfer(forward: FrozenDefocusForward, target: np.ndarray,
                  centre: tuple[float, float], side: float, shape: str,
                  steps: int) -> np.ndarray:
    """迁移优化器真正输出：UniformityObjective(box/core) + 模型步。"""
    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    seed = np.asarray(gs_seed(forward, centre, side, shape), dtype=np.float64)
    opt = DifferentiableUniformityOptimizer(
        forward,
        UniformityObjective(mask_box=obj.box.copy(), mask_core=obj.core.copy()),
        seed, lr=0.02, step_rms_cap=0.1,
    )
    for i in range(steps):
        opt.update()
    return np.asarray(opt.current_phase, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--transfer-steps", type=int, default=TRANSFER_STEPS)
    ap.add_argument("--invert-steps", type=int, default=INVERT_STEPS)
    ap.add_argument("--radii", type=float, nargs="+", default=[487.0],
                    help="固定光瞳门控半径列表（面板 px）；多个半径时各写入 out_root/R<r> 子目录")
    ap.add_argument("--out-root", type=Path, default=BENCH_DIR,
                    help="相位盘输出根目录；默认沿用历史 phases_bench")
    args = ap.parse_args(argv)

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    params, xy = tpi.load_checkpoint(device)
    # 半径扫描结论提供每个 R 对应的 few-shot nuisance；R 只用于反演侧冻结前向门控。
    radius_scan = json.loads((tpi.OUT_DIR / "radius_scan.json").read_text(encoding="utf-8"))

    for sel_R in args.radii:
        tag = f"R{sel_R:g}".replace(".", "p")
        out_dir = args.out_root / tag if len(args.radii) > 1 else args.out_root
        out_dir.mkdir(parents=True, exist_ok=True)
        row = next(r for r in radius_scan["scan"] if float(r["radius_panel_px"]) == sel_R)
        fit_keys = list(row["nuisance"]["keys"])
        assert set(fit_keys) == set(FIT_SHAPES), f"few-shot 拟合集异常: {fit_keys}"
        theta = tpi.Nuisance(**row["nuisance"]["params"])
        fwd = tpi.build_forward(params, xy, sel_R, device)
        print(f"[setup] tag={tag} device={device} selected_R={sel_R:.1f} "
              f"fit_shapes={FIT_SHAPES} nuisance={theta.__dict__}")

        # 零级位置：平场质心（实测），窗口坐标由 camera_xy 反推（与主脚本一致）。
        frames = tpi.load_manifest()
        flat = np.asarray(tpi.frame_for_label(frames, "flat_pre"), dtype=np.float64)
        fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
        d = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
        zi, zj = np.unravel_index(int(np.argmin(d)), d.shape)
        zero_xy = (float(zj), float(zi))
        print(f"[setup] tag={tag} zero_xy(win)={zero_xy}")

        phase_meta = json.loads((tpi.PHASES_DIR / "phase_meta.json").read_text(encoding="utf-8"))
    
        manifest: dict[str, Any] = {}
        diagnostics: dict[str, Any] = dict(
            fewshot_shapes=list(FIT_SHAPES), unseen=list(UNSEEN), selected_radius=sel_R,
            fit_keys=fit_keys, nuisance=theta.__dict__, zero_xy=zero_xy,
            spec=dict(panel_shape=[tpi.SLM_PANEL_H, tpi.SLM_PANEL_W], rad_dtype="float64",
                      gray_dtype="uint16", two_pi_gray_1064=tpi.TWO_PI_GRAY_1064,
                      driver_gray_scale=tpi.DRIVER_GRAY_SCALE,
                      note="物理 2π=993 为设备读数口径；驱动编码标度 1023 为不同层级，严格区分"),
            note="全部为离线模型结论（冻结未扣减判据），非机上结论；禁止用 blaze 几何对照冒充 transfer。",
        )
        per_shape: dict[str, Any] = {}
    
        for shape in UNSEEN:
            assert shape not in FIT_SHAPES, f"{shape} 不得在拟合集内"
            t0 = time.time()
            meta = phase_meta[f"{shape}_seed"]
            centre = tuple(float(v) for v in meta["centre_xy"])
            side = float(meta["side"])
            mp, target = tpi.phase_grid(shape, "seed")
    
            # ---- 侧 1：真正 transfer shaping 算法相位盘（迁移优化器 final）。
            fwd_gen = FrozenDefocusForward(params, xy)
            fwd_gen.exposure_ms = 0.2  # 与生成脚本口径一致
            transfer_model = _run_transfer(fwd_gen, target, centre, side, shape, args.transfer_steps)
            transfer_panel = np.asarray(to_panel(transfer_model), dtype=np.float64)
            assert transfer_panel.shape == (tpi.SLM_PANEL_H, tpi.SLM_PANEL_W)
    
            # ---- 侧 2：反演相位盘（冻结前向 + few-shot 适配 + 可微反演，留出目标）。
            inv = tpi.invert_phase(fwd, params, target, mp, theta, zero_xy, device,
                                   steps=args.invert_steps)
            inv_panel = np.asarray(to_panel(inv["phase_model"]), dtype=np.float64)
            assert inv_panel.shape == (tpi.SLM_PANEL_H, tpi.SLM_PANEL_W)
    
            # ---- 模型空间诊断：两侧相位盘经同一适配前向预测的冻结指标。
            obj = ShapeObjective(np.asarray(target, dtype=np.float32))
            diag: dict[str, Any] = {}
            for name, model_grid in (("transfer_shaping", transfer_model),
                                     ("inversion", inv["phase_model"])):
                pred = tpi.render_predicted(fwd, params, model_grid, theta, zero_xy, device,
                                            gate_on=True)
                diag[name] = dict(
                    metrics=tpi.image_metrics(pred, obj),
                    panel_rms_rad=float(np.std(to_panel(model_grid))),
                )
            # 反演相对种子相位的前向保真度（留出帧从未参与拟合）。
            hold_meas = np.asarray(tpi.sample_window(
                tpi.frame_for_label(frames, f"{shape}_seed_self"), xy), dtype=np.float64)
            before = tpi.forward_fidelity(
                tpi.render_predicted(fwd, params, mp, tpi.Nuisance(), zero_xy, device,
                                     gate_on=False, native=True), hold_meas)
            after = tpi.forward_fidelity(
                tpi.render_predicted(fwd, params, mp, theta, zero_xy, device, gate_on=True),
                hold_meas)
            diag["seed_fidelity"] = dict(before=before, after=after)
    
            # ---- 落盘（每帧独立 npy、原始 dtype）。
            pairs = [
                (f"{shape}_transfer_phase_rad.npy", transfer_panel, "transfer_optimizer_final"),
                (f"{shape}_transfer_gray993.npy", _gray993(transfer_panel), "transfer_optimizer_final"),
                (f"{shape}_inverted_phase_rad.npy", inv_panel, "inversion"),
                (f"{shape}_inverted_gray993.npy", _gray993(inv_panel), "inversion"),
            ]
            for fname, arr, source in pairs:
                p = out_dir / fname
                np.save(p, arr, allow_pickle=False)
                manifest[fname] = dict(
                    target_shape=shape, source=source, dtype=str(arr.dtype),
                    shape=list(arr.shape), sha256=_sha256_file(p),
                    gray_encoding=("physical_2pi_993_gray_1064nm" if "gray993" in fname
                                   else "raw_radians_float64"),
                )
                print(f"[write] {fname}  {arr.shape} {arr.dtype}  sha256={manifest[fname]['sha256'][:16]}…")
    
            # 复现交叉校验：cross 迁移盘与既有 cross_final npz 面板相位逐点比对。
            cross_chk = None
            if shape == "cross":
                z = np.load(tpi.PHASES_DIR / "cross_final.npz")
                pz = np.asarray(z["panel_phase"], dtype=np.float64)
                cross_chk = dict(
                    max_abs_diff=float(np.max(np.abs(transfer_panel - pz))),
                    note="迁移优化器重跑与既有 cross_final 相位盘逐点最大偏差；"
                         "量级 ~1e-6 rad 说明实现可复现，非 blaze 冒充。",
                )
    
            per_shape[shape] = dict(
                centre=centre, side=side, transfer_steps=args.transfer_steps,
                invert_steps=args.invert_steps,
                transfer_shaping=diag["transfer_shaping"], inversion=diag["inversion"],
                seed_fidelity=diag["seed_fidelity"], transfer_reproduce=cross_chk,
                seconds=time.time() - t0,
            )
            print(f"[{shape}] transfer EE={diag['transfer_shaping']['metrics']['ee_roi']:.4f} "
                  f"CV={diag['transfer_shaping']['metrics']['cv']:.4f} "
                  f"P={diag['transfer_shaping']['metrics']['target_pearson']:.4f} | "
                  f"inversion EE={diag['inversion']['metrics']['ee_roi']:.4f} "
                  f"CV={diag['inversion']['metrics']['cv']:.4f} "
                  f"P={diag['inversion']['metrics']['target_pearson']:.4f} | "
                  f"seed_fidelity before P={before['pearson']:.4f}/r={before['total_ratio']:.3f} "
                  f"after P={after['pearson']:.4f}/r={after['total_ratio']:.3f}")
    
        (out_dir / "manifest.json").write_text(
            json.dumps({"files": manifest, "meta": diagnostics, "per_shape": per_shape},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[done] 全部产物写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
