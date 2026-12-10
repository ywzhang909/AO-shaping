# -*- coding: utf-8 -*-
"""预测远场图生成：transfer shaping vs 反演（cross/star）模型空间对比。

用途
----
将 ``target_phase_inversion_20261210_bench_plates.py`` 产出的相位盘经同一
PSF-aware 冻结前向预测远场，保存 PNG 可视化图 + 原始 npy + manifest，作为
上机测试前的模型空间参考。**不占 SLM / CCD / 激光**，纯离线。

输出结构
--------
``report/shape_trials/target_phase_predicted_figures_20261211/``
├── fig_<shape>_transfer_vs_inversion.png   每形状一张双面板对比图
├── <shape>_transfer_pred.npy               预测远场原始数据
├── <shape>_inversion_pred.npy
└── manifest.json                            sha256、规格、诊断指标

判读口径
--------
三指标联合判定（EE_ROI↑ / 核心 CV↓ / target Pearson↑ 三者同向为赢），
与 ``target_phase_robustness_scan_20261211/README.md`` 的冻结判据一致。
本脚本只产出模型空间预测，不声称机上结果。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

import target_phase_inversion_20261210 as tpi  # noqa: E402

BENCH_DIR = tpi.OUT_DIR / "phases_bench_psf"
DEFAULT_OUT = ROOT / "report" / "shape_trials" / "target_phase_predicted_figures_20261211"

# 实测平场 FWHM 16x14 CCD px → sigma ≈ 6.79/5.94 CCD px（与 bench_plates 一致）。
PSF_SIGMA_CCD_PX = (6.79, 5.94)
DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX = 9
FIT_SHAPES = ("square", "triangle", "circle")
SHAPES = ("cross", "star")


def _panel_to_grid(panel: np.ndarray, grid_size: int = 384) -> np.ndarray:
    """逆向 ``to_panel``：面板 1200×1920 → 模型网格 384×384。

    ``to_panel`` 将 384×384 模型网格按 pitch=5 重复到 1920×1920 后取前 1200 行，
    因此面板只含模型网格的前 240 行。剩余 144 行在光瞳门控之外，振幅为零，
    对预测无影响，补零即可。
    """
    pitch = 1920 // grid_size
    sub = panel[0:1200:pitch, 0:1920:pitch]  # 240×384
    out = np.zeros((grid_size, grid_size), dtype=panel.dtype)
    out[:sub.shape[0], :] = sub
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _psf_aware_params(base_params: Any, xy: np.ndarray,
                      sigma_ccd_px: tuple[float, float]) -> tuple[Any, dict[str, Any]]:
    """物理 PSF sigma（CCD px）→ 内核 taps 换算，与 bench_plates 完全同口径。"""
    from ao_shaping.algorithm.signal_processing.psf_kernel import blaze_kernel_xy, kernel_sigma_ccd_px

    probe = tpi.FrozenDefocusForward(base_params, xy)
    step_x, step_y = probe.sample_step_ccd()
    sigma_taps = (float(sigma_ccd_px[0]) / step_x, float(sigma_ccd_px[1]) / step_y)
    kernel = blaze_kernel_xy(sigma_taps, half_width=DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX)
    measured_taps = kernel_sigma_ccd_px(kernel)
    physical_taps = (measured_taps[0] * step_x, measured_taps[1] * step_y)
    tolerance = 0.2
    if max(abs(physical_taps[0] - sigma_ccd_px[0]),
           abs(physical_taps[1] - sigma_ccd_px[1])) > tolerance:
        raise ValueError(
            f"PSF sigma 换算自检失败: 目标 CCD px={sigma_ccd_px}, "
            f"kernel 实测 CCD px={physical_taps}")
    psf_params = replace(base_params, blaze_sigma_actual_ccd_px=sigma_ccd_px)
    return psf_params, dict(
        source="measured_flat_field_fwhm_16x14_ccd_px",
        sigma_ccd_px=list(sigma_ccd_px),
        sample_step_ccd_px=[step_x, step_y],
        sigma_taps=list(sigma_taps),
        kernel_measured_sigma_ccd_px=list(physical_taps),
    )


def _plot_panel(ax: plt.Axes, img: np.ndarray, title: str, vmin: float, vmax: float) -> None:
    ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--radius", type=float, default=487.0,
                    help="光瞳门控半径（panel px），默认 R487 与 robustness 扫描一致")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-psf", action="store_true",
                    help="关闭 PSF-aware（用 checkpoint 原始参数，仅供对比）")
    args = ap.parse_args(argv)

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    base_params, xy = tpi.load_checkpoint(device)

    if args.no_psf:
        params = base_params
        psf_info = None
    else:
        params, psf_info = _psf_aware_params(base_params, xy, PSF_SIGMA_CCD_PX)
        print(f"[psf] sigma_ccd_px={PSF_SIGMA_CCD_PX} "
              f"step={psf_info['sample_step_ccd_px']} "
              f"sigma_taps={psf_info['sigma_taps']} "
              f"measured_ccd_px={psf_info['kernel_measured_sigma_ccd_px']}")

    tag = f"R{args.radius:g}".replace(".", "p")
    plates_dir = BENCH_DIR / tag
    if not plates_dir.is_dir():
        print(f"[error] 相位盘目录不存在: {plates_dir}", file=sys.stderr)
        return 1

    radius_scan = json.loads((tpi.OUT_DIR / "radius_scan.json").read_text(encoding="utf-8"))
    row = next(r for r in radius_scan["scan"] if float(r["radius_panel_px"]) == args.radius)
    thetas_fit = row["nuisance"]

    fwd = tpi.build_forward(params, xy, args.radius, device)

    # few-shot nuisance 适配（与 bench_plates 同口径）
    frames = tpi.load_manifest()
    flat = np.asarray(tpi.frame_for_label(frames, "flat_pre"), dtype=np.float64)
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    d = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
    zi, zj = np.unravel_index(int(np.argmin(d)), d.shape)
    zero_xy = (float(zj), float(zi))

    if args.no_psf:
        theta = tpi.Nuisance()
        theta_info = dict(keys=[], source="unfit_default")
    else:
        gain0, bg0 = float(params.gain), float(params.background)
        phys_cache: dict[str, np.ndarray] = {}
        measured: dict[str, np.ndarray] = {}
        for shape in FIT_SHAPES:
            mp, _ = tpi.phase_grid(shape, "seed")
            phys_cache[shape] = tpi.physical_intensity(fwd, mp, gain0, bg0)
            measured[shape] = np.asarray(
                tpi.sample_window(tpi.frame_for_label(frames, f"{shape}_seed_self"), xy),
                dtype=np.float64)
        theta, theta_info = tpi.fit_nuisance(phys_cache, measured, zero_xy, device,
                                             psf_sigma_grid=(0.0,))
        print(f"[nuisance] keys={theta_info['keys']} "
              f"params={theta_info['params']}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip(),
        "mode": "offline_predicted_figures",
        "psf_aware": not args.no_psf,
        "psf_info": psf_info,
        "nuisance": theta_info,
        "radius_panel_px": args.radius,
        "plates_dir": str(plates_dir),
        "frozen_criteria": {
            "ee_roi": "↑ 为好（ROI 内能量占比）",
            "cv": "↓ 为好（核心区变异系数）",
            "target_pearson": "↑ 为好（与目标形状的 Pearson 相关）",
            "note": "三指标联合同向才算赢，单指标不可拆分声明",
        },
    }

    for shape in SHAPES:
        phase_path = plates_dir / f"{shape}_transfer_phase_rad.npy"
        inv_path = plates_dir / f"{shape}_inverted_phase_rad.npy"
        if not (phase_path.is_file() and inv_path.is_file()):
            print(f"[error] 缺少 {shape} 相位盘: {phase_path} / {inv_path}", file=sys.stderr)
            return 1

        ph_tr = _panel_to_grid(np.load(phase_path), params.grid_size)
        ph_inv = _panel_to_grid(np.load(inv_path), params.grid_size)

        pred_tr = tpi.render_predicted(fwd, params, ph_tr, theta, zero_xy, device,
                                       gate_on=True)
        pred_inv = tpi.render_predicted(fwd, params, ph_inv, theta, zero_xy, device,
                                        gate_on=True)

        # 目标形状从 phase_grid 加载（与 bench_plates 一致，用 seed 变体）。
        _, target = tpi.phase_grid(shape, "seed")
        target = np.asarray(target, dtype=np.float32)
        obj = tpi.ShapeObjective(target)

        mtr = tpi.image_metrics(pred_tr, obj)
        minv = tpi.image_metrics(pred_inv, obj)
        cv_tr = float(mtr["cv"]) if mtr["cv"] is not None else float("nan")
        cv_inv = float(minv["cv"]) if minv["cv"] is not None else float("nan")
        delta = dict(
            d_ee_roi=float(minv["ee_roi"]) - float(mtr["ee_roi"]),
            d_cv=cv_tr - cv_inv,
            d_target_pearson=float(minv["target_pearson"]) - float(mtr["target_pearson"]),
        )
        print(f"[{shape}] transfer: EE_ROI={mtr['ee_roi']:.4f} CV={cv_tr:.4f} "
              f"Pearson={mtr['target_pearson']:.4f}")
        print(f"[{shape}] inversion: EE_ROI={minv['ee_roi']:.4f} CV={cv_inv:.4f} "
              f"Pearson={minv['target_pearson']:.4f}")
        print(f"[{shape}] Δ: dEE={delta['d_ee_roi']:+.4f} "
              f"dCV={delta['d_cv']:+.4f} dP={delta['d_target_pearson']:+.4f}")

        # 写 npy
        np.save(args.out_root / f"{shape}_transfer_pred.npy", pred_tr, allow_pickle=False)
        np.save(args.out_root / f"{shape}_inversion_pred.npy", pred_inv, allow_pickle=False)

        # 写 PNG 双面板
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
        vmax = float(max(pred_tr.max(), pred_inv.max()))
        vmin = 0.0
        _plot_panel(axes[0], pred_tr, f"{shape} · transfer shaping", vmin, vmax)
        _plot_panel(axes[1], pred_inv, f"{shape} · inversion", vmin, vmax)
        fig.suptitle(f"{shape} predicted far-field  "
                     f"(dEE={delta['d_ee_roi']:+.4f} "
                     f"dCV={delta['d_cv']:+.4f} "
                     f"dP={delta['d_target_pearson']:+.4f})", fontsize=11)
        fig.tight_layout()
        png_path = args.out_root / f"fig_{shape}_transfer_vs_inversion.png"
        fig.savefig(png_path, dpi=150)
        plt.close(fig)

        manifest[f"{shape}_transfer_pred"] = dict(
            path=f"{shape}_transfer_pred.npy",
            sha256=_sha256_file(args.out_root / f"{shape}_transfer_pred.npy"),
            shape=list(pred_tr.shape), dtype=str(pred_tr.dtype),
            metrics=mtr,
        )
        manifest[f"{shape}_inversion_pred"] = dict(
            path=f"{shape}_inversion_pred.npy",
            sha256=_sha256_file(args.out_root / f"{shape}_inversion_pred.npy"),
            shape=list(pred_inv.shape), dtype=str(pred_inv.dtype),
            metrics=minv,
        )
        manifest[f"{shape}_delta"] = delta
        manifest[f"{shape}_figure"] = str(png_path.name)

    (args.out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 输出目录: {args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
