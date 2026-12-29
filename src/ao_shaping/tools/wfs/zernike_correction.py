"""SLM Zernike 模式法波前矫正 — 三阶段完整流程 (2026-09-15, 已按实测问题优化).

阶段 1 — 自动定标 + 参考波前
  1.1 自动测光束在 SLM 上的半径 (Zernike R 扫描, defocus 响应最大者)
  1.2 自动测光束中心偏移 → shift_x/shift_y (defocus tip/tilt 零点法, 细扫 5px)
  1.3 SLM **纯 0 相位** → create_default_user_ref → save_user_ref → set_ref_plane(custom=True)
  1.4 **记录并校验纯平波前平整度** (多帧 RMS/PV, 断言 < 阈值)

阶段 2 — 稳健响应矩阵 (已修正 2026-09-15 实测暴露的两个缺陷)
  对 模式 × 尺寸(R) × 幅度(±) 网格逐点:
    - `show_phase` 自动等 LCOS 像素翻转 + **100 ms 冗余**
    - **WFS 有效性门控** (`wfs_validity`): 光斑有效比不足 → 剔除该点
    - WFS 多帧平均 (中位数聚合), **全量原始读数增量落盘**
  线性度判据 (**已修正**): 响应已按单位幅度归一化 → 线性响应表现为 |resp| **恒定**,
  故用 `linearity_metrics` 的 **CV + 方向一致性 cos** (原 slope/R² 判据失效)。
  尺寸选择 (**已修正**): **先剔除不通过线性度的 (模式,R)**, 再在通过项中选响应最强,
  避免被 R≈光束半径 时 WFS 拟合崩溃产生的异常大响应误导。

阶段 3 — 闭环反向矫正 (迭代 + 增益/泄漏)
  3.1 恢复 WFS **内部参考** (`set_ref_plane(custom=False)`)
  3.2 读内部参考下的波前 Zernike 像差 w
  3.3 迭代: `c ← leak·c − gain·pinv(M)·w`, 逐轮加载并测残差
  3.4 报告每轮 RMS/PV 与最终改善

⚠️ 索引约定: WFS `get_zernike()` 返回 67 长数组, `coeff[1..66]` 有效 (index 0 未用),
排序为**顺序 m 枚举** (非标准 Noll), 详见 `slm_zernike_common`。

用法:
    python -m ao_shaping.tools.wfs.zernike_correction --stage all
    python -m ao_shaping.tools.wfs.zernike_correction --stage auto
    python -m ao_shaping.tools.wfs.zernike_correction --stage matrix --quick
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable

import click
import numpy as np
from loguru import logger

from ao_shaping.drivers.slm import Santec
from ao_shaping.drivers.wfs import ThorlabWFS
from ao_shaping.tools.zernike.common import (
    DEFAULT_EXPOSURE_MS,
    PANEL_H,
    PANEL_W,
    SETTLE_REDUNDANCY_S,
    WFS_EXPOSURE_SAFETY_MAX_MS,
    WFS_ZERNIKE_ORDER,
    calibrate_center_shift,
    collect_device_info,
    diagnose_beam_radius,
    effective_cond,
    export_correction_csv,
    flat_gray,
    gray_correction_csv_path,
    linearity_metrics,
    make_phase,
    measure_wavefront,
    measure_zernike,
    nm_of,
    require_wfs_exposure_within_safety_ceiling,
    safe_pinv,
    show_phase,
    um_to_waves,
    wfs_validity,
)
from ao_shaping.tools.kernels.sweep_analysis import outlier_mask
from ao_shaping.utils.cli.params import option, with_params
from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

# 纯平参考 RMS 容差: WFS 实测纯平底噪 0.058~0.102λ (4ms 曝光), 取 0.12λ 留裕量
DEFAULT_FLAT_RMS_TOL_LAM = 0.12


# ─────────────────────────── 阶段 1 ───────────────────────────

def setup_flat_reference(slm: Santec, wfs: ThorlabWFS, n_avg: int,
                         extra_sleep: float,
                         backup_dir: Path | None = None,
                         flat_rms_tol: float = DEFAULT_FLAT_RMS_TOL_LAM) -> dict[str, Any]:
    """SLM 纯 0 相位 → 用户参考, 并校验纯平波前平整度.

    ``flat_rms_tol`` 须容差化: WFS 质心噪声在 4ms 曝光下留下 ~0.06λ 静态
    底噪, 固定 0.05λ 门限会把正常参考误报为失败; 默认 0.12λ (实测纯平
    0.058~0.102λ) 并由 ``--flat-rms-tol`` 显式可调。参考备份落在 ``backup_dir`` (默认本轮
    debug 目录), 保证物理设备数据统一归档在 ``data/debug`` 下。
    """
    click.echo("\n[1.3/1.4] SLM 纯 0 相位 → 用户参考 + 平整度校验")
    slm.display_data(flat_gray())
    wfs.take_image(n_sample=1, dynamicNoiseCut=True)
    ok = wfs.create_default_user_ref()
    backup = wfs.save_user_ref(backup_dir=backup_dir or Path("data/calibration"))
    wfs.set_ref_plane(custom=True)
    click.echo(f"   create={ok}, save={backup}, use_custom_ref={wfs.use_custom_ref}")
    if not ok or not wfs.use_custom_ref:
        raise RuntimeError("用户参考创建/激活失败")

    rec = measure_wavefront(wfs, n_avg)
    if rec is None:
        raise RuntimeError("平整度测量失败")
    _, st = rec
    z = measure_zernike(wfs, n_avg, WFS_ZERNIKE_ORDER)
    zt = float(np.linalg.norm(z[2:7])) / 0.532 if z is not None else float("nan")
    click.echo(f"   纯平波前: RMS={st['rms']:.4f}λ, PV={st['diff']:.4f}λ, "
               f"|z[2..6]|={zt:.4f}λ")
    flat_ok = st["rms"] < flat_rms_tol
    click.echo(f"   [{'OK' if flat_ok else 'WARN'}] 平整度 RMS < "
               f"{flat_rms_tol:.3f}λ → {flat_ok}")
    return {"create_ok": bool(ok), "backup_ref": str(backup),
            "use_custom_ref": bool(wfs.use_custom_ref),
            "flat_tol_lam": flat_rms_tol, "flat_rms_lam": st["rms"],
            "flat_pv_lam": st["diff"],
            "flat_z_norm_lam": zt, "flat_ok": bool(flat_ok)}


# ─────────────────────────── 阶段 2 ───────────────────────────

def scan_response_matrix(slm: Santec, wfs: ThorlabWFS, ph: PatternHelper,
                         modes: list[int], radii: list[float], amps: list[float],
                         n_avg: int, extra_sleep: float, incr_path: Path,
                         order: int = WFS_ZERNIKE_ORDER,
                         outlier_factor: float = 3.0,
                         coverage_tol: int = 1,
                          progress: Callable[[int, int], None] | None = None,
                         ) -> tuple[np.ndarray, list, dict]:
    """模式 × 尺寸 × ±幅度 网格扫描; 有效性门控 + 逐点剔除 + 统一半径 + 正确线性度判据.

    **半径一致性 (关键)**: 矩阵所有列必须由**同一半径**构建 —— 矫正相位由
    `make_phase(..., radius=r_used)` 以单一半径生成, 若标定列来自不同半径,
    Zernike 归一化不匹配会使系数被错误缩放 (R=300 标定按 R=200 加载 → 相位放大 2.25×)。
    故多半径仅用于**诊断**, 矩阵统一取"通过模式数最多"的半径 (并列取较小者, 耦合更强)。
    """
    click.echo(f"\n[2] 响应矩阵扫描: {len(modes)} 模式 × {len(radii)} 尺寸 × "
               f"{len(amps)} 幅度(±) × {n_avg} 帧")
    raw: list[dict] = []
    curves: dict[tuple[int, float], list[np.ndarray]] = {}
    amps_of: dict[tuple[int, float], list[float]] = {}
    rejected: list[dict] = []
    points: list[dict] = []          # 逐点诊断 (debug): ±对称性 / 响应 / 有效比

    total = len(modes) * len(radii) * len(amps)
    k = 0
    for midx in modes:
        nm = nm_of(midx)
        for R in radii:
            R = float(R)
            for a in amps:
                k += 1
                if progress is not None:
                    progress(k, total)
                a_waves = a / (2 * np.pi)
                zs: dict[int, np.ndarray | None] = {}
                for sign in (+1, -1):
                    phase = make_phase(ph, {nm: sign * a}, R)
                    show_phase(slm, phase, extra_sleep)
                    # 缺光掩码(若已建立)只统计有效子孔径, 避免缺光子孔径被当作
                    # 光斑丢失而剔除整个测量点
                    val = wfs_validity(wfs,
                                       mask=getattr(wfs, "mask_bool", None))
                    if not val["ok"]:
                        logger.warning("[{}] R={:.0f} A={:.1f} sign={} 光斑有效比 "
                                       "{:.2f} → 剔除", midx, R, a, sign,
                                       val["valid_ratio"])
                        zs[sign] = None
                        continue
                    z = measure_zernike(wfs, n_avg, order)
                    zs[sign] = z
                    if z is not None:
                        raw.append({"dll_index": midx, "nm": list(nm), "radius": R,
                                    "amp_rad": sign * a, "sign": sign,
                                    "valid_ratio": val["valid_ratio"],
                                    "readout_um": z.tolist()})
                zp, zn = zs.get(+1), zs.get(-1)
                if zp is None or zn is None:
                    click.echo(f"   [{k}/{total}] [{midx}] {nm} R={R:.0f} A={a:.1f} "
                               f"无效 (剔除)")
                    continue
                diff = um_to_waves((zp[1:] - zn[1:]) / 2.0)   # µm → λ (推拉差分 = 响应)
                sym = um_to_waves((zp[1:] + zn[1:]) / 2.0)    # µm → λ (应 ≈ 基线; 大则 ± 不对称)
                col = diff / a_waves
                curves.setdefault((midx, R), []).append(col)
                amps_of.setdefault((midx, R), []).append(a)
                points.append({
                    "dll_index": midx, "nm": list(nm), "radius": R, "amp_rad": a,
                    "amp_waves": a_waves,
                    "valid_ratio_pos": next((p["valid_ratio"] for p in raw
                                             if p["dll_index"] == midx
                                             and p["radius"] == R
                                             and p["amp_rad"] == a), None),
                    "resp_norm_lam": float(np.linalg.norm(col)),
                    "diff_norm_lam": float(np.linalg.norm(diff)),
                    "sym_norm_lam": float(np.linalg.norm(sym)),
                    "snr_vs_sym": (float(np.linalg.norm(diff) / np.linalg.norm(sym))
                                   if np.linalg.norm(sym) > 0 else None),
                    "diff_lam": diff.tolist(), "sym_lam": sym.tolist(),
                })
                click.echo(f"   [{k}/{total}] [{midx:2d}] {str(nm):9s} R={R:5.0f} "
                           f"A={a:5.1f}rad  |resp|={np.linalg.norm(col):.3f}  "
                           f"[±] |z+-z-|/2={np.linalg.norm(diff):.3f} "
                           f"|z++z-|/2={np.linalg.norm(sym):.3f}")
            incr_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    # 逐点异常剔除 (幅度量级合理性): 同 (mode,R) 组内 |resp| 偏离中位数
    # > outlier_factor 倍 → 该幅度点剔除。`wfs_validity` 只查光斑有效比, 抓不到
    # "光斑正常但 LSF 拟合崩溃" (实测 |resp| 可暴涨到 10³)。
    for key, vecs in list(curves.items()):
        if len(vecs) < 2:
            continue
        norms = np.array([float(np.linalg.norm(v)) for v in vecs])
        keep = outlier_mask(norms, outlier_factor)
        if not keep.all():
            click.echo(f"   逐点剔除 [{key[0]}] R={key[1]:.0f}: 保留 {int(keep.sum())}"
                       f"/{len(vecs)}  (|resp|={np.round(norms, 3).tolist()})")
            curves[key] = [v for v, kp in zip(vecs, keep, strict=True) if kp]
            amps_of[key] = [a for a, kp in zip(amps_of[key], keep, strict=True) if kp]

    # 线性度 metrics (正确判据: CV + 方向一致性)
    metrics: list[dict] = []
    for (midx, R), vecs in sorted(curves.items()):
        m = linearity_metrics(vecs, amps_of[(midx, R)])
        metrics.append({"dll_index": midx, "nm": list(nm_of(midx)), "radius": R,
                        "n_amps": m["n_amps"], "norms": m["norms"],
                        "cv": m["cv"], "cos_min": m["cos_min"], "ok": m["ok"]})
        if not m["ok"]:
            rejected.append({"dll_index": midx, "radius": R, "cv": m["cv"],
                             "cos_min": m["cos_min"]})

    click.echo(f"\n   线性度: 通过 {len(metrics) - len(rejected)}/{len(metrics)} "
               f"(mode,R) 组合")
    if rejected:
        click.echo("   被拒 (CV>0.15 或 cos<0.9): " +
                   ", ".join(f"[{r['dll_index']}]R{r['radius']:.0f}"
                             f"(cv={r['cv']:.2f},cos={r['cos_min']:.2f})"
                             for r in rejected))

    # 统一矩阵半径: 在"覆盖度容差"内取**最小**半径。
    # 实测 (离线重建 raw_scan): R=300 → 13/14 列, cond=10.9, 反解降 91.7%;
    # R=400 → 14/14 列但 cond=52.3 (耦合更弱, 条件数差 5×); R=200 → 仅 7/14 列。
    # 故不能简单取"通过数最多"(会选 R=400), 应在覆盖度接近时取较小 R。
    pass_count = {float(R): sum(1 for m in metrics
                                if m["radius"] == float(R) and m["ok"])
                  for R in radii}
    best_n = max(pass_count.values()) if pass_count else 0
    cand = [R for R in sorted(pass_count) if pass_count[R] >= best_n - coverage_tol]
    # 与原逻辑(覆盖度接近时取最小 R)不同: 2026-12-24 决策改为在覆盖度容差内
    # 取**最大**半径 (矩阵半径越大, 利用 SLM 面积越多, 整形尺度越大);
    # 硬上限由 slm_max_radius (main 侧 clip) 决定, 此处仅做候选筛选。
    r_matrix = cand[-1] if cand else max(sorted(pass_count), key=lambda R: pass_count[R])
    click.echo(f"   统一矩阵半径 R={r_matrix:.0f}px "
               f"(各半径通过数: { {int(kk): v for kk, v in sorted(pass_count.items())} }, "
               f"容差 {coverage_tol})")

    n_rows = 66
    matrix = np.zeros((n_rows, len(modes)), dtype=np.float64)
    var = np.zeros_like(matrix)
    chosen: dict[int, float] = {}
    for col, midx in enumerate(modes):
        hit = next((m for m in metrics if m["dll_index"] == midx
                    and m["radius"] == r_matrix and m["ok"]), None)
        if hit is None:
            click.echo(f"   [WARN] 模式 [{midx}] 在 R={r_matrix:.0f} 未通过线性度 "
                       f"→ 该列置零")
            continue
        chosen[midx] = r_matrix
        vecs = curves[(midx, r_matrix)]
        matrix[:, col] = np.mean(np.array(vecs), axis=0)
        var[:, col] = np.var(np.array(vecs), axis=0) if len(vecs) > 1 else 0.0
    click.echo(f"   主矩阵形状 {matrix.shape}; 有效列 {len(chosen)}/{len(modes)} "
               f"(统一 R={r_matrix:.0f}px)")
    return matrix, metrics, {
        "matrix_radius": r_matrix,
        "pass_count_by_radius": {int(kk): int(v) for kk, v in pass_count.items()},
        "chosen_radius": {int(kk): float(v) for kk, v in chosen.items()},
        "rejected": rejected, "curves_n": len(curves),
        "variance": var.tolist(),
        "points": points,          # 逐点诊断 (debug 用; main 会单独落盘)
    }


# ─────────────────────────── debug 落盘 ───────────────────────────

def save_matrix_debug(dbg: Path, matrix: np.ndarray, variance: np.ndarray,
                      modes: list[int], r_matrix: float, device: dict,
                      shift: list[int] | None, flat_ref: dict | None,
                      amp_rad: float, n_avg: int, extra: dict) -> None:
    """把响应矩阵按项目标准格式落盘 (h5 + json), 供 debug 与复用.

    单位: **λ/λ** (WFS 系数已由 µm 经 `um_to_waves` 换算, 与矫正时的 `w` 一致)。
    """
    from ao_shaping.optimizer.wf.zernike_response_matrix import (
        ZernikeResponseMatrixResult,
        save_zernike_response_matrix,
    )

    dc = {
        "device": device,          # 完整 SLM/WFS 参数 (波长/2π灰度/温度/曝光/pupil/MLA...)
        "slm_serial": (device.get("slm") or {}).get("serial_number"),
        "wfs_serial": (device.get("wfs") or {}).get("serial_number"),
        "wavelength_nm": (device.get("slm") or {}).get("wavelength_nm"),
        "shift_x": shift[0] if shift else None,
        "shift_y": shift[1] if shift else None,
        "zernike_radius_px": r_matrix,
        "amplitude_rad": amp_rad,
        "amplitude_waves": amp_rad / (2 * np.pi),
        "n_averages": n_avg,
        "slm_mode_ids_dll": modes,
        "zernike_ordering": ("DLL 顺序 m 枚举 (m=-n..+n), 非标准 Noll 1976: "
                             "[5](2,0)defocus [9](3,1)coma [13](4,0)spherical"),
        "matrix_layout": "matrix[wfs_coeff_index, slm_mode_index]; 行 0..65 ↔ DLL [1..66]",
        "units": "λ/λ (WFS 系数 µm 经 um_to_waves 换算; 与矫正 w 同单位)",
        "flat_reference": flat_ref,
        "pass_count_by_radius": extra.get("pass_count_by_radius"),
        "rejected": extra.get("rejected"),
        "method": "push-pull ±A, PatternHelper + display_phase (GUI 同链路)",
    }
    res = ZernikeResponseMatrixResult(
        matrix=matrix, variance_matrix=variance, deviation_response_matrix=None,
        subaperture_mask=None, n_max=4,
        magnitude=float(amp_rad / (2 * np.pi)),
        wavelength_nm=int(device.get("wavelength_nm") or 532),
        n_averages=int(n_avg), n_cycles=1,
        timestamp=datetime.now().isoformat(),
        excluded_piston=True, excluded_tip_tilt=False, device_config=dc)
    try:
        res.pinv_matrix = safe_pinv(matrix)
        res.lstsq_matrix = res.pinv_matrix
    except np.linalg.LinAlgError as e:
        logger.warning("逆矩阵计算失败: {}", e)
    save_zernike_response_matrix(res, dbg / "matrix.h5")
    (dbg / "matrix.json").write_text(json.dumps({
        "device_config": dc,
        "matrix": matrix.tolist(),
        "variance_matrix": variance.tolist(),
        "pinv_matrix": None if res.pinv_matrix is None else res.pinv_matrix.tolist(),
        "condition_number_effective": effective_cond(matrix),
        "column_norms": [float(np.linalg.norm(matrix[:, i]))
                         for i in range(matrix.shape[1])],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"   [debug] 矩阵已存: {dbg / 'matrix.h5'} "
               f"(有效列 cond={effective_cond(matrix):.2f})")


# ─────────────────────────── 阶段 3 ───────────────────────────

def closed_loop_correct(slm: Santec, wfs: ThorlabWFS, ph: PatternHelper,
                        matrix: np.ndarray, modes: list[int], r_used: float,
                        n_avg: int, extra_sleep: float, n_iter: int = 3,
                        gain: float = 0.8, leak: float = 1.0,
                        limit_amp: float = 3.0,
                        debug_dir: Path | None = None,
                        save_phase: bool = False,
                         target_lam: tuple[float, ...] | None = None,
                         progress: Callable[[int, int], None] | None = None,
                     ) -> dict[str, Any]:
    """恢复内部参考 → 迭代 `c ← leak·c − gain·pinv(M)·(w−target)` → 逐轮测残差.

    ``leak=1`` 为积分器 (累积上一次系数), ``leak<1`` 会使系数向 0 泄漏;
    闭环收敛需 ``leak=1`` 且 ``0 < gain < 2`` (leak=0 会来回振荡, 无法累积)。

    ⚠️ 控制伪逆**剔除矩阵 piston 行** (行 0): WFS 参考面偏置使该行受平移
    污染且量级与有效行相当, 纳入最小二乘会把条件数从 ~11 抬到 ~21, 并迫使
    解去拟合不可控的 piston 而牺牲其余 65 行 (离线最优残差 0.40λ → 0.058λ)。
    ``matrix`` 原样保留落盘, 仅在控制反解中把行 0 置零。

    ``debug_dir`` 非空时逐轮落盘: ``iter{n}/w_lam.npy`` (66 系数, λ),
    ``wavefront.npy`` (波前图), ``metrics.json`` (RMS/PV/coeffs/统计);
    ``save_phase=True`` 额外存 ``phase_gray.npy`` (实际上屏 uint16 灰度图案)。
    """
    # 非零目标按非piston系数差择优，整平仍按实测波前RMS择优。
    target = np.zeros(matrix.shape[0]) if target_lam is None else np.asarray(target_lam, dtype=float)
    if target.shape != (matrix.shape[0],) or not np.isfinite(target).all() or target[0] != 0:
        raise ValueError("目标波前须与响应矩阵行数一致、系数有限且piston为零")
    tracking = bool(target.any())
    click.echo("\n[3] 闭环反向矫正验证 (迭代 + 增益/泄漏)")
    wfs.set_ref_plane(custom=False)
    click.echo(f"   恢复内部参考: use_custom_ref={wfs.use_custom_ref}")

    control_matrix = np.array(matrix, dtype=float, copy=True)
    control_matrix[0, :] = 0.0
    pinv = safe_pinv(control_matrix)
    c_total = np.zeros(len(modes))
    c_prev = np.zeros(len(modes))
    history: list[dict] = []

    slm.display_data(flat_gray())
    z0 = measure_zernike(wfs, n_avg, WFS_ZERNIKE_ORDER)
    wf0 = measure_wavefront(wfs, n_avg)
    if z0 is None or wf0 is None:
        raise RuntimeError("内部参考下基线测量失败")
    w0 = um_to_waves(z0[1:])
    # DLL [1] = piston: 它是 WFS 参考平面的整体偏置 (不可也无需矫正), 而矩阵的
    # piston 行数值很大 (平移引入) → 若保留会通过 pinv 污染整个反解, 置零。
    w0[0] = 0.0
    click.echo(f"   矫正前: RMS={wf0[1]['rms']:.4f}λ, PV={wf0[1]['diff']:.4f}λ, "
               f"|w|={np.linalg.norm(w0):.4f}λ (piston 已置零)")
    history.append({"iter": 0, "rms": wf0[1]["rms"], "pv": wf0[1]["diff"],
                    "z_norm": float(np.linalg.norm(w0)), "w": w0})
    if tracking:
        history[0]["target_error"] = float(np.linalg.norm(w0 - target))
    if debug_dir is not None:
        d0 = debug_dir / "iter0_before"
        d0.mkdir(parents=True, exist_ok=True)
        np.save(d0 / "w_lam.npy", w0)
        np.save(d0 / "wavefront.npy", wf0[0])
        (d0 / "metrics.json").write_text(json.dumps(
            {"iter": 0, "rms": wf0[1]["rms"], "pv": wf0[1]["diff"],
             "z_norm": float(np.linalg.norm(w0)), "w_stats": wf0[1],
             "slm_shift": [slm.shift_x, slm.shift_y], "phase_radius": r_used,
             "note": "内部参考下的矫正前像差 (piston 置零)"},
            indent=2, ensure_ascii=False), encoding="utf-8")

    best = {"rms": wf0[1]["rms"], "pv": wf0[1]["diff"],
            "z_norm": float(np.linalg.norm(w0)), "model_ratio": float("nan"),
            "iter": 0, "coeffs": np.zeros(len(modes)), "w": w0.copy()}
    best_score = history[0]["target_error"] if tracking else best["rms"]
    for it in range(1, n_iter + 1):
        w = history[-1]["w"]
        c_total = leak * c_total - gain * (pinv @ (w - target))
        c_total = np.clip(c_total, -limit_amp, limit_amp)
        coeffs = {nm_of(m): float(c_total[i]) for i, m in enumerate(modes)
                  if abs(c_total[i]) > 1e-4}
        if not coeffs:
            click.echo(f"   [iter {it}] 反解系数全为 0, 停止")
            break
        # ⚠️ 单位: c_total 是**波长 (λ)** (来自 pinv @ w, w 为 λ), 而
        # `make_phase`/`generate_zernike_polynomial` 的系数单位是**弧度** →
        # 必须 ×2π 才能把"λ 的相位"正确加载 (曾漏此换算, 实测响应仅预测的 28%,
        # 即被缩小 2π = 6.28×)。debug 落盘的 coeffs_lam.npy 仍是 λ 单位。
        coeffs_rad = {nm: v * 2.0 * np.pi for nm, v in coeffs.items()}
        # 加载到 SLM 的 Zernike 系数必须**正负都有** (像差有正负分量, 矫正也应有);
        # 若全同号 → 矩阵符号/标定有误, 在此显式暴露。
        n_pos = int((c_total > 1e-4).sum())
        n_neg = int((c_total < -1e-4).sum())
        click.echo(f"   [iter {it}] 加载 SLM 系数: 正 {n_pos} / 负 {n_neg} / 零 "
                   f"{len(modes) - n_pos - n_neg}  |  " +
                   ", ".join(f"[{modes[i]}]{c_total[i]:+.3f}"
                             for i in range(len(modes)) if abs(c_total[i]) > 1e-3))
        phase = make_phase(ph, coeffs_rad, r_used)
        show_phase(slm, phase, extra_sleep)
        z = measure_zernike(wfs, n_avg, WFS_ZERNIKE_ORDER)
        wf = measure_wavefront(wfs, n_avg)
        if z is None or wf is None:
            click.echo(f"   [iter {it}] 测量失败, 停止")
            break
        wi = um_to_waves(z[1:])
        # 同 w0: piston 槽位是参考平面偏置, 其响应行被平移污染 → 逐轮同样置零,
        # 否则后续迭代 pinv @ w 会通过 piston 行污染 c_total。
        wi[0] = 0.0
        rms = wf[1]["rms"]
        # 模型自检: 预测 ||w_prev + M·c|| 必须与实测 ||wi|| 一致。
        # 若不符 (比值偏离 1) → 矩阵单位/符号/覆盖有问题 (实测曾因矩阵用 µm 而矫正用 λ
        # 导致系数被放大 1.88×, 此自检可直接暴露)。
        w_prev = history[-1]["w"]
        # leak=1 时 c_total 是累计总系数, w_prev 已含上一次的 c_prev;
        # 预测只应叠加本轮增量 Δc = c_total − c_prev。
        delta_c = c_total - c_prev
        pred_norm = float(np.linalg.norm(w_prev + control_matrix @ delta_c))
        meas_norm = float(np.linalg.norm(wi))
        ratio = pred_norm / meas_norm if meas_norm > 0 else float("nan")
        flag = "" if 0.7 <= ratio <= 1.4 else "  <== 模型/实测不符, 检查单位/符号!"
        change = (f"目标误差 {np.linalg.norm(wi - target):.4f}λ" if tracking else
                  f"改善 {100 * (1 - rms / wf0[1]['rms']):.1f}%" if wf0[1]["rms"] else "基线RMS为零")
        click.echo(f"   [iter {it}] RMS={rms:.4f}λ, PV={wf[1]['diff']:.4f}λ, "
                   f"|w|={np.linalg.norm(wi):.4f}λ  "
                   f"({change})")
        click.echo(f"   [iter {it}] 模型自检: 预测|w|={pred_norm:.4f}λ vs "
                   f"实测{meas_norm:.4f}λ (比 {ratio:.2f}){flag}")
        if flag:
            logger.warning("模型自检失败: 预测 |w|={:.4f} vs 实测 {:.4f} (比 {:.2f})",
                           pred_norm, meas_norm, ratio)
        history.append({"iter": it, "rms": rms, "pv": wf[1]["diff"],
                        "z_norm": float(np.linalg.norm(wi)),
                        "pred_z_norm": pred_norm, "model_ratio": ratio, "w": wi})
        c_prev = c_total.copy()
        if progress is not None:
            progress(it, n_iter)
        score = rms
        if tracking:
            score = float(np.linalg.norm(wi - target))
            history[-1]["target_error"] = score
        if score < best_score:
            best_score = score
            best = {"rms": rms, "pv": wf[1]["diff"],
                    "z_norm": float(np.linalg.norm(wi)),
                    "model_ratio": ratio, "iter": it,
                    "coeffs": c_total.copy(), "w": wi.copy()}
        if debug_dir is not None:
            d = debug_dir / f"iter{it}"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "w_lam.npy", wi)
            np.save(d / "wavefront.npy", wf[0])
            np.save(d / "coeffs_lam.npy", c_total)
            (d / "metrics.json").write_text(json.dumps(
                {"iter": it, "rms": rms, "pv": wf[1]["diff"],
                 "z_norm": float(np.linalg.norm(wi)),
                 "pred_z_norm": pred_norm, "model_ratio": ratio,
                 "coeffs": {str(nm_of(m)): float(c_total[i])
                            for i, m in enumerate(modes)},
                 "w_stats": wf[1], "slm_shift": [slm.shift_x, slm.shift_y],
                 "phase_radius": r_used, "gain": gain, "leak": leak,
                 "n_modes_valid": int((np.abs(c_total) > 1e-4).sum())},
                indent=2, ensure_ascii=False), encoding="utf-8")
            if save_phase:
                np.save(d / "phase_gray.npy", slm.create_phase_from_array(phase))

    # 回显最佳一轮相位并复测: 导出的 coeffs 必须是实测最好那组,
    # 而不是最后一次迭代 (迭代可能因增益过大而发散)。
    best_rad = {nm_of(m): float(best["coeffs"][i]) * 2.0 * np.pi
                for i, m in enumerate(modes) if abs(best["coeffs"][i]) > 1e-4}
    show_phase(slm, make_phase(ph, best_rad, r_used), extra_sleep)
    wf_best = measure_wavefront(wfs, n_avg)
    z_best = measure_zernike(wfs, n_avg, WFS_ZERNIKE_ORDER)
    if wf_best is not None and z_best is not None:
        best["rms"] = wf_best[1]["rms"]
        best["pv"] = wf_best[1]["diff"]
        best["w"] = um_to_waves(z_best[1:])
        best["w"][0] = 0.0
        best["z_norm"] = float(np.linalg.norm(best["w"]))
    improvement = ""
    if not tracking and wf0[1]["rms"]:
        improvement = f"({100 * (1 - best['rms'] / wf0[1]['rms']):.1f}%) "
    click.echo(f"   最佳: RMS {wf0[1]['rms']:.4f} → {best['rms']:.4f}λ "
               f"{improvement}"
               f"[iter {best['iter']}, gain={gain}, leak={leak}]")
    target_metrics = {}
    if tracking:
        target_metrics = {"target_lam": target.tolist(),
                          "before_target_error": history[0]["target_error"],
                          "after_target_error": float(np.linalg.norm(best["w"] - target))}
    return {**target_metrics, "before_rms": wf0[1]["rms"], "after_rms": best["rms"],
            "before_pv": wf0[1]["diff"], "after_pv": best["pv"],
            "before_z_norm": float(np.linalg.norm(w0)),
            "after_z_norm": best["z_norm"],
            "coeffs": {str(nm_of(m)): float(best["coeffs"][i])
                       for i, m in enumerate(modes)},
            "best_iter": best["iter"], "best_model_ratio": best["model_ratio"],
            "w_before": w0.tolist(), "w_after": best["w"].tolist(),
            "history": [{k: v for k, v in h.items() if k != "w"} for h in history],
            "n_iter": n_iter, "gain": gain, "leak": leak}


# ─────────────────────────── CLI ───────────────────────────

def _parse_grid(text: str, fallback: float) -> list[float]:
    """解析逗号分隔的浮点网格; 留空回退到单值 fallback。"""
    vals = [float(v) for v in text.split(",") if v.strip()]
    return vals or [float(fallback)]


def coeffs_lam_from_result(cl: dict[str, Any], modes: list[int]) -> dict[tuple[int, int], float]:
    """把 ``closed_loop_correct`` 的最佳结果还原成 ``(n, m) → λ`` 系数字典.

    结果里 ``coeffs`` 的键是 ``str((n, m))`` 而非模式整数; 曾按整数下标访问
    导致全流程末段 ``KeyError: 0`` 并在写报告/导出前中断。
    """
    raw = cl.get("coeffs") or {}
    return {nm: float(raw.get(str(nm), 0.0)) for nm in (nm_of(m) for m in modes)}


@dataclass
class ZernikeCorrectionParams:
    stage: Annotated[
        str,
        option("--stage", type=click.Choice(["all", "auto", "matrix", "closed"]),
               show_default=True, help="执行阶段"),
    ] = "all"
    slm_number: Annotated[int, option("--slm-number", show_default=True)] = 1
    slm_wavelength: Annotated[int, option("--slm-wavelength", show_default=True)] = 532
    wfs_exposure_ms: Annotated[
        float, option("--wfs-exposure-ms", show_default=True)
    ] = DEFAULT_EXPOSURE_MS
    wfs_order: Annotated[
        int, option("--wfs-order", show_default=True)
    ] = WFS_ZERNIKE_ORDER
    n_max: Annotated[
        int, option("--n-max", show_default=True, help="SLM 模式最大阶数")
    ] = 4
    n_avg: Annotated[
        int, option("--n-avg", show_default=True, help="WFS 多帧平均")
    ] = 3
    settle_extra_s: Annotated[
        float,
        option("--settle-extra-s", show_default=True,
               help="像素翻转估算之外的冗余等待 (s)"),
    ] = SETTLE_REDUNDANCY_S
    radius_factor: Annotated[
        str,
        option("--radius-factor", show_default=True,
               help="扫描半径 = 光束半径 × 该列表 (默认避开 1.0×: R≈光束半径时大振幅击穿拟合)"),
    ] = "1.5,2.0"
    radii: Annotated[
        str | None,
        option("--radii", help="直接指定扫描半径 px (逗号分隔, 覆盖 --radius-factor)"),
    ] = None
    amps: Annotated[
        str, option("--amps", show_default=True, help="幅度 rad 列表 (各测 ±)")
    ] = "2,5,10"
    outlier_factor: Annotated[
        float,
        option("--outlier-factor", show_default=True,
               help="逐点异常剔除: 同组 |resp| 偏离中位数超过该倍数则剔除"),
    ] = 3.0
    coverage_tol: Annotated[
        int,
        option("--coverage-tol", show_default=True,
               help="统一半径选择: 覆盖度容差内取最小 R (实测 R=300 优于 R=400 条件数 5×)"),
    ] = 1
    pupil_scale: Annotated[
        float,
        option("--pupil-scale", show_default=True,
               help="WFS 光瞳直径 = optimize_pupil() × 该比例, 再写回 pupil (SDK 直径 0.1~10.0mm)"),
    ] = 1.15
    mask_threshold: Annotated[
        float,
        option("--mask-threshold", show_default=True,
               help="缺光子孔径掩码强度阈值比例 (0=不掩码, 典型 0.2-0.4)"),
    ] = 0.3
    edge_clip: Annotated[
        int,
        option("--edge-clip", show_default=True,
               help="缺光掩码边缘裁掉的透镜行/列数 (0=不裁)"),
    ] = 1
    slm_max_radius: Annotated[
        float,
        option("--slm-max-radius", show_default=True,
               help="SLM 矩阵半径自动探测上限 (px)"),
    ] = 600.0
    radius_scan: Annotated[
        str,
        option("--radius-scan", show_default=True, help="阶段1 半径诊断扫描列表 px"),
    ] = "120,200,300,450,600"
    n_iter: Annotated[
        int, option("--n-iter", show_default=True, help="闭环迭代轮数")
    ] = 3
    gain: Annotated[
        float, option("--gain", show_default=True, help="闭环增益")
    ] = 0.8
    leak: Annotated[
        float, option("--leak", show_default=True,
                      help="闭环积分保持因子 (1=累积, <1=向零泄漏)")
    ] = 1.0
    gain_grid: Annotated[
        str, option("--gain-grid",
                    help="闭环增益择优列表 (逗号分隔, 留空则只用 --gain)")
    ] = "0.5,0.8,1.0"
    leak_grid: Annotated[
        str, option("--leak-grid",
                    help="闭环泄漏择优列表 (逗号分隔, 留空则只用 --leak)")
    ] = ""
    flat_rms_tol: Annotated[
        float, option("--flat-rms-tol", show_default=True,
                      help="纯平参考 RMS 容差 (λ), 需高于 WFS 质心噪声底")
    ] = DEFAULT_FLAT_RMS_TOL_LAM
    quick: Annotated[
        bool, option("--quick", is_flag=True, help="快速模式 (单尺寸/单幅度)")
    ] = False
    save_phase: Annotated[
        bool,
        option("--save-phase", is_flag=True,
               help="debug: 额外保存每轮实际上屏 uint16 灰度相位 (npy, 每张 ~4.6MB)"),
    ] = False
    export_correction: Annotated[
        bool,
        option("--export-correction/--no-export-correction", show_default=True,
               help="导出可复原的矫正相位 CSV (驱动 Santec.save_phase_to_csv; "
                    "文件名含 序列号/波长/shift/半径/时间 + sidecar JSON 元数据)"),
    ] = True
    export_dir: Annotated[
        str, option("--export-dir", show_default=True, help="矫正相位导出目录")
    ] = "data/slm_corrections"
    output_dir: Annotated[
        str, option("-o", "--output-dir", show_default=True)
    ] = "data/zernike_correction"
    restore_from: Annotated[
        str | None,
        option("--restore-from",
               help="从导出的 sidecar JSON 复原最佳相位到 SLM (跳过标定与闭环)"),
    ] = None
    restore_ref: Annotated[
        str | None,
        option("--restore-ref",
               help="复原相位时同时加载该 .ref 参考备份并用 WFS 校验"),
    ] = None


def load_correction_csv(sidecar_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """读取导出的弧度相位 CSV 与 sidecar 元数据 (纯离线, 便于单测).

    CSV 首行为 ``Y/X,0,1,...`` 表头, 数据每行首列为 Y 索引, 后 1920 列为弧度值。
    """
    sidecar = Path(sidecar_path)
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    csv_p = Path(meta["csv_file"])
    if not csv_p.is_absolute():
        csv_p = sidecar.parent / csv_p
    phase = np.loadtxt(csv_p, delimiter=",", skiprows=1,
                       usecols=range(1, PANEL_W + 1), dtype=np.float64)
    if phase.shape != (PANEL_H, PANEL_W) or not np.isfinite(phase).all():
        raise ValueError(f"相位 CSV 形状/数值非法: {csv_p} shape={phase.shape}")
    return phase, meta


def restore_correction(params: ZernikeCorrectionParams) -> int:
    """从导出的 sidecar/CSV 复原最佳矫正相位到 SLM.

    导出 CSV 数据区是弧度相位, 不含 shift; 复原须先按 sidecar 设置
    ``shift_x/shift_y`` 再调用 ``slm.display_phase``, 否则光斑中心错位。
    """
    sidecar = Path(params.restore_from)
    phase, meta = load_correction_csv(sidecar)
    sx, sy = int(meta["shift_x"]), int(meta["shift_y"])
    wl_nm = int(meta.get("wavelength_nm") or params.slm_wavelength)
    slm = Santec(slm_number=params.slm_number, wavelength=wl_nm,
                 video_mode=0)
    wfs: ThorlabWFS | None = None
    try:
        slm.open()
        slm.set_shift(sx, sy)
        slm.display_phase(phase)
        slm.save_config()
        click.echo(f"[OK] 已复原相位: shift=({sx},{sy}), "
                   f"R={meta['zernike_radius_px']}, CSV={meta['csv_file']}")
        if params.restore_ref:
            wfs = ThorlabWFS(exposure_time=params.wfs_exposure_ms,
                             use_custom_ref=False)
            wfs.open()
            ok_ref = wfs.load_user_ref(params.restore_ref)
            wfs.take_image(n_sample=1, dynamicNoiseCut=True)
            wfs.pupil = wfs.optimize_pupil()
            # 闭环残差用 WFS 内部参考度量 (见 closed_loop_correct),
            # .ref 备份只用于保持平场参考文件与历史运行一致。
            wfs.set_ref_plane(custom=False)
            measured = measure_wavefront(wfs, params.n_avg)
            st = measured[1] if measured else {}
            click.echo(f"[OK] 参考复原={ok_ref}, 内部参考校验 "
                       f"RMS={st.get('rms', float('nan')):.4f}λ, "
                       f"PV={st.get('diff', float('nan')):.4f}λ")
            out = Path(params.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            rec = {"sidecar": str(sidecar),
                   "csv": str(sidecar.parent / meta["csv_file"]),
                   "shift_x": sx, "shift_y": sy,
                   "zernike_radius_px": meta["zernike_radius_px"],
                   "ref_backup": str(params.restore_ref), "ref_ok": bool(ok_ref),
                   "ref_plane": "internal", "wavefront_stats": st}
            (out / f"restore_check_{ts}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as e:
        logger.exception("复原失败")
        click.echo(f"[FAIL] {type(e).__name__}: {e}")
        return 1
    finally:
        for dev in (wfs, slm):
            try:
                dev.close()
            except Exception:
                pass


@click.command()
@with_params(ZernikeCorrectionParams, kw_name="params")
def main(params: ZernikeCorrectionParams) -> int:
    """SLM Zernike 模式法波前矫正 — 三阶段流程."""
    if params.restore_from:
        return restore_correction(params)
    if params.wfs_exposure_ms > WFS_EXPOSURE_SAFETY_MAX_MS:
        raise click.BadParameter(
            f"WFS 曝光 {params.wfs_exposure_ms}ms > {WFS_EXPOSURE_SAFETY_MAX_MS}ms")
    if not 2 <= params.wfs_order <= 10:
        raise click.BadParameter("--wfs-order 必须在 2..10")

    out = Path(params.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    incr = out / f"raw_scan_{ts}.json"
    dbg = out / f"debug_{ts}"          # 全过程 debug 数据
    dbg.mkdir(parents=True, exist_ok=True)

    modes = [i for i in range(2, (params.n_max + 1) * (params.n_max + 2) // 2 + 1)]
    r_scan = [float(v) for v in params.radius_scan.split(",")]
    amp_list = [float(v) for v in params.amps.split(",")]
    fac_list = [float(v) for v in params.radius_factor.split(",")]
    if params.quick:
        amp_list = [amp_list[0]]

    click.echo("=" * 72)
    click.echo("[SLM Zernike 模式法波前矫正] 三阶段流程 (已按实测优化)")
    click.echo("=" * 72)

    slm = Santec(slm_number=params.slm_number, wavelength=params.slm_wavelength,
                 video_mode=0)
    wfs = ThorlabWFS(exposure_time=params.wfs_exposure_ms, use_custom_ref=False)
    ph = PatternHelper(resolution=(PANEL_W, PANEL_H))
    report: dict = {"stage": params.stage, "timestamp": ts}

    try:
        slm.open()
        wfs.open()
        exp = float(wfs.exposure_time)
        require_wfs_exposure_within_safety_ceiling(exp, source="WFS")
        wl, max_gray = slm.get_wavelength_info()
        wfs.take_image(n_sample=1, dynamicNoiseCut=True)
        # pupil 放大 × pupil_scale (默认 1.15) 后写回: optimize_pupil 只计算
        # 不写回, SDK 约束 中心±5.0mm / 直径 0.1~10.0mm (越界仅 warning)。
        cx, cy, dx, dy = wfs.optimize_pupil()
        pupil = (cx, cy, dx * params.pupil_scale, dy * params.pupil_scale)
        wfs.pupil = pupil
        click.echo(f"[OK] SLM #{slm._serial_number} {wl}nm 2π={max_gray}; "
                   f"WFS {wfs.serial_num} exp={exp:.3f}ms "
                   f"pupil=({cx:.3f},{cy:.3f})mm d=({dx:.3f},{dy:.3f})→({pupil[2]:.3f},{pupil[3]:.3f})mm")
        report["device"] = collect_device_info(slm, wfs, params.slm_number)
        _d = report["device"]
        click.echo(f"[OK] 设备参数: SLM #{_d['slm'].get('serial_number')} "
                   f"{_d['slm'].get('wavelength_nm')}nm 2π={_d['slm'].get('two_pi_gray')}gray "
                   f"温度={_d['slm'].get('temperature_c')}°C "
                   f"版本={_d['slm'].get('version')} "
                   f"矫正={_d['slm'].get('correction_enabled')}")
        click.echo(f"[OK]            WFS #{_d['wfs'].get('serial_number')} "
                   f"曝光={_d['wfs'].get('exposure_time_ms')}ms "
                   f"pupil={_d['wfs'].get('pupil_center_mm')}mm "
                   f"d={_d['wfs'].get('pupil_diameter_mm')}mm "
                   f"MLA={_d['wfs'].get('mla_name')} "
                   f"{_d['wfs'].get('num_spots_x')}x{_d['wfs'].get('num_spots_y')}")

        # 缺光子孔径自动掩码: 优先由驱动的 build_subaperture_mask 按强度阈值
        # + 边缘裁剪判定 (mask_bool 未记在 driver 统计里, 返回有效子孔径展平索引)。
        # 掩码结果写回 WFS 供后续 wfs_validity / 测量门控使用 (建模时排除缺光子孔径)。
        mask_bool: np.ndarray | None = None
        if params.mask_threshold > 0:
            mask_bool, valid_idx = wfs.build_subaperture_mask(
                n_avg=max(params.n_avg, 3),
                threshold_ratio=params.mask_threshold,
                edge_clip=params.edge_clip)
            wfs.mask_bool = mask_bool          # Python 侧缓存, 供测量/门控读取
            wfs.valid_idx = valid_idx
            click.echo(f"[OK] 缺光掩码: 阈值={params.mask_threshold}, edge_clip={params.edge_clip}, "
                       f"有效子孔径={len(valid_idx)}/{mask_bool.size} "
                       f"({100*len(valid_idx)/mask_bool.size:.1f}%)")

        r_beam = 250.0
        if params.stage in ("all", "auto"):
            r_beam, r_diag = diagnose_beam_radius(slm, wfs, ph, r_scan, 20.0,
                                                  params.n_avg, params.settle_extra_s)
            report["radius_diagnostic"] = r_diag
            sx, sy, sh_scan = calibrate_center_shift(slm, wfs, ph, r_beam, 20.0,
                                                     n_avg=params.n_avg,
                                                     extra_sleep=params.settle_extra_s)
            report["shift_scan"] = sh_scan
            slm.set_shift(sx, sy)
            slm.save_config()
            report["shift"] = [sx, sy]
            report["flat_reference"] = setup_flat_reference(
                slm, wfs, max(params.n_avg, 3), params.settle_extra_s,
                backup_dir=dbg / "refs", flat_rms_tol=params.flat_rms_tol)

        matrix = None
        r_used = r_beam
        if params.stage in ("all", "matrix"):
            if params.radii:
                r_list = [float(v) for v in params.radii.split(",")]
            elif params.quick:
                r_list = [r_beam * fac_list[0]]
            else:
                r_list = [r_beam * f for f in fac_list]
            r_list = [float(np.clip(r, 120, params.slm_max_radius)) for r in r_list]
            matrix, metrics, extra = scan_response_matrix(
                slm, wfs, ph, modes, r_list, amp_list, params.n_avg,
                params.settle_extra_s, incr, params.wfs_order,
                params.outlier_factor, params.coverage_tol)
            variance = np.array(extra.pop("variance", []), dtype=float)
            pts = extra.pop("points", [])
            report["metrics"] = metrics
            report.update(extra)
            # 统一半径: 矩阵与矫正相位必须同半径 (否则 Zernike 归一化不匹配)
            r_used = float(extra["matrix_radius"])
            click.echo(f"   主矩阵半径 = {r_used:.0f}px (统一, 与矫正相位一致)")
            # ---- debug 落盘: 矩阵 (标准 h5 + json) + 逐点诊断 ----
            amp_mid = float(amp_list[len(amp_list) // 2]) if amp_list else 0.0
            save_matrix_debug(dbg, matrix, variance, modes, r_used,
                              report.get("device", {}), report.get("shift"),
                              report.get("flat_reference"), amp_mid, params.n_avg, extra)
            (dbg / "scan_points.json").write_text(
                json.dumps(pts, ensure_ascii=False), encoding="utf-8")
            click.echo(f"   [debug] 逐点诊断: {dbg / 'scan_points.json'} "
                       f"({len(pts)} 点, 含 ±对称性/SNR)")

        if params.stage in ("all", "closed"):
            if matrix is None:
                click.echo("[WARN] 无矩阵, 跳过闭环矫正")
            else:
                gains = _parse_grid(params.gain_grid, params.gain)
                leaks = _parse_grid(params.leak_grid, params.leak)
                combos = [(g, lk) for g in gains for lk in leaks]
                grid: list[dict] = []
                best_cl: dict | None = None
                for gi, (g, lk) in enumerate(combos, 1):
                    if len(combos) > 1:
                        click.echo(f"\n[3] 增益/泄漏择优 {gi}/{len(combos)}: "
                                   f"gain={g}, leak={lk}")
                    cl_dir = (dbg / "closed_loop" if len(combos) == 1
                              else dbg / "closed_loop" / f"g{g:g}_l{lk:g}")
                    cl = closed_loop_correct(
                        slm, wfs, ph, matrix, modes, r_used, params.n_avg,
                        params.settle_extra_s,
                        n_iter=params.n_iter, gain=g, leak=lk,
                        debug_dir=cl_dir, save_phase=params.save_phase)
                    grid.append({
                        "gain": g, "leak": lk,
                        "before_rms": cl["before_rms"],
                        "after_rms": cl["after_rms"],
                        "after_pv": cl["after_pv"],
                        "best_iter": cl["best_iter"],
                        "best_model_ratio": cl["best_model_ratio"],
                        "improvement_pct": float(
                            100 * (1 - cl["after_rms"] / cl["before_rms"]))
                        if cl["before_rms"] > 0 else float("nan"),
                    })
                    if best_cl is None or cl["after_rms"] < best_cl["after_rms"]:
                        best_cl = cl
                cl = best_cl
                if len(combos) > 1:
                    click.echo("\n[3] 择优汇总 (按 after_rms 排序):")
                    for e in sorted(grid, key=lambda x: x["after_rms"]):
                        click.echo(f"   gain={e['gain']:g} leak={e['leak']:g} → "
                                   f"RMS {e['before_rms']:.4f}→{e['after_rms']:.4f}λ "
                                   f"({e['improvement_pct']:.1f}%) "
                                   f"best_iter={e['best_iter']}")
                report["closed_loop_grid"] = grid
                report["closed_loop"] = cl
                # cl["coeffs"] 是 "str((n,m))" → λ 的字典 (见 closed_loop_correct 返回值)
                coeffs_lam = coeffs_lam_from_result(cl, modes)
                coeffs_rad = {nm: v * 2.0 * np.pi for nm, v in coeffs_lam.items()
                              if abs(v) > 1e-4}
                # 让 SLM 停在本轮最佳相位 (下一组闭环迭代会自行清零基线)
                if coeffs_rad:
                    show_phase(slm, make_phase(ph, coeffs_rad, r_used),
                               params.settle_extra_s)

                # ---- 导出可复原的矫正相位 (驱动自带 Santec.save_phase_to_csv) ----
                if params.export_correction:
                    # cl["coeffs"] 单位 λ → ×2π 得弧度 (make_phase 收弧度)
                    if not coeffs_rad:
                        click.echo("[WARN] 矫正系数全为 0, 跳过导出")
                    else:
                        phase_corr = make_phase(ph, coeffs_rad, r_used)
                        dev = report.get("device", {})
                        # shift 以导出时刻 SLM 实际生效值为准 (设备快照采集于标定前)
                        sx_now = int(getattr(slm, "shift_x", 0))
                        sy_now = int(getattr(slm, "shift_y", 0))
                        meta = {
                            "purpose": "Zernike 模式法波前矫正相位 (SLM)",
                            "device": dev,
                            "slm_serial": (dev.get("slm") or {}).get("serial_number"),
                            "wavelength_nm": (dev.get("slm") or {}).get("wavelength_nm"),
                            "shift_x": sx_now,
                            "shift_y": sy_now,
                            "zernike_radius_px": r_used,
                            "coefficients_lam": coeffs_lam,
                            "coefficients_rad": coeffs_rad,
                            "zernike_ordering": ("DLL 顺序 m 枚举 (m=-n..+n), 非标准 Noll: "
                                                 "[5](2,0)defocus [9](3,1)coma "
                                                 "[13](4,0)spherical"),
                            "matrix_h5": str(dbg / "matrix.h5"),
                            "closed_loop": {k: v for k, v in cl.items()
                                            if k not in ("coeffs", "w_before", "w_after")},
                            "reproduce": ("读取本 CSV 数据区为**弧度** → "
                                          "slm.set_shift(shift_x, shift_y) → "
                                          "slm.display_phase(phase_rad); "
                                          "GUI 加载请用同目录 *_gray10.csv (0..1023 灰度)"),
                        }
                        csv_p, json_p = export_correction_csv(
                            slm, phase_corr, meta, out_dir=params.export_dir, prefix="slm_corr")
                        gray_p = gray_correction_csv_path(csv_p)
                        click.echo(f"[OK] 矫正相位已导出: {csv_p}")
                        click.echo(f"[OK]   灰度CSV已导出: {gray_p}")
                        click.echo(f"[OK]   元数据 sidecar: {json_p}")
                        report["correction_export"] = {"csv": str(csv_p),
                                                       "gray_csv": str(gray_p),
                                                       "json": str(json_p)}

        if not report.get("correction_export"):
            slm.display_data(flat_gray())

    except Exception as e:  # policy: whole correction flow: SLM/WFS open, the exposure ceiling's ValueError, SDK reads and WFS measurement all live in here, so the failure type belongs to the driver; the contract is [FAIL] plus exit 1
        logger.exception("流程失败")
        click.echo(f"[FAIL] {type(e).__name__}: {e}")
        return 1
    finally:
        for dev in (wfs, slm):
            try:
                dev.close()
            except Exception:  # policy: teardown: attempt every close; the citation on this very line is the point -- the guard statement must stay put
                pass

    rp = out / f"report_{ts}.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    # ---- debug manifest: 列出全过程产物 ----
    files = sorted(str(p.relative_to(out)) for p in dbg.rglob("*") if p.is_file())
    (dbg / "manifest.json").write_text(json.dumps({
        "timestamp": ts, "stage": params.stage,
        "report": rp.name, "raw_scan": incr.name, "debug_dir": dbg.name,
        "files": files,
        "notes": [
            "matrix.h5 / matrix.json: 响应矩阵 (λ/λ, 行 0..65 ↔ DLL [1..66]) "
            "+ pinv + 列范数 + cond",
            "scan_points.json: 逐点 ±推拉诊断 (diff/sym 向量, SNR vs 基线, valid_ratio)",
            "closed_loop/iter0_before/: 内部参考下的矫正前像差 (w_lam.npy, wavefront.npy)",
            "closed_loop/iterN/: w_lam.npy, wavefront.npy, coeffs_lam.npy, metrics.json "
            "(含模型自检 model_ratio)",
            "--save-phase 时额外含 phase_gray.npy (实际上屏 uint16 灰度)",
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"\n[OK] 报告: {rp}")
    click.echo(f"[OK] 原始扫描: {incr}")
    click.echo(f"[OK] debug 目录: {dbg} ({len(files)} 个文件)")
    click.echo("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
