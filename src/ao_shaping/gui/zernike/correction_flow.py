"""WFS 校正 SLM 的后台流程编排与硬件写入去重（延迟导入驱动与工具）。

:class:`PhaseWriteGate` / :class:`DeduplicatingSLM` 跳过连续完全相同的写入；
:func:`run_correction_flow` 按阶段调用
``ao_shaping.tools.wfs.zernike_correction`` 的阶段函数。模块导入本身不加载
驱动、不加载工具、不打开设备；:func:`create_slm` 固定内存模式，DVI 禁用。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from ao_shaping.gui.zernike.correction_config import (
    SLM_PANEL_H,
    SLM_PANEL_W,
    SLM_VIDEO_MODE,
    WFS_EXPOSURE_SAFETY_MAX_MS,
    CorrectionRunConfig,
    CorrectionRunResult,
    WFSProbeResult,
    _parse_float_csv,
    parse_target_zernike,
)


class PhaseWriteGate:
    """硬件写去重闸门：连续两次完全相同内容和类型时只放行一次。"""

    def __init__(self) -> None:
        self._last: tuple[str, str] | None = None
        self.applied = 0
        self.skipped = 0

    def admit(self, kind: str, payload: Any) -> bool:
        signature = (kind, _payload_signature(payload))
        if signature == self._last:
            self.skipped += 1
            return False
        self._last = signature
        self.applied += 1
        return True


def _payload_signature(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    import numpy as np

    array = np.ascontiguousarray(np.asarray(payload))
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(array.shape).encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


class DeduplicatingSLM:
    """SLM 写操作薄代理：内容未变的连续写入直接跳过，其余属性委托给真实句柄。"""

    def __init__(self, target: Any, gate: PhaseWriteGate | None = None) -> None:
        self._target = target
        self.gate = gate if gate is not None else PhaseWriteGate()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def display_phase(self, phase: Any, *args: Any, **kwargs: Any) -> Any:
        if not self.gate.admit("phase", phase):
            logger.debug("跳过重复相位写入：内容与上一次写入相同")
            return None
        return self._target.display_phase(phase, *args, **kwargs)

    def display_data(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        if not self.gate.admit("data", data):
            logger.debug("跳过重复图案写入：内容与上一次写入相同")
            return None
        return self._target.display_data(data, *args, **kwargs)

    def set_shift(self, x: int, y: int, *args: Any, **kwargs: Any) -> Any:
        if not self.gate.admit("shift", f"{int(x)},{int(y)}"):
            logger.debug("跳过重复平移写入：shift 与上一次相同")
            return None
        return self._target.set_shift(x, y, *args, **kwargs)


# ─────────────────────────── 实际校正流程（延迟导入） ───────────────────────────


def create_slm(cfg: CorrectionRunConfig) -> Any:
    """按内存模式创建 SLM 句柄；DVI 模式禁用。"""
    if SLM_VIDEO_MODE != 0:
        raise RuntimeError("SLM DVI 模式已禁用，仅允许内存模式")
    from ao_shaping.drivers.slm import Santec

    return Santec(
        slm_number=cfg.slm_number,
        wavelength=cfg.slm_wavelength,
        video_mode=SLM_VIDEO_MODE,
    )


def _default_device_factory(cfg: CorrectionRunConfig) -> tuple[Any, Any, Any]:
    from ao_shaping.drivers.wfs import ThorlabWFS
    from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

    slm = create_slm(cfg)
    wfs = ThorlabWFS(exposure_time=cfg.wfs_exposure_ms, use_custom_ref=False)
    ph = PatternHelper(resolution=(SLM_PANEL_W, SLM_PANEL_H))
    return slm, wfs, ph


def _close_devices(opened: list[tuple[str, Any]]) -> None:
    for name, device in reversed(opened):
        try:
            device.close()
        except Exception as exc:  # policy: 释放路径必须逐台尝试，单台 close 失败只记录、不覆盖主流程结果
            logger.warning("关闭 {} 失败: {}", name, exc)


def auto_exposure_flow(
    exposure_ms: float, *, wfs_factory: Callable[..., Any] | None = None
) -> tuple[float, float, float]:
    """仅连接WFS，返回安全曝光、驱动建议曝光（ms）和建议增益。"""
    if wfs_factory is None:
        from ao_shaping.drivers.wfs import ThorlabWFS

        wfs_factory = ThorlabWFS
    wfs = wfs_factory(exposure_time=exposure_ms, use_custom_ref=False)
    try:
        wfs.open()
        raw, gain = wfs.optimize_exposure_time_and_gain()
        if not math.isfinite(raw) or raw <= 0 or not math.isfinite(gain):
            raise ValueError("WFS返回的曝光或增益无效")
        safe = min(max(raw, 0.002), WFS_EXPOSURE_SAFETY_MAX_MS)
        return safe, raw, gain
    finally:
        wfs.close()


def probe_wfs_wavefront_flow(
    exposure_ms: float,
    *,
    n_avg: int = 1,
    log: Callable[[str], None] | None = None,
    wfs_factory: Callable[..., Any] | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> WFSProbeResult:
    """复原后只打开 WFS，读取实时残余波前 RMS/PV（λ，内部参考）。

    与离线基线分开统计：本函数只负责真机实时读数；任何设备异常都转成
    ``ok=False`` 结果并由页面弹窗提示，不在这里静默吞掉。
    """
    exp = float(exposure_ms)
    avg = max(1, int(n_avg))

    def emit(message: str) -> None:
        logger.info(message)
        if log is not None:
            log(message)

    if (
        not math.isfinite(exp)
        or exp < 0.002
        or exp > WFS_EXPOSURE_SAFETY_MAX_MS
    ):
        return WFSProbeResult(
            ok=False,
            error=(
                f"WFS 曝光 {exp:g} ms 超出安全范围 "
                f"[0.002, {WFS_EXPOSURE_SAFETY_MAX_MS}] ms"
            ),
            exposure_ms=exp,
            n_avg=avg,
        )
    if wfs_factory is None:
        from ao_shaping.drivers.wfs import ThorlabWFS

        wfs_factory = ThorlabWFS
    wfs: Any | None = None
    opened = False
    try:
        wfs = wfs_factory(exposure_time=exp, use_custom_ref=False)
        opened = True
        if progress is not None:
            progress(15, "打开 WFS")
        wfs.open()
        emit(f"WFS 已打开（曝光 {exp:.3f} ms，平均 {avg} 帧），读取实时波前…")
        if progress is not None:
            progress(50, "读取实时波前")
        wfs.set_ref_plane(custom=False)
        from ao_shaping.tools.zernike.common import measure_wavefront

        measured = measure_wavefront(wfs, avg)
        if measured is None:
            raise RuntimeError("WFS 未返回有效波前数据")
        _wavefront, stats = measured
        rms = float(stats.get("rms", float("nan")))
        pv = float(stats.get("diff", float("nan")))
        if not math.isfinite(rms) or not math.isfinite(pv):
            raise RuntimeError("WFS 波前 RMS/PV 非有限值")
        if progress is not None:
            progress(100, "读取完成")
        return WFSProbeResult(
            ok=True,
            rms_lam=rms,
            pv_lam=pv,
            exposure_ms=exp,
            n_avg=avg,
        )
    except Exception as exc:  # policy: 设备/读取异常需保留给页面弹窗，线程不静默
        message = f"{type(exc).__name__}: {exc}"
        emit(f"WFS 实时波前读取失败：{message}")
        return WFSProbeResult(
            ok=False,
            error=message,
            exposure_ms=exp,
            n_avg=avg,
        )
    finally:
        if opened and wfs is not None:
            try:
                wfs.close()
            except Exception as exc:  # policy: 关闭失败只记录，不覆盖主结果
                logger.warning("关闭 WFS 失败: {}", exc)


def restore_correction_flow(
    sidecar_path: str | Path,
    *,
    slm_number: int | None = None,
    log: Callable[[str], None] | None = None,
    slm_factory: Callable[[int, int], Any] | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> CorrectionRunResult:
    """把导出的最佳矫正相位复原到 SLM（只打开 SLM，不打开 WFS）。

    按 sidecar 的 ``shift_x/shift_y`` 先设置中心偏移，再下发弧度相位 CSV 并
    保存配置；无论成功与否都在 ``finally`` 中关闭 SLM。``slm_factory`` 与
    ``log`` 仅用于测试注入。
    """
    logs: list[str] = []

    def emit(message: str) -> None:
        logs.append(message)
        logger.info(message)
        if log is not None:
            log(message)

    opened: tuple[str, Any] | None = None
    result: CorrectionRunResult
    try:
        from ao_shaping.tools.wfs import zernike_correction as zc

        sidecar = Path(sidecar_path)
        emit(f"读取矫正相位 sidecar：{sidecar}")
        if progress is not None:
            progress(15, "读取矫正相位")
        phase, meta = zc.load_correction_csv(sidecar)
        sx, sy = int(meta["shift_x"]), int(meta["shift_y"])
        wl_nm = int(meta.get("wavelength_nm") or 1064)
        radius = meta.get("zernike_radius_px")
        radius_px = float(radius) if radius is not None else 0.0
        device_meta = meta.get("device")
        slm_meta = device_meta.get("slm") if isinstance(device_meta, Mapping) else None
        if not isinstance(slm_meta, Mapping):
            slm_meta = {}
        number = slm_number
        if number is None:
            raw_number = slm_meta.get("slm_number")
            number = int(raw_number) if raw_number is not None else 0
        if number < 1:
            raise ValueError("无法确定 SLM 编号：sidecar 未记录且未显式指定")
        emit(
            f"目标设备：SLM #{number} @ {wl_nm} nm；shift=({sx}, {sy})；"
            f"R={radius_px:g} px；相位形状 {tuple(int(v) for v in phase.shape)}"
        )
        if slm_factory is None:
            slm = create_slm(
                CorrectionRunConfig(slm_number=number, slm_wavelength=wl_nm)
            )
        else:
            slm = slm_factory(number, wl_nm)
        opened = ("SLM", slm)
        slm.open()
        emit("SLM 已打开（内存模式）")
        if progress is not None:
            progress(55, "下发矫正相位")
        slm.set_shift(sx, sy)
        slm.display_phase(phase)
        slm.save_config()
        emit("已设置中心偏移、下发最佳矫正相位并保存配置")
        if progress is not None:
            progress(90, "保存配置")
        result = CorrectionRunResult(
            ok=True,
            stage="restore",
            summary={
                "slm_number": number,
                "wavelength_nm": wl_nm,
                "shift": (sx, sy),
                "zernike_radius_px": radius_px,
                "phase_range_rad": (float(phase.min()), float(phase.max())),
            },
            report_path=str(sidecar),
            hardware_writes=3,
        )
    except Exception as exc:  # policy: 复原失败也要把错误回传页面，并确保设备被释放
        logger.exception("复原最佳矫正相位失败: {}", exc)
        emit(f"复原失败：{type(exc).__name__}: {exc}")
        result = CorrectionRunResult(
            ok=False,
            stage="restore",
            error=f"{type(exc).__name__}: {exc}",
            report_path=str(sidecar_path),
        )
    finally:
        if opened is not None:
            name, handle = opened
            try:
                handle.close()
                emit(f"{name} 已关闭")
            except Exception as exc:  # policy: 关闭失败只记录，不覆盖主流程结果
                logger.warning("关闭 {} 失败: {}", name, exc)
                emit(f"警告：关闭 {name} 失败：{type(exc).__name__}: {exc}")
    result.log = tuple(logs)
    if progress is not None:
        progress(100, "完成")
    return result


def _execute_correction_flow(
    cfg: CorrectionRunConfig,
    emit: Callable[[str], None],
    logs: list[str],
    device_factory: Callable[[CorrectionRunConfig], tuple[Any, Any, Any]] | None,
    prior_matrix: Any | None,
    prior_radius: float | None,
    progress: Callable[[int, str], None] | None = None,
) -> CorrectionRunResult:
    import numpy as np

    from ao_shaping.tools.wfs import zernike_correction as zc
    from ao_shaping.tools.zernike import common as zcommon

    out = Path(cfg.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    incr = out / f"raw_scan_{ts}.json"
    dbg = out / f"debug_{ts}"
    dbg.mkdir(parents=True, exist_ok=True)

    modes = list(range(2, (cfg.n_max + 1) * (cfg.n_max + 2) // 2 + 1))
    needs_matrix = cfg.stage in ("all", "matrix")
    needs_flat = cfg.stage in ("all", "auto")
    r_scan = (
        _parse_float_csv(cfg.radius_scan, field_name="半径诊断扫描")
        if needs_flat
        else []
    )
    amp_list: list[float] = []
    fac_list: list[float] = []
    if needs_matrix:
        amp_list = _parse_float_csv(cfg.amps, field_name="扫描幅度")
        fac_list = _parse_float_csv(cfg.radius_factor, field_name="半径系数")
        if cfg.quick:
            amp_list = [amp_list[0]]

    gate = PhaseWriteGate()
    def emit_progress(pct: int, label: str) -> None:
        if progress is not None:
            progress(pct, label)

    opened: list[tuple[str, Any]] = []
    report: dict[str, Any] = {"stage": cfg.stage, "timestamp": ts}
    summary: dict[str, Any] = {"stage": cfg.stage, "n_max": cfg.n_max}
    matrix: Any | None = None
    r_used = 250.0
    matrix_for_closed: Any | None = None
    r_for_closed: float | None = None
    correction_coeffs: dict[tuple[int, int], float] | None = None
    wfs_w_before: list[float] | None = None
    wfs_w_after: list[float] | None = None

    factory = device_factory or _default_device_factory
    slm_raw, wfs, ph = factory(cfg)
    slm = DeduplicatingSLM(slm_raw, gate)
    opened.append(("SLM", slm))
    opened.append(("WFS", wfs))
    try:
        slm.open()
        wfs.open()

        exp = float(wfs.exposure_time)
        zcommon.require_wfs_exposure_within_safety_ceiling(exp, source="WFS")
        wl, max_gray = slm.get_wavelength_info()
        if cfg.stage == "closed" and cfg.matrix_shift is not None:
            if int(wl) != cfg.slm_wavelength:
                raise ValueError("SLM实际波长与所选矩阵不一致")
            slm.set_shift(*cfg.matrix_shift)
            report["shift"] = list(cfg.matrix_shift)
            emit(f"已应用矩阵中心偏移 {cfg.matrix_shift}")
        wfs.take_image(n_sample=1, dynamicNoiseCut=True)
        cx, cy, dx, dy = wfs.optimize_pupil()
        pupil = (cx, cy, dx * cfg.pupil_scale, dy * cfg.pupil_scale)
        wfs.pupil = pupil
        emit(
            f"设备就绪：SLM {int(wl)} nm / 2π={max_gray} 灰度；"
            f"WFS 曝光 {exp:.3f} ms；光瞳 ({pupil[0]:.3f},{pupil[1]:.3f}) mm / "
            f"直径 ({pupil[2]:.3f},{pupil[3]:.3f}) mm"
        )
        report["device"] = zcommon.collect_device_info(slm, wfs, cfg.slm_number)
        emit_progress(8, "设备就绪")

        if cfg.mask_threshold > 0:
            mask_bool, valid_idx = wfs.build_subaperture_mask(
                n_avg=max(cfg.n_avg, 3),
                threshold_ratio=cfg.mask_threshold,
                edge_clip=cfg.edge_clip,
            )
            wfs.mask_bool = mask_bool
            wfs.valid_idx = valid_idx
            emit(
                f"缺光掩码：阈值 {cfg.mask_threshold:g}，边缘裁剪 {cfg.edge_clip}，"
                f"有效子孔径 {len(valid_idx)}/{mask_bool.size}"
            )

        r_beam = 250.0
        if cfg.stage in ("all", "auto"):
            emit_progress(10, "半径诊断")
            r_beam, r_diag = zc.diagnose_beam_radius(
                slm, wfs, ph, r_scan, 20.0, cfg.n_avg, cfg.settle_extra_s
            )
            report["radius_diagnostic"] = r_diag
            emit_progress(15, "中心偏移标定")
            sx, sy, sh_scan = zc.calibrate_center_shift(
                slm,
                wfs,
                ph,
                r_beam,
                20.0,
                n_avg=cfg.n_avg,
                extra_sleep=cfg.settle_extra_s,
            )
            report["shift_scan"] = sh_scan
            slm.set_shift(sx, sy)
            slm.save_config()
            report["shift"] = [int(sx), int(sy)]
            emit_progress(20, "纯平参考")
            flat = zc.setup_flat_reference(
                slm,
                wfs,
                max(cfg.n_avg, 3),
                cfg.settle_extra_s,
                backup_dir=dbg / "refs",
                flat_rms_tol=cfg.flat_rms_tol,
            )
            report["flat_reference"] = flat
            summary["shift"] = [int(sx), int(sy)]
            flat_rms = flat.get("flat_rms_lam")
            summary["flat_rms_lam"] = (
                float(flat_rms) if flat_rms is not None else float("nan")
            )
            flat_pv = flat.get("flat_pv_lam")
            summary["flat_pv_lam"] = (
                float(flat_pv) if flat_pv is not None else float("nan")
            )
            summary["flat_ok"] = bool(flat.get("flat_ok"))
            emit(
                f"定标与纯平参考完成：半径 {float(r_beam):.0f} px，"
                f"shift=({int(sx)},{int(sy)})，纯平 RMS "
                f"{summary['flat_rms_lam']:.4f} λ，"
                f"判定 {'通过' if summary['flat_ok'] else '超阈值'}"
            )
            emit_progress(25, "定标完成")

        r_used = float(r_beam)
        if cfg.stage in ("all", "matrix"):
            if cfg.radii.strip():
                r_list = _parse_float_csv(cfg.radii, field_name="扫描半径")
            elif cfg.quick:
                r_list = [r_beam * fac_list[0]]
            else:
                r_list = [r_beam * factor for factor in fac_list]
            r_list = [float(np.clip(r, 120.0, cfg.slm_max_radius)) for r in r_list]
            matrix, metrics, extra = zc.scan_response_matrix(
                slm,
                wfs,
                ph,
                modes,
                r_list,
                amp_list,
                cfg.n_avg,
                cfg.settle_extra_s,
                incr,
                cfg.wfs_order,
                cfg.outlier_factor,
                cfg.coverage_tol,
                progress=lambda k, total: emit_progress(
                    28 + int(32 * k / max(1, total)), "响应矩阵扫描"
                ),
            )
            variance = np.array(extra.pop("variance", []), dtype=float)
            pts = extra.pop("points", [])
            report["metrics"] = metrics
            report.update(extra)
            r_used = float(extra["matrix_radius"])
            amp_mid = float(amp_list[len(amp_list) // 2]) if amp_list else 0.0
            zc.save_matrix_debug(
                dbg,
                matrix,
                variance,
                modes,
                r_used,
                report.get("device", {}),
                report.get("shift"),
                report.get("flat_reference"),
                amp_mid,
                cfg.n_avg,
                extra,
            )
            (dbg / "scan_points.json").write_text(
                json.dumps(pts, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            summary["matrix_shape"] = [int(matrix.shape[0]), int(matrix.shape[1])]
            summary["matrix_radius"] = r_used
            summary["modes_count"] = len(modes)
            summary["rejected_count"] = len(report.get("rejected") or [])
            emit(
                f"响应矩阵完成：{matrix.shape[0]}×{matrix.shape[1]}，"
                f"统一半径 {r_used:.0f} px，剔除 {summary['rejected_count']} 点"
            )
            emit_progress(60, "响应矩阵完成")

        matrix_for_closed = matrix if matrix is not None else prior_matrix
        r_for_closed = (
            r_used
            if matrix is not None
            else (float(prior_radius) if prior_radius is not None else None)
        )
        if cfg.stage in ("all", "closed"):
            if matrix_for_closed is None:
                if cfg.stage == "closed":
                    raise RuntimeError("无响应矩阵：请先运行响应矩阵扫描或选择全流程")
                emit("无响应矩阵，跳过闭环校正")
            else:
                if r_for_closed is None:
                    raise RuntimeError("缺少响应矩阵半径，无法闭环校正")
                gains = _parse_float_csv(cfg.gain_grid, field_name="增益择优列表") or [
                    cfg.gain
                ]
                leaks = _parse_float_csv(
                    cfg.leak_grid, field_name="保持因子择优列表"
                ) or [cfg.leak]
                combos = [(g, lk) for g in gains for lk in leaks]
                target = parse_target_zernike(cfg.target_zernike)
                score_key = "after_target_error" if target else "after_rms"
                grid: list[dict[str, Any]] = []
                best: dict[str, Any] | None = None
                for gi, (g, lk) in enumerate(combos, 1):
                    if len(combos) > 1:
                        emit(
                            f"闭环择优 {gi}/{len(combos)}：增益 {g:g}，保持因子 {lk:g}"
                        )
                    cl_dir = (
                        dbg / "closed_loop"
                        if len(combos) == 1
                        else dbg / "closed_loop" / f"g{g:g}_l{lk:g}"
                    )
                    item = zc.closed_loop_correct(
                        slm,
                        wfs,
                        ph,
                        matrix_for_closed,
                        modes,
                        r_for_closed,
                        cfg.n_avg,
                        cfg.settle_extra_s,
                        n_iter=cfg.n_iter,
                        gain=g,
                        leak=lk,
                        debug_dir=cl_dir,
                        save_phase=cfg.save_phase,
                        progress=lambda done, total, gi=gi: emit_progress(
                            62
                            + int(
                                26
                                * (
                                    (gi - 1 + (done / max(1, total)))
                                    / max(1, len(combos))
                                )
                            ),
                            "闭环校正",
                        ),
                        **({"target_lam": target} if target else {}),
                    )
                    before = float(item["before_rms"])
                    after = float(item["after_rms"])
                    pct = 100.0 * (1.0 - after / before) if before > 0 else float("nan")
                    grid.append(
                        {
                            "gain": g,
                            "leak": lk,
                            "before_rms": before,
                            "after_rms": after,
                            "after_pv": float(item["after_pv"]),
                            "best_iter": int(item["best_iter"]),
                            "best_model_ratio": item.get("best_model_ratio"),
                            "improvement_pct": pct,
                        }
                    )
                    change = "" if target else f"（{pct:.1f}%）"
                    emit(
                        f"闭环：增益 {g:g} / 保持因子 {lk:g} → RMS "
                        f"{before:.4f} → {after:.4f} λ{change}，"
                        f"最佳轮次 {int(item['best_iter'])}"
                    )
                    if target:
                        grid[-1]["after_target_error"] = item[score_key]
                        emit(
                            f"目标系数误差 {item['before_target_error']:.4f} → {item[score_key]:.4f} λ"
                        )
                    if best is None or item[score_key] < best[score_key]:
                        best = item
                if best is None:
                    raise RuntimeError("闭环校正没有返回结果")
                if target:
                    summary.update(
                        before_target_error=best["before_target_error"],
                        after_target_error=best["after_target_error"],
                    )
                report["closed_loop_grid"] = grid
                report["closed_loop"] = best
                emit_progress(88, "闭环完成")
                correction_coeffs = zc.coeffs_lam_from_result(best, modes)
                wfs_w_before = [float(x) for x in (best.get("w_before") or [])]
                wfs_w_after = [float(x) for x in (best.get("w_after") or [])]
                coeffs_rad = {
                    nm: float(v) * 2.0 * math.pi
                    for nm, v in correction_coeffs.items()
                    if abs(float(v)) > 1e-4
                }
                if coeffs_rad or target:
                    zcommon.show_phase(
                        slm,
                        zcommon.make_phase(ph, coeffs_rad, float(r_for_closed)),
                        cfg.settle_extra_s,
                    )
                if cfg.export_correction:
                    if not coeffs_rad:
                        emit("矫正系数全为 0，跳过导出")
                    else:
                        phase_corr = zcommon.make_phase(
                            ph, coeffs_rad, float(r_for_closed)
                        )
                        dev = report.get("device", {})
                        slm_dev = dev.get("slm") if isinstance(dev, Mapping) else {}
                        if not isinstance(slm_dev, Mapping):
                            slm_dev = {}
                        meta: dict[str, Any] = {
                            "purpose": "Zernike 模式法波前校正相位（SLM）",
                            **({"target_lam": list(target)} if target else {}),
                            "device": dev,
                            "slm_serial": slm_dev.get("serial_number"),
                            "wavelength_nm": slm_dev.get("wavelength_nm"),
                            "shift_x": int(getattr(slm, "shift_x", 0)),
                            "shift_y": int(getattr(slm, "shift_y", 0)),
                            "zernike_radius_px": float(r_for_closed),
                            "coefficients_lam": {
                                str(nm): float(v) for nm, v in correction_coeffs.items()
                            },
                            "coefficients_rad": {
                                str(nm): float(v) for nm, v in coeffs_rad.items()
                            },
                            "zernike_ordering": (
                                "DLL 顺序 m 枚举 (m=-n..+n), 非标准 Noll: "
                                "[5](2,0)defocus [9](3,1)coma [13](4,0)spherical"
                            ),
                            "matrix_h5": str(dbg / "matrix.h5"),
                            "closed_loop": {
                                k: v
                                for k, v in best.items()
                                if k not in ("coeffs", "w_before", "w_after")
                            },
                        }
                        csv_p, json_p = zcommon.export_correction_csv(
                            slm,
                            phase_corr,
                            meta,
                            out_dir=cfg.export_dir,
                            prefix="slm_corr",
                        )
                        gray_p = zcommon.gray_correction_csv_path(csv_p)
                        report["correction_export"] = {
                            "csv": str(csv_p),
                            "gray_csv": str(gray_p),
                            "json": str(json_p),
                        }
                        summary["export_csv"] = str(csv_p)
                        summary["export_gray_csv"] = str(gray_p)
                        summary["export_json"] = str(json_p)
                        emit(f"矫正相位已导出：{csv_p}")
                        emit(f"灰度CSV已导出：{gray_p}")
                before = float(best["before_rms"])
                after = float(best["after_rms"])
                summary.update(
                    {
                        "before_rms": before,
                        "after_rms": after,
                        "after_pv": float(best["after_pv"]),
                        "improvement_pct": (
                            100.0 * (1.0 - after / before)
                            if before > 0
                            else float("nan")
                        ),
                        "best_iter": int(best["best_iter"]),
                        "n_iter": int(cfg.n_iter),
                        "best_model_ratio": best.get("best_model_ratio"),
                        "coeffs_lam": {
                            str(nm): float(v) for nm, v in correction_coeffs.items()
                        },
                        "history": [
                            {
                                "iter": int(h.get("iter", 0)),
                                "rms": float(h["rms"]),
                                "pv": float(h.get("pv", float("nan"))),
                            }
                            for h in (best.get("history") or [])
                            if isinstance(h, Mapping) and "rms" in h
                        ],
                        "gain_combos": len(combos),
                    }
                )

        if not report.get("correction_export"):
            slm.display_data(zcommon.flat_gray())
    finally:
        _close_devices(opened)

    report["log"] = list(logs)
    report_path = out / f"report_{ts}.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    if matrix is not None:
        reuse_matrix: Any | None = matrix
        reuse_radius: float | None = r_used
    elif cfg.stage == "closed" and prior_matrix is not None:
        reuse_matrix = prior_matrix
        reuse_radius = float(prior_radius) if prior_radius is not None else None
    else:
        reuse_matrix = None
        reuse_radius = None

    emit_progress(100, "完成")
    return CorrectionRunResult(
        ok=True,
        stage=cfg.stage,
        summary=summary,
        report=report,
        report_path=str(report_path),
        log=tuple(logs),
        hardware_writes=gate.applied,
        hardware_writes_skipped=gate.skipped,
        matrix=reuse_matrix,
        matrix_radius=reuse_radius,
        modes=tuple(modes),
        correction_coeffs=correction_coeffs,
        wfs_coeffs_before=wfs_w_before,
        wfs_coeffs_after=wfs_w_after,
    )


def run_correction_flow(
    cfg: CorrectionRunConfig,
    *,
    log: Callable[[str], None] | None = None,
    device_factory: Callable[[CorrectionRunConfig], tuple[Any, Any, Any]] | None = None,
    prior_matrix: Any | None = None,
    prior_radius: float | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> CorrectionRunResult:
    """运行一次 WFS 校正 SLM 流程（工作线程入口，延迟导入工具与驱动）。"""
    errors = cfg.validate()
    if errors:
        return CorrectionRunResult(ok=False, stage=cfg.stage, error="；".join(errors))
    logs: list[str] = []

    def emit(message: str) -> None:
        logs.append(message)
        if log is not None:
            log(message)

    try:
        return _execute_correction_flow(
            cfg, emit, logs, device_factory, prior_matrix, prior_radius, progress
        )
    # policy: 后台流程边界必须把驱动/算法异常转为失败结果，避免线程静默死亡
    except Exception as exc:
        logger.exception("WFS 校正流程异常: {}", exc)
        emit(f"失败：{type(exc).__name__}: {exc}")
        return CorrectionRunResult(
            ok=False,
            stage=cfg.stage,
            error=f"{type(exc).__name__}: {exc}",
            log=tuple(logs),
        )
