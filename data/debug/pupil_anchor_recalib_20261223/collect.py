"""调整后光路第七次光瞳与零级锚点复测。单次会话，逐遍执行冻结判据。"""
from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes
from scripts.slm import hwverify_halfplane_20261214 as hp
from scripts.slm import target_phase_inversion_bench_capture_20261211 as bench
from scripts.slm import pupil_recheck_20261222 as pr

ROOT = Path(__file__).resolve().parents[3]
DEBUG = ROOT / 'data/debug'
TASK_DIR = Path(__file__).resolve().parent
ENTRY_EXPOSURE_MS = pr.ENTRY_EXPOSURE_MS
# 2026-12-24 用户明确授权：本车道平场曝光上限上调至 0.15 ms，越出冻结脚本
# scripts/slm/hwverify_halfplane_20261214.py:157 声明的 0.1 ms 任务硬上限；
# 本车道所得 C1–C5b 须在报告中注明未按该冻结上限取得。
LANE_EXPOSURE_CAP_MS = 0.15
EXPOSURE_CAP_MS = LANE_EXPOSURE_CAP_MS
TARGET_PEAK = pr.TARGET_PEAK
OK_LO, OK_HI, SAT_PEAK = pr.OK_LO, pr.OK_HI, pr.SAT_PEAK
LINEAR_R2_MIN = pr.LINEAR_R2_MIN
FLAT = pr.FLAT
ENCODING_SCALE = 993                        # 2026-12-24 晚用户授权：改回旧驱动板，1064nm 下 2π 灰度 993
EXPECTED_SLM_SERIAL = '22030108' # 2026-12-24 晚用户授权：改回旧驱动板编号
HALF_FROZEN = hp.FIRST_ORDER_HALF          # 64：历史冻结窗（主判定并列口径）
HALF_EXPANDED = 128                        # 采集层整改：扩展窗半宽 >=128
HALF_TRACK_SEARCH = 256                    # 跟踪峰搜索半径与尾能量估计窗
CORE_R = 40                                # 零级核心半径（与曝光调档一致）
CHECK_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)  # 平台/归零重复检查插入点
PLATEAU_N = 11                             # 平台下倾诊断取前 11 点（与离线评估一致）
WARMUP_SETTLE_S = 2.0                      # 开相机后首帧前短稳定等待
MIN_FIT_LEVELS = 5                         # 线性窗拟合所需最少有效档位（不放松 R² 判据）


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def energy(frame: np.ndarray, cx: float, cy: float, half: int = HALF_FROZEN) -> float:
    return pr.energy(frame, cx, cy, half)


def total_energy(frame: np.ndarray) -> float:
    return float(frame.sum(dtype=np.float64) - frame.size * np.median(frame))


def core_energy(frame: np.ndarray, xy: tuple[int, int] | list[int]) -> tuple[float, int]:
    x, y = int(xy[0]), int(xy[1])
    h, w = frame.shape
    x0, x1 = max(0, x - CORE_R), min(w, x + CORE_R + 1)
    y0, y1 = max(0, y - CORE_R), min(h, y + CORE_R + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    core = (xx - x) ** 2 + (yy - y) ** 2 <= CORE_R ** 2
    patch = frame[y0:y1, x0:x1]
    return float(patch[core].sum(dtype=np.float64)), int(patch[core].max())


def tracked_peak(frame: np.ndarray, cx: float, cy: float, search: int = HALF_TRACK_SEARCH) -> tuple[float, float]:
    h, w = frame.shape
    x0, x1 = max(0, int(cx) - search), min(w, int(cx) + search + 1)
    y0, y1 = max(0, int(cy) - search), min(h, int(cy) + search + 1)
    patch = frame[y0:y1, x0:x1]
    py, px = np.unravel_index(patch.argmax(), patch.shape)
    return float(x0 + px), float(y0 + py)


def diagnostics(xs: np.ndarray, E: np.ndarray, fit: dict[str, Any], lin: dict[str, Any]) -> dict[str, Any]:
    """仅诊断字段，不做通过门槛；字段定义与离线评估报告一致。"""
    e_lo, e_hi = float(E.min()), float(E.max())
    rng = e_hi - e_lo
    x90, x10 = hp._crossings(xs, E, e_lo + 0.9 * rng, e_lo + 0.1 * rng)
    R_w = (x10 - x90) / 1.4 if np.isfinite(x90) and np.isfinite(x10) else None
    dx = float((xs.max() - xs.min()) / 2.0)
    A = float(fit.get('A') or 0.0)
    c2 = float(fit.get('c2') or 0.0)
    Rq, Rl = float(fit.get('R') or 0.0), float(lin.get('R') or 0.0)
    plateau = E[:min(PLATEAU_N, E.size)]
    slope, intercept = np.polyfit(xs[:plateau.size], plateau, 1) if plateau.size >= 2 else (np.nan, np.nan)
    pred = slope * xs[:plateau.size] + intercept
    corr = float(np.corrcoef(xs[:plateau.size], plateau)[0, 1]) if plateau.size >= 3 else None
    return dict(
        Rrel=float(abs(Rq - Rl) / max(Rq, Rl)) if Rq > 0 and Rl > 0 else None,
        cxdiff=float(abs(fit['cx'] - lin['cx'])) if fit.get('converged') and lin.get('converged') else None,
        abs_c2_dx2_over_A=float(abs(c2) * dx ** 2 / A) if A > 0 else None,
        dx_half_range_px=dx,
        plateau_drop_pct=float(100.0 * (plateau[0] - plateau[-1]) / plateau[0]) if plateau[0] > 0 else None,
        plateau_slope_per_px=float(slope),
        plateau_corr=corr,
        R_quad_over_R_w=float(Rq / R_w) if R_w else None,
        R_lin_over_R_w=float(Rl / R_w) if R_w else None,
        R_w=float(R_w) if R_w else None,
    )


def measure(cam: Any, slm: Any, out: Path, rec: dict[str, Any]) -> None:
    ids = rec['devices'] = dict(
        slm_serial=slm.get_serial_number(), ccd_serial=cam.serial_number,
        wavelength_gray=list(map(int, slm.get_wavelength_info())),
        bit_depth=cam.bit_depth, exposure_range_ms=list(cam.get_exposure_range()), mode='memory',
    )
    baseline = json.loads((TASK_DIR / 'identity_baseline_20261224.json').read_text('utf8'))['devices']
    require(baseline['slm_serial'] == EXPECTED_SLM_SERIAL
            and baseline['wavelength_nm_and_two_pi_gray'] == [1064, ENCODING_SCALE],
            '身份基线记录与现场确认常量不符')
    require(all(ids[k] == baseline[k] for k in ('slm_serial', 'ccd_serial'))
            and ids['wavelength_gray'] == baseline['wavelength_nm_and_two_pi_gray']
            and ids['bit_depth'] == baseline['ccd_bit_depth'],
            '设备身份或位深不符')
    current_ms = ENTRY_EXPOSURE_MS

    def set_ms(ms: float) -> None:
        nonlocal current_ms
        actual = bench._set_exposure(cam, ms)
        require(abs(actual - ms) <= max(1e-4, 0.01 * ms) and actual <= EXPOSURE_CAP_MS,
                f'曝光异常 {ms} -> {actual}')
        current_ms = actual

    def grab(label: str, phase: np.ndarray, ms: float | None = None) -> np.ndarray:
        require(not Path('bench.lock').exists(), '仓库哨兵占用')
        if ms is not None and abs(ms - current_ms) > 1e-9:
            set_ms(ms)
        hp.S2B1._display(slm, phase, ENCODING_SCALE)
        time.sleep(hp.DWELL_S)
        frame = bench._read_frame(cam)
        peak = int(frame.max())
        sat_px = int(hp.S1B._frame_stats(frame, hp.FULL_SCALE)['saturated_px'])
        rec['frames'].append(dict(label=label, utc=hp._iso_full(), exposure_ms=current_ms,
                                  peak=peak, saturated_px=sat_px,
                                  sat_px_sat_level=int(np.count_nonzero(frame >= hp.SAT_LEVEL))))
        np.save(out / f'{label}.npy', frame)
        require(peak < hp.SAT_LEVEL, f'{label} 饱和保护 {peak}')
        if phase is FLAT and not label.startswith('flat_0_') and 'final_ms' in rec['exposure']:
            require(OK_LO <= peak <= OK_HI, f'{label} 定量平场峰值越界 {peak}')
        return frame

    sweep = rec['flat'] = []
    history = rec['exposure'] = dict(start_ms=ENTRY_EXPOSURE_MS, cap_ms=EXPOSURE_CAP_MS,
                                     target_peak=TARGET_PEAK, ok_window=[OK_LO, OK_HI],
                                     warmup=[], history=[])
    # 2026-12-24 用户裁决：光强较稳时段缩窄档位单次重排（方案②，单次不重试）。
    # 当前光强锚点（v6 实测）：0.055 ms 档峰 2917/3119（均值≈3018，线性系数≈54873/ms）。
    # 五档定为 0.040/0.045/0.050/0.053/0.056 ms，预计峰≈2195/2469/2744/2908/3073，
    # 全部落在 2000–3600 定量窗且低于 0.88×FULL_SCALE≈3603 线性上限，不饱和。
    levels = [0.040, 0.045, 0.050, 0.053, 0.056]
    history['levels'] = levels
    # 首档瞬态消除：短稳定等待后先采一对预热平场，不计入线性拟合。
    time.sleep(WARMUP_SETTLE_S)
    set_ms(ENTRY_EXPOSURE_MS)
    for j in range(2):
        wf = grab(f'warmup_{j}', FLAT, ENTRY_EXPOSURE_MS)
        wy, wx = map(int, np.unravel_index(wf.argmax(), wf.shape))
        history['warmup'].append(dict(label=f'warmup_{j}', exposure_ms=ENTRY_EXPOSURE_MS,
                                      peak=int(wf.max()), peak_xy=[wx, wy]))
    core = None
    for i, ms in enumerate(levels):
        set_ms(ms)
        values, peaks = [], []
        for j in range(2):
            frame = grab(f'flat_{i}_{j}', FLAT, ms)
            corner = frame[:128, :128].astype(float)
            bg = float(np.median(corner))
            noise = 10 * 1.4826 * np.median(abs(corner - bg))
            peak = int(frame.max())
            require(noise <= peak <= int(0.88 * hp.FULL_SCALE) and peak > 0, '平场超出线性窗')
            y, x = map(int, np.unravel_index(frame.argmax(), frame.shape))
            if core is None:
                require(peak > 10 * noise, '平场信噪不足')
                rec['zero_xy'] = [x, y]
            ce, _ = core_energy(frame, [x, y])
            values.append(ce)
            peaks.append(peak)
            rec['frames'][-1].update(fwhm_xy_ccd_px=[pr.fwhm(frame[y], x, bg), pr.fwhm(frame[:, x], y, bg)],
                                     noise=float(noise), peak_xy=[x, y])
        sweep.append(float(np.mean(values)))
        history['history'].append(dict(exposure_ms=ms, peak=float(np.mean(peaks)),
                                       peak_pair=peaks, sweep=sweep[-1]))
    final_ms = levels[-1]
    history['final_ms'] = final_ms
    require(len(sweep) >= MIN_FIT_LEVELS, '有效曝光档位不足')
    # 仍用全部有效档位拟合；原 3 档口径仅作并列诊断，不替代新判据。
    exps = np.array([x['exposure_ms'] for x in history['history']])
    arr = np.array(sweep)
    fit = np.polyval(np.polyfit(exps, arr, 1), exps)
    rec['linear_r2'] = float(1 - np.sum((arr - fit) ** 2) / np.sum((arr - np.mean(arr)) ** 2))
    three = [0, len(sweep) // 2, len(sweep) - 1]
    fit3 = np.polyval(np.polyfit(exps[three], arr[three], 1), exps[three])
    rec['linear_r2_three_level_subset'] = float(
        1 - np.sum((arr[three] - fit3) ** 2) / np.sum((arr[three] - np.mean(arr[three])) ** 2))
    require(rec['linear_r2'] >= LINEAR_R2_MIN, '平场线性曝光窗未建立')
    peaks = history['history'][-1]['peak_pair']
    require(all(OK_LO <= peak <= OK_HI for peak in peaks), '曝光上限内未获得定量双平场')
    set_ms(final_ms)
    phases = hp.build_precheck_phases(*hp.PUPIL_CENTRE_PANEL, hp.PRECHECK_RADIUS)
    frames = [grab(f'precheck_{i}', phases[key]) for i, key in enumerate(('flat', 'flat', 'stepped', 'flat'))]
    require(all(OK_LO <= int(frames[i].max()) <= OK_HI for i in (0, 1, 3)), '预检平场越界')
    x0, y0, peak0 = hp.S1B._peak_xy(frames[0])
    d1 = hp.S1B.analyze_d1(*frames, x0, y0, float(hp.FULL_SCALE))
    rec['center_intensity_ratio'] = float(d1['center_intensity_ratio_f2_over_f0'])
    rec['flat_back_ratio'] = float(d1['center_intensity_ratio_f3_over_f0'])
    require(hp.MOD_RATIO_GATE_LO < rec['center_intensity_ratio'] < hp.MOD_RATIO_GATE_HI, '调制预检失败')

    results = rec['passes'] = {}
    rec['collection'] = {}
    rec['axis_status'] = {}
    for axis, dim, (lo, hi, step) in [('x', 1, hp.SWEEP_X), ('y', 0, hp.SWEEP_Y)]:
        results[axis] = []
        edges = np.arange(lo, hi + 1e-9, step)
        hp._assert_edges_in_panel(axis, edges)
        check_idx = {int(round(f * (edges.size - 1))) for f in CHECK_FRACTIONS}
        for p in (1, 2):
            ref = grab(f'ref_{axis}_{p}', hp.build_halfplane_ramp(0, axis=dim))
            fo = hp.S2B1._first_order_peak(ref, (x0, y0))
            require(fo['shift_from_zero_cam'] >= hp.MIN_SHIFT_CAM, '一级分离不足')
            series = dict(E64=[], E128=[], E128_tracked=[], E256=[],
                          flat_core=[], flat_total=[], ramp_total=[], zero_peak=[],
                          zero_checks=[], plateau_checks=[], edge_frac=[], tracked_xy=[],
                          sat_px=[], peak=[])
            for i, edge in enumerate(edges):
                # 平台与归零重复检查：在预定点插入平场归零帧与平台（全倾斜）参考帧。
                if i in check_idx:
                    zframe = grab(f'zero_check_{axis}_{p}_{i:04}', FLAT)
                    zcore, zpeak = core_energy(zframe, [x0, y0])
                    pframe = grab(f'plateau_check_{axis}_{p}_{i:04}', hp.build_halfplane_ramp(edges[0], axis=dim))
                    series['zero_checks'].append(dict(index=i, edge=float(edge), zero_peak=zpeak,
                                                      zero_core=float(zcore), zero_total=total_energy(zframe),
                                                      plateau_peak=int(pframe.max()),
                                                      plateau_total=total_energy(pframe)))
                frame = grab(f'{axis}_{p}_{i:04}', hp.build_halfplane_ramp(edge, axis=dim))
                flat_ref = grab(f'flat_{axis}_{p}_{i:04}', FLAT)
                fcore, fpeak = core_energy(flat_ref, [x0, y0])
                zcore, zpeak = core_energy(frame, [x0, y0])
                tx, ty = tracked_peak(frame, *fo['peak_cam'])
                e64 = energy(frame, *fo['peak_cam'], HALF_FROZEN)
                e128 = energy(frame, *fo['peak_cam'], HALF_EXPANDED)
                e256 = energy(frame, *fo['peak_cam'], HALF_TRACK_SEARCH)
                e128t = energy(frame, tx, ty, HALF_EXPANDED)
                rtotal = total_energy(frame)
                series['E64'].append(e64)
                series['E128'].append(e128)
                series['E128_tracked'].append(e128t)
                series['E256'].append(e256)
                series['flat_core'].append(float(fcore))
                series['flat_total'].append(total_energy(flat_ref))
                series['ramp_total'].append(rtotal)
                series['zero_peak'].append(zpeak)
                series['edge_frac'].append(float((e256 - e128) / e256) if e256 > 0 else None)
                series['tracked_xy'].append([tx, ty])
                series['sat_px'].append(int(hp.S1B._frame_stats(frame, hp.FULL_SCALE)['saturated_px']))
                series['peak'].append(int(frame.max()))
                if i in check_idx:
                    series['plateau_checks'].append(dict(index=i, edge=float(edge), zero_peak=zpeak,
                                                         zero_core=float(zcore), flat_peak=fpeak,
                                                         flat_core=float(fcore), ramp_peak=int(frame.max()),
                                                         E64=e64, E128=e128, ramp_total=rtotal))
            rec['collection'][f'{axis}_pass{p}'] = dict(series)
            sat_stats = [{'saturated_px': v} for v in series['sat_px']]
            # 主判定：冻结窗 E64 调冻结 analyze_axis；E128 与跟踪窗同法调冻结分析，只作并列诊断。
            verdicts = {}
            for label, values in (('E64_frozen_window', series['E64']),
                                  ('E128_expanded_window', series['E128']),
                                  ('E128_tracked_window', series['E128_tracked'])):
                res = hp.analyze_axis(axis, edges, np.asarray(values, dtype=float), fo,
                                      {'zero_peak_counts': peak0}, sat_stats)
                res.update(xs=edges.tolist(), E=values, first_order=fo,
                           diagnostics=diagnostics(edges, np.asarray(values, dtype=float),
                                                   res['fit'], res['fit_linear']))
                verdicts[label] = res
            # 逐倾角平场/总能量归一后的诊断曲线（不参与冻结判定）。
            norm_curves = {}
            for label, denom in (('flat_core', series['flat_core']), ('flat_total', series['flat_total']),
                                 ('ramp_total', series['ramp_total']), ('zero_peak', series['zero_peak'])):
                arr = np.asarray(denom, dtype=float)
                curve = np.asarray(series['E128'], dtype=float) / np.where(arr > 0, arr, np.nan)
                try:
                    q = hp.fit_pupil_profile(edges, curve)
                    l = hp.fit_pupil_profile(edges, curve, use_quad=False)
                    norm_curves[label] = dict(diagnostics=diagnostics(edges, curve, q, l),
                                              fit_R=q.get('R'), lin_R=l.get('R'))
                except (ValueError, RuntimeError) as exc:
                    norm_curves[label] = dict(error=repr(exc))
            verdicts['normalized_E128_diagnostics'] = norm_curves
            results[axis].append(dict(pass_index=p, frozen=verdicts))
            rec['collection'][f'{axis}_pass{p}']['summary'] = dict(
                saturated_px_total=sum(series['sat_px']),
                saturated_frames=sum(1 for v in series['sat_px'] if v > 0),
                peak_max=max(series['peak']),
                flat_peak_max=max(f['peak'] for f in rec['frames'] if f['label'].startswith('flat_')),
                E64_E128_ratio=float(np.mean(np.asarray(series['E64']) / np.asarray(series['E128']))),
                E128_E256_ratio=float(np.mean(np.asarray(series['E128']) / np.asarray(series['E256']))),
                edge_frac_mean=float(np.nanmean(series['edge_frac'])),
                edge_frac_max=float(np.nanmax(series['edge_frac'])),
                zero_peak_cv=float(np.std(series['zero_peak']) / np.mean(series['zero_peak'])),
                ramp_total_cv=float(np.std(series['ramp_total']) / np.mean(series['ramp_total'])),
            )
            r = verdicts['E64_frozen_window']
            results[axis][-1].update(fit=r['fit'], d_star_px=r['d_star_px'])
            fails = [f'{axis}.p{p}.{key}' for key, ok in r['passes'].items() if not ok]
            if p == 1:
                rec['criteria'] = hp._criteria_summary({k: v[0]['frozen']['E64_frozen_window'] for k, v in results.items()})
                fails.extend(rec['criteria']['fails'])
            else:
                pair = rec['axis_status'][axis] = pr.check_pair(results[axis])
                fails.extend(k for k in ('two_pass_r_ok', 'two_pass_dstar_ok') if not pair[k])
            if fails:
                rec['verdict'] = 'PUPIL_RADIUS_HARD_FAIL'
                rec['frozen_verdict'] = dict(verdict=rec['verdict'], fails=fails)
                return
    rec['verdict'] = 'PUPIL_RADIUS_CONVERGED'
    rec['frozen_verdict'] = dict(verdict=rec['verdict'], fails=[])


def occupiers() -> list[int]:
    return [p.pid for p in find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-until-idle', type=int, required=True)
    parser.add_argument('--post-acquire-delay-s', type=int, required=True)
    args = parser.parse_args()
    require(args.wait_until_idle == 3600 and args.post_acquire_delay_s == 210, '需持锁冷却')
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    out = TASK_DIR / datetime.now(UTC).strftime('acq_%Y%m%dT%H%M%SZ')
    (out / 'raw').mkdir(parents=True)
    print(out, flush=True)
    lock = DeviceLock.default('bench')
    rec: dict[str, Any] = dict(events=[], frames=[], errors=[], args=vars(args),
                               verdict='INCOMPLETE', stopped_on_minus_10002=False)
    def event(name: str) -> None:
        rec['events'].append([hp._iso_full(), name])
        bench._atomic_json(out / 'optical_path_record.json', hp._jsonable(rec))
    def cleanup(name: str, action: Any) -> None:
        try:
            action()
        except Exception as exc:  # 保留关闭错误，继续释放其余设备
            rec['errors'].append(f'{name}: {exc!r}')
            if '-10002' in str(exc):
                rec['stopped_on_minus_10002'] = True
            event(name + '_failed')
        else:
            event(name)
    try:
        rec['protocol'] = dict(sweeps=[hp.SWEEP_X, hp.SWEEP_Y], window_half=[HALF_FROZEN, HALF_EXPANDED], target=[1654.8, 1107.1], offset=[420.8, 1.1], flat_window=[OK_LO, OK_HI], cap_ms=EXPOSURE_CAP_MS, entry_ms=ENTRY_EXPOSURE_MS, checks=CHECK_FRACTIONS)
        rec['before'] = occupiers()
        event('queue')
        with ExitStack() as stack:
            require(lock.acquire(timeout=args.wait_until_idle), '台架排队超时')
            stack.callback(cleanup, 'lock_released', lock.release)
            event('locked')
            time.sleep(args.post_acquire_delay_s)
            rec['after_delay'] = occupiers()
            require(not rec['after_delay'] and not Path('bench.lock').exists(), '台架仍被占用')
            cam = create_camera('daheng', 0, exposure_time_ms=ENTRY_EXPOSURE_MS, bit_depth=12)
            stack.callback(cleanup, 'camera_closed', cam.close)
            event('camera_open_attempt')
            cam.open()
            event('camera_open')
            slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
            stack.callback(cleanup, 'slm_closed', slm.close)
            event('slm_open_attempt')
            slm.open()
            slm.require_drive_board()
            event('slm_open')
            stack.callback(cleanup, 'slm_zero', lambda: hp.S2B1._display(slm, FLAT, ENCODING_SCALE))
            event('slm_zero_start')
            hp.S2B1._display(slm, FLAT, ENCODING_SCALE)
            event('slm_zero')
            measure(cam, slm, out / 'raw', rec)
        rec['after'] = occupiers()
        rec['lock_free'] = (not rec['after']) and (not Path('bench.lock').exists())
        event('finished')
    except Exception as exc:
        text = repr(exc)
        rec['errors'].append(text)
        if '-10002' in text:
            rec['stopped_on_minus_10002'] = True
        event('error')
    bench._atomic_json(out / 'optical_path_record.json', hp._jsonable(rec))
    if rec['stopped_on_minus_10002']:
        print('STOPPED_ON_MINUS_10002_NO_RETRY', flush=True)
        return 3
    if rec['errors']:
        print('ERRORS:', rec['errors'], flush=True)
        return 2
    print('FROZEN_VERDICT:', json.dumps(rec['frozen_verdict'], ensure_ascii=False), flush=True)
    return 0 if rec['verdict'] == 'PUPIL_RADIUS_CONVERGED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
