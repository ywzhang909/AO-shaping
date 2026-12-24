"""全幅半平面双遍复测。保留原始帧、原拟合与原始判定，不写整形准入状态。"""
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
from scripts.slm import hwverify_s2b_illumination_map_20261210 as s2b
from scripts.slm import target_phase_inversion_bench_capture_20261211 as bench

DEBUG = Path(__file__).resolve().parents[2] / 'data/debug'
# 会话内自适应定量档（冻结 s2b._tune_exposure 语义：先收敛 final_ms，再用于预检与扫描）。
# 12-22 两批实测：21:49 固定阶梯 0.020/0.035/0.050 正常、0.070 饱和；21:55 同 0.050 即饱和。
# 离线复核：同曝光零级核心能量 +18.1%、同曝光峰值 +8.5%~+30.7%，FWHM 仍 13~14 px 单峰，
# 且前次会话结束时已给 SLM 归零 → 亮度变化为真实光路漂移，非残留相位；固定阶梯不可用。
ENTRY_EXPOSURE_MS = 0.020
EXPOSURE_CAP_MS = hp.EXPOSURE_CAP_MS          # 0.1 ms 硬上限（与冻结一致）
TARGET_PEAK = s2b.FLAT_TARGET_PEAK            # 2800
OK_LO = s2b.FLAT_OK_LO                        # 2000
OK_HI = s2b.FLAT_OK_HI                        # 3600
SAT_PEAK = s2b.SAT_LEVEL                      # 3890.25
LINEAR_R2_MIN = 0.99
FLAT = np.zeros((hp.PANEL_H, hp.PANEL_W))


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def next_exposure(ms: float, peak: float, cap_ms: float = EXPOSURE_CAP_MS) -> float:
    """冻结 s2b._tune_exposure 比例调档 + 线性预测防饱和；返回下一档曝光（ms）。"""
    if peak <= 0:
        return round(min(ms * 4.0, cap_ms), 6)
    nxt = float(np.clip(ms * TARGET_PEAK / peak, ENTRY_EXPOSURE_MS, cap_ms))
    if peak * (nxt / ms) >= SAT_PEAK:
        nxt = min(nxt, ms * (OK_HI / peak))
    return round(float(nxt), 6)


def converged(peak: float) -> bool:
    """与冻结 s2b._tune_exposure 相同的平场峰值合格窗。"""
    return OK_LO <= peak <= OK_HI


def energy(frame: np.ndarray, cx: float, cy: float, half: int = hp.FIRST_ORDER_HALF) -> float:
    """与原一级窗相同的全幅中位数扣除，省去全幅浮点副本与未使用的质心。"""
    h, w = frame.shape
    patch = frame[max(0,int(cy)-half):min(h,int(cy)+half), max(0,int(cx)-half):min(w,int(cx)+half)]
    return float(patch.sum(dtype=np.float64) - patch.size * np.median(frame))


def fwhm(line: np.ndarray, index: int, background: float) -> int:
    below = np.flatnonzero(line < (float(line[index]) + background) / 2)
    left, right = below[below < index], below[below > index]
    require(bool(left.size and right.size), '半高宽超出全幅')
    return int(right[0] - left[-1] - 1)


def check_pair(passes: list[dict[str, Any]]) -> dict[str, Any]:
    radii = [p['fit']['R'] for p in passes]
    centres = [p['fit']['cx'] for p in passes]
    knees = [p['d_star_px'] for p in passes]
    return dict(radii=radii, centres=centres, knees=knees, two_pass_r_ok=bool(np.ptp(radii)<=hp.TWO_PASS_R_TOL), two_pass_dstar_ok=bool(np.ptp(knees)<=hp.TWO_PASS_DSTAR_TOL), r_star_px=float(np.mean(radii)), centre_px=float(np.mean(centres)), radius_half_range=float(np.ptp(radii)/2), centre_half_range=float(np.ptp(centres)/2))


def measure(cam: Any, slm: Any, out: Path, rec: dict[str, Any]) -> None:
    slm.require_drive_board()
    ids = rec['devices'] = dict(slm_serial=slm.get_serial_number(), ccd_serial=cam.serial_number, wavelength_gray=list(map(int,slm.get_wavelength_info())), bit_depth=cam.bit_depth, exposure_range_ms=list(cam.get_exposure_range()), mode='memory')
    prior = json.loads((DEBUG/'onsite_prereq_20261222T2129/record.json').read_text('utf8'))['devices']
    require(all(ids[k] == prior[k] for k in ('slm_serial','ccd_serial')) and ids['wavelength_gray']==[1064,hp.ENCODING_SCALE] and ids['bit_depth']==12,'设备身份或位深不符')
    current_ms = ENTRY_EXPOSURE_MS

    def set_ms(ms: float) -> None:
        nonlocal current_ms
        actual=bench._set_exposure(cam,ms)
        require(abs(actual-ms)<=max(1e-4,0.01*ms) and actual<=hp.EXPOSURE_CAP_MS,f'曝光异常 {ms} -> {actual}')
        current_ms=actual

    def grab(label: str, phase: np.ndarray, ms: float | None = None) -> np.ndarray:
        require(not Path('bench.lock').exists(),'仓库哨兵占用')
        if ms is not None and abs(ms-current_ms)>1e-9:
            set_ms(ms)
        hp.S2B1._display(slm,phase,hp.ENCODING_SCALE)
        time.sleep(hp.DWELL_S)
        frame = bench._read_frame(cam)
        peak = int(frame.max())
        rec['frames'].append(dict(label=label, utc=hp._iso_full(), exposure_ms=current_ms, peak=peak))
        np.save(out/f'{label}.npy',frame)
        require(peak<hp.SAT_LEVEL,f'{label} 饱和保护 {peak}')
        return frame

    sweep = rec['flat'] = []
    history = rec['exposure'] = dict(start_ms=ENTRY_EXPOSURE_MS, cap_ms=EXPOSURE_CAP_MS,
                                     target_peak=TARGET_PEAK, ok_window=[OK_LO,OK_HI], history=[])
    core = None
    ms = ENTRY_EXPOSURE_MS
    final_ms = ms
    for i in range(12):
        set_ms(ms)
        values=[]
        peaks=[]
        for j in range(2):
            frame=grab(f'flat_{i}_{j}',FLAT,ms)
            corner=frame[:128,:128].astype(float)
            bg=float(np.median(corner))
            noise=10*1.4826*np.median(abs(corner-bg))
            peak=int(frame.max())
            require(noise<=peak<=int(0.88*hp.FULL_SCALE) and peak>0,'平场超出线性窗')
            y,x=map(int,np.unravel_index(frame.argmax(),frame.shape))
            if core is None:
                require(peak>10*noise,'平场信噪不足')
                yy,xx=np.ogrid[:frame.shape[0],:frame.shape[1]]
                core=np.nonzero((xx-x)**2+(yy-y)**2<=40**2)
                rec['zero_xy']=[x,y]
            values.append(float(frame[core].sum()))
            peaks.append(peak)
            rec['frames'][-1].update(fwhm_xy_ccd_px=[fwhm(frame[y],x,bg),fwhm(frame[:,x],y,bg)],noise=float(noise),peak_xy=[x,y])
        sweep.append(float(np.mean(values)))
        history['history'].append(dict(exposure_ms=ms,peak=float(np.mean(peaks)),peak_pair=peaks,sweep=sweep[-1]))
        final_ms=ms
        if converged(max(peaks)):
            break
        nxt=next_exposure(ms,max(peaks))
        if nxt<=ms+1e-6:
            break
        ms=nxt
    history['final_ms']=final_ms
    if len(sweep)>=2 and np.ptp(sweep)>0:
        exps=np.array([x['exposure_ms'] for x in history['history']])
        arr=np.array(sweep)
        fit=np.polyval(np.polyfit(exps,arr,1),exps)
        rec['linear_r2']=float(1-np.sum((arr-fit)**2)/np.sum((arr-np.mean(arr))**2))
        require(rec['linear_r2']>=LINEAR_R2_MIN,'平场线性曝光窗未建立')
    else:
        pair_peaks=history['history'][0]['peak_pair']
        rec['linear_r2']=None
        # 单档收敛时同一档重复性抖动是光路亮度漂移的诊断记录，非冻结判据，不据此停机。
        rec['single_level_peak_spread_pct']=float(100*np.ptp(pair_peaks)/np.mean(pair_peaks))
    set_ms(final_ms)
    phases=hp.build_precheck_phases(*hp.PUPIL_CENTRE_PANEL,hp.PRECHECK_RADIUS)
    frames=[grab(f'precheck_{i}',phases[key]) for i,key in enumerate(('flat','flat','stepped','flat'))]
    x0,y0,peak0=hp.S1B._peak_xy(frames[0])
    d1=hp.S1B.analyze_d1(*frames,x0,y0,float(hp.FULL_SCALE))
    ratio=rec['center_intensity_ratio']=float(d1['center_intensity_ratio_f2_over_f0'])
    rec['flat_back_ratio']=float(d1['center_intensity_ratio_f3_over_f0'])
    require(hp.MOD_RATIO_GATE_LO<ratio<hp.MOD_RATIO_GATE_HI,'调制预检失败')
    results=rec['passes']={}
    status=rec['axis_status']={}
    for axis,dim,(lo,hi,step) in [('x',1,hp.SWEEP_X),('y',0,hp.SWEEP_Y)]:
        edges=np.arange(lo,hi+1e-9,step)
        hp._assert_edges_in_panel(axis,edges)
        results[axis]=[]
        for p in (1,2):
            ref=grab(f'ref_{axis}_{p}',hp.build_halfplane_ramp(0,axis=dim))
            fo=hp.S2B1._first_order_peak(ref,(x0,y0))
            require(fo['shift_from_zero_cam']>=hp.MIN_SHIFT_CAM,'一级分离不足')
            energies=[]
            for i,edge in enumerate(edges):
                frame=grab(f'{axis}_{p}_{i:04}',hp.build_halfplane_ramp(edge,axis=dim))
                energies.append(energy(frame,*fo['peak_cam']))
            result=hp.analyze_axis(axis,edges,np.array(energies),fo,{'zero_peak_counts':peak0},[{'saturated_px':0} for _ in edges])
            result.update(xs=edges.tolist(),E=energies,first_order=fo)
            results[axis].append(result)
            require(result['all_pass'],f'{axis} pass{p} {result["passes"]}')
            if p==1:
                rec['criteria']=hp._criteria_summary({k:v[0] for k,v in results.items()})
                require(not rec['criteria']['fails'],str(rec['criteria']['fails']))
        pair=status[axis]=check_pair(results[axis])
        require(pair['two_pass_r_ok'] and pair['two_pass_dstar_ok'],f'{axis} 两遍差超限')
    rec['verdict']='PUPIL_RADIUS_CONVERGED'


def occupiers() -> list[int]:
    return [p.pid for p in find_device_using_processes(exclude_pids=(os.getpid(),os.getppid()))]


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-until-idle',type=int,required=True)
    parser.add_argument('--post-acquire-delay-s',type=int,required=True)
    args=parser.parse_args()
    require(args.post_acquire_delay_s>=210,'需持锁冷却')
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    out=DEBUG/datetime.now(UTC).strftime('pupil_recheck_%Y%m%dT%H%M%SZ')
    out.mkdir()
    print(out,flush=True)
    lock=DeviceLock.default('bench')
    rec=dict(events=[],frames=[],errors=[],args=vars(args),verdict='INCOMPLETE')
    def event(name: str) -> None:
        rec['events'].append([hp._iso_full(),name])
        bench._atomic_json(out/'optical_path_record.json',hp._jsonable(rec))
    def cleanup(name: str, action: Any) -> None:
        try:
            action()
        except Exception as exc:  # 保留关闭错误，继续释放其余设备
            rec['errors'].append(f'{name}: {exc!r}')
            event(name+'_failed')
        else:
            event(name)
    try:
        rec['before']=occupiers()
        event('queue')
        with ExitStack() as stack:
            require(lock.acquire(timeout=args.wait_until_idle), '台架排队超时')
            stack.callback(cleanup,'lock_released',lock.release)
            event('locked')
            time.sleep(args.post_acquire_delay_s)
            rec['after_delay']=occupiers()
            require(not rec['after_delay'] and not Path('bench.lock').exists(),'台架仍被占用')
            cam=create_camera('daheng',0,exposure_time_ms=ENTRY_EXPOSURE_MS,bit_depth=12)
            stack.callback(cleanup,'camera_closed',cam.close)
            event('camera_open_attempt')
            cam.open()
            event('camera_open')
            slm=Santec(slm_number=1,wavelength=1064,video_mode=0)
            stack.callback(cleanup,'slm_closed',slm.close)
            event('slm_open_attempt')
            slm.open()
            stack.callback(cleanup,'slm_zero',lambda: hp.S2B1._display(slm,FLAT,hp.ENCODING_SCALE))
            event('slm_open')
            hp.S2B1._display(slm,FLAT,hp.ENCODING_SCALE)
            event('slm_zero_start')
            time.sleep(2.0)
            measure(cam,slm,out,rec)
    except Exception as exc:  # 采集边界记录异常，失败退出且不重试
        rec['errors'].append(repr(exc))
    finally:
        rec['lock_free']=not lock.is_locked()
        rec['after']=occupiers()
        event('finished')
        print(rec['verdict'],rec['errors'],len(rec['frames']),rec['after'],flush=True)
    return 2 if rec['errors'] else 0


if __name__=='__main__':
    raise SystemExit(main())
