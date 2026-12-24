"""光瞳裁决后的反演盘 vs transfer 终盘同曝光对照（冻结三指标联合判定）。"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes
from scripts.slm import hwverify_halfplane_20261214 as hp
from scripts.slm import pupil_recheck_20261222 as pr
from scripts.slm import target_phase_inversion_bench_capture_20261211 as base
from scripts.slm.target_phase_offzero_geometry_20261211 import TARGET_CENTRE_XY, TARGET_SIDE_PX

DEBUG = Path(__file__).resolve().parents[2] / 'data/debug'
FRAMES_PER_VARIANT = 3
EXPOSURE_MS = 0.035
ZERO_MASK = 40


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def adjudicate(pupil_record: Path) -> dict[str, float]:
    """只用复测PASS几何；不把历史 262 或焦斑 FWHM 当光瞳半径。"""
    d = json.loads(pupil_record.read_text('utf8'))
    require(d.get('verdict') == 'PUPIL_RADIUS_CONVERGED', '光瞳门未消除，禁止整形对照')
    require(not d.get('errors'), '光瞳复测存在设备异常')
    status = d['axis_status']
    radii = [status[ax]['r_star_px'] for ax in ('x', 'y')]
    ctr = [status[ax]['centre_px'] for ax in ('x', 'y')]
    spread = [status[ax]['radius_half_range'] for ax in ('x', 'y')]
    return dict(centre_x=float(status['x']['centre_px']), centre_y=float(status['y']['centre_px']),
                radius=float(np.mean(radii)), radius_uncertainty=float(max(spread) + hp.TWO_PASS_R_TOL / 2))


def gate(phase: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    """对双方相位盘施加同一个裁决光瞳硬边门，盘外归零。"""
    yy, xx = np.ogrid[:phase.shape[0], :phase.shape[1]]
    return phase * ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pupil-record', type=Path, required=True)
    parser.add_argument('--wait-until-idle', type=int, default=3600)
    parser.add_argument('--post-acquire-delay-s', type=int, default=210)
    args = parser.parse_args()
    geo = adjudicate(args.pupil_record)
    plates_dir = base.PLATES_DIR
    manifest = json.loads((DEBUG / 'target_phase_offzero_20261211/live/capture_manifest.json').read_text('utf8'))
    frozen = manifest['frozen_denominators']
    require(manifest['mode'] == 'live', '冻结分母必须为 live 实测')
    for shape in base.TARGET_SHAPES:
        for variant, suffix in (('transfer', 'final'), ('inversion', 'inverted')):
            name = f'{shape}_{suffix}_phase_rad.npy'
            key = f'{shape}_{variant}'
            require(base._sha256_file(plates_dir / name) == manifest['plates_sha256'][key], f'相位盘哈希不匹配: {name}')
    camera_xy = np.load(plates_dir / 'camera_xy.npy')
    out = DEBUG / datetime.now(UTC).strftime('shaping_compare_%Y%m%dT%H%M%SZ')
    out.mkdir()
    rec: dict[str, Any] = dict(pupil_geometry=geo, frozen=frozen, frames=[], errors=[], events=[])
    def event(name: str) -> None:
        rec['events'].append([hp._iso_full(), name])
        base._atomic_json(out / 'record.json', hp._jsonable(rec))
    lock = DeviceLock.default('bench')
    def cleanup(name: str, action: Any) -> None:
        try:
            action()
        except Exception as exc:  # 保留关闭错误并继续释放
            rec['errors'].append(f'{name}: {exc!r}')
            event(name + '_failed')
        else:
            event(name)
    try:
        require(lock.acquire(timeout=args.wait_until_idle), '排队超时')
        with ExitStack() as stack:
            stack.callback(cleanup, 'lock_released', lock.release)
            event('locked')
            time.sleep(args.post_acquire_delay_s)
            require(not find_device_using_processes(exclude_pids=(__import__('os').getpid(),)) and not Path('bench.lock').exists(), '台架仍被占用')
            from ao_shaping.drivers.ccd.common import create_camera
            from ao_shaping.drivers.slm.santec import Santec
            cam = create_camera('daheng', 0, exposure_time_ms=EXPOSURE_MS, bit_depth=12)
            stack.callback(cleanup, 'camera_closed', cam.close)
            slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
            stack.callback(cleanup, 'slm_closed', slm.close)
            cam.open()
            slm.open()
            event('devices_open')
            time.sleep(2.0)
            slm.require_drive_board()
            require(slm.get_serial_number() == hp._jsonable(json.loads((DEBUG/'onsite_prereq_20261222T2129/record.json').read_text('utf8'))['devices'])['slm_serial'], 'SLM 序列号不符')
            event('device_identity_ok')
            base._set_exposure(cam, EXPOSURE_MS)
            flat = base._read_frame(cam)
            np.save(out / 'flat.npy', flat)
            require(int(flat.max()) < hp.SAT_LEVEL, '平场饱和')
            results = rec['results'] = {}
            for shape in base.TARGET_SHAPES:
                obj = base._load_target_objective(shape, plates_dir)
                shapes: dict[str, Any] = {}
                for variant, suffix in (('transfer', 'final'), ('inversion', 'inverted')):
                    raw = np.load(plates_dir / f'{shape}_{suffix}_phase_rad.npy')
                    phase = gate(raw, geo['centre_x'], geo['centre_y'], geo['radius'])
                    stat: dict[str, list[float]] = {'ee_roi': [], 'cv': [], 'target_pearson': []}
                    for k in range(FRAMES_PER_VARIANT):
                        frame, gray = base._display_and_grab(cam, slm, phase, 0.5)
                        np.save(out / f'{shape}_{variant}_{k}.npy', frame)
                        m = base._group_metrics(frame, camera_xy, obj, frozen, shape)
                        for key in stat:
                            stat[key].append(float(m[key]))
                        rec['frames'].append(dict(shape=shape, variant=variant, index=k, peak=int(frame.max()), metrics={key: float(m[key]) for key in stat}))
                        require(int(frame.max()) < hp.SAT_LEVEL, '整形帧饱和')
                    shapes[variant] = {key: float(np.median(v)) for key, v in stat.items()}
                t, iv = shapes['transfer'], shapes['inversion']
                delta = dict(d_ee_roi=iv['ee_roi'] - t['ee_roi'],
                             d_cv=t['cv'] - iv['cv'],
                             d_target_pearson=iv['target_pearson'] - t['target_pearson'])
                win = bool(delta['d_ee_roi'] > 0 and delta['d_cv'] > 0 and delta['d_target_pearson'] > 0)
                results[shape] = dict(transfer=t, inversion=iv, delta=delta,
                                      inversion_wins=win,
                                      frozen_diagnostic=dict(ee_roi_ge_min=iv['ee_roi'] >= base.EE_ROI_MIN,
                                                             pearson_ge_min=iv['target_pearson'] >= base.PEARSON_MIN))
                event(f'verdict_{shape}')
            rec['verdict'] = 'INVERSION_WINS' if all(v['inversion_wins'] for v in results.values()) else 'TRANSFER_NOT_BEATEN'
    except Exception as exc:
        rec['errors'].append(repr(exc))
        rec['verdict'] = 'ERROR'
    finally:
        rec['lock_free'] = not lock.is_locked()
        rec['occupiers'] = [p.pid for p in find_device_using_processes()]
        event('finished')
        print(rec.get('verdict'), rec['errors'], flush=True)
    return 2 if rec['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
