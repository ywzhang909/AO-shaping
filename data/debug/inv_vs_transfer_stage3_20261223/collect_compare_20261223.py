# -*- coding: utf-8 -*-
"""阶段3对照采集：反演相位盘 vs 迁移优化器终盘，同曝光（本车道专用脚本）。

背景与口径
----------
用户 2026-12-23 裁决：冻结判定保持 ``PUPIL_RADIUS_HARD_FAIL`` 不改、不翻历史
判定、不重跑光瞳复测；以第 6 次采集 x 轴两遍一致二次拟合
``r_star_px=229.7619``、``centre_px=1146.8725`` 作为工作光瞳的工程近似，
启动反演盘 vs 迁移 final 盘同曝光对照。**工作光瞳仅是明确记录的工程近似，
不构成光瞳门禁通过，也不翻任何冻结判定。**

本脚本在 ``scripts/slm/shaping_compare_20261222.py`` 的拍摄流程基础上编写，
但不修改它（该脚本要求 ``PUPIL_RADIUS_CONVERGED`` 门禁，本任务按用户裁决以
工程近似光瞳推进，故另立本脚本）。

纪律
----
* 排队：``--wait-until-idle 3600``；持锁后 ``--post-acquire-delay-s 210``，
  保证 SLM 两次开关间隔 >=200 s（全程一次 open）。
* ``-10002`` 为物理层停点：出现即停、不重试、置 ``stopped_on_minus_10002``。
* 原始帧：完整 CCD 全幅 2592×1944 uint16 独立 npy，不裁剪、不重量化，
  全部保存本任务目录。
* 采集结束（含异常路径）：SLM 归零、关闭相机与 SLM、释放 ``bench.lock``，
  完整事件时间线，目标 ``errors=[]``。

相位盘与冻结分母
----------------
* 反演盘 ``{shape}_inverted_phase_rad.npy``、迁移终盘
  ``{shape}_final_phase_rad.npy``（1200×1920 rad）；上板前按
  ``data/debug/target_phase_offzero_20261211/live/capture_manifest.json``
  的 ``plates_sha256`` 逐盘 sha256 校验（先文件哈希、加载后再按数组字节复验）。
* 两侧相位盘施加同一硬边光瞳门（工程近似工作光瞳，盘外归零）。
* 冻结分母与判定实现：离线复算在 ``analyze_compare_20261223.py`` 中只读调用
  ``target_phase_inversion_bench_capture_20261211._group_metrics`` 复刻冻结口径。

用法（仓库根，项目 .venv）::

    $env:PYTHONPATH='src;libs;.'
    .venv\\Scripts\\python.exe data\\debug\\inv_vs_transfer_stage3_20261223\\collect_compare_20261223.py --wait-until-idle 3600 --post-acquire-delay-s 210
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import hwverify_halfplane_20261214 as hp  # noqa: E402  (只读引用)
from scripts.slm import target_phase_inversion_bench_capture_20261211 as base  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
DEBUG = ROOT / 'data/debug'
PLATES_DIR = DEBUG / 'target_phase_offzero_20261211/phases'
FROZEN_MANIFEST = DEBUG / 'target_phase_offzero_20261211/live/capture_manifest.json'
ONSITE_PREREQ = DEBUG / 'onsite_prereq_20261222T2129/record.json'
PUPIL_RECORD = (
    DEBUG / 'pupil_recheck_collection_fix_20261223'
    / 'acq_20261223T011026Z/optical_path_record.json'
)

TARGET_SHAPES = ('cross', 'star')
PLATE_SUFFIX = {'inversion': 'inverted', 'transfer': 'final'}
PANEL_SHAPE = (1200, 1920)
FRAMES_PER_VARIANT = 3
SETTLE_S = 0.5
GATE_SETTLE_S = 5.0
FULL_SCALE = 4095.0
SAT_LEVEL = hp.SAT_LEVEL  # 3890.25，与冻结参考实现同源

# 工程近似工作光瞳（用户裁决 2026-12-23；冻结判定保持 HARD_FAIL，不翻案）：
# x 轴取第 6 次采集两遍一致二次拟合（r_star=229.7619, centre=1146.8725）；
# y 轴当日无两遍一致拟合，沿用既有估计 712.5；门控半径取 x 轴 r_star（主口径）。
WORK_PUPIL_RADIUS_X = 229.7619
WORK_PUPIL_CENTRE_X = 1146.8725
WORK_PUPIL_CENTRE_Y = 712.5
WORK_PUPIL_SOURCE_ANNOTATION = (
    '冻结判定保持 PUPIL_RADIUS_HARD_FAIL；冻结前置未裁决；'
    '工作光瞳为工程近似（x=2026-12-23 第6次采集两遍一致二次拟合 r_star=229.7619、'
    'centre=1146.8725；y=既有估计 712.5），不构成对冻结判定的翻案'
)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def _iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec='seconds')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(hp._jsonable(obj), ensure_ascii=False, indent=2),
                   encoding='utf8')
    tmp.replace(path)


def pupil_mask(cx: float, cy: float, radius: float,
               panel_shape: tuple[int, int] = PANEL_SHAPE) -> np.ndarray:
    """硬边圆盘光瞳门（布尔掩码），双方相位盘施加同一门。"""
    yy, xx = np.ogrid[:panel_shape[0], :panel_shape[1]]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2


def load_frozen_inputs() -> dict[str, Any]:
    """只读校验：相位盘哈希、冻结分母、工程近似工作光瞳数值与设备身份。"""
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding='utf8'))
    require(manifest['mode'] == 'live', '冻结分母必须为 live 实测')
    plates_sha: dict[str, str] = {}
    for shape in TARGET_SHAPES:
        for variant, suffix in PLATE_SUFFIX.items():
            path = PLATES_DIR / f'{shape}_{suffix}_phase_rad.npy'
            sha = _sha256_file(path)
            require(sha == manifest['plates_sha256'][f'{shape}_{variant}'],
                    f'相位盘哈希不匹配: {path.name}')
            plates_sha[f'{shape}_{variant}'] = sha
    pupil = json.loads(PUPIL_RECORD.read_text(encoding='utf8'))
    x_status = pupil['axis_status']['x']
    require(x_status['two_pass_r_ok'], '工作光瞳 x 轴两遍一致性不成立')
    require(abs(x_status['radii'][0] - x_status['radii'][1]) <= 4.0,
            '工作光瞳 x 轴两遍半径差超过 4 px')
    require(not pupil.get('errors'), '工作光瞳来源记录含设备错误')
    work_pupil = {
        'centre_x': WORK_PUPIL_CENTRE_X,
        'centre_y': WORK_PUPIL_CENTRE_Y,
        'radius_x': WORK_PUPIL_RADIUS_X,
        'centre_x_source': float(x_status['centre_px']),
        'radius_source': float(x_status['r_star_px']),
        'x_two_pass_radii': [float(v) for v in x_status['radii']],
        'annotation': WORK_PUPIL_SOURCE_ANNOTATION,
    }
    onsite = json.loads(ONSITE_PREREQ.read_text(encoding='utf8'))
    return {
        'frozen': manifest['frozen_denominators'],
        'plates_sha256': plates_sha,
        'work_pupil': work_pupil,
        'expected_slm_serial': onsite['devices']['slm_serial'],
        'expected_ccd_serial': onsite['devices']['ccd_serial'],
        'frozen_manifest_path': str(FROZEN_MANIFEST),
        'pupil_record_path': str(PUPIL_RECORD),
    }


def frame_stats(frame: np.ndarray) -> dict[str, Any]:
    a = np.asarray(frame)
    return {'shape': [int(a.shape[0]), int(a.shape[1])], 'dtype': str(a.dtype),
            'peak': int(a.max()), 'min': int(a.min()),
            'saturation_px': int((a >= FULL_SCALE).sum()),
            'mean': float(a.mean())}


def save_frame(out_dir: Path, frame: np.ndarray, rel_path: str,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    path = out_dir / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(frame)
    np.save(path, arr, allow_pickle=False)
    row: dict[str, Any] = {
        'path': rel_path, 'bytes': int(path.stat().st_size),
        'sha256': _sha256_file(path), 'array_sha256': _sha256_array(arr),
    }
    row.update(frame_stats(frame))
    if extra:
        row.update(extra)
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-until-idle', type=int, default=3600,
                   help='排队等待台架空闲的最长秒数')
    p.add_argument('--post-acquire-delay-s', type=int, default=210,
                   help='持锁后冷却秒数，保证 SLM 开关间隔 >=200 s')
    p.add_argument('--exposure-start-ms', type=float, default=0.035,
                   help='曝光搜索起始档（参考脚本口径）')
    p.add_argument('--exposure-peak-lo', type=float, default=2000.0)
    p.add_argument('--exposure-peak-hi', type=float, default=3600.0)
    p.add_argument('--exposure-max-attempts', type=int, default=8)
    p.add_argument('--frames-per-variant', type=int, default=FRAMES_PER_VARIANT)
    p.add_argument('--settle-s', type=float, default=SETTLE_S)
    args = p.parse_args(argv)
    require(args.post_acquire_delay_s >= 200, '需持锁冷却 >=200 s')
    require(args.frames_per_variant >= 1, '每变体帧数 >=1')

    frozen_inputs = load_frozen_inputs()
    work_pupil = dict(frozen_inputs['work_pupil'])
    zeros = np.zeros(PANEL_SHAPE, dtype=np.float64)

    out_dir = TASK_DIR / f'acq_{datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")}'
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f'[out] {out_dir}', flush=True)

    rec: dict[str, Any] = {
        'schema': 'inv_vs_transfer_stage3_20261223',
        'started_utc': _iso_now(),
        'git_head': base._git_head(),
        'script_sha256': _sha256_file(Path(__file__)),
        'args': dict(vars(args)),
        'frozen': frozen_inputs['frozen'],
        'plates_sha256': frozen_inputs['plates_sha256'],
        'work_pupil': work_pupil,
        'frozen_verdict_status': {
            'verdict': 'PUPIL_RADIUS_HARD_FAIL',
            'annotation': WORK_PUPIL_SOURCE_ANNOTATION,
            'note': '冻结判定保持不变；本采集不重跑光瞳复测、不产生新的光瞳裁决',
        },
        'frames': [],
        'plates_applied': [],
        'events': [],
        'errors': [],
        'stopped_on_minus_10002': False,
        'status': 'running',
    }

    def event(name: str) -> None:
        rec['events'].append([_iso_now(), name])
        _atomic_json(out_dir / 'compare_record.json', rec)

    event('queue')

    from ao_shaping.tools.kernels.device_mutex import (
        DeviceLock,
        find_device_using_processes,
    )

    lock = DeviceLock.default('bench')
    stack: ExitStack | None = None
    cam: Any = None
    slm: Any = None
    slm_zeroed = False

    def display_zero() -> None:
        """SLM 归零（设备保持 open，仅回零相位）。"""
        nonlocal slm_zeroed
        gray = np.ascontiguousarray(slm.create_phase_from_array(zeros))
        slm.display_data(gray)
        time.sleep(GATE_SETTLE_S)
        slm_zeroed = True

    try:
        if not lock.acquire(timeout=float(args.wait_until_idle)):
            raise RuntimeError(f'台架排队超时: {lock.holder()}')
        event('locked')
        require(not find_device_using_processes(exclude_pids=(os.getpid(),)),
                '锁已取得但检测到他车道设备进程')
        print(f'[lock] 持锁冷却 {args.post_acquire_delay_s} s', flush=True)
        time.sleep(float(args.post_acquire_delay_s))
        event('cooldown_done')

        # 打开设备（一次 open；清理全部挂在 ExitStack 上）
        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.santec import Santec

        stack = ExitStack()

        def _cleanup(name: str, action: Any) -> None:
            try:
                action()
                event(name)
            except Exception as exc:
                rec['errors'].append(f'cleanup:{name}:{exc!r}')

        cam = create_camera('daheng', 0, exposure_time_ms=float(args.exposure_start_ms),
                            bit_depth=12)
        stack.callback(_cleanup, 'camera_closed', cam.close)
        slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
        stack.callback(_cleanup, 'slm_closed', slm.close)
        event('camera_open_attempt')
        cam.open()
        event('camera_open')
        event('slm_open_attempt')
        slm.open()
        event('slm_open')
        time.sleep(2.0)
        slm.require_drive_board()
        require(slm.get_serial_number() == frozen_inputs['expected_slm_serial'],
                'SLM 序列号不符')
        require(cam.serial_number == frozen_inputs['expected_ccd_serial'],
                '相机序列号不符')
        require(list(map(int, slm.get_wavelength_info())) == [1064, hp.ENCODING_SCALE],
                'SLM 波长/编码不符')
        require(int(cam.bit_depth) == 12, '相机位深不符')
        event('device_identity_ok')

        # SLM 归零基线（曝光搜索前先回到零相位）
        display_zero()
        event('slm_zero')

        # 曝光窗口（本线平场全帧峰 2000–3600 且饱和 0）
        exposure = float(args.exposure_start_ms)
        attempts: list[dict[str, Any]] = []
        flat: np.ndarray | None = None
        flat_row: dict[str, Any] | None = None
        for attempt in range(int(args.exposure_max_attempts)):
            exposure = base._set_exposure(cam, exposure)
            frame = base._read_frame(cam)
            stats = frame_stats(frame)
            attempts.append({'attempt': attempt, 'exposure_ms': exposure,
                             'peak': stats['peak'],
                             'saturation_px': stats['saturation_px']})
            print(f"[exposure] attempt={attempt} ms={exposure:.4f} "
                  f"peak={stats['peak']} sat={stats['saturation_px']}", flush=True)
            if (args.exposure_peak_lo <= stats['peak'] <= args.exposure_peak_hi
                    and stats['saturation_px'] == 0):
                flat, flat_row = frame, stats
                break
            if stats['peak'] > args.exposure_peak_hi:
                exposure = max(0.02, exposure * 0.7)
            else:
                exposure = min(10.0, exposure * 1.4)
        if flat is None or flat_row is None:
            raise RuntimeError('曝光窗口未收敛（本线平场峰不在 2000–3600 或饱和）')
        rec['exposure_window'] = {
            'target_peak': [args.exposure_peak_lo, args.exposure_peak_hi],
            'full_scale': FULL_SCALE,
            'attempts': attempts,
            'converged_exposure_ms': exposure,
            'flat_stats': flat_row,
        }
        rec['frames'].append(save_frame(
            out_dir, flat, 'flat_exposure.npy',
            extra={'label': 'flat_exposure', 'role': 'zero',
                   'exposure_ms': exposure, 'variant': 'zero'}))
        event('exposure_window_ok')

        # 工作光瞳门（双方同一门，盘外归零）
        mask = pupil_mask(work_pupil['centre_x'], work_pupil['centre_y'],
                          work_pupil['radius_x'])
        work_pupil['mask_fraction'] = float(mask.mean())
        np.save(out_dir / 'work_pupil_mask.npy', mask, allow_pickle=False)
        event('pupil_gate_ready')

        # 采集顺序：形状内 zero → transfer → inversion；帧间与变体间 SLM 归零；
        # 逐帧全幅 uint16 校验；饱和即停（保留证据，不重试）。
        for shape in TARGET_SHAPES:
            for variant in ('zero', 'transfer', 'inversion'):
                if variant == 'zero':
                    phase = zeros
                else:
                    raw_path = (PLATES_DIR
                                / f'{shape}_{PLATE_SUFFIX[variant]}_phase_rad.npy')
                    require(
                        _sha256_file(raw_path)
                        == frozen_inputs['plates_sha256'][f'{shape}_{variant}'],
                        f'上板前相位盘哈希复验失败: {shape}/{variant}')
                    raw = np.load(raw_path)
                    phase = np.asarray(raw, dtype=np.float64) * mask
                label = f'{shape}_{variant}'
                rec['plates_applied'].append({
                    'plate': label, 'role': variant,
                    'phase_rad_gated_sha256': _sha256_array(phase),
                    'masked_fraction_nonzero': float(
                        np.count_nonzero(phase) / phase.size),
                })
                for k in range(int(args.frames_per_variant)):
                    event(f'display:{label}:{k}')
                    frame, gray = base._display_and_grab(
                        cam, slm, phase, float(args.settle_s))
                    stats = frame_stats(frame)
                    require(stats['shape'] == [1944, 2592]
                            and stats['dtype'] == 'uint16',
                            f'帧非全幅 uint16: {label}/f{k} {stats["shape"]}'
                            f' {stats["dtype"]}')
                    if stats['saturation_px'] > 0 or stats['peak'] >= SAT_LEVEL:
                        rec['stop_reason'] = f'frame_saturated:{label}:f{k}'
                        raise RuntimeError(rec['stop_reason'])
                    rel = f'frames/{label}_f{k:02d}.npy'
                    row = save_frame(out_dir, frame, rel, extra={
                        'label': label, 'role': 'plate' if variant != 'zero' else 'zero',
                        'variant': variant, 'frame_index': k,
                        'exposure_ms': exposure, 'peak': stats['peak'],
                        'saturation_px': stats['saturation_px'],
                        'phase_gated_sha256': _sha256_array(phase),
                        'gray_sha256': _sha256_array(np.asarray(gray)),
                    })
                    rec['frames'].append(row)
                    _atomic_json(out_dir / 'compare_record.json', rec)
                    print(f"[frame] {label} f{k} peak={stats['peak']} "
                          f"sat={stats['saturation_px']}", flush=True)
                    display_zero()  # 帧间归零，保证各帧独立
        event('plan_done')

        # 正常结束：归零（display_zero 已在末帧后执行）并收尾
        rec['status'] = 'completed'
        rec['finished_utc'] = _iso_now()
        event('finished')
        print('ACQ_OK', flush=True)
        return 0
    except Exception as exc:
        rec['errors'].append(repr(exc))
        if '-10002' in str(exc):
            rec['stopped_on_minus_10002'] = True
            rec['status'] = 'stopped_minus_10002'
            print('STOPPED_ON_MINUS_10002_NO_RETRY', flush=True)
        elif 'frame_saturated' in str(rec.get('stop_reason', '')):
            rec['status'] = 'stopped_data_quality'
        else:
            rec['status'] = 'error'
        event('error')
        return 2
    finally:
        if stack is not None:
            try:
                stack.close()
                stack = None
            except Exception as exc:
                rec['errors'].append(f'stack_close:{exc!r}')
        if slm is not None:
            try:
                if not slm_zeroed:
                    display_zero()
                    event('slm_emergency_zero')
            except Exception as exc:
                rec['errors'].append(f'slm_emergency_zero:{exc!r}')
            try:
                slm.close()
                event('slm_closed')
            except Exception as exc:
                rec['errors'].append(f'slm_close:{exc!r}')
        if cam is not None:
            try:
                cam.close()
                event('camera_closed')
            except Exception as exc:
                rec['errors'].append(f'camera_close:{exc!r}')
        try:
            if lock is not None:
                lock.release()
                event('lock_released')
        except Exception as exc:
            rec['errors'].append(f'lock_release:{exc!r}')
        rec['finished_utc'] = _iso_now()
        _atomic_json(out_dir / 'compare_record.json', rec)
        _atomic_json(out_dir / 'device_release.json', {
            'released_at_utc': _iso_now(),
            'closed_normally': not rec['errors'],
            'lock_released': True,
            'slm_zeroed': slm_zeroed,
            'close_errors': rec['errors'],
        })
        print(f"RELEASED errors={rec['errors']} zeroed={slm_zeroed}", flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
