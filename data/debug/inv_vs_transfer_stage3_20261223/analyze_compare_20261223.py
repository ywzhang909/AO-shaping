# -*- coding: utf-8 -*-
"""阶段3对照离线复算与判定（本车道专用，只读，不碰设备）。

复算口径
--------
* 输入：``acq_*/compare_record.json`` 登记的全部原始帧（完整 2592×1944 uint16
  独立 npy，路径+sha256 先复验再读）、``camera_xy.npy``、目标盘与冻结分母
  （``data/debug/target_phase_offzero_20261211/live/capture_manifest.json``）。
* 判定：未扣减口径的 EE_ROI（分母=manifest 冻结全帧总能量）、核心区 CV
  （分母=冻结平场核心均值）、目标 Pearson，三指标联合同向为赢
  ——只读调用 ``target_phase_inversion_bench_capture_20261211._group_metrics``
  复刻冻结实现，不另写第二套。
* 诊断（不构成翻案）：扣台基/扣零级后的 EE/CV/Pearson 并列给出，仅标注为
  诊断口径；禁用"膝点"术语。
* 报告输入：本脚本输出 ``analysis.json``（全部命令、帧数、饱和统计、哈希、
  三指标与诊断），供 ``REPORT.md`` 引用。

用法（仓库根，项目 .venv，无需设备锁）::

    $env:PYTHONPATH='src;libs;.'
    .venv\\Scripts\\python.exe data\\debug\\inv_vs_transfer_stage3_20261223\\analyze_compare_20261223.py --acq data\\debug\\inv_vs_transfer_stage3_20261223\\acq_<UTC戳>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import hwverify_halfplane_20261214 as hp  # noqa: E402
from scripts.slm import target_phase_inversion_bench_capture_20261211 as base  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
DEBUG = ROOT / 'data/debug'
PLATES_DIR = DEBUG / 'target_phase_offzero_20261211/phases'
FROZEN_MANIFEST = DEBUG / 'target_phase_offzero_20261211/live/capture_manifest.json'
TARGET_SHAPES = ('cross', 'star')
PLATE_SUFFIX = {'inversion': 'inverted', 'transfer': 'final'}
JUDGEMENT_KEYS = ('ee_roi', 'cv', 'target_pearson')


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(hp._jsonable(obj), ensure_ascii=False, indent=2),
                   encoding='utf8')
    tmp.replace(path)


def _load_camera_xy() -> np.ndarray:
    a = np.load(PLATES_DIR / 'camera_xy.npy', allow_pickle=False)
    require(a.shape == (401, 401, 2) or a.ndim == 3, f'camera_xy 形状异常: {a.shape}')
    return a


def _diagnostic_metrics(frame: np.ndarray, camera_xy: np.ndarray, objective,
                        frozen: dict[str, Any], shape: str) -> dict[str, Any]:
    """诊断口径：扣台基（角区本底）后再算 EE/CV/Pearson；仅诊断，不构成翻案。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
    from scipy.ndimage import map_coordinates

    sampled = np.asarray(
        map_coordinates(np.asarray(frame, dtype=np.float64),
                        [camera_xy[..., 1], camera_xy[..., 0]],
                        order=1, mode='nearest'), dtype=np.float64)
    dark = base._corner_dark_level(frame)
    dark_e0 = max(float(frozen['total_energy'])
                  - float(frozen['dark_level_estimated']) * frame.size, 1.0)
    m = image_metrics(sampled - dark, objective)
    box_energy = float((sampled - dark)[objective.box].sum())
    core_vals = (sampled - dark)[objective.core]
    flat_core_mean = float(frozen['flat_core_mean_by_shape'][shape])
    m_di = {
        'ee_roi_dark_estimated': box_energy / dark_e0,
        'cv_dark_estimated': (float(core_vals.std()) / flat_core_mean
                              if flat_core_mean > 0 else None),
        'target_pearson_dark_estimated': m['target_pearson'],
    }
    zero_r = float(frozen['zero_order_radius_px'])
    cx, cy = frozen['flat_centroid_xy']
    total = float(np.asarray(frame, dtype=np.float64).sum())
    zero = base._energy_in_disc(frame, cx, cy, zero_r)
    m_di['zero_order_fraction'] = (zero / total) if total > 0 else 0.0
    m_di['note'] = '诊断口径：仅并列展示，不参与判定，不构成翻案'
    return m_di


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--acq', type=Path, required=True,
                   help='采集输出目录 acq_<UTC戳>')
    p.add_argument('--out', type=Path, default=None,
                   help='analysis.json 输出路径（默认 --acq 目录下）')
    args = p.parse_args(argv)
    acq_dir: Path = args.acq
    require(acq_dir.is_dir(), f'采集目录不存在: {acq_dir}')
    out_path: Path = args.out if args.out else acq_dir / 'analysis.json'

    rec = json.loads((acq_dir / 'compare_record.json').read_text(encoding='utf8'))
    require(rec.get('status') == 'completed',
            f"采集未正常完成: status={rec.get('status')}, "
            f"stopped_on_minus_10002={rec.get('stopped_on_minus_10002')}, "
            f"errors={rec.get('errors')}")
    require(not rec.get('errors'), '采集记录含设备错误，拒绝判定')

    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding='utf8'))
    frozen = manifest['frozen_denominators']
    require(manifest['mode'] == 'live', '冻结分母必须为 live 实测')
    camera_xy = _load_camera_xy()

    # 逐盘校验相位盘哈希（与 manifest 一致）
    plates_sha: dict[str, str] = {}
    for shape in TARGET_SHAPES:
        for variant, suffix in PLATE_SUFFIX.items():
            path = PLATES_DIR / f'{shape}_{suffix}_phase_rad.npy'
            sha = _sha256_file(path)
            require(sha == manifest['plates_sha256'][f'{shape}_{variant}'],
                    f'相位盘哈希不匹配: {path.name}')
            plates_sha[f'{shape}_{variant}'] = sha

    # 逐帧复验哈希后读入（原始全幅 uint16）
    frames: dict[str, list[dict[str, Any]]] = {}
    frame_rows: list[dict[str, Any]] = []
    for row in rec['frames']:
        rel = str(row['path'])
        if rel == 'flat_exposure.npy':
            continue
        require(rel.startswith('frames/'), f'非原始帧登记: {rel}')
        path = acq_dir / rel
        require(path.is_file(), f'帧文件缺失: {rel}')
        require(_sha256_file(path) == row['sha256'], f'帧哈希不匹配: {rel}')
        frame = np.load(path, allow_pickle=False)
        require(frame.shape == (1944, 2592) and frame.dtype == np.uint16,
                f'帧非全幅 uint16: {rel} {frame.shape} {frame.dtype}')
        require(int(frame.max()) < hp.SAT_LEVEL, f'帧饱和: {rel}')
        label = str(row['label'])
        frames.setdefault(label, []).append(
            {'row': row, 'frame': frame})
        frame_rows.append({'path': rel, 'sha256': row['sha256'],
                           'label': label, 'variant': row.get('variant'),
                           'peak': int(frame.max()),
                           'saturation_px': int((frame >= 4095).sum())})

    result: dict[str, Any] = {
        'schema': 'inv_vs_transfer_stage3_analysis_20261223',
        'generated_at_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        'acq_dir': str(acq_dir),
        'acq_status': rec.get('status'),
        'exposure_window': rec.get('exposure_window'),
        'frozen_manifest_path': str(FROZEN_MANIFEST),
        'frozen_denominators': frozen,
        'plates_sha256': plates_sha,
        'work_pupil': rec.get('work_pupil'),
        'frozen_verdict_status': rec.get('frozen_verdict_status'),
        'events_count': len(rec.get('events', [])),
        'frames': frame_rows,
        'metrics': {},
        'verdicts': {},
    }

    # 冻结三指标（未扣减口径为唯一判定；逐帧复算后取中位数，与参考实现一致）
    for shape in TARGET_SHAPES:
        objective = base._load_target_objective(shape, PLATES_DIR)
        per_variant: dict[str, Any] = {}
        for variant in ('zero', 'transfer', 'inversion'):
            label = f'{shape}_{variant}'
            entries = frames.get(label, [])
            require(entries, f'缺少帧组: {label}')
            rows = []
            for e in entries:
                m = base._group_metrics(e['frame'], camera_xy, objective,
                                        frozen, shape)
                m_di = _diagnostic_metrics(e['frame'], camera_xy, objective,
                                           frozen, shape)
                rows.append({'frame_index': e['row'].get('frame_index'),
                             'path': e['row']['path'],
                             'judgement': {k: m[k] for k in JUDGEMENT_KEYS},
                             'diagnostic': m_di})
            agg = {
                'median': {
                    k: float(np.median([r['judgement'][k] for r in rows]))
                    for k in JUDGEMENT_KEYS
                },
                'per_frame': rows,
            }
            per_variant[variant] = agg
        t = per_variant['transfer']['median']
        iv = per_variant['inversion']['median']
        delta = {
            'd_ee_roi': iv['ee_roi'] - t['ee_roi'],
            'd_cv': t['cv'] - iv['cv'],
            'd_target_pearson': iv['target_pearson'] - t['target_pearson'],
        }
        win = bool(delta['d_ee_roi'] > 0 and delta['d_cv'] > 0
                   and delta['d_target_pearson'] > 0)
        result['metrics'][shape] = per_variant
        result['verdicts'][shape] = {
            'delta_inversion_vs_transfer': delta,
            'joint_win_inversion': win,
            'note': '三指标联合同向才算赢；单指标不可拆分声明；'
                    '诊断口径不构成翻案；冻结前置（光瞳门）未裁决，'
                    '工作光瞳为工程近似',
        }

    _atomic_json(out_path, result)
    for shape in TARGET_SHAPES:
        v = result['verdicts'][shape]
        print(f"[{shape}] joint_win_inversion={v['joint_win_inversion']} "
              f"delta={v['delta_inversion_vs_transfer']}")
    print(f'ANALYSIS_OK -> {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
