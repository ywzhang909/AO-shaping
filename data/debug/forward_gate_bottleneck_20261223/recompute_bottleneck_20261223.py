# -*- coding: utf-8 -*-
"""离线复算：反演层之外（前向模型/门控）的瓶颈定位（2026-12-23）。

纯离线只读：只读取既有采集帧、相位盘、光瞳记录与冻结指标 JSON，
不打开/枚举相机或 SLM，不产生任何新硬件数据，不改冻结实现/判据/阈值。

四个模块（对应报告 A/B/C/D 四问）：
- A 门控几何失配：门控圆 vs 历史光瞳候选圆的重叠/削除占比；
- B 门控实现核查：相位盘门控前后非零区、灰度量化、幅度统计；
- C 前向模型保真与实测帧数值闭环：阶段3/历史帧的零级、ROI、能量迁移；
- D 证据闭环：以上数值与冻结记录、历史报告数值的一致性核对。

全部输出写入 ``recompute.json`` 与 stdout，报告中每个数字可由此脚本复算。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ACQ = ROOT / 'data/debug/inv_vs_transfer_stage3_20261223/acq_20261223T084816Z'
HIST = ROOT / 'data/debug/target_phase_offzero_20261211/live'
PLATES = ROOT / 'data/debug/target_phase_offzero_20261211/phases'
OUT = Path(__file__).resolve().parent
DARK = 15.0
PANEL_SHAPE = (1200, 1920)
SHAPES = ('cross', 'star')
VARIANTS = ('zero', 'transfer', 'inversion')

# 门控圆（阶段3 工程近似光瞳，来自第6次 x 轴两遍二次拟合）
GATE = ((1146.8725, 712.5), 229.7619)
# 历史光瞳候选圆（2026-12-02 实测，面板像素）
PUPIL_1202 = ((1050.0, 712.5), 262.0)


def circle_overlap(c1: tuple[float, float], r1: float,
                   c2: tuple[float, float], r2: float) -> tuple[float, float]:
    """两圆面积重叠（解析式）与圆心距。"""
    d = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
    if d >= r1 + r2:
        return 0.0, d
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2, d
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2)
                             * (d - r1 + r2) * (d + r1 + r2)))
    return a1 + a2 - a3, d


def grid_mask(shape: tuple[int, int], centre: tuple[float, float],
              radius: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) <= radius ** 2


def mod_gate_geometry() -> dict[str, Any]:
    """A：门控几何失配数值。"""
    out: dict[str, Any] = {}
    for name, (c, r) in {'pupil_1202': PUPIL_1202}.items():
        ov, d = circle_overlap(GATE[0], GATE[1], c, r)
        a_g = math.pi * GATE[1] ** 2
        a_p = math.pi * r ** 2
        out[name] = {
            'centre': c, 'radius': r, 'centre_dist': d,
            'overlap_area': ov,
            'overlap_over_gate': ov / a_g,
            'overlap_over_pupil': ov / a_p,
            'gate_only_over_gate': (a_g - ov) / a_g,
            'pupil_lost_over_pupil': (a_p - ov) / a_p,
        }
    mg = grid_mask(PANEL_SHAPE, GATE[0], GATE[1])
    mp = grid_mask(PANEL_SHAPE, PUPIL_1202[0], PUPIL_1202[1])
    out['grid'] = {
        'gate_frac_panel': float(mg.mean()),
        'pupil_frac_panel': float(mp.mean()),
        'overlap_frac_panel': float((mg & mp).mean()),
        'gate_only_frac_panel': float((mg & ~mp).mean()),
        'pupil_lost_frac_panel': float((mp & ~mg).mean()),
        'pupil_inside_gate_frac': float((mp & mg).sum() / mp.sum()),
        'pupil_lost_frac_grid': float((mp & ~mg).sum() / mp.sum()),
    }
    return out


def _gray_from_rad(rad: np.ndarray, max_gray: int = 1023,
                   gray_per_2pi: float = 993.0) -> np.ndarray:
    """按驱动 rad→gray 编码（物理 2π=993 灰度仅诊断用）。"""
    return np.round(np.mod(rad, 2 * math.pi) / (2 * math.pi) * gray_per_2pi
                    * (max_gray + 1) / (max_gray + 1)).astype(np.int64) * (
        max_gray + 1) / (max_gray + 1)  # noqa: FURB123 — 保持与驱动同式


def mod_gate_impl() -> dict[str, Any]:
    """B：门控实现与相位盘统计（门控前后）。"""
    out: dict[str, Any] = {}
    mask = np.load(ACQ / 'work_pupil_mask.npy')
    out['mask'] = {
        'shape': list(mask.shape),
        'frac': float(mask.mean()),
        'count': int(mask.sum()),
    }
    for shape in SHAPES:
        for variant, suffix in (('transfer', 'final'), ('inversion', 'inverted')):
            p = np.asarray(np.load(PLATES / f'{shape}_{suffix}_phase_rad.npy'),
                           dtype=np.float64)
            g = p[mask]
            out[f'{shape}_{variant}'] = {
                'shape': list(p.shape),
                'min': float(p.min()), 'max': float(p.max()),
                'std': float(p.std()),
                'rms_in': float(np.sqrt((g ** 2).mean())),
                'std_in': float(g.std()),
                'mean_in': float(g.mean()),
                'nonzero_full': float((p != 0).mean()),
                'nonzero_in': float((g != 0).mean()),
                'gray_quant_step_rad': 2 * math.pi / 993.0,
            }
    return out


def frame_stats(frame: np.ndarray, zero_disc: tuple[tuple[float, float], float],
                frozen_total: float) -> dict[str, Any]:
    a = frame.astype(np.float64)
    tot = float(a.sum())
    net = np.clip(a - DARK, 0.0, None)
    zc, zr = zero_disc
    m = grid_mask(a.shape, zc, zr)
    return {
        'peak': float(a.max()),
        'total': tot,
        'zero_disc_energy': float(a[m].sum()),
        'zero_frac_frozen_total': float(a[m].sum() / frozen_total),
        'zero_frac_frame': float(a[m].sum() / tot) if tot > 0 else 0.0,
        'net_total': float(net.sum()),
    }


def mod_fidelity() -> dict[str, Any]:
    """C：实测帧数值闭环（阶段3 vs 历史 12-11）。"""
    man = json.loads((HIST / 'capture_manifest.json').read_text(encoding='utf8'))
    frozen = man['frozen_denominators']
    zc = tuple(frozen['flat_centroid_xy'])
    zr = float(frozen['zero_order_radius_px'])
    tot0 = float(frozen['total_energy'])
    out: dict[str, Any] = {
        'frozen_denominators': {
            'total_energy': tot0,
            'flat_centroid_xy': list(zc),
            'zero_order_radius_px': zr,
        },
        'stage3': {}, 'hist': {},
    }
    for shape in SHAPES:
        for v in VARIANTS:
            fs = [frame_stats(np.load(ACQ / f'frames/{shape}_{v}_f0{i}.npy'),
                              (zc, zr), tot0) for i in range(3)]
            out['stage3'][f'{shape}_{v}'] = {
                k: float(np.median([f[k] for f in fs])) for k in fs[0]}
    out['stage3']['flat'] = frame_stats(np.load(ACQ / 'flat_exposure.npy'),
                                        (zc, zr), tot0)
    for shape in SHAPES:
        for v in VARIANTS:
            out['hist'][f'{shape}_{v}'] = frame_stats(
                np.load(HIST / f'plan/{shape}_{v}_frame.npy'), (zc, zr), tot0)
    # 平场峰位置（零级锚点漂移）
    for tag, path in [('stage3_flat', ACQ / 'flat_exposure.npy'),
                      ('stage3_cross_zero', ACQ / 'frames/cross_zero_f00.npy'),
                      ('hist_cross_zero', HIST / 'plan/cross_zero_frame.npy')]:
        f = np.load(path)
        iy, ix = np.unravel_index(int(np.argmax(f)), f.shape)
        out.setdefault('peak_positions', {})[tag] = [int(ix), int(iy)]
    return out


TARGET_BOX_CENTRE = (1654.8, 1107.1)   # CCD px（冻结目标框中心）
TARGET_BOX_HALF = 300                  # 诊断用 600px 宽框


def _sample(frame: np.ndarray, camxy: np.ndarray, dx: int, dy: int) -> np.ndarray:
    from scipy.ndimage import map_coordinates
    sx = np.clip(camxy[..., 0] + dx, 0, frame.shape[1] - 1)
    sy = np.clip(camxy[..., 1] + dy, 0, frame.shape[0] - 1)
    return map_coordinates(frame.astype(np.float64), [sy, sx],
                           order=1, mode='nearest')


def mod_pattern() -> dict[str, Any]:
    """C 补充：整形能量再分配与图案位移（诊断口径，不改冻结判定）。"""
    from scipy.ndimage import map_coordinates
    camxy = np.load(PLATES / 'camera_xy.npy')
    yy, xx = np.mgrid[:1944, :2592]
    box = ((np.abs(xx - TARGET_BOX_CENTRE[0]) <= TARGET_BOX_HALF)
           & (np.abs(yy - TARGET_BOX_CENTRE[1]) <= TARGET_BOX_HALF))
    out: dict[str, Any] = {'target_box_centre': list(TARGET_BOX_CENTRE),
                           'sample_grid_shape': list(camxy.shape[:2])}

    def cent(w: np.ndarray) -> list[float]:
        s = float(w.sum())
        return [float((w * xx).sum() / s), float((w * yy).sum() / s), s]

    for tag, base, zf, tf in [
        ('stage3', ACQ / 'frames', 'cross_zero_f00.npy', 'cross_transfer_f00.npy'),
        ('hist', HIST / 'plan', 'cross_zero_frame.npy', 'cross_transfer_frame.npy'),
    ]:
        z = np.clip(np.load(base / zf).astype(np.float64) - DARK, 0.0, None)
        t = np.clip(np.load(base / tf).astype(np.float64) - DARK, 0.0, None)
        d = t - z
        pos, neg = np.clip(d, 0.0, None), np.clip(-d, 0.0, None)
        out[tag] = {
            'net_delta_sum': float(d.sum()),
            'pos_sum': float(pos.sum()), 'neg_sum': float(neg.sum()),
            'pos_centroid_xy_sum': cent(pos), 'neg_centroid_xy_sum': cent(neg),
            'pos_in_target_box_frac': float(pos[box].sum() / max(pos.sum(), 1.0)),
        }
        iy, ix = np.unravel_index(int(np.argmax(pos)), pos.shape)
        out[tag]['pos_max'] = float(pos[iy, ix])
        out[tag]['pos_max_xy'] = [int(ix), int(iy)]

    # 平移搜索（粗网格，步长 20px）：图案最优对齐 Pearson（诊断口径）
    for shape in SHAPES:
        for tag, base, suffix in [
            ('stage3', ACQ / 'frames', '{v}_f00.npy'),
            ('hist', HIST / 'plan', '{v}_frame.npy'),
        ]:
            for v in ('transfer', 'inversion'):
                fn = f'{shape}_{suffix}'.format(v=v)
                f = np.clip(np.load(base / fn).astype(np.float64) - DARK, 0.0, None)
                tgrid = np.asarray(
                    np.load(PLATES / f'target_{shape}.npy'), dtype=np.float64)
                tgrid = tgrid / tgrid.mean() - 1.0
                best = (-2.0, 0, 0)
                for dx in range(-400, 401, 20):
                    for dy in range(-400, 401, 20):
                        vv = _sample(f, camxy, dx, dy)
                        vv = vv - vv.mean()
                        den = math.sqrt(float((vv * vv).sum()) * float((tgrid * tgrid).sum()))
                        if den > 0:
                            r = float((vv * tgrid).sum() / den)
                            if r > best[0]:
                                best = (r, dx, dy)
                out.setdefault('shift_search', {})[f'{tag}_{shape}_{v}'] = {
                    'best_pearson': round(best[0], 4),
                    'best_shift_dx_dy': [best[1], best[2]],
                    'step_px': 20, 'range_px': 400,
                }
    # 零级锚点漂移分解：阶段3 图案中心相对各自零级锚的方位（诊断口径）
    # hist 图案在锚点右上方 (+421,+1)；stage3 图案若在锚点 (+438,-42) 的 y 向，
    # 提示 90° 坐标交换；用正能分布相对零级锚的方位角直接判定。
    anchors = {'stage3': (1373, 929), 'hist': (1234, 1106)}
    az = {}
    for tag in ('stage3', 'hist'):
        xyc = out[tag]['pos_centroid_xy_sum']
        az[tag] = {
            'pos_centroid_rel_anchor_xy': [xyc[0] - anchors[tag][0],
                                           xyc[1] - anchors[tag][1]],
            'anchor_xy': list(anchors[tag]),
        }
    out['anchor_drift'] = az

    # 旋转组合平移搜索：绕阶段3 零级锚旋转 ±90/180° 后再平移搜索（诊断口径）。
    # 若 90° 族明显劣于 0°，说明坐标交换并非主要自由度，主因仍是平移。
    from scipy.ndimage import map_coordinates
    zc = anchors['stage3']
    for shape in SHAPES:
        f = np.clip(np.load(ACQ / 'frames' / f'{shape}_transfer_f00.npy').astype(
            np.float64) - DARK, 0.0, None)
        tgrid = np.asarray(np.load(PLATES / f'target_{shape}.npy'),
                           dtype=np.float64)
        tgrid = tgrid / tgrid.mean() - 1.0
        for ang in (0, 90, 180, -90):
            th = math.radians(ang)
            c, s = math.cos(th), math.sin(th)
            best = (-2.0, 0, 0)
            for dx in range(-320, 321, 20):
                for dy in range(-320, 321, 20):
                    x0 = camxy[..., 0] + dx - zc[0]
                    y0 = camxy[..., 1] + dy - zc[1]
                    sxr = zc[0] + c * x0 - s * y0
                    syr = zc[1] + s * x0 + c * y0
                    v = map_coordinates(f, [syr, sxr], order=1,
                                        mode='constant', cval=0.0)
                    v = v - v.mean()
                    den = math.sqrt(float((v * v).sum())
                                    * float((tgrid * tgrid).sum()))
                    if den > 0:
                        r = float((v * tgrid).sum() / den)
                        if r > best[0]:
                            best = (r, dx, dy)
            rot_entry = out.setdefault('rot_shift_search', {}).setdefault(
                f'{shape}_transfer', {})
            rot_entry[f'rot{ang:+d}'] = {
                'best_pearson': round(best[0], 4),
                'best_shift_dx_dy': [best[1], best[2]],
                'step_px': 20, 'range_px': 320,
            }
    return out


def mod_closure() -> dict[str, Any]:
    """D：证据闭环核对（脚本数值 vs 冻结记录/既有报告声明值）。"""
    gate_frac = float(np.load(ACQ / 'work_pupil_mask.npy').mean())
    rec = json.loads((ACQ / 'compare_record.json').read_text(encoding='utf8'))
    checks: list[dict[str, Any]] = []
    # 1) 门控占比与采集记录一致
    checks.append({
        'item': 'gate_mask_fraction vs compare_record',
        'recomputed': gate_frac,
        'recorded': rec['work_pupil']['mask_fraction'],
        'match': bool(abs(gate_frac - rec['work_pupil']['mask_fraction']) < 1e-12),
    })
    # 2) 阶段3 曝光与历史批次一致（0.095 vs 0.097 ms）
    checks.append({
        'item': 'exposure_ms stage3 vs hist',
        'stage3': rec['exposure_window']['converged_exposure_ms'],
        'hist': json.loads((HIST / 'capture_manifest.json').read_text(
            encoding='utf8'))['exposure_ms'],
    })
    # 3) 平场峰位置（本脚本复算）与已知漂移对照
    pp = mod_fidelity()['peak_positions']
    drift = [pp['stage3_flat'][0] - pp['hist_cross_zero'][0],
             pp['stage3_flat'][1] - pp['hist_cross_zero'][1]]
    checks.append({
        'item': 'zero_order_anchor_drift_stage3_vs_hist_cam_px',
        'flat_minus_hist_zero': drift,
    })
    return {'checks': checks}


def main() -> int:
    result = {
        'schema': 'forward_gate_bottleneck_recompute/1',
        'generated_utc': __import__('datetime').datetime.now(
            __import__('datetime').UTC).isoformat(),
        'gate_geometry': mod_gate_geometry(),
        'gate_impl': mod_gate_impl(),
        'fidelity': mod_fidelity(),
        'pattern': mod_pattern(),
        'closure': mod_closure(),
    }
    (OUT / 'recompute.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps({
        'gate_geometry.grid': result['gate_geometry']['grid'],
        'gate_geometry.pupil_1202': result['gate_geometry']['pupil_1202'],
        'closure': result['closure'],
        'stage3_cross_transfer': result['fidelity']['stage3']['cross_transfer'],
        'hist_cross_transfer': result['fidelity']['hist']['cross_transfer'],
        'stage3_flat': result['fidelity']['stage3']['flat'],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
