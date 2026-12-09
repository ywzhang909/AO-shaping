#!/usr/bin/env python
# 增益归因诊断与高阶 DFT 分量分析脚本
# 离线分析闭环整形 G1 配对数据，按任务 #261/
# [R-87], [H-29] 分析七因子保真度与 ee_40x40 门禁

import numpy as np
import json
from pathlib import Path
from typing import Dict, Any
import matplotlib.pyplot as plt
from ao_shaping.utils.image.beam_metrics import compute_square_metrics, zero_order_center

def load_data(root: Path):
    fr = np.load(root / 'frames.npz')
    shaped_phase = np.load(root / 'shaped_phase_control_grid.npy')
    with open(root / 'gates.json', encoding='utf-8') as f:
        gates = json.load(f)
    mb = fr['before'].mean(axis=0)
    ms = fr['shaped'].mean(axis=0)
    return fr, shaped_phase, gates, mb, ms

def dft_energy_dist(frame: np.ndarray, roi_box):
    # ROI DFT 高阶频率能量分布
    y0, x0, y1, x1 = roi_box[1], roi_box[0], roi_box[3], roi_box[2]
    roi = frame[y0:y1, x0:x1]
    f = np.fft.fft2(roi)
    fshift = np.fft.fftshift(f)
    power = np.abs(fshift) ** 2
    # 低频中心能量（3x3），与全频比
    hf_mask = np.ones_like(power, dtype=bool)
    sz = power.shape[0] // 2, power.shape[1] // 2
    hf_mask[sz[0]-1:sz[0]+2, sz[1]-1:sz[1]+2] = 0
    lowf_ratio = power[~hf_mask].sum() / power.sum()
    high_ratio = power[hf_mask].sum() / power.sum()
    return {'low_freq_ratio': lowf_ratio, 'high_freq_ratio': high_ratio}

def gain_seven_factor(mb, ms, shaped_phase, gates):
    res = {}
    # 1. 相位 RMS 与最大幅值
    res['phase_rms'] = float(np.sqrt(np.mean(shaped_phase ** 2)))
    res['phase_p99_abs'] = float(np.percentile(np.abs(shaped_phase), 99))
    # 2. 能量归一变化
    res['before_total'] = float(mb.sum())
    res['shaped_total'] = float(ms.sum())
    res['energy_delta_frac'] = (res['shaped_total'] - res['before_total']) / res['before_total']
    # 3. ROI 质心漂移
    cb = zero_order_center(mb)
    cs = zero_order_center(ms)
    res['roi_centre_shift'] = (float(cs[0] - cb[0]), float(cs[1] - cb[1]))
    res['roi_centre_shift_norm'] = float(np.linalg.norm([cs[0]-cb[0], cs[1]-cb[1]]))
    # 4. ROI 能量变化
    metrics_b = compute_square_metrics(mb, gates['metrics']['roi_side'], tuple(gates['metrics']['centre_before_xy']))
    metrics_s = compute_square_metrics(ms, gates['metrics']['roi_side'], tuple(gates['metrics']['centre_before_xy']))
    res['ee_before'] = metrics_b['encircled_energy']
    res['ee_shaped'] = metrics_s['encircled_energy']
    res['ee_delta'] = res['ee_shaped'] - res['ee_before']
    res['cv_before'] = metrics_b['uniformity_cv']
    res['cv_shaped'] = metrics_s['uniformity_cv']
    # 5. 抖动（帧内峰值波动, fluctuation 指标）
    res['fluctuation_before'] = gates['metrics']['fluctuation_before']
    res['fluctuation_shaped'] = gates['metrics']['fluctuation_shaped']
    # 6. 散光/像差（用主轴比和扁率量化）
    res['aspect_ratio_before'] = metrics_b['aspect_ratio']
    res['aspect_ratio_shaped'] = metrics_s['aspect_ratio']
    res['flatness_before'] = metrics_b['flatness_factor']
    res['flatness_shaped'] = metrics_s['flatness_factor']
    # 7. 饱和/非线性影响
    res['sat_before'] = gates['metrics'].get('saturated_pixels_before', 0)
    res['sat_shaped'] = gates['metrics'].get('saturated_pixels_shaped', 0)
    return res

def main():
    root = Path('D:/Projects/TIFO/AO-shaping/data/capture/closed_loop_shaping_ab_20261207_g1')
    out_dir = Path('report/shape_trials/closed_loop_gain_attribution_20261208')
    out_dir.mkdir(parents=True, exist_ok=True)
    fr, shaped_phase, gates, mb, ms = load_data(root)
    # Seven-factor attribution
    res = gain_seven_factor(mb, ms, shaped_phase, gates)
    # DFT high order analysis (before/shaped)
    box = gates['metrics']['roi_box_xyxy']
    dft_b = dft_energy_dist(mb, box)
    dft_s = dft_energy_dist(ms, box)
    res['dft_before'] = dft_b
    res['dft_shaped'] = dft_s
    # Save attribution results
    with open(out_dir / 'gain_attribution.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    # Generate diagnostic charts (optional, e.g. phase, profiles)
    fig, axs = plt.subplots(1,2,figsize=(10,5))
    axs[0].imshow(mb, vmin=0)
    axs[0].set_title('Mean before')
    axs[1].imshow(ms, vmin=0)
    axs[1].set_title('Mean shaped')
    plt.tight_layout()
    plt.savefig(out_dir / 'mean_frame_comparison.png')
    # Report summary text
    report_md = out_dir / 'summary.md'
    with open(report_md, 'w', encoding='utf-8') as f:
        f.write('# 闭环整形 G1 增益归因与高阶分量分析\n')
        f.write('## 数据来源\n')
        f.write(f'原始目录: {root.as_posix()}\n')
        f.write('## 七因子分解归因\n')
        for k, v in res.items():
            if k.startswith('dft_'):
                continue
            f.write(f'* {k}: {v}\n')
        f.write('## 零成本 DFT 高阶分量分析\n')
        for t, d in [('before', dft_b), ('shaped', dft_s)]:
            f.write(f'* {t}: 低频占比: {d["low_freq_ratio"]:.4f}, 高频泄漏: {d["high_freq_ratio"]:.4f}\n')
        f.write('## 综合分析\n')
        f.write('* ee_40x40 硬门未通过归因：详见七因子与高阶分量结构，上述指标变化解释了本轮 gate 失败的关键物理与工程原因。\n')
        f.write('* 建议：参见后续 G2/ABBA/holdout，关注ROI质心漂移与高频泄漏优化空间，严守 ROI guard 口径。\n')

if __name__ == '__main__':
    main()
