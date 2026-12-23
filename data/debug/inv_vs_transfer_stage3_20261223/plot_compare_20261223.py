# -*- coding: utf-8 -*-
"""阶段3对照图表生成（只读分析，输入 analysis.json 与原始帧）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parent

from scripts.slm import target_phase_inversion_bench_capture_20261211 as base  # noqa: E402

ACQ = TASK_DIR / 'acq_20261223T084816Z'
PLATES_DIR = ROOT / 'data/debug/target_phase_offzero_20261211/phases'


def main() -> int:
    analysis = json.loads((ACQ / 'analysis.json').read_text(encoding='utf8'))
    frozen = analysis['frozen_denominators']
    camera_xy = np.load(PLATES_DIR / 'camera_xy.npy', allow_pickle=False)

    rec = json.loads((ACQ / 'compare_record.json').read_text(encoding='utf8'))
    frames = {}
    for row in rec['frames']:
        if str(row['path']).startswith('frames/'):
            frames.setdefault(str(row['label']), []).append(
                np.load(ACQ / row['path'], allow_pickle=False))

    for shape in ('cross', 'star'):
        objective = base._load_target_objective(shape, PLATES_DIR)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, variant in zip(axes, ('zero', 'transfer', 'inversion'), strict=True):
            label = f'{shape}_{variant}'
            arrs = frames[label]
            med = int(np.argsort([float(a.sum()) for a in arrs])[len(arrs) // 2])
            sampled = base._sample_window(arrs[med], camera_xy)
            im = ax.imshow(sampled, cmap='inferno', origin='lower')
            ax.set_title(f'{variant} (median frame)', fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f'{shape} 目标窗口内采样图像（同一曝光 {analysis["exposure_window"]["converged_exposure_ms"]} ms）')
        fig.tight_layout()
        out = TASK_DIR / f'fig_{shape}_windows.png'
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print('saved', out)

        # 三指标柱状对比
        fig, ax = plt.subplots(figsize=(8, 4.2))
        keys = ('ee_roi', 'cv', 'target_pearson')
        names = ('EE_ROI', '核心区 CV', '目标 Pearson')
        width = 0.25
        x = np.arange(len(keys))
        for i, variant in enumerate(('zero', 'transfer', 'inversion')):
            m = analysis['metrics'][shape][variant]['median']
            vals = [m[k] for k in keys]
            ax.bar(x + (i - 1) * width, vals, width, label=variant)
        ax.set_xticks(x, names)
        ax.set_title(f'{shape} 未扣减口径三指标（中位数，3 帧每变体）')
        ax.legend()
        fig.tight_layout()
        out = TASK_DIR / f'fig_{shape}_metrics.png'
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print('saved', out)

    # 与 20261211 历史批次（未门控全板显示）同指标并列
    hist = json.loads((ROOT / 'data/debug/target_phase_offzero_20261211'
                       / 'live/capture_manifest.json').read_text(encoding='utf8'))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, shape in zip(axes, ('cross', 'star'), strict=True):
        keys = ('ee_roi', 'cv', 'target_pearson')
        names = ('EE_ROI', '核心区 CV', '目标 Pearson')
        width = 0.2
        x = np.arange(len(keys))
        for i, (variant, tag) in enumerate((
                ('transfer', '本批 transfer'), ('inversion', '本批 inversion'),
                ('transfer', '20261211 transfer（未门控）'),
                ('inversion', '20261211 inversion（未门控）'))):
            if tag.startswith('本批'):
                m = analysis['metrics'][shape][variant]['median']
            else:
                m = hist['plan_results'][shape][variant]['metrics']
            vals = [m[k] for k in keys]
            ax.bar(x + (i - 1.5) * width, vals, width, label=tag)
        ax.set_xticks(x, names)
        ax.set_title(shape)
        ax.legend(fontsize=8)
    fig.suptitle('本批次（工程近似光瞳硬边门控）vs 20261211 历史批次（未门控）')
    fig.tight_layout()
    out = TASK_DIR / 'fig_vs_history.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('saved', out)
    print('FIG_OK')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
