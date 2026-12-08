# -*- coding: utf-8 -*-
"""fig_target_phase_model_20261208.py — 目标→相位离线模型训练结果图。

读取 ``data/debug/target_phase_model_dl_20261208/checkpoint/model.pt`` 与训练配置，
用与训练一致的 ``ShapeFamilyDataset`` 重新生成样本，对每个形状族画一张
(目标 | GT相位 | 预测相位 | 相位误差) 网格图，供报告引用。

用法::

    .venv\\Scripts\\python.exe scripts/ml/fig_target_phase_model_20261208.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from loguru import logger

logger.remove()

from ml.gsnet.model import FourierGSNet, angular_difference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_target_phase_model_20261208 import (
    HELD_OUT_SHAPES,
    TRAIN_SHAPES,
    ShapeFamilyDataset,
    ShapeSplitConfig,
)

OUT = REPO / "data/debug/target_phase_model_dl_20261208"


def _render_row(
    axs: list,
    target: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> None:
    """画一行 4 格: 目标 | GT 相位 | 预测相位 | 相位误差。"""
    err = angular_difference(
        torch.from_numpy(pred - pred.mean()),
        torch.from_numpy(gt - gt.mean()),
    ).numpy()

    def _im(ax, data, cmap, vmin, vmax, lbl):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(lbl, fontsize=8)
        ax.axis("off")
        return im

    _im(axs[0], target, "gray", target.min(), target.max(), "target")
    _im(axs[1], gt, "twilight", -np.pi, np.pi, "GS GT phase")
    _im(axs[2], pred, "twilight", -np.pi, np.pi, "pred phase")
    _im(axs[3], err, "RdBu", -np.pi, np.pi, "phase err")
    axs[0].set_ylabel(title, fontsize=8)


def main() -> int:
    ckpt = torch.load(OUT / "checkpoint/model.pt", map_location="cpu", weights_only=False)
    cfg_c = ckpt["config"]
    cfg = ShapeSplitConfig(grid=cfg_c["grid"])
    model = FourierGSNet(num_layers=cfg_c["num_layers"], base_channels=cfg_c["base_channels"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    device = "cpu"

    panels: list[tuple[str, tuple[str, ...]]] = [
        ("train_shapes", TRAIN_SHAPES),
        ("held_out_shapes", HELD_OUT_SHAPES),
    ]
    for tag, shapes in panels:
        ds = ShapeFamilyDataset(shapes, 8, cfg)
        fig, axs = plt.subplots(8, 4, figsize=(10, 20))
        for i in range(8):
            source = ds.source_intensity[i]
            target = ds.target_intensity[i]
            gt = ds.gt_phase[i]
            with torch.no_grad():
                pred = model(source[None], target[None])[0, 0]
            _render_row(
                list(axs[i]),
                target.squeeze(0).numpy(),
                gt.squeeze(0).numpy(),
                pred.squeeze(0).numpy(),
                ds.labels[i],
            )
        fig.suptitle(f"target → phase  (FourierGSNet, {tag})", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"phase_grid_{tag}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"[fig] {OUT / f'phase_grid_{tag}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
