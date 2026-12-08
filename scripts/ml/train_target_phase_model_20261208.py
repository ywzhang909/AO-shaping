# -*- coding: utf-8 -*-
"""train_target_phase_model_20261208.py — 目标→相位 离线模型训练与泛化审计.

目标 (Goal): 训练一个 (目标整形形状) -> SLM 相位 的深度学习模型, 并量化
(a) 相位空间预测精度 (圆形 MAE / cosine 相似度) 与 (b) 对训练中**未出现**的
目标形状族 (held-out shape family) 的泛化能力。全程离线 (合成 Gerchberg–Saxton
数据), 不依赖 SLM/CCD。

为什么用合成 GS 数据
----------------------
全仓库唯一带目标掩膜的真实数据仅 `pilot_multishape_20261128_4shapes` 8 组
(4 形状 × seed/final), 不存在 (帧,目标)->相位 真实训练对。因此本实验是
**显式不可上机验证**的离线模型实验 (见 `report/shape_trials/target_phase_readiness_20261208/`
的结论 §9): 它量化的是模型在合成物理下的相位恢复精度与未见形状泛化, 不构成
机上效果声明。

按相位族划分
--------------
训练/验证/测试按**目标形状族**划分 (而非按像素随机拆分): 训练形状族
``TRAIN_SHAPES`` 完全不参与评估的 held-out 形状族 ``HELD_OUT_SHAPES``。
held-out 形状在训练中从未出现, 因此任何 held-out 指标都是"未见形状"泛化证据。

固定预处理
------------
与训练/推理一致: source/target 强度归一化 (各自除以 max), 相位以圆形差
(angular difference) 度量并平移居中 (减去面板均值), 与
`ml.gsnet` 管线保持一致。

用法::

    .venv\\Scripts\\python.exe scripts/ml/train_target_phase_model_20261208.py \
        --out data/debug/target_phase_model_dl_20261208
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

# 抑制 loguru 噪声后再 import 依赖 loguru 的模块。
from loguru import logger

logger.remove()

from ml.gsnet.dataset import compute_gs_phase, make_source_intensity, make_target
from ml.gsnet.evaluate import compute_sample_metrics
from ml.gsnet.model import FourierGSNet, angular_difference
from ml.gsnet.train import train_gsnet

# --------------------------------------------------------------------------- #
# 形状族划分 (目标形状 = 相位族的自然分组轴)
# --------------------------------------------------------------------------- #
TRAIN_SHAPES: tuple[str, ...] = ("square", "circle", "gaussian", "ring")
HELD_OUT_SHAPES: tuple[str, ...] = ("cross", "checker")


@dataclass
class ShapeSplitConfig:
    """训练/评估数据集构造参数 (冻结配置, 与 CLI 默认同源)。"""

    grid: int = 64
    source_type: str = "gaussian"
    gs_iterations: int = 60
    n_train: int = 640
    n_eval: int = 160
    size_lo: float = 0.15  # 目标边长占 grid 比例下限
    size_hi: float = 0.45  # 上限
    train_shapes: tuple[str, ...] = TRAIN_SHAPES
    held_out_shapes: tuple[str, ...] = HELD_OUT_SHAPES


class ShapeFamilyDataset(Dataset):
    """按目标形状族固定划分的合成数据集。

    每个样本 ``(source, target, gt_phase, shape_label)``。形状按确定性循环
    分配 (不是随机), 保证每个形状族在集合内都出现且数量均衡; 尺寸在
    ``[size_lo, size_hi] * grid`` 内随机。
    """

    def __init__(self, shapes: tuple[str, ...], n_samples: int, cfg: ShapeSplitConfig) -> None:
        super().__init__()
        if not shapes:
            raise ValueError("shapes must be non-empty")
        self.shapes = tuple(shapes)
        self.n_samples = n_samples
        self.cfg = cfg
        grid = cfg.grid
        rng = np.random.default_rng(20261208)

        source_np = make_source_intensity(grid, cfg.source_type, rng)
        source_amp_np = np.sqrt(np.maximum(source_np, 0.0))
        self.source_intensity = torch.from_numpy(
            source_np[None, None].astype(np.float32)
        ).repeat(n_samples, 1, 1, 1)

        targets_np: list[np.ndarray] = []
        labels: list[str] = []
        for i in range(n_samples):
            shape = self.shapes[i % len(self.shapes)]
            size = int(rng.uniform(cfg.size_lo, cfg.size_hi) * grid)
            targets_np.append(make_target(shape, size, grid, rng))
            labels.append(shape)
        target_stack = np.stack(targets_np)  # (N, grid, grid)
        self.target_intensity = torch.from_numpy(target_stack[:, None].astype(np.float32))

        source_amp = torch.from_numpy(
            np.broadcast_to(source_amp_np[None, None], (n_samples, 1, grid, grid)).copy()
        ).float()
        target_amp = torch.sqrt(self.target_intensity + 1e-12)
        self.gt_phase = compute_gs_phase(source_amp, target_amp, cfg.gs_iterations)
        self.labels = labels

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        return (
            self.source_intensity[idx],
            self.target_intensity[idx],
            self.gt_phase[idx],
            self.labels[idx],
        )


def _normalize(x: np.ndarray) -> np.ndarray:
    """强度归一化 (除以 max; 训练/推理一致)。"""
    m = x.max()
    return x / m if m > 0 else x


def evaluate_split(
    model: FourierGSNet,
    dataset: ShapeFamilyDataset,
    device: str,
    label: str,
) -> dict[str, float]:
    """评估一个形状族集合: 相位精度 + 前向整形质量 (模型物理)。"""
    model.eval()
    phase_mae_list: list[float] = []
    cosine_list: list[float] = []
    corr_list: list[float] = []
    ee_list: list[float] = []
    cv_list: list[float] = []
    by_shape: dict[str, dict[str, list[float]]] = {}

    with torch.no_grad():
        for i in range(dataset.n_samples):
            source = dataset.source_intensity[i].to(device)
            target = dataset.target_intensity[i].to(device)
            gt = dataset.gt_phase[i].to(device)
            pred = model(source[None], target[None])[0]  # (1,H,W)

            shape = dataset.labels[i]
            # 相位居中 (减去面板均值) 后度量圆形差。
            gt_c = gt - gt.mean()
            pred_c = pred - pred.mean()
            diff = angular_difference(pred_c, gt_c)
            pmae = float(diff.abs().mean().cpu())
            cos = float(
                torch.cos(diff).mean().cpu()
            )
            phase_mae_list.append(pmae)
            cosine_list.append(cos)

            # 前向整形质量 (模型自身物理下的远场 vs 目标)。
            m = compute_sample_metrics(pred, gt, source, target)
            corr_list.append(m.far_correlation)
            ee_list.append(m.encircled_energy)
            cv_list.append(m.uniformity_cv)

            by_shape.setdefault(shape, {"phase_mae": [], "cosine": [], "corr": [], "ee": [], "cv": []})
            by_shape[shape]["phase_mae"].append(pmae)
            by_shape[shape]["cosine"].append(cos)
            by_shape[shape]["corr"].append(m.far_correlation)
            by_shape[shape]["ee"].append(m.encircled_energy)
            by_shape[shape]["cv"].append(m.uniformity_cv)

    def agg(v: list[float]) -> float:
        return float(np.mean(v)) if v else float("nan")

    out: dict[str, float] = {
        "label": float(label == "train"),  # placeholder, replaced below
        "phase_mae_mean": agg(phase_mae_list),
        "phase_cosine_mean": agg(cosine_list),
        "far_corr_mean": agg(corr_list),
        "ee_roi_mean": agg(ee_list),
        "cv_mean": agg(cv_list),
        "n": float(len(phase_mae_list)),
    }
    # 每个形状族单独聚合。
    out["per_shape"] = float(0)  # replaced with dict below
    out.pop("per_shape")
    out["per_shape"] = {
        s: {
            "phase_mae_mean": agg(v["phase_mae"]),
            "phase_cosine_mean": agg(v["cosine"]),
            "far_corr_mean": agg(v["corr"]),
            "ee_roi_mean": agg(v["ee"]),
            "cv_mean": agg(v["cv"]),
            "n": float(len(v["phase_mae"])),
        }
        for s, v in by_shape.items()
    }
    out.pop("label")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/debug/target_phase_model_dl_20261208")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="快速冒烟 (小数据集/少 epoch)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        cfg = ShapeSplitConfig(n_train=64, n_eval=16)
        epochs = 2
    else:
        cfg = ShapeSplitConfig()
        epochs = args.epochs

    device = "cpu" if args.force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device} grid={cfg.grid} epochs={epochs}")

    t0 = time.time()

    train_ds = ShapeFamilyDataset(cfg.train_shapes, cfg.n_train, cfg)
    eval_ds = ShapeFamilyDataset(cfg.train_shapes, cfg.n_eval, cfg)
    heldout_ds = ShapeFamilyDataset(cfg.held_out_shapes, cfg.n_eval, cfg)

    # 训练用 3 元组适配 (丢弃 shape 标签; 训练集按形状族固定划分, 不做像素级 shuffle)。
    class _TrainOnly(torch.utils.data.Dataset):
        def __init__(self, ds: ShapeFamilyDataset) -> None:
            self._ds = ds

        def __len__(self) -> int:
            return len(self._ds)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            s, t, g, _ = self._ds[idx]
            return s, t, g

    loader = DataLoader(
        _TrainOnly(train_ds), batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    model = FourierGSNet(
        num_layers=args.num_layers, base_channels=args.base_channels
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] model params={n_params}")

    result = train_gsnet(
        model, loader, epochs, lr=args.lr, device=device, seed=args.seed
    )
    print(f"[train] best_epoch={result.best_epoch} best_loss={result.best_loss:.4f} "
          f"seconds={result.seconds:.1f}")

    # ---- 评估: 训练形状族 vs held-out (未见) 形状族 ----
    train_metrics = evaluate_split(model, eval_ds, device, "train_shapes")
    heldout_metrics = evaluate_split(model, heldout_ds, device, "held_out_shapes")

    evidence = {
        "meta": {
            "script": "scripts/ml/train_target_phase_model_20261208.py",
            "date": "2026-12-08",
            "device": device,
            "grid": cfg.grid,
            "epochs": epochs,
            "num_layers": args.num_layers,
            "base_channels": args.base_channels,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "n_params": n_params,
            "train_shapes": list(cfg.train_shapes),
            "held_out_shapes": list(cfg.held_out_shapes),
            "gs_iterations": cfg.gs_iterations,
            "source_type": cfg.source_type,
            "best_epoch": result.best_epoch,
            "best_loss": result.best_loss,
            "train_seconds": result.seconds,
            "preprocessing": "intensity max-normalized; phase mean-centered; "
                            "angular-difference metrics",
        },
        "train_shapes": train_metrics,
        "held_out_shapes": heldout_metrics,
    }

    # 相位精度对比表 (train vs held-out) 写入顶层摘要。
    summary = {
        "phase_mae_mean": {
            "train_shapes": train_metrics["phase_mae_mean"],
            "held_out_shapes": heldout_metrics["phase_mae_mean"],
        },
        "phase_cosine_mean": {
            "train_shapes": train_metrics["phase_cosine_mean"],
            "held_out_shapes": heldout_metrics["phase_cosine_mean"],
        },
        "far_corr_mean": {
            "train_shapes": train_metrics["far_corr_mean"],
            "held_out_shapes": heldout_metrics["far_corr_mean"],
        },
        "ee_roi_mean": {
            "train_shapes": train_metrics["ee_roi_mean"],
            "held_out_shapes": heldout_metrics["ee_roi_mean"],
        },
        "cv_mean": {
            "train_shapes": train_metrics["cv_mean"],
            "held_out_shapes": heldout_metrics["cv_mean"],
        },
    }
    evidence["summary"] = summary

    evidence_path = out / "evidence.json"
    with open(evidence_path, "w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2)

    # 保存 best 检查点。
    ckpt_dir = out / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "config": {
            "num_layers": args.num_layers, "base_channels": args.base_channels,
            "grid": cfg.grid,
        }},
        ckpt_dir / "model.pt",
    )

    print("\n[result] phase MAE (rad):")
    print(f"  train_shapes   = {train_metrics['phase_mae_mean']:.4f}")
    print(f"  held_out_shapes= {heldout_metrics['phase_mae_mean']:.4f}")
    print("[result] phase cosine:")
    print(f"  train_shapes   = {train_metrics['phase_cosine_mean']:.4f}")
    print(f"  held_out_shapes= {heldout_metrics['phase_cosine_mean']:.4f}")
    print("[result] forward far_corr / ee_roi / cv:")
    print(f"  train_shapes   = {train_metrics['far_corr_mean']:.4f} / "
          f"{train_metrics['ee_roi_mean']:.4f} / {train_metrics['cv_mean']:.4f}")
    print(f"  held_out_shapes= {heldout_metrics['far_corr_mean']:.4f} / "
          f"{heldout_metrics['ee_roi_mean']:.4f} / {heldout_metrics['cv_mean']:.4f}")
    print(f"\n[done] evidence -> {evidence_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
