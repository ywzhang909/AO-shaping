"""物理约束的离线训练（DeepCGH 式：无相位标签，损失落在远场强度上）。

每一步的流程：采样目标与 nuisance → 由虚拟台架生成一对观测（探测相位下的帧）→
网络吃条件通道输出控制相位 → 冻结前向渲染远场 → 与目标掩膜算冻结三指标的
可微版本 → 反传。没有相位监督，也没有第二套 FFT。

参数（全部写入结果文件，可复现）：
``--steps`` 迭代数、``--lr`` 学习率、``--exposure-ms`` 训练曝光（评估沿用同一值）、
``--grid`` 控制网格、``--camera-grid`` 相机软件窗采样数。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from target_phase_net_20261214 import core, data
from target_phase_net_20261214.model import build_generator, parameter_count

#: 损失权重（固定；与冻结三指标一一对应，便于阅读）。
LOSS_WEIGHTS = {"ee": 1.0, "cv": 0.4, "pearson": 1.2, "l1": 0.8, "smooth": 2e-4}


def masks_from_target(target_cam: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """目标掩膜 → (框掩膜, 腐蚀后的核心掩膜)，腐蚀口径同 ``ShapeObjective``。

    细线目标（如网格）在 192 采样下腐蚀两轮可能为空；此时逐级退到一轮，再退到
    框本身，并在返回值里保持非空（否则 CV 无法定义）。退化情形由调用方记录。
    """
    from scipy.ndimage import binary_erosion

    box_np = (target_cam.detach().cpu().numpy() > 0.5)
    core_np = binary_erosion(box_np, iterations=2)
    if not core_np.any():
        core_np = binary_erosion(box_np, iterations=1)
    if not core_np.any():
        core_np = box_np
    dev = target_cam.device
    box = torch.as_tensor(box_np, device=dev)
    core_mask = torch.as_tensor(core_np, device=dev)
    return box, core_mask


def differentiable_metrics(image: torch.Tensor, target: torch.Tensor,
                           box: torch.Tensor, core_mask: torch.Tensor,
                           pedestal: float, flat_signal: float) -> dict[str, torch.Tensor]:
    """模型空间可微三指标（训练用）：扣台基的净光能量口径。

    窗内平场真实光能量远小于 ``pedestal×N``，未扣减 EE 会退化（可 >1、被常数项主导）。
    故本函数与 :func:`core.frozen_metrics` 的 ``_light`` 口径一致：分子分母同除台基，
    只保留光信号。``flat_signal`` 是参考平场的**净光能量**（常数，见 :func:`flat_signal`），
    用固定分母而非逐帧自归一，避免网络靠整体变暗作弊。Pearson 对常数平移不变。
    """
    eps = 1e-6
    p = float(pedestal)
    sig = (image - p).clamp_min(0.0)
    ee = sig[box].sum() / (float(flat_signal) + eps)
    core_sig = sig[core_mask]
    # CV 分母钳位：核心区净光均值趋零（目标离轴、平场在目标处无光）时 σ/mean 爆炸；
    # 训练用 5% 峰值作下限正则，裁定口径（core.frozen_metrics）仍为纯 σ/mean。
    ref = 0.05 * sig.max()
    cv = core_sig.std() / (core_sig.mean().abs() + ref + eps)
    a = image.reshape(-1) - image.mean()
    b = target.reshape(-1) - target.mean()
    pearson = (a * b).sum() / (a.norm() * b.norm() + eps)
    peak = sig.max().clamp_min(eps)
    l1 = (sig / peak - target).abs().mean()
    return {"ee": ee, "cv": cv, "pearson": pearson, "l1": l1}


def flat_signal(forward, params, nu: core.Nuisance, *, grid: int,
                sig0: torch.Tensor | None = None) -> torch.Tensor:
    """参考平场的**净光能量**（去掉台基；不含零级外的暗计数）。

    ``sig0`` 由 :func:`signal_zero` 预计算；未给则现算一次前向。零级斑属于光信号，
    包含在 ``sig0`` 内（窗内见到的零级边缘照常计入平场参考）。
    """
    if sig0 is None:
        sig0 = signal_zero(forward, params, grid=grid, exposure_ms=float(nu.exposure_ms))
    return sig0.sum() * float(nu.relative_gain)


def signal_zero(forward, params, *, grid: int, exposure_ms: float) -> torch.Tensor:
    """零相位、去掉背景/偏置后的信号图（一次前向，训练循环外预计算）。"""
    with torch.no_grad():
        out0 = forward.predict(torch.zeros(grid, grid, device=forward.device),
                               exposure_ms=float(exposure_ms))[0]
    bias = float(getattr(params, "bias_counts", 0.0)) / max(float(exposure_ms), 1e-6)
    return out0 - float(params.background) - bias


def loss_from(metrics: dict[str, torch.Tensor], phase: torch.Tensor) -> torch.Tensor:
    w = LOSS_WEIGHTS
    smooth = ((phase[1:] - phase[:-1]).abs().mean() + (phase[:, 1:] - phase[:, :-1]).abs().mean())
    # EE 项在 1 处截断：超过平场参考的聚光不再获得奖励。离轴整形可合法产生 EE>1，
    # 但不截断会让这一无界项主导损失（实测 1500 步后 EE≈1.02 而 Pearson 仍在 0）。
    # 仅训练口径；裁定用的 core.frozen_metrics 不做截断。
    ee_term = 1.0 - metrics["ee"].clamp(max=1.0)
    return (w["ee"] * ee_term + w["cv"] * metrics["cv"]
            + w["pearson"] * (1.0 - metrics["pearson"]) + w["l1"] * metrics["l1"]
            + w["smooth"] * smooth)


def fit(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device

    params = core.load_base_parameters()
    xy = core.camera_window(grid=args.camera_grid)
    forward = core.build_forward(params, xy, device=device)
    generator = build_generator(args.grid, device, features=tuple(args.features))
    opt = torch.optim.Adam(generator.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    history: list[dict[str, float]] = []
    started = time.time()
    pool = data.observation_pool(forward, params, grid=args.grid, count=args.pool,
                                 exposure_ms=args.exposure_ms, seed=args.seed + 7)
    sig0 = signal_zero(forward, params, grid=args.grid, exposure_ms=args.exposure_ms)
    print(json.dumps({"pool": len(pool), "seconds": round(time.time() - started, 1)}), flush=True)
    for step in range(1, args.steps + 1):
        shape = str(core.TRAIN_SHAPES[int(rng.integers(0, len(core.TRAIN_SHAPES)))])
        side = float(rng.uniform(560.0, 640.0))
        centre = (core.TARGET_CENTRE[0] + float(rng.uniform(-24.0, 24.0)),
                  core.TARGET_CENTRE[1] + float(rng.uniform(-24.0, 24.0)))
        nu, frame, probe = pool[int(rng.integers(0, len(pool)))]
        batch = data.build_batch(shape, nu, grid=args.grid, camera_grid=args.camera_grid,
                                 centre=centre, side=side, probe=probe,
                                 observation=frame, forward=forward, params=params)
        condition = data.condition_stack(batch).to(device)
        target = batch.target_camera.to(device)
        box, core_mask = masks_from_target(target)

        phase = generator(condition)
        image = core.render(forward, phase, nu, params=params, grid=args.grid)
        pedestal = core.pedestal_of(params, nu)
        flat_sig = float(flat_signal(forward, params, nu, grid=args.grid, sig0=sig0))
        metrics = differentiable_metrics(image, target, box, core_mask, pedestal, flat_sig)
        loss = loss_from(metrics, phase)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == 1:
            record = {"step": step, "loss": float(loss.detach()),
                      **{k: float(v.detach()) for k, v in metrics.items()},
                      "seconds": round(time.time() - started, 1)}
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if getattr(args, "save_every", 0) and step % args.save_every == 0:
            _save(Path(args.out), generator, args, step)

    out = Path(args.out)
    _save(out, generator, args, args.steps)
    summary = {"args": vars(args), "parameters": parameter_count(generator),
               "loss_weights": LOSS_WEIGHTS, "history": history,
               "elapsed_s": round(time.time() - started, 1)}
    (out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    return summary


def _save(out: Path, generator, args: argparse.Namespace, step: int) -> None:
    """保存检查点（训练中途定期覆盖写，防止中断后无模型可评估）。"""
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": generator.state_dict(),
                "grid": args.grid, "features": list(args.features),
                "camera_grid": args.camera_grid, "exposure_ms": args.exposure_ms,
                "steps": args.steps, "saved_step": int(step), "lr": args.lr,
                "seed": args.seed, "carrier": True,
                "train_shapes": list(core.TRAIN_SHAPES),
                "holdout_shapes": list(core.HOLDOUT_SHAPES)},
               out / "generator.pt")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="物理约束离线训练（target→phase）")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--pool", type=int, default=96)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--grid", type=int, default=240)
    p.add_argument("--camera-grid", type=int, default=192)
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--features", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str,
                   default="data/debug/target_phase_net_20261214/train")
    return p


if __name__ == "__main__":
    fit(_parser().parse_args())
