# -*- coding: utf-8 -*-
"""反演补强对照实验（只读冻结模型，输出到本车道 evidence/）。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "data/debug/forward_inverse_ready_20261228"
for p in (str(ROOT), str(ROOT / "src"), str(OLD)):
    if p not in sys.path:
        sys.path.insert(0, p)

import frozen_inverse_ready_20261228 as old  # noqa: E402


def run_config(forward, zero, affine, xy, target, cfg):
    grid_size = int(forward.params.grid_size)
    visible = old._visible_rows_for(grid_size)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    init = cfg.get("init", "zero")
    if init == "zero":
        theta0 = np.zeros((visible, grid_size), dtype=np.float32)
    elif init == "random":
        theta0 = rng.uniform(-np.pi, np.pi, size=(visible, grid_size)).astype(np.float32)
    elif init == "small_random":
        theta0 = rng.normal(0.0, float(cfg.get("init_scale", 0.3)), size=(visible, grid_size)).astype(np.float32)
    else:
        raise ValueError(init)
    theta = torch.tensor(theta0, dtype=torch.float32, device=forward.device, requires_grad=True)
    target_t = torch.as_tensor(np.asarray(target, dtype=np.float32), device=forward.device)
    steps = int(cfg["steps"])
    opt_name = cfg.get("optimizer", "adam")
    lr = float(cfg["lr"])
    w_pear = float(cfg.get("w_pear", 1.0))
    w_l2 = float(cfg.get("w_l2", 1.0))
    w_tv = float(cfg.get("w_tv", 0.0))
    wrap_in_loop = bool(cfg.get("wrap_in_loop", False))

    def wrapped(x: torch.Tensor) -> torch.Tensor:
        if not wrap_in_loop:
            return x
        r = torch.remainder(x + torch.pi, 2.0 * torch.pi) - torch.pi
        return r
    if opt_name == "adam":
        optimizer = torch.optim.Adam([theta], lr=lr)
    elif opt_name == "lbfgs":
        optimizer = torch.optim.LBFGS([theta], lr=lr, max_iter=1, history_size=20, line_search_fn="strong_wolfe")
    else:
        raise ValueError(opt_name)
    sched = cfg.get("schedule", "constant")
    if sched == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    else:
        scheduler = None
    losses = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        grid = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=forward.device)
        grid = torch.cat([wrapped(theta), grid[visible:]], dim=0)
        cal, _ = old.predict_calibrated(forward, zero, affine, grid, xy)
        p = cal.clamp_min(0.0)
        p_norm = p / (p.sum() + 1e-12)
        t_norm = target_t / (target_t.sum() + 1e-12)
        l2 = ((p_norm - t_norm) ** 2).sum() * target_t.numel()
        pz = p - p.mean()
        tz = target_t - target_t.mean()
        pear = (pz * tz).sum() / (torch.sqrt((pz * pz).sum() * (tz * tz).sum()) + 1e-12)
        loss = w_pear * (1.0 - pear) + w_l2 * l2
        if w_tv > 0:
            # 仅对可见行内相邻差做平滑惩罚（cos 差）
            dx = torch.cos(theta[:, 1:] - theta[:, :-1])
            dy = torch.cos(theta[1:] - theta[:-1])
            loss = loss + w_tv * 0.5 * ((1 - dx).mean() + (1 - dy).mean())
        loss.backward()
        return loss

    t0 = time.time()
    for step in range(steps):
        if opt_name == "lbfgs":
            loss = optimizer.step(closure)
        else:
            optimizer.zero_grad(set_to_none=True)
            loss = closure()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        if step == 0 or (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
            losses.append([step + 1, float(loss.detach())])
    elapsed = time.time() - t0
    zeros_tail = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=forward.device)
    raw_grid = torch.cat([theta, zeros_tail[visible:]], dim=0)
    deployed_in_mem = torch.cat([wrapped(theta), zeros_tail[visible:]], dim=0)
    grid_np = deployed_in_mem.detach().cpu().numpy().astype(np.float64)
    wrapped_np = np.remainder(grid_np, 2.0 * np.pi)
    wrapped_np = np.where(wrapped_np > np.pi, wrapped_np - 2.0 * np.pi, wrapped_np)
    wrapped_np[visible:] = 0.0
    # 与旧入口落盘后重载等价：to_panel -> panel_grid
    reloaded_grid = old.panel_grid(old.to_panel(wrapped_np).astype(np.float64), grid_size)
    with torch.no_grad():
        cal_t, raw_t = old.predict_calibrated(forward, zero, affine, reloaded_grid, xy)
        cal_u, raw_u = old.predict_calibrated(forward, zero, affine, raw_grid, xy)
    cal = cal_t.detach().cpu().numpy().astype(np.float64)
    raw = raw_t.detach().cpu().numpy().astype(np.float64)
    m = old.target_metrics(cal, target)
    m_unwrapped = old.target_metrics(cal_u.detach().cpu().numpy().astype(np.float64), target)
    p = torch.as_tensor(cal, dtype=torch.float32, device=forward.device).clamp_min(0.0)
    p_norm = p / (p.sum() + 1e-12)
    t_norm = target_t / (target_t.sum() + 1e-12)
    l2v = float((((p_norm - t_norm) ** 2).sum() * target_t.numel()).item())
    mask = target > 0.5
    phase_max = float(np.abs(reloaded_grid).max())
    return {
        "config": cfg,
        "elapsed_seconds": elapsed,
        "loss_history": losses,
        "metrics_calibrated_deployed": m,
        "metrics_calibrated_unwrapped": m_unwrapped,
        "metrics_raw_deployed": old.target_metrics(raw, target),
        "l2_deployed": l2v,
        "phase_max_rad": phase_max,
        "mean_inside": float(cal[mask].mean()),
        "mean_outside": float(cal[~mask].mean()),
        "theta": reloaded_grid.copy(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target", default="rectangle")
    ap.add_argument("--configs", required=True, help="JSON list of configs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    forward, zero, xy, meta, affine = old.build_chain(args.device)
    manifest = json.loads((OLD / "phases/manifest.json").read_text(encoding="utf-8"))
    spec = manifest["targets"][args.target]["spec"]
    target = old.sample_target_mask(xy, spec)
    cfgs = json.loads(Path(args.configs).read_text(encoding="utf-8"))
    results = []
    for cfg in cfgs:
        res = run_config(forward, zero, affine, xy, target, cfg)
        theta = res.pop("theta")
        results.append(res)
        m = res["metrics_calibrated_deployed"]
        mu = res["metrics_calibrated_unwrapped"]
        print(
            f"{cfg.get('name', cfg)}: pear_dep={m['target_pearson']:.4f} pear_unw={mu['target_pearson']:.4f} "
            f"ee={m['ee_roi']:.4f} cv={m['core_cv']:.4f} l2={res['l2_deployed']:.4f} "
            f"in/out={res['mean_inside']:.2f}/{res['mean_outside']:.2f} "
            f"t={res['elapsed_seconds']:.1f}s"
        )
        sys.stdout.flush()
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
