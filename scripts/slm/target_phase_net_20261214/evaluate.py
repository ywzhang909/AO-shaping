"""离线评估：网络零样本 / 单位置适配（观测对 + TTO）/ 纯优化基线。

判定口径与冻结三指标完全一致（EE_ROI、核心区 CV、目标 Pearson，全部未扣减）：
分母取同曝光的平场帧（无相位命令时的渲染）总能量与核心均值，**不允许**用历史
常数替代。所有比较都在"同一曝光、同一相机窗、同一目标掩膜"下进行。

三个方法：
* ``net``    —— 训练好的生成器一次前向（零样本）。
* ``net_tto``—— 用一对观测做 CITL nuisance 标定后，从网络输出出发做少量梯度步。
* ``opt``    —— 从零相位出发、同样损失函数的纯优化（迁移优化器的离线类比），
                给两档预算（与 TTO 等步数、3 倍步数）。

结论只在模型空间成立；机上与否由冻结判据单独裁定。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from target_phase_net_20261214 import calibrate, core, data
from target_phase_net_20261214.model import PhaseGenerator, carrier_phase
from target_phase_net_20261214.train import (differentiable_metrics, flat_signal, loss_from,
                                             masks_from_target, signal_zero)


def load_generator(path: Path, device: str = "cuda") -> tuple[PhaseGenerator, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    model = PhaseGenerator(grid=int(blob["grid"]), features=tuple(blob["features"])).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def flat_reference(forward, params, nu: core.Nuisance, *, grid: int, camera_grid: int,
                   target: torch.Tensor, sig0: torch.Tensor | None = None,
                   ) -> tuple[float, float, torch.Tensor, float, float]:
    """同曝光平场参考 → (全帧未扣减总能量, 核心均值, 平场图, 台基, 平场净光能量)。

    ``sig0`` 由 :func:`signal_zero` 预计算（评估循环内一次即可）。
    """
    zeros = torch.zeros(grid, grid, device=target.device)
    with torch.no_grad():
        frame = core.render(forward, zeros, nu, params=params, grid=grid)
    _, core_mask = masks_from_target(target)
    pedestal = core.pedestal_of(params, nu)
    if sig0 is None:
        sig0 = signal_zero(forward, params, grid=grid, exposure_ms=float(nu.exposure_ms))
    flat_sig = float(flat_signal(forward, params, nu, grid=grid, sig0=sig0))
    return (float(frame.sum()), float(frame[core_mask].mean()), frame, float(pedestal),
            flat_sig)


def optimise_phase(init: torch.Tensor, nu: core.Nuisance, *, forward, params,
                   target: torch.Tensor, grid: int, steps: int, lr: float,
                   sig0: torch.Tensor) -> torch.Tensor:
    """从 ``init`` 出发最小化同一损失（与训练同定义），返回优化后的相位。"""
    phase = init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    box, core_mask = masks_from_target(target)
    pedestal = core.pedestal_of(params, nu)
    flat_sig = float(flat_signal(forward, params, nu, grid=grid, sig0=sig0))
    for _ in range(int(steps)):
        image = core.render(forward, phase, nu, params=params, grid=grid)
        metrics = differentiable_metrics(image, target, box, core_mask, pedestal, flat_sig)
        loss = loss_from(metrics, phase)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return phase.detach()


def evaluate_case(generator, *, shape: str, centre, side: float, truth: core.Nuisance,
                  forward, params, grid: int, camera_grid: int, exposure_ms: float,
                  tto_steps: int, opt_steps: int, opt_long_steps: int, tto_lr: float,
                  calib_steps: int, noise_counts: float = 3.0,
                  rng: np.random.Generator) -> dict:
    frame, probe = core.observe(forward, truth, params=params, grid=grid,
                                noise_counts=noise_counts, rng=rng)
    fit = calibrate.fit_nuisance(frame, probe, forward=forward, params=params, grid=grid,
                                 exposure_ms=exposure_ms, steps=calib_steps)
    fitted = fit["nuisance"]
    batch = data.build_batch(shape, truth, grid=grid, camera_grid=camera_grid, centre=centre,
                             side=side, probe=probe, observation=frame,
                             forward=forward, params=params)
    condition = data.condition_stack(batch).to(generator_device(generator))
    target = batch.target_camera.to(generator_device(generator))

    with torch.no_grad():
        net_phase = generator(condition)
    net_phase = net_phase.detach()

    sig0 = signal_zero(forward, params, grid=grid, exposure_ms=exposure_ms)
    phases = {
        "net": net_phase,
        "net_tto": optimise_phase(net_phase, fitted, forward=forward, params=params,
                                  target=target, grid=grid, steps=tto_steps, lr=tto_lr,
                                  sig0=sig0),
        "opt": optimise_phase(carrier_phase(grid, device=str(target.device)), fitted,
                              forward=forward, params=params, target=target, grid=grid,
                              steps=opt_steps, lr=tto_lr, sig0=sig0),
        "opt_long": optimise_phase(carrier_phase(grid, device=str(target.device)), fitted,
                                   forward=forward, params=params, target=target, grid=grid,
                                   steps=opt_long_steps, lr=tto_lr, sig0=sig0),
    }
    ee_den, core_den, _, pedestal, flat_sig = flat_reference(
        forward, params, fitted, grid=grid, camera_grid=camera_grid, target=target, sig0=sig0)
    rows: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for name, phase in phases.items():
            image = core.render(forward, phase, truth, params=params, grid=grid)
            rows[name] = core.frozen_metrics(
                image.detach().cpu().numpy(), target.cpu().numpy(),
                denominator=ee_den, core_denominator=core_den, pedestal=pedestal,
                light_denominator=flat_sig)
    return {"shape": shape, "centre": list(centre), "side": side,
            "metrics": rows, "denominator_ee": ee_den, "denominator_core": core_den,
            "flat_signal": flat_sig, "pedestal": pedestal,
            "calibration": {"loss_start": fit["loss_start"], "loss_end": fit["loss_end"],
                            "truth": truth.__dict__, "fitted": fitted.__dict__}}


def generator_device(generator) -> torch.device:
    return next(generator.parameters()).device


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="离线三指标评估（网络 vs 纯优化）")
    p.add_argument("--checkpoint", type=str,
                   default="data/debug/target_phase_net_20261214/train_r1/generator.pt")
    p.add_argument("--out", type=str, default="data/debug/target_phase_net_20261214/eval_r1")
    p.add_argument("--cases", type=int, default=2)
    p.add_argument("--grid", type=int, default=240)
    p.add_argument("--camera-grid", type=int, default=192)
    p.add_argument("--exposure-ms", type=float, default=0.1)
    p.add_argument("--tto-steps", type=int, default=150)
    p.add_argument("--opt-steps", type=int, default=150)
    p.add_argument("--opt-long-steps", type=int, default=450)
    p.add_argument("--tto-lr", type=float, default=0.08)
    p.add_argument("--calib-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261214)
    return p


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    generator, blob = load_generator(Path(a.checkpoint))
    device = generator_device(generator)
    params = core.load_base_parameters()
    xy = core.camera_window(grid=a.camera_grid)
    forward = core.build_forward(params, xy, device=str(device))
    rng = np.random.default_rng(a.seed)

    shapes = list(core.TRAIN_SHAPES) + list(core.HOLDOUT_SHAPES)
    results = []
    for shape in shapes:
        for _ in range(a.cases):
            truth = core.sample_nuisance(rng, exposure_ms=a.exposure_ms)
            side = float(rng.uniform(560.0, 640.0))
            centre = (core.TARGET_CENTRE[0] + float(rng.uniform(-24.0, 24.0)),
                      core.TARGET_CENTRE[1] + float(rng.uniform(-24.0, 24.0)))
            case = evaluate_case(generator, shape=shape, centre=centre, side=side, truth=truth,
                                 forward=forward, params=params, grid=a.grid,
                                 camera_grid=a.camera_grid, exposure_ms=a.exposure_ms,
                                 tto_steps=a.tto_steps, opt_steps=a.opt_steps,
                                 opt_long_steps=a.opt_long_steps, tto_lr=a.tto_lr,
                                 calib_steps=a.calib_steps, rng=rng)
            results.append(case)
            print(json.dumps({"shape": shape,
                              **{k: {m: round(v, 4) for m, v in r.items()}
                                 for k, r in case["metrics"].items()}}, ensure_ascii=False),
                  flush=True)

    summary = _summarise(results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"args": vars(a), "checkpoint_meta": {k: blob[k] for k in
                                                    ("grid", "features", "steps", "lr", "seed")},
               "per_case": results, "summary": summary}
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _summarise(results: list[dict]) -> dict:
    """按形状族汇总：每方法三指标中位数（主口径=未扣减，同机上判定）+ 净光诊断 + 联合胜计数。"""
    groups = {"train": list(core.TRAIN_SHAPES), "holdout": list(core.HOLDOUT_SHAPES)}
    keys = ("ee_roi", "core_cv", "target_pearson")
    keys_light = ("ee_roi_light", "core_cv_light", "target_pearson")
    summary: dict = {"groups": {}, "joint_win": {}}
    for gname, shapes in groups.items():
        rows = [r for r in results if r["shape"] in shapes]
        if not rows:
            continue
        table = {}
        for method in ("net", "net_tto", "opt", "opt_long"):
            main = np.array([[r["metrics"][method][k] for k in keys] for r in rows])
            rows_light = [[r["metrics"][method].get(k, float("nan")) for k in keys_light]
                          for r in rows]
            table[method] = {"ruling_unsub": dict(zip(keys, np.median(main, 0).tolist())),
                             "diagnostic_light": dict(zip(keys_light,
                                                          np.nanmedian(rows_light, 0).tolist()))}
        summary["groups"][gname] = table
        wins = {}
        for base in ("opt", "opt_long"):
            for cand in ("net", "net_tto"):
                wins[f"{cand}_vs_{base}"] = sum(
                    int(core.joins_win(r["metrics"][cand], r["metrics"][base])) for r in rows)
        summary["joint_win"][gname] = {**wins, "cases": len(rows)}
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
