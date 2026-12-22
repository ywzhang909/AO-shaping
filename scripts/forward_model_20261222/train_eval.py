"""四类候选模型的训练、留出评测、迁移恢复曲线与可微闭环。

所有输入均来自 prepare.py 生成的唯一图样样本；不接触设备、不修改原始采集。
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.forward_model_20261222 import metrics as MET
from scripts.forward_model_20261222 import models as M
from scripts.forward_model_20261222 import run_meta

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "debug" / "forward_model_20261222"
SAMPLES = WORK / "dataset" / "samples.npz"
MODELS = WORK / "models"
EVAL = WORK / "eval"
GRAD = WORK / "gradients"
SEED = 20261222
# 归一化光强均值约 1/N，MSE 及其梯度很小；反向传播前统一缩放以避开 Adam 的 eps 抑制，
# 记录的损失与指标仍为原始归一化 MSE。
LOSS_SCALE = 1_000_000.0
CANDIDATES = ("P", "D", "H", "L")
N_GRID = (0, 2, 8, 32, 128)
TRANSFER = (
    ("sim_to_A", "A_train", "holdout", N_GRID, 250),
    ("A_to_B", "B_train", "B_test", N_GRID, 120),
    ("A_to_C", "C_train", "C_test", N_GRID, 120),
    ("A_to_D", "D_train", "D_test", (0, 2, 8, 32), 120),
)


def load_samples() -> dict[str, dict[str, np.ndarray]]:
    """Load all unique-pattern sample groups from samples.npz."""
    z = np.load(SAMPLES)
    names = sorted({k.split("__")[0] for k in z.files})
    return {name: {key.split("__")[1]: z[key] for key in z.files if key.startswith(name + "__")} for name in names}


def build_model(name: str, *, alpha_init: float = -4.0) -> torch.nn.Module:
    """Instantiate one frozen candidate architecture from the fitted P base."""
    if name == "P":
        return M.PhysicsForward(fit_alpha=True)
    if name == "D":
        return M.DirectCNN()
    if name == "H":
        return M.HybridModel(M.PhysicsForward(learnable=False, alpha_init=alpha_init))
    if name == "L":
        return M.LearnedPhysicsModel(alpha_init=alpha_init)
    raise ValueError(f"unknown candidate {name}")


def tensor_group(group: dict[str, np.ndarray], *, count: int | None = None, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Convert a sample group to torch tensors, optionally truncated to the first ``count``."""
    n = len(group["image"]) if count is None else min(count, len(group["image"]))
    out: dict[str, torch.Tensor] = {}
    for key in ("phase_pupil", "phase_full", "image", "exposure_ms"):
        out[key] = torch.as_tensor(group[key][:n], dtype=torch.float32, device=device)
    return out


def forward_batch(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Call the candidate with its frozen input representation."""
    if isinstance(model, M.DirectCNN):
        return model(batch["phase_full"], batch["exposure_ms"])
    return model(batch["phase_pupil"], batch["exposure_ms"])


def fit(model: torch.nn.Module, group: dict[str, np.ndarray], *, steps: int, lr: float = 1e-3, count: int | None = None, seed: int = SEED, device: str = "cuda") -> dict[str, Any]:
    """Fit trainable parameters on one sample group with a deterministic order."""
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {"steps": 0, "loss_start": None, "loss_end": None}
    data = tensor_group(group, count=count, device=device)
    n = len(data["image"])
    effective_lr = 0.5 if isinstance(model, M.PhysicsForward) else lr
    opt = torch.optim.Adam(trainable, lr=effective_lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(n, generator=gen)
    loss_start: float | None = None
    loss_end: float | None = None
    batch_size = min(32, n)
    for step in range(steps):
        model.train()
        idx = order[(step * batch_size) % n : (step * batch_size) % n + batch_size]
        if len(idx) < batch_size:
            idx = torch.cat((idx, order[: batch_size - len(idx)]))
        sub = {k: v[idx] for k, v in data.items()}
        opt.zero_grad(set_to_none=True)
        loss = M.normalized_mse(forward_batch(model, sub), sub["image"])
        (loss * LOSS_SCALE).backward()
        opt.step()
        value = float(loss.detach().cpu())
        loss_start = value if loss_start is None else loss_start
        loss_end = value
    return {"steps": steps, "samples": n, "loss_start": loss_start, "loss_end": loss_end}


def evaluate(model: torch.nn.Module, group: dict[str, np.ndarray], *, device: str = "cuda") -> dict[str, Any]:
    """Compute all frozen metrics per unique pattern plus their median."""
    pred = M.predict_numpy(
        model.to(device),
        group["phase_pupil"],
        group["exposure_ms"],
        phase_full=group.get("phase_full"),
        batch_size=32,
    )
    rows = [MET.one_sample(pred[i], group["image"][i]) for i in range(len(group["image"]))]
    return {"median": MET.summarize(rows), "per_sample": rows, "n": len(rows)}


def save_model(model: torch.nn.Module, name: str, tag: str, *, fit_info: dict[str, Any]) -> None:
    """Persist checkpoint and audit sidecar."""
    pt = MODELS / f"{name}_{tag}.pt"
    meta = {
        "candidate": name,
        "tag": tag,
        "seed": SEED,
        "fit": fit_info,
        "physics_parameters": model.physics_parameters()
        if hasattr(model, "physics_parameters")
        else (model.physics.physics_parameters() if hasattr(model, "physics") else None),
        **run_meta.record(pt, pt.with_suffix(".json")),
    }
    M.save_checkpoint(model, pt, meta)


def load_model(name: str, tag: str, device: str = "cuda") -> torch.nn.Module:
    """Load a saved candidate checkpoint."""
    model = build_model(name)
    state = torch.load(MODELS / f"{name}_{tag}.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device)


def noise_floor(samples: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Frozen repeat-frame noise floor on the 30 holdout patterns."""
    h = samples["holdout"]
    rows = [MET.one_sample(h["half_a"][i], h["half_b"][i]) for i in range(len(h["image"]))]
    return {"median": MET.summarize(rows), "n": len(rows)}


def paired_table(reference: dict[str, Any], other: dict[str, Any], *, key: str = "nrmse") -> dict[str, Any]:
    """Frozen paired-effect validity check (reference lower-is-better)."""
    return MET.paired_effect(reference["per_sample"], other["per_sample"], key, lower_better=True)


def stage_base(samples: dict[str, dict[str, np.ndarray]], device: str) -> None:
    """Train sim-only and A-only base models and score the 30 frozen holdouts."""
    EVAL.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"seed": SEED, "noise_floor": noise_floor(samples), "bases": {}}
    for tag, train_key in (("sim", "sim"), ("A", "A_train")):
        out["bases"][tag] = {}
        p_alpha = -4.0
        for name in CANDIDATES:
            torch.manual_seed(SEED)
            model = build_model(name, alpha_init=p_alpha)
            if name == "P":
                info = fit(model, samples[train_key], steps=300, lr=0.5, device=device)
                p_alpha = float(model.alpha_raw.detach().cpu())
            else:
                info = fit(model, samples[train_key], steps=1200, lr=2e-3, device=device)
            save_model(model, name, tag, fit_info=info)
            holdout = evaluate(model, samples["holdout"], device=device)
            val = evaluate(model, samples["A_val"], device=device)
            out["bases"][tag][name] = {"fit": info, "holdout": holdout, "A_val": val}
            print(f"{tag}/{name}: holdout NRMSE={holdout['median']['nrmse']:.5f} Pearson={holdout['median']['pearson']:.4f}", flush=True)
    out["holdout_paired_vs_P"] = {
        tag: {name: paired_table(out["bases"][tag]["P"]["holdout"], out["bases"][tag][name]["holdout"])
              for name in CANDIDATES if name != "P"}
        for tag in out["bases"]
    }
    model_files = [MODELS / f"{name}_{tag}.pt" for tag in ("sim", "A") for name in CANDIDATES]
    model_files += [path.with_suffix(".json") for path in model_files]
    out.update(run_meta.record(EVAL / "holdout.json", *model_files))
    (EVAL / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", EVAL / "holdout.json")


def stage_transfer(samples: dict[str, dict[str, np.ndarray]], device: str) -> None:
    """Frozen sim->real and cross-exposure/date recovery curves."""
    out: dict[str, Any] = {"seed": SEED, "curves": {}}
    for scenario, train_key, test_key, grid, steps in TRANSFER:
        base_tag = "sim" if scenario == "sim_to_A" else "A"
        out["curves"][scenario] = {
            "base": base_tag, "train": train_key, "test": test_key,
            "n_grid": list(grid), "fine_tune_steps": steps, "models": {},
        }
        for name in CANDIDATES:
            base = load_model(name, base_tag, device=device)
            rows = []
            for n in grid:
                if n == 0:
                    model = copy.deepcopy(base)
                    info = {"steps": 0, "samples": 0}
                else:
                    torch.manual_seed(SEED + n)
                    model = copy.deepcopy(base)
                    info = fit(model, samples[train_key], steps=steps, count=n, device=device)
                score = evaluate(model, samples[test_key], device=device)
                rows.append({"n": n, "fit": info, "median": score["median"], "n_test": score["n"]})
                print(f"{scenario}/{name}/N={n}: NRMSE={score['median']['nrmse']:.5f}", flush=True)
            out["curves"][scenario]["models"][name] = rows
    out.update(run_meta.record(EVAL / "transfer.json"))
    (EVAL / "transfer.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", EVAL / "transfer.json")


def stage_gradient(samples: dict[str, dict[str, np.ndarray]], device: str) -> None:
    """Numerical gradient check and differentiable phase-optimization closed loop."""
    model = load_model("L", "A", device=device).eval()
    phase0 = torch.as_tensor(samples["holdout"]["phase_pupil"][:1], dtype=torch.float32, device=device).clone().requires_grad_(True)
    target = torch.as_tensor(samples["holdout"]["image"][:1], dtype=torch.float32, device=device)
    exposure = torch.as_tensor(samples["holdout"]["exposure_ms"][:1], dtype=torch.float32, device=device)

    def scalar_loss(ph: torch.Tensor) -> torch.Tensor:
        return M.normalized_mse(model(ph, exposure), target)

    # 数值差分用双精度副本，避免 float32 损失差值被舍入噪声主导。
    check_model = copy.deepcopy(model).double().eval()
    phase_check = phase0.detach().double().clone().requires_grad_(True)
    target_check = target.double()
    exposure_check = exposure.double()

    def check_loss(ph: torch.Tensor) -> torch.Tensor:
        return M.normalized_mse(check_model(ph, exposure_check), target_check)

    loss = check_loss(phase_check)
    loss.backward()
    analytic = phase_check.grad.detach().clone()
    eps = 1e-3
    rng = np.random.default_rng(SEED)
    coords = [(int(y), int(x)) for y, x in rng.integers(20, 108, size=(8, 2))]
    rows = []
    for y, x in coords:
        plus = phase_check.detach().clone(); plus[0, y, x] += eps
        minus = phase_check.detach().clone(); minus[0, y, x] -= eps
        with torch.no_grad():
            num = (check_loss(plus) - check_loss(minus)).item() / (2.0 * eps)
        ana = float(analytic[0, y, x])
        rel = abs(num - ana) / max(abs(num), abs(ana), 1e-12)
        rows.append({"y": y, "x": x, "analytic": ana, "numeric": num, "relative_error": rel})
    finite = np.array([r["relative_error"] for r in rows])
    ana_vec = np.array([r["analytic"] for r in rows])
    num_vec = np.array([r["numeric"] for r in rows])
    denom = float(np.linalg.norm(ana_vec) * np.linalg.norm(num_vec))
    cosine = float(ana_vec @ num_vec / denom) if denom > 0 else None
    grad_check = {
        "dtype": "float64", "epsilon": eps, "analytical_vs_numerical": rows,
        "max_relative_error": float(finite.max()), "median_relative_error": float(np.median(finite)),
        "cosine": cosine,
    }

    # Closed-loop phase optimization against one frozen holdout target (weights frozen).
    phase = torch.zeros_like(target, requires_grad=True)
    opt = torch.optim.Adam([phase], lr=0.05)
    before = float(scalar_loss(phase).detach().cpu())
    before_grad = None
    trace = []
    for step in range(101):
        opt.zero_grad(set_to_none=True)
        value = scalar_loss(phase)
        value.backward()
        if step == 0:
            before_grad = float(phase.grad.detach().norm().cpu())
        if step % 20 == 0 or step == 100:
            trace.append({"step": step, "loss": float(value.detach().cpu()),
                          "grad_norm": float(phase.grad.detach().norm().cpu())})
        opt.step()
    with torch.no_grad():
        pred = model(phase, exposure)[0].cpu().numpy()
    after_metrics = MET.one_sample(pred, target[0].cpu().numpy())
    loop = {
        "steps": 100, "lr": 0.05, "loss_before": before, "loss_after": trace[-1]["loss"],
        "grad_norm_before": before_grad, "grad_norm_after": trace[-1]["grad_norm"],
        "trace": trace, "final_metrics": after_metrics, "phase_rms_rad": float(phase.detach().norm().cpu() / np.sqrt(phase.numel())),
    }
    out = {"seed": SEED, "model": "L_A", "gradient_check": grad_check, "closed_loop": loop}
    GRAD.mkdir(parents=True, exist_ok=True)
    out.update(run_meta.record(GRAD / "gradient.json"))
    (GRAD / "gradient.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("gradient max_rel_err", grad_check["max_relative_error"], "cosine", cosine)
    print("closed loop", before, "->", loop["loss_after"])
    print("written:", GRAD / "gradient.json")


def main() -> None:
    """Run the requested stage(s)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("base", "transfer", "gradient", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    # 固定种子并关闭 cuDNN 非确定算法，保证同一版本下复跑得到同一组数值。
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # grid_sample 与双线性插值的 CUDA 反向含原子加，只能尽量降低非确定性。
    torch.use_deterministic_algorithms(True, warn_only=True)
    samples = load_samples()
    if args.stage in ("base", "all"):
        stage_base(samples, args.device)
    if args.stage in ("transfer", "all"):
        stage_transfer(samples, args.device)
    if args.stage in ("gradient", "all"):
        stage_gradient(samples, args.device)


if __name__ == "__main__":
    main()
