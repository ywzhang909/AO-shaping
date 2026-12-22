"""PINN 物理约束相位残差正向预测的离线训练、评估与梯度核对。

仅复用已冻结的 samples.npz 与上一轮 P_A 权重；不访问设备、不取锁、不修改前轮产物。
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ml.sim2f.pinn import pinn_terms

from scripts.forward_model_20261222 import metrics as MET
from scripts.forward_model_20261222 import models as BASE
from scripts.forward_model_20261222.run_meta import record
from scripts.forward_model_pinn_20261223 import model as PM

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data/debug/forward_model_20261222/dataset/samples.npz"
BASE_P = ROOT / "data/debug/forward_model_20261222/models/P_A.pt"
OUT = ROOT / "data/debug/forward_model_pinn_20261223"
EXPECTED_SHA256 = "05bff95321ec01eb8b84d303ab9d9d388178c79c780e9b87b3a643b9d77769ae"
METRIC_KEYS = (
    "nrmse",
    "mae",
    "ssim",
    "pearson",
    "energy_tv",
    "centroid_error_px",
    "gradient_pearson",
    "difference_cosine",
)
LOWER_BETTER = {"nrmse", "mae", "energy_tv", "centroid_error_px"}


def _load_samples() -> dict[str, dict[str, np.ndarray]]:
    digest = hashlib.sha256(SAMPLES.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"frozen samples.npz sha256 mismatch: {digest}")
    archive = np.load(SAMPLES)
    groups = ["A_train", "A_val", "B_test", "C_test", "D_test", "holdout"]
    return {
        name: {key: archive[f"{name}__{key}"] for key in ("phase_pupil", "image", "exposure_ms")}
        for name in groups
    }


def _tensor(group: dict[str, np.ndarray], key: str, device: str) -> torch.Tensor:
    return torch.as_tensor(group[key], dtype=torch.float32, device=device)


def _fit(model: PM.PinnResidualModel, group: dict[str, np.ndarray], *, device: str) -> dict[str, Any]:
    phase = _tensor(group, "phase_pupil", device)
    image = _tensor(group, "image", device)
    n = len(image)
    gen = torch.Generator(device="cpu").manual_seed(PM.SEED)
    opt = torch.optim.Adam(model.head.parameters(), lr=PM.LEARNING_RATE)
    trace: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(PM.STEPS + 1):
        idx = torch.randint(0, n, (PM.BATCH_SIZE,), generator=gen).to(device)
        pred = model(phase[idx], _tensor(group, "exposure_ms", device)[idx])
        delta = model.residual(len(idx))
        terms = pinn_terms(
            pred[:, None],
            image[idx][:, None],
            delta=delta,
            illumination=model.amplitude,
            pupil=model.pupil,
            weights=PM.WEIGHTS,
        )
        if step in (0, 200, 600, 1000, 1200):
            trace.append({k: float(v.detach().cpu()) for k, v in terms.items()})
        if step == PM.STEPS:
            break
        opt.zero_grad(set_to_none=True)
        terms["total"].backward()
        opt.step()
    with torch.no_grad():
        residual_map = model.residual(1)[0]
        residual_max = float(residual_map.abs().max().cpu())
        residual_rms = float(residual_map.pow(2).mean().sqrt().cpu())
    return {
        "steps": PM.STEPS,
        "batch_size": PM.BATCH_SIZE,
        "learning_rate": PM.LEARNING_RATE,
        "seed": PM.SEED,
        "weights": PM.WEIGHTS,
        "elapsed_s": round(time.time() - t0, 2),
        "trace": trace,
        "residual_max_rad": residual_max,
        "residual_rms_rad": residual_rms,
    }


def _predict_numpy(model: torch.nn.Module, phase: np.ndarray, exposure: np.ndarray, *, device: str, batch_size: int = 32) -> np.ndarray:
    """Batched inference that also supports parameter-free constant predictors."""
    model.to(device).eval()
    ref = next(model.parameters(), None)
    if ref is None:
        ref = next(model.buffers())
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(phase), batch_size):
            ph = torch.as_tensor(phase[start : start + batch_size], dtype=torch.float32, device=ref.device)
            ex = torch.as_tensor(exposure[start : start + batch_size], dtype=torch.float32, device=ref.device)
            out.append(model(ph, ex).cpu().numpy())
    return np.concatenate(out, axis=0)


def _evaluate(model: torch.nn.Module, group: dict[str, np.ndarray], *, device: str) -> dict[str, Any]:
    pred = _predict_numpy(model, group["phase_pupil"], group["exposure_ms"], device=device)
    rows = [MET.one_sample(pred[i], group["image"][i]) for i in range(len(group["image"]))]
    return {"median": MET.summarize(rows), "per_sample": rows, "n": len(rows)}


def _paired(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        key: MET.paired_effect(
            reference["per_sample"],
            candidate["per_sample"],
            key,
            lower_better=key in LOWER_BETTER,
        )
        for key in METRIC_KEYS
    }


def _save(model: torch.nn.Module, name: str, *, fit_info: dict[str, Any] | None = None) -> Path:
    path = OUT / "models" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "candidate": name,
        "fit": fit_info,
        "background_fraction": getattr(model, "background_fraction", None),
        "use_residual": getattr(model, "use_residual", None),
        **record(path),
    }
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _gradient_check(model: PM.PinnResidualModel, group: dict[str, np.ndarray]) -> dict[str, Any]:
    model = copy.deepcopy(model).double().eval()
    phase0 = _tensor(group, "phase_pupil", "cpu")[:1].double().clone().requires_grad_(True)
    target = _tensor(group, "image", "cpu")[:1].double()
    exposure = _tensor(group, "exposure_ms", "cpu")[:1].double()
    model = model.to("cpu")

    def loss_fn(ph: torch.Tensor) -> torch.Tensor:
        return BASE.normalized_mse(model(ph, exposure), target)

    loss = loss_fn(phase0)
    loss.backward()
    analytic = phase0.grad.detach().clone()
    eps = 1e-3
    rng = np.random.default_rng(20261222)
    coords = [(int(y), int(x)) for y, x in rng.integers(20, 108, size=(8, 2))]
    rows = []
    for y, x in coords:
        plus = phase0.detach().clone()
        minus = phase0.detach().clone()
        plus[0, y, x] += eps
        minus[0, y, x] -= eps
        with torch.no_grad():
            numeric = ((loss_fn(plus) - loss_fn(minus)) / (2.0 * eps)).item()
        ana = float(analytic[0, y, x])
        rel = abs(numeric - ana) / max(abs(numeric), abs(ana), 1e-12)
        rows.append({"y": y, "x": x, "analytic": ana, "numeric": numeric, "relative_error": rel})
    ana_vec = np.array([r["analytic"] for r in rows])
    num_vec = np.array([r["numeric"] for r in rows])
    denom = float(np.linalg.norm(ana_vec) * np.linalg.norm(num_vec))
    return {
        "dtype": "float64",
        "epsilon": eps,
        "seed": 20261222,
        "analytical_vs_numerical": rows,
        "max_relative_error": float(max(r["relative_error"] for r in rows)),
        "median_relative_error": float(np.median([r["relative_error"] for r in rows])),
        "cosine": float(ana_vec @ num_vec / denom) if denom > 0 else None,
    }


def _closed_loop(model: PM.PinnResidualModel, group: dict[str, np.ndarray], *, device: str) -> dict[str, Any]:
    target = _tensor(group, "image", device)[:1]
    exposure = _tensor(group, "exposure_ms", device)[:1]
    phase = torch.zeros_like(target, requires_grad=True)
    opt = torch.optim.Adam([phase], lr=0.05)

    def loss_fn(ph: torch.Tensor) -> torch.Tensor:
        return BASE.normalized_mse(model(ph, exposure), target)

    before = float(loss_fn(phase).detach().cpu())
    opt.zero_grad(set_to_none=True)
    loss_fn(phase).backward()
    before_grad = float(phase.grad.detach().norm().cpu())
    trace = []
    for step in range(101):
        opt.zero_grad(set_to_none=True)
        value = loss_fn(phase)
        value.backward()
        if step % 20 == 0 or step == 100:
            trace.append({"step": step, "loss": float(value.detach().cpu()), "grad_norm": float(phase.grad.detach().norm().cpu())})
        opt.step()
    return {"before": before, "before_grad_norm": before_grad, "trace": trace, "learning_rate": 0.05, "steps": 100}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = _load_samples()
    mean_image = torch.as_tensor(samples["A_train"]["image"].mean(axis=0), dtype=torch.float32, device=device)
    mean_image = mean_image / mean_image.sum()

    p_base = BASE.PhysicsForward(fit_alpha=True)
    p_base.load_state_dict(torch.load(BASE_P, map_location="cpu", weights_only=False)["state_dict"])
    p_base = p_base.to(device).eval()

    torch.manual_seed(PM.SEED)
    np.random.seed(PM.SEED)
    candidate = PM.PinnResidualModel(mean_image, device=torch.device(device), use_residual=True)
    fit_info = _fit(candidate, samples["A_train"], device=device)
    _save(candidate, "PinnResidual_A", fit_info=fit_info)
    zero = PM.PinnResidualModel(mean_image, device=torch.device(device), use_residual=False)
    _save(zero, "PinnZeroResidual_A")
    mean_model = PM.MeanImageModel(mean_image, device=torch.device(device))
    _save(mean_model, "MeanImage_A")

    with torch.no_grad():
        single = candidate(
            _tensor(samples["holdout"], "phase_pupil", device)[:1],
            _tensor(samples["holdout"], "exposure_ms", device)[:1],
        ).cpu().numpy()[0]
        batched = _predict_numpy(candidate, samples["holdout"]["phase_pupil"][:2], samples["holdout"]["exposure_ms"][:2], device=device)[0]
        batch_consistency = float(np.max(np.abs(single - batched)))

    results: dict[str, Any] = {
        "device": device,
        "samples_sha256": EXPECTED_SHA256,
        "fit": fit_info,
        "batch_single_max_abs_diff": batch_consistency,
        "evaluation": {},
        "holdout_paired": {},
        "gradient": _gradient_check(candidate, samples["A_train"]),
        "closed_loop": _closed_loop(candidate, samples["A_train"], device=device),
    }
    models = {
        "P": p_base,
        "Mean": mean_model,
        "Zero": zero,
        "PINN": candidate,
    }
    for tag, group in samples.items():
        results["evaluation"][tag] = {name: _evaluate(m, group, device=device) for name, m in models.items()}
    results["holdout_paired"]["PINN_vs_P"] = _paired(results["evaluation"]["holdout"]["P"], results["evaluation"]["holdout"]["PINN"])
    for name in ("Mean", "Zero"):
        results["holdout_paired"][f"PINN_vs_{name}"] = _paired(results["evaluation"]["holdout"][name], results["evaluation"]["holdout"]["PINN"])
    results["holdout_paired"]["Zero_vs_P"] = _paired(results["evaluation"]["holdout"]["P"], results["evaluation"]["holdout"]["Zero"])
    results["holdout_paired"]["Mean_vs_P"] = _paired(results["evaluation"]["holdout"]["P"], results["evaluation"]["holdout"]["Mean"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "eval_audit.json").write_text(json.dumps(record(OUT / "eval.json"), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "device_free": True,
        "fit": {"data_start": fit_info["trace"][0]["data"], "data_end": fit_info["trace"][-1]["data"],
                "total_start": fit_info["trace"][0]["total"], "total_end": fit_info["trace"][-1]["total"],
                "residual_max_rad": fit_info["residual_max_rad"]},
        "holdout_median": {name: {k: results["evaluation"]["holdout"][name]["median"][k] for k in ("nrmse", "pearson", "ssim")}
                           for name in models},
        "holdout_paired_nrmse": {k: v["nrmse"] for k, v in results["holdout_paired"].items()},
        "batch_single_max_abs_diff": batch_consistency,
        "gradient_max_rel": results["gradient"]["max_relative_error"],
        "closed_loop": {"before": results["closed_loop"]["before"], "after": results["closed_loop"]["trace"][-1]["loss"]},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
