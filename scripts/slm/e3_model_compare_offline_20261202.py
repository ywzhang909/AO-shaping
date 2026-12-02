from __future__ import annotations

"""Run the F08 residual-family comparison on a synthetic optical corpus only.

Run with ``.venv\\Scripts\\python.exe scripts/slm/e3_model_compare_offline_20261202.py``.
No hardware driver is imported, no device is accessed, no checkpoint is read or
written, and the output is not evidence for an E3 promotion decision.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from ao_shaping.algorithm.signal_processing.local_residual_models import (
    ResidualDataset,
    compare_residual_models,
)
from ao_shaping.utils.wavefront.fraunhofer import focal_intensity

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "report/shape_trials/forward_model_review_20261201/artifacts"
JSON_PATH = OUTPUT_DIR / "e3_model_compare_offline_20261202.json"
MARKDOWN_PATH = OUTPUT_DIR / "e3_model_compare_offline_20261202.md"


def build_synthetic_corpus(
    *, samples: int = 72, grid: int = 16, camera: int = 24, seed: int = 20261202,
) -> tuple[ResidualDataset, dict[str, np.ndarray]]:
    """Build images with the existing Fraunhofer physical forward primitive.

    The measured side adds a small known low-rank linear/quadratic observation
    residual.  This is a software test corpus, not simulated device evidence.
    """
    rng = np.random.default_rng(seed)
    coordinates = np.linspace(-1.0, 1.0, grid, dtype=np.float64)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    directions = np.stack((xx * xx - yy * yy, 2.0 * xx * yy), axis=0)
    coefficients = rng.uniform(-0.65, 0.65, size=(samples, directions.shape[0]))
    phase0 = 0.08 * (xx * xx + yy * yy)
    phases = phase0[None] + np.einsum("nd,dhw->nhw", coefficients, directions)
    amplitude = np.exp(-2.2 * (xx * xx + yy * yy)) * (xx * xx + yy * yy <= 1.0)
    field = torch.as_tensor(amplitude[None] * np.exp(1j * phases), dtype=torch.complex128)
    physical = focal_intensity(field, camera).numpy().astype(np.float64)
    reference_field = torch.as_tensor(amplitude * np.exp(1j * phase0), dtype=torch.complex128)
    reference = focal_intensity(reference_field[None], camera).numpy().astype(np.float64)[0]

    camera_coordinates = np.linspace(-1.0, 1.0, camera, dtype=np.float64)
    cy, cx = np.meshgrid(camera_coordinates, camera_coordinates, indexing="ij")
    residual_basis = np.stack((
        np.exp(-4.0 * ((cx - 0.18) ** 2 + cy * cy)),
        cx * np.exp(-3.0 * (cx * cx + cy * cy)),
        (cx * cx - cy * cy) * np.exp(-3.0 * (cx * cx + cy * cy)),
    ))
    scale = float(physical.max()) * 0.018
    residual = scale * (
        coefficients[:, 0, None, None] * residual_basis[0]
        + coefficients[:, 1, None, None] * residual_basis[1]
        + 0.45 * (coefficients[:, 0] ** 2)[:, None, None] * residual_basis[2]
    )
    measured = physical + residual
    reference_images = np.repeat(reference[None], samples, axis=0)
    core_mask = (cx * cx + cy * cy) <= 0.20 ** 2
    dataset = ResidualDataset(
        coefficients=coefficients,
        measured_images=measured,
        physical_predictions=physical,
        reference_images=reference_images,
        reference_physical_predictions=reference_images.copy(),
        core_mask=core_mask,
    )
    permutation = rng.permutation(samples)
    split = {
        "train": permutation[:48],
        "validation": permutation[48:60],
        "test": permutation[60:],
    }
    return dataset, split


def render_markdown(result: dict[str, Any]) -> str:
    """Render a compact evidence snippet without ranking or promotion language."""
    lines = [
        "# F08 局部残差模型离线比较（2026-12-02）",
        "",
        "**证据边界：仅合成数据与现有物理预测传播仿真；未使用任何设备，未占用 SLM、CCD 或激光。**",
        "本结果不选择验收阈值，不构成硬件效果声明，也不构成 E3 晋级结论。MLP 的 5 个初始化种子只用于估计优化敏感性，不是独立实验。",
        "",
        "| 模型 | relative-L2 | 差分余弦 | beta | 核心误差 | 尾部误差 | 能量误差 | 参数量 | 优化步数 | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in result["models"]:
        lines.append(
            f"| {record['model']} | {record['relative_l2']:.6g} | "
            f"{record['differential_cosine']:.6g} | {record['beta']:.6g} | "
            f"{record['core_relative_l2']:.6g} | {record['tail_relative_l2']:.6g} | "
            f"{record['energy_error']:.6g} | {record['parameter_count']} | "
            f"{record['optimization_steps']} | {record['convergence_status']} |"
        )
    mlp = next(record for record in result["models"] if record["model"] == "small_mlp")
    lines.extend((
        "",
        f"MLP 集成训练成本另计：{mlp['integrated_training_cost']['optimization_steps']} 步，"
        f"{mlp['integrated_training_cost']['runtime_seconds']:.3f} s；逐种子平均预测方差为 "
        f"{mlp['per_seed_prediction_variance_mean']:.6g}。",
        "",
        "所有模型使用同一训练/验证/测试划分、训练集 SVD 残差基语义与预算口径；表中只列描述性指标，不据此挑选晋级模型。",
    ))
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate the dated JSON and Markdown artifacts deterministically."""
    dataset, split = build_synthetic_corpus()
    result = compare_residual_models(
        dataset,
        ("linear", "quadratic", "small_mlp"),
        split,
        {
            "rank": 4,
            "ridge": 1e-8,
            "hidden_units": (16, 16),
            "seeds": (0, 1, 2, 3, 4),
            "max_steps": 240,
            "early_stop_patience": 35,
            "learning_rate": 0.01,
        },
    )
    result.update({
        "artifact_date": "20261202",
        "physical_forward": "ao_shaping.utils.wavefront.fraunhofer.focal_intensity",
        "synthetic_corpus_seed": 20261202,
        "device_statement": "No SLM, CCD, laser, hardware driver, or model checkpoint was used.",
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(render_markdown(result), encoding="utf-8")
    logger.info("Wrote simulation-only residual comparison: {} and {}", JSON_PATH, MARKDOWN_PATH)


if __name__ == "__main__":
    main()
