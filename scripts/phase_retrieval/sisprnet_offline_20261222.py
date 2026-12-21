# -*- coding: utf-8 -*-
"""SiSPRNet 离线复核：冻结门禁复算、模式塌缩量化、真实迁移整形相位盘对照。

严格离线：只读 PhaseGAN 封存测试集、既有冻结产物、既有台架帧与相位盘；
不开 SLM / CCD / 激光，不取设备锁，不修改原始数据。所有派生输出写入
``data/debug/sisprnet_offline_20261222/<UTC>/``。

判定口径
--------
* MAE / SSIM / FRCM 是相位重建诊断量，**不是**光束整形质量，也不参与冻结三项
  （EE_ROI / 核心区 CV / 目标 Pearson）判定；本脚本只复算冻结门禁本身。
* 真实迁移整形相位盘取自 ``data/debug/target_phase_bench_capture_20261209/
  phases/{shape}_final.npz::panel_phase``（1200x1920 弧度，硬件实际下发）。
  ``run_20261210T020143Z/plan_a/*_3_transfer.npy`` 对应 32 级 blaze 几何对照，
  **不得**冒充迁移整形基线；脚本逐帧比对写入相位哈希并报告该事实。
* SiSPRNet 的网络输入固定为 256x256；目标掩膜 221x221、CCD 帧 1944x2592、
  SLM 面板 1200x1920 都不能直接喂给网络。脚本验证适配器对越界输入给出
  明确错误，并记录输入域统计差异。

用法::

    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\sisprnet_offline_20261222.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from ml.phase_retrieval import sim_verdict, wrap_phase
from ml.phase_retrieval.adapters import SISPRNET_INPUT_GRID, SiSPRNetAdapter
from ml.phase_retrieval.metrics import frcm_phase, mae_phase, ssim_phase
from phasegan_data import load_split

REPRO = ROOT / "data/debug/yan2026_phase_retrieval/repro/phasegan/sisprnet"
BENCH_ROOT = ROOT / "data/debug/target_phase_bench_capture_20261209"
RUN_DIR = BENCH_ROOT / "run_20261210T020143Z"
VERIFY_DIR = BENCH_ROOT / "verify_20261210T055351ZZ"
OUT_ROOT = ROOT / "data/debug/sisprnet_offline_20261222"
SHAPES = ("circle", "cross", "square", "star", "triangle")
METRIC_KEYS = ("mae", "ssim", "frcm")


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def checkpoint_audit(root: Path = REPRO) -> dict[str, Any]:
    """验证冻结权重能严格加载，且没有缺层/改名层被静默初始化。"""
    from ml.phase_retrieval.ports.sisprnet_upstream import SiSPRNet

    path = root / "weights.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = SiSPRNet()
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    model.load_state_dict(state, strict=True)
    adapter = SiSPRNetAdapter(weights=state, device="cpu")
    adapter._build()  # 适配器化严格加载必须同样成功
    bad = dict(state)
    first_key = next(iter(bad))
    bad[first_key] = bad[first_key].clone()
    bad.pop(first_key)
    try:
        SiSPRNetAdapter(weights=bad, device="cpu")._build()
        incomplete_rejected = False
    except ValueError:
        incomplete_rejected = True
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": _sha(path),
        "num_tensors": len(state),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "strict_load_ok": True,
        "adapter_strict_load_ok": True,
        "incomplete_checkpoint_rejected": incomplete_rejected,
    }


def gate_recompute(root: Path = REPRO) -> dict[str, Any]:
    """用封存 predictions 与封存真值复算 MAE/SSIM/FRCM，核对冻结摘要。"""
    summary = json.loads((root / "metrics_summary.json").read_text(encoding="utf-8"))
    pred = np.load(root / "phase_pred.npy")
    stored = {
        key: np.load(root / f"metrics_{key}.npy").astype(np.float64)
        for key in METRIC_KEYS
    }
    truth_source = load_split("test", limit=int(summary["n_samples"]), device="cpu")
    truth = torch.atan2(truth_source.imag, truth_source.real).numpy().astype(np.float32)
    if pred.shape != truth.shape:
        raise ValueError(f"prediction/truth shape mismatch: {pred.shape} vs {truth.shape}")
    rows: list[dict[str, float]] = []
    for i in range(pred.shape[0]):
        p = wrap_phase(pred[i])
        t = wrap_phase(truth[i])
        rows.append(
            {
                "mae": mae_phase(p, t),
                "ssim": ssim_phase(p, t),
                "frcm": frcm_phase(p, t),
            }
        )
    recomputed = {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "std": float(np.std([row[key] for row in rows], ddof=0)),
        }
        for key in METRIC_KEYS
    }
    deltas = {
        key: float(
            max(
                abs(recomputed[key]["mean"] - summary["metrics"][key]["mean"]),
                abs(
                    recomputed[key]["std"] - summary["metrics"][key]["std"]
                ),
            )
        )
        for key in METRIC_KEYS
    }
    stored_max_delta = {
        key: float(
            np.max(
                np.abs(np.asarray([row[key] for row in rows]) - stored[key])
            )
        )
        for key in METRIC_KEYS
    }
    verdict = sim_verdict("sisprnet").to_dict()
    return {
        "summary": summary,
        "recomputed": recomputed,
        "summary_delta": deltas,
        "per_sample_array_max_delta": stored_max_delta,
        "verdict": verdict,
        "recompute_matches_summary": all(deltas[k] < 1e-6 for k in METRIC_KEYS),
        "per_sample_matches_arrays": all(
            stored_max_delta[k] < 1e-6 for k in METRIC_KEYS
        ),
        "root": str(root.relative_to(ROOT)),
    }


def collapse_diagnostics(root: Path = REPRO) -> dict[str, Any]:
    """量化论文所述的模式塌缩：预测相位幅度远小于真值包裹相位。"""
    pred = np.load(root / "phase_pred.npy").astype(np.float64)
    truth_source = load_split("test", limit=int(pred.shape[0]), device="cpu")
    truth = np.atan2(
        truth_source.imag.numpy(), truth_source.real.numpy()
    ).astype(np.float64)
    p = wrap_phase(pred)
    span_pred = float(p.max() - p.min())
    span_truth = float(truth.max() - truth.min())
    near_zero = float(np.mean(np.abs(p) < 0.05))
    truth_near_zero = float(np.mean(np.abs(truth) < 0.05))
    return {
        "prediction_min": float(p.min()),
        "prediction_max": float(p.max()),
        "prediction_span_rad": span_pred,
        "truth_span_rad": span_truth,
        "span_ratio": span_pred / span_truth if span_truth > 0 else None,
        "prediction_std_rad": float(np.std(p)),
        "truth_std_rad": float(np.std(truth)),
        "fraction_pred_near_zero_rad": near_zero,
        "fraction_truth_near_zero_rad": truth_near_zero,
        "prediction_sha256": _sha_array(p.astype(np.float32)),
    }


def control_phase_audit() -> dict[str, Any]:
    """核对真实迁移整形相位盘与 32 级 blaze 几何对照的区别。"""
    manifest = json.loads((RUN_DIR / "capture_manifest.json").read_text(encoding="utf-8"))
    written = {
        (g["shape"], g["variant"], row["role"]): row["written_phase_sha256"]
        for g in manifest["plan_a"]["groups"]
        for row in g["metric_rows"]
    }
    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        final_path = BENCH_ROOT / "phases" / f"{shape}_final.npz"
        with np.load(final_path, allow_pickle=True) as z:
            panel = np.asarray(z["panel_phase"], dtype=np.float64)
            model_phase = np.asarray(z["model_phase"], dtype=np.float64)
            target = np.asarray(z["target"], dtype=np.float32)
        final_sha = hashlib.sha256(np.ascontiguousarray(panel).tobytes()).hexdigest()
        blaze_path = RUN_DIR / "phases" / "plan_a" / (
            f"plan_a_{shape}_final_3_transfer_gray.npy"
        )
        gray = np.load(blaze_path)
        rows.append(
            {
                "shape": shape,
                "final_panel_sha256": final_sha,
                "final_panel_shape": list(panel.shape),
                "final_panel_min_max_rad": [float(panel.min()), float(panel.max())],
                "model_phase_shape": list(model_phase.shape),
                "target_shape": list(target.shape),
                "manifest_self_phase_matches_final":
                    written[(shape, "final", "self")] == final_sha,
                "manifest_transfer_phase_sha256":
                    written[(shape, "final", "transfer")],
                "transfer_gray_shape": list(gray.shape),
                "transfer_gray_unique_levels": int(np.unique(gray).size),
                "transfer_is_blaze_geometry_control": int(np.unique(gray).size) == 32,
            }
        )
    transfer_shas = {row["manifest_transfer_phase_sha256"] for row in rows}
    return {
        "rows": rows,
        "all_transfer_frames_share_one_phase": len(transfer_shas) == 1,
        "transfer_phase_sha256": sorted(transfer_shas),
        "conclusion": (
            "真实迁移整形相位盘来自 phases/{shape}_final.npz::panel_phase；"
            "run 的 *_3_transfer 帧对应 32 级 blaze 几何对照，不能充当迁移整形控制"
        ),
    }


def _input_domain_stats() -> dict[str, Any]:
    split = load_split("test", limit=100, device="cpu")
    intensity = split.intensity.numpy().astype(np.float64)
    train_stats = {
        "shape": list(intensity.shape),
        "mean": float(intensity.mean()),
        "peak": float(intensity.max()),
        "peak_over_mean": float(intensity.max() / intensity.mean()),
        "min": float(intensity.min()),
    }
    frame_path = VERIFY_DIR / "cross_transfer.npy"
    frame = np.load(frame_path).astype(np.float64)
    bench_stats = {
        "path": str(frame_path.relative_to(ROOT)),
        "shape": list(frame.shape),
        "mean": float(frame.mean()),
        "peak": float(frame.max()),
        "peak_over_mean": float(frame.max() / frame.mean()),
        "min": float(frame.min()),
    }
    return {"phasegan_test_intensity": train_stats, "bench_frame": bench_stats}


def adapter_input_contract() -> dict[str, Any]:
    """验证越界输入被明确拒绝，而不是在网络内部 reshape 失败。"""
    adapter = SiSPRNetAdapter(device="cpu")
    probes = {
        "bench_ccd_frame": (1944, 2592),
        "slm_panel": (1200, 1920),
        "frozen_target": (221, 221),
        "valid_phasegan_grid": (SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID),
    }
    out: dict[str, Any] = {}
    for name, shape in probes.items():
        arr = np.zeros(shape, dtype=np.float32)
        try:
            adapter._as_nchw(arr, torch.device("cpu"))
            out[name] = {"shape": list(shape), "accepted": True}
        except ValueError as exc:
            out[name] = {"shape": list(shape), "accepted": False, "error": str(exc)}
    return {
        "input_grid": SISPRNET_INPUT_GRID,
        "probes": out,
        "domain_stats": _input_domain_stats(),
    }


def surrogate_design_probe(root: Path = REPRO) -> dict[str, Any]:
    """目标掩膜 → SiSPRNet 替代式设计输出；仅诊断，不作整形质量声明。"""
    state = torch.load(root / "weights.pth", map_location="cpu", weights_only=True)
    adapter = SiSPRNetAdapter(weights=state, device="cpu")
    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        with np.load(BENCH_ROOT / "phases" / f"{shape}_final.npz", allow_pickle=True) as z:
            target = np.asarray(z["target"], dtype=np.float32)
            panel = np.asarray(z["panel_phase"], dtype=np.float32)
        target_t = torch.as_tensor(target).unsqueeze(0).unsqueeze(0)
        resized = torch.nn.functional.interpolate(
            target_t, size=(SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID),
            mode="bilinear", align_corners=False,
        ).squeeze().numpy()
        result = adapter.design_phase(resized)
        panel_t = torch.as_tensor(panel).unsqueeze(0).unsqueeze(0)
        panel_small = torch.nn.functional.interpolate(
            panel_t, size=(SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID),
            mode="bilinear", align_corners=False,
        ).squeeze().numpy()
        a = result.phase.astype(np.float64).ravel()
        b = wrap_phase(panel_small).astype(np.float64).ravel()
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
        rows.append(
            {
                "shape": shape,
                "target_resized_from": list(target.shape),
                "design_phase_min_max_rad": [
                    float(result.phase.min()), float(result.phase.max())
                ],
                "design_phase_std_rad": float(result.phase.std()),
                "pearson_vs_resampled_real_transfer_phase": corr,
                "design_is_surrogate": result.meta["design_is_surrogate"],
                "shaping_quality_claim": result.meta["shaping_quality_claim"],
            }
        )
    return {
        "rows": rows,
        "note": (
            "目标→相位替代式映射的相关系数只是诊断量；SiSPRNet 冻结门未通过，"
            "不得据此宣称整形能力，也不参与冻结三项判定"
        ),
    }


def build_payload() -> dict[str, Any]:
    return {
        "purpose": "SiSPRNet 冻结失效根因离线复核（无设备）",
        "created_at_utc": _utc(),
        "git_head": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "device_access": "none; no SLM/CCD/laser, no device lock, no acquisition",
        "sections": {
            "checkpoint": checkpoint_audit(),
            "gate": gate_recompute(),
            "collapse": collapse_diagnostics(),
            "control": control_phase_audit(),
            "adapter": adapter_input_contract(),
            "surrogate_design": surrogate_design_probe(),
        },
        "caveats": [
            "MAE/SSIM/FRCM 是相位重建诊断量，不充当 EE_ROI/核心区 CV/目标 Pearson 冻结判定",
            "扣台基/扣零级诊断不翻案；本脚本未对任何实测帧做扣减",
            "模拟或模型空间的结果不得写成实测；本脚本全部为离线复算",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", default=str(OUT_ROOT), help="派生输出目录（默认任务目录）"
    )
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        # 每次运行独立 UTC 子目录，不覆盖既有证据
        out = out / _utc().replace(":", "").replace("-", "")
    out.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    _write_json(out / "offline_audit.json", payload)
    gate = payload["sections"]["gate"]
    verdict = gate["verdict"]
    print(
        f"SiSPRNet gate: passed={verdict['passed']} "
        f"MAE={verdict['mae']:.6f} SSIM={verdict['ssim']:.6f} "
        f"FRCM={verdict['frcm']:.6f}"
    )
    print(
        f"recompute_matches_summary={gate['recompute_matches_summary']} "
        f"per_sample_matches_arrays={gate['per_sample_matches_arrays']}"
    )
    collapse = payload["sections"]["collapse"]
    print(
        f"predicted phase span={collapse['prediction_span_rad']:.6f} rad, "
        f"truth span={collapse['truth_span_rad']:.6f} rad, "
        f"ratio={collapse['span_ratio']:.6f}"
    )
    control = payload["sections"]["control"]
    print(
        "blaze transfer control shared across shapes: "
        f"{control['all_transfer_frames_share_one_phase']}"
    )
    print(f"output: {out / 'offline_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
