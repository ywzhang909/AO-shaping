#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""自检：用模拟数据构建采集目录，跑通分析链，验证预期结论。

模拟数据设计（对应上机预期）：
- 核心区（r<100px）：形状信号，模型预测复现良好。
- 外围（r>100px）：固定背景，跨形状/幅度共享，与平场反相关。
- 曝光扫描：背景随曝光线性增长。

运行::

    .venv\Scripts\python.exe scripts\slm\_selftest_analyze_core_sidecar_20261211.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

PANEL_H, PANEL_W = 1200, 1920
CENTRE = (1050.0, 712.5)
FULL_SCALE = 4095.0


def _make_flat(centre: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """模拟平场帧：中心高斯弥散斑。"""
    ys, xs = np.mgrid[: shape[0], : shape[1]]
    dx = xs - centre[0]
    dy = ys - centre[1]
    r2 = dx * dx + dy * dy
    gauss = 4095.0 * np.exp(-r2 / (2.0 * 120.0**2))
    return gauss.astype(np.float64)


def _make_shape_signal(shape: str, centre: tuple[float, float], size: int = 80) -> np.ndarray:
    """模拟形状信号：核心区的平滑弥散斑（形状决定斑宽，均为平滑高斯，避免硬边
    偏置重心估计，使侧车 ``best_phase_ok`` 判比接近真机行为）。"""
    ys, xs = np.mgrid[: PANEL_H, : PANEL_W]
    dx = xs - centre[0]
    dy = ys - centre[1]
    r2 = dx * dx + dy * dy
    sigma = {"square": 32.0, "triangle": 38.0, "circle": 28.0}.get(shape, 32.0)
    # 轻微形状各向异性，使不同形状核心区互不相同
    ang = np.arctan2(dy, dx)
    if shape == "triangle":
        r2_eff = r2 * (1.0 + 0.10 * np.cos(3.0 * ang))
    elif shape == "square":
        r2_eff = r2 * (1.0 + 0.08 * np.cos(4.0 * ang))
    else:
        r2_eff = r2
    return (2000.0 * np.exp(-r2_eff / (2.0 * sigma**2))).astype(np.float64)


def _make_fixed_background(centre: tuple[float, float]) -> np.ndarray:
    """模拟固定背景（外围为主，跨形状共享）。"""
    ys, xs = np.mgrid[: PANEL_H, : PANEL_W]
    dx = xs - centre[0]
    dy = ys - centre[1]
    r2 = dx * dx + dy * dy
    # 外围环状背景 + 轻微中心凹陷
    bg = 150.0 * np.exp(-((r2 - 180**2) ** 2) / (2.0 * 100.0**4))
    bg -= 80.0 * np.exp(-r2 / (2.0 * 80.0**2))  # 中心反相关
    return bg.astype(np.float64)


def _make_frame(shape: str, amplitude: float, background: np.ndarray, noise: float = 5.0) -> np.ndarray:
    sig = _make_shape_signal(shape, CENTRE) * amplitude
    frame = sig + background + np.random.normal(0.0, noise, (PANEL_H, PANEL_W))
    return np.clip(frame, 0, FULL_SCALE).astype(np.float64)


def _make_prediction(shape: str, amplitude: float) -> np.ndarray:
    """模拟模型预测：仅核心区形状信号，无固定背景。"""
    sig = _make_shape_signal(shape, CENTRE) * amplitude
    return sig.astype(np.float64)


def _make_phase(shape: str, amplitude: float) -> np.ndarray:
    sig = _make_shape_signal(shape, CENTRE, size=400)
    return (sig * amplitude).astype(np.float64)


def build_sim_capture(out_root: Path) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "frames").mkdir(exist_ok=True)
    (out_root / "phases").mkdir(exist_ok=True)
    (out_root / "references").mkdir(exist_ok=True)
    (out_root / "masks").mkdir(exist_ok=True)

    flat = _make_flat(CENTRE, (PANEL_H, PANEL_W))
    np.save(out_root / "references" / "flat_start.npy", flat.astype(np.uint16))

    bg = _make_fixed_background(CENTRE)

    manifest: dict = {
        "schema": "core-sidecar/1",
        "references": {
            "flat_start": {
                "frame": "references/flat_start.npy",
                "peak_xy_cam": [CENTRE[0], CENTRE[1]],
                "peak": float(flat.max()),
                "exposure_ms": 0.2,
            }
        },
        "frames": [],
        "plan": {},
    }

    repeat_shapes = ["square", "triangle", "circle"]
    repeat_idx = 0
    for shape in repeat_shapes:
        for rep in range(1, 4):
            stem = f"{shape}__A01_rep{rep:02d}"
            frame = _make_frame(shape, 1.0, bg)
            phase = _make_phase(shape, 1.0)
            np.save(out_root / "frames" / f"{stem}.npy", frame.astype(np.uint16))
            np.save(out_root / "phases" / f"{stem}.npy", phase)
            manifest["frames"].append({
                "index": repeat_idx + 1,
                "kind": "repeat",
                "stem": stem,
                "shape": shape,
                "A_rad": 1.0,
                "rep": rep,
                "frame": f"frames/{stem}.npy",
                "phase": f"phases/{stem}.npy",
                "exposure_ms_used": 0.2,
                "retakes": 0,
                "peak": float(frame.max()),
                "peak_x": 0,
                "peak_y": 0,
                "saturated_px": 0,
            })
            repeat_idx += 1

            # 首次 square 作为侧车
            if shape == "square" and rep == 1:
                pred = _make_prediction("square", 1.0)
                control = np.zeros((384, 384), dtype=np.float32)
                np.savez_compressed(
                    out_root / "_optical_probe_best.npz",
                    phase_grid=control,
                    frame=frame.astype(np.float32),
                    prediction=pred.astype(np.float32),
                    exposure_ms=np.float64(0.2),
                    zero_xy=np.array([CENTRE[0], CENTRE[1]], dtype=np.float64),
                )
                manifest["sidecar"] = {
                    "file": "_optical_probe_best.npz",
                    "stem": stem,
                    "shape": shape,
                    "A_rad": 1.0,
                    "exposure_ms": 0.2,
                    "zero_xy": [CENTRE[0], CENTRE[1]],
                    "checkpoint": "sim",
                    "grid_size": 384,
                }

    # 曝光扫描
    for i, mult in enumerate([0.5, 1.0, 2.0], start=1):
        stem = f"square__A01_exp{i:02d}"
        frame = _make_frame("square", 1.0, bg * mult)
        phase = _make_phase("square", 1.0)
        np.save(out_root / "frames" / f"{stem}.npy", frame.astype(np.uint16))
        np.save(out_root / "phases" / f"{stem}.npy", phase)
        manifest["frames"].append({
            "index": repeat_idx + i,
            "kind": "exposure",
            "stem": stem,
            "shape": "square",
            "A_rad": 1.0,
            "multiplier": mult,
            "frame": f"frames/{stem}.npy",
            "phase": f"phases/{stem}.npy",
            "exposure_ms_requested": 0.2 * mult,
            "exposure_ms_used": 0.2 * mult,
            "retakes": 0,
            "peak": float(frame.max()),
            "peak_x": 0,
            "peak_y": 0,
            "saturated_px": 0,
        })

    (out_root / "core_sidecar_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    sim_dir = ROOT / "data" / "debug" / "_selftest_core_sidecar_20261211"
    if sim_dir.exists():
        shutil.rmtree(sim_dir)
    build_sim_capture(sim_dir)
    print(f"simulated capture: {sim_dir}")

    # 运行分析
    from scripts.slm.analyze_core_sidecar_20261211 import main as analyze_main

    out_dir = ROOT / "data" / "debug" / "_selftest_core_sidecar_20261211" / "analysis"
    rc = analyze_main([
        "--capture", str(sim_dir),
        "--output", str(out_dir),
    ])
    print(f"analyze exit code: {rc}")

    # 验证输出
    if not (out_dir / "summary.json").exists():
        print("FAIL: summary.json not created")
        return 1
    if not (out_dir / "summary.md").exists():
        print("FAIL: summary.md not created")
        return 1

    import json

    payload = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    # 验证预期结论
    checks: list[tuple[str, bool, str]] = []

    # 1. 侧车预测：核心区相关应高；外围要么不可算（预测为零方差），要么低于核心
    spa = payload.get("sidecar_prediction", {})
    if spa.get("pearson_core") is not None:
        core = spa.get("pearson_core")
        outer = spa.get("pearson_outer")
        ok = core > 0.9 and (outer is None or outer < core)
        checks.append((
            "侧车预测核心区相关高且 > 外围",
            ok,
            f"core={core:.4f}, outer={outer}" if outer is not None else f"core={core:.4f}, outer=None(预测零方差)",
        ))
    else:
        checks.append(("侧车预测可用", False, "侧车预测不可用"))

    # 2. 重复帧稳定性：外围 NCC 中位应 > 0.5（固定背景稳定）
    rs = payload.get("repeat_stability", {})
    rs_median = rs.get("summary", {}).get("median")
    ok = rs_median is not None and rs_median > 0.5
    checks.append((
        "重复帧外围 NCC 中位 > 0.5",
        ok,
        f"median={rs_median}",
    ))

    # 3. 跨形状共享性：外围 Pearson 中位应 > 0.3（固定背景共享）
    cs = payload.get("cross_shape", {})
    cs_median = cs.get("summary", {}).get("median")
    ok = cs_median is not None and cs_median > 0.3
    checks.append((
        "跨形状外围 Pearson 中位 > 0.3",
        ok,
        f"median={cs_median}",
    ))

    # 4. 曝光扫描：外围均值 vs 倍数 Pearson 应 > 0.9（线性）
    es = payload.get("exposure_scan", {})
    es_pearson = es.get("linearity", {}).get("outer_pearson_vs_mult")
    ok = es_pearson is not None and es_pearson > 0.9
    checks.append((
        "曝光扫描外围均值 vs 倍数 Pearson > 0.9",
        ok,
        f"pearson={es_pearson}",
    ))

    # 5. 侧车校验：best_phase_ok 应返回 True
    sc = payload.get("sidecar", {})
    ok = sc.get("best_phase_ok") is True
    checks.append((
        "侧车 best_phase_ok = True",
        ok,
        f"best_phase_ok={sc.get('best_phase_ok')}",
    ))

    print("\n=== 自检结果 ===")
    all_ok = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")
        if not ok:
            all_ok = False

    if not all_ok:
        print("\n自检未全部通过")
        return 1
    print("\n自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
