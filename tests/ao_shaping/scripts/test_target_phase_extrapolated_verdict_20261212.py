# -*- coding: utf-8 -*-
"""单测：外推分母离线裁定（20261212）。

全部脱机：合成最小 run 目录与 21×21 采样网格，独立公式重算外推因子、E0、
核心均值与裸 box EE；不读真实批次、不访问设备。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from scripts.slm.target_phase_extrapolated_verdict_20261212 import (
    GRID_LABEL,
    VerdictError,
    _check_out_dir,
    _check_registered,
    _diag,
    _final_gate_frame,
    _joint,
    _load_target,
    run,
)

CCC = (60, 80)  # 合成全幅 (h, w)
GRID_N = 21
STEP = 2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _grid(path: Path) -> np.ndarray:
    xs = np.arange(20.0, 20.0 + STEP * GRID_N, STEP)
    ys = np.arange(10.0, 10.0 + STEP * GRID_N, STEP)
    xy = np.stack(np.meshgrid(xs, ys), axis=-1)
    np.save(path, xy)
    return xy


def _target() -> np.ndarray:
    t = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    t[6:15, 6:15] = 1.0
    return t


def _frame(path: Path, value: int | np.ndarray) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = (np.full(CCC, value, dtype=np.int64) if np.isscalar(value)
             else np.asarray(value).astype(np.int64))
    arr = frame.astype(np.uint16)
    np.save(path, arr)
    return arr


def _build(tmp_path: Path) -> dict:
    run_dir, plates, out_dir = tmp_path / "run", tmp_path / "plates", tmp_path / "out"
    (run_dir / "gate").mkdir(parents=True)
    plates.mkdir()
    grid_path = plates / "camera_xy.npy"
    _grid(grid_path)
    target = _target()
    np.save(plates / "target_cross.npy", target)
    np.save(plates / "target_star.npy", target)
    for s in ("cross", "star"):
        np.savez(plates / f"{s}_seed.npz", target=target, model_phase=np.zeros((4, 4)))

    flat = _frame(run_dir / "gate/flat_gray0/attempt_01_frame.npy", 2500)
    events = {"flat_gray0": ("attempt_01", 0.034, flat)}
    for shape in ("cross", "star"):
        for side in ("inversion", "transfer_final"):
            gate = f"{shape}_{side}"
            arr = _frame(run_dir / f"gate/{gate}/attempt_10_frame.npy", 2600)
            events[gate] = ("attempt_10", 1.446, arr)

    frames, raws, gates = [], [], {}
    for gate, (att, exp, arr) in events.items():
        rel = f"gate/{gate}/{att}_frame.npy"
        rec = {"path": rel, "label": f"{gate}_{att}", "role": "gate",
               "dtype": str(arr.dtype), "shape": list(arr.shape),
               "sha256": _sha(run_dir / rel), "attempt": int(att.split("_")[1]),
               "requested_ms": exp, "exposure_ms_readback": exp,
               "peak": int(arr.max()), "saturated_px": 0}
        frames.append(rec)
        raws.append({"path": rel, "dtype": rec["dtype"], "shape": rec["shape"],
                     "sha256": rec["sha256"], "role": "gate"})
        gates[gate] = {"label": gate, "converged": True, "exposure_ms": exp,
                       "peak": int(arr.max()), "saturated_px": 0,
                       "attempts": [{"attempt": rec["attempt"], "exposure_ms": exp,
                                     "peak": int(arr.max()), "saturated_px": 0}]}
    files = {name: {"path": str(plates / name), "sha256": _sha(plates / name),
                    "shape": list(np.load(plates / name, allow_pickle=False).shape),
                    "dtype": str(np.load(plates / name, allow_pickle=False).dtype)}
             for name in ("camera_xy.npy", "target_cross.npy", "target_star.npy")}
    manifest = {
        "plates_manifest": {
            "geometry": {"ccd_shape_hw": list(CCC),
                         "target_bounds": {"x_min": 32.0, "x_max": 48.0,
                                           "y_min": 22.0, "y_max": 38.0}},
            "files": files,
        },
        "exposure_gate": gates,
        "frames": frames,
    }
    (run_dir / "capture_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    (run_dir / "raw_manifest.json").write_text(
        json.dumps({"raw_files": raws}), encoding="utf-8")
    return {"run": run_dir, "plates": plates, "out": out_dir, "target": target,
            "manifest": manifest}


def test_end_to_end_extrapolation_e0_and_bare_box(tmp_path: Path) -> None:
    f = _build(tmp_path)
    k = 1.446 / 0.034
    r = run(f["run"], f["plates"], f["out"], expected_hw=CCC)
    assert r["grid_label"] == GRID_LABEL
    assert r["extrapolation"]["factor"] == pytest.approx(k, rel=1e-12)
    flat = np.full(CCC, 2500.0)
    e0 = float((flat * k).sum())
    xy = np.load(f["plates"] / "camera_xy.npy")
    flat_sampled = map_coordinates(flat * k, [xy[..., 1], xy[..., 0]], order=1,
                                   mode="nearest")
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
    obj = ShapeObjective(f["target"])
    for shape in ("cross", "star"):
        s = r["shapes"][shape]
        assert s["e0_measured_0p034ms"] == pytest.approx(flat.sum())
        assert s["e0_extrapolated"] == pytest.approx(e0)
        assert s["numerator_exposure_ms"] == pytest.approx(1.446)
        assert s["denominator_measured_exposure_ms"] == pytest.approx(0.034)
        fcm = float(flat_sampled[obj.core].mean())
        for side in ("inversion", "transfer_final"):
            m = s["calibers"]["bilinear"]["sides"][side]
            sampled = map_coordinates(np.full(CCC, 2600.0), [xy[..., 1], xy[..., 0]],
                                      order=1, mode="nearest")
            assert m["ee_numerator_box_sum"] == pytest.approx(float(sampled[obj.box].sum()))
            assert m["ee_roi"] == pytest.approx(float(sampled[obj.box].sum()) / e0)
            assert m["diag_ee_roi_area_weighted"] == pytest.approx(
                float((sampled[obj.box] * STEP * STEP).sum()) / e0)
            assert m["cv_denominator_flat_core_mean_extrapolated"] == pytest.approx(fcm)
            assert m["core_cv"] == pytest.approx(
                float(sampled[obj.core].std()) / fcm, rel=1e-9)


def test_joint_strict_three_conditions() -> None:
    base = {"ee_roi": 1.0, "core_cv": 1.0, "target_pearson": 0.1}
    win = {"ee_roi": 1.1, "core_cv": 0.9, "target_pearson": 0.2}
    assert _joint(win, base, "ee_roi")["joint_inversion_wins"]
    assert not _joint(win, dict(base, core_cv=0.9), "ee_roi")["joint_inversion_wins"]
    tie = {"ee_roi": 1.1, "core_cv": 0.9, "target_pearson": 0.1}
    assert not _joint(tie, base, "ee_roi")["joint_inversion_wins"]


def test_threshold_diagnosis_cv_passes() -> None:
    d = _diag({"ee_roi": 4.5e-5, "core_cv": 0.0036, "target_pearson": -0.02})
    assert d["cv_le_1.5"] is True
    assert d["ee_ge_0.5"] is False
    assert d["pearson_ge_0.5"] is False


def test_final_gate_frame_rejects_default_full_frame(tmp_path: Path) -> None:
    f = _build(tmp_path)
    index = {"gate/flat_gray0/attempt_01_frame.npy":
             {"path": "gate/flat_gray0/attempt_01_frame.npy", "sha256": _sha(
                 f["run"] / "gate/flat_gray0/attempt_01_frame.npy"),
              "dtype": "uint16", "shape": list(CCC), "peak": 2500,
              "exposure_ms_readback": 0.034}}
    with pytest.raises(VerdictError, match="非全幅"):
        _final_gate_frame(f["manifest"], "flat_gray0", f["run"], index)


@pytest.mark.parametrize("case", ["sha", "peak", "exposure", "dtype"])
def test_final_gate_frame_contract_rejections(tmp_path: Path, case: str) -> None:
    f = _build(tmp_path)
    gate = "flat_gray0"
    rel = "gate/flat_gray0/attempt_01_frame.npy"
    index = {rel: {"path": rel, "sha256": _sha(f["run"] / rel), "dtype": "uint16",
                   "shape": list(CCC), "peak": 2500, "exposure_ms_readback": 0.034}}
    man = json.loads((f["run"] / "capture_manifest.json").read_text(encoding="utf-8"))
    if case == "sha":
        index[rel]["sha256"] = "0" * 64
    elif case == "peak":
        man["exposure_gate"][gate]["attempts"][-1]["peak"] = 2500
        man["exposure_gate"][gate]["peak"] = 2500
        man["exposure_gate"][gate]["exposure_ms"] = 0.034
        (f["run"] / rel).unlink()
        arr = _frame(f["run"] / rel, 100)
        index[rel].update(sha256=_sha(f["run"] / rel), peak=int(arr.max()))
        man["exposure_gate"][gate]["attempts"][-1]["peak"] = 100
        man["exposure_gate"][gate]["peak"] = 100
    elif case == "exposure":
        index[rel]["exposure_ms_readback"] = 0.0
    elif case == "dtype":
        (f["run"] / rel).unlink()
        np.save(f["run"] / rel, np.full(CCC, 2500.0, dtype=np.float32))
        index[rel].update(sha256=_sha(f["run"] / rel), dtype="float32")
    with pytest.raises(VerdictError):
        _final_gate_frame(man, gate, f["run"], index, expected_hw=CCC)


def test_registry_sha_mismatch_and_absence(tmp_path: Path) -> None:
    f = _build(tmp_path)
    grid = f["plates"] / "camera_xy.npy"
    with pytest.raises(VerdictError, match="plates_manifest"):
        _check_registered(grid, {"camera_xy.npy": {"sha256": "0" * 64}}, "camera_xy.npy")
    assert _check_registered(grid, {}, "camera_xy.npy")["registered_in_plates_manifest"] is False


def test_target_npz_mismatch_rejected(tmp_path: Path) -> None:
    f = _build(tmp_path)
    np.savez(f["plates"] / "cross_seed.npz", target=np.zeros((GRID_N, GRID_N)),
             model_phase=np.zeros((4, 4)))
    registry = f["manifest"]["plates_manifest"]["files"]
    with pytest.raises(VerdictError, match="target"):
        _load_target(f["plates"], "cross", registry, (GRID_N, GRID_N))


def test_out_dir_isolation(tmp_path: Path) -> None:
    f = _build(tmp_path)
    for bad in (f["run"], f["plates"], f["run"] / "sub", tmp_path):
        with pytest.raises(VerdictError, match="重叠"):
            _check_out_dir(bad, f["run"], f["plates"])
    _check_out_dir(f["out"], f["run"], f["plates"])
