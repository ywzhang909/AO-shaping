# -*- coding: utf-8 -*-
"""离线证据汇总脚本的定向单测（2026-12-15）。

全部用例只在 pytest 临时目录构造最小 manifest / frames / references，不访问真实数据目录，
不打开或占用任何设备。覆盖：

- ``PUPIL_RADIUS_HARD_FAIL`` / ``hard_fail`` 原样保留，门限未放宽、未重采；
- 帧数（104）、逐帧 SHA256、聚合 SHA256、npy 头部 shape/dtype/字节数；
- 五个参考帧 SHA256；
- 缺文件、config SHA 不匹配时抛出清晰错误；
- CLI 写出 JSON/Markdown 且重复运行结果一致。
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from scripts.slm import consolidate_next_capture_evidence_20261215 as evidence_mod


# --------------------------------------------------------------------------- #
# 最小 .npy 构造与证据树工具
# --------------------------------------------------------------------------- #
def _npy_bytes(shape: tuple[int, ...], dtype: str, payload: bytes | None = None) -> bytes:
    """生成合法的最小 .npy 字节（默认数据为全零，可指定 payload）。"""
    header_dict = {
        "descr": dtype,
        "fortran_order": False,
        "shape": shape,
    }
    header_text = repr(header_dict)
    # numpy 要求 10 + header_len 为 64 字节对齐（含结尾换行）
    base = 10 + len(header_text.encode("latin1")) + 1
    pad = (64 - base % 64) % 64
    header_text = header_text + " " * pad + "\n"
    header_raw = header_text.encode("latin1")
    prefix = b"\x93NUMPY" + bytes([1, 0]) + struct.pack("<H", len(header_raw))
    itemsize = int("".join(ch for ch in dtype[2:] if ch.isdigit()) or "1")
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    data_len = n_elements * itemsize
    if payload is None:
        payload = bytes(data_len)
    assert len(payload) == data_len
    return prefix + header_raw + payload


def _write_npy(path: Path, shape: tuple[int, ...], dtype: str = "<u2", seed: int = 0) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    itemsize = int("".join(ch for ch in dtype[2:] if ch.isdigit()) or "1")
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    # 用 seed 生成可区分内容的小 payload
    payload = bytes((seed + i) % 256 for i in range(n_elements * itemsize))
    raw = _npy_bytes(shape, dtype, payload)
    path.write_bytes(raw)
    return raw


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _build_tree(
    root: Path,
    *,
    frame_count: int = 104,
    frame_shape: tuple[int, ...] = (2, 3),
    frame_dtype: str = "<u2",
) -> dict[str, Path]:
    precheck_dir = root / "precheck"
    halfplane_dir = root / "halfplane"
    out_dir = root / "out"
    precheck_dir.mkdir(parents=True, exist_ok=True)
    halfplane_dir.mkdir(parents=True, exist_ok=True)

    # ---- 调制预检 ----
    mod_checks = {"P1": True, "P2": True, "P3": True, "P4": True, "P5": True, "R0_pair": True}

    def _pass(r_raw: float, r_bg: float, e: float, b_raw: float, b_bg: float) -> dict[str, Any]:
        return {
            "f0_argmax": [1273, 1162],
            "centroid": [1274.7, 1162.6],
            "R0_px": 5.9767,
            "R": {"raw": r_raw, "bgsub": r_bg, "n_px": 113},
            "E": e,
            "saturated_px": {"f0": 0, "f2": 0, "f3": 0},
            "exposure_ms": 0.02,
            "B": {"raw": b_raw, "bgsub": b_bg, "n_px": 113},
        }

    mod_manifest = {
        "schema": "modulation-precheck-device/1",
        "started_utc": "2026-12-15T14:34:16.156168Z",
        "finished_utc": "2026-12-15T14:38:09.402802Z",
        "argv": ["--device", "--out", "data\\capture\\modulation_precheck_postrotation_20261215"],
        "config": "config.json",
        "devices": {"laser_touched": False},
        "occupancy": {
            "lock_started_utc": "2026-12-15T14:34:29.089128Z",
            "ccd_started_utc": "2026-12-15T14:37:59.703677Z",
            "slm_started_utc": "2026-12-15T14:38:00.752197Z",
            "released_utc": "2026-12-15T14:38:09.402802Z",
        },
        "device_lock": {
            "acquired_utc": "2026-12-15T14:34:29.089114Z",
            "released_utc": "2026-12-15T14:38:09.402802Z",
            "released": True,
        },
        "passes": {
            "pass1": _pass(0.868588133917668, 0.8673999551918747, 0.9995011724793061,
                           0.9294780636600568, 0.9288404297312579),
            "pass2": _pass(0.9037, 0.9021, 0.99986, 1.0247, 1.0239),
        },
        "verdict": "PASS",
        "hard_fail": None,
        "R_post": 0.8861358661057901,
        "judge": {
            "verdict": "PASS",
            "R_post": 0.8861358661057901,
            "checks": mod_checks,
            "gate_center": [0.05, 0.95],
        },
        "exposure": {"initial_ms": 0.023, "final_ms": 0.02, "cap_ms": 0.1},
        "frames": {},
        "cleanup": {"slm_closed": True, "camera_closed": True, "lock_released": True},
    }
    _write_json(precheck_dir / "manifest.json", mod_manifest)
    _write_json(precheck_dir / "config.json", {"schema": "modulation-precheck-postrotation-config/1"})

    # ---- #267 y 轴半平面 ----
    config = {
        "schema": "issue267-halfplane-config/1",
        "issue": 267,
        "two_pass_r_tol_px": 4.0,
        "two_pass_dstar_tol_px": 4.0,
        "sweep_grids_px": {"y": {"lo": 420.0, "hi": 1190.0, "step": 15.0, "n_points": 52}},
        "passes_per_axis": 2,
    }
    _write_json(halfplane_dir / "config.json", config)
    config_sha = _sha256_bytes((halfplane_dir / "config.json").read_bytes())

    hp_manifest = {
        "schema": "hwverify-halfplane/1",
        "started": "2026-12-15T14:52:07Z",
        "argv": [
            "--out", "data\\capture\\halfplane_boundary_20261215_y",
            "--axis", "y", "--exposure-ms", "0.02",
        ],
        "method": {
            "pattern": "half_plane_tilt_boundary",
            "two_pass_r_tol": 4.0,
            "two_pass_dstar_tol": 4.0,
        },
        "precheck": {"exposure_ms": 0.034, "gate_exposure_ms": 0.1},
        "config": "config.json",
        "config_sha256": config_sha,
        "bench_lock": {
            "acquired_utc": "2026-12-15T14:52:19+00:00",
            "released": None,
            "released_utc": None,
            "path": "bench.lock",
        },
        "exposure": {"start_ms": 0.02, "final_ms": 0.034},
        "cleanup": {"slm_closed": True, "camera_closed": True, "lock_released": True},
    }
    _write_json(halfplane_dir / "halfplane_manifest.json", hp_manifest)

    hp_summary = {
        "schema": "hwverify-halfplane-summary/1",
        "completed": "2026-12-15T14:57:44Z",
        "verdict": "PUPIL_RADIUS_HARD_FAIL",
        "axis_status": {
            "y": {
                "axis": "y",
                "passes": {"1": False, "2": True},
                "pass_fails": {"pass1.C5b_fit_stability": False},
                "R_pass1": 226.88849898305835,
                "R_pass2": 222.4212617968393,
                "two_pass_r_ok": False,
                "two_pass_diff_px": 4.467237186219052,
                "d_star_pass1_px": 996.2087224505043,
                "d_star_pass2_px": 995.3004924120116,
                "two_pass_dstar_ok": True,
                "two_pass_dstar_diff_px": 0.9082300384926612,
                "two_pass_dstar_tol_px": 4.0,
                "two_pass_ok": False,
                "r_star_px": None,
                "d_star_px": None,
                "status": "hard_fail",
                "reason": "two_pass_diff=4.467237186219052px > 4.0px",
            }
        },
        "centre_prior_agree": True,
        "centre_deviation_px": {"y": 56.72545767359577},
        "criterion_fails": ["y.C5b_fit_stability"],
        "saturated_px_total": 0,
        "saturated_frames": 0,
    }
    _write_json(halfplane_dir / "summary.json", hp_summary)

    device_release = {
        "schema": "device-release/1",
        "released_utc": "2026-12-15T14:57:44+00:00",
        "slm_closed": True,
        "camera_closed": True,
        "lock_released": True,
    }
    _write_json(halfplane_dir / "device_release.json", device_release)

    for key, filename in evidence_mod.REFERENCE_FILES.items():
        _write_npy(halfplane_dir / "references" / filename, frame_shape, frame_dtype, seed=100 + len(key))

    frames_dir = halfplane_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(frame_count):
        pass_name = "y_pass1" if idx < 52 else "y_pass2"
        local = idx if idx < 52 else idx - 52
        _write_npy(frames_dir / f"{pass_name}_{local:04d}.npy", frame_shape, frame_dtype, seed=idx)

    return {
        "precheck": precheck_dir,
        "halfplane": halfplane_dir,
        "out": out_dir,
    }


# --------------------------------------------------------------------------- #
# 1. 硬失败原样保留
# --------------------------------------------------------------------------- #
def test_hard_fail_preserved_no_relax_no_recapture(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    evidence = evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])
    hp = evidence["halfplane_y"]

    assert hp["verdict"] == "PUPIL_RADIUS_HARD_FAIL"
    assert hp["status"] == "hard_fail"
    assert hp["reason"] == "two_pass_diff=4.467237186219052px > 4.0px"
    assert hp["criterion_fails"] == ["y.C5b_fit_stability"]
    assert hp["two_pass_r_ok"] is False
    assert hp["two_pass_dstar_ok"] is True
    assert hp["two_pass_ok"] is False
    assert hp["two_pass_diff_px"] == pytest.approx(4.467237186219052)
    assert hp["two_pass_dstar_diff_px"] == pytest.approx(0.9082300384926612)
    assert hp["R_pass1"] == pytest.approx(226.88849898305835)
    assert hp["R_pass2"] == pytest.approx(222.4212617968393)
    assert hp["d_star_pass1_px"] == pytest.approx(996.2087224505043)
    assert hp["d_star_pass2_px"] == pytest.approx(995.3004924120116)
    assert hp["centre_prior_agree"] is True
    assert hp["centre_deviation_px"]["y"] == pytest.approx(56.72545767359577)
    assert hp["saturated_px_total"] == 0
    assert hp["saturated_frames"] == 0
    assert hp["exposure"]["final_ms"] == pytest.approx(0.034)
    assert hp["all_closed_and_released"] is True
    assert hp["config_sha256_match"] is True
    assert evidence["policy_note"] == "硬失败，门限未放宽、未重采"
    assert evidence["device_operations_performed"] is False
    assert evidence["offline_only"] is True

    md = evidence_mod.render_markdown(evidence)
    assert "硬失败，门限未放宽、未重采" in md
    assert "PUPIL_RADIUS_HARD_FAIL" in md
    assert "`status=hard_fail`" in md or "| status | `hard_fail` |" in md
    assert "two_pass_r_ok" in md
    assert "|ΔR|=4.467237186219052 px" in md
    assert "4.0 px" in md
    assert "未重采" in md
    # 调制预检通过信息仍在，但不能覆盖半平面硬失败
    assert evidence["modulation_precheck"]["verdict"] == "PASS"
    assert evidence["modulation_precheck"]["R_post"] == pytest.approx(0.8861358661057901)


# --------------------------------------------------------------------------- #
# 2. 帧/参考 SHA、帧数、shape、dtype
# --------------------------------------------------------------------------- #
def test_frames_and_references_sha_count_shape_dtype(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path, frame_count=104, frame_shape=(2, 3), frame_dtype="<u2")
    evidence = evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])
    frames = evidence["halfplane_y"]["frames"]

    assert frames["frame_count"] == 104
    assert frames["expected_frame_count"] == 104
    assert frames["shape"] == [2, 3]
    assert frames["dtype"] == "<u2"
    assert frames["first_frame"] == "y_pass1_0000.npy"
    assert frames["last_frame"] == "y_pass2_0051.npy"
    assert len(frames["sha256_list"]) == 104

    frames_dir = tree["halfplane"] / "frames"
    sorted_files = sorted(frames_dir.glob("*.npy"))
    aggregate = hashlib.sha256()
    for entry, path in zip(frames["sha256_list"], sorted_files, strict=True):
        raw = path.read_bytes()
        aggregate.update(raw)
        assert entry["name"] == path.name
        assert entry["sha256"] == _sha256_bytes(raw)
        assert entry["bytes"] == len(raw)
        assert entry["shape"] == [2, 3]
        assert entry["dtype"] == "<u2"

    assert frames["bytes_per_frame"] == len(sorted_files[0].read_bytes())
    assert frames["total_bytes"] == sum(p.stat().st_size for p in sorted_files)
    assert frames["first_frame_sha256"] == _sha256_bytes(sorted_files[0].read_bytes())
    assert frames["last_frame_sha256"] == _sha256_bytes(sorted_files[-1].read_bytes())
    assert frames["aggregate_sha256"] == aggregate.hexdigest()

    refs = evidence["halfplane_y"]["references"]
    assert set(refs) == set(evidence_mod.REFERENCE_FILES)
    for key, filename in evidence_mod.REFERENCE_FILES.items():
        raw = (tree["halfplane"] / "references" / filename).read_bytes()
        assert refs[key]["file"] == f"references/{filename}"
        assert refs[key]["sha256"] == _sha256_bytes(raw)
        assert refs[key]["shape"] == [2, 3]
        assert refs[key]["dtype"] == "<u2"
        assert refs[key]["bytes"] == len(raw)


def test_parse_npy_header_real_shape_and_dtype(tmp_path: Path) -> None:
    """解析真实尺寸头部（只写头部字节，不分配 10MB 数据）。"""
    header_only = _npy_bytes((1944, 2592), "<u2")[:128]
    path = tmp_path / "header_only.npy"
    path.write_bytes(header_only)
    parsed = evidence_mod.parse_npy_header(path)
    assert parsed["shape"] == [1944, 2592]
    assert parsed["dtype"] == "<u2"
    assert parsed["itemsize"] == 2
    assert parsed["expected_bytes"] == 1944 * 2592 * 2 + parsed["header_bytes"]
    assert parsed["header_bytes"] == 128
    assert parsed["expected_bytes"] == 10077824


# --------------------------------------------------------------------------- #
# 3. 缺文件 / 校验失败时清晰报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "relative, keyword",
    [
        ("halfplane/summary.json", "summary.json"),
        ("halfplane/halfplane_manifest.json", "halfplane_manifest.json"),
        ("halfplane/config.json", "config.json"),
        ("halfplane/device_release.json", "device_release.json"),
        ("precheck/manifest.json", "manifest.json"),
        ("halfplane/references/precheck_f0.npy", "precheck_f0.npy"),
        ("halfplane/references/tilt_ref_y_pass2.npy", "tilt_ref_y_pass2.npy"),
    ],
)
def test_missing_file_raises_clear_error(tmp_path: Path, relative: str, keyword: str) -> None:
    tree = _build_tree(tmp_path)
    target = tree["halfplane"].parent / relative
    assert target.is_file()
    target.unlink()
    with pytest.raises(evidence_mod.EvidenceError) as excinfo:
        evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])
    message = str(excinfo.value)
    assert "缺少必需文件" in message
    assert keyword in message


def test_missing_frames_dir_raises_clear_error(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    frames_dir = tree["halfplane"] / "frames"
    frames_dir.rename(frames_dir.parent / "frames_moved")
    with pytest.raises(evidence_mod.EvidenceError, match="frames"):
        evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])


def test_missing_modulation_config_is_allowed(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    (tree["precheck"] / "config.json").unlink()
    evidence = evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])
    mod = evidence["modulation_precheck"]
    assert mod["config_present"] is False
    assert mod["config_sha256"] is None


def test_config_sha_mismatch_raises_clear_error(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    config_path = tree["halfplane"] / "config.json"
    config_path.write_text(config_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(evidence_mod.EvidenceError, match="config_sha256 不匹配"):
        evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])


def test_frame_count_mismatch_raises_clear_error(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path, frame_count=103)
    with pytest.raises(evidence_mod.EvidenceError, match="帧数不符"):
        evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])


def test_frame_size_mismatch_raises_clear_error(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    frame = tree["halfplane"] / "frames" / "y_pass1_0000.npy"
    frame.write_bytes(frame.read_bytes()[:-2])
    with pytest.raises(evidence_mod.EvidenceError, match="帧文件大小与头部不符"):
        evidence_mod.collect_evidence(tree["precheck"], tree["halfplane"])


# --------------------------------------------------------------------------- #
# 4. CLI 输出与可重复性
# --------------------------------------------------------------------------- #
def test_cli_writes_outputs_and_is_repeatable(tmp_path: Path) -> None:
    tree = _build_tree(tmp_path)
    argv = [
        "--precheck-dir", str(tree["precheck"]),
        "--halfplane-dir", str(tree["halfplane"]),
        "--out-dir", str(tree["out"]),
    ]
    assert evidence_mod.main(argv) == 0
    json_path = tree["out"] / "evidence_summary.json"
    md_path = tree["out"] / "evidence_summary.md"
    assert json_path.is_file()
    assert md_path.is_file()

    first_json_sha = evidence_mod.sha256_file(json_path)
    first_md_sha = evidence_mod.sha256_file(md_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["halfplane_y"]["verdict"] == "PUPIL_RADIUS_HARD_FAIL"
    assert payload["halfplane_y"]["status"] == "hard_fail"
    md = md_path.read_text(encoding="utf-8")
    assert "硬失败，门限未放宽、未重采" in md
    assert "--device" in md
    assert "data\\capture\\halfplane_boundary_20261215_y" in md

    assert evidence_mod.main(argv) == 0
    assert evidence_mod.sha256_file(json_path) == first_json_sha
    assert evidence_mod.sha256_file(md_path) == first_md_sha


def test_cli_returns_nonzero_on_missing_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "--precheck-dir", str(tmp_path / "no_precheck"),
        "--halfplane-dir", str(tmp_path / "no_halfplane"),
        "--out-dir", str(tmp_path / "out"),
    ]
    assert evidence_mod.main(argv) == 2
    captured = capsys.readouterr()
    assert "缺少调制预检目录" in captured.err
    assert not (tmp_path / "out").exists()
