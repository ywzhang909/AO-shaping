"""新增历史归档格式的离线契约测试 (不碰设备, 不需要 Qt)。

覆盖:
* WS-OPMPC 新会话归档 (manifest + rounds + 相位) 与旧版仅 CCD 帧目录;
* Zernike 闭环 ``closed_loop/.../iter*`` 序列、灰度相位换算与损坏条目跳过;
* 离轴既有 ``record.json`` / ``records.jsonl`` / 标定元数据字段提取;
* 扫描只列非 ``*.pkl`` 新增格式、跳过 ``dump/`` 且按修改时间倒序。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.gui.slm.transfer_desktop import archive_replay as ar
from ao_shaping.gui.slm.transfer_desktop import history_formats as hf
from ao_shaping.tools.slm.ws_opmpc.recording import WSOPMPCRecorder
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


@dataclass
class _Spec:
    shape: str
    offset_x_px: float = 0.0
    offset_y_px: float = 0.0


@dataclass
class _Metrics:
    target_pearson_roi: float
    core_cv_bgsub: float
    saturated_px: int = 0


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[object | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stage1_calibration(source_path: str) -> Stage1Calibration:
    return Stage1Calibration(
        source_path=source_path,
        pupil_cx_slm=946.3,
        pupil_cy_slm=688.9,
        working_gate_radius_px=340.0,
        jacobian_2x2=((1.0, 0.1), (0.2, 2.0)),
        carrier_fx_cyc_per_px=0.0625,
        carrier_fy_cyc_per_px=0.0,
        carrier_period_px=16,
        carrier_axis="x",
        carrier_sign=1,
        roi_size=(512, 512),
        roi_center=(1356, 1402),
        zero_xy_ccd=(1373, 929),
        recommended_start_exposure_ms=0.08,
    )


def test_discover_and_load_ws_opmpc_new_and_legacy(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws_opmpc_20261226T010203Z"
    recorder = WSOPMPCRecorder(
        ws_dir, _stage1_calibration("stage1_record.json"), {"save_frames": True}
    )
    spec = _Spec(shape="square")
    phase0 = np.linspace(0.0, 2.0 * math.pi, 20, dtype=np.float32).reshape(4, 5)
    phase1 = np.linspace(1.0, 2.0, 20, dtype=np.float32).reshape(4, 5)
    frame = np.arange(20, dtype=np.uint16).reshape(4, 5)
    recorder.record(
        0, spec, _Metrics(0.80, 0.20), phase0, suffix="init",
        wall_ms=12.5, solve_ms=5.0, compose_ms=1.5, exposure_ms=0.08, gain=0.58,
    )
    recorder.record(
        2, spec, _Metrics(0.92, 0.10), phase1,
        wall_ms=8.0, solve_ms=3.0, compose_ms=1.0, exposure_ms=0.08, gain=0.50,
    )
    np.save(ws_dir / "frames" / "r0000_square_init.npy", frame, allow_pickle=False)
    np.save(ws_dir / "frames" / "r0002_square.npy", frame, allow_pickle=False)
    (ws_dir / "records.jsonl").open("a", encoding="utf-8").write("{broken\n")

    # 旧版目录: 只有 r*.npy 帧与可选的相位文件, 无 manifest/rounds。
    legacy_dir = tmp_path / "ws_opmpc_legacy"
    legacy_dir.mkdir()
    legacy_phase = np.full((2, 3), 0.5, dtype=np.float32)
    np.save(legacy_dir / "r0003_star.npy", frame, allow_pickle=False)
    np.save(legacy_dir / "r0003_star_phase.npy", legacy_phase, allow_pickle=False)
    np.save(legacy_dir / "r0004_cross.npy", frame, allow_pickle=False)

    # 旧 pkl 与 dump 回收目录都不应出现在新增格式列表中。
    (tmp_path / "capture_records.pkl").write_bytes(b"not a pickle")
    _write_json(tmp_path / "dump" / "record.json", {"stage1b_pupil": {}})

    entries = hf.discover_history(tmp_path)
    paths = [entry.path for entry in entries]
    assert all(p.suffix.lower() != ".pkl" for p in paths)
    assert all(not entry.relative.startswith("dump/") for entry in entries)
    assert not any(p.name == "ws_opmpc_record.json" for p in paths)
    assert ws_dir in paths
    assert legacy_dir in paths
    assert [entry.mtime for entry in entries] == sorted(
        (entry.mtime for entry in entries), reverse=True
    )

    ws_entry = next(entry for entry in entries if entry.path == ws_dir)
    assert ws_entry.kind == hf.REPLAY_SCHEMA
    payload = hf.load_history(ws_entry)
    assert payload.flavor == "replay_v1"
    assert len(payload.records) == 2
    assert payload.notice == "跳过 1 条损坏记录"
    first, second = payload.records
    assert first.label == "r0000_square_init"
    assert first.ccd_path == ws_dir / "frames" / "r0000_square_init.npy"
    assert first.phase is not None
    assert np.allclose(first.phase, phase0)
    assert first.metrics["target_pearson_roi"] == 0.8
    assert first.metrics["wall_ms"] == 12.5
    assert second.ccd_path == ws_dir / "frames" / "r0002_square.npy"
    assert np.allclose(second.phase, phase1)

    fields = hf.calibration_fields(ws_entry)
    assert fields["光瞳中心"] == "(946.3, 688.9) SLM px"
    assert fields["工作门控半径"] == "340 px"
    assert fields["载波雅可比"] == "[[1, 0.1], [0.2, 2]] CCD px/(cyc·SLM px)"
    assert fields["载波周期"] == "16 px"
    assert fields["载波轴"] == "x"
    assert fields["载波符号"] == "+1"
    assert fields["载波频率"] == "fx=0.0625, fy=0 cyc/px"
    assert fields["ROI 尺寸"] == "512×512 px"
    assert fields["ROI 中心"] == "(1356, 1402) px"
    assert fields["零级位置"] == "(1373, 929) px"
    assert fields["推荐曝光"] == "0.08 ms"
    assert fields["标定来源"] == "stage1_record.json"

    legacy_entry = next(entry for entry in entries if entry.path == legacy_dir)
    legacy_payload = hf.load_history(legacy_entry)
    assert legacy_payload.flavor == "ws_opmpc_frames"
    assert legacy_payload.notice
    assert [rec.label for rec in legacy_payload.records] == [
        "star 轮 3 (round)",
        "cross 轮 4 (round)",
    ]
    assert np.allclose(legacy_payload.records[0].phase, legacy_phase)
    assert legacy_payload.records[1].phase is None


def test_discover_and_load_continuous_shaping_pairs_phase_with_frames(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "continuous_shaping_20261229T010203Z"
    (session_dir / "frames").mkdir(parents=True)
    (session_dir / "phases").mkdir(parents=True)
    _write_json(session_dir / "config.json", {"policy": "accept"})
    (session_dir / "slm_state.jsonl").write_text('{"status":"unavailable"}\n', encoding="utf-8")
    phase = np.linspace(0.0, 6.28, 6, dtype=np.float32).reshape(2, 3)
    frame = np.arange(6, dtype=np.uint16).reshape(2, 3)
    np.save(session_dir / "phases" / "00001_phase.npy", phase, allow_pickle=False)
    np.save(session_dir / "frames" / "00002_frame.npy", frame, allow_pickle=False)
    np.save(session_dir / "frames" / "00003_frame.npy", frame + 1, allow_pickle=False)
    _write_jsonl(session_dir / "records.jsonl", [
        {
            "kind": "phase", "name": "00001_phase", "index": 1,
            "phase": "phases/00001_phase.npy", "phase_id": "phase-1",
        },
        {
            "kind": "frame", "name": "00002_frame", "index": 2,
            "frame": "frames/00002_frame.npy", "phase": "phases/00001_phase.npy",
        },
        {
            "kind": "frame", "name": "00003_frame", "index": 3,
            "frame": "frames/00003_frame.npy", "phase": "phases/00001_phase.npy",
        },
    ])

    entries = hf.discover_history(tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.kind == hf.KIND_CONTINUOUS

    payload = hf.load_history(entry)
    assert payload.flavor == hf.KIND_CONTINUOUS
    assert len(payload.records) == 2
    assert payload.records[0].ccd_path == session_dir / "frames" / "00002_frame.npy"
    assert payload.records[0].phase is not None
    assert np.allclose(payload.records[0].phase, phase)
    assert payload.records[1].ccd_path == session_dir / "frames" / "00003_frame.npy"
    assert np.array_equal(
        np.load(payload.records[1].ccd_path, allow_pickle=False), frame + 1
    )


def test_discover_and_load_zernike_closed_loop(tmp_path: Path) -> None:
    root = tmp_path / "zernike_correction_demo"
    run_dir = root / "debug_demo"
    group_dir = run_dir / "closed_loop" / "g0.8_l0.2"
    _write_json(root / "report_demo.json", {
        "device": {
            "slm": {"wavelength_nm": 1064, "shift_x": 35, "shift_y": 100},
            "wfs": {"exposure_time_ms": 3.99},
        },
        "shift": [35, 100],
        "matrix_radius": 240.0,
        "closed_loop": {"gain": 0.8, "leak": 0.2},
    })
    _write_json(run_dir / "manifest.json", {"report": "report_demo.json"})
    _write_json(group_dir / "iter0_before" / "metrics.json", {
        "iter": 0, "rms": 1.0, "slm_shift": [35, 100], "phase_radius": 240.0,
    })
    (group_dir / "iter0_before" / "phase_gray.npy").write_bytes(b"not npy")
    _write_json(group_dir / "iter1" / "metrics.json", {
        "iter": 1, "rms": 0.5, "gain": 0.8, "leak": 0.2,
        "slm_shift": [36, 100], "phase_radius": 239.0,
    })
    gray = np.linspace(0, 1023, 12, dtype=np.uint16).reshape(3, 4)
    np.save(group_dir / "iter1" / "phase_gray.npy", gray, allow_pickle=False)
    _write_json(group_dir / "iter2_broken" / "metrics.json", {"iter": 2})
    (group_dir / "iter2_broken" / "metrics.json").write_text(
        "{broken", encoding="utf-8"
    )

    entries = hf.discover_history(root)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.kind == hf.KIND_ZERNIKE_CLOSED_LOOP
    assert entry.path == group_dir

    payload = hf.load_history(entry)
    assert payload.flavor == "zernike_closed_loop"
    assert [rec.label for rec in payload.records] == ["iter 0 (before)", "iter 1"]
    assert "跳过 1 个损坏的迭代目录" in payload.notice
    assert payload.records[0].phase is None
    assert payload.records[0].metrics["rms"] == 1.0
    expected = (
        gray.astype(np.float32) / float(ar.preview_max_gray()) * (2.0 * math.pi)
    )
    assert payload.records[1].phase is not None
    assert np.allclose(payload.records[1].phase, expected)

    fields = hf.calibration_fields(entry)
    assert fields["SLM 位移"] == "(35, 100) px"
    assert fields["相位半径"] == "240 px"
    assert fields["增益"] == "0.8"
    assert fields["泄漏"] == "0.2"
    assert fields["波长"] == "1064 nm"
    assert fields["WFS 曝光"] == "3.99 ms"
    assert fields["矩阵半径"] == "240 px"
    assert fields["标定来源"] == "report_demo.json"


def test_discover_and_load_offaxis_records_and_metadata(tmp_path: Path) -> None:
    stage_dir = tmp_path / "offaxis_dynamic_demo" / "stage1b_demo"
    frames = stage_dir / "frames"
    frames.mkdir(parents=True)
    frame = np.arange(6, dtype=np.uint16).reshape(2, 3)
    np.save(frames / "roi_sel_0.npy", frame, allow_pickle=False)
    np.save(frames / "roi_sel_1.npy", frame, allow_pickle=False)
    phase = np.linspace(0.0, 1.0, 6, dtype=np.float32).reshape(2, 3)
    np.save(stage_dir / "phase_flat.npy", phase, allow_pickle=False)
    _write_jsonl(stage_dir / "records.jsonl", [
        {
            "label": "sel_0", "path": "frames/roi_sel_0.npy",
            "phase_file": "phase_flat.npy", "exposure_ms": 0.08,
            "peak": 2500, "saturated_px": 0, "shape": [2, 3], "dtype": "uint16",
        },
        "{broken",
        {
            "label": "sel_1", "path": "frames/roi_sel_1.npy",
            "phase_file": "phase_flat.npy", "exposure_ms": 0.08,
            "peak": 2480, "saturated_px": 0, "shape": [2, 3], "dtype": "uint16",
        },
    ])
    _write_json(stage_dir / "config.json", {
        "devices": {
            "wavelength_gray": [1064, 993],
            "exposure_range_ms": [0.02, 1000.0],
            "bit_depth": 12,
        },
        "config": {"carrier_periods": [16, 24, 32], "entry_exposure_ms": 0.02},
        "carrier": {
            "zero_xy": [1372, 928],
            "exposure_ms": 0.02,
            "entries": [
                {"axis": "x", "sign": 1, "period": 16},
                {"axis": "y", "sign": -1, "period": 24},
            ],
            "pupil_reference": {
                "cx_panel": 946.3, "cy_panel": 688.9, "R_w_mean": 349.0,
            },
        },
    })
    _write_json(stage_dir / "optical_path_record.json", {
        "devices": {
            "wavelength_gray": [1064, 993],
            "exposure_range_ms": [0.02, 1000.0],
            "bit_depth": 12,
        },
        "roi": {
            "effective_size": [384, 384],
            "effective_center": [1688, 942],
            "clearance_from_zero_order_px": 124.0,
        },
        "exposure_roi": {"ms": 0.095},
    })

    entries = hf.discover_history(tmp_path)
    jsonl_entry = next(
        entry for entry in entries if entry.path == stage_dir / "records.jsonl"
    )
    assert jsonl_entry.kind == hf.KIND_OFFAXIS_RECORDS
    payload = hf.load_history(jsonl_entry)
    assert payload.flavor == "offaxis_records"
    assert len(payload.records) == 2
    assert "跳过 1 条损坏记录" in payload.notice
    rec0, rec1 = payload.records
    assert rec0.label == "sel_0"
    assert rec0.ccd_path == frames / "roi_sel_0.npy"
    assert rec0.phase is not None
    assert np.allclose(rec0.phase, phase)
    assert rec0.metrics["exposure_ms"] == 0.08
    assert rec0.metrics["peak"] == 2500
    assert rec0.metrics["saturated_px"] == 0
    assert rec1.ccd_path == frames / "roi_sel_1.npy"

    fields = hf.calibration_fields(jsonl_entry)
    assert fields["波长"] == "1064 nm (2π 灰度 993)"
    assert fields["曝光范围"] == "0.02~1000 ms"
    assert fields["位深"] == "12 bit"
    assert fields["零级位置"] == "(1372, 928) px"
    assert fields["载波周期候选"] == "16, 24, 32 px"
    assert fields["载波配置"] == "轴 x/y, 符号 +1/-1, 周期 16/24 px"
    assert fields["参考光瞳中心"] == "(946.3, 688.9) SLM px"
    assert fields["参考光瞳半径"] == "349 px"
    assert fields["ROI 尺寸"] == "384×384 px"
    assert fields["ROI 中心"] == "(1688, 942) px"
    assert fields["离零级余量"] == "124 px"
    assert fields["曝光"] == "0.02 ms"

    path_entry = next(
        entry
        for entry in entries
        if entry.path == stage_dir / "optical_path_record.json"
    )
    path_payload = hf.load_history(path_entry)
    assert path_payload.flavor == "offaxis_record"
    assert len(path_payload.records) == 1


def test_offaxis_stage0_stage1_records_and_fields(tmp_path: Path) -> None:
    stage0_record = tmp_path / "offaxis_stage0_demo" / "stage0_demo" / "record.json"
    _write_json(stage0_record, {
        "purpose": "offaxis_stage0_calib",
        "camera": {
            "sensor_shape": [1944, 2592],
            "exposure_range": [0.02, 1000.0],
        },
        "slm": {"wavelength_nm": 1064},
        "zero_order": {"mean": [1382.0, 924.5], "std_px": 0.47},
        "roi_candidates": [
            {"roi_size": [512, 512], "cx": 1382.0, "cy": 925.0},
            {"roi_size": [640, 640], "cx": 1382.0, "cy": 925.0},
        ],
        "exposure_ladder": [
            {"exposure_ms": 0.02, "saturated": False},
            {"exposure_ms": 0.04, "within_recommended_window": True},
        ],
        "ladder_analysis": {"recommended_exposure_ms": [0.04]},
    })

    stage1_dir = tmp_path / "offaxis_stage1_demo" / "stage1_demo"
    frames_dir = stage1_dir / "frames"
    frames_dir.mkdir(parents=True)
    np.save(frames_dir / "roi_0.npy", np.arange(6).reshape(2, 3), allow_pickle=False)
    stage1_record = stage1_dir / "record.json"
    _write_json(stage1_record, {
        "purpose": "offaxis_stage1_verify",
        "geometry": {
            "roi_size": [512, 512],
            "roi_center_xy": [1356, 1402],
            "predicted_plus1_ccd": [1370.0, 1403.333],
            "max_half_px": 214.0,
        },
        "alignment": {
            "exposure_ms": 0.08,
            "spot_ccd_xy": [1356.06, 1401.08],
            "shift_px": [0.06, -0.92],
        },
        "exposure": {
            "selection": {"recommended_exposure_ms": [0.06, 0.08]},
        },
        "stage0_zero_order_mean": [1387.0, 930.333],
        "frames": [
            {
                "label": "open_0", "path": "frames/roi_0.npy",
                "exposure_ms": 0.08, "phase_ref": "open",
                "shape": [2, 3], "dtype": "uint16",
            },
            {
                "label": "closed_0", "path": "frames/roi_0.npy",
                "exposure_ms": 0.08, "phase_ref": "closed_round",
                "shape": [2, 3], "dtype": "uint16",
            },
        ],
        "errors": ["boom"],
    })

    entries = hf.discover_history(tmp_path)
    stage0_entry = next(entry for entry in entries if entry.path == stage0_record)
    payload0 = hf.load_history(stage0_entry)
    assert payload0.flavor == "offaxis_record"
    assert len(payload0.records) == 1
    assert payload0.records[0].label == "offaxis_stage0_calib"
    assert payload0.records[0].metrics["zero_order.mean"] == [1382.0, 924.5]
    fields0 = hf.calibration_fields(stage0_entry)
    assert fields0["波长"] == "1064 nm"
    assert fields0["相机画幅"] == "1944×2592 px"
    assert fields0["曝光范围"] == "0.02~1000 ms"
    assert fields0["零级位置"] == "(1382, 924.5) px"
    assert fields0["零级重复性"] == "0.47 px"
    assert fields0["候选 ROI 尺寸"] == "512×512 px; 640×640 px"
    assert fields0["候选 ROI 中心"] == "(1382, 925) px"
    assert fields0["曝光阶梯"] == "0.02, 0.04 ms"
    assert fields0["推荐曝光"] == "0.04 ms"

    stage1_entry = next(entry for entry in entries if entry.path == stage1_record)
    payload1 = hf.load_history(stage1_entry)
    assert len(payload1.records) == 2
    assert "1 条执行错误" in payload1.notice
    assert payload1.records[0].ccd_path == frames_dir / "roi_0.npy"
    assert payload1.records[0].phase is None
    assert payload1.records[0].metrics["exposure_ms"] == 0.08
    assert payload1.records[1].label == "closed_0"
    fields1 = hf.calibration_fields(stage1_entry)
    assert fields1["ROI 尺寸"] == "512×512 px"
    assert fields1["ROI 中心"] == "(1356, 1402) px"
    assert fields1["推算 +1 级"] == "(1370, 1403.33) px"
    assert fields1["曝光"] == "0.08 ms"
    assert fields1["推荐曝光"] == "0.06, 0.08 ms"
    assert fields1["零级位置"] == "(1387, 930.333) px"


def test_calibration_fields_for_old_pkl_with_sibling_record(tmp_path: Path) -> None:
    folder = tmp_path / "legacy_capture"
    folder.mkdir()
    pkl = folder / "capture_records.pkl"
    pkl.write_bytes(b"not a pickle")
    _write_json(folder / "record.json", {
        "verdict": "STAGE01_COMPLETE",
        "stage1a_flat": {
            "zero_xy_ccd": [1373, 929], "converged_exposure_ms": 0.10,
        },
        "stage1b_pupil": {
            "recommended_pupil": {
                "centre_x_slm": 868.0, "centre_y_slm": 598.0,
                "working_gate_radius_px": 420.0, "disc_r80_px": 415.0,
            },
        },
        "stage1c_carrier_roi": {
            "roi_actual_size": [512, 512],
            "roi_actual_center": [1356, 1402],
            "best_carrier": {
                "axis": "y", "sign": 1, "period_px": 16,
                "fx_cyc_per_px": 0.0, "fy_cyc_per_px": 0.0625,
                "first_order_xy_ccd": [1357.0, 1402.0],
            },
            "jacobian": {
                "jacobian_ccd_px_per_cyc_per_slm_px": [
                    [7596.0, -267.0], [279.0, 7546.0],
                ],
            },
            "roi_exposure_ladder": [
                {"exposure_ms": 0.05, "peak": 2000.0, "saturated_px": 0},
            ],
        },
    })

    entries = hf.discover_history(tmp_path)
    assert all(entry.path.suffix.lower() != ".pkl" for entry in entries)
    pkl_entry = ar.ArchiveEntry(
        path=pkl, relative="legacy_capture/capture_records.pkl",
        kind="capture_records", size_bytes=pkl.stat().st_size,
        mtime=pkl.stat().st_mtime,
    )
    fields = hf.calibration_fields(pkl_entry)
    assert fields["零级位置"] == "(1373, 929) px"
    assert fields["光瞳中心"] == "(868, 598) SLM px"
    assert fields["工作门控半径"] == "420 px"
    assert fields["ROI 尺寸"] == "512×512 px"
    assert fields["载波周期"] == "16 px"
    assert fields["载波轴"] == "y"
    assert fields["载波符号"] == "+1"
    assert fields["推荐曝光"] == "0.05 ms"


def test_discover_history_missing_root_and_bad_json(tmp_path: Path) -> None:
    assert hf.discover_history(tmp_path / "missing") == []
    bad = tmp_path / "misc" / "record.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{broken", encoding="utf-8")
    (tmp_path / "ws_opmpc_empty").mkdir()
    bad_jsonl = tmp_path / "misc_jsonl" / "records.jsonl"
    bad_jsonl.parent.mkdir(parents=True)
    bad_jsonl.write_text("{broken\n", encoding="utf-8")
    assert hf.discover_history(tmp_path) == []
    with pytest.raises(ValueError):
        hf.load_history(
            ar.ArchiveEntry(
                path=bad, relative="misc/record.json", kind="other",
                size_bytes=bad.stat().st_size, mtime=bad.stat().st_mtime,
            )
        )
