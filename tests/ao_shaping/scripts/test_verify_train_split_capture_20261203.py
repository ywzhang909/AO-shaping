# -*- coding: utf-8 -*-
"""离线门禁：train 划分采集索引核对脚本（只读，不触设备）。

覆盖:
- 用 ``tmp_path`` 造迷你批次：2 模 × 2 repeat × ABBA 4 块 = 16 train 行
  （ABBA 块是 ``+ - - +``，每个 repeat×mode 占 4 行；按 ± 各两次计），
  加 2 行 calibration；断言合法批次全部 PASS（相机子项用假枚举注入）；
- 缺 ``.capture_done``、manifest 行数不符、``cam_id`` 不符、npz 缺失、
  config 脚本 hash 不符时，各自对应项 FAIL、退出码为 1；
- 脚本 hash 项用当前真实管线文件 ``CAPTURE_PIPELINE`` 的 SHA256 计算，
  测试不硬编码 hash；
- 相机索引子项：SDK 不可用 → SKIP 而非崩溃；假枚举的索引顺序不符 → FAIL；
  ``--skip-camera-index`` 路径 → SKIP。全程不 import 真 SDK、不 open 相机。

不打开真实设备、不加设备锁、不写仓库内文件（临时目录由 pytest 管理）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

VERIFY = pytest.importorskip("scripts.slm.verify_train_split_capture_20261203")

SIGN_PATTERN = (1, -1, -1, 1)
FRAMES = 5
MODES = (5, 6)
REPEATS = 2
AMP_RAD = 0.10
CALIBRATION_LABELS = ("reference_start", "reference_end")


class _FakeDiscovery:
    """假的 ``enumerate_devices()`` 返回值（只读数据，不触 SDK）。"""

    def __init__(
        self,
        *,
        sdk_ready: bool = True,
        online: bool = True,
        serials: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        self.sdk_ready = sdk_ready
        self.online = online
        self.devices = [] if serials is None else [{"sn": sn} for sn in serials]
        self.count = len(self.devices)
        self.error = error


def _train_labels() -> list[str]:
    labels: list[str] = []
    for repeat in range(1, REPEATS + 1):
        for mode in MODES:
            for sign in SIGN_PATTERN:
                labels.append(f"p{repeat:02d}_Z{mode}_{'+' if sign > 0 else '-'}{AMP_RAD:.2f}")
    return labels


def _build_batch(root: Path, *, wrong_script_hash: bool = False) -> dict[str, Any]:
    """再造一个结构完整的迷你批次，返回关键路径与 manifest/plan。"""
    data_dir = root / "batch"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_labels = _train_labels()
    rows: list[dict[str, Any]] = []
    for index, label in enumerate(train_labels):
        rows.append(
            {
                "file": f"sample_{index:04d}.npz",
                "label": label,
                "split": "train",
                "exposure_ms": 0.05,
                "frames": [{"exposure_ms": 0.05} for _ in range(FRAMES)],
            }
        )
    for offset, label in enumerate(CALIBRATION_LABELS):
        index = len(train_labels) + offset
        rows.append(
            {
                "file": f"sample_{index:04d}.npz",
                "label": label,
                "split": "calibration",
                "exposure_ms": 0.05,
                "frames": [{"exposure_ms": 0.05} for _ in range(FRAMES)],
            }
        )

    for row in rows:
        np.savez(
            data_dir / row["file"],
            raw_frames=np.zeros((FRAMES, 32, 32), dtype=np.uint16),
            frame=np.zeros((32, 32), dtype=np.float32),
        )

    plan = {
        "schema": "single_mode_abba_capture_20261130/1",
        "split": "train",
        "modes": list(MODES),
        "repeats": REPEATS,
        "sign_pattern": list(SIGN_PATTERN),
        "n_probes": len(train_labels),
        "amp_rad": AMP_RAD,
        "frames": FRAMES,
        "calibration_labels": list(CALIBRATION_LABELS),
        "plan": [
            {
                "label": label,
                "split": "train",
                "mode": int(label.split("_")[1][1:]),
                "amp_rad": AMP_RAD if label.split("_")[-1].startswith("+") else -AMP_RAD,
            }
            for label in train_labels
        ],
    }

    pipeline_hash = VERIFY.sha256_file(VERIFY.CAPTURE_PIPELINE)
    config = {
        "out": str(data_dir),
        "cam_id": 1,
        "split": "train",
        "slm_number": 1,
        "frames": FRAMES,
        "script_sha256": "0" * 64 if wrong_script_hash else pipeline_hash,
    }
    capture_done = {
        "early_stopped": False,
        "probes": len(rows),
    }

    (data_dir / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "probe_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / ".capture_done").write_text(
        json.dumps(capture_done, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "data_dir": data_dir,
        "manifest": rows,
        "plan": plan,
        "config": config,
    }


def _verdicts(report: dict[str, Any]) -> dict[str, str]:
    return {check["id"]: check["verdict"] for check in report["checks"]}


def _good_camera_probe() -> _FakeDiscovery:
    return _FakeDiscovery(
        serials=[VERIFY.EXPECT_INDEX_0_SN, VERIFY.EXPECT_INDEX_1_SN]
    )


def test_valid_batch_all_pass(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert report["exit_code"] == 0
    assert all(verdict == VERIFY.PASS for verdict in verdicts.values()), verdicts
    assert report["summary"]["train_rows"] == 16
    assert report["summary"]["calibration_rows"] == 2
    assert report["summary"]["npz_count"] == 18
    assert report["refit_pointer"]["train_row_count"] == 16
    # mode × repeat × sign 矩阵：每个单元 2 次（ABBA 回文每个符号出现 2 次）。
    matrix = report["summary"]["mode_repeat_sign_matrix"]
    assert matrix["Z5"]["p01"] == {"+": 2, "-": 2}
    assert matrix["Z6"]["p02"] == {"+": 2, "-": 2}


def test_missing_capture_done_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    (batch["data_dir"] / ".capture_done").unlink()
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["capture_done"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_manifest_row_count_mismatch_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    manifest_path = batch["data_dir"] / "manifest.json"
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    # 同时移除末行与其 npz，隔离出「行数不符」这一项。
    removed = rows.pop()
    (batch["data_dir"] / removed["file"]).unlink()
    manifest_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["manifest_rows"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_split_falls_back_to_probe_plan(tmp_path: Path) -> None:
    """真实 config.json 不写 split；缺 split 时应从 probe_plan.json 取证并 PASS。"""
    batch = _build_batch(tmp_path)
    config_path = batch["data_dir"] / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("split")
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    identity = next(check for check in report["checks"] if check["id"] == "config_identity")
    assert identity["verdict"] == VERIFY.PASS
    assert identity["evidence"]["split_source"] == "probe_plan.json"
    assert report["exit_code"] == 0


def test_early_stopped_true_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    marker = batch["data_dir"] / ".capture_done"
    marker.write_text(
        json.dumps({"early_stopped": True, "probes": 18}), encoding="utf-8"
    )
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["capture_done"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_config_cam_id_mismatch_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    config_path = batch["data_dir"] / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["cam_id"] = 0
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["config_identity"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_missing_npz_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    (batch["data_dir"] / "sample_0003.npz").unlink()
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["npz_integrity"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_script_hash_mismatch_fails(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path, wrong_script_hash=True)
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    verdicts = _verdicts(report)
    assert verdicts["script_hash"] == VERIFY.FAIL
    assert report["exit_code"] == 1


def test_script_hash_uses_real_pipeline_file(tmp_path: Path) -> None:
    """合法批次里 config 记录的就是当前管线文件真实 SHA256，核对应 PASS。"""
    batch = _build_batch(tmp_path)
    assert batch["config"]["script_sha256"] == VERIFY.sha256_file(VERIFY.CAPTURE_PIPELINE)
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=_good_camera_probe)
    script_hash = next(
        check for check in report["checks"] if check["id"] == "script_hash"
    )
    assert script_hash["verdict"] == VERIFY.PASS
    assert "pipeline_worktree" in script_hash["evidence"]["matched"]


def test_camera_sdk_unavailable_skips_without_crash(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    report = VERIFY.verify_batch(
        batch["data_dir"],
        camera_probe=lambda: _FakeDiscovery(sdk_ready=False, online=False),
    )
    verdicts = _verdicts(report)
    assert verdicts["camera_index"] == VERIFY.SKIP
    assert report["exit_code"] == 0


def test_camera_index_order_reported(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    swapped = _FakeDiscovery(
        serials=[VERIFY.EXPECT_INDEX_1_SN, VERIFY.EXPECT_INDEX_0_SN]
    )
    report = VERIFY.verify_batch(batch["data_dir"], camera_probe=lambda: swapped)
    verdicts = _verdicts(report)
    assert verdicts["camera_index"] == VERIFY.FAIL
    camera = next(check for check in report["checks"] if check["id"] == "camera_index")
    assert camera["evidence"]["device_count"] == 2
    assert camera["evidence"]["index_0_matches"] is False
    assert camera["evidence"]["index_1_matches"] is False
    assert report["exit_code"] == 1


def test_skip_camera_index_flag_marks_skip(tmp_path: Path) -> None:
    batch = _build_batch(tmp_path)
    report = VERIFY.verify_batch(
        batch["data_dir"],
        skip_camera_index=True,
        camera_probe=lambda: _FakeDiscovery(serials=["should-not-be-called"]),
    )
    verdicts = _verdicts(report)
    assert verdicts["camera_index"] == VERIFY.SKIP
    camera = next(check for check in report["checks"] if check["id"] == "camera_index")
    assert camera["evidence"]["only_enumerate_not_open"] is True
    assert report["exit_code"] == 0
