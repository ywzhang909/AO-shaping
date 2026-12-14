# -*- coding: utf-8 -*-
"""离线双权重闭环脚本 (S0→S4) 的单元/机制测试。

覆盖:
* S0 G1/G2 门禁: offline 运行、live 无 G1/G2 拒绝、数据集缺失 fail-closed。
* ``_require_physical_checkpoint`` 接受物理 checkpoint、拒绝经验响应矩阵。
* ``save_latest_model`` 无序列号时返回 None (不写共享权重目录)。
* S1 A 权重模型步: 真实物理 checkpoint 上跑出有限相位与 CV。
* ``--dry-run`` 端到端在 B 之前停止, 不产生重拟合目录。

真实数据不可用时相关用例 skip (CI 无 data/ 时仍能收集)。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm import dual_weight_loop_20261214 as loop

DATASET = loop.DEFAULT_DATASET
CHECKPOINT = loop.DEFAULT_CHECKPOINT
_HAS_DATA = DATASET.is_dir() and (DATASET / "manifest.json").is_file() \
    and (CHECKPOINT / "frozen_parameters.json").is_file()


# --------------------------------------------------------------------------- #
# S0 预检 / 门禁
# --------------------------------------------------------------------------- #
def test_preflight_missing_manifest_fails_closed(tmp_path: Path) -> None:
    empty = tmp_path / "empty_dataset"
    empty.mkdir()
    pf = loop.stage_0_preflight(
        dataset=empty,
        checkpoint=CHECKPOINT,
        mode="offline",
        pupil_radius_px=None,
        pupil_center_x=None,
        pupil_center_y=None,
        optical_path_record=None,
    )
    assert pf["dataset_ok"] is False
    assert pf["live_allowed"] is False
    assert pf["device_touched"] is False


def test_run_loop_failed_preflight_when_dataset_missing(tmp_path: Path) -> None:
    opt = loop.LoopOptions(
        dataset=tmp_path / "nope",
        checkpoint=CHECKPOINT,
        out=tmp_path / "out",
        mode="offline",
    )
    result = loop.run_loop(opt)
    assert result["status"] == "failed-preflight"
    assert result["stages"] == {}
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["device_touched"] is False


@pytest.mark.skipif(not _HAS_DATA, reason="需要离线回放数据集与物理 checkpoint")
def test_preflight_offline_ok_but_live_blocked_without_g1_g2() -> None:
    pf = loop.stage_0_preflight(
        dataset=DATASET,
        checkpoint=CHECKPOINT,
        mode="offline",
        pupil_radius_px=None,
        pupil_center_x=None,
        pupil_center_y=None,
        optical_path_record=None,
    )
    assert pf["dataset_ok"] is True
    assert pf["checkpoint_ok"] is True
    # G2 未配置、G1 无证据 → live 不允许, 但 offline 照常
    assert pf["g2_configured"] is False
    assert pf["g1_released"] is None
    assert pf["live_allowed"] is False
    assert any("G2" in b for b in pf["live_blockers"])
    assert any("G1" in b for b in pf["live_blockers"])


@pytest.mark.skipif(not _HAS_DATA, reason="需要离线回放数据集与物理 checkpoint")
def test_run_loop_live_refuses_without_g1_g2(tmp_path: Path) -> None:
    opt = loop.LoopOptions(
        dataset=DATASET,
        checkpoint=CHECKPOINT,
        out=tmp_path / "out_live",
        mode="live",
    )
    result = loop.run_loop(opt)
    assert result["status"] == "refused-live-gate"
    assert result["stages"] == {}
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["device_touched"] is False
    assert report["live_blockers"]


def test_preflight_live_allowed_with_g1_g2(tmp_path: Path) -> None:
    rec = tmp_path / "optical_path_record.json"
    rec.write_text(json.dumps({
        "schema": "ao-optical-path-record/v1",
        "occupancy": {"device_busy": False, "slm_busy": False},
    }), encoding="utf-8")
    pf = loop.stage_0_preflight(
        dataset=DATASET,
        checkpoint=CHECKPOINT,
        mode="live",
        pupil_radius_px=262.0,
        pupil_center_x=1050.0,
        pupil_center_y=712.5,
        optical_path_record=rec,
    )
    if _HAS_DATA:
        assert pf["dataset_ok"] is True and pf["checkpoint_ok"] is True
        assert pf["g1_released"] is True
        assert pf["g2_configured"] is True
        assert pf["live_allowed"] is True


def test_preflight_g1_busy_blocks_live(tmp_path: Path) -> None:
    rec = tmp_path / "occ_busy.json"
    rec.write_text(json.dumps({"occupancy": {"device_busy": True}}), encoding="utf-8")
    pf = loop.stage_0_preflight(
        dataset=DATASET, checkpoint=CHECKPOINT, mode="live",
        pupil_radius_px=262.0, pupil_center_x=1050.0, pupil_center_y=712.5,
        optical_path_record=rec,
    )
    assert pf["g1_released"] is False
    assert pf["live_allowed"] is False


# --------------------------------------------------------------------------- #
# checkpoint 门禁 / latest 保存
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _HAS_DATA, reason="需要物理 checkpoint")
def test_require_physical_checkpoint_accepts_real_fit_dir() -> None:
    assert loop._fit._require_physical_checkpoint(CHECKPOINT) == CHECKPOINT


def test_require_physical_checkpoint_rejects_empirical(tmp_path: Path) -> None:
    fake = tmp_path / "empirical.npz"
    fake.write_bytes(b"not-a-checkpoint")
    with pytest.raises(ValueError):
        loop._fit._require_physical_checkpoint(fake)


def test_save_latest_model_none_without_serial(tmp_path: Path) -> None:
    ckpt = tmp_path / "fit"
    ckpt.mkdir()
    (ckpt / "frozen_parameters.json").write_text("{}", encoding="utf-8")
    assert loop.save_latest_model(ckpt, None) is None


# --------------------------------------------------------------------------- #
# S1 权重 / dry-run
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _HAS_DATA, reason="需要物理 checkpoint")
def test_stage_1_a_optimize_runs() -> None:
    grid = json.loads(
        (CHECKPOINT / "frozen_parameters.json").read_text(encoding="utf-8"))
    res = loop.stage_1_a_optimize(
        checkpoint=CHECKPOINT,
        camera_centre=loop.DEFAULT_CENTRE,
        side=loop.DEFAULT_SIDE,
        shape="square",
        half_span_px=loop.DEFAULT_HALF_SPAN,
        step_px=loop.DEFAULT_STEP,
        a_steps=1,
        a_lr=0.02,
        a_cap=0.1,
        exposure_ms=0.2,
    )
    phase = res["phase"]
    assert phase.ndim == 2
    assert phase.shape[0] == phase.shape[1]
    assert int(phase.shape[0]) == int(grid["grid_size"])
    assert np.all(np.isfinite(phase))
    assert np.isfinite(res["a_cv_model"])
    assert res["predicted"].ndim == 2


@pytest.mark.skipif(not _HAS_DATA, reason="需要离线回放数据集与物理 checkpoint")
def test_dry_run_stops_before_b(tmp_path: Path) -> None:
    out = tmp_path / "out"
    opt = loop.LoopOptions(
        dataset=DATASET,
        checkpoint=CHECKPOINT,
        out=out,
        mode="offline",
        a_steps=1,
        a_backfill_steps=0,
        dry_run=True,
    )
    result = loop.run_loop(opt)
    assert result["status"] == "dry-run-stopped-before-B"
    assert "S1_a_optimize" in result["stages"]
    assert "S2_replay_capture" in result["stages"]
    assert "S3_b_refit" not in result["stages"]
    # 回放目录存在, 重拟合目录未产生
    assert (out / "replay_capture" / "manifest.json").is_file()
    assert (out / "replay_capture" / "replay_provenance.json").is_file()
    assert not (out / "fit_b_refit").exists()
    prov = json.loads(
        (out / "replay_capture" / "replay_provenance.json").read_text(encoding="utf-8"))
    assert prov["mode"] == "replay-offline"
    assert prov["device_touched"] is False


@pytest.mark.skipif(not _HAS_DATA, reason="需要离线回放数据集与物理 checkpoint")
def test_full_loop_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "out_full"
    opt = loop.LoopOptions(
        dataset=DATASET,
        checkpoint=CHECKPOINT,
        out=out,
        mode="offline",
        a_steps=1,
        a_backfill_steps=1,
        b_iterations=3,
        b_patience=2,
        publish_latest=False,
    )
    result = loop.run_loop(opt)
    assert result["status"] == "complete"
    stages = result["stages"]
    assert stages["S3_b_refit"]["frozen_written"] is True
    verdict = stages["S4_verdict"]
    assert verdict["device_touched"] is False
    assert np.isfinite(verdict["a_cv_model"])
    assert "b_refit" in verdict
    # 默认不写共享权重目录
    assert stages["S3_b_refit"]["published_latest"] is None
