# -*- coding: utf-8 -*-
"""``scripts/slm/efficiency_match_offaxis_diagnostic_20261127.py`` 的离线测试。

只验证诊断采集端的**门禁与落盘契约**, 不碰任何硬件:
1. 冻结块顺序 (每档 flat_start → derived_shape → flat_end) 与帧/raw 命名对齐;
2. 相位哈希门禁: array-tobytes 与 file-bytes 两种口径命中, 不符即拒绝;
3. prereg 解析: 嵌套 ``derived_phase.sha256`` 与顶层扁平键, 非法值拒绝;
4. ``--out`` 必须全新 (不存在才通过, 检查本身不建目录);
5. release.json 字段齐全与 ``closed_normally`` 语义;
6. 曝光读回一致性容差;
7. journal 行必备字段 (UTC 时间/相位哈希/曝光/帧 id/峰值/饱和计数);
8. plan-only / dry-run 不 import 设备驱动、不建目录, 计划标 ``not_for_efficiency``;
9. 脚本无 BOM, 模块顶层不 import 任何设备驱动;
10. ``--self-test`` 在合成 prereg 上通过 (不依赖真实 prereg 文件)。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from loguru import logger

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/slm/efficiency_match_offaxis_diagnostic_20261127.py"
)

DEVICE_MODULE_PREFIXES = (
    "ao_shaping.drivers.ccd.common",
    "ao_shaping.drivers.slm.santec",
    "ao_shaping.tools.kernels.device_mutex",
    "gxipy",
)


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "efficiency_match_offaxis_diagnostic_20261127_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


diag = _load()


def _device_modules() -> set[str]:
    return {m for m in sys.modules if m.startswith(DEVICE_MODULE_PREFIXES)}


def _write_phase(tmp_path: Path, shape: tuple[int, int] = (3, 4)) -> Path:
    path = tmp_path / "derived_phase.npy"
    phase = np.linspace(0.0, 1.0, shape[0] * shape[1], dtype=np.float32).reshape(shape)
    np.save(path, phase)
    return path


def _write_prereg(
    tmp_path: Path, sha: str, shape: tuple[int, int] | None = (3, 4)
) -> Path:
    payload: dict[str, Any] = {"schema": "synthetic-prereg"}
    node: dict[str, Any] = {"sha256": sha}
    if shape is not None:
        node["panel_shape"] = list(shape)
    payload["derived_phase"] = node
    path = tmp_path / "preregistration.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return path


def _plan_args(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    phase_path = overrides.pop("phase_path", None) or _write_phase(tmp_path)
    phase = np.asarray(np.load(phase_path))
    prereg_path = overrides.pop("prereg_path", None) or _write_prereg(
        tmp_path, diag.digest(phase)
    )
    kwargs: dict[str, Any] = dict(
        phase_path=phase_path,
        prereg_path=prereg_path,
        prereg=diag.load_prereg(prereg_path),
        exposures_ms=[0.04, 0.2],
        frames_per_phase=2,
        settle_s=diag.DEFAULT_SETTLE_S,
        saturation_fraction=diag.DEFAULT_SATURATION_FRACTION,
        out_dir=tmp_path / "out",
        slm_number=1,
        cam_id=0,
    )
    kwargs.update(overrides)
    return kwargs


# --------------------------------------------------------------- 冻结序列


def test_block_order_and_frame_plan() -> None:
    """每档 flat_start → derived_shape → flat_end, 各 frames_per_phase 帧。"""
    assert diag.BLOCK_ORDER == (
        ("flat_start", "flat"),
        ("derived_shape", "shaping"),
        ("flat_end", "flat"),
    )
    frames = diag.build_frame_plan([0.04, 0.2], 2)
    assert [f["role"] for f in frames] == [
        role for role, _ in diag.BLOCK_ORDER for _ in range(2)
    ] * 2
    assert [f["phase_id"] for f in frames] == [
        phase_id for _, phase_id in diag.BLOCK_ORDER for _ in range(2)
    ] * 2
    assert [f["exposure_ms"] for f in frames] == [0.04] * 6 + [0.2] * 6
    assert [f["index"] for f in frames] == list(range(12))
    assert [f["level_index"] for f in frames] == [0] * 6 + [1] * 6


def test_frame_plan_argument_guards() -> None:
    with pytest.raises(ValueError):
        diag.build_frame_plan([0.04], 0)
    with pytest.raises(ValueError):
        diag.build_frame_plan([], 2)


def test_raw_names_are_unique_and_match_journal_field() -> None:
    frames = diag.apply_raw_names(diag.build_frame_plan([0.04, 0.2], 2))
    names = [f["raw_file"] for f in frames]
    assert len(set(names)) == len(names)
    assert all(name.startswith("raw/") and name.endswith(".npy") for name in names)
    for frame in frames:
        expected = f"raw/{diag.raw_filename(frame['index'], frame)}"
        assert frame["raw_file"] == expected
        assert frame["id"] in frame["raw_file"]


def test_exposure_levels_dedupe_and_order() -> None:
    assert diag.exposure_levels(0.04, 0.2) == [0.04, 0.2]
    assert diag.exposure_levels(0.04, None) == [0.04]
    logger.disable(diag.__name__)
    try:
        assert diag.exposure_levels(0.04, 0.04) == [0.04]
    finally:
        logger.enable(diag.__name__)
    assert diag.DEFAULT_EXPOSURE_MS == 0.04
    assert diag.DEFAULT_FRAMES_PER_PHASE == 2
    # Santec SLM 稳定时间 ≤200 ms ⇒ settle 0.2 s; 排队窗口仍是 1800 s。
    assert diag.DEFAULT_SETTLE_S == 0.2
    assert diag.DEFAULT_WAIT_IDLE_S == 1800.0
    assert "Santec SLM 稳定时间" in diag.SETTLE_BASIS


# --------------------------------------------------------------- 哈希门禁


def test_prereg_sha_resolution_paths(tmp_path: Path) -> None:
    sha = "a" * 64
    assert diag.resolve_prereg_phase_sha({"derived_phase": {"sha256": sha}}) == (
        sha,
        "derived_phase.sha256",
    )
    assert diag.resolve_prereg_phase_sha({"derived_phase_sha256": sha.upper()}) == (
        sha,
        "derived_phase_sha256",
    )
    with pytest.raises(ValueError, match="derived_phase"):
        diag.resolve_prereg_phase_sha({"schema": "x"})
    with pytest.raises(ValueError, match="64 位十六进制"):
        diag.resolve_prereg_phase_sha({"derived_phase": {"sha256": "not-a-hash"}})


def test_phase_hash_gate_accepts_both_conventions(tmp_path: Path) -> None:
    phase_path = _write_phase(tmp_path)
    phase = diag.load_phase(phase_path, (3, 4))
    array_sha = diag.digest(phase)
    file_sha = diag.sha256_file(phase_path)
    assert array_sha != file_sha
    assert diag.verify_phase_hash(phase, phase_path, array_sha)["hash_convention"] == (
        "array_tobytes"
    )
    assert diag.verify_phase_hash(phase, phase_path, file_sha)["hash_convention"] == (
        "file_bytes"
    )


def test_phase_hash_gate_rejects_mismatch(tmp_path: Path) -> None:
    phase_path = _write_phase(tmp_path)
    phase = diag.load_phase(phase_path, (3, 4))
    with pytest.raises(ValueError, match="不一致"):
        diag.verify_phase_hash(phase, phase_path, "0" * 64)


def test_phase_shape_gate_reports_both_shapes(tmp_path: Path) -> None:
    phase_path = _write_phase(tmp_path, shape=(5, 6))
    with pytest.raises(ValueError) as excinfo:
        diag.load_phase(phase_path, (3, 4))
    message = str(excinfo.value)
    assert "(5, 6)" in message and "(3, 4)" in message


def test_plan_hash_gate_runs_before_any_device(tmp_path: Path) -> None:
    """计划构建阶段就拒绝错误哈希: 设备模块集合保持不变。"""
    phase_path = _write_phase(tmp_path)
    prereg_path = _write_prereg(tmp_path, "0" * 64)
    before = _device_modules()
    with pytest.raises(ValueError, match="不一致"):
        diag.build_diagnostic_plan(**_plan_args(
            tmp_path, phase_path=phase_path, prereg_path=prereg_path
        ))
    assert _device_modules() == before


# --------------------------------------------------------------- 计划内容


def test_plan_is_diagnostic_only(tmp_path: Path) -> None:
    plan = diag.build_diagnostic_plan(**_plan_args(tmp_path))
    assert plan["schema"] == diag.PLAN_SCHEMA
    assert plan["not_for_efficiency"] is True
    assert plan["n_frames"] == 12
    assert plan["exposure_levels_ms"] == [0.04, 0.2]
    assert plan["block_interpretation"] == "每档: flat_start → derived_shape → flat_end"
    assert plan["settle_s"] == 0.2
    assert "Santec SLM 稳定时间" in plan["settle_basis"]
    assert plan["phase"]["hash_convention"] == "array_tobytes"
    assert plan["phase"]["prereg_pointer"] == "derived_phase.sha256"
    assert diag.plan_has_verdict_keys(plan) == []
    for frame in plan["frames"]:
        for key in ("index", "id", "role", "phase_id", "exposure_ms", "raw_file"):
            assert key in frame


def test_plan_rejects_verdict_like_keys() -> None:
    assert diag.plan_has_verdict_keys({"eta_s": 0.5}) == ["eta_s"]
    assert diag.plan_has_verdict_keys({"nested": [{"verdict": "ok"}]}) == ["verdict"]
    assert diag.plan_has_verdict_keys({"not_for_efficiency": True}) == []


# --------------------------------------------------------------- 落盘门禁


def test_fresh_out_gate_does_not_create(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    diag.ensure_fresh_out(fresh)
    assert not fresh.exists()
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        diag.ensure_fresh_out(existing)


def test_release_fields_and_closed_normally(tmp_path: Path) -> None:
    acquired = diag.utc_now()
    good = diag.build_release(
        slm_flat_gray0="ok",
        slm_closed=True,
        camera_closed=True,
        lock_released=True,
        acquired_at_utc=acquired,
        error=None,
    )
    assert set(good) == set(diag.RELEASE_FIELDS)
    assert good["closed_normally"] is True
    assert good["schema"] == diag.RELEASE_SCHEMA
    bad = diag.build_release(
        slm_flat_gray0="failed: restore",
        slm_closed=True,
        camera_closed=False,
        lock_released=True,
        acquired_at_utc=acquired,
        error="RuntimeError: boom",
    )
    assert bad["closed_normally"] is False
    assert bad["camera_closed"] is False


def test_exposure_consistency_tol(tmp_path: Path) -> None:
    assert diag.check_exposure_consistency(0.04, 0.0404) == pytest.approx(0.0404)
    with pytest.raises(RuntimeError, match="超出容差"):
        diag.check_exposure_consistency(0.04, 0.2)
    with pytest.raises(RuntimeError):
        diag.check_exposure_consistency(0.2, 0.04)


def test_journal_record_required_fields_and_raw_alignment(tmp_path: Path) -> None:
    frames = diag.apply_raw_names(diag.build_frame_plan([0.04], 1))
    record = diag.build_journal_record(
        frame=frames[0],
        phase_hash=diag.digest(np.zeros((3, 4), dtype=np.float32)),
        exposure_readback_ms=0.04,
        settle_s=diag.DEFAULT_SETTLE_S,
        full_scale=4095.0,
        peak_counts=321.0,
        saturated_pixels=0,
        saturation_threshold_counts=3685.5,
        slm_serial="SN",
        slm_write_return=0,
        gray_range=(0, 0),
    )
    for key in (
        "timestamp_utc",
        "phase_hash",
        "exposure_ms",
        "id",
        "peak_counts",
        "saturated_pixels",
        "raw_file",
        "not_for_efficiency",
    ):
        assert key in record
    assert record["raw_file"] == frames[0]["raw_file"]
    assert record["not_for_efficiency"] is True
    out_dir = tmp_path / "out"
    (out_dir / "raw").mkdir(parents=True)
    (out_dir / record["raw_file"]).write_bytes(b"")
    assert (out_dir / record["raw_file"]).is_file()


# --------------------------------------------------------------- 设备纪律


def test_module_import_did_not_load_device_drivers() -> None:
    # 普查必须在干净子进程: 本 pytest 会话里 test_device_lock_callers /
    # test_diagnose_light_level (字典序在前) 已按路径加载会 import 驱动的脚本,
    # 读宿主 sys.modules 量到的是别人家的模块, 不是本脚本的纯度 (CI 实测假红)。
    leaked = [
        m for m in diag._import_census_in_clean_process()
        if m.startswith(DEVICE_MODULE_PREFIXES)
    ]
    assert leaked == []


def test_source_has_no_bom_and_no_top_level_device_imports() -> None:
    raw = SCRIPT.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    banned = (
        "from ao_shaping.drivers.slm.santec import",
        "from ao_shaping.drivers.ccd.common import",
        "from ao_shaping.tools.kernels.device_mutex import",
    )
    top_level = [line for line in text.splitlines() if line.startswith(banned)]
    assert top_level == []


def test_dry_run_does_not_touch_devices_or_create_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    phase_path = _write_phase(tmp_path)
    prereg_path = _write_prereg(tmp_path, diag.digest(np.asarray(np.load(phase_path))))
    candidate = tmp_path / "dry_out"
    before = _device_modules()
    code = diag.main(
        [
            "--phase",
            str(phase_path),
            "--prereg",
            str(prereg_path),
            "--out",
            str(candidate),
            "--dry-run-plan",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert not candidate.exists()
    assert _device_modules() == before
    payload = json.loads(captured.out)
    assert payload["not_for_efficiency"] is True
    assert payload["n_frames"] == 6
    assert diag.plan_has_verdict_keys(payload) == []


def test_cli_rejects_hash_mismatch_before_devices(tmp_path: Path) -> None:
    phase_path = _write_phase(tmp_path)
    prereg_path = _write_prereg(tmp_path, "0" * 64)
    before = _device_modules()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = diag.main(
            [
                "--phase",
                str(phase_path),
                "--prereg",
                str(prereg_path),
                "--out",
                str(tmp_path / "never"),
                "--dry-run-plan",
            ]
        )
    assert code == 2
    assert not (tmp_path / "never").exists()
    assert _device_modules() == before


def test_cli_requires_phase_and_prereg(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        diag.main(["--out", str(tmp_path / "x")])
    assert excinfo.value.code == 2


def test_cli_rejects_existing_out(tmp_path: Path) -> None:
    phase_path = _write_phase(tmp_path)
    prereg_path = _write_prereg(tmp_path, diag.digest(np.asarray(np.load(phase_path))))
    existing = tmp_path / "existing"
    existing.mkdir()
    code = diag.main(
        [
            "--phase",
            str(phase_path),
            "--prereg",
            str(prereg_path),
            "--out",
            str(existing),
            "--dry-run-plan",
        ]
    )
    assert code == 2


def test_self_test_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert diag.run_self_test() == 0
    out = capsys.readouterr().out
    assert "[self-test]" in out
    assert out.count("PASS") >= 10