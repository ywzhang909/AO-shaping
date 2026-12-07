"""离线自检: flip_gray_sweep_20261202 的灰度差扫描 (无硬件/SDK).

覆盖 (对应任务书第 4 点):
* 方向判定 (up/down) 与 Δgray 计算;
* gray 对解析 / 边界 (0..1022, 避开 1023/1024 回绕);
* t_settle 小于单帧间隔时的上界标记 (upper_bound_only, 不报精确时间);
* 汇总表列齐全 (CSV 表头 == CSV_COLUMNS) 且每条记录带 fps_measured 与帧间隔;
* 不注入工厂时不会触发设备 (plan-only 模式不调用 run_speed_measurement);
* 注入 FakeSLM/FakeCamera + lock_factory 时正确拿/放台面锁 (复用 lock 注入逻辑).
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ao_shaping.tools.slm.phase_speed.__main__ import SpeedConfig
from scripts.slm import flip_gray_sweep_20261202 as sweep


# ── 测试替身 (参照 test_phase_speed.py 的 FakeSLM / FakeCamera) ─────────────


class FakeSLM:
    """鸭子类型 SLM: 记录写入图案与槽位, 不接硬件."""

    def __init__(self) -> None:
        self.Panel_Res = (8, 12)  # (w, h)
        self.displayed_slot = 3
        self.writes: list[tuple[np.ndarray, int, float]] = []

    def __enter__(self) -> "FakeSLM":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def get_displayed_memory_number(self) -> int:
        return self.displayed_slot

    def display_data(
        self,
        pattern: np.ndarray,
        memory_number: int,
        wait_time_s: float = 0.0,
    ) -> None:
        self.displayed_slot = memory_number
        self.writes.append((pattern.copy(), memory_number, wait_time_s))


class FakeCamera:
    """鸭子类型相机: 预置帧序列, 逐帧返回, 记录采集参数."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.index = 0
        self.calls: list[tuple[int, bool]] = []

    def __enter__(self) -> "FakeCamera":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        self.calls.append((n_sample, skip_first))
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame

    def get_exposure_time_ms(self) -> float:
        return 0.5

    def effective_full_scale(self, img: np.ndarray) -> float:
        return 255.0


class _RecordingLock:
    """记录 acquire/release 的假台面锁."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.path = Path("fake-bench.lock")

    def acquire(self, timeout: float = 0.0, **_kwargs: Any) -> bool:
        self.events.append(f"acquire(timeout={timeout})")
        return True

    def release(self) -> None:
        self.events.append("release")

    def holder(self) -> str:
        return "none"


def _step_frames(
    delay: int,
    *,
    n_baseline: int = 3,
    n_steps: int = 8,
    before: float = 2.0,
    after: float = 102.0,
) -> list[np.ndarray]:
    """基线亮度 ~before, 第 ``delay`` 个阶跃帧起跳到 ~after, 0 级固定在 (5, 9)."""
    frames: list[np.ndarray] = []
    for i in range(n_baseline + n_steps):
        step_idx = i - n_baseline
        peak = before if step_idx < delay else after
        frame = np.full((12, 16), 2.0)
        frame[5, 9] = peak
        frames.append(frame)
    return frames


def _make_config(tmp_path: Path, **overrides: Any) -> SpeedConfig:
    values: dict[str, Any] = dict(
        out_dir=tmp_path,
        slm_number=1,
        wavelength_nm=1064,
        cam_type="daheng",
        cam_id=0,
        exposure_ms=0.5,
        gray_a=0,
        gray_b=1,
        n_frames=8,
        settle_s=0.0,
        pattern="blaze",
        period_px=16.0,
        save_frames=False,
        tag="phase_speed",
        baseline_window=3,
        settle_window=3,
        settle_fraction=0.1,
        response_fraction=0.9,
    )
    values.update(overrides)
    return SpeedConfig(**values)


def _camera_factory():
    """按 (gray_a, gray_b) 决定阶跃延迟: (0,256) 立即到位, 其余延迟 3 帧."""

    def make(config: SpeedConfig) -> FakeCamera:
        delay = 0 if (config.gray_a, config.gray_b) == (0, 256) else 3
        return FakeCamera(_step_frames(delay))

    return make


def _slm_factory():
    return lambda _config: FakeSLM()


# ── 方向 / Δgray 判定 ──────────────────────────────────────────────────────


def test_flip_pair_direction_and_delta() -> None:
    up = sweep.FlipPair(gray_a=0, gray_b=16)
    down = sweep.FlipPair(gray_a=16, gray_b=0)

    assert up.direction == "up"
    assert up.delta_gray == 16
    assert down.direction == "down"
    assert down.delta_gray == 16


def test_flip_pair_rejects_no_transition() -> None:
    with pytest.raises(ValueError):
        sweep.FlipPair(gray_a=64, gray_b=64)


def test_flip_pair_rejects_wraparound_gray() -> None:
    with pytest.raises(ValueError):
        sweep.FlipPair(gray_a=0, gray_b=1023)  # 1023 会被 build_pattern clip
    with pytest.raises(ValueError):
        sweep.FlipPair(gray_a=1024, gray_b=0)  # 1024 回绕成 0
    with pytest.raises(ValueError):
        sweep.FlipPair(gray_a=-1, gray_b=16)


def test_parse_gray_pairs() -> None:
    pairs = sweep.parse_gray_pairs("0:16,16:0,510:1022")
    assert [(p.gray_a, p.gray_b) for p in pairs] == [(0, 16), (16, 0), (510, 1022)]
    assert [p.direction for p in pairs] == ["up", "down", "up"]


def test_parse_gray_pairs_rejects_bad_token() -> None:
    with pytest.raises(ValueError):
        sweep.parse_gray_pairs("0,16")  # 缺少 ':'
    with pytest.raises(ValueError):
        sweep.parse_gray_pairs("0:1024")


def test_build_pairs_cover_both_directions_and_deltas() -> None:
    pairs = sweep.build_pairs(deltas=(16, 64), anchors=(0,))
    assert len(pairs) == 4
    assert [p.delta_gray for p in pairs] == [16, 16, 64, 64]
    assert [p.direction for p in pairs] == ["up", "down", "up", "down"]


def test_build_pairs_skips_overflow_and_dedupes() -> None:
    # 锚 510 + Δ512 → 终点 1022 (合法); 锚 512 + Δ512 → 终点 1024 (越界被跳过).
    pairs = sweep.build_pairs(deltas=(512,), anchors=(510,))
    assert [(p.gray_a, p.gray_b) for p in pairs] == [(510, 1022), (1022, 510)]
    with pytest.raises(ValueError):
        sweep.build_pairs(deltas=(512,), anchors=(512,))


def test_default_out_dir_is_derived_debug_dir() -> None:
    assert sweep.DEFAULT_OUT_DIR == Path("data/debug/flip_gray_sweep_20261202")


# ── 上界标记 (t_settle 小于单帧间隔) ──────────────────────────────────────


def test_settle_status_upper_bound_only() -> None:
    status = sweep.settle_status(
        t_response_ms=5.0, t_settle_ms=0.0, median_interval_ms=4.0
    )
    assert status == sweep.STATUS_UPPER_BOUND


def test_settle_status_measured_when_at_or_above_interval() -> None:
    status = sweep.settle_status(
        t_response_ms=5.0, t_settle_ms=8.0, median_interval_ms=4.0
    )
    assert status == sweep.STATUS_MEASURED


def test_settle_status_not_settled_and_no_transition() -> None:
    assert (
        sweep.settle_status(t_response_ms=5.0, t_settle_ms=None, median_interval_ms=4.0)
        == sweep.STATUS_NOT_SETTLED
    )
    assert (
        sweep.settle_status(
            t_response_ms=None, t_settle_ms=None, median_interval_ms=None
        )
        == sweep.STATUS_NO_TRANSITION
    )


def test_settle_status_unknown_interval_falls_back_to_measured() -> None:
    # 无帧间隔时无法判定上界 → 保守报 measured (由 caveat 说明).
    status = sweep.settle_status(
        t_response_ms=5.0, t_settle_ms=0.0, median_interval_ms=None
    )
    assert status == sweep.STATUS_MEASURED


# ── 汇总表列齐全 + 每行带 fps / 帧间隔 ────────────────────────────────────


def _run_two_pairs(tmp_path: Path) -> list[sweep.FlipRecord]:
    pairs = [sweep.FlipPair(0, 256), sweep.FlipPair(256, 0)]
    config = _make_config(tmp_path)
    return sweep.run_sweep(
        pairs,
        config,
        tmp_path,
        slm_factory=_slm_factory(),
        camera_factory=_camera_factory(),
        lock_factory=lambda: _RecordingLock(),
    )


def test_summary_csv_columns_complete_and_rows_have_fps(tmp_path: Path) -> None:
    records = _run_two_pairs(tmp_path)
    assert len(records) == 2
    csv_path, _json_path = sweep.write_summary(records, tmp_path)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == list(sweep.CSV_COLUMNS)
    assert len(rows) == 2

    for row in rows:
        # 任务书: 每条记录必须写入 fps_measured 与帧间隔.
        assert float(row["fps_measured"]) > 0.0
        assert float(row["median_frame_interval_ms"]) > 0.0
        assert row["direction"] in ("up", "down")
        assert int(row["delta_gray"]) == 256


def test_upper_bound_record_does_not_report_precise_time(tmp_path: Path) -> None:
    records = _run_two_pairs(tmp_path)
    by_pair = {(r.gray_a, r.gray_b): r for r in records}

    up = by_pair[(0, 256)]
    assert up.status == sweep.STATUS_UPPER_BOUND
    assert up.t_settle_ms is None  # 不报精确时间
    assert up.t_settle_upper_bound_ms is not None  # 只报上界
    assert up.t_settle_upper_bound_ms < up.median_frame_interval_ms

    down = by_pair[(256, 0)]
    assert down.status == sweep.STATUS_MEASURED
    assert down.t_settle_ms is not None


def test_summary_json_matches_csv(tmp_path: Path) -> None:
    records = _run_two_pairs(tmp_path)
    _csv_path, json_path = sweep.write_summary(records, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["csv_columns"] == list(sweep.CSV_COLUMNS)
    assert len(payload["records"]) == 2
    assert payload["records"][0]["gray_a"] == 0
    assert payload["records"][0]["gray_b"] == 256


# ── 不注入工厂时不会触发设备 (plan-only) ─────────────────────────────────


def test_main_plan_only_touches_no_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan-only 不调用 run_speed_measurement, 只写 plan.json."""
    called: list[bool] = []

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        called.append(True)
        raise AssertionError("plan-only 不应触发设备")

    monkeypatch.setattr(sweep, "run_speed_measurement", _boom)
    rc = sweep.main(["--out-dir", str(tmp_path), "--deltas", "16", "--anchors", "0"])
    assert rc == 0
    assert called == []
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["execute"] is False
    assert plan["n_pairs"] == 2
    assert plan["gray_pairs"][0] == {
        "seq": 1,
        "gray_a": 0,
        "gray_b": 16,
        "delta_gray": 16,
        "direction": "up",
        "run_dir": str(tmp_path / "01_up_a0_b16"),
    }


# ── 台面锁注入复用 ────────────────────────────────────────────────────────


def test_run_sweep_acquires_and_releases_lock_per_pair(tmp_path: Path) -> None:
    lock = _RecordingLock()
    pairs = [sweep.FlipPair(0, 16), sweep.FlipPair(16, 0)]
    config = _make_config(tmp_path)
    records = sweep.run_sweep(
        pairs,
        config,
        tmp_path,
        slm_factory=_slm_factory(),
        camera_factory=_camera_factory(),
        lock_factory=lambda: lock,
    )
    assert len(records) == 2
    # 每对一次 acquire + 一次 release (复用 measure 的 lock 注入逻辑).
    assert lock.events.count("acquire(timeout=1800.0)") == 2
    assert lock.events.count("release") == 2


# ── 重复采集与一致性 ────────────────────────────────────────────────────────


def test_run_sweep_repeat_creates_separate_dirs_and_records(tmp_path: Path) -> None:
    records = sweep.run_sweep(
        [sweep.FlipPair(0, 256)],
        _make_config(tmp_path),
        tmp_path,
        repeat=3,
        slm_factory=_slm_factory(),
        camera_factory=_camera_factory(),
        lock_factory=lambda: _RecordingLock(),
    )
    assert len(records) == 3
    assert [record.repeat for record in records] == [1, 2, 3]
    assert records[0].run_dir == str(tmp_path / "01_up_a0_b256" / "r01")
    assert records[1].run_dir == str(tmp_path / "01_up_a0_b256" / "r02")
    assert records[2].run_dir == str(tmp_path / "01_up_a0_b256" / "r03")
    for ri, record in enumerate(records, start=1):
        assert (
            Path(record.run_dir) / f"flip_up_0_256_r{ri:02d}_result.json"
        ).exists()
    assert (
        tmp_path / "01_up_a0_b256" / "r02" / "flip_up_0_256_r02_result.json"
    ).exists()


def test_run_sweep_repeat_rejects_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repeat"):
        sweep.run_sweep([sweep.FlipPair(0, 16)], _make_config(tmp_path), tmp_path, repeat=0)


def test_repeat_consistency_flags_inconsistent_metric() -> None:
    base = sweep.FlipRecord(
        seq=1,
        gray_a=0,
        gray_b=256,
        delta_gray=256,
        direction="up",
        status=sweep.STATUS_MEASURED,
        t_response_ms=10.0,
        t_settle_ms=20.0,
        t_settle_dwell_ms=None,
        t_settle_slope_ms=None,
        t_settle_upper_bound_ms=None,
        frames_to_settle=2,
        fps_measured=100.0,
        fps_requested=200.0,
        median_frame_interval_ms=10.0,
        n_frames=8,
        exposure_ms=0.5,
        pattern="blaze",
        saturated_frame_count=0,
        run_dir="run",
    )
    records = [
        replace(base, repeat=1, t_response_ms=10.0, t_settle_ms=20.0),
        replace(base, repeat=2, t_response_ms=10.5, t_settle_ms=20.5),
        replace(base, repeat=3, t_response_ms=18.0, t_settle_ms=20.6),
    ]
    entries = sweep.repeat_consistency(records)
    assert len(entries) == 1
    assert entries[0]["n_repeats"] == 3
    # 10/10.5/18 的中位数 10, 18 偏 80% ⇒ inconsistent; settle 偏 3% ⇒ consistent.
    assert entries[0]["t_response_ms"]["verdict"] == "inconsistent"
    assert entries[0]["t_settle_ms"]["verdict"] == "consistent"


def test_repeat_consistency_includes_dwell_metric() -> None:
    """t_settle_dwell_ms 必须进一致性汇总 (升级判据依赖它)."""
    base = sweep.FlipRecord(
        seq=1,
        gray_a=0,
        gray_b=512,
        delta_gray=512,
        direction="up",
        status=sweep.STATUS_MEASURED,
        t_response_ms=10.0,
        t_settle_ms=20.0,
        t_settle_dwell_ms=181.0,
        t_settle_slope_ms=None,
        t_settle_upper_bound_ms=None,
        frames_to_settle=2,
        fps_measured=100.0,
        fps_requested=200.0,
        median_frame_interval_ms=10.0,
        n_frames=8,
        exposure_ms=0.5,
        pattern="blaze",
        saturated_frame_count=0,
        run_dir="run",
    )
    records = [
        replace(base, repeat=1, t_settle_dwell_ms=181.0),
        replace(base, repeat=2, t_settle_dwell_ms=185.0),
        replace(base, repeat=3, t_settle_dwell_ms=269.0),
    ]
    entry = sweep.repeat_consistency(records)[0]
    stat = entry["t_settle_dwell_ms"]
    assert stat["n"] == 3
    assert stat["median_ms"] == 185.0
    # 269 相对中位 185 偏 45% ⇒ inconsistent (12bit 先导出现过这个抖动).
    assert stat["verdict"] == "inconsistent"
    assert "t_settle_dwell_ms" in base.to_row()


def test_repeat_consistency_needs_three_repeats() -> None:
    def make_record(repeat: int) -> sweep.FlipRecord:
        return sweep.FlipRecord(
            seq=1,
            gray_a=0,
            gray_b=16,
            delta_gray=16,
            direction="up",
            status=sweep.STATUS_MEASURED,
            t_response_ms=1.0,
            t_settle_ms=2.0,
            t_settle_dwell_ms=None,
            t_settle_slope_ms=None,
            t_settle_upper_bound_ms=None,
            frames_to_settle=1,
            fps_measured=100.0,
            fps_requested=200.0,
            median_frame_interval_ms=10.0,
            n_frames=8,
            exposure_ms=0.5,
            pattern="blaze",
            saturated_frame_count=0,
            run_dir="run",
            repeat=repeat,
        )

    assert sweep.repeat_consistency([make_record(1), make_record(2)]) == []
    entries = sweep.repeat_consistency([make_record(1), make_record(2), make_record(3)])
    assert entries[0]["t_response_ms"]["verdict"] == "consistent"


def test_summary_json_includes_repeat_consistency(tmp_path: Path) -> None:
    records = sweep.run_sweep(
        [sweep.FlipPair(0, 256)],
        _make_config(tmp_path),
        tmp_path,
        repeat=3,
        slm_factory=_slm_factory(),
        camera_factory=_camera_factory(),
    )
    _, json_path = sweep.write_summary(records, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "repeat_consistency" in payload
    assert payload["repeat_consistency"][0]["n_repeats"] == 3
    assert "repeat" in payload["csv_columns"]


def test_parse_args_repeat_and_capture_window() -> None:
    args = sweep.parse_args(
        [
            "--out-dir", str(Path("data/debug/sweep_test")),
            "--repeat", "3",
            "--capture-window-s", "6",
        ]
    )
    assert args.repeat == 3
    assert args.capture_window_s == 6.0
    config = sweep._build_base_config(args)
    assert config.capture_window_s == 6.0


def test_metric_flags_flow_into_config_and_plan(tmp_path: Path) -> None:
    """CLI --metric/--window-radius/--zero-center/--dwell-frames 写入 SpeedConfig 与 plan.json."""
    args = sweep.parse_args(
        [
            "--out-dir", str(tmp_path),
            "--deltas", "16",
            "--anchors", "0",
            "--metric", "window_sum",
            "--window-radius", "8",
            "--zero-center", "1105,1226",
            "--dwell-frames", "7",
        ]
    )
    config = sweep._build_base_config(args)
    assert config.metric == "window_sum"
    assert config.window_radius == 8
    assert config.zero_center == (1105, 1226)
    assert config.dwell_frames == 7

    plan = sweep.build_plan(
        [sweep.FlipPair(0, 16)], tmp_path, config, repeat=1
    )
    params = plan["parameters"]
    assert params["metric"] == "window_sum"
    assert params["window_radius"] == 8
    assert params["zero_center"] == [1105, 1226]
    assert params["dwell_frames"] == 7


def test_bit_depth_flag_flows_into_config_plan_and_summary(tmp_path: Path) -> None:
    """CLI --bit-depth 写入 SpeedConfig / plan.json / 汇总 CSV (12bit 提 SNR 用)."""
    args = sweep.parse_args(
        [
            "--out-dir", str(tmp_path),
            "--deltas", "16",
            "--anchors", "0",
            "--bit-depth", "12",
        ]
    )
    config = sweep._build_base_config(args)
    assert config.bit_depth == 12

    plan = sweep.build_plan([sweep.FlipPair(0, 16)], tmp_path, config, repeat=1)
    assert plan["parameters"]["bit_depth"] == 12

    # 用 _error_record 验证 bit_depth 落列 (无需实验系统 / 假帧).
    err = sweep._error_record(1, sweep.FlipPair(0, 16), config, tmp_path, RuntimeError("x"))
    assert err.bit_depth == 12
    assert err.to_row()["bit_depth"] == "12"


def test_plan_only_metric_fields_default(tmp_path: Path) -> None:
    """不传新 flag 时 plan.json 记录兼容默认值 (peak/16/None/10)."""
    args = sweep.parse_args(["--out-dir", str(tmp_path), "--deltas", "16"])
    config = sweep._build_base_config(args)
    plan = sweep.build_plan([sweep.FlipPair(0, 16)], tmp_path, config)
    params = plan["parameters"]
    assert params["metric"] == "peak"
    assert params["window_radius"] == 16
    assert params["zero_center"] is None
    assert params["dwell_frames"] == 10
    assert params["bit_depth"] is None


def test_run_sweep_continues_after_single_pair_failure(tmp_path: Path) -> None:
    """单对设备失败记 status=error, 不中断整轮."""

    def flaky_camera_factory(config: SpeedConfig) -> FakeCamera:
        if (config.gray_a, config.gray_b) == (16, 0):
            raise RuntimeError("device unplugged (simulated)")
        return FakeCamera(_step_frames(3))

    pairs = [sweep.FlipPair(0, 16), sweep.FlipPair(16, 0)]
    records = sweep.run_sweep(
        pairs,
        _make_config(tmp_path),
        tmp_path,
        slm_factory=_slm_factory(),
        camera_factory=flaky_camera_factory,
        lock_factory=lambda: _RecordingLock(),
    )
    assert [r.status for r in records] == [sweep.STATUS_MEASURED, sweep.STATUS_ERROR]
    assert "测量失败" in records[1].caveats[0]


def test_run_sweep_writes_per_pair_artifacts(tmp_path: Path) -> None:
    records = _run_two_pairs(tmp_path)
    run_dir = tmp_path / "01_up_a0_b256"
    assert (run_dir / "flip_up_0_256_result.json").exists()
    assert (run_dir / "flip_up_0_256_trace.png").exists()
    assert records[0].run_dir == str(run_dir)


# ── dump/ 目录守卫 ────────────────────────────────────────────────────────


def test_out_dir_guard_rejects_dump(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        sweep.write_summary([], tmp_path / "dump" / "x")
