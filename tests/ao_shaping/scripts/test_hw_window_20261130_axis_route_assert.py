# -*- coding: utf-8 -*-
"""离线守卫：scripts/slm/hw_window_20261130_axis_route_assert.py。

全部用 numpy 合成帧，不依赖 data/debug 里的归档数据，CI 可跑。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "slm" / "hw_window_20261130_axis_route_assert.py"

SHAPE = (520, 560)
ZERO_ROW = 250.0
ZERO_COL = 250.0
DEFAULT_PITCH = 58.85


def _load():
    spec = importlib.util.spec_from_file_location("axis_route_assert_w1130", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["axis_route_assert_w1130"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


def _add_gauss(
    frame: np.ndarray, row: float, col: float, peak: float, sigma: float = 3.0
) -> None:
    yy, xx = np.indices(frame.shape)
    frame += peak * np.exp(
        -0.5 * (((yy - row) / sigma) ** 2 + ((xx - col) / sigma) ** 2)
    )


def _frame(
    main_offset: tuple[float, float] | None = (DEFAULT_PITCH, -3.9),
    *,
    zero: tuple[float, float] = (ZERO_ROW, ZERO_COL),
) -> np.ndarray:
    frame = np.zeros(SHAPE, dtype=np.float64)
    _add_gauss(frame, zero[0], zero[1], peak=1000.0)
    if main_offset is not None:
        _add_gauss(
            frame,
            zero[0] + main_offset[0],
            zero[1] + main_offset[1],
            peak=600.0,
        )
    return frame


def _write_capture(
    tmp_path: Path,
    frames: list[tuple[int, str, int, np.ndarray]],
    *,
    slots: dict[int, int] | None = None,
) -> Path:
    """按采集目录布局落盘：``raw/<index>_<label>_<n>.npy`` + ``routing_meta.json``。"""
    routing = tmp_path / "stage_p_panel_routing"
    raw = routing / "raw"
    raw.mkdir(parents=True)
    for index, label, frame_no, frame in frames:
        np.save(raw / f"{index:02d}_{label}_{frame_no:02d}.npy", frame)
    sequence = []
    for index, _label, _frame_no, _frame in frames:
        sequence.append(
            {
                "index": index,
                "displayed_memory_number": (slots or {}).get(index),
            }
        )
    meta = {"stage": "P", "name": "panel_routing_reprobe", "sequence": sequence}
    (routing / "routing_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return routing


def _run(mod, routing: Path, out: Path, *extra: str) -> int:
    return mod.main(["--routing-dir", str(routing), "--out", str(out), *extra])


def _payload(out: Path) -> dict:
    return json.loads((out / "axis_route_assert.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. 行向光斑 → PASS
# --------------------------------------------------------------------------- #
def test_row_route_passes(mod, tmp_path, capsys):
    routing = _write_capture(
        tmp_path,
        [
            (0, "display_data_slot0", 0, _frame()),
            (0, "display_data_slot0", 1, _frame()),
        ],
        slots={0: 3},
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK

    payload = _payload(out)
    assert payload["route_assert_pass"] is True
    assert payload["n_frames"] == 2
    assert payload["n_assessable"] == 2
    assert payload["axes_seen"] == ["row"]
    for record in payload["records"]:
        assert record["status"] == "ok"
        assert record["axis"] == "row"
        assert abs(record["pitch_px"] - DEFAULT_PITCH) <= 0.2
        assert record["slot"] == 3
    assert payload["criteria"] and all(c["pass"] for c in payload["criteria"])
    assert "PASS" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# 2. 列向光斑 → 判 FAIL（退出码 1）
# --------------------------------------------------------------------------- #
def test_column_route_fails(mod, tmp_path, capsys):
    routing = _write_capture(
        tmp_path,
        [(1, "display_data_slot0", 0, _frame((2.0, DEFAULT_PITCH)))],
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_FAIL

    payload = _payload(out)
    assert payload["route_assert_pass"] is False
    assert payload["axes_seen"] == ["col"]
    axis_rule = [c for c in payload["criteria"] if c["name"] == "axes_seen"][0]
    assert axis_rule["pass"] is False
    # pitch 本身在窗口内，失败只能来自轴路由
    pitch_rule = [c for c in payload["criteria"] if c["name"] == "pitch_window"][0]
    assert pitch_rule["pass"] is True
    reasons = " ".join(payload["failures"][0]["reasons"])
    assert "axis_mismatch" in reasons
    assert "FAIL" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# 3. 逐帧 pitch 越界（中位数在窗内）→ PASS，但越界帧必须三处留痕
# --------------------------------------------------------------------------- #
def test_single_frame_out_of_window_median_inside_passes(mod, tmp_path, capsys):
    # 8 帧里 7 帧在窗内、1 帧 59.85 越上界 → median 仍在窗内 → 总判 PASS
    offsets = [(DEFAULT_PITCH, -3.9)] * 7 + [(59.85, -3.9)]
    routing = _write_capture(
        tmp_path,
        [
            (index, "display_data_slot0", frame_no, _frame(off))
            for index, off in enumerate(offsets)
            for frame_no in (0,)
        ],
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK

    payload = _payload(out)
    assert payload["route_assert_pass"] is True
    assert payload["schema"] == "hw-window-20261130-axis-route-assert/v2"
    assert payload["pitch_window_gate_basis"] == "batch_median"
    pitch_rule = [c for c in payload["criteria"] if c["name"] == "pitch_window"][0]
    assert pitch_rule["pass"] is True
    assert "中位数" in pitch_rule["detail"]
    assert payload["pitch_median_px"] is not None
    assert (
        mod.DEFAULT_PITCH_MIN_PX
        <= payload["pitch_median_px"]
        <= mod.DEFAULT_PITCH_MAX_PX
    )

    # 越界帧恰 1 个：文件名 / pitch / excess 都在
    assert len(payload["pitch_frames_out_of_window"]) == 1
    entry = payload["pitch_frames_out_of_window"][0]
    assert entry["file"] == "07_display_data_slot0_00.npy"
    assert entry["pitch_px"] == pytest.approx(59.85, abs=0.2)
    assert entry["excess_px"] == pytest.approx(0.05, abs=0.15)
    # 逐帧记录里有 pitch_in_window
    flag_by_file = {r["file"]: r["pitch_in_window"] for r in payload["records"]}
    assert flag_by_file["07_display_data_slot0_00.npy"] is False
    assert all(
        v is True
        for f, v in flag_by_file.items()
        if f != "07_display_data_slot0_00.npy"
    )

    # 信息项 failures：不参与判据，但存在且不推动总判
    info = [f for f in payload["failures"] if f["kind"] == "info"]
    assert len(info) == 1
    assert "pitch_frame_out_of_window" in " ".join(info[0]["reasons"])
    assert "不参与判据" in " ".join(info[0]["reasons"])

    # md 表里要能看到该帧
    text = (out / "axis_route_assert.md").read_text(encoding="utf-8")
    assert "07_display_data_slot0_00.npy" in text
    assert "逐帧 pitch 越界" in text
    # stdout 也列出（INFO 行）
    assert "pitch_frame_out_of_window" in capsys.readouterr().out


def test_median_out_of_window_fails(mod, tmp_path):
    # 多数帧越窗：70 / 71 / 72 → median 71，远超上界 → FAIL（退出 1）
    routing = _write_capture(
        tmp_path,
        [
            (0, "display_data_slot0", 0, _frame((70.0, -1.0))),
            (1, "display_data_slot0", 0, _frame((71.0, -1.0))),
            (2, "display_data_slot0", 0, _frame((72.0, -1.0))),
        ],
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_FAIL

    payload = _payload(out)
    assert payload["route_assert_pass"] is False
    assert payload["axes_seen"] == ["row"]
    assert payload["pitch_window_gate_basis"] == "batch_median"
    pitch_rule = [c for c in payload["criteria"] if c["name"] == "pitch_window"][0]
    assert pitch_rule["pass"] is False
    assert payload["pitch_median_px"] == pytest.approx(71.0, abs=0.2)
    # 越窗帧仍全量列出（信息项）
    assert len(payload["pitch_frames_out_of_window"]) == 3
    # 中位数越窗本身不产生逐帧 failure_reasons（帧被列在信息项里）
    fail_kind = [f for f in payload["failures"] if f["kind"] == "fail"]
    assert fail_kind == []


# --------------------------------------------------------------------------- #
# 4. 主级缺失 → not_assessable，不得静默通过
# --------------------------------------------------------------------------- #
def test_missing_principal_is_not_assessable(mod, tmp_path):
    routing = _write_capture(
        tmp_path,
        [(3, "display_data_slot0", 0, _frame(None))],
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_FAIL

    payload = _payload(out)
    assert payload["route_assert_pass"] is False
    assert payload["n_frames"] == 1
    assert payload["n_assessable"] == 0
    record = payload["records"][0]
    assert record["status"] == "not_assessable"
    assert record["pitch_px"] is None
    assert record["zero"]["row"] is not None
    assert "principal_missing" in " ".join(record["failure_reasons"])
    assert payload["criteria"][-1]["pass"] is False
    assert payload["failures"]


# --------------------------------------------------------------------------- #
# 5. --no-require-all-frames：缺主级的帧仍逐帧列出，但不直接令总判失败
# --------------------------------------------------------------------------- #
def test_no_require_all_frames_keeps_frame_listed(mod, tmp_path):
    routing = _write_capture(
        tmp_path,
        [
            (0, "display_data_slot0", 0, _frame()),
            (1, "display_data_slot0", 0, _frame(None)),
        ],
        slots={0: 3, 1: 4},
    )
    out_strict = tmp_path / "out_strict"
    assert _run(mod, routing, out_strict) == mod.EXIT_FAIL
    strict = _payload(out_strict)
    assert strict["require_all_frames"] is True
    assert strict["route_assert_pass"] is False
    assert strict["n_assessable"] == 1

    out_relaxed = tmp_path / "out_relaxed"
    assert _run(mod, routing, out_relaxed, "--no-require-all-frames") == mod.EXIT_OK
    relaxed = _payload(out_relaxed)
    assert relaxed["require_all_frames"] is False
    assert relaxed["route_assert_pass"] is True
    # 关掉这条只是不参与总判，帧本身照样记 not_assessable 并逐条列出
    assert relaxed["n_frames"] == 2
    assert relaxed["n_assessable"] == 1
    bad = [r for r in relaxed["records"] if r["status"] != "ok"]
    assert len(bad) == 1
    assert "principal_missing" in " ".join(bad[0]["failure_reasons"])
    assert relaxed["failures"]


# --------------------------------------------------------------------------- #
# 6. cross_coupling_px 的符号与轴选择
# --------------------------------------------------------------------------- #
def test_cross_coupling_sign_and_axis(mod):
    solver = mod.load_solver()

    row_record = mod.measure_frame(
        _frame((DEFAULT_PITCH, -3.9)),
        solver,
        index=0,
        label="display_data_slot0",
        slot=3,
        file_name="00_display_data_slot0_00.npy",
    )
    assert row_record["axis"] == "row"
    assert row_record["pitch_px"] == pytest.approx(DEFAULT_PITCH, abs=0.2)
    assert row_record["cross_coupling_px"] == pytest.approx(-3.9, abs=0.3)
    assert row_record["zero"]["mass"] > 0

    col_record = mod.measure_frame(
        _frame((2.0, DEFAULT_PITCH)),
        solver,
        index=1,
        label="display_data_slot0",
        slot=4,
        file_name="01_display_data_slot0_00.npy",
    )
    assert col_record["axis"] == "col"
    assert col_record["pitch_px"] == pytest.approx(DEFAULT_PITCH, abs=0.2)
    # col 轴的 cross 分量是 dr（带符号）
    assert col_record["cross_coupling_px"] == pytest.approx(2.0, abs=0.3)


# --------------------------------------------------------------------------- #
# 7. 寻址指纹对照
# --------------------------------------------------------------------------- #
def _dump(tmp_path: Path, fingerprint: str | None) -> Path:
    path = tmp_path / "panel_state_dump.json"
    payload = {"stage": "A"}
    if fingerprint is not None:
        payload["addressing_fingerprint"] = fingerprint
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_addressing_fingerprint_match(mod, tmp_path):
    fingerprint = "a" * 64
    section, readable = mod.build_addressing(_dump(tmp_path, fingerprint), fingerprint)
    assert readable is True
    assert section["provided"] is True
    assert section["match"] is True
    assert section["status"] == "ok"


def test_addressing_fingerprint_mismatch(mod, tmp_path):
    section, readable = mod.build_addressing(_dump(tmp_path, "b" * 64), "a" * 64)
    assert readable is True
    assert section["match"] is False
    assert section["status"] == "ok"


def test_addressing_fingerprint_missing_field(mod, tmp_path):
    section, readable = mod.build_addressing(_dump(tmp_path, None), "a" * 64)
    assert readable is True
    assert section["match"] is False
    assert section["status"] == "not_assessable"


def test_addressing_not_provided_is_null(mod):
    section, readable = mod.build_addressing(None, None)
    assert readable is True
    assert section["provided"] is False
    assert section["match"] is None


def test_addressing_does_not_change_main_verdict(mod, tmp_path):
    fingerprint = "c" * 64
    routing = _write_capture(tmp_path, [(0, "display_data_slot0", 0, _frame())])
    out = tmp_path / "out"
    rc = _run(
        mod,
        routing,
        out,
        "--panel-dump",
        str(_dump(tmp_path, fingerprint)),
        "--baseline-addressing-fingerprint",
        fingerprint,
    )
    assert rc == mod.EXIT_OK
    payload = _payload(out)
    assert payload["route_assert_pass"] is True
    assert payload["addressing"]["match"] is True


# --------------------------------------------------------------------------- #
# 8. --out 指向仓库外 / 默认输出目录 / 缺输入
# --------------------------------------------------------------------------- #
def test_out_outside_repo_and_default_out(mod, tmp_path):
    routing = _write_capture(tmp_path, [(0, "display_data_slot0", 0, _frame())])

    explicit_out = tmp_path / "elsewhere" / "axis_route_assert"
    assert _run(mod, routing, explicit_out) == mod.EXIT_OK
    assert (explicit_out / "axis_route_assert.json").is_file()
    assert (explicit_out / "axis_route_assert.md").is_file()
    payload = _payload(explicit_out)
    # 仓库外路径不得因 relative_to(ROOT) 抛异常
    assert payload["out_dir"].endswith("axis_route_assert")

    assert mod.main(["--routing-dir", str(routing)]) == mod.EXIT_OK
    default_out = routing.parent / "axis_route_assert"
    assert (default_out / "axis_route_assert.json").is_file()


def test_missing_input_returns_exit_2(mod, tmp_path, capsys):
    rc = mod.main(
        ["--routing-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "o")]
    )
    assert rc == mod.EXIT_INPUT
    assert "INPUT_MISSING" in capsys.readouterr().out


def test_markdown_lists_every_frame(mod, tmp_path):
    routing = _write_capture(
        tmp_path,
        [
            (0, "display_data_slot0", 0, _frame()),
            (4, "display_data_slot0_restore", 0, _frame()),
        ],
        slots={0: 3, 4: 6},
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK
    text = (out / "axis_route_assert.md").read_text(encoding="utf-8")
    assert "00_display_data_slot0_00.npy" in text
    assert "04_display_data_slot0_restore_00.npy" in text
    assert "display_data_slot0_restore" in text
    assert "PASS" in text


# --------------------------------------------------------------------------- #
# 9. 默认 pitch 窗 = 参考批 mean ± 3σ（锁死推导，防静默改回旧窗 [58.6, 59.2]）
# --------------------------------------------------------------------------- #
def test_default_pitch_window_is_mean_plus_minus_3sigma(mod):
    # 推导常量本身
    assert mod.REFERENCE_PITCH_SIGMA == 3.0
    assert mod.REFERENCE_PITCH_MEAN_PX == 58.634
    assert mod.REFERENCE_PITCH_STD_PX == 0.390
    assert mod.REFERENCE_N_FRAMES == 8

    # 窗必须由常量算出来，而不是另一组魔法数
    expected = (
        round(
            mod.REFERENCE_PITCH_MEAN_PX
            - mod.REFERENCE_PITCH_SIGMA * mod.REFERENCE_PITCH_STD_PX,
            2,
        ),
        round(
            mod.REFERENCE_PITCH_MEAN_PX
            + mod.REFERENCE_PITCH_SIGMA * mod.REFERENCE_PITCH_STD_PX,
            2,
        ),
    )
    assert expected == (57.46, 59.80)
    assert mod.derive_pitch_window() == expected
    assert (mod.DEFAULT_PITCH_MIN_PX, mod.DEFAULT_PITCH_MAX_PX) == expected

    # 旧窗只作留档，且不得再等于默认
    assert mod.LEGACY_PITCH_WINDOW_PX == (58.6, 59.2)
    assert mod.LEGACY_PITCH_WINDOW_PX != expected

    # 参考批实测 pitch 必须整段落在默认窗内（否则窗与参考批自相矛盾）
    assert mod.REFERENCE_PITCH_MIN_OBSERVED_PX >= mod.DEFAULT_PITCH_MIN_PX
    assert mod.REFERENCE_PITCH_MAX_OBSERVED_PX <= mod.DEFAULT_PITCH_MAX_PX


def test_median_window_accepts_what_old_window_rejects(mod, tmp_path):
    """中位数判门口径下的换窗证据：[58.0, 58.3, 59.6] → median 58.3。

    median 58.3 在新窗 [57.46, 59.80] 内、在旧窗 [58.6, 59.2] 外：
    新窗 PASS、显式传旧窗 FAIL——证明窗真的换了，且判的是中位数不是单帧。
    """
    routing = _write_capture(
        tmp_path,
        [
            (0, "display_data_slot0", 0, _frame((58.0, -1.0))),
            (1, "display_data_slot0", 0, _frame((58.3, -1.0))),
            (2, "display_data_slot0", 0, _frame((59.6, -1.0))),
        ],
    )
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK
    payload = _payload(out)
    assert payload["route_assert_pass"] is True
    assert payload["pitch_median_px"] == pytest.approx(58.3, abs=0.2)
    # 58.0 / 59.6 两帧在旧窗之外，但只有中位数参与判门
    assert payload["pitch_window_gate_basis"] == "batch_median"

    # 同一批帧显式传旧窗 → median 58.3 < 58.6 → FAIL
    out_legacy = tmp_path / "out_legacy"
    rc = _run(
        mod,
        routing,
        out_legacy,
        "--pitch-min-px",
        "58.6",
        "--pitch-max-px",
        "59.2",
    )
    assert rc == mod.EXIT_FAIL
    legacy = _payload(out_legacy)
    assert legacy["route_assert_pass"] is False
    # 旧窗下 58.0 / 58.3 / 59.6 全部逐帧越界（信息项），中位数越下界才是判门失败
    assert len(legacy["pitch_frames_out_of_window"]) == 3


def test_payload_and_markdown_record_pitch_reference(mod, tmp_path):
    routing = _write_capture(tmp_path, [(0, "display_data_slot0", 0, _frame())])
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK

    ref = _payload(out)["pitch_reference"]
    assert ref["window_px"] == [mod.DEFAULT_PITCH_MIN_PX, mod.DEFAULT_PITCH_MAX_PX]
    assert ref["legacy_window_px"] == [58.6, 59.2]
    assert ref["n_frames"] == 8
    assert ref["pitch_observed_px"]["mean"] == 58.634
    assert ref["pitch_observed_px"]["std_ddof0"] == 0.390
    assert "mean ± 3σ" in ref["derivation"]
    assert "不可复现" in ref["legacy_reason"]
    # 复现偏差表逐项留档（旧读数为什么不能沿用）
    assert ref["archive_repro_max_abs_diff"]["zero.col_px"] == 5.389
    assert ref["archive_repro_max_abs_diff"]["pitch_px"] == 0.778
    assert ref["archive_repro_max_abs_diff"]["zero.mass_counts"] == 170501.0

    text = (out / "axis_route_assert.md").read_text(encoding="utf-8")
    assert "pitch 参考窗的来源" in text
    assert "57.46" in text and "59.80" in text
    assert "axis_route_check.py" in text
    assert "旧参考窗" in text and "取代" in text
    assert "5.389" in text and "170501" in text
    # §5.2 判门口径段
    assert "pitch 判门口径：批量中位数" in text
    assert "batch_median" in text or "`batch_median`" in text
    assert "帧间" in text  # 抖动理由在 md 里留痕


def test_gate_basis_and_median_fields_always_present(mod, tmp_path):
    routing = _write_capture(tmp_path, [(0, "display_data_slot0", 0, _frame())])
    out = tmp_path / "out"
    assert _run(mod, routing, out) == mod.EXIT_OK
    payload = _payload(out)
    assert payload["pitch_window_gate_basis"] == "batch_median"
    assert isinstance(payload["pitch_median_px"], float)
    assert payload["pitch_frames_out_of_window"] == []
    assert payload["schema"] == "hw-window-20261130-axis-route-assert/v2"
