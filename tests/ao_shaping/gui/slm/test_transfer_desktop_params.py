"""桌面页纯参数层的契约（默认值 / 校验顺序 / 会话目录 / 字段透传）。

这些测试与 Streamlit 页共用同一口径，但**不 import** 那个页面模块（它 import
Streamlit）。默认值以字面量钉住 ``TRANSFER_RECIPE``：改桌面页默认值而漏改另一
处时，这里会直接报出具体字段。
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest

from ao_shaping.gui.slm.transfer_desktop import params
from ao_shaping.gui.slm.transfer_desktop.params import (
    CAMERA_CHOICES,
    SHAPE_CHOICES,
    SHAPE_LABELS,
    STAGE_LABELS,
    TransferFormValues,
    build_session,
    capture_grid_note,
    plan_session_dir,
    validate_form,
)
from ao_shaping.tools.slm.transfer import preflight


def _values(**overrides: object) -> TransferFormValues:
    return replace(TransferFormValues(), **overrides)


# --- 常量与默认值 -----------------------------------------------------------


def test_the_public_contract_is_the_documented_fifteen_names() -> None:
    assert set(params.__all__) == {
        "ACCEPTANCE_LOWER_DEFAULT",
        "ACCEPTANCE_UPPER_DEFAULT",
        "ASPECT_RATIO_SESSION_FIELD",
        "CAMERA_CHOICES",
        "SHAPE_CHOICES",
        "SHAPE_LABELS",
        "STAGE_LABELS",
        "TILT_ANGLE_SESSION_FIELD",
        "TILT_SESSION_FIELD",
        "TransferFormValues",
        "build_session",
        "capture_grid_note",
        "effective_window_span",
        "plan_session_dir",
        "validate_form",
    }


def test_camera_choices_match_the_bench_camera_options() -> None:
    assert CAMERA_CHOICES == ("daheng", "miicam", "sim")


def test_shape_choices_are_the_transfer_shapes_in_display_order() -> None:
    from ao_shaping.utils.image.target.metrics import TRANSFER_SHAPE_CHOICES

    assert SHAPE_CHOICES == TRANSFER_SHAPE_CHOICES
    assert SHAPE_LABELS == {
        "square": "正方形",
        "rectangle": "长方形",
        "triangle": "三角形",
        "star": "五角星",
        "circle": "圆形",
        "airy": "艾里斑（衍射极限）",
    }
    assert set(SHAPE_LABELS) == set(SHAPE_CHOICES)


def test_stage_labels_cover_every_stage_run_session_emits() -> None:
    assert set(STAGE_LABELS) == {
        "capture",
        "reuse_capture",
        "optical_probe",
        "nominal_initialization",
        "fit",
        "CCD_model_blocks",
        "exposure_response_capture",
        "exposure_response_analysis",
        "blur_calibration",
        "CCD_anchored_blocks",
        "GS_and_differentiable_synthesis",
        "transferred_phase_differentiable_synthesis",
        "raw_data_audit",
        "summary",
        "direction_check",
    }


def test_stage_labels_do_not_drift_from_the_shared_progress_mapping() -> None:
    from ao_shaping.gui.slm.transfer_progress import STAGE_LABELS as shared

    # 键必须一一对应 (阶段名不变); 值允许桌面页把措辞写得更直白 (例如「CCD 配对块」)。
    assert set(STAGE_LABELS) == set(shared)


def test_form_defaults_mirror_the_streamlit_recipe() -> None:
    values = TransferFormValues()

    assert values.shapes == ("square",)
    assert values.side == 80.0
    assert values.tilt is False
    assert values.aspect_ratio == 2.0
    assert values.period == 64.0
    assert values.count == 24
    assert values.iterations == 200
    assert values.patience == 8
    assert values.min_delta == 1e-4
    assert values.blocks == 4
    assert values.updates == 5
    assert values.frames == 3
    assert values.seed == 102319
    assert values.camera == "daheng"
    assert values.cam_id == 0
    assert values.slm_number == 1
    assert values.calibration is True
    assert values.adaptation == "auto"
    assert values.objective == "shape"
    assert values.accept_metric == "loss"
    assert values.seed_policy == "transfer"
    assert values.abba is False
    assert values.adaptive_exposure is False
    assert values.save_dataset is False
    assert values.device == "auto"
    assert values.checkpoint == ""
    assert values.seed_run == ""
    assert values.acceptance_enabled is False
    assert values.acceptance_metric == "quality"
    assert values.acceptance_lower == 0.85
    assert values.acceptance_upper == 0.25
    assert values.acceptance_max_rounds == 8


def test_acceptance_default_constants_are_exported_and_match_form_defaults() -> None:
    """页面「算法建议」提示读的两个常量, 与表单默认值必须一致。"""
    values = TransferFormValues()
    assert params.ACCEPTANCE_LOWER_DEFAULT == values.acceptance_lower
    assert params.ACCEPTANCE_UPPER_DEFAULT == values.acceptance_upper
    assert params.ACCEPTANCE_LOWER_DEFAULT == 0.85
    assert params.ACCEPTANCE_UPPER_DEFAULT == 0.25


# --- 校验顺序 ---------------------------------------------------------------


def test_a_missing_torch_is_reported_before_anything_else(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    errors, warnings = validate_form(_values(camera="sim", shapes=(), period=4.0))

    assert len(errors) == 1
    assert errors[0].startswith("迁移学习闭环需要 torch")
    assert warnings == []


def test_a_non_daheng_camera_is_reported_before_shapes_and_preflight() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(_values(camera="sim", shapes=(), period=4.0))

    assert len(errors) == 1
    assert "大恒" in errors[0]
    assert "MiiCam" in errors[0]
    assert "sim" in errors[0]
    assert warnings == []


def test_miicam_camera_passes_the_camera_gate() -> None:
    pytest.importorskip("torch")

    # miicam 已验证, 应通过相机类型门禁 (后续判据仍是形状/参数)。
    errors, warnings = validate_form(_values(camera="miicam", shapes=(), period=4.0))

    assert errors == ["至少选择一个目标形状"]
    assert warnings == []


def test_empty_shapes_are_reported_before_the_preflight() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(_values(shapes=(), period=4.0))

    assert errors == ["至少选择一个目标形状"]
    assert warnings == []


def test_the_default_parameters_pass_with_no_errors_or_warnings() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(TransferFormValues())

    assert errors == []
    assert warnings == []


def test_the_carrier_period_that_broke_the_run_is_an_error_with_a_fix() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(_values(period=4.0, tilt=True))

    assert warnings == []
    assert len(errors) == 1
    assert "panel px" in errors[0]
    assert "→" in errors[0]


def test_an_uncalibrated_period_is_a_warning_not_an_error() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(_values(period=100.0, tilt=True))

    assert errors == []
    assert len(warnings) == 1
    assert "100" in warnings[0]
    assert "→" in warnings[0]


def test_an_automatic_grid_raise_is_a_note_not_a_warning() -> None:
    """升档是页面自己算出来的派生值：走中性通道，不占「请人工确认」的黄字。

    1800 px 三角形 + 120 px 周期需要把采集网格从 128 升到 640（可达窗判据见
    ``test_capture_grid_auto``）；这条说明既不阻塞，也没有任何需要人确认的东西。
    """
    pytest.importorskip("torch")

    values = _values(side=1800.0, shapes=("triangle",), tilt=True, period=120.0)
    errors, warnings = validate_form(values)

    assert errors == []
    assert all("升档" not in text for text in warnings)
    note = capture_grid_note(values)
    assert note is not None
    assert "升档" in note and "640" in note


def test_the_grid_note_is_silent_when_the_default_grid_already_reaches() -> None:
    pytest.importorskip("torch")

    assert capture_grid_note(TransferFormValues()) is None


def test_the_grid_note_never_raises_on_bad_input() -> None:
    """显示路径不许抛：非法输入只换回「不说话」。"""
    assert capture_grid_note(_values(side=float("nan"), period=0.0)) is None


def test_a_probe_count_that_is_not_a_multiple_of_six_is_rejected() -> None:
    pytest.importorskip("torch")

    errors, _ = validate_form(_values(count=10))

    assert len(errors) == 1
    assert "10" in errors[0]


def test_every_validation_entry_is_display_text_not_a_problem_object() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(
        _values(period=100.0, side=4.0, count=10, tilt=True)
    )

    assert all(isinstance(text, str) for text in (*errors, *warnings))


def test_tilt_off_skips_the_tilt_dependent_period_checks() -> None:
    """倾斜相位默认关: 周期可表示性 / 位移判据不再是阻塞理由。"""
    pytest.importorskip("torch")

    # 周期低于可表示下限: 关倾斜相位时应通过, 开时应被拦。
    errors, warnings = validate_form(_values(period=4.0))
    assert errors == [] and warnings == []

    errors, warnings = validate_form(_values(period=4.0, tilt=True))
    assert len(errors) == 1 and "panel px" in errors[0]


def test_rectangle_requires_aspect_greater_than_one() -> None:
    pytest.importorskip("torch")

    errors, warnings = validate_form(
        _values(shapes=("rectangle",), aspect_ratio=1.0)
    )
    assert len(errors) == 1 and "长/短比" in errors[0]
    assert warnings == []


def test_rectangle_rejects_an_extreme_aspect_ratio() -> None:
    pytest.importorskip("torch")

    errors, _ = validate_form(
        _values(shapes=("rectangle",), aspect_ratio=50.0)
    )
    assert len(errors) == 1 and "上限" in errors[0]


def test_rectangle_auto_grows_the_window_to_fit_its_long_side() -> None:
    pytest.importorskip("torch")

    # 短边 80 × 长/短比 10 → 长边 800。旧逻辑拿固定半跨 220 只比长边 800,
    # 直接误判「放不进窗」；现在采样窗随输入派生放大 (半跨 408), 应通过。
    errors, _ = validate_form(
        _values(shapes=("rectangle",), aspect_ratio=10.0)
    )
    assert errors == []


def test_rectangle_rejects_a_long_side_beyond_an_explicit_window() -> None:
    pytest.importorskip("torch")

    # 显式把窗压死到 300 半跨 (可容纳整边 600-8): 短边 80 × 比 10 的长边 800
    # 仍溢出 → 报「长边超出采样窗可容纳」。
    errors, _ = validate_form(
        _values(shapes=("rectangle",), aspect_ratio=10.0, window_span=304.0)
    )
    assert len(errors) == 1 and "长边" in errors[0]


def test_non_rectangle_session_mounts_flat_aspect_ratio(tmp_path) -> None:
    """非矩形形状: aspect_ratio 挂载值为 1.0 (物理 lane 按 1:1 画)。"""
    session = build_session(
        TransferFormValues(shapes=("square",), aspect_ratio=4.0),
        out=tmp_path / "s",
    )
    assert getattr(session, "tilt", None) is False
    assert getattr(session, "aspect_ratio", None) == 1.0


def test_rectangle_session_mounts_its_aspect_ratio(tmp_path) -> None:
    """矩形形状: aspect_ratio 按表单值挂载, tilt 也透传过去。"""
    session = build_session(
        TransferFormValues(shapes=("rectangle",), tilt=True, aspect_ratio=3.5),
        out=tmp_path / "s",
    )
    assert getattr(session, "tilt", None) is True
    assert getattr(session, "aspect_ratio", None) == 3.5


def test_session_mounts_tilt_angle_auto_and_explicit(tmp_path) -> None:
    """倾斜方向: 表单默认 ``None`` (= 自动, 沿 CCD 长边), 显式角度原样挂载。

    物理 lane (``validate.run`` / ``workflow._offline_synthesize``) 靠这个运行时
    属性决定载波方向，挂载值与表单口径必须一致。
    """
    auto = build_session(
        TransferFormValues(shapes=("square",), tilt=True), out=tmp_path / "s_auto"
    )
    assert getattr(auto, "tilt", None) is True
    assert getattr(auto, "tilt_angle", ...) is None

    explicit = build_session(
        TransferFormValues(shapes=("square",), tilt=True, tilt_angle=42.5),
        out=tmp_path / "s_explicit",
    )
    assert getattr(explicit, "tilt_angle", ...) == 42.5


def test_tilt_angle_field_name_matches_the_session_contract() -> None:
    """字段名与物理 lane 读取的属性同名（改一边必须同时改另一边）。"""
    assert params.TILT_ANGLE_SESSION_FIELD == "tilt_angle"
    assert "tilt_angle" in {f.name for f in fields(TransferFormValues)}


# --- 会话目录 ---------------------------------------------------------------


def test_plan_session_dir_uses_the_shared_debug_convention(tmp_path) -> None:
    planned = plan_session_dir(tmp_path)

    assert planned.parent == tmp_path / "debug" / "slm_transfer"
    assert re.fullmatch(r"\d{8}_\d{6}(-\d+)?", planned.name)
    assert not planned.exists()
    assert not planned.parent.exists()


def test_plan_session_dir_never_reuses_an_existing_directory(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(params, "format_ts", lambda: "20260101_000000")
    first = plan_session_dir(tmp_path)
    first.mkdir(parents=True)

    second = plan_session_dir(tmp_path)

    assert first.name == "20260101_000000"
    assert second.name == "20260101_000000-2"
    assert second.parent == first.parent
    assert re.fullmatch(r"\d{8}_\d{6}(-\d+)?", second.name)


def test_plan_session_dir_defaults_to_the_data_root(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(params, "format_ts", lambda: "20260101_000000")

    planned = plan_session_dir()

    assert planned == Path("data") / "debug" / "slm_transfer" / "20260101_000000"
    assert not planned.parent.exists()


# --- build_session 字段透传 -------------------------------------------------


def test_build_session_passes_every_form_field_through(tmp_path) -> None:
    out = tmp_path / "session"
    values = TransferFormValues(
        shapes=("triangle", "star"),
        side=42.5,
        tilt=True,
        aspect_ratio=3.0,
        period=128.0,
        count=36,
        iterations=12,
        blocks=2,
        updates=3,
        frames=5,
        seed=7,
        camera="daheng",
        cam_id=2,
        slm_number=3,
        calibration=False,
        adaptation="full",
        objective="cv",
        accept_metric="cv",
        seed_policy="strict",
        abba=True,
        adaptive_exposure=True,
        save_dataset=True,
        device="cpu",
        checkpoint=str(tmp_path / "fit" / "frozen_parameters.json"),
        seed_run=str(tmp_path / "anchored"),
    )

    session = build_session(values, out=out)

    assert session.out == out
    assert session.checkpoint == tmp_path / "fit" / "frozen_parameters.json"
    assert session.seed_run == tmp_path / "anchored"
    assert session.shapes == ("triangle", "star")
    assert session.count == 36
    assert session.iterations == 12
    assert session.blocks == 2
    assert session.updates == 3
    assert session.frames == 5
    assert session.side == 42.5
    assert session.period == 128.0
    assert getattr(session, "tilt", None) is True
    # 非矩形形状: aspect_ratio 不适用, 挂载值固定为 1.0。
    assert getattr(session, "aspect_ratio", None) == 1.0
    assert session.seed == 7
    assert session.camera == "daheng"
    assert session.cam_id == 2
    assert session.slm_number == 3
    assert session.calibration is False
    assert session.adaptation == "full"
    assert session.accept_metric == "cv"
    assert session.objective == "cv"
    assert session.seed_policy == "strict"
    assert session.abba is True
    assert session.adaptive_exposure is True
    assert session.save_dataset is True
    assert session.device == "cpu"


def test_build_session_keeps_the_pipeline_defaults_for_unshown_fields(
    tmp_path,
) -> None:
    session = build_session(TransferFormValues(), out=tmp_path / "session")

    assert session.dataset is None
    assert session.initial_phase == "gs"
    assert session.window_span == 220.0
    assert session.window_step == 2.0
    assert session.phase_lr == 0.30
    assert session.bit_depth == 8
    assert session.capture_grid == 128


def test_calibration_true_becomes_none_so_the_pipeline_decides(tmp_path) -> None:
    session = build_session(TransferFormValues(), out=tmp_path / "session")

    assert session.calibration is None


def test_calibration_none_lets_the_shape_set_decide(tmp_path) -> None:
    three = TransferFormValues(shapes=("square", "rectangle", "triangle"))
    one = TransferFormValues(shapes=("square",))

    assert build_session(three, out=tmp_path / "a").calibration_enabled is True
    assert build_session(one, out=tmp_path / "b").calibration_enabled is False
    off = replace(three, calibration=False)
    assert build_session(off, out=tmp_path / "c").calibration_enabled is False


def test_build_session_plans_the_session_dir_when_out_is_omitted(
    tmp_path, monkeypatch
) -> None:
    sentinel = tmp_path / "planned"
    monkeypatch.setattr(params, "plan_session_dir", lambda: sentinel)

    session = build_session(TransferFormValues())

    assert session.out == sentinel
    assert not sentinel.exists()


def test_build_session_strips_blank_history_paths(tmp_path) -> None:
    blank = TransferFormValues(checkpoint="   ", seed_run="")
    stripped = build_session(blank, out=tmp_path / "a")
    assert stripped.checkpoint is None
    assert stripped.seed_run is None

    spaced = TransferFormValues(checkpoint="  ck  ", seed_run="  seed  ")
    cleaned = build_session(spaced, out=tmp_path / "b")
    assert cleaned.checkpoint == Path("ck")
    assert cleaned.seed_run == Path("seed")


def test_build_session_normalises_a_widget_sequence_to_a_tuple(tmp_path) -> None:
    values = TransferFormValues(shapes=["square", "star"])

    session = build_session(values, out=tmp_path / "session")

    assert session.shapes == ("square", "star")


def test_build_session_output_passes_transfer_session_validation(tmp_path) -> None:
    session = build_session(TransferFormValues(), out=tmp_path / "session")

    session.validate()


# --- 模块边界 ---------------------------------------------------------------


def test_the_module_imports_no_qt_streamlit_torch_or_page_modules() -> None:
    source = Path(params.__file__).read_text(encoding="utf-8")
    module_names: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            module_names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module_names.add(node.module)

    for prefix in ("PySide6", "streamlit", "torch"):
        assert not any(
            name == prefix or name.startswith(f"{prefix}.") for name in module_names
        )
    assert module_names.isdisjoint(
        {
            "ao_shaping.gui.slm.shaping_controls",
            "ao_shaping.gui.slm.transfer_candidates",
        }
    )


def test_the_module_is_utf8_without_a_bom() -> None:
    raw = Path(params.__file__).read_bytes()

    assert not raw.startswith(b"\xef\xbb\xbf")
    raw.decode("utf-8")


# --- 采样窗半跨的派生 -------------------------------------------------------


def test_small_targets_keep_the_pipeline_default_half_span() -> None:
    """小目标行为必须逐位不变: 220 px 半跨是管线默认值。"""
    assert params.effective_window_span(80) == 220.0
    assert params.effective_window_span(424) == 220.0
    # 424 = 2 * (220 - 8): 恰好放得下, 不该被推到 220 以上。
    assert params.effective_window_span(424, 0.0) == 220.0


def test_large_targets_derive_a_window_that_holds_the_target() -> None:
    """派生口径 = max(220, side/2 + 留白): 采样窗要放下整个目标 + 两侧留白。"""
    assert params.effective_window_span(900) >= 458.0
    assert params.effective_window_span(900) == 900 / 2 + 8.0


def test_rectangle_derives_the_window_from_its_long_side() -> None:
    """矩形按长边 (side×aspect_ratio) 派生: 采样窗是方形, 必须放下轴上的最大跨度。"""
    # 短边 200 × 比 2 → 长边 400 → 半跨 = max(220, 400/2+8) = 208 → 220 下限
    assert params.effective_window_span(200, 0.0, aspect_ratio=2.0) == 220.0
    # 短边 500 × 比 2 → 长边 1000 → 半跨 508 (远大于按短边 250/2+8=133)
    assert params.effective_window_span(500, 0.0, aspect_ratio=2.0) == 508.0
    # 非矩形 (aspect_ratio=1.0) 行为与旧版逐位一致。
    assert params.effective_window_span(500, 0.0, aspect_ratio=1.0) == 258.0
    # 派生不应主动压到超长; 但显式窗口优先、原样返回。
    assert params.effective_window_span(500, 930.0, aspect_ratio=2.0) == 930.0


def test_an_explicit_window_span_is_returned_verbatim() -> None:
    """命令行验证过的显式半跨 (930) 不能被派生逻辑改写。"""
    assert params.effective_window_span(900, 930.0) == 930.0
    assert params.effective_window_span(80, 300.0) == 300.0


def test_a_tilt_carrier_widens_the_derived_span_by_its_displacement() -> None:
    """倾斜相位把目标推离 0 级: 派生窗必须放下「位移 + 半个目标 + 留白」。

    旧口径只按目标边长派生, GUI 校验与真跑用的半跨都不含位移 —— 这正是
    「校验通过、跑到 validate.run 才报目标与相机窗边界相交」的根因。
    """
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        carrier_offset_px,
    )
    from ao_shaping.utils.slm.bench_constants import TILT_SHIFT_SCALE

    offset = carrier_offset_px(64.0, TILT_SHIFT_SCALE)
    assert offset > 0
    assert params.effective_window_span(80, 0.0, 1.0, offset_px=offset) == pytest.approx(
        220.0 + offset
    )
    # 倾斜关闭 (offset=0) 与旧口径逐位相同。
    assert params.effective_window_span(80, 0.0, 1.0) == 220.0
    # 显式半跨仍然优先, 不被位移改写。
    assert params.effective_window_span(80, 300.0, 1.0, offset_px=offset) == 300.0


def test_the_default_tilt_configuration_passes_and_carries_the_displaced_span(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """默认参数 + 倾斜相位: 校验无阻塞, 会话拿到的窗含载波位移。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        carrier_offset_px,
    )
    from ao_shaping.utils.slm.bench_constants import TILT_SHIFT_SCALE

    monkeypatch.setattr(params, "_torch_missing", lambda: None)
    values = _values(tilt=True)

    errors, warnings = validate_form(values)
    assert errors == []
    assert warnings == []

    session = build_session(values, out=tmp_path / "session")
    assert session.window_span == pytest.approx(
        220.0 + carrier_offset_px(64.0, TILT_SHIFT_SCALE)
    )


def test_a_displacement_that_cannot_fit_is_reported_before_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """位移 + 目标放不进相机帧: GUI 校验给可执行结论, 而不是等到 validate.run。

    side=1800 + period=32 → 位移 231 px, 派生窗在相机帧短轴一半 (972 px) 封顶后仍装不下
    1800 px 的目标: ``side_offset_overflow`` 报出「减小边长 / 调大周期」。
    """
    monkeypatch.setattr(params, "_torch_missing", lambda: None)

    errors, _warnings = validate_form(_values(side=1800.0, tilt=True, period=32.0))

    assert any("载波位移" in error and "调大" in error for error in errors), errors


def test_the_tilt_span_cap_is_the_preflight_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """派生上限 (相机帧短轴 1944 px 的一半 = 972 px) 前后一格。

    period=64 的载波位移 115.6 px 使半跨封顶在 972 px，余量换算成边长上限
    ``2*(972 - 8 - 115.625) = 1696.75`` px：1696 放得下，1697 在启动前被拦。
    """
    monkeypatch.setattr(params, "_torch_missing", lambda: None)

    assert params._MAX_DERIVED_HALF_SPAN_PX == 972.0
    assert validate_form(_values(side=1696.0, tilt=True))[0] == []

    errors, _warnings = validate_form(_values(side=1697.0, tilt=True))
    assert any("载波位移" in error for error in errors), errors


def test_side_900_passes_validation_through_the_derived_half_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 只测「半跨怎么传给 preflight」, 不把 torch 安装状态混进来。
    monkeypatch.setattr(params, "_torch_missing", lambda: None)
    errors, _ = validate_form(_values(side=900.0))

    assert errors == []
    problems = preflight.check_parameters(
        side=900.0,
        period=64.0,
        count=24,
        iterations=60,
        blocks=4,
        updates=10,
        frames=3,
        shapes=("square",),
        half_span_px=params.effective_window_span(900.0),
    )
    assert [problem.code for problem in problems] == []


def test_an_explicit_span_below_the_derived_one_still_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式半跨优先: 写了 220 就必须按 220 判, 900 px 目标要被拦住。"""
    monkeypatch.setattr(params, "_torch_missing", lambda: None)
    errors, _ = validate_form(_values(side=900.0, window_span=220.0))

    assert any(problem.code == "side_exceeds_window" for problem in _problems(900.0, 220.0))
    assert any("采样窗" in error for error in errors)


def _problems(side: float, half_span: float) -> list[preflight.Problem]:
    return preflight.check_parameters(
        side=side,
        period=64.0,
        count=24,
        iterations=60,
        blocks=4,
        updates=10,
        frames=3,
        shapes=("square",),
        half_span_px=half_span,
    )


def test_build_session_carries_the_effective_window_span(tmp_path) -> None:
    values = TransferFormValues(side=900.0)
    session = build_session(values, out=tmp_path / "session")

    assert session.window_span == params.effective_window_span(values.side)


def test_build_session_keeps_an_explicit_window_span(tmp_path) -> None:
    values = TransferFormValues(side=900.0, window_span=930.0)
    session = build_session(values, out=tmp_path / "session")

    assert session.window_span == 930.0


# --- 验收阈值循环 -----------------------------------------------------------


def test_build_session_threads_acceptance_fields_into_the_session(tmp_path) -> None:
    """验收阈值循环的五个字段原样透传进 ``TransferSession``。"""
    values = TransferFormValues(
        acceptance_enabled=True,
        acceptance_metric="quality",
        acceptance_lower=0.9,
        acceptance_upper=0.2,
        acceptance_max_rounds=5,
    )

    session = build_session(values, out=tmp_path / "session")

    assert session.acceptance_enabled is True
    assert session.acceptance_metric == "quality"
    assert session.acceptance_lower == 0.9
    assert session.acceptance_upper == 0.2
    assert session.acceptance_max_rounds == 5


def test_build_session_threads_reuse_latest_into_the_session(tmp_path) -> None:
    """光路复用开关原样透传进 ``TransferSession``（native 字段，无需运行时挂载）。"""
    on = build_session(
        TransferFormValues(reuse_latest=True), out=tmp_path / "session"
    )
    assert on.reuse_latest is True

    off = build_session(TransferFormValues(reuse_latest=False), out=tmp_path / "session")
    assert off.reuse_latest is False

    # 默认开: 未显式给值时透传默认 True。
    default = build_session(TransferFormValues(), out=tmp_path / "session")
    assert default.reuse_latest is True


def test_accepted_value_defaults_thread_into_the_session(tmp_path) -> None:
    """默认关闭时建出的会话也带默认阈值（费心传给 workflow 才有意义）。"""
    session = build_session(TransferFormValues(), out=tmp_path / "session")

    assert session.acceptance_enabled is False
    assert session.acceptance_metric == "quality"
    assert session.acceptance_lower == 0.85
    assert session.acceptance_upper == 0.25
    assert session.acceptance_max_rounds == 8


def test_validate_form_warns_on_out_of_range_thresholds_only_when_loop_on() -> None:
    pytest.importorskip("torch")

    # 关闭时越界阈值不产生任何提醒 (当前单轮行为不受影响)。
    errors, warnings = validate_form(
        _values(acceptance_enabled=False, acceptance_lower=0.0, acceptance_upper=-1.0)
    )
    assert errors == []
    assert warnings == []

    # 开启时越界 → 提醒但不阻塞。
    errors, warnings = validate_form(
        _values(acceptance_enabled=True, acceptance_lower=0.0, acceptance_upper=-1.0)
    )
    assert errors == []
    assert len(warnings) == 2
    assert any("相关性下界" in w for w in warnings)
    assert any("relative_l2 上界" in w for w in warnings)
