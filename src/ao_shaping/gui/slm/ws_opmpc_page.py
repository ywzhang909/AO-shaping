"""离轴光瞳门控动态闭环整形页（WS-OPMPC）—— 控制台「闭环整形」导航项下的「离轴闭环」子标签页（`_CLOSED_LOOP_TABS` 索引 2；2026-12-29 `acd11283` 收拢导航前为独立导航项，旧「第 5 页」口径已作废）。

定位与分层边界
--------------
* 页面仅承担 PySide6 交互与可视化呈现；纯算法与无界面闭环分别位于
  ``ao_shaping.algorithm.signal_processing`` 与 ``ao_shaping.tools.slm.ws_opmpc``；
* 构造页面时不 import ``torch``、不 import 硬件驱动、不开线程、不碰设备；
* 启动真实台架时显式注入进程内 ``ccd_lease`` 回调，由无界面 ``RealWSOPMPCBench`` 统一执行锁与释放。
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.slm.ws_opmpc_widgets import (
    DualTrendChart,
    ImageCanvas,
    OffaxisDirectionControl,
    PauseExportControl,
    RoiOverrideControl,
    preflight_start_params,
    read_current_roi_size,
    summarize_stage1_direction,
)
from ao_shaping.utils.image.offaxis_roi import (
    SHAPE_LABELS,
    SHAPES,
    max_target_half_h,
    max_target_half_w,
    max_target_offset_x,
    max_target_offset_y,
)
from ao_shaping.utils.slm.offaxis_calibration import find_latest_stage1_record

__all__ = ["WSOPMPCShapingPage"]

_SHAPES: tuple[tuple[str, str], ...] = tuple((k, SHAPE_LABELS[k]) for k in SHAPES)

_STATE_TEXT: dict[str, str] = {
    "idle": "空闲", "connecting": "连接设备", "calibrating": "焦点对准", "converging": "闭环收敛中",
    "holding": "达标保持监测", "paused": "已暂停", "stopped": "已停止", "fault": "故障",
}

_CLOSE_WAIT_MS = 15_000

#: 常见设备/会话异常的弹窗标题与处置提示，按顺序匹配异常文本关键字。
_DEVICE_ERROR_HINTS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("设备锁超时",),
        "台架设备被占用",
        "另一采集脚本或进程正持有台架设备锁。请先关闭占用 SLM/CCD 的采集脚本、"
        "相机软件或其它程序，再重试启动。",
    ),
    (
        ("正被当前进程其他视图占用",),
        "相机被本程序其它页面占用",
        "当前程序的光束质量页或其它视图正占用 CCD。请先释放对应页面的相机，再重试启动。",
    ),
    (
        ("检测到其他进程正在占用台架设备",),
        "其他进程占用台架设备",
        "检测到外部进程仍占用 SLM/CCD。请先结束这些进程（如其它采集脚本或相机软件），再重试启动。",
    ),
    (
        ("daheng", "camera", "相机", "ccd"),
        "相机（CCD）设备异常",
        "请检查相机电源与 USB 连接、确认驱动可用且未被其它程序占用，然后重试启动。",
    ),
    (
        ("santec", "slm", "驱动板", "driveboard"),
        "SLM 设备异常",
        "请检查 SLM 电源与连接、确认 SLM 未被其它程序占用且状态正常，然后重试启动。",
    ),
)

_WRAPPED_ERROR_RE = re.compile(r"^[A-Za-z_][\w.]*\((.*)\)$", re.S)


def _unwrap_error_repr(text: str) -> str:
    """把 ``RuntimeError('...')`` 这类异常 ``repr`` 还原成可读文本。"""
    raw = text.strip()
    match = _WRAPPED_ERROR_RE.match(raw)
    if match is None:
        return raw
    try:
        value = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return raw
    return value if isinstance(value, str) else raw


def describe_device_error(err: str) -> tuple[str, str]:
    """把设备/会话异常整理成弹窗标题与正文；识别常见设备问题并给出处理提示。"""
    text = _unwrap_error_repr(str(err))
    focused = text.lower()
    for keywords, title, hint in _DEVICE_ERROR_HINTS:
        if any(keyword in focused for keyword in keywords):
            return title, f"{text}\n\n{hint}" if text else hint
    return (
        "WS-OPMPC 设备或会话异常",
        text or "会话因未知原因失败，设备已由会话线程关闭。",
    )


class _SessionSignals(QObject):
    event = Signal(object)
    finished = Signal(object)
    failed = Signal(str)


class _SessionThread(QThread):
    """在后台线程中惰性导入无界面 ``tools.slm.ws_opmpc`` 并运行 ``WSOPMPCSession``。"""

    def __init__(
        self,
        *,
        use_hardware: bool,
        stage1_path: str,
        slm_number: int,
        cam_id: int,
        post_acquire_delay_s: int,
        config_kwargs: dict[str, Any],
        target_kwargs: dict[str, Any],
        bench_factory: Callable[[Any], Any] | None = None,
        direction: str = "auto",
    ) -> None:
        super().__init__()
        self.signals = _SessionSignals()
        self._use_hardware = use_hardware
        self._stage1_path = stage1_path
        self._slm_number = slm_number
        self._cam_id = cam_id
        self._post_acquire_delay_s = post_acquire_delay_s
        self._config_kwargs = dict(config_kwargs)
        self._target_kwargs = dict(target_kwargs)
        self._bench_factory = bench_factory
        self._direction = direction
        self._session: Any = None
        self._pending_target: dict[str, Any] | None = None
        self._stop_early = False
        self._pause_early = False

    def push_target_kwargs(self, target_kwargs: dict[str, Any]) -> None:
        self._pending_target = dict(target_kwargs)
        if self._session is not None:
            from ao_shaping.utils.image.offaxis_roi import TargetSpec

            self._session.set_target(TargetSpec(**target_kwargs))

    def request_realign(self) -> None:
        if self._session is not None:
            self._session.request_realign()

    def pause(self) -> None:
        """请求暂停并立即返回；会话未建立时锁存请求，待会话创建后立即暂停。"""
        self._pause_early = True
        if self._session is not None:
            self._session.pause(timeout_s=0.0)

    def resume(self, *, pearson_gate: float | None = None, cv_gate: float | None = None) -> None:
        if self._session is not None:
            self._session.resume(pearson_gate=pearson_gate, cv_gate=cv_gate)

    def request_stop(self) -> None:
        self._stop_early = True
        if self._session is not None:
            self._session.stop()

    def save_current_phase(self, path: str) -> str:
        """导出最近一次下发到 SLM 的灰度相位（CSV，可由 load_gray_from_csv 重新加载）。"""
        if self._session is None:
            raise RuntimeError("会话尚未启动，无可导出的 SLM 相位")
        return str(self._session.save_current_phase(path))

    def run(self) -> None:
        try:
            from ao_shaping.gui.ccd.beam_quality import ccd_lease
            from ao_shaping.tools.slm.ws_opmpc import (
                RealWSOPMPCBench,
                SimulatedWSOPMPCBench,
                WSOPMPCConfig,
                WSOPMPCSession,
            )

            target_kwargs = self._pending_target or self._target_kwargs
            cal, init_t = preflight_start_params(
                use_hardware=self._use_hardware,
                stage1_path=self._stage1_path,
                direction=self._direction,
                roi_size=self._config_kwargs.get("roi_size"),
                target_kwargs=target_kwargs,
            )

            if self._bench_factory is not None:
                bench = self._bench_factory(cal)
            elif self._use_hardware:
                bench = RealWSOPMPCBench(
                    cal,
                    slm_number=self._slm_number,
                    cam_id=self._cam_id,
                    post_acquire_delay_s=self._post_acquire_delay_s,
                    lease_acquire=ccd_lease.try_acquire,
                    lease_release=ccd_lease.release,
                )
            else:
                bench = SimulatedWSOPMPCBench(cal)

            cfg = WSOPMPCConfig(**self._config_kwargs)
            session = WSOPMPCSession(
                cal,
                bench,
                cfg,
                init_t,
                on_event=lambda ev: self.signals.event.emit(ev),
            )
            self._session = session
            if self._stop_early:
                session.stop()
            elif self._pause_early:
                session.pause(timeout_s=0.0)
            summary = session.run()
            self.signals.finished.emit(summary)
        except Exception as exc:  # policy: 线程顶层异常经信号上报主线程，绝不静默吞掉
            logger.exception("WS-OPMPC 工作线程启动失败")
            self.signals.failed.emit(str(exc))


class WSOPMPCShapingPage(QWidget):
    """离轴光瞳门控动态闭环整形主页面（支持运行中随时切形/移位/缩放）。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        bench_factory: Callable[[Any], Any] | None = None,
        confirm_hardware: Callable[[], bool] | None = None,
        calib_generator: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._bench_factory = bench_factory
        self._confirm_hardware = confirm_hardware
        self._calib_generator = calib_generator
        self._worker: _SessionThread | None = None
        self._paused = False
        self._pause_pending = False
        self._resume_pending = False
        self._current_shape = "square"
        self._closing = False
        self._last_fault_message: str | None = None

        self._build_ui()
        self._autofill_stage1_record()
        self._apply_geometry_ranges()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(370)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        left_host = QWidget()
        left = QVBoxLayout(left_host)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(8)

        header = QLabel("离轴光瞳门控动态闭环整形 (WS-OPMPC)")
        hfont = QFont()
        hfont.setPointSize(11)
        hfont.setBold(True)
        header.setFont(hfont)
        left.addWidget(header)

        left.addWidget(self._build_calibration_group())
        left.addWidget(self._build_target_group())
        left.addWidget(self._build_control_group())
        left.addWidget(self._build_action_group())
        left.addStretch(1)

        scroll.setWidget(left_host)
        root.addWidget(scroll)
        root.addLayout(self._build_monitor_panel(), 1)

    def _build_calibration_group(self) -> QGroupBox:
        cal_box = QGroupBox("1. Stage 1 标定与台架模式")
        cal_form = QFormLayout(cal_box)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("真实台架 (SLM #1 + Daheng ROI)", True)
        self._mode_combo.addItem("离线仿真演示（免设备）", False)
        cal_form.addRow("运行模式", self._mode_combo)

        path_row = QHBoxLayout()
        self._stage1_edit = QLineEdit()
        self._stage1_edit.setPlaceholderText("Stage 1 record.json 路径")
        self._stage1_edit.textChanged.connect(self._refresh_stage1_summary)
        self._browse_btn = QPushButton("浏览…")
        self._browse_btn.clicked.connect(self._browse_stage1)
        self._gen_cal_btn = QPushButton("自动生成…")
        self._gen_cal_btn.setToolTip("打开子页面，运行一次 Stage 0+1 单会话采集并生成 record.json")
        self._gen_cal_btn.clicked.connect(self._open_calib_generator)
        path_row.addWidget(self._stage1_edit, 1)
        path_row.addWidget(self._browse_btn)
        path_row.addWidget(self._gen_cal_btn)
        cal_form.addRow("标定文件", path_row)

        self._cal_summary = QLabel("未加载 Stage 1 标定")
        self._cal_summary.setWordWrap(True)
        self._cal_summary.setStyleSheet("color: #8c96a8; font-size: 11px;")
        cal_form.addRow(self._cal_summary)

        dev_row = QHBoxLayout()
        self._slm_spin = QSpinBox()
        self._slm_spin.setRange(1, 8)
        self._slm_spin.setValue(1)
        self._cam_spin = QSpinBox()
        self._cam_spin.setRange(0, 8)
        self._cam_spin.setValue(0)
        self._cooldown_spin = QSpinBox()
        self._cooldown_spin.setRange(0, 600)
        self._cooldown_spin.setValue(0)
        self._cooldown_spin.setSuffix(" s")
        self._cooldown_spin.setToolTip("若刚结束另一场 SLM 会话，请设为 210s；排队时自动强制 ≥210s")
        dev_row.addWidget(QLabel("SLM#"))
        dev_row.addWidget(self._slm_spin)
        dev_row.addWidget(QLabel("CCD#"))
        dev_row.addWidget(self._cam_spin)
        dev_row.addWidget(QLabel("冷却"))
        dev_row.addWidget(self._cooldown_spin)
        cal_form.addRow("设备", dev_row)

        self._roi_control = RoiOverrideControl()
        self._roi_control.connect_changed(self._on_roi_override_changed)
        cal_form.addRow("ROI 覆盖", self._roi_control)
        self._direction_combo = OffaxisDirectionControl(on_changed=self._refresh_stage1_summary)
        cal_form.addRow("离轴方向", self._direction_combo)
        return cal_box

    def _build_target_group(self) -> QGroupBox:
        target_box = QGroupBox("2. 实时目标切换（运行中随时生效）")
        target_layout = QVBoxLayout(target_box)

        btn_grid = QGridLayout()
        btn_grid.setSpacing(6)
        self._shape_group = QButtonGroup(self)
        self._shape_group.setExclusive(True)
        self._shape_buttons: dict[str, QPushButton] = {}
        for idx, (key, label) in enumerate(_SHAPES):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setObjectName(f"shapeBtn_{key}")
            if key == self._current_shape:
                btn.setChecked(True)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_shape_clicked(k))
            self._shape_group.addButton(btn)
            self._shape_buttons[key] = btn
            btn_grid.addWidget(btn, idx // 4, idx % 4)
        target_layout.addLayout(btn_grid)

        geom_form = QFormLayout()
        def geom_spin(lo: float, hi: float, step: float, value: float = 0.0) -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setSuffix(" px")
            if value:
                sp.setValue(value)
            sp.valueChanged.connect(self._on_geometry_changed)
            return sp

        self._ox_spin = geom_spin(-140.0, 140.0, 10.0)
        self._oy_spin = geom_spin(-140.0, 140.0, 10.0)
        self._hw_spin = geom_spin(25.0, 150.0, 5.0, 75.0)
        self._hh_spin = geom_spin(25.0, 150.0, 5.0, 75.0)

        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("Δx"))
        pos_row.addWidget(self._ox_spin)
        pos_row.addWidget(QLabel("Δy"))
        pos_row.addWidget(self._oy_spin)
        geom_form.addRow("中心偏移", pos_row)

        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("半宽"))
        sz_row.addWidget(self._hw_spin)
        sz_row.addWidget(QLabel("半高"))
        sz_row.addWidget(self._hh_spin)
        geom_form.addRow("目标半尺", sz_row)
        target_layout.addLayout(geom_form)
        return target_box

    def _build_control_group(self) -> QGroupBox:
        ctrl_box = QGroupBox("3. 闭环控制、采样与加速")
        ctrl_form = QFormLayout(ctrl_box)
        self._gain_spin = QDoubleSpinBox()
        self._gain_spin.setRange(0.10, 0.90)
        self._gain_spin.setSingleStep(0.05)
        self._gain_spin.setValue(0.58)
        ctrl_form.addRow("CITL 反馈增益", self._gain_spin)

        samp_row = QHBoxLayout()
        self._settle_spin = QDoubleSpinBox()
        self._settle_spin.setRange(0.05, 0.60)
        self._settle_spin.setSingleStep(0.01)
        self._settle_spin.setValue(0.12)
        self._settle_spin.setSuffix(" s")
        self._discard_spin = QSpinBox()
        self._discard_spin.setRange(0, 4)
        self._discard_spin.setValue(1)
        self._discard_spin.setSuffix(" 帧")
        samp_row.addWidget(QLabel("等待"))
        samp_row.addWidget(self._settle_spin)
        samp_row.addWidget(QLabel("丢弃"))
        samp_row.addWidget(self._discard_spin)
        ctrl_form.addRow("SLM 采样", samp_row)

        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(5, 60)
        self._steps_spin.setValue(12)
        ctrl_form.addRow("每轮 GPU 精修步", self._steps_spin)

        gate_row = QHBoxLayout()
        self._p_gate_spin = QDoubleSpinBox()
        self._p_gate_spin.setRange(0.50, 0.98)
        self._p_gate_spin.setSingleStep(0.05)
        self._p_gate_spin.setValue(0.75)
        self._cv_gate_spin = QDoubleSpinBox()
        self._cv_gate_spin.setRange(0.10, 0.80)
        self._cv_gate_spin.setSingleStep(0.05)
        self._cv_gate_spin.setValue(0.35)
        self._p_gate_spin.setToolTip("P 与 CV 同时达标即自动暂停并释放相机；运行中可修改，继续训练时生效")
        self._cv_gate_spin.setToolTip("暂停后可调整门限，点击“继续训练”按最新 P/CV 继续闭环")
        gate_row.addWidget(QLabel("P≥"))
        gate_row.addWidget(self._p_gate_spin)
        gate_row.addWidget(QLabel("CV≤"))
        gate_row.addWidget(self._cv_gate_spin)
        ctrl_form.addRow("达标暂停门限", gate_row)

        for attr, text, checked in (
            ("_cuda_graph_cb", "CUDA Graph + 硬件并行流水线", True),
            ("_online_refine_cb", "空窗并行 7 维光路辨识 + 形状缓存", True),
            ("_adaptive_settle_cb", "自适应微调等待时间 (≥0.10s)", True),
            ("_auto_exp_cb", "自动定档无饱和 ROI 曝光", True),
            ("_save_cb", "后台异步保存每轮原始 ROI 帧", False),
            ("_keep_phase_cb", "结束/停止后保持 SLM 当前相位", True),
        ):
            cb = QCheckBox(text)
            cb.setChecked(checked)
            setattr(self, attr, cb)
            ctrl_form.addRow(cb)
        self._keep_phase_cb.setToolTip("勾选后停止时不再向 SLM 写入全零相位，仅关闭连接")

        self._pause_export = PauseExportControl()
        ctrl_form.addRow(self._pause_export)
        return ctrl_box

    def _build_action_group(self) -> QGroupBox:
        act_box = QGroupBox("4. 会话控制")
        act_grid = QGridLayout(act_box)
        self._start_btn = QPushButton("启动动态闭环")
        self._start_btn.setObjectName("wsOpmpcStartBtn")
        self._start_btn.clicked.connect(self.start_session)
        self._pause_btn = QPushButton("暂停")
        self._pause_btn.setEnabled(False)
        self._pause_btn.setToolTip("立即请求暂停并释放相机；点击后禁用，避免重复点击，确认后启用“继续训练”")
        self._pause_btn.clicked.connect(self._on_pause)
        self._resume_btn = QPushButton("继续训练")
        self._resume_btn.setObjectName("wsOpmpcResumeBtn")
        self._resume_btn.setEnabled(False)
        self._resume_btn.setToolTip("暂停确认后启用；按当前 P/CV 门限继续闭环并保留已有训练状态")
        self._resume_btn.clicked.connect(self._on_resume)
        self._realign_btn = QPushButton("重新对准焦点")
        self._realign_btn.setEnabled(False)
        self._realign_btn.clicked.connect(self._on_realign)
        self._stop_btn = QPushButton("停止并释放设备")
        self._stop_btn.setObjectName("wsOpmpcStopBtn")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self.stop_session)
        act_grid.addWidget(self._start_btn, 0, 0)
        act_grid.addWidget(self._stop_btn, 0, 1)
        act_grid.addWidget(self._pause_btn, 1, 0)
        act_grid.addWidget(self._resume_btn, 1, 1)
        act_grid.addWidget(self._realign_btn, 2, 0, 1, 2)
        return act_box

    def _build_monitor_panel(self) -> QVBoxLayout:
        right = QVBoxLayout()
        right.setSpacing(8)

        kpi_frame = QFrame()
        kpi_frame.setFrameShape(QFrame.Shape.StyledPanel)
        kpi_layout = QHBoxLayout(kpi_frame)
        kpi_layout.setContentsMargins(10, 6, 10, 6)
        self._state_lbl = QLabel("状态：空闲")
        self._state_lbl.setStyleSheet("font-weight: 600;")
        self._kpi_lbl = QLabel("Pearson: — | Core CV: — | PIB: — | SNR: — | 曝光: — | 耗时: —")
        kpi_layout.addWidget(self._state_lbl)
        kpi_layout.addSpacing(12)
        kpi_layout.addWidget(self._kpi_lbl, 1)
        right.addWidget(kpi_frame)

        views_row = QHBoxLayout()
        views_row.setSpacing(8)
        self._target_canvas = ImageCanvas("目标强度模板 (ROI)")
        self._meas_canvas = ImageCanvas("实测 +1 级光斑 (扣台基)")
        self._phase_canvas = ImageCanvas("SLM 光瞳控制相位 [0, 2π)")
        views_row.addWidget(self._target_canvas, 1)
        views_row.addWidget(self._meas_canvas, 1)
        views_row.addWidget(self._phase_canvas, 1)
        right.addLayout(views_row, 3)

        self._trend = DualTrendChart()
        right.addWidget(self._trend, 1)

        self._log_edit = QPlainTextEdit()
        self._log_edit.setReadOnly(True)
        self._log_edit.setMaximumBlockCount(400)
        self._log_edit.setMaximumHeight(130)
        right.addWidget(self._log_edit)
        return right

    def _autofill_stage1_record(self) -> None:
        latest = find_latest_stage1_record()
        if latest is not None:
            self._stage1_edit.setText(str(latest))

    def _browse_stage1(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择 Stage 1 实测标定 record.json",
            self._stage1_edit.text() or str(Path("data/debug")),
            "JSON 文件 (*.json)",
        )
        if chosen:
            self._stage1_edit.setText(chosen)

    def _open_calib_generator(self) -> None:
        """打开子页面自动生成 Stage 1 标定 JSON，并在成功后回填。"""
        from ao_shaping.gui.slm.ws_opmpc_calib_page import Stage1CalibDialog

        dialog = Stage1CalibDialog(self, generator=self._calib_generator)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._apply_generated_calibration(dialog.record_path)

    def _apply_generated_calibration(self, record_path: Path | None) -> None:
        if record_path is None:
            return
        self._stage1_edit.setText(str(record_path))
        self._append_log(f"已载入新生成的 Stage 1 标定: {record_path}")

    def _refresh_stage1_summary(self) -> tuple[bool, str]:
        text = self._stage1_edit.text().strip()
        direction = self._direction_combo.direction()
        override = self._roi_control.override_size()
        if text:
            ok, msg = summarize_stage1_direction(text, direction, override)
        else:
            ok, msg = False, "未指定 Stage 1 标定（离线仿真模式将使用默认参数）"
        self._cal_summary.setText(msg)
        color = "#57a773" if ok else ("#e0575a" if text else "#8c96a8")
        self._cal_summary.setStyleSheet(f"color: {color}; font-size: 11px;")
        self._apply_geometry_ranges()
        return ok, msg

    def _on_roi_override_changed(self) -> None:
        self._refresh_stage1_summary()

    def _current_roi_size(self) -> tuple[int, int]:
        """覆盖 ROI 优先，其次读取 Stage 1 标定 ROI，失败或未指定时回退 512×512。"""
        return read_current_roi_size(
            self._stage1_edit.text().strip(),
            self._roi_control.override_size(),
        )

    def _apply_geometry_ranges(self) -> None:
        """按当前 ROI 与几何约束推导偏移/半宽控件范围（默认 512 ROI 下上限与旧版一致）。"""
        roi = self._current_roi_size()
        ox = float(self._ox_spin.value())
        oy = float(self._oy_spin.value())
        half_limit = min(max_target_half_w(roi, offset_x_px=ox), max_target_half_h(roi, offset_y_px=oy))
        half_max = float(math.floor(max(25.0, half_limit)))
        for sp in (self._ox_spin, self._oy_spin, self._hw_spin, self._hh_spin):
            sp.blockSignals(True)
        try:
            self._hw_spin.setRange(25.0, half_max)
            self._hh_spin.setRange(25.0, half_max)
            new_hw = min(float(self._hw_spin.value()), half_max)
            new_hh = min(float(self._hh_spin.value()), half_max)
            ox_max = float(math.floor(max(0.0, max_target_offset_x(roi, half_w_px=new_hw))))
            oy_max = float(math.floor(max(0.0, max_target_offset_y(roi, half_h_px=new_hh))))
            self._ox_spin.setRange(-ox_max, ox_max)
            self._oy_spin.setRange(-oy_max, oy_max)
        finally:
            for sp in (self._ox_spin, self._oy_spin, self._hw_spin, self._hh_spin):
                sp.blockSignals(False)

    def _on_geometry_changed(self, _value: float = 0.0) -> None:
        self._apply_geometry_ranges()
        self._push_live_target()

    def _current_target_kwargs(self) -> dict[str, Any]:
        return {
            "shape": self._current_shape,
            "offset_x_px": float(self._ox_spin.value()),
            "offset_y_px": float(self._oy_spin.value()),
            "half_w_px": float(self._hw_spin.value()),
            "half_h_px": float(self._hh_spin.value()),
        }

    def _on_shape_clicked(self, shape_key: str) -> None:
        self._current_shape = shape_key
        if shape_key in self._shape_buttons:
            self._shape_buttons[shape_key].setChecked(True)
        self._push_live_target()

    def _push_live_target(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.push_target_kwargs(self._current_target_kwargs())

    def _append_log(self, text: str) -> None:
        self._log_edit.appendPlainText(text)

    def start_session(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        use_hw = bool(self._mode_combo.currentData())
        stage1_path = self._stage1_edit.text().strip()

        if use_hw:
            ok, msg = self._refresh_stage1_summary()
            if not ok:
                QMessageBox.warning(self, "标定或离轴方向不可用", msg)
                return
            confirmed = (
                self._confirm_hardware()
                if self._confirm_hardware is not None
                else QMessageBox.question(
                    self,
                    "确认占用台架设备",
                    (
                        f"即将占用 Santec SLM #{self._slm_spin.value()} 与 Daheng CCD #{self._cam_spin.value()} "
                        f"并切换至 +1 级硬件 ROI 运行实时闭环。\n"
                        f"请确认光束质量页已关闭相机且激光安全就绪。是否继续？"
                    ),
                )
                == QMessageBox.StandardButton.Yes
            )
            if not confirmed:
                return

        try:
            preflight_start_params(
                use_hardware=use_hw,
                stage1_path=stage1_path,
                direction=self._direction_combo.direction(),
                roi_size=self._roi_control.override_size(),
                target_kwargs=self._current_target_kwargs(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "启动参数预检未通过", str(exc))
            return

        self._last_fault_message = None
        self._trend.clear()
        self._trend.set_gates(float(self._p_gate_spin.value()), float(self._cv_gate_spin.value()))
        self._set_running_ui(True)

        cfg_kwargs = {
            "settle_s": float(self._settle_spin.value()),
            "adaptive_settle": bool(self._adaptive_settle_cb.isChecked()),
            "discard_frames": int(self._discard_spin.value()),
            "refine_steps": int(self._steps_spin.value()),
            "feedback_gain": float(self._gain_spin.value()),
            "target_pearson_gate": float(self._p_gate_spin.value()),
            "target_cv_gate": float(self._cv_gate_spin.value()),
            "use_cuda_graph": bool(self._cuda_graph_cb.isChecked()),
            "pipeline_hardware": bool(self._cuda_graph_cb.isChecked()),
            "online_model_refine": bool(self._online_refine_cb.isChecked()),
            "enable_shape_cache": bool(self._online_refine_cb.isChecked()),
            "auto_tune_exposure": bool(self._auto_exp_cb.isChecked()),
            "save_frames": bool(self._save_cb.isChecked()),
            "max_rounds_per_target": 0,
            "pause_on_gate": True,
            "keep_phase_on_stop": bool(self._keep_phase_cb.isChecked()),
            "roi_size": self._roi_control.override_size(),
        }
        worker = _SessionThread(
            use_hardware=use_hw,
            stage1_path=stage1_path,
            slm_number=int(self._slm_spin.value()),
            cam_id=int(self._cam_spin.value()),
            post_acquire_delay_s=int(self._cooldown_spin.value()),
            config_kwargs=cfg_kwargs,
            target_kwargs=self._current_target_kwargs(),
            bench_factory=self._bench_factory,
            direction=self._direction_combo.direction(),
        )
        worker.signals.event.connect(self._on_event)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self._append_log(f"启动 WS-OPMPC（{'真实台架' if use_hw else '离线仿真'}）…")
        worker.start()

    def _active(self) -> bool:
        return self._worker is not None and self._worker.isRunning() and self._stop_btn.isEnabled()

    def _on_pause(self) -> None:
        if not self._active() or self._paused or self._pause_pending or self._resume_pending:
            return
        self._pause_pending = True
        self._pause_btn.setEnabled(False)
        self._resume_btn.setEnabled(False)
        self._worker.pause()
        self._state_lbl.setText("状态：正在暂停，等待释放相机")
        self._append_log("已请求暂停：相机将释放给光束分析使用，SLM 保持当前相位…")

    def _on_resume(self) -> None:
        if not self._active() or not self._paused or self._pause_pending or self._resume_pending:
            return
        p_gate, cv_gate = float(self._p_gate_spin.value()), float(self._cv_gate_spin.value())
        self._paused = False
        self._resume_pending = True
        self._pause_btn.setEnabled(False)
        self._resume_btn.setEnabled(False)
        self._trend.set_gates(p_gate, cv_gate)
        self._worker.resume(pearson_gate=p_gate, cv_gate=cv_gate)
        self._state_lbl.setText("状态：正在恢复，重新获取相机")
        self._append_log(f"已请求继续训练（P≥{p_gate:.2f}，CV≤{cv_gate:.2f}）：重新获取相机并闭环")

    def _export_paused_phase(self) -> None:
        if not self._active():
            return
        try:
            self._pause_export.export_if_enabled(self._worker.save_current_phase, self._append_log)
        except Exception as exc:
            logger.warning("暂停导出相位失败: {}", exc)

    def _on_realign(self) -> None:
        if self._active():
            self._worker.request_realign()
            self._append_log("已请求重新对准 +1 级焦点与曝光…")

    def stop_session(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_btn.setEnabled(False)
            self._pause_btn.setEnabled(False)
            self._resume_btn.setEnabled(False)
            self._paused = self._pause_pending = self._resume_pending = False
            self._append_log("正在停止会话并释放设备…")
            self._worker.request_stop()

    def _set_running_ui(self, running: bool) -> None:
        self._paused = self._pause_pending = self._resume_pending = False
        self._start_btn.setEnabled(not running)
        for w in (self._mode_combo, self._stage1_edit, self._browse_btn, self._gen_cal_btn,
                  self._slm_spin, self._cam_spin, self._cooldown_spin, self._keep_phase_cb,
                  self._roi_control, self._direction_combo):
            w.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._pause_btn.setEnabled(running)
        self._resume_btn.setEnabled(False)
        self._realign_btn.setEnabled(running)

    def _on_event(self, ev: Any) -> None:
        state = str(ev.state)
        active = self._active()
        if active and not (self._pause_pending and state != "paused"):
            self._state_lbl.setText(f"状态：{_STATE_TEXT.get(state, state)}")
        if state == "paused" and active:
            newly_paused = not self._paused
            self._paused, self._pause_pending, self._resume_pending = True, False, False
            self._pause_btn.setEnabled(False)
            self._resume_btn.setEnabled(True)
            if newly_paused:
                self._export_paused_phase()
        elif state in ("converging", "holding", "calibrating") and active:
            if not self._pause_pending and not self._paused:
                self._paused, self._resume_pending = False, False
                self._pause_btn.setEnabled(True)
                self._resume_btn.setEnabled(False)
        if ev.target_preview is not None:
            self._target_canvas.set_array(ev.target_preview, phase_mode=False)
        if ev.measured_preview is not None:
            self._meas_canvas.set_array(ev.measured_preview, phase_mode=False)
        if ev.phase_preview is not None:
            self._phase_canvas.set_array(ev.phase_preview, phase_mode=True)
        if ev.metrics is not None:
            m = ev.metrics
            hz = 1000.0 / ev.wall_ms if ev.wall_ms > 0.0 else 0.0
            self._kpi_lbl.setText(
                f"Pearson: {m.target_pearson_roi:.4f} | Core CV: {m.core_cv_bgsub:.4f} | "
                f"PIB: {m.ee_window:.3f} | SNR: {m.roi_snr:.1f} | "
                f"曝光: {ev.exposure_ms:.2f}ms | 求解/合成/单轮: {ev.solve_ms:.0f}/{ev.compose_ms:.0f}/{ev.wall_ms:.0f}ms ({hz:.1f}Hz) | "
                f"饱和: {m.saturated_px}"
            )
            if ev.kind in ("target_switched", "round", "hold"):
                self._trend.append(m.target_pearson_roi, m.core_cv_bgsub, m.ee_window)
        if ev.message:
            if state == "fault":
                self._last_fault_message = str(ev.message)
            self._append_log(ev.message)

    def _release_worker(self) -> None:
        """等待后台线程真正退出后再释放引用，避免 QThread 在运行中被销毁。"""
        worker, self._worker = self._worker, None
        if isinstance(worker, QThread) and worker.isRunning():
            worker.wait(_CLOSE_WAIT_MS)

    def _on_finished(self, summary: dict[str, Any]) -> None:
        self._set_running_ui(False)
        state = str(summary.get("state", "stopped"))
        self._state_lbl.setText(f"状态：{_STATE_TEXT.get(state, state)}")
        self._append_log(f"会话结束: state={state}, rounds={summary.get('rounds', 0)}")
        self._release_worker()
        if state == "fault" and not self._closing:
            # 会话内部已捕获设备/运行异常并转成 fault 摘要，这里弹窗提示用户。
            err = str(
                summary.get("error")
                or self._last_fault_message
                or "会话运行故障，设备已由会话线程关闭。"
            )
            self._show_error_popup(err)

    def _on_failed(self, err: str) -> None:
        self._set_running_ui(False)
        self._state_lbl.setText("状态：故障")
        self._append_log(f"启动/运行失败: {err}")
        self._release_worker()
        if not self._closing:
            self._show_error_popup(err)

    def _show_error_popup(self, err: str) -> None:
        title, body = describe_device_error(err)
        QMessageBox.warning(self, title, body)

    def closeEvent(self, event) -> None:
        self._closing = True
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            if not self._worker.wait(_CLOSE_WAIT_MS):
                logger.warning("WS-OPMPC 工作线程未在 {} ms 内退出", _CLOSE_WAIT_MS)
        super().closeEvent(event)
