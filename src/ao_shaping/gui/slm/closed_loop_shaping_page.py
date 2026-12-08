"""实测闭环动态整形页（独立于开环 SLM 整形页）。

这一页与 :mod:`dynamic_shaping_page` 的区别只有一句话：**相位下一步往哪走，由 CCD
这一帧的实测形状决定，而不是由开环时间轴决定**。每轮严格串行地做
写相位 → 等稳定 → 取新帧 → 帧门禁 → 实测分数 → 决定接受或回滚。

安全约定
--------
* 页面构造时**绝不碰设备**。只有操作员点了「开始」并在确认框里确认后，才在专用
  worker 线程里打开 SLM/CCD；关窗时停线程、等线程、关设备。
* 默认「人工确认候选」：每轮算出候选并实测后停下来，操作员看完实测对比再点接受
  或拒绝。「自动接受」是显式开关，不是默认值。
* 帧门禁未通过的帧不允许被接受（核心层保证）；页面上把它标成红色并触发回滚。
* 模型预测分数与实测分数分列显示：预测只是"下一步的猜测"，绝不是接受依据。
* **transfer 在线适配默认关闭**。开启后必须填检查点、含 ``reference_start`` 与
  两轴 ``±ramp`` 的既有标定数据集、以及独立会话输出目录；三件套在占用设备之
  前只读校验，不合格就不开 SLM/CCD。训练/验证门槛由
  :class:`~closed_loop_shaping.AdaptationPolicy` 决定，页面不提供放宽入口。

适配的"在线"是累计样本 → warm-start 批量重拟合 → 独立验证晋级，不是逐帧更新：
单个 ``(phase, frame, exposure)`` 样本解不出几何与辐射标定（见
``tools/slm/transfer/fit.py`` 的 ``load_dataset`` 前置条件）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.slm.closed_loop_warm_start import load_warm_start
from ao_shaping.gui.slm.closed_loop_shaping import (
    AdaptationPolicy,
    ClosedLoopConfig,
    ClosedLoopRunner,
    LoopEvent,
    LoopState,
    LoopSummary,
    OnlineTransferAdapter,
    analysis_grid,
    describe_gate,
    load_slm_diffraction_efficiency,
    shaping_efficiency_report,
    target_field,
)

__all__ = ["ClosedLoopShapingPage"]

_STATE_TEXT: dict[LoopState, str] = {
    LoopState.IDLE: "空闲",
    LoopState.PREFLIGHT: "自检",
    LoopState.UPDATING: "计算候选",
    LoopState.MEASURING: "实测",
    LoopState.AWAITING_DECISION: "待确认",
    LoopState.PAUSED: "已暂停",
    LoopState.STOPPING: "停止中",
    LoopState.STOPPED: "已停止",
    LoopState.FAULT: "故障",
}

_DECISION_TEXT = {
    "baseline": "起点",
    "auto": "自动接受",
    "accept": "人工接受",
    "reject": "拒绝/回滚",
    "gate_fail": "门禁失败/回滚",
    None: "—",
}


def _spot_of(row: dict[str, Any]) -> np.ndarray | None:
    """取 manifest 行的实测光斑，口径与 ``transfer.fit.spot`` 一致。"""
    if "spot_xy" in row:
        values = row["spot_xy"]
    else:
        spot = row.get("spot")
        if not isinstance(spot, dict) or "centroid_x" not in spot or "centroid_y" not in spot:
            return None
        values = [spot["centroid_x"], spot["centroid_y"]]
    try:
        point = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if point.shape != (2,) or not np.isfinite(point).all():
        return None
    return point


class _RunnerSignals(QObject):
    """worker → GUI 的信号；payload 都是纯数据，不跨线程碰控件。"""

    event = Signal(object)  # LoopEvent
    finished = Signal(object)  # LoopSummary
    failed = Signal(str)


class _RunnerThread(QThread):
    """在专用线程里跑整场闭环；设备句柄只在这个线程里存活。"""

    def __init__(self, runner: ClosedLoopRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.signals = _RunnerSignals()
        self._runner = runner

    @property
    def runner(self) -> ClosedLoopRunner:
        return self._runner

    def run(self) -> None:  # pragma: no cover - 线程体，由离线测试驱动 runner 本身
        try:
            summary = self._runner.run()
        except Exception as exc:  # 线程里不能让异常静默消失
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(summary)


class ClosedLoopShapingPage(QWidget):
    """独立闭环页。所有昂贵/危险的东西都延迟到显式开始之后。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        bench_factory: Callable[..., Any] | None = None,
        forward_factory: Callable[[np.ndarray], Any] | None = None,
        adapter_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("实测闭环动态整形")
        self._bench_factory = bench_factory
        self._forward_factory = forward_factory
        self._adapter_factory = adapter_factory
        self._thread: _RunnerThread | None = None
        self._closing = False
        self._last_record: Any | None = None

        self._build_ui()
        self._set_controls_running(False)

    # -- 界面 -------------------------------------------------------------- #

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        title = QLabel("实测闭环动态整形 · CCD 误差驱动")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        root.addWidget(title)
        note = QLabel(
            "每轮：写相位 → 等稳定 → 取新帧 → 帧门禁 → 实测分数 → 接受/回滚。"
            "模型预测仅供观察；只有实测改善才会被接受。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        root.addWidget(note)

        status_row = QHBoxLayout()
        self._state_label = QLabel("状态：空闲")
        self._state_label.setObjectName("closedLoopState")
        status_row.addWidget(self._state_label)
        self._decision_hint = QLabel("")
        self._decision_hint.setWordWrap(True)
        status_row.addWidget(self._decision_hint, 1)
        root.addLayout(status_row)

        root.addWidget(self._build_params())
        root.addWidget(self._build_adaptation())

        control_row = QHBoxLayout()
        self._start_button = QPushButton("开始闭环…")
        self._start_button.setObjectName("closedLoopStart")
        self._start_button.clicked.connect(self.on_start)
        control_row.addWidget(self._start_button)
        self._accept_button = QPushButton("接受候选")
        self._accept_button.setObjectName("closedLoopAccept")
        self._accept_button.clicked.connect(self.on_accept)
        control_row.addWidget(self._accept_button)
        self._reject_button = QPushButton("拒绝并回滚")
        self._reject_button.setObjectName("closedLoopReject")
        self._reject_button.clicked.connect(self.on_reject)
        control_row.addWidget(self._reject_button)
        self._pause_button = QPushButton("暂停")
        self._pause_button.setObjectName("closedLoopPause")
        self._pause_button.clicked.connect(self.on_pause_resume)
        control_row.addWidget(self._pause_button)
        self._stop_button = QPushButton("停止")
        self._stop_button.setObjectName("closedLoopStop")
        self._stop_button.clicked.connect(self.on_stop)
        control_row.addWidget(self._stop_button)
        control_row.addStretch(1)
        root.addLayout(control_row)

        root.addWidget(self._build_efficiency_result())

        self._table = QTableWidget(0, 8)
        self._table.setHorizontalHeaderLabels(
            ["轮次", "门禁", "实测分数", "预测分数", "步长RMS", "窗口占比", "决定", "参考环均值"]
        )
        self._table.setObjectName("closedLoopRounds")
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        root.addWidget(self._table, 1)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(500)
        self._log.setObjectName("closedLoopLog")
        root.addWidget(self._log, 1)

        self._append_log("页面就绪，尚未打开任何设备。设置参数后点「开始闭环」。")

    def _build_params(self) -> QGroupBox:
        box = QGroupBox("运行参数")
        form = QFormLayout(box)

        self._span = QSpinBox()
        self._span.setRange(2, 120)
        self._span.setValue(4)
        form.addRow("分析窗口 span（半宽，步长 2px）", self._span)

        self._centre_x = QDoubleSpinBox()
        self._centre_x.setRange(0.0, 4096.0)
        self._centre_x.setValue(500.0)
        self._centre_y = QDoubleSpinBox()
        self._centre_y.setRange(0.0, 4096.0)
        self._centre_y.setValue(500.0)
        centre_row = QHBoxLayout()
        centre_row.addWidget(QLabel("x"))
        centre_row.addWidget(self._centre_x)
        centre_row.addWidget(QLabel("y"))
        centre_row.addWidget(self._centre_y)
        form.addRow("光斑中心（相机像素）", centre_row)

        self._half_width = QDoubleSpinBox()
        self._half_width.setRange(0.5, 60.0)
        self._half_width.setValue(2.0)
        self._half_height = QDoubleSpinBox()
        self._half_height.setRange(0.5, 60.0)
        self._half_height.setValue(2.0)
        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("宽"))
        shape_row.addWidget(self._half_width)
        shape_row.addWidget(QLabel("高"))
        shape_row.addWidget(self._half_height)
        form.addRow("目标矩形半宽/半高（px）", shape_row)

        self._grid_size = QSpinBox()
        self._grid_size.setRange(8, 1920)
        self._grid_size.setValue(1920)
        form.addRow("SLM 控制网格边长", self._grid_size)

        self._rounds = QSpinBox()
        self._rounds.setRange(1, 200)
        self._rounds.setValue(8)
        form.addRow("最大轮数", self._rounds)

        self._exposure_ms = QDoubleSpinBox()
        self._exposure_ms.setRange(0.1, 1000.0)
        self._exposure_ms.setValue(20.0)
        form.addRow("曝光（ms）", self._exposure_ms)

        # 环形参考区（能量类指标的第二通道）：内半径 0 = 不启用，所有能量类
        # 指标退化为旧口径；启用后门禁 low_signal 按「峰值 − 环均值」判。
        self._reference_inner_px = QSpinBox()
        self._reference_inner_px.setObjectName("closedLoopReferenceInnerPx")
        self._reference_inner_px.setRange(0, 4096)
        self._reference_inner_px.setValue(0)
        self._reference_inner_px.setToolTip(
            "0 级窗口外的环形参考区内半径（像素）；0 = 不启用参考环"
        )
        self._reference_outer_px = QSpinBox()
        self._reference_outer_px.setObjectName("closedLoopReferenceOuterPx")
        self._reference_outer_px.setRange(0, 8192)
        self._reference_outer_px.setValue(0)
        self._reference_outer_px.setToolTip("环形参考区外半径（像素）；0 = 不启用参考环")
        reference_ring_row = QHBoxLayout()
        reference_ring_row.addWidget(self._reference_inner_px)
        reference_ring_row.addWidget(self._reference_outer_px)
        form.addRow("参考环半径（内/外 px）", reference_ring_row)

        self._warm_start_edit = QLineEdit()
        self._warm_start_edit.setObjectName("closedLoopWarmStart")
        self._warm_start_edit.setPlaceholderText(
            "可选：上一次最优相位侧车目录（含 _optical_probe_best.npz，留空则零相位起步）"
        )
        self._warm_start_button = QPushButton("浏览…")
        self._warm_start_button.setObjectName("closedLoopWarmStartBrowse")
        self._warm_start_button.clicked.connect(self.on_browse_warm_start)
        warm_row = QHBoxLayout()
        warm_row.addWidget(self._warm_start_edit, 1)
        warm_row.addWidget(self._warm_start_button)
        form.addRow("热启动相位目录", warm_row)

        self._efficiency_ref_edit = QLineEdit()
        self._efficiency_ref_edit.setObjectName("closedLoopEfficiencyRef")
        self._efficiency_ref_edit.setPlaceholderText(
            "可选：衍射效率探针 summary.json（留空只报能量利用率）"
        )
        self._efficiency_ref_button = QPushButton("浏览…")
        self._efficiency_ref_button.clicked.connect(
            self.on_browse_efficiency_reference
        )
        efficiency_row = QHBoxLayout()
        efficiency_row.addWidget(self._efficiency_ref_edit, 1)
        efficiency_row.addWidget(self._efficiency_ref_button)
        form.addRow("SLM 衍射效率参照", efficiency_row)

        self._zero_order_dark_edit = QLineEdit()
        self._zero_order_dark_edit.setObjectName("closedLoopZeroOrderDark")
        self._zero_order_dark_edit.setPlaceholderText(
            "可选：同曝光暗帧 .npy（留空则不算搬走 0 级能量占比）"
        )
        self._zero_order_dark_button = QPushButton()
        self._zero_order_dark_button.setObjectName("closedLoopZeroOrderDarkBrowse")
        self._zero_order_dark_button.setToolTip("选择同曝光暗帧 .npy")
        self._zero_order_dark_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        self._zero_order_dark_button.clicked.connect(
            self.on_browse_zero_order_dark
        )
        dark_row = QHBoxLayout()
        dark_row.addWidget(self._zero_order_dark_edit, 1)
        dark_row.addWidget(self._zero_order_dark_button)
        form.addRow("同曝光暗帧（.npy，可选）", dark_row)

        self._zero_order_radius = QDoubleSpinBox()
        self._zero_order_radius.setObjectName("closedLoopZeroOrderRadius")
        self._zero_order_radius.setRange(1.0, 512.0)
        self._zero_order_radius.setDecimals(1)
        self._zero_order_radius.setSingleStep(1.0)
        self._zero_order_radius.setValue(16.0)
        self._zero_order_radius.setToolTip(
            "零级圆窗半径（相机像素）：以光斑中心为圆心，统计零级能量。"
        )
        form.addRow("零级窗半径（px）", self._zero_order_radius)

        self._auto_accept = QCheckBox("自动接受实测改善（默认关闭，需人工确认）")
        self._auto_accept.setChecked(False)
        form.addRow("", self._auto_accept)
        return box

    def _build_efficiency_result(self) -> QGroupBox:
        """完成态结果区：能量利用率、SLM 一级衍射效率与搬走 0 级能量占比。

        数字只在 :meth:`_on_finished` 里用该场闭环已落账的量填进来，这里不采集
        任何数据、不打开设备。参照留空时只报能量利用率；同曝光暗帧留空时
        搬走 0 级能量占比报"未计算"，不阻止也不重跑本场闭环。
        """
        box = QGroupBox(
            "整形结果 · 能量利用率 / SLM 一级衍射效率 / 搬走 0 级能量占比"
        )
        form = QFormLayout(box)

        self._eff_utilization_value = QLabel("—")
        self._eff_utilization_value.setObjectName("closedLoopEfficiencyUtilization")
        self._eff_utilization_value.setStyleSheet("font-size: 17px; font-weight: 600;")
        self._eff_utilization_value.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("能量利用率（目标窗口 / CCD 全帧）", self._eff_utilization_value)

        self._eff_round_value = QLabel("—")
        self._eff_round_value.setObjectName("closedLoopEfficiencyRound")
        form.addRow("来源轮次", self._eff_round_value)

        self._eff_slm_value = QLabel("未提供参照")
        self._eff_slm_value.setObjectName("closedLoopEfficiencySlm")
        form.addRow("SLM 一级衍射效率（探针实测）", self._eff_slm_value)

        self._eff_relative_value = QLabel("—")
        self._eff_relative_value.setObjectName("closedLoopEfficiencyRelative")
        self._eff_relative_value.setStyleSheet("font-size: 15px; font-weight: 600;")
        self._eff_relative_value.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("相对 SLM 效率（利用率 ÷ 衍射效率）", self._eff_relative_value)

        self._eff_status_label = QLabel("")
        self._eff_status_label.setObjectName("closedLoopEfficiencyStatus")
        self._eff_status_label.setWordWrap(True)
        form.addRow("", self._eff_status_label)

        caption = QLabel("相对 SLM 效率 = 目标窗口拿到一级可用光的几成，可超过 100%。")
        caption.setWordWrap(True)
        caption.setStyleSheet("color: #888;")
        form.addRow("", caption)

        self._eff_zero_removal_value = QLabel("—")
        self._eff_zero_removal_value.setObjectName("closedLoopZeroOrderRemoval")
        self._eff_zero_removal_value.setStyleSheet("font-size: 17px; font-weight: 600;")
        self._eff_zero_removal_value.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("搬走 0 级能量占比（(F0−G0)/F0）", self._eff_zero_removal_value)

        self._eff_zero_removal_status = QLabel("")
        self._eff_zero_removal_status.setObjectName("closedLoopZeroOrderRemovalStatus")
        self._eff_zero_removal_status.setWordWrap(True)
        form.addRow("", self._eff_zero_removal_status)

        zero_note = QLabel(
            "F0 = 平相位零级能量，G0 = 最优轮零级能量，二者来自同场闭环；"
            "暗帧须与整形帧同曝光。零级圆窗半径见运行参数。"
            "该占比既不等于能量利用率（整帧分母），也不等于 SLM 衍射效率（探针口径）。"
        )
        zero_note.setObjectName("closedLoopZeroOrderRemovalNote")
        zero_note.setWordWrap(True)
        zero_note.setStyleSheet("color: #888;")
        form.addRow("", zero_note)

        self._reset_efficiency_result()
        return box

    def _build_adaptation(self) -> QGroupBox:
        """transfer 在线适配的显式配置：检查点、会话输出目录、标定数据集。

        默认关闭。三个路径在勾选后就开始校验（只读，不建目录、不复制文件、
        不导入 torch），这样"缺哪一项"在占用设备之前就能看见。
        """
        box = QGroupBox("transfer 在线适配（默认关闭，不降低训练/验证门槛）")
        form = QFormLayout(box)

        self._adapt = QCheckBox("启用 transfer 在线适配")
        self._adapt.setChecked(False)
        self._adapt.toggled.connect(lambda _checked: self._refresh_adapt_status())
        form.addRow("", self._adapt)

        self._checkpoint_edit = QLineEdit()
        self._checkpoint_edit.setPlaceholderText("frozen_parameters.json 或其所在目录")
        self._checkpoint_edit.textChanged.connect(
            lambda _text: self._refresh_adapt_status()
        )
        self._checkpoint_button = QPushButton("浏览…")
        self._checkpoint_button.clicked.connect(self.on_browse_checkpoint)
        checkpoint_row = QHBoxLayout()
        checkpoint_row.addWidget(self._checkpoint_edit, 1)
        checkpoint_row.addWidget(self._checkpoint_button)
        form.addRow("检查点", checkpoint_row)

        self._session_dir_edit = QLineEdit()
        self._session_dir_edit.setPlaceholderText("本场采集与重拟合样本的输出目录")
        self._session_dir_edit.textChanged.connect(
            lambda _text: self._refresh_adapt_status()
        )
        self._session_dir_button = QPushButton("浏览…")
        self._session_dir_button.clicked.connect(self.on_browse_session_dir)
        session_row = QHBoxLayout()
        session_row.addWidget(self._session_dir_edit, 1)
        session_row.addWidget(self._session_dir_button)
        form.addRow("会话输出目录", session_row)

        self._source_dataset_edit = QLineEdit()
        self._source_dataset_edit.setPlaceholderText(
            "既有采集数据集：reference_start + x/y ±ramp 行"
        )
        self._source_dataset_edit.textChanged.connect(
            lambda _text: self._refresh_adapt_status()
        )
        self._source_dataset_button = QPushButton("浏览…")
        self._source_dataset_button.clicked.connect(self.on_browse_source_dataset)
        source_row = QHBoxLayout()
        source_row.addWidget(self._source_dataset_edit, 1)
        source_row.addWidget(self._source_dataset_button)
        form.addRow("标定数据集", source_row)

        self._span.valueChanged.connect(lambda _value: self._refresh_adapt_status())
        self._centre_x.valueChanged.connect(lambda _value: self._refresh_adapt_status())
        self._centre_y.valueChanged.connect(lambda _value: self._refresh_adapt_status())

        self._adapt_hint = QLabel("")
        self._adapt_hint.setWordWrap(True)
        form.addRow("", self._adapt_hint)

        policy = AdaptationPolicy()
        note = QLabel(
            "门槛仍由 AdaptationPolicy 决定：至少 "
            f"{policy.min_train_rows} 个训练行 + {policy.min_validation_rows} 个独立验证行，"
            f"且验证分数须优于在位检查点 {policy.promotion_margin} 才会晋级；"
            "样本不足时保持旧检查点、只报告原因。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        form.addRow("", note)

        self._refresh_adapt_status()
        return box

    # -- 适配路径 ---------------------------------------------------------- #

    def _adaptation_paths(self) -> tuple[str, str, str]:
        return (
            self._checkpoint_edit.text().strip(),
            self._session_dir_edit.text().strip(),
            self._source_dataset_edit.text().strip(),
        )

    def _adaptation_input_error(self) -> str | None:
        """只读校验适配三件套；返回第一条问题，全部合格返回 ``None``。

        门槛（训练/验证行数、验证分数）不在这里，也不因为这里通过而放宽：
        只检查"路径存在、检查点可读、数据集带 reference_start 与 x/y ±ramp"。
        """
        checkpoint_text, session_text, source_text = self._adaptation_paths()

        if not checkpoint_text:
            return "请填写 transfer 检查点（frozen_parameters.json 或其所在目录）。"
        checkpoint = Path(checkpoint_text).expanduser()
        if checkpoint.is_file():
            if checkpoint.suffix.lower() != ".json":
                return f"检查点文件应为 JSON：{checkpoint}"
            try:
                json.loads(checkpoint.read_text(encoding="utf-8"))
            # policy: 这是表单预检；异常文本原样拼进返回的错误串，操作员看得到失败原因，
            # 所以宽泛捕获不会让失败变成静默的通过。
            except Exception as exc:
                return f"检查点 JSON 读取失败：{exc}"
        elif checkpoint.is_dir():
            standalone = checkpoint / "frozen_parameters.json"
            if not standalone.is_file() and not (checkpoint / "config.json").is_file():
                return (
                    f"{checkpoint} 既没有 frozen_parameters.json，"
                    "也没有 config.json 检查点链。"
                )
            if standalone.is_file():
                try:
                    json.loads(standalone.read_text(encoding="utf-8"))
                # policy: 同上一条检查点预检；解析失败原样回报，不存在被吞掉的失败。
                except Exception as exc:
                    return f"frozen_parameters.json 读取失败：{exc}"
        else:
            return f"检查点不存在：{checkpoint}"

        if not session_text:
            return "请填写会话输出目录（本场采集与重拟合样本会写到这里）。"
        session = Path(session_text).expanduser()
        if session.exists() and not session.is_dir():
            return f"会话输出目录已被同名文件占用：{session}"
        if checkpoint.is_dir() and session.resolve() == checkpoint.resolve():
            return "会话输出目录不能与检查点目录相同：晋级检查点会被会话文件混杂。"
        if source_text and session.resolve() == Path(source_text).expanduser().resolve():
            return "会话输出目录不能与标定数据集相同：新样本会写进标定源。"

        if not source_text:
            return "请填写既有标定数据集（需含 reference_start 与 x/y ±ramp 行）。"
        source = Path(source_text).expanduser()
        if not source.is_dir():
            return f"标定数据集目录不存在：{source}"
        manifest = source / "manifest.json"
        if not manifest.is_file():
            return f"{source} 缺 manifest.json，不是采集数据集。"
        try:
            rows = json.loads(manifest.read_text(encoding="utf-8"))
        # policy: 数据集预检；解析失败的消息直接返回给操作员，不静默继续。
        except Exception as exc:
            return f"manifest.json 无法解析：{exc}"
        if not isinstance(rows, list):
            return "manifest.json 顶层必须是按行记录的 JSON 数组。"

        row_dicts = [row for row in rows if isinstance(row, dict)]
        if len(row_dicts) != len(rows):
            return "manifest.json 的每一行都必须是 JSON 对象。"
        labels = {str(row.get("label", "")) for row in row_dicts}
        if "reference_start" not in labels:
            return "标定数据集缺 reference_start 行：适配原点无从确定。"
        reference = next(
            row for row in row_dicts if row.get("label") == "reference_start"
        )
        if _spot_of(reference) is None:
            return "reference_start 行缺实测光斑（spot_xy 或 spot.centroid_x/y）：适配网格没有中心。"
        for axis in ("x", "y"):
            signs_by_period: dict[str, set[str]] = {}
            for label in labels:
                parts = label.split("_")
                if len(parts) == 4 and parts[0] == "ramp" and parts[1] == axis:
                    signs_by_period.setdefault(parts[2], set()).add(parts[3])
            if not any({"1", "-1"} <= found for found in signs_by_period.values()):
                return (
                    f"标定数据集缺 {axis} 轴 ±ramp 成对行"
                    "（同一 period 的 +1 与 -1 各一行）。"
                )

        usable = [
            row
            for row in row_dicts
            if row.get("label") in {"reference_start", "reference_end"}
            or str(row.get("label", "")).startswith(("ramp_", "probe_"))
        ]
        for row in usable:
            name = row.get("file")
            if not name:
                return f"manifest 行 {row.get('label')!r} 缺 file 字段。"
            if not (source / str(name)).is_file():
                return f"标定数据集缺载荷文件：{name}"
        return None

    def _reference_centre_warning(self) -> str | None:
        """分析窗口中心与数据集 reference_start 实测点不同心时给出提醒。

        预测网格由 ``transfer.fit.load_dataset`` 以 reference_start 的实测光斑
        为中心建立；闭环分析窗口却以操作员填的相机坐标为原点。两者不同心时，
        预测与实测量的不是同一块像素 —— 这是只靠"形状对得上"发现不了错位的地方。
        """
        _, _, source_text = self._adaptation_paths()
        if not source_text:
            return None
        try:
            rows = json.loads(
                (Path(source_text).expanduser() / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            reference = next(
                row for row in rows
                if isinstance(row, dict) and row.get("label") == "reference_start"
            )
            spot = _spot_of(reference)
        # policy: 这是「提示型」检查——读不到数据集里的 reference_start 只是没有可提示的
        # 内容，返回 None 让检查静默跳过；它不产出任何实验数值，跳过不会让数字变错。
        except Exception:
            return None
        if spot is None:
            return None
        centre = np.array([self._centre_x.value(), self._centre_y.value()], dtype=float)
        offset = float(np.hypot(*(spot - centre)))
        if offset <= 1.0:
            return None
        return (
            f"注意：光斑中心 ({centre[0]:.0f}, {centre[1]:.0f}) 与数据集 reference_start "
            f"实测点 ({spot[0]:.0f}, {spot[1]:.0f}) 相差 {offset:.1f} px。预测网格以实测点"
            "为中心，分析窗口与它不同心会让预测与实测错位。"
        )

    def _refresh_adapt_status(self) -> None:
        """把适配是否可用、还缺什么，就地显示在配置组里。"""
        if not self._adapt.isChecked():
            self._adapt_hint.setText("未启用：闭环只做实测接受/回滚，不训练 transfer 模型。")
            self._adapt_hint.setStyleSheet("color: #888;")
            return
        if self._adapter_factory is not None:
            self._adapt_hint.setText(
                "已启用：适配器由注入的工厂构造（测试或自定义接入），跳过路径校验。"
            )
            self._adapt_hint.setStyleSheet("color: #888;")
            return
        problem = self._adaptation_input_error()
        if problem:
            self._adapt_hint.setText(f"路径未通过校验：{problem}")
            self._adapt_hint.setStyleSheet("color: #c0392b;")
            return
        hint = (
            f"路径校验通过：分析窗口 span={self._span.value()}（与适配共用），"
            "开始时把标定行复制进会话目录；训练/验证门槛不变。"
        )
        warning = self._reference_centre_warning()
        if warning:
            self._adapt_hint.setText(f"{hint}\n{warning}")
            self._adapt_hint.setStyleSheet("color: #b26a00;")
            return
        self._adapt_hint.setText(hint)
        self._adapt_hint.setStyleSheet("color: #2e7d32;")

    def _make_adapter(self, xy: np.ndarray) -> Any:
        """构造适配器：注入的工厂优先；默认路径构造真实 OnlineTransferAdapter。

        真实构造只复制标定行到会话目录（stdlib 的 JSON/文件操作），torch 仍要
        等到 worker 里第一次 ``refit`` / ``forward`` 才导入。
        """
        if self._adapter_factory is not None:
            return self._adapter_factory(xy)
        checkpoint, session_dir, source_dataset = self._adaptation_paths()
        adapter = OnlineTransferAdapter(
            checkpoint=checkpoint,
            session_dir=session_dir,
            span=self._span.value(),
            source_dataset=source_dataset,
        )
        if not adapter.seeded:
            # 适配是操作员显式启用的：开场标定没接上就不该悄悄降级成"只做实测"。
            raise RuntimeError(adapter.seed_error or "开场标定不可用，适配无法建立")
        return adapter

    # -- 文件选择 ---------------------------------------------------------- #

    def on_browse_checkpoint(self) -> None:
        start = self._checkpoint_edit.text().strip() or str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self, "选择 transfer 检查点", start, "检查点 (*.json);;所有文件 (*)"
        )
        if chosen:
            self._checkpoint_edit.setText(chosen)

    def on_browse_session_dir(self) -> None:
        start = self._session_dir_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择会话输出目录", start)
        if chosen:
            self._session_dir_edit.setText(chosen)

    def on_browse_source_dataset(self) -> None:
        start = self._source_dataset_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择既有标定数据集", start)
        if chosen:
            self._source_dataset_edit.setText(chosen)

    def on_browse_warm_start(self) -> None:
        start = self._warm_start_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择最优相位侧车目录", start)
        if chosen:
            self._warm_start_edit.setText(chosen)

    def on_browse_efficiency_reference(self) -> None:
        start = self._efficiency_ref_edit.text().strip() or str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择 SLM 衍射效率探针 summary.json",
            start,
            "探针 summary (summary.json);;所有文件 (*)",
        )
        if chosen:
            self._efficiency_ref_edit.setText(chosen)

    def on_browse_zero_order_dark(self) -> None:
        start = self._zero_order_dark_edit.text().strip() or str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择同曝光暗帧 .npy",
            start,
            "NumPy 数组 (*.npy);;所有文件 (*)",
        )
        if chosen:
            self._zero_order_dark_edit.setText(chosen)

    # -- 控件动作 ---------------------------------------------------------- #

    def on_start(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        xy = analysis_grid(
            (self._centre_x.value(), self._centre_y.value()), self._span.value()
        )
        target = target_field(
            xy,
            centre_xy=(self._centre_x.value(), self._centre_y.value()),
            half_width=self._half_width.value(),
            half_height=self._half_height.value(),
        )
        grid_size = self._grid_size.value()
        ring_inner = self._reference_inner_px.value()
        ring_outer = self._reference_outer_px.value()
        if (ring_inner > 0) != (ring_outer > 0) or (
            ring_inner > 0 and ring_outer <= ring_inner
        ):
            # 与 ClosedLoopConfig 同一条契约，在占用设备之前先拦住。
            problem = (
                "参考环半径须成对填写，且外半径大于内半径；"
                "两者都填 0 表示不启用参考通道。"
            )
            self._append_log(f"参考环配置未通过校验，未占用设备：{problem}")
            QMessageBox.warning(self, "参考环配置未通过校验", problem)
            return
        start_phase = np.zeros((grid_size, grid_size))
        warm = None
        warm_dir = self._warm_start_edit.text().strip()
        if warm_dir:
            loaded = load_warm_start(warm_dir, grid_size=grid_size)
            if loaded.ok:
                warm = loaded.warm_start
                start_phase = np.array(warm.phase, copy=True)
                self._append_log(
                    f"热启动相位：{loaded.reason}；{warm.as_dict()}"
                )
            else:
                # 侧车不可用不阻止开环：按零相位起步，并把原因留在日志里。
                self._append_log(f"热启动未启用：{loaded.reason}")
        config = ClosedLoopConfig(
            xy=xy,
            target=target,
            start_phase=start_phase,
            warm_start=warm,
            max_rounds=self._rounds.value(),
            candidate_policy="auto" if self._auto_accept.isChecked() else "confirm",
            adapt=self._adapt.isChecked(),
            exposure_ms=self._exposure_ms.value(),
            reference_inner_px=ring_inner,
            reference_outer_px=ring_outer,
        )

        # 适配配置在**占用设备之前**校验：缺检查点/会话目录/标定数据集时
        # 直接停在这里，而不是先开 SLM/CCD 再在 worker 里报错。
        if config.adapt and self._adapter_factory is None:
            problem = self._adaptation_input_error()
            if problem:
                self._refresh_adapt_status()
                self._append_log(f"适配配置未通过校验，未占用设备：{problem}")
                QMessageBox.warning(self, "适配配置未通过校验", problem)
                return

        confirm_text = (
            "闭环将独占 SLM 与 CCD，期间请勿启动其他占用同一设备的进程。\n"
            f"最多 {config.max_rounds} 轮，曝光 {config.exposure_ms} ms。"
        )
        if config.adapt and self._adapter_factory is None:
            session = self._session_dir_edit.text().strip()
            confirm_text += (
                f"\n已启用 transfer 适配：标定行与会话样本都会写进 {session}。"
            )
        confirm_text += "确认开始？"
        reply = QMessageBox.question(
            self,
            "确认占用设备",
            confirm_text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self._append_log("已取消：未打开任何设备。")
            return

        try:
            # 先建适配器（只碰文件），再开设备：标定接不上时不该已经占着 SLM/CCD。
            adapter = self._make_adapter(xy) if config.adapt else None
            bench = self._make_bench()
            forward = None
            if self._forward_factory is not None:
                forward = self._forward_factory(xy)
            runner = ClosedLoopRunner(
                bench, config=config, forward=forward, adapter=adapter,
                on_event=self._on_runner_event,
            )
        except Exception as exc:  # 构造失败要给用户可读结论
            self._append_log(f"初始化失败（未开始）：{exc}")
            QMessageBox.warning(self, "无法开始", str(exc))
            return

        self._thread = _RunnerThread(runner, self)
        self._thread.signals.event.connect(self._on_event)
        self._thread.signals.finished.connect(self._on_finished)
        self._thread.signals.failed.connect(self._on_failed)
        self._set_controls_running(True)
        self._clear_rounds()
        self._append_log("已确认设备占用，闭环开始。")
        self._thread.start()

    def _make_bench(self) -> Any:
        if self._bench_factory is not None:
            return self._bench_factory()
        from ao_shaping.gui.slm.closed_loop_bench import HardwareBench

        return HardwareBench(exposure_ms=self._exposure_ms.value())

    def on_accept(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.runner.request_accept()

    def on_reject(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.runner.request_reject()

    def on_pause_resume(self) -> None:
        if self._thread is None or not self._thread.isRunning():
            return
        runner = self._thread.runner
        if runner.state is LoopState.PAUSED:
            runner.request_resume()
            self._pause_button.setText("暂停")
        else:
            runner.request_pause()
            self._pause_button.setText("继续")

    def on_stop(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.runner.request_stop()

    # -- 事件渲染 ---------------------------------------------------------- #

    def _on_runner_event(self, event: LoopEvent) -> None:
        """worker 线程调用：只往 Qt 信号里塞数据。"""
        thread = self._thread
        if thread is not None:
            thread.signals.event.emit(event)

    def _on_event(self, event: LoopEvent) -> None:
        if event.state is not None:
            self._state_label.setText(
                f"状态：{_STATE_TEXT.get(event.state, event.state.value)}"
            )
        if event.kind == "round":
            self._append_round(event.payload)
        elif event.kind == "bench":
            self._append_log(f"设备：{event.payload}")
        elif event.kind == "awaiting_decision":
            self._decision_hint.setText(
                f"第 {event.payload.round_index} 轮实测分数 "
                f"{event.payload.measured_score:.4f}，请确认接受或拒绝。"
            )
            self._append_log(f"第 {event.payload.round_index} 轮等待人工确认。")
        elif event.kind == "adaptation":
            self._append_log(
                f"transfer 适配：{event.payload.status} — {event.payload.detail}"
            )
        elif event.kind == "warm_start":
            self._append_log(f"热启动判比：{event.payload}")
        elif event.kind == "log":
            self._append_log(str(event.payload))
        elif event.kind == "state":
            self._append_log(str(event.payload))

    def _append_round(self, record: Any) -> None:
        self._last_record = record
        row = self._table.rowCount()
        self._table.insertRow(row)
        values = [
            str(record.round_index),
            "通过" if record.gate.ok else describe_gate(record.gate),
            f"{record.measured_score:.4f}" if record.measured_score is not None else "—",
            f"{record.predicted_score:.4f}" if record.predicted_score is not None else "—",
            f"{record.phase_step_rms:.4f}" if record.phase_step_rms is not None else "—",
            f"{record.window_fraction:.4f}" if record.window_fraction is not None else "—",
            _DECISION_TEXT.get(record.decision, str(record.decision)),
            f"{record.reference_mean:.2f}"
            if record.reference_mean is not None
            else "—",
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            if not record.gate.ok or record.decision == "gate_fail":
                item.setForeground(Qt.GlobalColor.red)
            self._table.setItem(row, col, item)
        self._table.scrollToBottom()

    def _on_finished(self, summary: LoopSummary) -> None:
        self._state_label.setText(f"状态：{_STATE_TEXT.get(summary.state, summary.state.value)}")
        self._set_controls_running(False)
        self._decision_hint.clear()
        self._append_log(f"闭环结束（{summary.state.value}）：{summary.reason}")
        self._show_shaping_efficiency(summary)
        self._clear_thread()

    # -- 完成态能量利用率 -------------------------------------------------- #

    def _efficiency_reference_path(self) -> str:
        return self._efficiency_ref_edit.text().strip()

    def _read_efficiency_reference(self) -> tuple[dict[str, Any] | None, str | None]:
        """读可选的 SLM 衍射效率参照；返回 ``(探针结果, 失败原因)``，从不抛异常。

        完成态只做只读解析，不打开设备、不重新采集。读不出来只是少一项对比，
        本场能量利用率仍要照常报出来。
        """
        text = self._efficiency_reference_path()
        if not text:
            return None, None
        try:
            reference = load_slm_diffraction_efficiency(text)
        # policy: 参照是可选对比项，读取失败必须留在结果区与日志里，同时保住本场
        # 能量利用率；所以宽泛捕获，并把异常文本原样交给操作员。
        except Exception as exc:
            detail = str(exc).strip()
            if isinstance(exc, KeyError):
                detail = f"summary.json 缺少字段 {detail}"
            return None, detail or type(exc).__name__
        return reference, None

    def _read_zero_order_dark(self) -> tuple[np.ndarray | None, str | None]:
        """只读加载同曝光暗帧；返回 ``(暗帧, 失败原因)``，从不抛异常。

        完成态才读，且不采集、不打开设备。暗帧是可选项：留空时整条
        "搬走 0 级能量占比" 不计算，但能量利用率照常报出。
        """
        text = self._zero_order_dark_edit.text().strip()
        if not text:
            return None, None
        try:
            dark = np.load(text, allow_pickle=False)
        # policy: 暗帧只是可选的补充指标，读不出来要留在结果区与日志里，同时
        # 保住本场能量利用率；所以宽泛捕获，并把异常文本原样交给操作员。
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            return None, f"同曝光暗帧读取失败：{detail}"
        dark = np.asarray(dark)
        if dark.ndim != 2:
            return None, f"同曝光暗帧须为 2D 数组（实际 {dark.ndim} 维）"
        if not np.issubdtype(dark.dtype, np.number):
            return None, f"同曝光暗帧须为数值数组（实际 {dark.dtype}）"
        if not np.all(np.isfinite(dark)):
            return None, "同曝光暗帧含非有限值，未计算搬走 0 级能量占比"
        return dark.astype(np.float64, copy=False), None

    def _show_shaping_efficiency(self, summary: LoopSummary) -> None:
        reference, reference_error = self._read_efficiency_reference()
        efficiency = (
            float(reference["efficiency"]) if reference is not None else None
        )
        dark, dark_error = self._read_zero_order_dark()
        # 缺暗帧时三个零级参数一起传 None：没有暗帧就没有可扣除的底噪基线，
        # 单独给中心/半径只会让核心误以为可以做同场扣除。
        report = shaping_efficiency_report(
            summary,
            slm_diffraction_efficiency=efficiency,
            zero_order_dark=dark,
            zero_order_center_xy=(
                (self._centre_x.value(), self._centre_y.value())
                if dark is not None
                else None
            ),
            zero_order_radius_px=(
                float(self._zero_order_radius.value()) if dark is not None else None
            ),
        )
        if dark_error is not None:
            # 暗帧读取失败是可选项的问题：留在结果区与日志，但既有利用率照常渲染。
            report = dict(report)
            report["zero_order_removal"] = None
            report["zero_order_removal_error"] = dark_error
        self._render_efficiency_report(
            report, reference=reference, reference_error=reference_error
        )

    @staticmethod
    def _describe_reference(reference: dict[str, Any]) -> str:
        """一行说明用的是哪份探针结果：闪耀级、灰度深度、采集时间。"""
        order = reference.get("blaze_order") or "—"
        gray = reference.get("gray_depth")
        gray_text = "—" if gray is None else str(gray)
        stamp = reference.get("timestamp_utc") or "—"
        return f"参照探针：闪耀级 {order}，灰度 {gray_text}，采集于 {stamp}"

    @staticmethod
    def _describe_zero_order_removal(removal: dict[str, Any]) -> str:
        """F0/G0/R/零级圆窗一行说明；缺字段时逐项退化为 ``—``，不伪造数字。

        ``R`` 是搬走的能量 ``F0−G0``（与核心 ``removed_zero_energy`` 同义），
        **不是**零级圆窗半径；半径单独以「零级圆窗半径」标出。
        """
        flat_zero = removal.get("flat_zero_energy")
        shaped_zero = removal.get("shaped_zero_energy")
        removed_zero = removal.get("removed_zero_energy")
        radius_px = removal.get("radius_px")
        center_x = removal.get("center_x")
        center_y = removal.get("center_y")
        flat_text = "—" if flat_zero is None else f"{float(flat_zero):.6g}"
        shaped_text = "—" if shaped_zero is None else f"{float(shaped_zero):.6g}"
        removed_text = "—" if removed_zero is None else f"{float(removed_zero):.6g}"
        radius_text = "—" if radius_px is None else f"{float(radius_px):.1f}px"
        reference_ratio = removal.get("reference_ratio")
        ratio_text = (
            "—" if reference_ratio is None else f"{float(reference_ratio):.4f}"
        )
        if center_x is None or center_y is None:
            center_text = "—"
        else:
            center_text = f"({float(center_x):.1f}, {float(center_y):.1f})"
        return (
            f"F0={flat_text}，G0={shaped_text}，R={removed_text}"
            "（F0−G0，零级圆窗能量计数），"
            f"参考环折算={ratio_text}，"
            f"零级圆窗半径={radius_text}，圆窗中心={center_text}"
        )

    def _render_efficiency_report(
        self,
        report: dict[str, Any],
        *,
        reference: dict[str, Any] | None,
        reference_error: str | None,
    ) -> None:
        """只渲染，不判定：相对 SLM 效率可以超过 100%。"""
        utilization = report.get("window_fraction")
        round_index = report.get("round_index")
        parts: list[str] = []

        if utilization is None:
            self._eff_utilization_value.setText("无有效轮次，未计算能量利用率")
            self._eff_round_value.setText("—")
            parts.append("能量利用率：无有效轮次，未计算能量利用率")
        else:
            percent = 100.0 * float(utilization)
            self._eff_utilization_value.setText(f"{percent:.1f}%")
            self._eff_round_value.setText(
                f"第 {round_index} 轮" if round_index is not None else "—"
            )
            prefix = f"能量利用率 {percent:.1f}%"
            parts.append(
                f"{prefix}（第 {round_index} 轮）" if round_index is not None else prefix
            )

        relative = report.get("relative_to_slm")
        if reference_error is not None:
            self._eff_slm_value.setText("—")
            self._eff_relative_value.setText("—")
            self._eff_status_label.setText(
                f"SLM 衍射效率参照读取失败：{reference_error}"
            )
            self._eff_status_label.setStyleSheet("color: #b3261e;")
            parts.append(f"SLM 衍射效率参照读取失败：{reference_error}")
        elif reference is None:
            self._eff_slm_value.setText("未提供参照")
            self._eff_relative_value.setText("—")
            self._eff_status_label.setText(
                "未提供 SLM 衍射效率参照 summary.json，只报告能量利用率。"
            )
            self._eff_status_label.setStyleSheet("color: #888;")
        else:
            efficiency_percent = 100.0 * float(reference["efficiency"])
            self._eff_slm_value.setText(f"{efficiency_percent:.1f}%")
            self._eff_status_label.setText(self._describe_reference(reference))
            self._eff_status_label.setStyleSheet("color: #888;")
            if relative is None:
                self._eff_relative_value.setText("—")
                parts.append(f"SLM 一级衍射效率 {efficiency_percent:.1f}%")
            else:
                relative_percent = 100.0 * float(relative)
                self._eff_relative_value.setText(f"{relative_percent:.1f}%")
                parts.append(
                    f"SLM 一级衍射效率 {efficiency_percent:.1f}%，"
                    f"相对 SLM 效率 {relative_percent:.1f}%"
                    "（目标窗口拿到一级可用光的几成，可超过 100%）"
                )

        removal = report.get("zero_order_removal")
        removal_error = report.get("zero_order_removal_error")
        if removal is None:
            reason = removal_error or "未提供同曝光暗帧，未计算搬走 0 级能量占比"
            self._eff_zero_removal_value.setText("未计算")
            self._eff_zero_removal_status.setText(reason)
            self._eff_zero_removal_status.setStyleSheet("color: #888;")
            parts.append(f"搬走 0 级能量占比：{reason}")
        else:
            ratio = removal.get("removed_over_flat_zero")
            if ratio is None or not np.isfinite(float(ratio)):
                self._eff_zero_removal_value.setText("未计算")
                self._eff_zero_removal_status.setText(
                    "零级窗口能量无效，未计算搬走 0 级能量占比"
                )
                self._eff_zero_removal_status.setStyleSheet("color: #888;")
                parts.append("搬走 0 级能量占比：零级窗口能量无效，未计算")
            else:
                percent = 100.0 * float(ratio)
                self._eff_zero_removal_value.setText(f"{percent:.2f}%")
                detail = self._describe_zero_order_removal(removal)
                self._eff_zero_removal_value.setToolTip(
                    "搬走 0 级能量占比 = (F0−G0)/F0；"
                    + detail
                    + "。F0 来自平相位帧、G0 来自最优轮，同场闭环同曝光；"
                    "口径与能量利用率（整帧分母）、SLM 衍射效率（探针口径）不同。"
                )
                self._eff_zero_removal_status.setText(detail)
                self._eff_zero_removal_status.setStyleSheet("color: #888;")
                parts.append(
                    f"搬走 0 级能量占比 {percent:.2f}%（{detail}）"
                )

        self._append_log("整形结果：" + "；".join(parts) + "。")

    def _reset_efficiency_result(self) -> None:
        """清回"尚未计算"：换一场闭环时不残留上一场的数字。"""
        self._eff_utilization_value.setText("—")
        self._eff_round_value.setText("—")
        self._eff_slm_value.setText("未提供参照")
        self._eff_relative_value.setText("—")
        self._eff_status_label.setText(
            "尚未产生结果：闭环结束后显示本场最优轮的能量利用率。"
        )
        self._eff_status_label.setStyleSheet("color: #888;")
        self._eff_zero_removal_value.setText("—")
        self._eff_zero_removal_value.setToolTip("")
        self._eff_zero_removal_status.setText(
            "搬走 0 级能量占比：留空同曝光暗帧时不可计算，闭环结束仍会报能量利用率。"
        )
        self._eff_zero_removal_status.setStyleSheet("color: #888;")

    def _on_failed(self, message: str) -> None:
        self._state_label.setText("状态：故障")
        self._set_controls_running(False)
        self._append_log(f"闭环异常：{message}")
        self._reset_efficiency_result()
        QMessageBox.warning(self, "闭环异常", message)
        self._clear_thread()

    def _set_controls_running(self, running: bool) -> None:
        for widget in (
            self._start_button, self._accept_button, self._reject_button,
            self._pause_button, self._stop_button,
        ):
            widget.setEnabled(running if widget is not self._start_button else not running)
        # 适配路径与开关只在两场闭环之间可改：跑起来后换会话目录会让样本写错地方。
        for widget in (
            self._adapt, self._checkpoint_edit, self._checkpoint_button,
            self._session_dir_edit, self._session_dir_button,
            self._source_dataset_edit, self._source_dataset_button,
            self._warm_start_edit, self._warm_start_button,
            self._reference_inner_px, self._reference_outer_px,
            self._efficiency_ref_edit, self._efficiency_ref_button,
            self._zero_order_dark_edit, self._zero_order_dark_button,
            self._zero_order_radius,
        ):
            widget.setEnabled(not running)
        self._pause_button.setText("暂停")

    def _clear_rounds(self) -> None:
        self._table.setRowCount(0)
        self._decision_hint.clear()
        self._reset_efficiency_result()

    def _append_log(self, text: str) -> None:
        self._log.appendPlainText(text)

    def _clear_thread(self) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.deleteLater()

    def closeEvent(self, event: Any) -> None:  # Qt 命名
        self._closing = True
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.runner.request_stop()
            thread.wait(5000)
        super().closeEvent(event)
