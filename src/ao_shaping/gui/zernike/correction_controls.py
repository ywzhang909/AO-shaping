"""WFS 校正 SLM 页面的控件搭建与参数读取（PySide6 混入类）。

:class:`CorrectionControlsMixin` 负责参数表单、tooltip 说明、结果与预览面板布局，
以及从控件读取 :class:`CorrectionRunConfig`；不导入驱动、不打开设备。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.zernike.correction_config import (
    REPO_ROOT,
    STAGE_LABELS,
    WFS_EXPOSURE_SAFETY_MAX_MS,
    CorrectionRunConfig,
)
from ao_shaping.gui.zernike.correction_preview import (
    MatrixHeatmapWidget,
    PhasePreviewWidget,
    RMSHistoryPlot,
    ZernikeCoefficientsWidget,
)

_ROW_TIPS: dict[str, str] = {
    "阶段": "最近一次运行所选的流程阶段。",
    "纯平参考": "阶段 1 建立的 SLM 纯 0 相位用户参考下，WFS 实测纯平波前的 RMS 与 PV（λ）。",
    "平整度判定": "纯平参考 RMS 是否低于设定的 RMS 容差；超阈值时参考可能受噪声或光路漂移影响。",
    "中心偏移": "阶段 1 标定得到的 SLM 光束中心平移量 shift_x/shift_y（像素）。",
    "响应矩阵": "响应矩阵行列数、统一矩阵半径与扫描阶段被剔除的测量点数。",
    "条件数": "所选响应矩阵的有效条件数（仅统计非零列，最大与最小奇异值之比）："
    "越小矩阵越易求逆；过大时闭环对测量噪声与模式串扰更敏感。",
    "RMS 前 → 后": "闭环校正前基线与最佳迭代的残余波前 RMS（λ），平面整平时括号内为相对改善百分比。",
    "最佳轮次": "非零目标按系数误差最小选择最佳轮次，平面整平按实测RMS最小选择。",
    "残余 PV": "最佳迭代轮次的残余波前峰谷值（λ）。",
    "目标误差": "闭环结束时的 Zernike 系数与目标系数之差在非 piston 项（DLL 2..66，单位 λ）上的 L2 范数；未指定的目标项按 0 计入，平面整平时此行留空。实测残余波前 RMS 仍见「RMS 前 → 后」一行。",
    "矫正系数": "最佳迭代下非零的 Zernike 矫正系数项数（DLL 顺序，单位 λ）。",
    "复原口径": "一键复原时使用的 SLM 编号、工作波长与 Zernike 半径（来自 sidecar）。",
    "相位范围": "复原 CSV 中弧度相位的最小值与最大值。",
    "复原状态": "一键复原最佳矫正相位的执行结果（是否已下发并保存配置）。",
    "硬件写入": "本次流程实际下发 SLM 的次数，以及因内容连续相同而跳过的重复写入次数。",
    "错误": "本次流程失败的原因；参数错误会在打开设备前直接返回。",
    "报告文件": "本次运行落盘的 JSON 报告路径，包含设备参数、阶段结果与运行日志。",
}

_WAVEFRONT_ROW_TIPS: dict[str, str] = {
    "实时波前": "一键复原完成后真机实时采集的 WFS 残余波前 RMS 与 PV（λ，内部参考口径）。",
    "离线上次": "最近一次实测基线保存的复原后残余波前 RMS 与 PV（λ），作为离线对照。",
    "差值对比": "实时波前相对离线上次测量的差值（实时 − 离线）与相对变化百分比。",
    "采集状态": "复原后实时 WFS 采集状态、曝光时间与平均帧数；失败时给出弹窗提示。",
}

_MATRIX_INFO_TIP = (
    "已选响应矩阵的摘要：行列数（行 = WFS 系数项，列 = SLM 校正模式）、"
    "统一半径与中心偏移；切换下拉列表项或刷新后更新。"
)
_MATRIX_EMPTY_INFO = "尚未选择已保存的响应矩阵；可点击「刷新列表」重新扫描。"


class CorrectionControlsMixin:
    """页面控件搭建与配置读取（由 ``WFSCorrectionPage`` 混入使用）。"""

    _editors: list[QWidget]
    _result_labels: dict[str, QLabel]
    _wavefront_labels: dict[str, QLabel]
    matrix_combo: QComboBox
    matrix_refresh_btn: QPushButton
    matrix_info_label: QLabel
    matrix_heatmap: MatrixHeatmapWidget
    auto_exposure_btn: QPushButton

    # ── 控件辅助 ──
    def _label(self, text: str, tip: str) -> QLabel:
        label = QLabel(text, self)
        label.setToolTip(tip)
        return label

    def _group(self, title: str, tip: str) -> QGroupBox:
        group = QGroupBox(title, self)
        group.setToolTip(tip)
        return group

    def _row_indices(
        self, form: QFormLayout, widgets: list[QWidget]
    ) -> list[int]:
        """取表单中指定字段控件所在行号，供折叠高级项使用。"""
        rows: list[int] = []
        for widget in widgets:
            row, _role = form.getWidgetPosition(widget)
            if row >= 0:
                rows.append(row)
        return rows

    def _add_advanced_toggle(
        self,
        group: QGroupBox,
        form: QFormLayout,
        widgets: list[QWidget],
        *,
        title: str = "展开高级参数",
    ) -> QPushButton:
        """在参数组末尾添加折叠开关；低频参数默认收起。"""
        rows = self._row_indices(form, widgets)
        button = QPushButton(f"▸ {title}", group)
        button.setCheckable(True)
        button.setChecked(False)
        button.setToolTip(
            "展开或收起本组中不常改动的参数项；已改数值会保留，不会重置。"
        )

        def apply(expanded: bool) -> None:
            for row in rows:
                form.setRowVisible(row, expanded)
            button.setText(
                f"▾ 收起{title.removeprefix('展开')}"
                if expanded
                else f"▸ {title}"
            )

        button.toggled.connect(apply)
        form.addRow(button)
        apply(False)
        self._advanced_toggles.append(button)
        return button

    def _int_spin(
        self,
        minimum: int,
        maximum: int,
        value: int,
        tip: str,
        *,
        suffix: str = "",
    ) -> QSpinBox:
        spin = QSpinBox(self)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        if suffix:
            spin.setSuffix(suffix)
        spin.setToolTip(tip)
        edit = spin.lineEdit()
        if edit is not None:
            edit.setToolTip(tip)
        self._editors.append(spin)
        return spin

    def _dbl_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        decimals: int,
        step: float,
        tip: str,
        *,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self)
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        if suffix:
            spin.setSuffix(suffix)
        spin.setToolTip(tip)
        edit = spin.lineEdit()
        if edit is not None:
            edit.setToolTip(tip)
        self._editors.append(spin)
        return spin

    def _line_edit(self, text: str, tip: str, *, placeholder: str = "") -> QLineEdit:
        edit = QLineEdit(text, self)
        if placeholder:
            edit.setPlaceholderText(placeholder)
        edit.setToolTip(tip)
        self._editors.append(edit)
        return edit

    def _checkbox(self, text: str, checked: bool, tip: str) -> QCheckBox:
        box = QCheckBox(text, self)
        box.setChecked(checked)
        box.setToolTip(tip)
        self._editors.append(box)
        return box

    def _dir_row(self, edit: QLineEdit, button_text: str, tip: str) -> QWidget:
        row = QWidget(self)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(edit, 1)
        button = QPushButton(button_text, row)
        button.setToolTip(tip)
        button.clicked.connect(lambda _checked=False: self._browse_dir(edit))
        layout.addWidget(button)
        return row

    def _browse_dir(self, edit: QLineEdit) -> None:
        start = edit.text().strip() or str(REPO_ROOT)
        directory = QFileDialog.getExistingDirectory(self, "选择目录", start)
        if directory:
            edit.setText(directory)

    def _build_ui(self) -> None:
        defaults = CorrectionRunConfig()
        self._advanced_toggles: list[QPushButton] = []
        self._wavefront_labels: dict[str, QLabel] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QHBoxLayout()
        self.title_label = QLabel("WFS 校正 SLM", self)
        title_font = self.title_label.font()
        title_font.setPointSizeF(title_font.pointSizeF() + 4.0)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.title_label.setToolTip(
            "Zernike 模式法波前校正：定标与纯平参考、响应矩阵扫描、"
            "闭环校正与离线预览；设备只在确认后打开。"
        )
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.dvi_label = QLabel("内存模式 · DVI 禁用", self)
        self.dvi_label.setToolTip(
            "SLM 固定以内存模式（video_mode=0）打开；DVI 模式已禁用，"
            "避免 open() 长时间挂起。"
        )
        self.dvi_label.setStyleSheet("QLabel { color: #5b6470; padding: 2px 8px; }")
        header.addWidget(self.dvi_label)
        self.status_label = QLabel("空闲", self)
        self.status_label.setToolTip(
            "当前流程状态（空闲 / 运行中 / 完成 / 失败）；"
            "运行中关闭页面会被阻止，等待流程结束并释放设备。"
        )
        header.addWidget(self.status_label)
        root.addLayout(header)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setToolTip(
            "后台流程进度：按阶段推进；长步骤期间可能停留在当前阶段，"
            "完成后恢复空闲。"
        )
        progress_row.addWidget(self.progress_bar, 1)
        self.progress_label = QLabel("就绪", self)
        self.progress_label.setToolTip("当前后台流程所处阶段的文本描述。")
        self.progress_label.setMinimumWidth(120)
        progress_row.addWidget(self.progress_label)
        root.addLayout(progress_row)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(8)
        scroll = QScrollArea(left_panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._controls_panel = QWidget()
        controls_layout = QVBoxLayout(self._controls_panel)
        controls_layout.setContentsMargins(0, 0, 6, 0)
        controls_layout.setSpacing(8)
        scroll.setWidget(self._controls_panel)
        left_layout.addWidget(scroll, 1)

        # 响应矩阵选择（页面负责扫描文件、填充下拉列表并连接信号）
        saved_group = self._group(
            "响应矩阵",
            "选择已保存的响应矩阵：下拉列表由页面扫描磁盘上的矩阵文件填充，"
            "右侧同步显示热图；只读，不打开设备。",
        )
        saved_form = QFormLayout(saved_group)
        self.matrix_combo = QComboBox(saved_group)
        self.matrix_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.matrix_combo.setToolTip(
            "已保存的响应矩阵列表：首项为手动设置（采集新矩阵），其余按保存时间"
            "由新到旧排列；选择后右侧热图、矩阵摘要与默认参数同步更新。"
        )
        self._editors.append(self.matrix_combo)
        self.matrix_refresh_btn = QPushButton("刷新列表", saved_group)
        self.matrix_refresh_btn.setToolTip(
            "重新扫描磁盘上已保存的响应矩阵并刷新下拉列表；"
            "不访问设备，不修改或删除任何文件。"
        )
        self._editors.append(self.matrix_refresh_btn)
        combo_row = QWidget(saved_group)
        combo_layout = QHBoxLayout(combo_row)
        combo_layout.setContentsMargins(0, 0, 0, 0)
        combo_layout.setSpacing(6)
        combo_layout.addWidget(self.matrix_combo, 1)
        combo_layout.addWidget(self.matrix_refresh_btn, 0)
        saved_form.addRow(
            self._label(
                "已保存矩阵",
                "选择已保存的响应矩阵；首项为手动设置，其余为磁盘上的矩阵文件。",
            ),
            combo_row,
        )
        self.matrix_info_label = QLabel(_MATRIX_EMPTY_INFO, saved_group)
        self.matrix_info_label.setWordWrap(True)
        self.matrix_info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.matrix_info_label.setToolTip(_MATRIX_INFO_TIP)
        saved_form.addRow(
            self._label("矩阵摘要", _MATRIX_INFO_TIP),
            self.matrix_info_label,
        )
        self.restore_btn = QPushButton("一键复原最佳矫正相位", saved_group)
        self.restore_btn.setToolTip(
            "按固定基线（2026-12-26 第二轮 R500 实测，SLM #2 @ 1064 nm）导出的"
            "最佳矫正相位重新下发到 SLM：先按 sidecar 设置中心偏移 "
            "shift=(95, -75)，再下发弧度相位并保存配置；只打开 SLM #2，"
            "不打开 WFS，点击后会先弹出确认。该复原不随所选响应矩阵变化。"
        )
        saved_form.addRow(self.restore_btn)
        controls_layout.addWidget(saved_group)

        stage_group = self._group(
            "操作流程",
            "选择阶段后点击「开始运行」；开始前会弹出确认，取消则不打开设备。"
            "「流程预演」按当前参数离线计算，不访问设备。",
        )
        stage_form = QFormLayout(stage_group)
        self.stage_combo = QComboBox(stage_group)
        for key in ("all", "auto", "matrix", "closed"):
            self.stage_combo.addItem(STAGE_LABELS[key], key)
        self.stage_combo.setToolTip(
            "选择运行阶段：全流程依次执行定标与纯平参考、响应矩阵扫描、"
            "闭环校正；单阶段只执行所选步骤。闭环校正会复用本页上一次成功"
            "得到的响应矩阵，避免重复扫描写入。"
        )
        self._editors.append(self.stage_combo)
        stage_form.addRow(
            self._label(
                "阶段",
                "选择运行阶段：全流程 / 定标与纯平参考 / 响应矩阵扫描 / 闭环校正。",
            ),
            self.stage_combo,
        )
        self.plan_label = QLabel(self)
        self.plan_label.setWordWrap(True)
        self.plan_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.plan_label.setToolTip(
            "按当前参数离线计算的流程预演：阶段、SLM 模式数、响应矩阵扫描点、"
            "闭环组合与设备信息；不会访问设备。"
        )
        stage_form.addRow(
            self._label(
                "流程预演",
                "按当前参数离线计算的流程预演；用于运行前核对模式数与扫描点数。",
            ),
            self.plan_label,
        )
        controls_layout.addWidget(stage_group)

        # 设备与安全
        device_group = self._group(
            "设备与安全",
            "SLM 与 WFS 的连接参数；曝光超过 7.0 ms 会被拒绝，"
            "SLM 只以内存模式打开（DVI 禁用）。",
        )
        device_form = QFormLayout(device_group)
        self.slm_number_spin = self._int_spin(
            1,
            4,
            defaults.slm_number,
            "SLM 设备编号（控制卡选择）；默认 2（2π=951 的新器件）；"
            "只使用内存模式，DVI 模式禁用。",
        )
        device_form.addRow(
            self._label("SLM 编号", "SLM 设备编号（控制卡选择）；DVI 模式禁用。"),
            self.slm_number_spin,
        )
        self.slm_wavelength_spin = self._int_spin(
            300,
            1600,
            defaults.slm_wavelength,
            "SLM 工作波长（nm），写入设备句柄并参与相位换算；默认 1064。",
            suffix=" nm",
        )
        device_form.addRow(
            self._label("SLM 波长", "SLM 工作波长（nm），写入设备句柄并参与相位换算。"),
            self.slm_wavelength_spin,
        )
        self.wfs_exposure_spin = self._dbl_spin(
            0.002,
            WFS_EXPOSURE_SAFETY_MAX_MS,
            defaults.wfs_exposure_ms,
            3,
            0.05,
            "WFS 曝光时间（ms，最低 0.002 ms，安全上限 7.0 ms，显示 3 位小数）；"
            "超限会在打开设备前被拒绝，也可用右侧「自动曝光」自动寻值。",
            suffix=" ms",
        )
        self.auto_exposure_btn = QPushButton("自动曝光", device_group)
        self.auto_exposure_btn.setToolTip(
            "自动选择 WFS 曝光时间：打开 WFS 逐档试拍，使光斑峰值不过曝也不欠曝，"
            "结果写回左侧曝光（最低 0.002 ms，上限 7.0 ms）；"
            "点击后会先弹出确认，运行期间不可用。"
        )
        self._editors.append(self.auto_exposure_btn)
        exposure_row = QWidget(device_group)
        exposure_layout = QHBoxLayout(exposure_row)
        exposure_layout.setContentsMargins(0, 0, 0, 0)
        exposure_layout.setSpacing(6)
        exposure_layout.addWidget(self.wfs_exposure_spin, 1)
        exposure_layout.addWidget(self.auto_exposure_btn, 0)
        device_form.addRow(
            self._label(
                "WFS 曝光",
                "WFS 曝光时间（ms，最低 0.002、上限 7.0 ms，3 位小数）；"
                "可用「自动曝光」自动寻值。",
            ),
            exposure_row,
        )
        self.wfs_order_spin = self._int_spin(
            2,
            10,
            defaults.wfs_order,
            "WFS 拟合使用的 Zernike 阶数（2–10），默认 10（66 项）。",
        )
        device_form.addRow(
            self._label("WFS 阶数", "WFS 拟合使用的 Zernike 阶数（2–10）。"),
            self.wfs_order_spin,
        )
        self.n_max_spin = self._int_spin(
            1,
            6,
            defaults.n_max,
            "SLM 校正相位包含的最大 Zernike 阶数（1–6），默认 4；"
            "模式从索引 2 开始（不含 piston）。第三轮 n_max=5 未超越。",
        )
        device_form.addRow(
            self._label("模式阶数", "SLM 校正相位包含的最大 Zernike 阶数（1–6）。"),
            self.n_max_spin,
        )
        self.n_avg_spin = self._int_spin(
            1,
            20,
            defaults.n_avg,
            "每个测量点的 WFS 多帧平均次数（中位数聚合），越大越稳但耗时更长。",
        )
        device_form.addRow(
            self._label("多帧平均", "每个测量点的 WFS 多帧平均次数。"),
            self.n_avg_spin,
        )
        self.settle_extra_spin = self._dbl_spin(
            0.0,
            2.0,
            defaults.settle_extra_s,
            2,
            0.05,
            "相位写入后驱动像素翻转等待之外的额外等待时间（s）；"
            "默认 0，仅在实测需要时增加。",
            suffix=" s",
        )
        device_form.addRow(
            self._label("额外等待", "驱动像素翻转等待之外的额外等待时间（s）。"),
            self.settle_extra_spin,
        )
        self.pupil_scale_spin = self._dbl_spin(
            0.5,
            2.0,
            defaults.pupil_scale,
            2,
            0.05,
            "WFS 光瞳直径比例：写入 WFS 的光瞳直径 = optimize_pupil() 读数 × 该比例；"
            "2026-12-26 最佳轮使用 1.3。",
        )
        device_form.addRow(
            self._label("光瞳比例", "WFS 光瞳直径相对 optimize_pupil() 读数的比例。"),
            self.pupil_scale_spin,
        )
        self.mask_threshold_spin = self._dbl_spin(
            0.0,
            1.0,
            defaults.mask_threshold,
            2,
            0.05,
            "缺光子孔径掩码强度阈值比例（0 关闭掩码，典型 0.1–0.4）；"
            "低于阈值的子孔径不参与波前拟合；2026-12-26 最佳轮使用 0.1。",
        )
        device_form.addRow(
            self._label("掩码阈值", "缺光子孔径掩码强度阈值比例（0 为关闭）。"),
            self.mask_threshold_spin,
        )
        self.edge_clip_spin = self._int_spin(
            0,
            10,
            defaults.edge_clip,
            "缺光掩码边缘裁掉的透镜行/列数（0 不裁剪）。",
        )
        device_form.addRow(
            self._label("边缘裁剪", "缺光掩码边缘裁掉的透镜行/列数。"),
            self.edge_clip_spin,
        )
        self.quick_check = self._checkbox(
            "快速模式",
            defaults.quick,
            "快速模式：只使用第一个幅度与第一个半径系数，缩短标定时间。",
        )
        device_form.addRow(
            self._label("快速模式", "只使用第一个幅度与第一个半径系数。"),
            self.quick_check,
        )
        # 改动频率低的设备/标定参数默认折叠
        self._add_advanced_toggle(
            device_group,
            device_form,
            [
                self.slm_number_spin,
                self.slm_wavelength_spin,
                self.settle_extra_spin,
                self.pupil_scale_spin,
                self.mask_threshold_spin,
                self.edge_clip_spin,
                self.quick_check,
            ],
            title="展开设备高级参数",
        )
        controls_layout.addWidget(device_group)

        # 响应矩阵
        matrix_group = self._group(
            "响应矩阵",
            "模式 × 半径 × 幅度的推拉差分扫描参数；矩阵半径统一取覆盖度最优值，"
            "矫正相位使用同一半径。",
        )
        matrix_form = QFormLayout(matrix_group)
        self.radii_edit = self._line_edit(
            defaults.radii,
            "响应矩阵扫描半径列表（SLM px，逗号分隔）；留空时按「光束半径 × "
            "半径系数」自动选择，范围裁剪到 120 px 至 SLM 最大半径；"
            "2026-12-26 最佳轮使用 300,400,450,500。",
            placeholder="自动",
        )
        matrix_form.addRow(
            self._label(
                "扫描半径",
                "扫描半径列表（SLM px，逗号分隔）；留空按半径系数自动选择。",
            ),
            self.radii_edit,
        )
        self.radius_factor_edit = self._line_edit(
            defaults.radius_factor,
            "扫描半径系数列表（逗号分隔），相对于阶段 1 测得的光束半径；"
            "默认避开 1.0× 以免大振幅击穿拟合。",
        )
        matrix_form.addRow(
            self._label("半径系数", "扫描半径相对光束半径的系数列表。"),
            self.radius_factor_edit,
        )
        self.amps_edit = self._line_edit(
            defaults.amps,
            "扫描幅度列表（rad，逗号分隔）；每个幅度分别测量 + 与 − 两个方向，"
            "默认 2,5,10。",
        )
        matrix_form.addRow(
            self._label("扫描幅度", "扫描幅度列表（rad，逗号分隔），各测 ± 两向。"),
            self.amps_edit,
        )
        self.radius_scan_edit = self._line_edit(
            defaults.radius_scan,
            "阶段 1 光束半径诊断扫描列表（SLM px，逗号分隔）。",
        )
        matrix_form.addRow(
            self._label("半径诊断", "阶段 1 光束半径诊断扫描列表（SLM px）。"),
            self.radius_scan_edit,
        )
        self.slm_max_radius_spin = self._dbl_spin(
            120.0,
            1000.0,
            defaults.slm_max_radius,
            0,
            10.0,
            "阶段 1 自动探测 SLM 矩阵半径的上限（px）；扫描半径按 120 px 至该值裁剪；"
            "2026-12-26 最佳轮使用 500 px（距面板边界约 25 px）。",
            suffix=" px",
        )
        matrix_form.addRow(
            self._label("半径上限", "自动探测 SLM 矩阵半径的上限（px）。"),
            self.slm_max_radius_spin,
        )
        self.outlier_spin = self._dbl_spin(
            1.0,
            10.0,
            defaults.outlier_factor,
            1,
            0.5,
            "逐点异常剔除倍数：同组响应偏离中位数超过该倍数时剔除该点。",
        )
        matrix_form.addRow(
            self._label("异常剔除", "同组响应偏离中位数超过该倍数时剔除该点。"),
            self.outlier_spin,
        )
        self.coverage_spin = self._int_spin(
            0,
            10,
            defaults.coverage_tol,
            "统一半径选择容差：覆盖模式数在容差内时取较大半径由半径上限约束；"
            "2026-12-26 最佳轮取 3（覆盖数 300→14、400→14、450→13、500→12）。",
        )
        matrix_form.addRow(
            self._label("覆盖容差", "统一半径选择时允许的模式数覆盖差。"),
            self.coverage_spin,
        )
        # 扫描细节参数默认折叠，保留扫描半径为主入口
        self._add_advanced_toggle(
            matrix_group,
            matrix_form,
            [
                self.radius_factor_edit,
                self.amps_edit,
                self.radius_scan_edit,
                self.slm_max_radius_spin,
                self.outlier_spin,
                self.coverage_spin,
            ],
            title="展开扫描高级参数",
        )
        controls_layout.addWidget(matrix_group)

        # 闭环校正
        closed_group = self._group(
            "闭环校正",
            "闭环按复用或新扫描的响应矩阵迭代更新 Zernike 系数并重测残差；"
            "多组增益按目标误差择优，平面整平按实测RMS择优；"
            "可设置目标波前系数，留空表示平面整平。",
        )
        closed_form = QFormLayout(closed_group)
        target_tip = (
            "目标波前 Zernike 系数（单位 λ），格式如 4=0.1, 5=-0.05：每项写"
            "「项号=系数」，项号按 DLL 顺序取 2..66（2、3为倾斜，5为离焦），"
            "未列出的项按 0 处理，留空表示平面整平。目标能否达到取决于所选"
            "响应矩阵与光路，不保证收敛。"
        )
        self.target_edit = self._line_edit(
            "",
            target_tip,
            placeholder="DLL编号=系数(λ)，如 5=0.1",
        )
        self.target_clear_btn = QPushButton("清零", closed_group)
        self.target_clear_btn.setToolTip(
            "清空目标系数输入框，恢复为未指定目标（全部系数按 0 处理）。"
        )
        self.target_clear_btn.clicked.connect(
            lambda _checked=False: self.target_edit.clear()
        )
        self._editors.append(self.target_clear_btn)
        target_row = QWidget(closed_group)
        target_row_layout = QHBoxLayout(target_row)
        target_row_layout.setContentsMargins(0, 0, 0, 0)
        target_row_layout.setSpacing(6)
        target_row_layout.addWidget(self.target_edit, 1)
        target_row_layout.addWidget(self.target_clear_btn, 0)
        target_row.setToolTip(target_tip)
        closed_form.addRow(
            self._label("目标波前", target_tip),
            target_row,
        )
        self.n_iter_spin = self._int_spin(
            1,
            20,
            defaults.n_iter,
            "闭环校正最大迭代轮数（每轮下发相位并重测残差）；第三轮 n_iter=5 未超越。",
            suffix=" 轮",
        )
        closed_form.addRow(
            self._label("迭代轮数", "闭环校正最大迭代轮数。"),
            self.n_iter_spin,
        )
        self.gain_spin = self._dbl_spin(
            0.05,
            1.95,
            defaults.gain,
            2,
            0.05,
            "闭环增益（0 < gain < 2），控制每轮系数更新幅度。",
        )
        closed_form.addRow(
            self._label("闭环增益", "闭环增益（0 < gain < 2），控制每轮系数更新幅度。"),
            self.gain_spin,
        )
        self.leak_spin = self._dbl_spin(
            0.0,
            1.0,
            defaults.leak,
            2,
            0.05,
            "闭环积分保持因子：1.0 为累积积分器；小于 1 会向零泄漏，"
            "0 无法累积且会振荡。",
        )
        closed_form.addRow(
            self._label("保持因子", "闭环积分保持因子；1.0 为累积，<1 向零泄漏。"),
            self.leak_spin,
        )
        self.gain_grid_edit = self._line_edit(
            defaults.gain_grid,
            "闭环增益择优列表（逗号分隔）；留空只用上方单值增益。"
            "非零目标按系数误差择优，平面整平按实测RMS择优。",
        )
        closed_form.addRow(
            self._label("增益列表", "闭环增益择优列表（逗号分隔），留空用单值增益。"),
            self.gain_grid_edit,
        )
        self.leak_grid_edit = self._line_edit(
            defaults.leak_grid,
            "闭环保持因子择优列表（逗号分隔）；留空只用上方单值保持因子。",
            placeholder="自动",
        )
        closed_form.addRow(
            self._label(
                "保持因子列表", "闭环保持因子择优列表（逗号分隔），留空用单值。"
            ),
            self.leak_grid_edit,
        )
        self.flat_tol_spin = self._dbl_spin(
            0.01,
            1.0,
            defaults.flat_rms_tol,
            3,
            0.01,
            "纯平参考 RMS 容差（λ）；WFS 实测底噪约 0.06–0.10 λ，"
            "默认 0.12 λ，低于底噪会误报失败；该判据冻结，不得调参翻案。",
            suffix=" λ",
        )
        closed_form.addRow(
            self._label("纯平容差", "纯平参考 RMS 容差（λ），须高于 WFS 底噪。"),
            self.flat_tol_spin,
        )
        self.save_phase_check = self._checkbox(
            "保存每轮相位",
            defaults.save_phase,
            "调试：额外保存每轮实际上屏的 uint16 灰度相位（npy，每张约 4.6 MB）；"
            "2026-12-26 最佳轮启用。",
        )
        closed_form.addRow(
            self._label("保存每轮相位", "调试：额外保存每轮实际上屏的灰度相位。"),
            self.save_phase_check,
        )
        self.export_check = self._checkbox(
            "导出矫正相位",
            defaults.export_correction,
            "闭环结束后导出可复原的弧度相位 CSV 与元数据 sidecar；"
            "取消勾选则不下发最终矫正相位并让 SLM 回到纯平。",
        )
        closed_form.addRow(
            self._label("导出矫正相位", "闭环结束后导出弧度相位 CSV 与 sidecar JSON。"),
            self.export_check,
        )
        self._add_advanced_toggle(
            closed_group,
            closed_form,
            [
                self.gain_grid_edit,
                self.leak_grid_edit,
                self.save_phase_check,
                self.export_check,
            ],
            title="展开闭环高级参数",
        )
        controls_layout.addWidget(closed_group)

        # 输出目录
        output_group = self._group(
            "输出与导出",
            "所有产物默认写入项目 data/debug 下；"
            "原始扫描 JSON、debug 目录、报告与矫正相位 CSV 分别保存。",
        )
        output_form = QFormLayout(output_group)
        self.output_dir_edit = self._line_edit(
            defaults.output_dir,
            "输出目录：保存原始扫描 JSON、debug 目录、响应矩阵与报告；"
            "默认位于 data/debug/zernike_correction。",
        )
        output_dir_row = self._dir_row(
            self.output_dir_edit, "浏览", "选择输出目录"
        )
        output_form.addRow(
            self._label("输出目录", "输出目录：原始扫描、debug、响应矩阵与报告。"),
            output_dir_row,
        )
        self.export_dir_edit = self._line_edit(
            defaults.export_dir,
            "矫正相位 CSV 与 sidecar JSON 的导出目录；"
            "默认位于 data/debug/slm_corrections。",
        )
        export_dir_row = self._dir_row(
            self.export_dir_edit, "浏览", "选择导出目录"
        )
        output_form.addRow(
            self._label("导出目录", "矫正相位 CSV 与 sidecar JSON 的导出目录。"),
            export_dir_row,
        )
        self._add_advanced_toggle(
            output_group,
            output_form,
            [output_dir_row, export_dir_row],
            title="展开输出路径",
        )
        controls_layout.addWidget(output_group)
        controls_layout.addStretch(1)

        self.start_btn = QPushButton("开始运行", left_panel)
        self.start_btn.setToolTip(
            "确认后打开 SLM 与 WFS 并运行所选阶段；运行期间会禁用参数并阻止"
            "关闭本页。同一时刻只允许一个流程。"
        )
        self.start_btn.setStyleSheet(
            "QPushButton { background-color: #1f5f8b; color: #ffffff;"
            " padding: 7px 12px; border-radius: 5px; font-weight: 600; }"
            "QPushButton:hover { background-color: #2773a6; }"
            "QPushButton:disabled { background-color: #a9b2bb; color: #f2f4f6; }"
        )
        left_layout.addWidget(self.start_btn)
        splitter.addWidget(left_panel)

        # 右侧预览与记录：双栏 + 滚动区，避免内容较高时被裁剪看不到
        right_panel = QWidget()
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(4, 0, 0, 0)
        right_panel_layout.setSpacing(0)
        self.right_scroll = QScrollArea(right_panel)
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.right_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.right_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.right_content = QWidget()
        self.right_content.setMinimumWidth(720)
        self.right_columns = QHBoxLayout(self.right_content)
        self.right_columns.setContentsMargins(0, 0, 6, 0)
        self.right_columns.setSpacing(10)
        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        self.right_columns.addLayout(left_col, 1)
        self.right_columns.addLayout(right_col, 1)
        self.right_scroll.setWidget(self.right_content)
        right_panel_layout.addWidget(self.right_scroll, 1)

        preview_group = self._group(
            "结果预览",
            "显示最近一次运行摘要与闭环残余 RMS 折线图；"
            "所有预览只读取本次结果，不写入设备。",
        )
        preview_layout = QVBoxLayout(preview_group)
        summary_form = QFormLayout()
        for key, tip in _ROW_TIPS.items():
            value_label = QLabel("—", preview_group)
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            value_label.setToolTip(tip)
            self._result_labels[key] = value_label
            summary_form.addRow(self._label(key, tip), value_label)
        preview_layout.addLayout(summary_form)
        self.history_plot = RMSHistoryPlot(preview_group)
        preview_layout.addWidget(self.history_plot)
        left_col.addWidget(preview_group)

        wavefront_group = self._group(
            "复原后 WFS 波前对比",
            "一键复原最佳矫正相位后自动实时读取 WFS 波前，并与离线上次实测基线"
            "并排对比 RMS/PV；读取失败会弹窗给出处理建议。",
        )
        wavefront_form = QFormLayout(wavefront_group)
        for key, tip in _WAVEFRONT_ROW_TIPS.items():
            value_label = QLabel("—", wavefront_group)
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            value_label.setToolTip(tip)
            self._wavefront_labels[key] = value_label
            wavefront_form.addRow(self._label(key, tip), value_label)
        left_col.addWidget(wavefront_group)
        left_col.addStretch(1)

        phase_group = self._group(
            "矫正相位预览",
            "显示最近一次闭环校正的离线低分辨率相位图；只读取结果，不写入设备。",
        )
        phase_layout = QVBoxLayout(phase_group)
        phase_header = QHBoxLayout()
        self.phase_range_label = QLabel("相位范围：—", phase_group)
        self.phase_range_label.setToolTip(
            "离线矫正相位预览的相位数值范围（rad）；未显示数值表示尚未生成预览或预览无效。"
        )
        phase_header.addWidget(self.phase_range_label)
        phase_header.addStretch(1)
        self.phase_preview_btn = QPushButton("预览矫正相位", phase_group)
        self.phase_preview_btn.setEnabled(False)
        self.phase_preview_btn.setToolTip(
            "用最近一次闭环校正的系数在本地计算低分辨率相位图预览；"
            "不会打开设备或写入 SLM。"
        )
        phase_header.addWidget(self.phase_preview_btn)
        phase_layout.addLayout(phase_header)
        self.phase_preview = PhasePreviewWidget(phase_group)
        phase_layout.addWidget(self.phase_preview, 1)
        right_col.addWidget(phase_group, 2)

        matrix_preview_group = self._group(
            "响应矩阵热图",
            "所选响应矩阵的热图：行 = WFS 系数项，列 = SLM 校正模式，"
            "颜色由蓝（负）到红（正），右侧色标给出数值范围与条件数；"
            "只读显示，不访问设备。",
        )
        matrix_preview_layout = QVBoxLayout(matrix_preview_group)
        self.preview_stack = QStackedWidget(matrix_preview_group)
        self.matrix_heatmap = MatrixHeatmapWidget(matrix_preview_group)
        self.zernike_widget = ZernikeCoefficientsWidget(matrix_preview_group)
        self.preview_stack.addWidget(self.matrix_heatmap)
        self.preview_stack.addWidget(self.zernike_widget)
        matrix_preview_layout.addWidget(self.preview_stack, 1)
        right_col.addWidget(matrix_preview_group, 2)

        log_group = self._group(
            "运行记录",
            "本次页面会话的运行日志：阶段进度、硬件写入去重统计与失败信息；"
            "记录只保留最近 500 行。",
        )
        log_layout = QVBoxLayout(log_group)
        self.log_view = QPlainTextEdit(log_group)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setToolTip(
            "本次页面会话的运行日志：阶段进度、硬件写入去重统计与失败信息。"
        )
        self.log_view.setMinimumHeight(140)
        log_layout.addWidget(self.log_view, 1)
        self.clear_log_btn = QPushButton("清空记录", log_group)
        self.clear_log_btn.setToolTip("清空运行记录显示（不清除已保存的结果文件）。")
        log_layout.addWidget(self.clear_log_btn, 0, Qt.AlignmentFlag.AlignRight)
        right_col.addWidget(log_group, 2)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([460, 860])

    def _connect_signals(self) -> None:
        for widget in self._editors:
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self._refresh_plan)
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(self._refresh_plan)
            elif isinstance(widget, QLineEdit):
                widget.textChanged.connect(self._refresh_plan)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.valueChanged.connect(self._refresh_plan)
        self.start_btn.clicked.connect(self._on_start_clicked)
        self.restore_btn.clicked.connect(self._on_restore_clicked)
        self.phase_preview_btn.clicked.connect(self._on_phase_preview_clicked)
        self.clear_log_btn.clicked.connect(self._clear_log)

    # ── 配置、状态与日志 ──
    def config_from_controls(self) -> CorrectionRunConfig:
        return CorrectionRunConfig(
            stage=str(self.stage_combo.currentData()),
            slm_number=int(self.slm_number_spin.value()),
            slm_wavelength=int(self.slm_wavelength_spin.value()),
            wfs_exposure_ms=float(self.wfs_exposure_spin.value()),
            wfs_order=int(self.wfs_order_spin.value()),
            n_max=int(self.n_max_spin.value()),
            n_avg=int(self.n_avg_spin.value()),
            settle_extra_s=float(self.settle_extra_spin.value()),
            radius_factor=self.radius_factor_edit.text().strip(),
            radii=self.radii_edit.text().strip(),
            amps=self.amps_edit.text().strip(),
            outlier_factor=float(self.outlier_spin.value()),
            coverage_tol=int(self.coverage_spin.value()),
            pupil_scale=float(self.pupil_scale_spin.value()),
            mask_threshold=float(self.mask_threshold_spin.value()),
            edge_clip=int(self.edge_clip_spin.value()),
            slm_max_radius=float(self.slm_max_radius_spin.value()),
            radius_scan=self.radius_scan_edit.text().strip(),
            n_iter=int(self.n_iter_spin.value()),
            gain=float(self.gain_spin.value()),
            leak=float(self.leak_spin.value()),
            gain_grid=self.gain_grid_edit.text().strip(),
            leak_grid=self.leak_grid_edit.text().strip(),
            target_zernike=self.target_edit.text().strip(),
            flat_rms_tol=float(self.flat_tol_spin.value()),
            quick=bool(self.quick_check.isChecked()),
            save_phase=bool(self.save_phase_check.isChecked()),
            export_correction=bool(self.export_check.isChecked()),
            export_dir=self.export_dir_edit.text().strip(),
            output_dir=self.output_dir_edit.text().strip(),
        )
