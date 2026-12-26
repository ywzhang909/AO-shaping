"""WFS 校正 SLM 页面（Zernike 模式法波前校正，PySide6）。

边界与安全约定
--------------
* 页面只承担操作流程、参数校验、状态机与结果预览；实际校正算法仍由
  ``ao_shaping.tools.wfs.zernike_correction`` 中的阶段函数完成（延迟导入）。
* 构造页面不导入硬件驱动、不导入工具模块、不打开线程、不访问设备；只有操作员在
  确认对话框中明确同意后，后台线程才打开 SLM 与 WFS。
* SLM 固定以内存模式（``video_mode=0``）打开，DVI 模式禁用。
* 连续下发完全相同内容时由 :class:`DeduplicatingSLM` / :class:`PhaseWriteGate`
  跳过重复硬件写入，并在结果中记录实际写入与跳过次数。
* 相位预览为纯离线计算，不下发 SLM；运行期间关闭页面会被阻止，流程结束时在
  ``finally`` 中释放设备。
* 默认产物全部落在项目 ``data/debug`` 下。

实现按职责拆分在同包内：
:mod:`correction_config`（配置/预演/摘要）、:mod:`correction_flow`（流程编排与
写入去重）、:mod:`correction_preview`（离线预览控件）、
:mod:`correction_controls`（控件搭建与参数读取）；本模块保留公开导入面与页面、
工作线程、独立页签宿主。

也可作为独立 PySide6 页签窗口启动::

    python -m ao_shaping.gui.zernike.correction_page
"""

from __future__ import annotations

from typing import Any

from loguru import logger
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QWidget,
)

from ao_shaping.gui.zernike.correction_config import (
    DEFAULT_EXPORT_DIR,
    DEFAULT_OUTPUT_DIR,
    LATEST_FLATNESS_BASELINE,
    PHASE_PREVIEW_RESOLUTION,
    SLM_VIDEO_MODE,
    STAGE_LABELS,
    WFS_EXPOSURE_SAFETY_MAX_MS,
    CorrectionRunner,
    CorrectionRunConfig,
    CorrectionRunResult,
    FlatnessBaseline,
    FlowPlan,
    PhasePreviewBuilder,
    flow_plan,
    format_flatness_baseline,
    format_plan,
    format_result_summary,
    history_points,
)
from ao_shaping.gui.zernike.correction_controls import CorrectionControlsMixin
from ao_shaping.gui.zernike.correction_flow import (
    DeduplicatingSLM,
    PhaseWriteGate,
    create_slm,
    run_correction_flow,
)
from ao_shaping.gui.zernike.correction_preview import (
    PhasePreviewWidget,
    RMSHistoryPlot,
    _phase_range,
    build_phase_preview,
)

__all__ = [
    "DEFAULT_EXPORT_DIR",
    "DEFAULT_OUTPUT_DIR",
    "LATEST_FLATNESS_BASELINE",
    "PHASE_PREVIEW_RESOLUTION",
    "SLM_VIDEO_MODE",
    "WFS_EXPOSURE_SAFETY_MAX_MS",
    "CorrectionRunner",
    "CorrectionRunConfig",
    "CorrectionRunResult",
    "CorrectionRunWorker",
    "CorrectionTabWindow",
    "DeduplicatingSLM",
    "FlatnessBaseline",
    "FlowPlan",
    "PhasePreviewWidget",
    "PhaseWriteGate",
    "RMSHistoryPlot",
    "WFSCorrectionPage",
    "build_phase_preview",
    "build_tab_widget",
    "create_slm",
    "flow_plan",
    "format_flatness_baseline",
    "format_plan",
    "format_result_summary",
    "history_points",
    "main",
    "run_correction_flow",
]

_STATUS_STYLES: dict[str, tuple[str, str]] = {
    "idle": ("#e8ecf1", "#3c4652"),
    "running": ("#fff2d9", "#8a5a00"),
    "success": ("#dcf5e4", "#1d6b3a"),
    "error": ("#fde0e0", "#8f1f1f"),
}


class WFSCorrectionPage(CorrectionControlsMixin, QWidget):
    """WFS 校正 SLM（Zernike 模式法）的 PySide6 页签页面。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        runner: CorrectionRunner | None = None,
        phase_preview_builder: PhasePreviewBuilder | None = None,
    ) -> None:
        super().__init__(parent)
        self._runner: CorrectionRunner = runner or run_correction_flow
        self._phase_builder: PhasePreviewBuilder = (
            phase_preview_builder or build_phase_preview
        )
        self._worker: CorrectionRunWorker | None = None
        self._last_matrix: Any | None = None
        self._last_matrix_radius: float | None = None
        self._last_correction: (
            tuple[dict[tuple[int, int], float], float, int] | None
        ) = None
        self._active_config: CorrectionRunConfig | None = None
        self._editors: list[QWidget] = []
        self._result_labels: dict[str, QLabel] = {}
        self._baseline_labels: dict[str, QLabel] = {}
        self._build_ui()
        self._connect_signals()
        self._refresh_plan()
        self._set_status("idle", "空闲")
        self._refresh_phase_preview_button()

    # ── 流程状态与执行 ──
    def _refresh_plan(self) -> None:
        try:
            cfg = self.config_from_controls()
        except (TypeError, ValueError) as exc:
            logger.debug("流程预演参数读取失败: {}", exc)
            self.plan_label.setText("—")
            return
        self.plan_label.setText(format_plan(flow_plan(cfg)))

    def _set_status(self, state: str, text: str) -> None:
        background, foreground = _STATUS_STYLES.get(state, _STATUS_STYLES["idle"])
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"QLabel {{ background-color: {background}; color: {foreground};"
            " border-radius: 9px; padding: 3px 10px; font-weight: 600; }"
        )

    def _append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    def _clear_log(self) -> None:
        self.log_view.clear()

    def _set_busy(self, busy: bool) -> None:
        self._controls_panel.setEnabled(not busy)
        self.start_btn.setEnabled(not busy)
        self._refresh_phase_preview_button()

    def _refresh_phase_preview_button(self) -> None:
        self.phase_preview_btn.setEnabled(
            self._worker is None and self._last_correction is not None
        )

    def _reset_preview(self) -> None:
        for label in self._result_labels.values():
            label.setText("—")
            label.setStyleSheet("")
        self.phase_range_label.setText("相位范围：—")
        self.phase_preview.clear()
        self.history_plot.set_history_points([])
        self._last_correction = None
        self._refresh_phase_preview_button()

    # ── 运行控制 ──
    def _on_start_clicked(self) -> None:
        if self._worker is not None:
            return
        cfg = self.config_from_controls()
        errors = cfg.validate()
        if errors:
            self._set_status("error", "参数无效")
            self._append_log("参数无效：" + "；".join(errors))
            QMessageBox.warning(self, "参数无效", "\n".join(errors))
            return
        answer = QMessageBox.question(
            self,
            "确认占用 SLM 与 WFS",
            "将打开 SLM 与 WFS 并下发相位以运行所选阶段。是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._append_log("已取消：未打开设备，未写入相位。")
            self._set_status("idle", "空闲")
            return

        self._active_config = cfg
        self._reset_preview()
        self.log_view.clear()
        self._append_log(
            f"开始：{STAGE_LABELS[cfg.stage]}（SLM #{cfg.slm_number} @ "
            f"{cfg.slm_wavelength} nm，WFS 曝光 {cfg.wfs_exposure_ms:g} ms）"
        )
        self._set_status("running", "运行中")
        worker = CorrectionRunWorker(
            cfg,
            prior_matrix=self._last_matrix,
            prior_radius=self._last_matrix_radius,
            runner=self._runner,
            parent=self,
        )
        worker.progress.connect(self._append_log)
        worker.completed.connect(self._on_run_completed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True)
        worker.start()

    def _on_run_completed(self, result: CorrectionRunResult) -> None:
        self._apply_result(result)
        if result.ok:
            self._set_status("success", "完成")
            self._append_log("流程完成。")
        else:
            self._set_status("error", "失败")
            self._append_log(f"流程失败：{result.error or '未知错误'}")

    def _on_worker_finished(self) -> None:
        worker = self._worker
        if worker is not None:
            self._worker = None
            worker.deleteLater()
        self._set_busy(False)

    def _apply_result(self, result: CorrectionRunResult) -> None:
        rows = dict(format_result_summary(result))
        for key, label in self._result_labels.items():
            label.setText(rows.get(key, "—"))
            if key == "错误" and rows.get(key):
                label.setStyleSheet("color: #b33a3a;")
            else:
                label.setStyleSheet("")
        if result.ok:
            self._last_matrix = result.matrix
            self._last_matrix_radius = (
                float(result.matrix_radius)
                if result.matrix_radius is not None
                else None
            )
            if result.correction_coeffs and result.matrix_radius is not None:
                n_max = int(
                    result.summary.get("n_max")
                    or (self._active_config.n_max if self._active_config else 4)
                )
                self._last_correction = (
                    dict(result.correction_coeffs),
                    float(result.matrix_radius),
                    n_max,
                )
            else:
                self._last_correction = None
            self.history_plot.set_history_points(history_points(result))
        else:
            self.history_plot.set_history_points([])
            self._last_correction = None
        self._refresh_phase_preview_button()

    def _on_phase_preview_clicked(self) -> None:
        if self._last_correction is None:
            return
        coeffs, radius, n_max = self._last_correction
        try:
            phase = self._phase_builder(coeffs, radius, n_max)
        # policy: 离线预览是辅助功能，失败只在界面提示，不终止页面或触碰设备
        except Exception as exc:
            logger.warning("相位预览计算失败: {}", exc)
            self._append_log(f"相位预览失败：{type(exc).__name__}: {exc}")
            self._set_status("error", "预览失败")
            return
        self.phase_preview.set_phase(phase)
        bounds = _phase_range(phase)
        if bounds is None:
            self.phase_range_label.setText("相位范围：—")
        else:
            self.phase_range_label.setText(
                f"相位范围：{bounds[0]:.2f} ~ {bounds[1]:.2f} rad"
            )
        self._append_log(f"已生成离线相位预览（{len(coeffs)} 项系数，不下发 SLM）")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None:
            QMessageBox.information(
                self,
                "校正进行中",
                "校正流程尚未结束，请等待完成后再关闭。",
            )
            event.ignore()
            return
        super().closeEvent(event)


class CorrectionRunWorker(QThread):
    """在后台线程运行校正流程，跨线程通过信号回传日志与结果。"""

    progress = Signal(str)
    completed = Signal(object)

    def __init__(
        self,
        config: CorrectionRunConfig,
        *,
        prior_matrix: Any | None = None,
        prior_radius: float | None = None,
        runner: CorrectionRunner | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._prior_matrix = prior_matrix
        self._prior_radius = prior_radius
        self._runner: CorrectionRunner = runner or run_correction_flow

    def run(self) -> None:
        try:
            result = self._runner(
                self._config,
                log=self.progress.emit,
                prior_matrix=self._prior_matrix,
                prior_radius=self._prior_radius,
            )
        except Exception as exc:  # policy: 线程边界兜底，保证页面一定收到结束状态，不让 QThread 异常静默
            logger.exception("校正线程异常: {}", exc)
            result = CorrectionRunResult(
                ok=False,
                stage=self._config.stage,
                error=f"{type(exc).__name__}: {exc}",
            )
        if not isinstance(result, CorrectionRunResult):
            result = CorrectionRunResult(
                ok=False,
                stage=self._config.stage,
                error="后台返回结果类型非法",
            )
        self.completed.emit(result)


class CorrectionTabWindow(QMainWindow):
    """把 :class:`WFSCorrectionPage` 放入单个 PySide6 页签的独立窗口。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        runner: CorrectionRunner | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("WFS 校正 SLM")
        self.resize(1320, 880)
        self.tabs = QTabWidget(self)
        self.page = WFSCorrectionPage(self.tabs, runner=runner)
        self.tabs.addTab(self.page, "WFS 校正 SLM")
        self.tabs.setTabToolTip(
            0,
            "Zernike 模式法波前校正：定标与纯平参考、响应矩阵扫描、"
            "闭环校正与离线预览。",
        )
        self.setCentralWidget(self.tabs)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.page._worker is not None:
            QMessageBox.information(
                self,
                "校正进行中",
                "校正流程尚未结束，请等待完成后再关闭。",
            )
            event.ignore()
            return
        super().closeEvent(event)


def build_tab_widget(
    parent: QWidget | None = None, *, runner: CorrectionRunner | None = None
) -> QTabWidget:
    """创建只含 WFS 校正 SLM 页签的 QTabWidget，供其他 PySide6 窗口嵌入。"""
    tabs = QTabWidget(parent)
    page = WFSCorrectionPage(tabs, runner=runner)
    tabs.addTab(page, "WFS 校正 SLM")
    tabs.setTabToolTip(
        0,
        "Zernike 模式法波前校正：定标与纯平参考、响应矩阵扫描、闭环校正与离线预览。",
    )
    return tabs


def main() -> int:
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    window = CorrectionTabWindow()
    window.show()
    return int(app.exec())
