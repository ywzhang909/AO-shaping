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

import inspect
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from loguru import logger
from PySide6.QtCore import QSignalBlocker, Qt, QThread, Signal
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
    ResponseMatrixInfo,
    RestoreRunner,
    WFSProbeResult,
    WFSProbeRunner,
    format_condition_number,
    format_wfs_comparison,
    load_response_matrix_info,
    scan_response_matrices,
    flow_plan,
    format_flatness_baseline,
    format_plan,
    format_result_summary,
    history_points,
    resolve_baseline_sidecar,
)
from ao_shaping.gui.zernike.correction_controls import CorrectionControlsMixin
from ao_shaping.gui.zernike.correction_flow import (
    DeduplicatingSLM,
    PhaseWriteGate,
    auto_exposure_flow,
    create_slm,
    probe_wfs_wavefront_flow,
    restore_correction_flow,
    run_correction_flow,
)
from ao_shaping.gui.zernike.correction_preview import (
    MatrixHeatmapWidget,
    MatrixSummary,
    PhasePreviewWidget,
    RMSHistoryPlot,
    _phase_range,
    build_phase_preview,
)

__all__ = [
    "AutoExposureWorker",
    "ResponseMatrixInfo",
    "auto_exposure_flow",
    "load_response_matrix_info",
    "scan_response_matrices",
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
    "MatrixHeatmapWidget",
    "MatrixSummary",
    "PhasePreviewWidget",
    "PhaseWriteGate",
    "RMSHistoryPlot",
    "RestoreCorrectionWorker",
    "RestoreRunner",
    "WFSProbeResult",
    "WFSProbeRunner",
    "WFSProbeWorker",
    "WFSCorrectionPage",
    "build_phase_preview",
    "build_tab_widget",
    "create_slm",
    "flow_plan",
    "format_flatness_baseline",
    "format_plan",
    "format_result_summary",
    "format_wfs_comparison",
    "history_points",
    "main",
    "probe_wfs_wavefront_flow",
    "resolve_baseline_sidecar",
    "restore_correction_flow",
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
        restore_runner: RestoreRunner | None = None,
        matrix_root: Path = DEFAULT_OUTPUT_DIR.parent,
        auto_exposure_runner: Callable[[float], Any] | None = None,
        sidecar_resolver: Callable[[], Path | None] | None = None,
        wfs_probe_runner: WFSProbeRunner | None = None,
    ) -> None:
        super().__init__(parent)
        self._runner: CorrectionRunner = runner or run_correction_flow
        self._restore_runner: RestoreRunner = restore_runner or restore_correction_flow
        self._wfs_probe_runner: WFSProbeRunner = (
            wfs_probe_runner or probe_wfs_wavefront_flow
        )
        self._pending_wfs_probe = False
        self._last_wfs_probe: WFSProbeResult | None = None
        self._sidecar_resolver: Callable[[], Path | None] = (
            sidecar_resolver or resolve_baseline_sidecar
        )
        self._phase_builder: PhasePreviewBuilder = (
            phase_preview_builder or build_phase_preview
        )
        self._auto_exposure_runner: Callable[[float], Any] = (
            auto_exposure_runner or auto_exposure_flow
        )
        self._baseline_sidecar: Path | None = None
        self._worker: QThread | None = None
        self._last_matrix: Any | None = None
        self._last_matrix_radius: float | None = None
        self._last_correction: (
            tuple[dict[tuple[int, int], float], float, int] | None
        ) = None
        self._active_config: CorrectionRunConfig | None = None
        self._editors: list[QWidget] = []
        self._result_labels: dict[str, QLabel] = {}
        self._matrix_root = matrix_root
        self._selected_matrix: ResponseMatrixInfo | None = None
        self._manual_config: CorrectionRunConfig | None = None
        self._build_ui()
        self._connect_signals()
        self.matrix_combo.currentIndexChanged.connect(self._apply_matrix_selection)
        self.matrix_refresh_btn.clicked.connect(self._refresh_matrices)
        self.auto_exposure_btn.clicked.connect(self._on_auto_exposure_clicked)
        self._refresh_matrices()
        self._refresh_plan()
        self._set_status("idle", "空闲")
        self._refresh_phase_preview_button()
        self._refresh_restore_button()
        self._reset_wavefront_panel()

    def config_from_controls(self) -> CorrectionRunConfig:
        cfg = super().config_from_controls()
        if self._selected_matrix is None:
            return cfg
        return replace(cfg, matrix_shift=self._selected_matrix.shift)

    def _refresh_matrices(self) -> None:
        previous = self.matrix_combo.currentData()
        with QSignalBlocker(self.matrix_combo):
            self.matrix_combo.clear()
            self.matrix_combo.addItem("手动设置 · 采集新矩阵", None)
            for path in scan_response_matrices(self._matrix_root):
                self.matrix_combo.addItem(
                    path.parent.name.removeprefix("debug_"), str(path)
                )
                self.matrix_combo.setItemData(
                    self.matrix_combo.count() - 1,
                    str(path),
                    Qt.ItemDataRole.ToolTipRole,
                )
            if previous:
                self.matrix_combo.setCurrentIndex(
                    max(0, self.matrix_combo.findData(previous))
                )
        if previous:
            self._apply_matrix_selection()

    def _apply_matrix_selection(self) -> None:
        path = self.matrix_combo.currentData()
        info = None
        error = ""
        if path:
            try:
                candidate = load_response_matrix_info(Path(path))
                for control, value, name in (
                    (self.slm_number_spin, candidate.slm_number, "SLM编号"),
                    (self.slm_wavelength_spin, candidate.wavelength_nm, "波长"),
                    (self.n_max_spin, candidate.n_max, "SLM阶数"),
                    (self.n_avg_spin, candidate.n_avg, "平均次数"),
                    (self.slm_max_radius_spin, candidate.radius, "半径"),
                ):
                    if not control.minimum() <= value <= control.maximum():
                        raise ValueError(f"{name} {value} 超出页面支持范围")
                info = candidate
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                error = f"矩阵加载失败：{exc}"
                self._append_log(error)
                with QSignalBlocker(self.matrix_combo):
                    self.matrix_combo.setCurrentIndex(0)
        cfg = super().config_from_controls()
        if info:
            if self._manual_config is None:
                self._manual_config = cfg
            cfg = replace(
                cfg,
                stage="closed",
                slm_number=info.slm_number,
                slm_wavelength=info.wavelength_nm,
                wfs_order=10,
                n_max=info.n_max,
                n_avg=info.n_avg,
                slm_max_radius=info.radius,
                radii=f"{info.radius:g}",
                amps=f"{info.amplitude:g}",
                radius_factor="",
            )
        elif self._manual_config is not None:
            manual = self._manual_config
            cfg = replace(
                cfg,
                stage=manual.stage,
                slm_number=manual.slm_number,
                slm_wavelength=manual.slm_wavelength,
                wfs_order=manual.wfs_order,
                n_max=manual.n_max,
                n_avg=manual.n_avg,
                slm_max_radius=manual.slm_max_radius,
                radii=manual.radii,
                amps=manual.amps,
                radius_factor=manual.radius_factor,
            )
            self._manual_config = None
        self._selected_matrix = info
        self._last_matrix = info.matrix if info else None
        self._last_matrix_radius = info.radius if info else None
        self._reset_preview()
        self.matrix_heatmap.set_matrix(self._last_matrix)
        self.preview_stack.setCurrentIndex(0)
        if info:
            shift = (
                str(info.shift) if info.shift is not None else "未记录，沿用设备设置"
            )
            text = f"{info.matrix.shape[0]}×{info.matrix.shape[1]} · R={info.radius:g} px · 偏移 {shift}"
            self._result_labels["条件数"].setText(format_condition_number(info.matrix))
            self._append_log(f"加载矩阵 {path}，{text}")
        else:
            text = error or "可重新扫描响应矩阵"
        self.matrix_info_label.setText(text)
        self._set_status("error" if error else "idle", "加载失败" if error else "空闲")
        self.stage_combo.setCurrentIndex(self.stage_combo.findData(cfg.stage))
        self.slm_number_spin.setValue(cfg.slm_number)
        self.slm_wavelength_spin.setValue(cfg.slm_wavelength)
        self.wfs_order_spin.setValue(cfg.wfs_order)
        self.n_max_spin.setValue(cfg.n_max)
        self.n_avg_spin.setValue(cfg.n_avg)
        self.slm_max_radius_spin.setValue(cfg.slm_max_radius)
        self.radii_edit.setText(cfg.radii)
        self.amps_edit.setText(cfg.amps)
        self.radius_factor_edit.setText(cfg.radius_factor)
        for widget in (
            self.stage_combo,
            self.slm_number_spin,
            self.slm_wavelength_spin,
            self.wfs_order_spin,
            self.n_max_spin,
            self.n_avg_spin,
            self.slm_max_radius_spin,
            self.radii_edit,
            self.amps_edit,
            self.radius_factor_edit,
            self.radius_scan_edit,
            self.outlier_spin,
            self.coverage_spin,
            self.quick_check,
        ):
            widget.setEnabled(info is None)
        self._refresh_plan()

    def _on_auto_exposure_clicked(self) -> None:
        if self._worker is not None:
            return
        answer = QMessageBox.question(
            self,
            "确认占用 WFS",
            "仅打开 WFS 试拍，完成后关闭。只回填曝光时间，增益仅供参考。是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        worker = AutoExposureWorker(
            self.wfs_exposure_spin.value(), self._auto_exposure_runner, self
        )
        worker.completed.connect(self._on_auto_exposure_completed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True)
        self._set_status("running", "测量曝光中")
        self._append_log("开始WFS自动曝光试拍")
        worker.start()

    def _on_auto_exposure_completed(
        self, result: tuple[float, float, float] | str
    ) -> None:
        if isinstance(result, str):
            self._set_status("error", "自动曝光失败")
            self._append_log(f"自动曝光失败：{result}")
            return
        safe, raw, gain = result
        self.wfs_exposure_spin.setValue(safe)
        self._set_status("success", "曝光已限幅" if safe != raw else "曝光已更新")
        self._append_log(
            f"WFS已关闭，建议曝光 {raw:g} ms，增益 {gain:g}，回填 {self.wfs_exposure_spin.value():g} ms"
        )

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

    def _on_stage_progress(self, percent: int, label: str) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(100, int(percent))))
        self.progress_label.setText(label)

    def _clear_log(self) -> None:
        self.log_view.clear()

    def _set_busy(self, busy: bool) -> None:
        if busy:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_label.setText("运行中")
        self._controls_panel.setEnabled(not busy)
        self.start_btn.setEnabled(not busy)
        self._refresh_phase_preview_button()
        self._refresh_restore_button()
        self.matrix_refresh_btn.setEnabled(not busy)
        self.auto_exposure_btn.setEnabled(not busy)
        self.matrix_combo.setEnabled(not busy)

    def _refresh_phase_preview_button(self) -> None:
        self.phase_preview_btn.setEnabled(
            self._worker is None and self._last_correction is not None
        )

    def _refresh_restore_button(self) -> None:
        self._baseline_sidecar = self._sidecar_resolver()
        self.restore_btn.setEnabled(self._worker is None)
        if self._baseline_sidecar is None:
            self.restore_btn.setToolTip(
                "未在最新整平基线的矫正相位目录中找到匹配的 sidecar JSON；"
                "点击会提示缺失而不打开设备。"
            )
        else:
            self.restore_btn.setToolTip(
                "把最新整平基线导出的最佳矫正相位重新下发到 SLM："
                "先按 sidecar 设置中心偏移，再下发弧度相位并保存配置；"
                f"只打开 SLM #{LATEST_FLATNESS_BASELINE.slm_number}"
                f"（{LATEST_FLATNESS_BASELINE.wavelength_nm} nm），"
                "复原成功后自动打开 WFS 读取实时波前，与离线上次测量对比；"
                "点击后会先弹出确认。\n"
                f"数据来源：{self._baseline_sidecar}"
            )

    def _reset_preview(self) -> None:
        for label in self._result_labels.values():
            label.setText("—")
            label.setStyleSheet("")
        self.phase_range_label.setText("相位范围：—")
        self.phase_preview.clear()
        self.history_plot.set_history_points([])
        self._last_correction = None
        self.preview_stack.setCurrentIndex(0)
        self.zernike_widget.clear()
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
        target = cfg.target_zernike if cfg.stage in ("closed", "all") else ""
        prompt = f"目标波前（DLL编号，λ）：{target}\n" if target else ""
        answer = QMessageBox.question(
            self,
            "确认占用 SLM 与 WFS",
            prompt + "将打开 SLM 与 WFS 并下发相位以运行所选阶段。是否继续？",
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
        worker.stage_progress.connect(self._on_stage_progress)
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
        if self._pending_wfs_probe:
            self._pending_wfs_probe = False
            self._start_wfs_probe()
            return
        self.progress_bar.setValue(100)
        status_text = self.status_label.text()
        if "失败" in status_text:
            self.progress_label.setText("失败")
        elif status_text in ("完成", "已复原"):
            self.progress_label.setText(status_text)
        else:
            self.progress_label.setText("就绪")
        self._set_busy(False)

    def _reset_wavefront_panel(self, status_text: str = "尚未读取（复原成功后自动采集）") -> None:
        for label in self._wavefront_labels.values():
            label.setText("—")
            label.setStyleSheet("")
        if "采集状态" in self._wavefront_labels:
            self._wavefront_labels["采集状态"].setText(status_text)
        self._last_wfs_probe = None

    # ── 一键复原最佳矫正相位 ──
    def _on_restore_clicked(self) -> None:
        if self._worker is not None:
            return
        self._baseline_sidecar = self._sidecar_resolver()
        sidecar = self._baseline_sidecar
        if sidecar is None:
            self._set_status("error", "缺少相位文件")
            self._append_log(
                "未找到最佳矫正相位 sidecar（目录："
                f"{LATEST_FLATNESS_BASELINE.correction_dir}）；未打开设备。"
            )
            QMessageBox.warning(
                self,
                "未找到最佳矫正相位",
                "未在矫正相位目录中找到与最新整平基线匹配的 sidecar JSON，"
                "未打开任何设备。\n"
                f"目录：{LATEST_FLATNESS_BASELINE.correction_dir}",
            )
            return
        row = LATEST_FLATNESS_BASELINE
        answer = QMessageBox.question(
            self,
            "确认复原最佳矫正相位",
            f"将打开 SLM #{row.slm_number}（{row.wavelength_nm} nm），"
            f"先设置 shift=({row.shift_px[0]}, {row.shift_px[1]})，"
            "再下发最佳矫正相位并保存配置。\n"
            "复原成功后会自动打开 WFS 读取实时波前，并与离线上次 WFS 测量对比；"
            "流程结束后自动关闭 SLM。\n"
            f"数据来源：{sidecar}\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._append_log("已取消：未打开设备，未下发相位。")
            self._set_status("idle", "空闲")
            return
        self.log_view.clear()
        self._pending_wfs_probe = False
        self._reset_wavefront_panel("等待复原完成")
        self._append_log(
            f"开始复原最佳矫正相位：SLM #{row.slm_number} @ "
            f"{row.wavelength_nm} nm，shift=({row.shift_px[0]}, {row.shift_px[1]})"
        )
        self._set_status("running", "复原中")
        worker = RestoreCorrectionWorker(
            sidecar,
            slm_number=row.slm_number,
            runner=self._restore_runner,
            parent=self,
        )
        worker.progress.connect(self._append_log)
        worker.stage_progress.connect(self._on_stage_progress)
        worker.completed.connect(self._on_restore_completed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True)
        worker.start()

    def _on_restore_completed(self, result: CorrectionRunResult) -> None:
        rows = dict(format_result_summary(result))
        for key, label in self._result_labels.items():
            label.setText(rows.get(key, "—"))
            if key == "错误" and rows.get(key):
                label.setStyleSheet("color: #b33a3a;")
            else:
                label.setStyleSheet("")
        if result.ok:
            self._set_status("success", "已复原")
            self._append_log("最佳矫正相位复原完成。")
            self._pending_wfs_probe = True
        else:
            self._set_status("error", "复原失败")
            self._append_log(f"复原失败：{result.error or '未知错误'}")
            title, body = self._describe_device_error(
                result.error or "未知错误"
            )
            QMessageBox.warning(
                self,
                title,
                body
                + "\n\nSLM 已由复原流程在 finally 中关闭；"
                "请按上述建议处理后重新点击复原。",
            )

    def _start_wfs_probe(self) -> None:
        worker = WFSProbeWorker(
            self.wfs_exposure_spin.value(),
            self._wfs_probe_runner,
            parent=self,
        )
        worker.progress.connect(self._append_log)
        worker.stage_progress.connect(self._on_stage_progress)
        worker.completed.connect(self._on_wfs_probe_completed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True)
        self._set_status("running", "读取 WFS 波前")
        self._append_log("开始复原后实时 WFS 波前读取（与离线上次测量对比）。")
        worker.start()

    def _on_wfs_probe_completed(self, result: WFSProbeResult) -> None:
        self._last_wfs_probe = result
        rows = dict(format_wfs_comparison(result))
        for key, label in self._wavefront_labels.items():
            label.setText(rows.get(key, "—"))
            if key == "采集状态" and not result.ok:
                label.setStyleSheet("color: #b33a3a;")
            else:
                label.setStyleSheet("")
        if result.ok:
            self._set_status("success", "已复原")
            self._append_log(
                f"实时 WFS 波前读取完成：RMS {result.rms_lam:.4f} λ / "
                f"PV {result.pv_lam:.4f} λ；离线上次 RMS "
                f"{LATEST_FLATNESS_BASELINE.after_rms_lam:.4f} λ。"
            )
            self._append_log("实时与离线 WFS 对比已更新。")
        else:
            self._set_status("error", "WFS 读取失败")
            self._append_log(
                f"复原后实时 WFS 波前读取失败：{result.error or '未知错误'}"
            )
            title, body = self._describe_device_error(
                result.error or "未知错误"
            )
            QMessageBox.warning(
                self,
                title,
                body
                + "\n\nSLM 相位已复原；请按上述建议处理设备后重新点击复原以复测。",
            )

    def _describe_device_error(self, err: str) -> tuple[str, str]:
        try:
            from ao_shaping.gui.slm.ws_opmpc_page import (
                describe_device_error as describe,
            )
        except Exception:  # policy: 描述器缺失时仍给出通用弹窗，不让设备异常静默
            return "WFS 设备异常", str(err)
        title, body = describe(str(err))
        if title == "WS-OPMPC 设备或会话异常":
            title = "WFS 实时波前读取异常"
        return title, body

    def _apply_result(self, result: CorrectionRunResult) -> None:
        rows = dict(format_result_summary(result))
        for key, label in self._result_labels.items():
            label.setText(rows.get(key, "—"))
            if key == "错误" and rows.get(key):
                label.setStyleSheet("color: #b33a3a;")
            else:
                label.setStyleSheet("")
        if result.ok:
            self.matrix_heatmap.set_matrix(result.matrix)
            self._last_matrix = result.matrix
            if result.wfs_coeffs_before is not None or result.wfs_coeffs_after is not None or result.correction_coeffs:
                self.zernike_widget.set_data(
                    result.correction_coeffs,
                    result.wfs_coeffs_before,
                    result.wfs_coeffs_after,
                    result.modes,
                )
                self.preview_stack.setCurrentIndex(1)
            else:
                self.preview_stack.setCurrentIndex(0)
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


class AutoExposureWorker(QThread):
    """后台试拍，仅通过信号返回曝光建议或错误。"""

    completed = Signal(object)

    def __init__(
        self,
        exposure_ms: float,
        runner: Callable[[float], Any],
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self._exposure_ms = exposure_ms
        self._runner = runner

    def run(self) -> None:
        try:
            self.completed.emit(self._runner(self._exposure_ms))
        except Exception as exc:  # policy: 线程边界将驱动异常传给页面
            self.completed.emit(f"{type(exc).__name__}: {exc}")


class CorrectionRunWorker(QThread):
    """在后台线程运行校正流程，跨线程通过信号回传日志与结果。"""

    progress = Signal(str)
    stage_progress = Signal(int, str)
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
            kwargs = {
                "log": self.progress.emit,
                "prior_matrix": self._prior_matrix,
                "prior_radius": self._prior_radius,
            }
            try:
                params = inspect.signature(self._runner).parameters
                if "progress" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    kwargs["progress"] = self.stage_progress.emit
            except (TypeError, ValueError):
                pass
            result = self._runner(self._config, **kwargs)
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


class RestoreCorrectionWorker(QThread):
    """在后台线程把最佳矫正相位复原到 SLM，跨线程回传日志与结果。"""

    progress = Signal(str)
    stage_progress = Signal(int, str)
    completed = Signal(object)

    def __init__(
        self,
        sidecar_path: Path,
        *,
        slm_number: int | None = None,
        runner: RestoreRunner | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sidecar_path = Path(sidecar_path)
        self._slm_number = slm_number
        self._runner: RestoreRunner = runner or restore_correction_flow

    def run(self) -> None:
        try:
            kwargs = {
                "slm_number": self._slm_number,
                "log": self.progress.emit,
            }
            try:
                params = inspect.signature(self._runner).parameters
                if "progress" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    kwargs["progress"] = self.stage_progress.emit
            except (TypeError, ValueError):
                pass
            result = self._runner(self._sidecar_path, **kwargs)
        except Exception as exc:  # policy: 线程边界兜底，保证页面一定收到结束状态，不让 QThread 异常静默
            logger.exception("复原线程异常: {}", exc)
            result = CorrectionRunResult(
                ok=False,
                stage="restore",
                error=f"{type(exc).__name__}: {exc}",
            )
        if not isinstance(result, CorrectionRunResult):
            result = CorrectionRunResult(
                ok=False,
                stage="restore",
                error="后台返回结果类型非法",
            )
        self.completed.emit(result)


class WFSProbeWorker(QThread):
    """复原后在后台线程只打开 WFS，读取实时残余波前 RMS/PV。"""

    progress = Signal(str)
    stage_progress = Signal(int, str)
    completed = Signal(object)

    def __init__(
        self,
        exposure_ms: float,
        runner: WFSProbeRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._exposure_ms = float(exposure_ms)
        self._runner = runner

    def run(self) -> None:
        try:
            call_kwargs: dict[str, object] = {}
            try:
                params = inspect.signature(self._runner).parameters
                if "log" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    call_kwargs["log"] = self.progress.emit
                if "progress" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    call_kwargs["progress"] = self.stage_progress.emit
            except (TypeError, ValueError):
                call_kwargs = {}
            result = self._runner(self._exposure_ms, **call_kwargs)
        except Exception as exc:  # policy: 线程边界兜底，保证页面一定收到结束状态，不让 QThread 异常静默
            logger.exception("WFS 波前读取线程异常: {}", exc)
            result = WFSProbeResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                exposure_ms=self._exposure_ms,
            )
        if not isinstance(result, WFSProbeResult):
            result = WFSProbeResult(
                ok=False,
                error="后台返回结果类型非法",
                exposure_ms=self._exposure_ms,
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
