"""离线测量、结果导出与径向剖线窗口的编排 (主窗口 mixin)。

把 A4 (暗帧与物理标尺离线测量) / A5 (当前结果 JSON/CSV 导出) / A6 (可选
径向/圆环剖线窗口) 的界面动作从 :mod:`.app` 拆出, 保持主窗口模块聚焦于采集
生命周期与轮询。所有动作只作用于离线文件加载或当前已分析的帧, 不触碰相机
采集生命周期; 失败一律只改状态栏, 不向 Qt 事件循环抛异常。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from PySide6.QtWidgets import QFileDialog

from ao_shaping.drivers.ccd.common import full_scale
from ao_shaping.gui.ccd.beam_quality.analyzer import FrameMetrics, analyze_frame
from ao_shaping.gui.ccd.beam_quality.measurement import (
    IMAGE_SUFFIXES,
    MeasurementConfig,
    background_source_label,
    format_scale_text,
    load_measurement_config,
    prepare_measurement_frame,
    read_image_file,
)
from ao_shaping.gui.ccd.beam_quality.radial_profile_widget import RadialProfileWidget
from ao_shaping.gui.ccd.beam_quality.result_export import (
    build_result_record,
    export_result_csv,
    export_result_json,
)
from ao_shaping.utils.io import paths

if TYPE_CHECKING:
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp


class BeamQualityMeasurementMixin:
    """``BeamQualityApp`` 的离线测量 / 导出 / 径向剖线动作。"""

    def _init_measurement(self: "BeamQualityApp") -> None:
        """读取只读测量配置; 配置损坏时退回默认 (无数值变化) 并提示。"""
        try:
            self._measurement_config = load_measurement_config()
        except (OSError, ValueError) as exc:
            logger.opt(exception=exc).warning("测量配置读取失败, 使用默认配置")
            self._measurement_config = MeasurementConfig()
        #: 当前读数/导出使用的背景口径说明 (实时 = 帧内中值, 离线 = 配置决定)
        self._live_background_source = background_source_label(MeasurementConfig())
        self._last_background_source = self._live_background_source
        self._radial_window: RadialProfileWidget | None = None

    # ------------------------------------------------------------ 读数与径向窗口
    def _update_measurement_readouts(
        self: "BeamQualityApp",
        metrics: FrameMetrics,
        background_text: str | None = None,
    ) -> None:
        """并列显示背景来源与 px/μm 尺度 (有像元节距时才给 μm)。"""
        if background_text is None:
            background_text = self._live_background_source
        self._last_background_source = background_text
        self._info_values["background"].setText(background_text)
        self._info_values["background"].setToolTip(background_text)
        scale = format_scale_text(metrics, self._measurement_config.pixel_pitch_um)
        self._info_values["scale"].setText(scale)
        self._info_values["scale"].setToolTip(scale)

    def _toggle_radial_window(self: "BeamQualityApp", checked: bool) -> None:
        """打开/收起独立径向剖线窗口 (不影响主窗口布局与既有剖面)。"""
        if self._radial_window is None:
            self._radial_window = RadialProfileWidget()
            self._radial_window.setWindowTitle("径向 / 圆环剖线")
            self._radial_window.resize(520, 640)
        self._radial_window.setVisible(checked)
        if checked and self._last_view is not None and self._last_metrics is not None:
            self._update_radial(self._last_view, self._last_metrics)

    def _update_radial(self: "BeamQualityApp", frame, metrics: FrameMetrics) -> None:
        """仅当径向窗口可见时重算 (空白/非有限帧由控件自身报失败)。"""
        window = self._radial_window
        if window is not None and window.isVisible():
            window.update_frame(frame, (metrics.cx, metrics.cy))

    # ------------------------------------------------------------ 离线文件加载
    def load_offline_image(
        self: "BeamQualityApp", path: str | Path | None = None
    ) -> FrameMetrics | None:
        """载入离线图像并按只读测量配置分析; 不打开/关闭任何帧源。

        启用暗场时先减暗帧再 ``analyze_frame(..., background=0.0)``; 默认配置
        与既有帧内中值背景分析完全等价。失败只提示, 返回 ``None``。
        """
        target = path
        if target is None:
            suffixes = " ".join(f"*{s}" for s in IMAGE_SUFFIXES)
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "载入离线图像",
                str(paths.data_subdir("beam_quality")),
                f"图像文件 ({suffixes})",
            )
            if not chosen:
                return None
            target = chosen
        try:
            raw = read_image_file(target)
            prepared = prepare_measurement_frame(raw, self._measurement_config)
            metrics = analyze_frame(
                prepared.frame,
                background=prepared.background,
                full_scale=full_scale(raw),
            )
        except (OSError, ValueError) as exc:
            logger.opt(exception=exc).warning("离线图像分析失败: {}", target)
            self.statusBar().showMessage(f"离线图像分析失败: {exc}", 8000)
            return None

        self._last_frame = raw
        self._last_view = prepared.frame
        self._last_metrics = metrics
        self._snapshot_btn.setEnabled(True)
        self._video.set_frame(prepared.frame, metrics, 0.0)
        self._profile.update_metrics(metrics)
        self._update_center_spread(metrics)
        self._update_confidence(metrics)
        self._update_measurement_readouts(metrics, prepared.background_source)
        self._update_radial(prepared.frame, metrics)
        self._info_values["resolution"].setText(
            f"{int(raw.shape[1])} x {int(raw.shape[0])}"
        )
        self._info_values["exposure"].setText("— (离线文件)")
        self.statusBar().showMessage(f"已分析离线图像: {target}", 5000)
        return metrics

    # ------------------------------------------------------------ 当前结果导出
    def export_result(
        self: "BeamQualityApp", path: str | Path | None = None
    ) -> Path | None:
        """导出当前帧指标 + 椭圆 + 高斯拟合 + 口径/曝光/时间戳 (JSON 或 CSV)。

        后缀决定格式 (``.json`` / ``.csv``); 写入失败只改状态栏, 不崩 UI。
        """
        metrics = self._last_metrics
        if metrics is None:
            self.statusBar().showMessage("暂无可导出的分析结果", 4000)
            return None
        target = path
        if target is None:
            default = paths.data_subdir("beam_quality") / (
                f"beam_result_{datetime.now():%Y%m%d_%H%M%S}.json"
            )
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "导出当前分析结果",
                str(default),
                "JSON 文件 (*.json);;CSV 文件 (*.csv)",
            )
            if not chosen:
                return None
            target = chosen
        suffix = Path(target).suffix.lower()
        if suffix not in (".json", ".csv"):
            self.statusBar().showMessage("导出格式仅支持 .json / .csv", 5000)
            return None

        source = self._source
        record = build_result_record(
            metrics,
            exposure_ms=source.exposure_ms if source is not None else None,
            source=self._source_descriptor() if source is not None else "离线/静止画面",
            background_source=self._last_background_source,
            pixel_pitch_um=self._measurement_config.pixel_pitch_um,
        )
        try:
            written = (
                export_result_json(record, target)
                if suffix == ".json"
                else export_result_csv(record, target)
            )
        except (OSError, ValueError) as exc:
            logger.opt(exception=exc).warning("分析结果导出失败: {}", target)
            self.statusBar().showMessage(f"导出失败: {exc}（目标 {target}）", 8000)
            return None
        self.statusBar().showMessage(f"已导出当前分析结果 → {written}", 5000)
        return written
