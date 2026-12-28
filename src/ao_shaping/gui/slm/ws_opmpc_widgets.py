"""SLM/CCD 轻量 PySide6 实时预览与双曲线收敛趋势控件（可跨桌面页面复用，零 torch / 零驱动依赖）。"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.utils.image.offaxis_roi import TargetSpec, validate_target_geometry
from ao_shaping.utils.slm.offaxis_calibration import FULL_H, FULL_W, Stage1Calibration, summarize_stage1_record

__all__ = [
    "DualTrendChart",
    "ImageCanvas",
    "OffaxisDirectionControl",
    "PauseExportControl",
    "RoiOverrideControl",
    "array_to_pixmap",
    "inferno_lut",
    "phase_lut",
    "preflight_start_params",
    "read_current_roi_size",
    "summarize_stage1_direction",
]

_MAX_TREND_POINTS = 240

_OFFAXIS_DIRECTION_TIPS: tuple[tuple[str, str], ...] = (
    ("auto", "自动（默认）：+1 级沿 CCD 长边方向偏移，按 CCD 像素坐标取方向"),
    ("x+", "+1 级沿 CCD 像素坐标 +x（列增大）方向偏移"),
    ("x-", "+1 级沿 CCD 像素坐标 -x（列减小）方向偏移"),
    ("y+", "+1 级沿 CCD 像素坐标 +y（行增大）方向偏移"),
    ("y-", "+1 级沿 CCD 像素坐标 -y（行减小）方向偏移"),
    ("original", "沿用 Stage 1 标定记录中的原始载波方向"),
)


def inferno_lut() -> np.ndarray:
    """轻量 256 级热图 LUT（RGB uint8），避免渲染热路径依赖 matplotlib。"""
    anchors = np.array(
        [
            [0, 0, 4],
            [40, 11, 84],
            [101, 21, 110],
            [159, 42, 99],
            [212, 72, 66],
            [245, 125, 21],
            [250, 193, 39],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, len(anchors))
    xi = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.interp(xi, xs, anchors[:, c]) for c in range(3)], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def phase_lut() -> np.ndarray:
    """轻量 256 级循环相位 LUT（RGB uint8）。"""
    anchors = np.array(
        [
            [32, 36, 86],
            [49, 130, 189],
            [189, 215, 231],
            [230, 145, 92],
            [152, 46, 74],
            [32, 36, 86],
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, len(anchors))
    xi = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.interp(xi, xs, anchors[:, c]) for c in range(3)], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


_INFERNO = inferno_lut()
_PHASE_CMAP = phase_lut()


def array_to_pixmap(arr: np.ndarray, *, phase_mode: bool = False) -> QPixmap:
    """将 2D 浮点光斑/相位矩阵快速伪彩映射为 ``QPixmap``。"""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        return QPixmap()
    if phase_mode:
        norm = np.clip(np.mod(a, float(2.0 * np.pi)) / float(2.0 * np.pi), 0.0, 1.0)
        lut = _PHASE_CMAP
    else:
        hi = float(np.percentile(a, 99.6)) if float(a.max()) > 0.0 else 1.0
        norm = np.clip(a / max(hi, 1e-9), 0.0, 1.0)
        lut = _INFERNO
    idx = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(lut[idx])
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class ImageCanvas(QFrame):
    """带标题的等比自适应 2D 光斑/相位显示画布。"""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self._title = QLabel(title)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QFont()
        font.setBold(True)
        self._title.setFont(font)
        layout.addWidget(self._title)

        self._img_label = QLabel("等待帧…")
        self._img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_label.setMinimumSize(180, 180)
        self._img_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img_label.setStyleSheet("background-color: #0b0b12; color: #8c96a8;")
        layout.addWidget(self._img_label, 1)
        self._pixmap: QPixmap | None = None

    def set_array(self, arr: np.ndarray, *, phase_mode: bool = False) -> None:
        self._pixmap = array_to_pixmap(arr, phase_mode=phase_mode)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            self._img_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._img_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()


class DualTrendChart(QFrame):
    """轻量三曲线实时收敛趋势图（Pearson 蓝 + Core CV 珊瑚红 + PIB 绿 + 门限虚线）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumHeight(130)
        self._pearson: deque[float] = deque(maxlen=_MAX_TREND_POINTS)
        self._cv: deque[float] = deque(maxlen=_MAX_TREND_POINTS)
        self._pib: deque[float] = deque(maxlen=_MAX_TREND_POINTS)
        self._p_gate = 0.75
        self._cv_gate = 0.35
        self.setToolTip("PIB = target 框内扣背景能量 / 整窗扣背景能量（与 EE 同口径）")

    def set_gates(self, p_gate: float, cv_gate: float) -> None:
        self._p_gate = p_gate
        self._cv_gate = cv_gate
        self.update()

    def clear(self) -> None:
        self._pearson.clear()
        self._cv.clear()
        self._pib.clear()
        self.update()

    def append(self, pearson: float, core_cv: float, pib: float = 0.0) -> None:
        self._pearson.append(float(np.clip(pearson, 0.0, 1.0)))
        self._cv.append(float(np.clip(core_cv, 0.0, 1.2)))
        self._pib.append(float(np.clip(pib, 0.0, 1.0)))
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(36, 18, -14, -20)
        if rect.width() <= 20 or rect.height() <= 20:
            return

        painter.setPen(QPen(QColor("#667085"), 1.0))
        painter.drawRect(rect)

        def _y(val: float) -> float:
            clamped = max(0.0, min(1.0, val))
            return rect.bottom() - clamped * rect.height()

        painter.setPen(QPen(QColor("#4a9eff"), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(int(rect.left()), int(_y(self._p_gate)), int(rect.right()), int(_y(self._p_gate)))
        painter.setPen(QPen(QColor("#e0575a"), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(int(rect.left()), int(_y(self._cv_gate)), int(rect.right()), int(_y(self._cv_gate)))

        painter.setPen(QColor("#4a9eff"))
        painter.drawText(rect.left() + 6, rect.top() - 4, f"Pearson (≥{self._p_gate:.2f})")
        painter.setPen(QColor("#e0575a"))
        painter.drawText(rect.left() + 140, rect.top() - 4, f"Core CV (≤{self._cv_gate:.2f})")
        painter.setPen(QColor("#2ca02c"))
        painter.drawText(rect.left() + 292, rect.top() - 4, "PIB")

        n = len(self._pearson)
        if n < 2:
            return

        def _draw_series(vals: deque[float], color: str) -> None:
            painter.setPen(QPen(QColor(color), 2.0))
            pts = [
                QPointF(rect.left() + (i / max(n - 1, 1)) * rect.width(), _y(v))
                for i, v in enumerate(vals)
            ]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

        _draw_series(self._pearson, "#4a9eff")
        _draw_series(self._cv, "#e0575a")
        _draw_series(self._pib, "#2ca02c")


class PauseExportControl(QWidget):
    """暂停导出相位控件：勾选开关、CSV 目标路径与浏览按钮。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.enabled_cb = QCheckBox("暂停时导出相位")
        self.enabled_cb.setChecked(True)
        self.enabled_cb.setToolTip(
            "暂停自动把当前 SLM 灰度写为 CSV（Santec 格式），供光束分析页重新加载。"
        )
        self.path_edit = QLineEdit(str(Path.home() / "ws_opmpc_pause_phase.csv"))
        self.path_edit.setPlaceholderText("暂停导出路径（CSV）")
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._browse)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.enabled_cb)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)

    def _browse(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self, "暂停导出 SLM 相位（CSV）", self.path_edit.text(), "CSV 文件 (*.csv)"
        )
        if chosen:
            self.path_edit.setText(chosen)

    def export_if_enabled(
        self, save_fn: Callable[[str], object], log_fn: Callable[[str], None]
    ) -> None:
        """勾选时调用 ``save_fn`` 导出当前相位，并回写实际路径与日志。"""
        if not self.enabled_cb.isChecked():
            return
        exported = str(save_fn(self.path_edit.text()))
        self.path_edit.setText(exported)
        log_fn(f"暂停已导出 SLM 相位: {exported}")


class RoiOverrideControl(QWidget):
    """相机 ROI 覆盖控件：勾选后按指定 W×H 运行（可生成更大的目标形状）。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        default_size: tuple[int, int] = (768, 768),
    ) -> None:
        super().__init__(parent)
        self.override_cb = QCheckBox("覆盖")
        self.override_cb.setToolTip("勾选后按指定相机 ROI 运行；不勾选则跟随 Stage 1 标定 ROI")
        self.w_spin = QSpinBox()
        self.h_spin = QSpinBox()
        for spin, limit, init in (
            (self.w_spin, FULL_W, default_size[0]),
            (self.h_spin, FULL_H, default_size[1]),
        ):
            spin.setRange(64, int(limit))
            spin.setSingleStep(8)
            spin.setValue(int(init))
            spin.setEnabled(False)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.override_cb)
        for label, spin in (("W", self.w_spin), ("H", self.h_spin)):
            row.addWidget(QLabel(label))
            row.addWidget(spin)
        self._callback: Callable[[], None] | None = None

    def override_size(self) -> tuple[int, int] | None:
        """勾选覆盖时返回 ``(w, h)``，否则返回 ``None``（跟随标定 ROI）。"""
        if not self.override_cb.isChecked():
            return None
        return (int(self.w_spin.value()), int(self.h_spin.value()))

    def connect_changed(self, callback: Callable[[], None]) -> None:
        """绑定勾选或尺寸变化后的无参回调（同时同步尺寸框可用态）。"""
        self._callback = callback
        self.override_cb.toggled.connect(self._on_toggle)
        self.w_spin.valueChanged.connect(self._on_value_changed)
        self.h_spin.valueChanged.connect(self._on_value_changed)

    def _on_toggle(self, checked: bool) -> None:
        self.w_spin.setEnabled(checked)
        self.h_spin.setEnabled(checked)
        self._fire()

    def _on_value_changed(self, _value: int) -> None:
        self._fire()

    def _fire(self) -> None:
        if self._callback is not None:
            self._callback()


def summarize_stage1_direction(
    path: str | Path,
    direction: str,
    roi_size: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    """校验标定与当前 ROI 下所选离轴方向是否可用，并生成摘要。"""
    ok, msg = summarize_stage1_record(Path(path))
    if not ok:
        return ok, msg
    try:
        cal = Stage1Calibration.from_record_file(path)
        if roi_size is not None:
            cal = cal.with_roi(roi_size)
        cal = cal.with_direction(direction)
        return True, f"离轴方向 {direction} | {cal.summary_text()}"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"离轴方向 {direction} 不可用: {exc}"


def read_current_roi_size(
    stage1_path: str,
    override: tuple[int, int] | None,
) -> tuple[int, int]:
    """覆盖 ROI 优先，其次读取 Stage 1 标定 ROI，失败或未指定时回退 512×512。"""
    if override is not None:
        return override
    text = str(stage1_path or "").strip()
    path = Path(text) if text else None
    if path is not None and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            roi = data["stage1c_carrier_roi"]["roi_actual_size"]
            w, h = int(roi[0]), int(roi[1])
            if w > 0 and h > 0:
                return (w, h)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
            pass
    return (512, 512)


def _load_calibration_for_start(use_hardware: bool, stage1_path: str) -> Stage1Calibration:
    if use_hardware:
        if not stage1_path:
            raise ValueError("真实台架模式必须先选择 Stage 1 标定文件")
        try:
            return Stage1Calibration.from_record_file(stage1_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Stage 1 标定文件无法读取：{exc}") from exc
    if stage1_path and Path(stage1_path).is_file():
        try:
            return Stage1Calibration.from_record_file(stage1_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return Stage1Calibration.default_simulated()
    return Stage1Calibration.default_simulated()


def preflight_start_params(
    *,
    use_hardware: bool,
    stage1_path: str,
    direction: str,
    roi_size: tuple[int, int] | None,
    target_kwargs: Mapping[str, Any],
) -> tuple[Stage1Calibration, TargetSpec]:
    """启动前校验标定、ROI、离轴方向与目标几何；失败抛含原因与处理方向的 ValueError。"""
    cal = _load_calibration_for_start(use_hardware, str(stage1_path or "").strip())
    try:
        if roi_size is not None:
            cal = cal.with_roi(tuple(roi_size))
        cal = cal.with_direction(direction)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"标定/ROI/离轴方向预检未通过：{exc}") from exc
    try:
        target = TargetSpec(**dict(target_kwargs))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"目标参数无效：{exc}") from exc
    try:
        validate_target_geometry(
            target,
            cal.roi_size,
            zero_xy_ccd=cal.zero_xy_ccd,
            roi_center_xy=cal.roi_center,
        )
    except ValueError as exc:
        raise ValueError(
            f"目标几何预检未通过：{exc}\n"
            "请调整目标半宽/半高、中心偏移、ROI 覆盖或离轴方向后重试。"
        ) from exc
    return cal, target


class OffaxisDirectionControl(QComboBox):
    """离轴 +1 级方向控件（按 CCD 坐标；选项说明只放 tooltip，运行中由页面禁用）。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        for key, tip in _OFFAXIS_DIRECTION_TIPS:
            self.addItem(key, key)
            self.setItemData(self.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.setToolTip("离轴 +1 级在 CCD 像素坐标下的偏移方向；切换后按所选方向刷新标定摘要")
        self.setCurrentIndex(0)
        self._callback = on_changed
        self.currentIndexChanged.connect(self._emit_changed)

    def direction(self) -> str:
        """返回当前方向键（auto / x+ / x- / y+ / y- / original）。"""
        return str(self.currentData() or "auto")

    def _emit_changed(self, _index: int) -> None:
        if self._callback is not None:
            self._callback()
