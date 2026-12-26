"""历史数据归档回放页面 (桌面外壳页 6, 纯离线)。

左侧为会话/归档导航, 右侧为详情区: 顶部展示该会话的标定光路信息, 中部
列出归档记录, 底部回放相位预览 / 实测画面 / 指标。复用 :mod:`archive_replay`
的扫描与回放能力, 对历史格式做一层可插拔适配 (:mod:`history_formats`):
存在时用其统一读取与标定字段, 缺失时回退到 ``archive_replay`` 的通用接口。

说明文字一律放在控件 ``tooltip`` 上, 页面正文不堆解释。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.slm.transfer_desktop import archive_replay as ar
from ao_shaping.utils.io.paths import data_subdir

__all__ = ["HistoryReplayPage"]

logger = logging.getLogger(__name__)


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    """float32 0..1 RGB → QPixmap。"""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    u8 = np.ascontiguousarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    if u8.size == 0:
        return QPixmap()
    image = QImage(
        u8.data,
        int(u8.shape[1]),
        int(u8.shape[0]),
        int(u8.strides[0]),
        QImage.Format.Format_RGB888,
    )
    return QPixmap.fromImage(image.copy())


def _gray_to_pixmap(frame: np.ndarray) -> QPixmap:
    """uint8 灰度 2D → QPixmap。"""
    arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    if arr.ndim != 2 or arr.size == 0:
        return QPixmap()
    image = QImage(
        arr.data,
        int(arr.shape[1]),
        int(arr.shape[0]),
        int(arr.strides[0]),
        QImage.Format.Format_Grayscale8,
    )
    return QPixmap.fromImage(image.copy())


#: 左侧导航与右侧记录的列 (名称 / 时间 / 大小)。
_ARCHIVE_COLUMNS: tuple[str, ...] = ("归档", "修改时间", "大小")

#: 回放视图的三个标签 (顺序对应 :class:`QStackedWidget`)。
_VIEW_LABELS: tuple[str, ...] = ("相位预览", "实测画面", "指标")

#: 扫描根切换按钮文案与提示。
_REFRESH_LABEL = "刷新"
_REFRESH_TIP = "重新扫描历史归档根目录 (不会打开或解码归档文件)"


class HistoryReplayPage(QWidget):
    """历史归档回放: 左侧会话导航 + 右侧标定光路信息与回放视图。"""

    #: 后台扫描完成时发出 (携带归档条目列表)。
    scanned = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._entries: list[ar.ArchiveEntry] = []
        self._payload: ar.ArchivePayload | None = None
        self._capture: ar.CaptureData | None = None
        self._scan_path: Path = data_subdir("debug")

        self._build_ui()
        self._schedule_scan()

    # ------------------------------------------------------------------ 布局
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

    def _build_left(self) -> QWidget:
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        title = QLabel("历史归档")
        title.setToolTip("按修改时间从新到旧排列的历史归档条目")
        bar.addWidget(title)
        bar.addStretch(1)
        refresh = QPushButton(_REFRESH_LABEL)
        refresh.setToolTip(_REFRESH_TIP)
        refresh.clicked.connect(self._schedule_scan)
        bar.addWidget(refresh)
        lay.addLayout(bar)

        self._list = QListWidget(box)
        self._list.setToolTip("选择一条归档后, 右侧展示标定光路信息与可回放内容")
        self._list.currentItemChanged.connect(self._on_select_entry)
        lay.addWidget(self._list, 1)

        self._status = QLabel("正在扫描历史归档…")
        self._status.setToolTip("扫描与解码状态")
        lay.addWidget(self._status)
        return box

    def _build_right(self) -> QWidget:
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self._calib_label = QLabel("尚未选择归档")
        self._calib_label.setWordWrap(True)
        self._calib_label.setToolTip("该会话归档中记录的标定光路信息 (ROI、光路、载波等)")
        lay.addWidget(self._calib_label)

        self._table = QTableWidget(0, len(_ARCHIVE_COLUMNS), box)
        self._table.setHorizontalHeaderLabels(list(_ARCHIVE_COLUMNS))
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setToolTip("归档内的记录; 点击一条后在下方回放其相位或实测画面")
        self._table.cellClicked.connect(self._on_select_record)
        lay.addWidget(self._table, 1)

        self._stack = QStackedWidget(box)
        self._stack.addWidget(self._phase_view())
        self._stack.addWidget(self._ccd_view())
        self._stack.addWidget(self._metric_view())
        lay.addWidget(self._stack, 2)

        nav = QHBoxLayout()
        nav.setContentsMargins(0, 0, 0, 0)
        self._prev = QPushButton("上一条")
        self._prev.setToolTip("切换到上一条记录的回放内容")
        self._prev.clicked.connect(self._step_record(-1))
        nav.addWidget(self._prev)
        self._next = QPushButton("下一条")
        self._next.setToolTip("切换到下一条记录的回放内容")
        self._next.clicked.connect(self._step_record(1))
        nav.addWidget(self._next)
        nav.addStretch(1)
        self._view_label = QLabel(_VIEW_LABELS[0])
        self._view_label.setToolTip("当前回放视图类型")
        nav.addWidget(self._view_label)
        lay.addLayout(nav)
        return box

    def _phase_view(self) -> QWidget:
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        self._phase_pix = QLabel(box)
        self._phase_pix.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._phase_pix.setToolTip("SLM 相位的灰度/色图预览")
        lay.addWidget(self._phase_pix, 1)
        return box

    def _ccd_view(self) -> QWidget:
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        self._ccd_pix = QLabel(box)
        self._ccd_pix.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ccd_pix.setToolTip("归档记录对应的实测 CCD 画面 (若有)")
        lay.addWidget(self._ccd_pix, 1)
        return box

    def _metric_view(self) -> QWidget:
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        self._metric_label = QLabel(box)
        self._metric_label.setWordWrap(True)
        self._metric_label.setToolTip("该记录携带的指标 / 拟合参数")
        lay.addWidget(self._metric_label, 1)
        return box

    # ------------------------------------------------------------------ 扫描
    def _schedule_scan(self) -> None:
        self._status.setText("正在扫描历史归档…")
        QTimer.singleShot(0, self._scan)

    def _scan(self) -> None:
        try:
            entries = self._discover(self._scan_path)
        except Exception as exc:
            logger.warning("历史归档扫描失败: %s", exc)
            self._status.setText(f"扫描失败: {exc}")
            return
        self._entries = entries
        self.scanned.emit(entries)
        self._fill_list(entries)
        self._status.setText(f"共 {len(entries)} 条归档")

    def _discover(self, root: Path) -> list[ar.ArchiveEntry]:
        """扫描归档根: 合并通用扫描与 :mod:`history_formats` 的新增格式, 按路径去重。"""
        merged: dict[Path, ar.ArchiveEntry] = {}
        try:
            for entry in ar.discover_archives(root):
                merged[entry.path] = entry
        except Exception as exc:
            logger.warning("通用归档扫描失败: %s", exc)
        try:
            from ao_shaping.gui.slm.transfer_desktop import history_formats as hf

            for entry in hf.discover_history(root):
                merged[entry.path] = entry
        except Exception as exc:
            logger.debug("历史格式模块不可用, 回退通用扫描: %s", exc)
        return sorted(merged.values(), key=lambda e: e.mtime, reverse=True)

    def _fill_list(self, entries: list[ar.ArchiveEntry]) -> None:
        self._list.clear()
        for entry in entries:
            item = QListWidgetItem(entry.relative)
            item.setToolTip(
                f"路径: {entry.path}\n类型: {entry.kind}\n"
                f"大小: {entry.size_bytes} B"
            )
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self._list.addItem(item)

    # ------------------------------------------------------------------ 选择
    def _on_select_entry(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(entry, ar.ArchiveEntry):
            return
        self._show_calibration(entry)
        self._load_payload(entry)

    def _show_calibration(self, entry: ar.ArchiveEntry) -> None:
        fields = self._calib_fields(entry)
        if not fields:
            self._calib_label.setText("该归档未记录标定光路信息")
            return
        self._calib_label.setText(
            "\n".join(f"{k}: {v}" for k, v in fields.items())
        )

    def _calib_fields(self, entry: ar.ArchiveEntry) -> dict[str, str]:
        try:
            from ao_shaping.gui.slm.transfer_desktop import history_formats as hf

            return dict(hf.calibration_fields(entry))
        except Exception:
            return {}

    def _load_payload(self, entry: ar.ArchiveEntry) -> None:
        try:
            payload = self._load_history(entry)
        except Exception as exc:
            logger.warning("归档解码失败 %s: %s", entry.path, exc)
            self._status.setText(f"解码失败: {exc}")
            self._table.setRowCount(0)
            self._reset_views("归档解码失败, 无内容可回放")
            return
        self._payload = payload
        self._fill_records(payload)
        if payload.records:
            self._show_record(payload.records[0])
        else:
            self._reset_views("该归档没有可回放记录")

    def _load_history(self, entry: ar.ArchiveEntry) -> ar.ArchivePayload:
        try:
            from ao_shaping.gui.slm.transfer_desktop import history_formats as hf

            return hf.load_history(entry)
        except Exception:
            return ar.load_archive(entry)

    def _fill_records(self, payload: ar.ArchivePayload) -> None:
        self._table.setRowCount(len(payload.records))
        for row, rec in enumerate(payload.records):
            name = QTableWidgetItem(rec.label)
            name.setToolTip(f"记录序号 {rec.index}")
            self._table.setItem(row, 0, name)
            time_text = payload.entry.relative
            time_item = QTableWidgetItem(time_text)
            time_item.setToolTip("所属归档路径")
            self._table.setItem(row, 1, time_item)
            size = QTableWidgetItem(str(payload.entry.size_bytes))
            size.setToolTip("归档文件字节数")
            self._table.setItem(row, 2, size)

    def _on_select_record(self, row: int, _col: int) -> None:
        if self._payload is None:
            return
        records = self._payload.records
        if 0 <= row < len(records):
            self._show_record(records[row])

    def _step_record(self, delta: int):
        def _go() -> None:
            if self._payload is None or not self._payload.records:
                return
            current = self._table.currentRow()
            nxt = current + delta
            if nxt < 0 or nxt >= len(self._payload.records):
                return
            self._table.setCurrentRow(nxt)
            self._show_record(self._payload.records[nxt])

        return _go

    # ------------------------------------------------------------------ 回放
    def _show_record(self, rec: ar.ArchiveRecord) -> None:
        self._capture = None
        self._phase_pix.clear()
        self._ccd_pix.clear()
        self._metric_label.setText("")

        if rec.phase is not None:
            self._render_phase(rec.phase)
            self._stack.setCurrentIndex(0)
            self._view_label.setText(_VIEW_LABELS[0])
        elif rec.ccd_path is not None:
            self._render_capture(rec.ccd_path)
            self._stack.setCurrentIndex(1)
            self._view_label.setText(_VIEW_LABELS[1])
        else:
            self._render_metrics(rec.metrics)
            self._stack.setCurrentIndex(2)
            self._view_label.setText(_VIEW_LABELS[2])

    def _render_phase(self, phase: object) -> None:
        try:
            arr = np.nan_to_num(np.asarray(phase, dtype=np.float32))
            wrapped = np.mod(arr, 2.0 * np.pi)
            gray = wrapped / (2.0 * np.pi) * float(ar.preview_max_gray())
            rgb = ar.phase_to_preview(gray)
            self._phase_pix.setPixmap(_rgb_to_pixmap(rgb))
        except Exception as exc:
            self._phase_pix.setText(f"相位预览不可用: {exc}")

    def _render_capture(self, path: Path) -> None:
        try:
            cap = ar.load_capture(path)
        except Exception as exc:
            self._ccd_pix.setText(f"实测画面不可用: {exc}")
            return
        self._capture = cap
        self._ccd_pix.setPixmap(_gray_to_pixmap(cap.display_frame))

    def _render_metrics(self, metrics: dict) -> None:
        if not metrics:
            self._metric_label.setText("该记录没有指标字段")
            return
        self._metric_label.setText(
            "\n".join(f"{k}: {v}" for k, v in metrics.items())
        )

    def _reset_views(self, text: str) -> None:
        self._phase_pix.setText(text)
        self._ccd_pix.setText("")
        self._metric_label.setText("")
        self._stack.setCurrentIndex(0)
        self._view_label.setText(_VIEW_LABELS[0])
