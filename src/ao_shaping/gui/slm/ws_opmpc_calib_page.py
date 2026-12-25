"""WS-OPMPC 标定 JSON 自动生成子页面（Stage 0+1 单会话采集）。

边界
----
* 本模块只做 Qt 交互与子进程编排；真正的采集逻辑仍由
  ``scripts/slm/dynamic_closed_loop_stage01_20261223.py --execute`` 负责；
* 脚本在独立线程中启动，不阻塞页面；生成器可注入，便于离屏测试；
* 采集成功后返回 ``record.json`` 路径，由主页面回填 Stage 1 标定输入框。
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "DEFAULT_OUT_ROOT",
    "Stage1CalibDialog",
    "Stage1CalibRun",
    "generate_stage1_record",
]

REPO_ROOT = Path(__file__).resolve().parents[4]
STAGE1_SCRIPT = REPO_ROOT / "scripts/slm/dynamic_closed_loop_stage01_20261223.py"
DEFAULT_OUT_ROOT = REPO_ROOT / "data/debug/dynamic_closed_loop_20261223"
_SUBPROCESS_TIMEOUT_S = 7200.0
_MAX_LOG_CHARS = 12000


@dataclass(frozen=True)
class Stage1CalibRun:
    """一次 Stage 1 生成结果（``record_path`` 仅在 ``ok`` 时非空）。"""

    ok: bool
    record_path: Path | None
    log: str


def _record_status(record: Path) -> tuple[bool, str]:
    if not record.is_file():
        return False, "未生成 record.json"
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"record.json 解析失败: {exc}"
    verdict = data.get("verdict")
    if verdict != "STAGE01_COMPLETE":
        return False, f"标定未完成 (verdict={verdict!r})"
    return True, "record.json 校验通过"


def generate_stage1_record(
    out_dir: Path | str,
    wait_until_idle_s: int = 3600,
    post_acquire_delay_s: int = 0,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> Stage1CalibRun:
    """运行 Stage 0+1 单会话采集脚本并校验生成的 ``record.json``。"""
    out_path = Path(out_dir)
    if not STAGE1_SCRIPT.is_file():
        return Stage1CalibRun(False, None, f"缺少采集脚本: {STAGE1_SCRIPT}")
    cmd = [
        sys.executable,
        str(STAGE1_SCRIPT),
        "--execute",
        "--out",
        str(out_path),
        "--wait-until-idle",
        str(int(wait_until_idle_s)),
        "--post-acquire-delay-s",
        str(int(post_acquire_delay_s)),
    ]
    run = runner or subprocess.run
    try:
        proc = run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("启动 Stage 1 采集脚本失败: {}", exc)
        return Stage1CalibRun(False, None, f"启动采集脚本失败: {exc!r}")
    log = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    ok, why = _record_status(out_path / "record.json")
    if not ok:
        log = f"{log}\n[校验] {why} (returncode={proc.returncode})".strip()
    return Stage1CalibRun(ok, out_path / "record.json" if ok else None, log[-_MAX_LOG_CHARS:])


class _CalibWorker(QThread):
    """在后台线程运行注入的生成器，避免阻塞页面事件循环。"""

    done = Signal(object)

    def __init__(
        self,
        generator: Callable[[Path, int, int], Stage1CalibRun],
        out_dir: Path,
        wait_until_idle_s: int,
        post_acquire_delay_s: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._generator = generator
        self._out_dir = out_dir
        self._wait_s = int(wait_until_idle_s)
        self._delay_s = int(post_acquire_delay_s)

    def run(self) -> None:
        try:
            res = self._generator(self._out_dir, self._wait_s, self._delay_s)
        except Exception as exc:  # policy: 线程顶层统一转成失败结果
            logger.exception("Stage 1 标定生成异常")
            res = Stage1CalibRun(False, None, f"生成失败: {exc!r}")
        self.done.emit(res)


class Stage1CalibDialog(QDialog):
    """自动生成 Stage 1 标定 JSON 的子页面；成功后 ``record_path`` 指向新文件。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        generator: Callable[[Path, int, int], Stage1CalibRun] | None = None,
        default_out_dir: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("自动生成 Stage 1 标定 JSON")
        self.resize(780, 540)
        self._generator = generator or generate_stage1_record
        self._worker: _CalibWorker | None = None
        self.record_path: Path | None = None
        self._build_ui(default_out_dir)

    def _build_ui(self, default_out_dir: Path | None) -> None:
        root = QVBoxLayout(self)
        form = QFormLayout()
        out_row = QHBoxLayout()
        self._out_edit = QLineEdit(str(default_out_dir or self._default_out_dir()))
        self._out_browse = QPushButton("浏览…")
        self._out_browse.clicked.connect(self._browse_out_dir)
        out_row.addWidget(self._out_edit, 1)
        out_row.addWidget(self._out_browse)
        form.addRow("输出目录", out_row)

        self._wait_spin = QSpinBox()
        self._wait_spin.setRange(0, 7200)
        self._wait_spin.setValue(3600)
        self._wait_spin.setSuffix(" s")
        self._wait_spin.setToolTip("等待台架设备锁释放的最长时间；台架被占用时在此排队")
        form.addRow("等待设备锁", self._wait_spin)

        self._delay_spin = QSpinBox()
        self._delay_spin.setRange(0, 600)
        self._delay_spin.setValue(0)
        self._delay_spin.setSuffix(" s")
        self._delay_spin.setToolTip("获锁后额外冷却；若刚结束其他 SLM 会话请设为 210s（排队时自动不低于 210s）")
        form.addRow("获锁后冷却", self._delay_spin)
        root.addLayout(form)

        self._status = QLabel(
            "尚未开始：将执行一次 Stage 0+1 单会话采集（独占 SLM 与 CCD）；"
            "采集脚本固定使用 SLM#1 / CCD#0，与页面旋钮不一致时请先生成再改选"
        )
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color: #8c96a8; font-size: 11px;")
        root.addWidget(self._status)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("采集脚本输出")
        root.addWidget(self._log, 1)

        btn_row = QHBoxLayout()
        self._start_btn = QPushButton("开始生成")
        self._start_btn.clicked.connect(self._start)
        self._use_btn = QPushButton("使用该标定")
        self._use_btn.setEnabled(False)
        self._use_btn.clicked.connect(self.accept)
        self._close_btn = QPushButton("关闭")
        self._close_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._start_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._use_btn)
        btn_row.addWidget(self._close_btn)
        root.addLayout(btn_row)

    @staticmethod
    def _default_out_dir() -> Path:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return DEFAULT_OUT_ROOT / f"stage01_gui_{stamp}"

    def _browse_out_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择标定输出目录", self._out_edit.text())
        if chosen:
            self._out_edit.setText(chosen)

    def _set_busy(self, busy: bool) -> None:
        for w in (self._start_btn, self._out_edit, self._out_browse, self._wait_spin, self._delay_spin):
            w.setEnabled(not busy)
        self._close_btn.setEnabled(not busy)
        self._use_btn.setEnabled(not busy and self.record_path is not None)

    def _start(self) -> None:
        if self._worker is not None:
            return
        out_dir = Path(self._out_edit.text().strip() or str(self._default_out_dir()))
        self.record_path = None
        self._log.clear()
        self._status.setText("正在运行 Stage 0+1 单会话采集…请勿在光束质量页占用 SLM 与 CCD")
        self._status.setStyleSheet("color: #e0a355; font-size: 11px;")
        self._set_busy(True)
        worker = _CalibWorker(
            self._generator, out_dir, self._wait_spin.value(), self._delay_spin.value(), self
        )
        worker.done.connect(self._on_done)
        worker.finished.connect(self._on_thread_finished)
        self._worker = worker
        worker.start()

    def _on_done(self, res: Stage1CalibRun) -> None:
        self._log.setPlainText(res.log or "(采集脚本无输出)")
        if res.ok and res.record_path is not None:
            self.record_path = res.record_path
            self._status.setText(f"标定生成完成：{res.record_path}")
            self._status.setStyleSheet("color: #57a773; font-size: 11px;")
        else:
            self._status.setText("标定生成失败，请检查下方日志与光路/设备状态")
            self._status.setStyleSheet("color: #e0575a; font-size: 11px;")

    def _on_thread_finished(self) -> None:
        self._worker = None
        self._set_busy(False)

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            QMessageBox.information(self, "采集进行中", "Stage 1 采集尚未结束，请等待完成后再关闭。")
            event.ignore()
            return
        super().closeEvent(event)
