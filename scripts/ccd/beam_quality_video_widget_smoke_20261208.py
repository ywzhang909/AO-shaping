"""beam_quality 通用 VideoWidget 真机验收: 并排 / 灰度 / 均衡 / 双帧 / ROI。

设备: 大恒 MER-131-210U3M NIR, sn 209446218 (cam_id=0), 只取帧,
不占用 SLM / 激光。脚本先拿 bench 设备锁 (``DeviceLock.default()``),
再启动 ``BeamQualityApp``; 切换全部走**工具栏控件** (复现用户路径),
并保存每一步截图与 ``report.json``。

覆盖项:
1. 单帧参照;
2. 并排: 无第二帧时左原图 / 右处理后;
3. 灰度开关 (相机本身 8-bit mono, 视觉无变化, 但工具栏与内部状态须一致);
4. 全局均衡 / CLAHE;
5. 双真实帧并排 (暂停 UI 轮询后先后取两帧, 报告两 pane 差异);
6. ROI 框选放大 (真实 eventFilter press/move/release, 框住光斑);
7. 双击复位;
8. 关闭相机后核对 ``_source is None`` 并释放设备锁。

用法::

    .\\.venv\\Scripts\\python.exe scripts/ccd/beam_quality_video_widget_smoke_20261208.py \
        --out data/debug/hw_video_widget_20261208_v2

证据: ``<out>/report.json``、``<out>/device_release.json`` 与 8 张 PNG。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import numpy as np

from ao_shaping.utils.io.file import ROOT_DIR

DEFAULT_OUT = ROOT_DIR / "data/debug/hw_video_widget_20261208_v2"


def _drain(seconds: float) -> None:
    """在给定秒数内跑 Qt 事件循环 (帧源线程推帧、UI 定时器取帧与重绘)。"""
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)


def _save(widget, path: Path) -> Path:
    """保存控件截图, 返回路径。"""
    shot = widget.grab()
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = shot.save(str(path))
    print(f"[shot] {path.name} ok={ok} {shot.width()}x{shot.height()}")
    return path


def _toolbar_state(video) -> dict:
    """工具栏可见状态与内部状态, 用于证明两者一致。"""
    return {
        "grayscale_check": video._grayscale_check.isChecked(),
        "side_by_side_check": video._side_by_side_check.isChecked(),
        "equalize_combo": video._equalize_combo.currentText(),
        "internal_grayscale": video._grayscale,
        "internal_side_by_side": video._side_by_side,
        "internal_equalize": video._equalize_mode,
        "roi": [round(float(v), 4) for v in video._roi] if video._roi else None,
    }


def _frame_stats(arr, full_scale: float = 255.0) -> dict:
    a = np.asarray(arr)
    f = a.astype(np.float64)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "min": float(f.min()),
        "max": float(f.max()),
        "mean": round(float(f.mean()), 4),
        "sat_frac_995": round(float(np.mean(f >= full_scale * 0.995)), 6),
    }


def _pane_diff(video) -> dict | None:
    """并排两 pane 显示数组的差异 (证明是两个不同帧, 而不是同一帧复制)。"""
    left = video._display_arrays.get("left")
    right = video._display_arrays.get("right")
    if left is None or right is None or left.shape != right.shape:
        return None
    d = np.abs(left.astype(np.int16) - right.astype(np.int16))
    return {
        "mean_abs_diff": round(float(d.mean()), 4),
        "max_abs_diff": int(d.max()),
        "changed_frac": round(float(np.mean(d > 0)), 5),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--exposure", type=float, default=5.0, help="曝光 ms")
    ap.add_argument("--warmup-s", type=float, default=7.0)
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock = DeviceLock.default()
    if not lock.acquire(timeout=90):
        print("[FAIL] bench 设备锁被占:", lock.holder())
        return 4
    print("[lock] acquired:", lock.path, "holder=", lock.holder())

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = BeamQualityApp()
    win.resize(1680, 1000)
    win.show()
    _drain(0.5)

    report: dict = {"device_lock": {"path": str(lock.path)}}
    screenshots: list[str] = []
    try:
        names = [
            win._source_combo.itemText(i) for i in range(win._source_combo.count())
        ]
        idx = next(
            (i for i, n in enumerate(names) if n.lower().startswith("daheng")), 0
        )
        print(f"[gui] sources={names} -> pick #{idx} {names[idx]!r}")
        win._source_combo.setCurrentIndex(idx)
        win._cam_id_spin.setValue(0)
        win._exposure_spin.setValue(args.exposure)
        _drain(0.3)

        win.open_source()
        print("[gui] open_source() issued, waiting", args.warmup_s, "s")
        _drain(args.warmup_s)

        fs = win._source
        if fs is None:
            _save(win, out_dir / "00_open_failed.png")
            print("[FAIL] 帧源未打开; 状态栏:", win.statusBar().currentMessage())
            return 2

        cam = getattr(fs, "_cam", None)
        video = win._video
        drained = fs.drain_latest()
        raw_latest = drained[0] if drained is not None else win._last_frame
        full_scale = (
            float(cam.effective_full_scale(raw_latest))
            if cam is not None and raw_latest is not None
            else 255.0
        )
        report.update(
            {
                "source": type(fs).__name__,
                "source_fps": round(float(fs.fps), 2),
                "cam_type": type(cam).__name__ if cam is not None else None,
                "cam_serial": getattr(cam, "serial_number", None),
                "cam_bit_depth": getattr(cam, "bit_depth", None),
                "cam_exposure_ms": (
                    float(cam.get_exposure_time_ms()) if cam is not None else None
                ),
                "cam_window": (
                    cam.get_window()
                    if cam is not None and hasattr(cam, "get_window")
                    else None
                ),
                "effective_full_scale": full_scale,
                "raw_frame": (
                    _frame_stats(raw_latest, full_scale)
                    if raw_latest is not None
                    else None
                ),
            }
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))

        # 0) 单帧 + 全部关闭 —— 参照
        screenshots.append(str(_save(win, out_dir / "00_single_pane_raw.png")))
        report["state_00_single"] = _toolbar_state(video)

        # 1) 工具栏点「并排」—— 左原图 / 右处理后
        video._side_by_side_check.click()
        _drain(1.5)
        screenshots.append(str(_save(win, out_dir / "01_side_by_side_raw.png")))
        report["state_01_sbs_raw"] = _toolbar_state(video)
        assert video._side_by_side, "并排未被勾选"

        # 2) 工具栏点「灰度」—— 相机本身是 8-bit mono, 视觉无变化, 但状态须同步
        video._grayscale_check.click()
        _drain(1.2)
        screenshots.append(str(_save(win, out_dir / "02_side_by_side_gray.png")))
        report["state_02_gray"] = _toolbar_state(video)
        assert video._grayscale, "灰度未被勾选"

        # 3) 工具栏下拉选 CLAHE
        video._equalize_combo.setCurrentIndex(2)
        _drain(1.5)
        screenshots.append(str(_save(win, out_dir / "03_side_by_side_gray_clahe.png")))
        report["state_03_clahe"] = _toolbar_state(video)
        assert video._equalize_mode == "clahe", "CLAHE 未生效"

        # 4) 双真实帧并排 —— 暂停 UI 轮询, 先后取两帧, 左帧 + 右帧
        video._second_raw = None
        win._poll_timer.stop()
        first_drained = None
        for _ in range(6):
            got = fs.drain_latest()
            if got is not None:
                first_drained = got[0]
                break
            _drain(0.05)
        _drain(0.35)
        second_drained = None
        for _ in range(6):
            got = fs.drain_latest()
            if got is not None:
                second_drained = got[0]
                break
            _drain(0.05)
        if first_drained is None or second_drained is None:
            report["two_frame"] = {"error": "未取到两帧"}
            print("[FAIL] 双帧采样失败")
            win._poll_timer.start()
        else:
            video.set_frame(first_drained, win._last_metrics, fs.fps)
            video.set_second_frame(second_drained, None, fs.fps)
            _drain(0.15)
            screenshots.append(str(_save(win, out_dir / "04_two_real_frames.png")))
            report["two_frame"] = {
                "first": _frame_stats(first_drained, full_scale),
                "second": _frame_stats(second_drained, full_scale),
                "display_diff": _pane_diff(video),
            }
            print("[two_frame]", json.dumps(report["two_frame"], ensure_ascii=False))
            video.set_second_frame(None)
            win._poll_timer.start()
            _drain(0.5)

        # 5) ROI 框选放大 —— 框住光斑, 走真实 eventFilter (press / move / release)
        label = video._label
        rect = video._display_rects.get("left")
        assert rect is not None, "左 pane 尚无显示矩形"
        metrics = win._last_metrics
        cx = float(getattr(metrics, "cx", rect.x() + rect.width() * 0.5))
        cy = float(getattr(metrics, "cy", rect.y() + rect.height() * 0.5))

        def _norm_to_widget(nx: float, ny: float) -> QPointF:
            return QPointF(rect.x() + nx * rect.width(), rect.y() + ny * rect.height())

        # cx/cy 是显示图 (整帧) 的像素坐标 -> 归一化
        frame_h, frame_w = video._display_arrays["left"].shape[:2]
        nx, ny = cx / frame_w, cy / frame_h
        x0, x1 = max(0.02, nx - 0.12), min(0.98, nx + 0.12)
        y0, y1 = max(0.02, ny - 0.14), min(0.98, ny + 0.14)
        start_pt = _norm_to_widget(x0, y0)
        end_pt = _norm_to_widget(x1, y1)
        print(
            f"[roi] centre norm=({nx:.3f},{ny:.3f}) "
            f"box=({x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f})"
        )

        def _mouse(etype, pos, button=Qt.MouseButton.LeftButton):
            ev = QMouseEvent(
                etype,
                pos,
                label.mapToGlobal(pos.toPoint()),
                button,
                button,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(label, ev)

        _mouse(QEvent.Type.MouseButtonPress, start_pt)
        _drain(0.15)
        _mouse(QEvent.Type.MouseMove, end_pt)
        _drain(0.15)
        _mouse(QEvent.Type.MouseButtonRelease, end_pt)
        _drain(1.5)
        screenshots.append(str(_save(win, out_dir / "05_roi_zoom.png")))
        report["state_05_roi"] = _toolbar_state(video)
        report["roi_display_shapes"] = {
            k: list(v.shape) for k, v in video._display_arrays.items()
        }
        print("[roi] after drag:", report["state_05_roi"]["roi"])

        # 6) 双击复位
        centre_pt = _norm_to_widget(0.5, 0.5)
        dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            centre_pt,
            label.mapToGlobal(centre_pt.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(label, dbl)
        _drain(1.2)
        screenshots.append(str(_save(win, out_dir / "06_after_double_click_reset.png")))
        report["state_06_reset"] = _toolbar_state(video)
        assert video._roi is None, "双击未复位 ROI"

        # 7) 全局均衡对照
        video._equalize_combo.setCurrentIndex(1)
        _drain(1.2)
        screenshots.append(str(_save(win, out_dir / "07_side_by_side_global.png")))
        report["state_07_global"] = _toolbar_state(video)
        assert video._equalize_mode == "global"

        report["ui_fps"] = round(float(getattr(win, "_ui_fps", 0.0)), 2)
        report["screenshots"] = screenshots
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("[report] written:", out_dir / "report.json")

        # 关闭相机 (走 GUI 自己的后台作业通道)
        win.close_source()
        _drain(4.0)
        closed = win._source is None
        print("[cam] close_source() -> source is None:", closed)
        return 0 if closed else 3
    finally:
        closed = win._source is None
        if not closed:
            try:
                win.close_source()
                _drain(4.0)
            except Exception as exc:
                print("[cleanup] close_source warn:", exc)
            closed = win._source is None
        win.close()
        _drain(0.5)
        (out_dir / "device_release.json").write_text(
            json.dumps({"source_closed": closed}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        lock.release()
        print("[lock] released:", not lock.is_locked(), "source_closed:", closed)


if __name__ == "__main__":
    raise SystemExit(main())
