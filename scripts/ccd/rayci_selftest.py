"""RayCi 相机真机自测脚本（标准库 xmlrpc.client，不含厂商 SDK）。

用法（在 RayCi 已启动、XML-RPC 已启用、默认 http://localhost:8080/ 后）：
    .\.venv\Scripts\python.exe scripts\ccd\rayci_selftest.py

自测项：
  1. 枚举相机 (get_cam_list)
  2. create_camera("rayci", ...) 打开 / 关闭
  3. 取帧 (get_numpy_image n_sample=1)
  4. 曝光校验 (reset_exposure_time + 回读 get_exposure_time_ms)
  5. 自动曝光 (enable_auto_exposure + 状态回读)
  6. 多帧平均 (n_sample=5)
  7. 软件 ROI (reset_window + get_window)

全部现象与读数写入 data/debug/rayci_selftest_<ts>.md，离线可复核。
"""

from __future__ import annotations

import datetime as _dt
import sys
from pathlib import Path

import numpy as np

# 确保以仓库根为 CWD 运行，import ao_shaping 走本仓库
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ao_shaping.drivers.ccd.common import create_camera  # noqa: E402
from ao_shaping.drivers.ccd.rayci import (  # noqa: E402
    DEFAULT_RAYCI_URL,
    RayCiCamera,
    RayCiCameraError,
    get_cam_list,
)


def _now() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _fmt(arr: np.ndarray) -> str:
    return (
        f"shape={arr.shape} dtype={arr.dtype} "
        f"min={int(arr.min())} max={int(arr.max())} mean={arr.mean():.2f}"
    )


def main() -> int:
    out_dir = REPO_ROOT / "data" / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"rayci_selftest_{_now()}.md"

    lines: list[str] = []
    lines.append("# RayCi 相机真机自测记录")
    lines.append("")
    lines.append(f"- 时间: {_dt.datetime.now().isoformat(sep=' ', timespec='seconds')}")
    lines.append(f"- XML-RPC 地址: {DEFAULT_RAYCI_URL}")
    lines.append("")

    # 1. 枚举相机
    lines.append("## 1. 相机枚举 (get_cam_list)")
    try:
        cams = get_cam_list(url=DEFAULT_RAYCI_URL, timeout=10.0)
        lines.append(f"- 发现相机数: {len(cams)}")
        for i, cam in enumerate(cams):
            lines.append(f"  - [{i}] {cam}")
    except RayCiCameraError as exc:
        lines.append(f"- 失败: {exc}")
        _write(out_path, lines)
        print(f"[selftest] 枚举失败，已写 {out_path}: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        lines.append(f"- 失败(非驱动异常): {type(exc).__name__}: {exc}")
        _write(out_path, lines)
        print(f"[selftest] 枚举失败，已写 {out_path}: {exc}")
        return 1

    cam_id = 0
    if not cams:
        lines.append("- 未发现相机，自测终止。")
        _write(out_path, lines)
        print(f"[selftest] 未发现相机，已写 {out_path}")
        return 1

    # 2. 打开 / 关闭
    lines.append("")
    lines.append("## 2. create_camera + open / close")
    cam: RayCiCamera = create_camera(
        "rayci",
        cam_id=cam_id,
        exposure_time_ms=20.0,
        url=DEFAULT_RAYCI_URL,
        timeout=10.0,
    )
    lines.append(f"- 实例: cam_id={cam_id}, exposure_time_ms=20.0, url={DEFAULT_RAYCI_URL}")
    try:
        cam.open()
        lines.append("- open(): 成功")
        lines.append(f"  - 图像尺寸: {cam.cam_width}x{cam.cam_height}")
        lines.append(f"  - 相机名: {cam._camera_name!r}")
        lines.append(f"  - bit_depth: {cam.bit_depth}")
    except RayCiCameraError as exc:
        lines.append(f"- open() 失败: {exc}")
        _write(out_path, lines)
        print(f"[selftest] open 失败，已写 {out_path}: {exc}")
        return 1

    # 3. 取帧 n_sample=1
    lines.append("")
    lines.append("## 3. 取帧 (get_numpy_image n_sample=1)")
    try:
        frame = cam.get_numpy_image(n_sample=1, skip_first=True)
        lines.append(f"- 单帧: {_fmt(frame)}")
    except RayCiCameraError as exc:
        lines.append(f"- 单帧取帧失败: {exc}")
        frame = None

    # 4. 曝光校验
    lines.append("")
    lines.append("## 4. 曝光校验 (reset_exposure_time + 回读)")
    requested = 20.0
    try:
        effective = cam.reset_exposure_time(requested)
        readback = cam.get_exposure_time_ms()
        lo, hi = cam.get_exposure_range()
        lines.append(f"- 请求曝光: {requested} ms")
        lines.append(f"- 生效曝光 (返回值): {effective} ms")
        lines.append(f"- 回读曝光 (get_exposure_time_ms): {readback} ms")
        lines.append(f"- 设备曝光量程: [{lo}, {hi}] ms")
        lines.append(f"- 回读与生效一致: {abs(readback - effective) <= 1e-3}")
    except RayCiCameraError as exc:
        lines.append(f"- 曝光校验失败: {exc}")

    # 5. 自动曝光
    lines.append("")
    lines.append("## 5. 自动曝光 (enable_auto_exposure + 状态回读)")
    try:
        ok = cam.enable_auto_exposure(enable=True, mode=1)
        lines.append(f"- enable_auto_exposure(True): {'成功' if ok else '返回 False'}")
        state = cam.get_auto_exposure_state()
        lines.append(f"- 自动曝光状态: {state}")
    except RayCiCameraError as exc:
        lines.append(f"- 自动曝光失败: {exc}")

    # 6. 多帧平均
    lines.append("")
    lines.append("## 6. 多帧平均 (get_numpy_image n_sample=5)")
    try:
        avg = cam.get_numpy_image(n_sample=5, skip_first=True)
        lines.append(f"- 5帧平均: {_fmt(avg)} (full_scale=getattr {getattr(avg, 'full_scale', None)})")
    except RayCiCameraError as exc:
        lines.append(f"- 多帧平均失败: {exc}")

    # 7. 软件 ROI
    lines.append("")
    lines.append("## 7. 软件 ROI (reset_window + get_window)")
    width, height = cam.cam_width, cam.cam_height
    cx, cy = width // 2, height // 2
    try:
        eff = cam.reset_window((cx, cy), (min(200, width), min(200, height)))
        got = cam.get_window()
        lines.append(f"- 全帧尺寸: {width}x{height}, 中心 ({cx}, {cy})")
        lines.append(f"- reset_window(center=({cx},{cy}), size=(200,200)) 返回: {eff}")
        lines.append(f"- get_window() 回读: {got}")
        roi_frame = cam.get_numpy_image(n_sample=1, skip_first=True)
        lines.append(f"- ROI 取帧: {_fmt(roi_frame)} (期望约 200x200)")
    except RayCiCameraError as exc:
        lines.append(f"- 软件 ROI 失败: {exc}")

    # 关闭
    cam.close()
    lines.append("")
    lines.append("- close(): 已调用")

    _write(out_path, lines)
    print(f"[selftest] 自测完成，记录已写入 {out_path}")
    return 0


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
