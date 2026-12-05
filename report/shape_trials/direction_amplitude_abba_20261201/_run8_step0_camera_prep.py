"""run8 链 Step 0 —— CCD 设备状态复位与自检（**只碰原相机，不碰 SLM**）。

背景（2026-12-04 10:00 实测）：

run8 Step 1 六步光路探针在「阶段一 曝光阶梯」第一帧抛

    CameraError: Daheng 连续模式下等待一帧超时 (5 s): 连续模式无帧到达 ...

真因不是驱动退化，而是**机器现在连了两台大恒 CCD**。探针/采集脚本只接受
``--cam-id``（SDK 枚举下标，默认 0）。枚举顺序变成：

    cam_id=0  sn=FJB24112219  169.254.32.101   ← 另一车道新接的相机
    cam_id=1  sn=FJB24112232  169.254.220.100  ← 原相机 FJB24112232（run6/run7 用）

run6/run7 时只接了一台，cam_id=0 就是原相机；本次 id=0 命中的是另一台，
其 ``TriggerMode=On``（软触发）、窗口 1296x972 —— 连续采集路径从不发触发，
于是 5 s 无帧超时。**不对那台做任何写操作**（属另一车道）。

另一车道还在原相机上留了 ``BinningHorizontal=2 / BinningVertical=2``（Average），
使 WidthMax 从 2592 掉到 1296。run6/run7 是全幅 2592x1944（binning=1）。

本脚本按**序列号匹配**定位原相机（不依赖会变的枚举下标），只做四件事，
随后正常 close()，不留句柄：
  1. 回读并校验原相机 ``TriggerMode``；若为 On 则写 Off 再回读校验；
  2. binning H/V 复位到 1，恢复 WidthMax=2592/HeightMax=1944；
  3. ``reset_window`` 显式传全幅 (2592,1944) 确保生效窗口（与全幅暗场同口径）；
  4. 0.08 ms 连续取一帧，打印形状/峰值作为「设备可用」判据。
不改 SLM，不写 CCD 配置，不碰另一台相机。
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from ao_shaping.drivers.ccd.common import create_camera
from ao_shaping.drivers.ccd.daheng.driver import DahengCamera

EXPOSURE_MS = 0.08
EXPECTED_FULL_FRAME = (2592, 1944)  # (宽, 高) —— run6/run7 探针/采集实测口径
# 原相机权威标识（序列号 + IP 双确认；两者都匹配才动手）
ORIGINAL_SN = "FJB24112232"
ORIGINAL_IP = "169.254.220.100"
# gxipy 的 EnumFeature.set 只接受 int；GenICam TriggerMode: Off=0, On=1
TRIGGER_MODE_OFF = 0


def _dev_field(dev: Any, name: str) -> Any:
    if isinstance(dev, dict):
        return dev.get(name)
    return getattr(dev, name, None)


def resolve_original_cam_id() -> int:
    """按序列号 + IP 匹配原相机，返回其 SDK 枚举下标；匹配失败直接拒绝。"""
    devs = DahengCamera.get_cam_list()
    hits: list[int] = []
    for i, dev in enumerate(devs):
        sn = _dev_field(dev, "sn")
        ip = _dev_field(dev, "ip")
        if sn == ORIGINAL_SN or ip == ORIGINAL_IP:
            hits.append(i)
    if len(hits) != 1:
        raise SystemExit(
            f"[step0] 原相机定位失败：序列/IP 匹配到 {len(hits)} 台 "
            f"(下标 {hits})；枚举={[(_dev_field(d,'sn'), _dev_field(d,'ip')) for d in devs]}"
        )
    cam_id = hits[0]
    print(f"[step0] 原相机匹配: cam_id={cam_id} sn={_dev_field(devs[cam_id],'sn')} "
          f"ip={_dev_field(devs[cam_id],'ip')}")
    return cam_id


def main() -> int:
    cam_id = resolve_original_cam_id()
    cam = create_camera("daheng", cam_id=cam_id, exposure_time_ms=EXPOSURE_MS, bit_depth=12)
    cam.open()
    handle = getattr(cam, "cam", None)
    if handle is None:
        raise SystemExit("[step0] 相机实例没有 SDK 句柄属性 'cam'")

    def _trigger_readable() -> str:
        return str(handle.TriggerMode.get())

    print(f"[step0] 打开后回读: Width={handle.Width.get()} Height={handle.Height.get()} "
          f"TriggerMode={_trigger_readable()} sn={getattr(cam,'serial_number',None)}")

    # 1. 清掉可能残留的软触发（原相机正常应已 Off；写 Off 是幂等复位）
    if "Off" not in _trigger_readable():
        handle.TriggerMode.set(TRIGGER_MODE_OFF)
        raw = handle.TriggerMode.get()
        if "Off" not in str(raw):
            raise SystemExit(f"[step0] TriggerMode 写 Off 后回读为 {raw!r}，复位失败")
    print(f"[step0] TriggerMode -> {_trigger_readable()}")

    # 2. 关掉另一车道留下的 2x2 binning（WidthMax 从 2592 掉到 1296 的根因）。
    # 原相机 run6/run7 是全幅 2592x1944，binning 必须为 H=1,V=1。
    # 与 PixelFormat 同源：拉流中 Binning 不可写，必须停流→写→复流。
    handle.stream_off()
    try:
        for name in ("BinningHorizontal", "BinningVertical"):
            feat = getattr(handle, name, None)
            if feat is None:
                continue  # 该 SDK 无此特征则跳过（本相机实测有）
            before = feat.get()
            if int(before) != 1:
                feat.set(1)
                after = feat.get()
                if int(after) != 1:
                    raise SystemExit(f"[step0] {name} 写 1 后回读为 {after!r}，复位失败")
                print(f"[step0] {name} {before} -> {after}")
    finally:
        handle.stream_on()
    print(f"[step0] binning 回读: H={handle.BinningHorizontal.get()} "
          f"V={handle.BinningVertical.get()} WidthMax={handle.WidthMax.get()} "
          f"HeightMax={handle.HeightMax.get()}")

    # 3. 确保全幅窗口（驱动内部 停流→写几何→回读→复流）
    # 注意：reset_window((0,0),(0,0)) 的“全幅分支”只读 WidthMax 不写 Width，
    # 残留 ROI 时不会真的恢复全幅（实测仍停在 1296x972）。必须显式传全幅尺寸，
    # 走 else 分支真正 set Width/Height（先把 OffsetX/Y 归零再读 range）。
    (width, height), center = cam.reset_window((0, 0), EXPECTED_FULL_FRAME)
    print(f"[step0] reset_window 回读: 窗口=({width}, {height}) 中心={center}")
    if (int(width), int(height)) != EXPECTED_FULL_FRAME:
        raise SystemExit(
            f"[step0] 全幅窗口回读 ({width}, {height}) != 期望 {EXPECTED_FULL_FRAME}；"
            "继续会拿到与全幅暗场形状不符的帧"
        )

    # 4. 连续取一帧，作为「设备可用」判据
    frame = np.asarray(cam.get_numpy_image(n_sample=1))
    print(f"[step0] 取帧 OK: shape={frame.shape} dtype={frame.dtype} peak={int(frame.max())}")
    cam.close()
    print("[step0] 相机已关闭")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
