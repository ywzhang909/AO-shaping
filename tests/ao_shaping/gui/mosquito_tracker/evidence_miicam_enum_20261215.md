# MiiCam 相机列表修复与30ms真机证据（2026-12-15）

## 结论

- 根因：`enumerate_cameras()` 只枚举UVC与daheng，未接入MiiCam SDK枚举，GUI“可用相机”表因此看不到MiiCam。
- 修复：新增MiiCam只读枚举分支（`MIICamera.get_cam_list()`/`EnumV2()`），设备以`kind=miicam`、`target=0`基列表位次进入`CameraEntry`，由可用相机表选择、双击连接；不再依赖相机类型下拉框。
- 保持原行为：SDK缺失/枚举失败仅告警并跳过，不影响UVC与daheng；daheng历史1基归一与UVC索引/分辨率逻辑未改。

## 枚举实测

命令：

```bash
uv run python -c "from ao_shaping.gui.mosquito_tracker.sources import enumerate_cameras; es=enumerate_cameras(); print('count', len(es)); [print(e.kind, e.uid, e.target, e.type_label) for e in es]"
```

输出（`count=2`）：

```text
usb | USB2.0 PC CAMERA · VID_1908&PID_2310 #5&2c5f2b8c&0&2 | 0 | USB / uvc
miicam | IUA4100KPA · VID_0547&PID_13F6 #5&10359e47&0&20 | 0 | MiiCam / miicam
```

MiiCam枚举不打开设备；UVC仍按原逻辑逐索引试开并释放。

## 30ms真机短开短放

脚本：`tests/ao_shaping/gui/mosquito_tracker/hw_miicam_30ms_check.py`

```bash
uv run python tests/ao_shaping/gui/mosquito_tracker/hw_miicam_30ms_check.py
```

输出：

```json
{
  "exposure_request_ms": 30.0,
  "exposure_readback_ms": 30.0,
  "width": 2688,
  "height": 1520,
  "bit_depth": 8,
  "pixel_format": "MONO8",
  "pixel_size_um": 2.9,
  "frames": 5,
  "dtype": "uint8",
  "shape": [1520, 2688],
  "fps_measured": 2.0525197042224005,
  "brightness": {
    "min": 0.0,
    "mean": 4.573611940122986,
    "max": 255.0,
    "std": 23.30969742765858
  }
}
```

设备占用：仅MiiCam，从`open()`到`close()`约数秒；未触碰SLM、激光、大恒相机或UVC相机，未启动GUI，未杀任何进程。曝光回读取驱动已量化到整数微秒的生效缓存值，不是未量化的请求值。

## 单测与静态检查

```bash
uv run pytest -q tests/ao_shaping/gui/mosquito_tracker/test_sources.py tests/ao_shaping/gui/mosquito_tracker/test_ui.py
uv run ruff check src/ao_shaping/gui/mosquito_tracker/sources.py src/ao_shaping/gui/mosquito_tracker/ui_cameras.py tests/ao_shaping/gui/mosquito_tracker/test_sources.py tests/ao_shaping/gui/mosquito_tracker/test_ui.py tests/ao_shaping/gui/mosquito_tracker/hw_miicam_30ms_check.py
```

结果：59 passed；`All checks passed!`

新增覆盖：MiiCam uid由显示名+短PnP标识生成；枚举target为0基列表位次；SDK失败不影响其它来源；表格选行/前缀推断均构造`CameraSourceSpec("miicam","0")`；无类型下拉框。
