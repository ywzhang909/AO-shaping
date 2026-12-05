# GUI — 双目快反 FSM 桌面界面（dualspot_fsm）

`src/ao_shaping/gui/dual_spot_fsm/` 是把核心库
[`tools/dual_spot_fsm`](../../tools/dual_spot_fsm/README.md) 包上的一层 PySide6
桌面界面（headless 核心库保持只读）。界面 1:1 移植自
`D:\Projects\TIFO\DualSpotFSM` 的 Qt 桌面程序：`mainwindow.ui` 原样拷贝，
`widgets.py`（图像面板 / 曲线）移植原 `ImagePanel` / `Curve`，`mainwindow.py`
把核心库回调用 Qt 信号桥接上 UI 线程。

## 运行

```bash
# 入口（模拟相机 + 假串口，默认双相机，界面无任何硬件操作）
D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe -m ao_shaping.gui.dual_spot_fsm

# 单相机
$env:DUAL_SPOT_FSM_CAMERAS = "1"
.venv\Scripts\python.exe -m ao_shaping.gui.dual_spot_fsm

# 离屏自检：模拟采集 N 组后自动停止退出（打印 “已采集 N 组，自动停止”）
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m ao_shaping.gui.dual_spot_fsm --frames 10
```

### 环境变量

| 变量 | 取值 | 作用 |
|---|---|---|
| `DUAL_SPOT_FSM_CAMERAS` | `1` / `2` | 相机台数（默认 `2`） |
| `DUAL_SPOT_FSM_CAMERA_TYPE_A` / `DUAL_SPOT_FSM_CAMERA_TYPE_B` | `daheng` / `miicam` | A/B 独立真实后端类型（默认 `daheng`） |
| `DUAL_SPOT_FSM_CAM_ID_A` / `DUAL_SPOT_FSM_CAM_ID_B` | 整数 | A/B 各自后端的局部设备索引（默认 `0`；同后端多台时第二台需显式设为 `1`） |
| `DUAL_SPOT_FSM_UI` | 路径 | 覆盖 `mainwindow.ui` 路径 |
| `DUAL_SPOT_FSM_DATA_DIR` | 路径 | 数据根目录（`UPC/`、`Savedata/`），默认当前工作目录 |

界面、命令行与环境变量均不提供仿真相机 / 假串口入口；`SimulatedCamera` 与
`MainWindow(cameras=..., simulate=True)` 仅作为测试注入 seam 保留，不是用户功能。
打开相机默认沿用设备现有曝光与开窗，仅回读显示；只有显式修改某台相机的
曝光或开窗设置时才对该相机下发。

### 依赖

只依赖 `.venv` 内的 `PySide6`（含 `QtUiTools` / `QtSerialPort`）。
**不要用系统 `python` 运行**——系统解释器没有 PySide6。

## 单相机 / 双相机

- **双相机（默认）**：完整界面——A / B 两路图像面板（`imageA` / `imageB`）、
  A / B / Δx 三条曲线（`curveX` / `curveY` / Δx），A / B 侧增益与阈值都可调。
- **单相机（`DUAL_SPOT_FSM_CAMERAS=1`）**：隐藏 `B相机图像Box` 与 `plotYBox`，
  只保留 A 面板与 `curveX` / Δx；暗场 / 质心标定只做 A；增益 / 阈值控件仅 A 侧可调；
  标定落盘走 `save_centroid(..., single_camera=True)`（B 行 = A 行），
  只见 `DarkA.txt` 不见 `DarkB.txt`。
- **增益控件**：仅当所选相机后端暴露 `set_gain` 时才启用（模拟相机有，
  真实相机 rig 走 `gain` 属性），否则禁用并在界面提示。

## 与核心库的接线

| 核心回调 / 接口 | GUI 侧消费 |
|---|---|
| `AcquisitionWorker(on_pair_ready=...)` | `on_pair_ready(a, b)` → 送 `Processor.enqueue`（单相机 `enqueue(a, a)`） |
| `Processor(on_result=..., on_control_sample=..., on_warning=...)` | 结果刷新图像 / 曲线 / 读数；控制样本送 `ControlWorker.process_sample` |
| `ControlWorker(on_port_state=..., on_command_sent=..., on_actual_changed=...)` | 串口状态、手动 / 实际坐标显示 |
| `Processor.request_dark_calibration` / `set_dark` | 暗场标定 / 清除 / 载入按钮 |
| `Processor` 质心标定 + `Storage.save_centroid` / `save_dark` | `UPC/Centroid.txt`、`UPC/DarkA.txt`、`UPC/DarkB.txt` |
| `Storage.save_fsm` / `save_centroid` | `UPC/FSMPosition.txt`、`Savedata/Position_*.txt`（含文件头 `group ax ay bx by dx dy valid`） |
| `ControlWorker.manual_send` / `start_loop` / `stop_loop` / `set_pid` | 手动发送、PID 闭环起停、参数设置 |
| 关闭流程 | `close_cameras()` → `shutdown()`（关相机、停闭环、关文件） |

数据格式与 `tools/dual_spot_fsm` 核心库完全一致，GUI 层不做任何格式改写。

## 文件

- `mainwindow.ui` — 从原工程 1:1 拷贝的界面（107 KB，原样保留）。
- `widgets.py` — `ImagePanel` / `Curve` 移植（numpy 转 QImage、曲线数据缓冲）。
- `mainwindow.py` — 主窗口：`QUiLoader` 载入 UI（先注册 `ImagePanel` / `Curve`）、
  全部按钮接线、信号桥（`QObject` 信号把工作线程回调搬到 UI 线程）、采集线程驱动。
- `__main__.py` — 入口（见上），`--frames N` 供离屏自检自动停止。
- `__init__.py` — 导出 `MainWindow`。

## 测试

```bash
.venv\Scripts\python.exe -m pytest --import-mode=importlib tests/ao_shaping/gui/dual_spot_fsm -q
```

离屏（`QT_QPA_PLATFORM=offscreen`）运行，不需要硬件；`PySide6` 不可用或
Qt 平台插件缺失时自动跳过并给出原因。测试覆盖单/双相机构造、
模拟完整流程（开相机 → 标定 → 采 N 帧 → 落盘 → 关停）与 `--frames` 自动退出。