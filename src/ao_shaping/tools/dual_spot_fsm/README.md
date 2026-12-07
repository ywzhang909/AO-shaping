# 双目快反 FSM 核心库（headless 移植）

本包是 `D:\Projects\TIFO\DualSpotFSM` 的 **无界面（headless）移植**，目标是让
双目快反 FSM 的「采集 → 配对 → 处理 → 闭环控制 → 存储」核心逻辑在 AO-Shaping
仓库内离线运行，用 **一台或两台相机**，且不依赖 Qt、gxipy SDK 或任何硬件。

- **无硬件**：相机用 `SimulatedCamera` 模拟，串口用 `FakeSink` 模拟；
  自检与全部测试只使用模拟件，不打开真实串口、不访问 CCD。
- **无 Qt / 无线程信号**：所有信号都替换为普通回调属性（见各模块「回调」节）。
- **复用既有驱动**：相机适配 `ao_shaping.drivers.ccd.base.BaseCamera`，
  串口复用 `ao_shaping.drivers.tm.serial_port_fsm.SerialPortFSM`。

```
src/ao_shaping/tools/dual_spot_fsm/
├── __init__.py        公开类 / 类型再导出
├── __main__.py        CLI（python -m ao_shaping.tools.dual_spot_fsm selfcheck）
├── types.py           纯数据结构
├── camera.py          相机 rig（BaseCamera）与 SimulatedCamera
├── acquisition.py     采集配对 / 超时 / 丢弃
├── processing.py      暗减 / 阈值 / 质心
├── storage.py         结果文件格式
├── fsm.py             快反串口协议（SerialPortFSM 薄适配）
├── control.py         增量式 PID 闭环
└── tuning.py          自动 PID 整定（FOPDT 拟合 + 三公式对照 + 继电验证）
```

---

## 快速开始

```bash
# 离线自检（模拟相机 + 假串口），单机 / 双机
python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 1 --frames 10
python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 2 --frames 10

# 运行全部离线测试
python -m pytest --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm
```

自检输出关键数值（完成组数、质心、闭环命令、发送帧字节数）与逐项
`PASS / FAIL`，全部通过时退出码为 `0`。

### 自动 PID 整定（离线）

```bash
# 数字 FOPDT 阶跃响应 → 三公式对照
python -m ao_shaping.tools.dual_spot_fsm tune --method cohen_coon

# 追加继电反馈交叉验证，并把整定系数经 set_pid 注入模拟相机全链路
python -m ao_shaping.tools.dual_spot_fsm tune --relay --full-chain --frames 20

# 基准报告（离线，写 report/benchmarks/dual_spot_fsm_tuning/）
python scripts/generate_dual_spot_fsm_tuning_report.py
```

`tune` 的 `--hardware` / `--port` / `--baud` 只是**实验设备接口预留**：传入后
只打印提示，整定仍在数字模型上完成，绝不访问串口。阶跃法以带符号的
`K = Δy/Δu` 拟合 FOPDT，再换算成 `control.py` 需要的增量式
`(P, I, D) = (Kp, Kp/Ti, Kp·Td)`；继电法仅作交叉验证。详见
`report/benchmarks/dual_spot_fsm_tuning/`。

---

## 模块与公开 API

所有公开类型 / 类也可从包顶层导入：

```python
from ao_shaping.tools.dual_spot_fsm import (
    AcquisitionSettings, AcquisitionWorker, Camera, CameraFrame, ControlSample,
    ControlWorker, FakeSink, Fsm, PairResult, Point, Processor, SimulatedCamera,
    SpotResult, Storage,
)
```

### `types.py` — 纯数据结构

| 名称 | 字段（默认值） | 说明 |
|---|---|---|
| `Point` | `tuple[float, float]` | 二维坐标。 |
| `CameraFrame` | `camera: int = -1`, `group: int = 0`, `image: np.ndarray \| None = None`, `trigger_fps: float = 0.0` | 单台相机的一帧。 |
| `SpotResult` | `image`, `centroid: Point = (0,0)`, `valid: bool = False`, `minimum: int = 0`, `maximum: int = 0`, `trigger_fps: float = 0.0` | 单台相机光斑质心。 |
| `PairResult` | `group: int = 0`, `a: SpotResult`, `b: SpotResult`, `processing_fps: float = 0.0` | 一对 (A, B) 光斑。 |
| `ControlSample` | `group: int = 0`, `a: Point = (0,0)`, `b: Point = (0,0)`, `valid_a: bool = False`, `valid_b: bool = False`, `processing_fps: float = 0.0` | 一次闭环采样。 |
| `AcquisitionSettings` | `width: int = 400`, `height: int = 400`, `offset_x: int = 0`, `offset_y: int = 0`, `exposure_us: float = 1000.0`, `gain_a: float = 1.0`, `gain_b: float = 1.0`, `auto_exposure: bool = False`, `simulate: bool = False` | 采集参数。 |

### `camera.py` — 相机 rig 与模拟相机

`Camera`（对应原 `camera.h` 的 `Camera`）：

```python
Camera(
    index: int = 0,
    cameras: Sequence[BaseCamera] | None = None,   # 已构造实例（1~2 台）
    *,
    on_frame: Callable[[CameraFrame], None] | None = None,
    camera_type: str | None = None,                 # 传给 create_camera 的类型名
    cam_ids: Sequence[int | str] | None = None,
    camera_count: int = 2,                          # 未传实例时构造的台数
    **camera_kwargs,
)
```

方法：`index()`, `group()`, `camera_count()`, `cameras()`, `is_open()`,
`running()`, `frame_count()`, `description()`, `camera_description(index)`,
`open(info=None, width=400, height=400, offset_x=0, offset_y=0,
exposure_us=1000.0, gain=1.0, auto_exposure=False) -> (bool, str)`,
`start() -> (bool, str)`, `close()`, `stop()`,
`set_exposure(microseconds) -> bool`, `set_gain(gain, camera=None) -> bool`,
`set_auto_exposure(enabled) -> bool`, `trigger(group=None) -> (bool, str)`,
`discard_pending()`。

- `trigger(group)` 对每台相机各取一帧，以单调递增组号投递 `on_frame`。
- `open` 把原工程 `Width/Height/Offset` 映射到 `reset_window`，曝光 µs→ms，
  软件触发尽力启用并回退自由运行。

`SimulatedCamera(BaseCamera)` —— 完整实现 `BaseCamera` 全部抽象方法，无硬件：

```python
SimulatedCamera(
    cam_id: int = 0,
    exposure_time_ms: float = 1.0,
    skip_sampling: bool = False,
    *,
    width: int = 400, height: int = 400,
    spot: tuple[float, float] | None = None,   # 初始中心；None 取画面中心
    spot_sigma_px: float = 4.0,
    peak_intensity: float = 220.0,
    motion: tuple[float, float] = (0.0, 0.0),  # 每帧位移（像素/帧）
    noise_std: float = 0.0,
    seed: int | None = 0,
    description: str | None = None,
)
```

黑底高斯亮斑，`motion` 逐帧推进并在边界回弹；暴露属性
`spot`（get/set）、`motion`（get/set）；`step()` 手动推进一帧；`opened()`。

### `acquisition.py` — 采集配对

`SYNC_TIMEOUT_S = 3.0`（配对超时，秒）。

```python
AcquisitionWorker(
    on_warning: Callable[[str], None] | None = None,
    on_pair_ready: Callable[[CameraFrame, CameraFrame | None], None] | None = None,
    on_acquiring_changed: Callable[[bool, str, int], None] | None = None,
    *,
    timeout_s: float = SYNC_TIMEOUT_S,
    cameras: Sequence[BaseCamera] | None = None,
    camera_type: str | None = None,
)
```

方法：`open_cameras(settings, cameras=None)`, `close_cameras()`, `shutdown()`,
`set_exposure(microseconds)`, `issue_trigger()`, `on_frame(frame)`,
`run(max_groups=0, *, stop=None, idle_sleep_s=0.01) -> int`,
`_continue_trigger(completed)`。

- **回调**：`on_pair_ready(a, b)` 在两侧到齐后触发；单相机时 `b` 为 `None`。
- **配对语义**：组号单调递增；`on_frame` 只接受当前组号；超时
  （`timeout_s`，默认 3 s）或任一相机失败时告警「同步帧超时，采集已停止」
  并关闭相机。

### `processing.py` — 暗减 / 阈值 / 质心

```python
process_frame(image: np.ndarray, dark: np.ndarray | None, threshold: int) -> SpotResult
```

- `image` 为 `uint8` 或 `uint16` 二维单通道；`threshold` 为 `0..255` 标度，
  `uint16` 内部按 `65535/255` 放大。
- 结果与 C++ 逐像素循环一致：`valid = mass > 0 and hi > 0`；显示图用 uint8 回绕。

```python
Processor(
    on_result: Callable[[PairResult], None] | None = None,
    on_control_sample: Callable[[ControlSample], None] | None = None,
    on_dark: Callable[[np.ndarray, np.ndarray], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    *,
    autostart: bool = True,
)
```

方法：`start()`, `shutdown()`, `is_running()`, `enqueue(a, b)`,
`set_threshold(camera, value)`, `set_dark(a, b)`,
`dark_size_matches(size) -> bool`, `request_dark_calibration()`,
`clear_dark()`, `run()`。

- 队列最多保留 **2 组**，满了丢弃最旧；回调在后台线程被调用，回调异常只记为警告。

### `storage.py` — 结果文件格式

```python
Storage(base: str | Path | None = None)
```

方法：`upc_path(name)`, `save_data_path(name)`,
`save_image(path, image) -> bool`, `load_image(path, expected) -> np.ndarray | None`,
`save_dark(a, b=None) -> bool`, `load_dark(expected, single_camera=False)`,
`save_centroid(a, b, size, single_camera=False) -> bool`,
`load_centroid(expected, single_camera=False) -> tuple[Point, Point] | None`,
`save_fsm(position) -> bool`, `load_fsm(path) -> Point | None`,
`create_position_file(name) -> Path | None`,
`append_position_row(name, group, a, b, dx, dy, valid) -> bool`；
模块函数 `program_dir() -> Path`。

保留的文本格式（与原工程一致）：
- `UPC/DarkA.txt`, `UPC/DarkB.txt`：`宽 高` + `%d` 像素值；单相机只写 `DarkA.txt`。
- `UPC/Centroid.txt`：`宽 高` + A 行 + B 行，`%.12g`；单相机 B 行 = A 行。
- `UPC/FSMPosition.txt`：`X Y`（urad），超出协议行程 ±24000 拒绝。
- `Savedata/Position_*.txt`：表头 `group ax ay bx by dx dy valid`（`POSITION_HEADER`）。

### `fsm.py` — 快反串口协议

口径（厂商串口协议）：位置单位 urad，1 urad/LSB；设定与限位半幅 ±24000 urad
（±24 mrad）。不同型号快反镜行程不同，`position_step` / `position_limit` /
`command_limit` 均可经 `SerialPortFSM` / `Fsm` 构造参数设置（关键字参数），
不传时用协议默认值。模块常量 `POSITION_STEP` / `COMMAND_LIMIT` 与驱动类一致。

常量：`START = b"\x7e\xe7"`, `SEND_LENGTH = 13`, `RECEIVE_LENGTH = 10`,
`POSITION_STEP = 1.0`, `COMMAND_LIMIT = 24000`（`POSITION_LIMIT` 来自 `types.py`）。

模块函数：`encode_position(value, *, step, position_limit) -> int`（限幅后 `qRound(v / step)`），
`encode_packet(x, y, *, step, position_limit, command_limit) -> bytes`（13 字节发送帧，
字节 8~11 写软限位半幅，`encode_packet` 直接委托 `SerialPortFSM._build_frame` 保证一致），
`decode_replies(buffer, *, step, position_limit) -> list[Point]`（解析全部完整回包，原地消费）。

```python
Fsm(transport: SerialPortFSM | None = None, *, position_step=1.0,
    position_limit=24000.0, command_limit=24000)
```

方法：`open(port, baud) -> (bool, str)`, `close()`, `is_open() -> bool`,
`send(x, y) -> bool`, `receive() -> list[Point]`；属性 `actual`, `has_actual`；
回调 `on_actual_changed: Callable[[Point], None] | None`。

- `send` 不再在本层做量化，直接把 urad 位置交给 `SerialPortFSM.send`，由驱动层按
  型号口径限幅并组帧（先前双重编码会二次量化，已修复）；`encode_position` 用
  `qRound`（`.5` 远离 0）。
- `FakeSink(port="FAKE", baudrate=921600)`：实现 `is_open` / `write` / `read` /
  `in_waiting` / `open` / `close` / `push_rx(data)` / `sent`，供离线测试注入
  `SerialPortFSM.ser`，**不打开真实串口**。

### `control.py` — 增量式 PID 闭环

```python
ControlWorker(fsm: Fsm | None = None, cameras: int = 2, error_limit: float | None = None)
```

误差：双相机 `(B - referenceB) - (A - referenceA)`；单相机 `(A - referenceA)`。
增量 PID（与原工程逐项相同）：

```
hz     = max(1, processingFps)
first  = error - previous
second = error - 2*previous + older
change = P*first + I*error/hz + D*second*hz
command += change，并限制在 ±24000（协议软限位）
```

方法：`open_port(port, baud)`, `close_port()`, `manual_send(position)`,
`start_loop(reference_a, reference_b, p, i, d)`, `stop_loop()`,
`set_pid(p, i, d)`, `set_error_limit(limit)`, `inhibit()`,
`process_sample(sample)`。

回调：`on_port_state: Callable[[bool, str], None]`,
`on_command_sent: Callable[[Point], None]`,
`on_actual_changed: Callable[[Point], None]`,
`on_loop_stopped: Callable[[str], None]`。

### `tuning.py` — 自动 PID 整定

```python
fit_fopdt_detailed(times, response, step_size, *, step_time=0.0) -> FopdtFit
tune_from_step_response(times, response, step_size, *, method, step_time) -> PidTuning
tune_from_relay(times, response, relay_amplitude, *, relay_sign=1.0) -> PidTuning
```

`method` 取 `ziegler_nichols` / `cohen_coon` / `amigo`。`FopdtFit` 给出带符号
`K=Δy/Δu`、`τ`、`θ` 与归一化残差；`PidTuning` 直接给出 `control.py` 可下发的
`(P, I, D)`。`simulate_fopdt` / `simulate_relay_fopdt` 提供无设备的数字激励。

---

## 与原工程的偏差及理由

| # | 偏差 | 理由 |
|---|---|---|
| 1 | 去掉全部 Qt（`QThread` / 信号槽 / `QTimer` / 界面类）。 | 目标是无界面 headless 库；信号以普通回调属性（`on_*`）取代。 |
| 2 | 相机层不再使用 gxipy / Qt 相机；改用 `BaseCamera`，新增 `SimulatedCamera`（完整实现 `BaseCamera` 抽象方法）。 | 对接 AO-Shaping 既有驱动；`SimulatedCamera` 使离线测试与自检无需硬件。 |
| 3 | `Fsm` 不实现任何新串口逻辑，是 `SerialPortFSM` 的薄适配层；`FakeSink` 提供离线假串口。 | 复用既有串口适配，避免重复实现 13 B 发送 / 10 B 接收协议。 |
| 4 | `Fsm.send` 不再本层裁剪，urad 位置直交 `SerialPortFSM`；`_build_frame` 按 `position_limit`（±24000）限幅、按 `position_step`（1 urad/LSB）量化。 | 协议规定位置口径为 urad、1 urad/LSB、下发软限位半幅 24000；型号差异（行程/分辨率）经构造参数覆盖，类常量保留协议默认。 |
| 5 | `encode_position` 用 `qRound`（`.5` 远离 0）。 | 与 `fsm.cpp` 一致；Python 内置 `round` 是银行家舍入，会引入偏差。 |
| 6 | 支持单相机（`N=1`），原工程恒开 2 台。 | 需求允许一或两台相机；单相机时配对回调第二参数为 `None`，`Centroid.txt` B 行 = A 行，`DarkB.txt` 可选。 |
| 7 | `ControlWorker.error_limit` 可选，默认 `None`（关闭）。 | `controlworker.cpp` 没有数值 `\|error\|` 上限，唯一门是 `m_runAllowed` / `inhibit()`；默认 `None` 保持行为不变，需要时显式启用。 |
| 8 | `process_sample` 首样本：`previous = older = error`，故 `first = second = 0`，首次输出仅 I 项。 | 与 `control.py` / `controlworker.cpp` 初始化一致。参考测试 `test_fsm_incremental_formula` 期望 `P*error + I*error/hz` 与参考源码、C++ 自相矛盾，故按源码 / C++ 实现。 |
| 9 | `Processor` 队列最多保留 2 组，回调在后台线程执行。 | 保留原工程实现；回调抛异常只记警告，不终止处理线程。 |
| 10 | `AcquisitionWorker` 配对超时由 `threading.Timer`（`SYNC_TIMEOUT_S = 3.0`）实现，替代 Qt `QTimer`。 | 无 Qt 环境下用标准库定时器复现超时语义；超时 / 相机失败均告警并关闭相机。 |
| 11 | `open_cameras` 打开后自动触发第一组（原工程由 Qt 事件循环驱动）。 | 保持「打开即开始采集」的语义，便于离线 / 无事件循环环境使用。 |

---

## 测试与门禁

测试位于 `tests/ao_shaping/tools/dual_spot_fsm/`：

- `test_processing.py` / `test_storage.py`：逐像素质心对照 C++，文件格式。
- `test_fsm_control.py`：协议（13 B / 10 B）、PID 公式、`FakeSink` / `Fsm` 适配。
- `test_camera_acquisition.py`：`SimulatedCamera` 满足 `BaseCamera` 契约、运动、
  曝光钳制、配对 / 组号单调、超时告警。
- `test_full_chain.py`：1 机与 2 机全链路（采集→暗场→阈值→质心→PID→记录→存储）。
- `test_tuning.py`：FOPDT 理论值恢复、噪声 / 采样率鲁棒性、继电对照、`tune` CLI 与全链路注入。

硬件相关用例标记 `@pytest.mark.hardware`，默认跳过；运行需显式启用
（本移植不做硬件测试，自检与全部离线测试不使用真实设备）。
