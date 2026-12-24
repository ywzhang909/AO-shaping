# ccd/ - 相机驱动

相机驱动模块，提供统一的相机接口。

## 结构

```
ccd/
├── base.py              # BaseCamera 抽象基类
├── common.py            # 通用工具
├── daheng/              # 大恒相机 (GigE)
│   ├── driver.py
│   ├── constants.py     # 大恒驱动常量
│   ├── _bit_depth.py    # 位深 → PixelFormat 映射与回读归一化 (零导入叶子)
│   ├── discovery.py     # 大恒在线检查统一枚举漏斗 (SDK 引导 + 三态归一, 零导入叶子)
│   └── __init__.py
├── ffmpeg/              # FFmpeg 相机
│   ├── driver.py
│   └── __init__.py
├── miicam/              # MiiCam SDK
│   ├── driver.py
│   ├── _sdk_setup.py
│   └── __init__.py
├── _miicam_sdk/         # MiiCam 官方 SDK 绑定 (miicam.dll + miicam.py)
├── uvc/                 # 通用 USB 摄像头 (OpenCV DirectShow, 无厂商 SDK)
│   ├── driver.py
│   └── __init__.py
├── rayci/               # CINOGY RayCi XML-RPC 协议适配 (仅标准库, 不含厂商 SDK)
│   ├── driver.py
│   └── __init__.py
├── dark_frames.py       # 按序列号分目录的暗帧配置库 (manifest 唯一索引, 曝光取设备回读真值)
├── pixel_size.py        # 像元尺寸按型号解析 (零导入叶子, 型号配置 → 已知型号表 → 报错)
└── __init__.py          # 包入口 (MIICamera, DahengCamera, FFmpegCamera 等)
```

## 关键类

| 类 | 文件 | 说明 |
|----|------|------|
| `BaseCamera` | `base.py` | 相机抽象基类 (ABC) |
| `CameraError` | `base.py` | 相机异常基类 |
| `MIICamera` | `miicam/driver.py` | MiiCam 相机 |
| `MIICAMError` | `miicam/driver.py` | MiiCam 特定异常 |
| `DahengCamera` | `daheng/driver.py` | 大恒相机管理器 |
| `FFmpegCamera` | `ffmpeg/driver.py` | FFmpeg 相机 |
| `ImageFolderCamera` | `ffmpeg/driver.py` | 图片文件夹相机 |
| `UvcCamera` | `uvc/driver.py` | 通用 USB 摄像头 (OpenCV DirectShow; 仅索引寻址) |
| `UvcCameraError` | `uvc/driver.py` | UVC 后端异常 |
| `RayCiCamera` | `rayci/driver.py` | CINOGY CinCam 经 RayCi 内置 XML-RPC 服务采集 (8-bit 预览) |
| `RayCiCameraError` | `rayci/driver.py` | RayCi XML-RPC 后端异常 |

### 暗帧配置库 (`dark_frames.py` + `BaseCamera` 入口)

按序列号存档的多曝光暗帧配置, 供扣暗/噪声底诊断复用 (2026-11-19)。目录布局
`<CCD_CONFIG_DIR>/ccd/<serial>/darks/{manifest.json, dark-exp-<expo>ms.npz}`:
manifest (`ao_shaping.ccd.dark_frames/v1`) 是**唯一索引**(不 glob 阵列), 曝光存**设备回读真值**;
`.npz` 含 `mean`(必有) 与 `std`(可选) float32 阵列。目录经 `paths.device_config_dir("ccd")` 同源解析,
配置数据属运行时资产, 默认不入库 (`.npz`/`data/*` 被 gitignore)。

| 入口 | 语义 |
|------|------|
| `BaseCamera.serial_number` | 序列号 (读 `open()` 写入的 `_sn`), 未知为 `None`; 所有按序列号存档数据以此为键 |
| `BaseCamera.load_dark_frames(rel_tol=0.02)` | 按序列号载入暗帧集; 无序列号抛 `CameraError`, 从未采集返回**空集** (可 `bool()` 判断), 格式错误报错 |
| `BaseCamera.get_dark_frame(exposure_ms, rel_tol=0.02, allow_nearest=False)` | 按当前曝光取暗帧; **默认严格同曝光匹配**, 不隐式跨曝光套用; 无序列号/无匹配返回 `None` |
| `dark_frames.save_dark_capture(...)` | 采集侧写库 (CLI `tools/ccd/capture_darks.py` 调用) |
| `dark_frames.load_dark_frame(..., allow_nearest=True)` | 显式退到最近曝光档, 调用方自担跨曝光偏置风险 |

`DarkFrame.subtract(frame, clip=False)` 做 `frame - mean` (float32), 形状不一致报错 —— 换过 ROI 的暗帧不能跨 ROI 复用。
离线锁定: `tests/ao_shaping/drivers/ccd/test_camera_dark_frames.py`。

## 相机类型注册表 (common.py)

`common.py` 提供按 **相机类型 + id 获取“未 open”实例** 的注册表 (对应 DM 的 `drivers/dm/_registry.create_dm`):

| 符号 | 说明 |
|------|------|
| `CAMERA_TYPES` | `类型名 → CameraSpec` (`module:attr` 惰性目标 + 构造 kwargs 白名单) |
| `register_camera(name, target, accepted_kwargs=None)` | 注册/覆盖后端; `target` 可为类或 `"module:attr"`; 白名单 `None` = 透传全部 kwargs |
| `create_camera(camera_type, cam_id=0, exposure_time_ms=20.0, **kwargs)` | 构造但**不 open** 的相机实例; 未知类型 `ValueError`, 后端 SDK 缺失 `ImportError` |
| `list_camera_types()` | 已注册类型名排序列表 |

已注册: `daheng` / `miicam` / `ffmpeg` / `image_folder` / `uvc` / `rayci`。`uvc` 的 OpenCV 是**可选运行时依赖** (惰性导入, 缺失时抛带安装提示的 `ImportError`, 不改 `pyproject.toml`); `rayci` 只依赖标准库 `xmlrpc.client`, 要求 RayCi 软件运行中且已启用 XML-RPC (默认 `http://localhost:8080/`), 不含厂商 SDK/文档副本 (CINOGY 禁止未经书面许可转交第三方)。`rayci` 未加入 `CAMERA_TYPE_CHOICES`, CLI 静态选项与 `--help` golden 不变, 须经 `create_camera("rayci", ...)` 使用。惰性解析保证某个后端 SDK 缺失时仅在该类型被请求时失败, 也避免与从本模块导入 `ExposureTime` 的后端发生循环导入。

> Daheng 后端在模块导入时吞掉 SDK `ImportError` (留下未定义的 `gx`), 因此 `create_camera("daheng")` 会把构造期的 `NameError` 归一化为 `ImportError`。

### 自动曝光 `auto_exposure` (统一契约, 两个硬件后端都实现)

```python
cam.auto_exposure(
    target_max=40.0,     # 目标峰值亮度 (0-255 灰度)
    tolerance=5.0,       # 峰值容差 (0-255, 绝对)
    twice_valid=True,    # 需连续两次落入容差才收敛
    max_iterations=20,
    n_sample=1,          # 每次估计峰值的采样帧数
) -> np.ndarray          # 返回调整后的图像
```

- `target_max` / `tolerance` 一律 **0-255 灰度** (与 SDK `ExpectedGrayValue` 及历史 `autoset_exposure_time_ms` 一致)。**不要再传 0-1**。
  `BaseCamera.auto_exposure` 会把高位深帧按 `cam.effective_full_scale(img)` (**生效位深**, 见下方满量程小节) 折算到同一量纲, 因此 `target_max=40` 在 8/12/16-bit 后端上是同一个亮度。
- **契约默认值的唯一来源是基类常量**: `BaseCamera.AUTO_EXPOSURE_TARGET_MAX` / `_TOLERANCE` /
  `_MAX_ITERATIONS` / `_N_SAMPLE` / `_MAX_RATIO` (=3, 三个实现必须一致)。后端覆写本方法时**引用这些常量**作默认值, 不要再抄一遍字面量。
- `BaseCamera.auto_exposure` 是**后端无关的通用比例环** (ffmpeg / image_folder / sim 直接继承), 收敛判据、边界退出、日志与两个硬件后端逐条对齐。
  🔴 它**绝不**调用 `common.auto_exposure` —— 后者的职责是"有原生实现就委托给后端", 反向调用即无限递归。
- `DahengCamera.auto_exposure` 额外有 `use_sdk_auto` / `sdk_settle_frames` (先走 SDK `ExposureAuto="Once"` 快路径, 再比例迭代)。
  - 🔴 **阶段 2 循环内 `skip_first=False`** (2026-12-08 效率优化): `reset_exposure_time` 已消费
    `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧, 保证「改曝光后下一帧即新曝光」为驱动层不变量,
    循环内 `get_numpy_image` 再传 `skip_first=True` 会多丢 1 帧新曝光画面, 纯属浪费。
    每轮迭代省 1 帧 (典型收敛 3~5 轮省 3~5 帧)。循环前的首次取帧仍用 `skip_first=True`:
    阶段 1 刚从 SDK 自动曝光切到手动, `reset_exposure_time` 尚未调用, 需靠 `skip_first`
    兜底 SDK 自动模式下的过渡帧。离线锁定:
    `test_driver_audit_fixes.py::TestDrainDecisionUsesTheDeviceReadback::test_skip_first_false_after_reset_returns_new_exposure`。
- `MIICamera.auto_exposure` 无 SDK 快路径, 只做比例迭代 (单步放大上限 3×); 每次改曝光走 `reset_exposure_time` (Stop→put_ExpoTime→重启拉流), 较慢; 峰值可能锁在 ~85, 高目标 (如 220) 常不可达 → 以边界曝光退出。
- **到边界必须"取到生效值"再比较** (`set_exposure_ms` 的返回值), 不能拿"请求值"比: 后端会把请求钳到设备量程, 用请求值判断会出现「请求=min 但设备停在 >min」的永不退出。
- 历史函数 `autoset_exposure_time_ms` **已移除**, 所有调用点改用 `auto_exposure`。

### 曝光兼容助手 (common.py)

后端曝光 API 不一致 (Daheng 用 `exposure_time` 属性; MiiCam 用 `exposure_time_ms` + `reset_exposure_time()` 的 Stop→set→Start), 统一入口:

| 函数 | 说明 |
|------|------|
| `get_camera_exposure_ms(cam)` | 读取当前**生效**曝光 (ms), **优先设备实时回读** `cam.get_exposure_time_ms()`; 后端无回读 (ffmpeg/image_folder/sim) 才回落 `exposure_time_ms` / `exposure_time` 缓存 |
| `set_camera_exposure_ms(cam, ms)` | 写曝光, 优先 `reset_exposure_time()` (MiiCam 必需), 无该入口才直接写 `exposure_time_ms` / `exposure_time` 属性; **返回后端报告的生效值** (setter 无返回值时回读一次 `get_camera_exposure_ms`) —— 请求值不是合法的量纲归一化基准 |
| `get_camera_exposure_range(cam)` | `(min_ms, max_ms)`, 优先后端 `get_exposure_range()` (大恒 = 设备真值量程), 再回落属性 `min/max_exposure_ms`, 都没有时用 `BaseCamera.DEFAULT_EXPOSURE_RANGE_MS` (`0.011–10000`) |
| `auto_exposure(cam, target_max, tolerance=5.0, twice_valid=True, max_iterations=20, n_sample=1)` | 后端有**自己的** `auto_exposure` (Daheng/MiiCam/SimPib/ffmpeg) 就按签名筛选后委托 (基类继承来的不算, 避免自递归), 否则在 helper 内跑同一份通用比例环 (鸭子类型的相机 shim) |

> **曝光「回读」= 设备实际生效值, 不是你请求的值** (见下方已知坑第 2 条)。
> 后端实现该契约的单一入口是 `get_exposure_time_ms()`:
> `DahengCamera` 读 GenICam `ExposureTime` 特征 (设备真值);
> `MIICamera` 返回驱动侧**已钳制 + 已量化到整数微秒**的缓存 (SDK 无可靠 `ExpoTime` getter,
> 帧信息里的 `expotime` 也不回读), 量化规则见 `MIICamera._quantize_exposure_us()`;
> `UvcCamera` 读 `CAP_PROP_EXPOSURE` (log2 秒 → ms), 并把设备**截断到整数档**后的值写回缓存。
> 基类 `BaseCamera.get_exposure_time_ms()` 只能读 `exposure_time_ms` / `exposure_time` 缓存 ——
> **有设备回读能力的后端必须覆写它**, 否则会静默退回缓存, 那正是 issue #32 的缺陷形态。

> **曝光「改完」也不等于「下一帧就是新曝光」** (见下方已知坑第 4 条)。
> 大恒在取流进行中直接写 `ExposureTime`, 改动之前就开始积分的帧仍留在 SDK 流水线里;
> `DahengCamera.reset_exposure_time` 因此在曝光真的改变后消费掉
> `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧, 让「改曝光后的第一帧就是新曝光」成为
> **驱动层的不变量**。其他后端若也有此行为, 必须在各自的曝光写入口做同样的事 ——
> `get_numpy_image` 自带的 `skip_first` 只丢 1 帧, **不够**。

## BaseCamera 接口

`BaseCamera` 定义相机驱动的统一接口 (继承 `Device` 的相机需实现):

| 方法 | 说明 |
|------|------|
| `initialize()` | 初始化相机 |
| `open()` | 打开相机 (initialize 的别名); 成功返回 `None`, 失败抛异常并携带具体信息 |
| `open_existing_configuration()` | **沿用设备现有配置**打开 (不写曝光 / 自动曝光 / ROI / 增益); 基类默认抛 `CameraError`, **绝不默认委托 `open()`** (多数后端的 `open()` 自身就写配置, 委托等于欺骗调用方); 只有真正不写采集配置的后端才覆写 (Daheng / MIICam 用临时 `_preserve_device_config` 标记 + `try/finally` 复位); ffmpeg / image_folder 等保持显式报错 |
| `close()` | 关闭相机 |
| `reset_exposure_time(time_ms)` | 设置曝光时间 (MIICAM 须 Stop→设置→重启拉流); **返回生效曝光 (ms)**, 不是请求值 |
| `reset_window(center, size)` | 设置 ROI 窗口; 大恒返回 `((w, h), (cx, cy))` **回读后的生效窗口**, 其余后端返回 `None` |
| `get_numpy_image(n_sample, skip_first)` | 获取图像 (无 `denoise` 参数 —— 降噪不属于采集契约) |
| `get_exposure_time_ms()` | **生效**曝光 (ms) —— 曝光读取的唯一入口; 基类读缓存, 有设备回读的后端必须覆写 |
| `get_exposure_range()` | `(min_ms, max_ms)`; 基类读后端 SDK 量程属性, 否则 `DEFAULT_EXPOSURE_RANGE_MS` |
| `auto_exposure(target_max, tolerance, twice_valid, max_iterations, n_sample)` | 统一自动曝光入口 (0-255 灰度), 基类给通用比例环 |
| `enable_auto_exposure(enable, mode)` | 启用/禁用自动曝光 |
| `get_auto_exposure_state()` | 获取自动曝光状态 |
| `set_auto_exposure_range(...)` | 设置自动曝光范围 |
| `set_auto_exposure_target(target)` | 设 SDK 侧目标亮度 (0-255 灰度; 大恒/MiiCam 有原生实现, ffmpeg/image_folder 抛 `NotImplementedError`); 基类记录并**返回生效（钳制后）目标**, 不是请求值 |
| `get_cam_list()` | 获取可用相机列表 (static) |
| `get_window()` | **只读**回读设备当前 ROI, 返回 `((w, h), (cx, cy))`; 基类默认抛 `CameraError` (无可信回读能力的后端必须明确报不支持, 不得拿驱动默认值冒充设备开窗) |

### 保留配置打开的边界 (2026-12-04)

「保留现有配置」**不等于完全只读 open**。保留打开仍会写与采集配置无关的打开动作:
Daheng 为 `TriggerSelector=FrameStart` / `TriggerMode=Off` / `set_acquisition_buffer_number(2)` /
`StreamBufferHandlingMode=NewestOnly` / `stream_on()`
(触发态是设备持久寄存器, 跨进程残留, 必须复位才能出连续帧; 采集缓冲必须在 `stream_on()` 前设置,
`StreamAnnouncedBufferCount` 到开流后才反映真值; 本项目 CCD 多用于闭环, 2 帧 + `NewestOnly`
是真机实测可取帧的最小配置, 队列满时只保留最新帧, `get_image()` 拿到的是最新帧而非滞留旧帧);
MIICam 为 `put_Option(MIICAM_OPTION_FLUSH, 3)`、临时句柄 Stop/Close、流 Stop / `StartPullModeWithCallback`。
这些属于打开本身, 逐条在测试里点明, 不得宣称「完全只读」。

⚠️ **MIICam 保留打开后、首次显式写曝光之前, 曝光回读不可信**: SDK 无可靠 `ExpoTime` getter,
平时以「已钳制 + 已量化」的驱动缓存为权威, 但保留打开恰恰不写曝光, 缓存此时**不代表设备**。
因此此状态下 `MIICamera.get_exposure_time_ms()` 抛 `CameraError` 而不是返回一个编造的值;
显式 `reset_exposure_time()` 之后缓存重新可信, 回读恢复正常。开窗则走 `get_Roi()` 真值回读, 不可用即抛错。
| `pixel_size_um` | 传感器像元边长 (µm), **类属性**, 默认 `0` = 未知 |
| `require_pixel_size_um()` | 取像元边长; 未知时抛 `CameraError` 并说明补救办法 |
| `supports_callback_stream` | 类属性: 后端是否由 SDK 在内部线程推帧 (MiiCam=True); False 时 `start_stream` 走基类轮询 |
| `stream_poll_interval_s` | 类属性: 轮询取流帧间额外间隔 (秒); 0 = 由 `get_numpy_image` 自身阻塞 |
| `start_stream(on_frame)` | 启动后台取流 (GUI 用); 默认轮询线程调 `get_numpy_image(1, skip_first=False)`, MiiCam 覆写为 SDK 回调模式 |
| `stop_stream()` | 停止取流 (幂等); 保证取流线程退出 |
| `set_exposure_ms(ms)` | 运行中改曝光的安全入口, 返回生效值; 默认委托 `reset_exposure_time` (MiiCam 走快速通道) |
| `bit_depth` | 实例属性: 当前**生效**位深 (bit), 默认 `None` = 未声明/未打开; 只放后端**回读到的真值**, 不是请求值 |
| `supported_bit_depths` | 类属性: 该后端可切换的位深档位, 默认 `()` = 不支持 (ffmpeg/image_folder/sim 不登记) |
| `set_bit_depth(bits)` | 切换输出位深, **返回设备回读的生效值**; 基类默认抛 `CameraError` (未登记档位); 档位不支持抛 `ValueError`, 不回落 |
| `_full_scale(source_dtype=None)` | 生效位深的满量程 (255/4095/65535); 位深未知才退回 `source_dtype` 整数上限, 再退回 255 —— **不按帧 dtype 猜位深** |
| `effective_full_scale(img)` | 一帧的生效满量程: 帧上的显式标注 (`AveragedFrame.full_scale`) 优先, 否则按本相机生效位深解析 |

具体驱动 (MIICAM/FFmpeg/Daheng) 还提供 `set_auto_exposure_target(target)` 方法 (非抽象, 由各驱动自行实现)。

### 像元尺寸 `pixel_size_um` (2026-10-29)

像元尺寸决定全部远场物理标度 (像素 ↔ 空间频率 → 焦距 / 束腰 / 目标边长), 因此它是
**驱动的类属性**, 不是各脚本的 CLI 默认值 —— 调用方一律读 `cam.pixel_size_um`
(或 `cam.require_pixel_size_um()`), 不得再硬编码数值。

| 后端 | 来源 | 行为 |
|------|------|------|
| `BaseCamera` | — | `pixel_size_um = 0.0` (未知)。`require_pixel_size_um()` 抛 `CameraError`, 错误信息带后端名与补救命令 |
| `DahengCamera` | 型号级配置 `<CCD_CONFIG_DIR>/ccd/models.json` → 已知型号表 → 报错 | 属性按型号解析 (见下); **未登记就报错**, 不猜数 |
| `MIICamera` | 写死 | `pixel_size_um = 2.9` —— 该后端目前只支持一款相机, 换型号改这一处 |
| `SimPibCCD` (`--cam-type sim`) | 孪生口径 | `pixel_size_um = CCD_PIXEL_UM` (与 `SimPibSystem` 的远场标度同源) |
| `SimulatedCCD` | 构造参数 | `SimulatedCCD(pixel_size_um=...)`, 默认 `0` (通用仿真相机没有固定物理口径) |
| `FFmpegCamera` / `ImageFolderCamera` | — | 沿用基类 `0` (视频/图集回放没有可靠的物理标度) |
| `UvcCamera` | — | 沿用基类 `0` (设备未文档化像元尺寸, 不猜数) |

**大恒为什么按型号而不是按序列号**: 像元尺寸是**型号属性**, 同一型号的多台相机共用同一个值;
按序列号存 (`CCDParams`) 会让每接一台新相机都要重新登记同一个数。配置文件
`data/ccd_configs/ccd/models.json`:

```json
{
  "MER2-507-23GM": {"pixel_size_um": 2.2}
}
```

解析顺序: 型号配置 → `KNOWN_MODEL_PIXEL_SIZE_UM` (历史口径, 前缀匹配, 只作回落) →
抛 `CameraError` (信息里给出登记命令)。实现集中在零导入叶子
`drivers/ccd/pixel_size.py` (不 import 任何 SDK, 模块作用域不读盘)。

**缺登记时怎么补** (驱动只报错、不交互, 交互在脚本/命令行侧):

```bash
python -m ao_shaping.drivers.ccd.pixel_size                 # 列出已登记型号
python -m ao_shaping.drivers.ccd.pixel_size --prompt        # 询问当前连接的大恒相机型号并录入
python -m ao_shaping.drivers.ccd.pixel_size --store MER2-507-23GM 2.2
```

脚本侧对应 `cam.ensure_pixel_size_um(prompt=input)` (未登记则提问 + 写入配置 + 本实例生效)。

### 位深 `bit_depth` / `supported_bit_depths` / `set_bit_depth` (2026-11-12)

输出位深决定**满量程** (8 bit=255 / 12 bit=4095 / 16 bit=65535), 一切按满量程折算的判据
(饱和保护、线性度、峰值统计) 都建立在它上面, 所以它与像元尺寸、曝光一样属于**驱动契约**,
不是各脚本的 CLI 默认值。

| 成员 | 位置 | 语义 |
|------|------|------|
| `supported_bit_depths` | 类属性 | 该后端能切的档位; 基类默认 `()` = **不支持**, `DahengCamera = (8, 12, 16)` |
| `bit_depth` | 实例属性 | **生效**位深 (设备回读值), 基类默认 `None` (未知/未打开); 绝不留请求值 |
| `set_bit_depth(bits)` | 方法 | 换位深, 返回生效值; 基类默认抛 `CameraError` |

四条契约 (`BaseCamera.set_bit_depth` 的 docstring 是权威口径, 后端必须逐条落实):

1. **不支持就报错, 不回落** —— 档位不在 `supported_bit_depths` ⇒ `ValueError`。12 bit 静默
   退回 MONO8 会把满量程从 4095 变成 255。
2. **写完必须回读** —— gxipy 的枚举特征 `set` 与 `IntFeature.set` 同款风险: 越界/不支持的值
   **不抛异常**、只 print 噪声然后保留旧值。回读与请求不符 ⇒ `CameraError`, 但**先把设备真值
   写进 `bit_depth`** 再抛, 调用方读缓存不会拿到虚报档位。
3. **位深与 ROI / 传输块大小成对变化** —— 换位深等于换 `bytes_per_pixel`, 与 `reset_window`
   的 SDK 路径、多帧平均的 `dtype` 互相牵制 (见 `tests/ao_shaping/drivers/ccd/test_frame_averaging.py`)。
4. **换档后的旧格式帧不许流到调用方** —— 与「改曝光后 1~2 帧仍是旧曝光」同一根因 (帧已在流水线里),
   所以位深真的变了**且 SDK 正在拉流**时消费掉 `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧; 没变则不消费。
   ⚠️ **未开流时绝不取帧**: `get_image` 在停流状态下永不返回 ⇒ 死等, 由 `DahengCamera._acquisition_on`
   把关 (`initialize()` 末尾 `stream_on` 后置真, `close()` 置假)。因此 `initialize()` 应用配置位深时
   只写格式、不消费帧 —— 这正是位深必须在开流前写好的原因。

5. 🔴 **拉流中 `PixelFormat` 不可写** (2026-11-17 真机实测, 相机 FJB24112232): GenICam 的
   `PixelFormat` 在取流进行时 `set` **不生效** —— SDK 只 print `PixelFormat.set: is not writeable` 并
   **保留旧格式**, 回读仍是 `Mono8` (与第 2 条的「越界静默保留旧值」同源, 但这里是设备**不支持热切换**
   而非请求值越界)。故 `set_bit_depth` 必须先 `stream_off()` → 写 `PixelFormat` → 回读校验 →
   `stream_on()` 复流; `finally` 里复流, **抛错也不许把相机留在停流状态**。复流本身已把旧格式帧清出
   流水线, 随后的丢弃帧是双保险。离线锁定:
   `tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py::test_daheng_set_bit_depth_stops_stream_before_writing_pixel_format`。

大恒的映射集中在**一处**类属性, `supported_bit_depths` 由它推导, 加一档不会漏改:

```python
_BIT_DEPTH_PIXEL_FORMATS = {8: "MONO8", 12: "MONO12", 16: "MONO16"}
supported_bit_depths = tuple(_BIT_DEPTH_PIXEL_FORMATS)
```

回读形态用 `DahengCamera._bit_depth_of_format()` 归一化 (名称串 `"Mono12"` / PFNC 代码 /
`(代码, 名称)` 元组 / 带 `.name` 的枚举成员都认), 认不出来返回 `None` —— 按契约第 2 条报错。
生效值经 `CCD_CONFIG.collect` → `save_config()` 落盘 (`CCDParams.bit_depth`), 下次 `open()` 由
`initialize()` 调 `set_bit_depth(self.bit_depth)` 重新下发并回读校验。

离线锁定: `tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py` (假 SDK, 不接相机)。

### 满量程 `full_scale` —— 绑**生效位深**, 不绑帧 dtype (2026-11-16, issue #246)

🔴 **帧的 dtype 不是位深**。大恒 MONO12 帧的 `get_numpy_array()` 返回 `uint16`, MiiCam 高位深
模式同样是「12/14 bit 装进 uint16 容器」, 于是按 `np.iinfo(dtype).max` 推导满量程会得到
**65535 而不是 4095**。实测危害 (2026-11-16, 相机 FJB24112232): 饱和帧峰值 4095 被
`normalize_peak_to_gray` 折成 `4095 × 255 / 65535 = 15.9` 灰度, 自动曝光把饱和帧误判成「过暗」,
一路把曝光推到 1000 ms 上限 (日志 `target brightness 180 unreachable (peak 15.9)`)。
同源的还有饱和保护 (`is_saturated`)、多帧融合的 `detector_full_scale`、HDR 阶梯。

**取值优先级 (唯一口径, `BaseCamera._full_scale` / `effective_full_scale` 是权威实现)**:

1. 帧上的**显式标注** `AveragedFrame.full_scale` —— 后端产帧时按生效位深写入, 显式标注胜过任何推断;
2. 相机实例的**生效位深** `bit_depth` (设备回读真值) → `(1 << bits) - 1`;
3. `source_dtype` 的整数上限 —— **仅**在位深未知时兜底 (ffmpeg / image_folder 这类没有位深真值的回放后端);
4. `common.DETECTOR_FULL_SCALE` (255.0) —— 非整数帧且无相机信息时。

| 入口 | 用法 |
|------|------|
| `cam._full_scale(source_dtype=None)` | 相机侧生效满量程; 后端产帧标注、峰值折算都走它 |
| `cam.effective_full_scale(img)` | 一帧的生效满量程 (帧标注优先, 否则按相机位深); **饱和/融合判据一律用它** |
| `common.full_scale(img, camera=None)` | 无相机上下文的数组工具入口; 手上有相机就**传进去**, 否则只能落到 dtype 兜底 |
| `common.is_saturated(img, camera=None)` | 同上; `resample_on_saturation(img, cam, ...)` 已自带 `cam`, 内部按相机位深取阈值 |
| `common.normalize_peak_to_gray(img, full_scale=None)` | 0-255 灰度折算; 后端**必须**显式传生效满量程 |

后端职责 (谁产帧谁标注):

| 后端 | `bit_depth` 来源 | 满量程标注 |
|------|------------------|------------|
| `DahengCamera` | `set_bit_depth` 回读 (`_bit_depth_of_format` 归一化) | `get_numpy_image` 的 `AveragedFrame(full_scale=self._full_scale(dtype))`; `_full_scale` / `_auto_exposure_peak` **已上移到基类**, 大恒只负责声明位深 |
| `MIICamera` | `_init_bit_depth()` 按 `cam.MaxBitDepth()` **回读**写入契约属性 `bit_depth` (高位深模式 = 传感器真值, 8-bit 与所有回落分支 = 8) | 同上 |
| `FFmpegCamera` | 恒 `None` (回放源无位深真值) | 多帧平均显式标注 `full_scale=self._full_scale(dtype)`, 值等于 dtype 兜底 —— 让「按 dtype」成为被声明的选择而非隐式默认 |
| `ImageFolderCamera` | 恒 `None` | 多帧平均返回**裸 uint8 数组** (非 `AveragedFrame`), 无显式标注, 走 dtype 兜底 (uint8 → 255) |
| `UvcCamera` | 恒 `8` (DirectShow 交付 YUY2/8 bit, 无可切档位) | 多帧平均显式标注 `full_scale=self._full_scale(first.dtype)` = 255; 单帧保持 `uint8` |
| `SimulatedCCD` / `SimPibCCD` | 不声明 → `None` | 走基类兜底 |

⚠️ **单帧路径没有 `AveragedFrame` 标注** (`get_numpy_image(n_sample=1)` 直接返回后端的裸
uint8/uint16 数组), 所以判据必须经**相机实例**取满量程, 不能只靠帧属性 —— 这正是
`common.full_scale(img, camera)` / `is_saturated(img, camera)` 多一个可选相机参数的原因。

离线锁定: `tests/ao_shaping/drivers/ccd/test_full_scale_contract.py` (全后端假 SDK 映射) 与
`tests/ao_shaping/drivers/ccd/daheng/test_bit_depth_full_scale.py` (大恒 12-bit 回归);
物理锁定: `tests/ao_shaping/drivers/ccd/test_full_scale_hardware.py` (`pytest.mark.hardware`,
在线检查走 `daheng/discovery.py` 的 SDK 枚举, 不 ping 固定 IP)。

**runner / 脚本的统一入口**是 `camera_pixel_size_um_for(cam_type, cam_id, *, camera=None, prompt=None)`:
命令行把「未指定」写成 `0`, 由它按后端换成真实值 —— 已打开的 `camera` 实例优先
(`cam.require_pixel_size_um()`), 否则按类型查型号配置 (大恒**只枚举设备不打开**),
`miicam` 取写死的 2.9, `sim` 取孪生口径。型号未登记时, 交互终端才提问 (默认写盘),
非交互环境直接抛驱动侧的 `CameraError`。

⚠️ **GenICam 的 `PixelSize` 特征不是像元边长** —— 它是**位深** (`GxPixelSizeEntry`: BPP8=8 …),
读它当像元尺寸会得到 `8 µm`。物理像元间距只能来自型号配置或器件手册。

## 已知坑

- **Daheng 连续模式 `get_image()` 无帧时静默死循环** (2026-12-03 flip_gray sweep 实测挂死 16 分钟):
  `DahengCamera.__take_one_shot` 的连续模式分支原为裸 `get_image()` + `while True`, 取流虽开但
  没有帧到达 (相机掉线/网线断/SDK 静默) 时 `get_image()` 无限阻塞, 采集线程无声挂死。
  修复: 与触发模式对称, 连续模式也用有界等待 —— `continuous_frame_timeout_s` (类默认
  `CONTINUOUS_FRAME_TIMEOUT_S=5.0`, 长曝光需在实例上调大) + 每次
  `get_image(timeout=min(remaining_ms, 1000))`, 到 deadline 抛 `CameraError`
  (信息含「连续模式无帧」)。坏帧跳过语义不变。离线锁定:
  `tests/ao_shaping/drivers/ccd/daheng/test_trigger.py::TestTriggerWait`
  (`test_continuous_mode_timeout_raises_clear_error` 等)。
- **Daheng `TriggerMode`/`TriggerSource` 是设备持久寄存器, 跨进程残留** (2026-12-04 flip_gray sweep 实测, 相机 FJB24112232): 某次采集进程走了 `set_trigger_mode(True)` + `TriggerSource=Software` 后被强杀, 没走清理路径, 之后**每个新进程 `open()` 都继承到 `TriggerMode=(1,'On')`**。软件触发模式下连续拉流必须逐帧 `TriggerSoftware` 才出帧, 于是连续模式永不出帧 —— 表现为「连续模式无帧到达」5 s 超时、`StreamDelivered/Incomplete/Lost` 三计数器全 0, 且复流/改曝光/重开进程/重开相机都救不回 (只有显式写 `TriggerMode=Off` 能恢复)。旧注释「设备重新打开后不继承上一次的触发状态」被证伪。修复: `initialize()` 的 `_configure_opened_device` 在 `stream_on` 之前调用 `set_trigger_mode(False)`, 把设备触发态与驱动标记 `_trigger_enabled=False` 对齐。离线锁定: `tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py::test_daheng_initialize_resets_persisted_trigger_mode_to_off` (假设备从 `TriggerMode=On` 起步, open 后必须变 `Off`)。下次遇到「连续模式无帧、计数器全 0」先查这一条, 不要再去查位深/曝光/SDK 缓冲。
- **Daheng 采集缓冲数必须在 `stream_on()` 前设置, 生效值要开流后回读; 闭环取最新帧用 2 帧 + NewestOnly** (2026-12-07 真机核验, 2026-12-08 闭环口径与矩阵实测, 相机 FJB24112232): `DataStream.set_acquisition_buffer_number(2)` 写在 `stream_on()` 前, 写后 `StreamAnnouncedBufferCount` 仍为 0; `stream_on()` 后回读为 2。驱动因此把 `STREAM_BUFFER_COUNT=2` 作为类常量, 开流前设置、开流后校验, 不符就 `close_device()` 并报错。SDK 手册只规定 `buf_num ∈ [1, 0xffffffff]`, 不规定 3~6。**真机矩阵 (2026-12-08, 缓冲数 × StreamBufferHandlingMode 各组合连续 3 次 get_image):** 1 帧 + NewestOnly **不可用** —— 帧照常完成 (`StreamDeliveredFrameCount` 递增) 但 `get_image()` 永远返回 None (3/3 超时), 是该模式可取帧的最小值陷阱; 1 帧 + OldestFirst、2/3/4 帧各组合均可用。本项目 CCD 多用于闭环、取最新帧优先: NewestOnly 在缓冲队列满时丢弃最旧帧只保留最新帧, 2 帧为该模式下真机实测可取帧的最小值, 队列最多滞留一帧, `get_image()` 拿到的是最新可用帧。离线锁定: `tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py::TestStreamBufferHardening`。
- **Daheng gxipy `IntFeature.set` 越界会「静默保留旧窗口」** (SDK gxiapi.py `IntFeature.set`/`range_check`): 请求值不在特征 `[min, max, inc]` 网格 (如 `Height.range=[2, 1138, 2]`) 时, gxipy **不抛异常**, 只 `print()` 噪声 "IntFeature.set: int_value out of bounds, ..." 然后**保留上一次的窗口** — 调用方拿到的仍是旧窗口而无从知晓 (2026-09-23 实测: 开窗设置/关闭时缓冲报错, 窗口被钳到 930×632)。修复: `DahengCamera.reset_window` 在 set 前用 `_clamp_int(value, feature.get_range())` 把宽高/偏移钳到合法网格 (warning 记录钳制), 并 readback (`Width.get()`/`Height.get()`/`OffsetX.get()`) 校验 — 若 SDK 确保留旧值则 warning + 返回实际生效窗口 `((w,h), center)`。调用方必须用返回的生效尺寸/中心, 不要拿请求值当生效值。新代码一律经 `reset_window` 返回的 readback 值; 已在 `tests/ao_shaping/drivers/ccd/daheng/test_reset_window.py` 离线锁定 (钳制/读回/全帧分支)。
- **MiiCam 曝光修改**: 须通过 `reset_exposure_time()` (Stop→put_ExpoTime→重启拉流); 曝光 <0.1ms 信号淹没在噪声 (max≤10), 建议 ≥0.2ms; 峰值可能锁在 ~85, 质量指标优先用 mean/亮区而非 max。
- **MiiCam `put_Size` 只认分辨率档, 硬件开窗只能走 `put_Roi`; 且开窗不加速帧率** (2026-12-18 实测, IUA4100KPA, 探针 `scripts/ccd/miicam_roi_fps_probe{2,3}.py`, 产物 `data/debug/miicam_roi_fps3_20261218_211007/`):
  - `Miicam_put_Size(w, h)` 对本机只接受设备枚举的档位 (2688×1520); 1344×760 / 672×380 一律 `HRESULTException: 参数错误`。旧 `reset_window` 拿它当任意开窗入口, 撞进 except 分支被静默拉回全帧 ⇒ **2026-12-18 之前所有 MiiCam `reset_window(size=...)` 调用请求的窗口都没有落地, 实际采的是全帧**。修复: `put_Size` 失败只记 debug, 尺寸与位置一起交给 `put_Roi(x, y, w, h)` (offset/尺寸须偶数)。
  - 开窗生效后**出帧尺寸以 `get_FinalSize()` 为准**: `get_Size()` 返回的是设备分辨率档, ROI 之后仍报 2688×1520, 拿它 reshape 会崩 (`__update_properties` 已改用 FinalSize)。实测 672×380 → 帧 `(380, 672)`, 128×128 → `(128, 128)`, 复位 → `(1520, 2688)`。
  - **帧率与窗口面积完全无关**: 曝光 0.05 / 1 / 5 / 10 ms 下, 全帧与 1344×760 / 672×380 / 160×120 / 64×64 的帧间隔**恒为 12572 us (79.542 fps)**, 加速比例 1.00×; 只有曝光 ≥ 约 13 ms 时周期才被曝光钳住 (20 ms → 20041 us / 49.90 fps), 那时与 ROI 也无关。2×2 binning 同为 1.00×。⇒ 该型号的采集周期被 SDK/固件限在固定节奏, ROI 省下的读出时间被掩盖; **提采集率只能降曝光, 不能靠开窗**。
- **MiiCam 响应呈台阶状, 比例迭代存在死区** (2026-10-22 实测, 探针 `scripts/ccd/miicam_auto_exposure_probe.py`, 产物 `data/debug/miicam_auto_exposure_2026102x_*`): 当前光照下峰值/均值随曝光不是线性而是阶梯 —— 档位 (设备曝光, 均值 counts): ≤17us≈31, 18-22us≈42, 25-30us≈51, 40us≈65, 50us≈71; 峰值对应 ≈185/220/242/255/255 (40us 起饱和)。台阶边界在 17→18us (+6% 曝光 → +35% 均值)、22→25us、~35→40us。因此 `auto_exposure` 的比例迭代: ① 目标带落在台阶之间时在两个相邻档位间振荡直至 `max_iterations` (有界不收敛, 每次约 17s/20 次修改); ② 目标低于最低档位时正确地在最小曝光边界退出 (1 次修改); ③ 目标带覆盖某档位时正常收敛 (0-4 次修改)。另外该场景 0.02ms 峰值实测 200-220 (2026-10-22 晚, 半小时内漂移 ±5%), 而非早前记录的 140; 曝光 ≤11us 亦有 ~180 counts (旧记录 "<0.1ms 淹没在噪声" 是当时光照条件下的结论, 已不适用)。**帧信息 `MiicamFrameInfoV3.expotime` 在本机不回读** (flag=0x3, 无 `MIICAM_FRAMEINFO_FLAG_EXPOTIME`=0x04, 字段恒 0) —— 设备侧曝光真值只能取驱动缓存, 因此该缓存**必须是下发给 SDK 的那个整数微秒**: `MIICamera._quantize_exposure_us()` 先钳到 `[MIN, MAX_EXPOSURE_MS]` 再 `int(round(ms*1000))`, `_clamp_exposure_ms` 把量化结果 (`µs/1000`) 写回 `exposure_time_ms`, 每个 `put_ExpoTime` 调用点都走它 (请求 0.0117ms ⇒ 缓存与设备都是 12µs, 不再漂移)。用 `round` 而不是 `int` 截断: 截断对已量化值不闭合 (`int(1.001*1000) == 1000`), 回读会每读一次再掉 1µs。脏数据排查结论: 帧序号逐帧 +1、时间戳恒 12572us 推进、相邻帧平均绝对差 ~2 counts 无重复帧、交叉切换测试 (16/17/18/19us 多轮交替) 亮度确定性地跟随请求且切换后无滞后 (lag 0-3%) —— **台阶是传感器/SDK 曝光映射的真实属性, 不是读到脏数据**。
- **曝光回读 ≠ 缓存值, 差一个微秒也会骗人** (issue #32, `get_camera_exposure_ms` 回读失真): 两个后端都会把曝光**钳制并量化到整数微秒**才下发给 SDK —— Daheng 是 `ExposureTime.set(int(ms*1000))`, MiiCam 是 `put_ExpoTime(int(ms*1000))` —— 但驱动侧的 `exposure_time_ms` 缓存保留的是**未经量化的原始请求**, 且从不随设备回读刷新。于是「日志里记的曝光」与「传感器实际用的曝光」长期漂移, 一切依赖曝光真值的判据 (饱和保护、δ 扫描、线性度) 都建立在错值上。**契约: 一律经 `get_exposure_time_ms()` 取值** —— Daheng 读 GenICam 特征拿设备真值; MiiCam 因 SDK 无可靠 getter, 以「已钳制+量化」的缓存为权威 (**不可**改回未量化的请求, 那会虚报一个设备并未使用的曝光)。`get_camera_exposure_ms()` 已按此优先级实现, 离线锁定于 `tests/ao_shaping/drivers/ccd/test_camera_registry.py`。
- **MiiCam 位深**: 实测该硬件 `_detect_raw_format` 报 `MONO16` 而非 `MONO14` (test_ccd.py::test_cam_bit_depth_initialization 预期 MONO14 会失败 — 硬件现实, 非代码缺陷)。
- **MiiCam `get_RawFormat()` 返回整数 fourcc, 不能直接和字符串比较** (2026-11-17 真机实测, 相机 TP2408221418059418FD83E3A448D82): SDK 返回的是 32 位整数 (`MAKEFOURCC` 小端拼装), 历史实现拿整数直接与 `"YUYV"`/`"YMono"`/`"RGGB"` 等字符串比较, **三个分支全部为死路**, 真机被静默落到兜底日志。本机实测 `get_RawFormat()` 返回 `1111967570 = 0x42474752` → 小端解出 **`RGGB`** (Bayer 单色, 读为灰度)。修复: 先把整数按 `(x & 0xFFFFFFFF).to_bytes(4, "little").decode("ascii")` 解出 4 字符再比较; `bytes`/`str` 形态兼容保留。单色 fourcc 按 SDK 文档是 `MAKEFOURCC('Y','Y','Y','Y')`(`YYYY`), 另兼容 `YMon` 与历史字面量 `YMono`。离线锁定: `tests/ao_shaping/drivers/ccd/test_miicam_raw_format.py` (RGGB/Bayer 其余三色/YUV422 三色/单色/兜底)。
- **Daheng 改曝光后, 前 1~2 帧仍是上一档曝光的画面** (2026-10-21 实测, 相机 FJB24112232): 大恒 SDK 在**取流进行中**直接写 GenICam `ExposureTime`, **改动之前**就已经开始积分的帧仍留在 SDK 流水线里, 于是改完曝光后紧接着取到的帧还是旧曝光的画面。实测阶梯 (每次改动后连抓 4 个原始帧, mean/max): `2 -> 20 ms` 的前两帧是 0.343/5、0.320/5 (仍是 2 ms), 第三帧才出现 20 ms 的 0.559/42; `20 -> 2 ms` 的前两帧是 0.596/43、0.596/41 (仍是 20 ms); `1 -> 50`、`10 -> 100 ms` 滞后 1 帧; `100 -> 10 ms` 那次没滞后 ⇒ **间歇发生, 不能靠「发现不一致再补救」, 必须无条件消费**。
  - **实测危害**: 2026-10-20 录下的测光阶梯 (`data/debug/light_level_probe/20261020_092550`) 就这样把 5 ms 档的峰值记成了 2 ms 档的值 (17 == 17), 而相邻两帧之差大到 ≈ 峰值本身 (50 ms 档 delta=156 vs max=158) —— 那一档的读数是旧曝光的画面。**任何「改曝光后立刻测量」的路径都会读到错档**: `common.resolve_exposure_ms` 的曝光二分 (用旧曝光的峰值判断新曝光 → 收敛到错误曝光)、`common.auto_exposure` 比例环、`diagnose_light_level.py` 阶梯扫描。
  - **修复**: `DahengCamera.reset_exposure_time` 在曝光**真的改变**后消费掉 `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧 (留 1 帧余量; 实测滞后上限 2 帧), 使「改曝光后的第一帧就是新曝光」成为驱动层不变量; 曝光没变则不消费 (避免白花 3 帧采集时间)。代价是 3 帧的采集时间 (曝光 100 ms 时约 300 ms)。离线锁定于 `tests/ao_shaping/drivers/ccd/daheng/test_reset_exposure_time.py` (假相机模拟 SDK 排队: 改曝光时旧帧留在队列里)。
  - **注意**: `get_numpy_image` 的 `skip_first=True` 只丢 1 帧, **不足以**覆盖本坑; 且 MiiCam 走 Stop→设置→重启拉流, 天然没有这个问题 —— 两者不可混为一谈。**2026-12-08 优化**: `auto_exposure` 阶段 2 循环内改用 `skip_first=False` (与 `reset_exposure_time` 的 3 帧排空不重复, 每轮迭代省 1 帧); 循环前首次取帧仍保留 `skip_first=True`。离线锁定: `tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py::TestDrainDecisionUsesTheDeviceReadback::test_skip_first_false_after_reset_returns_new_exposure`。
  - **复核 (2026-10-22)**: 因上述错档, 2026-10-20 的三份阶梯记录 (`data/debug/light_level_probe/20261020_092526` / `20261020_092550` / `20261020_093523`) **整份作废**, 只保留作危害实例; 引用了它们的**定量**结论必须重验。修复后用 `diagnose_light_level.py` 重录 (相机 FJB24112232, 2026-10-22 09:02, `data/debug/light_level_probe/20261022_090226`): 0.05 ms→2 counts (读出噪声底)、0.2→5、1→24、2→45、5→109、10→213、20→255 (饱和) —— **逐档严格线性, 无错档台阶** ⇒ 本台实验系统当前可用曝光窗口 **1–10 ms**, 20 ms 起饱和; 阶梯不再需要为「错档」留冗余档位。
  - **另一个独立陷阱 (同源不同因)**: 曝光上限估计 (倍增阶梯 + 线性外推) 会被**噪声底**毒化 —— 阶梯最低档画面无光、峰值只有读出噪声 (2 counts), 而估计器原先只跳过「零峰」帧, 于是噪声帧进入外推: `0.02 ms × 0.9 / (2/255) = 2.295 ms`, × headroom 0.9 = **2.0655 ms** (比真值低约 30 倍), 随后的安全检查因此拒掉合法曝光。已修为「峰值须显著高于该帧自身噪声底」(稳健量 1.4826·MAD, k=4; 见 `utils/image/exposure_control.py`); 真机复核: 2.0655 ms → **75.5 ms**。**两个坑会同时出现**: 陈旧帧让读数错档, 噪声底让上限被压低 —— 修一个不够。

- **通用 UVC 摄像头 (OpenCV DirectShow) 的三条硬约束** (2026-12-08 实测, 设备 `USB2.0 PC CAMERA` / VID_1908&PID_2310):
  ① **曝光是 log2(秒) 且设备截断到整数档**, 请求 20 ms (log2≈-5.64) 实际回读 -5 ⇒ 31.25 ms; 越界钳到 `[-8, 0]` (3.906–1000 ms)。必须回读 `CAP_PROP_EXPOSURE` 当生效真值, 不能拿请求值, 否则重演 issue #32。写入后还有 1~2 帧旧曝光画面, `UvcCamera.reset_exposure_time` 因此消费 `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧。
  ② **开窗不可信**: 请求 352×288/320×240 等尺寸被静默改成 640×360, 只有全帧 640×480 可靠。驱动因此只接受全帧开窗, 其余抛 `CameraError`, 不返回「看起来生效」的假窗口。
  ③ **自动曝光无法回读**: `CAP_PROP_AUTO_EXPOSURE` 写 `1.0` 确实改变亮度 (~100 vs ~7), 但回读恒 `-1.0`, 无法确认档位; 驱动明确报错, 不返回编造的状态。按设备名/moniker 打不开相机, 只能用索引 (`get_cam_list()` 逐索引试探); 8 bit 位深是 DirectShow 交付事实。离线锁定: `tests/ao_shaping/drivers/ccd/test_uvc_camera.py` (假 cv2, 不接硬件)。

## 包入口

`ccd/__init__.py` 按独立 try/except 导出相机后端 (无别名覆盖):

```python
# MIICamera 与 DahengCamera 为独立导出 (无别名覆盖),
# 各自 try/except 优雅降级 (SDK 不可用时置 None)
MIICamera = None
MIICAMError = None
DahengCamera = None
```

详细接口文档见 [`INTERFACE_DOCS.md`](../INTERFACE_DOCS.md) §相机/CCD 接口。
