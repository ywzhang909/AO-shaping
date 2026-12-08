# GxIAPI / gxipy 双相机方案核验与 Daheng 驱动优化报告

**日期：** 2026-12-07（采集缓冲数的闭环取最新帧定案与矩阵实测补充于 2026-12-08）
**核验对象：** 用户粘贴的 GxIAPI / Galaxy SDK 双相机采集方案
**配套开源项目：** https://github.com/hishallyi/daheng-image
**设备：** 在线大恒 GigE 相机（序列号 FJB24112232，型号 MER2-507-23GM NIR）
**结论：** 粘贴方案中的 C/C++ 直调写法不能直接照搬到本机；其概念性结论（进程级 SDK 生命周期、按序列号开设备、每句柄参数隔离、写前可写性检查）经核验成立，但须映射到本机 `libs/gxipy` 包装层的实际 API。据此完成最小驱动优化并实测通过；开源项目仅吸收设计要点，不照搬其示例代码。

## 摘要

1. **方案核验**：逐条比对粘贴文本与本机 `libs/gxipy` 实际 API，识别出 2 处"概念成立、名称不同"、2 处"本机不成立"、其余成立；"SDK 规定采集缓冲数 3~6"的说法不成立，官方手册只规定合法范围 `[1, 0xffffffff]`。
2. **驱动优化**：落实三项改动——采集缓冲数按闭环取最新帧口径设为 2 帧（`stream_on()` 前设置、开流后回读校验；真机矩阵实测 `NewestOnly` 下 1 帧不可取、2 帧为该模式可取帧的最小值）；枚举特征写入前先查可写性、写入后回读校验；自动曝光阶段 2 循环内 `get_numpy_image` 改用 `skip_first=False`，消除与 `reset_exposure_time` 重复的 1 帧丢弃（每轮迭代省 1 帧）。三项均已离线锁定并在线相机实测通过。
3. **真机证据**：设备枚举、能力探针、缓冲数 × 处理模式矩阵、优化后驱动取流验证全部退出码 0；取流 3 帧、形状 `(972, 1296)`、无丢帧、设备正常释放。
4. **开源项目**：`hishallyi/daheng-image` 为个人示例仓库（无 LICENSE，0 stars / 0 forks，最后更新 2024-07），其"单管理器 + 类级引用计数、按序列号开设备、每句柄配置隔离、异常归一化"等设计要点已吸收或列入后续；其示例代码存在裸异常、身份判断缺陷、无资源清理等问题，不照搬。

## 1. 背景与核验范围

本报告完成三件事：

1. **核验**用户粘贴的 GxIAPI / Galaxy SDK 双相机方案的正确性；
2. **优化**本项目的大恒相机驱动（`libs/gxipy` 为 Python 包装层，仓库内无直接 `GXInitLib` / `GXOpenDevice` / `GXDQBuf` / `GXRegisterCaptureCallback` 直调）；
3. **同步分析**开源项目 `hishallyi/daheng-image`，吸收可用优点并更新本文档。

**核验口径：**

- 本机驱动经 `libs/gxipy`（`gxiapi.py` / `gxidef.py` / `gxwrapper.py`）访问 SDK，粘贴文本中的 C/C++ 直调名称需逐条映射到该包装层；
- 当前在线仅枚举到 **1 台**大恒相机，双相机硬件同步类改动（主从触发、共享时钟等）只做**通用正确性**核验，不在本机实测；
- 一切结论以本机 SDK 源码与在线设备真实回读为准，不照搬粘贴文本的措辞。

## 2. 粘贴方案逐条核验

| 方案条目 | 判定 | 本机依据 |
|---|---|---|
| 进程级单例 DeviceManager，统一管理 SDK 生命周期 | **概念成立，本机非严格单例** | 本机 `gxipy.DeviceManager` 并非严格单例；类级引用计数机制由 `gx_init_lib()` / `gx_close_lib()` 承担。本项目驱动按实例惰性缓存管理器，与"进程级生命周期管理"的目的等价 |
| 按序列号（SN）打开设备 | **成立** | 本机提供 `open_device_by_sn(sn, access_mode)`；驱动当前以 `cam_id` 仅作枚举列表索引，最终按枚举到的 SN 开设备；SN 未命中时重枚举重试 |
| 每句柄（per-device）参数隔离 | **成立** | 设备句柄上的 GenICam 特征对象按句柄隔离；本项目每次打开创建新的设备对象，配置写入该句柄，互不串扰 |
| 节点可写性检查（GXGetNodeAccessMode） | **名称不成立，思想成立** | 本机无 `GXGetNodeAccessMode`；本机等价能力为 `Feature.is_implemented()` / `is_readable()` / `is_writable()`。驱动已在枚举写入前检查可写性（见 §5） |
| 回调采集 + DQBuf / QBuf 手动队列 | **部分成立** | `register_capture_callback()` 存在且可用；但 `gx_dequeue_buf` / `gx_queue_buf` 在本机仅为条件包装、位于注释块中，**不是可调用 API**，当前采集链走 `get_image()`，不自管队列 |
| SDK 规定采集缓冲数 3~6 | **不成立** | 官方手册只规定 `set_acquisition_buffer_number(buf_num)` 的合法范围为 `[1, 0xffffffff]`，未规定 3~6。本项目按闭环取最新帧口径取 2 帧（真机矩阵实测，见 §4.3、§5） |
| 硬件触发 Line1 | **本机不成立** | 真机 `TriggerSource` 仅支持 `Software / Line0 / Line2 / Line3`，无 `Line1`。驱动常量中保留 `line1` 登记值，写入后靠回读校验失败报错，不静默接受 |
| `GxAccessMode.EXCLUSIVE` 独占打开 | **通用正确，本机未采用** | 本机 SDK 存在该枚举；本项目保持默认 `CONTROL`，理由见 §7 |
| Halcon 集成做图像处理 | **不适用当前采集链** | 本项目图像处理走 Python / numpy；Halcon 只能作为外部方案提及，不写进驱动能力 |

**关键结论：** 粘贴方案里真正需要警惕的是两类——"按 C/C++ 直调名描述的 API"（在本机需映射，不能照搬）、"把工程折中值写成 SDK 规定"（缓冲数 3~6 即属此类）。其余概念性结论均成立。

## 3. 本机 gxipy API 映射

| 粘贴/常见说法 | 本机实际 API | 位置（`libs/gxipy`） |
|---|---|---|
| `GXInitLib` / `GXCloseLib` | `DeviceManager` 类级引用计数 `gx_init_lib()` / `gx_close_lib()` | `gxiapi.py` |
| 单例 `DeviceManager` | `gxipy.DeviceManager()`（非严格单例，驱动按实例惰性缓存） | `gxiapi.py` |
| `GXOpenDevice`（按 SN） | `open_device_by_sn(sn, access_mode=GxAccessMode.CONTROL)` | `gxiapi.py`（约 229 行） |
| `GXOpenDevice`（按序号） | `open_device_by_index(index)`（1-based） | `gxiapi.py`（约 158 行） |
| `GXGetNodeAccessMode` | **无此接口**；用 `Feature.is_implemented()` / `is_readable()` / `is_writable()` | `gxiapi.py` |
| 采集回调 | `register_capture_callback()` / `register_device_offline_callback()`（注释称 GigE 支持） | `gxiapi.py`（约 1320 行） |
| `GXDQBuf` / `GXQBuf` | 仅条件包装，位于注释块，**非可调用 API**，当前采集链不用 | `gxwrapper.py`（约 1647 / 1673 行） |
| 手动图像缓冲队列 | 采集走 `get_image()`；SDK 缓冲先经深拷贝进入 Python 内存，再以零拷贝视图返回 numpy 数组，**不是端到端零拷贝** | `gxiapi.py` `RawImage` / `get_numpy_array()` |

**图像内存语义（须如实表述）：** SDK 缓冲先经 `string_at()` 深拷贝为 Python `bytes`，`get_numpy_array()` 只是对已拷贝字节的零拷贝视图。宣传"端到端零拷贝"不成立。

## 4. 真机证据（2026-12-07，相机 FJB24112232）

**设备占用报告（硬件纪律）：** 本轮仅占用大恒 GigE 相机 `FJB24112232`，做了设备枚举、只读特征查询、短时取流和优化后驱动的取流验证；未使用 SLM、未使用激光；每次探针均以正常关闭释放设备（`close_device()` / `cam.close()`），最终确认已释放，未并行启动第二个占用该相机的进程。

### 4.1 设备枚举

- 命令：`gx.DeviceManager().update_device_list()`（临时枚举探针）
- 退出码：`0`
- 关键输出：

```
device_count: 1
0 {'index': 1, 'vendor_name': 'Daheng Imaging', 'model_name': 'MER2-507-23GM NIR',
   'sn': 'FJB24112232', 'device_class': 2, 'mac': '00-21-49-06-B3-09',
   'ip': '169.254.220.100', 'nic_description': 'Realtek PCIe GbE Family Controller'}
```

### 4.2 能力探针

- 退出码：`0`
- 关键输出：

```
count: 1
implemented_features: 124
FEATURE TriggerSource readable= True writable= True value= (0, 'Software')
    range= {'Software': 0, 'Line0': 1, 'Line2': 3, 'Line3': 4}
```

结论：本机 `TriggerSource` 无 `Line1`；GigE 相机支持 binning；`StreamBufferHandlingMode` 位于数据流对象（`dev.data_stream[0]`），枚举值 `OldestFirst=1` / `OldestFirstOverwrite=2` / `NewestOnly=3`，当前驱动设为 `NewestOnly`。

### 4.3 缓冲数 × 处理模式矩阵（2026-12-08 闭环取最新帧定案）

**背景：** 本项目 CCD 多用于闭环，取最新帧优先——队列里不应滞留旧帧。为此在在线相机上对
缓冲数 × `StreamBufferHandlingMode` 各组合做矩阵实测：每种组合 `stream_on()` 后连续 3 次
`get_image(timeout=3000)`，记录每帧返回结果与流计数器。

- 命令：`daheng_buffer_matrix_probe.py`（临时探针，逐组合 open/stream/取流/关闭）
- 退出码：`0`；每个组合均正常关闭设备
- 关键输出（缓冲数 × 模式 → 3 次取流结果）：

| 缓冲数 | 处理模式 | 3 次取流 | delivered / lost |
|---|---|---|---|
| 1 | NewestOnly | **3/3 返回 None（超时）** | 3 / 0 |
| 1 | OldestFirst | 3/3 返回帧 | 3 / 0 |
| **2** | **NewestOnly** | **3/3 返回帧** | **3 / 0** |
| 2 | OldestFirst | 3/3 返回帧 | 3 / 0 |
| 3 | NewestOnly | 3/3 返回帧 | 3 / 0 |
| 4 | NewestOnly（对照） | 3/3 返回帧 | 3 / 0 |

**关键发现：** `NewestOnly` 模式下 **1 帧不可用**——帧照常完成（`StreamDeliveredFrameCount`
递增），但 `get_image()` 永远返回 None（3/3 超时）；**2 帧是该模式下真机实测可取帧的最小值**。
帧形状均为 `(972, 1296)`、uint8。

**定案：** 闭环取最新帧 = `set_acquisition_buffer_number(2)` + `StreamBufferHandlingMode=NewestOnly`。
`NewestOnly` 在缓冲队列满时丢弃最旧帧、只保留最新帧，2 帧使队列最多滞留一帧，
`get_image()` 拿到的是最新可用帧而非滞留旧帧。`set_acquisition_buffer_number` 在
`stream_on()` 前设置，开流后回读才反映真值（设 2 后 `StreamAnnouncedBufferCount` 开流后回读为 2）。

### 4.4 优化后驱动取流验证（闭环口径）

- 命令：`daheng_driver_buffer_verify.py`（驱动类常量已按 §4.3 定案改为 2）
- 退出码：`0`
- 关键输出：

```
class_buffer_count=2
sn=FJB24112232
device_class=GEVDevice
exposure_ms_readback=2.0
bit_depth_readback=8
announced_after_open=2
buffer_handling_mode=(3, 'NewestOnly')
frames=3
shapes=[(972, 1296), (972, 1296), (972, 1296)]
dtypes=['uint8', 'uint8', 'uint8']
lost_before=0
lost_after=0
frame_ok=True
closed=True
```

结论：优化后的驱动在在线相机上完成开流、取流、关闭全流程，缓冲数回读正确、取流 3 帧全部
成功、无丢帧、设备正常释放。

### 4.5 自动曝光效率优化真机验证（2026-12-08，相机 FJB24112232）

**设备占用报告（硬件纪律）：** 本轮占用大恒 GigE 相机 `FJB24112232`，运行
`scripts/ccd/daheng_auto_exposure_optimize_verify.py`，完成开流、改曝光取帧、auto_exposure
全流程、关闭释放；未使用 SLM、未使用激光；脚本以 `cam.close()` 正常释放设备，未并行启动
第二个占用该相机的进程。

- 命令：

```
cd D:\Projects\TIFO\AO-shaping
& .\.venv\Scripts\python.exe scripts/ccd\daheng_auto_exposure_optimize_verify.py
Write-Output ("EXIT_CODE=" + $LASTEXITCODE)
```

- 退出码：`0`
- 关键输出：

```
在线相机: 1 台
  SN=FJB24112232
[OK] 相机已打开 SN=FJB24112232

── 验证 1: reset_exposure_time 后 skip_first=False 返回有效帧 ──
  曝光=2.0ms  取帧(skip_first=False)  峰值=1.0
  [OK]   曝光=2.0ms skip_first=False: 有效帧, shape=(972, 1296), dtype=uint8
  曝光=20.0ms 取帧(skip_first=False) 峰值=1.0
  [OK]   曝光=20.0ms skip_first=False: 有效帧, shape=(972, 1296), dtype=uint8
  [PASS] skip_first=False 在改曝光后返回有效帧 (无 None、无卡死)
  [INFO] 峰值差异不明显 (1.0 → 1.0), 光学路径可能无光或已饱和;
        「取到新曝光」语义由离线测试锁定

── 验证 2: auto_exposure 运行 + 帧数统计 ──
  耗时: 9.81s
  消耗帧数: 16
  最终曝光: 1000.000ms
  最终峰值: 1.0 (目标 40±5)
  [PASS] 无光环境: 峰值 1.0 (噪声底), auto_exposure 正确推至最大曝光 1000.0ms 后边界退出

── 帧数分析 ──
  n_sample=1, sdk_settle_frames=3 (阶段 1 固定成本)
  优化前阶段 2 每轮帧数: reset(3) + skip_first(1) + 采样(1) = 4+1 = 5
  优化后阶段 2 每轮帧数: reset(3) + 采样(1) = 3+1 = 4
  每轮迭代节省: 1 帧
  本次实测总帧数: 16 (含阶段 1 的 3 帧 + 阶段 2)

[OK] 相机已释放 (SN=FJB24112232)
验证汇总: 2 通过, 0 失败
[PASS] 真机验证全部通过
EXIT_CODE=0
```

结论：`skip_first=False` 在改曝光后返回有效帧（无 None、无卡死），相机正常开流/取帧/释放；
本次光学路径无光（峰值停在读出噪声底 1.0），auto_exposure 正确推至最大曝光 1000 ms 后
按边界判据退出——这是无光环境下的正确行为，非缺陷。「取到新曝光画面」的语义由离线测试
`test_skip_first_false_after_reset_returns_new_exposure`（假相机模拟 SDK 排队）锁定，真机
验证补充了"改曝光后取帧不卡死、不返回空帧"的在线证据。每轮迭代节省 1 帧的量化分析与代码
改动一致。

## 5. 驱动优化（已落地并实测）

本次改动坚持最小原则，只落实被核验为真且有实际收益的三项，全部写后有回读校验、失败即报错并释放设备：

1. **采集缓冲数按闭环取最新帧口径固定为 2 帧，开流前设置、开流后回读校验**。SDK 手册只规定 `[1, 0xffffffff]` 的合法范围，不规定 3~6。本项目 CCD 多用于闭环，取最新帧优先：真机矩阵实测（§4.3）`StreamBufferHandlingMode=NewestOnly` 下 **1 帧不可用**（帧照常完成、`StreamDeliveredFrameCount` 递增，但 `get_image()` 永远返回 None），**2 帧是该模式下可取帧的最小值**；`NewestOnly` 在队列满时丢弃最旧帧只保留最新帧，2 帧使队列最多滞留一帧，`get_image()` 拿到的是最新可用帧。实现为驱动的一个类级常量，在打开设备后的配置阶段（`stream_on()` 之前）写入，开流后回读 `StreamAnnouncedBufferCount`，与请求值不符即报错并释放设备。
2. **枚举特征写入前检查可写性、写入后回读校验**。gxipy 的枚举特征对不可写 / 不支持的值**不抛异常**，只打印噪声后保留旧值（与整型特征越界静默保留同源）。因此所有枚举写入统一走"可写性检查 → 写入（SDK 异常归一化为驱动错误）→ 回读比对"三步，杜绝"写没写进去却当成功"。
3. **自动曝光阶段 2 循环内 `get_numpy_image` 改用 `skip_first=False`（2026-12-08 效率优化）**。`DahengCamera.auto_exposure` 阶段 2 比例迭代每轮调用 `reset_exposure_time(new_exp)` 后紧接着 `get_numpy_image(n_sample, skip_first=True)`。`reset_exposure_time` 在曝光真的改变后已消费 `EXPOSURE_CHANGE_DISCARD_FRAMES`(=3) 帧，把“改曝光后下一帧即新曝光”变成**驱动层不变量**；循环内再传 `skip_first=True` 又丢 1 帧，与该不变量完全重复，是纯浪费（每轮迭代丢 4 帧，其中 1 帧冗余）。改为 `skip_first=False` 后每轮迭代只消费 3+1=4 帧中的 3+0+1=3 帧（reset 3 + 采样 1，无冗余丢弃），典型收敛 3~5 轮省 3~5 帧。**循环前的首次取帧仍保留 `skip_first=True`**：阶段 1 刚从 SDK `ExposureAuto="Once"` 切到手动，`reset_exposure_time` 尚未被调用，流水线里可能还有 SDK 自动模式下的过渡帧，需靠 `skip_first` 兜底。

   关于阶段 1 的 `sdk_settle_frames`（默认 3）评估及不做减少的原因：它是 SDK "Once" 自动曝光收敛的固定成本，仅发生在阶段头，不随每轮迭代累积。缩减 `sdk_settle_frames` 有概率让 stage 1 曝光尚未收敛就切入 stage 2，从而导致 stage 2 的初始曝光出错、纠正步数大增。因而维持安全默认值 3，不建议减少。

以上行为已同步到 `src/ao_shaping/drivers/ccd/AGENTS.md`：保留配置打开的边界明确加入"开流前设置采集缓冲数、开流后回读"的条目，并登记"采集缓冲数必须在开流前设置、生效值须开流后回读"为已知坑。

## 6. 开源项目 hishallyi/daheng-image 分析

**仓库状态：** 个人示例 / 脚本仓库，无 LICENSE，0 stars / 0 forks，创建于 2024-06-18，最后推送 2024-07-03；示例头版本 `1.1.2312.9221`，目标相机 `ME2C-501-23GC-P`（与本机 `MER-131-210U3M NIR` 不同型号）。源码经原始文件复核（`gxipy/DataStream.py`、`gxipy/DeviceManager.py`、`GxAcquireCallback.py`）。

### 6.1 可借鉴（已吸收或列入后续）

| 设计要点 | 本项目落点 |
|---|---|
| 单一 `DeviceManager` + 类级引用计数管理 SDK 生命周期 | 本项目驱动按实例惰性缓存管理器，实现等价目的 |
| `open_device_by_sn()`，SN 未命中时重枚举 | 已采用 |
| 每句柄独立 feature 配置与隔离 | 已采用（每次打开新句柄，配置写入该句柄） |
| 数据流的流健康计数器（送达 / 不完整 / 丢失） | 诊断时按需读取，不作默认行为（见 §7） |
| 每句柄的 feature 装载 / 保存 | 本项目配置经统一配置系统落盘，功能等价，不另建机制 |
| typed exceptions 思想（SDK 异常归一化） | 已部分吸收：枚举写入与触发设置的 SDK 异常统一归一化为驱动错误（见 §5） |
| `register_device_offline_callback()` 掉线回调 | 列为后续增强（见 §7） |
| `GxAccessMode.EXCLUSIVE` | 列为后续可选项（见 §7） |

### 6.2 不照搬（原因）

- **`camera_config_file.txt` 型号专用配置**：与本项目"按型号 + 序列号分层、配置系统统一落盘"的模型不同，直接搬来会引入第二套配置口径；
- **无重连策略、无缓冲数取值理由说明**：示例只做了最小功能演示，缺少本项目需要的可靠性语义；
- **无 HALCON 集成可复用**：本项目图像处理在 Python / numpy 链路，Halcon 非必要依赖；
- **示例代码质量问题**：存在裸 `Exception`、`dev_num is 0` 身份判断缺陷、无 `try/finally` 资源清理、裸 `while True`、界面依赖（Tk / OpenCV）已知问题；
- **`gx_dequeue_buf` / `gx_queue_buf` 仅条件包装且示例未实际使用**，无借鉴价值；
- **无 LICENSE**：直接复制代码有合规风险，只吸收设计思路。

## 7. 吸收结论与未采纳项

| 项目 | 结论 | 说明 |
|---|---|---|
| 采集缓冲数设置 + 开流后回读 | **已吸收** | 见 §5，2 帧闭环口径，真机矩阵与驱动取流实测通过（§4.3、§4.4） |
| 写前可写性检查 + 写后回读 | **已吸收** | 见 §5，真机与离线均验证 |
| `GxAccessMode.EXCLUSIVE` | **不采纳（列后续）** | 本项目存在多进程 / 多会话共享相机的使用形态（界面打开与脚本采集并存），独占模式会拒绝其他进程访问；默认 `CONTROL` 已满足当前需求 |
| 手动队列管理（DQBuf / QBuf、flush 队列） | **不采纳** | 当前采集链走 `get_image()`，缓冲队列由 SDK 内部管理；显式自管队列无收益且增加复杂度 |
| 全量 typed SDK 异常映射 | **部分吸收** | 关键写入路径已把 SDK 异常归一化为驱动错误；全局异常类型重映射列为后续，避免为演示而扩大改动面 |
| 掉线回调（offline callback） | **不吸收（列后续）** | 当前以取流的有界等待兜底：无帧到达时在有限时间内抛出驱动错误，不会无声挂死；掉线回调属增强项，待需要长驻采集时再引入 |
| 流健康计数器（送达 / 不完整 / 丢失） | **不吸收** | 诊断时按需读取即可，不进入默认采集路径 |
| 每句柄 feature 装载 / 保存 | **不采纳** | 与本项目统一配置系统功能等价，不另建机制 |

## 8. 离线与门禁证据

### 8.1 相关离线测试

- 命令：

```
cd D:\Projects\TIFO\AO-shaping
$env:PYTHONPATH="D:\Projects\TIFO\AO-shaping\src;D:\Projects\TIFO\AO-shaping\libs"
& .\.venv\Scripts\python.exe -m pytest --import-mode=importlib -q
  tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py
  tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py
  tests/ao_shaping/drivers/ccd/test_preserve_open.py
Write-Output ("EXIT_CODE=" + $LASTEXITCODE)
```

- 退出码：`0`
- 关键输出：`89 passed in 0.36s`（含自动曝光效率优化新增的 `test_skip_first_false_after_reset_returns_new_exposure`）

### 8.2 静态检查（Ruff）

- 命令：

```
cd D:\Projects\TIFO\AO-shaping
& .\.venv\Scripts\python.exe -m ruff check
  src/ao_shaping/drivers/ccd/daheng/driver.py
  tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py
  tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py
  tests/ao_shaping/drivers/ccd/test_preserve_open.py
Write-Output ("EXIT_CODE=" + $LASTEXITCODE)
```

- 退出码：`0`
- 关键输出：`All checks passed!`

## 9. 参考

- 本机 SDK 包装层：`libs/gxipy/gxiapi.py`、`libs/gxipy/gxidef.py`、`libs/gxipy/gxwrapper.py`
- 官方手册：`docs/daheng/Python接口开发说明书.md`（`set_acquisition_buffer_number(buf_num)` 约 2141–2167 行，合法范围 `[1, 0xffffffff]`）
- 驱动与测试：`src/ao_shaping/drivers/ccd/daheng/driver.py`、`tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py`、`tests/ao_shaping/drivers/ccd/test_camera_bit_depth.py`、`tests/ao_shaping/drivers/ccd/test_preserve_open.py`
- 开源项目：https://github.com/hishallyi/daheng-image ；源码复核：
  https://raw.githubusercontent.com/hishallyi/daheng-image/main/gxipy/DataStream.py 、
  https://raw.githubusercontent.com/hishallyi/daheng-image/main/gxipy/DeviceManager.py 、
  https://raw.githubusercontent.com/hishallyi/daheng-image/main/GxAcquireCallback.py
- 驱动模块说明：`src/ao_shaping/drivers/ccd/AGENTS.md`
