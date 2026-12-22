# 蚊虫识别监视界面

[普通用户手册](../../../../docs/GUI/mosquito_tracker/mosquito_tracker_user_manual.md)

独立PySide6界面，复用`dual_spot_fsm`的视觉风格，但**不接管、不修改**快反闭环的状态机。
它从相机取帧，运行冻结背景差分 + 双帧确认跟踪，只把**已确认的真实观测**显示为目标；
没有检出时右侧读数清空，绝不把预测点冒充检出。

## 启动

在仓库根目录（需`.venv`中的PySide6）：

```powershell
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker
```

默认**不连接任何相机**，只显示占位界面。在右侧「01相机来源」选中设备填入，双击直接打开。也可在「来源索引 / 地址 / 视频路径」输入`daheng:0`、`usb:1`、`miicam:0`、RTSP地址或本地视频路径，再点「连接」。裸整数沿用列表选中类型，未选时默认大恒。刷新时UVC设备可能被短暂试开。也可用环境变量在启动时直接连接：

```powershell
# 大恒 GigE（索引 0）
$env:MOSQUITO_TRACKER_SOURCE='daheng'; $env:MOSQUITO_TRACKER_TARGET='0'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker

# USB / UVC 摄像头（索引 0）
$env:MOSQUITO_TRACKER_SOURCE='usb'; $env:MOSQUITO_TRACKER_TARGET='0'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker

# RTSP 流
$env:MOSQUITO_TRACKER_SOURCE='rtsp'; $env:MOSQUITO_TRACKER_TARGET='rtsp://192.168.0.10/live'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker
```

`MOSQUITO_TRACKER_SOURCE`可选`daheng` / `usb` / `rtsp` / `miicam` / `sim`；
`MOSQUITO_TRACKER_BG_FRAMES`可设置冻结背景预卷帧数（默认360，界面里下限20）。
相机后端统一经`ao_shaping.drivers.ccd.common.create_camera`构造：大恒与MiiCam
优先「保留设备现有配置」打开（不改曝光/ROI），UVC用索引寻址，RTSP用FFmpeg后端。

> 打开物理相机前请按`../../../../docs/dev/hardware_discipline.md`在回复中明确报告设备占用与释放；
> 本界面不触碰SLM与激光。

## 振镜调试

「相机来源」卡片中的「振镜调试」按钮打开独立调试对话框。该功能只发送振镜运动命令，不提供激光开关，也不会在打开对话框时自动连接或运动。

- 串口默认采用115200、8N1；每条命令短开短发，不长期占用串口。
- 支持电压与角度两种模式。X/Y轴分别设置最小、最大软限位；单点设置和扫描共用同一组限位，越界输入会被拒绝。
- 扫描采用限位范围内的蛇形栅格路径，步进与驻留时间可调；「停止扫描」和关闭对话框都会停止后续运动，且不会自动回中。
- 点击「保存并应用」后写入`galvo.json`。默认目录为`~/.config/ao_shaping/mosquito_tracker/`，可用`MOSQUITO_TRACKER_CONFIG_DIR`环境变量覆盖。
- 默认软限位仅为保守的`-1..1`，不代表设备机械安全范围。首次使用前应依据实际振镜与控制器的标定结果收紧限位，并以小步进、低速度验证方向。

## 界面布局与参数生效方式

左侧观察井切换「原始」与「处理后（扣背景+降噪）」，后者显示二值候选掩膜。右侧依次为相机来源、状态、目标、录像、检测、通道加权。

- 「01相机来源」中曝光以ms输入，点「下发」或按回车提交。越界提示量程，实际生效值以设备回读为准。「预卷标定」可选多曝光暗场。「02状态」显示帧率、预卷进度、曝光、通道及检出与确认计数。
- 「05录像」的开关和秒数修改直接提交，录制期间秒数只读。「07通道加权」需点「应用通道权重」，应用后重建背景。灰度来源或自动选择无增益时保留原灰度。
- 「06检测」保留灵敏度、最小目标面积（默认2像素）、只读确认帧数（连续2帧）、动态建立背景、增强画面对比度、整组参数预设和高级参数入口。整组预设先载入控件，灵敏度只覆盖下表四项。「自定义」不写值。点击「应用检测参数」统一提交，保留已有背景。

| 灵敏度 | `thr` | `raw_floor` | `noise_floor_k` | `noise_area_k` |
|---|---:|---:|---:|---:|
| 低（少误报） | 0.45 | 20.0 | 4.0 | 3.0 |
| 标准（默认） | 0.32 | 8.0 | 8.0 | 6.0 |
| 高（多检弱目标） | 0.22 | 4.0 | 1.5 | 0.8 |

「高级参数…」打开「高级检测参数」，分为「检测阈值」「门控与稳帧」「曝光与背景」「增强与显示」。对话框复用主窗口控件。「恢复默认」只重置当前页，「取消」还原打开时的各页快照，「确定」通过`apply_detection_params`提交整组参数，包括侧栏待应用的改动。

### 计算后端、约束开关与算法分支

- 计算后端字段`compute_backend`默认`cpu`，可选`gpu`、`auto`；`auto`检测到CUDA时用GPU，不可用时自动回退CPU。默认`cpu`用于保持历史链路语义与权威AVI逐帧结果一致。
- 七个约束开关字段默认全部开启，关闭后对应约束不参与判定，相关数值调整也不生效：
  - 检测阈值页：`thresholds_enabled`（主阈值`thr`/`raw_floor`/`headroom_min`）、`size_constraints_enabled`（面积与尺寸约束）、`exposure_gain_limits_enabled`（曝光增益上下限）。
  - 门控与稳帧页：`association_gates_enabled`（关联门限组）、`motion_limits_enabled`（位移与速度门限）。
  - 曝光与背景页：`exposure_guard_limits_enabled`（曝光守卫门限）。
  - 增强与显示页：`debug_log_every_enabled`（逐帧诊断打点周期）。
- 已接入高级对话框的既有门控字段：`texture_gate_enabled`（纹理相对残差门控，默认开启，位于「门控与稳帧」页）、`exposure_guard_mean_abs`（曝光诊断均值，仅统计不参与判定，位于「曝光与背景」页）。
- 五个新算法分支可在界面开关或选择，默认保持原路径：`spot_detector_enabled`（光斑复核，默认关闭）、`scene_background_mode`（场景背景，默认`legacy`）、`scene_analysis_enabled`（场景分析，默认关闭）、`association_mode`（关联方式，默认`greedy`）、`foreign_tracker_enabled`（异物轨迹，默认关闭）。修改后需点「确定」生效。

## 界面读数

右侧「目标」卡片：

| 读数 | 含义 |
|------|------|
| 中心 (cx, cy) | 图像几何中心，`cx=(W-1)/2`、`cy=(H-1)/2`，单位px |
| 目标 #id (x, y) | 距中心最近的**已确认**轨迹在本帧的观测位置，单位px |
| Δx / Δy | `目标 − 中心`，单位px；图像y轴向下为正 |

默认按到中心的欧氏距离取最近一个，开启目标锁定后优先沿用同一轨迹；无确认目标、曝光突变帧、推理异常帧都显示`--`，
不显示任何插值/预测位置。左侧观察井叠加十字丝与目标框，不同状态有颜色区分。

连接后先采集预卷帧建立**冻结中值背景**，期间「重建背景」可用；场景变化后可点该按钮重采。
帧尺寸或通道权重变化时自动重建背景。启用曝光跳变恢复后，相邻帧平均亮度跳变超过门限时该帧无效。稳定后的自动重建还要求开启「动态建立背景」（默认关闭）。关闭时可手动重建。

## 入画触发录像

在右侧启用录像后，只有连续两帧确认的真实目标能够触发。默认保存触发前1.5 s与触发后3 s，可在界面调整。同一轨迹在一次检测会话中只触发一次；断开、重建背景、尺寸变化或亮度突变后的重建会结束旧会话。预卷不足时保存当前已有帧，建背景期间也保留预卷。

默认片段位于工作目录的`artifacts/mosquito_clips/`，每条片段包含MP4、CSV观测事件与JSON元数据。视频叠加当前帧确认框、轨迹编号、图像中心和目标Δ；回溯补发的seed保留真实绝对帧号写入sidecar，不画到确认发生的当前帧。编码和落盘在独立后台线程执行，队列压力、编码错误与最近文件路径可从状态中查看。关闭录像或断开会收尾未完成片段。

优先使用PATH中的ffmpeg，缺少时回退OpenCV VideoWriter；编码器不可用时明确显示错误。真实AVI回放验证脚本及证据位于`tests/ao_shaping/gui/mosquito_tracker/`。

## 仿真CCD（本地视频循环）

点击「播放视频…」，或在来源栏填写本地视频路径（可点「浏览…」）后点「连接」，视频按帧序**循环播放**：读到末尾自动回到第一帧，逐帧推进，不结束、不重复同一帧。

「仿真亮度增益」是整幅亮度倍率（0.05–100×，默认1.00×），等价于仿真曝光
`增益 × 20 ms`；运行中改增益会投递给采集线程，下一帧即生效。

- `>1`变亮，超过满量程自然**过曝**（clip到255）；`<1`整体变暗；`1.0`与视频原样一致。
- 增益变化后若相邻帧平均亮度跳变超过阈值（5灰度），默认跳变保护会判该帧无效，开启动态建立背景后可在画面稳定时自动重建；只改曝光读数而亮度未跳变时不重建。

```powershell
$env:MOSQUITO_TRACKER_SOURCE='sim'
$env:MOSQUITO_TRACKER_TARGET='D:/videos/scene.avi'
$env:MOSQUITO_TRACKER_SIM_GAIN='2.0'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker
```

## 离屏自检

准备一段本地视频，将示例路径换成实际路径。离屏模式只隐藏窗口，使用物理来源仍会打开设备。以下示例使用视频运行固定帧数后退出。

```powershell
$env:QT_QPA_PLATFORM='offscreen'
$env:MOSQUITO_TRACKER_SOURCE='sim'
$env:MOSQUITO_TRACKER_TARGET='D:/videos/scene.avi'
$env:MOSQUITO_TRACKER_BG_FRAMES='20'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker --frames 30
```

## 离线测试

根`conftest.py`已在pytest运行期自动跳过cuBLAS预载钉住（`AO_SKIP_CUBLAS_PRELOAD`），
所以不再需要`--confcutdir`；直接跑本目录即可：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib
```

覆盖：检测器（阈值/连通域/双帧确认/最近邻/曝光跳变保护与恢复）、工作线程生命周期（假相机
open/read/close、失败释放、generation失效、曝光读数变化不重建、帧尺寸变化重建）、离屏GUI冒烟
（读数、无检出清空、过期帧过滤、连接表单校验、关闭释放）。**不运行全量pytest。**

### 验收数据（2026-12-20）

- 目录测试`394 passed`，退出码`0`。
- 权威AVI 316帧逐帧等价`255/255/253`；静态UVC负对照`0`误检。
- 1920×1200：CPU均值`30.6803 ms`，`auto`均值`19.6585 ms`。
- 1280×800：CPU均值`15.0176 ms`，`auto`均值`12.7498 ms`。
