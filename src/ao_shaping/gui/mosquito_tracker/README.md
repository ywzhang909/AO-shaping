# 蚊虫识别监视界面

独立 PySide6 界面，复用 `dual_spot_fsm` 的视觉风格，但**不接管、不修改**快反闭环的状态机。
它从相机取帧，运行冻结背景差分 + 双帧确认跟踪，只把**已确认的真实观测**显示为目标；
没有检出时右侧读数清空，绝不把预测点冒充检出。

## 启动

在仓库根目录（需 `.venv` 中的 PySide6）：

```powershell
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker
```

默认**不连接任何相机**，只显示占位界面。选择相机类型、填写索引或 RTSP 地址后点「连接」
才会打开设备。也可用环境变量在启动时直接连接：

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

`MOSQUITO_TRACKER_SOURCE` 可选 `daheng` / `usb` / `rtsp` / `miicam`；
`MOSQUITO_TRACKER_BG_FRAMES` 可设置冻结背景预卷帧数（默认 360，界面里下限 20）。
相机后端统一经 `ao_shaping.drivers.ccd.common.create_camera` 构造：大恒与 MiiCam
优先「保留设备现有配置」打开（不改曝光/ROI），UVC 用索引寻址，RTSP 用 FFmpeg 后端。

> 打开物理相机前请按 `docs/dev/hardware_discipline.md` 在回复中明确报告设备占用与释放；
> 本界面不触碰 SLM 与激光。

## 界面读数

右侧「目标」卡片：

| 读数 | 含义 |
|------|------|
| 中心 (cx, cy) | 图像几何中心，`cx=(W-1)/2`、`cy=(H-1)/2`，单位 px |
| 目标 #id (x, y) | 距中心最近的**已确认**轨迹在本帧的观测位置，单位 px |
| Δx / Δy | `目标 − 中心`，单位 px；图像 y 轴向下为正 |

多个目标按到中心的欧氏距离取最近一个；无确认目标、曝光突变帧、推理异常帧都显示 `--`，
不显示任何插值/预测位置。左侧观察井叠加十字丝与目标框，不同状态有颜色区分。

连接后先采集预卷帧建立**冻结中值背景**，期间「重建背景」可用；场景变化后可点该按钮重采。
帧尺寸或曝光变化超过 5% 时工作线程会自动重建背景；曝光突变帧被判无效但不会污染旧背景。

## 入画触发录像

在右侧启用录像后，只有连续两帧确认的真实目标能够触发。默认保存触发前 1.5 s 与触发后 3 s，可在界面调整。同一轨迹在一次检测会话中只触发一次；断开、重建背景、尺寸或曝光变化会结束旧会话。预卷不足时保存当前已有帧，建背景期间也保留预卷。

默认片段位于工作目录的 `artifacts/mosquito_clips/`，每条片段包含 MP4、CSV 观测事件与 JSON 元数据。视频叠加当前帧确认框、轨迹编号、图像中心和目标 Δ；回溯补发的 seed 保留真实绝对帧号写入 sidecar，不画到确认发生的当前帧。编码和落盘在独立后台线程执行，队列压力、编码错误与最近文件路径可从状态中查看。关闭录像或断开会收尾未完成片段。

优先使用 PATH 中的 ffmpeg，缺少时回退 OpenCV VideoWriter；编码器不可用时明确显示错误。真实 AVI 回放验证脚本及证据位于 `tests/ao_shaping/gui/mosquito_tracker/`。

## 仿真 CCD（本地视频循环）

相机类型里选「仿真 CCD / 本地视频 / sim」，目标输入框变为**本地视频文件路径**（可点「浏览…」），
点「连接」后按帧序**循环播放**：读到末尾自动回到第一帧，逐帧推进，不结束、不重复同一帧。

「仿真亮度增益」是整幅亮度倍率（0.05–100×，默认 1.00×），等价于仿真曝光
`增益 × 20 ms`；运行中改增益会投递给采集线程，下一帧即生效。

- `>1` 变亮，超过满量程自然**过曝**（clip 到 255）；`<1` 整体变暗；`1.0` 与视频原样一致。
- 增益变化 >5% 会像真实相机曝光变化一样自动重建冻结背景（一次调整只重建一次）。

```powershell
$env:MOSQUITO_TRACKER_SOURCE='sim'
$env:MOSQUITO_TRACKER_TARGET='D:/videos/scene.avi'
$env:MOSQUITO_TRACKER_SIM_GAIN='2.0'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker
```

## 离屏自检

不需要相机时可用假来源跑固定帧数后自动退出（需设置来源，且建议缩小背景帧数）：

```powershell
$env:QT_QPA_PLATFORM='offscreen'
$env:MOSQUITO_TRACKER_SOURCE='usb'
$env:MOSQUITO_TRACKER_TARGET='0'
$env:MOSQUITO_TRACKER_BG_FRAMES='20'
.\.venv\Scripts\python.exe -m ao_shaping.gui.mosquito_tracker --frames 30
```

该命令仍会打开索引 0 的真实相机，仅在无相机环境下应改用下面的离屏测试。

## 离线测试

根 `conftest.py` 已在 pytest 运行期自动跳过 cuBLAS 预载钉住（`AO_SKIP_CUBLAS_PRELOAD`），
所以不再需要 `--confcutdir`；直接跑本目录即可：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib
```

覆盖：检测器（阈值/连通域/双帧确认/最近邻/曝光保护）、工作线程生命周期（假相机
open/read/close、失败释放、generation 失效、曝光与帧尺寸变化重建背景）、离屏 GUI 冒烟
（读数、无检出清空、过期帧过滤、连接表单校验、关闭释放）。**不运行全量 pytest。**
