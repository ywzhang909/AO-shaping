# 循环视频检测/轨迹验证与螺丝钉跟踪复测报告（2026-12-16）

## 摘要

本次工作完成三件事：

1. 以另一台设备播放、已对准的C视频（`C_zoom8x_slow50.mp4`）重建逐帧参考真值，用MiiCam重新采集两个循环（32.015s、639分析帧），建立「共享空间变换＋分循环相位」的时空对齐模型，并按相机帧口径统计命中/漏检/误检：loop1命中率0.750（126/168真值相机帧），loop2命中率0.708（121/171），两个循环误检均为0。
2. 修复权威AVI离线评估的口径漂移：各变体此前从实时默认配置派生（thr=0.30），与权威实现thr=0.20不一致，造成检测层不一致帧256。显式钉住权威检测参数后重跑，判定PASS，权威对照271 TP/0 FP/0 FN，与历史基线一致，无回退。
3. icspring螺丝钉抖动实测**未达成**：相机在线且可成帧（DSHOW index=1，640×480，实测14.99fps），但本次采集时段画面内螺丝钉与亮杆完全不可见（连续600帧灰度max≤21），模板匹配给出的幅度/频率数值系锁定背景噪声的伪结果，已作废并单独标注。该项需恢复照明/目标就位后复测。

USB FHD Webcam静态空场负例沿用既有300s证据：8960帧读取、0检出、0确认、0误报，句柄正常释放。

## 1. 目的与范围

- 验证当前检测/跟踪链路对「另一设备播放的循环蚊虫视频」的检出与轨迹能力，给出逐帧命中/漏检/误检与覆盖度量化结果。
- 确认实时检测参数调整（thr 0.20→0.30）不回退权威AVI离线指标，并保持静态空场0误报。
- 验证icspring相机对螺丝钉（已加抖动模拟运动）的实际跟踪，量测抖动幅度、频率、相邻帧位移。

范围限定：只操作MiiCam、USB FHD Webcam、icspring三台相机且严格串行；不触碰SLM、激光器与大恒相机；不提交代码，不修改无关车道文件。

## 2. 基准与判定口径

### 2.1 参考真值（C视频）

- 视频：`C:\Users\zhangh\Videos\mosquito_sample_20261214\C_zoom8x_slow50.mp4`，420帧、30fps、1280×1040，循环周期14.0s。
- 真值提取：中值背景残差＋gamma 0.55＋双门（diff_raw≥4.0且enhanced≥0.30），min_area=8、max_dim=200；以30px网格、≥50帧识别静态亮簇bin `(510,180)`（n=118，平均中心(523.32,203.75)，平均面积10669.7，平均score 0.7238）并剔除；剩余连通域取score≥0.9且area≥50的最大者作为真值。
- 结果：420帧中273帧有真值，覆盖视频帧70–353，轨迹端点(320.62,911.66)→(908.94,319.0)。
- 产物：`hw_out/reference_groundtruth_20261216/reference_groundtruth.json`、`reference_contact_sheet.jpg`。
- A/B/C三段视频比对结论：A（840帧/60fps）与B（420帧/30fps）内容近似且灰度均值约3.45，C（420帧/30fps，均值约3.76）是唯一含移动亮核的正例，故只以C为真值基准。

### 2.2 命中分类

| 类别 | 定义 | 是否计为有效命中 |
| --- | --- | --- |
| A | 非边缘、面积≥300的亮核 | 是 |
| B | 贴边/裁切、面积≥100 | 是 |
| C | 面积<300的小斑 | 否（保守，不计入覆盖本体） |

### 2.3 帧口径

- 相机帧口径为主判定口径：只在两个循环的真值时间窗内按MiiCam实际相机帧判定，避免30fps视频帧与约20fps相机帧混算造成假漏检。
- 视频帧口径为辅：按视频帧号覆盖统计，用于定位漏检帧号。
- 循环边界按视频420帧取模。

### 2.4 权威AVI口径

权威窗口[716536,716852)共316帧/60fps，权威结果4轨迹/271观测，观测级对照键为（绝对帧，round(cx,4)，round(cy,4)）。离线对照必须显式钉住权威检测参数thr=0.20、noise_floor_k=0.0、noise_area_k=0.0；实时GUI默认thr=0.30不参与该历史对照。

## 3. 设备占用与释放记录

| 时间 | 设备 | 索引/后端 | 动作 | 占用时长 | 释放 |
| --- | --- | --- | --- | --- | --- |
| 09:40–09:41 | MiiCam IUA4100KPA（VID_0547&PID_13F6 #5&10359e47&0&20） | `usb:miicam:0` | 曝光5.0ms，32.015s循环采集，639分析帧 | 约35s | handle_released=true |
| 09:53–09:55 | icspring camera（VID_0547&PID_13F7） | DSHOW index 0/1 | 短探测各读1帧，保存index 1原图 | 秒级 | released=true |
| 10:07–10:09 | icspring camera | `usb:1`（DSHOW index 1） | 60s检测/跟踪链路＋录像 | 60s | handle_released=true |
| 10:33–10:34 | icspring camera | DSHOW index 1 | 600帧抖动采集 | 48.640s | handle_released=true |
| 10:38–10:44 | icspring camera | DSHOW index 1 | 曝光/增益/亮度/分辨率短探测各一次 | 秒级 | released=true |
| 2026-12-15 | USB FHD Webcam（VID_0408&PID_50D1 #6&4826c9b&0&0000） | `usb:0`，1920×1080 YUY2 | 300s静态空场负例，曝光回读31.25ms | 300.032s | handle_released=true |

每次采集前后均做进程检查，未发现`hw_icspring`/`hw_miicam`/`hw_fhd`/`mosquito_tracker`相关残留python进程。icspring的MSMF后端不可打开，DSHOW可用；PnP中两项`USB3.0 Camera VID_0547&PID_13F7`状态Unknown，`Camera DFU Device VID_0408&PID_50D1&MI_02`状态OK。

## 4. MiiCam采集与时空对齐

### 4.1 采集

- 输出：`hw_out/miicam_loopval_otherdev_20261216/`（`summary.json`、`frame_records.json`、`frames/`全尺寸帧、`detections_contact.jpg`）。
- 参数：thr=0.30、noise_floor_k=6.0、noise_area_k=6.0、seed_gate_px=12、gate_px=12、max_misses=8、bg_frames=20；曝光回读5.0ms；背景尺寸1520×2688，背景噪声σ=2.256。
- 结果：639分析帧/32.015s（约19.99fps），检出帧248、确认帧100、观测100、检测框总数249（单帧最多2个）、门控拒绝50、静止拒绝0、空读0、无效帧0。

### 4.2 对齐模型与校验

模型：`camera_xy = diag(sx, sy) @ video_xy + (tx, ty)`；时间`tau = t_cam − phase_run (mod 14s)`。即固定实时速率1.0＋共享空间变换＋分循环相位，不采用逐循环独立仿射。

| 量 | 数值 |
| --- | --- |
| sx / sy | 1.544169 / −1.652151（y翻转，符合相机-屏幕镜像几何） |
| tx / ty | 600.037 / 1521.071 |
| loop1相位 / loop2相位 | 6.0077s / 19.9388s |
| 全数据残差p50 / p95 | 15.40px / 36.48px（n=249） |
| 留出loop1→loop2 | p50=19.20px，p95=36.24px（n=122） |
| 留出loop2→loop1 | p50=19.98px，p95=41.64px（n=127） |

留出残差与全拟合残差同量级，说明变换未过拟合；但两个循环同一循环位置存在约+5～+74px漂移，且真值轨迹非线性，因此残差不能解释为检测框定位误差，只能作为对齐不确定度。

### 4.3 逐帧统计

相机帧口径：

| 循环 | 相机帧数 | 命中 | 漏检 | 误检 | 真阴性 | 命中率（真值相机帧） |
| --- | --- | --- | --- | --- | --- | --- |
| loop1 | 175 | 126 | 42 | 0 | 7 | 0.750 |
| loop2 | 179 | 121 | 50 | 0 | 8 | 0.708 |

视频帧口径：真值帧273、命中188、漏检86、误检0。同一视频帧在两个循环中可能一次命中一次漏检，故命中＋漏检可略大于真值帧数。视频帧号覆盖分别为126/273与121/273。

覆盖度（命中帧）：IoU中位0.1315、p10=0.0497；中心距中位17.5px、p90=34.26px。类别计数A=218、B=12、C=19。IoU偏低主要因为真值框为视频侧亮核连通域经尺度映射后的包络，而检测框按相机侧亮核尺寸扩张，两者定义不同；中心距量级与对齐残差一致。

漏检帧号（视频帧号）：
- loop1：101,102,104,105,134,136,138,141,143,175,176,178,264,265,267,268,281,296,303,305,311,313,314,316,317,319,321,322,325,326,328,329,330,332,333,335,336,342,343,344,350,352。
- loop2：71,72,74,105,107,108,110,134,136,139,141,142,144,146,147,155,178,180,181,259,261,264,267,278,294,300,301,303,309,311,312,313,316,317,319,320,322,324,326,327,329,330,331,333,334,335,336,342,343,344,350,352,353。

漏检集中在两段：目标进入/离开真值窗附近的低对比区（70–110、259–353），与目标贴近亮背景或移出视场有关；两循环漏检帧号高度重合，属可复现的检出能力边界而非随机丢帧。

静态亮簇灵敏度：排除的静态亮簇bin映射到相机坐标(1408.13,1184.45)，其250px邻域内检测数为0；即使把该亮簇纳入真值，误检结论不变（仍为0）。

### 4.4 截图与叠加图

- 对齐叠加：`hw_out/miicam_alignment_20261216/overlay_cam_*.jpg`、`overlay_video_vf*.jpg`、`overlay_contact.jpg`。
- 代表帧对比：`representative_compare.jpg`、`representative_detection_crop.jpg`（代表帧规则：先按当帧确认数最多、再按检测数最多；无命中轮取中位帧）。
- 真值接触表：`hw_out/reference_groundtruth_20261216/reference_contact_sheet.jpg`。
- 采集检测接触表：`hw_out/miicam_loopval_otherdev_20261216/detections_contact.jpg`。

## 5. 参数调整与依据

- 实时检测`DetectionConfig.thr`由0.20调整为0.30：USB静态空场误检score上限0.2744，MiiCam确认命中score下限0.327（短采）/0.521（长采），0.30落在两侧间隔内。
- noise_floor_k=6.0、noise_area_k=6.0沿用30ms噪声标定；MiiCam 5ms背景下σ=2.256，尚未重新推导5ms噪声门，列为遗留项。
- 静止拒绝与速度门控保持现状：icspring既有证据表明静止亮物体会被检出并跟踪，未被静止拒绝抑制，该结论如实保留。
- 本次未再改动GUI「06 检测参数」与`worker.py`；若后续调整噪声门，须同步这两处并补正例/静态负例单测。

## 6. 权威AVI离线前后对比

| 项 | 修复前（thr=0.30派生） | 修复后（钉住权威口径） |
| --- | --- | --- |
| 检测层不一致帧 | 256 | 0 |
| 背景一致 | True | True |
| 权威对照TP/FP/FN | 口径不可比（FAIL） | 271 / 0 / 0 |
| 判定 | FAIL | PASS（退出码0） |
| 权威轨迹/观测 | 4 / 271 | 4 / 271 |

修复方式：`offline_algorithm_eval_20261215.py`新增`authoritative_cfg`，显式固定thr=0.20、noise_floor_k=0.0、noise_area_k=0.0，baseline/current/tuned及其派生变体全部由它构造，并在JSON中写入`authoritative_detection_params`。修复前结果保留于`offline_algorithm_eval_20261215_thr030_fail.json`，修复后结果见`offline_algorithm_eval_20261215.json`。

门控变体对照（钉住口径后）：`baseline_no_gate`、`gate_tuned_0_4`、`gate_tuned_unknown_fps`、`static_default_0_4`、`static_unknown_fps`均为271 TP/0 FP/0 FN；`gate_current_0p5_40`为37 TP/234 FN，`gate_tuned_0_2`为259 TP/12 FN，`static_aggressive_0_4`为255 TP/16 FN，说明过激门控/静止策略会伤害权威正例，不应推广。

## 7. icspring螺丝钉：链路证据与抖动实测阻塞

### 7.1 目标定位（09:54，目标可见）

- 原图：`hw_out/icspring_screw_20261216/original_idx1.png`（640×480，均值66.24，max 255）；放大裁剪`screw_crop_zoom.png`。
- 钉头ROI `[515,225,565,285]`，中心约(540,255)；p99.5亮簇bbox `[507,232,639,322]`，即暗棕背景上的圆形螺钉头（暗核、亮边缘）连接右侧亮白细杆。

### 7.2 既有链路运行数据（10:07，60s）

`hw_out/icspring_screw_20261216/chain_icspring_screw_60s_20261216/summary.json`记录：frames_processed=484、detected_frames=687、confirmed_frames=685、observations=4464、confirmed_targets=221、gate_rejections=5、static_rejections=85、static_track_ends=85、sidecar_rows_total=6892、handle_released=true。其中detected/confirmed帧字段来自sidecar累计口径，与frames_processed不同源，只作链路活性证据，不作命中率。90s链路产生26段录像，句柄释放正常。观测叠加/热力图见`screw_detection_overlay.png`、`screw_detection_heatmap.png`、`screw_analysis_20261216.json`。

结论保持：该静止亮物体在当前参数下会被反复检出并建立轨迹，静止拒绝/速度门控未将其抑制。

### 7.3 抖动实测：阻塞

- 10:33采集600帧/39.966s（14.9876fps），分辨率640×480，曝光属性原始值−5.0（按log2解读31.25ms），亮度属性0.0，整段灰度均值11.6–12.0、max 18–21，画面内无螺丝钉与亮杆。
- 恢复尝试：增益16/64/128/255（回读始终16，均值5.45/max 9，无效）；亮度64/128/255（均值70.29、max 73，仅整体直流偏置，无结构）；曝光−4/−2/−1/0（max 73–75，无目标）；1280×720（均值7.22、max 12）。每次探测均released=true。
- 因此`jitter_20261216_103347/`内的`jitter_info.json`、`jitter_frames.csv`及叠加帧为**无效伪结果**（模板匹配锁定背景噪声，radial_std≈7.95px、主频4.90/5.77Hz均无物理意义），不得引用为抖动幅度/频率。阻塞记录：`jitter_20261216_103347/jitter_probe_blocked_20261216.json`。
- 结论：本次未能量测抖动幅度、主频、相邻帧位移，也未能核对检测框对抖动螺丝钉的连续覆盖；需先恢复照明或将螺钉移入icspring视场并在预览中确认可见。

## 8. 静态负例

USB FHD Webcam静态空场300.032s：读取8960帧、分析8935帧，检出帧0、确认帧0、目标帧0、观测0、误检裁剪0；背景20帧，p1/p50/p99=3/3/4，噪声σ=0.313；帧差均值0.0048；曝光回读31.25ms；handle_released=true。证据：`hw_out/usb_static_threshold030_20261215/static_summary.json`。

## 9. 测试与静态检查

- `uv run ruff check src/ao_shaping/gui/mosquito_tracker tests/ao_shaping/gui/mosquito_tracker`：No issues found，RUFF_EXIT=0。
- `$env:AO_ALLOW_HOST_PYTEST='1'; uv run pytest tests/ao_shaping/gui/mosquito_tracker -q --import-mode=importlib`：135 passed in 19.88s，PYTEST_EXIT=0。
- 权威AVI离线：`uv run python -u tests\ao_shaping\gui\mosquito_tracker\offline_algorithm_eval_20261215.py`，[VERDICT] PASS，AVI_EXIT=0。

## 10. 遗留问题

1. icspring螺丝钉抖动实测阻塞，需目标可见后重跑抖动采集与链路复测。
2. MiiCam两循环间存在最高约74px的循环内漂移，当前单变换＋分相位模型不能吸收；如需更高覆盖判定精度，应引入分段/局部空间校正并保留留出校验。
3. MiiCam 5ms曝光的噪声门未重新标定，noise_floor_k/noise_area_k仍沿用30ms口径。
4. 漏检集中在目标进出真值窗与低对比段，需结合曝光与目标尺寸做专项优化；本次未为此改参数。
5. 检测框与真值框定义不同导致IoU中位仅0.1315，后续如需以IoU为指标，应先统一两侧框的构造口径。

## 11. 复现命令

```powershell
# 参考真值
uv run python -u tests\ao_shaping\gui\mosquito_tracker\hw_reference_groundtruth_20261216.py
# MiiCam 循环采集（另一设备播放 C 视频并对准后执行）
uv run python -u tests\ao_shaping\gui\mosquito_tracker\hw_miicam_loop_validation_20261216.py --seconds 32 --exposure-ms 5.0 --thr 0.30 --output miicam_loopval_otherdev_20261216
# 对齐与逐帧统计
uv run python -u tests\ao_shaping\gui\mosquito_tracker\analyze_miicam_alignment_20261216.py
# 权威 AVI 离线对照
uv run python -u tests\ao_shaping\gui\mosquito_tracker\offline_algorithm_eval_20261215.py
# icspring 抖动采集（目标可见后）
uv run python -u tests\ao_shaping\gui\mosquito_tracker\hw_icspring_screw_jitter_20261216.py
# icspring 链路
uv run python -u tests\ao_shaping\gui\mosquito_tracker\hw_icspring_chain_check.py
# USB 静态负例
uv run python -u tests\ao_shaping\gui\mosquito_tracker\hw_usb_static_20261215.py
# 静态检查与测试
uv run ruff check src/ao_shaping/gui/mosquito_tracker tests/ao_shaping/gui/mosquito_tracker
$env:AO_ALLOW_HOST_PYTEST='1'; uv run pytest tests/ao_shaping/gui/mosquito_tracker -q --import-mode=importlib
```
