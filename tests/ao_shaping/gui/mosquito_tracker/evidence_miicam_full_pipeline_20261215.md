# MiiCam实机蚊虫识别全流程证据（2026-12-15）

## 1. 范围与设备占用

- 只连接MiiCam（`IUA4100KPA · VID_0547&PID_13F6 #5&10359e47&0&20`，GUI target=`0`），未触碰SLM、激光、大恒相机与UVC相机。
- 连接前只读检查进程：未发现占用MiiCam的进程；未终止任何用户进程。
- 三轮全流程结束均`handle_released=True`；复核进程列表未见残留采集进程。
- 曝光回读`30.0ms`，冻结背景`360`帧，世代`generation=1`（没有意外重建背景）。

## 2. 参数调整与依据

首轮原默认参数在MiiCam暗场高噪声画面上产生`160536`条sidecar观测、`9238`个确认目标，识别框全部为1-3px颗粒噪声误检（observer核对）。为此基于实测残差分布加入两项**随背景时间噪声自适应**的门限，均不改写权威AVI窗口的等效判据：

1. `noise_floor_k=6.0`：残差还须大于等于`6 × σ`。背景栈逐像素`mean|frame-median|`取空间明智，再按高斯关系换算σ。MiiCam 30ms实测σ约2.6-2.9灰度，等效残差门限从4升到约17-18；原门限下约656个连通域/帧，6σ后约2.2个/帧。
2. `noise_area_k=6.0`：连通域面积还须大于等于`ceil(6 × σ²)`。MiiCam σ约3时下限约54px，离线落盘帧误检从约2个/帧降到0.15-0.19个/帧，保留面积600-1000px的亮斑；权威AVI背景σ实测为0，两个自适应项自动退化为原`raw_floor=4`、`min_area=1`。

离线权威事件7窗口`[716536,716852)`复核：默认新配置观测`271`，轨迹4，相对权威`tp=271/fp=0/fn=0`，precision与recall均为1.0；`noise_area_k=0/6/16`与`noise_floor_k=0/4/5/6/7/8/10`的所有变体也都保持`271`一致。依据文件：`noise_floor_check_20261215.json`（临时目录）、`evidence_offline_algorithm_eval_20261215.md`。

## 3. 三轮实机量化对比

| 配置 | 处理帧 | 界面fps | sidecar观测 | 确认目标 | 门控拒绝 | 静止拒绝 | 录像片段 | 丢帧 | 状态行矛盾 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原默认 | 404 | 6.89 | 160536 | 9238 | 110 | 2 | 38 | 0 | 0 |
| 加6σ残差门限 | 1017 | 8.06 | 808 | 353 | 19 | 0 | 28 | 0 | 0 |
| 加6σ残差门限+6σ²面积门限 | 1187 | 9.81 | 21 | 21 | 0 | 0 | 14 | 0 | 0 |

最终轮明细：

- 背景准备`360`帧；检测窗口`120s`，按缩略图自相关估计循环周期约`13.75s`，覆盖约`8.7`个循环（满足2-3个循环要求）。
- 发布帧`1187`，其中检出帧`84`，确认目标帧`21`，无效帧`0`；相机读取`1547`次（1187检测+360背景），空读`0`，即无丢帧。
- sidecar文件`14`个、观测行`46`（目标行`22`），录像片段`14`段；`dropped_frames=0`、`dropped_clips=0`、`recorder.error`为空。
- 三轮落盘mp4、sidecar与`clips`列表分别为`38`、`28`、`14`段；原`summary.json`的`recorder_final.clip_count`为`36`、`27`、`13`，因为该快照在录制线程收尾前采集，少计了最后一段已正常写出的片段。证据脚本已改为在`shutdown`后刷新`recorder_final`并保留`recorder_before_shutdown`。
- 速度门控拒绝`0`，持续静止拒绝`0`；`status_det_contradictions=0`，未再出现“状态行det=0但sidecar有观测”的矛盾。
- 右侧面板目标显示命中`12`次；中心与最近目标Δ有实际更新。
- 录像预卷`1.5s`、录后`3.0s`配置生效；片段首帧含目标前历史帧。

## 4. 抽帧核对与画面内容

observer核对最终轮截图：

- `detected_f000413.png`：中央偏右绿色识别框，框内未见清晰亮斑或虫体轮廓，仍为暗场颗粒团。
- `detected_f000833.png`：左上绿色识别框，框内同样为噪声底纹，无亮条、亮斑或飞虫形状。
- `detected_f001314.png`、`detected_f001452.png`：画面主体为暗场颗粒噪声与边缘晕影，可见散焦模糊团/遮挡暗形；没有可肉眼辨认的蚊虫。

结论：检测数量已从“每帧数百个1px噪声框”降到“120s内21个面积90-2756px的大连通域”，但当前MiiCam画面本身没有真实蚊虫，剩余框仍对应噪声团/散焦模糊团，不能视为正确识别到蚊虫。框尺寸分布：最小9×10，中位约55×12，最大52×53。

## 5. 证据路径

- 最终轮目录：`tests/ao_shaping/gui/mosquito_tracker/hw_out/miicam_full_pipeline_20261215_noise_floor_area_v3/`
  - 汇总：`summary.json`
  - 录像：`20261215_203907_t1_f413_001.mp4`等14段
  - sidecar：同名`.csv`共14个
  - 截图：`detected_f000413.png`、`detected_f000833.png`、`detected_f001314.png`、`detected_f001452.png`等
  - 面板截图：`gui_panel_*.png`
- 对照轮：`hw_out/miicam_full_pipeline_20261215/`、`hw_out/miicam_full_pipeline_20261215_noise_floor_v2/`
- 枚举与30ms短开短放：`evidence_miicam_enum_20261215.md`
- 离线权威一致性：`evidence_offline_algorithm_eval_20261215.md`

## 6. 验证命令

```bash
$env:AO_ALLOW_HOST_PYTEST='1'
uv run pytest -q --import-mode=importlib tests/ao_shaping/gui/mosquito_tracker
uv run ruff check src/ao_shaping/gui/mosquito_tracker tests/ao_shaping/gui/mosquito_tracker
```

结果：`129 passed`，`PYTEST_FULL_EXIT=0`；ruff `All checks passed!`，`RUFF_EXIT=0`。定向测试另跑`113 passed`。

## 7. 遗留问题

- 当前MiiCam画面无真实蚊虫，最终轮21条观测仍为噪声团/散焦模糊团误检；如需继续降低，建议加入峰值残差与形态紧凑度判据，并在确有真实目标的场景上重新标定后再改默认值。
- 默认门限依据的是暗场30ms单场景；强背光或不同曝光下需重估σ后再评估。
