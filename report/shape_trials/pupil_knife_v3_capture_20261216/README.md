# 旋转后光瞳中心刀口复测 v3 首次上机采集记录（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/panel_double_read_gate_20261204.py`](../../../scripts/slm/panel_double_read_gate_20261204.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v3_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_20261215.py)
> **运行环境**: 硬件；2026-12-16用户人工放行一次，占用SLM #1与Daheng CCD采集（失败中止，已释放）；报告本体离线撰写
> **说明**: 旋转后光瞳中心刀口复测v3首次上机采集记录：只读模式感知门禁通过后按冻结wrapper采集，平场调曝光至0.068ms（峰值3585，饱和0）后首帧retake将曝光改为0.032ms，wrapper按G5判据中止并退出2；未产生扫描帧、未进入G1–G6/V1–V8判定；设备与锁已释放，不重跑。
<!-- provenance:end -->

**日期**：2026-12-16
**性质**：上机采集尝试（唯一一次用户人工设备放行，仅用于冻结wrapper的`--device`采集）；采集中止，无扫描帧，无G1–G6/V1–V8判定
**冻结依据**：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md`（SHA256 `4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63`）、`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md`（V1–V8原文）
**执行脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`（commit `faad29a7`，SHA256 `76fb038b62f20efaba6b27a4fadee142801ec73555d906a9743e63a36954aaac`）
**只读r1**：`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/`未被读取修改，也未覆盖

---

## 1. 摘要

**结论：本次v3上机采集失败中止，退出码2，未产生任何扫描帧与任何判定字符串，不重跑。**

1. 采前只读检查全部通过：台架锁`bench.lock`不存在、Windows可见Santec SLM的FTDI FT601桥与Daheng USB3相机、模式感知SLM只读门禁两次读数`core_ok=true`且`passed=true`（退出码0，`slm_released=true`，`lock_released=true`）。
2. 冻结wrapper按冻结命令启动，`config.json`在开设备前冻结并写入，SHA256`3acc69da9e9a65c5175058981e9cebd3654ef1ecabb61311b4d53df8e84dcba4`与manifest一致。
3. 平场相位调曝光成功：requested`0.1 ms`→final`0.068 ms`，峰值`3585 counts`，饱和像素`0`；保存的`flat_start.npy`/`flat_zero.npy`独立核验均为`(1944,2592) uint16`、max`3585`、饱和(`>=4095`)`0`、总能量`77411360.0`。
4. 进入X轴第一帧半平面斜坡相位时，`_grab_with_retake`触发饱和重取并把曝光由`0.068 ms`降至`0.032 ms`；wrapper按冻结纪律在写帧前中止：“设备采集失败：retake 改变了曝光（0.068 -> 0.032 ms），违反 G5 两轴同一曝光”。
5. 清理成功：`device_release.json`三项`slm_closed`/`camera_closed`/`lock_released`全为`true`；`bench.lock`（含`.slim/bench.lock`与实际锁路径）均不存在。未产生`pupil_knife_v3_device_result.json`、`frames/`、`pupil_knife_v3_profiles.json`，无G1–G6闸门结果与V1–V8结果，无`DESIGN_GATE_FAILED_V3`/`OFFLINE_CONSISTENT_V3`/`UNCONVERGED_V3`判定字符串。

---

## 2. 采前只读检查

| 检查项 | 结果 | 证据 |
|---|---|---|
| `.slim/bench.lock`不存在 | 通过（`False`） | 采前`Test-Path '.slim/bench.lock'`；实际锁文件`.slim`目录当时仅含`deepwork`、`worktrees` |
| 无其它台架占用 | 通过 | 实际设备锁路径为`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`，采前不存在；无其它台架采集进程 |
| Windows枚举Santec SLM/USB | 通过 | `FTDI FT601 USB 3.0 Bridge Device`（`USB\VID_0403&PID_601F&MI_00\8&1F7B2494&0&0000`，Status`OK`）、`USB Composite Device`（`USB\VID_0403&PID_601F\000000000001`，Status`OK`）、`USB3.0 Camera`（`USB\VID_0547&PID_13F6\5&10359E47&0&20`，Status`OK`） |
| 模式感知SLM只读门禁 | 通过，退出码`0` | 命令：`.venv\Scripts\python.exe scripts\slm\panel_double_read_gate_20261204.py --execute --out data/capture/panel_gate_readonly_recheck_20261216`；输出`data/capture/panel_gate_readonly_recheck_20261216/panel_gate.json`与`data/capture/panel_gate_readonly_recheck_20261216.log` |

门禁关键字段：`passed=true`、`exit_code=0`；`readout_1.core_ok=true`、`readout_1.overall_status="ok"`、`readout_2.core_ok=true`、`readout_2.overall_status="ok"`；两次`addressing_fingerprint`与基线一致均为`c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152`；`readds_mode="video_mode_0"`、`readds_semantics="ok"`；`release.read_only=true`、`release.slm_released=true`、`bench_lock.acquired=true`、`bench_lock.released=true`。门禁输出未放入采集目录，采集目录在wrapper启动前不存在。

---

## 3. 采集命令与退出码

执行命令（冻结参数未改动）：

```powershell
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --out data/capture/pupil_knife_v3_20261216 --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

- 退出码：`2`（记录于`data/capture/pupil_knife_v3_20261216_exit.txt`）
- 标准输出/错误日志：`data/capture/pupil_knife_v3_20261216_stdout.log`
- 运行日志：`data/capture/pupil_knife_v3_20261216/pupil_knife_v3_device_ready_run.log`
- 启动时间：`2026-12-16T01:55:55Z`（CST 09:55:55）；清释放时间：`2026-12-16T01:59:43Z`（CST 09:59:43）
- 失败信息原文：`2026-12-16 09:59:42.912 | ERROR | __main__:run_device:976 - 设备采集失败：retake 改变了曝光（0.068 -> 0.032 ms），违反 G5 两轴同一曝光`

---

## 4. 采前冻结配置

`data/capture/pupil_knife_v3_20261216/config.json`，SHA256`3acc69da9e9a65c5175058981e9cebd3654ef1ecabb61311b4d53df8e84dcba4`（与manifest中`config.sha256`逐字一致）。

| 项 | 冻结值 |
|---|---|
| schema | `pupil-knife-v3-device-ready-config/1` |
| `preview_only` | `false` |
| `frozen_utc` | `2026-12-16T01:55:55Z` |
| `criteria_version` | `pupil-centre-knife-recheck-v3-frozen-20261215` |
| 判据顺序 | 先`G1_sweep_plateau`、`G2_samples_per_W`、`G3_multi_half`、`G4_zero_leak_subtracted`、`G5_same_window_exposure_frames`、`G6_R_s_separable`；后`V1`–`V8` |
| 冻结判定字符串 | `DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3`、`UNCONVERGED_V3` |
| 来源SHA | 预注册`4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63`；v3脚本`4377e026de01805921378aea55b169c36d7bb77800264d13a04c17e30b82f497`；wrapper`76fb038b62f20efaba6b27a4fadee142801ec73555d906a9743e63a36954aaac`；git HEAD`77d93cdbee27755fd37cc7d45fe550e26811cfcf` |
| `half_widths` | `[32, 64, 96]` |
| X扫描 | centre_prior`1050.0`、start`-122.0`、stop`2222.0`、step`8.0`、margin`1172.0`、n`294` |
| Y扫描 | centre_prior`712.5`、start`-459.5`、stop`1884.5`、step`8.0`、margin`1172.0`、n`294` |
| 曝光设置 | requested`0.1 ms`、mode`two_axes_same_exposure_tuned_on_flat_phase`、target_peak`2800.0`、ok_range`[2000.0, 3600.0]`、max_exposure_ms`5.0`、saturated_px_required`0` |
| 零级泄漏 | 方案`this_capture_flat_frame_same_exposure`（本次同曝光平场帧实测扣除，不沿用r1） |
| SLM波长 | `1064 nm` |

wrapper时间线：`01:56:05Z`获取台架锁并持锁空等`210 s`；`01:59:35.953`打开Daheng CCD（2592×1944）；`01:59:36.895`打开SLM #1（`SLM #1 标识: 22030108`）；`01:59:39.253`平场调曝光`requested=0.100ms final=0.068ms peak=3585 sat=0`；`01:59:42.912`首帧重取曝光漂移触发中止；`01:59:43Z`完成清理。

---

## 5. 中止点与帧证据

- 调曝光后已落盘两张参考帧：`references/flat_start.npy`、`references/flat_zero.npy`，两份SHA256均为`8a659c1f972158861e67bcfda5140732771bbe3a93dd9f600afc345cf2c26b0f`。
- 独立读取核验：shape`(1944, 2592)`、dtype`uint16`、min`4`、max`3585`、饱和像素(`>=4095`)`0`、像素总和`77411360.0`。
- 扫描帧：`frames/`目录不存在，扫描帧数`0`（X轴`0`、Y轴`0`）。
- 根因直接证据：首帧半平面斜坡相位在`0.068 ms`下出现饱和，`S2B1._grab_with_retake`按饱和重取逻辑降低曝光至`0.032 ms`；wrapper的`grab_sat_zero_frame`检测到`used_exp != exp_ms`（`0.068 -> 0.032 ms`）后抛出错误，在读帧保存前中止，符合“retake改曝光即中止、不写饱和帧/漂移帧”的冻结要求。
- 本次采集中止前未执行X/Y扫描，亦未计算零级泄漏归一化量与任何剖面文件。

---

## 6. 闸门表与判据表

### 6.1 测量设计闸门G1–G6

本次采集在扫描帧落盘前中止，wrapper未调用`judge_capture`，未写出`pupil_knife_v3_device_result.json`，因此G1–G6整体**未执行、未评估**；不得将采集中止伪记为`DESIGN_GATE_FAILED_V3`（该字符串仅由设计门评估产生）。唯一可如实记录的是：G5所要求的“两轴同一曝光”在采集阶段被首帧retake曝光变化`0.068 -> 0.032 ms`破坏，wrapper据此中止。

| 闸门 | 本次状态 | 说明 |
|---|---|---|
| G1平台覆盖 | 未评估 | 无扫描剖面 |
| G2采样密度 | 未评估 | 无扫描帧（设计计划每轴294点，但未采到） |
| G3多窗半宽 | 未评估 | 无剖面，`{32,64,96}px`未参与任何联合拟合 |
| G4零级扣除 | 未评估 | 未进入零级泄漏测量与扣除阶段 |
| G5同一条件 | **采集阶段触发失败并中止** | retake将曝光由`0.068 ms`改为`0.032 ms`，违反两轴同曝光；两轴实际均未完成采集，帧数均为0 |
| G6可分离性 | 未评估 | 无联合拟合，无`corr(R,s)`/`se(R)`数值 |

### 6.2 V1–V8判据

| 判据 | 本次状态 |
|---|---|
| V1采集有效性 | 未评估 |
| V2残差 | 未评估 |
| V3单调性 | 未评估 |
| V4收敛 | 未评估 |
| V5可辨识守卫 | 未评估 |
| V6中心交叉校验 | 未评估 |
| V7先验一致性 | 未评估 |
| V8覆盖范围 | 未评估 |

**判定字符串**：无。wrapper未产出结果文件；冻结命名`DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3`、`UNCONVERGED_V3`均未适用/未产生。离线独立复算因扫描帧为0、无剖面与帧统计而不可执行；未重跑采集，未放宽或跳过任何判据。

---

## 7. 原始证据路径与SHA256

采集目录：`data/capture/pupil_knife_v3_20261216/`

| 文件 | 大小(B) | SHA256 |
|---|---|---|
| `config.json` | 4460 | `3acc69da9e9a65c5175058981e9cebd3654ef1ecabb61311b4d53df8e84dcba4` |
| `device_release.json` | 380 | `0d6a0de9d37c78745cb308a86049d1df96466049ef0e48f8b3c192141812a300` |
| `pupil_knife_manifest.json` | 2829 | `8d02ab13379a2d1d9069cdb1739ceccfe5ea8ff91d601a6e7d274fce37bcaf3f` |
| `pupil_knife_v3_manifest.json` | 2829 | `8d02ab13379a2d1d9069cdb1739ceccfe5ea8ff91d601a6e7d274fce37bcaf3f` |
| `pupil_knife_v3_device_ready_run.log` | 2579 | `82967416e4e08cd13f07ebc1fecf2925e4c649212de0ed27d05edf7d7be03597` |
| `references/flat_start.npy` | 10077824 | `8a659c1f972158861e67bcfda5140732771bbe3a93dd9f600afc345cf2c26b0f` |
| `references/flat_zero.npy` | 10077824 | `8a659c1f972158861e67bcfda5140732771bbe3a93dd9f600afc345cf2c26b0f` |

采集目录外日志：`data/capture/pupil_knife_v3_20261216_stdout.log`、`data/capture/pupil_knife_v3_20261216_exit.txt`（内容`2`）。

门禁证据（独立目录）：`data/capture/panel_gate_readonly_recheck_20261216/panel_gate.json`、`data/capture/panel_gate_readonly_recheck_20261216.log`。

---

## 8. 设备释放审计

`data/capture/pupil_knife_v3_20261216/device_release.json`：

| 字段 | 值 |
|---|---|
| `released_utc` | `2026-12-16T01:59:43Z` |
| `slm_opened` / `slm_closed` | `true` / `true` |
| `camera_opened` / `camera_closed` | `true` / `true` |
| `lock_acquired` / `lock_released` | `true` / `true` |
| `lock_path` | `C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` |

manifest中`cleanup.slm_closed`、`cleanup.camera_closed`、`cleanup.lock_released`均为`true`，`bench_lock.released=true`，`bench_lock.acquired_utc=2026-12-16T01:56:05Z`、`released_utc=2026-12-16T01:59:43Z`。采后核查`.slim/bench.lock`与`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`均不存在；未重开SDK、未追加设备探针、未重跑采集。

---

## 9. 局限与未决事项

1. 本次未获得任何扫描帧，无法回答光瞳中心`(cx, cy)`、半径`R`、模糊`s`及V1–V8任何问题，也未进入G1–G6设计门评估。
2. 失败直接原因是平场调曝光终值`0.068 ms`（峰值`3585`，已处于允许区`[2000, 3600]`上沿）下，切入首个半平面斜坡相位后峰值升高触发饱和重取，`_grab_with_retake`自动降低曝光至`0.032 ms`，被wrapper按G5同曝光纪律拒绝。
3. 是否需要修订采集曝光策略/重取策略（例如在切换相位后用更低起始曝光、或禁止retake改曝光而先做无帧预检）须由用户决定并重新冻结；在用户明确放行前不得占用设备、不得重跑本次v3采集，不得放宽G5或任何冻结判据。
4. 本次采集按“失败也完整留证”保留全部日志与参考帧；r1目录只读未动。
