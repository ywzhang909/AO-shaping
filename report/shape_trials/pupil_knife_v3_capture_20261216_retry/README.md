# 旋转后光瞳中心刀口复测 v3 冻结重采记录（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v3_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_20261215.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v2_20261214.py`](../../../scripts/slm/hwverify_pupil_knife_v2_20261214.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_edge_20261212.py`](../../../scripts/slm/hwverify_pupil_knife_edge_20261212.py)
> **运行环境**: 硬件；2026-12-16用户人工放行唯一一次冻结重采，占用SLM #1、Daheng CCD与激光，采集后已释放；报告本体与独立复算离线完成
> **说明**: 旋转后光瞳中心刀口复测v3冻结重采记录：按唯一冻结命令采集一次，退出码1、判定DESIGN_GATE_FAILED_V3，G1与G6失败、V5失败，passed=false且criteria_judged=false；独立复算74项数值与G/V布尔值、剖面数组、零级泄漏差值均为0；曝光预调至0.031ms并锁定，设备与锁已释放，不重采、不降曝光、不补采。
<!-- provenance:end -->

**日期**：2026-12-16
**性质**：已批准的唯一一次冻结重采；采集已执行一次，判定未通过，未重采、未降曝光、未补采
**最终状态**：`needs-decision`

## 1. 硬件占用与释放

本次采集期间占用 **SLM #1**（1064 nm）、**Daheng CCD**（cam_id 0）及配套激光；采集完成后设备与台架锁均已释放，此后未再使用任何设备，也未进行重采、降曝光续采或补采。

设备与锁释放证据如下：

- `device_release.json` 记录：`slm_closed=true`、`camera_closed=true`、`lock_released=true`、`slm_opened=true`、`camera_opened=true`、`lock_acquired=true`、`released_utc=2026-12-16T03:42:39Z`。
- `pupil_knife_v3_manifest.json` 的 `cleanup` 与 `bench_lock` 记录一致：SLM、CCD 已关闭，锁已释放。
- 采集后检查两处 `bench.lock` 均不存在，无采集进程残留。

## 2. 采集执行与退出

执行命令：

```bash
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

- 后台采集退出码：`CAPTURE_EXIT=1`
- 后台采集耗时：`CAPTURE_ELAPSED_S=1202.622`
- 清单记录：`started=2026-12-16T03:22:39Z`、`finished=2026-12-16T03:42:37Z`、`elapsed_s=1198.11`
- 采集日志末尾记录：`设备采集判定未通过：verdict=DESIGN_GATE_FAILED_V3 criteria_judged=False`，随后保存 SLM 配置并关闭 SLM #1。

采前已按冻结流程完成只读检查：目标目录不存在，两处 `bench.lock` 不存在，无匹配采集进程，Windows PnP 显示 SLM/相机 `OK`，wrapper `--dry-run --pre-tune-exposure` 与 `--verify --verify-no-cli` 均退出 0。

## 3. 冻结依据与曝光

冻结来源及 SHA256：

- v3 预注册：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md`，SHA256 `4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63`
- v2 预注册：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md`，SHA256 `efb8157cd19e6b8c82fa4ebf44611d81080d6eb6b1821f0a22a2ad575053cbff`
- 曝光锁定补充：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md`，SHA256 `32389017228ce722012352e9eedc39a9f11001b6ae7510efbfe6e5c167a2a110`
- 冻结判据脚本：`scripts/slm/hwverify_pupil_knife_v3_20261215.py`，SHA256 `4377e026de01805921378aea55b169c36d7bb77800264d13a04c17e30b82f497`
- 冻结 wrapper：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`，SHA256 `fdb66445c02e52c4ee487214ced0c9ec2d85901d9212c60b59ca8f26a3b15259`

曝光策略沿用 2026-12-16 补充文件：先以平场与 X/Y 首点参考相位预调共同不饱和曝光，随后锁定曝光扫描。

- 请求曝光：`0.1 ms`
- 预调最终曝光：`0.031 ms`（`31.0 µs`）
- 锁定扫描曝光：`0.031 ms`
- 最终参考帧饱和像素：`0`
- 预调过程：`0.1 ms` 与 `0.068 ms` 轮次中平场或 X/Y 首点出现饱和；`0.046 ms` 轮次后继续下调，最终锁定 `0.031 ms`。

## 4. 产物清单与 SHA256

主要产物位于 [`data/capture/pupil_knife_v3_20261216_retry/`](../../../data/capture/pupil_knife_v3_20261216_retry/)：

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `config.json` | 4927 | `0dc758fa4174fae71824bd19d6b5138af8f197e5e78840cd4b6eff21715483c1` |
| `device_release.json` | 386 | `12d9344c83c1844ac9e2d10fb70ce79349080dac22bb1134fa7c95a2cc94943a` |
| `pupil_knife_manifest.json` | 12972 | `435519aa063480e98c82041b7e644ab4974a60caaccb9937588a6dc2a415bc5f` |
| `pupil_knife_v3_manifest.json` | 12972 | `435519aa063480e98c82041b7e644ab4974a60caaccb9937588a6dc2a415bc5f` |
| `pupil_knife_v3_device_ready_run.log` | 2747 | `270a29841dea3b688b54229c82309e8b26f0429658fbc74c274a1921bb70a829` |
| `pupil_knife_v3_device_result.json` | 9667 | `dadd9fce3e8fc4c4f9f8deb8a76b0484009ec93234858c4931449a330f2d15d8` |
| `pupil_knife_v3_profiles.json` | 109338 | `8b7ad90f049f2218a7718215845ad53f4d32aea4955ec4376d0786b0c8c15393` |

参考帧 SHA256：

| 文件 | SHA256 |
|---|---|
| `references/flat_start.npy` | `72712ed38ffc31ffa6d224c4627a8170589c898f1c6992ff06616f4da4055239` |
| `references/flat_zero.npy` | `72712ed38ffc31ffa6d224c4627a8170589c898f1c6992ff06616f4da4055239` |
| `references/pretune_x_first.npy` | `52cedbfb5292975c4ce9ea811428aac20c745b694c799d9f8a150b18ec33d97b` |
| `references/pretune_y_first.npy` | `eb622dac70e8aa65ce7727839aa694dbea0ceaa5ff5b9599c46f79798345e01a` |
| `references/tilt_reference_x.npy` | `0238f4bf517adf50c702d31b3d768400ce57c74e5caee9ca63b113f598fbb160` |
| `references/tilt_reference_y.npy` | `1ace627e63c77e8d487020ff457639d53b1d036dea42974c862e56903ea397b1` |

扫描帧目录 `frames/` 共 2352 个 `.npy`：X/Y 各 294 个基帧，每个基帧另有 3 个半窗硬链接别名；别名与基帧 SHA256 相同。`flat_start.npy` 与 `flat_zero.npy` 亦为硬链接，SHA256 相同。

## 5. G1–G6 设计门判定

结果文件：`pupil_knife_v3_device_result.json`。判定严格按冻结顺序先 G1–G6、再 V1–V8；未放宽任何阈值。`criteria_judged=false`，因为设计门未全部通过，未进入正式 V1–V8 判据结论；V1–V8 数值仍由冻结实现完整计算并记录。

| 门 | 判定 | 关键值 |
|---|---|---|
| `G1_sweep_plateau` | 不通过 | X `start_is_plateau=true`、`end_is_plateau=true`、`lead_hi=111`、`trail_lo=121`、`valid=true`；Y `start_is_plateau=false`、`end_is_plateau=true`、`lead_hi=0`、`trail_lo=120`、`valid=true` |
| `G2_samples_per_W` | 通过 | X `31.67345031110385`、Y `31.878417848697083`，均 ≥ `25` |
| `G3_multi_half` | 通过 | 共同半窗为 `32`、`64`、`96` |
| `G4_zero_leak_subtracted` | 通过 | `zero_leak_subtracted=true` |
| `G5_same_window_exposure_frames` | 通过 | X/Y 曝光均为 `0.031 ms`，帧数均为 294 |
| `G6_R_s_separable` | 不通过 | `corr_Rs=-0.982997092307062`（绝对值 ≥ `0.95`）、`se_R=18.547358924505236` ≤ `300`、`s=132.2497997861805` 超出 `[5,70]` |

联合拟合结果：`R_shared=233.7754023133919`、`cx_x=1015.8000331512116`、`cx_y=717.8340099880461`、`rms_frac=0.02090759602346201`、`converged=true`、`n_windows=6`、`n_residuals=1764`。

## 6. V1–V8 判据数值

| 判据 | 判定 | 关键值 |
|---|---|---|
| `V1` | 通过 | X/Y 饱和像素均为 0；一级/零级位移 X `237.73017004632547`、Y `238.2586953513428`；零级参考峰 `2655` < `4095`；信号范围 X `827896.5033756319`、Y `578876.3446241998`；信噪比 X `4619.183151422442`、Y `1140.76327152758`；两轴电平宽度有效 |
| `V2` | 通过 | 联合拟合 `converged=true`、`rms_frac=0.02090759602346201` ≤ `0.05` |
| `V3` | 通过 | 单调性 X `max_reversal_frac=0.006010097273193127`、`end_level_frac=0.0006560176086410034`；Y `max_reversal_frac=0.03509481270510917`、`end_level_frac=0.0003375059554589031` |
| `V4` | 通过 | 拟合收敛；`R_shared=233.7754023133919` 位于搜索界 `(50,700)` 内；`cx_x=1015.8000331512116`、`cx_y=717.8340099880461` 位于各自扫描区间内 |
| `V5` | 不通过 | `|corr_Rs|=0.982997092307062` 超过 0.95 门限，R 不可辨识 |
| `V6` | 通过 | `cx_dx=0.6760206767615955`、`cy_dy=4.107465381069119`，均 ≤ `15` |
| `V7` | 通过 | `dist_prior=34.61342795810326` ≤ `80` |
| `V8` | 通过 | `W_x=253.3876024888308`、`W_y=255.02734278957666`、`W_rel=0.006429664689322439` ≤ `0.10` |

## 7. 失败与中止原因

- 整体判定：`DESIGN_GATE_FAILED_V3`
- `passed=false`，`overal_pass=false`，`criteria_judged=false`
- 未通过门：`G1_sweep_plateau`、`G6_R_s_separable`
- 未通过判据：`V5`
- 直接原因：
  1. `G1_sweep_plateau` 失败：Y 轴扫描起始端未形成平台，`design_y.start_is_plateau=false`，`lead_hi=0`。
  2. `G6_R_s_separable` 失败：`fit.corr_Rs=-0.982997092307062` 的绝对值超过 0.95，且 `fit.s=132.2497997861805` 超出允许包络；`se_R=18.547358924505236` 本身满足上限。
  3. `V5` 与 `G6` 同源：R 与 s 强相关，半径不可辨识。

采集进程以退出码 1 结束，属于判定未通过而非设备故障；未放宽任何阈值，未以诊断翻案，未重采。

## 8. 独立复算

独立复算仅读取原始 `frames/sweep_{axis}_[0000-0293].npy` 与 `references/*.npy`，未将结果 JSON 或 profiles JSON 的数值作为计算输入，除元数据中的曝光值外。复算流程：以 `flat_zero.npy` 求零级峰与一级峰位置；按窗口能量函数求各半窗能量；构造归一化剖面；用同曝光平场帧扣除零级泄漏；再调用冻结 v3/v2 判据实现重新计算 G1–G6/V1–V8。

复算结果与采集结果完全一致：

- 判定：`DESIGN_GATE_FAILED_V3`
- G1–G6 布尔值：无差异
- V1–V8 布尔值：无差异
- 数值比较项：74 项，最大绝对差值：`0.0`
- 剖面数组比较：`E_norm`、`E_sub`、半窗横坐标数组最大绝对差值：`0.0`
- 零级泄漏项比较：最大绝对差值：`0.0`
- 布尔差异：无

## 9. 结论

本次唯一一次冻结重采已完成采集与判定，结果是 `DESIGN_GATE_FAILED_V3`，退出码 1。设备与锁已释放，之后未再使用设备。当前不重采、不降曝光、不补采；进一步动作需要新的用户决定。
