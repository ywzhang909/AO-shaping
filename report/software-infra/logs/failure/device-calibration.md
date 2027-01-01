# device-calibration 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 46 条。

## F-20261225-02 离线验证

- **日期**：2026-12-25　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261225_offaxis_stage0_bitdepth_fix.md](../../../device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md)
- **设备任务启动脚本**：`scripts/slm/offaxis_stage0_calib_20261225.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-04, T-device-calibrati-08

均未触碰设备：

- `py_compile`退出码0。
- `--dry-run --out data/debug/offaxis_size_20261225/selftest3`退出码0；`pass_conditions.all_pass=true`，`camera.bit_depth=12`、`camera.full_scale=4095.0`，`ladder_analysis.zero_saturated=true`，`zero_order.exposure_ms=[0.02, 0.02, 0.02]`。

## F-20261225-01 本轮核验推翻的两条既往判断

- **日期**：2026-12-25　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[20261225_offaxis_stage0_bitdepth_fix.md](../../../device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md)
- **设备任务启动脚本**：`scripts/slm/offaxis_stage0_calib_20261225.py`（正文推断）
- **关联排障条目**：T-device-calibrati-08, T-device-calibrati-01, T-device-calibrati-04

此前依据该批stage0数据得出"光强量级已变一个数量级以上、跨会话绝对计数对比不成立"与"零级位置已移动10–12 px"两条判断，经核验**均不成立**，根因在脚本位深与曝光设置：

- **位深**：脚本`open_camera_for_probe`调`create_camera`时未传`bit_depth`，大恒驱动缺省为8 bit（`src/ao_shaping/drivers/ccd/daheng/driver.py`中`CCDParams.bit_depth`默认8），落`MONO8`。落盘帧`ladder_*.npy`与`zero_phase_*.npy`经`np.load`核实dtype全部为`uint8`，峰值上限255。历史对照一律12 bit（12-23瞳孔细扫`bit_depth: 12`、12-24新器件标定`bit_depth=12`、冻结判据`FULL_SCALE=4095`）。因此12-23"0.061 ms峰值2050/1975"与本轮"0.02 ms峰值66"是**8 bit与12 bit两种满量程**，不构成量级漂移证据。
- **零级定位帧饱和**：`zero_phase_*.npy`三帧峰值均为255（满量程），即零级定位全程在饱和帧上完成；削顶帧质心被拉平，`measure_spot`给出的(1373.0, 920.0)与历史(1383, 932)的差异不能作为光路漂移证据。

## F-20261223-04 五、完整复测第二次尝试（full2：按回退协议完成）

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261223_onsite_prereq_onsite_retest.md](../../../device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md)
- **设备任务启动脚本**：`scripts/slm/onsite_retest_20261223.py`（正文推断）
- **关联排障条目**：T-device-calibrati-03, T-device-calibrati-05

命令：`& .venv/Scripts/python.exe scripts/slm/onsite_retest_20261223.py --candidate-root data/debug/onsite_prereq_20261223_mask_redesign_v1 --out data/debug/onsite_retest_20261223_full2`，运行区间2026-12-23 18:31至18:42（10:31:36Z至10:42:34Z），550帧，零饱和；`record.json`与`summary.json`中`status=complete`、`lock_free=true`，退出后无`bench.lock`。外壳在600s处报超时（EXIT=143），子进程在数据写完后结束，最终记录与文件完整，SHA256SUMS共1102项逐行校验通过。

- 判据1段：x中心886.00px、半宽185.20px，y中心633.39px、半宽188.58px，双轴`repeatability_ok=true`；相对12-21归档差6.05%/13.51%，相对12-16差69.90%/48.83%，相对当日晨间新光路基线差13.14%/14.38%。`criterion1_go=false`、`criterion1_baseline_met=false`（本次刀口收敛但新光路双轴重复+跨会话基准未达；旧归档口径与新光路基准并列，不翻案）。零级中心`(1375,929)`。
- 判据3：曝光扫描0.15~2.00ms共8档全部零饱和，`target_peak`48至234、`overall_peak`202至2045；按回退`chosen_target_exposure_fallback=highest_unsaturated_discernible`选2.00ms。新候选dt与星形各5次`discernible=true`（5/5），但`complete_in_window_repeats=0`，目标区bbox铺满面板（dt首帧[421,336,2336,1884]、star首帧[420,0,2338,1882]），`target_peak`分别为229与186；`criterion3_go=false`。新掩膜最小笔画主判据（扫掠圆盘直径140px/dt、120px/star）已离线验证，但因弥散光斑未形成空间可分辨目标实显，不能宣称新掩膜实显通过。
- 判据4：门控椭圆中心`[886.00,633.39]`、半轴`[462.99,471.45]`px、面板覆盖率29.76%；门控臂光瞳外覆盖率为0（0/684999），全面板臂为70.25%；门控臂零级残余对平场均值0.0433、全面板臂0.0195，比值2.22大于门限1.20（`gate_covers_beam_ok=false`），`suppression_ok=true`（0.0433<0.5），两臂`discernible_ok=true`。因`criterion1_baseline_met=false`，`criterion4_go=false`、`criterion4_conditional=true`，为条件性NO-GO。

## F-20261223-03 二、完整复测第一次尝试（full1：判据3曝光扫描失败）

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[20261223_onsite_prereq_onsite_retest.md](../../../device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md)
- **设备任务启动脚本**：`scripts/slm/onsite_retest_20261223.py`（正文推断）
- **关联排障条目**：T-device-calibrati-05, T-device-calibrati-03

命令：`& .venv/Scripts/python.exe scripts/slm/onsite_retest_20261223.py --candidate-root data/debug/onsite_prereq_20261223_mask_redesign_v1 --out data/debug/onsite_retest_20261223_full1`，EXIT=1，`lock_free=true`，无`bench.lock`，零饱和。

- 本次刀口几何（判据1段）：x中心883.26px、半宽176.78px，y中心635.63px、半宽180.24px，双轴`repeatability_ok=true`；x半宽相对12-21归档174.63px差1.23%、y相对166.13px差8.50%，均入10%；相对当日晨间基线差17.09%/18.16%，`criterion1_baseline_met=false`，`criterion1_go=true`（旧归档口径成立，与新光路新基准的替代关系并列标注）。
- 判据3曝光扫描0.15~2.00ms共8档全部零饱和（总峰最高2212），但扣零级后的`target_peak`仅47~230，`bbox`铺满面板（2.00ms为x418~2335、y335~1882），远低于脚本`TARGET_WINDOW_PEAK_MIN=2000`，触发`RuntimeError:曝光扫描未能选出无饱和且峰值入窗的目标曝光档`，判据3/4未执行。
- 对照晨间同口径扫描（`data/debug/onsite_prereq_20261223_criterion3`）：2.00ms时`target_peak`也仅249、总峰1623、零饱和；晨间判据3脚本按「最高无饱和档」选2.00ms。故本次失败系合并脚本缺少该回退分支，非新光学突发异常；按晨间协议补入「无入窗档时取最高无饱和可判读档」回退后重跑，保留峰值入窗优先逻辑。

## F-20261223-02 一、判据1重标定首次实采（knife_recal1）

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261223_onsite_prereq_onsite_retest.md](../../../device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md)
- **设备任务启动脚本**：`scripts/slm/onsite_retest_20261223.py`（正文推断）
- **关联排障条目**：T-device-calibrati-03, T-device-calibrati-05

命令：`& .venv/Scripts/python.exe scripts/slm/onsite_retest_20261223.py --skip c3 --skip c4 --out data/debug/onsite_retest_20261223_knife_recal1`，EXIT=0，`status=complete`，`criterion1_go=false`，`criterion1_baseline_met=false`，`lock_free=true`，零饱和，零级中心`(1372,927)`。

- x：中心895.40px、半宽168.71px，4次重复半宽130.96/209.82/165.90/168.14，`repeatability_ok=false`；相对当日晨间基线213.23px差20.88%，相对12-16差54.77%，相对12-21差3.39%。
- y：中心635.60px、半宽180.98px，4次重复半宽186.30/180.92/180.38/176.31，`repeatability_ok=true`；相对当日晨间基线220.24px差17.83%，相对12-16差42.83%，相对12-21差8.94%。
- 相对晨间（08:56Z）同0.025ms平场，零级中心由`(1353,1102)`变为`(1372,927)`（y−175px）。**峰值/能量口径澄清**：原文「约2047~2376降至1367~1489（约−40%）」取自晨间与晚间刀口 `knife_x_0` 前若干重复帧（如晨间 `knife_x_0_00..09` 为2047~2467、晚间 `recal1` 同序号为1304~1572），**并非纯平场 `flat_ref`**；纯平场同0.025ms口径为晨间 `knifeA/knife_flat_ref` 峰值2062、扣背景总量705133、零级40px盘588568，晚间 `recal1/full1/full2` 平场峰值1392~1677、扣背景总量452784~479575、零级40px盘355508~385272（峰值−18.7%~−32.5%、总量−32%~−36%、零级盘−34.6%~−39.6%）。两口径并列，亮度下降原因保持未定，不归因于零级耦合重分布或功率变化。

## F-20261223-01 命令与退出码

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261223_onsite_prereq_criterion3_4.md](../../../device-calibration/logs/daily/20261223_onsite_prereq_criterion3_4.md)
- **设备任务启动脚本**：`scripts/slm/onsite_prereq_criterion3_20261223.py`（正文推断）
- **关联排障条目**：T-device-calibrati-02, T-device-calibrati-03

```
& .venv/Scripts/python.exe scripts/slm/onsite_prereq_criterion3_20261223.py --out data/debug/onsite_prereq_20261223_criterion3   # EXIT=0
& .venv/Scripts/python.exe scripts/slm/onsite_prereq_criterion4_20261223.py --out data/debug/onsite_prereq_20261223_criterion4   # EXIT=0
```

两轮退出后`lock_free=true`、`sentinel=False`（无`bench.lock`）。判据1采集见同日刀口记录，`EXIT=0`、`sentinel=False`、`lock_free=true`。

## F-20261222-01 时间线与采集策略例外

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261222_onsite_prereq_exposure_pupil.md](../../../device-calibration/logs/daily/20261222_onsite_prereq_exposure_pupil.md)
- **设备任务启动脚本**：`scripts/slm/onsite_prereq_exposure_pupil_20261222.py`（正文推断）
- **关联排障条目**：T-device-calibrati-07, T-device-calibrati-03

本地时间（UTC+8），所有命令在`D:\Projects\TIFO\AO-shaping`下以`.venv\Scripts\python.exe`执行，输出重定向至`data/debug/`同名`.log`。

1. `T2125`：平场0.010ms请求被设备下限拒绝（`曝光读回不符: 请求 0.01 实读 0.02`），0帧，EXIT=1。
2. `T2128`：平场0.020/0.030ms峰值非单调（772–1307），线性失败，EXIT=1。
3. `T2129`（21:29–21:32，`data/debug/onsite_prereq_20261222T2129/`）：完成全部判据2证据（平场6档×2帧、整形7档×2帧、0.110ms同曝光整形斑、调制探针）及144帧刀口，随后在`knife_x_1_50`出现91个饱和像素（峰值4095）按预案停机，`EXIT=1`；`record.json`状态`running`，`lock_free=true`。该目录仅作判据2证据，不用于判据1判定。
4. `T2135`（21:35）：刀口模式变量未定义`UnboundLocalError: shaped_common`，脚本已补界并`py_compile`+`--dry-run`通过。
5. `T2136`（21:36）：刀口0.05ms平场参考帧`knife_flat_ref`出现16个饱和像素（y1115–1117、x1368–1373，零级核心），按预案停机，EXIT=1。对照T2129同标称0.05ms平场峰值1982/1876且零饱和，说明零级亮度存在约2×会话间漂移，故刀口曝光降至0.03ms。
6. `T2140`（21:40–21:46，`data/debug/onsite_prereq_20261222_knifeT2140/`）：`--phase knife --knife-exposure-ms 0.03`，261帧（含平场参考帧峰值2955、零级CCD中心[1369,1118]），饱和帧0，最大峰值3648（`knife_x_1_04`，高于0.88满量程线性上限3603但低于饱和保护4015；剖面已归一化，不受影响），`status=complete`、`criterion1_go=false`、`EXIT=0`。
7. 采集策略例外：无倾斜/离焦相位时零级过强、整形图案不可见，故T2129在0.110ms轻微过曝采集，平场峰值3533仍在线性区（<3603）；刀口扫描降至0.03ms以避免零级核心截顶，归一化剖面口径与曝光无关，未改变判据定义。

## F-20261221-01 有效光瞳与十字目标同曝光实测计划

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue270_pupil_pair_20261221.md](../../../device-calibration/logs/plans/issue270_pupil_pair_20261221.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-device-calibrati-06

关联[GitHub议题#270](https://github.com/ywzhang909/AO-shaping/issues/270)。本次仅一次设备会话，激光由现场人员管理。检查仓库哨兵、采集进程和设备互斥锁，冲突、打开异常、调制无响应、曝光或光瞳判定失败均立即终止，无重试。此前12月20日同台12位平场0.025ms峰值2070，采用该档实测复核，全程曝光读回一致。全帧出现≥4015计数即停，平场以零级峰所在窗口、正式对照以冻结目标窗原生像素峰值2000–3600为准。刀口故意压低零级，记录其响应及饱和状态。

大恒相机编号0，2592×1944原生12位。空间光调制器1号，1064nm，1920×1200，驱动按2π对应993灰阶编码。平场后以固定随机相位半平面依次扫描双轴，两次独立重复，每轴32等分，取平场峰值位置半径40像素内能量。以首尾归一化衰减的50%交点定位中心，16%与84%交点间距之半表征有效半宽。用重复半差加一次采样间距作保守不确定度，非统计置信区间。剖面跌幅须超过平场能量的10%，两次结果区间相容，中心及半宽误差范围须在面板内。半宽区间分离判不对称，重叠仅说明未分辨出差异。此口径与历史边缘距离分列。

在实测椭圆内分别加载同一十字目标的迁移优化终盘与反演盘，外侧相位为零，交替5对。冻结判据沿用12月11日对照脚本，目标区能量除以同曝光平场全帧总能量，核心标准差除以平场核心均值，相关系数用原始采样窗。逐对与各组中位数均比较能量占比升、核心变异系数降、相关系数升，三项严格同时满足为联合胜。无扣减翻案。全帧、下发灰度、读回与中止证据独立留存于data/debug下的本次时间戳目录。

## F-20261208-03 6. 收尾（每段 / 全部完成）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[nuisance_recapture_c1_c4_preflight_20261208.md](../../../device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md)
- **设备任务启动脚本**：`scripts/slm/nuisance_recapture_c1_c4_20261208.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-05

- 干净释放：`slm_released=true`、`residual_processes.count=0`、`bench.lock` 不存在。
- 产物：`config.json`、`manifest.json`、`probe_plan.json`、`device_lock.json`、`panel_gate.json`、`sample_*.npz`。
- 交付时原文给出完整命令、退出码、通过/失败数与关键数值片段。
- 不 commit、不改历史报告、不改 `scripts/_common/provenance.py`。

## F-20261208-02 5. 失败处置（立即停手，保留现场）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[nuisance_recapture_c1_c4_preflight_20261208.md](../../../device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md)
- **设备任务启动脚本**：`scripts/slm/nuisance_recapture_c1_c4_20261208.py`（正文推断）
- **关联排障条目**：T-device-calibrati-05, T-device-calibrati-01

| 情形 | 处置 |
|---|---|
| 相机/SLM 返回 `-1000` / `-10002` | 立即中止、不重试；人工复位（断电重上电 → 换 USB 口 → 等枚举 → 先只读 panel_state_dump） |
| 面板双读门指纹不符 | 中止采集，落 `panel_gate.json`，报 lead |
| 冻结门禁或预注册门槛失败 | 原样报告，**不得**改阈值/插值/缩短 settle |
| 采集中断 | 目录不可复用；删该段目录后重采 |
| 设备释放异常 | 报 `slm_released`、`residual_processes.count`、`bench.lock` 证据 |

## F-20261208-01 1. 离线自检（上机前必须全部通过）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[nuisance_recapture_c1_c4_preflight_20261208.md](../../../device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md)
- **设备任务启动脚本**：`scripts/slm/nuisance_recapture_c1_c4_20261208.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-05

| 编号 | 检查 | 命令 | 通过判据 |
|---|---|---|---|
| O1 | 语法编译 | `python -m py_compile scripts/slm/nuisance_recapture_c1_c4_20261208.py` | 退出码 0 |
| O2 | 静态检查 | `ruff check scripts/slm/nuisance_recapture_c1_c4_20261208.py` | `All checks passed!` |
| O3 | 无 BOM / CRLF 污染 | 读首 3 字节非 `EF BB BF` | 通过 |
| O4 | 计划 dry-run | `--plan-only --out <dir>` | 四段 `validate_plan` 全过，退出码 0 |
| O5 | 离线清单 | `--preflight --out <dir>` | 退出码 0，`preflight.json` 落盘 |
| O6 | 原语自检 | `--self-test` | `self-test PASS`，退出码 0 |
| O7 | 参数解析 | `--help` / 非法段拒绝 | 退出码 0 / `REFUSE` + 2 |

## F-20261207-06 8.2 静态检查（Ruff）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-09, T-device-calibrati-10, T-device-calibrati-11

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

## F-20261207-05 4.5 自动曝光效率优化真机验证（2026-12-08，相机 FJB24112232）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-11, T-device-calibrati-09, T-device-calibrati-10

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

…（正文截断，完整证据见来源报告）

## F-20261207-04 4.4 优化后驱动取流验证（闭环口径）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-09, T-device-calibrati-10, T-device-calibrati-11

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

## F-20261207-03 4.2 能力探针

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-09, T-device-calibrati-10, T-device-calibrati-11

- 退出码：`0`
- 关键输出：

```
count: 1
implemented_features: 124
FEATURE TriggerSource readable= True writable= True value= (0, 'Software')
    range= {'Software': 0, 'Line0': 1, 'Line2': 3, 'Line3': 4}
```

结论：本机 `TriggerSource` 无 `Line1`；GigE 相机支持 binning；`StreamBufferHandlingMode` 位于数据流对象（`dev.data_stream[0]`），枚举值 `OldestFirst=1` / `OldestFirstOverwrite=2` / `NewestOnly=3`，当前驱动设为 `NewestOnly`。

## F-20261207-02 4.1 设备枚举

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-09, T-device-calibrati-10, T-device-calibrati-11

- 命令：`gx.DeviceManager().update_device_list()`（临时枚举探针）
- 退出码：`0`
- 关键输出：

```
device_count: 1
0 {'index': 1, 'vendor_name': 'Daheng Imaging', 'model_name': 'MER2-507-23GM NIR',
   'sn': 'FJB24112232', 'device_class': 2, 'mac': '00-21-49-06-B3-09',
   'ip': '169.254.220.100', 'nic_description': 'Realtek PCIe GbE Family Controller'}
```

## F-20261207-01 4. 真机证据（2026-12-07，相机 FJB24112232）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)
- **设备任务启动脚本**：`scripts/ccd/daheng_auto_exposure_optimize_verify.py`（正文推断）
- **关联排障条目**：T-device-calibrati-10, T-device-calibrati-09, T-device-calibrati-11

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

…（正文截断，完整证据见来源报告）

## F-20261203-10 2. 设备占用报告（执行前）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_shortloop_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/write_bench_geometry_20261203.py`（正文推断）
- **关联排障条目**：T-device-calibrati-09, T-device-calibrati-01, T-device-calibrati-11

执行实验命令前，先确认并在回复中报告：

- 占用设备：SLM #1 + Daheng MER2-507 CCD。
- 操作：`--stage shape` 一次，采集 before/shaped 两帧并保存相位与 CCD 图。
- 预计占用：从 SLM open 到 close 通常数分钟以内；如果 `capture_settled` 超时会更久。
- 冷却间隔：上次 sweep 的 SLM #1 关闭时间为 `2026-12-03 12:18:04`；本次 open 必须距任意一次 SLM #1 close/open 至少 220 s。若不满足，先等待，不启动命令。
- `.device.lock` 若存在则中止，不杀进程、不绕过锁。

## F-20261203-09 1. 当前状态（离线部分已完成）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_shortloop_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/write_bench_geometry_20261203.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-09, T-device-calibrati-11

- 运行路径 `data/model_in_loop_hw/bench_geometry.json` 已由旧占位几何替换为路线 (b) sweep 重算几何；旧文件备份为 `data/model_in_loop_hw/bench_geometry.json.bak_20261203`。
- 写入脚本 `scripts/slm/write_bench_geometry_20261203.py` 与 diag 逐字同参重算；GATE：`fit_rms=4.6%`、`waist_determined=True`、`aperture_radius_panel_px=262.0 in [240,270]`，round-trip 通过，`EXIT=0`。
- 关键字段：`panel_disc_radius=262`、`region=256`、`beam_waist_panel_px=524.0`、`far_field_size=4096`、`camera_px_per_model_px=0.9231234723925487`、`correlation=0.9540733242384101`、`method="sweep"`。
- `beam_offset.json` 已离线显式播种，只含 `stage_shape` 硬件分支实际读取的 `pupil_center_panel=[1050,712]`，并在 `note` 中写明 `camera_zero_order` 未重测、置 `null`。
- 离线短闭环验证 `scripts/slm/verify_bench_geometry_shortloop_20261203.py` 已通过：`SHORTLOOP_EXIT=0`，`stage_shape` dry-run 报告 target `40 camera px -> 43 model px`、预测远场 `(4096,4096)` 全有限、panel placement `(1200,1920)`；证据在 `data/model_in_loop_hw_shortloop_20261203/shortloop_check.json`。
- 定向测试 31/31 通过；`ruff check`、`git diff --check`、新增 Python 文件 BOM 门禁均通过。

本轮离线操作**未打开 SLM/CCD**；未停止或杀掉任何非本会话启动的设备进程。

## F-20261203-08 路线 (b) 几何写入后的短闭环验证清单（2026-12-03）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_shortloop_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/write_bench_geometry_20261203.py`（正文推断）
- **关联排障条目**：T-device-calibrati-11, T-device-calibrati-01, T-device-calibrati-09

## 1. 当前状态（离线部分已完成）

- 运行路径 `data/model_in_loop_hw/bench_geometry.json` 已由旧占位几何替换为路线 (b) sweep 重算几何；旧文件备份为 `data/model_in_loop_hw/bench_geometry.json.bak_20261203`。
- 写入脚本 `scripts/slm/write_bench_geometry_20261203.py` 与 diag 逐字同参重算；GATE：`fit_rms=4.6%`、`waist_determined=True`、`aperture_radius_panel_px=262.0 in [240,270]`，round-trip 通过，`EXIT=0`。
- 关键字段：`panel_disc_radius=262`、`region=256`、`beam_waist_panel_px=524.0`、`far_field_size=4096`、`camera_px_per_model_px=0.9231234723925487`、`correlation=0.9540733242384101`、`method="sweep"`。
- `beam_offset.json` 已离线显式播种，只含 `stage_shape` 硬件分支实际读取的 `pupil_center_panel=[1050,712]`，并在 `note` 中写明 `camera_zero_order` 未重测、置 `null`。
- 离线短闭环验证 `scripts/slm/verify_bench_geometry_shortloop_20261203.py` 已通过：`SHORTLOOP_EXIT=0`，`stage_shape` dry-run 报告 target `40 camera px -> 43 model px`、预测远场 `(4096,4096)` 全有限、panel placement `(1200,1920)`；证据在 `data/model_in_loop_hw_shortloop_20261203/shortloop_check.json`。
- 定向测试 31/31 通过；`ruff check`、`git diff --check`、新增 Python 文件 BOM 门禁均通过。

本轮离线操作**未打开 SLM/CCD**；未停止或杀掉任何非本会话启动的设备进程。

## 2. 设备占用报告（执行前）

执行实验命令前，先确认并在回复中报告：

- 占用设备：SLM #1 + Daheng MER2-507 CCD。
- 操作：`--stage shape` 一次，采集 before/shaped 两帧并保存相位与 CCD 图。
- 预计占用：从 SLM open 到 close 通常数分钟以内；如果 `capture_settled` 超时会更久。
- 冷却间隔：上次 sweep 的 SLM #1 关闭时间为 `2026-12-03 12:18:04`；本次 open 必须距任意一次 SLM #1 close/open 至少 220 s。若不满足，先等待，不启动命令。

…（正文截断，完整证据见来源报告）

## F-20261203-07 1. 离线依据（本轮已完成，未碰设备）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：18
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_retest_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_retest_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/sweep_stepb_budget_offline_20261203.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-06

- 离线预算扫描 `scripts/slm/sweep_stepb_budget_offline_20261203.py`（9/9，`EXIT=0`）：用运行路径几何 `data/model_in_loop_hw/bench_geometry.json`，与 `stage_shape` 同一模型链路，扫迭代数 × 权重。
- 关键结果（目标 40 camera px → 43 model px）：

  | 迭代 | w_u/w_e | cv | flat | EE | 耗时 |
  |---|---|---|---|---|---|
  | 150 | 0.4/0.6（上一轮实验） | 0.610 | 0.328 | 0.00446 | 140 s |
  | **150** | **0.2/0.8（本次选用）** | 0.644 | 0.389 | **0.00589（+32%）** | 111 s |
  | 300 | 0.2/0.8 | 0.454 | 0.423 | 0.00473 | 311 s |
  | 600 | 0.2/0.8 | 0.415 | 0.416 | 0.00427 | 437 s |

- **结论**：EE 本就在目标内（`w_efficiency` 即 `1 − encircled_energy` 的权重，默认 0.6）；延长迭代反而单调降低 EE（150>300>600）。提高 `w_efficiency` 至 0.8、降低 `w_uniformity` 至 0.2 才提升 EE，代价是 cv 略升（0.610→0.644）。选 150 步避免 600 步的多分钟求解。
- **代码改动**：`stage_shape` 的 Step B 求解（纯 CPU/torch）移到 SLM/CCD 打开之前，设备窗口只剩 before/shaped 两次采集；CLI 新增 `--weight-uniformity` / `--weight-efficiency`（默认仍 0.4/0.6）。dry-run 回归待确认。
- 门禁：`ruff check` / `git diff --check` 通过；新脚本 BOM `22 22 22`。

## F-20261203-06 零级中心与曝光复测 + EE 权重实验清单（2026-12-03）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_retest_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_retest_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/sweep_stepb_budget_offline_20261203.py`（正文推断）
- **关联排障条目**：T-device-calibrati-06, T-device-calibrati-01

## 1. 离线依据（本轮已完成，未碰设备）

- 离线预算扫描 `scripts/slm/sweep_stepb_budget_offline_20261203.py`（9/9，`EXIT=0`）：用运行路径几何 `data/model_in_loop_hw/bench_geometry.json`，与 `stage_shape` 同一模型链路，扫迭代数 × 权重。
- 关键结果（目标 40 camera px → 43 model px）：

  | 迭代 | w_u/w_e | cv | flat | EE | 耗时 |
  |---|---|---|---|---|---|
  | 150 | 0.4/0.6（上一轮实验） | 0.610 | 0.328 | 0.00446 | 140 s |
  | **150** | **0.2/0.8（本次选用）** | 0.644 | 0.389 | **0.00589（+32%）** | 111 s |
  | 300 | 0.2/0.8 | 0.454 | 0.423 | 0.00473 | 311 s |
  | 600 | 0.2/0.8 | 0.415 | 0.416 | 0.00427 | 437 s |

- **结论**：EE 本就在目标内（`w_efficiency` 即 `1 − encircled_energy` 的权重，默认 0.6）；延长迭代反而单调降低 EE（150>300>600）。提高 `w_efficiency` 至 0.8、降低 `w_uniformity` 至 0.2 才提升 EE，代价是 cv 略升（0.610→0.644）。选 150 步避免 600 步的多分钟求解。
- **代码改动**：`stage_shape` 的 Step B 求解（纯 CPU/torch）移到 SLM/CCD 打开之前，设备窗口只剩 before/shaped 两次采集；CLI 新增 `--weight-uniformity` / `--weight-efficiency`（默认仍 0.4/0.6）。dry-run 回归待确认。
- 门禁：`ruff check` / `git diff --check` 通过；新脚本 BOM `22 22 22`。

## 2. 设备占用报告（执行前）

- 占用设备：SLM #1 + Daheng MER2-507 CCD。
- 操作：`--stage shape` 一次，采集 before/shaped 两帧并保存相位与 CCD 图。
- **本轮占用显著缩短**：相位求解已在设备打开前完成，SLM #1 只在两次 `shoot` 期间被占用（数秒级，加 settle ≤6 s/帧）。
- 冷却间隔：本会话上次 SLM #1 关闭 `2026-12-03 20:17:28`，距本次远超 220 s。若期间有其他会话开关 SLM #1，须重新确认间隔。
- `.device.lock` 若存在则中止，不杀进程、不绕过锁。

## 3. 实验命令（仅 shape，单次设备打开）

在仓库根目录执行：

```powershell
```

## F-20261203-05 5.1 实际结果（2026-12-03，门控未过）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_rerun_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01

- sweep：`SWEEP_EXIT=0`，55 点，Mono12、0.08 ms，峰值 1014–1888（均 1477，占满量程 25–46%，未饱和），SLM 12:18:04 正常关闭。
- calibrate：`CALIBRATE_EXIT=0`，但 `fit_rms=124.5%`（> 0.10）、`waist_determined=False` → **门控未过**，路线 (b) 未能独立确认。
- `beam_waist_panel_px=262.0` 为 flat-top 默认回显（`waist_model=float(a)=262`），非拟合反演值。
- **排除低 SNR 假设**：SNR 提升 ~40×（峰值 37→1477），joint rel-RMS 反而 104.2%→124.5%。
- **根因 = 模型/物理失配（离线诊断已证伪两条早期推测）**：
  - tilt slope 0.13× 第一性原理预测，但**质心在跟踪、光斑实心**（tiltx cy 2.48 px/2 rad 与 slope 自洽，hollowness 0.90–0.92 稳定）——**不是「质心失联」**。`bench_constants.py` L22-29 记载本 bench naive 公式比实测大 ~17.5×，0.13× 属已知范围。
  - focal scale 35% 分歧是**离线代码 bug，已修（2026-12-03）**：`_fov_ratio_cross_check` 原除 `2592*camera_pixel_m`（整帧，高估 `4096/2592=1.58×`），现改为 `p_fft/camera_pixel_m`；FOV 法 0.9013 vs ramp 0.9231（差 **2.4%**）。回归测试 `tests/ao_shaping/optimizer/wfless/test_focal_crosscheck_fov.py`。`fov_ratio` 只进报告 notes、不进拟合，不影响门控。
  - rel-RMS 124.5% 真正来源：**SLM 在 `create_phase_from_array()` `mod 2π` wrap，模型用 unwrapped 相位**。defocus c=±4 峰值 8 rad > 2π，模型宽响应爆炸到 187.9 camera px vs 实测 16.4（11×），offset 平移无法补偿。
- **收窄系数离线复算（未占设备，脚本 `scripts/slm/diag_calibrate_narrow_coeffs.py`）**：`|c|≤1.0` 时真实 `calibrate_bench_geometry_from_sweep` 给出 `fit_rms=4.6%`（PASS）、`waist_determined=True`、`beam_waist_panel_px=524.0`（**∉[240,270]**）。即收窄系数修复了 rel-RMS 门控（124.5%→4.6%），但完整门控仍因范围检查失败。

…（正文截断，完整证据见来源报告）

## F-20261203-04 3. 重跑 sweep（占 SLM + CCD）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_rerun_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01

```powershell
.\.venv\Scripts\python.exe scripts/slm/model_in_loop_hw_runbook.py --stage sweep --out data/model_in_loop_hw_pupil_20261202 --zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712 --bit-depth 12 --exposure-ms 0.08
```

确认 `SWEEP_EXIT=0`、55 个扫描点、`sweep_records.npz` 落盘，npz 核验
`zernike_radius=262`/`collect_disc=262`/`pupil_center=[1050 712]`，SLM 正常关闭。

## F-20261203-03 1. 六步光路探测（占 SLM + CCD）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_rerun_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01

```powershell
.\.venv\Scripts\python.exe scripts/slm/probe_optical_path_validity.py --session pupil_b_20261203b --pupil-center 1050,712 --defocus-radius 262
```

探测后确认 `PROBE_EXIT=0`、`probe_status=ok`、驱动板未静默回落、`open_mode=memory`、
位深 12、曝光 0.05 ms 峰值未饱和、`closed_normally=true`，记录释放时间。

## F-20261203-02 0. 前置条件（已离线核实）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_rerun_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01

| 项 | 值 | 依据 |
|---|---|---|
| 离线自检 | pytest 28/28, EXIT=0 | 本会话 11:25 运行 |
| 曝光上限 | ceiling 0.1440 ms；last safe 0.0800 ms；saturated 0.1600 ms | `sweep_stage.log` 09:44:31 |
| 本次曝光 | 0.08 ms（=last safe，峰值约 59%） | 0.05 ms 时 1529/4095=37%，线性外推 |
| 驱动板 ID | `22030108`（option `23020027`） | 光学路径记录 20261203_013740Z |
| 设备空闲 | `.device.lock` 空；无 Santec/CCD/python 设备进程（仅 MCP fetch/time） | 本会话检查 |
| SLM #1 间隔 | probe 释放 09:40:12 → sweep 开启 09:44:31（约 240 s，≥220 s） | 历史本次已满足 |

## F-20261203-01 路线 (b) 重跑实验清单（pupil_b_20261203b）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：21
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_b_rerun_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01

> 目的：以 Mono12 + 位深感知饱和判据 + 现场安全高曝光（0.08 ms）重跑 sweep，
> 离线 calibrate 反演 `beam_waist_panel_px`，与路线 (a) 的 262 px 交叉核对。
> 前置状态：runbook 修补已提交到工作树（未 commit），离线 pytest 28/28 通过（EXIT=0），
> CLI 参数 `--bit-depth`（默认 12）/`--exposure-ms`/`--sweep-tilt` 已确认存在。

## 0. 前置条件（已离线核实）

| 项 | 值 | 依据 |
|---|---|---|
| 离线自检 | pytest 28/28, EXIT=0 | 本会话 11:25 运行 |
| 曝光上限 | ceiling 0.1440 ms；last safe 0.0800 ms；saturated 0.1600 ms | `sweep_stage.log` 09:44:31 |
| 本次曝光 | 0.08 ms（=last safe，峰值约 59%） | 0.05 ms 时 1529/4095=37%，线性外推 |
| 驱动板 ID | `22030108`（option `23020027`） | 光学路径记录 20261203_013740Z |
| 设备空闲 | `.device.lock` 空；无 Santec/CCD/python 设备进程（仅 MCP fetch/time） | 本会话检查 |
| SLM #1 间隔 | probe 释放 09:40:12 → sweep 开启 09:44:31（约 240 s，≥220 s） | 历史本次已满足 |

## 1. 六步光路探测（占 SLM + CCD）

```powershell
.\.venv\Scripts\python.exe scripts/slm/probe_optical_path_validity.py --session pupil_b_20261203b --pupil-center 1050,712 --defocus-radius 262
```

探测后确认 `PROBE_EXIT=0`、`probe_status=ok`、驱动板未静默回落、`open_mode=memory`、
位深 12、曝光 0.05 ms 峰值未饱和、`closed_normally=true`，记录释放时间。

## 2. SLM #1 开合间隔 ≥220 s

探测释放后等待 ≥220 s 再开启 sweep（本清单命令按串行手动顺序执行；
若脚本带 `--wait-until-idle`，只保证拿锁，不保证间隔，需加 `--post-acquire-delay-s 210`）。

## 3. 重跑 sweep（占 SLM + CCD）

```powershell
```

## F-20261130-02 8. 自检结果

- **日期**：2026-11-30　**状态**：未标注　**证据密度**：23
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261130_direction_freeze_prereg.md](../../../device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md)
- **设备任务启动脚本**：`scripts/test_hw_window_20261130_axis_route_assert.py`（正文推断）
- **关联排障条目**：待归纳

以下为**实际执行**结果（执行人均为零设备、未申请 `DeviceLock`）。

| 项 | 结果 | 退出码 / 数值 |
|---|---|---|
| 采集脚本 `--self-test` | `issue247 geometry capture self-test: all invariants passed` | 0 |
| 六方向 id plan-only | `skip: requires --execute`；6 id 全识别；`data/debug/_plan_only_w1130` **未创建**（证实零写入） | 0 |
| 方向判读脚本 pytest | `9 passed in 8.09s`（合成帧：全 PASS / 旋转超差 B FAIL / pitch 超差 A FAIL / 缺 r2 not_assessable / 270° 环绕 / 输入目录 sha256 不变 / 仓库外 `--out` / 不可读输入 exit 2 / 常量核对） | 0 |
| 方向判读脚本 ruff | `check` All checks passed；`format --check` 已格式化 | 0 |
| 判读归档实跑（11-20b） | `B=FAIL`（两列夹角 0.229°，fy=180.635°、fx=180.407°，与 88.544° 差 −88.315°，正是当年两轴同向的不可辨识态）；`C=not_assessable`（blaze2d 缺帧）；输入目录 48 文件 SHA256 前后不变 | 1（老数据判 FAIL 属合法） |
| 轴路由脚本 pytest | `17 passed in 8.00s`（合成帧 17 例，含默认窗 = mean±3σ 推导锁定、新窗接受 58.0/59.7 而旧窗拒绝、缺主级 not_assessable、仓库外 `--out`、缺输入 exit 2） | 0 |
| 轴路由归档回归（新窗） | 对 11-28 归档 8 帧重算：`PASS`、`n_frames=8/8`、`axes_seen=['row']`、`pitch ∈ [58.197, 59.374] ⊂ [57.46, 59.80]`、`mean=58.634`、`std(ddof=0)=0.3901`；三条判据 `axes_seen/pitch_window/principal_present` 全 True；归档目录 15 个文件运行前后不变（无新增、无改写） | 0 |
| 全车道 ruff | 4 个 `.py`（两脚本 + 两测试）`check` All checks passed | 0 |
| 编码 / 术语门禁 | 5 个车道文件（预注册 + 两脚本 + 两测试）：UTF-8 无 BOM、CR=0；`transform`/`transform_py` 0 变化行 | 0 命中 |

…（正文截断，完整证据见来源报告）

## F-20261130-01 7. 中止与 not_assessable 处理

- **日期**：2026-11-30　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[hw_window_20261130_direction_freeze_prereg.md](../../../device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md)
- **设备任务启动脚本**：`scripts/test_hw_window_20261130_axis_route_assert.py`（正文推断）
- **关联排障条目**：待归纳

1. P0-a 指纹不一致或缺字段 → 立即中止，不进入采集；结论记为「寻址语义与 11-28 基线不同」，#247 重新打开归因讨论。
2. P0-b 任一帧非行向 / **批量中位数** pitch 出窗 / 主级不可定位 → 中止后续采集，记 `not_assessable`，不重复采集凑通过。单帧越窗只作信息项列出（判门对象是中位数，见 §2 P0-b 判门对象更换说明）。
3. 饱和帧、漂移、曝光档变化 → 按采集脚本既有记录落盘，判读时如实标注，不剔除后当作通过。
4. 缺 `--r2` 或 `--full` → 对应判据 `not_assessable`，总判 false，不宣称方向已冻结。

## F-20261128-03 2) 真机只读 dump（单次打开/释放，只读不调制，目标 < 60 s）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261128_panel_state_dump_prereg.md](../../../device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-10

.venv\Scripts\python.exe scripts\slm\panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120
```

- 需在无其它会话占用 SLM 时执行；脚本自取台面锁，等不到锁退出码 2，设备忙超时退出码 3。
- 执行后核对 `summary.md`：`overall_status`、`slm_released=true`、`residual_processes=0`、`addressing_fingerprint`。
- **跨会话对照用 `addressing_fingerprint`（不是全量 `fingerprint`）**：两次窗口全量指纹因 `displayed_memory`
  16→92 不同，但 `addressing_fingerprint` 均为 `c1a9af41…`（逐位相同）。结果与判读见判定文档 §7.8。

## F-20261128-02 6. 证据布局

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261128_panel_state_dump_prereg.md](../../../device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-device-calibrati-10, T-device-calibrati-01

`<out>/<UTC 戳>/` 含 `panel_state_dump.json`（完整读出 + 逐项 `status`/`value`/`error`）与
`summary.md`（中文，含 fingerprint、`overall_status`、`failed_reads` 计数、addressing 表摘要、
设备占用与释放声明）。退出码：0 核心读全成功 / 1 核心读失败 / 2 等不到台面锁 / 3 设备忙超时。

## F-20261128-01 3. 预检门（离线，先于实验）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261128_panel_state_dump_prereg.md](../../../device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-10

必须全部满足才允许实验：

1. `python scripts/slm/panel_state_dump_20261128.py --help` 退出码 0；
2. 不加 `--execute` 的 dry-run 退出码 0，且**全程不触碰 SDK**（无设备导入、无 `Open`）；
3. `pytest tests/ao_shaping/scripts/test_panel_state_dump_20261128.py --import-mode=importlib -q` 全绿；
4. `ruff check` 四文件 0 失败；
5. 四文件 UTF-8 无 BOM、LF、无 CR；术语门禁 dry-run 对本车道文件 0 命中。

## F-20261127-02 10.6 结论与边界

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[efficiency_match_offaxis_prereg_20261127.md](../../../device-calibration/logs/archive/efficiency_match_offaxis_prereg_20261127.md)
- **设备任务启动脚本**：`scripts/slm/efficiency_match_offaxis_prepare_20261127.py`（正文推断）
- **关联排障条目**：待归纳

- P=32 预注册 `status=ready_for_capture`，`--prepare --period-panel-px 32` 退出码 0，可作为后续离轴采集的放行依据。
- 仍须实验前确认照明是否充满半径 480 圆盘；若实际充满 960×960 方形，方形角上未搬移的零级分量会改变实际背景，需另行预注册方形支撑版本，不得手改本文件。
- 本轮仍为纯离线：未连接/占用 SLM、CCD、激光，未 `git add` / `git commit`。

## F-20261127-01 P=84 历史拒绝记录（默认周期，路径不变）

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[efficiency_match_offaxis_prereg_20261127.md](../../../device-calibration/logs/archive/efficiency_match_offaxis_prereg_20261127.md)
- **设备任务启动脚本**：`scripts/slm/efficiency_match_offaxis_prepare_20261127.py`（正文推断）
- **关联排障条目**：待归纳

.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --self-test
.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --prepare

## F-20261124-02 执行事实附录（采集后追加；不改变上方冻结的门槛或指标）

- **日期**：2026-11-24　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[transfer_geometry_adaptation_prereg_20261124.md](../../../device-calibration/logs/archive/transfer_geometry_adaptation_prereg_20261124.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-device-calibrati-07

- 前置光路探测 `data/debug/optical_path_probe/transfer_geometry_20261124/20261124_031312Z/optical_path_probe.json` 的 `verdict.state=ok`、退出码 0，读取 `cam_bit_depth=12`；曝光 0.05 ms 峰值 2601/4095 未饱和，离焦宽度变化 19.3% / 峰值 21.2%。SLM #1 与 Daheng cam 0 于约 11:13:13–11:15:29 运行探测并正常关闭；其后确认设备锁未持有。
- 训练/验证会话 `20261124_transfer_geometry_v1` 有 `.capture_done`、22 行（10 calibration、6 train、6 validation）、曝光 0.063 ms、相机回读 `Mono8` / 8 bit，ramp/reference `light_check.json` 为 `ok`；设备锁约 11:16:20 取得，11:20:31 采集结束并释放，SLM #1 与 Daheng cam 0 在脚本退出时正常关闭。
- 独立 held-out 会话 `20261124_transfer_geometry_period192_holdout_v1` 有 `.capture_done`、12 行（6 calibration、6 普通 probe），唯一 192 px x/y ± ramp 均存在，曝光 0.063 ms、`Mono8` / 8 bit，`light_check.json` 为 `ok`；设备锁约 11:25:41 取得，11:27:17 采集结束并释放，SLM #1 与 Daheng cam 0 在脚本退出时正常关闭。结束后再次确认设备锁未持有。
- 前置探测的 12-bit 回读与两个 capture 会话的 Mono8/8-bit 采集设置不同；其绝对亮度不作跨会话对比。拟合与 held-out 门使用各自会话内 ramp 位移与预测值，不以亮度作为几何结论。
- 首次 held-out CLI 尝试 `--count 0` 被参数校验拒绝（要求 `count >= 6`），未创建输出目录或打开设备；锁立即释放。正式运行改用 `--count 6`，输出目录此前仍不存在。此为 CLI 限制，未改变 held-out ramp 判据。
- 最终对照产物目录为 `arm_A/` 与 `arm_B/`。初次 `fit_baseline/` / `fit_geometry/` 运行后，聚焦回归发现 capture 内存 manifest 尚无 `split` 键时被 calibration-only 过滤误拒；仅补充“未声明 split 时按历史 calibration 行为处理”的兼容分支后，以同一数据、checkpoint、预算和命令重跑两个变体。`arm_A` / `arm_B` 的 iteration、loss、逐 phase metrics 和 parameters 与初次两个变体逐项一致，非重新挑选结果；`evaluate_geometry.py` 只读取 `arm_A` / `arm_B`。

## F-20261124-01 3. 预检门（每会话独立，拒绝复用）

- **日期**：2026-11-24　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[hw_window_20261124_issue247_cross_session_prereg.md](../../../device-calibration/logs/archive/hw_window_20261124_issue247_cross_session_prereg.md)
- **设备任务启动脚本**：`scripts/slm/issue247_cross_session_capture_20261124.py`（正文推断）
- **关联排障条目**：待归纳

每个会话跑之前由操作者提供**该会话自己的**六步光路预检目录（`--probe-dir`，按 s1/s2/s3 顺序 3 次）。
校验：

- `<probe-dir>/optical_path_probe.json` 存在；
- `verdict.state == "ok"`；`verdict.exit_code`（若存在）== 0；
- 冻结曝光 `0.04 ms` 落在预检解析出的 `ladder_summary.usable_window_ms` 窗口内；
- 探针目录路径与探针文件 SHA-256 在三次会话间**唯一**（拒绝复用）。

## F-20261123-02 7. 计划中的偏差记录（本轮实际做了什么、为什么）

- **日期**：2026-11-23　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261123_issue247_waveform_prereg.md](../../../device-calibration/logs/archive/hw_window_20261123_issue247_waveform_prereg.md)
- **设备任务启动脚本**：`scripts/slm/issue247_geometry_capture_20261120.py`（正文推断）
- **关联排障条目**：T-device-calibrati-08

- 计划 §3 的「离线准备」在本轮是被实现车道完成而非事前完成：采集脚本扩展与分析器
  与探测并行开发，因此 §3.1 的 phase/gray 哈希核验由脚本 self-test 承担（有限差分
  轴向 + blaze≡tilt 相等断言），阈值全部写死在本文件 §4 而未在看过帧之后调整。
- 计划 §4.1 的 `blaze_x/y_±` 因 §3.1 的事实退化为重复性对照。
- **已执行（2026-11-23）**：六步探测 `20261123_051615Z` verdict=`ok` → 采集 60 帧（0 饱和、
  EXIT=0、设备正常释放）→ 离线分析 verdict=`patch_position_specific`（axis/scale/patch 门未过，
  drift/saturation/waveform 门通过）。实测与判据的逐条对照、原始帧独立核验与结论边界见
  `data/debug/hw_window_20261123_issue247_waveform_probe/WAVEFORM_PROBE_REPORT.md` 与
  `docs/dev/agent_notes_20261123.md` §5；本文件判据未回改。

## F-20261123-01 0.1 映射异常已被零设备定位（2026-11-23 原始帧重定位结论）

- **日期**：2026-11-23　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[hw_window_20261123_attribution_prereg.md](../../../device-calibration/logs/archive/hw_window_20261123_attribution_prereg.md)
- **设备任务启动脚本**：`scripts/slm/audit_direction_gate_resolvability_20261123.py`（正文推断）
- **关联排障条目**：T-device-calibrati-02

对 11-23（60 帧）/ 11-21（44 帧）/ 11-21b（60 帧）原始帧重定位（扣 0 级 PSF、ROI 由预测位置导出、
150 px 全峰表）得到：

- **全幅 1D 图样（逐行完全相同，即 fy≡0：ramp_x / grating_x / tilt_x）落在 CCD 列轴**，
  而其位移幅值 = K·N（K=6.344 px/条纹、K×1200=7613、34 瓣 rms 1.06 px）本身与 2f 解析（6.2975）
  和 A 映射（6.4177）一致 ⇒ **错的只是轴向，不是标度**。
- 全幅 1D **y** 族（fy≠0）落列轴正确；全幅 2D `blaze2d` 与局部 patch/ladder 映射正常
  （`blaze2d` 独立复核残差 ≤1.8 px）。
- **11-23 的 `scale_gate.y` fail（0.664）是假象**：`grating_y_p256` 真 ±1 在 **29.4–30.4 px**，
  恰落在 `core_exclude=34.96 px` 盲区内；11-23 记的 88.89 px 是 **±3 级**（3×29.42≈88.3；
  ±2 因 50% 占空比严格为零；±3/±1 强度比 0.094–0.102 ≈ 理论 1/9）。
- ⇒ **A 映射（2D / 局部内容类）可冻结**；**全幅 1D fy≡0 类不得用 A 映射校验**。
- 根因只能落在 SDK/固件 `SLM_Disp_Data`（`libs/SLM_DLL_ver.2.51`，仓库外）或面板 10-bit 内部存储路径
  —— 仓库软件链（生成 L258-530、上传 L1434/L1502-1503、驱动 L1507-1524）已逐段验证 1:1 无转置无重采样
  ⇒ **零设备不可定级**，需设备侧最小判别实验（S1b）。

## F-20261120-01 既有基线失败（非本轮引入）

- **日期**：2026-11-20　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[issue238_issue247_capture_scripts_20261120.md](../../../device-calibration/logs/archive/issue238_issue247_capture_scripts_20261120.md)
- **设备任务启动脚本**：`scripts/slm/issue247_geometry_capture_20261120.py`（正文推断）
- **关联排障条目**：T-device-calibrati-05

- `test_script_repo_root_bootstrap.py` 2 failed：旧脚本 `evaluate_multiplicative_gain_b.py` parents 深度、`issue247_capture_tilt_20261117.py` 硬编码机器路径。
- `test_cli_argv_binding` / `test_probe_flags` 2 failed：HEAD census 漂移，属 #251 范围。
- `pytest tests/ao_shaping/scripts -q` 本机挂起（>900 s 被 SIGTERM），已改定点用例，勿再整目录跑。

## F-20261119-07 结论 12：目标形状配对采集完成，现场几何验证的统计量判断错了（argmax → 能量质心）

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261119.md](../../../device-calibration/logs/daily/20261119.md)
- **设备任务启动脚本**：`scripts/slm/issue238_gray_phase_probes.py`（正文推断）
- **关联排障条目**：T-device-calibrati-07, T-device-calibrati-01, T-device-calibrati-03

- **设备占用/释放**：Santec SLM #1（1064 nm，memory）+ Daheng CCD #0（`FJB24112232`），1064 nm 激光由用户现场开启、脚本只读光斑不控制激光；单进程无并行；`21:36:06→21:38:09 CST`；`validate --ccd-check` 退出码 0，`21:38:04` SLM `close()` 成功、相机释放、wrapper `finally` 释放锁（`data/device_lock.json` 已不存在）、无残留采集进程。
- **采集落盘**：`data/experiments/hw_window_20261119/validate_pairs`，6 条 manifest 记录（`square_seed` + 2 block 的 A1/B + `square_final`），全 12-bit / 0.08 ms / 无饱和（`saturation_pixels=0`）。config 与预注册 §3 逐项一致：`checkpoint_sha256=44e7ebf1…`、`zero_xy=[1226,1105]`、`target_xy=[1228,988]`、`period=64`、`side=80`、`window_span=220`、`window_step=2`、`zero_radius=0`、`bit_depth=12`、`abba=false`、`acceptance=sequential_ccd`。
- **配对指标（仅记录，未评分）**：`square_seed` cv=0.3271 / ee_roi=0.1391 / target_pearson=0.3894；`square_final` cv=0.1728 / ee_roi=0.1241 / target_pearson=0.3052。**CV 下降但 ee_roi 与 target_pearson 同时下降**，评分时须如实并列报告，不得只取 CV。
- **现场几何验证：我预注册的 argmax 判据不成立（判据统计量选错，不是数据不达标）**。预注册 §3 写的是「目标亮斑 argmax 落在 (1228,988)±10 px」。实测 argmax 距预测：seed 12.0/15.8/14.2 px、final 31.4/39.7/20.0 px，按字面超标。但同一批帧的能量质心（floor=14.9375 扣除后）：
  - 目标盘（r≤45 @ 预测中心）质心 seed `(1229.6,983.5)/(1229.7,983.5)/(1229.5,983.9)` → 距预测 **4.4–4.8 px**；final `(1228.2,985.7)/(1227.7,986.0)/(1228.1,986.4)` → **1.6–2.3 px**。
  - 在 model `core` mask（1332 px）上取质心同结论：seed d≈4.4–4.8 px、final d≈1.5–2.0 px。
  - **稳健性**：质心随窗口半径 r=20/30/40/60/80 完全稳定（都在预测 ±5 px 内）；只有 r=120 才被零级拖到 y≈1018，说明目标与零级分离充分。

…（正文截断，完整证据见来源报告）

## F-20261119-06 结论 11：P=32/48 周期扫描（run4）已采集并完成离线拟合（判读见 issue238 采集计划 §6.5）

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261119.md](../../../device-calibration/logs/daily/20261119.md)
- **设备任务启动脚本**：`scripts/slm/issue238_gray_phase_probes.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-03, T-device-calibrati-07

- **修复后重跑**：`data/experiments/issue238_binary_phase_20261119/run4_period_sweep/`（全新目录，不复用 run3）。`lock_mode="segment"` —— 窗口不持锁，`period32`/`period48` 子段各自 acquire/release，段间真实冷却 200 s（`window.json` 的 `cooldowns[].holder_samples` 全为 null）。窗口 `WINDOW_EXIT=0`，两段均 `status=ok`。
- **设备占用/释放**：Santec SLM #1（1064 nm，memory）+ Daheng CCD #0；`11:30:21Z` 起，`period32` 于 `11:51:21Z` 释放、`period48` 于 `12:18:39Z` 释放。两段 `release.json` 均 `slm_flat_gray0=ok / slm_closed=ok / cam_closed=ok / lock_released=ok / error=null`。窗口结束后独立复核 `DeviceLock.default().holder()=None`（`12:19:13Z`），`released.json` `final_state.status=free`、`holder=null`（`12:18:40Z`），无 issue238 残留进程。
- **数据量**：两段各 `969` 帧（`960 binary` + `9 flat` 曝光 bracket），`n_patterns=51`、`bit_depth` 断言 12/12、`error` 无。
- **period32**：bracket 4 档全可用（0.02/0.04/0.08/0.16 ms → 峰值 607/1039/1791/3506），选 `0.08 ms`；0 饱和数据帧。耗时 1259.9 s。
- **period48**：bracket `0.16 ms` 档（`flat`, index=3）峰值 4095、**64 像素饱和**，按 `analysis_policy`「only unsaturated bracket steps are usable」判 `usable=false` 排除；选 `0.08 ms`（峰值 2496）承载正式数据，**960 binary 帧全部无饱和**，故**不触发中止**、按设计完成。耗时 1438.7 s。
- **2π 口径**：`optical_path_record.json` 保留 `two_pi_grayscale=993`（设备物理 2π 回读）与编码 `g_ref=1023` 的区分；`summary.json` 记 `device_two_pi_gray_readback=993`、`g_ref=1023`、`two_pi_gray_true="pending offline fit"`。符合 `two_pi_grayscale_source_decision_20261119.md`。

…（正文截断，完整证据见来源报告）

## F-20261119-05 结论 8：32 px 二值光栅尝试（run2）— SLM USB 中止、部分数据退化（离线判读 + 中止记录）

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[20261119.md](../../../device-calibration/logs/daily/20261119.md)
- **设备任务启动脚本**：`scripts/slm/issue238_gray_phase_probes.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-03, T-device-calibrati-07

- **设备占用/释放**：SLM #1 + CCD #0 + 1064 nm 激光，单进程；run2 于 11:35 起采，至第 725/969 帧（gray 0..928）时 SLM 写入报 `SantecError: 写入相位数据到内存#41失败（错误码 -10032, USB其他错误）` 中止（耗时 529 s）。finally 已执行：SLM 关闭 ok / 相机关闭 ok / 锁释放 ok，平场归零失败（同 USB 错误）；`release.json.error` 已记录，无残留进程。此后未再占用设备。
- **曝光选点缺陷（已修，须记住）**：原 `choose_exposure` 取「最亮不饱和」档，贴 0.9 饱和度线零裕度——bracket 0.16 ms 峰值 3519 判不饱和，正式平场重拍 3712、6 像素越线。改为在「峰值 ≤ 0.7×满量程」的可用档里取最亮（`PREFERRED_PEAK_FRACTION=0.7`），留激光暖机/热点漂移裕度；配 4 项单测。任何新采集不得再选贴饱和线的档。
- **部分数据退化、结论不成立**：run2 只到 gray=928，缺 936..1023（±1 各自极小 ~951/981 与 2π 回归段）。`fit_partial.json` 给出 +1/−1 顶点都被钉在 928.0（数据边缘）、折叠 916 [916,928]（较 run1 低 ≈46 灰度）——边缘受限、明确退化。故 **32 px 未收紧 g₂π，工作值仍取 run1 = 964 ±13**。
- **下一步（需健康设备会话，非本轮）**：`--period-px 32 --frames-per-level 20` 重跑**完整**序列覆盖到 1023；开跑前先 fresh open + 状态/读写自检，-10032 若复现按已知假死流程手动重启控制器，不反复重试。计划见 `issue238_binary_gray_capture_plan_20261119.md` §6.1。

## F-20261119-04 4.1 `data/experiments/transfer_window_20261119/`

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-06

- `window.json`：`created_at 2026-11-19T07:05:15Z`；`segments=[k4]`（`extra.segments` 原为
  `k4 light none`）；`stopped_after="k4"`、`all_ok=false`。
- `segments/k4.log`：子段 `exit_code=1`、`duration_s=2.0`、`out_exists=false`；报错
  `ValueError: 目标边长 1200 px 超出采样窗能容纳的 424 px（半跨 220 px，两侧各留 8 px）`。
- 结论：**k4 未成**（`config.validate()` 阶段被参数门挡下，未打开 SLM/CCD，未生成数据）；
  `light`/`none` 因"任一段非零即停止"**未执行**。
- `released.json`：`released_at 2026-11-19T07:05:44Z`、`lock_released=true`、`error=null`、
  `holder=null` —— 锁正常释放。本目录不可复用。

## F-20261119-03 4. 最近失败/部分执行的证据复盘（离线核对）

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-06

两次尝试**都没有采到任何有效数据**，设备均已正常释放。

### 4.1 `data/experiments/transfer_window_20261119/`

- `window.json`：`created_at 2026-11-19T07:05:15Z`；`segments=[k4]`（`extra.segments` 原为
  `k4 light none`）；`stopped_after="k4"`、`all_ok=false`。
- `segments/k4.log`：子段 `exit_code=1`、`duration_s=2.0`、`out_exists=false`；报错
  `ValueError: 目标边长 1200 px 超出采样窗能容纳的 424 px（半跨 220 px，两侧各留 8 px）`。
- 结论：**k4 未成**（`config.validate()` 阶段被参数门挡下，未打开 SLM/CCD，未生成数据）；
  `light`/`none` 因"任一段非零即停止"**未执行**。
- `released.json`：`released_at 2026-11-19T07:05:44Z`、`lock_released=true`、`error=null`、
  `holder=null` —— 锁正常释放。本目录不可复用。

### 4.2 `data/experiments/issue238_binary_phase_20261119/run3_period_sweep/`

- `window.json`：`created_at 2026-11-19T07:28:35Z`；`segments=[period32]`（`extra.periods_px`
  原为 `[32,48]`）；`stopped_after="period32"`、`all_ok=false`。
- `segments/period32.log`：`--wait-until-idle 0`；子段打印
  `bench device lock occupied by LockHolder(pid=1005084, ...)` 后
  `ERROR: bench device lock stayed busy; refusing to start`；`exit_code=2`、
  `duration_s=0.4`、`out_exists=false`。
- 结论：**period32 未成**（子段与父窗口抢同一把 bench 锁，0.4 s 内拒绝启动；**未开
  SLM/CCD、未采一帧**）；`period48` 因停止策略**未执行**。这**不是** USB `-10032` 的复现。
- `released.json`：`released_at 2026-11-19T07:29:04Z`、`lock_released=true`、`error=null`、
  `holder=null` —— 锁正常释放。本目录不可复用。
- 修复已落盘（`_window.py` 新增 `lock_mode="segment"`，`run_issue238...py` 显式传入），

…（正文截断，完整证据见来源报告）

## F-20261119-02 3. 已知坑（务必逐条确认）

- **日期**：2026-11-19　**状态**：已修复　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-01, T-device-calibrati-06

| 坑 | 现象 / 根因 | 规避 |
|---|---|---|
| `--side 1200` 超窗 | 11-19 `transfer_window_20261119/segments/k4.log`：`ValueError: 目标边长 1200 px 超出采样窗能容纳的 424 px（半跨 220 px，两侧各留 8 px）`；`config.validate()` 阶段失败，未开设备 | `--side` 设 ≤424（预注册 §4 已写死）；S1 前修正 |
| 背对背 SLM 假死 | 连续 open/close 触发 `ReadSU=-1000` / `Open=-10002`，需手动重启，当日不再续 | 窗口脚本 `--cooldown-s ≥200`（默认 200）；单进程占用，不并行第二设备进程 |
| `floor=0` 不合规 | 历史 replay 把背景 floor 取 0，预注册 §2.2 明确禁止 | 当次同曝光暗场实测 floor，来源/时间戳填 §3 |
| D2/D1 门控段本窗口不跑 | S7（#247 零级闭环，D2 未放行）、S5/S6（P3/P4 探针，D1 未放行）在预注册 §1 明令不执行 | 命令清单里没有这些段，不要临时加 |
| #238 父子互锁（已修复，已重签） | 旧 run3：父窗口持锁 + 子段 `--wait-until-idle 0`（=被占立即失败）→ 0.4 s 拒绝启动；新版本改 `lock_mode="segment"`，父不持锁、子自取自放 | 确认 `lock_mode="segment"` 生效且 `--wait-until-idle >0`；哈希已按 §0.3 重签，执行前再复核 |
| 窗口/子段目录不可复用 | `run_session` 与窗口都用 `exist_ok=False`，空目录也会挡住干净重跑 | 每次换全新目录；证据只写 `<window>/segments/`，不预建子段 `--out` |
| 复制来源不明 dataset | 计划要求"光路未动的最新 full run"，旧轴失配会话未必是最新 | 见 §3 路径检查；冻结前核对 `manifest.json` 与 provenance |
| S0 无 `--execute` 闸门 | 探针脚本启动即开设备，只能靠授权 + `--wait-until-idle` 控制 | 只在授权后运行，退出非 0 即止步；读回 `optical_path_record.json` |

---

## F-20261119-01 S0 — 六步光路探测 + 曝光标定（必跑，前置门禁）

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-device-calibrati-06, T-device-calibrati-01

> `probe_optical_path_validity.py` **没有 `--execute` 开关**：脚本一旦启动就会开设备，
> 它靠 `--wait-until-idle` 做占用等待，且整段探测期间握锁，`finally` 释放后写
> `optical_path_record.json`。**因此本段不可 dry-run**；只可在已获用户授权、设备空闲时运行。
> 退出码 0 = `ok`，非 0 = `low_snr` / `weak_path` / `no_response`，任一非 0 即止步。
> 现场按需覆盖 `--exposures`（历史默认阶梯已不反映当前光通量，必须现场重新定档）与
> `--bit-depth 12`、`--slm-wavelength`；`--session` 用本窗口唯一值。

```powershell
& $PY scripts/slm/probe_optical_path_validity.py `
  --exposures <EXPOSURE_LADDER_MS_CSV> `
  --defocus-amps <DEFOCUS_AMPS_RAD_CSV> `
  --slm-number <SLM_NUMBER> --slm-wavelength <SLM_WAVELENGTH_NM> `
  --cam-type <CAM_TYPE> --cam-id <CAM_ID> --bit-depth 12 `
  --wait-until-idle <WAIT_IDLE_S> `
  --out-root <OPTICAL_PROBE_OUT_ROOT> --session <WINDOW_RUN_ID> `
  --frames <PROBE_FRAMES> --settle-s <PROBE_SETTLE_S>

