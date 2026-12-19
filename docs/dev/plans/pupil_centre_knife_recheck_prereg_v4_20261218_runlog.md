# 光瞳中心刀口复测 v4 运行记录（2026-12-18 至 2026-12-19，实机）

> **GitHub issue**: #267（旋转后光瞳中心刀口复测） — 本文是该预注册 v4 的**运行记录附件**。
> **冻结文件**: `docs/dev/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md`（SHA256 `ca90a140…e1ed88`）逐字未改；本文不改动任何冻结常数、判据或扫描设计。
> **设备声明**: SLM #1（Santec，1064 nm）+ 大恒 CCD（cam_id 0）；用户 2026-12-18 放行，操作者 `user:unsupervised-night-2026-12-18`。

## 1. 前置门禁：全部通过

| 门 | 结果 |
|---|---|
| 光路六步探测（当场重做） | `probe_status=ok`，记录 `data/debug/optical_path_probe/pupil_knife_v4_20261218/20261218_053105Z/optical_path_record.json` |
| P1 预注册已冻结、§8 全行已批准 | OK（`check_prereg_frozen`） |
| P2 原始单帧留存决策已给出 | OK（§8 不再是「未决定」） |
| P3 `--device-released` | OK |
| P6 平场参考 0.031 ms | 峰值 **3221**，饱和像素 **0**，落在 `[2050,3450]` 内 → **通过** |
| 设备释放 | `device_release.json`：`slm_closed` / `camera_closed` / `lock_released` 全 true |

输出目录：`data/debug/pupil_knife_v4_20261218/device_20261218_053838Z/`（`config.json` 冻结全部 v4 常数；`references/flat_start.npy`、`tilt_reference_x.npy`、`tilt_reference_y.npy` 均已落盘；两轴一阶参考相位的峰值与位移数值见 `manifest.json`）。

## 2. 中止点

平场与两轴一阶参考相位均已采到并落盘，随后在**进入任何扫描点之前**硬中止（退出码 1，`manifest.json` 的 `finished` 为空，`frames/` 目录为空）。

运行日志给出的中止原因（逐字引用）：

```
ERROR | __main__:run_device:1122 - v4 设备采集失败：锁曝光扫描帧饱和：saturated_px=4 > 0，禁止 retake/降曝光续采
```

即：曝光被冻结在 `0.031 ms`（`config.json`：`exposure_locked=true`、`retake_policy=forbidden_single_read_hard_stop_on_saturation`），进入扫描后某一帧出现 4 个饱和像素即硬停。按冻结规则**不**调整曝光、**不**补采、**不**改阈值。

可核对的读数（`manifest.json`）：

- 平场 `flat_start`：峰值 3221、饱和 0、背景扣除后总能量 833493（中值背景 15）。
- 一阶参考 X：一阶峰 (1510.57, 1167.52)，相对零级位移 237.69 px（≥150 px，`shift_ok=true`）。
- 一阶参考 Y：一阶峰 (1265.29, 1394.26)，相对零级位移 234.38 px（`shift_ok=true`）。
- `manifest.json` 的 `error` 逐字为上述 `RuntimeError`；`finished` 为空，说明进程未走完清单收尾。

平场峰值 3221 距满量程 4095 尚有 21% 余量；刀口半平面覆盖光瞳后，未遮挡侧的能量相对平场被集中，扫描帧峰值可以越过满量程——这正是该 retake 策略要在第一帧就拦下的情形。

## 3. 结果与判定

- **本轮无 v4 扫描数据**，G1′–G6′ 与 V1–V8 全部无法判定；不存在任何可判为通过或失败的门。
- 现有光瞳几何的冲突**仍然未解**：冻结 `(1050.0, 712.5) / R=262` 与 2026-12-16/17 刀口证据（`R≈235`、中心 `(1016–1038, ~700–718)`）不一致。本文只记录冲突存在，**不**用任一方改写另一方。
- 若要重跑，需要先在冻结框架之外**另立**一条决策（例如：提高预注册里的曝光上限需要新预注册并重新批准，或在预注册里给出曝光二分预调规则）。本文件不提出、也不执行任何这样的改动。

## 4. 产物

- 运行日志：`data/debug/pupil_knife_v4_20261218/device_20261218_053838Z/pupil_knife_v4_device_ready_run.log`
- 冻结常数：同目录 `config.json`；清单：同目录 `manifest.json`（`finished` 为空，进程未正常收尾）
- 参考帧：同目录 `references/*.npy`
- 设备释放：同目录 `device_release.json`（`slm_closed` / `camera_closed` / `lock_released` 全 true）
- 探测记录：`data/debug/optical_path_probe/pupil_knife_v4_20261218/20261218_053105Z/`

---

## 5. 第二轮：低曝光重做（0.025 ms，P2 设备实验）

> 本段记录首轮中止（§2）之后的第二次机上采集。**冻结文件仍未改动**（SHA256 同上），
> 本轮只按既定低曝光重做方案把冻结扫描曝光由 `0.031 ms` 替换为 `0.025 ms`
> （P1 预检第 7 轮通过后选定，见 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`）；
> 门控 G1′–G6′、V1–V8、§3.1 中止条件逐字未改。

输出目录：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`。
`manifest.json`：`started=2026-12-18T19:03:57`，`experiment.experiment_exposure_ms=0.025`，`exposure.scan_exposure_locked=true`，
`exposure.retake_policy=forbidden_single_read_hard_stop_on_saturation`。

### 5.1 前置门禁（全部通过）

| 门 | 结果 |
|---|---|
| 光路六步探测 | `probe_status=ok`（`data/debug/optical_path_probe/pupil_knife_v4_20261218/20261218_053105Z/optical_path_record.json`） |
| P1 预注册已冻结、§8 已批准 | OK（`prereg.ok=true`，`frozen_annotated=true`，`retention_undecided=false`） |
| `--device-released` | OK |
| P6 平场检查 0.025 ms | 峰值 **2996**、饱和像素 **0**、落在 `[2000,3600]` 内 → **通过**（`exposure.saturated_px_final=0`） |
| 两轴一阶峰位移 | X 239.2 px、Y 235.8 px，均 ≥150 px（`shift_ok=true`） |

### 5.2 中止点与原因

平场、两轴一阶参考相位均已落盘，随后进入 X 轴扫描。**X 轴采到第 192 点（index 0–191，
共 192 点，`sweep_x` 与 `sweep_x_h32/h96/h160`、`var_x` 均同步）后**，在写入第 192 点相位时中止
（退出码 2，`manifest.json` 的 `finished` 为空）。运行日志给出的中止原因（逐字引用）：

```
ERROR | ke_v4_device_ready_experiment:run_device:1122 - v4 设备采集失败：写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)
```

即：**不是饱和中止**，而是 SLM 驱动板在写入内部内存槽 #30 相位时返回 `-10032（USB其他错误）`。
设备已按 finally 路径干净释放（`device_release.json`：`slm_closed`/`camera_closed`/`lock_released` 全 true）。

### 5.3 关键核对：本轮无饱和（与首轮相反）

扫描帧在 `_capture_axis_sweep_v4` 中按 64 帧平均后以 **×16 标度**存为 uint16
（`mean_u16 = rint(mean_frame*16)`），因此**核对饱和时必须以 `stored >= 65520` 判 `mean_frame >= 4095`**，
不能拿存储值与 4095 直接比较（那是 16 倍误差，会把所有帧误判为饱和）。按正确口径：

- 192 个均值帧中，`mean_frame >= 4095`（满量程）的帧数 = **0**；
- 均值帧峰值（counts）范围 **508–2982**，全部低于平场峰值 2996 与软上限 3200；
- 单帧层面：`grab_locked_exposure_frame` 对每一帧逐张检查，任一帧 `saturated_px != 0` 即硬停；
  本轮跑完 192 点 × 64 帧 = 12288 次读取**未出现一次**饱和中止。

结论：**0.025 ms 低曝光重做达到了消除首轮饱和的目的**——首轮 0.031 ms 在进入扫描时即因
`saturated_px=4>0` 硬停，本轮 0.025 ms 全程无饱和。本轮中止纯属 SLM 驱动板 USB 通信故障。

### 5.4 数据完整性（供后续分析）

- 总能量守恒：`sweep_x_h160_0000` 与 `flat_start` 的（背景扣除后）总能量比 = **0.9975**，
  未遮挡侧能量被集中到 +1 级而非倍增，符合刀口几何预期。
- X 轴扫描进度：`sweep_x` 覆盖 index 0–191（edge 从 288 到 1816 面板 px），**未到第 243 点终点**
  （`sweep_x = [288.0, 2224.0, 8.0]`，N=243）；Y 轴 0 点（未开始）。
- `sweep_x_h{h}_*` 为 `sweep_x_*` 的同帧副本（`_link_or_copy`），窗口能量按各半宽在整帧上计算，
  不是独立采集——与设计一致。

### 5.5 结果与判定

- **本轮 v4 扫描数据不完整**（X 轴 192/243、Y 轴 0/243），G1′–G6′ 与 V1–V8 **无法判定**；
  不存在任何可判为通过或失败的门。
- 现有光瞳几何的冲突**仍然未解**（同 §3 第二行），本文只记录，不改写任一方。
- **设备现状**：中止后 23:12 复测 SLM，`Santec.open()` 返回
  `SantecError 无法打开SLM #1 (错误码: -10002, 未找到USB设备，请检查设备电源和连接)`——
  驱动板已从 USB 枚举中消失。这与当日 P1 第 6 轮（驱动板不应答，仅回选板 ID）为**同类间歇性故障**；
  上次经控制器断电重置后恢复（P1 第 7 轮通过并完成本轮 192 点），本轮再次出现。
  重跑需先**人工断电重置 SLM 控制器**并重新过 P1 预检，属新的设备处置决策，本轮不执行。

## 6. 第三轮：缺口补采与完整序列合并判定（2026-12-19）

> 本节记录 §5 中止之后的缺口补采与离线合并判定。**冻结文件仍未改动**（SHA256 同上），G1′–G6′、V1–V8、阈值与 200 s 背靠背硬下限均未改。用户已重置 SLM 控制器并放行设备；用已通过机上等价性验证的优化采集循环只补 §5 缺失的 X 轴全局索引 192–242（51 点）与 Y 轴 0–242（243 点），随后在完整 243+243 序列上调用冻结 `evaluate_v4`。

输出目录：`data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z/`。
`manifest.json`：`started=2026-12-19T15:44:31+0800`，`experiment.kind=v4_resume_gap_optimized_capture`，`experiment.prereg_exposure_ms_frozen=0.031`，`experiment.experiment_exposure_ms=0.025`，`method.zero_leak_subtracted=false`、`method.gates_judged=false`；`finished=null`、`error="TypeError: float() argument must be a string or a real number, not 'dict'"`（见 §6.3）。

### 6.1 前置门禁与 P1 预检路径说明

| 门 | 结果 |
|---|---|
| 光路六步探测（本轮重做） | `probe_status=ok`（`data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`），`closed_normally=true`，建议曝光 `0.05 ms`，由 P1 覆盖为 `0.025 ms` |
| 优化采集机上等价性验证 | PASS（`data/debug/pupil_knife_v4_equivcheck_20261219T060856Z/`，8 点×64 帧逐位等价，设备干净释放） |
| `--device-released` | OK |
| 新会话平场检查 `0.025 ms` | 峰值 **2966**、饱和像素 **0**、`flat_bg=15`、`flat_total=2570212` → **通过** |
| 两轴一阶参考位移 | X 238.8515 px、Y 236.9206 px，均 ≥150 px（`shift_ok=true`） |
| 台架锁与空等 | 2026-12-19T15:48:46 取得 `bench.lock`，持锁空等 210 s（`--post-acquire-delay-s 210`），15:52:17 打开设备，15:52:23 开始采集 |

**P1 预检路径说明**：采集命令 `--p1-probe` 与 `manifest.experiment.p1_probe` 指向 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`（sha256 `1d70467dfe97…bfd47b74`，12-18 18:53:25–18:57:15，`flat_peak=2894`、`scan_x_first_peak=1960`、`pass=true`、推荐 `0.025 ms`）。采集前紧邻实际运行的预检是 `P1_probe_v8/probe_exposure_plan.json`（sha256 `f5dd5f069148…eae45c`，12-19 15:44:15–15:48:18，`flat_peak=2967`、饱和 `0`、`scan_x_first_peak=1782`、`pass=true`、推荐 `0.025 ms`）。两者均以 `0.025 ms` 通过，曝光决策一致；此处如实注明路径不一致，**原始 `manifest.json` 保持原样未改写**。

### 6.2 缺口段采集与设备释放

- 缺口段：X 轴全局索引 192..242（51 点，坐标 1824.0..2224.0）、Y 轴全局索引 0..242（243 点，坐标 -49.5..1886.5）；每点 64 帧、`0.025 ms`，只使用均值帧。运行自身不调用 `evaluate_v4`、不判门控。
- X 轴用时 433.6 s（15:59:37 完成），Y 轴用时 2190.6 s（16:36:07 完成）；X 轴局部索引重映射为全局 `i+192`，重映射 255 个文件，帧目录保留原始文件未删除（含 h 窗硬链接副本与 var 帧）。
- `device_release.json`：16:36:08+0800 释放，`slm_opened/closed`、`camera_opened/closed`、`lock_acquired/released` 全为 true。
- 帧完整性：X 基础均值帧 `sweep_x_0192..0242` 51 个、Y 基础均值帧 `sweep_y_0000..0242` 243 个全部落盘无缺口；饱和像素统计 X/Y 均为 `0`，存储均值帧最大 uint16 值 X `44757`、Y `34445`（标度 16，未饱和）。

### 6.3 采集收尾 TypeError 与离线后处理修复

Y 轴采集完成后，采集脚本在收尾构造剖面时把归一化零级泄漏字典 `leak_norm` 当作标量传给 `subtract_zero_leak`，抛出 `TypeError`；`manifest.finished=null`。该错误发生于所有采集帧落盘、设备经 `finally` 干净释放之后，属纯后处理脚本缺陷，不影响任何已保存帧。

修复：取值改为 `leak_norm["axes"][axis][str(h)]["leak_norm"]`。不重采、不设备重跑；用修复后的离线后处理脚本从已保存均值帧重建新会话剖面，写出 `postprocess_record.json`（`n_frames_x=51`、`n_frames_y=243`、`saturated_px_total={"x":0,"y":0}`、`max_stored_u16={"x":44757,"y":34445}`）与 `pupil_knife_v4_profiles.json`。

### 6.4 两会话合并口径

- 旧段：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`，X 轴 0..191（192 点），Y 轴 0 点；manifest sha256 `26fdd905d02421b3bd0719c8a91987149eb86f7d5c73842d377bc73cab337d6e`。旧会话一级峰参考位 X `(1512.022, 1168.753)`、Y `(1266.176, 1394.685)`，平场峰值 `2996`，折叠位移 X `239.2210`、Y `235.7842`。
- 新段：`device_20261219T074425Z/`，X 轴 192..242（51 点），Y 轴 0..242（243 点）；manifest sha256 `5b7ec9d06ff2a91a0f18fa31ff6acc728c03582a098157e6789aae900cb8c6cf`。
- 合并：X 轴 = 旧 0..191 + 新 192..242；Y 轴 = 新 0..242。两段各自用本会话参考帧、一级峰位、零级泄漏与归一尺度，`E_norm` 直接拼接；不跨会话混用、不跨会话重采窗口、不使用方差帧；V1 反射信息按保守组合（X 轴位移取两会话较小值 `238.8515`、平场零级峰取较大值 `2996`；Y 轴用新会话 `236.9206` / `2966`）。
- 合并边界 X 191→192：新首点/旧末点比为 0.1884/0.2793/0.3718、新段均值/旧段末 50 点均值为 0.1718/0.2695/0.3646（h=32/96/160），两会话 X 轴总能量均值比为 1.0021；差异主要来自两会话零级泄漏扣除尺度不同（旧 X `{32:21224.41, 96:216333.48, 160:544980.66}`、新 X `{32:4295.48, 96:63306.54, 160:209797.33}`），非采集帧错位；按冻结协议不跨会话重标定，原样进入完整序列判定。

### 6.5 冻结判定结果（完整 243+243 序列）

在合并完整序列上调用冻结 `evaluate_v4`（`criteria_source=frozen_evaluate_v4_unchanged`、`criteria_version=pupil-centre-knife-recheck-v4-prereg-20261217`）：

| 门控 | 结果 |
|---|---|
| G1′（模型化平台残差） | **False** |
| G2（每 W 采样数） | True |
| G3（多半宽） | True |
| G4（零级泄漏已扣） | True |
| G5（同窗同曝光同帧数） | True |
| G6′（中心可辨识） | **False** |
| `design_pass` / `criteria_judged` / `passed` | False / False / False |
| `verdict` | **`DESIGN_GATE_FAILED_V4`** |

按冻结实现，`design_pass=False` 时早退，不调用 `evaluate_v2`，因此 V1–V8 **未判**（不是 V1–V8 失败）。

窗口诊断：X 轴 h32/96/160 三窗几何覆盖（近侧 2W、远侧 3W）均为 False，`plateau_rms_frac=0.0769/0.0757/0.1451` 均超 `0.05` 阈值，`W_rel=-0.261/-0.388/-0.471`，`se_ok`、`w_ok`、`g6_ok` 均 False；Y 轴 h32/96/160 几何覆盖为 True，但 `platform_res_ok`、`w_ok`、`g6_ok` 均为 False（`W_rel=+0.591/+0.541/+0.544`）。联合拟合 `base`（G6′）：`R=377.19`、`s=250.0`、`cx=(905.45, 737.90)`、`corr_Rs=-0.9889`、`se_R=132.68`、`rms_frac=0.0730`；`gain2`（G1′平台残差）：`R=50.02`、`s=237.76`、`cx=(1132.0, 654.37)`、`corr_Rs=-0.999982`、`se_R=18497.9`、`rms_frac=0.0590`——两种模型均呈强 R–s 参数简并。

诊断稳健性复算（修正零级泄漏估计：旧 X `{32:289.37, 96:2949.47, 160:7430.22}`、新 X `{32:63.95, 96:942.52, 160:3123.50}`、新 Y `{32:176.78, 96:917.41, 160:2535.89}`，**仅诊断、不替换冻结口径**）仍得 `G1′=False`、`G6′=False`、`verdict=DESIGN_GATE_FAILED_V4`，失败结论对零级泄漏口径稳健，不构成翻案依据。

### 6.6 结果

- 缺口补采与合并判定按冻结协议完成；完整 243+243 序列冻结判定为 **`DESIGN_GATE_FAILED_V4`**（`G1′=False`、`G6′=False`，`G2–G5=True`，`design_pass=False`，`criteria_judged=False`，`passed=False`，V1–V8 未判）。
- 正式报告：`report/shape_trials/pupil_knife_v4_resume_gap_20261219/README.md`；合并结果：`data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_analysis.json` 与 `merged_full_sequence_profiles.json`。
- 本轮未改冻结门控/阈值、未降低 200 s 硬下限、未跨会话混用参考口径、未删帧、未重采；设备于 16:36:08 干净释放。
