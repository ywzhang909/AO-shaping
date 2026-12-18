# 光瞳中心刀口复测 v4 运行记录（2026-12-18，实机）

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
