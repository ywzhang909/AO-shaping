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
