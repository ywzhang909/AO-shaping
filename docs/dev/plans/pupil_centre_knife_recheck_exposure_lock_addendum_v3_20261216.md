# 旋转后光瞳中心刀口复测 v3 曝光/重取冻结附文件（2026-12-16，已冻结）

> **GitHub issue**: #267（旋转后光瞳中心刀口复测） — 本附文件只修订 v3 的曝光预调与扫描期重取策略，采集目的不变。
> **kind**: data-collection
> **采集目的**：在不放宽 v3 冻结门与判据的前提下，修正首次采集因 retake 改曝光而中止的执行路径，使两轴能在同一曝光下完成刀口扫描。
> **门禁**：先预调并锁定单一不饱和曝光，再进入扫描；扫描期不改曝光、不 retake；首帧饱和即硬停。判据在采集前冻结，事后不放宽。
> **设备声明**：未来重跑将占用 SLM #1 / Daheng CCD / 激光；本附文件本身不授权开设备。当前 #268 零级抑制配对采集占用设备，必须等其释放并由用户再次人工放行。

状态：**已冻结（2026-12-16，用户裁定“先调曝光再锁曝光”）**。本文件是新增附文件，不修改已冻结的 v3/v2 预注册原文。

## 0. 与前序文件的关系

- v3 预注册 `pupil_centre_knife_recheck_prereg_v3_20261215.md`（SHA256 `4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63`）保持不变。
- v2 预注册 `pupil_centre_knife_recheck_prereg_v2_20261214.md`（SHA256 `efb8157cd19e6b8c82fa4ebf44611d81080d6eb6b1821f0a22a2ad575053cbff`）保持不变；V1–V8 原文、阈值与顺序均不变。
- 首次采集记录 `report/shape_trials/pupil_knife_v3_capture_20261216/README.md` 只作为失败事实源；其平场帧不得补判 G1–G6/V1–V8。
- 本附文件只改变曝光预调时机与扫描期重取策略；不改变扫描范围、步长、窗口半宽、帧数、零级扣除方案、判据顺序或判定字符串。

## 1. 首次采集失败事实

- 冻结 wrapper 首次执行退出码 `2`；平场相位调曝光为 `0.068 ms`（峰值 `3585 counts`、饱和像素 `0`）后，X 轴首帧因饱和触发 `S2B1._grab_with_retake`，把曝光降为 `0.032 ms`。
- wrapper 按原冻结 G5 检测到曝光漂移（`0.068 -> 0.032 ms`）后中止，未保存扫描帧，未产出 `pupil_knife_v3_device_result.json`，G1–G6/V1–V8 全部未判定。
- 该结果不是 `DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3` 或 `UNCONVERGED_V3`，也不产生任何中心/半径结论；不重跑旧目录、不放宽阈值、不补采缺失帧。

## 2. 冻结的新执行规则

1. **扫描前预调、锁定单一曝光**：在扫描帧之前，用平场相位和 X/Y 两轴首点半平面斜坡相位作为参考帧，调到共同不饱和曝光（所有参考帧饱和像素必须为 `0`）。参考帧预调是全流程唯一允许调整曝光的阶段，最多 `12` 轮；仍饱和则硬停，不进入扫描。
2. **扫描期锁曝光**：扫描帧、两轴倾斜定位参考帧均使用已锁定的同一曝光；软件路径不得再调用曝光设置或 `_grab_with_retake`。每帧只读一次；饱和即抛错硬停，禁止降曝光续采、禁止 retake 补帧。
3. **首帧饱和即硬停**：若任一参考帧/扫描帧在锁定曝光下饱和，立即中止并释放设备与锁；不得用更低曝光重新采该位置，也不得把降曝光后的帧混入本次采集。
4. **G5 不放宽**：两轴仍使用同一窗口、同一曝光、同一帧数。窗口半宽仍为 `{32, 64, 96}` px，扫描步长仍为 `8 px`，每轴计划帧数仍为 `294`；曝光从“平场单点调好后允许饱和重取”改为“多参考帧共同预调后全程锁定”，这是收紧而非放宽。
5. **显式启用**：新策略须显式传 `--pre-tune-exposure`，且本附文件必须存在；否则 wrapper 拒绝以新策略运行。默认 `--device` 仍保留原平场调曝光与 retake 路径，供历史命令复现，不作为本次重跑命令。
6. **判据不变**：先 G1–G6，再 V1–V8；`G5_same_window_exposure_frames` 名称、含义与冻结值不变；冻结判定字符串仍为 `DESIGN_GATE_FAILED_V3` / `OFFLINE_CONSISTENT_V3` / `UNCONVERGED_V3`。

## 3. 冻结的设备纪律与放行条件

- 未来重跑仍需 `DeviceLock`、`wait_until_idle 900 s`、持锁空等 `210 s`、唯一一次 `Santec.open(wavelength=1064)`、`require_drive_board_entry(slm)`，并在 `finally` 中关闭 SLM/CCD、释放锁、写 `device_release.json` 三项 `true`。
- 采前只读门禁与设备枚举须重新确认；`video_mode=0` 下 `ReadDS=1` 不具诊断力，按模式感知门禁判定，不单独据此判失败。
- 当前 `#268` 零级抑制配对采集占用设备；本附文件冻结与离线验证完成后**仍须用户再次人工放行设备**才可重跑。未放行时不得执行 `--device`，不得开 SLM/CCD/激光。
- 输出目录必须是新目录/空目录：`data/capture/pupil_knife_v3_20261216_retry`；不得覆盖首次失败目录 `data/capture/pupil_knife_v3_20261216/`，不得读改写 r1 目录。

## 4. 重跑命令（待用户再次人工放行后执行）

```powershell
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

离线预演/核对（不接触设备）：

```powershell
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --dry-run --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --verify --verify-no-cli
```

## 5. 失败与边界

- 预调失败、锁定曝光下任一帧饱和、曝光/帧数/窗口漂移、未释放设备或锁、任一门/判据失败，均按原纪律中止或记为未通过；不自动重试、不事后放宽、不混用不同曝光的帧。
- 本附文件不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权；结论仍以新采集目录的离线重判与 `report/` 为准。
