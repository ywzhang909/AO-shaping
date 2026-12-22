---
name: slm-open-close-safety
version: 0.1.0
description: "Safe SLM open/close sequencing on the AO-Shaping bench: back-to-back open/close under ~200 s bricks the Santec driver board, the post-acquire hold delay for queued runs, the -10002 'device not found' triage (physical-layer, NOT lock contention), and the manual recovery ladder. Use before ANY queued or parallel SLM acquisition, when a Santec open() returns -10002, or when a run hands the SLM to another lane. Do-it-only distillation of ../../../docs/dev/hardware_discipline.md."
---

# SLM 开关安全与假死恢复

**目的**：别让排队/并行的 SLM 采集把驱动板压假死；别把物理层故障当锁冲突反复重试。

**口径源（不改它）**：[`../../../docs/dev/hardware_discipline.md`](../../../docs/dev/hardware_discipline.md)
＋ [`ao-optical-path-calibration`](../ao-optical-path-calibration/SKILL.md) §0（设备占用报告纪律）。

## 0. 硬性纪律（违反则设备可能假死）
- **背对背 open/close 间隔 <200 s** 会把 SLM #1 驱动板打到假死（只能手动重启）。
  排队接在别的硬件会话后面时，`--wait-until-idle` 只保证「拿到锁再开设备」，**不保证间隔**；
  必须再加 `--post-acquire-delay-s 210`（拿到锁后持锁空等，别人无法在「释放→我开启」间插队压短）。
- 占用前后按 `hardware_discipline.md` 在回复里写明：占了什么 / 做了什么 / 何时释放 / 是否正常关闭。
- 占用期间不并行启动第二个占用同一设备的进程（脚本自带 `--wait-until-idle` 时除外）。

## 1. `-10002 未找到 USB 设备` ≠ 锁冲突（反复踩到的判据）
`lock_released=true` 且报 `SantecError ... -10002` 时：
1. **别重试 `open()`**——反复 open 失败会继续压驱动板而不恢复枚举。
2. 判据是 **Windows 侧枚举为空**：
   ```powershell
   Get-PnpDevice -PresentOnly | ? { $_.FriendlyName -match 'Santec|SLM|FTDI|USB Serial' }
   Get-CimInstance Win32_SerialPort
   ```
   两者皆空即属物理层（电源/线缆/USB 口/控制器），**不是**锁。
3. **旁证**：并行车道在相同时刻以**相同错误码**失败（实测 2026-11-30T12:39Z 两车道同 `-10002`）= 同一物理故障。

## 2. 人工恢复阶梯（停手→报用户→按序复位）
1. 断电重上电 → 2. 换 USB 口 → 3. 等系统枚举 → 4. 先跑一次**只读**验证再恢复采集：
   ```bash
   panel_state_dump_20261128.py --execute   # 核对 addressing_fingerprint 未变
   ```
   指纹变了说明寻址态被破坏，先别采。

## 3. 何时不要用
非 Santec SLM；只读分析（不 open 设备）；单会话独占且已确保 ≥200 s 间隔的正常采集。
