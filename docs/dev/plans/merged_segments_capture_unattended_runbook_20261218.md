# 无人值守运行说明书（合并采集）

> **适用**：设备与激光在线、操作员不在场、由编排脚本自行推进的时间窗。
> **一句话结论**：无人值守只能跑**预演**。真实采集有三道必须由人在场确认的关口（人工门、当日标定证据、几何/漂移实测），缺任何一项脚本都按失败即停中止并释放设备；绝不会因为激光在线而自行开窗。
> **配套**：[merged_segments_capture_runbook_20261217.md](merged_segments_capture_runbook_20261217.md)（步骤与门禁）、[merged_segments_capture_onsite_checklist_20261218.md](merged_segments_capture_onsite_checklist_20261218.md)（现场动作）。

## 1. 无人值守期允许与禁止的动作

| 动作 | 无人值守时 | 说明 |
|---|---|---|
| 两个脚本的 `--dry-run` | 允许 | 不开设备、不取 `bench.lock`、不跑段子进程 |
| 段 2 `--self-test` | 允许 | 纯断言，不碰硬件 |
| 定向 pytest、ruff、py_compile | 允许 | 纯离线 |
| `--emit-preflight-template` | 允许 | 只写模板文件 |
| 任何 `--live` | **禁止** | 需要人工门与当日实测证据，脚本会自行拒绝，但仍不得发起 |
| 手动启动段脚本采集 | **禁止** | 绕过编排守卫，且无人能确认光路 |

## 2. 无人值守时若误发 `--live`，会按顺序触发哪些守卫

编排脚本在 `run_live()` 里依次执行，任一处失败即写释放记录并退出（退出码 1），后续段不再执行：

| 序 | 触发点 | 条件 | 写入文件 | 设备状态 |
|---|---|---|---|---|
| 1 | 自检证据缺失 | 未给 `--preflight-json` 或文件不存在/坏 JSON/缺 `segments` | `<本轮>/device_release.json`（`aborted` 写明原因） | 未取锁，未开设备 |
| 2 | 自检证据是模板 | 文件内 `template=true` | 同上 | 未取锁 |
| 3 | 光瞳几何来源/哈希不符 | `pupil_geometry_source` 不是窗口③ 权威文件，或 `sha256` 与当前文件不一致 | 同上 | 未取锁 |
| 4 | 设备锁不可用 | `bench.lock` 在 `--wait-until-idle`（默认 900 s）内没拿到 | 同上（含持锁者信息） | 未开设备 |
| 5 | 段内守卫失败 | 相机 SN/IP 不符、SLM 打开返回 −10002、饱和像素 ≠ 0、暗场不足、曝光与冻结值或平场定档不符、面板门禁未过、光瞳四键缺失或偏差 > 2 px | `<本轮>/device_release.json` 与失败段目录下 `guards.json` | 已释放锁 |
| 6 | 人工门超时 | `--operator-timeout-s`（默认 600 s）内无回车确认 | `device_release.json`；**不写** `gate_log.json` 该段条目 | 已释放锁 |
| 7 | 段间间隔过短 | 相邻两次 SLM 打开间隔 < 200 s | `device_release.json`（含 `wait_rows`） | 已释放锁 |
| 8 | 段子进程非零退出或超时 | 段脚本自身退出码 ≠ 0，或超 `--segment-timeout-s`（默认 21600 s） | 该段 `capture.log`、`device_release.json` | 已释放锁 |

成功或不成功，`device_release.json` 都会包含 `lock_path`、`lock_released`、`aborted`、`wait_rows`、`released_utc`，这是判定设备是否已释放的唯一依据。

## 3. 设备与激光的收尾

1. **脚本能做的**：释放 `bench.lock`；段脚本自身退出时关相机、关 SLM 输出；记录释放时刻。
2. **脚本不能保证的**：
   - 激光器与快门的物理关断。脚本不负责、也不验证激光是否已关。
   - 电源、水冷、环境温控。
   - 若整轮在段执行中途被强杀（任务被终止、断电），锁文件可能残留，激光可能仍处开状态。
3. **激光无法确认关断时的处置**：不由脚本反复重试。写入一次 `device_release.json` 的 `aborted` 说明后停止一切动作，等操作员到场人工确认激光已关、快门已闭、相机已断电。无人值守期间不得由脚本尝试第二次开关设备的动作。

## 4. 无人值守结束后的核对顺序

1. 看最新一轮目录下有没有 `plan.json`：有 `mode=dry-run` 说明只跑了预演，无风险。
2. 若出现 `device_release.json`：读 `aborted` 与 `lock_released`。
3. 若 `lock_released=false` 或有残留 `bench.lock`：先人工确认激光与相机状态，再决定是否清锁。
4. 任何情况下都不要在无人确认光路时重发 `--live`。

## 5. 无人值守的已知未就绪项（脚本会照此拒绝）

- 光瞳门控段缺当日 `optical_path_record.json`（G1）与参考质心漂移实测（G4）：段脚本预演门禁汇总 `all_passed=False`，退出码 2。
- 段 2 四块冻结相位盘当前在工作树内不存在（预演校验 `zero_order_plates_ok=False`），真实采集前需先确认路径或补齐文件。
- 自检证据为模板（`template=true`）：`--live` 直接拒绝。
