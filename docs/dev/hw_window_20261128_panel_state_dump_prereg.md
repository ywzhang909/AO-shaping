# Issue #247：面板寻址态只读指纹预注册（`panel_state_dump`）

**状态：预注册。本窗口只读，不调制面板、不改写任何 SDK 写入口。**

## 1. 本轮问题与边界

本轮回答：把「同 gray 全幅 1D `grating_x` 跨会话轴路由相反」的根因判定，从「SDK 无可读面」改为
「**面板寻址态 + 板级身份 + OS 显示拓扑的只读指纹跨会话逐位对照**」。

依据：`docs/slm-200/dev.md`（SS-19-0719-05 Ver.2.5）列出的 60 个 `SLM_Disp_*` / `SLM_Ctrl_*`
在读函数在 `libs/santec_slm/SLMFunc.dll` 中 60/60 导出存在；先前猜测的
`SLM_Ctrl_ReadPanelInfo` / `ReadRotation` / `ReadAddressing` / `ReadDisplayMode` 0/4 存在。
旧结论「SDK 无只读入口」只对这四个自造名成立（判定文档 §7.7）。

本轮**不做**：不重采 S1 六帧、不复用作废帧、不改判 S1 ②④⑤、不改 `#238` fold 帧、
不改 `#235` `panel_gray` 9/9；不建立新 panel→CCD 映射；不宣称任何算法收益。

## 2. 冻结采集参数

| 冻结项 | 值 | 说明 |
|---|---|---|
| SLM 编号 | `--slm-number 1` | 与既有窗口一致 |
| 显示表全量 | `--max-table 128` | `ReadMS` table 1–128 逐表读 |
| 显示号 | `--display-number` 缺省（None） | 对 0..3 逐个 `Disp_Info2`，取 DisplayName 含 `LCOS-SLM` 的项；找不到记 `null` 不判失败 |
| 产物根 | `--out data/debug/panel_state_dump_20261128`（`data/*` 已忽略，不入 git） | 每轮独立 UTC 戳子目录 |
| 台面锁等待 | `--wait-until-idle 120.0` | 与 `capture_issue247_238_probes_20261128.py` 同实现 |

## 3. 预检门（离线，先于实验）

必须全部满足才允许实验：

1. `python scripts/slm/panel_state_dump_20261128.py --help` 退出码 0；
2. 不加 `--execute` 的 dry-run 退出码 0，且**全程不触碰 SDK**（无设备导入、无 `Open`）；
3. `pytest tests/ao_shaping/scripts/test_panel_state_dump_20261128.py --import-mode=importlib -q` 全绿；
4. `ruff check` 四文件 0 失败；
5. 四文件 UTF-8 无 BOM、LF、无 CR；术语门禁 dry-run 对本车道文件 0 命中。

## 4. 只读边界与设备纪律

- 直连 SDK，不经驱动类：`SLM_Ctrl_Open(1)` → 轮询 `SLM_Ctrl_ReadSU` 到 `SLM_OK`（`SLM_BS` 忙，最多 60 s）
  → 全部 `Read*` → `SLM_Ctrl_Close(1)`。**禁止**任何 `SLM_Ctrl_Write*` / `SLM_Disp_Data` /
  `SLM_Disp_Grayscale`（`Santec.open()` 末尾的 `WriteVI` 即 40 s 响应，必须绕开）。
- 激光不操作，仅用现有光路的读状态；CCD 不打开。
- 开跑前打印 SLM 编号与台面锁状态；`finally` 内 `Close` 并把 `slm_released` 写入产物；
  `residual_processes` 需实际检查（无残留写 0，有则列出）。
- 单窗口内部串行，单次打开/释放；整个 dump 目标 < 60 s。

## 5. 判定门（跨会话指纹对照）

`fingerprint = sha256(json.dumps(<寻址态+身份+OS 拓扑>, sort_keys=True, separators=(",",":")))`，
对照字段：`video_mode`、`grayscale`、`displayed_memory`、`table_range`、`frame_interval`、
`order`、`tables`、`os_orientation`、`version`、`product_serial_drive`、`product_serial_option`。

- fingerprint **相同**而轴路由相反 ⇒ 根因不在 SDK 可读面（面板变体 / 机械安装 / 固件行为）。
  A 映射按窗口冻结 + 采集前 `ramp_x` 轴路由断言（行向、`pitch≈59 px`）即为最终口径。
- fingerprint **不同** ⇒ 直接指名改变项（表映射 / 顺序 / 模式 / 方向），据此解释轴路由漂移。

`overall_status` 判定：`identity` 核心（`ReadPN`/`ReadVR`/`ReadPS` 至少一项）+ `state` 核心
（`ReadVI`/`ReadGS`/`ReadDS`）+ `addressing` 全表成功，三者齐备才 `ok`；其余失败只进
`failed_reads`，缺数据记 `null`，**不伪造值、不凭推测放行**（fail-closed）。

## 6. 证据布局

`<out>/<UTC 戳>/` 含 `panel_state_dump.json`（完整读出 + 逐项 `status`/`value`/`error`）与
`summary.md`（中文，含 fingerprint、`overall_status`、`failed_reads` 计数、addressing 表摘要、
设备占用与释放声明）。退出码：0 核心读全成功 / 1 核心读失败 / 2 等不到台面锁 / 3 设备忙超时。

## 7. 证据如何使用

新指纹只用于**根因归因**，不进入任何算法收益结论；与 §7.1 同 gray 跨槽复测结论配成一对：
内存槽已排除（§7.1），本轮若指纹逐字段相同则排除 SDK 可读面，收口到「按窗口冻结 + `ramp_x` 断言」。

## 8. 离线自检结果（2026-11-28，硬件未运行）

| 门 | 命令 | 结果 |
|---|---|---|
| 聚焦测试 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_panel_state_dump_20261128.py --import-mode=importlib -q` | `24 passed`，exit 0（实验后加 `addressing_fingerprint` 2 项） |
| 静态检查 | `.venv\Scripts\python.exe -m ruff check <四文件>` | `All checks passed!`，exit 0 |
| 文件格式 | 3 个新文件 | UTF-8 无 BOM、LF、无 CR；`_slm_win.py` 保持仓库既有 CRLF（仅 4 行绑定修正） |
| 术语门禁 | `.venv\Scripts\python.exe scripts\_common\term_unify_20261016.py`（dry-run） | 本车道文件 0 命中 |
| `--help` | 见 §2 | exit 0 |
| dry-run | 不加 `--execute` | exit 0，输出 `hardware_contacted: false` 的确定性 plan，不 import SDK |
| 越界参数 | `--max-table 129` | exit 2（argparse usage error），拒绝 |

只读守卫为源码 + AST 双层：源码扫描禁止 `SLM_Ctrl_Write` / `SLM_Ctrl_Reboot` / `SLM_Disp_Data` /
`Disp_GrayScale`；AST 扫描要求所有 `SLM_(Ctrl|Disp)_\w+` 字符串常量必须是 `SLM_Ctrl_Read` /
`SLM_Disp_Info` 前缀或生命周期 `SLM_Ctrl_Open` / `SLM_Ctrl_Close`。守卫退化为空扫描则测试失败。

`panel_state_dump.json` 顶层键：`schema, generated_at_utc, slm_number, max_table,
display_number_requested, fingerprint, addressing_fingerprint, overall_status, error, plan, identity, state, addressing,
trigger, thermal_health, os, stage_a_view, failed_reads, release, fingerprint_fields, addressing_fingerprint_fields, core`。
其中 `stage_a_view` 用与上轮 `--stage A` 同名键（`wavelength_info`/`displayed_memory_number`/
`current_grayscale`/`serial_number`/`display_name`/`version`/`temperature`/`video_mode`），
供跨窗口逐项对照。

`fingerprint` 与 `addressing_fingerprint` 的区别：后者剔除会随实验必变的 `displayed_memory`（当前显示槽），
是**跨会话对照**用的寻址语义指纹；前者为全量快照。两次窗口实测全量指纹因槽位 16→92 而不同、寻址指纹逐位
相同，故跨会话判据取 `addressing_fingerprint`（判定文档 §7.8）。

## 9. 实验清单（已执行，2026-11-28 08:21Z 与 08:28Z 两次）

```bash
# 1) 先跑 dry-run 确认 plan（不碰硬件）
.venv\Scripts\python.exe scripts\slm\panel_state_dump_20261128.py

# 2) 真机只读 dump（单次打开/释放，只读不调制，目标 < 60 s）
.venv\Scripts\python.exe scripts\slm\panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120
```

- 需在无其它会话占用 SLM 时执行；脚本自取台面锁，等不到锁退出码 2，设备忙超时退出码 3。
- 执行后核对 `summary.md`：`overall_status`、`slm_released=true`、`residual_processes=0`、`addressing_fingerprint`。
- **跨会话对照用 `addressing_fingerprint`（不是全量 `fingerprint`）**：两次窗口全量指纹因 `displayed_memory`
  16→92 不同，但 `addressing_fingerprint` 均为 `c1a9af41…`（逐位相同）。结果与判读见判定文档 §7.8。
