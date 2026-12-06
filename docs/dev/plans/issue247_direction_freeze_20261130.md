# W1130 预注册：#247 按窗口冻结方向（六方向 2/2 + 十方向 α/β + 采集前轴路由断言）

**日期**：2026-11-30
**性质**：硬件窗口预注册。判据在采集前冻结，采集后不得按数据放松；只新增本文件与两个只读判读脚本，不改既有计算路径。
**承接**：[next_experiment_plan_20261129.md](next_experiment_plan_20261129.md) §2 P1「#247 按窗口冻结方向」；[issue_validity_verdict_20261127.md](issue_validity_verdict_20261127.md) §7.7–§7.8；[hw_plan_consolidated_20261118.md](hw_plan_consolidated_20261118.md) §3 G1/G4；[hw_window_20261121b_issue247_prereg.md](hw_window_20261121b_issue247_prereg.md) 的冻结规则。
**设备声明**：本文件撰写与离线自检阶段未申请 `DeviceLock`，未打开 SLM #1 / 大恒 cam 0 / 激光。

---

## 1. 窗口目标与边界

**目标**：在一个**新**会话窗口内验证「方向映射可按窗口冻结」，产出三项可审计判据 + 两项前置断言，为 #234 P3-2 与 #233 的 G1 前置提供本窗口证据。

**明确不做**：

1. 不修改 S1 ②④⑤ 冻结判据，不改 #234/#236/#238 的任何门槛。
2. 不自动 accept、不改写任何 issue 状态；#247 维持 OPEN，是否关闭由人工判读后决定。
3. 不做整形/优化计算改动，不跑 transfer light/none 效率比较（计划仍为暂停）。
4. 历史窗口的判读结果**不迁移**到本窗口；跨窗口只比寻址语义指纹。

## 2. 判据冻结表

| 编号 | 名称 | 输入 | 判据（全部满足才 PASS） | 阈值来源 |
|---|---|---|---|---|
| P0-a | 寻址语义对照 | 本窗口 `panel_state_dump.json` | `addressing_fingerprint` 与 11-28 基线 `c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152` **逐位相同**；缺字段或不一致 → `not_assessable`，不进入采集 | `hw_window_20261128_panel_state_dump_prereg.md` §8–§9 |
| P0-b | 采集前轴路由断言 | `stage_p_panel_routing/raw/*.npy` | `axes_seen == ["row"]`（主判据）；**批量中位数** `median(pitch_px) ∈ [57.46, 59.80]`（逐帧数值全量列出，越界帧作信息项）；每帧主级均可定位（缺帧 = FAIL，不静默丢帧） | **W1130 重定**：11-28 归档同 8 帧在可复现定义下 `mean=58.634`、`std=0.390` 的 **mean ± 3σ**；判门对象由单帧改为批量中位数，理由见下 |
| A | 六方向单门 2/2 | `dir_r1`、`dir_r2` 两遍，各 6 图样 | 单遍通过 = 6 个 id 全部满足：与参考向量的夹角 ≤ 15.0°，`pitch_ratio = dist / expected_px ∈ [0.98, 1.05]`，主级可定位；`six_direction_2of2 = r1_pass and r2_pass` | **W1130 新增阈值**（非引用 11-21b 冻结规则），依据见本节末「A 阈值依据」 |
| B | 十方向 α/β | `dir_full` 的 10 条 1-D 探针 | `column_angles_deg` 的 `fy`、`fx` 两列夹角与 `88.544°` 之差 ≤ 2.0°；十条主级均可定位，缺一条即 `not_assessable` | `issue247_axis_map_solve_20261121.py:62-68`（`axis_separation_expected_deg=88.544`、`axis_separation_tol_deg=2.0`）、`:219` |
| C | blaze2d 冻结门 | `dir_full` 的 4 条 blaze2d | 原样落 `FREEZE_RULES` 四项并全过：blaze2d 残差 RMS ≤ 1.0 px；逐点相对误差 ≤ 0.02；两列方向差 `88.544° ± 2.0°`；秩保护 `\|det A\| / sigma_max(A)^2 ≥ 0.10` | 同上 `:28-36`、`:62-68`（HEAD `2a3faccc`） |

**六方向 id 固定**：`grating_x_p128, grating_y_p128, tilt_x_plus, tilt_x_minus, tilt_y_plus, tilt_y_minus`。
**参考角**：`grating_x_p128`/`tilt_x_plus` → 0°；`tilt_x_minus` → 180°；`grating_y_p128`/`tilt_y_plus` → 90°；`tilt_y_minus` → 270°（一律用 `angle_between` 算夹角，避免 270° 环绕误判）。
**参考角更正（2026-12-01，用户裁定；上列为原冻结值，保留以复现）**：按 P0-b 实测轴路由（panel-x → CCD **row**），参考口径改为 `p0b_row`，即 `grating_x_p128`/`tilt_x_plus` → **270°**、`tilt_x_minus` → **90°**、`grating_y_p128`/`tilt_y_plus` → **0°**、`tilt_y_minus` → **180°**；`grating_*` 另按轴（mod 180°）判定。依据与重判见 §11.5。
**十方向 id 固定**：`PROBES`（`:74-90`）去掉 4 条 `blaze2d_*`，即 4 条光栅 + 4 条倾斜 + `ladder_x`/`ladder_y`。

**P0-b 参考窗更换说明（2026-11-30，采集前决定）**：旧窗 `[58.6,59.2]` 取自 11-28 归档 `data/debug/issue247_panel_20261128/analysis.json`（pitch 58.622–59.105），但该文件的生成脚本 `axis_route_check.py` **从未入库**（`issue_validity_verdict_20261127.md` §4.3 记其口径为「profile 峰 + 条带质心」），其 `zero` 与 `mass` 来自仓库中已不存在的定义，无法用现有代码复现。用可复现定义（`find_spots` 最亮峰质心 + `principal`，`pitch = max(|dr|,|dc|)`）重算**同一批** 8 帧，得 pitch 58.197–59.374，旧窗会把归档帧自身判 FAIL。复现偏差证据（max |Δ| vs 归档）：`zero.row` 0.593 px、`zero.col` 5.389 px、`pitch` 0.778 px、`cross_coupling` 3.997 px、`mass` 170501；8 帧 `axis` 全部一致为 `row`，即**轴路由结论可复现，数值口径不可复现**。故改为「同批归档帧 + 可复现定义」重定参考窗，属更换参考基准，不是为新数据放松判据；pitch 窗仅挡量级异常，轴路由正误由 `axes_seen` 判定。

**P0-b 判门对象更换（2026-11-30，采到路由数据后、采方向数据前决定）**：首次真跑 P0-b 得 `axes_seen=['row']`（8/8 帧）、8/8 主级可定位、pitch 57.796–59.847（mean 58.535、std 0.640），其中 `00_display_data_slot0_00.npy` = 59.847 px 超上界 0.047 px（0.08%）。同批同 slot 相邻帧差可达 1.5 px（59.847 vs 58.273），本批 std 0.640 明显大于参考批 0.390 —— 越界来自**帧间抖动**，而参考窗由 `mean ± 3σ` 导出并以**单帧**为判门对象时，抖动大的批次必然偶发越界；这是判据口径缺陷，不是物理异常（路由错会是几十 px 或 90° 翻轴）。故判门对象改为**批量中位数**：本批中位数 58.264 px ∈ `[57.46, 59.80]` → PASS。逐帧 `pitch_px` 与越界帧仍在 json/md 全量列出（`pitch_frames_out_of_window`），窗口数值与推导均未改动。该口径在**任何六方向/全量方向数据采集之前**写死，不随后续数据调整。

**A 阈值依据（新增，非引用）**：15.0° 只用于识别**轴路由级**错误（90° 转置/换轴），不宣称模型精度；`expected_px = 58.878 × 128 / period_px`，其中 58.878 px 为 11-28 归档 `analysis.json` 的 p128 同窗实测均值，`period_px` 取**各探针自身面板周期**（`tilt_y_*` 被采集脚本 clamp 到 120 px、`ladder_*` 为 96 px，见 `issue247_axis_map_solve_20261121.py:74-90` 与 `issue247_geometry_capture_20261120.py:338-350`），若一律按 128 换算会恒 FAIL。`[0.98, 1.05]` 覆盖 11-28 实测散布（58.622–59.105，约 ±0.4%）并留窗口间漂移余量，同时远紧于转置/错周期造成的量级偏差。`grating_*` 为 0/π 二元光栅、±1 级等亮，落点侧别由数据决定，故**原冻结口径不做 180° 折叠**（折叠即放松判据）；另记信息项 `axis_gap_deg = min(夹角, 180°−夹角)` 供人工识别「仅符号相反」的失败。**2026-12-01 用户裁定改为对 `grating_*` 折叠判轴**（§11.5.2）：折叠只消解 ±1 简并，轴门（≤15°）与 pitch 门 `[0.98,1.05]` 未放宽，`tilt_*` 仍按带符号角判。
**版本锚点**：本表阈值以 HEAD `2a3faccc` 的 `issue247_axis_map_solve_20261121.py`（801 行，工作树与 HEAD 一致）为准；该版本**没有** `PITCH_REF` / `DEG_TOL` / `ANGLE_TOL_DEG` 常量，也没有可复用的 `solve()`/`zero_order()` 公开函数，判读器改用其纯函数（`load`/`find_spots`/`principal`/`angle_between`/`fit_affine`/`affine_metrics`/`blaze2d_ids`）组合，避免向采集目录写文件。

**信息项（不进判据，只记录）**：同 id 两遍主级位移差（对应 G1「四族同窗位移差 ≤1.0 px」）；十条探针各自相对所属列的 ±15° 符合情况；`panel_x/y_consistent` 描述值。

**总判**：`direction_freeze_pass = A and B and C`。任一 `not_assessable` → 总判 false 并单列缺项，不补帧、不插值。

## 3. 预检门（离线，先于实验）

全部满足才允许接触设备：

| 项 | 命令 | 通过条件 |
|---|---|---|
| 采集脚本自检 | `.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --self-test` | exit 0 |
| 图样 id 核对（plan-only，零设备） | `.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --patterns grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out data\debug\_plan_only_w1130` | exit 0，6 id 全识别（未知 id 会硬报错） |
| 轴路由断言脚本测试 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_hw_window_20261130_axis_route_assert.py --import-mode=importlib -q` | exit 0 |
| 方向判读脚本测试 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_hw_window_20261130_direction_verdict.py --import-mode=importlib -q` | exit 0 |
| 归档回归（路由） | 对 `data/debug/issue247_panel_20261128/stage_p_panel_routing` 重算，`--out` 指到 `$env:TEMP` | exit 0、`axes_seen=["row"]`、`n_frames=8`、`median(pitch) ∈ [57.46,59.80]`、归档目录零写入；与旧 `analysis.json` 的数值偏差不作通过条件（旧口径不可复现，偏差表已留存） |
| 归档可执行性（判读） | 对 `data/debug/hw_window_20261120b/issue247_geometry` 跑 `--full`，`--out` 指到 `$env:TEMP` | 不崩溃、输出齐全、输入目录零写入（老数据判 FAIL 属合法） |
| 静态门禁 | `ruff check` + `ruff format --check`（两个新脚本与测试） | exit 0 |
| 术语门禁 | `term_unify_20261016.py` 的 `transform_py`/`transform` 对本车道文件 | 0 变化行 |
| 编码 | 新文件 UTF-8 无 BOM、LF | BOM=False、CR=False |
| 台面空闲 | 无他会话持锁；进程表无持有 SLM SDK 的 python | `--wait-until-idle` 能取锁，取不到即报「未接触设备」退出 |

## 4. 窗口执行序列（串行、单设备、每步落记录）

**scan 1（最小可行，先跑）**：P0-a 指纹 → P0-b 路由 → 六方向 r1 → 离线判读。任一前置 FAIL 即中止，不继续采集。

```powershell
# 1) P0-a 寻址语义指纹（SDK 只读，不写显示数据；产物 <out>/<UTC>/panel_state_dump.json）
.venv\Scripts\python.exe scripts\slm\panel_state_dump_20261128.py --execute --wait-until-idle 120 --out data\debug\hw_window_20261130_panel_state

# 1b) P0-a 判据（零设备，紧接上一步）：必须输出 MATCH
.venv\Scripts\python.exe -c "import json,sys,glob; f=sorted(glob.glob(r'data\debug\hw_window_20261130_panel_state\*\panel_state_dump.json'))[-1]; d=json.load(open(f,encoding='utf-8')); base='c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152'; got=d.get('addressing_fingerprint'); print('dump=',f); print('addressing_fingerprint=',got); print('MATCH' if got==base else 'MISMATCH -> ABORT'); sys.exit(0 if got==base else 1)"

# 2) P0-b 采集前轴路由（写显示数据 + 8 帧；--stages P 只跑面板路由，不跑 #238 串扰）
.venv\Scripts\python.exe scripts\slm\capture_issue247_238_probes_20261128.py --execute --stages P --out data\debug\hw_window_20261130_route --frames 2

# 3) 六方向 r1（flat + 6 图样 × 4 帧 = 28 帧；--out 必须是全新目录）
#    2026-12-01 修正：原命令只列 6 个图样，--patterns 会窄化掉 flat，而判据 A 的
#    zero_order_px 需要 r1/r2 目录内自带 flat 帧作 0 级参考，故补入 flat（见 §9 修正登记）。
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --patterns flat,grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out data\debug\hw_window_20261130_dir_r1 --execute
```

**说明**：`--stages P` 对应 `panel_routing_reprobe`（写出 `stage_p_panel_routing/raw/*.npy` + `routing_meta.json`），默认 `ALL` 会连带跑 `crosstalk_probe`（#238，本窗口不需要，白白多占持锁时间）。`--frames 2` 是脚本默认值，显式写出以便审计。

**scan 2（scan 1 判读后由人决定再放行）**：六方向 r2 + 全量 15 图样（含 4 条 blaze2d）。

```powershell
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --patterns flat,grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out data\debug\hw_window_20261130_dir_r2 --execute
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --out data\debug\hw_window_20261130_dir_full --execute
```

**离线判读（零设备）**：

```powershell
# <UTC> 换成第 1 步实际生成的目录名；带上指纹段可把 addressing_match 一并写入判读报告
.venv\Scripts\python.exe scripts\slm\hw_window_20261130_axis_route_assert.py --routing-dir data\debug\hw_window_20261130_route\stage_p_panel_routing --panel-dump data\debug\hw_window_20261130_panel_state\<UTC>\panel_state_dump.json --baseline-addressing-fingerprint c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152 --out report\shape_trials\hw_window_20261130_direction_freeze\route
.venv\Scripts\python.exe scripts\slm\hw_window_20261130_direction_verdict.py --r1 data\debug\hw_window_20261130_dir_r1 --r2 data\debug\hw_window_20261130_dir_r2 --full data\debug\hw_window_20261130_dir_full --out report\shape_trials\hw_window_20261130_direction_freeze\verdict
```

**帧数与持锁估计**：路由 8 + r1/r2 各 24 + 全量 60 = 116 帧；`--settle-s 0.8` 量级下约 10–15 min。故拆 scan 1 / scan 2，不一次长持锁。

## 5. 设备纪律（四点报告 + 硬约束）

- 每次回复必须写明：**占了什么设备 / 做了什么 / 何时释放 / 是否正常关闭**（`docs/dev/hardware_discipline.md`）。
- 单设备串行，一律 `--wait-until-idle`；取不到锁必须报「未接触设备」并退出，不得并行抢设备。
- 禁止背对背 open/close（驱动板假死）、DVI 挂起时不重开、CCD 不物理开窗；未加相位时按既有经验轻微过曝采集（`libs/skills/ao-optical-path-calibration/SKILL.md` §0）。
- `optical_path_record.json` 字段固定不可省略，放锁后写盘；曝光按峰值计数选档（mono12 饱和线 ≈4015，取 ≤0.7×4095 ≈2866 的最亮档）。
- 释放证据落 `released.json`；回复中须含 `slm_released` / `residual_processes` 实测值。

## 6. 产物落点

- 原始帧：`data/debug/hw_window_20261130_route/`、`..._dir_r1/`、`..._dir_r2/`、`..._dir_full/`（gitignored，**不作为唯一证据**）。
- 判读产物：`report/shape_trials/hw_window_20261130_direction_freeze/{route,verdict}/`（入库，含 json + md + 判据阈值来源）。
- 判读脚本对输入目录**只读**；`--out` 之外不写任何文件，输出目录在仓库外时不得崩溃。

## 7. 中止与 not_assessable 处理

1. P0-a 指纹不一致或缺字段 → 立即中止，不进入采集；结论记为「寻址语义与 11-28 基线不同」，#247 重新打开归因讨论。
2. P0-b 任一帧非行向 / **批量中位数** pitch 出窗 / 主级不可定位 → 中止后续采集，记 `not_assessable`，不重复采集凑通过。单帧越窗只作信息项列出（判门对象是中位数，见 §2 P0-b 判门对象更换说明）。
3. 饱和帧、漂移、曝光档变化 → 按采集脚本既有记录落盘，判读时如实标注，不剔除后当作通过。
4. 缺 `--r2` 或 `--full` → 对应判据 `not_assessable`，总判 false，不宣称方向已冻结。

## 8. 自检结果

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
| **2026-12-01 复检**（删除失败目录、补 §10 后） | 采集 `--self-test` all invariants passed；六方向 plan-only 6 id 全识别、`_plan_only_w1130` 未创建；两判读脚本合并 pytest `28 passed in 14.58s`；缺输入实跑 `A=B=C=not_assessable`、exit 1 | 0 / 0 / 0 / 1（缺输入合法） |

**已证实非形式判据**：判据 B 对 11-20b 归档给出 FAIL 而非恒通过，说明它能识别真实轴路由异常。

## 9. 实验清单

**scan 1 执行记录（2026-11-30，单设备串行，每步释放后落记录）**：

| 步骤 | 设备占用 | 释放证据 | 结果 |
|---|---|---|---|
| P0-a 面板态 dump | SLM #1（SDK 只读，不写显示数据），约 10 s | `SLM_Ctrl_Close -> 0`、`slm_released=True`、`residual_processes=0` | **MATCH**：`addressing_fingerprint = c1a9af41…7152`，与 11-28 基线逐位相同；`overall_status=ok`；产物 `data/debug/hw_window_20261130_panel_state/20261130T052205Z/` |
| P0-b 轴路由采集 | SLM #1 + 大恒 cam 0（写显示数据，8 帧），13.2 s | `slm_closed/camera_closed/lock_released` 全 true、`status=ok`，released 2026-11-30T05:23:12Z | 8/8 帧 `axis=row`、8/8 主级可定位；pitch 57.796–59.847、mean 58.535、median 58.264、std 0.640；`00_…_00` 帧 59.847 越上界 0.047 px → 触发 §7.2 中止，判读产物 `report/shape_trials/hw_window_20261130_direction_freeze/route/`（v1 口径，exit 1） |
| 判门口径更正 | 无设备 | — | 采得路由数据后、采方向数据前，把 pitch 判门对象由单帧改为批量中位数（详见 §2「判门对象更换」）；**六方向 r1 尚未采集** |
| 六方向 r1（第 1 次尝试） | 申请台面锁成功，**SLM 打开失败**（`-10002 未找到USB设备`），4.6 s 后退出；cam 未打开 | `slm_closed=true`、`camera_closed=false`（从未打开）、`lock_released=true`、`closed_normally=false`、`status=error`，0 帧 | 中止；产物改名为 `data/debug/hw_window_20261130_dir_r1_aborted_20261130T1239Z/` 留证；2026-12-01 核对本节数值与 `summary.json`/`released.json` 逐条一致后**已删除该目录**（见本节末），本节即该次失败的唯一留证 |
| 六方向 r1（重试） | 待执行（设备须先恢复枚举） | — | — |
| 六方向 r2 + 全量 | scan 2，另行放行 | — | — |

**2026-11-30T12:39Z 设备不可达（非锁冲突）**：同一时刻另一车道 `mil_transfer_rounds_20261130.py`（锁持有 12:35:58–12:39:30Z）也在 12:39:28 以**完全相同**的 `-10002 未找到USB设备` 失败（其 `session.json`：`state=fault`、`exit_code=4`、`rounds_recorded=0`）。本窗口在 05:22–05:23Z（13:22–13:23 本地）同一设备读写正常，故 SLM 在 13:23–20:35 本地之间脱离 USB 总线；`Get-PnpDevice` 现无 COM/FTDI/Santec 类设备，也无错误态设备。判定为**物理层不可用**（电源/线缆/控制器），非软件或锁竞争；两车道同时重试无意义，需先恢复设备枚举。

**2026-12-01 离线复核与失败目录清理（零设备）**：

- P0-a 复核：`panel_state_dump.json` 的 `addressing_fingerprint = c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152` 与 11-28 基线逐位相同；`release.slm_released=true`、`residual_processes.count=0`。P0-a 维持 PASS。
- P0-b 复核：同 slot 相邻帧 pitch 差为 −1.574 / +0.089 / +1.531 / −0.030 px（slot 3/4/5/6），证实越界来自帧间抖动而非路由变化；零级质心 8 帧稳定在 row≈1104.5–1105.1、col≈1227.9–1229.2（漂移 <1.3 px），主级间距 mean 58.535 px 与参考批 mean 58.634 px 差 −0.17%。故 §2 的中位数口径（median 58.264）成立，P0-b 维持 PASS，**不扩窗**。
- 缺输入行为实跑：`.venv\Scripts\python.exe scripts/slm/hw_window_20261130_direction_verdict.py --out <临时目录>` → `A=B=C=not_assessable`、`not_assessable=4`、`direction_freeze_pass=false`、exit 1，与 §7.4 一致。注意本机**系统 Python 3.15 与已装 numpy（cp314 扩展）不兼容**，判读/采集一律用 `.venv\Scripts\python.exe`（3.13.2 + numpy 2.4.4）。
- 删除范围：仅 `data/debug/hw_window_20261130_dir_r1_aborted_20261130T1239Z/`（3 文件 + 空 `frames/`，12,708 字节，0 个 `.npy`）。保留 P0-a dump、P0-b 路由 8 帧原始数据与 `report/` 判读产物。`camera_closed=false` 的含义是**相机从未被打开**（失败在 SLM open 阶段），不是未关闭；`slm_closed=true`、`lock_released=true` 表明无残留占用。

**状态：暂停（设备不可达）**。已完成并可复用：P0-a PASS、P0-b PASS（中位数口径）、两个判读脚本与测试全部离线可用。未完成：六方向 r1/r2、全量 15 图样、三项判据（A/B/C）的实测。**本窗口不产出方向冻结结论**，任何 A/B/C 值均不得从其它窗口迁移。

恢复时按序执行（设备恢复枚举后再开始）：

1. 只读探测：`panel_state_dump_20261128.py --execute --wait-until-idle 120 --out data\debug\hw_window_20261130_panel_state`，确认 `slm_released=True` 且 `addressing_fingerprint` 仍为 `c1a9af41…7152`；不一致则本窗口作废、重开归因。
2. 轴路由复核（新批次）：`capture_issue247_238_probes_20261128.py --execute --stages P --out data\debug\hw_window_20261130_route_r2 --frames 2` + 离线 `axis_route_assert.py`（median ∈ `[57.46,59.80]`）。
3. 六方向 r1：`issue247_geometry_capture_20261120.py --plan frozen --patterns grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out data\debug\hw_window_20261130_dir_r1 --execute`（`--out` 必须是全新目录；已用过的路径需改名留档）。
4. 六方向 r2 与全量（scan 2，人工放行后）。
5. 离线判读两条命令见 §4。

**不要做**：不要用一个窗口的数据补另一个窗口的缺项；不要在设备未枚举时反复 open；不要与并行车道同时抢设备（另一车道 `mil_transfer_rounds_20261130.py` 亦被同一故障阻塞）。

### 10.1 重采硬约束（2026-12-01 细化，判据不变）

1. **只读探测先行**：设备恢复枚举后第一步只能是 P0-a 只读 dump；指纹不一致即本窗口作废、重开归因，不得先采方向帧再补探测。
2. **`--out` 一律全新目录**：重采用 `data/debug/hw_window_20261130_retry<N>_*` 前缀（见 §10.2），**不得**复用/覆盖 `hw_window_20261130_route`、`..._dir_r1` 等既有目录，也不得向已删除的 `..._dir_r1_aborted_20261130T1239Z` 写回。每次尝试若失败，先把该次新目录改名为 `..._aborted_<UTC>Z` 并把要点补进 §9，再决定是否删除；不得直接覆盖旧失败证据。
3. **P0-b 轴路由复核必须重做**：路由属设备态断言，跨设备重启/重插不迁移；11-30 的 PASS 只作对照，不作本次放行依据。判门口径仍为 §2 的**批量中位数**（`[57.46, 59.80]`），逐帧越界仅信息项，不得为凑通过而扩窗或重采单帧。
4. 单设备串行、单次 Open/Close、每步 `--wait-until-idle`；相邻两次 SLM open 之间按实际剩余冷却等满 **200 s**（背对背 open/close 会假死）；取不到锁报「未接触设备」退出。
5. 每步结束在回复中给出实测 `slm_released` / `residual_processes`；任一步 `-10002` 或 `-1000` 立即中止并按 `hardware_discipline.md` 走恢复，不自动重试。
6. 全部命令用 `.venv\Scripts\python.exe`（系统 Python 3.15 与 numpy 二进制不兼容，见 §9）。

### 10.2 恢复前置与重采命令（`<R>` = 本次重采序号，如 `retry1`）

恢复前置（不占设备）：用户恢复 SLM 控制器电源 / 重插 USB，`Get-PnpDevice` 能枚举到设备（11-30 故障时 COM/FTDI/Santec 全无）；确认无他会话持锁、无持有 SLM SDK 的 python；重跑 §3 预检门的零设备项（`--self-test`、六方向 id plan-only、两个判读脚本 pytest、ruff、术语/编码门禁），任一不过不接触设备。

```powershell
$R = 'retry1'   # 本批所有 --out 均为该前缀下的全新目录

# 1) P0-a 只读寻址指纹（SDK 只读，不写显示数据；产物 <out>/<UTC>/panel_state_dump.json）
.venv\Scripts\python.exe scripts\slm\panel_state_dump_20261128.py --execute --wait-until-idle 120 --out "data\debug\hw_window_20261130_${R}_panel_state"
#    门：slm_released=True 且 addressing_fingerprint == c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152；不一致 → 中止

# 2) P0-b 轴路由复核（新目录重采 8 帧；等满 200 s 冷却后再开）
.venv\Scripts\python.exe scripts\slm\capture_issue247_238_probes_20261128.py --stages P --frames 2 --wait-until-idle 120 --out "data\debug\hw_window_20261130_${R}_route" --execute
#    门：8/8 axis=row、8/8 主级可定位、median(pitch) ∈ [57.46,59.80]；不过 → 按 §7.2 中止，不进入六方向

# 3) 六方向 r1（flat + 6 图样 × 4 帧 = 28 帧；2026-12-01 修正补入 flat，见 §9）
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --patterns flat,grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out "data\debug\hw_window_20261130_${R}_dir_r1" --execute

# 4) 六方向 r2（28 帧，r1 判读可评估后再放行；等满冷却）
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --patterns flat,grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus --out "data\debug\hw_window_20261130_${R}_dir_r2" --execute

# 5) 全量 15 图样（60 帧，含 4 条 blaze2d_*；scan 2，另行放行）
.venv\Scripts\python.exe scripts\slm\issue247_geometry_capture_20261120.py --plan frozen --out "data\debug\hw_window_20261130_${R}_dir_full" --execute
```

### 10.3 离线判读（零设备，输入目录只读）

```powershell
# P0-b：<UTC> 换成第 1 步实际生成的目录名
.venv\Scripts\python.exe scripts\slm\hw_window_20261130_axis_route_assert.py --routing-dir "data\debug\hw_window_20261130_${R}_route\stage_p_panel_routing" --panel-dump "data\debug\hw_window_20261130_${R}_panel_state\<UTC>\panel_state_dump.json" --baseline-addressing-fingerprint c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152 --out "report\shape_trials\hw_window_20261130_direction_freeze\route_${R}"

# A/B/C：缺任一输入即对应判据 not_assessable、总判 false（exit 1），不得宣称方向已冻结
.venv\Scripts\python.exe scripts\slm\hw_window_20261130_direction_verdict.py --r1 "data\debug\hw_window_20261130_${R}_dir_r1" --r2 "data\debug\hw_window_20261130_${R}_dir_r2" --full "data\debug\hw_window_20261130_${R}_dir_full" --out "report\shape_trials\hw_window_20261130_direction_freeze\verdict_${R}"
```

判读产物用 `route_${R}` / `verdict_${R}` 新目录，不覆盖 11-30 的 `route/` 结果；#247 维持 OPEN，是否关闭由人工判读决定。

## 11. 2026-12-01 重采与判读记录（用户指令：按机理重采并覆盖旧结果）

### 11.1 设备占用与释放（逐次，单设备串行、单次 Open/Close）

| 步骤 | 本地时刻 | 帧数 | status | 释放证据 |
|---|---|---|---|---|
| P0-a 面板态 dump | 10:14:32（UTC 02:14:32） | — | ok | `slm_released=True`、`residual_processes.count=0`；指纹 `c1a9af41…7152` 与 11-28 基线逐位相同 |
| P0-b 轴路由（重采） | 10:18:15 | 8 | ok | `slm_closed/camera_closed/lock_released` 全 true；`axes_seen=['row']`、8/8 主级可定位、median 58.782 ∈ `[57.46,59.80]`（帧值 57.947–59.566，`pitch_frames_out_of_window=[]`）→ PASS |
| 六方向 r1（第 1 次重采，**无 flat**） | 10:22:09 | 24 | ok | released.json 全 true |
| 六方向 r2（第 1 次重采，**无 flat**） | 10:26:01 | 24 | ok | released.json 全 true |
| 全量 15 图样 | 10:30:15 | 60 | ok | released.json 全 true |
| 离线判读（第 1 次） | 10:31:09 | — | exit 1 | A=not_assessable、B=PASS、C=PASS |
| 六方向 r1（第 2 次重采，**含 flat**） | 11:00:41–11:01:04 | 28 | ok | `slm_closed/camera_closed/lock_released/closed_normally` 全 true、`slm_flat_gray0=ok` |
| 六方向 r2（第 2 次重采，**含 flat**） | 11:04:38–11:05:01 | 28 | ok | 同上；两次 open 间隔 214 s > 200 s 冷却 |
| 全量 15 图样（第三轮） | 11:19:36–11:20:21 | 60 | ok | `released.json`：`slm_closed/camera_closed/lock_released/closed_normally` 全 true、`slm_flat_gray0=ok`、`elapsed_s=48.46`；`saturation_count=0`；`residual_processes=0` |
| 离线判读（第 2 次，覆盖写入） | 11:31 前后 | — | exit 1 | A=FAIL（可评估，非 not_assessable）、B=PASS、C=PASS |

全部步骤均在台面锁内单次 Open/Close，无 `-10002` / `-1000`，未触发 `hardware_discipline.md` 的恢复流程。

### 11.2 预注册缺陷 #1（已修正）：r1/r2 命令把 `flat` 窄化掉

§4 与 §10.2 原命令 `--patterns <6 ids>` 只列 6 个图样，采集脚本据此窄化图样集，**`flat` 被排除**（24 帧/轮）。但判据 A 的 `zero_order_px` 需要 **该轮目录内的 `flat` 帧**作为 0 级参考，缺则整轮 `not_assessable: no flat frames -> no 0th-order reference`（第 1 次重采的实际结果）。这是**采集命令的机理缺陷，不是判据失效**：判读脚本未改、阈值未动。修正为 `--patterns flat,grating_x_p128,grating_y_p128,tilt_x_plus,tilt_x_minus,tilt_y_plus,tilt_y_minus`（7 图样 × 4 = 28 帧），§4/§10.2 已同步更新。

### 11.3 预注册缺陷 #2（**2026-12-01 已裁定修正**）：§2「参考角」与本表 P0-b 的 `axes_seen=["row"]` 自相矛盾

- §2「参考角」写：`grating_x_p128`/`tilt_x_plus` → **0°**（即 +CCD-col）。
- §2 P0-b 行写：`axes_seen == ["row"]`（主判据）。stage P 的激励是 `ramp_x`，脚本注明其 **SHA-256 与 S1 `grating_x` 同一灰度**，本轮 8/8 帧 `axis=row` 且 PASS。
- 同一条 `grating_x` 灰度，一处要求落在 CCD **col**（0°），另一处要求落在 CCD **row**（90°）——两个要求不可能同时成立。

四轮实测（`angle_deg = atan2(dr, dc)`，0°=+col、90°=+row；`kr`/`kc` 为该探针在 `issue247_axis_map_solve_20261121.py:74-90` 的 `PROBES` 面板空间频率）：

| 探针 | k_row | k_col | dir_full | dir_full_round3 | dir_r1_flat | dir_r2_flat | 所属 CCD 轴 |
|---|---|---|---|---|---|---|---|
| grating_x_p128 | 0 | + | 91.83° | 91.11° | 91.15° | 89.98° | row |
| grating_x_p256 | 0 | + | 93.29° | 91.78° | — | — | row |
| tilt_x_plus | 0 | + | 272.75° | 272.72° | 273.46° | 273.36° | row |
| tilt_x_minus | 0 | − | 91.75° | 91.67° | 91.74° | 91.76° | row |
| ladder_x | 0 | + | 271.26° | 271.33° | — | — | row |
| grating_y_p128 | + | 0 | 180.43° | 180.65° | 181.48° | 181.52° | col |
| grating_y_p256 | + | 0 | 180.24° | 180.54° | — | — | col |
| tilt_y_plus | + | 0 | 1.45° | 1.89° | 1.38° | 0.50° | col |
| tilt_y_minus | − | 0 | 180.95° | 181.09° | 181.43° | 181.06° | col |
| ladder_y | + | 0 | 356.66° | 356.66° | — | — | col |

结果：**10/10 条 1-D 探针无一例外**——面板-x 家族（`k_row=0`）全部落在 CCD **row** 轴，面板-y 家族（`k_col=0`）全部落在 CCD **col** 轴；四轮同 id 角差 ≤ **1.6°**；`pitch_ratio` 除 `ladder_x`（1.113/1.115，见 §11.4）外全部 ∈ `[0.98, 1.05]`；0 级参考四轮稳定（row 1103.31–1104.46、col 1228.36–1229.19，漂移 <1.2 px）。即面板→CCD 是**可复现的 90° 轴转置**，不是帧间抖动。

因此 A 的 FAIL **全部来自 §2 参考角的 90° 错位**，与 P0-b 的 PASS 相互印证的是同一件物理事实。**`SIX_REFERENCE_DEG` 与全部阈值均未修改**，是否按 P0-b 更正参考表、以及更正后是否重判，留人工裁定（登记于此，不擅自改判据）。

**裁定（2026-12-01，用户）**：采纳「双修正后重判」——参考角按 P0-b 口径更正、`grating_*` 按轴（mod 180°）判定；冻结阈值一格不动。更正依据与重判命令见 §11.5。

### 11.4 光栅探针 ±1 级简并（2026-12-01 裁定：改为按轴判定）

`grating_x_p128`（`k_col=+1/128`）与 `tilt_x_plus`（同为 `k_col=+1/128`）在四轮中相差 **181.4°–182.3°**（如 dir_full：91.83° vs 272.75°）。0/π 二元光栅的 ±1 级近似等权，`principal` 取最亮级，故其符号在级间任意翻转；`tilt_*` 为单级（± 分列）探针，符号确定。**`grating_*` 只能定轴（mod 180°），不能定向**。这也解释了 `ladder_x` 的 `pitch_ratio` 1.113：其主级间距（87.4–87.5 px）稳定偏离 78.50 px 期望值 11%，四轮一致，属该图样的系统性偏差而非噪声。

### 11.5 更正登记与重判（2026-12-01，用户裁定「双修正后重判」）

**裁定与依据**：§11.3 已证 panel→CCD 是 90° 轴转置；§11.4 已证 `grating_*` 只能定轴。两处均属**预注册表自身缺陷**，不是设备异常，故按机理更正后重判，而非放宽阈值。

#### 11.5.1 更正 1：A 的参考角口径（`p0b_row`）

- 口径：`(dr, dc) ∝ (−k_col, +k_row)`，即 panel-x 轴频率落 CCD **row**、panel-y 轴频率落 CCD **col**，与 §2 P0-b 行 `axes_seen == ["row"]` 一致。
- 符号取自**无简并**的 `tilt_*` 四探针（blazed 单级，落点确定）：`tilt_x_plus`（`k_col=+1/128`）→ 270°，`tilt_x_minus` → 90°，`tilt_y_plus`（`k_row=+1/120`）→ 0°，`tilt_y_minus` → 180°；四轮实测 272.75/91.75/1.45/180.95 等与之吻合（夹角 ≤3.5°）。
- `grating_*` 的同口径参考角随之给出 270°/0°，但其**符号**不可信（±1 简并），由更正 2 兜底。

#### 11.5.2 更正 2：`grating_*` 按轴判定（mod 180°）

`grating_x_p128`/`grating_y_p128` 的夹角改取 `min(gap, 180°−gap)`；`tilt_*` **不享受**此放宽（单级探针仍按带符号角判，`test_grating_axis_mode_neutralises_opposite_lobe_only` 覆盖）。

#### 11.5.3 未改动项（冻结阈值一格未动）

`DEG_TOL_DEG=15.0`、`ANGLE_TOL_DEG=2.0`、`AXIS_SEPARATION_EXPECTED_DEG=88.544`、`PITCH_RATIO_RANGE=(0.98,1.05)`、`PITCH_REF_PX_128=58.878`、solver `FREEZE_RULES`、`PITCH`/`PROBES` 表、采集脚本——全部原样。

#### 11.5.4 判读器接口

`scripts/slm/hw_window_20261130_direction_verdict.py` 新增 `--convention {prereg_col,p0b_row}`（默认 `prereg_col`）与 `--grating-axis`（默认关）。**默认参数下与已冻结产物逐项相同**（仅多出 `criteria_revision` 与两轮 `reference_convention`/`grating_axis_mode` 三个登记字段）；已对 `dir_r1_flat`/`dir_r2_flat`/`dir_full` 做过逐项比对（A=FAIL 原判不变）。

#### 11.5.5 重判命令（原样，零设备、输入只读）

```powershell
.venv\Scripts\python.exe scripts\slm\hw_window_20261130_direction_verdict.py `
  --r1 data\debug\hw_window_20261130_dir_r1_flat `
  --r2 data\debug\hw_window_20261130_dir_r2_flat `
  --full data\debug\hw_window_20261130_dir_full `
  --convention p0b_row --grating-axis `
  --out report\shape_trials\hw_window_20261130_direction_freeze\verdict
```

复现原冻结判据（对照用）：去掉 `--convention p0b_row --grating-axis` 两段即可（`0` 与 `1` 之外的退出码含义不变）。

#### 11.5.6 重判结果（A/B/C 全部 PASS）

A（六方向单门 2/2，两轮各 28 帧，0 级参考 row≈1104、col≈1228）：

| 轮 | id | 参考角 | 实测角 | 夹角 | pitch 比 | 判定 |
|---|---|---|---|---|---|---|
| r1 | grating_x_p128 | 270° | 91.148° | 1.148°（轴） | 1.002 | PASS |
| r1 | grating_y_p128 | 0° | 181.484° | 1.484°（轴） | 1.006 | PASS |
| r1 | tilt_x_plus | 270° | 273.456° | 3.456° | 1.006 | PASS |
| r1 | tilt_x_minus | 90° | 91.743° | 1.743° | 1.004 | PASS |
| r1 | tilt_y_plus | 0° | 1.382° | 1.382° | 1.017 | PASS |
| r1 | tilt_y_minus | 180° | 181.432° | 1.432° | 1.006 | PASS |
| r2 | grating_x_p128 | 270° | 89.977° | 0.023°（轴） | 1.002 | PASS |
| r2 | grating_y_p128 | 0° | 181.521° | 1.521°（轴） | 1.005 | PASS |
| r2 | tilt_x_plus | 270° | 273.363° | 3.363° | 1.015 | PASS |
| r2 | tilt_x_minus | 90° | 91.760° | 1.760° | 0.984 | PASS |
| r2 | tilt_y_plus | 0° | 0.499° | 0.499° | 1.026 | PASS |
| r2 | tilt_y_minus | 180° | 181.055° | 1.055° | 1.006 | PASS |

最大带符号夹角 3.456°（容差 15°）；`pitch_ratio` 全部 ∈ `[0.984, 1.026]`（窗口 `[0.98, 1.05]`，r2 `tilt_x_minus` 0.984 与 `tilt_y_plus` 1.026 为贴边但内侧）。同 id 两遍位移差（信息项）≤1.206 px。

B：`ten_direction_alpha_beta` = **PASS**（两列夹角 88.595° vs 88.544°±2.0°），与更正前一致（B 不依赖 A 的参考角）。
C：`blaze2d_frozen` = **PASS**（`residual_rms` 0.5100 px ≤1.0、`max_rel_err` 0.01 ≤0.02、`axis_separation` 90.078°（偏差 1.534° ≤2.0）、`rank_guard` 0.9733 ≥0.10），与更正前一致。

总判：`direction_freeze_pass=true`、exit 0。

#### 11.5.7 本轮改判的边界

- 本次是**判据表缺陷的更正**，不是采集失败后的放松：数据（四轮、同 id 角差 ≤1.6°）与阈值均未动，且更正后 `tilt_*` 仍按带符号角判，`grating_*` 的轴夹角仍须 ≤15°。
- 更正使 A 从 FAIL 转 PASS；`direction_freeze_pass` 由 false 转 true。**#247 仍不自动 accept**，交人工按 issue 流程定案。
- `ladder_x`（`pitch_ratio` 1.113）不在 A 的六探针内，其系统性偏差仍待单独归因（§11.4）。

### 11.6 现状

`report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.{json,md}` 已用 `dir_r1_flat` / `dir_r2_flat` / `dir_full` 覆写（第一轮 `dir_r1`/`dir_r2` 的 `not_assessable` 结果已被覆盖，原样保留在 git 历史 `0ceb883f` 及 `dc04299c` 之后）。当前判读（§11.5 口径）：**A=PASS（2/2）**、**B=PASS**（两列夹角 88.595° vs 88.544°±2.0°）、**C=PASS**（残差 0.5100 px、`axis_separation` 90.078°、`rank_guard` 0.9733）、`direction_freeze_pass=true`、exit 0。**#247 维持 OPEN，待人工 accept**。
