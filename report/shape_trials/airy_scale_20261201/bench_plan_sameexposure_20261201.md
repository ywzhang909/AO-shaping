# 艾里同曝光重采上机清单（2026-12-01）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/airy_sameexposure_capture_20261201.py`](../../../scripts/slm/airy_sameexposure_capture_20261201.py)
> **数据/关联脚本**: [`scripts/slm/airy_scale_probe_20261201.py`](../../../scripts/slm/airy_scale_probe_20261201.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/capture.py`](../../../src/ao_shaping/tools/slm/transfer/capture.py)
> **运行环境**: 离线准备 + 上机一次；采集时占 SLM #1、大恒 CCD（cam 0）、激光，判读纯离线
> **说明**: 「迁移学习闭环整形」的艾里标定复核轮。所有数字来自 `direction_abba_20261201_r2` 落盘 manifest / npz 与 `airy_scale.json`，以及对 `data/slm_geometry_calib_20261111.npz` 的直接读取；本清单不含估算值以外的推算，推算处均标注口径。
<!-- provenance:end -->

## 摘要

`airy_scale_20261201` 的判读给出 **6 条 warnings**，其中两条指向跨采集的偏差：`Ky` 相对 `data/slm_geometry_calib_20261111.npz` 偏 **0.708%**，`FWHM` 偏 **7.21%**。两条都落在同一个嫌疑上——r2 里零相位参考探针（`exposure_ms=0.066`）与 4 条/轴斜坡探针（`exposure_ms=0.124`）**不在同一曝光下**。本轮把「参考 + 斜坡」压进同一个曝光，一次采集 10 探针 / 50 帧，用来把这两条偏差分到「曝光/亮度」还是「台架/口径」名下。

三条离线结论先说清楚（细节见 §1）：

1. `K` 是**位置比**，曝光与激光功率都被比值抵消，所以同曝光重采**不会**改变 `K` 的数值；它的作用是给出一次与 r2 曝光完全对齐的**独立复核**，把 0.708% 的归属判死。
2. `FWHM` 只由 `reference_start` 单帧决定，同曝光重采同样**不会**改变它；7.21% 只能是跨会话的口径/离焦差。本轮真正的增量是**会话内**漂移的量化（新增 `reference_end` 判读块）。
3. 判读脚本已加 `reference_end` 块：在 r2 上跑出 **FWHM 14.293 → 13.908 px（−2.69%）**、**峰值功率 −21.4%（按 counts/ms 归一）**、质心漂移 **0.60 px** —— 即 r2 这一次会话内部，激光功率已经掉了两成。这条以前看不见。

## 1. 要消除的两条偏差及其可判定性

| 指标 | r2 实测 | npz 基线 | 偏差 | 可能来源 | 同曝光重采能否改变它 |
|---|---|---|---|---|---|
| `K_y` | 7574.97 px/period | 7628.99 | **+0.708%** | 标定口径（`K = 间距 × 周期`，单帧 ±1 落点）或曝光相关亮度分布 | 否（比值量）。可**判定**归属：仍 ≈7575 ⇒ 台架/口径差；升到 ≈7620 ⇒ 曝光/亮度相关 |
| `FWHM` | 14.293 px | 15.404 px | **−7.21%** | 跨会话离焦 / 光斑尺寸 / 剖面口径 | 否。可**量化**会话内漂移（`reference_end`） |

对照量（同一份 r2 判读，落盘 JSON 复核）：`K_x` 7550.95（偏 npz 0.061%）、`f_mean` 0.12510 m（偏标称 0.081%）、`r0` 16.943 px、`D_eff` 4.352 mm、建议目标边长 `side` 33.89 px。

## 2. 离线已完成的部分（上机前不需再做）

| 项 | 状态 | 证据 |
|---|---|---|
| 固定曝光锁 `--exposure-lock-ms` | 已提交 `ad51ce10` | 三态：缺省 = 逐探针阶梯；`auto` = 首探针阶梯落定后锁定；正数 = 全程锁死（参考探针也不跑阶梯） |
| 锁定态判死 | 已提交 | 无阶梯可退，饱和 / 低于噪声底当场 `RuntimeError`，带 despiked peak、饱和像素数、噪声底数字 |
| 本脚本探针族 | 已改 | `RAMP_PERIODS = (64, 128)`，10 探针 / 50 帧，与 r2 逐条可比 |
| 判读 `reference_end` 块 | 已改 | 新增会话末零相位参考判读 + 两条漂移警告（FWHM >2%、峰值 >10%） |
| 自检 | 通过 | `self-test OK: probes=10 frames=50 lock='auto' ramp_periods=[64, 128]`，`EXIT=0` |
| plan-only | 通过 | `EXIT=0`，`exposure_lock='auto' seed_exposure_ms=0.066 post_acquire_delay_s=210` |
| r2 回归 | 逐位一致 | `ramp` / `cross_checks` / `geometry` 与 `airy_scale.json` 完全一致；仅新增 `reference_end` 与两条新警告，无警告丢失 |
| ruff | 通过 | 两个脚本 `All checks passed!` |

r2 上的新增 `reference_end` 判读（落盘 JSON 原文）：

| 字段 | 值 |
|---|---|
| `exposure_ms` | 0.068（vs `reference_start` 0.066，`identical_exposure=false`） |
| `fwhm_diameter_px` | 13.908 |
| `fwhm_rel_dev_vs_reference` | **+2.69%**（14.293 → 13.908） |
| `peak_ratio_vs_reference` | **0.7858 ⇒ −21.4%** |
| `centroid_shift_norm_px` | 0.603 |

## 3. 上机前检查

1. **设备空闲**：确认无其他会话持有 `C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`。
2. **背对背纪律**：上一会话若刚 close 过 SLM，必须空等 ≥ 210 s 再开（SLM #1 背对背 open/close 会假死）。脚本 `--post-acquire-delay-s 210` 已默认，别调小。
3. **光路**：先确认零相位斑可见（r2 的 `reference_start` 斑心在列 1228.2 / 行 1103.6，窗口未裁；今天应落附近）。若看不见零级，先查 SLM 相位自检与激光功率，别直接开采。
4. **输出目录**：`--execute` 要求 `--out` 不存在（`exist_ok=False`）；`data\debug\slm_transfer\airy_sameexposure_20261201` 必须当前不存在。
5. **先跑 plan-only 核对探针清单与锁值**，再用同一命令加 `--execute`。

## 4. 上机命令

```powershell
# 4.1 计划核对（不占设备，只打印探针、帧数、锁值与规则）
.\.venv\Scripts\python.exe scripts\slm\airy_sameexposure_capture_20261201.py `
  --out data\debug\slm_transfer\airy_sameexposure_20261201

# 4.2 采集（占 SLM #1 / 大恒 CCD cam0 / 激光）
.\.venv\Scripts\python.exe scripts\slm\airy_sameexposure_capture_20261201.py `
  --out data\debug\slm_transfer\airy_sameexposure_20261201 --execute
```

实参说明（全部为脚本默认值，命令行显式写出只为可审计）：

| 参数 | 值 | 含义 |
|---|---|---|
| `--exposure-lock-ms` | `auto`（缺省） | 首个探针 `reference_start` 跑阶梯落定后锁定；其余 9 条探针共用该曝光 |
| `--exposure-ms` | 0.066 | 相机初始曝光，同时是阶梯种子 |
| `--exposure-max-steps` | 6 | 阶梯上限；`target` 取库默认 0.45，接受带 `(0.25, 0.8)` |
| `--frames` | 5 | 每探针 5 帧（噪声需帧间散布） |
| `--grid` | 128 | SLM 相位网格边长 |
| `--seed` | 20261201 | 与 r2 同 seed ⇒ 斜坡相位逐位相同 |
| `--post-acquire-delay-s` | 210 | 持锁后、开设备前的空等 |
| `--wait-until-idle` | 120 | 等 bench.lock 释放的上限 |

探针清单（10 条，顺序固定）：`reference_start`、`ramp_x_64_-1`、`ramp_x_64_1`、`ramp_x_128_-1`、`ramp_x_128_1`、`ramp_y_64_-1`、`ramp_y_64_1`、`ramp_y_128_-1`、`ramp_y_128_1`、`reference_end`。

## 5. 预期数字：锁定后各探针的量程占用

`s` = r2 实测峰值按 `counts/ms` 折算到 0.066 ms（`peak × 0.066 / exposure_ms`），满量程 4095：

| 探针 | r2 实测 `exposure_ms` | r2 峰值 | 折算 @0.066 | 占满量程 | 与 `reference_start` 之比 |
|---|---|---|---|---|---|
| `reference_start` | 0.066 | 2283 | 2283 | **55.8%** | 1.00 |
| `ramp_x_64_-1` | 0.124 | 1860 | 990 | 24.2% | 0.43 |
| `ramp_x_64_1` | 0.124 | 2682 | 1428 | 34.9% | 0.63 |
| `ramp_x_128_-1` | 0.124 | 2696 | 1435 | 35.0% | 0.63 |
| `ramp_x_128_1` | 0.124 | 1856 | 988 | 24.1% | 0.43 |
| `ramp_y_64_-1` | 0.124 | 2845 | 1514 | 37.0% | 0.66 |
| `ramp_y_64_1` | 0.124 | 1832 | 975 | 23.8% | 0.43 |
| `ramp_y_128_-1` | 0.124 | 2312 | 1231 | 30.1% | 0.54 |
| `ramp_y_128_1` | 0.124 | 1848 | 984 | 24.0% | 0.43 |

两种锁值情景（斜坡与参考之比与曝光无关，故斜坡占用可直接按比例读）：

| 情景 | 锁定值 | 参考探针占用 | 斜坡占用区间 | 最暗斜坡绝对值 |
|---|---|---|---|---|
| 阶梯维持种子 | 0.066 ms | 55.8% | 23.8–37.0% | ≈ 975 counts |
| 阶梯按 `target=0.45` 收敛 | ≈ 0.053 ms | ≈ 45% | 19–30% | ≈ 790 counts |

噪声底（r2 `reference_start` 成片实算）：`median=15.0`、`sigma=0.593`、`threshold=17.372`。即使按最暗情景，斜坡最暗点 ≈790 counts，是阈值的 **45 倍**、噪声 σ 的 1300 倍，锁定判死不会误触发。

**注意**：r2 已实测会话内功率漂移 −21.4%。若今天激光更弱、首探针阶梯自动抬高锁值（或压低），扫描区间的上/下界随之平移；**以 `_optical_probe.json` 的 `exposure_lock` 块（实测落位 `{"requested":"auto","locked_ms":0.066}`）与 `manifest.json` 行内 `exposure_locked_ms`（仅 `reference_start` 之后 9 条探针带值，均为 0.066）为准，不要按本表假设锁值。**

## 6. 采后判读

```powershell
# 判读新采集（默认写回 report/shape_trials/airy_scale_20261201/airy_scale.json）
.\.venv\Scripts\python.exe scripts\slm\airy_scale_probe_20261201.py `
  --run data\debug\slm_transfer\airy_sameexposure_20261201
```

先跑一遍到临时路径（`--out-json` 指到 `%TEMP%`）核对数字，再决定是否覆盖 `airy_scale.json`（覆盖即更新本目录的标定结论）：

```powershell
.\.venv\Scripts\python.exe scripts\slm\airy_scale_probe_20261201.py `
  --run data\debug\slm_transfer\airy_sameexposure_20261201 `
  --out-json C:\Users\zhangh\AppData\Local\Temp\opencode\airy_sameex_bench.json
```

三方对照（数字全部从落盘 JSON 取）：

| 量 | 新采集（待填） | r2 | `slm_geometry_calib_20261111.npz` |
|---|---|---|---|
| `K_x` px/period | | 7550.95 | 7555.52 |
| `K_y` px/period | | 7574.97 | 7628.99 |
| `FWHM` px（`reference_start`） | | 14.293 | 15.404 |
| `f_est` m | | 0.12510 | （由 `K_x` 反解 0.124979） |
| `reference_end` FWHM 漂移 | | −2.69% | — |
| `reference_end` 峰值漂移 | | −21.4% | — |

判定分支（写进采后报告的硬判据）：

1. `K_y` 仍 ≈7575（\|偏差\| ≤ 0.3%）⇒ **0.708% 是台架/口径差**：npz 的 `K = 间距 × 周期` 单帧落点口径与斜坡反解口径不同轴，与曝光无关；`Ky` 记作历史口径差异，不再追。
2. `K_y` 升到 ≈7620（±0.2%）⇒ **曝光/亮度相关**：r2 的 `Ky` 偏低来自非同一曝光下的斑形不对称；同曝光重采即可对齐 npz。
3. `FWHM` 与 r2 差 >2% ⇒ 跨会话光斑尺寸已变（离焦/光路/温度），`r0`、`D_eff`、`side` 必须按新采集重算，旧值只对 r2 目录成立。
4. `reference_end` FWHM 漂移 >2%、峰值漂移 >10% ⇒ 会话内不稳：`K` 不受影响（比值量），但功率归一证据必须写进报告，且下一次标定应与本次间隔缩短。
5. 斜坡角轴：`ramp` 的 4 点（@64、@128 各两向）线性残差应仍在 ±2 px 内；若单周期或单方向明显离群，才是周期非线性/轴倾斜问题（r2 全部点在 ±1.45 px 内，跨周期高度线性，`K` 的 0.708% 不可能来自周期混用）。

## 7. 失败分支与备选

| 现象 | 脚本行为 | 处置 |
|---|---|---|
| 某探针 despiked peak ≥ 4095 | `RuntimeError`：`a locked exposure has no ladder to back off -- lower --exposure-lock-ms`，数据保留、设备释放 | 显式降锁值：`--exposure-lock-ms 0.09`（或按报错里的 peak 数字折算到 ≤70% 量程）重跑；`--out` 换新目录 |
| 某探针降到自身噪声底 | `RuntimeError`：带 median / sigma / threshold 三项 | 先查激光是否掉功率、SLM 相位是否显示；确属过暗则显式抬到 `0.08–0.10` |
| 参考探针阶梯不收敛 | `adapt_exposure` 报不收敛 → 探针记录 `status != ok` | 本次采集作废重跑；先确认零级斑可见 |
| SLM 驱动板假死（`ReadSU=-1000`） | 开设备即报错 | 手动重启驱动板，之后空等 ≥ 210 s 再跑 |
| `--out` 已存在 | `--execute` 拒绝（`exist_ok=False`） | 换目录名（勿复用 r2 目录，采集目录不可复用） |
| 中途 Ctrl-C | `finally` 释放设备，目录保留（数据可判读） | 复用该目录判读，不重采 |

## 8. 占机预算与硬件纪律

| 阶段 | 时长（估） | 占用 |
|---|---|---|
| 等 `bench.lock` 空闲 | ≤ 120 s（空闲则立即） | 仅锁 |
| 持锁后空等（背对背纪律） | **210 s** | 锁（不开设备） |
| SLM/CCD 打开 + 零相位验证 | ~20 s | SLM #1、大恒 CCD cam0、激光 |
| 10 探针 × 5 帧（含每探针 0.6 s 显示 settle，首探针阶梯 ≤6 档） | ~20–40 s | 同上 |
| 关闭与释放 | ~10 s | — |
| 合计 | **约 4.5–5.5 分钟** | — |

采集结束后必须报告：占机起止时刻、SLM #1 / 大恒 CCD cam0 / 激光的占用与释放、`bench.lock` 释放、`_optical_probe.json` 的 `exposure_lock` 块实际锁值与 `manifest` 行内 `exposure_locked_ms`、每探针峰值（是否落在 §5 预期区间）。

## 9. 本轮改动清单（提交范围）

| 文件 | 改动 |
|---|---|
| `scripts/slm/airy_sameexposure_capture_20261201.py` | 斜坡周期 `(64, 128)`，探针 6 → 10、帧 30 → 50；`expected_labels`、`self_test`、计划文档字段同步 |
| `scripts/slm/airy_scale_probe_20261201.py` | 新增 `REFERENCE_END_LABEL`、`_reference_end_block`、两处漂移警告、`report["reference_end"]`、§3 会话末参考表 |
| 本文件 | 上机清单 |

`src/ao_shaping/tools/slm/transfer/capture.py` 的曝光锁实现与两个测试文件已在前一提交 `ad51ce10` 中，本批不含。
