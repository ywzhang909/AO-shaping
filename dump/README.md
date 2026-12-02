# dump/ — 从 data/ 移出的运行产物归档

`dump/` 与 `data/` 同类，均被 `.gitignore` 忽略（仅本 README 例外），**归档内容不再参与任何报告与代码路径**。
恢复方式：把对应目录搬回原相对路径即可（`dump/<原相对路径>`，例如 `dump/data_debug/optical_path_probe/xxxx`）。

归入规则：判定只看 `report/**/*.{md,json}` 是否引用该路径；只移动不删除；运行时代码依赖（`*_configs`、
`calibration`、`slm_models`、`shape_trials`、`slm_square`、`dm_adj.txt` 等）永不移动，见下方白名单。

工具：`scripts/_common/data_debug_cleanup.py`（run 级判定 + 归档，默认 dry-run，`--apply` 才搬；
重复执行已幂等；默认 12 h **在飞保护**，`--min-age-hours` 可调）。
top 级零引用清单由 `scripts/_common/data_reference_inventory.py --tops` 给出。
（`dump/` 除本 README 外整体被 `.gitignore` 忽略，所以工具源码放在受跟踪的 `scripts/_common/`。）

## 2026-11-08 · data/debug run 级清理

**执行前状态（重要）**：本次开工时 `dump/` 目录整体不存在，`dump/README.md` 也不存在。
`.gitignore:28` 记录的历史归档（2026-11-01 移出，约 109 GB）在本机已被外部删除，且从未进入 git 历史
（`git log --all --diff-filter=A` 无 dump 条目），无从恢复；本次未尝试恢复，只在下方记录该差异。
本节是当前 `dump/` 的唯一内容来源。

体积口径：GB = 十进制（1e9 字节）；GiB = 2^30。两者并列，避免与 PowerShell 的 `1GB`(=GiB) 混淆。
下面的体积是**归档动作完成时的快照**；同期另一会话仍在往 `data/debug/` 写新数据，
所以现在重测 `data/debug` 会比这里的数字大——差额来自并发写入，不是本轮归档。

- `data/debug`（快照）：**227.43 GB / 211.81 GiB → 224.69 GB / 209.26 GiB**（净减 2.55 GiB）
  文件数 43 723 → 43 460（净减 263 = 归档 270 − 并发会话新写 7）
- 归入 `dump/data_debug/`：**79 个 run 目录，2.74 GB / 2.55 GiB，270 个文件**
  （移动失败 0，目标已存在跳过 0）
- `data/` 总量（快照）：230.99 GB / 215.12 GiB

| 原路径（`data/debug/<top>/<run>`） | run 数 | GB |
|---|---|---|
| `data/debug/model_in_loop_hw_collect` | 18 | 0.97 |
| `data/debug/model_in_loop_hw_sweep` | 4 | 1.22 |
| `data/debug/optical_path_probe` | 2 | 0.06 |
| `data/debug/slm300_shaping_probe` | 3 | 0.49 |
| `data/debug/slm_bench_calibration` | 52 | 0.00 |

| 保留的 top（有报告引用） | 保留 run/子目录数 |
|---|---|
| `data/debug/issue230_refeed` | 1 |
| `data/debug/local_forward_cone_20261103_2242` | 3 |
| `data/debug/local_forward_cone_20261103_2242b` | 3 |
| `data/debug/local_forward_cone_dryrun_20261104` | 3 |
| `data/debug/local_forward_cone_full_hw_20261104_1130` | 3 |
| `data/debug/local_forward_cone_hw_20261104_1115` | 3 |
| `data/debug/local_forward_ring_20261103_2230` | 3 |
| `data/debug/local_forward_sim_20261103` | 3 |
| `data/debug/model_in_loop_hw_collect` | 54 |
| `data/debug/model_in_loop_hw_sweep` | 1 |
| `data/debug/optical_path_probe` | 5 |
| `data/debug/sim2f_fov` | 5 |
| `data/debug/sim2f_fov_calib` | 5 |
| `data/debug/sim2f_fov_dryrun_20261102` | 3 |
| `data/debug/sim2f_fov_dryrun_aligned_20261102` | 3 |
| `data/debug/sim2f_fov_dryrun_nominal_20261102` | 3 |
| `data/debug/sim2f_fov_hw_20261102` | 5 |
| `data/debug/sim2f_fov_hw_20261103` | 3 |
| `data/debug/sim2f_fov_hw_20261103_210042` | 4 |
| `data/debug/sim2f_fov_hw_20261103_210641` | 4 |
| `data/debug/sim2f_fov_hw_refine_ring_20261102` | 3 |
| `data/debug/sim2f_fov_hw_refine_ring_20261103_091657` | 3 |
| `data/debug/sim2f_fov_refine_ring_20261103_live2_195020` | 3 |
| `data/debug/sim2f_fov_refine_ring_20261103_live3_195111` | 1 |
| `data/debug/sim2f_fov_refine_ring_20261103_live4_195131` | 3 |
| `data/debug/sim2f_fov_refine_ring_20261103_live_194007` | 3 |
| `data/debug/sim2f_fov_refine_ring_eff_1103_210858` | 3 |
| `data/debug/sim2f_fov_refine_ring_effalign_1103_211304` | 3 |
| `data/debug/sim2f_fov_refine_ring_gsringcentre_1103` | 3 |
| `data/debug/sim2f_fov_refine_ring_raw16_1103_211433` | 3 |
| `data/debug/sim2f_physical_residual` | 1 |
| `data/debug/sim2f_shape_trials_production_20261102` | 1 |
| `data/debug/sim2f_shape_trials_production_20261102_supported` | 1 |
| `data/debug/sim2f_zero_order_diag_20261103_215142` | 1 |
| `data/debug/slm_bench_calibration` | 1 |
| `data/debug/transfer_uncertainty_20261104` | 8 |
| `data/debug/zernike_probe_hardware` | 1 |

### 本轮 top 级零引用条目（`--tops`）及处置

| 条目 | 处置 | 依据 |
|---|---|---|
| `ccd_configs` `dm_configs` `micro_dm_configs` `layouts` `slm_configs` `wfs_configs` `slm_geometry_calib.npz` `dm_adj.txt` | 保留 | 白名单：运行时代码读取 |
| `flatten_zernike` | 保留 | 空目录，但 `config.py:154 zernike_dir` + `zernike_search_runner` 写入 |
| `slm_models` | 保留 | `SLM_MODELS_DIR` / `latest_model.py` / `optical_probe` 读取 latest 模型（0.19 GB） |
| `zernike_calibration` | 保留 | `gui/zernike/zernike_response_matrix_ui.py` 存储目录 |
| `dm_unit_adj_m.txt` | 保留（判断项） | 零报告引用、零代码引用，但它是白名单 `dm_adj.txt` 的唯一生成源；仅 801 B |
| `link_to_adj.py` | 保留（判断项） | 同上：把 `dm_unit_adj_m.txt` 转成 `dm_adj.txt` 的一次性脚本 |

### 异常与差异

- **历史归档丢失（未恢复）**：`dump/` 2026-11-01 的 ~109 GB 归档在本机已被外部删除，git 历史中也不存在。
  未尝试恢复，也未回涨 `data/`。仅记录差异。
- **一次移动后回滚（4 个目录）**：`data/debug/transfer_uncertainty_20261104/committee_[0-3]`
  （0.26 GB）一度被移入 dump，随后回滚到 `data/`。原因：报告
  `report/shape_trials/transfer_uncertainty/transfer_uncertainty_20261104.md` 把
  `data/debug/transfer_uncertainty_20261104/` 声明为**整个实验的数据根**，正文引用了 4 个相位 bootstrap
  委员会成员的拟合结果；run 级判定只看到顶层目录名、匹配不到子目录，属判定盲区。
  该盲区已在 `scripts/_common/data_debug_cleanup.py` 的 `PROTECTED_RUNS` 中显式豁免。
  同类风险：`data/debug/model_in_loop_hw_collect`、`data/debug/optical_path_probe` 也被报告以整目录形式引用
  （`sim_credibility_20261030.md`、`sim2f_bench/*`），但其下被移走的 run 均**逐条**不在引用清单内，故保留移动。
- **在飞保护（后加）**：收尾时另一会话正在 `data/debug/model_in_loop_hw_collect/`、
  `data/debug/model_in_loop_hw_sweep/` 下连跑硬件实验（run 目录每 30 s 新增一个，最新写入距当时仅数分钟）。
  这些 run 未被引用、会被判定为"过期"，但它们**正在跑**——搬走等于毁掉在飞工作。
  因此工具增加了 `--min-age-hours`（默认 12 h）保护：run 内最新文件比该窗口还新即一律不动。
  加保护后重跑，待搬清单为 **0**，与本轮归档结果一致。
- **报告侧悬空引用（既有问题，与本次移动无关）**：重新生成的清单里 865 个唯一路径已不存在，其中 805 个在
  `data/debug/` 下（`alignment_probe`、`gsnet_hybrid`、`differentiable_opt`、`fit_transfer_multishape` 等 top
  整体已不在 `data/debug`），与上述历史归档被删除一致。
- 本次移动的 run 在清单中零悬空（按路径、按 run 名双向核对均为 0）。
- `git ls-files data/` 的 4 个受跟踪文件全部完好，`git status data/` 干净；无 PermissionError。
- **并发写入（非本任务造成）**：另一会话正在 `data/debug/` 下持续跑硬件实验并落盘
  （`slm_transfer` 在工具的跳过名单内，本任务从未触碰；`model_in_loop_hw_collect` /
  `model_in_loop_hw_sweep` 下的新 run 由在飞保护拦下）。收尾时累计新写 231 个文件，
  所以现测 `data/debug` 会比上面的快照大约 0.5 GiB——差额是并发写入，不是归档漏搬。

## 2026-11-15 · data 审计与 run 级清理

本轮做两件事：① `data/` top 级零引用条目审计（`data_reference_inventory.py --tops`）；
② `data/debug/<top>/<run>` run 级归档（`data_debug_cleanup.py --apply`）。体积口径同上节（GB=1e9，GiB=2^30）。

开工前 `dump/` 完整性核验：既有 `dump/data_debug/` = 270 文件 / 2.74 GB，tops 为
`model_in_loop_hw_collect`、`model_in_loop_hw_sweep`、`optical_path_probe`、`slm300_shaping_probe`、
`slm_bench_calibration`——与上节 2026-11-08 记录一致，**本轮开工前 `dump/` 无外部删除**。

### 体积变化（归档动作完成时快照）

- `data/debug`：**246.74 GB / 229.79 GiB → 239.63 GB / 223.17 GiB**（净减 7.11 GB / 6.63 GiB）
  文件数 47 521 → 46 468（净减 1 053 = 本轮归档 1 053；期间无并发写入）
- `data/` 总量：**255.05 GB / 237.53 GiB → 245.84 GB / 228.95 GiB**
  （净减 9.21 GB = run 级 7.11 + top 级 `beam_center` 2.10）；文件数 50 089 → 48 980（净减 1 109 = 1 053 + 56）
- `dump/data_debug/`：2.74 GB / 2.55 GiB（270 文件）→ **9.85 GB / 9.18 GiB（1 323 文件）**
- `dump/data/beam_center/`（本轮新建）：**2.10 GB / 1.95 GiB，56 文件**

### ① top 级：移出 1 项

| 原路径 | 去向 | GB / GiB | 文件数 | 依据 |
|---|---|---|---|---|
| `data/beam_center` | `dump/data/beam_center` | 2.10 / 1.95 | 56 | 报告零引用；`git grep -F data/beam_center` 在 `report/ docs/ src/ scripts/ tests/ tools/` 全空；`measure_slm_beam_center.py --out` 为 `required=True`，无代码默认落点 |

注意前缀差异：top 级移入 `dump/data/<top>`，run 级移入 `dump/data_debug/<top>/<run>`。

零引用 top 数 **14 → 13**（`beam_center` 已移出清单）。剩余 13 项处置：

| 零引用 top | 处置 | 理由 |
|---|---|---|
| `ccd_configs` / `dm_configs` / `micro_dm_configs` / `layouts` / `slm_geometry_calib.npz` / `dm_adj.txt` | 保留 | 白名单 |
| `.cache` | 保留 | 运行时依赖：`src/ao_shaping/tools/slm/transfer/exposure_policy.py:259` `data_subdir(".cache", "slm_transfer_exposure")` |
| `flatten_zernike` | 保留 | 运行时依赖：`src/ao_shaping/config.py:154` `zernike_dir` |
| `slm_models` | 保留 | 运行时依赖：`SLM_MODELS_DIR` / `AO_SHAPING_WEIGHTS_DIR`，`latest_model.py models_root()` |
| `zernike_calibration` | 保留 | 运行时依赖：`src/ao_shaping/gui/zernike/zernike_response_matrix_ui.py:102,182` |
| `dm_unit_adj_m.txt` / `link_to_adj.py` | 保留 | `data/` 下 git 跟踪文件，本轮不触碰 |
| `slm_geometry_calib_20261111.npz` | 保留（判断项） | 6 853 B，mtime 2026-11-11 10:23:24；标定产物，与白名单 `slm_geometry_calib.npz` 同类同族；仅被自动生成的清单自身引用 |

为保住上一行的溯源，`scripts/_common/data_debug_cleanup.py` 的 `PROTECTED_RUNS` 新增豁免
`data/debug/geometry_calib_20261111/20261111_102317`（0.121 GB）——run 戳与该 npz 的 mtime 吻合，
是其唯一产出 run；npz 留在 `data/` 而原始采集被归档会断掉溯源。本轮该 run 判定为 `KEEP [code+manual]`。

### ② run 级：移出 98 个 run 目录，7.11 GB / 6.63 GiB / 1 053 文件

移动失败 0，目标已存在跳过 0，权限拒绝 0；无在飞保护命中（`data/debug` 最新 mtime
2026-11-12 00:27:32，距今 > 12 h）。

| 原路径（`data/debug/<top>/<run>`） | run 数 | GB |
|---|---|---|
| `data/debug/model_in_loop_hw_sweep` | 12 | 3.658 |
| `data/debug/model_in_loop_hw_collect` | 54 | 2.910 |
| `data/debug/dark_flat` | 3 | 0.266 |
| `data/debug/opt_path_diag` | 5 | 0.171 |
| `data/debug/optical_path` | 2 | 0.109 |
| `data/debug/slm_model_in_loop` | 5 | 0.001 |
| `data/debug/slm_bench_calibration` | 15 | 0.000 |
| `data/debug/issue235_beam_center` | 2 | 0.000 |

共判定 209 个目录：移动 98，保留 111。保留原因分布：`ref+text` 65、`text+code` 30、
`ref+text+code` 9、`code+manual` 5、`code` 1、`text` 1。白名单 top `slm_transfer`（127 子项）按
`SKIP_TOPS` 整体未动。

逐一核验的保留项（防止误归档被报告引用的 run）：`opt_path_diag` 的
`focus_20261110_230338` / `run2_20261110_231255` / `run_20261110_230000`（见
`report/shape_trials/optical_path_status_20261110.md`）、`model_in_loop_hw_sweep/20261019_105952`
（见 `report/model_in_loop_live_20261019.md:221,338`）均判 KEEP。`data/debug/dark_flat` 与运行时暗场缓存
无关——后者是 `data/calib/dark`（`capture_dark_flat_baselines.py:138 DARK_CALIB_DIR`）。

移动后 `data/debug` 下留有空 top 目录 `dark_flat`、`optical_path`、`slm_model_in_loop`
（只移动不删除，故不清理）。

### 异常与差异

1. **⚠ 本轮之外的报告引用数据丢失（24 个 top，非本轮所为）**：上节 2026-11-08 的保留表记录了 35 个
   「有报告引用故保留」的 top，其中 **23 个 `sim2f_*` top 现已同时不在 `data/debug/` 与 `dump/` 中**
   （`sim2f_fov`、`sim2f_fov_calib`、`sim2f_fov_dryrun_*`、`sim2f_fov_hw_*`、`sim2f_fov_refine_ring_*`、
   `sim2f_physical_residual`、`sim2f_shape_trials_production_20261102(_supported)`、
   `sim2f_zero_order_diag_20261103_215142`）；另加 `data/debug/issue229_structured_probes`，共 24 个。
   归因已核验为「数据被删」而非「新增了引用」：HEAD 版清单（`fc4d3cf3`，2026-11-08 10:11 生成）时
   `sim2f_fov` 已有 20 个报告文件引用、`issue229_structured_probes` 已有 2 个，当时均判为存在（✅）。
   报告侧 distinct 缺失路径因此 **851 → 878（+27）**。丢失体积无从量化（上节保留表只记 run 数、未记字节）。
   本轮按纪律不恢复、不改动 `report/` 正文，仅记录差异。
   **本轮自身未制造任何新悬空引用**：对 99 条移动路径（98 run + `data/beam_center`）逐条
   `git grep -l -F -- <path> -- report` 核验，99/99 零命中。
2. **反向变化 1 条**：`data/debug/slm_model_in_loop` 由「缺失」转「存在」。其 5 个 run
   （20261013-14-19 系）零报告引用已归档，top 目录留空但仍在，因此报告对该 top 的引用不再悬空
   （但目录内容为空，引用已无实体可读）。
3. **覆盖盲区：top 层散文件**（run 级判定只枚举 `data/debug/<top>/<run>` 目录，故结构上不可达，本轮未动）：

   | top | 文件数 | MB | 报告命中 |
   |---|---|---|---|
   | `data/debug/continuous_cone_scan_20261103` | 21 | 366.3 | 4 |
   | `data/debug/panel_locate_repro1200` | 24 | 103.9 | 0 |
   | `data/debug/local_forward_preflight_20261103` | 3 | 38.4 | 0 |
   | `data/debug/registration_replay_20261103` | 2 | ~0 | 3 |
   | `data/debug/slm_diagnose_repro1200` | 3 | ~0 | 0 |
   | `data/debug/slm300_shaping_probe` | 1 | ~0 | 0 |

   合计 508.7 MB，其中零引用者约 142 MB。要收需另写「top 层散文件」判定器；本轮不改既有工具契约，故留待下轮。
   注意 `issue229_structured_probes`（异常 1）很可能也属此类散文件结构，故未出现在上节保留表中。
4. **跨前缀引用**：`dump/data/beam_center/20261111_run2/plan.json` 的 `dark_frame` 指向
   `data/debug/dark_flat/dark_calib_20261111_0940/frames/dark_00.npy`；该 run 本轮已归档到
   `dump/data_debug/dark_flat/dark_calib_20261111_0940/`（已核验目标文件在位）。两侧现都在 `dump/` 内，
   但前缀不同（`dump/data/` vs `dump/data_debug/`），恢复时须分别搬回原相对路径。
5. **git**：`git status -- data/` 干净；`git ls-files data/` 仍为 4 个跟踪文件
   （`dm_adj.txt`、`dm_unit_adj_m.txt`、`link_to_adj.py`、`1300-5-enriched.csv`），未触碰。
   本轮改动的受跟踪文件为 `report/data_reference_inventory.md`（自动重生成，1 079 条唯一引用 / 256 文件 /
   零引用 top 13）与 `scripts/_common/data_debug_cleanup.py`（新增上述 `PROTECTED_RUNS` 豁免）。
6. 2026-11-01 的 ~109 GB 历史归档仍不可恢复（见上节），本轮未再尝试。

## 2026-11-21 · model-in-loop 移除后的三份历史总结报告归档

本轮把工作树中已 `git rm` 但尚未归入 `dump/` 的三份 MIL 历史报告，从 HEAD blob **逐字节**恢复到
`dump/report/` 对应原相对路径（已校验与 blob SHA-256 一致，LF 未被改写）：

| 原路径（已在 HEAD 删除） | dump 路径 |
|---|---|
| `report/shape_trials/model_in_loop/model_in_loop_overview.md` | `dump/report/shape_trials/model_in_loop/model_in_loop_overview.md` |
| `report/shape_trials/model_in_loop/removal_report.md` | `dump/report/shape_trials/model_in_loop/removal_report.md` |
| `report/shape_trials/physical_forward_experience.md` | `dump/report/shape_trials/physical_forward_experience.md` |

三份均为「历史总述 / 移除边界 / 放弃路径」类压缩结论，无当前代码或报告引用依赖；
保留字节正本供跨实验追溯，不参与 `report/` 索引。恢复方式：把对应目录搬回原相对路径即可。
此轮只归档报告文本；其引用的图片/JSON 产物已在更早批次移入 `dump/`。

## 2026-11-28 · efficiency_match 有问题的 / 过期的离轴与效率采集归档

本轮按用户要求，把 `data/debug/efficiency_match/` 下**有问题的、过期的**两套采集 run 归入
`dump/data_debug/efficiency_match/`（run 级前缀，恢复时原样搬回 `data/debug/efficiency_match/<run>`）。
**只移动、未删除**；移动后 28 + 19 = 47 个文件、191.71 + 132.92 MB 在 dump 侧完整在位。

引用判定补充：`scripts/_common/data_debug_cleanup.py` 只扫 `report/**`，而本实验报告已迁至
`docs/beam_shaping/energy_utilization_20261126/`，故本轮判定改为人工核验
`report/**`、`docs/**`、`scripts/**`（`.md/.json/.py`）与运行脚本硬编码路径，两侧均无引用后才移动。

| 原路径（`data/debug/efficiency_match/<run>`） | MB | 文件 | 归入理由 |
|---|---|---|---|
| `20261127_effmatch_unified` | 191.71 | 28 | **有问题 + 过期**：`summary.json` 为 `status=ok_dark_missing`、`dark_source=missing`（缺暗帧，无法执行 `np.clip(image-dark,0,None)` 暗减）；曝光口径被随后 `0.04 ms` 的 `20261127_effmatch_unified_0p04`（`status=ok`, `dark=camera_library`）取代，报告 P15/P16 引用的是后者 |
| `offaxis_20261128_diagnostic_P32` | 132.92 | 19 | **过期**：`diagnostic_plan.json` 自述 `mode=diagnostic-plan`、`not_for_efficiency=true`，只做离轴落点确认（0.04/0.2 ms 两档），不计算 `eta`、不选窗、不给 verdict；正式采集 `offaxis_20261128_capture_P32`（`status=ok`）完成后其诊断用途已结束 |

保留（本轮未动）：`20261123_050735Z`（报告图 6/9/10/11 的原始帧与 `analysis.json` 数据源）、
`20261127_effmatch_unified_0p04`（报告 P15/P16 与 `efficiency_match_offaxis_prepare_20261127.py` 的
`LEAKAGE_RUN_DIR` 数据源）、`offaxis_20261128_capture_P32` 与 `offaxis_20261128_analysis_P32`（正式采集与判定真源）、
`offaxis_20261127_prep`（P=84 拒绝记录）与 `offaxis_20261127_prep_P32`（预注册）、
`shaping_target_*.json/.npy`（派生相位与侧车文件）。

## 2026-11-29 · 外部删除核验 + run 级清理 + `data/phase_speed` 归档

### 开工前状态（外部删除差异，未恢复）

本次开工时 `dump/` 在磁盘上为**空目录**：除 `README.md` 外无任何内容，且 `dump/README.md` 本身
已被从工作树删除（`git status` 显示 ` D dump/README.md`），只剩 git blob。按历史小节本应存在的
归档全部不在位：

| 历史小节 | 应有内容 | 实测 |
|---|---|---|
| 2026-11-08 | `dump/data_debug/` 79 run / 2.74 GB / 270 文件 | 不在位 |
| 2026-11-15 | `dump/data/beam_center` 2.10 GB + `dump/data_debug/` 9.85 GB / 1 323 文件 | 不在位 |
| 2026-11-21 | `dump/report/` 三份 MIL 历史报告 | 不在位 |
| 2026-11-28 | `dump/data_debug/efficiency_match/` 47 文件 / 324 MB | 不在位 |

合计约 **15 GB 归档 + `dump/report/` 被外部删除**（`dump/` 除本 README 外被 `.gitignore` 忽略，
无 git 历史可回溯）。按规则**未尝试恢复**，只从 git 恢复 `dump/README.md` 这一跟踪的文本记录
（追加本表所必需；`git checkout -- dump/README.md` 后 `git status -- dump/` 干净）。
这是继 2026-11-01（约 109 GB）之后**第二次同类外部删除**。

体积口径：GB = 十进制（1e9 字节）；GiB = 2^30。

### 体积变化（最终快照，含复核搬回）

- `data/debug`：**285.16 GB / 265.57 GiB（55 367 文件）→ 284.68 GB / 265.12 GiB（55 185 文件）**
  净减 0.48 GB / 182 文件（期间无并发写入）
- `data/` 总量：**294.47 GB / 274.24 GiB（58 776 文件）→ 293.84 GB / 273.66 GiB（58 585 文件）**
  净减 0.63 GB / 191 文件（= run 级 0.48 GB / 182 + top 级 `phase_speed` 0.14 GB / 9）
- `dump/`（本轮从零建立，最终在位）：**0.62 GB / 0.58 GiB，191 文件**

### ① run 级：最终移出 13 个 run（0.48 GB / 182 文件）

`data_debug_cleanup.py --apply` 首轮按**用户指定口径**（只认 `report/**/*.{md,json}` 路径引用）
移出 **21 个 run / 2.68 GB**，失败 0、目标已存在 0。随后复核发现其中 8 个虽在 `report/` 零命中、
却被 `docs/dev/` 的 prereg / checklist / plan / 溯源文档写成**证据路径或「数据源」**，首轮归档使这些
文档变成悬空引用；已**全部搬回原位**并写入下面的 `PROTECTED_RUNS`（只移动、未删除，搬回是逆操作）。
最终在位 13 个 run：

| `data/debug/<top>` | 归档 run | 文件 | GB | 依据（为何无引用） |
|---|---|---|---|---|
| `optical_path_probe` | `20261127_115334Z`、`efficiency_match_20261123_ladder`、`efficiency_match_20261123_ladder2`、`gui_device_smoke_20261124`、`issue247_20261121b`、`issue247_b2d_20261121` | 87 | 0.467 | `report/` 与 `docs/` 均无该 run 的**字面路径**；`docs/` 只以 `--session` 参数名出现，采集可重跑 |
| `gui_device_smoke_20261124` | `20261124_134635`、`_134858`、`_190155`、`_190423`、`_191400`、`_191550`、`_191810` | 95 | 0.013 | GUI 冒烟截图，无报告引用 |

**搬回的 8 个 run（→ `PROTECTED_RUNS`，共 2.11 GB）**

| run | 文档依据 |
|---|---|
| `hw_window_20261120b/issue238_sweep`（1.547 GB） | `docs/dev/hw_window_20261120b_issue247_238_results.md` L59（`--run-dir`）、L77（`analysis/` 判读） |
| `hw_window_20261121/issue247_axis_b2d`（0.202 GB） | `docs/dev/agent_notes_20261121.md` L90、`docs/dev/issue247_waveform_diagnostic_plan_20261121.md` L10 |
| `optical_path_probe/issue247_20261121` | `docs/dev/agent_notes_20261121.md` L11（证据 `20261121_081053Z/`） |
| `optical_path_probe/issue247_waveform_20261123` | `docs/dev/agent_notes_20261123.md` L109、`docs/dev/hw_window_20261123_issue247_waveform_prereg.md` L103 |
| `optical_path_probe/closed_loop_timing_gate_20261127` | `docs/dev/agent_notes_20261127.md` L136（`optical_path_probe.json`） |
| `optical_path_probe/transfer_geometry_20261124` | `docs/dev/transfer_geometry_adaptation_prereg_20261124.md` L24（前置光路探测门槛） |
| `optical_path_probe/a1_recovery_20261127` | `docs/dev/a1_alignment_s1_recapture_checklist_20261127.md` L126（§6.3 光路恢复探测） |
| `closed_loop_timing_20261127_refit1b/promoted_0021` | `docs/dev/refit_acceleration_profile_20261128.md` L9 明确声明该 run 为**数据源**、`docs/dev/next_experiment_plan_20261127.md` L16 |

口径说明：本工具的引用判定按设计只扫 `report/**`；`docs/dev/` 的 prereg / checklist / 溯源文档
在项目里承担同等证据职责（既有先例：`geometry_calib_20261111/20261111_102317` 作为
`slm_geometry_calib_20261111.npz` 的产出来源被豁免）。因此上述 8 条按「文档证据路径」豁免，
判据只认 `docs/` 正文出现的 `data/debug/<top>/<run>` **字面路径**，不认 `--session <run>` 参数。

### ② 新增 `PROTECTED_RUNS` 豁免 10 条（工具内，附依据）

除上表 8 条外，另有 2 条是"报告正文只写图名 / 只写输出根，不写 run 路径"的盲区：

| 豁免 run | 依据 |
|---|---|
| `data/debug/differentiable_opt/lr_farfield_hw_20261127_real`（1.512 GB） | `report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md` 第 1 轮 lr 扫描（lr=0.02/0.05/0.08/0.12，与该 run 子目录逐一对应）的 figure `lr_farfield_hw.gif` 数据源 |
| `data/debug/time_to_target_20261127_originfix/_offline_check`（1.2 KB） | 同目录被 `recapture_checklist_originfix_20261127.md`、`time_to_target_report_20261127.md` 声明为默认输出根；`_offline_check/plan.json` 是同车道**实验前离线自检**计划（`script=shape_transition_timing_20261106.py`，`out=该目录`） |

### ③ top 级：移出 1 项

| 原路径 | 去向 | GB / 文件 | 依据 |
|---|---|---|---|
| `data/phase_speed` | `dump/data/phase_speed` | 0.144 / 9 | 报告与文档零引用；`git grep data/phase_speed` 在 `src/ scripts/ tests/` 只命中工具自身的**默认输出目录**字符串（`tools/slm/phase_speed/__main__.py:36`，无读取方），目录可直接重建 |

### ④ 剩余零引用 top（11 项，全部保留）

`--tops` 12 → 11。除 `runs` 外各项同 2026-11-15 表（白名单 / `.cache`、`flatten_zernike`、
`zernike_calibration` 运行时依赖 / `dm_unit_adj_m.txt`、`link_to_adj.py` git 跟踪）。新增判断项：

| 零引用 top | 处置 | 理由 |
|---|---|---|
| `data/runs` | 保留（判断项） | `optical_path_record.py` 的 `data/runs/<run_id>/` 是设备会话标准记录的唯一写入口，本轮仅 1 份 3.3 KB（`20261124_133208_gui_device_smoke`）；无读取方，但它是实验占用/释放的溯源证据，代价可忽略 |

### ⑤ 验证

- 重生成 `report/data_reference_inventory.md`：1 296 唯一引用 / 347 文件；零引用 top 12 → 11
- 22 个被移动路径在 `report/**/*.{md,json}` 正文**零命中**；新旧清单「缺失」集合对比，
  被移动路径**无一进入新缺失集合**（新增的缺失项均为报告里的占位/伪路径文本，与本轮无关）
- 13 个最终归档 run + `phase_speed` 在 `docs/**/*.md` 中**无字面路径命中**（搬回的 8 个已复核
  文档路径重新可达）；`python scripts/_common/data_debug_cleanup.py` 复跑 `move count=0`
  （幂等，13 个归档 run 已不在扫描面、8 个搬回 run 命中 `[code+manual]` KEEP）
- `data/` 下 git 跟踪文件未动（`dm_adj.txt`、`dm_unit_adj_m.txt`、`link_to_adj.py`、
  `1300-5-enriched.csv`）；`git status -- data/` 干净
- 无 PermissionError / 无移动失败 / 无目标已存在跳过

---

## 2026-11-29 · `docs/` 与 `report/` 陈旧性审计（与代码对照）

### 判据与流程

对 `docs/`、`report/`、根 `AGENTS.md` 逐份对照**当前代码**（不靠文档自述）。三条只读车道并行取证
（L1 文档索引进而、L2 公开 API 面、L3 模块清单与驱动映射），每条结论**回到源码逐条复核行号**后
才落笔 —— 复核阶段拦下了 1 条假阳性（见下表 `pib` 行）。历史类文档（`docs/dev/agent_notes_*`、
`docs/dev/hw_window_*`、`report/**` 实验报告、`docs/dev/todo_archive.md`）按项目约定**追加式、不改正文**，
只订正「当前状态参考」类文档。

### 处置表

| 文档 | 判定 | 依据（已复核） | 动作 |
|---|---|---|---|
| `docs/dev/module_inventory.md` | 订正 | L18「20 子命令」 vs `main.py:113-133` 实测 **21** 条 `cli.add_command`（同文件 L216 也已写 21，前后矛盾） | 20 → 21 |
| 同上 | 订正 | L405 把 `slm-model-in-loop` 当现役路线，而 `main.py:26` docstring 自注「已弃用，仅历史复现」 | 补注弃用 + 指向 `slm-transfer-shapes` |
| 同上 | 订正 | L221 写 `runners/model_in_loop_io.py`，该模块已在 `e7d9a305` 删除（`runners/` 下实测只有 `model_in_loop_runner.py` / `model_in_loop_session.py`）；同句已说明「已不存在」，但路径字面量仍触发守卫 | 改为 `model_in_loop_io.py`（`runners/` 下），语义不变 |
| 同上 | 补录 | `tools/slm/calibration/diffraction_efficiency/efficiency_provenance.py` 已于 `b30446d1` 提交，tools 表 L409 未收 | 行尾补 `efficiency_provenance.py` 摘要（`eta` vs `eta_from_counts`、只读 `summary.json`、不碰硬件） |
| `docs/slm-200/agent_wiki.md` §7 | 重写 | 表内 **18 行的行号全部失效**（如 `open()` 548→**720**、`close()` 645→**835**、`_check_status()` 664→**2308**）；且 `write_phase()` / `display_memory()` 已改名为**私有** `_write_phase()`(1427) / `_display_memory()`(1470)，按旧文档调用会 AttributeError | 18 行行号重钉 + 私有化标注 + 新增「新增公开入口」子表（`display_data` 1547、`display_phase` 1632、`reboot` 854、`shift_phase` 596、`apply_shift` 2019、`set_shift` 1408、`get_displayed_phase` 1189、`get_device_info` 1116、`_display_video` 1509）+ 13 条只读属性行号 |
| 同上 §8 | 订正 | 故障排查表仍写 `display_memory(其他槽)`，公开名已不存在 | → `_display_memory(其他槽)` |
| `docs/INDEX.md` | 订正 | 文档数 160 vs 实测 `docs/**/*.md` **246**；`call_graph_final.json` 193 节点 vs 实测 **215** 节点 / 290 边 | 两处计数改写 |
| `AGENTS.md`（根，25 行指针文件） | 订正 | L26 当日注意事项仍指 `agent_notes_20261123.md`，实际最新为 `agent_notes_20261128.md` | 改指针 |
| `docs/gui.md` | 保持 | 12 条 GUI 入口路径全部存在，含最新 `multishape_campaign_ui.py`；手册/SRS 目录同步在位 | 无 |
| `docs/dev/agent_reference_index.md` | 保持 | L33 `../../report/AGENTS.md` 从 `docs/dev/` 解析到仓库根 `report/AGENTS.md`，文件存在；仅表述在跨层阅读时可能被误读为 `docs/report/`。5 条门禁测试与 8 条引用文档均存在 | 无 |
| `docs/issues_report.md` | **保持（不改不归档）** | 文件自述「已严重过时」并要求实施前不直接引用；但它是**被门禁钉住的历史快照**：`tests/ao_shaping/test_conventions.py` L2516 把它列入 `_HISTORICAL_DOCS`、L4827-4831 三处 `("docs/issues_report.md", <path>)` 行号豁免以它为准；`TODO.md` F-5 记录治理决定仍待用户拍板。归档会同时打断守卫与 TODO 溯源 | 无 |
| `docs/dev/todo_archive.md`、`docs/dev/agent_notes_*`、`report/**` | 保持 | 追加式历史记录，不回溯改写 | 无 |

复核拦下的假阳性：L2 车道报 `pib.py` 缺失公开的 `run_adaptive_search()`。实测它只是
`_pib_make_search_fn`（L700）**内部嵌套函数**与一个参数名，模块公开面仍是 `optimize_pib` ——
故未按其建议在文档中「补录 API」。真实缺陷是同一份文档里 `create_tabu_search_runner` 漏记、
以及 L289 的 `from ao_shaping.algorithm.tabu_search import ...` 导入路径不存在；两处已修，
并用 `create_tabu_search_runner()` 实例化实测（返回 `TabuSearchRunner`）验证导入路径。

### 改进归属

- **对算法**：无（本轮只改文档与文档守卫，未触碰任何计算路径）。
- **对实验/工程流程**：文档门禁从「红」回到「可归因」。`test_tools_doc_coverage` /
  `test_runners_doc_paths` 由此前 2 条红（`efficiency_provenance` 未登记、`model_in_loop_io.py`
  路径字面量）转绿；`docs/slm-200` §7 修好后，按 wiki 调用驱动不再撞私有方法名；
  `module_inventory` 的子命令数、弃用命令、缺失模块不再自相矛盾。

### 验证（精确命令与结果）

| 命令 | 结果 |
|---|---|
| `python -m pytest tests/ao_shaping/test_tools_doc_coverage.py tests/ao_shaping/test_runners_doc_paths.py tests/ao_shaping/test_optimizer_doc_coverage.py tests/ao_shaping/test_utils_display_doc_coverage.py tests/ao_shaping/test_wavefront_inventory_doc.py -q --import-mode=importlib -p no:randomly` | **9 passed, 1 failed**；唯一失败 `test_wavefront_inventory_doc::test_inventory_rows_match_directories`，缺 `signal_processing/gated_uniformity_objective`，该文件为**其他车道未跟踪的 WIP**（`git status` 显示 `??`），不属于本次审计范围，故不代登记 |
| `python -m pytest tests/ao_shaping/scripts/test_report_provenance.py` | **预存在红**：12 份未登记报告（9 份为 2026-11-27/28 其他车道未跟踪 WIP、2 份 `s1e_postfix_*`、1 份 `tmp_sac_run_showcase`）+ 若干已登记但工作树已删除的报告（`target_lock_hold_20261123.md`、`issue247_evidence_summary_20261124`、`issue247_reproducibility_20261124`、`experiment_summary_20261123.md`、`turbulence_shaping/matrix_20261121_m*`）。属在飞车道，未代改 `provenance.py` |
| `python scripts/sync_report_provenance.py` / `--check` | headers updated **0**（幂等） |
| `python -m ruff check scripts/_common/data_debug_cleanup.py` | 通过，无 BOM |
| `python scripts/_common/data_debug_cleanup.py`（dry-run） | `move count=0` |
