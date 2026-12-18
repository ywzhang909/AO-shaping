# 诊断 A / B 结论（只读）

> **状态**：只读诊断，未写 `data/`，未改任何已登记文件，未打开设备，未取锁，未发起 `--live`。
> **依据**：2026-12-18 用户授权（诊断 A、B 只读可执行；A 结果出来前不批准离线重算相位盘）。
> **前置**：候选清单见 [merged_segments_capture_readonly_diagnostics_20261218.md](merged_segments_capture_readonly_diagnostics_20261218.md)。

## A. 四块冻结相位盘：全部不存在，且不能以路径搬迁解释

> **后续（2026-12-18，同日）**：`transfer` 两盘的「登记路径已不在磁盘」成立，但登记的关键路径只在 `target_phase_tool_20261211/phases` 下找，未核对生成该批次的输入目录；按经验证存在的源相位盘修正登记后，四个冻结 SHA-256 全部可在本地逐位核对通过，结论见 [merged_segments_capture_plate_registration_correction_20261218.md](merged_segments_capture_plate_registration_correction_20261218.md)。本节以下内容保持原样，不改写。

### A-1 事实

| 盘 | 期望路径 | 是否存在 | 期望 SHA-256 |
|---|---|---|---|
| star_net_tto | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy` | 否（目录 `network_plates_v4` 不存在） | `5d05f17a…7076b2bb` |
| cross_net_tto | `…/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy` | 否 | `80de9474…25c8b799` |
| star_transfer | `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy` | 否（目录 `target_phase_tool_20261211` 不存在） | `2e31e7ac…1eb085` |
| cross_transfer | `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy` | 否 | `25ffe48b…dc63526` |

### A-2 全库检索（含 `.slim/worktrees`、`dump/`，排除 `.git` / `node_modules` / `.venv`）

共 46 个文件名含 `gray993` 的 `.npy`。按 SHA-256 与四个期望值逐个比对：**四个期望哈希在全库范围内零匹配**。

同名基名文件存在，但内容不同：

| 基名 | 找到的路径 | 该文件 SHA-256 | 与期望 |
|---|---|---|---|
| star_transfer_gray993.npy | `data/debug/target_phase_adapt_20261214/phases_20261214/star_transfer_gray993.npy`（`.slim/worktrees/sim2f-model-correction` 下有同内容副本） | `fe14d8d481a2…` | 不同 |
| star_transfer_gray993.npy | `dump/data_debug/target_phase_inversion_20261210/phases_bench_psf_aware/…` | `e1c7f739907d…` | 不同 |
| star_transfer_gray993.npy | `dump/data_debug/target_phase_inversion_20261210/phases_bench_psf_smoke/…` | `954c2da0dd34…` | 不同 |
| cross_transfer_gray993.npy | `data/debug/target_phase_adapt_20261214/phases_20261214/cross_transfer_gray993.npy` | `981c6272c944…` | 不同 |
| cross_transfer_gray993.npy | `dump/…/phases_bench_psf_aware/…` | `7ebadab0b1e4…` | 不同 |
| cross_transfer_gray993.npy | `dump/…/phases_bench_psf_smoke/…` | `1bbb6c73533d…` | 不同 |

`*_net_tto_gray993.npy` 只存在 v2 / v3 两代，哈希同样与期望不一致：

| 路径 | SHA-256 |
|---|---|
| `data/debug/target_phase_net_machine_20261214/network_plates_v2/star/net_tto_gray993.npy` | `0507606eeb3e…` |
| `…/network_plates_v2/cross/net_tto_gray993.npy` | `70473168df58…` |
| `…/network_plates_v3/star/net_tto_gray993.npy` | `8bb334cb9de6…` |
| `…/network_plates_v3/cross/net_tto_gray993.npy` | `bdaa8e4c15e1…` |

### A-3 结论

1. **不是路径搬家**：`network_plates_v4` 与 `target_phase_tool_20261211` 两个目录在本机不存在；全库也没有任何文件能复现四个期望哈希。若只是移动，哈希应当能匹配到某个现存路径——没有。
2. **不是内容被原地改动**：不存在「期望路径上的文件哈希变了」的情况，因为期望路径本身不存在。
3. 现存的 `*_transfer_gray993.npy` 来自 `target_phase_adapt_20261214`（适配批）与 `target_phase_inversion_20261210`（早期反演批），与登记的 `target_phase_tool_20261211` 是**不同的生成批次**，不能互代。
4. 最可能的成因：这两个目录是 `data/debug` 下的产物目录，属 `.gitignore` 覆盖范围（`data*`），未入库；在 worktree 切换 / 清理时丢失，无法从 git 恢复。**这一点是推断，未经版本历史证实**（文件从未入库，git 无记录）。

### A-4 供裁定的选项

| 选项 | 内容 | 代价 |
|---|---|---|
| A2-1 | 按生成命令离线重算四块盘，核对是否复现四个冻结哈希 | 需要找到并复跑原生成脚本；若换机器状态 / 随机种子，重算结果可能不一致，届时哈希对不上仍不能用 |
| A2-2 | 若重算无法复现哈希：放弃这四块盘，本轮门控段改用别的可复现相位盘（需重新预注册冻结值与判据适用性） | 改动实验设计，须重新预注册 |
| A2-3 | 本轮门控段维持 `excluded` / 不执行，只跑段 1 与段 3 | 采集覆盖面缩小，但不改判据 |

## B. 光瞳门控段 G1 / G4：是时间条件不满足，不是格式缺陷

### B-1 G1（`optical_path_record.json`）

- 全库共 135 份 `optical_path_record.json`；`date` 字段最新的为 **2026-12-16**（`data/capture/halfplane_boundary_20261216_y_dense1/optical_path_record.json`），此前为 2026-12-15、12-14、12-09、12-08、12-07、12-03。
- **不存在 2026-12-18 的记录**。今天是 2026-12-18，所以「当日标定」这一条在任何情况下都不满足。
- 记录 schema 为 `ao-optical-path-record/v1`，结构完整（`schema`、`run_id`、`date`、`devices.slm`、`devices.camera`、`optical_path`、`exposure_check`、`occupancy`、`missing` 各字段齐全）。**格式没有问题**。
- 段脚本 G1 的实现是 `optical_path_record is not None and optical_path_record.exists()`（`pupil_gate_capture_20261211.py:303`），即只校验「提供了文件且文件存在」。预注册原文要求「采集当日重新测量」，脚本本身不做日期比对；**当日性由人工把关**（runbook 要求现场六步重做并产出当日记录）。
- 结论：**时间条件不满足**，G1 无法在离线阶段满足，只能现场产生。

### B-2 G4（参考质心漂移）

- 段脚本 G4 的输入是 CLI 参数 `--reference-drift-px`（`pupil_gate_capture_20261211.py:1255`），默认 `None`；`None` 时判 FAIL（`371-376`，容限 `MAX_REFERENCE_DRIFT_PX = 1.0`）。
- 历史实测值（仅作量级参考，不可复用）：
  - `2026-12-02` 混合相位实验：**1.07–1.30 px，超过 1.0 px 容限**（`report/shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md:18`）。
  - 迁移不确定性实验摘要：两次采集起点零点漂移 `[-0.396, +0.319] px`（`report/shape_trials/transfer_uncertainty/artifacts/summary_20261104.json`）。
- 光路标定 skill 的六步中没有「参考质心漂移」这一步（Step 1–6 为设备在线 / SLM 调制 / 光路有效 / 曝光量程 / 几何与零级 / 结束释放），因此**该读数只能由门控段自己的参考平场帧（G5）现场测量后回填**，不能寄望 `optical_path_record.json` 里自带。
- 结论：**时间条件不满足 + 测量口径未落在六步记录内**，属现场产生项，不是格式缺陷。

### B-3 B 的两点附带发现（只读，供裁定）

1. 段脚本的 G1 只判断文件存在、不比对日期，一旦现场给了旧文件也能 PASS。这是**脚本层薄弱点**，建议在 runbook 人工门里明确写死「文件名或 `date` 字段必须是当日」，或者后续给 G1 加日期校验（属改代码，未做）。
2. 历史漂移实测曾出现 1.07–1.30 px 超限。现场漂移若同样在 1 px 以上，段 2 会按失败即停中止——这是判据行为，不应放宽。

## 未做的事

- 未写 `data/` 下任何文件；未改已登记文件；未重算任何相位盘；未打开设备或取锁。
- 未修改本车道已提交的文件（`2f32f366` 保持原样）。
