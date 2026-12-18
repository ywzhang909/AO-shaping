# 段 2 四块冻结相位盘：离线复现与丢失成因（只读结论）

> **状态**：只读诊断，未写 `data/`，未改任何已登记文件，未打开设备，未取锁，未发起 `--live`。
> **依据**：2026-12-18 用户三点裁定 ①——相位盘按 A2-1 走：定位生成脚本、离线重算、核对能否逐位复现四个冻结哈希。
> **前置**：事实基准见 [merged_segments_capture_diag_AB_20261218.md](merged_segments_capture_diag_AB_20261218.md)。
> **冻结出处**：预注册冻结表 `zero_order_suppression_same_exposure_pair_20261215.md` §1.3（仅冻结 `gray993` 盘，不冻结中间相位字节）。

## 1. 结论（一句话）

**四个冻结 `gray993` 哈希全部可以离线逐位复现**：两条 `net_tto` 盘从提交 `841ea654` 的 git blob 逐字节恢复即得，两条 `transfer` 盘用冻结的 `gray993()` 量化公式作用于现存相位输入即得——均与预注册 §1.3 的 SHA-256 完全一致。**无需重新预注册、无需重新上机生成这四块盘。**

## 2. 复现证据

| 盘 | 复现方法 | 复现产物 SHA-256 | 冻结 SHA-256（§1.3） | 一致 |
|---|---|---|---|---|
| `star_net_tto` | `git show 841ea654:…/star/net_tto_gray993.npy` | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` | 同左 | ✅ |
| `cross_net_tto` | `git show 841ea654:…/cross/net_tto_gray993.npy` | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` | 同左 | ✅ |
| `star_transfer` | `gray993(data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy)` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | 同左 | ✅ |
| `cross_transfer` | `gray993(data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy)` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | 同左 | ✅ |

`gray993()` 为生成脚本 `target_phase_predict_20261211.py` 第 39–42 行的冻结实现（`np.remainder(phase, 2π)` 后 `np.rint(· × 993 / 2π)` 量化到 `uint16`），此处直接调用同一函数，未另写量化逻辑。

### 2.1 中间相位字节的说明（不构成复现缺口）

- 预注册 §1.3 冻结的是 **`gray993` 盘**，不是中间相位文件；`comparison_plan_v4.json` 里另记的 `phase_sha256`（`star_transfer_phase_rad.npy`=6c9d…、`cross_transfer_phase_rad.npy`=1493…）属于 v4 记录，不在冻结表内。
- 当前磁盘上 `data/debug/target_phase_offzero_20261211/phases/{shape}_transfer_phase_rad.npy` 的字节 SHA 与 v4 记录的 `phase_sha256` 不同（star=9ccb…、cross=f718…），经 `np.remainder` / `-x` / `float32` 等变换也均不相等——该相位文件是**另一次离线运行的输出**，与 v4 记录不同。
- 但 `gray993()` 量化后与冻结值**逐字节一致**，即量化映射把不同相位数组映到同一块 `gray993` 盘。判定以冻结表（`gray993`）为准：**冻结哈希复现成立**；不声称相位中间文件逐字节复现。

### 2.2 未改动生成脚本

本轮按裁定只做只读核对，未重跑 `target_phase_predict_20261211.py` 端到端（该脚本按 `commands.md:12` 会连带 220 步反演并写 `--out-dir`，且要求 `--out-dir` 不存在）；`gray993` 量化的逐位复现已由 2 直接给出，无需重跑即证明可复现。

## 3. 三块目录为何在 worktree 切换/清理中丢失

四块盘位于三块目录：

| 目录 | 内容 | 当前状态（2026-12-18） |
|---|---|---|
| `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/` | `net_tto_gray993.npy` 等 | 目录存在，仅剩受版本控制的 `manifest.json`；npy 缺失 |
| `…/network_plates_v4/cross/` | `net_tto_gray993.npy` 等 | 同上 |
| `data/debug/target_phase_tool_20261211/phases/` | `star/cross_transfer_gray993.npy` 等 | 整目录不存在 |

成因（三层证据，均与 git 历史一致）：

1. **`data*` 已被忽略**：`.gitignore` 第 245 行 `data*` 由提交 `3d5918e1`（2026-12-11 04:08:03 +0800）加入；第 26 行 `data/*`、第 38 行 `data/debug/*` 亦为忽略规则。故 `data/debug` 下产物默认**不入库**，换 worktree / 清理时不会被带出，旧树删除即丢。
2. **`net_tto` 盘曾被跟踪、后被显式取消跟踪**：提交 `85eb8a3e`（2026-12-15 10:02:57 +0800「取消跟踪 v4 原始 npy 帧（73 个，仅本地保留，不改写历史）」）删除 73 个 npy，其中 `network_plates_v4` 下 15 个（含 `star/net_tto_gray993.npy`、`cross/net_tto_gray993.npy`）。取消跟踪后仅剩本地副本；本地清理 / worktree 切换即丢。当前目录里只剩 `manifest.json`、`nuisance_fit.json`、`probe_plate/manifest.json`（均受版本控制，故在 2026-12-18 08:56 检出时被恢复），npy 未恢复。
3. **`transfer` 盘从未被跟踪**：`git log --all -- data/debug/target_phase_tool_20261211/phases/{star,cross}_transfer_gray993.npy` 零命中。生成命令在 `report/shape_trials/target_phase_tool_20261211/commands.md:12`：

   ```powershell
   uv run python -m scripts.slm.target_phase_predict_20261211 --observation-phase data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy --observation-frame data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy --reference-flat data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy --out-dir data/debug/target_phase_tool_20261211/phases --device cuda
   ```
   输出目录 `--out-dir` 落在被忽略的 `data/debug` 下；生成脚本只写 `data/debug`（命令里唯一产物路径），未写任何入库路径。全库（含 `.slim/worktrees`、`dump/`）无该目录副本，且其它 worktree 也无 `target_phase_tool_20261211`。

**结论**：丢失根源是「产物路径只落在被 `data*` 忽略的 `data/debug`，且部分产物（`net_tto`）曾入库又被 `85eb8a3e` 取消跟踪」——属**脚本输出路径与版本控制策略**问题，不是设备或采集问题。按用户裁定，本轮**不改** `target_phase_predict_20261211.py`，只把成因记入本结论。

### 3.1 复现能力与丢失的关系

- `net_tto` 盘虽被取消跟踪，但 blob 仍在 `841ea654`，**可随时用 `git show` 逐字节恢复**（恢复产物 4608128 B，与冻结一致）。
- `transfer` 盘虽从未入库，但其相位输入 `data/debug/target_phase_offzero_20261211/phases/{shape}_transfer_phase_rad.npy` 仍在磁盘，**可用冻结 `gray993()` 直接重算**（无需 GPU、无需重跑优化）。
- 若相位输入也丢失，则 `transfer` 盘只能靠重跑生成脚本（需 CUDA + 离线观测输入 `live/plan/{shape}_transfer_frame.npy` 与 `live/flat/exposure_flat.npy`，当前均在）重建，但会产出与 v4 相位记录不同的中间文件，且依赖生成脚本输出目录约定不变。

## 4. 建议（不执行，留待裁定）

1. **补回期望路径**：把四块 `gray993` 盘恢复到 §1.3 冻结路径（`net_tto` 用 `git show 841ea654:…`，`transfer` 用 `gray993(相位输入)` 重算），保留原冻结登记与 SHA，无需重新预注册。**凡落 `data/` 的写动作本轮不做**，留待用户放行。
2. **产物可重建性**：把「相位盘产物要么入库（`git add -f` 或取消忽略）、要么在生成脚本里可重建」列为后续改进项，并建议在生成脚本的 `--out-dir` 旁同时落一份入库副本或把重建命令写进对应 `commands.md`。本轮不改脚本。
3. **`85eb8a3e` 的影响面**：该提交取消跟踪的 73 个 v4 原始 npy 帧（`formal_capture/` 下）本地仍在（57 个 `*.npy` 当前在盘），仅 `network_plates_v4` 下 15 个与 `probe_plate` 的 npy 缺失；如需完整恢复 v4 采集证据，同样可用 `git show 841ea654:…` 恢复。

## 5. 门控段可行性（与本次复现相关的部分）

- 段 2（光瞳门控采集）前置条件中「四块冻结相位盘存在」在 **补回期望路径** 之前不成立；补回后（含当日 G1 记录、G4 参考漂移实测）方可执行。
- 补回动作不改变冻结值，故不触发重新预注册；执行门控段的其余缺项（G1 当日 `optical_path_record.json`、G4 漂移实测）只能现场产生，见 runbook §3。
