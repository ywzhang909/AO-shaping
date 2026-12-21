# 段 2 四块冻结相位盘：补回记录与可重建性要求

> **性质**：写 `data/debug` 的补回动作记录（产物不入库，本记录入库）。
> **授权**：2026-12-18 lead 裁定——放行补回，严格按预注册原路径、逐盘核对 SHA-256、不得以近似值顶替。
> **边界**：未发起 `--live`、未取 `bench.lock`、未打开 SLM/CCD/激光；未改 `.gitignore`、未改任何生成脚本、未把任何 `data/` 产物纳入 git 跟踪。
> **前置**：离线复现与丢失成因见 [merged_segments_capture_plate_reproduction_20261218.md](merged_segments_capture_plate_reproduction_20261218.md)；冻结值出处见预注册 `zero_order_suppression_same_exposure_pair_20261215.md` §1.3。

## 1. 补回结果（四盘逐位一致）

补回时间：2026-12-18T09:54:33–09:54:34 +08:00。四个文件均 4608128 B。核对方式为补回后重新从磁盘读取字节计算 SHA-256，不采信生成过程的中间回报。

| 盘 | 原路径（预注册登记） | 来源方式 | SHA-256（磁盘实测） | 冻结值 | 一致 |
|---|---|---|---|---|---|
| `star_net_tto` | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy` | `git show 841ea654:<同路径>` 逐字节恢复 | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` | 同左 | ✅ |
| `cross_net_tto` | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy` | `git show 841ea654:<同路径>` 逐字节恢复 | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` | 同左 | ✅ |
| `star_transfer` | `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy` | 冻结 `gray993()` 作用于 `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | 同左 | ✅ |
| `cross_transfer` | `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy` | 冻结 `gray993()` 作用于 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | 同左 | ✅ |

`gray993()` 为生成脚本 `scripts/slm/target_phase_predict_20261211.py` 中的冻结实现：`np.remainder(phase, 2π)` 后 `np.rint(· × 993 / 2π)` 量化为 `uint16`；本次直接调用同一实现，未另写量化逻辑。

执行纪律：

- 四块盘在补回前均不存在，脚本对「目标已存在」一律拒绝覆盖，因此不存在覆盖已有产物的可能。
- 每个文件在落盘前先算一次 SHA-256 并与冻结值比对，不一致即中止且不落盘；落盘后再从磁盘读回复算。
- 未新建任何目录层级，未改动文件名；`target_phase_tool_20261211/phases/` 目录为补回时按原路径创建。
- 补回后三个目标目录内容分别为 `network_plates_v4/star/` 与 `network_plates_v4/cross/` 各一个 `net_tto_gray993.npy`、`target_phase_tool_20261211/phases/` 下两个 `*_transfer_gray993.npy`，无额外文件。
- 四块盘位于被忽略的 `data/debug` 下，**未纳入 git 跟踪**；`git status` 未因此新增任何条目。

## 2. 补回后的预演核对

补回后重跑合并编排预演（输出根目录置于系统临时目录，不写 `data/`）：

```powershell
.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --dry-run --out-root <临时目录>
```

- 退出码 `0`；`plan.json` 的 `mode` 为 `dry-run`。
- `zero_order_plates_ok` 由补回前的 `false` 变为 `true`。
- `zero_order_plates` 逐盘 `exists=true`、`ok=true`，`actual_sha256` 与 `expected_sha256` 四盘全等。

## 3. 可重建性要求

### 3.1 要求

这四块盘必须能由**已入库的输入**重算出来，且重算结果可被独立核对。具体：

1. `net_tto` 两盘：入库历史中保留完整 blob（提交 `841ea654`），可用 `git show` 逐字节恢复。该路径的可用性依赖仓库历史不被改写（不 rebase、不 filter、不改写 `841ea654` 之后的等价历史）。
2. `transfer` 两盘：由入库的相位输入经冻结 `gray993()` 重算；量化实现固定在生成脚本内，输入为 `data/debug/target_phase_offzero_20261211/phases/{shape}_transfer_phase_rad.npy`（当前在盘）。该路径依赖相位输入不丢失，且量化实现不被修改。
3. 任一路径失效时，唯一兜底是重跑 `scripts/slm/target_phase_predict_20261211.py`（需 CUDA 与离线观测输入 `live/plan/{shape}_transfer_frame.npy`、`live/flat/exposure_flat.npy`），但会产出与 v4 记录不同的中间相位文件，且受生成脚本输出目录约定约束。

### 3.2 本次丢失的根因

1. **忽略规则**：`.gitignore` 第 245 行 `data*`（由 `3d5918e1` 加入）使 `data/debug` 下产物默认不入库；第 26 行 `data/*`、第 38 行 `data/debug/*` 亦为忽略规则。
2. **取消跟踪**：`85eb8a3e`（2026-12-15）从跟踪中移除 73 个 v4 原始 npy，其中 `network_plates_v4` 下 15 个，含两块冻结 `net_tto_gray993.npy`。取消跟踪后只剩本地副本，清理或 worktree 切换即丢。
3. **输出路径只落在被忽略区**：`transfer` 盘从未入库（`git log --all` 零命中），生成命令 `report/shape_trials/target_phase_tool_20261211/commands.md:12` 的 `--out-dir` 指向 `data/debug`，脚本不写任何入库路径。

三者叠加的后果是：产物是否存活取决于本地磁盘，而不是取决于仓库；一旦目录被清理，冻结证据只能靠「可重建」兜底。

### 3.3 防再丢建议（本轮不实施）

1. **入库 SHA 清单**：把每个冻结产物的路径 + SHA-256 + 生成命令写入入库文档或 JSON（本轮补回记录与预注册 §1.3 已构成该清单的雏形），使产物缺失时「缺什么、该等于多少、怎么算回来」始终可见。
2. **生成脚本加自检**：在 `--out-dir` 写入后，可选地输出或校验期望 SHA（如 `--verify-sha`），让不一致在生成当场暴露，而不是等到采集前发现文件不在。
3. **产物双落点**：对冻结证据类产物，除 `data/debug` 外再落一份入库副本（小体积可用 `git add -f`），或在对应 `commands.md` 里写死重建命令。
4. **取消跟踪前先确认可重建**：类似 `85eb8a3e` 的批量取消跟踪，应先把受影响冻结产物的 SHA 清单与重建命令登记入库，再执行。

## 4. 段 2 起跑仍缺的项

补回只解决了「四块盘存在且哈希一致」。门控段（段 2）能起跑还需现场产生、无法离线代劳的两项：

1. **当日 G1 记录**：`optical_path_record.json` 的 `date` 必须等于采集当日；缺失、无 `date`、占位符或日期不符一律判 FAIL（校验已在段脚本内实现并有定向单测）。
2. **G4 参考质心漂移实测**：需在台架上按同曝光采集参考帧测得漂移 ≤ 1.0 px。
3. **G3 同曝光暗场 ≥ 20 帧**与**G5 每形状前后参考平场**随采集一并产生；**段 2 曝光**须由本段平场阶梯定档（饱和 = 0 硬约束），不能沿用其它段的冻结曝光。

以上均需人到台架、设备在线时进行；本轮不发起 `--live`、不取 `bench.lock`。
