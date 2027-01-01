# shape_trials 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 282 条。

## F-20261228-02 8. 证据边界与不可用运行

- **日期**：2026-12-28　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/offaxis_snr_diagnosis_20261228/README.md)
- **设备任务启动脚本**：`scripts/slm/offaxis_stage1_verify_20261225.py`（正文推断）
- **关联排障条目**：T-shapetrials-17, T-shapetrials-01, T-shapetrials-13

- **可复算（完整）**：`stage1_20261228T014036Z`(0.08 ms)、`stage1_20261228T022214Z`(0.18 ms)、`stage1_20261228T033224Z`(0.14 ms)各有完整16帧（含`open_h75`、`closed_h75_r0..r7`、6帧ABBA）及ABBA B三帧；本报告全部指标由这些npy离线重算并通过与record对照。
- **不可用于指标**：`stage1_20261228T033202Z`在启动阶段因设备占用中止（`errors`: `RuntimeError: 检测到其他进程正在占用台架设备: pids=[31940, 84160]`），`frames=0`、`tiers=0`、`exit_code=2`，无任何可复算帧，不能计入阶段1实验结果，也不能用于比较曝光或CV/SNR。
- **阶段0证据**：`stage0_20261228T032606Z`为九档完整阶梯，推荐窗[0.08,0.10,0.12,0.14] ms；`stage0_20261228T031147Z`为十档、推荐窗[0.08,0.10,0.12,0.14,0.16] ms；二者均只作曝光背景，阶段1主证据仍以三次75px闭环帧为准。
- **引用限制**：`014036Z`与`022214Z`的`record.json`指向的阶段0记录目录（013518Z、021313Z）不在本次允许读取的六目录清单内，本报告只引用其记录内嵌的曝光选择字段，不另读那些目录；因此0.18 ms与0.14 ms跨阶段0基准差异只能作为背景说明，不能作为严格同基准对照。
- **口径区分**：`open_init`是开环单帧；`open_mean`是三帧A均值；`closed_mean`是三帧B均值（决定档位门禁）；`closed_best`是按不含SNR的综合分选出的单轮最佳；逐帧B门禁为三帧B分别判定，三帧须全过。0.18 ms的B1单帧通过不等于档位通过，0.14 ms的closed_best指标也不替代三帧B均值/逐帧判定。
- 本次诊断只读已有数据与新增本报告文件，未改写采集目录、未改脚本、未改冻结判据、未开设备、未commit/push，等待lead复核后再决定下一轮。

## F-20261228-01 3.6 离轴提速线离线复核、独立盲测与离轴尺寸线阶段 0–1（2026-12-28）

- **日期**：2026-12-28　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md)
- **设备任务启动脚本**：`scripts/slm/dynamic_closed_loop_stage01_20261223.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-10

- **离轴提速线 v12 离线复核与审计**（证据：`data/debug/offaxis_closed_loop_1s_20261228/dev_support_12/`，`README.md`、`diagnostics.json`、`tests.log`、`sha256.txt`、`ruff.log`）：仅使用公开目标与合成掩膜，未访问封存/盲测数据、未操作设备，结论只支持离线仿真。封存清单 `sha256.txt` 共 297 条哈希逐条复核全部一致（0 缺失、0 不匹配）。公开回归 13 目标共 156 次运行：快速法与默认初相重叠法各 39/39 通过（最长分别约 827 ms、819 ms）；同曝光 `A–B–B–A` 复核 26/26；基线与二次串行各 36/39 通过（孔洞与未知形状目标超时，冷运行末个评价帧均为支持域通过、质量未过）；冻结程序判定 39/39 配对等价，总耗时差中位数 `−43.7 ms`，双方均通过的对子中 36 对里有 31 对提速（差值中位数 `−43.4 ms`），双方三次均通过的 12 个目标中 11 个配对耗时差中位数为负，斜线目标慢 `19.1 ms`；合成组仅 4 对双方通过，不以其余对证明提速。孔洞泄漏修复：带孔双分量目标开环 `0.340` → 首次反馈 `0.129`（修复前首次反馈 `0.560`），单孔圆盘 `0.735` → `0.225`，两种重叠法通过次数由 `7/9, 4/9` 升至 `9/9, 9/9`，累计评价帧 `37, 37` → `25, 26`；差分反馈至少 36 步、小核心首次反馈至少 96 步，公开组与合成组快速法最晚首次反馈分别在 `704.8 ms`、`837.8 ms` 完成；定向测试 `60 passed`，`ruff` 与 `compileall` 退出码均为 0。审计同时剔除参数遮蔽的临时扫描（五组实际均 12 步）与临时替换求解器试验（日志步数不代表实际步数）。
- **独立盲测 `blind_holdout_02`（v11，14 例）**：准入 9 例（B01/B07/B09/B11/B14 未过 plan/support 准入）；9 例中仅 B10、B12 通过（`exit=0`）；B02/B03/B04/B05/B06/B08 仅相对速度失败（`exit=4`，配对质量与仿真质量/时限均通过，配对中位差 `+119.4 ~ +155.4 ms`）；B13 同时失败质量、相对速度与时限（`exit=13`，配对中位差 `+176.4 ms`；其 `fast` 与 `default_overlap` 各 3 次重复均 `failed_timeout`、`gate=False`、`support_ok=False`，`baseline` 与 `quadratic_serial` 各 3 次通过，`elapsed≈896.6 ms`）。该轮整体未通过。

…（正文截断，完整证据见来源报告）

## F-20261225-02 附录 A 分析脚本接口

- **日期**：2026-12-25　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)
- **设备任务启动脚本**：`scripts/slm/citl_hypothesis_validation_20261225.py`（正文推断）
- **关联排障条目**：T-shapetrials-45, T-shapetrials-01, T-shapetrials-09, T-shapetrials-41

`scripts/slm/citl_hypothesis_validation_20261225.py` 命令行接口：

```
usage: citl_hypothesis_validation_20261225.py [-h] [--execute] [--offline]
    [--stage1-record PATH] [--wait-until-idle SEC] [--post-acquire-delay-s SEC]
    [--shapes S [S ...]] [--n-iter N] [--n-frames N] [--out DIR] [--seed N]

模式（互斥）：
  --dry-run   默认。合成光学自测，零硬件接触。
  --execute   设备路径（本版本为纪律框架空桩，退出码 4）。
  --offline   离线：用 stage234 原始帧复算报告数字并做可检测性/样本量估计。

通用：
  --stage1-record PATH   Stage 1 实测 record.json（--execute 必需）。
  --wait-until-idle SEC  设备锁等待超时，默认 3600。
  --post-acquire-delay-s SEC  持锁冷却，默认 210（下限 210）。
  --shapes S [S ...]     目标形状，默认 square circle cross star。
  --n-iter N             闭环与安慰剂迭代次数，默认 8。
  --n-frames N           每臂重复帧数，默认 3。
  --seed N               安慰剂置换随机种子，默认 20261225。
  --out DIR              产物目录根，默认 data/debug/citl_validation_20261225。
```

退出码：`0` 成功、`1` 通用错误、`2` 硬件纪律异常、`3` `-10002` 物理层故障、
`4` `--execute` 设备调用空桩未填充（预期，待设备车道实现）。

## F-20261225-01 7 采集脚本规范

- **日期**：2026-12-25　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)
- **设备任务启动脚本**：`scripts/slm/citl_hypothesis_validation_20261225.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-01, T-shapetrials-41, T-shapetrials-45

采集脚本为 `scripts/slm/citl_hypothesis_validation_20261225.py`，遵守以下硬约束：

1. **默认 `--dry-run`**：不导入任何硬件驱动、不获取设备锁、不接触 SLM/相机；
   用合成光学前向（含固定未知像差与照明倾斜）跑通全部四臂 + 安慰剂 + 负对照，
   验证分析链与 placebo 逻辑可执行。
2. **`--execute` 为设备路径**：本版本仅实现锁获取、冷却、哨兵检查、释放链与
   产物落盘的**纪律框架**；SLM/相机的具体调用为空桩，由后续设备车道填充
  （代码中以 `# <设备车道填充区>` 标注，执行时返回退出码 4 并写明原因）。
3. **产物目录**：`data/debug/citl_validation_20261225/<UTC>/`，含：
   `config.json`（全部参数与冻结门限快照）、`record.json`（事件、指标、判定）、
   `raw/*.npy`（每帧独立、相机原生 dtype/尺寸）、`SHA256SUMS`、`device_release.json`。
4. **硬件纪律**：`DeviceLock.default("bench")`、`--wait-until-idle 3600`、
   `--post-acquire-delay-s 210`（持锁空等，保证 SLM 两次 open 间隔 ≥200 s）、
   每 epoch 前检查 `bench.lock` 哨兵、SLM 仅 memory 模式（`video_mode=0`）、
   SLM 与相机身份/读温异常硬停、`-10002` 仅一次枚举判定不重试、
   结束恢复相位与释放设备。
5. **可复用既有模块**：`OffAxisPhysicalShaper`（`src/.../offaxis_physical_shaper.py`）、
   `build_target_mask` / `evaluate_roi_metrics`（`offaxis_roi.py`）、
   `Stage1Calibration`（`offaxis_calibration.py`）、`DeviceLock`（`device_mutex.py`）。
   **不修改共享源码**；如必须改动共享文件，先不改并在回报中说明。
6. **只读原始帧**：离线复算只读取 `stage234` 已落盘帧，不修改 `data/` 下任何原始帧。

---

## F-20261223-04 4.1采集与判读

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dynamic_closed_loop_stage1_20261223/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-09

- 命令：

```
$env:PYTHONPATH='src;libs;.'
.venv\Scripts\python.exe -X utf8 data\debug\dynamic_closed_loop_20261223\collect_stage1b_carrier_20261223.py --wait-until-idle 3600 --post-acquire-delay-s 210
.venv\Scripts\python.exe -X utf8 data\debug\dynamic_closed_loop_20261223\analyze_stage1b_carrier_20261223.py
```

- 产出`stage1b_20261223T094034Z/`：44帧（两轴×±×3周期×3帧=36帧载波矩阵+8帧平场/台基核验），采集退出码0，无-10002、无饱和，锁干净释放（`released_at_utc=2026-12-23T09:45:10+00:00`，`capture_complete=true`、`errors=[]`、`lock_free_after=true`）；曝光0.074567ms，零级中心`(1372, 928)`、零级峰值751ADU。
- 载波理论位移按冻结`tilt_shift_px(period)=7400.0/period`计算；+1级窗沿冻结`FIRST_ORDER_HALF=64`相机px（129×129相机px，与零级相隔大于`MIN_SHIFT_CAM=150`px）。

## F-20261223-03 4 实验结果：Stage 1② 离轴一阶载波标定

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dynamic_closed_loop_stage1_20261223/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-09

### 4.1采集与判读

- 命令：

```
$env:PYTHONPATH='src;libs;.'
.venv\Scripts\python.exe -X utf8 data\debug\dynamic_closed_loop_20261223\collect_stage1b_carrier_20261223.py --wait-until-idle 3600 --post-acquire-delay-s 210
.venv\Scripts\python.exe -X utf8 data\debug\dynamic_closed_loop_20261223\analyze_stage1b_carrier_20261223.py
```

- 产出`stage1b_20261223T094034Z/`：44帧（两轴×±×3周期×3帧=36帧载波矩阵+8帧平场/台基核验），采集退出码0，无-10002、无饱和，锁干净释放（`released_at_utc=2026-12-23T09:45:10+00:00`，`capture_complete=true`、`errors=[]`、`lock_free_after=true`）；曝光0.074567ms，零级中心`(1372, 928)`、零级峰值751ADU。
- 载波理论位移按冻结`tilt_shift_px(period)=7400.0/period`计算；+1级窗沿冻结`FIRST_ORDER_HALF=64`相机px（129×129相机px，与零级相隔大于`MIN_SHIFT_CAM=150`px）。

### 4.2 12组载波位移、重复性与平场线性

| 轴/符号 | 周期16 | 周期24 | 周期32 |
|---|---|---|---|
| x+ | 476.57/462.50（+3.04%） | 317.64/308.33（+3.02%） | 238.66/231.25（+3.20%） |
| x− | −473.64/−462.50（+2.41%） | −315.77/−308.33（+2.41%） | −236.48/−231.25（+2.26%） |
| y+ | 473.37/462.50（+2.35%） | 315.79/308.33（+2.42%） | 237.66/231.25（+2.77%） |
| y− | −468.84/−462.50（+1.37%） | −312.26/−308.33（+1.27%） | −233.73/−231.25（+1.07%） |

表内为「实测中位位移/理论位移（相对偏差）」，单位相机px。12组汇总：相对偏差1.07%–3.20%（中位2.41%、均值2.30%，系统性偏高+1.2%–+3.1%），帧间重复性最大0.411px；按本阶段工程判读容差（位移相对偏差≤10%、帧间重复≤20px，均为诊断口径而非冻结门禁）12组全部通过，判读结论`CARRIER_READING_OK`；`analysis_carrier.json`载有12组完整明细。


…（正文截断，完整证据见来源报告）

## F-20261223-02 3.1采集执行

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dynamic_closed_loop_stage1_20261223/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-09

- 细扫采集`collect_pupil_repath_20261223.py`，产出`acq_20261223T075214Z`共461帧（双轴粗扫、两轴各两遍15px细扫、逐倾角平场参考、平台/归零重复检查）；采集与设备链正常，无-10002、无饱和、锁干净释放；曝光收敛档0.067389ms（冻结`pr`语义，峰值2341落入2000–3600合格窗）。脚本在判定层因预注册中心重复判据要求两遍quad拟合收敛而中断（退出码1，`verdict=INCOMPLETE`），细扫数据本身有效。
- 首次掩膜扫描的相位设计缺陷：瞳外亦做−1级blaze，全面板光被衍射出零级，核心能量曲线平坦（84325→87101，±1.6%），`R_mask=42.4`无效；已修正为「盘内blaze、盘外平场」，单独复测`maskrescan_20261223T084023Z`共30帧，退出码0、`MASK_RESCAN_OK`，前后平场参考相对漂移0.34%（上限5%），首/末档重复帧差≤1.5%；细扫461帧有效，不重采。

## F-20261223-01 3 实验结果：Stage 1① 光瞳几何复测

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：22
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dynamic_closed_loop_stage1_20261223/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-09

### 3.1采集执行

- 细扫采集`collect_pupil_repath_20261223.py`，产出`acq_20261223T075214Z`共461帧（双轴粗扫、两轴各两遍15px细扫、逐倾角平场参考、平台/归零重复检查）；采集与设备链正常，无-10002、无饱和、锁干净释放；曝光收敛档0.067389ms（冻结`pr`语义，峰值2341落入2000–3600合格窗）。脚本在判定层因预注册中心重复判据要求两遍quad拟合收敛而中断（退出码1，`verdict=INCOMPLETE`），细扫数据本身有效。
- 首次掩膜扫描的相位设计缺陷：瞳外亦做−1级blaze，全面板光被衍射出零级，核心能量曲线平坦（84325→87101，±1.6%），`R_mask=42.4`无效；已修正为「盘内blaze、盘外平场」，单独复测`maskrescan_20261223T084023Z`共30帧，退出码0、`MASK_RESCAN_OK`，前后平场参考相对漂移0.34%（上限5%），首/末档重复帧差≤1.5%；细扫461帧有效，不重采。

### 3.2几何测量结果

细扫逐遍拟合（面板px；quad=冻结二次拟合、lin=冻结线性拟合、R_w=无模型经验窗宽`(x10−x90)/1.4`）：

| 轴/遍 | quad cx | quad R | lin cx | lin R | R_w | C5b Rrel | C5b cxdiff |
|---|---|---|---|---|---|---|---|
| x pass1 | 937.6 | 175.9 | 943.7 | 183.0 | 343.0 | 0.0392 | 6.1 |
| x pass2 | 1006.6 | 242.8 | 948.9 | 149.4 | 398.2 | 0.3846 | 57.7 |
| y pass1 | 不收敛 | — | 691.7 | 192.2 | 324.6 | — | — |
| y pass2 | 654.1 | 186.6 | 686.2 | 218.8 | 330.1 | 0.1470 | 32.0 |

合并几何（同遍均值；面板px）：

| 口径 | cx | cy | Rx | Ry |
|---|---|---|---|---|
| quad | 972.1 | 654.1 | 209.3 | 186.6 |
| lin | 946.3 | 688.9 | 166.2 | 205.5 |

两遍重复性：lin中心x差5.1px、y差5.5px（极稳）；quad中心x两遍差68.9px、R差67px（不稳，二次项吸收陡边）。经验窗宽R_w：x轴343.0/398.2、y轴324.6/330.1，两轴均值相对差11.7%。修正掩膜复测24档半径30→318面板px，核心能量自`0.948·ref`单调降至`0.377·ref`，`r50=240.8`px，按`R_mask=√2·r50`得`R_mask=340.5`面板px；与R_w均值349.0相对偏差2.4%（blaze零级残留约13%，会使R_mask系统性略偏高，已在判定外作诊断标注）。

### 3.3双口径判定（并列出具，不构成翻案）


…（正文截断，完整证据见来源报告）

## F-20261222-15 6 复现命令、产物与验证结果

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/yan2026_gradient_descent_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/repro_gradient_descent_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-01

本轮全部实跑命令与退出码如下（工作目录为仓库根目录）：

1. 离线复现30次与200次并生成诊断汇总：
   `.venv\Scripts\python.exe scripts/phase_retrieval/repro_gradient_descent_20261222.py`，退出码0，产物在`data/debug/yan2026_gradient_descent_20261222/`下的`phasegan_gd_30`、`phasegan_gd_200`与`repro_report.json`。
2. 本车道离线单元测试：
   `.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_gradient_descent_audit_20261222.py -q`，退出码0，8项通过；覆盖零相位起点、上游前向参数、迭代单调性、确定性、冻结门不可放宽与离线证据一致性。
3. 既有测试相关子集回归：
   `.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q -k "gradient or sim_verdict or propagation"`，退出码0，6项通过、46项未选中。
4. 上机入口离线验真：
   `.venv\Scripts\python.exe scripts/phase_retrieval/bench_gradient_descent_gate_20261222.py --dry-run --out-dir data/debug/yan2026_gradient_descent_20261222/dry_run_20261222`，退出码0；对照相位盘哈希、冻结E0与梯度下降失败门状态全部校验通过。
5. 上机入口安全门禁自测：
   仅给`--device --device-released`时退出码2，拒绝打开设备；对非空输出目录重复干跑退出码2，拒绝覆盖。

上机配置文件保存在`data/debug/yan2026_gradient_descent_20261222/bench_gate_config.json`，派生数据与干跑计划均隔离在同一任务目录，原始数据与既有正式报告未改动。

## F-20261222-14 退出码 6：冻结联合判据未通过，自动停止

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_citl_next_round_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-23, T-shapetrials-01, T-shapetrials-03, T-shapetrials-05, T-shapetrials-21, T-shapetrials-25

```

## 待登记条目（由 lead 同步）

本轮新增报告与脚本尚未登记进共享索引与溯源登记，以下条目需由 lead 同步，本车道不擅自修改共享索引、`report/README.md` 与 provenance 登记：

- 报告：`report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md`
- 脚本：`scripts/slm/target_phase_citl_next_round_20261222.py`
- 修改脚本：`scripts/slm/target_phase_inversion_20261210.py`
- 单测：`tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`
- 产物：`data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.json`、`data/debug/citl_nuisance_calibration_20261222/next_round_config.json`、`data/debug/citl_nuisance_calibration_20261222/pytest_final.txt`、`data/debug/citl_nuisance_calibration_20261222/next_round_dryrun_final.txt`、`data/debug/citl_nuisance_calibration_20261222/next_round_simulate_final.txt`

## F-20261222-13 4.4 下一轮上机入口的无设备验证

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_citl_next_round_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-21, T-shapetrials-01, T-shapetrials-03, T-shapetrials-05, T-shapetrials-23, T-shapetrials-25

新增单模型入口支持三种模式。dry-run 只读取冻结数据并复算校准门禁；simulate 用确定性合成帧走完采集、拟合、冻结联合判定和落盘控制流，不导入任何硬件驱动；live 需显式在线确认开关，且本轮实现只登记采集计划后立即停止，不执行采集。配置中写明目标中心与边长均按 CCD 像素解释，不得把相机正 x 方向当作空间光调制器正 x 方向。

| 模式 | 退出码 | 停止原因 | 判定 |
|---|---:|---|---|
| dry-run | 2 | 曝光增益非正，nuisance 不可辨识，禁止进入采集 | 按预期前置停止，未生成采集计划 |
| simulate | 6 | 核心区 CV 1.072817 未低于对照 1.072266；目标 Pearson 0.350055 未高于对照 0.350139 | 联合判据确实生效并自动停止 |
| live | 未运行 | 本轮设备停机，入口仅登记 | 不执行 |

## F-20261222-12 4.1 定向单测

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_citl_next_round_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-25, T-shapetrials-01, T-shapetrials-03, T-shapetrials-05, T-shapetrials-21, T-shapetrials-23

新增 `tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`，覆盖网格重采样、曝光传参、非负约束、正增益可恢复、模糊顺序一致、真实锚点不可辨识、下一轮入口的无设备停止行为。关联回归单测 `tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py` 用于确认修复没有破坏既有反演登记与评测口径。

| 检查 | 命令摘要 | 退出码 | 结果 |
|---|---|---:|---|
| 定向单测 | `pytest tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py -q` | 0 | 7通过 |
| 关联回归 | `pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` | 0 | 7通过、2跳过 |
| 合并复核 | 两份单测同时运行 | 0 | 14通过、2跳过 |
| 静态检查 | `ruff check` 覆盖本轮脚本与测试 | 0 | 全部通过 |
| 冻结指标回放 | `replay_frozen_metrics.py` | 0 | 结果落盘 |

跳过的两项均因数据目录不入库导致冻结参数与评测产物缺失，属预期；本轮工作树内数据齐备，定向数据用例实际执行。

## F-20261222-11 4. 离线验证结果

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：30
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_citl_next_round_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-01, T-shapetrials-05, T-shapetrials-21, T-shapetrials-23, T-shapetrials-25

### 4.1 定向单测

新增 `tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`，覆盖网格重采样、曝光传参、非负约束、正增益可恢复、模糊顺序一致、真实锚点不可辨识、下一轮入口的无设备停止行为。关联回归单测 `tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py` 用于确认修复没有破坏既有反演登记与评测口径。

| 检查 | 命令摘要 | 退出码 | 结果 |
|---|---|---:|---|
| 定向单测 | `pytest tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py -q` | 0 | 7通过 |
| 关联回归 | `pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` | 0 | 7通过、2跳过 |
| 合并复核 | 两份单测同时运行 | 0 | 14通过、2跳过 |
| 静态检查 | `ruff check` 覆盖本轮脚本与测试 | 0 | 全部通过 |
| 冻结指标回放 | `replay_frozen_metrics.py` | 0 | 结果落盘 |

跳过的两项均因数据目录不入库导致冻结参数与评测产物缺失，属预期；本轮工作树内数据齐备，定向数据用例实际执行。

### 4.2 冻结三指标回放（未扣减口径）

真实形状锚点上的强度侧拟合质量如下，数值为单形状远场与实测帧的相关系数，仅说明拟合层行为，不代表整形成功。

| 形状 | 非负求解 Pearson | 无约束对照 Pearson | 说明 |
|---|---:|---:|---|
| 方形 | 0.603781 | 0.609127 | 两口径接近，均非达标 |
| 三角形 | 0.610744 | 0.609862 | 两口径接近，均非达标 |
| 圆形 | 0.639505 | 0.645266 | 两口径接近，均非达标 |

留出形状交叉形的冻结三指标如下。模型预测中种子相位、真实转移整形最终相位盘与零相位三行完全相同，因为非负求解后的曝光增益为 0，预测只剩台基与零级，与输入相位无关；这直接证明当前 nuisance 层不可用于判定整形优劣。

| 来源 | EE_ROI | 核心区 CV | 目标 Pearson |
|---|---:|---:|---:|
| 既有冻结实测帧 | 0.262483 | 2.015499 | 0.291021 |
| 适配后种子相位预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |
| 真实转移整形最终相位盘预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |
| 零相位预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |

对照使用真实转移整形最终相位盘，符合冻结口径；采集批次中带转移标记的几何对照帧未被冒充为整形基线。模型空间与实测空间不可直接混算胜出关系。


…（正文截断，完整证据见来源报告）

## F-20261222-10 7. 结论

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-08, T-shapetrials-25

- 离线重放链路修复后退出码0，冻结坐标与真实迁移最终盘参照均已核验，门控诊断为模型空间结论。
- 采集门禁已收紧：前置门未通过、缺失或未显式放行时不再输出 READY，改为 BLOCKED。
- 下一轮单模型上机统一入口已具备无设备 dry-run 与合成设备 simulate 能力，逐帧自动停止条件复用既有硬停止链路。
- 上机前置门禁仍为 NO_GO，唯一硬失败为光瞳半径门禁；单模型入口**不可上机**。

下一轮上机前的必要条件：重新完成光瞳刀口实测并取得通过判定，使光瞳半径门禁由硬失败转为通过；在此之前不得执行任何单模型上机采集。

## F-20261222-09 5.4 定向回归

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-25, T-shapetrials-03, T-shapetrials-08

- 三个测试文件合并执行：30项通过、无跳过，退出码0。
- 上机前置门禁现状：9门中8门通过、1门硬失败（`pupil_radius_gate`），判定 NO_GO；与既有四项物理前置结论（1/4通过、准入 NO_GO；逐帧联合胜 `net` 0/10、`net_tto` 0/10；冻结形状覆盖仅十字与星形）一致，未被本轮任何改动放宽。

## F-20261222-08 5.3 下一轮单模型上机入口（离线与合成）

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-08, T-shapetrials-25

- dry-run：退出码2，判定 NO_GO，阻断原因为上机前置门未通过（硬失败 `pupil_radius_gate`），命令构造正常。
- simulate：合成设备走通完整门禁与逐帧停止链路，退出码0，状态 `simulation-ok`，`capture_manifest.json` 中 `simulation.enabled=true`、`data_source=synthetic`；结果显式标注不作为实测证据。
- 定向离线单测 `test_pinn_single_model_onsite_entry_20261222.py`：7项通过、退出码0。

## F-20261222-07 5.2 在机适配采集门禁（离线）

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-08, T-shapetrials-25

- 采集状态在实机执行请求下，若前置门 NO_GO、缺失或未读入，仍返回 BLOCKED 并列出硬失败；仅在伪造前置门 PASS、锁空闲、探针盘通过且同时给放行与确认口令时才返回 READY。
- 定向离线单测 `test_pinn_onsite_adapter_20261220.py`：16项通过、退出码0。

## F-20261222-06 5.1 光瞳门控离线重放（离线，CPU）

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-08, T-shapetrials-25

- 命令：`pinn_sim2f_pupil_gate_offline_20261220.py --out data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate --device cpu`，退出码0。
- 门控诊断 `ee_roi`：十字 0.000182125、星形 0.000354797。
- 冻结坐标核验通过：`camera_xy.npy` SHA-256 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`，形状 [401, 401, 2]。
- 真实迁移参照核验通过：来源为真实迁移整形最终相位盘，十字与星形的最终盘均 `final_identical_bytes=true`，优化器来源为 `target_phase_predict_20261211._run_transfer;60steps`，各5帧。
- 结果文件 `data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate/offline_result.json`，SHA-256 `b4fef287440f9b1419a081e961f3479ec6f1741f4f9f54ed92f5c50fbad3988b`。
- 分组三指标中位数（模型空间，未扣台基/零级）：迁移参照 `ee_roi` 7.403e-05、`cv` 0.002768、`target_pearson` -0.03838；扣零级 `net` 与扣零级扣全光 `net_tto` 的各三指标均记录在结果文件中；联合胜计数 `net` 与 `net_tto` 均为 false。既有冻结门状态保持 `DESIGN_GATE_FAILED_V4 不变`。

## F-20261222-05 5. 实验结果

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-08, T-shapetrials-25

### 5.1 光瞳门控离线重放（离线，CPU）

- 命令：`pinn_sim2f_pupil_gate_offline_20261220.py --out data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate --device cpu`，退出码0。
- 门控诊断 `ee_roi`：十字 0.000182125、星形 0.000354797。
- 冻结坐标核验通过：`camera_xy.npy` SHA-256 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`，形状 [401, 401, 2]。
- 真实迁移参照核验通过：来源为真实迁移整形最终相位盘，十字与星形的最终盘均 `final_identical_bytes=true`，优化器来源为 `target_phase_predict_20261211._run_transfer;60steps`，各5帧。
- 结果文件 `data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate/offline_result.json`，SHA-256 `b4fef287440f9b1419a081e961f3479ec6f1741f4f9f54ed92f5c50fbad3988b`。
- 分组三指标中位数（模型空间，未扣台基/零级）：迁移参照 `ee_roi` 7.403e-05、`cv` 0.002768、`target_pearson` -0.03838；扣零级 `net` 与扣零级扣全光 `net_tto` 的各三指标均记录在结果文件中；联合胜计数 `net` 与 `net_tto` 均为 false。既有冻结门状态保持 `DESIGN_GATE_FAILED_V4 不变`。

### 5.2 在机适配采集门禁（离线）

- 采集状态在实机执行请求下，若前置门 NO_GO、缺失或未读入，仍返回 BLOCKED 并列出硬失败；仅在伪造前置门 PASS、锁空闲、探针盘通过且同时给放行与确认口令时才返回 READY。
- 定向离线单测 `test_pinn_onsite_adapter_20261220.py`：16项通过、退出码0。

### 5.3 下一轮单模型上机入口（离线与合成）

- dry-run：退出码2，判定 NO_GO，阻断原因为上机前置门未通过（硬失败 `pupil_radius_gate`），命令构造正常。
- simulate：合成设备走通完整门禁与逐帧停止链路，退出码0，状态 `simulation-ok`，`capture_manifest.json` 中 `simulation.enabled=true`、`data_source=synthetic`；结果显式标注不作为实测证据。
- 定向离线单测 `test_pinn_single_model_onsite_entry_20261222.py`：7项通过、退出码0。

### 5.4 定向回归

- 三个测试文件合并执行：30项通过、无跳过，退出码0。

…（正文截断，完整证据见来源报告）

## F-20261222-04 摘要

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)
- **设备任务启动脚本**：`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-03, T-shapetrials-25

本轮在设备停机约束下完成三项离线工作：修复并核验 PINN 单模型的离线链路与冻结参照、收紧在机适配的采集门禁、新增下一轮单模型上机统一入口并补离线自测。

- 光瞳门控离线重放脚本修复了失效的冻结坐标路径，补充核验冻结坐标 SHA 与真实迁移整形的最终相位盘参照；重跑退出码0，门控诊断 `ee_roi` 十字 0.000182125、星形 0.000354797，真实迁移参照确认 `final_identical_bytes=true`。
- 在机适配的采集状态新增上机前置门禁只读检查：前置门为 NO_GO、缺失或不可读、或未同时给出实机放行与确认口令时一律 BLOCKED，不再输出 READY。
- 新增下一轮单模型上机统一入口，支持无设备 dry-run 与合成设备 simulate，复用逐帧自动停止链路；dry-run 因前置门 NO_GO 退出码2，simulate 合成流程退出码0，仅证明流程可执行、不构成实测证据。
- 定向回归三个测试文件合计30项全部通过、无跳过。

**最终判断**：上机前置门禁仍为 NO_GO（唯一硬失败为光瞳半径门禁），单模型入口**不可上机**；本轮未产生任何新的机上结论，未放宽、未改写任何冻结判据。

## F-20261222-03 6. 实跑命令与验证结果

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/newton_raphson_offline_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/newton_raphson_offline_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-02

所有命令在仓库根目录以虚拟环境解释器运行：

| 命令 | 退出码 | 结果 |
|---|---|---|
| `.venv/Scripts/python.exe scripts/phase_retrieval/newton_raphson_offline_20261222.py calibrate` | 0 | pass=True，最大绝对误差0.0 |
| `.venv/Scripts/python.exe scripts/phase_retrieval/newton_raphson_offline_20261222.py audit` | 1 | decision=NO-GO，3项阻塞，符合门禁预期 |
| `.venv/Scripts/python.exe scripts/phase_retrieval/newton_raphson_offline_20261222.py dry-run` | 1 | status=BLOCKED，decision=NO-GO，符合门禁预期 |
| `.venv/Scripts/python.exe scripts/phase_retrieval/newton_raphson_offline_20261222.py simulate` | 0 | pass=True，两形状链路通过 |
| `.venv/Scripts/python.exe -m pytest -q tests/ao_shaping/ml/phase_retrieval/test_newton_raphson_offline_20261222.py` | 0 | 8 passed in 21.79s |
| `.venv/Scripts/python.exe -m pytest -q tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -k newton` | 0 | 3 passed，49 deselected in 6.08s |

干跑的门禁结果为：冻结仿真门NO-GO，真实迁移终稿定标GO，采集哈希门NO-GO，牛顿侧相位盘门NO-GO。即使显式提供执行开关、设备释放确认与固定确认令牌，干跑仍保持BLOCKED，确认设备步骤前自动停止有效。模拟设备测试只读已落盘实测帧，验证复算链路与冻结分母缺失拒绝，不构成牛顿整形实测证据。

## F-20261222-02 6. 实跑命令与验证结果

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gs_family_frozen_audit_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-01, T-shapetrials-02, T-shapetrials-42

所有命令在仓库根目录以虚拟环境解释器运行：

| 命令 | 退出码 | 结果 |
|---|---|---|
| `.venv/Scripts/python.exe scripts/slm/gs_family_frozen_audit_20261222.py calibrate` | 0 | pass=True，最大绝对误差0.0 |
| `.venv/Scripts/python.exe scripts/slm/gs_family_frozen_audit_20261222.py gs-audit` | 0 | verdict=insufficient，1个批次，冻结判定为None |
| `.venv/Scripts/python.exe scripts/slm/gs_family_frozen_audit_20261222.py simulate` | 0 | pass=True，两形状链路通过 |
| `.venv/Scripts/python.exe scripts/slm/gs_family_frozen_audit_20261222.py dry-run` | 0 | status=DRY_RUN，1项阻塞 |
| `.venv/Scripts/python.exe scripts/slm/gs_family_frozen_audit_20261222.py dry-run --execute --device-release --confirm RUN` | 1 | 冻结分母缺失导致阻塞，符合门禁预期 |
| `.venv/Scripts/python.exe -m pytest tests/ao_shaping/slm/test_gs_family_frozen_audit_20261222.py -q --no-header` | 0 | 7 passed in 5.62s |

## F-20261222-01 4. 下一轮单模型入口子命令实跑

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：23
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/fouriergsnet_offline_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/gsnet_single_model_entry_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-42, T-shapetrials-03, T-shapetrials-23

入口脚本`gsnet_single_model_entry_20261222.py`各子命令实跑结果如下，均未接触设备。`prepare`分别以`--probe-mode single --probe zern`与`--probe-mode multi`各执行一次，两种模式均写出配置与相位盘清单。

| 子命令 | 退出码 | 结果 |
|---|---|---|
| prepare --probe-mode single --probe zern | 0 | 写出5份相位盘与目标掩膜记录，含SHA256与角色标注 |
| prepare --probe-mode multi | 0 | 同上，恢复多探针默认配置 |
| preflight | 1 | verdict=NO_GO，符合预期（存在阻塞失败） |
| self-test | 0 | 冻结三指标模拟复算最大绝对差0，method链可重现 |
| dry-run（single） | 0 | verdict=NO_GO，device_access=none，frame_plan=14帧，未碰设备 |
| dry-run（multi） | 0 | verdict=NO_GO，device_access=none，frame_plan=20帧，未碰设备 |

preflight共12项门禁，阻塞失败4项：

| 门禁 | 状态 | 证据 |
|---|---|---|
| candidate_target_matches_frozen_shapes | 失败 | 现有代理盘目标是合成方形，与冻结十字、星形不一致 |
| pupil_geometry_unresolved | 失败 | 冻结R=262与刀口R≈235冲突，未裁决 |
| ccd_scale_unresolved | 失败 | 相机尺度0.923与7.2531、7.594口径冲突未裁决 |
| bench_preconditions_verified | 失败 | 光路六项与曝光窗口为现场项，离线不可判定；须现场复验并写入`optical_path_record.json`后才可放行 |

其余8项通过，包括真实transfer终稿基线角色、代理盘不声明整形质量、冻结恢复门证据可读、三指标唯一口径、单探针与多探针各自文件名唯一、CCD坐标语义，以及非阻塞的设备未放行确认。

模拟复算以已落盘transfer帧重放冻结三指标：cross的EE_ROI为0.0024209、核心CV为0.2687346、目标Pearson为0.6320822；star的EE_ROI为0.0064737、核心CV为0.1297665、目标Pearson为0.6362266。相对零相位零假设，两者联合胜判定均为否，因为核心CV变大；这与冻结负结果一致，也再次说明扣减口径不能翻案。

## F-20261221-02 复核记录

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_pair_20261221/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_pair_20261221.py`
- **关联排障条目**：T-shapetrials-36, T-shapetrials-16

[采集计划](../../../report/device-calibration/logs/plans/issue270_pupil_pair_20261221.md)｜[会话记录](../../../data/debug/pupil_pair_20261221T101340Z/record.json)｜[原始日志](../../../data/debug/pupil_pair_20261221T101340Z/issue270_pupil_pair_20261221.log)

|执行命令|退出码|
|---|---:|
|`.venv/Scripts/python.exe scripts/slm/pupil_pair_20261221.py`|0|
|`.venv/Scripts/python.exe scripts/slm/pupil_pair_20261221.py --device`|1|
|`.venv/Scripts/ruff.exe check scripts/slm/pupil_pair_20261221.py`|0|
|`.venv/Scripts/ruff.exe format --check scripts/slm/pupil_pair_20261221.py`|0|

运行环境设置为`PYTHONPATH=src;libs;scripts/slm`和`AO_SKIP_CUBLAS_PRELOAD=1`。带设备参数的命令仅记录本次执行历史。

## F-20261221-01 有效光瞳与十字目标同曝光实测中止记录

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：14
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_pair_20261221/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_pair_20261221.py`
- **关联排障条目**：T-shapetrials-16, T-shapetrials-36

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/pupil_pair_20261221.py`](../../../scripts/slm/pupil_pair_20261221.py)
> **复现命令**: `.venv/Scripts/python.exe scripts/slm/pupil_pair_20261221.py --device`
> **运行环境**: 硬件；大恒相机编号0，计划12位全帧，曝光0.025ms。
> **说明**: 相机首次打开未找到编号0，已中止，未打开调制器。光瞳与十字目标对照均无实测帧。
<!-- provenance:end -->

2026年12月21日｜[议题#270](https://github.com/ywzhang909/AO-shaping/issues/270)

## 结论

北京时间18:13:40至18:13:41，大恒相机首次打开时驱动返回`ConnectionAbortedError: Camera ID 0 not found.`。设备打开失败1次，成功0次，未重试。程序未执行空间光调制器打开步骤，未下发相位，互斥锁已释放。现有证据无法区分供电、链路、相机枚举及其他原因，也无法判断空间光调制器是否在线。

**本次没有取得图像。** 双轴中心、半宽、不确定度及对称性均无法判定。反演相位与迁移优化终盘之间是否联合胜、是否三指标严格胜亦无法判定。没有可计算的胜率或扣减诊断。

## 采集参数与停止点

计划按编号0选择大恒相机，原生2592×1944、12位、全帧保存，曝光设定0.025ms。调制器计划使用1号板、1064nm、1920×1200面板、2π对应993灰阶。此前检查未见仓库占用标志及其他台架采集进程，程序取得设备锁后才尝试打开相机。未操作激光。

|检查项|计划|实测|
|---|---|---|
|曝光读回与峰值|平场及正式目标窗2000–3600计数|无读回、无帧|
|饱和|全帧≥4015计数的帧数须为0|未测，不能判通过|
|双轴刀口|每轴32等分、2次重复，平场峰周围40像素半径积分|两轴均0帧|
|同曝光对照|十字目标交替5对|0对|

## 冻结判定

逐帧表无数据行。下表列出两组有效帧数及中位数缺失情况。能量占比以同曝光平场全帧总能量为分母，核心变异系数以同曝光平场核心均值为分母，相关系数使用原始目标窗。只有能量占比升、核心变异系数降、相关系数升三者同时严格成立才判联合胜。

|组别|有效帧|目标区能量占比|核心变异系数|皮尔逊相关系数|
|---|---:|---|---|---|
|迁移优化终盘|0|未测|未测|未测|
|反演相位盘|0|未测|未测|未测|

离线已核对十字目标迁移盘与60步优化终盘逐元素相同，反演盘来自220步优化，两个输入均与清单哈希一致。历史记录中0.681是横轴半高宽的跨日期比值，262.5像素为纵轴边缘到中心的距离，两者不能直接比较。历史记录和离线模型均未计入本次实测。

## 复核记录


…（正文截断，完整证据见来源报告）

## F-20261220-04 完整命令、退出码与关键输出

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：15
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/yan2026_phase_retrieval_20261217/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/build_report.py`
- **关联排障条目**：T-shapetrials-12, T-shapetrials-02, T-shapetrials-08, T-shapetrials-11, T-shapetrials-14, T-shapetrials-15

| 序号 | 命令 | 退出码 | 关键输出 |
|---|---|---|---|
| 1 | `.venv\Scripts\python.exe -c "from ao_shaping.tools.kernels.device_mutex import default_lock_path;print(default_lock_path('bench').exists())"` | 0 | False；python/pythonw 进程数 0 |
| 2 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_capture_20261220.py --dry-run --operator issue270_recover_phase_20261220 --out-dir .../bench_recover_dryrun_20261220T130729Z --exposure-ms 0.025 --flat-exposure-ms 0.025 --wait-until-idle 120 --post-acquire-delay-s 210` | 0 | 序列 20 帧、曝光 0.025/0.025ms |
| 3 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_capture_20261220.py --device --device-released --operator issue270_recover_phase_20261220 --out-dir data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z --exposure-ms 0.025 --flat-exposure-ms 0.025 --wait-until-idle 120 --post-acquire-delay-s 210` | 0 | 20 帧、20 条 SHA 清单、全 0.025ms、无饱和、release 三项 true、elapsed 228.05s；磁盘 13 个唯一帧文件（见缺陷） |
| 4 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_analysis_20261220.py --capture-dir data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z` | 1 | `分析失败：frame hash mismatch: zern_000.npy`（首轮帧被覆盖） |
| 5 | `.venv\Scripts\python.exe -c "派生13帧哈希匹配目录 _derived13"` | 0 | 保留 13/20 帧，标签计数 black=3/half=1/zern=3/rand_lp=3/rand_hp=3，无像素改动 |

…（正文截断，完整证据见来源报告）

## F-20261220-03 任务项与判定

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/yan2026_phase_retrieval_20261217/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/build_report.py`
- **关联排障条目**：T-shapetrials-14, T-shapetrials-02, T-shapetrials-08, T-shapetrials-11, T-shapetrials-12, T-shapetrials-15

| 任务 | 状态 | 证据 |
|---|---|---|
| 上机前自核锁与进程 | 完成 | `bench.lock` 不存在、python/pythonw 进程 0 |
| Dry-run 复核序列与参数 | 完成 | 退出码 0；序列 20 帧（协议文本写 21 帧，脚本冻结序列求和为 20，如实记录）、曝光 0.025/0.025ms |
| 单次设备会话采集 | 完成 | 目录 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/`；20 帧、uint16 全帧、逐帧 SHA、曝光读回全 0.025ms、`saturated_px=0` |
| 停止条件/设备异常 | 未触发 | 无 -10002；`device_release.json` 三项全 true、`capture_complete=true`、`elapsed_s=228.05`（含 210s 冷却） |
| 完整 20 帧冻结分析 | 失败 | `frame hash mismatch: zern_000.npy`（7 帧被覆盖），退出码 1，原始目录保留失败证据 |
| 13 帧真实留存派生分析 | 完成 | 派生目录 `_derived13`；逐帧数组 SHA 校验全通过；退出码 0 |
| 冻结门是否翻案 | 否 | MAE/SSIM/FRCM 冻结门不变；整形有效性与相位恢复有效性均未建立 |

## F-20261220-02 摘要

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/yan2026_phase_retrieval_20261217/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/build_report.py`
- **关联排障条目**：T-shapetrials-08, T-shapetrials-02, T-shapetrials-11, T-shapetrials-12, T-shapetrials-14, T-shapetrials-15

按冻结补充协议（`../../../../../../../../beam-shaping/logs/plans/issue270_recover_phase_bench_frozen_supplement_20261220.md`）在用户显式放行下占用 bench 一次，仅验冻结门认证的 `recover_phase`（已知相位上屏→CCD远场→冻结模型恢复），不复测 `design_phase`、不改门禁。采集脚本 A-B-B-A 序列 20 帧、曝光 0.025ms、全程无饱和、设备锁与 SLM/相机干净释放、冷却 210s。发现采集脚本文件名碰撞缺陷：A-B-B-A 第二轮 `zern/half/black` 写入首轮同名文件，7 帧原始字节被覆盖，完整 20 帧逐帧哈希门禁如实失败（退出码 1）。以 13 帧哈希真实匹配的留存原始帧（无像素改动、逐帧 SHA 校验仍生效）派生目录完成冻结分析：三探头 measured 与同采样 simulated control 几乎一致，且均不优于零相位零假设。**结论：机上结果不支持 FourierGSNet 具备实机 `recover_phase` 能力。**

## F-20261220-01 最终证据：FourierGSNet `recover_phase` 单次上机验证（2026-12-20）

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/yan2026_phase_retrieval_20261217/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/build_report.py`
- **关联排障条目**：T-shapetrials-11, T-shapetrials-02, T-shapetrials-08, T-shapetrials-12, T-shapetrials-14, T-shapetrials-15

### 摘要

按冻结补充协议（`../../../../../../../../beam-shaping/logs/plans/issue270_recover_phase_bench_frozen_supplement_20261220.md`）在用户显式放行下占用 bench 一次，仅验冻结门认证的 `recover_phase`（已知相位上屏→CCD远场→冻结模型恢复），不复测 `design_phase`、不改门禁。采集脚本 A-B-B-A 序列 20 帧、曝光 0.025ms、全程无饱和、设备锁与 SLM/相机干净释放、冷却 210s。发现采集脚本文件名碰撞缺陷：A-B-B-A 第二轮 `zern/half/black` 写入首轮同名文件，7 帧原始字节被覆盖，完整 20 帧逐帧哈希门禁如实失败（退出码 1）。以 13 帧哈希真实匹配的留存原始帧（无像素改动、逐帧 SHA 校验仍生效）派生目录完成冻结分析：三探头 measured 与同采样 simulated control 几乎一致，且均不优于零相位零假设。**结论：机上结果不支持 FourierGSNet 具备实机 `recover_phase` 能力。**

### 任务项与判定

| 任务 | 状态 | 证据 |
|---|---|---|
| 上机前自核锁与进程 | 完成 | `bench.lock` 不存在、python/pythonw 进程 0 |
| Dry-run 复核序列与参数 | 完成 | 退出码 0；序列 20 帧（协议文本写 21 帧，脚本冻结序列求和为 20，如实记录）、曝光 0.025/0.025ms |
| 单次设备会话采集 | 完成 | 目录 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/`；20 帧、uint16 全帧、逐帧 SHA、曝光读回全 0.025ms、`saturated_px=0` |
| 停止条件/设备异常 | 未触发 | 无 -10002；`device_release.json` 三项全 true、`capture_complete=true`、`elapsed_s=228.05`（含 210s 冷却） |
| 完整 20 帧冻结分析 | 失败 | `frame hash mismatch: zern_000.npy`（7 帧被覆盖），退出码 1，原始目录保留失败证据 |
| 13 帧真实留存派生分析 | 完成 | 派生目录 `_derived13`；逐帧数组 SHA 校验全通过；退出码 0 |
| 冻结门是否翻案 | 否 | MAE/SSIM/FRCM 冻结门不变；整形有效性与相位恢复有效性均未建立 |

### 冻结指标（13帧派生分析，两套口径并列）

冻结评分口径：`MAE<=0.05`、`SSIM>=0.9`、`FRCM<=0.2`（权重 SHA `e8d526b9…`，初始化 seed 22，来自冻结门注册）。下表为相位恢复指标 `phase_mae_rad`（去低阶）与 `raw_phase_mae_rad`（原始包裹），相对同采样仿真控制与零相位零假设判定。


…（正文截断，完整证据见来源报告）

## F-20261218-05 2.4 轴交换离线追查（2026-12-18，纯离线，不改冻结矩阵）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[r2_r3_contract_20261218.md](../../../shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md)
- **设备任务启动脚本**：`scripts/slm/forward_obs_eq_coordinate_contract_20261218.py`
- **关联排障条目**：T-shapetrials-03

离线脚本`scripts/slm/r3_axis_swap_investigation_20261218.py`退出码0，产物`data/debug/r2_r3_r6_offline/20261218/axis_swap_investigation.json`。追查分五步：

**（1）冻结矩阵的列序自洽性。** `fit.geometry()`的组装式是`matrix = stack([mean_x, mean_y], axis=1)`，列序`[panel x ramp, panel y ramp]`，行序随`locate()`返回的`(x=col, y=row)`。逐位核对：`ramp_matrix[:,0]`与`ramp_samples.x`的两条样本均值相等（`[7581.392, +263.448]`），`ramp_matrix[:,1]`与`ramp_samples.y`均值相等（`[−272.304, 7543.255]`），`allclose(atol=0)`为true。把样本按`(y=row, x=col)`的另一种轴约定重排，得到的矩阵与存值不等且大分量换位。结论：**存值只与`(x=col, y=row)`这一种轴约定自洽**，也就是说冻结矩阵自身内部没错位，错位在它与其它会话/场测量之间。

**（2）ramp 标签的轴。** `capture.probes()`（`src/ao_shaping/tools/slm/transfer/capture.py` L384-405）中`ramp_x`用`coord=xx`（列）、`ramp_y`用`coord=yy`（行），相位`sign·2π·coord/period`。用 replay 相位文件的梯度复核：`sample_0001..0004`为`ramp_x`（gx非零、gy=0），`sample_0005..0008`为`ramp_y`（gy非零、gx=0）。

**（3）三份实测会话与冻结矩阵的比较。** 按同一公式`slope=(spot(+1)−spot(−1))·period/2`，用`locate()`的`(x=col, y=row)`口径重算`(dcol, drow)`：

|会话|ramp_x 主位移轴|ramp_y 主位移轴|矩阵列与大分量同号|
|---|---|---|---|
|replay 2026-10-26|drow（−7479 / +174，|drow|>|dcol|）|dcol（+7497 / +156）|是|
|closed_loop 2026-11-27|drow（−7556 / +155）|dcol（+7599 / +185）|是|
|mil 2026-12-02|drow（−7612 / +106）|dcol（+7588 / +181）|是|
|冻结 2026-12-11|**dcol**（+7581 / +263，|dcol|>|drow|）|**drow**（−272 / +7543）|—|


…（正文截断，完整证据见来源报告）

## F-20261218-04 3.1 判据退化登记（正式结论边界）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[r1_sampling_convergence_20261218.md](../../../shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md)
- **设备任务启动脚本**：`scripts/slm/sampling_convergence_audit_20261218.py`
- **关联排障条目**：T-shapetrials-17, T-shapetrials-01, T-shapetrials-20

G2 的原始形态在近零 Pearson 上不可判别：分母本身就是 1e-4 − 1e-2 量级的噪声型小量，任何绝对差都会被放大成百分比量级。登记如下，供后续引用：

- Pearson 本身量级：中位绝对值 3.2e-3（逐帧落在 1e-4 − 1e-2 区间）。
- 逐帧 Pearson 绝对差：最大 1.84e-4，中位 3.2e-5。
- 两档预测逐像素相关：0.999968。
- 两档预测总光量相对差：3.5e-6。

**G2 的原始形态不可复用于后续结论。** 任何新的收敛判据（绝对差阈值、量级无关的归一化量，或改用有非零量级的相关量）都必须走新的预注册并经用户批准后生效，不得在本轮现场改判据，也不得用下述补充读数覆盖 G2 的判定。

## F-20261218-03 3. G2：控制网格收敛（按字面判据不通过）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：27
- **证据来源**：标题信号
- **来源报告**：[r1_sampling_convergence_20261218.md](../../../shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md)
- **设备任务启动脚本**：`scripts/slm/sampling_convergence_audit_20261218.py`
- **关联排障条目**：T-shapetrials-20, T-shapetrials-01, T-shapetrials-17

`fft_size` 固定 1024、`pixel_samples` 固定 3，在 `grid_size` 384 与 512 两档间比较逐帧 Pearson 的相对变化。

| 量 | 数值 |
|---|---|
| 超门槛帧 | 16 / 48（最大 0.218，出现在第 39 帧） |
| 逐帧 Pearson 绝对差 | 最大 1.84e-4，中位 3.2e-5 |
| 预测 EE 绝对差 | 最大 2.60e-3 |
| Pearson 本身量级 | 中位绝对值 3.2e-3 |
| 两档预测逐像素相关系数（第 1 帧） | 0.999968 |
| 两档预测总光量相对差 | 3.5e-6 |

后两项的自洽性检查用的是第 1 帧（square，A = 0.25 rad）的两份预测图直接逐像素比较。结论是：`grid_size` 从 384 到 512 时，预测图像在像素层面几乎不动（最大偏差为峰值的 2.1%，且集中在单像素峰位上），Pearson 的抖动在绝对量上不超过 1.84e-4。

判据失败的直接原因是分母：诊断口径下的无模板 Pearson 本身就在 1e-4 − 1e-2 量级（模型未拟合，预期近零），相对变化把 1e-4 量级的绝对差放大成了 20% 量级。**这是判据的可判别性退化，不是模型对 `grid_size` 敏感。**

其他档位组合的对比（都以 384 档为基准）：

| 对照档 | 逐帧 Pearson 绝对差最大 | 中位相对变化 |
|---|---|---|
| 1024 / 512 | 1.84e-4 | 9.6e-3 |
| 1536 / 384 | 6.23e-5 | 4.1e-3 |
| 1536 / 512 | 1.59e-4 | 3.4e-3 |
| 2048 / 384 | 7.78e-5 | 4.8e-3 |
| 2048 / 512 | 1.51e-4 | 5.8e-3 |

也就是说，`fft_size` 变动引起的 Pearson 扰动与 `grid_size` 变动同量级甚至更小，G2 的失败没有任何「某个档位特别不稳定」的指向。

### 3.1 判据退化登记（正式结论边界）

G2 的原始形态在近零 Pearson 上不可判别：分母本身就是 1e-4 − 1e-2 量级的噪声型小量，任何绝对差都会被放大成百分比量级。登记如下，供后续引用：

- Pearson 本身量级：中位绝对值 3.2e-3（逐帧落在 1e-4 − 1e-2 区间）。
- 逐帧 Pearson 绝对差：最大 1.84e-4，中位 3.2e-5。
- 两档预测逐像素相关：0.999968。
- 两档预测总光量相对差：3.5e-6。

**G2 的原始形态不可复用于后续结论。** 任何新的收敛判据（绝对差阈值、量级无关的归一化量，或改用有非零量级的相关量）都必须走新的预注册并经用户批准后生效，不得在本轮现场改判据，也不得用下述补充读数覆盖 G2 的判定。

### 3.2 target Pearson 补充读数（诊断补充，不作判定）


…（正文截断，完整证据见来源报告）

## F-20261218-02 5. 中止时的进度与数据质量

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：13
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v4_replan_abort_20261218/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py`（正文推断）
- **关联排障条目**：T-shapetrials-19, T-shapetrials-09

| 项 | 实测 |
|---|---|
| X 轴均值帧 | `192`（编号 0000–0191，计划 243） |
| X 轴方差帧 | `192` |
| Y 轴 | `0`（未开始） |
| `manifest.finished` | `null` |
| `manifest.error` | `SantecError: 写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)` |
| 单帧饱和硬停 | 未触发 |
| 均值帧任一像素 ≥4095 | `0 / 192`（饱和口径已验证：均值帧按 uint16 存、倍率 16，判定前除以 16） |
| 总能量（末点首点比） | `7.595415e7 / 7.612034e7 = 0.9978` |

帧数据目录：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`。已采帧未删除、未覆盖。

## F-20261218-01 旋转后光瞳中心刀口复测 v4 低曝光重做：采集中止记录（2026-12-18）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：13
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v4_replan_abort_20261218/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-19

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py`](../../../scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`](../../../scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py)
> **运行环境**: 硬件；2026-12-18 v4 低曝光重做（新实验，0.025ms）单批次采集中止，占用 SLM #1 与 Daheng CCD 与激光，finally 干净释放；记录与复核离线完成
> **说明**: v4 光瞳中心刀口复测低曝光重做中止记录：唯一改动为曝光 0.031→0.025ms，W/半宽/步长/点数/K/平场峰值带/G1′-G6′与V1-V8原文不变；平场峰值2996在[2050,3450]内、饱和0、两轴倾斜参考位移239.221/235.784px均≥150px；X轴192/243、Y轴0/243时因SLM内存写入USB错误(-10032)中止，manifest.finished=null；0.025ms全程无饱和（192均值帧无一像素≥4095，总能量末首比0.9978）；无任何门控可判，不重跑、不降阈值、未删帧。
<!-- provenance:end -->

**日期**：2026-12-18
**性质**：新实验（曝光由冻结 `0.031 ms` 改为 `0.025 ms`）；采集中止，非完成、非门控失败
**最终状态**：`blocked-on-hardware`

## 1. 摘要

v4 首轮在冻结 `0.031 ms` 下平场无法进入冻结峰值带、随后中断；经用户裁定以**更低曝光**重做为**新实验**，只改曝光常数，`W=250`、半宽 `{32,96,160}`、步长 8、每轴 243 点、近端余量 500、`K=64` 以及 G1′–G6′/V1–V8 原文与阈值一律不变。曝光选取由 P1 探针完成，取 `0.025 ms` 后由冻结包装器启动本轮设备扫描。

扫描在 X 轴第 192 点后因 **SLM 应用内存写入 USB 错误**中止：`manifest.finished = null`，`manifest.error = "SantecError: 写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)"`。`device_release.json` 的 `2026-12-18T22:51:29+0800` 是 finally 块干净释放设备的时间，**不是采集完成时间**。X 轴 192/243、Y 轴 0/243，本轮**没有任何一条门控可判通过或失败**。

## 2. 设备占用与释放

| 阶段 | 记录 |
|---|---|

…（正文截断，完整证据见来源报告）

## F-20261216-01 1. 摘要

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`
- **关联排障条目**：T-shapetrials-08, T-shapetrials-02, T-shapetrials-03

本次工作只做离线修订：新增 v3 曝光/重取冻结附文件，修改设备就绪包装脚本，新增显式 `--pre-tune-exposure` 路径并补齐单测。新路径在扫描帧之前用平场与 X/Y 两轴首点半平面斜坡相位调到共同不饱和曝光，随后全程锁定曝光；扫描期不再调用会改变曝光的重取逻辑，任何帧饱和立即硬停。G5 的窗口、曝光、帧数三项冻结值不放宽，G1–G6 与 V1–V8 的名称、顺序、阈值和判定字符串保持不变。

所有验证均为离线：定向 pytest `20 passed`，`py_compile` 与 `ruff` 均为退出码 `0`，`--dry-run` 与 `--verify` 均为退出码 `0`。验证后确认采集目录 `data/capture/pupil_knife_v3_20261216_retry` 不存在、台架锁不存在；没有打开 SLM、CCD 或激光，没有执行 `--device`，没有 commit、push 或 git add。

## F-20261215-11 9. 可复核命令与产物

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_existing_analysis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_existing_analysis_20261215.py`
- **关联排障条目**：T-shapetrials-12, T-shapetrials-01, T-shapetrials-02

| 命令 | 退出码 | 说明 |
|---|---:|---|
| `.venv\Scripts\python.exe scripts/slm/target_phase_existing_analysis_20261215.py` | 0 | 生成复算结果与两张诊断图 |
| `.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_target_phase_existing_analysis_20261215.py -q --disable-warnings` | 0 | 6项通过，0项失败 |

复算结果目录中的数值文件哈希为`78cf17ef33e1f745a876f4f315f2de0c170a70f31508d74dc80e36769324109e`，两幅诊断图的哈希分别为`e7d5db67b0766cdfc45dfd0d7814309864bb0a6e9e73d8280eee57e988797c1c`与`aeed8432f03b3f98ea2d8a373313703cf90e48e898ecda29a475cba439a31c67`。复算全程未占用设备。

## F-20261215-10 4. 离线验证记录

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`
- **关联排障条目**：T-shapetrials-03, T-shapetrials-02, T-shapetrials-08

| 验证项 | 命令 | 结果 |
|---|---|---|
| 语法编译 | `.venv\Scripts\python.exe -m py_compile scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py tests\ao_shaping\scripts\test_hwverify_pupil_knife_v3_device_ready_20261215.py` | 退出码 `0` |
| 静态检查 | `.venv\Scripts\python.exe -m ruff check scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py` | `All checks passed!`，退出码 `0` |
| 定向单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py -q` | `20 passed in 48.52s`，退出码 `0` |
| 离线预演 | `.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --dry-run --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --dry-run-out data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json` | 退出码 `0`；`device_touched=false`、`device_imports_loaded=false` |
| 离线核对 | `.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --verify --verify-no-cli --verify-out data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md` | 退出码 `0`；`VERIFY_OK_WITH_DOCUMENTED_DEVIATIONS` |

…（正文截断，完整证据见来源报告）

## F-20261215-09 2. 采集执行与退出

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216_retry/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-02

执行命令：

```bash
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

- 后台采集退出码：`CAPTURE_EXIT=1`
- 后台采集耗时：`CAPTURE_ELAPSED_S=1202.622`
- 清单记录：`started=2026-12-16T03:22:39Z`、`finished=2026-12-16T03:42:37Z`、`elapsed_s=1198.11`
- 采集日志末尾记录：`设备采集判定未通过：verdict=DESIGN_GATE_FAILED_V3 criteria_judged=False`，随后保存 SLM 配置并关闭 SLM #1。

采前已按冻结流程完成只读检查：目标目录不存在，两处 `bench.lock` 不存在，无匹配采集进程，Windows PnP 显示 SLM/相机 `OK`，wrapper `--dry-run --pre-tune-exposure` 与 `--verify --verify-no-cli` 均退出 0。

## F-20261215-08 3. 采集命令与退出码

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/panel_double_read_gate_20261204.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-08, T-shapetrials-19

执行命令（冻结参数未改动）：

```powershell
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --out data/capture/pupil_knife_v3_20261216 --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

- 退出码：`2`（记录于`data/capture/pupil_knife_v3_20261216_exit.txt`）
- 标准输出/错误日志：`data/capture/pupil_knife_v3_20261216_stdout.log`
- 运行日志：`data/capture/pupil_knife_v3_20261216/pupil_knife_v3_device_ready_run.log`
- 启动时间：`2026-12-16T01:55:55Z`（CST 09:55:55）；清释放时间：`2026-12-16T01:59:43Z`（CST 09:59:43）
- 失败信息原文：`2026-12-16 09:59:42.912 | ERROR | __main__:run_device:976 - 设备采集失败：retake 改变了曝光（0.068 -> 0.032 ms），违反 G5 两轴同一曝光`

---

## F-20261215-07 单测（口径对齐 + 结构 + 真实数据回归钉）

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/knife_r1_diagnose_20261215.py`
- **关联排障条目**：T-shapetrials-32, T-shapetrials-01, T-shapetrials-02

.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/slm/test_knife_r1_diagnose_20261215.py -q
```

- 诊断脚本退出码 0；单测 40 passed；ruff 全过。
- 关键对齐：`seg_fraction` / `blurred_chord` / `levels_and_widths` 与冻结实现逐字段一致（单测断言），故本报告的成因分析适用于 V1–V8 的同一模型与同一 §3 口径。
- 本机定向 pytest 偶发 `Windows fatal exception: code 0xc0000139` faulthandler 转储属进程退出阶段告警，判定只看 pytest 汇总行与退出码。

## 8. 关联

- 冻结预注册与勘误：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md`（及 `_addendum.md`，不改动）。
- r1 原始数据与重判：`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/`。
- 诊断输出：`data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`。
- 冻结实现基准：`scripts/slm/hwverify_pupil_knife_v2_20261214.py`、`scripts/slm/hwverify_pupil_knife_edge_20261212.py`。

## F-20261215-06 旋转后光瞳中心刀口复测失败成因离线诊断（2026-12-15）

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/knife_r1_diagnose_20261215.py`
- **关联排障条目**：T-shapetrials-01, T-shapetrials-02, T-shapetrials-32

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/knife_r1_diagnose_20261215.py`](../../../scripts/slm/knife_r1_diagnose_20261215.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/knife_r1_diagnose_20261215.py --out-dir data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215`
> **数据/关联脚本**: [`tests/ao_shaping/scripts/slm/test_knife_r1_diagnose_20261215.py`](../../../tests/ao_shaping/scripts/slm/test_knife_r1_diagnose_20261215.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v2_20261214.py`](../../../scripts/slm/hwverify_pupil_knife_v2_20261214.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_edge_20261212.py`](../../../scripts/slm/hwverify_pupil_knife_edge_20261212.py)
> **运行环境**: 离线；只读 r1 原始帧与重判 JSON，未占用 SLM/CCD/激光
> **说明**: r1 两轴宽度差（V8）与 R–s 简并（V5）的离线成因诊断：平台电平估计量为主因，固定窗弦面积为次因；不重判、不放宽 V1–V8、不采纳任何半径。
<!-- provenance:end -->

**日期**：2026-12-15  
**性质**：离线只读诊断，无设备占用（不占用 SLM / CCD / 激光）  
**判定口径**：沿用 2026-12-14 冻结预注册 V1–V8 与实现口径勘误（不新设、不放宽任何门限）；诊断只解释"为何失败"，不改变冻结判据、不重判 r1、不采纳任何半径。  
**只读输入**：`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/`（旋转后刀口复测第 1 轮，下称 r1 的原始帧与清单）与同目录重判结果 `offline_v2_rejudge_20261214T151132Z.json`。  
**诊断输出**：`data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`（新目录，未覆盖 r1 原目录）。  

…（正文截断，完整证据见来源报告）

## F-20261215-05 6 两组后续实验对失败半径的实际依赖

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01

- 刀口复测：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`只读复用冻结脚本与预注册，先验半径`R_PRIOR=262.0`和先验中心`(1050,712.5)`来自独立预注册，不读取`halfplane_manifest.json`、`r_star`、`cx`或`d*`。`G6`是`s∈[5,70]`内的模拟可辨识门，`V8`是跨轴形状比门，不是半平面半径门。12月16日半径失败不使刀口复测前提失效；唯一提示是机上`s`超出设计区间时设计不适用，且`G6`通过不等于真实可辨识。
- 零级抑制同曝光配对：`scripts/slm/zero_order_suppression_pair_20261215.py`只读既有第四版冻结配置、清单与四个相位盘，目标中心`(1654.8,1107.1)`、零级盘中心`(1234,1106)`、半径40px均为独立冻结几何；判据中的`R`是零级能量占比中位数比，不是光瞳半径。该组不读取半平面结果，因此在各自设计检查与门限下可独立判定。

两组都没有“必须先解决失败半径”的代码依赖；但按本次裁定，设备未放行，两者均未启动。

## F-20261215-04 3. 回灌结果

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：25
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dual_weight_offline_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_offline_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-34, T-shapetrials-03, T-shapetrials-05

执行命令：

```bash
.venv\Scripts\python.exe -m scripts.slm.dual_weight_offline_20261215 --mode offline --rounds 2 --phases-per-round 8 --a-steps 3 --a-lr 0.02 --a-cap 0.1 --exposure-ms 0.2 --b-iterations 8 --b-patience 8 --b-min-delta 1e-4 --span 160 --replay-source-split train --eval-holdout-split validation --out data/debug/dual_weight_offline_20261216/20261216T031600Z
```

退出码 0，`report.json` 顶层 `status=complete`、`device_touched=false`、`rounds=2`、`phases_per_round=8`、`latest_model_published=false`、`replay_holdout_disjoint=true`、`b_learn_lowfreq=false`。预检 `dataset_ok=true`、`checkpoint_ok=true`、`g1_released=null`、`g2_configured=false`、`live_allowed=false`。

| 轮次 | 相位数 | CV起点范围 | CV末值范围 | 轮均CV | 逐步单调 | 重拟合迭代 | 重拟合损失 | 采纳 |
|---|---|---|---|---|---|---|---|---|
| 第0轮 | 8 | 0.2460–0.2584 | 0.2256–0.2339 | 0.23034 | 8/8通过 | 8 | 0.32712 | 采纳 |
| 第1轮 | 8 | 0.2343–0.2408 | 0.2197–0.2244 | 0.22196 | 8/8通过 | 8 | 0.34701 | 拒绝（留出L1劣化） |

B 权留出集保真度（`n_held_out=12`，评估留出=`validation`）：

| 时点 | 检查点 | Pearson中位数 | 相对L1中位数 | 相对L2中位数 |
|---|---|---|---|---|
| 第0轮拟合前（初始基准） | 原始冻结检查点 | 0.9177 | 0.6000 | 0.4105 |
| 第0轮拟合后（采纳） | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合前 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合后（拒绝） | `round_01/fit_b` | 0.8047 | 0.5869 | 0.6123 |
| 终态（最终采纳前向重测） | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |


…（正文截断，完整证据见来源报告）

## F-20261215-03 3. 回灌结果

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：24
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dual_weight_offline_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_offline_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-34

执行命令：

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --mode offline --rounds 2 --phases-per-round 8 --a-steps 3 --b-iterations 8 --span 160 --out data/debug/dual_weight_offline_20261215/20261215T154325Z
```

退出码0，`report.json`顶层`status=complete`、`device_touched=false`、`rounds=2`、`phases_per_round=8`、`latest_model_published=false`。预检`dataset_ok=true`、`checkpoint_ok=true`、`g1_released=null`、`g2_configured=false`、`live_allowed=false`。

| 轮次 | 相位数 | CV起点范围 | CV末值范围 | 轮均CV | 逐步单调 | 重拟合迭代 | 重拟合损失 |
|---|---|---|---|---|---|---|---|
| 第0轮 | 8 | 0.2460–0.2584 | 0.2256–0.2339 | 0.23034 | 8/8通过 | 8 | 0.32712 |
| 第1轮 | 8 | 0.2343–0.2408 | 0.2197–0.2244 | 0.22196 | 8/8通过 | 8 | 0.34701 |

B权留出集保真度（`n_held_out=12`）：

| 时点 | 检查点 | Pearson中位数 | 相对L1中位数 | 相对L2中位数 |
|---|---|---|---|---|
| 第0轮拟合前 | 原始冻结检查点 | 0.9177 | 0.6000 | 0.4105 |
| 第0轮拟合后 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合前 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合后 | `round_01/fit_b` | 0.8047 | 0.5869 | 0.6123 |

数据流核对：S2回放目录含源清单34行、`validation`回放12行；相位批次每轮8个`.npy`，清单中`role=a_phase_rad`并含`phase_rad_sha256`；两轮重拟合均写入独立目录，未写共享`latest`。

## F-20261215-02 4.1 命令与存档

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dual_weight_frozen_verify_20261217/README.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_offline_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-23

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z --rounds 1
```

退出码 0；复核存档 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json` 顶层 `status=complete`、`device_touched=false`、`rounds=1`、`phases_per_round=8`、`replay_source_split=train`、`eval_holdout_split=validation`、`replay_holdout_disjoint=true`、`b_rounds_adopted=[true]`、`latest_model_published=false`；`verdict.frozen_thresholds` 记录 `A_target_cv=0.23089722740005592`、`B_forward_relative_l1=0.6000237917599613`、`tolerance=1e-9`、`margin=0.0` 与基线来源路径。

## F-20261215-01 4. 冻结阈值复核

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/dual_weight_frozen_verify_20261217/README.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_offline_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-23, T-shapetrials-12

### 4.1 命令与存档

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z --rounds 1
```

退出码 0；复核存档 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json` 顶层 `status=complete`、`device_touched=false`、`rounds=1`、`phases_per_round=8`、`replay_source_split=train`、`eval_holdout_split=validation`、`replay_holdout_disjoint=true`、`b_rounds_adopted=[true]`、`latest_model_published=false`；`verdict.frozen_thresholds` 记录 `A_target_cv=0.23089722740005592`、`B_forward_relative_l1=0.6000237917599613`、`tolerance=1e-9`、`margin=0.0` 与基线来源路径。

### 4.2 复核数值

- A 逐相位 `cv_final`（8 相位）：[0.22956463907866956, 0.23117602653681846, 0.22849747186270125, 0.23182024143372046, 0.23150395000653348, 0.23390677093366308, 0.2306184282632934, 0.22563307959020132]；与干净基线逐项相等；8/8 `cv_monotonic=true`；中位数 0.23089722740005592（= `T_A`）。
- B 前向保真（validation 留出 n=12）：初始 `relative_l1_median=0.6000237917599613`（= `T_B`），终态 `0.5494762523881709`；`pearson_median` 0.9177489855999239 → 0.8487938608616008，`relative_l2_median` 0.41049673919209045 → 0.5315829402360439；`b_guard_audit` 单轮 `adopted=true`、`degraded=false`。

### 4.3 判据逐项

| 判据 | 冻结口径 | 复核结果 | 状态 |
|---|---|---|---|
| A 均匀度收敛 | 逐步 CV 非增、终值不高于初始，且每相位 `cv_final ≤ T_A + 1e-9` | 8/8 单调且终值≤初始；4/8 相位高于 `T_A`（相位 1、3、4、5） | **fail** |

…（正文截断，完整证据见来源报告）

## F-20261214-06 调制预检门限裁定：S1b 0.808 记为旋转前基准、已失效（2026-12-14）

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：14
- **证据来源**：标题信号
- **来源报告**：[precheck_ratio_ruling_20261214.md](../../../shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-38

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/hwverify_halfplane_20261214.py`](../../../scripts/slm/hwverify_halfplane_20261214.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_s1b_discriminators_20261209.py`](../../../scripts/slm/hwverify_s1b_discriminators_20261209.py)
> **运行环境**: 离线；人工撰写裁定，只读 data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214，未占用 SLM/CCD/激光
> **说明**: S1b 0.808 记为旋转前基准、已失效；预检结论需决策，C 步重扫继续阻塞。重跑 hwverify_s1b_rerun_20261214 由另一条线发起。
<!-- provenance:end -->

## 1. 裁定

- `MOD_RATIO_S1B = 0.80832`（来源 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.json`，字段 `center_intensity_ratio_f2_over_f0`）记为**旋转前基准、已失效**，不再作为预检门限使用。
- 窗口④前的调制预检结论记为**需决策**（非 PASS，非 FAIL）。
- 窗口③ C 步细网格重扫**继续阻塞**，直到新几何下的预检基准经预注册并实测确认。
- 冻结标准不放宽；`MOD_RATIO_GATE_HI = 0.95` 不改动。

## 2. 证据

| 运行 | git_head | 几何（面板中心, 半径） | center_intensity_ratio F2/F0 | total_energy_ratio F2/F0 | verdict |
|---|---|---|---|---|---|
| S1b 原始 `hwverify_s1b_20261209T043438Z` | （旋转前） | (1050, 712), 262 | 0.80832 | 1.00764 | panel_responds |
| halfplane 预检 `halfplane_boundary_20261214` | `ae5b45f8` | (1320, 824.5), 360 | 0.95922 | —（energy_near_s1b=true） | modulation_precheck_failed |
| S1b 原口径重跑 `hwverify_s1b_rerun_20261214` | `8afafea8` | (1050, 712), 262 | 0.31931 | 0.99791 | panel_responds |


…（正文截断，完整证据见来源报告）

## F-20261214-05 门禁

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_net_20261214/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_net_20261214/train.py`（正文推断）
- **关联排障条目**：T-shapetrials-18

.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_net_20261214.py -q --no-header
```

训练评估 EXIT=0；门禁 `10 passed`，EXIT=0。

---

**Done**：相位生成网络离线训练与评估完成；留出集网络＋单样本迁移在组中位数口径对载波Adam-150与Adam-450均为CV＋Pearson两指标胜、EE微幅劣，严格三指标联合胜不成立；单例口径分别为4/12与1/12。网络核心价值为强初始与部分形状约3倍步数收敛加速，对等预算未超越Adam；EE在成形帧间的判据分辨率问题及真实同例跨度已披露，全部为模型空间结论。
**Verified**：门禁 pytest 10/10 EXIT=0；训练/评估 EXIT=0；冻结未扣减口径与机上同源；数据划分按形状族严格隔离。
**Remaining**：机器对照（网络相位盘 vs 迁移优化 final 相位盘，同曝光，cross/star，600 px 离轴）待授权上机；网络对等预算下未超越 Adam 反演的根因（物理保真）属本方向既有结论，非本报告可解。
**Needs from user**：无（本报告为离线收尾，机器对照待设备授权与调度）。

## F-20261214-04 验证记录

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/physical_fidelity_audit_20261214/README.md)
- **设备任务启动脚本**：`scripts/slm/physical_fidelity_20261214/audit.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-05

本车道定向测试使用上述两个测试模块并以`-k physical_fidelity`筛选，结果为6passed、1454deselected，EXIT=0；包括两个数值行为测试与本报告的登记/链接参数化测试。JUnit证据为`data/debug/physical_fidelity_20261214/pytest_scoped.xml`。本车道脚本、测试与登记文件的ruff检查EXIT=0；新增脚本与测试格式检查EXIT=0。全库provenance同步检查EXIT=0，353份登记、0个header漂移。

额外运行完整报告溯源测试模块时，结果为1440passed、20failed，EXIT=1，JUnit证据为同目录`pytest.xml`。失败均来自本车道之外：19份未登记报告（包括并发搬迁中的历史报告），以及一份搬迁后相对链接失效的历史报告。同步脚本只把未登记报告列为提示，不令`--check`失败；pytest对此更严格，因此两者结果不同。本车道没有修改这些报告、清空他车道索引或降低门禁。不能将此记录称作全库测试通过。

## F-20261214-03 3. 数据独立性核实（B 重拟合是否用到 validation 12 行）

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_loop_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-28, T-shapetrials-02, T-shapetrials-13

**结论：未泄漏。B 重拟合的训练目标与差分监督都不含 validation 12 行，留出指标独立、不偏乐观。**

证据（代码路径 `src/ao_shaping/tools/slm/transfer/fit.py`）：

1. `load_dataset`（L134–L228）在 `train_all=False` 时，训练掩模严格等于 `split=="train"` 的行（L224–L228，`raise ValueError("independent training and validation phases required")`）；本脚本以默认 `train_all=False` 调用（不传 `--train-all`），且回灌 manifest 的分割为 `{calibration: 10, train: 12, validation: 12}`（实测复核）。
2. 差分监督 `build_differential_supervision`（L269 起）：「`When ``train`` is given, only pairs whose members are both training rows contribute, so a held-out validation member can never leak into the differentiable training objective.`」（L271–L277，L293–L294 落实排除）。
3. 损失函数 `fit_loss`（L582 起）只对训练掩模计算：`p = prediction[model.train_mask]`、`target = model.images[model.train_mask]`（L605–L606），而 `model.train_mask` 来自 `comps.train`（L802），即 `load_dataset` 的训练掩模。
4. S4 的留出评估用 `_fit.load_dataset(..., train_all=False)` 重建模型后取 `held_out = ~train`（`scripts/slm/dual_weight_loop_20261214.py` L536–L546），`n_held_out=12` 正是 validation 12 行。

训练迭代 8 步、早停（`--patience 8`）只看训练损失（`best_loss` 遍历 loss history，L823–L860），未以 validation 做选模。因此 `pearson_median=0.849`、`relative_l2_median=0.532` 是真实留出指标。

> 提醒：这 12 行 validation 同时是 S2 回放的帧来源（回放复用其存储帧），因此指标揭示的是「B 重拟合对这批历史帧的预测能力」，并非对 A 新相位的实测验证——这正是 `cross_phase_caveat` 的含义，A 相位本身从未上机。

## F-20261214-02 A 权单测 1 例失败的定位（既有环境问题，非本轮改动）

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_loop_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-13, T-shapetrials-28

失败用例：`test_minimal_bench_runs_end_to_end`，错误 `ValueError: 面板→网格往返不严格相等（最大偏差 7.55715）`，位于 `scripts/slm/offline_sota_bench_20261210.py:135` 的 `panel_to_grid` 严格往返校验。

根因（已复核）：bench 面板按 **384 控制网格**平铺生成（`pitch=5`，`rows=240`），但该测试的 checkpoint 走 `data/slm_models/22030108/latest/frozen_parameters.json`（**占位符目录**，未按真实序列号展开），其 `grid_size=240`。在 gs=240 网格下往返偏差 `cross_transfer_phase_rad.npy` = 7.5571（与报错 7.55715 一致）；在 gs=384 网格下全部面板偏差 = 0.0000。即**失败由开发期占位 checkpoint 与 bench 产物的网格口径不一致造成**，`to_panel`/`panel_to_grid` 本身在正确 grid_size 下是严格逆。该测试 7/8 通过，其余 3 项纯函数用例（注册表、往返、TV 近端）全部通过。

§7 A 权命令行参数核实：`scripts/slm/target_phase_inversion_20261210.py` argparse 含 `--holdout`（默认 cross）、`--device`（默认 cuda）、`--fit-steps`（默认 240）、`--invert-steps`（默认 260）、`--fewshot-shapes`——§7 的 `--device cpu --invert-steps 260 --fit-steps 240` 与 argparse 定义一致。该脚本还依赖 `RUN_DIR/capture_manifest.json`、knee、phases 等既有产物（均已存在），但 checkpoint 指向占位目录，`--device cpu` 可跑但 bench 网格口径不匹配，故其单测失败为本轮不做端到端复核的原因，实际参数以本表为准。

§7 B 权命令行核实：`fit.py` argparse 定义 `--dataset`/`--checkpoint` 为必填、`--out` 必填、`--span` 默认 160；§7 的 B 命令缺 `--dataset`，且 `--checkpoint <latest>`/`--span <span>` 未给具体值，属待核实项，实际以脚本内 `fit.main()` 注入的 sys.argv 为准（见 §3 S3）。

> 说明：本机定向 pytest 输出偶发夹带 `Windows fatal exception: code 0xc0000139` 的进程退出期 faulthandler 转储（`_cublas_preload`），判定只看 pytest 汇总行与退出码，不影响上述结论。

## F-20261214-01 1. 测试证据

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)
- **设备任务启动脚本**：`scripts/slm/dual_weight_loop_20261214.py`（正文推断）
- **关联排障条目**：T-shapetrials-13, T-shapetrials-02, T-shapetrials-28

| 测试 | 命令 | 退出码 | 汇总 |
|---|---|---|---|
| 编排脚本单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py -q` | 0 | `12 passed` |
| 离线闭环仿真单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py -q` | 0 | `5 passed` |
| B 权（fit 相关）单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_fit_checkpoint_write.py tests/ao_shaping/tools/slm/transfer/test_fit_f02_f04.py tests/ao_shaping/tools/slm/transfer/test_fit_flat_origin.py tests/ao_shaping/tools/slm/transfer/test_lowfreq_phase_dof.py tests/ao_shaping/scripts/test_refit_transfer_forward.py -q` | 0 | `52 passed` |
| A 权（目标相位反演基准）单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` | 1 | `7 passed, 1 failed` |

### A 权单测 1 例失败的定位（既有环境问题，非本轮改动）

失败用例：`test_minimal_bench_runs_end_to_end`，错误 `ValueError: 面板→网格往返不严格相等（最大偏差 7.55715）`，位于 `scripts/slm/offline_sota_bench_20261210.py:135` 的 `panel_to_grid` 严格往返校验。


…（正文截断，完整证据见来源报告）

## F-20261212-02 冻结401²与外推平场分母的最终离线裁定

- **日期**：2026-12-12　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python scripts/slm/target_phase_extrapolated_verdict_20261212.py --run-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212 --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212
```

主会话执行退出码0，关键输出为`cross k=42.5294 反演未胜（负结果）`与`star k=42.5294 反演未胜（负结果）`，正式结果标签为`frozen_401_primary_authorized`。本命令仅访问已存输入和派生输出，不开设备、不取锁。两侧成形帧均为1.446ms实测；平场实测0.034ms，以42.52941176470588倍外推完整未扣减数组。E0从76524003外推为3254520833.4705877，明确是推断分母而非实测同曝光。

主值为冻结401×401双线性裸box求和，未构造221²替代网格。cross反演/迁移的EE分别4.547753342914268e-5/4.558199734791793e-5、CV分别0.003610714795701085/0.0030029500908000245、Pearson分别-0.021819860625001877/-0.02586870595413935；star对应EE为0.00014754524078063166/0.00014555908664896282、CV为0.0039037953917099694/0.0036380169494982036、Pearson为-0.05282415705203582/-0.05960311977663209。严格联合判定两形状均反演未胜。CV诊断均通过，其余两项未达诊断参照，不作硬停条件。

已执行的定向验证：

```powershell
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py -q -p no:faulthandler
.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_extrapolated_verdict_20261212.py tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py
```


…（正文截断，完整证据见来源报告）

## F-20261212-01 第 2 步逐盘与共同曝光采集

- **日期**：2026-12-12　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-03, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

### 冻结401²与外推平场分母的最终离线裁定

```powershell
uv run python scripts/slm/target_phase_extrapolated_verdict_20261212.py --run-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212 --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212
```

主会话执行退出码0，关键输出为`cross k=42.5294 反演未胜（负结果）`与`star k=42.5294 反演未胜（负结果）`，正式结果标签为`frozen_401_primary_authorized`。本命令仅访问已存输入和派生输出，不开设备、不取锁。两侧成形帧均为1.446ms实测；平场实测0.034ms，以42.52941176470588倍外推完整未扣减数组。E0从76524003外推为3254520833.4705877，明确是推断分母而非实测同曝光。

主值为冻结401×401双线性裸box求和，未构造221²替代网格。cross反演/迁移的EE分别4.547753342914268e-5/4.558199734791793e-5、CV分别0.003610714795701085/0.0030029500908000245、Pearson分别-0.021819860625001877/-0.02586870595413935；star对应EE为0.00014754524078063166/0.00014555908664896282、CV为0.0039037953917099694/0.0036380169494982036、Pearson为-0.05282415705203582/-0.05960311977663209。严格联合判定两形状均反演未胜。CV诊断均通过，其余两项未达诊断参照，不作硬停条件。

已执行的定向验证：

```powershell
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py -q -p no:faulthandler
.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_extrapolated_verdict_20261212.py tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py
```


…（正文截断，完整证据见来源报告）

## F-20261211-19 首次第 2 步任务（机时冲突）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-31, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_live --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，2026-12-11 21:04:52 +08:00 在相机首次打开阶段停止。关键异常：

```text
InvalidAccess: DeviceManager.open_device_by_sn:{-8}
Access denied:{-1005}
When write CCP register,the requested device is denied.
```

此前同命令加 `--dry-run` 退出 0，完成真实盘清单、哈希及几何加载，未开设备。真实任务记录 `exposure_gate={}`、`shapes={}`、`frames=[]`、`capture_complete=false`；0 张新帧，未执行五盘曝光门禁，无共同曝光与三指标结果。没有用先前前置探测的 0.05 ms 冒充本次逐盘合规曝光。

只读核验 `pair_capture_live/device_release.json` 退出 0：`released_at_utc=2026-12-11T13:04:52Z`，相机 `opened=false`、SLM `constructed=false`；灰0、SLM close、camera close 均按未打开状态跳过；`lock_released=true`、`close_errors=[]`，根 `bench.lock` 不存在。异常后未重试打开。

定向实现验证：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q` 退出 0，`16 passed in 13.02s`；相关 pair / step1 / tool 三测试文件联合运行退出 0，`36 passed`；`ruff check scripts/slm/target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py` 退出 0，`All checks passed!`。新入口联合判定为反演 EE↑、CV↓、Pearson↑；旧实现疑似反向 CV 符号保持原样，不据旧符号宣称胜出。

主会话收口复核：

```powershell
```

## F-20261211-18 防撞修正后重试

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_retry --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1：`逐盘门禁失败 cross_inversion: 8 次未收敛 (last peak=1068 sat=0)`。两次防撞检查均 `candidate_files=0 blocking=false active_dirs=[]`，设备身份检查通过。flat 请求 0.05 ms → 读回 0.05 ms，峰值 3684；调低请求约 0.035 ms → 读回 0.034 ms，峰值 2556；均无饱和。cross 反演盘各次设备读回曝光 / peak / saturated_px：

```text
0.050 / 153 / 0
0.069 / 190 / 0
0.097 / 239 / 0
0.137 / 334 / 0
0.192 / 418 / 0
0.268 / 557 / 0
0.376 / 830 / 0
0.527 / 1068 / 0
```

后续三盘未采集，无共同曝光、分母及新三指标。只读重载核验退出 0：10 张全帧形状均 (1944,2592)、dtype uint16；20 项文件 SHA256 通过、0 失败。释放记录 `2026-12-11T14:06:13Z`：灰0、SLM close、camera close、lock release 均成功，错误列表为空，根锁不存在。

防撞小修定向验证：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q` 退出 0，`24 passed in 12.76s`；pair / step1 / tool 相关三文件验证退出 0，`44 passed`；ruff 退出 0，`All checks passed!`。主会话上述重试命令加 `--dry-run` 退出 0。

## F-20261211-17 扩展为 16 次搜索后的重采

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-47, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，关键输出：`SLM -10002/未找到USB设备，只判一次不重试`。两次防撞检查均 `candidate_files=0 blocking=false`；相机成功打开，SLM 未打开，0 帧，五盘曝光/共同曝光/分母/三指标均未执行。只读清单核验退出 0：`released_at_utc=2026-12-11T14:46:55Z`，相机 `closed=true`，锁释放成功，根锁不存在，`close_errors=[]`；灰0及 SLM close 因未打开跳过。异常后未重试。

修复验证（退出码均 0）：

```powershell
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py -q
ruff check scripts/slm/target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

关键输出分别为 `28 passed in 13.63s`、`48 passed in 12.57s`（0 failed）、`All checks passed!`、`check: clean`。同正式采集命令加 `--dry-run`，主会话执行退出 0，显示最多 16 次、2000–3600、饱和 0、不打开设备。

## F-20261211-16 2026-12-12 USB 恢复后真实重采

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212 --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，关键输出：`cross: 同曝光 1.061000 ms 的 flat 不合规 (peak=4095 sat=751)，门禁停`。同命令加 `--dry-run` 退出 0。两次写入防撞检查均无活动，设备身份匹配。逐盘实际曝光 / peak / saturated_px：

```text
flat_gray0           0.034 / 3126 / 0
cross_inversion      1.446 / 2685 / 0
cross_transfer_final 1.446 / 2641 / 0
star_inversion       1.446 / 2766 / 0
star_transfer_final  1.446 / 2562 / 0
cross pair inversion 1.061 / 3506 / 0
cross pair transfer  1.061 / 3122 / 0
cross common flat   1.061 / 4095 / 751
```

cross 两侧共同曝光通过，平场未通过；无有效冻结分母，未生成合规三指标/联合判定；star 共同曝光阶段未执行。四套整形盘首两档的单调性异常告警已保留于 manifest，未隐去或用于放宽门禁。

只读核验退出 0：102 项 SHA256 全通过、0 失败；51 CCD 帧均为 uint16、(1944,2592)，峰值/饱和数重载一致，51 路径及51帧哈希各自唯一。释放记录 `released_at_utc=2026-12-12T07:35:31Z`，灰0、SLM close、camera close、lock release 均成功，`close_errors=[]`，根锁不存在。

## F-20261211-15 确认出光后的第 1 步现场探测

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python scripts/slm/target_phase_exposure_probe_20261211.py --out-dir data/debug/target_phase_tool_20261211/exposure_probe_live --exposures 0.2 2 20 --strong-low-ms 0.05 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 0，`strong_saturated pass=True`。构造相机前显式 `AO_DAHENG_MAX_EXPOSURE_MS=300`，结束恢复；设备读回量程 0.02–1000 ms，身份全部匹配。首档 0.2 ms 峰值 4095、均值 15.605678321711629、饱和 100；改采 0.05 ms 峰值 2951、均值 15.110117431603413、饱和 0；两次曝光读回均等于请求，按预定分支不采 2 / 20 ms。

原始两帧重新加载核验 max / mean / saturated_px 与清单一致，2 项 SHA256 通过、0 项失败。`released_at_utc=2026-12-11T12:30:12Z`；灰0复位、SLM close、camera close、锁释放全部成功，`close_errors=[]`，根锁不存在。本任务仅做第 1 步，没有目标对照。

离线实现证据（均退出 0）：`ruff check scripts/slm/target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py` 输出 `All checks passed!`；`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py -q` 输出 `8 passed in 3.09s`。主会话同正式命令加 `--dry-run` 退出 0，明确不取锁、不打开设备。

## F-20261211-14 曝光响应的只读分支核验

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-16, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python data/debug/target_phase_tool_20261211/exposure_review/review_exposure.py
```

退出码 0，8 张原始帧全部读取成功，0 项读取失败。逐档 max/mean 已在正文表格记录；关键输出：

```text
attempt_08_flat.npy exp=2.093 max=44.000 mean=15.192 min=5.000
peak fit: slope=0.7205/unit intercept=39.885 R2=0.0159
peak max/min=1.278 | exposure max/min=10.465
mean fit: slope=0.1499/unit intercept=14.890 R2=0.9360
```

输出 JSON 和 PNG 均位于 `data/debug/target_phase_tool_20261211/exposure_review/`；PNG 已检查可读并复制到报告的 `figures/peak_vs_exposure_20261211.png`。峰值近常量，不支持按 44/2.093 斜率穿过原点外推。按用户分支停止，未打开设备、未进行 100–300 ms 重试；EE_ROI / 核心 CV / Pearson 均无新增实测值。`raw_manifest.json` 没有 mean 字段，第 8 张原始数组均值为 15.192395960346492，未复现转述的 0.313。

## F-20261211-13 用户确认设备上电后的独立采集

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-03, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

首次停止后，用户确认 SLM、激光已上线并明确授权重新采集；保留首次失败目录，新任务另存以下目录：

```powershell
uv run python scripts/slm/target_phase_tool_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/capture_retry --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1。2026-12-11 17:20:42 +08:00 关键输出：`[gate] 曝光窗口未收敛（8 次尝试）: 最后 peak=44 sat=0`。曝光读回依次为 0.2、0.279、0.39、0.545、0.763、1.068、1.495、2.093 ms；峰值依次为 36、40、44、46、37、40、37、44；饱和像素均为 0。

只读核验第二次任务清单及释放记录，退出码 0：`identity.pass=true`、`capture_complete=false`、`plan_results=null`、`frozen_denominators=null`；11 张完整 CCD 帧与 11 张实际下发灰度盘共 22 项 SHA256，`22 passed, 0 failed`。未进入新盘对照，无实测收益判决。

释放记录 `released_at_utc=2026-12-11T09:20:42Z`：`shutdown.slm_flat_gray0.ok=true`；`devices.slm.closed=true`；`devices.camera.closed=true`；`lock_released=true`；`close_errors=[]`。顺序为灰0 → SLM close → camera close → 自有锁释放，根 `bench.lock` 不存在。曝光门禁停止后没有再开设备。

## F-20261211-12 硬件停止与释放证据

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-13, T-shapetrials-03, T-shapetrials-09, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
uv run python scripts/slm/target_phase_tool_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/capture --wait-until-idle 900 --post-acquire-delay-s 210
```

后台执行工具报告退出码 1。2026-12-11 17:13:03 +08:00 关键输出：

```text
[device] SLM -10002/未找到USB设备，只判一次不重试: SantecError: 无法打开SLM #1 (错误码: -10002, 未找到USB设备，请检查设备电源和连接)
```

只读核验 `data/debug/target_phase_tool_20261211/capture/device_release.json`：

```text
released_at_utc=2026-12-11T09:13:03Z
devices.slm.opened=false
devices.camera.opened=true
devices.camera.closed=true
closed_normally=true
close_errors=[]
lock_released=true
capture_complete=false
```

相机正常关闭，自有锁正常释放；SLM 未成功打开，未显示相位。`capture_manifest.json` 的 `frames=[]`、`frozen_denominators=null`。仓库根 `bench.lock` 不存在。此次设备打开失败后未再探针、未再重试，0 张新实测帧，未生成任何虚构机上指标。

## F-20261211-11 旧新口径复算与独立验证

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-32, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17

```powershell
.venv\Scripts\python.exe scripts\slm\target_phase_metric_adapter_20261211.py
.venv\Scripts\python.exe -m pytest tests\ao_shaping\scripts\test_target_phase_metric_adapter_20261211.py -q
.venv\Scripts\ruff.exe check scripts\slm\target_phase_metric_adapter_20261211.py tests\ao_shaping\scripts\test_target_phase_metric_adapter_20261211.py
```

三条命令退出码均为 0。复算生成 `metrics_old_new.csv`、`frozen_sources.csv` 和 `metrics_summary.json`；定向测试 `14 passed in 3.03s`、0 failed；ruff `All checks passed!`。实际采用全帧分母 `76532272.0`，十字/星形平场核心均值分别为 `15.098573409336012` / `15.104507607940072`，三项与参考帧复算完全一致。

## F-20261211-10 定向核验

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-25, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_predict_20261211.py -q
```

退出码 0，`5 passed in 2.88s`，0 failed。

```powershell
uv run ruff check scripts/slm/target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_predict_20261211.py
```

退出码 0，`Ruff: No issues found`。

```powershell
uv run python -m scripts.slm.target_phase_tool_audit_20261211 --plates-dir data/debug/target_phase_tool_20261211/phases --out data/debug/target_phase_tool_20261211/plate_audit.json --figure report/shape_trials/target_phase_tool_20261211/figures/target_phase_20261211.png
```

退出码 0，`files_passed=17 files_failed=[] plate_roundtrips_passed=4`；观测重建 Pearson `0.6907825946726849`、总光量比 `0.9999999999999959`。

## F-20261211-09 执行证据

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-13, T-shapetrials-03, T-shapetrials-09, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线；本方向完整执行命令与退出码记录
> **说明**: 仅记录实际执行证据；硬件占用与释放另见主报告。
<!-- provenance:end -->

## 离线生成

```powershell
uv run python -m scripts.slm.target_phase_predict_20261211 --observation-phase data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy --observation-frame data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy --reference-flat data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy --out-dir data/debug/target_phase_tool_20261211/phases --device cuda
```

退出码 0。2026-12-11 14:30:29 +08:00 完成十字和星形的迁移 60 步、反演 220 步。先前相同命令因后台超时设为 1 s 被终止，退出码 143；未据此声明成功，随后以 600000 ms 超时完整重跑成功。

## 定向核验

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_predict_20261211.py -q
```

退出码 0，`5 passed in 2.88s`，0 failed。

```powershell
uv run ruff check scripts/slm/target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_predict_20261211.py
```

退出码 0，`Ruff: No issues found`。

```powershell
uv run python -m scripts.slm.target_phase_tool_audit_20261211 --plates-dir data/debug/target_phase_tool_20261211/phases --out data/debug/target_phase_tool_20261211/plate_audit.json --figure report/shape_trials/target_phase_tool_20261211/figures/target_phase_20261211.png
```


…（正文截断，完整证据见来源报告）

## F-20261211-08 上机采集脚本（2026-12-11）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_robustness_scan_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_inversion_20261210_bench_plates.py`
- **关联排障条目**：T-shapetrials-09

上机测试的采集脚本已编写并通过 dry-run 验证（EXIT=0，22 个产物文件，19 条 manifest 条目）：

- 脚本：`scripts/slm/target_phase_inversion_bench_capture_20261211.py`
- dry-run 产物：`data/debug/target_phase_inversion_bench_capture_20261211_dryrun/`
- 相位板来源：`scripts/slm/target_phase_inversion_20261210_bench_plates.py`
- 冻结判据：EE_ROI↑、core CV↓、target Pearson↑ 三项同时成立，反演才算胜出

## F-20261211-07 后续工作

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_robustness_scan_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_inversion_20261210_bench_plates.py`
- **关联排障条目**：T-shapetrials-09

### 预测远场图（2026-12-11）

离线模型空间的反演 vs transfer 对比已生成预测远场图，供上机实测后直接目视比对：

- 产物目录：`report/shape_trials/target_phase_predicted_figures_20261211/`
- 复现脚本：`scripts/slm/target_phase_predicted_figures_20261211.py`
- 内容：cross / star 两形状的 transfer vs inversion 预测远场（npy + PNG 对比图 + manifest）

### 上机采集脚本（2026-12-11）

上机测试的采集脚本已编写并通过 dry-run 验证（EXIT=0，22 个产物文件，19 条 manifest 条目）：

- 脚本：`scripts/slm/target_phase_inversion_bench_capture_20261211.py`
- dry-run 产物：`data/debug/target_phase_inversion_bench_capture_20261211_dryrun/`
- 相位板来源：`scripts/slm/target_phase_inversion_20261210_bench_plates.py`
- 冻结判据：EE_ROI↑、core CV↓、target Pearson↑ 三项同时成立，反演才算胜出

## F-20261211-06 定向检查

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-36

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py -q
```

初次退出码 1：`1 failed, 3 passed in 7.02s`，测试目标过小导致核心腐蚀后仅有一个像素、标准差为零；增大测试目标后退出码 0：`4 passed in 1.09s`。没有运行全套测试。

```powershell
.\.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_offzero_plates_20261211.py scripts/slm/target_phase_offzero_geometry_20261211.py scripts/slm/target_phase_inversion_bench_capture_20261211.py scripts/slm/target_phase_inversion_20261210_bench_plates.py tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py
```

初次退出码 1：12 个未使用的 E402 noqa；移除后退出码 0：`All checks passed!`。

## F-20261211-05 原始数据复核

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-36, T-shapetrials-12

初次复核命令：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_audit_20261211.py data/debug/target_phase_offzero_20261211/live
```

程序退出码 1；19 项原始文件清单中 13 通过、6 个尺寸字段失败，18 个指标全部重算一致。修正前清单保留，可重现首次审计失败。

保留原清单后修正元数据并复核：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_audit.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_offzero_audit_20261211.py','data/debug/target_phase_offzero_20261211/live','--repair-shape-metadata'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('AUDIT_EXIT',r.returncode);sys.exit(r.returncode)"
```

退出码 0，`AUDIT_EXIT 0`；19 原始文件 ok / 0 bad；18 指标一致 / 0 不一致。修正不写任何原始 `.npy`，逐项修正记录与原清单均留存。

## F-20261211-04 相位生成

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-36

初次运行命令：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate.log
```

退出码 1；失败原因 `AttributeError: 'FrozenDefocusParameters' object has no attribute 'origin'`。已将字段纠正为 `origin_xy`，此时未占用硬件。

第一次修正后运行：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_retry.log
```

PowerShell 包装退出码 1，日志实际已生成两种形状相位与完整 manifest，无 Python traceback。日志输出到 stderr 的重定向使本次包装状态不宜作为程序退出码证据，因此另外使用明确传回子进程状态的包装在独立目录复现：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_verified.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_offzero_plates_20261211.py','--out-dir','data/debug/target_phase_offzero_20261211/reproduction_phases'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('GENERATION_EXIT',r.returncode);sys.exit(r.returncode)"
```

验证包装退出码 0，关键输出 `GENERATION_EXIT 0`。通过/失败数不适用于连续优化程序；是否成功以程序退出码和输出清单为准。

## F-20261211-03 命令与退出码记录

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-36

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

全部命令工作目录为 `D:\Projects\TIFO\AO-shaping`。只列与实验、修改验证和交付直接相关的执行命令；文件阅读、工具检索不计为实验命令。日志副本见 `evidence/`。

## 相位生成

初次运行命令：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate.log
```

退出码 1；失败原因 `AttributeError: 'FrozenDefocusParameters' object has no attribute 'origin'`。已将字段纠正为 `origin_xy`，此时未占用硬件。

第一次修正后运行：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_retry.log
```

PowerShell 包装退出码 1，日志实际已生成两种形状相位与完整 manifest，无 Python traceback。日志输出到 stderr 的重定向使本次包装状态不宜作为程序退出码证据，因此另外使用明确传回子进程状态的包装在独立目录复现：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_verified.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_offzero_plates_20261211.py','--out-dir','data/debug/target_phase_offzero_20261211/reproduction_phases'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('GENERATION_EXIT',r.returncode);sys.exit(r.returncode)"
```

验证包装退出码 0，关键输出 `GENERATION_EXIT 0`。通过/失败数不适用于连续优化程序；是否成功以程序退出码和输出清单为准。

## 干运行与硬件

硬件前的干运行：

```powershell
```

## F-20261211-02 6. 中止与记录规则

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_gate_capture_prereg_20261211.md](../../../shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md)
- **设备任务启动脚本**：`scripts/slm/eval_forward_prediction_baseline_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-19, T-shapetrials-01

- USB −10002：不循环重试，按 `run_success` 记 `no_success`；零轮运行（rounds==0）不记成功。
- 参考漂移超容限、饱和、窗口无效或零级/+1 窗交叠导致 `available=false`：该段判不可判定，不进入采纳。
- 光瞳中心/半径当日实测与预注册值偏差 > 2 px：记录差异，以实测值重算，不静默沿用预注册值。
- 采纳状态遵循 `proposal → model_pass → device_pass → accepted`；拒绝候选不得成为最终状态，每次采纳须有独立 CCD 证据。
- 采集后回写本报告与 `forward_baseline_20261210.md` 的真实状态与证据路径，不以更新后的阈值追认旧实验成功。

## F-20261211-01 3. 采集预算（最低诊断预算，异常重采另记）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[pupil_gate_capture_prereg_20261211.md](../../../shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md)
- **设备任务启动脚本**：`scripts/slm/eval_forward_prediction_baseline_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-19

| 分组 | 形状数 | 幅值档数 | 每状态帧数 | 帧数 | 附加 |
|---|---|---|---|---|---|
| 门控整形帧 | 6 | 8 | 1 | 48 | 倾斜 + 离焦相位 |
| 参考平场 | 6 | — | 前后各 1 | 12 | 与整形帧同曝光 |
| 暗场 | — | — | ≥20 | ≥20 | 同曝光 |
| 合计 | — | — | — | **≥80** | — |

重复帧、同一 ± 对、同一相位复测归属同一数据分组；重复状态不计新的独立相位。
饱和帧、窗口无效帧单独记录，不进入判读。

## F-20261210-13 相关脚本

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_predicted_figures_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predicted_figures_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-45

- `scripts/slm/target_phase_inversion_20261210.py`：反演主模块，含
  `build_forward`、`fit_nuisance`、`invert_phase`、`render_predicted` 等。
- `scripts/slm/target_phase_inversion_20261210_bench_plates.py`：生成上机相位板，
  与预测图脚本共用 `_psf_aware_params` 的同口径换算。
- `scripts/slm/target_phase_inversion_bench_capture_20261211.py`：上机采集脚本，
  dry-run 已通过（EXIT=0），输出至
  `data/debug/target_phase_inversion_bench_capture_20261211_dryrun/`。

## F-20261210-12 一、设备占用与释放（合规报告）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_direction_v2_20261210.md](../../../shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_direction_v2_20261210.py`
- **关联排障条目**：T-shapetrials-21, T-shapetrials-10

- 占用设备：SLM #1（序列 22030108）、Daheng CCD（序列 FJB24112232）；脚本未控制激光，不宣称激光开关动作。
- 动作：一次 SDK open（权威台架锁全程持有）→ 光路探针 → 冻结 E(0) → 3 半径 × 2 形状 × 2 侧 × 5 帧交错采集 → 回位漂移复核 → 一次 close → 释放锁。
- 时间线（本地）：锁获取 2026-12-10T12:59:36Z；设备打开 2026-12-10T12:59:38Z；回位平场/关闭/释放 2026-12-10T13:00:46Z。
- 关闭状态：日志明确“成功关闭 SLM #1”，`capture_complete=true`，退出码 0；无 `-10002`，未重试 open，无假死判据触发。
- 背对背 open/close 纪律：本轮 open 距上次 20:35:16 释放已超过 200 s，无需 `--post-acquire-delay-s 210`。

## F-20261210-11 摘要

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_bench_verify_20261210.md](../../../shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_bench_verify_20261210.py`
- **关联排障条目**：T-shapetrials-08, T-shapetrials-01

2026-12-10 13:53 至 13:54（本地时区）完成一次机上公平对照采集：对两个严格未见形状——十字形与星形——各加载两块已在建模车道落盘的实际驱动相位盘（一侧为迁移优化器真正输出的整形相位，另一侧为目标远场反演相位），在同一冻结目标掩膜、同一曝光下各采一帧远场，共 4 帧形状帧，另采冻结总能量平场帧、回位平场与光路探针帧。单次设备开启、权威锁全程持有、正常释放，退出码 0。

**实测确认结论（证伪性结果，不作美化）**：三指标联合裁定下，十字形上反演相位三项同向优于真实迁移整形相位（窗内能量占比 +0.000093、核心变异系数 −0.097、目标相关系数 +0.021，判反演胜）；星形上反演相位仅窗内能量占比升高（+0.000257），核心变异系数反而变差（+0.277）、目标相关系数下降（−0.097），判混合、无联合胜者。两种未见形状给出**不一致**的联合裁定，因此「反演相位相对真实迁移整形相机的优势可稳定复现」这一命题**未获机上支持**；这是本次验证的实际结果，不改写为反演全胜。星形上反演不占优，与离线建模阶段的预期方向一致，但离线方向一致不等于机上成立，本报告把两者严格分开陈述。

**指标口径**：窗内能量占比的分母为采集开始时冻结的全帧总能量 E(0)=76,259,109 counts（不回退）；核心变异系数按各形状冻结目标核心掩膜内的平场均值归一；目标相关系数在 221×221 冻结采样窗上计算。三指标必须联合判读，绝不单看窗内能量占比——本批次 0 相位平场帧的窗内能量占比反而最高（十字形 0.003515、星形 0.002217），单看该指标会把未整形帧误判为最优。扣台基与零级盘的诊断表**不构成翻案**，冻结判定保持原样。

**数据质量门全部通过**：曝光 0.12 ms、峰值 2488 counts、饱和像素 0（窗口 2000–3600，满量程 4095）；光路探针可分辨（峰值比 0.719）；回位平场质心漂移 0.067 px（限 15 px）；两侧相位盘互异且采到的两帧可分辨（平均绝对差 1.10–1.11）。原始帧为 1944×2592、uint16、单帧约 10 MB，未裁剪、未 requantize。

## F-20261210-10 8 组采集的前后对照与曝光核对（离线，不打开设备）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_recalib_apply_20261210.md](../../../shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md)
- **设备任务启动脚本**：`scripts/slm/validate_forward_recalib_20261210.py`
- **关联排障条目**：T-shapetrials-03, T-shapetrials-02

.venv/Scripts/python.exe scripts/slm/validate_forward_recalib_20261210.py --device cpu
```

执行结果：`28 passed in 18.36s`，`PYTEST_EXIT=0`；`RUFF_EXIT=0`，`PYCOMPILE_EXIT=0`；验证脚本 `EXIT=0`。本机偶发的 `Windows fatal exception: code 0xc0000139` 只影响进程退出阶段，判定只看 pytest 汇总行。

## 六、产物清单

- `src/ao_shaping/algorithm/signal_processing/psf_kernel.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/exposure_normalization.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py`（修改）
- `src/ao_shaping/utils/wavefront/pupil_gate.py`（修改：能量账本字段与 BOM 清除）
- `scripts/slm/validate_forward_recalib_20261210.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_psf_kernel.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_pupil_gate_geometry.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_exposure_normalization.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_psf_forward_wiring.py`（新增）
- `data/debug/forward_recalib_apply_20261210/validation.json`（验证原始数值）
- 本报告：`report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md`

## F-20261210-09 定向测试（含曾因 BOM 失败的独立导入测试）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[forward_recalib_apply_20261210.md](../../../shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md)
- **设备任务启动脚本**：`scripts/slm/validate_forward_recalib_20261210.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-03

.venv/Scripts/python.exe -m pytest \
  tests/ao_shaping/algorithm/signal_processing/test_psf_kernel.py \
  tests/ao_shaping/algorithm/signal_processing/test_pupil_gate_geometry.py \
  tests/ao_shaping/algorithm/signal_processing/test_exposure_normalization.py \
  tests/ao_shaping/algorithm/signal_processing/test_psf_forward_wiring.py \
  tests/ao_shaping/algorithm/test_forward_core_single_import.py -q

## F-20261210-08 2.8 径向分区 2D 相关 + 配准平移搜索（最终判定）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-14, T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-26

数据：`scripts/slm/offline_annulus_registration_20261210.py`（EXIT=0）。

模型变化量（`pred − pred_zero`）与实测偏差（`frame − flat`）的 2D Pearson 按同心环分解（A08，6 形状平均）：

| 环 (px) | baseline 相关 | best_shift 相关 |
|---|---|---|
| 0–25 | **+0.813** | +0.813 |
| 25–50 | +0.517 | +0.517 |
| 50–75 | +0.446 | +0.446 |
| 75–100 | +0.279 | +0.279 |
| 100–150 | +0.117 | +0.117 |
| 150–200 | +0.073 | +0.073 |

每帧最佳配准平移全部为 **(0, 0)**（best_c 0.78–0.84），无平移改善。

**判读**：模型在整形核心（r < 100 px）复现良好，相关随能量密度平滑衰减；r > 100 px 已超出整形目标跨度（约 80–100 px），进入固定背景区，相关自然衰减到平场水平。**不存在需要修复的配准偏移**。

## F-20261210-07 2.6 跨形状角向残差相关性（存在共享分量）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-26, T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-14

数据：`scripts/slm/offline_cross_shape_angular_20261210.py`（EXIT=0）。

A08 幅度下六形状实测外环角向残差互相相关性约 0.49–0.52，且随幅度恒定（A01–A08 均 0.50–0.52）。提示外环角向结构含共享分量。

## F-20261210-06 2.5 旋转与径向尺度搜索（均排除）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-14, T-shapetrials-26

- **旋转搜索**：`scripts/slm/offline_rotation_search_20261210.py`（EXIT=0）。全角度扫描峰值仅 0.012，排除坐标旋转配准问题。
- **径向尺度搜索**：`scripts/slm/offline_radial_scale_20261210.py`（EXIT=0）。尺度 c∈[0.5, 2.0] 扫描峰值 0.066（square）/ 0.021（triangle），排除径向坐标映射漂移。

## F-20261210-05 2.4 角向残差分解（外围偏差几乎纯角向）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-14, T-shapetrials-26

数据：`scripts/slm/offline_radial_angular_decomp_20261210.py`（EXIT=0）。

实测外环偏差几乎纯角向（meas_ang ≈ 0.99）；模型对 cross/square/star/triangle 也预测出角向结构（pred_ang 0.82–0.96），但**角向残差相关性对每形状均近零**。

## F-20261210-04 2.3 径向剖面对照（径向能量分布预测正确）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-14, T-shapetrials-26

数据：`scripts/slm/offline_radial_profile_20261210.py`（EXIT=0），输出 `radial_profile.json`。

角向平均径向剖面，模型 vs 实测：bin_corr 0.76–0.96，峰位半径比 1.000。**模型径向能量分布预测正确**，峰值位置完全对齐。

## F-20261210-03 2.1 相位命令均在光瞳内（推翻光瞳门控主因）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-05, T-shapetrials-07, T-shapetrials-13, T-shapetrials-14, T-shapetrials-26

数据：`data/capture/multishape_20261210/stage3_manifest.json` + 各帧 `phase_path`。

stage3 全部 48 帧相位命令的有效区域质心精确 (1050.0, 712.5)，`outside_pupil`（R=262 px 光瞳盘外）占比 0–1.2%。光瞳仅占面板 9.36% 面积，但相位命令本身已写在光瞳盘内，门控只能裁掉极少量像素，**无法解释任何结构失配**。

## F-20261210-02 2. 证据

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：27
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)
- **设备任务启动脚本**：`scripts/slm/offline_annulus_registration_20261210.py`（正文推断）
- **关联排障条目**：T-shapetrials-13, T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-14, T-shapetrials-26

### 2.1 相位命令均在光瞳内（推翻光瞳门控主因）

数据：`data/capture/multishape_20261210/stage3_manifest.json` + 各帧 `phase_path`。

stage3 全部 48 帧相位命令的有效区域质心精确 (1050.0, 712.5)，`outside_pupil`（R=262 px 光瞳盘外）占比 0–1.2%。光瞳仅占面板 9.36% 面积，但相位命令本身已写在光瞳盘内，门控只能裁掉极少量像素，**无法解释任何结构失配**。

### 2.2 修复矩阵（主检查点，整窗 vs 外围）

数据：`data/debug/gate_psf_matrix_20261210/matrix.json`（脚本 `scripts/slm/offline_gate_psf_matrix_20261210.py`，EXIT=0）。

| 变体 | DEV 整窗 r | DEV 外围 r | HOLD 整窗 r | HOLD 外围 r |
|---|---|---|---|---|
| baseline | 0.863 | 0.113 | 0.852 | 0.107 |
| gate | 0.913 | 0.118 | 0.924 | 0.120 |
| psf | 0.817 | 0.133 | 0.817 | 0.143 |
| gate_psf | 0.773 | 0.145 | 0.758 | 0.161 |
| gate_psf_g07 | 0.781 | 0.147 | 0.776 | 0.171 |

- 平场参考在外围的相关约 0.09，各修复变体（0.11–0.17）几乎没有超出平场水平。
- 整窗相关（0.85–0.92）主要来自中心光束，不代表形状复现能力。
- 加门控+PSF 后整窗相关反而下降（0.863 → 0.773），说明该变体对整体结构匹配变差。

diag 基线在主检查点上的详细统计（`data/debug/forward_baseline_20261210/diag_main_ckpt_20261210.md`，脚本 `diag_forward_baseline_stage3_20261210.py --checkpoint data/slm_models/22030108/latest`，EXIT=0）：

| 指标 | 开发组中位 | holdout 中位 |
|---|---|---|
| model_vs_meas 整窗 | 0.863 | 0.852 |
| model_vs_meas 外围 r>100px | 0.113 | 0.107 |
| flat_vs_meas 整窗 | 0.980 | 0.988 |
| flat_vs_meas 外围 | 0.095 | 0.091 |
| peak_ratio | 0.671 | 0.756 |
| energy_out_frac | 0.744 | 0.744 |


…（正文截断，完整证据见来源报告）

## F-20261210-01 6.2 Stage-3 批（2026-12-10，6 形状 × 8 幅度档）

- **日期**：2026-12-10　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[forward_baseline_20261210.md](../../../shape_trials/forward_baseline_20261210/forward_baseline_20261210.md)
- **设备任务启动脚本**：`scripts/slm/eval_forward_prediction_baseline_20261210.py`
- **关联排障条目**：T-shapetrials-26, T-shapetrials-01

命令与退出码：

```powershell
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py `
  data/capture/multishape_20261210 --schema stage3 `
  --output data/debug/forward_baseline_20261210/stage3

## F-20261209-06 3.6 R=262 未复现

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[transfer_phase_b_candidates_20261209.md](../../../shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md)
- **设备任务启动脚本**：`scripts/slm/phase_b_adjudicate_20261209.py`
- **关联排障条目**：T-shapetrials-24, T-shapetrials-15, T-shapetrials-28

用户分析引用 R=262（2026-12-02 / 12-08 半平面边界扫描）。本轮对 R=240/250/262/270 的敏感性评估显示：**门控在本数据集上不裁剪任何像素，R 值对结果无影响**（全部恒等）。故 R=262 的具体数值在本数据上既未复现也未证伪，仅证明"该数值在本数据集上不可分辨"。

---

## F-20261209-05 2.2 裁定表（每项独立裁定，拒绝也给数字）

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：26
- **证据来源**：标题信号
- **来源报告**：[transfer_phase_b_candidates_20261209.md](../../../shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md)
- **设备任务启动脚本**：`scripts/slm/phase_b_adjudicate_20261209.py`
- **关联排障条目**：T-shapetrials-28, T-shapetrials-15, T-shapetrials-24

| 候选 | 内容 | refit corr | 部署 corr | 部署 l2 | 部署 cv | 方向正比 | 裁定 | 理由 |
|---|---|---|---|---|---|---|---|---|
| C0 | 基线 | 0.9652 | 0.9876 | 0.1548 | 0.0337 | 0.000 | 参考 | 基线 |
| C1 | sign=−1 | 0.9731 | 0.9878 | 0.1676 | 0.0741 | 1.000 | **拒绝（保留候选）** | 方向 42/42 翻正但中位 +0.4697<0.50；refit 全改善但部署前向 l2/cv 变差（口径冲突） |
| C2 | center_padded | 0.9702 | 0.9882 | 0.1520 | 0.0424 | 0.000 | 弱支持 | 部署改善但 Δl2≈0.003 属噪声量级 |
| C3 | C1+C2 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 弱支持 | 与 C2 几乎相同，不可分 |
| C4 | +PSF σ | 0.9668 | 0.9876 | 0.1551 | 0.0453 | 1.000 | **拒绝** | σ=3.624 拟合，refit 与部署均较 C3 降 |
| C4g0.5 | +gain 0.5 | 0.9703 | 0.9882 | 0.1521 | 0.0423 | 1.000 | 弱支持 | 与 C3 几乎相同 |
| C4g1.5 | +gain 1.5 | 0.9701 | 0.9882 | 0.1520 | 0.0426 | 1.000 | 弱支持 | 与 C3 几乎相同 |
| C4r1.05 | +reg 1.05 | 0.9756 | 0.9885 | 0.1513 | 0.0421 | 1.000 | 弱支持 | 数据最佳（0.9756）但属敏感性扫描点，非原理性修正 |
| C5 | +门控 R262 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | **离线不可裁定** | 与 C3 逐位相同（max|diff|=0），门控不裁剪 |
| C5-R240 | +门控 R240 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |
| C5-R250 | +门控 R250 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |
| C5-R270 | +门控 R270 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |

> "方向正比" = 候选在 42 对方向梯上相关为正的比例（翻转候选=翻正占比，非翻转候选=C0 值 0.0）。

## F-20261209-04 7. 结论与任务项

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_bench_capture_20261209.md](../../../shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_bench_capture_20261209.py`
- **关联排障条目**：T-shapetrials-31

**实测确认**：

- 44 帧证据级采集完成（4 参考 + 40 形状，含未见 cross），文件数 88，退出码 0，设备正常释放关闭。
- 数据质量门全部通过：曝光收敛、光路探针通过、相位互异、漂移 ≤0.31 px、无不可行度量。
- 相对 blaze 几何对照（`_3_transfer`，互异相位）EE_ROI 与核心 CV 差异 10 组全为正，覆盖未见 cross——说明命令相位被面板执行、能量按目标重分布，相对该几何对照目标框内占比与均匀性更高。
- 冻结全帧 E(0) 分母未回退，绝对判线仅作诊断参照，退出停止条件。

**尚未完成 / 不宣称**：

- 本轮 `_3_transfer` 是互异 blaze 几何对照（period 32 线性闪耀），**不是** transfer shaping 算法基线。blaze 把整束光打出目标框，框内 EE 天然更低，故相对差异为正只证明「面板在搬光、相位互异」，**不等同于成形质量优于 transfer shaping 算法基线**。
- 与真正 transfer shaping 基线（同目标、同曝光、由 transfer shaping 算法生成的成形相位）的成形质量对比尚未完成，**本报告不宣称「完成判据成立」**。
- 相对 0 相位：EE(self−zero) −0.0003～−0.0006（目标框内能量占比未提升）、CV(self−zero) +0.32～+1.54（仅表示按目标重分布/均匀化），**不宣称「浓度增益成立」**。

**任务项清单**：

| 项 | 状态 | 证据 |
|----|------|------|
| issue #265 绑定与采集计划 | 完成 | 计划文档头部 GitHub issue 行 |
| 44 帧采集（含 cross） | 完成 | manifest `plan_a.frame_count=40`、`frames` 88 项 |
| 冻结分母 + 相对判据（裁定 C） | 完成 | manifest `frozen_denominators`、`relative` 字段 |
| 互异 blaze transfer 对照 | 完成 | transfer 相位 sha256 `e216ce3fd1…` 与零相位互异 |
| 训练三元组完备性 | 完成 | npz 掩膜 + 相位盘 + 全帧 npy + camera_xy |
| 溯源登记与校验 | 见提交前校验 | `scripts/_common/provenance.py` 条目 |

**仅作诊断、不作为结论**：绝对 EE_ROI 量级、双相位 Pearson 高相关、扣台基/扣零级口径。

**未验证 / 后续**：离线模型训练性能不在本报告结论内，须独立实验。

## F-20261209-03 3.4 ④ settle 超时 — 有数据支撑（中），量化后不足以解释主失配

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[ee_mismatch_attribution_20261209.md](../../../shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md)
- **设备任务启动脚本**：`scripts/slm/attrib_ee_mismatch_20261204.py`（正文推断）
- **关联排障条目**：T-shapetrials-46, T-shapetrials-04, T-shapetrials-15

| 采集 | 日志 | 探测数 / 用时 | 探测峰值 → 保存帧峰值 |
|---|---|---|---|
| run1 before | `20:13:28.262` | 4 / 7.20 s | 2042 → 2091（+2.4%） |
| run1 shaped | `20:17:27.831` | 8 / 8.21 s | 1175 → 1131（−3.7%） |
| run2 before | `23:06:11.401` | 7 / 7.63 s | 2190 → 2269（+3.6%） |
| run2 shaped | `23:06:20.618` | 7 / 7.33 s | 1132 → 1247（**+10.1%**） |

判据未变：`settle_time_s(frac=0.10, run=3)`、`n_stable=3`、`min_wait_s=0.3`，runbook 默认 `--settle-s 0.5 --stable-tol 0.02 --max-wait-s 6.0`；四次都在 `max_wait_s` 之后仍判未稳（循环按探测计，7–8 次探测把用时推到 7–8 s）。**事实更正**：`retest_20261203.md` §5.1 写「上一轮无此告警」，但 `shape_shortloop_20261203.err.log` 里 run1 两次都是 `settled=False (timeout)`；实际是 **4/4** 超时。

注：保存帧是 `n_frames=4` 的平均、探测峰值是单帧，两者定义不同，上表比值只作漂移量级，不是严格的同一统计量。

结论：超时使单帧绝对量有最高 ~10% 的漂移误差（run2 shaped），因此 (a) 单帧绝对 EE 的精度只能到 ~10%；(b) 「run2 比 run1 略差 0.8 个百分点」在噪声之内；(c) 但它**不能**解释 1.13 vs 0.60 的方向反转，也不能解释两轮一致的 0.60 保留率——这是共模、且逐帧独立。**不放宽判据**；复测应提高 `--max-wait-s` / 降低 `--stable-tol`（§5）。

## F-20261209-02 3. 失败归因与瓶颈分析

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[forward_model_synthesis_20261209.md](../../../shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_s2a_pupil_knee_20261209.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-04, T-shapetrials-10

按「模型本身 / 观测噪声 / 不可控外因」三类拆分，结论是**判负由模型响应偏差主导**。

### 3.1 模型本身的响应偏差（主导）

1. **β 超响应**：run8 现场 r3 E1 低幅 β 点估计 2.09–2.64（95% CI 整体越界），约为设计预测幅度的 2.1–2.6 倍（`.../run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.md` §3）。run3/run4 则是 β 反向越下界（E1 序列 0.930→0.419→0.239 与 1.146→0.527→0.287）（`.../forward_model_review_20261201/forward_model_review_20261201.md` §4 F04/P0）。两批方向相反，说明模型对幅值的响应标度在台架上系统性失配。
2. **E2/E3 方向余弦不足**：run3 E2 cosine 0.751–0.830（多数不足）、E3 0.418–0.647；run4 E2 0.705–0.763、E3 0.342–0.557；run8 r3 E2 逐块对模板 0.618–0.739、E3 0.071–0.255（同上两源）。这是方向编码/基与实测远场不匹配，属模型侧。
3. **绝对指标数量级偏差**：PILOT 上模型 CV 0.10–0.15 对实测 0.58–1.24、EE_ROI 0.099–0.124 对 0.261–0.320（第 2.5 节表）；`target_pearson` 排序一致性 9/28 低于随机（`.../closed_loop_algorithm_offline_20261208T113203Z/` §2 第 4 项）。
4. **可辨识性上限不随探针设计改变**：peak/leakage 0.69–0.88（<2.0 地板）、交叉响应条件数 17425（`.../physical_refine/forward_model_transfer_20261107.md`）。
5. **极性/台基失配**：U/C 全帧相关 +1(0.851)→−1(0.637) 的自洽性矛盾（`.../forward_model_polarity_20261107/`）；模型台基能量占比 0.899→0.943（幅度门控实验，`.../amplitude_gate_recalib_20261208/`）。

### 3.2 观测噪声（加帧可解的下限）


…（正文截断，完整证据见来源报告）

## F-20261209-01 1.3 当前阻塞与失败定位

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[forward_model_synthesis_20261209.md](../../../shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_s2a_pupil_knee_20261209.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-04, T-shapetrials-10

- **方向门禁从未放行**：run1 至 run8 每一轮 `gradient_usable=false` / `gradient_usable_directions=[]`；最近一轮（run8 现场 r3）唯一通过的是 E1 低幅方向的部分指标，E2/E3 仍因 cosine <0.8 判负（`.../run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.md` §3–§4）。同日 E1/E2/E3 复验（约 38.8 min、264 探针）待设备恢复后执行。
- **判负由模型响应偏差主导**：β 越界（run8 E1 β 2.09–2.64，约为设计预测的 2.1–2.6 倍）与 E2/E3 cosine 不足，属模型对幅值与方向的响应偏差，非曝光或观测（详见第 3 节）。模型侧三项修正（β 超响应、E2/E3 方向编码、模板失配）已在车道 B 落地（commit 269d3d2d，分支 `lane-forward-recalib-20261210`），待机上复验确认。
- **光瞳半径仍未裁定**：s2b3 遮挡扫描下降沿未收敛（`FALLING_EDGE_UNCONVERGED`，R99 中位 166 px、分歧 921 px），s2b2 已停止；历史 R=262 @ (1050,712.5) 被推翻为受照边界，仅作离焦拟合参数。决策文件 `mode: panel`、`radius_status: unresolved`，即暂不裁切、不施加光瞳门控（`data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`）。
- **上机采集物理阻塞**：SLM #1 `SLM_Ctrl_Open` 返回 −10002（USB 设备未找到），全量 PNP 枚举仅 7 个 USB 设备、零 Santec/SLM/FTDI，串口枚举为空，属物理层故障，须操作员复位（断电重上电→换 USB 口→等枚举→只读面板状态验证指纹），代理不得自行重试 open（硬件纪律）。
- **训练数据不足以训 target→phase**：唯一带目标掩膜的真实数据只有 8 组 pilot 采集；run8 的 86 样本只有相位+窗口帧、无目标（`.../target_phase_readiness_20261208/`）。Stage3 多形状采集（48 帧，6 形状 × 8 幅值，留出 star/cross/annular）已完成，为闭环可微优化提供新数据（`data/capture/multishape_20261210/`）。
- **前向原点改动待提交**：原点对齐改动（`FrozenDefocusForward` 支持 `reference_frame`/`align_reference_frame`）离线验证通过（py_compile exit 0、173 passed、pilot n=6 Pearson −0.0249→0.4813），尚未提交。

## F-20261208-10 指定证据目录：

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_trigger_causality_20261208.md](../../../shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md)
- **设备任务启动脚本**：`scripts/slm/daheng_trigger_causality_20261208.py`
- **关联排障条目**：T-shapetrials-13, T-shapetrials-14

.\.venv\Scripts\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py --out <dir>
```

- 退出码：`0` 全流程干净完成；`2` 触发停止条件（已尽力恢复，需人判）；`1` 运行错误。
- 门禁（本次通过）：`py_compile` 0、`ruff check`（含 RUF100）0、无 BOM、`--help` 0。

## 9. 与同段另一支探针的关系（交叉引用）

本节引用另一支探针 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py` 的读数（来源 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`，**非本实验观测**）：

- **健康基线（无写通道）**：`probes.P3_nowrite.idx0` 在 A 全幅 2592×1944（payload 5,038,848 B）5 s 无写取帧，`counters_after_stream_off.StreamDeliveredFrameCount=18`、`StreamIncompleteFrameCount=0`、`StreamLostFrameCount=0`，逐帧读回 `frames` 全为 `SUCCESS`（20 次读，未逐帧判读）。该基线说明**连续模式取流本身健康**，与本次 A/C 的 243 帧一致（本次为 1296×972 更快）。
- **写通道（P3/P4）覆盖范围**：`probes.P3P4.idx0_full.config` 写入了 Width/Height、`buffer_number_set=2`、`StreamBufferHandlingMode=NewestOnly(3)`、`TriggerMode=Off`（回读 `[0,'Off']`）。因此该探针覆盖的是「**缓冲数=2 + NewestOnly**」组合，**不覆盖** H3 的「1 缓冲 + NewestOnly」。
- **本实验的独立贡献**：只改动触发三件套与窗口，**不动缓冲数/HandlingMode**（S0 快照 `StreamAnnouncedBufferCount=0`、`StreamBufferHandlingMode=OldestFirst(1)`，全程未写），因此本实验**不能**覆盖 H3 的「1 缓冲 + NewestOnly」，H3 仍无现场覆盖。

## 10. 测量口径发现（stream_on 归零）

第一次运行（`daheng_trigger_causality_20261208T141800Z`）的 `judgement.json` 用跨阶段差分判定，得出 B `delivered=-243`、D `delivered=-242`，误判为「无法结论」。现场核对 `counts_*.json` 发现：

- A：`before_stream_on` 全 0 → `after_stream_off` delivered=243（首次取流，无前置遗留）；
```

## F-20261208-09 摘要

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_probe_p0p4_20261208.md](../../../shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md)
- **设备任务启动脚本**：`scripts/slm/daheng_probe_p0p4_20261208.py`
- **关联排障条目**：T-shapetrials-08, T-shapetrials-33

本车道按冻结报告 `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md` §5 的 P0–P4 规格，对 2026-12-04 09:45:29.782 → 09:45:35.064（+08:00）「连续模式等一帧 5 s 超时」事件做**只读**上机取证。证据目录 `data/debug/daheng_probe_20261208T134354Z/`，探针脚本 `scripts/slm/daheng_probe_p0p4_20261208.py`。

结论：P0/P1/P2/P3 在只读边界内完成；P3 现场流健康（5 s 内 delivered Δ106、incomplete Δ0、106 帧 SUCCESS），H2/H3 的现场前提均不成立；H1 的事件窗口（1296×972/320×240）由跨车道 P0–P7 探针的配置通道实测、本车道未跑（见 §8）；P4 触发冻结停止条件——相机 A 当前 ROI 为 2592×1944（传感器上限），与 1296×972 / 320×240 两个冻结窗口都不一致，两支都需写 Width/Height，本车道停手报 needs-decision，未写任何 CCD 配置寄存器。设备已干净释放。

**取到 SUCCESS 帧不得据此否定 12-04 事件**：09:45 无逐帧 status、无触发寄存器与缓冲数回读，当前健康不能反推历史现场。

## F-20261208-08 大恒首帧 5 s 超时：只读上机探针 P0–P4（2026-12-08）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[daheng_probe_p0p4_20261208.md](../../../shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md)
- **设备任务启动脚本**：`scripts/slm/daheng_probe_p0p4_20261208.py`
- **关联排障条目**：T-shapetrials-33, T-shapetrials-08

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/daheng_probe_p0p4_20261208.py`](../../../scripts/slm/daheng_probe_p0p4_20261208.py)
> **复现命令**: `python scripts/slm/daheng_probe_p0p4_20261208.py`
> **运行环境**: 硬件：占用 CCD 相机 A（SN 哈希 915a2a0e）只读 CONTROL 通道；不开 SLM、不开激光、不写任何 GenICam 特征
> **说明**: 大恒首帧 5 s 超时事件的 P0–P4 只读上机探针（冻结规格见 report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/ §5）。P0 通过（bench.lock 不存在、按 SN 唯一取得设备锁）；P1 两台相机在线且身份与期望一致（A 915a2a0e / B d52cbca7），无第三台；P2 只读快照 TriggerMode=0(Off)、TriggerSource=Software、StreamBufferHandlingMode=OldestFirst、ROI 2592×1944、payload 5,038,848 B；P3 5 s 会话级计数器口径 delivered Δ106 / incomplete Δ0 / lost Δ0，逐帧 107 次取帧得 SUCCESS 106、INCOMPLETE 0、TIMEOUT 1（末次 5 s 截止边界）；P4 触发冻结停止条件——当前 ROI 与 1296×972 / 320×240 均不一致，两支都需写 Width/Height，按规格停手，未写任何 CCD 寄存器。同段另有一支 P0–P7 探针（scripts/ccd/daheng_first_frame_timeout_probe_20261208.py）跑完了事件窗口，但其 P3/P4 走的是写通道（写 Width/Height、buffer_number=2、NewestOnly、TriggerMode=0），不是只读对照，不能算作只读阻塞已被绕过；该通道 buffer=2 也使 H3（buffer=1）未被覆盖。本报告独立价值是 A 在 2592×1944 全幅（payload 大于 B）且未写任何特征时取到 106/106 SUCCESS。结论：H2/H3 的只读现场前提不成立，H1 在 A 全幅下亦不成立；事件窗口 1296×972 的写入验证属随后按授权单独执行的触发态因果实验，不在本报告范围。09:45 现场缺逐帧 status、触发寄存器与缓冲数回读，12-04 事件仍「无法判别」，不得据当前健康反推历史。报告页面：http://127.0.0.1:3425/a/hsanb6blqb566am7viy6ee6b5y/（页面随报告更新）设备干净释放：device_closed、lock_released、两处 bench.lock 均不存在。
<!-- provenance:end -->

## 事后核对（lead，2026-12-08）


…（正文截断，完整证据见来源报告）

## F-20261208-07 执行结果（P0–P7 执行状态表）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-39, T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-13

探针脚本：`scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`；结构化读数：`data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`。命令：`.\.venv\Scripts\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`（退出码 0）、`.\.venv\Scripts\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py --verdicts-only`（退出码 0，不占相机复算判读）。

| 探针 | 状态 | 结果摘要 |
|---|---|---|
| P0 前置 | 通过 | `bench.lock` / `data/device_lock.json` 不存在，无残留相机进程；两机按 SN 唯一枚举 |
| P1 身份 | 通过 | 两机均在线：`raw_index=0` A `915a2a0e`（169.254.32.101，Realtek USB GbE #2）、`raw_index=1` B `d52cbca7`（169.254.220.100，Realtek PCIe GbE） |
| P2 写前快照 | 通过 | 两机 `TriggerMode=Off`、`TriggerSource=Software(0)`、自动曝光/增益 Off、Mono8、`StreamAnnouncedBufferCount=0`、`StreamBufferHandlingMode=(1,OldestFirst)` |
| P3 无写通道 | 通过 | A 全幅 20/20 SUCCESS（首帧 0.078 s，delivered 18 / incomplete 0 / packets 61,992）；B 1296×972 20/20 SUCCESS（首帧 0.033 s，delivered 21 / incomplete 0 / packets 18,123） |
| P3/P4 配置通道 | 通过 | A 事件窗口 1296×972 与 320×240 各 20/20 SUCCESS（全幅 delivered 20 / incomplete 0 / packets 17,260）；B 全幅与小窗均 20/20 SUCCESS（小窗计数器增量 0 为刷新读点假象） |
| P5 相机 B 对照 | 通过（数据条件满足） | B 事件窗口 20/20 SUCCESS；两机同时在线，双机对照已成立 |
| P6 触发态因果 | 未执行 | P2 读到 `TriggerMode=Off`，写 Off 无因果对照意义 |
| P7 收尾 | 通过 | `P7_all_closed: true`，两机多次 open/close 串行执行，均正常关闭、无并发占用 |

**H1–H5 判读**：双作用域判读表与理由见 §4.1（权威位置），此处不重复。

---

## F-20261208-06 避免误判的三条硬约束

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-13, T-shapetrials-39

1. 不用 12-04 03:14/03:16 的台账替代 09:45 的现场读数；它们只作先验。
2. 不把 `__take_one_shot` 静默跳过非 SUCCESS 帧这一代码事实，当成「09:45 发生过 INCOMPLETE」的证据。
3. 不用 12-07 相机 B 的成功采集，证明 12-04 相机 A 的状态；两台相机哈希不同。

## F-20261208-05 P0 前置（失败即停）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-13, T-shapetrials-39

- 检查 `bench.lock` 不存在；确认无其他车道占用相机。
- 只按 SN 定位设备；禁止用 IP 或 `cam_id` 选设备。
- 用**原始 gxipy SDK 探针**，不要调用当前驱动的 `initialize()`：当前驱动会在 open 时写 `TriggerMode=False` 和缓冲数 2，会抹掉待判别的现场状态。
- 停止条件：设备忙 / SN 枚举不唯一 / 无法只读打开 → **立即停**并报告。

## F-20261208-04 2. 证据清单

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-13, T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-39

| 编号 | 证据 | 路径 / 来源 | 关键事实 |
|---|---|---|---|
| E1 | 唯一完整超时 traceback | `report/shape_trials/direction_amplitude_abba_20261201/run8_probe.log` | 09:45:28.569 `Open cam FJB24112219 success. width=1296, height=972`；09:45:29.782 `[阶段一]`；09:45:34.856 下一条日志（相隔 **5.074 s**）；09:45:35.064 异常。`Traceback`：`probe_optical_path_validity.py:2023 → :1310 → :1693 → :403 → :346 → driver.py:900 get_numpy_image → driver.py:881 __take_one_shot`。异常文本：`Daheng 连续模式下等待一帧超时 (5 s): 连续模式无帧到达 …` |
| E2 | 外层链日志 | `report/shape_trials/direction_amplitude_abba_20261201/run8_chain_console.log` | 2026-12-04 09:45:06+08 启动；09:45:27.356 `Creating camera type=daheng cam_id=0`；暗场前置条件写的是**原相机** SN `FJB24112232`，但实际打开的是 `cam_id=0`，二者不一致。 |
| E3 | 触发串缺失 | E1 全文扫描 | `TriggerMode` / `Trigger` / `set_trigger_mode` 命中数均为 **0**。⚠ 这**不能**反推设备侧 `TriggerMode=Off`：事件版本 `initialize()` 根本不写该特征。 |
| E4 | 事件版本代码 | `git show a60e61a9:src/ao_shaping/drivers/ccd/daheng/driver.py` | 提交 `a60e61a9`（2026-12-04 09:41:47+08，距事件 4 分钟）。该版本 L435–438 只设 `StreamBufferHandlingMode=NewestOnly`；**没有** `set_acquisition_buffer_number`；**没有** `self.set_trigger_mode(False)` 调用；L194 注释仍写「设备重新打开后不继承上一次的触发状态」。`__take_one_shot` 连续分支在 L877–890，5 s deadline。 |

…（正文截断，完整证据见来源报告）

## F-20261208-03 1. 摘要

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-08, T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-13, T-shapetrials-39

仓库里唯一带完整 traceback 的超时现场是 2026-12-04 的 `run8_probe.log`。日志显示：探针在 09:45:28.569 打开了一台大恒相机，窗口 1296×972、位深 12 bit；09:45:29.782 打印「阶段一 曝光阶梯」；下一条日志直到 09:45:34.856 才出现，**间隔 5.074 s**，恰为当时驱动里 `CONTINUOUS_FRAME_TIMEOUT_S = 5.0` 的有界等待；异常于 09:45:35.064 被记录。traceback 终点落在 `driver.py:881 __take_one_shot` 的**连续模式分支**（非触发分支）。

log 中被打开相机的 SN 哈希前缀为 `915a2a0e`，与 12-03/12-04 台账中 **169.254.32.101 的相机 A** 一致；而 12-07 成功采集批次的目标相机哈希为 `d52cbca7`，**不是同一台**。因此 12-07 的 1096 帧数据不能作为 12-04 事件的现场证据；它只能用于反证「12-07 采集期间发生过同类 5 s 超时」这一前提。

历史解释「软件触发丢帧 → 帧被判 INCOMPLETE」**不能作为既成结论**：事件版本的 `__take_one_shot` 对非 SUCCESS 帧静默跳过、不计数、不打日志，日志里也没有任何 `TriggerMode` / `StreamIncompleteFrameCount` 记录。离线证据只能证明「5 s 内没有 SUCCESS 帧返回」，不能证明这些帧是 INCOMPLETE、还是根本没到达。

结论：**离线证据不足以唯一定位根因**。最强候选是「误选相机 A + 全幅 1296×972 大 payload 下链路产生 INCOMPLETE 帧」与「设备 `TriggerMode` 持久为 On 导致连续模式零帧到达」；二者必须靠上机只读计数器与触发寄存器回读判别。

---

## F-20261208-02 0. 阅读指引

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-13, T-shapetrials-39

**目的**：判断 2026-12-04 09:45 连续模式首帧 5 s 超时的根因，并对 H1–H5 逐条给出「证实 / 排除 / 仍无法判别」。

**背景**：仓库里只有 `run8_probe.log` 这一份带完整 traceback 的现场（`driver.py:881` 连续分支，`CONTINUOUS_FRAME_TIMEOUT_S=5.0`）。被打开的相机 SN 哈希为 `915a2a0e`（相机 A）。事件版本 `a60e61a9` 的驱动没有触发复位，也没有设置缓冲数。

**问题**：09:45 没有逐帧 status、计数器、`TriggerMode` 或缓冲数回读，所以离线证据无法区分「帧到达但 INCOMPLETE」（H1/H4）、「零帧到达」（H2/H5）和「缓冲配置取不到」（H3）。

**思路**：先离线整理证据 E1–E14（§2），再建候选表（§3）。上机只用只读探针 P0–P7（§5）：按 SN 判身份，在任何写操作之前快照寄存器，用无写通道读 5 s 计数器增量，并以相机 B 作对照。判读分两个作用域：「12-04 事件现场」和「当前在线相机」。

**结论**：根因仍未唯一定位。离线最强候选为 H1，其次 H2（§4）。2026-12-08 两机均在线执行探针：两机均为 `TriggerMode=Off`、20/20 SUCCESS、incomplete 增量 0。按 §5 P3 硬约束，取到 SUCCESS 帧说明现场是瞬态，不得据此否定 12-04 事件。判读如下：

| 猜想 | 对 12-04 事件现场 | 当前在线相机实测观察 |
|---|---|---|
| H1 误选相机 A 全幅 INCOMPLETE | 仍无法判别 | 排除 |
| H2 `TriggerMode` 持久 On 零帧 | 仍无法判别 | 排除 |
| H3 缓冲数 1 + NewestOnly | 仍无法判别 | 排除 |
| H4 INCOMPLETE 静默跳过 | 仍无法判别 | 排除 |
| H5 链路或流未开零帧 | 仍无法判别 | 排除 |

逐项依据见 §4.1 与 §5「执行结果」。

---

## F-20261208-01 大恒相机连续模式首帧 5 s 超时：离线取证与根因候选报告

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)
- **设备任务启动脚本**：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- **关联排障条目**：T-shapetrials-03, T-shapetrials-02, T-shapetrials-07, T-shapetrials-08, T-shapetrials-13, T-shapetrials-39

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`](../../../scripts/slm/daheng_first_frame_timeout_evidence_20261208.py)
> **复现命令**: `python scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
> **运行环境**: 离线，不占 SLM / CCD / 激光；只读既有日志与 data/ 下采集记录
> **说明**: 大恒相机连续模式首帧 5 s 超时离线取证与根因候选。事件时刻 2026-12-04 09:45:29.782 → 09:45:35.064 (+08:00)，证据为 run8_probe.log 里全仓库唯一一份完整 traceback（driver.py:881 连续模式分支、CONTINUOUS_FRAME_TIMEOUT_S=5.0）。结论：离线证据不足以唯一定位根因；H1 最强未证实（日志中打开的相机 SN 哈希 915a2a0e 与 12-07 目标 d52cbca7 不同，1296×972 全幅 payload 下 10/10 INCOMPLETE），H2 强候选（设备 TriggerMode 持久 On 时连续模式零帧到达，事件版本驱动无触发复位）。明确拒绝把「软件触发 INCOMPLETE 丢帧」当既成结论；12-07 批次的 9 个 timeout 是 SLM settle 门等待（77 settled/9 timeout、max_wait_s=15.0），与相机无关。附 P0–P7 上机只读探针规格，2026-12-08 已在两机均在线条件下执行完成（详见 §5 执行结果）；对 12-04 事件现场（相机 A）H1–H5 均判『仍无法判别』，当前在线相机实测观察均『排除』，判读受「取到 SUCCESS 帧不得否定 12-04 事件」约束。报告开头新增 §0 阅读指引（目的→背景→问题→思路→结论），双作用域判读表权威位置为 §4.1。报告页面: http://127.0.0.1:3425/a/kjihbnu2vo6oc6lw2g42t3gymi/
<!-- provenance:end -->

- **报告目录**：`report/shape_trials/` 下本报告所在目录（离线取证产物：本报告 + `evidence.json` + 渲染页面）
- **分析日期**：2026-12-08（UTC）
- **事件时刻**：2026-12-04 09:45:29.782 → 09:45:35.064（+08:00）
- **范围**：**仅离线取证**。未打开相机、SLM 或激光；未修改任何历史报告、预注册阈值或原始数据；未提交代码。

…（正文截断，完整证据见来源报告）

## F-20261204-10 8 lead 后续只读门禁复检（2026-12-15）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/readds_investigation_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/panel_double_read_gate_20261204.py`（正文推断）
- **关联排障条目**：T-shapetrials-18, T-shapetrials-03

- 在确认模式感知门禁脚本 `scripts/slm/panel_double_read_gate_20261204.py` 仅含 `Open`/`Read*`/`Close`（源码中无任何 `Write*` 调用）、且冻结寻址指纹与 2026-12-15 两次 dump 逐位一致后，执行只读复检：

```powershell
.venv\Scripts\python.exe scripts/slm/panel_double_read_gate_20261204.py --out data/capture/panel_gate_readonly_recheck_20261215 --execute
```

- 结果：`GATE_EXIT=2`，`panel_gate.json` 记 `passed=false`、`detail=device unavailable`、`slm_open_status=-10002`、`slm_released=false`、`bench_lock.released=true`。无读取项产生，`ReadDS` 本次未被执行；台面锁已释放，`bench.lock` 不存在。
- 与早先只读 dump 的 `SLM_Ctrl_Open(1)->0` 对比：两次检查经同一 `panel_state_dump_20261128.py::load_sdk` 加载同一绑定，故差异不是 SDK 路径造成的；当前结论为**设备不可达**，需检查 SLM #1 控制器电源/USB 后再做只读状态检查。未重试、未写 SDK、未占用相机/激光。

## F-20261204-09 4. 未解释残差（明确声明）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[attribution_20261204.md](../../../shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md)
- **设备任务启动脚本**：`scripts/slm/attrib_ee_mismatch_20261204.py`
- **关联排障条目**：T-shapetrials-04, T-shapetrials-46

以下四项**本轮不能归因**，不并入上面的分解：

1. **同轮 ΔEE 的绝对差距**：模型在 688 px 预测窗口能量保留 79%（0.4/0.6）/ 86%（0.2/0.8），实验去背景只保留 65% / 65%。实验多损失 **14–21 个百分点**。候选原因是实验系统静态像差未进模型、软边裙边被 ROI 截断、settle 超时帧未达稳态；三者都无法用现有离线数据分离。
2. **曝光链路非线性**：标称曝光比 1.6×，实测信号级只 1.086×/1.104×。中间经过相机曝光设置/增益/位深链路，具体环节未定位（不影响 §3.3 的结论——那里用实测增益，不用标称值）。
3. **超时帧的真实相位状态**：没有 settle 过程的中间帧，无法重建 4 帧中每次采集时的实际 LCOS 响应。
4. **物理预测模型绝对偏高的构成**：3.0–3.7× 的总体偏高无法拆项。

## F-20261204-08 3.4 沉降超时：共模，不能解释符号

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：16
- **证据来源**：标题信号
- **来源报告**：[attribution_20261204.md](../../../shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md)
- **设备任务启动脚本**：`scripts/slm/attrib_ee_mismatch_20261204.py`
- **关联排障条目**：T-shapetrials-46, T-shapetrials-04

日志（UTF-16 带 BOM，脚本按 BOM 解码）里 `settle criterion not met ... settled=False (timeout)` 共 **4 处**：

| 轮次 | 帧 | 时长 / 探测数 / 峰值 / FWHM |
|---|---|---|
| run1 | before | 7.20 s / 4 probes / peak 2042 / 15.8 px |
| run1 | shaped | 8.21 s / 8 probes / peak 1175 / 16.4 px |
| run2 | before | 7.63 s / 7 probes / peak 2190 / 15.8 px |
| run2 | shaped | 7.33 s / 7 probes / peak 1132 / 16.2 px |

两轮 before 与 shaped **都**超时，属共模：它降低单帧指标可信度，但不会单独把 ΔEE 的符号翻过来。帧内是否仍在弛豫无法离线重建（没有 settle 过程中的中间帧），因此本报告把它记为未消除的精度项，而不是归因项。判据本身（`--settle-s 0.5 --max-wait-s 6.0`、`n_stable=3`）未作任何放宽。

## F-20261204-07 6 局限与未做事项

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-18, T-shapetrials-33

- **`identity.display_info` 仍未解析**：三份 dump 的 `failed_reads` 均含 `identity.display_info`（`ValueError: display number not resolved`）。它是既有的**非核心容忍项**（不构成 `core.ok=false`，`overall_status` 仍为 `ok`），疑为 USB 口 / 显示拓扑副作用；本报告未扩大、未收紧该容忍。
- **本轮（诊断阶段）未修改任何判据**：未改 `scripts/slm/panel_double_read_gate_20261204.py`、未改任何阈值/指纹比对/身份核心/寻址完整性/就绪判定、未改 run7/E1 的 β/cosine/SNR/drift 判据；未重跑 P0 门禁；未采集。（判据修订在用户裁决后落地，见 §7。）
- **判据修订已裁决并落地**：按用户 2026-12-05 裁决引入模式感知（ReadDS 在 `video_mode=0` 且 `current_grayscale` 可读时不具诊断力），判据修订、自检单测与门禁重跑结果见 §7。
- **13:50Z 尝试不作数**：因 USB 口更换期间启动、挂死在 SDK 中被终止，非 P0 结果（见 §1）。
- **共享工作树**：所有产物与代码改动暂未提交（仓库根存在大量非本次工作的未提交改动）；未执行 `git add -A` / `git checkout -- .`。

## F-20261204-06 4.5 唤醒后验证 dump（`20261204T145139Z`，空等 210 s 后）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-18, T-shapetrials-33

**完整命令**（先 `Start-Sleep 210`；空窗 `GAP_START_UTC=2026-12-04T14:55:32Z → GAP_END_UTC=2026-12-04T14:59:02Z`）：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_raw_after_wakeup_20261204T145139Z
```

**退出码**：`DUMP_EXIT=0`（此前同类 dump 为 `1`）。

**关键输出片段**：

```text
[panel-dump] slm_number=1 bench_lock=acquired wait_until_idle=120.0
[panel-dump] SLM_Ctrl_Open(1) -> 0
[panel-dump] SLM_Ctrl_Close -> 0; slm_released=True
[panel-dump] residual_processes=0
[panel-dump] 产物: data\debug\panel_raw_after_wakeup_20261204T145139Z\20261204T145914Z
```

**关键 JSON 字段**（`.../20261204T145914Z/panel_state_dump.json`）：`overall_status=ok`、`core.ok=true`、`video_mode ok/0/0`、`current_grayscale ok/0/0`、`displayed_memory_number ok/0/3`、`addressing_fingerprint=c1a9af41…7152`、`addressing_fingerprint_fields` 逐字段与基线相同、`failed_reads=[identity.display_info]`（仅已知容忍项）、`release={bench_lock:"released", read_only:true, slm_open_status:0, ready_polls:1, slm_close_status:0, slm_released:true, residual_processes:{count:0}, elapsed_s:15.993}`。

**设备释放证据**：`slm_open_status=0`、`slm_close_status=0`、`slm_released=true`、`bench_lock="released"`、`residual_processes.count=0`；仅 SLM #1；CCD/激光未接触。

## F-20261204-05 4.4 唤醒写（最小写，切回 memory 模式）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-18, T-shapetrials-33

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/restore_memory_mode_20261204.py --out data/debug/slm_wakeup_20261204 --settle-s 210
```

**退出码**：`PROBE_EXIT=0`。

**写入参数**：

| 项 | 值 |
|----|----|
| 脚本（一次性唤醒探针，门禁通过） | `scripts/slm/restore_memory_mode_20261204.py`（ruff `All checks passed!`、首 3 字节 `35 33 47`（`#!`，无 BOM）、AST 解析 OK） |
| 写 API | `Santec.display_data`（内部 `WriteMI`+`WriteDS`） |
| 灰度数组 | `np.full((1200,1920), 0, dtype=np.uint16)`，`flat_shape=[1200,1920]`，`flat_dtype="uint16"` |
| 目标内存槽 | `memory_number=None`（自动轮换），实际 `displayed_slot=3` |
| 构造参数 | `Santec(slm_number=1, wavelength=1064, video_mode=0)`（memory 模式；**严禁**走 `set_grayscale`/`create_phase_from_array` 路径） |

**关键输出片段**：

```text
[restore-memory-mode] opening SLM #1 (memory mode)...
...成功打开SLM #1
...SLM #1 driveboardID: 22030108
[restore-memory-mode] drive board entry ok
[restore-memory-mode] writing flat gray 0 (1200, 1920) uint16 via display_data
[restore-memory-mode] displayed slot=3; reading back ReadDS
[restore-memory-mode] readds_after=3 error=None
[restore-memory-mode] SLM #1 closed
```


…（正文截断，完整证据见来源报告）

## F-20261204-04 4.3 重启后只读 dump（`20261204T142000Z`，唤醒前基线）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-33, T-shapetrials-11, T-shapetrials-18

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_raw_after_restart_20261204T142000Z
```

**退出码**：`DUMP_EXIT=1`（仅两处核心读失败，见下）。

**关键输出片段**：

```text
[panel-dump] SLM_Ctrl_Open(1) -> 0
[panel-dump] SLM_Ctrl_Close -> 0; slm_released=True
[panel-dump] residual_processes=0
```

**关键 JSON 字段**（`.../20261204T142001Z/panel_state_dump.json`）：`video_mode ok/0/0`、`current_grayscale ok/0/0`、`displayed_memory_number ok=false/status=1/value=null`、`addressing_fingerprint=c1a9af41…7152`（逐位等于基线）、`addressing_fingerprint_fields` 逐字段与基线相同、`overall_status=error`、`failed_reads=[identity.display_info, state.displayed_memory_number]`、`core={ok:false, identity_core_read:[product_name,version,product_serial_drive,product_serial_option], state_core_read:{video_mode:true,current_grayscale:true,displayed_memory_number:false}, addressing_complete:true}`、`release={bench_lock:"released", read_only:true, slm_open_status:0, ready_polls:1, slm_close_status:0, slm_released:true, residual_processes:{count:0}, elapsed_s:15.945}`。

## F-20261204-03 4.2 门禁第 2 次（产物 `20261204T134224Z`，断电重启后）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-18, T-shapetrials-11, T-shapetrials-33

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_double_read_gate_20261204.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_double_read_gate_20261204/20261204T134224Z
```

**退出码**：`GATE_EXIT=1`。

**关键输出片段**（`panel_gate.json`）：与 §4.1 同型；`generated_at_utc="2026-12-04T13:42:48.533155+00:00"`，`readout_1.elapsed_s=8.479`、`readout_2.elapsed_s=8.425`，`failed_reads` 均为 `[identity.display_info, state.displayed_memory_number]`，`passed=false`、`detail="readout 1 not ok"`、`exit_code=1`；`release.slm_open_status=0`、`slm_close_status=0`、`slm_released=true`、`ready_polls=1`、`bench_lock.released=true`。CCD/激光未接触。

> 该次在物理断电重启后执行，失败模式与断电前完全一致——证明失败**不是**由断电前状态残留引起，而是上电默认状态本身。

## F-20261204-02 4.1 门禁第 1 次（产物 `20261204T131654Z`）

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-18, T-shapetrials-11, T-shapetrials-33

**完整命令**（`--out` 指向该产物目录；`gap_s=5.0` 为脚本默认值，已在 JSON 中记录）

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_double_read_gate_20261204.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_double_read_gate_20261204/20261204T131654Z
```

**退出码**：`GATE_EXIT=1`。

**关键输出片段**（`panel_gate.json`）：

```json
{
  "schema": "panel-double-read-gate/1",
  "generated_at_utc": "2026-12-04T13:18:35.544624+00:00",
  "baseline_addressing_fingerprint": "c1a9af41...7152",
  "readout_1": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.515 },
  "readout_2": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.492 },
  "gap_s": 5.0, "passed": false, "detail": "readout 1 not ok", "exit_code": 1,
  "release": { "read_only": true, "slm_open_status": 0, "device_unreachable": false,
               "ready_polls": 1, "slm_close_status": 0, "slm_released": true },
  "bench_lock": { "acquired": true, "wait_s": 120.0, "released": true }
}
```


…（正文截断，完整证据见来源报告）

## F-20261204-01 4 逐项操作记录

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)
- **设备任务启动脚本**：`scripts/slm/panel_state_dump_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-18, T-shapetrials-33

本节按时间顺序给出每次操作的**完整命令、退出码、关键输出片段与设备释放证据**。所有命令在仓库根 `D:\Projects\TIFO\AO-shaping` 下执行；`.venv` 为项目虚拟环境。

### 4.1 门禁第 1 次（产物 `20261204T131654Z`）

**完整命令**（`--out` 指向该产物目录；`gap_s=5.0` 为脚本默认值，已在 JSON 中记录）

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_double_read_gate_20261204.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_double_read_gate_20261204/20261204T131654Z
```

**退出码**：`GATE_EXIT=1`。

**关键输出片段**（`panel_gate.json`）：

```json
{
  "schema": "panel-double-read-gate/1",
  "generated_at_utc": "2026-12-04T13:18:35.544624+00:00",
  "baseline_addressing_fingerprint": "c1a9af41...7152",
  "readout_1": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.515 },
  "readout_2": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.492 },
  "gap_s": 5.0, "passed": false, "detail": "readout 1 not ok", "exit_code": 1,
  "release": { "read_only": true, "slm_open_status": 0, "device_unreachable": false,
               "ready_polls": 1, "slm_close_status": 0, "slm_released": true },
```

## F-20261203-09 5. 数据质量限制（如实标注）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[retest_20261203.md](../../../shape_trials/pupil_b_shortloop_20261203/retest_20261203.md)
- **设备任务启动脚本**：`scripts/slm/sweep_stepb_budget_offline_20261203.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-21

1. **两帧 settle 超时**：run2 的 before/shaped 都是 `settled=False (timeout)`（7 探测、`n_stable=3` 未达，7.63 s / 7.33 s），上一轮无此告警。稳定判据未满足意味着采集帧可能含尚未稳定的 LCOS 响应或漂移，指标可信度低于上一轮。
2. **曝光混杂**：两轮曝光不同（0.05 vs 0.08 ms）。EE/cv/flat 是归一化指标，理论上不受曝光线性缩放影响（两帧均未饱和），但 combined with settle 超时，仍构成不能完全排除的混杂。
3. **模型-实验失配**：模型内 150 步 EE 随 `w_efficiency` 提高而升，实验没有同等幅度复现；这可能来自冻结像差模型与真实光路残差不一致、或口径/窗宽差异（模型 `far_field_size=4096` vs 实验 `crop` 窗口）。

基于以上三点，**结论限于「本轮权重调整未在实验复现模型的 EE 增益」**，不外推为「提高 w_efficiency 普遍无效」或「EE 优化已到极限」。

## F-20261203-08 3. 设备占用优化（求解外移）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：21
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[retest_20261203.md](../../../shape_trials/pupil_b_shortloop_20261203/retest_20261203.md)
- **设备任务启动脚本**：`scripts/slm/sweep_stepb_budget_offline_20261203.py`（正文推断）
- **关联排障条目**：T-shapetrials-21, T-shapetrials-03

`stage_shape` 原先在 SLM/CCD 打开期间做 Step B 相位求解（纯 CPU/torch，不碰设备）。本轮把求解移到设备打开之前：设备窗口只覆盖 `before`/`shaped` 两次 `shoot`。CLI 同步新增 `--weight-uniformity` / `--weight-efficiency`（默认仍 0.4/0.6），用 `getattr` 兼容 `verify_bench_geometry_shortloop` 的 `SimpleNamespace` 调用。

- 求解外移后 dry-run 回归：`VERIFY_EXIT=0`（`target 40→43 model px`、`predicted far field (4096,4096) finite=True`）。
- 权重链路验证：新权重 dry-run 的 loss 首值 5.2782，与扫描 0.2/0.8 组合的 5.2783 对齐（默认权重是 10.5395），确认传参生效。
- CLI 18 个参数解析全部通过。
- 门禁：`ruff check`、`git diff --check`、新脚本 BOM `22 22 22` 均通过。

**实测设备时间线**：

| 时刻 | 事件 |
|---|---|
| `23:05:47.493` | target 计算（设备未开） |
| `23:05:51.432 → 23:05:58.784` | Step B 求解 150 步（设备未开），loss 5.2782 → 0.2453 |
| `23:05:59.388` | SLM #1 打开 |
| `23:06:01.147` | 相机位深回读 12 bit（满量程 4095） |
| `23:06:03.087` | 曝光 ceiling 探测：0.1008 ms（last safe 0.0800，0.1600 饱和） |
| `23:06:11.401` / `23:06:20.618` | before / shaped 两帧 `settled=False (timeout)` |
| `23:06:22.056` | SLM #1 正常关闭 |

设备窗口 **22.7 s**（open→close），相比上一轮 ≈248 s 下降约 11×。命令行总墙钟 ≈35 s；其中求解段实测约 11 s（`23:05:47→23:05:58`），与离线脚本记录的 111 s 不是同一计时口径（离线脚本那 111 s 含同进程多组累计与指标计算），具体差异未进一步定位，不外推为「求解只需 7 s」。

## F-20261203-07 2. 离线预算扫描（9 组，未碰设备）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：23
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[retest_20261203.md](../../../shape_trials/pupil_b_shortloop_20261203/retest_20261203.md)
- **设备任务启动脚本**：`scripts/slm/sweep_stepb_budget_offline_20261203.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-21

`scripts/slm/sweep_stepb_budget_offline_20261203.py` 复用 `stage_shape` 同一模型链路（同几何 JSON、同 optimizer/振幅/target/指标函数），扫 3 个迭代数 × 3 组权重。9/9 完成，`EXIT=0`。

| 迭代 | w_u / w_e | cv | flat | EE | 耗时 |
|---|---|---|---|---|---|
| 150 | 0.4 / 0.6（上一轮实验） | 0.610 | 0.328 | 0.00446 | 140 s |
| 150 | 0.3 / 0.7 | 0.664 | 0.382 | 0.00522 | 127 s |
| **150** | **0.2 / 0.8（本次选用）** | 0.644 | 0.389 | **0.00589（+32%）** | 111 s |
| 300 | 0.4 / 0.6 | 0.501 | 0.402 | 0.00360 | 217 s |
| 300 | 0.3 / 0.7 | 0.511 | 0.367 | 0.00381 | 260 s |
| 300 | 0.2 / 0.8 | 0.454 | 0.423 | 0.00473 | 311 s |
| 600 | 0.4 / 0.6 | 0.541 | 0.406 | 0.00325 | 480 s |
| 600 | 0.3 / 0.7 | 0.473 | 0.400 | 0.00353 | 449 s |
| 600 | 0.2 / 0.8 | 0.415 | 0.416 | 0.00427 | 437 s |

**模型内趋势**：延长迭代单调降低 EE（0.2/0.8 组：150 步 0.00589 → 300 步 0.00473 → 600 步 0.00427）；提高 `w_efficiency` 到 0.8 才在 150 步升 EE。按模型选 150 步 + 0.2/0.8。

## F-20261203-06 摘要

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[evidence_20261203.md](../../../shape_trials/pupil_b_shortloop_20261203/evidence_20261203.md)
- **设备任务启动脚本**：`scripts/slm/replay_improvement_evidence_20261203.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-05

把上一轮列出的五项算法/实现改进和一项设备效果，做成**可执行证据回放**：`scripts/slm/replay_improvement_evidence_20261203.py` 对照 `git diff HEAD`、写入几何、备份、round-trip 产物与 `analysis.json` 逐项断言，运行得到 6/6 PASS（`EXIT=0`）。本报告把每项的代码差异、运行值、实验判读和一次必要的说法纠正写在一起；证据全部来自工作树，未提交。

## F-20261203-05 当前可信事实（本次复算输入）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[post_experiment_20261203.md](../../../shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.md)
- **设备任务启动脚本**：`scripts/slm/diag_calibrate_narrow_coeffs.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-05, T-shapetrials-07

| 项 | 值 | 来源标记 |
|---|---|---|
| 唯一输入 | `sweep_records.npz` (`data/model_in_loop_hw_pupil_20261202/`，产物 gitignore 不可入库)（55 点） | 本次实验原始产物，只读 |
| 窄系数复算 | `CMAX=1.0`，55 点 → 35 点（flat 1、ramp 10、tilt 16、defocus 2、coma 2+2、spherical 2） | 本次离线 |
| 运行方式 | `python scripts/slm/diag_calibrate_narrow_coeffs.py 1.0` | 本次离线；PowerShell 退出码 1 来自 stderr 重定向告警，Python 结论已完整输出 |
| 几何写入 | 仅复算输出；运行路径 `bench_geometry.json` 仍为旧默认回显，不作为确认 | 本次核实 |
| 设备 | SLM / CCD / 激光全部释放 | 本次全程未占设备 |

## F-20261203-04 通过 / 拒绝标准（事前）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[planning_20261203.md](../../../shape_trials/pupil_b_calibration_20261203/planning_20261203.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_runbook.py`（正文推断）
- **关联排障条目**：T-shapetrials-27

| 判据 | 通过线 |
|---|---|
| sweep 参数 | `zernike_radius=262`、`collect_disc=262`、`pupil_center=[1050 712]`，55 点，无饱和 |
| 拟合质量 | joint rel-RMS ≤10% 且 `waist fitted` |
| 硬边孔径门控 | `aperture_radius_panel_px ∈ [240, 270]`（路线 (a) 的 262 为参照，非拟合目标） |
| focal scale 交叉核对 | ramp 与 FOV 相差 ≤5%；tilt 比值落在物理预测 0.4–1.6 倍内才可信 |
| 包裹相位 | `\|c\|≤1` 时与旧模型逐位等价；超过 2π 时与硬件 wrap 一致 |

## F-20261203-03 未决问题与下一步

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[in_experiment_20261203.md](../../../shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_runbook.py`（正文推断）
- **关联排障条目**：待归纳

- calibrate 为何在退出码 0 下门控未过：见实验后报告的口径分离与 bug 修复。
- tilt 斜率 1.168 cam px/rad 是否可用：见实验后报告的物理交叉核对。
- 下一篇：离线复算与口径收敛后，再决定是否安排新的实验验证（本报告不提出设备动作）。

## F-20261203-02 阶段目标与待验假设

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[in_experiment_20261203.md](../../../shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_runbook.py`（正文推断）
- **关联排障条目**：待归纳

- 按规划报告执行一次 probe + sweep + 离线 calibrate，只记录**当场发生了什么**：设备状态、参数、原始产物、退出码与释放时刻。
- 不在本报告给出事后诊断结论；关于 FOV bug、tilt 损坏、门控口径切换与包裹相位的判定统一写在实验后报告。

## F-20261203-01 8. 失败即停与处置矩阵

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[run7_bench_checklist_20261203.md](../../../shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-07, T-shapetrials-12

```openui-lang
root = Stack([m])
m = Table(["现象", "处置", "是否继续"], [
  ["链在 Step 2 报 exit 3（darkDir 缺失）", "先按 Phase 0 补采 0.08 ms 暗场、等满 200 s，再从头跑链；切勿在探针已跑后直接重跑链（会重复探针 + 压短 SLM 间隔）", "补采后再跑"],
  ["Step 1 探针 verdict.state != ok", "停；SLM 调制判定失败，按硬件纪律排查面板/控制器（断电重上电、换 USB 口、只读 panel_state_dump 验证）", "否"],
  ["探针记录 driveboardID/ReadSU 为 null", "**仅告警**（run6 同类时序虚警）；以采集日志最终读到的 driveboardID 为准，人工核对", "继续（需日志确认）"],
  ["采集日志仍未见 driveboardID", "停；人工核对 SLM 控制器面板/驱动读数，必要时按硬件纪律复位", "否"],
  ["帧间起伏 > 0.03 或 --strict exit 2", "停；β 不采信；转 SLM 面板/驱动板排查后重采", "否"],
  ["任一档饱和像素 > 0", "停；降曝光或复核光路后再采（不回填旧档）", "否"],
  ["diff_snr < 6", "停；不判 β，先查帧间稳定与暗场", "否"],
  ["参考漂移 > 1 px", "停；查光斑/热漂移/台面", "否"],
  ["probe / capture 退出非 0", "停并保存日志；修问题后重开新目录，不复用半成品", "否"]
])
```

## F-20261202-04 8. 状态与边界

- **日期**：2026-12-02　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_extent_20261202.md](../../../shape_trials/pupil_extent_20261202/pupil_extent_20261202.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-shapetrials-17

- **设备**：12-02 22:41–22:50 占用 SLM #1 + Daheng，22:50 关闭 SLM #1；本报告的复算、撰写、文档更新均未占用任何设备。
- **已完成**：判据修复与回归、离线复算、证据副本、本报告、路线 (b) 命令生成（`--plan-only` 退出码 0）、路线 (b) 实验 sweep（Mono12、0.08 ms、55 点、SLM 12:18:04 正常关闭）、路线 (b) 离线 calibrate（`CALIBRATE_EXIT=0`，但门控未过）、离线诊断与 FAQ 修正、FOV 法 bug 修复 + 回归测试（2026-12-03）、临时诊断脚本整理为正式证据脚本 `scripts/slm/diag_calibrate_narrow_coeffs.py`。
- **口径状态（2026-12-03 晚间更新，取代旧段）**：旧口径下路线 (b) 的 `fit_rms=124.5%`、`waist_determined=False`，收窄系数后 4.6% 但 `beam_waist_panel_px=524 ∉ [240,270]`（腰斑与硬边孔径半径语义错配）。用户当日新指示后，门控改用 `aperture_radius_panel_px=262.0 ∈ [240,270]`（PASS），模型相位包裹与 tilt 越界推荐 scale 一并落地；三阶段报告见 `report/shape_trials/pupil_b_calibration_20261203/`。半径结论仍以路线 (a) 的 262 px 为准。
- **未完成**：`bench_geometry.json` 运行路径未被写入（临时目录产物为默认回显，不得作为输入）；新几何对闭环均匀度的改善尚未实验验证；`runbook --help` 与 GUI 默认 span 的陈旧数字未同步；实际运行路径的 `panel_disc_radius` 是否已采用本轮值未核。

## F-20261202-03 6.1 路线 (b) 实验结果（2026-12-03，门控未过）

- **日期**：2026-12-02　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_extent_20261202.md](../../../shape_trials/pupil_extent_20261202/pupil_extent_20261202.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-shapetrials-17

sweep 与 calibrate 均按清单执行（Mono12、0.08 ms、55 点、SLM 12:18:04 正常关闭、`SWEEP_EXIT=0`/`CALIBRATE_EXIT=0`）。但 calibrate 的**门控未过**，路线 (b) 不能作为独立确认：

| 门控条件 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| `fit_rms <= _MAX_DEFOCUS_FIT_RMS` | 0.10 | **124.5%** | ❌ 超限 |
| `waist_determined` | True | **False** | ❌ 不成立 |

因此 `beam_waist_panel_px=262.0` 是 **flat-top 默认回显**（`waist_model = float(a) = 262` 模型 px，对应构造半径），不是拟合反演值。`bench_geometry.json` 被无条件写出（`calibration_notes` 已自标 "waist NOT identifiable, flat-top default"），但该 262.0 值**不得视为路线 (b) 的独立确认**。

**这推翻了「低 SNR 导致反演失败」的假设**：新 sweep 峰值 1014–1888（均 1477，占满量程 25–46%，未饱和），比旧 8-bit/0.02 ms 数据（峰值 ~37）SNR 提升约 40×，但 joint rel-RMS 反而从旧的 104.2% 恶化到 **124.5%**。SNR 不是限制因素。

**根因是模型/物理失配**。离线诊断（2026-12-03，仅用 `sweep_records.npz` 与现行代码，未占设备）逐条核实了失配的三条表现，并**证伪了两条早期推测**：

1. **tilt slope = 0.13× 第一性原理预测——但质心在跟踪，不是「失联」**：实测 1.168 cam px/rad，`f·λ/(π·R·pixel)` 预测约 9.18。逐点检查 tilt 数据：质心随系数线性位移（tiltx cy 1105.66→1103.18，即 2.48 px / 2 rad ≈ 1.24，与 slope 自洽），光斑保持实心单瓣（hollowness 0.90→0.92 稳定，FWHM 16.18→14.84 仅 8%）。**没有质心停止跟踪或光斑变形的证据**。`bench_constants.py` L22-29 明确记载：本 bench 的 naive `f·λ/d_slm` 比实测大 **~17.5×**（`TILT_SHIFT_SCALE=7400` 为唯一实测真值），故 0.13× 落在已知特性范围内。早期报告「质心失联损坏」的判读**已被本轮数据证伪**。

…（正文截断，完整证据见来源报告）

## F-20261202-02 5. 中止与记录规则

- **日期**：2026-12-02　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[e2_e3_device_prereg_20261202.md](../../../shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md)
- **设备任务启动脚本**：`scripts/slm/e2_mixed_phase_capture_20261202.py`（正文推断）
- **关联排障条目**：T-shapetrials-19, T-shapetrials-01

- USB −10002：不循环重试，按 `run_success` 记 `no_success`；零轮运行（rounds==0）不记成功。
- 参考漂移超容限、饱和、窗口无效或零级/+1 窗交叠导致 `available=false`：该段判不可判定，不进入采纳。
- 采纳状态遵循 `proposal → model_pass → device_pass → accepted`；拒绝候选不得成为最终状态，每次采纳须有独立 CCD 证据。
- 缓存提速收益与设备收益分字段记录，离线速度单独报告。
- 实验后回写本报告 §4/§6 的真实状态与证据路径，不以更新后的阈值追认旧实验成功。

## F-20261202-01 1. 采集预算（最低诊断预算，异常重采另记）

- **日期**：2026-12-02　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[e2_e3_device_prereg_20261202.md](../../../shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md)
- **设备任务启动脚本**：`scripts/slm/e2_mixed_phase_capture_20261202.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-19

| 会话 | 独立相位 | 有光状态 | 帧数（每状态 5 帧） | 附加 |
|---|---|---|---|---|
| E2 会话一 | 24 训练 + 8 验证 | 32 | 160 | 8 ramp + 6 参考 + ≥20 暗场 |
| E2 会话二 | 12 最终测试 | 12 | 60 | 8 ramp + 6 参考 + ≥20 暗场 |
| 合计 | **44** | **72** | **360** | ≥40 暗场 |

重复帧、同一 ± 对、同一相位复测归属同一数据分组；重复状态不计新的独立相位。

## F-20261201-03 5.2 自适应阈值本身设错了基准

- **日期**：2026-12-01　**状态**：保留为　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[direction_adaptive_abba_20261201.md](../../../shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md)
- **设备任务启动脚本**：`scripts/slm/direction_abba_design_20261201.py`（正文推断）
- **关联排障条目**：T-shapetrials-04

- 设计用 `noise_rms_median=14.16` 预测信噪比，实测噪声是 24.25–26.75，**高 1.7–1.9 倍**；即便如此 SNR 仍有 11.85–19.71，说明 `target_snr=6` 对「整块 4 探针 × 5 帧」这种聚合量过于保守。
- 结论：`diff_snr` 不适合做下游判据。下游真正消费的是 **β**（把预测差分缩放到实测），所以停止条件应直接盯 β 的区间宽度；`diff_snr` 只保留为筛查（丢弃明显无响应的方向）。

## F-20261201-02 2.1 语义

- **日期**：2026-12-01　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[airy_shape_20261201.md](../../../shape_trials/airy_scale_20261201/airy_shape_20261201.md)
- **设备任务启动脚本**：`scripts/slm/airy_scale_probe_20261201.py`（正文推断）
- **关联排障条目**：T-shapetrials-26

- 唯一栅格化工厂：`utils/image/target/patterns.py::create_target_shape`，新增 `_pat_airy`，`I = (2·J1(v)/v)²`，`v = 3.8317·r/r0`，`|v| < 1e-6` 取极限 1；`radius <= 0` 直接 `ValueError`。
- `radius`（即 `radius_ratio·min(h,w)/2`）**就是第一零点半径 r0**；因此 `side`（由 `radius_ratio = side/size` 派生）= **第一零点直径 2·r0**。这一条写进了 `create_target_shape` 的 Args 与模块 docstring。
- 词表：`TARGET_SHAPE_CHOICES` 与 `TRANSFER_SHAPE_CHOICES` 含 `airy`，`POLYGON_SHAPE_CHOICES` 与 `DIFFERENTIABLE_SHAPE_CHOICES` **不含**（前者是面积归一化多边形族，后者是 `create_target_mask` 的合法集——把 airy 放进去会落进 `else` 被静默当成 Gaussian，比拒绝更糟）。
- `SHAPE_PARAMETER_FIELDS["airy"] = ()`：airy 没有专属配置旋钮，尺寸完全由 `target_side` 派生（与 `circle` / `spot` / `pentagon` 同列）。
- `tools/slm/transfer/workflow.py` 的校验闸由 `POLYGON_SHAPE_CHOICES` 改为 `TRANSFER_SHAPE_CHOICES`，airy 与 circle 才能通过 `TransferSession.validate()`。

## F-20261201-01 2. 形状语义与代码落点

- **日期**：2026-12-01　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[airy_shape_20261201.md](../../../shape_trials/airy_scale_20261201/airy_shape_20261201.md)
- **设备任务启动脚本**：`scripts/slm/airy_scale_probe_20261201.py`（正文推断）
- **关联排障条目**：T-shapetrials-26

### 2.1 语义

- 唯一栅格化工厂：`utils/image/target/patterns.py::create_target_shape`，新增 `_pat_airy`，`I = (2·J1(v)/v)²`，`v = 3.8317·r/r0`，`|v| < 1e-6` 取极限 1；`radius <= 0` 直接 `ValueError`。
- `radius`（即 `radius_ratio·min(h,w)/2`）**就是第一零点半径 r0**；因此 `side`（由 `radius_ratio = side/size` 派生）= **第一零点直径 2·r0**。这一条写进了 `create_target_shape` 的 Args 与模块 docstring。
- 词表：`TARGET_SHAPE_CHOICES` 与 `TRANSFER_SHAPE_CHOICES` 含 `airy`，`POLYGON_SHAPE_CHOICES` 与 `DIFFERENTIABLE_SHAPE_CHOICES` **不含**（前者是面积归一化多边形族，后者是 `create_target_mask` 的合法集——把 airy 放进去会落进 `else` 被静默当成 Gaussian，比拒绝更糟）。
- `SHAPE_PARAMETER_FIELDS["airy"] = ()`：airy 没有专属配置旋钮，尺寸完全由 `target_side` 派生（与 `circle` / `spot` / `pentagon` 同列）。
- `tools/slm/transfer/workflow.py` 的校验闸由 `POLYGON_SHAPE_CHOICES` 改为 `TRANSFER_SHAPE_CHOICES`，airy 与 circle 才能通过 `TransferSession.validate()`。

### 2.2 两处会静默算错的地方（已修）

| 位置 | 原行为（收下 airy 但算错） | 现行为 |
|---|---|---|
| `utils/image/target/metrics.py::target_shape_roi` | 词表合法性检查放行 airy，但支撑域判据是 `template > 0`；艾里斑在像素网格上处处 >0 ⇒ 返回**整个方形 ROI** | `radius_ratio = 1.0`（`size` = 第一零点直径）+ 支撑域 `r <= r0`；`size=20` 时 ROI 是直径 20 的圆盘，框角 `(23,23)` 为 False |
| `optimizer/wfless/slm_gs_refine.py::_rasterise_target` / `_target_shape_mask` | airy 落进通用分支 ⇒ 忽略 `side`（`r0 = 0.3·min/2`），掩膜 `>0` ⇒ **整幅画布当目标** | 并入 `circle/spot/pentagon` 分支（`r0 = side/2`）；掩膜取主瓣 `r <= side/2`。`side=100` 时掩膜占比 12.0%，与同尺寸圆盘同口径 |


…（正文截断，完整证据见来源报告）

## F-20261128-06 7.1 实验执行清单（已执行）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：35
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-39, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-09, T-shapetrials-11

| 步 | 动作 | 结果 |
|---|---|---|
| 0 | 确认设备空闲、用户授权；激光保持现状 | 设备空闲，用户确认后执行 |
| 1 | `--check-model` | 退出码 0；`ok=true`（`predicted_score` 902.70→883.10） |
| 2 | `--self-check` | 退出码 0；13 项断言全 true |
| 3 | plan-only | `grid_size=640`、`span=4`、中心 `(1228, 1107)`、3 个路径点 |
| 4 | `--execute --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort` | 退出码 3（未达标 → abort）；见 §4.2 |
| 5 | 采集后核对 | `state=stopped`、`released=true`、`bench_closed=true`、温度无跳变；见 §4.2 |

**复测执行清单（2026-11-30）**：

| 步 | 动作 | 结果 |
|---|---|---|
| 0 | 确认设备空闲、用户授权；激光保持现状 | 设备空闲，用户确认后执行 |
| 1 | `--check-model` | 退出码 0；`ok=true`（交付几何重建后模型自洽） |
| 2 | `--self-check` | 退出码 0；断言全 true |
| 3 | plan-only | `grid_size=640`、`span=12`、中心 `(1226, 1105)`、3 个路径点（12×12 → 16×10） |
| 4 | `--execute --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort` | 退出码 3（路径点 0 第 9 轮后 abort）；见 §4.5.1 |
| 5 | 采集后核对 | `state=stopped`、`released=true`、`bench_closed=true`、SLM 状态无跳变；见 §4.5.1 |

计划几何与分析窗口（与 2026-11-28 08:23 UTC 闭环计时采集同口径）：
**本节是首轮实际执行的参数记录，不是当前默认值** —— 复盘后已改为起始 12×12 → 最终
16×10 px、`span 12`、中心 `(1226, 1105)`、`--max-step-rad 2.0`、检查点
`promoted_0016_reg20261128`（§4.4、§8）。保留原值是为了让 §4.2 的实测读数可复算。

| 项 | 值 |
|---|---|
| 分析中心 | `(1228, 1107)` CCD px |
| 分析窗口 `span` | `4`（步长 2 px，网格 `5×5`）——须与检查点拟合窗口一致 |
| 起始矩形 | 半宽 2.0、半高 2.0 px |
| 最终矩形 | 半宽 3.5、半高 1.5 px |
| 路径点 | 3 个（`max_step_px=1.0`） |

…（正文截断，完整证据见来源报告）

## F-20261128-05 4.6.1 第三次实验：`session_20261201_045625`

- **日期**：2026-11-28　**状态**：保留为　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-43, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-09, T-shapetrials-11

授权参数沿用 §8：判据 `corr ≥ 0.90 / rel_l2 ≤ 0.50 / cv_field ≥ 0.05`、曝光 `0.05 ms`、
`span 12`、中心 `(1226,1105)`、`max_step_rad 2.0`、dwell `200 ms`、`--on-blocked abort`；
几何按离线筛选退到可达区 `12×12 → 16×12` 两个路径点、`--max-step-px 2.0`，检查点
`promoted_0016_delivery20261130`。零级峰中心已按用户要求改为
`zero_order_center_by_method(frame, "ellipse")`，argmax 保留为历史对照字段。

结果：wp0 第 4 轮后 abort，`state=stopped`、0/1 路径点、脚本退出码 1（被 `--on-blocked
abort` 主动触发，非设备故障）。逐轮 `corr`：零相位 `0.7139` → r1 `0.7178` → r2 `0.7237`
→ r3 `0.6984`，四轮几乎不动且末轮回落。触发中止的直接原因是 3 次 `duplicate_candidate`：
候选与已被拒相位逐像素 `max|Δ| ≤ 1.87e-4 rad`、sha256 `989401c31ec1e8ed`，新容差判等
（§4.5.6）正确命中并转人工决策。帧与相位计数 `phases 5 / frames 4 / phase_pushes 5 /
captures 4`，差额 1 为末轮中止后的下发，**没有无帧下发**；`peak 87/81/81/79`（`full_scale
255`，零饱和）、`measured_frame_bias=0.00`；温度 `[41.8, 54.1]` 全程恒定、SLM 状态正常、
无 FAULT，锁正常释放；未控制激光，停止保留最后相位。

模型-实测对账（交付几何检查点）：模型 `corr = 0.3068 / 0.8140 / 0.8903 / 0.9029`，相机
`0.7139 / 0.7178 / 0.7237 / 0.6984`，`max|Δcorr| = 0.4070`。订正后的交付几何在**预测场
vs 目标**上仍自洽，但**预测场 vs 实测场**对不上——这是 §4.5.4 已记录的低相关区排序问题在
实测里的兑现。进一步诊断（`analysis/probe_*`）：实测帧两两互相关 ≥ `0.988`，而模型场
互相关只在 `0.39–0.99`；实测 `peak/mean` 恒 `~2.5`（目标矩形 `4.57`）、`cv_field`
`0.60–0.63`（`cv_target 1.6813`）；窗口能量仅占全幅 `0.35%`，全幅 `99%` 像素非零。
按当时文本，结论写作「下发相位对实测场几乎无整形作用，整形图案被弥散背景光淹没」，
并提出「相位未进被摄光束」作为待查分支。§4.6.2 的纯倾斜验证正是为裁决这一分支而做。

## F-20261128-04 4.2 实验采集（2026-11-28 10:12:01–10:12:28 UTC，SLM #1 + 大恒 cam 0）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：33
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-11, T-shapetrials-39

命令（退出码 3 = 未达标且 `--on-blocked abort`）：

```
.\.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py --execute \
    --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort
```

| 项 | 结果 |
|---|---|
| 会话目录 | `data/debug/continuous_shaping_20261128/session_20261128_101201/` |
| 状态 | `state=stopped`、`reason=用户在路径点 0 选择中止`（**不是 FAULT**） |
| 时长 / 设备 | 会话 26.81 s；设备锁持有 27.169 s，`released=true`、`bench_closed=true`，整场只开/关一次 |
| 路径点 | 只做到路径点 0（起始 2.0×2.0），9 轮后 `waypoint_blocked`，3 路径点计划未推进 |
| 保持阶段 | 0 次采样（未进入保持） |
| 落盘 | `records.jsonl` 38 条、`phases/` 16、`frames/` 9、`slm_state.jsonl` 2 |

逐轮实测（帧门禁 9 轮全部通过：峰值 91–115/255、饱和 0 px、曝光回读 0.05 ms）：

| 轮 | correlation | relative_l2 | measured_score | predicted_score | 决策 |
|---|---|---|---|---|---|
| 0 | 0.4745 | 0.7453 | 1.2708 | — | baseline |
| 1 | 0.5887 | 0.7390 | **1.1503** | 866.16 | auto（本轮最佳） |
| 2 | 0.4247 | 0.7485 | 1.3238 | 840.21 | reject |
| 3 | 0.5142 | 0.7441 | 1.2299 | 840.21 | reject |
| 4 | 0.4612 | 0.7473 | 1.2861 | 840.21 | reject |
| 5 | 0.4519 | 0.7481 | 1.2962 | 840.21 | reject |
| 6 | 0.5285 | 0.7386 | 1.2101 | 840.21 | reject |
| 7 | 0.3839 | 0.7531 | 1.3692 | 840.21 | reject |
| 8 | 0.4368 | 0.7485 | 1.3117 | 840.21 | reject |

判据是 `correlation ≥ 0.90` 且 `relative_l2 ≤ 0.50`（`measured_score = 1 - corr + relative_l2`），
即需要 `measured_score ≤ 0.60`；最佳轮 1 的 1.1503 距可接受区仍差 0.55。


…（正文截断，完整证据见来源报告）

## F-20261128-03 4.1 离线自检与模型预检

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-09, T-shapetrials-11, T-shapetrials-39

全部用仓库虚拟环境 `.venv\Scripts\python.exe`；实验系统（SLM/CCD/激光）未被打开。

| 命令 | 退出码 | 结果 |
|---|---|---|
| `python -m pytest tests/ao_shaping/gui/slm/test_continuous_shaping.py tests/ao_shaping/gui/slm/test_continuous_shaping_page.py --import-mode=importlib -q` | 0 | `44 passed in 5.08s`（核心 28 + 页面 16）——这是首轮执行时的计数；口径修正后本车道三个测试文件合计 `107 passed`（核心 43 + 页面 17 + 闭环 47，§6） |
| `python -m pytest tests/ao_shaping/gui/ccd/test_beam_quality_shell.py --import-mode=importlib -q` | 0 | `16 passed in 3.02s`（第 4 页注册与惰性创建） |
| `python -m ruff check`（6 个功能文件 + `shell.py` + `provenance.py`） | 0 | `All checks passed!` |
| `python scripts/_common/term_unify_20261016.py --check` | — | 本功能文件 0 处漂移（其余漂移属其它并行车道的既有文件） |
| `python scripts/slm/continuous_shaping_run_20261128.py`（plan-only） | 0 | 打印计划：`grid_size=640`（读自检查点）、`span=4`、3 个路径点 |
| 同上 `--self-check` | 0 | 13 项断言全 `true`：`stopped`、`hold_sampled`、`every_push_saved`、`every_capture_saved`、`slm_state_recorded`、`bench_closed`、`no_driver_imported` 等 |
| 同上 `--check-model` | 0 | `phase_shape=[640,640]`、`analysis_shape=[5,5]`；`predicted_score` 3 轮 907.84→902.70（2.29 s），12 轮 →883.10（2.56 s）。**该分数是未归一化损失 `(1−corr)+‖p−t‖/‖t‖`，量级被幅值差主导（见 §4.3 第 5 条），只能证明「模型与 `refine_phase` 的网格/设备口径一致」，不能证明形状可达** |

补充证据：

- `--self-check` 里 `every_push_saved` 比较的是 `phase_pushes == phases == len(phases/)` 与
  `captures == frames == len(frames/)`：**每次下发都有相位文件、每次采集都有原始帧文件**，

…（正文截断，完整证据见来源报告）

## F-20261128-02 4. 验证结果

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：18
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-09, T-shapetrials-39

### 4.1 离线自检与模型预检

全部用仓库虚拟环境 `.venv\Scripts\python.exe`；实验系统（SLM/CCD/激光）未被打开。

| 命令 | 退出码 | 结果 |
|---|---|---|
| `python -m pytest tests/ao_shaping/gui/slm/test_continuous_shaping.py tests/ao_shaping/gui/slm/test_continuous_shaping_page.py --import-mode=importlib -q` | 0 | `44 passed in 5.08s`（核心 28 + 页面 16）——这是首轮执行时的计数；口径修正后本车道三个测试文件合计 `107 passed`（核心 43 + 页面 17 + 闭环 47，§6） |
| `python -m pytest tests/ao_shaping/gui/ccd/test_beam_quality_shell.py --import-mode=importlib -q` | 0 | `16 passed in 3.02s`（第 4 页注册与惰性创建） |
| `python -m ruff check`（6 个功能文件 + `shell.py` + `provenance.py`） | 0 | `All checks passed!` |
| `python scripts/_common/term_unify_20261016.py --check` | — | 本功能文件 0 处漂移（其余漂移属其它并行车道的既有文件） |
| `python scripts/slm/continuous_shaping_run_20261128.py`（plan-only） | 0 | 打印计划：`grid_size=640`（读自检查点）、`span=4`、3 个路径点 |
| 同上 `--self-check` | 0 | 13 项断言全 `true`：`stopped`、`hold_sampled`、`every_push_saved`、`every_capture_saved`、`slm_state_recorded`、`bench_closed`、`no_driver_imported` 等 |
| 同上 `--check-model` | 0 | `phase_shape=[640,640]`、`analysis_shape=[5,5]`；`predicted_score` 3 轮 907.84→902.70（2.29 s），12 轮 →883.10（2.56 s）。**该分数是未归一化损失 `(1−corr)+‖p−t‖/‖t‖`，量级被幅值差主导（见 §4.3 第 5 条），只能证明「模型与 `refine_phase` 的网格/设备口径一致」，不能证明形状可达** |

补充证据：

- `--self-check` 里 `every_push_saved` 比较的是 `phase_pushes == phases == len(phases/)` 与

…（正文截断，完整证据见来源报告）

## F-20261128-01 摘要

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)
- **设备任务启动脚本**：`scripts/slm/continuous_shaping_run_20261128.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-03, T-shapetrials-07, T-shapetrials-09, T-shapetrials-11, T-shapetrials-39

在 Beam Quality 桌面控制台新增第 4 页「持续整形 · 矩形过渡」：输入初始矩形与最终矩形
（边长、面积、位置均可不同），系统沿路径点逐段闭环整形，每一次实际下发到 SLM 的相位
都对应一次 CCD 采集与落盘记录，到达最终矩形后进入保持阶段持续闭环，直到手动停止。
需求经三轮逐项确认（Q1–Q20 全部接受，每步停留默认 200 ms），接口契约见
`../../../docs/dev/continuous_shaping_contract_20261128.md`。

2026-11-28 10:12 UTC 首次实验运行（SLM #1 + 大恒 cam 0，退出码 3）：路径点 0 跑满 9 轮未达标，
`state=stopped`、设备正常释放。**瓶颈不在光路或采集链**。当场归因（偏置平台、损失被幅值
主导、候选重复）中，两项在复盘中撤回或降级：所谓「偏置是信号均值的 19 倍」是漏除
0.05 ms 曝光的单位伪影（`1369.94 counts/ms` = `68.50 counts`，实测窗口信号均值 70.7 counts），
`rel_l2` 也并未被数学封死。复盘后确认的根因是四项独立缺陷：实测帧错减速率单位的偏置；
模型-相机存在 `(dy, dx) = (6.6, −2.0)` px 配准偏移（对齐后模型-实测平均 corr
0.347 → 0.923）；`span 4` / 步长 2 的 5×5 网格装不下要判的形状；`max_step_rad = 0.35`
把优化器锁在零点附近（2.0 时 corr 0.90/0.93）。四项均已离线修复并有读数，默认几何
重设为 12×12 → 16×10 px、`span 12`、中心 `(1226, 1105)`，三个路径点在闭环 8 轮预算内
分别 1 / 3 / 2 轮过线。详见 §4.4。

2026-11-30 01:01 UTC 复测（会话 `session_20261130_010137`，27.86 s，路径点 0 九轮后 abort）
把最后一块拼上：**复盘修的四项都对，但模型还有一处没暴露的错——下发几何**。驱动
`WavefrontCorrection.resize_to_panel` 把 640×640 命令相位**1:1 居中补零**进 1200×1920
面板（不插值），而冻结前向一直按「铺满面板、3 px/样本」解释，等于把相位空间频率压缩 3
倍、模型对命令相位过敏。复测里模型从第 3 轮起报 `predicted_score = 0.2849`，实测一直停在
1.53–1.63（偏差 1.25–1.35，超过一个完整判决门限）。按真实交付几何重建后
（`command_panel_layout = "center_padded"`、`phase_gain = 1.0`、`registration_scale = 1.37`），
同一批 9 个实测帧复现到 mean corr **0.966–0.974**（生产 2 px 网格 0.9662、零相位 0.9651），
「相位响应过强 4×」降级为现象描述。同时确认 6 轮被拒候选是**同一候选的数值抖动副本**

…（正文截断，完整证据见来源报告）

## F-20261127-08 4.2 0.5 ms 曝光饱和污染

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[time_to_target_report_20261127.md](../../../shape_trials/time_to_target_20261127/time_to_target_report_20261127.md)
- **设备任务启动脚本**：`scripts/slm/time_to_target_matrix_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-16, T-shapetrials-05, T-shapetrials-08, T-shapetrials-21

`model_base`/`anchored_base` 使用 0.5 ms 初始曝光，实测帧分别有 253/310 个 4095 饱和像元（总计 1489/2296）。饱和像元稀释暗底，使这两个变体 min CV（1.29–1.35）**低于** 0.08 ms 矩阵变体（1.67–1.73），但这是饱和伪影而非真实整形能力差异。**矩阵变体（0.08 ms）饱和像元为 0，是本轮可靠的主比较。**

## F-20261127-07 2.3 设备占用报告

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[time_to_target_report_20261127.md](../../../shape_trials/time_to_target_20261127/time_to_target_report_20261127.md)
- **设备任务启动脚本**：`scripts/slm/time_to_target_matrix_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-21, T-shapetrials-05, T-shapetrials-08, T-shapetrials-16

| 时段 | 设备 | 状态 |
|------|------|------|
| 09:50–10:17 | SLM #1 + CCD | 两基准变体（model_base、anchored_base），正常释放 |
| 10:31–10:46 | SLM #1 + CCD | 六变体矩阵串行，全部退出码 0，末变体 10:45:55 正常释放 |
| 11:18:56–11:19:58 | SLM #1 + CCD | 随机起步验证 R1，exit 0，正常释放 |
| 11:23:20–11:25:42 | SLM #1 + CCD | 400 px / 0.08 ms 控制变体，exit 0，正常释放 |
| 11:29:02–11:31:22 | SLM #1 + CCD | 400 px / 0.5 ms 控制变体，exit 0，正常释放 |
| 15:50:00–15:52:14 | SLM #1 + CCD | origin 重采前置光路门禁，`verdict=ok`、exit 0，正常释放 |
| 15:56:14–15:58:32 | SLM #1 + CCD | origin 修复后重采 R1，exit 0、161.9 s，正常释放 |
| 15:58:32 后 | 全部 | 已释放，无同类残留进程；**当前设备空闲**。全程未占激光 |

冷却期间的"残留进程"告警来自矩阵父进程自身（执行器），子脚本每次均记录 `release SLM #1 and camera daheng`，设备实际已正常释放。

## F-20261127-06 摘要

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[time_to_target_report_20261127.md](../../../shape_trials/time_to_target_20261127/time_to_target_report_20261127.md)
- **设备任务启动脚本**：`scripts/slm/time_to_target_matrix_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-05, T-shapetrials-16, T-shapetrials-21

本报告在 2026-11-27 实验实测了**正向（模型）/逆向（实测锚定）两个变体**在不同**采集方式**（frames/settle-s/check-every）与**冻结策略**（checkpoint + phase-rms-cap）下达到整形指标的时间。共完成 **8 变体**（2 基准 + 6 矩阵），全部退出码 0，设备正常释放。

**核心结论**：

1. **所有 8 变体均未达到接收阈值 CV≤0.10，也未达到历史最佳 CV 0.529**（0.529 后经复算认定为低 SNR 伪指标，见第 10 点）；全部因 `stall_5_blocks_no_0.005_improve` 提前终止，实测核心 CV 停在 **1.29–1.73** 区间。
2. **历史中位 CV 1.8796 在首块即被越过**：平场基线 CV ≈ 1.84，已低于 1.8796。该目标对当前 61 px 方框口径过于宽松，**不能作为整形加速的有效判据**；本报告同时给出 accepted 0.10 口径并说明其来源。
3. **0.08 ms 曝光矩阵变体饱和像元为 0**，采集质量可靠；两基准变体（0.5 ms）分别有 253/310 个 4095 饱和像元，其较低 CV（1.29–1.35）受饱和污染，**不可与矩阵变体直接比较**。
4. **逆向锚定变体在相同采集下实测 CV 略低于物理预测模型变体**（A1: 1.668 vs 1.718；A2: 1.670 vs 1.727；A3: 1.672 vs 1.724），但两方向均困于同一盆地，差异不构成方向性优势。
5. **补充的随机起步单变体 R1 证伪了"起步是瓶颈"的假设**：在 61 px 口径、0.08 ms 曝光下完整复现历史最优起步配置（RMS 1.5 / lr 0.05 / cap 0.5），实测 CV 仅 1.608→**1.595**（110 步停滞），而模型 CV 已到 0.043（残差 37×）。
6. **400 px 控制变体进一步定位了历史结果不可复现的原因**：用完全相同的历史配方（400 px、随机起步 RMS 1.5、lr 0.05、cap 0.5、同一 driver / checkpoint）在今日设备上重跑，0.08 ms 曝光 min CV **1.640**，0.5 ms 曝光 min CV **4.897**，均未复现历史的 0.529。因此瓶颈不是 61 px 口径，而是**历史配置与今日设备状态之间的失配**。

…（正文截断，完整证据见来源报告）

## F-20261127-05 第 5 项独立验证：第 2 轮（`fit_full_2`，加学 PSF）仍未通过

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：19
- **证据来源**：标题信号
- **来源报告**：[b_model_refit_plan_20261127.md](../../../shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md)
- **设备任务启动脚本**：`scripts/slm/validate_b_model_refit_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-01

PSF sigma 仅由 calibration 零相位帧估计（新脚本 `scripts/slm/estimate_zero_phase_sigma_20261127.py`，产物 `zero_phase_sigma_20261127.json`）：`reference_start` σ_iso=6.993、`reference_end` σ_iso=6.822 CCD px，合并 `--psf-sigma-init=6.908`；`--psf-sigma-max=12` 留余量避免优化器贴边，train/validation 均未参与选参。

| 判据 | fit_full_1 | fit_full_2 | 裁定 |
|---|---|---|---|
| 1 零相位框内峰值相对误差 | +157.7% / +90.1% | **+44.1%**（ref_start；ref_end +6.3%） | **FAIL**（门限 20%） |
| 2 去背景峰值 | 比 1.059 / ρ=0.943 | 比 0.632 / ρ=1.000 | PASS |
| 3 形态 | 0.756 / 0.847 | 0.954 / 0.978 | PASS |
| 4 能量重分配 | 0.926 / 0.994 | 0.909 / 0.994 | PASS |
| 5 方向相关 | 1.000 | 1.000 | PASS |

**总判定仍为 `b_passed = False`（4/5）。** 拟合：同一 fit.py（sha256 `0bab49…` 未变），`--adaptation full --learn-psf`，exit 0、selected iteration 100、train loss 0.0962、学到 `sigma_ccd_px=5.0566`（未贴上界）；产物 `b_validation_20261127_fit2.json`。

判据 1 剩余偏差诊断（`reference_start`）：峰值比 2557.3/1774.7=1.441，FWHM 比 7/8=0.875 采样点，窗内平均能量比 1.062；而 `reference_end` 峰值比仅 1.063。**两帧曝光只差约 4%，实测峰值按单位曝光归一化后却差约 35%，模型两帧自洽（约 3.7%）** → 更像采集/记录侧问题（功率漂移或曝光记录不一致），不是 PSF 宽度/增益残余。已停止调参（避免 validation 调参），转离线诊断；若无法离线裁定，将给出最小重采方案并先请用户授权，不自行占设备。

## F-20261127-04 第 5 项独立验证：第 1 轮（`fit_full_1`）未通过

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：19
- **证据来源**：标题信号
- **来源报告**：[b_model_refit_plan_20261127.md](../../../shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md)
- **设备任务启动脚本**：`scripts/slm/validate_b_model_refit_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-01

验证脚本：`scripts/slm/validate_b_model_refit_20261127.py`（新建、纯离线）；产物：`data/debug/model_refit_20261127/b_validation_20261127.json`。

| 判据 | 阈值 | 实测 | 裁定 |
|---|---|---|---|
| 1 零相位 61 px 框内峰值相对误差 | ≤ 20% | `reference_start` 模型 4572.9 vs 实测 1774.7（+157.7%）；`reference_end` 4743.6 vs 2495.7（+90.1%） | **FAIL** |
| 2 未参与拟合相位去背景峰值 | 比值 [0.5,2]、Spearman ρ≥0.7 | 几何均值比 1.059；ρ=0.943 | PASS |
| 3 空间形态（Pearson / 归一化剖面） | 中位 ≥0.5 | 0.756 / 0.847 | PASS |
| 4 能量重分配趋势 | 趋势 Pearson ≥0.5、平均比值 [0.5,2] | 0.926 / 0.994 | PASS |
| 5 signed-probe 方向相关 | 中位 ≥0.5 | 8 ramp 余弦中位 1.000 | PASS |

**总判定：4/5 通过，`b_passed = False`（计划要求 5/5 全满足）。**

根因诊断：拟合前 checkpoint 的 `sigma_ccd_px = 0.0`（冻结为「无模糊」），重拟合也未学习 PSF → 模型零相位 PSF FWHM 约 5 采样点、实测约 8 采样点，模型光斑偏窄偏高；同窗平均能量比仅 1.14 / 1.03，说明是 **PSF 宽度未拟合**，不是整体增益爆炸。脚本额外自检：对 12 个参与拟合相位，其预测与 `fit_full_1/iteration_0078.npz` 逐点最大绝对差 = 0.0，证明验证口径与拟合产物完全一致。

> 后续动作（第 2 轮）：`fit.py` 已内建 `--learn-psf / --psf-sigma-init / --psf-sigma-max`，PSF sigma 只从 calibration 零相位帧估计，不碰 validation。重拟合到新目录 `fit_full_2` 后按同一脚本复验；若判据 1 仍失败则停止调参，交给主 agent 决策（降级 C）。

## F-20261127-03 关键坑：manifest 缺 `full_scale`

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[b_model_refit_plan_20261127.md](../../../shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md)
- **设备任务启动脚本**：`scripts/slm/validate_b_model_refit_20261127.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-11

`fit.valid()` 对无 `full_scale` 的 manifest 行按 8-bit 满量程 255 判定峰值，12-bit 帧（峰值 ~1800–2900）全部被判无效，报 `ValueError: both ramp axes required`。修法：派生目录补 `full_scale=4095`，**不改 `capture.py`**（他人在改的共享文件）；原始 capture 目录保持不动。

## F-20261127-02 6.1 实验前后必须报告

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[s1f_jitter_attribution_prep_20261127.md](../../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-04

- 占用设备：SLM #1（`video_mode=0`）、Daheng cam0；**不操作激光、不采 dark、不并行占用**。
- 采集期间**不判读**，判读全部离线。
- 释放：以 `released.json.closed_normally == true` 与 `summary.json.status == "ok"` 为准；背对背 open/close 冷却 ≥ 200 s。
- 异常中止：饱和计数 > 0 即中止；`NativeCommandError` 若来自 loguru stderr 不是真实错误，以退出码与 `summary.status` 为准。

---

## F-20261127-01 5. 离线门禁结果

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[s1f_jitter_attribution_prep_20261127.md](../../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-04

| 门禁项 | 命令 | 结果 | 退出码 |
|---|---|---|---|
| 采集脚本定向测试 | `pytest tests/.../test_s1f_jitter_attribution_capture_20261127.py -q --import-mode=importlib` | 10 passed | 0 |
| 判读脚本定向测试 | `pytest tests/.../test_s1f_jitter_attribution_judge_20261127.py -q --import-mode=importlib` | 25 passed | 0 |
| 两文件合并复跑 | 上述两文件同批 | 35 passed | 0 |
| ruff | `ruff check` 四个新 `.py` | All checks passed | 0 |
| BOM 约定 | 四个新 `.py` 首字节均非 `EF BB BF` | 无 BOM | 0 |
| 术语门禁 | `term_unify_20261016.py --dry-run` 过滤 `s1f` | 本线 0 命中 | 0 |
| 计划模式只读 | 无参数运行采集脚本 | 打印 plan、零目录、零设备锁 | 0 |

**计划模式实测关键值**：`n_frames_expected=96`、`n_writes_expected=28`、`frozen_h_physical_sha256=7276d9da3b2a5ea536d56ea944adcfdcb38c98ad1dd01c1433d1b2219ac8218e`、首帧 `flat_head@write_index 0`、末帧 `flat_tail@write_index 27`、变体 A 的 `write_index` 唯一为 1。

> 仓库级 `test_conventions.py` 仍有 10 项失败，全部指向**他车道**正在改/未跟踪的文件（`.slim/`、`AGENTS.md` 链接、`src/` blind-except 棘轮、缺失的 `tests/.../test_drift_feedback.py` 等），**无 `s1f` 命中**；本线新增文件不在其 offender 列表内。

---

## F-20261126-01 4. 门禁结果（离线）

- **日期**：2026-11-26　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[s1e_postfix_offline_prep_20261126.md](../../../shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md)
- **设备任务启动脚本**：`scripts/slm/s1e_same_bytes_probe_judge_20261126.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-07

| 门禁 | 结果 |
|---|---|
| 定向 pytest（守卫 + 修复后采集 + 冻结采集 + driver）| **42 passed / 24.90 s** |
| ruff check（4 本线文件）| `All checks passed!`（EXIT=0）|
| BOM | 4 文件全 `no-BOM` |
| 采集计划模式 | 12 pattern / 24 frame；H phys `7276d9da…`、pre-guard `b98be9a6…`、B `c8d937ce…`；阈值与冻结一致 |
| 冻结 blob | capture `640d85c6…`、test `80de251d…`，`git diff HEAD` 为空 |
| 术语 `--check` | 本线文件不在漂移清单；仓库 60 文件/1024 行为他车道基线 |

## F-20261120-04 命令与退出码

- **日期**：2026-11-20　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_phase_matrix_20261120.md](../../../shape_trials/target_phase_matrix_20261120.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_matrix_20261120.py`
- **关联排障条目**：T-shapetrials-12

工作目录：`D:\Projects\TIFO\AO-shaping`；生成命令使用环境 `PYTHONPATH=src;libs;libs/OOPAO;.`。

| 命令 | 最终 exit code | 结果 |
|---|---:|---|
| `python scripts/slm/target_phase_matrix_20261120.py --out data/debug/slm_transfer/dyn_phase_matrix_20261120` | 0 | 48 条计划全部完成 |
| `pytest tests/ao_shaping/scripts/test_target_phase_matrix_20261120.py -q` | 0 | 7 passed in 31.02s |
| `python -m ruff check scripts/slm/target_phase_matrix_20261120.py tests/ao_shaping/scripts/test_target_phase_matrix_20261120.py` | 0 | All checks passed |
| `graphify update .` | 0 | 图已更新；pyproject.toml zero-node warning 不影响测试 |

前两次后台 shell 分别报告 `-1` 和 `4294967295`，未作为成功验证。第二次 shell 退出后其 Python 子进程仍在运行，后显式终止本任务子进程树，再以前台同一生成命令按已有 manifest 续跑成功。最终运行日志：`C:\Users\zhangh\AppData\Local\Temp\opencode\matrix_final_20261120.log`。

## F-20261120-03 命令与校验

- **日期**：2026-11-20　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[speed_decouple_capture_20261120.md](../../../shape_trials/speed_decouple_capture_20261120.md)
- **设备任务启动脚本**：`scripts/slm/dynamic_shaping_capture_20261120.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-09, T-shapetrials-44

工作目录 `D:\Projects\TIFO\AO-shaping`，Python 为项目 `.venv`。

| 命令 | exit code | 结果 |
|---|---:|---|
| `pytest tests/ao_shaping/scripts/test_target_phase_matrix_20261120.py tests/ao_shaping/scripts/test_dynamic_shaping_capture_plan_20261120.py tests/ao_shaping/scripts/test_dynamic_shaping_capture_20261120.py -q` | 0 | 19 passed |
| `ruff check scripts/slm/dynamic_shaping_capture_20261120.py tests/ao_shaping/scripts/test_dynamic_shaping_capture_plan_20261120.py` | 0 | All checks passed |
| `pytest tests/ao_shaping/scripts/test_dynamic_shaping_capture_plan_20261120.py tests/ao_shaping/scripts/test_dynamic_shaping_capture_20261120.py -q`（修复后） | 0 | 13 passed in 6.23s |
| plan-only（新目录 `--out ..._v2`，不执行 `--execute`） | 0 | `transitions=30 total_frames=1530 expected_total_duration_s=156.000`，输出目录未创建 |
| T4 修复后 `--execute ..._v2` | 0 | 30 条 `ok`，无错误日志，设备正常关闭 |

## F-20261120-02 状态与原始帧

- **日期**：2026-11-20　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[speed_decouple_capture_20261120.md](../../../shape_trials/speed_decouple_capture_20261120.md)
- **设备任务启动脚本**：`scripts/slm/dynamic_shaping_capture_20261120.py`（正文推断）
- **关联排障条目**：T-shapetrials-44, T-shapetrials-09, T-shapetrials-12

| 指标 | 结果 |
|---|---|
| transition 总数 | 30（24 GS + 6 model 诊断） |
| `status` | 30/30 `ok`，`error=null` |
| `frames.npy` 数量 | 30 |
| 每帧 shape / dtype | `(52, 1944, 2592)` / `uint16`，全部非空 |
| `frames_meta.json` | `shape=[1944,2592]`，`exposure_ms=0.08`，`effective_full_scale=4095.0` |
| 末帧 `progress_t` | 30/30 精确 `1.0`（终点相位逐码精确） |
| 错误日志 | 无 ERROR / Exception / Traceback / abort |

GS 的 24 条覆盖 `square/circle/triangle/star/rectangle/annular` × `200/500/1000/1500` CCD px；model 的 6 条为 `square/circle/triangle/star/rectangle/annular` 的 `size=200` 诊断相位（500/1000/1500 因模型可用半径 `245.35 CCD px` 与 FFT 窗 `±253.35 CCD px` 不可表示而未生成）。

## F-20261120-01 采集结果

- **日期**：2026-11-20　**状态**：未标注　**证据密度**：29
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[speed_decouple_capture_20261120.md](../../../shape_trials/speed_decouple_capture_20261120.md)
- **设备任务启动脚本**：`scripts/slm/dynamic_shaping_capture_20261120.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-12, T-shapetrials-44

### 状态与原始帧

| 指标 | 结果 |
|---|---|
| transition 总数 | 30（24 GS + 6 model 诊断） |
| `status` | 30/30 `ok`，`error=null` |
| `frames.npy` 数量 | 30 |
| 每帧 shape / dtype | `(52, 1944, 2592)` / `uint16`，全部非空 |
| `frames_meta.json` | `shape=[1944,2592]`，`exposure_ms=0.08`，`effective_full_scale=4095.0` |
| 末帧 `progress_t` | 30/30 精确 `1.0`（终点相位逐码精确） |
| 错误日志 | 无 ERROR / Exception / Traceback / abort |

GS 的 24 条覆盖 `square/circle/triangle/star/rectangle/annular` × `200/500/1000/1500` CCD px；model 的 6 条为 `square/circle/triangle/star/rectangle/annular` 的 `size=200` 诊断相位（500/1000/1500 因模型可用半径 `245.35 CCD px` 与 FFT 窗 `±253.35 CCD px` 不可表示而未生成）。

### 节拍与瓶颈（关键指标）

| 指标 | min | 中位 | max | 均值 |
|---|---:|---:|---:|---:|
| 实下发帧数/条 | 12 | 13 | 14 | 12.97 |
| 实测 fps | 2.196 | 2.284 | 2.542 | 2.319 |
| 每条耗时 / s | 5.425 | 5.611 | 5.773 | 5.590 |
| SLM 写入+换槽间隔 / s | 0.218 | 0.312 | 0.562 | 0.346 |
| CCD 曝光+读出间隔 / s | 0.023 | 0.075 | 0.126 | 0.076 |
| LCOS 像素翻转等待 / s | 0.0000 | 0.0078 | 0.0121 | 0.0078 |

按组：GS 24 条 fps 中位 `2.284`、下发中位 `13` 帧、耗时中位 `5.611 s`；model 6 条 fps 中位 `2.284`、下发中位 `13` 帧、耗时中位 `5.586 s`。两组节拍一致，说明瓶颈是设备路径而非目标类型。


…（正文截断，完整证据见来源报告）

## F-20261118-08 measured-vs-target 强度 RMSE：已实现算法与阈值边界

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[target_shape_ccd_acceptance_plan_20261118.md](../../../shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md)
- **设备任务启动脚本**：`scripts/slm/validate_transfer_shapes_hardware.py`（正文推断）
- **关联排障条目**：T-shapetrials-17

- **比较对象**：整窗的实测强度分布 vs 目标强度分布（不是预测 vs 实测）。目标须在**与实测同采样窗/同像素 grid** 上给出；`target_intensity_rmse` 在形状不一致时抛 `ValueError`，绝不静默评分。现场须在冻结阶段固定 target 的像素坐标、尺寸、mask 与窗口，见 §4。
- **归一化**：两侧各自按**整窗**和归一化后再相减（不是只在目标支撑内）。因此 laser 功率、曝光、相机增益从指标中消去；落在目标外的光会计入距离，并单列为 `energy_fraction`，"形状对但位置错"无法被单一数字掩盖。
- **背景处理**：`floor` 为当次同曝光实测的暗场+杂散背景估计，先减去、负值截 0，再做归一化。值来自本次 run，执行前冻结；不得沿用历史曝光/背景。
- **输出字段**（冻结契约 `TARGET_INTENSITY_KEYS`）：`rmse`（单位-sum 归一化强度的每像素 RMS）、`rel_l2 = ||m-t|| / ||t||`（跨 grid 可比的头条指标）、`energy_fraction`、`pixels`。任一侧无能量时三者均为 `None`（与 `cv=None` 同约定：无信号不得读成"完美匹配"）。
- **失败阈值边界**：阈值数值**待现场预注册**（§4），不在本离线阶段编造。通过条件须同时满足 `rel_l2 <= 预设上限` 与 `energy_fraction >= 预设下限`，两者都在冻结的背景 floor 与固定窗上计算；`None` 结果一律判不通过/不确定，绝不判通过。阈值不得用产生它的同一批数据事后选取；冻结后只在最终 CCD 测试上评分一次。
- **不可替代**：任何模型 loss / 前向预测指标（含 refit-forward）都不构成该 RMSE，也不得覆盖它。

## F-20261118-07 6. 退化行（relative L2 变差，共 11）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：25
- **证据来源**：标题信号
- **来源报告**：[fit_compare_m3_z21_20261118.md](../../../shape_trials/physical_refine/fit_compare_m3_z21_20261118.md)
- **设备任务启动脚本**：`scripts/slm/compare_transfer_fit_runs.py`
- **关联排障条目**：T-shapetrials-22

| label | split | family | ΔrL2 | Δcorr |
| --- | --- | --- | --- | --- |
| `rtrain_016_smooth` | train | smooth | +0.1512 | -0.1150 |
| `rtrain_015_zernike` | train | zernike | +0.1060 | -0.0129 |
| `rtrain_013_smooth` | train | smooth | +0.0648 | -0.0527 |
| `rtrain_010_smooth` | train | smooth | +0.0611 | -0.0259 |
| `rtrain_012_zernike` | train | zernike | +0.0401 | -0.0090 |
| `rtrain_002_bandlimited` | train | bandlimited | +0.0400 | -0.1379 |
| `rtrain_007_smooth` | train | smooth | +0.0273 | -0.0603 |
| `rtrain_017_bandlimited` | train | bandlimited | +0.0183 | -0.0804 |
| `rtrain_022_smooth` | train | smooth | +0.0139 | -0.0385 |
| `holdout_006_smooth` | test | smooth | +0.0078 | +0.0232 |
| `rtrain_023_bandlimited` | train | bandlimited | +0.0034 | -0.0765 |

> 说明：本表只说明同一批实测数据上「预测指标」的变化，不构成光束整形验收。目标形状仍需固定曝光/掩膜下的独立 CCD 配对测量与精确相位重放。

## F-20261118-06 6. 退化行（relative L2 变差，共 52）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：34
- **证据来源**：标题信号
- **来源报告**：[fit_compare_m3_z11_vs_z21_20261118.md](../../../shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md)
- **设备任务启动脚本**：`scripts/slm/compare_transfer_fit_runs.py`
- **关联排障条目**：T-shapetrials-22

| label | split | family | ΔrL2 | Δcorr |
| --- | --- | --- | --- | --- |
| `rtrain_010_smooth` | train | smooth | +0.0852 | -0.0557 |
| `rtrain_009_zernike` | train | zernike | +0.0825 | -0.0345 |
| `ztrain_009_Z8_-0.10` | train | Z8 -0.10 | +0.0533 | -0.0142 |
| `holdout_000_smooth` | test | smooth | +0.0533 | -0.0278 |
| `holdout_009_smooth` | test | smooth | +0.0491 | -0.0197 |
| `ztrain_019_Z5_-0.20` | train | Z5 -0.20 | +0.0468 | -0.0142 |
| `ztrain_013_Z10_-0.10` | train | Z10 -0.10 | +0.0464 | -0.0112 |
| `ztrain_003_Z5_-0.10` | train | Z5 -0.10 | +0.0463 | -0.0121 |
| `ztrain_029_Z10_-0.20` | train | Z10 -0.20 | +0.0458 | -0.0128 |
| `rtrain_018_zernike` | train | zernike | +0.0416 | -0.0106 |
| `ztrain_022_Z7_+0.20` | train | Z7 +0.20 | +0.0405 | -0.0106 |
| `ztrain_025_Z8_-0.20` | train | Z8 -0.20 | +0.0404 | -0.0129 |
| `holdout_002_zernike` | test | zernike | +0.0390 | -0.0137 |
| `rtrain_013_smooth` | train | smooth | +0.0388 | -0.0241 |
| `ztrain_021_Z6_-0.20` | train | Z6 -0.20 | +0.0365 | -0.0085 |
| `ztrain_017_Z4_-0.20` | train | Z4 -0.20 | +0.0329 | -0.0093 |
| `ztrain_011_Z9_-0.10` | train | Z9 -0.10 | +0.0321 | -0.0068 |
| `ztrain_030_Z11_+0.20` | train | Z11 +0.20 | +0.0309 | -0.0083 |
| `ztrain_020_Z6_+0.20` | train | Z6 +0.20 | +0.0301 | -0.0083 |
| `ztrain_026_Z9_+0.20` | train | Z9 +0.20 | +0.0281 | -0.0081 |

…（正文截断，完整证据见来源报告）

## F-20261118-05 6. 退化行（relative L2 变差，共 10）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：24
- **证据来源**：标题信号
- **来源报告**：[fit_compare_m3_20261118.md](../../../shape_trials/physical_refine/fit_compare_m3_20261118.md)
- **设备任务启动脚本**：`scripts/slm/compare_transfer_fit_runs.py`
- **关联排障条目**：T-shapetrials-22

| label | split | family | ΔrL2 | Δcorr |
| --- | --- | --- | --- | --- |
| `rtrain_015_zernike` | train | zernike | +0.1869 | -0.0148 |
| `rtrain_016_smooth` | train | smooth | +0.1528 | -0.1196 |
| `rtrain_007_smooth` | train | smooth | +0.0433 | -0.0799 |
| `rtrain_022_smooth` | train | smooth | +0.0295 | -0.0630 |
| `rtrain_013_smooth` | train | smooth | +0.0261 | -0.0287 |
| `rtrain_002_bandlimited` | train | bandlimited | +0.0241 | -0.1069 |
| `rtrain_012_zernike` | train | zernike | +0.0234 | +0.0004 |
| `holdout_006_smooth` | test | smooth | +0.0171 | +0.0082 |
| `rtrain_017_bandlimited` | train | bandlimited | +0.0089 | -0.0756 |
| `rtrain_023_bandlimited` | train | bandlimited | +0.0017 | -0.0741 |

> 说明：本表只说明同一批实测数据上「预测指标」的变化，不构成光束整形验收。目标形状仍需固定曝光/掩膜下的独立 CCD 配对测量与精确相位重放。

## F-20261118-04 异常与失败记录

- **日期**：2026-11-18　**状态**：已修复　**证据密度**：8
- **证据来源**：标题信号
- **来源报告**：[offline_refit_20261118_freshep.md](../../../shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md)
- **设备任务启动脚本**：`scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-07

1. **文件系统陈旧快照（外部异常，已绕过）**：方向驱动最初用 importlib 加载 `scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`，两次运行（均 exit 1）在脚本进程内读到旧版本内容（sha256 `d95bc7b6...`，无 `pair_rows` → `AttributeError`），而 `Get-FileHash` 与单独 `python -c` 检查读到的是当前版本（sha256 `BF1517E6...`，含 `pair_rows`）；文件 mtime（2026-11-18 10:18:00）与大小（9714 B）未变。怀疑 FS 层（过滤驱动/同步/杀毒）间歇性提供旧快照。处置：将 gate 脚本的 `CROP/MODES/_AMP/pair_rows/build_forward/crop` 逐字内联进驱动（附来源行号注释），运行时只读一次 gate 文件 sha256 作 provenance（记录值 `bf1517e6...`，与 Get-FileHash 一致）；最终运行 exit 0。
2. **本驱动排除掩码 bug（内部缺陷，已修复并重跑）**：amp=0.10 帧的排除条件写成 `"_0.10" in label`，而实际 label 结尾是 `+0.10`，导致"排除 ztrain_014"的 23 行中心与 n=14 强度统计实际未排除（两值相同，n 均显示 15）。修复为 `label.endswith("+0.10")` 后重跑两个驱动（均 exit 0）：23 行中心仍为 (1226.0, 1106.0)（中心确实不敏感，为真实结果），n=14 强度统计与 n=15 差异 <0.01。
3. 无其他设备/数据异常；amp=0.10 数据缺失的根因见"数据与完整性"（Santec -10032）。

## F-20261118-03 2) 绝对强度门（3 候选 × 零步回放；exit 0；日志 intensity_run.log）

- **日期**：2026-11-18　**状态**：已修复　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[offline_refit_20261118_freshep.md](../../../shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md)
- **设备任务启动脚本**：`scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-07

.venv/Scripts/python.exe data\debug\offline_refit_20261118_freshep\eval_intensity_zero_step_20261118.py
```

两次最终运行退出码均为 0。

## 异常与失败记录

1. **文件系统陈旧快照（外部异常，已绕过）**：方向驱动最初用 importlib 加载 `scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`，两次运行（均 exit 1）在脚本进程内读到旧版本内容（sha256 `d95bc7b6...`，无 `pair_rows` → `AttributeError`），而 `Get-FileHash` 与单独 `python -c` 检查读到的是当前版本（sha256 `BF1517E6...`，含 `pair_rows`）；文件 mtime（2026-11-18 10:18:00）与大小（9714 B）未变。怀疑 FS 层（过滤驱动/同步/杀毒）间歇性提供旧快照。处置：将 gate 脚本的 `CROP/MODES/_AMP/pair_rows/build_forward/crop` 逐字内联进驱动（附来源行号注释），运行时只读一次 gate 文件 sha256 作 provenance（记录值 `bf1517e6...`，与 Get-FileHash 一致）；最终运行 exit 0。
2. **本驱动排除掩码 bug（内部缺陷，已修复并重跑）**：amp=0.10 帧的排除条件写成 `"_0.10" in label`，而实际 label 结尾是 `+0.10`，导致"排除 ztrain_014"的 23 行中心与 n=14 强度统计实际未排除（两值相同，n 均显示 15）。修复为 `label.endswith("+0.10")` 后重跑两个驱动（均 exit 0）：23 行中心仍为 (1226.0, 1106.0)（中心确实不敏感，为真实结果），n=14 强度统计与 n=15 差异 <0.01。
3. 无其他设备/数据异常；amp=0.10 数据缺失的根因见"数据与完整性"（Santec -10032）。

## F-20261118-02 4.1 排除项（按"失败集合移动、通过数封顶"读法）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：22
- **证据来源**：标题信号
- **来源报告**：[offline_refit_20261118_freshep.md](../../../shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md)
- **设备任务启动脚本**：`scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-07

| 检验 | 驱动脚本（sha256 前 8） | 结果 | 排除/保留 |
|---|---|---|---|
| 14 参数块消融 + 7 残差留一 | `ablate_direction_failure_20261118.py`（`dd00775c`） | 21 变体无一超过 5/7；`v01_no_residual` 5/7 但 Z11 .222；`v07_m3_origin`/`v08_m3_optical` 把相关打到 ~0 | 残差与光学块单块替换均无解 |
| 噪声预算 | `noise_budget_direction_20261118.py`（`6d37d7f8`） | 逐模式 SNR 2.26–5.04，噪声相关上限 0.914–0.981，全部远高于实测相关 | **排除噪声主导** |
| 差分形态 | 内联分析（见当日 notes） | Z5/Z7/Z8/Z9/Z10 实测差分 68–84% 能量由质心平移解释；Z6 仅 9%、Z11 0% | 定位到"平移 vs 细结构"两类模式 |
| 模型×实测 7×7 交叉匹配 | `cross_mode_match_20261118.py`（`e972edef`） | 对角线 6/7 行占优；无 sina/cos 整体互换；仅弱 Z7↔Z9（+0.50） | **排除索引错位** |
| 相位全局标尺 s 扫描 | `scale_sweep_20261118.py`（`6f7000cf`） | Pearson 对标尺完全不敏感：fit11 恒 4/7、零残差恒 5/7，s=0.5→24 相关变化 <0.02 | **排除幅值/灵敏度标尺** |
| 相机窗口 128→512 px | `window_sweep_20261118.py`（`0317794a`） | 128 是最好档（fit11 4/7、零残差 5/7），加宽单调恶化到 3/7、med 0.40；实测跨模式共线度 0.455→0.289 | **排除"核心窗导致共线"**（128 恰是 fit span） |
| 相机模糊 sigma_ccd_px 0→8 | `sigma_sweep_20261118.py`（`ca1ceec4`） | fit11 恒 4/7；零残差恒 5/7（Z7 .306→.428、Z11 .222→.280，但未过 0.50） | 细结构衰减有改善，不足以过门 |
| 离焦 defocus -0.009→0.18 | `defocus_sweep_20261118.py`（`daabdaa9`） | 11 档内通过数封顶 4/7（fit11）/5/7（零残差），只是失败集合换人；Z7 模型预测平移恒 ~0.10 px（实测 1.04 px），直到 d=0.18 才 0.30 px | **排除离焦标尺**（已验证 M3 的 +0.0309 也救不回 Z7） |


…（正文截断，完整证据见来源报告）

## F-20261118-01 4. 失败机制归因：主导响应轴符号错配（本轮新增，2026-11-18 晚）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：21
- **证据来源**：标题信号
- **来源报告**：[offline_refit_20261118_freshep.md](../../../shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md)
- **设备任务启动脚本**：`scripts/slm/direction_fresh_checkpoint_zernike_20261118.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-07

在 §1–§3 给出"没有 checkpoint 过双门"之后，本轮进一步用**离线消融 + 五个外生参数扫描 + 响应空间秩诊断**定位根因，结论是：方向门失败不是某个自由参数没调好，而是 11/18 fit 的**主导响应轴在 Z6/Z7/Z9 三档与实测反号**。全部脚本只读归档 npz，未占用设备。

### 4.1 排除项（按"失败集合移动、通过数封顶"读法）

| 检验 | 驱动脚本（sha256 前 8） | 结果 | 排除/保留 |
|---|---|---|---|
| 14 参数块消融 + 7 残差留一 | `ablate_direction_failure_20261118.py`（`dd00775c`） | 21 变体无一超过 5/7；`v01_no_residual` 5/7 但 Z11 .222；`v07_m3_origin`/`v08_m3_optical` 把相关打到 ~0 | 残差与光学块单块替换均无解 |
| 噪声预算 | `noise_budget_direction_20261118.py`（`6d37d7f8`） | 逐模式 SNR 2.26–5.04，噪声相关上限 0.914–0.981，全部远高于实测相关 | **排除噪声主导** |
| 差分形态 | 内联分析（见当日 notes） | Z5/Z7/Z8/Z9/Z10 实测差分 68–84% 能量由质心平移解释；Z6 仅 9%、Z11 0% | 定位到"平移 vs 细结构"两类模式 |
| 模型×实测 7×7 交叉匹配 | `cross_mode_match_20261118.py`（`e972edef`） | 对角线 6/7 行占优；无 sina/cos 整体互换；仅弱 Z7↔Z9（+0.50） | **排除索引错位** |
| 相位全局标尺 s 扫描 | `scale_sweep_20261118.py`（`6f7000cf`） | Pearson 对标尺完全不敏感：fit11 恒 4/7、零残差恒 5/7，s=0.5→24 相关变化 <0.02 | **排除幅值/灵敏度标尺** |
| 相机窗口 128→512 px | `window_sweep_20261118.py`（`0317794a`） | 128 是最好档（fit11 4/7、零残差 5/7），加宽单调恶化到 3/7、med 0.40；实测跨模式共线度 0.455→0.289 | **排除"核心窗导致共线"**（128 恰是 fit span） |
| 相机模糊 sigma_ccd_px 0→8 | `sigma_sweep_20261118.py`（`ca1ceec4`） | fit11 恒 4/7；零残差恒 5/7（Z7 .306→.428、Z11 .222→.280，但未过 0.50） | 细结构衰减有改善，不足以过门 |

…（正文截断，完整证据见来源报告）

## F-20261117-01 1. 改了什么

- **日期**：2026-11-17　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[candidate_parallelism_20261117.md](../../../shape_trials/candidate_parallelism_20261117.md)
- **设备任务启动脚本**：`src/ao_shaping/algorithm/signal_processing/differentiable_shaping.py`（正文推断）
- **关联排障条目**：待归纳

| 项 | 内容 |
| --- | --- |
| 新参数 | `train_beam_shaping(..., n_candidates: int = 8)` |
| 语义 | 每次迭代用**一次**批量前向 + 一次反向同时优化 K 个候选；每步上报最优候选损失，最终返回损失最小候选 |
| 候选起点 | `initial_phase=None` → 每候选独立 `0.1·randn`；显式给出 → 每候选在其上叠加 `0.1·randn` 微扰（保留多样性） |
| 校验 | `n_candidates < 1` 抛 `ValueError`；非 `adam` 自动回退为 1（L-BFGS 线搜索会混用 K 个候选梯度） |
| 兼容 | `n_candidates=1` 与历史单候选路径**逐位一致** |

为让批量真正成立所需的两处改动：

1. `_build_forward` 的 `fftshift` 默认全维 → `dim=(-2, -1)`。对 2D 输入逐位不变，批量下
   不再错误地平移候选维。
2. 「可微传播」一节拆到新模块 `differentiable_propagation.py`（189 行），父模块顶部显式
   re-export，对外导入面不变。目的是在 800 行棘轮下完成本次功能而不放松门禁
   （`differentiable_shaping.py` 拆后 791 行）。`angular_spectrum_propagate_torch` 的维度
   校验由 `ndim != 2` 放宽为 `ndim < 2`，以支持 `(K, H, W)`。

`differentiable_objective.py` 新增 `total_loss_per_candidate`：逐候选调用 `total_loss`，
返回 `(K,)`；`K=1` 时 `per.sum()` 与 `total_loss` 逐位相同。

## F-20261109-01 4. 使用纪律

- **日期**：2026-11-09　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[optical_path_status_20261109.md](../../../shape_trials/optical_path_status_20261109.md)
- **设备任务启动脚本**：`scripts/slm/probe_optical_path_validity.py`（正文推断）
- **关联排障条目**：待归纳

1. **区分光路先看 SLM 序列号**，不要靠 "SLM#1/#2" 或旧数据里的历史序列号。
2. 光路 A 复用旧模型/标定前，先跑 `scripts/slm/probe_optical_path_validity.py`（退出码非 0 即中止）。
3. 0 级定位永远 `argmax`。
4. 光路 B 实验前须重新确认 shift/标定状态，2026-09 的 shift=(106,40) 不应假设仍有效。

## F-20261107-01 4. 基线复现 FAILED

- **日期**：2026-11-07　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[loss_compare_20261107.md](../../../shape_trials/loss_compare_20261107/loss_compare_20261107.md)
- **设备任务启动脚本**：`scripts/slm/generate_loss_compare_report_20261107.py`
- **关联排障条目**：T-shapetrials-06

判据：以存档参考拟合 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json` 为基线，同数据同口径重拟合（−1 变体），|Δd| ≤ 0.005 且 origin 偏移 ≤ 1 px。

| 量 | 存档基线 | −1 变体重拟合 |
|---|---|---|
| defocus d（D） | +0.1139 | -0.0021 |
| origin（px） | (1320.67, 945.61) | (1304.76, 944.45) |
| mean corr | 0.831（存档全行） | 0.661（测试全窗） |

- Δd = 0.116（容差 0.005）、origin 最大偏移 15.9 px（容差 1 px）→ `passed=false`。
- 旁证：当前 `phase_sign` 作用域为整条指令相位（含载波/倾斜项），整体取反会破坏这些非对称项——与 [#235](https://github.com/ywzhang909/AO-shaping/issues/235) 报告记录的自洽性矛盾一致（`−1` checkpoint 在同一 U/C 数据上全帧 Pearson 反而更低）。基线不可复现是损失比较结论不可靠的独立旁证。

## F-20261103-04 0 结论摘要

- **日期**：2026-11-03　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[shaping_issues_review_20261103.md](../../../shape_trials/shaping_issues_review/shaping_issues_review_20261103.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-21

1. **最大的系统性问题是模型与实测脱节**。多份报告中，模型预测增益比实测高约 100 倍（physical_refine：预测 0.04–0.72，实测 0.001–0.005）；模型只解释实测约 4% 的方差（square_1000，r≈0.21）；Jacobian 对离焦与光滑相位几乎无响应（余弦 ≈ 0）。模型不能作为验收依据。
2. **零级与光路几何是反复出现的根因**。零级位置在不同报告中抖动 8–39 px；CCD 离焦（D=+0.559 m⁻¹，f≈1789 mm）使远场不在焦面；载波与目标框的相对位置在多形状场景下直接把目标推出采样窗。
3. **照明与亮度漂移是主导物理干扰**。同一平场亮度摆动约 86×（slm_pib）；轮内参考峰值下降 30%（no_gs）；激光功率中途从 0.7 调到 1.0（counts/ms 4.36→31.67）。多数报告只做了缓解（同曝光重放、漂移轮剔除），未消除根因。
4. **验收口径与目标函数不匹配**。只优化均匀度（CV）时，光斑被匀化但不成形（填充率 ≤10.7%）；综合目标与 CV 指标冲突；退化解（SPGD 仿真坍缩到 1 px，EE≈0.998）能拿到“成功”的 EE 分数。
5. **多份报告的结论已被后续修复推翻**，本综述只保留仍有效的问题，并注明状态。

## F-20261103-03 光束整形报告综述：光路失配、物理设备限制与算法缺陷（2026-11-03）

- **日期**：2026-11-03　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[shaping_issues_review_20261103.md](../../../shape_trials/shaping_issues_review/shaping_issues_review_20261103.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-shapetrials-21, T-shapetrials-08

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线只读综述（汇总 report/shape_trials/ 下既有报告；不产生新硬件数据）
> **说明**: 光束整形报告问题综述：按光路失配、物理设备限制、算法缺陷、测量与验收口径归类，数字均来自所引原报告；FourierGSNet 条目经人工摘录核对，未在硬件上复验。
<!-- provenance:end -->

## 0 结论摘要

1. **最大的系统性问题是模型与实测脱节**。多份报告中，模型预测增益比实测高约 100 倍（physical_refine：预测 0.04–0.72，实测 0.001–0.005）；模型只解释实测约 4% 的方差（square_1000，r≈0.21）；Jacobian 对离焦与光滑相位几乎无响应（余弦 ≈ 0）。模型不能作为验收依据。
2. **零级与光路几何是反复出现的根因**。零级位置在不同报告中抖动 8–39 px；CCD 离焦（D=+0.559 m⁻¹，f≈1789 mm）使远场不在焦面；载波与目标框的相对位置在多形状场景下直接把目标推出采样窗。
3. **照明与亮度漂移是主导物理干扰**。同一平场亮度摆动约 86×（slm_pib）；轮内参考峰值下降 30%（no_gs）；激光功率中途从 0.7 调到 1.0（counts/ms 4.36→31.67）。多数报告只做了缓解（同曝光重放、漂移轮剔除），未消除根因。
4. **验收口径与目标函数不匹配**。只优化均匀度（CV）时，光斑被匀化但不成形（填充率 ≤10.7%）；综合目标与 CV 指标冲突；退化解（SPGD 仿真坍缩到 1 px，EE≈0.998）能拿到“成功”的 EE 分数。
5. **多份报告的结论已被后续修复推翻**，本综述只保留仍有效的问题，并注明状态。

## 1 范围与方法

- 覆盖目录：`report/shape_trials/` 下 GS 系列（gs_refine、gs_refine_fwdmodel、gs_refine_zernike、gs_defocus_sim、gs_golden_reference、hw_gs_square_scans、cold_start）、SPGD/黑盒/学习类（spgd_drift_cancel_loop、blackbox_path、gui_closed_loop_shaping、no_gs_ccd_moved）、model-in-loop 系列（model_in_loop、model_in_loop_cv、defocus_differentiable、hw_defocus_zernike、experiment_summary）、多形状/迁移/物理 refine 系列（multishape_capability、multishape_scale、multishape1200、square1200、tri_plane、axial_plane、sim_vs_hw、mask_closed_loop、physical_refine）；以及 `report/benchmarks/device_less_full/` 的 SPGD/GS 仿真指标。

…（正文截断，完整证据见来源报告）

## F-20261103-02 8. 异常与未解问题

- **日期**：2026-11-03　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[physical_refine_results_20261103.md](../../../shape_trials/physical_refine/physical_refine_results_20261103.md)
- **设备任务启动脚本**：`scripts/ml/sim2f_fov_hw_refine.py`（正文推断）
- **关联排障条目**：T-shapetrials-01

- **effalign 实测元数据偏差**：以存储的 `frames/reference.npy` 在窗口 (972,942)、零级 (1124,942) 重算参考 objective = 2.049461（记录值 1.964864）；轮次重算亦与记录不符（如 round_0001 2.047547 vs 1.967613）。±40 px（4 px 步）位移扫描最佳匹配窗口位移 (-36,-12)（差 6.8e-5）与 (-32,+8)（差 1.2e-4）。该拟合非证明；effalign 实测元数据视为未解释，报告不依赖其数值。
- **预测-测量增益差距**：预测增益超测量约 2 个数量级；每轮预测增益最大的轮次实测为负并被拒。根因未解（离线诊断 §1 指向相位映射与对齐）。

## F-20261103-01 2.1 三个最贵的误判

- **日期**：2026-11-03　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[shaping_experience_20261103.md](../../../shape_trials/experience_review/shaping_experience_20261103.md)
- **设备任务启动脚本**：`scripts/ml/shaping_experience_inventory.py`（正文推断）
- **关联排障条目**：T-shapetrials-05

1. **「模型拟合得好」被当成「实验系统会按模型走」。** 10-16 的模型独立验证相关 0.85–0.90，成形预测相关 0.76–0.83，实测却始终没有均匀实心方斑；10-30 模型只解释约 4% 实测方差；11-03 的模型预测增益比实测高约两个数量级。把模型用于**方向与候选排序**是有效的，把模型增益用于**验收或步长**会反复失败。
2. **「单轮 A→B 分数变好」被当成「相位可复现地变好」。** 11-03 历史 GS 起点就是反例：单轮 +0.00553，最终 5 组复测 4 组变差。漂移、settle、单帧噪声和选择偏差都能制造同样的单轮增益；最终独立复测是分水岭。
3. **「某个指标变好」被当成「形状变好」。** 纯 CV 闭环可减少 CV 但能量下降；复合分数把 CV 与 EE 的反向偏差抵消；EE 在 1 px 坍缩解上接近 0.998。必须同时看图像、形状匹配和能量约束。

## F-20261102-01 通过 / 拒绝标准

- **日期**：2026-11-02　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[physical_refine_plan_20261102.md](../../../shape_trials/physical_refine/physical_refine_plan_20261102.md)
- **设备任务启动脚本**：`scripts/ml/sim2f_fov_hw_session.py`（正文推断）
- **关联排障条目**：T-shapetrials-27

- 通过：最终重放中，接受相位相对起始相位在同曝光下目标指标严格改善，且目标内能量不下降、质心不恶化。
- 拒绝：仅模型损失下降；或 NCC/L1 改善但支持区 CV、目标内能量、质心明显恶化。
- 连续拒绝时缩步或停止，不放大更新，不用更差相位覆盖历史最佳。

## F-20261029-08 7.3 中断安全：脚本必须中途落盘（本轮已改，下一轮沿用）

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[next_round_20261029.md](../../../shape_trials/multishape_scale/next_round_20261029.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/transfer/jacobian_guard.py`（正文推断）
- **关联排障条目**：T-shapetrials-40, T-shapetrials-02

停机/被打断是常态（本轮 03:50 与 18:35 各一次），所以**任何批量脚本都不得把
"全部算完再写"**当默认：

| 脚本 | 中途落盘方式 |
|---|---|
| `scripts/slm/audit_shape_agreement.py` | `--jsonl PATH` 逐重放块写一行并 flush；`--resume` 跳过已有块（已实现并实测：二次运行 0 块重算） |
| `scripts/slm/generate_multishape_shape_figure.py` | `--jsonl` 直接从上面那份流读，**不再读 npz**；配对 JSON 在画图**之前**落盘（画图失败不丢数字） |
| `scripts/slm/audit_replay_blocks.py` | 仅打印，不改盘面；耗时可接受（12 会话 < 1 min），暂不加流式 |
| `scripts/slm/plot_session_process_traces.py` | 逐段摘要 JSON **先写**、再画图（画图失败不丢数字）；只读已落盘的 `process.csv`，不重算测量 |
| `tools/slm/transfer/replay_phases.py` | 每个归档后写 `manifest.json`（本轮 12 个归档在进程被杀后仍完整可读，证明这条已生效） |

下一轮凡是新写的批量脚本，一律遵守：**逐单元写一行 + flush + 有 `--resume`**，
并且把"哪个单元已经完成"记在产物本身里，不要另建一份状态文件（两份状态一定会
漂移）。

---

## F-20261029-07 7.2 一个 lane 只开一次设备（本轮 1/20 次阶段打开失败）

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[next_round_20261029.md](../../../shape_trials/multishape_scale/next_round_20261029.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/transfer/jacobian_guard.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-40

`validate.py` 每个阶段都 `with Santec(...)` 开/关一次 SLM，本轮 lane 16 在第 3 次
打开时报 `-10003`，下游因此丢掉了已经跑完的两段（§6）。下一轮：

1. **一 lane 一次 `open()`**，阶段之间只换内存槽不换句柄；
2. 若确实必须重开，重试 3 次、每次间隔 5 s，失败则**该 lane 标
   `device_open_failed` 并且不归档已完成的阶段**——本轮正是因为把一个可用的
   半成品当成废料移走又重新跑了一遍，白烧 25 min；
3. 阶段级 `summary.json` 一律**在阶段结束前**写完（现在已经是这样），
   这样即便进程被杀，已完成阶段仍可读。

## F-20261029-06 失败长什么样

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[next_round_20261029.md](../../../shape_trials/multishape_scale/next_round_20261029.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/transfer/jacobian_guard.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-40

`cap` 一路掉到 `floor` 且再也不涨——差分被噪声主导（`insufficient_signal`
被误判为 `contradict`，或相关窗口选在零级附近）。处置：先看
`insufficient_signal` 的计数，若为 0 而 `contradict` 满格，就是阈值定得太高。

---

## F-20261029-05 9.3 `--resume` 在「段被中断」的目录上崩

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[live_20261029_device_session.md](../../../shape_trials/multishape_scale/live_20261029_device_session.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-18

`--resume` 复用了上午的 `transport_cv` 目录后，`validate.accepted_seed(args.seed_run, ...)`
抛 `StopIteration`（`src/ao_shaping/tools/slm/transfer/validate.py:350`）：被复用的
seed 运行目录里没有 `{shape}_final` 那条记录，因为上午的 `mono12_cv` 是被强制中断的。
症状是阶段刚开始就退出、退出码非零、`journal.json` 只多一行。

**结论**：`--resume` 只对「每段都有 `manifest.json`、且每段都采到了 `{shape}_final`」
的目录安全；中断落在段中间时不要用 `--resume`，改为归档重跑（本次即如此）。

## F-20261029-04 6. 失败与修复

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[live_20261029_device_session.md](../../../shape_trials/multishape_scale/live_20261029_device_session.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-18

| 现象 | 根因 | 处理 |
|---|---|---|
| lane 01 首次重放 34/64 次后无 `released.json` | 核心区饱和触发守卫，replay 中止 | 改曝光梯重放；`released.json` 是完成标记，`config.json` 不是 |
| lane 01 的 `journal.json` 只剩一条 `plan` | `_Journal` 每次进程启动为空，`--resume` 会**重写**整份 journal | 已知行为；阶段历史以各阶段目录与 `journal_first_attempt.json` 为准 |
| lane 02 seed-only 试跑被跳过 | resume 门按 `manifest.json` 存在与否判断，seed-only 试跑也写 manifest | `7d672959` 修：`blocks=0` 时同样写 manifest 并标记 |
| 重放 ladder 跨尺寸共用 | ladder 按 1200 px 标定，200 px 首档即饱和 | `d0805383` 修：ladder 随 `side` 缩放 |
| `audit_replay_blocks.py` 读不到 s200 目录 | 默认平铺布局，本次是 `<session>/<shape>/common_replay` | 传 `--session <session>/<shape>` |
| **lane 16（`strict_cold_s200/star`）在**第 3 阶段**打不开 SLM**：`transport_cv`（17:23:52→17:25:19）与 `mono12_cv`（17:25:19→17:27:54）都已 `complete`，17:27:54 起动 `mono12_continue` 时抛 `SantecError: 无法打开SLM #1 (错误码 -10003, USB设备已打开)`；随后 lane 31（1.0 的 `analytic_init_s200`）在预检探针处被同样拒绝 | **不是并发占用**：设备锁自检报「SDK 报设备被占，但锁里没有任何活着的持有者」，且逐进程核对过当时没有存活的 SLM/CCD 相关进程。**也不是上一个 lane 留下的**：lane 16 自己已经成功 open/close 了两次，是**第三次** open 失败 ⇒ 每阶段 `open()`/`close()`（`validate.py` 的 `with Santec(...)`，每 stage 一次）偶尔留下未释放的控制器句柄 | 驱动自身的提示与实际处置都是给 SLM 控制器**物理断电数秒再上电**（18:05 断电、18:09 起探针恢复：见下条）。lane 16 已整条重跑（200 px 冷启动的 star 行因此留空到重跑完成）；lane 31–34 与 17–20 顺延。lane 16 的两阶段半成品（含采集）已整体移到 `_aborted_20261029_1727_strict_cold_s200_star/` 留档，不删；lane 32 的半成品（只有 `plan`/`model`/`geometry`，无采集）已删除 |

…（正文截断，完整证据见来源报告）

## F-20261029-03 2. 前置门禁

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[live_20261029_device_session.md](../../../shape_trials/multishape_scale/live_20261029_device_session.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-18, T-shapetrials-05

| 项 | 状态 | 证据 |
|---|---|---|
| 光路有效性探针 | 通过，退出码即判定，未通过不开跑 | `scripts/slm/probe_optical_path_validity.py` |
| 平场基线 | 通过（`flat_restored=true`） | 会话开头与每次中断后 |
| 模型检查点 | lane 00 重拟合产出 | `p20261029/frozen_parameters.json` |
| 曝光上限 | `AO_DAHENG_MAX_EXPOSURE_MS` 未设 → 画面探测 | 逐块 `adapt_exposure` |

被遮挡的实验系统读数**不写盘**：先过探针，失败即终止该 lane，不产生可引用结果。

## F-20261029-02 5. 按规划判据复核：两条假设都未通过

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[live_20261029.md](../../../shape_trials/blackbox_path/live_20261029.md)
- **设备任务启动脚本**：`scripts/slm/run_blackbox_path_20261029.py`（正文推断）
- **关联排障条目**：T-shapetrials-20

`planning_20261029.md` 的判据是事先写的，这里照原文逐条对：

| 假设 | 判据 | 实测 | 判定 |
|---|---|---|---|
| H1 模型可辨识 | 逐探针相关中位数 ≥ 0.8，且无系统性符号反转 | r1 0.91–0.93（但两轮都是散斑，见 §6）；r2 0.56–0.78，中位 0.70 | **未通过**（r2） |
| H2 候选不劣化 | 同形状、同掩膜、同曝光下 CV 与 EE **同时**不劣化，且 A–B–B–A 判定接受 | A–B–B–A 9/9 接受，CV 三个形状全部下降；但 **EE 三个形状全部下降**（−2.6%、−1.8%、−3.5% 相对） | **未通过**（EE 项） |
| 相似度（并列读数，不作接受依据） | `target_pearson` 与 CV/EE 并列报告 | r1 0.10–0.24；r2 0.66–0.80 | 记录 |

**H2 的未通过不是判据太严，而是综合目标与判据不是同一件事。** 块级接受用的是加权复合分数
（`cv2` / `energy` / `shape` / `smooth`），它在「核心更平整」与「窗内能量更多」之间可以互相
抵消；本轮它选了前者——CV 下降 6–19%，代价是固定 441 px 窗内的 EE 下降 2–4%、峰值下降
最多 38%（rectangle 1170 → 726 计数）。也就是说：**整形确实在发生，但它把能量推出了
评价窗**，而规划里的判据恰恰要求这两项同时不劣化。

这不是本轮的偶发：`planning_20261029.md` 的「通过/拒绝标准」写明了「仅模型损失下降不计」，
所以按那次规划的措辞，本轮结果是**拒绝**，不能写成「验收通过」。

## F-20261029-01 2.3 后果：CV 项被放大 16 倍，锚点退化成常数偏置

- **日期**：2026-10-29　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[analysis_20261029.md](../../../shape_trials/blackbox_path/analysis_20261029.md)
- **设备任务启动脚本**：`scripts/slm/summarize_blackbox_path_20261029.py`（正文推断）
- **关联排障条目**：T-shapetrials-22, T-shapetrials-01, T-shapetrials-05

`anchored_intensity` 的实际形状是

```
composite = anchor/16  +  (model_candidate − model_reference)
```

模型的**绝对**预测量级和实测锚点差 16 倍，而被减掉的 `model_reference` 又把直流项抵消，
所以合成图的直流落在锚点/16（≈3.5）而交流落在模型量级。目标函数里的 `cv2` 项是
`std/mean`：**把 mean 除以 16 而 std 不动，等于把 CV 放大 16 倍**。于是"均匀度"这一项
几乎完全由模型预测的结构决定，实测锚点只贡献一个常数偏置——这与"锚定"的定义相反。
`energy` 与 `shape`（Pearson）都是比值，对整体缩放不敏感，因此**受影响的是 CV 项**。

这也说明早期"锚定块其实等于模型块"的说法不准确：锚定块的**验收**读的是实测图，
与这条路径无关，所以 8/9、9/9 的接受结论本身是干净的；被改写的是**候选相位怎么选出来的**。

## F-20261028-08 8.4 修复后会话的收尾失败：重放要求跨阶段同一 `camera_xy`（已修）

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[multishape_scale_wallclock_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07

`s600_fixed` 的整形全部完成后，重放步抛 `ValueError: replayed runs disagreed on the camera grid`。

**根因（实测，逐步核对各阶段落盘的 `camera_xy`）**：各阶段配方**本来就按设计**用不同采样步长——第 1–3 段（`transport_cv`／`mono12_cv`／`mono12_continue`）在 4 CCD 像素步长上采 **451×451**，第 4 段（`mono12_dense`）在自己的 2 像素更细步长上采 **901×901**；四段的采样窗完全一致（跨度 1800、原点 (400.0, 98.0)）。而 `replay_phases` 要求**所有**重放源共用一张 `camera_xy`，于是四个形状 × 四个阶段的多形状会话**永不可能**通过该检查。**每个阶段内部都是自洽的**（同一阶段内各帧 `camera_xy` 逐元素相等），因此缺陷在「跨阶段的值必须相等」这一要求本身，而不在测量、也不在本光路。

> 说明：此前把该失败归因于使用非默认采样选项的猜测**不成立，已撤回**——非默认步长是**配方按设计如此**（第 4 段本就是更细的步长），默认值同样会在段间分叉。

**修复**（`src/ao_shaping/tools/slm/transfer/replay_phases.py`）：

| 改动 | 内容 |
|---|---|
| 逐源采样 | 每个相位改走**它自己那张网格**取样（`raw.mean(0)[grid[...,1], grid[...,0]]`），不再因网格不一致拒绝整个会话；形状/原点相同的源归为一组，分组结果写入 `config.json` 的 `grids` |
| 逐行记录 | 每条 `manifest` 记录新增 `camera_grid`（网格形状），使「这一段用哪张网格」可从产物直接读出，不必反推 |
| 传感器边界 | 采样前校验网格不越出传感器（2592×1944），越界即报错并指名该源 |

**同文件第二个缺陷**（修前多形状重放根本走不到采样）：`_selections` 原先只在 `initial_run` 目录里找 `_seed` 行，而 `initial_run` 只放 `frozen_parameters.json`，故抛 `FileNotFoundError`。现在种子行从**各 stage run 的 `manifest.json`** 里找，多形状会话可正常枚举出每个形状的种子与末态。

**回归**：`tests/ao_shaping/tools/slm/transfer/test_replay_phases.py::test_stages_at_different_sampling_steps_still_group_their_own_grids`（该文件 6 个测试全部通过），`ruff` 对该文件全绿。

## F-20261028-07 3.2 纠错二：`star/mono12_cv` 的「8× 异常」是中断+恢复，不是真实成本

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：14
- **证据来源**：标题信号
- **来源报告**：[multishape_scale_wallclock_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07

A 的 journal 中 `star/mono12_cv` 出现四条 entry，原始 JSON 显示：

```json
{"stage": "star/mono12_cv", "status": "running",  "timestamp_utc": "2026-10-28T02:51:16.192148+00:00"}
{"stage": "star/mono12_cv", "status": "running",  "timestamp_utc": "2026-10-28T03:11:44.069981+00:00", "resumed": true}
{"stage": "star/mono12_cv", "status": "complete", "timestamp_utc": "2026-10-28T03:15:14.992893+00:00", "resumed": true}
```

即：**第一次尝试在 1227.9 s 处被中断**（02:51:16.192 → 03:11:44.070，无 `complete` 记录），恢复后重跑并在 **210.9 s** 完成。先前把「1438.8 s」当作该阶段的真实耗时、并据此推断「单形状 8× 慢」是错的——那 1438.8 s 恰是**错误配对**把「中断段 1227.9 s」与「恢复段 210.9 s」相加得到的虚值；修正后四个形状的 `mono12_cv` 耗时为 168.3 / 169.4 / **210.9** / 186.0 s，完全同量级。

**附带发现**：A 的 `journal.json` 记录了 `session complete` 出现在 campaign 中段（03:21:47）且其后的 `circle/*` 仍在继续，说明**该 journal 是多次调用追加而成**，不能当作单次运行的连续时间轴。

---

## F-20261028-06 3. 一次自我纠错：先前两份耗时结论均不可用

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：14
- **证据来源**：标题信号
- **来源报告**：[multishape_scale_wallclock_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-07

本文推翻本会话早前给出的两组结论，理由如下，**以本文为准**。

### 3.1 纠错一：journal 配对方式错误

`_Journal`（`transfer_shapes_runner.py:101-115`）对每个阶段写 `running` 与 `complete` 两条。先前统计用「相邻且同名的两条 entry 配成一对」求时长；当一个阶段的 `complete` 与**下一个阶段**的 `running` 同名相邻时，会被错配成一对，虚构出一个不存在的阶段时长。

**正解**：按 `status` 字段配对（`running` → 同名 `complete`）。修正后 A 的阶段时长分布见 §4。

### 3.2 纠错二：`star/mono12_cv` 的「8× 异常」是中断+恢复，不是真实成本

A 的 journal 中 `star/mono12_cv` 出现四条 entry，原始 JSON 显示：

```json
{"stage": "star/mono12_cv", "status": "running",  "timestamp_utc": "2026-10-28T02:51:16.192148+00:00"}
{"stage": "star/mono12_cv", "status": "running",  "timestamp_utc": "2026-10-28T03:11:44.069981+00:00", "resumed": true}
{"stage": "star/mono12_cv", "status": "complete", "timestamp_utc": "2026-10-28T03:15:14.992893+00:00", "resumed": true}
```

即：**第一次尝试在 1227.9 s 处被中断**（02:51:16.192 → 03:11:44.070，无 `complete` 记录），恢复后重跑并在 **210.9 s** 完成。先前把「1438.8 s」当作该阶段的真实耗时、并据此推断「单形状 8× 慢」是错的——那 1438.8 s 恰是**错误配对**把「中断段 1227.9 s」与「恢复段 210.9 s」相加得到的虚值；修正后四个形状的 `mono12_cv` 耗时为 168.3 / 169.4 / **210.9** / 186.0 s，完全同量级。

**附带发现**：A 的 `journal.json` 记录了 `session complete` 出现在 campaign 中段（03:21:47）且其后的 `circle/*` 仍在继续，说明**该 journal 是多次调用追加而成**，不能当作单次运行的连续时间轴。

---

## F-20261028-05 9. 时间预算

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[multishape_scale_planning_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_planning_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-27

依据 2026-10-27 同链路四形状 1200 会话的 `journal.json` 实测（几何 2.7 min，
逐段 2.6 / 3.3 / 3.8 / 2.0 min，单形状 11.7 min）：

| 会话 | 模型 | 整形 | 重放 | 合计 |
|---|---|---|---|---|
| A (1200) | 采集 + 拟合 ≈ 20 min，几何 3 min，对比择优 ≈ 10 min | 47 min | ≈ 3 min | ≈ 85 min |
| B (600) | 复用 | ≈ 40 min | ≈ 3 min | ≈ 55 min |
| C (200) | 复用 | ≈ 38 min | ≈ 3 min | ≈ 45 min |

合计约 3 小时 5 分。若会话 A 的采集或拟合显著超时，**先停**并记录，不带病继续。

## F-20261028-04 7. 通过 / 拒绝标准

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：8
- **证据来源**：标题信号
- **来源报告**：[multishape_scale_planning_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_planning_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-27

| 判据 | 通过 | 拒绝 |
|---|---|---|
| 几何 | 目标框完全在窗口内，窗口完全在传感器内 | 触发 `validate.py` 守卫即该格失败，不裁剪、不缩放 |
| 饱和 | 核心峰 < 250/255 满量程 | 该块失败并记录；重放点超限即剔除 |
| 曝光偏置 | 至少 3 个未饱和重放点，最低点在估计偏置的 3 倍以内 | 阶梯全饱和或全无信号 → 该格重放作废 |
| 段验收 | 第二至第四段按核心 CV 接受（改善才接受） | 不改善则保留上一段相位，并记录为「未改善」 |
| 可比性 | 三尺度载波、排除半径、流程表、目标语义一致 | 任一不一致 → 该尺度不进跨尺度比较 |
| 失败处理 | 失败作为结果报告 | **不允许**静默剔除格子来抬高结论 |

## F-20261028-03 5.5 2026-10-29 lane 01：重放 ladder 不能跨尺寸共用（已修）

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[multishape_scale_live_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_live_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-04, T-shapetrials-18

lane 01（`p20261029_analytic_init_s200_circle`，200 px）四个整形阶段全部完成，**重放阶段中止**：

```
File ".../tools/slm/transfer/replay_phases.py", line 147, in replay
    raise RuntimeError("core saturated; raw replay retained")
```

**根因不是设备，是协议**：`--replay-exposures` 当时是**跨 lane 固定**的 50/125/225 ms（按 1200 px 的
refit 会话定标）。核心峰值由成形光斑的**集中程度**决定，200 px 的核在同样曝光下亮得多：

| 曝光档 | 最亮块（transport 的 seed 相位） | 占满量程 |
|---|---|---|
| 50 ms | 1837 counts | 45% |
| 125 ms | **4095 counts** | **100%（触发中止）** |

所以「一个 ladder 服务所有尺寸」在构造上就不成立：1200 px 在 225 ms 仍可用，200 px 在 125 ms 已经满量程。

**修法（推导，而不是再猜一组数）**：新增
`protocol.derive_replay_exposures()`（设备无关、纯计算）与 runner 的 `--replay-exposures-auto`：

1. 从**本 lane 已测**的各阶段 `manifest.json` 取 `(core_peak, full_scale, exposure_ms)`；
2. 速率取 `max((core_peak / full_scale) / exposure_ms)` —— 用 `full_scale` 归一，因此同一 lane 里
   8-bit 的 `transport_cv` 与 12-bit 的后三段可比；
3. ladder = `[0.25, 0.5, 0.75] / 速率`，即让最亮块落在满量程的 25 / 50 / 75%。

`REPLAY_LADDER_FRACTIONS` 三个比例都在 `REPLAY_PEAK_GUARD_FRACTION = 0.98` 之下**按构造**，所以推导出的
ladder 不会选到审计会扣留的曝光。lane 01 的实测输入推得 **23.9 / 47.8 / 71.7 ms**（对照：被中止的固定
ladder 是 50/125/225）。

计划生成器默认改为输出 `--replay-exposures-auto`（`plan.json` 记 `"replay_exposures": "auto"`），
显式列表仍可用（`--replay-exposures 20 50 90`，一项一旗标）。**ladder 在 lane 内固定、跨 lane 推导**——
前者是曝光无关性检查成立的前提，后者是它不饱和的前提，两者不可互相替代。

**顺带修掉第二个会静默吞掉会话的缺陷**：`--resume` 原来把 `common_replay/config.json` 当作重放已完成的

…（正文截断，完整证据见来源报告）

## F-20261028-02 5.3 2026-10-29 前置门禁与光功率基线

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[multishape_scale_live_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_live_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-18, T-shapetrials-04

开跑前的前置探针（`--session retry_20261029`，阶梯 0.05–100 ms）判定 **`ok`**（退出码 `0`）：

| 读数 | 值 |
|---|---|
| 可用曝光窗口 | 1 / 2 / 5 / 10 / 20 ms |
| 建议曝光 | 20 ms，峰值 157 counts（落在 100–200 目标带） |
| 噪声底 | 4.0 counts（0.05 ms 档 `中位数 + 4σ`） |
| 阶梯单调 / 线性度 | 单调，`r² = 0.774` |
| 饱和值 | 242.25 counts（8-bit） |

**光功率基线变化**：同一 10 ms 曝光的平场峰值 2026-10-28 是 204 counts，2026-10-29 是 82
counts（**×0.40**）。因此 `s1200` / `s600_fixed` 的拟合检查点与当时选的 20/50/90 ms replay
曝光都不是今天的辐射度量：

- 模型由 **lane 00 (`p20261029_refit`)** 在当前实验系统上重拟合，`model_power_check` 要求先比
  两边 `fit/result.json` 在同一批验证集相位上的 holdout 误差，再引用任何旧 CV；
- replay 曝光按「等光子数」重标定为 **50/125/225 ms**（×2.5）；是否被截断不由本表假定，而由
  `scripts/slm/audit_replay_blocks.py` 的扣留清单判定，触发就退回 20/50/90。

证据：`data/debug/optical_path_probe/retry_20261029/20261029_013227Z/optical_path_probe.json`。

**下一步（最有区分力）**：
- **跑 §5.2 的剩余 lane 01–24**，顺序按 `order_index`；lane 00（refit）已于 §5.4 完成并产出本轮模型，任何一条被前置探针拒绝就先处理光路，不要跳过去跑下一条。
- **补完曝光阶梯**：`common_replay_ladder_trial` 的缺失 replay 索引可续跑（`replay_phases.replay` 不覆盖已存在文件），不重跑已完成的 34 次。
- **审计新会话**：每个会话结束立刻 `python scripts/slm/audit_replay_blocks.py --session <新会话>`，先把被扣留的饱和帧列出来再谈 CV。
- **实验后分析**：把三层证据（模型验证集 / 逐块 CV / 重放审计）+ §4.1 的四条口径 + 跨尺度比较写进 `multishape_scale_analysis_20261028.md`。

## F-20261028-01 3.4 中断与重启（已由续跑补全）

- **日期**：2026-10-28　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[multishape_scale_live_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_live_20261028.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/transfer_shapes_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-04, T-shapetrials-18

- **早期一次中断**：`triangle/mono12_dense` 的 `manifest.json` 已写全（末条 `triangle_final`）但 journal 未记 `complete`（进程被杀在 `journal.record` 之前）。数据未损坏，续跑把该段补成 `complete`（02:49:52），并继续 star、circle 直至 16/16。
- **早期一次 relaunch 中止**：该次尝试复用 `--model-dir`、未改生产代码，在 `square/transport_cv` 的采集处触发 `validate.py:254`：

```
RuntimeError: saturated capture retained; stop paired comparison
```

  该次尝试在进入整形循环时即中止，**未触及已完成数据**（目录下无 0 字节 capture，原 manifest 完好）；就 `square/transport_cv` 而言，8 bit 段的全幅峰值本来就顶到 255（核心判据 `--meter-target` 下才算通过，见 §4a），因此重跑该段本就容易先撞守卫。判定为曝光起点瞬态 + 8 bit 满量程的组合，非数据损坏。后续改为只针对**尚不存在**的阶段目录续跑（`validate.run` 对已存在目录 `mkdir(exist_ok=False)` 会抛 `FileExistsError`），16 段全部补齐。

## F-20261027-03 2.2 一个会让适配永久卡死的机制（本轮修掉）

- **日期**：2026-10-27　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[transfer_square1200_20261027.md](../../../shape_trials/transfer_square1200/transfer_square1200_20261027.md)
- **设备任务启动脚本**：`scripts/slm/generate_transfer_square1200_report.py`
- **关联排障条目**：T-shapetrials-40, T-shapetrials-05

第一次尝试在本阶段直接失败：`ValueError: nonfinite validation quality`。根因不是数值噪声，而是**几何被继承**：`load_dataset` 把相机窗口对齐到本次实测零级，而模型仍用历史检查点的光轴原点，预测场因此整体平移了上面那个量级。NNLS 辐射度在训练帧上求出的增益被非负约束**截断为 0**，预测退化成常数，损失与相位完全无关，所有梯度随之消失——alignment 既不会改善也不会报错，只是原地不动，直到后面的质量检查报出 NaN 相关。

修法：拟合前用**本次实测零点**重锚模型原点（几何实测，不继承），并在增益为 0 时立刻给出指名道姓的错误，而不是留到下游变成「非有限验证质量」。离线用同一份采集复演验证：修前增益 0、相关 NaN；修后 alignment 0.34、full 0.84。

## F-20261027-02 独立离焦 / 彗差扫描

- **日期**：2026-10-27　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[live_20261027.md](../../../shape_trials/no_gs_ccd_moved/live_20261027.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/transfer/capture.py`（正文推断）
- **关联排障条目**：T-shapetrials-28, T-shapetrials-01

`alignment_r2/` 使用显式名义面板中心 `(960,600)`、半径 `540`；它与物理预测模型坐标约定不同，不能直接复制系数。离焦扫描得到补偿候选 `+0.346940 m⁻¹`（焦距 `2882.341 mm`），峰值计数率相对平面提高约 `14.088` 倍，候选点两曝光比检查为 `1.0`。这些是扫描器诊断结果；部分相位切换发生稳定等待超时，相关位置/宽度须视为暂定。

两模式彗差扫描在聚焦基线上选择 `[1.0,0.0] rad`，最终对称误差 `0.118052`、RMS 半径 `11.364462 px`；聚焦基线复测为 `0.341689`、`16.444409 px`。这是同一聚焦基线内的补偿证据，不是唯一的像差估计，也未直接应用为整形叠加项。正式整形仍在当前离焦光路执行，由其自己的物理预测模型处理有效曲率。

第一次启动扫描因 SDK 路径未准备而未采图，目录 `alignment/` 保留；随后使用 `alignment_r2/` 采集。已修正工具入口的 SDK 准备，避免下次依赖手工设置 `PYTHONPATH`。

## F-20261027-01 11. Risk Assessment

- **日期**：2026-10-27　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[experiment_plan_20261027.md](../../../shape_trials/dual_optimization/experiment_plan_20261027.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/model_in_loop_runner.py`（正文推断）
- **关联排障条目**：T-shapetrials-30

| Risk | Mitigation |
|------|------------|
| Optical drift (G0-2) | Resolve before experiment; increase settle time |
| Model mismatch (G0-4) | Abort if correlation < 0.5; use slm-gs-refine fallback |
| Rejection streak | Abort after 3 consecutive rejections; bench outside model |
| SLM settle | Memory slot rotation; power cycle if hung |
| GPU OOM | float32 default; region=64 keeps FFT small |
| Data loss | Recorder saves incrementally; debug_dir for artifacts |

---

## F-20261026-01 数据完整性与失败记录

- **日期**：2026-10-26　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[square1200_20261026.md](../../../shape_trials/square1200/square1200_20261026.md)
- **设备任务启动脚本**：`scripts/slm/generate_square1200_report.py`
- **关联排障条目**：T-shapetrials-02

原始数据根目录：`D:/Projects/TIFO/AO-shaping/data/debug/slm_transfer/square1200_20261026_1350`。每组保留 native raw_frames、面板灰度、原始弧度相位、目标与核心掩膜、CCD 坐标、逐帧曝光、UTC 微秒与单调纳秒时间；每次迭代保存相位、损失、梯度范数与时间。时间戳属于主机调用，不是相机硬触发时间。
首次 transport_cv 在目标测光适配中误传一维数组，触发中值滤波接口错误，随后正常释放设备；该次预搜索原始帧未落盘，只有配置和错误日志，不能计为完整采集。修复后从 transport_cv_r2 重新开始，曝光每次读取即单独落盘，即使后续阶段异常也保留原始帧。
完成段均由 audit_run 从原始帧重算并核对相位、核心掩膜、曝光、时间与接受规则。采样 CV 与全分辨率 CV 分开报告，排除区外饱和单独记录。
四段共 480 次相位更新、204 张正式整形帧，最终共同重放另有 30 张原始帧；还保留全部正式探针、几何、格式验证和曝光搜索帧。未将搜索帧与汇总 npz 的重复副本当作新增测量。
最终设备释放记录：`{'status': 'camera and SLM contexts closed', 'timestamp_utc': '2026-10-26T06:19:04.646309+00:00', 'monotonic_ns': 228607754095700}`。保存最后选择相位不等于继续占用设备；退出前恢复平相位，关闭 SLM 和相机上下文。

## F-20261023-09 14.1 一次失败暴露的参数漏洞：`empty target core`

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[physical_multishape_reproduction_20261023.md](../../../shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_multishape_reproduction_figures.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-09

2026-10-26 09:55 的 GUI 运行（`data/debug/slm_transfer/20261026_094555`）在**第一个 CCD 分块**
报 `ValueError: empty target core`（`multishape_objective.ShapeObjective` 构造时抛出），
而采集与拟合已经跑完。查该会话的产物：

- `fit/frozen_parameters.json` 的实测斜坡 `|ramp_matrix[:,0]| = 7460 px/周期单位`；
- 操作员填的 `period = 4 panel px`（斜坡标定只在 **64 / 128 panel px** 上测过）；
- 载波位移 ∝ 1/周期 ⇒ 位移 = 7460 / 4 = **1865 px**，而采样窗半跨只有 **220 px**
  （`validate.run` 的 `recentre_window(half_span_px=220)`）⇒ 目标方斑整体在窗外 8.5 倍，
  窗内只剩背景，`binary_erosion` 之后没有内部核心。

**根因是参数，不是几何。** 旧的口径只查 `period >= 4`，而 4 恰好在边界上被放行。
现在的两级检查（`tools/slm/transfer/preflight.py`）：

| 级别 | 时机 | 判什么 |
|---|---|---|
| `check_parameters` | 启动前（GUI 校验区 / 会话 `validate()`） | 周期 ≥ 16 panel px（8 µm 像元 ⇒ 每周期 ≥ 2 像元）、探针数是 6 的倍数（划分写死 `index % 6 >= 3`）、边长上下限 |
| `check_geometry` | 拟合之后、CCD 分块之前 | 用**实测**零点与**拟合**斜坡复算目标落在采样窗的哪里（口径与 `validate.run` 同一份：`recentre_window` + `target_at` + `binary_erosion`） |

两条结论都带**可执行的数字**（周期该调到多少、边长该降到多少），不是「参数非法」。
`period = 64` 时位移 117 px ⇒ 目标边长须 ≤ 190 px。

## F-20261023-08 14. 追加：2026-10-26 采集提速、计算设备可切 GPU、启动前检查

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[physical_multishape_reproduction_20261023.md](../../../shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_multishape_reproduction_figures.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-02

### 14.1 一次失败暴露的参数漏洞：`empty target core`

2026-10-26 09:55 的 GUI 运行（`data/debug/slm_transfer/20261026_094555`）在**第一个 CCD 分块**
报 `ValueError: empty target core`（`multishape_objective.ShapeObjective` 构造时抛出），
而采集与拟合已经跑完。查该会话的产物：

- `fit/frozen_parameters.json` 的实测斜坡 `|ramp_matrix[:,0]| = 7460 px/周期单位`；
- 操作员填的 `period = 4 panel px`（斜坡标定只在 **64 / 128 panel px** 上测过）；
- 载波位移 ∝ 1/周期 ⇒ 位移 = 7460 / 4 = **1865 px**，而采样窗半跨只有 **220 px**
  （`validate.run` 的 `recentre_window(half_span_px=220)`）⇒ 目标方斑整体在窗外 8.5 倍，
  窗内只剩背景，`binary_erosion` 之后没有内部核心。

**根因是参数，不是几何。** 旧的口径只查 `period >= 4`，而 4 恰好在边界上被放行。
现在的两级检查（`tools/slm/transfer/preflight.py`）：

| 级别 | 时机 | 判什么 |
|---|---|---|
| `check_parameters` | 启动前（GUI 校验区 / 会话 `validate()`） | 周期 ≥ 16 panel px（8 µm 像元 ⇒ 每周期 ≥ 2 像元）、探针数是 6 的倍数（划分写死 `index % 6 >= 3`）、边长上下限 |
| `check_geometry` | 拟合之后、CCD 分块之前 | 用**实测**零点与**拟合**斜坡复算目标落在采样窗的哪里（口径与 `validate.run` 同一份：`recentre_window` + `target_at` + `binary_erosion`） |

两条结论都带**可执行的数字**（周期该调到多少、边长该降到多少），不是「参数非法」。
`period = 64` 时位移 117 px ⇒ 目标边长须 ≤ 190 px。

### 14.2 采集阶段的提速（34 条测量，6–15 s/条）

| 改动 | 依据 |
|---|---|
| A–B–B–A 验收改为**可选**（默认关） | 关闭时按优化器自身损失接受，摘要写 `acceptance="model_only"` —— 任何产物都不会暗示未做过的 CCD 验收 |

…（正文截断，完整证据见来源报告）

## F-20261023-07 11.5 判定

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_gs_square_scans_report.py`
- **关联排障条目**：T-shapetrials-14, T-shapetrials-10, T-shapetrials-20, T-shapetrials-37

**判定 1 — 基线 blaze 40 的异常（CV 23.15、score 0.1628）：推翻。**复测 CV 在 32/40/48 上是 1.3179 / 1.2587 / 1.1774（随周期单调下降 = True），40 相对左右邻居中位数只偏 **+0.89%**；score 是 0.5868 / 0.6169 / 0.6414（单调上升）。**40 没有异常。**基线同一位置偏 +800.6%（CV 23.15 对邻居 2.73 / 2.41），那是黑帧采集失败（`frame_peak = 1.5`、`global_spot_fwhm = nan`、settle 超时且探测峰值 2）留下的假极值 —— §6.3 的 provisional 可以按「已复测推翻」结案。

**判定 2 — 基线 Zernike 18 的异常（CV 13.53、frame_peak 13.5、质心 x 从 +120 跳到 −26.8）：推翻。**复测 CV 在 17/18/19 上是 2.7538 / 2.7609 / 2.7239，18 相对左右邻居只偏 **+0.81%**；复测 18 的 `frame_peak` 回到满量程、质心 x 偏移 +158.15 px —— 与 19 的 +157.22 px 只差 0.6%（17 是 +125.93 px），基线那个 −26.80 px 的跳变没有复现。基线同一位置偏 +71.6% —— 比复测批内任何一点偏离邻居的量（≤ 6.5%，见判定 6）大 11 倍。**18 阶本身没有问题**；基线那一行是黑帧。

**判定 3 — 我此前把基线 n_max = 17 的高端异常归因为「高阶级重构在面板上欠采样」：未确认（降级为未证实假设）。**复测 17 的 CV 2.7538 与 18/19 同量级（相对邻居偏 -0.26%），且复测 17 自己**也有** settle 告警（settle 判据超时 7.76 s / 11 次探测 / 探测峰值 255）却没有任何异常 ⇒ 「超时」本身不产生异常；基线的 17 更像一次**探测帧全黑**（settle 探测峰值 2、最终帧 255.0）的失败采集。**要证实欠采样假设，需要的不是再测一个点，而是同一配置的多次重复**：固定 `n_max = 17`、固定相位、连测 N ≥ 5 次，看 CV 的分布是否**系统性地**偏离 17/18/19 的趋势 —— 单点复测只能排除「单次采集失败」，无法确认机制。

**判定 4 — 位移：方向可用，标度与 1/P 形状都不可用。**⚠️ 先把口径钉死：**位移只有 `measured_shift_y_px` 这一列**（质心相对冻结 0 级）。`box_centroid_offset_y` **不是**位移 —— 它 = 实测质心 − **预测框心**，而框是跟着预测走的，所以它天然是个大负值（§11.6 给出恒等式，残差 8.5e-14 px）；把它当位移读会得到「反号」的假结论。

- **方向同号**：P = 32 处基线 +58.21 px、复测 +62.87 px；P = 48 处基线 +53.55 px、复测 +60.48 px —— 两批同号、同量级。

…（正文截断，完整证据见来源报告）

## F-20261023-06 11.4 Zernike 17 / 18 / 19：基线与复测并排

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_gs_square_scans_report.py`
- **关联排障条目**：T-shapetrials-37, T-shapetrials-10, T-shapetrials-14, T-shapetrials-20

基线 18 是 §5.2 的黑帧（`frame_peak = 13.5`），基线 17 是 settle 超时行。**解释方差与残差 RMS 在两批里逐位相同**（n_max = 17, 18, 19 全部逐位一致）—— 同一 GS 相位 + 同一拟合配置 ⇒ 拟合量是确定性的，所以两批的差别只能来自**测量**。

| n_max | 批 | CV | PIB | score | frame_peak | 解释方差 | 残差 RMS (rad) | 偏移 x (px) | 备注 |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 基线 | 8.1884 | 0.9079 | 0.5084 | 255.00 | 0.009226 | 1.547568 | 120.18 | settle 超时 |
| 17 | 复测 | 2.7538 | 0.8877 | 0.5770 | 255.00 | 0.009226 | 1.547568 | 125.93 | 批内邻居 |
| 18 | 基线 | 13.5320 | 0.8818 | 0.4753 | 13.50 | 0.011836 | 1.545529 | -26.80 | **黑帧（frame_peak = 13.5）** |
| 18 | 复测 | 2.7609 | 0.8830 | 0.5744 | 255.00 | 0.011836 | 1.545529 | 158.15 | 批内邻居 |
| 19 | 基线 | 7.5831 | 0.9100 | 0.5132 | 255.00 | 0.012202 | 1.545242 | 125.49 | — |
| 19 | 复测 | 2.7239 | 0.8862 | 0.5774 | 255.00 | 0.012202 | 1.545242 | 157.22 | 批内邻居 |

## F-20261023-05 9. 可疑项与复测清单

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_gs_square_scans_report.py`
- **关联排障条目**：T-shapetrials-37, T-shapetrials-10, T-shapetrials-14, T-shapetrials-20

按优先级排列。每条都写明「为什么可疑」和「复测要看什么」，不止清单本身。本轮共 9 行 settle 超时（见 §2.3），其中 1 行最终画面也全黑。

1. **`n_max = 18` 全黑帧**（§5.2）：整帧峰值 13.5 counts、CV 13.532。**已复测推翻**（§11.5 判定 2）：复测 18 的 CV 2.7609 与邻居同量级、`frame_peak` 回到满量程 ⇒ 基线那行是采集失败，不需要再测。
2. **`blaze period = 40` provisional**（§6.3）：settle 超时 + 最终峰值 1.50 counts。**已复测推翻**（§11.5 判定 1）：复测 40 的 CV 1.2587 落在 32/48 之间。留下的唯一待办是把 settle 的**探测时间序列**打出来（现在只打了最后一次探测）—— 两次黑帧都发生在探测阶段，这条诊断信息比再测一个点更有价值。
3. **预测位移 vs 实测位移：方向可用，标度与 1/P 形状不可用**（§6.4）：实测/预测 0.25–0.77，且实测的 1/P 指数只有 α = 0.48（预测是 1.00）。复测：**框固定 + 宽 ROI** 直接量整帧质心（§11.6 四条），同时直接量面板斜坡的相位幅值是否被削顶。
4. **settle 判据超时**（§2.3）：9/50 行，但其中只有 2 行的探测峰值低于满量程的 10%（即真黑帧）。相对容差 `tol = 0.02` 对这台相机可能过紧（读噪声 σ ≈ 0.101 counts，而容差按相对值算）。复测里又有 3 个配置超时（nmax_17, nmax_18, nmax_19），**同样没有一条是黑帧** ⇒ 判据确实偏紧，复测：把 `max_wait_s` 提到 12 s，或改用「探测值变化 < 2σ」的绝对判据。
5. **`100 px` 行饱和**（§4.3）：`frame_peak = box_peak = 255`。复测：该点单独降曝光（例如 5 ms）重测，才能给出它的真实峰值。
6. **`ee` ≡ `PIB`**：50 行里两者逐位相同，所以 `ee` / `ar` / `quality` 这一组里只有 `ar` 与 `quality` 带独立信息。报告与图里都不把 `ee` 当第二个指标 —— 否则会让人误以为两个独立指标互相印证。
7. **平场曝光阶梯缺失**（§4.2）：无法把「0 级峰值 → 方斑每像素」写成等式。补 0.05 / 0.2 / 1 / 5 / 20 ms 的平场帧 + FWHM，就能给出那条换算。
8. **每配置只测 1 次**：没有重复，因此**没有误差棒**。§3.3 里 1500 vs 1600 差 2.07e-04，这个量级低于任何可以分辨的单次噪声，所以「峰在哪个点」这件事本轮**不可判定**。复测批内各点相对邻居的偏差（≤ 6.5%）只能给出「这不是趋势上的点」这条弱判据，仍不是误差棒（§11.5 判定 6）。

## F-20261023-04 2.3 settle 判据超时（日志原文）

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：23
- **证据来源**：标题信号
- **来源报告**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_gs_square_scans_report.py`
- **关联排障条目**：T-shapetrials-20, T-shapetrials-10, T-shapetrials-14, T-shapetrials-37

| 段 | 配置 | 等待 (s) | 探测次数 | 探测峰值 | 最终 frame_peak | 差 | 旗标 |
|---|---|---|---|---|---|---|---|
| 边长扫描 | 100 | 8.03 | 13 | 255.00 | 255.00 | 0.00 | † |
| 边长扫描 | 300 | 7.76 | 12 | 99.00 | 99.50 | 0.50 | † |
| 边长扫描 | 400 | 8.42 | 8 | 101.00 | 101.00 | 0.00 | † |
| 边长扫描 | 600 | 8.22 | 8 | 137.00 | 140.00 | 3.00 | † |
| 边长扫描 | 800 | 8.43 | 8 | 123.00 | 124.50 | 1.50 | † |
| Zernike 阶数扫描 | 17 | 7.03 | 13 | 2.00 | 255.00 | 253.00 | † |
| Zernike 阶数扫描 | 10 | 7.03 | 12 | 255.00 | 255.00 | 0.00 | † |
| Zernike 阶数扫描 | 7 | 7.23 | 7 | 255.00 | 255.00 | 0.00 | † |
| 闪耀光栅扫描 | 40 | 7.03 | 13 | 2.00 | 1.50 | -0.50 | †‡※ |

读法：探测峰值与最终 `frame_peak` **相近**的行，说明取帧时画面已经到达它最终的电平，判据超时更可能是**判据过严**（相对容差 0.02 对这台相机的噪声偏紧），指标仍可用，只是形式上 provisional；两者**差距很大**或两者都远离满量程的行，才需要按不可信处理 —— 本轮的 `‡` 行（§9）正是后者。

## F-20261023-03 1.3 稳定性判据

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_gs_square_scans_report.py`
- **关联排障条目**：T-shapetrials-20, T-shapetrials-10, T-shapetrials-14, T-shapetrials-37

每次下发相位后丢弃 3 帧、等 0.5 s，再以相对容差 0.02 判定稳定，最长等 6.0 s，稳定后平均 4 帧。判据超时时采集脚本**仍然取帧**，但会打一条 `settle criterion not met … must be treated as provisional` —— 本报告把这些行标 `†`（共 9 行）。

## F-20261023-02 多轮重拟合（1000 px 目标 + 1201 px 窗，取消拒绝判定）

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[defocus_differentiable_20261023.md](../../../shape_trials/defocus_differentiable/defocus_differentiable_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_defocus_differentiable_report.py`
- **关联排障条目**：T-shapetrials-14

| 轮 | 正向重拟合 loss | 模型 CV² | 实测基线 | 实测候选 | 实测 Δ | 判定 |
|---|---|---|---|---|---|---|
| 1 | 0.8442 → 0.2798 | 56.938 → 49.923 | 4.55532 | 3.99548 | -0.55984 | 接受 |
| 2 | 0.8224 → 0.2934 | 35.250 → 31.207 | 6.04813 | 5.72641 | -0.32172 | 接受 |
| 3 | 0.8026 → 0.2922 | 25.730 → 22.903 | 4.01857 | 3.90137 | -0.11719 | 接受 |
| 4 | 0.7854 → 0.2921 | 19.584 → 17.478 | 5.63013 | 5.47057 | -0.15955 | 接受 |

该掩膜的 3σ = 0.1052；逐轮配对 Δ ∈ [-0.55984, -0.11719]，
其中 4/4 轮超过 3σ。

> ⚠️ **跨轮的实测绝对值不可比**：每轮起点是上一轮接受的相位，而 1000 px 掩膜的
> 中心又按本轮首帧重新冻结，基线本身会在轮间大幅跳动（本批 4.019–6.048）。
> 只有**同一轮内 A/B 配对 Δ**（同一掩膜、同一曝光、A-B-B-A 扣除漂移）才是有效判据。

两条曲线必须分开读：**模型 CV 会随重拟合单调下降**（模型越来越贴合当天数据），
**只有实测 CV 下降才代表光斑在变好**。60 px 目标的 4 轮里实测基线几乎不动
（全部被拒 ⇒ 已接受相位没推进），而 1000 px 目标那轮取消拒绝判定后实测连续下降。

## F-20261023-01 多轮重拟合（60 px 目标，拒绝判定开启）

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[defocus_differentiable_20261023.md](../../../shape_trials/defocus_differentiable/defocus_differentiable_20261023.md)
- **设备任务启动脚本**：`scripts/slm/generate_defocus_differentiable_report.py`
- **关联排障条目**：T-shapetrials-14

| 轮 | 正向重拟合 loss | 模型 CV² | 实测基线 | 实测候选 | 实测 Δ | 判定 |
|---|---|---|---|---|---|---|
| 1 | nan → nan | nan → nan | 1.06618 | 1.06355 | -0.00263 | 拒绝 |
| 2 | nan → nan | nan → nan | 1.06807 | 1.07803 | +0.00995 | 拒绝 |
| 3 | nan → nan | nan → nan | 1.06808 | 1.06948 | +0.00140 | 拒绝 |
| 4 | nan → nan | nan → nan | 1.07068 | 1.06943 | -0.00125 | 拒绝 |

该掩膜的 3σ = 0.0165；逐轮配对 Δ ∈ [-0.00263, +0.00995]，
其中 0/4 轮超过 3σ。

> ⚠️ **跨轮的实测绝对值不可比**：每轮起点是上一轮接受的相位，而 1000 px 掩膜的
> 中心又按本轮首帧重新冻结，基线本身会在轮间大幅跳动（本批 4.019–6.048）。
> 只有**同一轮内 A/B 配对 Δ**（同一掩膜、同一曝光、A-B-B-A 扣除漂移）才是有效判据。

## F-20261022-11 flat_norm (normalize)

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[spgd_drift_cancel_loop_20261022.md](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md)
- **设备任务启动脚本**：`scripts/slm/spgd_drift_cancel_loop.py`
- **关联排障条目**：待归纳

- 退出码 0, 墙钟 653.4s, recorder 行数 33
- 增益摆幅 67.7% (共 200 次读出)
- dec=0.406, late_gain=-0.8%, verdict=not-converging
- R²(J~max_brt)=0.018, max_brt 摆幅=8.6%
- |ΔJ| 均值=0.0345, 中位=0.0301, 噪声门零置 29 轮

## F-20261022-10 abba (observe, abba)

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[spgd_drift_cancel_loop_20261022.md](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md)
- **设备任务启动脚本**：`scripts/slm/spgd_drift_cancel_loop.py`
- **关联排障条目**：待归纳

- 退出码 0, 墙钟 591.6s, recorder 行数 33
- 增益摆幅 69.2% (共 265 次读出)
- dec=0.562, late_gain=+0.3%, verdict=not-converging
- R²(J~max_brt)=0.030, max_brt 摆幅=64.1%
- |ΔJ| 均值=0.0285, 中位=0.0249, 噪声门零置 29 轮

## F-20261022-09 baseline (observe)

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[spgd_drift_cancel_loop_20261022.md](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md)
- **设备任务启动脚本**：`scripts/slm/spgd_drift_cancel_loop.py`
- **关联排障条目**：待归纳

- 退出码 0, 墙钟 411.9s, recorder 行数 33
- 增益摆幅 41.5% (共 137 次读出)
- dec=0.594, late_gain=-0.2%, verdict=not-converging
- R²(J~max_brt)=0.071, max_brt 摆幅=40.9%
- |ΔJ| 均值=0.0307, 中位=0.0303, 噪声门零置 30 轮

## F-20261022-08 control (off)

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[spgd_drift_cancel_loop_20261022.md](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md)
- **设备任务启动脚本**：`scripts/slm/spgd_drift_cancel_loop.py`
- **关联排障条目**：待归纳

- 退出码 0, 墙钟 216.7s, recorder 行数 33
- dec=0.531, late_gain=+0.6%, verdict=random-walk
- R²(J~max_brt)=0.000, max_brt 摆幅=5.6%
- |ΔJ| 均值=0.0349, 中位=0.0310, 噪声门零置 29 轮

## F-20261022-07 逐变体明细

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[spgd_drift_cancel_loop_20261022.md](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md)
- **设备任务启动脚本**：`scripts/slm/spgd_drift_cancel_loop.py`
- **关联排障条目**：待归纳

### control (off)

- 退出码 0, 墙钟 216.7s, recorder 行数 33
- dec=0.531, late_gain=+0.6%, verdict=random-walk
- R²(J~max_brt)=0.000, max_brt 摆幅=5.6%
- |ΔJ| 均值=0.0349, 中位=0.0310, 噪声门零置 29 轮

### baseline (observe)

- 退出码 0, 墙钟 411.9s, recorder 行数 33
- 增益摆幅 41.5% (共 137 次读出)
- dec=0.594, late_gain=-0.2%, verdict=not-converging
- R²(J~max_brt)=0.071, max_brt 摆幅=40.9%
- |ΔJ| 均值=0.0307, 中位=0.0303, 噪声门零置 30 轮

### abba (observe, abba)

- 退出码 0, 墙钟 591.6s, recorder 行数 33
- 增益摆幅 69.2% (共 265 次读出)
- dec=0.562, late_gain=+0.3%, verdict=not-converging
- R²(J~max_brt)=0.030, max_brt 摆幅=64.1%
- |ΔJ| 均值=0.0285, 中位=0.0249, 噪声门零置 29 轮

### flat_norm (normalize)

- 退出码 0, 墙钟 653.4s, recorder 行数 33
- 增益摆幅 67.7% (共 200 次读出)
- dec=0.406, late_gain=-0.8%, verdict=not-converging
- R²(J~max_brt)=0.018, max_brt 摆幅=8.6%
- |ΔJ| 均值=0.0345, 中位=0.0301, 噪声门零置 29 轮

## F-20261022-06 8. 调度、产物及工程准备

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[physical_forward_defocus_plan_20261022.md](../../../shape_trials/physical_forward_defocus_plan_20261022.md)
- **设备任务启动脚本**：`scripts/slm/hw_gs_defocus_probe.py`（正文推断）
- **关联排障条目**：待归纳

每组采集墙钟预算建议 `540 s`，超时保留检查点；拆分短组便于设备共享。
该预算是调度限制，实际完成轮数必须落盘，不把请求轮数当作已完成轮数。
所有新数据使用唯一会话目录，例如：

```text
data/debug/physical_forward_defocus/<YYYYMMDD_HHMMSS>/
  session.json
  health/ focus/ geometry/ response/
  dataset/{uncompensated,compensated}/
  fits/{M0,M1,M2,M3,M4}/
  inverse/ replay/ logs/
```

输出目录已存在则拒绝覆盖；续采必须验证设备/校正/相位文件指纹并显式登记。
每个分组只引用本会话产物，禁止静默回退到历史相位；失败分组禁止依赖项继续执行。
`plan_20261022.json` 是已有离焦/Zernike 27 组计划，不能直接视为本方案的迁移学习采集计划。

| 准备项 | 已有工具 / 需要补充 |
| --- | --- |
| 聚焦、彗差、去倾斜 | 已有 `alignment_probe`、`focus_probe`、`hw_gs_defocus_probe.py`；按当前设备复测 |
| 几何/已知相位叠加 | 已有 `model_in_loop_hw_runbook.py`、会话标定；需核对所有阶段一致叠加 |
| SLM 响应 | 新增衍射效率工具已有工作区代码；需离线测试、几何 `.npz` 与阶次可分辨检查 |
| M1/M2 物理预测适配 | 复用 `ZernikeCoefficientOptimizer` 和公共传播；先核对新误差链单位与 Step B 一致性 |
| M3 可训练照明及分支数据集 | 待补参数训练、数据划分、固定 CCD 网格评价及序列化接口 |
| 一键编排 | 待将本计划转为配置驱动采集/拟合/验收；本次只拟定方案，不声称已完成实现 |

## F-20261022-05 3. 曝光偏置：有实际影响，但单独校正不能解决 CV

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[physical_forward_sampling_20261022_r2.md](../../../shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md)
- **设备任务启动脚本**：`scripts/slm/diagnose_defocus_sampling.py`（正文推断）
- **关联排障条目**：T-shapetrials-16, T-shapetrials-01, T-shapetrials-41

补充曝光：C 为 `0.307/0.769/1.539/3.079/1.539 ms`，U 为 `7.510/18.777/37.554/75.109/37.554 ms`。无饱和；前 9 组稳定，第 10 组 U 重复档超时，不作为有效响应验证样本。随后延长最大等待至 `30 s`，保留 `stable_tol=0.05`，固定 U `37.554 ms` 重复 3 次，均稳定。3 次原始圆盘积分为 `428383.8/430390.0/431368.8 counts`；与较早同曝光读数存在漂移，因此不能拿后来的重复强行替代前面失败记录。

逐像素模型为两种固定相位的独立曝光斜率与共享非负截距：

```text
counts_p(t, branch) = slope_p,branch * t + offset_p
```

每个相位首次出现的曝光档用于拟合，重复档仅用于验证；稳定失败全部排除。无真实遮光暗场，`offset_p` 只能称未遮光（含杂散光）条件下的仿射截距估计，可能受低光非线性、光路漂移和空间结构变化影响，不能认定为纯电子暗偏置。无约束截距约 `9.86%` 像素为负；约束后截距的 `5/50/95%` 分位为 `0.000/0.470/1.580 counts`。唯一有效 C 重复档的预测 RMSE 为 `0.275 counts`；U 在该组没有有效重复验证，三次后续固定曝光只能补充重复性证据。校正后的全部诊断像素约 `10.85%` 为负，已完整保存，未截断。

因此本轮不把大面积截距忽略，也不将这种校正直接升级成相机通用响应标定。当前档位足以检查局部仿射偏置，仍不足以稳定辨识双指数/Bezier 等高自由度模型。

**曝光偏置的 SLM 相位与 CCD 远场**（`response_bias_20261022_r2/`）：

## F-20261022-04 0.2 实验条件与环境

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[physical_forward_sampling_20261022_r2.md](../../../shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md)
- **设备任务启动脚本**：`scripts/slm/diagnose_defocus_sampling.py`（正文推断）
- **关联排障条目**：T-shapetrials-41, T-shapetrials-01, T-shapetrials-16

与上一轮完全相同的光路与设备，未移动任何光学元件：

| 项 | 值 |
|---|---|
| 系统 | 2f 傅里叶系统（SLM 前焦面 → 傅里叶透镜 → CCD 后焦面） |
| SLM | Santec #1，控制器 `22030108`，面板 `1920×1200` |
| 相机 | Daheng `FJB24112232`，全帧 `2592×1944` |
| 波长 | `1064 nm` |
| 相机位置 | 保持主动离焦工作点，全程固定 |
| 模型起点 | 冻结上一轮 M4 拟合（几何、光轴截距、入射振幅、Noll 5–11 残余像差、增益、背景） |
| 稳定判据 | `stable_tol=0.05`，超时组保留失败原值并从响应拟合中排除 |
| 采集时段 | 2026-10-22 18:50 – 19:08 |
| 采集规模 | 新增设备数据 19 组、95 张原始帧（另含分析用输入数组与派生校正图像） |

## F-20261022-03 2. 18:11–18:17 聚焦与两个彗差方向探测

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：19
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[physical_forward_defocus_live_20261022.md](../../../shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md)
- **设备任务启动脚本**：`scripts/slm/capture_defocus_forward_dataset.py`（正文推断）
- **关联排障条目**：待归纳

数据：`alignment_20261022_1812/`。复用 `ao_shaping.tools.slm.panel.alignment_probe` 与已有焦度扫描。面板 `(960,600)`、半径 `450 px` 是初始探测覆盖设置，尚不是本次照明中心和范围的独立测量。

| 项目 | 结果 |
| --- | --- |
| 候选最佳补偿焦度 | `+0.5606821133007323 m⁻¹` |
| SLM 等效补偿焦距 | `1783.5418257111967 mm` |
| 平相位 FWHM | 约 `88.81 px` |
| 候选聚焦 FWHM | 约 `14.06 px` |
| 峰值/曝光增益 | `31.359632520449363` |
| 局部半曝光复测比 | `1.066079295154185` |

扫描期间部分相位切换触发稳定等待超时，故只作为焦度候选，后续采用独立重复参考。输出同时含 `+0.686 m⁻¹` 的抛物线拟合备注与 `+0.561 m⁻¹` 的最终离散最佳点；以实际点数据及后续重放为准，不能仅按备注使用焦度。彗差扫描保留候选 `(3,-1)=+0.375 rad`、另一方向为零；最终扫描不对称度约 `0.15608 -> 0.12781`，尚未以独立固定曝光重放证明该彗差候选的改善。后续 U/C 对照只使用聚焦相位，不将彗差候选混入离焦效应比较。

## F-20261022-02 1.4 今天四轮 campaign 的失败链

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[experiment_summary_20261022.md](../../../shape_trials/experiment_summary_20261022.md)
- **设备任务启动脚本**：`scripts/slm/analyze_model_in_loop_loss.py`（正文推断）
- **关联排障条目**：T-shapetrials-02

| 本地时间 | 会话 | 配置 | 结局 | 关键读数 | 根因 |
|---|---|---|---|---|---|
| 13:32:50 | `20261022_133250` | 5 ms / 300 px 窗 | `bench_outside_model`（几何自检判拒） | 平场光斑 **FWHM 48.1 px** 占 300 px 窗口的 **16% > 15%** 门限；相关 0.7264 **仍过** 0.5 门槛 ⇒ 门禁单独报告 | 未做瞳面焦面矫正：光斑本身就太宽（常驻 9.7 mm 离焦）。相关门槛看不见这一层 |
| 13:53:18 | `20261022_135318` | 30 ms / 360 px 窗 | `aborted`（sweep 抛 `RuntimeError: Daheng CCD saturated during sweep`） | **离焦响应其实是好的**：flat 43.0 px → defocus−1.50 **35.9 px** → +1.50 **42.5 px**；但 defocus+2.50 峰值 207 → **+4.00 峰值 255 饱和** | 曝光给太高 + 大离焦档把 CCD 打饱和，异常点在几何标定**之前**就中断 |
| 15:33:56 | `20261022_153356` | 20 ms / 360 px 窗 / L1 | 无 `summary.md`、无 `stage.log`（campaign 中止） | SLM 身份读成 **`optionboardID(ReadSO) 23020027`**（其余各轮都是 `driveboardID 22030108`）；**5 ms 即饱和**（峰值 255）、FWHM **20.3 px**；面板扫描：**配对**漂移 2.54%（限 5%）没超，但**会话**漂移 **19.6%**（限 5%）与**会话位移 12.18 px**（限 3.0 px）都超了，20 个位置里 15 个的 \|delta\| ≤ 0.0195（噪声级）、另 5 个冲到 0.056–0.515 ⇒ 扫描判不出照明中心 | **驱动板不应答** → 驱动静默回退到选板 ID → 面板不调制 → 整轮数据无效且零报错。已有修复：`Santec.require_drive_board()`（`src/ao_shaping/drivers/slm/santec/driver.py:900`，提交 `ef3bb0ac`），回退到选板 ID 时日志从 debug 提到 warning |

…（正文截断，完整证据见来源报告）

## F-20261022-01 1. 因果链：一次运行 → 三次判定 → 四轮失败

- **日期**：2026-10-22　**状态**：未标注　**证据密度**：19
- **证据来源**：标题信号
- **来源报告**：[experiment_summary_20261022.md](../../../shape_trials/experiment_summary_20261022.md)
- **设备任务启动脚本**：`scripts/slm/analyze_model_in_loop_loss.py`（正文推断）
- **关联排障条目**：T-shapetrials-02

### 1.1 起点：2026-10-21 的 MIL 单次运行

[model_in_loop_record_20261021_172309.md](model_in_loop/model_in_loop_record_20261021_172309.md) 记录了 `20261021_172236` campaign 的 `baseline_a` 变体（运行目录 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309`）：

| 对象 | 复合分数 | CV | EE | IoU |
|---|---|---|---|---|
| 平场（实测） | 0.4025 | 0.2650 | 0.1438 | 0.3375 |
| **模型预测**的整形结果 | **0.4837** | 0.1099 | 0.2055 | 0.4937 |
| 整形后（实测） | **0.3451** | 0.5195 | 0.1365 | 0.2109 |

**模型以为自己把光斑整成了矩形，实验系统给回的是一团更散的光。** 对比择优因此判定整形没有打赢平场（0.3451 ≤ 0.4025），落盘的 `best_phase.npy` 是**全零的平场相位**，运行状态 `bake_off_rejected`。

同一份报告还给出两个关键读数：(1) 几何标定的自述（`bench_geometry.json` 的 `calibration_notes`）：`waist NOT identifiable, flat-top default`；两条焦面标度路径互相差 **215%**（ramp sweep 给出 `S=9391 cam px per 1/period`，FOV 比给出 `0.415`）；联合相对 RMS **28.1%**。(2) 实测平场 FWHM **40.578 px**（远场 8.638 px）—— 这与「模型假设实验系统已在焦面」直接矛盾。

### 1.2 损失审计给出的三条判定

**MIL 损失审计** —— 产物在 `logs/mil_loss_audit/20261022_100603/`（`summary.md` / `audit.json` / `candidates.json`），由 `scripts/slm/analyze_model_in_loop_loss.py` 离线复算，**本文不重算**。扫描 110 次运行（硬件 79、仿真 31）。

| 假设 | 判定 | 关键数字（出处：审计 `summary.md` §0） |
|---|---|---|

…（正文截断，完整证据见来源报告）

## F-20261021-18 6.4 SLM 内存写入的 USB 错误（-10032）断了大面积变体

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_hw_ab_20261021.md](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_ab.py`（正文推断）
- **关联排障条目**：T-shapetrials-10, T-shapetrials-29

- 现象: 大面积变体（`large_1000`）在会话几何 sweep 阶段写 SLM 内存时抛 `SantecError: 写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)`，sweep 子进程以退出码 1 结束，于是该变体既没有几何也没有 recorder 产物。
- 后果: campaign 在该变体上中止（`campaign_state: aborted`），大面积变体只留下全板定位与 sweep 的部分帧。
- 证据路径:
  - `data/debug/model_in_loop_hw_ab/20261021_172236/large_1000/stage.log`（驱动异常栈 + `Error: session geometry rejected`）
  - `data/debug/model_in_loop_hw_ab/20261021_172236/manifest.json`（该变体 exit_code = 1, outcome = failed）
  - 驱动侧: `src/ao_shaping/drivers/slm/santec/driver.py::_write_to_memory`（错误码 -10032 的抛出处）

## F-20261021-17 3.3 large_1000 的记录

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_hw_ab_20261021.md](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_ab.py`（正文推断）
- **关联排障条目**：T-shapetrials-29, T-shapetrials-10

- campaign 备注: the runner exited with code 1 and recorded no summary
- 退出码: 1
- runner 的错误行: `Error: session geometry rejected; evidence in D:\Projects\TIFO\AO-shaping\data\debug\model_in_loop_hw_ab\20261021_172236\large_1000\debug\slm_model_in_loop\20261021_180653: Command '['D:\\Projects\\TIFO\\AO-shaping\\.venv\\Scripts\\python.exe', 'D:\\Projects\\TIFO\\AO-shaping\\scripts\\slm\\model_in_loop_hw_runbook.py', '--out', 'D:\\Projects\\TIFO\\AO-shaping\\data\\debug\\model_in_loop_hw_ab\\20261021_172236\\large_1000\\debug\\slm_model_in_loop\\20261021_180653\\session_geometry', '--pupil-center', '960,720', '--region', '128', '--far-field-size', '1024', '--collect-disc', '450', '--zernike-radius', '450', '--slm-number', '1', '--slm-wavelength', '1064', '--cam-type', 'daheng', '--cam-id', '0', '--exposure-ms', '20', '--stage', 'sweep']' returned non-zero exit status 1.`

## F-20261021-16 3.2 baseline_b 的记录

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_hw_ab_20261021.md](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_ab.py`（正文推断）
- **关联排障条目**：T-shapetrials-29, T-shapetrials-10

- campaign 备注: status=bake_off_rejected, accepted rounds=1, best phase=yes
- 交接判定: `review_required`，门槛 phase_saved=通过, accepted_round=通过, cv=未通过, ee=未通过, iou=未通过, geometry=通过, holdout=通过, beats_flat=未通过
- 退出码: 0

## F-20261021-15 3.1 baseline_a 的记录

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_hw_ab_20261021.md](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md)
- **设备任务启动脚本**：`scripts/slm/model_in_loop_hw_ab.py`（正文推断）
- **关联排障条目**：T-shapetrials-29, T-shapetrials-10

- campaign 备注: status=bake_off_rejected, holdout rejections=0
- 交接判定: `review_required`，门槛 phase_saved=通过, accepted_round=通过, cv=未通过, ee=未通过, iou=未通过, geometry=通过, holdout=通过, beats_flat=未通过
- 退出码: 0

## F-20261021-14 zernike_order_nmax25  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax25 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=25 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 25

## F-20261021-13 zernike_order_nmax20  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax20 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=20 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 20

## F-20261021-12 zernike_order_nmax15  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax15 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=15 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 15

## F-20261021-11 zernike_order_nmax11  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax11 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=11 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 11

## F-20261021-10 zernike_order_nmax8  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax8 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=8 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 8

## F-20261021-09 zernike_order_nmax6  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax6 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=6 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 6

## F-20261021-08 zernike_order_nmax4  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax4 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=4 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 4

## F-20261021-07 zernike_order_nmax3  [failed, 1 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_order_nmax3 --group-meta role=zernike_order --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta n_max=3 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --spgd-epochs 150 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz --orders 3

## F-20261021-06 zernike_stage_a_6  [failed, None 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_stage_a_6 --group-meta role=zernike_stage_a --group-meta chunk=6/6 --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta chunk_epochs=45 --group-meta total_epochs=250 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --epochs 250 --gs-iters 200 --stage-a-only --chunk-epochs 45 --time-budget-s 540 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz

## F-20261021-05 zernike_stage_a_5  [failed, None 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_stage_a_5 --group-meta role=zernike_stage_a --group-meta chunk=5/6 --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta chunk_epochs=45 --group-meta total_epochs=250 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --epochs 250 --gs-iters 200 --stage-a-only --chunk-epochs 45 --time-budget-s 540 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz

## F-20261021-04 zernike_stage_a_4  [failed, None 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_stage_a_4 --group-meta role=zernike_stage_a --group-meta chunk=4/6 --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta chunk_epochs=45 --group-meta total_epochs=250 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --epochs 250 --gs-iters 200 --stage-a-only --chunk-epochs 45 --time-budget-s 540 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz

## F-20261021-03 zernike_stage_a_3  [failed, None 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_stage_a_3 --group-meta role=zernike_stage_a --group-meta chunk=3/6 --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta chunk_epochs=45 --group-meta total_epochs=250 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --epochs 250 --gs-iters 200 --stage-a-only --chunk-epochs 45 --time-budget-s 540 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz

## F-20261021-02 zernike_stage_a_2  [failed, None 行]

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/run_gs_refine_zernike_sweep.py --group zernike_stage_a_2 --group-meta role=zernike_stage_a --group-meta chunk=2/6 --group-meta phase=hardware_gs --group-meta exposure_ms=0.2 --group-meta defocus_focal_mm=1523.8 --group-meta chunk_epochs=45 --group-meta total_epochs=250 --cam-type daheng --cam-id 0 --exposure-time-ms 0.2 --cam-size 256 --beam-radius-px 450 --slm-number 1 --epochs 250 --gs-iters 200 --stage-a-only --chunk-epochs 45 --time-budget-s 540 --lr 0.01 --delta 0.02 --max-energy-loss 0.6 --seed 0 --defocus-focal-mm 1523.8 --save-images --out data/debug/hw_zernike_sweep_20261021 --stage-a-in data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz

## F-20261021-01 ⚠ 第二轮那 11 个组的原始记录已被第三轮的失败尝试覆盖

- **日期**：2026-10-21　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/hw_defocus_zernike/artifacts/README.md)
- **设备任务启动脚本**：`scripts/slm/hw_gs_defocus_probe.py`（正文推断）
- **关联排障条目**：T-shapetrials-02

**`round2_20261021/hw_groups_20261021/` 下 11 个组目录（3 个离焦/噪声组
`dz_noise_hw_gs` / `dz_scan_hw_gs` / `dz_scan_model_gs` + 8 个远场补拍组
`zernike_farfield_nmax{3,4,6,8,11,15,20,25}`）里的 JSON/CSV，是 2026-10-21
15:57–16:01 那次**第三轮首次尝试**写进去的，不是第二轮原始数据**。**

第二轮采集时这 11 个组写的是同一批目录，第三轮首次尝试又写了一遍，把它们顶掉了；
第二轮那一份已经不在磁盘上。所以：

- 本目录归档的是**现存**的那一份，**不是**第二轮原始数据 —— 不要拿它复核第二轮正文的数字；
- 同目录下 `groups_manifest.json` / `manifest.json`（16:01）同样是第三轮那次写的；
  `plan.json`（15:23）是第二轮自己的采集计划；
- `zernike_stage_a_1/`（15:56）是第三轮的 Stage A 第一块，**不是**第二轮的；
  第二轮自己的 Stage A 在 `zernike_stage_a/`（13:40）；
- **第二轮自己的泽尼克阶数扫描是完好的**：`hw_zernike_sweep_20261021/zernike_order_nmax{3,4,6,8,11,15,20,25}/`
  里的 `summary.json` / `spgd_nmax*.csv` / `before_nmax*.png` / `after_nmax*.png`
  时间戳是 13:43–14:12，正是第二轮那一轮 —— 第二轮报告里的阶数结论与那 16 张图都出自这里。

第一轮 `round1_20261020/` 下的东西**全部**是第一轮自己的（时间戳 2026-10-20 11:19–11:45），
未被后来的任何一次采集覆盖。

## F-20261020-06 zernike_farfield_nmax25  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax25 --group-meta role=zernike_farfield --group-meta n_max=25 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy --dz-mm 0

## F-20261020-05 zernike_farfield_nmax20  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax20 --group-meta role=zernike_farfield --group-meta n_max=20 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy --dz-mm 0

## F-20261020-04 zernike_farfield_nmax15  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax15 --group-meta role=zernike_farfield --group-meta n_max=15 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy --dz-mm 0

## F-20261020-03 zernike_farfield_nmax11  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax11 --group-meta role=zernike_farfield --group-meta n_max=11 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy --dz-mm 0

## F-20261020-02 zernike_farfield_nmax8  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax8 --group-meta role=zernike_farfield --group-meta n_max=8 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy --dz-mm 0

## F-20261020-01 zernike_farfield_nmax6  [failed, None 行]

- **日期**：2026-10-20　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)
- **设备任务启动脚本**：`scripts/slm/generate_hw_defocus_zernike_report.py`
- **关联排障条目**：T-shapetrials-06

D:\Projects\TIFO\AO-shaping\.venv\Scripts\python.exe scripts/slm/hw_gs_defocus_probe.py --execute --group zernike_farfield_nmax6 --group-meta role=zernike_farfield --group-meta n_max=6 --group-meta phase=zernike_fit --group-meta exposure_ms=0.2 --out-root data/debug/hw_groups_20261020 --defocus-focal-mm 1597.4 --exposure-ms 0.2 --frames 4 --gs-phase data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy --dz-mm 0

## F-20261019-01 7. 指标陷阱: 质心自动缩放框会刷分

- **日期**：2026-10-19　**状态**：未标注　**证据密度**：11
- **证据来源**：标题信号
- **来源报告**：[gs_defocus_sim_20261019.md](../../../shape_trials/gs_defocus_sim/gs_defocus_sim_20261019.md)
- **设备任务启动脚本**：`scripts/slm/generate_gs_defocus_sim_report.py`
- **关联排障条目**：待归纳

主判据若用"质心跟踪 + σ 缩放边长"的自适应框, 框会跟着光斑一起变大 —— 实测框边长从 43 px 涨到
104 px（G3 在 Δz/Δz_blur=+0.5 处）, σ 在 Δz=50 mm 上相对焦面涨到 **9.06×**,
于是"最优离焦"被推到 **+3.87 rad**（非物理值; 正侧更直接顶到搜索区间端点
-4.00 rad）, 而"均匀度变好"其实是"测量区域变大"。定尺框下同一组的真实最优是
**+0.34 rad**（正侧 -0.34 rad）。

本调查中这个陷阱出现 **四次**, 其中一次藏在 `group_ceilings` 块里: 用自适应框会把 H4 的失败
掩盖成与 H3 并列（0.8477 vs 0.8480）,
而用定尺框看 H4 在 §5 里是 0.0279 的框内 PIB。

**规则**: 跨 Δz 的任何数字, 先确认判据的框是否随 Δz 变; 所有结论必须用**固定物理尺度框**。

另一个未解释项: H3 在焦面（cv_box 0.0735）反而**略差**于焦后
（Δz=5 mm 的 0.0718）, 幅度约 2%, 可能落在数值噪声内但**未证实** —— 如实标注为未解释,
不编理由。

## F-20261016-04 本次实验失败的记录

- **日期**：2026-10-16　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_uniformity_live_20261016.md](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md)
- **设备任务启动脚本**：`src/ao_shaping/gui/slm/bench_settings.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-05, T-shapetrials-07, T-shapetrials-20

`measure_illuminated_radius` 首次调用报 `CCD saturates at minimum exposure`。
事后单独诊断（`data/debug/bench_settings/20261017_ladder_diag.log`）阶梯本身正常
（0.02/0.04/0.08/0.16/0.32 ms → 峰值 21/36/66/124/241），且三种面板状态
（平场 / 全板随机相位 / 128 px 载波光栅）阶梯形态一致
（`20261017_slm_state_diag.log`），故**不是** SLM 残留图案或阶梯实现的问题，
应归为当时光路状态的一次瞬态。代码按设计**拒绝**而非猜测，此行为保留。
同一次调用里紧跟着的 `上限 0.2430 ms / 峰值 255/255` 则是缺陷 B，
两者不要混为一谈。

## F-20261016-03 实现时踩的坑：测试把这个 bug 一起复刻了

- **日期**：2026-10-16　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_uniformity_live_20261016.md](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md)
- **设备任务启动脚本**：`src/ao_shaping/gui/slm/bench_settings.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-05, T-shapetrials-07, T-shapetrials-20

首版读的是 `getattr(flat, "fwhm", None)`，而真实类型
`SpotMeasurement` 的字段名是 **`fwhm_px`** —— 于是 `getattr` 恒返回 `None`，
「按光斑缩放」那段**永远不会生效**，实验仍会按绝对 3 px 拒。

更值得记的是它没被测试抓住：测试里我手写
`SimpleNamespace(fwhm=...)`，**复刻了同一个错名**，所以绿着。
这与仓库里那条「单指标会骗人」同源——**手搓替身照抄了实现者的假设，就不再验证任何东西**。

已修，并补一条断言直接检查真实 dataclass 的字段名：

```
assert "fwhm_px" in {f.name for f in dataclasses.fields(SpotMeasurement)}
assert "fwhm" not in ...
```

即：替身可以假，但**字段契约必须对着真实类型验一次**。

## F-20261016-02 整轮漂移判据用错了物理量（2026-10-17 10:59 实验拒绝）

- **日期**：2026-10-16　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_uniformity_live_20261016.md](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md)
- **设备任务启动脚本**：`src/ao_shaping/gui/slm/bench_settings.py`（正文推断）
- **关联排障条目**：T-shapetrials-20, T-shapetrials-02, T-shapetrials-05, T-shapetrials-07

GUI 自动标定在实验上报 `session flat drift 7.9% exceeds 5.0%` 并中止。
逐行核对 `panel_locate` 后确认：**这个判据量的是强度，而强度漂移早已被逐点归一化
抵消，真正会让定位失效的位移却完全没检查。**

- 每个网格点的读数是 `(before_flat, candidate, after_flat)` 三元组，
  `_paired_delta` 用 `(before+after)/2` 作参考再取相对变化 —— 即每次测量都
  **自带当刻平场基准**，整轮的功率变化在这一步已被除掉。
- 而 `session_drift` 比的是首个 `flat_before_energy` 与末个 `flat_after_energy`
  的**绝对能量**，6 分钟内的激光功率变化直接落进去。
- 本实验系统的功率漂移本就很大（同一会话实测平场峰值 63 → 77 → 79 → 90），
  所以 7.9% 触发的是**正常的光强变化**，不是失稳。

已改：**整轮判据改为平场质心位移**（`session_shift_px`，默认限 3.0 相机px），
强度比降级为报告项并在日志里说明为何不影响定位。新增
`--panel-scan-max-session-shift-px`（0 = 关闭）。

⚠️ 这**改写了一条既有测试断言**：`test_scan_reports_session_drift_and_rejects_unstable_run`
原本断言 110% 强度漂移必须被拒。该断言编码的正是这个缺陷，故改为「必须通过」，
并新增 `test_scan_rejects_a_beam_that_moved` 用纯平移场景覆盖新的强制判据。

## F-20261016-01 实测中的一次假读数（记录，因为工具当时没有拒绝）

- **日期**：2026-10-16　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_uniformity_live_20261016.md](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md)
- **设备任务启动脚本**：`src/ao_shaping/gui/slm/bench_settings.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-05, T-shapetrials-07, T-shapetrials-20

首次 x 轴扫描跑在**相机未接入**的状态下：软件侧句柄正常
（SLM open 成功、内存写入成功、相机 open 成功 2592×1944），但画面无光。
工具当时输出 `core_fraction=0.0010`、全程 `rel≈1.0`，并给出
「extent ends near 120 px」的**自信结论** —— 那是底噪的伪影。
根因是当时曝光给到 1.0 ms，在有光时早已饱和；相机接入后同一命令峰值
63/255（0.1 ms），形态完全不同。

已加护栏：平场参考 `core_fraction <= 0` 时抛错而非继续评分（本次实验复测
平场参考 0.0101–0.0150，正常）。这条护栏写进了
`tests/ao_shaping/tools/slm/test_beam_extent_sweep.py`。

## F-20261015-03 面板宽扫：因调整光路而作废

- **日期**：2026-10-15　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_live_20261015.md](../../../shape_trials/model_in_loop/model_in_loop_live_20261015.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/panel/panel_locate.py`（正文推断）
- **关联排障条目**：待归纳

原始数据：`data/debug/slm_panel_locate/20261015_152101/`。以面板 x=`420,690,960,1230,1500`、y=`230,450,670,890` 扫描半径 220 像素的随机相位盘；每个候选保存前后平场及候选 CCD 全帧，曝光 0.020 ms，每读数平均 2 帧。最初平场峰值约 44/255、零级 CCD 坐标约 `(1307,964)`，没有饱和。

扫描期间平场发生两次阶跃：峰值约 **47→15→2/255**。候选 `(1230,890)` 的前后平场能量漂移 **81.4%**，整轮起末漂移 **110.5%**，超过 5% 守卫；扫描进程退出码 1，设备正常释放。操作者随后确认期间确有光路或功率调整。因此 `summary.json` 中按混合光路状态算出的 `(960,890)` **不是有效入射中心**，也不能拿该轮候选强弱与历史 `(960,670)` 比较。本次没有使用这些数据更新几何或启动 Step A/Step B。

## F-20261015-02 实验目的

- **日期**：2026-10-15　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[model_in_loop_live_20261015.md](../../../shape_trials/model_in_loop/model_in_loop_live_20261015.md)
- **设备任务启动脚本**：`src/ao_shaping/tools/slm/panel/panel_locate.py`（正文推断）
- **关联排障条目**：待归纳

上一轮（2026-10-14）虽然跑出了多形状结果，但两件前置条件都没坐实：面板入射
位置是**上一轮**扫出来的，传播几何是**上一日**的标定值。本轮的目标**不是**
再出一次形状结果，而是**先确认实验系统处于可测状态**：

1. **重扫面板入射位置**——上一轮用 `(960,670)`，那是"高响应区内的**工作
   位置**，非精确光束中心"；不重扫就无法归因任何下游差异。
2. **验证光路/功率在采集窗口内稳定**——本轮扫描期间出现了平场峰值 47→15→2/255
   的两次阶跃（候选前后能量漂移 81.4%、整轮起末 110.5%，远超 5% 守卫），
   守卫正确触发并以退出码 1 退出。
3. **固定曝光下确认短时稳定性**——用固定 0.020 ms 平场短复测（21 s）给出
   该曝光下的实际漂移量级。

因此本轮是**预检**：一旦发现光路不稳，就**不下发任何新形状**。宁可空跑一轮，
也不在不稳定的光路上采出无法解释的数据。

**本轮结论**：面板宽扫**作废**——扫描期间平场峰值 47→15→2/255 两次阶跃，候选前后能量漂移 81.4%、整轮起末 110.5%（远超 5% 守卫，守卫正确触发、退出码 1），操作者确认期间确调光路/功率，故 `(960,890)` 不可作为入射中心；固定 0.020 ms 平场短复测（21 s）显示该曝光下短时稳定（曝光回读六次均 0.020 ms，峰值 19.5–20/255，固定 ROI 能量 10,843.5–10,899.5、极差 ≈ 均值 0.52%），**仅证明该 21 s 窗口内平场稳定**，不可外推到闭环时段。本轮未下发任何新形状、未修改在线优化算法、不宣称任何新形状已生成；恢复实验须先获光路/功率稳定确认，重扫面板入射位置并独立验证几何，再在固定安全曝光下重放（前序状态与对照见 [2026-10-14 报告](model_in_loop_live_20261014.md)；#115/#134 的验收条件均未满足，U-Net 未获准进入实验 Step B）。

## F-20261015-01 3. 通用规程（每一项都适用，违反则数据不可用）

- **日期**：2026-10-15　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)
- **设备任务启动脚本**：`scripts/slm/run_gs_refine_zernike_sweep.py`（正文推断）
- **关联排障条目**：T-shapetrials-10, T-shapetrials-15, T-shapetrials-43

1. **交错重放**：每组候选按 `原相位 → 候选相位 → 原相位` 重放，第二轮逆序，取均值。
   这是本仓库既有纪律（`gs_uniformity_live_20261015` 即如此），用于抵消光路漂移。
2. **不追求逐位复现**：硬件闭环每次读出都带器件噪声。种子只锁定 SPGD 扰动符号，
   **不锁定测量**。判据用近似复现 + 重放配对，永远不用等号。
3. **固定 ROI 与遮罩**：整个 run 内不得重定位。
4. **先测噪声地板**：任何"改善"必须大于噪声地板才可采信（H2 是其余所有项的前置）。
5. **统计唯一入口**：配对检验 / `cohens_dz` / `holm_bonferroni` 一律用
   `ml/zernike/eval_stats.py`，**禁止在脚本里复制第二份实现**。
   配对轴只能是"同 seed 配 seed、同折配折"。
6. **背景处理**：CCD 帧含对称读出噪声，约一半像素为负。先减帧中位数再算 CV/PIB
   （`prepare_frame`），否则 `PIB > 1`。

---

## F-20261014-02 主仓库合并核查（16:48 报错后）

- **日期**：2026-10-14　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_live_20261014.md](../../../shape_trials/model_in_loop/model_in_loop_live_20261014.md)
- **设备任务启动脚本**：`scripts/slm/generate_shape_trial_profiles.py`（正文推断）
- **关联排障条目**：待归纳

主仓库 `banckend` 合并后，GUI 构造 `SlmModelInLoopConfig` 时因缺少 `freeform_holdout_count` 字段立即抛出 `AttributeError`；同一路径的 runner 参数映射也漏传该字段。进一步检查发现验证集测量分支引用未定义的 `holdout_family`，且逐测量 `step_sink` 已声明但四个测量点均未调用。现已在主仓库补齐配置与参数映射，恢复标准/Zernike/全频随机相位验证集生成和家族标签、平场/标定探针/Step A/Step B 的逐帧回调，并移除重复的 `pupil_oversampling` 声明。全频随机相位验证集默认仍为 0；未启用时保留原有探针种子序列。Daheng 曝光配置上限仍为 0.4 ms。

离线模拟和 GUI 参数测试通过；此轮未重新采集 CCD 帧，也未验证实验成形指标。下一次实验先用固定低功率、曝光不超过 0.4 ms 的短运行确认 GUI 配置和验证集记录，再恢复完整闭环对照。历史实验原始数据与本报告中的量化结论未作改动。

## F-20261014-01 6. 被推翻/被限定的结论

- **日期**：2026-10-14　**状态**：未标注　**证据密度**：8
- **证据来源**：标题信号
- **来源报告**：[gui_closed_loop_shaping_20261014.md](../../../shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md)
- **设备任务启动脚本**：`scripts/generate_gui_shaping_hw_report.py`
- **关联排障条目**：待归纳

1. **「闭环内最好值可作为结论」——不成立。** 会话 C 的闭环内 GS 仅 0.7088，而同一相位在
   交错重放下为 0.7697，低估约 0.06。反向偏差同样存在（会话 A 闭环 0.5527 vs 重放 0.5344）。
   原因是闭环内的读帧紧跟前一次相位下发，液晶尚未完全弛豫，且 `settle` 判据在灰度统计相近的
   相位间会提前通过。**结论：所有对外数值必须来自交错重放。**
2. **「SPGD 细化带来可复现增益」——证据不足。** 会话 A 的 best 比 GS 高 0.0072（约 3 倍噪声
   地板 0.0023，两次重放一致），会话 C 则**没有**增益（best 阶段仍为 GS）。同一配方在不同
   会话给出相反结论，故本文只把 GS 的 +0.233 作为已确证的改进，SPGD 部分记为「未定」。
3. **「未标定的开环 GS 也能改善形貌」——继续不成立。** 被替换的三个开环控件在本目录既有报告中
   从未被交错重放确认；本轮三次会话的 对比择优 则每次都判定 GS 采用，说明**有闭环验收与
   兜底（对比择优）** 是它可用的前提，而非算法本身更优。

## F-20261013-01 当前扰动下的几何重标定失败与证据保留

- **日期**：2026-10-13　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[model_in_loop_live_20261013.md](../../../shape_trials/model_in_loop/model_in_loop_live_20261013.md)
- **设备任务启动脚本**：`scripts/slm/generate_gif_from_pkl.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01

为检验旧几何是否限制逆设计，曾在同一静态扰动下不传 `--geometry-file`，让程序以 8 张强探针重解传播几何。第一次求得散斑相关性 **0.0289**，低于 0.5 安全门槛，**在 Step A 和 Step B 之前中止**；设备正常关闭。这暴露了一个调试缺口：几何门槛原先在结果保存之前抛出异常，失败探针未落盘。随后工程化了 debug 预采集：运行开始即分配目录，平场和每张几何探针立即保存相位、稳定帧、额外原始帧、曝光回读及 UTC 微秒时间戳；解出的几何和失败原因单独保存。用相同配置重跑，证据位于 [`20261013_210403/preflight`](../../../data/debug/slm_model_in_loop/20261013_210403/preflight/)，几何相关性仍仅 **0.0577**，门槛再次正确拒绝整形，Daheng 最高回读 0.400 ms。

该轮 8 张探针的相位标准差均为 4 rad，而辅助原始 CCD 峰值仅 30–34/255；以首张稳定帧为参照，其余七张的逐像素相关性 **0.9804–0.9874**。所以探针指令差异很大，CCD 图案却几乎不变，散斑匹配没有足够可辨识信号。`model_in_loop_shaping.py` 的历史说明已指出此实验系统的散斑几何标定不可靠，`20261013_105911` 的可用几何来自倾斜/离焦扫掠；这两次失败不证明真实传播几何一定突变。当前继续沿用旧 sweep 几何时，必须用新会话的训练外相位和最终 CCD 图验证；下一次几何更新应优先复测倾斜/离焦扫掠，并核对 SLM 面板光斑位置、入射振幅和 CCD 采样尺度，不能降低 0.5 门槛硬闯。

## F-20261010-01 `spgd-square` 是相反的失效

- **日期**：2026-10-10　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[online_20261010.md](../../../shape_trials/gs_refine/online_20261010.md)
- **设备任务启动脚本**：`scripts/slm/generate_shape_trial_profiles.py`（正文推断）
- **关联排障条目**：T-shapetrials-38

`slm_square_20261010_094134` 用了 `delta=0.5`（pinned，工作区约 0.1、0.2 就已触发亮度折叠
守卫的 5 倍），`max|c|=0.50 rad`，相位被弥散；`R²(J ~ max_brt)=0.725`、`corr=−0.852`。
其 `quality` 的 best-of-25 就是**第 0 行（初始平场）**，与上文"最佳仍为初始平场"一致；
J 的"改善"只因为 J 有 72.5% 是一个亮度计。

## F-undated-43 摘要

- **日期**：未标注　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/zero_order_pair_capture_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/zero_order_suppression_pair_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-08

**结论：`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`（冻结门判定未通过）。**

1. 采前只读核验通过：两处`bench.lock`均不存在；Windows可见SLM的FTDI FT601桥与Daheng相机（SDK枚举1台）；无其他台架占用进程；`--design-check`结果`pass=true`、`status=DESIGN_CHECK_PASS`、退出码`0`；目标输出目录不存在。采前未修改冻结配置、未生成新相位盘。
2. 按冻结命令完成采集，退出码`0`。采前冻结`config.json`写入时间`2026-12-16T02:10:28Z`，文件SHA256`97fbe5041414b96e8282c1aca8a5ae4a2cf30feee69fd492059ced617b490a7c`，与`capture_manifest.json::config_sha256`一致；设备实际打开时间晚于210 s持锁等待（日志`2026-12-16 10:14:11`，UTC `02:14:11`）。
3. 共20帧齐备，每形每法5帧（`star`、`cross` × `net_tto`、`transfer`）。独立读取核验：全部帧shape`(1944, 2592)`、dtype`uint16`、逐帧SHA256与manifest一致；两侧曝光均为`1.2 ms`（脚本在打开相机后真传并读回，读回偏差大于`1e-6 ms`即硬失败，本次未触发）；全部帧饱和像素（`>=4095`）为`0`，全帧最大像素值`2257`。
4. 四个相位盘（`star_net_tto`、`cross_net_tto`、`star_transfer`、`cross_transfer`）的gray与phase文件SHA256与冻结记录一致；v4四个来源文件SHA256与冻结记录一致；`camera_xy.npy`SHA256一致；无blaze基线成立。
5. 从原始帧独立复算逐帧指标、组中位数与比值，与`gate_verdict.json`完全一致（数值差为0）：零级占比比值`R = median(zero_order_fraction[net_tto]) / median(zero_order_fraction[transfer]) = 0.78025436116834 < 0.90`，零级抑制门通过；三指标非劣门中`ee_roi`与`target_pearson`通过，但`core_cv`未通过（`net_tto`组中位数`0.1421751597081289` > `transfer`组中位数`0.002647001432099231`），因此按冻结判据任一项不过即不宣称抑制有效，判定为`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`。未以诊断口径翻案，未放宽任何门限。
6. 设备释放成功：`device_release.json`中`slm_closed`、`camera_closed`、`lock_released`均为`true`；采后核查两处`bench.lock`均不存在。

---

## F-undated-42 5. 失败分析、阻塞与停止规则

- **日期**：未标注　**状态**：未标注　**证据密度**：6
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/yan2026_phase_retrieval_20261217/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/build_report.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-08, T-shapetrials-11, T-shapetrials-12, T-shapetrials-14, T-shapetrials-15

| 项目 | 状态/原因 | 证据 |
|---|---|---|
| RAF-CDI数据 | 需向作者索取，没有公开直链；未猜测或生成替代数据 | `data/debug/yan2026_phase_retrieval/_recon/` |
| InShaPe六形状数据 | Figshare与埃因霍温理工归档返回403；未猜测或生成替代数据 | 同上 |
| 物理设备实测 | 设备侧已放行，单面板原子采集已完成；结果是结构诊断，未产生整形质量结论 | 报告§4；`data/debug/yan2026_phase_retrieval/panel_atomic/` |
| 高耗时网络 | GS direct unrolling与FourierGSNet按15分钟/epoch停止规则判断：单epoch实测均低于900s门限（见单epoch基准），故按预算执行；若任一轮未完成按实际停止原因记入状态 | 见各算法状态与单epoch基准 |

## F-undated-41 最终图谱与离线提交

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
graphify update .
```

收口代码再次更新退出码 0，关键输出 `Rebuilt: 82084 nodes, 194834 edges, 2162 communities`、`Code graph updated`。

离线里程碑提交为 `5b01b7f4`，`git show --stat --oneline HEAD` 确认 12 个本车道路径，`git diff --cached --name-only` 为空。提交时使用 `git commit -F C:/Users/zhangh/AppData/Local/Temp/opencode/target_phase_tool_commit.txt --only --`，后接本车道 12 个明确路径；未提交他人文件，未 push。

## F-undated-40 环境边界

- **日期**：未标注　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-17, T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-25

只读临时核验首次使用 context-mode 的默认 Python，退出码 1：系统 Python 3.15 与系统 NumPy 的 cp314 扩展不兼容。本项目的 `uv run` 环境正常，未修改系统依赖。随后以本项目 `uv run` 运行正式核验成功。

## F-undated-39 知识图谱

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)
- **设备任务启动脚本**：`scripts/test_target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-09, T-shapetrials-13, T-shapetrials-16, T-shapetrials-17, T-shapetrials-25

```powershell
graphify query "target_phase offzero phase inversion bench plates ramp_matrix"
```

退出码 0。此前 `uvx graphify query "target_phase offzero phase inversion bench plates ramp_matrix"` 退出码 1，提示没有可解析的 graphify 发布包；改用已安装的 `graphify` 命令完成查询。

```powershell
graphify update .
```

退出码 0。关键输出：`Incremental: re-extracting 21 of 5213 scanned files`；`Rebuilt: 82043 nodes, 194726 edges, 2024 communities`；`Code graph updated`。社区名待语义刷新及保留 6 个仍在磁盘节点的提示原样保留，未启动需要 LLM 的命名任务，未提交忽略的图谱产物。

## F-undated-38 最近实测：工具曝光搜索次数不足，待扩大搜索后重采

- **日期**：未标注　**状态**：未标注　**证据密度**：19
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_tool_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-16, T-shapetrials-47

2026-12-11 22:06:12，第 2 步重试在十字反演盘曝光门禁停止，退出码 1。取锁前、持锁等待 210 s 后开相机前的两次活动检查均为 `candidate_files=0`、`blocking=false`；本次设备成功打开、身份匹配，未再遇相机权限冲突。

| 相位盘 | 实际曝光 / ms | 全帧峰值 | 饱和像素 | 结果 |
|---|---:|---:|---:|---|
| flat(gray0) | 0.034 | 2556 | 0 | 通过；起点 0.05 ms 峰值 3684，调低后通过 |
| cross 反演 | 0.527 | 1068 | 0 | 8 次未收敛，停止 |
| cross 迁移 final | — | — | — | 未采集 |
| star 反演 | — | — | — | 未采集 |
| star 迁移 final | — | — | — | 未采集 |

cross 反演盘八次实际曝光为 `0.05 / 0.069 / 0.097 / 0.137 / 0.192 / 0.268 / 0.376 / 0.527 ms`，对应峰值 `153 / 190 / 239 / 334 / 418 / 557 / 830 / 1068`，饱和均为 0。曝光读回量化值按实际记录，不将请求值冒充读回值。该次停止的工具限制是固定八次、每次约 ×1.4 的搜索只能达到 0.527 ms；这不是模型或迁移基线失败，也不是无光或相机链路故障。按最后一点近似线性外推，达到窗中值 2800 约需 `0.527×2800/1068=1.38 ms`（约 1.4 ms）；此值仅是重采起点估算，是否合规仍须实测峰值和饱和数验证。反演盘峰值低于聚焦平场与相位造成光强空间分散相容，但仅凭全帧峰值增长不能确认能量已正确落入 600 px 离轴目标区。

用户已授权扩大曝光搜索后重采，硬门禁仍为 2000–3600、饱和 0。flat 起点 0.05 ms 峰值 3684 **超过上限**，不得记为合规；其合规记录为第二档实际 0.034 ms、峰值 2556、饱和 0。此前第 2 步首次停止为另一车道独占相机造成的机时冲突，本次为搜索次数不足；两者均不作算法成败结论。

本次保存 10 张原生 uint16 全帧（1944×2592）及对应 10 张灰度盘，20 项 SHA256 全通过；重载全帧峰值与饱和数均与记录一致。尚未进入共同曝光、同曝光平场分母冻结和指标计算，故 EE_ROI / 核心 CV / 目标 Pearson 均无新对照数值，三指标联合胜出未建立。`shapes={}`、`capture_complete=false`。

22:06:13 +08:00 释放记录确认灰0复位成功，随后 SLM close、camera close、自有锁释放均成功；`close_errors=[]`，只读复核根锁不存在。SLM 和相机均已释放，未操作激光控制。

以下为此前各轮经过，不能代替本次最新结果。


…（正文截断，完整证据见来源报告）

## F-undated-37 最新重采：SLM 首次打开返回 -10002，未采帧

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_tool_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-47, T-shapetrials-16

2026-12-11 22:46:55 +08:00，扩大曝光搜索后的独立重采在 SLM #1 首次打开时返回 `-10002 未找到USB设备`，执行退出码 1；按物理层停点立即停止，无重试。取锁前和持锁等待 210 s 后、开相机前的两次写入防撞检查均 `candidate_files=0`、`blocking=false`。相机已成功打开，SLM 未成功打开，因此未显示相位、未进入五盘曝光门禁；`frames=[]`、`exposure_gate={}`、`shapes={}`、`capture_complete=false`，无新曝光或三指标数值，不能据此评价算法或迁移基线。

此次工具修复仅扩大搜索到至少 16 次，保留 ×1.4 抬升、×0.7 下调及峰值趋势诊断；最终硬门禁仍为 2000–3600、饱和 0，实际曝光由设备读回。定向测试 28 项、相关测试 48 项通过，包含原八次不足、延长搜索收敛及提高曝光后饱和必须下调的用例；硬件本次未到曝光阶段，不能将 fake 测试成功写成实测收敛。

22:46:55 +08:00，相机正常关闭、自有锁正常释放，`close_errors=[]`，只读复核根锁不存在；SLM 灰0及关闭因未成功打开而跳过，不写作已执行。当前未占用 SLM/相机，未操作激光控制。继续上机须先恢复 SLM 物理可达性并由主会话协调，当前不自动重试。

## F-undated-36 2026-12-12 最新实测：五盘收敛，共同曝光平场饱和后停止

- **日期**：未标注　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_tool_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-16, T-shapetrials-47

USB 链路物理恢复后，任务完成两次写入防撞检查（均 `candidate_files=0`、`blocking=false`）、原子取锁、持锁等待 210 s 和设备身份核验。真实命令退出码 1；停止原因是十字形同曝光平场饱和，不是搜索次数不足或设备打开失败。

| 逐盘门禁 | 设备实际曝光 / ms | 全帧峰值 | 饱和像素 | 结果 |
|---|---:|---:|---:|---|
| flat(gray0) | 0.034 | 3126 | 0 | 通过；0.05 ms 首档峰值 4095、饱和 11，调低后通过 |
| cross 反演 | 1.446 | 2685 | 0 | 通过 |
| cross 迁移 final | 1.446 | 2641 | 0 | 通过 |
| star 反演 | 1.446 | 2766 | 0 | 通过 |
| star 迁移 final | 1.446 | 2562 | 0 | 通过 |

十字形共同曝光搜索先试 1.516 ms，两侧均饱和（反演 132 px、迁移 14 px）；下调至设备读回 1.061 ms 后，两侧重采峰值分别 3506 / 3122、饱和均为 0，两方法确实使用相同曝光。随后同曝光 gray0 平场峰值 4095、饱和 751 px，未满足冻结门禁，立即停止；未冻结该平场为分母，也未采用另一曝光的平场替代。同曝光三指标 EE_ROI / 核心 CV / 目标 Pearson 均未形成合规结果，联合判定不可用；不是反演或迁移算法负胜出判定。星形已完成逐盘门禁，但尚未进入共同曝光重采。

四套整形盘均在首档 0.05 ms → 0.069 ms 时出现峰值下降超过 10% 的趋势告警（cross 反演 223→168、迁移 221→165；star 反演 363→187、迁移 256→176）。该检查按既有实现仅作诊断，不替代最终峰值/饱和硬门禁；原因未查明，不能据此宣称全程严格线性或推定设备故障。共同曝光实测与此前个体门禁的峰值也有差异，不能将跨时刻响应当作恒定标定。

输出保存 51 张独立 uint16 CCD 全帧（1944×2592）及 51 张实际下发灰度盘，102 项 SHA256 与磁盘字节一致；51 帧路径及 SHA256 各自唯一，重载逐帧形状、dtype、峰值、饱和数均一致。原始证据只读核验，未重采样、重量化或裁剪原始帧。

2026-12-12 15:35:31 +08:00，灰0复位 → SLM close → camera close → 自有锁释放逐项成功，关闭错误为空，根锁不存在。当前不占用设备，未操作激光控制；按同曝光平场硬门禁停止后未重试或放宽判据。

## F-undated-35 溯源、渲染与提交

- **日期**：未标注　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-12, T-shapetrials-36

```powershell
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

基线退出码 0：346 registered reports，headers updated 0，check clean。其他会话的未登记报告只报告为提示，没有修改其内容。

最终溯源、渲染、完整定向检查和提交的命令及退出码见本文件末尾补充记录。

```powershell
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
.\.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_offzero_plates_20261211.py scripts/slm/target_phase_offzero_geometry_20261211.py scripts/slm/target_phase_offzero_audit_20261211.py scripts/slm/target_phase_inversion_bench_capture_20261211.py scripts/slm/target_phase_inversion_20261210_bench_plates.py tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py scripts/_common/provenance.py
.\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py -q
```

四条命令退出码均为 0。同步：347 registered reports，headers updated 1；检查：headers updated 0、check clean；ruff：All checks passed!；pytest：4 passed in 2.36s。命令附录与另一会话的报告未登记，仅警告，不修改其内容。

```powershell
graphify update .
.\.venv\Scripts\python.exe scripts/report/render_report_artifact.py report/shape_trials/target_phase_offzero_20261211/README.md
```

图谱更新仅更新本地忽略的派生产物，不纳入提交。报告页面仅呈现证据，不重算指标。发布使用 `magpie-artifacts.publish_artifact`，不生成公共分享链接。


…（正文截断，完整证据见来源报告）

## F-undated-34 风险与边界

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/target_phase_offzero_20261211/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_offzero_plates_20261211.py`（正文推断）
- **关联排障条目**：T-shapetrials-17, T-shapetrials-01

曝光搜索最初两张探索帧没有保存独立 `.npy`，仅有峰值与饱和数日志，无法逐像素回放；最终冻结平场与全部正式对照帧均已完整保存。故本次满足正式对照的完整 CCD 保存，但不能声称保存了设备返回的每一次曝光搜索图像。

名为低曝光暗帧的记录实际是低曝光照明图像，不能充当暗库。本次只报告四角暗电平估计诊断。独立目录重新生成退出码 0，但 8 份面板相位文件只有 2 份 SHA256 逐字节相同；未声明 CUDA 优化的逐位确定性，准确回放以实际采集目录冻结的相位文件及其哈希为准。IP 没有单独读回、光阑与焦面状态未重测、没有重复帧统计，这些边界均保留，不补造测量值。设备已经释放，本任务不再自动重开或补采。

## F-undated-33 4.1 两遍差与曲线拟合稳定性失败成因

- **日期**：未标注　**状态**：未标注　**证据密度**：27
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/target_phase_existing_analysis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_existing_analysis_20261215.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-12

| 诊断项 | 第一遍 | 第二遍 | 冻结容差或说明 |
|---|---:|---:|---|
| 二次项拟合半径（像素） | 226.88849898305835 | 222.4212617968393 | — |
| 线性拟合半径（像素） | 255.88662389308473 | 231.6641234834983 | — |
| 半径相对差 | 11.33241138940598% | 3.989768267816127% | 上限10% |
| 二次项拟合中心（像素） | 767.7745423264042 | 764.8999387211378 | — |
| 线性拟合中心（像素） | 743.4601740652257 | 751.427773806702 | — |
| 中心绝对差（像素） | 24.314368261178515 | 13.47216491443578 | 上限40像素 |
| 二次项相对残差 | 1.7681604012364325% | 1.8879184164940884% | 上限5% |
| 线性拟合相对残差 | 1.8703959832734398% | 1.9390192113885655% | 上限5% |
| 二次项系数 | 0.24775456793226192 | 0.15261115398005304 | 第一遍曲率更大 |
| 高电平平台点数（不低于峰值95%） | 2 | 3 | 平台覆盖短 |
| 能量跨度（计数） | 519817.0 | 509645.0 | 下限500 |
| 噪声底（计数） | 505.4240793630632 | 470.79951943475896 | — |
| 信噪比 | 1032.0521346298974 | 1086.1502165803752 | 下限20 |

第一遍的拟合稳定性失败由半径相对差单独造成：二次项与线性拟合的中心差为24.314368261178515像素，仍在40像素容差内；两种拟合的相对残差都在2%左右，远低于5%上限；能量跨度、信噪比、单调性与饱和检查均通过。由此可知，失败不是采集噪声或饱和引起，而是高电平平台仅覆盖2至3个采样点，边界位置主要由下降沿曲率决定；第一遍的二次项系数更大，线性模型把同样的下降沿拉长，半径相对差达到11.33%，越过冻结容差。两遍独立拟合均受这一几何简并影响，只是第二遍的曲率较弱，未越线。两遍半径差4.47像素应据此理解为拟合模型敏感性残差，而不是新的有效半径或可采纳结论。

## F-undated-32 3.6 台架阻塞状态（2026-12-23）

- **日期**：未标注　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/shaping_conclusion_20261225/README.md)
- **设备任务启动脚本**：`scripts/slm/generate_shaping_conclusion_20261225_figures.py`（正文推断）
- **关联排障条目**：T-shapetrials-44, T-shapetrials-04, T-shapetrials-07, T-shapetrials-10, T-shapetrials-13

在后续光瞳锚点复测中，曝光搜索0.020 ms峰值为769与915、0.061 ms峰值为2050与1975；逐帧复核1975越界触发停止，线性区未确认。五项光瞳物理修正门均未评估。冻结判定保持历史不准入，设备与锁已释放（退出码2）。

该阻塞与2026-12-23阶段1的光瞳几何刀口拟合稳定度硬失败（x轴第二遍相对差0.3846、中心差57.7 px；y轴第一遍不收敛）以及14:51光路重大变更导致旧光瞳先验(1320.0, 824.5)作废，共同构成当前台架不可准入的理由。

## F-undated-31 2.3 证据分级

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/shaping_conclusion_20261225/README.md)
- **设备任务启动脚本**：`scripts/slm/generate_shaping_conclusion_20261225_figures.py`（正文推断）
- **关联排障条目**：T-shapetrials-13, T-shapetrials-04, T-shapetrials-07, T-shapetrials-10, T-shapetrials-44

本文把证据分为三级，正文每处定量结论均标注级别：

- **A级（机上实测确认）**：真实SLM与CCD在同曝光下配对采集，退出码为0，饱和像素为0，帧哈希与清单一致。仅A级可用于机上判定。
- **B级（离线模型推断）**：在冻结前向模型与已落盘相位盘上的重算或仿真。B级结论不得与A级基线混比，不得宣称机上效果。
- **C级（机理推断）**：由A级或B级数据导出的因果解释，含反事实陈述。C级必须标明为推断。

## F-undated-30 6.4 失败归因定稿（仅诊断，不改写冻结判定）

- **日期**：未标注　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v4_resume_gap_20261219/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_resume_gap_20261219.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-05

本节把§5.2的边界台阶与§6.1–§6.3的拟合诊断合成为失败归因。先重述冻结口径：完整序列上`G1′=False`、`G6′=False`、`design_pass=False`、`criteria_judged=False`、`verdict=DESIGN_GATE_FAILED_V4`，V1–V8按冻结实现未判。以下量化证据全部为诊断，不构成翻案。

**证据一：旧段X轴早期点自身异常，主导宽度虚高。**

| 剖面 | h=32 | h=96 | h=160 |
|---|---|---|---|
| 旧X未扣泄漏0..191 | 502.55 | 520.78 | 532.66 |
| 旧X未扣泄漏40..191 | 220.00 | 230.39 | 234.15 |
| 新Y未扣泄漏0..242 | 219.35 | 228.81 | 230.64 |
| 合并X已扣泄漏全序列 | 503.93 | 521.84 | 533.26 |

表中数值为`W_25_75`（px）。旧X的h96一级窗未扣泄漏能量在`i=0/8/16/24/32`依次为`525383.2/502664.1/473050.8/506329.5/454291.3`，到`i=36/39/40/48/64`降为`345374.1/320755.1/320141.0/323082.2/338995.6`；前40点比其后稳定段高约1.6倍且起伏不规则。剔除索引0..39后，旧X宽度与新Y接近，说明X轴宽度超限主要由早期段异常造成，而非两会话拼接本身。

**证据二：跨会话零级泄漏扣除尺度不同，放大边界台阶。** 旧→新X轴`leak_norm`为h32 `21224.4→4295.5`、h96 `216333.5→63306.5`、h160 `544980.7→209797.3`。X轴`191→192`已扣泄漏台阶为h32 `-20464.4`、h96 `-209790.8`、h160 `-527627.1`；对应未扣泄漏台阶为h32 `-320.9`、h96 `-1835.7`、h160 `-3708.3`。两者方向一致且量级随半宽增大，说明台阶主要来自两会话各自的零级泄漏归一尺度，原始帧并无整段错位；按冻结协议不跨会话重标定，该台阶原样进入判定。

**证据三：联合拟合强简并，中心与宽度不可辨识。** 冻结base联合拟合`R=377.19`、`s=250.0`（上界）、`corr_Rs=-0.989`、`se_R=132.68`、`rms_frac=0.073`；gain2联合拟合`R=50.02`、`s=237.76`、`corr_Rs≈-1`、`se_R=18497.9`、`rms_frac=0.059`。未扣泄漏的raw联合拟合同样退化（`R=60.70`、`s=226.27`、`corr_Rs=-1.0`、`rms_frac=0.0442`），说明简并不是扣泄漏操作的产物。


…（正文截断，完整证据见来源报告）

## F-undated-29 4. 中止前已通过的前置检查

- **日期**：未标注　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v4_replan_abort_20261218/README.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py`（正文推断）
- **关联排障条目**：T-shapetrials-19, T-shapetrials-09

| 检查 | 结果 |
|---|---|
| 平场峰值 | `2996`（在冻结带 `[2050,3450]` 内，`config.json` 的 `exposure_ms = 0.025`） |
| 平场饱和像素 | `0` |
| 倾斜参考 x 一级位移 | `239.221 px` ≥ `150 px`，`shift_ok = true` |
| 倾斜参考 y 一级位移 | `235.784 px` ≥ `150 px`，`shift_ok = true` |

## F-undated-28 2. 冻结边界与失败裁定

- **日期**：未标注　**状态**：未标注　**证据密度**：10
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-03, T-shapetrials-08

首次采集在平场相位把曝光调为 `0.068 ms`（峰值 `3585 counts`、饱和像素 `0`）后，X 轴首帧因饱和触发重取，把曝光改为 `0.032 ms`；包装脚本按原冻结 G5 中止，退出码 `2`。该次没有扫描帧、没有 `pupil_knife_v3_device_result.json`，G1–G6/V1–V8 全部未判定，不产生中心或半径结论。

| 项目 | 处理 |
|---|---|
| 已冻结 v3 预注册 | 不修改，SHA256 `4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63` |
| 已冻结 v2 预注册与 V1–V8 | 不修改，V2 原文 SHA256 `efb8157cd19e6b8c82fa4ebf44611d81080d6eb6b1821f0a22a2ad575053cbff` |
| 冻结 v3 判据脚本 | 不修改，SHA256 `4377e026de01805921378aea55b169c36d7bb77800264d13a04c17e30b82f497` |
| 首次失败采集目录 | 只读保留，不覆盖、不补采、不据此补判 |
| G5 两轴条件 | 同窗口、同曝光、同帧数保持原值，不放宽 |
| G1–G6 / V1–V8 | 名称、顺序、阈值与 `DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3`、`UNCONVERGED_V3` 均不变 |

新增附文件 SHA256 为 `32389017228ce722012352e9eedc39a9f11001b6ae7510efbfe6e5c167a2a110`；附文件正文首屏绑定 issue #267，并明确 #268 当前占用设备，仅作排期说明。

## F-undated-27 7. 失败与中止原因

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216_retry/README.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-09

- 整体判定：`DESIGN_GATE_FAILED_V3`
- `passed=false`，`overal_pass=false`，`criteria_judged=false`
- 未通过门：`G1_sweep_plateau`、`G6_R_s_separable`
- 未通过判据：`V5`
- 直接原因：
  1. `G1_sweep_plateau` 失败：Y 轴扫描起始端未形成平台，`design_y.start_is_plateau=false`，`lead_hi=0`。
  2. `G6_R_s_separable` 失败：`fit.corr_Rs=-0.982997092307062` 的绝对值超过 0.95，且 `fit.s=132.2497997861805` 超出允许包络；`se_R=18.547358924505236` 本身满足上限。
  3. `V5` 与 `G6` 同源：R 与 s 强相关，半径不可辨识。

采集进程以退出码 1 结束，属于判定未通过而非设备故障；未放宽任何阈值，未以诊断翻案，未重采。

## F-undated-26 5. 中止点与帧证据

- **日期**：未标注　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/panel_double_read_gate_20261204.py`（正文推断）
- **关联排障条目**：T-shapetrials-19, T-shapetrials-08, T-shapetrials-09

- 调曝光后已落盘两张参考帧：`references/flat_start.npy`、`references/flat_zero.npy`，两份SHA256均为`8a659c1f972158861e67bcfda5140732771bbe3a93dd9f600afc345cf2c26b0f`。
- 独立读取核验：shape`(1944, 2592)`、dtype`uint16`、min`4`、max`3585`、饱和像素(`>=4095`)`0`、像素总和`77411360.0`。
- 扫描帧：`frames/`目录不存在，扫描帧数`0`（X轴`0`、Y轴`0`）。
- 根因直接证据：首帧半平面斜坡相位在`0.068 ms`下出现饱和，`S2B1._grab_with_retake`按饱和重取逻辑降低曝光至`0.032 ms`；wrapper的`grab_sat_zero_frame`检测到`used_exp != exp_ms`（`0.068 -> 0.032 ms`）后抛出错误，在读帧保存前中止，符合“retake改曝光即中止、不写饱和帧/漂移帧”的冻结要求。
- 本次采集中止前未执行X/Y扫描，亦未计算零级泄漏归一化量与任何剖面文件。

---

## F-undated-25 1. 摘要

- **日期**：未标注　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216/README.md)
- **设备任务启动脚本**：`scripts/slm/panel_double_read_gate_20261204.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-09, T-shapetrials-19

**结论：本次v3上机采集失败中止，退出码2，未产生任何扫描帧与任何判定字符串，不重跑。**

1. 采前只读检查全部通过：台架锁`bench.lock`不存在、Windows可见Santec SLM的FTDI FT601桥与Daheng USB3相机、模式感知SLM只读门禁两次读数`core_ok=true`且`passed=true`（退出码0，`slm_released=true`，`lock_released=true`）。
2. 冻结wrapper按冻结命令启动，`config.json`在开设备前冻结并写入，SHA256`3acc69da9e9a65c5175058981e9cebd3654ef1ecabb61311b4d53df8e84dcba4`与manifest一致。
3. 平场相位调曝光成功：requested`0.1 ms`→final`0.068 ms`，峰值`3585 counts`，饱和像素`0`；保存的`flat_start.npy`/`flat_zero.npy`独立核验均为`(1944,2592) uint16`、max`3585`、饱和(`>=4095`)`0`、总能量`77411360.0`。
4. 进入X轴第一帧半平面斜坡相位时，`_grab_with_retake`触发饱和重取并把曝光由`0.068 ms`降至`0.032 ms`；wrapper按冻结纪律在写帧前中止：“设备采集失败：retake 改变了曝光（0.068 -> 0.032 ms），违反 G5 两轴同一曝光”。
5. 清理成功：`device_release.json`三项`slm_closed`/`camera_closed`/`lock_released`全为`true`；`bench.lock`（含`.slim/bench.lock`与实际锁路径）均不存在。未产生`pupil_knife_v3_device_result.json`、`frames/`、`pupil_knife_v3_profiles.json`，无G1–G6闸门结果与V1–V8结果，无`DESIGN_GATE_FAILED_V3`/`OFFLINE_CONSISTENT_V3`/`UNCONVERGED_V3`判定字符串。

---

## F-undated-24 5. 为什么这仍可能不是"物理失败"

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/knife_r1_diagnose_20261215.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-32

- 前向窗模型用几何上自洽的 R（250/300）复现实测 W 的 97%，说明实测剖面在"固定窗弦面积"模型下可解释，无需引入异常物理。
- 两轴 W 差异的一半以上可由"起点不在平台 + hi 估计量"解释（3.1）。
- 残余各向异性（3.3）弱、不显著。
- 因此 r1 的失败更像"测量设计 + 估计口径"的问题，而不是光瞳或光路的真实故障。但**这不构成对 V5/V8 的通过判定**：判据不放宽，r1 仍判失败。

---

## F-undated-23 3.1 主因：平台电平估计量（V8 失败的第一驱动）

- **日期**：未标注　**状态**：未标注　**证据密度**：16
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/knife_r1_diagnose_20261215.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-32

同一剖面、同一穿越判据，只更换 hi/lo 估计量，W_25_75 的可取范围如下：

| 轴 | W_25_75 参考值（top10 中值） | 估计量间 W 跨度 | 平台倾角（首段相对斜率） | 主落边采样数/过渡采样数 |
|---|---|---|---|---|
| X | 192.31 px | 130.0 – 196.0 px（跨度 66.0） | +0.064 | 12.8 / 48 |
| Y | 240.93 px | 228.7 – 380.5 px（跨度 151.8） | −0.024 | 16.1 / 48 |

两条关键事实：

1. **两条扫描的起点都不在平台上**（`start_is_plateau=False`）。冻结 §3 用"最高 10% 采样点中值"估计 hi，而最高 10% 的采样点仍落在下降段上，于是 hi 被系统性压低；压低幅度取决于扫描起点离平台顶有多远。Y 轴起点更靠近落边（`left_reach_in_R` 11.1 vs X 12.9，且每 W 仅 16.1 个采样点），hi 被压得更狠，这正是 Y 的 W 跨度（151.8）远大于 X（66.0）的直接原因。
2. **平台本身沿扫描方向倾斜**：首段相对斜率 X +0.064、Y −0.024。倾角让"最高 10%"集合随扫描范围漂移，进一步放大估计量差异。

**结论：V8 的 20.2% 差值中，有相当一部分不是两轴真实宽度差，而是"起点不在平台 + hi 估计量对起点敏感"的测量伪影。** 这与 §3 的口径本身一致——它是预注册选定的口径，但该口径隐含"扫描必须从平台顶开始"的前提，而 r1 的扫描范围恰恰没有满足这个前提。

## F-undated-22 2.1 待解释的两个失败

- **日期**：未标注　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)
- **设备任务启动脚本**：`scripts/slm/knife_r1_diagnose_20261215.py`
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-32

| 判据 | 要求 | r1 实测 | 结论 |
|---|---|---|---|
| V5 | \|corr(R,s)\| ≤ 0.95，R 在内点、中心可辨识 | corr(R,s)=−0.99998，se(R)=11912 px，R=50.4 px 贴下界 | 失败：R–s 简并 |
| V8 | \|W_x−W_y\| / max(W) ≤ 0.10 | W_x=192.31、W_y=240.93 px，相对差 0.2018 | 失败：两轴宽度差 20.2% |

V8 的实测值与重判 JSON 逐位一致（诊断脚本复现 `W_25_75` 到 1e-9），故下文所有成因分析针对的就是 V1–V8 所用的同一前向模型与同一 §3 电平口径。

## F-undated-21 6. nuisance八参自由度与拟合退化

- **日期**：未标注　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/physical_fidelity_audit_20261214/README.md)
- **设备任务启动脚本**：`scripts/slm/physical_fidelity_20261214/audit.py`（正文推断）
- **关联排障条目**：T-shapetrials-05, T-shapetrials-11

**假设。**一张探针帧即可稳定估计增益、台基、零级幅度、零级位置两维、零级宽度、PSF宽度与离焦八个自由度，并外推到目标整形帧。

八个拟合自由度不包括已知曝光；网络条件向量另含曝光，因此是9维，不应混称“8维网络条件”。`Nuisance`含上述变量，`to_vector()`返回9项。单帧像素数量多不等于物理可辨识：零级幅度接近0时，其位置和宽度导数趋零；宽零级与台基相混；增益与亮度标度相混；离焦和PSF都可解释展宽。非对称PSF也不能由一个各向同性σ完全代表。

更直接的结构性缺口是`calibrate.py:120、127–128`分别将观测和预测除以各自峰值，再计算绝对差均值。若预测整帧乘以正常数c，归一化损失完全不变。令基础加性项b=background+bias/exposure，对渲染方程同时作gain→c×gain、zero_amp→c×zero_amp、pedestal→c×(pedestal+b)−b，在参数边界允许的局部区间内即可产生同形、不同绝对能量的解。模糊是线性的，也不会消除此尺度退化。因此该目标不能独立锚定绝对光通量；这是源码和代数可确认的性质，不是已经测得某次拟合失败。必须保留绝对计数或曝光归一强度损失，峰值归一形状损失仅作辅助项。

训练`zero_amp`先验已缩到0–30，而`calibrate.py:20–33`仍允许0–8000，约为先验上界的266.7倍；`:36–40`的默认起点仍为1200，是训练上界的40倍。台基边界0–200也宽于训练0–40的5倍。边界宽不等于已经发生拟合失败，但训练覆盖和标定可达域明显不同。`calibrate.py:143–145`输出起止损失、历史与参数，未输出可辨识性证据；不能仅修改采样器就认为部署标定已受同样约束。

**修复提案。**先用暗场锁读出偏置与噪声、平场锁PSF和原点、已知方向探针锁映射，再对多个相位和曝光联合估计少量强度残差。零级残差不显著时固定为0并移除其位置/宽度自由度。输出残差图、Jacobian奇异值/有效秩、参数相关性、边界命中情况和多初值解差异；按相位族划分拟合与留出集，不能对同一相位的多帧随机拆分来制造泛化。

**预期增益与风险。**预期降低不同参数补偿同一误差的机会，使留出Pearson和相位排序比拟合内损失更可信；没有数值可支持固定百分比收益。工作量为标定器约束、诊断输出和多相位留出评估；存在真实背景漂移被过度锁死的风险。已有记录可先离线做秩诊断，新增多曝光/多探针锚点需机上验证。

## F-undated-20 参数化实现与验证

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/offaxis_principle_size_20261224/README.md)
- **设备任务启动脚本**：`scripts/slm/offaxis_principle_replay_20261224.py`（正文推断）
- **关联排障条目**：T-shapetrials-11, T-shapetrials-15

提交18d2647b已把离轴ROI尺寸、评估网格尺寸、控制网格、FFT尺寸与SLM补丁尺寸参数化，加入目标几何越界校验，并由GUI与命令行按ROI自动推导允许目标范围，补充了单元测试。默认参数保持不变（目标半宽75像素、ROI 512×512、评估网格128×128、控制网格256、FFT 512、补丁992）。本报告复现时定向`pytest`（离轴ROI/WS-OPMPC架构与页面测试）25项通过、`py_compile`与`ruff`退出码均为0、`sync_report_provenance.py --check`输出clean；回放脚本复算得到正文所列关键数值范围，扫档明细逐行取自该脚本输出的JSON。

## F-undated-19 2. 实现与失败根因审计

- **日期**：未标注　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/newton_raphson_offline_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/newton_raphson_offline_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-11

### 2.1 上游实现与本地实现差异

上游牛顿–拉夫逊实现只存在于InShaPe复通路，采用泊松损失、全Hessian矩阵精确牛顿步与30次迭代；论文PhaseGAN侧没有牛顿–拉夫逊结果。本地适配器为预先登记的离线扩展，采用Fresnel强度均方误差、沿梯度方向的方向曲率近似、20次迭代和阻尼回退，不冒充论文复现。

审计确认本地适配器为确定性实现，固定种子下两次设计相位逐位相同；迁移检查未加载训练权重，使用种子初始化。设计盘光瞳内相位标准差约为0.0031弧度，真实迁移整形终稿约为1.8339弧度，比值约0.00169，相位调制幅度远低于真实整形终稿。这与既有结论一致：光瞳几何与门控失配时，光瞳外光不被调制并留在0级，微小相位幅度不足以形成目标形状。

### 2.2 冻结仿真门复算

从封存预测与封存真值独立复算100个样本，结果如下：

| 指标 | 复算均值 | 门限 | 判定 | 逐样本过门比例 |
|---|---|---|---|---|
| MAE | 0.076309 | 不高于0.050 | 未通过 | 0.38 |
| SSIM | 0.8695 | 不低于0.900 | 未通过 | 0.36 |
| FRCM | 0.095792 | 不高于0.200 | 通过 | 0.95 |

复算与登记表的最大绝对漂移为1.39e-17，证据一致；登记表的仿真判定与复算判定一致。三项门限同时满足才算仿真有效，故本算法仿真无效。逐样本比例说明失败不是个别离群样本造成，而是整体精度与结构相似度不足。

### 2.3 覆盖缺口

缺口集中在三处：一是牛顿侧没有冻结几何相位盘与配对实测帧，迁移检查中的设计盘只是格式契约产物，不是上机相位盘；二是既有现场采集批次按20帧计划仅留存13帧，不满足哈希门；三是缺少单模型上机入口的无设备干跑与模拟设备测试。

## F-undated-18 6. 失败分析与适用边界

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/jepa_offline_supplement_20261219/README.md)
- **设备任务启动脚本**：`scripts/ml/jepa/supplement_task_a_disturbances.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-08

1. **曝光噪声是任务A的硬边界**。冻结协议原本关闭探测器；一旦加入标定噪声，所有学习臂的能量集中度大幅下降（`pib_term` 0.87→0.08），主判据显著恶化。这提示任何上机方案都必须先做曝光与噪声标定，离线「无噪声」结论不能直接外推。
2. **未见高阶像差改变任务A的臂间排序**。A6/A5在unseen条件下相对A4转为显著优势，说明监督U-Net对分布外像差更敏感；但绝对指标仍为负，JEPA仍不构成平场之上的优势。
3. **动态换屏是任务B的结构性限制**。24次预算内所有臂增益塌缩，属于预算—带宽问题而非表征问题；需要独立的动态整形研究设计。
4. **动作条件消融未显示收益**。A6去掉动作分支与本体无统计差别，B4在多数条件下仍落后B1，支持主报告「JEPA增益来自物理先验而非动作条件」的结论。
5. **适用边界**：本报告全部结论限于离线孪生、当前数据规模与预算；不宣称实机性能，也不排除更大预算或更多监督信息下的不同结论。

---

## F-undated-17 4.4 动态换屏的失败分析

- **日期**：未标注　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/jepa_offline_supplement_20261219/README.md)
- **设备任务启动脚本**：`scripts/ml/jepa/supplement_task_a_disturbances.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-08

动态条件下逐步换屏的机理与结果：

- 每个付费step在动作前推进屏幕游标，观测、评分、真值共享同一屏；screen0与clean逐像素一致。
- 重放校验：逐帧最大差0、目标函数最大差0，确认扰动序列完全确定性。
- 所有臂的中位`ΔStrehl`塌缩到0.0017～0.0083；B1从clean的+0.0179跌至+0.0017（11/20为正，`p=0.87`），B3同样跌至+0.0017。
- 跟踪稳定性指标（`strehl_trace_std`）从clean的约0.008升至约0.010～0.012，说明闭环在追一个移动目标。

结论：**逐步换屏在24次预算内不可跟踪**，这不是某个臂的单独失败，而是预算—带宽结构性限制。该条件应作为后续动态整形研究的独立课题，不纳入本次H0判定的翻案依据。

---

## F-undated-16 摘要

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/jepa_offline_supplement_20261219/README.md)
- **设备任务启动脚本**：`scripts/ml/jepa/supplement_task_a_disturbances.py`（正文推断）
- **关联排障条目**：T-shapetrials-08, T-shapetrials-02

本报告补齐两份JEPA离线主报告遗留的三项内容：**未见扰动泛化、逐步闭环收敛曲线、可复用权重与成本核算**。全部实验在离线孪生环境完成，未连接或占用SLM、CCD、变形镜或激光，冻结的源码、划分、判据与主报告结论均未改动。

任务A新增6个条件 × 3个学习臂 × 36个测试场景 = 648行，逐步闭环轨迹4104步；任务B新增6个条件 × 5个臂 × 20个测试场景 = 600行，逐步轨迹11880点。两个补充实验的划分哈希、权重哈希与冻结产物逐一比对一致，全部`EXIT=0`。

结论与主报告一致并更明确：**H0负结果不变**。任务A的曝光噪声使所有学习臂的主判据显著恶化（配对差中位 −0.40～−0.48，`p=2.9e-11`），未见高阶像差同样带来退化；任务B在静态像差增强、曝光噪声变化下B1仍稳定领先B3，但**动态换屏使所有臂的增益都塌缩到接近零**，说明24次黑箱预算与JEPA潜规划都无法跟踪逐步换屏的扰动。交付权重已重载验证，参数差异为0。

---

## F-undated-15 二、离线实跑命令与结果

- **日期**：未标注　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/jepa_frozen_alignment_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/ml/jepa/audit_frozen_alignment.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-01

以下命令均在仓库根目录、PowerShell 下执行，Python 解释器为 `.venv\Scripts\python.exe`。

1. 冻结三项复算审计：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/ml/jepa/audit_frozen_alignment.py
   ```
   退出码 0；输出 `verdict=FAIL shapes=2 kinds=3 gate_uses_diagnostics=False`。

2. 新增冻结口径单测：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/ao_shaping/ml/jepa/test_frozen_metrics.py
   ```
   退出码 0；5 passed。

3. JEPA 离线测试全集：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/jepa -q -p no:cacheprovider
   ```
   退出码 0；汇总行 `61 passed, 86 warnings in 166.06s`，`PYTEST_EXIT=0`。输出夹带的 `Windows fatal exception: code 0xc0000139` 转储为进程退出阶段偶发告警，不作为失败判据。

4. 上机单模型入口，默认 dry-run：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py
   ```
   退出码 0；`preflight=True rejected=0 device_touched=False`。

5. 仅预览上机命令，未给人工放行：

   ```powershell
   .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py --execute
   ```
   退出码 0；仍为 `mode=dry-run`，未构造 device-ready 产物。

6. 无设备模拟设备测试：

   ```powershell
   .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py --simulate-device
   ```
   退出码 0；`device_touched=False`，生成 19 个已知真值线性相机探针文件，非实测光路、非采集。

7. 反向门禁核验（临时把 EE 阈值改为 0.3）：

   ```powershell
```

## F-undated-14 1.3 锚点复现与修订登记

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/jepa_budget_scaling_20261221/README.md)
- **设备任务启动脚本**：`scripts/ml/jepa/budget_scaling_task_b.py`（正文推断）
- **关联排障条目**：T-shapetrials-24, T-shapetrials-01

首次完整运行在24次档锚点校验处中止（`EXIT=1`）。排查结论：冻结主报告运行（`task_b_seed0_rerun`）在进程内训练B3/B4，其权重与补充报告导出的冻结权重（`manifest_seed0.json`）并非同一份；B0/B1/B2两处逐行完全一致，B3最大差0.0249、B4最大差0.0110（ΔStrehl，20场景）。本实验按协议从冻结权重加载，与补充报告clean同源，因此把锚点改为`supplement_task_b_disturbances/clean`。该修订只改变被比对的既有产物，不改实验条件，且先于任何48/96档产物产生，已写入冻结协议§2.1。

最终运行的锚点校验在24次档通过：五臂各20个场景，`delta_strehl`、`final_objective`、`calls`三项最大绝对差均为0（`atol=1e-9`），校验记录见`data/debug/jepa/budget_scaling_task_b/anchor_check.json`与`run.log`。

## F-undated-13 四、实跑记录

- **日期**：未标注　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/gsnet_hybrid_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gsnet_single_model_entry.py`（正文推断）
- **关联排障条目**：T-shapetrials-03

所有命令在仓库根执行，使用项目虚拟环境 `.venv\Scripts\python.exe`，并设置 `$env:PYTHONPATH="src"`。

| 命令 | 退出码 | 结果 |
| --- | --- | --- |
| `pytest tests/ao_shaping/ml/gsnet/test_hybrid_phase.py -q` | 0 | 16 passed |
| `pytest tests/ao_shaping/scripts/test_gsnet_single_model_entry.py -q` | 0 | 6 passed |
| `pytest tests/ao_shaping/ml/gsnet/test_hybrid_phase.py tests/ao_shaping/ml/gsnet/test_hybrid_infer.py tests/ao_shaping/ml/gsnet/test_losses.py tests/ao_shaping/ml/gsnet/test_evaluate.py tests/ao_shaping/ml/gsnet/test_dataset.py tests/ao_shaping/ml/gsnet/test_model.py tests/ao_shaping/ml/gsnet/test_train.py tests/ao_shaping/scripts/test_gsnet_single_model_entry.py -q` | 0 | 95 passed |
| `python scripts/slm/gsnet_single_model_entry.py preflight` | 1 | `verdict=NO_GO`，阻塞5项 |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault none` | 0 | `behaviour_ok=True`，`observed_stop=[]` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault saturation` | 0 | `behaviour_ok=True`，`observed_stop=['saturation', 'exposure', 'drift']` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault drift` | 0 | `behaviour_ok=True`，`observed_stop=['drift']` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault exposure` | 0 | `behaviour_ok=True`，`observed_stop=['exposure']` |

…（正文截断，完整证据见来源报告）

## F-undated-12 3. 审计发现（离线确认）

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/gsnet_hybrid_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gsnet_single_model_entry.py`（正文推断）
- **关联排障条目**：T-shapetrials-03

- `far_field_intensity` 使用非归一化 `fft2`，远场总能量等于像素数乘以源总能量。
- `camera_far_field_intensity` 经 `focal_intensity` 使用 `norm="ortho"`，同一输入两者相差约一个像素数因子；在 `far_field_padding=1`、中心取网格中心、`camera_pixel_m == far_field_pixel_m` 时恰好为该缩放关系。
- `square_quality` 对全1强度、16／64目标支撑给出 `pib=0.25`、`cv=0`、`score=0.625`。
- `HybridPhaseOptimizer(train_residual=False)` 只训练系数，残差保持全零且 `requires_grad=False`；负步数报 `ValueError("steps must be non-negative")`，非正学习率报 `ValueError("lr must be finite and positive")`。
- 这些结论属于离线回归与代码事实，不等同于上机性能或冻结指标改进。

## F-undated-11 8. 明确**不**在本次实验范围内

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)
- **设备任务启动脚本**：`scripts/slm/run_gs_refine_zernike_sweep.py`（正文推断）
- **关联排障条目**：T-shapetrials-43, T-shapetrials-10, T-shapetrials-15

- 仿真 GS 物理预测模型标定（已确认 OOM：GS bench FFT 网格会到 7200²–14400²）。
- 自由像素 GS / 可微分整形（Zernike 低阶基**物理上无法**合成方形远场，见仓库 ANTI-PATTERNS）。
- 复核上游 blaze（`--blaze-period-px`）路径；本计划默认 blaze 关闭（`blaze_period_px=-1`，
  仿真下开启会直接抛错）。

## F-undated-10 H0 · 实验系统基线与安全门 `P0`

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)
- **设备任务启动脚本**：`scripts/slm/run_gs_refine_zernike_sweep.py`（正文推断）
- **关联排障条目**：T-shapetrials-10, T-shapetrials-15, T-shapetrials-43

- **目的**：确认光路可用、参数正确，且不会损坏设备。
- **前置**：SLM 已上电并物理复位（历史上有 DVI 模式挂起后必须断电的记录）。
- **步骤**：显示平相 → 定位光轴（平场 `argmax`，**不是**帧中心）→ 连续采集 20 帧。
- **判据**：曝光回读与设定一致；帧无饱和（`max_brt` 不顶格）；连续帧强度漂移 < 5%。
- **记录**：平场帧、曝光回读、光轴坐标、排除像素数。
- **风险**：SLM `open()` 静默挂起（曾观测 900 s 超时）。**必须用 memory 模式（`video_mode=0`），
  绝不自动尝试 DVI**。挂起后先确认无残留 python 进程，再给控制器物理断电。

## F-undated-09 4. 原子化测试项

- **日期**：未标注　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)
- **设备任务启动脚本**：`scripts/slm/run_gs_refine_zernike_sweep.py`（正文推断）
- **关联排障条目**：T-shapetrials-10, T-shapetrials-15, T-shapetrials-43

每项独立可判定，有二元判据。`P0` = 阻塞其余全部。

### H0 · 实验系统基线与安全门 `P0`

- **目的**：确认光路可用、参数正确，且不会损坏设备。
- **前置**：SLM 已上电并物理复位（历史上有 DVI 模式挂起后必须断电的记录）。
- **步骤**：显示平相 → 定位光轴（平场 `argmax`，**不是**帧中心）→ 连续采集 20 帧。
- **判据**：曝光回读与设定一致；帧无饱和（`max_brt` 不顶格）；连续帧强度漂移 < 5%。
- **记录**：平场帧、曝光回读、光轴坐标、排除像素数。
- **风险**：SLM `open()` 静默挂起（曾观测 900 s 超时）。**必须用 memory 模式（`video_mode=0`），
  绝不自动尝试 DVI**。挂起后先确认无残留 python 进程，再给控制器物理断电。

### H1 · GS 预矫正 对比择优 `P0`

- **目的**：确认 GS 预矫正在**本实验系统**真的比平场好；否则整个 Stage B 无意义。
- **前置**：H0 通过。
- **步骤**：同一 seed 下跑 Stage A；交错重放比较 `flat` 与 `gs_freeform` 的剔零级 CV。
- **判据**：**GS 的 CV 显著低于平场**（差值 > 噪声地板的 3 倍）。若 GS 打不过平场，**立即停止**，
  先查 `--camera-pixel-um` / `--beam-radius-px` / 面板配准，不要继续烧 Stage C。
- **记录**：`best_stage`、`best_score`、`best_phase.npy`、两条基线的 CV/PIB/EE。
- **风险**：与 `gs_issue_live_20261015` 的失败模式一致（IoU 仅 0.068~0.098，未成实心方斑）。
  若复现该结果，本计划的 H3+ 需要先解决 GS 本身的质量问题。

### H2 · 噪声地板 `P0`

- **目的**：给出 CV / PIB / EE 的重复测量标准差，作为其余全部判据的分母。
- **前置**：H0 通过（**不需要** H1）。
- **步骤**：固定一个相位（平场 + 一个非平凡 GS 相位），各重复采集 30 帧，分组计算均值。
- **判据**：产出 `σ_CV`、`σ_PIB`、`σ_EE` 三个数及其置信区间。
- **记录**：原始帧、每帧曝光回读、三项 σ。
- **风险**：若 σ 与阶数间差异同量级（本仿真中正是如此），**H9 的阶数排序在物理上不可判**，
  必须如实报告而不是硬排。

### H3 · 真实 GS 相位的拟合单调性 `P1`

- **目的**：在**真实**（非平场）相位上验证 §1.1 的单调性是否依然成立。
- **前置**：H1 通过，拿到非平场 `best_phase.npy`。
- **步骤**：对**同一份** `best_phase` 在 `n_max = 3 4 6 8 11 15 20 25` 上拟合。

…（正文截断，完整证据见来源报告）

## F-undated-08 已知未做

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[gs_refine_zernike_hardware_plan.issue.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md)
- **设备任务启动脚本**：`scripts/slm/run_gs_refine_zernike_sweep.py`（正文推断）
- **关联排障条目**：T-shapetrials-35

- **E1（SPGD 预算放大到 60 epoch）被砍**：仿真下需 300 epoch，并发下不切实际。
  "SPGD 不改善是预算不足还是物理上限"这个问题**未答**，已列为实验项 H7。
- 仿真 GS 物理预测模型标定未做（已确认 OOM：GS bench FFT 网格会到 7200²–14400²）。

## F-undated-07 5.1 入口与配置

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gs_family_frozen_audit_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-01, T-shapetrials-02, T-shapetrials-11, T-shapetrials-42

新增离线审计入口脚本，提供四个子命令：定标、实测可用性审计、模拟设备测试、只读门禁干跑。上机配置独立保存在本任务数据目录下，声明单模型入口、冻结三指标口径、权威源文件、真实transfer final对照基准、前置门禁与自动停止条件。

默认干跑不执行、不申请采集锁；真正执行须同时提供执行开关、设备释放确认与固定确认令牌，且须先通过定标与本批次冻结分母检查。显式执行但缺少冻结分母时返回阻塞退出码1，已实跑验证。

## F-undated-06 5. 下一轮上机单模型入口与门禁

- **日期**：未标注　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gs_family_frozen_audit_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-42, T-shapetrials-01, T-shapetrials-02, T-shapetrials-11

### 5.1 入口与配置

新增离线审计入口脚本，提供四个子命令：定标、实测可用性审计、模拟设备测试、只读门禁干跑。上机配置独立保存在本任务数据目录下，声明单模型入口、冻结三指标口径、权威源文件、真实transfer final对照基准、前置门禁与自动停止条件。

默认干跑不执行、不申请采集锁；真正执行须同时提供执行开关、设备释放确认与固定确认令牌，且须先通过定标与本批次冻结分母检查。显式执行但缺少冻结分母时返回阻塞退出码1，已实跑验证。

### 5.2 上机前置门禁

1. GS目标相位盘须在光瞳内门控，光瞳外保持零相位。
2. 须用本批次平场重新冻结EE_ROI全帧能量与逐形状核心均值。
3. 须冻结目标掩膜与CCD采样网格并登记SHA256。
4. 三指标分母不得跨批次复用离轴冻结批次。
5. 须先完成光路标定与SLM调制确认。
6. 须确认采集锁空闲与设备释放状态。

### 5.3 自动停止条件

1. 平场峰值超曝光上限或饱和像素大于0时停止。
2. 零级中心相对冻结值漂移超过20像素时停止。
3. 采集锁被占用时停止。
4. 曝光读数超出20至1000000微秒设备范围时停止。
5. 任一冻结三指标分母非法（非有限或小于等于0）时停止。

## F-undated-05 2.3 失败根因与覆盖缺口

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/gs_family_frozen_audit_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-02, T-shapetrials-01, T-shapetrials-11, T-shapetrials-42

共同物理根因是光瞳几何与门控失配：冻结光瞳半径262像素与刀口实测约235像素存在冲突；相位作用于整块1920×1200面板，而实测受照光瞳仅占9.36%面积，光瞳外光不被调制并留在0级。Zernike低阶基仅解释3.25%相位方差，无法复现GS结构；照明漂移主导梯度，SPGD在噪声水平看不到梯度。

覆盖缺口集中在三处：一是GS族缺少按冻结三指标复算的统一离线入口；二是GS现场批次缺少平场与冻结分母，无法与真实transfer final相位盘在同一冻结口径下对照；三是缺少单模型上机入口的无设备干跑与模拟设备测试。

## F-undated-04 5. 离线测试

- **日期**：未标注　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/fouriergsnet_offline_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/gsnet_single_model_entry_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-03, T-shapetrials-23, T-shapetrials-42

定向离线测试全部通过，退出码0。

| 测试范围 | 结果 |
|---|---|
| 台面物理与冻结恢复两组 | 36通过，67.44秒 |
| 浮点前向 | 6通过，8.13秒 |
| 输入对齐 | 16通过，15.07秒 |
| 本轮单模型入口 | 12通过，3.37秒 |
| 五组汇总复跑 | 70通过，41.39秒 |

本机偶发`Windows fatal exception: code 0xc0000139`转储，栈顶在`_cublas_preload.py`，属进程退出阶段告警；判定只看pytest汇总行与退出码，不把该告警当失败。本轮汇总行干净，无该告警混入。

## F-undated-03 2. 冻结实测结论复核（实测确认）

- **日期**：未标注　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../shape_trials/fouriergsnet_offline_audit_20261222/README.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/gsnet_single_model_entry_20261222.py`（正文推断）
- **关联排障条目**：T-shapetrials-23, T-shapetrials-03, T-shapetrials-42

- 0/6冻结信封证伪：两种源强度乘三种探针共六组，FourierGSNet均不优于零相位零假设。
- 输入敏感性：同一探针不同输入输出，相位MAE仅0.0025rad，模型对远场输入几乎不敏感。
- 自监督过拟合：损失下降四个数量级，但九帧有真值相位MAE恶化到3.16rad与3.22rad，域内阳性对照为0.0259rad。
- 采集质量：A-B-B-A文件名碰撞致7帧覆盖，20帧哈希门禁失败（退出码1）；13帧留存measured与simulated control差值小于0.006rad，信号低于噪声。
- 原点配准：检查点原点(1224.57,1102.68)与平场峰(1234,1107)相差约(9.4,4.3)px。

## F-undated-02 8.1 硬停（立即停止采集、执行释放链、保留已落盘数据）

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)
- **设备任务启动脚本**：`scripts/slm/citl_hypothesis_validation_20261225.py`（正文推断）
- **关联排障条目**：T-shapetrials-09, T-shapetrials-01, T-shapetrials-41, T-shapetrials-45

- 任意正式帧 `saturated_px > 0`（≥ `SAT_LEVEL_ADU = 4095`）；
- SLM 或相机返回 `-10002`（未找到 USB 设备）：**不重试 open()**，按
  `docs/dev/hardware_discipline.md` 的物理层复位流程处理，记录
  `stopped_on_minus_10002 = true`；
- SLM 驱动板温度或相机传感器温度超出驱动标称范围（若可读取）；
- 获取台架设备锁超时（`lock.acquire(timeout=...)` 失败）；
- 持锁后发现 `bench.lock` 仍存在或有其他占用者进程；
- P⁻ 负对照未恶化（说明安慰剂框架失效，当前块作废，但不停止后续形状）。

## F-undated-01 8 风险与停机条件

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)
- **设备任务启动脚本**：`scripts/slm/citl_hypothesis_validation_20261225.py`（正文推断）
- **关联排障条目**：T-shapetrials-41, T-shapetrials-01, T-shapetrials-09, T-shapetrials-45

### 8.1 硬停（立即停止采集、执行释放链、保留已落盘数据）

- 任意正式帧 `saturated_px > 0`（≥ `SAT_LEVEL_ADU = 4095`）；
- SLM 或相机返回 `-10002`（未找到 USB 设备）：**不重试 open()**，按
  `docs/dev/hardware_discipline.md` 的物理层复位流程处理，记录
  `stopped_on_minus_10002 = true`；
- SLM 驱动板温度或相机传感器温度超出驱动标称范围（若可读取）；
- 获取台架设备锁超时（`lock.acquire(timeout=...)` 失败）；
- 持锁后发现 `bench.lock` 仍存在或有其他占用者进程；
- P⁻ 负对照未恶化（说明安慰剂框架失效，当前块作废，但不停止后续形状）。

### 8.2 软停（记录、继续或跳过当前块）

- 某 epoch 的 3 帧中有帧不满足 `passes_gate()`：记录该 epoch 为无效，
  用剩余有效帧计算；若全部无效，该臂判为不确定；
- 自动定档在最大尝试次数内未收敛：记录曝光阶梯历史，该形状判为不确定；
- 后台写盘失败：记录错误，不停止采集，但该帧不参与判定。

### 8.3 释放契约

无论正常结束还是异常退出，必须按序执行：
SLM 恢复目标相位（或归零灰度）→ SLM 关闭 → 相机恢复全幅并关闭 → `bench.lock` 释放，
并写入 `device_release.json` 登记每一步是否成功、最终是否锁空闲。

### 8.4 已知风险

- **SLM 热历史**：连续 8 + 8 + 8 次相位更新可能引起面板温升，表现为 A' 与 A 的
  系统性差异——这正是 H2 的检验目标，而非缺陷；但需在 record 中登记温度。
- **安慰剂随机性**：空间置换的结果依赖种子；固定种子并登记，使 P 臂可复现。
- **全幅量程**：全幅动态范围与 ROI 不同，可能需要独立定档；只使用曝光归一化值
  比较，并登记定档历史。
- **队列冲突**：若前一个会话刚关闭 SLM，必须等待 `--post-acquire-delay-s 210`，
  否则驱动板可能假死。

---

