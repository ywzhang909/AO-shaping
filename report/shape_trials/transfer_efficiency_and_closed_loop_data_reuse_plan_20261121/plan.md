# Transfer 效率提升与闭环数据复用并行优化实验计划（2026-11-21）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`src/ao_shaping/gui/slm/closed_loop_shaping.py`](../../../src/ao_shaping/gui/slm/closed_loop_shaping.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/adaptation.py`](../../../src/ao_shaping/tools/slm/transfer/adaptation.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/fit.py`](../../../src/ao_shaping/tools/slm/transfer/fit.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/parallel_fit.py`](../../../src/ao_shaping/tools/slm/transfer/parallel_fit.py)
> **运行环境**: 离线
> **说明**: Transfer 效率与闭环数据复用并行优化预注册计划：梳理 #234/#236 双门 fail、#247 轴映射未冻结、#238 缺暗场、SLM USB 物理掉线，置顶物理测试门控；提出 train/selection_validation/final_test 三层分组、冻结快照并行分支与同起点同预算配对物理比较。人工撰写，未实验。
<!-- provenance:end -->

> 状态：**离线预注册计划；本轮未占用设备，未执行任何硬件采集**。
> 设备纪律：任何实验段须单独批准，按 `docs/dev/hardware_discipline.md` 报告占用/释放；
> 当前 SLM 控制器 USB 物理掉线未排除前不申请窗口，详见 §1.1。
> 本文只定义实验口径与判据，不改动模型、脚本或任何门控状态。

## 摘要

当前 transfer 线没有可用的硬件验收证据：#234/#236 双门有效 fail，`transfer light/none` 保持暂停；
#247 轴映射两轮采集均不冻结；#238 正式 g₂π 缺同曝光熄灯暗场。11-21 晚 SLM 控制器
枚举消失，属于物理层掉线，必须先人工恢复。因此**物理测试计划置顶**，模型与数据复用工作
一律先离线做，不能靠调模型或复用数据给双门翻案。

闭环中确实存在可复用的“精确下发相位—同次 CCD 帧—曝光元数据”配对样本，适合在冻结快照上
并行训练多个候选。但现有代码有三处会让数据复用变成泄漏：晋级评分把所有非 `train` 行当
验证集（含 `test`）；每 N 个**被接受**轮次留验证，注释与实际行为不符；同一验证集在多轮 refit
中反复用于晋级。方案采用 `train / selection_validation / final_test` 三层分组，离线并行分支
共享同一快照，最终物理比较使用独立起点、同预算、配对交错，并把适配耗时计入端到端收益。

## 1. 当前现状（事实与未决项分开）

### 1.1 物理状态

- 2026-11-21 最后一次实验系统尝试在打开设备前失败：`-10002 未找到USB设备`；
  `Get-PnpDevice` 枚举不到 Santec/SLM，无残留进程句柄，判为控制器/线缆/供电层物理掉线，
  非代码问题。本轮未开任何设备，SLM/CCD/激光空闲，无锁持有。证据：
  `docs/dev/agent_notes_20261121.md` §98–120。
- 11-21 六步预检曾 `verdict=ok`（0.05 ms，峰值 1834 counts），但那是掉线前状态，**不是当前
  设备可用性的证据**；下一次窗口必须重做预检。
- 本轮（计划撰写）无设备占用，无 issue 状态更改由实验产生；issue 创建/置顶见本文末。

### 1.2 transfer 门控

| 项目 | 当前事实 | 结论 |
|---|---|---|
| #234/#236 双门 | 强度门 `relL2=0.8849` vs `δ=0.20`，12/12 fail；方向门 pooled 4/14（需 10） | 有效 fail，暂停 `transfer light/none`；不得用闭环复用数据绕过门 |
| #247 轴映射 | A1 44 帧、A1b 20 帧；blaze2d 残差合格但 1-D 探针族不自洽（tilt_x vs tilt_y 仅 0.46°） | 仍歧义，不冻结；旧 `frozen=true` 结论作废 |
| #238 g₂π | 仅 4 帧/灰度、无熄灯暗场，缺第三周期点；hook 无硬件实现 | 不达永久报告门槛，不发布新 g₂π |
| 在线参数轨迹 | 跨闭环 6 轮全部 `accepted=false`；真实数据 7 次 fit 迭代损失 `0.39325→0.34548` | 拟合下降不等于物理验收；两者口径不同，不能当同一轨迹 |

证据文件：`data/debug/slm_transfer/p3_gate_20261120/{strength_gate,direction_gate}.json`、
`docs/dev/next_experiment_plan_and_capture_20261120.md` §0/§4、
`docs/dev/agent_notes_20261121.md` §2/§4/§5、
`report/shape_trials/transfer_online_params/artifacts/transfer_online_params_summary.json`。

### 1.3 可复用数据与缺口

可用：
- `data/debug/slm_transfer/p3_zernike_20261120/`：78 个 `sample_*.npz`，train 56 / test 12 /
  calibration 10；`raw_frames (3,1944,2592) uint8`、`model_phase(128²)`、`panel_phase(1200×1920)`、
  `exposure_ms=0.087`；manifest 有 split/peak/饱和/时间戳。
- `p3_direction_pass{1,2}_20261120/`：方向门样本与 `_optical_probe_flat.npz`。
- `p3_fit_20261120/frozen_parameters.json`（checkpoint，SHA 记于 strength_gate）。
- `data/debug/slm_transfer/20261120_220546/anchored/`：`capture_records.pkl`（10 条，含
  `file/frames/loss/metrics/exposure_ms/bit_depth`）、`iterations.pkl`（20 条，含 384² 相位与
  `terms` 指标）、10 个 `capture_*.npz`、manifest 与审计（30 原始帧，峰值 95/255）。
- `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights/weights_history.jsonl`：
  7×18 真实 fit 参数轨迹。

缺口：
- 强度门 hold-out 无同曝光合法暗场，归档候选 `not assessable`，不能事后补救；
- 闭环登记只保留被接受轮次（`closed_loop_shaping.py:1153–1177`），样本分布被优化器与验收共同筛选；
- `adaptation.validation_quality` 把 `split != "train"` 全部当验证（`adaptation.py:20–32`），
  `fit.load_dataset` 又加载 `train/test/validation`（`fit.py:114`）；若种子带 `test` 探针会进晋级；
- `add_round` 只允许 `train/validation`（`closed_loop_shaping.py:611`），没有 `final_test`；
- 相邻轮相位高度相关，按帧随机切分会让近邻相位跨到两侧，验证偏乐观；
- 无跨 session / 独立光路状态数据，不能声称普遍迁移能力。

## 2. 置顶物理测试计划（优先级最高）

```mermaid
flowchart TD
    P0[P0 硬件恢复：人工检查 USB/供电/线缆] --> P1[P1 六步光路预检 verdict=ok]
    P1 --> G{双门是否已过?}
    G -- 否 --> O[离线修模型/探针；禁止硬件 transfer --execute]
    G -- 是 --> P2[P2 #247 10 方向映射冻结门]
    P2 --> P3[P3 #238 正式 g2pi：暗场 hook + 20 帧/灰度 + 3 周期]
    P3 --> P4[P4 物理配对比较：冻结候选 vs 在位模型]
```

**P0 硬件恢复门（新增、最高优先级）**：SLM 物理掉线未排除前不申请窗口；人工确认后先跑
`python scripts/slm/probe_optical_path_validity.py --session <new> --wait-until-idle 900`，
要求 `verdict=ok`、0.05 ms 量级曝光不超量程、离焦/倾斜响应证明 SLM 真在调制，并写
`optical_path_record.json`。失败即停，不反复 open。

**P1 transfer 强度门**：沿用预注册 `δ=0.20` 口径与 6 项有效性前置（checkpoint 哈希、拆分、
ROI/mask、曝光记账、暗场/位深、settle 规则、脚本哈希）；阈值不得事后调整。当前 0.8849 与
4/14 距门很远，先离线修模型。

**P2 #247 映射冻结门**：残差 RMS ≤1.0 px **且**相对 ≤2% **且** 10 方向自洽（同轴差 ≤2°、
两轴 ≈88.544°）三者同时满足才写映射；`focal_magnification` 未实测标“反推”；禁止写
`slm_geometry_calib.npz`，除非用户单独批准。

**P3 #238 正式 g₂π 门**：先补照明熄灯 hook（否则 `--dark-frames N>0` fail-fast）；20 帧/灰度、
3 周期点 32/48/64、palindrome 顺序、ABBA 功率参考、每 block 前后各 20 帧同曝光暗场；达
§6.6 才发布。

**窗口内测量序列**：六步预检 →（冷却）→ #247 A1 续采 →（冷却 ≥200 s 或按预注册 20 s）→
#238 B1 → `finally: set_grayscale(0) → cam.close → slm.close → lock.release`；全程 `DeviceLock`
+ `--wait-until-idle` + 唯一新 `--out`；按 §9 报告占用与释放。

## 3. 闭环数据复用方案

### 3.1 配对单位与分组

一次**实际下发并采集**的事件为最小样本：`sample_id`、请求相位与实际下发相位、同次 CCD 原始帧、
曝光、相机格式/位深、光路/设备身份、门禁状态、单调时间戳、阶段标签。同一相位重复曝光归为
一组，不可跨拆分侧。对每个候选模型保存对**同一 sample_id** 的预测与版本指纹。

三层拆分按组而非按帧：
- `train`：适配/拟合可用；
- `selection_validation`：只用于候选晋级与早停，允许被多次查询，但不作为最终证据；
- `final_test`：训练与选择全程封存，物理比较开始前不读。

分组键用相位族/探针方向/轮次/session，禁止随机帧切分。种子数据复制时保留原 split
（`closed_loop_shaping.py:556–588`），若含 `test` 必须在入口重标记或排除，不能直接进
`validation_quality`。

### 3.2 代码口径需要修正的点（本计划不含实施）

1. `validation_quality` 只接受 `selection_validation`，显式拒绝 `test/final_test` 参与评分。
2. 验证划分按**轮次序号**预注册（例如每 5 轮固定 1 轮验证），不依赖“accepted”条件，避免
   接受率变化改变训练/验证分布；若只在接受轮采样，必须在报告注明选择偏差。
3. 闭环登记支持 `final_test` 标签且只在独立探针/独立 session 写入；封存集不进 refit。
4. manifest 增加 `sample_id`、`group_id`、`requested_phase`/`applied_phase`、split 版本，
   并记录脚本/配置哈希，保证离线分支可复现。

### 3.3 离线并行探索

在冻结快照上从同一 checkpoint 启动多个分支（在位冻结模型、仅适配几何/增益、全参数适配、
不同 optimizer），共享同一 `train` 与 `selection_validation`，使用同一预处理、ROI、曝光口径。
并行只发生在离线训练；每分支训练完即冻结候选，再进入物理比较。禁止分支在同一轮闭环里
互相改变采集分布。

```mermaid
flowchart LR
    S[冻结采集快照 + split v1] --> A[分支A 在位模型]
    S --> B[分支B 几何/增益适配]
    S --> C[分支C 全参数适配]
    S --> D[分支D 新优化器]
    A --> Q[统一 selection_validation 打分]
    B --> Q
    C --> Q
    D --> Q
    Q --> F[冻结候选 → 物理配对比较]
    T[final_test 封存] --> F
```

## 4. 物理配对比较与验收

采用 2×2 因子（模型：在位冻结 vs 适配；优化器：当前 vs 候选），每次物理变体从同一
起点相位、同一目标、同随机种子/候选顺序、同 CCD 调用预算出发。顺序交错或 A–B–B–A 平衡
并记录 session/顺序；不能并行占设备时按配对顺序执行。

**最小区分集**：固定锚点重复采集估漂移；锚点附近两个物理可解释、相互独立的相位方向各做
正/反扰动（共 4 相位、同曝光），检验局部梯度方向；一个训练相位族之外的预注册探针组做泛化
检查；闭环比较用相同起点与预算。重复次数按噪声定，不给固定魔数。

**指标（预先定义，看结果前冻结阈值）**：
- 模型层：独立相位族 correlation、relative L2、CV 误差；扰动方向一致率；相对冻结模型改进
  与按试验组计算的不确定性。
- 闭环层：固定 CCD 调用预算下达标比例与最终指标；达标调用次数、墙钟时间（含适配与排队）、
  失败/回滚/门禁拒绝次数。
- 端到端效率 = 达标预算节省 − 适配额外耗时；只有包含适配成本仍为正才算效率提升。

**可证伪判据**：在相同数据与物理预算下，适配或新优化器在独立物理测试中改善预先指定的闭环
效率/结果指标，且失败/饱和不增加，才判有效。仅有训练损失下降、同一验证集上涨或闭环样本
内相关性提高，只能写“该数据上的离线拟合/选择改善”，不得宣称泛化或普遍提升。

## 5. 任务项

| # | 任务 | 归属 | 依赖 | 产出 |
|---|---|---|---|---|
| T0 | 人工恢复 SLM USB/供电/线缆；确认设备枚举 | 用户/硬件 | 无 | 枚举成功记录 |
| T1 | 六步光路预检，写 `optical_path_record.json` | 硬件窗口 | T0 | verdict=ok |
| T2 | 离线修正 split 泄漏口径与 manifest 字段 | 实现车道 | 无 | 单测 + 报告 |
| T3 | 冻结数据快照 v1，建立三层 split 与哈希清单 | 离线车道 | T2 | `snapshot.json` |
| T4 | 并行训练 4 个分支，统一打分并冻结候选 | 离线车道 | T3 | 候选 checkpoint + 比较表 |
| T5 | #247 10 方向映射冻结；#238 暗场 hook 与正式采集 | 硬件窗口 | T1 + 门控 | 冻结映射/g₂π |
| T6 | 物理配对比较（2×2），交错执行 | 硬件窗口 | T4 + T5 + 双门放行 | 配对结果表 |
| T7 | 写总结报告，判定效率收益与失败原因 | 文档车道 | T6 | 正式报告 |

## 6. 风险与边界

- 双门未过前，任何“transfer 可用”结论都不成立；复用数据不能替代硬件验收。
- #247 映射未冻结时，目标落点与方向探针不可信，物理比较必须等待 P2。
- 闭环接受样本有选择偏差，拒绝样本未登记；不能代表任意相位上的预测能力。
- 跨 session/光路迁移没有数据支撑，结论限定在本窗口与已测相位族。
- 并行训练可能因显存/IO 竞争反而变慢，必须用端到端墙钟核算。

## 7. 关联

- `docs/dev/next_experiment_plan_and_capture_20261120.md`（冻结总计划与门控）
- `docs/dev/agent_notes_20261121.md`（最新物理状态）
- `libs/skills/slm-mil-transfer/references/planning.md`（分组与比较口径）
- `report/shape_trials/transfer_online_params/`（在线参数轨迹）
- `scripts/slm/visualize_transfer_online_params.py`（在线参数轨迹生成脚本）
- `scripts/slm/visualize_weights_tsne.py`（权重轨迹 t-SNE 诊断脚本）
- `scripts/slm/diagnose_zernike_direction_lr.py`（方向一致性观察性诊断脚本）
- GitHub issue：[#254](https://github.com/ywzhang909/AO-shaping/issues/254)（P0，已置顶）
