---
类型: 分析报告
领域: shape_trials
证据类型: 离线分析（E1 干跑预演、E6 只读重算、E7 离线分段计时）与 E3 复用核对
复现状态: 部分可复现（离线可判项已验证；E1/E2/E4/E5 真机与 E3 真实 CITL-B 臂数据待采集）
实验结论: 证据不足（M1–M4 主判据与真机采集尚未执行，本报告不构成达标判定）
实验日期: 2026-12-26
代码版本: 75bb7ca9（基线）＋随本报告提交的 scripts/slm/init_ablation_20261226.py、src/ao_shaping/tools/slm/init_ablation.py、tests/ao_shaping/tools/slm/test_init_ablation.py、scripts/slm/analytic_wfs_scope_20261226.py、tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py
原始数据: data/debug/analytic_init_evidence_20261226/20261226T073858398509Z/（E1 干跑）、data/debug/analytic_init_evidence_20261226/20261226T072136152518Z/wfs_scope.json（E6 重算）、data/debug/zernike_correction_20261224/（E6 输入）
冻结判据: report/beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md
文档状态: 正式
---

# 解析初相与少步可微证据链：离线预演与可判项（E1干跑 / E3 / E6 / E7）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/init_ablation_20261226.py`](../../../scripts/slm/init_ablation_20261226.py)
> **数据/关联脚本**: [`scripts/slm/analytic_wfs_scope_20261226.py`](../../../scripts/slm/analytic_wfs_scope_20261226.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/init_ablation.py`](../../../src/ao_shaping/tools/slm/init_ablation.py)
> **数据/关联脚本**: [`tests/ao_shaping/tools/slm/test_init_ablation.py`](../../../tests/ao_shaping/tools/slm/test_init_ablation.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py`](../../../tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py)
> **运行环境**: 离线；无设备会话、无采集锁，未打开SLM/相机；E1干跑预演、E6只读重算与E7离线分段计时，产物在data/debug/analytic_init_evidence_20261226/。
> **说明**: 按解析初相+少步可微证据链采集计划登记离线可判项：E1八臂干跑96行（8臂×4形状×3重复，0–48步曲线）；E7离线T1+T2相对wall-clock误差≤5%；E3真实CITL-B臂缺失标missing_real_CITL_B；E6两轮WFS中位波前重算，57点掩膜与同轮entire area读数缺失不替代。M1–M4与真机采集待放行，冻结判据与历史结论未改。
<!-- provenance:end -->

## 摘要

**目的**：按《解析初相 + 少步可微：专利与论文证据链采集计划》（`report/beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md`）复核并记录E1–E7中离线可判的部分，明确哪些已闭环、哪些必须等真机放行，为后续E1→E4→E5真机采集提供唯一数据来源。

**主要结果**：

- E1干跑（`--dry-run`，无设备）：8臂 × 4形状 × 3重复 = 96行，逐行曲线覆盖0–48步（49点/行），逐步计时齐全。
- E7离线分段计时：T1纯求解 + T2面板灰度合成相对端到端wall-clock的相对误差为2.6×10⁻⁶–1.1×10⁻⁴（全部 ≤ 5%闭合门限）；T3灰度USB上传在离线标 `offline_no_usb`（`t3_ms=null`），`status=offline_partial`。
- E3：真实CITL-B臂数据缺失，标 `missing_real_CITL_B`；不以仿真替代，仅导出E1解析臂曲线的对应断点供后续并列。
- E6：沿用已有两轮WFS中位波前图（23×23网格529点）独立重算，best_iter共同有限点RMS降幅62.66% / 52.20%；因57点子孔径掩膜与同轮软件entire area读数缺失，三口径对照未做（空项不替代、不跨轮拼接）。
- 漂移：合成干跑无参考帧，96行全部 `drift_unknown`，保留不丢。

**最终判断**：离线可判项已按冻结口径完成并留证；M1–M4与E1/E2/E4/E5真机（含E7上传段、E3真实CITL-B臂）仍待硬件放行。本报告不得替代实测结论，当前结论只能记「证据不足」。

## 实验目的

1. 复核E1八臂（init ∈ {零, 随机, GS, 解析初相} × opt ∈ {搜索步, 解析Wirtinger步}）在合成目标上的干跑链路、ABBA臂序、0–48步曲线和逐步耗时是否按计划跑通。
2. 核对E3复用CITL-B臂的前提是否具备，并在缺失时明确标缺。
3. 完成E6整平口径对照的离线可判部分：对已有两轮WFS中位波前图重算，并标清缺失口径。
4. 完成E7三段计时的离线可判部分：T1/T2相对wall-clock的闭合检查与T3的离线标注。

## 实验条件

- 计划与冻结判据：`report/beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md`（M1–M4、统计口径、E7分段、漂移与臂序均按原文冻结，本轮未放宽、未修改）。
- 校准来源：`data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json`（12帧圆域闪耀光栅，`rms_residual_px=1.6225`）。
- 器件身份基准：`data/debug/identity_baseline_20261224/record.json`（新器件序列号尾90、1064nm 2π 灰度951；旧尾08 / 993仅留历史证据链，不混用、不互改）。
- 种子：20261226；GS迭代：8。
- 大恒CCD曝光/增益：同轮回读未核实；`report/adaptive-optics/slm_flatness_20261224/README.md` 的3.99 ms / 0.8属WFS曝光/积分增益，不可填给CCD。真机入口强制 `--ccd-config`（`camera=daheng`、`verified=true`、`round_id`、`verified_at_utc`、`drive_id`、`ccd_serial`、`ccd_exposure_ms`、`ccd_gain_db`），缺失即拒绝。
- 设备前置（只读自检闭口）：`src/ao_shaping/tools/kernels/device_mutex.py` 支持acquire与 `--check-only`，`scripts/slm/dynamic_closed_loop_stage01_20261223.py` 支持 `--check-only`；22项专测通过，异常退出后锁仍释放，新951与旧993不一致时拒绝直接复用。

## 实验方法

- **E1干跑**：`python scripts/slm/init_ablation_20261226.py --dry-run`，无设备、不取锁；合成目标上跑8臂，4形状（方形/圆形/环形/十字），每格3重复，ABBA交错块序（同一形状内不连续采同一臂），曲线取0–48步全曲线（断点0/3/6/12/24/48供统计）。核心实现 `src/ao_shaping/tools/slm/init_ablation.py`。
- **E3**：按 `report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md` 的B臂复用核对；缺失时标 `missing_real_CITL_B`，不以仿真或合成臂替代。
- **E6**：`python scripts/slm/analytic_wfs_scope_20261226.py` 只读重算 `data/debug/zernike_correction_20261224/` 两轮（`20261224_095634`、`20261224_193554`）的 `wavefront.npy`（多帧中位图，23×23子孔径网格529点）。`rms` 为有限点总体标准差，`pv` 为极差；仅共同有限点计算同轮降幅；`wavefront.npy` 单位沿用驱动与原报告标注的waves，未独立校验DLL单位。
- **E7**：三段独立计时（纯求解不含H2D与 `compose_panel_gray`；面板合成不含USB上传；上传段不含求解）。离线只有T1/T2，T3置空标 `offline_no_usb`；三段之和（离线为T1+T2）与端到端wall-clock在 ±5%内闭合，否则标 `timing_drift`。

## 判定依据

按计划原文冻结，本轮不改：

- M1少步性（主判据）：`n* ≤ 24` 少步成立，`12 < n* ≤ 24` 部分成立，`n* > 24` 不成立。
- M2可微增益（主判据）：24步预算下解析Wirtinger臂与搜索臂闭环CV配对差，bootstrap（10⁴ 次）95% CI不含0且方向为降才成立。
- M3模型可信（准入判据）：预测/实测残差图Pearson `r ≥ 0.6` 才允许「模型驱动」表述，`0.4 ≤ r < 0.6` 只报现象，`r < 0.4` 触发中止。
- M4可复现（次级）：E4每格3重复CV批间相对标准差 ≤ 15%且4形状收益方向一致。
- 统计口径：降幅只在同一统计范围前后计算；529与57子孔径不可互比；E6两套口径不可换算时并列展示并声明「不同源、不可拼接」。
- E7分段口径：三段独立计时，三段和与wall-clock ±5%闭合，否则标 `timing_drift`。
- 漂移处理：无参考帧的帧标 `drift_unknown` 保留不丢。

## 实验结果

### E1干跑（`20261226T073858398509Z`）

- 行数96 = 8臂 × 4形状 × 3重复；init计数zero/random/gs/analytic各24，opt计数search/wirtinger各48，4形状各24。
- 每行曲线49点（0–48步）；统计断点0/3/6/12/24/48。
- `timing` 状态：96行全为 `offline_partial`；`t1_ms` 6.10–151.97 ms，`t2_ms` 1.21–79.23 ms，`wall_ms` 7.50–204.44 ms；`t3_ms` 全 `null`。
- `drift`：96行全 `drift_unknown`（合成无参考帧）。
- `record.json`：`mode=dry_run`、`unit=E1`、`count=96`、`result={E2: requires_measurement, E3: missing_real_CITL_B, E7: offline_no_usb}`。

### E3复用核对

- 状态 `missing_real_CITL_B`：当前无真实CITL-B臂数据，不得以仿真替代；`E3.analytic` 仅列出E1解析臂在各断点的CV曲线供后续并列。
- 真实CITL-B臂须待 `citl_hypothesis_validation_20261225/PROTOCOL.md` 的B臂实测数据具备后再复用。

### E6整平口径对照（只读重算）

| 轮次 | best_iter | 共同有限点 | 初态RMS | best RMS | RMS降幅 | 57点掩膜 | 软件entire area |
|---|---|---|---|---|---|---|---|
| 20261224_095634 | 4 | 498 | 0.8522 | 0.3182 | 62.66% | 缺失 | 缺失 |
| 20261224_193554 | 2 | 503 | 0.8883 | 0.4246 | 52.20% | 缺失 | 缺失 |

（RMS单位沿用源数据waves，未独立校验DLL单位；`mask57_rms`、`entire_area_rms` 为null。）

### E7离线分段计时

- 相对误差（|T1+T2-wall|/wall）范围2.6×10⁻⁶–1.1×10⁻⁴，96行全部 ≤ 5%闭合门限；无 `timing_drift`。
- T3（灰度USB上传）离线为 `null` + `offline_no_usb`，三段之和实际只含T1+T2。

### 设备前置自检（只读）

- `device_mutex` acquire/`--check-only` 与Stage 01 `--check-only` 已可用；专项22项通过；异常退出后锁仍释放；新器件951与旧993不一致时拒绝直接复用。

## 讨论

- E2（模型可信度）、E1/E4/E5真机、E7上传段、E3真实CITL-B臂均未采集/未执行，故M1–M4无结论；本报告不给出任何达标或方向性判定。
- E6因缺57点原始掩膜与同轮软件entire area读数，无法给出三口径换算；按冻结统计口径不做拼接、不做跨轮替换。
- 大恒CCD曝光/增益必须在同轮标定后回读，禁止把WFS的3.99 ms / 0.8或跨轮曝光直接迁移。
- 干跑无硬件参考帧，`drift_unknown` 为预期，不代表实测漂移。
- 真机设备侧：SLM #1曾返回 -10002（USB设备找不到），需操作员检查控制器电源/USB后再放行。

## 结论

离线可判项（E1干跑、E3缺失核对、E6只读重算、E7离线分段计时）已按冻结口径完成并留证；M1–M4与E1/E2/E4/E5真机采集仍待硬件放行，E3待真实CITL-B数据。本报告不构成任何达标判定（证据不足），冻结判据与历史结论未改。

## 复现

离线可判项：

```bash
.venv\Scripts\python.exe scripts\slm\init_ablation_20261226.py --dry-run
.venv\Scripts\python.exe scripts\slm\analytic_wfs_scope_20261226.py
.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/test_init_ablation.py tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py -q
```

- 输入数据：`data/debug/analytic_init_evidence_20261226/20261226T073858398509Z/`（E1干跑config/rows/record）、`data/debug/analytic_init_evidence_20261226/20261226T072136152518Z/wfs_scope.json`（E6重算）、`data/debug/zernike_correction_20261224/`（E6输入）。
- 依赖：`src/ao_shaping/tools/slm/init_ablation.py`、`scripts/slm/init_ablation_20261226.py`、`scripts/slm/analytic_wfs_scope_20261226.py`（以上随本报告提交；E6只读重算另含测试 `tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py`）。
