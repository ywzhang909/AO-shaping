# 下一阶段实验计划（2026-12-05）

> 承接 [`next_experiment_plan_20261204.md`](next_experiment_plan_20261204.md) 与 [`agent_notes_20261204.md`](agent_notes_20261204.md)。
> 本文按 `report/`、`data/` 与 git 提交汇总 **2026-12-04 全天**任务（含 12-04 计划遗漏的当日下午项），同步 issue 状态，并给出下一工作块；**不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权**。
> 设备声明：本次整理（2026-12-05）全部为离线读取、回放复核与文档撰写，**未占用 SLM / CCD / 激光**；文内引用的 12-04 硬件占用逐项列于 §0.2。

## 0. 2026-12-04 任务执行情况（全天口径）

### 0.1 执行清单

| # | 工作项 | 交付 / 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | beam_quality 逐帧热路径优化（三处等价改写） | `src/ao_shaping/gui/ccd/beam_quality/analyzer.py`；`pytest tests/ao_shaping/gui/ccd/test_beam_quality.py --import-mode=importlib` **39 passed**，`ruff check` clean | 无行为变化，不改 `FrameMetrics` 与 UI | 不含 frame_source 背压 / trend_buffer / profile_widget 的行为取舍项 |
| 2 | `CaptureRoundWriter` 兼容适配（两处） | `src/ao_shaping/utils/slm/round_writer.py`；`test_round_writer.py` **15 passed** | 目录未预建自动 `mkdir`；非法队列项不再杀死 worker（原 `close()` 死锁） | 同步/协程两路径契约不变 |
| 3 | phase_speed npz 压缩移出硬件占用窗口 | commit `36257408`（+128/−27）；评审 `report/benchmarks/phase_speed/phase_speed_npz_decoupling_20261204.md` | 行为等价，缩短持锁时段 | 无新测量数据，未做端到端墙钟对照 |
| 4 | 采集稳定门与写盘参数透传 | commit `2e05a2dc`、`725dd823`、`14595bd9` | 数据集写盘 workers/compresslevel + 冻结稳定门接入 ABBA 采集脚本 | 稳定门判据本身未改 |
| 5 | **run6/run7 按 #260 新口径回放复核** | `report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md`、`run7_analysis_v2.md`（2026-12-04 00:53 UTC） | 两批 E1/E2/E3 **全部 `gradient_usable=false`**；run6 diff_snr 1.08–2.58、run7 1.07–2.69（门限 6.0） | 阻断原因是 SNR 与模板门，不是 β 点值；详见 §1 #259/#260 |
| 6 | **短闭环 EE 失配同相位差归因** | `report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md`；机读 `data/debug/attrib_ee_mismatch_20261204/attribution.json` | +32% 为 43 vs 688 网格 px 窗口口径伪影；实测 +9.7% 由信号级/曝光即可解释；同轮 ΔEE<0 真实且比模型差 14–21 个百分点 | **不声称权重调整改善封装能量**；40×40 ROI EE 硬门不变 |
| 7 | 相位翻转灰度差扫描正式报告 | `report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md`（12-03 采集，12-04 汇总） | `t_settle` 3.9–7.9 s ≫ `t_response` 19.2–360.4 ms；方向不对称无系统性 | settle 判据为 10% 幅度收敛，**不是** #35 的「连续两次读数一致」 |
| 8 | 闭环整形 A/B 配对效果验证计划 | `report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md` | **仅计划，未执行**；自检脚本本次复核 **退出码 0**（22 项校验全过） | 执行需逐次人工放行；硬门 40×40 ROI EE ≥ before |
| 9 | DualSpotFSM 相机层 A–G 硬件检查 | `report/hardware_checks/dual_spot_fsm_camera_ops_20261203.md` | `test_camera_ops_hardware.py` **7/7 通过**（41.63/39.81/35.35 s 三轮） | 仅两台 Daheng，暗场；软件触发楔住、AE 回读、增益三项记录为设备/驱动侧问题 |
| 10 | 大恒驱动 AE 回读修复 + 软件触发调查 | `report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md` | A 项已修复并硬件验证（枚举无 `On` 符号，改按数值映射，新增 `get_auto_exposure_range()`；离线 49 passed + 硬件两轮通过）；B 项为 GigE 全幅大 payload 丢帧，**设备/SDK 侧，驱动不改** | 三种缓解措施全无效；探针脚本不入库 |
| 11 | **run8 80 帧采集链** | `run8_chain_console.log`、`run8_probe.log`、`_run8_80frames_chain.ps1` | **中止，无 run8 数据**：09:45:35 探针第 1 步 `measure_exposure_ladder` 因 Daheng 连续帧模式等待一帧超时（5 s）失败 | 连续帧模式 ≠ §10 的软件触发 INCOMPLETE 帧，两者不可互相解释 |
| 12 | DualSpotFSM 闭环移植与仿真基准 | commit `a60e61a9`；`report/benchmarks/dual_spot_fsm_*` 四份（整定 / 质心速率 / 合束 / PID 方法） | 仿真结论：SIMC（τc=θ）多数配置最优、AMIGO 通用稳健、Tyreus–Luyben 偏保守 | **仅仿真**，实验系统阶跃整定未接入，不作硬件验收依据 |
| 13 | 溯源与工程收尾 | commit `836abf4`；provenance 表 336 条，`sync_report_provenance.py --check` clean | 4 处未跟踪报告归位，panel_dump/run7 amplitude 判读补登记 | 范围外既有改动保持未提交 |

### 0.2 设备占用汇总（12-04 实际发生，逐条可追）

| 时段 | 设备 | 事项 | 结果 |
|---|---|---|---|
| 12-03 21:51 – 12-04 | 两台 Daheng MER2-507-23GM NIR | DualSpotFSM 相机层 A–G 检查 | 7/7 通过，结束已归还并干净关闭 |
| 12-04 | 同上两台相机 | AE 回读修复验证 + 软件触发探针 | A 项通过；B 项定位设备/SDK 侧 |
| 12-04 09:45:09–09:45:35 | SLM #1（09:45:27.523 成功打开，1064 nm、2π=993）+ Daheng cam 0 | run8 探针第 1 步 | 连续帧首帧 5 s 超时中止；**日志未记录释放确认**，下次会话前须先确认无残留锁 |
| 12-03（数据于 12-04 汇总） | SLM #1 + 大恒 CCD | 相位翻转灰度差扫描 5 组 | 见 §0.1 第 7 项 |

> **口径更正**：`agent_notes_20261204.md` 的设备声明与「本日无新增实验结论」只覆盖当日上午的离线工作；当日下午另有上表第 9–11 项硬件占用，以及第 5–7 项**带实验口径结论**的离线归因/回放（窗口口径伪影、方向-幅值块不可用、稳定时间与响应时间量级差）。后续引用 12-04 结论一律以本表为准。

### 0.3 当日新增关键数字与使用边界

| 项 | 值 | 使用边界 |
|---|---|---|
| run6 / run7 块级 diff_snr | 1.08–2.58 / 1.07–2.69（18 行/批，门限 6.0） | 全部不可用；不得据 β 点值判幅值响应 |
| run6 / run7 块级 cosine | 0.199–0.952 / 0.491–0.905（门限 0.8） | <0.8 即 `template_mismatch`，β 无效 |
| 达 SNR 6.0 所需帧数倍数 | 约 **5–31×**（n_target = n_now×(6/SNR_now)²） | 仅采集前预算，不事后救块 |
| run6 E1@0.090 rad 两块一致性 | cosine 0.771 < 0.8；RMS 比 0.647 出 [0.7,1.4] | 既有判据失败，非新判据引入 |
| 短闭环模型窗口增益 | 43 px：+30.4%（重跑）/+32.2%（原始）；688 px：**+8.8%**（重跑）/+9.0%（保存相位） | 43 px 与 688 px 不可混用；两窗口数值接近不等于模型与实测一致 |
| 短闭环实测同轮 shaped/before（去背景） | 0.654 / 0.648；raw ΔEE −0.003114 / −0.003356 | 硬门未过，不构成改善 |
| 实测帧平底占比 | 99.3–99.8% 全帧能量来自约 15 ADU 平底 | raw EE 绝对值不可与模型比较 |
| SLM 翻转 `t_response` / `t_settle` | 全帧 Δ512 中位 360.4 ms；ROI 19.2–148.3 ms / 3.9–7.9 s | 不支持固定等待；不替代读数一致判据 |
| 实测帧率 | 全帧 ~11 fps（请求 20000）、ROI200 ~209 fps | 时间分辨率受相机帧率限制 |
| beam_quality 收益 | 遍历省 30–34%；未饱和帧整帧比较 ~38 ms→~0 ms | 位等改写，基准脚本未入库 |

## 1. Issue 同步与关闭裁定

### 1.1 已评论（2026-12-05，均保持 OPEN）

| Issue | 评论要点 | 不关闭的理由 |
|---|---|---|
| [#260](https://github.com/ywzhang909/AO-shaping/issues/260#issuecomment-7429197025) | run6/run7 按新判据回放：模板门与 CI 三态按设计拦截不可用块；AC1–AC4 未被推翻 | 前置条件（可判读的幅值响应数据）未满足；回放通过 ≠ 采集质量达标 |
| [#259](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7429197573) | β 塌缩在新口径下不可判读；run8 链中止无数据；连续帧超时与软件触发丢帧分开记录 | 编码标度根因未获新实测支持也未被推翻；`phase_reprojection` 路线未变 |
| [#221](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7429198078) | 短闭环失配归因四点结论 + A/B 配对计划预注册（自检退出 0 已复核） | 实测 EE 硬门仍未通过，任意形状整形效果未成立 |
| [#35](https://github.com/ywzhang909/AO-shaping/issues/35#issuecomment-7429198658) | flip_gray 正式报告补齐，`t_settle` ≫ `t_response` 支持「固定等待不可用」 | 报告用的是 10% 幅度收敛判据；`display_and_average` / `capture_settled` 未改为读数一致判据 |
| [#254](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7429199346) | 登记 phase_speed npz 解耦这一离线设备等待收益；配对验收所需梯度证据仍缺 | T6 交错物理配对比较未执行，T7 无输入 |

### 1.2 本次关闭数：0

当天没有工作项满足任何 open issue 的验收判据：可交付项均为离线等价改写、离线归因/回放、仅计划的预注册、或只覆盖相机的驱动修复；涉及实测效果的判据（40×40 ROI EE、diff_snr ≥ 6.0、cosine ≥ 0.8）全部未通过。因此只做进展登记，不关闭 issue。

### 1.3 已核对但不评论的 issue（避免重复通知）

- **#147**（Daheng 曝光上限去重实验验收）：12-04 修复的是 `get_auto_exposure_state()` 枚举回读，与「探测后工作曝光是否被重新 arm」不是同一判据，不构成其验收证据。
- **#252**（GUI 解耦采集接入）：npz 解耦只改 `tools/slm/phase_speed/measure.py`，未触碰桌面界面。
- **#161 / #223 / #165**：12-04 06:43 已有当日评论，本轮无新增证据。
- **#256 / #257 / #258 / #236 / #238 / #247 / #234 / #119 / #213 / #253**：当天无对应交付或实测数据，不新增评论。

## 2. 下一工作块（按依赖排序）

1. **run8 失败排查（离线先行，硬件需放行）**：先确认 SLM #1 / Daheng cam 0 无残留锁；连续帧模式首帧 5 s 超时单独定位（曝光量程 20 µs–1000 ms、帧率与 payload、流状态），不得套用软件触发 INCOMPLETE 帧的结论。
2. **方向-幅值 ABBA 重采（硬件，需放行）**：冻结判据不变；采集前按 #260 帧预算把每块帧数提高约 5–31×，叠加帧稳定判据（σ_floor=0.0392、T_effect=0.1175）与相位保持排查；两块一致性（cosine ≥ 0.8、RMS 比 ∈ [0.7,1.4]）为硬门。
3. **闭环 A/B 配对效果验证执行（硬件，需逐次放行）**：严格按 `closed_loop_shaping_ab_plan_20261204.md` 冻结口径，G1/G2 同曝光同 ROI 配对、holdout 目标最后采集、旧帧不复用；硬门 40×40 ROI EE ≥ before。
4. **短闭环口径修正（离线，可立即做）**：统一指标窗口与优化目标窗口（43 vs 688 网格 px），报告一律用与 40×40 相机 px 对应的窗口；去背景后再比较 EE 绝对值；完成前不判模型或权重有效。
5. **#35 读数一致判据实现（离线 + 回归）**：`display_and_average` / `capture_settled` 丢弃帧直到连续两次读数一致；用 flip_gray 与 run7 每探针 6–11% 峰值起伏做对照。
6. **DualSpotFSM 实验系统阶跃整定接入（硬件，需放行）**：仿真侧 SIMC/AMIGO 结论仅作初值参考，不作验收依据。
7. **工程收尾（离线）**：`--split` 采集的 187 文件 / 3.48 GB 样本需核对双相机索引与划分 manifest 后才能重拟合（#254 阻塞项）；12-04 两份回放报告的溯源登记已于本次补齐（登记数 340 → 342，`--check` clean），后续新报告仍须同步登记；共享工作树大量未提交改动按既有纪律分批提交，不在本计划代为提交。

## 3. 边界与禁止项

- 不得以模型一致性（corr/rel_l2）代替实测整形效果结论；不得把 CV 改善单独判为成功。
- 不得用低 SNR 块的 β 点值作非线性、饱和或塌缩结论；不得为通过判据而放宽 SNR/余弦门限。
- 不得复用旧批次帧作为 before/shaped 证据；holdout 不参与优化与阈值选择。
- 不得把连续帧模式超时与软件触发丢帧混为同一根因。
- 本计划不授权修改任何已预登记判据与阈值；如需调整，先出补充预注册。
