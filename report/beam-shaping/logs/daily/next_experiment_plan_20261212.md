# 下一阶段实验计划（2026-12-12）

> 承接 [`next_experiment_plan_20261211.md`](next_experiment_plan_20261211.md) 与当日报告。
> 本文按 `report/`、`docs/dev/` 与 git 提交汇总 **2026-12-11 全天**任务（光瞳边界信号离线重设计、光瞳门控采集窗口、离轴大目标反演硬件对照、相机原点对齐反演、单盘导出与灰度编码往返、光束质量五项优化方案、周报）与 **2026-12-12** 凌晨落盘项，并同步 issue 状态；给出下一工作块。
> **授权边界**：本文不构成设备启动、长时间运行、阈值修改的授权；issue 关闭已按各自 issue 自述的完成口径执行并在 issue 内留评论，不由本文授权。
> **12-12 / 12-13 滚动更新**：当日任务执行情况与 issue 状态同步已迁至滚动载体 [`docs/dev/plans/ROADMAP.md`](plans/ROADMAP.md)（本文件保留为 12-12 当日计划，不再追加按日内容）。

## 0. 2026-12-11 任务执行情况

### 0.1 执行清单

| # | 工作项 | 交付 / 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **光瞳边界定位信号离线重设计 + +1 级瓣可定界性验证** | [`pupil_boundary_signal_redesign_20261211.md`](../plans/pupil_boundary_signal_redesign_20261211.md)、[`pupil_plus1_boundary_offline_20261211.md`](../../../../report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md) | 步骤 1 裁定 `occlude_scan_knee_r2` 批次**含 blaze**（r060+ 相位为 32 级 ramp、满 2π），此前「无 blaze」结论**作废**；逐帧显式隔离 +1 后裁定 **DEFINABLE**：E1 饱和膝 **r\*=480 px**（r∈[600,800] 平台相对波动 0.34%）、r50/r1pct 于 r≈360 px 与 0 级同宽；观测量冻结为「E1 饱和膝 r\* + r50 宽度收敛」；预注册的 r99 匹配门在该信号上不成立，**不用 r99** | 纯离线，原始帧只读；**未改 `src/`** |
| 2 | **光瞳门控采集窗口（设备）** | `data/capture/pupil_gate_20261211/`（optical_path_diagnostic、pupil_remeasure、pupil_remeasure_r2、occlude_scan_knee、occlude_scan_knee_r2、knife_block_depth、knife_block_depth_r2、dark_baselines） | 采集成功：平场峰值 2777 counts、质心 (1233.83, 1106.53) px、对参考偏移 4.02 px（门 ≤30 px 通过）、FWHM 14×14 CCD px、饱和像素 0、能量比 1.030（±30% 通过）；供 #1 离线分析使用 | 设备窗口；按运行手册执行，代理未代为采集 |
| 3 | **离轴大尺寸目标相位反演硬件对照** | [`target_phase_offzero_20261211`](../../../../report/shape_trials/target_phase_offzero_20261211/README.md) | **负结果**：边长 600 CCD px、中心移至 (1654.8, 1107.1)、同读回曝光 0.097 ms，十字 ΔEE +0.0000545 / ΔCV **−0.0526** / ΔPearson +0.0139；星形 ΔEE +0.0000055 / ΔCV **−0.0056** / ΔPearson **−0.0029**；两形状均未获三项联合优势，**联合胜出条件未满足**。只来自真实 CCD 帧，离线优化结果不参与判决 | 设备窗口（SLM #1 + Daheng CCD + 激光 1064 nm，0.097 ms）；目标包围盒与采样窗均在 2592×1944 全幅内，零级盘半径 40 px、与目标净间隔 80.8 px、零交叠 |
| 4 | **相机原点对齐反演（离线）** | [`target_phase_origin_inversion_20261211`](../../../../report/shape_trials/target_phase_origin_inversion_20261211/README.md) | **原点对齐修复 star**：checkpoint 原点下 star 在 R180/R220/R262 联合判定全 **False**；flat_peak 原点（本会话全幅平场峰位）下 star 三半径全 **True**（如 R262：EE 0.1331→0.1376、CV 0.4975→0.1726、Pearson 0.7150→0.8069）；cross 在两种原点下均联合胜出 | 纯离线（模型空间，冻结检查点 + PSF σ=6.79/5.94 CCD px + 同门控半径） |
| 5 | **target→phase 单盘导出与灰度编码往返** | [`target_phase_tool_20261211`](../../../../report/shape_trials/target_phase_tool_20261211/README.md) + `commands.md` | 两形状、四套盘生成成功，17 个数组清单核验通过；灰度周期性与盘加载往返：5 项单测 + 4 套真实生成盘往返核验通过、三模块收口 31 项通过；**新盘采用 993 灰度回放**（与旧驱动弧度编码不同，实测比较须明确保留这一编码变化）；新盘同曝光实测：前置探测通过（0.05 ms、峰值 2951、饱和 0），第 2 步相机控制权限被拒绝、0 帧 | 设备窗口被并发占用，**相机 InvalidAccess 归因并发车道**（`data/debug/slm_transfer/20261211_205924/` 首次 capture 20:59:29–21:06:07、后续 CCD blocks 至 21:09:36），非设备故障；重试已授权；新增取锁前及持锁等待后、开相机前近 10 分钟写入活动检查 |
| 6 | **倾斜相位方向角自动沿 CCD 长边 + 显式覆盖** | commit `4dfffae4`（`docs/dev/module_inventory.md` 更新） | 代码侧落地；`倾斜相位方向角` 支持自动沿 CCD 长边与显式覆盖 | 离线代码改动，未在实验系统上回归 |
| 7 | **光束质量应用闭环整形五项优化方案** | [`beam_quality_optimization_plans_20261211`](../../../../report/shape_trials/beam_quality_optimization_plans_20261211/README.md) | 五项按依赖排序：P1 物理预测模型重标定、P2 前向参考帧原点对齐（代码侧已落地），P3 光瞳门控约束、P4 闭环路线对照、P5 曝光采集标定（待设备窗口）；冻结判据不退：β∈[0.75,1.25]、cosine≥0.8、差分信噪比≥6、参考漂移≤1 px、饱和=0 | 方案（含代码侧两项）为离线落地；P3–P5 需设备 |
| 8 | **周报（light-field shaping / weekly shaping）** | [`light_field_shaping_weekly_20261211`](../../../../report/shape_trials/light_field_shaping_weekly_20261211/light_field_shaping_weekly_20261211.md)、[`weekly_shaping_20261211`](../../../../report/shape_trials/weekly_shaping_20261211/figures_manifest.json) | 10 日公平对照：cross 反演三项全胜、star 混合（无联合胜出），**跨形状泛化不成立**；整窗相关被束心主导，平场帧得分高于模型，该数不作精度引用；前向差距根因两份文档分歧（见 §5）；光束质量工作已计划、未进行实验 | 纯离线/只读既有采集；未占设备 |
| 9 | **未登记车道产物（证据在 `data/`，报告待补）** | `src/ao_shaping/tools/ccd/dark_subtract.py` + `tests/ao_shaping/tools/ccd/test_dark_subtract.py`、`scripts/ccd/beam_profile_section_from_image_20261211.py`、`scripts/slm/hwverify_geom_rotation_20261211.py`、`data/debug/slm_transfer/20261211_*`（7 次运行，205924 记录 42 帧 / 14 captures / 4 blocks ACCEPTED、`status=passed`）、`docs/slm-200/性能测试.md` | 均**未在 `report/` 登记**，本表只作证据提示，不引入其结论；dark_subtract / beam_profile / geom_rotation / slm_transfer 应各自补登记报告并归口对应 issue | 离线/设备混合；报告归口待定 |

### 0.2 设备占用与独占冲突

- **12-11 设备窗口**：`pupil_gate_20261211`（光路标定 + 光瞳重测 + 遮挡扫描 + 刀口 + 暗场，SLM #1 + CCD + 激光，正常收尾）；`target_phase_offzero` 13:08 起 live（0.097 ms 读回）；`target_phase_tool` 探测 0.05 ms、第 2 步 21:04 相机权限被拒；`slm_transfer` 17:39–21:09 共 7 次运行（205924 窗口 20:59–21:09）；SLM-200 性能测试 19:32–20:12。
- **相机 InvalidAccess（`gxipy` −8 / Access denied −1005 / 写 CCP 寄存器被拒）归因并发车道**：2026-12-11 21:04:52 落在 `slm_transfer/20261211_205924` 首次采集窗口（20:59:29–21:06:07）内，其 audit 42 帧 / 14 captures / `status=passed`。**不推定占用者，不作为相机故障解释**；相机访问被拒不再作为相机故障。
- 本车道（本文）全程只读，未占 SLM / CCD / 激光。

### 0.3 关键数据（复现基线）

- **冻结分母（offzero）**：E(0)=**76,532,272** counts（本次冻结采样口径，采样间距 2 CCD px 直接求和，未乘 4 作面积补偿；不作为全分辨率物理分数解释）。
- **曝光**：offzero 0.097 ms；target_phase_tool 探测 0.05 ms（峰值 2951、饱和 0）；pupil_gate 平场 0.071 ms（峰值 2777、饱和 0）。
- **零级观测量**：零级盘半径 **40 px**、零级分数约 **1.1% E(0)**；offzero 中零级中心 (1234.0,1106.0)、至目标包围盒净间隔 80.8 px（零交叠）。
- **+1 级瓣观测量（冻结）**：E1 饱和膝 **r\*=480 px**；r∈[600,800] 平台相对波动 0.34%；r50/r1pct 于 r≈360 px 与 0 级同宽；r99 匹配门不成立（不用）。
- **相机原点对齐**：flat_peak 原点 = 本会话全幅平场峰位；修复 star（R180/R220/R262 联合判定 False→True）；cross 恒 True。
- **光瞳/PSF**：offzero 沿用历史适配（半径 487 面板 px、PSF FWHM 16×14 CCD px），**未**在本轮重标定；pupil_gate 当日实测 FWHM 14×14 px。

## 1. Issue 状态同步（2026-12-12）

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#247** `[光路标定] 倾斜/离焦探测零级并接入可微前向校正` | 评论，**保持开放** | 12-11 新增零级观测量（零级盘半径 40 px、约 1.1% E(0)）与 +1 瓣可定界裁定（r\*=480 px，零级同步衰减、能量向 +1 转移）；零级与目标零交叠（净间隔 80.8 px）；「强度模板不直接相减、须复场/加性分离后遮罩」方向保持；倾斜相位方向角已支持自动沿 CCD 长边/显式覆盖（`4dfffae4`）；tilt/defocus sweep 与接入可微前向**仍未做** [#247 评论](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7630287312) |

| **#254** `[P0 Transfer 效率与闭环数据复用]` | 评论，**保持开放** | 12-11 该线路获得设备窗口（`slm_transfer` 7 次运行，205924：42 帧 / 14 captures / 4 blocks ACCEPTED、`status=passed`）；但 P0 的 train/selection/final_test 三层分组与 2×2 交错物理配对比较**未达成**（本次 `acceptance_enabled=false`，run_success 报告 `no_success`：无独立 CCD 块作为验收证据、未测释放-重开间隔）；T6/T7 仍待双门与 #247 放行 [#254 评论](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7630288003) |

| **#221** `[任意形状远场整形现状与下一步]` | 评论，**保持开放** | 12-11 两项新证据：①离轴 600 px 大目标（中心移至 (1654.8,1107.1)、0.097 ms）反演 vs 迁移终盘**负结果**（十字 ΔCV −0.0526、星形 ΔCV −0.0056/ΔP −0.0029，联合胜出未满足）；②相机原点对齐（flat_peak）修复 star 在 R180/R220/R262 的联合判定（False→True），cross 恒 True。判定：**近轴验证集形状（含原点对齐）可联合胜出，离轴大目标不可**；离轴不判反演优于 transfer [#221 评论](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7630288686) |

| **#264** `[设备层路径：待用户硬件放行]` | 评论，**保持开放** | 12-11 硬件窗口已用于多项相关采集（pupil_gate、offzero、slm_transfer、target_phase_tool 探测）；相机 InvalidAccess 已归因并发车道（`slm_transfer/20261211_205924` 20:59–21:09），**非设备故障**，不作为 L2 硬件故障证据；设备层 L2 模板失配调查（面板/驱动板相位保持 5 帧 + 驱动板 ID 告警 + 漂移重采）仍需专门窗口，`needs-info` 前提部分解除 [#264 评论](https://github.com/ywzhang909/AO-shaping/issues/264#issuecomment-7630289534) |

| **#263** `[nuisance 模型诊断层]` | 评论，**保持开放** | 相机原点（flat_peak vs checkpoint）作为一类几何/nuisance 因素被**显式化并修复**：star 三半径联合判定 False→True、cross 恒 True（`target_phase_origin_inversion_20261211`）；支持「几何/nuisance 显式化」方向，但原诊断层（光斑抖动显式化）本身仍未关闭 [#263 评论](https://github.com/ywzhang909/AO-shaping/issues/263#issuecomment-7630290233) |

| **#235** `[物理预测模型输入一致性]` | 评论，**保持开放** | 12-11 单盘导出改为 **993 灰度回放**（与旧驱动弧度编码不同），灰度周期性与 4 套真实生成盘加载往返核验通过；实测比较需显式保留这一编码变化；`shift_phase` 写入前向与零级 argmax→box centroid 仍未实施 [#235 评论](https://github.com/ywzhang909/AO-shaping/issues/235#issuecomment-7630290886) |

| **#238** `[SLM 逐像元值映射 LUT]` | 评论，**保持开放** | 灰度周期性、盘加载往返（4 套真实盘 + 5 项单测 + 三模块收口 31 项）通过，支撑「灰度索引 + 单调约束」方向；1×1 共享 LUT 与 3×3/5×5 串扰核的正式实现/验收未做 [#238 评论](https://github.com/ywzhang909/AO-shaping/issues/238#issuecomment-7630291552) |

| #259 / #260 / #234 / #236 / #156 / #165 / #146 | 本轮无动作 | 本轮报告未推进或修正这些 issue 的判据 | — |

## 2. 下一工作块（按优先级）

### 2.1 光瞳门控整形采集：预注册已冻结，+1 边界观测量已定界（最高优先，设备）
- **依据**：§0.1 #1 把 +1 级瓣 E1 饱和膝 r\*=480 px 冻结为光瞳边界观测量（r99 不用、r50 宽度收敛为辅）；§0.1 #2 已在该窗口完成光瞳重测与遮挡/刀口/暗场采集。下一次设备窗的第一件事是**按已冻结预注册执行门控整形采集**（`pupil_gate_capture_prereg_20261211.md` §4 判据 2026-12-11 冻结、只读），并以 r\* 作为光瞳边界信号替代原「重算候选半径」。
- **门禁**：§0.1 #2 同口径当日重测光瞳中心/半径（偏差 >2 px 则重测重算）、同曝光暗场 ≥20 帧、参考质心漂移 ≤1.0 px、G1 六步光路标定记录。
- **纪律**：采集前不建 `bench.lock`；`--dry-run`/`--live` 分离；不因离线或旧批数据回改阈值。

### 2.2 相机原点对齐落地（离线，代码侧）
- 把 flat_peak 原点（本会话全幅平场峰位）更新写入冻结前向参数/相机原点及采样网格，作为前向预测接入点；§0.1 #4 已证明该对齐修复 star（R180/R220/R262 False→True）。
- **口径**：`checkpoint` 原点仅作历史对比保留；默认采用 `flat_peak` 原点并在报告中标注来源。

### 2.3 离轴大目标结论（负结果，不扩展）
- §0.1 #3 离轴 600 px 两形状均未获联合优势，**不把离轴作为下一优先**；待 §2.1 门控数据与前向模型修正后，再用验证集数据重新评估离轴（含原点对齐后的离轴对照）。

### 2.4 光束质量方案执行顺序
- P1/P2（重标定、原点对齐）代码侧已落地，并入 §2.2；P3 光瞳门控约束并入 §2.1；P4 闭环路线对照、P5 曝光采集标定待设备窗口，按 `beam_quality_optimization_plans_20261211.md` §5 顺序执行，冻结判据不退。

### 2.5 设备层 #264：L2 模板失配调查仍需专门窗口
- 相机 InvalidAccess 已归因并发车道（§0.2），不再视作相机故障；L2 调查（SLM 面板/驱动板相位保持 5 帧 + 驱动板 ID 告警 + 漂移重采）仍需在无并发采集的窗口执行；**不与其他车道共享同一窗口**（§0.2 的冲突机制已写入采集脚本检查）。

### 2.6 灰度编码一致性（#235/#238）
- 新盘 993 灰度回放与旧弧度编码差异须在实测比较中显式保留；`shift_phase` 写入前向与零级 argmax→box centroid 待实施（离线，不占窗口）。

### 2.7 未登记产物归口
- `dark_subtract`、`beam_profile_section_from_image`、`hwverify_geom_rotation`、`slm_transfer` 12-11 运行、SLM-200 性能测试各自补登记报告并归口对应 issue（#254 / #247 / 光束质量）；在登记前其结论不进入正式判定。

### 2.8 施工顺序与纪律
- **施工顺序**：§2.1（门控整形采集，含 r\* 观测量）与 §2.2（原点对齐）为下一次设备窗主任务；§2.6 为离线可先行；§2.3/§2.5 待上述完成。
- **纪律**：任何采集不得放宽冻结阈值、改模板、把 fail 报成 pass；采集期间不建 `bench.lock`；原始数据不改，派生数据隔离在 `data/debug/`；报告一律简体中文，证伪结果原样记录、不美化、不换指标、不只报占优形状；跨形状结论按形状分别判定，不合并为单一均值；相机独占冲突（§0.2）在采集脚本中先查并发写入活动再开相机。
