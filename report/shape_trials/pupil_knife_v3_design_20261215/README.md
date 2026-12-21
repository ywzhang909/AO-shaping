# 旋转后光瞳中心刀口复测 v3 测量设计报告（2026-12-15）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/hwverify_pupil_knife_v3_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_20261215.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_20261215.py simulate --s-values 10 30 60 100 --out data/analysis/pupil_knife_v3_sim --noise 20`
> **数据/关联脚本**: [`tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py`](../../../tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v2_20261214.py`](../../../scripts/slm/hwverify_pupil_knife_v2_20261214.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_edge_20261212.py`](../../../scripts/slm/hwverify_pupil_knife_edge_20261212.py)
> **运行环境**: 离线；仅仿真与单元测试，未占用SLM/CCD/激光
> **说明**: 旋转后光瞳中心刀口复测v3测量设计报告：依据r1诊断§6.1提出五项测量设计修订，采用多窗半宽联合拟合与G1–G6设计门（CORR_GATE=0.95），先判门再判冻结V1–V8；仿真复现s=100时|corr|=0.9637不可分离，不放宽阈值；未占用设备。
<!-- provenance:end -->

**日期**：2026-12-15
**性质**：离线设计与仿真验证，未占用SLM/CCD/激光，未运行`--device`
**预注册**：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md`（已冻结，2026-12-15 用户批准；冻结后不得修改）
**实现脚本**：`scripts/slm/hwverify_pupil_knife_v3_20261215.py`
**单元测试**：`tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py`
**数据状态**：r1原始采集`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/`未改动，仍判定为`PUPIL_EDGE_UNCONVERGED`，不采纳。

---

## 1. 摘要

r1诊断表明，旋转后光瞳中心刀口复测的两项失败（V5的R–s简并、V8的两轴过渡宽度差）主要来自测量设计与估计口径，而非光瞳被推翻。据此提出v3测量设计修订：扩大扫描范围并保证两端平台覆盖、提高每W采样密度、使用三个一级窗口半宽联合约束、显式扣除零级泄漏、两轴采用相同条件。

本版不修改冻结的V1–V8判据，而是在V1–V8之前增加测量设计门G1–G6，先判设计门再判V1–V8。设计门G6使用`CORR_GATE=0.95`（`|corr(R,s)| < 0.95`）、`se(R) ≤ 300 px`与设计包络`s∈[5, 70] px`。物理衍射前向模型仿真结果：`s=10/30/60`时全部设计门通过，`|corr(R,s)|`为0.671/0.790/0.895，V1–V8通过并记为`OFFLINE_CONSISTENT_V3`；`s=100`时拟合`corr=-0.9637`（`|corr|=0.9637 > 0.95`），且拟合`s=99.4 px`超出设计包络，G6如实失败，verdict为`DESIGN_GATE_FAILED_V3`。`s=100`明确记为设计包络外，不放宽`CORR_GATE=0.95`或任何V1–V8阈值。

定向单元测试5项全部通过，主脚本仿真与测试共用同一数据生成路径，复现了`s=100`的不可分离判定。设备复采需用户批准预注册后手动放行；当前只读状态检查未通过（`SLM_Ctrl_ReadDS`返回`SLM_NG=1`），设备未放行，本任务未执行`--device`。

## 2. 设计依据：r1诊断§6.1

依据`report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md`§6.1，按影响顺序采用五项测量设计改动：

1. **扫描范围**：扫描起止点距主落边至少`2·W`（先验`W=250 px`），并使两端各自位于高/低平台、每段平台长度至少`3·W`（要求`start_is_plateau=True`）。设计取`margin = R_prior + 4·s_prior + 3·W_design = 262 + 4×40 + 3×250 = 1172 px`，扫描步长`8 px`，每轴294个采样点。
2. **采样密度**：每`W`采样点数由r1的X 12.8/Y 16.1提高到至少25；仿真中各设计点实测为25.9–29.2点/W。
3. **多窗半宽**：联合拟合使用`h∈{32, 64, 96} px`三个一级窗口半宽，而非单一`h=64 px`；半宽变化改变弦的曲率杠杆，用于分离R与s。V1/V3/V8仍取主窗口`h=64 px`的剖面，与v2口径一致。
4. **零级泄漏扣除**：能量归一化前显式扣除零级泄漏；r1实测X 1.72、Y 0.74仅作设计参考，设备采集须以本次采集中的零级测量为准。
5. **同一条件**：两轴使用相同一阶窗口半宽集合、相同曝光与相同帧数。

上述设计不改动v2预注册、v2脚本、勘误或任何历史报告；v3预注册中的V1–V8逐字摘自v2§4，数值不变。

## 3. 多窗联合拟合方法

沿用v2的物理模型：

`E(x) = A · [圆盘弦积分 ⊗ 高斯模糊(s)](x; cx, R, s) + c0 + c1·(x − x̄)`

- 两轴共享参数`R`、`s`，并共享两轴中心`cx_x`、`cx_y`；每个窗口（轴×半宽）独立拥有幅度`A`、常数背景`a0`与线性背景`a1`。
- 残差按各窗口的信号范围（峰峰值）归一化后串联；与v2联合拟合的口径一致。
- 多起点优化：`s0∈{10, 40, 80} px`、`R0∈{200, 260, 320} px`，共9个起点取最小代价解；搜索界沿用v2的`R∈[50, 700] px`、`s∈[0, 250] px`。
- `se(R)`与`corr(R,s)`由最终雅可比矩阵的标准最小二乘协方差估计`pinv(JᵀJ)·(2·cost/dof)`得到；该口径与早先原型中未乘约化残差方差的口径（se(R)约78–156 px）不同，两种口径均低于300 px门限，本报告统一采用标准协方差口径。
- 各向异性版本（不共享R）仅用于V5诊断，不参与R的采纳。

仿真与测试共用脚本内的统一剖面合成函数`simulate_windows`：默认以硬边圆盘加半平面刀口计算一级窗口能量（物理衍射前向），叠加相机面高斯模糊、固定种子噪声（默认噪声20 counts、种子20261215）与零级泄漏扣除；中心先验`(1050.0, 712.5)`带微小扰动至`(1055.0, 709.5)`。`--fast`仅用解析弦模型替代衍射前向，供快速端到端测试，不用于主仿真结论。

## 4. 测量设计门G1–G6

设计门在V1–V8之前判定，用于检查采集/仿真设计是否足以支撑可辨识性结论。G6及门限已于2026-12-15随预注册冻结（用户批准）。

| 闸门 | 定义 | 实现口径 |
|---|---|---|
| G1 平台覆盖 | 每轴首末采样位于高/低平台，且平台长度至少`3·W` | 两轴均满足`start_is_plateau`与`end_is_plateau`且剖面有效 |
| G2 采样密度 | 每个`W`的采样点数至少25 | `W_25_75 / step >= 25`（两轴） |
| G3 多窗半宽 | 联合拟合至少使用2个共同一级窗口半宽 | 两轴共同半宽数`>= 2`（默认`{32, 64, 96} px`） |
| G4 零级扣除 | 能量归一化前显式扣除零级泄漏 | 标记`zero_leak_subtracted=True`；扣除量来自本次采集，不沿用r1数值作为判定依据 |
| G5 同一条件 | 两轴曝光、帧数一致 | `exposure_us_x == exposure_us_y`且`frame_count_x == frame_count_y`；两轴窗口的一致性由G3共同半宽约束检查 |
| G6 可分离性 | R与s在联合拟合中可分离 | `|corr(R,s)| < CORR_GATE`且`se(R) ≤ 300 px`且`s ∈ [5, 70] px`；其中`CORR_GATE=0.95` |

判定顺序与verdict：

- 先计算联合拟合结果并判定G1–G6。任一设计门失败时，verdict为`DESIGN_GATE_FAILED_V3`，不将V1–V8结果作为采纳依据。
- 设计门全部通过后，调用冻结v2的V1–V8判定：全部通过记为`OFFLINE_CONSISTENT_V3`，任一失败记为`UNCONVERGED_V3`。
- 上述verdict只表示离线一致或不一致，不等于机上确认，也不能直接用于重新冻结调制预检中心。

## 5. 与冻结V1–V8的对应关系

V1–V8逐字沿自v2预注册§4，阈值不变；v3仅增加设计门与多窗拟合口径，不改判据本身：

- **V1 采集有效性**：饱和为0；+1级与零级分离至少150相机px；信号范围至少500 count；信噪比至少20。
- **V2 拟合残差**：联合拟合RMS残差不超过信号范围的5%。
- **V3 单调性**：5%–95%区间最大反转不超过0.10；末端水平不超过0.05；判定前对剖面做`k=3`滑动平均，拟合仍用原始剖面。
- **V4 半径搜索**：R位于搜索界内且不落在边界，拟合收敛，中心位于扫描范围内部至少5 px。
- **V5 可辨识性**：`|corr(R,s)| ≤ 0.95`；超过则R不可辨识。
- **V6 中心与半降点一致**：每轴`|fit cx - x_50| ≤ 15 px`。
- **V7 中心先验一致**：拟合中心到先验中心`(1050.0, 712.5)`的距离不超过80 px。
- **V8 两轴过渡宽度一致**：`|W_x - W_y| / max(W) ≤ 10%`（`W_25_75`定义见v3预注册§5，与v2§3同义）。

各判据的失败对应关系：V1失败即采集无效；V2/V3失败表示剖面与模型不一致；V4/V5失败表示R不可采纳；V6/V7/V8失败表示中心或两轴一致性不可采纳。无论哪项失败，中心采纳条件均要求新的设备采集按本设计通过全部门与V1–V8。

## 6. 仿真验证结果

### 6.1 物理衍射前向模型主仿真

命令：`.venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_20261215.py simulate --s-values 10 30 60 100 --out data/analysis/pupil_knife_v3_sim --noise 20`

植入`R=262 px`、中心`(1055.0, 709.5)`、三半宽联合拟合结果如下：

| 植入s (px) | 拟合R (px) | 拟合s (px) | se(R) (px) | corr(R,s) | G6 | verdict |
|---:|---:|---:|---:|---:|---|---|
| 10 | 254.9 | 9.6 | 0.24 | -0.6709 | 通过 | OFFLINE_CONSISTENT_V3 |
| 30 | 255.3 | 28.5 | 0.29 | -0.7905 | 通过 | OFFLINE_CONSISTENT_V3 |
| 60 | 255.8 | 58.7 | 0.42 | -0.8952 | 通过 | OFFLINE_CONSISTENT_V3 |
| 100 | 255.7 | 99.4 | 0.80 | -0.9637 | 失败 | DESIGN_GATE_FAILED_V3 |

- 四组仿真均通过G1–G5；每轴采样密度为25.9–29.2点/W，两端平台覆盖满足要求。
- `s=10/30/60`满足`|corr|<0.95`、`se(R) ≤ 300 px`与`s∈[5, 70] px`，G6通过，V1–V8全部通过。
- `s=100`时`|corr|=0.9637 > 0.95`，不满足可分离条件；同时拟合`s=99.4 px > 70 px`，超出设计包络。G6如实失败，verdict为`DESIGN_GATE_FAILED_V3`，不进入V1–V8采纳判定。
- 恢复的R系统性偏低约2.4%（255.3–255.8对植入262），属于弦模型与物理衍射前向之间的形状偏差；该偏差远小于se(R)门限的量级讨论范围，且R不作为硬边采纳依据，本次不放宽或调整任何判据。

### 6.2 多半径补充论证

设计阶段原型在`R=200 px`与`R=320 px`（`s=40 px`）下分别得到`corr(R,s)=-0.8774`与`-0.7998`，`se(R)`约0.4/0.3 px，均通过G6。该补充矩阵未纳入脚本默认仿真矩阵，仅用于说明设计门在R先验附近的变化趋势；正式证据以6.1节脚本输出为准。

## 7. 测试证据汇总

测试文件：`tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py`

- `test_multi_window_fit_recovers_R_and_s`：三半宽联合拟合恢复植入参数并满足`|corr|<0.95`、`se(R) < 300 px`，且se(R)远小于r1的11912 px。
- `test_gates_all_pass_with_design`：设计条件下G1–G6全通过并进入V1–V8判定。
- `test_gates_fail_as_expected`：分别验证G4/G5/G3失败分支；`s=100`用例使用与主仿真共用的`simulate_windows`生成，实测`corr_Rs=-0.9637`（`|corr|>CORR_GATE`）、拟合`s=99.4 px`超出包络，G6为False，verdict为`DESIGN_GATE_FAILED_V3`，严格保留原阈值断言。
- `test_cli_simulate_fast_separability`：`--simulate --fast`端到端三植入点均通过设计门与V1–V8。
- `test_sweep_matches_prereg_design`：扫描设计常数`MARGIN=1172.0`、`HALVES=(32, 64, 96)`、`PRIMARY_HALF=64`、每轴294帧与预注册一致。

执行结果：

- `.venv/Scripts/python.exe -m pytest tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py -q`：`5 passed in 287.22s (0:04:47)`，退出码0。
- `.venv/Scripts/python.exe -m py_compile scripts/slm/hwverify_pupil_knife_v3_20261215.py`：退出码0。
- `.venv/Scripts/ruff.exe check scripts/slm/hwverify_pupil_knife_v3_20261215.py`：`All checks passed!`，退出码0。
- 本机pytest退出阶段可能输出`Windows fatal exception: code 0xc0000139`的faulthandler转储，属于既有环境现象；测试结论仅以pytest汇总行与退出码为准。

## 8. 设备复采流程与放行条件

本任务未运行`--device`，未操作设备，未修改r1原始数据。设备复采按以下流程执行：

1. 用户已于2026-12-15批准v3预注册并冻结；冻结后不得修改预注册或阈值。
2. 用户在设备端完成只读状态检查并通过（当前检查结果：控制器可开可关、显示1可解析、`video_mode=0`内存模式正常、身份读取成功；但`SLM_Ctrl_ReadDS`返回`SLM_NG=1`，`overall_status=error`，设备未放行，须先解释并通过状态检查）。
3. 用户手动释放设备采集；脚本在`--device`模式下使用`DeviceLock`与`wait_until_idle`、`require_drive_board_entry`、调制预检（全屏flat与光栅零级峰能量差至少15%），遇异常、饱和或设计条件不满足时立即中止并释放锁，不重试。
4. 新采集写入新目录，不覆盖r1；两轴使用相同窗口半宽集合、相同曝光与帧数，并记录本次零级测量。
5. 用`--offline-run`对新采集目录离线重判：先判G1–G6，门全部通过后再判V1–V8；全部门与判据通过才记为`OFFLINE_CONSISTENT_V3`，只用于调制预检中心冻结，不采纳硬边半径；任一失败记为`DESIGN_GATE_FAILED_V3`或`UNCONVERGED_V3`并上报needs-decision，不放宽阈值。
6. H0否定条件沿用预注册：`|cx - 1320| > 100`且`|cy - 824.5| > 60`时否定H0。

## 9. 复现命令

```powershell
# 物理衍射前向主仿真（约12分钟，四组s值）
.venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_20261215.py simulate --s-values 10 30 60 100 --out data/analysis/pupil_knife_v3_sim --noise 20
# 快速解析弦端到端仿真
.venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_20261215.py simulate --fast --s-values 10 30 60 --out data/analysis/pupil_knife_v3_sim_fast --noise 20
# 定向测试
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py -q
# 报告溯源校验
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

## 10. 已知局限与提交状态

- 主仿真默认矩阵仅植入`R=262 px`；`R=200/320 px`仅为设计原型补充。噪声仅用20 counts单一水平，G6通过不等于真实噪声与真实R范围下一定可辨识。
- 模型假设照明剖面为模糊圆盘；若实际照明为平滑渐变，则R没有物理意义，应另起版本。
- 预注册v3已于2026-12-15经用户批准冻结（`dd92dbca`）；脚本与测试提交`675dbdbc`、报告提交`b4b21639`、预注册草稿提交`23115cbb`。设备未获放行：只读状态检查中`SLM_Ctrl_ReadDS`返回`SLM_NG=1`，需先解释并通过状态检查，且须用户人工放行后才能上机。
