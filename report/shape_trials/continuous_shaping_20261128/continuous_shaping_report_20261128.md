# 持续整形（矩形过渡）功能实施报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/continuous_shaping_run_20261128.py`](../../../scripts/slm/continuous_shaping_run_20261128.py)
> **运行环境**: 离线实施与自检 + 2026-11-28 10:12 UTC 与 2026-11-30 01:01 UTC 两次实验采集（SLM #1 + 大恒 cam 0，各只开一次设备，均已释放）；可达性核查为离线探针，不占设备
> **说明**: 持续整形（矩形过渡）功能实施与两轮实测报告：页 4 交互入口 + ContinuousShapingSession 核心 + SessionHardwareBench；离线自测（核心 43 + 页面 17 + 外壳 16）与 ruff 全绿。实验系统运行入口 scripts/slm/continuous_shaping_run_20261128.py （plan-only / self-check / check-model / execute）。首轮实测会话 data/debug/continuous_shaping_20261128/session_20261128_101201（9 轮未达标，state=stopped）；复测会话 session_20261130_010137（路径点 0 共 9 轮后 abort）。两轮的探针与判读脚本分别归档在各会话 analysis/ 下（复测含交付几何判别与可达性探针）。
<!-- provenance:end -->

**日期**：2026-11-28（初版）／2026-11-30（复测与根因订正）
**本周重点方向**：动态整形
**状态**：两轮实验已执行、设备均已释放。首轮九轮未达标；复测九轮后 abort，但**定位并修掉了真正的根因**——640×640 命令相位被驱动以 1:1 居中补零进 1200×1920 面板，冻结前向却按「铺满面板、3 px/样本」解释，模型因此对命令相位过敏约 3–4 倍。按真实交付几何重建后，`phase_gain = 1.0` 即可把 9 个实测帧复现到 corr 0.966–0.974，旧的「相位增益解释」撤回。过线仍待第三次上机（§8 第 6 条，**须另行授权**）。

## 摘要

在 Beam Quality 桌面控制台新增第 4 页「持续整形 · 矩形过渡」：输入初始矩形与最终矩形
（边长、面积、位置均可不同），系统沿路径点逐段闭环整形，每一次实际下发到 SLM 的相位
都对应一次 CCD 采集与落盘记录，到达最终矩形后进入保持阶段持续闭环，直到手动停止。
需求经三轮逐项确认（Q1–Q20 全部接受，每步停留默认 200 ms），接口契约见
`docs/dev/continuous_shaping_contract_20261128.md`。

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
（`max|Δ| ≤ 1.1e-3 rad`、sha256 全不同），去重已从逐字节改容差判等
（`duplicate_candidate_tolerance_rad = 0.01`）。可达性核查给出硬结论：12×12 px 在预算内
第 3 轮可达（0.9029），14×11 与 16×10 的模型自洽上限是 0.86–0.89，**默认终点几何在当前
光路上不可达**。详见 §4.5。

## 1. 当前现状与最优路线

### 1.1 现状

- 页 3「实测闭环动态整形」（`closed_loop_shaping.py`）目标在开跑时冻结，只支持单一固定
  目标，无法从矩形 A 过渡到矩形 B。
- 开环过渡引擎（`dynamic_shaping.py` + `sync_ccd_monitor.py`）能逐帧下发并同步采集 CCD，
  但不按实测修正中间光斑。
- `target_field` 已能在 CCD 像素坐标生成矩形目标，但没有轨迹序列。
- 历史三次采集（`short_chain_1`、官方补采、第二次重试）**均未记录 SLM 温度与状态**，
  采样不一致是否由状态不一致造成，既不能证实也不能排除。

### 1.2 最优路线

新增第 4 页与独立核心模块，复用页 3 的 `ClosedLoopRunner` / `HardwareBench`，
页 3 源码逐位不动；核心只新增「目标轨迹 + 会话级设备持有 + 逐路径点验收 + 保持阶段」
一层。先离线 Mock Bench 自测，再提交硬件实验清单，实测需用户另行授权。

## 2. 需求与判据（已确认）

| 项 | 约定 |
|---|---|
| 目标定义 | `centre_x / centre_y / half_width / half_height`，CCD 像素，与 `analysis_grid` 同坐标系 |
| 路径点 | 中心/半宽/半高线性插值；默认最大单步几何变化 ≤ 4 CCD px，步数可覆盖、可增删 |
| 推进判据 | `relative_l2 ≤ 0.5` 且 `correlation ≥ 0.90` 且 `cv_field ≥ 0.05` 且帧门禁通过；阈值冻结进 config |
| 未达标 | 每步最大 8 轮跑满后暂停询问：重试 / 跳过 / 中止，不自动跳过 |
| 相位 | 逐路径点 warm start（上一步 `best_phase`），默认 `max_step_rad = 2.0`（首轮复盘由 0.35 上提） |
| 算法增强 | 目标边缘软化、目标幅值归一、轨迹内限步，默认开启且可单独关闭并记录 |
| 每步停留 | 默认 200 ms；不短于像素翻转估时，触发下限时写日志 |
| 保持阶段 | 默认每 1.0 s 采集记录；`relative_l2` 相对最佳值恶化 ≥ 0.05 才触发纠正（≤3 轮） |
| 候选策略 | 新页默认 `auto`，可切人工确认；页 3 默认 `confirm` 不变 |
| SLM 状态/温度 | 采样前、每路径点、每次保持采样记录；相邻读数变化 > 2 °C 或读取异常即中止；不设绝对上限 |
| 激光 | 脚本不控制激光出光状态与功率 |
| 落盘 | `data/debug/continuous_shaping_<日期>/session_<时间戳>/`：config、records.jsonl、slm_state.jsonl、frames/、phases/、summary.json |

## 3. 实现结构

- 核心：`src/ao_shaping/gui/slm/continuous_shaping.py`（纯 NumPy，不依赖 Qt 与驱动）
- 硬件实验系统：`src/ao_shaping/gui/slm/continuous_shaping_bench.py`（复用 `HardwareBench`，
  增加 `read_slm_state()`）
- 页面：`src/ao_shaping/gui/slm/continuous_shaping_page.py`
- 注册：`src/ao_shaping/gui/ccd/beam_quality/shell.py` 第 4 页
- 运行入口：`scripts/slm/continuous_shaping_run_20261128.py`（plan-only / `--self-check` /
  `--check-model` / `--execute`；与页面同一套核心，不另写整形逻辑）
- 测试：`tests/ao_shaping/gui/slm/test_continuous_shaping.py`、
  `tests/ao_shaping/gui/slm/test_continuous_shaping_page.py`

### 3.1 物理预测模型接线（本轮补齐）

页面与脚本都必须提供冻结物理预测模型，否则 `ClosedLoopRunner` 在
`forward is None and adapter is None` 时以 `FAULT`「没有可用的物理预测模型，无法生成候选」
结束——离线 Mock 测试覆盖不到这条分支，因此本轮补上：

| 项 | 处理 |
|---|---|
| 检查点输入 | 页 4 新增「冻结检查点」输入框（`QLineEdit` + 「浏览…」），填 `frozen_parameters.json` 或其目录 |
| 启动前校验 | 只读 JSON：未填/不存在/不可解析/缺 `ramp_matrix`/缺 `grid_size` → 中文提示并阻止启动，此时**未占用任何设备** |
| 控制网格 | `start_phase` 按检查点 `grid_size` 构造（本次 `640×640`），界面 spin 值仅记录为 `grid_size_cli` |
| 模型构造 | `load_frozen_parameters()` + `FrozenDefocusForward(params, xy, device=None)`，**只在 worker 线程**构造（会拉起 torch） |
| 脚本侧 | `--check-model` 用真实检查点跑一次 `refine_phase`，在占设备之前暴露「检查点/span/网格不一致」 |

## 4. 验证结果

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
  `captures == frames == len(frames/)`：**每次下发都有相位文件、每次采集都有原始帧文件**，
  这正是「不允许有下发没记录」的机器判据。
- `no_driver_imported` 断言 `ao_shaping.drivers.slm.santec` 与 `ao_shaping.drivers.ccd.common`
  不在 `sys.modules`：离线自检确实没有拉起驱动。
- 报告溯源：`scripts/_common/provenance.py::REPORTS` 已登记本报告，`report/README.md` 已插入
  对应索引行（与生成结果逐字节一致）。`test_report_provenance.py` 中其余失败用例全部指向其它
  并行车道留下的缺文件报告与未登记条目（如 `shape_trials/experiment_summary_20261123.md`、
  `turbulence_shaping/matrix_20261121_m3/*`），没有一项指向本报告；本报告自身的
  `test_every_report_carries_a_provenance_block` 用例已通过。


### 4.2 实验采集（2026-11-28 10:12:01–10:12:28 UTC，SLM #1 + 大恒 cam 0）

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

从帧与相位文件直接算出的读数：

| 量 | 数值 |
|---|---|
| 5×5 分析窗口能量占全帧 | 0.103%–0.143%（9 帧；分母被 1-count 偏置台占据 98%，见 §4.3 第 2 条，此比例不可当光效读） |
| 窗口内 CV（实测形状） | 0.189–0.267 |
| 目标二值掩膜 CV | 1.3333（= 4/3；rect 半宽 2 px 在 5×5 网格上覆盖 9/25 像素） |
| 下发总次数 / 其中有帧 | 16 / 9 |
| 互异非零相位个数 | 2（`rms` 0.2506 与 0.4802，`max |φ| = 0.686 rad`） |
| SLM 温度读数 | 2 次，均为 `[47.8, 60.3] °C`，`status=ok`，无 > 2 °C 跳变 |

### 4.3 逐层判读（八条，每条都有数值支撑；第 4、5、7 条已在 §4.4 订正）

1. **几何对齐没问题，但曝光只用到 8-bit 低幅值区**。全局峰值 115 位于
   `(x=1228, y=1104)`，与目标中心 `(1228, 1107)` 相差 3 px；窗口内 5×5 读数平滑
   （40–115），是单个高斯光斑，没有双峰或错位。
2. **`window_fraction` 的 0.10%–0.14% 是偏置台造成的假读数，不能作为「光斑能量不足」的证据**。
   帧里 30.16% 的像素恰好等于 1 count（共 1 519 490 个，合计 1.52×10⁶），
   占全帧和 1.555×10⁶ 的 98%；真正的光斑只贡献 ±50 px 框内的 4.5×10⁴ counts。
   分母被偏置台占据，任何「窗口占全帧比例」都要先减偏置再算。
3. **同一相位的重复测量给出了噪声地板**。第 2–8 轮下发的
   `phases/00003, 00005, 00007, 00009, 00011, 00013, 00015` 逐字节相同（7 次同一相位），
   对应实测 `correlation` 0.3839–0.5285（跨度 0.145）、`measured_score` 1.2101–1.3692
   （跨度 0.159）。因此第 1 轮 1.1503 → 1.3238 的变化**落在同相位重复的噪声带内**，
   不能据此判定「模型方向与光路相反」。单轮 `correlation` 分辨率约 ±0.07。
4. **候选生成是确定性重复，8 轮里 7 轮在做同一实验**。`refine_phase` 的入参
   `(applied_phase, iterations, lr, max_step_rad, phase_rms_cap)` 每轮全相同，被拒后
   `applied_phase` 又回滚到同一 best，冻结 `forward` 下必然产出同一候选：
   `predicted_score` 从第 2 轮起恒为 840.2069091796875，7 次采集没有获得任何新信息。
   （已修：`candidate_digest` + 被拒候选去重，§5.1 第 10 条。）
5. **优化目标是尺度主导的，模型侧分数不能当形状改善的证据**。`refine_phase` 的损失是
   `(1 - corr) + ‖p − t‖ / ‖t‖`，其中 `p` 是模型给出的 counts、`t` 是 0/1 掩膜。
   本轮 `predicted_score` 840 意味着 `rel_l2 ≈ 840`、`corr` 项只占约 0.1%。
   「改善」866.16 → 840.21（−3.0%）几乎全是全局幅值缩放，与接受判据使用的
   **归一化** `relative_l2` 不是同一个量。
   （已修：损失改为验收尺度并两侧减偏置，§5.1 第 6、7 条。）
6. **相位幅度与目标不匹配**。16 次下发里只有 2 个互异非零相位，
   rms 0.2506 / 0.4802 rad（`max |φ| = 0.686 rad` ≈ 0.11 波 @1064 nm）。窗口读数从
   `(77, 92, 100, …)` 变到 `(89, 106, 109, …)` —— 有响应，但只是轻微离焦/展宽；
   要让 9 个像素等亮且四角归零，0.1 波级调制远远不够。
7. **模型预测里绝大部分是偏置，不是光**。零相位预测在窗口内是 `1382–1707`
   的近平场（CV 0.072）。拆开看：`background + bias_counts / exposure`
   `= 138.85 + 1231.09 = 1369.94` **counts/ms（速率）**，折到 0.05 ms 曝光是
   68.50 counts；实测窗口信号均值 70.7 counts、峰值 393 counts —— 偏置与信号均值
   同量级（0.97 倍），只有峰值的三成。模型 CV 0.072 是这个偏置平台压出来的。
   > 订正（2026-11-28 复盘）：本节初稿写「偏置是信号均值的 19 倍、峰值的 3.5 倍」，
   > 是把 counts/ms 速率与帧 counts 直接相除的**单位伪影**（漏除 0.05 ms 曝光），
   > 已撤回，见 §4.4 第 0 条。偏置仍需在两侧各自减去，但它是可处理的常数，不是
   > 不可达的硬墙。
8. **接受判据没有按契约校准，且边缘软化默认是关的**。`AcceptancePolicy` 的
   `min_correlation = 0.90` / `max_relative_l2 = 0.5` 是开跑前写死的常数，契约要求的
   「阈值首轮干跑校准后冻结」实际未执行；`soften_edge_px = 0.0`（`--soften-edge`
   默认 0）与 §2「目标边缘软化默认开启且可单独关闭」不一致，本场目标因此是 9 个像元的
   **硬边缘**二值掩膜。

**结论**：本轮未达标**不能归因于光路或采集链**（帧门禁 9/9 通过、几何对齐 3 px、
SLM 温度与状态正常、设备锁释放正常）。当场判读归到四层（判据未校准、损失被幅值差
主导、候选确定性重复、曝光偏低），**其中两层在复盘中被证伪或降级**：损失「被幅值差
主导」是单位伪影（§4.4 第 0 条），候选重复已在代码里堵掉。复盘后确认的根因是
**四项独立缺陷**，全部可离线定位、可离线验证：① 实测帧减了速率单位的偏置（
`ValueError`/FAULT）；② 模型-相机存在 `(dy, dx) = (6.6, −2.0)` px 的配准偏移，
零位移比较下配准误差吃掉大部分相关性；③ `span 4`／步长 2 的 5×5 网格让 8×8 px
目标只占约 2×2 个采样点；④ `max_step_rad = 0.35` 的信任域把优化器锁在零点附近。
逐条证据见 §4.4。

### 4.4 复盘：首轮判读的撤回与逐项重判（离线，不占设备）

探针与判读脚本归档在
`data/debug/continuous_shaping_20261128/session_20261128_101201/analysis/`，全部带同名
`.log`。首轮的 `probe_reachability.py` 及其读数仍然有效（它复现了实验第 1 轮的候选：
`rms_rad = 0.2506`、`predicted_score = 866.16`），但**它的判读口径是错的**，下面逐条订正。

| 探针 | 关键读数 |
|---|---|
| `probe_bias_units.py` | 实测帧减速率偏置会把帧裁掉 16–48%（须用帧单位本底） |
| `probe_psf_and_budget.py` | 1 px 网格真实 PSF：`FWHM_x = 15.34` / `FWHM_y = 10.76 px` |
| `probe_target_size.py` | 旧生产设置（`max_step_rad = 0.35`）全不达标；span 4/2 px 网格报 `FWHM = 4.174 px, censored = 1`（欠采样，非真 FWHM） |
| `probe_min_target.py` | WIDE（`2π`、`cap=None`、300 it）下 half 2–12 px 全达 `corr ≥ 0.958`、`rel_l2 ≤ 0.394` |
| `probe_budget_sweep.py` | `max_step_rad` 0.35 → corr 0.53、0.6 → 0.69/0.72、1.0 → 0.83/0.89、**2.0 → 0.90/0.93**；`phase_rms_cap` 1.2/2.0/None 逐位相同；60 与 150 it 差异小 |
| `probe_registration.py` | 实测质心 `(1226.2–1226.8, 1103.7–1106.6)`，模型质心 `(1229.7–1230.2, 1097.5–1100.1)`，`delta(pred−meas) ≈ (+3.6, −6.4) px` |
| `probe_registration_fit_fine.py` | 1 px 网格 span 12 上拟合 `registration_shift_ccd_px = (dy, dx) = (6.6, −2.0)`，平均 corr **0.3469 → 0.9233** |
| `probe_registered_ceiling.py` | 注册检查点 + `max_step_rad 2.0`：1 px PSF `FWHM_x 15.533 / FWHM_y 9.858 / censored 0`；half 6/span 12 → corr 0.9379 |
| `probe_waypoints_registered.py` | 新默认路径点模型侧可达性（单次 60 it，warm start） |
| `probe_midpoint_rounds.py` | 同一路径点按闭环预算（每轮 60 it、最多 8 轮）重复优化 |

#### 第 0 条（撤回）：单位伪影——不存在「19 倍偏置平台」与「`rel_l2` 被钉在 0.8」

`FrozenDefocusForward.predict()` 输出 **counts/ms**，而实测帧是 **counts**。
`background + bias_counts / exposure = 138.85 + 61.55 / 0.05 = 1369.94 counts/ms`，
折到 0.05 ms 曝光是 **68.50 counts**；实测窗口信号均值 70.7 counts，比值 **0.97**。
初稿把 1369.94 当成帧 counts 与 70.7 相除得到「19 倍」，是漏除曝光的单位伪影。

同一伪影造成第二个错误结论：模型侧**不扣**该偏置时，归一化 `rel_l2` 的下限是常数场
的 `0.8000`，于是「`rel_l2 ≤ 0.50` 数学上不可达」。扣掉模型侧偏置后，
`analysis/validate_acceptance_scale.py` 的数值验证给出 `predicted_score` 落在
1.6979–1.9388 的验收尺度（0–2）上，且「score 下降 ⇒ corr 上升且 rel_l2 下降」
在 it = 5→300 全程成立 —— 旧读数里「loss 单调下降而 corr 单调恶化」的反向关系
随之消失。**判据不需要放宽，缺的是两侧各自减偏置并统一到同一量纲。**

#### 第 1 条：模型-相机配准偏移 `(dy, dx) = (6.6, −2.0)` px

零位移比较时模型-实测 `corr` 只有 0.35–0.77（9 帧），最佳位移约 `(−1, +4)` px；
在 1 px 网格、span 12 上细拟合得 `(6.6, −2.0)` px，对齐后平均 `corr` 0.347 → **0.923**。
偏移写进派生检查点
`data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128/frozen_parameters.json`
的 `registration_shift_ccd_px`（`provenance` 记录来源），**不新开命令行旋钮**：
模型与相机逐像素比较的口径靠换检查点保证。首轮分析中心 `(1228, 1107)` 与实测光斑
质心 `(1226.5, 1104.8)` 另差约 2 px，新默认中心取 `(1226, 1105)`。

#### 第 2 条：网格分辨率——`span 4` / 步长 2 的 5×5 网格装不下要判的形状

首轮 `xy = analysis_grid((1228, 1107), 4)` 是 5×5、步长 2 px 的网格，8×8 px 目标只占
约 2×2 个采样点。`cv_measured = 1.3333` 不是光路读数，而是二值掩膜的几何常数
（`sqrt(p(1-p))/p`，`p = 9/25`）—— 与 §4.4 旧 C 条同源的标签问题，现已改名为
`cv_field`（全网格归一化场 CV）与 `cv_target`（目标）。`cv_field` 与 `span` 强相关：
span 12 上真实整形场 `cv_field ≈ 1.31–1.56`，因此 `min_cv_field = 0.05` 只挡真平场。
新默认 `span 12`（步长 2 px）由第 1 条同一组拟合支撑——该拟合在 span 12 上既给出
0.92 的一致性，也说明窗口可以扩到 ±12 px。

#### 第 3 条：信任域 `max_step_rad = 0.35` 把优化器锁在零点附近

`phase_rms_cap` 在 1.2/2.0/None 下逐位相同（不生效），`max_step_rad` 才是唯一有效旋钮：
0.35 → corr 0.53、0.6 → 0.69/0.72、1.0 → 0.83/0.89、**2.0 → 0.90/0.93（过线）**。
迭代数 60 与 150 差异很小，`tanh` 信赖域把总偏移限在球内，加迭代只在这个球里重排。
默认值已改为 `2.0`，`phase_rms_cap` 保持 1.2、`step_iterations` 保持 60。

#### 第 4 条：目标尺寸与 PSF 的告警门

1 px 探针网格上的零相位 PSF 是 `FWHM_x = 15.533` / `FWHM_y = 9.858 px`
（首轮 span 4 小窗口上的 `FWHM = 4.174 px` 是半高交点落在窗外导致的**截断**读数，
不是真 PSF）。`MIN_EDGE_TO_PSF_RATIO = 0.5` ⇒ 目标最小边长下限 4.93 px，所以首轮
8×8 px 目标本应在预检阶段被拒。该门是**告警门**：模型侧放宽信任域后能让 corr 到 0.90，
但那个解不迁移到实验系统，因此门限保持 0.5、实验建议 ≥1.0。预检改为在 1 px 步长、
以检查点 `origin_xy` 为中心的探针网格上量 PSF；探针构不出时回退分析网格并记日志。

#### 第 5 条：新默认路径点的模型侧可达性

新默认几何：中心 `(1226, 1105)`、`span 12`、起始 12×12 px（half 6×6）、
最终 16×10 px（half 8×5）、`max_step_rad = 2.0`、60 it、注册检查点。判据
`corr ≥ 0.90 且 rel_l2 ≤ 0.50 且 cv_field ≥ 0.05`，与闭环验收同式。

| 路径点 | 轮次 | correlation | relative_l2 | cv_field | 结论 |
|---|---|---|---|---|---|
| 0：half 6 × 6（12×12 px） | 1 | +0.924 | 0.370 | 1.219 | 通过 |
| 1：half 7 × 5.5（14×11 px，自动中点） | 1 / 2 / 3 | +0.885 / +0.897 / **+0.920** | 0.426 / 0.404 / 0.386 | 1.521 / 1.561 / 1.438 | 第 3 轮通过 |
| 2：half 8 × 5（16×10 px） | 1 / 2 | +0.900⁻ / **+0.909** | 0.405 / 0.369 | 1.254 / 1.397 | 第 2 轮通过 |

（`+0.900⁻` 表示四舍五入到 0.900 但真值略低于门限，故判 fail。）

闭环每路径点有 8 轮预算，三个点分别在 1 / 3 / 2 轮内过线，**预算有 2.7 倍余量**。
另测得替代中点 half 7×6 单轮即通过（corr 0.901、rel_l2 0.394），half 7×5 与
half 6.5×5.5 均需 4 轮 —— 说明 0.35 → 2.0 的放宽让「略偏离正方形」的形状需要多轮，
但仍稳落在 8 轮内。**模型可达性成立，不代表实测可达**：这些数只是说明「若口径正确，
优化器找得到解」，实测能否迁移仍由注册偏移与帧本底口径决定（第 1、第 0 条）。

### 4.5 复测（2026-11-30 01:01 UTC）与根因订正：下发几何

复测用复盘后的默认参数执行（起始 12×12 → 最终 16×10 px、`span 12`、中心 `(1226, 1105)`、
`--max-step-rad 2.0`、曝光 `0.05 ms`、检查点 `promoted_0016_reg20261128`）。路径点 0 跑到
第 9 轮由用户 abort，`state=stopped`，设备正常释放。本轮的价值不在过线，而在**把
「模型为什么骗过闭环」证到根因**：结论是**下发几何**，不是相位增益。

#### 4.5.1 运行事实

| 项 | 读数 |
|---|---|
| 会话 | `data/debug/continuous_shaping_20261128/session_20261130_010137` |
| 时间 / 耗时 | 01:01:37–01:02:04 UTC / 27.86 s |
| 结果 | 路径点 0（12×12）9 轮后 abort，`state=stopped`，`released=true`、`bench_closed=true` |
| 下发 / 帧 | 15 次相位下发、9 张帧；差值是 6 次「拒绝后回写 best」的恢复下发（§4.5.7） |
| 门禁 | 9 帧全通过：峰值 87/255、饱和 0 px、曝光回读 `0.05 ms`、`sat_pct = 0.000%` |
| SLM 状态 | `slm_state.jsonl` 两条读数 `[47.8, 60.3] °C`、`status=ok`，无 > 2 °C 跳变 |
| 设备 | SLM #1 + 大恒 cam 0 只开关一次；激光未控制（停止保留最后相位） |

#### 4.5.2 逐轮读数

| 轮 | 决策 | 模型 `predicted_score` | 实测 `correlation` | 实测 `relative_l2` | 实测 `score` |
|---|---|---|---|---|---|
| 0 | baseline | — | 0.2133 | 0.8732 | 1.6599 |
| 1 | auto | 0.4460 | 0.2374 | 0.8629 | 1.6254 |
| 2 | auto | 0.3292 | 0.3045 | 0.8311 | 1.5266 |
| 3 | reject | 0.2849 | 0.2392 | 0.8591 | 1.6199 |
| 4 | reject | 0.2849 | 0.2323 | 0.8639 | 1.6317 |
| 5 | reject | 0.2849 | 0.2323 | 0.8623 | 1.6300 |
| 6 | reject | 0.2849 | 0.2985 | 0.8333 | 1.5343 |
| 7 | reject | 0.2849 | 0.2903 | 0.8372 | 1.5463 |
| 8 | reject | 0.2849 | 0.2825 | 0.8394 | 1.5567 |

判据是 `correlation ≥ 0.90` 且 `relative_l2 ≤ 0.50`（`score = 1 − corr + rel_l2 ≤ 0.60`）。
两列读数的差就是根因证据：从第 3 轮起模型稳定在 **0.2849**（自认为差一点就过），实测一直
停在 **1.53–1.63**，偏差 **1.25–1.35**——超过一个完整判决门限（0.60）。闭环实际上是在一个
**虚构的场**上做优化：模型认为最优的候选（第 6 轮 0.2849）与实测最好的第 2 轮（1.5266）
是同一水平，而所有候选换算到实测后**从未进入 corr 0.90 区**（最高 0.3045）。

#### 4.5.3 根因：640×640 命令相位 1:1 居中补零，不是铺满面板

事实链（全部可离线复算，不占设备）：

1. 冻结前向 `defocus_forward_core.panel_grid` 按 `PANEL_PITCH_PX / grid_size = 1920 / 640 = 3`
   像素/样本铺满 1920 px 面板。
2. 下发路径 `create_phase_from_array` → `WavefrontCorrection.resize_to_panel` 对 640×640
   输入做**居中补零**（不插值）：x 偏移 `(1920 − 640) // 2 = 640`、y 偏移
   `(1200 − 640) // 2 = 280`；模型样本 `(i, j)` 实际对应面板 `(3i − 280, 3j − 640)`，越界为 0。
3. 于是真实到达光束的相位在面板上的**空间频率只有模型假设的 1/3，且只覆盖中央 640 px**
   （照明上限 1200 px 的一半）。相位梯度（rad/px）被放大约 3 倍，模型因此对命令相位
   「过敏」；零相位不受影响，所以零相位帧一直对得很好（生产网格 corr 0.9651）。
4. `center_padded_control_grid()` 复算的交付几何与驱动逐位一致（`np.array_equal`，
   非零元素 45369）。

判别实验的四组读数（同一检查点、同一 9 组 phase/frame、只改解释方式与增益；两场采集各自
重新拟合 `registration_scale` / `shift` 后报模型-实测 mean corr）：

| 组 | 解释 | `session_20261128` | `session_20261130` |
|---|---|---|---|
| A | 历史几何（铺满面板）· `gain = 1.0` | 0.8400 | **−0.3222** |
| B | 交付几何（1:1 居中）· `gain = 1.0` | 0.9347 | **0.9738** |
| C | 历史几何 · `gain = 0.25` | 0.9350 | 0.9803 |
| D | 交付几何 · `gain = 0.25` | 0.9474 | 0.9825 |

B 与 C 的对照说明：**只看模型-实测相关度，几何与增益是退化的**——压 4 倍增益也能把 corr
抬回 0.93–0.98。选几何不是因为它拟合得更好，而是因为它是**已知事实**：`resize_to_panel`
的 1:1 居中补零在代码里可读、在数据上可逐位复算；4 倍增益是纯拟合参数，没有对应的物理
环节。B 与 D 差 0.009，落在同一条退化族内（`gain` / `scale` / `sigma` 三者强退化，只能
表述为「等效标定、非唯一分解」），不足以支撑「还需要 0.25 的增益」。故检查点取
`phase_gain = 1.0`，残差留给可解释的 `registration_scale`（1.37；历史几何下拟合到
1.10–1.16）。旧结论「模型对命令相位响应过强约 4×」**保留为现象描述、撤回为机理描述**。

生产网格复核（`probe_delivery_checkpoint_20261130.py`；检查点
`promoted_0016_delivery20261130`：`layout=center_padded`、`gain=1.0`、`scale=1.37`、
`shift=(9.35, −1.81)`）：

| 网格 | 帧数 | mean corr | worst corr | 零相位帧 corr |
|---|---|---|---|---|
| 1 px（span 12） | 9 | 0.9671 | 0.9494 | 0.9651 |
| 2 px（span 12，生产分析网格 13×13） | 9 | 0.9662 | 0.9509 | 0.9651 |

两种步长读数一致，说明修正不是靠网格分辨率凑出来的。

#### 4.5.4 修正后的模型还差多少：验收判读对账

前向保真度（模型场 ↔ 实测帧）0.966 只说明「模型能画出这张图」；闭环依赖的是另一件事：
**模型给的「预测场 vs 目标」判读能否替代实测判读**。对同一批 9 个真实 (phase, frame)、
同一目标（12×12）、同一 `compare_to_target` 口径两侧各算一遍
（`probe_model_acceptance_check_20261130.py`）：

| 帧 | 相位 rms | 模型 corr | 模型 score | 实测 corr | 实测 score |
|---|---|---|---|---|---|
| 0（零相位） | 0.000 | +0.3068 | 1.523 | +0.2133 | 1.660 |
| 1 | 0.456 | +0.3333 | 1.487 | +0.2374 | 1.625 |
| 2（第 2 轮 best） | 0.779 | +0.2671 | 1.593 | +0.3045 | 1.527 |
| 3–8（被拒候选） | 0.985 | +0.1793 | 1.724 | +0.2323…0.2985 | 1.534…1.632 |

三件事：

1. **绝对水平对上了**：旧模型给 0.2849–0.4460、实测 1.53–1.66（差 1.19–1.35）；修正后
   模型给 1.487–1.724，差 ≤ 0.20，多数帧 ≤ 0.14。
2. **排序仍不可靠**：模型认为 rms 0.456 的第 1 帧最好（1.487），实测最好的是第 2 帧
   （1.527）。闭环本来就用**实测**判接受，所以这不动摇验收正确性，只影响候选质量与
   轮次预算。
3. 帧 3–8 的相位在实测上几乎不改变形状（corr 0.23–0.30，与零相位同量级），那 6 轮拒绝是
   正确判决；烧掉的是**轮次**，不是判据（§4.5.6）。

一条独立的结构性旁证：按交付几何 `--check-model` 的零相位 PSF 为 `fwhm_px = 15.174`
（x `20.794`），而实测零相位帧在 `(1229, 1111)` 处 `FWHM_x = 16.86`、`FWHM_y = 13.69` px
（线性插值半高全宽）。模型偏宽 11–23%，是同一条残差链上的量（`sigma_ccd_px = 0`），
不影响 corr 0.966 的结论。

#### 4.5.5 可达性：目标尺寸是硬上限，不是调参能救的

修正前向下重扫目标尺寸（`probe_target_reachability_sweep_20261130.py`；`half_width = 8`
固定、`phase_rms_cap = 1.2`、每点 2×60 it）：

| 目标 | 最小边长 | 边长 / FWHM | 模型 corr | 模型 score | max\|φ\| |
|---|---|---|---|---|---|
| 16×12 | 12 | 0.79 | **0.9072** | 0.5248 | 2.25 |
| 16×11 | 11 | 0.73 | 0.8720 | 0.5810 | 2.22 |
| 16×10 | 10 | 0.66 | 0.8831 | 0.5063 | 2.17 |

按生产预算（逐路径点 warm start、4 轮 × 60 it）跑冻结轨迹
（`probe_waypoint_chain_delivery_20261130.py`）：

| 路径点 | 尺寸 | 结果 | 最好 corr / rel_l2 | max\|φ\| | 超 π 像素 |
|---|---|---|---|---|---|
| 0 | 12×12 | 第 3 轮 PASS | 0.9029 / 0.4757 | 3.24 | 145 |
| 1 | 14×11 | 4 轮未过（停滞） | 0.8568 / 0.5524 | 5.93 | 5876 |
| 2 | 16×10 | 4 轮未过（停滞） | 0.8880 / 0.4806 | 6.07 | 6735 |

结论：**只有 12×12（最小边长 ≈ 0.79 × FWHM）在预算内可达**；14×11 与 16×10 在 13×13
分析窗口里已低于 PSF 可分辨区（`edge / FWHM = 0.73 / 0.66`，实验建议 ≥ 1.0），模型自洽
上限就是 0.86–0.89；`phase_rms_cap` 取 1.2 / 1.5 / 2.0 / None 结果逐位相同（未被触发），
继续加迭代也只在 0.888 平台上前进 0.0001。这三行是**模型自洽值、不是实测**，但方向明确：
先前默认几何的终点（16×10 px）在当前光路上不可达。

关于 `max|φ| > π` 与数千超 π 像素：下发链最终走 10-bit 灰度回绕
（`phase_gray / 1023 × 2π`、`np.mod(..., 1024)`），超 2π 的相位在光学上等价、不会被裁剪；
列出来只是想说明——优化器已经在用回绕条纹硬换形状，物理上不再是「微调」。

#### 4.5.6 被拒候选去重：逐字节判等漏掉 6 轮

同一会话 6 个被拒候选（rms 0.9848、max 3.0844）**sha256 全不相同**，两两
`max|Δ| = 1e-5 … 1.1e-3 rad`：

| 相邻对 | 候选 0→1 | 1→2 | 2→3 | 3→4 | 4→5 |
|---|---|---|---|---|---|
| `max\|Δ\|`（rad） | 9.51e-4 | 1.03e-3 | 9.58e-4 | 3.38e-4 | 1.08e-3 |

即 `refine_phase` 从同一 `best` 出发产出的是**同一候选的数值抖动副本**，`candidate_digest`
的逐字节判等全部漏判，6 轮设备时间被静默烧掉（对应 §4.5.2 的第 3–8 轮）。改造：去重改为
**容差判等**——`ClosedLoopConfig.duplicate_candidate_tolerance_rad = 0.01`（逐像素
`max|Δ|`，实测抖动上限的 9 倍裕度）、`rejected_candidate_phases` 保存被拒相位副本、
`matching_rejected_candidate()` 判等；命中时 `duplicate_candidate` 事件带
`matched_phase_sha256` / `max_abs_delta_rad` / `tolerance_rad`，STOPPED 文案带上 `max|Δ|`。
`tolerance_rad = 0` 逐位退化为旧行为（对照用例保留）。跨 rms 类别的两两最大差是 1.197 rad，
0.01 rad 容差不会把「真的不同」吞掉。

#### 4.5.7 本轮仍未解决的问题

1. **恢复下发没有帧**：6 次「拒绝后回写 best」构成下发但不采集（相位与已测 best 逐字节
   相同，sha256 一致），所以 `phase_pushes == captures` 这条自检在真实会话里是 15 vs 9。
   恢复写应单独记 `restore` 事件，或补一次帧，否则「每次下发都有帧」这条口径会失真。
2. **目标几何低于 PSF**：默认终点 16×10 px 在修正后的模型上是 sub-PSF（§4.5.5）。
   `MIN_EDGE_TO_PSF_RATIO = 0.5` 只挡 5 px 以下，12 px 会照常放行；计划阶段应当把
   「模型可达性上限 < 判据」也写进拒绝理由，而不只是「分辨率告警」。
3. **模型验收判读仍有 ≤ 0.20 的绝对偏差与排序反转**（§4.5.4），只能由实测裁决。

## 5. 改进说明

### 5.1 对算法的改进

1. **步长口径改成逐参数、并在 `TrajectoryPlan.between` 里写死**：步数
   `= ceil(max(|Δcentre_x|, |Δcentre_y|, |Δhalf_width|, |Δhalf_height|) / max_step_px)`。
   改前的直觉做法是「中心位移 / 步长」，那种口径在「中心不动、长宽同时变」时一步跳完；
   现在四个几何参数各自单步不超过 `max_step_px`，角点位移上界 `2 × max_step_px`
   （中心 + 一条半边长）。本次默认 `max_step_px=1.0`，起始 6.0×6.0 → 最终 8.0×5.0 得 3 个
   路径点（中点 7.0×5.5 由 `TrajectoryPlan.between` 平均得来）。
2. **候选相位以当前相位 warm start，而不是零相位**：每个路径点以
   `initial_phase = 上一步 best_phase` 调 `refine_phase`（`iterations=60`、`lr=0.02`、
   `max_step_rad=2.0` 的 `tanh` 信赖域、`phase_rms_cap=1.2 rad`）。零相位起步会让
   梯度下降先落进焦斑盆地，从工作点起步才是在已经接近目标的线性区里微调。
   信任域从 0.35 提到 2.0 是首轮复盘结论（§4.4 第 3 条）：0.35 时优化器几乎不动。
3. **目标构造与判据解耦**：`build_target` 支持边缘软化 `soften_edge_px` 与幅值归一
   `normalize_target_amplitude`（默认开），两者可分别关闭且关闭状态写入 `config.json`；
   判据用 `relative_l2 ≤ 0.5` 且 `correlation ≥ 0.90` 双门限，比较前两侧各按均值归一，
   所以同一天换曝光不会把判据整体平移。绝对光效另由 `window_fraction` 单独报告，不混进接受判据。
4. **保持阶段按退化事件节流，不是每帧重优化**：只在 `relative_l2` 相对该路径点最佳值恶化
   `≥ 0.05` 时启动纠正（最多 3 轮），其余时间只按 `hold_interval_s = 1.0 s` 采样记录。
   这样保持阶段的下发次数与「形状真的变坏」成正比，而不是与采样频率成正比。
5. **门禁与温度进入算法判据**：连续 3 次帧门禁失败（饱和/峰值过低/质心跳变/曝光回读偏差）
   即判 `FAULT`，失败帧不参与指标比较也不参与适配；SLM 相邻温度读数变化 `> 2 °C`
   或读取异常同样判 `FAULT`，不设绝对温度上限。光斑中心沿用分析侧 SSoT 的窗口质心
   （`utils.image.centroid`），不使用全窗 `argmax`；本功能不新增零级中心判据（契约 §3）。
6. **两套偏置口径拆成两个函数，不再共用一个数**：模型侧 `forward_bias()`
   `= background + bias_counts / exposure`（counts/ms，用于 `refine_phase` 的损失与
   `predict_psf_fwhm`），实测帧 `measured_frame_bias()`（帧 counts 中位数，用于
   `compare_to_target`）。判据条目同时记录 `frame_bias` 与 `model_bias`，两者混用会把
   整帧裁到 0。改前用一个「偏置」同时喂两侧，是首轮直接在 `_measure` 里抛
   `ValueError` 的原因。
7. **验收尺度统一**：`refine_phase` 的返回分数改为验收尺度（0–2，越小越好），与
   `compare_to_target` 同式；判据额外返回 `cv_field`（全网格归一化场 CV）、
   `cv_target`（目标 CV）、`clipped_fraction`。旧名 `cv_prediction` / `cv_measured` 在
   闭环这一路的第 2 个参数其实是掩膜，`cv_measured = 1.3333` 是二值掩膜的几何常数，
   不含光路信息 —— 改名即消除这条误读。
8. **模型-相机配准偏移作为检查点参数参与预测**：`FrozenDefocusParameters` 的
   `registration_shift_ccd_px` 进入 `FrozenDefocusForward`，模型侧比较前按该偏移采样。
   偏移由 9 组 phase/frame 在 1 px 网格 span 12 上拟合（`(dy, dx) = (6.6, −2.0)`，
   平均 corr 0.347 → 0.923），写进派生检查点而不新开命令行旋钮。
9. **零相位 PSF 预检改量真 PSF**：新增 `psf_probe_grid()`（1 px 步长、以检查点
   `origin_xy` 为中心、±32 px）与 `_probe_psf`；`predict_psf_fwhm` 增加 `probed_points`
   以便识别退化探针。`check_target_against_psf` 把「目标最小边长 < 0.5 × FWHM」判为
   告警门（`TargetBelowPsfError` 由调用方决定拦截或放行），实验建议 ≥ 1.0。
   会话分析网格步长 2 px 上的读数只能作诊断，不能当门限依据。
10. **被拒候选去重（2026-11-30 升级为容差判等）**：`refine_phase` 结果带
    `candidate_digest`；与已拒候选相同时不再下发，直接进升级分支。首轮 8 轮里 7 轮重复
    同一候选、零新信息。复测发现**逐字节判等不够**：同一 `best` 出发的候选 sha256 全不同，
    但两两 `max|Δ| ≤ 1.1e-3 rad`（§4.5.6），6 轮被静默烧掉。现用
    `duplicate_candidate_tolerance_rad = 0.01` + `rejected_candidate_phases` +
    `matching_rejected_candidate()` 做容差判等，命中事件记
    `matched_phase_sha256` / `max_abs_delta_rad` / `tolerance_rad`；`tolerance = 0` 逐位
    退化为旧行为。
11. **目标边缘软化默认开（`soften_edge_px = 1.0`）**，与契约 §2 一致；`min_cv_field = 0.05`
    默认作为非退化门槛，挡的是平场（`cv = 6e-5`）而不是正常整形场（span 12 上
    `cv_field ≈ 1.3`）。
12. **下发几何进入检查点**：`FrozenDefocusParameters` 新增 `command_panel_layout`
    （`"control_grid"` 默认、逐位保持历史；`"center_padded"` 复现真实下发）、`phase_gain`
    与 `registration_scale`（默认 1.0，历史基线逐位不变），`FrozenDefocusForward.predict`
    按布局选采样几何；`defocus_forward_core.center_padded_control_grid()` 复算「1:1 居中
    补零」的交付波前。派生检查点 `promoted_0016_delivery20261130`
    （`layout=center_padded`、`gain=1.0`、`scale=1.37`、`shift=(9.35, −1.81)`，provenance
    指向 `delivery_geometry_fit_20261130.json`）；派生入口
    `scripts/slm/derive_registration_checkpoint_20261128.py` 新增
    `--scale / --phase-gain / --command-panel-layout` 并回读校验。
13. **可达性从「告警」升为「结论」**：同一前向下扫目标尺寸与冻结轨迹（§4.5.5）给出
    `12×12 → 0.9029 PASS`、`14×11 → 0.857 停滞`、`16×10 → 0.888 停滞`，把「目标是否在
    物理上可达」变成可离线回答的问题，不再靠上机试 9 轮。

### 5.2 对实验流程的改进

- 每次实际下发都有 CCD 帧与落盘记录，采集失败的迭代不记为完成；`--self-check` 把这条
  做成机器断言（`phase_pushes == phases == 文件数`、`captures == frames == 文件数`）。
- 新增 SLM 温度/状态逐路径点与保持阶段记录（`slm_state.jsonl`），补齐历史三次采集
  完全没记温度/状态的盲区；相邻读数变化 > 2 °C 即中止。
- 未达标路径点暂停询问，不自动跳过；阈值与开关全部进入会话 `config.json`。
- 新增非交互运行入口的四种模式：plan-only（不占设备打印计划）、`--self-check`
  （离线跑完整编排）、`--check-model`（真实检查点跑候选生成）、`--execute`
  （`DeviceLock` + `--wait-until-idle`，整场只开关设备一次）。前三种把「开设备之后才
  发现参数/模型不对」的成本降到零：本轮就靠 `--check-model` 提前确认了
  `span=4` / `grid_size=640` / 分析网格 `5×5` 与检查点匹配。
- 脚本侧的三个取舍明确写进日志与 `config.json`，不隐式改变核心行为：未达标按
  `--on-blocked`（默认 `abort`）决策、保持阶段按 `--hold-seconds` 预算到点
  `request_stop()`、候选策略固定 `auto`。
- 设备纪律：先建模型再拿锁（模型加载失败时不持锁不占设备），释放写在 `finally`，
  释放结果与设备关闭状态写进 `release.json`；停止时保留最后相位，不回零。
- 分辨率预检从「开跑后归因」提前到 plan-only：目标小于 `0.5 × FWHM` 时 plan-only 与
  `--execute` 都在采第一帧之前报出拒绝理由，`--allow-target-below-psf` 才能放行，
  放行状态写进 `config.json`。`--check-model` 只报不拦（它是诊断模式）。
- 会话 `config.json` 新增 `registration_shift_ccd_px`：从检查点 JSON 读回并落盘，事后
  核对「这一场的模型-相机口径」不必再翻检查点文件。
- 默认值不再靠「沿用上一次采集」：`DEFAULT_CHECKPOINT`、`--span`、`--centre-x/y`、
  起始/最终矩形、`--max-step-rad` 全部按复盘读数重设，并在脚本 docstring 里逐条写明
  依据（探针文件名 + 数值），使默认值本身可审计。
- **上机前必须先做「同检查点复现上一场实测帧」这一步**：用生产分析网格（2 px / 13×13）
  跑一遍上一场会话的 9 组 phase/frame，corr 不到 0.95 就不上机。复测暴露的根因
  （模型自洽、但和真实下发不是同一个几何）恰好是参数扫描与 `--check-model` 都发现不了
  的一类错误，只有实测帧能证伪。1 px 与 2 px 两种步长各做一遍，避免用网格凑相关度。
- **计划阶段就把可达性写进拒绝理由**：目标最小边长 < ~0.8 × FWHM 时直接报「模型自洽上限
  0.86–0.89 < 判据 0.90」，而不是等 9 轮把设备时间烧完再判 abort。
- **恢复下发单独计数**：拒绝后回写 `best` 的 6 次下发没有帧，`phase_pushes == captures`
  在真实会话里是 15 vs 9。这类写应当记 `restore` 事件，「每次下发都有帧」的口径只对
  **候选下发**成立。

## 6. 任务项

- [x] 需求三轮确认与接口契约
- [x] 核心模块与离线测试（首轮 28 项，口径修正后 43 项）
- [x] GUI 第 4 页与离屏测试（首轮 16 项，口径修正后 17 项，含检查点对齐与启动前拦截）
- [x] 集成验证与文案复查（shell 16 项、ruff、术语门禁、报告溯源）
- [x] 物理预测模型接线（页 4 + 运行脚本）
- [x] 实验系统运行脚本与离线自检（plan-only / `--self-check` / `--check-model`）
- [x] 实验采集（2026-11-28 10:12 UTC，`--execute`；9 轮未达标，`state=stopped`）
- [x] 采集后回填 §4.2 实测表与 §4.3 逐层判读
- [x] 离线可达性核查（§4.4）与判读脚本随会话归档（`analysis/`）
- [x] 首轮复盘：撤回单位伪影结论、拟合注册偏移、量真 PSF、扫信任域（§4.4 第 0–4 条）
- [x] 判据口径修正落地（`forward_bias` / `measured_frame_bias` / 验收尺度 / 候选去重 / 软边缘默认开）
- [x] 派生检查点 `promoted_0016_reg20261128`（`registration_shift_ccd_px = (6.6, −2.0)`）
- [x] 默认几何与预算重设，plan-only / `--check-model` 离线验证通过（§4.4 第 5 条）
- [x] 复测 `--execute`（2026-11-30 01:01 UTC，`session_20261130_010137`；路径点 0 九轮后 abort，设备已释放）
- [x] 复测复盘：定位真因为下发几何（640×640 → 1:1 居中补零进 1200×1920），撤回「响应过强 4×」的机理表述（§4.5.3）
- [x] 交付几何接线：`command_panel_layout` / `phase_gain` / `registration_scale` + `center_padded_control_grid()`（§5.1 第 12 条）
- [x] 派生检查点 `promoted_0016_delivery20261130`（`layout=center_padded`、`gain=1.0`、`scale=1.37`、`shift=(9.35, −1.81)`），生产 2 px 网格 mean corr 0.9662
- [x] 候选去重改容差判等（`duplicate_candidate_tolerance_rad = 0.01`，§4.5.6）与单测（容差命中 / 容差 0 对照 / 集成 3 连击）
- [x] 可达性上限与 PSF 交叉校验（§4.5.5）：12×12 可达、14×11 与 16×10 停滞
- [x] 单测补齐并通过：交付几何/布局/序列化 5 例（`test_defocus_forward_registration.py` 27 passed）、闭环 49 passed、GUI 106 passed、ruff 全绿
- [ ] 第三次上机（§8 第 6 条；几何先退到可达区，**须用户另行授权**）

## 7. 设备与提交

| 阶段 | 设备动作 |
|---|---|
| 离线实施与自检 | 未占用 SLM #1、大恒 cam 0、激光或 GPU |
| 实验采集 2026-11-28 10:12:01–10:12:28 UTC | 占用 SLM #1 与大恒 cam 0 一次（设备锁 27.169 s），会话 `shutdown()` 关闭，`released=true`、`bench_closed=true`；激光出光与功率未改动 |
| 复测采集 2026-11-30 01:01:37–01:02:04 UTC | 占用 SLM #1 与大恒 cam 0 一次（27.86 s），会话 `shutdown()` 关闭，`released=true`、`bench_closed=true`；激光未控制（停止保留最后相位） |

提交：`da5b3065 feat(slm): 持续整形（矩形过渡）页 4 与实验运行入口`
（12 个文件；`shell.py` 与其测试整文件纳入，`provenance.py` 只带本报告条目）。

复测与根因订正的代码、契约、测试提交见 §7.2；本节报告随复测一起提交，并在 §7.2
引用其 commit id。

### 7.1 实验执行清单（已执行）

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
| 检查点 | `data/debug/closed_loop_timing_20261128_cuda/promoted_0016`（`grid_size=640`） |
| 曝光 | `0.05 ms`（沿用同场采集；页面上默认值不同，必须手填） |
| 停留 / 轮次 | 200 ms / 每路径点 8 轮 |
| 保持预算 | 60 s（到点停止，相位保持不回零） |

### 7.2 复测与根因订正的提交

复测与根因订正分两笔提交（代码/文档/测试一笔，本节报告一笔）：

1. **代码 + 契约 + 测试**：`defocus_forward_core.py`、`differentiable_defocus_uniformity.py`、
   `closed_loop_shaping.py`、`continuous_shaping.py`、`test_defocus_forward_registration.py`、
   `test_closed_loop_shaping.py`、`scripts/slm/derive_registration_checkpoint_20261128.py`、
   `docs/dev/continuous_shaping_contract_20261128.md`、`docs/dev/module_inventory.md`。
2. **本节报告**：`continuous_shaping_report_20261128.md`，在正文引用第 1 笔的 commit id
   （见下）。

第 1 笔 commit id：`c9b7b6b3`。§4.5 的全部读数均可离线复算
（探针在 `data/debug/.../analysis/` 下，`data/` 不入库）。

## 8. 下一步（按性价比排序；本轮**不再重跑硬件**）

复测与根因订正后的状态：模型保真度与「预测场 vs 目标」的绝对水平已达标（§4.5.3–4），
但两件物理事实尚未被第三次上机验证——修正后的检查点是否真能让闭环过线，以及目标
几何是否收缩到可达区。下表按「已落地 / 待设备」分开。

| 序 | 动作 | 为什么 / 通过判据 | 占设备 | 状态 |
|---|---|---|---|---|
| 1 | 前向按真实交付几何重建（`command_panel_layout="center_padded"`、`phase_gain=1.0`、`registration_scale=1.37`、`shift=(9.35,−1.81)`），派生检查点 `promoted_0016_delivery20261130` | 复测 9 帧在交付几何 + `gain=1.0` 下 mean corr 0.9738 / worst 0.9627；生产 2 px 网格 0.9662、零相位 0.9651（§4.5.3）。B 组（几何+gain=1）与 C 组（历史几何+gain=0.25）退化为 0.9347 vs 0.9350，选几何因它是已知事实而非拟合参数 | 否 | 已落地 |
| 2 | 候选去重改容差判等：`duplicate_candidate_tolerance_rad=0.01` + `rejected_candidate_phases` + `matching_rejected_candidate()` | 6 个被拒候选 sha256 全不同、两两 `max\|Δ\| ≤ 1.1e-3 rad`，逐字节去重全部漏判（§4.5.6）；0.01 rad = 实测抖动上限 9 倍裕度，跨类最大差 1.197 rad 不会误吞 | 否 | 已落地 |
| 3 | 目标尺寸收缩到可达区：默认终点 16×10 px 改回更小、或把 `edge/FWHM` 显式写进计划与判据 | 14×11 与 16×10 在 13×13 窗口里低于 PSF 可分辨区，模型自洽上限 0.86–0.89（§4.5.5）；12×12（`edge/FWHM ≈ 0.79`）第 3 轮可达 0.9029。需用户定夺新终点 | 否 | 待定夺 |
| 4 | 恢复下发单独记 `restore` 事件；「每次下发都有帧」口径只对候选下发成立 | 6 次「拒绝后回写 best」无帧，`phase_pushes == captures` 在真实会话是 15 vs 9（§4.5.7 第 1 条） | 否 | 已落地 |
| 5 | 计划阶段把「模型可达性上限 < 判据」写进拒绝理由 | `MIN_EDGE_TO_PSF_RATIO=0.5` 只挡 5 px 以下，12 px 照常放行、9 轮后才 abort（§4.5.7 第 2 条） | 否 | 待落地 |
| 6 | 第三次上机 `--execute`（用 `promoted_0016_delivery20261130` + 收缩后的目标） | 修正后模型「预测场 vs 目标」差已缩到 ≤ 0.14，但低相关区（corr 0.2–0.3）排序仍与实测不完全一致，离线不能保证过 0.90；只有实测能裁决 | 是（**另行授权**） | 待授权 |
| 7 | 若第 6 步不过线：对亚 PSF 目标改判据（报 `edge/FWHM`，不硬套 corr ≥ 0.90） | 0.05 ms 下窗口读数 40–115/255，同相位重复 corr 噪声带 ±0.07；12×12 是当前判据的物理边界 | 随第 6 步 | 待定 |
| 8 | 若第 6 步不过线：用平相位 3 帧实测 FWHM 与模型对账，决定是否重拟合检查点 | 实测 `FWHM_x=16.86` / `FWHM_y=13.69` px vs 模型 `20.79 × 15.17` px（偏宽 11–23%，§4.5.4）；`defocus_diopter=0.0060` 是否过期只能实测判定 | 是（数秒） | 待定 |

第三次上机前须向用户确认：判据阈值 `min_correlation = 0.90` / `max_relative_l2 = 0.50` /
`min_cv_field = 0.05` 是否维持；目标终点从 16×10 px 收缩到哪个尺寸（建议 ≥ 12×12，
`edge/FWHM ≥ 0.79`）；检查点换 `promoted_0016_delivery20261130`；`span 12`；中心
`(1226, 1105)`；曝光 0.05 ms。
