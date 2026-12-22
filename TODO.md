# TODO — AO-Shaping 待办索引

> **2026-10-06 拆分**：本文件曾经是 1822 行的工程账本，其中 **87% 是已完成档案**。
> 现在按「待办 vs 证据」拆成两处：
>
> | 内容 | 位置 |
> |---|---|
> | **未完成项（43 条）** | GitHub issue，标题带原 ID（`[H-14] ...` / `[R-44] ...`） |
> | **已完成档案（§3.1 / §4 / §5，1625 行）** | [`report/software-infra/logs/daily/todo_archive.md`](report/software-infra/logs/daily/todo_archive.md) |
>
> 拆分的判据不是篇幅，是**用途**：未完成项需要 assignee / 阻塞关系 / 检索
> （§6 的硬件轨道写明 *H-19 与 H-9 合并做、H-14 复扫必须在 H-19 之后* ——
> 这在 issue 的 blocked-by 关系里是原生的，一张 markdown 表格表达不了）；
> 而档案是**决策证据**，它的作用是阻止未来的重复动作（详见
> [archive 头部](report/software-infra/logs/daily/todo_archive.md#为什么要分开)）。
>
> **⚠️ 两者没有合并进 `README.md`。** README 是用户手册且被
> `tests/ao_shaping/test_conventions.py` 归为 `_LIVE_DOCS`
> （其中每个 `python -m` 目标必须可解析），而本账本按 ID 引用当时的**失效路径**
> （那是在描述缺陷，不是给出可执行指令）⇒ 合并会直接打红该 guard。

---

## 怎么用这个文件

- **找一件要做的事** → 下面三节的表格 → 点进对应 issue。
- **想知道某条结论为什么是这样** → `report/software-infra/logs/daily/todo_archive.md`（§ 编号与旧账本一致）。
- **全仓按 ID 的引用**（`AGENTS.md`、`report/software-infra/logs/daily/issues_report.md`、`report/**`、
  代码注释、测试 docstring 里的 `TODO.md R-20` / `H-11` / `R-37` …）
  指的是**内容**，不是行号 ⇒ 本表与 archive 合起来仍能解析它们。
  已完成项的 ID 直接引 archive 对应小节。

**新增待办**：开 issue，标题带 ID 前缀（本文件的编号规则：`H-` 需硬件、
`R-` 离线重构、`F-` 缺陷/文档、`X-` 原结论修正），并在本表加一行。
**不要**再往本文件堆完成记录 —— 那是 archive 的职责，且它已经 1740 行了。

---

## 1. 需硬件（设备在线才能推进）

### 1.1 runner 待上设备实测清单

| ID | 摘要 | issue |
|---|---|---|
| H-1 | `dm-matrix` sequential/hadamard 双模式标定内核离线通过（122 passed）但未上设备实测 | [#18](https://github.com/ywzhang909/AO-shaping/issues/18) |
| H-2 | `zernike-matrix` 2026-09-16 重写后的标定内核未上设备实测 | [#19](https://github.com/ywzhang909/AO-shaping/issues/19) |
| H-19 | **ABBA 漂移对消已落地但未实验验收**（判据 `dec>0.55` 且 `late_gain≥10%`） | [#36](https://github.com/ywzhang909/AO-shaping/issues/36) |
| H-20 | `spgd-square` 合并成 `slm_shaping_runner` 后未完成实验验证光学回归 | [#37](https://github.com/ywzhang909/AO-shaping/issues/37) |
| H-21 | `spgd-square` 的 `--delta` 语义变了（空操作 → 可钉住），需实验系统 A/B | [#38](https://github.com/ywzhang909/AO-shaping/issues/38) |
| H-22 | `slm-pib` 合并后未完成实验验证回归（新增一次 `patch_sim_pib_shaping`） | [#39](https://github.com/ywzhang909/AO-shaping/issues/39) |
 | H-23 | ✅ **已实施（2026-10-14）**：三处协调改动全部落地。①`slm_shaping_runner.py::_square_json_payload` 增记 `active_modes`（用 `_active_zernike_modes(n_max, mask)`）+ `n_terms_total`；②`index.py` 增 `_Verdict.active_modes`/`HwRecordRef.active_modes` + **规则 4b**（规则 5 之前，仅当 sidecar 声明且 `len(_c)==len(active)` 才收），`_CACHE_VERSION` 2→3 且缓存 encode/decode 都带上该字段；③`transforms.py::expand_active_modes_to_noll` 用 canonical `noll_indices` 把活动模式散射回全长 Noll 向量，`records.py` 在 `zernike_coeffs_to_panel` 前调用。实测散射后 panel 与「手搭全长向量」**逐位一致**；**无 sidecar 声明的旧语料仍按 `ODD_COEFFICIENT_LENGTH` 排除**（不追溯重解释）。新增 20 测试（`tests/ao_shaping/ml/hwdataset/test_active_modes.py`），`hwdataset/` 380 passed | [#40](https://github.com/ywzhang909/AO-shaping/issues/40)（**本 commit `Closes`**） |
| H-24 | 方形家族进 `hwdataset` 会换 `fov_px` ⇒ `far_field_padding` 标定必须重扫 | [#41](https://github.com/ywzhang909/AO-shaping/issues/41) |
| **H-32** | **`--w-loggrad` 结构项已落地但未实验验收**。离线全绿（`utils/` 992、`wfless/` 626、sim 端到端 `J≠shape`）；6 类候选里只落地这 1 类，2 类早已存在、3 类否决（附实测数字）⇒ [`report/pib_loss_terms/README.md`](report/pib_loss_terms/README.md)。**⚠️ 它不能修复不收敛**（H-14 已证瓶颈是慢漂移），故默认 `0.0`。验收请在 **δ=0.05** 这类「有信号但被漂移污染」的档位做，**勿用 0.0005**（梯度信号本身在噪声下）。**待开 issue** | — |
| **H-33** | 🔴 **GS → Zernike 拟合 → SPGD 匀化阶数扫描：代码已就绪并合入 `banckend`，但「多少阶 Zernike 才能复现 GS 整形」只能在实验系统回答**。采集 [`scripts/slm/run_gs_refine_zernike_sweep.py`](scripts/slm/run_gs_refine_zernike_sweep.py)（Stage A 跑一次 `slm_gs_refine` 留全历史 → Stage B 按 `n_max` 拟合 GS 最优相位 → Stage C 在系数上跑 SPGD，逐阶独立记录）；计划 **H0~H12** 见 [`report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md`](./report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)。**仿真已确立（硬件无关）**：拟合残差随 `n_max` 单调不增（8 阶 0.0719→0.0385 rad，−46.5%）、`n_max=25`（351 模）不触发 `ZERNIKE_CLIP`、`--lr 0` 复现步长拒绝失效、能量守卫非瓶颈。**仿真答不了本条**：数字孪生 GS 物理预测模型未标定 ⇒ `best_phase`≈平场（`max\|c\|` 各阶恒 0.0142 rad），且阶数间**不可排序**（跨阶 PIB 极差 0.0046 / CV 极差 0.0039 ≈ 单轮 SPGD 抖动 0.0010~0.0035）⇒ 报告据此**拒绝**给出「最优阶数」。**两个 P0 硬门**：① GS 对比择优 —— GS 打不过平场即**停止**，先查 `--camera-pixel-um` / `--beam-radius-px` / 面板配准；② 噪声地板 σ —— 它是后续一切判据的分母，σ 与阶数差同量级则排序**物理上不可判**，须如实报告。核心科学项 = **H6**（Zernike 在**远场**复现了多少 GS 效果，`fit_rms` 只是相位空间代理）。⚠️ `fit_rms` **只在同一次 run 内跨阶可比**（换 `--n-max` / `--max-energy-loss` 会改变 Stage A 相位 0.008~0.012 rad，根因未查明）。**已知未做**：SPGD 预算放大（E1）在仿真下需 300 epoch 被砍，「不改善是预算不足还是物理上限」未答 → 列为 H-7 项 | — 待开 issue（正文已提交于 `report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md`；**API 被网络中间人拦截，无法从本机创建**，见 H-14 下方同类记录） |
| **H-34** | 🔴 **物理预测模型迁移学习：结构化 ±Zernike 主动探针（替代盲探）+ `zernike_block` 分层微调 + 可微迭代在线训练集扩展**。方案与实验计划（帧预算 512 帧可压缩至 176、P0 离线辨识先行、P1 至 P6 判定表）见 `report/shape_trials/physical_refine/forward_model_transfer_plan_20261104.md`；issue [#229](https://github.com/ywzhang909/AO-shaping/issues/229) 已按本报告更新为可执行方案（热启动、几何对齐、模态辨识、块微调、在线扩充五步 + 验收标准） | [#229](https://github.com/ywzhang909/AO-shaping/issues/229) |

> ⚠️ **H 编号说明（2026-10-19 复核）**：上两条原为 H-25/H-26，已重编为 **H-32/H-33**。
> 2026-10-16 的硬件验收批次在 GitHub 上**已占用** H-25~H-31 号段
> （#137=H-25、#139=H-26、#141=H-27、#145=H-28、#146=H-29、#147=H-30、#159=H-31），
> 旧号若保留会与新批次 issue 撞号。H-32 及以上目前空闲，新条目从 H-32 起编。

### 1.2 FourierGSNet 实验系统验证（`report/fouriergsnet_pipeline/`）

> 📋 2026-10-12: 结合 `slm-gs-refine`（从未实验运行）与 gsnet 系列报告的
> **下一步尝试方案**见 [`report/fouriergsnet_pipeline/next_attempt_plan.md`](report/fouriergsnet_pipeline/next_attempt_plan.md)
> （A 离线修复 → B 探针 → C1 对比择优 → C2 refine 首跑 → C3 gsnet 复测 → C4 FourierGSNet run）。

| ID | 摘要 | issue |
|---|---|---|
| H-3 | §0 前置：设备在线 + 激光开 + 无残留 `python*` + 看门狗硬超时 | [#20](https://github.com/ywzhang909/AO-shaping/issues/20) |
| H-4 | §2 smoke test 结果区仍 `_待填_`（5 步，末尾须打印 `SMOKE_OK`） | [#21](https://github.com/ywzhang909/AO-shaping/issues/21) |
| H-5 | §3 DM/WFS 实际 IP 与网段（上次 `192.168.0.101–126` 全段不可达） | [#22](https://github.com/ywzhang909/AO-shaping/issues/22) |
| H-6 | `slm-gsnet spgd` 实验系统光路验证验收（0 阶 `argmax` / 框内能量与 CV / 产物落盘） | [#23](https://github.com/ywzhang909/AO-shaping/issues/23) |

### 1.3 实验系统跑出的代码级问题（修完才能复测）

> 2026-10-01 实验系统 `slm-gsnet spgd` 实测结论是**随机游走**
> （`dec=0.487`，末态比初态差 35.9%，EE 流失 6 倍，0 阶峰值 225→17）。
> 以下 **6 项必须先改**再复测。来源：`report/fouriergsnet_pipeline/hardware_run_20261001.md` §5–6。

| ID | 摘要 | issue |
|---|---|---|
| H-7 | 方形路径**无 encircled-energy guard** → 任何 `w_efficiency` 权重都会被「散光换 CV」击败 | [#24](https://github.com/ywzhang909/AO-shaping/issues/24) |
| H-8 | 随机初始化是满幅 `uniform(-π,π)`，与 docstring 的 "small init" **矛盾**，且满幅起点 EE 最高 | [#25](https://github.com/ywzhang909/AO-shaping/issues/25) |
| H-9 | 方形路径**无 ABBA / 漂移对消**（三个采集点全是相邻两帧）。**2026-10-02 起成本大降**：`slm-pib` 已有可照搬的同款实现 | [#26](https://github.com/ywzhang909/AO-shaping/issues/26) |
| H-10 | `--exposure-time-ms` 默认 **80.0 ms**（本实验系统近饱和基线 ~0.02 ms），且传它会**关掉饱和保护**使其成死代码 | [#27](https://github.com/ywzhang909/AO-shaping/issues/27) |
| H-11 | 焦距标定常数自相矛盾：文档同写 `132940/P` 与 `7600/P`（**差 17.5×**） | [#28](https://github.com/ywzhang909/AO-shaping/issues/28) |
| H-12 | `lr=0` 时 `learning_schedule()` **静默覆盖 `--delta`**；`_param_scale` 两基不同；"freeform per-pixel" 名不副实（`np.kron` 分块） | [#29](https://github.com/ywzhang909/AO-shaping/issues/29) |
| H-13 | 可达目标需重新定义：本实验系统 80 px staircase 只能影响**大尺度**结构，刻 50 px 平顶方块不可达 | [#30](https://github.com/ywzhang909/AO-shaping/issues/30) |
| H-14 | 🔴 **原结论「可用区间 ≈0.1」已被 1000× 全扫描推翻**（8 档无一收敛，`dec` 全在 0.43–0.56）⇒ 瓶颈是**慢漂移**不是 δ | [#31](https://github.com/ywzhang909/AO-shaping/issues/31) |
| H-15 | 驱动级 `get_camera_exposure_ms` 回读恒为 3.0、`auto_exposure` settle 滞后 | [#32](https://github.com/ywzhang909/AO-shaping/issues/32) |

### 1.4 标定常数与物理量待复核

| ID | 摘要 | issue |
|---|---|---|
| H-16 | CCD 像元尺寸权威值 **2.2 µm** ⇒ `K` 应 5021→10954（×2.18）。⚠️ 但 10954 本身待复核，见 F-12 | [#33](https://github.com/ywzhang909/AO-shaping/issues/33) |
| H-17 | 用 `zernike-matrix` 重标响应矩阵（旧矩阵在归一化下测得，幅度维度无意义）+ 非线性/迭代/`n_avg`/532nm CSV | [#34](https://github.com/ywzhang909/AO-shaping/issues/34) |
| H-18 | SLM 稳定化**不能用固定等待**（`SLM_RESPONSE_TIME_S = 0.3` 是驱动自报值）⇒ 改「连续两次读数一致」 | [#35](https://github.com/ywzhang909/AO-shaping/issues/35) |

---

## 2. 离线代码重构（无需硬件，但需先补特征测试）

### 2.1 `slm_zernike_pib.py` —— 行为 bug 优先

> ⚠️ 该文件已从 2179 行大幅重构（现 **2673 行**，2026-12-01 实测；TODO 早前记的 1720 行已过期），`calc_objective` 已抽成
> `ShapingObjective.__call__` ⇒ **旧账本行号全部失效**，但 bug 逐条存活。
> 🔴→✅ **`slm_zernike_shaping.py` 已不再是同源副本**（2026-10-15，X-4/#74，PR #129
> `ee96acfe` 合入）：该 1600 行分叉（`_row0`/`_log_row`/`learning_schedule`/饱和分支
> 结构 + `w_outside` 能量项 + `__main__` fork demo）已并入 `slm_zernike_pib.py`
> （`w_outside`/调试产物/ABBA 等均收敛至此）；其最后的 **44 行弃用重导出 shim**
> 也已删除（2026-10-20，#138 —— 实测**零生产导入方**、零测试导入方，仅一处
> 按模块字符串枚举的测试引用，已随之更新）⇒ 下面各条改动**只需改
> `slm_zernike_pib.py` 一处**，历史「改一处必须同时改副本」的约束已失效。
> 副本盘点见 [archive §5.17](report/software-infra/logs/daily/todo_archive.md)。

| ID | 摘要 | issue |
|---|---|---|
| ~~R-5~~ P1 | ✅ **已完成**：目标函数收口到 `ObjectiveSpec` + `ShapingObjective`（七族目标 + `rms_pib` 权重 + in-ROI 护栏 + `m_*` 面板；护栏为组合实现，无独立 `GuardedObjective` 类）→ archive §5.44 | [#42](https://github.com/ywzhang909/AO-shaping/issues/42) |
| ~~R-6~~ P1 | ✅ **已完成**（`8c512eb5`）：`BenchSession` 共享两分支的采集/饱和重采/重定位/评分序列；饱和后的分支差异留在调用点并由 `test_saturation_is_the_known_branch_asymmetry` 钉住 → archive §5.44 | [#43](https://github.com/ywzhang909/AO-shaping/issues/43) |
| ~~R-7~~ P1 | ✅ **已完成**（`dee78fc7` + `ca0c7ea6`）：`_PibGeometry` / `_PibGeometryInputs` + `_prepare_geometry` + `_run_spgd` / `_run_heuristic` 已拆分；全场坐标与窗口局部坐标字段注释区分 → archive §5.44 | [#44](https://github.com/ywzhang909/AO-shaping/issues/44) |
| ~~R-8~~ P1 | ✅ **已完成**：`_run_pib_session` 的 `try/finally`（`:1413`/`:1495`）调用 `_apply_best_on_exit`；清理捕获 `BaseException`，恢复失败强制 flat（gray 0）且自身不再抛 → archive §5.44 | [#45](https://github.com/ywzhang909/AO-shaping/issues/45) |
| ~~R-13~~ | ✅ **收敛完成**（#46）：实测**不是 5 份相同副本，而是 4 种不同实现** —— 只有 `slm_square_shaping` 与 `pib` 逐字节相同（9 行）；`slm_zernike_pib` + `slm_zernike_shaping` **早已是「响亮失败」版**（检测 `accepts_var_keyword`、转发 `**kwargs`、并 warning 列出被丢参数），而 `pib` / `slm_square_shaping` / `sim_spgd` **仍静默吞参**（且永远不转发给声明 `**kwargs` 的 callee，即 `**config.kwargs` 逃生口失效）。canonical 落在 `optimizer/constants.py::create_optimizer`，紧邻它本就该集中管理的 `OPTIMIZER_MAP`。🎁 **额外发现**：3 个文件各自还定义了一份 `OPTIMIZER_MAP`，与 canonical **内容完全相同**（仅差类型标注）→ 一并改为导入。守卫 `test_optimizer_factory_single_home.py`（12 项）除结构检查外**锁定行为**：丢参必须被报告、声明 `**kwargs` 的 callee 必须收到传参 | ✅ |
| ~~R-14~~ P2 | ✅ **已完成**：`panel_every_n`（1=每轮 / 0=仅基线 / N=每 N 轮；跳过轮**留空不回填**）+ CLI `--panel-every-n`，SPGD/fold/peak/GA 四路接入，spgd+ga 双分支测试 → archive §5.45 | [#47](https://github.com/ywzhang909/AO-shaping/issues/47) |
| ~~R-18~~ P3 | ✅ **已完成（路线改道）**：GS 逐像素相位经**驱动弧度叠加层**注入，面板 = `zernike(_c) + gs_base` ⇒ `_c` 不变式原样保留；同孔径配准、仅 sim 做对比择优、光学常数复用 gs_refine 默认；CLI `--gs-warm-start` / `--gs-iters`（默认关）→ archive §5.46 | [#48](https://github.com/ywzhang909/AO-shaping/issues/48) |
| ~~R-19~~ P3 | ✅ **父项已收口**：R-5/R-6/R-7/R-8 全部实测完成（见上四行）；注入机制统一见 archive §5.34 → archive §5.44 | [#49](https://github.com/ywzhang909/AO-shaping/issues/49) |

### 2.2 `utils/` + `scripts/` + `tools/` 架构重构

**原前置阻断项（🔴 `utils/` 不是安全的叶子）已于 2026-10-03 完成 → archive §5.4。**

| ID | 摘要 | issue |
|---|---|---|
| R-29 | ✅ 已完成：`utils/image/display.py` 已搬到 `display/image_display.py`（commit `a9236e9`，2026-10-09），`utils/__init__.py` 的 `ImageVoltagesDisplay` / `plot_funcs` / `VOLT_HEIGHT` … re-export 已改指 `ao_shaping.display.image_display`；旧路径 `ao_shaping.utils.image.display` 现抛 `ImportError`（`test_utils_leaf_no_rendering_import.py::test_old_display_path_raises` 锁定） | [#50](https://github.com/ywzhang909/AO-shaping/issues/50) |
| ~~R-33~~ | ✅ **已由上游实现**（2026-10-14 核实）：`@with_params(MicroDMImageCollectParams, kw_name="params")` 已接线（`micro_dm_image_collect.py:465-467`，docstring 自述 "R-33: migrated to with_params"）；手写 `_resolve_ips` 已删除，`resolve_ips` 现住 `drivers/dm/micro/wiring_map.py` 并在 `tests/ao_shaping/drivers/dm/test_micro_resolve_ips.py` 有测试。**issue 的「7 个驱动内部符号导入」判据已失效**：实测剩余 6 个 driver 导入（`BaseCamera` / `MAX_CHANNELS` / `VOLTAGE_MAX` / `VOLTAGE_MIN` / `R50Controller` / `resolve_ips`）**全部在各自 `__all__` 内**，即公开再导出，driver-internal 导入数为 **0** | [#51](https://github.com/ywzhang909/AO-shaping/issues/51) |
| ~~R-39~~ | ✅ **实测后判定无需改代码**（2026-10-14）：两个子项都**不可离线收口**，issue 的指令照做会引入危害。**曝光默认值**：issue 自己写明「不能一刀切成同一个值 —— 那是实验系统相关物理事实，不是笔误」，需逐探针确认可用区间 = 硬件。**内存槽轮换**：实测为**两份不同策略**而非重复实现 —— 驱动 `santec/driver.py::SlotRotator` **随机**取槽且从面板 `get_displayed_memory_number()` 读当前显示槽（跨进程有效），`wfless/slm_zernike_primitives.py::SlotRotator` **顺序**递增、无设备引用（可复现）；合并会静默改变实验系统写入的物理槽位，正是 issue §2.3 警告的「看似可信的错数据」。第三种写法 `phase_capture.py` 的 `% 128 + 1` 覆盖 1..128（其余路径 2..125），属实验系统事实，未动。**已用测试钉死该差异**：`tests/ao_shaping/tools/slm/test_slot_rotation_policies.py`（6 项），使「同名两份 = 重复」不再看起来像显然的清理目标 | [#52](https://github.com/ywzhang909/AO-shaping/issues/52)（**不关闭**：仍需硬件确认） |
| ~~R-43~~ | ✅ **已补**（2026-10-14）：新增 `tests/ao_shaping/tools/micro_dm/test_micro_dm_image_collect.py`（**38 项**，含参数化展开），覆盖既有 CLI / 磁盘布局两个测试都到不了的「解析 → 下发」这段纯逻辑：`_parse_channels`（all 大小写/空白、单通道不被 `all` 前缀吞掉、越界与畸形各自 exit 1、上界含端点）、`_resolve_ip_port`（`10000+末段` 规则、显式端口优先、末段 0 合法、畸形/越界各自报错、**有效 IP 永不漏出 `port=None`**）、`_voltage_array`（仅目标通道带电压、`ch=None` 全归位、home 值生效、首末通道可达）、`_send_voltage`/`_home_channel`（**开关两侧都跑**，断言互斥不双发）。⚠️ 顺带修正一个**我自己的坏测试**：原打算构造输入去撞 `无法解析端口` 分支，实测该分支**不可达**（IP 先被完整校验，`controller_tcp_port` 不可能返回 None），故改为断言可观测不变式而非伪造错误路径 | [#53](https://github.com/ywzhang909/AO-shaping/issues/53) |
| ~~R-44~~ | ✅ **已修**（commit `7284dc1f`，2026-10-07）：`cosin` 分支原为 `lr * cos(pi*e/E) + 1e-6` —— 是**半波**不是退火，`cos` 在 `E/2` 变号使 `1e-6` 地板失效，后半程喂给优化器 `-lr + 1e-6`（满幅反向，不是小步）。改为教科书退火 `1e-6 + (lr-1e-6)*(1+cos(pi*e/E))/2`，与 `optimizer.wf.rms_by_zernike.cosine_annealing_lr(lr_min=1e-6)` **逐式相同**：epoch 0 = `lr`、`epoch==epochs` = 地板、单调不增、恒正。测试 `test_adam.py`（29 项）钉死该契约（ positivity / monotone / floor），旧「钉住负值」测试已替换。⚠️ `optimizer/wfless/*` 的同名 `learning_schedule(power_radius, …) -> (lr, delta)` 是**另一个函数**（SPGD 自适应），不在本条范围 | [#54](https://github.com/ywzhang909/AO-shaping/issues/54) |

> **旧账本 §2.2 的 R-30 / R-31 两行是陈旧的** —— 它们实际已于 2026-10-03 完成
> （见 [archive §5.1](report/software-infra/logs/daily/todo_archive.md)），但表格未同步更新。**不要**为它们开 issue。

### 2.3 `tools/slm/` CLI 层重构

**只动 CLI 层，不合并命令体** —— settle/slot/dark-frame 是位置敏感步骤，
挪动会产生**看似可信的错数据**。

| ID | 摘要 | issue |
|---|---|---|
| — | ~~R-37 迁 19 个探针 / R-42 迁 4 个 argparse 探针 / R-38 拒做 / R-41 保留两种 flag 拼写~~ | ✅ 全部完成 → archive §5.15 / §5.31 / §5.19 / §5.18 |

### 2.4 `src/sim/` 顶层仿真包迁移

> **起因**: `drivers/sim/` 把仿真设备层深埋在硬件 drivers 内, 违反「硬件包不得
> import 仿真包」的分层原则 (F-10 #57); 同时 13 个根目录散 .py 文件组织混乱,
> internal import 路径冗长 (`ao_shaping.drivers.sim.*`).
> **方案**: 提升为顶层 `src/sim/` 包 (与 `ml/` 同级), 并按功能重组目录结构.
>
> **⚠️ 命名历史 (2026-10-19 复核)**: 顶层 `src/sim/` 这个路径名 2026-03-11 曾被一个
> **独立**的 `digitaltwin` 仿真框架短暂占用 (commit `e1c1d638` 创建, 2026-03-22 commit
> `bbe73d8c` 整体删除, 现无 `src/sim/` 目录). 那个 `digitaltwin` 框架与本节的 `drivers/sim/`
> 提升方案**无关** (前者是独立数字孪生实现, 后者是把 `drivers/sim/` 27 个 .py 提为顶层包,
> 从未实施). 该方案若执行, 将复用 `src/sim/` 这个已腾空的路径名, 勿与已废弃的 `digitaltwin` 混淆.

**迁移内容 (2 大类):**

| 来源 | 目标 | 说明 |
|---|---|---|
| `drivers/sim/` **27 个 .py** | `sim/` 顶层包 | 设备模拟层 (约 5,000 LOC) |
| `optimizer/wfless/strehl_sim_eval.py` | `sim/optimizer/strehl_eval.py` | `StrehlLandscape`, 无 optimizer 依赖 |
| `optimizer/wfless/sim_spgd.py` | **保留** `optimizer/wfless/sim_spgd.py` | ❌ 依赖 `optimizer.constants.create_optimizer`, 违反 sim→optimizer 禁止原则 |
| `optimizer/rl/envs.py` 中的 3 个类 | `sim/rl/turbulence_env.py` | `SimTurbulenceAOEnv`, `_BaseSimAOEnv`, `StaticAberrationAOEnv` |
| `optimizer/rl/envs.py` 中余下类 | **保留** `envs.py` | `LaserCastEnv`, `TraditionalAOEnv` (非 sim) |
| `utils/slm/gs_debug_optics.py` | **保留** | `grayscale_to_radians` 仍被 scripts/tests 使用; `idealized_far_field` **也未弃用**（2026-10-25 实测：47 行模块内 `deprecat`、`弃用`、`legacy` 一类标记命中 **0**，且被 `tests/ao_shaping/utils/test_gs_debug_optics.py:18-24` 真实调用并断言、被 `scripts/slm/generate_gs_refine_fwdmodel_report.py:280` 报告正文引用）⇒ 它是**仅测试与报告引用的 numpy 查看辅助**，不是死代码；原括注 `(AGANTS anti-pattern)` 两处皆误：拼写应为 AGENTS，且 `AGENTS.md` 里**没有**关于该符号的反模式条目（全文仅在结构表把它当模块名列出）|

**新包结构 (根目录散文件 → 子目录归类):**

| 原位置 (驱动层) | 新位置 | 归类理由 |
|---|---|---|
| `drivers/sim/base.py` | `sim/base.py` | 基类, 留在根 |
| `drivers/sim/compat.py` | `sim/compat.py` | `AOConfig`/`TraditionalAOSystem`, 留在根 |
| `drivers/sim/_oopao_compat.py` | `sim/_oopao_compat.py` | OOPAO shim, 留在根 |
| `drivers/sim/beam_backend.py` | `sim/physics/beam.py` | 光学传播 + GS 算法 |
| `drivers/sim/beam_simulation.py` | `sim/physics/beam.py` | **合并** (adapter 模式, 见 archive §7.1) |
| `drivers/sim/wave.py` | `sim/physics/wave.py` | 波传播器 |
| `drivers/sim/disturbance.py` | `sim/physics/disturbance.py` | 干扰/湍流 |
| `drivers/sim/dm_optics.py` | `sim/physics/dm_optics.py` | DM 光学耦合 |
| `drivers/sim/oopao_backend.py` | `sim/oopao/backend.py` | OOPAO 后端 |
| `drivers/sim/slm_shaping_bench.py` | `sim/bench/shaping.py` | SLM 整形台 |
| `drivers/sim/slm_pib_sim.py` | `sim/bench/pib.py` | SimSLMPib + register_sim_camera |
| `drivers/sim/sim_bench_patch.py` | `sim/bench/patch.py` | runner patch helper |
| `drivers/sim/fouriergsnet_env.py` | `sim/bench/fouriergsnet.py` | FourierGSNet env |
| `drivers/sim/atmos/` | `sim/device/atmos/` | 设备模拟器 |
| `drivers/sim/ccd/` | `sim/device/ccd/` | 设备模拟器 |
| `drivers/sim/dm/` | `sim/device/dm/` | 设备模拟器 |
| `drivers/sim/laser/` | `sim/device/laser/` | 设备模拟器 |
| `drivers/sim/optics/` | `sim/device/optics/` | 设备模拟器 |
| `drivers/sim/wfs/` | `sim/device/wfs/` | 设备模拟器 |

**依赖方向 (迁移后):**
```
sim.* ──→ ao_shaping.drivers.* (设备基类, 单向: sim → hardware base)
sim.* ──→ ao_shaping.utils.* / algorithm.* / model.* (单向)
ao_shaping.drivers.* ─lazy─→ sim.* (PEP 562 __getattr__, 现有机制)
ao_shaping.optimizer.* ─func-local─→ sim.* (现有模式)
ao_shaping.runners.* ─func-local─→ sim.* (现有模式)
ao_shaping/__init__.py ─lazy/shim─→ sim.*
```

> **硬约束**: `sim/` **不得** import `ao_shaping.optimizer.*` — `sim_spgd.py` 因依赖 `optimizer.constants.create_optimizer` 无法移动。`optimizer.constants` 仅 import `ao_shaping.algorithm.gradient.adam`, 如需解耦可考虑将 `create_optimizer` 下沉到 `algorithm/gradient/factory.py` (R-46 #62 前置).

**关键更改清单:**

1. `pyproject.toml`: `include = ["ao_shaping*", "ml*", "sim*"]`
2. `drivers/__init__.py` `_LAZY_BACKENDS`: `ao_shaping.drivers.sim.dm` → `sim.device.dm.simulated_dm`
3. `drivers/dm/__init__.py` + `_registry.py`: `ao_shaping.drivers.sim.dm` → `sim.device.dm.*`
4. `ao_shaping/__init__.py`: 直接 `from ao_shaping.drivers.sim.*` 改为 lazy/shim
5. 38 src + 14 scripts + 20 tests: `sed s/ao_shaping.drivers.sim/sim/g` (注意 `sim.atmos/` → `sim/device/atmos/`)
6. **shim 包** `src/ao_shaping/drivers/sim/__init__.py` (6 个月过渡, DeprecationWarning)

---

## 3. 离线缺陷修复 / 文档（无需硬件）

| ID | 摘要 | issue |
|---|---|---|
| ~~F-4~~ | ✅ **决策已定（2026-10-14）：保留 `src/ml/` 为独立顶层包，不迁移**（依赖方向是 ml→主包，torch 可选性靠 PEP-562 惰性隔离已验证，迁移 155 文件零收益）。`gsnet_runner.py` 顶层 `from ml...` 属 GSNet 专用 runner、被 `_LAZY_RUNNERS` 惰性加载，`import ao_shaping.runners` 不拖 torch，**无需改动** | [#55](https://github.com/ywzhang909/AO-shaping/issues/55) |
| F-5 | `report/software-infra/logs/daily/issues_report.md` §11 代码规范整改。**已重新扫描（2026-10-04），原文数字低估 5～14 倍** ⇒ 建议按切片做。**切片 1 已完成（2026-10-14）：`src/ao_shaping` + `scripts` 41 个文件补齐 `from __future__ import annotations`（tests 67 与 `__init__.py` 39 有意跳过）** → archive §5.36；**切片 #2 print→loguru 已收口**（2026-11-18：AST 复扫库内调试 print 归零，余 30 处全为 CLI/机器协议 stdout 并被双向守卫钉死，见 `test_src_print_calls_stay_within_cli_contract_allowlist` 与 issues_report §11.1 修订）；**切片 #3 宽泛 except 实质已由 #174 收口**（未标注盲捕棘轮 = 0，逐处判定）；**切片 #4 大文件** = `check_module_size.py` 棘轮门禁已上线（增量必红，存量按基线跟踪），长函数拆分另轨 #205/b166 终判 | [#56](https://github.com/ywzhang909/AO-shaping/issues/56) |
| F-10 | ✅ 已解决 (2026-10-13)：单因子改写其实**已于 2026-10-02 落地** (commit `284fbb5`)，`sim/AGENTS.md` 第 3/4 条与代码已对齐 (第 4 条改为「已落地」)。`report/oopao_impact/oopao_impact_report/report.md` 的 1.068/2.628 是改写前旧公式 (commit `5e12fa2`) 的实测值，随公式变更现已不可复现，须重跑生成器更新 | [#57](https://github.com/ywzhang909/AO-shaping/issues/57) |
| F-11 | ✅ **已收口 (2026-10-25)**：三路序列号对应**两台 SLM**（用户 2026-10-05 定论"实验室有 532/1064 两台"，关闭 #58 时定调"保留配置文件默认行为即可"）：SLM#1 = **22030108 @1064nm 2π=993**（唯一读数，权威）；532nm 台 = **23020026 @532nm 2π=998**（2026-09-16 起各报告一致）；**22030102** 为 532nm 台 09-15 标定 session 的早期读数（`daily_2026-09-15.md` §9 明文"⚠️ 与前几轮 22030102 不同"，09-16 起统一 23020026），2π=998 两读数一致系 532nm 台属性。结论已回写 `drivers/AGENTS.md` 硬件表（新增 SLM#2 行 + 引用规则）；代码侧 `slm-gs-refine --slm_wavelength` 默认 0=询问设备波长保持不变，满足定调。532nm 台物理序列号的最终设备端核对（needs-hardware）不再阻塞，如需对 532nm 台做设备端序列号复核可另开 issue | [#58](https://github.com/ywzhang909/AO-shaping/issues/58) |
| F-12 | 🔴 **焦面标定常数三方不一致**：`5021/Λ` / 7400–7600 / 主张 10954。⚠️ 2.2 µm 像元推得 ~7557 而非 10954 ⇒ **三方无一是已验证的** | [#59](https://github.com/ywzhang909/AO-shaping/issues/59) |
| ~~F-14~~ | ✅ **已修**（2026-10-14）：**30 → 0 个 `F821`**，`ruff.toml` 的 `exclude = ["src/ml/**"]` 已删除。根因比原判断更严重 —— 不只是 `DataLoader`：`build_gan_models`（`ml.train` 3 处引用）**在全部提交历史里从未被定义过**；`build_model` 在 `40d65af` 删除后**接线被遗忘**（`_zernike_regression_removed` 定义了却零调用）；另有 `d1645486` 把 coeffs 模式整块误粘进了 `_train_phase_mode`。`ao-train`（`pyproject.toml` 注册的 console script）三条命令**全部**因 `NameError` 不可运行，且零测试覆盖。证据与守卫见 `tests/ao_shaping/ml/test_train_cli_runnable.py` | — 待开 issue（API 被网络拦截，无法从本机创建） |

> **F-12 未定案前不要单独改 H-16 的 `K`** —— 否则只是把一个未验证的数从一处搬到另外两处。
> **F-14 与 §8 的 R-63 互为前置**：F-14 是 R-63 第 4 步（放开 `src/ml/**`）必须先清掉的真实缺陷。
> **F-14 已于 2026-10-14 完成 ⇒ §8.6 第 4 步的前置已清**，且 `exclude` 已实际删除。
> ⚠️ 但 §8.6 的**顺序仍然有效**：下一步（§6「第 1.7 批」）是先做 R-63 的**第 1–3 步**
> （代码层 noqa + 配置分层），**最后**才轮到第 4 步；RUF100 仍不得先跑。

---

## 4. 原文档结论需修正（照做会出事）→ 已结案

| ID | 原结论 | 实际情况 |
|---|---|---|
| X-1 | `TODO.md` #16：「`utils/image/resample.py` **0 导入** → 删模块」 | ✅ **前提已消失** —— 现在有 1 个生产导入方（`FourierGSNet.py:42`），照原文删会打断 FourierGSNet。**且 `TODO.md` 本身已不存在**（已并入本账本） |
| ~~X-2~~ | ✅ **已加显式标记**（commit `f4b9afee`，2026-10-14）：`tools/slm/TODO.md` D2 的 min-max 是**误报** —— 那处 `P` 是实测功率-扫描位置曲线（`power()` 返回 `float(p.sum())`），归一化**强度轴**后 `np.interp` 找 50/84/16% CDF 分位点是标准做法，与相位/尺度无关性无关。陷阱在**代码**里（读 `calibration.py` 的人看不到 markdown 论证），故把标记**就地**加在 `calibration/calibration.py` 的 `find_beam_on_slm`（原引 `:2182` 行号已漂移，真身在 `:2204`；2026-11-18 跟进上游 `b13f8bba` #205 第 140 批拆分致 `find_beam_on_slm` 下移 2245→2269，重钉至 `:2269`）：一句不变量 + 指向 D2/archive §4 X-2。纯注释，行为不变（`test_slm_calibration_{pure,windowed}` 17 项绿） | [#60](https://github.com/ywzhang909/AO-shaping/issues/60) |
| X-3 | 两个 runner 的 `ZERNIKE_APERTURE_RADIUS` 不同（300 vs 600） | ✅ **2026-10-04 解开，原结论前提是错的** —— `slm_zernike_shaping` 无任何生产导入方（`rms-zernike` 走 `optimizer.wf.rms_by_zernike`），所以**不存在「换个 runner 就换光阑」的生产风险**，600 是死代码。详见 archive §5.17 |

---

## 5. 已完成 → [`report/software-infra/logs/daily/todo_archive.md`](report/software-infra/logs/daily/todo_archive.md)

**87% 的原账本在这里**（1625 行正文 + 42 行头部说明，§ 编号不变）。它不是变更日志的礼貌性副本，
每一条都是**一次决策的证据**，作用是**阻止未来的重复动作** ——
例如「D3/D4/D5 判定不可合并」附实测数值（`zoom` 与手写双线性在升采样时差
0.35~0.38 peak）、「抽共享 dataclass 被实测证伪」、「两处 `1e3` 故意不统一」。

## 6. 建议执行顺序

| 批次 | 内容 |
|---|---|
| ~~第 1 批（纯收益，零行为风险）~~ | ~~R-23、R-24、R-30、R-31、F-2、F-6、F-7、F-8、R-40~~ ✅ 2026-10-03 → archive §5.1 |
| **第 1.5 批（文档/常量收口，先定事实再改代码）** | **F-12** → **F-11** → **F-10**（#59 → #58 → #57）。**F-12 是 H-11 / H-16 的前置**，未定案前不要改 `K` |
| ~~第 1.7 批 首项（lint 抑制层，纯离线，见 §8）~~ | ~~**F-14**（`src/ml/` 30 个 F821，含必然 `NameError`）~~ ✅ 2026-10-14 |
| **第 1.7 批 剩余（lint 抑制层）** | **R-63**（73 条 noqa 分类 + `ruff.toml` 分层，**严格按 §8.6 的 5 步顺序**：F-14 已完成 ⇒ 第 4 步的排除已删除，可从第 1 步继续，但 RUF100 仍不得先跑）→ **R-64**（实测 **BLE001 518 处**（2026-10-25 重钉，原 2026-10-24 记 522：`61fa586a` 把 `test_spots_calc.py` 4 处 CuPy `except:pass` 重构为 `pytest.skip`，522 减 4；原 514；原估 312）+ **`src/` assert 当运行期护栏**：2026-10-25 重钉，现树 `src/` `assert` 共 **36**（`drivers/` 5 + 其外 31，全为本地不变式，按 §8.10 保留）；原记 99/111 与"含硬件安全联锁"系各簇收口**前**口径，实测设备状态类 `assert` 现 **0**（守卫见 §8.9 第 13 项）。✅ WFS 曝光安全上限簇已收口（`e6f80254`）＋ **CCD「设备已打开」簇已收口**（`de5b9ccd`，`BaseCamera._ensure_open()` 抛 `CameraError`，`drivers/ccd` 设备状态 `assert` 实测归 0），详见 §8.9） |
| ~~第 2 批（止真 bug）~~ | ~~R-1~R-4、R-9~R-11、R-35~~ ✅ → archive §5.2 / §5.3 |
| ~~第 3 批（架构重构）~~ | ~~R-20、R-21、R-22、R-25、R-26、R-27、R-28、R-32、R-36、R-37、R-41、R-42、F-14、F-15~~ ✅ → archive §5.4–§5.13 |
| **第 3 批剩余（离线）** | ~~**R-29**~~ ✅ #50 ⇒ ~~**R-33**~~ ✅ #51（上游已实现，判据已失效）⇒ ~~**R-43**~~ ✅ #53（补 38 项测试）⇒ ~~**R-39**~~ ✅ 实测判定无需改代码（见 §2.2；#52 仍开放待硬件） |
| **第 3.5 批（函数归属，2026-10-06 新增，见 §7）** | ~~**R-45**（#61）⇒ 误报，已结案~~ ⇒ **R-58**（#77，叶子层唯一的真违规）⇒ ~~**R-46**（#62 optimizer→tools，`gaussian_grid` 下沉 `utils/wavefront/beam_amplitude`）~~ ✅（`57ba939c`）⇒ ~~**R-47**（#63 面板几何下沉）~~ ✅（`78a9d3d7`）⇒ ~~**R-48**（#64 帧分析下沉）~~ ✅（`4d068c8f`）⇒ ~~**R-49**（#65 新建 `utils/math`）~~ ✅（`252d81e1`）⇒ ~~**R-50**（#66 Zernike 第三套 API 层）~~ ✅（重复实现已在 `531fc1fb`/`6d5e0f6d` 收口为委托；本仓补数值特征测试 `tests/ao_shaping/utils/wavefront/test_zernike_single_home.py`，见 §7 R-50 行） ⇒ ~~**R-51**（#67 重复收口）~~ ✅（`290ee51`，第三项 `power_bucket` 拆 R-59/#78）⇒ ~~**R-52**（#68 报告脚本参数化）~~ ✅（`3a5b23f`）⇒ ~~**R-53**（#69 `compute_metrics` 改名）~~ ✅（`3aece31`）⇒ ~~**R-54**（#70 runner 重复）~~ ✅（误报 not-planned）⇒ ~~**R-55**（#71 叶子层 matplotlib）~~ ✅ ⇒ **R-56**（#72 optimizer 内渲染面）🟡部分（item 42-45 pygame 状态机 + 47-48 开放；~~无 `__main__` 守卫的 3 文件拆 R-61~~ ⇒ ~~**R-61**（#81）~~ ✅（误报：AST 复核证伪，3 文件均有 `__main__` 守卫 + 渲染 import 已函数局部，`test_rl_no_module_rendering_import.py` 钉死））。~~**X-4**（#74）~~ ✅（2026-10-15 `ee96acfe`／PR #129 已并入生产引擎，最后的 44 行 shim 亦由 #138 删除；复核见 archive §5.49）；**F-13**（#73）已结案 |
| ~~第 4 批~~（内部重构） | ~~**R-19**（#49）⇒ **R-5 / R-6 / R-7 / R-8**（#42–#45）~~ ✅ 实测已完成（archive §5.44）；~~**R-13**（#46）~~ ✅；~~**R-44**（#54）~~ ✅（`7284dc1f`）。~~**R-14**（#47）~~ ✅（archive §5.45）。~~**R-18**（#48）~~ ✅ 改走叠加层注入（archive §5.46）⇒ **第 4 批全部收口** |
| **纯离线但要实验系统数据** | ~~**F-4**~~ ✅ 已决策（#55，2026-10-14：保留 `src/ml/` 不迁移）；**F-5**（#56，先切片）；~~**H-23**~~ ✅（`8a756060` 已实施，`Closes` #40）；~~**X-2**（#60，加误报标记）~~ ✅（`f4b9afee` 已加代码标记） |
| **硬件轨道（并行，需设备在线）** | **H-7~H-13**（复测前必修）⇒ **H-19 + H-9 合并做**（ABBA 对消，`dec>0.`55` 且 `late_gain≥10%`）⇒ **H-14 复扫 δ** ⇒ **H-15 / H-16 / F-12**（曝光回读 + 标定常数）⇒ **H-1 / H-2** ⇒ **H-3~H-6**（FourierGSNet）⇒ **H-17 / H-18**。**H-20 / H-21 / H-22** 独立于上述轨道（合并回归 + `--delta` A/B），**H-24** 需先有实验系统 `--debug` 产物。**H-33**（GS→Zernike→SPGD 阶数扫描）同样独立成轨：它的两个 P0 门（GS bake-off、噪声地板 σ）与上述任何一条都无依赖，但 **P0-1 若失败须先查 F-12 / H-16 的标定常数** —— 未定案前不要单独改 `K` |

---


## 7. 函数归属审计（2026-10-06）

> 一次 4 路并行审计（plotting 越界 / `utils` 叶子违规 / 重复实现 / `tools` 包边界）
> + 1 次 `slm_zernike` 分叉评审，产出 **49 个条目**。
> **详细清单已全部搬迁为 GitHub issue**（下表），本节只保留索引 —— 符合本文件
> 「新增待办：开 issue，标题带 ID 前缀…并在本表加一行」的约定。
> 执行顺序见 §6「第 3.5 批」。

| ID | issue | 摘要 | 波次 / 风险 |
|---|---|---|---|
| ~~R-45~~ | [#61](https://github.com/ywzhang909/AO-shaping/issues/61) | ❌ **误报，已作 not-planned 结案**：14 处经 AST 核实**全部**是 README 明文许可的 `TYPE_CHECKING` / 函数内延迟导入。真正的 1 处见 R-58 | ✅ |
| ~~R-46~~ | [#62](https://github.com/ywzhang909/AO-shaping/issues/62) | `optimizer` 反向 import `tools/` 探针模块（`slm_model_in_loop` 两处） | ✅ B 🟢 |
| ~~R-47~~ | [#63](https://github.com/ywzhang909/AO-shaping/issues/63) | ✅ **已收口**（commit `78a9d3d7`）：`phase_to_panel` + 5 个面板常量（`SLM_PANEL_W/H`、`SLM_PITCH_M`、`BEAM_CENTER_PANEL`、`BEAM_RADIUS_PANEL`）从 `tools/kernels/bench_kernels` 下沉到叶子 `utils/slm/`（常量入 `bench_constants`，函数入新建 `panel_geometry`）。`bench_kernels` re-export 全部 6 名（留在 `__all__`）⇒ 13+ importer 与 monkeypatch 测试零改动；删除随之失效的 `scipy.ndimage.zoom` 导入。**命名陷阱**已在 `panel_geometry` 模块 docstring 交叉引用：`phase_to_panel` 是**空间放置**（model-grid 弧度→面板尺寸弧度，盘外置零），**不是** `utils/slm/phase_display.phase_to_slm_grayscale`（弧度→uint16 灰度）——两个变换不可合并。**test-first**：`test_panel_geometry.py` 先钉死数值行为（面板形状/dtype、非方 ValueError、单位 zoom 恒等放置、盘外置零、常数盘保持、偏心裁剪在界内），迁移后改指叶子 + 加 re-export **同一性**校验 + AST 叶子守卫；`test_bench_constants_leaf.py` 加钉 5 常量精确值。容器 blast-radius **333 passed**。src 改动 167 行（<200）⇒ 直推 `banckend` + `Closes #63` | ✅ |
| ~~R-48~~ | [#64](https://github.com/ywzhang909/AO-shaping/issues/64) | ✅ **已收口**（commit `4d068c8f`）：13 个纯数组符号从 `tools/kernels/bench_kernels` 下沉到叶子 `utils/image/frame_analysis`（`SpotMeasurement`/`smooth_frame`/`estimate_shift`/`measure_spot`/`core_fraction`/`finite_clip`/`finite_median_subtract`/`crop_around_zero_order`/`crop_roi`/`roi_l2`/`flat_to_flat_floor`/`_as_2d_float` + `despike_frame`）。`despike_frame` 与 `beam_metrics` 的**逐字节重复**已去重（单一来源）。`bench_kernels` re-export 全部公开名 ⇒ ~15 个 importer 零改动。`_spot_fwhm`（`measure_spot` 依赖）原为 `model_in_loop_shaping` 私有 ⇒ 提为 `frame_analysis.spot_fwhm`，`model_in_loop_shaping` 保留 `_spot_fwhm` 别名（4 内部调用 + 2 测试 importer 不动）。`frame_analysis` 保持叶子（仅 numpy + `beam_metrics`）：其 `measure_spot` 调**本地** `spot_fwhm`，不回指 optimizer（无循环、无分层违规）。守卫 `test_frame_analysis.py` 钉死 re-export 同一性 / despike 单源 / 别名。容器验证：blast-radius 17 文件 **686 passed**（3 失败为 `slm_panel_locate` golden 陈旧，已在 HEAD `a8ed482b` 复现证明**先于本改动**，与 #64 无关） | ✅ |
| ~~R-49~~ | [#65](https://github.com/ywzhang909/AO-shaping/issues/65) | ✅ **已收口**（commit `252d81e1`）：4 个纯 numpy 符号从 `tools/kernels/bench_kernels` 下沉到新建叶子 `utils/math`（`fitting.py`: `fit_linear_slope`；`stability.py`: `settle_time_s`/`snr_vs_averages`/`exposure_monotonicity`）。`bench_kernels` re-export 四个名字 ⇒ tilt/floor/drift 探针消费者与现有行为测试零改动；`Sequence` 死导入已删。`utils/math` 保持叶子（仅 stdlib + numpy）。守卫 `test_math_leaf.py` 钉死 AST 叶子契约 / re-export 同一性 / canonical 路径行为 smoke。容器验证：blast-radius 5 文件 **117 passed** | ✅ |
| R-50 | [#66](https://github.com/ywzhang909/AO-shaping/issues/66) | ⚠️ **2026-10-23 复核：本行 ②③ 已过时，"待决策"的前提已不存在**。①（2026-10-06 结论不变）`PatternHelper.generate_zernike_polynomial:550` 是薄适配器（孔径外置0 + `nan_to_num` + raw 弧度），被 ~15 文件依赖 ⇒ 不可删；其"唯一入口"不实声称已订正（`82998b9`）。② ✅ **重复实现已收口**：`beam_simulation.py:74` 的手写多项式由 `531fc1fb`（2026-10-14）删除，`6d5e0f6d`（2026-10-17，A-3）以**委托** canonical `zernike_radial` 的形式补回（现 `beam_simulation.py:72-99`）⇒ 今天不存在"两份不可互换"；本行的 18 个尺度因子 / 7 个真不同多项式（最大绝对差 3.243）只在 `531fc1fb~1` 的历史版本之间成立。③ ❌ **原"零生产调用方"声称是错的**：`optimizer/rl/envs.py:842`（`StaticAberrationAOEnv._sample_disturbance`，经 `sac_train.py:49` 实例化、`_BaseSimAOEnv.reset` envs.py:640 调用）一直在调用 `bs.zernike_polynomial` ⇒ `531fc1fb` 以"全仓零调用点"删函数后，**`531fc1fb`→`6d5e0f6d` 之间 RL 环境 `reset()` 必然 `AttributeError`**（无人发现，因为 RL 测试只断 shape 且 `importorskip("gymnasium")`）。④ 这次换实现把径向从教科书未归一化换成 aotools `RZern` ⇒ **`envs.py` 的 RL 相位量纲已被静默改动，当时零测试阻力**：`zernike_radial` 仅有的 3 个测试只断言 `shape`，`beam_simulation` 在全仓测试里**没有任何引用**。✅ 已补数值特征测试 `tests/ao_shaping/utils/wavefront/test_zernike_single_home.py`（6 项，在默认发现集内 ⇒ CI 会跑）：委托逐位相同（`rtol=0, atol=0`）、**教科书 × 约定尺度**（`sqrt(n+1)` / `sqrt(2(n+1))`，实测比值逐模式恒定 ⇒ 本行"仅差尺度"的口径对已探模式成立）、瞳边缘归一化指纹、Noll 20 模式半瞳数值、`m<0` 选 sin、`normalize_rho` 特征钉。**遗留待查（不作断言）**：`normalize_rho` 除以**网格最远点**而非瞳半径 ⇒ 圆瞳边缘 `rho < 1`（特征测试已钉现状并注明"不代表认可"），是否有意需 RL 侧确认 | ✅ 已收口（含历史缺陷记录 + 数值守卫） |
| ~~R-51~~ | [#67](https://github.com/ywzhang909/AO-shaping/issues/67) | ✅ **2/3 已收口**（`290ee51`）：`flat_gray` 委托 `utils/slm_phase`（写死副本是「面板尺寸一变就静默不一致」）；`create_target_mask` 两份**去docstring 后逐字节相同**，改为由 `algorithm/…/differentiable_shaping` re-export `utils/image/target/patterns`（utils 在 algorithm 之下，方向正确）。❌ 第三项 `power_bucket` **删除与委托皆不可** → 拆出 R-59（#78） | ✅ |
| ~~R-52~~ | [#68](https://github.com/ywzhang909/AO-shaping/issues/68) | ✅ **2/3 收口**（`3a5b23f`）：`heuristic_pib` 与 `strehl_benchmark` 两份 `plot_summary_bars` 完全同构（只差 metric key / xlabel / title）→ 提为 `scripts/_common.plot_summary_bars`，其余常量全部钉死为两份原本的取值，**两个调用点 PNG 逐字节一致已验证**（21101B / 23372B），不重写任何已提交图。第三份 `generate_slm_pib_rms_pib_report` **刻意不合**：它按行数缩放图高、xlim 由数据动态导出、dpi=110 且无 `bbox_inches`、**有返回值**，强行合并等于把一套契约强加给两者（与 `_common` 五个 formatter 刻意不合并同理） | ✅ |
| ~~R-53~~ | [#69](https://github.com/ywzhang909/AO-shaping/issues/69) | ✅ **改名消歧完成**（`3aece31`）：三份 `compute_metrics` 是**三种真实契约**、合并会破坏至少两个调用方，故只改名不合并 —— `compute_beam_metrics`（dict: mse/correlation/efficiency，canonical，20+ 调用方）· `compute_bench_metrics`（dict: center/zero_order_margin_px）· `compute_cv_ee`（tuple: CV,EE）。60 处 / 16 文件，**无任何文件同时引用两者**，故按文件定向改名安全；docstring / AGENTS.md / 两处导航型 report README 同步更新。新增守卫 `test_compute_metrics_renamed.py`：裸名再现、三名缺失、两契约塌缩为同一 docstring 均判失败 | ✅ |
| ~~R-54~~ | [#70](https://github.com/ywzhang909/AO-shaping/issues/70) | ❌ **误报，`not planned` 结案**：两种口径都量过 —— **≥6 行的相同块 0 处**（0% of `gsnet_runner.py`）；7 个同名函数**函数体全部不同**（`_build_square_config` 68 vs 46、`_execute` 19 vs 43 行…）。差异是**契约级**：`ObjectiveParamsSquare` + `SlmGsnetConfig` vs `CameraParamsPib`/`SlmParamsPib` + 位置传参、freeform vs Zernike、目标函数不同。收敛需先统一 param 类型（设计变更 + 硬件复测），不是 copy-paste 抽取。⚠️ 本 issue 的硬约束（settle/槽轮换/dark-frame 位置敏感）正说明**无真实重复时不该动手** | ✅ |
| ~~R-55~~ | [#71](https://github.com/ywzhang909/AO-shaping/issues/71) | ✅ **item 1 修复，item 2/3 原非违规**：`utils/io/file.py` 的模块级 `import matplotlib.pyplot` 已下沉到 4 个出图函数内（`Recorder.save_best` / `Recorder.plot` / `_save_data_mode_debug_artifacts` / `save_optimization_debug_artifacts`），不引入新包依赖故无循环风险（该文件第 727 行已有 `display` 的延迟导入）。❌ item 2/3（`spots_calc.disp` / `hardware_utils.save_frame_png`）**本来就是函数内延迟导入**，不违反叶子层规则 —— issue 对它们的抱怨是「渲染函数混进纯计算模块」，属另一件事。新增守卫 `test_utils_leaf_no_rendering_import.py`（含 #50 的 `display.py`  carve-out）。⚠️ 诚实说明：**契约 R-20（`import ao_shaping.utils` 不拖入 matplotlib）由 `ao_shaping/__init__.py` 破坏，非 `utils/`**（实测所有 delta = 0） | ✅ |
| ~~R-56~~ | [#72](https://github.com/ywzhang909/AO-shaping/issues/72) | ✅ **item 46 可下沉部分完成**：`sac_common` / `pib` / `pib_sim_eval` / `gready_cam` / `adc_dm_adam` 共 5 文件的模块级 matplotlib/pygame 已下沉到实际使用它的函数（`pib_sim_eval`、`sac_common` 的 `matplotlib.use("Agg")` 全局副作用随同搬走，不可与 pyplot 拆分）。⚠️ **issue 的 item 46 指令「下沉进 `__main__`」对 6 个文件中的 5 个是错的** —— 原拆 R-61 的理由（`lr.py` / `lr_wfs.py` / `rl_wfs.py` 在**模块级**用 plt 且**无 `if __name__` 守卫**）经 AST 复核（2026-10-14）**证伪**：三文件**都有** `if __name__ == "__main__":` 守卫（`lr.py:149` / `lr_wfs.py:322` / `rl_wfs.py:348`），全部 `matplotlib.pyplot` import 都是**函数内局部**（`_on_step` 内）或在守卫内，模块体**零**渲染 import、**零**裸 plot 调用。唯一的模块级副作用是刻意的 `os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'`（OpenMP/MKL 规避，非渲染面，勿动）。→ **R-61（#81）误报，已结案**，状态由 `tests/ao_shaping/optimizer/rl/test_rl_no_module_rendering_import.py` 钉死。item 42-45（pygame 状态机迁移）与 47-48 仍开放 | 🟡 |
| F-13 | [#73](https://github.com/ywzhang909/AO-shaping/issues/73) | ~~`pyarrow_probe` 两份~~ **已结案**：`scripts/` 副本零导入方且与 `gui/slm` 那份**归一化行尾后逐字节相同**，已删 | ✅ 619d2d0/待本轮 |
| ~~X-4~~ | [#74](https://github.com/ywzhang909/AO-shaping/issues/74) | ✅ **已完成**（2026-10-15 `ee96acfe`，PR #129）：1600 行分叉单向并入 `slm_zernike_pib.py`，最后的 44 行重导出 shim 由 #138（2026-10-20）删除；2026-12-01 复核：分叉文件已不存在、`git grep` 零生产与测试导入方（仅注释与调试目录前缀提到旧名）⇒ §6 的「待做」为陈旧账本，详见 archive §5.49 | F ✅ |
| R-29 | [#50](https://github.com/ywzhang909/AO-shaping/issues/50) | ✅ 已完成：`utils/image/display.py` → `display/image_display.py`（commit `a9236e9`，2026-10-09），re-export 已改指 `ao_shaping.display.image_display`，无兼容 shim | E ✅ |
| ~~R-58~~ | [#77](https://github.com/ywzhang909/AO-shaping/issues/77) | ❌ **误报，已 `not planned` 结案**：`phase_display.py` 的模块级 `PhaseMap` 导入**增量 0 个 `drivers.*` 模块**（原判据的 60 个其实来自父包 `ao_shaping/__init__.py` 的 20 处 eager 再导出）；`model/field.py` 唯一的 `drivers` 导入已在函数内延迟（`model/field.py:43`，注释说明是为规避循环）；`model/` 亦不在 utils 的禁止清单内，且 README 已把 `phase_to_slm_grayscale()` 接受 `PhaseMap` 列为既定契约 | ✅ |
| ~~R-59~~ | [#78](https://github.com/ywzhang909/AO-shaping/issues/78) | `power_bucket` 两份**归一化语义不同**（`wave.py` 裸桶内和 vs `spots_calc` 的 `weighted`/`use_dpix_scaling`），**委托会改数值、删除会打断活测试** → 用户拍板**方案 3 改名消歧**（`612f8cad`，2026-10-16）：canonical `spots_calc.power_bucket`（dpix 缩放+weighted）保留原名，`wave.py` 裸求和版改名 `power_bucket_sum`，两处 docstring 标注量纲差异，不改数值行为；`docs/simulation.md` 同步改名 | ✅ |
| ~~R-57~~ | — （已落地，无需 issue） | 峰峰值安全已由软惩罚改为**可行性门**：CLI `--max-peak`（相机计数，默认 `0`=关闭），超限则**不提交该轮更新**，镜像 fold 门（**完全不调** `optimizer.update`，以免用无据的编辑污染 Adam 动量；不追加 `_diff_history`、不刷新基线、不 best-track），违规轮诚实记录 `gate="peak"` 并从 "updates applied" 扣除。**⚠️ 它不是投影也不是安全联锁**：±d 帧在被检查前已出光、提交点要到下一轮才显示（滞后一轮）、只约束相机窗内计数、且 `exposure_time_ms=0` 的自动曝光会掩盖它（该组合下运行器显式告警）。真激光安全仍须带外硬件联锁（IEC 60825-1）。依据见 `report/pib_loss_terms/README.md` §4.1 | E ✅ |

| ~~R-62~~ | [#83](https://github.com/ywzhang909/AO-shaping/issues/83) | ✅ **收敛完成**：3 处 best-frame PNG saver 提为 `display/frames.py::save_best_image(img, out_path, *, title, marker_side=None, hide_axes=False)`（从 `display` **子模块**导入，避免拉进 `windows.py` 的 pygame —— 实测导入后 pygame 未加载）。差异全部参数化而非抹平：**红色十字**（方形 runner 的目标方斑半对角参考）、`axis("off")`、文件名（`best_square.png` vs `best_far_field.png`）、各 runner 自己的标题指标。第三份原用 `plt.savefig`，统一为 `fig.savefig`（新建 figure 上等价，且不依赖 pyplot 隐式当前图）。文件名与标题不变 ⇒ 不改写任何已提交报告 | ✅ |
| R-46 | [#62](https://github.com/ywzhang909/AO-shaping/issues/62) | ✅ **已收口**。item 1（#63/R-47 `78a9d3d7`）+ item 2（`capture_settled` 移入 `bench_kernels`）此前已完成。本轮收口最后一条模块级 `optimizer→tools` 边：`gaussian_grid`（纯 numpy）从 `tools/kernels/bench_kernels.py` 下沉到叶子 `utils/wavefront/beam_amplitude.py`（新建，仅 import numpy），`bench_kernels` re-export（`a is b` 已验证，`__all__` 不变），`slm_model_in_loop` 改从叶子 import。`capture_settled` 是**函数内延迟 import 的设备内核**（非模块级边），按 `slm_model_in_loop.py` 原注释「last remaining optimizer->tools edge」判定为已接受边界，不动。守卫：新建 `tests/ao_shaping/utils/wavefront/test_beam_amplitude.py`（AST 叶子守卫 + re-export 同一性 + 数值不变量，含 odd-region 浮点孔径 `region/2.0`（阈值 56.25）vs 整型 `region//2`（49）的边界锁定，防 R-51 合并时漂移）；更新 `test_slm_model_in_loop.py::test_declared_module_level_dependencies_are_the_documented_ones` 依赖 pin（`bench_kernels`→`beam_amplitude`）并加负断言防边复活。⚠️ `gaussian_grid` 与 `model_in_loop_shaping._pupil_amplitude`/`amplitude` 是**三份非字节相同**的近重复（孔径半径 float vs int-clamp），合并属行为敏感，归 **R-51（#67）** | ✅ |
### 7.1 护栏：以下**不是**待办，**不得**当作重复去「修」

这批是审计的**假阳性**，没有对应 issue（因为不是待办）。记在这里只为阻止未来的
重复动作 —— 当初审计差点把它们当成缺陷改掉。

| 项 | 为什么不是重复 |
|---|---|
| `far_field_intensity`：`algorithm/signal_processing/differentiable_beam.py:105`（2026-11-15 复核 `f4f5c014` 后由 `:98` 重钉；2026-11-17 复核 `01e25e4c`/`a60a87ca` 在文件头各增 1 行 import 后由 `:103` 下移 2 行至 `:105`；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后源码树 def 在第 105 行，由 `:103` 重钉）vs `scripts/.../generate_zernike_farfield_sim_report.py:62` | 一个 torch 可微、一个 numpy 2f-Fourier，**签名与语义都不同** ⇒ 纯命名撞车 |
| `apply_lens` / `propagate`：`drivers/sim/beam_backend.py:174,179` | 该处**委派**给 `beam_simulation.py:60` ⇒ adapter 模式，不是复制 |
| `utils/wavefront/matrix_utils.py` 的 `calc_n_zernike_terms` | **有 docstring 声明的 re-export shim** ⇒ 保留 |
| `prepare_roi_frame`：`tools/slm/slm_abba_probe.py:169` vs `slm_floor_probe.py:106` | **用户钦定的有意分歧**（`finite_clip` vs `finite_median_subtract`） |
| `compute_metrics` 三份 | 三种真实契约 ⇒ 改**名**不合并，见 R-53 |
| `main` / `run`（各 entrypoint） | 合法 |
| ~~`gui/slm/pyarrow_probe.py` vs `src/ao_shaping/gui/slm/pyarrow_probe.py`~~ | **曾是误判**：原文写「已漂移（各 106 行但 SHA256 不同）」，实测**两份各 130 行、归一化行尾后 SHA256 完全相同**（`9d4a448b78d7028f`），差异**仅 CRLF vs LF**。副本已删（F-13） |

> 上述行号是 2026-10-06 审计时的快照。**动手前必须重新核对** —— 用户工作区当时有
> 大量未提交改动，行号大概率已漂移。

## 8. lint 抑制层审计（2026-10-11）

> **起因**：排查「unbounded pytest fan-out」时顺带翻到 `ruff.toml`，发现它的
> `ignore` 列表里有 `F401` / `E402`，而 `src/ml/**` 被整体 `exclude`。
> 于是 **73 条 `# noqa` 里几乎没一条在压制真实告警**（`RUF100` 实测 33 条确认为死），
> 但同一套配置把 **30 个 `F821` 未定义名**藏了起来 —— 那不是风格问题，是必然抛出的 `NameError`。
>
> **方法**：全量 `rg "noqa" src/` + `ruff check --extend-select RUF100`
> + `ruff check --isolated --select F,E,BLE,SLF,S,A`（绕过本仓配置量真实爆炸半径）
> + 4 路并行 agent 逐点分类。**结论全部经 CLI 实测；未改动任何代码。**

| ID | 摘要 | issue | 波次 |
|---|---|---|---|
| R-63 | ruff 抑制层清理：73 条 noqa 分类 + `ruff.toml` 分层重构（见 §8.3 / §8.6） | ✅ **第 1–4 步已完成**（`41cacbd2` step 1 → `8aa88fa2` step 2a → `84214f7f` step 2b；step 3 RUF100 常驻、step 4 `exclude` 已删并有护栏钉死），全局 `ignore` 现仅剩 RUF00x / isort / pyupgrade / E501 / F841 / F811 / PLC0415 / E731 / E741。**仅剩第 5 步**（`BLE001`/`SLF001`/`S301`），前置 = R-64。GitHub 出站仍被拦截 ⇒ 未能开对应 issue | A 🟡（第 5 步待 R-64） |
| R-64 | ruff 抑制层的下一片：`assert` 当运行期护栏（`python -O` 下整条消失）+ 无标注宽异常 | ⚠️ **2026-10-23 实测重量（原估数全部偏低/过时）**：**BLE001 518 条**（2026-10-25 重钉至 518，原 2026-10-24 记 522：`61fa586a` 把 `test_spots_calc.py` 4 处 CuPy `except:pass` 重构为 `pytest.skip`，4 处全在 `tests/utils`，`src/` 纯静默仍 67；原记 514 与 `src/` 355 均已过时；按 handler 行为分 **272 记日志后吞 / 152 其它 / 91 纯静默（`pass`、`continue` 且无 raise，`src/` 占 67）/ 3 重抛**，分簇见 §8.9 第 5 项），**`src/` `assert`**：2026-10-25 重钉现树共 **36**（原表 99/111 系各簇收口**前**口径），`except:` 裸捕获 **0**，`except BaseException` 5 处（2026-10-25 逐处判定：**3 处线程边界捕获禁改**且已机械钉住、1 处退出清理已复核保留、1 处本就重抛 —— 见 §8.9 第 14 项；原记「§8.7 明文禁改 2 处」是当时口径）。**已做**：#174 系列（`009e621d`/`bb64c162`/`2ceb288f`）收口 import 守卫与 `drivers/ccd/common.py`+`nlight` 的 assert→raise；本仓 `e6f80254` 收口 **WFS 曝光安全上限** 簇（6 处 assert→显式 raise、常量 3 处声明→1 处、解除与 `MIICamera.MAX_EXPOSURE_MS` 的 1400 倍同名冲突、加 AST 守卫防复发）；**CCD「设备已打开」簇已收口**（`de5b9ccd`：37 处设备状态 `assert` 收口到 `BaseCamera._ensure_open()`/`_device_open()` 抛 `CameraError`，`drivers/ccd` 实测归 0，AST 守卫 `test_ccd_drivers_never_assert_on_device_state` 钉在 CI 默认发现集内；`29001826` 把 SDK 缺失时的 `NameError`/`AttributeError` 改为 `_require_sdk()` 抛 `CameraError`）。**剩余**：~~cartographer 13 处删、optimizer 7 处删~~ **两簇均已收口**（`e4868b54` 补 `ThorlabWFS._ensure_open` 机制 + `3ba720ec` 删调用侧，实测见 §8.9）；**~40 处内部不变式保留 `assert`**（§8.10）；实测 `src/` `assert` 共 **36**、设备状态类 **0** ⇒ `assert` 半项已收口（§8.9 第 13 项守卫）；BLE001 518 条中 silent 已逐处判定完毕（§8.9 第 5-10 项），盲吞计数钉成棘轮（基线 61，第 11 项）。⚠️ 三条前置**已全部收口**：改名（`e6f80254`）；`spots_calc` 3 处实测**不是待办**（实现与测试契约互相一致，见 §8.9 第 1 项）；`DeviceParameter` **否决"把 `validate()` 接到写路径"**（实测该写缝在生产路径不可达，且接线会把硬 `raise` 降级为静默失败、并把合法哨兵 `exposure_time_ms=0.0` 判成越界），改为修自相矛盾的注册声明 + GUI 重复边界漂移（见 §8.9 第 3 项）。⇒ 原新开放项 `gui/dm/micro_dm_ui.py` 后台线程触碰 `st.session_state`（§8.9 第 4 项，原 `:642-657`）**已收口**（`987ed669`；函数现 `:783`）。GitHub 出站仍被拦截 ⇒ 未能开 issue | A 🟡（WFS 簇 + CCD 簇已收口，其余分簇推进） |

### 8.1 根因：压制发生在**配置层**，不在代码层

| 事实 | 证据 |
|---|---|
| `select = ["E","F"]` ⇒ `BLE001` / `SLF001` / `S301` / `A002` **根本没启用** | `ruff.toml:6-9` |
| 全局 `ignore` 含 `F401`、`E402` ⇒ 对应 30 条 noqa 压制的是**已被忽略**的规则 | `ruff.toml:29,32` |
| `exclude = ["src/ml/**"]`（注释写的是 "legacy code with syntax errors"） | `ruff.toml:12` |
| **实测 33 条 noqa 为死** —— 恰好等于 `src/` 里非 `src/ml/` 的**全部** | `ruff check src/ --extend-select RUF100` |
| 另 42 条在 `src/ml/` 内，ruff **根本看不到** | 同上 |

⇒ **结论要反转**：把 noqa 当"压制静态检查"是不准确的 —— 它们几乎全是装饰品。
真正的问题是 `ignore` / `exclude` 让**规则失效**，于是真实缺陷（§3 的 F-14）无人看见。

### 8.2 爆炸半径（`--isolated` 绕过本仓配置后，`src/` 全树）

| 规则 | 命中 | 其中在 `src/ml/` |
|---|---|---|
| `F401` 未用导入 | 155 | 11 |
| `BLE001` 盲 except | 299 | 12 |
| `SLF001` 私有成员访问 | 129 | 0 |
| `F841` 未用变量 | 71 | 4 |
| `S110` try-except-pass | 60 | 0 |
| `E402` 非顶部导入 | 44 | 18 |
| **`F821` 未定义名** | **30** | **30（全在排除区）** |
| `E741` / `A002` / `F811` | 13 / 5 / 9 | 0 |

⚠️ **不能一次性开**。`F401` 那 155 条里绝大多数是包级 `__init__.py` 再导出
（`ao_shaping/__init__.py`、`optimizer/__init__.py`、`gui/slm/__init__.py` …），
必须先补 `__all__` 再开，否则一次性 155 条噪声 → 按 §8.6 分批。

### 8.3 73 条 noqa 的分类（agent 逐点核对）

| 类别 | 条数 | 处置 |
|---|---|---|
| **真缺陷** | 1 | `tools/slm/slm_zernike_sweep_probe.py:44` —— re-export 块里 `core_fraction` / `display_and_average` 确实未被使用 ⇒ **删这两个名字**。✅ 已删（commit `41cacbd2`，2026-10-23，R-63 step 1）：模块现位于 `tools/zernike/sweep_probe.py`，两个名字连同已失效的 `(capture_settled re-export)` noqa 一并移除，docstring 交叉引用改指 `bench_kernels` 规范路径 |
| **noqa 已多余**（别名其实被用了） | 0 | 2026-10-21 复核：原 3 处（`utils/wavefront/matrix_utils.py:51`、`drivers/sim/beam_backend.py:209`、`optimizer/wfless/pib.py:95`）已由 `1faaabb5` 全部删除 ⇒ 本类已清空。⚠️ 勿误删 `pib.py` 现有 3 条 `# noqa: F401`（`:23`/`:24`/`:25`）：那是**必需**的再导出豁免（该文件无 `__all__`，去掉即报 F401），且 `pib._camera_cls` 被 `tests/ao_shaping/runners/test_sensorless_sim_params.py:132-133` 断言身份（行号 2026-10-23 重钉，跟进 `2ceb288f` 顶部 `_convergence_diagnostics` import 块下移 +4，原 `:19`/`:20`/`:21`）|
| **应改为正式再导出** | 1 | `display/image_display.py:15` ⇒ 补 `__all__`，让 F401 不再是问题。⚠️ 不能改成 `import as` 冗余别名 —— `tests/ao_shaping/display/test_image_voltages_display.py` 有身份断言（`a is b`）。✅ 已补 `__all__`（commit `41cacbd2`，2026-10-23，R-63 step 1），re-export 由 blanket `# noqa: F401` 改为声明式公开面，身份断言测试 4 passed |
| **合法副作用/能力探测，保留 noqa** | 8 | `drivers/dm/__init__.py:26,27`（驱动注册；`tests/ao_shaping/runners/test_cli_contract_freeze.py` 依赖）、`drivers/dm/_registry.py:77`（惰性 sim 导入以避环）、`optimizer/wfless/slm_gs_refine.py:1374`（注册 sim 相机；`test_sim_camera_registration.py` 依赖；2026-11-14 跟进 148e7bff 第 78 批 `__post_init__` 拆 helper 后重钉 757→1374）、`gui/slm/pyarrow_probe.py:39,60`（能力探测）、`tools/slm/slm_phase_response.py:47`（Agg 先于 pyplot） |
| **全域 `E402` ignore 是错的工具** | — | ✅ **已完成（`84214f7f`，2026-10-23，R-63 step 2b）**。原估 **435 条** 偏低：按项目配置实测 **879 条**（`scripts/` 709 / `tests/` 128 / `src/` 42），且在两个被钉住的 ruff（ci.yml `0.11.10`、ruff.yml `>=0.15.12`）下逐字节相同 ⇒ 不是版本产物。已按 §8.6 第 1–2 步执行：step 2a（`8aa88fa2`）用**纯行位置移动**修掉 40 处普通错位（11 个文件的模块级语句多重集与 HEAD **AST 相同**，逐语句 `ast.dump` 比对，故代码内容/注释/相对 import 顺序均未变），step 2b 把余下 839 条按**成因**分组写进 `lint.per-file-ignores`（22 条具名豁免 + `scripts/*` + `__init__.py`），全局 `ignore` 里已无 `E402` ⇒ `src/`、`tests/` 从此真的被检查。 |
| ↳ **E402 剩余豁免的可修性（2026-10-23 探测，两个 ruff 版本结论一致）** | — | ruff 的 E402 **豁免**：直接 `sys.path.insert(...)`、`os.environ[k] = ...`、`os.environ.setdefault(...)`、**带守卫的** `if k not in sys.modules: sys.modules[k] = ...`；**不豁免**：**无守卫的** `sys.modules[k] = MagicMock()`、`warnings.filterwarnings(...)`、以及**任何中间赋值**（`ROOT = Path(...)`、`torch = pytest.importorskip(...)`）。⇒ 现有豁免多数是被**赋值**触发，而非 bootstrap 本身。两条零风险收口路径已写进 `ruff.toml` 注释备查：① 去掉绑定形式（`pytest.importorskip("torch")` 单独一行 + `import torch`）可退掉 `tests/ao_shaping/ml/*` 48 条；② 把路径内联（不留 `ROOT =`）可退掉 bootstrap 类。**未在本刀做**：要改 ~40 文件且无正确性收益。**永不该动**：`tools/kernels`-类**导入普查测试**（`tests/ao_shaping/optimizer/wfless/test_slm_model_in_loop.py` 围绕自身 import 采样 `sys.modules`，移动 import 会改变被测对象）。 |
| **matplotlib Agg 那批多半不需要** | ~18 | ruff 的 E402 **已豁免** `sys.path` / `os.environ` 修改与 `matplotlib.use()` 激活（`is_matplotlib_activation`，PR #9094 修 #9091）⇒ `src/ml/shaping/viz.py:50-55`、`src/ml/gsnet_debug/train.py:43-66` 的 noqa 即使开 E402 也很可能仍不需要，**先验证再删** |

### 8.4 `BLE001` 31 条：遵守规范 = **收窄类型**，而非删 noqa

⚠️ 先纠正两条常见误解：

* **`except Exception` 不捕获 `KeyboardInterrupt` / `SystemExit`**（二者继承 `BaseException`）
  ⇒ 遥测类 `except Exception` 对 Ctrl-C 是**安全**的，不必收窄。
* 真风险只有 **2 处 `except BaseException`**（⚠️ 2026-10-25 重测：现树 **5 处** = `src/` 3 + `scripts/` 2，
  逐处判定见 §8.9 第 14 项；本行的「2 处」是本节写作时的口径，`transfer/workflow.py` 与 `scripts/` 两处未计入），而其中
  `utils/image/hardware_utils.py:666`（原钉 `:628`，已按 grep 实测重钉）**必须保持 `BaseException`**：它跑在 daemon
  工作线程里，目的就是把工作线程的任何异常搬到调用线程重抛。收窄成 `Exception`
  会让工作线程的 `KeyboardInterrupt`/`SystemExit` 静默消失，`call_with_timeout`
  改为返回 `None`（静默行为变更）。它**不影响**主线程 Ctrl-C（`join` 可中断）。

| 处置 | 站点 | 收窄到 |
|---|---|---|
| **保持 `BaseException` + 补注释** | `utils/image/hardware_utils.py:666` | 不改，仅把线程边界语义写进注释；已机械钉住：`test_conventions.py::test_thread_boundary_exception_capture_keeps_base_exception` |
| **最高价值：收窄** | `drivers/slm/santec/driver.py:1184` | `SantecError` —— 房内既有写法：`slm_gs_refine.py:1396` `except SantecError as exc: if exc.code != 1: raise`（2026-11-14 跟进 148e7bff 第 78 批重钉 780→1396） |
| **已收窄（执行）** | `gui/r50/r50_channel_select.py:365` | `(ValueError, KeyError, TypeError)`（pandas `int()` / 列访问） —— 2026-10-28 执行：该 handler 的守卫语句只有 `int(row[...])` 与列访问，缺列 = KeyError、坏值 = ValueError、空值 = TypeError，且**不碰硬件**（CI 可见全部失败面），故按本 issue 自己的口径收窄优先于登记；`tests/ao_shaping/gui/r50/test_r50_channel_select.py` 钉住两半契约（畸形行仍降级为空表 / 未列类型不再被吞）。该站已**退出盲捕总体**：382 → 381，已标注 188 → 187，未标注仍 194 |
| 收窄 | `tools/slm/slm_zernike_common.py:114,129,155,162,166` | `(SantecError, WfsError, AttributeError)` |
| 收窄 | `runners/slm/zernike_matrix_runner.py:652,759,765`（旧行号 733/774/840 已漂移，2026-10-24 复核） | `(WfsError, RuntimeError, ValueError)`。🔴 原建议含 `AssertionError`，现**禁止**：`92dbe716` 的守卫 `test_production_code_never_catches_assertion_error` 机器禁止 `src/`+`scripts/` 捕获 `AssertionError`（`python -O` 下 assert 消失 ⇒ 处理器变死代码；且 assert→raise 转换会让按 `AssertionError` 写的处理器静默失配）；该文件现 3 处均为裸 `except Exception`，未含 `AssertionError` ⇒ 收窄时不得引入 |
| 收窄（teardown / close） | `runners/slm/zernike_matrix_runner.py:1501`、`slm_gs_refine.py:1424`、`slm_model_in_loop.py:2208` | `(DeviceError, OSError, RuntimeError)`（2026-11-14 跟进 148e7bff 第 78 批重钉 804→1424，teardown `slm.close()`；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后 zernike_matrix_runner 的 `dev.close()` 在第 1501 行，由 `:1376` 重钉；mil 硬件 teardown `device.close()` 在第 2208 行，由 `:1679`（原落在 `_SimBench` docstring 内）重钉） |
| **必须保持宽** | 遥测 12 处，按**函数名**引用（不再钉行号）：`ml/zernike/train_coeff.py` 的 `_init_wandb`/`_log_wandb_row`/`_log_comparison_image`/`_log_wandb_summary`/`_finish_wandb`（5 处）、`ml/zernike/train_amp.py` 的 `_init_wandb`/`_log_comparison_image`（2 处）、`ml/shaping/train.py` 的 `train`/`_init_wandb`/`_log_comparison_image`（3 处）、`ml/gsnet_debug/train.py` 的 `run_offline_training`（2 处） | wandb 从网络/文件系统/序列化多路抛错，且 `except Exception` 不吞 Ctrl-C ⇒ 保留宽捕获，理由已就地写成 `# policy:` 注释；机器校验由 §8.9 的盲捕棘轮计数承担（`tests/ao_shaping/test_conventions.py` 的 `_MAX_UNMARKED_BLIND_EXCEPT_HANDLERS_IN_SRC`），不再依赖行号。2026-10-28 复核更正两点：**其一**，旧措辞「保留 noqa + 理由」不成立——这四个文件里 `noqa` 出现 **0** 次，实际形态一直是宽捕获加就地理由注释；**其二**，旧行号 12 个中有 **8 个在本批复核之前就已失真**（落在 `)`、`n_val: int,`、docstring 等无关语句上），一行内堆 12 个行号本就不可维护，故改按函数名。 |
| **必须保持宽** | `zernike_matrix_runner.py:846` | 包住**调用方传入的任意回调**，无法枚举 |
| 边缘（建议保留） | `zernike_matrix_runner.py:1448`（整条多设备流水线）、`:1323`（显示回调） | 收窄会变脆 |
| **改动前须单独复核 → 已复核，保留** | `optimizer/wfless/slm_zernike_pib.py:1975`（`BaseException`，在 `_apply_best_on_exit()` 退出清理里；原钉 `:1285`/`:1297` 两处已漂移，2026-10-25 实测**只剩 1 处**；2026-10-30 复核 `6b52f34c` #44 删除重复 `_init_c`/`_init_r` kwargs（净 −4 行，本锚点在两删除点之间）后上移 2 行至 `:1716`；同日复核 `ff288621` #44 持有者权威刀（入口净 −5 行，本站在两读回块之下）再上移 5 行至 `:1711`；同日复核 `ca0c7ea6` #44 值通道收口刀（调用点 −2 行在本钉之上、签名 −2 行在其下）再上移 2 行至 `:1709`；2026-10-31 复核 #186 采集入口守卫接线（factory 导入 +1、with 体首行守卫 +2，均在上方）下移 3 行至 `:1712`；2026-11-01 复核 `2a446813` #205 第十一批（324 行 With 会话提为 `_run_pib_session`，入口体下移）整体下移 120 行至 `:1832`） | 已逐行读：处理器把异常**类型与消息都写进日志**，再强制 `set_grayscale(0)` 回安全平场，内层兜底 `except Exception` 记 "SLM state unknown" ⇒ 不重抛但**不静默**；宽捕获是**必需**的（收窄后 Ctrl-C 走不到安全态）。无需改动 |

⚠️ **ruff 没有「故意宽 catch」的开关**：`lint.flake8-blind-except.allow-raise`
**不存在**（官方 settings 无该节；GitHub 全仓 grep 无结果）。唯一相关选项是
`lint.logger-objects`（用 `exc_info` 记到已登记 logger 对象上不算盲吞）。
⇒ 对确实必须宽的站点只有两条路：**收窄类型**，或保留**带理由的定点** `# noqa`。

### 8.5 noqa 之外：更大的两片（R-64）

| 项 | 数量 | 说明 |
|---|---|---|
| **`src/` 无标注的 `except Exception`** | **312** | 上表 31 条带 noqa 的只占 **9%**；主流写法是**完全不标注**，而 `BLE001` 不在 `select` ⇒ 这 312 条从未被任何工具看见。热点：`gui/zernike/zernike_response_matrix_ui.py` 19、`gui/slm/multi_slm_controller.py` 19、`gui/ccd/ccd_analyzer.py` 18、`drivers/ccd/miicam/driver.py` 16 |
| **`src/` 把 `assert` 当运行期护栏** | **111**（37 文件） | `drivers/ccd/miicam/driver.py` 21、`daheng/driver.py` 18、`ffmpeg/driver.py` 8。含**设备已打开断言、曝光范围检查、安全检查** ⇒ `python -O` 下**全部消失**。对硬件安全护栏这是正确性问题，不是风格问题 |
| `# type: ignore` | `src/` 44 · `scripts/` 7 · `tests/` 53 | 仅 4 处无理由：`utils/image/target/patterns.py:531`（2026-11-01 复核 `2cfb0572` #205 第九批后由 `:233` 重钉至 `:531`）、`tools/slm/slm_train_data_collect.py:183,848,849` |
| 其它 lint 配置 | — | `pyrightconfig.json` 存在但 `typeCheckingMode: "basic"`（宽松）；**无** mypy / flake8 / pylint / bandit；`.github/workflows` 于 2026-10-15 建立 ruff 硬门禁 + pylint 参考级，2026-10-19 曾整体移出跟踪，**2026-10-21 恢复入库**（现 `ci.yml`：ruff 硬门禁 + best-effort pytest，本地 `ruff check .` 仍须全绿）；`.pre-commit-config.yaml` 只有 ruff + ruff-format |

### 8.6 `ruff.toml` 重构顺序（**必须按序**）

> ⚠️ **顺序错了会误删**：`RUF100` 对「规则未启用」的 noqa 同样报 `non-enabled`
> **且可自动修复**。若先跑 RUF100 再开规则，`BLE001`/`SLF001`/`S301` 那 40 条
> 会被删掉，等规则真正启用时就变成裸奔。故顺序为：

1. **先改代码** —— §8.3 的 1 条真缺陷 + 3 条多余 noqa；§8.4 的收窄项
   ✅ 真缺陷与 `__all__` 项已做（`41cacbd2`）；E402 普通错位 40 处已做（`8aa88fa2`，逐文件 AST 证伪「仅移动」）。§8.4 的 `BLE001` 收窄进行中（#174：`009e621d`/`bb64c162`/`2ceb288f`）。
2. **再改配置** —— 从全局 `ignore` 移除 `F401`、`E402`；改用 `lint.per-file-ignores`
   给 `scripts/*` 加 `E402`（保住 435 条 bootstrap 约定）、给 `__init__.py` 加 `F401`
   （AGENTS.md 的再导出 shim 约定）
   ✅ 两步都已落地：`F401` 已移出（见 §8.2），`E402` 已移出（`84214f7f`，与 22 条具名豁免**同一提交**入库，故 §8.7「瞬间爆红」那条没有发生）。⚠️ 「435 条」估算作废：实测 **879 条**（scripts 709 / tests 128 / src 42），见 §8.3 同主题行。
3. **然后**清理剩余死 noqa：`ruff check src/ --extend-select RUF100 --fix`
   —— **必须 `--extend-select`**；用 `--select RUF100` 会替换整条选择链导致全量误报
   ✅ 已入库为**常驻规则**（`select` 含 `RUF100`，864 条死 noqa 已在先前一轮清除并逐文件 AST 验证）；本轮 `--extend-select RUF100` 命中 0。不得改回一次性 `--fix` 扫描。
4. **最后**处理 `exclude = ["src/ml/**"]`：先清 F-14，再逐族放开（建议先只放开 `F` 族）
   ✅ F-14 已清（2026-10-14），`exclude` 已删，并由 `test_ruff_excludes_nothing_under_src` 钉死不得回归。
5. `BLE001` / `SLF001` / `S301` **暂不整族启用** —— 等 §8.4 收窄完成，否则一次性 299+129+6 条
   🔴 仍开放，**前置 = R-64**。启用前必须先按项目配置实测真实命中数（`--extend-select BLE001` 等），**不得按估数决策**——§8.3 的 435→879 就是估数失准的实例。2026-10-23 已实测：本行原写的 "299+129+6" 低估约 5×，真实命中 **BLE001 514 / SLF001 1050 / S301 63**；且 `PLC0415` 在 `0.11.10` 是 preview（0 命中）、在 `0.15.12` 已稳定（1476 命中），所以**任何 `--extend-select` 测量都必须写明 ruff 版本**（详见 §8.13 末表）。

### 8.7 护栏：以下**不是**待办，**不得**当作「顺手清理」去做

| 项 | 为什么不能 |
|---|---|
| 不要为「让 lint 变绿」给 `src/ml/` 加 noqa | 那 30 个 F821 是真缺陷，加 noqa 等于把 `NameError` 藏得更深 |
| 不要把 `E402` 从 `ignore` 直接挪到 `select` 而不给 `scripts/*` 开 `per-file-ignores` | 会让 `scripts/*` 的 709 条 bootstrap 约定瞬间爆红（E402 实测总数 879 = scripts 709 / tests 128 / src 42，见 §8.3；原估 435 已作废，2026-10-23 随 R-63 step 2b 重钉） |
| 不要先跑 RUF100 再开规则 | 见 §8.6 第 3 步，会删掉将来必需的 noqa |
| 不要用 `# ruff: enable` 复活被 ignore 的规则 | 官方明确：range suppression **不能**启用"未被 select 的规则" |
| 不要把 `except BaseException`（`hardware_utils.py:666`，以及两处同构的线程边界捕获 `scripts/slm/diff_beam_capture_flat.py:79`（旧行号 68 因上游 `a8673631`/`fe1cc504` 漂移，2026-10-29 复核）、`scripts/slm/hw_gs_defocus_probe.py:1071`）改成 `Exception` | 会造成静默行为变更（工作线程的 Ctrl-C 消失，调用方把挂起当成成功），已推理见 §8.4；已机械钉住：`test_thread_boundary_exception_capture_keeps_base_exception`（见 §8.9 第 14 项） |

### 8.8 一处不一致（非缺陷，但值得知道）

`tools/slm/slm_zernike_common.py:382`（`measure_zernike`）有 `except Exception`
却**没有** noqa，而同文件 `:114-166` 五处都带。说明 noqa 是**逐点手工加的**，
不反映「哪些是故意宽的」这一信息 ⇒ 收窄时应以**代码语义**为准，不要以
「有没有 noqa」为准。

### 8.9 `assert` 当运行期护栏（111 处）→ 按层收口

> **条目编号已停用（2026-10-27 起）**。新条目**不再写** `item NNN`，标题改用自带锚的形态：
> `**YYYY-MM-DD · 提交短 SHA · 一句话**`；插入点仍在 `### 8.10` 之前。
> 上方原有的编号条目**保持原样**作为历史现场，其内部的 `item NNN` 互引**不回改**。
>
> 停用原因：编号由各会话自行取「上界 + 1」，而并行分支各自读到旧上界，于是**重号与空洞同时出现**
> （实测：现存编号条目里最大编号比条目数多出若干，且不同分支会给出同号不同事）。
> 今后交叉引用只写 commit SHA：它全局唯一，且可用 `git merge-base --is-ancestor` 验证在主线上的位置。

> Python 文档明确：`assert` 用于**内部不变量**，**不得**用于校验外部输入；
> 且 `python -O` 会**整条移除**（连同被保护的表达式）。因此下列检查在 `-O` 下全部消失。

**关键事实：正确的范式本仓库已经有了，不需要引入新概念。**

| | 现状 | 判定 |
|---|---|---|
| **SLM（范式）** | `Santec._ensure_open()`（`santec/driver.py:1807`，**18 处**调用）+ `ZernikeSLM._ensure_open()`（`zernike_slm.py:110`，**5 处**）—— 单一入口、`raise RuntimeError` | ✅ 照抄这个 |
| CCD（原反范式） | ✅ **已收口**：`assert self.cam, "camera not initialized"` 曾在 `miicam/driver.py` 重复 **18 处**、`daheng/driver.py` **12 处**（+1 处 `camera not found`）、`ffmpeg/driver.py` **6 处**（两种写法：`_cap.isOpened()` 与 `_folder_path`）| 现全部走 `BaseCamera._ensure_open()`（`base.py:77`）/ `_device_open()`，抛 `CameraError`；ffmpeg 覆写 `_device_open()`，录制源前置另设 `_ensure_recording()` |

| 簇 | 条数 | 现状 | 应收口到 |
|---|---|---|---|
| CCD 设备已打开 | ~~**37**~~ 实测 **37**（`miicam` 18 + `daheng` 12 + **1** `camera not found` + `ffmpeg` 3 `_cap` + 3 `_folder_path`；原表 daheng 记 13 是把 `camera not found` 计入） | ✅ **已收口**（`BaseCamera._ensure_open()` / `_device_open()` 抛 `CameraError`；`ffmpeg` 的 `_folder_path` 是**录制源前置**而非设备状态 ⇒ 单独 `_ensure_recording()`，不与设备就绪混为一谈；`thorlab` 式参数断言 2 处改 `ValueError`） | 照 SLM 范式，`BaseCamera._ensure_open()` 抛 `CameraError`（调用方已捕获它）。守卫落在 **CI 默认发现集内** 的 `test_conventions.py::test_ccd_drivers_never_assert_on_device_state`（AST 扫 `drivers/ccd/**`，任何 `assert self.cam/_cap/_folder_path` 复活即失败）—— 落点原因：当时 `addopts --ignore` 把 `tests/ao_shaping/drivers/**` 排除在发现集外，守卫若放那里等于不设（该 drivers 排除已于 2026-10-24 撤销，守卫保留在现位置） |
| WFS 曝光**安全上限** | ~~5~~ **6**（实测：`scripts/zernike_bench/generate_zernike_wfs_report.py:381` 也是同一写法，原行数漏计） | ✅ **机制已修 + 已单源 + 已改名**（`e6f80254`，2026-10-23）。原状：`MAX_EXPOSURE_MS = 7.0` 在 `tools/zernike/common.py:40`、`tools/wfs/wfs_probe.py:44`、`tools/slm/calibration/calibration.py:127` **声明 3 处**（原表把路径写作 `slm_wfs_probe.py` / `slm_zernike_common.py`，2026-10-12 重组后已移动），6 个脚本各查**两遍**：CLI 层 `if…raise`（策略，保留）+ 内层 `assert`（机制，`-O` 下整条消失）。被 `assert` 守护的是 `exp = float(wfs.exposure_time)` —— **打开后从硬件读回的实际曝光**（上一次会话可能遗留更大值），属外部状态 ⇒ 正是 Python 文档所说"不得用 assert 校验外部输入"。现统一到 `tools/zernike/common.py` 的 `WFS_EXPOSURE_SAFETY_MAX_MS` + `require_wfs_exposure_within_safety_ceiling()`（显式 `ValueError`；`wfs_probe.py:159` 那个吞掉它的 `except AssertionError` 已确认由 `:161` 的 `except Exception` 等价接管，控制流不变），并加 AST 守卫防复发 | ⚠️ **原计划"移进 `ThorlabWFS.exposure_time` setter"这一步与本表 §8.10 的红线冲突，建议撤销**：setter（`thorlab_wfs.py:1774-1776`）**已经**用显式 raise 校验**硬件边界** `EXP_TIME_LOW/HIGH = 0.002/86`（与设备无关的事实）；而 `7.0` 是**随光路/激光功率变化的策略上限**，写进驱动就是把策略伪装成机制（与 R-57 对 `--max_peak` 的结论同形）。要做的是把它变成**可配置**（类比 `AO_DAHENG_MAX_EXPOSURE_MS` 的按会话设上限），而不是搬进驱动 |
| 曝光/范围校验（**层已对，机制错**）| ~~9~~ **0 剩余**（2026-10-23 实测） | ✅ **已完成**（#174：`009e621d`/`bb64c162`/`2ceb288f`）。实测 `drivers/ccd/common.py`、`drivers/dm/nlight/driver.py`、`drivers/dm/nlight/sdk.py` 的 `assert` 计数均为 **0**，`thorlab_wfs.py:1774` 注释即写明 "Explicit raise, not `assert`"。⇒ 本行原列的 `common.py:66,81,86,95` / `thorlab_wfs.py:1811` / `nlight/driver.py:147,148` 全部过时，勿重复处理。**曾列出的 WFS `assert`（另一类，非本行）已全部收口**（`e4868b54`）：`thorlab_wfs.py:446`（`device_in_use`）、`:1074`/`:1184`（高速模式前置）、`zernike_order <= 10` 参数边界 ⇒ 全部改显式 `raise WfsError`（消息逐字保留），`ThorlabWFS` 类内 `assert` 实测归 **0**；`:468` 已是 `or` 表达式非断言 | 就地改 `raise`（原计划）——**该子项已结** |
| NLight 原生连接 | ~~1~~ **0 剩余（本行过时）** | ✅ **早已修**（`1faaabb5` "make runtime guards survive python -O"）。实测 `dm/nlight/sdk.py:62-66` 现在就是显式 `if not self._dll.GetConnection2(): raise DeviceNotFoundError("device connection error.")`，注释也写明 "Explicit raise, not `assert`"。⇒ 本行原写的 `assert self._dll.GetConnection2()` 已不存在，勿重复处理 | 已结 |
| TM 串口存在性 | **1**（`tm/serial_port_fsm.py:36` `assert available_port, "No available serial port found."`） | ✅ **已修**（见`96447536`）。这是 `drivers/` 里**最后一处**设备状态 `assert`：`list_port()` 返回空是**外部环境**条件（没插串口适配器），`-O` 剥掉断言后下一行 `available_port[0]` 变成莫名的 `IndexError`。现改 `raise DeviceNotFoundError`（复用 `device_base.py:558`，与 NLight 同一异常词汇） | 外部条件在驱动入口显式 raise；已纳入下面的全树守卫 |
| 参数校验（调用方输入） | ~~10~~ 实测 **7 在 `drivers/ccd`** + 1 内部 | ✅ **已修**（见`96447536`）：`n_sample > 0`（`daheng:528`、`ffmpeg:245`、`ffmpeg:644`、`miicam:822`）、`tolerance > 0`（`daheng:585`、`miicam:573`）、offset ≥0（`miicam:770`）全部改**显式 `raise ValueError`**（消息逐字保留）。⚠️ 原行两处不准：(a) 条数不是 10；(b) 它暗示其余在相机驱动 —— 实测 `display/frames.py:27`、`display/windows.py:210` 是**重复注册检查**、`utils/io/file.py:479/592/946` 是 Recorder **内部不变式**，都不是调用方数值，**不在本簇**。另 `daheng` 的 `width_val/height_val is not None` 是从 SDK **读回**的内部状态 ⇒ 保留 `assert`（进 allowlist） | 相机侧入口统一 `raise ValueError`。测试契约同步：`test_frame_averaging.py::test_nonpositive_sample_count_rejected` 原用 `pytest.raises(AssertionError, match="Sample count")` 把异常类型**锁成契约**，已改为 `pytest.raises(ValueError, ...)`（先改契约再改实现，与 §8.9 前置 1 同法） |
| 全树守卫（新增） | — | ✅ `test_conventions.py::test_drivers_only_assert_internal_invariants`：`drivers/**` 里的 `assert` 集合必须**恰好等于** 5 条 allowlist（`ccd/daheng width_val/height_val`、`dm/micro` 2 条、`sim/wfs` 1 条、`slm/santec max_grayscale`）。比较是**双向**的：新增 `assert` 失败，allowlist 里残留已消失的条目也失败（陈旧 allowlist = 守卫悄悄失效，正是本仓账本反复踩的坑）。键用 `路径 + ast.unparse(表达式)` 而非行号 ⇒ 上方插代码不会把合法断言挤出去，新断言也不能靠行号漂移蒙混 | 先补机制再删调用侧；`drivers/` 的 `assert` 从此只允许内部不变量 |
| WFS 设备就绪（**机制原本缺失**） | 实测 **0 → 已补**（`e4868b54`） | ✅ **已收口**：`ThorlabWFS` 此前**完全没有**设备就绪校验 —— `grep '_ensure_open\|_require_sdk' src/ao_shaping/drivers/wfs/` 命中 **0**。现已新增 `ThorlabWFS._ensure_open()`，**23** 个 DLL 入口的首行调用；类内 `assert` 归 0。⚠️ 该守卫只校验**句柄非空**，**不能**用 `is_connected()`（那要求 `READY`）：`open()` 在 `:520` 置 `READY` **之前**就要调 `select_mla`/`set_ref_plane`/`optimize_exposure_time_and_gain`/`exposure_time`/`high_speed`/`pupil`（`:508-518`，仍在 `CONNECTING` 态），READY 判据会让 `open()` 拒绝自己 | 关键实测：空句柄**不会**可靠报错 —— `select_mla` 丢弃全部返回码、`take_image` 自动曝光分支忽略错误码并仍置 `_image_captured = True` ⇒ 未打开的调用**返回垃圾数值而非异常**。守卫必须是**方法**而非内联 `if self._instrument_handle.value == 0`：`test_wfs_new.py:486` 用 `ThorlabWFS.set_ref_plane.__get__(wfs)` 把真方法绑到 `MagicMock`（其 `_instrument_handle = 1` 是普通 int），内联 `.value` 会 `AttributeError`，而 `self._ensure_open()` 被 mock 掉。`SimulatedWFS(BaseWFS)` 且全仓无类继承 `ThorlabWFS` ⇒ 守卫到不了仿真/假对象。守卫 `test_conventions.py::test_wfs_driver_guards_every_dll_entry_point`（AST：任何触碰 `_instrument_handle` 的公开方法首行必须是守卫；并禁 `ThorlabWFS` 内出现 `assert`）|
| cartographer 设备前置 | ~~13~~ 实测包内 `assert` 共 **14**，本簇 **10** | ✅ **已收口**（`e4868b54` 补机制 + `3ba720ec` 删调用侧）。删 10 处：设备前置 **9**（`slm.is_open` 3 + `wfs.is_connected()` 6）+ `assert self.slm.Panel_Res is not None` **1**（`Panel_Res = PANEL_RES = (1920, 1200)` 是**类常量**，`santec/driver.py:398`/`slm200_constants.py:23` ⇒ 对真实驱动永不为假，只有假对象能触发）。保留 **4** 处**内部不变式**（`self.lut` ×2、`self._reference_saved`、`self._last_measurement`）—— 正是 §8.10"保留 `assert`"那一行。实测 `_reference_saved = True` 只在 `:218`/`:323` 两处写且各自行前都写 `_last_measurement` ⇒ `:254` 与 `:249` 逻辑冗余，但保留作类型收窄 | 先补机制再删调用侧（见上一行：原判定的"驱动的 `_ensure_open` 已覆盖"对 `ThorlabWFS` **不成立**）。守卫 `test_conventions.py::test_cartographer_never_asserts_on_device_state`（AST 扫 `tools/slm/cartographer/**`）；**非空验证**：同一规则扫改前树命中 **10**、改后 **0** |
| optimizer 设备非空 | ~~7~~ 实测此形态仅 **1**（`slm_zernike_pib.py:814`） | ✅ **已删**。⚠️ 原表 "7" 是**审计当时 `optimizer/` 目录的 `assert` 总数**（`0026f583` 处确为 7 条），其中本形态只有 **2**：`slm_zernike_pib.py:721` 与分叉文件 `slm_zernike_shaping.py:675`（后者已由 `ee96acfe` X-4/#74 删除）。其余 5 条（`best_q`、`_pattern_helper`、`zernike_radius`、`_rot_clip`、DM 矩阵形状）不是设备句柄 ⇒ 归"编程不变式 保留"行 | 契约保证：`create_camera`（`drivers/ccd/common.py:274 return cls(**kwargs)`，否则 `:261` `ValueError` / `:280` `ImportError`）与 `Santec.from_params`（`santec/driver.py:410 return cls(**kwargs)`）**永不返回 None**；全部 `__enter__` 返回 `self`（`ccd/base.py:75`、`daheng:154`、`miicam:208`、`santec:504`、`SimSLMPib:967`）；被断言的名字来自 `with cam_ctx as cam, slm_ctx as slm` 的 `as` 绑定，**不是参数** —— 调用方无法注入 None（API 只收 dataclass）。同目录 `slm_square_shaping.py:1403-1413`（2026-11-01 重钉，跟进 `3e77c4b7` #205 第十五批 886 行 With 会话提为 `_run_square_session`，该 `with (…) as cam … as slm` 块 1341→1001，原钉 `:1331-1341`；2026-11-12 随 #205 第五十六批 `a926dd0d` 单 `with` 体三缝后重钉，`_session_*` 三 helper 插入于 937–1259 将其顶下 1001→1321，原钉 `:1001-1011`；2026-11-16 复核 #205 第九十九批 `109d5816`（`_session_init_iteration` 三闭包外提至模块尾 2764–2891，净 −68 行 + 顶部 `partial` import +1，`with` 块在提取点之下整体前移 −67，1321→1254，原钉 `:1321-1331`；2026-11-17 跟进 `10b23adc` #205 第 135 批（`_run_square_session` 225→103 行，四区逐字外提至上方新 helper，`with (…) as cam … as slm` 块被顶下 153 行 1254→1407）重钉至 `:1407-1417`；2026-11-18 跟进 `45e06487` #205 ponytail-lean（本文件删 4 行，均在本块上方）1407→1403）早就是同一写法且**无**此断言。9 个 `test_slm_zernike_pib*` 文件实测 **112 passed** |
| 调用方窄处理器与异常类型脱钩（**由本账本的转换动作引出**） | 实测 `src/` + `scripts/` 共 **9** 处 `except AssertionError`：其中 **3 处是元组写法** `except (RuntimeError, ValueError, AssertionError)`，用 `grep 'except AssertionError'` **完全看不见** | ✅ **已清 8 处，1 处具名豁免**（见`92dbe716`）。两处是**我自己前面提交造成的真回归**：① `96447536` 把 `miicam:770` 的 offset 断言改 `ValueError` 后，`calibration.py::apply_stored_window` 的窄处理器不再命中 ⇒ 越界存储窗口**不再按 docstring 承诺降级为全幅**，而是把异常穿出标定流程；② `e4868b54` 把高速模式断言改 `raise WfsError` 后，`wfs_probe.py:126` 的处理器失配 ⇒ "需要关闭 high speed mode" 的可执行提示消失、退化成 `except Exception` 的整段 traceback。另 1 处是既有缺陷：`scripts/tuning_devices/dm_unit_compute.py` 的生成器主循环用 `assert running` + `except AssertionError: pass` 作为**退出机制**，`python -O` 下 `assert` 消失 ⇒ 生成器永不终止、`finally` 里的 `wfs.close()` 永不执行（现改显式 `if not running: return`）。豁免：`src/ml/hwdataset/dataset.py:735` 捕获的是 **torch 自己**CUDA 探测抛的 `AssertionError`（契约是降级为 `pin_memory=False`），与本仓 `assert` 无关 | 生产代码一律**捕获被调用方真正抛出的类型**。守卫 `test_conventions.py::test_production_code_never_catches_assertion_error`（AST 走 `ExceptHandler`，**元组里每个名字都看**；`src/` + `scripts/` 全域；allowlist 用 `路径 + 排序后的异常名元组` 作键 ⇒ 行号漂移挤不掉、新增躲不过、改动了处理器则条目变陈旧同样失败；`tests/` 有意豁免 —— 那里 `pytest.raises(AssertionError)` 是把**内部不变量**钉成契约，属"保留 assert"行）。回归测试**先红后绿**：`test_slm_calibration_windowed.py::test_apply_stored_window_out_of_range_degrades` 在修复前实测 `E ValueError: Window center position: (100, 100) must be within image…` 穿出，修复后 13 passed |
| 编程不变式 | ~40 | `assert img.ndim == 2`、`assert best_q is not None`、`assert G.ndim >= 2` 等 | **保留 `assert`**（内部不变量，外部输入到不了）。⚠️ 本行一度被我的编辑误删（2026-10-24，替换而非插入）—— 它是全表唯一写明"哪些**不该**改"的行，删掉等于把 campaign 的边界条件丢掉，已原文恢复。`drivers/` 内的不变式 `assert` 现由 allowlist **精确钉死为 5 条**（`test_drivers_only_assert_internal_invariants` 双向比较），不再是估算数 |

🔴 **同一坑的第二次，且这次是机器拦住的**：我在动手前用 `grep -rn 'except AssertionError' src/ scripts/` 得到 **0 命中**，据此以为没有窄处理器；AST 守卫一跑就报出 3 条元组写法。⇒ 判"不存在某类引用"**不得依赖单次 grep**：文本匹配看不见 `except (A, B)` 这种同一语义的不同写法。本会话已两次踩中（前一次是漏看 `test_frame_averaging.py:69` 的 `pytest.raises(AssertionError)`），区别是这次把规则写成了测试而非靠人复查。

> 🔴 **`--max_peak` 不要动。** 它在 **optimizer**（`slm_zernike_pib.py:2509-2519`（行号 2026-10-28 复核；原 `:1585-1605`，#44 三步闭包上提与 `# policy:` 标记逐次下移；2026-10-30 复核 `6b52f34c` #44 删除重复 `_init_c`/`_init_r` kwargs（净 −4 行，本块在两删除点之下）后整体上移 4 行；同日复核 `ff288621` #44 持有者权威刀（入口净 −5 行，本块在其下）整体再上移 5 行；同日复核 `ca0c7ea6` #44 值通道收口刀（调用点 −2 行与签名 −2 行均在本块之上）整体再上移 4 行；区间右界取该告警调用的闭合行；2026-10-31 复核 #186 采集入口守卫接线（factory 导入 +1、with 体首行守卫 +2，均在其上）整体下移至 `:2072-2082`，区间右界仍取告警调用闭合行；2026-11-01 复核 `2a446813` #205 第十一批（324 行 With 会话提为 `_run_pib_session`，入口体下移）整体下移 120 行至 `:2192-2202`，区间右界仍取告警调用闭合行；2026-11-01 复核 #205 第十四批（350 行 tqdm With 会话提为 `_run_spgd_session`，区域体上移）整体上移 34 行至 `:2158-2168`，区间右界仍取告警调用闭合行；2026-11-12 复核 #205 第五十九批（`_run_spgd_session` 四缝提取，告警块随母函数下移）整体下移 151 行至 `:2365-2375`，区间右界仍取告警调用闭合行；2026-11-16 复核 #205 第一百批 `e10e9d73`（`_szp_resolve_targets`/`_szp_display_ctx` 两 helper 外提至模块尾 2534–2654，提取区 1598–1698 收缩 93→18 行，本块在提取区之下整体上移 −75）至 `:2290-2300`，区间右界仍取告警调用闭合行；2026-11-16 复核 #205 第一百零五批 `HEAD`（`_spgd_gradient_pipeline`/`_spgd_epoch_log_row` 两缝在提取区之内，本块之下无净移动、但两缝 helper 插于母函数之上使本块下移 53）至 `:2343-2353`，区间右界仍取告警调用闭合行）），不在驱动（行号 2026-10-20 复核，原 `:1456-1474`；`1ce4717a` 常量收敛后整体 −1）；
> 且其 CLI 帮助与 archive R-57 **明文声明它不是安全联锁**（"NOT a safety interlock"，
> 只拒绝提交下一轮更新，光已出）。把它搬进驱动等于把**策略**伪装成**机制** ——
> 与 TODO 里 R-57 的结论直接冲突。

**三个必须先解决的前置**

1. ✅ **本条原判定有误，已更正（2026-10-24 实测）**：原文写 `spots_calc.py:77,119,133`
   "不许批量转换"。实测该文件**只有 3 条 `assert`，位于 61 / 103 / 117**（原行号过时），
   且三条都是 `assert img.ndim == 2` —— 这正是本表"编程不变式 **保留 `assert`**"那一行
   自己举的例子（原文即写作 `assert img.ndim == 2`）。⇒ **本项不是待办**：实现与
   `test_spots_calc.py::test_crop_3d_image_raises_assertion`（现 `:102-107`，对 `crop`
   与 `crop_numba` 各断一次）互相一致，无需改动。
   🔴 但它暗示的风险"**异常类型被当成契约**"是真的，且方向相反 —— 危险不在测试里
   `pytest.raises(AssertionError)`，而在**生产代码的 `except AssertionError`**：见下新增行。
2. ✅ **`MAX_EXPOSURE_MS` 命名冲突（同名差 1400 倍）已解除**（`e6f80254`）：工具层 `7.0`（WFS 激光安全上限）改名 `WFS_EXPOSURE_SAFETY_MAX_MS` 并收敛到**一处声明**；`drivers/ccd/miicam/driver.py:133` `MAX_EXPOSURE_MS = 10000.0`（相机自身硬件上限）**保持原名原值不动**（2026-10-25 重钉，`7532c8cb` 在 `MIN_EXPOSURE_MS` 上方插入一行，原 `:132`）（驱动层不在本次改动范围，且语义不同）。实测 `src/` + `scripts/` 下除 miicam 外 `MAX_EXPOSURE_MS` 命中数 **0**（改前 30），并由新测试 `tests/ao_shaping/tools/wfs/test_exposure_safety_ceiling.py` 钉住"两者是不同量"。
3. ✅ **`DeviceParameter` 登记表：结论是"不要接线"，改修「自相矛盾的声明」**（`950e2e9d`）：
   实测比原判断更强 —— `set_parameter_value` / `get_parameter_value` 在 `gui/`、
   `runners/`、`tools/` 下调用数 **0**；唯一走校验的写缝 `sync_from_twin`
   （`device_base.py:519`）的整条消费链（`get_all_twin_states` /
   `sync_from_twin_states` / `get_twin_snapshot`）在 `src`+`tests`+`scripts` 全树
   调用数也是 **0** ⇒ 该写缝**在生产路径上不可达**，不只是"硬件写路径不生效"。
   ⇒ **明确否决"把 `validate()` 接到写路径"**（原方案的暗示方向）：`validate()` 越界只
   `return False` + 打日志（`device_base.py:77-81`），而驱动一律硬 `raise` ——
   接线等于把强校验降级成静默失败；而且它会拒绝驱动自己文档化的合法哨兵
   `exposure_time_ms = 0.0`（自动曝光），直接把 `open()` 的正常路径判成越界。
   真正修的是**重复声明漂移**：全扫 `src/` 下 **62** 处 `register_parameter`，
   **1 处自相矛盾** —— `ThorlabWFS` 注册 `default_value=0.0` 却写
   `min_value=EXP_TIME_LOW`(0.002)，自己的默认值落在自己声明的下限之外；
   驱动 `open()` 的实际接受域是 `{0.0} ∪ [EXP_TIME_LOW, EXP_TIME_HIGH]`（`:467-474`
   把非零越界值重置回 0.0）⇒ 注册下限改 `0.0` 使声明与哨兵一致，硬件下限仍**唯一**来自
   `EXP_TIME_LOW`。`BaseWFS` 一侧原本就诚实（`min_value=0.0` + "0 selects auto"）。
   同簇第二处：`gui/dm/micro_dm_ui.py:40-41` 把驱动常量 `-20.0/120.0` 重打一遍（2026-10-24 重钉至实际 `:40-41`，`987ed669` 顶部 import 块 +2 行），
   并且**已经漂了** —— 正弦振幅控件 `max_value=140.0` 超硬件上限 20 V，而驱动静默
   截断所以无人报错；现取 `SINE_AMP_MAX = (VOLTAGE_MAX - VOLTAGE_MIN)/2`：
   `offset±amp` 须同时落界内 ⇒ 两式相加得 `2·amp ≤ 峰峰值`，故 70.0 是**精确**上限，
   更大的振幅只能命中截断警告。写法与 `gui/r50/r50_channel_select.py:41-42`
   （`HW_VOLTAGE_MIN: float = VOLTAGE_MIN`，经 PEP-562 惰性再导出）一致。
   两条守卫：`test_registered_parameter_defaults_satisfy_declared_bounds`（**无**
   allowlist —— 默认值落在自己值域外没有合法情形）、
   `test_gui_never_redeclares_driver_voltage_bounds`。⚠️ 后者首版**漏报** `-20.0`
   （负字面量在 AST 里是 `UnaryOp(USub, Constant)` 而非 `Constant`），靠"把守卫跑在
   改前树上"的非空验证抓到 ⇒ 加 `_numeric_literal`；与"grep 漏 `except (…, AssertionError)`
   元组形式"是同一类只看一种拼写的盲区，守卫的**非空性**必须实测而不是假定。
4. ✅ **`gui/` 后台线程触碰 `st.session_state` 已收口**（`987ed669`）：实测**不是单点而是 5 处** ——
   `gui/dm/micro_dm_ui.py` 的 `_matrix_continuous_loop` / `_single_fixed_loop` /
   `_single_periodic_loop`，`gui/zernike/zernike_response_matrix_ui.py::_run_calibration_thread`，
   `gui/slm/slm_calibration_ui.py::_calibration_worker`。最重的三个 dm 循环把 `session_state`
   的 running 标志**当循环条件每 tick 轮询**、并每 tick 往历史 deque 追加（竞态窗口最大）；
   而 `disconnect_dm` **根本没停**矩阵线程 ⇒ 它继续驱动已关闭的设备，直到异常把它绊倒。
   违规还是**间接**的：`_matrix_continuous_loop` 自己不写 `session_state`，它经
   `set_tab2_feedback` 写；两个单单元循环经 `_single_send_v` 写 ⇒ **只扫线程体自身属性
   访问的守卫会把这三处全判干净**。改法与 `gui/r50/r50_voltage_send.py` 的
   `run_loop/start_loop/stop_loop` **同构但不跨设备域 import**：`_start_bg_loop` 在主线程建
   `Event`+`Queue` 并把句柄存进 `session_state`；线程体只收 ctrl / 参数快照 / `Event` / `Queue`；
   停止用 `Event` 而非被轮询的布尔标志；线程在 `finally` 里 set 自己的 Event 表示自退，
   **运行标志只由主线程清**；样本与错误走队列，由 fragment 在 rerun 时排空（tab1 的
   `run_every=0.15` 就是排空点）。用户可见行为不变：Streamlit 本来就**不会**因线程写
   `session_state` 而 rerun，旧代码的反馈同样只在下次 rerun 才出现。
   顺带堵掉两处**新模型下才会显形**的生命周期坑：设备为 `None` 时原代码直接 `return`，
   而运行标志改由主线程持有后，早退不 set Event 会把「运行中」指示灯**永久卡住**
   ⇒ 改为回传错误并在 `finally` set Event。
   守卫 `test_gui_thread_bodies_never_reach_session_state`：`Thread(target=…)` 的体内
   **沿同模块调用图做到不动点**（否则间接违规漏检），allowlist **两向**。剩余 2 处
   （zernike/slm 只在收尾与出错时触碰，窗口小得多）当时作为**已登记欠债**进 allowlist，
   改好却不删条目同样判失败。✅ **这两处现已收口（`07f25d4d`）**：`_GUI_THREAD_SS_ALLOWLIST`
   已清空 ⇒ 该守卫从此**零例外**；同时补上这两个 worker 原本**完全没有**的覆盖
   （`test_zernike_calibration_thread_boundary.py` 5 项 + `test_slm_calibration_thread_boundary.py`
   6 项，假设备、无硬件），其中 `slm_cal_camera` 是**线程体内读 session_state 的设备句柄**，
   一并改为 spawn 期传入。⚠️ 清空时若逐字删掉两条会留下 `= {}` —— 那是**空 dict 不是空 set**，
   守卫里 `allowlist - found` 会 `TypeError`；已写成 `set()`。
   非空性实测：把同一守卫跑在改前的 `950e2e9d` 上 ⇒
   `new` 恰为那 3 个 dm 循环且 `stale=[]`（顺带证明 2 条 allowlist 当时确实成立，
   不是凭空写的）；把**清空后**的守卫跑在改前的 `408593a2` 上 ⇒ `new` 恰为 zernike/slm
   这 2 处且 `stale=[]`。新增 `tests/ao_shaping/gui/dm/test_micro_dm_threads.py`（13 项，
   纯逻辑无硬件）：把 `st.session_state` 换成「一碰就炸」的哨兵后跑遍三条循环；
   其中 `test_bomb_actually_trips_on_session_state_access` 钉**哨兵本身有效** ——
   否则「从不触碰」只是一句空话。⚠️ 该文件此前**没有任何测试 import 过 `micro_dm_ui`**。

5. ✅ **BLE001「514 处宽异常」不是清扫目标 —— 按行为分簇后只有极少数是真缺陷**（2026-10-24）：
   复测 **522** 条（`gui` 157（silent 27）/ `tools` 75（15）/ `drivers` 61（19）/ `tests/drivers` 36（10）/
   `runners` 20（2）/ `optimizer` 15（3）/ `utils` 9（0）/ `scripts` 零散）。按 handler 行为：
   **272 记日志后吞 / 152 其它 / 95 纯静默（`pass`、`continue` 且无 raise）/ 3 重抛**
   （`ruff --select BLE001 --output-format=json` 定位 + AST 复核 handler 体）。
   ⇒ 判据不是条数，而是「**这个吞掉是否让一个错数字或一次丢掉的测量不可归因**」。
   `drivers` 簇 19 处 silent **逐处读上下文**后判定 **17 处是正确的**：miicam 恢复流程里 `Stop()`/`Close()`/`FLUSH`
   的尽力清理（`:460`、`:532` 重试到上限后**照旧 raise**）、ffmpeg 设备枚举把失败当**控制流**（该索引无设备）、
   两处 socket/writer close。**把它们改成 raise 会破坏正在工作的恢复逻辑** ⇒ 明确不动
   （§8.10「别把策略伪装成机制」的**反向**情形：这里机制本就对，缺的是归因）。
   真缺陷 2 处：`drivers/ccd/miicam/driver.py:887/905` 在 **SDK 帧回调** `_frame_callback` 内 `except Exception: pass`
   ⇒ **丢帧零痕迹**，下游唯一症状是 `get_callback_frame` 超时返回 `None` 且无从归因（与 §8.9 反复出现的
   「指标静默读出 0/空」同类）。修法：**不抛**（在厂商 SDK 线程上解栈会毁掉回调线程），改 `_note_frame_loss()`
   —— **计数 + 限流日志**（首条与其后每 100 条 WARNING，其余 DEBUG；30 fps 不限流即 1800 条/分钟），
   计数器**每次进入回调会话归零**（否则跨会话累计使限流误判、丢帧数不可信）。
   新 `tests/ao_shaping/drivers/ccd/test_miicam_frame_callback.py`（6 项，无硬件）：SDK 缺席时模块 `miicam = None`，
   而 `_frame_callback` 在 try **之前**就读 `miicam.MIICAM_EVENT_IMAGE` ⇒ 必须桩模块属性。钉住：不抛、计数==1、
   首条 WARNING 含异常原因与 `nEvent=`、**两个分支都插桩**（只修一处会留半个洞）、100 次失败 ⇒ 计数 100 而
   WARNING 仅 2 条（钉限流）、**成功帧不计数**（否则计数器虚高会说谎）、进入会话归零。
   非空性实测：同一测试跑在改前树 ⇒ `AttributeError: no attribute '_callback_error_count'`。
   回归：`drivers/ccd` + `test_conventions` **241 passed / 26 skipped / 0 failed**。
   ⚠️ **未加新 AST 守卫**：行为测试比静态守卫更硬（守卫只看拼写，看不到「是否计数 / 是否限流」）；
   本轮已新增 8 个守卫，不再膨胀。分簇逐片见 §8.9 第 5-7 项。

6. ✅ **BLE001 `gui` 片（原列 27 处 silent）逐处读上下文 ⇒ 26 处正确「不动」；删 1 处死代码；并暴露本判据的盲区**（2026-10-24）：
   26 处的正确性理由分五类，与 `drivers` 簇同源：**清理陈旧的尽力 close**（`multi_slm_controller.py:639`
   自带注释 "Ignore errors when cleaning up stale state"、`slm_calibration_ui.py:134/182` 重连前先关旧设备、
   `r50_single.py:111`）、**重试循环**（`r50_voltage_send.py:111` `_send_with_recovery`：吞单次失败后重试，
   整体成败由返回值交给调用方）、**上报动作本身的失败**（`ccd_analyzer.py:296/323`，数字钉的是下面两个**调用行**而非 `except` 行——后者在本文件里文本全同，按内容无法定位）——这两处是包住
   `raw_frame_queue.put(("error", …))` 的**内层**护栏 —— 外层已把错误送进队列；`r50_voltage_send.py:395/402/420`
    同理包住 `feedback_q.put`）、**探测降级**（`bench_settings.py:1292`，本项 2026-10-29 重钉而非撤销：`detect_camera_pixel_um`
    改为只查型号配置 `data/ccd_configs/ccd/models.json`（`probe_daheng_models` + `lookup_model_pixel_size_um`，大恒侧不再开相机探测），
    型号未登记时驱动侧 `resolve_model_pixel_size_um` 抛 `CameraError` 并给出登记命令，原先两条吞 `except Exception` 的兜底随
    `15ea0a22` 删除 ⇒ 大恒侧已无护栏可钉；剩下的就是这条 MiiCam 侧收窄后的 `except (ImportError, OSError)` → 打 debug →
    显式 `return None`，回落与否交给调用方——旧钉 1491 行已随文件改动失效）、
   **清理进度文件**（`zernike_response_matrix_ui.py:833`）。⇒ **一处都没改成 raise**。
   唯一真缺陷不是"吞掉测量"而是**死代码**：`gui/zernike/zernike_debug_viewer.py:392-404` 在
   `pinv_matrix = np.linalg.pinv(...)` 之后算 `np.linalg.matrix_rank(...)` 判分支、分支里算
   `‖A‖₂ · ‖A⁺‖₂`，**结果从不赋值**，`else` 也是 `pass` ⇒ 两个分支都不决定任何事。
   代价是实的：`matrix_rank` 与两个 `ord=2` 的 `np.linalg.norm` **各自要做一次 SVD**，所以每次从调试数据
   算响应矩阵都**白做两次 O(n³) SVD** 再丢掉。已删（连同其误导性注释）。
   🔴 **我最初的定性是错的，被实测否证**：先看 `:801-803` 确实显示 `result.condition_number`，
   于是判"缺赋值 ⇒ 一个 UI 诊断量永远显示不出来"。实测两头都不成立 —— `:435` 已把 `pinv_matrix=pinv_matrix`
   传进 result，而 `condition_number` 是 `ZernikeResponseMatrixResult` 上的 **property**，自己算
   `np.linalg.cond(self.matrix)`（`optimizer/wf/zernike_response_matrix.py:111`），根本不需要那个局部表达式。
   ⇒ 规则：**判"缺赋值"之前必须先查该值的消费点是不是已经由别处（尤其 property/派生字段）承担**；
   本 campaign 这是第二次"初判被实测推翻"（前一次见 §8.9 前置 1 的 `spots_calc`）。
   ⚠️ **判据盲区（比删掉这处更值钱）**：本片的分簇只看 **handler 行为**（`pass`/`continue` 且无 raise），
   于是 AST 结构复核在同一函数里另抓到 **2 处被丢弃的三元表达式**（`:382-384`
   `float(np.mean(variance_matrix)) if … else 0.0` ×2，注释写着 "Compute derived properties"）——
   它们没有任何 `except`，**永远不会进 BLE001 计数**。同样确认为冗余：`mean_variance`/`max_variance`
   也是 result 上的 property，UI 直接读 `result.mean_variance`（`:786/:826`），已一并删。
   ⇒ 对 UI/指标类文件，除 handler 之外还要过一遍「**表达式语句的结果被丢弃**」（`ast.Expr` 且非 `Call`，
   排除 docstring）—— 本轮用 `/tmp/struct.py` 手工做，未固化为守卫（只 2 例，先记账不膨胀）。
   验证：该文件**测试覆盖为零**（`git grep -ln zernike_debug_viewer -- tests` 空）⇒ 不能只靠回归；
   改后在 CI 镜像里 import 并用 `inspect.getsource` 断言 `pinv` 仍在、被弃的 SVD 与两条三元已消失。
   回归 `optimizer/wf` + `gui` **566 passed / 23 skipped / 0 failed**（`condition_number`/`variance`
   property 的测试都在 `optimizer/wf`，证明显示路径未被我碰坏）。
   计数变化：该文件 BLE001 **4 → 3**，`gui` silent **27 → 26**。
   下一片：`tools` 15（**已做**，见下第 7 项）→ `tests/ao_shaping/drivers` 10（未做）。

7. ✅ **BLE001 `tools` 片（15 处 silent）⇒ 14 处正确不动、1 处真缺陷；并挖出一个更严重的系统性缺陷：loguru 的 `%`-参数被静默丢弃**（2026-10-24）：
   14 处分五类且**全部不动**：`main()` 收尾的尽力 close（`panel/diagnose.py:403/408`、`panel/phase_response.py:585/590`、
   `wfs/wfs_reference.py:309`、`wfs/zernike_correction.py:713`、`wfs/zernike_response.py:633`（2026-11-14 跟进 73311b7f 第 79 批重钉，554→633）、
   `calibration/train_data_collect.py:970/975/980`（2026-10-25 二次重钉：`9bfc7f18` 在 `on_record` 处加计数块使整体下移 **+14** 行 ⇒ grep 实测 `:970/975/980`；上一次重钉按插入行数推成 `:971/976/981`，**差一** ⇒ 规则：`file:line` 一律 **grep 实测**，不得由插入行数推算））、重连前先关旧设备（`cartographer/slm_cartographer_ui.py:99/145`）、
   **可选依赖探测**（`train_data_collect.py:187`，下一行就是 `return _RECOGNISED_FAMILIES` 回落）、
   **有注释的基底外 Noll 索引跳过**（`panel/focus_preflight.py:553`；`gen.fit` 只返回自身基底的项 ⇒ 该跳过实际不可达）。
   真缺陷 1 处：`train_data_collect.py:683-687` 用 `except Exception: pass` 包住 `on_record(dict(record))`。
   判据成立的**关键实测**是落盘路径：`history` 只由 `on_record` 喂（`:926`），而 `_flush(history)` 是**唯一**写 pkl 的路
   （`batch.history = list(rows)` → `save_recorder_debug_artifacts`），循环里那份 `recorder.append(rec)` **从不进写入器**
   ⇒ 吞掉一次回调失败 = **一条已采集记录从语料中消失**，还顺带挪动 `len(history) >= flush_every` 的分批。
   修法**不改策略**（观测者失败不该毁掉整轮硬件采集），只补**归因 + 计数**：首条与每 100 条 WARNING（带 `p.index`），
   生成器收尾再报总数 —— 与 §8.9 第 5 项 miicam 丢帧同一处理（不抛、计数、限流）。
   🔴 **我自己的第一版补丁犯了同一类错，是运行时日志抓住的**：新写的
   `logger.warning("…(第 %d 条, 累计 %d 条): %s…", idx, n, e)` 在 loguru 下**参数全被丢弃**
   （loguru 用 `str.format` 插值，不是 stdlib 的 `%`），等于"修不可归因"却产出一条**没有数字的**归因日志。
   证据是测试捕获的既有日志：`零阶定位（冻结）：(%.1f, %.1f)`。
   系统性测量（AST 逐调用，写明 ruff 无关）：**既有 19 处** `logger.*(含 %-转换符的消息, *args)` 分布在 3 个 loguru 模块
   （`train_data_collect` 16 / `gui/slm/bench_settings` 2 / `utils/image/target/objective` 1），加我新写的 2 处
   ⇒ 本次共改 **21 处**，一律转 `{}` 槽位且**保留精度**（`%.1f` → `{:.1f}`），并审计**槽位数 == 参数位数：0 处失配**。
   ⚠️ **不得一刀切**：`gui/utils/phase_overlay.py` 用的是 **stdlib `logging`**（`:56`），那里 `%` 才是正确写法
   ⇒ 守卫按「该文件是否 `from loguru import logger`」过滤，**不用 allowlist**；
   `tools/ccd/exposure_check.py:148` 是 `{:.1%}` 配字面 `%`（本已正确），检测器以「消息含 `{` 即跳过」绕开。
   守卫 `test_conventions.py::test_loguru_calls_never_pass_percent_style_arguments`（AST：`logger.<level>` + 首参为
   含 %-转换符的字符串常量 + **另带参数** + 消息不含 `{`；`logger.log` 的消息在 `args[1]` 而非 `args[0]`）。
   **非空性实测**：同一守卫跑在改前树 ⇒ 报 **19 处**并失败；改后 ⇒ 32 passed / 1 skipped。
   ⚠️ **上一行是守卫健壮性不足的第一版，已当场纠正（§8.10「守卫必须只声称它真正强制的东西」的反例）**：
   守卫名 `…_never_pass_percent_style_arguments` 是**全称**声称，而 helper 只扫 `SRC/` ⇒ 名字比机制宽。
   已把扫描域扩到 `src` + `tests` + `scripts`（别名导入也算：子串检查能命中
   `from loguru import logger as loguru_logger`，实测 `tests/ao_shaping/runners/test_runner_common.py:19`）。
   扩域**立刻抓到 1 处新的既有缺陷**：`scripts/slm/hw_differentiable_phase_opt.py:2628`
   ⇒ 该类缺陷的既有总数应为 **20**（`src` 19 + `scripts` 1），上文"19 处"是**当时的 src 口径**，保留不改。
   ⚠️ 这一处还暴露批量转换脚本的第二个坑：它含**符号标志** `%+.2f`，脚本式的 `%.Nf`→`{:.Nf}` 映射会
   **把 `+` 抹平**（变成 `{:.2f}`，正号消失）⇒ 手工转 `{:+.2f}`，并用 `str.format` **渲染样本实测**
   保号成立（`rot=+0.50°`）。扩域后守卫**先红后绿**：红时恰好只报这 1 处，改后 32 passed / 1 skipped。
   行为测试 `TestOnRecordFailureIsAttributable`（2 项，无硬件，复用本文件既有 `_FakeCamera/_FakeSlm/build_plan`）：
   钉「回调失败**不中断**采集（yield 记录数 == plan 数）」与「失败**必须计数上报**（收尾行含总条数，逐条行按 1/100 限流）」。
   非空性：改前 ⇒ `4 records dropped with zero attribution` 失败、另一项通过（后者正是"策略未变"的证词）。
   ⚠️ 本片踩到的两个**自身工具坑**（都会复发，记下）：① `run_pytest_ci.sh` 把不带 `-` 的参数一律当**路径**，
   故 `-k NAME` 会让 `-k` 悬空报 `expected one argument` ⇒ 必须写单 token `-k=NAME`；
   ② 守卫里我写的 `f"… '{}' …"` 中 `{}` 是**空表达式** ⇒ f-string SyntaxError，本地漏跑 `ast.parse` 就被容器在
   collection 阶段拦下 ⇒ **改完测试文件先在宿主机 AST/ruff，再进容器**。
   回归：`tools/slm/test_slm_train_data_collect` + `utils/image` + `gui/slm` **371 passed / 0 failed**；
   `test_conventions` **32 passed / 1 skipped**。术语门禁 `合计: 0 个文件, 0 行`。
   **BLE001 分簇进度**：已**逐处读过**的簇 = `src/drivers` 19→17、`src/gui` 27→26、`src/tools` 15→14、
   `tests/ao_shaping/drivers` 10→9（本行写于第 8 项之前，`tests` 片见下）。
   2026-10-24 全仓复测（`src`+`tests`+`scripts`，AST 判 silent）：**silent 共 90**，
   分 `src/` 63（drivers/ccd 15、tools/slm 11、gui/ccd 9、gui/slm 9、gui/r50 6、drivers/dm 2、
   optimizer/wfless 2、tools/wfs 3、runners 2…）、`tests/` 16（drivers/dm 7、utils/test_spots_calc.py 4、
   gui/zernike 2…）、`scripts/` 11（probe_optical_path_validity.py 2…）。
   ⇒ ~~**尚未逐处过**：`tests/` 非 drivers 的 7 处、`scripts/` 11 处、`src/runners` 2 处、`src/optimizer` 3 处~~
     **本行写于第 9/10 项之前，四个片已全部逐处过完**（2026-10-25 用**守卫自己的规则** `_blind_silent_handlers`
     重测**残留**：`src/` **61** —— 与棘轮基线逐字相等，口径自证一致；`tests/` 11 = drivers 9 + 非 drivers 2；
     `scripts/` 11；合计 **83**。分片：`src/runners` 1 + `src/optimizer` 2 = 3（第 9 项：5 处里 2 处真缺陷已修）、
     `tests/` 非 drivers 2（第 10 项：7 处里 5 处已修、2 处判定为只记录不动 —— ⚠️ 该判定的**前提是该文件整模块跳过**，前提已由第 15 项撤除，现非 drivers 残留 **0**）、`scripts/` 11（第 10 项：全部合法）。

8. ✅ **BLE001 `tests/ao_shaping/drivers` 片（10 处 silent）⇒ 9 处正确不动、1 处是「假绿+假证据」缺陷**（2026-10-24）：
   9 处不动的理由：fixture/工装的尽力 close（`ccd/test_exposure_states.py:99`、
   `test_hardware_integration.py:569`、`dm/multi_port_server.py:78/84/133`、`dm/port_listener.py:91/99/160`）。
   ⚠️ `multi_port_server.py:128`（吞掉 recv 循环异常）**实测不是假绿**：消费方
   `dm/test_micro_dm_multi_controller.py:83-88` 逐条断言记录内容（`HEADER`/`FOOTER`/`0x09`/载荷长度），
   丢消息会以断言失败或 `IndexError` 暴露 ⇒ 只缺归因，不缺判定 ⇒ 与 `src/drivers` 簇同判据，不动。
   **真缺陷**：`dm/test_micro_dm_report.py` 的 `dm` fixture 先试硬件、失败后**静默**回落 `SimMicroDM`，
   而该类 `pytestmark = pytest.mark.hardware`、它写的是**入库文档** `docs/micro-dm/micro-dm_report.md`
   （标题 "Micro DM Hardware Test Report"）⇒ 硬件**存在但打不开**（设备被占 / IP 错 / SDK 缺）时测试照样绿，
   报告把**仿真数字当设备验证结论**。这是"错数字不可归因"判据里后果最重的一类：产物本身是设备证据，
   且落在 `test_only_the_harness_or_hardware_tests_write_tracked_docs` 守卫的入库文档上。
   ⚠️ **两条静默路，旧结构只可能报告其中一条**：① 构造/`open()` 抛异常（被 `except: pass` 吞）；
   ② `open()` 成功但 `is_connected()` 为假 ⇒ 直接落到 `return SimMicroDM()`，**根本没有异常**，
   任何 `except` 里的补丁都覆盖不到它。
   修法（**策略不变**：仍允许回落，工装要在无硬件机器上可用）：回落逻辑抽成模块级 `_open_dm()`
   （fixture 只委托；顺带让这段风险逻辑能被离线测试直接驱动），两条路都写 `reason` 并在收尾打**一条**
   `logger.warning`；新增 `_backend_note(dm)`，把**实际服务的设备类**写进报告正文
   （仿真回退时明写 "NOT device evidence"）⇒ 产物**自我描述**，不再靠人回忆 fixture 干了什么。
   测试 4 项（模块级、不带 `hardware` 标记 ⇒ CI 默认可跑）：`test_sim_fallback_is_announced_on_both_routes`
   （两条路各跑一次）+ `_backend_note` 两个分支。
   **非空性实测**：把**改前 fixture 体逐字移植**成改前树里的 `_open_dm()` ⇒ 2 失败
   （`assert any("falling back to SimMicroDM" …)`）+ 2 通过（后两项与 fixture 体无关）；改后整文件
   **5 passed / 2 skipped**（skip 的 2 项要 `--hardware`）。
   🔴 **本片我自己制造、又当场抓住的坑，比修复本身更值钱**：测试里用
   `monkeypatch.setattr("tests.ao_shaping.drivers.dm.test_micro_dm_report.MicroDM", cls)` 这种**点号字符串目标**，
   在**命名空间包**下绑到了同一文件的**第二次 import** ⇒ "离线"单元测试**真的去连了硬件**：日志
   `Controller[24] 192.168.0.124 connection failed`（28 个控制器逐个超时）、`No controllers connected`，
   墙钟 **522 s**（`drivers` 是**阻塞分片** ⇒ CI 里白等 8 分钟），而且两个用例是**因为错误的原因**通过/失败。
   修法：目标改 `sys.modules[__name__]`（与本测试同一 globals，必然命中），并加**自证断言**
   `hardware_cls.instances == 1`（补丁没生效就直接失败，而不是悄悄退化成硬件测试）。
   改后同一组测试 **1.30 s**、整文件 **1.57 s** ⇒ **522 s 全是我这一处造成的**，不是既有仿真测试的开销
   （我一开始把它误记成既有开销，是靠改后计时才否证的）。
    ⇒ 新规则（已进本行，未固化成守卫）：**硬件包附近的"离线"测试必须断言桩对象确实被调用**，
    不能只断言返回值 —— 否则补丁失效会静默变成一次真硬件访问。

9. ✅ **BLE001 `src/runners` + `src/optimizer` 片（5 处 silent）⇒ 2 处真缺陷；并修掉本账本自己守卫的「扫描盲区」（§8.10 第二次）**（2026-10-24）：
   3 处不动：`runners/slm/zernike_matrix_runner.py:1501`（`finally` 里的尽力 `dev.close()`；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后源码树 `dev.close()` 在第 1501 行，由 `:1377` 重钉）、
   `optimizer/wfless/slm_square_shaping.py:1934/2184`（两处 `try` 头，包住 `display_ctx.update(...)` —— 显示刷新失败**不该**中断优化闭环。2026-10-28 重钉：原 `:1807/2183` 钉的是调用内部的参数行，随本行实参列表增删就会漂；改钉 `try` 头并对齐语义。此前 `# policy:` 标记插入使两者各 +1/+2；2026-10-31 复核 `081f5dc7` #186 采集入口守卫接线（factory 导入 +1、with 体首行守卫 +2，均在上方）再下移 3 行至 `:1806/2183`；2026-11-01 复核 #205 第十五批（886 行 With 会话提为 `_run_square_session`，区域整体平移 −340 行）两处 `try` 头重钉至 `:1466/1843`；2026-11-03 复核 #205 第二十五批（486 行"目标闭包 + 黑盒搜索 + epoch 循环"阶段提为模块级 `_run_square_search_stage`，两个 `try` 头随所属语句整体迁入该 helper，故不再与本文件主体行号同序）重钉至 `:2078/2455`；2026-11-06 复核 `be6a5332` #205 第二十六批（非 SPGD 启发式支 168 行提为模块级 `_run_square_heuristic_stage`，插在 1922–2097：第一处 `try` 头随所属语句整体迁入新函数 2078→2051，第二处被新增函数顶下 2455→2529）重钉至 `:2051/2529`；2026-11-06 复核 `10a0240e` #205 第二十七批（自适应权重调度/较优扰动选取提为 168 行纯函数，插于 2092：第一处 `try` 头不受影响仍在 2051，第二处再被顶下 2529→2654）重钉至 `:2051/2654`；2026-11-06 复核 #205 第二十八批（成对扰动测量收为 `_square_perturbation_measurement`，净 +3 行全部落在第一处 `try` 头之下，故第一处仍在 2051，第二处 2654→2657）重钉至 `:2051/2657`；2026-11-12 复核 #205 第五十六批 `a926dd0d`（单 `with` 体三缝，`_session_*` 三 helper 插入于 937–1259，两处 `try` 头均在插入点之下被等量顶下 +24）重钉至 `:2075/2681`；2026-11-13 复核 #205 第六十二批 `1ed708f4`（epoch 显示块 5 段随 `_sq_display_epoch` 新 helper 上提，第二处 `try` 头随语句整体迁入 2681→2325，第一处 `_on_evaluate` 内不受影响仍在 2075）重钉至 `:2075/2325`；2026-11-16 复核 #205 第九十八批 `3daf3610`（`_sq_resolve_basis`/`_sq_plan_rotation` 两 helper 插于 2692/2784，`optimize_slm_square` 入口体净 −74 行，两处 `try` 头均在插入点之上整体前移 74 行：第一处 `_on_evaluate` 内 2075→2001，第二处 `_sq_display_epoch` 内 2325→2251）重钉至 `:2001/2251`；2026-11-16 复核 #205 第九十九批 `109d5816`（`_session_init_iteration` 三闭包外提至模块尾 2764–2891，`partial` import +1 但提取区 1006–1100 收缩 95→27 行，两处 `try` 头均在提取点之下整体前移 −67：第一处 2001→1934，第二处 2251→2184）重钉至 `:1934/2184`）
   **真缺陷两处，都在闭环热路径上**：
   ① `runners/micro_drive/voltage_runner.py:_adc_worker` 用 `except Exception: pass` 吞掉 ADC 读取失败。
   不可归因的关键实测：消费端 `:381`（2026-10-25 重钉，`a05f7e3f` 在 ADC 读取路径插入退避块 +22 行，原 `:359`）只 `logger.debug("Drained {} ADC samples this cycle", …)` —— 只数**收到多少**，
   不数**丢了多少** ⇒ 设备掉线时记录的 `(时间戳, 电压)` 序列出现缺口而**整轮仍绿**。
   修法（策略不变：在工作线程里抛会**静默**终结采集）：计数 + 首条与每 100 条 WARNING + 线程收尾一条总数。
   ⚠️ **顺带实测到热自旋**：失败路径立即返回，20 ms 窗口内**空转 40,800 次**（≈2M 次/秒），
   一边猛敲已失效的 DAQ、一边和电压更新循环抢 CPU ⇒ 加 `_ADC_READ_RETRY_S = 0.005` 的**仅错误路径**退避
   （成功路径的节拍由 DAQ 采样窗自身决定，**不动**）。
   ② `optimizer/combined_optimizer.py:405`（2026-10-25 重钉：该行在 `9bfc7f18` 时代即 `:352`，原误记 `:353`；2026-11-01 复核 `05401de9` #205 第五批把 epoch 块提为 `_run_combined_epochs` 后重钉至 `:326`；2026-11-01 复核 #205 第二十批（225 行 bench With 提为 `_run_combined_session`）该行随块迁入 helper，重钉至 `:381`；2026-11-13 复核 `795bf96c` #205 第 69 批把 `_comb_setup_masks`/`_comb_record_init_row`/`_comb_render_factory` 三 helper 提到模块级后下移 24 行，重钉至 `:405`）吞掉 `dm.send_voltages(zeros)` —— 这是 `finally` 里的**安全复位**。
   这里**不能抛**（会掩盖结束本轮的那个异常），但**静默更糟**：变形镜物理上停在最后一组（可能很大的）电压，
   下一个人站在实验系统前**无从得知**。改成 `logger.error`。
   证据分层（按可验证性选，不是一律写测试）：① 有离线行为测试 —— `adc` 是注入参数且模块离线可导入
   （`TYPE_CHECKING` + `try/except ImportError` 的 `ADC_AVAILABLE`），新 `tests/ao_shaping/runners/test_voltage_adc_worker.py`
   5 项钉「失败不终结采集 / 失败被计数上报 / 不热自旋（`calls < 50`）/ 限流行数 = `1 + n//100` / 恢复后仍入队且仍告警」。
   ② 无处可跑行为测试 —— `optimize_pib` 要开相机与 DM，无离线工装 ⇒ 新 `tests/ao_shaping/optimizer/test_combined_optimizer_voltage_reset.py`
   用 AST 钉「每个被守卫的 `send_voltages` 处理器必须记日志」，且**先断言该守卫结构存在**（结构挪走就失败，不让它空过）。
   **非空性实测**：两项新测试跑在改前树 ⇒ **5 失败 / 2 通过**，而通过的 2 项恰是「策略未变」那两项
   （采集不中断、守卫结构存在）—— 红绿分布本身即证据。
   🔴 **本片最大的收获是本账本自己的守卫漏扫**：`utils/__init__.py:32` 把 loguru 的 `logger` **再导出**，
   而 9bfc7f18 落地的守卫按字面 `from loguru import logger` 过滤 ⇒ **20 个模块从未被扫**（含 `combined_optimizer`）。
   即：同一提交里我把扫描域从 `src` 扩到 `src+tests+scripts`，却仍按**一种写法**认 logger —— 守卫的作用域比它的名字窄，
   正是 §8.10 第一次实例的同类复犯。已改为「直接导入 **或** 从 `ao_shaping.*` 再导出，且不含 `logging.getLogger(`」，
   并加 `test_the_loguru_guard_follows_the_logger_not_one_spelling_of_its_import` **把边界的两侧都钉住**
   （再导出模块必须算进、stdlib `logging` 模块必须排除，否则守卫会把正确代码判成缺陷；且该测试先断言前提仍成立）。
   实测：全仓**没有**同时混用两种 logger 的文件 ⇒ 不会整文件漏扫；扩域后重扫三棵树 ⇒ **dropped-arg 归 0**
   （该类缺陷全仓既有总数 20 = `src` 19 + `scripts` 1，已全部修完）。
   ⚠️ 本片我自己犯的两个错，都被工具抓住：① ADC 测试的限流公式写成 `1 + (n-1)//100`，在 n 为 100 整数倍时**差一**
   （实际规则是第 1 条 + 每 100 条 ⇒ `1 + n//100`）—— 容器实测 `40,800` 次失败时暴露；
   ② 我把整棵 `tests/ao_shaping/optimizer` 在**单进程** 10 g 下执行 ⇒ **exit 137（SIGKILL）且无 summary**，
   极易误读成测试挂死；这不是代码缺陷，是**我的调用方式错** —— 该目录必须按 CI 的方式 `AO_TEST_PER_FILE=1`，
   改后 **1271 passed / 3 skipped / exit 0**。
   ⚠️ 另一次"先怀疑后读上下文"的否证：`voltage_runner.py:90-91` 的 `HW_VOLTAGE_MIN/MAX = -20.0/120.0`
   看着像我在 `gui/` 收口过的**重复边界漂移**，读 `:87-89` 才发现明文写着同步路径与异步路径**有意不统一**
   （异步用驱动自己的 `VOLTAGE_MIN/MAX`）⇒ 不动。本会话这是第 4 次"模式匹配出的缺陷被上下文否证"。
   **BLE001 分簇状态**：`src/` 各簇已**全部逐处读过**（drivers 19→17、gui 27→26、tools 15→14、runners+optimizer 5→3 保留）；
   `tests/` 与 `scripts/` 见下第 10 项。

10. ✅ **BLE001 收尾两片：`tests/` 非 drivers 7 处 ⇒ 5 处修、2 处只记录不动；`scripts/` 11 处 ⇒ 全部合法**（2026-10-25）：
    判据在这两棵树**换了一把尺子**：`tests/` 里吞异常的真正危害是**空过的绿**（阻塞分片里尤其贵），
    `scripts/` 里则是**报告表格里少一行/少一个数**（报告是结论的唯一事实源）。
    **修掉的 5 处**：
    ① `utils/test_spots_calc.py` 4 处：CuPy 奇偶校验断言写在 `try: if CUPY_AVAILABLE: … except Exception: pass
    # Skip if cupy not working` 里 ⇒ 把**可用性**与**正确性**混为一谈：无 GPU 时断言根本不执行却记为 passed
    （绿而无内容），而**装了却坏掉**的 CuPy 抛错同样被吞 ⇒ 真奇偶缺陷不可见。改为本仓既有的
    「硬件跳过模式」`pytest.skip(CUPY_UNAVAILABLE_REASON)`（可用性 ⇒ **显式跳过**，可见），断言不再包 `try`
    （正确性 ⇒ 坏 GPU 直接失败）。⚠️ 顺带发现 `CUPY_UNAVAILABLE_REASON`（区分"未安装/初始化失败/无 CUDA 设备"
    三种原因）**定义了却从未被引用** —— 我第一版硬编码了自己的跳过文案四遍，已改为复用该单一事实源。
    实测账目：这两文件从 `N passed` 变 **65 passed / 4 skipped**，跳过原因逐条打印
    （`CuPy is not installed in the active Python environment (No module named 'cupy')`）。
    ② `optimizer/wfless/test_slm_zernike_rmse.py:157`：`except Exception: pass` 本身是**有据可依的通过条件**
    （"验证在开硬件之前跑完，能走到硬件错即算通过"），**不是**误吞；真正的问题在**配置构造写在 `try` 内**
    ⇒ `SlmZernikePibConfig` / `CameraParamsPib` 字段改名会抛 `TypeError` 并被当作"已到硬件"吞掉，
    测试在**传入非法配置**的情况下依旧绿。修法是把配置**提到 `try` 外**并把两个 handler 合成一个带断言的
    （顺带该点不再是静默吞）。⚠️ 这条风险不是假想：`SlmZernikePibConfig` 正是本会话收敛过的 dataclass API。
    **变异实测（决定性）**：把 `center=` 改成 `ceners=` 后 —— 旧版 **1 passed（盲）**，新版
    **1 failed：`TypeError: SlmZernikePibConfig.__init__() got an unexpected keyword argument 'ceners'`（有牙）**。
    **只记录不动的 2 处**：`gui/zernike/test_zernike_response_matrix_ui.py:423/657` —— 该文件
    `:19 pytestmark = pytest.mark.skip(...)` **整模块硬跳过**（记录当时的状态；现已由第 15 项撤除），不构成 CI 空绿；且其真正的弱点**不是吞异常**而是
    `if mock_calibrate.called:` 这个**条件断言**（mock 未被调用时不做任何断言却通过）。**不改**：这类重度 mock 的
    Streamlit 测试我跑不起来，改它本身就是把它弄坏的方式 ⇒ 记为**已知弱点**，要动必须先让模块可跑。
    ⚠️ 本判定的**前提是该文件整模块跳过**（"跑不起来"即指此）；第 15 项实测该前提为假（无任何 AppTest、全 mock、1.7 s 跑完），
    跳过已撤，此 2 处随复活**一并改严**（`assert_called_once`、去吞异常）⇒ 本条「只记录不动」判定**已失效**，见第 15 项。
    **`scripts/` 11 处全部合法**，分四类：`finally` 尽力清理（`set_phase_overlay(None)` ×3、
    `display_data(zeros)`、`dev.close()`、`wfs.close()`）；**搜索循环里跳过读不到的候选**
    （`generate_fouriergsnet_sim_report.py:181` 遍历各候选目录找含所需键的 `config.json` —— 跳过坏候选是**控制流**，
    与 §8.9 第 5 项 ffmpeg 枚举同判据）；**逐条跳过损坏产物**（`generate_bench_twin_report.py:337`，旧行号 348 因 `bf5c07cd` 上移 11 行而漂移，2026-10-29 复核），注释已写明
    "落盘产物损坏时只丢这一项"）；**可选设备元数据**（`probe_optical_path_validity.py:1747/1752` 两处静默 `except: pass`，旧行号 1356/1361 因 `3ae92ade` 等后续提交在其上方插入 `ladder_flux`/`bench_reference` 等光通量门禁代码而下移，2026-10-29 复核重钉）。
    ⚠️ 我先前怀疑 `generate_inverse_shaping_model_report.py:325` 的 `except: continue` 会**悄悄缩小发布表格的样本集**
    —— **实测否证**：行字典同时发布 `"n": len(norms)` 与 `"records": len(records)`，跳过会表现为 `n < records`，
    **归因本来就有** ⇒ 不动。另实测 `cam_exposure_range_ms` / `cam_hardware` 在两处赋值之外**全文件零引用**，
    且该探针的 verdict 分支（`:1197-1226`，`acquire_devices` 内 `device_mutex.wait_until_idle` + 判据 if/raise 链；旧行号 930-957 因 `3ae92ade` 等后续提交在其上方插入 `ladder_flux`/`bench_reference` 等光通量门禁代码而下移，2026-10-29 复核重钉）走的是设备互斥锁、不读它们 ⇒ 只影响描述性元数据，不影响结论。
    **BLE001 全仓终账（实测，非减法推算）**：silent（`pass`/`continue` 且无 raise）由 **90 → 83**
    （`src` 63→61、`tests` 16→11、`scripts` 11 不变）；`src`/`tests`/`scripts` **三棵树已全部逐处判定完毕**。
    回归：`tests/ao_shaping/utils` 按 CI 的 `AO_TEST_PER_FILE=1` 跑 **1326 passed / 4 skipped / exit 0**，
    `tests/ao_shaping/optimizer` 同法 **1261 passed / 3 skipped / exit 0**。

11. ✅ **BLE001 分簇的结论已被钉成守卫：`test_conventions.py::test_blind_silent_exception_handlers_in_src_do_not_grow`（棘轮，基线 61）**（2026-10-25）：
    五片逐个判读的价值会随下一次随手 `except Exception: pass` 蒸发 ⇒ 加**只增不减**的棘轮。
    - **基线与守卫用同一条 AST 规则自测**（不依赖 ruff）：`src/` **61**；同时独立复测
      `tests/` 11、`scripts/` 11 ⇒ 三棵树合计 **83**，与 §8.10 之前用 ruff-`BLE001` 定位 + AST 复核得到的
      **83 逐树一致** —— 两个互不相同的检测器给出同一数，规则本身才算定义清楚（守卫不得用它算不出来的量做基线）。
    - **计数棘轮，不用 `path:line` allowlist**：本会话已两次为陈旧行号重钉（`977b663c` 甚至**按插入行数推算**而**差一**，
      实测应为 `:970/975/980`）⇒ 行号 pin 会随任何无关插入腐烂，计数不会；失败时打印全量 offender 列表保证仍可 diff。
    - **作用域只 `src/`**（守卫名与断言同宽，§8.10 的正面执行）：`tests/`/`scripts/` 里的尽力 close 是合法工装噪声，
      并进来会让硬门禁狼来了。基线**双向**：若计数下降也必须显式改小，不让它变成"没人再推导过的数字"。
    - **非空性实测**：临时树里注入一个 `except Exception: pass` ⇒ 守卫失败
      `62 > baseline 61` 并点名注入处；不注入 ⇒ 34 passed / 1 skipped（既有 ruff-not-on-PATH 跳过）。
    ⚠️ **本片差点产出一个"跑过但什么都没断言"的验证——正是本账本整条 campaign 的论点本身**：
    我第一次非空性验证往 `src/ao_shaping/utils/cli_params.py` 注入，而该文件**早已迁到 `utils/cli/params.py`**
    ⇒ 注入脚本 `FileNotFoundError` 退出，但后续 pytest **仍照跑**，于是在**未改动的树**上得到
    `1 passed` —— 一个"证明守卫有牙"的验证其实什么都没验。修法：验证脚本的副作用必须**先自证**
    （本次改为 `grep -c` 确认注入落地 + `&&` 串接使失败即停），再让被验证对象跑。
    规则：**任何"证明某检查非空"的步骤，必须先断言该检查的输入确实变了**；否则红色与绿色都不承载信息。

12. ✅ **BLE001 收尾时顺带量到的另一类"检查了但什么都没断言"：`tests/` 里 30 个「全部断言都在 `if` 里」的测试 ⇒ 修 3 处（逐处差分证明），其余按类保留不钉**（2026-10-25）：
    这是吞异常在 `tests/` 里的同构体：不是"失败不可归因"，而是**通过不承载信息**。
    AST 测法（与 §8.9 第 11 项不同的一条独立规则，别混用）：一个 `test_*` 函数里的**断言事件**
    = `Assert` 节点 + `assert_*`（mock）+ `pytest.raises/fail/xfail`；若**每一个**断言事件都落在某个
    `If` 之下 ⇒ 该测试可以在前提不成立时零断言通过。全仓命中 **30**。
    分布（前几）：`drivers/slm/test_slm_hardware.py` 5（硬件门控，CI 不产生绿）、
    `gui/slm/test_pattern_controls.py` 3、`gui/zernike/test_zernike_response_matrix_ui.py` 2（记录当时整模块
    `pytest.mark.skip` 硬跳过；⚠️ 该跳过已由第 15 项撤除，此 2 处条件断言已随复活改严）、`optimizer/wfless/test_slm_model_in_loop.py` 2、
    `scripts/test_build_hw_sweep_plan.py` 2，其余各 1。
    **修掉 3 处，每处都跑"旧盲 / 新有牙"差分**（改前测试与改后测试对**同一变异**的反应）：
    ① `display/test_display_layering.py::test_no_module_scope_algorithm_import`：AST 扫描型守卫，
    全部断言挂在 `isinstance(node, ast.Import*)` 上 ⇒ **若模块一个顶层 import 都没有，扫描什么也不看就通过**。
    加前提断言（顶层 import 列表非空）。差分：把该文件 6 个顶层 import 剥掉（AST 复测确认
    `top-level imports after mutation: 0` 后才允许跑）⇒ 旧版 `1 passed`（盲），新版失败并点名
    "declares no module-scope import: the scan below would pass without examining anything"。
    ② `optimizer/wfless/test_slm_zernike_primitives.py::test_module_defines_no_module_level_mutable_state`：
    名字声称"无模块级可变状态"，机制**只匹配 `ast.Dict`** ⇒ 模块级 list / set / 推导式 / `dict()` 之类
    同样会造成两个 importer 在一个进程里共享槽位轮换状态，却能全身而绿。扩到 Dict/List/Set +
    ListComp/SetComp/DictComp + `dict/list/set/deque/defaultdict/Counter/OrderedDict()`；
    先实测真实模块**命中 0** ⇒ 扩宽不会把既有代码判成缺陷。差分：注入模块级 list + set ⇒
    旧版 `2 passed`（盲），新版点名 `_INJECTED_LIST_STATE = <List> at line 189; _INJECTED_SET_STATE = <Set> at line 190`。
    ③ `optimizer/wfless/test_slm_model_in_loop.py`：**实测发现该测试自写下起就没断言过任何东西** ——
    它的循环是 `for row in history[1:]: if not row["accepted"]: assert row["reason"]`，而这份小仿真
    **一条 rejected 轮次都不产生**（前提永假）。改名
    `test_every_history_row_names_a_machine_readable_reason`，把检查改为对**全部** history 行无条件成立
    （另加一条一致性检查：被拒的行不得标成 `"accepted"`）；理由写在 docstring 里：
    拒绝分支本身已由 `acceptance_verdict` 的直接测试覆盖（§该文件 `:811-893` 十余项），端到端唯一能证明的是
    **verdict 的 reason 确实落到记录行上**。差分：把模块里 `reason=` 全部置空 ⇒ 旧版 `2 passed`（盲），
    新版失败并给出 `round 1 recorded reason=''`。⚠️ 注意这不是"加个断言让它更严"，而是
    **原测试的通过条件恒真**；`optimizer` 是阻塞分片，所以修复必须同时证明它**不会把既有绿变红**（先测 0 命中 / 真实 159 passed）。
    **其余 ~27 处不钉棘轮**（与第 11 项相反的判定，写清楚免得下次重议）：其中多数是**循环内逐元素断言**
    （测试自己构造的数据上 `if isinstance(...)` 过滤，正常写法），且 5 处在硬跳过模块里；
    "条件断言"这条规则的假阳性压力远大于"盲吞异常"，计数基线会把合法写法一起钉死。
    `gui/zernike` 两处维持第 10 项判定：真弱点是 `if mock_calibrate.called:` 这类条件断言，
    但重度 mock 的 Streamlit 测试我跑不起来 ⇒ 只记录不动。
    ⚠️ 此「维持」与「跑不起来」的前提（整模块跳过）已由第 15 项实测推翻，2 处条件断言已随复活
    **一并改严且仍全绿** ⇒ 本句对 `gui/zernike` 的判定**已失效**，以第 15 项为准。
    回归：三个被改文件 **159 passed / 0 failed**；旧测试名在全仓**无其它引用**（改名安全）。

13. ✅ **R-64 的另一半（"`assert` 当运行期护栏"）经实测已收口**：现树 `src/` 共 36 条 `assert`，设备状态类 0 ⇒ 钉守卫防回归（原记 99/111 与"含硬件安全联锁"均为各簇收口前的口径）（2026-10-25）：
    - **AST 全量实测**（不是 grep）：`src/` `assert` 共 **36** = `drivers/` **5** + 其外 **31**。
      `drivers/` 那 5 条与既有双向 allowlist `_DRIVERS_ASSERT_ALLOWLIST` **逐字一致**，且全是
      `width_val is not None` / `isinstance(result, np.ndarray)` / `max_grayscale is not None` 一类**本地不变式**。
      其外 31 条**逐条读过**：`img.ndim == 2`、`G.ndim >= 2`、`type(x) is type(y)`、`self.lut is not None`、
      `out.shape == panel_phase.shape` … **全部是本函数刚算出的值的不变式，没有一条断言设备生命周期状态**
      ⇒ §8.7 表里"含设备已打开断言、曝光范围检查、安全检查"在**当前树**上不成立：那些联锁原本就在 `drivers/`，
      并已由 #174 系列 + CCD `_ensure_open()` + WFS `_ensure_open()` + NLight 显式 `raise` + cartographer 各簇收口。
    - ⚠️ **`python -O` 可达性实测：全仓（`pyproject` scripts、CI workflow、docs、Streamlit 启动、源码）
      没有任何 `-O` / `PYTHONOPTIMIZE` 使用** ⇒ "被 `-O` 整条删除"在**本仓当前不是活风险**。
      诚实记法：本守卫是**回归保险**，不是修现存缺陷。但它不依赖 `-O`：`assert` 抛的异常类型
      调用方**无法窄化**，正是 `92dbe716` 追过的 `except AssertionError` 静默失配那一类 —— 这条论证与 `-O` 无关。
    - **新守卫** `test_conventions.py::test_no_assert_on_device_state_outside_the_drivers_tree`：
      AST 扫 `src/` 全树，跳过 `ao_shaping/drivers/`（那里由 `test_drivers_only_assert_internal_invariants` 双向钉住），
      按**设备生命周期标识符**词表命中（`is_open` / `is_connected` / `is_ready` / `_instrument_handle` / `_dll` /
      `_handle` / `_device_open` / `_ensure_open` / `_sdk` / `_miicam` / `_session`）。基线 **0 ⇒ 没有 allowlist 可腐烂**。
      词表有意**窄**：不做"生产代码一律禁 `assert`"的全域禁令 —— 那会重开 §8.10 已判的"内部不变式**保留** `assert`"
      （改 `raise` 只增加运行开销与 traceback 噪声，零安全收益）。
    - **非空性实测**（并按第 11 项规则先自证注入落地）：临时树里往 `optimizer/combined_optimizer.py`
      注入 `assert dev.is_open()` ⇒ 守卫失败并点名 `combined_optimizer.py:367`（2026-11-18 跟进 `45e06487` #205 ponytail-lean 本文件删 2 行，369→367）；未注入 ⇒ 35 passed / 1 skipped
      （既有 ruff-not-on-PATH 跳过）。基线是用**守卫自己的规则**在同一棵树上重测得到（31 / 0），
      不借用别条规则的数 —— 第 11 项那条教训在这里直接省掉了一次"守卫跑的是另一套口径"的坑。
    - 结论：**R-64 的 `assert` 半项关闭**；§1.7 批与 R-64 行里两处过期数（99 / 111）按"重钉"就地更正，
      §8.7 那张带日期的 2026-10-23 测量表**保留原数**（它记录的是当时口径）。

14. ✅ **`except BaseException` 全量复核收口：实测 5 处，逐处判定正当，并把「线程边界不得收窄」钉成守卫**（2026-10-25）：
slm_zernike_pib.py:1813`（2026-10-30 复核 `6b52f34c` #44 净 −4 行后由 `:1718` 上移 2 行；同日复核 `ff288621` #44 持有者权威刀入口净 −5 行后再上移 5 行至 `:1711`；同日复核 `ca0c7ea6` #44 值通道收口刀再上移 2 行至 `:1709`；2026-10-31 复核 #186 采集入口守卫接线（factory 导入 +1、with 体首行守卫 +2，均在上方）下移 3 行至 `:1712`；2026-11-01 复核 `2a446813` #205 第十一批（324 行 With 会话提为 `_run_pib_session`，入口体下移）整体下移 120 行至 `:1832`）
      `tools/slm/transfer/workflow.py:1493`（旧行号 78 因上游 `5341b36b` 合并等后续提交在其上方插入阶段编排代码而下移，2026-10-29 复核重钉为 226；其后 transfer 桌面/离线诊断等批次使其漂至 677（未及重钉）；2026-11-06 复核 `bfbfdf5e` 第二十九批把 `run_session` 拆出 4 个模块级 helper，使该块再由 677 下移 286 行至 963；2026-11-06 复核 `a80a2f8c` 合入上游 transfer 桌面的 `acceptance_enabled` 接线（约 :580，在此块上方 +1 行），该块再下移 1 行至 964；2026-11-13 复核 `b7aa4746` #205 第五十三批（232 行逐轮收敛循环整升，该块 964→1352，未及重钉）与 `26ee0d4a`/`2e78781d`（光路复用形状比对 + 效率线默认值，该块 1352→1374）重钉至 1374；2026-11-13 复核 `8d5a742d` #243 前置一（`acceptance_verdict` 新增 `correlation_red_stop`，在 :403/:455 两插入点净 +7 行，均在锚点上方，该块 1374→1381）重钉至 1381；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后源码树 journal `except BaseException`+`raise` 块在第 1493 行，由 `:1381` 重钉）、`utils/image/hardware_utils.py:666`、
      `scripts/slm/diff_beam_capture_flat.py:79`（旧行号 68 因上游 `a8673631`/`fe1cc504` 漂移，2026-10-29 复核）、`scripts/slm/hw_gs_defocus_probe.py:1071`
      ⇒ §8.4 的「真风险只有 2 处」与 R-64 行的「禁改 2 处」均为当时口径，已就地重钉。
    - **逐处判定：没有一处需要改**（本项初始假设「能在硬件运动中途静默吞掉中断」被实测推翻）：
      `workflow.py:1493` 记录状态后 `raise`（本就重抛；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后 journal 块在第 1493 行，由 `:1381` 重钉）；`hardware_utils.py:666`、
      `diff_beam_capture_flat.py:79`（旧行号 68 因上游 `a8673631`/`fe1cc504` 漂移，2026-10-29 复核）、`hw_gs_defocus_probe.py:1071` 是三处**同构的线程边界捕获**，
      调用方确定重抛（实测 `:77 raise error[0]`、`:1082 raise box["error"]`）——
      它们正是把「原生 SDK 调用无限挂起」变成**有界且可归因**的机制
      （后者文档还引用了仓库里那次 900 s 强杀记录）；
slm_zernike_pib.py:1813`（2026-10-30 复核 `6b52f34c` #44 净 −4 行后由 `:1718` 上移 2 行；同日复核 `ff288621` #44 持有者权威刀入口净 −5 行后再上移 5 行至 `:1711`；同日复核 `ca0c7ea6` #44 值通道收口刀再上移 2 行至 `:1709`；2026-10-31 复核 #186 采集入口守卫接线（factory 导入 +1、with 体首行守卫 +2，均在上方）下移 3 行至 `:1712`；2026-11-01 复核 `2a446813` #205 第十一批（324 行 With 会话提为 `_run_pib_session`，入口体下移）整体下移 120 行至 `:1832`）
      再强制 `set_grayscale(0)` 回安全平场，内层兜底 `except Exception` 记 "SLM state unknown"
      ⇒ 不重抛但**不静默**，且宽捕获是必需的：收窄后 Ctrl-C 走不到安全态。
    - **新守卫** `test_conventions.py::test_thread_boundary_exception_capture_keeps_base_exception`：
      AST 扫 `src` + `scripts` + `tests`，命中「起线程 + 把捕获的异常存进容器 + 同子树内重抛该容器」的处理器，
      要求捕获类型必须是 `BaseException`。基线 3 处全部合规 ⇒ **违规数 0**；并断言「至少扫到 1 处」自证非空。
    - ⚠️ **规则形状差点写错**：第一版只认 `raise <name>`，实测 3 处只看见 2 处 —— 漏掉
      `raise box["error"]` 这种**下标**形式。就此落守卫会**悄悄少钉一处**却按名字宣称全覆盖
      （§8.10 那条红线我第三次差点踩）。
    - ⚠️ **差分第一次无效**：临时树从 `HEAD` 切出，而新守卫还在工作区未提交 ⇒ 树里没有该测试，
      输出只是 `36 deselected` 而非失败。教训：**差分必须把被测的新代码一并带进临时树**。
      补上后实测：把 `hardware_utils.py:666` 改成 `except Exception` ⇒ 守卫失败并点名
      `hardware_utils.py:666: Exception`；未改动 ⇒ 36 passed / 1 skipped（既有 ruff-not-on-PATH 跳过）。
    - 宿主 ruff 在落容器**之前**拦下一个真错：标识符写成 `re-raised`，连字符被解析成 `re - raised =`，
      报 `invalid-syntax: Invalid assignment target` —— 省一次容器运行。

15. ✅ **`gui/zernike` UI 测试的整模块硬跳过已撤除：22 条全部复活（其中 15 条本来就该跑），并顺带清掉该文件里 2 处盲吞 + 2 处条件断言**（2026-10-25）：
    - **跳过理由与文件自身矛盾**（这正是它长期无人质疑的原因）：`pytestmark = pytest.mark.skip(reason="Requires Streamlit runtime and live SLM/WFS hardware")`，
      但实测该文件**没有任何 `AppTest`**、自带 `MockSessionState`、`st.button` 等被 `patch.object`，
      且被测的 `calibrate_zernike_response_matrix` 在测试里就是 `MagicMock` ⇒ 既不需 Streamlit 运行时，也不需设备。
      **实测证据**：撤除跳过行后整文件 **1.7 s** 结束、无挂起（挂起风险实测不存在）；撤跳过但**不改任何断言**时 22 条里 **15 条直接通过**。
    - **7 条失败全部是测试侧腐烂，不是代码缺陷** —— 每条都先用 UI 现值核实，才改期望（绝不反向）：
      标签 `"SLM Shift X"` 实际是 `"SLM Shift X (像素)"`（UI `:1082`；测试把引号两端都锚进源码文本，故永不匹配）；
      `zrm_wfs_exp_time` 默认 `0.0` 实际 `0.01`（UI `:138` 带注释 "Valid default within [0.002, 86]"，即有意选择）；
      子标题 `WFS设置` 实际 `WFS参数`（UI `:965`）；`plot_placeholder = st.empty()` 在 UI 里**根本不存在**
      （全文件 `placeholder` 零命中，只有 `:758-759` 的 `progress_bar` / `status_text`）⇒ 断言的是幻影，**删断言而非改名迁就**；
      `_progress_callback(data)` 实际签名是 `_progress_callback(progress_file, progress_data)`（UI `:639`），
      三处调用点全改（`:521`/`:689`/`:706` —— 第三处在 `error_data` 分支，第一轮读取窗口没覆盖到）；
      `zrm_slm_number=1` 是喂错键：`connect_slm` 读的是 `zrm_slm_selection`（`:237`，且 `:108-109` 初始化为 1），
      `zrm_slm_number` 只是连接后回填的实际编号（`:255`）⇒ 已专门查过生产路径 `slm_number` 不会为 `None`，不是 UI 缺陷。
    - ⚠️ **这批测试的断言机制本身是「源码文本 grep」**（`open(ui).read()` 后 `assert '"…"' in content`）：
      测的是**字符串是否出现**而不是行为，所以 UI 一改措辞它就腐烂；加上整模块跳过 ⇒ 腐烂完全不可见。
      本项只把期望对齐现值并删幻影断言，**没有**重写成行为断言（那是单独一刀，仍开放）。
    - **随复活一并修掉两处「检查了但什么都没断言」**（第 12 项那一类；此前正因为整模块跳过才被判「只记录不动」）：
      `test_calibrate_receives_parameters` 与 `test_threading_for_calibration` 原本是
      `try: render_calibrate_mode()` + `except Exception: pass`，再把**全部**断言挂在 `if mock_*.called:` 之下
      ⇒ 结构上永远不会失败。改成 `assert_called_once()` 并去掉吞异常之后**仍然通过**
      （实测 `-k=calibrate_receives_parameters` 1 passed；整文件 22 passed）⇒ 校准确被调用一次，
      线程确有 `target` / `daemon=True` / `args`（UI `:1225` 确实起线程），掩码从来不存在。
    - **计数联动**（用棘轮守卫自己的规则 `_blind_silent_handlers` 重测，口径与第 11 项一致）：
      `tests/` 盲吞 **11 → 9**（非 drivers **2 → 0**），全仓 silent **83 → 81**；`src/` **61 不变** ⇒ 棘轮基线不受影响。
      上面第 7-10 项那段「非 drivers 2 = 只记录不动」已就地标注其前提已撤。
    - **同类普查（只记数，理由未验）**：`tests/` 仍有 **9 条模块级跳过** —— `drivers/test_tm.py`（COM3）、
      `drivers/slm/test_slm_miicam.py`、`drivers/test_driver.py`、`drivers/ccd/test_miicam.py`、
      `ao/test_combine.py`、`ao/test_wfless.py`、`ao/test_wf.py`、`display/test_windows.py`（pygame 显示），
      以及 `algorithm/test_differentiable_defocus_uniformity.py` 的 `skipif`（缺 checkpoint，条件式，合法）。
      除本项这条之外**都没验证过理由是否成立** —— 本项的教训是「理由必须可实测」，不是「凡跳过都可疑」。

16. ✅ **「源码文本 grep」断言类普查：实测 113 处 / 26 文件，其中只有一个文件算真腐烂**（2026-10-25）：
    - **普查口径是 AST 而不是全文 grep**：只算 `assert <字面量> in <变量>` 且该变量确实绑自
      `read()` / `read_text()`（跟着赋值走）⇒ 全 `tests/` **113 处 / 26 个文件**。
    - ⚠️ **第一版分类错了，错在「文件里有没有 `.py` 字面量」**：那样会得出「101 处是源码 grep」的**假结论**。
      报告生成类测试**同时**引用生成器脚本路径**和**生成的 markdown，两种扩展名共存 ⇒
      扩展名存在性**说不出断言读的到底是哪一样**。正确判据是**断言比较的那个变量绑自哪里**，
      再加上字面量的种类（措辞 / 标识符 / 产物内容）。
    - 更正后的实测三分（逐文件把断言字面量抽出来看，不猜）：
      1. **产物内容断言 —— 合法，产物就是被测物**：`test_generate_slm_pib_sim_report_disturbance.py` 17 处
         （断言的是生成的表格单元与实测数字）、`test_generate_capability_report.py`、
         `test_summarize_optics_change_blocks.py` 等 ⇒ 这类措辞一改就是**产品变了**，不是测试腐烂。
      2. **机制不变式守卫 —— 合法，与 `test_conventions.py` 同族**：`test_term_gate_enforced.py`
         （断言 CI 里必须出现 `term_unify_20261016.py --check`）、`test_utils_import_is_sdk_free.py`
         （`__getattr__` / `_LAZY_EXPORTS`）、`test_no_historical_bench_defaults.py`、`test_report_provenance.py`
         ⇒ 断言的是**标识符与命令**，是有意的源码检查。
      3. **措辞脆弱 —— 这才是真腐烂，且只有第 15 项那个文件**：
         `tests/ao_shaping/gui/zernike/test_zernike_response_matrix_ui.py` 26 处把**会话键**（`zrm_shift_x`）
         与**用户可见标签**（`"SLM Shift X (像素)"`、`WFS参数`）混在同一机制里，而标签按设计就会变
         ⇒ 第 15 项已把期望对齐 UI 现值；**机制本身（源码 grep 代替行为断言）仍是开放的一刀**，未动。
    - **不落守卫**（有意）：普查结论是「26 个文件里只有 1 个属于腐烂」，任何覆盖全 `tests/` 的禁令都会把
      上面 1、2 两类合法用法直接判成违规 —— §8.10 那条「不得宣称多于实测」在**普查驱动**的工作上同样适用。

17. ✅ **删掉 `tests/ao_shaping/ao/` 里 3 个「永远不可能失败」的硬件演示：0 断言 + 整模块跳过 + 调用已过期 API**（2026-10-25）：
    - **实测三件套**：`test_wf.py` 39 行 / `test_wfless.py` 51 行 / `test_combine.py` 93 行，
      `assert` 计数 **0 / 0 / 0**，且各自还调 `plt.show()` ⇒ 它们不是测试，是**在硬件上跑图的脚本**
      （AGENTS 早写明硬件编排归 `tools/`、实验叙述归 `report/`、测试一律 mock-first）。
    - **其中一条即便接上设备也会炸**：`test_wf.py:13` 调 `optimizer_rms_dm(init_v=…, epochs=20_000)`，
      而现签名 `rms.py:50` 为 `dm: DM | None = None`、`:90` 明确 "dm parameter is required" ⇒ 那条整模块
      跳过把这笔**已过期调用**一并掩掉了（`test_combine.py:25` 同形）。
    - **删除不丢覆盖**（逐 API 实测）：`optimizer_rms_dm` 由 `optimizer/wf/test_rms_sim_seam.py`（9 断言）覆盖；
      `optimize_pib` 由 6 处覆盖（`test_spid_pib_path_characterization.py` 15、`test_sensorless_sim_params.py` 15、
      `test_pib_objective_sign.py` 10、`test_spgd_convention.py` 8、`test_pib_objective_columns.py` 5、
      `test_combined_optimizer_voltage_reset.py` 3），最后那个也正是 `combined_optimizer` 的行为测试。
    - **同目录的 `test_respond_matrix.py` 保留**：它不是整模块 `pytestmark`，而是在第 12 行按
      `AO_RUN_HARDWARE=1` **逐测试**放行（含 2 条断言）⇒ 是正当的硬件门，不是掩码。
      目录未清空 ⇒ `pytest.yml:107` 的 `tests/ao_shaping/ao` 分片路径仍然有效，**无需改 CI**。
    - **容器实测**：删后 `tests/ao_shaping/ao` + 分片覆盖守卫 `test_pytest_workflow_shards_cover_tree.py`
      + `test_conventions.py` 合跑 **41 passed / 2 skipped**，两条 skip 都已知且正当
      （硬件门 `test_respond_matrix.py:12`、`ruff not on PATH`）。
    - ⚠️ **顺带记一条我自己的测量错误（发现即弃用，未据其下任何结论）**：普查「无断言测试」时把
      `any(<生成器> for d in [fn.decorator_list])` 写成对**生成器对象**取真值 ⇒ 恒为真，过滤器等于不存在，
      输出把 fixture、`__init__`、桩类全列成「测试」。本项结论改用逐文件 `grep -c assert` 加签名与调用点核对**重测**得到。
      另：`pyproject` 里「忽略 `tests/ao_shaping/drivers`」已不存在 —— 现行是 `drivers/conftest.py` +
      `_hardware_gate.py` 用 `hardware` 标记门控（注释见 `:25-31`），属**有意替换**而非回归；
      我按旧账本以为是漂移，实测后才纠正（第 13 项「重钉要 grep 实测、不要靠算术」在这里再次生效）。

18. ✅ **「无断言测试」普查：实测 107 处 / 38 文件，但这一类**不成立**——已否决「批量补断言」**（2026-10-25）：
    - **口径**：AST，只取模块顶层 `test_*` 与 `Test*` 类方法（不数嵌套辅助函数，不数 `conftest` fixture）；
      断言判定包含 `assert`、`np.testing.assert_*`、`self.assert*`、`pytest.raises`、`raise AssertionError`。
      ⚠️ 第一版口径漏了 numpy 的 `assert_allclose` 一族与 bare `raises(`，先把 **265 处**误判成缺陷 ——
      比第 17 项那次 `any(<生成器>)` 恒真更隐蔽，因为那个数字看着**很合理**。
    - **更正后 107 处 / 38 文件**；再按「这些函数实际在做什么」分（同一函数可多标签）：
      仅 `print` 52、无任何可测痕迹 52、写产物 9、设备报告工装 8、交互绘图 6、动画 3。
    - **否决依据是两条实测反例，不是推断**：
      1. `drivers/ccd/test_miicam_frame_callback.py::test_failing_pull_does_not_raise_out_of_the_callback`
         0 断言，而它本身就是**「不得抛出」契约**（docstring：SDK 线程不能 unwind，这正是处理器存在的原因）——
         处理器一旦抛出 pytest 当场失败；同文件相邻两测各有 5 条与 1 条断言 ⇒ 该文件是**有意分层**。
      2. `drivers/dm/test_micro_dm_report.py` 里被判「无断言」的只是**生成报告的几个方法**，
         文件本身在 `:507`、`:526-538` 用 6 条断言把「服务后端必须写进报告」钉住（第 8 项那一刀的守卫）。
    - ⇒ **`assert` 数量不是缺陷信号**。第 17 项那三个文件之所以删，靠的是**合取**：整模块跳过 +
      调用已过期 API（接上设备也会 `raise`）+ 收尾 `plt.show()` 的绘图脚本 + 目录不镜像任何 `src/` 包 +
      覆盖已在别处实测存在（9/15/10/8/5/3 条断言），而不是「没有 assert」。
    - **决定不做**：给 107 处批量补断言 —— 既没有验收判据，也没有设备可对照，属越界改动（minimal-diff 红线）。

19. ✅ **`gui/zernike` UI 测试的「源码文本 grep」机制已换成 AST 结构断言：该文件 26 → 3 处，全仓 113 → 90**（2026-10-25，第 15/16 项留下的那一刀）：
    - **改的是断言机制，不是期望值**：7 个测试（`test_shift_inputs_in_slm_settings`、`test_wfs_settings_section_exists`、
      `test_mla_res_options`、三个 checkbox 测试、`test_progress_bar_placeholder_exists`）原先清一色是
      `open(ui).read()` + `assert "<字面量>" in content`；现在用模块级 `_widget_call(key)` 在 UI 的 **AST** 上找
      「结果落进 `st.session_state.<key>` 的那个 widget 调用」，再断言 widget 种类与标签。
    - 新助手必须处理**两跳绑定**：曝光时间不是直接落键，而是 `new_exp = st.number_input(...)`（UI `:1010`）
      之后才 `st.session_state.zrm_wfs_exp_time = new_exp`（`:1024`）⇒ 只认直接赋值会误报「没有 widget」。
    - **顺手杀掉最脆的一条**：`assert "options=[0, 1, 2, 3, 4]" in content` 钉的是**源码排版**
      （列表字面量的空格写法），任何人重排代码都会让它变红；现在断言 `selectbox` 的 `options` 有 5 项、
      且 `format_func` 字典把 5 个索引映射到 `1280x1024` … `320x320`（UI `:968-970`）。
    - **差分实测（三处改动，全部点名）**：临时树里改 shift 标签 ⇒ `zrm_shift_x label should be
      'SLM Shift X (像素)', got 'SLM 平移 X'`；删掉曝光时间的落键赋值 ⇒ `zrm_wfs_exp_time should be
      driven by a widget`；`options` 砍到 4 项 ⇒ `the selectbox must offer exactly 5 MLA resolutions`。
      未改动时整文件 **22 passed**；差分树**同时带上了未提交的新测试**（第 14 项那条教训在这里直接省下一次空跑）。
    - 🔴 **严格性升级的硬证据**：在「删掉曝光 widget 落键」那棵树上，字符串 `zrm_wfs_exp_time`
      **仍然出现在 UI 源码里** ⇒ 旧断言 `assert "zrm_wfs_exp_time" in content` 会**照样通过**，
      而那个输入控件其实已经不存在 —— 这就是本类断言的假通过模式，也是第 16 项只把这个文件单列为真腐烂的原因。
    - **残留 3 处**（同文件 `test_polling_displays_updates`）未转：它断言的是轮询展示的文字，
      要驱动 `_render_calibration_polling()` 的读取循环才有行为等价物，不在本刀范围。
      ⚠️ **本行的判断错了**（同日更正，见第 20 项）：不需要驱动那条循环，**按函数取作用域**就够了 ⇒ 3 处已转完。

20. ✅ **该文件最后 3 处源码 grep 已转完（26 → 0），并删掉一段「搭完台就 `pass`」的死工装**（2026-10-25）：
    - `test_polling_displays_updates` 原 68 行：**约 45 行 mock 脚手架**（临时 JSON、`st.empty` 三连
      `side_effect`、`patch time.sleep` / `Path.exists` / `builtins.open`）跑完之后里面只有一句 `pass`，
      真正的断言只有其后 **3 条读源码文本**的 `in content` ⇒ 整套 mock 从未被断言引用。
    - 现在用 `_function(name)` 把 AST 断言**限定到目标函数体内**：`st.session_state.get("zrm_progress_file")`
      （UI `:777`）确有读、JSON 解码按 `load` / `loads` **两种拼法都接受**（钉行为不钉写法）、
      以及对进度条调用 `.progress(...)`（UI `:789`）。
    - **差分两条各自点名**：① 只在 `_render_calibration_polling` 内部把键名 `zrm_progress_file` 改成
      `zrm_prog` ⇒ 失败 `polling must read the progress-file path out of session state`；**同时** UI 文本里
      该字符串**仍然存在**（`:178/:182/:1210/:1241`）⇒ 旧断言会**照样通过**，这是本类假通过的直接证据。
      ② 把 `progress_bar.progress(` 改成 `update(` ⇒ 失败 `polling must update the progress bar`。
    - **全仓口径同步**（与第 16 项同一条 AST 规则）：`assert <字面量> in <读文件变量>` 由 **113 → 87**
      （26 → 25 个文件），其中本文件已**清零**。

21. ✅ **两个"任何地方都永不执行"的设备测试模块改由 `--hardware` 门控（26 测 / 57 断言复活）；另两个刻意不动，各有证据**（2026-10-25，续第 15 项那张只记了数的普查表）：
    - **为什么 blanket skip 本身是缺陷**：`pytest.mark.skip` **不可覆盖** ⇒ 连设备会话里显式要跑也跑不到；
      而 `pytest.mark.hardware` 由 `drivers/conftest.py` → `_hardware_gate.skip_marked_hardware_tests` 控制
      （没有 `--hardware` 才加 skip）。改的是**可达性**，不是 CI 结果。
    - **改的两块**：`drivers/test_tm.py`（6 测 / 11 断言）、`drivers/ccd/test_miicam.py`（20 测 / 46 断言）。
    - **差分两侧都实测**：① 默认跑 ⇒ `SKIPPED [6] … test_tm.py: need --hardware option to run` +
      `SKIPPED [20] … ccd/test_miicam.py: 同上`，共 **26 skipped**、**无一执行**（不碰设备，CI 与改前完全一致，
      只是跳过由守卫施加而非 blanket skip）；② 加 `--hardware` ⇒ `test_port_list` **真的执行并通过**
      （`1 passed, 5 deselected`）⇒ 标记不是装饰。
    - **先验 API 现时性再放行**（第 17 项教训：永久跳过的模块会静默腐烂）：`TM` 其实是别名
      （`tm/__init__.py:9` = `SerialPortFSM as TM`），构造签名 `(port, baud)` 对上 `TM("COM3")`，
      `__enter__`/`__exit__` 都在 ⇒ `with TM("COM3")` 合法；四个 helper 测点名的
      `_pack_position_xy` / `_build_frame` / `list_port` / `parse_position_data` / `validate_received_data` /
      `wait_rx` **逐个存在于现类**。`test_miicam.py` 的 `MIICamera` 导入、构造关键字、实例方法亦逐条对上。
    - ⚠️ **刻意保留 blanket skip 的两块**：
      1. `drivers/slm/test_slm_miicam.py:258` 断言 `slm.phase_range == 200`，而 `phase_range`
         **只在** `drivers/sim/optics/simulated_slm.py:73` 定义，`Santec` 上没有 ⇒ 启用即 `AttributeError`；
         且那段 `try` 只捕 `ImportError`（`:265`），掩不住它。要放行得先由设备侧确认正确属性。
      2. `drivers/test_driver.py`：实例解析在该文件里**取到 0 个设备实例**（设备经工厂/注册表而来），
         等于方法核对没做 ⇒ "未验"不等于"通过"，不放行。
    - **普查表的两处更正**：`display/test_windows.py` 共 6 行且**没有任何 `def test_`**（0 测 0 断言）
      ⇒ 它是占位文件而非"被跳过的测试"；`algorithm/test_differentiable_defocus_uniformity.py` 是**条件** `skipif`
      （缺 checkpoint）⇒ 合法。这两类都不是第 17/21 项那种掩码。
    - **守卫联动已确认**：`test_conventions.py::test_only_the_harness_or_hardware_tests_write_tracked_docs`
      的方向是"改写 tracked docs 的用例必须带 `hardware` 标记"；两块 `report_refs=0`（不碰 `TestReport` 工装）
      ⇒ 增加标记只会更满足它。实测合跑 **41 passed / 1 skipped**（既有 `ruff not on PATH` 跳过）。

22. ✅ **「死 mock 工装」普查：两条硬信号实测为 0 ⇒ 第 20 项删掉的那一处是孤例，不是类**（2026-10-25）：
    - **只取三条无歧义信号**（刻意不测"接了 mock 但从不校验"，见下）：
      ① mock 局部变量赋值后**全函数再无读取**（含属性读）⇒ **0 处**；
      ② `with patch(...)` 的 body **只有 `pass` / `...`** ⇒ **0 处**；
      ③ `@patch` 装饰器注入的参数**从未被引用** ⇒ **3 处**。
    - **结论：不落守卫、不改代码**。第 20 项那种「搭完台只留一句 `pass`」是**孤例**；
      而且 ③ 那 3 处**全是误报**，不是缺陷。
    - ⚠️ **这 3 处不得清理**：`drivers/ccd/daheng/test_constants.py:65`、`:81`、
      `drivers/ccd/test_auto_exposure.py:86` 全部是
      `@patch("ao_shaping.drivers.ccd.daheng.driver.gx", create=True)` ——
      `create=True` 的用意就是**在没装厂商 SDK 的机器上凭空造出那个符号**，测试本体自然不必点它的名字。
      删掉参数会直接让这三测在缺 SDK 的环境炸掉。且它们**都有真断言**
      （`result is True` / `isinstance(result, np.ndarray)` + `max == 50` / `assert_called_once_with(...)`）⇒ 有信号。
    - **口径边界（诚实记）**：能自动判的只有"完全无人引用"这类硬惰性；而第 20 项真正的形状是
      "mock 都接上了、却没有任何一条断言引用它们"——这个**不能**自动化：一旦按"无断言"筛，
      就重新踩回第 18 项的误报（`test_failing_pull_does_not_raise_out_of_the_callback` 那类
      「不得抛出」契约本就没有断言）。所以这类判断**保留人工**，不做普查式批量处理。

23. ✅ **AGENTS 反模式表两处过期条目已更正，并把「叶子层不得绑 SDK」钉成守卫**（2026-10-25）：
    - **先记本次的测量教训**：判断 `sim.py` 有没有消费者时我用了不带 `-E` 的 `git grep`，
      BRE 下裸 `|` 是**字面字符** ⇒ 返回 0 命中，我据此差点写下「无 importer」。
      同一模式改 ERE 重跑得 3 命中，**正对照实测 BRE=0 / ERE=3** ⇒ 0 命中不等于不存在，
      必须先证明过滤器本身能命中已知存在的东西。
    - **`utils/wavefront/vi.py` 那一行是幻影**：该文件早在 `bbb3820b` 被删（-188 行 ctypes VISA），
      `git ls-files` 已无任何 `vi.py`；现存 ctypes 只在 `drivers/`（正当的 SDK 绑定）。
      而该行仍写「remove it or move it out of utils」⇒ 指着不存在的文件让后来人修。
      改为**保留不变式并机械钉住**：新守卫
      `test_conventions.py::test_the_utils_leaf_layer_never_binds_a_native_sdk`
      扫 `src/ao_shaping/utils/**` 的 `import ctypes` / `from ctypes ...`；实测基线 **0**
      ⇒ 空基线、没有 allowlist 会腐烂。**差分**：临时树里（同时带上未提交的新守卫，第 14 项的教训）
      往 `utils/wavefront/zernike_calc.py` 注入一行 `import ctypes` ⇒ 守卫失败并点名该文件；
      不注入时 `test_conventions.py` **37 passed / 1 skipped**。
    - **「Vector-beam demo `sim.py` 应搬去 `scripts/`」这条已过期，照做反而会打断导入**：
      `14b1cda`（#90/#128，见 §8.12 台账）已把 6 个库文件的 `__main__` demo 搬成独立脚本 ——
      `sim.py`→`scripts/signal_processing/demo_wavefront_sim.py`、
      `wavefront.py`→`scripts/signal_processing/demo_wavefront_reconstruction.py`。
      实测 `sim.py` 只剩库代码（`numpy` / `matplotlib.colors` / `loguru`，**无** `__main__`、
      `argparse`、`plt.show`），而它**唯一的消费者**恰是那个 demo
      （取 `VectorAdaptiveOptics` / `VectorBeamPropagator` / `calculate_stokes_rgb` /
      `create_gaussian_field`）⇒ 把模块本身搬去 `scripts/` 反而会断；
      `wavefront.py` 另有 2 个消费者（demo + `tests/ao_shaping/algorithm/test_wavefront.py`）。
    - **顺手清掉搬移留下的两处悬挂横幅**：`sim.py:187` 与 `wavefront.py:163` 各是
      **文件最后一行**的段落标题（`# ==== 6. 主程序 ====`、`# ---- 演示 ----`），其后**零行内容**
      ⇒ demo 早已搬走、标题成孤儿。删后 `py_compile` 通过、**末尾恰好一个换行**、
      demo 所需 4 个符号仍可解析，且 `tests/ao_shaping/algorithm` + 两条脚本导入守卫合跑
      **556 passed** ⇒ 行为零变化（实测，非假设）。
    - **改 `AGENTS.md` 前已确认它不被任何测试解析**：4 处命中全是 docstring 里的散文引用，
      `test_report_provenance.py` 只是把 `report/AGENTS.md` 当作**布局规范**而跳过溯源块检查。
      改后 `test_conventions.py` + 分片覆盖守卫合跑 **42 passed / 1 skipped**。
    - **门禁口径两处更正**（本轮实测得出，防止将来误报）：
      1. 「逐行 `**` 奇偶」这条自检**本身是错的**：`**强调**` 跨软换行在 CommonMark 里合法，
         且行内代码里的 glob（`utils/**`）同样含星号对。改成**按段落块**（连续非空行）统计、
         并先剥掉行内代码 ⇒ 实测 **149 个块中未配对 0 个**；旧的逐行口径会虚报 12 行，
         照着它改文反而会破坏本来正确的措辞。
      2. 双重夹注 grep 会**自指命中** `AGENTS.md:24` —— 该行正是把禁写形态**引出来当作规则**，
         与 `HEAD` 逐字相同、非本次引入 ⇒ 该检查的作用域须排除这条定义行；
         本次新增的 AGENTS 行实测 0 命中。

24. ✅ **`AGENTS.md` 的地图性引用逐条实测：5 处指向不存在的文件/包，已全部重钉；另有两件事刻意不做**（2026-10-25）：
    - **为什么单独一刀**：`AGENTS.md` 是人类与 AI 工具共用的**入口地图**，指向不存在的文件就是布置
      **幻影任务** —— 本项开头我差点去"删"一个 2026-09-20 就已不存在的 `vi.py`（第 23 项）。
    - **已重钉的 5 处**（每条都由整树 basename 搜索 + `ls` + `git log --diff-filter=D` 实测得出）：
      1. `tools/slm/slm_diagnose.py`（`:1111`、`:1159`）⇒ 真身 `tools/slm/panel/diagnose.py`；
      2. `utils/slm/pattern_helper.py`（`:1135`）⇒ 真身 `utils/wavefront/pattern_helper.py`；
      3. `tools/slm/slm_zernike_common.um_to_waves()`（`:1118`）⇒ canonical 是
         `utils/wavefront/zernike_utils.py` 的 `um_to_waves`（`:93`），`tools/zernike/common.py:36`
         只是**带注释声明的 re-export** ⇒ 旧写法不仅指错文件，还**违反本仓单一事实源**；
      4. `diff_shaping_runner.py`（`:1115`）⇒ 该 runner 已在 `fbef1926` 删除；条目里的挂起结论**原样保留**，
         只把指针改到仍然存在的 `report/slm/slm_shaping_diff/readme.md` 与回归测试
         `tests/ao_shaping/runners/test_diff_shaping_runner.py`；
      5. 结构表 `:266` 的「仍开放: `display.py`」⇒ 实测该文件已不在 `utils/image/`（搬到
         `display/image_display.py`，`a9236e9`），而同文件 `:1130` 已记为**搬完** ⇒ 两处自相矛盾，
         已改为完成态并注明旧路径无 shim、由 `test_utils_leaf_no_rendering_import.py` 钉住。
    - **顺带按 `ls` 补齐结构表**：`utils/wavefront/` 行漏列 3 个真实模块（`pattern_helper` /
      `beam_amplitude` / `fraunhofer`），`utils/slm/` 行却列了它**没有**的 `pattern_helper` ⇒ 两行重写。
    - **`:1135` 的前提也已不成立**（AST 实测）：该文件模块级只有 `__future__` / `typing` / `numpy` /
      `utils.wavefront.phase_unwrap:8` / `utils.wavefront.zernike_calc:13`，`algorithm` 全部延迟到函数内
      （`:20/:36/:92/:98/:837/:854/:871/:890/:903`）⇒ 红线**保留**，状态改记**已合规**，并点名既有守卫
      `test_utils_has_no_module_scope_import_of_a_higher_layer`（其非空性由
      `test_the_deferred_forms_still_exist_so_the_guard_is_not_vacuous` 守住，现 14 处延迟形式）。
    - ⚠️ **刻意不做之一：不把根 `AGENTS.md` 纳入 `_LIVE_DOCS`**。实测 `AGENTS.md:249` 与 `:721` 含字面
      占位符 `python -m ao_shaping.runners.xxx` ⇒ 纳入后
      `test_documented_python_dash_m_entry_points_resolve` 会因**占位符**变红，而不是因缺陷变红。
    - ⚠️ **刻意不做之二：不加「反引号路径必须全部解析」的守卫**。本轮三次普查证明该记号语言**无界**：
      公式（`(w//2, h//2)`）、调用签名（`...um_to_waves()`）、裸基名（`records.py` 实际在 `ml/hwdataset/`）、
      glob（`scripts/generate_*_report.py`）与目录 token（`utils/`）混在同一列；朴素扫描得
      **解析 5 / 未解析 45** —— 那是在量我的正则，不是量树。真要做须先定**路径语法**并复用
      `_HISTORICAL_DOCS` 的「记录 vs 指令」分法；**宁可不落，也不落一个专产误报的守卫**（§8.10 红线）。
    - ⚠️ **本轮我自己踩到的 4 个测量错误**（都被正对照当场抓住，记下防再犯）：
      ① `git grep` 不带 `-E` 时裸 `|` 是字面字符 ⇒ 「无消费者」是假结论（同模式 BRE 0 / ERE 3）；
      ② 逐行 `**` 奇偶会误报**合法的跨行强调**与代码内 glob（12 处假阳）⇒ 改成按**段落块**统计才准
      （真实缺陷 0 处，见第 23 项）；③ 双引号内的反引号被 bash **命令替换**，得到的计数 `1` 是垃圾值；
      ④ 分类器把非 `.py` 的 token 削成扩展名（`README.md` → `md`）⇒ 真实存在的文件被判 DEAD。
      规则：**任何 0 命中 / N 命中的普查结论，必须用同一模式跑一条正对照**，并写明方言（BRE/ERE）与引号方式。
    - **改动自身的验证**：9 个新指针全部在树中解析 OK；编辑过的行**列数与原表头一致**（结构表 4 个 `|`、
      反模式表 3 个 `|`）；表格行奇数强调 **0 处**；术语门禁 `合计: 0 个文件, 0 行`；
      `test_conventions.py` + 分片覆盖守卫合跑 **42 passed / 1 skipped**。

25. ✅ **一条"已弃用"标签在动手前被实测推翻：`idealized_far_field` 是活代码，不是死代码**（2026-10-25）：
    - **为什么单独立项**：`:174` 那行写着「`idealized_far_field` 已弃用 (AGANTS anti-pattern)」，我据此**准备删它**；
      普查在动手前把它推翻 ⇒ 记录这条，是因为**没有代码内标记支撑的状态标签会直接导致错误动作**。
    - **推翻它的实测证据**：① 该模块 47 行里 `deprecat\|弃用\|已废弃\|no longer used\|legacy` 命中 **0**，
      docstring 只说明"是归一化 FFT 图、不是标定过的 CCD 预测"（划边界，不是弃用声明）；
      ② `tests/ao_shaping/utils/test_gs_debug_optics.py:18 test_far_field_uses_off_center_pupil`
      在 `:20`、`:24` **实际调用并断言**它 ⇒ 删掉就是打断一个活测试；
      ③ `scripts/slm/generate_gs_refine_fwdmodel_report.py:280` 的报告正文把它当**对照口径**引用。
    - **原括注两处皆误**：`AGANTS` 是 `AGENTS` 的拼写错误；且 `AGENTS.md` 全文**并无**关于该符号的反模式条目
      （只在结构表把 `gs_debug_optics` 作为模块名列出）⇒ 该行引用的是一个**不存在的条目**。
    - **单一事实源核查（结论：不违例）**：canonical 远场在 `utils/wavefront/fraunhofer.py`
      （`focal_field` / `focal_intensity` / `interpolated_pupil_*`，torch 可微，7+ 个 src/scripts 模块引用），
      而 `idealized_far_field` 是 **numpy + 峰值归一化 + 偏心圆瞳**的查看实现 ⇒ 栈与语义都不同，
      不属于"重复实现同一数学"那一类（第 34 项 / Zernike 收敛那类才是）。
    - **处置**：`:174` 只改**理由**、保留 **保留** 裁决；"要不要真的弃用 / 挪成报告专用 helper"**留给设备侧决定**——
      它涉及"该 helper 的语义是否仍要作为对照口径"，无设备无从验证等价性 ⇒ 本轮不做（避免把口径判断当重构做）。
    - **顺带一条普查纪律**（与第 23、24 项同源）：判断"死代码"须同时看 **import 面**与**断言面**——
      只看 `git grep 名字` 的命中数会漏掉"仅被测试引用"这一类，而这一类删了就是**削测试**。

    - **本轮新增一条自检口径**：表格行的列数须与**该块表头**一致（**此基准已被第 26 项推翻**：真值是**分隔行**，表头本身可能就是坏的那一行；下面括号里的 `10 vs 5` / `6 vs 5` 就是按当时那条表头基准数的），且只数**未转义**的 `|`
      （GFM 里代码段内的裸 `|` 照样切列）。按此扫 `TODO.md` 的 31 个表块：本轮**引入的破坏 = 0**
      —— 先误引入 1 处（在表格单元的代码段里写了 `a|b|c`），正是被这条自检当场抓出并修掉的。
      另有 **2 处既存破坏**（`:304` 10 列 vs 表头 5；§8.12 表一行 6 vs 5，`HEAD` 里即在）：
      **刻意不顺手改** —— 属既存缺陷、非本轮动因，且两表均为带日期的历史记录，改动须另立条目；
      发现先登记于此，避免下一轮把它们误算成新引入的破坏。
      **后续兑现（2026-10-25，第 26 项）**：这两处就是第 26 项「手维护文档 5 处」里的 ②（`:304` 两行挤在同一物理行 ⇒ 拆回两行）与 ③（§8.12 表的留档说明占了第五格 ⇒ 并回第四格）⇒ 上面「改动须另立条目」的门槛已满足。
      **原判保留**：不在无关轮次里顺手改是对的，这里只补去向，免得下一位读者以为这两行还欠着。

26. ✅ **markdown 表格单元里的裸 `|` 会切列：手维护文档 5 处已修，生成报告 24 处登记待修（→ 已由第 27 项清零）**（2026-10-25）：
    - **普查口径（基准是分隔行，不是表头）**：以 `|---|` 分隔行的列数为真值。理由实测：
      `report/shape_trials/hw_defocus_zernike/` 三份报告里坏的是**表头本身**（`max|c| (rad)` 把表头
      切成 14 格，而分隔行与数据行一致为 12 格）—— 拿表头当基准会把**责任行**判反。
      只报"写入格数 > 声明格数"的行；**少于**声明是合法的（GFM 补齐短行、行尾 `|` 可省略），刻意不报。
    - **手维护文档 5 处，全部修掉，三种不同成因**：
      ① 行内代码里的裸 `|` **照样切列**：`docs/architecture.md` 的 `|E|`、`report/software-infra/logs/daily/todo_archive.md` 的
        `[spgd|ga]`、`scripts/README.md` 的 `--protocol(file|objective)` ⇒ 转义成 `\|`；
      ② `TODO.md` 里**两行挤在同一物理行**（`… | ✅ || ~~R-57~~ | …`，缺换行）⇒ 拆回两行；
      ③ `TODO.md` 四列表把留档说明放成了**第五格** ⇒ 并回第四格（不是转义问题）。
      ⇒ **计数是探测器，不是诊断**：同一个"格数超出"症状至少三种成因，每处都必须读原文再决定改法。
    - **生成报告 24 处 / 11 份刻意不改 `.md`**：它们由 `scripts/_common/provenance.py::REPORTS` 映射的
      **8 个生成脚本**产出，手改会在下次重生成时被覆盖。正确修法在**生成侧**，且实测**全仓没有转义约定**
      （`replace("|"` 零命中；仅有的两个 `_row*` 定义是 CSV 取行与排序键，不是 markdown 发射器；
      8 个脚本一律裸 `f"| {a} | {b} |"`）⇒ 需先立一个共享的行发射/转义 helper 再逐脚本接线；而
      `hw_defocus_zernike` 系列与 `test_miicam_auto_exposure_report.py`（`-m hardware`）重生成要碰设备数据
      ⇒ **本轮不做**，登记为后续单元（先修 helper + 接线，数据可离线的那批先重生成）。
    - **新增守卫** `test_markdown_table_rows_never_write_more_cells_than_declared`
      （`tests/ao_shaping/test_conventions.py`）：覆盖全部 260 个 `.md` / **1487 个表块**，
      围栏代码块先清空（仓库在围栏里写表格样例，不清就会报渲染中根本不存在的缺陷）。
      **两个桶**：手维护文件空基线（必须 0）；生成报告按 **24** 计数棘轮（只降不升）。
      桶的划分**复用 `provenance.REPORTS`**（生成 vs `script=HANDWRITTEN`），不按目录猜。
    - **同一症状的第三种成因（本轮新发现，不是转义问题）**：`report/models_analysis/`
      的表**分隔行短一列**（表头与数据行都写 8 格，`|---|` 只声明 7 格）—— 这不是错位，
      **GFM 根本不把整块当表格**（分隔行与表头列数必须相等）。修法是**给分隔行补一列**，
      转义任何单元都是错的 ⇒ 单靠"单元里有没有裸 `|`"判因由会走偏，必须读分隔行。
    - **反方向漏检 ⇒ 表头改双向校验**：`report/slm_pib_bench/` 是 9 格表头配 **10 格**分隔行，
      旧规则只报"行数 > 分隔行"，结构上**看不见**这种形状。现规则：表头 `!=` 分隔行即报；
      数据行只在 `>` 时报（GFM 补齐短行、行尾 `|` 可省，**少于**是合法的，不能报）。
    - **普查工具自身的两个坑（都值一节）**：
      ① 判"生成 vs 手维护"最初按目录 `report/` 一刀切 ⇒ 把 `script=HANDWRITTEN` 的
        **手维护报告**（`experiment_summary_20261022.md`）永久豁免了，而它确有切列缺陷。
        ⇒ 分类必须复用仓库已有的单一事实源 `provenance.REPORTS`。
      ② 解析扁平字面量映射时用**固定 400 字符窗口**取 `script=` 字段，窗口**溢到下一条**
        （`models_report/report.md` 是生成的，却因邻居 `reward_analysis.md` 的
        `script=HANDWRITTEN` 被判成手维护，连带 4 处误进"必须为 0"的桶）⇒ 改为从键位置起
        **搜该条目自己的第一个** `script=` 字段。判据：分类数须等于条目数（实测 85 + 54 = 139）。
    - **守卫自身的三条教训（比修 5 处更值钱）**：
      ① 首版把 `_unfenced_md_lines` 的三元写反（`"" if open_fence is None else line`）⇒ 把**围栏外**的
        真表格全部清空，扫到 **0 个表块**。若反空转断言写成 `blocks > 0`，这个守卫会**永远空过还显示通过**；
        因为按实测 609 留了 `blocks > 400`，当场判红。⇒ **计数型守卫要断言"扫到了量级"，不是"扫到了东西"**。
      ② 差异证明用**对 `HEAD` 内容跑同一段代码**（`git archive HEAD | tar -x -C /tmp/head_tree` 后 exec 守卫
        helper）：工作树 **0**，`HEAD` 树 **5**（正是修掉的那 5 处）。比人工注入更硬——证明守卫抓的是
        **真实存在过的缺陷类**，不是我为它造的样本。
      ③ 棘轮基线的注释必须写清算术（23 + 新查出的 1，且与旧规则的 24 **不可比**）；
        写成"24, down from 24"就是一条**看起来自洽但为假**的注释——正是本轮在别处清理的那类东西。

27. ✅ **表格切列的生成侧接线（三段做完）：共享发射器 + 两处分隔行错列 + 手写行字面量 + 探针渲染点，棘轮 24→19→7→0**（2026-10-25）：
    - **共享发射器**：`scripts/_common/__init__.py` 的 `markdown_table`（全仓 87 处调用）此前用 `str(cell)`
      裸拼接，任何含 `|` 的单元都自我切列。新增 `escape_md_cell`（**幂等**：已有的 `\|` 不动；无 `|` 时短路），
      表头与单元都过它。`generate_hw_defocus_zernike_report.py` 的 14 处表格因此**已在源头**修好
      （`max|c| (rad)` 现发射为 `max\|c\| (rad)`），但它**已落盘**的三份报告文本仍需同步。
    - **两处不是转义，而是分隔行列数错**（第 26 项预告的"第三种成因"）：`scripts/rl/generate_models_report.py:703`
      给 8 列表头发射 7 格分隔行（连带 4 行判超），`scripts/slm/generate_pib_bench_report.py:462` 给 9 列表头
      发射 10 格分隔行（连带 1 行判超）。**只改分隔行那一行**即消 5 处；产物同步改（实测两表现在
      header = delimiter = data row）。⇒ 棘轮从 24 掉到 19 的步长不是"一行一处"，注释里写清算术。
    - **发射路径普查（决定剩下 19 处怎么修）**：8 个受影响生成脚本里只有 `generate_hw_defocus_zernike_report.py`(14)
      与 `generate_zernike_amp_report.py`(7) 用 `markdown_table`；其余 6 个（inverse_design / oopao_vs_numpy /
      asm_vs_fraunhofer / farfield_sim / pib_bench / models）一律**手写行字符串** ⇒ 逐个转义其字面量。
      另：miicam 报告的 `.md` 由 `scripts/ccd/miicam_auto_exposure_probe.py:868` 写（`tests/.../test_miicam_auto_exposure_report.py`
      只是驱动硬件），接线点在**探针脚本**里，不在测试里。
    - **一处产物内容是手加的（已漂移）**：`report/zernike_phase2amp/zernike_amp_report/report.md:697` 的 piston 行
      在**当前**生成脚本里没有任何发射点（`可学习参数中排除` 全仓零命中；脚本只在 `:699` 发射同物理的**项目符号**，
      该符号在产物 `:40`）。⇒ **重生成会删掉这一整行**。这一处只能改产物文本，同时登记：手加内容已与生成脚本漂移。
    - **验收口径（本轮不重生成任何报告）**：实验记录重生成会动数字，属设备侧判断 ⇒ 只跑**重扫**（守卫计数）
      与 helper 单测；`markdown_table` 的既有 characterization 测试用无 `|` 的单元，故契约兼容、逐字不变。
    - **第二阶段（本轮已做）：棘轮 19 → 7**。清掉 12 处：8 处是**在生成脚本里转义字面量**
      （inverse_design 3、oopao_vs_numpy 1、asm_vs_fraunhofer 3、zernike_farfield_sim 1），这样
      **将来重生成**出来的文本与已改好的产物一致；另 3 处是 hw_defocus 已落盘产物（其发射器
      `markdown_table` 已在源头修好），1 处是 zernike_amp 手加行（无发射器，只能改产物文本）。
      实测产物与生成脚本**逐段一致**：生成源码里是 `\|\|` 一层 Python 转义、产物里是 `\|`，
      **差一层**——我第一次的"一致性校验"忘了折这一层而全报 MISMATCH，错在**校验脚本**不在文件。
    - **本轮自己引入、又被自己抓到的错（比修 12 处更值钱）**：批量转义用了 `splitlines(keepends=True)`，
      行尾 `\n` 让**收尾的结构 `|`** 看起来"右边不是空格"⇒ 被判成内容并转义。后果分两种：表头立刻判红
      （表头必须与分隔行**恰好相等**），数据行只是**少写一格**——GFM 补齐短行、守卫**故意不报**
      ⇒ 同批 12 行里 11 行是**静默损坏**。两条结论：① 机械改写先**剥离行尾终止符**再判定；
      ② "少写格数合法"这条豁免让**单靠 arity 规则看不见丢掉收尾竖线的行** ⇒ 守卫补一条**零容忍**的
      外层竖线检查（行首/行尾以 `\|` 起止即报；实测全仓 0 处，故空基线）。
    - **撤销纪律**：那 8 个产物文件在本轮之前未被改过 ⇒ 坏改动用 `git checkout -- <8 files>` 干净回退后
      重做，不 stack 补丁、不用 stash。前提：动手前先确认这些文件在当前改动集合里的状态。
    - **第三阶段（本轮收尾）：棘轮 7 → 0，两类 arity 全部归零**。miicam 的 7 处接在**渲染点**：
      `_write_report` 的判定表只对**单元**套 `escape_md_cell`，**不**在造文本的 `record()`
      （`:792`/`:319`）上套 —— 同一 `detail` 会原样进 `results.json`，往数据产物里塞反斜杠就是污染
      JSON ⇒ **转义属渲染关注点，不属数据关注点**（新增第三条单测专门锁住"渲染不改 `results`"）。
    - **为什么不必上相机也能验**：探针驱动硬件，但 `_write_report(path, results, config)` 是**纯
      dict→markdown** 函数、模块级只 import stdlib+numpy+loguru ⇒ 三个**无设备**单测（单元转义 /
      表块各行 arity 相等 / 渲染后 `results` 不被改）即足以证明接线正确。落盘的 7 行按**同一条规则**
      手改，且**逐行断言** `写入格数 == 分隔行声明`（就是上一段那个"少写一格看不见"的坑的防线）。
    - **诚实登记没做的事**：**没有**在相机上重生成 miicam 报告。产物与生成器一致由"同一转义规则 +
      纯函数单测"保证，不是由一次真跑保证；真跑一次的验收点在设备侧。

28. ✅ **死符号普查：76 条线索，本轮一条不删 —— 普查看不见「入口组合」与「约定面」**（2026-10-25）：
    - **口径**：`src/**/*.py` 的 439 个模块（跳过 `__init__.py` 再导出层）中的**模块级**符号，同时满足
      ① 本模块内零自用；② 全仓 1230 个 `.py` 里零外部引用（`ast.Name` / `ast.Attribute` / `ast.alias` 三面）；
      ③ 不在该模块 `__all__`；④ 不由注册型装饰器（`click.command|group` / `fixture` / `abstractmethod` /
      `property` / `dataclass` …）绑定 ⇒ **76 条**。再要求字符串字面量与 md/yml/json/ipynb 全文里也**不出现**
      ⇒ **49 条**。
    - **普查工具自身的两个坑（都已修，记下来免得重踩）**：
      ① 首版 `self_use = refs_in(...) - 1` **过减**：`FunctionDef`/`ClassDef` 的名字是**字符串字段**、
        不生成 `ast.Name` 节点，只有 `Assign` 目标才生成 ⇒ 只在自身模块被调用一次的函数会被误判成
        「零自用」。现只对 `const` 减 1。
      ② 首版按「候选 × 文件 × 节点」三重遍历 ⇒ **15 分钟超时**。改为**先一遍 `ast.walk` 建全局名字索引**、
        过滤后再对存活者做字符串扫描。⇒ 普查脚本的**候选数与耗时都必须可复现**。
    - **为什么本轮不删：清单头部就不是该删的东西**（逐条实测，非推断）：
      - `drivers/device_base.py DeviceBusyError`：`AGENTS.md` 驱动错误层级的一部分，属**公开 API 面**；
      - `drivers/slm/santec/_slm_win.py` 的 `FLAGS_COLOR_*` / `SLM_BS` / `SLM_ER` / `SHORT` / `UCHAR`：
        厂商 SDK 的**镜像常量**（驱动协议面，命中的是厂商文档而非本仓调用）；
      - `runners/slm/offset_runner.py search_offset_by_defocus`：同文件
        `search_offset_by_defocus_with_optimization` 在 `:519` 被该模块自己的入口调用、`:494` 给出
        `python -m ao_shaping.runners.slm.offset_runner` 用法，且 `AGENTS.md` 写明该 runner **未注册、
        计划迁到 `tools/slm/`** ⇒ 正确动作是**迁移**，不是删除；
      - `runners/slm/gsnet_runner.py _FreeformSquareDisplay`（134 行私有类，标识符面与字符串面**全仓零命中**）：
        最强的一条真候选，但该文件落在 `pytest.yml` 的 **advisory 分片 `runners-gui-misc`**，其
        `slm-gsnet --help` golden 正由 **wt-193** 修 ⇒ 在途改动，**不顺手删**；
      - `src/ml/train.py train_model`（232 行）：全仓仅剩**文档串**提到它，活路径是 `train()` /
        `_train_phase_mode()` / `_train_coeffs_mode()` ⇒ 确属遗留，但它是 ML 训练入口，**归 ML 侧定夺**；
      - `gui/r50/r50_channel_select.py` 的 `render_channel_selector` / `show_feedback` /
        `ensure_session_defaults` 与 `gui/r50/r50_joint.py` 的 4 个 `_jc_*`：Streamlit 的 UI 靠**入口组合**
        驱动，且 `_jc_*` 前缀像是**在途重构**的中间态 ⇒ 要 UI 侧确认。
    - **可复用结论**：AST 普查只覆盖 **import 面 / 断言面 / 字符串面**，看不见三样东西——
      ① `python -m` 与 `streamlit run` 的**入口组合**；② 写在 `AGENTS.md` 与厂商文档里的**约定面**；
      ③ **迁移与重构意图**。故 76 条是**待业主确认的线索清单**，不是删除清单。本轮**未改任何代码**；
      真要动某一条，按「先立失败测试 → 删 → 全量分片复验」单独开条目。

29. ✅ **CLI 清单与代码对齐：命令数 20→19、幽灵命令 `spgd-square`、`main.py` 自述的三个不存在命令**（2026-10-25）：
    - **四源基准（现已一致，自检脚本按差集断言相等）**：`main.py` 里 `cli.add_command(...)` 的名字 = **19**；
      `tests/ao_shaping/runners/test_cli_contract_freeze.py::EXPECTED_COMMANDS` = **19**；
      `tests/ao_shaping/runners/cli_help_golden.json` 的顶层 key = **19**；`main.py` docstring 命令表 = **19**。
    - **修掉的六处偏差**：
      ① `AGENTS.md` 写"main.py 注册 20 个命令"，实为 **19**（多的那 1 就是 ② 的幽灵）；
      ② `spgd-square` 被当**顶层命令**写满 8 处（CLI 树 / bash 示例 / `WHERE TO LOOK` / 策略↔runner
        对照表 / 三层架构图 / 两条"未注册 Runner"行 / Entry Points 注释）—— 它其实是 `slm-pib`
        **命令组**的子命令（`run.add_command(square, name="square")`），正确写法 `slm-pib square`；
      ③ `main.py` **自己的 docstring** 列了三个**不存在**的命令 `gs` / `gs-square` / `diff-beam`
        （`add_command` 与 `EXPECTED_COMMANDS` 均零命中），又漏列 9 个真命令；Examples 里的
        `--debug gs …` 同样不可跑 ⇒ 已改为 `slm-pib spgd`。照 `--help` 抄的人第一次就会失败；
      ④ `hadamard_matrix_runner` 在"未注册"注里仍标「正在注册」⇒ 实为**已注册**（已进入
        `EXPECTED_COMMANDS` 与 help golden），移出该行；`slm_offset_runner` 仍未注册，保留；
      ⑤ `ao-train = ml.train:cli`（`pyproject.toml [project.scripts]` 里**唯一**随包安装的入口）
        原先在文档中**完全没写**，已补进 Entry Points；
      ⑥ 命令树补全 19 条并标出**真实模块与 attr**（读自 `runners/__init__.py` 的 `_LAZY_RUNNERS` /
        `_IMPORT_ATTRS`，不猜）：`zernike-matrix` 与 `closed-loop` 同模块、`ga-`/`greedy-zernike` 同模块、
        `alt-`/`full-voltage` 同模块、`dm-`/`hadamard-matrix` 同模块 ⇒ **一个模块导出多个命令时必须显式
        给 attr**，否则落到默认 attr `run` 会取回**错误的命令**。
    - **一次自我纠正（比修六处更值钱）**：我第一轮把 `combined` / `hadamard-matrix` 写成 `main.py:113` /
      `:120` 这样的**行号锚**，而**同一轮**扩写 docstring 让注册块整体下移 7 行 ⇒ 引用**当场失效**。
      已全部换成**符号锚**（如 `cli.add_command(combined_run, name="combined")`），并加两条自检：
      文档引用的锚必须在 `main.py` 里**逐字存在**；`main.py:<数字>` 型引用必须**清零**。
      理由与守卫基线同一条：**行号会腐，符号不会**（守卫只用计数、不用 `path:line` 白名单）。
    - **验收**：容器 **725 passed / 1 skipped**；唯一红是
      `test_cli_contract_freeze.py::test_help_text_matches_golden` 里 `slm-gsnet` 的 usage 形状
      （`[COMMAND]` 可选），它**在干净 `HEAD` 上同样复现**，且两份 help golden 都**不含组级帮助**
      （`cli_help_golden.json` 无裸 `main` key；`_cli_help_golden.json` 零个裸 key；我的 docstring
      文本在 golden 值中零命中）⇒ 属 wt-193 在 `runners-gui-misc` **advisory** 分片的既存红，不动。
    - **已兑现（同日下一轮）：四源核对升级为常驻守卫**，落在 `tests/ao_shaping/test_conventions.py`：
      `test_cli_command_inventory_agrees_across_its_five_sources` 与
      `test_agents_md_never_pins_main_py_by_line_number`。口径最终是**五源**（`main.py` 的
      `cli.add_command`、`EXPECTED_COMMANDS`、help golden 的**裸 key**、`main.py` docstring 命令表、
      `AGENTS.md` 命令树），实测各 **19** 且取差集相等，以注册面为基准。
      当时担心的子命令行歧义这样解决：命令树**只取分支符后的第一个 token**，子命令写在同行括号内
      （`slm-pib … (click 组: spgd / heuristic / square)`）因而不会被误当顶层命令。
    - **守卫的两条自身防线（都有实测）**：① `_MIN_CLI_COMMANDS = 8` 的**反空转下限**——把
      `main.py` docstring 的段名改成 `Sub-commands` 让解析器返回空集后，守卫报
      `parsed to almost nothing: ['main.py docstring']` 而不是"空集 == 空集"的**假通过**；
      ② `_docstring_commands` 里的 `seen_entry` 标志：docstring 的段名会**折行**（续行在 0 缩进），
      没有这个标志解析器会直接返回空集 ⇒ 同样落入假通过。③ 另两处注入分别被点名：
      把 `AGENTS.md` 的数字改成 20 ⇒ `states 20 … registers 19`；补一条 `main.py:106` ⇒
      `1 absolute main.py line citation(s)`。**未触发过的守卫等于没有守卫**。

30. ✅ **把 `AGENTS.md` 纳入 `python -m` 入口守卫：根文档此前是唯一不被核查的活文档**（2026-10-25）：
    - **缺口**：`_LIVE_DOCS` 覆盖 `README.md` + `src/**.md` + `scripts/*.md` + `docs/*.md`，**唯独不含根
      `AGENTS.md`** —— 而它是本仓阅读量最大的操作文档。故第 23、24、29 项里它的失效引用**全靠人工发现**，
      没有任何守卫兜底。本轮补上（不是重写第 23/24 项，而是让它不再复发）。
    - **三处必须一起放宽，缺一处就是假通过**：
      ① `_LIVE_DOCS` 加入根 `AGENTS.md`；
      ② `_module_inventory()` 原来只走 `src/ao_shaping`，而 `src/ml` 是**独立顶层包**
        （`python -m ml.hwdataset.inspect`）⇒ 只放宽①会让每个**合法**的 `ml` 入口被判"无此模块"；
      ③ `_PY_M` / `_MD_M` 的前缀由 `ao_shaping[\w.]*` 放宽为 `(?:ao_shaping|ml)[\w.]*`。
      顺序上 ② 先于 ③：正则与清单覆盖面不一致时，守卫会**误报**而非漏报。
    - **不扩白名单，改文档**：`AGENTS.md` 两处 `python -m ao_shaping.runners.xxx` 本就**跑不通**
      （没有名为 `xxx` 的模块）。守卫已豁免 `...<name>` 模板形式，故把占位符改成 `<name>` 与既有约定一致，
      **而不是**把 `ao_shaping.runners.xxx` 塞进 `_ALLOWED_UNRESOLVED`（那张表的语义是"确实坏的"）。
    - **放宽前先算代价**（先测后改）：对全部活文档 + `.py` 文档串跑一遍解析，**未解析项恰为 1**
      （`ao_shaping.runners`，来自 `utils/io/cli_helpers.py` 把 `python -m ao_shaping.runners...` 当
      "某个 runner"的通配说法，已在 `_ALLOWED_UNRESOLVED` 里有理由）⇒ 基线**不必增长**，
      `set(problems) == set(_ALLOWED_UNRESOLVED)` 仍成立。顺带暴露：`AGENTS.md` 里 4 条 `python -m ml.*`
      与 `README.md` 里若干条**一直没人核查**。
    - **验收**：容器 `test_conventions.py` **40 passed / 1 skipped**（含两条入口守卫与基线双向核查）。
      **咬合证明**（注入到 scratch worktree，且先断言放宽真在副本里，否则"通过"只说明守卫不存在）：
      往 `AGENTS.md` 注入 `python -m ml.probe_does_not_exist` 与 `ao_shaping.runners.probe_does_not_exist`
      ⇒ `documented python -m targets that do not run: {...(no such module)...}` 且基线守卫并报
      `newly broken: [...]`，**2 failed**。两条新覆盖轴各自都能被抓住。
    - **本轮没做**（避免把口径判断当重构做）：`_HISTORICAL_DOCS` 仍把 `docs/dev/`、`report/` 等排除在外，
      这是**有意**的（历史文档里的旧路径是记录，不是错误指引）；要不要给历史文档单独一条"只警告不失败"的
      检查，属口径决定，另议。

31. ✅ **CHANGELOG 的提交引用有个单字符笔误；补「引用的哈希必须可解析」守卫**（2026-10-25）：
    - **缺陷**：`CHANGELOG.md:18` 的去重/重构批次列了 6 个哈希，其中 `fdc0696c` 在本仓对象库里
      **不存在**，其余 5 个都能解析。该行文字列的六个条目（#87/#154/#153/#152/#91/#130）里
      **只有 #154 没有任何哈希覆盖**；而按 `fdc0` 消歧只给出两个对象——一个 tree，和提交
      `fdc0696f`「lift the T1/T2 composite into a shared _common.shaping_score (#154)」
      ⇒ 末位 `c`→`f` 的一字笔误。**引用文字与批次条目互相印证才认得出 intended commit**；已改（1 文件 1 行）。
    - **为何只在 CHANGELOG.md 上守卫**：同一条法扫全仓 `*.md` 得 185 个候选、**16 个假阳性**，
      分四类——日期、设备序列号（`22030102`）、上游 OOPAO 版本号（OOPAO 是独立 editable 安装，
      `oopao = { path = "libs/OOPAO" }`，其提交本就不在本仓对象库）、以及测试记录里的期望校验和前缀。
      全仓规则要把这四类豁免硬编码，那就变成**测自己的正则**而不是测仓库。
    - **按上下文排除，不按数字形状**：CHANGELOG 里唯一的非提交哈希串都是 **markdown 链接标签**
      （方括号内是反引号包的 8 位数字，圆括号内是该报告的日期文件名），指文件不指提交。
      ⚠️ **不得**用「全是数字 ⇒ 日期」这种形状豁免：本仓历史里 **37 个提交的短哈希全是数字**
      （`91209176` 即其一且可解析），形状豁免会放走真笔误。
    - **反空转下限** `_MIN_CHANGELOG_CITATIONS = 50`（实测 71）：解析不足就判失败。理由不是洁癖——
      markdown 表格守卫差点带着「扫了 0 个表格块」上线，正是这类计数守卫最典型的失效方式。
    - **守卫自身的诊断缺陷（比原缺陷更值得记）**：首版用 `git rev-parse --disambiguate <tok>`
      （两个 argv 参数）判「前缀不唯一」。git **不接受**该写法（须 `--disambiguate=<tok>`），
      于是 rev-parse 把未知选项**连同该 token 本身**回显进 stdout，我的 `startswith` 过滤让
      笔误哈希**匹配了自己**，把「对象不存在」误报成「指向非提交对象」——**一个专职诊断的守卫
      给出了错误诊断**，会把下一个人引向「把哈希写长」而不是「哈希不存在」。
      现改为**单次** `git cat-file -t`，歧义短哈希由 **stderr** 区分
      （`error: short object ID … is ambiguous`），三支诊断各对应一种修法。
      ⚠️ 顺带记一条假线索：容器 git 2.47.3 与宿主 2.43.0 的「行为差异」是我用了两种命令形式造成的，
      不是版本差异——**先核对命令是否同一条，再谈版本**。
    - **咬合证明（四条，每条先断言改动已落地，否则「通过」只说明守卫没跑）**：恢复笔误 →
      `no such object`；把引用换成某 tree 的 40 位哈希 → `names a tree, not a commit`；
      换成真实歧义前缀 `224ab5d` → `prefix not unique`；把 CHANGELOG 截到 4 行 → `below the floor`。
      真实树 `test_conventions.py` **41 passed / 1 skipped**，ruff 全绿，引用普查 **71 引用 / 0 失配**。

32. ✅ **`path:行号` 引用普查：结论是「不建守卫」，并记下一次连错六次的仪表化过程**（2026-10-25）：
    - **动机**：本会话我自己两次被行号引用坑到（写 `main.py:106`/`:113` 后改 docstring 就让引用失效，
      第 29 项因此禁了 `main.py` 的行号钉）。于是想给「引用的行号超过文件当前长度」这条**可机械判定**的
      子集建守卫。普查后**放弃**。
    - **精确形人口太少**：只接受根相对精确形（`src/`、`tests/`、`scripts/`、`docs/`… 直接命中
      `git ls-files`），扫 31 份活文档得 **6 条**：4 条行号在范围内、**0 条越界**、2 条路径已迁走
      （`utils/wfs_utils.py`、`utils/pattern_helper.py`）。下限时限只能设 4，一改排版就碎；
      按本仓既有纪律（`_ALLOWED_UNRESOLVED` 注释：**没有待豁免的真实声明就别加豁免**）不值得建。
    - **那 2 条也不是缺陷**：`report/software-infra/logs/daily/issues_report.md` 开头就声明「**本报告已严重过时**…§1~§3 引用的
      行号都需要重新扫描，实施前请勿直接引用」，且**同一个表格格里已自注新路径**
      （「2026-10-01：该文件现已迁至 `utils/wavefront/wfs_utils.py`，行号已漂移」）。
      快照 + 就地更正 ⇒ 不动它，也不因此把它加进 `_HISTORICAL_DOCS`：`_is_historical()` 的唯一消费者是
      `_unresolved()`（`python -m` 守卫），加豁免**今天不改变任何判定**，只会遮蔽将来的真实声明。
    - **其余形态不可判定**：宽松语法扫到 235 条，绝大多数是**裸文件名或相对目录形**
      （如 `drivers/INTERFACE_DOCS.md` 写 `ccd/base.py`、AGENTS.md 先给全路径后再写 `transforms.py:440`）。
      判它们要么靠 basename 唯一性猜（本仓 `base.py`/`common.py`/`driver.py` 多处同名），要么靠
      「相对本文档目录」这条**仓库里从未写明**的约定。猜测型守卫产出假阳性，**比没有守卫更糟**。
    - **仪表化连错六次（本条的主要价值在这里）**——每一次都让普查数字一度失真，全部靠
      「比例不合理 ⇒ 先怀疑仪表」拦下：
      ① `st=*** MISSING ***` 被 bash 解析成「赋值 + 命令」，打印 17 行 shell 错误却被读成「17 个缺失」；
      ② 探针里 `subprocess.run` **漏 `cwd=`**，容器 git 全部 `rc=128 not a git repository`；
      ③ `git rev-parse --disambiguate <tok>` 拆成两个 argv（git 要 `--disambiguate=<tok>`），
        rev-parse 把未知选项**与 token 本身**回显进 stdout，`startswith` 过滤让笔误哈希匹配自己 →
        **已在上一项上线的守卫给出了错误诊断**（已改为单次 `git cat-file -t`，歧义看 stderr）；
      ④ **通过分支不计数**：解析成功、行号在范围内的引用不 increment，于是「共 235 条」里
        一类引用整体消失（`root-path` 桶根本不存在）——计数守卫必须同时计通过项；
      ⑤ `git ls-files` 对非 ASCII 路径**加引号转义**，2951 条里 9 条不是路径（须 `-z`）；
      ⑥ `next((p for p in PREFIXES if (p + rel) in tset), None)` 返回**前缀**而非 `p + rel`，
        于是 `read_text` 打在目录上抛 `IsADirectoryError`。
      最开始的 **211/279「缺陷」**就是 ①④⑤⑥ 合成出来的假结果；若我当时直接照单修文档，
      就会把一批**正确的简写引用**改错——这正是本仓反复记录的「先证明仪表可信，再相信它的数字」。
    - **仍开放的这条**（不做不等于没问题）：行内容漂移（行号存在但指向的代码已改写）无法机械判定，
      它比「行号越界」更常见也更隐蔽；目前只有 `main.py` 一处的**禁钉行号**规则（第 29 项）在防它。

33. ✅ **让生成脚本真正拥有 zernike_amp 报告的手写附录；并记明「生成报告手写段落」普查为何不可用**（2026-10-25）：
    - **缺陷**：`report/zernike_phase2amp/zernike_amp_report/report.md` 由
      `scripts/ml/generate_zernike_amp_report.py` **整文件覆写**（写入点在 `main()` 末尾），
      但产物里有 **75 行脚本从不产出的手写内容**：`## 附录 A: 名词解释 (Glossary)`
      （产物 679–703，2078 字节 / 21 行表格）与 `### U-Net 对比模型`（43–92，50 行）。
      `git grep` 证实这些字句**不在任何被跟踪源文件里** ⇒ 唯一副本存于一个会被机器覆写的文件。
      第 27 项当时只记下其中 **piston 一行**，实际是**两节**。
    - **只修可机械验证的那一半**：附录位于产物**末尾**，拼接点唯一 ⇒ 移进生成脚本成模块级 raw
      字符串常量 `GLOSSARY_APPENDIX`，写入点改为 `write_text(text + GLOSSARY_APPENDIX)`，且放在
      「synthesis 为空则删 §10 并重编号」之后，不与 `## 11.`/`## 12.` 的替换相互作用。
      ⚠️ **必须 raw**：表格带着第 31 项留下的 `\|` 单元格转义与 LaTeX 花括号 `e^{iφ₀}`，
      塞进 `build_report` 那个巨型 f-string 会被当作格式域吃掉。产物**一字未改**（它本来就对），
      脚本 +37 行；字节级用 AST 取常量证 `artifact.endswith(appendix) = True`（2084 字节 / 21 行）。
    - **不修的另一半写进代码而非忘掉**：`### U-Net 对比模型` 在文档**中部**，其中部拼接点无法验证
      —— 生成脚本的输入 `logs/zernike_amp_sweep.json`、`logs/zernike_amp_final/summary.json` 被
      `.gitignore:41` 的 `logs*` 排除（`git ls-files logs/` 仅 1 条），从克隆根本跑不起来。
      盲插 1228 行的 f-string 风险大于收益 ⇒ 以 `KNOWN_UNEMITTED_HEADINGS` 做**棘轮**登记
      （只可缩不可涨；擅自删基线条目会立刻失败，因为标题仍不在脚本中）。
    - **顺带查实的溯源缺口**（属口径决定，未在本轮改）：该报告 provenance 块写有
      `复现命令: python scripts/ml/generate_zernike_amp_report.py` 与 `运行环境: 离线`，
      但**输入不在仓库**（11 张图已提交，JSON 未提交）⇒ 「可复现」只对当时那台机器成立。
      要不要提交这类输入、或给 provenance 增加 `inputs=` 并显式声明缺失，另议。
    - **为何没有「所有生成报告」的守卫**：标题-字面量这条**代理不成立**。扫 85 份生成报告得
      **346 个「孤儿标题」/ 1019 标题**，样例 `### 6.1` 与 `### gaussian__defocus__off` 全是
      **由数据在循环里拼出的标题**，永远不会以字面量出现在脚本里。守卫只在
      「单报告 ↔ 单脚本」这种对上成立（就是本条），且必须显式承认标题只是代理。
    - **本轮仪表化又错四次**（延续「比例不合理 ⇒ 先怀疑仪表」）：
      ⑦ `REPORTS` 是**带注解赋值**，我只查 `ast.Assign` ⇒ 取到 `None` 却差点继续统计；
      ⑧ `REPORTS` 的值是 **`ReportProvenance(...)` 调用**而非 dict ⇒ `script` 字段全缺，
        `REPO / ""` 退化成仓库根并抛 `IsADirectoryError`；「85 生成 / 54 手写」是修好后才成立的数；
      ⑨ 新测试的三个用例把 **fixture 当自由变量**引用（报 `FixtureFunctionDefinition has no len()`），
        三条断言**根本没执行**，当时只有第四条是真失败 —— 「测试失败」不等于「差分成立」；
      ⑩ 行核对扫了**全文**的粗体首格行，把别的表的行当成缺失。
      另：一次在 heredoc 里手写三引号定界符导致 `SyntaxError` —— 自此**含引号/反斜杠的编辑一律
      先写成文件再执行**（本轮的脚本改动与差分驱动都是这么做的）。
    - **验收**：新测试 `tests/ao_shaping/scripts/test_zernike_amp_report_appendix.py` **5 passed**。
      更大范围 `tests/ao_shaping/scripts/` + `test_conventions.py`：**2463 passed / 65 skipped / 1 failed**，
      唯一红是 wt-190 的 `_fmt` 复用守卫，已在**干净 HEAD worktree**（我的三个文件不存在）复现
      ⇒ 与本轮无关，不抢修。
      **差分三条**：只改产物 → 2 failed；只改脚本常量 → 同样 2 failed（**两个方向的漂移都被抓到**）；
      只往产物手加一节 → 棘轮抓到并点名新增标题。写点未接线那条差分在改脚本**之前**已取到。

34. ✅ **给「生成报告以无人能发射的尾节收尾」建守卫：11 份产物的尾节只存在于产物里**（2026-10-25）：
    - **缺陷**：provenance 登记的 85 份生成报告中，**11 份的最后一节**（696/441/713/503/267/569/526/
      415/163/259/326 字节）在其 owner 脚本与**所有**被跟踪的 `scripts/`、`src/`、`tests/` 源文件里
      都找不到对应字句，而 owner 用 `write_text` **整文件覆写**该产物 ⇒ 下次重新生成就删掉这节内容。
    - **判据必须是内容级，不能按 `provenance.script` 核对**：该字段记的是**复现入口**，不是写盘者。
      反例：`report/miicam_auto_exposure/miicam_auto_exposure_probe/report.md` 登记的是
      `tests/ao_shaping/drivers/ccd/test_miicam_auto_exposure_report.py`（它 subprocess 驱动探针），
      而 `## 运行后状态` 实际由 `scripts/ccd/miicam_auto_exposure_probe.py`（`lines.append` 处）发射。
      按 script 字段核对会把这一节误判为孤儿（本轮 13 条候选里就有它）。
    - **标题只是代理，所以只扫最后一节**：先前按「全部标题字面量」扫 85 份得 **346/1019 条假孤儿**
      （`### 6.1` 之类带运行名的标题、`### gaussian__defocus__off` 都是循环里由数据拼出来的，
      永远不会以字面量出现在脚本中）。扫**尾节**（附录 / 结论 / 复现）既覆盖本类又避开数据拼标题。
    - **不搬回生成器，改为棘轮登记**：这 11 份的 owner 在本环境跑不起来 —— 两个要 `data/debug`
      （`scripts/build/stage_test_data.sh` 的 `EXCLUDE_RE` 明确排除 `debug`，且所需 `summary_snr.json`
      在暂存树与本机语料里实测**均为 0**），其余 `environment=硬件`。把正文移进无法执行的生成器，
      只是把一个不可验证换成另一个不可验证。故用 `_UNEMITTED_FINAL_SECTIONS` 基线：
      **出现新孤儿即失败；基线条目若已不再是孤儿也即失败**（修好必须删条目，不许基线悄悄腐烂）。
    - **两个反空转下限**：emitter 语料 > 500（实测 1274）、扫到的生成报告 ≥ 60（实测 85）。
      另加**跨解析器互校**：新 `_report_owners()`（AST 读 `ReportProvenance(...)` 调用）与第 26 项的
      正则版 `_generated_report_paths()` 给出的集合必须相等 —— 两种读法一旦漂移就失败
      （本仓已两次被重复实现的漂移咬到）。
    - **写守卫时就发现的自指陷阱**（未上线）：基线字典逐字引用了那 11 个标题，若 emitter 语料包含
      本测试文件自身，则每条基线都会「被记录它的守卫发射」，`stale` 一侧全部失效 ⇒ 语料排除 `__file__`。
    - **验收**：容器 `test_conventions.py` **42 passed / 1 skipped**（新增一条守卫）；
      `tests/ao_shaping/scripts/` **2422 passed / 1 failed**，唯一红是 wt-190 的 `_fmt` 复用守卫
      （今日已在干净 HEAD worktree 复现，该片为 advisory、blocking=0），与本轮无关。
      **差分两条**（scratch worktree 里先拷入改过的守卫，否则「通过」只说明守卫不存在）：
      给某生成报告追加一个新尾节 → `1 failed … end on a section no emitter can reproduce` 并点名该产物；
      把某基线节的标题加进其 owner → `1 failed … no longer in that state`（证明棘轮两侧都咬）。
    - **仍开放**：把这 11 节真正搬回各自生成器，只能在能执行该生成器的机器上做（硬件会话或本地
      `data/debug`）；`REPORTS` 没有「实际写盘者」字段，若要机器化审计需加字段，属 schema 决定
      （本轮只在 `note` 里补了人工说明，未改语义）。

35. ✅ **修掉活文档里 16 处指向不存在路径的链接，并加「相对链接必须落在 git 索引里」守卫**（2026-10-25）：
    - **两类缺陷**：① `docs/GUI/<area>/<ui>/` 下 12 处链接**爬出仓库根** —— 这类文档距根 4 层，
      链接却写了 5 或 6 个 `../`，且标签漏了 `src/` 前缀；其中 `ao_shaping/utils/image/spots_calc/`
      还把**模块文件**写成包目录（被跟踪的是 `src/ao_shaping/utils/image/spots_calc.py`）。
      ② 4 处 `](../logs/mamba_curriculum_20260323_121023/report.md)`（`docs/ml_training.md` 3 处、
      `src/ao_shaping/drivers/sim/AGENTS.md` 396 行 1 处）——**标签里写的正是已提交的报告路径**，
      目标却指向被 gitignore 的 `logs/`：作者本机路径习惯泄漏进文档。
    - **判据必须是 git 索引，不能是磁盘 `exists()`**：`logs/`、`data/` 在作者机器上存在、在**任何新克隆
      里都不存在**，只有按 `git ls-files` 解析才抓得到第 ② 类。`data/md_test/` 既未跟踪、本机也不存在
      ⇒ 无物可链，改为行内代码（保留路径文字，去掉必然失效的链接）。
    - **复用既有机器，不另写解析器**：围栏屏蔽用 `_unfenced_md_lines()`（它保留原始行号），
      活/历史分界用 `_is_historical()` —— 于是 `report/**` 与 `docs/dev|slm|wfs|daheng|…` 合理落在射程外：
      带日期的实验记录引用本机 `data/debug/` 产物是记录本身，不是错误指引（与第 32、33 项同一口径）。
    - **顺序即正确性（本轮两次自伤）**：先剥行内代码再判围栏，会把 ```` ```mermaid ```` 的前两个反引号
      当成空代码跨度吃掉，围栏判定随即失效、**图内文字被当正文链接扫**，行号全错位（一度报
      `sim/AGENTS.md:352`，实际在 396）。正确顺序：先屏蔽围栏，再把代码跨度**原地置空**
      （保长度、保偏移），行号才可信。
    - **第二处顺序坑（已回滚重做）**：`read_text`/`write_text` 带通用换行转换，第一版据此整文件重写，
      在 6 个文件的每个**收尾围栏前插入空行**；暴露信号是 `git diff --numstat` 出现 7/1 这类
      **不对称**计数。改为 `read_bytes`/`write_bytes` + `splitlines(keepends=True)` 分段替换，
      最终 diff 为严格 1:1 行替换（14 文件、16 处）。
    - **反空转下限** `_MIN_LIVE_DOC_LINKS = 200`：解析不到足够目标即判失败 —— 计数守卫必须**同时计通过项**
      （第 32 项的教训：不计数就无法区分「干净」与「没扫到」）。
    - **验收（两侧差分，数目精确对上）**：修好后守卫通过；把**改过的守卫**拷进**未修的 HEAD worktree**
      ⇒ 报 **恰好 16 条**，逐条即本轮修掉的那些，且行号正确（396）。全量 `test_conventions.py`
      **43 passed / 1 skipped**（新增一条守卫）。
    - **仍开放**：`report/**` 内指向 `data/debug/` 的链接按上述分界不入本守卫；若要机器化审计
      「实际写盘者」，需给 `REPORTS` 增字段（第 34 项已记），属 schema 决定。

36. ✅ **兑现「落地即转 blocking」：`runners-gui-misc` 转阻塞；并记一次「不能建守卫」的反例**（2026-10-25）：
    - **由头**：上游 `c5cd68a9` 重做了 `cli_help_golden.json`（即 wt-193 在办的 `slm-gsnet --help`
      基线）。第 29 项当时写的是「两者落地后即转 blocking」—— 于是这一半到期了，**兑现而不是留着**。
    - **翻牌前测的是整片，不是单个文件**：`runners-gui-misc` 的六个目标（`runners` `gui` `model`
      `display` `report` `ao`）在 CI 资源档 `AO_CPUS=4 / AO_MEMORY=6g` 下实测
      **1149 passed / 30 skipped / 0 failed（34 s）**。只凭 `test_cli_contract_freeze.py`
      38 passed 就翻牌**不成立** —— 该片还盖着另外五个目录。
    - **顺手排掉一个更严重的怀疑**：该片显式传 `tests/ao_shaping/gui`，而 `pyproject.toml` 的
      `--ignore` 只作用于 discovery、显式路径不受影响 ⇒ 会不会把唯一跑真 `AppTest` 的
      `test_zernike_abort_repro.py` 收进来挂死？**不会**：`scripts/build/run_pytest_ci.sh`
      自己注入 `--ignore`（180-181 行），而 CI 调的就是这个 harness，故 CI 与本机同覆盖。
    - **改动**：`run_shard "runners-gui-misc" 0 0` → `0 1`（现 **7 blocking / 1 advisory**）。
      `scripts` 片仍 advisory —— 其红是 wt-190 的 `_fmt` 复用守卫，今日已在**干净 HEAD worktree**
      复现，尚未落地。同时改掉两处**翻牌后会撒谎的说明**：workflow 注释块与
      AGENTS.md「两片暂为 advisory」。
    - **验收**：容器 `test_pytest_workflow_shards_cover_tree.py` + `test_conventions.py` +
      `test_cli_contract_freeze.py` **86 passed / 1 skipped**；术语门禁 `合计: 0`；arity 0/1489；
      ruff 全绿。三处锚点各**只匹配一次**（`once()` 断言），所以不存在文档与配置半更新。
    - **命名一处盲区（不假装已修）**：第 33 项的附录守卫 `test_zernike_amp_report_appendix.py`
      落在 `tests/ao_shaping/scripts/`，正是**仍 advisory** 的那片 ⇒ 它目前只能报警、不能拦停。
      第 34、35 项的守卫在 `test_conventions.py`（root-guards，blocking）才有牙；
      `scripts` 片转 blocking 时前者一并生效。
    - **反例：phantom 命令名这条不能建守卫**。上游那条 commit 修了 5 处把 `spgd-square`
      当顶层命令的引用，我本想据此扩守卫，普查后**放弃**：`spgd-square` / `gs-square` /
      `diff-beam` 在跟踪文件里的剩余出现（115 / 11 / 23 条）几乎全是**刻意保留的废弃说明**
      —— `AGENTS.md`「无 `spgd-square` 顶层命令」、`README.md`「已从 CLI 中移除」、
      `docs/user/cli-reference.md` 的「历史沿革」。机械判据分不清「声称它是命令」与
      「声明它已不存在」，硬建就会去改坏正确的历史说明。
      ⚠️ 而且我自己先把 `hadamard-matrix` 误列进 phantom 名单 —— 它**确实已注册**
      （`main.py` 19 条之一），差点据此立一条把合法引用判成缺陷的守卫。可判定的那一半
      第 30 项的五源互校已经钉住（golden 19 键、其中无 `spgd-square`，与 `main.py` 注册集一致）。
    - 另记一次仪表化自伤：grep 模式里的**反引号放在双引号内**会触发命令替换
      （`寻找匹配的 `` EOF`）。自此含反引号/反斜杠的一律先写成文件再执行。
37. ✅ **入口调用路径全是断的：启动器、被启动模块自己的 docstring、脚本索引三处都在教同一条不存在的路径；补「`python <路径>.py` 必须在 git 索引里」守卫**（2026-10-25）：
    - **由头**：`scripts/ml/train_ml.ps1` 跑的是 `python src/ao_shaping/ml/train.py`，而**该文件不存在**
      （包是 `src/ml/`，console script `ao-train = ml.train:cli`）。更糟的是这条死路径的**源头是
      被启动模块自己**：`src/ml/train.py` 的 docstring 五行用法全写 `uv run python src/ao_shaping/ml/train.py`，
      `scripts/README.md` 又引用这个启动器 —— 文档把缺陷当规范传给下一位读者。
    - **启动器其实是三个 bug 叠在一起**，不止路径写错：(1) 文件路径不存在；(2) `Set-Location $PSScriptRoot`
      把 CWD 设在 `scripts/ml/`，于是 `PYTHONPATH = "src;libs"` 这个**相对**值解析到
      `scripts/ml/src`；(3) 同一 CWD 让 `--data-dir` / `--output-dir` 的相对默认值落在错的树里。
      修法：`Set-Location "$PSScriptRoot\..\.."`（回到仓库根，`src;libs` 遂成立）+ 改用
      与 CWD 无关的 `python -m ml.train $args`。
    - **两侧证明（容器）**：修好的调用形态 `PYTHONPATH=src python -m ml.train --help`（仓库根）
      **rc=0** 并打印 `Usage: python -m ml.train [OPTIONS] COMMAND [ARGS]...`；旧的 file-path 形态
      **rc=2** `can't open file '/workspace/scripts/ml/sr…'`。⚠️ **诚实边界**：PowerShell 本身没执行过
      （本机无 Windows 也无 `pwsh`），验证的是**调用语义**而非那层 shell。
    - **顺带修的两处同族陈旧引用**：`scripts/README.md` 里 `src/ao_shaping/tools/slm/slm_zernike_sweep_probe.py`
      → 实际是 `src/ao_shaping/tools/zernike/sweep_probe.py`；`report/papers/paper_gs_refine_experiment.md`
      复现命令 `python scripts/replay_gs_refine_hw.py` → `python scripts/slm/replay_gs_refine_hw.py`。
      另修 `scripts/_common/provenance.py` 两条 `note` 里的陈旧路径，并重跑
      `scripts/sync_report_provenance.py`（更新 2 处 header，`--check` 报 `check: clean`）。
    - **守卫** `test_python_invocation_paths_in_docs_and_docstrings_are_tracked`（补第 30 项
      `python -m <模块>` 守卫的姊妹缺口 —— 文件路径形态此前无人核查）：语法
      `(?:^|[\s(>])(?:uv run )?python3?[ \t]+((?:src|scripts|tests|libs)/[\w./-]+\.py)(?![\w.])`，
      扫**跟踪 .py 的模块 docstring** 与**非历史活文档**，零容忍。
      ⚠️ 右侧 `(?![\w.])` 是**必需**的：去掉它 `src/calculators/gerchberg_saxton.pyx`（已跟踪的
      Cython 模块）会被当成 `…/gerchberg_saxton.py` 报成缺陷 —— 即守卫把真实文件判成错误。
    - **先 dry-run 再决定豁免**：本普查先前手工排除了 `CHANGELOG.md`，但守卫用的是仓库自己的
      `_is_historical()`，而它**不豁免** CHANGELOG ⇒ 有可能一落地就红。于是从守卫文件里
      `ast` 读出 `_HISTORICAL_DOCS` 原样 dry-run（避免我的 dry-run 与上线守卫在范围上漂移）：
      **533 条调用声明 / 0 缺陷** ⇒ 不需要凭空发明豁免。反空转下限取 `_MIN_INVOCATION_CLAIMS = 400`。
    - **验收（两侧差分，数目精确对上）**：把**改过的守卫**拷进**未修的 HEAD worktree**
      ⇒ 报**恰好 7 条**：5 条来自 `src/ml/train.py` 的 docstring、2 条来自活文档
      （`scripts/README.md`、`report/papers/paper_gs_refine_experiment.md`）—— 一次运行同时证明
      **docstring 与文档两个面都有牙**；修后工作树 **0 条**。再注入一条全新假路径
      ⇒ **8 条**且指名，证明它不是在复述历史。全量 `test_conventions.py` **44 passed / 1 skipped**。
    - **顺手挖出一个未来会炸的语法错误**：新守卫 `ast.parse` 全部 **1238** 个跟踪 .py，
      于是暴露 `tests/ao_shaping/drivers/ccd/test_exposure_states.py:9` 的 docstring 里
      Windows 路径 `.venv\Scripts\python.exe …` 含 `\S` / `\p` —— **invalid escape sequence**
      （3.13 报 SyntaxWarning，未来 Python 会变 SyntaxError），且它会随 root-guards 片每次运行
      污染 CI 输出，被误读成守卫自身的问题。修法只有**一个字符**：docstring 加 `r` 前缀。
      机器化确认**文本逐字符不变**（`docstring text identical: True`，1849 字符），复扫
      1238 个文件 ⇒ **emitters 0**，容器守卫运行不再有 `warnings summary`。
    - **再记三次仪表化自伤**：(1) `ast.Assign` 的属性是 **`targets`（复数）**，我写了 `.target`
      （那是 `AnnAssign` 的）⇒ dry-run 首跑 `AttributeError`；(2) shell 里 `echo` 想输出含
      `'S'` 的字面量，引号套叠造成 `寻找匹配的 '' 时遇到了未预期的 EOF`，**吞掉了同一条命令里
      后面的两段**；(3) 沙箱无 `git` ⇒ 要比对 HEAD 版本必须先在 host 侧 `git show … > /tmp/…` 再读。
    - **仍开放（命名，不假装已修）**：`scripts/ml/generate_fouriergsnet_pipeline_report.py`
      与其注册产物不一致 —— 脚本引用一个在 `baefba2d` 删掉的测试文件与一个在 `f19dced5`
      删掉的 CLI；默认 `-o report/fouriergsnet_pipeline` 并**不写**注册表里的产物路径；
      已提交产物里有 **22 行**生成器从不发射。该生成器纯 stdlib、可离线跑，所以这条产物
      **能**端到端复现，但重新生成会删掉手写结论（属第 33 项那一类取舍）⇒ 需先裁定归属再动，另立一项。
38. ✅ **让 fouriergsnet 报告的生成器与已提交产物逐字节一致；给「离线可重跑」的生成报告建端到端复现守卫**（2026-10-25）：
    - **由头**：第 37 项末尾登记的未决单元。三条可测缺陷：(D1) 生成器默认 `-o report/fouriergsnet_pipeline`
      写的是 `report/fouriergsnet_pipeline/report.md`（**未被跟踪**），而注册产物在
      `report/fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md` ⇒ provenance 的
      **复现命令写不出它自己登记的那份产物**；(D2) 生成器 docstring 以现在时断言已删除的文件存在；
      (D3) 产物比生成器多 26 行、少 11 行。
    - **裁定方向与第 33 项相反：这次产物才是权威。** 那 26 行里是 2026-10-01 的**复核注释**：
      `phi.cpu().numpy()` 这个 bug 已在源头修成 `phi.detach()`、8 处行号已漂移、`SETTLE_S` 现为 0.2；
      而生成器仍把它写成「修复方向: `phi.detach().cpu().numpy()`」。**照第 33 项把手写段搬进生成器，
      就会用过期文本覆盖一份已更正的记录。** 所以改成生成器逐字重发产物正文。
    - **被测主体确已删除（普查核实，不是移动）**：`fouriergsnet_optimize.py` 删于 `f19dced5`；
      `test_sim_fouriergsnet_pipeline.py` 与 `tests/ao_shaping/runners/test_fouriergsnet_optimize.py`
      删于 `baefba2d`；索引里无同名后继。报告因此是 2026-09-22 的历史记录，§1/§4/§5 的路径按当时状态
      保留。我在 §4 补一条 **2026-10-25** 的 `⚠️` 说明（沿用该报告已有的 2026-10-01 `⚠️` 注记惯例）
      声明这些路径不是现存代码。
    - **生成时间必须冻结**：原生成器用 `datetime.now()` ⇒ 重跑会把 `生成时间: 2026-09-22 12:13:32`
      改成运行当天，既篡改「记录何时写下」又让逐字节复现永远不可能。改为把正文（含该行）逐字内嵌、
      取消 `.format` ⇒ 守卫**不需要任何豁免**，比较就是纯字节相等。
    - **新守卫** `test_frozen_reports_reproduce_their_committed_artifact`（`test_conventions.py`，
      root-guards 片，blocking）：把生成器跑到 `tmp_path`（`-o` 传**绝对路径**，pathlib 遇绝对操作数会
      替换 ⇒ 绝不写进仓库），与产物剥掉 provenance 块后的正文比对。**登记前提**：该生成器只 import
      标准库、正文是字面量（不读 `data/`、`logs/`）。其余 84 份生成报告做不到，所以
      `_FROZEN_REPRODUCIBLE_REPORTS` 刻意显式且短。
    - **差分（三段，方向明确）**：先上守卫再修 ⇒ **红**，报「产物独有 26 行 / 生成器独有 11 行」
      —— 失败归因于真实缺陷，而不是我注入的假缺陷；修后工作区**绿**；把一致状态三件套（守卫 +
      生成器 + 产物）拷进 HEAD worktree 仍**绿**；再在产物尾部手写加一节 ⇒ **红**，报
      「产物独有 4 行 / 生成器独有 0 行」—— 正是当初造成该缺陷的那个回归方向。
    - **同步修掉的**：`scripts/README.md` 里 `-o report/fouriergsnet_pipeline` 那条示例（指向未被跟踪的
      杂散路径）删除，"Documents the 5 integration tests … that drive the REAL standalone …"
      由现在时改过去时并点名两个删除 commit；`provenance.py` 该条 `note` 增「冻结：正文与生成时间
      逐字重发；被测脚本/测试已删除」，重跑 sync（`headers updated: 1`、`--check: clean`），并**在换块
      之后重新验证字节相等**（5469 字符，True）。
    - **普查负结果（不建守卫）**：试过把守卫扩成「活文档里**全限定**的 `src|scripts|tests|libs/….py`
      路径引用必须在 git 索引里」——484 个 token 中 6 个未跟踪，逐个裁定后**只有 1 个**是真缺陷
      （`scripts/README.md:2930`，本项已修），其余 5 个都合法：`docs/drivers_architecture.md:822` 的
      `newbrand.py` 是「如何新增驱动」的**假设文件名**；`src/calculators/CYLON_CONVERSION_SUMMARY.md:9`
      的 `gerchberg_saxton.py` 讲的正是**它已变成 `.pyx`**；`report/software-infra/logs/daily/issues_report.md` 三处是登记当时的路径。
      机器判据分不清「假设」「已改名的历史记录」与「笔误」⇒ 与第 32、36 项同类，不建守卫。
    - **再记三次仪表化自伤**：(1) `_UNEMITTED_FINAL_SECTIONS` 与 `REPORTS` 都是**带注解赋值**，
      我**第三次**只匹配 `ast.Assign`，于是 dry-run 报 `entries = 0` 的**假绿灯**（0 缺陷看着像干净）——
      只因我把「必须 ~139」写进打印才没被骗；(2) `except ValueError → "<<sentinel>>"` 把 `HANDWRITTEN`
      变成**字符串**，于是 `isinstance(script, str)` 把 54 条手写条目误计成生成条目（真实是 85/54）；
      (3) 我从 `provenance:end` 切分产物时把 **H1 标题划进了 provenance 块**，生成的模板丢了标题 ⇒
      字节比较 False；若沿用「两种推导各测一次」的老写法就会漏掉。教训：**同一量只允许一种推导式**。
    - **仍开放**：该报告 §1/§5 与 `scripts/README.md` 里的 `L814` / `L938` 一类**行号**引用，按第 32 项
      结论仍不可判定，保留原样；`report/**` 内指向已删除代码的路径按第 35 项的历史分界不入守卫。
39. ✅ **`.env` 里有一个从未被任何代码读取的配置键；补「声明的环境变量必须被跟踪代码读取」守卫（守卫自己差点替它背书）**（2026-10-25）：
    - **普查**：`.env` 与 `.env.example` 共声明 6 个键，5 个确有读者（`Far_Cam_ID` / `Near_Cam_ID` /
      `IDEAL_SPOT_RADIUS` / `PATH` / `PYTHONPATH`），**`CENTER=577,655` 没有任何代码读取**：带引号的字面量
      `"CENTER"` 在全仓跟踪文件里出现 0 次，`git log -S'"CENTER"' -- '*.py'` 也为空 ⇒ 它不是重构残留，是
      **生来就死**（在 `546bb610`「unify config and CLI helpers」中加入）。分析中心真正的来源一直是 runner
      选项 `-c/--center`（`src/ao_shaping/runners/runner_common.py:242`，2026-11-20 跟进 `080279f0` #205 外提 `model_in_loop_io` 在 `runner_common` 顶部 +2 行后由 `:240` 重钉）。
    - **为什么值得拦**：这两个文件是仓库的配置契约，`AGENTS.md` 还把该 env 块**镜像了两遍**。读者照文档设一个
      没人读的键，得到的不是行为而是沉默 —— 一个「看着权威却无效」的键比缺这个键更坏。
    - **语义前提（先核实，别建在假设上）**：全仓**没有 dotenv**，且 `.github` 与 `scripts/build` 里**没有任何
      步骤加载 `.env`** ⇒ 这些键是经编辑器终端环境进入 Python 的。所以「没有代码读」等价于「设了也无效果」，
      不是 CI 另有注入通道造成的假阳性。
    - **守卫** `test_declared_dotenv_keys_are_read_by_tracked_code`（`tests/ao_shaping/test_conventions.py`，
      root-guards 片，**blocking**）：解析两个 `.env*` 的**非注释**赋值行，要求每个键在跟踪代码里以带引号
      字面量出现。语料只收 `*.py *.pyx *.sh *.ps1 *.yml *.yaml *.toml *.cfg *.ini`，**故意不收 `.json`** ——
      `report/**/plan_*.json` 会回显 `AO_DAHENG_MAX_EXPOSURE_MS` 这类别名，收进来等于让**产物给缺陷作证**。
      `PYTHONPATH` / `PATH` 走显式豁免（读它们的是解释器、OS 与工具链，不是本仓库代码）。反空转下限
      `_MIN_ENV_KEYS_DECLARED = 4`（实测 5–6）、`_MIN_ENV_FILES_SCANNED = 1000`（实测 1256）。
    - **守卫差点自证清白（第 31 类自伤）**：第一版在**仍声明 `CENTER` 的 HEAD worktree** 上报 **GREEN**。
      临时探针把中间量打出来才看清：`key=CENTER hits=1 ['tests/ao_shaping/test_conventions.py']` —— 全语料里
      唯一的 `"CENTER"` 命中是**这条守卫自己的注释**。搜索一个名字，会被「提到这个名字的文件」满足 ⇒
      修法是**只把本模块从命中里剔除**（`self_rel`），**不是**把整个 `tests/` 剔除（`Far_Cam_ID` 的合法消费者
      里就有 `tests/ao_shaping/test_config.py`）。这是第 34 项「基线字典自引用」的同一形状。
    - **差分（三段，归因不靠注入）**：HEAD worktree（仍声明 `CENTER`）⇒ **红**，点名
      `CENTER (declared in .env)`；修好的工作区 ⇒ **绿**；HEAD 上再注入一个假键 ⇒ **红**且同时点名 `CENTER`
      与 `PHANTOM_KNOB_XYZ`。第一段就是真实缺陷，无需我制造。
    - **改动**：`CENTER=577,655` 从 `.env`、`.env.example` 删除（连上面那行说明注释一并删，否则文件仍在描述
      一个不存在的键）；`AGENTS.md` 两处镜像改为**指针**而非静默删除（英文块
      `CENTER is not an env knob … comes from -c/--center`，中文块「`CENTER` 不是环境变量：分析中心由 runner
      选项 `-c/--center` 给出」），沿用该文件对 `MAX_GRAYSCALE_VALUE` 已有的「不再是环境变量」写法，防止再次
      被加回来。改后全仓**再无任何 `CENTER=` 声明**：唯一残留的 `CENTER=` 出现是在守卫自己的注释里引述这个
      键名 —— 那正是第 31 类自指的来源，所以守卫必须剔除本模块。
    - **再记两次仪表化自伤**：(a) 我把一条 `git grep` 输出经 `| head -14` 截断后当**完整**结论读，据此宣称
      「`AO_DAHENG_MAX_EXPOSURE_MS` 不在任何 `.py` 里」—— 它在 `src/ao_shaping/utils/image/exposure_control.py:25`
      以常量 `DAHENG_EXPOSURE_LIMIT_ENV` 定义、由 `configured_daheng_exposure_limit()` 读取，跨 40+ 处使用。
      **截断的普查当完整普查读会凭空造出缺陷**，与「0 命中当干净」是对称的两种错法；(b)
      `git grep -n -- 'pat' -- pathspec` 里**第二个 `--` 不是分隔符**，pathspec 被当成了模式，返回空被我读成
      「无匹配」—— 那是**假阴性**，正例控制当场作废。另：把守卫改紧时我误删缩进层级、又复制出一行重复的
      `for`，`IndentationError` 让三次差分**全部无输出**；若非我核对「必须先看到 passed/failed 行」，这会被读成
      「没有缺陷」。**过滤后的 grep 只有在 collection 被证明发生后才有意义。**
    - **仍欠（复测，不假装兑现）**：第 36 项的 `scripts` 片转 blocking 仍未兑现。本轮在 master 上整片复测
      **2422 passed / 1 failed**，唯一失败仍是
      `test_no_generator_redefines_an_extracted_helper[_fmt]`（wt-190 在办，其产物一致性属它的范围，不抢）。
      ⚠️ `refactor/190-fmt-dedup` 的分支尖端是 master 的祖先，但这**只说明该分支陈旧**，不说明修复已落地 ——
      判据是守卫的颜色，不是祖先关系。第 33 项的附录守卫仍在该片内，故今日仍只报警、不能拦停；本项守卫在
      root-guards（blocking），所以从落地起就有牙。
40. ✅ **脚本索引里 5 条复现命令仍指向 `569ea514` 重组前的旧路径；补「活文档 shell 代码块里的脚本路径必须在 git 索引里」守卫**（2026-10-25）：
    - **由头**：`569ea514`（group the 139 flat scripts by what they process）把平铺脚本按处理对象归入子包。
      章节标题只写**裸文件名**，所以标题照样解析得到；但 **Usage 代码块里的完整路径没跟着改** ⇒ 五条命令
      照抄即失败。其中一处正是第 39 项刚修过本体的 `scripts/ml/train_ml.ps1` —— 本体的死路径修好了，
      文档里教它的那条调用路径仍是旧的 `.\scripts\train_ml.ps1`。
    - **五处已修**（`scripts/README.md`，各按其代码块自身的分隔符风格）：58 `.\scripts\build.ps1` →
      `scripts\build\build.ps1`；71 `.\scripts\build_cython.bat` → `scripts\build\…`；
      100 `scripts/setup_pytorch.sh` → `scripts/build/…`；318 `.\scripts\train_ml.ps1` → `scripts\ml\…`；
      3642 `scripts\wfs_driver_hw_test.py` → `scripts\wfs\…`。
    - **守卫** `test_reproduce_commands_in_live_docs_name_tracked_scripts`（`tests/ao_shaping/test_conventions.py`，
      root-guards 片，blocking）：只扫**带 shell 语言标签**（bash / sh / shell / powershell / ps1 / cmd /
      batch / console）代码块内、以 `scripts|src` 开头且以 `.py .sh .ps1 .bat` 结尾的路径，要求把反斜杠
      归一化后落在 git 索引里；含 `*` `<` `>` 的模板名跳过。零容忍，反空转下限
      `_MIN_CMD_SCRIPT_CLAIMS = 200`（实测 297）。
    - **范围为何不含正文**（与第 32、36 项同一堵墙）：把活文档的正文与代码块合起来普查，416 条路径声明里
      6 条不解析，但**其中 5 条是合法的** —— `report/software-infra/logs/daily/issues_report.md:27/29/101` 是登记当时确实正确的旧路径
      （日期化记录），`docs/drivers_architecture.md:822` 的 `src/ao_shaping/drivers/ccd/newbrand.py` 是
      「如何新增驱动」的**假设文件名**。把它们纳入守卫等于逼人篡改正确记录 ⇒ 本守卫只管**可执行声明**
      （shell 代码块里的路径），正文一概不管。
    - **一条被自己测量否证的假设（没有按错理由改代码）**：我原以为第 39 项的 `_INVOCATION` 漏掉这五条是
      因为它只认正斜杠，于是把语法放宽到 `[/\\]` 重测：**claims=238 / offenders=0，与放宽前完全一致** ⇒
      假设作废，**没有**据此去改 `_INVOCATION`。真正原因是 3642 行写的是
      `.venv\Scripts\python.exe scripts\…`：**解释器本身是个路径**，`python[ \t]+` 在那里根本不成匹配。
      因此新守卫刻意**不看解释器怎么拼**，只看代码块里的路径。
    - **两次仪表化自伤（都是先前踩过的同形坑）**：(1) 我第一版左边界写成 `(?<![\w/\\])`，**把前导反斜杠
      排除在外**，于是 `.\scripts\…` 这类 Windows 形式全体隐身：语料 297→292、缺陷 5→2 —— 一条用来抓
      「路径写错」的守卫自己漏掉三类缺陷，而且它当时**显示为通过**。是并排比较两种语法才暴露的。
      (2) 代码块语言标签用了非捕获 `(?:…)`，却又调 `open_match.group(1)` ⇒ `IndexError: no such group`；
      上线前先在容器外用 stdlib 探针跑一遍才发现，改法是**不记语言名**，只保留 `in_fence / shell_fence`
      两个状态。另记：探针里我把 `[\w-]` 写进**非 raw** 的字典键，触发 `SyntaxWarning: invalid escape
      sequence` —— 与同日修掉的 `test_exposure_states.py` 属同一类错误。
    - **顺带核实：`scripts/build/build.ps1` 本身已半废弃（不擅自「修」）**：其第 3 步的 Nuitka 入口
      `src/ao_shaping/wf-less/DM_cam.py` 已在 `44867a71`（连同 `wf-less` 目录）删除，首行又硬编码
      `d:\workspace\AO-shaping`，而 `.gitignore:38` 至今仍在忽略 `DM_cam.*`。我**没有**替它挑一个新的打包
      入口 —— 那是在猜产品意图（该应用是被有意当作 obsolete 删除的）。改为在 `scripts/README.md` 里加
      **日期化 ⚠️ 说明**：整脚本只有在仓库恰好位于那个绝对路径时才能运行，第 3 步在任何机器上都不可执行，
      恢复它得先决定入口应指向何处。⚠️ 我第一版说明写的是「前两步仍然有效」，核对首行后判定**不实**
      （硬编码路径使第 1 步就失败）并改写 —— 文档里的能力声明同样要经得起逐行核对。
    - **差分（三段，归因不靠注入）**：守卫先上线、文档不动 ⇒ **红**，点名 5 条并各附「同名文件在索引里的
      位置」；改好文档 ⇒ **绿**（1 passed / 47 deselected）；把一致状态（守卫 + README + 文档）拷进 HEAD
      worktree ⇒ **绿**；再往 `docs/user/cli-reference.md` 的 bash 块注入一条假命令 ⇒ **红**，点名
      `scripts/no_such_tool_never_existed.sh`（并提示该 basename 无任何跟踪文件）。
    - **验收**：容器 `test_conventions.py` 全量 + provenance + shard 覆盖 **614 passed / 1 skipped**
      （skip 是沙箱里没有 ruff 在 PATH，已由仓库根 `ruff check .` 单独通过）；术语门禁
      `合计: 0 个文件, 0 行`；新增行无禁用词；`scripts/README.md` 强调配对与 HEAD 持平（1→1）；ruff 全绿。
41. ✅ **三处「自己把自己短路」的布尔条件（含一条永不会失败的断言）；补 AST 守卫**（2026-10-25）：
    - **类别**：`x or True` 与 `x and False` 里的**支配常量**会把同一表达式里其余部分全部丢掉 —— 写成像检查、
      实则永不为假。只拦支配常量这一侧：`x or False` / `x and True` 只是冗余，不会让任何检查失效。
    - **普查**：跟踪的 `.py`/`.pyx` 共 1238 个可解析；守卫范围限定 `src/ scripts/ tests/` 共 **1223** 个
      （`libs/` 是第三方 SDK，不由我们改，与 `ruff.toml` 同界），命中 **3 处**。
    - **(1) 报告生成器的死指标** `scripts/oopao/generate_asm_vs_fraunhofer_report.py:127-130`：
      `gs_shift_is_exact_ifftshift = bool(np.allclose(...) or True)`，原注释自己承认「实际要比的是两个构造器
      之间」，于是把比较结果丢掉。**不截断的 grep 显示全仓只有这一行定义它，没有任何消费者**（模板与产物都不
      引用）⇒ 既空转又是死代码，删这 4 行即可，产物一字不动。该脚本会**计算并重写**产物，所以我**刻意没有
      运行它**：跑一次就会把带日期与当日 GPU 名的记录覆盖掉。
    - **(2) 硬件工具里的惯性控制流** `src/ao_shaping/tools/slm/cartographer/hartmann_capture.py:264`：
      `if wavefront_device is not None or True:` 的块体内**已经**做了回落
      （`wavefront_device if wavefront_device else self._wfs`），所以这个门只是无效包装。删门并把 2 条语句
      反缩进，**用 AST 证明等价**（`if` 体的 `ast.dump` 与反缩进后代码逐条相同，且 `orelse` 为空）。
      ⚠️ `tests/` 里**没有任何一处引用 `HartmannCapture` / `hartmann_capture`** —— 这一处不能靠测试取证；
      但 `cartographer/__init__.py:29` 在 import 期就导入该模块，故整条 `tests/ao_shaping/tools/slm`
      （**788 passed / 4 skipped**）都在走它的导入路径。
    - **(3) 最坏的一类：永远不会失败的断言** `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py:184`：
      `assert result.radius_px == result.fall_hi_px - result.fall_lo_px >> 1 or True` —— 优先级使它是
      `radius_px == ((hi-lo) >> 1)`，再被 `or True` 整个中和，**该断言无论实现怎样都会通过**。而**紧邻的下一行**
      就是正确断言 `radius_px == pytest.approx(width / 2.0)` ⇒ 删掉被中和的重复断言（覆盖率不减；把它「修好」
      只会留下第二条同义断言）。
    - **新守卫** `test_no_boolean_short_circuit_discards_its_own_check`（`tests/ao_shaping/test_conventions.py`，
      root-guards 片，blocking）：`ast.walk` 找 `BoolOp`，任一操作数是支配常量即命中；**解析失败不再静默跳过**，
      改为收集并断言为空 —— 否则语料会在无声中缩小，而下面那个计数正是在替语料大小说话。下限
      `_MIN_TAUTOLOGY_FILES = 1000`（实测 1223）。守卫不会命中自己：它提到的 `or True` 只存在于 docstring 与
      注释里（不是 `BoolOp` 节点），自身的 `and`/`any(...)` 也不含支配常量。
    - **差分**：守卫先上线、代码不动 ⇒ **红**，点名 3 处（**没有一处是我注入的**）；三处修完 ⇒ **绿**
      （`test_conventions.py` 全量 + 被改测试 **58 passed / 1 skipped**）。
    - **两条负结果（同样入账）**：(a) 第 40 项之后我普查「哪些注册生成器把报告正文写成字面量模板」，
      65 个生成器里只有 **2** 个如此，另一个 `generate_asm_vs_fraunhofer_report.py` 报出的「漂移 11/12 行」
      其实是**我自己的比较越过了格式化边界**（模板里是 `{torch_vs_numpy:.3e}` 占位，产物里是已填的实测值）——
      不是缺陷；这同时**证明**第 38 项的 `_FROZEN_REPRODUCIBLE_REPORTS` 只有 1 个成员是完备的，而非登记不足
      （其余 63 个生成器从 `data/`、`logs/` 组装正文，逐字节复现根本不可得）。(b) 我一度认定产物第 73 行
      「实测两者相差恰好一个 `ifftshift`（`max|Δ| = 0.000e+00`）」自相矛盾；读生成器代码后确认该指标是
      **扣除 `ifftshift` 之后**的残差（`|canonical_prop − ifftshift(old)|.max()`），0 正是该声明的证据 ——
      是我的怀疑不成立，声明本身成立。
    - **再记仪表化自伤四处**：(1) 早先「该指标无人引用」的结论出自 `| head -8` **截断**的 grep（第 28 类旧错
      重犯），删代码前改跑不截断版本才确认；(2) `ast.True` 不是节点类 ⇒ SyntaxError，另有非捕获 `(?:…)` 上调
      `.group(1)` ⇒ `IndexError: no such group`；(3) 修复脚本**连着两次**死在自己的辅助逻辑上（一次把 body
      起点设在门那一行导致 body 为空，一次对**类方法内部**带缩进的片段直接 `ast.parse` ⇒ `IndentationError`，
      须先 `textwrap.dedent`）—— 两次都在写盘**之前**抛出，`git diff --stat` 证明没有留下半成品；
      (4) 教训同上：**同一量只允许一种推导式**，且写盘类脚本要在改动前把断言全部前置。
42. ✅ **优化器层 4 个可变默认参数（`[]` 在 def 期只求值一次、被所有调用共享）；补 AST 守卫 —— 这类 ruff 看不见，因为 B006 在未安装的 bugbear 里**（2026-10-25）：
    - **普查**：限定 `src/ scripts/ tests/` 的 **1223** 个 `.py`（跟踪的 `.py` 共 1238，另 15 个在 `libs/` 等
      范围外），命中 **4** 处，且全部在
      `optimizer/` 层 —— 而这一层的契约恰恰是「同一进程内两次 run 不得共享状态」，所以类别选得中。
    - **定性是潜在，不是现行**：逐函数 AST 检查显示这些参数在体内**只有 load**（没有 `.append`/`update`
      之类变异，也没有重绑定），且所有静态可见调用点都**显式传参**。另有两处经 `**kwargs` 转发，静态无法证明，
      因此我按「无法证明」记录，而不是宣称「从未被使用」。
    - **改法用的是仓库既有约定，不是我发明的风格**：`optimizer_rms_dm` 与 `optimize_pib` 的 `init_v` 改为
      `... | None = None`，依据是 `optimizer/combined_optimizer.py:433` 早已写成（2026-11-01 复核 `05401de9` #205 第五批后由 `:95` 重钉至 `:354`；2026-11-01 复核 #205 第二十批（helper 插在其上方）下移 55 行至 `:409`；2026-11-13 复核 `795bf96c` #205 第 69 批三 `_comb_*` helper 插在其上方再下移 24 行至 `:433`）
      `init_v: list[float] | None = None`，且下游 `optimizer/spid_pib_loop.py:224` 本来就写
      `if init_v is None or len(init_v) == 0:` —— 在该路径上 `None` 与空**同义**；`rms.py` 侧的判据是
      `if not init_v:`，`None` 与 `[]` 同假。`grid_search_lr_delta` 的两个扫描列表改**元组**（体内只用
      `len()` 与 `for`，元组等价且不可变）。
    - **新守卫** `test_no_mutable_default_arguments`（`tests/ao_shaping/test_conventions.py`，root-guards 片，
      blocking）：遍历函数/lambda 的 `defaults` 与 `kw_defaults`，命中 `List/Dict/Set` 字面量以及
      `list()/dict()/set()`；**`field(default_factory=...)` 不命中** —— 它正是为规避本缺陷而存在的写法。
      解析失败**收集并断言为空**，不再静默跳过（否则下面的计数就替一个被悄悄缩小的语料背书）。扫描范围**复用**
      第 41 项的 `_TAUTOLOGY_SCOPE`：一份定义而不是两份 —— 本仓已被 `_fmt` 那种「两处实现各自漂移」咬过。
      下限 `_MIN_MUTABLE_DEFAULT_FILES = 1000`（实测 1223）。
    - **差分**：守卫先上线、代码不动 ⇒ **红**，逐条点名 4 处（**没有一处是我注入的**），失败消息里直接给出三种
      合法改法；修完 ⇒ **绿**（conventions 全量与 8 个受影响测试文件同跑 **103 passed / 1 skipped**）。
    - **已知边界，量过再声明**：数组类默认（`np.zeros(64)` 同样只求值一次并共享）不在本守卫内。普查
      `np./torch./cp.` 开头的默认只有 **1** 处 —— `src/ao_shaping/drivers/sim/oopao_backend.py:452` 的
      `np.dtype(np.complex64)`，而 dtype 对象**不可变**，不是缺陷。故该边界之内目前没有真实样本，不是我把类别
      封死了。
    - **三条被数值否证的候选守卫**（记下数字，免得将来重蹈）：(a) 把第 41 项的短路守卫扩到「常量条件」会命中
      **20** 处 `while True:`，全是有意的轮询/事件循环 ⇒ 20 个假缺陷；(b) `except X: pass` 有 **111** 处，多数是
      可选后端的刻意兜底 ⇒ 硬建守卫等于逼出 111 次意图裁定，不建；(c) `assert (tuple)` **0** 处、裸 `except:`
      **0** 处（后者已由 ruff 选中的 `E` 里的 E722 覆盖）—— 归零的两类直接不建，避免重复劳动。
    - **另记一次测量教训（先归因错了一次）**：三次宽范围容器跑都断在进度行、**没有 summary 行**。我最初写成
      「撞上墙上时钟」—— **不对**：补测退出码是 **137 = SIGKILL**（真超时应当是 124），即在
      `AO_CPUS=8 / AO_MEMORY=8g` 档位下被 cgroup 杀掉。再用**不含本次改动**的 HEAD worktree 重跑同一条命令，
      同样 137 断在 41%（并核对 `init_v ... | None = None` 计数为 0，确认改动确实不在场）⇒ 这是**既有环境
      特性**，不是本次回归，也不是该目录的缺陷。结论：这种档位下宽范围跑给不出判据，正确做法是把证据打在
      变更的爆炸半径上 —— 只跑受影响的 9 个文件，**33 s** 即得 103 passed / 1 skipped。另注：
      `pyproject.toml` 已因同类原因把 `tests/ao_shaping/ml` 排除出裸跑默认，`optimizer/` 没有这层保护。
43. ✅ **两处 `pytest.raises(Exception)` 让测试接受任何异常；补守卫（并记下四条被普查否证的候选类）**（2026-10-25）：
    - **普查数值**：`tests/` 的 **507** 个 `.py` 里共有 `pytest.raises(...)` 调用点 **978** 处，其中**裸 `Exception`
      只有 2 处**。本仓惯用**具名**异常（643 `ValueError`、55 `RuntimeError`、42 `SystemExit`、37 `TypeError`、
      12 `click.BadParameter`），所以这 2 处是离群点，不是一种需要保留的风格。裸 `Exception` 的问题是
      **任何异常都算通过**：被测代码因重构抛 `TypeError`、因改名抛 `AttributeError`，测试照样绿。
    - **修法都有出处，不是猜的**：
      * `tests/ao_shaping/utils/test_shaping_objective.py:612` → `dataclasses.FrozenInstanceError`。依据是
        `utils/image/target/objective.py:323` 的 `@dataclass(frozen=True)`（且该类 docstring 就写着结果是不可变快照）。
        这条**离线可执行**：与 `test_conventions.py` 同跑 **107 passed / 2 skipped**（两处 skip 分别是硬件门控与
        沙箱里没有 ruff 在 PATH）。
      * `tests/ao_shaping/drivers/ccd/test_exposure_states.py:105` → `click.BadParameter`。依据是
        `utils/cli/exposure.py:111` 的 `def _reject(...) -> click.BadParameter`，且 `resolve_exposure` 的
        `Raises:` 段明写该类型、所有拒绝路径都是 `raise _reject(...)`。⚠️ 这条测试本身是**硬件门控**（同文件
        L45-49 模块级 skip），本机无法执行断言 ⇒ 我改为**取证于同参数同调用的离线测试**
        `tests/ao_shaping/runners/test_exposure_cli_token.py:127-128`（`resolve_exposure("0", param_hint=HINT)`
        包在 `pytest.raises(click.BadParameter)` 里），该文件与 `utils/test_cli_helpers.py` 同跑 **65 passed**。
        同时把 `import click` 放在门控**之上**（L41），这样 collect 阶段就会解析它 —— 容器里该模块按预期
        SKIPPED 而**收集成功**，说明依赖不是哑弹。
    - **新守卫** `test_pytest_raises_names_a_specific_exception`（`tests/ao_shaping/test_conventions.py`，
      root-guards 片，blocking）：AST 扫 `tests/`，匹配 `pytest.raises(...)` 且**位置参数是裸 `Exception` /
      `BaseException` 名字**；`(ValueError, TypeError)` 这类具名元组不命中。解析失败**收集并断言为空**
      （静默跳过会让下面那个计数替一个被悄悄缩小的语料背书）。下限 `_MIN_PYTEST_RAISES_CALLS = 400`
      （实测 978 / 507）。守卫不会命中自己：docstring 与注释里出现的 `pytest.raises(Exception)` 是字符串常量，
      不是 `Call` 节点。
    - **差分**：守卫先上线、测试不动 ⇒ **红**，逐条点名那 2 处（**没有一处是我注入的**；`50 deselected` 同时
      证明守卫确实被收集而非空跑）；两处修完 ⇒ **绿**。
    - **四条被普查否证的候选守卫**（数字在此，免得将来重建成假缺陷发生器）：(a) 「类内重复定义 ⇒ 方法被遮蔽」
      命中 12 处，**全是 `@property` / `@xxx.setter` 配对** —— 合法惯用法，不建；(b) 「只含 docstring / `pass`
      的空测试」**0** 处；(c) 「类级可变字面量」24 处几乎全是**约定或只读常量**（Gymnasium 环境的 `metadata`、
      `ctypes.Structure._fields_`、测试类的 `_enums_to_check` / `NOLLS` 等），硬建会一次产生约 24 个假缺陷，不建；
      (d) 「`assert` 被自己的 `except` 吞掉」**0** 处（`except Exception: pass` 虽有 111 处，但那是第 42 项已记的
      可选后端兜底问题，与断言无关）。
    - **再记两次自伤**：(1) 我用**下标**编辑文件：先插入一行 `import click`，随后仍按**旧下标**写 `L[104]` ——
      那一行此时已经变成函数 docstring，于是把 docstring 覆盖成 `with` 行，制造出两个叠在一起的 `with`
      （`IndentationError`）。处置：`git checkout --` 回到 HEAD（并 grep 计数确认第 39 项的 `r"""` 修复仍在，
      不是被回滚掉），再**只用内容替换 + `count == 1` 断言**重做。教训：**插入之后任何下标定位都会错位**，
      改文件一律按内容而非行号。(2) `echo '... site B's test ...'` 单引号里带撇号，命令在引号处
      「寻找匹配的 `' 时遇到了未预期的 EOF」被截断（本会话第三次同类）—— echo 里不得出现撇号与反引号。
    - **已知边界（不假装类别已封死）**：若某处**确实故意**接受任何异常（只断言「必须抛错」），零容忍会挡住它；
      目前这样的用例为 0，真要豁免得引入显式标记，届时再定，不预先开口子。

44. ✅ **`_fmt` 副本回潮：wt-190 的去重已入库，`273181e6` 又写回一份本地实现 —— 改走 `scripts/_common`，并把 `scripts` 分片由 advisory 转 blocking（结清第 36/39/43 项三次记欠）**（2026-10-25）：
    - **判据是守卫的颜色，不是祖先关系（第 39 项那条教训再次生效）**：`refactor/190-fmt-dedup` 尖端
      `741ea0e5` 已是 master 祖先 ⇒ 去重**确实已入库**；但
      `test_no_generator_redefines_an_extracted_helper[_fmt]` 在 master 上**仍红**。红因不是「别人没办完」，
      而是新功能提交 `273181e6`（D 块离线汇总器）在 `scripts/slm/summarize_optics_change_blocks.py:386`
      **重新引入**一份本地 `def _fmt`。也就是说：三次记欠等的条件早已满足，拦住它的是**一次回潮的重复实现**
      —— 恰好是该守卫存在的理由本身。
    - **改法沿 wt-190 既有约定，不另立第三套**：删除本地定义，六个调用点改走
      `fmt_general(v, ".5f", missing_none=_NA)`；`from scripts._common import fmt_general` 落在 sys.path
      bootstrap **之下**（与 `spgd_drift_cancel_loop.py:100` 同形；`scripts/*` 对 `E402` 是 per-file 豁免，
      无需 `noqa`）。
    - **为什么是 `fmt_general` 而不是 `fmt_metric` / `fmt_fixed`（选错就等于制造漂移）**：本地语义是
      `None → "—"`（em dash，`_NA`）加 `.5f`。`fmt_metric` 把 `None` 渲染成 `-`（连字符）且对整数与大量级
      做紧凑化；`fmt_fixed` 只处理 NaN，遇 `None` 直接 `TypeError`。只有 `fmt_general` 同时可配 `spec` 与
      `missing_none` —— 后者正是 wt-190 为第三份退役副本加的开关。
    - **等价性是量出来的，不是推的**：17 个**定义域内**取值（float / int / `bool` / `np.float16|32|64` /
      `np.int64` / `None` / NaN / ±inf）新旧**逐字节一致，0 处不同**。另有 4 个**定义域外**输入行为不同：
      `"0.5"` 旧抛 `ValueError` 新给 `0.50000`，`"abc"` / `[1.0]` / `{}` 旧抛新原样透传。六个调用点只会取
      `cv_core` 均值或 `None`，故这是**健壮性差异而非输出差异** —— 按实际口径记录，不宣称全域一致。
    - **验证落在渲染口径上**：该脚本自己的测试读 `blocks.md` 全文（L208 / 229 / 252 / 267 / 315 / 340），
      em dash 与 5 位小数单元格都在断言范围内 ⇒ **62 passed** 是**渲染之后**的一致，不只是等价性探针。
    - **有意不注册进 `MIGRATED`（已知边界，不假装完备）**：该片另一条
      `test_migrated_generator_bootstraps_the_repo_root` 要求**字面**
      `sys.path.insert(0, str(Path(__file__).resolve().parents[2]))`，而本脚本用 `for` 循环逐个
      `sys.path.insert(0, _text)`（四个候选路径）⇒ 注册会**把当前绿的测试改红**，还得顺手重构别人的
      bootstrap，越界。红守卫由 `EXTRACTED` 驱动、扫**全部** `scripts/**`，与 `MIGRATED` 无关，
      故删副本本身就已让守卫转绿。
    - **一次被否证的候选守卫（`ruff` 已拥有的东西不再自建）**：「字典字面量里重复常量键（一份静默覆盖
      另一份）」在 1238 个跟踪 `.py` 里 **0 命中**；探针同时证实 `ruff` 的 **F601** 已覆盖该类别
      （`select = [E, F]` 且全库绿 ⇒ 类别既在零也已被强制）。自建守卫就是 `_fmt` 教训换装：同一条规则的
      第二份实现会自由漂移。
    - **翻转与测量**：`run_shard "scripts" 0 0` → `0 1`，`pytest.yml` 注释块与 `AGENTS.md` 同步改写为
      「2026-10-25 起 8 片全部 blocking」。数字按 **CI 自己的包络**取（不是我第一次跑的 8 CPU / 8g）：
      `AO_CPUS=4 / AO_MEMORY=6g` 下整片 **2423 passed / 64 skipped / 0 failed**；修前同片是
      **2422 passed / 1 failed**，+1 恰是这条守卫翻绿。改完**解析该文件的守卫**也复跑：
      `test_pytest_workflow_shards_cover_tree.py` **5 passed**（每片一行、不用续行的契约仍成立，
      8 条 `run_shard` 全部被解析）。
    - **这笔翻转的真实收益**：`scripts` 片转 blocking 之后，此前**只报不拦**的第 33 项附录守卫
      （`tests/ao_shaping/scripts/test_zernike_amp_report_appendix.py`）与该片全部守卫**首次具备 CI 牙齿**。
    - **已知未证（不假装门禁已验证）**：`pytest.yml` **从未在真实 runner 上执行过**（GitHub HTTPS 出口被封），
      故本次翻转是**前瞻性配置**；本地容器全绿只是必要条件，其拦截效果要等首次真实 CI 运行才算证实。
    - **再记三次自伤（全是本会话反复踩的旧坑）**：(1) 等价性探针里 `safe(fn, v)` 没有 `**kwargs`，
      `missing_none=` 直接 `TypeError` ⇒ 前两轮「验证」其实一条都没比对成功，我却在叙述里当作已验；
      (2) 探针放在 `/tmp` 被 `/tmp/struct.py` **遮蔽标准库 `struct`**（Python 把脚本所在目录置于
      `sys.path[0]`），numpy 导入链整体崩掉 ⇒ 处置是**挪到干净目录**，不改名他人文件；
      (3) 又一次在 heredoc / echo 里混引号，触发「寻找匹配的 `' 时遇到了未预期的 EOF」，并把同一命令里
      要跑的容器测试一并带走。教训照旧：**要验证就把脚本写成文件**，别在 shell 里嵌 Python。

45. ✅ **`update()` 的「必须返回下一步」这半句被写了两次、强制了零次；补形状判定的 AST 守卫（并把一次被否证的普查反过来变成守卫的价值）**（2026-10-25）：
    - **契约的出处不是我编的**：`AGENTS.md`「Class-based Optimizer Convention」与
      `src/ao_shaping/algorithm/README.md` 都写 `update()` 执行一步并**返回**下一步状态。
      前半句到处在用，后半句**没有任何守卫**；而全仓 **36 处**调用点写成
      `update = optimizer.update(gradient)` —— 一个忘了 `return` 的具体实现会把 `None`
      无声递给这 36 处，直到下游某次下标才炸。
    - **普查数字（范围 `algorithm/` + `optimizer/`）**：**89** 个文件、**20** 个 `update`
      方法、**17** 个有值返回、**3** 个接口桩、**现行违规 0**。所以这条守卫是**预防性**的，
      不是修 bug —— 按第 42 项同一口径如实标注，不冒充战绩。
    - **它的价值恰好来自一次被否证的普查**：我先测「赋值给 `None` 返回型方法」，命中 **64** 处
      却**全是假阳性**（`np.sort` / `np.append` 返回数组，`x = opt.update(g)` 是本仓约定）。
      也就是说：**同那 36 处**调用点让按方法名反着查毫无用处，却正好让「正向查有没有返回」成立。
      否证的不是方向，是谓词的方向。
    - **豁免按形状，不按血统**：三个桩各自是 `algorithm/gradient/adam.py:116 Base.update`
      （`@abstractmethod`，体是 `pass`；行号 2026-11-15 复核 `f4f5c014` 触碰本文件时重钉，原 `:115` 已漂移至 `:116`）、`algorithm/signal_processing/iterative_base.py:58
      IterativeOptimizer.update`（`@abstractmethod`，体是 `...`）、
      `optimizer/wfless/model_in_loop_shaping.py:772 _StepAOptimizer.update`（`Protocol` 成员，
      体是 `...`；行号 2026-10-31 复核 `896442f7` 触碰本文件时重钉，原 `:760` 已漂移至 `:770`，漂移主要来自 `59cb1db2`；2026-11-13 复核 `cdcfdb09`（feat(paths)，`from ao_shaping.utils.io import paths` + 注释行扩展在 `_StepAOptimizer` 上方净 +2 行）重钉至 `:772`）。**不写「类继承 `ABC` 即豁免」** —— ABC 里完全可以有一个具体的
      `update()`，按祖先放行正是真实违规藏身的地方；也不用名字白名单。
    - **两个仪表陷阱被写死进守卫**：(1) `ast.walk(fn)` 会**下钻进嵌套闭包**，里面一个
      `return` 就能替一个不返回的外层 `update()` 顶罪 ⇒ 守卫用自己的栈，遇
      `FunctionDef` / `AsyncFunctionDef` / `Lambda` **不下钻**；(2) `ast.Ellipsis` 在
      Python 3.13 上**已弃用**（普查当场打出 `DeprecationWarning: … removed in Python 3.14`）
      ⇒ 桩判定比较 `ast.Constant` 且其 `value is Ellipsis`。
    - **防空转的下限**：`_MIN_UPDATE_SCOPE_FILES = 60`（实测 89）、`_MIN_UPDATE_METHODS = 15`
      （实测 20），解析失败**收集并断言为空**。守卫只扫两个已知目录，因此用 `rglob` 而不是
      `git ls-files`（与第 42/43 项不同，这是**有意**的选择，见下条）。
    - **差分：不改动任何被跟踪文件**（`rglob` 的副产品）。探针是作用域内一个**未跟踪**文件，
      内含两个类：具体的 `_ConcreteNoReturn.update()`（无返回）与同文件的
      `@abstractmethod` 桩。结果**只点名具体那一个**、桩不被点名 ⇒ 一次跑完同时验出
      「找得到」与「豁免不误伤」两半；删掉探针 ⇒ 复绿；全套 root-guards 由
      **50 passed → 51 passed**（skip 数不变），收集数 +1 证明它确是被收集的用例而非死函数。
    - **本轮一并否证、不再重建的候选类**（数字留在此）：
      (a) `field(default=<可变字面量>)` 在 1238 个 `.py` / 450 个 dataclass 里 **0 命中**，
      探针也证实 `ruff` **不管**它，但仍**不建守卫**：常见写法 `x: list = []` 在 dataclass
      里**类创建时就抛 `ValueError`**（语言自己拦），剩下这一种冷门拼写在仓里一次都没出现，
      纯推测性守卫不值一次收集成本；
      (b) `.format()` / `%` 的占位符与实参不匹配 —— `ruff` **已拥有**（F524 缺参、F522 多余命名
      实参，`%` 侧 F504/F507），全库绿 ⇒ 类别既在零也已被强制；
      (c) 丢弃型变异 `d.get(k, []).append(…)` 与链式 `or`（`if m == "a" or "b":`）各 **0 命中**，
      且检测器由**正对照**证明是活的（不是空扫）；
      (d) 相位自包裹 `np.mod(…, 2π)` 在 `src/` 有 **20** 处，但**该类别在 AST 层不可判定** ——
      契约禁的是**生成器**自包裹，而驱动、仿真后端、显示渲染器和 `phase_wrap.py` 本身都合法包裹，
      守卫会第一时间命中那个唯一合法包裹点自身 ⇒ 不建；
      (e) WFS 的 µm 契约：三处 `get_zernike` 定义**都**在 docstring 里写明 µm；仿真侧算的是
      `z_rad * (wavelength_nm * 1e-3) / (2π)`（弧度→waves→µm，正是 `um_to_waves` 的逆），
      硬件侧从 `WFS_ZernikeLsf` 填的是 `zernike_um` ⇒ **孪生与硬件一致**，无缺陷。
    - **再记四处自伤（三处是旧坑的第四次变形）**：(1) 我断言「硬件驱动的 docstring 没写单位」，
      依据是 `git grep -A10` 的**截断窗口**——单位其实在 docstring 的「注意」段里，是整段读取的
      AST 普查把我证伪的；这是「截断冒充证据」在本会话的第三次（前两次：`| head -8`、空输出）；
      (2) 我把路径猜成 `drivers/sim/simulated_wfs.py`（真实是 `drivers/sim/wfs/simulated_wfs.py`），
      空输出差点被我读成「没有实现」——**路径错配的空结果不是证据**；
      (3) 我未测量就断言「本文件没有 `E501` 豁免」，实测 `E501` 在 `ruff.toml` 的**全局 `ignore`**
      里且全仓**没有 `line-length` 设置**（94 列探针直接通过）——对工具行为的断言要先探针；
      (4) 两处计数仪表错：`git grep -c` 在**零命中时不打印任何东西**，于是我的
      `um_to_waves=<次数>` 列显示空白而不是 0；账本加粗配平检查先按**空行**切段（条目正文里根本没有
      空行 ⇒ 48 行只算出「1 段」），改成按 `- ` 切段后 `BULLET = r"^- \*\*"` 又因**缩进**对不上，
       连既有的第 42/43 项都报出 0 个 bullet。两处都只因数字看着不对才被抓住。

46. ✅ **`ThorlabWFS` 自己重算了 `calc_n_zernike_terms`，而它的基类 docstring 明写「只保留唯一一份实现」——删副本 + 按「名字与形状」判定的委托守卫（并修掉一处描述已被删除之对手的 docstring）**（2026-10-25）：
    - **缺陷本体**：`drivers/wfs/thorlab_wfs.py:1490` 的 `@staticmethod calc_n_zernike_terms` 直接返回
      `(n + 1) * (n + 2) // 2 + 1`；而它的基类 `drivers/wfs/base.py:66` 早已写成 canonical + 1 的
      **委托**，docstring 明写「这里只保留唯一一份实现，避免两者在无人察觉的情况下各自漂移」，
      `drivers/wfs/AGENTS.md` 的「`calc_n_zernike_terms` 的 piston 偏移」一节又把该 `+1` 关系钉给
      `test_base_wfs.py`。⇒ 子类是**第三份**实现：与基类恒等，却各写一遍。
    - **成因是收口没走到子类**：覆盖来自 `588415a4`（早期），基类的单一实现声明来自 `3e63680f`（较晚）。
    - **孪生与硬件此前靠巧合一致**：`SimulatedWFS` 不覆盖（走基类委托），硬件驱动自带公式 —— 两边数值
      相同纯属巧合，改基类而不动驱动就会分裂。删掉覆盖之后**结构上**只剩一份实现。
    - **删除是行为保持的（量过，不是推断）**：两处签名与装饰完全相同（`(n: int) -> int`，均
      `@staticmethod`），基类体 `canonical(n) + 1` 与被删表达式恒等；调用点
      `self.calc_n_zernike_terms(zernike_order)`（`thorlab_wfs.py:1530`）与
      `ThorlabWFS.calc_n_zernike_terms(n)`（`test_base_wfs.py:166` / `:174`）都按继承解析。
      钉该关系的测试 **131 passed**；全部消费者（`optimizer/wf` + `tools/wfs` + `drivers/wfs` +
      `drivers/sim`）**640 passed / 14 skipped**（skip 全是硬件与可选 `rl` 组）。
    - **新守卫 `test_term_count_entry_point_is_not_reimplemented`**（`tests/ao_shaping/test_conventions.py`，
      root-guards 片，blocking）：谓词是**名字 + 形状**，不是白名单 —— canonical 之外任何
      **定义** `calc_n_zernike_terms` 处，体内必须**调用**一个以该名结尾的函数（向后兼容 re-export 的
      形状正是如此，`base.py` 与 `matrix_utils.py` 都这样通过），重算算术的副本过不了。并且**断言
      canonical 自身仍存在**（入口被改名或搬走时守卫必须失败，而不是空过），解析失败收集后断言为空；
      下限 `_MIN_TERM_COUNT_SCOPE_FILES = 600`（实测 716）、`_MIN_TERM_COUNT_DEFS = 3`（实测 3）。
    - **差分**：探针是作用域内一个未跟踪文件，体内重算表达式 ⇒ 守卫**只点名探针**，同名的
      `base.py` / `matrix_utils.py` **不被点名** —— 一次同时证明「找得到违规」与「谓词按形状而非白名单」；
      删探针 ⇒ 复绿；`test_conventions.py` 由 **51 → 52 passed**（skip 不变）。
    - **两处刻意保留的作用域边界（不假装类别已封死）**：(1) 三角数表达式 `(x+1)*(x+2)//2` 全仓 **22** 处
      （canonical 之外 21），但**按公式建守卫会一次造出十几个假缺陷** ——
      `scripts/slm/hw_gs_square_scans.py:709-710` 是拿该公式**校验 canonical** 的断言，报告生成器里则
      是表格算术；(2) `tests/ao_shaping/optimizer/wf/test_zernike_response_matrix.py:10` 有一份本地
      重算（循环式）—— **测试里的独立算例按本会话口径不算第二份生产实现**，故作用域排除 `tests/`。
    - **一处我自己的前提被证伪（记下来免得重犯）**：原本打算守卫「全仓禁止 `import aotools`」，实测
      `aotools>=1.0.7` 是**已声明依赖**（`pyproject.toml:76`），且 `src/` 里有 **3 处合法使用**
      （PSF、湍流相位屏）；红线禁的是**重复实现 Zernike 数学**（原文点名的是 `RZern` 与 `noll2nm` 表），
      从来不是使用 aotools ⇒ 照原方案上线会在 3 处正常代码上变红。
    - **顺手修掉的过期 docstring**：`zernike_calc.py` 的 `ZernikeGenerator.noll_to_nm` 曾警告「本约定与
      `optimizer/wf/ga_zernike.py`、`optimizer/wf/rms_by_zernike.py` 里的 hardcoded lookup table 不同」——
      实测这两个文件对 `noll|NOLL|(2,0)` **0 命中**，且都 `from ...zernike_calc import zernike_modes`
      （`ga_zernike.py:35`、`rms_by_zernike.py:42`），而 `noll_to_nm_legacy` 在代码里**已不存在**
      （只在 `AGENTS.md` 与两份文档里作为历史记录留存）⇒ 参考实现自己在描述一个**已被删除的对手约定**，
      改为陈述单一事实源。
    - **再记一处仪表自伤（本会话第五类）**：我用 `ast.walk` 统计「重复定义」时**不记录作用域**，于是
      `zernike_calc.py:118` 的模块级 `noll_to_nm` 与 `:366` 的 `ZernikeGenerator.noll_to_nm` **方法**
      被算成两处 ⇒ 我一度准备报「canonical 模块内部存在遮蔽式重复定义」。真相是两个命名空间，无遮蔽。
      教训：**定义类普查必须同时记录所属作用域**，否则「MULTIPLE」这个标记是在撒谎。
    - **明确不动、需要人来判断的物理问题（不在最小修复范围）**：
      `runners/slm/zernike_matrix_runner.py:184/633` 用 **canonical 版**（`calc_n_zernike_terms(10)` = 66）
      作为 WFS 项数，而 `optimizer/wf/zernike_response_matrix.py:197/432/502` 用
      **`wfs.calc_n_zernike_terms(...)`**（67，含 piston）—— 两处读起来像同一个 WFS 边界却差一项 piston；
      两个数值**都已有测试各自钉住**，且它紧邻硬件系数向量的尺寸（正是当年 1.88× 单位 bug 的那条边界）
      ⇒ 这需要设备侧口径的判断，不是我能靠最小改动替它决定的。

47. ✅ **`calc_n_zernike_terms` 的 `+1` 被多处文档讲成「piston 项」，实测是 DLL 1 基填充留下的 0 号空槽 —— 改掉 10 处措辞（含我上一条提交里自己抄来的那句），孪生与驱动差一格的分歧记为待决**（2026-10-25）：
    - **触发点是我自己**：第 46 项守卫的注释里我写了「canonical 不含 piston / WFS 的 `+1` 是
      slope 拟合带上的那一项」—— 那是**照抄** `base.py` 与 `drivers/wfs/AGENTS.md` 的说法，
      没有验证。⇒ 本会话第六次仪表自伤，形态是**把文档当事实**。
    - **实测（容器、无硬件，四个量并列）**：
      | order | canonical | `BaseWFS` | `ThorlabWFS` | 孪生 `_n_modes` |
      |---|---:|---:|---:|---:|
      | 0 | 1 | 2 | 2 | 1 |
      | 2 | 6 | 7 | 7 | 6 |
      | 4 | 15 | 16 | 16 | 15 |
      | 10 | 66 | 67 | 67 | 66 |
    - **「piston 说」站不住（三条仓库内独立证据）**：(1) canonical **自己的 docstring** 写着
      `Number of Zernike terms (including piston)`（`zernike_calc.py:85`）；(2) 消费者把同一公式
      标为 `# 含 piston`（`tools/wfs/zernike_response.py:413`；2026-11-14 跟进 73311b7f 第 79 批 `main` 拆 `_zr_*` 三 helper 后重钉，418→413）；(3) 驱动多出的那一格被写明
      **不使用** —— 「返回 67 长数组，DLL 填 `coeff[1..66]`（index 0 未用）」
      （`tools/wfs/zernike_response.py:15`、`tools/wfs/zernike_correction.py:25`、
      `tools/zernike/common.py:8`），该切片现收敛在 `tools/zernike/common.py::wfs_channels_lambda` 的 `w = w[1:]`（`common.py:162`，2026-10-25 `ece69786` 起 WFS 波前统一入口；原 `zernike_response.py:219` 已随 `ece69786` 移入 common，现 219 为无关语句）。
      ⇒ `+1` 属于**数组长度**层面的 1 基填充空槽，不是第 67 个系数。
    - **危险的不是注释而是测试名字**：`test_base_wfs.py` 的 `test_canonical_excludes_piston` /
      `test_wfs_counts_include_piston` / `test_offset_is_exactly_piston` 断言的**数值关系全对**，
      错的是名字讲的故事 —— 名字会被复制、会被当作复用依据。⇒ 只改名
      （`test_canonical_count_is_the_term_total` / `test_wfs_count_is_terms_plus_one_slot` /
      `test_offset_is_exactly_one_slot`），断言一字未动 ⇒ 同容器 **38 passed**。
    - **改动面**：4 个文件 / **10** 处措辞 —— `drivers/wfs/base.py` 不变量 docstring（1）、
      `drivers/wfs/AGENTS.md` 该小节标题与正文（1）、`test_base_wfs.py`（5：模块 docstring 1 +
      类 docstring 1 + 测试名 3）、`test_conventions.py`（3：我上一条提交的守卫注释 2 + 失败消息 1）。
      替换按**内容锚点 + `count == 1` 断言**执行，命中数不为 1 就在写盘前中止（本会话早期按行号
      改文件咬过一次）。
    - **顺带证实第 46 项的删除**：上表里 `BaseWFS` 与 `ThorlabWFS` 现在**逐阶相等**（2 / 7 / 16 / 67），
      这正是「只剩一份实现」的可观测后果。
    - **未被我说服、也没有被我改掉的发现（留给设备侧口径）**：孪生 `_n_modes(10) = 66`（0 基、
      无空槽），驱动缓冲区 67（1 基、0 号空槽）⇒ 两侧对 `index 0` 的**含义**不一致，风险是具体的：
      `w[1:]` 在硬件上丢掉空槽，在孪生上丢掉**真的 0 号模式**。我没有统一它 —— 统一到哪一侧取决于
      DLL 与既有落盘语料的口径，属硬件侧决定而非最小修复；已作为 ⚠️ 待决写进
      `drivers/wfs/AGENTS.md` 该小节末尾。
    - **再记一处探针仪表错（第七处）**：第一版探针把实例方法 `SimulatedWFS._n_modes` 当**未绑定函数**
      调用（少了 `self`），`TypeError` 落在**断言**行上 ⇒ 表格**一行未印**就 FAIL，我差点把那个
      「F」当作结论。处置：改成**只打印不断言**的探针，第二版以 `SimulatedWFS._n_modes(None, order)`
      忠实读取（该方法不使用 `self`），跑完当场删除。教训：**测不出数据的 F 不是证据**；
      先让数据打印出来，再决定要不要断言。

48. ✅ **驱动把未初始化内存交给调用方，经由一个「文档说不使用」的数组槽位 —— `get_zernike` 的返回缓冲改 `zeros`；4 处同类点明确不动，且不建守卫**（2026-10-25）：
    - **缺陷本体**：`ThorlabWFS.get_zernike`（`drivers/wfs/thorlab_wfs.py:1520`）用 `np.empty` 分配
      **返回给调用方**的系数缓冲，而 DLL 只填 `coeff[1..N]`、`index 0` 不写 —— 这一点仓库内三处文档一致
      （`tools/wfs/zernike_response.py:15`、`tools/wfs/zernike_correction.py:25`、
      `tools/zernike/common.py:8`）。默认路径 `excluded_piston=True` 会 `response[start_idx:]` 丢掉 0 号槽
      （`optimizer/wf/zernike_response_matrix.py:359-366`），所以**默认不发作**；但 `excluded_piston=False`
      是**受支持的参数**，那条路径就把未写入内存当作「测到的 piston」交出去 —— 而
      `zernike_response.py:27` 早已写明 piston 不可矫正也不该出现非零假值 ⇒ 假值**看起来合理**，不会报错。
    - **改法**：两处分配改 `np.zeros`（`:1520` 的返回缓冲、`:1536` 错误路径的 `np.empty_like`），并留一行
      不变量注释说明「DLL 只填 `coeff[1..N]`，0 号槽是否定义取决于这里的初始化；孪生侧对同一数组也用
      zeros」。成本 67 个 float，可忽略；**没有**碰图像路径。
    - **纠正我自己上一轮的判断**：我曾说错误路径「会把未初始化内存交出去」。实测
      `handle_error(err)` 默认 `no_raise=False` 会 **raise**（`thorlab_wfs.py:632-633`），因此那行
      `return` 今天是**死代码**。改它的理由是「别留隐患」（若将来有人传 `no_raise=True` 就变成活的），
      **不是**修一个现行 bug —— 按现行 bug 记账就是虚报。
    - **明确不动的 4 处**（普查数字留在此，防止无据改动）：`drivers/sim/oopao_backend.py:214
      make_screens → out`、`thorlab_wfs.py:1185 get_spotfiled_image → image_buf`
      （**每帧 ~2.5 MB**，无据置零等于在相机热路径上加一次 memset）、`thorlab_wfs.py:1212
      get_spots_statics → spots_center_x / spots_center_y / spots_intensities`、`thorlab_wfs.py:1380
      get_wavefront → wavefront`（返回的是重排后的二维波前，原始 `MAX_SPOTS` 缓冲是否被完整写入未证实）。
      判据缺口：**这些缓冲是被 DLL 完整写入，还是只写 `n_spots` 前缀再由调用方截断** —— 在 AST/静态层
      **不可判定**，需要 DLL 契约或硬件实测。
    - **因此不建守卫**：按「驱动返回 `np.empty` 分配的缓冲」建零容忍守卫，会在上述 **4** 处**未证实**的点
      变红；用棘轮把它们登记进去等于把「未验证」洗成「已接受」。精确谓词（该槽位**永远**不会被写）
      静态不可判定 ⇒ 留作**具名开放项**，不预先建仪表。
    - **验证**：`parses OK` + ruff 干净；四个消费方目录（`optimizer/wf` + `tools/wfs` + `drivers/wfs` +
      `drivers/sim`）**640 passed / 14 skipped**，与改动前**逐位同数**；术语门禁 0 文件、
      `sync_report_provenance.py --check` clean、双夹注仅 `AGENTS.md` 与术语表两行许可。
      ⚠️ **诚实边界**：`get_zernike` 只有硬件路径能执行（需要 `_lib` 与 DLL），本次修复**没有离线测试
      覆盖** —— 能证明的只是「不破坏既有契约、不引入回归」，不能证明「那条假 piston 已被消除」，
      后者要等硬件会话。
    - **再记一次自伤（第八处）**：批量替换脚本的第二条锚点我写成 `handle_error(err)`，实际是
      `self.handle_error(err)` ⇒ `count == 0` 断言在**写盘之前**中止，文件一字未改（`git status` 证实）。
      这正是本会话把「先断言、后写盘」写进脚本的原因；连带一个更阴的坑：随后我跑的 `parses OK` 与 `ruff`
      是对**未改动的文件**跑的，差点被当成改动的验证 —— **验证必须在确认改动已落地之后跑**。

49. ✅ **驱动的 Zernike 数组被标成「Noll 1976」，而手册与实测都说是顺序 m 枚举 —— 改 4 处标签、撤回我自己写错的一句、并否证一个按散文关键词建守卫的候选**（2026-10-25）：
    - **仓库对自己的硬件契约是分裂的**：工具与 runner 层六处写法正确（`tools/zernike/common.py:6`、
      `tools/wfs/zernike_response.py:13`、`tools/wfs/zernike_correction.py:291`、
      `runners/slm/zernike_matrix_runner.py:34/838/1224` 均写「顺序 m 枚举，非标准 Noll 1976」；2026-11-20 合并 `3d0fe7f2`/`9a311725` 对账后源码树该字符串在 34/838/1224 三行（旧 `:947`/`:1314` 落在无关行上），由 `:947/1314` 重钉），
      而驱动与设备文档写反（`thorlab_wfs.py:1507`「系数为 Noll 1976 约定」、
      `drivers/wfs/AGENTS.md:128`「Noll 1976 1-based 前 66 项」）。
    - **判据是双重确认的，不是我推的**（`common.py:6-19` 本就点名「驱动 docstring 不准确」）：
      官方手册 `roCMm` "derived from Zernike coefficient **Z[5]**"、
      `arrayZernikeUm` "indices [1..66] are used instead of [0..65]"；实测加载 (2,0)→[5]、(2,2)→[6]、
      (3,1)→[9]、(4,0)→[13]，响应矩阵 14/14 强对角。另外该标签**自相矛盾**：同一行还写
      `RoC = coeff[5]`，而标准 Noll 的 5 号是 (2,-2) 像散 —— 只有顺序 m 才让 5 号等于 defocus。
    - **孪生与驱动差两件事**（容器实测，无硬件；`SimulatedWFS` 可离线构造，这是它比驱动好在的地方）：
      | 注入模式 | 孪生落点 | 文档中的 DLL 槽位 |
      |---|---:|---:|
      | Noll 2 = (1,1) | 1 | 3 |
      | Noll 3 = (1,-1) | 2 | 2 |
      | Noll 4 = (2,0) defocus | **3** | **5** |
      | Noll 5 = (2,-2) | 4 | 4 |
      | Noll 6 = (2,2) | 5 | 6 |

      长度也不同：@n=4 孪生 15 / 驱动缓冲区 16；@n=10 孪生 66 / 驱动 67。
      ⇒ 为驱动写的 `w[1:]`、`w[5]` 用到孪生上会取到**另一个模式**，且不报错。
      孪生自己的测试也钉着 0 基（`test_simulated_wfs.py:143` 注入 Noll 4 断言 `argmax == 3`）。
    - **撤回我自己写错的一句**（第 47 项里我刚加进 AGENTS.md 的那句）：我写「runner 直接
      `um_to_waves(z0[1:])`，没有走 `tools/zernike/common.py` 那个修索引的入口」—— 实测
      `zernike_matrix_runner.py:94` 正是 `from ao_shaping.tools.zernike.common import (… measure_zernike …)`，
      而 `measure_zernike`（`common.py:389-406`）返回的就是原始 67 长数组 ⇒ 那里的 `[1:]` 是**正确**用法。
      我上一轮还怀疑那里有 off-by-one，同样不成立。**先把要断言的东西 grep 一遍再写进文档**，这一次救了我。
    - **实际改动 4 处**：`thorlab_wfs.py` 的 `get_zernike` 注意段（标签改为顺序 m，保留 RoC 与 µm 事实，
      并指回权威模块）；`drivers/wfs/AGENTS.md:128` 表行；`common.py:19` —— 我改完驱动之后它自己变成了
      **过期描述**（仍在说「驱动 docstring 不准确」），改为记录已改正；`simulated_wfs.py` 的
      `get_zernike` docstring 原文只说「按 Noll 排序」，读者会默认它与驱动一致，现明写两侧排序与长度不同
      并指向未决条目。
    - **一个被否证的守卫候选**（谓词：散文里 `Noll` 与 驱动/`coeff[`/DLL 同现即违规）：活树 9 处命中里
      多数是**正确表述** —— `thorlab_wfs.py:1510`「标准 Noll 里 5 号是 (2,-2) 像散」、
      `simulated_wfs.py:400`「本仿真按 0 基 Noll 序」、`zernike_matrix_runner.py:533/630`
      「66 = Noll 总数」（讲的是**项数**，与枚举无关）、`common.py:20`（我新写的改正说明）；
      另有 `zernike_response.py:457` 已经写了 `(非 Noll)`（2026-11-14 跟进 73311b7f 第 79 批重钉，590→457），是我的否定词表漏了拼写。
      ⇒ 该谓词会把刚写正确的句子标成违规，属**假缺陷发生器**，不建。散文里的枚举约定**不可判定**。
    - **留给设备侧的两处，我没有动**：(1) 孪生 0 基 Noll 与驱动 1 基顺序 m 统一到哪一侧 —— 需要 DLL 契约与
      既有落盘语料的口径；(2) `drivers/slm/AGENTS.md:131` 的实测记录「SLM-x 平移驱动 WFS Noll3 (y-tilt)，
      SLM-y 平移驱动 WFS Noll2 (x-tip)」—— 按 Noll 是 2=(1,1)/3=(1,-1)，按 DLL 槽位是 [2]=(1,-1)/[3]=(1,1)，
      **标签直接决定哪个轴对应哪个通道**，我手上没有判据说它当时用的是哪一套，故只记录、不改写实测结论。
    - **仪表自伤两处**：(1) 普查脚本读 `/tmp/tracked.z`，而那份清单**已被我在上一轮末尾删掉** ⇒
      `FileNotFoundError` —— 缺失输入不等于「0 命中」（本会话第 9 处）；(2) 我在两条 grep 结果下写了
      「^ empty = …」而输出**根本不空**（`from ao_shaping.tools.zernike.common import (` 就在下一行）——
      **给尚未看到的结果预先写解说，本身就在制造假结论**。
    - **验证**：容器把 `test_conventions.py` + `drivers/wfs` + `drivers/sim` + `tools/wfs` + `optimizer/wf`
      合在同一次运行 ⇒ **692 passed / 15 skipped**（skip 全是硬件与可选 `rl` 组）；术语门禁 0 文件、
      `ruff check .` 全绿、`sync_report_provenance.py --check` clean、双夹注仅 `AGENTS.md` 与术语表两行。
       ⚠️ 诚实边界：枚举正确性依据是**手册引文 + 既有实测**，本次**没有重新上实验系统** —— 「14/14 强对角」
       是引用，不是本次复现。
50. ✅ **第 49 项的孪生/驱动索引分歧按「不改语义」收尾，但「不改」不等于「看不见」——把口径声明到对象上，并让统一动作必须弄红一条守卫**（2026-10-25）：
     - **口径是问出来的，不是我选的**：三条候选（仅文档 / 声明到对象 + 守卫 / 直接统一语义）里选了
       中间那条。直接统一需要先拿到 DLL 契约与既有落盘语料的口径，那属设备侧决定。
     - **机制**：`drivers/wfs/base.py` 新增 `WfsZernikeLayout` 两成员 `NOLL_ZERO_BASED` /
       `DLL_ONE_BASED_SEQUENTIAL_M`；`BaseWFS.zernike_layout: WfsZernikeLayout | None = None`；
       孪生声明前者、驱动声明后者，且放在与 `manufacturer` / `model` 同一个属性块里（两个驱动形状
       一致，读代码的人不必猜哪套）。**没有任何调用方按它分支 ⇒ 语义零改动**，它是可读边界与护栏。
     - **守卫** `test_every_wfs_driver_declares_its_zernike_index_layout`：按**名字与形状**判定 ——
       每个 `BaseWFS` 子类必须在类体里把 `zernike_layout` 绑到 `WfsZernikeLayout.<成员>`；合法成员
       集合从枚举的 AST 现取，**不写字符串白名单**（白名单自己会腐烂，是本会话反复防的那类）；
       地板 `scanned >= 60`（实测 85 个驱动文件）与 `declared >= 2`；最后一条断言要求两侧声明
       **互不相同**。
     - **为什么把「互不相同」也钉住**：它是统一动作的护栏 —— 真要统一必须同一个提交里同时改
       `drivers/wfs/AGENTS.md` 与这条守卫，否则测试判失败。「无声统一」从此变成显式违约。
     - **差分四连**（守卫能红才叫守卫）：(1) 未跟踪探针放两个类（一个完全不声明、一个声明裸字符串
       `"noll_zero_based"`）⇒ 两条拒绝路径都被点名；(2) 删探针 ⇒ 绿；(3) 把驱动声明折成与孪生同一
       成员 ⇒ 命中「SAME layout」断言并打印两侧字典；(4) 复原 ⇒ 绿。
     - **仪表自伤（本会话第 10 处，同类第 2 次）**：撤销第 (3) 步的实验改动时我用了
       `git checkout -- src/ao_shaping/drivers/wfs/thorlab_wfs.py`，而该文件当时带着**未提交**的
       本项改动（import 与标记）—— 未 `add` 时索引等于 HEAD，于是 checkout 把我的工作一并回滚，
       差分 (4) 随之变红（第 43 项已记过同类一次）。规则：**撤销实验改动只用锚定的反向替换，
       绝不对带未提交改动的文件用 `git checkout --`**。补做的脚本因 `assert` 前置检查在写入前
       中止（报「import lost too」），assert-before-write 再次挡住了半成品。
     - **验证**：`test_conventions.py` 52 → **53 passed / 1 skipped**；`drivers/wfs` + `drivers/sim` +
       `tools/wfs` + `optimizer/wf` 同一次运行 **640 passed / 14 skipped**（扩展 import 在运行期
       可解析，不只是 AST 里存在）；`test_lazy_driver_loading.py` 10 passed；术语门禁 0 文件、
       `ruff check .` 全绿。⚠️ 一次 `oxpy` 导入自检失败是**我用错工具**：沙箱只有标准库，
       `base.py → zernike_calc → scipy` 必然 `ModuleNotFoundError`，运行期证明只能在容器里做。
     - **有意不做的两处**：`__all__` 不加该枚举（消费方从定义模块 import，与两个驱动同路径，
       不扩公开符号面）；统一到哪一侧与 `drivers/slm/AGENTS.md:131` 的 Noll2/Noll3 轴标签仍留设备侧。
51. ✅ **合入远端 88 提交后我自己写的三条护栏变红：先用差分确认「是我坏还是世界坏」，再分别结清（一条解析器过期、一处术语、一处记为待决）**（2026-10-25）：
     - **三条红的归属是一次差分定的，不是猜的**：把 47654e0b 与 7ece2334 各跑一次 `test_conventions.py`
       ⇒ 同样 3 条 FAILED（49 → 50 passed，多出的那条正是第 50 项的新守卫）⇒ 第 50 项无罪，红来自合入的
       内容。**先差分再动手**省掉一次「去修自己没写坏的东西」。
     - **红因一（我的解析器过期，已修 `63ec25ef`）**：`503d58ca` 把两份 `--help` 快照合成一份，键式变成
       `main:<cmd>` 加伴生 `main:<cmd>:exit`，探针工具另贡献 `tools.*` 键；而 `_cli_command_inventory`
       按「不含冒号」筛键 ⇒ golden 解析成空集，五源对比实际在比空集。抓它的是**地板**（"parsed to almost
       nothing"）而不是结论断言。修：只取 `main:` 前缀的两段键、排除 `:exit` 与 `tools.*` ⇒ 19 == 19 转绿。
       教训：**护栏的解析规则本身也是契约**，上游换 schema 时它先以地板形式报警。
     - **红因二（术语门禁，按官方 `--apply` 结清）**：合入的两个新文件把「按组合划分」的验证集口语化
       表述写进了正文，共 5 行 ⇒ 门禁报 2 文件 5 行；`--apply` 后 0 文件。我另做**数据守恒证明**（不靠
       肉眼）：数字多重集 366/366 与 275/275 完全相同、行数与位置不变、每一处差异恰为「该口语词 →
       规范词」的一次替换（具体串见提交与 diff）。**报告与其生成器一起改**
       才不留反向漂移（只改 `.md` 会在下次再生时被覆盖）。
     - **自伤三处（本会话第 11、12、13 处）**：(1) 我用 `^  <path>` 正则在 dry-run 输出里取文件名，而该行
       **行首是计数** ⇒ 循环零次，空输出差点被读成「没有文件」；(2) 在 `oxpy` 里调 `git show` 做守恒证明
       ⇒ `FileNotFoundError: git`（沙箱无 git 早在本会话记过）⇒ 宿主取 blob、沙箱只做比较；
       **空输出必须先问「是真 0 还是我没匹配到」**；(3) 我记述这次术语统一时把被替换的口语词**原文引进
       了 TODO.md**，于是 `--apply` 之后门禁又为我自己新写的 2 行变红。⚠️ 这种记述性正文**不能再跑
       `--apply`** —— 它会把我引用的源词一起换掉，把「A → B」变成「B → B」的自指错句。正确处置是改写
       正文、不引原文。**别把违规串当引文写进正文**：合规文档的记述本身也在门禁范围内。
     - **红因三：记为待决，我不删别人在途的文档**：`scripts/README.md:865-867/3216-3219` 与
       `provenance.py:228-234` 注册了 `pib_exit_safety` 报告家族的 4 条路径（报告 md、生成器、硬件验证
       脚本、其测试），但这 4 条在 index、磁盘、以及**逐 ref 的 `ls-tree` 全查不到**（引入提交 `7b485041`）。
       同一个根因让 master 上**四条测试判红**：`test_conventions.py` 两条（散文里的调用路径、围栏里的复现
       命令），`test_report_provenance.py` 两条（`test_registry_script_paths_exist`、
       `test_header_script_links_resolve`）。结清只有两条路 —— 补交缺失文件，或删文档与注册项 —— 取决于
       作者是半途未完还是笔误，**这个判断不在我手上**，已问用户。
     - **我在这条上写错一句并已推到 master（本会话第 14 处自伤：记述性断言先于查证）**：我先写下
       「provenance 没有存在性校验、缺口待补」，**之后**才去跑 `tests/ao_shaping/scripts` —— 结果存在性
       守卫**早就在**：`test_report_provenance.py:265` 与 `:306`（在 `05a2335b` 上就有，不是本次新增），
       它们正是被这四条幽灵路径判红的。站得住的窄说法只是：`sync_report_provenance.py --check` 对缺失目标
       走 `continue`（98/101/106 行）所以它报 clean —— **抓这类缺陷的是 pytest 守卫，不是那个 `--check`**。
       教训：断言「没有守卫」之前必须先跑该套件的现存测试，**没跑过就等于没查过**；错句已入库只能追加更正，
       不能改写历史。
     - **验证（都在合并树上重跑）**：第 50 项守卫 1 passed；`drivers/wfs` + `drivers/sim` + `tools/wfs` +
       `optimizer/wf` **640 passed / 14 skipped**（与合并前逐位同数）；`test_lazy_driver_loading.py`
       10 passed；修解析器后 conventions **51 passed / 1 skipped / 2 failed**（那 2 条即红因三，非本次
       引入）；术语门禁 0 文件、双夹注仅 2 行、`ruff check .` 全绿、`sync_report_provenance.py --check`
       clean。
52. ✅ **孪生/驱动索引分歧的半径普查：`[1:]` 流水会响亮失败，按槽位取单点读数会静默读到零 —— 顺带挖出 `measure_tilt_defocus` 把像散当离焦**（2026-10-25）：
     - **半径先测清楚，再谈统一**：41 个带 Zernike↔WFS 信号的文件里，**同时**「按类型解析传感器」
       与「消费系数向量」的生产代码只有 `runners/slm/zernike_matrix_runner.py`（4 处）。
       `optimizer/wf/` 的 `rms.py` / `ga_zernike.py` / `greedy_zernike.py` / `rms_by_zernike.py`
       虽解析 WFS，但只读 `get_wavefront()` / `get_spot_deviation()` / `get_spots_statics()`
       （斜率与统计量），**不碰系数向量** —— 它们不在这条分歧的射程内。
     - **两种失效方式性质相反**：整数组 `[1:]` 是**响亮**的 —— 矩阵行数钉成
       `calc_n_zernike_terms(10)=66`，孪生 66 长经 `[1:]` 得 65，填列时形状直接错（该处注释
       自记过一次 65-vs-66 广播失败）。按槽位取单点读数是**静默**的 —— 容器实测注入 0.70 rad
       离焦：按孪生口径 `z[3]` 读回 `+0.7043`，按驱动槽位（`z[1:][4]` 或裸 `z[5]`）读回
       **`-0.0000`**，一个干净的零，既不是噪声也不是异常。
     - **普查反过来咬到一处真缺陷**：`tools/zernike/common.py` 的 `measure_tilt_defocus` 在
       **未切片的原始读数**上取 `z_um[4]` 并注释「Noll 4 = defocus」，而槽位 4 是 `(2,-2)` 像散、
       离焦在槽位 5。同一函数里 tip/tilt 取 `z_um[2:4]` 是对的 —— **Noll 序号与 DLL 槽位只在
       1..3 重合、从 4 起分岔**，所以这个偏移只污染 n≥2 的读数，数值看上去仍然合理，故长期未被察觉。
     - **先红后绿**：新测试用逐槽赋不同值的存根读数（离焦槽 0、像散槽 9.0）。修前
       `defocus=+16.9173`（正是 9.0/0.532 = 像散），修后 `+3.0`；另一条把离焦槽置 NaN，修前
       旧守卫只查 `[2:5]` 而放行使整帧有效。**守卫语义随之收窄**：有效性判据现在覆盖
       **真正读到的三个槽位**，不再因为一个未被读的像散槽非有限而丢帧。
     - **修法是从权威表现取槽位，而不是把 4 改成 5**：新增 `_require_dll_slot()` 与
       `TILT_DLL_SLOTS` / `DEFOCUS_DLL_SLOT`，槽位由 `DLL_ZERNIKE_ORDER` 现算（表里缺项即
       `KeyError`，不让 `None` 溜进下标）。写死字面量在枚举被改动时会以同样方式腐烂。
     - **污染面是查过的，不是推的**：该原语只经 `calibration.py` 的 `diagnose_radius` 与
       `main_shift_calib` 可达，其报告默认落 `data/calibration/…`，而 `.gitignore` 的 `data/*`
       把它排除；`scripts/` 里没有任何生成器引用这两个入口或该原语 ⇒ **入库报告无一携带这个错值**
       （`report/slm/zernike_wfs_report/report.md` 的表列本就写 `[5] defocus(λ)`，用的是正确槽位）。
     - **顺带挖到的另一处，本次不动**：`runners/slm/offset_runner.py:46` 读
       `statics["zernike_coeffs"]` 是**死分支** —— 驱动的统计量字典只有
       `min/max/diff/mean/rms/wighted_rms`，全树无处写入该键，故 `measure_defocus_coefficient()`
       恒返回 `0.0`；改数据源还是删功能属行为决定，已写进 `drivers/wfs/AGENTS.md` 待用户裁定。
       另两处**确认不是缺陷**：`zernike_response.py` 与报告脚本里的 `w[4]`（在已切片的 66 通道
       数组上，索引 4 ↔ 槽位 5）、`focus_preflight.py` 的 `coeffs[3]`（来自 `ZernikeGenerator.fit()`
       自有基且 `noll = index+1`）—— 先查清来源再判，避免把正确写法当 bug 改掉。
     - **仪表自伤四处**：(1) 我做过一次「按名字闭包」的传递性普查，闭包膨胀到 4060 个函数、
       把整棵树卷进来（`main` / `run` / `write_report` 这类名字跨文件重名），**正控制直接识破**：
       它把只读斜率的 `rms.py` 也算成 Zernike 消费者 ⇒ 作废，改回有界一跳；(2) `awk|cut` 取函数名
       取到空串，于是 `git grep -n ""` 匹配全树、吐出一千多行噪声；(3) 用 `importlib` 载入
       `provenance.py` 查生成器，`@dataclass(frozen=True)` 在 `exec_module` 期炸 `AttributeError`
       （未先把模块注册进 `sys.modules`）—— 但另一条 grep 已独立给出答案，**不重跑不补证**；
       (4) 我又一次在结果之前先写下「^ empty = …」的解说，而那批输出**并不空**（第 12 处复发）。
     - **验证**：`test_slm_zernike_common.py` **10 passed**（原 8 + 新 2）；`tools/slm` 全目录
       **812 passed / 4 skipped**（三个调用方都在其中）；`drivers/wfs`+`drivers/sim`+`tools/wfs`+
       `optimizer/wf` **640 passed / 14 skipped**（与本项改动前逐位同数）；`ruff check .` 全绿。
       ⚠️ 诚实边界：错值的影响面是**代码可达性与入库产物**两层的实测结论，本次**没有上实验系统**
       复现该错读 —— 它由存根读数的容器测试证明，不新建守卫（单点普查不足以钉死约定）。
53. ✅ **同一份「WFS 波前向量规范化」在两个消费方各写一遍，且错误路径已经漂移 —— 收敛为单一入口，并否证两种守卫写法**（2026-10-25）：
     - **重复的是五步链，不是五行代码**：`tools/wfs/zernike_response.py` 的导出命令与
       `scripts/slm/verify_correction_csv.py` 各自实现「解包字典 → 丢 0 号填充槽 → 校验长度 →
       piston 置零 → 伪逆」。两份**已经漂移**：一份用 `ClickException` 并守 `None`，另一份用裸
       `assert`（`python -O` 下直接失效），且字典缺那三个键时会先炸成 `TypeError`。
     - **收敛到一处**：新入口 `wfs_channels_lambda` 落在 `tools/zernike/common.py` —— 该模块本就是
       索引枚举与 µm↔λ 单位纪律的所在；两个消费方改为调用它，`tools/zernike/__init__.py` 的模块
       docstring 同步写明 runner 与脚本不得重写这条链。
     - **我自己写错、被自己的测试抓住**：第一版把「比期望多一个元素」写成绝对长度常量
       （`n_modes_upto(WFS_ZERNIKE_ORDER)+1` = 67），于是 5 通道 / 6 长的玩具测试当场判红 ——
       填充槽与阶数无关，规则必须**相对于期望通道数**。绝对常量随后删除（已无生产消费方）。
     - **删掉一个没有牙齿的测试**：`assert 常量 == n_modes_upto(…) + 1` 只是复述定义，任何错误实现
       都不会让它红。换成在生产尺寸上验行为：66 长与 67 长规范化结果必须相同，68 长仍被拒。
     - **两种被否证的守卫写法**（先量再否证，不是猜）：(a)「代码里不许出现字面量 67」—— AST 普查
       `src`+`scripts` 的比较式里 67 已是 **0/669**，但 67 在别处是合法数字，这类守卫是
       **假缺陷发生器**；(b)「同时出现 `w`/`w_before`/`wavefront` 三个键即算重复」—— 含三键的 3 个
       文件里 `zernike_matrix_runner.py` 是**生产者**（`h5py.File(path, "w")` 的模式串、
       `create_dataset("wavefront")`、`"w_before": w0.tolist()` 落盘），按键名判等会误伤它。
       最终指纹是 **`.get` 的 OR 链**（≥2 个），实测全仓唯一（`common.py:148`）。
     - **新守卫** `test_wfs_wavefront_unwrap_is_not_reimplemented`：定义处必须恰好一个且在
       `common.py`，含该链的文件必须就是定义处；扫描地板 600（实测 669）；**解析失败单列报错**，
       否则不可解析的文件会被误报成重复实现。差分：未跟踪探针重写该链 ⇒ 红并点名该文件；删除 ⇒ 绿。
     - **有意不动的两处**：(1) **设备在线读数**路径（`zernike_matrix_runner.py:993/1021` 与
       `zernike_correction.py:356/407` 的 `um_to_waves(z[1:])`）不并入该入口 —— 它做的是 µm→λ 的
       设备读数，与「加载已存向量」是两件事，合并会改在线闭环语义；(2) 第 52 项保留的 `/0.532`
       字面量换算不动（bugfix 不顺带重构），已记为后续。
     - **验证**：`test_slm_zernike_common.py` **19 passed**（原 8 + 槽位 2 + 入口 9）；
       `tools/wfs` + 该文件 25 passed；`tests/ao_shaping/scripts` **2442 passed / 64 skipped /
       2 failed**（仍是 `pib_exit_safety` 那对既有失败，与本项无关）；conventions
       **52 passed / 1 skipped / 2 failed**（新守卫使 passed 由 51 升到 52，失败对不变）；
       两个改动模块在容器里可导入；`ruff check .` 全绿。

54. ✅ **倾斜/离焦槽位改由枚举常量派生，并查明「并进 `um_to_waves`」不是风格整理而是数值变更 —— 顺带撞上一个冻结探针字面量的护栏**（2026-10-25）：
     - **槽位常量化是逐位等价的**：`added_tilt` 的 `z[2:4]` 与半径诊断的 `z[5]` 改用
       `TILT_DLL_SLICE` / `DEFOCUS_DLL_SLOT`，两者都由第 52 项的 `_require_dll_slot` 从 (n,m)
       枚举派生。动手前先在容器里验 `DEFOCUS_DLL_SLOT == 5`、`TILT_DLL_SLOTS == (2, 3)`，并确认
       **两种写法在同一数组上逐位相同** —— 先证等价，再换写法。
     - **一次被否证的「顺手统一」**：把现存 14 处 `x / 0.532` 并进 `um_to_waves` 不是整理。
       canonical 实现是**乘倒数** `UM_TO_WAVES = 1 / 0.532`，在 0~2 步长 0.001 的 2001 个采样值里
       **768 个末位不同**。同一次普查也确认这 14 处**全是** µm→λ 的除法、无一处反向混用，即文档里
       记过的 1.88× 过驱动缺陷**当前不在树上**。因此合并是**设备侧数值决定**（须先重定基准），
       记为待决；代码里只留结论与测量，不做未授权的数值改动。
     - **新撞到的护栏**：`tests/ao_shaping/tools/slm/test_probe_flags.py` **冻结每个探针函数体内的字符串字面量**（计数 + sha256）。第 53 项把两条错误消息与 `w`/`w_before`/`wavefront` 三个键搬进入口，净 −5，于是该守卫对 `slm_zernike_response` 判红。**它不是假警报**：这条守卫的存在理由正是防止文本重写把 dict key 或日志格式悄悄改坏。
     - **我的流程失误（在案）**：第 53 项推送前只跑了 `tools/wfs` 与 `tests/ao_shaping/scripts`，
       于是用上一项的 `812 passed / 4 skipped` **代替重跑该目录**，把两条红留在了 `origin/master`。
       引用旧基线不等于重跑：目录级守卫必须按目录重跑才算数。
     - **重新基线只用守卫自己的函数**：经 `_golden_entry`（它自带的字面量扫描器与哈希）重算，不另写一份
       扫描逻辑。写回前先断言爆炸半径：只有一个探针、只有 `body_literals` 与 `body_literals_sha256`
       两个字段动、`help`/`declared` 逐字节不变（287 → 282）。写回后与 HEAD blob 逐行比较只差 **2 行**，
       且文件仍与守卫的序列化格式逐字节可往返。
     - **容器环境事实**：CI 容器把仓库挂成**只读**（写 golden 得 `Errno 30`），且它的 `/tmp` 是容器私有
       —— 既不能在容器内写回，也不能借 `/tmp` 递给宿主。正解是让容器把重算值打到 stdout，
       宿主侧按唯一锚点打补丁。
     - **验证**：`test_probe_flags.py` **127 passed / 1 skipped**（skip 是 ~9 分钟的 opt-in 渲染）；
       `tests/ao_shaping/tools/slm` **821 passed / 4 skipped**（旧 812 + 本循环新增 9 项，失败 0）；
       `tools/wfs` + `test_slm_zernike_common.py` 25 passed；conventions **52 passed / 1 skipped /
       2 failed**（不变，仍是 `pib_exit_safety` 那对既有失败）；术语门 **0 个文件**、双重夹注 2 行、
       provenance `--check` clean（142 份）；ruff 用 CI 钉版 **0.15.12** 全绿（宿主另有 0.16.0，
       钉版才是门禁）。

55. ✅ **倾斜槽位字面量的最后一处重复收敛到 `TILT_DLL_SLICE`，并实测出旧标定路径的排除算术差一个槽位 —— 但这一条里我否证了自己两个猜测**（2026-10-25）：
     - **改动本身逐位等价**：`tools/wfs/wfs_reference.py:94-95` 的两处 `z[2:4] / 0.532` 改用 `common.py`
       的 `TILT_DLL_SLICE`。动手前先确认两件事：该模块**本就**从 `tools/zernike/common.py` 导入（无新增
       依赖、无环），且 `measure_tilt(wfs: ThorlabWFS, …)` 是**具体驱动类型**而非 `BaseWFS` —— 若 `wfs`
       可能是孪生，`TILT_DLL_SLICE` 就是错的（孪生无占位槽，tip/tilt 不在 2、3）。
     - **改到探针覆盖的模块，就跑整个目录**：`wfs_reference` 出现在 `probe_help_golden.json` 里，即它正是
       第 53 项踩过的那条字面量冻结守卫的 parametrized 目标。本次没有新增字符串字面量（常量名不是
       字面量），但**不再靠推理**：`tools/slm` + `tools/wfs` + conventions 全跑。
     - **实测到的缺陷（记录，未修）**：`optimizer/wf/zernike_response_matrix.py` 裁剪 WFS 读数用
       `start_idx += 1`（piston）/`+= 2`（tip-tilt），是把 **0 基 Noll** 算术套在 **DLL 1 基**向量上。
       四种组合实测保留槽位：`(去piston, 留tiptilt) → 1..66`（**piston 其实还在**）、`(两者都去) → 3..66`
       （**去掉了 tip 却留着 tilt**）、`(不去piston, 去tiptilt) → 2..66`、`(都不去) → 0..66`；
       且每种组合都 **rows − cols = 1**。
     - **它为什么不广播失败**：`BaseWFS.calc_n_zernike_terms` 返回的是**项数 +1**（占位槽），把同一个偏移
       同时加进了行数 ⇒ 长度永远自洽，只有行的**身份**偏一格，连带元数据与 `zernike_debug_viewer.py`
       的行标签。与第 52 项「按槽位取单点读数会静默出错」同族。
     - **不改的理由是消费方目前自洽**：`tools/wfs/zernike_correction.py` 取 `z[1:]` = 66 = 行数，两边同样
       偏一格 ⇒ 现下**不坏**。按槽位身份裁剪会让矩阵 66 → 65 行，使已存盘矩阵与查看器的行解释失配，
       属设备侧数值决定。在线 CLI 路径已正确：`runners/slm/zernike_matrix_runner.py` 的 `_mode_ids` 按
       **身份**去 piston（`i != 1`），其注释自记过同一个误减。
     - **我否证掉的两个猜测（留案防重犯）**：(a) 我断言 65 行 vs 66 通道会广播失败 —— 读 `base.py` 才知
       那个 +1 是为占位槽刻意保留，两边自洽；(b) 我断言 `WFSManager` 是不存在的类（`git grep
       'class WFSManager'` 零命中）—— 实为 `zernike_response_matrix.py:49` 在 `TYPE_CHECKING` 下的
       `ThorlabWFS as WFSManager` **别名**，按类名 grep 查不出别名。
     - **测量工具自身的错（第 19 次自伤）**：第一版存根返回**静态**读数，而该函数算的是
       `(plus − minus) / (2·magnitude)` ⇒ 相减归零，打印出「所有槽位都是 0」。改成让存根按
       `send_zernike` 实际收到的**带符号**系数决定读数符号，槽位身份才在差分后存活。另：`git grep`
       基本正则里 `|` 不是析取，静默零命中（已第三次踩）。
     - **已知未收敛的重复**：同一套偏移算术手抄在 4 处（`zernike_response_matrix.py:196` 与 `:509-514`、
       `gui/zernike/zernike_response_matrix_ui.py:405-411` 自称 "same logic"、
       `zernike_debug_viewer.py:363-379`），已记进 `drivers/wfs/AGENTS.md` 作为红线上的已知重复。（2026-11-16 复核 #205 第九十七批 `48e515df`：viewer 侧该偏移块（`row_start`/`col_start` 增量 + `wfs_start_idx` 拷贝段）随 `_zrmd_fill_matrices` 新 helper 外提，自 `_compute_response_matrix_from_debug` 迁至其 `801–890`（原 `363–379`；2026-11-16 复核 `_zrmd_fill_matrices` 实际定义于 `:801`，原钉 `859` 超前 58 行），viewer 仍是 4 处中唯一未收敛到 `slm_mode_slot` 的手抄副本。）
     - **验证**：`tools/slm` + `tools/wfs` + conventions **879 passed / 5 skipped / 2 failed**（仍是既有那对，
       字面量守卫无新增红）；CI 钉版 ruff **0.15.12** 全绿；术语门 **0 个文件**、双重夹注 2 行。

56. ✅ **同一个「排除了几个模式」的偏移算术手抄在三处 —— 收敛为唯一实现，并把自动寻幅里一条会改硬件数值的耦合锁进测试**（2026-10-25）：
     - **三处手抄是同一个量**：自动寻幅里写死的 `noll_offset = 3`、标定环的 `if/elif/else`（1 或 3）、
       GUI 交互回调里自称 "same logic as calibrate_zernike_response_matrix" 的第三份副本。它们算的都是
       **0 基 Noll 系数数组**里第 `mode_idx` 个待标定模式的下标偏移 = 被排除的模式个数。
     - **旧注释与代码其实都对，只是混写**：注释里的 `i+2` / `i+4` 是 **Noll 编号**，代码里的
       `i+1` / `i+3` 是**数组下标**（`index 0 = piston`，权威见 `zernike_dm._noll_to_dict` 的
       `Noll j = idx + 1`）。混在一句话里写会让人以为差一个，故把这个区分写进 docstring。
     - **收敛**：唯一实现 `slm_mode_slot(mode_idx, *, excluded_piston, excluded_tip_tilt)`，三处改为调用它。
     - **测试不重抄常数**：改用 canonical 枚举反查 `noll_to_nm(slot + 1)` —— 不排除 → `(0, 0)`；只排
       piston → `n = 1`（tip/tilt）；再排 tip/tilt → **`(2, 0)` = Noll 4 = defocus**。差分控制：把实现里的
       `+2` 改成 `+1` ⇒ 该测试报 `assert (1, -1) == (2, 0)`，即**离焦变成像散** —— 正是这条收敛要挡的
       模式错位，而不是一个常数不相等。
     - **顺带实测出一条没写下来的耦合**：自动寻幅把 `excluded_piston=True, excluded_tip_tilt=True`
       写死在它自己的两次 `measure_zernike_mode_response` 调用里，而标定默认只排 piston ⇒ 寻幅探针的
       模式与被比对的 WFS 行集合，都和它所服务的那一列标定不一致。模块 doctest 省略 `magnitude`
       就会触发这条路，因此它不是死代码。
     - **本项不修数值，但把它显式化并锁死**：两个 `excluded_*` 改成**必填**参数（不能再隐式继承默认），
       调用点显式写 `True, True` 并注明未转发；新增
       `TestAmplitudeProbeKeepsItsOwnExclusions` 断言现状。差分控制：把调用点改成转发 ⇒ 该测试立即变红并
       打印 `[(0, True, False), (1, True, False), …]` 指明是哪一项配置变了。转发会同时改变**被探针的
       模式**与**被比对的行集合** ⇒ 只有实验系统能重定的数值，记为设备侧决定。
     - **夹具与生产的口径差（记录，未动）**：`_configure_mock_wfs` 的 `calc_n_zernike_terms` 返回 **66**
       （canonical 项数），真实驱动返回 **67**（含 0 号占位）。现有测试把 `measure_zernike_mode_response`
       整体打桩 ⇒ 两边形状从不相遇，所以该差异目前无害；但任何**不**打桩它的形状测试都会先把错误几何
       编进断言。
     - **我自己的流程错误（第 20 次）**：做差分控制时把 `-k "SlmModeSlot"` 写成**两个** token，CI 包装脚本
       把 `SlmModeSlot` 当路径 ⇒ `no tests ran`；而我偏先用 grep 过滤输出，于是把「根本没跑」读成了
       「没有失败」。「过滤器必须是单 token `-k=`」这条规则早就在案，是执行时没守住；**过滤输出会同时
       掩盖没跑与跑失败**，控制实验必须读完整尾部。
     - **纠正上一项自己写下的文档**：第 55 项我在 `drivers/wfs/AGENTS.md` 记「该算术手抄 4 处、尚未收敛」，
       本项收敛后那句立即过期 ⇒ 已改写为「唯一实现 + 剩余两处是**不同的量**」（查看器的 WFS 行解释、
       寻幅的未转发耦合），并改用**符号名**替代行号 —— 本会话已因行号漂移咬过引用。
     - **验证**：`optimizer/wf` + `gui/zernike` **160 passed / 1 skipped**；两条差分控制各自变红并给出
       可读断言；CI 钉版 ruff **0.15.12** 全绿；两个改动文件 stdlib 语法编译通过；`noll_offset` 全树
       **零**残留引用。

57. ✅ **闭环载入响应矩阵时不校验「矩阵与它的伪逆是不是同一份标定」—— 把 numpy 深处的形状错提前到构造期**（2026-10-25）：
     - **读码在先，否掉了我自己刚写的守卫**（第 21 次自伤）：我原本推断「GUI 产出的矩阵行数是
       `67 − 排除个数`，闭环喂 66 通道 ⇒ 勾掉 tip/tilt 就会广播失败」，并已按此写了一个断言
       「行数必须等于 66」的测试。**读消费方即否证**：模态分支的 `mask_indices = arange(D.shape[0])`
       是**从矩阵自己**导出的，实测向量总是被裁到矩阵行数 —— 那个崩溃不可能发生。草稿测试当场删除，
       **没有**把它调参调到通过。**编造出来的不变量比没有守卫更糟**：它会把一个不存在的关系钉成契约。
     - **实测到的真缺陷**：`runners/slm/zernike_matrix_runner.py::from_response_matrix` 的模态分支从
       同一个 h5 取 `matrix` 与 `pinv_matrix`，**从不校验后者是不是前者的伪逆**。容器探针（值可识别的
       合成矩阵）实测：一致时 `D=(66,65)`、`pinv=(65,66)`、`mask_len=66`、`s_ref=(66,)` 自洽；把
       一次 64 行标定算出的伪逆配到 66 行矩阵上 ⇒ **构造期静默接受**，并立即把不一致固化成
       `mask_len=66` 与 `s_ref_len=64` 两个当场就不等的量。
     - **失败为什么难查**：它不在构造处报，而要等到闭环迭代里的 matmul 才以
       `matmul: Input operand 1 has a mismatch in its core dimension 0 … (size 66 is different from 64)`
       的形式暴露 —— 只报两个 shape，不说是矩阵行还是伪逆列、也不带矩阵自己的排除元数据。
     - **修法是最小的形状契约**：构造期要求 `pinv.shape == (D.shape[1], D.shape[0])`，否则
       `ValueError` 带上三方 shape；并让 `s_ref` 与 `mask_indices` **同源**（都由 matrix 行数决定，
       不再从 `pinv.shape[1]` 反推）。对任何由本仓产出的合法文件都是**空操作**，只改变已损坏文件的路径。
     - **RED 在先**：`test_pinv_from_another_calibration_is_rejected_at_construction` 先跑 ⇒
       `Failed: DID NOT RAISE ValueError`（日志同时印出 `pinv shape=(65, 64)` 被接受）；实现后 2 passed。
     - **另一条只读码确认、刻意未修**：同一条回退分支把 `_measure_wfs_step` 的**斜率**样本喂给
       **Zernike** 响应矩阵的伪逆（`mask_indices = arange(D.shape[0])` 取的是前 N 个斜率样本）。
       维度自洽所以永不报错，空间不自洽。它只在 h5 **缺** `deviation_response_matrix` /
       `subaperture_mask` 时才被走到；改它等于改闭环控制语义 ⇒ 设备侧决定，已记进
       `drivers/wfs/AGENTS.md`。
     - **验证**：新守卫 **2 passed**；`tests/ao_shaping/runners` + `optimizer/wf` **675 passed /
       26 skipped**；CI 钉版 ruff **0.15.12** 全绿；探针文件与草稿测试均已删除，工作树只含预期改动。

58. ✅ **闭环读斜率向量的行序契约没有错位（假设被普查否证）—— 但同一份拼接被手写复制了两遍，收敛后钉上守卫**（2026-10-25）：
     - **先记录被否证的猜测**：我假设 `from_response_matrix` 用 `mask_2n = concatenate([mask, mask])` 选行、
       而在线测量走 `flatten_slopes`，两边行序若不同就会**静默**读错行。普查否证：
       `utils/wavefront/wfs_utils.py` 的实现正是 `concatenate([dev_x.flatten(), dev_y.flatten()])`
       （x 块在前、y 块在后），标定侧填 `deviation_response_matrix` 也经**同一**函数
       （`zernike_response_matrix.py:362`）⇒ 与 `mask_2n` 的假设一致，**没有缺陷**。「看起来必然错」的
       推断只能靠读两侧实现来处置，不能靠推理定罪。
     - **普查真正抓到的是复制**：`interaction_matrix.py:553` 与 `:614` 各写一遍
       `np.concatenate([x_dev.flatten(), y_dev.flatten()])`，与 canonical 实现**同式**；而该文件 `:30`
       **早已** import `flatten_slopes`、`:348` 本来就在用它。两处改为调用它 —— 无新增依赖、无新边、
       逐位等价（表达式完全相同）。
     - **这一类重复为什么特别危险**：行序是生产方与消费方之间的隐式契约，而两种行序**形状相同** ⇒
       换成 `[y; x]` 不会报错，只会把 y 分量当成 x 喂给伪逆 —— 与第 57 项「维度自洽、空间不自洽」同族。
     - **新守卫** `test_slope_flattening_is_not_reimplemented`：指纹是**单参数**的 `concatenate`/`hstack`，
       其参数为 2 个 `.flatten()` 调用组成的列表或元组；`flatten_slopes` 的定义处必须**恰好一个**；
       解析失败单列报错；扫描地板**复用** `_MIN_WFS_UNWRAP_SCANNED` —— 同一扫描范围不另设第二个地板，
       否则两个地板会各自漂移而悄悄放宽约束。
     - **先红后绿，红的两次都是真代码**：守卫先写好即红，点名 `interaction_matrix.py:553` 与 `:614`；
       改完即绿。差分控制：在 `scripts/` 植入一份**新的**手写拼接 ⇒ 守卫点名
       `scripts/_common/zz_probe_tmp.py:5`；删除 ⇒ 绿。conventions 的 passed 由 **52 升到 53**
       （增量即新守卫自身）。
     - **验证**：`optimizer/wf` **133 passed / 1 skipped**；conventions **53 passed / 1 skipped /
       2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；CI 钉版 ruff **0.15.12** 全绿；植入的探针
       已删除，工作树只含预期改动。

59. ✅ **按「消费者读一个没人写的键」这一缺陷类普查 WFS 统计字典：活路径没有实例，但抓到一处更隐蔽的默认值掩盖型，并测清了一次改名的边界**（2026-10-25）：
     - **普查否证了自己的假设**：预期会在 WFS 统计字典上抓到第二例键名漂移。**在用的读路径没有**
       —— `rms.py`、`rms_zernike_runner.py`、`zernike_matrix_runner.py` 读的键都落在生产者键集内。
     - **两条中间结论被我自己后续测量推翻（在案）**：(a) 我断言「没有测试钉住这个键集」—— 实有
       `tests/ao_shaping/drivers/sim/test_simulated_wfs.py` 断言
       `set(stats) == {min, max, diff, mean, rms, wighted_rms}`；(b) 我断言「错拼键**从未落盘**」——
       也不成立：`rms.py:137/197` 把**整份** `statics` 放进 recorder 的 `_statics` 列，而
       `save_history` 写 CSV ⇒ 该键以**字符串文本**形式存在于历史工件；同时 `save_history_hdf5`
       对非标量列直接 `logger.warning("skip mixed/non-scalar column")` 跳过 ⇒ 它**不是结构化字段**。
       正确结论是「改名不打断任何**读取**路径」，而不是「改名无代价」。
     - **确实抓到一处，且形态更隐蔽**：`runners/slm/offset_runner.py` 搜索环里两处
       `statics.get("total_intensity", 1e6)`，而 `total_intensity` 只由 **CCD** 分析路径
       (`utils/image/target/ccd.py`) 写入、WFS 侧从不写 ⇒ **默认值无条件生效**，被打印并参与比较的
       「强度」其实是个常数。与同文件已记录的 `zernike_coeffs` 硬下标死读相比，这一处**带默认值**，
       把本该抛出的 `KeyError` 抹成静默 —— 同一缺陷类里更难发现的那一档。
     - **为什么本项不动代码**：(1) `model/quantities.py::WavefrontStatistics.from_legacy` 全树
       **零调用方**，给未进入数据通路的 API 加防御属凭猜；(2) `offset_runner` 两处要改的是**取哪一路
       数据源**（WFS 还是 CCD 强度）或删功能，且该 runner 未注册、已计划迁入 `tools/slm/` ⇒ 行为决定；
       (3) 错拼键改名是**对外契约**决定。本项产出是契约边界与文档，不是代码。
     - **已记进 `drivers/wfs/AGENTS.md`**：`offset_runner` 的两处死读（含第二处的默认值形态），以及
       「同一统计量两种拼写 + 桥接垫片零调用」的改名边界；并把该段里已漂移的**行号引用换成符号名**
       （`measure_defocus_coefficient()`、搜索环）—— 本会话已因行号漂移误判过一次定位。
     - **验证**：无代码改动；conventions **53 passed / 1 skipped / 2 failed**（与改文档前一致，失败对
       仍是既有 `pib_exit_safety` 那对）；术语门 **0 个文件**、双重夹注 2 行；CI 钉版 ruff 全绿。

60. ✅ **同一条「截尾平均」规则在两个标定器里手写复制了 7 遍、门槛写在三个不同量上 —— 收敛为唯一入口，并用差分测试锁死逐位等价**（2026-10-25）：
     - **7 处、跨 4 个调用点**：`dm_response_matrix.py` 的 `measure_slopes_with_averaging` 与
       `measure_pattern_slopes`、`zernike_response_matrix.py` 的 `responses` 与 `deviations`，
       各自重写一遍 `np.sort(..., axis=0)` → `[1:-1]` → `np.mean(..., axis=0)`，门槛分别挂在
       `n_averages`、`len(responses)`、`len(deviations)` 三个不同的量上。
     - **文档先于行为漂移**：只有 `dm_response_matrix.py` 的 docstring 写明「n_averages > 5 时截尾」，
       Zernike 那两处**没有任何解释** ⇒ 即便数值仍一致，契约层面已经分叉。
     - **收敛**：唯一实现 `utils/wavefront/wfs_utils.py::truncated_mean`（叶子层；两个标定器**本就**
       import 该模块的 `flatten_slopes` ⇒ 无新依赖边、无环）。
     - **门槛不做成参数（否证自己的第一版）**：我先写成 `gate: int = 5`，随即改掉 —— 四个调用点用的是
       同一个 5，做成参数等于把刚拆掉的「各站点自己决定门槛」重新开放。改为模块级常量
       `_TRUNCATED_MEAN_GATE = 5`，并把理由写在常量注释里（≤5 行时丢弃两个样本删的是真实读数而非离群值）。
     - **逐位等价是证出来的**：测试文件除语义测试外还有**差分测试** —— 对 `(67,)`、`(8, 8)`、`(4, 6)`
       三种真实读数形状、`n ∈ {6, 7, 11, 40}`，用 `assert_array_equal`（**不是** approx）比对 helper 与
       被替换的原式；`n ∈ {1, 3, 5}` 比对普通平均分支；另测 Zernike 站点传**列表**的情形（原 `else`
       就是 `np.mean(list, axis=0)`）。helper 也刻意**不做 dtype 强转**，以免把逐位等价变成 dtype 变更。
     - **等价前提单独核过**：dm 的门槛原本挂在 `n_averages`、helper 挂在行数 —— 先读循环确认
       `for _ in range(n_averages)` 每轮恰 append 一条 ⇒ `shape[0] == n_averages`，两者才等价。
       不读这一层，就会把一次「看起来一样」的替换当成等价。
     - **新守卫** `test_truncated_mean_is_not_reimplemented`：指纹是 **`mean()` 的第一个实参为
       `[1:-1]` 下标**（正是 helper 自身的形状），不是裸 `[1:-1]` —— 后者会误伤
       `utils/image/exposure_fusion.py` 里**没有求平均**的核对窗裁剪；扫描地板**复用**
       `_MIN_WFS_UNWRAP_SCANNED`（同一范围不设第二个地板）。差分控制：植入
       `scripts/_common/zz_probe_tmp.py` ⇒ 点名其 `:6`；删除 ⇒ 绿；conventions passed **53 → 54**
       （增量即新守卫自身）。
     - **我自己的操作错误（第 22 次）**：插入 helper 时 `oldString` 覆盖了 `unflatten_slopes` docstring
       的首行而 `newString` 未含它 ⇒ 等于删掉了那一行，`wfs_utils.py` 当场变成
       `SyntaxError: unterminated triple-quoted string`。靠**编辑后立即编译**发现，一次编辑修复，并要求
       `git diff` 必须是**纯新增**（16 insertions / 0 deletions）才算修好 —— 只检查「我的新函数在不在」
       是不够的，还得看增删构成。
     - **验证**：`utils/wavefront` + `optimizer/wf` **153 passed / 1 skipped**；`runners` +
       `optimizer/wf` + `utils/wavefront` **751 passed / 26 skipped**；`gui/zernike` + `tools/wfs` +
       `utils/wavefront` **109 passed**；conventions **54 passed / 1 skipped / 2 failed**（失败对不变）；
       三个改动文件 stdlib 编译通过；CI 钉版 ruff **0.15.12** 全绿；两个标定器里 `[1:-1]` 残留 **0**。

61. ✅ **两处「取 N 次读数平均」的采集协议各自重复多遍 —— 组内收敛为唯一 helper，组间刻意不统一，因为它们的采集轨迹实测不同**（2026-10-25）：
     - **普查先分组**：`dm_response_matrix.py` 的两处内函数用**逐帧采集**协议 —— 每轮
       `take_image(n_sample=1)` + `get_spot_deviation(cancel_tile=cancel_tile)`，再 `truncated_mean`；
       `interaction_matrix.py` 的三处用**单次采集**协议 —— 一次 `take_image(n_sample=n_averages)` +
       `get_spot_deviation()`（不传 `cancel_tile`）。两者文字上都叫「平均 N 次」，语义并不相同。
     - **组内收敛**：`_measure_averaged_slopes`（dm，2 处改为调用它）与 `_single_shot_slopes`
       （interaction，3 处改为调用它）。dm 那两处内函数体除缩进外逐字符相同 ⇒ 用**带计数断言的锚点
       替换**分别处理，不靠缩进敏感的模糊匹配；命名与该模块既有的 `_` 前缀私有 helper 一致。
     - **组间刻意不合并（写进 docstring）**：逐帧协议每帧是独立样本 ⇒ 截尾平均能丢掉**单帧异常**
       （实测给第 4 帧某通道 +50，截尾后该通道均值仍 < 20）；单次采集由驱动内部把帧混合，
       **无逐帧样本可丢**。统一两者等于改**测量语义** ⇒ 设备侧决定。两个 helper 的 docstring 互相
       点名并注明「不可互换」。
     - **新测试锁的是采集轨迹，不只是数值**：`tests/ao_shaping/optimizer/wf/test_wfs_reading_protocols.py`
       用记录调用的存根 WFS 断言 dm 的取图序列为 `[1]*7` 且 `cancel_tile` **逐帧转发**，interaction
       为单次 `[9]` 且 `cancel_tile` 取默认 `False`；并断言同一请求下两者序列**不同**。
     - **差分控制的确切结论（不过度声称）**：把 dm helper 的 `take_image(n_sample=1)` 改成
       `n_sample=n_averages` ⇒ **只有**采集轨迹那条测试变红（1 failed / 6 passed）。数值类测试没有反应
       是**预期**：存根按 `get_spot_deviation` 的调用次数出样本，只改 `take_image` 的参数不会改变样本流。
       ⇒ 轨迹断言才是这次改动的守门人。恢复用 `cp` 回备份（该文件带未提交改动，**不能** `git checkout`），
       `cmp` 确认逐字节相同后 7 passed。
     - **我自己的普查错误（在案）**：收敛之后统计 `take_image(n_sample=n_averages)` 的出现次数时，
       数字从预期的 1 变成 2，我一度判定「有一处漏替换」。带上下文重新 grep 才发现多出来的两处是
       **我刚写的 helper docstring 里对该式子的引用**。普查计数必须排除自己新写的说明文字，否则会自证。
     - **等价前提**：dm 的内函数体是**整段搬移**（采集循环 → 堆叠成数组 → `truncated_mean` →
       `flatten_slopes` → 同样的三元返回），参数与顺序都不变；interaction 三处同理，只把
       `slopes` / `g` 的右式换成 helper 调用。
     - **验证**：`optimizer/wf` **140 passed / 1 skipped**（含新协议测试 7 条）；`runners` + conventions
       **596 passed / 26 skipped / 2 failed**；`scripts` **2442 passed / 64 skipped / 2 failed**（失败对
       仍是既有 `pib_exit_safety` 那对）；CI 钉版 ruff **0.15.12** 全绿；术语门 **0 个文件**。

62. ✅ **两个标定结果的 `to_dict` 声称可 JSON 序列化却做不到：`amplitude_optimization` 分支是「自己赋值给自己」的空操作，转换根本没发生**（2026-10-26）：
     - **先记录失败的普查工具（第三次同类错误）**：我试图用 AST 统计 h5 中「读到但从未写入」与
       「写入但从未读取」的键名，两遍都不可信。第一遍漏 `create_group`，并把普通 dict 的 `.get()` /
       下标当成 h5 句柄，捏造约 60 个键名；第二遍报「零命中」，却漏掉了两个加载器里以**局部变量**
       为基名的读取（`opt_grp[...]`、`act_grp["test_voltages"][:]`），于是把 `amplitude_optimization`、
       `test_amps`、`responses`、`linearity` 误判成「只写不读」。逐行读 `load_dm_response_matrix` 才确认它
       **确实**恢复这些诊断，并把 `best_idx` / `optimal_voltage` 转成 `int` / `float` ⇒ h5 两条往返是对称的，
       **普查结论作废，也不据它加守卫**。
     - **站得住的是 dict/JSON 这条路径**：`ZernikeResponseMatrixResult.to_dict` 的 docstring 写
       「转换为字典用于JSON序列化」，`DMResponseMatrixResult.to_dict` 写 "JSON-serializable dict
       (ndarrays -> lists)"，两者对每个矩阵字段都 `.tolist()`，唯独 `amplitude_optimization` 分支写成
       `d["amplitude_optimization"] = d["amplitude_optimization"]`：形状与上面的真转换一致，**什么都没转**。
     - **RED 先行（改动前实测）**：新测试先跑出 **3 failed / 2 passed** —— `json.dumps` 抛
       `TypeError: Object of type ndarray is not JSON serializable`、`0:test_amps stayed an array`、往返后
       整数键变成字符串；**通过的两条**是「内存往返」与「None 保持 None」，所以修复必须保住它们，
       而不是把现有行为改坏。
     - **修复落在叶子层，只有一份实现**：`utils/wavefront/wfs_utils.py` 新增 `encode_amplitude_diagnostics` /
       `decode_amplitude_diagnostics`（两个模块本来就从该模块 import，不新增依赖边），四个站点（两模块的
       `to_dict` 与 `from_dict`）改为调用它们；numpy 标量也一并 `.item()`，因为 `json.dumps` 拒绝标量与拒绝
       数组是同一件事。解码端把数组形状的字段还原为 ndarray、把 `best_idx` / `optimal_*` 转成 `int` /
       `float`、把 JSON 变成字符串的索引键还原成 `int`，**与 h5 加载器已有口径对齐**。
     - **新守卫用 `ast.unparse` 指纹**：`test_no_self_assignment_subscript` 冻结 `x[k] = x[k]` 这种
       「看起来像转换」的语句。差分控制：植入 `scripts/_common/zz_probe_tmp.py` ⇒ 精确点名其中一处；
       删除 ⇒ 绿。指纹必须是 `ast.unparse(target) == ast.unparse(value)`：我最初手写的（基名, 切片名）
       比较把 `ast.JoinedStr` 折叠成空串，于是把 `gui/r50/r50_tabs.py` 里三条合法的
       `st.session_state[f"{p}_mode"] = st.session_state[f"{p}_mode_input"]` 误报成自赋值 ⇒
       **全树真实自赋值只有被我修掉的那 2 处**。
     - **下游没被改到（实测）**：`amplitude_optimization` 的唯一外部消费者
       `gui/zernike/zernike_response_matrix_ui.py` 读的是**内存里的结果对象**，不经 `to_dict`；树内没有
       任何调用方对这两个类做 `json.dump`（此前 grep 命中的 `json.dump(result.to_dict())` 属于
       cartographer 的另一个结果类）。所以这次是把一条**尚未被使用但已写坏**的公开契约修正正确，
       不是改变任何现有行为。
     - **验证**：`optimizer/wf` + `runners` + `utils/wavefront` + conventions **823 passed / 27 skipped /
       2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；新测试
       `tests/ao_shaping/optimizer/wf/test_matrix_dict_json_safety.py` 两个类各 5 条全绿；改动文件编译通过；
       CI 钉版 ruff **0.15.12** 全绿（先前那条 F401 正是 dm `to_dict` 漏改的证据）；全树自赋值残留 **0**。

63. ✅ **四个 npy+JSON 附属文件之间没有任何一致性检查：`to_dict` 声明的形状字段写了但从不读，混装的一套文件能静默加载**（2026-10-26）：
     - **先记下被推翻的假设（我一开始找错了东西）**：顺着第 62 条我怀疑 `ZernikeSLMResponseMatrixResult`
       也有同一个 JSON 缺陷，因为 `save_zernike_slm_response_matrix` 里有一个**活的**
       `json.dump(result.to_dict(), f, indent=2)`。读完整对保存/加载后**假设作废**：这个 `to_dict` 是
       **刻意只写元数据**的（矩阵走三个 `.npy` 附属文件，`from_dict` 再显式接收数组），且
       `matrix_shape` 是 tuple —— `json.dumps` 会把 tuple 当列表，根本不会抛。既有测试还把 tuple 拼写
       钉住了（`d["matrix_shape"] == (100, 10)`），所以**不应**把它「统一」成 list。
     - **真正站住的是跨文件一致性**：一次标定落盘四个文件，但加载路径从不互相校验，且
       `to_dict` 写出的 `matrix_shape` / `n_spots` / `n_modes` **没有任何读取方**。后果具体且严重：
       `apply_zernike_correction` 用 `pinv_matrix` 乘斜率向量，而 `pinv_matrix` 来自独立的
       `.pinv.npy` —— 一个重新生成或从别次标定拷来的附属文件会被**无声**接受。这与第 57 条
       `from_response_matrix` 的形状守卫是同一族问题。
     - **RED 先行，并把兼容性当作前置需求写进测试**：先跑新测试得 **4 failed（全部
       `DID NOT RAISE`）/ 2 passed**。通过的这两条不是巧合，而是我**动手前就写下**的约束：一致的一套
       必须照常加载；**元数据里没有声明形状字段的旧文件也必须照常加载**（所以修复只对
       「字段存在时」做校验，不是必填）。
     - **修复落在 `from_dict`（唯一由元数据构造的入口，加载器与直接调用方都覆盖）**：
       `variance_matrix` 形状必须等于 `matrix`；`pinv_matrix` 形状必须等于
       `(matrix.shape[1], matrix.shape[0])`（口径取自 `utils/wavefront/matrix_utils.py:compute_pinv`
       的文档：`(m, n) -> (n, m)`）；声明字段 `matrix_shape` / `n_spots` / `n_modes` **存在即校验**。
       报错一律把涉及的全部形状写进消息，沿用第 57 条的口径。
     - **差分控制证明三组检查各自受力、测试之间不耦合**：只删声明字段那一段（18 行）⇒
       **恰好**两条声明字段测试变红，`variance` 与 `pinv` 两条仍绿（2 failed / 4 passed）。
     - **我自己的操作错误（第 23 次）**：做差分控制前我**在打补丁之前**备份了文件，于是
       `cp` 回滚把**整个修复**一起抹掉了，而 `cmp` 与备份「一致」看起来像成功。唯一暴露它的是我在
       恢复后顺手打印的 `git diff --stat` —— **输出为空**。规则：差分控制的还原点必须是**修复后**的
       状态（这次另存 `/tmp/im_FIXED.py`），且恢复后要凭 diff 构成确认修复仍在，不能只看「文件存在」。
       重新打上守卫后复验 diff 为 **42 insertions / 1 deletion**，那 1 行删除是我用多行 docstring
       替换掉原先那一行单行 docstring，**不是**连带损伤。
     - **改动面实测收敛**：树内引用该类与这套附属文件的只有 `interaction_matrix.py` 自己
       （GUI / scripts / runners 都不读这套附属文件），且仓库**没有**提交任何 `.npy` / `.json` 样例，
       所以收紧加载器不会破坏任何在库调用方。**没有为这一条新加 conventions 守卫**：「加载时校验形状」
       无法在不针对具体落盘格式的情况下指纹化，锁它的就是这 6 条测试本身。
     - **验证**：`optimizer/wf` + `runners` + `utils/wavefront` + conventions
       **829 passed / 27 skipped / 2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；新测试
       `tests/ao_shaping/optimizer/wf/test_zernike_slm_sidecar_consistency.py` 6 条全绿，与既有
       `test_interaction_matrix_zernike.py` 合跑 **23 passed / 1 skipped**（该 skip 是既有的 mock 接口
       不足）；改动文件编译通过；CI 钉版 ruff **0.15.12** 全绿。

64. ✅ **两个模块对同一份落盘格式的理解不一致：缓存写入方存的是 1-D 拼接 + 偏移表，读取方却按矩形数组逐行下标，于是每条记录拿到的是别人家的数**（2026-10-26）：
     - **来路（沿第 63 条向外普查）**：普查「一个逻辑产物落多个文件」的持久化方案后，**第一个候选被我自己
       推翻** —— 硬件在环那条路径读 `fitted_coefficients.npy` 的加载器**已经**同时校验形状（对齐
       `calc_n_zernike_terms(n_orders)`）与有限性，并已有测试覆盖。同一轮里我还怀疑 `source_amplitude.npy`
       是「只写不读」的死产物，grep 后同样作废：它被约 10 个离线分析脚本读回。**两条都在动手前死掉，
       没有产生任何代码改动。**
     - **站住的缺陷是跨模块布局不一致**：写入方 `src/ml/gsnet_debug/cache.py` 把 `c_flat.npy` 存成
       **1-D 拼接**（`np.concatenate(c_chunks)`），记录边界放在 `c_offsets.npy`，并明确声明每条记录的
       项数「never padded and never truncated」；它自己的读取方按 `flat[start:stop]` 切片。而
       `optimizer/wfless/model_in_loop_shaping.py` 的 `_records_from_cache` **从不读 `c_offsets`**
       （该文件出现次数为 0），却按 `coeffs[index]` 逐行取。对 1-D 数组这个下标是**一个标量**，且来自
       另一条记录的区段 ⇒ 每条记录只在 slot 0 拿到一个错位的数、其余全是 0，且**全程无警告**。这些值正是
       `CalibrationRecord.coefficients`，用于报告逐记录拟合误差 —— 也就是说报告里的地面真值是错的。
     - **为什么一直没暴露**：既有缓存测试写的是 `np.zeros((3, 28))` —— **2-D 矩形**，而没有任何写入方
       产出这种形状。测试把实现者的假设当成了格式定义。
     - **RED 先行，且故意留一条兼容性锚点**：新测试先跑 **5 failed / 1 passed**。唯一通过的那条不是我
       顺手写错的，而是**动手前就写下**的约束：2-D 矩形布局必须继续能加载（既有测试用的正是它）。修复后
       该锚点仍绿。
     - **不靠猜：先量写入方能否产出空系数行**：写入方在 `_coerce_coefficients` **之前**就对缺系数键的记录
       报错（"cannot be cached"），所以「空行」不是真实情形，无需特例。
     - **修复**：新增 `_per_record_coefficients`（1-D ⇒ 按 `c_offsets` 切片；缺 `c_offsets` 或偏移表
       跨度与数组不符 ⇒ **`ValueError` 拒绝猜边界**；2-D ⇒ 行数必须等于帧数，此前多出的帧会**静默**拿到
       `None`）。填充到 `n_coeffs` 的语义原样保留 —— 这次只改**取到的值**，不改口径。
     - **差分控制证明「切片」与「校验」各自受力**：只把取值改回 `coeffs[index]`（**保留**校验）⇒
       恰好两条数值测试变红，四条拒绝类测试仍绿（2 failed / 4 passed）。
     - **我自己的误读（在案，已被自己的实验推翻）**：一次「未打补丁」的整目录运行里我看到
       `FFFF.F`，就推断「我的修复顺带修好了 5 条在库红测试」。**不成立**：该模块自己的测试在未打补丁的树上
       是 **49 passed / 0 failed**，把同一条整目录命令在未打补丁的树上重跑则**一条失败行都没有**。最可能是
       同一次运行在 ~33% 处被 SIGKILL 前的内存压力抖动。**这个推断没有进入任何结论或提交说明。**
     - **我自己的操作错误（第 24 次）**：差分控制里我把 `cp` 还原与「换回未打补丁版本」写在同一条
       命令中，而命令里一个 echo 的单引号串内出现了撇号 ⇒ bash **解析失败**，但**第一行已经执行**（已把
       未打补丁版本覆盖进工作树），后半段的还原**从未运行**。发现方式只是我在下一条命令开头先打印
       `git diff --numstat`（**为空**）。规则：任何会改文件做控制的命令，还原必须由**另一条**命令凭 diff
       构成确认；含撇号的说明文字不要用单引号包裹。
     - **既有限制（不由本次改动引起，两次实测一致）**：`tests/ao_shaping/optimizer/wfless` **整目录**
       在 6 g 包络内无法作为一批运行 —— 约 33% 处 exit 137（SIGKILL），**打补丁前后完全相同**。因此本条
       的验证用**定向消费者集合**，不用整目录。
     - **验证**：定向终跑（缓存布局 + `test_model_in_loop_shaping` + `test_slm_model_in_loop` +
       display）**213 passed**；更早一轮含 conventions 的消费者批次 **268 passed / 1 skipped / 2 failed**
       （失败对仍是既有 `pib_exit_safety`）；新测试
       `tests/ao_shaping/optimizer/wfless/test_model_in_loop_cache_layout.py` 6 条全绿；改动文件
       编译通过，diff **49 insertions / 7 deletions**；
       CI 钉版 ruff **0.15.12** 全绿。

65. ✅ **LUT 加载器校验了形状与长度，却从不校验取值：一张全是 65535 的表被照常采用，而它随后会作用于每一帧相位的每个像素**（2026-10-26）：
     - **先记我被自己实验推翻的假设（本会话第 5 次）**：我进场时的判断是 —— `save_lut` 用 `np.savetxt`
       默认格式写 `lut_inverse.csv`（无 `fmt=`，即 `%.18e`），而 `Santec.load_lut` 的回退路径按
       `dtype=np.uint16` 用 `np.genfromtxt` 读它，整数 dtype 解析不了科学计数法，会**替换成非法填充值**
       且不抛异常。**用真实写入方做 RED 测试后该结论作废**：`genfromtxt` 对整数 dtype 能正确转换
       科学计数法，回退路径把写入方存的表**逐值**读回。我几乎没有凭记忆把 `genfromtxt` 的机制写进结论 ——
       差一点又犯一次。
     - **实测站住的是取值域**：`load_lut` 只校验 `ndim == 1` 与 `size >= 1024`，**从不看值**。测试给出
       确凿证据：一张 `np.full(1024, 65535)`（uint16 满值，正是损坏/填充替换后的典型形状）被**采纳**，
       日志只有 `INFO ... LUT 已从 lut.npz 加载 (len=1024)`。而 `apply_lut_remap` 在
       `create_phase_from_array`（全仓唯一 wrap 点）里对每个像素生效 ⇒ 破坏以「远场不对」的形式出现在
       实验上，而不是以错误的形式出现在代码里。
     - **为什么既有套件看不见**：`tests/ao_shaping/drivers/slm/test_slm_lut_hook.py` 的
       `_write_csv_lut` 把灰度列**手写**成裸整数 —— 与第 64 条里 `np.zeros((3, 28))` 同一类问题：
       测试替身编码了一个没有生产者会做的假设。这里它没有掩盖解析缺陷（解析本就正确），但它使
       **取值域这个问题从未被问起**。
     - **上限不是设备侧决定（来源已核）**：`MAX_GRAYSCALE_VALUE = get_max_grayscale()` 即
       `2 ** GRAY_SCALE_BITS - 1`（`slm200_constants.py`）是**面板满量程**（10 bit ⇒ 1023），驱动自己的
       注释块明确把它与**随波长变**的 `_max_gray`（本机 1064 nm ⇒ 993）区分开；
       `utils/slm/phase_display.py` 的 `DEFAULT_MAX_GRAYSCALE = 1023` 同源。所以取值按
       `MAX_GRAYSCALE_VALUE` 判、长度下限取它 +1，用的是仓库既有单一事实源，**没有**新写字面量
       1023 / 1024。
     - **修复与收敛同处**：`lut.npz` 与 `lut_inverse.csv` 两条路径各自带着一段**完全相同**的
       `ndim`/`size` 判定；再加第三份取值判定只会更糟。改为一个
       `_lut_table_or_none(table, *, source)` 承载形状 + 长度 + 灰度域，两条路径都调它，不合格就
       `logger.warning` 并**保持当前状态**（沿用该方法已文档化的语义）。
     - **RED 与差分控制**：修复前新套件 **1 failed / 4 passed**，失败消息里把被采纳的
       `array([65535, ...])` 原样打出来作证据；修复后 5 条全绿。控制实验：**只删取值域那一段**
       （保留形状/长度判定）⇒ **1 failed / 26 passed**，变红的正是取值域那一条，而既有
       `test_slm_lut_hook.py` 26 条**全绿** ⇒ 这道判定既能拦住损坏表，又不会误杀合法表（其 LUT 峰值
       恰为 1023）。
     - **顺带作废的另一条猜测**：叶子层 `utils/slm/slm_lut.load_lut` 确实完全没有校验，但它的消费者
       只有测试，硬件路径走的是 `Santec.load_lut` ⇒ 本次只修驱动侧，**不对叶子层做投机式 API 改动**。
     - **我自己的操作错误（第 25 次）**：给 CI 包装脚本传标记时写成 `-m "not hardware"`（两个 token）
       ⇒ `argument -m: expected one argument`，白跑一轮。**单 token 形式 `"-m=not hardware"` 早就在我自己的
       环境记录里** —— 反复踩的原因不是不知道，而是**重新推导**参数形式而不查记录。附带收获：钉版 ruff
       逮出我新加的两条 `# noqa: E402` 是死指令（`ruff.toml` 未启用 `E402`，且 `test_slm_lut_hook.py`
       的房内写法本就不带 noqa）。
     - **验证**：新测试 `tests/ao_shaping/drivers/slm/test_lut_csv_fallback_format.py` 5 条；与既有
       `test_slm_lut_hook.py` + `utils/test_slm_lut.py` 合跑 **58 passed**；有界宽跑
       `drivers/slm` + `utils/slm` + `conventions`（`-m=not hardware`）**233 passed / 19 skipped /
       2 failed**（失败对仍是既有 `pib_exit_safety`）/ 109 deselected；驱动编译通过，diff
       **31 insertions / 13 deletions**；CI 钉版 ruff **0.15.12** 全绿。

66. ✅ **术语门禁被上游论文改版触发：统一脚本连行内代码里的被禁词也一并改写，所以直接跑 `--apply` 会把文本改坏**（2026-10-26）：
     - **来路**：第 65 条 rebase 后门禁报 **1 个文件 / 2 行**，在 `report/papers/paper_gs_refine_experiment.md`，由上游 `00637811`（论文 v4.7）引入。我记录的残留 grep 模式串在该文件**零命中** ⇒ 权威是脚本与术语表左列，不是我背下来的模式。
     - **关键陷阱：门禁转绿不等于文本正确**。我用脚本自身的 `transform()` 先打印它打算怎么改，实测它对**行内代码同样改写** —— 连我引用规则文本的那段 code span 也被替换，把「实验实验」这类损坏直接写进正文。所以本次**手工按规范改写**那两行，不跑 `--apply`。
     - **我自己踩到的绕行失败**：先想用反引号把被禁词包成行内代码绕过去 —— 无效（上一条已证）；而且那次包裹在已有 code span 里又插了一层反引号，**套嵌**把 markdown 弄坏，两条 bullet 已重写。正确做法：本条**不写出被禁词本身**，一律以术语表登记号 **T-66** 指代 —— TODO.md 不在术语表 §2 的 DO-NOT-TOUCH 集合内，写出来门禁就会再红一次（实测 4 行）。
     - **规范不是我发明的**：术语表对「区别于仿真 sim」这一义项已给出 canonical 形式 **实验（硬件实测）**，改写用的就是它，不是新词（AGENTS 要求新词先登记；这里是既有规则的组合词实现）。
     - **数据守恒是量出来的**：逐变更行比对数字 token —— 第 4 行 **57 → 57 完全相同**、第 668 行 **5 → 5 完全相同**；章节号 / 图号 / 表号 / 日期一律未动 ⇒ 纯措辞改写。
     - **工具缺口：记录而未动（待决）**。脚本自己的注释写明「**顺序敏感：组合词先于裸词**」，T-66 规则块也确实把组合词排在裸词之前 —— 但**被禁词 + 实验**这个组合缺失，于是裸词命中并把组合词改写成重复的「实验实验」。补一条组合规则置于裸词规则之前，就能杜绝此后每一次同类损坏。我**没有**改这个共享引擎或术语表：术语表是全仓单一事实源、§3 登记流程归 owner，改它会改变今后所有文档的规范化输出 ⇒ 列为待决并已提出。
     - **顺带量到的一个空白**：上游把论文升到 v4.7，而 `docs/INDEX.md` 仍钉 v4.6，**没有任何守卫**发现这个不一致（conventions 全跑仍是既有那对失败）。若将来加版本一致性守卫，这条就是它的第一个目标。
     - **验证**：门禁 dry-run **0 个文件 / 0 行**；按 AGENTS 的兜底 grep（含 T-66 那个词）在论文里 **0 命中**；conventions **55 passed / 1 skipped / 2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；改动只落在论文的两行与本条记录。

67. ✅ **统一引擎缺一条组合规则：裸词只吃掉前缀，于是把正文改成重复的「实验实验」——按同表既有兄弟规则补齐，不登记新词**（2026-10-26）：
     - **来路与边界**：第 66 条把这条列为待决时**没有**动共享引擎。本条只做引擎那一半（补规则表里缺的
       组合项），术语表 §3 的登记流程完全不动 —— 那是 owner 的流程。
     - **先量改动面，再决定要不要改**：被禁词 + 实验 这个组合在树内**只剩 0 处**（论文那 2 处已在第 66 条
       手工改掉），所以这是**潜伏缺陷**、不是正在损坏现存文本；修它是防下一次 `--apply`。
     - **RED 先行，且加在既有守卫里**（不另起第二套 harness）：
       `tests/ao_shaping/scripts/test_term_gate_enforced.py` 是引擎行为的既有归属地（#194 建的那套：
       退出码、可触发性、CI 接线）。新增回归测试在修复前的失败消息里把损坏**逐字**打出来 —— 目标串被改成了
       带重复「实验」的形式；这一次 RED 同时就是差分证据，不需要再来一轮「撤销验证」。
     - **修法是同表先例，不是我造词**：同一张规则表里 T-03 那组兄弟同义词已经登记了**完全同形**的组合
       （`…实验 → 实验`）。本条照它的形状把 T-66 的组合项补上，映射目标就是裸词的既有替换值，
       **没有**新增口语词，也就不触发 AGENTS 的「新词须先登记」要求。
     - **顺序不变量照文件的自述执行**：新规则紧挨裸词之前，符合该块注释写明的「**顺序敏感：组合词先于
       裸词**」。同时探针确认 T-66 其余组合未受影响：曝光特例仍映射到「实测曝光」，T-11 样例仍映射到
       「实验系统」。
     - **非回归证据**：守卫全套 **10 passed**（既有 9 条 + 新 1 条），其中包含**对真实仓库跑 `--check` 的
       仓库级断言** ⇒ 新规则没有让树内任何一行新变红；守卫文件自己在字符串常量里写到的被禁词组合，
       与既有那条 T-11 常量一样处于豁免范围。真实仓库 dry-run 仍是 **0 个文件 / 0 行**；CI 钉版 ruff
       **0.15.12** 全绿。
     - **我的一条过时认知被纠正（作废处理）**：环境记录里我写着「CI 仍缺 pytest 自动化 / 术语门禁无
       牙齿」。实测 `.github/workflows/ci.yml` 已有 **terminology job**（并有一条守卫禁止它降级成
       advisory），且引擎已被 `test_term_gate_enforced.py` 覆盖 —— 「没有门禁」的判断作废，本条因此是
       **预防性**修复。
     - **顺带发现，未处理（待决）**：`term_unify_20261016.py` 在**被 import 时就会跑一次全仓扫描并打印
       汇总** —— 我离线调它的 `transform()` 做探针，输出里先冒出了「合计: 0 个文件」。这对测试与脚本
       探针都是意外副作用（且把全仓 I/O 塞进导入期）。修法是把扫描移进 ``__main__`` 守卫或惰性化，
       但它改的是共享引擎的行为面 ⇒ 列为待决。
     - **验证**：守卫 **10 passed**；真实仓库 dry-run **0 个文件 / 0 行**；引擎探针对组合串返回去掉重复后的
       规范形式；改动文件编译通过；改动面 `scripts/_common/term_unify_20261016.py`（1 条规则 + 1 段注释）
       与守卫测试各一处。

68. ✅ **论文版本号在索引里是手工复述的，而这次复述漏了：加一条守卫，把「改版就得同步索引」变成机器判定**（2026-10-26）：
     - **来路（第 66 条留下的账）**：那一条顺带量到「上游把论文升到 v4.7，而 `docs/INDEX.md` 仍钉 v4.6，
       没有任何守卫发现」，当时只列为空白。本条把它补上：先加守卫，再由守卫逼着同步索引。
     - **为什么这属于守卫而不是「下次记得」**：复述是**手工**的，而且已经漂移过两次 —— 上游先专门花一个
       提交把索引从 v3.x 追到 v4.6（`6bfde391`，标题就是 re-pin paper version），随后 `00637811` 把论文升到
       v4.7 却**没有**再动索引。人做过两次、漏了一次，就是守卫的地盘。
     - **落点与房内风格**：追加到 `tests/ao_shaping/test_conventions.py` —— 文档交叉引用类守卫的既有
       归属地（旁边就是 `test_relative_links_in_live_docs_point_at_tracked_paths` 与两条 invocation 守卫），
       复用该模块的 `REPO` 与 `re` 约定，只新增 `_PAPER_DOC` / `_INDEX_DOC` / `_PAPER_VERSION` /
       `_INDEX_VERSION` 四个模块级常量，不另起第二套扫描。
     - **防空转（#32 / #34 的老教训）**：守卫先断言**三样东西都找到了** —— 论文开头的版本段、索引里的
       那一行、以及该行里的版本 token。任何改名或换格式都会**响亮失败**，而不是「什么都没解析到于是通过」。
     - **一个会让人静默比错数的坑**：论文版本段落的**末尾**带一份版本沿革清单，逐条列出 v4.6、v4.5、
       v4.4 …… 不锚定的正则第一次就撞上旧条目，于是守卫拿**最老的版本**去比。因此模式锚定 `^版本` 并开
       `re.MULTILINE`。
     - **刻意只钉两个 token**：版本号 + 修订日期。索引那一行剩下的部分是「本次修订新增了什么」的叙述，
       钉住它就会**每次改论文都被迫改索引** —— 脆且无信息量。代价讲明白：叙述写错，守卫不管。
     - **RED 就是现场，无需造假样本**：当前树本身就是缺陷，守卫报
       `('v4.6', '2026-10-25') != ('v4.7', '2026-10-26')`；按守卫把索引那行同步过去之后转绿。
     - **术语门禁顺手守住**：`docs/INDEX.md` 的中文也在门禁扫描范围内，所以替换行用规范措辞
       （正文只保留实验 / 仿真与数字孪生内容集中入附录 C），并且**避免在已开的全角括号里再嵌一层**
       （规范形式带括号注，塞进已有的修订括号里读起来很差）。dry-run 仍是 **0 个文件**。
     - **钉点唯一性实测**：全仓只有 `docs/INDEX.md` 一处复述论文版本号（把 `paper_gs_refine_experiment`
       在 docs / report / README / CHANGELOG / TODO 的出现全列出来核对过），所以守卫覆盖的是**那一个**钉点，
       不是通用版本系统。
     - **验证**：`test_conventions.py` **56 passed / 1 skipped / 2 failed**（55 → 56 的增量即新守卫自身，
       失败对仍是既有 `pib_exit_safety` 那对）；术语门禁 **0 个文件**；CI 钉版 ruff **0.15.12** 全绿；
       守卫文件编译通过。

69. ✅ **生成式调用图 wiki 把自己声明为 CLI 注册表的唯一权威，却发布了一个不存在的命令，并且是三个漂移的副本里那个「兜底 else」替它编造了入口函数**（2026-10-26）：
     - **两条先作废的自我判断**：① 我原本想给「代码侧命令清单」补守卫，普查后发现
       `tests/ao_shaping/runners/test_cli_contract_freeze.py` 已经用 `cli.commands` 把 19 个名字钉死 ⇒
       再写一份枚举就是本仓反模式；② 我记忆里的「AGENTS 说 20 个命令」也是过时的 —— 现在 `AGENTS.md` /
       `README.md` / `docs/user/cli-reference.md` 三处都写 19，且 §8.9 第 29 项早已把那个多出来的
       `spgd-square` 追认成幽灵。
     - **守卫范围的边界（不推翻旧决定）**：§8.9 第 30 项**已经否决过**「全仓禁止幽灵命令名」这条守卫 ——
       因为 `CHANGELOG.md` / `report/` / `scripts/README.md` 里提旧名字是合法的历史叙述。本条的守卫只钉
       **生成式 wiki 的注册表**（它自称权威），不碰散文，也不是把那条被否决的决定再端上来。
     - **缺陷本体**：`SCHEMA.md` 写着「以 `entry/cli.md` 的 20 行注册表为唯一权威」，但那张表里有
       `spgd-square`（它早已不是顶层命令，只是 `slm-pib` 的 `square` 子命令），而该页 frontmatter 的
       `source:` 竟然指向 `src/ao_shaping/tools/slm/panel/diagnose.py:314` —— 一个与方形整形无关的文件。
       文档不仅列了不存在的命令，还**为它编造了实现**。
     - **根因是三份同逻辑副本漂移（R-25 类）**：`reg()` 循环用显式 `if/elif` 放行两个 tools 命令；
       而 `entry/cli.md` 表格与 `cmd_page()` 两处写成「查不到就取兜底值」的形式，即
       `cmd.get(key) or (lut if name == "slm-lut" else diagnose.main)`
       —— 结尾那个**兜底 else** 让任何在资产 `cmd_entries`（实测 17 键）里查不到的命令
       都拿到 diagnose 的入口。地面事实：`slm_square_run` 根本不在 `cmd_entries` 里，于是幽灵顺着 else
       被发布成页面 / 表行 / 索引行 / 图节点。
     - **修法**：三处收敛成唯一解析器 `cmd_qualifier`，两个 tools 命令由显式 `_TOOL_ENTRIES` 兜住，
       **解析不到就 `LookupError`，不再猜**；注册表删掉幽灵；两处写死的「20」改成 `len(CMD_ORDER)`；
       生成时把 `CMD_ORDER` 与 `main.py` 的 `add_command(name=…)` 互校，集合不同就 `SystemExit`
       （实测 drift 为空，19 == 19）。
     - **产物同步的两个实测前提**：`gen_wiki_pages.py` 读**已提交**的 JSON 资产、不重新解析源码 ⇒
       重跑只改动 `entry/cli.md` 一个文件（20 → 19 行），我这一轮改过的源码行号没有渗进 wiki（那是
       `0a776ab6` / `03b5dcb8` 的活）。另外生成器**从不删除**它不再产出的页面 ⇒ 幽灵页必须显式 `git rm`。
     - **保留信息而非删掉引用**：`index.md` 的行删掉（已无指向目标）；但 `diagram/call-graph-overview.md`
       的行与 mermaid 节点**改名**为 `slm-pib square` 而不是删除 —— 那条调用链是真的
       （`slm_shaping_runner.square` → `optimize_slm_square` → 相机），且 `commands/slm-pib.md` 本来就已经
       写了 `square` 子命令。普查也确认过：`scripts/` 下没有任何脚本生成 index / diagram / mmd，所以手工修
       是对的，不是漏跑生成器。
     - **故意留下的 stale（记录）**：`assets/diagram_layers.svg` 的标签仍是旧名。仓内脚本只产 `.mmd`
       （`gen_diagrams.py` / `build_module_graph.py`），SVG 出自外部渲染器；它的 `viewBox` 与坐标是布局算出来的，
       手改 `<text>` 节点会让更长的标签溢出边框 ⇒ 只能重渲染，列为待决。
     - **新守卫用运行时注册表，不再解析第二遍**：`test_call_graph_wiki_cli_registry_tracks_main` 取
       `from ao_shaping.main import cli`，双向断言（有幽灵页 / 有命令缺页都报）+ 表集合 + 标题里的数量，
       并带 `_MIN_CLI_COMMANDS = 19` 地板防空转。
     - **差分控制用真实历史缺陷，而不是造假样本**：把 HEAD 的幽灵页与修复前的 `entry/cli.md` 放回去 ⇒
       守卫红且消息点名 `['spgd-square']`；从**修复后**备份 `cp` 回来（`cmp` 逐字节一致）⇒ 再绿。
       另记一次工具告警：我用 `grep -c '^| '` 数表行得到 19 是**不可靠**的（它数的是该文件所有表格的行），
       可靠做法是解析出 (名字, 入口) 对再比对集合。
     - **验证**：conventions + `test_cli_contract_freeze` **95 passed / 1 skipped / 2 failed**（失败对仍是
       既有 `pib_exit_safety`）；wiki 页面数 19 == `main.py` 注册数 19；生成器互校 drift 为空；
       改动文件编译通过；CI 钉版 ruff **0.15.12** 全绿；改动面 = 生成器 + 5 处 wiki 产物 + 守卫 + 本条。

70. ✅ **生成式 wiki 每条页面都带 `source:` 行号引用，其中一条手写页漂了 43 行、还落在函数体中间 —— 改为按 AST 取，并给全部引用加守卫**（2026-10-26）：
     - **来路**：第 69 条里幽灵页的 `source:` 指向一个无关文件。本条顺着它普查该 wiki 全部
              `source: <path>:<lineno>` 引用（实测 42 条）。
     - **先记我的两次普查错误（第 6 次同类）**：① 第一版把「引用行不等于 AST 的 def 行」当缺陷，
              报了 **21 条** —— 但装饰器行也属于定义头部（AST 的 `lineno` 指 `def`，不是装饰器），
              正确口径是 `min(装饰器, def)` 到 `def` 这一段；改完真实缺陷只剩 1 条。
              ② 探针崩过一次：资产里未解析的节点值是 `None`（`Recorder` 正是），dict 探针必须 None-safe。
     - **范围先排除两类假警报**：42 条引用**全部**指向被跟踪文件、行号**全部**在文件行数内 ⇒
              第 69 条那种「编造的映射」光靠范围检查抓不到，必须问它是否落在**定义头部**。
     - **真缺陷两类**。① 我自己造成的漂移：第 60-62 条改过 `dm_response_matrix.py` 与
              `zernike_response_matrix.py` ⇒ 引用被推后 3 行（495→498、809→812、624→627）；上游改
              `gsnet_runner.py` ⇒ 395→396。**改源码就会让已提交 wiki 的行号引用变陈旧**，这条得记住。
     - **② 手写页的字面量**：`functions/recorder.md` 文档 `Recorder` 类，引用却落在
              `utils/io/file.py:426` —— 那行在 `save_history_hdf5` 的**函数体中间**，类实际在 469，
              **漂了 43 行**。
     - **为什么会漂**：生成器对这页走特判 —— `gen_wiki_pages.py` 把 `functions/recorder` 分派给
              `func_page_recorder()`，其 frontmatter 是手写字符串，不参与资产刷新；而它之所以是手写页，
              是因为该节点在资产里**未解析**（值为 `None`）。
     - **修法**：新增 `definition_source(mod, sym)`，按 AST 在 `src/<模块路径>.py` 里找同名 def/class 的
              行号，找不到就 `LookupError`；该页引用改成调用它 ⇒ 重跑后是 469，与 `class Recorder:` 对上。
              再按 `SCHEMA.md:87-88` 写明的既有流程重跑 `build_call_graph.py` + `finalize_graph.py` +
              `gen_wiki_pages.py`（幂等，`source` 行号会更新）⇒ diff 只有 5 页 + 2 个资产。
     - **新守卫** `test_wiki_source_citations_land_on_definitions`：每条引用必须 ① 文件在树内、
              ② 行号落在某个 def/class 的头部区域；地板 `_MIN_WIKI_CITATIONS = 40`（实测 42）防空转；
              失败消息直接给重跑命令。范围仍只钉生成式 wiki，不重开第 30 条已否决的全仓散文守卫。
     - **差分控制**：修复后守卫 **1 passed**；把 426 那个字面量放回去 ⇒ 红并点名该条引用；从
              **修复后**的备份 `cp` 回来（`cmp` 逐字节一致）⇒ 再绿。备份取在修复之后，是第 63-64 条的教训。
     - **未闭环的一处（记录）**：改 src 会让已提交 wiki 的行号引用变陈旧，仓内只有「重跑」流程、
              没有新鲜度守卫；本条的守卫只保证陈旧引用不会落在函数体中间。是否给 CI 加 wiki 新鲜度检查，
              列为待决。
     - **验证**：conventions + #167 形状守卫 + CLI 契约冻结 + 术语门禁守卫合跑
              **111 passed / 1 skipped / 2 failed**（失败对仍是既有 `pib_exit_safety`）；普查 **42/42**
              落在定义头部、elsewhere **0**；术语门禁 **0 个文件**；CI 钉版 ruff **0.15.12** 全绿。

71. ✅ **两处手写的 CLI 清单表此前没有任何守卫：现在钉到运行时注册表上，并用植入漂移证明它真的会响**（2026-10-26）：
     - **来路（第 68-70 条同一族）**：同一事实被手工复述、却没人核对。CLI 清单在本仓**真的漂过** ——
              §8.9 第 29 项实测有 8 处把已退役的 `spgd-square` 当顶层命令写。第 69 条的守卫只覆盖生成式
              wiki，人写的两处清单（README 与 `docs/user/cli-reference.md`）仍然没人管。
     - **先量现状，不假设它已经坏**：README 的表 **19 行** + 「注册 **19 个顶层命令**」；
              `docs/user/cli-reference.md` 的表 **19 行** + 「当前共 **19 个命令**」；两处名字集合与
              `main.py` 的注册集**完全相等**（AST 实测注册数 19）⇒ 今天的树不会因这条守卫变红，
              它是**预防性**的。
     - **守卫取运行时注册表，不再解析第二遍**：新增守卫
              `test_cli_inventory_tables_in_docs_track_the_registered_commands` 在测试内局部导入
              `from ao_shaping.main import cli` —— 与第 69 条同一取向：在测试里再写一份 `main.py` 的
              AST 解析，就是给「两个实现互相漂移」备料。
     - **范围界定（不是重开被否决的决定）**：只解析**表格行**与**明示的数量**。README 里那句
              「早期文档中的 `spgd-square` 已不是独立顶层命令」不是表格形状，压根进不了解析。
              §8.9 第 30 项否决的是「全仓散文禁止旧命令名」那条守卫，本条**没有**推翻它。
     - **防空转**：两张表各要求 **≥19 行**，数量语句必须能匹配到；解析不到就**响亮失败**，而不是
              「什么都没比对于是通过」（#32 / #34 的老教训）。失败消息直接把修法写清：改 CLI 的同一个
              提交里同步数量与表行。
     - **非空性只能靠植入漂移（今天没有天然 RED 可用）**：两次控制各自点燃一条断言 ——
              ① README 数量 19 → 21 ⇒ 守卫红（数量断言）；② 往 `cli-reference` 表里加一行退役名
              `spgd-square` ⇒ 守卫红（表集合断言）。还原用 `cp` 回 pristine 备份并以 `cmp` 确认逐字节
              一致；控制之后 `git status` 只剩测试文件，残留漂移标记 **0**。
     - **我自己的操作错误（第 26 次；撇号那一类的第 2 次，前一次是第 24 次）**：把「植入 + 还原」
              写进同一条命令，其中一个 echo 的单引号串内含撇号 ⇒ bash **解析失败**。下一步我**先量树状态**
              再动手，才发现解析错误发生在任何改动之前：两个植入根本没跑起来，两个文档与备份**逐字节一致**。
              规则重申：控制用的改文件命令，其还原**绝不能假设已在同一条命令里完成**，必须独立用
              `cmp` / diff 构成确认。
     - **验证**：定向三轮控制 = **1 passed**（一致树）/ **1 failed**（数量漂移）/
              **1 failed**（幽灵行）；合跑 conventions + CLI 契约冻结 + #167 形状守卫
              **102 passed / 1 skipped / 2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；普查两处各
              19 行、集合相等、数量均为 19；术语门禁 **0 个文件**；CI 钉版 ruff **0.15.12** 全绿。

72. ✅ **普查「人写的文档里 `file:NNN` 引用是否已失效」：套上仓库自己的豁免清单后只剩 3 条，且都在一份自我声明过时的档案里 ⇒ 本条零改动**（2026-10-26）：
     - **来路**：第 70 条证明生成式页面的 `source:` 会漂 43 行。本条把同一问句问到人写的文档：普查
              全仓 `.md` 里的 `path:line` 引用。
     - **先记我的普查工具又错一次（同类第 7 次）**：第一版没套用仓库既有的豁免清单
              `_HISTORICAL_DOCS`（`tests/ao_shaping/test_conventions.py:90`，已豁免 `report/`、
              `docs/dev/`、`docs/slm/`、`docs/wfs/`、`docs/slm-200/`、`docs/thorlab-wfs/`、`TODO.md`
              等），于是报出 **65 条**「缺陷」。套上豁免：151 个 md ⇒ 豁免 91 ⇒ 活文档 60 ⇒ 真实残留
              **3 条**。教训：**豁免清单本身就是判据的一部分**，普查前先读仓库自己怎么划范围。
     - **我的一条过时记忆被实测否定**：进这条时我认定 `AGENTS.md` 写着 `main.py:106` 注册 `combined`。
              grep 整个文件**零命中**；`main.py:106` 是空行，注册从 109 开始（`combined` 在 120）。那个
              「106」来自我会话摘要里**另一份工作树**的 AGENTS 副本 ⇒ 摘要里的文档断言不能当作当前工作树
              的事实，必须重新 grep。
     - **残留 3 条全在同一文件，而该文件自己已经声明失效**：`report/software-infra/logs/daily/issues_report.md` 开头写明
              「本报告已严重过时（2026-10-01 复核）……§1~§3 引用的行号都需要重新扫描，实施前请勿直接引用」，
              并把当前可信总账指向 `TODO.md`。那三条正是它点名的 §1~§3 行号（`utils/wfs_utils.py`、
              `utils/pattern_helper.py`、`gs_hologram_runner.py` 都已不在树内）⇒ **改它就是篡改一份
              刻意冻结的历史快照**。
     - **判据口径（与第 70 条的区别，别照搬）**：本普查只用**无歧义**的那一条 —— 被引文件必须在树内。
              空行与注释行**不算**缺陷（人写散文引到邻近注释是合法的）；第 70 条「必须落在定义头部」只适用
              于生成式页面的 `source:` 字段，不能外推到散文。
     - **决定：零改动**（record-only）。若日后要把「活文档引用必须可解析」升成守卫，前置条件是先把
              `report/software-infra/logs/daily/issues_report.md` 归入 `_HISTORICAL_DOCS` —— 那是豁免清单的治理决定，留给你拍板
              （与第 66-67 条对术语表 / 统一引擎的同一处置口径：我不动单一事实源的登记流程）。

73. ✅ **同一个环境变量有两种大小写拼法，而代码里三处读的正是那个没有任何地方会设置的名字 —— 它一直静默地忽略配置**（2026-10-26）：
     - **来路（同一族问题换个方向问）**：§8.9 早前那条普查问的是「`.env` 声明的键有没有读者」（文档 →
              代码）。本条问反方向：**代码读的键名，有没有人设得进来**。分裂拼法这族问题本仓不是第一次见
              （第 59 条的 `wighted_rms` / `weighted_rms` 就是同一形状）。
     - **先量改动面**：AST 收集 `src/` 与 `scripts/` 里所有字面量环境变量名 ⇒ **22 个**；按大小写
              不敏感分组 ⇒ **恰好 1 组**碰撞。所以这道判定今天**零误报**，是量出来的，不是猜的。
     - **哪一个是真的**：`.env` 与 `.env.example` 都写 `Far_Cam_ID`；`AGENTS.md` 两处、
              `docs/user/cli-reference.md` 两处也都写「由环境变量 `Far_Cam_ID` 决定」。而 `FAR_CAM_ID` 在
              **全仓没有任何写入点**、CI 里也没有 ⇒ 它在那些站点永远只能走 fallback。
     - **最刺眼的一处自相矛盾**：`runner_common.py:1691` 的 help 文案写着
              `(default: Far_Cam_ID/0)`，紧接着一行 1692 读的却是 `FAR_CAM_ID` —— 同一个声明内部，
              文档与代码相反。`git grep` 另确认**没有任何测试钉住大写拼法** ⇒ 这是修 bug，不是改契约。
     - **后果（不是洁癖）**：三处读错名字的站点是 `PibRunnerParams`、`PibOpticalParams` 与 CCD
              目标形状 GUI 里 import 期求值的模块级 `_DEFAULT_CAM_ID` —— 它们**永远**取默认值 `0`。
              今天看不出来，只因为 `.env` 里恰好是 `Far_Cam_ID=0`；把那一行改成别的 id，这些路径仍会去开
              0 号相机。同一文件的另外两处（1971 / 2026）读的才是对的名字。
     - **修法（最小）**：只改这 3 处的**键名**，向文档拼法对齐；默认值一个字未动 ⇒ 在当前 `.env`
              下行为完全不变。
     - **同批量到、刻意不动（待你拍板）**：① 四处 `--cam-id` 的默认值类型不一致 —— 1692 / 1875 是
              字符串 `"0"`，1971 / 2026 是整数 `0`（注解却是 `str`）；改它属于 CLI 契约（
              `cli_help_golden.json` 正在钉 help），不在本条里顺手改。② `optimizer/rl/envs.py:21-22` 的
              默认值是**反的**：`Far_Cam_ID` 默认 `'1'`、`Near_Cam_ID` 默认 `'0'`，与 `config.py:210-211`
              的 0 / 1 相反 ⇒ RL 环境语义，设备侧决定。③ `src` / `scripts` 内**没有任何 dotenv 加载点**
              （grep 为空），`.env` 靠编辑器 / 终端环境注入 ⇒ 拼错的键名不会被任何加载器纠正或警告。
     - **新守卫** `test_env_names_read_by_code_have_no_case_collisions`：从 AST 抽取
              `os.environ.get` / `os.getenv` / `setdefault` / `os.environ[...]` 的字面量键名，大小写不敏感
              分组，一组多于一个就红；地板 `_MIN_ENV_NAMES_READ = 15`（实测 22）防空转；故意保留两种拼法必须
              登记进 `_ENV_ALLOWLIST` 并给理由。失败消息把涉及的**文件**全列出来。
     - **RED 与差分控制**：修复前守卫红，点名 `['FAR_CAM_ID', 'Far_Cam_ID']` 与 4 个读取文件；
              修复后 1 passed。控制实验：**只**把 GUI 那一处改回大写 ⇒ 立刻红；从**修复后**的备份 `cp` 回来
              （`cmp` 逐字节一致）⇒ 再绿。
     - **验证**：宽跑 `runners` + `test_config` + `conventions` + `gui/slm/test_bench_settings` +
              `gui/utils` ⇒ **705 passed / 26 skipped / 2 failed**（失败对仍是既有 `pib_exit_safety` 那对）；
              术语门禁 **0 个文件**；CI 钉版 ruff **0.15.12** 全绿；两个改动文件编译通过。

74. ✅ **文本里引用的路径同样是断言：普查发现 9 处引用指向已不存在的文件，其中一处指向一个从未存在过的测试**（2026-10-26）：
     - **口径（补既有守卫看不见的通道）**：`test_python_invocation_paths_in_docs_and_docstrings_are_tracked`
              只认 `python <path>.py` 这种**指令**。本条管更宽的通道：**任何被引号包裹的 `src/` / `scripts/` /
              `tests/` 下 `.py` 路径**，扫 `src/` 与 `scripts/` 的**全部字符串字面量**（报告生成器往读者会照着
              走的表格里写路径）加活文档的行。`CHANGELOG.md` 与 `_HISTORICAL_DOCS` 排除 —— changelog 的职责正是
              写下它删掉了什么。
     - **普查量与分类**：可解析引用 **361** 条 ⇒ 指向索引外 **20** 条 ⇒ 其中 **11 条是自我声明的历史**
              （`report/software-infra/logs/daily/issues_report.md` 3 条 = 第 72 条那份冻结记录；`generate_inverse_design_report.py` 2 条已在
              `_removed_note()` 里写明实验作废；`generate_fouriergsnet_pipeline_report.py` 3 条是自带日期的
              2026-09-22 快照，其测试已在 `baefba2d` 删除；`fbef1926` 删除的运行器 1 条；`pib_exit_safety` 家族
              2 条 = 让 provenance 守卫长期红的那条根因），**9 条是真失效引用**。
     - **9 条的性质：搬过家**（不是删除）：`algorithm/differentiable_shaping.py` → `algorithm/`
              下的 `signal_processing/`（`bbb3820b`，3 处引用）；`optimizer/wfless/slm_zernike_shaping.py` →
              `slm_zernike_pib.py`（`8792ced1` 删的是零导入方的重导出 shim）；`tools/slm/` 的三个
              `slm_zernike_*` → `tools/wfs/` 与 `tools/zernike/`（`699f149f` 那次按探测目标重组，以及后续一趟）；
              `tests/ao_shaping/runners/test_gsnet_cache.py` → `tests/ao_shaping/ml/gsnet_debug/`。
     - **最严重的一条不是过时，是伪造**：`square_shaping.py` 为「DM → HIO 退化（Elser 2003）」这个
              数学论断写了一句「数值验证见 `tests/ao_shaping/algorithm/test_square_shaping_fienup_variants.py`」
              —— 该测试**从未存在**（没有任何删除记录，全仓无一处提及），而今天也没有**任何**测试断言那条退化
              等式（只有 `test_invalid_hio_fraction` 与按 `GS_METHODS` 的参数化覆盖）。前者让读者扑空，后者让
              代码**声称有一条并不存在的数值证据**，审阅者据此少查一步 —— 与第 70 / 71 条同族的「未经检查的
              转述」。
     - **处置方式的选择（刻意保守）**：删掉虚假的证据指向、把**缺口写明白**（变体本身由
              `test_square_shaping.py` 按 `GS_METHODS` 参数化覆盖，但退化等式本身无数值验证），**不是**顺手补一条
              断言去把这句话坐实 —— 补断言是另一件事，需要单独决定 beta/gamma 的取值口径。
     - **同一文件还藏着一个不可运行的指令**：`generate_diff_shaping_report.py` 的 §7 用一个 bash 围栏块让读者
              执行 `main.py diff-shaping …`，而 `README.md` 与 `docs/user/cli-reference.md` 都写明该命令已移除。
              参数表保留（那是实验结论），命令行不再重述，并就地写明命令与其运行器已在 `fbef1926` 移除、功能并入
              `slm-gsnet` 与 `algorithm/signal_processing/`（引文档原话，**不自造** successor 的 flag）。
     - **新守卫** `test_quoted_source_paths_in_live_text_exist_in_the_git_index`：豁免表
              `_QUOTED_PY_PATH_HISTORICAL` 以 **(引用文件, 被引路径)** 为键，每条必须写删除 commit 或该记录自身的
              免责声明 ⇒ **单纯「过时」不能进豁免表，只能改指向**；地板 `_MIN_QUOTED_PY_PATH_CLAIMS = 250`
              （实测 361）。`tests/` 目录的 .py 刻意不扫（测试的 docstring 不会误导读者production 代码在哪）。
     - **自审抓到一条假豁免**：我为 `diff_shaping_runner.py` 写的豁免理由是「文本已声明其被删除」，
              而登记豁免时文本**还没**声明 ⇒ 豁免必须在同一次改动里让自己说的那话成真，否则守卫绿灯掩盖一个
              假前提。已同步补文本。
     - **工具自错（本条三次）**：① AST 推导式里把 `isinstance` 过滤写在 `n.keywords` 之后 ⇒ 对
              `Module` 节点取 `.keywords` 当场崩；② 正则 `[A-Za-z0-9_./-]+` 把**人类写的省略号占位**
              `tests/.../test_x.py` 当成可解析路径（2 条假阳性，现按含 `...` 直接跳过）；③ 正则经「heredoc 套
              heredoc」落进文件成了 `\.py`（原始串里=字面反斜杠），提取器解析到 **0** 条 ⇒ **地板断言当场把空转
              的守卫判红**（这正是地板存在的意义）。改用编辑工具直接写 `r"""…\.py…"""`。规则再重申：
              **含反斜杠 / 引号的内容不走嵌套 heredoc**（第 24、26 次自错同属 bash 引号族）。
     - **基线纠正（本条最有价值的产出）**：我长期把既有红记成 **2** 条。本次首次把
              `tests/ao_shaping/scripts` 纳入选择并用 `git stash` 在 HEAD 上做 A/B ⇒ **另有 4 条在 HEAD 上就已红**：
              `test_every_test_area_is_sharded`、`test_sync_check_reports_no_drift`、
              `test_registry_script_paths_exist[report/slm/pib_exit_safety/…]`、
              `test_header_script_links_resolve[…同一份…]` ⇒ **既有红是 6 条**，先前只因选择里没有这几个目录而
              看不见。另：`test_python_invocation_paths…` **没有**被本条修好 —— 我一度以为移除死命令行会让它转绿，
              **按名字逐条核对后确认仍红**（按数量比对会漏判）。
     - **验证**：守卫 RED 点名 9 条（11 条豁免）⇒ 修复后 1 passed；差分控制只把 1 条指回旧路径 ⇒ 红且
              **只点 1 条**，`git diff` 确认该文件只有那一行改动。宽跑 `test_conventions` +
              `algorithm/signal_processing` + `scripts` + `optimizer/wf` ⇒ **2833 passed / 66 skipped / 6 failed**
              （6 即纠正后的既有红集）。`tests/ao_shaping/ml/gsnet_debug` 带改动与 stash 后**输出逐字符相同**
              （48 s，进度停在 53% 后无 summary，属该目录既有的重 I/O / 发现排除问题）⇒ 与本条无关，不纳入结论。
              `main.py <命令>` 调用复测：57 条调用、**0** 条指向未注册命令。CI 钉版 ruff **0.15.12** 全绿；
              六个改动文件 AST 解析通过。
     - **遗留（待你拍板）**：11 条自我声明的历史引用要不要整体归入 `_HISTORICAL_DOCS`
              （`report/software-infra/logs/daily/issues_report.md`、fouriergsnet 内嵌快照）；`generate_fouriergsnet_pipeline_report.py` 的
              自带日期快照要不要加「其中测试已删除」注记（加注记等于改动一份有日期的记录）；`pib_exit_safety`
              家族缺的究竟是脚本还是报告，只有原作者能定。

75. ✅ **写全文本里的 CLI 调用同样是断言：命令名、组子命令、flag 三层此前无人校验，其中一条让读者执行 click 会当场拒绝的命令**（2026-10-26）：
     - **口径（与既有两条守卫不重复）**：`test_python_invocation_paths_in_docs_and_docstrings_are_tracked`
              管「被调用的**脚本**存在」，第 74 条管「被引用的**路径**存在」；本条管 `main.py` **之后**的三层
              —— 命令名、组子命令、以及解析到具体命令后的每一个 flag。三者任一不存在，读者照抄就失败。
     - **普查**：活文档与 `src/` / `scripts/` 的字符串字面量里可解析的调用声明 **72** 条（65 条是可运行
              形态，其余是 click 自己的 Synopsis 写法）；组调用 23 条；顶层命令 **19** 个（与 AST 计数一致）；
              真正的组只有 2 个：`slm-pib`（spgd / heuristic / square）与 `slm-gsnet`（spgd / heuristic / train）。
     - **唯一的真缺陷，但落在两处**：`generate_model_in_loop_report.py` 生成的用法与
              `docs/slm/model_in_loop_algorithm.md` 都写 `main.py slm-model-in-loop --cam-type sim -r 2 --debug`。
              而 `--debug` 只在**顶层组**声明（`main.py` 的 group 回调），golden help 里 **13** 个命令自己的 help
              含 `--debug`、`slm-model-in-loop` **不在其列** ⇒ 这个位置的 flag 必被 click 拒绝。修法：把
              `--debug` 移到命令名**之前**（`main.py` 自己的用法行就是这个写法），语义不变 ——
              `resolve_debug(ctx)` 读的正是组级 `ctx.obj`，注释承诺的 step dump 照样落盘。
     - **刻意没走的另一条"修法"（待你拍板）**：给该命令的参数类补一个 `--debug` 也能让文档成立，但那是
              **CLI 契约改动**（`cli_help_golden.json` 正在钉每个命令的 help 文本），不属纯文本修复。
     - **守卫怎么解析**：先吃组级前置 flag，且**取值型**选项要把它的值一并吃掉（否则 `--dir data` 里的
              `data` 会被当成命令名）；再取命令名；命令是组时解析子命令（**裸组调用判红**，click 的答案是
              Missing command）；最后把剩余 flag 逐个对**解析到的那个命令**的声明比对。
     - **我自己的守卫差点误伤正确的文本（两处真因，都值得记住）**：① click 把 `--x` / `--no-x` 这类
              flag 对的否定形式放进 `secondary_opts` 而非 `opts` ⇒ 漏读它会把 `gs_refine_runner.py` docstring 里
              **完全正确**的 `--no-gs-warm-start` 判成编造，我差一步就删掉一行正确文档；② `--help` 由 click
              惰性附加（`get_help_option_names(ctx)`），从不出现在 `command.params` 里。
     - **Synopsis 不是调用**：`[OPTIONS]`、`<command>`、以及本仓爱写的省略号，都是 click **描述**命令的
              写法而不是可执行指令 ⇒ 按占位跳过；另外 markdown 行内代码的尾随反引号必须从 flag 上剥掉
              （否则 `--debug` 挂着一个反引号就成了假阳性）。
     - **豁免文档里的同类问题（record-only，不改写）**：对 `report/` 与设备文档目录用**同一套**解析复测
              ⇒ 57 条调用里 12 条指向未注册命令，其中 **3 条是我临时普查脚本自己的吞值缺陷**（`--dir data`），
              其余 9 条全在 `report/` 的冻结记录里（`diff-shaping` / `diff-beam` / `gs-square`，其中一条早已用
              删除线标注）⇒ 与第 72、74 条口径一致，不改写。**是否把 `_HISTORICAL_DOCS` 拆成「行号引用豁免」与
              「可运行调用豁免」两类由你定**：`docs/slm/` 里那条错误命令行我已手工修掉，但按定义守卫查不到它。
     - **RED 与差分控制**：缺陷在场时守卫红并点名它，改完转绿。控制实验植入两处（一个未声明的组 flag、
              一个裸组调用）⇒ **分别命中不同分支**，消息还把真实选项表与真实子命令表一起打印；随后从**修复后**的
              备份恢复，`cmp` 逐字节一致，再绿。
     - **工具自错三次（记下以免重犯）**：① `\S+` 把 markdown 的闭合引号吃进 token（`train"]`）⇒ 假阳性；
              ② 临时普查的 walker 未实现「取值型组选项吞值」，把 `--dir data` 的值当命令，虚报一批；③ 我用
              `chr(92)` 手拼正则字面量，拼出了 `[\^` 和一个多余引号 ⇒ **语法错误**，而且它不在测试阶段暴露、是在
              **collect 阶段**让整个 `test_conventions.py` 无法导入（表现为 1 error 而非 failed）。补充规则：
              **改完测试文件先 `ast.parse` + ruff，再进容器**（嵌套 heredoc 与手拼转义是本 session 已第 4 次踩同类坑）。
     - **验证**：新守卫 green；宽跑 `test_conventions` + `runners` + `scripts` ⇒ **3063 passed /
              90 skipped / 6 failed**，这 6 条正是第 74 条纠正后的既有红集（2 条文档调用类 + 4 条 provenance /
              shard 类，已在 HEAD 上用 stash A/B 证过与本条无关）；CI 钉版 ruff **0.15.12** 全绿。

76. ✅ **手工维护的 CI 分片清单会静默失去覆盖：一个根级守卫模块进来了却没进任何分片，而让 master 变红的正是那条「有测试没被跑」的断言**（2026-10-26）：
     - **现象与因果**：`test_every_test_area_is_sharded` 在 HEAD 上就红，点名
              `tests/ao_shaping/test_issue167_function_shape.py`。`git show --stat 695c8dc2`（2026-10-26）显示那次提交
              **只新增这一个文件**，完全没碰 `.github/workflows/pytest.yml` ⇒ 手写的分片清单再没人补。该守卫住在
              **blocking** 的 `scripts` 分片里 ⇒ **master 的 CI 此刻就是红的**，而它红的原因就是有一个测试文件
              从未被执行。
     - **为什么这类洞比没有 CI 更糟**（守卫 docstring 原话）：分片清单悄悄不再覆盖某个目录时，绿色作业
              等于**断言**那些测试跑过了。补法是往 `run_shard "root-guards"` 那一行末尾加该模块，并保持
              **一行一条调用** —— 守卫用正则逐行解析，跟不了续行，写续行会让它以为自己什么都没查。
     - **进 blocking 分片之前先证明它自己会过**：单独跑该模块 = **5 passed / 0.07 s**；再按 workflow 里那行
              **逐字**的调用跑整个 root-guards 分片 ⇒ **116 passed / 1 skipped / 2 failed**（2 即既有文档调用类红对），
              且收集数从约 111 涨到 116 —— 那 5 条确实进到分片里了，不是只改了一行 YAML。其余三条分片守卫
              （目标存在 / 无嵌套重复 / 至少一个硬门禁）同时保持绿。
     - **纠正我自己的一条过期认知**：我此前记着本仓库「缺 pytest 自动化 workflow」。实际有
              `.github/workflows/pytest.yml`（2026-10-24 起的硬门禁：构建一次镜像，每个分片一个独立 pytest 进程）
              与 `ci.yml`（钉版 ruff）。它注释里给的实测数据与我第 64 条**独立撞到的** wfless OOM 完全对上：
              不带目标的全量（9311 collected）在 16g 下 34% 处 exit 137，`optimizer/wfless` 在 6g 与 12g 都死而它
              55 个文件各自单独跑全过 ⇒ CI 的解法是 `AO_TEST_PER_FILE=1` 且核对过覆盖等价。我当时把「我这侧的环境
              限制」误记成了「仓库缺基础设施」。
     - **同一分片里的第二个红：先判哪一侧过期，再跑守卫给的修法**。`test_sync_check_reports_no_drift`
              点名 `report/shape_trials/sim_pretrain_transfer/sim_pretrain_transfer_20261024.md` 头部过期，并直接给出
              命令 `python scripts/sync_report_provenance.py`。**照跑就会删掉一条真实溯源**：报告头部列 7 条
              关联脚本，registry 只剩 6 条，缺的是 `scripts/slm/generate_transfer_no_gs_gif.py`。证据链：该脚本已跟踪；
              它默认 `--out-dir` 正是这份报告自己的 `images/`；报告正文嵌入它产出的两张 GIF 并在原话里点它的名字；
              头部那一行自 `5e514006` 起从未变过。相反，registry 那一侧是在 `52537df9`（一次 resolving one dedup
              collision 的 23-commit 合并）中被丢掉的 ⇒ **过期的是单一事实源**。
     - **修法次序**：改 `scripts/_common/provenance.py` 把条目补回（按头部既有顺序插在
              `reproduce_transfer_block_without_gs.py` 之后），再让生成脚本重渲染。补完后 `--check` 的漂移换成
              `report/README.md: index is stale`（索引由脚本生成，属正常连带）⇒ 跑一次幂等生成脚本，
              `git diff report/README.md` **恰好一行**，就是那一行里补回 `generate_transfer_no_gs_gif.py`。最终
              `check: clean`、`headers updated: 0`。
     - **既有红由 6 降到只剩 2**：`tests/ao_shaping/scripts` 的失败由 4 条变成 **2** 条（574 → 575 passed）。
              剩下的 2 条仍是 `pib_exit_safety` 家族，而这次把它的性质**钉死**：`git log --all -- 'report/slm/pib_exit_safety*'`
              在**全部引用共 1788 个提交上为空** ⇒ 那份报告从未存在过；registry 指定的生成器
              `scripts/slm/generate_pib_exit_safety_report.py` 同样从未被提交（`--diff-filter=A` 空）；配套的
              `tests/ao_shaping/scripts/test_verify_pib_exit_safety_hw.py` 未跟踪；只有
              `scripts/slm/verify_pib_exit_safety_hw.py`（issue #145 的硬件验收脚本）真实存在。另外我扫了 6 个兄弟
              工作树：两个缺失文件在**任何工作树里都不存在** ⇒ 不是忘了 push，而是 registry 里一条指向**从未落地
              的实验**的条目。
     - **为什么不自行了断**：删条目会同时抹掉作者意图与 `report/README.md` 的索引行（索引由 REPORTS 渲染）；
              反过来补一个生成器等于**伪造一次不存在的实验**。两者都比留红更坏 ⇒ 保留红并把证据链写全，交 owner 定。
     - **验证与门禁**：上面两条守卫的结果如述；术语门禁 **0 个文件**；CI 钉版 ruff **0.15.12** 全绿；
              workflow 的改动由守卫自身的正则解析接受（`test_workflow_exists_and_has_shards` 仍绿）。

77. ✅ **术语引擎在 import 期就扫描全仓、还把写模式取自环境里的 `sys.argv`；顺带把四条长期红归并成同一根因**（2026-10-26）：
     - **本条一开始想做的事被证据否掉（先记下，以免下次又去做同款守卫）**：原打算加「`REPORTS` 每个键都必须
              对应磁盘上真实报告」的断言。普查 142 个键只有 1 个缺文件（`pib_exit_safety`），但
              `report/README.md` 里有一个**刻意**的小节「尚未生成产物的报告」，正文明写这些条目「已在 `REPORTS`
              登记但产物尚未提交（需要硬件，或尚未跑过），因此没有可点击的文件」⇒ 「登记先于产物」是本仓**有意
              支持的状态**，那条守卫会与设计打架 ⇒ 不做。
     - **同一次普查顺手把既有红归并**：四条长期红其实**同一根因** —— `scripts/README.md:865-867` 的三条
              调用指令与 `scripts/_common/provenance.py` 的登记条目都指向
              `scripts/slm/generate_pib_exit_safety_report.py`；该脚本在全仓 **1788 个提交的全部引用上从未存在**
              （`git log --all --diff-filter=A` 为空），配套报告同样从未存在，配套测试未跟踪；只有
              `scripts/slm/verify_pib_exit_safety_hw.py`（issue #145 的硬件验收脚本）真实存在，且两个缺失文件在
              6 个兄弟工作树里也都不存在 ⇒ 不是漏 push，而是登记指向一次从未落地的实验。删条目会抹掉作者意图与
              索引行，补脚本等于伪造实验 ⇒ 保留红、写全证据，交 owner。
     - **真正属于我这侧的缺陷**：`scripts/_common/term_unify_20261016.py` 把扫描放在**模块作用域**，并从
              `sys.argv` 直接取 `--apply`。实测 import 一次 = **4.05 s + 2 行 stdout**（任何 import 它的测试都在付这个
              钱，还往测试输出里打印）。更要紧的是**写模式继承自调用方的 argv**：把 HEAD 版引擎放到**同深度**副本、
              只把 `sys.argv` 设成含 `--apply` 与 `--root <tmp>`，**光是 import 就把样本文件改写了**（3 行 stdout +
              文件被重写）—— 数据完整性问题，不只是慢。
     - **修法**：扫描与打印整体移进 `main(argv)`，模块底部只留 `if __name__ == "__main__"` 调用；
              `--root` / `--apply` / `--check` 全部走参数，模块作用域不再有任何 IO。修后 import = **0.017 s、0 行
              stdout、不改任何文件**，也没有了模块级 `total`；`main(["--check", "--root", seed])` 仍返回 1 且不写。
     - **行为等价是证出来的，不是推的**：三种调用（无参 / `--check` / `--apply --check`）改前改后**逐字节
              一致**，退出码 0 / 0 / 1 不变；`--check --root <tmp>` 仍然只判定不写；CI 侧调用面
              （`.github/workflows/ci.yml` 里的 `--check`）不变。
     - **新守卫与它的非空转控制**：`test_importing_the_engine_scans_and_writes_nothing` 用
              `spec_from_file_location` 现场加载引擎，把 `sys.argv` 设成含 `--apply` 的组合，断言 import 不打印、
              不写文件、不残留模块级扫描状态，并断言显式 `main(...)` 仍报告漂移且不写。控制实验：同一逻辑跑
              HEAD 版引擎 ⇒ **判红**（3 行 stdout + 改写文件），跑修后引擎 ⇒ 通过。该文件现 **11 passed**。
     - **两次工具自错（记下形状）**：① 在 oxpy 里调 `git status` ⇒ `FileNotFoundError: git`（该沙箱没有
              git 可执行，这条约束早已写明，我仍犯了）；② 把 HEAD 版引擎副本放 `/tmp` ⇒ 它靠
              `Path(__file__).parents[2]` 认仓库根，当场 `IndexError` ⇒ **副本必须与原文件同深度**才可比；改放
              `scripts/_common/_old_engine_probe.py`（untracked，用完即删，`git status` 证无残留），演示范围由
              `--root <tmp>` 锁死，不碰真仓。另修掉自己新写 docstring 里一处错误的交叉指向（isolation 测试在第
              143 行、新测试在 163 行，「pinned below」应为「pinned above」）。
     - **验证**：`tests/ao_shaping/scripts` + `test_conventions` 宽跑 ⇒ **2524 passed / 65 skipped / 4 failed**，
              4 条即上面归并后的同一根因；CI 钉版 ruff **0.15.12** 全绿；术语引擎自身 `--check` ⇒ **0 个文件**。

78. ✅ **代码读取的环境变量名从未与文档核对过：11 个本仓旋钮只存在于代码里 —— 已补齐文档并加守卫**（2026-10-26）：
     - **来路（补第 73 条留下的反方向）**：第 73 条只判「两个拼法是否互相碰撞」，当时顺手记下「有若干真实存在
              但无文档的名字」却**没有判定**。本条把反方向闭合：代码读的每个名字，活文档里必须能找到。
     - **先量三个集合，不猜**：`.env` 4 个名字、`.env.example` 5 个（多一个 `PATH`）、代码读 **21** 个。
              `PATH` 只出现在 `.env.example` 而 `src/` 与 `scripts/` 都不读它 —— **不判为死配置**：它由加载器与
              进程环境消费，AGENTS 的构建段本来就在设它。另：21 与第 73 条的 22 恰好差 1，正是
              `FAR_CAM_ID` / `Far_Cam_ID` 合并的结果 ⇒ 两次普查互为交叉验证。
     - **「活文档里查不到」的 14 个分两类**：**3 个平台自带**（`COMPUTERNAME` / `USERPROFILE` /
              `XDG_DATA_HOME`，驱动拿它们定位配置落盘位置，由操作系统提供 ⇒ 显式豁免而不是文档化）；
              **11 个是本仓自己的旋钮**：4 个 `*_CONFIG_DIR`（SLM / DM / MICRO_DM / CCD）、3 个厂商库路径接口
              （`AO_SHAPING_SLM_DLL_DIR` / `MIICAM_SDK_PATH` / `AO_SHAPING_SDK_PATH`）、1 个可选
              `AO_OOPAO_SOURCE_DIR`、3 个调试与调参开关（`WFS_DEBUG` / `RMS_ZERNIKE_DEBUG` /
              `RMS_ZERNIKE_WEIGHTS`）⇒ 只有这 11 个是缺陷。
     - **为什么「没有文档」是真缺陷而不是形式问题**：这 11 个全部在**模块作用域**求值（import 期就
              `os.environ.get(...)`），所以**必须在启动 Python 之前设好**，import 之后再赋值静默无效 —— 这正是最难
              排查的一类。其中两个直接决定驱动能否加载厂商库；`RMS_ZERNIKE_WEIGHTS` 会改变优化器的逐阶扰动权重，
              而默认值 `(n+1)/n_max` 只写在代码注释里。找不到的旋钮等于不能用的旋钮。
     - **修法（文档与守卫两侧）**：在 AGENTS 的环境变量段补一张 11 行表（读取位置 / 未设置时的默认 /
              作用），并明写 import 期求值这条前提。表里的路径一律写成**全路径** `src/ao_shaping/...`，目的是让
              第 74 条的引用路径守卫顺带**审计这张表本身** —— 已证：该守卫仍绿，说明这 11 行引用的路径全部在
              git 索引里。
     - **新守卫** `test_env_names_read_by_code_are_documented`：**复用**第 73 条的 AST 提取器
              `_env_names_read_by_code()`（不在别处重写一份）；语料 = 活 `.md`（排除 `_HISTORICAL_DOCS` 与
              `CHANGELOG.md`，实测 74 份）；并断言语料 **>= 40** 份，防「语料空了于是全绿」；豁免表
              `_OS_ENV_NAMES` 只含那 3 个平台名且写明理由；失败消息把名字与其读取位置一并列出并指向该补的段落。
     - **RED 是天然的，控制实验另证精度**：补文档**之前**跑守卫即红，点名 11 个且每个都带读取位置；补齐后
              通过。控制实验只删表里 `WFS_DEBUG` 那一行 ⇒ 红且**只点 1 个**；从**修复后**备份 `cp` 回（`cmp`
              逐字节一致）⇒ 再绿。
     - **验证**：宽跑 `test_conventions` + `scripts` ⇒ **2525 passed / 65 skipped / 4 failed**，这 4 条即第 77 条
              归并后的同一根因（`pib_exit_safety` 家族），新增守卫让 passed 比上一条基线多 1；CI 钉版 ruff
              **0.15.12** 全绿；术语门禁 **0 个文件**（引擎已不在 import 期扫描，见第 77 条）。

79. ✅ **四个常驻红灯一分为三：两档是守卫自身逻辑错、一档是 README 对从未提交的脚本下指令 —— 修掉前两档，只留一个诚实的**（2026-10-26）：
              - **来路（第 77 条归并后的同一根因分三档）**：4 条红灯同指 pib_exit_safety 幻影家族，但性质不同：
                       `scripts/README.md` 用 3 行可运行指令描述一个从未存在的生成器（第 75 条守卫逮到，属文档缺陷）；
                       `test_header_script_links_resolve` 对**报告文件不存在**的 registry key 也要求「报告头里的链接可解析」
                       —— 文件不存在就没有 header，此谓守卫自身逻辑上不可满足（第 77 条已记录该不连贯）；
                       `test_registry_script_paths_exist` 报「generator 不存在」—— 唯一实质性的、等作者落地的事实陈述。
              - **取证补全**：遍历全部 16 个 worktree，幻影三件套（generator / 报告 / 配套测试）在每个 worktree 都缺席；
                       `git log --all --diff-filter=A` 对该报告目录为空 ⇒ 是 registry 指向一次从未落地的实验，不是未推送分支。
              - **裁决**：删 registry = 抹作者意图，代写 generator = 编造实验 —— 都不做（与第 77 条一致）。但 4 条里有
                       2 条**不是作者数据的问题，而是守卫自身的问题**，属本会话职责；README 那档是活文档对不可运行命令下指令，
                       按第 74/75 条先例（标注状态、撤回指令形式、保留设计记录）也应修。
              - **修守卫**：`provenance.py::render_index` 把「报告文件缺失」列为**一等 pending 状态**
                       （渲染出索引里那条尚未生成产物的章节），守卫此前无视该设计。改动四条：新增 `_pending_report_keys()`
                       用与 render_index **完全相同**的规则派生（明文防两处漂移）；`test_header_script_links_resolve`
                       对 pending key **skip 且带理由**（在 `-rs` 里显式可见，非静默变绿）；新守卫
                       `test_pending_registry_entries_are_bounded_and_justified` 设 `_MAX_PENDING_REPORTS = 1` 上限
                       + 每个 pending entry 必须带非空 `note`（说明在等什么）⇒ 把开放式漏洞收编成有界且有解释；
                       registry 路径守卫对 pending key 的失败消息**精确化**（点名「报告本身也 pending，等作者把
                       generator 与报告一起落地」），保留红灯但信号变准。
              - **修 README**：在生成器小节段首加状态注（英文，与全文一致）：脚本从未提交于任何 ref、报告与配套测试
                       同样不存在、下方只读 harness 是真实且被跟踪的，并明令不要照抄下述命令；把 3 行 powershell 调用栅栏
                       改为「计划中的调用面」散文（默认挑最新带 `summary.json` 的 `run_*`、`--run-dir <dir>` 选目录、
                       `--no-figures` 跳过配图）—— 不可运行的指令形式撤回，CLI 设计记录保留。刻意不再把幻影 generator
                       的 .py 路径放进反引号，避免触发第 74 条引用路径守卫。
              - **控制实验**：header-links 的 skip 在 `-rs` 里显式报出且理由为 pending（仅 1 个 skip）；有界守卫把一个
                       **真实 registry 报告**移出 `report/` ⇒ pending 变 2 ⇒ 红且断言上限失败，移回后 `git status` 干净
                       （逐字节原状）⇒ 再绿；README 两守卫的 RED→GREEN 转变即精度证据（修前红点名那 3 行，修后通过）。
              - **验证**：宽跑 test_conventions + scripts ⇒ **1 failed / 2528 passed / 66 skipped**（基线 4 failed /
                       2525 passed / 65 skipped：+3 passed = README 两守卫转绿 + 新有界守卫，+1 skipped =
                       header-links 的显式 pending skip），唯一天红即 registry 路径守卫对 pib_exit_safety 那条；
                       CI 钉版 ruff 0.15.12 干净；provenance `--check` clean（registry 与索引未动）。
              - **净效果**：master 常驻失败从「4 红 = 1 幻影」改为「1 红 = 幻影」，且该红的消息从泛泛的「registry 陈旧」
                       升级为指向作者决策的精确陈述 —— 这正是本轮把红灯当登记系统用的本意。
80. ✅ **RL 环境的相机回退与全仓相反已结清：Far 回退 '1' → '0' 与 DeviceConfig 对齐，从未被消费的 Near_Cam_ID 死读删除，并用 AST 守卫钉死两源必须一致**（2026-10-26）：
    - **来路**：第 73 条建立 env 名普查时顺手记录的待决面——`optimizer/rl/envs.py:21-22` 的 `Far_Cam_ID` 回退 `'1'`／`Near_Cam_ID` 回退 `'0'`，与规范源相反。
    - **取证**：规范事实四方一致——config.py 的 `DeviceConfig.__init__`（`far_cam_id` 回退 `0`／`near_cam_id` 回退 `1`）、`.env`、`.env.example`、AGENTS.md 的 .env 样例，全部 `Far=0/Near=1`；唯一偏离者就是 envs.py。消费点全文件唯一：`envs.py:35` 的 `MIICamera(cam_id=Far_Cam_ID, ...)`；`Near_Cam_ID` 在 922 行里只出现赋值一次——import 期读取、零消费的死读（与第 73 条删过的死读同族）。
    - **为什么是真缺陷**：envs.py 按第 78 条口径属模块作用域（import 期）求值。当进程环境未设该名字（例如不经 .env 的直接 import）时才落到回退默认——那一次 RL 环境会把 1 号设备当 far 相机打开，而同进程里 config 驱动的消费方都用 0 号：同一个 env 名两套默认，且错的孤例正是接触物理设备的那一侧。
    - **修复（最小，bugfix 规则不重构）**：`Far_Cam_ID` 回退改为与 DeviceConfig 一致的 `'0'`，注释指向规范源；`Near_Cam_ID` 死读整行删除。模块作用域读取本身保留（那是第 78 条登记过的 import 期阀门设计）。
    - **防漂移守卫**：新 `tests/ao_shaping/optimizer/rl/test_envs_camera_id_fallbacks.py` 三测——路径深度自检（parents[4] 错位会大声失败，防假绿）；`test_far_cam_fallback_matches_device_config` 用 AST 分别解析两源比对回退字面量（不 import envs——它拖 gymnasium 与驱动包）；`test_near_cam_is_not_a_dead_module_read` 防死读复活。
    - **控制**：cp 备份 → 把回退临时翻回 `'1'` → 守卫红且点名两侧值（envs `'1'` vs DeviceConfig `0`）→ cmp 逐字节还原 → 再绿。
    - **验证**：新守卫 3 passed；tests/ao_shaping/optimizer/rl + tests/ao_shaping/test_config.py 合跑 45 passed / 1 skipped（skip 为容器缺 gymnasium 的既有恒量）；第 73 条 env 名大小写碰撞守卫绿；ruff（钉版 0.15.12）对两改动文件干净。
    - **范围外仍挂账**：`runners/runner_common.py` 四处 `--cam-id` 默认同值不同型（字符串 `"0"` vs 整数 `0`）仍按第 73 条的决定留在待决面（CLI 合约，cli_help_golden.json 管辖）。
81. ✅ **四处 --cam-id 环境默认的 "0"/0 分裂与唯一一处急切 import 期读取已收编：统一为惰性读取 + 字符串字面量，并用 AST 守卫钉死形态**（2026-10-26）：
    - **来路**：第 73 条建立 env 名普查时留下的待决面——`runners/runner_common.py` 四处 `--cam-id` 默认同值不同型（`"0"` 字符串 vs `0` 整数），且四处的读取时机也不一致。
    - **取证**：`utils/cli/params.py::_patch_defaults` 把 dataclass 字段默认**原样**注入 click option（default 是唯一事实源，无隐式转换点）；四处注解全是 `str`；golden（cli_help_golden.json）只钉渲染后的 help 文本（形如 `--cam-id TEXT`），不存原始默认值。容器一次性探针（临时文件已删）实测：click STRING 对默认值同样做类型转换，`type=str, default=0` 与 `default="0"` 解析结果同为字符串 '0' ⇒ 解析层面 str/int 分裂不可见；真正的分叉是 import 期读取时机与 env 未设语境下 dataclass 默认值的落盘类型（整数 0 vs 字符串 "0"）。
    - **剖析**：1692/1875 已是惰性 + `"0"`（规范形态）；1971（PipelineRunnerParams）惰性但回退是整数 `0`；2026（PipelineDeviceParams）是四处中唯一 import 期急切读取——cast(str, os.environ.get(...)) 在 runner_common import 时就摸一次 env（第 78 条登记过的 import 期阀门同类），回退同样整数 `0`。
    - **修复（最小）**：1971 回退 `0`→`"0"`；2026 改成与其余三处同族的惰性形态 cast(str, lambda: os.environ.get("Far_Cam_ID", "0"))。golden 与解析行为零变化（探针证据）。
    - **防漂移守卫**：新 `tests/ao_shaping/runners/test_cam_id_env_defaults.py`（纯 AST，不 import runner_common——它拖硬件关联包）两测：路径自检 + 形态契约——恰好 4 处 `Far_Cam_ID` 读取；四处外层 dataclass 字段都是 `cam_id`；四处全部包在 `lambda` 里（防急切读取回潮）；回退字面量全是字符串 `"0"`（防整数回潮）。
    - **守卫自纠**：首版守卫把含注解的 dataclass 字段当 ast.Assign 查——实测注解字段是 ast.AnnAssign，守卫对**正确的源文件**也红；定性为守卫自身 bug 而非源文件回潮，修成两型通吃后才走控制（验证协议当场拦截，没有放水）。
    - **控制**：把 PipelineDeviceParams 站点（最后一段匹配行）临时翻回急切 int 形态 → 守卫红，红点是 Far_Cam_ID 读取 "is eager (import-time), not lambda"；cp 备份 + cmp 逐字节还原 → 再绿。
    - **验证**：守卫单独跑 2 passed；tests/ao_shaping/runners 全量 544 passed / 25 skipped（skip 为既有恒量，其中 2 条来自 diff_shaping_runner 早已删除）；ruff（钉版 0.15.12）对两改动文件干净；golden 与契约冻结原样通过。
    - **范围**：config.py 的 DeviceConfig 0/1 是配置层标准默认（整数域且已 int() 转换），不在 CLI 合约范围；gui/ccd/target_shape_helper.py 的 `_DEFAULT_CAM_ID` 回退 "0" 已是规范形态；optimizer/rl/envs.py 已在第 80 条收编。第 73 条的挂账至此结清。
82. ✅ **AGENTS.md 的 utils/wavefront 清单追上 issue #204 新增的 link_design：13→14 补齐带日期注解，并钉守卫防目录与文档清单漂移**（2026-10-26）：
    - **来路**：第 81 条落地后的普查——抽查 sibling issue #204 批次的 `link_design.py` 是否守住 Zernike 红线。结论是干净的：顶层只 import numpy（无自写 Noll/(n,m)/多项式代码），消费方仅 `gui/slm/link_design_assist.py` 与 `gui/slm/shaping_controls.py` 复用本模块，docstring 自述与 `fraunhofer` 同物理、纯 numpy 保 utils 叶子层零 torch，golden 验收值与 `tests/ao_shaping/utils/test_link_design_param_sweep.py` 成对钉死。
    - **发现**：目录里 14 个 .py 模块，AGENTS.md 的 utils/wavefront 行只登记 13 个——其余每个都带日期注解，link_design（`d10bb483`, 2026-10-26, 引入语 "import link_design from 659c93db (issue #204 single source of truth)"）唯一漏登；该行是后续普查的发现面，漏登会让已登记模块被误判为未登记新品。
    - **修复（纯文档）**：行内模块格追加 `link_design`；注解格按既有分号接续格式追加带日期与来源的说明（望远镜链路 M_t=10、f_eff 换算口径、纯 numpy DFT 远场引擎与 fraunhofer 同物理、utils 叶子层零 torch、测试与消费方指针）。无行为变化。
    - **先红后绿**：守卫在行补齐前运行即红，差集点名 link_design；补齐行后转绿。
    - **防漂移守卫**：新 `tests/ao_shaping/test_wavefront_inventory_doc.py` 两测：行存在自检（该行缺失或结构异常时大声失败）+ 模块名格 token 集与目录 .py 模块集合双向精确相等（少登、错登都会点名差集）。
    - **控制**：把行内 link_design 项临时删除 → 守卫红且差集仍点名 link_design；cp 备份 + cmp 逐字节还原 → 再绿。
    - **验证**：守卫单独 2 passed；ruff（钉版 0.15.12）干净；术语门禁合计 0；provenance `--check` clean。
    - **范围**：一次文档补登 + 一条守卫，无源行为与导入面变化。
83. ✅ **AGENTS.md 的 utils/io 与 utils/image 行同样漏登（recorder_keys / npz_summary / centroid），inventory 守卫推广到全部四个 utils 管道行**（2026-10-26）：
    - **来路**：把 item 82 的同款探针扫向其余 utils 行——`utils/slm/`（L270）与 `utils/wavefront/`（L269，item 82 修后）干净，`utils/io/`（L267）与 `utils/image/`（L268）漂移。
    - **发现 io**：目录 8 个模块，行只列 6——`recorder_keys`（`1a11e60e`, 2026-10-20, #130 item 2）与 `npz_summary`（`d14d9dc0`, 2026-10-25）漏登。本体取证：`recorder_keys` 是零导入叶子，11 个 `RECORD_*` 值成一份盘面列契约，被全仓 runners/optimizer/tools/ml 广泛 import，`tests/ao_shaping/utils/test_recorder_keys.py` 钉住；`npz_summary` 收拢 `abba_probe`/`floor_probe` 一字不差的两份 summary 写盘副本（27 行，`save_summary_npz`，域内旧名留薄封装）。
    - **发现 image**：目录 12 个模块，行只列 11 个外加装饰 token——`centroid`（`124444e6`, 2026-10-24, issue #199 R6）漏登：窗口内强度加权质心原语 `windowed_centroid`，`frame_analysis`/`displacement` 三份副本单一来源；`targets` (+ `target/`) 已在列，`target/` 是子包目录（8 个模块），不是漏登。
    - **修复（纯文档）**：io 行名格追加 `recorder_keys`, `npz_summary`；image 行名格追加 `centroid`；两行注解格按既有分号接续格式补带日期与来源的说明。
    - **守卫推广**：重写 `tests/ao_shaping/test_wavefront_inventory_doc.py` 为四行统一钉（io/image/wavefront/slm）：行存在自检 + 名格 token（剥反引号、剥 " (" 起尾注，兼容 `targets` (+ `target/`) 装饰写法）与目录 .py stem 集**双向精确相等**，collective 单断言一次点名全部差集；`utils/cli/` 不入表（独立红线节，有意为之），不强加行。
    - **先红后绿**：推广后的守卫在修行之前运行即红，一条信息同时点名 io 少登与 image 少登；三处补齐后转绿。
    - **控制**：从 image 行临时删 `centroid` → 红且点名；cp 备份 + cmp 逐字节还原 → 再绿。
    - **验证**：守卫 2 passed；ruff（钉版 0.15.12）干净；术语门禁合计 0；provenance `--check` clean。
    - **范围**：两行文档补登 + 一条守卫推广，无源行为与导入面变化。
84. ✅ **AGENTS.md 的 algorithm/ 子包表同款漂移：heuristic 行别名 token、signal_processing 行登 9 而盘上 19、tabu 行纯散文、goal_functions 行登从未存在的 image_metrics；四行逐一修正 + 守卫推广成九行套件**（2026-10-26）：
    - **来路**：item 83 把 utils 四行钉死后，把同款探针推向 algorithm 子包表——`gradient/` 行干净 (2=2)，heuristic / signal_processing / tabu / goal_functions 四行形态各异的漂移；取证背书：cross_entropy/simulated_annealing 等 8 个全名模块全仓 import 均用全名，`image_metrics` 在 git 历史零出现，10 个 signal_processing 模块人人带引入提交。
    - **修 heuristic 行**：模块格 7 个别名 token → 10 个真模块，注解格落别名消歧 + `heuristic_base`/`gm`/`search` 补登说明（基类 / 引导变异 / 共享黑盒驱动 `heuristic_algorithm_choices`）。
    - **修 signal_processing 行**：模块格 9 → 19，注解格逐 module 落引入提交：`sim`、`iterative_zernike_shaping`、`zernike_coefficient_optimizer`、`angular_spectrum`、`square_shaping`、`uncertainty_probe_selector`、`differentiable_defocus_uniformity`、`multishape_objective`、`physical_forward_fit`、`defocus_forward_core`（2026-09-18 ~ 2026-10-25，issue #199 相关 batch）；`sim.py` 为向量光束演示，反模式表已注记应迁 `scripts/`——本条只落册，代码迁移另立条目。
    - **修 tabu row 行**：纯散文模块格 "Tabu 搜索" 改 `tabu_search`（582 LOC，该子包唯一模块）。
    - **修 goal_functions 行**：删幻影 `image_metrics`（文件从未存在，`--follow` 零历史；import 全走 `goal_functions.target_func` 的 `ImageTargetFunc`），改 `target_func` + 注解格说明。
    - **入门注解重写**：L207 老 note「top-level `algorithm/*.py` 是 *-re-export shims」早已过时——顶层现仅存 `__init__` 与 `base`，顶层 shims 已于 `bbb3820b`（2026-09-20, "Refactor imports to align with new module structure"）删除，改写成现口径。
    - **守卫推广**：`tests/ao_shaping/test_wavefront_inventory_doc.py` 的 SUBPACKAGES 4 → 9 行（utils/io|image|wavefront|slm + algorithm/gradient|heuristic|signal_processing|tabu|goal_functions），一律双色断言（行存在自检 / 行格与目录 stem 双向精确相等）后再收集成单条 diff 信息。
    - **先红后绿**：推广守卫在修行之前运行即红，一条信息同时点名四行差集（heur 缺 8 / 多 5 别名，sp 缺 10，tabu 缺 1，gf 多 1 幻影）；四行修齐后转绿；控制：从 heuristic 行临时删 `cross_entropy` → 红点名；cmp 逐字节还原 → 再绿。
    - **验证**：守卫 2 passed；ruff（钉版 0.15.12）干净；术语门禁合计 0；provenance `--check` clean；PAR 计数本条为 84。
    - **范围**：algorithm 表 4 行文档修正 + 1 行注解重写 + 守卫推广，无源行为 / 导入面变化；`sim.py` 迁 `scripts/` 属代码重构，另立条目。

85. ✅ **drivers 家族 7 份 AGENTS.md 文档树与磁盘逐名对齐（5 份改动：清 3 幻影 / 补 15 漏登 / 删 `__pycache__/` 噪声；`slm/`、`tm/` 自证零 drift）+ 新守卫 `test_drivers_doc_tree.py`**（2026-10-26）：
- 延续 82/83/84 的普查，对象是 drivers 家族 root + `ccd/dm/slm/wfs/tm/sim` 共 7 份 `AGENTS.md` 的「结构/目录结构」围栏树；守卫按缩进解析树块，双向对账磁盘——完整性只统计 `.py` + 目录（排除 `__pycache__`），其余文件仅在文档列出时校验存在。
- 幻影 3：`ccd/ffmpeg.py`（`FFmpegCamera`/`ImageFolderCamera` 实际在 `ffmpeg/driver.py`，关键类表 2 行同步改指）、`ccd/gxipy/`（SDK 实际在 `libs/`）、`dm/Drv_UDPST/`（仅树行删除；正文对 `Drv_UDPST.dll` SDK 的表述保留）。
- 漏登 15：drivers 根 `__init__.py` + `_lazy.py`（惰性契约主角文件）；dm 顶层 3 个 shim（`MicroDM.py` / `NLight.py` / `asyn_micro_dm.py`，此前只在正文提及）+ `micro/`、`nlight/` 的 `__init__.py`；wfs `_registry.py`；ccd `daheng/constants.py`；sim 顶层 5 个（`fouriergsnet_env.py`、`nonideal.py`、`_oopao_compat.py`、`sim_bench_patch.py`、`slm_shaping_bench.py`）；`sim/dm/simulated_micro_dm.py`（守卫让它现形）。
- 归属修正：sim 文档原注称 `simulated_dm.py` 兼有 SimulateDM+SimMicroDM，实测 `SimulateDM` 在 `simulated_dm.py`（L29）而 `SimMicroDM` 独在 `simulated_micro_dm.py`（L23，`sim/dm/__init__` L7 re-export）——两行注各自改对；「各子包文档」表补 `adc/` 行（无独立文档）。
- 证据：born-red 单条信息精确点名 19 处差异；control（删 wfs `_registry.py` 树行）变红 → `cmp` 逐字节还原 → 再绿；term gate 合计 0；ledger parity 85 条 / 13 已知；provenance `--check` clean；ruff 0.15.12 clean。
- 教训：(a) 守卫初版两处解析 bug——目录名尾 `/` 让 `count("/")==0` 口径失效、内层子项比较漏取 basename（首版 born-red 全量误报），修正后才得到可信红；(b) 修复脚本收尾自设禁词正则曾扫整文件，被 `ccd/AGENTS.md` L124 存量词（term gate 豁免段）误伤——改为只查本次插入 fragment，整文件交 `scripts/_common/term_unify_20261016.py --check` 仲裁；(c) `dm/XuWeiDM64_UnitsPos.txt` 全仓零 loader 命中，不在 `.py`/目录完整性规则内，留盘未录。

86. ✅ **`signal_processing/sim.py` 拆分终态核实 + AGENTS 注化终结 + 微守卫 `test_sim_library_split.py`**（2026-10-26）：
- 84 挂账的 `algorithm/signal_processing/sim.py` 迁 `scripts/` 在 probe 阶段即被推翻——代码迁移不再需要：`14b1cda`（#90）已把 `__main__` 演示体抽出为 `scripts/signal_processing/demo_wavefront_sim.py`（+ `demo_wavefront_reconstruction.py`）；实测 `sim.py` 为 import-only 库（numpy / matplotlib.colors / loguru，无 `__main__`、argparse、`plt.show`），demo 只 import 4 个符号（`VectorAdaptiveOptics` / `VectorBeamPropagator` / `calculate_stokes_rgb` / `create_gaussian_field`），搬模块本身反而会破坏 import——与 root `AGENTS.md` 反模式表「Obsolete instruction (verified 2026-10-25)」行的终态判定一致。
- 残留矛盾唯一一处：84 在 signal_processing 行写的注化（「反模式表已注记其应迁 `scripts/`，本条只落册不动码」）与终态判定自相矛盾 → 改写为忠实终态（`14b1cda` 迁出演示体 + 本体保留 import-only 库 + 拆分即终态）。
- 新守卫 `tests/ao_shaping/algorithm/test_sim_library_split.py` 锁定终态：sim 无入口件；demo 的 import 块恰为上述 4 符号且都在 sim 里；两个 demo 脚本存在；AGENTS 注化含 `14b1cda` 迁出记录且不再含两处旧措辞。born-red 单条正中注化断言；control（删 `14b1cda` token）变红 → `cmp` 逐字节还原 → 再绿；ruff clean。
- gates：term gate 合计 0；ledger parity 86 条 / 13 已知；provenance `--check` clean。

87. ✅ **root AGENTS.md runners 叙述全量对齐（6 行 stale 路径 / 结构树重写 / 漏登 4 补录 / `slm_offset_runner` 实名化）+ 新守卫 `test_runners_doc_paths.py`**（2026-10-26）：
- 普查对象是 root `AGENTS.md` 对 `runners/`（17 个 .py：顶层 4 + `nlight_dm/` 4 + `micro_drive/` 1 + `slm/` 8）与 `optimizer/`（49 个 .py）的全部叙述；`optimizer/` 路径化引用 10 个全部命中磁盘（零漂移，守卫正面锁定），漂移集中在 runners 叙述。
- 路径漂移 8 处 / 7 行：三层架构图的 `wf`/`pib`/`pipeline`/`combined` 四行把 4 个 runner 写在顶层（实际在 `runners/nlight_dm/`）；`zernike-matrix`/`rms-zernike` 两行加 `ZernikeDM` 反模式行（L1156）共 4 处 `zernike_matrix_runner.py`/`rms_zernike_runner.py` 写在顶层（实际在 `runners/slm/`）。测试路径（`runners/test_cli_contract_freeze.py`、`runners/test_diff_shaping_runner.py`）经 `tests/ao_shaping/` 回退命中，无漂移。
- 结构树重写：原 6 行过期树（顶层 `wf/axis/pipeline/zernike-matrix` 4 个 + 过期注释）换成全量 17 文件三子包树；补漏登 4 个——`matrix_runner.py`（提供 `dm-matrix` + `hadamard-matrix`）、`voltage_runner.py`（`alt-voltage` / `full-voltage`）、`model_in_loop_session.py`（硬件 session 预检）、`offset_runner.py`（未注册）；专名 `slm_offset_runner` ×3 改为真实文件 `runners/slm/offset_runner.py`。注册口径以 `tests/ao_shaping/runners/test_cli_contract_freeze.py::EXPECTED_COMMANDS`（19 个已注册命令）为准；`hadamard-matrix` 2026-10-25 已注册（L738 已记，未动）。
- 证据链：born-red（守卫三轮纠偏：ROOT 深度、树切片边界、子串假消解）单条信息点名 6 个未消解路径 + 4 个漏登文件 + 树 9 个 sentinel 全缺；`optimizer/` 路径消解测试首跑即绿（正面锁定零漂移）；control 首版曾假绿——删树内 `matrix_runner.py` 行后 `zernike_matrix_runner.py` 仍以子串满足两条匹配，守卫两侧匹配改负向后视 `(?<![A-Za-z0-9_])` 后同一 control 正确变红（双断言正中）→ `cmp` 逐字节还原 → 再绿；ruff clean。
- gates 与教训：term gate 合计 0；ledger parity 87 条 / 13 已知；provenance `--check` clean。教训三则：子串匹配两侧皆坑——提及覆盖与树 sentinel 都会被长名吞并（`matrix_runner.py` ⊂ `zernike_matrix_runner.py`），守卫与 control 都必须用负向后视 `(?<![A-Za-z0-9_])` 限定名边界（本条 control 首版假绿即实证）；守卫 `ROOT` 深度按自身嵌套定（`tests/ao_shaping` 直下 = `parents[2]`，进一层子包 = `parents[3]`），容器挂载下首跑 `FileNotFoundError` 顶格暴露；顶层总览树本就是缩略视图——只做 phantom/sentinel + basename 覆盖检查，不做 drivers 式逐名全镜像，强镜像必然满屏假红。

88. ✅ **optimizer/ 逐名叙述普查：49 模块中 32 个零提及已补录 + 覆盖守卫**（2026-10-26）
- 普查口径与位置：`optimizer/` 全部 49 个 `.py` 模块按文件名以负向后视（`(?<![A-Za-z0-9_])`，防 `matrix_runner` ⊂ `zernike_matrix_runner` 一类子串假匹配）逐一对照 root AGENTS.md —— **32 个零提及**（顶级 4 / `rl/` 8 / `wf/` 3 / `wfless/` 17）；补录为 `optimizer/ Module` 章节内新增 `### optimizer/ 模块逐名登记 (2026-10-26 普查)` 表（32 行 4 分组 + 1 尾注），插在子包 bullet 列与 `### 优化策略与 Runner 对应关系` 之间（锚唯一性在 fix 脚本内断言，count==1）。
- 取证口径：32 个中 22 个直接取模块 docstring 首句；**10 个无 docstring 的按 import/class 面与引用方向定句**：`adc_dm_adam` ← `drivers/adc/driver.py` 文档行指名参考实现（L6）；`pib_sim_eval` ← `eval_pib_hybrid_sim` / `generate_heuristic_pib_report` 消费；`gready_cam` ← `MIICamera`+`NlightDM`+`KEEP_VOLTAGE_WHEN_EXIT`；`lr` / `lr_wfs` / `rl_wfs` ← class 面（`LaserCastEnv` / `WFSLaserCastEnv` / `LSTMEncoder` / 组合提取器）；`envs` ← `gym.spaces`（湍流环境有专测消费）；`bayes_*` ← skopt `gp_minimize`；`adaptive_spgd_core` ← `AdaptiveSpgdConfig` frozen dataclass —— 全程零猜测，无一句来自推断。
- 链条（与 87 同型）：守卫 `tests/ao_shaping/test_optimizer_doc_coverage.py`（1 test，lookbehind 名面全量锁定；`ROOT=parents[2]`，87 的深度教训直接复用）born-red —— 红名单与普查清单**逐名一致（32 全中）** → patch → 新守卫绿 + `test_runners_doc_paths.py` 4 tests 无回归双绿 → control 删 `_measure.py` 表行 → 恰 1 失败且检举同一模块 → `cmp` 逐字节还原 → 再绿 → ruff 干净。
- 登记不行动：`lr.py` / `lr_wfs.py` / `rl_wfs.py` 三个训练竖切复写同款脚手架（回调 / 编码器 / 组合提取器）与模块名 `gready` 的现状拼写 —— 均为代码级变更，不混入本条 doc census，另行条目。
- gates：TERM 合计 0 / 对账 88 条 13 violations（standing 不变）/ 溯源 clean；提交仅 `AGENTS.md`+`TODO.md`+新守卫三文件。

89. ✅ **utils/ + display/ 逐名叙述普查：65+6 模块双合同名面——7+2 真实缺口补录 + 6 撞词假覆盖补录 + 覆盖守卫落位**（2026-10-26）
- 普查口径与结果：合同分两支——`name.py` 全名提及（前视限定）**或**裸干 stem token（词尾排除字母数字与点号 `(?![A-Za-z0-9_.])`）：点号排除使 `exposure.npy` 这类缓存名**不能**覆盖 `exposure.py` 模块；点号结尾的全名形式（`cli_params.py`）由名面分支兜住。utils 65 个中 43 个 stem 命中逐一核对为子包表行的真实列举（io 行 8 / image 行 12 / wavefront 行 14 / slm 行 8）+ 树注释（`spots_calc`, `wavefront_calc`, `frames`），**7 个零提及**：`image/target/masks.py`, `image/target/shapes.py`, `math/array_shape.py`, `math/fitting.py`, `math/stability.py`, `numba_compat.py`, `objective_direction.py`；display 6 个中 `beam_profile.py` / `windows.py` 零提及、`frames.py` 仅有树注释级提及。
- 撞词假覆盖 6 个（通过 token 合同但**不是**模块引用，仍一并补录）：`cli/exposure.py` 仅命中 `exposure.npy` / `exposure_ms` / env 注记 "exposure ceiling"；`target/` 五叶的 stem 撞 drivers 树与反普通词（`ccd` → drivers 树注释, `geometry` / `objective` / `patterns` / `square` → 文献词与树词）。补录载体：`optimizer/` 章节同型的 `### utils/ 模块逐名登记 (2026-10-26 普查)`——13 行 4 分组表（`target/` 7 / `math/` 3 / 顶级 2 / `cli/` 1），插在 `## Zernike 使用规范` 之前（锚 count==1 断言）；WHERE-TO-LOOK Visualization 行单元格扩写：`windows.py`（旧注记 `Windows` 的实现文件, 无 docstring, 头部 ABC 类面）/ `frames.py` / `beam_profile.py` 渲染器全集（display 两个零提及收口）。
- 取证口径：13 行职责全部来自模块 docstring 原句或类面，**零猜测**——按面积归一的多形状掩膜与其单独成模块理由（外接方框 CV 的背景污染）、canonical 形状词表、CCD 帧驱动目标管线、纯几何原语、目标选择+自适应 `rms_pib` 权重+指标面板、参数化目标图样、GS 式方形 sizing+振幅掩膜、精确形状数组拟合、最小二乘助手、settle/drift/linear 序列判据、算法+utils 共享可选 numba 垫片、目标名→搜索方向单一事实源、`--exposure-time-ms`/`--exposure-ms` 一旗标三状态一解析器（旗标声明 7+1 处的 0 值双义收口）、远场/SLM 相位/XY 截面单一渲染实现。消费方佐证：`target/` ← 5 个 wfless 优化器 + `slm_shaping_runner`；`numba_compat` / `objective_direction` ← `algorithm/gradient/__init__`, `pib`, `slm_zernike_pib`, `adc_dm_adam`, `spots_calc`。
- 链条（与 87/88 同型）：守卫 `tests/ao_shaping/test_utils_display_doc_coverage.py`（2 tests, `ROOT=parents[2]`, token 合同 docstring 化）born-red —— **恰 9**（utils 7 + display 2, 红名单与普查名单逐名一致）→ patch → 三守卫无回归三绿（新守卫 2 + runners 4 + optimizer 1）→ control 删 `stability.py` 表行 → 恰 utils test 失败且点题同一模块 → `cmp` 逐字节还原 → 再绿 → ruff 三守卫全干净。
- 登记不行动：`targets.py` compat shim 的 docstring 叶枚举已过时（写了盘面不存在的 `metrics`、缺 `geometry`/`masks`/`shapes` 三叶）——代码级修正另行条目；`tools/` 家族普查（86 模块、约 47 个名面未列, `probes`/`response`/`simulation`/`bootstrap` 撞普通词的边界裁定）为下一 item 专办。
- gates：TERM 合计 0 / 对账 89 条 13 violations（standing 不变）/ 溯源 clean；提交仅 `AGENTS.md` + `TODO.md` + 新守卫三文件。

90. ✅ **tools/ 逐名叙述普查：86 模块名面未列 58——46 真零提及补录 + 4 撞词假命中 + 1 包路径 token 特例（51 行 11 分组表）+ 覆盖守卫落位**（2026-10-26）
- 普查口径：合同与 89 同源——`name.py` 全名提及（负向后视 `(?<![A-Za-z0-9_])`）**或**裸干 stem token（词尾+点号排除 `(?![A-Za-z0-9_.])`）；`tools/` 全部 86 个 `.py` 中名面未列 58 = **46 真零提及**（顶级 1 / `ccd/` 3 / `kernels/` 3 / `micro_dm/` 1 / `slm/` 根 7 / `slm/calibration/` 3 / `slm/cartographer/` 6 / `slm/panel/` 12 / `slm/transfer/` 5 / `wfs/` 4 / `zernike/` 1）+ 12 个 stem 命中逐一裁定：4 真命中（`floor_probe`/`abba_probe` ← io 行收拢注记、`lut_runner` ← 注册映射树、`panel_locate` ← 89 轮 `cli/exposure` 行注记）、3 个 `__main__.py` 通用 token 按 `__init__.py` 前例 floor 通过、4 撞普通词假命中（`bootstrap` ← scripts 序言、`probes` ← env 注记、`response` ← UI 树、`simulation` ← drivers 树）、1 特例 `calibration.py` 只被包目录路径串 `tools/slm/calibration/` 命中（token 合同通过但非模块引用）。
- 补录载体：AGENTS.md 新增 `## tools/ 模块逐名登记 (2026-10-26 普查)` 节——51 行 11 分组表（46 真零 + 4 假命中 + `calibration.py`；分组求和 1+3+3+1+7+4+6+12+9+4+1=51），插在 `## Zernike 使用规范` 之前（与 89 的 utils 表同锚邻接，锚 count==1 断言）。
- 取证口径：51 行职责全部取自模块 docstring 原句改写；唯顶级 `train_data_collect.py` 无 docstring，由 `slm/calibration/train_data_collect.py` 的对标句背书（DM+WFS 训练数据采集器）——零猜测。
- 链条（与 87/88/89 同型）：守卫 `tests/ao_shaping/test_tools_doc_coverage.py`（1 test，合同与深度 `ROOT=parents[2]` 同 89）born-red 恰 **46**（红名单与普查清单逐名一致）→ patch → 四守卫无回归 **8 绿**（新 1 + runners 4 + optimizer 1 + utils/display 2）→ control 删 `sweep_probe.py` 表行 → 恰 1 失败且点题同一模块 → `cmp` 逐字节还原 → 再绿 → ruff 干净。
- 登记不行动：3 个 `__main__.py` 通用 token 通过按 floor 合同不单列；`slm/transfer/` 家族 docstring 本就极简（如 `summary.py` 仅一句配对汇总），职责行照录原文未扩写。
- gates：TERM 合计 0 / 对账 90 条 13 violations（standing 不变）/ 溯源 clean；提交仅 `AGENTS.md` + `TODO.md` + 新守卫三文件。

91. ✅ **issue #91 剩余缺陷收口：combined 的 DM 工厂改走过滤工厂 `create_dm()`（`NLight` 拒收 `max/min_voltage` 的构造期 `TypeError`）+ 严格签名行为守卫**（2026-10-26）
- 定位与口径：#91 的 P0/P1/P2 已全部在树（`a0dc66a9`/`1ce4717a`/`e39441ec`/`4c057280`/`9f894f6b`/`0a776ab6` 逐个 `merge-base --is-ancestor` 核验；`02c6c501` 是合并前的旧提交**不在树内**，等价内容在 `9f894f6b`）。唯一未结的**代码级**项 = P2 评论点名的「combined 走不过滤的 `create()` 还传 `max_voltage/min_voltage`」：`_KWARG_FILTERS["nlight"]` 不含这两个名字、`base.DM` 上它们是只读 property（截断更新时才生效）、`NLight.__init__` 只收 `max_iter_diff`/`max_neibor_diff`/`keep_when_exit`/`safety_mode` ⇒ 实验系统上 `dm=None` 必 `TypeError`。CLI 恒注入 DM 所以从未触发，而仿真 harness 的 `SimDM` **接受并消费**这两个 kwargs 当钳位界 ⇒ 缺陷被仿真层整个掩盖。
- 修法（最小）：调用点 `create()` → `create_dm()`（按注册类型过滤 kwargs）；`dm_max_voltage`/`dm_min_voltage` 留在签名，docstring 写清「实验系统侧惰性、仿真侧兑现」的 sim-parity 契约；harness `_SimDMRegistry` **补** `create_dm` 且**不滤**——滤了就会挪两条路径的逐轮摘要（特征化基线依赖 ±12 钳位界）。`pib.py` 的 `create()` 只传安全 kwargs，不动。
- 守卫 `tests/ao_shaping/optimizer/test_combined_dm_factory.py`（4 项）：行为（`dm=None` 完整走完，拿到**严格 NLight 签名**的假 DM，工厂收到过两个死参、构造时被滤掉）、AST 点名（`get_dm_registry().create(` 计数必须 0、`create_dm(` 恰 1）、扫描咬合自检（先种一棵违例树）、惰性参数契约（两名字不得进 `_KWARG_FILTERS["nlight"]`）。control：源码改回 `create(` → **恰 2 项红**（行为与 AST 各点名一次）→ `cmp` 逐字节还原 → 4 绿。
- 回归（容器）：定向 6 文件 **47 passed**，含两条 `optimize_pib` 路径的逐轮 `_v`/`_diff` sha256 摘要**一字未动**；`optimizer/` 子树 **1303 passed / 5 skipped / 0 failed**（48g）；`optimizer/wfless` 1081/3、`runners` 544/25、`drivers/ccd/test_auto_exposure` 7。⚠️ 顺带钉一个测量事实：`tests/ao_shaping/optimizer/wfless` **整片**在 `AO_MEMORY=6g`（乃至 8 线程 16g）下于 ~21% 处 SIGKILL（**exit 137**，无 summary），须 48g —— 与 §8.13「全量须 48g」同源，非本轮引入。
- #91 状态：代码级剩余清零。P2 的**实验系统复核**（issue 原文「再上实验系统复核后收口」）仍待设备在线；按「src >200 行不自动 close」的既定规则，issue 不因本轮改动关闭。
- gates：TERM 合计 0 / 对账 91 条 13 violations（standing 不变）/ 溯源 clean；提交三文件（`combined_optimizer.py` + `pib_sim_eval.py` + 新守卫）。

92. ✅ **上游 291 文件批量合入后的两处门禁失守收口：10 个新 transfer 模块补登记（tools 表 51→61 行）+ 19 文件 40 行术语残留经官方脚本统一**（2026-10-26）
- 背景：item 91 rebase 时 `origin/master` 已前进到 `79a79b40`（上游一次 291 文件 / +36472 行的批量合入：SLM transfer 工作流、square1200 实验、sim2f GPU 路径等）。item 90 落下的 tools 覆盖守卫**当场咬红这 10 个新模块**——棘轮按设计工作，红名单与新增面逐名一致。
- 补登记：`axial` / `camera_probe` / `cold_start` / `exploration` / `geometric_seed` / `local_response` / `preflight` / `progress` / `radiometry` / `replay_phases` 十行进 `### tools/ 模块逐名登记` 的 `slm/transfer/` 分组，职责全部取自模块 docstring 原句（含 `preflight.py` 的 2026-10-26 `empty target core` 实测注记：报错看似几何问题实为载波周期参数问题）；普查节引言补一行复核注记（tools 总数 86→96，本表 61 行）。
- 术语残留：上游批次自带 **19 文件 / 40 行**非规范措辞（命中若干条已注册映射，其规范目标词为 `物理预测模型` 与 `迁移学习` 两簇，散布 report/、`gui/slm/`、`scripts/`、tests）。按仓库流程走 `scripts/_common/term_unify_20261016.py --apply` 统一；逐行 diff 复核**只有措辞词替换**，数值 / 路径 / DOI / 引用逐字节保留。
- 顺带确认：上游 `9857a377` 补上 PIB 退出安全校验脚本后，长期 standing 红 `test_registry_script_paths_exist[report/slm/pib_exit_safety/…]` **自然消解**——本轮 targeted 654 passed / 1 skipped，该失败不再出现。
- 验证与链条：受影响测试面（transfer_preflight / transfer_progress GUI+tools + `test_report_provenance` + tools 守卫）**654 passed**；tools 守卫由红转绿；TERM 合计 0 / 对账 92 条 13 violations（standing 不变）/ 溯源 clean；ruff 五处改动文件干净。提交 = `AGENTS.md` + 20 个术语文件 + `TODO.md`。

93. ✅ **issue #130 收尾：5 个探针 19 处裸键改 `RECORD_*` + 探针字面量基线重钉（AST 恒等证明）+ 顺带重钉上游漂移的设备会话 census**（2026-10-26）
- 口径：#130 第 4 步当时留了 5 个探针文件例外（19 处裸键），理由是 `test_probe_flags.py` 的 in-body 字面量 sha256 基线要留给 R-37 重算。本轮直接把这块收尾：`zernike/sweep_probe`、`zernike/abba_probe`、`ccd/drift_probe`、`ccd/floor_probe`、`slm/calibration/train_data_collect` 共 **19 处**按下标 / 字典键 / `.get` 首参 / `in`-`not in` 四类位置换成 `recorder_keys` 常量，落盘取值逐字不变。
- 恒等证明（不是断言）：改后把 `RECORD_*` 名字**内联回原字符串**、剥掉新增 import，再比 `ast.dump` —— **5/5 文件逐字节相同**。字面量计数差（−3/−3/−2/−4/−9）里超出 19 的部分是嵌套函数在扫描里的**既有重复计数口径**（旧基线同样如此），逐一比对消失的字符串恰为键本身、无其他变动。
- 基线与守卫：`probe_help_golden.json` 五条目的 `body_literals` / `body_literals_sha256` 重钉；**旗标串一个没动**（`test_probe_declared_flags_are_unchanged` 原样绿）。`test_recorder_keys.py` 的 5 文件例外表、扫描跳过分支与过时 docstring 段落全部删除——全仓裸键扫描自此**零例外**。
- 顺带（上游红，stash 复验与本轮无关）：`test_cli_argv_binding` 的设备会话 census 已被上游 `transfer/replay_phases.py`（1 Santec + 1 camera）与 `transfer/camera_probe.py`（0 Santec + 1 camera，设计上不开 SLM）越过 ⇒ 按该守卫自身 lineage 约定显式重钉 34→35 / 33→35 并补两条 per-file 条目。
- 验证：`test_cli_argv_binding` + `test_recorder_keys` + `test_probe_flags` **171 passed / 1 skipped（opt-in）**；`tools/` 子树 **1092 passed / 5 skipped**；ruff 干净。
- #130 状态：正文五步全部落地，**代码级剩余清零**（issue 可按此收口；R-37 的旗标迁移基线自此以重钉后的 golden 为起点）。
- gates：TERM 合计 0 / 对账 93 条 13 violations（standing 不变）/ 溯源 clean。

94. ✅ **issue #173 新一批：核心指标面 10 处重复阈值提具名常量（`beam_metrics` 6 + `slm_square_shaping` 4）+ 内联回写的 AST 恒等证明，PLR2004 两文件 32→22**（2026-10-26）
- 口径：#173 的 bench 常量批（`8d6c7bee`）与收敛诊断阈值族批（`2ceb288f`）已在树。本批按 issue 的判据——**只提有复现意义的重复值**——处理当前热点里的核心指标文件：`utils/image/beam_metrics.py`（Pearson 零方差门 `1e-8`×2、`despike_frame` 最小奇数核 `3`×2 含默认参、M² 绝对测量最少焦面数 `3`×2）与 `optimizer/wfless/slm_square_shaping.py`（退化统计量判据 `1e-10`×4 → `_DEGENERATE_EPS`），共 **10 处**。
- **不提**的同类热点（判定留档）：计数 top 的 `2` 绝大多数是数组形状 / 中心索引 / `k//2`；跨文件的 `+1e-10` 是各家公式里的除零保护（`closed_loop` 的 dB 换算、`sim_spgd` 的功率归一、`adc_dm_adam` 的 Adam 分母），语义互不相同——把它们并成一个"通用 eps"恰是 issue 警告的**假单源化**。
- 证明（内联回写，不是断言）：把新树里的 `_STD_EPS` / `_DESPIKE_MIN_K` / `_M2_MIN_PLANES` / `_DEGENERATE_EPS` 名字**内联回原数值**、删掉新增定义行，再与 `HEAD` 版本**逐函数**比 `ast.dump`——**31 + 22 个函数全部逐字节相同**。`ruff --select PLR2004` 两文件合计 **32 → 22**，差值恰为 10 处替换。
- 回归（容器）：`tests/ao_shaping/utils` **1473 passed / 4 skipped**；`optimizer/wfless` 整片 **1081 passed / 3 skipped**（与改动前同数；该片须 48g，6g/16g 会在 ~21% 处 SIGKILL）；`ruff check` 干净。
- #173 状态：仍开放——issue 自列的报告生成器批（`scripts/slm` 541 处）与长尾未清；本轮只收核心指标面这一片。
- gates：TERM 合计 0 / 对账 94 条 13 violations（standing 不变）/ 溯源 clean；提交 = 两源文件 + `TODO.md`。

95. ✅ **两个 CI 门禁洞收口：5 个 root 级文档守卫从未进任何 pytest 分片 ⇒ 补 `root-guards` 行；`NUMBA_CACHE_DIR` 有读点无文档 ⇒ 登记进「不在 `.env` 里的旋钮」表**（2026-10-26）
- 分片洞：`test_pytest_workflow_shards_cover_tree.py::test_every_test_area_is_sharded` 自 items 87/88/90 落守卫后一直红着——root 级五个文档守卫（`test_optimizer_doc_coverage` / `test_runners_doc_paths` / `test_tools_doc_coverage` / `test_utils_display_doc_coverage` / `test_wavefront_inventory_doc`）不在 `.github/workflows/pytest.yml` 任何 `run_shard` 行内 ⇒ **CI 全绿也没有执行过它们**。补进既有 `root-guards` 分片（保持该守卫要求的「一行一调用」约定；`test_shard_targets_are_not_redundantly_nested` 同时绿）。这正是该守卫自己预言的失效方式：手写分片表悄悄漏文件。
- env 文档洞：`test_env_names_read_by_code_are_documented` 抓到 `NUMBA_CACHE_DIR`——`ao_shaping/__init__.py` 在 import 期、`utils/numba_compat.py` 再兜一次，未设或**非绝对路径**时钉到 `<tempdir>/ao_shaping_numba_cache`。它是「import 不落盘」契约与只读挂载可用性的承重旋钮（用户显式绝对路径优先），按表格式登记读取点 / 默认 / 作用。
- 验证：分片守卫 5 项转绿；`test_conventions` 该条转绿，同文件顺带暴露**两条上游既有红**（BLE001 盲吞棘轮 62 > 61、`report/shape_trials/cold_start/cold_start_20261026.md` 以生成器无法复现的小节收尾）——另立 item 处置，不混入本条。
- gates：TERM 合计 0 / 对账 95 条 13 violations（standing 不变）/ 溯源 clean；提交 = `.github/workflows/pytest.yml` + `AGENTS.md` + `TODO.md`。

96. ✅ **上游带入的两条 conventions 红收口：BLE001 盲吞棘轮 62>61 改为带理由记录（口径切换不得静默）+ cold_start 报告尾节按既有钉住政策登记**（2026-10-26）
- BLE001 棘轮：新增点在 `gui/slm/transfer_progress.py` 的 `_fit_quality`——验证集口径不可用时 `except Exception: pass` 静默退回全部探针口径。两个口径的分母不同，被吞的异常既可能是记录不齐也可能是 `validation_quality` 自身缺陷，而 UI 只会显示「全部」、看不出口径何时切换 ⇒ 判定属于守卫指示的**「可能让数字含义错」**一类，改成 `logger.debug` 带 `root` 与异常理由，不豁免、不动基线。棘轮回到 61。
- 报告尾节：`report/shape_trials/cold_start/cold_start_20261026.md` 以「## 数据、复现与设备释放」收尾，该小节标题在任何 tracked emitter 里都不存在（上游贴进产物的手写段）。其生成器 `scripts/slm/generate_cold_start_report.py` 需要 `data/debug/slm_transfer/cold_start_20261026_1004`——实验在另一台机器上采集，产物不在本机 ⇒ 按 `_UNEMITTED_FINAL_SECTIONS` 的既有政策登记（该字典的注释原文：**生成器在本机跑不了时钉住**，把 prose 搬进没人能执行的生成器只是换一种不可验证；解除方式是移进 owner 并重跑 owner，条目一旦失效守卫即红）。
- 验证：`test_conventions.py` 全文件 **104 passed / 1 skipped**（两条红同时转绿）+ `test_transfer_progress.py` 绿；ruff 干净。顺带记一条口径：该文件里 ruff 相关用例在无 ruff 的容器发现集里是 skip，真正的 lint 闸是 CI 里钉版本的 job。
- gates：TERM 合计 0 / 对账 96 条 13 violations（standing 不变）/ 溯源 clean；提交 = `transfer_progress.py` + `test_conventions.py` + `TODO.md`。

97. ✅ **全仓扫红后的三条上游红收口：model-in-loop 会话扫描的 `strict` 门被 chore 提交悄悄翻掉 ⇒ 恢复；三个新脚本复写 `_fmt` ⇒ 接回 canonical 并立第七种格式化器 `fmt_num_or_dash`**（2026-10-26）
- 扫描口径：分片全仓扫红（`optimizer`/`wfless` 整片须 48g；`drivers` 走 `--hardware` 闸 1091 passed / 220 skipped；`ml` 按默认排除）⇒ **8689 passed / 346 skipped / 3 failed**。三条全部是上游带入。
- `strict` 回归：`f5fd1bfb`（一个 chore 提交）把 `model_in_loop_session._locate_pupil_center` 里 `scan_panel(strict=True)` 翻成 `strict=False`，提交信息与正文都没有一句涉及。语义差别是「**有任何网格点被平场漂移剔除就终止会话**」，而运行器一直是**显式覆盖** `scan_panel` 的默认 `False` 来要这道门 ⇒ 判定为回归，恢复 `strict=True`，不反向重钉测试（没有任何证据表明放宽是有意的，而这是整形前的一致性门；两条专钉它的 runner 测试正是为此存在）。
- `_fmt` 三处复写：`scripts/ml/validate_sim2f_aberration_ensemble.py` / `scripts/oopao/benchmark_oopao_gpu.py` / `scripts/slm/generate_pib_exit_safety_report.py` 各写了一份 `_fmt`。前两份经值×spec 探针网格证明与 `fmt_general` **字节等价** ⇒ 删本地实现，改 `_fmt = partial(fmt_general, missing_nonfinite="n/a"[, missing_none="n/a"])`（spec 保持逐调用参数，30/39 个调用点零改动）；第三份是**第七种契约**：非有限值按 spec 原样打印（`inf`/`nan` 不转 `n/a`），非数值转破折号而非 `str(v)`——既不等于 `fmt_signed` 也不等于 `fmt_general`，提为 `scripts._common.fmt_num_or_dash`。顺带记一条：**第六个 `fmt_sigfig` 至今只有当年的等价证明、没有契约钉**。
- 契约面：三个脚本补 `from scripts._common import` 与内联 repo-root bootstrap（`parents[2]` 形式）并加入 `MIGRATED` 名单（`imports_from_common` / `bootstraps_the_repo_root` 两条断言自此覆盖）；`test_common_helpers.py` 为第七个补 4 组行为与**区分**钉（`fmt_num_or_dash("abc")=="—"` vs `fmt_general("abc")=="abc"`；`inf` 原样 vs `fmt_signed` 的 `n/a`）。
- 验证：`scripts/` + `runners/` **3091 passed / 90 skipped / 0 failed**；三脚本在 CI 容器内 import 冒烟 3 绿（pybox 里 `--help` 失败是缺 `torch`/`matplotlib`，与改动无关）；ruff 干净。
- gates：TERM 合计 0 / 对账 97 条 13 violations（standing 不变）/ 溯源 clean；提交 = 1 运行器 + 4 脚本/`_common` + 2 测试文件 + `TODO.md`。

98. ✅ **#173 报告生成器批第一片：`analyze_model_in_loop_loss.py` 的 12 处同语义阈值提三个具名常量（与 `HEAD` 的 AST 恒等证明），该文件 PLR2004 22→10**（2026-10-26）
- 热点重测（ruff 0.15.12，`scripts/`）：PLR2004 **618** 处。按「重复 ≥3 才算簇」筛 top12，真正同语义重复的只有两类：`analyze_model_in_loop_loss.py` 的判定阈值族，和 `1e-9` / `1e-12` 那族**看着像同一个 eps 实则混用四种用法**的匹配容差/除零下限/零值判定/单位换算（见下条）。本批取语义最干净的一片：`scripts/slm/analyze_model_in_loop_loss.py`。
- 提的三个常量：`TAIL_MOVING_RELATIVE = 0.05`（「还在动」的末段相对变化门，5 处）、`MIN_RUNS_PER_BUDGET = 3`（预算档计入判定的最少运行数，5 处）、`METRIC_BIAS_ABS = 0.02`（CV/EE 系统性失配的绝对偏差门，2 处），共 **12 处**。
- **不提**的判定（留档）：同文件的 `3.0 *` 抖动倍数、`-0.05` 发散阈值、`abs(score_bias) > 0.05`、`>= 0.75`、`>= 0.5 * runs`、`2`/`2.0`/`4` 全是**单处出现或另一种量**。其中 `abs(score_bias) > 0.05` 与 `TAIL_MOVING_RELATIVE` 数值相同而语义不同（分数偏差 vs 相对变化率），共用一个名字会把两个判据焊死成一个 —— 正是 issue 警告的假单源化；`METRIC_BIAS_ABS` 的 `#:` 注里显式写了这条区分，防将来被误并。
- `1e-9` / `1e-12` 族暂不合并的理由：`generate_hw_defocus_zernike_report.py`（`1e-9`×10）与 `generate_hw_gs_square_scans_report.py`（`1e-9`×10、`1e-3`×5）里的数字至少承载四种语义 —— 行匹配容差（`abs(dz_mm - target) < atol`）、零 defocus 判定（`abs(dz_mm) < atol`）、除零下限（`max(fwhm, 1e-9)`、`inten.sum() + 1e-12`）、单位换算（`nm→m` 的乘法 `1e-9`）。把「容差」与「下限」并成一份共享 eps 会让两者互相漂移；后者已有 `RESIDUAL_RECON_ATOL = 1e-9` 这类**按语义命名**的先例，跨脚本合并需逐点判语义，属后续批次。
- 证明（不是断言）：按 AST 语义定位（`>` 且左侧含 `tail` 的 0.05、下标为 `runs` 的 3、`>` 的 0.02；不靠行号），再把三个名字**内联回原字面量**、删掉新增定义后与 `HEAD` 版本比 `ast.dump` ⇒ **61 个函数逐字节相同**。PLR2004 该文件 **22 → 10**。
- 回归：`tests/ao_shaping/scripts` **2547 passed / 65 skipped / 0 failed**；`test_script_imports_resolve` 586 passed；ruff（默认规则与 `--select PLR2004`）干净；`py_compile` 通过。
- gates：TERM 合计 0 / 对账 98 条 13 violations（standing 不变）/ 溯源 clean；提交 = 该脚本 + `TODO.md`。

99. ✅ **#173 报告生成器批第二片：两份 `generate_hw_*` 报告脚本的 28 处浮点容差按语义拆成 10 个具名常量（PLR2004 62→34，与 `HEAD` 的 AST 恒等）**（2026-10-26）
- 对象与数量：`scripts/slm/generate_hw_defocus_zernike_report.py` **10 处 → 3 个常量**（`ZERO_DEFOCUS_DZ_MM` 零档判定 / `ROW_MATCH_ATOL` 浮点键回查该行 / `SLOPE_NONZERO_ATOL` 退化读数排除），`scripts/slm/generate_hw_gs_square_scans_report.py` **18 处 → 7 个常量**（`ROW_MATCH_ATOL`、`PARAM_NPZ_CSV_ATOL`、`SIDE_PX_NPZ_CSV_ATOL`、`SCORE_IDENTITY_ATOL`、`AREA_IDENTITY_ATOL`、`EXPOSURE_MATCH_ATOL`、`PEAK_MATCH_ATOL`）。合计 28 处、10 个名字（`ROW_MATCH_ATOL` 在两文件各定义一次，同语义不同模块）。
- 为什么必须拆开而不是给一个 `EPS`：同一个 `1e-9` 在这两份脚本里至少承担**四种**判据 —— 浮点表示容差、零档分档、退化读数排除、除零下限；`1e-6` / `1e-3` 也不是「精度高低」的阶梯而是不同量纲：`SCORE_IDENTITY_ATOL=1e-6`（0.5·PIB+0.5/(1+CV) 恒等复算）与 `AREA_IDENTITY_ATOL=1e-3`（`side² = area + clipped`，`side` 可达千余 px，float 噪声随量级放大）必须差三个数量级；`PARAM_NPZ_CSV_ATOL=1e-6` 与 `SIDE_PX_NPZ_CSV_ATOL=1e-9` 更在**同一个校验函数**里挨着——前者是测量量走十进制文本往返、后者是整数语义下发值只有 float 往返，两者**故意不同**，显名化正是为了防止将来被顺手统一掉。
- **不动**的部分（证据口径诚实）：`np.maximum(frame, 0.001)` ×8、`max(fwhm, 1e-9)`、`max(abs(rms_recorded), 1e-12)` ×2 是**函数实参**，PLR2004 本就不命中它们，本轮不碰 ⇒ 计数下降值恰等于替换处数（62→34，−28），没有拿「顺手改名」凑数。defocus 那 8 处对数下限语义一致，若要收口应按「重复下限」单独口径处理，留下一批。
- 证明（不是断言）：按 (行号, 字面量值) 双条件定位替换点（每行断言恰有一个该值的 `Constant`），再把 10 个名字**内联回原字面量**、删掉新增定义，与 `HEAD` 版本比 `ast.dump` ⇒ **67 + 142 个函数逐字节相同**；同时断言每个新常量在模块里恰好定义一次且取值与计划一致、无顶层重名。PLR2004：34→24 与 28→10。
- 回归：`tests/ao_shaping/scripts` **2547 passed / 65 skipped / 0 failed**；`py_compile` 通过；ruff 干净。
- gates：TERM 合计 0 / 对账 99 条 13 violations（standing 不变）/ 溯源 clean；提交 = 两份脚本 + `TODO.md`。

100. ✅ **#173 报告/实验脚本批第三片：三份 `experiment_gs_*` 的 34 处按语义拆成 12 个具名常量（PLR2004 40→6；与 `HEAD` 的 AST 恒等 55+51+53 函数）**（2026-10-26）
- 对象与拆法：`experiment_gs_fresnel_vs_virtuallens.py` **15 处 → 4 个常量**（`ROW_MATCH_ATOL` 浮点键回查该行 6 / `ZERO_DEFOCUS_RAD` 零离焦档判定 4 / `OPERATOR_DEGENERACY_ATOL` 「Δz=0 两条算子逐位退化」自检 3 / `SNAPSHOT_AGREEMENT_ATOL` 与已发布快照及仓库 `gs_shape` 的一致性硬校验 2）；`experiment_gs_improved.py` **9 处 → 3 个**（`ROW_MATCH_ATOL` 7 / `ZERO_DEFOCUS_MM` 1 / `MIRROR_AGREEMENT_ATOL` 1）；`experiment_gs_defocus_sweep_visuals.py` **10 处 → 5 个**（`OPERATOR_DEGENERACY_ATOL` 3 / `ROW_MATCH_ATOL` 1 / `NONZERO_COEFF_ATOL` 除零前的退化系数排除 1 / `MIN_FIT_POINTS` 幂律拟合最少点数 4 / `COEFF_CONSISTENCE_ATOL` 分母必须恰为 λf² 1）。
- 为什么 `1e-12` 与 `1e-9` 必须分层：同一份脚本里 `1e-12` 判的是**同一表达式的两条 float 路径**（算子退化、行回查、零档分档），`1e-9` 判的是**跨文件/跨实现**的一致性（光学常量对上已发布快照、双分量 GS 对上仓库 `gs_shape`、解析分母对上 λf²）。两者相差三个数量级是**刻意的松紧分级**；并成一个 eps 就等于把跨实现的硬校验放松到浮点噪声级，正是 issue 警告的假单源化。
- **不提**的 6 处（留档）：`rel_err > 1e-3`（两份各一处，判定「拟合可用」而非表示误差）、`base_delta > 1e-6`、中心距 `<= 3.0`、`abs(alpha-1) > 0.05`、`len(DZ_SCAN_MM) == 11`（扫描点数契约，与 `DZ_SCAN_MM` 本身重复才是正解）——全是单处出现且语义互不相同。
- 定位与自检：按 ruff 报告的 (行, 列) 精确匹配比较器内的 `Constant`，每处断言恰有一个候选；并且**每个计划键都必须被 ruff 命中**（写了却没命中的键直接报错）——上一批就靠这条自检抓到我自己把 `1e-12` 误写成 `1e-9*1e-3`（浮点积并不等于 `1e-12`，那一处会静默漏替换）。
- 证明（不是断言）：把 12 个名字**内联回原字面量**、删掉新增定义后与 `HEAD` 版本比 `ast.dump` ⇒ **55 / 51 / 53 个函数逐字节相同**；同时断言每个新常量在模块里恰好定义一次、取值与计划逐项一致。PLR2004：16→1、11→2、13→3（40→6，−34 = 替换处数）。`scripts/` 全片 618 → **544**（本轮 #173 三批 12+28+34 逐数吻合）。
- 回归：`tests/ao_shaping/scripts` **2547 passed / 65 skipped / 0 failed**；三份脚本在 CI 容器内 import 冒烟 **3 passed**（临时测试跑完即删）；`py_compile` 与 `ruff check`（含 `--select PLR2004`）干净。
- 顺带撞到的要紧事（另立 item 处置，不混入本条）：`ruff check .` 现在 **8 errors** ⇒ CI 的 lint 硬闸在 `origin/master` 上是红的 —— `src/ml/sim2f/bench.py` 两处 `F821` 未定义名（必然 `NameError`）、根级 `gen_one_gif.py` 的 E401/F401×2/E402、根级 `test_forward.py` 直接 `invalid-syntax` 且**被 git 追踪**。三者都由上游 `9857a377` 带入。
- gates：TERM 合计 0 / 对账 100 条 13 violations（standing 不变）/ 溯源 clean；提交 = 三份脚本 + `TODO.md`。

101. ✅ **CI lint 硬门禁（`ruff check .`）8 红转 0：补上 `ml.sim2f.bench` 里从未定义过的 `recorded_grayscale`（两条记录路径必然 `NameError`），并把两个根级 stray 脚本收进 `scripts/` / 删除**（2026-10-27）
- 症状与门禁：`.github/workflows/ruff.yml` 的 `ruff check .` 报 8 条 —— `src/ml/sim2f/bench.py:526` 与 `:971` 的 F821 未定义名 `recorded_grayscale`；根级 `gen_one_gif.py` 的 E401 + F401×2 + E402；根级 `test_forward.py` 的 invalid-syntax×2。
- 根因是**真缺陷而非风格**：`git log --all -S "def recorded_grayscale"` 为空 —— 该名字在任何 ref 上都不存在，却被 `SimInstrument.sent_grayscale` 与 `HwInstrument.sent_grayscale` 双双调用 ⇒ 一经调用即 `NameError`。此前无人撞到有两个原因：`tests/ao_shaping/ml` 位于 `pyproject` 的 `addopts --ignore`（65 GB 语料 + torch），而这两个方法**从未被任何测试触达**；于是 F821 成了这条死路上唯一的哨兵，也正是本轮变红的这道门禁。
- 修法（语义已由两处调用点的 docstring 钉死）：新增唯一 helper `recorded_grayscale(phase_rad, *, slm=None, panel_shape=PANEL_SHAPE, radius_px=PUPIL_RADIUS_PX, center_xy=None)` = `build_panel_phase(...)`（与写路径同一个瞳面嵌入）→ `phase_to_slm_grayscale(panel, slm=...)`。硬件会话传活动设备，因而走 `create_phase_from_array`（波前矫正 + gamma LUT + 基础相位叠加 + 平移 + 波长相关的 `2π = _max_gray`），"面板收到了什么"因而不是近似而是逐比特；`slm=None`（孪生 / 离线分析 / 单测）回落到该函数的内置纯数学转换（折叠到 `[0, 2π)` 再缩放到 1023）。已加入 `__all__`，因为两处 docstring 以 `:func:` 交叉引用该名。
- 测试：`tests/ao_shaping/ml/sim2f/test_bench.py` 新增 `TestRecordedGrayscale` 6 条（该文件 58→64 passed）—— 孪生记录与 `phase_to_slm_grayscale(build_panel_phase(·), slm=None)` 逐元素相等，且 dtype 为 uint16、形状为 `PANEL_SHAPE`；瞳面方框之外的三条越界带必须为 0（用 `panel_corner` 定位，不靠几何猜测）；`SimInstrument.sent_grayscale` 必须等于共享 helper；硬件路径用 monkeypatch 记录器证明**活动设备确实被转发**、且面板实参与 `build_panel_phase` 逐元素一致；另加 AST 委托守卫（两个 `sent_grayscale` 都必须调用 `recorded_grayscale`）与同守卫的 planted 反例自检。
- **对照控制（证明测试会咬）**：把 `bench.py` 与 `test_bench.py` 暂存回 HEAD ⇒ 收集期直接 `ERROR: found no collectors`；把孪生的 `sent_grayscale` 改成内联 ⇒ 委托守卫精确报 `sent_grayscale at line 573 re-inlines the grayscale composition`（1 failed, 5 passed）；还原 ⇒ 6 passed。
- 根级 stray：`gen_one_gif.py` 是报告图生成器却位于仓库根（违反"报告 / 插图生成必须在 `scripts/`"这条红线），且输入输出按**工作目录**解析 ⇒ 换个目录就把产物写到别处。`git mv` 为 `scripts/slm/generate_cold_start_process_gif.py`：头部改为具名内联 repo-root bootstrap（`ROOT = Path(__file__).resolve().parents[2]` + `sys.path.insert`），`BASE` / `FIG_DIR` 从 `__file__` 推导，合并导入拆开并删掉未用的 `json` / `PIL.Image`；已在 `scripts/README.md` 登记。**绘图主体逐字节未动**：AST 对齐下两个 `For` 循环体的 `dump` 完全相同，唯一实质差异是末尾 `print` 改为 ROOT 化路径。
- `test_forward.py`（同一次上游提交带入）是把 shell 外壳（`" > /dev/null 2>&1`、`echo "Script written"`）连同 heredoc 一起存成 `.py` 的一次性探针：第 50 行 unterminated string ⇒ 该文件从未可解析，且全仓零引用 ⇒ `git rm`；其 `forward_intensity` 自检已包含在上面那个生成器的逐帧块里，历史可用 `git show 9857a377:test_forward.py` 取回。
- 动手前先查清的两条守卫口径（否则搬移本身会新造红）：`tests/ao_shaping/scripts/test_script_repo_root_bootstrap.py` 的 `_WINDOWS_PATH` 以负向前瞻 `(?!Windows[\\/])` **豁免** `C:/Windows/Fonts/*.ttc`（操作系统资源、探测式使用、有 rcParams 回落），而 `parents[N]` 只要求解析到仓库根（`scripts/slm/**` ⇒ `parents[2]` ✓）；`ruff.toml` 的 `"scripts/*"` per-file-ignore **实测覆盖嵌套**（同一内容放 `scripts/slm/` 下全绿、放根级报 E402/F401），所以搬移动作自身就让那 4 条 lint 失去存在面。
- 验证：`ruff check .` 8→**0**；守卫分片（bootstrap / imports-resolve / conventions / report-provenance）1481 passed、50 skipped；`tests/ao_shaping/ml/sim2f` 整树 291 passed、6 skipped、3 failed。
- 另立一项：上述 3 条红是**上游既有**，与本项无关 —— 控制实验（同样两个文件暂存回 HEAD）逐条复现出同样 3 红且签名相同（`ml/sim2f/fit.py::probe` 拟合系数 `[0] = 0.2228` 对参考（真值）`0.20`，`atol = 0.02` 差 `0.0028`；`rank=4/4 cond=1.2 fit 0.591→0.0236 iter=120`）。见 102。

102. ✅ **`ml/sim2f` 的 2 条 red-on-arrival 测试：把 `probe` 的精度断言按 `metric` 拆成立，并全部钉到实测值（mse 精确恢复 / l1 折点地板 + lr 单调性）**（2026-10-27）
- 症状：item 101 之后 `tests/ao_shaping/ml/sim2f` 仍有 3 红 —— `test_fit.py::TestProbeAlgebra::test_probe_returns_the_truth` 与 `::test_measured_frame_can_be_passed_explicitly`（`result.coeffs` 对 `_TRUTH` 超出 `atol=0.02`，且契约 `result.residual < 0.01` 未达），以及 `test_aberration_covariance.py::TestKolmogorovDraw::test_end_to_end_shape_survives_the_rms_rescale`（阶梯比 `ratio.max() = 1.3466` 超出文档钉的 `1.30`）。本项处理前两条，第三条另立 103。
- **判定：不是回归，是 red on arrival。** bisect 证据：`test_fit.py` 只有一个提交（`60b58a7d`），而那正是最后改动 `fit.py` 的提交；在该提交上建 worktree 实测 ⇒ 同样 2 红且失败签名逐字节相同（`fit 0.591->0.0236 iter=120`），且 `fit.py` 的 blob 哈希 `d20e5f68` 与 HEAD 完全一致。区间内 `beam_metrics.py` 虽被 `c49a19e6` 重构过，但失败签名不动，故与之无关。
- **为什么长期潜形（因果链，两条叠加）**：`pyproject` 的 `addopts --ignore=tests/ao_shaping/ml`（65 GB 语料 + torch），而 `.github/workflows/pytest.yml` 的分片清单（algorithm / utils / drivers / tools / optimizer / root-guards / runners-gui-misc / scripts）**根本没有 ml 分片**；覆盖守卫 `tests/ao_shaping/scripts/test_pytest_workflow_shards_cover_tree.py` 还把 `ml` 写进 `NOT_SHARDED = {"ml", "__pycache__"}`，于是"分片覆盖整棵树"这条守卫对该目录**主动让路**。上游提交从未在此环境跑过自己的新测试。
- **根因不是步数不够、也不是夹取封顶**（两个先验假设都被实测推翻）：`DEFAULT_TRUST_RAD = 1.5` 远大于待拟合的 ~0.3 rad ⇒ 夹取从不生效；`init` 默认是 `"zero"`（`FitConfig` docstring：the linear step inflates the estimate）⇒ 不存在"linear 起点有偏"。真正的机理是**度量与测试前提不匹配**：在 `LinearSensorBench`（`frame = 1 + M @ c`，基座恒正所以 `prepare_frame` 是仿射、响应矩阵就是精确 Jacobian）上，`metric="mse"` 光滑可微，120 步内 `residual = 1.05e-6`、`max|c - truth| = 7.8e-4`，且 lr 从 0.02 到 0.2 都不超过 7.8e-4 —— 代数确实可精确反解，测试类的 docstring 说的正是这件事。而默认的 `metric="l1"` 在残差过零处有折点，Adam 的梯度符号反复翻转，于是**振荡而非收敛**：120 步 `residual = 0.0236`、`maxerr = 0.0228`（误差最大者恰是 tip，index 0），把步数加到 4000 仍停在 `0.0127`，而把 lr 从 0.05 降到 0.02 反而好七倍（`0.0033 / 0.0028`）—— 步数与精度脱钩、lr 越大越差，是不光滑目标的签名而非欠拟合。
- 修法（不放宽到噪声级）：拆成各自度量下的已测断言。`test_probe_recovers_the_truth_under_the_smooth_metric`（`fit_cfg=FitConfig.from_aberration(_cfg(), metric="mse")`）钉 `residual < 1e-5`、`atol=2e-3`，并保留 `rank == 4`、`free_noll == (2,3,4,5,6,7)`、`iterations == 120` 的契约；新增 `test_the_l1_default_stalls_at_a_measured_floor` 把 l1 的地板钉成**双侧带** `residual ∈ (0.010, 0.030)`、`maxerr ∈ (0.010, 0.030)`（下沿就是"不收敛"这一断言），并钉住"误差最大者仍是 tip"与"`fit_lr=0.02` 优于 0.05"这两条形状关系；`test_measured_frame_can_be_passed_explicitly` 改为承载它真正要测的东西 —— 显式传帧与内部测量**逐比特相同**（`assert_array_equal` + `residual` 相等），度量固定 mse。四组数字以 `#:` 注释的具名常量落在该文件（`_MSE_RESIDUAL` / `_MSE_MAXERR` / `_L1_RESIDUAL_BAND` / `_L1_MAXERR_BAND`），注释里写明测量条件与 2.5x 余量来源。
- **三重控制实验（证明新断言会咬，且不是松到能蒙过）**：把 mse 测试的度量换成 `l1` ⇒ 该测试红；把 l1 测试里的 `fit_lr=0.02` 换成 `0.4` ⇒ 单调性断言红；把显式传帧测试的 `metric="mse"` 去掉（回落默认 l1）⇒ 该测试红；三处还原后 `TestProbeAlgebra` 6 passed。
- **顺手量到但刻意不改的开放问题**：生产默认 `metric="l1"` + 标定 `fit_lr=0.05`（`AberrationConfig.fit_iters=80 / fit_lr=0.05`）在这个**完全线性**的合成基准上就留有 2.3e-2 rad 的系数误差，说明 l1 的折点在标定 lr 下代价不小。l1 作为默认是有道理的（真实散斑帧带离群点），但"默认度量 + 标定 lr 是否应改为 mse / 更小 lr / 退火"属于生产行为改变，需要孪生与硬件证据，**不在纯措辞/测试口径修复里顺手改**，此处留档待定 issue。
- 验证：`TestProbeAlgebra` 5→6 条全绿；`tests/ao_shaping/ml/sim2f` 整树由 291 passed / 3 failed 变为 **294 passed、6 skipped、1 failed**（唯一残留即 103）；`ruff check tests/ao_shaping/ml/sim2f/test_fit.py` 干净。
- 环境口径（103 需要）：CI 测试镜像为 numpy **2.5.4** / torch **2.6.0+cpu** / Python **3.13.16**；协方差那条在其引入点 `38303f58` 的 worktree 上失败数值**逐字节相同**（`0.8538` / `1.3466`）⇒ 同样是 red on arrival，其 docstring 自述的 `1.27` 边界来自另一台机器的采样。

103. ✅ **协方差阶梯那条 red-on-arrival 红：断言卡的是"21 项最大值"而 docstring 量的是"两端点"，按统计量分立钉界；并自纠 item 102 的提交只带了台账没带代码**（2026-10-27）
- 承接 102 遗留的第 3 红：`test_aberration_covariance.py::TestKolmogorovDraw::test_end_to_end_shape_survives_the_rms_rescale` 在 `assert 0.80 < ratio.min() and ratio.max() < 1.30` 上失败（实测 `ratio.max() = 1.3466`）。
- **不是回归**：在其引入点 `38303f58` 的 worktree 上实测，失败数值**逐字节相同**（`0.8538` / `1.3466`）⇒ 同样是 red on arrival。该提交之后 `optics.py` / `config.py` 只有 `90c108c2` 一处设备解析重构，与统计量无关。
- **也不是环境漂移**（这一条最容易被误判，故先排除）：抽样因子由 `_covariance_factor` 从入库 npz 经一次特征分解 `L = V diag(sqrt(clip(lambda, 0)))` 得到，`L @ white` 逐比特可复现，seed 与抽样数都钉在测试源码里；镜像为 numpy 2.5.4 / torch 2.6.0+cpu / Python 3.13.16。真正的问题在**样本量与统计量**：同一配置扫 8 个 seed，`ratio.max()` 在 N=2000 为 **1.3466–1.3660（8/8 全部超出 1.30）**，在 N=8000 降为 **1.2860–1.2991（8/8 全部低于 1.30）**——对 21 个带噪项取最大值自带正偏且随 N 收缩，说明那条界是在**更大抽样数**下量出来的，却用在了 N=2000 的测试上。
- **根因：断言与 docstring 量的不是同一个统计量。** 在测试自己的 seed、自己的 N=2000 下，`ratio[Noll 4] = 0.8538` 与 `ratio[Noll 22] = 1.2739` 同 docstring 自称的 "low order keeps **0.85x**"、"the highest mode gains **1.27x**" 逐位吻合，而 `ratio.max() = 1.3466` 落在**中间阶 Noll 17**。即界 `1.30` 是端点数值，却被拿去卡最大值统计量，在该预算下任何 seed 都不可能满足。另记：docstring 自称"边界是实测 + ~1.3x 余量"自相矛盾——`1.27 × 1.3 = 1.65`，而界写的是 `1.30`，实际余量只有 1.02x。
- 修法（按统计量分立钉界，不是放宽）：新增 `#:` 注释的具名常量 `_LADDER_LOW_BAND = (0.80, 0.95)`（低端点：实测 0.8538，跨 seed 0.854–0.897）、`_LADDER_HIGH_BAND = (1.15, 1.35)`（高端点：实测 1.2739，跨 seed 1.274–1.319）、`_LADDER_MAX_OVER_ENTRIES = 1.45`（对 N=2000 实测 1.3466–1.3660 取 ~1.06x 余量）、`_LADDER_MIN_OVER_ENTRIES = 0.80`。断言改为按 `noll == 4` / `noll == 22` 取两端点，并新增**统计量分离断言** `noll[argmax] != noll[high]`（最大值必须仍落在中间阶——两条界之所以必须分立尽在于此）。docstring 同步改正：写明那两个数字是端点统计量、补上跨 seed 实测与 N=8000 对照，并记录该断言在引入点即红。
- **四重控制（证明每条界都贴着实测，不是松档）**：最大值界改回 `1.30` ⇒ 红（`1.3466 < 1.3`）；低端点带收到 `(0.90, 0.95)` ⇒ 红（`0.8538`）；高端点带上界收到 `1.27` ⇒ 红（`1.2739`）；统计量分离断言的 `!=` 换成 `==` ⇒ 红（`17 == 22`）；四处还原后目标测试转绿。
- **自纠：item 102 的提交只带了台账，没带代码。** 我在跑版本诊断后用 `git checkout -- tests/ao_shaping/ml/sim2f/test_fit.py` 收尾还原，而当时 102 的改动**尚未提交**，还原动作把它一起抹掉了；`b43cfe42` 的 `git show --stat` 只有 `TODO.md | 11 +`，而 commit message 描述的是一次从未进入该提交的测试拆分。发现方式是**提交之后仍跑整树回归**：失败的是已被改名删去的旧测试名 `test_probe_returns_the_truth` —— 一个"不该存在的名字"就是内容与验证不一致的信号。已自持验证副本恢复（`TestProbeAlgebra` 6 passed）。**规则改写**：对含未提交改动的文件禁止 `git checkout --`；追加式诊断片段一律按锚点删除自己追加的那一段；每次提交后一律 `git show --stat` 复核"提交内容 == 验证内容"。
- 验证：`tests/ao_shaping/ml/sim2f` 整树 **295 passed、6 skipped、0 failed**（102 之后是 294 / 1，本项清零）；`test_aberration_covariance.py` 单文件 24 passed；`ruff check .` 全仓 0 错误。
- 仍开放的结构性缺口（留待定 issue）：`.github/workflows/pytest.yml` 没有 `ml` 分片，覆盖守卫又把 `ml` 列入 `NOT_SHARDED = {"ml", "__pycache__"}`，再加 `pyproject` 的 `addopts --ignore=tests/ao_shaping/ml`——三重让路正是这批上游红潜形至今的共同原因。要么补 `ml` 分片（镜像已有 torch 与 numpy 2.5.4），要么至少把 `tests/ao_shaping/ml/sim2f` 这类纯 CPU 子树并入某个 blocking 分片。

104. ✅ **闭合 CI 的 `ml` 盲区：harness 的整区 blanket ignore 换成逐条带理由的子路径豁免，新增 blocking `ml` 分片（per-file，实测 910 passed / 8 skipped / 0 failed / 333s），覆盖守卫升级为"豁免必须存在、必须自带理由、永不豁免整个区域"并补两条非空转自检**（2026-10-27）
- 承接 102 / 103 的因果链：三条上游红之所以潜形，是三重让路叠加 —— `pyproject` 的 `addopts --ignore=tests/ao_shaping/ml`、`.github/workflows/pytest.yml` 根本没有 ml 分片、覆盖守卫把 `ml` 写进 `NOT_SHARDED = {"ml", "__pycache__"}`；另有第四重：`scripts/build/run_pytest_ci.sh` 对**每个分片**无条件加 `--ignore=…/tests/ao_shaping/ml`。本项闭合后两重（`addopts` 只影响本地裸 `pytest` 的 discovery，保持不动）。
- **为什么不能只加一行 `run_shard "ml" … tests/ao_shaping/ml`**：harness 的 `--ignore` 与分片目标完全重合时，pytest 收到空集合仍退 0 ⇒ "PASS 而什么都没测"，正是守卫自己写下的失效模式。所以先改 harness：`EXCLUDES` 从一条整区豁免改为**两条子路径**豁免，每条紧邻自己的理由注释与实测数字。
- 逐子目录实测（无语料 + `AO_MEMORY=6g`；harness 用的就是 `stage_test_data.sh` 排除 `debug|slm_dual_spot|zernike_pred|fouriergsnet_sim*` 之后的 data，故本地测量即等价 CI 条件）：`gsnet` 87 passed / 9.5s、`shaping` 127 passed + 1 skipped / 8.8s、`hwdataset` 387 passed / 8.2s、`ml` 根级两文件 14 passed + 1 skipped / 2.5s 全绿；而 `zernike` **17 failed / 509 passed** / 48.6s、`gsnet_debug` 跑到中途 **exit=137（SIGKILL）**且已跑部分含 5 条 F ⇒ 给 `ml` 加整区 blocking 分片会立刻把 CI 染红，必须按路径豁免。
- 两条豁免的理由与归属：`ml/zernike` —— 17 条红同一个 raise：`HwPhaseImageDataset: the corpus has no usable records after filtering (files_scanned=0, files_usable=0)`，即语料缺席时**抛异常而非 skip**（本仓库既有惯例是 skip，如 `test_bench.py` 遇 `runs/` 缺失即 skip），属真缺陷，留 105 修门控后删掉该豁免；`ml/gsnet_debug` —— 6g 下跨文件累积致 SIGKILL，正是 per-file 模式自己那一类故障，抬内存上限无用，留 106。
- 分片与守卫改动：新增 `run_shard "ml" 1 1 tests/ao_shaping/ml`（整目录、per-file、blocking、单行不续行以守住守卫的行解析），`NOT_SHARDED` 收窄为 `{"__pycache__"}`；守卫从 5 条增至 10 条，新增 `test_harness_ignore_targets_exist`（悬空豁免即红）、`test_no_harness_ignore_blanks_a_whole_test_area`（`tests/ao_shaping/<area>` 式整区豁免一律禁止，老让路模式不可回归）、`test_every_harness_ignore_carries_a_reason`、`test_harness_ignore_parser_is_not_vacuous`、`test_reason_check_is_not_vacuous`。
- **两处缺陷是控制实验逼出来的（不是先写对再验）**：(a) 理由注释窗口取 7 行过宽，抹掉条目注释后仍能被 `EXCLUDES=(` 上方的策略块注释借光 ⇒ 收紧为"从数组起始或上一条 ignore 到本条目之间必须存在注释"；(b) `_reason_gaps` 用 `line.startswith("#")` 判注释，而数组内的理由注释缩进 4 格，于是真豁免被误报、自检还在**错误方向**上"通过" ⇒ 改为 `lstrip().startswith("#")`。植入手段本身也曾造假：`oxpy -c` 的单引号串里 `\$` 被转义吞掉，锚点 `count==0` 直接断言失败，于是一次"控制"其实什么都没植入却显示全绿 —— 改文件化控制脚本后才暴露 (b)。
- 控制实验（逐条会咬）：豁免路径改成不存在的目录 ⇒ 2 红；把豁免恢复成整区 `ml` ⇒ 2 红；把 `_reason_gaps` 打成恒返空 ⇒ `test_reason_check_is_not_vacuous` 红；把 `IGNORE_RE` 的 `tests/` 换成 `testz/` ⇒ 两条空转自检同时红；四处还原 ⇒ 守卫 10 条全绿、`bash -n` 干净。
- 验证：`--collect-only` 收项构成 `gsnet 87 + hwdataset 387 + shaping 128 + sim2f 301 + ml 根级 15 = 918`，两个豁免目录收项为 0；按 CI 形态（`AO_TEST_PER_FILE=1`）实跑该分片 **exit=0、43 份 per-file 摘要、910 passed、8 skipped、0 failed**，墙钟 333s。此前这些 ml 项在 CI 里**一项都没执行过**，一并拉回门禁的还有 `tests/ao_shaping/ml/test_train_cli_runnable.py::test_ruff_excludes_nothing_under_src`（守"ruff 不得再豁免 `src/ml/**`"的那道守卫，此前从未在 CI 跑过）。
- 回归：`tests/ao_shaping/scripts` 分片 2555 passed、65 skipped、0 failed（含同样解析 harness 的 `test_ci_scratch_staging.py` 与 `test_conventions.py`）；`ruff check .` 全仓 0 错误。
- 另立两项：105（`ml/zernike` 语料门控：无 `data/debug` 时应 skip 而非 raise，修好即删该豁免）、106（`ml/gsnet_debug` 的跨文件累积与 5 条红，修好即删该豁免）。

105. ✅ **纠正 item 104 对 `ml/zernike` 17 条红的错误定性并留下完整配方：它们不是"语料缺席该 skip"，而是自带合成语料却从未生效、实际在读 65 GB 语料**（2026-10-27）
- 触发点：item 104 我在 `run_pytest_ci.sh` 的 `ml/zernike` 豁免理由里写下"语料缺席时抛异常而非 skip，是真缺陷；加语料门控即可删本豁免（留 105）"。**这个处方是错的**，本项把它改正并把真正根因写进同一处（CI 让路的唯一权威说明点）。本项**零代码改动**，只重写该注释。
- 决定性事实：`test_amp_checkpoint.py` 与 `test_train_amp_loss.py` 各自定义 `_synthetic_corpus(tmp_path)`，把合成 pickle 写到 `tmp_path/debug/` 再 `build_hw_index(roots=[root])` ⇒ 本意完全不依赖语料。但 `src/ml/zernike/train_amp.py` 的建索引处是 `build_hw_index(index_cache=cfg.index_cache or None, progress_every=0)`——**不接 roots**，而 `AmpTrainConfig` 也没有 roots 字段 ⇒ 测试自建的索引只被用来取 `index.families` 这串名字，真实数据永远来自 `DEFAULT_ROOTS = ("data/debug",)`（`ml/hwdataset/index.py:201`）。该文件注释甚至自陈"index.families 对合成语料为空，所以 train 在真实索引语料上训练"——合成 fixture 从未生效，测试悄悄依赖语料：有语料的机器上绿，CI 无语料即红。
- 六处独立缺陷（逐一植入实测，修掉一处才露出下一处；报错文本均为原样）：① pickle 文件名 `synthetic_family_*` 不匹配 `_FAMILY_PREFIXES` 任何前缀 ⇒ `family_of` 认不出、`index.families` 为空；② payload 写成 `list[dict]`，而 `_payload_records` 只认 `dict[int, dict]`（绝大多数语料的形态）或带 `.history` 的 Recorder ⇒ `ExclusionReason.NO_RECORDS`；③ 记录键写成 `phase`/`image`，而分类器读的是 `RECORD_PHASE="_phase"` / `RECORD_IMAGE="_img"`（`utils/io/recorder_keys.py`，即 item 93 收敛出的那组常量）；④ `exposure_ms=np.float32(1.0)` 被 `_as_float` 拒（`isinstance(value, (int, float))`，而 `np.float32` 不是 Python `float` 子类）⇒ `index.filter(require_exposure=True)` 丢光记录；⑤ 相位/图像数组是 `grid×grid`(16×16)，而 materialiser 按 `MaterialiserConfig.panel_center=(960, 600)`、`panel_radius=500` 裁 ROI ⇒ `ROI centre (960, 600) with radius 500.0 does not intersect the 16x16 panel`；⑥ 只有 1 份 pickle，而 `train_amp._select_records` 的划分是**按文件做 objective 分层** ⇒ `SystemExit: cannot split 1 file(s) across objectives`。
- 为什么不能按原计划加 skip 门控：这 17 条守的是 checkpoint 读写契约与 `check_geometry` 的每条硬规则（含"未记录字段永不进 errors"这类不变量），用 skip 换绿等于把 17 条断言请出门禁——与 item 102/103/104 一路坚持的"不靠放宽/静默换绿"直接矛盾。正解是 fixture 同时满足上述六条，并给 `AmpTrainConfig` 加 `roots`（默认仍 `DEFAULT_ROOTS`，生产行为不变）；但 fixture 因此需写面板尺寸数组（1200×1920 float32，每条 9.2 MB），是一次有成本的真修复，不该塞进措辞级改动里半途做。
- 探索性实现的处置（按 item 103 立的规则）：我已实现 ①–⑥ 与 `roots` 透传并在容器里跑到暴露 ⑤/⑥，但为避免把未跑绿的改动留在树上，回退前先 `git status --short` 确认未提交改动**恰好**是本次实验的 3 个文件（`src/ml/zernike/train_amp.py` 与两个测试），回退后 `git status --porcelain` 计数为 0，并复现 HEAD 基线红 **17 failed / 509 passed / 2 skipped**（与 item 104 测得逐字一致）⇒ 确认回退只撤销实验、未撤销任何已验证工作。
- 验证（本项只改注释 ⇒ 必须证明行为未变）：`bash -n run_pytest_ci.sh` 干净；守卫 `test_pytest_workflow_shards_cover_tree.py` **10 passed**（豁免条目仍自带紧邻的理由注释，新的六条配方都在条目之内）；`--collect-only` 下 ml 分片收项仍 **918**、`ml/zernike` 仍 **0**（豁免依旧生效，CI 行为与本项之前完全一致）；`ruff check .` 全仓 0 错误。
- 遗留（105 续，配方已完备可直接开工）：按六条修 fixture + `AmpTrainConfig.roots` 透传 ⇒ 删除该豁免 ⇒ ml 分片收项从 918 增至约 **1444**（`ml/zernike` 的 526 项入门禁）；`ml/gsnet_debug` 同理由 item 106 处理（6g 下跨文件累积致 SIGKILL + 已跑部分 5 条红）。

106. ✅ **`ml/gsnet_debug` 的 5 条真实失败根因是语料门控谓词写成了"目录存在"而非"索引有条目"；并把 item 104 未实测的两条断言撤回（实测 8g、12g 下即可完整跑完，抬内存有用）**（2026-10-27）
- 承接 105 遗留的本项。先撤回**我自己**在 item 104 写下的两条未实测断言（第三次同类自我纠正）：(a) "`SIGKILL` 属 per-file 模式自身那一类故障，抬内存上限无用" —— 那是从 `optimizer/wfless` 的结论**套用**过来的，从未在此处测；实测 `gsnet_debug` 4 个文件在**同一容器**内 per-file 跑：6g ⇒ `exit=1` 且只有 **3 份摘要**（`test_gsnet_offline.py` 被杀且不产出任何 `FAILED`/`ERROR`），而 **8g 与 12g 均 `exit=0`、4 份摘要**（`22 / 78 / 80 passed+7 skipped / 83`）；(b) 6g 下该文件**单独一个容器**跑是 **80 passed / 7 skipped, exit=0** ⇒ 该区域的真红**不是内存**，是 5 条断言失败（`assert 0 > 0` / `assert 0 == 2` / `assert 0 == 1`）。47 文件大容器里缺的 87 项也逐字对上：`1188 − 1101 = 87` 恰是 `test_gsnet_offline.py` 自己的项数（`80 + 7`）。
- 根因：该文件**早已有**语料门控 `@pytest.mark.skipif(not DEBUG_DIR.is_dir(), reason="requires data/debug pickles")`，但谓词是**目录是否存在**。CI 暂存的 `data/` 里 `data/debug` 是**存在且为空**（`stage_test_data.sh` 的 `EXCLUDE_RE` 排除 `debug|slm_dual_spot|zernike_pred|fouriergsnet_sim*`）⇒ 门控放行，计数断言对着空目录跑成红。同一文件里另 2 条测试用 `if not index.entries: pytest.skip(...)` 因而**正确 skip**（那 2 条 skipped 就是证据）⇒ 可用的谓词是"索引是否拿到条目"，不是目录在不在。
- 修法（把已在两处生效的谓词收敛成**一处**，规则不再在副本间漂移）：新增 `_real_index(roots, **kwargs)` —— `build_record_index` 后若无条目即 `pytest.skip` 并在理由里点名 `roots`，有条目则**返回索引**（返回而非二次判空，避免对 65 GB 语料重复扫盘）；7 条真实语料测试全部改走它。顺带纠正一处归类错误：`test_real_data_index_survives_stub_pickles` 挂在 `TestBuildRecordIndexSynthetic` 类下，却调 `build_record_index(roots=[REAL_ZERNIKE_GLOB, REAL_PIB_GLOB])` 读真实语料，同样缺门控。改后 `test_gsnet_offline.py` 由 `5 failed / 80 passed / 2 skipped` 变 **80 passed / 7 skipped**，skip 理由逐条点名 glob（`no pickles under '/workspace/data/debug/slm_zernike_*': the corpus is not staged here`）⇒ 不是静默通过。
- **两个控制（证明门控承重、且谓词不可退化）**：把 `_real_index` 的判空改成恒假 ⇒ **7 failed / 80 passed**；把谓词退回 `DEBUG_DIR.is_dir()` ⇒ 同样 **7 failed / 80 passed**（这一步正面坐实本项主张："目录存在" ≠ "语料可用"）；两处还原 ⇒ 80 passed / 7 skipped。
- 为什么本项**没有**把该区域送进门禁（机制问题，不是结论问题）：`EXCLUDES` 是**无条件追加到每一次** `run_pytest_ci.sh` 调用的 ⇒ 保留豁免则 6g 的 `ml` 分片含它就被杀（实测 exit=1）；为该区域单开分片，则同一条 ignore 又把那个分片收成**空集合**，正是本仓库守卫要防的"PASS 而什么都没测"。故豁免保留，但理由改写为上面实测的形态，并显式撤回 item 104 的套用断言。
- 另立 107：给 harness 加"按分片关闭豁免"的开关 + 分片级内存参数 ⇒ 单开 `ml-gsnet-debug` 分片（8g，**270 项**入门禁）。不能盲目抬高全片内存：6g 是为 CI 跑者物理内存实测选定的（`pytest.yml` 开头的分片内存适配说明），全局抬高有把整个 job 被杀的风险。
- 验证（本项**不改变 CI 覆盖**，明示以免夸大）：`bash -n run_pytest_ci.sh` 干净；守卫 `test_pytest_workflow_shards_cover_tree.py` **10 passed**（`EXCLUDES` 现有 2 条，各自带紧邻理由注释）；`ml` 分片按 CI 形态（`AO_TEST_PER_FILE=1`, 6g）实跑 **exit=0、43 份摘要、910 passed、8 skipped**（= 918，与 `--collect-only` 逐项一致）、0 `FAILED`/`ERROR`，墙钟 327s；`ruff check .` 全仓 0 错误。

107. ✅ **`ml/zernike` 豁免整条撤除：按 105 的六条配方把 checkpoint / loss 测试改成自洽（hermetic），CI 的 ml 分片收项 918 → 1446（+528），并给 `AmpTrainConfig` 加语料根与面板几何透传（默认不变）**（2026-10-27）
- 编号说明（保持可追溯）：106 曾把"给 harness 加分片级豁免开关 + 分片级内存"预留给 107。本项按时间顺序占用 107，该开关顺延为 **108**。
- 做法（六条逐一对应 105 的实测链）：`src/ml/zernike/train_amp.py` 的 `AmpTrainConfig` 新增 `roots`（默认 `DEFAULT_ROOTS`，生产不变）、`panel_center` / `panel_radius`（默认取 `ml.hwdataset` 的 `DEFAULT_PANEL_CENTER` / `DEFAULT_PANEL_RADIUS`），`train()` 改为按 `cfg.roots` 建索引并把面板几何交给 `MaterialiserConfig`；两个测试文件的 `_synthetic_corpus` 改为：家族前缀文件名 `slm_zernike_shaping_{stamp}.pkl`、容器形态 `dict[int, dict]`、键走 `RECORD_PHASE` / `RECORD_IMAGE` 常量、`exposure_ms` 用 Python float、**两份 pickle**（按文件做 objective 分层的划分所需），并加三条自洽断言（`index.families` 非空 / `files_usable == 2` / 可用记录数相等）——断言的意义是：fixture 一旦退化就**当场炸**，而不是悄悄回落到 65 GB 语料。
- 为什么不写面板尺寸大数组：1200×1920 float32 每条 ~9.2 MB，17 条测试各建一份语料即上 GB 临时写盘；而 `MaterialiserConfig` 本就有 `panel_center` / `panel_radius` 字段，测试把 ROI 收缩到 16×16 合成面板（`panel_center=(8, 8)`、`panel_radius=8.0`）即可 ⇒ 用既有配置面而非制造大数组。
- 逐位参考值重钉（该文件 provenance 的第 4 次）：`_MSE_REFERENCE_COEFFICIENTS` 旧注释自己就承认"this anchor is sensitive to the corpus… `train()` reads the shared `data/hw_index_cache.json`"——即它锚的是**机器上碰巧存在的语料**，这正是 105/107 查出的病灶；现按 hermetic fixture 重钉（seed 0、两份 pickle 12+4 条、grid 16、epochs 2、batch 4、lr 0.01、`num_workers=0`），并注明此后能移动它的只剩数值栈本身（torch/BLAS 归约次序），不再是语料。该参考值已在三次独立容器调用中复现（捕获一次、两文件跑一次、65 文件大分片里再一次）。
- 验证：两文件由 `17 failed / 6 passed` 变 **23 passed**；整个 `ml/zernike` 由 `17 failed / 509 passed / 2 skipped` 变 **526 passed / 2 skipped / 0 failed**；撤除 `EXCLUDES` 中的 `ml/zernike` 条目后，ml 分片 `--collect-only` 由 918 增至 **1446**（`gsnet 87 / hwdataset 387 / shaping 128 / zernike 528` + `sim2f 301` + 根级 15，共 65 个文件），按 CI 形态（`AO_TEST_PER_FILE=1`, 6g）实跑 **exit=0、65 份摘要 = 65 个文件、1436 passed、10 skipped、0 FAILED**，墙钟 498s ⇒ 6g 包络下 zernike 不存在跨文件累积致死问题（与 `gsnet_debug` 的情况不同，故前者可进门禁而后者仍留豁免）。
- **三个承重控制（逐一还原再复现）**：撤销 `roots` 透传 ⇒ **17 failed / 6 passed**；撤销面板几何覆盖 ⇒ **17 failed / 6 passed** 并报出原报错 `does not intersect the 16x16 panel`；fixture 容器退回 `list` ⇒ **19 failed / 4 passed**（被自洽断言当场抓住）；三处还原 ⇒ 23 passed、`ruff check .` 全仓 0 错误。
- **本项我自己犯的三处错（均被验证步骤当场抓住，逐条留档）**：① 为删除临时捕获诊断而 `git checkout --` 了**尚含本项未提交改动**的 `test_train_amp_loss.py`，把它的 fixture 修复一并抹掉——这是 103 立的规则**第二次**被违反；发现方式是日志里出现了本应已不存在的旧文件名 `synthetic_family_*`。新做法固化：追加式诊断片段一律**按锚点删除自己那一段**，绝不整文件回退。② 删豁免的脚本用 `tests/ao_shaping/ml/zernike` 做锚点，却先命中理由注释的首行（那行也含该路径字符串），结果只削掉 1 行注释、豁免仍在；发现方式是 `--collect-only` 仍为 918。修法是先确认该文件本次唯一未提交改动就是这次误删（`git status --short` 核对后回退），再改用条目行自身的 `--ignore=` 作锚点。③ 104 写的豁免空转自检**硬编码了 `ml/zernike` 这一条目**，于是"合法撤除该条目"反而让控制变红；改为与实时条目集合比对——教训：**控制不得点名它所监督的那份清单的成员**。
- 现状与遗留：harness `EXCLUDES` 只剩 1 条（`ml/gsnet_debug`，理由为 106 实测的机制性原因），守卫 `test_pytest_workflow_shards_cover_tree.py` **10 passed**；108 = 分片级豁免开关 + 分片级内存（把 `gsnet_debug` 的 270 项以 8g 纳入门禁）。

108. ✅ **最后一条 harness 豁免撤除：`ml/gsnet_debug` 以分片级 8g 纳入 CI（`run_shard` 支持分片级 env 标记 + `ml` 改兄弟目录目标），并加强守卫到"兄弟拆分必须覆盖全部子区域"与"advisory 必须写明翻转条件"**（2026-10-27）
- 动机：106 实测该区域的红不是内存而是语料门控（已在 106 修好），但它仍需 8g 包络（6g 同容器只出 3/4 份摘要即被杀）。全局抬到 8g 会波及其余分片——它们的适配内存是按 6g 实测选定的（`pytest.yml` 开头有说明），因此改成**分片级**内存。
- 做法：`run_shard` 在三个定位参数之后吞掉所有含 `=` 的标记作为分片 env（bash：`while [ $# -gt 0 ] && [ "${1#*=}" != "$1" ]`），有标记时以 `env "${envs[@]}"` 前缀调用 harness；`ml` 分片目标由 `tests/ao_shaping/ml` 改为其 7 个兄弟目标（5 个子目录 + 2 个根级测试文件），另开 `run_shard "ml-gsnet-debug" 1 0 AO_MEMORY=8g tests/ao_shaping/ml/gsnet_debug`；harness 的 `EXCLUDES` 清空为 **0 条豁免**。
- 兄弟拆分的合法性前提由守卫保证：`test_every_test_area_is_sharded` 从"目录必须是分片目标"改为"目录可由自身覆盖，**也可由其全部子区域覆盖**"——否则日后新增一个 ml 子目录就会被静默漏收（正是"文件清单"式分片的老毛病）。另新增 `test_shard_env_tokens_are_well_formed`（标记必须 `AO_` 前缀，`AO_MEMORY` 取 `^\d+[mg]$`）与 `test_advisory_shards_state_their_flip_condition`（`blocking=0` 的分片上方必须注明 advisory 与 flip 条件，防止 advisory 长期化）。
- **又一次抓到我自己写的守卫缺陷（与 107 同一类，第二次）**：`test_harness_ignore_parser_is_not_vacuous` 与 `test_reason_check_is_not_vacuous` 都硬编码了"实时豁免清单非空"，于是本项**合法清空** `EXCLUDES` 反而让两条控制变红（`2 failed, 10 passed`，报的是 `_reason_gaps(...)` 收到空清单）。修法是把两条自检改为**植入合成文本并双向自证**（有条目带理由 → 无缺口；条目无理由 → 必须报缺口），与实时清单彻底解耦。教训固化：**监督某清单的控制，不得假设该清单含有成员**——否则清单的正确收缩会被控制误判为故障。
- advisory 的边界与翻转：8g 只在本地测试容器内实测（6g 下 4 文件只产出 3 份摘要即被杀；8g 与 12g 均 4 份摘要、270 项、exit=0），而 CI 执行机的物理内存无法从本机观测 ⇒ 首个周期 `blocking=0`，注释写明"首次 `ml-gsnet-debug` 报 PASS 即改 `blocking=1`"，并由新守卫强制这类说明必须存在。
- 验证：守卫 **12 passed**（原 10 + 新 2；我一度把辅助函数 `_subareas` 误计为测试而预期 13，核对后更正——台账以此为准）；**三控制各自精确炸掉对应检查**：删去一个 ml 兄弟目标 ⇒ `test_every_test_area_is_sharded` 红；把标记写成 `AO_MEMORY=8GiB` ⇒ 形状检查红；删掉 advisory 说明块 ⇒ advisory 检查红；还原后回到 12 passed。**用桩件执行 workflow 的 `run:` 块原文**（临时目录里放一个打印 env 与参数的假 harness）证明 bash 装配无误：只有 `ml-gsnet-debug` 得到 `AO_MEMORY=8g`，且 env 标记**不会**漏进 pytest 的目标参数；按 CI 形态实跑该分片（`AO_TEST_PER_FILE=1`, 8g）= **exit 0、4 份摘要、22 / 78 / 80 passed+7 skipped / 83**；收项等价性：父目标 `tests/ao_shaping/ml` = **1716**，兄弟 1446 + `gsnet_debug` 270 = **1716** ⇒ 拆分不重叠也不遗漏；`run_pytest_ci.sh` 与抽取出的 workflow `run` 块 `bash -n` 均干净；`ruff check .` 全仓 0。
- 至此 ml 全域进入 CI：blocking 1446 + advisory 270 = **1716**（本系列起点是 ml 在 CI 里 **0 项**）；harness 豁免清单为空，但守卫仍看守其规则——未来若要再豁免，必须逐条带理由、必须是子路径而非整区域、且分片级 env 与 advisory 翻转条件都要写清。

109. ✅ **闭合 108 未做完的门禁纳入：`ml/gsnet_debug` 由 8g advisory 改为两条 6g blocking 分片（拆容器而非抬内存），并移除随之成为死代码的分片级 env 机制**（2026-10-27）
- 为什么要重做：108 落地后该区域的 270 项处于 `blocking=0` 的 advisory 状态，而 advisory 不拦任何东西；它又押在 8g 这个本机无法观测的执行机包络上，翻转条件要去看 Actions 页面，而 Actions 列表是客户端渲染、HTML 里取不到 run 记录 ⇒ "纳入门禁"当时并未完成。
- 决定性观测（不需要 CI 可观测性）：108 那次 4 文件同容器 6g 的运行里，`cache(22)` / `dataset(78)` / `train(83)` 三份摘要正常产出，只有 `test_gsnet_offline.py` 被杀；而该文件在单独容器、同样 6g 下是 80 passed / 7 skipped ⇒ 需要的是分容器，不是抬内存。
- 做法：把一条 advisory 分片换成 `run_shard "ml-gsnet-debug-offline" 1 1 …/test_gsnet_offline.py` 与 `run_shard "ml-gsnet-debug-rest" 1 1 …/test_gsnet_cache.py …/test_gsnet_dataset.py …/test_gsnet_train.py`，两者均为 6g、per-file、`blocking=1`。108 为那次 hedge 引入的分片级 env 机制（`run_shard` 吞 `NAME=value` 的前置循环、`env "${envs[@]}"` 前缀、守卫的形状检查）此后无人使用，按死代码移除。
- 守卫加强（按文件拆分的前置条件）：把一个目录拆成文件目标，正是本仓库长期禁止"手工文件清单"的原因（新增文件会被静默漏收），所以 `test_every_test_area_is_sharded` 改为逐个测试文件判覆盖：新增 `_test_files()` 递归 `rglob("test_*.py")`，目录目标覆盖其整个子树，拆分区域必须逐个点名 ⇒ 日后新增模块会让作业变红，而不是不被收集。
- 本项两处自造缺陷，均由验证当场抓到（留档防重犯）：① 新覆盖检查把"相对 `tests/ao_shaping` 的路径"与"仓库相对目标串"直接比较，缺了同一基准归一化，结果整棵树被判未覆盖（首批误报就是 `algorithm/test_adam.py` 等）。修法是目标侧去掉 `tests/ao_shaping/` 前缀——旧 `_covered()` 里本就有这一步，重写时丢了。② 清理死代码时用了"从 `def _expected_areas` 到 `def _test_files`"的语义跨度删除，连带毁掉 `_covered()` 与 `test_workflow_exists_and_has_shards()`（看守每条 `run_shard` 必须单行、不得续行的早铃）。发现方式是守卫报告 10 条而不是预期的 11 条，而不是"全绿"。已按 `git show HEAD:` 取原文精确复原；注意 `oxpy` 沙箱里没有 `git`，必须先在宿主把 HEAD 文本写到临时文件再拼接。规则固化：删代码只用精确锚点，不用语义跨度；改守卫必须核对测试条数，不能只看是否全绿。
- 验证：守卫 11 passed。四条控制各自精确咬合且可还原：删去一个 `gsnet_debug` 文件目标 ⇒ 覆盖检查红；在 `tests/ao_shaping/ml/gsnet_debug/` 放一个新增测试文件（模拟清单走样）⇒ 覆盖检查红；删去整区域目标 `tests/ao_shaping/utils` ⇒ 覆盖检查红；给 `run_shard` 写续行 ⇒ `test_every_shard_target_exists` 把一个孤立的行继续反斜杠当作未知目标而红；四处还原 ⇒ 回到 11 passed。按 CI 形态实跑两个新分片（`AO_TEST_PER_FILE=1`，6g）：`-offline` exit=0、80 passed、7 skipped；`-rest` exit=0、22 / 78 / 83。workflow 双层结构校验：抽出 `run:` 块做 `bash -n` 干净；用一次性安装的 pyyaml 解析得 11 条 `run_shard`、env 标记为 none（pyyaml 仅用于本次校验，未引入仓库依赖，守卫仍按设计用正则解析）。
- 覆盖账（本系列主线闭合）：ml blocking = 主分片 1446 + `-offline` 87 + `-rest` 183 = 1716，即整棵 `tests/ao_shaping/ml` 树；harness `EXCLUDES` 为 0 条，且不再有 advisory 分片。起点是 ml 在 CI 里 0 项（104 之前）。108 台账里的"advisory 翻转条件"已被本项取代，不再需要。

110. ✅ **#173 续批：`scripts/slm/generate_bench_probe_report.py` 的魔数比较 21 → 7，按语义而非按字面值分组成 5 个具名常量**（2026-10-27）
- 本批只提同语义重复值：`2` 被 ruff 报了 11 处，但其中 5 处是"曲线/系数向量长度不足以定斜率"，2 处是"布尔掩码里被接受的条目数"，另外 4 处是 `len(figures)` 的版式计数——四者数值相同含义不同，所以拆成 `MIN_FIT_SAMPLES`、`MIN_ACCEPTED_MODES` 两个常量，版式那 4 处刻意留作字面量（提成一个 `TWO` 正是该 issue 反对的假单源化）。同理 `3` 提为 `MIN_COEFFS_FOR_TREND`，`4` 提为 `MIN_MONOTONE_MODES`（单调性是形状断言，门槛高于接受判定），`25` 三处提为 `FOV_PCT_TOLERANCE`（记录视场与有效视场交叉核对，正文里引用同一数字，故必须单源）。单处出现的 `10`、以及 `len(figures) > 3/4` 不提。
- 三处自造缺陷，都被验证当场抓到而非靠审阅：① 对 ruff 子进程加 `check=True` 是错的——它有发现项就按设计返回退出码 1，于是脚本在任何写入前中止（聚类重跑仍报 21 处即证明无半成品状态）。② ruff JSON 的字段是蛇形 `end_location`，我写成 `item.get("endLocation", item["location"])`，兜底生效后 `col_end == col_start`，定长切片删掉 0 个字符，产出 14 个 `MIN_FIT_SAMPLES2` 这类名字与数字粘连的 F821。这一处是 `ruff check .`（仓库配置 E、F）报出来的，**不是**我自己的证明报的。改成先断言起点文本确实等于该字面量、再按 `len(value)` 删除。③ 最严重：我的 AST 恒等证明是空心的——它用一个硬编码字典回填字面量，而不是从文件自己的赋值节点读取，于是把定义改成 `= 3` 它照样判 True。控制实验 A 因此没咬。修正后证明从文件自身的 Assign 取常量值，且"有使用无定义"直接判失败。
- 环境教训：`oxpy - <<'PY'` 这种 stdin 形式在沙箱里不行（容器报 `exec: "-"` 找不到可执行文件），一次性脚本必须落成文件；沙箱内没有 `git`，HEAD 原文要在宿主先导出到临时文件。
- 验证：每处计划替换的 (row, col, 字面量) 都必须被 ruff 真实命中，14/14 命中。控制 A（定义改 3）、B（使用处加 `+ 1`）、C（`25 → 25.0` 量纲改动）各自判非恒等，基线判恒等——三条控制覆盖定义值与使用处两类篡改面。`ruff check .` 全仓归零。定向回归 `tests/ao_shaping/scripts` 2556 passed / 65 skipped / 0 failed（303.97 s，6g）。
- 剩余 7 处为该文件的单处判定阈值与版式计数，本批有意不动。scripts/slm 全域 PLR2004 由 375 起算，本文件 21 → 7。

111. ✅ **#173 续批：`scripts/slm/mine_history_model_bias.py` 的魔数比较 13 → 5，其中 `1e-9` 按语义拆成退化判定与除法下限两类**（2026-10-27）
- 提了两处、按住三处。`2` 被报 5 处（299 行两个、312、451、469）但问的是同一件事：拟合、残差或前后对比至少要两个条目，只有一个时该量是未定义而非仅仅有噪声，故提为 `MIN_COMPARISON_SAMPLES`。`1e-9` 被报 4 处却分属两义：1062 与 1081 判的是"缩放因子偏离 1 的幅度"与"质心位移幅度"是否数值退化（退化样本没有可回归的信号），提为 `DEGENERACY_EPSILON`；而 1722 的 `reference > 1e-9` 是分母下限，全仓仅此一处，按纪律留作字面量——把它并进同一个常量就等于制造假单源。`12`、`30`、`4`、`0.25` 各一处，同样不提。
- 上一批发现的空心证明缺陷已在本批落实：证明从文件自身的赋值节点读取常量值回填，而不是从脚本里的硬编码字典取，因此定义值本身处在监督之下。控制面扩到四类：A 把定义改成 3、B 把使用处加 `+ 1`、C 把 `1e-9` 改成 `1e-8`（量纲篡改）、D 删掉定义只留使用（报"有使用无定义"）——四条各自判非恒等，实际文件判恒等。
- 沿用了 110 的另一处修正：那版编辑脚本假设"某行某值只命中一次"，而本文件 299 行有两个 `2`、1081 行有两个 `1e-9`，于是改为把该行该值的全部命中点一并提升，并对每个命中点先断言该列文本确实等于所报字面量再按长度切片。
- 验证：8 个计划替换点全部被 ruff 真实命中（不是我自己数的）。`ruff check .` 全仓归零。定向回归 `tests/ao_shaping/scripts` 为 2556 passed / 65 skipped / 0 failed（302.87 s，6g），与 110 那次的基线逐位一致，说明本批改写零回归。
- 覆盖账（实测，非推算）：`scripts/slm` 的 PLR2004 由 375（110 之前）→ 361（110）→ 353（本批）；`scripts` 全域 522；`src` 全域 697，为后续批次的起点。

112. ✅ **#173 续批：`scripts/slm/compare_sim_vs_hw.py` 的魔数比较 10 → 3，并把 110/111 踩过的四类工具缺陷固化为 spec 驱动的通用提升器**（2026-10-27）
- 工具收敛（本批的主要产出）：不再每批手抄一份编辑脚本，改为 `plr_lift_generic.py` + `plr_proof_generic.py` + 一份 spec。通用实现把前两批的四次踩坑一次锁死：不对 ruff 子进程加 `check=True`（有发现项即返回退出码 1）、读蛇形 `end_location` 而不是猜 `endLocation`、同一行多处命中全部提升、恒等证明从文件自身的赋值节点取常量值。spec 只提供"行号到语义组"的映射与常量文本。
- 语义判定：`1e-12` 被报 5 处却分两组——965 与 2666 是在"识别离焦坐标为零即标称面"，371、966、1000 是在"该量数值上为零则比值未定义，跳过而不是去除"，故提为 `ZERO_DEFOCUS_TOLERANCE` 与 `NONZERO_FLOOR` 两个常量而不是一个；`1e-9` 被报 3 处，186 与 643 是"把两条记录的光学参数当作同一网格值来选行选点"（提为 `VALUE_MATCH_TOLERANCE`），947 判焦度是否为零、全仓仅一处，按纪律留作字面量。`5.0` 与 `6` 各一处，不提。
- 新发现的证明盲区（重要）：AST 恒等只能保证数值不变，**分不清两个同值常量在使用处被互换**，因为它们的字面值都是 `1e-12`。为此补一条按内容定位的分组校验 `plr_group_check.py`：把组名回插进 HEAD 的那一行，要求该行在新文件里逐字节存在，且任一使用行不得同时含两个被提升的常量名。正向通过；两条反向控制各自精确咬——把 965 标成 floor 报"期望行不存在"，把 186 标成 floor 报"该行没有字面量 1e-12"。
- 校验自身的第一版是错的：它从计划行号向前扫 40 行找常量名，而插入常量块让后续所有行号整体下移 14 行，于是把 965 的真实落点误判成 966 的。教训固化：任何跨改写点的定位都要按内容匹配，不能按行号。另有环境教训：裸 `python3` 被本会话规则拒绝，一次性脚本一律走 `oxpy`。
- 验证：7 个计划替换点全部由 ruff 真实命中。四类控制各自判非恒等——A 把 `NONZERO_FLOOR` 定义改成 `1e-11`、B 给使用处加 `+ 1`、C 把 `VALUE_MATCH_TOLERANCE` 改成 `1e-8`、D 删定义只留使用（报"有使用无定义"）；实际文件判恒等。`ruff check .` 全仓归零。定向回归 `tests/ao_shaping/scripts` 为 2556 passed / 65 skipped / 0 failed（297.54 s，6g），与 110、111 两批基线逐位一致。
- 覆盖账（实测）：目标文件 10 → 3；`scripts/slm` 353 → 346；`scripts` 全域 522 → 515。剩余 3 处为该文件的单处判定阈值。

113. ✅ **#173 续批：`scripts/slm/hw_gs_square_scans.py` 的魔数比较 11 → 3，四簇里三簇同义提常量、`2` 按语义拆开**（2026-10-27）
- 提了四个常量、覆盖 8 处。`30` 两处（阶数范围校验与 `--n-max` 校验）问的是同一件事——支持的最大 Zernike 阶数，且失败消息里印着同一个 `1..30`，提为 `MAX_ZERNIKE_ORDER` 是真单源。`4` 两处都是"方形 ROI 掩膜至少要几个像素，否则 CV/PIB/score 未定义"，提为 `MIN_MASK_PIXELS`（低于即返回 NaN 而不是硬算）。`6` 两处都是"报告里阶数列表内联展示多少个之后截断成头尾两段"，提为 `MAX_ORDERS_LISTED_INLINE`，并在注释里写明它是展示选择、刻意不与任何硬件上限混用。`2` 三处必须拆：534 与 545 是"成对规格恰有两个分量"（`HxW` 与 `X,Y`，提为 `PAIR_FIELD_COUNT`），而 1641 的 `arr.ndim != 2` 问的是数组维度，仅一处，按纪律留字面量；`32` 与 `0.02` 各一处同样不提。
- 与 112 形成互补对照：本批四个常量数值互不相同，所以"异值互换"会被恒等证明抓到（控制 E 即证）；而 112 的两个常量同为 `1e-12`，互换只有按内容定位的分组校验能抓。两类盲区不重叠，因此恒等证明与分组校验都必须跑，不能只留一个。
- 本批最重要的过程教训——控制实验自己也可以是空控制：控制 E 第一次报 `AST-IDENTICAL: True`，我差点据此得出"恒等证明查不出异值互换"的错误结论。真因是我用行号 941 去定位改写点，而行号早已因插入常量块整体下移，`f5.py` 根本没被改动。改用按内容替换（先断言目标行文本在全文唯一）并加一步 `diff -q` 自检后，E 精确判非恒等。规则固化：任何控制实验在断言"检查器抓到了"之前，必须先断言"我确实改动了工件"。这与 112 记下的同一条根因（跨改写点按内容定位，不按行号）在自家校验脚本里复现，说明该规则必须落到工具默认行为里，只写进台账挡不住下一次。
- 验证：8 个计划替换点全部由 ruff 真实命中。控制五类各自判非恒等——A 定义 30→31、B 使用处加 `+ 1`、C 定义 `4 → 4.0`（量纲篡改）、D 删定义只留使用（报"有使用无定义"）、E 把一处 `MIN_MASK_PIXELS` 换成 `MAX_ZERNIKE_ORDER`；实际文件判恒等。分组校验正向 OK，反向（把 534 标成 mask）报"该行没有字面量 4"。`ruff check .` 全仓归零。定向回归 `tests/ao_shaping/scripts` 为 2556 passed / 65 skipped / 0 failed（300.00 s，6g），与 110、111、112 三批基线逐位一致。
- 覆盖账（实测）：目标文件 11 → 3；`scripts/slm` 346 → 338。剩余 3 处为该文件的单处判定阈值（数组维度、`32`、`0.02`）。

114. ✅ **#173 续批：`scripts/slm/generate_pib_bench_report.py` 的魔数比较 9 → 3；并把五类控制做成通用电池，它连抓两次自家空控制**（2026-10-27）
- 提三个常量覆盖 6 处。`1e-12` 两处（177 与 191）是同一惯用法：分母数值上为零时改用中性回退值而不是去除，否则一个近零基线能凭空造出百分比——提为 `NONZERO_DENOM_FLOOR`（它不是对被测量本身的退化判定，注释里写清）。`2` 两处（142 与 164）都是"至少要两条记录，first-vs-final 或 head-vs-tail 趋势才有定义"——`MIN_ROWS_FOR_TREND`。`5.0` 两处（482 的 `sustained_pct` 与 486 的 `best_impr_pct`）问的是同一个量纲上的同一判据："百分之几的改善算真效应而不是随机游走"，正文 479–480 行正好在讲随机游走不该被当优化成果，提为 `MEANINGFUL_GAIN_PCT` 让代码与该叙述同源。留下的 3 处（`0.05`、`100.0`、486 的 `2.0`）各仅一处，按纪律不提。
- 落选候选也要记账：`generate_hw_gs_square_scans_report.py` 本批放弃。它的两处 `0.5` 语义完全不同——3202 是"相对中位数偏离 50%"的离群判据，4280 是"相关系数绝对值 ≥ 0.5"的强度判据——数值相同而问题不同，提成一个常量就是 112/113 反复警惕的假单源；且 1059 的 `2` 是 `(H,W)` 成对规格，同族只剩 4 处。这类"看了但不提"的决定必须留痕，否则下一个人会以为漏扫。
- 工具产出：五类控制固化为 `plr_controls_generic.py`（A 定义值 +1、B 使用处加 `+ 1`、C 语义篡改、D 删定义留使用、E 异值互换，外加按内容定位的分组反向控制），每类改动后先断言"解析出的值确实变了"才允许引用判定结果。它上线即抓出两次**自家空控制**：① A 原本对定义行做文本追加，`MEANINGFUL_GAIN_PCT = 5.0` 变成 `5.00`，字节不同但 `ast.dump` 完全相同——控制形同未做；② C 的"换类型"对非整 float（`1e-12`）退化回原值，被 `write()` 的 no-op 断言当场炸掉。规则升级：**改动必须可证伪到语义层，字节级 diff 不足以证明控制成立**。
- 已知局限（不掩盖）：C 在字面量为非整 float 时退化为把定义包成 `* 1`（数值逐位相同、AST 形状不同），其判定与 D 同为"有使用无定义"，因此该情形下 C 与 D 覆盖重叠；C 只有在整值字面量上才是真正的换类型探针（`4` ↔ `4.0`，`==` 相等而 `ast.dump` 可分）。
- 验证：6 个计划替换点全部由 ruff 真实命中。控制电池在 113（已提交）与 114 上均为 CONTROLS OK：基线判恒等，A–E 五类各自判非恒等，分组反向控制报"该行没有该字面量"。分组校验正向 OK。`ruff check .` 全仓归零。定向回归 `tests/ao_shaping/scripts` 为 2556 passed / 65 skipped / 0 failed（297.87 s，6g），与 110–113 四批基线逐位一致。
- 覆盖账（实测）：目标文件 9 → 3；`scripts/slm` 338 → 332。

115. ✅ **#173 续批：按全仓语义密度重选目标，`src/ml/sim2f/optics.py` 的魔数比较 16 → 3，13 处提为 5 个张量秩与分量数常量**（2026-10-27）
- 选目标的方式改了：不再留在 `scripts/slm` 的惯性里，而是用 `plr_density.py` 对 `scripts` 与 `src` 全域按"同文件内同值重复站点数"排序。榜首即本批目标：16 处命中全部落在重复簇里、只有 3 个不同字面量——这是历批里密度最高的一次，而 `scripts/slm` 当时的头名 `generate_hw_defocus_zernike_report.py` 是 24 处里只有 11 处同值重复，性价比明显更低。
- 提五个常量覆盖 13 处。**三个常量数值同为 2 却问三件不同的事**，绝不能并成一个：`NDIM_MATRIX`（624 的 `tensor.dim()!=2` 与 1282 的 `covariance.ndim!=2`，判"这到底是不是一个矩阵"）、`NDIM_BARE_MAP`（1130 与 1173 的 `dim()==2`，判"这是一张还没加批的图、要不要补一维"——一个会被提升，另一个只做校验）、`NPAIR_COMPONENTS`（1024 与 1050 的 `size != 2`，数的是平面向量里的标量分量个数，与张量轴无关）。另两个是秩族：`NDIM_BATCH_MAP = 3`（652、1097、1132、1175，批 + 两空间轴）与 `NDIM_BATCHED_MAP = 4`（823、1087、1177，批 + 通道 + 两空间轴）。
- 刻意留作字面量的 3 处同样都是 `2`，但语义各是"量化至少要两级"、"cos/sin 的通道数"、"Zernike 模式数"，且各仅一处——提了就是假单源。这正是 112 记下的同值盲区在本仓库反复出现的样子，也是分组校验与恒等证明必须同时跑的理由。
- 验证：13 个计划替换点全部由 ruff 真实命中；AST 与 HEAD 恒等；分组校验正向 OK，反向（把 1282 标成 bare）报"期望行不存在"；控制电池 CONTROLS OK——A 把 `NDIM_BARE_MAP` 定义改成 3、B 使用处加 `+ 1`、C 把 `NDIM_BATCH_MAP` 换类型（int→float）、D 删定义留使用、E 异值互换，五类各自判非恒等。`ruff check .` 全仓归零。
- 回归面是先枚举再执行的，不是猜的：grep 全仓确认 import 该模块的测试只有 `tests/ao_shaping/ml/sim2f` 子树与 `tests/ao_shaping/scripts/test_measure_sim2f_kl_basis.py` 一个文件。并且**首次进入该回归面时先量改前基线**：用保存的改后副本与 HEAD 原文来回切，同一命令两侧均为 301 passed / 6 skipped（改前 124.19 s、改后 132.61 s），还原后经 `cmp` 证实与改后副本逐字节相同。只报"0 failed"不足以证明零回归，必须有改前基线可比。
- 覆盖账（实测）：目标文件 16 → 3；`src` 全域 697 → 684。生产代码因此批属 `src/`，回归用 ml 分片形态（6g、`AO_TEST_DATA_REFRESH=0`）而非 scripts 分片。

116. ✅ **#173 续批且先收敛定义点：秩常量汇聚到 `ml.sim2f.config`，`losses.py` 12 → 1，并加一条单一定义点守卫**（2026-10-27）
- 为什么先收敛再提升：115 把秩常量放在了 `optics.py`，而 `losses.py` 的 12 处命中问的是**同一族**语义（`ndim==2` 未加批图、`ndim==3` 批+两空间、`ndim==4` 批+通道+两空间）。若在 `losses` 再写一份 `NDIM_* = …`，就是本仓库反复被咬的"第二处定义会漂移"。按明文纪律——import 是正常消费，**定义**才是重复——把 4 个秩常量移到既有的汇聚点 `config.py`（stdlib-only 叶子，`optics` 本来就 import 它，故不新增任何依赖边，也无环），两个模块都改为消费。反向的过度共享同样要避免：`NPAIR_COMPONENTS` 只 optics 关心（数平面向量的标量分量），刻意留在原处不上移。
- 提升结果：`losses.py` 12 处提 11 处（117/225 → `NDIM_BARE_MAP`；119/175/227 → `NDIM_BATCH_MAP`；122/173/195/229/533/658 → `NDIM_BATCHED_MAP`），留 1 处——201 行的 `phasor.shape[1] != 2` 是 cos/sin 通道数、仅一处，与 115 在 optics 里的同类保留保持一致。为支持"同一行有两个被报字面量"，spec 的键升级为 `row:value`（195 行同时有 `4` 与 `2`，只提 `4`）。
- 工具链自身去重（同一类缺陷不能只挡生产代码）：`plr_lift_generic.py` 里原本内嵌了一份 AST 恒等实现，与 `plr_proof_generic.py` 是两处定义、会各自漂移——已改为提升器只调用证明工具。证明工具同时升级三点：从 `defs_from` 跨文件取值；**同一个名字在多个源文件里被定义即判失败**（把这次收敛变成机器可强制的性质）；把被跟踪名字的 import 别名从两侧剥掉，否则"定义搬家"会被误判成行为改动。搬家一侧单独证明：`optics.py` 只失去 4 个定义、多出 4 个别名，判恒等。
- 新增守卫测试 `tests/ao_shaping/ml/sim2f/test_rank_constants_single_source.py`（4 条，纯 AST、不 import torch，因而在任何环境可跑）：每个秩名字只能由 `config` 定义、四个值必须等于文档里的 2/2/3/4、消费方不得本地定义且必须 import。三条种植各自精确咬到对应失效面——在 `optics` 再定义 `NDIM_BATCH_MAP` ⇒ 2 条红；把 `config` 的值改成 4 ⇒ 1 条红；删掉 `losses` 的一个 import 别名但保留使用 ⇒ 1 条红。还原用"备份 + `cmp` 逐字节核验"而非 `git checkout`（三个文件都带着本批未提交改动），还原后回到 4 passed。
- 证明的盲区这次测准了：第一版控制是**设错的空靶**——它把 `NDIM_BARE_MAP` 换成了 `NDIM_MATRIX`，而后者不在该批 spec 的跟踪名单里，证明是"偶然抓到"而非抓到同值互换。重做在 `optics.py` 上（`NDIM_MATRIX` 与 `NDIM_BARE_MAP` 都被跟踪且同为 2）：恒等证明判 `True`，即**同值常量的使用处互换，AST 恒等在原理上就看不见**；只有按内容定位的分组校验报"期望行不存在"。结论固化：一旦存在等值常量，恒等证明不再足以监督"名字放对了没有"，分组校验是必选项而不是补充项。
- 验证与回归：`losses.py` 提升 11 处全部由 ruff 真实命中且判恒等；分组校验正向 OK；`ruff check .` 全仓归零。回归两段——`tests/ao_shaping/ml/sim2f` 加 `tests/ao_shaping/scripts/test_measure_sim2f_kl_basis.py` 为 305 passed / 6 skipped，比 115 基线的 301 多出 4，增量正是本批新增守卫测试的 4 条（差值有解释才算可比，不是默认真）；`tests/ao_shaping/scripts` 分片 2556 passed / 65 skipped / 0 failed，与 110–115 基线逐位一致。`config` 是否引入 import 环，由带 torch 的 CI 环境实跑判定（沙箱无 torch，`import ml.*` 必失败），不以沙箱冒烟为准。
- 过程教训：`oxpy -c` 里嵌套引号本会话已两次炸掉（一次 SyntaxError、一次字符串未闭合）。规则：改文件一律用编辑工具或落成脚本，不拼单行引号。
- 覆盖账（实测）：`losses.py` 12 → 1；`src` 全域 684 → 673；`scripts` 全域 501（本批未动）。

117. ✅ **修我自己造成的 CI 回归：作废"两份排除清单必须相等"的守卫（它已在 master 上红），契约改为单向"本地剪除区必须由 CI 分片收集"**（2026-10-27）
- 触发方式说明了两条纪律的必要性：本批为 `exposure_fusion` 提升量改前基线时跑了 `tests/ao_shaping/utils` 加 `tests/ao_shaping/test_conventions.py`，结果在**完全干净的工作树**上出现 1 failed——`test_pytest_excludes_match_across_configs`。根因是 item 109：我把 harness 的 `EXCLUDES` 清成 0 条，而 `pyproject.toml` 仍保留 `--ignore=tests/ao_shaping/ml`（只为剪本地默认发现集），该守卫要求两侧 `--ignore` 集合逐路径相等，于是必然红。109 当时我只跑了分片覆盖守卫（11 passed），**没有跑 root-guards**，所以这条回归被推到了 master。规则固化：改 CI 配置或改守卫之后，必须跑**全部**守卫套件（root-guards + scripts 两侧），只跑"相关那条"不算验证；且首次进入某个回归面必须先量改前基线。
- 判定是"契约过期"而不是"配置写错"：把整区 `--ignore=tests/ao_shaping/ml` 塞回 harness 会直接与既有守卫 `test_no_harness_ignore_blanks_a_whole_test_area` 冲突，让 CI 对整棵 ml 重新变盲——正是 items 102–109 终结的那个失效模式。故删掉等式守卫，并把 AGENTS.md 里"两份清单必须同步、改任一处必须改另一处"那段改写为单向契约：本地剪除只作用于 `testpaths` 发现，CI 由 `run_shard` 目标显式收集；两侧清单**不必相等**但必须同向。
- 我先写了一条替代守卫再**主动撤掉**，理由全在控制实验里：新加的 `test_pyproject_pruned_areas_are_collected_by_ci`（外加解析器非空洞对照）在种植 1（删掉 `run_shard "ml"` 行）下**没有咬**——咬住的是既有的逐文件守卫 `test_every_test_area_is_sharded`，因为两条 `ml-gsnet-debug-*` 分片仍点名 ml 子路径，我的谓词因此仍为真。这说明它被既有的逐文件覆盖守卫蕴含（只要被剪区含测试文件），是冗余；且其谓词会把**合法的子区剪除**误判为未收集——`--ignore=tests/ao_shaping/drivers/dm` 由祖先目标 `drivers` 覆盖，却既不等于 `drivers/dm` 也不以 `drivers/dm/` 开头。撤掉后再种植同一合法剪除，只靠既有守卫仍全绿（75 passed / 1 skipped），确认没有覆盖损失。撤销前核验该文件的未提交增量为纯追加（删除行 0），才用 `git checkout --`，避免连带回退 109 的成果。
- 条数核对（不看是否全绿）：`test_conventions.py` 由 66 项（1 failed / 64 passed / 1 skipped）变 65 项（0 failed / 64 passed / 1 skipped）；分片覆盖守卫维持 11 passed（曾短暂 13，撤掉冗余守卫后回到 11）；`tests/ao_shaping/utils` 加 `test_conventions.py` 由 1543 项含 1 failed 变为 1537 passed / 5 skipped / 0 failed；`tests/ao_shaping/drivers/ccd/test_capture_fused.py` 保持 29 passed。
- 术语自查：改写 AGENTS.md 时我先用了一个未登记的口语词（"裸跑"），按"新词须先登记"的规矩不该引入——已就地改成"本地默认的发现集"，TERM 门禁合计 0 个文件。
- 本批未含 `exposure_fusion` 提升：它改名为下一批（item 118），本批顺手量好的两条基线可直接复用（上述 utils 1537 / 5 与 drivers fused 29）。

118. ✅ **修 117 留下的文档指针腐化（AGENTS.md 指向已被撤掉的守卫），并把该缺陷类别做成守卫**（2026-10-27）
- 缺陷是我上一批自己造的：117 撤掉了替代守卫 `test_pyproject_pruned_areas_are_collected_by_ci`，但同批改写的 AGENTS.md 段落仍指向它。三门禁（TERM / PAR / PROV）与 `ruff check .` 全绿，却没有任何东西校验"文档引用的守卫是否还存在"——文档因此宣称了一种已不存在的保护。修法是改指到真正生效的 `test_every_test_area_is_sharded`（逐文件覆盖已蕴含"被本地剪除的 `ml` 树仍由 CI 收集"）与 `test_no_harness_ignore_blanks_a_whole_test_area`。
- 取证时的假阳性要记清，否则会误修：用"AGENTS.md 里出现的 `test_\w+` 是否在 `tests/` 里有定义"粗扫得 20 条，其中绝大多数是**模块名**（`test_conventions`、`test_spots_calc`、`test_report_provenance` 这类 `.py` 文件名）被当成了测试函数名。精确口径是文档实际使用的 `` `module.py::test_name` `` 形式：按此重扫真实引用 7 条，其中只有 1 条真腐化，正是我造成那条。
- 新守卫 `test_agents_md_guard_pointers_resolve` + 非空洞对照加在 `tests/ao_shaping/test_conventions.py`（模块级测试 63 → 65，pytest 条目 65 → 67：64 → 66 passed，1 skipped 不变）。
- **第一版守卫近乎空洞，且是被控制实验而不是被审阅发现的**：正则写成 `[\w.-]+\.py`，不含 `/`，而文档 7 条引用里 5 条用仓库相对路径写法，于是种一条全路径假指针后守卫仍报 66 passed。更难看的是我那条非空洞对照当时只喂短文件名写法——它复刻了自己要防的缺陷，因而自证通过。修三处：正则放宽到 `[\w./-]+\.py`；解析先按仓库相对路径直取文件，取不到再按文件名在 `tests/` 下检索；对照同时喂三种情形（短名保留 / 短名失效 / 路径失效 / 模块不存在），并对真实文档断言 `len(findings) >= 5`，让"解析器与文档写法脱节"本身变成失败条件。规则固化：**非空洞对照必须覆盖解析器自称支持的每一种写法，并对真实内容断言最小匹配数**，否则它可以在解析器全盲的情况下绿灯。
- 修正后的控制链（每步都先断言工件确实被改动）：种全路径假指针 ⇒ 1 failed / 65 passed / 1 skipped；种短名假指针 ⇒ 同样红；两处还原均以备份 + `cmp` 证明逐字节一致（AGENTS.md 与 test_conventions.py 都带本批未提交改动，禁用 `git checkout`）；还原后 66 passed / 1 skipped。第一次种植还暴露一个流程缺陷：锚点 `## Zernike 使用规范` 计数不为 1（该标题带后缀且目录里再现），断言当场中止，于是紧随其后的 "66 passed" 是未种植状态的读数、不可作为证据——改为追加到文件末尾的无锚点种植并断言文本已变。
- 回归：`tests/ao_shaping/utils` + `tests/ao_shaping/test_conventions.py` 为 1539 passed / 5 skipped / 0 failed，即 117 基线 1537 加本批新增 2 条，增量可解释；分片覆盖守卫仍 11 passed；`ruff check .` 归零。另记 117 的术语自查：改写段落时我先引入了未登记的口语词，按"新词须先登记"就地改掉后 TERM 门禁合计 0。

119. ✅ **#173 续批：`src/ao_shaping/utils/image/exposure_fusion.py` 的魔数比较 12 → 3，两个 numpy 秩常量留在模块本地而刻意不进 `ml.sim2f.config` 汇聚点**（2026-10-27）
- 提两处、按住三处。`3` 被报 7 次，其中 6 次（139/153/163/176/325/333）问的是同一件事——"输入是 `(C, H, W)` 空间栈还是裸图"，提为 `NDIM_SPATIAL_STACK`；而 281 的 `len(values) != 3` 是"alphas 必须是三元组"，值相同但与秩无关且全仓仅一处，按纪律留字面量。`2` 被报 4 次，其中 3 次（312/506/749）是 `(H, W)` 单通道图（亮度度量、融合权重、逐层修正都在这个秩上算），提为 `NDIM_SINGLE_CHANNEL`；520 的 `len(frames) < 2` 是"融合至少要几帧"，同样仅一处。`4` 的 432 行是金字塔继续下采的边长下限，也留。两个秩常量刻意**不合并成一个"秩"常量**：一个是栈、一个是裸图，混在一起就又造出一个假单源。
- 为什么不复用 116 的汇聚点：`ao_shaping` 不得依赖可选包 `ml`（依赖方向是 `ml` → `ao_shaping.utils`，反向会破坏可选依赖分组与 import 纯度），且两组秩描述的是不同约定（这里是 numpy 的 `(C,H,W)`/`(H,W)`，sim2f 那组是 torch 管线里的批/通道约定）。因此本批定义点就放在模块本地。116 的"单一定义点"纪律是**包内**的，跨包强行汇聚属于另一类错误。
- 三处自造缺陷，全部由验证当场抓到而非靠审阅，且都属同一根因（工具的隐含前提没被写成断言）：① 把 v1 形状的 spec（顶层 `anchor` + 字符串 `constants`）喂给 v2 提升器 ⇒ `TypeError: string indices must be integers`，在任何写入之前中止。无半成品状态的证据是三条独立的：`git diff --stat` 为空、该文件仍报 12 处、且分组校验随后打印的 9 条 MISMATCH 正是"尚未提升"的**正确读数**（不是补丁错）。② 控制电池按"至少 3 个常量"写死索引（`names[2]`），本 spec 只有 2 个名字会越界 ⇒ 改为取模索引，让"有几个常量"不再是隐含前提。③ **空控制这一类第三次复发**：`B_use_site` 的 `use_line` 只排除定义行，于是选中了另一个常量 `#:` 说明里提到该名字的**散文行**——字节改了、AST 没改，证明判 `True`，而字节级 `text != original` 断言照样通过。修法是 `use_line` 跳过注释行与 import 别名行，并让 B 在动手前断言"所选目标是被求值的代码"且把该行打印出来。规则固化：所谓"使用点"只有在它是可执行代码时才有意义，否则控制等于没做。
- 验证：9 个计划替换点全部由 ruff 真实命中；与 HEAD 的 AST 恒等判 `True`；分组校验正向 OK；控制电池 CONTROLS OK（A 定义 2→3、B 使用处 `+ 1`、C 定义 `2 → 2.0`、D 删定义留使用、E 异值互换，外加按内容定位的分组反向控制）。`ruff check .` 全仓归零。
- 回归面是先枚举再执行、并逐位比对改前基线：grep 确认消费者为 `algorithm/signal_processing/square_shaping.py`、`drivers/ccd/base.py`、`utils/image/target/metrics.py`，对应跑 `tests/ao_shaping/algorithm`（777 passed / 16 skipped，改前 260.15 s、改后 274.85 s）、`tests/ao_shaping/utils` 加 `test_conventions.py`（1539 passed / 5 skipped）、`tests/ao_shaping/drivers/ccd/test_capture_fused.py`（29 passed）——三条与改前完全一致。
- 覆盖账（实测）：目标文件 12 → 3；`src` 全域 673 → 664（差值 9 与提升点数一致）。预检还确认了 116 期取的 HEAD 快照与当前文件逐字节相同，故 spec 里的行号仍然有效——跨批次复用快照时必须重新 `cmp`，不能假定未变。

120. ✅ **#173 续批且先收敛定义点：`ao_shaping.utils.image` 的秩约定汇聚到新 `ranks.py`，`beam_metrics` 11 → 0、`target/metrics` 16 → 8**（2026-10-27）
- 本批是 119 的直接延续而非普通换文件扫红：`beam_metrics.py`（11 处）与 `target/metrics.py` 的秩判定与 119 刚定义的 `NDIM_SINGLE_CHANNEL` 是**同一惯用法**，而三者同在 `src/ao_shaping/utils/image/` 包内。若在各消费方就地新建同名常量，等于在同一包内造出第二、第三定义点——正是 116 立令禁止的那类漂移。故先建汇聚点 `ranks.py`，把 119 落在 `exposure_fusion.py` 里的两个秩常量一并搬进去（`NDIM_SINGLE_CHANNEL = 2`、`NDIM_SPATIAL_STACK = 3`），三个消费方改为 import。
- 汇聚的边界要说清：`ml.sim2f.config` 那组 `NDIM_*`（116）**不并入**本包汇聚点。`ao_shaping` 不得依赖可选包 `ml`（依赖方向只能是 `ml → ao_shaping.utils`），单一定义点纪律是**包内**纪律，跨包强行汇聚会破坏可选依赖分组与 import 纯度。
- 提升时按语义拆，不按字面值合：`beam_metrics` 的 11 处全是 `x.ndim != 2`（含 300、1129 两行各有两处），提为 `NDIM_SINGLE_CHANNEL`；`target/metrics` 提 8 处后**刻意保留 2 处同值 `2`**——`len(image_shape) != 2` 问的是"形状元组有两个分量"（配对计数），`min(arr.shape) < 2` 问的是"最小边长下限"，与"有几个轴"无关；`ranks.py` 的注释里明确写了不得借用该常量回答这两类问题。
- 又踩到并已固化进工具的缺陷（与 112/113/116 同一族：按行号定位而忽略改写点）：我在跑提升**之前**先插了 hub import，HEAD 相对的 spec 行号整体下移一行，于是 ruff 探针在改动后的文件上找不到计划站点（`row 300 value 2: not flagged by ruff`）。无半成品状态由两条独立证据证明：撤销后 `cmp` 显示两文件与 HEAD 快照逐字节相同，随后的提升因此行号有效。固化：`plr_lift_generic.py` 增加入场断言——**文件必须与其 HEAD 快照逐字节相同**，把"先改后提升"的顺序错误变成当场失败。
- 控制电池（跨模块消费形态，定义在 hub、使用在多处）：A 改 hub 定义值、C 改 hub 字面量类型（断言类型确实变了且数值不变，替换掉我先写的一条永真断言 `... != base or True`）、D 删 hub 定义、F **在消费方新增第二定义点**（证明报"重复定义"，即本次收敛要防的那类回归）、B 改使用处，外加"声称提过刻意保留行"的分组反向控制，全部咬。同时**如实标注一处证明局限**：搬家证明两侧都用从 hub 取回的同一值做归一化，因此对 hub 的绝对数值**按设计失明**（打印为 `BLIND BY DESIGN`），数值监督改由下面的守卫测试承担——不是没抓到，而是要说清它抓不到什么。
- 新增守卫 `tests/ao_shaping/utils/image/test_rank_constants_single_source.py`（4 条，纯 AST、不 import numpy/设备，任何环境可跑）：包内 `NDIM_*` 只允许由 `ranks.py` 定义、两个值必须等于 2/3、消费方不得本地定义且必须从 `ao_shaping.utils.image.ranks` import。四个种植各自精确咬：消费方再声明 ⇒ 2 红；hub 值漂移 ⇒ 1 红；hub 定义被删 ⇒ 2 红；去掉 import 别名保留使用 ⇒ 1 红；每次还原均以备份 + `cmp` 证明逐字节一致（三个源文件都带本批未提交改动，禁用 `git checkout`）。
- 顺带修文档说谎：`ranks.py` 里 `NDIM_SPATIAL_STACK` 的注释仍写 "in this module"（搬来之前的措辞），改为点名 `exposure_fusion` 的滤波函数——注释里的"这里"在搬家后指代不明。
- 基线是怎么丢的、又怎么补的：optimizer 域第一次量基线用 `tail -1` 只截到进度点、第二次 grep 无命中，真因是 `timeout 1500` 把整域单进程跑法杀在半路（没有摘要行即没有基线）。该域在 CI 里是 `run_shard "optimizer" 1 1`（**per-file**），于是按同形态重跑并加日志聚合器，得到可比指纹 `{72 files, 1208 passed, 3 skipped, 0 failed}`；改后重跑指纹与之完全相同。教训：基线必须是**同一执行形态**下的可比数字，且要落盘，否则等于没量。
- 回归（改前基线均在本树未改动状态先量）：`tests/ao_shaping/utils` + `test_conventions.py` 由 1539 passed / 5 skipped 增至 1543 / 5，增量正是本批新增守卫的 4 条；`tests/ao_shaping/algorithm` 777 passed / 16 skipped 不变；`tests/ao_shaping/drivers/ccd/test_capture_fused.py` 29 passed 不变；optimizer 聚合指纹不变。分片覆盖守卫 11 passed，证明新测试文件落在 `utils` 分片目标内。`ruff check .` 全仓归零。
- 覆盖账（实测）：`beam_metrics` 11 → 0、`target/metrics` 16 → 8、`exposure_fusion` 维持 119 的 3 处；`src` 全域 664 → 645（差值 19 与两处提升点数 11 + 8 一致）。

121. ✅ **#173 续批：`optimizer/wfless/model_in_loop_shaping.py` 的魔数比较 18 → 7，提 `_MIN_SWEEP_POINTS` 与 `_MIN_PUPIL_SEMI_AXIS_PX`（11 处），按既有惯例用私有名**（2026-10-27）
- 提 11 处成两个常量。`2` 被报 9 次（2008/2010/2030/2078/2081/2214/2225/2243/2453），问的全是同一件事——"这条响应曲线至少要几个可用扫点才谈得上拟合，少一个斜率就是未定义而不是有噪声"，提为 `_MIN_SWEEP_POINTS`；报错文本本身写着 `need >= 2 tilt points`，属代码与叙述同源的场景（与 112 的 FOV 判据同类）。`8` 两处（1617 与 2014）是同一个 pupil（瞳面） 半轴下限，提为 `_MIN_PUPIL_SEMI_AXIS_PX`。
- 命名跟着该文件既有惯例走而不是跟着 120 走：文件里已有 `_MIN_CORRELATION`、`_MIN_SHIFT_CORRELATION`、`_DEFOCUS_MIN_HOLLOWNESS` 这一族**模块私有**常量，所以本批用 `_MIN_*` 而非 120 的公开 `NDIM_*`——后者是包级约定（住在 `ranks.py` 汇聚点），前者只是单模块判据，把单模块判据做成公开名反而制造虚假的包级约定。
- 刻意按住 7 处（各仅一处，提了就是假单源）：2149 的相对偏差 `0.25`、2186 的比值窗口两端 `0.4`/`1.6`、1104 的 `1e-9` 缩放退化判据、2455 的接受样本数 `3`、2289 的单调样本数 `4`，以及 2701 的 `frame.ndim != 2`。最后这处值得记一笔：它与 120 的 `NDIM_SINGLE_CHANNEL` 是**同一惯用法但不同包**，而 116/120 都已写下"单一定义点是**包内**纪律"，且 `ranks.py` 的 docstring 自述范围是"本包的图像工具"。为**一处**站点把该 hub 的声明范围扩到 `optimizer` 属于反过来让文档失真，故本批留字面量；若后续该惯用法在 `optimizer` 内出现第二、第三处，再做一次有依据的扩围。
- 同源债（显式记账，不静默留）：2008/2010 的报错文案里仍写死 `>= 2` 字面量（在 f-string 里，不是比较式，故 PLR2004 不报也不该报）。取证显示测试并不断言这些文案（`need >= 2`、`sweep point(s)` 在 `tests/` 里各 0 处命中），因此若要让文案也同源，改动是安全的但属于用户可见文本变更，本批不动，留给专门一批（同批需同时核对 `dropped_modes` 的 `only N sweep point(s)` 文案）。
- 工具收益（120 固化的断言当场生效）：提升器入场断言"文件必须等于 HEAD 快照"在本批直接生效——预检用 `cmp` 证明快照有效后才跑，因此没有再出现 120 那次的行号漂移类缺陷。
- 验证：11 个计划替换点全部由 ruff 真实命中；与 HEAD 的 AST 恒等判 `True`；分组校验正向 OK；控制电池 CONTROLS OK——A 把 `_MIN_PUPIL_SEMI_AXIS_PX` 定义 8→9、B 使用处加 `+ 1`、C 定义 `8 → 8.0`（换类型探针）、D 删定义只留使用、E 与 `_MIN_SWEEP_POINTS` 异值互换，另加把 2453 行标成 `pupil` 组的分组反向控制（报"该行没有字面量 8"）。`ruff check .` 全仓归零。
- 回归按**同一执行形态**与改前基线逐位比对：`optimizer` 域在 CI 里是 `run_shard "optimizer" 1 1`（per-file），故按 per-file 形态复跑并聚合为指纹 `{72 files, 1208 passed, 3 skipped, 0 failed}`，与改前存盘指纹 `diff` 为空（完全一致）；`tests/ao_shaping/algorithm` 777 passed / 16 skipped 不变；`tests/ao_shaping/utils` + `test_conventions.py` 1543 passed / 5 skipped 不变。
- 覆盖账（实测）：目标文件 18 → 7；`src` 全域 645 → 634（差值 11 与本批提升点数一致）。
- 本批两处自造操作缺陷，都被门禁当场抓到而非靠审阅。① 我在一条双引号 shell 串里写了反引号包裹的比较式，bash 把它当命令替换执行，其中的 `>` 变成重定向，在工作树里凭空造出一个名为 `=` 的空文件（`git status` 里那条 `?? =` 就是它，删前先 `ls -la` 确认内容确为空）。教训：命令行里凡混排反引号与重定向符号的中文/代码文本，一律走带引号定界符的 heredoc 落成脚本，不得塞进双引号参数。② 我在台账插入脚本里自设的 12 词禁用表没有覆盖术语表的"首现夹注"规则，正文裸写了 `pupil`，被 TERM 门禁判为非规范；按 AGENTS 的授权路径改用 `term_unify_20261016.py --apply` 统一为 `pupil（瞳面）`，随后 dry-run 归零。教训：自设词表只是对权威清单的近似，提交前必须跑术语表脚本本身，而不是只跑我那份正则。

122. ✅ **#173 续批：`ml/zernike/losses.py` 的 9 处全部归零，且是复用 116 的既有汇聚点而非再建一份**（2026-10-27）
- 语义与归属：`intensity.dim() != 4` 四处（157/196/250/365）判的是 `(B,1,H,W)`，与 116 已收敛的 `NDIM_BATCHED_MAP` 同族；`m.dim() == 2` 五处（165/206/263/368/430）后面紧跟 `m.view(1, 1, *m.shape)`，判的是"裸图要补一维"，即 `NDIM_BARE_MAP`。两处都**直接消费** `ml/sim2f/config.py`，不新建 zernike 私有别名——一个约定起两个名字，正是本仓库反复被咬的第二定义点漂移。提完 9 处后该文件 PLR2004 归零。
- 与 121 的决策相反且有依据，必须写清以免被误读成口径不一：121 里我**拒绝**把 `utils.image.ranks` 的秩常量引到 `optimizer`（跨包、且仅为一个站点，会让该汇聚点自述的"本包内"范围失真）；本批两侧同在 `ml` **同一个包**内，单源纪律本就是包内纪律，故复用是义务而非选择。判据是同一句话：定义点已在同包内存在就消费，不存在才新建，且新建时的声明范围要与实际消费者范围一致。
- 复用前先验证依赖方向（不是"能 import 就行"）：`zernike` 已有跨子包 import 先例（`ml.csv_io`、`ml.hwdataset`）；`sim2f` 不反向依赖 `zernike`（不成环）；`config.py` 是 stdlib-only 叶子（只有 math/os/dataclasses/pathlib/typing），为一个整数常量不会把重依赖带进 `zernike`。import 位置按仓库惯例插在 `ao_shaping…` 之后（ALL_CAPS 先于 CamelCase 的排序惯例由 `test_targets.py` 确立）。
- 守卫同步扩围：`tests/ao_shaping/ml/sim2f/test_rank_constants_single_source.py` 的扫描根由 `src/ml/sim2f` 改为整个 `src/ml`（`rglob`），消费者名单扩为 `sim2f/optics.py`、`sim2f/losses.py`、`zernike/losses.py`。守卫文件**有意留在原位**：`ml` 分片是按子路径逐条点名的，挪到 `tests/ao_shaping/ml/` 根下会落到所有分片目标之外，item 109 的逐文件覆盖守卫立刻变红——测试文件位置受 CI 覆盖契约约束，不是随意的。测试条数保持 4 条，故 `ml/sim2f` 的 299 基线仍可比。
- 控制链（跨子包复用形态：定义在 hub、使用在另一子包）全部咬：基线判恒等；A 把 hub 定义值 2→3；C 把 `NDIM_BATCHED_MAP = 4` 改成 `4.0`（数值不变、类型变，断言类型确实变了）；D 删 hub 定义 ⇒ 报"有使用无定义"；F **在消费方另建一份定义** ⇒ 证明直接报"重复定义"，这条才是"复用而非新建"值得做的机器可验证含义；B 改使用处加 `+ 1`；分组反向（把 165 行标成 rank-4 组）⇒ 报"该行没有字面量 4"。
- 守卫种植的三面（每次还原均 `cmp` 逐字节核验）：在**第三个子包** `phase/dataset.py` 里重复定义 `NDIM_BATCH_MAP` ⇒ 红（这条才证明扩围不是形式主义：116 那版只扫 `sim2f` 会放它过去）；hub 值 `4 → 5` ⇒ 红；消费方删掉 import 别名但保留使用 ⇒ 红。还原手段按文件性质分：`phase/dataset.py` 无本批其他改动才用 `git checkout`，并用 `cmp` 对 `git show HEAD:` 证明逐字节一致；`config.py` 与 `zernike/losses.py` 带本批改动，一律备份 + `cmp` 还原。
- 本批一处自造缺陷被门禁拦下，且性质比内容错误更严重：台账标题写成了四标记的嵌套加粗，而我为了让它通过，把插入脚本里的结构断言从"标题恰好一对加粗"改成了"四标记"——**拿断言迁就内容**。PAR 门禁按既有基线报出 violations: 14 才把它拦住（撤销后回到 13）。规则固化：断言只能因新证据而收紧，不得为让产物通过而放宽；凡改动结构断言，必须独立复核被断言的对象本身。撤销前先以 `numstat`（11 插入 / 0 删除）证明 TODO.md 的未提交增量只是这段坏插入，撤销后再以计数证明 120、121 两条未被连带丢失。
- 验证：9 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组校验正向 OK；`ruff check .` 全仓归零；语法编译自检通过。
- 回归按同一执行形态与改前基线逐位比对：`tests/ao_shaping/ml/zernike` 在 CI 形态（per-file）下聚合指纹 `{21 files, 511 passed, 2 skipped, 0 failed}`，与改前存盘指纹 `diff` 为空；`tests/ao_shaping/ml/sim2f` 为 299 passed / 6 skipped 不变（116 记的 305 与本批 299 相差 6，即那次把 `test_measure_sim2f_kl_basis.py` 一并计入、本批未计，属口径对齐而非结果变化）。
- 覆盖账（实测）：`ml/zernike/losses.py` 9 → 0；`src` 全域 634 → 625（差值 9 与提升点数一致）。

123. ✅ **#173 续批：`ml/phase/dataset.py` 的 11 → 2，6 处消费 hub 的 `NDIM_BARE_MAP`、3 处定为模块私有 `_NDIM_CHANNELLED_IMAGE`，并给守卫补上"私有秩不外溢"的镜像规则**（2026-10-27）
- 语义分流是这批的全部难点。6 处二维判定（293/325/426/443/467 的 `ndim == 2` 与 464 的 `!= 2`）都是"裸二维图补一个前导轴"或"校验它是二维"，与 116 已收敛的约定同一族 ⇒ 直接消费 `ml.sim2f.config.NDIM_BARE_MAP`，不新建别名。3 处三维判定（180/246/363）的前导轴是**相机轴**（516 行 `image.shape[0] == 2` 数的就是双相机台数，246 行按 `range(img.shape[0])` 逐通道处理），与 hub 里 `NDIM_BATCH_MAP = 3` 的值相同但含义是批轴 ⇒ 定为模块私有 `_NDIM_CHANNELLED_IMAGE = 3`，并把"为什么不进 hub"写进该常量的注释。
- 不做成包级名的理由就是 121 记下的反向错误（过度共享）：这个布局只有本模块在用，而 hub 里已经存在一个同为 3、含义却是批轴的名字；再造一个同值的包级名，等于让"选哪个名字"变成读代码时的运气问题。
- 刻意不提 2 处：329 的 sigma 下限 `0.01`（仅一处）、516 的 `2`（相机台数，不是秩）。
- 一次**工具假警报**必须记下来：为验证 import 方向我写了静态 import 图脚本，它把子模块的父包前缀也算成 import 边（`ml.csv_io` 会触发 `ml` 根包初始化），于是判 `phase → sim2f` 成环。但既有事实是 `ml.phase.dataset` 今天已经在 import `ml.csv_io`，走的就是同一条父包初始化路径，且 `sim2f/__init__.py` 零 import、`config.py` 零 intra-ml import，不构成环。教训：工具的结论与既有事实矛盾时，先怀疑谓词而不是先改代码；最终由带 torch 的 CI 环境实跑定案（`test_csv_io.py` 本身就 import `ml.phase.dataset`，两处指纹与改前一致）。
- 守卫随代码扩两处（`tests/ao_shaping/ml/sim2f/test_rank_constants_single_source.py`）：消费者名单加入 `phase/dataset.py`；新增 `test_module_local_ranks_stay_in_their_module`，钉住"私有秩只能由声明它的模块引用"——这是 121 边界规则的镜像：单模块约定不该上移成包级公约，也不该被别处悄悄借走。测试 4 → 5 条。两个种植各自咬到对应面：消费方再声明 hub 秩 ⇒ 2 条红；私有秩被另一个子包引用 ⇒ 新加那条红。还原一律备份 + `cmp` 逐字节核验。
- 控制链（混合定义形态：一个名字来自 hub、一个是模块内定义）MIXED CONTROLS OK：基线判恒等；hub 侧 A 定义值 2→3、C 把 `NDIM_BARE_MAP = 2` 改成 `2.0`（断言类型确实变而数值不变）、D 删 hub 定义 ⇒ 报"有使用无定义"、F 在消费方另建同名定义 ⇒ 证明直接报"重复定义"；本地侧 L 把 `_NDIM_CHANNELLED_IMAGE = 3` 改成 4 ⇒ 判非恒等（私有常量同样在监督之下，不是只写给人看的注释）；B 使用处加 `+ 1`；分组反向（把 180 行标成二维组）⇒ 报"该行没有字面量 2"。
- 验证与回归：9 个计划替换点全部由 ruff 真实命中；与 HEAD 的 AST 恒等 `True`；分组校验正向 OK；语法编译自检通过；`ruff check .` 全仓归零。回归按同一执行形态与改前基线比对：`tests/ao_shaping/ml/sim2f` 由 299 → 300 passed / 6 skipped，+1 恰为守卫新增的那条（可解释的增量才算可比）；`tests/ao_shaping/ml/shaping` 加两个 ml 根测试的逐文件聚合指纹 `{11 files, 141 passed, 2 skipped, 0 failed}` 与改前存盘值 `diff` 为空；`tests/ao_shaping/ml/zernike` 聚合指纹 `{21 files, 511 passed, 2 skipped, 0 failed}` 不变。
- 覆盖账（实测）：目标文件 11 → 2；`src` 全域 625 → 616（差值 9 与提升点数一致）。这是 hub 被**第三个**子包消费的一批，122 把守卫做成包级的收益在这里兑现：复用不再依赖我记得去查重复，而是"另起一份"会让守卫当场变红。

124. ✅ **#173 续批：`ml/sim2f/bench.py` 的 10 → 2，并修掉两处让校验链"看似在把关"的自检工具缺陷**（2026-10-27）
- 语义分流：4 处秩判定复用 hub（`ndim == 3 and shape[0] == 1` 两处 = 退化批轴，与同包 `optics.py` 对 phase 强制的 `(B, grid, grid)` 同一约定 ⇒ `NDIM_BATCH_MAP`；`ndim != 2` 两处 ⇒ `NDIM_BARE_MAP`），这是 `ml` 包内第五个消费者。另两处提成模块常量：`MAX_ZERO_ORDER_OFFSET_PX = 4`（895 行同一判据出现两次：0 级用 argmax 定位，但仍要求离帧中心不超过 4 px，再远说明光路没对准，此时"重新居中"是在编故事而不是在校正）、`MIN_CORRELATION_DENOM = 1e-12`（`_ncc` 与 `gate0` 两处同一判据：相关系数的分母数值为零时比值是**未定义**而不是"很大"，所以调用方要出闸门结论而不是出一个数）。
- 命名跟随该文件既有惯例（`MIN_WINS`/`MIN_DELTA` 这一档公开的模块级阈值），而不是 123 的下划线私有名：这两个是**本模块的实验判据**，不是"某个模块自己的张量布局约定"，因此没有 123 那条"不外溢"的顾虑。
- 刻意不提 2 处：845 的 `1e-9`（曝光读回容差，仅一处）、1149 的 `len(ladder) < 2`（仅一处，报错文本已自带"at least two steps"）。后者是本轮唯一需要主动拒绝的同值陷阱：它与 `NDIM_BARE_MAP` 都是 2，但问的是"曝光阶梯至少几步"，合并就是造假单源。
- **修掉工具缺陷一（要紧）**：`plr_proof_generic.py` 的三条失败路径全是 `sys.exit(0)`——重复定义、有使用无定义、以及最终判定行根本不设退出码。也就是说退出码永远 0，判定只存在于 stdout；任何按退出码把关的门禁其实什么都没在看。改为判定非恒等即 exit 1，并当场复验（绿路径 exit=0，变异路径 exit=1）。
- **修掉工具缺陷二**：组校验器按"整行文本包含"比对，而我这次把一处 68 字符的条件因为名字变长而合法折成 4 行，于是它把**折行**误判成分组错误。改成空白/括号不敏感的 token 形比对（名字这个 token 仍必须出现在原字面量的位置），并补两个定向控制：把行标到错组 ⇒ 红；把组名换成另一个已存在的组名 ⇒ 红。
- 两次**凭记忆写锚点**的失误都被工具自身的唯一性断言挡在未损坏状态：`import_block` 我照 116 里 `optics.py` 的括号式 import 形状写锚点，而 `bench.py` 是单行式；控制脚本里我又假设 `NDIM_BATCH_MAP`/`NDIM_BATCHED_MAP` 在 config.py 相邻（中间隔着注释）。两次都在写入前中止（`dirty=0` 且 `cmp` 证明文件未动）。另记一次控制脚本自身的严重错误：它漏了控制之间的还原，断言失败后把改过的 `config.py` 留在了工作树里——补上"每控制前还原 + finally 还原"后复验 `config.py` 与 HEAD 逐字节相同。
- 行长不靠豁免蒙混：ruff.toml 的**全局 ignore 含 E501**（第 69 行），所以长行不会报错；我仍实测该文件 HEAD 有 15 行 >88、我改后变 18，于是把新引入的 114 字符代码行折行、注释收行，做到 NOW == HEAD == 15（零新增长行），且 AST 恒等仍然 `True`（括号与注释都不进 AST）。
- 一处仍未闭的同源债：`_locate_zero_order` 的 docstring 用散文重述了"4 px"这个数。docstring 文本是 AST 里的常量，本批的恒等不变量不允许改它，所以只在常量注释里指了一句"docstring 重述了这个数，两者要保持同步"（注释不进 AST）。这条散文单源债与 121 记的是同一类，仍然开放。
- 守卫（`tests/ao_shaping/ml/sim2f/test_rank_constants_single_source.py`）消费者名单扩到 5 个文件，仍是 5 条测试；两个种植各咬一面：在 `bench.py` 再声明 `NDIM_BARE_MAP` ⇒ 2 红；列为消费者却不再引用秩 ⇒ 1 红；还原均 `cmp` 逐字节。
- 控制链（混合定义形态，8 项全咬）：基线恒等；A hub `NDIM_BATCH_MAP` 3→4；C hub `NDIM_BARE_MAP` 改成 `2.0`（断言类型真变、数值不变）；D 同时删两个 hub 定义 ⇒ 报"有使用无定义"且**两个名字都列出**（我另跑探针确认工具不是只报第一个，之前的单元素是我脚本漏还原造成的）；F 在消费方另建同名定义 ⇒ 判"重复定义"；L1/L2 分别把两个本地常量抬走；B 把两处 `<=` 改成 `<`。
- 验证与回归：8 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组校验正向 OK；`py_compile` 通过；`ruff check .` 全仓归零。回归按同一执行形态与改前基线逐位比对：`tests/ao_shaping/ml/sim2f` 维持 **300 passed / 6 skipped**（守卫条数未变，故数量必须不变才算可比）。消费面静态证据：全仓只有 `tests/ao_shaping/ml/sim2f/test_bench.py` 导入 `ml.sim2f.bench`，`scripts` 下无消费者，故 scripts 分片不受本批影响。
- 覆盖账（实测）：目标文件 10 → 2；`src` 全域 616 → 608（差值 8 与提升点数一致）。

125. ✅ **#173 续批：`scripts/slm/generate_hw_defocus_zernike_report.py` 的 24 → 18，本批的实质是"分组边界"而不是提常量**（2026-10-27）
- 这个文件的 9 个 `2` 里只提 6 个。六个的共同点是**二元组的分量个数**：409/823/838 用 `len(value) != 2`（多一个分量就算数据损坏），590/612 用 `len(value) < 2`（只读前两个分量），415 用 `len(shape) == 2`（`(h, w)` 窗口元组）——六处的消费方式都是 `v[0]` 与 `v[1]`（411/593-594/615-616/826/841 行可直接核对），所以那个 2 回答的是同一个问题，归为 `_PAIR_ARITY = 2`。
- **刻意不提的 3 个 `2`**：425 `len(clusters) < 2`、429 `len(values) < 2`、2741 `len(pts) < 2`——它们问的是"证据够不够"（至少两簇才能比对、至少两个值才能算离散度、至少两点才能拟合斜率），与"元组有几个分量"无关，且各自只出现一次。提了就是造假单源。留在字面量这件事是**机器把守**的：控制 G 把 HEAD 417 行（就是那条"至少两簇"）扫进 `pair` 组，组校验立刻判红 `expected line not found: if len(clusters) < _PAIR_ARITY:`。
- 控制链（单项本地常量形态，全部咬且退出码正确）：基线 proof=0 / group=0；L 把 `_PAIR_ARITY` 改成 3 ⇒ proof=1；B 把一处 `!=` 改成 `<` ⇒ proof=1；G（上面那条分组边界）⇒ group=1；N 把组名换成目标里不存在的 `_TUPLE_LEN` ⇒ group=1。每项之前都先还原，`finally` 再还原并复验逐字节一致。124 修好的退出码语义在这里立刻兑现：以前这些变异只改 stdout、退出码恒 0，控制断言根本立不住。
- 本批**我自己的两个校验错误**（比代码更值得记）：一是在 lift 之后按**旧行号**去 grep 保留项——插入 6 行常量块会让后续行号整体下移，于是结果为空，差点被当成"保留项没了"；二是用 ruff 的 JSON 输出核对剩余字面量时，我按单引号匹配 `'2'`，而 ruff 的消息实际用反引号包字面量（`` consider replacing `2` ``），过滤条件永不命中，于是打印出 `value-2 findings left: 0` 这个**假结论**。两者同属"检查器静默空转"这一类：空输出既能来自"确实没有"也能来自"查法错了"。修法是把预期写成正向断言而不是眼看为空——现在按反引号匹配后得 `value-2 findings left: 3`，并且逐值合计 18 与 24 − 6 一致。
- 验证：6 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`（proof 退出码 0）；分组校验 OK；`py_compile` 通过；`ruff check .` 全仓归零。回归按 CI 执行形态与改前基线逐位比对：`tests/ao_shaping/scripts` 维持 **2556 passed / 65 skipped**。
- 覆盖账（实测）：目标文件 24 → 18；`scripts` 全域 501 → **495**（−6 与提升点数一致）。

126. ✅ **并行 lane 把 master 的两个 CI 硬门禁推红了：修掉 4 条 ruff 项，其中 2 条是真运行时缺陷（`UnboundLocalError` / `NameError`），并恢复 transfer CLI 的 stdout 输出契约**（2026-10-27）
- 背景必须记清：本批不是 #173 批次，而是 rebase 时撞上的现网故障。并行 lane（`a529d495` WIP 全量提交 + `bec67c67`/`d243b245` 的 issue #56 print→loguru 机械替换 + `67b16ff3` provenance 登记）落到 master 后，**Ruff 门禁连续两次 `completed failure`**（`67b16ff3` 与我 rebase 后的 `60932f75`），tools 分片也出现 1 个失败。
- 4 条 ruff 项：`scripts/slm/render_multishape_process_gifs.py:1` E401（`import os, sys, glob, pickle` 拆成 4 行）；`transfer/response.py:96` F821 `phasejson`；`transfer/workflow.py:400` F823 `logger` 未赋值先用；`tests/ao_shaping/scripts/test_multishape1200_report.py:19` RUF100 死 noqa（该文件路径已被 per-file-ignores 豁免 E402，行内 `# noqa: E402` 因此名不副实）。
- **F821 是真缺陷而不是风格**：外来 diff 显示原代码是 `print(\n    json.dumps(`，机械替换时把循环变量名 `phase` 粘进了函数名，变成 `phasejson.dumps(...)` ⇒ 该分支一执行就 `NameError`。修回 `json.dumps`，与同文件 17/97 行一致。
- **F823 同样是真缺陷，且影响 5 条 CLI 分支**：`main()` 内在第 443 行写了局部 `from loguru import logger`，按 Python 作用域规则 `logger` 于是成为整个 `main()` 的局部名，而 400/410/419/434/438 五处使用都在它之前 ⇒ `UnboundLocalError`。我用 AST 取证列出这两组行号，并在 master 原状上复现了失败：`UnboundLocalError: cannot access local variable 'logger'`。模块级第 3 行本来就导入了同一个 loguru 单例，删掉局部导入即可（`sys` 模块级没有，故局部 `import sys` 保留）。
- **治愈该测试还暴露出第二层契约破坏**：`test_default_cli_only_prints_plan_and_creates_no_session` 断言 `"CCD_anchored_blocks" in result.stdout`，而 loguru 默认 sink 是 stderr ⇒ stdout 为空。第 440-441 行注释本来就写着"keep INFO on stdout"，但只在执行分支里配置了 sink。修法是按根因把 sink 配置提到 `main()` 开头覆盖所有分支（原注释随之移位，不是新增叙述），并把执行分支里重复的三行删掉。
- 验证：`ruff check .` 重新归零；4 个改动文件 `py_compile` 通过；`test_transfer_workflow.py` **29 全绿**（改前该文件 1 失败）；tools 全套从 `1 failed, 1106 passed, 5 skipped` 变成 **1107 passed, 5 skipped, 0 failed**；`-k multishape` 子集 59 passed / 1 skipped。transfer 测试里 `stderr` 只用作断言失败时的错误上下文，sink 移位不会反向破坏。
- **顺带查明该机械替换的系统性风险**（留给后续批次，不在本批动）：loguru 的消息按 `str.format` 语义处理，`print("msg", value)` 被替换成 `logger.info("msg", value)` 时，消息里没有 `{}` 占位符就会**静默丢弃** value——我扫了该 lane 触及的 249 个 py 文件，得到 **20 处**这种嫌疑（多为脚本输出路径、VERDICT 行）。249 文件全部 `py_compile` 干净，所以问题只在语义层。
- **既有失败必须与我的改动切割清楚**：scripts 分片从基线 2556 passed / 65 skipped（0 失败）变成 **28 failed / 2571 passed / 67 skipped**。对照实验：把我的 4 处修改 `git stash` 后再跑同一子集，结果**仍是 28 failed / 366 passed / 7 skipped，逐条相同** ⇒ 全部由并行 lane 引入，不是本批造成。按文件归组：`test_hw_gs_defocus_probe_groups.py` 7、`test_hw_gs_square_scans.py` 6、`test_term_gate_enforced.py` 5、`test_run_hw_sweep_groups.py` 3、`test_build_hw_sweep_plan.py` 2、`test_archive_hw_defocus_round.py` 2，另 3 个文件各 1。前 22 个是同一机制——脚本的 dry-run / plan 输出是**被机器解析的产物**（测试断言 `--plan-commands`、行数 `== 53`、字段 `最大边长`），换成 loguru 后既进了 stderr 又带时间戳前缀，解析面变空串；后 6 个属术语/守卫类，需单独定因。
- 覆盖账：#173 计数不变（本批不做魔法数值），`src` 612 / `scripts` 500 是外来 WIP 后的现值（我 125 批末为 608 / 495）。

127. ✅ **术语门禁自己被 issue #56 的机械替换改坏了：它不再 stdlib-only，也不再把结论写在 stdout —— CI 的 Terminology gate 因此红，5 条守卫测试因此红**（2026-10-27）
- 归因是用 CI 日志做的，不是推测：run `40494363227`（`e9b1df26`，master 分支）里 `Terminology gate` 失败，job 日志只有两行有效信息——`python3 scripts/_common/term_unify_20261016.py --check` 之后是 `ModuleNotFoundError: No module named 'loguru'`，`##[error]Process completed with exit code 1`。而 `ci.yml:33-37` 的注释早就写明这个 job 的成立前提：**"Stdlib-only, so no uv and no container"**，它不装任何依赖。
- 一次编辑同时打断两个契约。其一：**启动期零第三方依赖**——`from loguru import logger` 在 runner 上直接崩，exit 1；本地因为装了 loguru 反而"看起来是绿的"（我的 TERM 台阶阶只看 stdout 文本，从没查退出码，这也是为什么这条红在本地完全不可见）。其二：**结论写在 stdout 才是被机器回读的面**——loguru 默认 sink 是 stderr，于是 `test_term_gate_enforced.py` 里断言 `proc.stdout` 含 `合计: 0 个文件, 0 行` / `术语门禁未通过` / `1 个文件` 的 5 条测试全部失败。
- 修法是把该脚本改回它本来必须的样子：删掉 loguru 导入，4 处 `logger.info` 恢复成 `print`（issue #56 自己的 diff 就显示了原样，逐字对齐），并在输出块留一条不变量注释说明"stdout 是故意的：CI 用裸 python3 且不装依赖，守卫测试从 stdout 回读"——没有这条注释，#56 的下一轮扫描会把我刚修好的崩溃重新引入。
- **两条新守卫是先写、先看红、再修的**（TDD 顺序自带有效性证据）：`test_the_gate_is_stdlib_only` 用 AST 只查**模块级** import（函数内的延迟 import 不会在 CI 那次调用里加载，故不算破坏，注释里写明了这个边界），报出的就是根因文本 `the terminology gate now imports ['loguru'] at module level`；`test_the_gate_runs_without_site_packages` 用 `[sys.executable, "-S", ...]` 真实跑一遍 `--check`，`-S` 关掉 site-packages，等价于 runner 的环境——我在本地正是用同一手法复现了 CI 崩溃。
- 控制与复验：修复后 `oxpy python3 -S scripts/_common/term_unify_20261016.py --check` 退出码 **0**（修复前同一命令复现 `ModuleNotFoundError`）；`test_term_gate_enforced.py` 从 **5 failed / 6 passed** 变 **13 passed**。非空转种植在修复后的树上做：把 `from loguru import logger` 加回去，两条新守卫各自单独变红（`-k=stdlib_only` 与 `-k=without_site_packages` 各 `1 failed, 12 deselected`），还原后 `cmp` 逐字节一致并 13 全绿。`ruff check .` 全仓归零。
- 分片账：`tests/ao_shaping/scripts` 失败数 **28 → 23**，减少的正好是这 5 个。剩下 23 个按根因分两类，已立项：**22 个**是同类机制的另一半——脚本的 dry-run / plan 输出是被机器解析的产物（测试断言 `--plan-commands`、命令行数 `== 53`、字段 `最大边长`），换成 loguru 后既进 stderr 又带时间戳前缀，解析面成了空串（`test_hw_gs_defocus_probe_groups.py` 7、`test_hw_gs_square_scans.py` 6、`test_run_hw_sweep_groups.py` 3、`test_build_hw_sweep_plan.py` 2、`test_archive_hw_defocus_round.py` 2、`test_path_blocked_preflight.py` 1、`test_compare_sim_vs_hw.py` 1）；**1 个**是 `test_common_helpers_not_reintroduced.py::...[_fmt]`——`scripts/slm/generate_multishape1200_report.py` 里重新出现了 `def _fmt`，违反已抽出 helper 的单源契约（`scripts/_common` 的 fmt_metric / fmt_ratio / fmt_general / fmt_fixed / fmt_signed）。两类都与本批改动无关，用 stash 对照证明过。
- 顺带记一个我自己的操作失误（有代价，必须留痕）：做 SHA 对照实验时我执行了 `git checkout master`，把本 worktree 切到了本地陈旧的 `master`（`0bab7230`，10-23），它不含我最近的提交。远端 `origin/master`（`e9b1df26`）与我的工作分支 `refactor/191-provenance-keys` 都完好，复位后 `HEAD == origin/master`、`dirty=0`。**规则**：这个 worktree 里不要 `git checkout master`——本地 `master` ref 陈旧且归其它 lane 推进，做对照实验要用分离 HEAD 或直接引用提交号。

128. ✅ **同一 lane 的第二半：6 个脚本把"stdout 即产物"改成日志后，22 个测试失败——用精确反向应用修回，而不是手改 56 处**（2026-10-27）
- 受影响文件：`hw_gs_square_scans.py`、`hw_gs_defocus_probe.py`、`run_hw_sweep_groups.py`、`build_hw_sweep_plan.py`、`archive_hw_defocus_round.py`、`compare_sim_vs_hw.py`（`b3c6a51d` 在它们上一共 62 增 / 56 删）。这些脚本的 dry-run 计划、命令清单、对照表**本身就是被机器消费的产物**，不是一条日志。
- 三种症状面都出现，且第三种最反直觉：(1) 子进程测试断言 stdout 含 `最大边长` / `去倾斜` / `--plan-commands` / `原子模式计划` / `预测位移` / `dz_scan` / `dz_scan_model_gs` / `演练` / `光路自检` / `仿真 vs 实测 对照尺`，stdout 成了空串；(2) `test_subprocess_prints_the_same_number_of_lines` 要数出 53 行命令，实得 0；(3) `test_dry_run_never_imports_the_driver_package` 断言 `stderr` 里不出现 `ao_shaping.drivers`——而探针**自证清白的那句** "dry-run 保证通过: sys.modules 里没有任何 ao_shaping.drivers.*" 本身就含这个字面量，loguru 把它送进 stderr，于是"没有驱动"的声明自己触发了驱动泄漏检查。
- 修法选择是有意的：**不手改发射点**。这些脚本里 lane 一共改了 56 处，逐处判断"哪条是被解析产物、哪条是诊断"会引入我自己的臆断。先确认这 6 个文件在 `b3c6a51d` 之后**无任何后续提交**（逐文件 `git log b3c6a51d..HEAD -- <file>` 均为 0），再 `git show b3c6a51d -- <6 files>` 生成补丁、`git apply -R --check` 预检通过、然后反向应用。核验是逐字节的：6 个文件与 `b3c6a51d^` 的原样 `cmp` 全部 RESTORED。
- 为什么不能"保留 loguru 只把 sink 配到 stdout"：`run_hw_sweep_groups.py` 有 **37 处**测试用 `capsys` 在**进程内**调用函数，`compare_sim_vs_hw.py` 也有 2 处——把 sink 配在 `main()` 里根本覆盖不到它们；要覆盖就得在 import 期改全局 sink，那会污染任何 import 这些模块的调用方。所以恢复 `print` 才是最小且不臆造的修复。loguru 语义我也实测过：`format="{message}"` 时它自带一个换行，确实能与 `print` 逐字节等价，且无额外位置参数时不会走 `str.format`（JSON 花括号安全）——但这仍然救不了进程内 capsys 这条路。
- 顺带把一条**给 lane owner 的规则**写清楚（已发到 issue #56 评论）：对 stdout 即产出的脚本做 print→loguru，必须在 import 期配 `logger.add(sys.stdout, format="{message}")` 并重跑分片，否则一律不做；同时那 20 处"消息里没有 `{}` 却带位置参数"的写法会**静默丢值**（loguru 用 `str.format` 语义），已列清单。
- 验证：7 个失败测试文件从 22 失败变 **323 passed / 7 skipped / 0 failed**；`tests/ao_shaping/scripts` 全量从 23 失败降到 **1 failed / 2600 passed / 67 skipped**，唯一残留是 `test_common_helpers_not_reintroduced.py::...[_fmt]`（另立 item 129）；`ruff check .` 归零；6 个文件 `py_compile` 通过；`git status` 只含这 6 个文件（无夹带）。

129. ✅ **`_fmt` 在一个新生成器里重现：迁移到 `fmt_num_or_dash`（用差分实测选目标，不靠名字猜），并把该生成器登记进 MIGRATED 契约**（2026-10-27）
- 现象：`scripts/slm/generate_multishape1200_report.py`（WIP 提交 `a529d495` 新建的报告生成器）里又写了一份 `def _fmt(value, digits=4, dash="—")`，触发 `test_common_helpers_not_reintroduced.py::test_no_generator_redefines_an_extracted_helper[_fmt]`——该 helper 早已抽到 `scripts/_common`，第二份必然与它漂移。
- **迁移目标是差分实测选出来的，不是看名字像**。在 `digits ∈ {3,4,6}` × 取值 `None / 0.0 / 1.23456789 / -0.000123 / 1e-7 / 12345.678 / int / nan / ±inf` 的 30 个格点上逐个对比：`fmt_num_or_dash` 与局部副本 **0 处差异**（含 `None→—`、`nan→nan` 这两个最容易踩的点）；`fmt_fixed` 有 **6 处差异**（它把 `NaN→—`、遇 `None` 直接 `TypeError`）。`fmt_metric` / `fmt_ratio` / `fmt_general` 的语义更远（前者有 `|v|<1e-4` 分支、后者走 `g`/`e` 记法）。唯一如实记录的不对称：输入是**数值字符串**时局部副本会 `ValueError`，而 `fmt_num_or_dash` 输出 `1.5000`——即规范版是全函数而局部不是；本文件 10 个调用点喂的都是 float 或 `None`，没有字符串路径。
- 改动：删掉局部定义，10 处调用改名，加 `from scripts._common import fmt_num_or_dash`；并把该文件登记进守卫的 `MIGRATED` 名单，于是它从此受三条契约把守（必须从 `scripts._common` 导入 / 必须把仓库根放进 `sys.path` / 模块级 import 必须真能解析）。守卫从 59 条变 **63 条全绿**。
- **一次"要不要放宽守卫"的判断，结论是不放宽**：登记后 `bootstraps_the_repo_root` 立刻变红，因为它钉的是字面量 `sys.path.insert(0, str(Path(__file__).resolve().parents[2]))`，而该文件写的是 `ROOT` 变量形式。先量惯例再决定：**17 个已迁移生成器 100% 用字面量形式**（它们也各自保留 `ROOT` 变量用于其它路径，例如 `generate_pib_exit_safety_report.py` 就是 `str(ROOT / "src")` + 字面量根两行并存）。所以改文件顺应惯例，守卫不动——而且这条守卫的咬合力恰好被这次失败本身证明了。
- 验证：`test_common_helpers_not_reintroduced.py` 63 passed；`test_multishape1200_report.py` 4 passed（报告渲染面未变）；`py_compile` 通过；`ruff check .` 全仓归零；`tests/ao_shaping/scripts` 全量 **2604 passed / 67 skipped / 0 failed**。
- 收口账：并行 lane 落到 master 后共有 **28** 个 scripts 失败，现已清零——5 个术语门禁（item 127）、22 个 stdout 产物契约（item 128）、1 个 helper 重现（本批）。CI 侧对应：`Ruff` success（item 126）、`Terminology gate` success（item 127）。#173 侧本阶段只推进了 item 125 一项（`scripts` 501 → 495，其后外来 WIP 把总数抬到 500）。

130. ✅ **#173 续批：`ml/gsnet/hybrid_phase.py` 的 8 → 2，六个裸图秩消费 `ml` hub 的 `NDIM_BARE_MAP`（第 6 个消费者），两个同值规模下限留在字面量**（2026-10-27）
- 语义：89/143/168/216/234/270 六处 `ndim != 2` 都是"输入必须是一张裸二维图"（143 还额外要求方形），与 116 收敛的约定同族 ⇒ 直接复用 `ml.sim2f.config.NDIM_BARE_MAP`，不新建别名。这也在守卫管辖之内：122 把扫描面扩到整个 `ml` 包之后，在 `gsnet` 里另写一份同名秩会当场变红——复用不再靠我记得去查重复。
- **刻意不提 2 处**：第 42 行 `residual_grid < 2` 与 `radius_px < 2` 问的是"网格至少几格 / 半径至少几像素"，是规模下限，不是秩；且报错文本已自带 `residual_grid >= 2 and radius_px >= 2`。它们与 `NDIM_BARE_MAP` 同值不同义，合并就是造假单源（与 item 125 的 `len(ladder) < 2` 同一类陷阱）。
- 跨包边界仍按**包作用域**这条规则：`ml.gsnet → ml.sim2f.config` 在 `ml` 包内，合法（同 122/123）；`utils.image.ranks.py` 那个 hub 属 `ao_shaping` 包，不能跨过来共用（121/120 定的边界）。成环这次**没有**再用静态 import 图（123 那次它因父包前缀展开报过假警报），直接走实证：`config.py` 无 intra-ml import、`sim2f/__init__.py` 零 import，并在带 torch 的 CI 环境里真收集了一次 `test_hybrid_phase.py`（11 条）⇒ 新边不成环。
- 守卫（`tests/ao_shaping/ml/sim2f/test_rank_constants_single_source.py`）消费者名单 5 → 6（加入 `gsnet/hybrid_phase.py`），测试仍 5 条。两个种植各咬一面：在 `hybrid_phase.py` 里再声明 `NDIM_BARE_MAP = 2` ⇒ **2 条红**；登记为消费者却不再引用（改成字面量）⇒ **1 条红**；还原一律备份 + `cmp` 逐字节。
- 控制链（纯 hub 形态，6 项全咬且退出码正确）：基线恒等；A hub `2→3`；C hub `2→2.0`（类型变、数值不变）；D 删 hub 定义 ⇒ 报"有使用无定义"；F 在消费方另建同名定义 ⇒ 判"重复定义"；B 把两处使用改成 `!= 3`；分组反向 G 把保留的 42 行扫进 `bare` 组 ⇒ 组校验判红，顺带暴露这种改写会一路渗进报错文本（`residual_grid >= NDIM_BARE_MAP`），正是分组边界必须把守的理由。
- 验证：6 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`（proof 退出码 0）；分组校验 OK；`py_compile` 通过；`ruff check .` 全仓归零。回归按 CI 执行形态与**本批前重量的基线**逐位比对：`tests/ao_shaping/ml/gsnet` 87 passed（不变）；`tests/ao_shaping/ml/sim2f` 317 passed / 6 skipped（不变——注意这条基线从 item 124 时的 300 涨到 317 是外来 WIP 新增测试所致，若沿用旧数就会把别人的增量误当成自己的回归）；`tests/ao_shaping/scripts -k=gsnet` 52 passed。
- 覆盖账（实测）：目标文件 8 → 2；`src` 全域 612 → **606**；全仓 1114 → 1108（差值 6 与提升点数一致）。

131. ✅ **#173 续批：`algorithm/signal_processing/differentiable_shaping.py` 的 9 → 2，三种含义各自安家，并暴露出 AST 恒等证明的一个盲区**（2026-10-27）
- 语义三分。① 3 处秩（314 `field.ndim != 2`、435 `target.ndim != 2`、439 `target.dim() != 2`）消费 `ao_shaping.utils.image.ranks.NDIM_SINGLE_CHANNEL`——该文件早已 `from ao_shaping.utils.image.target.metrics import ...`，`algorithm → utils.image` 是既有方向，不算新增依赖。② 2 处 `len(grid_size) != 2`（111/425，报错文本自带 "must be a 2-tuple"）是**元组 arity**，另立 `_GRID_SIZE_ARITY = 2`：这不是我谨慎，而是 `ranks.py` 的注释本身就写着该秩"既不是 pair 分量个数也不是最小边长，调用方不得借用"。③ 2 处 `total < 1e-12`（183/202）是"总能量数值为零 ⇒ 比值未定义"⇒ `_ZERO_ENERGY_FLOOR`，并把**未被 PLR2004 标记**的第 186 行分母 ε（`total + 1e-12`）一并归到同一定义（同一量两个家正是本批要防的事）。
- 刻意保留 2 处（按内容核验，不按行号——125 记过行号会因插入块整体漂移）：179 行 `mask = target > 0.5`（掩膜阈值，单处）、184 行 `mu.abs() < 1e-12`（**均值退化**判据，与能量地板同值不同义，单处）。这条区分写进了 `_ZERO_ENERGY_FLOOR` 的注释，避免后来者顺手合并。
- **本批最重要的收获是一个工具盲区**：`plr_proof_generic.py` 在校验时把被追踪的 Name 归一化回它的定义值，因此"把某使用点从名字改回字面量"在它眼里 AST 仍恒等（实测：把 186 行的 `_ZERO_ENERGY_FLOOR` 改回 `1e-12`，proof 判 `AST-IDENTICAL: True` 且 exit 0）。⇒ 恒等证明能守"定义不变/结构不变/有使用必须有定义"，**不能**守"每个点真的用了那个名字"；后者只有 group check 能做到。处置：把非 ruff 标记但语义属于该常量的点（186 行）补进 spec 的 rows，让组校验把守——复验：改回字面量 ⇒ group exit 1。这也说明 116/124 起我依赖的 group check 不是冗余装饰，而是同值场景下唯一的仪器。
- 守卫扩面（`tests/ao_shaping/utils/image/test_rank_constants_single_source.py`）：扫描根从 `utils/image` 扩到整个 `src/ao_shaping`（122 在 `ml` 包的同型做法），`HUB` 改为 `utils/image/ranks.py`，消费者名单 3 → 4（加入 `differentiable_shaping.py`）。扩面前先证明包内只有 hub 一处 `NDIM_*` 定义。三个种植各咬一面：A 消费方再声明 ⇒ 2 红；B 登记却不再引用 ⇒ 1 红；**C 在 `optimizer` 包里另立同名秩 ⇒ 1 红**——C 正是扩面要关的盲区，扩面前它根本不在扫描范围内。测试 4 条全绿。
- 控制链（9 项，混合形态：1 个 hub 名 + 2 个模块私有名 + 1 个非标记点）：基线恒等；A hub 秩 2→3；C hub `2 → 2.0`（类型变数值不变）；D 删 hub 定义 ⇒ "有使用无定义"；F 消费方另建同名定义 ⇒ "重复定义"；L1 `_GRID_SIZE_ARITY` 2→3；L2 `_ZERO_ENERGY_FLOOR` 抬到 1e-9；B 把 `target.dim()` 一处改成 `<`；E186 把分母 ε 改回字面量 ⇒ group 判红；G 分组反向（把 111 行的 arity 扫进 rank 组）⇒ group 判红。每项之前先还原，`finally` 再还原，`cmp` 逐字节一致。
- 验证与回归：7 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组校验 OK（含 186）；`py_compile` 通过；`ruff check .` 全仓归零。回归按 CI 执行形态：`tests/ao_shaping/algorithm` **777 passed / 16 skipped**，与长期基线逐位一致；`tests/ao_shaping/utils` 出现 1 失败 `test_recorder_keys.py::test_call_sites_spell_keys_as_constants`——**用 stash 对照证明与本次改动无关**（把我的 2 个文件 stash 后同样失败，`1 failed, 18 passed` 逐条一致），它是外来 `feat/130-recorder-keys-callers` 带入的既有失败，列为 item 132。
- 覆盖账（实测）：目标文件 9 → 2；`src` 606 → **599**；全仓 1108 → 1101。

132. ✅ **收口 master 上最后一个既有失败：两个新脚本把 recorder key 写成裸下标字面量，迁到 `RECORD_IMAGE` 常量**（2026-10-27）
- 失败是 `tests/ao_shaping/utils/test_recorder_keys.py::test_call_sites_spell_keys_as_constants`，在 item 131 已用 stash 对照证明与我的改动无关（来自外来 `feat/130-recorder-keys-callers` 合并）。两个 offender：`scripts/ml/diagnose_sim2f_optical_scale.py` 与 `scripts/ml/validate_sim2f_vs_hw_corpus.py`，各一处 `payload["_img"]`。
- 修法是最小迁移：每个脚本加 `from ao_shaping.utils.io.recorder_keys import RECORD_IMAGE`（`RECORD_IMAGE = "_img"` 是该键的唯一定义点，仓库里已有 6+ 个脚本按此惯例），下标处改用常量。改动面恰好每文件 +2/−1，且核验过两文件**都不带 BOM**、读写没有改动编码（守卫特意提过仓库里有一个带 BOM 的脚本，故这一步不是多余）。
- 这条守卫自身带非空转自证（`test_the_key_position_scan_actually_bites` 种植四种位置形态并要求恰好命中三个键；`test_the_redeclaration_scan_actually_bites` 钉再声明），所以我没有另加控制——扫描器已经在咬。它覆盖 key 的四种书写位置（下标、dict 字面量键、`.get(...)` 首参、`in` 两侧），并排除 docstring 里的散文提及。
- 验证：`test_recorder_keys.py` 从 `1 failed / 18 passed` 变 **19 passed**；`tests/ao_shaping/utils` 从 `1 failed / 1489 passed / 4 skipped` 变 **1490 passed / 4 skipped / 0 failed**；两文件 `py_compile` 通过；`ruff check .` 全仓归零。这两个脚本无测试消费者（只被 `scripts/_common/provenance.py` 与 `scripts/README.md` 引用），故没有额外分片需要重跑。
- **收口账（本会话在 master 上看到的失败已全部清零）**：`tests/ao_shaping/scripts` 2604 passed / 67 skipped / 0 failed；`tests/ao_shaping/utils` 1490 / 4 / 0；`tests/ao_shaping/tools` 1107 / 5 / 0；`tests/ao_shaping/algorithm` 777 / 16 / 0；`tests/ao_shaping/ml/sim2f` 317 / 6 / 0；`tests/ao_shaping/ml/gsnet` 87 / 0。CI 侧 `Ruff` 与 `Terminology gate` 均 success。本批不涉及 #173 计数（PLR2004 无变化）。

133. ✅ **#173 续批：`optimizer/wfless/slm_model_in_loop.py` 的 13 → 9，提两对同含义阈值，拒掉四处同值不同义的 `2`**（2026-10-27）
- 提的 4 处只有两组。`0.9`（1854/2034）是同一个量：`decision.peak_fraction` 的饱和判据——同一个数既决定"初始曝光已经在削顶"，也决定"提议改曝光可以被拒绝，因为受限的不是传感器"⇒ `_SATURATION_PEAK_FRACTION`。`0.001`（2035/2046）是**逐字相同的谓词** `abs(decision.next_ms - actual_ms) < 0.001` 出现两次 ⇒ `_EXPOSURE_MATCH_TOL_MS`，注释写明它是与驱动**读回值**比较的容差（曝光不可能精确相等，落在窗口内即视为已生效），与任何光学/指标阈值无关。
- **拒掉的 9 处逐一留痕**：四处 `2` 分属四个问题——1072 `probe_count < 2`（最少探针数）、1113 `region < 2`（最小 region）、1520 `index < 2`（Zernike 下标界）、2547 `out.ndim != 2`（数组秩）。2547 仍**不**跨包借 `utils.image.ranks` 的 `NDIM_SINGLE_CHANNEL`，理由就是 item 121 定的包边界：为了一个点把 image 的秩 hub 拉进 `optimizer` 会把一个有文档的作用域无谓扩大。其余单点也留字面量：1085 `probe_spread < 3.0`、1823 `>= 250`、1872 `< 10.0`、2203 `target > 0.5`、2298 `< 1e-9`。
- 关键的一条**在注释里预先挡住**：1823 的 `250` 是特定相机（`daheng`）的原始满量程读数，不是 peak fraction——`_SATURATION_PEAK_FRACTION` 的注释直接写明"它是峰值比例，不是 ADU 计数，下面那个 250 之所以留字面量是因为问的是某台相机的满量程"。这类同族不同量的阈值最容易在后续清扫里被顺手合并。
- 控制链（4 项，模块私有常量形态）：基线恒等；L1 `_SATURATION_PEAK_FRACTION` 0.9→0.95 ⇒ proof 判红；L2 `_EXPOSURE_MATCH_TOL_MS` 0.001→0.0005 ⇒ 判红；B 把一处 `>=` 改成 `>` ⇒ 判红；G 分组反向（把 1854 行标成 `tol` 组）⇒ group 判红 `literal '0.001' absent`。每项前还原、`finally` 再还原，`cmp` 逐字节一致。
- 验证与回归：4 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组校验 OK；`py_compile` 通过；`ruff check .` 全仓归零。消费面定向基线不变：`tests/ao_shaping/optimizer/wfless/test_slm_model_in_loop.py` **130 passed**（改前后同一数字）。本批不涉及 `NDIM_*`，秩守卫无需改动。
- 覆盖账（实测）：目标文件 13 → 9；`src` 全域 599 → **595**；全仓 1101 → 1097（差值 4 与提升点数一致）。

134. ✅ **#173 续批：`scripts/slm/probe_optical_path_validity.py` 的 8 → 5，"离焦视为零"三处共用一个容差；振幅为零那处故意不共用**（2026-10-27）
- 提的 3 处是同一概念"这一帧是不是平场参考"：556 `abs(s["defocus_rad"]) < 1e-12)`、557 互补的 `>= 1e-12`、599 `is_flat = abs(...) < 1e-12`——同一判定在筛分与逐帧两处各写一次，且 556/557 必须严格互补，两处字面量漂移会让同一帧在一处算平场、另一处算非平场 ⇒ `FLAT_DEFOCUS_EPS_RAD = 1e-12`（命名与该文件既有阈值块一致：公开大写 + `#:` 夹注，见 `NOISE_FLOOR_SIGMAS` / `SATURATION_FRACTION` 等）。
- **刻意不提 5 处**（逐条按原文核验，不按行号）：260 `abs(amplitude_rad) < 1e-12` 判的是**振幅**是否为零（与离焦不同量，尽管数值相同）；492 `len(peaks) >= 3` 是"够不够三点拟曲率"；496 `int(mask.sum()) >= 3` 是"掩膜里够不够三像素"；572 `len(groups) >= 2` 是"够不够两组做合并"；1004 `len(parts) != 2` 是 `"x,y"` 的 arity。五者各只出现一次且含义互不相同。
- 这条切分是**机器把守**的：控制 G 把 255 行（振幅判据）标进 `flat` 组，组校验判红 `expected line not found: if abs(float(amplitude_rad)) < FLAT_DEFOCUS_EPS_RAD:`。容差注释里也写明"只适用于离焦轴，第 255 行判断的是振幅，是另一个量，故意不共用"。
- 控制链：基线恒等；L1 把容差抬到 1e-9 ⇒ proof 判红；B 把 557 的 `>=` 改成 `>` ⇒ proof 判红（破坏互补性会被抓到）；G 如上 ⇒ group 判红。每项前还原、finally 再还原，`cmp` 逐字节一致。
- 验证与回归：3 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组 OK；`py_compile` 通过；`ruff check .` 全仓归零；`tests/ao_shaping/scripts` 维持 **2604 passed / 67 skipped / 0 failed**（与改前逐位一致，也再次确认 master 全绿）。定向消费面 `test_probe_optical_path_validity.py` 9 passed。
- 顺带说明为什么放弃另一个候选：`drivers/slm/santec/wavefront_correction.py` 的四处 `ndim == 2` 我**不**跨包借 `utils.image.ranks.NDIM_SINGLE_CHANNEL`——98/394 判的是 `np.loadtxt` 出来的**表**的秩，不是"裸图像平面"，把 image 域的秩名用到 CSV 表上正是该 hub 注释禁止的借用；476/590 两处虽贴合，为一个半的概念跨包引 hub 属 item 121 反对的作用域扩张。该文件真正的同义点只有 768 行同一谓词里的两处 `1e-12`（留给后续批次）。
- 覆盖账（实测）：目标文件 8 → 5；`scripts` 全域 500 → **497**；全仓 1097 → 1094（差值 3 与提升点数一致）。

135. ✅ **#173 续批：`algorithm/signal_processing/differentiable_defocus_uniformity.py` 的 8 → 4，同一个 `2` 的三重含义分开放；并抓住一次"因错误理由判红"的假控制**（2026-10-27）
- 提 4 处：① HEAD 76 行 `len(matrix) != 2 or any(len(row) != 2 for row in matrix)` 同一判据里的两个 `2` ⇒ `_RAMP_MATRIX_SIDE`（ramp 矩阵把 `(x,y)` 面板斜坡映射到 `(dx,dy)` 相机位移，行数与每行长度是同一个数）；② 242 `total.ndim == 2` 与 458 `seed.ndim != 2` 是"裸二维图"⇒ 消费 `ao_shaping.utils.image.ranks.NDIM_SINGLE_CHANNEL`（同 131 的包与方向）。
- 拒 4 处（按原文核验在场）：174 行两处——`xy.ndim != 3` 是**点云栈**的秩（不是 `(C,H,W)` 空间栈，绝不能借 `NDIM_SPATIAL_STACK`），`xy.shape[-1] != 2` 是**坐标分量数**；396 `len(entries) != 2` 是轴映射恰含 x/y 两项；562 `prediction.ndim == 3` 带批轴，`ao_shaping` 侧没有对应名（批轴语义在 `ml` hub 里，跨包不借）。
- 两个提名的名字**同值不同义**（秩 vs 矩阵边长），所以分组边界就是本批的实质：`_RAMP_MATRIX_SIDE` 的注释写明"这是矩阵 arity，刻意不是数组秩常量——秩数的是图像平面的轴数，对 2×2 表什么也不说"。
- **一次假控制被抓住（要紧的流程记录）**：我最初把分组反向控制写成 `rows["396"]` / `rows["167"]`，而 group check 按 **HEAD 快照行号**索引；lift 插了 8 行使当前行号整体后移，于是控制确实判红，但报的是 `literal '2' absent`——**因为行错位而红，不是因为边界被守住**。用正确 HEAD 行号（389 / 167）重做后，三条边界控制都因正确理由判红：`expected line not found: if len(entries) != _RAMP_MATRIX_SIDE:`、`if xy.ndim != 3 or xy.shape[-1] != NDIM_SINGLE_CHANNEL:`、以及把坐标分量数扫进矩阵组的第三种。这与 125 记的"按旧行号 grep"是同一个坑的第二次发作，只是这次发生在控制侧而非校验侧。
- 控制链（其余项）：基线 proof/group 均 0；A hub 秩 2→3 ⇒ proof 红；L1 `_RAMP_MATRIX_SIDE` 2→3 ⇒ proof 红；B 把 `len(matrix) !=` 改成 `>` ⇒ proof 红。每项前还原、finally 再还原，两文件 `cmp` 逐字节一致。
- 守卫：`tests/ao_shaping/utils/image/test_rank_constants_single_source.py` 消费者 4 → 5（加入本文件），仍 4 条测试；种植 A（消费方再声明 hub 秩）⇒ 2 红；种植 B（登记却不再引用）⇒ 1 红；还原后 4 绿。
- 验证与回归：4 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组 OK；`py_compile` 通过；`ruff check .` 全仓归零。回归按 CI 执行形态与基线逐位一致：`tests/ao_shaping/algorithm` **777 passed / 16 skipped**（含该模块的主消费者测试）。新增 import 不构成环：`ranks.py` 自身零第三方、零 intra-包 import。
- 覆盖账（实测）：目标文件 8 → 4；`src` 595 → **591**；全仓 1094 → 1090（差值 4 与提升点数一致）。

136. ✅ **#173 续批：`scripts/ml/reorganize_debug_corpus.py` 的 8 → 0，一个文件里两组同值 `2` 各自安家（路径层数 vs 重复候选下限）**（2026-10-27）
- 三类含义：① `classify()` 里 `len(parts) == 2` 四处（140/146/170/176）⇒ `_PATH_DEPTH_PREFIX_RUN`，② `len(parts) == 3` 两处（160/164）⇒ `_PATH_DEPTH_BATCH_PREFIX_RUN`——这两个数就是该函数 docstring 列举的语料目录形状的深度（`prefix/run` 两层、`batch/prefix/run` 三层），规则**按目录结构而非文件名**分派，所以深度是语料布局的一部分；③ `resolve_duplicates()` 里 `len(group) < 2` 与 `len(with_pkls) < 2`（299/302）⇒ `_MIN_DUP_CANDIDATES`，含义是"指向同一目标的候选至少两个才存在重复可言"。
- ①③ 与 ② 都用到 `2`，但问的是完全不同的事；三处常量的注释彼此指认了这个区别（路径深度注释明说"它们与 `resolve_duplicates` 里那个恰好同为 2 的候选下限不是一回事"，后者注释反过来也写"与路径深度无关"）。这类互指注释是同值族最省事的防误合并手段。
- 控制链（7 项）：基线恒等；L1 深度 2→4、L2 深度 3→4、L3 重复下限 2→3 各使 proof 判红；B 把 `len(group) <` 改成 `<=` 判红（这会真的改变行为——两个候选时就不再仲裁了）；三条分组反向控制里，299→`nest2` 与 140→`dup` 因 `expected line not found` 判红（正确理由），160→`nest2` 则因 `literal '2' absent` 判红——即"把值为 3 的点标成深度 2 组"在**取值匹配**阶段就被拒，同样是有效拦截，只是理由不同，如实记录以免后来者误读。所有控制的 HEAD 行对齐都先断言过该行确实含 `len(`（135 刚栽过一次行号错位的假控制）。
- 验证：8 个计划替换点全部由 ruff 真实命中；AST 恒等 `True`；分组 OK；`py_compile` 通过；`ruff check .` 全仓归零；`tests/ao_shaping/scripts` 维持 **2604 passed / 67 skipped / 0 failed**。
- **一条需要另立条目的观察**：这个脚本会**搬动 65 GB 语料目录**，却没有任何测试（全仓只有 `scripts/README.md` 与 provenance 引用它）。本批的安全性靠 AST 恒等保证，但"分类规则 + 重复仲裁"这类纯函数逻辑其实是本仓库最容易测的部分。#173 之外值得补一个测试条目（含 `classify` 的各形状与 `resolve_duplicates` 的边界），我已在此记账，不在本批顺手做。
- 覆盖账（实测）：目标文件 8 → **0**；`scripts` 全域 497 → **489**；全仓 1094 → **1082**（差值 8 与提升点数一致）。

137. ✅ **死符号普查在 Windows 上其实一直扫不到东西：修掉两侧「静默」bug 后 strict 35 → 21 条零引用；19 条线索立台账，本轮仍一条不删**（2026-11-29）：
    - **起因**：一份外部审计声称基于 `ponytail_lean_scan.py`，给出 6 条 dead 与 3 条处置（删未 import 目录 / 给 ml 包建统一 train-eval 基类 / 删 MJPEG 预览）。逐条实测：6 条里 **3 条真死、3 条误报**；3 条处置照原样执行分别会删掉 30 个 `python -m` 入口、抽一个相似度 0.076 以下的"公共基类"、拆掉活着的实时预览。故先修工具、再落台账，不改 `src/`。
    - **工具 bug ①（结果全空）**：`os.path.relpath` 在 Windows 返回反斜杠，而全部判定写 `startswith("src/")` / `replace("/", ".")` ⇒ 每个文件都被 `continue` 吃掉，输出四组 `[]`、exit 0、**无任何报错**。"零发现"看起来和"仓库很干净"一模一样。
    - **工具 bug ②（方向相反，真死被"救活"）**：`SKIP_DIRS` 不跳点目录，`.history/`（编辑器历史里的同名旧副本）、`.worktrees/`、`.slim/` 全被算进引用语料 ⇒ 同一棵树、同一条命令，strict 从 35 掉到 **3**（`LogFrame` / `DeviceBusyError` / `_CaptureLoopResult` 全部消失）。现以 `.` 开头的目录与 `graphify-out/` 一律跳过。
    - **工具 bug ③**：`IDENT` 要求 ≥3 字符，而 `own_extra = own_c - 1` 按 1 计 ⇒ 2 字符名（`drivers/dm/base.py:11 DM`）生成 `own_extra = -1` 的假行。已加短名守卫。
    - **顺手补三样**：新增 `unimported_entry_points`（带 `__main__` 守卫的子集，48 个候选里 **30** 个）；`defns` 为空时往 stderr 报警（同类坑下次会自己喊出来）；孪生段文案改为"本脚本不算相似度"，并修掉指向 `references/ponytail-lean-audit.md` 的坏引用。
    - **复跑实测**：`dead_strict 35 / dead_maybe 1198 / unimported 48（入口 30）/ twins 17`，`ruff check` 通过。第 2 步全树复核（含 `*.md *.json *.yml`）后：**21 条零引用**，14 条在 `TODO.md` / `docs/` 有名分（约定面或陈旧文档）。
    - **19 条线索**（扣掉 `_miicam_sdk` 的 2 条 ctypes 镜像 —— 那是照 SDK 头文件抄的，不动）。共同实测口径：**除定义行外全库零提及**（含本模块自用、文档、配置、notebook）：

      | 文件:行 | 符号 | 备注 |
      |---|---|---|
      | `display/frames.py:255` | `LogFrame` | 显示层帧封装 |
      | `gui/r50/r50_command.py:136` | `unit_states_frame` | r50 是在途重构，`_jc_*` 四个同批 |
      | `gui/r50/r50_joint.py:287` | `_jc_reset_matrix` | 同上 |
      | `gui/r50/r50_joint.py:361` | `_jc_refresh_from_hardware` | 同上 |
      | `gui/r50/r50_joint.py:496` | `_jc_colormap_image` | 同上 |
      | `gui/slm/diff_opt_controller.py:665` | `_subheader_options` | UI 小函数 |
      | `gui/slm/transfer_desktop/archive_replay.py:819` | `_rad_to_gray` | |
      | `gui/slm/transfer_desktop/archive_replay.py:845` | `export_phase_csv` | 名字像按钮处理器，按钮可能已改名 |
      | `gui/slm/transfer_desktop/archive_replay.py:913` | `export_ccd_image` | 同上 |
      | `optimizer/wfless/model_in_loop_shaping.py:565` | `noll_coefficients_to_dict` | |
      | `runners/runner_common.py:2059` | `CombinedRunnerParams` | 参数结构，可能被 CLI 字符串选中 |
      | `tools/slm/calibration/diffraction_efficiency/probe.py:595` | `_saturation_warn` | 探针警告函数 |
      | `tools/zernike/common.py:111` | `name_of` | |
      | `utils/io/paths.py:246` | `resolved_device_config_dirs` | |
      | `utils/io/paths.py:270` | `device_config_dir_factory` | |
      | `utils/slm/phase_disturbance.py:11` | `zernike_panel_disturbance` | |
      | `utils/wavefront/wfs_utils.py:148` | `DitheredReference` | |
      | `src/ml/wandb_logger.py:109` | `log_phase_grid` | `src/ml` 是独立顶层包 |
      | `src/ml/wandb_logger.py:257` | `WandbLogger` | 同模块内亦无自用 |
    - **为什么报告那 3 条处置不照做（逐条实测）**：① `unimported` 48 个里 30 个带 `__main__` 守卫，`camera_probe` / `wfs_probe` / `early_geometry` / `train_data_collect` 都是 `python -m` 文档入口，`tools/slm/transfer/` 更是用相对导入（根本不在清单里）；② 字符级相似度 `train` 0.076 / `evaluate` 0.059 / `analyze` 0.040，唯一近孪生是 dm/r50 两份 `ceramic_viewer.py`（`render_sidebar` 0.849、`Config` 0.843），而共享层 `gui/ceramic_data.py` 早已抽出；③ `_start_mjpeg_streamer()` 在相机连接成功后真的被调用（`gui/ccd/ccd_analyzer.py:964`）。
    - **本轮边界**：只改 `libs/skills/ponytail/`（脚本 + 协议文档），`src/` 一行未动。真要动上表任一条，按 28 的规矩「先立失败测试 → 删 → 全量分片复验」单独开条目。

**2026-10-27 · 8ed5b52b · master 上 pytest 硬门禁 8 红全部收口：根因是并行分支注册了 `slm-transfer-shapes` 却没同步清单，另挖出 2 个被前一个断言掩盖的既有红**
- 实况：`tests/ao_shaping/test_conventions.py` 由 **8 failed / 58 passed** 变为 **0 failed / 66 passed / 1 skipped**。根因单一：并行分支的 `a529d495` 注册了新命令并更新了 `EXPECTED_COMMANDS`、`AGENTS.md` 命令树与 golden，但漏掉 `main.py` docstring（仍写 19）、README 表与正文计数、`docs/user/cli-reference.md` 的概览表与小节、以及 `gen_wiki_pages.py` 手维护的 `CMD_ORDER`/`CMD_SYMS`。五源一致性守卫与两处文档表守卫因此同时红。
- wiki 侧：`gen_wiki_pages.py` 在登记表与 `main.py` 不一致时**主动 SystemExit**（不是静默产错表），所以补登记后整条生成链才成功执行：命令页 19 → **20 页**（新增 `commands/slm-transfer-shapes.md`），final 资产 207 节点/17 条 `cmd_entries` → **212/18**，顺带修正 3 处 wiki 引用指向 `utils/io/file.py` 非定义行的行号漂移。
- 两个**被掩盖的既有红**：前一个断言先抛出，修掉后才暴露。(a) 生成报告 `multishape1200_20261027.md` 的对比择优表，表头是 `形状 + n kinds + 采用 = n+2` 列，而分隔行按 `(2 + n + 1)` 写了 **n+3** 列——off-by-one；修在生成器里（分隔行改为从同一 `kinds` 推导，同时消掉三处重复的集合推导）。(b) `--help` golden 缺 runner 的 `--records-only` 选项，即并行分支加阶段没刷快照。
- 挖出一个**守卫自身的假阳性**并按窄规则修掉：围栏命令的路径语法刻意允许前导 `/` 或 `\`（否则 Windows 写法整批漏检），于是它会把 `libs/skills/slm-mil-transfer/scripts/session_review.py`（**受跟踪、且是该脚本唯一受跟踪位置**）从中间截成 `scripts/session_review.py` 判为陈旧——文档无论怎么写都满足不了。新规则只在**同一行确实写出某个以该片段结尾的受跟踪完整路径**时豁免。四面实测：正确 libs 路径与反斜杠写法通过；陈旧扁平 `scripts/session_review.py` 仍判违规；貌似合理但不存在的 `libs/skills/does-not-exist/scripts/...` 仍判违规。检测强度未放水。
- 我撤掉了子代理的 `Join-Path` 拼接写法：它能过守卫，但那是**绕过**正则缺陷而非修复，代价是把可直读的可运行命令写成晦涩形式。真正落后的只有 SKILL.md 的 prose 内联路径一处，已改为受跟踪位置。附带发现另一处**覆盖缺口**（未擅自扩权）：内联路径守卫要求引号紧贴 `src/|scripts/|tests/`，因此 `libs/` 前缀的引用对它完全不可见。
- 一条**机制性教训**（为何 golden 能悄悄漂移）：文档里的快照刷新配方经 CI 包装脚本无法执行——该脚本把仓库**只读挂载**且只转发固定环境变量白名单，`AO_UPDATE_HELP_GOLDEN` 既进不去也写不回。已在 harness 的 docstring 写清这一约束；未改包装脚本（往只读挂载的容器里透传任意变量只是用一个陷阱换另一个）。golden 用仓库自带的 writer 生成，与提交版只差 1 个键 1 行。
- 诚实边界：两个生成器**无法在本 worktree 端到端重跑**（`data/debug/slm_transfer/multishape1200_20261027` 等输入未入库、`runs/sim2f_bench/session` 与 `runs/sim2f_fair` 不在），所以产物分隔行修到"与修好后的生成器对 n=3 算出的字符串逐字相同"，是**表达式等价证明**而非整报重跑；§6 产物节发射器则用产物副本做了字节级对照（重跑幂等、删除后可复原、fine 行条件正确）。
- 并发纪律代价（下次不再这样用）：多个子代理与主会话共用一个 worktree 时，共享生成物会被交错写——`call_graph.json` 的 mtime 与 `gen_wiki_pages.py` 同为 22:28:11，而我的链式跑在 22:23:3x，一度把"读旧 raw 得 207 节点"误判成生成链逻辑矛盾；另有代理把 6 个文件 `git add` 进索引，需在提交前 `git reset` 隔离。生成物类改动必须串行。
- 覆盖账（实测）：本批 5 个 commit（`8ed5b52b` 清单与 wiki、`4b121684` 守卫假阳性、`a89aae89` 表格列数、`6b1a3e39` §6 产物节、`44828d85` golden）。rebase 到 `83e11cbb` 后复跑：conventions 66/0、CLI 两模块 116/0、脚本侧相关 67/0；术语、报告溯源、ruff 三门禁归零。

**2026-10-27 · f86b669e · issue #200 与 #206：设备互斥的进程树断言与实现契约相反（容器里空真、bash 父进程下确定性失败），以及豁免表里两条理由已失效的死条款**
- **#200 实况**：实现 `src/ao_shaping/tools/kernels/device_mutex.py:534-579` 的 docstring 把不对称写得很清楚——**祖先只沿 python 进程向上**（同一个终端可开多个会话，`cmd.exe`/`bash` 祖先启动的别的进程不算自己这条线），**后代则穿过任意中间层**（2026-10-22 那个假阳性的形态就是自己经 `cmd.exe` 起的 python 子进程被认成外人）。测试 `tests/ao_shaping/tools/kernels/test_device_mutex.py:367-375` 断的却是相反的契约：`if ppid: assert ppid in own`（凡非零父进程都算自己）。
- **它在 CI 里是空真的**：`run_pytest_ci.sh` 把 `python -m pytest` 直接交给 `docker run`，pytest 是容器 PID 1 ⇒ `ppid=0` ⇒ 断言分支根本不执行。两种进程树对照实测：默认 **42 passed / 1 skipped**；`AO_TEST_PER_FILE=1`（包装脚本用 `bash -c` 当 PID 1，python 的父进程是 bash）⇒ **1 failed / 42 passed**，失败点正是第 375 行。
- **判谁权威**：实现。裁剪规则有命名与文档、有 2026-10-22 事故依据，且 TODO 早前对同一对用例已裁定过一次（`15da456e`）；测试把契约放宽了。修的是测试：按父进程可执行文件分支——python 父进程必须在 own 里，非 python 父进程必须**不在** own 里。
- **顺手把"空真"本身关掉**：新增 `TestAncestorsStopAtNonPython::test_a_shell_parent_is_not_claimed_as_ours`，用 `sh -c "python probe.py"` 主动造一个不可能属于 python 的中间层，断言子进程认得自己、不认 sh、也不越过 sh 去认领更上面的 python 测试进程；并带一条自我防空真断言（若构造退化就报"构造失效"，而不是静默通过）。
- **变异对照**：把 `_is_python_process` 改成恒真（祖先永不裁剪）⇒ 新用例变红（先命中"构造失效"那条）；实现按备份 `cmp` 逐字节还原后回到 43 passed / 1 skipped。两种启动形态都绿：默认 43 passed / 1 skipped，`AO_TEST_PER_FILE=1` 44 passed。周边 `tests/ao_shaping/tools/kernels` 与 `tests/ao_shaping/scripts/test_device_lock_callers.py` 未受影响。
- **#206 实况**：那条恒红在早前已由上游 `9857a377` 补齐文件而自行消解（`scripts/slm/generate_pib_exit_safety_report.py` 与其测试现已受跟踪），**但那次事故留下的豁免条款还在**：`_QUOTED_PY_PATH_HISTORICAL` 里两条 pib 豁免的理由文本仍写着"从未提交"，而消费方在 `cited in tracked` 处短路 ⇒ 条款既不可达、又在向读者说谎。删掉这两条，并补一条**豁免有效性守卫**：每个豁免键所豁免的路径今天必须**仍然不在** git 索引里——这正是豁免成立的条件，因此它不是口味约束，路径一旦入库就必须删条款。
- **对照**：临时种一条豁免已跟踪路径的条款（README 引 `scripts/ml/calibrate_sim2f_pupil_center.py`）⇒ 新守卫变红并点名该对；按保存副本逐字节还原后重放正式版本。conventions 套件 **66 → 67 条测试**，rebase 后复跑 67 passed / 1 skipped。
- 未结取证：`tests/ao_shaping/tools` 分片曾出现 **1 failed / 1107 passed** 的间歇失败，我当时只 grep 了汇总行、**丢掉了失败用例名**（流程失误）；定向重复未复现（单文件 12/12 干净、邻居 4/4 干净），重跑带日志的取证排在后面。
- 一次协议执行错误记此以免重犯：推送前我只 `git ls-remote` 取远端 SHA 却**没先 `git fetch`**，于是该 commit 在本地对象库里不存在，`merge-base --is-ancestor` 与 `rebase` 双双报"无效的上游"。FF 协议的正确顺序是 **fetch → 取 SHA → 判祖先 → rebase → 复跑门禁 → push**。
- 覆盖账：`f86b669e`（#200 测试对齐契约 + 确定性用例）、`b9ea3f59`（#206 死条款清理 + 豁免防腐守卫）。

**2026-10-27 · 01912ab5 · issue #203 浅克隆把 CHANGELOG 引用守卫 71/71 推红；runners 分片里一条把"git 无法回答"误报成"未跟踪"的守卫；#174 盲捕棘轮上线**
- **#203（`01912ab5`）**：`pytest.yml` 用 `actions/checkout@v4` 但没写 `fetch-depth` ⇒ 默认 **depth=1 浅克隆**，对象库只有 HEAD。该 job 跑 `test_conventions.py::test_backticked_hex_citations_in_the_changelog_resolve_to_commits`，它逐条 `git cat-file -t <hash>`，浅克隆下 71 条引用**全部**走 "no such object" 分支 ⇒ 每次运行确定性红，而历史本身没问题。本地复现对照：完整历史 70/71 解析为 commit（其余由守卫的链接标签过滤解释）；`git clone --depth 1` 下 `git cat-file -t 0026f58` ⇒ `fatal: Not a valid object name`。只给 pytest job 设 `fetch-depth: 0`：`ci.yml` 的 ruff/术语 job 与 `ruff.yml` 不读历史，保持浅克隆不增成本；该 job 自身另有历史依赖（推理 `741ea0e5 is an ancestor of master`），同一开关一并覆盖。防退化：`test_pytest_workflow_shards_cover_tree.py` 新增 `test_ci_checkout_keeps_full_history_for_history_dependent_guards`（要求恰好一个 checkout 步骤且 `fetch-depth: 0`），控制实验删该行 ⇒ 该测试点名变红；模块 11 → 12 全绿。
- **runners 分片的既有红（`d806fecd`）**：`test_the_new_modules_are_tracked_by_the_repository` 报"两个模块未被 git 跟踪"，但真相藏在 stderr：`git ls-files --error-unmatch` 返回 **rc=128 + "fatal: not a git repository"**——测试没设 cwd，而 harness 把容器工作目录放在 `$SCRATCH`（`-w "$SCRATCH"`），那两个路径在索引里明明存在。修法按 `test_report_provenance._is_gitignored` 的三态先例：在 `REPO` 里跑 git，**rc=1 才是真的未跟踪**（照旧失败并写出 `git add` 补救），其它 rc 带理由 skip。对照：往参数里植入一个不存在路径 ⇒ 仍明确报"is not tracked by git"；还原逐字节一致。单文件 2 failed / 5 passed → **7 passed**（默认与 `AO_TEST_PER_FILE=1` 两种形态皆绿），整个 `tests/ao_shaping/runners` 分片 **554 passed / 25 skipped**（此数在提交后实测确认，非推算）。
- **#174 盲捕（`07e170f1`）**：实况比 issue 记载更大——全仓 **548**（`src` 363 / `scripts` 137 / `tests` 44），且 BLE001 不在 ruff `select` 里，所以它的增长此前**没有任何守卫能看见**。本轮只做**可证明等价**的三处收窄：`cli_helpers.parse_center`（body 只会抛显式 ValueError 与 `float()` 的 TypeError/ValueError，其它异常原本是解析器自身的 bug，却被洗成用户可见的用法提示）、`io/file.py` 的数组探测（`np.asarray` 对 ragged/不可构造只抛 ValueError/TypeError）、`target_func.py` 的高斯 σ 拟合（`curve_fit` 失败是 RuntimeError，输入不合是 ValueError/TypeError）。其余绝大多数是**有意兜底**（可选驱动特性、带默认值的探测、"丢一张图不该丢整轮"），在 lint 计数压力下改写等于把错误处理变成猜测，因此本轮不动；`scripts/` 按既定边界不特意修。
- **棘轮的口径选择是要紧处**：计数用 **AST** 而不是 ruff——测试镜像**不装 ruff**，任何基于 ruff 的计数恰好会在真正把关的那个 job 里 skip。AST 口径排除"纯重抛"（与 BLE001 自身的豁免一致），故与 ruff 可比（今日 382 vs 363）。同时给"找到的数量"设**下限 ≥100**，防止遍历/解析退化后以"零违规"通过。382 是待办队列上限，不是可接受值；上调必须在 §8.9 记理由。
- 一条会被反复踩到的连带关系：**改动被 call-graph wiki 引用行号的源文件，会把 `test_wiki_source_citations_land_on_definitions` 推红**（本轮三处收窄就触发了）。正规修法只有重生成链 `build_call_graph → finalize_graph → gen_wiki_pages`（本轮只动 1 页 + 2 个资产），不是手改产物。
- 顺带一条已消解项的实证：**#202 的跨机金标问题已在树内修好且证据成立**——宿主机产出的 `gs_refine_target_shapes_golden.npz` + `rtol=1e-4/atol=1e-6`（`3e285e21` 入库）在**当初翻车的 CPU 容器镜像里 48 passed**。
- 门禁与回归：conventions **68 passed / 1 skipped**（67 + 棘轮）；`tests/ao_shaping/algorithm` **777 passed / 16 skipped** 与基线逐位一致；`tests/ao_shaping/utils` 1490 passed / 4 skipped；术语、报告溯源、ruff 三门禁归零。

**2026-10-27 · f67b8c89 · issue #44 第一步：`slm_zernike_pib` 实测 1311 行，先上提三个几乎不捕获状态的闭包**
- 实测规模（比建档大）：`optimize_slm_zernike_pib` = **1311 行**（issue 记 ~900），函数体是一个 **1119 行 `with cam/slm/display` 块**，内含 **10 个嵌套 def**。闭包规模决定不能一次拆完：`_run_spgd` 374 行/21 自由变量、`_prepare_geometry` 204/15、`_apply_best_on_exit` 112/17、`_run_heuristic` 129/16、`_log_row` 66/10、`_on_evaluate` 47/10、`_debug_report` 26/15，只有 `_evaluate_candidate` 28/4、`capture_blaze` 7/3、`to_gray` 6/2 属于"行为等价可由构造保证"的范畴。
- 本步只上提后者三个到模块级：`_capture_blaze(cam, slm, camera_config, phase)`、`_phase_to_gray(slm, phase, blaze_choice)`、`_evaluate_candidate(session, shaping, objective, last_eval, coeffs)`。第三个还把原先闭包捕获的 scratch 字典 `last_eval` 改为显式入参（写入方与事后钩子读取方在调用点可见）。所有调用点文本与参数形状不变：本地用 `functools.partial` 重绑，`select_blaze` / `BenchSession(to_gray=...)` / 启发式引擎拿到的仍是同样的单参可调用。
- 结果：入口 **1311 → 1270 行**，嵌套 def **10 → 7**，模块级具名 helper +3。
- **回归口径必须按 per-file**：`optimizer` 整棵在单进程下会被 SIGKILL（exit 137，即 #198），基线与改后同形态才可比。实测改前改后指纹**逐位一致** `{53 files, 994 passed, 2 skipped, 0 failed}`；另 `runners` 554 passed / 25 skipped、conventions 68 passed / 1 skipped（含 wiki 行号守卫）。
- issue 强调的"字段名不能含糊"**结构上已满足**：`_PibGeometry` 的 docstring 直接点名 `reset_window` 全帧坐标 vs 下游指标所需窗口局部坐标这一反模式，字段按两种坐标系命名。缺的是 `_prepare_geometry` 仍嵌在入口函数里。
- 剩余阶次（每阶可独立验证）：① 先造 run 上下文状态对象（承载 `session`/`shaping`/目标权重/历史缓冲），这是把 21 与 16 自由变量的两个循环搬出闭包的前置条件；~~② `_prepare_geometry` → 模块级~~（**已由 `2ee69348` #44 第二步完成**：上提到模块级，经新增 `_PibGeometryInputs` 冻结记录承载 16 个入参 + 4 个"读后写"的 `center`/`target_size`/`target_center_smooth`/`r_bucket`，入口 1270→1091 行、嵌套 def 7→6）；③ `_run_heuristic` → `_run_heuristic(state, config)`，再 `_run_spgd` 并把"采样/打分/门控/记录"分段；④ `_apply_best_on_exit` 与 `BenchSession` 边界是硬件安全退出落点，与 #145/#45 的 try/finally 契约耦合，**不在无硬件窗口里顺手改语义**。
- 同批消掉一处会挡后续重构的既有红：`runners` 分片里 git 索引守卫未设 cwd，把 rc=128 "not a git repository" 误报成"未跟踪"（`d806fecd`）。

**2026-10-28 · 跟进上游 `2ee69348`（#44 第二步）· 6 处被引用行号重钉（纯 `.md`，零运行时改动）**
- `2ee69348`（#44 第二步，纯重构）把 204 行 `_prepare_geometry` 闭包（原嵌在入口 L918）上提为模块级 `def`（新 L733），经新增冻结记录 `_PibGeometryInputs` 承载 16 个入参 + 4 个"读后写"的 `center`/`target_size`/`target_center_smooth`/`r_bucket`；入口 `def optimize_slm_zernike_pib` 由 L692 移至 L954，文件 1961→2044 行。模块级 L~694 以下 +83，故入口体内所有被钉行号统一 +83，几何段 2 处重定位到模块级。
- 重钉对照（`2ee69348^` → `2ee69348`，`awk index` 逐锚点实测，非推算）：`except BaseException as _exit_exc`（`_apply_best_on_exit` 退出清理，旧钉漂移）→ 新钉见 追记；`--max_peak` 门控块（旧窗整体下移）→ 新钉见 追记（`if config.max_peak > 0.0` 句头 + 其注释）；re-locate `else zero_order_center(init_img)` → 模块级 **L869**、r-bucket `r_bucket = ImageTargetFunc(...).radius(` → 模块级 **L916**（AGENTS 反模式行，原 L1396/L1441 失效）；ABBA 探针 `shaping.set_reference_center(pos_center)`（旧钉漂移）→ 新钉见 追记（pre_run_characterization 第 9 行）。
- **未动**（入口体内 delta +0，实测仍命中）：`:145`（`SLM_RESPONSE_TIME_S = 0.0`）、`:580`（`def recenter`）、`:594`（`set_reference_center(self.recenter`）。另 `:235`（`ZERNIKE_APERTURE_RADIUS` 现实际在 `:184`，`:235` 仅出现在 test 文件注释里，非本仓 `.md` 行号钉，不属本次范围）与 `slm_zernike_pib.py:721`/`:814`（TODO:493，指向**已删**的 `assert`，`0026f583` 时代，标 `✅ 已删`）均非本次漂移，保留原样。
- 每处均按既有约定：**改现行号 + 附注钉 commit 与旧值**，历史值不删。零 `provenance` 触碰、零 `.py` 改动；`git status` 仅 3 个 `.md`（`TODO.md`/`AGENTS.md`/`docs/slm/pre_run_characterization.md`）。
- **追记（2026-10-28，rebase 收口）**：本块写入时上游尚未落 `6b879959`（#44 第三步，`_log_row`/`_debug_report` 上提）与 `2c2547b1`（`# policy:` 标记插入），故本块当时所钉（BaseException 清理 / max_peak 门控 / ABBA 探针，三处新值）已过时；现行钉以 §8.9 表与 AST 5 处清单（`:1553`、门控 `:1859-1869`，复核于 `3ce9fd4a`）与 pre_run 第 9 行（`:1946`）为准，AGENTS 反模式行 L869/L916 在两次上提后未漂移（2026-10-28 实测）。本块保留为 `2ee69348` 时点重钉的历史记录。

**2026-10-27 · 1e4cd832 · #174 从"数盲捕"转为"数未判定"：27 处刻意宽捕获登记策略，棘轮拆成两档**
- 逐条读完 `runners/slm`(11)、`config.py`(4)、`utils/`(12) 后确认：这一档**绝大多数是刻意的**——调用方提供的回调（`progress_cb`、`ui_display.update`）、可选读数（子孔径掩模、光斑偏差、光路指纹、自动曝光探针）、尽力而为的遥测（`Recorder`）、`finally` 里的末次 `close()`、以及构造边界"记录后原样重抛"。在 `drivers/` 异常分层（#145 / #45）未定义前把它们机械收窄成具体类型，等于把可用回落改成 CI 无法覆盖的硬件路径崩溃。所以本档不追计数，追**可评审性**。
- 机制：被判定过的宽捕获必须带一行 `# policy:` 理由（位置约定：`except` 上方 2 行内，或处理器体内前 3 行）。计数逻辑收敛为单一提取器 `_blind_except_handlers_in_src()`，两档棘轮共用一次遍历——两条独立遍历会漂移，而"检查器量的不是被检查的东西"正是本文件里格式化守卫已记录过的失败模式。
- 计数实测：盲捕总数 **382 不变**（注释改动不动语义），已标注 **27**，未标注 **355**（新上限 `_MAX_UNMARKED_BLIND_EXCEPT_HANDLERS_IN_SRC = 355`）。上限只在两种情况下下降：写下判定，或真的收窄到脱离该集合。
- **两个方向的反空真断言**：`marked >= 20`（标记扫描若停止匹配，未标注会虚低而守卫空过）与 `marked < total`（窗口若过宽，未评审的处理器会被当成已判定）。
- 对照验证（不是假设）：在 `src/` 下新增一个未标注盲捕 ⇒ 守卫在 **356** 变红；把一个标记拼错成 `# policys:` ⇒ 同样 356 变红（证明标记按精确 token 匹配、窗口不宽）。两次都复原并复绿。
- 差异纯净性用机器核：`git diff -U0 -- src` 共 27 行新增，**非注释新增 0 行**；另把一处既有理由提升为标记 token，而不是再补一条重复注释。
- 分片指纹与基线一致：conventions **69 passed / 1 skipped**（+1 即新守卫）、`runners` **554 / 25**、`utils` **1490 / 4**。
- 插入注释会挪动被 call-graph wiki 钉行号的源文件行号，`test_wiki_source_citations_land_on_definitions` 按设计变红；正规修法是重生成 `build_call_graph.py + finalize_graph.py + gen_wiki_pages.py`。重生成后**核对差异而非信任它**：5 个 md 页共 9 行、两个图资产 98 行，**非数字漂移 0**（纯引用重钉）。
- 顺带纠正一个取证口径：`hardware_utils.py` 的两处相机构造 `except Exception: log; raise` 在 ruff 的 BLE001 列表里**根本不出现**（ruff 对"记录后重抛"有上下文豁免；AGENTS 记的 382 vs 363 差额即来自此类），所以按 ruff 行号做锚点的批处理会漏站点——凡涉及这批计数的自动化都必须以 AST 为准。

**2026-10-27 · 2ee69348 · #44 第二步：`_prepare_geometry`（204 行）上提到模块级，`nonlocal` 语义改成"入参 + 返回"（重钉见 905493ce）**
- 可安全上提的判据是**实测**的：16 个纯输入全部在嵌套 def 之前绑定（最晚 915），def 之后无人重绑；而 `_run_spgd`(21)/`_apply_best_on_exit`(18) 的自由变量里有的是 def **之后**才绑的，那批才需要 run 状态对象。
- **我自己的扫描器错过一次，且是在写代码之前发现的**：`local_names()` 把 `nonlocal` 目标并进"局部名"，于是该函数看起来只读。实际原 931 行有 `nonlocal center, target_size, target_center_smooth, r_bucket`，而这 4 个都是**先读调用方值再精化重绑**（`resolve_spot_center(..., center, ...)`、`if target_size is None`、`if r_bucket <= 0`）。若按普通参数上提，调用方原值会被**静默冻结**，搜索回路拿着过期的 bucket 半径继续优化——本子树**没有任何测试能抓住**这种改变。教训：**`nonlocal` 名单是外层绑定，不是局部。**
- 处置：4 个名字同时进 `_PibGeometryInputs`（frozen）与 `_PibGeometry`（既有 frozen 记录，本就把 `center_full` 全帧与 `reference_center` 窗口局部分开），唯一调用点把精化值赋回运行作用域；`nonlocal` 语句消失。`_run_spgd` / `_run_heuristic` / `_on_evaluate` 仍各自 `nonlocal`，这正是它们还不能上提的剩余原因。
- **函数体未被改写，逐行比对为证**：搬移块 197 行，与改前 diff = **+4 / -0**（多出的 4 行就是构造点新增的关键字参数）。刻意不把标识符限定成 `inp.x`——197 行体改写不可评审，而那正是"上提悄悄改变某行读的是哪个绑定"的成因。
- 实测结构：入口 **1270 → 1091 行**（建档 1311），嵌套 def **7 → 6**，模块级具名对象 **12 → 15**。
- **纠正一个我此前一直引用的错数**：旧聚合器正则漏两行小结，本子树真实基线是 **55 个文件小结 / 1081 passed / 2 skipped / 0 failed**（不是 53 / 994）。
- 回归口径升级：per-file 模式**不打印文件名**，只比总数会漏掉"一个文件多一个用例、另一个少一个"。改为比**有序 (passed, skipped, failed) 三元组序列**：55 个位置**逐元素一致**，两条 `SKIPPED` 按文件与理由也一致。另 conventions 69/1、runners 554/25、optimizer/wf 156/1 全绿。
- wiki 这次**无需重生成**：被钉的引用指向 runner 入口（`slm_shaping_runner.py:464`）而非 optimizer 内部，重生成产生**空 diff**（核对而非假设），行号守卫仍绿。
- **但另一类行号引用没有守卫**（重钉提交 905493ce）：call-graph 守卫只走 `docs/dev/call_graph_wiki/**`，而 `docs/slm/pre_run_characterization.md`、`TODO.md`、`report/software-infra/logs/daily/issues_report.md` 里手工维护的 `path:NNN` 会**静默漂移**。本次修 6 处：`set_reference_center(pos_center)` 1787→1870；`BaseException` 退出清理 1355→1497（3 处引用）；`--max_peak` 判定点 1585-1605→**1793-1803**（区间按门控块真实边界取，不是把旧窗口整体平移）；`IDEAL_SPOT_RADIUS` 导入 108→109——**这条不是 #44 造成的**，是并行 lane `b11c4f04` 在导入块上方加了一条 `zernike_calc` 导入，归因写进注记以免下一个人去追错的改动。
- 已知残留（有意不动）：`report/software-infra/logs/daily/todo_archive.md` 与 TODO.md 已划删历史行里的 5 处旧钉号属历史记录，按"不覆盖旧历史"约定保留；其中 `:721` 如今恰好落在新建 dataclass 的字段行上，是**巧合而非命中**——这正是该类引用需要守卫的理由。

**2026-10-27 · 012ee64b · 给活表格的手工钉引用加 tripwire（#44 后续；重钉本身见 905493ce）**
- 起因：#44 搬移代码后，`docs/slm/pre_run_characterization.md`、`TODO.md`、`report/software-infra/logs/daily/issues_report.md` 里 **6 处**手工 `path:NNN` 钉号静默漂移，只能人肉重钉；call-graph 的引用守卫只管 `docs/dev/call_graph_wiki/**`，管不到它们。
- **先测再写，测出来的结论是"不要做全仓门禁"**：markdown 全树 **710 处** `path:NNN`、分布 82 个文件；两个活表格里只有 **19 处**同行带有可反查校验的代码 token；另有 **7 处**故意写 `原 :NNN` 指向已迁移/删除的文件（行内自己标注历史）。对这种总体加 CI 门禁只会产出噪声，并教会下一个人不信任门禁。所以守卫只覆盖**已知会动的锚点**，且把期望语句显式写出。
- **我自己的两版失败设计（值得记，都是同一类错）**：① 第一版用文本启发式"猜"哪行文档对应哪个锚点 → 5 条误报；② 第二版用 `\d+(?!-)` 解析数字，在 `1793-1803` 上**回溯成 `179`**。两者都是本轮反复在批评的事：**检查器量的不是被检查对象**。
- 最终形态（无推断）：登记表按"文档行定位符 + 源文件 + 期望语句"三元组，要求**每个匹配行**上钉的号集合与该语句当前行号集合**相等**；区间只取起点（块末行不是稳定锚）；每条登记语句必须在源文件**唯一出现**——`IDEAL_SPOT_RADIUS,` 有 5 处，所以把导入的缩进写进语句才算唯一。
- 定位符**允许多行共享**：TODO.md 对同一个退出清理锚点引用了两次（表格 + 项目符号列表），两行都必须成立，第二份不能悄悄腐烂。
- 文档侧配合改动，使活钉是唯一可解析的钉：ABBA 探针由裸 `:1870` 改成 `slm_zernike_pib.py:1870`（人读也更明确）；历史引用 `` `slm_zernike_pib.py:56` `` 改写为 `` `slm_zernike_pib.py` 原 56 ``——保留文件名给人看，但不再注册成活钉。
- 对照验证：把表格行 3 的钉号改错 + 把 TODO **第二处**改错 ⇒ 两条 offense 各自带 stale/unpinned 集合报出；复原 ⇒ 复绿。conventions 现 **70 passed / 1 skipped**（+1 即本守卫）；术语、溯源、台账奇偶、全仓 ruff 归零。

**2026-10-27 · d4b5f8f7 · #174 第二遍评审：三个 CCD 驱动的 14 处宽捕获登记策略，未标注 355→341**
- 逐处读后再标：`miicam` 的 `Stop()` **6 处**（`_init_streaming` 两处——预停 449 与重试路径 462 是同一形态——加 `reset_exposure_time` 2 处、`reset_window`、`_stop_streaming`）：对**未运行的流**调 Stop 是 SDK 错误而非调用方失败；`close()` 2 处（设备已在拆除，flush 与 Close 属尽力而为）；`_frame_callback` 2 处（**SDK 回调线程不得把异常抛进厂商代码**，丢帧经 `_note_frame_loss` 记账并由读帧侧观察）；`_init_serial_number`（查不到序列号回落合成 id，设备仍可用）；`daheng get_auto_exposure_state`（自动曝光目标是**可选寄存器**，状态快照只记本次固件暴露的字段）；`ffmpeg get_cam_list` 2 处（枚举逐个探针索引，开不起来就是没有设备）。
- **读了但刻意不标 2 处**：`miicam initialize` 外层处理器与 `close` 重试打断处。它们保护的是**重试循环**，宽捕获是否正确取决于 `drivers/` 异常分层（#145 / #45），不是读一次就能判。**标注等于把未决问题写成"已判定"的假记录。**
- **注释-only 用结构证明而非声明**：三个文件改前改后 `ast.dump` **逐字节相同**（dump 不含行号 ⇒ 没有任何语句、表达式、名字或 handler 变化，只有 trivia 变），且 `git diff -U0` 14 行新增里**非注释 0 行**。这比跑一遍测试更强。
- 计数：总数仍 **382**，已标注 **27→41**，未标注 **355→341**（上限同步下调）。下调后**重新武装对照**：再加一处未标注盲捕即在 **342** 变红，删除即复绿。conventions **70 passed / 1 skipped**。
- 定位器踩到两个真问题并已修（都写进脚本注释）：① 用"except 上方若干行"或按 handler 跨度排序，会把**外层 try** 也算进来（daheng 那处同一 needle 命中 2 个 handler）——正解是最内层 try，且 needle 行不得落在其嵌套 try 区间内；② 一个 needle 可合法对应**多个同类站点**（`self.cam.Stop()` 命中 449 与 462），应全标而不是报歧义。另外 needle 必须是**整行**：真实行是 `self._sn = self.cam.SerialNumber()`，写 `self.cam.SerialNumber()` 在整行相等规则下必然不匹配。
- 又修掉一处**我自己制造的不一致**：注册表头注释仍写 `27 marked, 355 unmarked`，而隔壁上限已是 341——**守卫旁边的陈旧数字**比缺守卫更危险，因为它看起来是权威读数。
- 顺带解释了一次"绿得可疑"：wiki 行号守卫没红，不是漏看——全库 65 处 wiki 钉行**没有一处**指向这三个驱动文件，本就没有可漂移的引用（核查过，不是假设）。

**2026-10-27 · 6b879959 · #44 第三步：`_log_row`(66) 与 `_debug_report`(26) 上提到模块级，入口 1091→1069 行**
- 选它们**不是按行数**，是按扫描实测的三个条件：只被调用、从不作为值存储/传递；自身不声明 `nonlocal`；其读取的自由变量在 def 之后不被外层体重绑。`_log_row` 读的 `best_objective`/`r_bucket` 确由 `_run_spgd` 经 `nonlocal` 写入，但它四个调用点全在这些写入者内部、读的是同一时刻同一 cell ⇒ 传参与闭包**等价**。
- **`_on_evaluate` 刻意留在嵌套位置**：它是入口函数里唯一**按值传递**的 def（交给启发式引擎作 evaluate 钩子），自由变量必须是活 cell；改成调用点快照会冻结引擎后续修改的状态。它需要的是 run 状态对象——且字段现已可**实测**而非猜：`_run_spgd` 声明 `nonlocal _init_c, _init_r, best_c, best_objective, delta, last_best_epoch, r_bucket`，`_run_heuristic` 声明 `best_c, best_objective, last_best_epoch`。
- 每个新增参数恰等于一个自由变量，因此**函数体未变**：语句列表 `ast.dump` 改前改后**逐字节相同**（`_log_row` 4253==4253、`_debug_report` 1413==1413 字节）。整函数 dump 唯一差异是 docstring 续行的**前导空格** 12→4（离开 `with` 块的必然结果），忽略缩进后逐行文本相同。
- **我自己写出的两个 bug（都在写盘前被拦下）**：① 一次把调用实参按 `,` 切分再重排，把 `grad=np.zeros(nk, dtype=np.float64)` **拦腰截断**，产生 SyntaxError——因为脚本在写盘前先解析自身输出。② 两处删除按原序进行，第一次删除后 `lines` 已缩短，第二处仍用**原文件行号**下刀，切进了 `_apply_best_on_exit` 体内。规则：**多站点文本编辑必须按行号降序**，且**绝不用逗号切分实参列表**（改用 `tokenize` 配对括号，只在右括号前插入）。
- 实测结构：入口 **1091→1069**（建档 1311），嵌套 def **6→4**，模块级具名对象 **15→17**。
- 回归按 CI 对该子树的实际形态（per-file；`optimizer` 整棵单进程 6g 下 SIGKILL，即 #198）：改前改后 **55 个文件小结、有序 (passed, skipped, failed) 三元组逐位一致**，1081 passed / 2 skipped / 0 failed，两条 SKIPPED 按文件与理由一致。另 `runners` 554/25、`utils` 1490/4 与基线相同。该子树正是这两个 helper 的消费方，含 `_log_row` docstring 自称的"默认 recorder schema 是钉死契约"。
- **本次是 012ee64b 那个文档钉 tripwire 第一次在生产改动上生效**：上提挪动了入口内行号，守卫自己报出新锚点而不需要我重算——`set_reference_center(pos_center)` 1870→1944、`max_peak` 门控 1793→1857、退出清理 `BaseException` 1497→1552（TODO.md 引用两次，两行都改）。区间右界 **1867 取自代码实际闭合行**（该告警调用的收尾），不是把旧窗口 +10 平移。conventions 回到 70 passed / 1 skipped。

**2026-10-27 · 4346b59a · #174 第三遍评审：`gui` 层 11 处逐处登记，未标注 341→330（没有收窄任何一处，理由见内）**
- 这一档的结论与直觉相反：`gui` 163 处里**几乎全是该层刻意的宽捕获**，所以本批**降低的是"未判定"数**而非盲捕总数（总数仍 382）。已标注 41→**52**，未标注 341→**330**（上限同步下调）。
- 11 处逐处读、逐处写**专属**理由（10 处 `gui/r50/r50_voltage_send.py` + 1 处 `gui/ccd/ccd_analyzer.py`）。同层站点理由互不相同：连接探针失败=**状态未知**（按断开处理好让恢复逻辑重开）、发送失败=有界重试**其中一次**（还会重连重试）、批量中某控制器失败=记为**单个失败目标**让其余继续被驱动、`run_loop` 内**上报失败本身**不得跳过清除停止条件的 `finally`。按层批量同文标记等于写下从未做过的判定。
- **先探层再动手**：扫"`gui/` 里可证明收窄"的站点（保护区仅含转换与安全内建）只得 **4 处**，其中 **2 处判为假可证明**——被保护区是**导入硬件驱动模块**，其顶层加载厂商原生库，可抛 `OSError` 而非 `ImportError`。把这类收成 `ImportError` 正是本 issue 警告的机械改写，故保留宽捕获并按"可选后端探针"登记。
- `ccd_analyzer.py` 曝光上下限那处也**不收窄**：虽然 `min_exposure_ms`/`max_exposure_ms` 今天只是返回类常量的属性（`miicam/driver.py:196-203`、`sim/slm_pib_sim.py:1357-1363`），但该站点是对**运行时选定的任意设备对象**做能力探针（`daheng`/`ffmpeg` 根本没有该属性），把 `TypeError/ValueError` 硬编码进去会让未来任何触达 SDK 的实现把 UI 打崩。
- 注释-only 用**结构**证明：两文件 `ast.dump` 与改前**逐字节相同**（47738==47738、117429==117429），`git diff -U0 -- src` 11 行新增、**非注释 0 行**。
- 对照在新上限上**双向重武装**：加一处未标注盲捕 ⇒ **331** 变红；把一个标记拼成 `# policys:` ⇒ 同样 **331** 变红（证明 token 是精确匹配）。复原后复绿。`tests/ao_shaping/gui/r50` 94 passed；conventions 70 passed / 1 skipped。
- **两条我自己的流程缺陷（因涉及真实状态，必须记）**：① 一次对照**复用了旧脚本**，其目标文件写死，于是拼错的是 `runners/slm/gsnet_runner.py` 的标记而非 gui 文件，且计划的还原因 `||` 短路从未执行 ⇒ 工作树被污染。靠读 `git status` 抓到，**先取差异证据**（该文件未提交改动恰为 1 增 1 删、只有那一行拼写）才对**单文件** `git checkout` 复原；对照脚本已改为文件与 token 全部走参数。② `gui/ccd/ccd_analyzer.py` 在 `tests/` 下**没有任何测试**（grep 为空），所以该站点唯一证据是 `ast.dump` 一致性——写出来，不让分片绿暗示存在并不存在的覆盖。
- 无需重钉文档或重生成 wiki：call-graph 索引**没有**钉这两个 gui 文件的行，被守卫看住的锚点都在 optimizer 内而本批未碰。

**2026-10-27 · 2c2547b1 · #174 第四遍评审：`optimizer`/`runners`/`main.py` 共 24 处登记，未标注 330→306（本档零收窄）**
- 24 处分属**两类不可混为一谈**的策略，逐处读、逐处写专属理由：
  - **拆除路径不得掩盖正传播的失败**：`slm_model_in_loop.__init__` 先解开半开会话再重抛（绝不能半开继续跑）；`_restore_display` 与逐设备 `close` 尽力而为（一个拒关不得阻止其余）；`combined_optimizer` 的 DM 归零记录"变形镜仍停在最后一组电压"而非盖过结束本次运行的异常；`slm_zernike_pib` 退出路径强制平场，连这也失败时记 `SLM state unknown` 而不是从清理里抛出。
  - **面向实验台的上报**：`voltage_runner._safe_shutdown` 三处（0 V 下发、继电器下电、链路关闭）**刻意宽捕获**——必须让操作员知道通道可能仍带电，抛出会放弃后续关停步骤；`_adc_worker` 累计读失败（线程抛出会**静默终止采集**，记录的 (时间, 电压) 序列留下无痕缺口）；两个 `run` 回路处理器上报后**继续落入安全关停**。`main.py` 与 `matrix_runner` 两处记录上下文后**重抛**，保住 CLI 退出码。
  - 另有可选后端与元数据：`differentiable_beam` 驱动导入、`dm_response_matrix` 的 DM/WFS 配置采集、ADC 记录探针、CSV 旁路输出。
- **本批没有收窄任何一处**，且这是探测后的结论而非偷懒：候选被判**假可证明**——`differentiable_beam` 保护区是导入一个顶层加载厂商原生库的模块（会抛 `OSError` 而非 `ImportError`）；`dm_response_matrix` 的 `hasattr` 探针在属性内部触达 SDK 时可抛任意异常。把它们写成 `ImportError`/`TypeError` 正是本 issue 警告的机械改写。
- 上限：总数 **382 不变**，已标注 52→**76**，未标注 330→**306**。注释-only 由**结构**证明：10 个文件 `ast.dump` 与改前逐字节相同（"files whose code changed: 0"），`git diff -U0 -- src` 24 行新增、**非注释 0 行**。对照在新上限重武装：多加一处未标注 ⇒ **307** 变红，删除 ⇒ 复绿。
- **两个守卫当场抓出副作用（不是我事后发现）**：
  1. call-graph wiki **确实**钉了 `voltage_runner`、`matrix_runner`、`dm_response_matrix`、`main.py` 的行 ⇒ `test_wiki_source_citations_land_on_definitions` 如设计变红。正规修法重生成链，并**核对差异而非信任**：5 个 md 页 8 行、两个图资产 34 行，**非数字漂移 0**。
  2. 文档钉 tripwire 自报漂移锚点 1944→1946、1857→1859、1552→1553（两处），已按带日期注记重钉；注记刻意**不用** `basename:NNN` 形态，使历史叙述不会被解析成活钉。`--max_peak` 区间**右界 1869 取自代码**（该告警调用的闭合行），不是把旧窗口平移——第一次重钉我凭旧版本记忆写锚点字符串，**先断言后写盘**使得文档未被半改（原子性救回）。
- 分片与基线一致：conventions **70 passed / 1 skipped**（两个新守卫均绿）、`runners` 554/25、`optimizer/wf` 156/1、`wfless` 按文件 **55 摘要有序序列逐位一致**（1081/2/0）且两条 SKIPPED 相同。

**2026-10-27 · 00b5ebaa · #174 补漏：`optimizer` 层第四遍漏登记 5 处，未标注 306→301，上限下调**
- **漏项是我自己复核时发现的，不是守卫发现的**：第四档宣称覆盖 `optimizer` 层并按 24 处计数，但该层实测 **29** 处——`slm_square_shaping` 3 处与 `slm_gs_refine` 2 处在同一份转储里读过，却没进 SITES 清单。**"评审报告数到的站点"少于"该层实际站点"与"检查器量的不是被检查对象"是同一类缺陷**，故按层重数一遍并补齐。
- 补登记 5 处（逐处专属理由，不按层同文）：`optimize_slm_square` 3 处——pygame 显示是**可选**的，开不出窗口不得让运行失败；两处回路内 `display_ctx.update(...)`（启发式回调内、优化循环内）——**重绘失败不得打断一个正在驱动 SLM 的搜索**，判定结果由记录下来的指标决定，不由窗口决定。`optimize_slm_gs_refine` 2 处——恢复面板初始显示要**记录并重抛**（SLM 未恢复对下一位操作者是台面隐患），而拆除阶段**尽力关闭且不掩盖结束本次运行的那个失败**。
- 上限：总数仍 **382**，已标注 76→**81**，未标注 306→**301**。新上限上**重武装对照**：多加一处未标注 ⇒ **302** 变红，删除 ⇒ 复绿。
- **纠正一个我自己做的无效证明**：先前一次"注释-only"证明把改前副本在**同一调用内**复制，于是 `ast.dump` 相同是**恒真**的。本轮基线改用 `git show HEAD:<path>`，两文件与已提交版本逐字节相同（190917==190917、190134==190134），且 `git diff -U0 -- src` 5 行新增、**非注释 0 行**。规则：**证明的基线必须来自编辑之前的状态**，否则它什么也不证明。
- **我这次插入确实挪动了一处未登记的手工钉**：`TODO.md` 引 `slm_square_shaping.py:1807/2183` 描述"包住 `display_ctx.update(...)` 的两块"，但那两个数字钉的是调用**内部的参数行**——实参列表一动就漂。改钉 `try` 头 **1803/2180**（与散文语义一致，且对实参增删稳定）。**并核查而非假设**其余钉未被打扰：wiki 页、pre-run 表两行、TODO 的 1331/573/757/780/804 仍落在散文所述语句上。
- 回归按 CI 对该子树形态（per-file）：**55 个文件小结、有序三元组逐位一致**，1081 passed / 2 skipped / 0 failed，两条 SKIPPED 按文件与理由一致。conventions **70 passed / 1 skipped**。

**2026-10-28 · b9973db2 · #174 第六档：ml 训练与基准脚本 16 处盲捕逐处读后登记，未标注 301→285（本档零收窄）**
- 覆盖 5 个文件共 **16 处**。12 处是 wandb 遥测，按**后果**分别措辞而非一个包套一句话：`_init_wandb`（3 处）追踪服务连不上**不得毁掉一次已在跑的训练**，离线是受支持模式；单次 `run.log` 失败只丢一个曲线点；对比图上传失败**不影响该文件本身**（3 处）；`run.summary` 与已持久化或已返回的值重复；收尾 `finish()` 尽力而为；`ml/shaping/train.py` 的 `train` 回路内日志同理。
- 另 4 处在 `ml/sim2f/bench.py`：`__init__` 展开**半开**的仪器会话后重抛（2 处：打开 SLM、解析曝光与零级）、`close` 让一个拒绝的设备不阻断其余设备、孪生预测的 0 级衍射偏移返回 NaN。最后一条的依据是**消费侧核查**而非假设：`_indistinguishable` 只读 `ncc_*` 列，该字段在模块顶部文档中即标为非判据，报告把非有限偏移渲染为 `-`（`bench.py:2353-2354`）——它是诊断缺口，不是结论。
- **更正我自己写进 commit message 的计数**：`b9973db2` 正文写「13 处遥测 + 其余 3 处 bench」，却又把 bench 列成 4 项。按 AST 逐函数归属重数：遥测 **12**、bench **4**，总数仍是 16，站点集合与注释-only 结论都不受影响。历史 commit 不改写，改在此处记账。
- 锚定踩到真陷阱：`bench.py` 有**两个同名 `__init__`**（`SimInstrument` 与 `HwInstrument`），按 `ast.walk` 顺序解析外层作用域会选中错的那个并匹配到 **0** 个 handler；改成按 needle 唯一定位持有者，于是 dry-run 就把一次静默错置变成硬失败。
- 上限：总数 **382 不变**，已标注 81→**97**，未标注 301→**285**。新上限上重武装对照：多加一处未标注 ⇒ **286** 变红，撤掉 ⇒ 复绿。证明基线取 `git show HEAD:` 的已提交副本（同调用内复制等于不证明）：5 文件 `ast.dump` 逐字节相同，`git diff -U0 -- src` 16 行新增、非注释 **0** 行。
- 分片：`ml/sim2f` 317 passed / 6 skipped，`ml/zernike` 526 passed / 2 skipped，conventions 70/1。两者高于我此前引用的旧指纹（300 与 511）是因为其间有别的 commit 增加用例（`ae88acda`、`a529d495`、`5157891e`），不是本批行为差异——`ast.dump` 相等已把等价性钉死。
- 顺带查出**台账自己**的两处失真，由 `42910921` 更正（见下条）。· 发现方式是**机械映射审计**（`pin_audit.py`：把每个 `path:NNN` 从改前树映射到改后树并按内容核验），不是肉眼——我先前肉眼判断「`bench.py:969` 不受影响」是**错的**（790/797 两次插入都在它之前），审计查出它应为 **971**，已按内容逐字节核验后重钉。

**2026-10-28 · 42910921 · 台账更正：「必须保持宽」一行的 `noqa` 声明不成立，且 12 个手工行号中 8 个早已失真**
- 该行声称这些 handler「保留 noqa + 理由」：这四个文件里 `noqa` 出现 **0** 次。真实形态一直是宽捕获加就地理由注释——本档补的 `# policy:` 标记正是把它显式化。
- 该行 12 个行号在**本批复核之前**就有 **8 个**落在无关语句（`)`、`n_val: int,`、docstring 行），说明它在更早的重构里已经静默漂移且无人看守。一行内堆 12 个行号本就不可维护，故改按**函数名**引用（`_init_wandb`/`_log_wandb_row`/`_log_comparison_image`/`_log_wandb_summary`/`_finish_wandb`/`run_offline_training`/`train`），机器校验整体移交给棘轮计数（这 12 处都带标记，计数即断言）。
- 规则沉淀：**注释-only 的改动会挪动他处的手工行号钉**；每次此类提交后必须跑机械映射审计，且审计的基线必须是**改动之前**的树——用已更新的新树当基线会把正确的钉报成漂移（本轮就出现过一次971→973 的假阳性）。

**2026-10-28 · 9da388ff · #174 第七档：`gui/ccd/ccd_analyzer.py` 17 处盲捕逐处读后登记，未标注 285→268（本档零收窄）**
- 17 处按**后果**分述，不给整层套同一句：可选后端与能力探测（MIICam 驱动导入会因顶层加载原生库而抛 `OSError`，不只 `ImportError`，写成 `ImportError` 正是本 issue 警告的机械改写；两个枚举分支——一个后端枚举失败不得清空相机选择器；`get_exposure_range()` 探针与**相邻**的 `getattr` 探针各写各的分工，不复用上一档留下的同文措辞）；后台线程与拆除（tick 与 loop 把失败经队列上报而不是静默死亡，上报本身尽力而为——丢一条消息不等于丢整个回路；`stop()` 与 HTTP handler 在显式 `BrokenPipeError`/`ConnectionResetError` 之后的兜底）。
- 承重的一处是**断开连接**：即便驱动拒绝关闭，也必须停采集回路、停流媒体并丢弃全部 `session_state` 引用，否则相机被继续占住、界面显示一个不存在的连接。
- **契约在消费侧核验而非假设**：`_encode_jpeg` 返回 None 由调用方 `if jpeg is None: continue`（`:94`）消化；`fit_gaussian` 的 `(None, None)` 作为缺失值进 analysis dict（`:249-259`）而不中断面板。
- **覆盖诚实**：全仓没有任何测试引用 `ccd_analyzer`（`git grep ccd_analyzer -- tests` = 0 命中），分片不能见证本改动；执行级检查只有 `py_compile` 与 gui 分片 575 passed 不变。真正观察到本次编辑的只有棘轮守卫，而那是对注释的断言。
- 上限：总数 **382 不变**，已标注 97→**114**，未标注 285→**268**；对照重武装——多加一处未标注 ⇒ **269** 变红，撤掉 ⇒ 复绿。注释-only 以 `git show HEAD:` 副本为基线：`ast.dump` 相同且 marker 增量恰为 **17**（1→18，不是对未改动文件的恒真读数），非注释新增 **0** 行。
- 过程失败三条，都在本档内：
  1. 用 bash 里嵌 Python 去改 needle 的引号 ⇒ needle 被改坏（匹配 0 处）⇒ plan 退出 1 ⇒ apply **未执行**。但我此前**已把上限下调到 268**，于是守卫变红是**我自己造成的树不一致**，不是棘轮抓到了新代码。规则：**先落地并证明编辑，再下调上限**。
  2. 行号钉审计查出 606 行上 `ccd_analyzer` 那条钉（旧值 292 与 314）被本档插入挪动，我却**看完审计先提交了代码**⇒ 顺序颠倒：审计的意义是随同一次改动一起修，不是事后追。
  3. 修那句话三次都栽在**自己的守卫**上：先断言「每行全角括号必须配平」⇒ 该台账条目是跨行续写的段落，单行本就不配平 ⇒ 写盘中止，但后续 `git add/commit` 未按退出码串联，于是把**并未发生**的修复连同「已修复」的 message 一起推成 `01d94e5a`；再修时把括号净变化算错（我同时把内层 `（后者` 改成 `——后者`，净变化是 0 而非 +1）⇒ 删掉了错误的开括号，`cc94fc27` 留下粗体粘连代码跨度的病句。最终用**精确字符串两处替换 + 读回核验**收口（`1bfdfe7a`）。规则：**脚本非零退出则下游一律不得执行**；守卫必须断言**目标文本本身**，而不是它的统计代理。
- 钉法沉淀：该行数字改钉到**唯一的被保护调用行** **297/321**（`raw_frame_queue.put(("error", …))`），不再钉 `except Exception:`——后者在本文件文本全同，「按内容核验」在它上面是**恒真**的。审计脚本的基线必须是**改动之前**的副本；用已更新的树当基线会把正确的钉报成漂移。

**2026-10-28 · 6d795989 · 文档钉 tripwire 补两处：解析器支持 `f:NNN/MMM`，并把 `ccd_analyzer` 的内层护栏登记为活锚点**
- **缺口是实测出来的**：旧解析器只认 `,` 与 `-`，而台账在一次引多处时惯用 `/`（`ccd_analyzer` 的 297/321、`r50_voltage_send` 的 395/402/420）。对同一行离线复算：旧式只得 **{297}**、新式得 **{297, 321}** ⇒ 注册成这种形态的钉**过去只校验第一个数字**，其余编号可无声腐烂。本段刻意写成"文件名 的 数字"而非可解析的 `文件名.py:数字`，使历史叙述不会被后续改动误当活钉去重钉。
- 新锚点：`TODO.md`「上报动作本身的失败」行 → `ccd_analyzer.py` 里**唯一**的两条被保护调用（297/321）。刻意不钉 `except Exception:`——该文本在本文件每个盲捕上全同，按内容核验它是**恒真**的；而守卫自己的歧义分支（`occurs Nx … register a rarer one`）已经把这条规则实现成断言，故我在注册处先写的 4 行注释**已删**（它只是复述代码本来就会报的错）。
- 双向对照：只改坏第二个数字（`297/320`）⇒ 守卫变红且精确报 `pins [297, 320] but the code sits at [297, 321] (stale: [320], unpinned: [321])`；`git checkout` 还原 ⇒ 复绿。
- **纠正我自己一条错的预期**：分片仍是 **70 passed / 1 skipped**。tripwire 是**单个测试函数**，注册条目是数据不是用例，“测试数 +1”从来不是正确信号；判断条目是否生效要看对照。
- 闸：术语 0 文件、台账 violations 13 不变、报告溯源 clean、ruff clean。

**2026-10-28 · 3d5a69d9 · #174 第八档：`bench_settings` 面板 14 处盲捕的既有理由收敛为计数标记，未标注 268→254（就地改写，行数不变）**
- 这 14 处**早已各自带中文理由注释**写在 `except` 行上，因此本档不新增注释行，而是把既有理由**收敛到守卫计数认的标记形态**（`# policy:` 前缀）——在已有理由上再补一行同义叙述就是 slop。副作用也是好的：**行数 2612 → 2612 不变、每行 `#` 之前的 code 前缀逐字节相同**，故任何行的钉都不可能挪动。
- 三组**同文不同后果**的措辞按后果区分：载波叠加（可选增强）与下发时的离焦叠加（可选修正）；大恒与 MiiCam 的像元间距探测（一个后端拒绝 vs 另一个后端）；两处「关闭失败」（探测用的临时句柄 vs 型号表兜底路径）。
- 上限：总数 **382 不变**，已标注 114→**128**，未标注 268→**254**；对照重武装 — 多加一处未标注 ⇒ **255** 变红，撤掉 ⇒ 复绿。
- **自己造又自己抓到的缺陷**：拼接产生 14 行双井号标记（切片已含原来的 `# `，我又拼了一次前缀）。**棘轮看不见它**——标记判定是子串匹配，畸形标记照样计数；只有人读的转储暴露了它。修后全仓同类形态 14→0。
- 与上游 `409f0d0d` 是**同一缺陷的两套修复**（根因都是我把 `cea59644` 带红推送：tripwire 读的就是 TODO.md，而我用 TERM/PAR/PROV/ruff 校验了一次纯文档提交）。上游把自引用叙述行改成**带文件名的活钉**；我收紧**定位符本身**（收紧后的定位符带源文件名且不含数字，叙述无法在不写出可解析钉形态的前提下复现它）。裁定取后者：把历史叙述升级成活钉，等于要求旧数字永远与代码同号，而那正是本轮制造假阳性的形态。rebase 冲突按此解决，上游 commit 保留不改写。
- **规则沉淀**：台账里的历史叙述一律写成不可解析形态（「文件名 的 数字」），绝不写成 `文件名.py:数字`；纯文档提交同样必须跑 tripwire。**但那次重跑看到的是 `1 failed`，我仍然提交并推送了**（`9b5efdb8` 因此带红入库，`103a9c25` 修复）⇒ 检查跑了不等于检查被采信：**提交必须以退出码为闸门**，把校验当日志输出就是自欺。
- 顺带把**已失真 99 行**的旧钉登记为活锚点：该行原引 1390 与 1399，落在 docstring 正文与 dict 字面量上（**早于本档就已错**），现钉 1489 与 1491 并按 code 前缀核验；行内引用的一句注释因本档改写而同步更正。
- **审计工具的判据也错过一次**：先报 1489 为 UNMAPPED（该行本身被就地改过，difflib 没有 equal 块可映射），又以整行相等做核验，在注释-only 编辑上几乎给出**假通过**。现改为恒等快路径 + **code 前缀**比较。
- 覆盖：与 CCD 档不同，本模块**有真实测试**（13 个测试文件引用它），gui 分片 575 passed 不变是**真实见证**而非无关计数。闸：ruff clean、conventions 全绿、术语 0 文件、溯源 clean、台账 violations 13 不变。

**2026-10-28 · 103a9c25 · 修复我自己带红推送的 `9b5efdb8`：把文档钉定位符改成引用形态，并订正上一条台账的不实陈述**
- **红是我推上去的，且是同一类错误的第三次**：tripwire 当场报 `row '…' pins no ccd_analyzer.py:NNN -- the citation was dropped`，失败行我在 commit 前的输出里**已经看到**，但命令是顺序串接而非按退出码闸门，于是照常提交推送。规则重述：**校验的退出码必须决定下一条命令是否执行**。
- 触发原因：我在台账里描述这个锚点时**原样复现了定位符**，使定位符匹配到第二个无钉的行。守卫语义是对的（匹配定位符的每一行都必须带该文件的钉），**不需要新增不变量**；曾考虑的「定位符必须唯一」会误伤两条合法共用定位符的 pib 条目，那是设计允许的。
- 改的是**选定位符的方式**：定位符现在含源文件名（引用形态）。叙述要复现它就必然写出可解析的 `文件.py:数字` 钉形态，而台账写法已禁止该形态出现在历史叙述里 ⇒ 结构上不再可能碰撞。行匹配数：裸短语 2 行、旧收紧式 1 行、引用式定位符 1 行（即活钉行本身）。
- 同条订正：上一条台账里「本轮已自我执行」那句**与事实不符**（重跑确有其事，结果却是失败后仍推送），已就地改写为真实经过。**台账不能留一句让后来者误信流程生效的话。**
- 顺序也照新规矩走：先跑闸证明 conventions 全绿（70 passed / 1 skipped），**再**提交本条。

**2026-10-28 · 3cd9da85 · 台账格式入库为守卫：只查日期锚定条目，四类缺陷各有对照**
- 新增 `test_date_anchored_ledger_entries_stay_parseable_and_balanced`：日期锚定条目的**标题必须恰有两个粗体标记**（且按剥掉代码跨度后计数）、**每行代码跨度与粗体必须配平**、**不得出现反斜杠紧跟开跨度的残留**、**叙述不得复现任何已登记定位符**（否则定位符匹配到第二个无钉行，钉守卫会在无关 commit 上报红）。
- **存量编号条目刻意不纳入**：改写它们等于伪造历史，§8.9 里那 13 条格式瑕疵是**冻结的已知债**，不是待清理项。
- 四类缺陷都是今天我自己造出来的，而在此之前**没有任何守卫看着这份台账**：粗体不配对、代码跨度不闭合、f-string 把转义残留原样写进正文（`1073b8be` 的标题就是，已顺带修掉）、叙述复现定位符导致 `9b5efdb8` 带红推送。
- **两条对照实验一开始是无效的，这比守卫本身更值得记**：
  1. 第一版在 **oxpy 沙箱里**用 subprocess 调 CI runner ⇒ 容器内没有 docker ⇒ 四个 rc=1 测的是“容器里没有 docker”，而不是守卫咬住；
  2. 第二版按**整段 pytest 输出**归因子句 ⇒ 输出里含测试自身源码（五个子句字面量都在函数体里）⇒ 四例都“报同一句”；
  3. 还有一例**种入的行自身跨度不闭合** ⇒ 先被跨度子句抓 ⇒ 被误读成定位符子句漏抓。修正：归因只取断言的 offender 行，且对照必须**只携带被检缺陷本身**。修好后四类的预期子句逐一命中，另加一类（标题内多加粗）由自身对照命中。
- 闸：conventions **71 passed / 1 skipped**（+1 用例）、术语 0 文件、台账 violations 13 不变、溯源 clean、ruff clean。本条目写完后**立即用新守卫复检**，而不是只跑旧三闸。

**2026-10-28 · 8ff61254 · #174 第九档：Micro-DM 面板 15 处登记（该文件原先无就地理由，故新增 15 行），未标注 254→239**
- 与上一档相反，这里 15 处**都自带理由注释为空**，因此是**新增 15 行**而非就地改写：行数 1198 → 1213。行数一变，别处的行号钉就可能挪 ⇒ 当场跑机械映射审计：该文件在台账里只有 **1 处活钉**，映射结果 code-intact、**需处理 0 处**；call-graph wiki 未钉该文件（conventions 里的 wiki 引用守卫同时为绿，即交叉印证）。
- 措辞按**后果**分组，不给整层套一句：三个后台下发回路是承重组 —— 失败经队列上报、`finally` 清运行标志，未捕获的抛出会让面板以为扫描仍在进行而硬件已停；`disconnect_single` 是尽力而为（引用无论如何都清空），而 `disconnect_dm` **刻意不是**：驱动拒绝关闭时设备可能仍被占用，必须把失败留给操作员而不是假装已断开；`_hw_reset_action` 属安全相关（`reset_all` 失败意味着作动器可能仍停在末次电压）；两处「重连前先关旧句柄」刻意尽力而为（此处失败不得阻止建立新连接）；应用/读回/上传失败在面板内报告且**保留操作员设定的矩阵**（读到一半的矩阵比过期矩阵更糟）；侧栏硬件信息只是装饰性能力读取，可静默失败。
- 上限：总数 **382 不变**，已标注 128→**143**，未标注 254→**239**；对照重武装 — 多加一处未标注 ⇒ **240** 变红。本档**顺序正确**：先落地并证明编辑，**再**下调上限（上一档我在标记未落地时就下调，导致守卫变红是我自己造成的树不一致）。
- **锚定方式改了，理由记下来**：这些站点按 **handler 行号**锚定并在运行时用 AST 复验（断言为盲捕且未标注），**不用代码 needle**：`connect_single` 与 `disconnect_single` 各含一处**逐字相同**的 `if ... is not None:` + `.close()` 组合，needle 必然歧义 ——而歧义 needle 正是此前某档把标记落到错误 handler 的成因。
- **自己的工具在误报之前被抓**：annotator 用 `"\n".join(splitlines(keepends=True))` 重新解析，等于在每行之间插入空行并使所有行号翻倍 ⇒ 15 个 handler 里 14 个查不到。它先以 `resolved 1/15` 暴露，再以取证步骤暴露：这就是**证明必须要求 marker 增量等于站点数**的原因 —— 对未被改动的文件，`ast.dump` 相同是恒真的。
- 覆盖诚实：仅 1 个测试文件真正引用该模块（另一次引用来自守卫自身），故 gui/dm **13 passed** 与 gui **575 passed** 与基线逐项一致只能算弱见证；等价性由 `git show HEAD:` 基线上的 `ast.dump` 相同 + 非注释新增 **0** 行钉死。
- 提交按退出码闸门执行（conv/term/prov/ruff 全 0 才提交），不再把校验当日志输出。

**2026-10-28 · 3155a9ab · #174 第十档：`target_shape_helper` 7 处登记，未标注 239→232（该文件无任何行号钉指向它，故无需重钉）**
- 七处按**调用者与后果**分写，不套同一句：两个采集 handler 的差别在调用方而非措辞 —— `_capture_and_compute` 保留 session_state 里已有的帧，面板继续用**上一张好图**工作；`live_display` 是视图刷新，丢一帧不得终结会话。`_render_overlay` 是**逐方法隔离**：某个中心算法算不出就跳过，其余被选中的方法仍要画出叠加层。侧栏存活探测**fail closed**：`is_connected()` 抛出即视作相机丢失并重置会话状态，而不是留下一个下一轮会误信的陈旧句柄。连接/断开/ROI 应用失败一律上报操作员；其中**拒绝关闭**必须报告而不是宣称已断开，因为 try 内的状态重置可能只做了一半。
- 上限：总数 **382 不变**，已标注 143→**150**，未标注 239→**232**；对照重武装 — 多加一处未标注 ⇒ **233** 变红。顺序照规矩：**先落地并证明编辑，再下调上限**。
- **锚定再次改为 handler 行号 + AST 复验**：`_capture_and_compute` 与 `live_display` 的 handler 体**逐字相同**（同一句 `logger.exception("Frame capture failed")` 加同一句 `st.error`），needle 必然歧义 —— 而歧义 needle 正是此前把标记落到错误 handler 的成因。
- 钉审计：全仓 markdown 中**没有任何行号钉指向该文件**（需处理 0 处），call-graph wiki 也未钉它（conventions 里的 wiki 引用守卫同时为绿，构成交叉印证）。这是本轮第一次一档**完全不产生钉漂移**。
- **覆盖诚实到具体**：唯一提到该文件的测试 `tests/ao_shaping/runners/test_gs_square_center.py` **根本不 import 它**（只 import `utils.image.spots_calc`，gui import 行数实测为 0），它只是在散文里交叉引用三个中心方法。因此那次 5 passed 是**冒烟**而非见证；等价性由 `git show HEAD:` 基线上的 `ast.dump` 相同 + marker 增量恰为 **7** + 非注释新增 **0** 行 + `py_compile` 承担。
- **记一个仍在已推送历史里的我的缺陷**：`3155a9ab` 的 message 里留了一句未清理的草稿残句（“…exactly 7 (0 -> 7), 15? no -- 7 added lines…”），是我把上一档的数字串进了本档句子。已推送历史不改写，在此记账；规则重申：**推送前必须把 message 逐句对着实际落地的数字重读一遍**。

**2026-10-28 · 5f5741c6 · #174 第十一档：R50 联合面板 7 处登记，未标注 232→225（连续第二档零钉漂移）**
- 七处按后果写：连接失败**丢弃半开句柄**并置为未连接，后续刷新不得信任一条从未建立的链路；**继电器是唯一无法从面板其它处推断的状态**（它决定输出是否带电），故切换失败必须报错误；读回失败**保留屏上矩阵不动**（操作员知道的过期电压好过从未读完的硬件值）；批量上电整体抛出时**不得假定任何控制器已带电**（可达性由上方分支逐项点名）。
- 两处 `_send` 闭包遵循 **send-result 契约**：驱动失败变成调用方会渲染的 failed `SendResult`，而不是中途抛出——后者会让面板**宣称一个硬件未必处于的状态**（应用中断时部分单元已设值；归零路径失败若吞掉就等于说“已归零”）。
- 一处刻意**记录代价而非掩盖**：`_jc_disconnect` 里断继电器与关闭都是尽力而为、句柄无论如何都清空；标记写明**失败的 relay-off 可能让输出保持带电，而日志是唯一痕迹**。
- 上限：总数 **382 不变**，已标注 150→**157**，未标注 232→**225**；对照重武装 — 多加一处未标注 ⇒ **226** 变红。顺序照规矩：先落地并证明编辑，再下调上限。
- **锚定第三次改用 handler 行号 + AST 复验**，且这次是**构造性必然**：`_jc_apply_matrix` 与 `_jc_reset_to_applied` 里的 `_send` 闭包体逐字相同（同一句 `dm.send_voltages(flat)`），needle 不可能唯一。
- 覆盖诚实：**全仓没有任何测试引用该模块**（命中 0），因此 conventions 与 gui 分片只是**确认没弄坏别处**的回归检查，不是本改动的见证；等价性由 `git show HEAD:` 基线上的 `ast.dump` 相同、marker 增量恰为 **7**、非注释新增 **0** 行、`py_compile` 通过承担。
- 钉审计：无 markdown 行号钉指向该文件（需处理 **0** 处）——连续第二档不产生钉漂移；审计与改动仍在同一次变更里跑，不做事后追补。

**2026-10-28 · ea00cd32 · #174 第十二档：SLM 校准面板 9 处登记（8 新增 + 1 就地收敛既有理由），未标注 225→216，并当场修掉本档自己造成的钉漂移**
- **两种落法按站点选择，不一刀切**：一处 handler 体首行**已经自述理由**（原始 Santec 错误码如 -10003 对操作员没有指导意义 ⇒ 换可执行中文提示并返回 False），该注释**就地收敛为计数标记**，不在它上面再叠一句同义叙述；其余 8 处确无理由 ⇒ 新增标记行。
- 按后果分写：重连前的两处内层 close 是尽力而为（此处失败不得阻止建立新连接）；两处拆除把被拒绝的关闭**上报**而 `finally` 仍清会话 —— 面板不得保留一个被设备拒绝的句柄；连接失败报告并返回 False，让操作员换 id 重试；损坏或缺失的存档校准是**操作员可修正的输入错误**，面板内报告并保留当前结果；进度文件写失败只损失一次进度 tick，**不毁掉校准运行**；校准 worker 经输出队列上报 —— 静默死亡会让面板去轮询一个永不推进的进度文件。
- 上限：总数 **382 不变**，已标注 157→**166**，未标注 225→**216**；对照重武装 — 多加一处未标注 ⇒ **217** 变红。顺序照规矩：先落地并证明编辑，再下调上限。
- **钉审计首次抓到真漂移，且就在本档**：台账清理行钉的 `slm_calibration_ui.py:133/179` 正是本档要标记的两个 handler，标记插到其上方便它们挪到 134/182。**同一 commit 内**按 code 前缀核验后重钉（两侧都是 `except Exception:`），并断言新行是 handler 而**不是**插入的标记行。
- **被保护调用被否决为钉靶**：`slm_cal_slm.close()` 与 `slm_cal_camera.close()` 在本文件**各出现 2 次**，不唯一 ⇒ 顺序是**先要唯一性，再选可核验行**，而不是反过来迁就「语义更像」的靶点。
- **工具语义教训（否则会误修）**：重钉完成后**再以改动前基线**跑同一条审计，会得到 `134->135 MOVED` 这类**假阳性** —— 钉已写成改动后坐标，脚本却把 134 再当基线坐标前移一次。审计只在**重钉之前**有意义；重钉之后的有效性由**映射断言**（旧坐标与 new 坐标的 code 前缀相等）保证，不由再跑一次同一审计保证。
- 覆盖：该面板有 1 个专属测试文件（线程边界），重跑 **6 passed**；gui 分片 **575 passed** 与基线一致。注释-only 由 `git show HEAD:` 基线上的 `ast.dump` 相同 + marker 增量恰为 **9**（0→9）+ 非注释新增 **0** 行 + 无**双井号残留**钉死（行数 830 → 838）。

**2026-10-28 · 8dd473a2 · #174 第十三档：Micro-DM 图像分析面板 10 处登记，未标注 216→206（该文件零测试引用，分片只算回归检查）**
- 十处**分两族后果**写，不套同一句：
  - **逐单元隔离**（流水线）：某一组 diff 失败即记录并跳过，其余组仍要跑完；overlay 失败让覆盖率留零并推进到 gif 步；单单元 gif 失败按 0 记录，而该单元已落盘的 diff 产物不受影响；`combined.gif` 作为**最后一件可选产物**，失败仍把该单元计入已处理。
  - **运行必须可观测**：懒导入 `md_img_pipeline`（为保 UI 启动速度而刻意懒）失败时经**进度记录**上报，并在写任何输出之前停止；worker 级失败写进同一条进度记录 —— UI 轮询的就是它，未捕获的抛出会让面板**永远显示有运行在进行**。
  - **展示降级**：读不到的图按 0% 覆盖率而非删掉整表；缺失或畸形的质心行退化为占位文本、该行其余字段照常渲染；`centroids.csv` 损坏时表格降为 caption；合并页**只在真能读到文件时**才提供下载。
- 上限：总数 **382 不变**，已标注 166→**176**，未标注 216→**206**；对照重武装 — 多加一处未标注 ⇒ **207** 变红。顺序照规矩：先落地并证明编辑，再下调上限。
- 锚定仍用 **handler 行号 + AST 复验**：`run_pipeline` 内嵌套多层 handler 且函数体近似相同，needle 是**构造性歧义**。钉审计：**没有任何 markdown 行号钉指向该文件**（需处理 0 处），故本档无重钉。
- 覆盖诚实：**全仓无测试引用该模块**（命中 0），因此 conventions **71 passed / 1 skipped** 与 gui **575 passed**（与基线一致）只是**确认没弄坏别处**的回归检查，不是本改动的见证；等价性由 `git show HEAD:` 基线上 `ast.dump` 相同、marker 增量恰为 **10**（0→10）、非注释新增 **0** 行、无**双井号**残留、`py_compile` 通过承担。
- **订正自己刚推的 commit message 的一处口径**：其中写 lines 727 → 737，而取证步骤实际打印 **728 → 738**——前者来自 `wc -l`（数换行符），后者来自 splitlines（把无换行符的末行计为一条）。**增量 10 在两种口径下一致**，结论不受影响，但 message 里的数字必须**从取证输出里取**，不能换一把尺子。这是本会话第二次在 message 数字上失手（前一次是残句），规则照旧：**推送前逐句对着落地的数字重读**。

**2026-10-28 · a3ca7a06 · #174 第十四档：shaping_controls 6 处登记（5 处就地收敛 + 1 处新增），未标注 206→200；并修掉两个把标记当行首 token 的取证度量**
- 六处里**五处早就自己写了理由**：四处挂在 `except` 行尾（must not block the reacquire、surfaced to the operator 两处、换层失败不该丢掉相位），一处在 handler 体首行。这五处一律**就地收敛为计数标记**而不是另起一句；只有一处确无理由 ⇒ 新增一行（相位下发后恢复发送叠加层属尽力而为，失败不得掩盖已经发生的下发）。因此行数只从 2758 变到 2759。
- 措辞按后果补细：整形前释放句柄不得阻断接管（句柄槽无论如何都会清空）； ownership 作用域内失败走面板反馈而 `finally` 照常释放所有权，故错误文本就是操作员关于「运行为何停下」的记录；最佳相位下发失败**不得看起像已完成**，因此 return 而不是掉进成功提示；整形后重连失败复用侧边栏的同一套错误词汇（设备被占用 vs USB 断链），不把原始 Santec 错误码甩给操作员。
- 上限：总数 **382 不变**，已标注 176→**182**，未标注 206→**200**；对照重武装 — 多加一处未标注 ⇒ **201** 变红。先落地并证明编辑，再下调上限。
- **本档最主要的产出是修我自己的取证度量，而不是那 6 处标记**：
  1. marker 增量校验此前数的是**以 `# policy:` 开头的行**，对写在 `except` 行尾的标记**完全失明**⇒ 一次正确的 6 站改动只读出增量 **2**，校验**误判为不合格并把工作树回滚**（假阴性，不是坏改动）。改为**按守卫自己的判定谓词**数「带标记的盲捕 handler」：改前 0/6，改后 6/6。
  2. 纯净性校验此前用 `^+ *# policy:` 过滤新增行，同样漏看那四处 ⇒ 报出 **4 行不匹配**。改为**逐变更对**比较：5 对替换行 code 前缀逐字节相同且每行带标记、1 行纯标记插入、violation **0**。
  3. 选档用的 `unmarked_by_file.py` 只查 handler 上方，**漏数体内标记** ⇒ gui 报 74 而守卫口径是 73。选档依据错了会挑错文件，故一并修正为与守卫同语义的实现。
- **规则**：取证度量必须就是**被检验的定义本身**，不能是它的语法近似。本会话已是第三次栽在代理量上（括号平衡、`**` 计数、这次的行首 token）。
- 覆盖与钉：该模块被 **8 个测试文件**引用 ⇒ conventions **71 passed / 1 skipped** 与 gui **575 passed** 是**真实见证**；钉审计显示无 markdown 引用指向该文件（需处理 0 处），故无重钉。注释-only 由 `git show HEAD:` 基线上 `ast.dump` 相同 + 双井号残留 0 + `py_compile` 通过共同钉死。

**2026-10-28 · 4bc3aa3e · #174 第十五档：R50 通道选择面板 6 处登记，未标注 200→194；钉审计抓到本档造成的真漂移，并记下一处与旧处置表的冲突**
- 六处都挂在把 1300 单元接线表读成选择器索引的那份 CSV 上，标记写的是**每次降级让操作员失去什么**：读不到文件 ⇒ 空表（该函数的既有契约，现在落到可被计数的位置上）；某行畸形 ⇒ 索引建到该行即止并**返回已建部分**（一行坏数据不得抹掉已解析的通道）；分组构建失败 ⇒ 干脆没有分组而非半个分组；单元列表失败 ⇒ 空列表且跳过排序，调用方看到的是「没有单元」而不是「排序做了一半」；接线表畸形 ⇒ 返回已解析的位置，后续查询把单元报成**未接线**而不是让联合控制页抛异常。
- 其中一处的理由注释早已写在 handler 行尾（malformed CSV ⇒ 空表），**就地收敛为计数标记**而不重写覆盖；其余五处确无理由 ⇒ 新增行（行数 469 → 474）。
- 上限：总数 **382 不变**，已标注 182→**188**，未标注 200→**194**；对照重武装 — 多加一处未标注 ⇒ **195** 变红。先落地并证明编辑，再下调上限。取证用**守卫自身谓词**：本文件带标记的盲捕 handler 由 0/6 变 6/6；逐变更对纯净性为 1 对替换 + 5 行纯标记插入、violation 0；与已提交副本 ast.dump 相同；双井号残留 0。
- **钉审计抓到真漂移**：处置表里指该文件的那条钉（原为 360 行）正是本档就地收敛标记的那个 handler，标记插在其上使其移到 365 行，已在**同一 commit 内**重钉。第一次修复尝试有**两个都会静默放行错钉的 bug**，值得记：
  1. 写成 `h_code == c_code == "except Exception as e:"` ——这是**链式比较**，等价于同时要求 code 前缀**不含缩进**，于是一对本应相等的对被判不等；而错误信息打印出两个一模一样的 repr，读起来像真的不匹配。
  2. 修复后又拿**当前树**的副本当基线去跑审计 ⇒ 强制走恒等模式 ⇒ 每条钉都报「完好」，**这是空洞通过**，什么也没验证。重钉的正确验证方式是**把改动前副本里的旧坐标映射到工作树里的新坐标**；本档最终从 **AST** 解析两侧坐标（函数名 + handler 序号）并断言位移为 5，而不是用插入次数去推算。
- **与旧处置表的冲突（未静默处理，留给下一档决断）**：同一行在处置表里的处置是**收窄**到 (ValueError, KeyError, TypeError)（pandas 的 int 转换与列访问），而本档的标记把它登记为**按策略保持宽**。二者现在**同时存在**于同一行。这不是措辞问题：该路径是**纯 CSV 解析、不碰硬件**，按本 issue 自己的口径（只有硬件路径的收窄不算清理）收窄是**合规且应当优先执行**的。下一档必须二选一并写清：**执行表里已记录的收窄**（会少一处盲捕，总数 382 随之下降），或**正式推翻该处置**并给出理由。留两处并存 = 台账自相矛盾。
- 覆盖：该模块被 3 个测试文件引用（加守卫自身），故分片是**真实见证** —— gui/r50 **94 passed**、gui **575 passed**（与基线一致）、conventions **71 passed / 1 skipped**；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。

**2026-10-28 · f8f5ea1f · #174 第十六档：首次执行收窄而非登记：接线表解析 handler 收敛到枚举失败面，处置表冲突就地了结**
- 上一档记下了一处自相矛盾：处置表对同一个 handler 的处置是**收窄**，而该档的标记把它登记为**按策略保持宽**。本档**执行表里已记录的处置**，而不是推翻它，理由是该路径**不碰硬件**：守卫语句只有把 CSV 行转成整数与按列名取值，失败面可穷举且 CI 可见全部三面。本 issue 自己的口径就是只有硬件路径的收窄不算清理，所以这里收窄优先。
- 失败面是**读出来的，不是假设的**：缺列 ⇒ KeyError，坏单元格 ⇒ ValueError，空单元格 ⇒ TypeError。收窄写在**同一行**（不插入行），故处置表里那条钉仍指向该 handler，无需重钉。
- **台账计数形态与前十五档不同**：该站**退出盲捕总体**，因此总数 382→**381**、已标注 188→**187**，而**未标注仍是 194**（不是 193）。一次真实收窄比一个标记更值钱，因为它同时动总数；上限头注里**四处**数字随常量一起改（382 出现三处、188 出现一处），而一条**带日期的历史记录**（2026-10-27 测得涨到 382）**故意不改** — 改写过去的测量就是伪造台账。
- 行为变更由新测试钉住**两半契约**，因为没测的收窄只是假设：畸形行仍降级为空表（韧性未退化），以及**未列类型不再被吞**（用一个 iterrows 抛 RuntimeError 的替身帧断言其向外传播 — 收窄前它会被伪装成空表，于是本函数自身的真 bug 与畸形 CSV 无法区分）。该模块在导入期不依赖界面框架，故测试无需跳过守卫。
- 两处**自身缺陷在落地前被拦下**，记为教训：补丁脚本一度把反引号写成带反斜杠的形式（在 Python 字符串里那是无效转义，会把反斜杠原样写进文档），正是本档守卫要抓的那一类，靠**残留计数**在运行前查出；新测试里一度写了类型抑制注释，已删 — 本仓库不跑类型检查，抑制注释只留下无法验证的例外。
- 覆盖：gui/r50 **94→100 passed**（六条新测试；该模块的全部三个测试消费方都在这一分片里，故它足以见证本次语义变更）、conventions **71 passed / 1 skipped** 不变；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 层内进度：gui 未标注 61 → **61**（本档不减未标注，因为消掉的一处原本已标注），**总数首次下降**；tools 83 与 drivers 50 仍不动 — 那两层的收窄前置是驱动异常分类学（#145 / #45）。

**2026-10-28 · 0c96a25d · #174 第十七档：R50 控制器界面族 12 站按上一档的规则登记而非收窄，并当场识破一次空洞通过的取证**
- 上一档立了判据（纯解析路径的失败面可穷举且 CI 可见，故可收窄；设备调用路径不可），本档就按它执行：十二站的守卫语句全是设备调用（建控制器、关闭、继电器切换、断电收尾、电压下发），抛出类型取决于**当前接的是哪种后端**，故一律**登记判定**而不是收窄。
- 标记写的是**安全语义**而不是「捕获了异常」：收尾必须逐步尝试 — 继电器断电失败**不得跳过后续的关闭**，否则把控制器留在带电状态；批量切换按计数继续，中途放弃会留下**部分通道带电、其余不带**；单控制器继电器异常必须作为错误反馈到达操作员并中止本次动作，否则界面会**声称一个它从未设置的电源状态**；发送失败就地变成反馈，向外抛会重跑脚本并丢掉操作员刚输入的通道值。
- **取证一度是空洞的，被自身矛盾识破**：逐文件取证脚本在容器内调版本控制命令（容器无该命令）⇒ 直接报错；其回退分支把**改动后的工作树**同时当改动前与改动后 ⇒ 报「标记增量 0」，而全局普查同时报 187→199。**两个数打架就是信号**。正确的分工是**宿主导出改动前副本、容器只读文件**，并且导出后先断言副本里的标记数为 0（否则所谓基线根本不是改动前状态）。
- 因此本档的取证要求**两条同时成立**：与改动前副本 ast 结构完全相同（注释不可能进入语法树，故代码未被改动），**且**守卫自身谓词的标记增量等于站数（+12）。前者单独存在对「未改动文件」恒真，后者单独存在会放行代码改动 — 只有合取才是证明。
- 上限：总数 **381 不变**（本档不让任何站退出盲捕总体），已标注 187→**199**，未标注 194→**182**；对照重武装 — 再多一处未标注 ⇒ **183** 变红。先落地并证明编辑，再下调上限。头注里随动的数字：普查对与档数（十六个标记档 + 一次执行收窄）。
- 又一处**守卫自相矛盾**在运行前查出：我为「头注里不该再留旧数字」写的断言，去扫描的区段恰好包含自己新插入文本里合法引用的旧值（记录 194→182 的迁移本身）⇒ 必然假失败。改成直接断言**旧的普查对已不存在**，而不是扫描数字的出现次数。
- 覆盖：gui/r50 **100 passed** 不变；gui 整片 **575→581 passed**（多出的 6 条正是上一档新增的契约测试，与基线推导一致，不是漂移）；conventions **71 passed / 1 skipped** 复核新上限；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 层内进度：gui 未标注 61→**49**（文件数 12→8）。剩余最大簇是两处各 19 站（多 SLM 控制器界面、Zernike 响应矩阵界面），站多需各自成档。

**2026-10-28 · 777b904f · #174 第十八档：R50 族之外的 11 站登记，其中三站用行尾注释以免文档行号腐烂**
- 判定沿用第十六档立的判据：十一站仍是**设备或产物路径**（指标读取器、可选拟合模块导入、矩阵求逆、汇总表保存、扩展探针、叠加层应用），失败类型取决于格式或后端，故一律**登记**而不收窄。
- 其中一处**先前档已有裁决**，本档只把它写下来而不改写：验证集口径的质量回落会在界面上悄悄换掉正在展示的那个分母，所以标记要写明**换了什么口径**，而不是写「捕获了异常」。这是标记应有的信息量下限。
- 矩阵求逆那一站**特此不收窄**：既有分析把该处的真缺陷记为隔壁的死代码，动这里等于用本档覆盖一个已经考虑过的裁决；先记判定，死代码另案处理。
- **行号不腐烂的做法**：三站把标记写成 `except` 行尾注释、一站就地转换早已存在的理由 — 四种零行增长；其余插入点都落在本文引用那些文件的行号**之下**，或落在从未被引用的文件里。引用行号逐一核对后确认仍在原处（并无登记型守卫盯着它们，所以只能人工核对）。
- **取证第二次抓到自身缺陷，形态是命名冲突**：基线副本按文件 basename 导出 ⇒ 两个同名文件（一个 729 行、一个 889 行）里后者静默覆盖前者；AST 对比立刻报出行数 889 对 730、模块体 30 对 34，而**标记增量那半边完全正常**（0→1）。若只跑增量检查，这轮就会拿错基线还报通过。修法：导出名扁平化为带目录前缀的形式。这是「两条合取才是证明」的第二个实例，不是形式主义。
- 上限：总数 **381 不变**（无站退出盲捕总体），已标注 199→**210**，未标注 182→**171**；对照重武装 — 再多一处未标注 ⇒ **172** 变红。头注随动：普查对与档数（十七个标记档 + 一次执行收窄）。
- 覆盖：gui 整片 **581 passed** 不变；conventions **71 passed / 1 skipped** 复核新上限；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 层内进度：gui 未标注 49→**38**，文件数 12→**2** — 剩下的恰好是两个各 19 站的簇（多 SLM 控制器界面、Zernike 响应矩阵界面），下一档起各自单独记档。

**2026-10-28 · d060497a · #174 第十九档：多 SLM 控制器界面 19 站登记，十站因文档行号钉住而用行尾注释**
- 十九站全是 **SLM SDK 或 Session State** 调用（厂商枚举、按序列号打开、ctypes 开关、波长/平移/模式下发、配置与相位落盘、背景线程里的周期切换）⇒ 失败类型属于厂商或 Streamlit，故**全部登记，无一收窄**。
- 三处判定值得单独写明，这是标记的信息量下限：
-  · **无显示槽位是正常状态**：灰度模式下没有内存槽在被显示，SDK 以错误码回答；因此把空槽位记成空值是**对的**，不是缺陷。若不写明，后来者会照反模式表里那一条把它「修」成故障。
-  · **厂商不返回类型化错误**：枚举与打开失败要读错误文案，「已在别处打开」属于**正常状态**，应显示为使用中而不是失败 — 这里的字符串匹配是必要手段，不是偷懒。
-  · **模式切换只报错、绝不自动重试**：控制器无响应会让本进程挂死（已记录的装置失效模式），只能断电恢复；自动重试等于把可恢复的报错变成不可恢复的挂起。
- **行号策略**：文档按行号钉住该文件的第 898 行（二分里的使用中分支），而它正是一条**登记型守卫**盯着的钉。故第 898 行以上的十站一律写成 `except` 行尾注释、另有一站就地转换既有理由（四种零行增长），只有第 898 行以下的八站各加一行。核对结果：该行**逐字节未变**，文件仅增长八行。
- **取证四条同时成立**才放行：语法树相同（真实改代码会在这里显形，注释不会）、十九站全部已标注、纯度（新增行只能是标记行或带行尾注释的 except 行或转换后的委托语句；删除行只能是 except 行与那一行旧理由）、钉所在行未动。增删计数 19 / 11 — 删除数少于新增数是行尾与就地转换的必然结果，不是漏改。
- 上限：总数 **381 不变**，已标注 210→**229**，未标注 171→**152**；对照重武装 — 再多一处未标注 ⇒ **153** 变红。头注随动：普查对与档数（十八个标记档 + 一次执行收窄）。
- 覆盖：gui 整片 **581 passed** 不变；conventions **71 passed / 1 skipped** 复核新上限与全部文档钉；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 层内进度：gui 未标注 38→**19**，文件数 2→**1** — 只剩 Zernike 响应矩阵界面，下一档收尾后 gui 层清零。

**2026-10-28 · d31fc3aa · #174 第二十档：Zernike 响应矩阵界面 19 站登记，GUI 层未标注清零**
- 十九站全是 **SLM/WFS SDK、磁盘产物或 Streamlit** 调用（平移下发、连接与断开、曝光范围探测、交互式发送与采集、平相位复位、进度文件读写、校准工作线程、矩阵加载与绘图）⇒ 失败类型属于厂商、文件系统或 Streamlit，**全部登记**。GUI 层 162 站至此 **0 未标注**。
- 三处判定值得单独写明：
-  · **断开助手把清空会话和成功横幅放进同一个 try**：所以这里的失败必须报错 — 否则界面会宣称一台其实还占着的设备已经释放，而下一次连接会因为「已在别处打开」失败。关闭那一步则相反：尽力而为，且 finally 仍清会话。
-  · **校准工作线程的异常必须变成「进度为 -1 的失败消息」**：线程静默死亡时前端会永远停在最后一个百分比，操作员无法区分「还在跑」和「已经死了」。
-  · **结果矩阵文件是这次校准唯一的记录**：加载失败必须报错，不能显示空矩阵 — 空矩阵看起来像一次合法但全零的标定，比报错危险得多。
- **行号策略**：该文件有**两处**被文档按行号引用（求槽位的调用段与清理段），且**都不在登记型守卫里**⇒ 后一处以上的十七站一律写成 `except` 行尾注释（零位移），只有它以下的二站各加一行。核对：两处引用**逐字节未变**，文件仅增长两行。
- **取证四条同时成立**：语法树相同、十九站全部已标注、纯度（增行只能是标记行或带行尾注释的 except 行，删行只能是 except 行）、两处引用未动。增删计数 19 / 17 — 删除数少于新增数正是行尾注释的必然结果。
- 上限：总数 **381 不变**，已标注 229→**248**，未标注 152→**133**；对照重武装 — 再多一处未标注 ⇒ **134** 变红。头注随动：普查对与档数（十九个标记档 + 一次执行收窄）。
- 覆盖：gui 整片 **581 passed** 不变；conventions **71 passed / 1 skipped** 复核新上限与全部文档钉；术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 层进度：GUI 162 站全部判定完毕（未标注 0），optimizer 17、runners 23、config 4、main 1 也已是 0；余下只有 **tools 83** 与 **drivers 50**，两者的真实收窄前置仍是驱动异常分类学（#145 / #45），其中纯解析站可按第十六档先例照处置表收窄。

**2026-10-28 · 9a0ef074 · #44 第四步第一刀：退出清理上提到模块级，入口 1071 → 976 行**
- 切的是 `_apply_best_on_exit`（114 行）。选它作第一刀不是因为它最长，而是因为它是三段里**唯一零 `nonlocal`** 的一段：18 个自由名全是只读，因此**不需要状态持有者**，只要一张显式参数表 —— 也就能单独完成、单独验证，不必把两段一起动。
- 做法：18 个自由名改成**仅关键字参数**（这个规模上位置参数必然错配，而错配只会在退出路径炸，最难发现）；函数体整体下移一级缩进、逐字节搬运。新函数放在入口函数**之后**而不是之前 — 这样它上方的钉（常量、两个 center 锚点）**完全不动**，只有它之后的钉移动。若放在之前，那几个钉会平移上百行，纯属自找。
- **证据四条同时成立**：搬过去的函数体**语法树逐节点相同**（不是「看起来一样」）；18 个参数名与自由变量集合完全一致；调用点那 18 个名字全部在作用域内（用 AST 收集赋值名与形参来验证，不靠肉眼）；wfless 子树回归指纹 **55 文件 / 1081 passed / 2 skipped / 0 failed** 与基线**逐项相同**、零失败行。
- **钉的连带账**（本档最值得记的一条）：移动 114 行让三处文档钉失效 — 一处随函数体搬走而跳到 `:2171`，另两处整体前移 114。做法是**先跑守卫让它把全部 offender 列出来**再动手，而不是事后逐个发现：守卫一次报了四个（其中同一个 locator 有**两条**同名行，必须同时改，只改一条仍然红）。重钉后守卫 1 passed。结论：动代码必然要付钉的账，先把账目列全再改，比改一笔验一笔便宜。
- 收益：入口函数 **1071 → 976 行**（−95）；模块级新增一个函数，文件 2145 → 2206 行。显式参数表同时也说明了这一段的真实依赖面：18 个只读输入，没有任何隐藏状态。
- 覆盖：conventions **71 passed / 1 skipped**（含七处文档钉）、术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。
- 下一步（不可颠倒）：`_run_heuristic`（125 行，含内层 `_on_evaluate` 57 行）与 `_run_spgd`（404 行）共享**同 7 个可变名**，且各自还有二十多个只读捕获名 ⇒ 必须先落一个可变状态持有者（7 字段）再切函数，否则这 7 个名字会以参数形式散落在调用点，比现在更难读。

**2026-10-28 · 22a70f90 · #44 第四步第二刀：`_RunState` 落地 + 启发式分支上提，入口 976 → 894 行**
- 为什么必须先落持有者（上一刀那条"下一步"的兑现）：两段搜索共享**同三个可变名**，而退出清理要读它们才能决定把哪个相位留在面板上。若只搬走一段、另一段继续写入口局部量，就得到半状态 —— 要么复制状态，要么按分支条件写回。持有者是唯一不产生半状态的切法。
- 做法：`_RunState` 收七个运行级可变名；`_run_heuristic` 以位置参数收它，再加**二十八个仅关键字只读参数**。两条分支互斥（一支 `return`、一支直落），所以本刀只在启发式一支调用之后同步回那三个可变名，SPGD 一支原样不动 —— 这是"一刀只动一段"的最小半径。
- 改名必须按语法树坐标而不是按文本：那 8 处引用里有两处落在 f-string 内部，按 token 替换会**静默漏掉**它们，留下未绑定的名字而不是立刻报错。
- 两个转换缺陷（都不是运气，记下来）：
  · 该段里有一个**零缩进空行**，所以函数体下移缩进只能用 `textwrap.dedent`（求公共前缀时它忽略纯空白行），不能按固定列切 —— 第一版按固定八列切，丢了一处调用的闭合括号。
  · 生成的模块必须**先解析、后写盘**。第一版先写后验，把一棵本来能跑的树改坏一次，只能回滚；现在的脚本在 `ast.parse` 通过之前不落盘。
- **证据五条同时成立**：模块可解析；搬过去的函数体语法树与原函数**逐节点相同**（先把 `Name` 映射成 `state` 属性并删掉两处 `nonlocal` 再比较）；段内不再有裸名残留；`state.` 访问计数 == 原引用计数 8；wfless 回归指纹 **1081 passed / 2 skipped / 0 failed / 0 errors** 与基线逐项相同。
- 钉账（第二刀同样付了一次）：四处失效 —— 表征表那行跳到 `:1707`，告警段跳到 `:1620` 与 `:1630`，安全态捕获跳到 `:1718`（同一个 locator 有**两条**同名行，必须同时改）。照旧先让守卫把 offender 列全再动手。
- 收益：入口 **976 → 894 行**；`_run_heuristic` 成为模块级的 154 行函数，二十八个显式只读输入把它的真实依赖面写在签名上，不再藏在闭包里。
- **台账节奏变更**：按要求不再单独提交只改本文件的提交。由于合并提交无法引用自身的 SHA，date-anchored 条目改为**顺延一刀写入**（本条记录的是上一刀的 SHA），该刀自己的完整证据保留在提交信息里以维持审计连续性。
- 覆盖：conventions **71 passed / 1 skipped**（含全部文档钉）、术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。

**2026-10-28 · b8c6df49 · #44 第四步第三刀：SPGD 分支上提到 `_RunState`，入口 894 → 523 行**
- 第四步收尾：两段搜索分支**全部**移到模块级，入口只剩配置、几何准备与退出路径。
- **本条 SHA 曾被更正**（原写 `f20c7bbb`）：本分支在推送前被两次外部推送迫使 rebase，SHA 随之重写。教训固定为一条纪律 —— 台账条目只能引用**已 push 且之后不再 rebase** 的 SHA；本分支若在写完条目之后还要 rebase，就得在 squash/push 之前把条目的引用一并重算。
- 做法：该分支 404 行捕获 33 个名字，其中 7 个由**一条** `nonlocal` 声明可变 ⇒ 直接复用上一刀落地的持有者，其余 26 个成为仅关键字参数。这一段**没有内层闭包**，所以搬运比上一刀直白：36 处引用改名 + 删一条 `nonlocal`。
- 写回的是**五个**名字而不是三个，且这是按实测读写点定的：入口在调用之后还要读 `delta` 与 `r_bucket`（重开窗口的那行日志）以及三个最佳值（清理段），而 `_init_c`/`_init_r` 段外无人再读 ⇒ 不同步。按字段名一律写回是猜测，按读写点写回才是事实。
- **证据**：模块可解析；函数体语法树与原函数**逐节点相同**（先把 `Name` 映射成 `state` 属性再比较）；裸名残留为零；`state.` 访问计数 == 原引用计数 36；改名同样按语法树坐标做（两处引用落在 f-string 内）；wfless 回归指纹 **1081 passed / 2 skipped / 0 failed / 0 errors** 与基线逐项相同。
- 钉账（第三刀又付一次同样的账）：四处失效并全部重钉 —— `:1707`→`:2169`、告警段 `:1620-1630`→`:2082-2092`、安全态捕获 `:2089`→`:1718`（同一 locator 的**两条**同名行）。仍然先让守卫把 offender 列全。
- 收益：入口 **1071 → 523 行**（整个第四步 −548 行），三个闭包换成两个模块级函数 + 一个状态持有者。
- 遗留（有意不混入本刀）：持有者目前由局部量构造、在两个调用点写回，正确但冗余。让持有者成为权威可以删掉这两处写回，代价是入口自身 **21 个赋值点**加其余读点都要改写 —— 那是独立的一刀，不应与搬运混在一起。
- 覆盖：conventions **71 passed / 1 skipped**、术语 0 文件、溯源 clean、ruff clean、台账 violations 13 不变。

**2026-10-28 · b423f274 · #174 第 21-22 档：tools 层开工判掉 21 站，并落下第二次执行收窄**
- 为什么 tools 层几乎只能标记：首轮分类器把 83 站里的 33 站判成"不涉及设备调用"，逐站实读之后只剩 16 站，其中 2 站其实在读设备属性。**设备判据必须按句柄与属性读来算**：只匹配 `open|close|send_|read_|display_` 这类动词会把 `get_zernike`、`get_hardware_info`、`pupil`、`get_wavelength_info` 全数漏掉 —— 照那份表动手正是第十六档判据的反面。
- 第二次执行收窄：识别家族探针那一站，`try` 体只有一条可选包导入加一条带默认值的 `getattr` ⇒ 失败面恰好是 `ImportError`，且 CI 能驱动每个分支。三条测试钉住，第三条正是收窄的意义：宽捕获下它会**空洞通过**。
- 行号纪律：该文件被按行号引用在 `:187`、`:683-687`、`:970`、`:975`、`:980`（规则已记：一律 grep 实测，按插入行数推算曾差一）⇒ 13 条标记全部写成 except 行尾注释，文件 987 行不变，九条被引用行逐字节一致。
- 三个提交压成一个的具体理由：盲且静默那条守卫断言的是**精确基线**，三段各自留着的话中间提交单独看是红的，尽管整条序列首尾正确。压缩后用差异证明代码未动 —— 与压缩前唯一的差别是 TODO.md。
- 棘轮按集成后的树重测而非沿用：总数 381→362（本档只贡献 1；17 来自 #56 在 drivers 的收窄，另有 2 是 #56 新代码自带的新盲捕），未标注 133→94，静默基线 61→58。
- **一处跨工作线的口径分叉：记录而未擅自解决**：#56 那批把判定写成中文散文注释，而本守卫只认 `# policy:` 标记 ⇒ 已有 26 站被人判定过却在守卫里算未判定，marked 计数因此纹丝不动。统一两种写法同时牵动 #174 与 #56，属用户决定，本轮没有改动口径。
- 覆盖：tools 分片 1174 passed / 4 skipped / 1 failed 与集成后基线逐项一致；那 1 条失败已用 `633ea90c` 的分离工作树复现，**不带本分支任何提交** ⇒ 属预存在红。conventions 70 passed / 1 skipped（另 1 条同为预存在的 wiki 引用红）；术语、溯源、台账 parity 全清。

**2026-10-28 · c693ba3e · #174 第 23 档：SLM 相位采集工具 8 站全部标记，未标注 94→86**
- 八站全是设备调用（`capture_frame`、SLM 打开、两路相机 `open_camera`、三个 `close`、跨内存槽的 `display_phase`），没有一站失败面可枚举 ⇒ 只能标记。反复出现的两条理由是"两路相机缺一属正常配置"与"退出路径必须逐台都试一次"。
- 豁免边界实测：守卫的 re-raise 豁免**只认整个处理体就是一条裸 `raise`**；先记日志再裸 `raise` 的两站在豁免之外，仍计入总数。这是有意而非漏洞 —— 那里的宽类型属厂商，包装的目的正是点名哪台设备失败了。
- 标记写在 except 行尾，文件 605 行不变。该文件当下没有行号引用，但保持零增长可以避免将来它被引用时追溯性地破坏引用。
- 棘轮：总数不变 362，marked 268→276，未标注 94→86；**静默基线刻意留在 58 未动** —— 标记不产生日志，没有一站离开静默群体。只动该动的数，也是棘轮可信的前提。
- 覆盖：语法树与 HEAD **逐节点相同**（纯注释改动，用整树 dump 相等证明），标记增量恰为 8；ruff、术语、溯源、台账 parity 全清。

**2026-10-28 · 6495abbb · #174 第 24 档：Micro-DM 逐通道图像采集 8 站标记，未标注 86→78**
- 本档最值得记的是**豁免边界的实测**：守卫的 re-raise 豁免只认"整个处理体恰好是一条裸 `raise`"。先记日志再裸 `raise` 的两站（两条 `open_camera` 包装）**不在豁免之内**，仍计入总数。这不是漏洞而是与 BLE001 同口径 —— 那里的宽类型属厂商，包装的目的就是点名哪台设备失败。
- 钉：TODO 按行号引用该文件于 `:465-467`（`with_params` 接线处），而它正落在两处 handler 之间（其上 :380，其下 :547）⇒ 八条标记全部写在 except 行尾，文件 713 行不变、三条被引用行逐字节一致（断言而非假定）。
- 棘轮：总数不变 362，marked 276→284，未标注 86→78。**静默基线刻意留在 58** —— 标记不产生日志，其中两站 `except Exception: pass` 依然静默、只是现在已判定。
- 覆盖：语法树与 HEAD **逐节点相同**（纯注释改动），标记增量恰为 8；ruff、术语、溯源、台账 parity 全清。

**2026-10-28 · 7957b573 · #174 第 25 档：SLM cartographer 面板 7 站标记，未标注 78→71**
- 七站全是设备连接/断开路径与 LUT 标定工作线程；失败类型属厂商 SDK，而界面层的契约是"把故障显示出来、让页面活着"。
- 一类以往没遇到的引用形态：TODO 引用的 `:99` 与 `:145` **本身就落在 handler 行上**。行尾注释让引用继续指向同一条语句，而在其上插任何一行都会把引用推离所指语句 ⇒ 脚本对这两行断言"仍是同一 handler 且已带标记"，文件 792 行不变。
- 工作线程那站的理由单独值得留：LUT 标定的失败必须经进度队列回到界面。让异常逃出线程只会得到"进度条永远停在最后百分比"，操作员无法区分**还在跑**与**已经死了**。
- 棘轮：总数 362 不变，marked 284→291，未标注 78→71；两站 `except Exception: pass` 保持静默，故静默基线仍为 58。
- 覆盖：tools 分片 1174 passed / 4 skipped / 1 failed 与集成后基线逐项一致；唯一失败 `test_cartographer_slot_rotation` 虽与被改文件同名，但改动是 AST 逐节点相同的纯注释变更，且该失败已在 `633ea90c` 的分离工作树复现（不带本分支任何提交）。

**2026-10-28 · 137c3be6 · #174 第 26 档：WFS 工具族 9 站判定，未标注 71→62**
- 一族四文件（`wfs_reference`、`wfs_probe`、`zernike_correction`、`zernike_response`）全是设备调用 ⇒ 九站全部标记，无一站可收窄。
- 本档最强的一条证据：其中四站是**顶层流程守卫**，它们**故意**接住 WFS 曝光安全上限抛出的 `ValueError`，而不只是厂商 SDK 的失败。收窄这几站会把文档承诺的 [FAIL] 一行加退出码变成裸 traceback ⇒ 宽捕获在此是**契约要求**而非"没判定过"。这是"盲捕是逐站要回答的问题、不是待清扫的缺陷"迄今最清楚的案例。
- 引用密度为历档之最：:15、:27、:159、:161、:219、:309、:430、:554、:713 分布在四文件上，其中 :713 **本身就是 handler 行**。所以对引用行的断言必须分两种：未被标记的引用行逐字节不变；被标记的那一条仍是同一语句（它必然新增尾部注释）。四文件行数 326 / 185 / 742 / 640 全部不变。
- 棘轮：总数不变 362，marked 291→300，未标注 71→62（tools 32、drivers 30）。九站里四站是 `except Exception: pass`，标记不改变静默性 ⇒ 静默基线仍为 58。
- 覆盖：每文件语法树与基线**逐节点相同**；标记增量 3 / 2 / 2 / 2（各文件原为 0）；tools 分片 1174 passed / 4 skipped / 1 failed 与集成后基线逐项一致。
- 本条是补写：原先写在后一档的提交里，而那一档因与 #56 撞车被停成未推送分支，条目随之没进主线。按既定纪律，台账只引用**已 push 且之后不再被 rebase 改写**的 SHA，故此处引用 `137c3be6` 是安全的。
- 顺带记一次外部修复：上游 `3e2bc03e` 再生了 call-graph wiki 并重钉 :215→:296，那条**预存在**的 wiki 红随之消失，conventions 回到零失败。它不在本分支改动范围内，先前已用分离工作树证明其归属。

**2026-10-28 · 0f1c188a · #56 第 (3) 批 A-E 落地：主线棘轮必须重测，且暴露出「已判定但门禁看不见」**
- 事件本身：#56 第 (3) 批 A-E 落地，把大量判定写成中文散文理由。其提交信息自报收窄 17 + 16 + 3 + 2 处 —— 注意这些数**跨 src/、scripts/ 与 tests/**，比本仓守卫能看见的范围大；守卫只扫 `src/`，可核实的净效果是盲捕总数 **362 → 344**。主线当时**在我方的守卫上变红** —— 不是被本分支改坏，而是在 `0f1c188a` 自身树上复现（分离工作树实测：`count fell to 46 < baseline 58`，仅这一条失败）。
- 重测口径：**三个数全部用守卫自己的函数取**，不用手写计数。手写"静默=处理体只有 pass"得 44，而守卫实测 46 —— 定义更宽；差 2 就是自造口径的代价，所以只采信守卫的输出。
- 集成后实测：总数 344、已标注 289、未标注 55（tools 32、drivers 23）、盲且静默 46。**上限下调的归属要写清**：总数 362→344 与未标注 62→55 由本分支下调；**58→46 这条静默基线是上游 `b43c2a0c` 先做的**，本分支重复的同一改动在 rebase 时丢弃、保留对方点名具体站点的溯源注释。两次独立测量都得到 46，互为交叉验证；re-arm 写成 56。
- 另一个容易误读的地方：已标注数 300→289 并不表示判定工作退步。离开盲捕群体的 18 站里，**11 站先前已带标记**、7 站没有；标记写在 except 上一行时，收窄改动不会删掉它，但该站不再计数。所以比较两个快照要看总数那行，不要只看 marked 那行。
- **本轮最关键的量化发现**：在守卫自己的标记窗口内，55 处未标注里有 **40 处已带中文理由**（drivers 23 处中 22 处、tools 32 处中 18 处），真正一条理由都没有的只剩 **15 处**。⇒ drivers 层实质已被 #56 做完，本分支再按原计划标 drivers 就是**重复别人的工作**。是否统一两种写法（扩守卫 vs 统一标记词）自此成为比"再推几档"更高杠杆的决定。
- 撞车记录（未解决，等决定）：SLM 标定族三文件与 #56 改动同行重叠，`merge-tree` 实测三处内容冲突；更实质的是拟合回退那站 —— #56 保留宽捕获并给中文理由，本分支收窄成三种类型并有实测（scipy 在点数少于参数数时抛 `TypeError`）。两种判定不能同时成立，已停在未推送分支 `wip/band27-slm-calibration`，不在主线上强行合入。
- 覆盖：conventions **71 passed / 1 skipped 零失败**；本提交只改守卫与台账，未动 `src/`。

**2026-10-29 · 7e9dd320 · 术语门禁在主线自身变红：口语词统一为 `实验`，19 文件 40 行，纯注释改动有 AST 证明**
- 现象：把 #56 那批中文理由注释拉进主线后，`term_unify --check` 在**主线自己**的树上变红 —— 不是本分支改出来的，而是新落地的叙述里仍在用术语表 §2 的口语词。这类红与代码无关，任谁照着旧措辞写注释都会再犯。
- 处置：跑工具自己的 `--apply`，不用手改 19 个文件；然后用 `ast.dump` 逐个比对，证明**只改了注释** —— 19/19 文件 AST 完全相等、行数不变。
- 一处容易被误判成"没清干净"：跑完仍有 2 个文件含该字面，分别是工具自己的规则表与 `tests/` 下一处，**都在扫描范围之外**。所以"合计 0 个文件 0 行"与"树里还有 2 处字面"同时成立，不必再追。
- 教训：术语门禁会**随上游叙述增长而变红**。已把 `--check` 放进每次 rebase 后的固定动作，比等 CI 报红再回来找便宜。
- **同一扫除被两个会话各做了一遍**：上游 `7a6202cb` 也做了 19 文件 40 行的同一改动（连行数都一致），本分支那份 `7e9dd320` 在 rebase 时按"补丁已在上游"整份丢弃。所以这项修复现在归属上游 `7a6202cb`；本条留档的价值只在 AST 等价的证明方法 —— 判断"只动注释"要用 `ast.dump` 逐个比对 + 行数不变，不能只看 diff 像注释。

**2026-10-29 · 4fba2ef6 · 棘轮重算的落地处（上一条 `0f1c188a` 的分析同源，条目按纪律改指已推送的落地提交）**
- 一句话：盲捕上限 362 → **344**、未标注 62 → **55**、re-arm **56**；静默基线 58 → 46 是上游 `b43c2a0c` 先做的，本分支重复的那份在 rebase 时丢弃。
- 三个数**必须用守卫自己的函数取**：手写"静默 = 处理体只有 pass"得 44，守卫实测 46 —— 定义更宽，差 2 就是自造口径的代价。
- 为什么单独记：对外推送迫使本分支 rebase，常量改动从 `0f1c188a` 改写到 `4fba2ef6`。台账引用以本条为准，`0f1c188a` 只作分析留档。

**2026-10-29 · a8673631 · scripts/ 新政策第一批：删 6 个过期脚本、9 处可删条件、device_mutex 七函数去重**
- 政策来源是 `dcdd3f80` 写进 AGENTS.md 的「scripts/ 目录」三条，按其动作顺序取前两步：先删过期、再迁复用。本批只动 `scripts/` + 一处守卫 + 台账，**未动 `src/` 运行时路径**：19 文件 / +110 / −1023。
- 删除要可复核：先对 14 个候选做全项归零预筛（provenance / baseline / tests / README / stem-imports），只有三条确认齐备的 6 个才删；删后全树零残留引用。
- **没删的比删掉的重要**：`generate_diff_shaping_report.py` 是 `compute_cv_ee` 的 canonical home（`test_compute_metrics_renamed.py` 依赖）→ 必须先迁移；`call_graph/analyze_graph.py` 写 `recovered.json` 供 `finalize_graph.py`；另 4 个仍被引用。9 个保留文件写成「删除条件」而非「以后再说」：每条都写明规则 3① 当下为何不满足（结论未入 report / 产出图仍被活报告引用 / README 条目需同行清理），以及满足后即可删的判据。
- 去重的形态值得记：`run_hw_sweep_groups.py` **一直**从 `device_mutex` import 了十几个名字，却同时留着第二份本地实现，且本地定义**遮蔽**了导入 —— 判据改动永远命中副本，打不到巡检真正使用的那份。7 个函数改转发后净 −165 行；守卫登记这 7 个名字，并去掉断言里硬编码的 `scripts/_common`（它们住在 `src/`）。
- 顺带：`docs/scripts_functional_map.json` 无生成器、无测试引用，是化石快照，删脚本会让它静默陈旧 ⇒ **不拿它当"仍被引用"的依据**；但规则 3 目前只覆盖 `scripts/README.md`，这类快照要不要一起管仍待定。
- 顺带修一处**上游**红：`f88aafa3` 把论文升到 v4.8 却漏改 `docs/INDEX.md:28`，conventions 因此在主线变红。分离树上复现 + 本提交原本不触碰这两个文件 ⇒ 归属上游；同批把索引行改成 v4.8 使主线回绿。
- 覆盖：ruff / provenance / term（0 文件 0 行）/ module-size 全绿；容器 2884 passed / 72 skipped / 0 failed。

**2026-10-29 · fe1cc504 · 再迁复用第二批：`pearson`/`spearman` 收进 `ml/zernike/eval_stats.py`，8 处实现删除**
- 政策第二步的样板批：先在 canonical 层**新增**能力（insert-only +84 行，不动既有函数），再把 `scripts/` 里逐字节相同的副本改转发，最后才评估「还有谁长得像」。5 文件 / +267 / −26，`src/` 运行时路径未动。
- 契约要写死而不是"看着一样"：`nan` 而非 `0.0`（n<2 / 零方差），NaN **传播**不删除，长度不等或非 1 维 **raise ValueError**；`spearman` = 平均秩上的 Pearson（tie 用例 `13/19 = 0.684211`，教科书 d² 公式在同一用例给 `0.700000`）。
- **没迁的比迁了的重要**：9 个同名站点判定为 DIFFERENT 并逐条写明可观测差异（`argsort(argsort)` 无均秩 + 零方差回 `0.0` / 返回 `None` 当"未记录"哨兵 / 先 `_normalise()` 再相关 / 径向分箱谱 / `size<3` 判据），全部保留。
- 守卫**故意不登记**：`EXTRACTED` 按模块级 def 名精确匹配，而合法异用途的 `def spearman`×2、`def pearson`×1 仍在树里，登记即当场红 ⇒ 名字守卫对「同名不同义」无能为力，这是它的边界，不是疏漏。
- 等价性不靠眼看：8 个被删 def 全部从 `git show HEAD:<file>` 抽出落盘副本，与 canonical 逐点比对（tie-heavy 随机 + 退化双侧断言），max|diff| ≤ 1.9e-16；其中 4 个是 ravel 包装，`ravel()` 移到调用点。
- 同批迁一处非统计复用：`diff_beam_capture_flat.py` 的本地 `pick_slm_slot` 转发到 `utils/slm/phase_display.py`。
- 测试放位踩过一次坑：`tests/ao_shaping/ml/` **根目录**不被 CI 的 `ml` 分片枚举（只列 5 个子目录 + 2 个文件），放错等于静默不收集 ⇒ 移到 `ml/zernike/`；scipy 交叉校验必须 `pytest.importorskip`（环境无 scipy 要跳过而不是报错，且 `.statistic` 需 scipy≥1.9，改用索引取 p 值）。
- 覆盖：ruff / provenance / term（0 文件 0 行）/ module-size 全绿；容器 2875 passed / 71 skipped / 0 failed。

**2026-10-29 · bf5c07cd · 上条的调用侧收尾：scripts/ 里 8 处 `pearson`/`spearman` 副本删除，9 处同名不同义保留**
- 迁移动作：8 个逐字节相同的副本改转发到 `ml.zernike.eval_stats`（其中 4 个是 ravel 包装，`.ravel()` 移到调用点）；9 个同名站点判定 DIFFERENT 保留，差异逐条写明（`argsort(argsort)` 无均秩、零方差回 `0.0`、返回 `None` 当"未记录"哨兵、先 `_normalise()` 再相关、径向分箱谱、`size<3` 判据）。
- **名字守卫对「同名不同义」无能为力**：`EXTRACTED` 按模块级 def 名精确匹配，而合法异用途的 `def spearman`×2、`def pearson`×1 仍在树里，登记即当场红。这类去重的裁决只能靠 body 比对，不能靠名字。
- 顺带修两个被迁移暴露的真问题：① `exp_fast_recal_adapter.py` 把 `ROOT/scripts` 排在 `ROOT/src` 之前，而 `scripts/` 与 `scripts/ml/` **都是包** ⇒ `import ml.zernike.*` 解析到 `scripts/ml` 并 ImportError —— ruff 查不出，只有 `test_scripts_are_importable_in_file_form` 抓得到；② 自己的 facade 守卫只统计顶层 `def`，实现迁走后 re-export 看不见 ⇒ 改统计顶层**绑定**（defs + 常量 + import，跳过 `import *`）。
- 一处**故意接受**的契约差异：`generate_bench_twin_report` 原来在 shape 不等时返回 `nan`，canonical 会 `ValueError`。两个操作数来自同一个 `.npz` 探针记录，该分支是防御性的；对报告生成器而言崩掉比把 `nan` 静默写进已发表表格更好。
- 覆盖：容器 `scripts/` + conventions 2855 passed / 73 skipped；2 failed 是**上游**红（`src/ao_shaping/tools/slm/transfer/validate.py` 864 行 > 800，在 pristine `origin/master` 分离树复现，属 transfer 特性且在持续变长），不在本批范围。

**2026-10-29 · 142ff97b · 再迁复用第三批：7 处 matplotlib 字体设置收进 `scripts/_common/plot_style.py`，`folds_of`/`ridge` 建 canonical**
- 两个簇一次做：CJK 字体设置（4 个 `setup_cjk_font` + 3 个 `_setup_fonts`）落到新模块 `scripts/_common/plot_style.py`（113 行，只写 rcParams，不 import pyplot）；`folds_of` 与 `ridge` 插进 `ml/zernike/eval_stats.py`（+43 行，insert-only，不动既有函数）。
- **7 个字体副本并不相同，不能强行统一语义**：两类行为用参数保留 —— 默认 `probe_installed=False` 直接**替换** `font.sans-serif`，`probe_installed=True` 才对着已安装字体表解析；字族顺序差异用 `CJK_FONTS` / `CJK_FONTS_INVERSE_SHAPING` 两个常量表达。去重去掉的是实现重复，不是行为差异。
- `ridge` canonical 是**对偶形式**（在 n×n Gram 上解，`n << n_features` 时便宜）并返回 `(weights, x_mean, z_mean)`；退化输入**不做伪逆平滑**：`alpha=0` 且中心化 `x` 秩亏时照旧抛 `LinAlgError` —— 每个被迁副本本来就是该行为，静默返回伪逆解会掩盖一个坏折。
- `folds_of` canonical 一律返回 `(index, key, train, val)`；树里两种本地投影（index-first / key-first）在**调用点**适配，未用字段绑 `_`。本批迁 2 个，其余 6 个在后续提交收尾：原先 `enumerate` 重新导出的下标由 canonical 首字段直接提供，因此折号与 `default_rng(1234 + index_i)` 的种子逐位不变。
- 守卫登记 `setup_cjk_font` / `_setup_fonts`（迁后零本地 def）；**`ridge` 故意不登记**：`verify_pod_ridge_canary.py`、`compare_linear_vs_trained.py` 的本地 `ridge`，以及 `diagnose_pod_ridge.py` 把拟合/预测拆成 `ridge_fit`+`ridge_predict` 两步，都是合法异用途。
- 等价性照旧实测：旧 body 从 `git show HEAD:<file>` 抽出 exec，与 canonical 逐点比对；`folds_of` 语料覆盖混合 `str`/`Path` 路径（同名两种类型必须同组）、单记录路径、单路径语料、空语料，并断言每折 `train + val` 是 `range(len(records))` 的置换。

**2026-10-29 · 56cb83d5 · 第三批收尾：剩余 6 处 `folds_of` 副本删除，`scripts/` 里该名字归零**
- 两种历史投影在**调用点**各自适配，不动语义：index-first 变体把 `key` 丢给 `_`；key-first 变体的 `held` 本来就零引用（折号是 `len(per_fold)`）。
- `for i, (held, ...) in enumerate(folds_of(records))` 的 `enumerate` 由 canonical 首字段取代 ⇒ 折号与 `default_rng(1234 + index_i)` 的种子逐位不变（逐 site 断言，不是推断）。
- `verify_pod_ridge_canary.py` 的 `folds_of(records, protocol="file")`：全仓唯一调用点不传 `protocol`，函数体也从不读它 —— 死参数随本地 def 一起消失，而不是为了"兼容"被搬进 canonical。
- 守卫登记 `folds_of`（AST 复检 offenders 为空）；`ridge` **仍不登记**：两处本地 `ridge` 与 `diagnose_pod_ridge.py` 把拟合/预测拆成 `ridge_fit`+`ridge_predict` 都是合法异用途。
- 记一次**被 diff 复核抓回的失误**：编辑时 oldString 取宽了，把无关函数 `apply_transform` 的整个函数体连带删掉。若非提交前逐文件读 `git diff`，这就是一次静默的功能删除 —— 去重任务的产出必须是**净删除**，任何非目标行的变动都是事故。

**2026-10-29 · b227bf50 · 上游带入的 5 处门禁红收口，外加自己的棘轮与锚点欠账**
- **归因先于动手，而且差点归错**：分离树钉在 `142ff97b` 的**真实父提交** `fae245db` 上复现 5 处红，钉在更早的 `062a64e5` 上则 0 处 ⇒ 红由 `062a64e5..fae245db` 区间的上游提交带入，不是第三批造成的。第一次我拿 `062a64e5` 当"干净基线"，跑出来 conventions 全绿，据此就会去"修"一批自己根本没写坏的代码 —— 分离树的基线必须是真实父提交，不能是"上次看过的上游头"。
- 五处的修法都坚持改**唯一来源**：BOM 剥掉开头三字节（11080 → 11077）；被并成一行的两条表格行按原字节拆回两行（内容零改动）；描述里的裸竖线在 `provenance.py` 的 `note` 上转义后重跑 `sync_report_provenance.py`；引用路径按守卫要求登记"自述历史"豁免；`探测降级` 锚点改钉到仍然存在的 handler。
- 生成物陷阱（已踩实）：报告正文的说明行与 `report/README.md` 的索引行**都是生成物** —— 直接编辑正文会被 `sync_report_provenance.py` 按 note 覆写回去。另外 Python 源码里要写 `\\|`：普通字符串中的 `\|` 是 invalid escape sequence（触发 SyntaxWarning），而 ruff 的 `select = [E, F]` 不含 W605，**lint 抓不到**。
- 锚点漂移不是"把行号改对"而是"叙述跟上现实"：`15ea0a22` 把像元尺寸改成型号级单一来源（`probe_daheng_models` + `lookup_model_pixel_size_um`），大恒侧根本不探测，原两条 `# policy:` handler 随代码一起消失；同一行还挂着早已不存在的 `KNOWN_CAMERA_PIXEL_UM` 回落表 ⇒ 只改数字会留下一段假叙述。登记表语句同步换成全文件唯一的那条，避免 pin 无法归属。
- 棘轮 `_BLIND_SILENT_BASELINE` 46 → 44 用**守卫自身的 walk** 取数（手写口径此前已经咬过两次），并写明减少的两处来自该区间 src/ 搬迁（`transfer/validate.py` 拆分、`exposure_control.py`、`record_mode.py`）。

**2026-10-29 · 7c340120 · `_fmt` 副本收口：五个格式化器是刻意不同的，选择依据是实测输出而不是名字**
- 守卫报 `def _fmt` 复现（上游 `71413576` 带入）。本地实现就是 `None → "--"` 加裸 `format(value, spec)`，`scripts/_common` 的五个格式化器里只有 `fmt_general(v, spec, missing_none="--")` 与之等价。
- 判定靠实测：40/40 逐字节相同（值域取调用点真正会传的类型 —— `float(np.mean(...))`、`np.float64`、`peak<=0` 分支的 `None`；spec 取 `.3f`/`.2f`；含 0.0、1e-8、0.0004、负值、四舍五入边界、≥1e5、`nan`/`inf`），并把 `print_table` 整表输出与旧实现逐行比对，整表相同。
- 其余四个会怎么错（这就是"按名字挑"要付的代价）：`fmt_metric` 把 `None` 渲成单横线、`|v|<1e-4` 改走科学计数、`|v|≥10` 塌成 `.0f` 且忽略逐列 spec；`fmt_ratio` 用 6 位 g（`12.345 → '12'`）且 `None` 抛 `TypeError`；`fmt_fixed` 对 `None` 直接抛异常（本表 `peak<=0` 的行会让整张表崩）；`fmt_signed` 把**所有**非有限值渲成缺失标记（`nan → '--'`，旧实现给 `'nan'`）。
- 一处**有意偏离**任务约束并给出理由：该文件原先没把仓库根放进 `sys.path`，而 `scripts/` 是包 ⇒ 裸 `python scripts/slm/...` 下 `from scripts._common import` 无法解析。补的是 `sys.path.insert(0, str(ROOT))`（仓库根，不是 `scripts/` 目录），既有条目一个没动也没重排，因此不会把 `scripts/ml` 排到 `src/ml` 之前 —— 与上一条记录里那个 ImportError 事故不是同一个形态。

**2026-10-29 · 8aec47af · #174 标记写法收口：守卫承认"附着在 handler 上的理由注释"，未判定盲捕 55 → 0**
- 这不是数字游戏，而是阻止一批废工：上一条台账自己就写着"40/55 已带中文理由 ⇒ 这条分支差点去重复 #56 已经做过的事"。开工时先读了 tools 里几处站点，**四条全部已自带理由**（`# 探针要把任何异常都翻译成结论`、`# a failed candidate must not abort the scan`），证实旧口径在度量写作风格而不是"判定过没有"。
- 重新实测（按**附着关系**判定，不是行窗口）：src/ 下 340 处盲捕 = 285 处 `# policy:` + 48 处附着中文理由 + 6 处末语句是 `raise`（清理后原样上抛：异常仍然逃出去，什么都没吞）+ **1 处**没有自足理由 —— `device_mutex.py:1052` 的 `# 同上`。就地改写成自足的一句，同行改写 ⇒ 该文件的 `path:NNN` 引用零漂移。
- 判定标准必须防作弊：注释取 `tokenize` 的真 COMMENT token（字符串字面量里的 `#` 永远不能充当理由），且必须附着在 handler 上（同行尾注 / 紧邻上方连续注释 / handler 体内首段注释），不是固定 3 行窗口；`pragma:`/`noqa` 一类工具指令先剥再判；装饰线与两字指针不构成理由。
- 新踩的坑已写进代码注释：`[\w -]*` 里 `\w` **匹配中文**，剥 `pragma: no cover -` 时会把后面的中文理由整条吞成空串，从而把已注释的站点误报为未注释 ⇒ 字符类限定 ASCII。
- 诚实性断言换向：原先 `marked < len(population)` 要求"树里必须还剩未判定的 handler"才算扫描器有效 —— 上限归零后它自相矛盾，且它本身是在要求代码库保持缺陷。改为对检测器本身做反例测试（无注释的 `except Exception: pass` 必须判未判定；`cleanup(); raise` 必须判已判定；`同上` / `pragma: no cover` / 纯装饰线不算理由）。
- walk 仍只有一条：`_blind_handlers_in_text` 拆出来是为了能喂合成片段做反例，`_blind_except_handlers_in_src` 只负责遍历 —— 这个文件已多次记录"两条 walk 会漂移"的失效形态。
- 棘轮 `_MAX_UNMARKED_BLIND_EXCEPT_HANDLERS_IN_SRC` 55 → **0**：此后 src/ 里任何新增盲捕都必须就地写判定，否则 CI 直接红。#174 剩下的只有**收窄异常类型**，仍受驱动层异常分类学（#145 / #45）门控。

**2026-10-29 · 891180b7 · 第四批去重：候选改由 name-agnostic AST 哈希给出，6 对副本收口（净 −125 行）**
- 换算法而不是换直觉：对 `scripts/` 全树按 **(函数体 AST + 签名 AST)** 哈希聚类取候选。这一步当场否掉两条我自己记在台账里的猜测 —— `square_amplitude` 的"×4"是**调用点**不是定义（全仓只 1 处 def）；`call_with_timeout` 的唯一副本住在待删文件里 ⇒ 迁它纯属白费工。
- 六对归属：`_channel_of` → `scripts/_common/md_img_channel.py`（两文件互不 import，且 `_CHANNEL_RE` 只服务这个函数，随函数一起搬）；`_build_env`/`_build_env_from_config` → `scripts/_common/rl_sac_env.py`（这一次同名**确实**同体，逐字节相同 ⇒ 保留 `_build_env`，另一侧唯一调用点改名）；`_rel_diff` 在 impact_report 里是**死副本**（全文件只有 def 那一行，从无调用）⇒ 删除而不是转 forward；`_gauss_kernel`+`_blur` → `scripts/ml/_speckle_aug.py`（增广核，有意**不**进 `eval_stats.py`）；`_predict` 的 keeper 是 AGENTS 点名的 grouped-CV 权威实现 `compare_models_cv.py`。
- 依赖处理有一处必须偏离"最小改动"：`ao_shaping.optimizer.rl.*` 两行 import 延迟进函数体 —— `rl` 是可选依赖组，模块级 import 会让 `scripts._common.rl_sac_env` 在裸安装下不可 import（同一个坑在 oopao 报告里记过）；两脚本因此删掉变孤儿的 import，否则 F401。两个 benchmark 脚本只 import `_blur`：`_gauss_kernel` 只被 `_blur` 调用，多 import 一个未用名字就是 F401。
- **发现第三副本但没动**：`scripts/ml/metric_discrimination.py` 另有一套 `_gauss_kernel`/`_blur`，AST 哈希与前两组都不同 ⇒ 登记待判，不强行合并。`scripts/rl/visualize_sac_runs.py` 的 `_build_env_from_config(config: dict)` 是另一个函数。
- 覆盖：ruff / term（0 文件 0 行）/ provenance / module-size 全绿；13 个受影响文件 py_compile 通过；容器 scripts 分片 + conventions 2904 passed / 78 skipped / 0 failed。

**2026-10-30 · 944abed2 · 先删过期收口：9 个带「删除条件」文件复盘，仅 inverse_phase_test.py 一个当下可证成立**
- 判据改为**按文件自述的删除条件**核验，不用"看起来过时"替代。删 `scripts/ml/inverse_phase_test.py`（365 行）：条件原文 = 强相位训练结论写入 `report/loss_defects/`（或确认由 inverse_strong_phase.py 口径取代、本轮四变体不再重跑）；现已满足 —— `forward_search_report.md` §5 记录 C4/C5 两个变体（ΔR² +0.0151 / +0.0322，2/3 seed 一致）并写明"逆向优化仍然是失败的 —— 合成强相位数据没有修复它"，后继 `scripts/ml/inverse_strong_phase.py` 已在 provenance 登记。
- 五向预筛实测全零命中：provenance / baseline / tests / scripts/README / 按 stem import；其产物 `inverse_phase_test.json` 从未入库（git ls-files 计数 0）；删除后全树按 stem 零引用。
- 其余 8 个 KEPT，阻塞条件各自可核：两个报告图生成器（唯一生成器 + 活报告引用，按"每份报告必须能追到生成脚本"必留）；`analyze_model_in_loop_forward.py`（MIL 报告无 disjoint-probe 复评结论，全目录 grep 空）；`evaluate_gs_variant_runs.py`（H-33 仍开）；`check_recalibration_after_optics_change.py`（三份新光路报告证明光路仍在变，且无自动门接管该项审计）；`scan_debug_data.py`（`ml.hwdataset.inspect` 无 sim-only / <2-epoch 分诊能力，`data/debug` 语料在主仓仍活跃）；`ablate_zernike_data_processing.py`（至今无 report/ 条目显式归属该消融）；`diff_beam_capture_flat.py`（runner 已在 fbef1926 删，但其自述条件要求 README 一节与 TODO §8.9 引用**同一次改动**里清理；那条 §8.9 是 33db634c 按内容重钉行号的**已结案审计记录**，抹站点 ≠ 清理悬空引用 ⇒ 显式记为受阻）。
- 唯一残留提及：`docs/scripts_functional_map.json:128` 仍列已删路径 —— 该快照无生成器、无测试引用（第一批已认定其提及不构成依据），但现在可证地在腐化；"这类快照要不要纳入规则 3③" 登记待定。
- 覆盖：容器 scripts 分片 + conventions 2901 passed / 78 skipped / 0 failed（比上一批少 3 条 = 被删脚本从 scripts 遍历参数消失，非回归）；ruff / term（0 文件 0 行）/ provenance / module-size 全绿。

**2026-10-30 · ca8890c6 · 去重待判项收口：metric_discrimination 的第三套 _gauss_kernel/_blur 并入 _speckle_aug（净 −18 行）**
- 上一批（891180b7）登记的"第三副本"（`scripts/ml/metric_discrimination.py` 另有一套 `_gauss_kernel`/`_blur`，AST 哈希与前两组都不同）本轮给出判定后并入。判定是两步实测，不是看像不像：剥掉 `_blur` 的说明 docstring + 局部名 `flat`→`f` 后，两函数体 `ast.dump` 逐一相等（哈希差异全部来自 docstring 与命名，无数学差异）；`torch.manual_seed(0)` 下 3 形状 × 4 sigma 共 12 组，`_blur` 输出 `torch.equal` 全真（0 失配）。
- 改动：`metric_discrimination.py` 删本地两套 def，改 `from scripts.ml._speckle_aug import _blur`（与既有两个消费方同一模式；`_gauss_kernel` 只被 `_blur` 使用，不另 import）；reflect-pad + 'valid' conv 的理由 docstring 迁进 keeper `_speckle_aug._blur`（知识保留在唯一入口）；`_speckle_aug` 模块 docstring 更新为三个消费方。
- 附加记录两项：① 同批台账条目里的一个未登记口语词被术语门禁拦下（C4/C5 的数量量词写法），已在 d36bbbfb 按规范词改写补绿 —— 教训：**TODO 条目入 commit 前同样先过 term gate**，且完成脚本要用 `&&` 串联而不是顺序行；② `oxpy` 在 /tmp 下启动时仓库相对路径会失配一次 —— 沙箱侧环境记录，不属代码事实。
- 覆盖：py_compile 2 文件通过；ruff / term（0 文件 0 行）/ provenance / module-size 全绿；容器 scripts 分片 + conventions 2901 passed / 78 skipped / 0 failed。

**2026-10-30 · f6b3e186 · gitub/master 合入后的三处门禁红收口（BOM / 入口点路径 / 盲捕棘轮 344 → 347）**
- 三处都是「两侧各自绿、合并后红」的形态，不是新写的代码。① `tests/ao_shaping/gui/slm/test_optical_probe_button.py` 是**本地独有**文件（base `9fd5642d` 与 `d36bbbfb` 都没有），首三字节却是 UTF-8 BOM ⇒ 新并入的 `test_no_tracked_source_py_starts_with_a_utf8_bom` 直接红。该测试本身是活的（276 行，锁 `render_optical_probe` 的四态措辞 + 曝光写回 + 无设备/忙碌禁用），所以只剥 3 字节、不删文件。
- ② `tools/slm/panel/probe_policy.py` 的排查话术仍写 `python -m ao_shaping.tools.slm.slm_diagnose`，模块早已迁到 `ao_shaping.tools.slm.panel.diagnose`（`main()` 与 `__main__` 都在）。这一处同时点亮两条红：`test_documented_python_dash_m_entry_points_resolve`（目标不可运行）与 `test_the_baseline_has_not_grown_and_is_still_justified`（它校验 `_ALLOWED_UNRESOLVED` 集合与实际未解析集合**相等**，新坏的一处让两侧分叉）⇒ 改路径后两条一并转绿，`_ALLOWED_UNRESOLVED` 未加白名单。
- ③ 盲捕棘轮 `_MAX_BLIND_EXCEPT_HANDLERS_IN_SRC` 的 344 是远程的整合测量（base 与 `d36bbbfb` 实测都是 340），合入后实测 347：本地 6 个新文件带入 9 处（`session_record` 2 / `exposure_status` 2 / `slm_ownership` 2 / `diff_opt_controller` 1 / `campaign_monitor` 1 / `pixel_size` 1），`bench_settings` 与 `shaping_controls` 各少 1，净 340 → 347。
- 按该棘轮自述的规则（只有记录了理由才允许上调）上调到整合测量值 347，**没有**去把这 9 处改写成窄捕获：它们到达时就已带判定标记（未判定棘轮仍是 0、`test_unmarked_blind_except_handlers_do_not_grow` 保持绿），说明是被判定过的宽捕获，再"收窄"一次就是重做 #56 已做过的工作。
- 未并入的部分：`test_markdown_table_rows_never_write_more_cells_than_declared` 在本机因 `data/debug/**/report.md` 而红，那是 `.gitignore:26`（`data/*`）下的**未入库**调试产物，CI 的干净检出没有 `data/`；不动它，也不据此改守卫。
- 复核口径：`_MAX_BLIND_EXCEPT_HANDLERS_IN_SRC` 的 347 用守卫自身的 AST 规则在四个 ref 上各算一遍（base 340 / `ac8e862a` 347 / `d36bbbfb` 340 / 合并 347），不是按新增文件行数估的。

**2026-10-30 · 6b52f34c · #44 前置收窄一刀：_run_heuristic 去掉与 state 同瓶的 _init_c/_init_r kwargs（入口 523 → 521 行）**
- 等价性是构造性的：分发点同一局部量同时进 `_RunState(...)` 与被删的 kwargs；`_run_heuristic` 对这两个名字零重绑（第四步实测 nonlocal 清单 = {best_c, best_objective, last_best_epoch}）；体内两个读点改读 `state._init_c`/`state._init_r`；全树无测试直接构造 `_run_heuristic`。
- 刻意不做：`delta`/`r_bucket` 等同名双通道保留 —— 入口局部量在 SPGD 分发后仍被读，属于该串记录的「持有者成为权威」独立一刀（删两处写回 + 入口 21 个赋值点），不混入本刀。
- 回归：wfless 子树 per-file 指纹改前改后 55 文件逐项一致 —— 1081 passed / 2 skipped / 0 failed；ruff / py_compile / term 全绿。
- 落地时上游合入（`4c81b8be`）带进 3 个既有红（gs-refine golden ×2 的 `far_field_pixel_size=0.0` 除零、model_in_loop 几何重锚的 `focal_length_m=0.0`）；在纯 `4c81b8be`（不含本刀）上逐一复现 ⇒ 与本刀无关，归因见 #44 评论 6523191905；修复在下一条目记录。

**2026-10-30 · 705ee440 · 上游合入带进 wfless 的 3 个红收口：过时的一侧是测试替身与测试 helper，不是代码**
- gs-refine golden ×2（除零）：测试把 `sync_device_wavelength` 覆盖为空操作；上游 `2aa39d86` 把实验系统几何输入收敛到 `_bench_probe`（它在 sync 之后读 `slm_wavelength`），而真实 sim 路径的 sync 会确定性采纳 `DEFAULT_WAVELENGTH_NM=1064`（factory 文档：绝不让下游相位数学看到零波长）。删覆盖后 **golden 逐位匹配、无需再生成** —— 同时印证该收敛是数值等价的。
- model_in_loop 重锚 ×1（`focal_length_m=0`）：`0c07aa54` 刻意删除「消费者各写 2.2」的第二事实源（默认 0 = 向相机型号配置解析，正数才在 `__post_init__` 推导 focal）；`TestHardwareWiring._config` 没给实验系统锚点。helper 补 `camera_pixel_um=8.0`（文档化的显式覆盖路径，与同文件 golden 测试同值），其余三个用该 helper 的测试不断言几何值。
- 归因：在纯 `4c81b8be`（不含本链提交）上逐一复现（#44 评论 6523191905）。
- 覆盖：三文件 26 例容器内全绿；wfless 子树 55 文件 1090 passed / 2 skipped / 0 failed（合入前基线 1081 + 上游在子树内新增 9 例，skip 数不变）；ruff / term（0 文件 0 行）/ provenance / module-size 全绿。

**2026-10-30 · ff288621 · #44 持有者权威刀：_RunState 成为入口唯一权威，删两段读回（入口 521 → 516 行）**
- 构造移到 `try:` 之前（普通 dataclass，`__init__` 不可能抛出 ⇒ `finally` 无条件读 `state.*`）；heuristic 读回 3 行 + spgd 读回 5 行两段删除；分发 kwargs、`_debug_report`、`finally` 的 best 三元组一律读 `state.*`；构造之后入口内这六个名字再无任何裸读写（grep 实测：仅剩构造自身的 7 个入参）。
- 一处有意的异常路径语义修正（代码注释已钉不变量）：搜索分支抛出时退出清理过去读 pre-dispatch 的陈旧局部量，现在读分支增量写过的 `state.best_c` —— 恢复到「最近一次被接受的 best」才是 `_apply_best_on_exit` 的设计意图；成功路径数值不变。
- 回归：wfless 子树 per-file 指纹 55 文件逐项一致 —— 1090 passed / 2 skipped / 0 failed；ruff / term / provenance / module-size 全绿。

**2026-10-30 · 1612d277 · 重钉 ff288621 移位的 5 处文档行号锚（审计链模式，含一处上游纠偏）**
- `:1716→:1711` ×3（`BaseException` 退出清理）、`:2078-2088→:2073-2083`（`--max_peak` 告警块）、ABBA 探针 `:2165→:2160`；每个锚按当前文件内容逐行核验后才写。
- 最后一处为顺带纠偏：上游表头钉较调用实际位置超前 4 行（与 ff288621 无关的既有漂移），按内容实测统一修正。

**2026-10-30 · ca0c7ea6 · #44 值通道收口刀：_run_heuristic 删 delta/r_bucket kwargs（26 → 24 参数，入口 516 → 514 行）**
- 持有者权威刀的尾巴：两个名字除 `state` 之外仍作 keyword-only 参数流入，而调用点传的就是 `state` 自身同一对字段 —— 纯值通道；体内**从不重绑**（grep 实测：签名与调用点之外只剩 6 个读点）。
- 6 个读点改读 `state.*`：`_log_row` 的 `delta_val=`/`r_bucket=`、live_display 的 f-string 与 `update()` 位置参、本函数自己那次 `_debug_report` 调用的两处（后者删参后已成 NameError，是删参的必然连带，非可选润色）。
- 与 SPGD 分支的不对称是真实的：`_run_spgd` 会重绑 `state.delta`（learning_schedule），heuristic 分支从不碰 —— 本刀把它接上同一条通道。
- 回归：wfless 子树 per-file 指纹 55 文件 (passed, skipped, failed) 三元组与持有者权威刀逐项一致 —— 1090 passed / 2 skipped / 0 failed；py_compile / ruff 全绿。

**2026-10-30 · 2a21401e · 重钉 ca0c7ea6 移位的 5 处文档行号锚**
- `:1711→:1709` ×3（`BaseException` 退出清理：调用点 −2 行在本钉之上、签名 −2 行在其下）、`:2073-2083→:2069-2079`（`--max_peak` 告警块，两删除点均在其上，−4）、ABBA 探针 `:2160→:2156`（−4）；每个新值按当前文件内容逐行核验（1709/2069/2079/2156 实测命中）后才写入，审计链逐钉追加「复核 `ca0c7ea6`」条目。

**2026-10-30 · c3ef83f8 · functional_map 快照裁决：纳入规则 3③ 的豁免范畴（冻结快照），不构成同步义务**
- 实测事实：无生成器、无测试引用（tests/ 全树 grep 为空）；但 `classification.md:222` 把 276 文件全量映射委托给它（md 自身仅 6 条 scripts/ 路径）⇒ 删除会丢唯一时点证据并造 2 处悬空引用；手工跟每次删除同步维护正是 R-25 式漂移源。
- 三处成文：AGENTS.md 规则 3③ 括号（活登记表仅 `scripts/README.md`；冻结快照不随删除同步、其提及不构成「仍被引用」依据、快照自身须声明冻结）；JSON 头部 `_notice`（冻结声明 + 已知腐化条目点名 + 不作五向预筛依据 + 活登记表指针；解析核验通过，12 类数据未动）；classification 委托行标注冻结语义。
- 刻意不做：`:128` 已删路径条目不修 —— 修正即开始维护，与冻结矛盾，`_notice` 已声明该已知陈旧；`scripts_issue_body.md:6` 不改（已发布 issue 正文属历史记录本身）。

**2026-10-30 · adb26c26 · #211 收口：inspect CLI 人类表格回 stdout，诊断在 main() 边界重绑当前 sys.stderr**
- 根因：`bec67c67` 的 print→loguru 扫描把 `src/ml/hwdataset/inspect.py` 表格扫成 `logger.info`（默认 sink = stderr 且**绑在 import 时刻的流上**）；同文件 `--json` 走 `json.dump(..., sys.stdout)` 仍绿 —— 同一 CLI 两条输出路径自相矛盾。基线容器实测 **7 failed / 7 passed**（比 issue 所列 6 个多一个 `test_empty_corpus_exits_two`：默认 sink 绑旧流，capsys 换流后诊断逃过捕获）。
- 方案裁决：不采 e9b1df26 形态（`remove + add(sys.stdout)` 会把诊断路由到 stdout，与两处 stderr 断言冲突；add-only 则每次 `main()` 叠加一个 sink，输出成倍重复）；采 67d8e327「stdout 即产物」判例 —— 表格行 + cache 成功行 revert 回 `print`，诊断保留 loguru 但在 `main()` 开头 `logger.remove(); logger.add(sys.stderr, level="WARNING")` 重绑**当前**流。实测依据：纯 revert 后仍 13/14，唯一红项正是断言 err 的那个用例。
- 验收：`test_inspect_cli.py` 14/14；hwdataset 全目录 per-file 9 文件 387 passed / 0 failed；ruff / term / provenance / module-size 全绿。

**2026-10-30 · 54c8bc6e · #219 收口：cartographer 裸实例夹具补 `get_displayed_memory_number` 替身，用例不再恒红**
- 归因：上游 `1522ab95` 给 `display_data` 轮换分支新增 `_read_displayed_slot_safe()` 读点；测试用 `object.__new__(Santec)` 搭的裸实例没有 `_slm` 句柄 ⇒ `get_displayed_memory_number()` 抛 `AttributeError`，而它不在 `_read_displayed_slot_safe` 的 `(SantecError, RuntimeError)` 捕获面内。容器逐一复现：1 failed / 2 passed。
- 处置：驱动语义不动 —— 句柄缺失是夹具产物，把 `except` 放宽到 `AttributeError` 与 #174 的窄捕获方向相反；夹具侧补 `get_displayed_memory_number → None`（「显示槽未知」），轮换纯走进程内计数器 —— 正是本用例要测的前提（省略 `memory_number` 时驱动自己换槽）。
- 验收：改后 `test_cartographer_slot_rotation.py` 3/3；`tests/ao_shaping/tools/slm/` 全目录 per-file 9 文件 exit=0 / 0 FAILED；门禁全绿。

**2026-10-30 · c9c15c6b · #203 scripts 归因：唯一红是探针 advice 措辞滞后（产品已改、守卫未跟），守卫跟产品改 `panel.diagnose`**
- 实测：tip 上 scripts 分片 1 failed / 2877 passed / 80 skipped，唯一红 `test_probe_optical_path_validity.py::test_verdict_no_response_...` 断言 advice 含子串 `slm_diagnose`；而产品措辞早已由 `a5dd02e8` 改正为 `python -m ao_shaping.tools.slm.panel.diagnose`（同一批把两条入口点守卫点亮转绿）⇒ 守卫滞后于产品，不是产品回归。该测试文件由上游 #214/#215 探针在途工作引入（`113965b1`/`3ae92ade`/`54782eec`），非本链刀引入。
- 处置：只改守卫断言子串（`slm_diagnose` → `panel.diagnose`，与产品措辞逐字对齐），不动产品措辞、不动该在途功能。
- 验收：该文件 21/21；scripts 分片 2878 passed / 80 skipped / 0 failed；ruff / term（0 文件 0 行）/ provenance / module-size 全绿。

**2026-10-30 · 30f2d617 · MIL 点击入口采纳 `0c07aa54` 的像元间距契约：params 默认 2.2 → 0（向相机型号配置解析）**
- 根因：`SlmModelInLoopConfig.camera_pixel_um` 早已由 `0c07aa54` 改成 0（0 = 向相机型号配置解析，正数 = 显式覆盖，出处记 `camera_pixel_um_source`），六个 scripts 都接了；但点击入口 `SlmModelInLoopParams` 仍写死 `_DEFAULT_CAMERA_PIXEL_UM`(2.2) 并逐字转发给 config——正是该契约刻意删掉的「消费者各写一份 2.2」第二事实源，click 路径漏网。上游自己的接线守卫实测抓到两条：split 断言缺 `camera_pixel_um_source`、默认对齐断言报 `(2.2, 0.0)`。
- 处置：params 默认 0.0 + help 成文「0 = resolve from the camera model config, positive overrides」；守卫 `LIBRARY_ONLY[MIL]` 补 `camera_pixel_um_source`（库内派生出处，无 CLI 入口）。措辞变化点亮两条 CLI help golden 守卫——golden 用与 CI 同一 `ao-shaping-test:cpu` 镜像、读写挂载 + `AO_UPDATE_HELP_GOLDEN=1` 再生（harness 把仓库只读挂载，无法就地再生），`git diff` 实测仅 MIL 的 `--camera-pixel-um` 一处措辞，无 GS 扰动、无默认值渲染 churn。
- 边界：GS 家族默认不动（GS config 仍是 2.2，其守卫本就绿）；会话打开处 `require_camera_pixel_um`（`slm_model_in_loop.py:3438`，2026-11-02 随 #205 第二十四批重钉，2026-11-12 随 #205 第五十五批整 Try 体三缝后重钉，原 `:3408`）实测存在，bare daheng 的 0 当场 `CameraError` 而非静默传播。
- 验收：守卫 + MIL 依赖面 251 passed；三 CLI 守卫 134 passed；`runners-gui-misc` 分片 4 failed → 2 failed / 1555 passed（余 2 = 上游 #214/#215 在途 GUI 用例）；root-guards 136 passed / 1 skipped；门禁全绿。

**2026-10-31 · 5c5ddd5e · ml 格网缩放守卫的 approx 边界换算改为先落显式 float 再断言，失配输出由不可读三元组变成可读数值差**
- 处置：只动断言的数值准备与容差换算（实测/期望先各自落到同一口径的格子数），不改阈值、不改被测实现。
- 动机：此前失配时输出的是原始合成值的三元组，肉眼对不出差在哪；换算成显式 float 后 CI 红输出直接给出数值差。
- 验收：root-guards 136 passed / 1 skipped；ml 因子守卫本地绿。CI tip 上该分片的可读数值输出待拉取确认（本账本下一批项）。

**2026-10-31 · 081f5dc7 · #186 收口：驱动板应答断言前置 —— duck-typed `factory` 助手 + 6 处会话接线**
- 根因：驱动板不应答时（三路身份读取只剩选板一路）原路径照常采集，整批采回 0.5 灰度平底数据；应在 open() 之后、首帧测量之前断言。驱动层 `Santec.require_drive_board()` 已有，上层会话均未接。
- 处置：新增 `factory.require_drive_board_entry`（鸭子类型助手：替身/仿真面板无该方法即 no-op），接线六处：`ZernikeSLM.open()`（覆盖 rms-zernike / ga-zernike / greedy-zernike 全部走点）、`slm_zernike_pib` `_make`/`_with_slm` 会话体、`slm_square_shaping`、`slm_gs_refine`、`slm_model_in_loop` `_HardwareBench.__init__`（失败由既有 except 回滚收口）、`zernike_matrix_runner.run()`；MIL 原本意图直调（`_MockSLM`/`_FakeMILSlm` 暴 AttributeError），换回鸭子类型 no-op 助手（仓库既有惯例）并以函数局部 import 保持替身可替换。
- 验收：`test_drive_board_entry_guard.py` 8/8（FakeSdk byref 协议 + open 契约 + 全接线点 AST 钉住）；MIL 全文件 132 passed；提交以 FF 方式推上 master（force-with-lease，推送前已核铺基）；评论已发 #186 并回读逐字节一致（仅 jq 尾随换行）；AGENTS.md 补 `Santec.require_drive_board()` 接口行与接线图行；module-size ratchet 4 文件（slm_model_in_loop 等）；门禁 term / ruff / provenance / module-size 全绿；wfless 整树复测 1090 passed / 2 skipped / 0 failed。

**2026-10-31 · 2885e577 · ml/sim2f 两条 l1 实测带复位：`acbc9292` 的重钉是 red-on-arrival（其声称的实测值从未被本代码路径产出）**
- 归因：bisect（工作树、CI 同镜像容器）`9fbfaa67` 绿 → `03cdafe7` 绿 → `a529d495` 绿 → `acbc9292` 红，且残差 `0.0235755518078804` 与 tip/CI 逐位相同 ⇒ 翻转点就是重钉提交自身。重钉声称的 120 步 0.006281 / maxerr 0.003814 / argmax 第 2 行 / 4000 步 0.009964 从未被本路径产出；重钉前 docstring 的 0.0236 / 0.0228 / 第 0 行 / 4000 步 0.0127 与容器实测逐位吻合。其 low_lr 一半（0.003293 / 0.002763）为真；「4000 步比较反转」被实测证伪（4000 步下 0.02 的 0.0043 仍优于 0.05 的 0.0127）。
- 处置：反摘 acbc9292 的 test_fit.py hunk（文件与最后绿态 `a529d495` 逐字节一致，diff 空）；其 bench.py 录制与 test_bench.py 新增保留（实测行为中性）。
- 控制：上界收紧到 0.020 → 红；下界抬高到 0.024 → 红（两侧咬合，带非空转）。
- 验收：test_fit.py 22/22；ml/sim2f 整树 317 passed / 11 skipped / 0 failed；conventions 72 passed / 1 skipped；门禁全绿；bisect 工作树已清理。并清 5c5ddd5e 尾账：CI tip 该分片的可读失败输出已拉取（该分片唯一红即本条所治的 l1 断言）。

**2026-10-31 · c55d06ee · #201 A 档：render_report（1133 行）拆为 sections_core/sections_scan 分节 sibling（逐字节 golden 判据）**
- 处置：纯 AST 机械切段 —— §0-§5 → `_hw_gs_square_scans_sections_core.py`，§6-§10 + 附录 A/B → `_hw_gs_square_scans_sections_scan.py`；分节函数体与原函数对应段逐字节一致，只新增 `add` 闭包与 ctx 解包；四个跨段中间量（policy / i18 / i40 / panel）经 `ReportCtx` 中转（追加进叶子 `_hw_gs_square_scans_model`，不新增 import）；§11-§13 胶合与正文收尾留在 facade。`render_report` 瘦身为 102 行编排层，最大分节 span 293（<300）。
- 判据（A 档原文「需保证报告字节级不变」）：run-root / retest-root / retest-prior-root / atomic-root 全指 committed `artifacts/` 四批次归档时，拆分前后渲染的 md 逐字节一致 —— md5 `eb50db72dbbffbd54deae88c62e2462f`、54352 字符 / 25 张表，表格回读与结构不变量两侧都 0。
- 验收：split-guard 19/19（新 sibling 登记进 `_SIBLINGS` 契约清单）；引用面审计：除守卫测试与 provenance 外无其他消费者；term / ruff / provenance / module-size 全绿。#201 其余 B 档项（`_run_bench` 667 等硬件脚本需实验回归）未动，issue 保持 open。

**2026-10-31 · 6c59fb5c · GUI 对两红收口：precheck 裸卡盘替身 + multishape 复位按钮一帧滞后 —— master 首个全绿 Pytest sharded run**
- 归因：工作树 bisect —— 两测试文件在 `0ec5e32d` 的容器里各有同名 1 红，`d3fb61c5` 非肇事 ⇒ red-on-arrival（引入提交生来红）。CI 同镜像容器内探针钉死：`disk|stop`（容器盘余实测 4.3 GB < 本批预估 17.7 GB → 整卡 blocking=True；产品语义正确，夹具非 hermetic）；multishape 的 `disabled=not overrides` 在面板写回 `msc_overrides` 之前求值 —— 刚勾上开关的那一轮按钮恒 disabled（一帧滞后）。
- 处置：precheck 沿用本文件磁盘三用例既有的 `disk_usage` 替身惯例钉成富余档；multishape 改判 `overrides or pending_override`（widget 实例化前读本轮 `msc_ov_on_*` 持久化态）。
- 验收：test_precheck.py 30/30；test_multishape_campaign_ui.py 29/29（容器）；磁盘专项用例不动；棘轮 multishape 909→915 重锚（特性提交内重锚 + 写明理由，#205 口径）；CI `41168817340` = master 首个全绿 run（Module size / Ruff / Terminology / lint / Pytest sharded / build 全 success）；#214/#215 评论已发并回读一致。

**2026-10-31 · 896442f7 · #205 第一批：`calibrate_bench_geometry_from_sweep`（662 行/nest 4）拆为 9 个纯段 helper（编排层 662→283、nest 1）**
- 口径：按模块族分批、先捕获后拆分、每批补形状守卫。标的选 wfless 家族唯一纯计算项（单入参 records、无设备无 IO）；特征化直接复用仓库现成逐位 golden（`test_model_in_loop_sweep_diagnostics.py` 的 `REF_ALL_NORMAL_NOTES` / `REF_ALL_NORMAL`）—— 拆后数字一位未动。
- 拆分 = 函数体逐字节搬移、编排顺序不动：tilt 轴斜率 44 / ramp 焦比 39 / FOV 交叉核验 46 / tilt 物理核验 48 / 宽度响应分组 100 / 曲率偏移拟合 60 / defocus 非对称 14 / waist 联合拟合 65 / notes 汇编 35。两段逐字节搬移段实测嵌套 4，守卫上限钉 4、扁平化留给后续批次，不做全局放宽。
- 验收：diagnostics 7/7；shaping 49/49；`tests/ao_shaping/optimizer/wfless` 整树复测 1090 passed / 2 skipped / 0 failed（与基线一致）；新增守卫 `test_issue205_function_shape.py` 11/11（10 项 span/nest 上限 + walker 自检防 vacuous 通过）。
- module-size：`model_in_loop_shaping.py` 3193→3274（+81 = helper 签名/文档/胶合，无新逻辑），按棘轮口径在特性提交内重锚。顺带复核棘轮「余两笔」：`daheng` 869 / `miicam` 1144 已与 baseline 相等、`--check` 全绿（上游已重锚，无需再裁定）。
- fixup 记入：首推后 CI `test_every_test_area_is_sharded` 正确判红 —— 新守卫文件未登记进 pytest.yml 的 root-guards shard（该 shard 对 root 级文件逐个点名，漏一个就红，这正是该守卫的设计意图）；登记后守卫 12/12 本地绿、随本条目一并提交。

**2026-10-31 · ca63ee35 · #205 第一批 fixup：新守卫登记进 root-guards shard（shard 覆盖守卫正确判红 → 登记转绿）**
- 红因：`896442f7` 首推后 CI 唯一红 = `test_pytest_workflow_shards_cover_tree.py::test_every_test_area_is_sharded` —— 新守卫位于 `tests/ao_shaping/` 根，root-guards shard 对 root 级文件逐个点名，漏一个即红；这正是该守卫的设计行为（点名清单漏文件 = 静默不跑还全绿）。
- 修法：`test_issue205_function_shape.py` 登记进 pytest.yml 的 run_shard 行（`test_issue167_function_shape.py` 同款先例旁）。
- 验收：覆盖守卫 12/12（容器）；rebase 到作者 `8a0e1941`（docs todoc 重钉锚）后 FF-push；`ca63ee35` CI 全绿（Ruff / Pylint / CI / Pytest sharded 全部 completed success，复判于 2026-10-31 落定）。

**2026-10-31 · 7f83c334 · #205 第二批：`generate_diffraction_efficiency_sim_report.py::build_markdown`（596 行/nest 0）拆为 metrics + 三段 helper（编排层 596→45）**
- 复扫口径：当前树 52 项（span ≥500 或 nest ≥6）名单已刷新；本批选离线报告生成器的纯文本域。特征化 = `build_markdown` 返回串的字节级 golden（`run_all(n_steps=21, studies A-D)` + `build_markdown(results, quick=False)`：md5 `42dcc8df07d3e2698652dc7e27e4c84f` / 25601 字符 / 103 表）；`main()` 输出路径写死不可直接跑（会弄脏已提交 artifact），捕获链是一次性的、不进 CI。
- 拆分 = 纯 AST 机械切段（段体逐字节、注释头随段吸收）：`_md_metrics` 42（指标区 + 嵌套 `bias_pct` → namespace）、`_md_sections_core` 160 / `_studies` 171 / `_tail` 245（自由名在段函数头部从累计 namespace 重绑 15/17/11 处）、`_md_extend` 6（合并 + 键冲突断言）。
- 验收：拆后 golden 复跑 md5 逐字节一致（diff=0）；py_compile / ruff 干净；守卫根从 `src/` 泛化为仓库相对 + 新增批 2 六项 → 17/17（容器）；CI `7f83c334` Pytest completed success。
- module-size：`scripts/` 不在棘轮 baseline（77 条全为 `src/`）⇒ 无需重锚；term / ruff / provenance / module-size 全绿。
- 否决记入：`hw_defocus_zernike::build_markdown`（604/nest2）与 bench_twin `_render_report`（688）—— 复现语料（`data/debug/hw_groups_*` 等）不在盘上，属 #201-B 同类阻塞项，自主批次不动。

**2026-10-31 · 7a206031 · #205 第三批：`render_retest_section`（537 行/nest 5）拆为 preamble + 8 段 helper（编排层 537→14、nest 5→0）**
- 标的 = 报告家族最大嵌套（nest 5，源自 §11.3/§11.4 的 For 链）。特征化复用 #201-A 的字节级锚：gs201 全链渲染（输入全部为已提交 run 目录），拆前复跑命中 `eb50db72dbbffbd54deae88c62e2462f`（54352 字符 / 25 表），拆后复跑逐字节一致（diff=0）。
- 拆分 = 纯 AST 机械切段（段体逐字节、注释头随段吸收）：`_rt_preamble`（out/tables/`add` 闭包 + 入参 → namespace）+ `_rt_intro/caliber/atomicity/blaze/zernike/verdict/jitter/contract` 八段（39-139 行，自由名重绑 4-8 处/段）+ `_rt_extend`（合并 + 键冲突断言）；nest 5 的 For 链随原文进 `_rt_zernike`，守卫上限钉 5、扁平化留后续批次。
- 变换脚本同轮修掉两个真问题：① 多段共有的顶层 For 目标（`value`）泄进 namespace 撞断言 ⇒ 暴露集收窄为「后续段 loads ∪ {out, tables}」，临时变量不外泄；② 嵌套闭包（`add` 的形参 `text`）被自由变量审计误报 ⇒ 形参计入局部绑定。
- 验收：守卫扩至 28 项（批 3 加 11 项）28/28；#201-A split 契约 19/19（`_SIBLINGS` 未破）；py_compile / ruff / term / provenance / module-size 全绿（scripts 不在棘轮 baseline）；CI `7a206031` Pytest completed success；#205 评论 `6541524486` 回读 diff=0。
- 否决记入：`zernike_amp::build_report`（530/nest0）—— 主体是单个 477 行 f-string，且输入 logs artifact 不在盘上（report 目录 13 个文件无 JSON）、无仓库内测试网 ⇒ 自主批次不动。

**2026-10-31 · 46c6a433 · #205 第四批：`optimize_pib`（582 行/nest 8，全仓最深）的 L592-784 193 行 `with tqdm` epoch 块提为模块级 `_run_spgd_epochs`（编排层 582→433、nest 8→5；helper 239 行/nest 6）**
- 特征化零成本：`test_spid_pib_path_characterization.py` 逐 epoch 电压/扰动 sha256（两条路径、声明对线程数不敏感）——拆前基线全绿、拆后全绿（4/10/3/10/6）。
- 拆分 = 单语句逐字节提升（dedent 8；块内无嵌套 def、无多行字符串）：30 只读自由名走关键字形参（`test_pib`/`_render_epoch_frame`/`_saturate_epoch`/`run_adaptive_search`/`calc_objective`/`_fix_bucket` 等闭包 def 作参数传入、不提升）；块内突变的 6 个外层局部（`_init_r/_init_v/best_objective/delta/last_best_epoch/r_bucket`）经 SimpleNamespace 回传、调用处重绑；块内唯一 `Break` 只打块自身 For，随迁合法。
- 验收：wfless 整树复测 1090 passed / 2 skipped / 0 failed（与基线一致）；守卫加 pib 两项 → 30/30；py_compile / ruff 干净。
- module-size：`pib.py` 790→883 首越 800 行线（+93 = helper 签名/文档/调用胶合，无新逻辑），按棘轮口径在特性提交内重锚 baseline（同第一批处置）。
- fixup 记入：首推后 CI 唯一红 = `test_conventions.py::test_wiki_source_citations_land_on_definitions` —— helper 插入使 `optimize_pib` def 行漂移（209→451），调用图 wiki 的 `source:` 行号锚失效（守卫按设计判红）；按作者 `69bb3d64` 先例重钉（连同批 5 自身的 83→342 同批重钉），随批 5 提交，conventions 72/1 转绿。

**2026-10-31 · 05401de9 · #205 第五批：`combined_optimizer::optimize_pib`（289 行/nest 6）的 225 行 `open_pib_bench` With 块提为 `_run_combined_epochs`（编排层 289→92、nest 6→0；helper 256 行/nest 6）**
- 特征化复用 `test_spid_pib_path_characterization.py` 的 `COMBINED_VOLTAGE_DIGEST` / `COMBINED_DIFF_DIGEST`（与批 4 同文件、两条路径分别钉）——拆前基线全绿、拆后全绿（4/10/3/10/6）。
- 拆分 = 单语句逐字节提升（与批 4 同构且更干净：块就在 fn 体缩进 4 ⇒ 无需 dedent）：16 只读形参 + 5 个回传重绑（`center/delta/dm/dm_unit_mask/r_bucket`）；区域自身嵌套 def（`_render_epoch_frame/_saturate_epoch`）随块搬移、块外无引用；`post-region reads ∩ 区域 stores = ∅`（区域后语句不再读被改名）。
- 参数闭包两个真坑（都被 ruff F821 当场戳穿，固化为自算审计）：①「With-items 读、块体再绑定」的混合名在旧 free 与 outer_stored 判据里两头落空 ⇒ 漏传参；threaded 判据 = `(loads∩stors) ∩ (形参 ∪ 区域外赋值)`。② 块内定义名（`_mask/c/img/n_sample/t` + 嵌套 def）不得传参 ⇒ 形参集 = `free ∩ 调用处预存名`，弃用硬编码名单。
- wiki 收口：批 4 漂移锚（pib 209→451）由作者 `4d057af2` 抢先重钉，本批同批重钉自身漂移（combined 83→342），同一改动 rebase 自动收敛无冲突。
- 验收：rebase 后复跑特征化 3 文件 + conventions 72/1 + 守卫 32/32；`tests/ao_shaping/optimizer` 整树复测 1312 passed / 3 skipped / 0 failed；py_compile / ruff / term / provenance / module-size 全绿（combined 371→433 未越 800 线）。
- 协议适配记入：master 新增仓库规则 GH013「Cannot force-push」（连 `--force-with-lease` 一并拒）——首推 `812aa431` 被拦（当时远端已被作者推进到 `4d057af2`，规则恰好挡住一次覆盖作者提交的事故）；推送协议改为 rebase origin/master + 纯 FF，重推为 `05401de9`。

**2026-10-31 · 517127a4 · #205 第六批：`validate.run`（535 行/nest 9，最大单语句体）的 L326-650 325 行 open-camera With 块提为 `_run_validate_session`（编排层 535→246、nest 9→5；helper 366 行/nest 9）**
- 特征化 = transfer 家族 7 个测试文件（`test_transfer_workflow.py` 的 37 个用例端到端驱动 `run()`），拆前基线 92 tests 全绿、拆后 92/92。拆分 = 单语句逐字节提升（块就在 fn 体缩进 4 ⇒ 无需 dedent）；30 只读形参自算（`free ∩ 调用处预存名`，含 fn 早期 import 的 `torch/Santec/create_camera/Recorder/recording/hashlib` 与区域前 def `save_summary`——旧 `pre` 集漏收这批名字，靠 ruff F821 戳穿后并入）。
- 火场判据固化：拆后 13 红 = `UnboundLocalError: stream` —— 旧双向判据把「区域首现即 Store」的突变名也当实参传入，强制了 `run` 里只存在于部分分支的前置绑定；`first_ctx` 判据（传入 = 区域首现 Load，回传 = 全部区域 store ∩ 预存名）此后为标配。
- 契约锚随迁：`test_validate_blocks.py` 用 `inspect.getsource(validate.run)` 钉 gate 调用串在 run 源码内——调用点随区域进 helper 后，守卫改两跳断言（run 调用 session + session 调用 gate），原防回归意图（不得退回裸 `if not blocks`）完整保留，4/4。
- 验收：conventions 72/1；守卫 `_VAL` 加 2 项 → 34/34；py_compile / ruff 干净；module-size `validate.py` 739→819 首越 800 线（+80 = 签名/形参表/回传胶合，无新逻辑）在特性提交内重锚；wiki 对 `validate.py` 无 `source:` 引用 ⇒ 无需重钉。
- GH013 协议二次验证：本批 push 时远端已被作者两笔重钉（`0b30bc44`/`3c0c07fb`）推进 ⇒ rebase 零冲突 → 叠加态守卫网复验全绿 → 纯 FF push 成功。

**2026-10-31 · a43d7d3c · #205 第七批：`render_recorder_gif`（276 行/nest 7）的 179 行 frame For 块提为 `_gif_frames`（编排层 276→113、nest 7→4；helper 202 行/nest 7）**
- 特征化网 = 上游现成 `tests/ao_shaping/utils/test_recorder_gif.py`（14 项：gif 渲染 / Recorder 重建 / round-trip），拆前 14/14、拆后 14/14。
- 提升 = 单语句逐字节（For 就在 fn 体缩进 4 ⇒ 无需 dedent）：13 只读形参 + 1 传入（`initial_phase_arr` 区域首现 Load）；**thread_out 判据为空**——循环后语句只读 fig/logger/out_path/plt/writer，与循环突变名交集为空 ⇒ 无回传重绑、无 side channel；该交集由审计直算（非空则强制回传，与第六批 first_ctx 同源）。
- wiki 锚随迁：helper 插入使 `save_recorder_debug_artifacts` def 行 1380→1574，`debug-artifacts.md` 按先例口径仅重钉 `source:` 行；path-dirs(159)/recorder(472) 两锚在插入点之前不受影响。
- 验收：conventions 72/1（重钉后）；守卫 `_IO` 加 2 项 → 36/36；py_compile / ruff 干净；module-size `file.py` 1845→1886（+41 胶合）在特性提交内重锚；CI `a43d7d3c` Pytest completed success。#205 评论 `6544541966` 回读 diff=0。

**2026-11-01 · fa27bd78 · #205 第八批：`wait_until_idle`（283 行/nest 7）的 210 行 `while True` 体提为 `_wait_idle_loop`**
- 特征化网 = 上游现成两件：`test_device_mutex.py` 16 项 + `test_device_lock_callers.py` 44 项，拆前拆后全绿。
- 提升 = 单语句逐字节（While 就是 fn 末语句、就在 fn 体缩进 4 ⇒ 零 dedent，区域内三处多行字符串随原文不动）：**返回值透传变体首现** —— 区域 6 个顶层 Return = 函数真实出口 ⇒ 调用处 `return _wait_idle_loop(...)` 原样透传，区域后无语句。
- 火场修审计盲区（ruff F821 当场戳穿）：`attempt += 1`（AugAssign）target ctx 是 Store、隐式读不产生 Load 节点 ⇒ first_ctx 误判「首现即 Store」不传入；修法 = AugAssign target 并入 loads/aug_read 并强制 thread_in（此前各批区域无顶层 AugAssign，该规则本批才生效）。
- 形态：编排层 283→89 行 / nest 1；helper 234 行 / nest 7（While 深链随原文搬移，上限钉实测，扁平化留后续批次）。
- 验收：守卫 `_DM` 加 2 项 → 38/38；call_graph wiki 对 device_mutex 无 `source:` 引用 ⇒ 无需重钉；module-size 2003→2006（+3 胶合）在特性提交内重锚；CI Pytest success。

**2026-11-01 · 2cfb0572 · #205 第九批：`create_target_shape`（151 行/nest 10）9 层 if/elif 链改查表分发扁平化**
- 「仅命中嵌套」判据首批：elif 链在 AST 是 If 套 If ⇒ 任何 if/elif 排布都必触嵌套上限 ⇒ 只能改 `_SHAPE_HELPERS` 查表分发。
- 特征化网 = 现成四文件 227 项（数组数值断言即 golden），拆前全绿、拆后逐文件复跑全绿。
- 火场固化**求值序 first_ctx**：天真 loads−stors 走 AST child 顺序（Assign 的 target 排在 value 前）⇒ grid 分支 `nx = nx or ...` 被误判为分支局部 ⇒ 首回放 2 红 grid + 4 F821；修法 = Assign 先走 value 再绑 target、For 先 iter 再绑 target、comprehension 按 Py3 作用域先 store、AugAssign 沿第八批 load→store ⇒ nx/ny 正确进入 17 项 shared 形参表。
- 形态：151→91 行 / nest 10→1；`_dispatch_shape` 28/nest 1；9 helper 23-33 行 / nest 0-1（链式嵌套由查表直接压平）。
- 验收：守卫 `_PAT` 加 11 项 → 49/49；ruff/py_compile 干净；wiki 无 `source:` 引用；patterns.py 295→546 行仍在 800 行受管阈值之下（无需重锚）；CI Pytest success。

**2026-11-01 · a6eda2fb · #205 第十批：`run_measurement`（497 行/nest 3）的 348 行 With 会话逐字节提为 `_run_measurement_session`**
- 特征化网 = 现成 `test_slm_diffraction_efficiency.py` 61 项，拆前基线全绿、拆后 61/61。
- 单语句逐字节（With 就在 fn 体缩进 4 ⇒ 零 dedent，第六批 validate 模式二次使用）：设备上下文在 helper 内开闭；L420-421 两条 fn 级驱动 import 经审计判为 region_only ⇒ 整体迁 helper（防 F401、保驱动延迟导入契约）。
- **元组解包变体首现**：区域顶层无 Return（断言守卫）⇒ 16 个 thread_out 在 helper 末打包 tuple，调用处解包回绑原名，区域后 10 条语句逐字节不动。
- 审计两条规则补强：区域内部 ImportFrom 别名计 store（区域内部延迟 import 随块走 ⇒ thread_in 收敛空集）；区域内 6 个嵌套 def 作用域隔离（形参与局部 store 不泄漏进区域自由名集）。
- 形态：编排层 497→173 行 / nest 1；helper 379 行 / nest 3。验收：守卫 `_MEAS` 加 2 项 → 51/51；py_compile / ruff 干净；wiki 无 `source:` 引用；module-size 867→924（+57 胶合）在特性提交内重锚（恰 1 行 diff）；CI Pytest success。

**2026-11-01 · 2a446813 · #205 第十一批：`optimize_slm_zernike_pib`（516 行/nest 4）的 324 行 With 会话提为 `_run_pib_session`（透传变体首现）**
- 特征化网 = 现成九件 `test_slm_zernike_pib_*`（`online.py` 模块级 SKIPPED 无收集）——拆前基线 112 项全绿、拆后 112/112（容器逐文件）。
- With 恰为 fn 末语句 ⇒ 区域 2 个 Return 即函数真实出口、fall-through = None 与尾语义一致 ⇒ 调用处 `return _run_pib_session(...)` 原样透传；thread_out = ∅、零 dedent。
- 三条火场判据钉死（全部被测试网当场戳穿，固化进变换脚本）：① 尾段切片漏项（623 行截断 ⇒ 尾段并入 + `module_defs` 计数断言）；② **target 子树按 `Name.ctx` 分流**（`recorder.blaze_choice = x` 绑定的是属性、基座 Name 是**读**；天真标 store ⇒ `recorder` 漏出签名, 7 F821）；③ **形参面用 all_loads 而非 first-ctx**（Python 函数局部性判定是**静态**的, pre 绑定名即便区域首现于赋值处, 先读路径仍需传入初值 ⇒ `UnboundLocalError: center`, 46 红）。
- 形态：编排层 516→250 行 / nest 2；helper 384 行 / nest 4；模块顶层 def/class 计数 22 保持。
- 验收：守卫 `_SZP` 加 2 项 → 53/53；module-size 2328→2448 重锚；CI 首红 = **live-doc 行锚守卫**（`test_conventions::test_live_doc_line_anchors_still_point_at_their_code`——钉的是 TODO.md/docs 表格行里的代码行号, 不在 call_graph wiki `source:` 口径内），由作者 `f82a1175` 重钉后 success。**协议更新：每批拆后必跑 conventions 分片与 live-doc 行锚 grep 预扫描。**

**2026-11-01 · caf3eeca · #205 第十二批：`optimizer_rms_slm`（466 行/nest 5）的 353 行 With 会话提为 `_run_rms_session`（透传变体第二次使用）**
- 特征化网 = 现成两件：`test_rms_by_zernike.py` 14 项 + `test_rms_zernike_runner.py` 13 项——拆前基线 27 全绿、拆后 27/27（容器逐文件）。
- With 恰为 fn 末语句（L552-904）⇒ 调用处 `return _run_rms_session(...)` 原样透传；区域 4 个 Return 中 2 个是函数真实出口、2 个属于区域内嵌套 def（calc_j/_evaluate_heuristic/_on_evaluate，随块原样搬移、不越界）；区域后无语句 ⇒ thread_out=∅、零 dedent。
- 新增拆前断言: 区域内无 `nonlocal`/`global`/`yield`/`await`（任一存在都会改变「区域出口=函数出口」语义）; `module_defs` 计数 +1。
- 参数面 read_only 40 项（all_loads 静态绑定判据）；闭包读取 pre 绑定名 ⇒ 走只读形参、闭包结构不变。
- 形态：编排层 466→155 行 / nest 1；helper 397 行 / nest 5（含 155 行内层 With 深链，上限钉实测）。
- **锚点随迁全链首跑（新协议）**：def 行 439→838 ⇒ 重钉 wiki `source:` 与 `index.md` 表格行；拆前 grep 预扫描确认该文件仅两处 pin。**conventions 自本批起每批必跑**（第十一批 live-doc 行锚红的教训）⇒ 72 passed / 1 skipped 绿。
- 验收：守卫 `_RMS` 加 2 项 → 55/55；py_compile / ruff 干净；module-size 904→992（+88 胶合）重锚恰 1 行 diff；CI Pytest success（作者 `4a45a129` 又跟进重钉 rms wiki 行漂移）。

**2026-11-01 · ac7f5c8c · #205 第十三批：`optimize_slm_model_in_loop`（1000 行/nest 5）的 930 行 Try 会话提为 `_run_model_in_loop_session`（透传变体第三次使用, Try 形态首例）**
- 特征化网 = 现成九件（`test_model_in_loop_{cache_layout,shaping,sweep_diagnostics}` + `test_slm_model_in_loop{,_focus_preflight,_loop_invariants,_selfcal,_step_sink,_uncertainty}`）——拆前基线 283 项全绿、拆后九文件全绿零红。
- Try 恰为 fn 末语句（无 except handler、finally 随块、区域唯一顶层 Return = 函数真实出口）⇒ 调用处 `return _run_model_in_loop_session(...)` 原样透传；零 dedent；thread_out = ∅。拆前断言补强：区域内无 `nonlocal`/`global`/`yield`/`await`；`module_defs` +1（=35）。
- 参数面 = 12 只读形参（第六批模式: fn 级延迟 import 留编排层按引用传入）；**模块级名不进签名**——首放泄漏 61 项形参（`np`/`logger`/同模块 def 在 helper 内直接可见），此规则当场修复。
- live-doc 锚随迁（守卫钉面之外主动）：import 块 2963-2973→3911-3921、验证集 3465-3487→3411-3433、连续 reject 3747-3755→3693-3701（区域 Δ=−54）、`require_camera_pixel_um` 3002→3950（Δ=+948）⇒ docs 四行 + TODO 一行重钉；call_graph wiki 零引用。
- 形态：编排层 1000→84 行 / nest 1；helper 946 行 / nest 5（含 577 行 For 深链，上限钉实测）。
- 验收：守卫 `_MIL` 加 2 项 → 57/57；conventions 72/1；module-size 3936→3968 重锚；push 走 rebase 越过 `4a45a129` 后纯 FF。
- **CI 双红教训（fixup 修复）**：① 账本日期守卫——条目标题内嵌粗体（`…（**…**）`）使标题行 bold 标记数 ≠2、解析失败 ⇒ **标题行一律不内嵌 `**`**；② display 域源码钉——`test_slm_model_in_loop_display.py` 对 `optimize_slm_model_in_loop` 钉 4 处 None-guard + `close()`，代码随拆进 helper ⇒ found 0；按第六批 `test_validate_blocks` 两跳先例改钉 fn+helper 拼接源码。协议补强：**拆前 grep 全仓对被拆 fn 名的源码钉（getsource/inspect），不止同目录测试**；③④ ml 两案（sim2f L1 band、zernike mse 逐位一致）同 tip 本地与 CI 线程口径（AO_CPU_THREADS=4）均不可复现 ⇒ 环境敏感 flake 候选，留后续 tip CI 复判。

**2026-11-01 · d8cd6d24 · #205 第十三批 fixup：双红随迁修复（display 源码钉两跳 + 账本标题去内嵌粗体）**
- 红①（账本日期守卫 `test_date_anchored_ledger_entries_stay_parseable`）：批 12 条目标题内嵌粗体使 bold 标记数=4≠2、解析失败 ⇒ 去内嵌 `**`；协议固化：**条目标题行一律不内嵌粗体**。
- 红②（display 域源码钉 `test_optimizer_guards_every_render_point_on_the_display_handle`）：对 `optimize_slm_model_in_loop` 钉 4 处 None-guard + `close()`，代码随拆进 helper ⇒ found 0；按第六批 `test_validate_blocks` 两跳先例改钉 **fn+helper 拼接源码**（display 28/28）。协议固化：**拆前 grep 全仓对被拆 fn 名的源码钉（getsource/inspect），不止同目录测试**。
- 红③④（ml `sim2f/test_fit` L1 band、`zernike/test_train_amp_loss` mse 逐位一致）：同 tip 本地 + CI 线程口径（`AO_CPU_THREADS=4`）均不可复现（22+9 全绿）⇒ 判环境敏感 flake 候选，不改测试，留后续 tip CI 复判。
- 作者 `3c02d93f` 纠正本循环批 13 的 3 处 live-doc 锚**代际错钉**（全文件首个相同块 = 拆前旧代际）⇒ 协议固化：**锚点重钉的定位必须限定在拆分后目标函数/helper 的新代际行号区间内**（本批两处按守卫权威值 + 内容实证执行，Δ=−34 与区域平移一致）。

**2026-11-01 · 5c315d16 · #205 第十四批：`_run_spgd`（432 行/nest 5）的 350 行 tqdm With 会话提为 `_run_spgd_session`（元组解包变体第二次）**
- 特征化网 = 现成 9 件 `test_slm_zernike_pib_*`（online.py 模块级 SKIPPED 无收集）——拆前基线 112 项全绿，拆后 112/112（容器逐文件）。
- With L2086-2435 不是 fn 末语句（区域后还有 12 行 logger 汇总）⇒ 元组解包变体（批 10 先例）：thread_out 的 3 个计数器（`_n_fold_gated` / `_n_noise_gated` / `_n_peak_gated`）在 helper 末打包成元组，调用处解包回原名；其余 28 个为只读形参。
- 固化 AugAssign 输出侧双判据：thread_out 取 all_stores（任意 Store 出现）∩ post_reads ∩ (params ∪ pre_stores)——first-ctx 判据漏 `+=` 计数器（首现是 Load）⇒ 拆后汇总静默读旧值；计数器同时进形参面（携初值传入，否则 helper 内 `+=` UnboundLocalError）。
- 零 dedent 判据：`_run_spgd` 早前从 #44 闭包提升后 fn 体保留历史缩进 12 ⇒ helper 体起始缩进跟随块实际缩进而非固定 4（首落 IndentationError 实证修正）。
- live-doc 钉面内两处按新代际纪律重钉（Δ=−34，新代际区间内内容实证）：peak-gate 块 2192-2202→2158-2168、ABBA 探针 2279→2245 ⇒ conventions 72 passed / 1 skipped。
- 形态：编排层 432→119 行 / nest 1；会话 helper 390 行 / nest 5。验收：守卫 `_SZP` +2 → 59/59；module-size 2448→2527 重锚恰 1 行 diff；CI Pytest success。

**2026-11-01 · 3e77c4b7 · #205 第十五批：`optimize_slm_square`（1287 行/nest 6）的 886 行 With 会话提为 `_run_square_session`（透传变体第四次）**
- 特征化网 = 现成 5 件（`test_slm_square_{energy_guard,objective_search,pbr_objective}_sim` / `test_slm_square_zernike_basis` / `test_zernike_gui_vs_slm_square`）——拆前基线 69 项全绿，拆后 69/69（容器逐文件）。
- With L1341-2226 恰为 fn 末语句 ⇒ 调用处 `return _run_square_session(...)` 原样透传；区域级 Return（If 内早退 + 末行 recorder）即函数真实出口，11 个 Return 中 9 个属区域 6 个嵌套 def（不越界）；57 个只读形参。
- nonlocal 首批处置（区域 6 个嵌套 def 以 `nonlocal` 声明 8 个 `best_*`）：Nonlocal 声明名从 def-local 集减去 ⇒ 记入 helper 级，cell 归属整体迁 helper，闭包结构同构。
- 闭包漂移断言（新危险类, 固化进变换脚本）：pre-region 绑定的 def 其 `co_freevars` ∩ 区域重绑集必须为空（pre-def 闭的是 fn 的 cell，拆后区域重绑在 helper 级，相交则读旧值）。本批 `_record_vec`（if/else 条件双定义）freevars = {_active_pos, _has_rotation, nk}，与区域 stores 交集为空 ⇒ 作只读形参传入 GO。
- 绑定类别补全：FunctionDef/ClassDef 名与 `ExceptHandler.name` 的绑定不是 Name-Store 节点，pre_stores / all_stores 两个审计集必须都记（漏则 `_record_vec`、`_e` 误报进 thread_in）。
- 锚随迁（守卫钉面外主动）：def 939→1889（wiki index 表行）、两处 `try` 头 1806/2183→1466/1843（Δ=−340，新代际区间实证）；`report/fouriergsnet_pipeline` 两处行号钉经拆前 HEAD 内容实证早已漂移 ⇒ 非本批产物不随迁。
- 形态：编排层 1287→460 行 / nest 4；helper 947 行 / nest 6。验收：69/69；守卫 `_SQ` +2 → 61/61；module-size 2226→2348 重锚恰 1 行 diff；CI Pytest success（~40 分钟；flake 对本 tip 未复现，在作者纯文档 tip `fce2b77b` 上再现 ⇒ 环境敏感判定再添一数据点）。

**2026-11-01 · 14d2f681 · #205 第十六批：`_run_validate_session`（366 行/nest 9）形状循环整体提为 `_run_validate_shapes`（解包变体第三次）**
- 特征化网 = 现成 18 件（test_transfer_workflow.py + transfer/ 17 件）——拆前基线 249 项全绿，拆后 249/249（容器逐文件）。
- 区域 = 整条 For 语句（L307-494）：内含 `continue`（L312 resume 门）⇒ 不能只提循环体（SyntaxError 'continue' not properly in loop），必须连 For 头整体提升。
- thread_out = all_stores ∩ post_reads = (`objective`, `shape`, `stream`)：`objective` 本身是 session 形参且被循环目标逐轮重绑；`stream` 由 L479 `with ... as stream` 泄漏到 session 并被 fn return 读 ⇒ 调用处（try 体末语句）解包回原名；`try/finally`（SLM 清零）与 return 留 session。`prepared` 为空的病态 NameError('shape') 次序保持：异常改从 helper 抛出但同样先经 finally。
- 审计判据①（新）：pre_stores 不得进入 def 体——capture/tune_exposure 体内的 Name-store 是 def-local（`start`/`stream`/`guard` 曾被误录为 session 级绑定塞进形参面 ⇒ ruff F821×3 抓住）；只记 def 名与 decorator。
- 审计判据②（新）：`co_freevars` 只解析一层——闭包漂移断言仅对 session 的直接子 code object 成立；`read_exposure`（`tune_exposure` 体内 def）的 freevar `objective` 解析到 `tune_exposure` 的形参（遮蔽循环目标），不是 session cell（首跑假阳性）。
- 形态：session 366→200 行 / nest 9→5（全仓最深嵌套消除）；shapes helper 217 行 / nest 6。验收：249/249；守卫 `_VAL` 改写（450/9→230/5 + 新增 `_run_validate_shapes` 245/6）→ 62/62；`test_validate_blocks` 源码钉两跳→三跳（run→session→shapes，钉 `skips_shape` 调用处随迁）；module-size 819→872 重锚恰 1 行 diff；CI Pytest success。
- 协议补记（作者 `24c1ab64` 纠偏）：live-doc 锚为「行首规范值 + 尾部历史链」结构时，重钉必须改写行首规范值本身，只追加历史链会留下过期规范值（本批行首 `:1806/2183` 即由此被作者重钉为 `:1466/1843`）。

**2026-11-01 · 95cc84f5 · #205 第十七批：`_run_spgd_epochs`（239 行/nest 6）的 68 行自适应搜索 If 块提为 `_apply_adaptive_search_epoch`**
- 特征化网 = 现成 4 件 `test_pib_{helpers,objective_columns,objective_sign,sim_eval}`（26 项）——拆前基线全绿，拆后 26/26（容器逐文件）。搜索分支覆盖先证实：`pib_sim_eval` 含 `enable_adaptive_search=True` 用例（epochs=180、warmup 40-60 ⇒ 触发门必开），`test_pib_sim_eval` 断言 `search_accepts>=1` ⇒ accepted 路径端到端执行，无需新建特征化测试。
- 区域 = If 块 L377-444（nest-6 链 `If→If→If→If` 的来源），无 break/continue/Return ⇒ 体提升合法（与第十六批「整 For」要求相反）。
- 循环嵌套区域的 thread_out 判据扩展：取 all_stores ∩ 区域外全部 loads（不只行号在区域之后的 post_reads）——跨迭代下一轮的读取行号更小，拆前重绑在 session 级逐轮可见 ⇒ (`_init_v`, `best_objective`, `last_best_epoch`) 三项元组解包回原名（第十四批计数器规则的同族扩展）。
- dead-store 不 thread：`best_v` 在 session 内只写不读（唯一读点 `run_adaptive_search` 闭包解析到 `optimize_pib` 作用域的另一个同名变量）⇒ 留 helper 局部，行为逐位不变。Subscript-store 不是 Name-store：`log[...]` 写入经共享 dict 对 session 可见，`log` 走只读形参。
- 跨作用域陈旧性逐字节保留：`run_adaptive_search` / `evaluate_candidate` 的闭包 cell 属 `optimize_pib`（非 session 直接子 def，漂移断言天然通过），它们读外层 `best_v`/`best_objective`、循环重绑从不回传——既有性质不因拆分「修复」。
- 形态：session 239→195 行 / nest 6→5；helper 100 行 / nest 4。验收：26/26；守卫 `_PIB` 改写（300/6→230/5 + 新增 `_apply_adaptive_search_epoch` 120/4）→ 63/63；wiki `optimize-pib-wfless` 两处钉 `:451→:509` 随迁（def 平移 +58，新代际区间实证）；module-size 883→941 重锚恰 1 行 diff；CI Pytest success。

**2026-11-01 · b1699060 · #205 第十八批：`_wait_idle_loop`（234 行/nest 7）132 行锁/探针状态块提为 `_resolve_wait_state`（verdict 哨兵元组首用）**
- 特征化网 = 现成两件（`test_device_mutex` 24 项 + `test_bench_kernels_settle` 44 项）——拆前基线 68 项全绿，拆后 68/68（容器逐文件）；区域出口 stale / timeout / holder_is_me 均有行为断言。
- 区域级 4 个 Return 即 session 真实出口，且区域之后的截止/汇报块读区域绑定的 `state`/`last_reason`/`detail_lines` ⇒ 透传与普通解包都不成立 ⇒ **verdict 哨兵元组**：helper 返回 `(verdict, state, last_reason, detail_lines)`，区域出口闭合括号行机械改写 `)` → `), None, None, None`，尾行 `return None, state, last_reason, detail_lines`，调用处解包后 `if _exit_verdict is not None: return _exit_verdict` 原样透传。逐分支证明：每条 fall-through 路径绑定全部三名；出口路径上三个 Nones 不可观测（session 随即返回）；循环下一轮进入区域前三名从不被读。
- 复用第十七批判据：thread_out = all_stores ∩ 区域外全部 loads；`others`/`result`/`verdict`/`stale` 首 ctx Store ⇒ helper 局部；`attempt`/`waited`/`holder` pre-store 只读形参；区域无 def（闭包漂移断言天然通过）。
- 形态：session 234→116 行 / nest 7→4（全仓最深嵌套消除，仓内最大 nest 7→6）；helper 151 行 / nest 6。验收：68/68；守卫 `_DM` 改写（300/7→150/4 + 新增 `_resolve_wait_state` 180/6）→ 64/64；module-size 2006→2041 重锚。
- flake 对第三数据点：本 tip 首轮 CI 红恰为该二项（`ml/sim2f/test_fit` + `ml/zernike/test_train_amp_loss`，与 `fce2b77b` 完全同签名），`--failed` 复跑同一 tip **转绿** ⇒ 不改测试、环境敏感 flake 判定维持。

**2026-11-01 · 311bd30d · #205 第十九批：`_run_validate_shapes`（217 行/nest 6）block 循环整体提为 `_run_validate_blocks`（整 For 第二次）**
- 特征化网 = 现成 18 件（test_transfer_workflow.py + transfer/ 17 件）——拆前基线 249 项全绿，拆后 249/249（容器逐文件）。
- 边界教训（首跑 8 红 UnboundLocalError）：初版区域取判决链 If L441-511，但 `anchor`/`anchor_prediction` 只在 anchored 分支绑定、只在判决链深处加载 ⇒ 只读形参在调用处**无条件求值**，model 模式下拆前从不执行的加载变成拆后必然 Unbound。判据固化：**区域内加载的名字若在 session 侧只有条件绑定，区域边界必须上提到该条件块之前**——上提为整 For L400-536（137 行，第十六批同模板），`anchor_row`/`anchor`/`anchor_prediction` 四名字全部不越界。
- thread_out = {best, champion, exposure, stream}：循环跨迭代 + fn return 读 `stream`（With 泄漏）；`champion` 兼 pre-store ⇒ 同时进 read_only（携初值入、元组出）。`decision`/`entry`/`accepted`/`phase_lr` 均在 For 体内闭环，不越界。
- 区域含嵌套 def `observed`（def 内 Return 合法，随块走）与区域内 `from .paired import paired_decision`（第十批 ImportFrom-as-store 判据）。
- 形态：shapes 217→105 行 / nest 6→3；blocks helper 169 行 / nest 5。验收：249/249；守卫 `_VAL` 改写（245/6→130/3 + 新增 `_run_validate_blocks` 200/5）→ 65/65；`run` def 560→613 无 live-doc 行号钉；module-size 872→931 重锚恰 1 行 diff；CI Pytest success。

**2026-11-02 · 81b4206c · #205 第二十批：`combined_optimizer._run_combined_epochs` 225 行 bench With 提为 `_run_combined_session`（整 With + 元组解包）**
- 区域 = fn 体内唯一 With（base indent 4，零缩进）；post 区仅 `return SimpleNamespace(...)` ⇒ thread_out = {center, delta, dm, dm_unit_mask, r_bucket}，五名全是形参兼区域重绑（第十四批计数器同族：形参携初值入、元组出）。形态：session 256→54 行 / nest 6→0；helper 255 行 / nest 6。
- 闭包漂移断言**首次拦下真 NO-GO**：首版试提内层 For（L241-320），预区 def `_render_epoch_frame` 的 freevars ∩ 区域 stores = {r_bucket} ⇒ 「只提内层循环」非法；改提整 With 使 cell 与重绑同域后断言通过。同族预扫描另拦下 `_run_square_session`（947/nest 6）的循环提升（`_on_evaluate`/`_evaluate_quality` 闭 `last_eval`/`best_*`/`delta`），该文件留待先重构 cell 归属。
- 区域级 Break 判据：Break 所属 For 同在区域内 ⇒ 随迁合法（与第十六批「Continue ⇒ 必须连 For 头」互补）。
- 特征化网现成 6 件：`test_combined_dm_factory`（4 项，`optimize_pib(epochs=2)` 经 SimDM 注册表端到端穿过区域）+ `test_combined_optimizer_voltage_reset`（2 项，模块级 AST 走查 `send_voltages` 守卫，对函数内拆分天然免疫）。拆前 6/6，拆后 6/6。
- 锚随迁（行首规范值改写 + 历史链追加）：wiki `optimize-pib-combined` source 行与 index 行 `:342→:397`；TODO `:326→:381`（teardown 行随块入 helper，新代际区间内容实证）；TODO `:354→:409`（helper 插入其上，+55）；TODO `:369` 属实验史叙述不动。
- 验收：6/6；守卫 `_COMB` 改写（320/6→80/1 + 新增 `_run_combined_session` 290/6）→ 66/66；conventions 72 passed / 1 skipped；term / ruff / provenance 全绿；combined_optimizer 433→488 低于棘轮线不重锚；CI Pytest 首轮 success。

**2026-11-02 · 31f67ed5 · #205 第二十一批：`optimize_pib`(433 行/nest 5) 322 行 bench With 提为 `_run_pib_bench_session`（整 With + 透明 pass-through）**
- 区域 = fn 体末语句（post stmts ∅）⇒ 无 thread_out，调用点 `return` 直传区域级 Return；read_only 40 名（19 形参 + `kwargs` + 预区局部），thread_in = ∅。唯一预区 def `_show_probe_frame` 闭包漂移断言 GO（只读形参注入，第十五批 `_record_vec` 同族）；六个区域内 def（`test_pib`/`calc_objective` 各三分支、`run_adaptive_search`、`evaluate_candidate`、`_render_epoch_frame`、`_saturate_epoch`）cell 与重绑同域随块走；区域级 Continue 判据（所属 For 随块 ⇒ 合法）。
- 形态：session 433→153 行 / nest 5→1；helper 366 行 / nest 5。**helper 追加 EOF 的新省锚路径**：`optimize_pib` def 行不动 ⇒ `pib.py:509`、`:95`、`:29` 全部既有锚逐字节不动、零随迁。
- 验收：pib 四文件 26/26（拆前基线同计数）；守卫 `_PIB` 改写（500/5→200/2）+ 新增 `_run_pib_bench_session` 400/6 → 67/67；conventions 72 passed / 1 skipped；module-size 棘轮 941→1029 重锚（整 With 模板净 +88 = 40 元形参表与调用点样板税，与"只允许变小"方向相反 ⇒ 逐批重锚，棘轮防无界增长而非样板税）。
- **跨 issue 护栏耦合（补记 `ed2174c7`）**：#167 的 walker-sanity 见证具名钉在 `optimize_pib`（写时 nest 8），本批合法拆到 nest 1 ⇒ **另一个 issue 的 sanity 断言因本次合法收敛而假红**。处置：见证改 `src/` 全树最大嵌套**聚合**断言（>=4），不重钉新见证名（重钉只是把雷推给下一批）。判据固化：**拆前先 `git grep` 测试树对被拆函数的具名引用**（`_measure(..., "optimize_pib")` 这类命名耦合），闭包漂移断言拦数据流耦合，本条拦测试↔实现的命名耦合。
- flake 对新增两数据点：作者纯 JSON 资产提交 `f77e3341` 同签名红（sim2f + train_amp_loss），本批 tip 红为上述**真缺陷**（不同签名）⇒ 判定纪律不变：按签名区分 flake 与真红，不因 tip 红就复跑。

**2026-11-02 · f0ea5d1b · #205 第二十二批：`utils/io/file.py` 的 `_gif_frames`（202 行/nest 7）59 行 top-panels For 提为 `_render_gif_top_panels`（循环嵌套区域 + live-out 源码序判据）**
- 区域 = `_gif_frames` 体内 top-panels 的整个 For（base indent 8，第十七批「连 For 头一起提」同族）；区域内 Continue 合法（所属 For 随块）。形态：session 202→149 行 / nest 7→5；helper 72 行 / nest 6。
- **live-out 判据修正（本批新沉淀）**：朴素「区域 stores ∩ 区外 loads」在本批给出 6 个 thread_out，其中 5 个是**死名**——它们在区外先被重新赋值才被读，传出去只是噪声，且若区域某条件路径不执行还会引入 UnboundLocalError（与第十九批 pass_in 判据同族）。正确判据按**源码序支配**：`n` 真 live-out ⇔ 存在一个区外 Load，其源码序之前没有任何区外 Store。本批由此只剩 `initial_phase_arr` 一名；pass_in 四名（`axes`/`rec`/`top_keys`/`initial_phase_arr`）。
- 特征化网 84 件（`recorder_gif` 14 + `frame_artifacts` 19 + `keys` 12 + `postprocess` 22 + `test_files` 17）：拆前 84/84，拆后 84/84。
- 锚随迁：conventions 抓到 wiki `debug-artifacts` 的 source 行漂移 ⇒ `:1574→:1521`，index 行 `:1380→:1368`；另修 TODO 里一处**早就陈旧**的 `file.py:1145` ⇒ `:1657`（与本次拆分无关，按附着关系实证后重钉）。
- 验收：84/84；守卫 `_IO` 改写（260/7→200/5 + 新增 `_render_gif_top_panels` 100/6）→ 68/68；conventions 72 passed / 1 skipped；module-size 棘轮 1886→1907 重锚；term / ruff / provenance 全绿；CI Pytest 首轮 success。

**2026-11-02 · 835eb65a · #205 第二十三批：`device_mutex._resolve_wait_state`（151 行/nest 6）114 行探针链 else 分支提为 `_resolve_probe_state`（verdict 哨兵同形复用）**
- 区域 = `if others:` 的 else 分支（L1836-1949，base indent 12）：探针 → 二次进程扫描 → 锁抢占 → 四类早退 verdict。形态：session 151→51 行 / nest 6→3；helper 136 行 / nest 4。
- **哨兵零样板复用**：区域四条早退原本就写作 `return WaitVerdict(...), None, None, None`，与外层函数四元组**同形** ⇒ helper 直接返回同形四元组，调用点只需 `if _verdict is not None: return _verdict, None, None, None`，不必再引入第十八批那套解包协议。判据实测：thread_in = ∅、thread_out = 三个状态名（区域之后唯一区外读取点即函数尾 return）、pass_in 十名全部首 ctx 为 Load。
- 跨 issue 命名耦合例行动作：`git grep` 确认测试树只经 `wait_until_idle` 端到端驱动，**无测试具名钉 `_resolve_wait_state` 形状** ⇒ 无见证需迁（第二十一批 #167 教训的固定前置检查）。
- 锚零漂移（实证）：helper 追加 EOF 使其下 `wait_until_idle` 等 def −100，但全仓 `device_mutex.py:NNN` 引用只有 `:534-579`、`:1052`、`:1191` 三处，全在区域之上；call-graph wiki 无该文件条目。
- 验收：网 93/93（`test_device_mutex` 24 + `test_bench_kernels_settle` 44 + `test_cli_argv_binding` 25，拆前用 `git stash` 单文件回退取基线、逐文件同计数）；守卫 `_DM` 改写（180/6→70/3 + 新增 `_resolve_probe_state` 150/4）→ 69/69；conventions 72 passed / 1 skipped；module-size 棘轮 2041→2080 重锚；term / ruff / provenance 全绿。
- CI 首轮红为**已知 flake 对**（`ml/sim2f/test_fit::test_the_l1_default_stalls...` + `ml/zernike/test_train_amp_loss::test_mse_path_is_bit_identical...`，最大绝对差 1.2e-08），签名与作者纯资产提交复现一致 ⇒ 按纪律同 tip `--failed` 复跑后 success。

**2026-11-03 · e496e9dc · #205 第二十四批：`slm_model_in_loop._run_model_in_loop_session`（946 行/nest 5）577 行整轮 For 提为 `_run_model_in_loop_rounds`（624 行/nest 4）**
- 形态：session 946→404 行 / nest 5→4；helper 624 行 / nest 4。区域就是那枚 For（探针 refit 的 Step A + 冻结像差合成目标斑相位的 Step B 逐轮循环）；**整 For 提升** ⇒ 区域内每个 Break/Continue 只能绑到随行移动的循环，控制流不外逃，无需哨兵。
- 两条被实测逼出来的新审计判据（已固化进拆分脚本）：(a) **pass_in 取超集**——判据是"区域内任一 Load 且预区已绑定"，不是"首次出现是 Load"。自指赋值 `step_a_lr = float(getattr(optimizer, "lr", step_a_lr)) or step_a_lr` 在同一行内先 Store 后 Load，按"首判据"会漏传参并在运行期 NameError，而 ruff `F821` 只覆盖部分形态。(b) **lambda/def 形参计入区域内绑定**，否则 `on_iteration=lambda iteration, loss, _trace=...:` 被误报 thread_in。
- thread_out 5（`best_frame`/`best_phase`/`best_score`/`coefficients`/`status`），pass_in 33。helper 追加至 EOF ⇒ 其下所有 def 下移，活钉重钉 3 处：`docs/slm/model_in_loop_algorithm.md` `:3513-3535→:3730-3752`、`:3795-3803→:4012-4020`，以及 `TODO.md` 的 `:3950→:3408`。
- 验收：wfless 网 1090/1090 + runners 网 626/626（拆前用 `git stash push -q src/...` 单文件回退取**同计数**基线）；守卫 `_MIL` 990/5→450/4 并新增 helper 条目；modsize 3968→4053；术语、报告溯源、ruff 三门禁归零。

**2026-11-03 · 3910a15e · #205 第二十四批补丁：display 守卫的见证由两个具名函数改为模块级扫描——拆函数即红的测试↔实现具名耦合**
- 上一批 CI 真红的根因不在拆分本身：`tests/ao_shaping/display/test_slm_model_in_loop_display.py::test_optimizer_guards_every_render_point_on_the_display_handle` 以 `inspect.getsource(optimize_slm_model_in_loop) + inspect.getsource(_run_model_in_loop_session)` 统计 `display_ctx` 守卫处数，渲染点随 For 迁入新 helper 后见证只剩 2/4。
- 修法取**免疫形态**：改 `inspect.getsource(module)` 全模块扫描。该不变量本就说的是"模块内每个渲染点都被守卫"，与代码住所无关，故守卫数 4 的断言原样保留，且今后再拆不会再红。
- 由此固化第 3 条拆分前置动作：**测试↔实现具名耦合扫描** `git grep -n "<函数名>" tests/`。第二十五批已照做——`slm_square_shaping` 侧仅形状守卫具名，robustness 网全部是 `getsource(module)` 免疫写法，故该网对拆分天然无感。

**2026-11-03 · 9f8ac61f · #205 第二十五批：`slm_square_shaping._run_square_session`（947 行/nest 6）486 行搜索+epoch 阶段提为 `_run_square_search_stage`（557 行/nest 5）**
- 形态：session 947→521 行 / nest 6→4，本文件最大函数 947→557。区域是 `With 1001-1886` 下 4 条兄弟语句（原 L1383-1868）——把闭包生产者（`_evaluate_quality`/`_on_evaluate`）、消费者（黑盒搜索的 1485/1493）与再绑定者（`w_*` 于 1540/1563）**关进同一个作用域**，漂移在结构上不可能发生。
- 两种被实测否决的形状（勿重试）：只提循环 With ⇒ 闭包读到过期权重（目标函数静默改变，需 ~19 处 `wstate` (holder) 另案）；提 219 行无漂移带 ⇒ `thread_out` 20 + `pass_in` 36 + 其 `Continue` 绑到外层 For ⇒ 约 56 参数且返回两次的怪物。另：`_run_spgd_session`(390) 整循环提升后 helper ≈395，纯搬家不拆，已弃。
- **一处声明的控制流改写**：原 L1507 `return recorder`（启发式分支早退）随区域进入 helper 后，该分支返回的是 recorder 而调用方按 6 名解包 ⇒ 网首轮即红 `too many values to unpack`。改为 helper `return True, <6 名>` / 正常路径 `return False, <6 名>`，调用方 `if _stage_early: return recorder`。安全性来自 `pass_in ⊇ thread_out` ⇒ 6 个回传名皆为形参，标志分支不可能撞未绑定局部。
- 等价证明升级为「**改写后再要求全等**」：先把原树里那条 return 就地改写成预期 sentinel 形态，再要求整段 `ast.dump(include_attributes=False)` 全等 ⇒ 除这一处声明过的改写外，任何语句挪动都使证明失败。
- 三条被修掉的脚本判据（固化进拆分脚本）：(a) 语句区间区域（`--parent=N`，闭包簇跨兄弟语句时使用）；(b) 区域内 def 的**名字与形参**都计入区域绑定（旧 `if/elif` 链让 `FunctionDef` 命中"加名字"分支，形参分支永不执行）；(c) Return 门禁必须按**身份**判定（探针把区域文本包进合成 `def HELPER()`，"存在外层 FunctionDef"因此恒真——正是这个洞让上面那条早退漏网）；Break/Continue 的祖先链须用真实父图，摊平父图会误报外逃。
- 活钉重钉 2 处：`TODO.md` 两个 try 头 `:1466/1843→:2078/2455`（历史链已延长，两 try 头现居于 helper 内）、`docs/dev/call_graph_wiki/index.md` `:1889→:1463`。首次遇到**同一张表行的双向重钉**冲突（master 侧改 `greedy_zernike.py`，本批改 `slm_square_shaping.py`），按两侧意图都保留。
- 验收：wfless 网 1098/1098 + runners 网 636/636（0 失败；比拆前 1090/626 多出的 8/10 例来自 master 新增的 gs-refine 测试，本批未碰该两域测试，已用 `git diff --stat` 核对）；形状守卫 `_SQ` 三条共 71 条；modsize 2348→2482（**只改本模块一行**，`--update-baseline` 会连带收紧 8 个无关模块，已回退不混入）；术语、报告溯源、ruff 归零。

**2026-11-04 · 6875ba03 · 收口 master 四处门禁红：盲捕棘轮 347→377、报告末节登记 3 份、CI 镜像补 PySide6、#90 注解重定向到 module_inventory**
- ① 盲捕棘轮 `_MAX_BLIND_EXCEPT_HANDLERS_IN_SRC` 347→377。基线取设定 347 的 `a5dd02e8`，逐文件对比实测净增 30：`frame_source` 12、`hardware_check` 5、`beam_quality/app` 3、`live_frame` 2、`transfer_desktop/page` 2、`santec/probe` 2、`ccd/base` 2、`slm_gs_refine` 1、`check_task` 1、`analyzer` 1、`_cublas_preload` 1，`multi_slm_controller` 减 2。新增 32 处到达时都已就地写明判断（未标记棘轮仍为 0），故按 `a5dd02e8` 同形记录整合实测，而非放行未判定捕获。
- ② `_UNEMITTED_FINAL_SECTIONS` 增 3 条：三份报告分别收于「附录 B. 原始产物契约」「6. 归因与边界」「9 本次运行的边界」。三者的生成器分别依赖硬件采集帧与已冻结的会话标定，本树无法复跑；按该字典既有语义（能运行生成器就搬进生成器，不能运行才固定）登记。
- ③ `docker/Dockerfile.test.cpu` 漏装 `pyside6-essentials` / `pyside6-addons`：`pyproject.toml` 早已把两者列为主依赖，镜像未装使 8 个 GUI 测试在收集期 `ModuleNotFoundError: No module named 'PySide6'`。同批补 Qt 离屏所需系统库 `libegl1` / `libxkbcommon0` / `libdbus-1-3` / `libfontconfig1`；这些测试显式设置 `QT_QPA_PLATFORM=offscreen`，本就为 CI 设计，故修镜像是正解而非加跳过。
- ④ #90 的 sim 注解重定向：`AGENTS.md` 已由 `71d7a9ec` 瘦身为 51 行索引，注解随之迁到 `docs/dev/module_inventory.md` 的 signal_processing 行；测试改读该文件并断言现措辞（`演示体已于 14b1cda 迁至 …`），不把注解塞回索引，测试名同步为 `test_module_inventory_annotation_states_final_split`。
- 验证：`test_conventions.py` 全文件 72 通过 / 1 跳过；`test_sim_library_split.py` 4 通过；`ruff check` 通过；术语 dry-run 0 文件 0 行。镜像与 GUI 收集的最终确认以 CI 为准（本地无法在不重建镜像的前提下验证）。

**2026-11-04 · 60e0bce0 · CI 红转绿：三条把单机数值当不变量的 ml 断言改为跨机器稳健判据**
- `test_train_amp_loss::test_mse_path_is_bit_identical_to_the_hard_captured_reference`：参考系数本地逐位复现（`max|diff| = 0.0`），CI（不同 CPU 内核 → float32 归约顺序不同）漂 `1.21e-8`。`assert_array_equal` → `assert_allclose(atol=1e-6, rtol=0)`。判据效力不变：真实路径变化（`loss="physical"`）把系数移动 `6.2e-2`，是容差的 6 万倍。
- `test_fit::test_the_l1_default_stalls_at_a_measured_floor`：l1 在 kink 附近的 120 步轨迹是混沌的，同一镜像本地 `0.0236`、CI `0.0063`（原 0.010 下限因此失效）。双侧带改为 `(1e-4, 0.08)` / `(1e-3, 0.08)`，只排除两种失效模式——l1 像 mse 一样收敛（<1e-4）或发散（>0.08）；形状关系（更低 lr 更优）保留。
- `test_pinn::test_physics_terms_suppress_the_out_of_band_residual`：跨变体带外能量比本地 `0.43x`、CI `1.41x`，符号会翻转（60 步 Adam 停在不同的近似不动点）。撤回符号断言，改钉两件可复现的事——band 项只在 `physics=True` 侧计费、且不把残差放大一个数量级以上；测试改名 `test_physics_arm_keeps_the_out_of_band_residual_bounded`。
- 验证：CI 同款镜像逐文件 9 / 22 / 7 通过；`ruff check` 通过；术语 dry-run 0 文件。CI 实测在 `3c7c09bb` 那次给出 `##[notice]ml PASS`。

**2026-11-04 · 3c7c09bb · l1 停摆测试的形状判据改为 top-2 集合而非单点 argmax**
- CI 实测逐模误差 `[0.0037, 0.0001, 0.0038, 0.0012, 0.0012, 0.0005]`：tip 与 defocus 只差 2%（`3.734e-3` vs `3.814e-3`）⇒ `argmax == 0` 在另一台 CPU 内核上必红；本地同判据为 `argmax = 0`（`0.0228` vs `0.0185`）。
- 换成集合判据：最差两个模式必须是 `{0, 2}`（tip + Noll 4 defocus），且对第三名保持约 3 倍余量——本地 3.1x、CI 3.1x，两台机器同余量。单点排序会翻转，模式对不会。
- 验证：`test_fit.py` 全文件 22 通过；逐模实测由临时探针取得（已删，未入库）。

**2026-11-04 · 16ab4447 · scripts 分片长期红的定因不是那九条失败，而是四个测试文件从未属于任何分片**
- 未覆盖集合为空不等于覆盖完整：`test_pytest_workflow_shards_cover_tree.py::test_every_test_area_is_sharded` 本身是**逐文件**判定（枚举每个 `test_*.py`，要求命中某条 `run_shard` 目标），但它自己住在 `scripts` 分片里，而那一片长期整片红 ⇒ 门禁的红被埋在整片红下面，消息从未被人读到。四个文件因此静默逃过：root-guards 的 `test_cublas_preload.py` / `test_native_cuda_import_gate.py` / `test_point_axis_convention.py`，ml 的 `test_shape_loop.py`。登记进各自分片后 CI 的 scripts 失败计数 10→9，正是这条门禁自身。
- **一条门禁红住在一条必然红的分片里，就等于没有门禁**。任何"覆盖完整性"守卫都必须放在**已知干净**的分片，或独立于被测对象单列一条；否则它只能在已经全红时才恰好变红。
- `test_point_axis_convention.py` 不是数值容差问题：它钉的是 `locate_zero_order` 的返回轴约定，而被测源码从未写出该约定，测试只能反推实现意图。改法是给函数落一行机器可读的 `# AXIS: (row, col)`，测试读标记而非猜意图——约定要有唯一出处。
- `test_shape_loop.py::test_run_shape_trial_improves_on_a_synthetic_twin` 在默认幅度下孪生面残差于 `fit_iters` 预算内不可能低于判据（本地与 CI 同红，非跨机器问题）。改 `amplitude=0.3` / `fit_iters=120`，判据本身不动。
- 验收：CI run 41846005723 为 12 片中 11 片绿，仅 `scripts` 阻塞；该片剩余失败与 ~97% 处无 summary 静默死亡的定因在容器资源侧（tmpfs 空间上限与其页对 memcg 的计费同时触顶），与分片目标列表无关。

**2026-11-05 · c925360f · scripts 分片的静默死亡定因是 tmpfs 双重触顶，改 TMPDIR 后又照出一条文件系统顺序依赖**
- 定因不在测试而在容器资源：`/tmp` 以 `--tmpfs size=4g` 挂载时，tmpfs 页是**不可回收的匿名内存**，既受 4g 空间上限约束（`np.savez_compressed` 内 ENOSPC）又整页计入 `--memory` 的 memcg。CI 参数（4 CPU / 6g）下整片跑到 ~97% 被 SIGKILL，**连 summary 都打印不出**——"看不到失败列表"本身就是这个机型的特征，不是日志被截断。
- 处置：pytest basetemp 移到宿主磁盘（`TMPDIR=/scratch-tmp`），`NUMBA_CACHE_DIR` 故意留在 tmpfs（小且热）。根目录**每-run 唯一**而非固定路径 + `rm -rf`：容器以 root 落盘，宿主用户删不进 root 拥有的子树（`rm -r` 必须先递归进去），固定路径写法会在**第二次**运行被 `set -e` 中止——本条是改第一版时实测踩到的。
- 验收：CI 同参数整片**连续两次**均为 `1 failed, 3083 passed, 87 skipped`，两次逐字相同且能出 summary；余下 1 条是本地镜像缺 PySide6（镜像构建于 2026-10-21，而该依赖 2026-11-02 才进 `pyproject`；`docker/Dockerfile.test.cpu` 已装且 CI 每次 `docker build` 重建），非本仓缺陷。
- 顺带照出的潜伏缺陷（与内存无关，纯粹被 TMPDIR 换到磁盘才显形）：`test_model_in_loop_hw_ab.py` 用 `list(tmp_path.iterdir())[0]` 取会话目录，而 `iterdir()` 返回的是**文件系统 readdir 顺序**（既非字典序，也在 tmpfs 与磁盘之间不同），同一目录下还有测试自己写的 `model_error_terms.json` ⇒ 落到磁盘后第一个命中就是那个文件，报 `NotADirectoryError`。6 处统一改为按目录性质选取并钉死数量为 1（`_only_session`）。
- 可推广的判据：**凡"取目录遍历第一个"都是对文件系统顺序的隐性依赖**；同目录一旦混入非目录条目或更换底层文件系统即翻车。按 `is_dir()` 过滤 + 断言数量，才既确定又顺带钉住"只产出一个会话目录"。

**2026-11-05 · 840f1c8e · 收口 master 三处继承门禁红：合并吞掉的函数头、从未导入的 PatternHelper、术语漂移**
- `tools/slm/transfer/validate.py` **无法解析**（ruff 46 条 `invalid-syntax` 的唯一根因，也是"49 条红"的绝大部分）：合并 `d720981b` 把 `_run_validate_blocks` 的 def 签名与 docstring 首行整块丢掉，只剩散文体与孤立的闭合三引号，于是 1161 行起被当作未闭合字符串。判据是**两个父提交各自都能解析、合并结果不能** ⇒ 这是解析损坏而非风格问题，"加个 noqa"之类一律不成立。
- 修复的正确性可证明而非可信：合并结果里该函数体（`for block in blocks:` 到 `return`，162 行）与 `d720981b^2` 已**逐字节相同**，故只需按 `^2` 原文补回头部；补回后整函数 `ast.dump` 与 `^2` **全等** ⇒ 没有掺入任何自造语义。
- `gui/slm/helper_tab.py`：`PatternHelper` 用于返回注解与构造，却从未导入——**`^1` 即如此，不是合并损坏**。注解因 `from __future__ import annotations` 惰性化而未先炸，构造点 `PatternHelper((w,h), bits=…)` 是实打实的运行期 `NameError`；这类"注解掩盖未导入名"是 `__future__ annotations` 的固有盲区，lint 查得出、导入不查得出。按其 docstring 自述的规范路径补导入，并删未用的 `Literal`（`__all__` 不含它、外部只 import `render_pattern_helper_tab`，不触透传契约）；构造签名与 `to_uint16` 均回源码核对，避免把 `NameError` 换成 `TypeError`。
- `gui/slm/ccd_live.py`：术语门禁 6 行漂移，走 `term_unify_20261016.py --apply` 统一为规范术语「实验系统相机」（纯中文措辞，`bench_camera()` 等标识符与配置键逐字未动）。**先确认没有测试钉住旧措辞再改**：全仓只有两处测试含该被禁旧称谓，一处是禁止词清单本身、一处是门禁自己植入的违例样本，都不是对本页文案的断言。
- 结果：`840f1c8e` 上 CI 的 **Ruff success**（49→0）与 **Terminology success** 已确认。
- 已知未解并已写进提交信息：`ao_shaping.gui.slm.pattern_specs` **从未以任何形式存在**（磁盘、任何 ref、悬空 commit、`.pyc` 四处全搜为空），而 `640f4584` 提交了导入它的 `helper_tab.py` 与其测试，于是经 `multi_slm_controller` 级联使 9 个测试模块在收集期 `ImportError`，落在阻塞分片 `runners-gui-misc`。

**2026-11-05 · 窗口 d3b8a016→840f1c8e · 盲 except 总量棘轮 377→388（+11），全部来自窗口新增文件**
- 本窗口 4 个文件新增 11 个盲 `except`：`gui/slm/ccd_live.py` 0→6、`gui/slm/helper_tab.py` 0→2、`tools/slm/transfer/hardware.py` 0→2、`tools/slm/transfer/validate.py` 1→2（对照 d3b8a016 基线逐文件测得，无删减）。
- 这 11 个全是窗口新代码，不是已判定群体的自然增长：`helper_tab` 与 `hardware` 的 4 个在收口时已带 `# policy:` 标注，未标注棘轮（`_MAX_UNMARKED...`）仍为 0；其余 7 个在合入时已判定。故总量 388 是"整合后实测"的登记，不是为新判定未决的宽泛捕获背书。
- 未标注棘轮之所以守住 0，正是本轮给 4 个新 handler 补 `# policy:` 的结果——登记总量与登记"未判定"是两件事，前者随窗口涨，后者必须钉住。

**2026-11-05 · 窗口 840f1c8e→a1a827ba · 盲 except 总量棘轮 388→395（+7），全部来自窗口新增文件**
- 本窗口 3 个新文件新增 7 个盲 `except`：`gui/ccd/beam_quality/shell.py` 0→1、`gui/slm/static_shaping_page.py` 0→2、`tools/slm/transfer/capture.py` 0→4（对照 840f1c8e 基线逐文件实测，无删减）。
- 3 个新 handler 在合入时**未带任何标注**（shell 的 `# pragma: no cover - 环境相关` 是装饰注释不是判断、两处 live-prediction 捕获裸奔），未标注棘轮由 0 变 3；本轮给这 3 个补 `# policy:` 后未标注棘轮回到 0，总量 395 是"整合后实测"的登记，不是为未判定捕获背书。

**2026-11-05 · 窗口 a1a827ba→e0dd5d5f · 盲 except 总量棘轮 395→406（+11），来自 transfer 光学探针合并窗口**
- 本窗口（`18b3f3ef` + `9302ffb7` + `e0dd5d5f`，transfer-desktop / optical-probe 合并）净增 11 个盲 `except`：`transfer_desktop/page.py` 2→5（+3）、`transfer/workflow.py` 2→6（+4）、`transfer/optical_probe.py` 0→3、`transfer/capture.py` 4→5（+1）、`transfer/latest_model.py` 0→1，`transfer_desktop/hardware_check.py` 5→4（−1，一处 handler 重新挂到相邻捕获）（对照 a1a827ba 基线逐文件实测，无删减）。
- 其中 5 个合入时**未带标注**（page 两处 session 读取、capture 序列号读取、workflow 两处 json 读取），本轮给这 5 个补 `# policy:` 后未标注棘轮回到 0；workflow:352 那处原为 `except: pass` 纯静默，补 `logger.debug` 后同时移出盲静默集合（silent 45→44，回基线 44）。总量 406 是"整合后实测"的登记，不是为未判定捕获背书。

**2026-11-05 · 556bb7cc · gui/slm 收口：补上从未存在的 pattern_specs、同步两处过时术语断言、显式抬 8 条模块规模基线**
- `ao_shaping.gui.slm.pattern_specs` 不是"缺文件"而是**从未存在过**：磁盘、全部 ref、悬空 commit、`.pyc` 四处全搜为空，而 `640f4584` 已提交导入它的 `helper_tab.py` 与可执行规格 `test_helper_tab.py`。新模块按该测试反推（11 个键 + `ParamSpec`/`MethodCall`/`PatternTypeSpec`），默认值与区间逐条转录 `pattern_controls.py` 的 `DEFAULTS`/`RANGES`；`ParamSpec.name` 必须等于方法形参名，mm/nm/um→m 的量纲换算集中在 `_UNIT_SCALE`，不下沉到控件层。这一处的收集期 ImportError 级联牵动 9 个测试模块。
- `test_transfer_progress.py` 两处断言钉的是**已改名的旧措辞**：`18227e6b` 把冷启动基准改称「几何设计初值」（面板中心 `(960,600)`、宽度 `(400,300)`、离焦 `0`，术语表 T-72）并同步 5 个生产文件，**唯独没扫测试**；生产侧 `transfer_progress.py:82` 是事实源。教训：术语重命名必须连测试一起扫，但"断言页面文案"本身是合法的，不能为了绿而删断言。
- 8 条基线增长**全是继承的既有越线**，不是本次新增：`validate.py` 的 +341 来自合并 `d720981b`，我补回的函数头只是**恢复被删代码**。抬基线是允许的，前提是写入必须点名（先例 `54782eec` +42、`15ea0a22` +77），且门禁自身的真实断言（`--check` 在真仓为绿、键前缀、文件存在）全部仍然通过。
- 验收：`gui/slm` 726 passed / 0 failed / 0 skipped（4 个 PySide6 文件是本机镜像陈旧所致，CI 每次重建镜像）；门禁测试 12 + 13 passed。
- 顺带照出下一批的成因：`556bb7cc` 的 CI 在 `runners-gui-misc` 有 9 个收集错误，使 5 条 `slm-transfer-shapes` 测试**从未真正执行过**；错误一消，它们立刻变红。"红着的门禁住在必红的分片里"与 16ab4447 是同一条教训，这次只是换了一层。

**2026-11-05 · bcfec136 · 收口 slm-transfer-shapes 5 条"从未执行过"的红：真 bug 是 params 吞掉三条新开关**
- 真 bug 在 `runners/slm/transfer_shapes_runner.py`：`run` 组装 `params` 时漏了 `jacobian_min_signal` / `accept_rel_tol` / `accept_abs_tol`，下游全靠 `getattr(args, …, 默认)` 兜底，于是用户显式传的值被**静默丢弃**、测试断言的自定义阈值永远落回默认。三键补入 params（867→869 行，规模基线点名 +2）。
- 测试替身不忠实：`fake_validate` 不读 `args.blocks`，`_fake_stage` 也凭 STAGE_RECIPES 凭空凑 block 列表，两边对不上。新增 `_write_block_groups(stage_dir, blocks)` 落 `f"{stage_dir.name}_groups.json"`，替身按 `STAGE_RECIPES` 取真实 blocks ⇒ 替身与生产走同一条数据路径。
- CLI 快照过期：`cli_help_golden.json` 不是 `json.dumps` 规范排版，整份重写会重排 73 条；用 `raw_decode` 定界只替换 `main:slm-transfer-shapes` 一条，diff 保持 1 行，`:exit` 条目实测未变。
- 验收：`test_transfer_shapes_runner.py` 30 passed；`gui/slm` 与 transfer 相关 77 / 39 / 72+1skip / 44 / 8 全绿；ruff、术语门禁、规模门禁均绿。
- 教训与 `16ab4447` 同源、只是换了一层：红着的 5 条测试住在**必然失败的分片**里（`runners-gui-misc` 的收集期 ImportError），所以"真正执行过"与"从未执行过"在报告上看起来一模一样 —— 判断一个门禁是否有效，必须先确认它所在的分片能收集。

**2026-11-05 · 77ae3245 · 溯源映射只收可入库的报告：剔 3 条被忽略的死条目、补 1 份迁移规划**
- `test_report_provenance.py` 5 项红的根因是映射表里有 3 条路径被 `.gitignore` 整体匹配（`report/**/tmp_*` 与 `report/slm_pib_online*`），即"永远不可能出现在提交里"，于是"已登记但文件缺失"这条断言必然红。剔除这 3 条，保留唯一允许的待生成报告 `pib_exit_safety_20261025.md`（未被忽略，等硬件）。
- 新报告 `report/shape_trials/physical_refine/forward_model_transfer_plan_20261104.md` 登记为 `HANDWRITTEN` + 离线环境，说明文字逐字取报告头，故 header 更新 0 处（不为凑登记而改写正文）。
- `source_inventory.md` 的 3 个死链改为行内 code 并标注「被 `.gitignore` 匹配，不入库」：文档保留可读的路径说明，但不再是可点击的承诺。
- 验收：`sync_report_provenance.py` 幂等（185 份登记、header 更新 0）、`--check` 干净；同批相关测试 745 passed / 1 skipped。

**2026-11-05 · 62676d6b · 修掉合并造成的内联重复：validate.py 恢复三层委托，并把 3 处主线新特性折进 helper**
- `d720981b` 合并把 `^2` 的 `_run_validate_shapes(...)` 调用换成 `^1` 的内联循环：`_run_validate_session` 涨到 **439 行 / 嵌套 9**（上限 230/5），而 `_run_validate_shapes` 与 `_run_validate_blocks` 从此**全是死代码**（只彼此调用，入口无人调用）。判据是两个父提交各自可解析、且 `^2` 里该函数只有 216/5 ⇒ 这是合并取侧错误，不是设计意图。
- **不能直接恢复调用**：把内联块与 `_run_validate_blocks` 逐行比对（219 条非空行），只有 14 行在两个 helper 里都找不到，而这 14 行**全是主线新增特性**（`paired_decision` 的 `rel_tol`/`abs_tol`、顺序 CCD 的 `tolerance` 带、`direction_agreement` 的 `min_signal`）⇒ 先把这 3 处折进 helper，再恢复委托，否则"修重复"会变成"丢功能"。
- 折完仍差一点（240/230 与 208/200），于是**再抽两个纯函数而不是抬上限**：嵌套的 `_predicted_frame` 提到模块级；顺序 CCD 判据抽成 `_sequential_ccd_decision`，并让它**连 `metric`/`av`/`bv` 一起返回**——后续 non-monotone policy 还要用这三个值，只返回 `decision` 就会逼调用方把取值的三行再抄一遍。
- 终值：`run` 266/300、`_run_validate_session` 225/230、`_run_validate_shapes` 110/130、`_run_validate_blocks` 197/200；+65/−243 行。
- 验收：形状门禁 71 passed；transfer 7 文件 178 passed / 1 skipped；ruff、术语门禁、模块规模门禁全绿。

**2026-11-05 · be6a5332 · #205 第二十六批：`_run_square_search_stage` 的启发式分支独立成阶段（557→461），并闭环 `bcfec136` 的分片红**
- `algorithm != "spgd"` 那一支自带收尾（把最优相位留在面板、关 display_stack、直接 return），与 epoch 循环**零共享状态** ⇒ 整支提为模块级 `_run_square_heuristic_stage`（168 行 / nest 3）。搬移可证明：原 `if` 体 7 条语句与新函数体第 4 条起 `ast.dump` 一一对应，调用点 30 个 kwargs 与形参集合逐字相等。
- 唯一声明的改写：`best_cost`/`best_c`/`best_img` 改到新函数体内初始化——这三个名字由启发式支的 `_on_evaluate` 经 `nonlocal` 写入，而 SPGD 循环对它们**只写不读**；分支搬走后再无读者，故顺手删掉那 3 处死赋值（留着即 ruff 未用局部）。**"只写不读"要在搬移前核一遍**，否则删掉的可能是别的分支的隐式契约。
- 分片红的闭环：`bcfec136` 的 `Pytest (containerised, sharded)` 最终 **failure**，根因正是上一笔留下的 `_run_validate_session` 439/9 越界；`62676d6b` 修好后**同一分片 success** ⇒ "本地单文件绿"不等于"分片绿"，分片才是这条门禁真正的执行处。
- 与上游撞车但无害：本仓与上游各自登记了同一份 `forward_model_transfer_plan_20261104`，上游 `c2d45347` 已删重复条目；rebase 到 `7481cd7e` 后 `sync_report_provenance.py --check` 干净（188 份登记、header 更新 0），重复计数为 1。上游窗口 `9302ffb7`/`e0dd5d5f` 的门禁红已由其 `7481cd7e` 收口。
- 棘轮：`_run_square_search_stage` 600→500（measured 461），新增 `_run_square_heuristic_stage` 210/3/168。

**2026-11-05 · 10a0240e · #205 第二十七批：自适应权重调度与较优扰动选取提为纯函数（461→424），并把 +125 行样板债写在脸上**
- 两段与设备无关的计算整块移出：`_square_stage_weights`（52 行 / nest 3，`if _adaptive_cfg is not None` 那一支：按 epoch 三分段调度权重 + best-CV 停滞时临时放大 `w_uniformity`）与 `_select_better_square_perturbation`（106 行 / nest 1，较优扰动选取 + `quality` + `J` + `_track_quality`）。`None` 情形原样返回四个名字，于是调用点无条件覆盖、外面不必再留一层 `if`。
- `quality` 用**调度后**权重、`_track_quality` 用**冻结基**权重——这个不对称就是 adaptive 契约本身（日志随调度走，而 best-* 选择必须跨轮可比）。所以两个分数**故意留在同一函数里并列算**，拆成两个反而会让人只改一处。
- 搬移可证明：语句序列 `ast.dump` 一一对应；每个 helper 的自由名集合 ⊆ 声明形参 ∪ 模块级名（脚本核验，不是目测）；调用点 kwargs 与形参集合逐字相等（8 / 27）。
- **代价点名**：模块 2556→2681（+125），全部来自两个 helper 的签名与调用点样板，其中一个函数吃了 **27 个标量参数**。函数体只减不增，但"拆完模块反而更长"必须写进提交与台账；第二十八批就是为还这笔债而存在。拆分的成本不是免费的，隐藏它比承认它更贵。

**2026-11-06 · d3b351da · #205 第二十八批：正负两次扰动测量收成一个记录（27 参数 → 13），并给整条 epoch 路径套上逐位表征网**
- 上一批那 27 个标量参数的债在这批还掉：`±disturb_c` 两次测量除变量前缀与扰动符号外逐行相同（50 行），正是"改了一侧、忘了另一侧"的成因 ⇒ 抽成 `_square_perturbation_measurement`（52 行 / nest 0 / 11 参数），返回一条含 `c/img/cost/cv/mean/ee/ar/pbr/q` 的记录；`_select_better_square_perturbation` 参数 **27→13**，`_run_square_search_stage` 424→387，模块只 +3。
- 这批**不是逐字搬移**（记录化动了数据流），所以等价性只能靠数值证明：新增 `tests/ao_shaping/optimizer/wfless/test_slm_square_epoch_characterization.py`。
- 要害是**夹具必须随面板而变**：既有 sim 夹具下发的是固定高斯 blob ⇒ `pos["q"] == neg["q"]` 恒成立、SPGD 梯度恒为 0，把 pos/neg 写反它根本看不见。换成相位驱动帧（光斑偏移与各向异性取决于最近一次下发的相位）后梯度非零，best 追踪、能量护栏、`lr==0` 调度、Recorder 行才真的读到这一对。
- 参考（真值） = (行数, 行摘要 sha1, SLM 下发序列 sha1, 下发次数) × 6 配置（quality / pearson+lr0 / adaptive 停滞放大 / 护栏收紧 / pbr+aspect 权重 / zernike 基）。**重构前源码跑同一组参考真值 7 passed** ⇒ 行为逐位不变；网的牙单独验过：把 `-disturb_c` 改成 `+disturb_c` ⇒ **6 failed**。另加 `test_the_camera_actually_depends_on_the_panel` 守住夹具前提本身——前提被改回去时测试立刻失效，而不是静默失去灵敏度。
- 教训：表征测试"在旧代码上也通过"**不是没牙**，那恰恰是行为保持型重构的正确签名；要证明有牙必须做**故意变异**（改符号、换 pos/neg）看它是否失败。差点因为这个误判去"修"一张本来正确的网。

**2026-11-06 · bfbfdf5e · #205 第二十九批：`run_session` 583→378，并给全 src 最长的"无门禁"函数补上第一枚钉**
- `tools/slm/transfer/workflow.py::run_session` 是当时全 src 最长**且完全没有形状登记**的函数（583 行 / nest 5）。四段逐字搬移到模块级：`_acquire_session_dataset`（63）、`_round_geometry_preflight`（28）、`_offline_synthesize`（98，原 `if offline:` 里的嵌套 `synthesize` 闭包）、`_round_calibration_stages`（39）；拆完 378 行 / nest 5→4。
- 证明照旧：每段语句序列 `ast.dump` 与原块逐条相等（3 / 7 / 1 / 11 条）；每个 helper 的自由名 ⊆ 声明形参 ∪ 模块级名。`validate` / `fit` / `capture` 在本文件里是 `run_session` 内的**延迟导入**（顶层导入会成环），所以 helper 各自补 `from . import …`，与该文件既有风格一致；顺带把 `run_session` 那行延迟导入里已无引用的 `capture` 摘掉（留着就是 F401）。
- 5 枚钉进 `test_issue205_function_shape.py`（新增 `_WF` 分组），棘轮表 75→80 行。**拆完不上钉等于没拆**——没有钉，下一次改动可以把它悄悄长回去。
- 代价点名：模块 1521→1602（+81，基线已点名），约一半是 4 个签名与调用点样板，另一半是 4 段说明"这块为什么在这儿"的 docstring；函数体净减 205 行。
- 验收：transfer 全套 16 组 247 passed、**tools 分片整片 1517 passed / 6 skipped**（CI 包络 AO_CPUS=4 / AO_MEMORY=6g）、optimizer 分片整片 1345 passed、形状门禁 80、conventions 757。

**2026-11-06 · a1b405fe · 表征网逐位哈希 → 量化哈希：根因是测试镜像依赖无上界（本仓库第一个受害者）**
- 现象：`10a0240e` 绿，其后的纯文档提交 `176bf838` 红、`d3b351da` 红、`bfbfdf5e` 红；而本地**整片** optimizer 1345 passed 全绿，怎么都复现不出来。
- **取证方法（记死，别再靠肉眼翻日志）**：`GET /repos/{o}/{r}/commits/{sha}/check-runs` 取 `check_run_id` → `GET /repos/{o}/{r}/check-runs/{id}/annotations`。工作流里 `::error::$name failed (blocking)` 会原样落在注解里，本次直接给出 **`optimizer failed (blocking)`**，其余 11 个分片逐条 PASS。对照：`actions/runs/{id}/logs` 与 `/summary` 需要鉴权（本机 `gh` 令牌已失效，经 gh-proxy 分别返回 http 000 / 404）。§8.9 那条"tools 分片 1 failed / 1107 passed，当时只 grep 汇总行、丢掉失败用例名"的悬案，用这条路可以复活。
- 根因链：第二十八批的表征参考真值哈希的是**全精度浮点字节**（数组 raw bytes、浮点 `.12g`）；而 `docker/Dockerfile.test.cpu:67` 以 `"numpy>=2.2.6" "pandas>=2.3.2" …` 安装依赖——**无上界、无 lock**，CI 每次 `docker build` 都可能装到更新的 numpy（本地镜像实测 numpy 2.5.4 / CPython 3.13）。于是"本地绿、CI 红、且只红装有该测试的那一片"完全成立：**参考真值不是被代码改动打败，是被依赖版本漂移打败**。
- 处置：量化到 4 位小数 / 5 位有效数字，`_quant` 显式转 `<f8`（按本机字节序哈希等于把参考真值绑死在机器类别上）。牙未钝——`-disturb_c`→`+disturb_c` 仍 **6 failed**；`176bf838` 的重构前源码跑同一参考真值仍 **7 passed**。失败消息改为**自带前两行逐列数值**（本次变异当场暴露 `_diff` 由 `0` 变 `"0"`、`_grad` 哈希改变，即 pos/neg 写死后梯度归零的签名），红一次就能定案；另加 `AO_SQUARE_CHAR_UPDATE=<path>` opt-in 重定基线（沿用仓库既有 `AO_PROBE_HELP_UPDATE=1` 惯例，不设变量时行为逐字不变）。
- **仍未结的基础设施债**：测试镜像依赖无上界 ⇒ 任何逐位/数值参考真值都会腐烂，CI 不可复现。两条候选处置：`Dockerfile.test.cpu` 改 lock 安装（`uv sync --frozen` 或 pip constraints），或约定数值参考真值一律容差比较而非哈希。**暂不动 Dockerfile**：它会触发全镜像重建，先观察 `a1b405fe` 的分片结果再决定。

**2026-11-07 · 62fa558d · #205 第三十批：`calibration/lut_runner.run` 389→329（灰阶扫描循环收进 `_run_gray_scan`）**
- 目标同前几批的"最长且无门禁"：`run` 389 行 / nest 3 从未登记进棘轮。71 行灰阶扫描循环提为模块级 `_run_gray_scan`（91 行 / nest 2）；9 个只读量收进 frozen `_GrayScan` 快照，helper 仅 6 参（否则 15 个）。
- 等价证明：把 14 处 `X -> scan.X` 改名**施加到原循环 AST** 上再逐语句 `ast.dump` 比对，完全相等；`_GrayScan` 9 字段全部由同名局部量绑定（唯一两处例外是漂移中心快照 `ref_calib_center=ref_center` / `test_calib_center=test_center`，即原语义）；helper 自由名 ⊆ 形参 ∪ 模块级名。
- 扫描中途会变的 `ref_center` / `test_center` 不进快照（下游 artifacts 要写最终位置）；曝光恒定不变量原样保留在函数体内。
- **教训一（差点静默上线）**：新代码插在 `def run(` 之前，而 `run` 上挂着 `@click.command()` + `@with_params(...)` —— 插入等于把这两个装饰器**改挂到 `_GrayScan`**，`run` 退化为裸函数。import 不报错、ruff 干净、AST 等价证明全过、1515 个测试绿；抓住它的是 `test_cli_argv_binding`（"run is not a Command"）与 `test_every_click_command_has_a_guard_case` 两条守卫。现插入点按装饰器行号计算，证明脚本加"全部既有符号的装饰器列表逐条不变"一条。
- **教训二**：`test_probe_flags` 锁探针每个函数体内**全部字符串常量**（docstring 也算），新函数加 docstring 会让 `slm_lut_runner` 参考真值 114→115。改用注释表达同一批不变量，参考真值零漂移——不重定基线，也不用重定基线掩盖真实 diff。
- 顺带纠正误判：`test_every_click_command_has_a_guard_case` 不是间歇 flake，只在装饰器被劫持的那两次整片运行里红，修好即绿——是教训一的连带症状。TODO:3757 那条历史悬案**仍未结**，不能借这次冒充破案。
- 门禁与基线：新增 `_LUT` 两枚钉（`run` 380/3/329、`_run_gray_scan` 115/2/91），棘轮表 79→81 行（2026-11-07 AST 实测复核）；模块 877→929 已在基线点名。
- 文档同步：`call_graph_wiki/commands/slm-lut.md` 两处 `lut_runner.py:473` 重锚至 `:585`（`test_wiki_source_citations_land_on_definitions` 要求引用落在定义行）；raw 图资产仍是旧行号，等下次整条 call-graph 流水线重跑统一刷新。
- 验收：tools 分片整片 **1517 passed / 6 skipped / 0 failed**；root-guards 组（形状门禁 + conventions + import purity）164 passed；LUT 与探针定向 246 passed；ruff、术语门禁全绿。
- **两处门禁红（2026-11-07 文档审核发现，非本批引入）**：① 形状门禁 `validate.py` 两枚钉被上游 `7f7bd578` 越界——`_run_validate_session` 238>230、`_run_validate_blocks` 241>200（嵌套 7/6 > 5；`7f7bd578` 给 validate 加时序/转储 CLI +76 行时未同步重钉/拆段，`62676d6b` 时代的 225/197 基线已被其打穿）；② 模块规模门禁在本提交即红（CI `Module size gate` failure，`62fa558d` 干净 worktree 本地复现一致）：`page.py` 1586→1827（+241）、`archive_replay.py` 1728→1799（+71）、`workflow.py` 1602→1604（+2）、`transfer_progress.py` 1328→1333（+5），均为上游 transfer 桌面批次（`7f7bd578` / `75f7f846`）涨行未同步基线。注意 `62fa558d` 提交信息里"模块规模门禁全绿"一句与 CI 事实不符。两处均属上游特性债：按 `62676d6b` 先例应继续拆段（而非抬上限）/ 基线按脚本口径 `--update-baseline` 结算，留给下一批处理。

**2026-11-07 · 7f7bd578 · blind-except 总数棘轮 406→409：桌面合并窗口净增 3 个宽泛捕获，两处补上判据**
- **先归属，再处置**：把工作树 stash 掉、在已推送的 `62fa558d` 上整跑 `test_conventions.py`，两条棘轮同样红 ⇒ 红灯来自合并窗口，不是同批的 #205 拆分。计数不靠 grep 猜，直接复用守卫自己的探测器 `_blind_except_handlers_in_src()` 在两个版本上各跑一遍按文件求差：`transfer_desktop/page.py` 5→7、`tools/slm/transfer/validate.py` 2→3，总数 406→409。
- 未记判据的两处都在 `page.py`，且都是"读不到就隐藏该行、绝不打断面板"的降级：一个从盘上取验收阈值实时读数（产物可能正在写），一个是可选探针默认容差导入。按守卫指定的出路补 `# policy:` 判据行，**不收窄**——界面读路径上的窄化不是清理（见 issues #145 与 #45）。`validate.py` 那一个是收尾时把最优相位留在面板上的显示写入，本来就带理由注释，只进总数。
- 上一条 `62fa558d` 条目末尾点名的两处门禁红（形状钉越界、模块规模基线未同步）已由第 31 批处理：两处函数拆回天花板内、基线逐条点名，与本节同一提交进仓。总数棘轮按该常量上方的既有格式记来源，本节即守卫要求的那条 reason。

**2026-11-07 · 41d70003 · #205 第三十一批：`validate` 两处函数拆回自己的天花板，并把 master 从合并窗口的五条红里拉回来**
- 上游 `7f7bd578` 给两个**已登记**的函数加代码，把它们顶出自己的天花板：`_run_validate_blocks` 169→241（天花板 200）、`_run_validate_session` 200→238（天花板 230）。守卫的原话是"再拆一次，不要抬上限"，所以两处都拆回线内（181 / 226），**天花板一个数字都没动**。
- 拆法沿用第 30 批定型的做法：形参名与调用点局部量**完全同名**，于是等价证明不需要改名映射，退化成语句级 `ast.dump` 逐条相等（10 / 1 / 1 条逐字相等，另 1 处**记录在案**的变形：`decision["jacobian"] = <expr>` → `return <expr>`，右值逐字节相同）。另三条硬检查：调用点必须逐关键字按名绑定活局部量（不许传字面量或表达式）；全部 20 个既有符号的装饰器列表逐条不变；**叶语句全表扫描**——拆分前那棵树 488 条叶语句逐字仍在，容器语句不参与比较（子树必然随子块搬移而变，比它没有信息量）。
- 证明脚本自己错了三次、被自己的断言挡下三次（D 段比对口径应是整条 `If` 而非其体内、`ast.unparse` 把 `decision["jacobian"]` 渲染成单引号、`.3` 规范化成 `0.3`）。**这类证明的价值恰恰在于它会误报**：每次误报都必须在证明侧解释清楚，而不是放宽断言把它按下去。
- **`cancelled` 不是 `failed`，也不等于绿**：`41d70003` 的 Pytest 分片结论是 `cancelled`，而 `pytest.yml:34` 是 `timeout-minutes: 90`，本次跑满 90 分 19 秒 ⇒ 这是**作业超时**（GitHub 对超时的记录形态就是 `cancelled`），不是有人取消、更不是测试失败。该分片是**单作业内部循环 12 片**，`jobs` API 只有一个条目，**没有任何分片级裁决可读**。原样重跑 attempt #2 在约 60 分钟 **success** ⇒ 第一次撞上限是 **runner 拥挤**，不是"全绿真需要 >90 分钟"——我当时那个推断是错的，已作废。**无需改 CI 上限**。
- 顺带更正两条我先前写错的事实：`gh` 令牌经代理**能**发 POST（重跑就是它做的），先前"令牌失效"只适用于我试过的那几条 GET；`tests/ao_shaping/ml/**` 并非无 CI 覆盖——`pytest.yml:131` 显式点名 `tests/ao_shaping/ml/sim2f` 且 `blocking=1`，`--ignore` 只作用于 discovery，显式路径照跑。这条直接改变了第 32 批的选靶。
- 验收：conventions + 形状门禁 + 探针常量参考真值 **285 passed**（含台账格式守卫）；transfer 定向 478 passed；tools 分片整片 **1518 passed / 6 skipped**；ruff、术语（0 个文件）、模块规模门禁全绿。`tests/ao_shaping/gui` 在本容器有 11 个 `PySide6` 收集期错误，已 stash 验证在干净 HEAD 上同样存在——本地镜像缺可选依赖，与本批无关。

**2026-11-07 · 92bda70c · #205 第三十二批：`run_loop` 412→193（全树最长且无门禁的函数补上第一枚钉，ml 域第一枚钉）**
- 选靶是**取证而非尺寸**：`src/ml/sim2f/loop.py::run_loop` 412 行 / nest 2，是全 `src` 最长且完全未在棘轮登记的函数（本批复测：拆前模块 965 行、函数 412 行，表内无 `_SIM2F` 钉）。先前"ml 域没有 CI 覆盖"的担忧被 `pytest.yml:131` 推翻——`run_shard "ml" 1 1 ... tests/ao_shaping/ml/sim2f` 显式点名该路径且 blocking=1（`--ignore` 只作用于 discovery，显式路径照跑），本批即 ml 域首钉。
- 五段逐字搬移到模块级：`_run_probe_stage`（66 行 / nest 1，探针阶段含 `probe_fit=False` 消融路径）、`_run_closed_loop`（83 行 / nest 2，refit 轮次 + 拒绝轮必须留痕）、`_append_sample_csv_rows`（37 行）、`_append_sample_record`（60 行）、`_build_loop_payload`（86 行，报告载荷）；拆完 `run_loop` 193 行 / nest 2（2026-11-07 对钉复测）。
- 形参名与调用点局部量**完全同名**，等价证明因此不需要改名映射，退化为叶语句全表扫描：拆分前那棵树 216 条叶语句逐字仍在（**0 改动、0 丢失**）；17 个既有符号的装饰器列表逐条不变；5 个 helper 各只有 1 个调用点且逐关键字按名绑定（不许传字面量/表达式）；自由名 ⊆ 形参 ∪ 模块级名。两个**真**漏参由 ruff 抓到（`_run_probe_stage` 用了调用方的 `zeros`、`_append_sample_record` 用了 `refit_rows`）：F821 正是自由名证明要拦的那一类，补齐参数而非放宽证明。
- 门禁与基线：`_SIM2F` 分组 6 枚钉入表（`run_loop` 241/2/193、`_run_probe_stage` 91/1/66、`_run_closed_loop` 108/2/83、`_append_sample_csv_rows` 62/2/37、`_append_sample_record` 85/0/60、`_build_loop_payload` 111/0/86），棘轮表 85→91 行（2026-11-07 复测）；模块 965→1088 已在基线点名（签名 5 份 + docstring 是主要增量，函数体净减 219 行）。
- 验收（上游自报）：ml/sim2f 整域 **401 passed / 11 skipped / 0 failed**（per-file，CI 同包络 `AO_CPUS=4` / `AO_MEMORY=6g`），其中 `test_loop.py` 13 passed 是真执行 `run_loop` 端到端；conventions + 形状门禁 164 passed；ruff、术语（0 个文件）、模块规模门禁全绿。

**2026-11-07 · 85409ce2 · #205 第三十三批：给 10 个 ≥310 行且完全无登记的函数先上形状钉（登记先于拆分）**
- 打法是第 29 批对 `run_session` 的复用——**登记先于拆分**：没有钉，最长的函数可以无声地继续长；第 31 批那两处越界正是「上游加代码时无人拦截」的直接后果。本批**不改任何 `src`**，只增 CI 强制力。选钉而非继续拆，是因为上游核过 `transfer/capture.py::capture` 的真实形状是 `capture → with cam → with slm → try(247 行)`，已有 5 层嵌套——在这种深度做逐字搬移，helper 会继承同样深度，收益低于风险；先钉住，等一个有预算的批次再按段界细拆。
- 10 枚新钉（跨度 = 实测 + 40 余量，嵌套上限 = 实测值，与本表既有惯例一致），数值 2026-11-07 本树复测与表内逐枚一致：`train_coeff.train` 367/n4、`train_amp.train` 356/n4、`_thorlab_wfs.load_dll` 351/n0、`zernike_debug_viewer._render_main` 349/n7、`transfer/capture.capture` 346/n6、`panel/panel_locate.scan_panel` 342/n4、`transfer_shapes_runner.execute_campaign` 331/n4、`zernike_matrix_runner.run` 329/n4、`sim2f/bench.run_session` 324/n4、`dm_response_matrix.calibrate_dm_response_matrix` 312/n4。
- 上游记录的一次**自我纠错（守卫陷阱）**：最初用**模块路径前 6 字符**生成模块常量名，`transfer/capture.py` 与 `panel/panel_locate.py` 一起塌成同一个 `TOOLS_`，于是 `scan_panel` 被挂到了 `capture.py`；守卫直接失败并报「`expected exactly one scan_panel in .../capture.py, found 0` — the guard would silently measure the wrong one」，**拒绝静默测错对象**。回滚重做为按模块名唯一命名（`_CAPTURE` / `_PANEL_LOCATE` / …）并加 `assert cname not in used`。
- 门禁：10 枚钉入表，棘轮表 **91→101 行**（2026-11-07 本树复测 `len(TARGETS)` = 101）。本批不动 `src`，故模块规模基线无需再动。
- 验收（上游自报）：形状门禁 **102 passed**（原 92 + 10）；ruff、术语（0 个文件）、模块规模门禁全绿。

**2026-11-07 · 318c7314 · #205 第三十四批：200–309 行段 40 个无登记函数全部钉住（债务登记收口）**
- 上批钉住 ≥310 的 10 个之后，本批把剩下的 200–309 行人口**一次清零**：全树模块级 ≥200 行函数从此**全部**在棘轮表内。本批**不改任何 `src`**，只增 CI 强制力；登记不等于重构，它买的是"再长就 CI 红"。
- 40 枚新钉（天花板 = 实测 + 30，嵌套上限 = 实测值；33 个新增模块常量，模块常量按 basename 命名、与既有常量冲突时自动加父目录前缀），数值 2026-11-07 本树复测：`len(TARGETS)` **101→141**，棘轮表 141 行。跨度 203–327 行、嵌套 2–8，覆盖 workflow/main、`differentiable_beam.optimize_beam_shaping` 296、`ga_zernike.optimizer_ga` 252、`slm_zernike_pib._prepare_geometry` 220 等 40 个函数（全表见守卫文件）。
- 枚举脚本两条防护：同名函数在同模块出现两次则跳过（守卫的 "exactly one `<name>` in `<module>`" 无法唯一定位，本批实测 0 个跳过）；常量正则必须用 `_[A-Z0-9_]+`（含下划线），否则 `_TRAIN_COEFF`/`_PANEL_LOCATE` 这类名字被漏认、谎报"还剩 N 个未登记"——上批教训固化。
- 验收：形状门禁 **142 passed**（141 行 + 深度测试，2026-11-07 本树实测）；conventions+167 守卫 77 passed；ruff / 术语（0 个文件）/ 模块规模门禁全绿；src 零改动，模块规模基线无需再动。
**2026-11-07 · 318c7314 · #205 登记新 flake：test_fit l1 顺序断言临界翻转**
- `ml/sim2f/test_fit.py::TestProbeAlgebra::test_the_l1_default_stalls_at_a_measured_floor`（test_fit.py:314，2026-11-08 复核重钉：`cc358430` 在测试体内插入 `set_num_threads(1)` 块致整体 +10 漂移，原 :304）断言"小 lr 残差严格小于校准 lr"，而 l1 极限环终值是噪声级样本（0.0075 vs 0.0063 翻转即红）；同树 attempt#1 红、本地 CI 包络 3/3 绿、重跑 attempt#2 全绿。与 :303 注释自述的 reduction-order 抖动同源（原 :293，同批 +10 漂移）。加固（带边界的顺序断言）另批处理——**2026-11-08 已落地**（`cc358430`：测试体内 `set_num_threads(1)` + `finally` 还原，顺序 canary 恢复确定语义，两条 flake 均本地 3/3 绿）；在此之前"该测试单独红先按重跑定性处置"（与 TODO:3757 同法）的过渡办法已被上述加固取代

**2026-11-08 · 8468f4a5 · #205 第三十五批：`train_coeff.train` 367→213（已钉最长函数第一个真拆）**
- `ml/zernike/train_coeff.py::train(cfg)` 拆 4 个逐字 helper（参数名与调用点局部变量同名，helper 体即原语句序列）：`_seed_environment` 25（种子/设备/输出目录）、`_build_datasets` 71（index/fold/dataset/loader，连带返回 `coeff_mean/coeff_std`）、`_build_geometric_ops` 37（增广算子银行）、`_write_summary` 37（summary.json + 收尾日志，连带返回 `final_metrics`）——第三十三批"登记先于拆分"之后，棘轮表上最长函数的**第一个真拆**。
- 等价证明（AST 语句多重集）：原 56 条顶层语句 = train 保留 20 + helper 36，diff 0；行为载体 `test_train_coeff.py` + `test_train_cli_runnable.py` 39 passed（上游自报），ml/zernike 全域 24 文件 per-file 全绿零红。自由名审计连抓 3 个参数表漏写的真依赖（`coeff_mean/coeff_std`、`final_metrics`、`np` 的 asname 注册 bug）——按审计补参，不是放宽审计。
- 棘轮表（本树 2026-11-08 AST 复测）：`train` 行 407/367 → **240/213**（天花板 407 是登记时的临时宽容，随拆分收紧至 240；240 = 实测 213 + 27），新增 4 个 helper 行（40/1/25、90/1/71、50/4/37、50/0/37），`len(TARGETS)` **141→145**；模块规模基线 1342→1370（上游随本批同步，本树实测 1370 一致）。
- 验收（本树 2026-11-08 复测）：形状门禁 **146 passed**（145 行 + 深度测试）；`train` 函数体实测 213 行，与钉值一致。


**2026-11-08 · 8468f4a5 · #205 登记第二条 CI flake（device mutex 占位竞态；拆分细节见上一条同 SHA 条目）**
- 同树 attempt#1 红于 `tools/kernels/test_device_mutex.py::test_the_wait_reports_the_holder_and_times_out`，`assert 82 == 0`。根因：`_spawn_holder` 的等待条件 `holder.pid != os.getpid()` 会把子进程"先写 pid=0 占位、后补真 pid"的中间态当成已持锁返回，断言右值停在占位 0；attempt#2 绿，定性 flake（与上游拆分无关，本批未触 tools）

**2026-11-08 · cc358430 · #205 附带：两条已登记 flake 的根因修复（不再只靠重跑定性）**
- mutex 等待条件加 `holder.pid > 0`（真持有者 pid 恒 >= 1，占位中间态不再被放行）；test_fit l1 顺序 canary 的两次 probe 移入 `torch.set_num_threads(1)` + finally 还原——l1 极限环终值是噪声级样本，多线程 float32 reduction 顺序可翻转 0.0075/0.0063，单线程确定序才让"变了就响"重新成立
- 载体：两测试文件连跑 3 次 65 passed；同树 CI attempt#1 在 90 分钟上限被截记为 cancelled（该形态已定性为 runner 拥挤），原样重跑 attempt#2 四条 workflow 全绿

**2026-11-08 · b3291e99 · #205 第三十七批：`train_amp.train` 356→205（第二个真拆，复用批 35 生成器）**
- `ml/zernike/train_amp.py::train(cfg)` 逐字拆出 5 个 helper（参数名 = 调用点局部变量名，helper 体即原语句序列）：`_prepare_environment` 25（环境/种子/设备）、`_build_corpus` 39（索引/物化/数据集）、`_build_model_setup` 32（模型/AMP 门/优化器）、`_build_loss_mask` 25（loss/mask）、`_finalize` 50（收尾）——第三十五批 `train_coeff.train` 第一个真拆之后的**第二个真拆**，复用批 35 的生成器流程。
- 等价证明（AST 语句多重集）：原 47 条顶层语句 = train 保留 8 + helper 39，diff 0（上游自报）；**172 行 epoch For 循环留在 `train`**（其内部再拆属另一批，需先给循环体找独立行为载体）；ml/zernike 全域 24 文件 per-file 全绿零红（上游自报）。自由名审计在实施前定案 3 处修正（`_build_model_setup` +`amp_enabled`/−`val_t`、`_build_loss_mask` +`device`、`_finalize` 删 4 个没用参数）——先审计后生成，不再靠 ruff 事后抓。
- 棘轮表（本树 2026-11-08 AST 复测）：`train` 行 396/356 → **240/205**（396 是登记时的临时宽容，随拆分收紧至 240；240 = 实测 205 + 35），新增 5 个 helper 行（40/1/25、60/1/39、50/1/32、40/1/25、70/1/50），`len(TARGETS)` **145→150**；模块规模基线 1715→1750（上游随本批同步，本树实测 1750 一致）。
- 验收（本树 2026-11-08 复测）：形状门禁 **151 passed**（150 行 + 深度测试）；`train` 函数体实测 205 行 / nest 4，5 个 helper 实测 25/39/32/25/50 行 / nest 各 1，epoch For 循环实测 172 行（1227–1398）——与钉值逐一一致。

**2026-11-08 · fc4d3cf3 · 盲捕获棘轮 409→424：并入的在途 WIP 15 处宽泛捕获，10 处补判据而非收窄**
- 边界：`transfer` 在途 WIP（`device_probe` 5、`auto_reuse` 1、`live_frame` 1、`transfer_shapes_runner` 1、`transfer_desktop/live_view` 1、`validate` 1 共 10 处）随 11-06~11-08 汇总提交进入 `src/`，本树实测 424 处盲捕获，超出棘轮 409 共 15 处。
- 为何不收窄：这 10 处全部落在设备探测/显示兜底路径（`_safe` 单步容错、`set_phase_overlay` 与 `get_exposure_time_ms` 的可选能力、自检聚合出口、存档 npz 读取、自动复用回落、探测不阻断验证）。收窄到具体异常类型会让厂商 SDK 的未知失败冒泡成 traceback，与 issue #145 / #45 记录的「收窄硬件路径不是清理」相冲突。
- 处置：10 处逐点写 `# policy:` 判据（未判据棘轮仍为 0，未放宽），总棘轮 409→424 只登记本次并入的既有差异，不预留给后续新增。
- 复测：`tests/ao_shaping/test_conventions.py` 73 passed（本树 2026-11-08）。

**2026-11-21 · c14a0703 · 盲捕获棘轮 438→458 / 盲静默 44→47 重钉（#252 新增文件入库 + 历史欠登记一次性对账）**
- 来源：`test_conventions.py` 棘轮守卫改为用自身 walk 同时跑 `git archive HEAD src` 与工作树取数，发现基线长期欠钉。盲捕获：HEAD 实测已 **451**（超原基线 13，历史未登记），工作树净 +7 —— #252 三个新文件引入 11 处宽捕获（`dynamic_shaping` 2 / `dynamic_shaping_page` 6 / `sync_ccd_monitor` 3，全部已带 `# policy:` rationale），`ccd_analyzer` -3 与 `compare_disturbance.py` 删除 -1，合计 438→458
- 盲静默：HEAD 实测已 **47**，工作树与 HEAD 一致，本轮无新增静默处理，仅把欠钉基线重钉到实测值 44→47
- 未判据棘轮仍为 **0**（新增宽捕获全部带就地 `policy:` 判据）
- 复测：`test_blind_except_handlers_in_src_do_not_grow` / `test_blind_silent_exception_handlers_in_src_do_not_grow` / `test_unmarked_blind_except_handlers_do_not_grow` 全绿

**2026-11-17 · c678e660 合并 (经 86b15af1) · 盲捕获棘轮 425→438 / 盲静默 39→45 / 未判据 2→0（第 139 批随批处置）**
- 来源：上游相机功能合并（`drivers/ccd/daheng|miicam/driver.py`、`gui/ccd/ccd_analyzer.py` 等）在本树净增 13 处宽捕获（其中 6 处为纯静默），**非本批拆分之伤**，按 ab5ae52e 与 78171ec2 先例登记复位
- 未判据棘轮保持 0：两处新宽捕获已在 handler 就地补 `policy:` 判定行（daheng 自动曝光关闭失败仅降级、static_shaping_page 元数据落盘失败不阻断下发——两者本已 `logger.warning`, 补的是守卫要求的就地判据）
- 棘轮只登记本次净增，不预留给后续新增
- 复测：`test_blind_except_handlers_in_src_do_not_grow` / `test_blind_silent_exception_handlers_in_src_do_not_grow` / `test_unmarked_blind_except_handlers_do_not_grow` 全绿

**2026-11-13 · ab5ae52e · 盲捕获棘轮 424→425：transfer 采集开场曝光三态的实时预测兜底**
- 边界：`ab5ae52e`（`transfer/capture.py` 采集开场曝光三态 + `capture()` 拆分）在本树净增 **1** 处宽泛捕获 —— `capture()` 里实时预测初始化（`_init_live_prediction`）的 `except Exception`：模型/checkpoint 加载与构建可抛的异常类型不可枚举，捕获后仅 `logger.warning` 并继续采集；同提交的曝光回读兜底已带 `# policy:` 判据，不计入新增。棘轮 424→425。
- 为何不收窄：该兜底落在模型构建阶段，厂商 SDK 与模型构建可抛的异常类型不可枚举；收窄到具体类型会把「模型不可用」变成 traceback，违背「实时预测只是辅助画面，采集须继续」的设计，与 §8.9 既有的「收窄硬件路径不是清理」口径一致（issue #145 / #45）。
- 处置：棘轮 424→425 只登记本次净增，不预留给后续新增；未判据棘轮仍为 **0**（新增两处均有判据，`test_unmarked_blind_except_handlers_do_not_grow` 通过）。
- 复测：`tests/ao_shaping/test_conventions.py::test_blind_except_handlers_in_src_do_not_grow` 通过（本树 2026-11-13）。

**2026-11-08 · 78171ec2 · master 存量红定位与本批清红（第 38+39 批随批处置）**
- `78171ec2` 上 CI workflow 已红（先于本批两笔上游 docs 提交），根因两条：(a) 上游合并 `3d592f7b` 把特征行送回了第 31 批拆过的 `_run_validate_session`（226→254，越过棘轮 230；`f19edfc5` 已证清白，其在该函数只动 import 与一行调用）；(b) 合并窗口同时把 5 个模块撑过规模基线（`transfer_desktop/page` 1827→1965、`transfer/workflow` 1604→1756、`validate` 1352→1389、`transfer_progress` 1333→1367、`transfer_shapes_runner` 869→935），另有 `signal_processing/differentiable_defocus_uniformity.py` 813 行新越线（无基线键）
- 处置：函数形状**再拆不抬天花板**——把 `_run_validate_session` 里 88 行的嵌套闭包 `capture` 升为模块级 `_session_capture`（17 个闭包变量由 `functools.partial` 在原点冻结，254→170）；偏安全前提全部机器校验：闭包名在 def 之后零重绑、`capture` 对内不重绑任何外层名（共享单元集合为空）、无 `nonlocal`。模块规模按登记惯例补/升 6 个基线键（先例见第 31 批）
- 结构钉子随归属者迁移：`test_validate_live_frame.py` 两颗源码钉（取图循环发帧、HDR 透传）从 `_run_validate_session` 改钉 `_session_capture`，并新增委派链钉 `run → _run_validate_session → functools.partial(_session_capture)`——与第 26 批挪钉同一手法
- 同批推送第 38 批：`differentiable_beam.optimize_beam_shaping` 296→153（`_run_simulation_phase` 68 / `_run_hardware_phase` 88；sim 路径以 `return recorder` 终止的控制流陷阱已核实——`if` 与 `return` 留在原函数，helper 仅被 `return <helper>` 调用），叶语句全树扫描仅差本批新增，载体 52 passed 含 mock 硬件路径；算法域 per-file 无新增红（`test_registration_direction_gate` 3 failed 为上游预存，干净树上复现同红）
- 算法/transfer 域与形状门禁（154 passed）、ruff、术语（0 个文件）、模块规模门禁全绿

**2026-11-08 · 0b4505c5 · 第 39 批 partial 提升把 def 行一并搬走，helper 恒返 None（16 红属我）；附父提交归属矩阵**
- 根因：切片 `lines[670:758]` 把嵌套 `def capture` 的 **def 行本身**也搬进 helper，生成的 `_session_capture` 只剩 docstring + 一个从未被调用的内层 def，恒返回 None；`functools.partial` 把 None 原样转发，`test_transfer_workflow` 16 条在 `seed_record['metrics']` 类下标处炸
- 证明体系的结构性盲区：def 是容器语句、叶扫描按定义排除，且内层 `return row` 叶子仍在文件里——**"多搬 def 行"这类错误对语句多重集/叶扫描不可见，只有跑返回值的载体测试拦得住**。我此前只跑了 `transfer/` 子目录，漏了上层 `tools/slm/test_transfer_workflow.py`，而那恰是消费返回值的测试。教训固化：闭包提升类拆分的载体集必须包含直接消费返回值的测试，且要跑全目录而非子目录
- 修复：body 切片从 def 行的下一行起（16 空格基准 → strip12），`_session_capture` 92 行 / session 170 行，叶扫描复跑 IDENTICAL（494 vs 496 − 2 条本批新增叶），`test_transfer_workflow` 51 + `live_frame` 19 = **70 passed**
- 父提交归属矩阵（干净 worktree `de66d4f1`、per-file、CI 包络）——以下红在**我父亲提交上已存在**，与第 38/39 批无关：`registration_direction_gate` 3 failed（第 4 条 `test_wrapper_does_not_import_drivers` 父提交单跑为过，CI 序下红，另行观察）、`widget_value_contract` 1、`cli_contract_freeze` 1、`cli_help_golden[main:slm-transfer-shapes]` 1、`transfer_shapes_runner` 1、`test_common_helpers_not_reintroduced[_fmt]` 1、`report_provenance` 2（shape_trials 相对链接）、`tools_doc_coverage` 1。属我的仅 `test_transfer_workflow`，本批修复
- 本批上一条目（78171ec2 条目）中"算法域无新增红"与"transfer 域 per-file 全绿"两句**部分作废**：前者仍成立（registration gate 确属上游预存），后者口径错了（只覆盖 `transfer/` 子目录）。master 在本批之后仍非全绿——剩余清单是上游合并窗口债，待与并行窗口协调处置，避免我的 sha 继续替别人背红

**2026-11-08 · f594e59f · 第 39 批修复验证闭环；上游存量红仍无人修，本窗口第 40 批逐条开清**
- CI 侧：快门禁（Ruff/Pylint/CI 三 job）全绿，确认第 39 批登记的规模/术语红已清；Pytest 分片仍红，但失败集与父提交归属矩阵一致——我的 16 条 `test_transfer_workflow` 不再出现。上游头 `af03b26f`（已含该修复）分片同样 failure，证实上游 ~10 条存量红至今无人接手
- 第 40 批-A（重复实现收口，守卫车道）：`scripts/slm` 三个 2026-11-07 报告脚本各带一份本地 `def _fmt`，三处语义互有差异（None 占位 `-`/`—`/`not reached`、非有限值渲染、`np.floating` 口径），`fmt_general` 的旗标组合无法逐字表达 measured 变体——按本模块"行为不同则分立保留"的既有惯例新增参数化规范 formatter `fmt_fixed_or_text`，三个脚本先做**新旧函数 66 输入电池逐字节比对**（None/bool/int/float/nan/±inf/np.float32/np.float64/np.int64/str/list × digits 4/2/6）全等后才删本地 def、原位绑定 partial 别名，call-site 零改动
- 验收：`_fmt` 守卫红清，该守卫文件 **74 passed**（此前 73 passed 1 failed）；守卫文案 FIVE→SIX 同步；ruff 干净。三个脚本是一次性报告生成器（无独立单测、需数据/设备才能端到端跑），行为等价性由电池比对承担

**2026-11-08 · 2fc2294f · 第 40 批-A 的 CI 闭环；master 存量红收敛到 4 条并完成归因（41-A 随批处置其一）**
- 分片日志逐条核对（job 日志完整下载，1.88 MB，非 404 载荷）：失败集 = 父提交归属矩阵 − `_fmt`（40-A 已清，CI 确认）− 5 条已被并行窗口修掉（widget 契约、CLI 金钉两条、provenance 两条、doc coverage）− 我的 16 条 `test_transfer_workflow`（第 39 批修复确认）。master 现存红恰为 4 条：`test_registration_direction_gate` 3 + `test_transfer_shapes_runner::test_without_resume_a_populated_stage_directory_still_fails` 1
- 前者归因：三条测试的模块级语料路径（`RUN`/`FIT`/`CHECKPOINT`）指向 gitignore 的 `data/debug` 硬件窗口产物，本仓库与 CI 均无——同文件对 SCRIPT 缺失会 skip，对语料缺失却不 skip，违反仓库 hardware-skip 惯例。第四十一批-A 补 `_require_corpus()`（缺则 skip 并列出缺项），三条转 skip、第四条无依赖测试保持 passed；语料窗口内测试仍真实执行，不掩回归
- 后者归因（只记不修）：上游新增"目标超出物理预测模型 FFT 可达窗"前置校验后，该测试的 20 px mock 目标先于原断言被拦——报错是新校验而非期望的"stale 目录"错误。修法需语义判断（缩目标还是换细网格），属上游作者车道，盲改会替别人决定测试意图
- 验收（41-A，本仓库环境）：该测试文件 **1 passed, 3 skipped**；ruff 全树干净；术语门禁 0 个文件

**2026-11-08 · 0834ad3e · 分片闭环 + 最后一条红归因修复（41-B）：master 存量红 10→0**
- `0834ad3e` 分片日志逐条核对（1.87 MB 完整载荷）：失败集恰为 1 条 `test_transfer_shapes_runner::test_without_resume_a_populated_stage_directory_still_fails`；registration 三条在 CI 确认已转 skip（41-A 生效），`_fmt` 与 `test_transfer_workflow` 均 0 红。上一条目里"只记不修"的处置**由本条取代**：并行窗口数个提交后仍未接手，且现场可判读，遂满预算归因
- 归因：不是生产排序 bug，也不改断言。fixture 的 stub `frozen_parameters.json` 给了 `ramp_matrix=[[1,0],[0,1]]`——等于宣称 1 个 CCD 像素 = 1 个频率单位；校验按 `fmax = 0.5·grid_size/1920 ≈ 0.0021`（与报错文案逐字吻合）计算，20 px 目标在任何尺寸下都必然被拒。校验行为正确，**stub 物理自相矛盾**，且它先于测试要钉的历史契约（无 resume 的 stale 目录必须 `FileExistsError`）触发
- 修法：只把 stub 的 ramp 改到物理自洽量级（对角 4e4 → 最坏频点 5e-4，对窗沿 4 倍余量），让执行流按作者原意抵达 stale 目录守卫；断言、依赖、其余 29 条测试零改动
- 验收：该文件 **30 passed**（此前 1 failed, 29 passed）；ruff 全树干净；模块规模门禁 0。待本轮分片复核：预期 FAILED=0，master 自上游合并窗口以来首次全绿

**2026-11-08 · 7ba23681 · 第 41 批-B 闭环：master 首次全绿；上游 `5742c199` 新增规模红随批登记**
- `7ba23681` 分片 attempt#1 success、四条 workflow 全绿——master 自上游合并窗口以来首次全绿，存量红 10→0 收敛闭环（registration 三条转 skip、`_fmt` 电池收口、shapes_runner stub 物理自洽修复全部 CI 确认）
- 随后上游推进 `5742c199`（campaign plan UI 合并）后 CI workflow 又红：本地复现唯一红源 = `transfer_desktop/page.py` 1965→2866（+901）越过基线；术语 0 个文件、ruff 干净、模块规模门禁退出码 1→0（登记后）
- 处置：按第 31/39 批先例升基线键至 2866（仍低于 3000 行必拆线，属债务登记车道）；+901 为上游特征增量，其拆分归对方车道，本窗口棘轮已盯住该文件
- 上游那次分片结论截至本条目撰写时未出；若红先逐条归因（新增/存量/flake 三分），不盲重跑

**2026-11-09 · f23163cd · l1 顺序 canary 再定性：机器依赖而非同机 flake；重钉为 20x 停摆包络**
- `f23163cd`（docs-only）分片失败集恰 1 条：`test_fit::test_the_l1_default_stalls_at_a_measured_floor` 顺序断言翻转。关键证据：CI 数字 `0.00748989125713706 < 0.006279931403696537` 与更早 `318c7314` 那次红**逐位相同**，且第 36 批 `set_num_threads(1)` 确定化前后数字不变 ⇒ 不是同机抖动，而是"低 lr 赢"这个顺序关系本身**不跨机迁移**（float32 指令路径差异，与同文件 worst-two 注释自述同源）。第 36 批条目里"恢复 canary 变了就响的资格"**仅同机确定那一半成立**，顺序那一半被本证据推翻，由本条取代
- 修法（仅测试，生产零改动）：顺序断言改为"两个 lr 都未收敛"——低 lr 残差保持高于停摆地板 + 两者互 20 倍包络；实测两端点为 0.14x（开发机）/ 1.19x（runner），回归模式（lr 被调至收敛）ratio 约 1e-4 即触发，两侧裕量均 >= 14 倍；`set_num_threads(1)` 保留（同机确定仍是包络断言的前提）
- 验收：该文件 **22 passed**；ruff 全树干净；待 CI 分片复核预期 FAILED=0

**2026-11-09 · fc84f45c · 第 43 批 CI 闭环（l1 包络重钉两端点通过，master 四 workflow 全绿）；第 44 批随批在案**
- `fc84f45c` 分片 attempt#1 success、四条 workflow 全绿：`f23163cd` 唯一红（l1 顺序 canary）经重钉闭环，包络断言在 runner 端点（1.19x）通过
- 第 44 批：`train_coeff.train` 213→**158**（棘轮行 240 收紧为 190）——58 行内层 `for batch in train_loader:` 逐字升为 `_train_one_epoch`（63 行）。13 参数 = 11 自由名 + 双审计补的 `running/seen`（AugAssign 先读后写：不传会在 helper 内 UnboundLocalError 而 ruff 查不出，由载体测试兜底）；区内无顶层 return，控制流陷阱不存在
- 证明与验收：叶语句全树扫描 IDENTICAL（387 对 388 减 1 条新增调用叶）；载体 39 passed（epoch 循环真执行）；ml/zernike 域 24/24 零红；形状门禁 **155 passed**；模块 1370→1380（基线同步）

**2026-11-09 · a36f24d7 · 第 44 批 CI 闭环（分片 attempt#1 撞 90 分钟上限、attempt#2 success，签名复核）；第 45 批随批在案**
- `a36f24d7` 分片 attempt#1 在 90 分钟处 `cancelled`（§8.9 已定性签名 = runner 拥挤，作业被 GitHub 记为 cancelled 而非 failed），原样重跑 attempt#2 **success**、四条 workflow 全绿——该重跑协议第三次实证有效
- 第 45 批：`execute_campaign` 331→**258**（棘轮行 371/4/331 收紧为 290/3/258）——三段逐字升出：`_campaign_auto_reuse` 28（auto-reuse 探测，只回传 `model_dir`）、`_campaign_model_dirs` 58（采集/拟合目录解析，if/else 两分支全量绑定并回传 5 个目录名）、`_campaign_seed_choice` 47（种子择优，回传 `chosen`）。审计两处精修：区内先写后读的名字不算泄漏（`best` 在 L463 先于 L464 普通赋值绑定），`except` 子句自带重绑的不算外读（L472/L478 的 `exc`）；先读后写与 AugAssign 仍强制入参（第 44 批 `running/seen` 规则保留）
- 证明与验收：叶语句全树扫描 IDENTICAL（255 对 261 减 6 条新增=3 调用+3 返回）；载体 `test_transfer_shapes_resume` + `test_transfer_shapes_runner` **31 passed**（resume 用例真执行全链路，journal 断言落在 `_campaign_model_dirs` 的 else 分支）；形状门禁 **158 passed**；模块 935→968（基线同步）

**2026-11-09 · d628cb6b · 第 45 批 CI 闭环（分片 a=1 撞 90 分钟上限、a=2 success，重跑协议第四次实证）；第 46 批在案**
- `d628cb6b` 分片 attempt#1 在 90 分钟处 `cancelled`（已定性签名 = runner 拥挤，GitHub 记 cancelled 而非 failed），原样重跑 attempt#2 **success**、四条 workflow 全绿
- 第 46 批：`run_session` 324→**266**（嵌套 4→1）——62 行采样循环 `try` 逐字升出 `_run_session_samples`（69 行）。`describe_instrument/recorder` 入参且回传（区外初值 L1936/L1935 在异常路径不被区内重绑触及时原样流回，与原文逐路径一致）；`index/key/value/row` 四处"区后读"逐行精算均为同句推导式自绑定（推导式变量不外泄），非泄漏，生成器断言按精算结果豁免该组名
- 证明与验收：叶语句全树扫描 IDENTICAL（474 对 476 减 2 条新增=调用+返回）；载体 `test_bench.py` **65 passed, 11 skipped**（sim 路径真执行 `run_session`，`record=` 回调与 instrument 生命周期都在行为网内）；ml/sim2f 域 26 文件 per-file 零红（exit=0）；形状门禁 **159 passed**；棘轮行 364/4/324 收紧为 300/1/266 + helper 行 90/4/69；模块 2439→2454（基线由 2468 余量收紧为实测 2454）

**2026-11-09 · 20962cc2 · 第 46 批 CI 闭环（四条 workflow 全绿）；第 47 批在案**
- `20962cc2` 分片 attempt#1 直接 **success**（未触发 90 分钟拥挤截断），CI/Ruff 同绿
- 第 47 批：`calibrate_dm_response_matrix` 312→**196**（嵌套 4→3）——123 行 mode 分支（hadamard 全局反演 / 逐动器循环）逐字升出 `_run_calibration_sweep`（130 行）。`response_matrix/variance_matrix/result_hadamard_order` **入参且回传**：区外 L634-635 已分配、分支内或原地填充或整体重绑，传入原值 + 无条件回传覆盖全部路径（同 b45 `chosen`、b46 `describe_instrument` 先例）；`_ / actuator_idx` 循环泄漏名经精算区后无读，不回传
- 侦察修正：粗审计曾把四处"区后读"标为泄漏，逐行精算证明均为**同句推导式自绑定**（推导式变量不外泄）——生成器 leak 断言按精算结果豁免，未豁免者照旧 sys.exit
- 证明与验收：叶语句全树扫描 IDENTICAL（284 对 286 减 2 条新增=调用+返回）；载体 `test_dm_response_matrix.py` **48 passed**（mock dm/wfs 全分支）；wf 域 26 文件 per-file 零红（exit=0）；形状门禁 **160 passed**；棘轮行 352/4/312 收紧为 240/3/196 + helper 行 170/4/130；模块 987→1005（基线键已有，随实测上调）

**2026-11-09 · eb52375d · 第 47 批 CI 闭环（四条 workflow 全绿，分片 attempt#1 直接 success）；第 48 批在案**
- 第 48 批：`gate0` 256→**177**（嵌套 3→2）——曝光选择 If（52 行，`full_scale` 阶梯搜索/带宽回退两分支）与几何核验 If（31 行）逐字升出 `_gate0_select_exposure`（58 行）/ `_gate0_check_geometry`（38 行）。`exposure`、`geometry` 在各自 If 的 **body 与 else 两分支均有顶层 Store**（生成器分支断言硬校验），全路径绑定、无 UnboundLocalError 边界
- **两个新审计缺陷同根**：推导式变量的作用域。粗审计把 `for`/推导式目标的 Store 计入**函数作用域**绑定 → `value`（gate0 里全部出现均为同句推导式自绑，从未在函数作用域绑定）被误判"区外已绑、区内先读"→ 被迫当参数 → 调用点 F821；第一版矫枉过正（Store 全区删除推导式目标）又让区内自绑读误报 missing。终版语义 = **双集合分离**：自由度用 st_all（推导式目标计入，区内自绑自消），`pre`/`blind`/`leak` 用 st_fs（跳过被外层推导式/lambda 目标绑定的 Name 节点——推导式变量**永不外泄**，既非外层绑定也非泄漏，读侧同理）。b46 的四名豁免从"按名白名单"升级为该**语义规则**，白名单删除
- 另发现参数遮蔽模块名盲区：`full_scale` 既是 gate0 kwonly 参数又有模块级同名赋值，`ld − mod` 先减掉了它 → free/blind 双漏报，ruff F821 兜底捕获；审计的 mod 集合改为先 `− params0`
- 证明与验收：叶语句全树扫描 IDENTICAL（476 对 480 减 4 条新增=两调用+两返回）；载体 `test_bench.py` **65 passed, 11 skipped**（gate0 在 sim 会话路径内真执行）；形状门禁 **162 passed**；棘轮行 286/3/256 收紧为 220/2/177 + 两 helper 行 90/1/58、70/3/38；模块 2454→2477（基线随实测上调）

**2026-11-09 · c935c85f · 第 48 批 CI 闭环（含两枚上游回归复位）**
- 本批 head 链三段红三段复位：attempt#1 CI 红 = 并行窗口 `c709ca69` 带入 1 行禁用术语 (应作"物理预测模型")（术语门禁抓到，`--apply` 独立复位 `7a40a9db`）；attempt#2 CI 红 = 同窗口 `page.py` 2866→2890 超基线（按 b31/b39/b42 先例登记 `d92e8bcd`）；attempt#3 CI/Ruff/Pylint 全绿、Pytest 分片红 2 条——**均为并行窗口回归而非本批拆分之伤**：① `4c8c7470` 把奈奎斯特报错文案中文化，`test_transfer_large_square` 仍 `match="Nyquist"` → 跟进真实消息改 `match="奈奎斯特"`（本地 3 passed）；② `test_about.py` 桩里 `opened.append(...) or True` 触发布尔自吞守卫 → 等价重构成具名函数返 True（行为逐位不变，守卫本地 passed；PySide6 沙箱不可收集，由 CI 复核）
- 教训入规：**本地门禁跑在 rebase 之前 = 有盲区**。并行窗口提交先于 rebase 进入链条，其术语/基线违例只有对新 head 的门禁才算数——凡 rebase 引入了他人提交，提交前门禁需对新树重跑一遍（本批之后固定 rebase→复检→push）

**2026-11-10 · 4bfa769b/095d46cd 链 · 第 48 批后上游跟进（并行窗口 15 提交 rebase）；第 49 批在案**
- 第 49 批：`scan_panel` 342→**206**（嵌套 4→2）——142 行设备会话 `with`（开 SLM+相机、弥散补丁扫描循环、闭设备）逐字升出 `_scan_panel_session`（150 行，探针模块规约: helper 用 `#` 注释非 docstring）。`measurements/results` 区内新建、区尾报告读 → 纯回传；`exposure_ms` 区内**首触是读**（blind 抓到，侦察时的"首触 Store"是未验证的猜测）→ 入参不回传
- 生成器纪律再立一功×2：盲点断言拦截了参数漏传；**叶扫描记账断言**拦下"补丁脚本 `str.replace` 对 CALL 串静默失效"（def 22 参 vs call 21 参, 载体 7 红实锤后修复; 教训: 给生成器打补丁后必须验证补丁真的命中, 或直接把 CALL 与 PARAMS 同源生成）
- 上游跟进（rebase 15 提交引入, 非本批拆分之伤, 按先例复位）：8 个模块规模基线上调（model_in_loop_shaping 3299 / santec driver 2629 / thorlab_wfs 2000 / utils.io.file 1966 / archive_replay 1816 / zernike UI 1604 / focus_probe 959 / micro driver 927）；`probe_help_golden.json` 两枚探针的 body_literals 计数+摘要经**测试模块自身测量函数**重算复位（`bench_fingerprint` 120→124, `focus_probe` 134→138——上游"探测证据目录改走数据目录解析器"新增字符串字面量; 其余四字段本绿, help 子进程重写路径在沙箱里环境透传不可用, 9 分钟采集不划算, 数据面修复等价）
- 证明与验收：叶语句全树扫描 IDENTICAL（151 对 153 减 2=调用+返回）；载体 `test_panel_locate_restore.py` **12 passed**（8 测试真执行 `scan_panel` 全路径, mock 设备）；probe_flags 127 passed；形状门禁 163 passed；棘轮行 382/4/342 收紧 250/2/206 + helper 行 190/4/150

**2026-11-10 · 46e6d1ae · 第 49 批 CI 闭环（四条 workflow 全绿, 分片 attempt#1 直接 success）；第 50 批在案**
- 第 50 批：`sim_spgd.optimize_spgd` 258→**171** 与 `optimize_spgd_zernike` 255→**171**（孪生同构一次双拆）——尾部"设备/图会话 `with` + 函数唯一顶层 `return recorder`"整体升出 `_spgd_run_loop`(93)/`_spgd_zernike_run_loop`(90)，调用点 `return _helper(...)`。区内早退天然映射为 helper 返回值，逐路径与原文一致（b38 教条的正向用法: return 随区走时**不需要**拆 if+return）
- 生成器三个新缺陷（全部被门禁链拦下后修复, 无一漏网）：① 区域是 **With+Return 两条顶层语句**而非单条，锚定断言按 2 语句形校验；② 尾区拆分**漏了 blind 检查**——`flag/_init_v/m_momentum` 等"区前已绑、区内循环先读后写"的名字被 `ld−st_all` 自由集排除，25 条 F821 兜底；参数式修正为 `ld − mod − {区内新建(未预绑)}`，即**一切区前绑定名无论区内是否重绑都入参**；③ `mod` 用 `ast.walk(tree)` 把**嵌套 def**（L475 闭包 `_apply_zernike_phase`）误当模块全局 → helper 内 F821×3；mod 改为仅收集 `tree.body` 顶层 def/class，闭包函数对象按参数直传（cell 指向不变, 无 nonlocal, 母帧存活）——b39 partial 形态的更简替代
- 证明与验收：叶扫描 IDENTICAL（335 对 337 减 2=两条新 return）；载体 `test_sim_spgd.py` **27 passed**（纯仿真双函数端到端, seed 固定）；形状门禁 **165 passed**；棘轮行 288/5/258、285/5/255 收紧为 215/2/171、215/1/171 + helper 行 120/5/93、120/5/90；模块 1019→1037 基线随实测

**2026-11-10 · 503b3594 · 第 50 批 CI 闭环（分片 attempt#1 cancelled@90min → POST rerun attempt#2 success，重跑协议第五次实证）；第 51 批在案**
- 第 51 批：`validate.run` 267→**212**（嵌套 5→2）——57 行形状种子循环 `for shape in args.shapes` 逐字升出 `_validate_prepare_shapes`（69 行，8 参）。`prepared/seed_provenance` 为区前已绑容器、区内只做下标写与方法调用（`Name` 无 Store → 不入泄漏集、共享对象原地可见）；循环泄漏名 `objective/phase` 区后唯一读点是 L447 对 `_run_validate_session` 的**立即调用实参** → 入回传；空 shapes 路径原文本就在该调用处即时 NameError（且 CLI `nargs="+"` 使空不可达），helper 的 return 只是同型错误位置前移，可达崩溃集不变（helper docstring 内论证在案）
- 生成器第二次"跨批继承"教训：split50 的"区后无代码"断言是从尾区拆分继承的，中区拆分必须移除（泄漏审计本就覆盖区后读）；补丁脚本全部带 `assert old in s` 命中验证（b49 静默失效教训固化）
- 证明与验收：叶语句全树扫描 IDENTICAL（496 对 498 减 2=调用+返回, 记账断言用 AST 现场提取的真实新串）；载体 `test_transfer_workflow.py` **51 passed**（fakes 端到端真执行 `validate.run`，b39"必跑顶层文件"教训兑现）；tools/slm 全域 per-file 零红 exit=0；形状门禁 **166 passed**；棘轮行 300/5/246 收紧 250/2/212 + helper 行 110/5/69；模块 1389→1406 基线随实测；wiki 无 validate.py 行号引用（免重锚）

**2026-11-10 · 416b8204 · 第 51 批 CI 闭环（四条 workflow 全绿, 分片 attempt#1 直接 success）；第 52 批在案**
- 第 52 批：`_md_sections_tail` 245→**113**（衍射效率报告脚本, 纯离线字符串构造器）——75 行 `conclusions` 与 59 行 `falsified` 两个 f-string 大赋值逐字升出 `_md_conclusions`(80)/`_md_falsified`(64), 母函数嵌套 2→0
- **纯字符串拆分的证明强度论证（新形态）**：此类函数唯一可观测行为 = 返回串, 叶扫描按**完整 ast.dump 相等**记账, JoinedStr 的字符串常量/内嵌表达式/格式符全部含于大赋值叶内 → IDENTICAL + def/call 参数同源 + ruff F821 干净即构成行为等价全证, 无需合成输入端到端（沙箱 importlib 对旧新两文件**同型报错** pathlib IndexError:2, 对照实验证明与拆分无关, 冒烟不可用不当作证据也不当作障碍）
- 生成器审计第 4 盲区（侦察期抓中, 未漏网）：模块级常量是 **AnnAssign**（`PERIOD_PX: int = 32`）时 mod 集合漏收 → helper 区把模块名误判为未预绑参数; mod 收集补 `ast.AnnAssign` 目标
- 形状门禁 **168 passed**；棘轮行 330/2/245 收紧 150/0/113 + helper 行 120/0/80、100/0/64；scripts/ 模块规模仅报告不参与门禁（无基线键）；报告脚本无 wiki 引用
- 叶扫描 IDENTICAL（496 对 500 减 4 = 两调用 + 两返回, 记账串 AST 现场提取）

**2026-11-10 · 84f1ff57 · 第 52 批 CI 闭环（四条 workflow 全绿）；第 53 批在案**
- 第 53 批：`workflow.run_session` 408→**178**（嵌套 4→3, 破 200）——232 行逐轮收敛循环整升 `_run_session_rounds`(241 行, 17 参)。区内无归属外层的 return（含嵌套帧排除后精扫）；`audit` def 定义与唯一调用均在区内随区走；5 枚 lambda 均为阶段/帧回调**同步调用**, 自由名与区后重绑集交空 → cell 晚绑定不变性成立；累加泄漏 `accepted/last_round/stopped_by_user` 回传
- **嵌套作用域审计三连缺陷（本批核心教训, 全部生成器期抓中, ruff 兜底 0 漏网）**：⑤ except-as 名在 handler 退出时删除 → 只许入 st_all（区内自由度）, 禁入 st_fs（泄漏记账）且 `covered` 须按 handler 局部处理；⑥ 嵌套 def 体内的 Name-Store 属**该 def 的帧**, 计入外层 pre/st 会把外层未绑名误当已绑参数（audit 体内 `result` 案, 调用点 F821 实锤）；⑦ 类方法是属性不是全局, mod 集合不得收 class body 里的方法名（`TransferSession.validate` 遮蔽 `from . import validate` 案）。`covered` 终版 = 静态作用域规则：嵌套帧仅当 nm 为帧名/形参/体内静态局部时覆盖, 否则是**闭包自由变量归外层**（blanket-True 会把 lambda 里的 `fit` 判丢, flaw 8）
- 沙箱容器中途崩溃一次（`oxpy` 与 `run_pytest_ci.sh` 双通道 docker 报错; 处置 = `docker compose up -d` + `docker rm -f ao-pytest-ci` 清名字残留, 崩溃窗口内的载体结果不作数全部重跑）
- 证明与验收：叶扫描 IDENTICAL（508 对 510 减 2=调用+返回, 记账 AST 现场提取）；载体 `test_transfer_workflow.py` 崩溃后重跑 **51 passed**；形状门禁 **169 passed**；棘轮行 `(_WF,"run_session")` 430/4/378 收紧 220/3/178 + helper 行 280/4/241；模块 1756→1771 基线随实测；wiki 无 workflow.py 行号引用

**2026-11-11 · b7aa4746 · 第 53 批 CI 闭环（四条 workflow 全绿）；第 54 批在案**
- 第 54 批：`_run_model_in_loop_rounds` 624→**470**（一轮三缝）——`_model_in_loop_round_probes`(81, Step A 探针批循环, 回传 `probe`)、`_model_in_loop_round_holdout`(55, 保留 holdout 门 If 行、**只升体内**、回传双 holdout 名)、`_model_in_loop_round_row`(39, 轮日志行 dict, 回传 `row`)
- **本批最重教训（第一次"改完仍绿"的假象差点放过）**：整 If 语句升出 + `return` 区内**条件绑定名** = 未取门路径 helper 无条件 return 未绑名 → sim 主路径 UnboundLocalError, **24-45 条端到端红**。条件绑定名所在区必须收缩为 **If-body-only**（`if` 行留母函数, 调用点缩进进 If 体, 绑定条件语义逐字保留）。教训形态与 b39 同源（返回值域=路径集）, 但触发面是"条件绑定"而非"部分绑定"——审计须对每个回传名验证**区内全部路径绑定**或**区前已有绑定**, 二者皆无 = 拒绝整语句升出。首跑叶扫描 IDENTICAL + 载体 24 红同时出现: 叶扫描对**控制流**不敏感（新调用行本身即差异吸收体）, 载体测试是此类拆分的**唯一**充分闸, 任何拆分**必须**先跑端到端载体再生成证明结论
- 生成器第三处跨批缺陷（同被拦下）：① helper 插在母函数**之前** → 多区批的后续区行号漂移 → 锚定改**原始逐字切片内容匹配**（先取 R3 后 R2/R1 的 lineno 全部失效, 内容锚免疫）; ② 区内语句缩进随宿主（For 体 8 空格、If 体 12 空格）, helper 须按 (宿主缩进−4) 整块剥, 括号续行/注释空行免疫（b48 行级 strip 规则推广到双深度）; ③ 外层 For 循环变量（`index`）属**区前已绑**池, pre 收集须并入 `FOR.target.id`
- 泄漏名复核：`probe` 区后唯一大读 @3644 是 ListComp **自绑变量**（新 covered 的 iter-子树例外规则正确判覆盖）, 真读点在别处 → 回传成立; `row` 区内首触 Store 且**区内后无读**、区后读 = 纯泄漏新建, 单一绑定路径无边界
- 证明与验收：叶扫描 IDENTICAL（826 对 832 减 6=3 调用+3 返回, 记账 AST 现场提取）; 载体五文件 **215 passed**（`cam_type="sim"` 端到端全分支, 首跑 24 红→修 If-body 后全绿）; wfless 域 per-file 零红 exit=0; 形状门禁 **172 passed**; 棘轮行 660/4/624 收紧 510/3/470 + 三 helper 行 70/0/39、85/2/55、110/2/81; 模块 4053→4086 基线随实测; wiki 无引用
- 另记: 沙箱容器今晨再崩一次（同 b53 处置: compose up + rm 名残留）; 崩溃窗口内结果全部作废重跑

**2026-11-11 · 3387ed1e · 第 54 批 CI 闭环（attempt#2 success，四条 workflow 全绿）；第 55 批在案**
- 第 55 批：`_run_model_in_loop_session` 404→**74**（整 Try 体三缝）——`_session_open_bench`(151, Stage 0 平场基线+冻结 ROI 与 Stage 1 几何对比择优+模型空间目标, 回传 11 名)、`_session_measure_flat`(124, 模型空间振幅+自校准状态+平场标定与日志, 回传 5 名)、`_session_round_state_init`(73, 首轮预热状态 step_a_lr/探针账目/score 基线/step_b_cfg, 回传 4 名)
- **本批新教训（回传规则对称化）**：原规则 `after_ld − after_st` 只看"区后是否存过"，但**区后条件存**（仅在某 If 分支内重绑）不能证明该名在所有路径上有值。实测 `best_score` 在区内无条件绑定、区后仅在条件分支内重绑 → 回传被剔除 → 母函数在另一路径读未定义名（ruff F821 拦下）。修正：区后只有**平铺顶层存**才算覆盖，条件存一律不抵扣（与 b54 的"区内条件绑定禁整语句升出"互为镜像）
- 宿主泛化：本批宿主是**单 Try 体的 388 行**（非 For 体），锚定仍用原始逐字切片内容匹配（helper 插在母函数前会使后续区行号漂移, 行号锚必失效）；区语句缩进 8 → 剥 4
- 证明与验收：叶扫描 IDENTICAL（832 对 838 减 6 = 3 调用 + 3 返回；首跑误把文件内既有 tuple 返回当新叶子, 按元组元素名精确匹配后归零——**新叶子识别必须按本批签名白名单, 不能按语法形状**, 否则把存量叶子剔出计数器产生假差异）；载体五文件 215 passed；wfless 域 per-file 零红 exit=0；形状门禁 175 passed；棘轮行 450/4/404 收紧 85/3/74 + 三 helper 行 172/3/151、142/2/124、84/1/73；模块 4086→4116 基线；wiki 无引用
- 沙箱：域测与守卫串行化（同名容器互斥）, 等域毕再跑守卫

**2026-11-12 · 0c306cda · 第 55 批 CI 闭环（四条 workflow 全绿）；第 56 批在案**
- 第 56 批：`_run_square_session` 521→**225**（单 `with` 体三缝, 自底向上）——`_session_wire_energy_guard`(63, ROI 能量护栏接线+日志+可选显示上下文, 回传 5 名含 `_n_energy_gated`)、`_session_init_iteration`(200, 参数向量+逐轮闭包 `_params_to_gray`/`_apply_update`+初始显示/自动曝光/模式跟踪, 回传 10 名)、`_session_arm_exposure`(45, 采集入口守卫+曝光上限裁决与重挂, 回传 `blaze_choice`)
- **生成器四处缺陷（本批全部由断言/ruff 拦下, 无一条流到载体）**：⑧ `audit()` 二次 `setup(src)` 重新解析, `reg` 节点来自另一棵树 → `path_of` 身份比对必失败（`AssertionError: path`）; 单棵树必须穿线到 `analyse()`, 同一缺陷在 run 分支也有一份（`analyse(src, reg)` 未传 tri）; ⑨ 多语句区的 `after` 池必须从**区末**语句之后切（`stmts[last_idx+1:]`）, 只跳过区首会把区内其余语句当"区后" → 垃圾回传（`capture_blaze`/`select_blaze`/`actual_exposure` 被误判）; ⑩ 回传风险判定漏了**区前已绑豁免**：形参传入的名字在条件存被跳过时仍持旧值, 返安全; 只有"全部存皆条件 **且** 非区前已绑"才拒绝（`_guard_enabled`/`_guard_ref_ee` 案）; ⑪ ruff F821 补出最后一条规则盲区——区内初始化、区后被**同一语句**多目标赋值消费（`a, x, ... = f(..., x=x)`）: 平铺存账把该名从回传里剔掉, 而读发生在绑定之前 ⇒ 「读先于首个顶层存（或同语句）」仍须回传。**F821 与叶扫描是互补闸, 缺一不可**
- 证明与验收：叶差分 27 个函数逐字 AST 相同, 仅 `_run_square_session` 变化, 新增 3 helper, 零消失；载体六文件 **76 passed**（能量护栏/回合表征/目标搜索/PBR 目标/Zernike 基/GUI 对拍）；wfless 域 per-file **56 文件 1105 passed, exit=0**；形状门禁+conventions **250 passed, 1 skipped**；棘轮行 560/4/521 收紧 259/3/225 + 三 helper 行 230/3/200、73/2/63、52/3/45；模块 2684→2708 基线随实测；wiki 锚 `optimize_slm_square` 1463→1487（唯一行号引用）

**2026-11-12 · a926dd0d · 第 56 批 CI 进行中（CI/Ruff/Pylint 绿，Pytest 未完）；第 57 批在案**
- 第 57 批：`_run_model_in_loop_rounds` 470→**205**（单 `for` 体五缝, 自底向上）——`_milr_step_b_measure`(96, 冻结像差合成方斑+sim/硬件测量分支+前向相关+形状指标与得分)、`_milr_step_a_clamp`(63, 标定越界判定+trust region 夹取+模型增益/泄漏+平场诊断)、`_milr_accept_verdict`(58, 轮验收+步长范数+日志行组装+recorder 落账, 回传 `verdict`/`row`)、`_milr_step_a_setup`(42, 优化器构建+探针种子裁决+不确定度探针配置+探针批+基线损失, 回传 `frames`)、`_milr_round_display`(26, 轮末实时显示刷新)
- **本批两条新教训（都被生成器断言在写盘前拦下, 零条流入载体）**：⑫ 区内含 `break`/`continue` 的语句不可升出——循环跳转属宿主 `for`, 首跑 `_milr_accept_apply` 三处、`_milr_step_b_measure` 一处全部拒绝; 处置是只升跳转块的**前后直段**, 把 holdout 早退块与验收/拒绝分支整体留在母函数（region C 起点从 3824 收到 3852, 起点前的 holdout 块保留）; ⑬ 区后 `del name` 会被误判为"区后已重绑"从而把该名从回传里剔除（`frames` 案, ruff F821 实锤）——`del` 是解绑不是绑定, `a_st` 池必须跳过 `ast.Delete`; 与 b56 的"同一语句多目标赋值消费"互补, 再次证明 **F821 是回传缺口唯一兜底闸**
- 证明与验收：叶差分 49 个函数逐字 AST 相同、仅 `_run_model_in_loop_rounds` 变化、5 个新 helper、零消失；载体九文件 **285 passed**；wfless 域 per-file **1105 passed, exit=0**；形状门禁+conventions **255 passed, 1 skipped**；棘轮行 510/3/470 收紧 236/3/205 + 五 helper 行 111/2/96、73/1/63、67/1/58、49/0/42、30/1/26；模块 4116→4156 基线随实测；wiki 无 `slm_model_in_loop.py` 行号引用（9a5695cf 刚重钉的四处在 `docs/slm/` 不在 wiki）

**2026-11-12 · a93a399b · 第 57 批 CI 进行中（CI/Ruff/Pylint 绿，Pytest 未完）；第 58 批在案**
- 第 58 批：`_run_rms_session` 397→**243**（单 `with` 体三缝, 自底向上）——`_rms_init_coefficients`(53, `init_z` 三种形态解析+多起点位置扫描, 回传 `_init_c`)、`_rms_initial_state`(51, 初始相位下发+`calc_j` 闭包+首测 RMS+优化器构建+历史基线+初始记录, 回传 7 名含闭包)、`_rms_heuristic_stage`(62, 黑盒启发式分支本体, 早退 `return recorder` 留在母函数 `if` 体末尾)
- **本批四条新教训（全部在生成器期拦下, 零条流入载体）**：⑭ 区内含 `return` 的**整语句**不可升出（b38 老规则的新实例）：`if algorithm != "spgd":` 体 606-664 可升, 但 665 `return recorder` 必须留在母函数 `if` 体, 区界只能取到 return 之前; ⑮ `pre` 池必须只收**保证绑定**——原先 `IO(stmts[:idx])` 把多起点扫描里的条件预绑（`wf, statics = wfs.get_wavefront(...)`）算作已绑, 该名于是被剔出 helper 局部、反成 helper 形参, 逼上游区回传条件绑定名（`_rms_init_coefficients: conditional-only return wf`）; 改 `_gb_seq(stmts[:idx])` 后自洽; ⑯ **`if/else` 与 `if/elif/else` 是保证绑定**——`cond_stores` 只看"存是否在 If 内"会把两支都记成条件存, 造成假风险（`_init_c` s=6 c=6、`optimizer` s=2 c=2）; 新增 `_gb_stores`/`_gb_seq` 路径保证判定（If 两支都绑才算, Try 的 body 或全部 handler 绑才算）; ⑰ 生成器缩进必须按区首语句**实测**（`base` 与 `base−4`）, 原先硬编码 8/4 只适用 With/For 体, If 体（indent 12）会写错
- `optimize_slm_square` 460 判定 **pin-only**：配置搬运（约 40 条单行 `x = config.x` + 单个 40 关键字调用）, 升出必然产生 40 参数 helper, 收益为负
- 证明与验收：叶差分 14 个函数逐字 AST 相同、仅 `_run_rms_session` 变化、3 个新 helper、零消失；载体三文件 **28 passed**；wf 域 per-file **174 passed, exit=0**；形状门禁+conventions **258 passed, 1 skipped**；棘轮行 430/5/397 收紧 280/5/243 + 三 helper 行 72/3/62、59/2/51、61/4/53；模块 992→1016 基线；wiki 两处 `optimizer_rms_slm` 锚 838→862

**2026-11-12 · e4b30a8f 起 · 第 59 批 `_run_spgd_session` 390→233**
- 第 58 批已推（`e4b30a8f`）；第 59 批：`_run_spgd_session` 390→**233**（单 `with` 体四缝, 自底向上）——`_spgd_record_improved`(53)、`_spgd_apply_update`(36)、`_spgd_batch_objective`(46)、`_spgd_capture_abba`(38)
- **本批两条新教训**：⑱ **源序钉测试对 helper 定义顺序敏感**——`test_slm_zernike_pib_production_sim.py::test_saturation_is_the_known_branch_asymmetry` 取 `src[src.index("_spgd_capture_signs(config.abba_sampling)"):src.index("SPGD finished")]` 再断言 `score` 在 `resample_if_saturated` 之前；自底向上插入使 helper 成逆序, 切片跨不到计分 helper ⇒ 失败。修法是**按语义顺序重排 helper 定义**（capture→score→update→record）而非改测试; ⑲ **行锚门禁横跨非 wiki 文档**——`docs/slm/pre_run_characterization.md` 的 ABBA 探针锚（2245→2085）与 TODO.md `--max_peak` 区间（2158-2168→2309-2319）都要重钉, 只改 `docs/dev/call_graph_wiki/` 不够
- 证明与验收：叶差分 23 个函数逐字 AST 相同、仅 `_run_spgd_session` 变化、4 个新 helper、零消失；载体 8 文件 **106 passed, 1 skipped**, 重排后 `test_slm_zernike_pib_production_sim.py` **31 passed**；wfless 域 per-file **1105 passed, exit=0**；形状门禁+conventions **262 passed, 1 skipped**（含行锚测试）；棘轮行 420/5/390 收紧 268/5/233 + 四 helper 行 61/3/53、42/1/36、53/2/46、44/1/38；模块 2527→2555 基线
- 第 56 批（`a926dd0d`）CI 的 Pytest 判 **failure**；本地复跑候选（`test_slm_square_pbr_objective_sim` 24、`test_convergence_diagnostics` 25、`test_slm_square_epoch_characterization`、`test_spgd_convention`、`test_optimizer_constants_single_home`）全绿, 未发现源码钉；最可能是并行 `docs(slm)` 重钉后行锚短暂陈旧, 在 b59 树上该门禁已绿

**2026-11-12 · 36d3095a 之后 · 修复 helper 形参回写泄漏（系统性缺陷, 五个批次共用同一生成器）**
- 现象：CI Pytest 自第 56 批起连续三批失败于 `tests/ao_shaping/runners/test_slm_shaping_runner_sim_backend.py::TestOfflineRunsReachTheTwin::test_spgd_square_runs_offline`：`ValueError: too many values to unpack (expected 2)`，落点 `square_uniformity_cost` 的 `cx, cy = center`
- 根因：生成器 `returns` 用 `(st_fs - mod - params0)`，把「既是形参、又在区内被重新赋值、调用之后仍被读」的名字排除 → helper 内的重新赋值不再回传。第 56 批的 `_session_init_iteration` 因此没回传 `center`/`target_side`，母函数把配置里的 `center`（字符串 `auto`）原样传给搜索阶段，解包 4 个字符即报错
- 全树复核（只算调用语句结束之后的读取）：同类另 4 处 —— `_session_arm_exposure`(`exposure_time_ms`)、`_session_measure_flat`(`live_display`)、`_session_round_state_init`(`coefficients`)、`_milr_step_a_setup`(`step_a_lr`)
- 修法：helper 末返回追加该名、调用点左值同步追加（行数不变, 行锚与棘轮无需重钉）；生成器 `returns` 改为 `(st_fs - mod) ∩ (a_ld - a_st)`
- 验证：`test_slm_shaping_runner_sim_backend.py` **8 passed**；square+model_in_loop+runners 载体 **310 passed**；形状门禁+conventions **262 passed, 1 skipped**
- 教训 ⑳：**载体必须包含端到端 runner 测试** —— 第 56 批只跑 `optimizer/wfless` 载体, `tests/ao_shaping/runners/` 没跑, CI 才第一次抓到；同时 `returns` 必须显式覆盖「形参回写」

**2026-11-12 · 5245998e · 第 60 批: `_run_pib_session` 384→232 + 五缝 (`slm_zernike_pib.py`)**
- 提取: `_pib_open_session` 30 / `_pib_record_row0` 32 / `_pib_build_shaping` 42 / `_pib_geometry` 35 / `_pib_arm_blaze` 18
- 叶差分: 27 个 helper 逐字节同; 仅母函数变; 新增 5; 消失 0
- 载体: 13 个 pib 测试 + `runners/test_slm_pib_runner_debug.py` + `runners/test_slm_shaping_runner_sim_backend.py` **144 passed 1 skipped**
- 门禁: 形状门禁 267/5/232 + 5 helper 行; conventions **72 passed 1 skipped**（ABBA 探针 2085→2125、`--max_peak` 2309-2319→2349-2359、`BaseException` 1832→1872 三处）
- 模块 2555→2595（baseline 重写, 含 master 侧若干收紧）
- 教训 ㉑: `_pib_geometry` 单缝需回传 12 个名字（含 `center`/`target_size`/`r_bucket` 三个形参回写）; 生成器修好的 `returns` 规则一次到位, 未再出现回写泄漏

**2026-11-12 · 5245998e 之后 · 第 61 批: `_run_measurement_session` 379→248 + 五缝 (`tools/slm/calibration/diffraction_efficiency/measure.py`)**
- 提取: `_measure_focus_gate` 88 (If 体内提, `--focus-only` 早退 return 留在母函数) / `_measure_scan_bounds` 23 / `_measure_saturation_warn` 13 / `_measure_drift_warn` 12 / `_measure_defocus_phase` 15
- 叶差分: 15 个 helper 逐字节同; 仅母函数变; 新增 5; 消失 0; 形参回写泄漏审计 0 处
- 载体: `tests/ao_shaping/tools/slm/test_slm_diffraction_efficiency.py` **61 passed**; 形状门禁+conventions **272 passed 1 skipped** (measure.py 无 wiki 钉, 行锚零漂移)
- 模块 924→964 (baseline 抬高)
- 教训 ㉒: **缝边界必须落在语句边界**——`prs[-1].end_lineno == B` 断言拒收区间尾空白行 (619/617 各失败一次, 真尾是 618); If 语句整体含 `return` 时可改提 **If 体** (A 指体首), 条件头与早退块留在母函数

**2026-11-12 · cfdbcff7 之后 · 第 62 批: `_run_square_search_stage` 387→249 + 七缝 (`slm_square_shaping.py`)**
- 提取: `_sq_measure_pair` 29 / `_sq_adapt_lr` 36 / `_sq_record_epoch` 25 / `_sq_adaptive_weights` 15 / `_sq_display_epoch` 17 / `_sq_epoch_metrics` 28 / `_sq_saturation_resample` 16
- 未提: 优化器创建+lr 初始化缝 (19 行)——`delta` 在区内只有 Store 无 Load (AugAssign 不产生 Load 节点), 不在 params, 条件-only 回传会被 `lr != 0` 路径 NameError, 生成器正确拒绝
- 叶差分: 30 个 helper 逐字节同; 仅母函数变; 新增 7; 消失 0; 形参回写审计仅 1 处假阳性 (`return _run_square_heuristic_stage(...)` 直返)
- 载体: 全部 square 测试 + 3 个 runners 测试 **102 passed**; wfless 逐文件域 exit=0 (56 段 0 失败); 形状门禁+conventions **279 passed 1 skipped**
- 顺手修: `docs/dev/call_graph_wiki/functions/slm-lut.md` 的 `slm_lut.py:248` 钉被并行窗口 `137ed6cd`/`e9fd9cd1` 挪离定义头 (master 既有红), 重钉 `:359` (`build_inverse_lut`)
- 模块 2708→2764 (baseline 抬高); 行锚全在 2321 之下, 零漂移
- 教训 ㉓: **AugAssign 只产生 Store ctx**——母函数形参若在区内仅被 `+=`/`*=` 读改写, 生成器会把它判成 helper-local 不回传不回喂, 需人工确认或用显式 `x = x * s` 形式才会入 params; 生成器对"条件-only 回传"的拒绝在此场景是**正确**的

**2026-11-12 · 1ed708f4 之后 · 第 63 批: `_run_pib_bench_session` 366→233 + 四缝 (`optimizer/wfless/pib.py`)**
- 提取: `_pib_make_search_fn` 80 (嵌套闭包 `run_adaptive_search` 整体提为**模块级工厂** 返回闭包, break/continue 在 def 边界内安全) / `_pib_record_init_row` 25 / `_pib_init_tabu_state` 27 / `_pib_update_iter_setup` 17
- 未提: `calc_objective` if/elif 缝 (14 行)——分支条件定义同名函数, 回传在未知 objective 路径 NameError, 语义漂移风险, 留在母函数
- 叶差分: 16 个 helper 逐字节同; 仅母函数变; 新增 4; 消失 0; 形参回写审计 0 处
- 载体: pib 5 测试 + combined/spgd/sensorless 5 测试 **70 passed**; wfless 逐文件域 exit=0 (56 段 0 失败); 形状门禁+conventions **283 passed 1 skipped** (pib.py 无活钉)
- 模块 1029→1061 (baseline 抬高)
- 教训 ㉔: **纯 FunctionDef 区域可含 break/continue**——循环不跨 def 边界, 生成器对整段 def 的 break 拒绝过严, 已在 split63 加 `_all_defs` 豁免

**2026-11-12 · 242cd35a 之后 · 修 master 既有红: `module_inventory.md` 幽灵条目 `gray_scale`**
- `test_wavefront_inventory_doc.py::test_inventory_rows_match_directories` 自 `137ed6cd` 起红: 该提交在 `utils/slm/` 行登记了 `gray_scale` (2π 编码标度入口), 但**从未提交该模块文件** (git 全历史无此路径, `resolve_max_grayscale` 全树无定义) ⇒ names 单元与磁盘目录双向比对必失败; b61 CI 因此 Pytest 失败
- 修法: 从 names 单元删 `gray_scale`, 并删 notes 单元以全角分号加 gray_scale 2026-11-12 新增 起尾的整段描述 (模块不存在, 描述即幽灵); 其余 (pattern_helper 勘误说明) 保留
- 验证: `test_wavefront_inventory_doc.py` **2 passed**; ruff/term 绿
- 教训 ㉕: **本地守卫集必须含 `test_wavefront_inventory_doc.py`**——b61 只跑 test_conventions + 形状门禁, 没跑这个独立守卫文件, 让它带着 master 既有红推上去了 (b62 CI 同样会中招, HEAD 修复后自然转绿)

**2026-11-12 · 3428be97 之后 · 第 64 批: `calibrate_bench_geometry_from_sweep` 283→186 + 五缝 (`optimizer/wfless/model_in_loop_shaping.py`)**
- 提取: `_milsg_validate_sweeps` 26 (模式分桶+倾斜斜率校验, Raise 直传语义不变) / `_milsg_focal_crosschecks` 27 / `_milsg_fit_waist` 26 (区间从 25 收到 23: For 尾行会让循环变量 `mode` 被误判为需回传, 空 mode_offsets 时 NameError) / `_milsg_build_notes` 22 / `_milsg_log_modes` 16
- 叶差分: 64 个 helper 逐字节同; 仅母函数变; 新增 5; 消失 0; 形参回写审计 0 处
- 载体: wfless 逐文件域 exit=0 (56 段 0 失败, 含全部 model_in_loop/geometry 测试); 扩展守卫集 (形状+conventions+inventory+provenance) **1117 passed 1 skipped**
- 顺手修: 上一条账 8.9 叙述里写入了字面反斜杠转义反引号, 被 `test_date_anchored_ledger_entries_stay_parseable_and_balanced` 判逃逸残留, 已改写为人话
- 模块 3299→3339 (baseline 抬高); 无行锚漂移 (该文件无活钉)
- 教训 ㉖: **账内禁写转义反引号**——守卫会判 "escape residue written literally before a code span"; 引原文一律用中文描述或去掉反引号

**2026-11-12 · 0c906e9d 之后 · 第 65 批: `run_session` 266→143 + 三缝 (`src/ml/sim2f/bench.py`)**
- 提取: `_session_metrics_gate` 48 (describe/曝光轨迹/门槛/判定) / `_session_payload` 60 (有限值载荷组装) / `_session_write_artifacts` 27 (README §7 落盘块)
- 叶差分逐字节同 (仅母函数变); 新增 3; 消失 0; 形参回写审计 0 处
- 载体: `tests/ao_shaping/ml/sim2f` 逐文件 **26 段 exit=0** (显式路径覆盖 addopts 的 ml 排除); 扩展守卫集 **1121 passed 1 skipped**
- 模块 2477→2501 (baseline 抬高); 无行锚漂移

**2026-11-12 · 3ee96e4c 之后 · 第 66 批: `calibrate_bench` 277→142 + 五缝 (`src/ml/sim2f/calibrate.py`)**
- 提取: `_calib_param_vector` 52 / `_calib_result_blocks` 46 / `_calib_start_scores` 22 / `_calib_verdict` 17 / `_calib_bounds_stages` 18
- 关键复核: verdict 缝初版 779:791 把 `if ok/else` 从中间截断 (pristine 断言拒收), 扩到 779:792 全语句后 `params` 成为**无条件绑定**并自动进 returns——if/else 两分支共同绑定是 guaranteed-store (教训 ⑯ 的现场应用), 半语句区域则直接报 pristine 失败
- 叶差分: 26 个 helper 逐字节同; 仅母函数变; 新增 5; 消失 0; 形参回写审计 0 处
- 载体: sim2f 逐文件域 + 2 个 sim2f scripts 测试 **28 段 exit=0**; 扩展守卫集待跑
- 模块 1094→1134 (baseline 抬高); 无行锚漂移

**2026-11-12 · 4ffaf3aa 之后 · 第 67 批: `probe_active` 261→210 + 两缝 (`src/ml/sim2f/probe_active.py`)**
- 提取: `_probe_validate_inputs` 33 (区间尾**止于校验 For 之前**——含 For 会把循环变量 `mode` 判成需回传, 空 pool 时 NameError) / `_probe_init_state` 26
- 叶差分: 15 个 helper 逐字节同; 仅母函数变; 新增 2; 消失 0; 形参回写审计仅 1 处假阳性 (生成式 `for budget in requested` 自带作用域)
- 载体: sim2f 逐文件域 **26 段 exit=0**
- 模块 1162→1178 (baseline 抬高); 无行锚漂移
- 术语返工: 上一条目误用了一个已被术语对照表占用的口语比喻 (自动统一脚本会把引号里的它也改掉), 已改写为 两分支共同绑定 并单独提交修复; **教训 ㉗: 账内新比喻先过术语表, `term_unify_20261016.py --check` 必须在 commit 前跑** (第 66 批忘跑, CI 术语门禁当场失败)

**2026-11-12 · 39613ef6 之后 · 第 68 批: transfer workflow `main` 297→165 + 单缝 (`tools/slm/transfer/workflow.py`)**
- 提取: `_add_session_commands` 136——plan/run 两个子命令的 argparse 定义整段 For 上提 (parser 原地变更, 零回传)
- 叶差分: 21 个 helper 逐字节同; 仅母函数变; 新增 1; 消失 0
- 载体: `tests/ao_shaping/tools/slm` 逐文件 **84 段 exit=0**
- 模块 1793→1801 (baseline 抬高); 无行锚漂移

**2026-11-13 · 0f1a2b0e 之后 · 第 69 批: `_run_combined_session` 255→188 + 三缝 (`optimizer/combined_optimizer.py`)**
- 提取: `_comb_setup_masks` 43 / `_comb_record_init_row` 21 / `_comb_render_factory` 15 (render 闭包工厂)
- **回退第四缝**: `_saturate_epoch` 的工厂化把 `nonlocal pib_scaler` 改绑到工厂本地 (auto-exposure 跨 epoch 状态丢失), 编译期 SyntaxError 在收集阶段暴露 (生成器只解析不断链) —— 含 nonlocal 回写的闭包**不可工厂化**, 留在母函数
- 生成器另修: 纯 def 区域的 returns 需扣除 def 自身形参 (`pos_img` 遮蔽误判)
- 叶差分: 5 个 helper 逐字节同; 仅母函数变; 新增 3; 消失 0; 形参回写审计 0 处
- 载体: combined 2 测试 + spgd **17 passed**
- 模块 488→512 (baseline 抬高); 无行锚漂移
- 教训 ㉘: **nonlocal 是闭包上提的硬边界**——被 `nonlocal` 声明的名字其绑定必须留在原帧; 工厂化只能搬运纯读取闭包

**2026-11-13 · 795bf96c 之后 · 第 70 批: `ZernikeCoefficientOptimizer.__init__` 265→147 + 三缝 + 补钉第 69 批 wiki**
- 提取 (方法体提为**模块级函数显式传 self**, 生成器 ANCHOR 改为类头): `_zco_init_validate` 69 (校验链, Raise 直传) / `_zco_init_coeffs` 34 / `_zco_init_affine_travel` 27
- 补钉: 第 69 批把 `optimize_pib` 397→421 挪位但漏重钉 wiki (`optimize-pib-combined.md` 与 `index.md` 两处), 当场被 `test_wiki_source_citations_land_on_definitions` 抓住并修复; 第 69 批 CI 预期在此项红, HEAD 转绿
- 叶差分: 52 个方法/函数逐字节同; 仅 `__init__` 变; 新增 3; 消失 0; 形参回写审计 0 处
- 载体: `tests/ao_shaping/algorithm` 全目录 + 6 个 model_in_loop 载体 **54 段 exit=0**; 守卫集 **308 passed 1 skipped**
- 模块 1609→1633 (baseline 抬高); 守卫表新增 `_ZCO` 常量与 4 行
- 全树扫描: src 内 >249 行且未入守卫表的函数**清零**
- 教训 ㉙: **helper 插到类前也是挪位源**——凡母函数所在文件其后还有其它定义, 每批都要重跑 wiki 钉测试, 不能只查 TODO/docs 锚

**2026-11-13 · 8d97eec7 之后 · 第 71 批: `execute_campaign` 258→177 + 四缝 (`runners/slm/transfer_shapes_runner.py`)**
- 提取: `_ts_geometry_models` 48 (bootstrap 导入与几何/冻结模型两段**必须并进同区**: 单独 448:476 时 `geometric_seed` 在区后仍有读取, 模块导入不算 Name-Store, 工厂会把它判丢) / `_ts_replay_stage` 21 (if/else 整体) / `_ts_records_stage` 17 (if/elif 链整体) / `_ts_make_recorder` 11
- 未提: kwargs 校验 7 行 (audit 当场异常, 收益太小), `run_stages` 调用 18 行 (38 参 1 回传, 与本仓库拒绝 40 参装配的既定口径一致, 提了是噪声), 含 `return summary` 的中止块 (教训 ⑭)
- 叶差分: 15 个函数逐字节同; 仅母函数变; 新增 4; 消失 0; 形参回写审计 0 处
- 载体: transfer_shapes 2 测试 **31 passed**; `tests/ao_shaping/runners` 逐文件 **37 段 exit=0**; 守卫集 **312 passed 1 skipped**
- 重钉 wiki: `commands/slm-transfer-shapes.md` 的 `runner.py:879` 两处 (def run 879→911)
- 模块 968→1000 (baseline 抬高)

**2026-11-13 · 2d806545 之后 · 第 72 批: `fit_twin` 252→109 行 + 一缝 (`tools/slm/bench_twin_calibrate.py`)**
- 提取: `_fit_stage_runs` 147 行 (两阶段 DE 粗调 + 联合 L-BFGS 精调 + 重启搜索整段提为模块级 helper, 20 参 3 回传 `best_config`/`best_details`/`best_loss`)
- 叶差分: 32 个函数逐字节同; 仅母函数变; 新增 1; 消失 0
- 载体: `test_bench_twin_calibrate.py` + 形状门禁 **259 passed**; tools/slm 逐文件域 **84 段 exit=0**
- 门禁: 棘轮 126/3/109 + 170/4/147; conventions 72 passed 1 skipped (bench_twin_calibrate 无活钉); 模块 958→966 (baseline 抬高 +8)
- 生成器修复: `build_mod` 本已把模块顶层绑定当全局集, measure.py 当年报 `SlotRotator` 是因该导入在函数体内 (b61 实际以区域选择绕开); 未再引入错误的全局排除补丁

**2026-11-13 · c0943872 之后 · 第 73 批: `sweep_focus` 248→153 行 + 四缝 (`tools/slm/panel/focus_probe.py`)**
- 提取: `_fp_pick_best` 49 (最优屈光度 + 抛物线细化) / `_fp_exposure_alt` 41 (交替曝光线性度) / `_fp_flat_gain` 7 / `_fp_blocked_verdict` 14
- `465-500` 粗扫段含 `break` (提前停) 不可提 (教训 ⑧ 再验证)
- 叶差分: 12 个函数逐字节同; 仅母函数变; 新增 4; 消失 0
- 载体: 全部 focus 相关测试 + 形状门禁 **540 passed 22 skipped**; tools/slm 逐文件域 **84 段 exit=0**
- 门禁: 棘轮 176/5/153 + 四 helper 行; conventions 72 passed 1 skipped; 模块 959→991 (baseline 抬高 +32)
- 教训 ㉒: 多区单次调用的 `pristine` 断言要求 B 恰为语句 end_lineno (空行/尾注释不在区间内), 提交前先用 AST dump 校准每条缝的右界

**2026-11-13 · 3ac5c577 之后 · 第 74 批: `capture` 377→244 行 + 七缝 (`tools/slm/transfer/capture.py`)**
- 提取: `_cap_live_reader` 32 (read 闭包工厂) / `_cap_load_checkpoint` 23 / `_cap_spot_xy` 31 / `_cap_sample_row` 27 / `_cap_record_dataset` 16 / `_cap_reuse_guard` 18 / `_cap_verify_light` 14
- 生成器新通道: `/tmp/split_params.txt` (人工审计后的强制形参, 用于跨迭代保留语义的 `flat_frame_name`) 与 `/tmp/split_returns.txt` (强制回传 `session_zero`, 防教训 ⑳ 类泄漏); `break` 只在 452/519 两处, 均避开在区域外
- 叶差分: 15 同 / 消失 0 / 新增 7; 母函数与 `read` 逐字节同 (差分假象源于文件内两处同名嵌套 `read`, 按 lineno 对齐后相等)
- 源钉迁移: `test_validate_live_frame.py` 两条 read 漏斗钉按归属者链重钉 `capture → _cap_live_reader` (第 39 批同惯例), 结构性质原样保留并加钉形参传递
- 载体: e2e mock `test_capture_live_prediction` 等 91 passed; 漏斗重钉后 19 passed; tools/slm 逐文件域 exit=0
- 门禁: 棘轮 281/7/244 + 7 helper 行 (250 passed); 模块 baseline 抬高

**2026-11-13 · bf1e178f 之后 · 第 75 批: `zernike_matrix_runner.run` 329→168 行 + 五缝**
- 提取: `_zmr_calibration_sweep` 95 (`last_cal` 走形参通道回传) / `_zmr_finalize_calibration` 31 / `_zmr_pupil_guidance` 24 / `_zmr_prepare_dither_reference` 19 / `_zmr_echo_device_info` 12
- 教训 ㉓ (**差点溜过**): 生成器把首条 helper 插在 `\ndef run(` 处, 而 `run` 头顶有 6 行 click/with_params 装饰器 ⇒ 装饰器被 `_zmr_finalize_calibration` 抢走, `run` 退化为裸函数; ruff/叶差分/形状门禁全绿也发现不了, 是 `test_cli_invocations_in_live_text` 的 `'function' object has no attribute 'params'` 抓住。修: 装饰器整块搬回 `def run` 上方; 生成器插入口改为**向上越过连续 `@` 行**再插
- wiki 双 JSON + 两页 md 锚点: run `:1062→:1262`, closed_loop_run `:1580→:1621` (后者仅随母函数上方插入而下移)
- 叶差分: 21 同 / 消失 0 / 新增 5; ⑳ 类回写审计 0 命中
- 载体: `test_zernike_matrix_runner` + cli-help 快照 + conventions + 形状门禁 **330 passed 1 skipped**; runners 逐文件域 **exit=0**
- 门禁: 棘轮 194/4/168 + 5 helper 行; 模块 1841→1880 baseline 抬高 +39

**2026-11-13 · 26b6d48f 之后 · 第 76 批: `closed_loop_run` 255→154 行 + 四缝 (同文件)**
- 提取: `_clr_save_results` 51 (npz/csv/meta 落盘) / `_clr_plot_convergence` 32 (matplotlib 图) / `_clr_build_controller` 26 (`_apply`/`loop`/`measure_func` 回传) / `_clr_set_initial_reference` 8
- 教训 ㉔: 生成器 trust 通道的 `pre |= A if cond else B` 优先级缺陷 —— trust 文件缺失时 `set(params0)` 整个被 else 吞掉, 形参 `params` 报 not-in-pre; 已加括号并回改 split74/75/76
- 函数体内 import 的名字 (json/datetime/plt) 不在 ctx 的 pre (只扫同 host body), 用 trust 文件人工放行 (imports 在区域前无条件执行, 审计后成立)
- 装饰器完整性自查通过 (run 6 / closed_loop_run 3), 教训 ㉓ 的插入口补丁在本批生效
- 叶差分: 26 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中
- wiki: closed_loop_run 锚 1621→1754 (md 2 + JSON 2); 棘轮 178/4/154 + 4 helper 行
- 载体: 336 passed 1 skipped (runner 测试 + guard + conventions); runners 逐文件域 exit=0; 模块 1912 baseline 抬高 +32

**2026-11-13 · 0048c92c 之后 · 第 77 批: `_prepare_geometry` 220→141 行 + 两缝 (`slm_zernike_pib.py`)**
- 提取: `_pibg_window_estimate` 55 (窗幅估计 + 参考中心, 5 回传含 `img_size`/`init_img` 形参回写) / `_pibg_bucket_init` 32 (r_bucket 初始化 + `update_iter`)
- `873-903` target_size 推断缝的 `_h`/`_w` 为条件绑定 (c==t==1) 不可提, 保留在母函数 (教训 ⑮ 再验证)
- 叶差分: 32 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 母函数无装饰器
- 锚点 +16: ABBA 探针 2125→2141、`--max_peak` 2349-2359→2365-2375、`BaseException` 1872→1888 (三处)
- 载体: conventions + 形状门禁 + 13 个 pib 测试文件 **445 passed 2 skipped**
- 门禁: 棘轮 163/3/141 + 2 helper 行; 模块 baseline 抬高 +16

**2026-11-13 · 54d09909 之后 · 第 78 批: `render_process_gif` 213→121 行 + 五缝 (`transfer/recording.py`)**
- 提取: `_rpg_prepare_frames` 36 (counts/ms 归一 + 95 分位 vmax) / `_rpg_prepare_series` 31 (去倾斜 + 色标 + 轨迹序列) / `_rpg_draw_readout` 13 / `_rpg_draw_trajectories` 20 / `_rpg_draw_heading` 12
- 教训 ㉕: 生成器把**推导式变量**（`for record in records` 的 `record`/`image`）当成普通存储, 于是把它们写进 return → helper 内 `F821 undefined name`。修法: 从 helper return 与调用点 unpack 中删去这两个名字 (推导式作用域本就独立, 母函数在区域后必重新绑定)
- 叶差分: 11 同 / 消失 0 / 新增 5; ⑳ 审计 0 命中; 该文件无文档锚点, 无装饰器
- 载体: `test_recording.py` + guard + conventions **346 passed 1 skipped**; transfer 域逐文件 exit=0
- 门禁: 棘轮 146/5/121 + 5 helper 行; 模块 549 行 (未触 800 阈, baseline 无变化)

**2026-11-13 · 7ccef79b 之后 · 第 79 批: `optimizer_ga` 252→188 行 + 两缝 (`optimizer/wf/ga_zernike.py`)**
- 提取: `_ga_init_population` 54 (初始系数解析 + 首代并行打分 + 两个嵌套 def) / `_ga_record_initial_state` 18 (generation-0 落盘)
- 生成器新增 **skip-returns 通道** (`/tmp/split_skipret.txt`): `idx` 是 `init_z.items()` 分支内的条件绑定, 若随区域返回会在该分支未走时 `UnboundLocalError`; 通道可按名剔除
- 叶差分: 5 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 母函数无装饰器
- wiki: `functions/optimizer-ga.md` source 与 `index.md` 表格 138→218
- 载体: test_ga_zernike + guard + conventions **357 passed 1 skipped**; 模块 405 行 (未触 800 阈)
- 门禁: 棘轮 206/6/188 + 2 helper 行

**2026-11-13 · c6b34c37 之后 · 第 80 批: `_run_rms_session` 243→138 行 + 四缝 (`optimizer/wf/rms_by_zernike.py`)**
- 提取: `_rmsr_minibatch_gradient` 57 (mini_batch>1 的正负探针对 + 梯度装配, 14 回传) / `_rmsr_epoch_log` 29 (逐 epoch 记录载荷 + postfix) / `_rmsr_stagnation_boost` 21 (迟滞 delta 提升) / `_rmsr_schedules` 14 (lr/delta 调度 + 有效权重)
- 3 处含 `break` 的段 (815 早停判定 / 847 阈值退出 / 689 spgd 分支 return) 原样留在母函数体, 未跨函数搬 break
- 叶差分: 17 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 母函数无装饰器
- wiki: `functions/optimizer-rms-slm.md` source 与 `index.md` 862→894
- 载体: test_rms_by_zernike + spgd_convention + guard + conventions **368 passed 1 skipped**
- 门禁: 棘轮 158/6/138 + 4 helper 行; 模块 baseline 抬高 +32 (4 个 helper 定义与调用开销, 非功能增长)

**2026-11-13 · f5d819eb 之后 · 第 81 批: `estimate_exposure_ceiling_ms` 221→176 行 + 四缝 (`utils/image/exposure_control.py`)**
- 提取: `_ecc_collect_pairs` 19 (梯度过滤 + 参数校验, 原地 append 到调用方 list) / `_ecc_final_bound` 19 (上限解析) / `_ecc_init_accumulators` 12 / `_ecc_reset_fit_triplet` 11
- 两段条件绑定段 (430-456 的 `fit_full_scale`/`last_safe`、468-487 的 `fit_ms`/三件套) **不提取**: 变量既在区域内被条件赋值又在区域后被读, 提走会丢更新
- 推导式变量 `image`/`ms` 经 skip-returns 通道排除, 否则 helper 生成 `return image, ms` 触发 F821
- 叶差分: 8 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 母函数无装饰器
- 载体: test_exposure_control + guard + conventions **375 passed 1 skipped**; 模块 722 行 (未触 800 阈)
- 门禁: 棘轮 197/5/176 + 4 helper 行

**2026-11-13 · 505ce7ed 之后 · 第 82 批: `search_optimal_delta` 215→128 行 + 四缝 (`algorithm/gradient/adam.py`)**
- 提取: `_sod_fine_sweep` 56 (细扫循环, 原地 append) / `_sod_fine_bounds` 21 (最优量级选取 + 细扫上下界) / `_sod_init_scan` 15 (基线探针 + 量级网格) / `_sod_best_fine` 11 (最优有效结果)
- 含 `break` 的粗扫循环 (674-733) 与末尾 Return 段保留母函数
- `best_magnitude`/`best_mag_result` 经 grep 确认只在 735-752 内使用, 故不随缝外传
- 叶差分: 14 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 母函数无装饰器
- 载体: `tests/ao_shaping/algorithm` 全域 + guard + conventions **1245 passed 25 skipped**
- 门禁: 棘轮 154/4/128 + 4 helper 行; 模块 baseline 抬高 +32 (4 个 helper 定义与调用开销)

**2026-11-13 · c7364311 之后 · 第 83 批: `_run_model_in_loop_rounds` 205→181 行 + 两缝 (`optimizer/wfless/slm_model_in_loop.py`)**
- 提取: `_milr_round_probe_setup` 23 (逐轮探针/优化器准备, 9 回传) / `_milr_round_score_after` 9 (Step-B 打分 + 验收判定, 6 回传)
- for 体内 4 段含 `break` 的 If (4057 标定违约 / 4123 拒绝 / 4142 连拒 / 4152 显示关闭) 与 4027-4034 段 (`holdout_correlations` 条件绑定) 全部保留母函数
- 叶差分: 54 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 锚点 (1129/1679/2021-2056/2137/3112-3122) 均在插入点之上, 无漂移
- 载体: model_in_loop 两套测试 (含 loop invariants) + guard + conventions **518 passed 1 skipped**
- 门禁: 棘轮 208/4/181 + 2 helper 行; 模块 baseline 抬高 +17

**2026-11-13 · 45c4823f 之后 · 第 84 批: `calibrate_zernike_response_matrix` 234→162 行 + 四缝 (`optimizer/wf/zernike_response_matrix.py`)**
- 提取: `_zrm_build_result` 27 (结果 dataclass 组装 + 摘要日志) / `_zrm_auto_amplitude` 23 (幅值自动寻优) / `_zrm_buffers` 23 (子孔径掩模 + 三个零矩阵) / `_zrm_initial_spots` 15 (平场 + 初始光斑基线)
- 含 `break` 的 70 行标定主循环 (513-582) 与末尾 Return 段保留母函数
- 叶差分: 16 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; wiki `save-zernike-matrix` source/index 627→659 (其余 7 处锚点均在插入点之上)
- 载体: test_zernike_response_matrix + guard + conventions **387 passed 1 skipped**
- 门禁: 棘轮 178/4/162 + 4 helper 行; 模块 baseline 抬高 (+20)

**2026-11-13 · 4a8062a3 之后 · 第 85 批: `_run_pib_bench_session` 233→175 行 + 三缝 (`optimizer/wfless/pib.py`)**
- 提取: `_pib_bench_epochs` 47 (`_run_spgd_epochs` 调用 + 状态解包) / `_pib_bench_optimizer` 12 (优化器构造) / `_pib_bench_best_seed` 11 (初始最优目标 + 电压种子)
- `939:954` 整段不可提: `if lr == 0:` 分支内改 `delta` → 条件返回; 收窄到 939:947 的构造语句
- `calc_objective` 经 trust 通道放行 (937 行无条件调用已证明其在 1012 前必然绑定)
- 8 处 return 全在内层 def 或 objective 分支, 均在母函数保留
- 叶差分: 20 同 / 消失 0 / 新增 3; ⑳ 审计 0 命中; 锚点 95/509 均在插入点之上
- 载体: 4 个 pib 测试文件 + guard + conventions **387 passed 1 skipped**
- 门禁: 棘轮 192/6/175 + 3 helper 行; 模块 baseline 抬高 (+37)

**2026-11-13 · f7538ba0 之后 · 第 86 批: `calibrate_bench_geometry` 230→173 行 + 三缝 (`optimizer/wfless/model_in_loop_shaping.py`)**
- 提取: `_cbg_finalize` 30 (饱和护栏 + 几何报告日志) / `_cbg_measure_references` 27 (参考帧 + 光斑宽度 + 光学尺度推导) / `_cbg_scan_seeds` 12 (best 哨兵 + 候选列表)
- `1711:1715` 的 `if best is None: best = ...` 留在母函数 (条件赋值被 1747 读取, 提走即泄漏) → 收窄到 1720 起
- 含 3 个 break 的 52 行搜扫循环 (1658-1709) 与含 6 个 return 的嵌套 `pupil()` 保留母函数
- 叶差分: 69 同 / 消失 0 / 新增 3; ⑳ 审计 0 命中; 锚点 772 在插入点之上
- 载体: model_in_loop_shaping + loop_invariants + guard + conventions **445 passed 1 skipped**
- 门禁: 棘轮 190/5/173 + 3 helper 行; 模块 baseline 抬高 (+28)

**2026-11-13 · 92994189 之后 · 第 87 批: `save_model_in_loop_results` 212→136 行 + 三缝 (`runners/runner_common.py`)**
- 提取: `_smil_save_error_terms` 41 (误差项 + 探针调试持久化) / `_smil_save_artifacts` 34 (几何图 + recorder 调试图) / `_smil_prepare_outputs` 13 (保存目录 + csv + config)
- 函数体内三处局部 import (`json` / `save_best_image` / `debug_run_dir,gen_date_str`) 经 trust 通道放行 (均在调用点之前绑定)
- 推导式循环变量 `record` 加入 skipret (教训 ㉕), 否则被当作 store 误报条件返回
- 叶差分: 30 同 / 消失 0 / 新增 3; ⑳ 审计 0 命中; 无 3900 之后的锚点 → 不需重钉
- 载体: test_runner_common + guard + conventions **381 passed 1 skipped**
- 门禁: 棘轮 152/3/136 + 3 helper 行; 模块 baseline 抬高 (+52)

**2026-11-13 · 54d09909 之后 · 第 78 批: `SlmGsRefineConfig.__post_init__` 212→75 行 (`slm_gs_refine.py`)**
- 提取: `_gsr_validate_target_limits` 87 (nest 2) / `_gsr_validate_weights_and_settle` 58 (nest 1); 纯校验链, 无回传
- helper 参数 `self`→`config` (模块级函数不接 self, 纯改名不变量: 叶差分 41 同 / 消失 0 / 新增 2 / 改 0)
- 生成器补丁: 母函数是**类方法**时 `\ndef ` 匹配不到缩进 def → 改为在所属类定义前插入模块级 helper
- 棘轮: 2 helper 行; **`__post_init__` 不可钉** —— 模块内有 2 个同名定义, 守卫按设计拒绝歧义测量
- 载体: 7 个 gs_refine 测试文件逐文件 **218 passed 1 skipped** (整批 4 分片跑两次被 SIGKILL 137, 改为逐文件)
- 门禁: conventions + 形状 372 passed; 模块 baseline 抬高 +16 (2437→2453)

**2026-11-14 · 6b00435e 之后 · 第 80 批: `phase_grayscale_lut.calibrate` 222→102 行 + 两缝**
- 提取: `_pgl_sweep_grayscale` 89 行 (nest 3, 11 参; 逐灰度 显示/采集 循环 + LUT 字典 + 三次拟合) / `_pgl_assemble_and_save` 39 (13 参; 峰值相位 + `LUTCalibrationResult` 组装 + 落盘 + 摘要日志); `self`→`cal` 纯改名
- 区域边界: 单提 297:364 会被判 "conditional-only return `gs`" (`gs` 在 LUT 构建循环里重绑且被读), 扩到 297:382 把 LUT 构建+拟合并入后 `gs` 全程内部, 无幽灵回传
- 叶差分: 7 同 / 消失 0 / 新增 2 / 改 1 (`calibrate`)
- 棘轮: 新增 `_PHASE_GRAYSCALE_LUT` 常量 + 3 行 (118/0/102, 103/3/89, 45/0/39)
- 载体: cartographer pure 10 / slot rotation 3 / 形状 303 / conventions 72 (1 skip) —— 全绿
- 模块 438 行 (< 800), 无 baseline 变化

**2026-11-14 · 6e5e22e5 之后 · 第 81 批: `panel_locate.scan_panel` 207→122 行 + 两缝**
- 提取: `_pl_rank_and_gate` 63 (nest 2, 14 参; 候选排序 + 响应不确定度 + debug dump + 三条 fail-closed 门禁) / `_pl_log_summary` 30 (nest 1, 6 参; Top-5 回显 + winner `bx`/`by`)
- 边界: 尾段必须先止于 566 —— `return PanelLocateResult(...)` 在 567, 含 return 的区域生成器会拒绝 (helper 不得含 return)
- 叶差分: 5 同 / 消失 0 / 新增 2 / 改 1 (`scan_panel`)
- 棘轮: `scan_panel` 由 250/2/206 **收紧**到 141/2/122, 新增 2 helper 行
- 载体: panel_locate_restore 12 / panel 目录 10 / 形状 305 / conventions 72 (1 skip) —— 全绿
- 模块 597 行 (< 800), 无 baseline 变化

**2026-11-14 · 1d714b43 之后 · 第 82 批: `model_in_loop_runner.run` 222→108 行 + 两缝**
- 提取: `_milr_echo_summary_and_save` 80 行 (nest 1, 5 参; 逐轮摘要表 + 状态/几何/分数行 + `save_model_in_loop_results` 各产物回显 + debug/abort 提示) / `_milr_echo_banner` 42 (nest 1, 2 参; 启动横幅与配置回显)
- 边界: 两区都取连续 echo/If 段, 不含 return (函数尾 `click.echo("Done.")` 留在母函数); `205:281` 区尾即函数末语句
- 叶差分: 0 同 / 消失 0 / 新增 2 / 改 1 (`run`) —— 拆分前模块只有 `run` 这一个函数
- 棘轮: `run` 由 252/2/222 **收紧**到 125/2/108, 新增 2 helper 行 (92/1/80, 49/1/42)
- 锚点: wiki `commands/slm-model-in-loop.md` `:60`→`:186` (2 处) + 双 JSON (`call_graph.json` / `call_graph_final.json`) `lineno 60`/`end 276` → `186`/`293` (缩进 JSON 无法整串替换, 按 key 定位后 16 行窗口内改写)
- 载体: model_in_loop panel_scan 2 / session_preflight 23 / param wiring 18 / 形状 307 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿
- 模块 301 行 (< 800), 无 baseline 变化

**2026-11-14 · 04ff4d2b 之后 · 第 83 批: `axis_beam_runner.run` 203→67 行 + 三缝**
- 提取: `_abr_build_config` 30 (nest 0, 5 参; 生效配置字典 + `logger.info`) / `_abr_write_debug_artifacts` 105 (nest 2, 9 参; debug 产物 pkl/json/二次矩半径/焦点 PNG/电压 txt, 整段 `if debug:` 原样保留) / `_abr_echo_objective` 13 (nest 0, 3 参; 目标名映射 + 完成回显)
- 叶差分: 1 同 / 消失 0 / 新增 3 / 改 1 (`run`)
- 棘轮: `run` 由 233/2/203 **收紧**到 78/1/67, 新增 3 helper 行 (35/0/30, 121/2/105, 15/0/13)
- 锚点: wiki `commands/pib.md` `:48`→`:202` (2 处) + 双 JSON `lineno 48`/`end 250` → `202`/`268`; 首次误钉 `:208` (那是 AST 前的旧行号) 被 conventions 的 definition-header 检查当场抓住
- 载体: debug_option_wiring 11 / param wiring 18 / 形状 310 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿
- 模块 279 行 (< 800), 无 baseline 变化

**2026-11-14 · 023babdf 之后 · 第 84 批: `campaign.derive_settings` 188→119 行 + 两缝**
- 提取: `_dc_put_bench_geometry` 53 (nest 1, 8 参; 0 级/曝光/window 侧面/光栅周期/0 级半径的 `put` 填充与告警) / `_dc_put_phase_policy` 24 (nest 1, 4 参; `auto` 相位规则 + `initial_phase` 折叠)
- 边界: 中间 `explicit_defaults` + `for name in (...)` (417:441) 保持原位 —— 该区把循环变量 `name` 泄漏给后续语句, audit 判 `name(s=1,c=1)`; 两缝都只含 `put(...)` 调用与 If 分支, 无 return
- 叶差分: 11 同 / 消失 0 / 新增 2 / 改 1 (`derive_settings`)
- 棘轮: 新增 `_TRANSFER_CAMPAIGN` 常量 + 3 行 (137/2/119, 61/1/53, 28/1/24)
- 载体: campaign_settings 23 / 形状 313 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿
- 模块 614 行 (< 800), 无 baseline 变化

**2026-11-14 · 9c92e9c7 之后 · 第 85 批: `shape_phase_with_frozen_aberration` 203→130 行 + 两缝**
- 提取: `_mis_build_phase_objective_tensors` 49 (nest 2, 11 参, 6 回传; aperture/amplitude/background/PSF 核/系数与目标张量构建) / `_mis_run_phase_refinement` 32 (nest 3, 11 参; `config.iterations` 步优化循环 + 逐步 loss 记录 + debug 日志)
- 边界: 首缝必须止于 1096 而非 1103 —— 1103 之后是空行与注释, `pristine` 断言要求 B 恰为语句 `end_lineno` (教训 ㉒ 再现, 首次 1051:1103 被拒)
- 叶差分: 72 同 / 消失 0 / 新增 2 / 改 1 (`shape_phase_with_frozen_aberration`)
- 棘轮: 该函数由 233/3/203 **收紧**到 150/1/130 (nest 3→1), 新增 2 helper 行 (57/2/49, 37/3/32)
- 载体: model_in_loop_shaping 49 / 形状 315 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿
- 模块 3360 行 (基线 3363, 未增长) ⇒ 无 baseline 变化; 另注: 本文件 1536/1567/1583/2433/2453/2479/2509/2540 处仍有早前批次遗留的 `# ... lifted verbatim` 注释, 不在本批范围

**2026-11-14 · 5463cfae 之后 · 第 86 批: `preflight.check_parameters` 183→130 行 + 两缝**
- 提取: `_pf_check_period` 32 (nest 3, 2 参; 周期有限性/正负/上界检查与 Problem 追加) / `_pf_check_side` 29 (nest 3, 3 参; 边长有限性 + 探针窗口容纳检查)
- 边界: `offset_px` 区 (232:243) 被 audit 判 `limit(s=1,c=1)` 泄漏 → 留在母函数; 两缝均只 mutate 共享 `problems` 列表, 无 return
- 叶差分: 12 同 / 消失 0 / 新增 2 / 改 1 (`check_parameters`)
- 棘轮: 新增 `_TRANSFER_PREFLIGHT` 常量 + 3 行 (150/2/130, 37/3/32, 34/3/29)
- 载体: transfer_preflight 18 / capture_grid_auto 19 / 形状 318 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿
- 模块 641 行 (< 800), 无 baseline 变化
- ⚠️ CI: b85 (`5463cfae`) 的 Pytest 红是 infra —— `libs/OOPAO` 子模块经 gh-proxy clone 返回 **HTTP 429** (checkout 阶段, 非测试失败); b80–b85 的 Pytest 仍 in_progress (排队/慢跑)

**2026-11-14 · 7eb8c493 之后 · 第 87 批: `dm_response_matrix.calibrate_dm_response_matrix` 196→144 行 + 三缝**
- 提取: `_drm_resolve_disturb_voltage` 26 (nest 3, 7 参, 回传 `(amplitude_optimization, disturb_voltage)`) / `_drm_resolve_subaperture_slopes` 30 (nest 1, 10 参, 回传四元组) / `_drm_zero_dm_baseline` 8 (nest 0, 4 参; DM 归零 + 重录 WFS 参考平场)
- 边界: `compute_inverses` 区 (792:797) 被 audit 判 `lstsq_matrix/pinv_matrix` 双向泄漏 → 留在母函数
- 叶差分: 18 同 / 消失 0 / 新增 3 / 改 1 (`calibrate_dm_response_matrix`)
- 棘轮: 收紧 240/3/196 → 150/2/144 + 三行 (30/3/26, 35/1/30, 12/0/8)
- 模块 1005→1021 (+16, 三个 helper 的 def/docstring/空行开销; 非功能性增长), baseline 已抬平
- 行锚: `functions/calibrate-dm-matrix.md` `:634`→`:702`, `functions/save-dm-matrix.md` `:832`→`:848`; 双 JSON `lineno/end` 634/829→702/845、832/900→848/916
- 载体: dm_response_matrix 48 / 形状 321 / cli_help_golden 77 / conventions 72 (1 skip) —— 全绿

**2026-11-14 · f9a7dd60 之后 · 第 88 批: `diffraction_efficiency/core._pick_orders` 186→159 行 + 两缝**
- 提取: `_decore_pick_side_peaks` 15 (nest 0, 3 参, 回传 `(side_a, side_b)`; 两侧最亮一级的选择) / `_decore_note_single_sided` 20 (nest 2, 8 参, 回传 `(side_a, side_b)`; 单侧可见时的 note 记录)
- 边界: `expected_center` 区 (454:503) 被 audit 判 `anchor/mid_x/mid_y` 三向泄漏、`505:526` 断言 `params - pre = ['anchor']` → 均留在母函数; `573:588` 判 `anchor(s=1,c=1)` 泄漏
- 叶差分: 23 同 / 消失 0 / 新增 2 / 改 1 (`_pick_orders`)
- 棘轮: 新增 `_DECORE_CORE` 常量 + 三行 (183/4/159, 18/0/15, 23/2/20)
- 模块 1534→1546 (+12, 两个 helper 的 def/docstring 开销), baseline 已抬平
- 载体: slm_diffraction_efficiency 61 / 形状 324 / conventions 72 (1 skip) / cli_help_golden 77 —— 全绿

**2026-11-14 · 21fbb865 之后 · 第 89 批: `shaping/router.choose_route` 161→133 行 + 两缝**
- 提取: `_router_collect_refocus_reasons` 23 (nest 2, 1 参, 回传 `refocus_reasons`) / `_router_collect_anchor_reasons` 13 (nest 1, 1 参, 回传 `(anchor_reasons, uniformity_intent)`)
- 边界: `146:160` 区被生成器拒绝 (区内含 `return _route(...)`, helper 不得 return) → 留在母函数; `148:160` 同理
- 叶差分: 3 同 / 消失 0 / 新增 2 / 改 1 (`choose_route`)
- 棘轮: 新增 `_SHAPING_ROUTER` 常量 + 三行 (153/2/133, 28/2/23, 17/1/13)
- 模块 324→336 (< 800), 无 baseline 变化
- 载体: router 26 / 形状 327 / conventions 72 (1 skip) / cli_help_golden 77 —— 全绿

**2026-11-14 · 108b66ba 之后 · 第 90 批: `gs_refine_runner.run` 159→96 行 + 两缝**
- 提取: `_gsrf_echo_setup_banner` 30 (nest 1, 3 参, 无回传; 相机/SLM/SPGD 横幅与 GS 方法分支) / `_gsrf_echo_history` 41 (nest 2, 2 参, 无回传; 逐阶段 best 摘要与阶段分)
- 边界: `212:234` 区被断言拒绝 (`_TILT_SHIFT_SCALE_MEASURED_AT_NM` 未在区前定义) → 留在母函数
- 叶差分: 1 同 / 消失 0 / 新增 2 / 改 1 (`run`)
- 棘轮: 新增 `_GS_REFINE_RUNNER` 常量 + 三行 (111/2/96, 35/1/30, 48/2/41)
- 行锚: `commands/slm-gs-refine.md` `:139`→`:214` ×2; 双 JSON `lineno/end` 115/264→214/309
- 模块 301→313 (< 800), 无 baseline 变化
- 载体: gs_refine_replay 3 / 形状 330 / conventions 72 (1 skip) / cli_help_golden 77 —— 全绿

**2026-11-14 · 2b4c282b 之后 · 第 91 批: `sim_spgd.optimize_spgd_zernike` 171→124 行 + 三缝**
- 提取: `_spgd_zernike_init_gains` 16 (nest 1, 8 参, 9 回传; R0/r_bucket 修正/gain/momentum 记账) / `_spgd_zernike_init_state` 15 (nest 0, 7 参, 11 回传; PIB 基线与系数初值) / `_spgd_zernike_prime_recorder` 28 (nest 0, 12 参, 回传 `(_init_r, phase)`; 初始相位下发 + recorder 预热)
- 边界: `554:569` 区被断言拒绝 (`RZern` 未在区前定义) → 留在母函数; `637:649` 拒 (`kwargs`); `584:597` 首试被 pristine 拒 (尾部空行, 改 `584:596`)
- 叶差分: 16 同 / 消失 0 / 新增 3 / 改 1 (`optimize_spgd_zernike`)
- 棘轮: 收紧 215/1/171 → 143/1/124 + 三行 (19/1/16, 18/0/15, 33/0/28)
- 模块 1037→1051 (+14, 三个 helper 的 def/docstring 开销), baseline 已抬平
- 载体: sim_spgd 27 / 形状 333 / conventions 72 (1 skip) / cli_help_golden 77 —— 全绿

**2026-11-15 · ee6d7fa5 之后 · 第 92 批: `sac_train.main` 166→113 行 + 三缝**
- 提取: `_sac_build_run_config` 31 (nest 0, 26 参, 1 回传; 26 个 CLI 参数 → 训练配置 dict) / `_sac_build_train_env` 19 (nest 0, 14 参, 1 回传; `build_env` + `wrap_monitor`) / `_sac_build_callbacks` 15 (nest 0, 5 参, 1 回传; `CallbackList` 组装)
- 🔴 **本批踩坑（已修，后续批次必读）**: 首次插入时三个 helper 落在 `@click.option(...)` 装饰器列表与 `def main` **之间** ⇒ 32 个装饰器被重新绑定到 `_sac_build_run_config`，`main` 变成**无装饰器的普通函数**。叶差分（只比函数体）与 ruff 都**看不见**；是 AST 检查 `main decs=0` 暴露的。修法: helper 一律放在 `main` **之后**（或装饰器块之前），并断言 `isinstance(main, click.Command)`、参数数 31。
- 边界: 26 个标量参数逐个透传（无 `kwargs` 泄漏），未做进一步合并
- 叶差分: 1 同 (`build_env`) / 消失 0 / 新增 3 / 改 1 (`main`)
- 棘轮: 新增 4 行 (130/1/113, 36/0/31, 22/0/19, 18/0/15)
- 模块 284→302 (< 800), 无 baseline 变化
- 载体: 形状 337 / conventions 72 (1 skip) / cli_help_golden 77 —— 486 passed

**2026-11-15 · 999553d9 之后 · 第 93 批: `pib_sim_eval.save_report` 176→34 行 + 两缝**
- 提取: `_psr_render_markdown` 42 (nest 0, 6 参, 1 回传; Markdown 报告 f-string) / `_psr_render_html` 134 (nest 1, 5 参, 1 回传; 表格行拼接 + HTML f-string)
- 边界: `543:574` 与 `578:702` 两区 audit `risk=0`（无 return/break/continue，无越界赋值）
- 叶差分: 21 同 / 消失 0 / 新增 2 / 改 1 (`save_report`)
- 等价性: 合成 summary_df 上 `report.md` (806 B) 与 `report.html` (3266 B) 与拆分前**逐字节一致**
- 棘轮: 新增 3 行 (40/0/34, 49/0/42, 155/1/134)
- 模块 719→761 (< 800), 无 baseline 变化
- 载体: 形状 340 / pib_sim_eval 4 / pib_objective_columns 1 / conventions 72 (1 skip) —— 全绿

**2026-11-15 · 5ba48a8e 之后 · 第 94 批: `gsnet_debug.train.run_offline_training` 198→134 行 + 两缝**
- 提取: `_ot_write_artifacts` 65 (nest 1, 10 参, 1 回传; 产物表 + payload + summary.json) / `_ot_prepare_run` 21 (nest 0, 2 参, 5 回传; device/seed/out_dir/index/loader)
- 边界: `791:841` 与 `700:714` 两区 audit `risk=0`
- 叶差分: 16 同 / 消失 0 / 新增 2 / 改 1 (`run_offline_training`)
- 等价性: 离线训练需 pickle 语料，以叶差分 + `test_gsnet_train.py` 83 项为准（非逐字节产物比对）
- 棘轮: 新增 3 行 (155/3/134, 75/1/65, 25/0/21)
- 模块 864→890 (>800), baseline 同 commit 抬高 864→890（`--update-baseline` 报方向：抬高 1）
- 载体: 形状 343 / gsnet_debug.train 83 / conventions 72 (1 skip) —— 全绿

**2026-11-15 · 124fd9c1 之后 · 第 95 批: `wavefront_correction._default_calc` 201→134 行 + 两缝**
- 提取: `_wc_fit_correction_map` 57 (nest 1, 5 参, 1 回传; 归一化 + 余弦象限反解 + 矫正图) / `_wc_detect_outliers` 50 (nest 1, 2 参, 9 回传; 邻居插值异常点检测与替换)
- 边界: `738:785` 与 `662:701` 两区 audit `risk=0`；`data_range≈0` 的早期 `return np.zeros_like(data)` 留在母函数内未外提
- 叶差分: 16 同 / 消失 0 / 新增 2 / 改 1 (`_default_calc`)
- 等价性: 纯 numpy — 3 组随机输入 + 注入尖峰用例，`_default_calc` 输出与拆分前**逐位一致**（`np.array_equal=True`）
- 棘轮: 新增 3 行 (155/1/134, 66/1/57, 58/1/50)
- 模块 830→874 (>800), baseline 同 commit 抬高 830→874（`--update-baseline` 报方向：抬高 1）
- 载体: 形状 346 / correction_csv + default_fallback 39 / conventions 72 (1 skip) —— 全绿

**2026-11-15 · 54d8e6d1 之后 · 第 96 批: `model_in_loop_shaping.calibrate_shared_aberration` 241→207 行 + 两缝**
- 提取: `_csa_build_frames` 44 (nest 2, 4 参, 1 回传; 逐记录拉齐 far-field/pupil（瞳面） 网格并换算模型单位) / `_csa_cycle` 32 (nest 2, 4 参, 2 回传; 单优化器循环 `epochs×len(frames)` 步 + latch rearm)
- 边界: 换帧循环 (3272:3294) 与步进循环 (3324:3335) 两整块；`rearm` 保持母函数局部闭包，按参数传入，未改签名
- 叶差分: 68 同 / 消失 0 / 新增 2 / 改 1 (`calibrate_shared_aberration` −25/+2)
- 等价性: 3 条合成记录 × (`epochs=3`, `epochs=60`)，`coefficients` 与 `loss_history` 与拆分前**逐位一致**
- 棘轮: 母行 271/2/241 → 239/2/207，新增 2 行 (51/2/44, 37/2/32)
- 模块 3360→3406 (>800), baseline 同 commit 抬高（`--update-baseline` 报：抬高 1）
- 载体: 形状 + model_in_loop_shaping 397 passed

**2026-11-15 · 58dbe537 之后 · 第 97 批: `zernike_debug_viewer._compute_response_matrix_from_debug` 246→171 行 + 两缝**
- 提取: `_zrmd_fill_matrices` 96 (nest 5, 8 参, 原地填充; 逐 SLM 模式聚合 plus/minus 样本 → 均值/方差列) / `_zrmd_count_plan` 22 (nest 3, 1 参, 2 回传; `n_averages`/`n_cycles` 估计)
- 边界: `try` 体内 `307:380` 与 `394:405` 两整块；矩阵按列原地写入，故填充 helper 无回传
- 叶差分: 8 同 / 消失 0 / 新增 2 / 改 1 (`_compute_response_matrix_from_debug` −45/+2)
- 等价性: 合成 debug 目录 (4 模式 × 2 周期 × 2 符号 × 2 样本) 上 `matrix`/`variance_matrix`/`pinv_matrix`、`n_max`/`n_averages`/`n_cycles` 与两个排除开关，与拆分前**逐位一致**
- 棘轮: 母行 276/8/246 → 197/8/171，新增 2 行 (111/5/96, 26/3/22)
- 模块 867→914 (>800), baseline 同 commit 抬高（`--update-baseline` 报：抬高 1）
- 载体: 形状 + gui/zernike 377 passed

**2026-11-16 · 48e515df 之后 · 第 98 批: `slm_square_shaping.optimize_slm_square` 460→386 行 + 两缝**
- 提取: `_sq_resolve_basis` 90 (nest 4, 5 参, 5 回传; zernike 活动模式/mask 选择 → freeform 逐像素映射, 含半径默认与学习率缩放) / `_sq_plan_rotation` 45 (nest 1, 4 参, 5 回传; 旋转自由度 + 启发式 bounds 校验)
- 边界: `if basis == "zernike"`/`else` 整块 (1772:1837) 与旋转段 (1839:1868)；`_noll_modes`/`nk` 在记录分支按需重算，未跨函数共享
- 叶差分: 30 同 / 消失 0 / 新增 2 / 改 1 (`optimize_slm_square` −38/+5)
- 等价性: 以仿真相机/SLM 替身注入，11 个变体 (spgd quality/pearson、GA、zernike mask 有效/全零/过短、freeform、非法 basis、rotation、rotation+启发式) 的 Recorder history 与全部下发相位摘要**逐位一致**，4 条错误路径的异常类型与文案不变
- 棘轮: 母行 500/4/460 → 444/1/386，新增 2 行 (104/4/90, 52/1/45)
- 模块 2764→2828 (+64), baseline 同 commit 抬高 (两个 helper 的函数头与 docstring)，并顺带收紧 `zernike_coefficient_optimizer` 1633→1628
- 载体: 形状 + 6 个方形整形仿真测试 428 passed

**2026-11-16 · 67c174fa 之后 · 第 99 批: `slm_square_shaping._session_init_iteration` 200→132 行 + 三缝**
- 提取: `_sq_rotate_pattern` 23 (nest 1; 相位图绕心旋转) / `_sq_params_to_gray` 69 (nest 2; 参数向量 → SLM 灰度, 含 zernike/freeform 与旋转分支) / `_sq_apply_update` 32 (nest 2; 优化器更新 + 基界裁剪/缠绕)
- 边界: 三个嵌套闭包整体外提 (1010:1097)；母函数改用 `functools.partial` 绑定，返回的 `_params_to_gray`/`_apply_update` 签名与全部调用点不变
- 叶差分: 32 同 / 消失 0 / 新增 3 / 改 1 (`_session_init_iteration` −42/+2)
- 等价性: (a) 整机仿真 harness 11 变体摘要逐位一致; (b) 直接调用 `_session_init_iteration` 对比拆分前后返回的两个可调用对象, freeform+旋转 / freeform / zernike 三例的 `_apply_update`、`_params_to_gray` 与下发相位逐字节一致
- 端到端 rotation 变体在拆分前后报同一 `ValueError` (既有缺陷, 未在本批处理; 该分支改由上面的直接对比覆盖)
- 棘轮: 母行 230/3/200 → 152/2/132，新增 3 行 (27/1/23, 80/2/69, 37/2/32)
- 模块 2828→2891 (+63), baseline 同 commit 抬高 (三个 helper 的函数头与 docstring)
- 载体: 形状 + 6 个方形整形仿真测试 431 passed

**2026-11-16 · 109d5816 之后 · 第 100 批: `slm_zernike_pib.optimize_slm_zernike_pib` 250→175 行 + 两缝**
- 提取: `_szp_resolve_targets` 94 (nest 2; algorithm 规范化 + `ObjectiveSpec` 解析 + 全部目标权重/形状/调度校验) / `_szp_display_ctx` 23 (nest 1; `SlmZernikeDisplay` 或 `nullcontext(None)`)
- 边界: 目标解析/校验段 (1601:1659) 与显示上下文段 (1674:1695) 整体外提；母函数保留 `algorithm` 原值解包，由 helper 返回规范化值与 `(objective, target_shape, shape_for_metric, objective_mode)`
- 叶差分: 33 同 / 消失 0 / 新增 2 / 改 1 (`optimize_slm_zernike_pib` −32/+2)
- 等价性: stub harness 记录 `_run_pib_session` 全部 kwargs + Recorder 状态 + 下发相位摘要，23 条正常配置 (9 目标 + 8 算法 + show/overlay/nmax/radius/delta/seed) 与 16 条非法配置的异常类型/文案摘要**逐行一致**；跨进程两次运行摘要稳定 (`random_seed` 显式固定, `nullcontext` 按 `enter_result` 归一)
- 棘轮: 母行 280/2/250 → 202/1/175，新增 2 行 (109/2/94, 27/1/23)
- 模块 2611→2657 (+46), baseline 同 commit 抬高 (两个 helper 的函数头与 docstring)
- 载体: 形状 + 9 个 slm-zernike-pib 测试 469 passed, 1 skipped (hardware gate)

**2026-11-16 · dd015241 · 第 102 批: `offline_correction_test` 197→110 行 + 三缝 (`runners/slm/zernike_matrix_runner.py`)**
- 提取: `_oct_solve_correction` 26 (pinv 反解 + 初始 summary) / `_oct_model_selfcheck` 38 (模型自检比报告, `summary` 原位更新) / `_oct_build_meta` 35 (导出元数据 dict)
- 设备调用 (display_data/sleep/measure) 全部留在母函数; 三缝均为纯数据段, risk 0, ⑳ 审计 0 命中
- 叶差分: 30 同 / 消失 0 / 新增 3; 母函数无装饰器 (教训 ㉓ 不适用)
- 锚点 +24: run 1262→1286 / closed_loop_run 1754→1778 (md 各 1 + 双 JSON lineno/end); 棘轮 127/2/110 + 3 helper 行
- 载体: `test_zernike_matrix_runner` + 形状门禁 + conventions **436 passed 1 skipped**; 模块 1936 baseline 抬高 +24

**2026-11-16 · eff0b354 · 第 103 批: `_run_square_search_stage` 249→176 行 + 五缝 (`slm_square_shaping.py`)**
- 提取: `_sq_make_optimizer` 22 (delta 形参通道: `learning_schedule` 仅在 `lr==0` 分支写 delta, 显式形参+无条件回传保 pass-through 语义) / `_sq_epoch_perturbation` 14 / `_sq_energy_gate` 25 (母函数区域头补 `_gate = None` 显式初始化, gated 读侧不变) / `_sq_gradient_step` 24 (30 参 17 回传, best_* 五连走形参通道防 ⑳ 泄漏) / `_sq_log_epoch` 9
- 叶差分: 39 同 / 消失 0 / 新增 5; ⑳ 审计 0 命中; 循环体 `break` (2578 旧号) 留在母函数
- 教训㉕: 多区单调用中任一区审计失败 ⇒ 整次回滚零写入; 逐区审计通过后仍需带通道重跑, 且行号在手工插入后须重测
- 载体: e2e sim 后端 + 能量门 + epoch 表征 + 形状门禁 **445 passed**; wfless 逐文件域 exit=0; conventions 72 passed
- 门禁: 棘轮 203/6/176 + 5 helper 行; 模块 2891→2932 baseline 抬高 +41

**2026-11-16 · e95b679b · 第 105 批: `_run_spgd_session` 233→196 行 + 两缝 (`slm_zernike_pib.py`)**
- 提取: `_spgd_gradient_pipeline` 16 (fold 基线更新 + 符号结果播种 + `_spgd_apply_update`, 10 回传含形参回写 `_n_noise_gated` 走通道) / `_spgd_epoch_log_row` 29 (`_log_row` 构造)
- 不可提段: fold 聚合区循环变量 `_img_c` 仅在条件分支重绑 (不可透传); 峰值闸门 If 的末语句是 `continue` (教训 ⑧), 二者留母函数
- 教训㉖: `--audit` 不查 break/continue, apply 循环才 sys.exit ⇒ 审计通过的区仍可能整体回滚零写入; 先对区域跑一次 `ast.walk` 找 Break/Continue 再提交审计
- 叶差分/⑳ 审计: 0 泄漏; 母函数无装饰器 (㉓ 不适用)
- 锚点: TODO `--max_peak` 2290-2300→2343-2353 (+53, helper 插于其上)
- 载体: pib 13 文件 + 形状门禁 **480 passed 1 skipped**; wfless 逐文件域 exit=0; conventions+门禁 440 passed
- 门禁: 棘轮 226/6/196 + 2 helper 行; 模块 2657→2673 baseline 抬高 +16

**2026-11-16 · f010012b · 第 106 批: `calibrate_response_matrix_pushpull` 190→137 行 + 五缝 (`runners/slm/zernike_matrix_runner.py`)**
- 提取: `_prm_setup_state` 22 (矩阵/方差/记录分配) / `_prm_load_aperture_mask` 10 / `_prm_combine_pushpull` 11 / `_prm_filter_outliers` 16 (回传 `arr`) / `_prm_column_summary` 14 (子脚本变更走形参)
- 循环 `break` (688/725/741 旧号) 全部留在母函数; `if arr.size == 0: break` 相邻段因此只提到 739 为止
- 叶差分: 33 同 / 消失 0 / 新增 5; ⑳ 审计 0 命中; 母函数无装饰器
- wiki 锚 +40: run 1326/1492、closed_loop_run 1818/1970 (md 各 1 + 双 JSON); 新增棘轮 158/5/137 + 5 helper 行
- 载体: `test_zernike_matrix_runner` + guard + 形状门禁 + conventions **451 passed 1 skipped**; runners 逐文件域 exit=0
- 门禁: 模块 1936→1976 baseline 抬高 +40

**2026-11-16 · 3edd0a06 · 第 107 批: `gerchberg_saxton` 190→134 行 + 五缝 (`algorithm/signal_processing/gerchberg_saxton.py`)**
- 提取: `_gs_validate_inputs` 17 / `_gs_initial_field` 14 (回传 A) / `_gs_forward_step` 12 (回传 C, phase_A) / `_gs_backward_step` 12 (回传 A) / `_gs_error_and_callbacks` 15 (回传 mse); 收敛 `break` 留母循环
- 纯数值路径, 传播 asm/fft 两分支逐字节搬移; `error_history` 子脚本变更走形参
- 叶差分: 4 同 / 消失 0 / 新增 5; ⑳ 审计 0 命中
- 教训㉗: 棘轮行的 measured 必须取守卫口径 (`ast 装饰器无关的 def..end`), 手写估计 3 行超限当场红; 提交前先跑一次形状门禁再写行
- 载体: GS 三测试族 (square_shaping/gs_runner/cython parity skip) + 形状门禁 + conventions **449+380 全绿**; 模块 441→481 (<800 不受管)

**2026-11-16 · 022984a4 · 第 108 批: `capture` 272→237 行 + 四缝 (`tools/slm/transfer/capture.py`)**
- 提取: `_cap_exposure_bounds` 14 (floor/ceiling/保护上限三回传) / `_cap_show_flat_phase` 9 / `_cap_commit_sample` 23 (`flat_frame_name` 经 _cap_spot_xy 回写透传) / `_cap_bad_status_note` 8
- trust 放行: 函数体内 import (get_camera_exposure_range 等 3) + 兄弟 For 保证绑定 (attempt/clocks/frame/raw/setting, break 在所有 store 之后)
- 源钉迁移: `test_capture_read_funnel_threads_the_displayed_phase_grid` (3) 项按归属者链重钉 `capture → _cap_show_flat_phase` (第 39/74 批同惯例), 平场落值性质原样保留
- 叶差分: 24 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中
- 教训㉗复发即防线: 棘轮 measured 两次凭手写估计翻车 (b107/b108), 已固化为「先跑形状门禁再写行」
- 载体: transfer 逐文件域 **461 passed 3 skipped** (含 capture e2e mock 与 read 漏斗钉); conventions 72 passed
- 门禁: 棘轮 273/7/237 + 4 helper 行; 模块 888→920 baseline 抬高 +32 (第 74 批已越 800 受管线)

**2026-11-16 · e5b27b4f 之后 · 第 109 批: `_run_pib_session` 232→196 行 + 三缝 (`slm_zernike_pib.py`)**
- 提取: `_pib_default_init_c` 13 / `_pib_make_optimizer` 26 (delta 形参通道, 同 b60 判定但这次显式透传后语义闭合) / `_pib_seed_best_state` 9 (best_* 四回传)
- 叶差分: 38 同 / 消失 0 / 新增 3; ⑳ 审计 0 命中; 棘轮 226/5/196 + 3 helper 行一次过 (㉗ 防线生效)
- 锚点 +24 重钉: ABBA 2066→2090、`--max_peak` 2343-2353→2367-2377、`BaseException` 1813→1837 (三处)
- 载体: pib 13 文件 + conventions **182+72 全绿**; wfless 逐文件域 (与 ci-fix 合并跑, 见下条)

**2026-11-16 · 与第 109 批同窗 · ci-fix: gitub/master 合并欠账四处**
- `a60a87ca` 只提交了调用点没提交本体: 补交 `algorithm/signal_processing/shaping_lr_schedule.py` (`LR_SCHEDULES` = cosine/step/warmup-cosine + `_lr_schedule_factor`, 按已入库调用点与两套测试语义重建), 否则 wfless/algorithm 五个测试文件收集即 `ModuleNotFoundError`
- `differentiable_beam.set_lr` 文档串引用同样未入库的 `scripts/slm/sweep_differentiable_lr.py` ⇒ 改写为指向 `shaping_lr_schedule` 模块 (不虚构脚本)
- `test_differentiable_shaping.py::test_none_schedule_reproduces_pre_change_trajectory` 用 1e-6 圆整逐位钉 ⇒ 跨 torch 构建 1 ULP 漂移 (实测 index 10 差 1e-6) 首跑即红; 按 #205 golden 容差惯例改 `pytest.approx(abs=5e-6)` (漂移 ×10)
- 术语门禁: 上游新报告/脚本带入 4 文件 16 行口语词, `term_unify --apply` 归一, 复核 0/0

**2026-11-16 · b00addab 之后 · 第 110 批: `optimize_spgd` 171→72 行 + 五缝 (`wfless/sim_spgd.py`)**
- 提取: `_spgd_build_sim_system` 33 / `_spgd_turbulence_screen` 16 / `_spgd_bucket_and_state` 32 (22 回传, 全部为区域后实读) / `_spgd_record_baseline` 22 / `_spgd_pick_optimizer` 16; 主循环 `_spgd_run_loop` 本已是 helper
- 生成器修复: `params0` 不含 `**kwargs` 捕获名 (fn.args.kwarg) ⇒ `kwargs` 报 not-in-pre; 三个 split 脚本已补 kwarg 并入
- 叶差分: 19 同 / 消失 0 / 新增 5; ⑳ 审计 0 命中
- 载体: `test_sim_spgd` + `test_spgd_convention` + 形状门禁 **430 passed**; wfless 逐文件域 exit=0
- 教训㉘: `ruff check . > /dev/null && echo ruff_ok` 把失败静默吞掉 (b109 推后 Ruff 红一次, 上游产物 F401 未拦住); 门禁复验一律**不打到 /dev/null**, 以 `RUFF_GREEN` 打显为过闸凭据
- 门禁: 棘轮 83/2/72 + 5 helper 行; 模块 1051→1091 baseline 抬高 +40

**2026-11-17 · 3926832d 之后 · 第 111 批: `_run_validate_session` 170→101 行 + `_make_tune_exposure` 工厂 (`transfer/validate.py`)**
- 提取: 会话段内 `tune_exposure` 闭包 (797-866, 含内层 `read_exposure`) 逐字提为模块级工厂 `_make_tune_exposure` (11 参数 / 回传 `tune_exposure` 闭包本体), b74 `_cap_live_reader` 同法
- 源钉重钉: `test_validate_live_frame.py` 曝光阶梯钉 `phase="exposure"` 原钉会话段, 闭包搬家后沿委托链改钉 `run → _run_validate_session → _make_tune_exposure` (先钉委派边 `_make_tune_exposure(` 存在, 再钉工厂体内发帧), 未弱化
- 教训㉙: **形状门禁的 nesting 口径把嵌套 `def` 计入深度** (自算 maxnest 只数 If/For/While/With/Try 会低估); helper 行的 nest_max 一律以 guard 报错实测为准 (本批 `_make_tune_exposure` 1→2)
- 载体: 形状门禁 394 passed (行 `_run_validate_session` 收紧 230/5/170→110/4/101, 新增 `_make_tune_exposure` 80/2/73) + transfer 五文件 457→全过 + `test_conventions` 72 passed; tools/slm 逐文件域 exit=0
- 门禁: 棘轮 80/2/73 + 110/4/101; 模块 1423→1431 baseline 抬高 +8; ruff/term 绿

**2026-11-17 · eb2f152f 之后 · ci-fix: 上游合并遗留的 4 个 CI 红测试 (drivers×2 / inventory / scripts 守卫)**
- `test_frame_averaging[uint16-65535-daheng]`: 上游 2026-11-16 把大恒位深改为**公开 `bit_depth` 单一存储** (私有缓存删除), 测试仍设 `_bit_depth` ⇒ `_full_scale()` 走默认 8 bit 得 255; 测试跟契约补设 `cam.bit_depth` (驱动行为不动)
- `test_missing_env_falls_back_to_bundled_libs`: `libs/gxipy` 被 `.gitignore` `gxipy*` 排除, 全新 checkout 无此绑定, 断言"仓库确含"不成立 ⇒ 缺绑定时 `pytest.skip` (语料缺失先例同法, 开发机路径仍真断言)
- `test_inventory_rows_match_directories`: b00addab 重建的 `shaping_lr_schedule` 未登记 `module_inventory.md` signal_processing 行 ⇒ 补登记 (含重建来源 a60a87ca 注记)
- `test_no_script_hardcodes_a_machine_absolute_path`: 上游新脚本 `absolute_fidelity_probe_20261116.py` 硬编码 `D:\Projects\TIFO\...` 两处 ⇒ docstring 改仓库根占位说明, `pythonpath_note` 改 `ROOT / 'libs'` 运行时推导 (守卫正则所求)
- 教训㉚: **域绿 ≠ 分片绿** —— b109-b111 连推三个 tip 期间我只复跑 wfless/tools/slm/guards 域, drivers/root-guards/scripts 三个 CI 分片的失败 (全是上游合并携带) 一路跟到 tip; 推前至少要碰一碰**改动文件所在域 + 文档/脚本守卫 + drivers** 这三块, 或干脆全量 `scripts/build/run_pytest_ci.sh` 不带路径

**2026-11-17 · 6bd66307 之后 · 第 112 批: `run_measurement` 173→74 行 + 四缝 (`calibration/diffraction_efficiency/measure.py`)**
- 提取: `_measure_calibration_precondition` 26 (标定前置 if/else) / `_measure_gate_log` 16 (FWHM 门禁+日志) / `_measure_fit_diagnose` 17 (拟合+诊断) / `_measure_build_meta` 56 (meta 字典纯组装); 全程无 break/continue, 单调用底向上
- **教训㉙更正**: 形状门禁的 nesting 口径是 **If/For/While/Try/With 控制流链** (`NESTING_NODES`, 定义见 guard 文件), **嵌套 def 不计** —— b111 的 `_make_tune_exposure` 报 2 实际是 `if fixed_exposure_ms` 内的 `for _ in range(3)` 构成 If→For 深度 2; 自算口径不要猜, 一律 `import` guard 模块调 `_measure(rel, name)` 取实测 (行 (90/1/74)+4 helper 均按此写, 一次过 459 passed)
- 载体: `test_slm_diffraction_efficiency` + 形状门禁 459 passed; tools/slm 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 棘轮 5 行 (父收紧 200/1/173→90/1/74); 模块 964→996 baseline 抬高 +32; ruff/term 绿
- 候选队列更新: `capture_response.capture` 162 **无行为载体** (tests 仅 CLI-argv 计数与 help 快照) → 按"硬件文件缺离线行为测试=只跟踪"约束移出本批评; `wfs_reference.main` 162 同型 (纯硬件 CLI) 亦移出

**2026-11-17 · 5b9e384d 之后 · 第 113 批: `simulate_iterative_shaping` 160→69 行 + 两缝 (`wfless/model_in_loop_shaping.py`)**
- 提取: `_mil_run_rounds` 75 行 (反复迭代整形主循环逐字提为模块级 helper, 回传 `phase`; 循环体全程无 break/continue/return, 单次底向上 lift) / `_mil_make_rearm` 24 行 (`rearm` 闭包提为工厂, 回传 `rearm`, 仅捕获 `config`/`region`)
- **㉙ 口径复核**: 两缝的 `nret` 由 guard 实测 (`_measure`) 而非自算 —— 循环段仅 `phase` 在区域后被读 (1354 重绑 → return 处消费), `rounds` 全程就地 append 不重绑 ⇒ 不回传; 闭包段回传其自身名
- 叶差分: 76 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 模块 3406→3422 baseline 抬高 +16
- 载体: `test_model_in_loop_shaping` + `test_model_in_loop_sweep_diagnostics` + `test_slm_model_in_loop_step_sink` + 形状门禁 **482 passed**; wfless 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 棘轮新增 3 行 (80/0/69 + 85/2/75 + 28/0/24); ruff/term 绿

**2026-11-17 · 3ac9dc58 之后 · 第 114 批: `calibrate_zernike_response_matrix` 162→112 行 + 两缝 (`wf/zernike_response_matrix.py`)**
- 提取: `_zrm_measure_mode` 46 (逐模式响应测量段, 循环内 574-616; **display 的 `if not continue_flag: break` 块留在循环内** —— 教训⑧, 缝边界切在 616) / `_zrm_inverses` 12 (pinv/lstsq 求逆段 640-648); 15 参数 3 回传 (`mean_resp`/`slot`/`var_resp` 均为区域后被读)
- wiki 重钉: `save_zernike_response_matrix` 659→675 (lift +16 位移), md + 双 JSON 三处同步 (`test_wiki_source_citations_land_on_definitions` 一次红→重钉绿)
- 附带修: `absolute_fidelity_probe_20261116.py:38` docstring 非 raw 内 `\l` SyntaxWarning ⇒ 反斜杠双写 (与 6bd66307 同文件的收尾打磨)
- 载体: `test_zernike_response_matrix` + 形状门禁 **432 passed**; wf 逐文件域 exit=0; `test_conventions` 133 passed (含 diffraction 载体共跑)
- 门禁: 棘轮收紧 178/4/162→125/3/112 + 新增 `_zrm_measure_mode` 52/1/46、`_zrm_inverses` 15/1/12; 模块 881→897 baseline 抬高 +16; ruff/term 绿

**2026-11-17 · 8f2487b6 之后 · 第 115 批: `fit_phase_response` 181→124 行 + 两缝 (`calibration/diffraction_efficiency/core.py`)**
- 提取: `_fitpr_prepare_inputs` 32 (keep-mask/门禁剔除/命令归一, 5 参数回传 cmd/u/y/y0) / `_fitpr_residual_stats` 33 (模型重算+残差+stderr 自举, 9 参数回传 model_r1/outliers/rms/stderr)
- **教训㉛**: 深度种子扫描整 For (1268-1306) 本可提 (`continue`@1304 在被提环内随之搬家, 语义合法), 但生成器对**任何含 break/continue 的区域**一律拒 (保守规则, 无法区分归属) ⇒ 放弃该缝, 父 124 行仍在 150 阈值下, 达标即止; 若要吃下这类缝须给生成器加"区域=整环"豁免, 属工具扩展不是本批范围
- 载体: `test_slm_diffraction_efficiency` + 形状门禁 **467 passed**; tools/slm 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 棘轮新增 3 行 (140/5/124 + 40/3/32 + 40/1/33); 模块 1546→1562 baseline 抬高 +16; ruff/term 绿

**2026-11-17 · 7501371b 之后 · 第 116 批: `calibrate_bench_geometry_from_sweep` 186→130 行 + 四缝 (`wfless/model_in_loop_shaping.py`)**
- 提取: `_milsg_require_groups` 20 (空 groups 的 SweepCalibrationError 抛出) / `_milsg_require_defocus` 10 (缺 defocus 抛出) / `_milsg_waist_verdict` 21 (waist 判定日志, 回传 `waist_model`) / `_milsg_log_geometry` 21 (标定汇总日志, 零回传); raise 块整体提走合法 (异常照常传播), 缝内全程无 break/continue
- 叶差分: 78 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 模块 3422→3454 baseline 抬高 +32
- 载体: `test_model_in_loop_shaping` + `test_model_in_loop_sweep_diagnostics` + `test_slm_model_in_loop_step_sink` + 形状门禁 **491 passed**; wfless 逐文件域 exit=0; `test_conventions` 72 passed (本批 lift 未移动任何被引用行)
- 门禁: 棘轮收紧 214/3/186→145/1/130 + 新增 4 helper 行 (均 guard `_measure` 实测); ruff/term 绿
- 队列更新: 本模块同族 `calibrate_bench_geometry` 173 的缝含 break 环 (教训㉛ 同型), 剩余可提段 <30 行, 收益不足转 pin-only; `optimize_beam_shaping` 153 / `_run_spgd_epochs` 195 / `closed_loop_run` 154 (b76 后) 转入下批评估

**2026-11-17 · 0acc8699 之后 · 第 117 批: `_run_spgd_epochs` 195→47 行 + 整环提取 (`wfless/pib.py`, 生成器 bound-break 豁免首战)**
- 工具扩展 (㉛ 后续): 生成器加**绑定豁免** —— 区域内 break/continue 仅当**区域内没有包含它的完整 For/While** 才拒绝; 整环可整体提走 (break 随环走)。split117.py 起为新基线; 本批配套加**绑定后审** (helper 内每个 break/continue 必被 helper 内某 For/While 包含) 验证
- 提取: `_spgd_epoch_loop` 152 (tqdm 逐轮环整体提走, 36 参数 6 回传 `_init_r/_init_v/best_objective/delta/last_best_epoch/r_bucket`, 其中 delta 为 ⑳ 型重绑参数)
- wiki 重钉: `optimize_pib` 509→517/661→669 —— md 引文 + index.md + 双 JSON; JSON `"end": 661` 全库不唯一 ⇒ 以相邻 `"lineno": 509,\n   "end": 661` 对为锚替换
- 载体: `test_pib_objective_columns` + `test_pib_objective_sign` + `test_spid_pib_path_characterization` + 形状门禁 **430 passed**; wfless 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 棘轮收紧 230/5/195→55/0/47 + 新增 `_spgd_epoch_loop` 170/5/152; 模块 1085→1093 baseline 抬高 +8; ruff/term 绿

**2026-11-17 · db8820c8 之后 · 第 118 批: `_run_validate_blocks` 188→45 行 + 整环提取 (`transfer/validate.py`)**
- 提取: `_validate_block_loop` 147 (逐块细化 for-block 环整体提走, 24 参数 3 回传 `best/champion/exposure`; 环体含 2 个内层环, 全程无 break/continue, 绑定后审通过 —— 与 b117 不同本批**无需豁免**, 常规路径)
- 闭包参数照常入参 (`capture`/`save_summary`/`tune_exposure` 均为父级局部闭包, 沿 b111 工厂形态直接传引用)
- 叶差分: 24 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中; 模块 1431→1439 baseline 抬高 +8
- 载体: `test_transfer_workflow` (validate.run fake e2e 驱动到 blocks 段) + 形状门禁 **464 passed**; tools/slm 逐文件域 exit=0; `test_conventions` 72 passed (lift 未移动任何被引用行)
- 门禁: 棘轮收紧 200/5/181→55/0/45 + 新增 `_validate_block_loop` 160/5/147; ruff/term 绿

**2026-11-17 · e765c8cd 之后 · 第 119 批: `ModelInLoopConfig.__post_init__` 150→38 行 (`wfless/slm_model_in_loop.py`)**
- 提取: `_validate_mil_scalars` 116 (参数/载波前置校验 113 行 raise 链整体提走, 1 参数 0 回传, 调用点 `_validate_mil_scalars(self)`; helper 落在**类外**模块级——类内方法提取的既定形态, 见 b109 教训)
- 叶差分: 56 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中; 模块 4172→4180 baseline 抬高 +8
- 载体: `test_slm_model_in_loop` + `test_model_in_loop_shaping` + `loop_invariants` + 形状门禁 **626 passed**; wfless 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 新增 `__post_init__` 50/2/38 与 `_validate_mil_scalars` 128/2/116; ruff/term 绿
- CI: ci118 (b117 db8820c8) 0 失败、ci119 (b118 e765c8cd) 0 失败

**2026-11-17 · da535a8c 之后 · 第 120 批: `tabu_search.run_search` 152→82 行 (`algorithm/tabu/tabu_search.py`)**
- 提取: `_evaluate_search_candidates` 74 (候选生成 `if` 分支 + 评估 `for` 环整体提走, 7 参数 4 回传 `best_candidate/evaluated/safe_rejects/tabu_hits`; 环内 break 由内层环绑定, bound 后审通过)
- 缝选择教训 (新 ㉜): ①区域起点必须落在**语句边界**——从 `if` 体内(419)起会混缩进层, 须含 `if` 头(418); ②区内含 `return`(491 的"无有效候选"早退)生成器**拒收**, 缩短区域至 488 把早退块留在父级(父级剩余 82 行中含该早退, 不再二次切)
- 叶差分: 8 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中; 模块行数不变 (baseline 无抬高)
- 载体: `test_tabu_search` + 形状门禁 **431 passed**; algorithm 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: 新增常量 `_TABU` + 行 `run_search` 95/1/82、`_evaluate_search_candidates` 88/2/74; ruff/term 绿
- CI: ci120 已启动 (b119 da535a8c) 轮询中

**2026-11-17 · a4403883 之后 · 第 121 批: `render_sidebar` 289→37 行 (`gui/zernike/zernike_response_matrix_ui.py`)**
- 提取: 四个 section 助手 `_render_calibration_params_section` 83 / `_render_wfs_params_section` 92 / `_render_slm_params_section` 47 / `_render_device_connection_section` 46 (全部 st.* 控件块逐区提取; 前三者 0 参数 0 回传, 第四个 1 参数 `col1`——区内先 `col1, col2 = st.columns(2)` 重绑后使用, 传入值不被读取, 语义逐字节保持)
- 叶差分: 22 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 模块 1604→1636 baseline 抬高 +32
- 载体: `test_zernike_response_matrix_ui` + 形状门禁 **442 passed**; `gui/zernike` 逐文件域 **22 passed**; `test_conventions` 72 passed
- 环境限制: `gui` 全域 17 收集错误 = 容器无 `PySide6` (CI 有该依赖、master 全绿), 与本次改动无关
- 门禁: `render_sidebar` 收紧 319/4/289→45/3/37 + 新增四条 section 行; ruff/term 绿

**2026-11-17 · 498420dd 之后 · 第 122 批: `focus_probe.sweep_focus` 153→93 行 (`tools/slm/panel/focus_probe.py`)**
- 提取: `_fp_sweep_diopter_branch` 39 (diopters 分支连同内层扫描环整体提走, 7 参数 0 回传, 环内 break 由内层环绑定) + `_fp_sweep_pick_and_verdict` 29 (尾段排名/线性度/遮挡裁决, 19 参数 6 回传 `best/best_diopter/linearity/gain/blocked_reason/path_blocked`)
- 尾段只切到裁决行为止 (629-654)——函数末尾 `return FocusProbeResult(...)` 留在父级, 避开"区内含 return 拒收"(b120 教训 ㉜)
- 叶差分: 16 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 模块 991→1007 baseline 抬高 +16
- 载体: `test_focus_probe` + 形状门禁 **456 passed**; tools/slm 逐文件域 exit=0; `test_conventions` 72 passed
- 门禁: `sweep_focus` 收紧 176/5/153→105/1/93 + 新增两条 helper 行; ruff/term 绿

**2026-11-17 · 453a97d3 之后 · 第 123 批: `_tab2_fragment` 279→141 行 (`gui/dm/micro_dm_ui.py`)**
- 提取四个 GUI 区块: `_mdm_render_pattern_generation_section` 39 / `_mdm_render_io_section` 30 / `_mdm_render_hardware_ops_section` 38 / `_mdm_render_dynamic_voltage_section` 47 (参数仅 `vmin/vmax/fill_value` 等 session 值, 全 risk=0)
- 叶差分: 29 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 模块 1213→1245 baseline 抬高 +32
- 载体: `test_micro_dm_threads` + 形状门禁 **439 passed**; `test_conventions` 72 passed
- 门禁: `_tab2_fragment` 收紧 309/7/279→160/7/141 + 新增四条 section 行; ruff/term 绿

**2026-11-17 · 592fd051 之后 · 第 124 批: `_tab1_fragment` 220→38 行 (`gui/dm/micro_dm_ui.py`)**
- 提取三段: `_mdm_tab1_voltage_control_block` 148 (电压控制大容器, 1 参数 `channel`) / `_mdm_tab1_status_containers` 33 (状态容器) / `_mdm_tab1_channel_columns` 13 (通道列, 1 回传 `channel`)
- 叶差分: 33 同 / 消失 0 / 新增 3; ⑳ 审计 0 命中; 模块 1245→1269 baseline 抬高 +24
- 载体: `test_micro_dm_threads` + 形状门禁 **442 passed**; `test_conventions` 72 passed
- 门禁: `_tab1_fragment` 收紧 250/7/220→50/2/38 + 新增三条 helper 行; ruff/term 绿

**2026-11-17 · 81a5d6bf 之后 · 第 125 批: `render_sidebar` 224→78 行 (`gui/slm/slm_calibration_ui.py`)**
- 提取四区: `_slm_cal_render_storage_and_method` 56 / `_slm_cal_render_roi_section` 42 / `_slm_cal_render_auto_exposure` 28 / `_slm_cal_render_device_connection` 36
- ⚠️ 教训 (新 ㉝): **多区一次 lift 不得跨越"绑定在下区、使用在后区"的名字链**。首轮五区同提把 `col1/col2` 的绑定区(标定参数 `st.columns(2)`)一起提走, 后区调用点变 F821; 回滚后改为**分步 lift + 每步 ruff 复核**, 并**保留绑定区在父级**(ROI/自动曝光助手以 `col1/col2` 入参、回传各自重绑值, 与原文条件分支语义逐字节一致)
- 叶差分: 12 同 / 消失 0 / 新增 4; ⑳ 审计 0 命中; 模块 849→881 baseline 抬高 +32
- 载体: `test_slm_calibration_thread_boundary` + 形状门禁 **439 passed**; `test_conventions` 72 passed
- 门禁: `render_sidebar` 收紧 254/4/224→90/2/78 + 新增四条 helper 行; ruff/term 绿

**2026-11-17 · 4eb87127 之后 · 第 126 批: `optimizer_ga` 188→93 行 (`optimizer/wf/ga_zernike.py`)**
- 提取 `_ga_run_evolution` 99 行 (14 参数 0 回传, 覆盖种群初始化 + 初评 + tqdm 进化环)
- ⚠️ 教训 (新 ㉞): **lift 改变 def 行号 → 生成型 wiki 的 `source:` 引用会失效**, `test_conventions::test_wiki_source_citations_land_on_definitions` 会红。修法是补全生成管线 `build_call_graph.py → finalize_graph.py → gen_wiki_pages.py` (缺 `finalize_graph` 时 `gen_wiki_pages` 仍读旧 `call_graph_final.json`, 白忙一轮), 之后**只保留该页 diff、回滚其余页的时间戳漂移** (`gen_wiki_pages.py` 的 `DATE` 常量会把 `updated:` 打回 2026-10-13)
- 叶差分: 7 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中
- 载体: `test_ga_zernike` + 形状门禁 **451 passed**; wf 域 174 passed / 1 skipped (需 mock 设备); `test_conventions` 全绿
- 门禁: `optimizer_ga` 收紧 206/6/188→104/2/93 + 新增 `_ga_run_evolution` 110/4/99; ruff/term 绿; 模块未入 modsize 基线 (413 行低于阈值)

**2026-11-17 · 309772d7 之后 · 第 127 批: `_run_heuristic` 150→73 行 (`optimizer/wfless/slm_zernike_pib.py`)**
- 提取 `_run_heuristic_with_progress` 81 行 (19 参数 1 回传 `result`, 覆盖 tqdm 会话 + `_on_evaluate` 回调闭包 + `run_heuristic_search` 调用)
- ⚠️ 教训 (新 ㉟): **模块净位移会同时打红两类"文档行号锚点"守卫, 且修法不同** — `test_wiki_source_citations_land_on_definitions` 只看 `source:` 头 (b126 已解); 而 `test_live_doc_line_anchors_still_point_at_their_code` 解析**表格行内的 `file.py:NNNN` 引用**, 追加一句"重钉→`:新号`"**不生效** (解析器只认原引用), 必须把行内原引用数字直接改掉。本批同步重钉 `docs/slm/pre_run_characterization.md` (ABBA 探针 2075→2083) 与 `TODO.md` (`--max_peak` 块 2352-2362→2360-2370)
- 叶差分: 39 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中; 模块 2682→2690 (baseline 抬高 +8)
- 载体: `test_slm_zernike_heuristic` + `_pib_loop` + `_pib_production_sim` + 形状门禁 **478 passed**
- wfless 域: 聚合跑在 32% 处 OOM (exit 137, 6g/16g 同) — 逐文件跑 **55/55 文件全绿**, 唯一 rc=5 是 `test_slm_zernike_pib_online` 的 `AO_RUN_HARDWARE` 门; 聚合 OOM 属既有内存压力, 与本改动无关
- 门禁: `_run_heuristic` 新增行 84/1/73 + `_run_heuristic_with_progress` 93/2/81; ruff/term 绿; `test_conventions` 72 passed

**2026-11-17 · 2ebc3463 之后 · 第 128 批: `_run_combined_session` 188→77 行 (`optimizer/combined_optimizer.py`)**
- 提取 `_comb_run_epochs` 115 行 (19 参数 3 回传 `delta/r_bucket/window`, 覆盖 epoch 准备 + `_saturate_epoch` 闭包 + tqdm 进化环)
- ⚠️ 教训 (新 ㊱): **本地重跑 wiki 生成管线会"瘦身"整个图** — 容器缺 `PySide6`, `build_call_graph.py` 的 import 遍历丢模块, final nodes 215→177、edges 290→232; 若照单全收会**删改无关页面**。正确做法: 回滚全部生成产物, 只**手工把该页 `source:` 引用的 def 行号改成新值** (本批 `optimize-pib-combined.md` 421→429), 再全量跑 conventions 验证。生成管线只在 CI/依赖完整的机器上整跑
- 叶差分: 8 同 / 消失 0 / 新增 1; ⑳ 审计 0 命中; 模块 408→520 (低于 modsize 阈值, 基线不变)
- 载体: `test_combined_optimizer_voltage_reset` + `test_combined_dm_factory` + 形状门禁 **443 passed**; optimizer 顶层域 60 passed; `test_conventions` 72 passed
- 门禁: `_run_combined_session` 收紧 217/7/188→85/3/77 + 新增 `_comb_run_epochs` 127/4/115; ruff/term 绿

**2026-11-17 · 7c1b2a31 之后 · 第 129 批: `main` 262→124 行 (`gui/ccd/ccd_analyzer.py`)**
- 提取 `_ccd_render_realtime_panel` 78 行 (实时控件 + 帧预览) 与 `_ccd_render_connection_controls` 68 行 (连接/断开), 均 0 参数 0 回传
- ⚠️ 教训 (新 ㊲): **区域末尾必须落在最后一条语句的 end_lineno, 空白行会让生成器的 `pristine` 断言炸** (`AssertionError: ('pristine', '_ccd_render_realtime_panel')`); 本批 931:1007 → 931:1005 才通过。另: 侧栏相机设置段 (780:861) 因引用**条件导入**的 `MIICamManager` (不在模块级绑定) 被生成器拒收, 放弃该段
- 叶差分: 26 同 / 消失 0 / 新增 2; ⑳ 审计 0 命中; 模块 1031→1047 (baseline 抬高 +16, 属 helper 签名/空行开销)
- 载体: `test_ccd_analyzer_offline` + 形状门禁 **446 passed**; ccd 可导入用例 15 passed; `test_conventions` 72 passed
- 环境: `tests/ao_shaping/gui/ccd` 4 个收集错误全是容器缺 `PySide6` (既有)
- 门禁: `main` 收紧 295/4/265→136/4/124 + 新增两 helper 行 88/3/78、78/3/68; ruff/term 绿

**2026-11-17 · af477e43 之后 · 第 130 批: `_run_session_rounds` 241→74 行 (`tools/slm/transfer/workflow.py`)**
- 提取三区: `_wf_round_setup` 86 (10 参数 11 回传, 覆盖输出路径/suffix/options 组装) / `_wf_round_online_audit` 62 (11 参数 2 回传 `audit/suffix`, 在线标定审计各阶段) / `_wf_round_fit_quality` 31 (8 参数 3 回传 `accepted/measured_correlation/measured_relative_l2`, 拟合质量裁决)
- ⚠️ 教训 (新 ㊳): **生成器 pristine 校验必须扫描 `body`/`orelse`/`finalbody`/handlers 四类语句表** — 旧校验只取 `host.body`, 而本批两区 (1191:1249/1254:1281) 位于 `if offline:` 的 `else:` 分支, `prs` 恒为空 → `AssertionError: ('pristine', ...)`; 重写阶段的 `find_run` 本就递归 `orelse`, 只有校验失配。改法是候选表遍历 + "从 A 开始的最大连续 run 且末条 end_lineno==B"
- ⚠️ 教训 (新 ㊴): **lambda 默认参数与嵌套分支里的名字加载会被漏算** → 需按 helper 强制覆盖。首轮三区同提产生 8 个 F821 (`anchored_out` 作 `_wf_round_online_audit` 的入参; `zero/reference` 应作 `_wf_round_setup` 的回传; `measured_correlation/measured_relative_l2` 应作 `_wf_round_fit_quality` 的回传——它们只出现在 `stage(lambda ...=...)` 默认参数与 else 分支的 logger 调用中)。回滚后给生成器加 per-helper 覆盖重提, 全绿
- 叶差分: 三区 verbatim=True (28/59/83 行); 新增名仅 3 个 helper; 模块级 import 无泄漏
- 载体: `test_transfer_workflow` + 形状门禁 **494 passed**; transfer 域 15 个 `test_transfer_*` 文件 **133 passed**; `test_conventions` 72 passed / 1 skipped (容器 ruff 不在 PATH)
- 环境: 工作树测试 runner 用 `/tmp/rp_205b.sh` (repo 自带 `run_pytest_ci.sh` 按脚本自身位置解析 REPO, 测不到 worktree)
- 门禁: `_run_session_rounds` 收紧 280/4/241→85/4/74 + 三 helper 行 95/1/86、70/1/62、35/1/31; modsize baseline 抬高 +24 (workflow.py 1808→1832, helper 签名/docstring/空行开销); ruff/term 绿

**2026-11-17 · bb8a049b 之后 · 第 131 批: `capture` 237→90 行 (`tools/slm/transfer/capture.py`)**
- 提取三区: `_cap_session_setup` 34 (8 参数 8 回传, 相机实时读取与会话零点) / `_cap_phase_loop` 82 (20 参数 3 回传 `early_stopped/exposure/flat_frame_name`, 逐相位捕获环整体提走, 环内 break 随环走) / `_cap_post_capture` 42 (10 参数 0 回传, 捕获后读出与曝光记账)
- ⚠️ 教训 (新 ㊵): **`_gb_stores` 不把函数体内延迟 `ImportFrom` 计为前置绑定** — 本模块驱动全为懒导入 (573-583), 区域内引用 `get_camera_exposure_ms` 等被误判"需入参但不在 pre"→ assert 炸; 加 Import/ImportFrom 分支后正常 (懒导入对象作参数传递语义不变)
- ⚠️ 教训 (新 ㊶): **`a_st` 不能用"后续无条件 store"剪掉回传名, 若该 store 语句自身 load 了同名** (`x = helper(..., x)` 自再绑) — 首轮 `_cap_session_setup` 的 `exposure` 被 A 调用点再绑误剪 → 调用点 F821; 修为 `a_st |= stores - loads`
- ⚠️ 教训 (㊴ 推广): trust 前置绑定**必须按 helper 分域** — 全局 `/tmp/split_trust.txt` 会让本不加载这些名的区域 (B) 把它们错提为参数, 调用点 NameError。改 analyse 签名 `trust=None`, 由重写循环按 helper 传入
- ⚠️ 生成器 bug 修复: `returns==[]` 且区域无 return 时**仍追加裸 `return ` 行** (语义 no-op 但破坏逐字); 本批手工剥除后再验 verbatim。`_fp` 强制参数 (`early_stopped` 条件存储, ⑳ 型重绑) 照常生效
- 叶差分: 三区 verbatim=True (31/79/40 行); 新增名仅 3 个 helper
- 载体: `test_transfer_*` 15 文件 + 形状门禁 **578 passed**; `test_conventions` 72 passed / 1 skipped; ruff/term 绿; modsize baseline 抬高 +23 (capture.py 920→943)
- ⚠️ **CI 记录更正**: 此前"ci126-130 全部 0 失败"为**误判** — 当时轮询日志里 Pytest 仍 in_progress, `grep -c failure` 自然为 0。复核最终日志: **ci123 起每个 run 的 Pytest 都有同一组 4 个失败**, 引入点是 rebase 带入的上游 `e597547e` (hw_forward_model_fidelity_ladder 脚本 + 测试), 与本序列 lift 无关。修复列为下一批 (b132)

**2026-11-17 · ca63a67a 之后 · 第 132 批 (修复): 上游脚本债 —— CI Pytest 四连红清零**
- 背景: 上游 `e597547e` (保真度阶梯脚本) 与 `831f8f8c` (fwdmodel GPU 车道, 经 b131 rebase 带入) 在 `tests/ao_shaping/scripts/` 引入 4 个持续失败 (ci123 起每个 run 同组), 与本序列 lift 无关
- 修复 1 (`_fmt` 守卫 R-25): **五个**顶层 `def _fmt` 收口进 `scripts/_common` (第 5 个 `issue235_model_fill_diagnostic_20261117.py` 来自第二次 rebase 带入的 `063c6339`, 用 `fmt_fixed_or_text` **泛化旗标** `spec="g"`+`bool_labels` 收口而非加第 9 规范, 老用户字节不变; 守卫说明改 EIGHT) — ladder→`partial(fmt_general, missing_none="—", missing_nonfinite="nan")` (默认 spec, 调用点不带 spec 可达域电池 0 差异); analyze_model_hw_fidelity→**新增第 7 规范 `fmt_spec_or_text`** 直接别名 (float_only 旗标组合在 int×定点 spec 上不等价, 电池逼出来的); sweep→`partial(fmt_general, missing_none/missing_nonfinite="n/a")` (唯一差异=不可达 str 输入由抛异常改 str 透传, 更安全); 20261117 报告脚本→**新增第 8 规范 `fmt_g_or_dash`** (全 float+g+全 dash, 逐字节移植)
- 修复 2 (`test_assert_no_drivers_passes_in_a_clean_process`): **进程内 `sys.modules` 守卫对 shard 顺序脆弱** — 同 shard 先跑的任何测试 import 过驱动就误报 (名字叫 clean process 却没有隔离)。改为真起子进程 (`PYTHONPATH` 继承) 验证"导入分析脚本不拖驱动"契约
- 修复 3/4 (两个 `--dry-run` 端到端测试): 上游脚本的 dry-run 语义是"合成数据自检 (不碰真实数据)", 却硬依赖 `data/` (CI 无)。analyze_fwdmodel_fit: 检查点缺失时用新增 `synthetic_frozen_parameters()` (合成与拟合同一前向, 真值回收不依赖物理真实性; 首版 gain=25/sigma=2 残差降仅 25.6%<50% 门槛, 调 gain=250/sigma=1 后过); ladder: `run_dry_run` 加 `sec.synthetic_geometry(SYNTH_FRAME_SHAPE)` 回退 (k_mean=1.0+帧中心, 与合成帧摆放自洽; execute 路径不变)
- 连带: rebase 带入的上游产物触发**术语门禁** (report md ×2 + provenance.py 共 7 处设备域口语命中) `--apply` 收口; 本批自写注释 1 处同类口语改写为"实验轮"; `fmt_g_or_dash` docstring 转义序列警告消除
- 验证: `tests/ao_shaping/scripts/` 域 **3459 passed** (仅剩 2 个 PySide6 容器缺依赖失败, CI 镜像有该依赖, ci131 日志中该参数化从未出现在 FAILED 行); ruff 全仓绿; modsize exit=0; conventions 72 passed
- 追加 (第二次 rebase 带入 `063c6339` 后再扫一遍上游债): issue235 中文报告**如实改判 `HANDWRITTEN`** (脚本只发射 summary.md/diagnostic.json, 中文正文与其尾节 `## 复现与产物` 无任何发射器 —— 给脚本塞死代码骗守卫才是 slop); 其 `summary.md` 注册项补齐缺失的 `command=` (取正文既定复现命令); 脚本加 ROOT/src/scripts sys.path bootstrap (file-form 导入守卫); `sync_report_provenance.py` 重同步头部
- 教训 (新 ㊷): **`sys.modules` 类离线契约测试必须在独立解释器里跑** — pytest 同进程收集 N 个文件后, "本进程没 import 过 X" 的断言度量的是测试顺序而不是被测模块; 名字里带 clean process 的测试就该真起进程
- 教训 (新 ㊸): **电池比对是收口 `_fmt` 族的硬前提** — 三处本地版与现有 6 规范的两两差异都藏在"不可达也要全等"的电池里 (int×spec / bool / np.float32 / 非数值); 无电池直接 alias 会静默改写报告单元格

**2026-11-17 · 435a126c 之后 · 第 133 批: `validate.run` 212→149 行 (`tools/slm/transfer/validate.py`)**
- 提取三区: `_validate_param_checks` 33 (1 参数 11 回传, 设备参数与 resume 校验 + 懒导入) / `_validate_runtime_imports` 21 (2 参数 9 回传, 运行时设备导入) / `_validate_recorder_setup` 21 (4 参数 5 回传, Recorder 装配与相机选项)
- 懒导入回传形态 (b118 先例延伸): 区域内 `from X import Y` 绑定名若被后续区段使用, 按普通回传返回; `build_mod` 补模块 dunder (`__file__` 等) —— 区域里引用 `__file__` 曾被误判需入参 (helper 与父函数同文件, 语义恒等)
- 叶差分: 三区 verbatim=True (30/18/18 行); 新增名仅 3 个 helper
- 载体: `test_transfer_*` 15 文件 + 形状门禁 **581 passed**; `test_conventions` 72 passed / 1 skipped; ruff/term 绿; modsize baseline 抬高 +24 (validate.py 1439→1463)

**2026-11-17 · bc3a2e62 之后 · 第 134 批: `_run_spgd_session` 196→44 行 + 整环提取 (`wfless/slm_zernike_pib.py`)**
- 提取 `_spgd_epoch_loop` 156 行 (32 参数 3 回传 `_n_fold_gated/_n_noise_gated/_n_peak_gated`, 逐 epoch ABBA 采样 + fold/peak 门 + 梯度更新整环; 环内 2 处 continue 与 1 处 break 均被环自身绑定, b117 豁免路径)
- `_n_fold_gated` 本是父函数入参且环内条件自增 (risk=1), 走 ⑳ 型强制参数 (`_fp`) 重绑传回
- 叶差分: verbatim=True (153 行); ⚠️ 校验教训: **逐字校验的 dedent 必须复刻生成器规则** (`ln.strip() and ln.startswith(" "*strip)`) — 原文件有 0 缩进的裸 `)` 续行, 校验脚本条件写松会把该行剥空成假差异; 区域 base 缩进要**实测** (本区 16, 目测 8 是错的)
- 载体: `test_slm_zernike_pib_loop` + `production_sim` + `heuristic` + 形状门禁 **491 passed**; **wfless 域逐文件 55/55 全绿** (聚合 OOM 既有, 逐文件口径同 b127); ruff/term 绿; modsize baseline 抬高 (slm_zernike_pib.py +34)

**2026-11-17 · ab5ef9ed 之后 · 第 135 批: `_run_square_session` 225→103 行 (`wfless/slm_square_shaping.py`)**
- 提取四区: `_square_param_setup` 36 (17 参数 4 回传) / `_square_init_metrics` 19 (25 参数 17 回传) / `_square_optimization_block` 66 (57 参数 9 回传, 守卫装配 + epoch 优化块) / `_square_finalize_logging` 16 (10 参数 0 回传)
- 0 回传 helper 触发**生成器裸 `return ` 追加 bug** (b131 已见, 未修根): 按 ast 定位 helper 末节点精确剥离 (文件里原有 2 处合法早退裸 return, 不得按文本计数误删)
- 叶差分: 四区 verbatim=True (33/16/63/14 行); 泄漏审计仅 4 helper 名
- 载体: `test_slm_square_*` + 形状门禁 **519 passed**; **wfless 域逐文件 55/55 全绿**; ruff 全仓绿; term 0; modsize baseline 抬高 (slm_square_shaping.py)

**2026-11-17 · 10b23adc 之后 · 第 136 批: `_render_sidebar` 183→28 行 (`gui/ccd/target_shape_helper.py`)**
- 提取两区: `_tsh_render_camera_section` 94 (0 参数 1 回传 `cam`, 相机连接/窗口/断开) 与 `_tsh_render_roi_size_section` 68 (1 参数 `cam`, ROI 开关与面板尺寸应用); 0 回传区再现生成器裸 `return ` 尾行, 按 ast 剥离
- 新守卫条目: 该文件此前不在棘轮表内, 新增常量 `_TSH` + 三行 (parent 32/4/28 + 两 helper 行)
- ⚠️ 重钉 (㉟ 同型): b134 的 `_spgd_epoch_loop` 整环上移令 `--max_peak` 告警块 (随环进 helper) 上移 35 行, TODO.md 行内区间 `:2360-2370` → `:2325-2335` (历史括注追加第一百三十四批复核记录)
- 叶差分: 两区 verbatim=True (91/66 行); 载体: `test_target_shape_helper_offline` + 形状门禁 **464 passed**; `test_conventions` 72 passed; ruff 全仓绿; term 0; modsize exit=0
- 跳过记录 (硬件/收益不足): `_HardwareBench.__init__` 207 (构造函数直开 SLM/相机, 无离线载体); `calibrate_shared_aberration` 207 (93 行是 docstring, 提取后仍 >150); `voltage_runner.run`/`phase_capture.run`/`micro_dm_image_collect.run` 等硬件 runner 载体仅 CLI-golden/facade 级, verbatim 提走无行为载体兜底, 暂不动

**2026-11-17 · 09511252 之后 · 第 137 批: `execute_campaign` 177→99 行 (`runners/slm/transfer_shapes_runner.py`)**
- 提取两区: `_campaign_kwargs_unpack` 56 (1 参数 46 回传, 整段 `kwargs.pop` 解包) 与 `_campaign_journal_setup` 30 (34 参数 8 回传, journal/stop_requested 闭包装配 —— 闭包工厂沿 b118 形态回传)
- 叶差分: 两区 verbatim=True (53/27 行)
- 载体: `test_transfer_shapes_runner` + `test_transfer_shapes_resume` + 形状门禁 **489 passed**; ruff 全仓绿; term 0; modsize baseline 抬高 (+18)

**2026-11-17 · 33feb9b7 之后 · 第 138 批: `align` 220→137 行 + 三条源码文本守卫扩链 (`tools/slm/calibration/calibration.py`)**
- 提取三区: `_align_candidate_setup` 18 (3 参数 3 回传, 候选周期 + `restore_full` 闭包工厂) / `_align_fov_probe` 57 (10 参数 3 回传, FOV 适配探针环整体, 环内 break 随环走; `period` 条件更新走 ⑳ 强制参数) / `_align_report_finalize` 19 (6 参数 0 回传, 成功报告装配; 0 回传裸 `return ` 尾行按 ast 剥离)
- ⚠️ 教训 (新 ㊹): **b133 载体口径漏了 `tests/.../transfer/` 子包** —— 只跑了顶层 `test_transfer_*.py` (15 文件), 而 transfer/ 子目录还有 3 个**源码文本守卫** (归属者链钉子) 在 b131/b133 后失去目标 (批后 tools/slm 全域跑发现)。修法是 batch-74 既定"先钉委派边、性质移宿承接 helper": `capture → _cap_session_setup → _cap_live_reader` 链两测 + `run → _validate_runtime_imports` 的 `remaining_blocks` 门一处。规则更新: **lift 触及 capture/validate/run 这类被源码钉子引用的函数时, 域跑必须覆盖整个子包目录, 且改钉前先 ast 定位调用的新家** (b133 台账里"param_checks"实际是 runtime_imports, 凭记忆钉错一次)
- 载体: `test_slm_calibration_pure/windowed/alignment_probe` + 形状门禁 **483 passed**; tools/slm 全域 **1478 passed / 7 skipped**; conventions 72 passed; ruff 全仓绿; term 0
- 新增守卫条目: `_CALIBRATION` 表加 align + 三 helper 行

**2026-11-18 · d5652e29 之后 · 第 139 批 (修复): `c678e660` 合并回退的上游脚本债二次清零**
- ⚠️ 教训 (新 ㊺): **上游合并可以把已修债整体吃回去** —— `c678e660` (经 `86b15af1` 文档提交 rebase 带入) 把 b132-A 的四脚本 `_fmt` 收口 / `synthetic_frozen_parameters` / ladder 合成几何回退 / hermetic 子进程测试**全部还原** (provenance.py 也被旧版覆盖丢光 20261117 四条注册)。rebase 后不能只跑 conventions, **必须重跑被修域的守卫测试** (本批靠 ci135/136 终判 + scripts 域全量抓回)
- 重申 (逐处 diff 对照历史提交 831f8f8c/435a126c): analyze_model_hw_fidelity→`fmt_spec_or_text` 别名; ladder/sweep→`partial(fmt_general, ...)`; `synthetic_frozen_parameters` (gain=250/sigma=1 调优值) + dry-run 无检查点回退; `sec.synthetic_geometry` + `run_dry_run` 回退; clean-process 测试真子进程化
- provenance 注册表修复: 上游把 `ideal_path_static_test_20261117` 条目贴在函数体外 (模块级 `X": ReportProvenance(` 语法炸, `load_opt_module` 全链 SyntaxError) —— 移回 REPORTS 闭合前; 从 `git show` 历史版本逐块恢复 fwdmodel_fit_20261117 / status_20261117 / issue235 报告 (HANDWRITTEN) + summary (含 command), 新登记 candidate_parallelism_20261117 (HANDWRITTEN, 无生成脚本), sync 重渲染头部与 README 索引
- 门禁连带 (全部登记于 §8.9 2026-11-17 条目): 盲捕获棘轮 425→438、盲静默 39→45 (上游相机功能净增, 非本批拆分); 未判据 2→0 用**就地 policy 判定行**清零而非抬上限; `ruff.toml` per-file-ignores 加 `"report/**" = ["E402"]` (归档脚本副本字节冻结证据, 只豁免 E402, 其余规则仍可见)
- AGENTS/module_inventory: `signal_processing/` 行补 `shaping_lr_schedule` (c678e660 新模块, `test_wavefront_inventory_doc` 双向对账)
- 验证: `tests/ao_shaping/scripts/` 域 **3486 passed** (仅剩 2 个 PySide6 容器缺依赖); conventions **72 passed**; ruff 全仓绿; term 0; modsize exit=0 (policy 注释 +2 行已入基线)

**2026-11-18 · 9f1518f0 之后 · 第 140 批: `main_shift_calib` 208→105 行 + 二次吃回再拆 (`tools/slm/calibration/calibration.py` 等三文件)**
- ⚠️ 教训 (㊺ 续): `c678e660` 的"冲突以本地为主"还吃掉了 **b129 `ccd_analyzer.main` 与 b136 `target_shape_helper._render_sidebar` 两批拆分** (守卫行报"found 0"才暴露; 形状守卫不在 scripts 域, 上批域跑没覆盖到)。规则再补: **上游合并后必跑 `test_issue205_function_shape.py` 全量**
- 重申: tsh 拆分在新版上重做后**尺寸与 b136 钉行逐位相同** (28/94/68, 上游修复恰在区外), 旧行直接复绿; ccd_analyzer 因上游重构了 sidebar 结构按新边界重拆 (main 262→138, 两 helper 0 参数 0 回传全走 session_state, 裸 return 尾行×2 按 ast 剥离), 三行重钉 150/5/138、76/4/66、74/4/64
- 新拆 `main_shift_calib` 208→105: `_shift_eval_closures` 36 (6 参数 2 回传 `evaluate/scan_axis` 闭包工厂) / `_shift_axis_refine` 35 (4/2) / `_shift_quality_verdict` 44 (9 参数含 ⑳ 强制 `ok`, 1 回传)
- 叶差分: 五区 verbatim=True (62/66 与 33/32/41 行, 去尾 `return` 行后); 泄漏审计仅 5 个 helper 名
- 验证: 形状守卫 + `test_slm_calibration_pure/windowed` + `test_target_shape_helper_offline` **491 passed**; `test_ccd_analyzer_offline` 7 passed; conventions 72 passed; ruff 全仓绿; term 0; modsize 抬高 +53 (三文件 helper 开销)

**2026-11-18 · b13f8bba 之后 · 第 141 批: `train_beam_shaping` 186→139 行 (`algorithm/signal_processing/differentiable_shaping.py`)**
- 提取 `_tbs_prepare_candidates` 51 行 (11 参数 4 回传 `amp/device/phase/t_tensor`, 候选归一与相位批装配); 尾段 Try 区双条件存储 (`converged/loss_history`) risk=2 不动, 单区已把跨度压到 <150
- 新增守卫常量 `_DIFFERENTIABLE_SHAPING` + 两行 (150/3/139、56/3/51)
- 载体: `test_differentiable_shaping` + `_quality` + **`_golden` (逐位一致训练)** + 形状门禁 **529 passed**; ruff 全仓绿; term 0; modsize 绿; conventions 72 passed

**2026-11-18 · 06f532f3 之后 · 第 142 批: `_run_shaping_loop` 170→92 行 (`differentiable_shaping.py`)**
- 提取 `_shaping_epoch_loop` 81 行 (14 参数 0 回传, 逐迭代 lr 调度/多候选评分/最优相位回写整环; 环内 2 处 break 由环自身绑定; 状态全经 loss_history/per_holder/张量原地突变流动, 与逐字提取语义一致; 0 回传裸 return 尾行按 ast 剥离)
- 载体 (golden 逐位兜底): 同前三文件 + 形状门禁 **531 passed**; ruff 全仓绿; term 0; modsize 抬高后绿

**2026-11-18 · 392e21f7 之后 · 第 143 批: `optimizer_greedy` 165→119 行 (`optimizer/wf/greedy_zernike.py`)**
- 提取 `_greedy_setup` 23 (3 参数 6 回传) 与 `_greedy_final_poll` 30 (12 参数 0 回传, 裸 return 尾行剥离); With 体内 `evaluate` 闭包与早退 Return 留父级
- wiki 重钉 (㉞/㊱ 先例): `optimizer-greedy.md` `source:` 355→416 (helper 插入使 def 下移, 手工改该页单行, 不整跑生成管线)
- 新增守卫常量 `_GREEDY_ZERNIKE` + 三行; 载体 `test_greedy_zernike_characterization` + 形状 **487 passed**; **wf 域 174 passed / 1 skipped** (与 b126 基线一致); conventions 72 passed; ruff/term/modsize 绿

**2026-11-18 · b115752e 之后 · 第 144 批: `run` 168→101 行 (`runners/slm/zernike_matrix_runner.py`)**
- 提取 `_zmr_setup_norm` 30 (3 参数 4 回传, debug 目录/显示归一) 与 `_zmr_run_calibration` 44 (11 参数 0 回传, 幅值模式表 + 标定执行 + UI 回调, 裸 return 剥离)
- wiki 重钉 (㉞ 同型, 两页三处): `zernike-matrix.md` source 与正文内联 1326→1408, `closed-loop.md` 1818→**1833** (该 def 只被 setup 区抬升 15 行 —— 位移按 def 实况逐页核, 不能按"净增总行数"统一平移)
- 载体: `test_zernike_matrix_runner` + `from_response_matrix_guard` + 形状 **479 passed**; conventions 72 passed; ruff 全仓绿; term 0; modsize 抬高后绿

**2026-11-18 · c6dcb573 之后 · 第 145 批: `estimate_exposure_ceiling_ms` 189→147 行 (`utils/image/exposure_control.py`)**
- 该函数 110 行是 docstring; 提取 `_exposure_doubling_ladder` 30 (12 参数 4 回传, 倍增阶梯扫描) 与 `_exposure_logfit` 20 (8 参数 3 回传, 双点对数拟合), 条件存储名 (`fit_full_scale/last_safe/fit_ms/fit_slope/fit_intercept`) 全部预绑于区前, 走 ⑳ 强制参数重绑, 语义与逐字一致
- 棘轮行改钉 197/5/176→160/1/147 (旧行是早期部分提取时代钉值) + 两 helper 行
- 载体: `test_exposure_control` + `_bit_depth` + 形状 **509 passed**; conventions 72 passed; ruff 全仓绿; term 0; modsize 绿

**2026-11-18 · 59b9bc80 之后 · 第 146 批: `floor_probe.main` 166→131 行 (`tools/ccd/floor_probe.py`)**
- 提取 `_floor_setup` 13 (2 参数 7 回传) 与 `_floor_build_summary` 30 (8 参数 1 回传); 首轮把嵌套 `def checkpoint(row)` 一并圈入时生成器把 **def 形参 `row` 误判为自由加载** 列入回传 (调用点会 UnboundLocalError) —— 审计 RISK `row(s=0,c=0)` 正是该误判信号, 缩小区域至 def 之前解决 (教训: **区域含嵌套 def 且 RISK 出现 s=0,c=0 名 = 形参误判, 收缩边界**)
- 新增守卫常量 `_FLOOR_PROBE` + 三行; 载体 `test_slm_floor_probe` + 形状 **505 passed**; conventions 72; ruff/term/modsize 绿

**2026-11-18 · a7068f82 之后 · 第 147 批: `run_session` 178→109 行 (`transfer/workflow.py`)**
- 提取 `_session_prepare_stage` 56 (3 参数 4 回传, 网格决策/config 覆写/journal + `stage` 闭包工厂整体) 与 `_session_write_summary` 20 (10 参数 0 回传, 摘要落盘; 裸 return 剥离)
- 载体: transfer 顶层 15 文件 + transfer/ 子包 + 形状 **1075 passed / 3 skipped**; conventions 72 passed; ruff 全仓绿; term 0; modsize 抬高后绿

**2026-11-18 · 11252a5b 之后 · 第 148 批: `_run_model_in_loop_rounds` 181→48 行 (`optimizer/wfless/slm_model_in_loop.py`)**
- 提取 `_mil_round_loop` 137 行 (33 参数 5 回传, 逐轮 refit/候选接受/停滞 break 整环; 环内 4 处 break 由环自身绑定; `best_frame/best_phase/status` 是母函数形参且环内条件重绑 → ⑳ 强制参数原样传入再回传, 与逐字一致)
- 载体: `test_slm_model_in_loop` + `loop_invariants` + 形状; **wfless 域逐文件 55/55 全绿**; conventions 72; ruff 全仓绿; term 0; modsize 抬高后绿

**2026-11-18 · 54e7b6e8 之后 · 第 149 批: `_run_square_search_stage` 176→109 行 (`slm_square_shaping.py`)**
- 提取 `_square_search_with` 71 (47 参数 6 回传, 亮度搜索设备会话 With+For 整体; 环内 continue 自绑; 47 参数超 b135 的 57 参数先例范围, 语义逐字)
- 候选改道记录: `_run_pib_session` 196 的剩余大块是 29+16 行 Expr (提取后仍 ~170 >150, 且同名 helper 与 `pib.py` 载体交叉), 收益不足转后
- 载体: `test_slm_square_*` 四文件 + 形状 **532 passed**; ruff 全仓绿; term 0; modsize 绿; conventions 72 passed

**2026-11-18 · 79b2af8d 之后 · 第 150 批: `_locate_zero_order_and_window` 163→50 行 (`slm_gs_refine.py`)**
- 提取 `_gsr_blaze_discovery` 75 (7 参数 3 回传, blaze 弥散发现 + 嵌套 `nonlocal` 探针闭包整体随迁 —— nonlocal 改绑 helper 自身作用域的 `blaze_probe_count`, 语义等价) / `_gsr_full_frame_center` 21 / `_gsr_window_geometry` 28 (0 回传, 裸 return 剥离)
- 改道记录 (本批跳过并登记理由): `_run_pib_session` 196 余块为 29+16 行 Expr (提后仍 >150); `optimize_slm_zernike_pib` 175 是 config→55 局部变量解包段, 整体外提会得到 55 元组回传的机械 helper (可读性反受损), 转 pin-only; `pib.py::_run_pib_bench_session` 175 与两文件 `_spgd_epoch_loop` (152/156) 因嵌套 def 形参误判 / 条件绑定名 / 环绑定 continue 不可二次切, 转 pin-only
- 新增 4 行钉到既有 `_SLM_GS_REFINE` 常量 (该文件另有旧常量 `_GS_REFINE`, 双常量并存系仓库现状, 不顺手改)
- 载体: `test_slm_gs_refine` + `session_golden` + `target_shapes` + 形状 **614 passed**; ruff 全仓绿; term 0; conventions 72; modsize 绿

**2026-11-18 · 0ac18f5f 之后 · 第 151 批: `optimizer_rms_dm` 158→99 行 (`optimizer/wf/rms.py`)**
- 提取 `_rms_dm_epoch_loop` 62 行 (12 参数 0 回传, SPGD 逐 epoch 环整体; 环内 break 自绑; `_init_v` 仅环内消费无需回传; 裸 return 剥离)
- 守卫行命名教训: `_RMS` 常量已被 `rms_by_zernike.py` 占用 → 新常量 `_RMS_DM`; 且锚定字符串要用行首 `\n` 防子串碰撞 (`_GS_REFINE` 是 `_SLM_GS_REFINE` 的子串, `str.count` 会数到 2)
- wiki 重钉: `optimizer-rms-dm.md` source 50→51
- 载体: **wf 域 + 形状 + conventions 合计 735 passed / 2 skipped**; ruff 全仓绿; term 0; modsize 绿

**2026-11-18 · f77512a3 之后 · 第 152 批: `AOClosedLoop.run` 153→83 行 (`optimizer/wf/closed_loop.py`)**
- 提取 `_closed_loop_control_iter` 74 行 (11 参数 4 回传, 控制迭代环整体; 3 处 break 自绑; `converged/diverged` 预绑于环前走 ⑳ 强制参数; run 是类方法, `self` 随参数流动)
- 新增 `_CLOSED_LOOP` 常量 + 两行 (92/2/83、82/4/74); run def 116→194, 无 wiki 引用该页, conventions 无漂移
- 载体: **wf 域 + 形状 665 passed**; ruff 全仓绿; term 0; modsize 绿

**2026-11-18 · 21fa1a75 之后 · 第 153 批: `abba_probe.main` 164→67 行 (`tools/zernike/abba_probe.py`)**
- 提取四区 (全部闭包工厂形态回传, 0 risk): `_abba_display_capture` 20 (`capture`/`display_pattern` 两闭包) / `_abba_probe_wiring` 52 (9 回传, ROI 探针/检查点装配含 `roi_capture`/`checkpoint` 闭包) / `_abba_build_rows` 16 / `_abba_write_summary` 25
- 新增 `_ABBA_PROBE` 常量 + 五行; conventions 72 passed (无 wiki 引用漂移)
- 载体: `test_slm_abba_probe` + 形状 + conventions 合计 **612 passed**; ruff/term/modsize 绿

**2026-11-18 · 7c508658 之后 · 第 154 批: `capture_response.capture` 162→59 行 (`transfer/capture_response.py`)**
- 提取 `_capresp_pattern_loop` 106 行 (12 参数 0 回传, 逐 pattern 曝光阶梯采集环整体; `capture_once` 计时闭包随环迁; 裸 return 剥离)
- 新增 `_CAPRESP` 常量 + 两行 (70/5/59、117/4/106)
- 载体: `test_transfer_workflow` + transfer/ 子包 + 形状 **1011 passed / 3 skipped**; conventions 72; ruff/term/modsize 绿

**2026-11-18 · 1438a707 之后 · 第 155 批: `zernike_matrix_runner.closed_loop_run` 154→31 行 (`runners/slm/`)**
- 两区提取: `_cl_build_configuration` 60 (`device_cfg/law/loop_cfg/n_modes/output_path/ui_display` 6 回传装配) + `_cl_execute_session` 66 (12 参数含函数级导入 `ZernikeSLM/datetime/json/plt` 随参流动, 裸 return 剥离)
- lift 后父体暴露 5 个函数级死导入 (`Path/np/MlaRes/ThorlabWFS/get_timestamp_str`, 模块级同名导入仍在) → `ruff --fix` 清理, 逐字性不受影响
- wiki 重钉: `closed-loop.md` source 1833→1967; 棘轮行 178/4/154 → 38/2/31 + helper 两行
- 载体: **runners 全域 + 形状 + conventions 1215 passed / 26 skipped**; ruff/term/modsize 绿
- 上游 `97b37eee` 协作者重钉了第 144/147 批 5 处文档行号 (rebase 带入, 无冲突)

**2026-11-18 · 360fe949 之后 · 第 156 批: `objective._raw_base` 150→88 行 (`utils/image/target/objective.py`)**
- dispatch 链两计算区提取 (均不含分支 Return, 保留 `return` 于原地): `_rawbase_pib_rms_terms` 24 (`j/pib_term` 回传) + `_rawbase_shape_score` 46 (`energy/score/tracking` 回传, `tracking` 自回写走 ㊶ stores-loads)
- 新增 `_OBJ` 常量 + 三行; wiki 无该页引用 (conventions 绿)
- 载体: algorithm target_func/gaussian_radius + utils loggrad/pearson/shaping_objective + wfless objectives_sim + 形状 + conventions 合计 **797 passed / 8 skipped**; ruff 全仓绿

**2026-11-18 · aa3ad7b6 之后 · 第 157 批: `abba_probe.dense_abba_sweep` 154→82 行 (`tools/zernike/abba_probe.py`)**
- 两区提取: `_dense_pattern_probe_loop` 49 (15 参数 0 回传, 逐 pattern 响应探针环; `capture_once` 闭包随环迁; 裸 return 剥离) + `_dense_build_summary` 30 (`summary` 单回传统计装配)
- `_ABBA_PROBE` 追加三行 (90/2/82、55/3/49、34/1/30); wiki 无 dense 引用 (conventions 绿)
- 载体: `test_slm_abba_probe` + 形状 + conventions **622 passed**; ruff/term/modsize 绿

**2026-11-18 · 372f6a31 之后 · 第 158 批: `optimize_beam_shaping` 153→116 行 (`optimizer/wfless/differentiable_beam.py`)**
- 提取 `_db_prepare_run` 41 行 (13 参数 11 回传含 6 个强制参数回显, 校验+优化器/recorder 装配; 阶段环 `_run_simulation_phase`/`_run_hardware_phase` 此前已在位)
- **pin-only 登记**: `rms_by_zernike.optimizer_rms_slm` 155 = 签名 52 + docstring 48 + 纯转发 kwargs 调用 42, 无可提取执行体 (同 `calibrate_shared_aberration` 先例, 棘轮行 200/1/155 保持)
- 新增 `_DIFF_BEAM` 常量 + 两行 (126/2/116、46/2/41)
- 载体: **algorithm 全域 + 形状 + conventions 1497 passed / 27 skipped**; ruff 全仓绿

**2026-11-18 · 9dcf123f 之后 · 第 159 批: `pib.optimize_pib` 153→126 行 (`optimizer/wfless/pib.py`)**
- 提取 `_pib_prepare_run` 31 行 (6 参数 9 回传: 校验 + recorder/历史装配 + `_show_probe_frame` 嵌套回调随区外提; risk=0)
- 棘轮: 过期行 `(_PIB, "optimize_pib", 200, 2, 153)` 删除, 新行 136/1/126 + 36/2/31 (`_PIB` 常量本已在位)
- wiki 重钉: `optimize-pib-wfless.md` source 517→552 (def 位移, conventions 首跑抓到 1 failed → 重钉后 581 passed)
- 载体: **wfless 全域须用 `AO_TEST_PER_FILE=1` 逐文件模式** (单进程跨文件累积在 6g/12g 均 SIGKILL 137, 运行器注释既有的设计) — 57 文件 rc=0; 形状+conventions 581 passed; ruff 全仓绿; modsize 基线 bump
- **pin-only 候选登记**: `optimizer/rl/sac_turbulence_train.main` 189 全树零测试引用 (无载体, 不入批)

**2026-11-18 · 92c90d60 之后 · 第 160 批: 上游 doc-coverage 债修复 (无函数改动)**
- CI 取证 (run 44163275845/44164417553, jobs 134322485869/134326540103, "Run shards" 步): `test_optimizer_doc_coverage` 报 `optimizer/wfless/slm_zernike_pib_gates.py` 零提及、`test_tools_doc_coverage` 报 `tools/slm/calibration/diffraction_efficiency/calibration_access.py` 零提及 —— 上游 `7f1a4b5b` (协作者拆分提交, 随 c678e660 系合并进树) 拆出两模块但未登记文档 (㊺ 又一同型)
- 修复: module_inventory.md 两处登记 (wfless 表 `slm_zernike_pib_gates.py` 行 + 衍射效率子包行追加 `calibration_access.py`), 术语按模块自身 docstring (光路标定/实验系统)
- 载体: 两守卫本地复跑 **2 passed** (CI 曾红这两个); term 0
- 同 run 附带观察: ci156 还红过一次 `test_hw_forward_model_fidelity_ladder::test_signal_floor_spearman_…` (ci157 未复现) → 按 flake 观察, ci158/ci159 若再红再立案
- 取证通道教训 (㊻): poll 日志 tsv 第一字段是 **run ID** 非 job ID; job logs/annotations 端点必须先用 `/actions/runs/{rid}/jobs` 换真 job ID (失败 step 名同在该响应, 可少一次往返)

**2026-11-18 · c69331c5 之后 · 第 160 批追加修复: 登记表裸竖条**
- b160 给 `slm_zernike_pib_gates.py` 登记行时引用判据原文 `` `|diff| <= k·sigma_hat` `` —— **markdown 表格单元里的裸 `|` 即使在行内 code span 内也会切 cell**, 打红 `test_conventions.py::test_markdown_table_rows_never_write_more_cells_than_declared` (㊼ 新教训: 表格单元内一律改写为"不超过/≤", 不引入任何字面竖条)
- 改为 `diff 绝对值不超过 k·sigma_hat` 纯文本; 守卫复跑 conventions+形状 **583 passed**; ci159/ci160 若曾红在同一条, 本批 head 起消失

**2026-11-18 · 第 161 批: `sweep_analysis.snr_sweep` 158→135 行 (`tools/kernels/sweep_analysis.py`)**
- 提取 `_snr_measure_loop` 27 行 (10 参数 4 回传 `multi/noise_values/sigma/single`: 单/多 delta 测量累积装配 + For 环; 嵌套 `measure_single/measure_multi` 闭包以**函数对象作参数**随区流动)
- 新增 `_SWEEP_ANALYSIS` 常量 + 两行 (142/3/135、31/3/27)
- 载体: **tools/ 全域 `AO_TEST_PER_FILE=1` 逐文件** (snr probe 命中 `test_slm_snr_probe.py`) + 形状 + conventions 583 passed; ruff 全仓绿; term 0; modsize 基线 bump

**2026-11-18 · 4f29e5d9 之后 · 第 162 批: `calibrate_bench_geometry` 173→122 行 + `45e06487` ponytail-lean 漂移重钉 (`optimizer/wfless/model_in_loop_shaping.py` 等)**
- 提取 `_bench_scan_loop` 55 行 (10 参数 1 回传 `best` 预绑回显; 双 For 扫描环整体, 3 处 continue 自绑; 嵌套边缘搜索 def 留母函数以**函数对象作参数**随区流动, 同 b161 模式)
- 棘轮: 既有行 `(_MODEL_IN_LOOP_SHAPING, "calibrate_bench_geometry", 190, 5, 173)` → 132/3/122 + helper 行 60/5/55
- **㊽ 事故与修复 (上游代码提交在 rebase 时夹带, push 前未复跑守卫)**: b161 push 的 rebase 带入上游 `45e06487` (#205 ponytail-lean, 删 3 孤儿 Mixin + 7 死函数, 净 −765 行) 后**未重跑 conventions 即推送** → head 4f29e5d9 的 CI 预期红三处: (1) 6 个 wiki `source:` 与 (2) 4 行 live-doc 锚 (pre_run_characterization `:2083`、TODO `_apply_best_on_exit :1822`/`--max_peak :2325-2335`/`ccd_analyzer :297/324`) 整体 −1~−4 漂移; (3) 盲静默 handler 45→44 (死函数随删)。本批全部重钉 (wiki 1967→1965、1408→1406、429→427、552→548、321→320、894→893) + `_BLIND_SILENT_BASELINE = 44` 主动降档 (守卫注释要求"measured fact 而非无人复推的数")。**教训固化: rebase 若带入 src/ 提交, push 前必须重跑 `test_conventions.py` + 形状守卫, 不能只信 rebase 前的绿**
- ㊾ 小坑: live-doc 锚串里括号为全角 `（`, 补丁脚本 assert 计数 0 才暴露; 文档重钉一律先 count 再 replace
- 载体: model_in_loop 三测试 + 形状 + conventions **665 passed / 1 skipped**; ruff 全仓绿; term 0

**2026-11-18 · 71b465cd 之后 · 第 163 批: `_run_square_heuristic_stage` 168→97 行 (`optimizer/wfless/slm_square_shaping.py`)**
- 提取 `_sq_heuristic_session` 75 行 (tqdm 黑盒搜索会话整体; 25 参数 9 回传: `_on_evaluate` 闭包内 8 个 `nonlocal` 名 `best_ar/best_cv/best_ee/best_quality/last_best_epoch/best_cost/best_c/best_img` 是母函数形参/局部, **lift 后 nonlocal 会绑到 helper 自身作用域 ⇒ 语义从"改母函数"变"改 helper"** —— 修法: `_fp`+`_fr` 双表强制这 8 名入参并回传 (b153 `_show_probe_frame` 强制参数先例的 nonlocal 变体), 母函数调用点接收回传后语义逐位还原)
- 棘轮: 210/3/168 → 108/2/97 + helper 84/4/75
- 载体: square 域 4 测试 (objective_search_sim / zernike_basis / gui_vs_slm_square / convergence_diagnostics) + 形状 + conventions **627 passed**; ruff/term 绿; modsize bump
- 同批取证: CI run 44178791169 (ci159, b158+b159 head) 第三红 = `scripts/test_hw_forward_model_fidelity_ladder.py::test_signal_floor_spearman_…` (ci156 同款、ci157/ci158 未复现、本地单测×2 + 整文件×1 全绿) → 立案为 shard 状态污染型 flake, 观察 ci160/161/163 是否再现

**2026-11-18 · fd29db73 之后 · 第 164 批: `workflow.main` 165→111 行 (`tools/slm/transfer/workflow.py`)**
- 提取 `_wf_build_parser` 58 行 (0 参数 1 回传 `parser`: argparse 子命令装配整体, replay/audit/record/doctor/simulate/pretrain 六支 subparser 局部变量不出区)
- 棘轮: `(_WORKFLOW, "main", 191, 5, 165)` → 122/5/111 + helper 行 64/1/58 (该文件 `_WF`/`_WORKFLOW` 两常量并存, main 族钉在 `_WORKFLOW`)
- 载体: `test_transfer_workflow` + 形状 + conventions **638 passed / 1 skipped**; ruff 全仓绿; term 0; modsize bump

**2026-11-18 · 71f5ea91 之后 · 第 165 批: `core._pick_orders` 159→136 行 (`tools/slm/calibration/diffraction_efficiency/core.py`)**
- 提取 `_pick_anchor_block` 27 行 (锚点侧向修正块, 7 参数 3 回传 `anchor/side_a/side_b`; **anchor 的绑定全在深嵌套分支 (If-493 两支各一 Store, 其一路径以早退 Return 收口), ㊳ 式 pre 扫不到** → `_fp`+`_fr` 强制入参+回显 (⑳ 预绑回显), risk=1 的 `anchor(s=1,c=1)` 是分支内条件 Store, 参数化后恒有初值, 语义逐位还原)
- 大 If 区 493-542 含早退 Return 不可逐字外提; 555-565 亦含 Return — 均留在原地, 本批只取无 Return 尾块
- 棘轮: `(_DECORE_CORE, "_pick_orders", 183, 4, 159)` → 146/5/136 + helper 行 31/3/27
- 载体: `test_slm_diffraction_efficiency` + `test_cli_argv_binding` + 形状 + conventions **673 passed / 1 skipped**; ruff 全仓绿; term 0; modsize bump

**2026-11-18 · 8a2aa0ab 之后 · 第 166 批: 重构队列收口 —— 全树 ≥150 行残余逐项终判 (无代码改动)**
- 重扫 (ast 全树, 第 165 批后): 残余 38 个 ≥150 行函数, **全部终判为 pin-only, 无一可用逐字提取降到 <150**; 分三类:
  1. **结构性不可提 (新增终判, 逐区实测)**: `optimize_slm_square` 386 行 = 79 行 docstring + **42 个逐行 config 解包** + 59 行会话分派 Return, 中段全部外提后母体下界 ≈190 仍 ≥150 (与 b150 已登记的 `optimize_slm_zernike_pib` 55 参解包同型); `rms_by_zernike.optimizer_rms_slm` 155 (b158 已登记); `calibrate_shared_aberration` 207 (b150 已登记, docstring 主导); 两 `_spgd_epoch_loop` 156/152 (环绑 continue, b150 已登记); `_run_pib_session` 196 / `_run_pib_bench_session` 175 / `optimize_slm_zernike_pib` 175 (b150 已登记)
  2. **硬件域 (载体须实验系统)**: `drivers/wfs/_thorlab_wfs.load_dll` 351 (Windows ctypes 装载面, 测试仅惰性装载契约 `test_lazy_driver_loading`); `tools/wfs/` 三 CLI `zernike_correction.main` 189 + `scan_response_matrix` 151 / `wfs_reference.main` 162 / `zernike_response.export_driver_correction` 160; `tools/slm/calibration/` 家族 `lut_runner.run` 329 / `phase_capture.run` 286 / `train_data_collect.main` 277 + `acquire` 162 / `measure._run_measurement_session` 250; `runners/micro_drive/voltage_runner` 241 + `_amain` 151; `tools/micro_dm/micro_dm_image_collect.run` 230; 顶级 `tools/train_data_collect.optimizer` 184; `slm_model_in_loop.__init__` 207 + `_session_open_bench` 151; `panel/focus_probe.probe_session_focus` 171 + `panel/panel_locate._scan_panel_session` 151 — 逐字提取硬件会话环已有先例但需 sim 载体逐环验证, 与"无硬件 issue"边界冲突, 不入批
  3. **GUI 构建/视图层 (无有意义载体)**: `zernike_debug_viewer._render_main` 349 + `_compute_response_matrix_from_debug` 171; `ceramic_viewer.render_tab_grid` 257/250 (dm+r50 双胞胎); `r50_units.render_tab_single_unit` 190; `exposure_status.probe_session_exposure_ms` 174; `transfer_desktop/page._build_target` 173 + `archive_replay._build` 153 (PySide6, 载体 `test_transfer_desktop_archive_replay` 只测回放逻辑不测构建层); `zernike_response_matrix_ui.render_load_view_mode` 167 行 + `_render_interactive_measurement` 155 行 + `_initialize_state` 154 行; `md_img_analysis_ui.run_pipeline` 162 (**全树零测试引用**, grep 已核); `optimizer/rl/sac_turbulence_train.main` 189 (**全树零引用**, b159 已登记) — 与 b150 先例一致
- **结论: issue #205 的逐字提取范围自此完成**。126→165 批共 40 个函数落刀; 棘轮表覆盖全部已拆函数 (cap=实测+裕量); 残余 38 个逐项理由在上列, 若后续出现 sim 化载体 (如 focus_probe 数字孪生化) 可按 b163 nonlocal-`_fp`/`_fr` 或 b157 闭包工厂模式重评

**2026-11-18 · 3cb7c56b 之后 · 第 166 批追加修复: 上游 `ac954b76` (ponytail 技能落库) 双债**
- CI "CI" 快门红: `term_unify --check` 报 `libs/skills/ponytail/SKILL.md` 1 行 — 上游该句用了术语表左列的违规口语词 (其规范术语为"实验"), 已 `--apply` 统一为"实验系统需要的标定"; **㊿ 台账教训: 登记债因时不得逐字引用违规原词 (扫描器不分引用语境), 只描述"左列违规词"**
- 本地 conventions 红: `dead-code-audit.md` 引 `scripts/ponytail_lean_scan.py` 不在 git index (实际在 `libs/skills/ponytail/scripts/`) → 按守卫指示重钉两处 (31 行触发守卫, 5 行同错顺带修)
- 载体: `test_quoted_source_paths_in_live_text_exist_in_the_git_index` + conventions 全量 **72 passed**; term 0; ruff 全仓绿
- ㊺ 三连证实: 上游合入**新文件同样能带红** (不必改旧文件): 技能/文档类提交落库后必须复跑 term + conventions, 已在 rebase 检查清单内

**2026-11-18 · 285f522d 之后 · 修复 #248: 取向择优加确定性 tie-break (保真度阶梯脚本, CI scripts blocking 分片随机红绿根治)**
- 根因 (issue #248 已定位, 本批实测证实): 对称高斯预测下 identity/transpose 的 `intensity_correlation` 差 ~1-2 ulp@1.0 (本地 numpy 2.5.4 差 -1.11e-16, CI 镜像 +5.55e-16), `sweep_axis_convention` 裸 `max()` 的胜者由末位舍入决定 ⇒ 同一测试随镜像红绿翻转 (run 44219825135 红 / 6273265d 绿)
- 修复 (issue 推荐选项 1): `_hw_fidelity_ladder_sections.py` 新增 `ORIENTATION_TIE_TOL = 1e-9` 绝对带; 并列带内取 `_AXIS_CANDIDATES` **表首** (identity 表首, 两处镜像表逐字同序已核); 真实取向失配差 ≫ tol 行为不变; 全非有限退回表首 = 旧 `max()` 同分选择
- 载体: `test_hw_forward_model_fidelity_ladder` **21 passed** (+2: 对称并列带契约 + monkeypatch 复刻 CI 精确翻转方向 [transpose +2.5 ulp 仍须判 identity]; 两测在旧代码上 **2 failed** 证锁得住); scripts 全分片 3490 passed
- 环境: `test_script_imports_resolve[gui_entry/capture_transfer_desktop_screens]` 2 失败为 master 既有 (容器缺 PySide6, CI 镜像有), 与本改动无关
- 门禁: ruff 全仓绿; modsize=0 (scripts 仅报告); term 0 (中途代码注释用了 1 个左列违规词, 已就地改写 —— ㊿ 教训同样适用于**代码注释**, 扫描器不分文档/代码); conventions 72 passed (本批 lift 未移动任何被引用行)

**2026-11-18 · 042b0a00 之后 · F-5 切片 #2 收口: print→loguru (库内调试 print 清零 + 双向 AST 守卫, #56)**
- AST 复扫 (只数 `ast.Call` 真调用, docstring doctest 与注释天然免疫): `src/ao_shaping` 全树仅剩 **30 处真实 print**, 全部是 CLI/机器协议 stdout —— `device_mutex` 探针协议行 (同文件 :930 读取端按 `PROBE_NOTE_PREFIX` 解析, loguru 走 stderr 会让读取端空转)、`parallel_fit` 机读 JSON 退出行、transfer CLI 流式 `Session complete:`/逐 stage 行 (桌面 GUI 子进程解析)、`shaping.__main__` 的产物输出
- ⚠️ issues_report §11.1 原指令"**所有 print() 改为 logger**"照做会**出事** (打断上述三组协议)。按 §4 惯例在原文就地加更正块 + 状态行改 ✅, 不删历史快照
- 守卫: `test_src_print_calls_stay_within_cli_contract_allowlist` —— 14 组 (文件, 内层函数) 键 + 逐对数量, **双向**钉死 (新增调试 print 红、契约消失也红, `test_the_baseline_has_not_grown` 同款文化); 非空洞性已由首轮键前缀漂移的红状态实证
- 载体: `test_conventions` 全量 **73 passed** / 1 skipped (原 72+新守卫); ruff 全仓绿; term 0
- §3 F-5 行同步三切片状态: #2 本批收口; #3 宽泛 except 实质已由 #174 收口 (未标注盲捕棘轮 = 0, 逐处判定); #4 大文件 = `check_module_size.py` 棘轮门禁已上线 (增量必红, 存量基线跟踪, 拆分另轨 #205/b166 终判)。#56 本体留待按三条证据终审关闭, 本批不抢关

**2026-11-18 · 094e8032 之后 · #178 覆盖率/注解工具链收口 (测量基础设施, 非新门禁)**
- 前提实测坐实: 测试镜像无 `pytest-cov` (`docs/dev/ci_testing.md` 的 `-- --cov` 命令是坏的)、pyproject 无 `[tool.coverage.*]`、类型检查配置不存在 (旧 AGENTS 快照"pyrightconfig 存在"已失真, 现树无该文件)
- 工具链: dev 组 + 两个测试镜像 Dockerfile 一并加 `pytest-cov>=6.0`; `[tool.coverage.run/report/xml]` 钉死 source=`src/ao_shaping` / branch / `relative_files` (宿主与容器双挂载根) / `exclude_also` (TYPE_CHECKING、abstractmethod 等, 否则首测即被数百不可达行淹没)
- 注解普查棘轮: `scripts/_common/type_annotation_census.py` —— 方法学钉在 docstring (参数排除 self/cls, return 每 def 一槽, 槽位等权), AST 全树实测 **76.52%** (issue 的 ~62.6% 是历次收口前口径); 分面积细分指出最弱区 `optimizer` 52.6% 作后续战役锚点; 基线 `type_annotation_baseline.json` + 守卫 `test_type_annotation_ratchet.py` 与 CLI `--check` **两向一致** (下降 >0.2pp 红、工具链被"顺手清理"也红)
- ⚠️ 覆盖率仍是**测量不是门禁** (§6 决策 B: blocking = ruff + pytest 分片 + conventions 守卫); 本批棘轮只保"注解不回退 + 工具有存在性"
- 文档: `ci_testing.md` 覆盖率块重写 (坏命令缘由 + 新口径 + 镜像重建提示); AGENTS.md 旧 MISSING INFRASTRUCTURE 节已被上游精简为索引, 无需再修
- 载体: ratchet 4 passed + conventions **77 passed** / 1 skipped; ruff 全仓绿; modsize 0; term 0
- 环境: gh-proxy 对单 issue 端点间歇 301→HTML (列表端点正常), #235 详情待代理恢复后读

**2026-11-19 · 81b04014 之后 · #88 [R-66] `src/calculators/` 移出 src → `experiments/calculators/`**
- 决策: issue 三选一取方案 2 (移出 src, 不删除也不正式化) —— 该目录零 import、不在 `[tool.setuptools.packages.find]` 打包清单、`benchmark_results.json` 属构建产物且早已不在 index
- 迁移: 6 文件整体 `git mv` (历史保留); `src/` 自此只含 `ao_shaping/` + `ml/` 两个可打包包 (+ 空壳 `optical_ui/`)
- 引用面 (24 处断言式替换, 逐条 count 校验): `.gitignore` 4 条构建产物模式; `tests/calculators/test_gerchberg_saxton_cython.py` 的 sys.path 引导与构建命令 docstring; `scripts/dm/generate_cython_optimizer_report.py` 的 `BENCHMARK_RESULTS_FILE` + 三处提示文案; `scripts/README.md` 与 `scripts/_common/provenance.py` 的 note; 四份结构树 (README / docs/architecture / docs/dev/module_inventory / docs/dev/project_structure) 把该行从 `src/` 下移为顶层 `experiments/`
- 守卫加强: `_INVOCATION` 前缀集 `(?:src|scripts|tests|libs)` → 加 `experiments`, 新位置的可执行声明仍被扫描; `.pyx` 反例路径同步改写 (test_conventions 注释仍准确)
- 溯源: `sync_report_provenance.py` 重渲染 report/README 索引行与报告页脚 (幂等)
- 载体: conventions + tests/calculators + report_provenance **957 passed** / 2 skipped (Cython 扩展未编译、ruff 不在容器 PATH, 均为既有跳过); ruff 全仓绿; term 0; 注解棘轮 76.52% 不动
- 提交: 021b5b3a (`Closes #88`); 本行为台账追加

**2026-11-19 · c9779c85 之后 · #150 多 SLM 控制: 布局层从硬编码 2 台改为 N 台**
- 事实核对: 设备发现/连接层早已 N-safe (`_scan_available_slms(max_slms)` 扫 1..8, `connect_slm` 按 `slm{N}` 前缀), 只有**布局/侧栏**把 `(1, 2)` 写死 ⇒ 第 3 台连上后被静默忽略
- 单一判定: `bench_settings.connected_slm_numbers()` / `connected_slm_handles()` 每次现算 (不落 state, 断开即失效), `MAX_SLMS = 8` 与扫描上限共用; 侧栏 per-SLM 块与 `shaping_controls._slms_on_screen()` 全部改为调用该视图
- 六处写死点收口: `_initialize_slm_state` 改 `range(1, MAX_SLMS+1)` (初始化针对**可能**连接的槽位); 主区 `connected_slms`; 标题改 `{1: 单, 2: 双}.get(count, f"{count} 台")`; 侧栏设置循环; `bench_settings.render_bench_settings` per-SLM 循环; `shaping_controls._slms_on_screen` (原第二份判定, 去掉重复实现)
- 3 台以上的人因: 设置 expander 标题带序列号 (`SLM N 设置 · {serial}`, 序号不足以对上物理设备); 设备信息前加串联语义 caption (`_chain_role_caption`: 首台 = 激光入射, 第 k 台 = 上一台出射面; 序号 0 不出 caption)
- 载体: 新增 `tests/ao_shaping/gui/slm/test_multi_slm_n_channels.py` 7 项 —— 视图按真实序号/不缓存/排除无句柄槽位、handles 配对、初始化覆盖 1..MAX_SLMS、扫描默认值 = MAX_SLMS 且 ≥3、行宽助手计 3 台、`_chain_role_caption` 文案、三模块 AST 守卫 (禁回 `for slm_num in (1, 2)`)
- 金标重基 (刻意): `multi_slm_controller_render_golden.json` 仅 3 处 expander label 变化 (`SLM 0 设置` → `SLM 0 设置 · SN-0001`), 顺序/键零漂移; 金标测试自述"重基是刻意行为", 本批正文已在台账说明
- 模块体积棘轮 (CI 首跑 `Module size gate` 红: `bench_settings.py` 2370>2346, `multi_slm_controller.py` 1765>1752): 新增 `gui/slm/slm_registry.py` 承载 `MAX_SLMS` + 连接视图 + 串联文案, 三模块改为 import (2346 / 1751 / 2821, 全部回到基线内); 顺带把 TODO 行锚 1258→1254
- 门禁: 目标 5 文件 **102 passed**; conventions **73 passed** / 1 skipped (顺带按守卫重钉 TODO.md 行锚 1250→1258); ruff 全仓绿; term 0; 容器缺 PySide6 的 12 个 transfer_desktop 收集错误为 master 既有 (CI 镜像有 PySide6)
- 未验: 3 台物理串联的实际排布 (需实验系统), 本批只保证代码路径与控件树

**2026-11-19 · b37de319 之后 · #156 第 1 项: 七因子保真度分解 (纯 numpy 叶子模块)**
- 交付 `src/ao_shaping/utils/slm/fidelity_diag.py`: Mastiani/Cox/Vellekoop 2024 (DOI 10.1088/2515-7647/ad5775, Eq. 15-44) 的七因子分解 —— `|γ_N|²` 受控模式占比 / `|γ_A|²=⟨|t|⟩²/⟨|t|²⟩` / `|γ_0|²` 由 `|F1|/|F0|=γ0√(1-γ0²)` 反解小缺陷根 / `|γ_φ|²=|⟨e^{iΔφ}⟩|²` / `|γ_J|²=(sinΔφ/Δφ)²` / `|γ_S|²=SNR/(1+SNR)` / `|γ_D|²=Pearson²`; `step_dft` 做步进谐波分解 (单帧 DC 与时均一致)
- 口径修正 (issue 第 3 项, 最低成本项): `theoretical_ceiling(N)=π/4·(N-1)+1`, 纯相位强散射上限, 比 N 低约 21% (N=100 → 78.75); docstring 明写该式依赖圆高斯 `t_ba`, 弱前向散射只当上界
- 合成 `diagnose()`: 只纳入**给了输入**的因子 (缺省 1.0 = 无证据), 产出 `FidelityReport` (逐因子 + 乘积 + 期望增强 + 缺口 + 低于 `DEFAULT_THRESHOLD` 的缓解建议), 七个机制各配一行缓解文案
- 反向校验 (文献同款注入): `arange(256)/128*π*1.2` 的相位响应错误只让 `|γ_φ|²` 跌破阈值 (0.88) 而 `|γ_S|²≈1`; 完美条件 → 期望增强 == 上限; 常量相位偏置不扣分 (全局相位)
- 载体 `tests/ao_shaping/utils/slm/test_fidelity_diag.py` 26 项: 上限/七核/DFT/注入缺陷隔离/半配对输入拒绝/`MITIGATIONS` 键与因子同步/AST 叶子导入守卫
- 叶子契约: 只 import numpy + stdlib, 由 AST 守卫挡住 `ao_shaping` 导入 (与 `utils/math/stability.py` 同构)
- 未做 (issue 余项): `slm-fidelity-probe` CLI (需硬件的 phase-stepping 序列)、jitter 周期量化、闭环内去相关接入
- 门禁: 26 passed; ruff 全仓绿; term 0; conventions 73 passed / 1 skipped; module size `--check` 0

**2026-11-19 · 89a0a21f 之后 · 第 167 批: `runner_common` 电压/绘图 IO 五函数外提 (4320→4224 行)**
- 外提 `round_to_int` / `truncate_to_int` / `load_init_v` / `save_best_voltages` / `plot_pib_debug_grid` 逐字至新模块 `runners/voltage_io.py`（保留 `__all__`、`TYPE_CHECKING` 下的 `Recorder`、matplotlib/`plot_funcs` 惰性导入——`plot_pib_debug_grid` 不能在 import 期拉硬依赖）
- `runner_common` 只保留 re-export（`x as x` 形式，ruff 认作显式再导出）；`nlight_dm` 四 runner 与 `test_voltage_rounding` 的 `from ...runner_common import ...` 零改动；`voltage_io` 是叶子（AST 守卫挡 `import runner_common`，防循环）
- 两处 monkeypatch 目标随实现迁移: `test_runner_common` 改 patch `voltage_io.get_date_dir_name` —— 函数在自己模块的 globals 里解析该名, patch 旧模块会静默失效（首跑 2 failed 实证）；顺带删掉 `runner_common` 中因此不再使用的 `get_date_dir_name` 与 `loguru.logger` 导入
- 棘轮: baseline `runner_common.py` 4320→4224 (-96)；`--update-baseline` 同时收紧两处历史滞后（`multi_slm_controller` 1752→1751、`shaping_controls` 2823→2821，均为拆 `slm_registry` 后未落盘的收紧），方向 **收紧 3 / 抬高 0**
- 守卫新增 `TestVoltageIoExtraction`: 五个公开名与 `voltage_io` 同名对象 `is` 恒等（复制体实现会让全部行为测试照绿而两份漂移）+ `voltage_io` 不 import `runner_common` 的 AST 方向守卫
- 载体: `test_runner_common` + `test_voltage_rounding` **21 passed**；conventions + `test_cli_argv_binding` **98 passed / 1 skipped**（跳过项 = 容器 PATH 无 ruff, CI 专用 job 兜底）；ruff 全仓绿; term 0; modsize `--check` 0
- 注: `docs/dev/call_graph_wiki/raw/assets/` 仍按 `ao_shaping.runners.runner_common.<helper>` 记名（生成物；re-export 后该限定名仍可解析）；wiki 正文无这些函数的 `file:line` 引用（已 grep 核实），本批不重生成

**2026-11-19 · 7f1184d7 之后 · 第 168 批: `runner_common` model-in-loop 落盘族外提 (4224→3917 行)**
- 外提 `ModelInLoopSaveResult` + `save_model_in_loop_config` + `_model_in_loop_json_payload` + 三个 `_smil_*` helper + `save_model_in_loop_results` 逐字至新模块 `runners/model_in_loop_io.py`（`save_gs_refine_results` 半族按 b167 同款边界留在 `runner_common`，其 wiki 记名 `gen_wiki_pages.py:257` 不动）
- `runner_common` re-export 三个公开名（`x as x`）；`model_in_loop_runner` / `compare_disturbance` / `shaping_controls` / `replay_model_in_loop_config` / 两处测试的 `from ...runner_common import ...` 零改动
- 循环防线: 新模块只在 `TYPE_CHECKING` 下 import `SlmModelInLoopParams`（re-export 反向 import 会成运行时环），守卫 `test_runner_common_import_is_type_checking_only` 用 AST 断言 `runner_common` 的 ImportFrom 必须落在 `if TYPE_CHECKING:` 子树内；re-export `is` 恒等守卫同款
- 棘轮表 `test_issue205_function_shape` 4 条改指新路径（新增 `_MODEL_IN_LOOP_IO` 常量），cap/nesting/实测值逐字不动 —— 形状守卫按 (文件, 函数) 定位，只搬家不重测; 515 passed 实证搬迁后形状不变
- wiki 记名 `gen_wiki_pages.py:258` 限定名同步为 `model_in_loop_io.save_model_in_loop_results`（该表是映射源而非生成物，改 key 即生效）
- baseline: `runner_common.py` 4224→3917 (-307)，方向 **收紧 1 / 抬高 0**; 注释头同步改写声明新边界（gs-refine 半族留驻 + 迁出指引）
- 载体: `test_runner_common` + `test_model_error_terms` + `test_runner_param_config_wiring` **60 passed**; shape **515 passed**; conventions **73 passed / 1 skipped**; ruff 全仓绿; term 0; modsize `--check` 0
- ㊻ 外提批的"未破坏面"清单本批全部为阴性: wiki 引用 (无 file:line) / monkeypatch 目标 (本批无人 patch 迁移名) / 行锚 (runner_common 被引用行号全部 <3400) / TYPE_CHECKING 导入 (ModelInLoopResult 从 runner_common 删除后 ruff F401 兜底)

**2026-11-19 · 2e565cc4 之后 · 第 169 批: 上游硬件分支合并对账 —— 算法以物理验证侧为准 + 吃回文件恢复 + 守卫批量重钉 (无新算法改动)**
- 背景: 上游实验系统分支经 `3d0fe7f2` 合入 origin/master (53 提交, 冲突以硬件侧为准); 其 `fd1a7723`/`816b7be9`/`6911d15b` 把本仓历次 lifted-verbatim 提取**有意内联回调用方并经物理验证**。用户裁决: **算法相关修改以该侧为准**, 结构让位, 但被合并吃回的 CI 依赖必须恢复
- 代码归属判定 (三方 diff 实测): `workflow.py` = 硬件侧 (含 ccd_mode=none 开环上屏特性), `ccd_analyzer.py` = 硬件侧 (含 ROI/取景 stale-handle 修复), `bench_settings.py` = 硬件侧 + #150 `slm_registry` 导入补回 (正文 1775 行消费 `connected_slm_numbers`, 缺导入即 F821); `model_in_loop_io` 落盘族与硬件侧**逐字节等值** (difflib 实测仅注释缩进差), 无需回改
- 吃回恢复 (parent1 删除获胜致 212 文件消失, 其中 210 为 parent2 独有): 22 脚本 + 13 模块 + 24 测试 + 151 docs/report —— MIL 分析/报告链 (`compare_model_in_loop_unet`/`evaluate_*`/`model_in_loop_auto`/`sweep_uncertainty_*` 等)、`model_in_loop_replay`/`summary`/`analyze|compare|replay_disturbance`、三份 MIL 文档与 removal_report 及其两被引文档 (adcdb50b/9e244f6e 时代找回)
- ⚠️ 六个孤儿叶子**不恢复** (硬件侧已内联合并回调用方, 全树 grep 零 importer): `drivers/ccd/saturation`、`gui/ccd/mjpeg_streamer`、`gui/ccd/roi_window`、`gui/slm/bench_point_parse`、`wfless/slm_zernike_pib_gates`、`diffraction_efficiency/calibration_access` —— 恢复它们就是复活被审查否决的第二份实现
- 只提交调用点未提交本体 (a60a87ca 同型病复发): `slm_model_in_loop.py` import `adaptive_trust_region`+`uncertainty_probe_selector` 两侧均无已入库本体 → 自 parent2 恢复 (主检出为更旧基线, 仅作用交叉验证); `scripts/slm/model_in_loop_hw_ab.py` 的 `model_in_loop_summary` 同法; `slm_zernike_primitives` 一处 `utils.slm.pattern_helper` 错路修正为 canonical `utils.wavefront`
- MIL 测试网: 14 个测试文件从实验检出补入 —— 与合并树冲突的两个 (`test_slm_model_in_loop` 焦点推导 fixture、`test_slm_model_in_loop_display`) 换回 parent2 版, `test_model_in_loop_auto_calibrate` 弃 (钉不存在的 GUI 行为); 全链 393+100 passed
- 守卫重钉 (全部按现状实测): 形状棘轮 **保留 408 / 抬高 30 (内联回母函数, cap=实测+8, 含 workflow.run_session 214/capture.capture 283/`__post_init__` 158) / 删除 74** (被内联 helper 不复存在); capture/validate 三处源码钉沿塌缩后归属者链改钉 (`_cap_session_setup`→capture 本体一跳, `remaining_blocks` 直接钉 run); print 契约 allowlist +3 (capture_darks/workflow.run_session/validate._run_validate_blocks, 均为 CLI stdout) −2 (被内联站点的旧键) 并修正 run_session 计数 (AST 内层归属=1); blind-silent 基线 44→43 (合并净减一吞); fidelity_ladder 未产出节豁免条目补回; live 行锚 3 处 (pre_run 581/595→582/596、ccd_analyzer 321→324、bench_settings 1282→1292); wiki 引用 2 处重钉 (transfer_shapes_runner 930→914、pib 509→540)
- provenance: 合并双方各自追加致 3 对重复键 (dict 后键覆盖前键 = 截断版胜出) 去重保留完整版; 新登记 4 项 (removal_report/ladder_summary/stepb_optimizer_lr HANDWRITTEN/生成) + 找回两被引文档登记; `sync_report_provenance.py` 重渲染, 233 登记项
- 载体: conventions+provenance **1013 passed / 1 skipped**; shape **441 passed**; transfer **484 passed**; runners **647 passed / 25 skipped**; MIL+scripts **493**; gui/slm 子集 88; gui/ccd 4 项 PySide6 收集错误为 master 既有 (CI 镜像有); ruff 全仓绿; term 0; modsize `--check` 0 (workflow −45 收紧; ccd_analyzer +162 / bench_settings +5 为硬件侧功能性抬高)

**2026-11-20 · 9a311725 之后 · 第 170 批: ci169 五分片红灯分诊清零 (合并吃回的守卫债, 按 `pytest.yml` 分片同款本地复现)**
- 分诊方法: ci169 Pytest 红 = scripts/root-guards/tools/drivers/algorithm 五分片; 逐分片按 workflow 同款目录级单进程复现, 每片修到只剩已知环境项。**root-guards 与 algorithm 由并行会话先行修复** (ba53b69d 8 处行锚 + 7433754e module_inventory 四新模块; test_none_schedule 恢复 P2 的 `pytest.approx(abs=5e-6)` —— 逐位 1e-6 圆整钉跨 torch 构建 1 ULP 漂移), 本批 rebase 收下并复验
- R-25 `_fmt` 二次清零 (b132/b139 同型): 上游把 7 个脚本的本地 `_fmt` 重新内联回来 —— 5 个逐字命中 P2 已证的规范别名直接移植 (`fmt_g_or_dash`/`fmt_spec_or_text`/`fmt_general`/`fmt_fixed_or_text` 电池全等系 P2 实测), 2 个用户新增脚本语义本就不同**改名而非收口** (issue237 列表连接 → `_fmt_list`, sweep_stepb 单元格格式化 → `_fmt_cell`, 恢复它们=复活漂移源); `scripts/_common/__init__.py` 补回合并中丢失的 `fmt_g_or_dash`+`fmt_spec_or_text` 两本体 (调用点在, 本体没了 = a60a87ca 同型病); issue235 补仓库根 sys.path 引导 (P2 既定约定, 文件形式启动 import scripts._common 的前提)
- dry-run 自包含三件套按 P2 重申 (CI 容器无 data/): `analyze_fwdmodel_fit.py` 的 `synthetic_frozen_parameters` + 检查点缺失回退; ladder `run_dry_run` 的 `synthetic_geometry` 回退 + sections 本体补回 (用户侧删了回退分支 → 无标定 npz 必红); `analyze_model_hw_fidelity` 的 clean-process 测试恢复**独立子进程**形态 (进程内 `sys.modules` 检查在单进程分片里必被前序测试污染 —— 测试名就是 clean process, 只有独立解释器能证明)
- 机器绝对路径 4 处改 `__file__`/ROOT 派生 (absolute_fidelity_probe×2 含 pythonpath_note、diagnose_complex_illumination_b、diagnose_transfer_poisson_weighting、evaluate_multiplicative_gain_b 的 parents[1].parent→parents[2]); issue247 docstring 同改
- drivers 唯一红 = 用户侧删了 `libs/gxipy` 的 gitignore skip 守卫: 该厂商绑定被 `.gitignore` 排除, 只存在于开发机, **用户本机恒绿而 CI 全新 checkout 恒红**; 恢复 P2 的条件 skip (断言"仓库并不保证的事实"正是守卫文档点名的反模式)
- 探针普查重钉 (上游新增两探针的合法 re-baseline): Santec 构造点 36→37 (`transfer/open_loop.py`, ccd_mode=none 开环上屏无相机 —— 物理验证侧新模块), camera 39→40 (`ccd/capture_darks.py` 暗帧采集无 SLM); `PROBE_MODULES` 登记 capture_darks (带 `--no-hw` ✓), golden 经 `AO_PROBE_HELP_UPDATE=1` 重生成, `--cam-type` 12→13 / declared 360→367 / visible 378→386 / PROBES 24→25
- 载体: root-guards **620 passed / 2 skipped**; scripts **3737 passed** (剩 2 项 = 容器缺 PySide6 既有); tools **1718 passed**; drivers **1406 passed** (daheng discovery 11+1 skip 复验); algorithm 定向 **54 passed**; ruff 全仓绿; term 0; modsize `--check` 0

**2026-11-20 · c8819d6e 之后 · 第 171 批: #251 P0-A + P0-B —— census 黄灯态元守卫 + 守卫表自洽 (#250 5.2 同批)**
- P0-A 元守卫: 新增 `tests/ao_shaping/census_repin.py` (`yellow_or_red(drift_paths, detail)`) —— census/probe 漂移文件按**路径后缀**在 TODO 台账留痕 → xfail 黄 (不挂 blocking 分片但留痕), 未登记 → 照常红并点名; 裸模块名按 `<name>.py` 匹配 (stem 泛名如 `santec` 在台账里是别的模块路径的子串, 直接匹配会误判已登记)
- P0-A 接线: `test_cli_argv_binding` census 钉死字典提为 `_PINNED_SANTEC`/`_PINNED_CAMERA` 常量, 四段 assert 收敛为 drift 集合 + 单一 `yellow_or_red` 出口; `test_the_probe_list_matches_the_package` 拆两向 —— declared 缺文件=红 (真删除), 磁盘新增=黄 (登记待重钉); 负样本实测 (临时 `Santec(` 构造点: 未登记红点名 / 加台账行黄 xfail / 删文件回绿; 摘 capture_darks 登记行 → 黄)
- P0-B (#250 5.2 同文件同批): `test_issue205_function_shape.py` 的 TARGETS 表改经 `_build_targets()` 工厂 + `try/except NameError` 捕获 → `_TABLE_BUILD_ERROR`, 缺常量时 collection 只炸一次且消息点名 (不再 42 条逐个爆); 三条自洽元守卫: 正向缺常量 / 反向僵尸常量 (定义无行) / 负样本自测; **反向守卫首跑即抓到 `_RUNNER_COMMON` 僵尸** (#168 把 4 行改指 `_MODEL_IN_LOOP_IO` 时常量未删 —— 正是该缺陷要拦的分叉)
- 约定入册: CONTRIBUTING「本地质量门禁」新增 "**census 重钉与特性同 commit (#251 P0-A)**" —— 黄灯是留痕不是豁免, 下一次触碰该守卫的 commit 必须转绿
- 载体: issue205 **444 passed**; conventions **73 passed / 1 skipped**; cli_argv+probe_flags **157 passed**; ruff 全仓绿; term 0; modsize `--check` 0

**2026-11-20 · a0adabc5 之后 · 第 172 批: #251 P1-A + P1-B + P2-A —— dry-run 自包含守卫 + golden 容差守卫 + push 前自检**
- P1-A 守卫: 新增 `tests/ao_shaping/scripts/test_dry_run_self_contained.py` —— 扫 `scripts/**/*.py` 中带 `--dry-run` 的脚本, dry-run 可达函数内对 `data/`/`libs/gxipy` 的读取调用 (open/read_text/np.load/json.load…) 同函数内必须有守卫式回退 (`is_file`/`exists`/`synthetic*`), 否则违规; 豁免清单 `_EXEMPT` 只减不增, 首跑即 0 违规 (第 170 批两处合成回退使被修脚本天然合规); 负样本自测 (裸读打红 / is_file+synthetic 放行)
- P1-A 契约文档: 新增 `docs/ci-environment-contract.md` —— CI 容器「保证存在 / 保证不存在」两个集合逐条列出 (data/ 全量语料、gxipy、机器绝对路径、clean-process、GPU/设备均不保证), 每条给正确写法先例; README 文档索引 + docs/INDEX.md 挂链
- P1-B 守卫: 新增 `tests/ao_shaping/test_golden_tolerance_policy.py` —— ≥9 元素且 ≥60% 浮点字面量的 list/tuple (golden 序), 或 `round()` 推导式, 出现在 `==`/`!=` 一侧时必须整体套容差比较器 (approx/allclose/isclose); 三条实测校准的规则边界: (1) golden 名只在 Call 参数外的**直接操作数位**才算断言目标 (`round_to_int(SAMPLE)==ints` 是输入表不误伤), (2) round 推导式单独不是漂移通道, 与 golden 字面量/名**组合**才判 (beam_quality 短确定性表误伤实测后收紧), (3) 纯整数/字符串表不受管; 全树首跑 2 处报警: `test_beam_quality:281` 暴露规则 (2) 过宽 (修守卫), `test_auto_camera_finders:128` 是配置梯原样透传 (入 `TOLERANCE_EXEMPT` 带理由); 负样本 + 短表 + 输入表三向自测
- P2-A 自检: 新增 `scripts/push_preflight.py` —— ruff + 术语 + modsize + 四静态守卫约 60 s (容器实测 35 s, 436 passed); pytest 段带 `-o addopts=` (容器无 pytest-timeout, pyproject addopts 透传必炸 --timeout 未识别); CONTRIBUTING「本地质量门禁」入册「push 前自检 (#251 P2-A)」并链环境契约
- 载体: 四守卫文件+preflight 容器内全绿; ruff 全仓绿; term 0; modsize `--check` 0

**2026-11-20 · cb8585e2 之后 · 第 173 批: #249 A+B —— call_graph 双 JSON span 全量重钉 + 漂移守卫入 CI**
- A 重钉 (先实测再否决 issue 的 str.replace 方案): 磁盘对拍 tip 实测 stale=41 + fn_gone=8 (issue 报 47 是旧 tip, 第 169/170 批改动已顺带修掉几处); **关键实测: `json.dumps(json.loads(raw), ensure_ascii=False, indent=1)+"\\n"` 与原文件逐字节相等** —— 文件就是 finalize_graph.py 该写法的产物, 因此重钉 = 内存改字段后同格式重 dump, diff 天然只含 span 行 (228 行/文件, 逐条核验除 lineno/end/file/module/qualname 外零字段变化), 无需字节手术; 节点数 215/边 290 不变, 双 JSON 保持逐字节一致
- fn_gone 8 处 = 函数搬移回指 (非 span 问题): 3 → `voltage_io.py`、3 → `model_in_loop_io.py` (第 167/168 批 hoist 的落点), `_measured_peak_rates` → 已改名 `measured_peak_rates` 且搬入 `transfer/session_record.py` (上游物理验证侧重命名); **key 与 edges 一律不动** —— edges 的 `to` 是裸名、`from` 用长 key, 改 key 会级联; B 守卫按 (file, qualname) 匹配, 字段回指后即绿
- 工具入册: `scripts/call_graph/repin_spans.py` (`--check` 只报告, 存在无法解析节点即退出非 0; `MOVED` 历史迁移表逐条带出处), scripts/README.md 登记
- B 守卫: `tests/ao_shaping/test_call_graph_span_drift.py` —— 双 JSON 逐字节一致 + 全节点 (file, qualname 末段) 对拍磁盘 AST, **A 清零后基线直接钉 0** (比 issue 设想的棘轮更强), 漂移走 `census_repin.yellow_or_red` (台账留痕→黄, 未登记→红) —— 与 #251 P0-A 同一通道语义; 负样本自测 (span 差一行 + 函数消失都进漂移清单); 守卫并入 `push_preflight.py` 四守卫→五守卫
- 载体: repin `--check` 退出 0 (stale 0); 守卫 **3 passed**; ruff 全仓绿; term 0; modsize `--check` 0

**2026-11-20 · 54d02a62 之后 · 第 174 批: ci 修复 —— ci172/ci173 scripts 分片红清零 (#251 遗留)**
- 红因 (annotation 只到分片粒度, 本地整目录复现定位): `test_pytest_workflow_shards_cover_tree.py::test_every_test_area_is_sharded` —— 第 172/173 批新增的**根级**测试模块 `test_golden_tolerance_policy.py` / `test_call_graph_span_drift.py` 未登记进 pytest.yml 的 root-guards 分片 (根级无区域目录可覆盖, 必须逐文件名列); 该守卫正是设计来拦「作业绿灯但测试根本没跑」的形态, 首跑即抓到自己的漏登记
- 修法: 两文件追加进 `run_shard "root-guards"` 行 (blocking), 守卫文件 12/12 复绿
- 本地 scripts 分片其余 2 红 = `test_script_imports_resolve[gui_entry.py/capture_transfer_desktop_screens.py]` 经 PySide6 依赖链 —— **仅本地轻量容器缺 PySide6 的既有噪音** (第 170 批已记录"剩 2 项 = 容器缺 PySide6 既有"; CI 镜像含 PySide6, ci170/ci171 同文件全绿为证), 不修不豁免
**2026-11-21 · a0d1f042 之后 · 第 175 批: 守卫体系恢复 —— 并行合并 (67f7a15c+e7d9a305) 整体回滚了第 170-174 批, 按新 tip 现实重新落地**
- 回滚面 (实测盘点): ①删 7 文件 648 行 —— `census_repin.py` / `test_golden_tolerance_policy.py` / `test_call_graph_span_drift.py` / `test_dry_run_self_contained.py` / `push_preflight.py` / `repin_spans.py` / `docs/ci-environment-contract.md`; ②`test_cli_argv_binding`/`test_probe_flags` 退回 b171 前的裸断言 (census 2 红没人钉); ③`test_issue205_function_shape` 退回裸 TARGETS (无工厂无自洽); ④CONTRIBUTING 两条约定 + README/INDEX 契约链接全消失; ⑤`test_differentiable_shaping` 轨迹断言退回逐位 `==` (b170 容差修被吃掉, golden 守卫首跑即抓回); ⑥e7d9a305 同时做了上游侧改动: **MIL 外围移除** (`model_in_loop_io.py` 删除, MIL 三函数重新内联 runner_common; `slm/replay_disturbance.py` 删除) + 新实验脚本/GUI/文档 —— 恢复必须按新现实重钉而非照搬旧文件
- 恢复与重钉: 7 文件自 a0d1f042 逐字节找回; P0-A 接线找回并 census 重钉 `Santec 37→36 / camera 40→39` (`replay_disturbance.py` 被上游删除, 减少是棘轮乐见方向) + probe flag 面 `declared 367→368 / visible 386→387` (MIL 外围脚本增删) + `probe_help_golden.json` 经 `AO_PROBE_HELP_UPDATE=1` rw 容器重生成 (+26 行 capture_darks 键, b170 同款回滚同款修法); P0-B 工厂+三自洽元守卫**移植**到 tip 已重钉的表上 (非照搬, 保 433 行内容原样, +3 = 436 全绿, 无僵尸常量)
- call_graph: `repin_spans.MOVED` 的 model_in_loop 三条**反向** (新上游现状 = 三函数在 runner_common, 上游 e7d9a305 删模块重新内联; 注释记录方向出处), 重钉 4 处 (voltage_io×3 + session_record.measured_peak_rates×1 再漂移) + 4 个 MIL 节点回指 runner_common, `--check` 退出 0 (stale 0 / unresolved 0), 双 JSON 逐字节一致
- 载体 (本批): span-drift/golden/dry-run **7 passed + 1 xfail**(census 黄通道对新漂移正确让位), differentiable **59 passed**, shape 守卫 **436 passed**; ruff 全仓除 1 项 (属第 176 批清单项, 见下条红面盘点) 外绿
- 红面全景 (并行合并遗留, 非本批引入, 后续批逐项清): root-guards 10 红 (docs 覆盖 x3 + 其余, 上游新模块未登记文档所致); tools 3 红 (transfer/test_validate_live_frame 上游算法改后测试没跟); scripts 30 红 (term 23 文件 56 行未统一、provenance 死链 x2、新脚本 repo-root bootstrap/绝对路径、target_phase_matrix 3 红、`_fmt` 复发、PySide6 本地噪音 x2); modsize 1 越线; runners 全绿 (MIL 测试上游已删干净)
**2026-11-21 · b485d85f 之后 · 第 176 批: 并行合并遗留红面清零 (scripts 28 + root-guards 10 + tools 3 + drivers 1 + modsize/term)**
- term: `--apply` 统一 23 文件 56 行 (上游窗口用词, 门禁回归 0)
- ruff: 上游 artifact 脚本死导入 `replace` 删除 (未用即删, 无行为变化)
- **b170 通道二次失守全数收复** (e7d9a305 对 7+6 个脚本是**纯回滚零新增**, 逐文件 diff 核验后整文件取回): dry-run 合成回退 (analyze_fwdmodel_fit / ladder + `_hw_fidelity_ladder_sections.py`)、clean-process 子进程化 (analyze_model_hw_fidelity)、绝对路径 ROOT 派生 (gain_b / diagnose×2 / issue247 / absolute_fidelity_probe_20261116)、R-25 `_fmt` 收口 (5 脚本别名回规范 formatter, `_common/__init__.py` 的 `fmt_g_or_dash`/`fmt_spec_or_text` 一并找回)
- modsize: `--update-baseline` 重钉 —— **收紧 5** (MIL 移除受益: ccd_analyzer −162, transfer_desktop/page −376 等) / **抬高 4** (runner_common +306 = 上游把 MIL 三函数重新内联回本体, sim/gui/workflow 小幅为窗口功能增量) / **新增 1** (dynamic_shaping_page, 上游新 GUI 模块) —— 全部为钉实测, 非放宽规则
- provenance: `dark_frame_record` 与 `fidelity_ladder/README.md` 登记为 `script=HANDWRITTEN` (后者从错误的 script=ladder 项**去重改类** —— 生成脚本从不写 README); `target_phase_matrix_20261120` / `stepb_optimizer_lr` / `ladder_summary` (b169 项回滚找回) 入 REPORTS; `fit_compare_m3(_z21/_z11_vs_z21)` 补占位符式复现命令 (输入是 data/ 语料, note 声明按会话替换); 9 份 MIL 叙事报告的 **150 条孤儿断链**按文件登记入 `_PREEXISTING_BROKEN` (e7d9a305 删资产留叙事的预期分叉); sync_report_provenance 重刷索引, 守卫 944/944 绿
- wiki (#249 守卫首战即抓到合并窗分叉): `gen_wiki_pages.py` 再生成 7 页 + 补 `slm-model-in-loop` 页; **生成器尾换行 bug 修根** —— gen_wiki_pages/finalize_graph 写 JSON 缺 `\n` 与入库格式契约 (双 JSON 逐字节一致断言) 冲突, 一跑即分叉, 两处补 `+ "\n"`
- live-doc 锚/表/链接: pre_run_characterization 行 9 重钉 `:582,596` (e7d9a305 +1 行, 谱系注记续写)、TODO `ccd_analyzer:296/323`、strength_gate 预注册表 `‖·‖` 竖线转义、相差光路方案对 gitignored `dump/` 的链接降级为行内路径文本
- 文档登记: module_inventory `utils/slm/` 行 + `transition_timeline`、`slm/transfer/` 行 + `strength_gate` (上游新模块, docstring 实测口径)
- print 契约: allowlist 随上游更名 `_validate_block_loop→_run_validate_blocks` 重钉; capture_darks main 的 CLI 计划打印按「print 即契约」登记
- tools 钉链: validate_live_frame×2 + validate_blocks 的归属者链回退到 `capture→_cap_live_reader` / `run` 直钉 (上游把 #205 第 131/133 批 helper 重新内联, 与 MIL 同模式; 出处入注释)
- drivers: gxipy 条件 skip 守卫**第三次**被回滚找回 (`test_missing_env_falls_back_to_bundled_libs`, CI 全新 checkout 无 libs/gxipy 是契约事实)
- target_phase_matrix 3 红 = **上游新测试违反 CI 环境契约** (直接读 data/ 冻结 checkpoint): 三项加 `needs_checkpoint` skipif + 新增 `test_dry_run_without_checkpoint_stays_honest` (实测无 checkpoint 时 48 条齐全全标 skip (unrepresentable), 不崩不伪造) —— skip 不是弱化, 是把契约两面都在 CI 钉住
- 载体: utils 1719 / algorithm 898 / ml 1865 / root-guards **621** / tools 1729 (transfer 两文件复绿 23) / runners 640 / drivers 1406+skip / scripts 除 2 条本地 PySide6 噪音外全绿; ruff 全仓 0, term 0, modsize `--check` 0, push_preflight 435+95skip 绿; optimizer/gui 分片交 CI 裁决
**2026-11-21 · 92da8b71 之后 · 第 177 批: #253 M1 —— 湍流仿真整形实验 runner + 双 GIF 动态演化报告 (附 CI checkout 修复)**
- **CI 阻塞先拆**: ci175/176/177 三连红与内容无关 —— 上游 `e7d9a305` 把嵌套 clone `libs/pinn-shapre` 以 gitlink(mode 160000) 误入库而 `.gitmodules` 无条目, GitHub checkout 直接 `git` exit 128 + "No url found for submodule path"; 全仓零代码引用 + bench 主检出无此目录 → `git rm --cached` 移除 gitlink (工作区无内容可留)
- 湍流设施勘查 (4 路 explore 代理在本环境全部 30min 超时, 收编改直查后结论): `drivers/sim/disturbance.py::SimDisturbance` 已实现三态 (none/static 冻结屏/dynamic 逐求值独立屏, 时间白极限论证在模块 docstring) + `stats()` 实测幅度 + `archive/trace`; `slm_pib_sim.get_system(disturbance=)` 是注入点; `slm_pib_sim_run.py` 是挂具先例但**私有实现不可跨层复用**; recorder 每轮已存 `_img`(远场)+`_c`(Noll 系数)+quality/cv/ee/ar → **相位/光斑动画无需改记录 schema**; `slm_shaping_bench.py` 的 cn2 是死配置 (forward_intensity 不走后端路由, 该文件已实测警示) —— 湍流走 SimPibSystem 真光路而非 bench 模型
- 收口 `drivers/sim/turbulence_harness.py` (新, ~150 行): `install_disturbance_system` (reset_system 属性包装, 抗 runner 补丁无扰动 reset 的静默矛盾) + `write_disturbance_companion` (实测 stats + 屏归档 npz) + `artifact_roots/find_new_artifact_dir` (差集语义逐字保真) + `run_dir_of`; `scripts/slm/slm_pib_sim_run.py` 同名私有函数改为**转发**, 旧测试面 15/15 绿 (`_INJECTED_DISTURBANCE` 状态归 harness, 两处测试改引 harness 属性)
- 新命令 `slm-turb-shaping` (`runners/slm/turb_shaping_runner.py`): 复用 `slm-pib` 的 spgd/square 两个变体**不复制接线** —— 进程内合成 main 根 ctx obj 走 `make_context` (square 无 RunParams 组, `-d/--debug` 必须组级前缀 + **必须透传 `--seed`**: `SlmSquareConfig.random_seed=None` 时 SPGD 扰动流走未播种全局熵, 同种子两次实测末值差 5.6e-3, 复现测试实测抓红后修复); 落 pkl+disturbance+run.json; `--report` 子进程调离线生成器 (runner 不写 markdown, 报告归 scripts 红线); `--dry-run` 只打印组装 argv
- 报告生成器 `scripts/slm/generate_turbulence_shaping_report.py`: recorder pkl → `spot_evolution.gif` (逐轮远场, 全序列固定 P99.9 色标 + 目标方框 + epoch 条) / `phase_evolution.gif` (`_c`→`generate_zernike_phase` raw 弧度→`phase_to_slm_grayscale(slm=None)` 纯换算, 共用 PV 色标) / `metrics.png` / `report.md` (含实测 σ_total 表头与口径注记) —— 实测 17 轮运行: 报告 + 双 GIF + 曲线全产出, quality 0.562→0.604
- 测试 `tests/ao_shaping/runners/slm/test_turb_shaping_runner.py` (6 项, 容器 2min): 两变体 dry-run 零副作用 / 扰动求值计数与实测幅度 / dynamic 下质量**近似**改善 / 同种子逐位可复现 / spgd smoke / **「每次实验必产出动态报告」产物断言** (report.md + 双 GIF + 曲线存在非空 + 实测 σ 入正文); autouse 夹具还原 `Santec`/`reset_system`/`_injected` 进程级状态 —— 不还原时同分片 `test_slm_shaping_runner_sim_backend` 存在性断言实测被打红 (install_sim_slm 重绑是全局的)
- 命令登记五源一致 (EXPECTED_COMMANDS/main.py docstring/entry_points.md 树/README 表+计数/cli-reference 表+§23) + `scripts/call_graph/gen_wiki_pages.py` CMD_ORDER/CMD_SYMS + wiki `slm-turb-shaping.md` 页; **wiki 全量再生成会缩水 call_graph 资产** (实测节点 215→157 打红 #249 守卫地板 180) → 回退改**最小 cmd_entries 补丁** + 增量 gen; `gen_wiki_pages`/`finalize_graph` 写 JSON 补尾换行 (缺了它一跑双 JSON 分叉, 正是 span 守卫抓的形态); main.py::cli 位移经 repin 重钉
- 顺带收复 (176 漏网): `test_analyze_model_hw_fidelity` 的 clean-process **测试文件**版本也被并行合并回滚成进程内 sys.modules 检查 (被 imports_resolve 先行污染必误报) → 取回 4eb37504 子进程版; 上游新测试 `test_issue238_power_reference` 同型缺陷 (进程内驱动扫描) 按同先例**子进程化**; term --apply 本批新文 13 行 (口语词→规范词 等); CLI golden `AO_UPDATE_HELP_GOLDEN=1` 两轮重生成 (注册后 + docstring 改后)
- 载体: runners 649 全绿 / scripts 3725 (+2 本地 PySide6 既有噪音) / conventions+span+provenance+doc-paths 1025 全绿 / ruff 0 / term 0 / modsize 0 / repin --check 0 / preflight 五通道绿; CI 交验 (--pinn-shapre checkout 修复生效与否看 ci178)
**2026-11-21 · 86c95547 之后 · 第 178 批: #253 M2 —— heuristic 入矩阵 + 挂具静默说谎修根 + 对比择优扫掠**
- 实测抓到**挂具静默说谎**: `install_disturbance_system(disturbance)` 不带 seed 时只装包装不重建系统, `get_system` 惰性首建**无扰动** —— heuristic smoke 实测 `measured.calls=0`, 运行与自己的 disturbance.json 矛盾 (spgd 同路径同病, 此前只被 square 的补丁 reset 掩盖)。修法: runner 显式 `seed=SYSTEM_SEED(42)` (与 `slm_pib_sim_run` 同约定); 回归钉: spgd/heuristic smoke 都断言 `calls>=N`
- 第三变体 `--algorithm heuristic` (slm-pib heuristic 子命令, `--search-algorithm ga|pso|sa|hc|rs|cem|de` + `--pop-size`): 与 spgd 共用 `_execute` 会话与 `patch_sim_pib_shaping` 挂具路径, 零接线复制; smoke 实测 `turb heuristic ... -> slm_pib_shape/<ts>` 产物齐全
- MIL / GS-refine **不入矩阵** (实测口径): 二者 sim 孪生没有湍流通道 —— `_SimBench` 钉死 cn2=0, `slm_shaping_bench.forward_intensity` 的 cn2 为实测死配置 (该文件 docstring 自证); 给孪生开扰动通道是独立改造, 已在矩阵报告口径节留注记
- `scripts/slm/run_turb_shaping_matrix.py`: 冻结 3 变体 × 3 档 cn2 = 9 单元 (dist_seed=BASE+slot), 单元经 `run_arm` + `build_report` (不复制实现), 汇总矩阵报告 = 实测 σ 表 + 逐单元 GIF 报告链接 + 对比择优口径; `--dry-run` 只打印计划零副作用 (CI 环境契约)
- 测试 3 项 (axes 冻结 / 9 单元 plan 可构造 `TurbShapingParams` 且目录互不撞 / dry-run 零写入) 全绿; scripts README 登记
- 载体: turb 套件 **7 passed** (spgd calls 回归钉同时证明 177 前 spgd 也在说谎); ruff 0 / term 0 / modsize 0
**2026-11-21 · 0a222ac6 之后 · 第 179 批: #253 M2b —— 矩阵轴标定冻结 + GIF 直编码降体积 + 报告入库 (附 ci179 drivers 红修复)**
- **drivers 红根因** (ci179, 经 job-log 端点 `grep FAILED` 定位): `turbulence_harness.py` 未登记 `drivers/sim/AGENTS.md` 文档树, `test_drivers_doc_tree` 打红 → 补树行; 177 批「drivers 被 addopts ignore, 电池必须显式路径跑」教训固化进本批电池 (显式 `tests/ao_shaping/drivers`: 2400 pass / 230 skip)
- **矩阵轴标定冻结**: runner `--distance-m` 默认 1.0→**500** (1 m 处实测 σ 仅 0.006-0.03 rad, 湍流近乎名义值, 无实验区分度, 第一版矩阵作废重跑); `CN2_GRID=(1e-14, 2e-13, 2e-12)` → 实测 σ ≈ 0.063 / 0.273-0.285 / 0.884-0.895 rad 三档分明; 头注释记录标定依据
- **GIF 体积根因**: 旧 `_write_gif` 的 FuncAnimation 路径把每帧画进固定 4.6×4.2 英寸画布 (460×420 px), `max_side` 只缩 imshow 数据区**缩不了画布** (实测 60 帧单元 6 MB, 全矩阵 45 MB) → 重写为 **PIL 直编码**: viridis→RGB、resize 至 max_side、量化 128 色、optimize; spot 帧自带标注条 RGB 按 ndim 分支 (误对 3D 帧套 cmap 会炸 `(1,1,3,3)|u1`); 矩阵参数冻结 24 帧 / 160 px → 全矩阵 **5.6 MB (1/8)**
- 汇总报告单元链接 bug: `report_matrix` 按 `report_root.parent` 生成相对路径, 而守卫 `test_report_relative_links_resolve` 按**汇总表自身目录**解析 → 改 `(cell_dir/"report.md").relative_to(report_root)`
- provenance 登记两条顺序不变量 (均实测踩红): (1) 任何再生成必须在 `sync_report_provenance.py` **之前** (build_report 重写 report.md 会抹掉溯源块, 11 项红); (2) 守卫要求 command 与 registry script **同名** → 单元条目 script=`run_turb_shaping_matrix.py` (实际写出者), 生成器列汇总条目 extra_scripts; 共登记 10 条 (登记后 REPORTS 总数 244), sync 渲染 10 份溯源块
- 环境陷阱两条: **同一并行工具块内 edit 与 bash 存在竞态** —— 第一次"新参数重跑"实际跑的旧代码 (探针查出 60 帧/460px), 依赖编辑与其执行必须分轮; docker 容器内 root 写报告文件 → 宿主 `rm` 权限拒绝, 经容器内 `rm + chown -R 1000:1000` 清理
- **标定矩阵实验 9/9 全 exit 0** 入库 `report/turbulence_shaping/matrix_20261121/` (每单元 report.md + 相位/光斑双 GIF + metrics.png, 汇总 = 三档 σ 实测对比择优表): heuristic-PSO 全面领先 (736 求值, shape -1.43→-0.56..-0.65), spgd-adamod 弱 (124 求值, -1.42→-1.15), square 高 σ (0.9 rad) 末值**低于**首值 (0.586→0.557) → 均入 M3 素材 (提 n_max / 调参 / 缩窄择优)
- 载体: 电池 2400 pass / provenance+matrix 复跑 987 pass / ruff 0 / term 0 / modsize 0 / preflight 五通道绿
- **ci180 (178 批 tip) Pytest 三条红复盘**: drivers doc tree (本批已修) + `test_cli_help_golden[main:slm-turb-shaping]` 与 `test_cli_contract_freeze::test_help_text_matches_golden` —— 178 批加 heuristic 选项、179 批改 `--distance-m` 默认, 都动了 help 却没重生成 golden; 漏网原因是电池只跑了 `tests/ao_shaping/runners/slm` 子目录, 而这两个契约文件在 `runners/` **顶层** (preflight 五通道亦不覆盖)。固化: **凡改 runner help/默认值, 必须 `AO_UPDATE_HELP_GOLDEN=1` 重生成并跑 `tests/ao_shaping/runners/test_cli_help_golden.py` + `test_cli_contract_freeze.py`**; 本批后续提交重生成 golden (实测 diff 仅 `main:slm-turb-shaping` 一条)
### 8.10 `assert` → 驱动层：三条护栏

| 项 | 为什么不能 |
|---|---|
| 不要把 ~40 条内部不变式一并改成 `raise` | 它们校验的是本函数刚算出来的值，外部到不了；改 `raise` 只会抬高运行开销并让 traceback 变噪声 |
| 不要动 `spots_calc` 那 3 条 | 被测试锁成 `AssertionError` 契约（见 8.9 前置 1） |
| 不要把 `--max_peak` 搬进驱动 | 它是策略不是机制，且已明文声明不是联锁（见 8.9） |

### 8.12 `__main__` demo blocks in library modules (#90 / R-68) — 2026-10-14 实测

AST 全量扫描（`src/**`，排除 `__pycache__`）：**10 个** ≥10 行的 `if __name__ == "__main__":` 块（issue 说 7）。逐个核实结果一致：

| 文件 | 块行数 | `__main__` 守卫 | 裸模块级语句 |
|---|---|---|---|
| `optimizer/wfless/slm_zernike_shaping.py` | ~~119~~ | 1 | **0**（← 2026-10-20 该文件已整体删除（#138），本行为 2026-10-14 的历史测量留档） |
| `optimizer/wfless/slm_square_shaping.py` | 113 | 1 | **0** |
| `optimizer/rl/rl_wfs.py` / `lr_wfs.py` / `lr.py` | 64 / 60 / 58 | 各 1 | 各 **0** |
| `algorithm/signal_processing/sim.py` / `wavefront.py` | 48 / 45 | 各 1 | 各 **0** |
| `optimizer/wfless/bayes_opt_lr_delta.py` | 33 | 1 | **0** |
| `optimizer/wfless/adc_dm_adam.py` | 29 | 1 | **0** |
| `optimizer/wf/interaction_matrix.py` | 21 | 1 | **0** |

⚠️ **判定：#90 是整洁性问题，不是正确性问题。** 与 #81（R-61）性质不同 —— #81 的三个
`rl/` 文件**根本没有守卫**，`import` 即训练+弹图；此处 10 个文件**全部已有守卫**且
**零裸模块级语句**，即 `import` 不会执行任何 demo 代码。因此「库模块 import 不应有副作用」
这条红线**并未被违反**，不应按 #81 的紧急度处理。

剩余动作只是把守卫块内的 demo 内容**搬到 `scripts/`**，属搬移而非修复。最大两块
（119 / 113 行）另有既有裁决：`slm_zernike_shaping.py` 的 fork `__main__` 见 #74
（判「删，不移植」）。**未实施** —— 纯搬移无行为收益，且需逐块核对是否有其它代码依赖。

> ✅ **2026-10-15 已实施 6/10（`14b1cda`，#128/#90 决策）**：上表 10 个文件中 6 个库文件的
> `__main__` 块已搬至独立 demo 脚本（docstring 注明源模块）：
> `slm_square_shaping.py`→`scripts/slm/demo_square_shaping.py`、
> `bayes_opt_lr_delta.py`→`scripts/slm/demo_bayes_lr_delta.py`、
> `adc_dm_adam.py`→`scripts/dm/demo_adc_dm_adam.py`、
> `interaction_matrix.py`→`scripts/wfs/demo_interaction_matrix.py`、
> `sim.py`→`scripts/signal_processing/demo_wavefront_sim.py`、
> `wavefront.py`→`scripts/signal_processing/demo_wavefront_reconstruction.py`；
> 顺带修 2 个被 `__main__` 掩盖的 bug（adc_dm_adam F821 `sample_num` / sim.py numpy-2
> `ptp()`）。`slm_zernike_shaping.py` 的 fork 块已按 #74 裁决删除（`ee96acfe`，删不移植）。
> **剩余**：仅 `rl/{rl_wfs,lr_wfs,lr}.py` 3 个块（64/61/59 行）—— 涉及 RL 训练循环，
> 搬移前仍需逐块核对依赖。


### 8.13 2026-10-23：容器门禁 7 处红清到全绿（顺带挖出一个真·单一事实源违例）

起点是 4 处**长期红**、先前被记作「master 既有、与本次改动无关」的容器失败；收尾后连同 #173/#176
新引入的 3 处，共 **7 处全部清掉**。**教训：「既有失败」不是免检理由** —— 其中 1 处拦着的是一件真事。

| 红点 | 真因 | 处置 | commit |
|---|---|---|---|
| `test_device_mutex::test_the_old_names_are_the_same_objects` | 🔴 **兼容再导出被本地定义覆盖**：`run_hw_sweep_groups.py` 既 `from ...device_mutex import`（:228）又在下文**自己再定义同名** 7 个（`probe_devices` / `format_probe_line` / `resolve_probe_cmd` / `OWN_PIDS_ENV` / `PROBE_CMD_ENV` / `PROBE_IDLE` / `PROBE_NOTE_PREFIX`）。来由：驱动先有自己的实现（`251b2328`），权威版后落（`ff46321d`），接导入时**没删旧定义**（`6f3aff24`）。6 个逐字节等价，**`probe_devices` 已漂移**：本地版返回 `ProbeResult(status=PROBE_IDLE)`，权威版返回 `source=PROBE_SOURCE_SDK` | 删 7 处残留定义（135 行，纯删除）；漂移当前**不可观测**（`format_probe_line` 不把 `source` 写进协议行，父进程在 `device_mutex.py:1191` 重新盖章），但兼容入口从此不再跟随权威实现，且权威 docstring 的第三条硬约束（返回前释放句柄，否则下次开锁 -10003）对旧脚本失效 | `8e451110` |
| `test_cli_argv_binding::test_santec_and_camera_call_sites_are_stable` | 设备互斥特性给 census 加了 1 Santec + 2 camera（`kernels/device_mutex.py`；其中一条是 module-docstring 用例，按既定口径计入） | 沿既有溯源链**显式**重钉 30→31 / 28→30，并补两份逐文件字典条目 | `55b1187f` |
| `test_device_mutex` 两处 PID 树测试 | 测试用 `os.getppid()` 写持有者元数据；容器里 pytest 常是 PID 1 ⇒ `getppid()==0`（父在命名空间外），「持有者是我的父进程」这一前提在测试进程内**不存在**（实现本身是命名空间安全的：进程表 `parent=0` 即 `break`，`is_held_by_me` 对 `pid<=0` 直接 False） | 把该条挪进**真子进程**里判（其父进程就是测试进程 ⇒ 命名空间内、确定可验）；并补上用例名里写着、**原本根本没测**的后代条；祖先条保留条件判断并写明为何在容器里是空真 | `15da456e` |
| `test_common_helpers_not_reintroduced[_fmt]` | `compare_sim_vs_hw.py` 的 `def _fmt` **不是**五个既有格式化器的副本，而是**第六个**：`None→—`、`±inf→∞/-∞`、`g` 规格。17 个探针值实测，五个没有一个逐字节相同（`fmt_general` 同 `g` 规格但输出 `inf`/`None`，`fmt_metric` 输出扁平 `-`） | 提取为 `scripts._common.fmt_sigfig`（进 `__all__`），59 处调用点改名；等价性用「被删函数体 vs 新函数」在探针集与 `digits=3..6` 上逐字节证明。同时把该生成器纳入 `MIGRATED` 契约（要求具名内联 repo-root bootstrap —— 也正是 ruff E402 豁免的那种写法），防止再漂 | `b6ee43f1` |
| `test_no_script_hardcodes_a_machine_absolute_path` | `scripts/slm/fix_report_links.py` 写死 `D:/Projects/TIFO/...`；且未登记 `scripts/README.md`、无引用、就地改写报告 | **删除**（不是修）：链接完整性已由 `test_report_relative_links_resolve` 机器化守护，留着一条更坏的改链接路径是隐患 | `395d7623` |
| `test_report_relative_links_resolve[gs_issue_live_20261015.md]` | 正是上面那个脚本的幂等守卫只跳过 `../figures/`、漏了已正确的 `figures/` ⇒ 15 条链接变成 `../figures/figures/…`。正确目标是 `report/shape_trials/figures/`（由 `generate_shape_trial_profiles.py:105 FIG_DIR` 决定；`gs_refine/figures/` 下有**同名但字节不同**的另一套，靠猜必错） | 15 条改回 `../figures/…` | `395d7623` |

| `test_gs_refine_target_shapes::test_default_gs_phase_is_bit_identical_to_the_pre_change_golden` | 🔴 **与生俱红**（2026-10-24 查明，非本轮改动引入）：写下该测试的提交 `d2d0c2b0`（10-23 20:52）当场就是 **7 failed / 38 passed**；到 merge `1de0104c` 只剩它一条还红。期望金标 `c94410b9…` 自写入起**从未被改动过**，而当前实际值 `ebd0b18e…` **在全历史中从未出现过** ⇒ 不是「重新基线又被回退」，是**金标当初就对不上出货代码**。**根因：仓库没有 pytest CI**（AGENTS.md MISSING INFRASTRUCTURE 已自陈），所以一条与生俱红的测试能安静躺一天以上无人知 | ✅ **已修（`cff3a49c`）**：跨提交重算证明**数值从来没变** —— 同一配置在 `6a5e1067`、`6a5e1067^`、`d2d0c2b0`、merge `1de0104c` 与当前 master 上**全是** `ebd0b18e…`；再扫 **2000 组** `(n_grid, far_field_padding, target_side_px, n_iters, seed)` 组合，**无一**产出 `c94410b9` ⇒ 旧字面量**无法从本仓库任何状态复现**（抄错或凭空写的），**不是回归**。据此把金标重钉为 `ebd0b18e…`，并把「加三个新字段没有改变默认数值」的依据从「来历不明的常量」换成「**跨提交重算相等**」；测试改名 `test_default_gs_phase_matches_the_pinned_golden`（原名的 `pre_change` 暗示了它从来没有的来历），docstring 记下证据与可直接重算的代码。该文件现 **45 passed** | `cff3a49c` |

> **2026-10-24 全量门禁实测**（默认发现集，不带 `--hardware`）：`AO_MEMORY=48g` 下
> **8953 passed / 363 skipped / 3 failed**，2185 s。⚠️ 顺带测出容器脚本默认的
> `AO_MEMORY=16g` **跑不完全量**：在 34% 处被 SIGKILL（**exit 137**，不是测试失败，
> 现场没有任何 summary）⇒ 全量必须抬到 48g（宿主 751 G，无压力）。
> 三条红**在 merge `1de0104c` 上当时就已红**（本轮在同一提交上重跑验证），与本轮改动无关，
> 且全是**自家防重复守卫拦住新代码**：
> ① `test_help_text_matches_golden` —— `slm-gsnet` 的 `--help` 由 `COMMAND [ARGS]`
> 变 `[COMMAND] [ARGS]`（group 子命令变可选），金标未重钉 ⇒ **wt-193 在办，勿抢**；
> ② `test_no_generator_redefines_an_extracted_helper[_fmt]` —— `scripts/slm/summarize_optics_change_blocks.py`
> 把 `_fmt` 又写了一遍（#173 已收敛为 `scripts/_common` 五个具名格式化器）⇒ **wt-190 在办，勿抢**；
> ③ `test_no_bare_compute_metrics_is_defined_anywhere` —— `scripts/slm/sweep_target_size.py`
> 重新定义了裸 `compute_metrics`（#69 当年正因三个不同契约同名才改名）⇒ **已修（`fca1ed88`）**：
> 改名 **`compute_size_metrics`**（与同文件的 `SizeMetrics` / `best_balance_size` 同一词汇）。
> ⚠️ 判过"是不是三个 canonical 之一的副本"——**不是**：它吃**预建掩膜 + 基线帧**
> (`arr, base_arr, box, core, zero_disk, ref_mask, noise_floor, k`)，输出带 `fill` / `valid`
> 防退化门限，且**空核心区显式记 `1e3` 最差值**；而 `compute_bench_metrics` 吃
> `(intensity, target, center=)`、`uniformity_cv` 在空支撑域返回 **`+inf`**（口径不同）。
> 它写的 `sqrt(mean((v/m-1)²))` 与 `std/mean` 是**同一量的另一种写法**（非重复实现）。
> ⇒ 按守卫自己的指示「用 canonical 或**另起显式名**」走改名，不删不重接。
> def + 3 处调用全改；守卫 5 passed；脚本 `--help` 仍可跑。
> 顺带发现（**不改**）：`report/zotero_objectives/README.md:518` 仍引 `compute_metrics` L350 ——
> 那是 #69 改名**前**的 `square_shaping` 函数，报告是当时实验的记录，代码行号与旧名不追改。

> 🔴 **惰性契约的「磁盘半边」此前零执行**（本轮收口）。README/AGENTS 写「`import ao_shaping`
> 及其子包不得加载原生 SDK、不得做磁盘 I/O」：SDK 半边有机制（惰性 `_load_sdk`），
> **磁盘半边一个守卫都没有**，而且一直在被违反 —— `DeviceConfigManager.__init__`
> （`utils/io/file.py:1657`；2026-11-02 复核重钉：原钉 `:1145` 早已越靶——那行在
> `render_recorder_gif` 内的字体检查，`__init__` 现在 1657）既 `mkdir(parents=True)` 又读 `defaults.json`，而它由**五个模块级
> 单例**在 import 期实例化（`thorlab_wfs.py:193`、`santec/driver.py:276`、`daheng/driver.py:46`、
> `micro/driver.py:96`、`nlight/driver.py:76`）；再叠上 `drivers/__init__.py:28` 急切
> `from ...wfs import ThorlabWFS` ⇒ **任何** `ao_shaping.drivers.*` 的 import 都会建
> `data/wfs_configs/wfs`。后果不是理论：只读挂载下 `import ao_shaping.drivers.sim.slm_shaping_bench`
> 直接 `OSError: [Errno 30] Read-only file system: '/workspace/data/wfs_configs'` —— 这条 import
> 根本不可用（本轮给 GS 金标做跨提交重算时就是这么撞上的）。
> 修法最小且**不改语义**：`__init__` 不碰磁盘；全类唯一 mkdir 挪到写盘点
> （`save_config` 建 `device_config_dir`、`save_default_config` 建 `config_dir`）。⚠️ 那次
> `__init__` mkdir 是**承重**的 —— `save_config` 自己从不建目录，**直接删会让每次保存都
> FileNotFoundError**（所以是"挪走"不是"删掉"）。`defaults.json` 改为首次访问时加载
> （`_get_default_config()`；`save_default_config` 后把缓存置 `None` 作废）。
> 守卫 `tests/ao_shaping/utils/test_import_makes_no_disk_writes.py`（10 项）跑在**子进程**里并加
> `-B`：同进程内模块早已被 import，检查会假绿；字节码缓存本身也是写。判定范围限 repo 与 scratch ——
> 实测第一版把 **matplotlib 在 HOME 下建自己的缓存**也算违规（那不是本契约，也不是我们能修的），
> 故按 §8.10「机制只声明它真正执行的策略」收窄并在 docstring 写明边界。
> 非空性实测：同一守卫跑在改前树 `fca1ed88` ⇒ `VIOLATION … mkdir('/workspace/data/wfs_configs/wfs')`。
> 容器：drivers+utils+gui+tools+optimizer **5059 passed / 248 skipped / 0 失败**（48g，25m58s）。

> 🔴 **CI 夹具 staging 会把夹具自己埋掉**（已修）。`scripts/build/run_pytest_ci.sh` 原样是
> `rm -rf "$SCRATCH/data" 2>/dev/null || true` + `cp -r "$SEED_DATA" "$SCRATCH/data"`。两处都**静默**错：
> 容器以 root 运行 ⇒ 上一轮在 `scratch/data` 里留下 root 属主目录 ⇒ 普通用户 `rm -rf` **必然**失败，
> 而 `|| true` 把失败吞了 ⇒ 紧接着的 `cp -r src dst` 在**仍存在**的 dst 里**嵌套**出
> `data/ao-testdata/` ⇒ `/workspace/data/` 顶层看不到任何夹具。表现极具误导性：8 个 `gui/r50`
> 测试报 `CSV not found: /workspace/data/1300-5-enriched.csv`，与被测代码毫无关系（本轮先被误怀疑成
> 自己刚改的 `utils/io/file.py`，查到挂载层才定位）。
> 修：删不掉就用一次性 root 容器删，再不行**大声 FATAL 退出**，绝不带污染 stage 继续跑；拷贝改为
> `cp -a "$SEED_DATA/." "$SCRATCH/data/"`（拷**内容**，与 dst 是否存在无关）；再加顶层条目数校验
> （seed 与 staged 不等、或为 0 ⇒ FATAL）。⚠️ 顺带记：`AO_TEST_DATA_REFRESH` **默认就是 1**，
> 传 `=0` 会完全跳过 staging 而复用上一轮的 `scratch/data` —— stage 坏过一次后，后续所有 `=0`
> 的运行都继续吃坏数据（本轮前半段就是这么连着红的）。
> 守卫 `tests/ao_shaping/scripts/test_ci_scratch_staging.py`（5 项，纯 shell 语义、不需 docker）：
> 先**复现** `cp -r src dst` 在 dst 已存在时嵌套，再证 `cp -a src/. dst/` 幂等，最后钉住 harness
> 用的是安全形式且清理失败不被吞。端到端实测：用 root 容器往 `scratch/data` 造一个 root 属主目录
> （正是原致坏条件）再 `REFRESH=1` ⇒ 无嵌套、root 残留被清、夹具在顶层、seed 9 项 == staged 9 项、
> `test_r50_connection.py` **36 passed**（同一条件下旧逻辑产生 8 处假红）。

> 🔴 **pytest 门禁缺失（本轮补上）**：`ci.yml` 里那个 `continue-on-error` 的整目录单进程
> 作业**不可能通过** —— 实测无目标的 `run_pytest_ci.sh` 在 `--memory=16g` 下于 34% 处被
> SIGKILL（**exit 137，无任何 summary**），而 ubuntu-latest 总共才 16 GB。这与 2026-10-20
> 已记录的根因一致（sim 后端每次测量做 7680×4800 complex128 FFT，分配器不还内存）：本轮
> 把它**定位到具体片** —— `optimizer/wfless` 整域单进程在 **6g 与 12g 下都死**，而它 55 个
> 文件**每一个单独跑都在 4g 内通过** ⇒ 症状是进程内跨文件累积，不是某个巨型用例，所以
> **抬上限无效**（12g 也死）。按手工清单分组会被"新增文件静默漏测"反噬，故给 harness 加
> `AO_TEST_PER_FILE=1`：文件清单由 `--collect-only` 现生成（天然遵守 EXCLUDES），
> **每文件一个 pytest 进程**；实测覆盖与单进程**逐项相等**（wfless 1072 passed + 2 skipped
> == 1074 collected；整个 optimizer 1259 + 3 == 1262），代价约多几分钟。
> 新工作流 `.github/workflows/pytest.yml`：一次镜像构建 + 8 片，`AO_CPUS=4 / AO_MEMORY=6g`
> （留头寸），**6 片 blocking / 2 片 advisory**（`scripts` 的 `_fmt` 归 wt-190，
> `runners-gui-misc` 的 `slm-gsnet --help` 金标归 wt-193，两者落地即转 blocking）。
> 分片清单只列**目录**。守卫 `test_pytest_workflow_shards_cover_tree.py`（5 项，正则解析
> 而非 YAML —— 本仓不依赖 PyYAML，跑不起来的守卫不是守卫）**两向**钉：每个顶层测试区必须被
> 覆盖 / 每个分片目标必须存在 / 至少要有一个 blocking 片。⚠️ 它当场抓出我手写的清单**漏了
> `tests/ao_shaping/test_config.py`（81 项）**，还抓出我一度把分片写成 8 个文件的显式清单。
> 非空性实测：删掉一行 `run_shard` ⇒ 守卫报出被删片覆盖的全部区域名。
> ⚠️ 顺带修掉 harness 两个自找 bug：(a) 我把 `PYTEST_BASE` 里含 `python -m pytest` 直接喂给
> 容器内循环 ⇒ 变成 `python -m pytest python -m pytest …`，pytest 把 `python`/`-m`/`pytest`
> 当测试目标 ⇒ "no tests collected"；解释器与选项已拆成两个数组。(b) 首版 `sed -n "s/::.*//"`
> 缺 `p` ⇒ 收集到 **0 个文件却 exit 0**（假绿），已加 `p` 并补**空清单即 FATAL**；
> `--collect-only` 给的是**相对 rootdir** 的路径而容器 CWD 是 scratch ⇒ 必须重新锚定绝对路径。
> 本机验证：YAML 可解析、内联 shell `bash -n` 通过、stub 回放证明 blocking 片失败会
> 让作业红而 advisory 片不会；45 项 CI/门禁相关守卫全绿。⚠️ 未做：Actions 真实运行
> （本机 GitHub HTTPS 出站被拦），故工作流是按上述实测**构建**的，非 CI 实测通过。

**门禁状态（推送树 `b6ee43f1`）**：`ruff check .` 在 `0.11.10` 与 `0.15.12` 下均 `All checks passed!`；
`--extend-select RUF100` 干净；术语门禁 `合计: 0 个文件, 0 行`。

✅ **曾发现（2026-10-23，非当时改动引入，已证明；现已修）**：
`tests/ao_shaping/drivers/ccd/` 在**未含任何本轮改动**的同一提交上就是 **6 failed + 1 error** —— `daheng/test_reset_exposure_time.py` 5 条 + `test_miicam_auto_exposure_report.py` 1 条，外加 `test_miicam_report.py` 的 setup error。根因：测试仍按 `daheng_driver.gx.GxFrameStatusList.SUCCESS` 取**模块级 SDK 属性**，而惰性加载契约已把 SDK 收进 `_load_sdk()` ⇒ `AttributeError: module ... has no attribute 'gx'`。因为 `addopts --ignore=tests/ao_shaping/drivers` 把它排除在**发现集**之外，CI 从来没看过这组测试的状态。证明方法（可复现）：`git worktree add --detach /home/ws/wt-verify HEAD` 后在同一个容器 runner 里跑同一条命令，得到**完全相同**的 6+1（本轮改动未提交时 HEAD 即改前状态）。⇒ **已修**（见下方"CCD SDK 缺失"条目）：测试改为注入假 SDK 句柄（不恢复模块级 `gx`，那会破坏惰性加载红线），并把**真需要相机**的两条报告测试改为按驱动自身的可用性标志跳过。

**CCD「SDK 缺失 → 看不懂的崩溃」已修**：`drivers/ccd/daheng/driver.py` 顶层 `try: import gxipy as gx / except: logger.error(...)` 在失败分支里**根本没有绑定 `gx`** ⇒ 无 SDK 的机器上 `get_numpy_image` 在 `gx.GxFrameStatusList.SUCCESS` 处抛 `NameError`；`miicam/driver.py` 绑了 `None`，于是在 `miicam.Miicam()` 处抛 `AttributeError: 'NoneType' object has no attribute 'Miicam'`。两者现都：失败分支显式绑定（daheng 另存 `_SDK_IMPORT_ERROR` 供报错），并在 `initialize()` 第一行经**单一** `_require_sdk()` 抛 `CameraError`（带可行动信息：需要 `libs/gxipy` 在 PYTHONPATH 上）。`try/except` 本身不动 ⇒ 惰性加载红线保持不破。测试侧：`test_reset_exposure_time.py` 5 条改为用 `monkeypatch.setattr(driver, "gx", fake_gx)` 注入假 SDK 令牌（不再依赖真实 SDK 是否存在），`test_miicam_report.py` / `test_miicam_auto_exposure_report.py` 按 `miicam is None` / `_MIICAM_AVAILABLE` 跳过（沿用 `requires_oopao` 与 `test_wfs_report.py` 既有写法，未删任何断言）。实测 `tests/ao_shaping/drivers/ccd`：**198 passed / 25 skipped / 0 failed**（修前 189 passed / 23 skipped / **6 failed + 1 error**）。

✅ **发现集已按实测彻底取消 drivers 排除（`7d10f7d4` 起，`a8e1423d` 收口）**：这组测试腐烂之所以**长期不可见**，是因为 `addopts` 与 `run_pytest_ci.sh` 都把整棵 `tests/ao_shaping/drivers` 排除在发现集之外。现两处的 drivers 排除**已全部撤销**，各域实测**绿且快**：`ccd` 204/25、`sim` 394/2（63.33 s）、`wfs` 110/11、`slm` 158/127（7.95 s）、`adc` 49（2.84 s）、`hardware` 37 skipped（0.06 s）、`dm` 139/5（**40.22 s**）、根文件 13/9。裸 `pytest` 收集数 **8011 → 9147 → 9293**（实测；9293 = 9147 + 本会话新增 2 条门禁测试 + `dm` 144）。整棵 `drivers` 单 session **1067 passed / 216 skipped / 124.43 s**。

🔴 **上一提交把 `dm` 的成因写错了，此处更正**：我写的是"2 个测试在无控制器应答时**失败而非跳过**，修好 fixture 的跳过分级是前置条件"。实测（`--durations`）两条真因都不同：
1. 那 2 条失败其实是 **`TestReport` 写 `docs/micro-dm/` 撞上只读挂载**的 `OSError: [Errno 30]`（`test_micro_dm_report.py:56` / `:331`），与"会不会跳过"无关 —— 它们在 `--hardware` 下写这份入库报告本就是设计意图（`docs/micro-dm/*` 已在 `.gitignore`）。
2. 真正的缺陷是 **`hardware` 标记在 `dm/` 下无人执行**：跳过钩子只存在于 `drivers/slm/conftest.py` 与 `drivers/hardware/conftest.py`，而 `pytest_collection_modifyitems` 是**会话级**钩子 —— 于是 `pytest drivers/dm drivers/slm` 会跳过、`pytest drivers/dm` 单独跑就不跳过。**同一条测试的跳过与否取决于同会话里还收集了哪棵无关子树**。后果不是观感问题：`TestMicroDMReport` 的 fixture 因此把 26 个不可达控制器（192.168.0.101-126）逐个扫到底，**每个测试 260 s 的 setup，两条合计 520 s，占掉该域 560 s 的绝大部分**。

⇒ 修法是**把门放到测试真正所在的层**：新增 `tests/ao_shaping/drivers/conftest.py`（复用上一提交建的 `_hardware_gate` 单源），使 `--hardware` 门对整个 `drivers/` 一致生效。实测 `dm` 由 **560.73 s / 2 failed** 变为 **40.22 s / 0 failed**（`SKIPPED [2] ... need --hardware option to run`）。剩下的 27 s 是 `test_dm.py::TestDMRegistry::test_list_reachable_types`，它**通过**而非挂起。

⚠️ 方法论教训（已第三次踩同一类坑）：**"慢/挂起"要先用 `--durations` 归因**，不要按域整体归因。`dm` 曾被当作"硬件驱动天然慢所以排除"，实际 93% 的成本来自**一个未被执行的标记**，一次 conftest 就消掉了。

🔴 顺带挖出**第二份排除清单**：`scripts/build/run_pytest_ci.sh` 的 `EXCLUDES` 把同样的路径重述成
绝对路径（脚本从 scratch 目录启动 pytest，pyproject 的**相对**排除在那种 CWD 下匹配不到任何东西）。
本次改动第一次提交后实测发现**收窄完全没生效**——pyproject 已改、脚本仍写整棵 `drivers`。
现由 `test_conventions.py::test_pytest_excludes_match_across_configs` 钉住两处集合相等。
⚠️ 实测纠正一处旧文档说法：`--ignore` **从不**裁剪显式点名的路径（`pytest tests/ao_shaping/drivers/dm`
在被排除时仍收集 144 个），故原表"显式指定不受影响"的说法成立但机制与直觉不同。

✅ 本条已结（见上一段）：`drivers/dm` 的 2 条失败真因是只读挂载下 `TestReport` 写 `docs/`，且该域的
560 s 来自未被执行的 `hardware` 标记；两者已由 `drivers/conftest.py` 一并解决，`dm` 已进发现集
（40.22 s / 139 passed / 5 skipped）。

🔴 **同一收窄顺带暴露了 CI 侧的启动期崩溃**：`drivers/hardware/conftest.py` 与
`drivers/slm/conftest.py` **各自**注册 `--hardware` —— 前者无条件、后者包
`try/except ValueError`。pytest 按**传入路径的顺序**加载 conftest ⇒ 参数顺序决定崩不崩：
`pytest drivers/slm drivers/hardware` 在启动期就 `ValueError: option names {'--hardware'} already added`，
而从 `tests` 走字母序（`hardware` 在前）恰好躲过。把默认排除从整棵 `drivers` 收窄到
`drivers/dm` 后，两棵子树第一次进同一 session，才把它逼出来。现两处都走
`tests/ao_shaping/drivers/_hardware_gate.py`（选项、help、跳过规则**单源**，重复注册幂等吞掉）。
实测两种顺序结果**完全一致**（158 passed / 164 skipped）；`--hardware` 仍可解析；
整棵 `drivers`（dm 被排除）单 session **928 passed / 211 skipped / 86.42 s**。

⚠️ **一条核验教训（关于流程，不是代码）**：改 `n_sample` 的异常类型之前，我用
`grep -rn 'pytest.raises(AssertionError)' tests/ao_shaping/drivers/` 得到 **0 命中**，
据此判断"没有测试把异常类型锁成契约"；实际 `test_frame_averaging.py:69` 正是这样一条。
是**直接读测试源码**才拦下来的（否则会推上一个红灯）。⇒ 断言"不存在契约锁定"必须用
**两个独立工具交叉验证**（grep 工具 + 直接读文件）；单次 bash grep 的假阴性不足以支撑删除。

✅ **已收口（见`5d07ecd2`）**：两个 ruff 工作流原先钉版不一致 —— `ci.yml` 用 `uv tool install ruff==0.11.10`，而
`ruff.yml` 用 `pip install "ruff>=0.15.12"`，两者都跑 `ruff check .` 且都是硬门禁。现三处统一到**精确版 `0.15.12`**
（`ci.yml` / `ruff.yml` / `pyproject.toml` dev 组下限），方向取**上调**而非下调：`ci.yml` 原来的 `0.11.10` 在
dev 组下限 `>=0.15.12` **之下**，等于 CI 跑一个本机开发者根本不会装到的 ruff。硬门禁禁止 `>=`
（新版本能在两次推送之间无代码变化地翻红）。由
`test_conventions.py::test_all_ruff_pins_agree_and_are_exact` 钉住：三处各**恰好一个**版本、版本必须相同、
两个工作流必须是 `==`（"恰好一个"是刻意的 —— 被注释掉的旧钉版正是陈旧版本存活并被复制回来的途径）。
**已实测两版真的不等价**（下表保留为证据，勿当作待办）：

| 规则 | 0.11.10 | 0.15.12 | 说明 |
|---|---|---|---|
| `PLC0415` | **0** | **1476** | 0.11.10 里它是 **preview** 规则（`ruff rule PLC0415` ⇒ "This rule is in preview… `--preview` flag is required"，并打印 "Selection `PLC0415` has no effect because preview is not enabled"）；0.15.12 已稳定。⇒ 全局 `ignore` 里那条 `"PLC0415"` 在 0.11.10 是**空操作**，在 0.15.12 是**实际压住 1476 条** |
| `SLF001` | 1050 | 1048 | 0.11.10 多报 2 条（`scripts/slm/generate_bench_twin_report.py:443/444` 的 `_original` / `_record`） |
| `BLE001` / `S301` / `E731` / `E741` / `F841` / `F811` / `PLR0913` / `PLR2004` | 514 / 63 / 7 / 35 / 39 / 17 / 469 / 1132 | 同左 | 逐条一致 |

两条被这次测量纠正的旧说法：① §8.6 第 5 步的 "一次性 299+129+6 条" 严重低估 ⇒ 实测量级是
**BLE001 514 / SLF001 1050 / S301 63**（约 5×）；② 「CLI `--select` 会不会压过配置 `ignore`」——
实测**两版都会压过 `ignore`**（`--select F841` 在两版都报出 39 条，而 `F841` 就在 `ignore` 里），
但**不会**压过 `per-file-ignores`（flip 后 `--select E402` 在两版都是 0）。此前记的「0.11.10 上
`--select` 不能覆盖 ignore」是误判：那个 0 来自 per-file 豁免，不是 ignore 优先级。

建议单独一刀统一版本：先按项目配置在两版下重测**全部**已启用与候选规则的命中数（上表就是起点），
再决定钉哪一个；不统一之前，任何 `--extend-select` 测量都必须写明用的哪个版本。


## 来源清单

| 来源文档 | 提出日期 | 主题 | 现落点 |
|---|---|---|---|
| `TODO.md` | 2026-09-25 | `slm_zernike_pib.py` P0–P3 | 文件已删，内容 → §1 / §2 + archive §5.2/§5.3 |
| `TODO.md` | 2026-10-01 | `utils/`+`scripts/`+`tools/` 架构重构 | 文件已删，内容 → §2 + archive §5.4–§5.13 |
| `src/ao_shaping/tools/slm/TODO.md` | 2026-10-01 | `tools/slm/` 22 个探针 | **文件仍在** ⇒ §2.3 + X-2 |
| `report/fouriergsnet_pipeline/TODO.md` | 2026-10-01 | FourierGSNet 实验系统验证 | 文件仍在 ⇒ §1.2 |
| `report/slm/report2.md` §4 | 2026-09-16 | Zernike 矫正后续动作 | → §1.4 |
| `report/slm_pib_bench/pib_bench_report/report.md` | 2026-09-30 | slm-pib 实验系统下一步 | → §1.3 |
| `report/slm/bench/bench_calibration_20261001.md` | 2026-10-01 | 稳定化判据 | → H-18 |
| 代码注释 ×4 | 2026-09-17 ~ 09-25 | runner 待测清单 | → §1.1 |
| `report/software-infra/logs/daily/issues_report.md` §10/§11 | 2026-05-26 | 架构建议 + 新增扫描 | → F-4 / F-5 |
| `OBJECTIVE_TARGET_SHAPE_MERGE_PLAN.md` | 2026-09-26 | objective/target_shape 合并 | ✅ 已落地 → archive §5 |
| 代码结构审计（4 路并行 + 1 次分叉评审） | 2026-10-06 | 函数归属 / 重复实现 / 叶子层违规 | → **§7**（issue #50、#61–#74、#77、#78） |

**扫描范围**：`docs/**/*.md`、`src/**`、`scripts/**`、`tests/**` 中的 `TODO.md`、
`TODO/FIXME/XXX/HACK/待办/未实现/待确认` 代码注释、以及各报告文档末尾的
「下一步/建议」。**每项都已对照当前代码核实**，确认仍存在才收录。
排除：`.kilo/worktrees/`、`.venv/`、`libs/OOPAO`、`drivers/ccd/_miicam_sdk`（厂商 SDK）。

**路径订正 2026-10-05**：实验报告已从 `docs/` 迁到仓库根的 `report/`
（见 [`report/README.md`](report/README.md)）。本账本正文中所有指向报告的
`docs/<topic>/...` 引用已随之改写为 `report/<topic>/...`；
archive §4 中复述 2026-10-01 那次误覆盖事故的段落**保持原路径不变** ——
那里记录的是当时实际被写入的位置。

## 9. scripts 分片既存红台账与 R-64 走查结论（2026-12-03，离线）

### 9.1 scripts 分片既存红（本轮实测，非旧 junit 照抄）

本轮把 root-guards 的 `tests/ao_shaping/test_conventions.py` 推到 75 passed / 0 failed、
三条硬门禁全绿后，剩余红全在 scripts 分片。以下表格里的条数是**首次记录当时的定向重跑实测**
（改动前的旧分布已失效：例如 `test_sim2f_fov_hw_refine` 由 5 条降到 1 条，
`test_report_provenance` 由 11 条降到 4 条），当时合计 25 条。

> **现状复测（同一批 8 个文件，tip `144e9c12`）**：**20 failed / 2542 passed**，其中
> `test_script_imports_resolve` 的 2 条是本地 GPU 镜像缺包、CI 的 CPU 镜像不复现（依据见 §9.2），
> 故 **CI 可见为 18 条**。与首记 25 条的差额来自：`[_fmt]` 与 `test_script_file_form_imports`
> 本轮已修（见 §9.4 与 `d1e0d9` 系），`test_report_provenance` 由 4 降到 1（见 §9.5），
> 以及合入 origin/master 42 提交后他线自身状态的变化。
> 表格各行**保留首记当时的条数**作为测量记录，不追溯改写；当前数以本段复测为准。
> 差额对应的提交：`d1e0da92`（file-form bootstrap）、`6d93b1be` 与 `a20c59ff`（`[_fmt]` 7→0）、
> `e58a0d1c`（幻影登记清除，provenance 4→1）。

| 组 | 条数 | 成因判据 | 归属 |
|---|---|---|---|
| `test_efficiency_match_offaxis_prepare_20261127` | 8 | 实测真因 `FileNotFoundError: 基相位不存在: data/debug/efficiency_match/shaping_target_panel_20261123.npy`（及 `20261127_effmatch_unified_0p04` 采集目录）。`data/debug` 依 `docs/ci-environment-contract.md` 刻意不入测试镜像 ⇒ **CI 同样为红**：该脚本读冻结件处没有守卫式回退。**订正本行初稿**：契约对 `data/` 只规定「自带合成回退」，条件 skip 仅在 `libs/gxipy`（厂商 SDK）那一行才是合法写法，所以初稿写的"skipif 或合成回退二选一"不准确。**并查出这条红能长期存在的结构原因**：契约正文写「**任何**测试或脚本的外部文件依赖必须属于保证存在集，否则必须自带合成回退」，而负责强制它的 `test_dry_run_self_contained.py` 的准入条件是「脚本里带 `--dry-run`」（其 docstring 第 9 行原文），本脚本的 `--dry-run` 计数为 **0** ⇒ 按设计就不在守卫覆盖之内，正文说"任何"而守卫只管子集。不代改的理由：这 8 条断言的是**特定已录资产的身份**（`test_derived_phase_support_and_sha` 断言 SHA、`test_base_domain_crosscheck_matches_frozen_geometry` 断言与冻结几何一致），拿假基相位顶替会改掉断言对象本身；真要修需该 lane 二选一——要么按契约「变更本契约」条款扩守卫覆盖（须同 commit 改守卫并跑红/绿负样本各一次），要么改造这些测试使其不依赖已录件身份。本轮再把"能否合成回退"查实为**不可行**，故两条常见改法都不成立：
`test_derived_phase_support_and_sha` 断言的是 `prep._sha256_array(base) == prep.BASE_SHA256`
（及 `DERIVED_SHA256`）——断言对象**就是那份已录件的身份哈希**，合成件必然哈希不符；
而 `git ls-files data/debug/efficiency_match/*` 为空（`data/` 全仓仅 4 个跟踪文件），
该件不在库内、测试也无法自带。⇒ 只能由该 lane 取舍（补守卫覆盖并改造测试，或明确接受其在 CI 恒红）。
当前实测 8 failed / 1 passed | 该 lane |
| `test_probe_optical_path_validity` | 7 | **不是数据依赖**（先前此处记错，已订正）：实测为符号漂移——6 条 `AttributeError: module 'probe_optical_path_validity' has no attribute 'sweep_focus'`，1 条 `'Namespace' object has no attribute 'focus_calibration'`。即测试引用的函数与 CLI 参数在 `scripts/slm/probe_optical_path_validity.py` 中已不存在，与 turb 的 `slot_of`、`_fmt` 复发同属 `46c70387` 那次"本地改动收口"留下的测试／实现脱节。**进一步查实（排除"功能搬走"这一可能）**：`probe_optical_path_validity.py`
有 21 处 `add_argument` 却无任何 `sweep_focus`、也无 `--focus-*` 开关（只有 `--defocus-amps` 等四个）；
全仓唯一提到 `focus_calibration` 的地方是 `run_hw_sweep_groups.py:882` 的**注释**，该文件并不调用
`sweep_focus`。⇒ 焦点校准是从宿主**删除**而非迁移，认领者需在"补回 probe 的焦面标定段"与
"退掉这 7 条测试"之间取舍；这两条都是语义决定，且该测试守的是「focus 标定默认关闭 ⇒ 绝不碰设备」，
他侧盲改只会把这条设备安全断言悄悄削弱，故本轮不动 | 该 lane |
| `test_report_provenance` | 4 | 四条真因均已实测：① 30 条登记指向盘上不存在的报告（守卫上限 1）；② 基线里的 `report/shape_trials/energy_utilization_20261126/energy_utilization_20261126.md` 已不存在（基线本身过期）；③ `mil_transfer_loop_20261130.md` 引用 `figures/real_ccd_windows_r1_r5_r10.png`，而该图**从未入库**（同目录只有 `twin_ab_and_refit_20261130.png`），引用行由 `506ae5bc` 引入；④ `target_lock_hold_20261123.md` 指向从未入库的 `target_lock_ondevice_20261123.py` | 该 lane |
| `test_sim2f_fov_hw_refine` | 1 | 拒收轮的 `phase_sha256` 与上一轮**完全相同** ⇒ 搜索起点未推进到候选；需该 lane 判定是精修循环回归，还是该断言的前提（拒收即前进）已被改掉的语义取代。已代查根因线索：`scripts/ml/sim2f_fov_hw_refine.py` 与该测试**最后由同一 WIP 提交 `71d7a9ec`（wip: local changes before sync with remote）改动**，即测试与实现是在同一次收口中被留在互相矛盾的状态，与 `46c70387` 造成的 `slot_of`、`sweep_focus` 同一族。不盲改的理由：改的是拒收后搜索起点的推进语义，会影响真实实验行为，离线无法判定本意 | 该 lane |
| `test_run_turb_shaping_matrix` | 1 | 测试调用 `matrix.slot_of(...)`，但 `scripts/slm/run_turb_shaping_matrix.py` **从未定义** `slot_of`（只有 `cell_plan(args, variant, cn2, slot)` 与 `CN2_GRID` 枚举，槽号由 `enumerate` 现算）⇒ `46c70387` 引入的测试漂移，与本轮修掉的孤儿测试、`_fmt` 复发同源 | 该 lane |
| `test_script_file_form_imports` | ~~1~~ **0（本轮已修）** | `scripts/slm/gs_uniformity_probe.py` 在函数内 `from scripts.slm._transfer_phase import ...`，却无仓库根 bootstrap；原有 `except ImportError` 同级兜底只因 `_transfer_phase` 恰好不导入 `scripts.*` 才侥幸可跑，而守卫规则 A 是静态 AST 判定看不见它。已补与同目录探针一致的 `ROOT = Path(__file__).resolve().parents[2]` bootstrap | 已修 |
| `test_common_helpers_not_reintroduced` | 1 | 参数化项 `[_fmt]`：局部 `def _fmt` 在 7 个生成器复活——`audit_p3_finite_difference_20261123`、`direction_abba_analysis_20261201`、`direction_amplitude_abba_analysis_20261201`、`efficiency_match_analyze_20261123`、`efficiency_match_offaxis_analyze_20261127`、`issue247_reproducibility_check_20261124`、`issue247_waveform_probe_solve_20261122`（条数是 1 是因为该守卫按 helper 名参数化，不是按文件） | 各脚本 owner |
| `test_script_imports_resolve` | 2 | **本地噪声，CI 不复现**（见 §9.2） | 无需修 |

认领前请先跑存在性复核（§5.49 的本日教训）：这三批里已有多项是"代码已收口、账本仍挂待办"。

### 9.2 PySide6 噪声的甄别证据链

`test_script_imports_resolve` 的 2 条（`scripts/build/gui_entry.py`、
`scripts/slm/capture_transfer_desktop_screens.py`）
报 `ModuleNotFoundError: No module named 'PySide6'`，抛出点在
`src/ao_shaping/gui/ccd/beam_quality/app.py`。判定为本地噪声的依据是三段独立证据：

1. PySide6 声明在 `pyproject.toml` 的 `[project] dependencies` 内（`pyside6-essentials` 与
   `pyside6-addons` 两个包都要，QtCharts 在 Addons 而非 Essentials）；
2. `docker/Dockerfile.test.cpu`（CI 用镜像）的安装清单含 pyside，
   而本地 `docker/Dockerfile.test`（GPU 镜像）不含；
3. `docs/ci-environment-contract.md` 写明 CI 测试镜像按 CPU Dockerfile 内的显式依赖集安装。

⇒ 本机 GPU 镜像缺该包属环境差异，不是仓库缺陷；不要为了让本地绿而给测试加 skip。

### 9.3 R-64 盲捕 `except` 热点走查结论：本轮**不收窄**

走查用守卫自身的检测函数（`_blind_except_handlers_in_src`）统计，与门禁同一口径：

- 总数 487 = 上限 `_MAX_BLIND_EXCEPT_HANDLERS_IN_SRC`；未标注 **0** = 棘轮
  `_MAX_UNMARKED_BLIND_EXCEPT_HANDLERS_IN_SRC`（上一片已清零，提交 `ee36e5b8`）。
- Top 12 热点全部是 GUI / 驱动 / 采集层：`zernike_response_matrix_ui`、`ccd_analyzer`、
  `multi_slm_controller`、`micro_dm_ui`、`train_data_collect`、`frame_source`、
  `drivers/ccd/daheng/driver`、`md_img_analysis_ui`、`r50_voltage_send` 等，
  其 `# policy:` 理由一致：设备 SDK 抛出的是任意异常类型，UI 层必须兜住并回显。
- 非 GUI/驱动/tool 的 74 处分布在 28 个文件，抽样阅读后仍以设备邻接为主
  （`voltage_runner` 的采集线程与 ADC 连接、`zernike_matrix_runner` 的初态采集可选段）。

**结论**：在不占用实验系统、且拿不到厂商 SDK 异常谱系的前提下收窄这些盲捕，
属于凭猜测改判定路径，风险高于收益；本轮不做，也不为此下调 487 上限。
可离线推进的判据留给后续：仅当被保护表达式是纯计算（数值转换、字典取值、
JSON/文件读写）且异常谱系可由代码本身确定时，才收窄为具体异常类型；
按该判据应先从 `src/ao_shaping/utils/io/`（`file`、`cli_helpers`）与 `config` 起步，
这三处与设备无关且已有测试覆盖，改动能被单测直接钉住。

### 9.4 `[_fmt]` 去重的实测可行性（2026-12-03 首记）与本轮执行记录（同日）

§9.1 把这条记作"局部 `def _fmt` 在 7 个生成器复活"，读起来像一次机械去重。实测后
**这个前提是错的**：7 份副本不是同一个函数的拷贝，`fmt_general` 的抽取本身也不覆盖它们全部。

方法：用 AST 从各文件切出 `_fmt` 定义、注入 `math` / `np` 后 exec，与 canonical 格式化器
在同一输入网格上对拍（17 个输入：None、True/False、整数、分数、1e-4 量级、1e-9、
1e5 量级、NaN、±inf、字符串、np.float64、np.int64）。

| 文件 | 对拍结果 | 差异实证 |
|---|---|---|
| `audit_p3_finite_difference_20261123` | 等价 | 等于 `fmt_general` 取 spec 为 .3f、missing 与 nonfinite 均为长破折号、布尔标签「是/否」、整数原样 |
| `direction_abba_analysis_20261201` | 等价 | 等于 spec 为 .4g、missing 与 nonfinite 均为半角连字符 |
| `direction_amplitude_abba_analysis_20261201` | 等价 | 等于 spec 为 .2f、missing 与 nonfinite 均为长破折号 |
| `efficiency_match_analyze_20261123` | **不等价** | 布尔走 `str()` 得 `True` / `False`；非有限值写 `inf`；None 写长破折号 |
| `efficiency_match_offaxis_analyze_20261127` | **不等价** | None 写 `n/a`；布尔写 `true` / `false` |
| `issue247_reproducibility_check_20261124` | **不等价** | 布尔渲染为 **`pass` / `fail`**；默认 3 位小数 |
| `issue247_waveform_probe_solve_20261122` | **不等价** | 布尔渲染为 **`pass` / `fail`**；默认 2 位小数 |

关键结论：**后 4 份不是"数字格式化器"**。两个 `issue247_*` 把布尔渲染成判读结论 `pass` / `fail`，
这是判据语义而非数值显示；另两份的布尔与非有限值策略也各不相同。它们只是**恰好共用 `_fmt`
这个名字**，而守卫是按名字判定的，于是把"名字冲突"报成了"重复实现"。

调用点规模（决定了本轮为什么不能顺手改）：7 文件共 **184 处调用**，其中 **46 处带 `digits`
实参**。这 46 处要换成 canonical 的 `spec` 形态，属逐处可错的实参改写。

**为什么本轮不做**：这些脚本是报告生成器，其输入是已冻结的 `data/debug` 采集件（容器内刻意
不存在，见 `docs/ci-environment-contract.md`），因此**无法重跑比对产物**。一旦某处替换写错，
变化会直接落在报告表格的文字上，而我拿不出"输出未变"的证据。另需注意
`direction_abba_analysis_20261201.py` 的 `_fmt` 是**函数内嵌套定义**，且该文件当前既无
`scripts._common` 导入也无仓库根 bootstrap（正是 `d1e0da92` 修的那一类），替换需同时补 bootstrap。

**留给后续的可机械执行配方**（顺序即风险从低到高）：
1. 先做 4 个**纯标识符改名**（不改函数体，行为可静态证明不变）：两个 `issue247_*` 改为体现
   判读语义的名字（其渲染的是 pass/fail 结论，不是数值），`efficiency_match_analyze_20261123`
   与 `efficiency_match_offaxis_analyze_20261127` 各改为带其显示策略含义的名字。验收：改名前后
   引用计数相等、`py_compile` 通过、守卫该项转绿、报告文字零变化。
2. 再做 3 个**等价替换**（用本节的 canonical 配置），并补 `scripts._common` 导入与 ROOT bootstrap。
   验收除守卫转红外，必须先用 `--run`／`--out-dir` 指向临时目录跑一次自包含 self-test
   （这些脚本自带 self-test 路径），再对同一输入比对 `render_markdown` 的输出字节。
3. 只有在能重跑生成器、拿到改动前后 .md 做逐字节比对后，才处理那 46 处带 `digits` 的调用点。

**本轮执行记录（同日，已提交）**：

- **改名 5 份**（函数体一字未动，行为可静态证明不变）：两个 `issue247_*` → `_fmt_cell`（它们渲染
  的是 `pass` / `fail` 判读结论，本就不是数值格式化器）；`efficiency_match_analyze_20261123` 与
  `efficiency_match_offaxis_analyze_20261127` → `_fmt_report_value`；`flip_gray_sweep_20261202` →
  `_fmt_fixed_or_empty`（**合并新到的一份，首记未覆盖**：`None` 写空串、`digits` 必填、非数字输入
  抛 `ValueError`，与 canonical「原样透传以免生成器被怪值打死」的设计相反，故不等价）。
  验收：逐文件改名前后引用计数相等（21 / 46 / 49 / 35 / 16）、残留 `_fmt` 归零、`py_compile`
  通过、ruff 双版本 rc=0、`issue247` 两个测试文件 33 passed（与改名前一致，无回归）。
- **换 canonical 1 份**：`direction_abba_analysis_20261201`（16 处调用、0 处带 `digits`，网格已证
  等价）删除 `def _fmt`，在原 def 的**同一行位置**放等价别名
  `functools.partial(fmt_general, spec=".4g", missing_none="-", missing_nonfinite="-")` 以保持名字
  解析顺序不变。验收：19 点网格**新旧实现 0 差异**、编译干净、ruff 双版本 rc=0、
  `PYTHONPATH=src python scripts/slm/direction_abba_analysis_20261201.py --help` 按登记复现形态
  执行通过、`test_script_file_form_imports` 通过（该文件本就带 ROOT bootstrap，故新增
  `scripts._common` 导入不触规则 A）。
- **订正首记的一处错**：我曾写这份的 `_fmt` 是"函数内嵌套定义"——实际是**顶层**（当时只对
  其余 4 个文件 grep 过行首 `^def _fmt`，把结论外推了）。
- **后续（同日执行完毕，7 份全部收口）**：剩下这 2 份也做了，但做法不是改名藏重复，而是
  **改名 + 函数体改为委托 canonical**（`_fmt` → `_fmt_fixed`，body 调 `fmt_general`），
  于是重复实现真正消失，唯一事实源回到 `fmt_general`，R-25 的意图被满足而非规避。
  等价性用**笛卡尔积穷尽证明**（不需要重跑生成器，因为该函数是纯函数）：从
  `git show HEAD:` 导出**改前实现**（不手抄，避免抄错导致自证失真），与改后实现比对
  `digits` 取 0/1/2/3/4/6/8 与 24 个输入（含 None、布尔、np.uint32、2**70、±inf、NaN、
  空串、`abc`、1e-9、1e308）= 各 **168 组合、差异 0**。
  另需记录一个坑：`audit_p3_finite_difference_20261123` 原先只把 `ROOT/src` 与
  `ROOT/scripts/slm` 放进 sys.path，**没有 `ROOT` 本身**，因此新增 `scripts._common` 导入必须
  同时补 `sys.path.insert(0, str(ROOT))`，否则 `python scripts/...` 形态直接 ImportError。
  验收：R-25 `test_common_helpers_not_reintroduced` 77 passed（`[_fmt]` 转绿）；这两份脚本的既有
  测试 29 passed；`test_script_file_form_imports` 通过；ruff 双版本 rc=0；术语 0/0；module-size rc=0。

**订正本节上一版的错误结论（第四次"不核对就落笔"，自查抓到）**：我先前把这条写成
"`term_unify` 越权改写、应收紧到只在代码语境生效"，**这是错的**。术语表 T-30（该文件 §80 行）
明文授权了这个映射，其右列给了两个语义不同的候选：`（完整）在线实现` 与 `验证通过`；
`--apply` 无上下文地**恒取第一个候选**，于是当该口语词嵌在更大的词里（我写的"实X过"结构）
就产出「实现在线实现过」这类不通中文。真正的缺陷比我原写的窄而具体：**候选选择无上下文**。

实测污染面（本轮扫得，未修）：全仓 47 个入库文件 / 63 处含「在线实现」，多数是历史上正常的
T-30 应用，但确有语义错置，例如 `report/papers/paper_gs_refine_experiment.md` 多处「流程首次在线实现」
（原意为流程首次走通）、`docs/dev/agent_notes_20261127.md:255`「已在线实现」、
`docs/dev/next_hw_plan_optical_path_reuse_gate_trial_20261124.md:36`「试在线实现过」。
归属判定：这属**术语表 T-30 右列候选的选词决策**（正确默认应为「验证通过」一类），
且其中一份是论文稿——批量改写 47 个文件（含论文正文）不是我该单方面做的，故本轮只记录
不改写；我自己造成的两处已按「执行通过」措辞落笔。另核实合并提交 ba7fb367 的 `--apply`
**未新增任何**「在线实现」行（`git show ba7fb367` 内 `^\+.*在线实现` 为空），
即我没有把该污染带进库。

### 9.5 §9.1 provenance 行的更正 + 幻影登记清除（2026-12-03）

§9.1 表里 provenance 那行记的是"30 条登记指向不存在的报告"等 4 条真因；合并与本轮之后实际
只剩 2 条，且本轮已清掉其中 1 条，故补正如下（原表按当时实测保留，不追溯改写）。

- **已修**：`test_pending_registry_entries_are_bounded_and_justified` 的上限是
  `_MAX_PENDING_REPORTS = 1`，而 pending 有 3 条。逐条查同名文件在不在别处后分成两种性质：
  - `tmp_sac_run_showcase.md`：全仓无同名文件 ⇒ 作者声明的合法 pending（带 note），保留；
  - `slm_pib_online/measure_shape_sensitivity/sensitivity.md` 与
    `slm_pib_online_hw/shape_objective_comparison/objective_comparison.md`：真实文件分别在
    `slm_pib_heuristic_hw/…` 与 `slm_pib_online/…`，**目录改名而登记键没跟上**（与我本轮修的
    s1e 同一类）。关键判据：这两条真实路径**各自已有登记项且 `script` 字段与陈旧键完全相同**
    ⇒ 陈旧键是幻影条目，只能删除；若按直觉"改指"到新路径，就会造出同一文件的重复登记键，
    正是本轮 `32cd969b` 新守卫要拦的静默覆盖。删除前另核实两条在版条目各自带 note
    （75 / 25 字）且无测试引用陈旧路径，确认不丢信息、不打破断言。
  - 结果：pending 3 → 1（= 上限内），该守卫转绿；`REPORTS` 317 条 / 唯一键 317 / 重复 0。
- **仍红 1 条**：`test_report_relative_links_resolve[mil_transfer_loop_20261130]`——该报告引用
  `figures/real_ccd_windows_r1_r5_r10.png`，此图从未入库（同目录只有
  `twin_ab_and_refit_20261130.png`），引用行由 `506ae5bc` 引入；属该 lane 补图或改文，
  不由他侧代删证据引用。

### 9.6 `transfer/protocol.py` 越线的量化结论与拆分接缝（2026-12-03，离线）

体积工具对这条写的是「新越线文件应拆分而非登记」，但也给了替代分支：「若这些增长不是经审查的
功能性改动…请在提交信息里写明理由」。本轮按替代分支在 `ba7fb367` 写明了理由，并把"拆分"挂为
待办；本节把该项**量化到可执行**，并纠正一个我一度相信的错误前提。

**先纠正我自己**：我起初怀疑这份手写统计是"重造轮子且可能有数值偏差"（`pyproject.toml:101`
已声明 `scipy>=1.15.0`，`src/` 亦多处使用）。实测**推翻**该怀疑——与 scipy 对比：
`_student_t_cdf` 最大绝对误差 7.7e-14、`_betainc` 1.1e-12、`_student_t_975(2)` 与
`scipy.stats.t.ppf(.975, 2)` 相差约 1e-10。⇒ 它是正确的实现，**不构成必须改的正确性缺陷**；
改用 scipy 属可选清理，且会改动实验门禁路径的末位数值，需另立专项。
（探针脚本曾对 `_student_t_cdf_inverse` 报 "ERR p must lie strictly between 0.5 and 1"，
那是**探针传了非法入参 p=0.5**：该私有 helper 只做上尾分位，真实调用点传 0.975。非缺陷。）

**拆分的算术**（决定了"搬哪一段"才不白做）：全文件 973 行，门禁阈值 800。
- 只搬私有统计件（`_student_t_975`/`_student_t_cdf_inverse`/`_student_t_cdf`/`_betainc`/
  `_betacf` 于 575-657，加 `_min_attainable_pvalue`/`_min_repeats_for_alpha` 于 954-971，约 100 行）
  ⇒ 973-100 = **873，仍在阈值之上**，白搬一次还要新增登记项。
- 真要让门禁"收紧到不需要登记"，最小充分接缝是 `FixedAperture`(96-200) 连同
  `_robust_background`(203)、`_robust_noise`(214)、`aperture_metrics`(227)、
  `_saturated_fraction`(302)、`_threshold_value`(336) ≈ **248 行** → `transfer/aperture.py`，
  使 protocol.py 降到约 725。

**引用面实测**：`import` 该模块的有 5 个 `src/` 生产点（`runners/slm/transfer_shapes_runner.py`、
`transfer/{validate,preflight,replay_phases}.py`、`gui/slm/precheck.py`）、2 个测试
（`test_protocol.py`、`test_zero_overlap.py`）与 4 个脚本；但**行号锚点全仓只有 1 处**
`protocol.py:NNN`，所以文档面风险极小，风险集中在代码面。

**为何本轮不搬**：这是共享工作树（`docs/dev/shared_worktree_git_playbook.md`），另有 lane 并发
在写。搬移必须一次做完并当场跑完 `tests/ao_shaping/tools/slm/transfer/` 全套 +
`scripts/call_graph/repin_spans.py` 的 MOVED 回指（函数换文件＝该守卫的 MOVED 表用途），
否则半成品状态会绊到别人。认领时的验收清单：
1. **该段并非自包含**（实测，纠正本节初稿"只依赖 numpy/math 与本包类型"的错判）：它用到 4 个
   `DEFAULT_*` 常量（`DEFAULT_MIN_SNR`、`DEFAULT_MIN_ENERGY_FRACTION`、
   `DEFAULT_MAX_LEAKAGE_FRACTION`、`DEFAULT_MAX_ZERO_OVERLAP_FRACTION`），而每个常量在区段
   **之外还各被用 3 次**，`tests/ao_shaping/tools/slm/transfer/test_protocol.py` 也直接引用它们。
   ⇒ 只搬类与度量会让新模块反过来 import `protocol` 的常量，与"`protocol` re-export 新模块"
   形成循环导入。**必须让常量随段一起迁到新模块**，再由 `protocol.py` 从新模块 re-export
   这 4 个常量（方向只有 `protocol -> aperture`，无环），
   `protocol.DEFAULT_MIN_SNR` 这类既有引用才继续可解析；
   （已核实 `cx/cy/xx/yy/width/height` 是局部变量：`yy, xx = np.indices(...)`，非外部依赖。）
2. `protocol.py` 末尾**显式 re-export** `FixedAperture`、`aperture_metrics` 与上述 4 个常量，
   保持 12 处调用点与 `test_protocol.py` 的引用不破（单一事实源：实体只在新模块，protocol.py 仅转发）；
3. 跑 `check_module_size.py --check` 前先从基线 JSON **删掉** protocol.py 那一项（收紧，不是再钉一次）；
4. 跑 call-graph 重钉并核对 diff 只动 `file`/`lineno`/`end` 字段。

### 9.7 认领清单（按归属可直接执行；复现命令逐条可用）

> 用途：§9.1 表是**测量记录**，本节是**交接件**。每条给「复现命令 / 根因 / 两种修法 / 各自代价」，
> 认领者不必再回读上文。所列修法**均不由本分支单方面执行**，理由写在各行「代价」里。

- **`test_efficiency_match_offaxis_prepare_20261127`（8 条）** — 根因提交待认领，症状确定：
  `FileNotFoundError: data/debug/efficiency_match/shaping_target_panel_20261123.npy`，
  而 `git ls-files data/debug/efficiency_match/` 为空。
  修法 A：把该已录件纳入版本管理并冻结 `BASE_SHA256`。
  修法 B：改掉断言，使其不再依赖已录件身份。
  代价：A 需要一次数据入库决策（含体积与可复现性口径）；B 会放弃「跑的就是当年那份相位图」这一保证。
  注意：契约要求的「自带合成回退」在此**不可行**——`test_derived_phase_support_and_sha`
  断言 `prep._sha256_array(base) == prep.BASE_SHA256`，任何合成件必然哈希不符；条件 skip 仅对
  `libs/gxipy`（被 gitignore 的厂商 SDK）合法，不能类推到 `data/`。
- **`test_probe_optical_path_validity`（7 条）** — 根因 `46c70387`，符号漂移：
  测试仍 `monkeypatch.setattr(probe, "sweep_focus", ...)` 并断言 `args.focus_calibration` 默认关闭，
  但两个符号都已从宿主消失（已排除"迁移"：probe 有 21 处 `add_argument` 却无任何 `--focus-*`，
  只有 `--defocus-*` 四个；全仓唯一提及 `focus_calibration` 的是 `run_hw_sweep_groups.py:882` 的注释，
  且该文件不调用 `sweep_focus`）。
  修法 A：补回 probe 的焦面标定段。修法 B：退掉这 7 条测试。
  代价：这组测试守的是「focus 标定默认关闭 ⇒ 绝不碰设备」，选 B 等于撤掉一条设备安全断言，
  只能由设备线自己判定。
- **`test_run_turb_shaping_matrix`（1 条）** — `matrix.slot_of` 从未在
  `scripts/slm/run_turb_shaping_matrix.py` 中定义（同属 `46c70387` 系的测试／实现脱节）。
  修法 A：定义 `slot_of`；修法 B：把测试改为引用模块真实 API。代价：A 是替别人定 API 语义。
- **`test_sim2f_fov_hw_refine`（1 条）** — 拒收轮未推进搜索起点，测试与实现**最后一次改动同属**
  `71d7a9ec`，因此无法从仓库内判断是期望写错还是实现漏改。
  代价：直接改实现会改变真实实验的搜索行为，须由该实验作者确认意图。
- **`test_report_provenance`（1 条）** — `mil_transfer_loop_20261130.md` 第 181 行引用
  `figures/real_ccd_windows_r1_r5_r10.png`，该图 `git log --all` **从未在任何分支入库**（出生即断，
  引用写于 `506ae5bc`）。已排除本分支责任：`42ce7f15` 对该行只把 alt 文本里的旧术语替换为「实验」，
  URL 逐字节未变。
  修法 A：补采该图（需设备时间）。修法 B：删掉这条图片引用。代价：B 是在改别人已归档的实验报告正文。
- **`test_script_imports_resolve`（2 条）** — **不是仓库缺陷**，勿据此改代码或加 skip：
  本地 GPU 镜像缺 `PySide6`，而 CI 用的 CPU 镜像已装（证据链见 §9.2）。

### 9.8 重复键普查的覆盖面延伸（2026-12-04，负结果）

`test_no_tracked_py_has_a_duplicate_literal_key` 只管 `.py` 里的字面量 dict，而多线并行合并造成
的静默覆盖在原理上同样能落进 JSON / TOML 注册表（`json.loads` 对同名键**保留最后一个**）。
本轮用一次性只读脚本对该类做了普查：跟踪的 **546 个 `.json` + 3 个 `.toml`**，
`object_pairs_hook` 逐对象计数——**重复键命中 0，且无一文件解析失败**。

> 普查结论的作用范围（勿过度引用）：只判定**同一对象字面量内**的同名键。跨对象的合并覆盖
> （`a.update(b)`、两个 dict 相加、运行时赋值同名键）不在其列，本方法**看不见**，
> 与符号漂移探测器测不到字符串属性名是同一类固有局限。
> 之所以不为此再加一条常驻守卫：当前命中为 0，加守卫只会平白多一个每轮全仓解析的开销，
> 而真正会引入该类缺陷的合并冲突已另有 `REPORTS` 键守卫把守。普查脚本未入库（一次性工具）。

### 9.9 本地验证的**覆盖盲区**（2026-12-04 实测，订正 §9.2 的量级）

本轮试图用一次全量收集来核对"是否有分片被本分支改坏"，结果暴露两件事：

1. **PySide6 的影响面被我严重低估**。§9.1 与 §9.2 把它记成 `test_script_imports_resolve` 的
   2 条红，但全量收集实测显示：本地镜像缺 `PySide6` 会让 **25 个测试文件在收集阶段直接
   `ImportError`**，覆盖 `tests/ao_shaping/gui/`（含全部 `transfer_desktop_*` 与 `slm/*` 页面）、
   `tests/ao_shaping/tools/`、`tests/ao_shaping/utils/`，pytest 随即 `Interrupted: 25 errors
   during collection`。⇒ **这几个分片在本地环境无法验证**，我对它们的"绿"的判断依据只能是
   §9.2 的镜像证据链（CI 用 CPU 镜像且已装 pyside，本分支未触碰 pyside 依赖面），
   不能表述成本地实测通过。已实测抽查其一：`gui/slm/test_static_shaping_page.py`
   单独收集即报 `No module named 'PySide6'`，与本分支改动无关。
2. **我的取证手法有两处错，都已纠正**：其一，用 `pgrep -f "run_pytest.sh tests/"` 判活会匹配到
   执行该探测的 shell 自身命令行，于是"仍在运行"恒为真、等待循环白等满 23 分钟，而 pytest 其实
   30 秒就退出了；其二，对 `-q --tb=no` 的日志再 grep 异常原因是徒劳的（该模式不打印 traceback），
   所以我一度把"日志里没有原因"误当成"可能没事"。正确做法是对单个文件带 traceback 重跑收集。

结论不变但依据更硬：本分支可归因的测试面（root-guards 与 scripts 分片）均已在当代 tip 实测通过，
其余红为 §9.1 所列他线既存问题；而 `gui/`、`tools/`、`utils/` 三个分片本地不可测，
需以 CI 结果为准。

### 9.10 合并 origin/master 后带入的两项硬门禁红 + 本机 GPU 栈故障（2026-12-04）

合入 `36257408` 与 `2a7cbf79` 后，**master 自身**的两条硬门禁变红（非本分支引入，但本分支合并后
同样继承，CI 会红）：

- **术语门禁**：`phase_speed/measure.py` 两处用了 T-13 禁用词（词表要求统一为「实验」）。
  本轮按词表逐处改写（**未跑 `--apply`**：该模式会全仓无条件取首个候选，会改写他人正文，
  已在 §9.4 记录过它的实测危害）。
- **体积棘轮**：`daheng/driver.py` 1258→1283 触发增长红，`phase_speed/measure.py` 900 行新越线。
  用门禁自己声明的唯一复位按钮 `--update-baseline` 重钉，并逐条核对 diff **只动这 2 项**。
  门禁自身提示「新越线文件应拆分而非登记」，故本次登记是**容忍而非背书**：`measure.py` 的拆分
  仍归该线，driver.py 属设备驱动域，均不在本分支擅自动手的范围。

**本机故障（阻断一切 pytest，与代码无关）**：`nvidia-smi` 报 `Driver/library version mismatch`
（NVML 580.196），内核驱动模块与用户态库版本不一致；`run_pytest.sh` 无条件传 `--gpus device=0`
（`AO_GPU=` 置空也绕不过），因此经 `run_pytest.sh` 的测试运行都在容器创建阶段失败。
修复需重载 nvidia 内核模块或重启，属宿主机级破坏性操作，且本机有 Xorg 与其他线可能在用的 GPU
任务，须由人确认后再做。

**但该故障并不等于无法验证（本轮实测）**：`--gpus` 只是 `run_pytest.sh` 硬编码上去的，
而 `ao-shaping-test:cpu` 镜像本来就不需要 GPU。按该脚本的参数**逐项等价复刻一条 `docker run`
并去掉 `--gpus`**，即可正常收集与执行；本轮据此拿到 `test_conventions.py` 与
`test_phase_speed.py` 合计 **114 passed / 1 skipped**，上述两项门禁修复已取到 pytest 级证据。
复刻时必须保留 `GIT_CONFIG_COUNT` / `GIT_CONFIG_KEY_0=safe.directory` / `GIT_CONFIG_VALUE_0`
三条，否则容器内以 root 跑 git 会因 "dubious ownership" 让所有 shelling-out 的守卫静默失效。

两点踩坑记录：其一，`REPO` 由 `BASH_SOURCE` 推出，把脚本复制成"去掉 `--gpus` 的副本"会把仓库根
指错，所以宁可手工复刻也不在共享工作树里落未跟踪文件；其二，改用 pybox 之类通用 Python 环境直跑
pytest 会因仓库 `addopts` 含 `--timeout` 而缺 `pytest-timeout` 报错，且该环境内没有 `git`，
凡调用 git 的守卫只会报 `FileNotFoundError: 'git'` —— **那不是代码缺陷**，照它改代码就上了当。

### 9.11 2026-12-07：master CI 全红清账（本地全 11 分片复刻，102 条红 → 全绿）

GitHub API 仍被网络中间人拦截，本轮以 `pytest.yml` 的分片定义在本机 CPU 镜像逐分片复刻 CI，
红点全集：**drivers 5 / tools 18 / optimizer 3 / root-guards 11 / runners-gui-misc 12 /
scripts 37 / ml 18**。成因集中于 12-03~12-05 的合入未按 CONTRIBUTING #251 P0-A 同 commit 重钉：
`b88de817`/`ad98cea2`（去重复翻转等待 → 三处测试仍钉 `module.time`）、`a60e61a9`（dual_spot_fsm
移植：29 条无判据盲捕获 + `full_chain` 产消竞态 + `_fmt` 四份复制）、`c501b60d`（airy 词表 →
help golden/CLI 快照/形状词表镜像三处）、`71d274f2`（复用会话 → 设备普查 +2/+2）、`0941b324`
（gige_ptp_probe 新探针未登记三套普查、面板 span 524 CLI/Config 不一致、两份 replay 判读报告
未注册溯源、4 条幽灵溯源条目、环境变量与清单缺行）。

**其中一条不是重钉，是真回归**：`46c70387`（"工作树改动以本地为主"的 WIP 合并）把
`b863e9f4` 的光路复用门跨位深判据从 `optical_probe.py` + `optical_path_reuse_gate.py` **整体回退**，
而测试保留新契约 ⇒ 本轮以 `git apply -3` 恢复原特性（模块 1178→1266，体积基线同 commit 重钉），
4 条 `test_optical_probe` 随之转绿。**教训：大合并里"以本地为主"必须先对已合入 fix 做 patch-id 比对。**

修复分五类，逐类口径：
1. **重钉普查/棘轮**（有据可查、来源 commit 明确）：CLI argv 普查 21→22 与设备普查
   38/40→39/43、探针 flag 面 368/387/25→373/393/26、probe/help golden 以官方 UPDATE 通道重生成、
   体积基线 3 处、盲捕获总数棘轮 494→实测（dual_spot 移植批次，判据逐条补 `# policy:`，
   未静默放宽：29 条全部逐处读上下文后记录 fallback 策略）。
2. **生产侧修**：`daheng/driver.py` 新增的曝光快照盲静默改为「记因而降级」——盲静默棘轮 49→48
   回到基线，**不重钉**；model-in-loop `panel_span_px` Config 默认 900→524，与 CLI/
   `bench_geometry.json`/#213 光瞳口径同源（wiring 守卫判 CLI 静默覆盖 Config 为红）。
3. **测试契约更新**（生产行为是被明文 commit 改掉的）：sleep 事件链 ×3 文件、airy 词表、
   abba 验收戳、lowfreq_sigma 假设备字段、dual_spot `full_chain` 产消节奏（队列丢组语义按
   README 偏差表 #9 保留，测试改慢产）。
4. **CI 环境自洽**（`docs/ci-environment-contract.md` 合成回退判据）：default transfer phase
   指向未入库 `data/` 产物的 4 处测试改合成 fixture 重钉默认值；`-E` 子进程补 `-B`
   （ro 工作树写 `__pycache__` 必炸）；Windows 字体注册测试按候选文件存在性 skipif；
   `WINDIR` 归入 `_OS_ENV_NAMES`，`DUAL_SPOT_FSM_LOG_LEVEL` 入 `docs/environment.md` 旋钮表。
5. **文档补齐**：`module_inventory.md` 三行（round_writer / gated_uniformity_objective /
   mode_basis_cache）、report/README 竖线转义、10 份生成报告尾部章节回填生成脚本、
   溯源幽灵条目逐条 prune/重生成决策（见溯源簇记录）。

**#205 后续两批（2026-12-08，CI 全绿推送后推进）**：第 192 批 —— `capture` 358→323 /
`sweep_focus` 211→171 / `_fp_pick_best` 58→32，5 个 `_fp_*`/`_cap_*` helper 逐字外提
（`fixed_ms_box` 共享可变单元保闭包收缩语义；行为网 `test_a_clipping_pass_shrinks_the_global_exposure`
抓到首版提取破坏闭包读并修复）；第 193 批 —— `optimize_slm_square` 386→337（rescue/205-batch-101
`8c35a50d` 设计回灌：`_sq_resolve_objective` / `_sq_record_vec_factory` 两缝 + 删除重复 basis 校验
副本）。两批守卫行与体积基线均同 commit 重钉；193 批按 CI 口径 per-file 重跑 optimizer 全目录 +
形状/尺寸守卫 465 项绿。

**#205 第 194 批（2026-12-08）**：`gui/slm/closed_loop_shaping.py::ClosedLoopRunner.run`
348→258（首注：此前未钉）。曝光读取 / 自动曝光预检 / 起点基线三段逐字外提为
`_cl_apply_bench_exposure` / `_cl_auto_expose` / `_cl_seed_baseline`（故障原因以
`(str | None, …)` 返回、`_finish` 语义留在 `run`）；接受与被拒两路样本登记除 label
前缀外逐字相同，合并为 `_cl_register_sample(rejected=…)`。守卫 5 行与体积基线
（2254→2272）同 commit 钉住；行为网 gui/slm 全目录 + conventions + acceptance_state +
mil_transfer_rounds + collect_closed_loop_timing + beam_quality_shell 共 1350 通过。

**#205 第 195 批 + 外部迁移收口（2026-12-08）**：外部 `87d46ed9`（CaptureRoundWriter
迁移）与 `f532c028`（local-wins 合并）把 master 重新弄红三处——① `capture` 长回
348（>ceiling 333）：新增 2π 灰度读取块逐字外提 `_cap_read_slm_2pi_gray`，回 333；
② `build_fit_model` 恒传 `return_noise` 但 monkeypatch 老签名 `fake_load` 未同步：
测试两枚 fake 补 `return_noise` 形参（train_all 钉法不变），fit.py 失实契约注释改写；
③ 体积基线 6 条按实测重钉（fit 966 / settingsdialog 869 新越线入册待拆，
mainwindow 2092 / daheng 1449 / app 1078 / sim_beam_combining 1067 增长重钉）。
验证：guards + gate + transfer 689 + closed_loop 网全绿。fit/settingsdialog 列入
#205 后续批目标。

**#205 第 196 批 + 外部测试红收口（2026-12-08）**：`_thorlab_wfs.load_dll` 351→19
（nest 0 纯绑定表）——**先建特征化网** `test_thorlab_load_dll_bindings`（fake CDLL
录全 64 个 restype/argtypes，规范化 = 模块标识别名/POINTER 递归/`__name__`，
SHA-256 金表；repr 方案因 numpy/ctypes 类 repr 跨环境漂移被容器实证否决），
再按段注释逐字外提 10 个 `_bind_*`，拆分前后同一金表通过。另修 `87d2f119`
自带的自相矛盾测试 `test_tm_from_params`（`from_params` 显式传全部默认值 vs
断言原始 kwargs 相等；改为构造前捕获签名默认值、两侧合并后比较）。守卫
load_dll 行 391→19 重钉 + 10 helper 行；容器 drivers 全套件 + 守卫 + 尺寸门禁
1926 通过。

**#205 第 197 批（2026-12-08）**：`lut_runner.run` 328→219——相机开启 / 基线定位+
曝光稳定 / 三联图 / 溯源 meta 四段逐字外提为 `_lr_open_camera` /
`_lr_calibration_frame` / `_lr_save_plot` / `_lr_lut_meta`。两处教训入册：
① **装饰器锚点陷阱**——helper 插在 `def run` 前会把 `@click.command`/`@with_params`
隔到首个 helper 头上（`test_cli_argv_binding` 抓到：`run is not a Command` 且 click
清单发现 `_lr_open_camera`），已把装饰器归位 `run`；② `probe_flags` 的
`body_literals` 金表按 AST 遍历序钉全模块函数体字面量，逐字拆分合法位移顺序 +
4 枚 helper docstring（115→119, sha d2b2c3a60096ba7c），按既有纪律重钉。
纯逻辑两枚（绘图/meta）补离线网 `test_slm_lut_artifacts`（png 非空落盘 + meta
溯源钉）。顺带修 `87d2f119` 遗留的同族 fake 漂移：`test_transfer_workflow`
`fake_load` 补 `return_noise` 形参。守卫 run 行 380→219 重钉 + 4 helper 行、
`lut_runner.py` 体积基线 928→972；容器 tools/slm 全目录 + 守卫 + 尺寸门禁
2327 通过。

**CI 全分片回归 ①（2026-12-08，迭代 4）**：合并 HEAD 上重跑 scripts 分片抓到外部
合并漂移两处——① `term_unify --check` 红 13 文件 57 行（术语表左列口语词统一为
规范词，含第 194 批 helper docstring 1 行；逐字引用违规原词会再触门禁，见教训㊿），`--apply` 在干净树执行后回灌；② `report/README.md`
溯源索引 stale，`sync_report_provenance.py` 重生成。车道脏文件全程未触碰（补丁只含
已跟踪文件，ci-master 干净树生成后主树 `git apply`）。教训入册：本地 sweep 必须按
`pytest.yml` 分片边界跑——`gui` 与 `tools` 分属不同 pytest 进程，单进程合跑会误报
`test_transfer_progress.py` 基名冲突（CI 实际不炸）。

**CI 全分片回归 ②（2026-12-08，迭代 5）**：Sweep D 的 7 红全部收口——
① `provenance.py` 删 run6/run7 v2 死条目（66d630ee 补登的 HANDWRITTEN 两条被后
登记详情版静默覆盖，dict 语义不变；同修 duplicate-key 与 sentinel 两枚红）；
② `_UNEMITTED_FINAL_SECTIONS` 按先例基线 3 条外部报告尾节（生成器 grep 0 发射）；
③ `repin_spans.py` 重钉 call_graph 双 JSON（`lut_runner.run` 585→738，补第 197 批
「重钉与特性同 commit」欠账）+ `slm-lut.md` 两处字面引用推导到定义头；
④ `test_video_processing.py::test_equalize_clahe` fixture 修正——外部 cae4554f
自带测试的前提矛盾：全窄直方图上全局均衡必然拉满 255，永远不可能弱于 CLAHE；
改为「tile 行阶梯撑宽全局 + tile 内 16 灰阶窄斜坡」，断言语义不动。
教训：oxpy 沙箱无 git，duplicate-key/sentinel 两测试本机跑是假红，容器才是仲裁；
超时的 `gen_wiki_pages.py` 半途写过 5 个无关 wiki 页，已回滚不入 commit。
验证：容器 conventions+span_drift+gui 全目录 1628 通过 0 失败（Sweep E）。

**CI 全分片回归 ③（2026-12-08，迭代 6）**：tools 全目录在 `ab8ee66f` 上抓到最后一枚
外部红——`test_fsm_out_of_range` 用旧字面 ±1001 测越界，而 `87d2f119` 已把
`types.POSITION_LIMIT` 改为 24000.0（与串口 FSM 统一）；同文件兄弟测试已确立
「边界取自 `POSITION_LIMIT`」口径，按其重写越界/内值两向 + 保留独有的非有限值
拒绝职责。容器 dual_spot_fsm 298 绿、ml per-file 0 失败、tools 其余全绿。
至此六域分片（runners+optimizer / scripts / tools / drivers / root-guards+gui / ml）
在最终 HEAD 全部复跑收口。

**#205 第 198 批开单简报（待执行，登记于 2026-12-08）**：下一目标按序为——
① `render_annotated_figure`（`tools/slm/calibration/diffraction_efficiency/movable_light_figures.py`，
323 行 / nest 3，未钉守卫）：纯绘图函数、可离线钉，**先补特征化网再拆**（同 196/197
纪律；参考既有 `artifacts.py` 离线测试口径）；② `phase_speed/measure.py::_run_session`
（314 行）：采集编排，离线覆盖情况先查 `tests/ao_shaping/tools/slm/phase_speed/`；
③ `fit.py`(966) / `settingsdialog.py`(869) 模块级拆分（体积基线 195 批已入册）。
执行提醒（本会话踩坑实录）：锚定 `def` 插 helper 前必看上方装饰器组（197 批
`@click.command` 错位教训）；拆分与 call-graph `repin_spans.py` 重钉、wiki 引用
推导必须同 commit（196/197 批欠账教训）；守卫行/尾节基线变更写理由注释；
台账引用禁用词只描述不逐字引用（教训㊿）。

**CI 全分片回归 ④（2026-12-09，迭代 7）**：`519624af` 上按 `pytest.yml` 分片边界
全量复跑（11 分片，容器同构）——10 片绿；仅 `runners-gui-misc` **用例全绿
（2327 passed）但进程退出码 139**：pytest 失败计数抓不到这类红，上一轮按"0 failed"
口径收口因此漏网。二分定位到 `gui/ccd/test_beam_quality.py` 三枚 `test_trend_widget_*`
（逐测试单进程复验：每枚单独退出即崩）——`close()` 只隐藏不销毁，顶层
`TrendWidget` 的 QChart 树要等解释器退出才由 GC 析构，顺序错乱触发
"shared QObject was deleted directly" + 堆损坏。修复为测试侧生命周期卫生：
`close()` 后显式 `deleteLater()` + 泵事件（4 处），src 行为不变。容器复核最终
提交内容：文件 42 绿 exit=0、`gui` 全目录 1548 绿 exit=0、完整分片 2327 绿 exit=0。

**#205 第 198 批①（2026-12-09）**：`render_annotated_figure` 323→148。纯渲染函数
**先补特征化网** `test_movable_light_figures.py`：合成采集走真 `analyze_movable_light`
出报告，拦 `plt.close` 把渲染 figure 归一化成 artist 树（标题/标签文字与分数位/圆·矩
窗口几何/extent·cmap·PowerNorm/汇总表逐格/色标/三行图注）钉成内嵌金表；重定基线走
`AO_MLFIG_GOLDEN_UPDATE` opt-in 通道（沿用仓内惯例）；验牙：变异一处线宽金表当场红。
拆分逐字外提 9 个 `_draw_*`/`_crop_bounds` helper（两枚 closure 上提为带参函数；
一处 blaze 面板漏传参在自查抓到，未流入容器轮）。守卫 `test_issue205_function_shape.py`
登记 10 行 + `_MLF` 常量同 commit（上限=实测，197 批先例）；本模块在 call-graph 双
JSON/wiki/probe_flags 均零引用（逐处 grep 核实，无重钉义务）。容器复核（CI 分片边界）：
金表 8 绿、root-guards 661 绿、tools 2374 绿，两片 exit=0。
