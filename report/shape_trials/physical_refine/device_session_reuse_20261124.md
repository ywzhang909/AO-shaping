# 采集脚本单会话复用（方案 A）实施报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/validate_transfer_shapes_hardware.py`](../../../scripts/slm/validate_transfer_shapes_hardware.py)
> **运行环境**: 硬件采集 + 离线判读；报告阶段不占设备
> **说明**: 采集脚本单会话复用（方案 A）实施报告：会话复用前后的曝光与稳定等待对比。正文人工撰写；journal 见 data/debug/slm_transfer/ab_session_20261124，验收由 scripts/slm/validate_transfer_shapes_hardware.py 复算。
<!-- provenance:end -->

**日期**：2026-11-24
**提交**：`71d274f2`（本地 master，未推送——gitub/master 落后 6 提交，对齐属独立任务）
**关联**：`report/shape_trials/physical_refine/closed_loop_refit_abba_plan_20261124.md`（A/B–ABBA 主实验）、会话 S 耗时分析（`data/debug/slm_transfer/ab_session_20261124/journal.json`）
**状态**：代码完成，全部离线门禁通过；设备下电，实验系统收益待下次上电验证

---

## 摘要

针对 ab_session_20261124 耗时分析定位的主导开销——8 个 (shape, stage) 段各自 open/probe/close camera+SLM 的 666 s 固定开销（段耗时 41%）——按用户选定的**方案 A（runner 单会话复用）**实施：新增 `--reuse-device-session` flag（默认关闭），打开时整个段循环共用一次设备会话，位深经驱动契约段间换档、探针结果缓存、同位深段沿用上一段收敛曝光作阶梯起点。默认路径（不传 session）行为逐字节不变，A/B 主实验与 ABBA 判定不受影响。离线估算上限可回收约 583 s 设备占用（wall 2662 s 的 ~22%）+ 阶梯爬档节省。

---

## 1. 背景：耗时根因链

会话 S（2026-11-24）实测：staged 1856 s / wall 2662 s，其中：

| 开销项 | 数值 | 占比 |
|---|---|---|
| 段固定开销（8 × open/probe/close + 8 次曝光定档） | 666 s | 段耗时 41% |
| 块执行 | 951 s | — |
| setup 合计 | 198 s | — |
| tail（重放 56 条等） | 229 s | — |

根因链：`run_stages()` 逐 (shape, stage) 构造 args 调 `validate_stage.run(args)` → `validate.run` 每次开 camera+SLM → `probe_environment` → `tune_exposure` 阶梯从 0.02 ms 爬档（transport_cv 段 79–111 s；mono12 段因 seed_run 沿用曝光仅 ~1 s）。

段耗时速查（s）：square transport_cv 199.7 / mono12_cv 239.2 / mono12_continue 210.8 / mono12_dense 129.6；star 201.7 / 198.7 / 300.8 / 136.9；replay 90。

## 2. 方案与实现

### 2.1 validate.py（`src/ao_shaping/tools/slm/transfer/validate.py`）

- 新增 `SharedDeviceSession` dataclass：持有 `cam` / `slm`，跨段携带 `probe_results`（探针缓存）、`exposure_ms`（末段收敛曝光）、`bit_depth`。
- 新增 `shared_device_session(...)` contextmanager：打开一次 camera+SLM（摄像机按首段位深构造，daheng 才带 `bit_depth` 选项），SLM `video_mode=0`、构造期清 phase overlay。
- `run(args, *, on_frame=None, session=None)` 新增 `session` 关键字：
  - 复用段以 `contextlib.nullcontext` 借用设备——**段退出不 close**，生命周期归会话；
  - 位深变化经 `_switch_shared_bit_depth` → `set_bit_depth`（Daheng 拉流中 PixelFormat 不可写，stream-off → 写 → 回读 → stream-on 契约，2026-11-17 实测），不重开设备；非 daheng 原样通过；
  - 会话首段跑一次 `probe_environment`，结果缓存供后续段；探针失败仍 best-effort 不阻断；
  - 同位深段以上一段收敛曝光作阶梯起点（`min(max(session.exposure_ms, floor), ceiling)`），省掉从 0.02 ms 起步的完整爬档；位深变化（满量程随之变）回默认起点；
  - 段尾 finally 回写 `session.exposure_ms` / `session.bit_depth`（写失败仅 warning）。
- **默认路径（session=None）：`opened_device` 对逐字节保留，老调用形态不变。**

### 2.2 transfer_shapes_runner.py（`src/ao_shaping/runners/slm/transfer/runner` 侧）

- 新增 CLI flag `--reuse-device-session/--no-reuse-device-session`（默认关）。
- `execute_campaign`：flag 打开时先以与 `run_stages` **同一条 resume 谓词**（`stage_complete`）判定是否还有待跑段——全部段已复用时不白开设备；有待跑段才 `shared_device_session(...)`（首段位深取实际执行序列 `_stage_sequence(shapes, order)[0][1]`，resume 跳过已复用前段时不错位）。
- `run_stages(..., session=...)` 透传；**session=None 时保持单参数 `validate_stage.run(args)` 调用形态**（GUI/测试的单参数 monkeypatch 不受影响），有会话才 `run(args, session=session)`。
- 计划模式（无 `--execute`）在 campaign 之前返回，不触设备，flag 无副作用。

### 2.3 调用链（注入沿既有传参链）

`execute_campaign` → `shared_device_session` → `run_stages(session=...)` → `validate.run(args, session=...)` → `_run_validate_session(session=...)` 关键字传参（与 `on_frame` 同一注入通道）。

## 3. 验证（全部离线，不占设备）

| 门禁 | 结果 |
|---|---|
| `py_compile`（validate.py / runner） | ✅ |
| 新测试 `test_validate_shared_session.py`（9 项：默认关 / 一次 open / 非 daheng 无位深档 / 位深换档 / nullcontext 借用+回写源级契约 / 待跑段门 / 计划模式不开设备） | ✅ 9 passed |
| `tests/ao_shaping/tools/slm/transfer` + `tests/ao_shaping/runners` 全量（`--import-mode=importlib`） | ✅ 1178 passed；6 failed 全部与本改动无关（optical_probe 4 项为他车道未提交改动，issue205 focus_probe 2 项 HEAD 上既有失败） |
| GUI 侧（desktop_acceptance / live_view / zero_order / reuse / send_overlay_carrier） | ✅ 515 passed（同上 2 项既有失败） |
| CLI golden（`test_cli_help_golden` / `test_cli_contract_freeze`） | ✅ 再生成后 119 passed（diff 仅含新 flag 一行） |
| ruff（3 个改动文件） | ✅ All checks passed |
| BOM / 行尾 | ✅ 无 BOM；runner 保持纯 LF 无行尾污染 |
| `term_unify` dry-run | ✅ 51 个待改文件不含本次 3 个文件（他车道/既有） |
| `graphify update .` | ✅ 重建（68052 节点 / 159214 边） |

## 4. 节省估算（下次上电实测确认）

- 固定开销：8 次 open/probe/close → 1 次，上限回收 666 × 7/8 ≈ **583 s**（wall 2662 s 的 ~22%）。
- 曝光阶梯：同位深段从上一段收敛曝光起步，省掉 0.02 ms 起步爬档（transport 类段阶梯实测 79–111 s/段；mono12 段本已沿用 seed 曝光 ~1 s，不受影响）。保守计（仅 transport_cv 2 段全爬档）另省 **~150–200 s**。
- 附带收益：SLM 控制器免受段间背对背 close/open 的多次假死风险冲击（docs/dev/hardware_discipline.md）。

**风险与未验证项**：

1. Daheng 位深热切换（stream-off → 写 → stream-on）路径设备下电不可实验系统验证；`_switch_shared_bit_depth` 仅在同会话内跨位深段触发，若上电实测异常可先以「同位深段共用、跨位深段重开+冷却」的降级跑法（session 层面可再细分）。
2. 段间冷却 ≥200 s 纪律针对 SLM 背对背 open/close；单会话复用消除了段间 close/open，冷却仅需保留在会话边界与其他占用之间。
3. A/B 主实验走 `scripts/slm/validate_transfer_shapes_hardware.py`（带锁外壳），不经 runner 此 flag，**不受本改动影响**。

## 5. 任务项

- [x] 耗时根因分析（会话 S，666 s/41%）
- [x] 方案 A 定稿（用户选定）与实现（validate.py + runner + flag）
- [x] 离线门禁全绿（测试/ruff/BOM/term_unify/golden/graphify）
- [x] 逐路径提交 `71d274f2`（本地 master；gitub/master 对齐待独立任务）
- [ ] 上电实测：跑一次带 `--reuse-device-session` 的 runner 会话，实测节省（对照 4 节估算）
- [ ] 上电续跑主实验（`resume_next.md`）：A → 冷却 210 s → B → ABBA 计划模式 → `--execute`

## 6. 复现命令

```bash
# 默认路径（行为与历史一致，不传 flag）
python src/ao_shaping/main.py slm-transfer-shapes --out data/debug/slm_transfer/session --execute

# 单会话复用（新增）
python src/ao_shaping/main.py slm-transfer-shapes --out data/debug/slm_transfer/session \
    --reuse-device-session --execute

# 离线门禁
.venv/Scripts/python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_validate_shared_session.py -q --import-mode=importlib
.venv/Scripts/python.exe -m ruff check src/ao_shaping/tools/slm/transfer/validate.py src/ao_shaping/runners/slm/transfer_shapes_runner.py
```
