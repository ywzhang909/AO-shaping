# fouriergsnet_pipeline 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 10 条。

## F-20261001-01 5. 期间发现的代码级问题 (与本次失败直接相关)

- **日期**：2026-10-01　**状态**：已修复　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[hardware_run_20261001.md](../../../fouriergsnet_pipeline/hardware_run_20261001.md)
- **设备任务启动脚本**：`src/ao_shaping/runners/slm/gsnet_runner.py`（正文推断）
- **关联排障条目**：T-fouriergsnetpip-02

| # | 问题 | 位置 |
|---|---|---|
| 1 | `lr=0` 会用 `learning_schedule()` **静默覆盖 `--delta`** | `slm_square_shaping.py:1596-1605` |
| 2 | `_param_scale` freeform=1.0 而 Zernike=0.1, 故 Zernike 调好的 δ 不通用 | `slm_square_shaping.py:1163/1170` |
| 3 | "freeform per-pixel" 名不副实: `np.kron` 分块复制, 24×24 → **80×50 px/block** | `_freeform_phase_radians` |
| 4 | 随机初始化是满幅 `uniform(-π,π)`, 与 docstring 声称的 "small init" 矛盾 | `slm_gsnet_runner.py:1223` |
| 5 | 方形路径无 encircled-energy guard | `ObjectiveParamsSquare` |
| 6 | 单帧采样, 无 ABBA / 漂移对消 (实验系统已备 `slm_snr_probe.abba_signal` 但未接) | `CAM_SAMPLE_ITER = 1` |
| 7 | 传 `--exposure-time-ms` 会**关闭自动曝光**, 且饱和保护成为死代码 (`exposure_time_ms == 0` 才触发) | `resolve_initial_exposure` / L1670 |
| 8 | `--exposure-time-ms` 默认 **80.0 ms** —— 本实验系统近饱和基线 ~0.02 ms, 默认值必然饱和 | `CameraParams` |
| 9 | 焦距标定常数自相矛盾: 文档同时写 `132940/P` 与 `7600/P` (差 17.5×); 实测 7400 与一阶 `7557/P` 相差仅 1–2% | `slm_bench_probe.py:78` / 文档 |
| 10 | 仓库中 **11 个**非记录 pickle (`None` / `Recorder` 对象) 曾使语料索引整体失败 —— 已修复 | `gsnet_offline.py:292-310` |

---

## F-undated-09 6. 红线（违反即停，AGENTS.md）

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_attempt_plan.md](../../../fouriergsnet_pipeline/next_attempt_plan.md)
- **设备任务启动脚本**：`scripts/slm/replay_gs_refine_hw.py`（正文推断）
- **关联排障条目**：待归纳

1. SLM **仅 memory mode**（`video_mode=0`），绝不开 DVI；挂起后需物理断电恢复。
2. SLM 写入**必须轮换 memory slot**（同 slot 重写是 no-op）。
3. 0 级光斑用 `argmax` 定位，禁止几何中心。
4. 相位生成 **raw 未包裹弧度**，唯一 wrap 点在 `create_phase_from_array()`；禁止 min-max 归一化。
5. 曝光显式传入实测值；`--dir` 写在子命令之前。
6. 任何实验系统脚本独立进程 + 外部看门狗硬超时；跑前确认无残留 `python*` 进程。
7. 同 seed 不保证逐帧复现——断言近似可复现，不断言相等。

## F-undated-08 4. 阶段 B：表征探针 + smoke（激光开，独立进程 + 看门狗硬超时）

- **日期**：未标注　**状态**：未标注　**证据密度**：8
- **证据来源**：标题信号
- **来源报告**：[next_attempt_plan.md](../../../fouriergsnet_pipeline/next_attempt_plan.md)
- **设备任务启动脚本**：`scripts/slm/replay_gs_refine_hw.py`（正文推断）
- **关联排障条目**：待归纳

**顺序不能反**（`../../docs/slm/pre_run_characterization.md`）：

```bash
python -m ao_shaping.tools.slm.slm_drift_probe --exposure-ms <现定>
python -m ao_shaping.tools.slm.slm_floor_probe --exposure-ms <现定>
python -m ao_shaping.tools.slm.slm_abba_probe --exposure-ms <现定>
```

- 曝光**必须显式传入且每次会话现定**：先只读平场检查，取峰值 ≤ ~230/255 的最大档。10-01 实验系统功率低时干净点在 ~1.5 ms；10-12 下午功率升高后安全曝光降到 0.05 → 0.04 → 0.020 ms（驱动下限）。「不固定」语义现在用令牌 `--exposure-time-ms auto` / `default` 表达，**裸 `0` 会被 CLI 拒绝**；若让 `0.0` 真的到了大恒驱动手里，它会被钳到 ~0.02 ms。
- 补齐 `report/fouriergsnet_pipeline/TODO.md` §2 smoke 结果区（H-4，末尾 `SMOKE_OK`）。
- **go 判据**：ABBA 探针显示对消后残余漂移 < 单帧信号的一半。若不达标，先处理激光功率漂移（10-01 实测 8 分钟 +21%；10-12 一天内安全曝光连降两档同样证明功率不稳）再谈任何闭环。

## F-undated-07 3.1 `phi.detach()` bug — 影响实验 CLI ✅ 已修复

- **日期**：未标注　**状态**：已修复　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md)
- **设备任务启动脚本**：`scripts/slm/generate_fouriergsnet_pipeline_report.py`
- **关联排障条目**：T-fouriergsnetpip-01, T-fouriergsnetpip-02

```python
recorder.append({"step": step, "uniformity": uni, "encircled": ee,
                 "inference_ms": dt, "ccd": I.cpu().numpy(),
                 "phase": phi.detach().cpu().numpy()})   # ← 2026-10-01 已修复
```
`replay=True` (默认, 真实 CLI) 下曾同样崩溃。**现已修复，勿按旧描述再修一遍。**

## F-undated-06 2.2 torch.no_grad() 包裹 closed_loop — 规避真实 bug ✅ 已修复

- **日期**：未标注　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md)
- **设备任务启动脚本**：`scripts/slm/generate_fouriergsnet_pipeline_report.py`
- **关联排障条目**：T-fouriergsnetpip-01, T-fouriergsnetpip-02

> ⚠️ **2026-10-01 复核：此 bug 已在源头修复。** `fouriergsnet_optimize.py:943`
> 现在是 `phi.detach().cpu().numpy()`。下文 §3.1「修复方向」已完成，
> **不必再靠 `torch.no_grad()` 包裹绕过**（脚本里的 workaround 仍无害，但已非必需）。

`closed_loop` 曾对 `requires_grad` 的 `phi` 调用 `phi.cpu().numpy()`，会抛
`RuntimeError: Can't call numpy() on Tensor that requires grad` (网络前向输出
`phi` 经可训练卷积层, 带梯度)。当时**真实 CLI `run()` 同样受影响** ——
这是管线自身的 bug, 非测试引入。

`scripts/slm/fouriergsnet_sim_train.py` 曾用 `replay=False` + `torch.no_grad()` 绕过。

## F-undated-05 2.1 窄束 w0=1.0 — 解决 "工作区无信号"

- **日期**：未标注　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[report.md](../../../fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md)
- **设备任务启动脚本**：`scripts/slm/generate_fouriergsnet_pipeline_report.py`
- **关联排障条目**：T-fouriergsnetpip-01, T-fouriergsnetpip-02

默认 `BeamParams(region=512, w0=250)` 在 K_px=256 下, 远场光斑经 workzone
双线性重采样 (256→64) 后变成**亚像素点**, `measure()` 求和 ≤1e-12 触发
`RuntimeError("工作区无信号: 检查曝光/光路/标定文件")` (fouriergsnet_optimize.py L814)。

改用 `BeamParams(region=256, w0=1.0)` (窄源束 → 宽远场) 后:
- 平场覆盖 3522/4096 px, 均匀度非退化 (uni≈0.19);
- 管线自洽: `gauss_amp_from_farfield` 从宽光斑估计出窄 A_src (w0 裁剪到 0.2),
  与宽远场一致, GS 可正常整形。

## F-undated-04 2. Harness 决策 (不改动管线的前提)

- **日期**：未标注　**状态**：已修复　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[report.md](../../../fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md)
- **设备任务启动脚本**：`scripts/slm/generate_fouriergsnet_pipeline_report.py`
- **关联排障条目**：T-fouriergsnetpip-01, T-fouriergsnetpip-02

### 2.1 窄束 w0=1.0 — 解决 "工作区无信号"

默认 `BeamParams(region=512, w0=250)` 在 K_px=256 下, 远场光斑经 workzone
双线性重采样 (256→64) 后变成**亚像素点**, `measure()` 求和 ≤1e-12 触发
`RuntimeError("工作区无信号: 检查曝光/光路/标定文件")` (fouriergsnet_optimize.py L814)。

改用 `BeamParams(region=256, w0=1.0)` (窄源束 → 宽远场) 后:
- 平场覆盖 3522/4096 px, 均匀度非退化 (uni≈0.19);
- 管线自洽: `gauss_amp_from_farfield` 从宽光斑估计出窄 A_src (w0 裁剪到 0.2),
  与宽远场一致, GS 可正常整形。

### 2.2 torch.no_grad() 包裹 closed_loop — 规避真实 bug ✅ 已修复

> ⚠️ **2026-10-01 复核：此 bug 已在源头修复。** `fouriergsnet_optimize.py:943`
> 现在是 `phi.detach().cpu().numpy()`。下文 §3.1「修复方向」已完成，
> **不必再靠 `torch.no_grad()` 包裹绕过**（脚本里的 workaround 仍无害，但已非必需）。

`closed_loop` 曾对 `requires_grad` 的 `phi` 调用 `phi.cpu().numpy()`，会抛
`RuntimeError: Can't call numpy() on Tensor that requires grad` (网络前向输出
`phi` 经可训练卷积层, 带梯度)。当时**真实 CLI `run()` 同样受影响** ——
这是管线自身的 bug, 非测试引入。

`scripts/slm/fouriergsnet_sim_train.py` 曾用 `replay=False` + `torch.no_grad()` 绕过。

### 2.3 SETTLE_S=0.0

> ⚠️ 2026-10-01：主脚本现为 `fouriergsnet_optimize.py:88 SETTLE_S = 0.2`，
> 0.0 只是测试里 pin 的值。

`_display_grayscale` 的 `time.sleep(settle_s)` 在 SETTLE_S=0.0 下为 no-op;
SimSLM 内部无 sleep, 无需全局 monkeypatch `time.sleep`。

## F-undated-03 外部看门狗: 超时即杀

- **日期**：未标注　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[TODO.md](../../../fouriergsnet_pipeline/TODO.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：待归纳

$proc = Start-Process -FilePath "python" -ArgumentList "C:\Users\zhangh\AppData\Local\Temp\opencode\hw_smoke_slm_daheng.py" `
         -PassThru -RedirectStandardOutput "C:\Users\zhangh\AppData\Local\Temp\opencode\hw_smoke.out" `
         -RedirectStandardError "C:\Users\zhangh\AppData\Local\Temp\opencode\hw_smoke.err" -NoNewWindow
$proc.WaitForExit(120000)
if ($proc.HasExited -ne $true) { $proc.Kill(); "WATCHDOG: SLM/CCD hung — 物理断电 SLM 后重试" } else { "exit=$($proc.ExitCode)" }
Get-Content "C:\Users\zhangh\AppData\Local\Temp\opencode\hw_smoke.out"
```

**smoke 脚本 5 个步骤, 每步预期**:

| 步骤 | 内容 | 通过判据 |
|------|------|----------|
| 1 | Daheng 枚举 | `num >= 1`, `dev_info_list` 非空; 打印 sn/model/vendor; `Far_Cam_ID` / `Near_Cam_ID` 正确 |
| 2 | 开 Daheng CCD + 采帧 (far cam) | `OPEN OK` < 数秒; 三个曝光 (1.0/0.5/5.0 ms) 各采 1 帧; 打印 shape/max/argmax/饱和率 |
| 3 | 开 Santec SLM #1 (**memory mode**) | `OPEN OK`; `is_open=True`; 打印 resolution/max_gray/wavelength/displayed slot |
| 4 | SLM 打开后再采帧 (**文档化挂起点**) | `CAPTURE OK`; 无无限阻塞 |
| 5 | 关闭两设备 | `closed cleanly` |

- 末尾应打印 **`SMOKE_OK`**, 进程退出码 `0`。
- 任一 open/capture 超时 → 看门狗杀进程 → **先确认无残留 python 进程** → 对 SLM 控制器**物理断电重置** → 重试。

**结果记录**: 把 `hw_smoke.out` 的关键行 (各步 OK + SMOKE_OK) 归档到本节下方 "结果" 区, 记录日期/设备序列号/曝光参数。

### 结果
<!-- smoke 通过后粘贴关键日志行 -->
- _待填_

## 3. DM / WFS 网络可达性 (若后续需 WF 链路)

> FourierGSNet 实验系统验证主路径是 SLM + CCD (无 WFS), 此项仅在同时跑 WFS 相关链路时需要。

```

## F-undated-02 2. 硬件 smoke test (SLM + Daheng CCD)

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[TODO.md](../../../fouriergsnet_pipeline/TODO.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：待归纳

**脚本**: `C:\Users\zhangh\AppData\Local\Temp\opencode\hw_smoke_slm_daheng.py`
(只读 + 显式标注步骤; 打开两设备、采帧、报数, **不写任何相位图案**。)

执行 (独立进程 + 看门狗, 硬超时 ~120s):

```powershell

## F-undated-01 0. 前置条件

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[TODO.md](../../../fouriergsnet_pipeline/TODO.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：待归纳

- [ ] **设备在线**: SLM (Santec #1) + Daheng CCD 均可枚举/打开。
- [ ] **激光开启** (1064 nm), 且 2f Fourier 光路无遮挡 (SLM 前焦点 → f=125mm 透镜 → CCD 后焦点)。
- [ ] **无残留 python 进程**: 实验系统 open 前确认无 `python*` 进程占用 SLM/相机。
  - 检查: `Get-Process python* -ErrorAction SilentlyContinue`
  - 清理: 逐个 `Stop-Process -Id <pid>` (勿用 `killall`/`Stop-Process python* -Force` 误杀其他会话)。
- [ ] **看门狗/硬超时**: SLM memory-mode `open()` + 首次 CCD capture 可能**无限阻塞** (AGENTS.md 反模式)。
  任何实验系统脚本必须作为**独立进程**运行, 外部可强杀, 并带秒级超时看门狗。

