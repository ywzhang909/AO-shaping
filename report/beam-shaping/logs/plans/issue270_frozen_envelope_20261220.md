# FourierGSNet 实机有效性验证：换口径、上机前离线证伪与设备门（2026-12-20）

> **GitHub issue**: #270（Yan等（2026）六种相位恢复算法复现与 AO-shaping 实机迁移）
> **kind**: offline-evidence（上机前离线证伪记录；不是新冻结预注册，不改任何冻结门禁）
> **上游冻结文件**: `docs/dev/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md`；`docs/dev/plans/issue270_bench_evidence_note_20261218.md`
> **设备声明**: **未放行、未上机**。本轮只跑离线（CPU）探针，未打开 SLM、相机或 bench 锁；上机代码停在 dry-run 已验的状态。

## 1. 为什么换测试口径

§1.8 判定入选的唯一算法是 FourierGSNet（MAE 0.024557 / SSIM 0.969208 / FRCM 0.132284）。其 `design_phase` 是恢复网络对目标强度的代理相位（`meta.surrogate_design=True`），2026-12-18 上机已判负：3 帧 `target_pearson` 约 -0.0057 / -0.0040 / -0.0053，与黑参考不可区分。该路径不再复测。

新口径改为验证冻结门真正认证的能力：`recover_phase`（强观测强度 → 瞳面相位，source-unknown Fourier 变体）。做法是把已知解析相位上屏、采 CCD 远场强度，交给冻结模型恢复，并与已知相位对照；同时跑同采样仿真控制，用来区分「采样不匹配」与「光学/测量误差」。

## 2. 已准备的上机代码与硬条款

| 文件 | 作用 |
|---|---|
| `scripts/phase_retrieval/frozen_probe_phases.py` | 三个冻结已知相位探针 `zern` / `rand_lp` / `rand_hp`（256 网格、瞳盘内、连续无 2π 跳变、幅值 ≤ 2.4 rad），带 SHA256 清单 |
| `scripts/phase_retrieval/bench_recover_capture_20261220.py` | 上机采集：A-B-B-A 序列、原始 uint16 帧、逐帧 SHA、曝光读回、逐帧饱和拒收、首尾峰位漂移限、`finally` 释放并写 `device_release.json` |
| `scripts/phase_retrieval/bench_recover_analysis_20261220.py` | 离线分析：裁剪 1944 再重采样到 256、冻结 `build_effective_adapter(...).recover_phase`、同采样仿真控制、零相位零假设、原始与去低阶两套相位指标 |
| `tests/ao_shaping/ml/phase_retrieval/test_bench_recover_20261220.py` | 离线测试：探针确定性、面板几何、dry-run 不碰设备、`--device` 缺 `--device-released` 返回 2、非空目录拒写、裁剪确定性、指标分离、合成捕获端到端、硬停捕获拒收 |

采集脚本的安全条款（全部在代码里，不靠口头约定）：

- 同时给 `--device` 与 `--device-released` 才会打开设备；只给 `--device` 返回 2 且不建目录。
- 输出目录非空即拒写，不覆盖任何已有证据。
- 打开前取 `DeviceLock.default("bench")`、等设备空闲、按历史冷却 210 s；SLM 面板全 0 关闭。
- 每帧读回曝光；任一像素 ≥ 4095 立即硬停并拒收该帧；`black` 首尾峰位漂移超过 60 px 硬停。
- 只采原始 uint16，分析阶段再归一化；原始帧与 SHA 写入 `capture_manifest.json`。

dry-run 已验，配置里记录算法、模型网格、曝光、SLM/相机参数、面板/探针 SHA、A-B-B-A 序列与未决项（光瞳几何 R=262 与实测约 235 的冲突仍未裁决）。

## 3. 上机前离线证伪（关键）

在申请设备放行前，先用冻结模型本身的假设做离线控制：相位探针经模型所假定的精确前向（256 网格 `|fftshift(fft2(pupil field))|²`，均匀与高斯两种源）得到远场强度，交给 `recover_phase`，与零相位零假设比较。

复现命令：

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe scripts/phase_retrieval/probe_frozen_envelope_20261220.py --device cpu --limit 10
```

产物：`data/debug/yan2026_phase_retrieval/offline/frozen_envelope_20261220.json`。

### 3.1 冻结门本身是真实的

| 预测器 | MAE | SSIM | FRCM | 过门情况 |
|---|---|---|---|---|
| 零相位零假设（冻结 100 样本测试集） | 0.075440 | 0.869265 | 0.000000 | MAE 与 SSIM 均不过（门限 0.050 / 0.900） |
| FourierGSNet（前 10 个测试样本重算） | 0.017770 | — | — | 9/10 样本优于零假设（零假设同 10 样本 MAE 0.050371） |

零相位预测器过不了门，所以冻结门的通过不是「真值本身接近 0」的退化产物；模型在其训练分布上确有增益。

### 3.2 但在 Fourier 远场几何上模型失效

模型自己所假定的前向算子下，三个冻结探针两种源共 6 组，模型 **0/6** 优于零相位零假设：

| 源 | 探针 | 模型 MAE (rad) | 零假设 MAE (rad) |
|---|---|---|---|
| uniform | `zern` | 0.512392 | 0.419343 |
| uniform | `rand_lp` | 0.501565 | 0.414826 |
| uniform | `rand_hp` | 0.424481 | 0.308455 |
| gaussian | `zern` | 0.512068 | 0.419343 |
| gaussian | `rand_lp` | 0.501546 | 0.414826 |
| gaussian | `rand_hp` | 0.424637 | 0.308455 |

### 3.3 模型输出几乎不随远场输入变化

| 输入对 | 输出间 MAE (rad) |
|---|---|
| 同一探针 0.2 rad 与 1.5 rad 两个远场（结构完全不同） | 0.002533 |
| 近零输入与 0.2 rad 远场 | 0.010819 |
| 近零输入与 1.5 rad 远场 | 0.010795 |
| 均匀随机噪声与 0.2 rad 远场 | 0.574100 |

输出均值绝对值：近零输入 0.2848、0.2 rad 远场 0.2828、1.5 rad 远场 0.2827、均匀随机噪声 0.8014。即对稀疏、高动态范围的远场（衍射级次、散斑类）输入，网络基本塌缩到由初始化决定的固定输出；只有平滑、近似均匀的输入才驱动输出。

### 3.4 训练数据的强度与 FFT 约束不自洽

前 5 个测试样本的 `intensity` 与 `|fftshift(fft2(real + 1j*imag))|²` 的相关系数为 0.00163 / 0.00016 / 0.00124 / 0.00255 / 0.00316；`intensity` 均值约 0.8，远场均值约 6.55e4。也就是说，端口所用 `fft2` 约束与训练集输入强度的生成方式并不一致，模型学到的是该数据集上的经验映射，而不是可迁移的 Fourier 相位恢复算子。

## 4. 结论与设备门

1. 冻结门认证的是 PhaseGAN 测试分布上的经验映射；它对 Fourier 远场几何的传递性在离线控制里已经失败（0/6 优于零假设、输出对输入几乎不敏感）。
2. 因此 `bench_recover_capture_20261220.py` 即使获批上机，预期也只能复现这一失败。离线结论已足以支撑「不上机」，不值得再占用 SLM/相机档期。
3. §1.8 冻结门不翻案：FourierGSNet 仍保留在 `src/ml/phase_retrieval` 有效注册中，但实机整形有效性与实机相位恢复有效性均未建立。
4. 若用户仍要求实机确认（例如验证 CCD 远场本身是否符合 `|FFT|²`），必须先冻结预注册并显式放行 `--device --device-released`，并接受上面 §3 的离线预判；采集与分析代码已就绪，无需改动即可运行。

## 5. 后续可选方向（待用户裁定）

- **A. 停在离线证伪并归档**：不再占用设备，把本记录并入 issue #270 证据链，冻结门与迁移边界保持不变。
- **B. 最小实机确认**：只采 `black` 与 2 个探针各 1 帧（约 1 次设备会话），用实测远场确认 §3.3 的输入不敏感结论，之后释放设备。
- **C. 换验证对象**：放弃 FourierGSNet 的实机验证，转为核查「测量几何（光瞳冲突 R=262 vs 约 235、曝光档位、目标尺寸可行性）」这一更基础的前置项，为后续算法留可用台架。
