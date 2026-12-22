---
name: ao-diffraction-efficiency
version: 0.1.0
description: "Diffraction-efficiency measurement and 'how much movable light did shaping move' verdicts on the AO-Shaping 2f system (Santec SLM + Daheng CCD): frozen windows, the three non-interchangeable denominators, capture/analysis/recompute tooling, the +1-vs-zero window overlap trap, and the exact numbers and gates of the 2026-11 batches. Use before designing or reporting any efficiency/probe capture, when reading an analysis_offaxis.json / measurements.csv, when a shaping-versus-blaze ratio is about to be quoted, or when consolidating these tools into src/ao_shaping/tools/slm/calibration/diffraction_efficiency."
---

# 衍射效率探测与「可搬光」判定
> 安装副本：源文件在 `libs/skills/ao-diffraction-efficiency/SKILL.md`，改内容先改源再同步到这里。

**目的**：把「SLM 相位能把多少光搬出零级」这件事测准、算清、说对。测准＝窗口采集前冻结；算清＝分子分母同一口径；说对＝不把不同分母的比值读成效率。

**依据**：`report/beam-shaping/logs/daily/` 下的主报告与专题报告、`data/debug/efficiency_match/**` 的登记产物、`src/ao_shaping/tools/slm/calibration/diffraction_efficiency/` 的代码。本文只给可直接照做的口径与命令，不复制报告正文。

**何时不要用**：只想知道「SLM 相位调制深度/灰度响应」时用 `measure`/`probe` 子命令的文档；只想给整形图案评均匀度时用多形状验收流程。本 skill 只管能量口径。

---

## 0. 硬性纪律（违反则结论作废）

1. **窗口在采集前冻结**：`r0`、`r1`、方框 `side`、目标中心偏移 `Δrc`、光栅周期、曝光、帧序列全部写进 `config.json`/预注册 JSON 后再采。事后选窗、事后改半径、事后放宽门禁，一律不算实测。
2. **不跨批相除**：`F0` 依赖曝光与图样，不同批次不能共用。11-23 批 `F0=649,699.25`，11-28 离轴批 `F0=336,358.86`——两者之比没有任何物理含义。
3. **暗减只有一种写法**：`np.clip(image - dark, 0.0, None)`，`dark` 取**同曝光**暗库均值。缺暗帧时不分析（不要当 0）。
4. **门禁只读不改**：`analysis_*.json` 里的 `gates` 与 `verdict` 是判定结果；未通过就是未通过，不重跑到达标。
5. **哈希与登记值**：`analysis_offaxis.json` 是唯一真源；任何重算都要逐项对账并在对不上时**退出码非 0**，不给「基本一致」留口子。
6. **措辞**：不说「零级排空」「能量转移成立」；说「零级窗内少了几成」「目标框内多了多少 counts」。
7. **硬件纪律**：占用 SLM／相机／激光前后按 `../../../docs/dev/hardware_discipline.md` 在回复中报告（`libs/skills/ao-optical-path-calibration/SKILL.md` §0 同源）。

---

## 1. 三种口径（分子分母不同，不得互相代入）

| 口径 | 分子 | 分母 | 用途 |
|---|---|---|---|
| `η`（主口径） | 闪耀级窗口暗减积分 `E_blaze` | 平相位零级窗 `F0` | 可转移能量份额 |
| 旧口径 `ratios` | 闪耀级窗口能量 | 闪耀帧三衍射级窗口之和 `S3` | 帧内能量分配，**仅诊断**；同一探针读数 39.78% vs 19.27%，虚高约 2 倍 |
| `PIB` | 目标方框内能量 | CCD 整帧能量 | 整形集中度，整帧口径 |

- `η_d = G1 / F0`（倾斜）与 `η_s = (S − S0) / F0`（整形）共用同一 `F0` 圆盘口径，是**唯一可直接相比**的一对。
- `PIB`、`η`、`ratios` 三者之间不得相除或互换。
- 圆盘口径、方框口径、可搬光口径**不互相代入**：`R` 用 `r=48 px` 圆盘，`M0` 用 `r1=60 px` 圆盘，`ΔS` 用 `side=61.2 px` 方框。

---

## 2. 记号与窗（只用这张表）

| 记号 | 怎么算 | 窗与圆心 | 帧数 |
|---|---|---|---|
| **F0** | 平相位帧零级窗暗减积分；所有占比的分母 | `r0 = 48 px` 圆盘，圆心＝该帧自身细化质心 | 6 帧（3 位置 × 2 轮） |
| **G0** | 整形帧**同一**零级窗暗减积分 | 同 `r0`，圆心＝该轮 `c_pass` | 4 帧 |
| **R** | 搬出零级量 `R = F0 − G0` | 两圆盘之差 | 由上两行 |
| **G1 / M0** | 闪耀帧 +1 级窗暗减积分（M0 即「可搬光」的经验值） | `r1 = 60 px` 圆盘，圆心＝`find_order_peaks` 的 +1 级峰 | 4 帧 |
| **S0** | 平相位帧在目标框内的暗减积分（背景参照） | `side = 61.2 px` 方框，中心＝`c_pass + Δrc` | 6 帧 |
| **S** | 整形帧同一目标框 | 同框同中心 | 4 帧 |
| **ΔS** | `S − S0`（目标框增量） | 同上 | 由上两行 |

本批冻结参数：`r0=48`、`r1=60`、`side=61.2`、`separation_seed_px=59.1`、`blaze.period_px=128`、`Δrc=[−236.3720427, 0]`、曝光 0.04 ms、面板 1200×1920。

派生比值一律写成「X 与 Y 之比」，并注明两者各自的窗：

```
R  / F0 = 50.21%     # 零级圆盘：搬出几成
ΔS / F0 = 30.68%     # 目标方框：落进几成（η_s）
M0 / F0 = 63.40%     # +1 级圆盘：倾斜搬走几成（η_d）
R  / M0 = 79.18%     # 两个不同圆盘的占比相除
```

---

## 3. 工具：一条命令拿到结构化数据

### 3.1 归拢后的入口（`tools/slm` 库）

```bash
# 结构化报告 + 图 3（实拍帧上的窗位置与数量）
python -m ao_shaping.tools.slm.calibration.diffraction_efficiency movable-light \
  --capture data/debug/efficiency_match/offaxis_20261128_capture_P32 \
  --analysis data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json \
  --out-dir data/diffraction_efficiency/movable_light \
  --figure-out data/diffraction_efficiency/movable_light/fig_moved_light_annotated.png
```

- 退出码契约：8 项聚合与 `analysis_offaxis.json` 逐项相等（相对容差 `1e-6`）且全部 check `ok` 才写图；任一项不符 → 打印差异、退出码 1、**不出图**（JSON 仍写，供诊断）。
- 库内 API（`src/ao_shaping/tools/slm/calibration/diffraction_efficiency/`）：

```python
from ao_shaping.tools.slm.calibration.diffraction_efficiency import (
    analyze_movable_light, read_capture,
)
report = analyze_movable_light(capture_dir, analysis_json)   # MovableLightReport
data = report.to_dict()      # schema "movable-light-report/v1"，可直接 json.dumps
report.f0, report.moved, report.r_over_m0, report.all_checks_ok
report.overlap.movable_light_upper_bound_valid               # R/干净窗 ≤ 1？
```

- `to_dict()` 的键：`schema`、`capture_dir`、`analysis_json`、`windows{r0_px,r1_px,side_px}`、`aggregates{f0,g0,moved,s0,s,delta_s,m0,r_over_f0,ds_over_f0,m0_over_f0,r_over_m0,ds_over_m0}`、`window_overlap{...}`、`frames[...]`、`checks[{name,recomputed,registered,ok}]`、`verdict{all_checks_ok, movable_light_upper_bound_valid}`。
- 同一批还有三个子命令用于相位深度本身（非可搬光）：`simulate`（数字孪生）、`measure`（需光路标定 `.npz`）、`probe`（单点粗测，无需标定）。

### 3.2 一次性脚本（历史证据链，未迁移）

| 脚本 | 作用 | 说明 |
|---|---|---|
| `scripts/slm/efficiency_match_capture_20261123.py` | 采集 16 帧矩阵（平/闪耀/整形/暗，交错，两轮） | `--execute` 才碰设备；默认只出计划 |
| `scripts/slm/efficiency_match_analyze_20261123.py` | 冻结 v1 光度学 + 判定 + 报告渲染 | 登记值就是它算的；**不要改** |
| `scripts/slm/efficiency_match_offaxis_analyze_20261127.py` | v2 离轴分析入口（预注册门禁、bootstrap） | 产物 `analysis_offaxis.json` |
| `scripts/slm/efficiency_match_offaxis_prepare_20261127.py` | 预注册与冻结配置的准备 | 采集前跑 |
| `scripts/slm/efficiency_match_overlap_recompute_20261130.py` | 旧 `analysis.json` 的同口径复算 + 窗口交叠表 | `--self-test` 离线自检 |

复算证据链：

```bash
python scripts/slm/efficiency_match_overlap_recompute_20261130.py --self-test
python scripts/slm/efficiency_match_overlap_recompute_20261130.py \
  --dir data/debug/efficiency_match/20261123_050735Z \
  --dir data/debug/efficiency_match/20261127_effmatch_unified_0p04 \
  --out-dir tmp/overlap_recompute
```

---

## 4. 已登记实测（2026-11）

### 4.1 单点探针（相位深度口径，2026-11-23 12:53）

条件：周期 16 px、x 轴、灰度深度 993、级次间距 471 px、有效曝光 0.02 ms、闪耀级 `minus_one`。

| 量 | 值 |
|---|---|
| `F0` | 16,349.7 counts |
| `E_blaze` | 3,151.3 counts |
| `η = E_blaze / F0` | **19.27%** |
| 零级残余 / `F0` | 29.18% |
| 三窗之外 / `F0` | 51.54% |
| 旧口径 `ratios` | 39.78%（虚高约 2 倍，**不用它**） |

### 4.2 效率匹配批（2026-11-23，`20261123_050735Z`）

`F0 = 649,699.25`、`G0 = 354,808.98`、`η_d = G1/F0 = 54.21%`。曝光与图样与 11-28 批不同，**禁止与 4.3 相除**。

### 4.3 离轴 P=32 批（2026-11-28，`offaxis_20261128_capture_P32`，0.04 ms）

| 量 | 值（counts） |
|---|---|
| `F0`（6 帧） | 336,358.86（sd 10,340.77） |
| `G0`（4 帧） | 167,488.97 |
| `R = F0 − G0` | 168,869.90（50.21% `F0`） |
| `S0`（目标框，6 帧） | 2,542.54（0.756% `F0`） |
| `S`（4 帧） | 105,741.53 |
| `ΔS` | 103,198.99（30.68% `F0`，`η_s = 0.3068`） |
| `M0 = G1`（4 帧） | 213,265.06（63.40% `F0`，`η_d = 0.6340`） |

派生：`R/M0 = 79.18%`、`ΔS/M0 = 48.39%`、`S/S0 = 41.59`。

`r1` 敏感性：`r1 = 60/80/100 px` → `R/M0 = 79.18% / 58.30% / 55.65%`。报 79.18% 必须同时报 `r1`。

**判定**：`verdict = undeterminable`。门禁 `s0_background` 未通过（`S0/F0 = 0.756% > 0.5%`）——背景经查为传感器 DC/噪声底（离轴窗像素残差 `std ≈ 1 count`、空间均匀），不是真实杂光；但门禁不放宽、不登记为合格效率。`η_s` 对 `S0` 的敏感性：30.1%–31.1%。

---

## 5. 关键坑：+1 级窗与零级窗几何相交

`separation_seed_px = 59.1` 只把 +1 级峰推开约 59 px，而 `r0 + r1 = 108 px`，两窗在实拍帧上**相交**：

| 量 | 值 |
|---|---|
| +1 级峰到零级窗圆心 | 58.75–60.95 px（< 108 px） |
| `G1` 窗内落在零级盘内的通量 | 42.89%（4 帧均值 91,423.20 counts） |
| 闪耀帧零级窗残余 | 48.68%–53.04% `F0`（均值 51.24%） |
| 干净 +1 窗上限（交叠区全归零级） | 121,841.86（36.22% `F0`） |
| `R / 干净窗` | 138.60%（> 100%） |

**推论（必须同时说）**：本批 128 px 周期闪耀**不是**「能搬走的光」的上界——整形从零级窗搬走的比它搬进干净 +1 窗的还多。因此 `R/M0 = 79.18%` 只能读作「`R` 与这套 128 px 周期闪耀 `+1` 窗读数之比」，**不能**读成「可搬光里搬走的比例」。

**要做成原题**，两条路（都要在采集前预注册）：

1. 重采与目标位移匹配的闪耀：`Δrc = −236.37 px`，按 `59.1 px ↔ 128 px` 比例，周期取约 **32 px**；并保证分离 `≥ r0 + r1 + 余量`。
2. 或把 `M0` 重定义为「`r1` 盘去掉 `r0` 盘」的环形窗，用面积口径 `clean_cap_multiplier = 1 − overlap_frac` 给上界。

**适用面**：同一冻结窗口组自 2026-11-23 起沿用，`20261123_050735Z`、`20261127_effmatch_unified_0p04` 的 `η_d` 也需按同一交叠判读复核（复核用 §3.2 的 `overlap_recompute`）。

诊断输出：`movable-light` 写的 `window_overlap` 聚合段与逐帧 `frames[]`（每帧带 `plus1_inside_zero_disk`）；旧的对应产物是 `figures/fig_moved_light_annotated_20261128.diagnostics.json`（历史只读，`analysis_offaxis.json` 本身没有登记 `window_overlap`）。

---

## 6. 照做流程

| 步 | 做什么 | 产物 / 检查 |
|---|---|---|
| 1 | 写预注册：窗（`r0/r1/side`）、`Δrc`、周期、曝光、帧序列、门禁阈值 | `../../../docs/dev/efficiency_match_offaxis_prereg_*.md` + JSON |
| 2 | 暗库：同曝光、同增益，单独采 | 采集目录内暗帧；缺了就不分析 |
| 3 | 采集（`--execute`） | 16 帧矩阵 + `journal.jsonl` + `config.json` + `hashes.json` |
| 4 | 正式分析（offaxis v2） | `analysis_offaxis.json`（唯一真源：`passes`、`gates`、`verdict`） |
| 5 | 同口径复算 | `overlap_recompute` 差为 0 才算可用 |
| 6 | 出图 / 结构化数据 | `movable-light`（8 项 check 全 `ok`，退出码 0） |
| 7 | 报告 | 数值 + 窗几何 + 门禁状态 + 口径边界，四样一起写 |
| 8 | 发布报告页面 | `python scripts/report/render_report_artifact.py <报告>.md` → `publish_artifact({"file_path": ...})`；发布后核对页面上 §1 口径表与门禁状态原样呈现，且未内联的图都有原因 |

**采集参数（离轴 P=32 批）**：`--exposure-ms 0.04`、`--blaze-period-px 128`、`--blaze-axis 1`、两轮 ABBA、帧间 `cooldown ≥ 20 s`、`--saturation-fraction` 只记录不中断。

---

## 7. 汇报口径对照表

| 想说的话 | 能说吗 | 应写成 |
|---|---|---|
| 「整形效率 30.68%」 | 能（附门禁） | `η_s = ΔS/F0 = 30.68%`，并注明 `s0_background` 未通过、`verdict=undeterminable` |
| 「零级被搬走 50.21%」 | 能 | `R/F0 = 50.21%`，圆盘口径，不等于任何效率 |
| 「倾斜效率 63.40%」 | 能 | `η_d = M0/F0`，并注明 +1 窗与零级窗相交、交叠 42.89% |
| 「可搬光搬走 79.18%」 | **不能** | 改写成「`R` 与 128 px 周期闪耀 `+1` 窗读数之比 79.18%；该窗非可搬光上界（干净上限 36.22% `F0`）」 |
| 「跨批一致」 | **不能** | 两批 `F0` 不同曝光/图样，只能各自成表 |
| 「旧口径 39.78%」 | 不能当效率 | 只能作帧内分配诊断 |

---

## 8. 自检清单（交付前逐条打勾）

- [ ] 窗几何与 `Δrc` 能在 `config.json`/预注册里找到，且早于采集时间戳
- [ ] 暗帧与信号帧同曝光
- [ ] 8 项聚合与 `analysis_offaxis.json` 逐项相等（`1e-6`），命令退出码 0
- [ ] 报了 `r1` 与窗口半径敏感性（60/80/100 px）
- [ ] 报了 `window_overlap`（含 `movable_light_upper_bound_valid`）
- [ ] 门禁状态原样照抄，未通过的写在结论里
- [ ] 没有把 `R/M0`、`PIB`、`ratios` 读成效率
- [ ] 设备占用与释放已在回复中报告（若本轮碰过硬件）
- [ ] 报告已渲染为页面并发布；页面上的口径对照表与门禁状态与 `analysis_offaxis.json` 一致（页面替代不了 JSON）

## 参考

- 主报告：`../../../../../../report/beam-shaping/logs/daily/energy_utilization_20261126.md`（§1 口径、§2 探针、§12 离轴判定）
- 专题：`../../../../../../report/beam-shaping/logs/daily/movable_light_20261128.md`（可搬光口径与图 1–3）
- 预注册：`../../../../../../report/beam-shaping/logs/daily/next_experiment_plan_20261203.md` §2.1 T-B（transfer 科学验收）、`../../../docs/dev/efficiency_match_offaxis_prereg_20261127.md`
- 代码：`src/ao_shaping/tools/slm/calibration/diffraction_efficiency/{capture,movable_light,movable_light_figures,core,measure,probe,simulate,artifacts}.py`
- 当日记录：`../../../docs/dev/agent_notes_20261123.md`、`../../../docs/dev/agent_notes_20261128.md`（E 线：窗口交叠的发现与量化）
