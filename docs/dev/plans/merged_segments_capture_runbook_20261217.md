# 连续窗口四段采集合并运行手册（2026-12-17）

> **用途**：把三段设备实验合并成一次连续窗口，由一名编排脚本按固定段序串行执行，逐段前置守卫、人工门阻塞等待操作员、任一失败即整轮停止并释放设备。
> **设备声明**：撰写与预演阶段**未打开** SLM、CCD、激光，未取 `bench.lock`。真实采集须另经用户放行，并按 `docs/dev/hardware_discipline.md` 在开始与结束时报告设备占用与释放。
> **编排脚本**：`scripts/slm/merged_segments_capture_20261217.py`（只做编排，不重写任何冻结判据；每段仍由各自的冻结脚本执行与控制门禁）。

## 1. 段序与依据

段序按「减少光路切换」排序，只读材料放最前、相位盘改动最小的放最后：

| 序 | 段 | 委托脚本 | 曝光 | 预注册依据 | 前置人工门 |
|---|---|---|---|---|---|
| 1 | 零级抑制同曝光配对（#268） | `scripts/slm/zero_order_suppression_pair_20261215.py` | 1.2 ms | `docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md` | 是 |
| 2 | 光瞳门控采集（本轮 star/cross × 8 幅度 = 16 帧，annular 已排除并登记原因） | `scripts/slm/pupil_gate_capture_20261211.py` | 由本段平场阶梯定档（不冻结数值） | `docs/dev/plans/pupil_gate_capture_runbook_20261211.md` | 是 |
| 3 | 倾斜 / 离焦零级探测补采（#247） | `scripts/slm/issue247_capture_tilt_20261117.py` | 0.03 ms | `docs/dev/plans/issue247_tilt_defocus_recapture_prereg_20261217.md` | 是 |

**已剔除段**：光瞳中心刀口复测（#267 r2）。该 issue 的唯一一次冻结重采已于 2026-12-16 执行并判 `DESIGN_GATE_FAILED_V3`，报告写明不重采、不补采；新一轮刀口须先有 v4 离线预注册并经批准。编排脚本在计划里把它登记为 `excluded`，不打开任何设备。

**未并入本轮的段**：闭环可微优化三路对照（P4）与曝光标定（P5）。二者需要在新的几何下先确定三路线相位盘清单并完成离线预注册；该清单在预注册冻结前不进入本轮连续窗口。

## 2. 每段观测量与门禁

### 2.1 段 1：零级抑制同曝光配对

| 项 | 值 |
|---|---|
| 相位盘 | 四块冻结盘，只校验 SHA-256，不生成新盘 |
| 采集序列 | 两法同序列交替配对，偶数重复先 net_tto 后 transfer，奇数重复反之 |
| 指标口径 | 未扣台基、未扣零级的 `ee_roi`、`core_cv`、`target_pearson` |
| 饱和门 | 饱和像素（≥4095）= 0，出现即停止 |
| 曝光 | 1.2 ms，真传相机并读回核对，不一致即停止 |
| 输出 | 本轮根目录下 `1_s2_zero_order_pair/` |

冻结判据与阈值一律以预注册文档为准，本手册不复述、不放宽。

### 2.2 段 2：光瞳门控采集

**本轮形状范围**：只执行 `star`、`cross` 两个形状（各 8 个幅度，共 16 帧）。`annular` 本轮不执行，已在 manifest 的 `excluded` 字段登记原因（缺冻结种子与留出登记，硬加会让门限变成未预注册的比较基准），后续单独预注册后另补。形状集合是采集覆盖面，不是判据，本轮未改动任何判据数值。

| 门禁 | 要求 | 失败动作 |
|---|---|---|
| G1 | 光路标定六步与 `optical_path_record.json` 当日重做 | 缺失则拒绝该段 |
| G2 | 中心与两轴半径以窗口③ 权威几何为准（顶层四键，偏差 > 2 px 即停止） | 缺字段或偏差超限即停 |
| G3 | 同曝光暗场 ≥ 20 帧 | 缺失则拒绝净能量判读 |
| G4 | 参考质心漂移 ≤ 1.0 px | 超限即停止该段 |
| G5 | 每形状前后各 1 帧参考平场 | 缺失则该形状判不可判定 |
| G6 | 曝光由本段平场阶梯定档（饱和 = 0 硬约束） | 阶梯未覆盖饱和或无可用档即停 |

**段内曝光口径**：本段不冻结曝光数值。脚本按阶梯 0.05 / 0.1 / 0.2 / 0.5 / 1.0 ms 的平场读数（`--exposure-flats-json`）定档：先剔除出现饱和的档位，再在目标峰值窗口内取最低档；没有档位落在窗口内时按 `UTILITY_FALLBACK` 取可用档并在 manifest 中标明。阶梯必须覆盖到出现饱和的档位，否则脚本报错停止。其它段使用的 0.03 ms（倾斜/离焦段冻结值）与 1.2 ms（零级配对段冻结值）与本段无关，不得挪用。

**G1 与 G4 无法在预演阶段满足**：预演不带当日光路标定文件，也不带参考质心漂移实测值，因此光瞳门控段的预演门禁汇总必然是 `all_passed=False`（未通过项为 G1、G4），退出码 2，这是预期行为，不是脚本缺陷。真实窗口开始前必须先完成当日光路标定六步（产出 `optical_path_record.json`）与参考漂移测量，再把两件证据传给该段，否则该段会按门禁拒绝执行。

**G2 的实测值格式**：该段读取的光瞳重测 JSON 需要顶层 `center_x`、`center_y`、`radius_x_px`、`radius_y_px` 四个键。中心与两轴半径一律来自窗口③ 权威几何（`axes.x/y.centre_px`、`axes.x/y.radius_px`），本轮实测为 中心 (1200.0, 825.0)、x 轴半径 240 px、y 轴半径 225 px；不得使用面板居中假设，也不得把单一半径套到两轴。窗口③ 的几何证据文件把数值放在 `verdict` 子对象里（`verdict.scan_centre_panel_px`、`verdict.radius_px`），与 G2 要求的顶层结构不同；直接把该文件当 G2 证据上传会被判为缺字段。真实窗口前按上述四键填值，并同时给出 `pupil_geometry_source` 与 `pupil_geometry_sha256` 说明数值来自哪个证据文件。旧候选值 262 px @ (1050.0, 712.5) 已废弃，不得使用。

### 2.3 段 3：倾斜 / 离焦补采

| 项 | 值 |
|---|---|
| 序列 | 平场 → 倾斜 → 平场 → … 回文交错，13 个相位，每相位 5 帧重复 |
| 曝光 | 0.03 ms，真传相机并读回核对 |
| 倾斜周期 | 128 px（面板） |
| 离焦幅度 | ±2π rad |
| 饱和门 | 饱和像素（≥4095）= 0 |
| 输出 | 本轮根目录下 `3_s5_tilt_defocus_recapture/` |

本段只补采数据，不写入几何，不做离焦不对称归因。

## 3. 操作员步骤（必须逐条执行）

真实窗口由现场操作员（用户本人）按下列顺序操作。每个含人工门的段开始前，编排脚本打印指令并**阻塞等待操作员回车确认**；在超时时间内无人确认即整轮中止并释放设备，脚本不会自动继续，也不会替操作员判断光路是否就绪。

### 3.0 开窗准备（进入第一段之前）

1. 确认无他人 `bench.lock` 持有（`data/debug/` 下的锁文件应无人占用）。
2. 确认 SLM 编号 1、波长 1064 nm、面板 1920 × 1200 已就位，相位盘目录可读。
3. 确认相机为大恒相机，序列号与网络地址与本轮设备锚点一致，且未被其他程序占用。
4. 确认激光处于关闭状态，输出快门关闭。
5. 完成设备自检并写自检证据 JSON（路径传给 `--preflight-json`）。编排脚本在每段开始前逐项核对，任一字段缺失或不合规即整轮中止，不重试、不绕过。`--preflight-json` 的结构如下：

```json
{
  "segments": {
    "s2_zero_order_pair": {
      "camera_sn": "<设备序列号>",
      "camera_ip": "169.254.220.100",
      "slm_open_ok": true,
      "saturation_pixels": 0,
      "dark_frame_count": 1,
      "exposure_ms": 1.2,
      "panel_gate_ok": true
    },
    "s3_pupil_gate_capture": {
      "camera_sn": "<设备序列号>",
      "camera_ip": "169.254.220.100",
      "slm_open_ok": true,
      "saturation_pixels": 0,
      "dark_frame_count": 20,
      "exposure_ms": 0.1,
      "exposure_from_flats": {"verdict": "TARGET_WINDOW", "selected_ms": 0.1},
      "panel_gate_ok": true,
      "center_x": 1200.0,
      "center_y": 825.0,
      "radius_x_px": 240.0,
      "radius_y_px": 225.0,
      "pupil_geometry_source": "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json",
      "pupil_geometry_sha256": "<窗口③ 证据文件当前 SHA-256>"
    },
    "s5_tilt_defocus_recapture": {
      "camera_sn": "<设备序列号>",
      "camera_ip": "169.254.220.100",
      "slm_open_ok": true,
      "saturation_pixels": 0,
      "dark_frame_count": 1,
      "exposure_ms": 0.03,
      "panel_gate_ok": true
    }
  }
}
```

字段口径：相机序列号与地址必须和设备锚点一致；`slm_open_ok` 为 SLM 打开自检（返回 −10002 时为 `false`）；`saturation_pixels` 为同曝光暗场与参考帧中 ≥4095 的像素数；`dark_frame_count` 为该段同曝光暗场帧数；`exposure_ms` 为相机读回值；`panel_gate_ok` 为光瞳中心与面板门禁结果。

光瞳门控段的额外口径（三项，缺一即停）：

- **几何两轴**：必须给顶层 `center_x`、`center_y`、`radius_x_px`、`radius_y_px` 四个键，不得只给单一 `radius_px`。编排脚本按窗口③ 权威几何核对，四项任一偏差超过 2 px 即停止。
- **几何来源**：`pupil_geometry_source` 必须指向窗口③ 证据文件（脚本按解析后的绝对路径比对），`pupil_geometry_sha256` 必须与该文件当前哈希一致；两者不一致即停，防止手抄数值或改动后未重标。
- **曝光定档**：`exposure_ms` 必须等于本段平场阶梯定出的 `exposure_from_flats.selected_ms`，且 `verdict` 为 `TARGET_WINDOW` 或 `UTILITY_FALLBACK`。门控段不冻结曝光值，硬约束只有饱和 = 0 与阶梯规则本身。

### 3.0.1 自检证据模板（先落模板，后写实测）

自检证据不手写。模板由脚本生成，几何与设备锚点按权威值预填，现场实测字段一律留占位符 `__FILL_ME__`：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --emit-preflight-template data\debug\merged_segments_capture\preflight_template.json
```

模板顶部带 `"template": true` 与一句「未经验证不得直接用于 `--live`」的说明。规则：

- **几何可以预填**：`center_x`/`center_y`/`radius_x_px`/`radius_y_px`、`pupil_geometry_source`、`pupil_geometry_sha256` 来自窗口③ 权威文件，是已有权威值，不是临场产生。
- **实测字段必须现场产生**：`slm_open_ok`/`slm_open_readback`、`saturation_pixels`、`dark_frame_count`、`exposure_ms`/`exposure_ms_readback`、`panel_gate_ok`、`reference_centroid_drift_px`，以及门控段的 `exposure_from_flats`（`verdict`、`selected_ms` 与平场读数文件名）。
- **只许脚本写入**：现场用脚本把实测读数写进这份文件并清掉 `template` 标记，人工不得编辑数值，避免手抄。
- **`--live` 拒绝模板**：自检证据的 `template` 仍为 `true` 时，编排脚本直接中止并报「自检证据仍是模板」，不取锁、不跑任何一段。

### 3.0.1.1 当日光路记录（G1）填写参照

`optical_path_record.json` 的字段、单位、合格区间与 2 px 光瞳容限见
[merged_segments_capture_g1_optical_path_record_template_20261218.md](merged_segments_capture_g1_optical_path_record_template_20261218.md)。

- 那份文件只是**填写参照**，不是现场证据，**不得作为 `--live` 的输入文件**，也不得把它的路径传给 `--optical-path-record`。
- 当日正式记录必须由当日实测生成，`date` 等于采集当日；门禁 G1 只认 `date`，旧日期、占位符或缺失一律 FAIL。
- 光瞳中心与两轴半径按该文件给出的 G2 结构另放一份当日重测文件，四项相对 `(1200.0, 825.0)`、`240.0`、`225.0` 的偏差均须 ≤ 2 px。

### 3.0.2 G2 证据格式：最小合法示例与反例

最小合法示例（门控段自检条目，只列 G2 相关键；其余自检字段照模板填）：

```json
{
  "segments": {
    "s3_pupil_gate_capture": {
      "center_x": 1200.0,
      "center_y": 825.0,
      "radius_x_px": 240.0,
      "radius_y_px": 225.0,
      "pupil_geometry_source": "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json",
      "pupil_geometry_sha256": "96f1997817cb50753c90ba18d98c53cdf7af23b88d7d5eefb009b4f64b27941b"
    }
  }
}
```

反例（被拒）：把窗口③ 证据文件的 `verdict` 子对象原样搬来做顶层结构，四键不在顶层。

```json
{
  "segments": {
    "s3_pupil_gate_capture": {
      "verdict": {
        "scan_centre_panel_px": [1200.0, 825.0],
        "radius_px": 225.0
      }
    }
  }
}
```

上述反例会被判「缺少当日光瞳两轴证据：需要顶层 center_x/center_y/radius_x_px/radius_y_px」，本段不执行。同理，只给单一 `radius_px` 也不再接受：两轴必须分开给。

**编排层不预设曝光值**：合并编排的 `plan.json` 里门控段是 `"exposure_ms": null` 配 `"exposure_rule": "from_segment_flats"`，表示曝光在段内由本段平场读数决定。段脚本单独预演时打印的 `0.1 ms` 只是它拿不到平场读数据时使用的回退值，用来演示定档路径，不是预注册值、也不是现场将用的值。现场实际曝光以平场阶梯定档写进 manifest 的 `exposure.selection` 为准。

### 3.1 第一段人工门（零级抑制同曝光配对）

1. 按该段预注册把四块冻结相位盘准备到位，核对 SHA-256 与预注册一致。
2. 打开激光、打开快门，按预注册曝光就位。
3. 观察相机画面，确认平场光斑清晰、无饱和。
4. 回到编排脚本终端，按回车确认。

### 3.2 第二段人工门（光瞳门控采集）

1. 当日光路标定六步已完成，`optical_path_record.json` 已生成。
2. 当日光瞳中心与两轴半径已重测，并按 §2.2 的四个顶层键填好该段自检证据；数值必须来自窗口③ 权威几何，不得手抄。
3. **本段平场阶梯已采完**：在预注册阶梯 0.05 / 0.1 / 0.2 / 0.5 / 1.0 ms 上各采一帧平场，写 `exposure_flats_q6.json`（`flat_peaks`、`flat_saturation_pixels`，键为档位毫秒）。阶梯必须覆盖到出现饱和的档位，否则定档函数直接报错；定档取饱和 = 0 的档位中落在目标峰值窗口的最低档。
4. 同曝光暗场已采 ≥ 20 帧，参考质心漂移已测得且 ≤ 1.0 px。
5. 确认光路无遮挡物，相位盘目录可读。
6. 回车确认。编排脚本会把本项确认的时间戳与六条确认内容写进 `gate_log.json`。

### 3.3 第三段人工门（倾斜 / 离焦补采）

1. 确认刀片与遮挡物已完全移出光路。
2. 确认 SLM 相位盘切换到本段序列所需的平场口径。
3. 回车确认。

### 3.4 人工门记录与段间等待

每一段的人工门都不只等一次回车，还要在日志里留下可核查的记录：

- `wait_log.json`：每次等待一行，含**等待原因**（`reason`，写明是哪一段、确认几项）、**实际等待时长**（`elapsed_s`，第一段为 0，其余段为上一段结束到本段确认之间的真实秒数）、下限（`min_required_s`，200 s）与记录时刻。
- `gate_log.json`：每段人工门一行，含 `segment`、`operator_confirmed_utc`（操作员确认的时间戳）与 `confirmed_items`（该段必须确认的条目原文）。超时未确认不会写这一行，改为整轮中止并写 `device_release.json`。

**段间 SLM 打开间隔 ≥ 200 s 的等待原因**：同一台 SLM 在短时间内反复打开关闭会带来热漂移与器件风险，本轮把两次打开之间的最小间隔定为 200 s，作为硬件约束。按当前段序（段 1 约 40 分钟、段 2 约 90 分钟、段 3 约 25 分钟）相邻两段的间隔天然远超 200 s，因此正常流程只记录实际间隔、不做额外等待；编排脚本会核对实际间隔，若短于 200 s 就按失败即停中止，不允许人为压缩间隔。若现场需要别的等待理由（例如等环境温度稳定），同样把理由写进本节的清单并在 `wait_log.json` 中记录，不得无记录地等待。

### 3.5 收尾

1. 整轮结束（成功或中止）后，脚本写 `device_release.json`，记录锁路径、锁是否释放、中止原因与释放时刻。
2. 操作员关闭激光、关闭快门，并在回复中报告设备已释放。
3. 核对本轮根目录下各段子目录的清单与日志，确认没有丢帧、没有饱和帧残留判读。

## 4. 失败即停规则

下列任一情形出现，整轮立即停止，不再执行后续段，释放设备并记录失败点；不重试、不降曝光、不绕过守卫：

- 设备自检失败：相机枚举序列号与锚点不一致、相机缺失、SLM 打开返回 −10002。
- 任一段的前置守卫失败（相位盘 SHA 不符、输出目录非空、光瞳中心与面板门禁不过、曝光读回不一致）。
- 任一段出现饱和像素（≥4095）。
- 人工门在超时时间内未获操作员确认。
- 段执行进程非零退出或超时。

冻结协议自身在当前条件下无法执行（例如某项门禁所依赖的当日证据缺失）时，脚本按门禁拒绝该段，不在本轮放宽判据去迁就现场条件。

## 5. 预演与真实采集的命令

预演（不打开任何设备，走遍调度与守卫分支并打印计划）：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --dry-run
```

预演会在 `data/debug/merged_segments_capture/<时间戳>/plan.json` 写出本轮计划，包含段序、每段命令行参数、曝光、预注册路径、守卫清单、几何哈希、四块冻结相位盘校验结果与被剔除段的登记。计划里的 `mode` 为 `dry-run`。

真实连续窗口（需用户放行后执行）：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --live
```

真实窗口额外参数：

| 参数 | 默认 | 含义 |
|---|---|---|
| `--out-root` | 新建时间戳目录 | 本轮输出根目录 |
| `--wait-until-idle` | 900 s | 等设备空闲（取锁超时） |
| `--post-acquire-delay-s` | 0 s | 持锁后空等，用于让前一轮设备收尾 |
| `--operator-timeout-s` | 600 s | 单个段开始前的人工门等待超时 |
| `--segment-timeout-s` | 21600 s | 单段执行超时 |
| `--preflight-json` | 无 | 设备自检证据，**真实窗口必需**；预演不要求 |
| `--exposure-flats-json` | `<out-root>/exposure_flats_q6.json` | 门控段本段平场阶梯读数（`flat_peaks` / `flat_saturation_pixels`） |
| `--exposure-fallback-ms` | 0.2 | 门控段没有平场读数时的回退曝光；真实窗口必须给读数，回退值会在 manifest 中记为未定档 |

## 6. 产物清单

本轮根目录下：

| 文件 | 内容 |
|---|---|
| `plan.json` | 本轮计划（段序、参数、守卫、几何与相位盘校验） |
| `wait_log.json` | 段间与人工门等待记录（等待原因、实际时长、下限） |
| `gate_log.json` | 每段人工门确认时间戳与确认条目 |
| `device_release.json` | 锁路径、锁是否释放、中止原因、等待记录、释放时刻 |
| `1_s2_zero_order_pair/` | 段 1 的原始数据、清单与 `capture.log` |
| `2_s3_pupil_gate_capture/` | 段 2 的原始数据、清单与 `capture.log` |
| `3_s5_tilt_defocus_recapture/` | 段 3 的原始数据、清单与 `capture.log` |

所有物理设备产生的原始数据落 `data/debug/` 下，不回写历史报告，不修改预注册阈值。
