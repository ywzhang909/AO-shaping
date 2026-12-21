# 连续采集现场动作清单（可直接照做）

> **用途**：真实连续窗口开窗时按序号逐条执行，每项都有产出文件名、判定条件与失败即停后果，执行时不需再查别的文档。
> **前提**：本清单只是待办，不代表已放行；放行由用户另行决定。设备未打开前不得执行本清单中任何采集动作。
> **依据**：段序、判据与失败即停规则见 [merged_segments_capture_runbook_20261217.md](merged_segments_capture_runbook_20261217.md)；G1 填写参照见 [merged_segments_capture_g1_optical_path_record_template_20261218.md](merged_segments_capture_g1_optical_path_record_template_20261218.md)；四块冻结相位盘按预注册原路径补回，见 [merged_segments_capture_plate_restore_record_20261218.md](merged_segments_capture_plate_restore_record_20261218.md)。

## 0. 开窗前离线自检（不打开设备、不取锁）

在仓库根目录执行：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --onsite-check
```

逐项打印离线检查结果，全 PASS 时退出码 0，任一 FAIL 退出码 1。当前预期结果（2026-12-18 实测）：

| 检查项 | 判定条件 | 当前结果 |
|---|---|---|
| `zero_order_plates` | 四块冻结相位盘存在且 SHA-256 与预注册 §1.3 一致 | PASS（四盘已补回，SHA 逐位一致） |
| `geometry_source_sha256` | 窗口③ 权威几何文件哈希 = `96f1997817cb…27941b` | PASS |
| `geometry_structure` | 中心与两轴半径四键齐全且为正 | PASS，中心 `(1200.0, 825.0)`、Rx `240.0`、Ry `225.0` |
| `preflight_evidence` | 自检证据不是模板且无占位符 | 未给 `--preflight-json` 时为 SKIP（不算失败） |
| `excluded_list` | 段 1 登记 excluded 且有原因；`annular` 登记排除且有原因；执行形状 `star`/`cross` | PASS |
| `segment_spacing` | SLM 打开间隔下限 ≥ 200 s、等待上限 ≥ 60 s、段后延迟 ≥ 0、段超时 > 0 | PASS |

失败即停：任一项 FAIL 时不进入真实窗口，先修到全 PASS。

可选：把结果留档

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --onsite-check --onsite-check-out data\debug\merged_segments_capture\onsite_check.json
```

## 1. 现场动作（按序号执行）

| 序 | 现场动作 | 产出文件 | 判定条件 | 失败即停后果 |
|---|---|---|---|---|
| 1 | 生成自检证据模板 | `data/debug/merged_segments_capture/preflight_template.json` | 顶层 `template` 为 `true`；实测字段全为 `__FILL_ME__`；几何四键已按窗口③ 预填 | 模板未生成或几何未预填：后续无处写实测值，本窗口中止 |
| 2 | 完成当日光路标定六步并写当日记录 | 本轮输出目录下 `optical_path_record.json` | `date` 等于采集当日；`schema` 为 `ao-optical-path-record/v1`；`probe_status = ok`；`exposure_check.saturated = false`；字段与单位按填写参照 | 缺 `date`、旧日期、占位符或 `probe_status` 非 `ok`：G1 FAIL，门控段被拒，整轮中止 |
| 3 | 当日光瞳中心与两轴半径重测 | 本轮输出目录下 `pupil_remeasure.json`（结构见第 2 节） | 中心与窗口③ 的 `(1200.0, 825.0)`、`radius_x_px 240.0`、`radius_y_px 225.0` 四项偏差均 ≤ 2 px；`pupil_geometry_sha256` 与权威文件当前哈希一致 | 任一偏差 > 2 px 或缺字段：G2 FAIL，该段判停并重测 |
| 4 | 设备自检：相机枚举、SLM 内存模式打开、面板门禁 | 写进模板的 `camera_sn`、`camera_ip`、`slm_open_ok`、`slm_open_readback`、`panel_gate_ok` | 相机序列号与地址与设备锚点一致；SLM 打开不返回 `-10002`；面板门禁 `true` | 序列号/地址不符、打开失败或面板未调制：整轮中止，不取锁 |
| 5 | 段 2 平场阶梯：0.05 / 0.1 / 0.2 / 0.5 / 1.0 ms 各采一帧平场 | `<本轮>/exposure_flats_q6.json` | 五档齐全；`flat_peaks`、`flat_saturation_pixels` 的键为档位毫秒；阶梯必须覆盖到出现饱和的档位 | 缺档或全程无饱和：定档报错，门控段被拒 |
| 6 | 段 2 曝光定档 | 同上文件，定档结果写入门控段 manifest 的 `exposure.selection` | 饱和像素 = 0 为硬约束；在峰值落在 `[1000, 3600]` counts 的档位里取**最低档**（`TARGET_WINDOW`）；无档位落在窗口内时取可用档并标 `UTILITY_FALLBACK` | 无可用档：`UTILITY_FALLBACK` 仍可执行但须在 manifest 标明；定档报错即该段判停 |
| 7 | 段 2 同曝光暗场采集 | 段 2 子目录下暗场帧与 `manifest.json` | 暗场 ≥ 20 帧；饱和像素（≥4095）= 0 | 暗场 < 20 帧或出现饱和：G3/饱和门 FAIL，该段判停，净能量判读无效 |
| 8 | 参考质心漂移测量 | 写进模板的 `reference_centroid_drift_px` 与测量帧 | 漂移 ≤ 1.0 px | 超 1.0 px 或未测：G4 FAIL，该段判停 |
| 9 | 每形状采集前后各 1 帧参考平场 | 段 2 子目录下平场帧 | 每形状前后各 1 帧齐全 | 缺帧：该形状判不可判定 |
| 10 | 由脚本把第 4–9 步实测值写入模板并清掉 `template` 标记 | 正式自检证据，如 `<本轮>/preflight.json` | 文件内无 `__FILL_ME__`，`template` 键已清除；人工未手改任何数值 | 仍是模板或残留占位符：`--live` 直接拒绝，不取锁、不跑段 |
| 11 | 写入正式证据后重跑离线自检 | `--onsite-check --preflight-json <本轮>/preflight.json` 输出 | `preflight_evidence` 为 PASS | FAIL：不进真实采集 |
| 12 | 预演复核 | `<本轮>/plan.json` | 门控段 `exposure_ms` 为 `null`、`exposure_rule` 为 `from_segment_flats`；几何为 `(1200.0, 825.0)`、Rx `240.0`、Ry `225.0` | 与上述不一致：配置被误改，停止排查 |
| 13 | 真实采集 | `<本轮>/plan.json`、`wait_log.json`、`gate_log.json`、`device_release.json`、各段子目录 | 逐段人工门有确认时间戳与条目；段间 SLM 打开间隔 ≥ 200 s；`device_release.json` 记录锁已释放 | 任一段前置守卫失败、饱和像素非 0、人工门超时、子进程非零退出或超时：整轮立即停止并释放设备，不重试、不降曝光、不绕过守卫 |

## 2. 证据文件格式

当日光瞳重测文件（第 3 步产出，四项相对窗口③ 的偏差均须 ≤ 2 px）：

```json
{
  "center_x": 1200.0,
  "center_y": 825.0,
  "radius_x_px": 240.0,
  "radius_y_px": 225.0,
  "pupil_geometry_source": "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json",
  "pupil_geometry_sha256": "96f1997817cb50753c90ba18d98c53cdf7af23b88d7d5eefb009b4f64b27941b"
}
```

平场阶梯读数文件（第 5 步产出）：

```json
{
  "flat_peaks": {"0.05": 600, "0.1": 900, "0.2": 1300, "0.5": 2600, "1.0": 4095},
  "flat_saturation_pixels": {"0.05": 0, "0.1": 0, "0.2": 0, "0.5": 0, "1.0": 1200}
}
```

上面两段的数值是格式示例，不是现场读数；现场必须以实测值替换，且平场阶梯必须覆盖到真实出现饱和的档位。

## 3. 必须现场产生、不能预填

- 当日 `date` 与当日六步标定记录：依赖当日光路状态，不能沿用旧文件。
- 当日光瞳中心与两轴半径重测值：依赖当日光路，不能估填。
- 参考质心漂移实测值：依赖当日环境与机械状态。
- 段 2 平场阶梯读数、暗场帧与每形状参考平场：依赖当日激光功率与相机状态。
- 设备自检读回值：依赖当日枚举结果。

## 4. 可由权威文件预填

- 光瞳中心 `(1200.0, 825.0)` 与两轴半径 `240.0` / `225.0`：窗口③ 权威几何。
- `pupil_geometry_source` 与 `pupil_geometry_sha256`：指向该权威文件并给出当前哈希。

## 5. 四块冻结相位盘现状

四块盘已按预注册原路径补回（2026-12-18），磁盘复算 SHA-256 与冻结值逐位一致，`--onsite-check` 与预演的 `zero_order_plates_ok` 均为 `true`。四盘不得改名、不得移出原路径、不得纳入 git 跟踪；丢失时按补回记录中的可重建性要求重做后再跑第 0 节自检。

## 6. 离线自检不覆盖、只能现场产生的项

`--onsite-check` 只做离线部分。下列各项列入其 `onsite_only` 清单，必须在台架前完成：`optical_path_record.json` 当日日期、当日光瞳重测、暗场帧数、参考漂移、每形状参考平场、段 2 平场阶梯真实读数、相机与 SLM 读回、各段饱和像素。
