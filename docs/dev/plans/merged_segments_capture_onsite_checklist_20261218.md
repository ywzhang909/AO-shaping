# 连续采集现场动作清单

> **用途**：真实连续窗口开窗前的现场动作、每项产出文件与校验点，一页纸交操作员。
> **前提**：本清单只是待办，不代表已放行；放行由用户另行决定。设备未打开前不得执行本清单的任何采集动作。
> **配套**：段序、判据与失败即停规则见 [merged_segments_capture_runbook_20261217.md](merged_segments_capture_runbook_20261217.md)。

## 1. 动作清单

| 序 | 现场动作 | 产出文件 | 校验点 |
|---|---|---|---|
| 1 | 生成自检证据模板 | `data/debug/merged_segments_capture/preflight_template.json` | 顶层 `template` 为 `true`；实测字段全为 `__FILL_ME__`；几何四键已预填且来源为窗口③ 权威文件 |
| 2 | 按当日流程完成光路标定六步（探测电源、光瞳、SLM 调制、曝光范围、参考漂移、记录归档） | `optical_path_record.json` | 六步齐全、当日日期；光瞳中心与两轴半径与窗口③ 实测一致（偏差 ≤ 2 px） |
| 3 | 设备自检：相机枚举、SLM 打开、面板门禁，读回序列号与地址 | 填入模板的 `camera_sn`、`camera_ip`、`slm_open_ok`、`slm_open_readback`、`panel_gate_ok` | 序列号 `73500126`、地址 `169.254.220.100`；SLM 打开不是 −10002 |
| 4 | 段 2 平场阶梯：在 0.05 / 0.1 / 0.2 / 0.5 / 1.0 ms 各采一帧平场 | `data/debug/merged_segments_capture/<本轮>/exposure_flats_q6.json` | 阶梯覆盖到出现饱和的档位；`flat_peaks`、`flat_saturation_pixels` 键为档位毫秒 |
| 5 | 段 2 同曝光暗场采集 | 段 2 子目录下暗场帧与 `manifest.json` | 暗场 ≥ 20 帧；饱和像素（≥4095）= 0 |
| 6 | 参考质心漂移测量 | 填入模板的 `reference_centroid_drift_px` 与测量帧 | 漂移 ≤ 1.0 px，否则该段判停 |
| 7 | 由脚本把 3–6 步读数写入模板并清掉 `template` 标记 | 正式自检证据，如 `data/debug/merged_segments_capture/<本轮>/preflight.json` | 文件内不再有 `__FILL_ME__`，`template` 键已清；人工未手改任何数值 |
| 8 | 预演复核 | `<本轮>/plan.json` | 段 2 `exposure_ms` 为 `null`、`exposure_rule` 为 `from_segment_flats`；几何为 (1200.0, 825.0)、Rx 240、Ry 225 |
| 9 | 真实采集 | `<本轮>/plan.json`、`wait_log.json`、`gate_log.json`、`device_release.json`、各段子目录 | 逐段人工门有确认时间戳与条目；段间间隔 ≥ 200 s；`device_release.json` 记录锁已释放 |

## 2. 必须现场产生、不能预填的证据

- 当日六步标定的 `optical_path_record.json`：依赖当日光路状态，不能沿用旧文件。
- 参考质心漂移实测值：依赖当日环境与机械状态，不能估填。
- 段 2 平场阶梯读数与暗场帧：依赖当日激光功率与相机状态。
- 设备自检读回值：依赖当日枚举结果。

## 3. 可由权威文件预填、不算临场产生的字段

- `center_x`、`center_y`、`radius_x_px`、`radius_y_px`：窗口③ 权威几何。
- `pupil_geometry_source`、`pupil_geometry_sha256`：指向该权威文件并给出当前哈希。

## 4. 验收与失败

- 模板仍是 `template=true` 时 `--live` 直接拒绝，不取锁、不跑段。
- 上述任一校验点不通过，整轮在对应段中止并写 `device_release.json`；不重试、不降曝光、不绕过守卫。
- 冻结判据与阈值以预注册文档为准，本清单不复述、不放宽。
