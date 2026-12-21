# 当日 `optical_path_record.json` 填写模板（门禁 G1）

> **性质**：填写参照，不是现场证据，**不得作为 `--live` 的输入文件**，也不得把它所在的路径传给 `--live` 的 `--optical-path-record`。真实窗口必须在采集当日完成光路标定六步，并由当日实测结果生成正式记录；`date` 必须等于采集当日，否则 G1 拒绝该段。

## 1. 填写规则

- `date` 必须写采集当日（`YYYY-MM-DD`）。用旧日期、占位符或缺失 `date` 一律判 G1 FAIL。
- 字段结构固定（`schema = "ao-optical-path-record/v1"`），缺失字段写 `null` 并在 `missing` 中写原因，不得省略键。
- 光瞳中心与两轴半径必须与窗口③ 权威文件一致：中心 `(1200.0, 825.0)` panel px、`radius_x_px = 240.0`、`radius_y_px = 225.0`；当日实测相对这组值的偏差容限为 **≤ 2 px**（四个量分别比对，任一超过 2 px 即停并重测）。
- 光瞳几何来源固定为 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`，其当前 SHA-256 为 `96f1997817cb50753c90ba18d98c53cdf7af23b88d7d5eefb009b4f64b27941b`。

## 2. 可直接照抄的 JSON 结构

把 `<...>` 换成当日实测值；`date` 一栏必须是当日日期。

```json
{
  "schema": "ao-optical-path-record/v1",
  "run_id": "<YYYYMMDD>_<HHMMSS>_<short_tag>",
  "date": "<YYYY-MM-DD，必须是采集当日>",
  "operator_note": "<当日实际采集条件说明>",
  "devices": {
    "slm": {
      "model": "Santec SLM-200",
      "drive_board_id": "<驱动板序列号，现场读回>",
      "option_board_id": null,
      "slm_number": 1,
      "wavelength_nm": 1064,
      "two_pi_grayscale": 993,
      "panel_res": [1920, 1200],
      "readsu_status_at_open": 0,
      "open_mode": "memory",
      "power_cycled_this_session": false
    },
    "camera": {
      "model": "Daheng MER2-507-23GM",
      "serial": "<相机序列号，现场读回>",
      "bit_depth": 12,
      "full_scale": 4095,
      "exposure_range_ms": [0.0, 0.0],
      "exposure_used_ms": 0.0,
      "gain": 0.0,
      "averaging_frames": 1,
      "discard_frames_after_exposure_change": 3,
      "pixel_size_um": 2.2
    },
    "wfs": "not used",
    "dm": "not used"
  },
  "optical_path": {
    "config_id": "<光路配置标识>",
    "aperture": "<open|closed>",
    "fresnel_compensation_m_inv": 0.0,
    "geometry_calib_file": "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json",
    "geometry_calib_mtime": "<该文件修改时间>",
    "probe_status": "<ok|low_snr|weak_path|no_response>",
    "probe_report": "<探测报告路径>"
  },
  "exposure_check": {
    "peak_counts_at_used_exposure": 0,
    "saturation_threshold_counts": 4095,
    "saturated": false,
    "settle_timeout": false
  },
  "occupancy": {
    "acquired_at": "<ISO 时间>",
    "released_at": "<ISO 时间>",
    "closed_normally": true
  },
  "git_commit": "<当日代码提交 SHA>",
  "missing": {}
}
```

光瞳中心与两轴半径不写进上面的 `optical_path_record.json`（其 schema 的附加键只有 `missing`），而是按门禁 G2 的独立结构放到当日光瞳重测文件里，填写口径如下（四项相对窗口③ 的容差均为 ≤ 2 px）：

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

- 四个数值是窗口③ 权威几何；当日实测的偏差分别核对，任一 > 2 px 即停并重测。
- 不得使用面板居中假设，也不得把单一半径套到两轴。
- 预注册口径里已废弃的旧候选值 `(1050.0, 712.5)`、`262 px` 不得再填。

## 3. 字段、单位与合格区间

| 字段 | 单位 / 取值 | 合格区间或要求 |
|---|---|---|
| `schema` | 字符串 | 固定 `ao-optical-path-record/v1` |
| `date` | `YYYY-MM-DD` | 必须等于采集当日；缺失、坏格式、占位符或旧日期即 G1 FAIL |
| `devices.slm.model` | 字符串 | `Santec SLM-200` |
| `devices.slm.wavelength_nm` | nm | `1064` |
| `devices.slm.two_pi_grayscale` | 灰度级（10 bit） | `993`（1064 nm 对应 2π） |
| `devices.slm.panel_res` | px | `[1920, 1200]` |
| `devices.slm.open_mode` | 字符串 | `memory`；打开失败返回码 `-10002` 视为设备自检失败 |
| `devices.camera.model` | 字符串 | `Daheng MER2-507-23GM` |
| `devices.camera.serial` | 字符串 | 与设备锚点序列号一致，现场读回 |
| `devices.camera.bit_depth` | bit | `12` |
| `devices.camera.full_scale` | counts | `4095` |
| `devices.camera.pixel_size_um` | µm | `2.2` |
| `devices.camera.exposure_range_ms` | ms | 设备真值范围（现场读取，写回 `[min, max]`） |
| `optical_path.aperture` | `open` / `closed` | 按当日实际光阑状态填写 |
| `optical_path.fresnel_compensation_m_inv` | m⁻¹ | 当日焦点补偿值，不得沿用旧值 |
| `optical_path.probe_status` | 枚举 | 必须为 `ok`；其余 `low_snr` / `weak_path` / `no_response` 均停 |
| `optical_path.geometry_calib_file` | 路径 | 必须指向窗口③ 权威几何文件（见 §1） |
| G2 `center_x` | panel px | `1200.0`，当日实测偏差 ≤ 2 px |
| G2 `center_y` | panel px | `825.0`，当日实测偏差 ≤ 2 px |
| G2 `radius_x_px` | px | `240.0`，当日实测偏差 ≤ 2 px |
| G2 `radius_y_px` | px | `225.0`，当日实测偏差 ≤ 2 px |
| G2 `pupil_geometry_source` | 路径 | 窗口③ 权威文件，脚本按解析后的绝对路径比对 |
| G2 `pupil_geometry_sha256` | SHA-256 | 必须等于 §1 所给哈希 |
| `exposure_check.peak_counts_at_used_exposure` | counts | 低于饱和阈值；不得贴线 |
| `exposure_check.saturation_threshold_counts` | counts | `4095`（mono12 满量程） |
| `exposure_check.saturated` | bool | 必须为 `false`（饱和像素 ≥ 4095 即算饱和） |
| `exposure_check.settle_timeout` | bool | 必须为 `false` |
| `occupancy.acquired_at` / `released_at` | ISO 时间 | 两者齐全且 `closed_normally = true` |
| `git_commit` | SHA | 当日实际使用的提交 |
| `missing` | 对象 | 没有缺失字段时为空对象 `{}` |

## 4. 与门禁的关系

- 门禁 G1 只读取 `date` 字段并要求它等于采集当日；读取入口为 `scripts/slm/pupil_gate_capture_20261211.py` 的 `_check_g1_record_date`。
- 本模板只用于填写对照。正式文件由当日实测生成，放到本轮输出目录；本文件本身不作为 `--live` 输入。
- 光瞳四键（中心两轴与半径两轴）的 2 px 容限同时作用于编排层守卫与该段脚本的门禁；任一量超限即停，不沿用旧实测。
