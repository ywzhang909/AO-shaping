---
类型: 实验报告
领域: device-calibration
证据类型: 实测
复现状态: 已验证
实验结论: 未达标（旧件 modulate 未通过；freeze/diffract/linearity 通过）
实验日期: 2026-12-24
代码版本: 仓库 HEAD；探测脚本 data/debug/new_slm_recalib_20261224/probe_modulate_20261224.py（gitignored，采集机在位）；报告与溯源登记随本轮提交
原始数据: data/debug/new_slm_recalib_20261224/probe_20261224T142100Z/（gitignored，采集机在位）
冻结判据: 本探测仅作故障分级，不改动冻结 C5b 判据；四步自检判据见 §5
文档状态: 正式
---
# 新旧 SLM 最小调制探测对照（2026-12-24）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 硬件；台架物理设备实测（旧件 SLM 22030108/993，2026-12-24 14:21–14:25 CST，锁冷却 210 s、逐帧 bench.lock 哨兵），原始帧落 data/debug/new_slm_recalib_20261224/probe_20261224T142100Z/（gitignored，采集机在位）。
> **说明**: 新器件（22030090/951）四批离线根因收口后，台架当前挂旧件；按用户裁定以旧件作最小调制探测A/B对照（freeze/diffract/modulate/linearity），不并入新器件车道、不触碰冻结 C5b 判据。旧件：freeze/diffract/linearity 通过、modulate 未通过（pp=6.95%）；P=32/64 全板光栅在零级外产生可检测衍射光（over_px 324/205，out_peak 601/701 counts），而新器件同位置零级外无 >base+100 像素，指向新器件面板/Blaze 编码路径对低周期响应抑制。冻结判据不放宽、不回改、不重采 Stage 1①。
<!-- provenance:end -->

## 1. 摘要

新器件 Stage 1① 四批离线根因已收口：零级外无真实一级光，blaze–flat 同曝光差分环形剖面≈0，平场静态鬼影解释全部“峰”读数；旧器件同方法实测一级位移 230–234 px，排除测量管线伪影。台架当前挂旧器件（22030108、2π 灰度 993），按用户裁定作最小调制探测 A/B 对照。

本轮按三步（freeze / modulate / linearity）外加一个多周期全板斜坡衍射剖面（diffract）定位故障层级：

- **freeze**：平场/全板 P=32 光栅/上下半屏 P=32 光栅写轮换内存槽，三帧两两 Pearson 相关分别为 0.0297、0.7244、0.0300，3/3 配对 <0.90 → 面板随图案变化（面板未冻结）；
- **diffract**：全板 0→2π 斜坡 P∈{32,64,128,256,512,1024,1920}；P=32 零级外 r>120 px 区域相对帧中值 >100 counts 的像素 324 个、区域峰值 601 counts；P=64 峰值 701 counts；P≥128 回落基准噪声 → 旧器件对 P=32/64 光栅产生可检测衍射光；
- **modulate**：set_grayscale 扫描 0–1023（含 993），零级核心 r≤40 px 桶能量峰谷相对变化仅 6.95% <15%，E(0)=217402≈E(993)=223067，无反相峰 → 未检出灰度–相位耦合周期；
- **linearity**：曝光自适应阶梯（×1→×3，目标峰值~2200 counts），峰值从 627 增至 1377，增长比 1.609 ≥1.5 → 到达相机光力量级正常。

**最终判断**：台架光路与测量管线通，旧器件能产出 P=32/64 衍射光，新器件离线分析同位置零级外无任何 >base+100 像素；分叉点在 diffract，指向新器件面板/Blaze 编码路径对低周期（P=22/32）响应抑制。建议在新器件恢复后做多周期真实位移标度重建探针（951、memory 模式、新采集），并以旧件 P=32 衍射为光路对照基线。冻结判据不放宽、不回改、不重采 Stage 1①。

## 2. 实验目的

验证旧 SLM（当前台架器件）在最小调制探测协议下的四步响应，并与新器件离线根因结论做 A/B 对照，定位新器件“无真实一级光”的故障层级（面板不调制、编码/显示路径错误、高频响应抑制、还是到达相机光强弱）。仅作故障分级，不重建几何/曝光档位，不触碰冻结 C5b 判据。

## 3. 实验条件

| 项 | 值 |
|---|---|
| SLM 序列号 | 22030108（旧件，当前台架器件） |
| SLM 波长 / 2π 灰度 | 1064 nm / 993（实机 get_wavelength_info 读取） |
| SLM 模式 | memory（video_mode=0，绝不 DVI） |
| CCD 序列号 | FJB24112232 |
| CCD 位深 / 分辨率 | 12 bit / 2592×1944 |
| 入口曝光 | 0.020 ms（固定，逐帧 bench._set_exposure 校验，容差 1 µs 或 2%） |
| 曝光硬上限 | 0.1 ms（与冻结一致） |
| 内存槽 | write-rotate（flat/光栅轮换，避免固件 no-op） |
| 停机保护 | 逐帧 bench.lock 哨兵、峰值 < 4095（SAT_LEVEL）、读温 0–120 ℃、-10002 不重试、身份不符即停机 |
| 采集目录 | `data/debug/new_slm_recalib_20261224/probe_20261224T142100Z/` |
| 命令行 | `--wait-until-idle 3600 --post-acquire-delay-s 210 --slm-serial 22030108 --two-pi-gray 993` |
| 软件版本 | 仓库 HEAD（py_compile 与 ruff check 均通过） |

原始数据只读，新采集新目录，历史报告与预注册阈值不回改。

## 4. 实验方法

复用 collect 脚本管线（锁/身份/归零/device_release 纪律），四步自检：

1. **freeze**：三帧写轮换内存槽（flat → 全板 P=32 光栅 → 上下半屏 P=32 光栅），帧间 Pearson 相关；三帧两两中 ≥2/3 配对 <0.90 视为面板随图案变化。
2. **diffract**：全板 0→2π 斜坡 P∈{32,64,128,256,512,1024,1920}（P=32 复用 freeze 帧）；零级外 r>120 px 区域相对帧中值 >100 counts 的像素 ≥100 即视为该周期存在衍射光。
3. **modulate**：set_grayscale 扫描 0→1023（12 档，实际 2π 灰度 993 亦入列），零级核心 r≤40 px 桶能量；峰谷相对变化 >15% 且 E(0)≈E(2π 灰度)(±15%) 且有反相峰（~半灰度）视为存在灰度–相位耦合。
4. **linearity**：自适应曝光阶梯（目标峰值~2200 counts，倍率 1.25–3×，est≥0.75×4095 跳过防饱和）；峰值增长 ≥1.5× 视为到达光力量级正常。

预注册：`probe_preregistration_20261224.json`（决策卡 slm-identity-20261224 + identity_baseline_20261224/record.json）。

## 5. 判定依据（预注册）

| 步骤 | 判据 |
|---|---|
| freeze | 三帧两两 Pearson 相关 <0.90 的配对 ≥2/3 → 面板随图案变化 |
| diffract | 任一周期零级外 r>120 px 相对帧中值 >100 counts 的像素 ≥100 → 存在衍射光 |
| modulate | 桶能量峰谷相对变化 >15% 且 E(0)≈E(2π 灰度)(±15%) 且反相峰 ≥1.15 → 灰度–相位耦合 |
| linearity | 曝光加档后峰值增长 ≥1.5× → 到达光力量级正常 |

## 6. 实验结果

全部 25 帧原始帧（.npy）与 `probe_record.json`、`device_release.json` 落 `probe_20261224T142100Z/`。

**freeze**：三帧两两相关 c01=0.0297、c02=0.7244、c12=0.0300，n_pair_distinct=3 ≥2 → **通过**（面板响应图案）。

**diffract**（零级外 r>120 px，相对帧中值 >100 counts 的像素数 / 区域峰值）：

| 周期 P | over_px | ring_mean | out_peak | 判定 |
|---|---|---|---|---|
| 32 | 324 | 15.0 | 601 | 有衍射光 |
| 64 | 205 | 12.8 | 701 | 有衍射光 |
| 128 | ≈0 | ≈base | ≈base | 无 |
| 256 | ≈0 | ≈base | ≈base | 无 |
| 512 | ≈0 | ≈base | ≈base | 无 |
| 1024 | ≈0 | ≈base | ≈base | 无 |
| 1920 | ≈0 | ≈base | ≈base | 无 |

**modulate**（set_grayscale 0–1023，含 993）：E(0)=217402、E(993)=223067、峰谷相对变化 6.95% <15%、anti_ratio=0.00、period2pi_match=True → **未通过**（无灰度–相位耦合周期）。

**linearity**：曝光 ×1→×3，零级峰值 627→1377，增长比 1.609 ≥1.5 → **通过**（到达光正常）。

**设备释放**：released_at_utc=2026-12-24T14:24:58Z、capture_complete=true、errors=[]、lock_free_after=true；bench.lock 不存在；-10002 未触发；未重试。

## 7. 讨论

- **A/B 对照**：新器件四批离线根因结论（T105548Z 零级外 r>120px 无任何 >base+100 像素，blaze–flat 差分环形剖面≈0）与本轮旧件 P=32 零级外出现 324 个 >base+100 像素、峰值 601 counts 形成对照。台架光路与测量管线通，旧器件同方法产出可检测衍射光，分叉点在 diffract，指向新器件面板/Blaze 编码路径对低周期（P=22/32）响应抑制，而非测量管线或光路普适问题。
- **modulate 未通过**（pp=6.95% <15%）不等于“面板不调制”：freeze 已证实面板随图案变化，diffract 证实旧器件能产出衍射光。modulate 失败更可能指向旧器件 set_grayscale 的全屏均匀灰度对零级核心能量无净周期性影响（P=32 光栅与均匀灰度的物理效应不同），不应单独作为“面板不调制”结论。
- **linearity 通过**排除“到达相机光强弱”作为解释。
- 本轮为旧器件 A/B 对照，数据不并入新器件车道，不更新新器件身份基线，不放宽任何冻结判据，不重采 Stage 1①。

## 8. 结论

旧器件当前台架在最小调制探测下：face 响应图案（freeze 通过）、对 P=32/64 全板光栅产出可检测衍射光（diffract 通过）、曝光阶梯峰值正常增长（linearity 通过），但 set_grayscale 0–1023 未检出 993 灰度周期（modulate 未通过）。新器件同位置零级外无衍射光（离线根因结论），故障层级判定为新器件面板/Blaze 编码路径对低周期响应抑制。建议在新器件恢复后做多周期真实位移标度重建探针（951、memory 模式、新采集），并以旧件 P=32 衍射为光路对照基线。冻结判据不退、不回改、不静默放宽。

## 9. 复现

```
$env:PYTHONPATH='src;libs;.'
.venv/Scripts/python.exe -X utf8 data/debug/new_slm_recalib_20261224/probe_modulate_20261224.py ^
  --wait-until-idle 3600 --post-acquire-delay-s 210 ^
  --slm-serial 22030108 --two-pi-gray 993
```

输入：无（纯设备采集，原始帧落 `probe_*` 新子目录）。依赖：Python 3.13.2、NumPy、仓库 `src`/`libs`、`Daheng` SDK、Santec SLM 驱动；`--slm-serial` / `--two-pi-gray` 必须与实机 `get_serial_number()` / `get_wavelength_info()` 一致，不符即停机。新器件重跑时将 `--slm-serial 22030090 --two-pi-gray 951`。
