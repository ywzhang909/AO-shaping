# 零级抑制同曝光配对对照采集计划（2026-12-15）

> **GitHub issue**：#268（[采集] 零级抑制同曝光配对对照：反演抑制盘 vs 迁移优化器 final 盘）— 本计划服务该 issue 的采集目的。
> 链接：https://github.com/ywzhang909/AO-shaping/issues/268
> **kind**：data-collection
> **采集目的**：在同一目标、同一曝光1.2 ms、同一CCD几何与同一平场分母下，直接配对比较反演抑制盘（`net_tto`）与迁移优化器final盘（`transfer`）的零级占比，判定反演抑制盘是否满足冻结门限的零级抑制且三指标非劣，同时排除基线混淆与时间漂移。
> **状态**：配置与门限已冻结（2026-12-15），设备未放行；本轮不采。
> **门禁**：本文件判据与门限在采集前冻结，**事后不放宽、不新增、不因报告落地或时间流逝而关闭issue**。
> **设备声明**：本文件是离线规格，**不构成设备启动授权**；当前不打开/占用SLM、CCD、激光，不获取`bench.lock`。实际采集须另行放行，并按`docs/dev/hardware_discipline.md`前后报告占用与释放。

---

## 0. 前置条件（解锁本采集的硬门）

- [ ] **设备放行**：用户明确批准本轮采集；SLM #1驱动板入口可用（`require_drive_board_entry`成功；抛`SLMDriveBoardError`为真实故障并停止）；Daheng CCD与1064 nm激光空闲；无其他台架占用进程；`bench.lock`可取。
- [ ] **设计核验通过**：`--design-check`只读核验v4既有几何/曝光/相位盘SHA/analysis记录全部通过，且确认无blaze基线。
- [ ] **相位盘只校验不生成**：`star_net_tto`、`cross_net_tto`、`star_transfer`、`cross_transfer` 四个灰度码盘的 SHA-256 取自 v4 既有文件，脚本只做 SHA 校验；`transfer` 两盘按冻结量化从登记的源相位盘重建字节后比对，不生成新盘到 `data/` 以外、不改冻结值。
- [ ] **输出目录为空**：目标输出目录不存在或为空；非空目录一律拒绝覆盖。
- [ ] **采前冻结落盘**：`config.json`在获取设备锁与打开设备之前写入，事后补写无效。
- [ ] **平场分母已冻结**：沿用v4的0.022 ms平场线性外推分母（×1.2/0.022=54.5455），两法使用同一分母。
- [ ] **饱和门可用**：曝光1.2 ms真传相机并读回一致；任一侧出现饱和像素（≥4095）即拒收并停止。

未满足则**不得启动**。

---

## 1. 采集设计（冻结项）

### 1.1 冻结参数表

| 项 | 冻结值 | 来源 |
|---|---|---|
| 目标与形状 | `star`、`cross`（同v4目标） | `comparison_plan_v4.json` |
| 对照方法 | `net_tto`（反演抑制盘） vs `transfer`（迁移优化器final盘） | v4既有盘 |
| 拒绝基线 | **拒绝blaze基线**；`transfer`须为`optimizer_source=target_phase_predict_20261211._run_transfer;60steps`且`final_identical_bytes=true` | v4盘记录 |
| 曝光 | 1.2 ms（两侧同曝光，真传相机并读回核对） | `frozen_config.json` |
| 平场分母 | 0.022 ms平场线性外推至1.2 ms（因子54.5455）；两法同一分母 | `analysis_v4.json::frozen_denominators` |
| 帧数 | 每形每法5帧，共20帧（每法10帧） | 本计划冻结 |
| 采集序列 | 两法同序列交替配对：偶数重复`net_tto→transfer`，奇数重复`transfer→net_tto`，按重复配对 | 本计划冻结 |
| 三指标口径 | 未扣台基、未扣零级的`ee_roi`、`core_cv`、`target_pearson`；复用`target_phase_inversion_bench_capture_20261211.py::_group_metrics`既有adapter定义，不新建第二个FFT | v4口径 |
| 诊断口径 | 扣背景/扣零级仅作诊断，**不得翻案** | v4口径 |
| 饱和门 | 饱和像素=0（≥4095计饱和）；有饱和帧拒收并停止 | 本计划冻结 |
| 设备纪律 | `DeviceLock`+`wait_until_idle(900)`取锁；持锁等待`--post-acquire-delay-s 210`；单次`Santec(slm_number=1, wavelength=1064)` `open()`后`require_drive_board_entry`；finally写`device_release.json`三项布尔均true | 本计划冻结 |
| 输出目录 | `data/debug/target_phase_next_capture_20261215/zero_order_pair_device/` | 本计划冻结 |

### 1.2 CCD几何（冻结，全部为CCD xy而非SLM xy）

| 项 | 冻结值 |
|---|---|
| CCD全帧 | 1944×2592 px |
| 目标中心 | (1654.8, 1107.1) |
| 目标边长 | 600 px |
| 目标框边界 | x∈[1354.8, 1954.8]，y∈[807.1, 1407.1] |
| 软件窗形状 | 401×401 px |
| 软件窗边界 | x∈[1254.8, 2054.8]，y∈[707.1, 1507.1] |
| 零级盘中心 | (1234.0, 1106.0) |
| 零级盘半径 | 40 px |
| 避让关系 | 零级盘与目标框不重叠；目标与软件窗均在CCD内且软件窗覆盖目标 |

### 1.3 冻结相位盘与 SHA-256（灰度码字节，冻结值不变）

| 盘键 | 登记方式 | 登记路径 | SHA-256（灰度码字节） |
|---|---|---|---|
| `star_net_tto` | 产物 | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy` | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` |
| `cross_net_tto` | 产物 | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy` | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` |
| `star_transfer` | 重建 | `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` |
| `cross_transfer` | 重建 | `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` |

登记口径（2026-12-18 排查后修正，冻结 SHA-256 一字未改）：

- **产物**：灰度码盘本身在 `data/` 下保留（本地产物，不入库），直接按 SHA-256 比对。
- **重建**：`target_phase_tool_20261211/phases` 下的灰度码盘与会话恢复前的源相位盘均已不在磁盘上；`target_phase_offzero_20261211/phases` 下的迁移源相位盘（`star/cross_final_phase_rad.npy` 为同字节副本）存在，按冻结 `gray993` 量化（先包裹到 `[0, 2π)` 再四舍五入到 0..993）重建，得到的字节与表中冻结 SHA-256 逐位一致。校验方见 [merged_segments_capture_plate_registration_correction_20261218.md](merged_segments_capture_plate_registration_correction_20261218.md)。
- 不得改用其它批次的同名灰度码盘顶替（适配批与早期反演批的同名文件内容不同）。

### 1.4 v4参考记录（仅作门限设计参考，不参与新采集判定）

- v4冻结三指标与零级占比组中位数（每法10帧）：
  - `net_tto`：`ee_roi`=0.000514982，`core_cv`=0.1447574，`target_pearson`=0.5348011，`zero_order_fraction`=0.006951688。
  - `transfer`：`ee_roi`=0.000074031，`core_cv`=0.0027682，`target_pearson`=-0.0383820，`zero_order_fraction`=0.008516096。
  - 零级占比中位比R=0.816300（仅作参考；新采集按本文件冻结门判定）。

---

## 2. 判据与门禁（采集前定，事后不放宽）

全部冻结为组中位数判定，组中位数为主，诊断口径不得翻案：

1. **零级抑制门**：`R = median(zero_order_fraction[net_tto]) / median(zero_order_fraction[transfer]) < 0.90`。R等于或高于0.90即未通过（严格小于，浮点容差仅吸收舍入误差）。
2. **三指标非劣门**（全部必须满足）：
   - `median(ee_roi[net_tto]) >= median(ee_roi[transfer])`
   - `median(target_pearson[net_tto]) >= median(target_pearson[transfer])`
   - `median(core_cv[net_tto]) <= median(core_cv[transfer])`
3. **一致性门**：两侧曝光（1.2 ms，读回一致）、CCD几何、相位盘SHA与帧数（每形每法5帧，每法10帧）必须完全一致。
4. **饱和门**：全部20帧饱和像素=0；出现饱和即拒收并停止。
5. **基线门**：拒绝blaze基线；`transfer`盘必须是v4冻结的迁移优化器final盘。

**失败判据**：任一项不过即判定`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`，不宣称零级抑制有效；不得事后放宽门限、不得更换基线、不得以扣背景/扣零级诊断翻案。通过时判定`ZERO_ORDER_SUPPRESSION_SUPPORTED`，仅表示本次同曝光配对满足上述冻结门。

---

## 3. 设备放行前置检查清单

1. 用户明确放行本轮采集；确认SLM #1、Daheng CCD、1064 nm激光空闲，无其他占用进程。
2. 离线运行`--design-check`，确认`pass=true`（v4几何/曝光/相位盘SHA/analysis记录/无blaze全部通过）。
3. 确认输出目录不存在或为空；非空目录脚本会拒绝覆盖。
4. 确认脚本在采前写`config.json`（冻结项+来源SHA+门限+序列）。
5. 确认`DeviceLock`+`wait_until_idle(900)`取锁成功，并在打开设备前完成210 s持锁等待。
6. 确认`Santec(slm_number=1, wavelength=1064)`仅调用一次`open()`，随后`require_drive_board_entry(slm)`通过。
7. 确认相机创建/打开后把曝光1.2 ms真传相机，读回与请求一致。
8. 确认两法同序列交替配对采20帧，任一帧饱和像素非零即拒收停止。
9. 确认无论成功或失败，`finally`都写`device_release.json`且`slm_closed`/`camera_closed`/`lock_released`均为true。

---

## 4. 命令（可照做）

```powershell
# 离线设计核验（只读核验v4并写 zero_order_design_check.json）
.\.venv\Scripts\python.exe scripts\slm\zero_order_suppression_pair_20261215.py --design-check

# 上机命令预演（只写 zero_order_device_ready_dryrun.json，不碰设备）
.\.venv\Scripts\python.exe scripts\slm\zero_order_suppression_pair_20261215.py --dry-run

# 设备放行后才可执行（当前禁止执行；以下为冻结上机命令）
.\.venv\Scripts\python.exe scripts\slm\zero_order_suppression_pair_20261215.py --device --out-dir data/debug/target_phase_next_capture_20261215/zero_order_pair_device --wait-until-idle 900 --post-acquire-delay-s 210
```

---

## 5. 产物落盘与证据清单

- 设计核验：`data/debug/target_phase_next_capture_20261215/zero_order_design_check.json`（只读核验结果、v4参考中位数与门限、SHA校验、同几何同曝光、无blaze）。
- 上机预演：`data/debug/target_phase_next_capture_20261215/zero_order_device_ready_dryrun.json`（下次上机命令原文与前置检查清单）。
- 设备采集目录（仅设备放行后生成）：`data/debug/target_phase_next_capture_20261215/zero_order_pair_device/`
  - `config.json`（采前写入的冻结配置、来源SHA与门限）。
  - `capture_manifest.json`（20帧逐帧SHA-256、数组shape、dtype、曝光、饱和像素、指标与门结果汇总）。
  - `gate_verdict.json`（冻结门判定与检查明细）。
  - `device_release.json`（finally释放记录：`slm_closed`/`camera_closed`/`lock_released`三true）。
  - 20个原始帧`<shape>_<method>_<repeat>.npy`（uint16全幅CCD）。
- 既有v4证据`data/debug/target_phase_net_machine_20261214/comparison_v4/`只读不改。
- 结论报告与流水账在设备采集并离线分析后另行落盘；本计划不关闭issue。

---

## 6. 边界

本计划不构成设备启动、长时间运行、阈值修改或关闭issue的授权。本轮仅离线准备配置、脚本与门限；设备侧动作须在用户明确放行后进行。
