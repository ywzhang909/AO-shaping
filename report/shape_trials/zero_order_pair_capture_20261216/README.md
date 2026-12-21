# 零级抑制同曝光配对对照采集记录（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/zero_order_suppression_pair_20261215.py`](../../../scripts/slm/zero_order_suppression_pair_20261215.py)
> **数据/关联脚本**: [`docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md`](../../../docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md)
> **运行环境**: 硬件；2026-12-16用户单次放行，占用SLM #1与Daheng CCD按冻结配置采20帧（已释放）；报告本体与独立复算离线完成
> **说明**: 零级抑制同曝光配对对照采集记录（issue #268）：按冻结计划以1.2ms同曝光采star/cross×net_tto/transfer各5帧；独立从原始帧复算组中位数与R与gate_verdict.json数值差为0，R=0.78025436116834<0.90通过零级抑制门，但core_cv非劣门失败（net_tto 0.1421751597081289>transfer 0.002647001432099231），判定ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED；未放宽门限、未以诊断翻案，设备与锁已释放。
<!-- provenance:end -->

**日期**：2026-12-16
**性质**：冻结方案的一次上机采集（用户明确放行，仅用于GitHub issue #268本次采集，不用于v3重跑或其他任务）
**冻结依据**：`../../../report/beam-shaping/logs/plans/zero_order_suppression_same_exposure_pair_20261215.md`
**执行脚本**：`scripts/slm/zero_order_suppression_pair_20261215.py`
**原始证据**：`data/debug/target_phase_next_capture_20261215/zero_order_pair_device/`

---

## 摘要

**结论：`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`（冻结门判定未通过）。**

1. 采前只读核验通过：两处`bench.lock`均不存在；Windows可见SLM的FTDI FT601桥与Daheng相机（SDK枚举1台）；无其他台架占用进程；`--design-check`结果`pass=true`、`status=DESIGN_CHECK_PASS`、退出码`0`；目标输出目录不存在。采前未修改冻结配置、未生成新相位盘。
2. 按冻结命令完成采集，退出码`0`。采前冻结`config.json`写入时间`2026-12-16T02:10:28Z`，文件SHA256`97fbe5041414b96e8282c1aca8a5ae4a2cf30feee69fd492059ced617b490a7c`，与`capture_manifest.json::config_sha256`一致；设备实际打开时间晚于210 s持锁等待（日志`2026-12-16 10:14:11`，UTC `02:14:11`）。
3. 共20帧齐备，每形每法5帧（`star`、`cross` × `net_tto`、`transfer`）。独立读取核验：全部帧shape`(1944, 2592)`、dtype`uint16`、逐帧SHA256与manifest一致；两侧曝光均为`1.2 ms`（脚本在打开相机后真传并读回，读回偏差大于`1e-6 ms`即硬失败，本次未触发）；全部帧饱和像素（`>=4095`）为`0`，全帧最大像素值`2257`。
4. 四个相位盘（`star_net_tto`、`cross_net_tto`、`star_transfer`、`cross_transfer`）的gray与phase文件SHA256与冻结记录一致；v4四个来源文件SHA256与冻结记录一致；`camera_xy.npy`SHA256一致；无blaze基线成立。
5. 从原始帧独立复算逐帧指标、组中位数与比值，与`gate_verdict.json`完全一致（数值差为0）：零级占比比值`R = median(zero_order_fraction[net_tto]) / median(zero_order_fraction[transfer]) = 0.78025436116834 < 0.90`，零级抑制门通过；三指标非劣门中`ee_roi`与`target_pearson`通过，但`core_cv`未通过（`net_tto`组中位数`0.1421751597081289` > `transfer`组中位数`0.002647001432099231`），因此按冻结判据任一项不过即不宣称抑制有效，判定为`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`。未以诊断口径翻案，未放宽任何门限。
6. 设备释放成功：`device_release.json`中`slm_closed`、`camera_closed`、`lock_released`均为`true`；采后核查两处`bench.lock`均不存在。

---

## 1. 采前只读核验

| 检查项 | 结果 | 证据 |
|---|---|---|
| `.slim/bench.lock`不存在 | 通过 | 采前`Test-Path`返回`False` |
| `C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`不存在 | 通过 | 采前`Test-Path`返回`False` |
| Windows可见SLM（FTDI） | 通过 | `FTDI FT601 USB 3.0 Bridge Device`，`USB\VID_0403&PID_601F&MI_00\8&1F7B2494&0&0000`，状态`OK` |
| Windows可见Daheng CCD | 通过 | `enumerate_devices()`返回`sdk_ready=True`、`online=True`、`count=1` |
| 无其他台架占用进程 | 通过 | 采前仅有联网与语言服务类Python进程，无采集/刀口/半平面驱动进程在运行 |
| 输出目录为空 | 通过 | `data/debug/target_phase_next_capture_20261215/zero_order_pair_device`采前不存在 |
| 设计核验 | 通过 | `--design-check`：`pass=true`、`status=DESIGN_CHECK_PASS`、退出码`0`（使用`--out`指向临时文件，未覆写既有`zero_order_design_check.json`） |
| 冻结相位盘 | 通过（只校验） | 四个gray盘与phase盘SHA256均来自v4既有文件，本次未生成新盘、未修改相位盘 |

---

## 2. 命令与退出码

```powershell
# 采前只读设计核验（输出写到临时文件，不覆写既有产物）
.venv\Scripts\python.exe scripts\slm\zero_order_suppression_pair_20261215.py --design-check --out "$env:TEMP\zero_order_design_check_readonly_20261216.json"
# 退出码：0

# 冻结上机采集命令（原样执行，未改动任何参数）
.venv\Scripts\python.exe scripts\slm\zero_order_suppression_pair_20261215.py --device --out-dir data/debug/target_phase_next_capture_20261215/zero_order_pair_device --wait-until-idle 900 --post-acquire-delay-s 210
# 退出码：0
```

采集启动日志摘要：取锁等待后输出`[等待] 设备可用, 且无其它硬件进程 ⇒ 开始采集`；于`2026-12-16 10:14:11`（当地）打开SLM与相机，完成后写入`device_release.json`与完整`capture_manifest.json`，进程正常退出。

---

## 3. 冻结参数与门限

| 项 | 冻结值 | 本次执行 |
|---|---|---|
| 目标与形状 | `star`、`cross` | 一致 |
| 对照方法 | `net_tto`（反演抑制盘） vs `transfer`（迁移优化器final盘） | 一致 |
| 拒绝基线 | 拒绝blaze基线；`transfer`须为`optimizer_source=target_phase_predict_20261211._run_transfer;60steps`且`final_identical_bytes=true` | 一致（design-check与config均为`no_blaze=true`） |
| 曝光 | `1.2 ms`，两侧同曝光，真传相机并读回核对 | 一致；逐帧`exposure_ms=1.2`，读回校验未触发硬失败 |
| 平场分母 | `0.022 ms`平场线性外推至`1.2 ms`，因子`54.54545454545455`；两法同一分母 | 一致（`denominators`见`config.json`） |
| 帧数 | 每形每法`5`帧，共`20`帧（每法`10`帧） | 一致（20帧，四组各5帧） |
| 采集序列 | 偶数重复`net_tto→transfer`，奇数重复`transfer→net_tto` | 一致（重复0、2、4为`net_tto→transfer`；重复1、3为`transfer→net_tto`） |
| 三指标口径 | 未扣台基、未扣零级的`ee_roi`、`core_cv`、`target_pearson` | 一致；复用`target_phase_inversion_bench_capture_20261211.py::_group_metrics` |
| 几何 | CCD `(1944, 2592)`；目标中心`(1654.8, 1107.1)`；目标边长`600 px`；测量窗`401×401`；零级中心`(1234.0, 1106.0)`、半径`40 px`；零级圆盘与目标框不重叠 | 一致（`config.json::frozen.geometry`） |
| 设备参数 | SLM #1、波长`1064 nm`、`cam_type=daheng`、`cam_id=0`、`wait_until_idle_s=900`、`post_acquire_delay_s=210`、`settle_s=0.5` | 一致 |

**冻结门限与判定规则**

- 零级抑制门：`median(zero_order_fraction[net_tto]) / median(zero_order_fraction[transfer]) < 0.90`。
- 三指标非劣门（全部满足）：
  - `median(ee_roi[net_tto]) >= median(ee_roi[transfer])`
  - `median(target_pearson[net_tto]) >= median(target_pearson[transfer])`
  - `median(core_cv[net_tto]) <= median(core_cv[transfer])`
- 一致性门：两侧曝光、CCD几何、相位盘SHA、帧数必须完全一致。
- 饱和门：全部20帧饱和像素`= 0`。
- 判定规则：组中位数为主；诊断口径不得翻案；任一项不过即判定`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`；不得事后放宽。

---

## 4. 逐帧数值

原始帧均为`uint16`、`(1944, 2592)`；每帧逐帧SHA256与`capture_manifest.json`一致，饱和像素均为`0`。

| 序号 | 标签 | 形状 | 方法 | 重复 | 曝光(ms) | 饱和像素 | 全帧峰值 | 窗内峰值 | `ee_roi` | `core_cv` | `target_pearson` | `zero_order_fraction` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `star_net_tto_000` | `star` | `net_tto` | 0 | 1.2 | 0 | 1633 | 1633 | 0.000656662 | 0.105929058 | 0.576122508 | 0.004800832 |
| 1 | `star_transfer_000` | `star` | `transfer` | 0 | 1.2 | 0 | 2257 | 2257 | 0.000114967 | 0.003102970 | -0.054354159 | 0.006733156 |
| 2 | `cross_net_tto_000` | `cross` | `net_tto` | 0 | 1.2 | 0 | 1829 | 1829 | 0.000426095 | 0.229225621 | 0.605753077 | 0.005525428 |
| 3 | `cross_transfer_000` | `cross` | `transfer` | 0 | 1.2 | 0 | 2059 | 2059 | 0.000035503 | 0.002408036 | -0.025597880 | 0.005948075 |
| 4 | `star_transfer_001` | `star` | `transfer` | 1 | 1.2 | 0 | 2030 | 2030 | 0.000114515 | 0.003075366 | -0.058687867 | 0.006264727 |
| 5 | `star_net_tto_001` | `star` | `net_tto` | 1 | 1.2 | 0 | 1630 | 1630 | 0.000671875 | 0.110445646 | 0.576626190 | 0.004777517 |
| 6 | `cross_transfer_001` | `cross` | `transfer` | 1 | 1.2 | 0 | 1959 | 1959 | 0.000035578 | 0.002480938 | -0.026350013 | 0.005720807 |
| 7 | `cross_net_tto_001` | `cross` | `net_tto` | 1 | 1.2 | 0 | 1446 | 1446 | 0.000384554 | 0.191486559 | 0.619052236 | 0.004477285 |
| 8 | `star_net_tto_002` | `star` | `net_tto` | 2 | 1.2 | 0 | 1640 | 1640 | 0.000671655 | 0.110076900 | 0.576803145 | 0.004897095 |
| 9 | `star_transfer_002` | `star` | `transfer` | 2 | 1.2 | 0 | 2028 | 2028 | 0.000113888 | 0.002989057 | -0.058057726 | 0.006096971 |
| 10 | `cross_net_tto_002` | `cross` | `net_tto` | 2 | 1.2 | 0 | 1481 | 1481 | 0.000381673 | 0.197349799 | 0.610141676 | 0.004627411 |
| 11 | `cross_transfer_002` | `cross` | `transfer` | 2 | 1.2 | 0 | 1513 | 1513 | 0.000035308 | 0.002141550 | -0.029055635 | 0.004640562 |
| 12 | `star_transfer_003` | `star` | `transfer` | 3 | 1.2 | 0 | 1920 | 1920 | 0.000113945 | 0.002911908 | -0.058614143 | 0.005971161 |
| 13 | `star_net_tto_003` | `star` | `net_tto` | 3 | 1.2 | 0 | 1500 | 1500 | 0.000670400 | 0.110627489 | 0.583053191 | 0.004473961 |
| 14 | `cross_transfer_003` | `cross` | `transfer` | 3 | 1.2 | 0 | 1548 | 1522 | 0.000035510 | 0.002254914 | -0.028570415 | 0.004558906 |
| 15 | `cross_net_tto_003` | `cross` | `net_tto` | 3 | 1.2 | 0 | 1374 | 1374 | 0.000364942 | 0.173722831 | 0.624103871 | 0.004327611 |
| 16 | `star_net_tto_004` | `star` | `net_tto` | 4 | 1.2 | 0 | 1404 | 1404 | 0.000648438 | 0.106085516 | 0.587428952 | 0.004223742 |
| 17 | `star_transfer_004` | `star` | `transfer` | 4 | 1.2 | 0 | 1456 | 1456 | 0.000112687 | 0.002813065 | -0.066551475 | 0.004578106 |
| 18 | `cross_net_tto_004` | `cross` | `net_tto` | 4 | 1.2 | 0 | 1361 | 1361 | 0.000378009 | 0.182395689 | 0.623879783 | 0.004291971 |
| 19 | `cross_transfer_004` | `cross` | `transfer` | 4 | 1.2 | 0 | 1601 | 1592 | 0.000035405 | 0.002114987 | -0.028219935 | 0.004876997 |

---

## 5. 组中位数与冻结门判定

**组中位数（每法10帧，跨`star`/`cross`两形）**

| 指标 | `net_tto` | `transfer` | 非劣方向 | 结果 |
|---|---:|---:|---|---|
| `ee_roi` | 0.0005372665535086152 | 0.00007413253515641327 | `net_tto >= transfer` | 通过 |
| `core_cv` | 0.1421751597081289 | 0.002647001432099231 | `net_tto <= transfer` | **未通过** |
| `target_pearson` | 0.5965910145155511 | -0.04170489672780989 | `net_tto >= transfer` | 通过 |
| `zero_order_fraction` | 0.00455234816958593 | 0.0058344411721958445 | — | — |

**零级占比比值**

`R = median(zero_order_fraction[net_tto]) / median(zero_order_fraction[transfer]) = 0.00455234816958593 / 0.0058344411721958445 = 0.78025436116834`

`R = 0.78025436116834 < 0.90`：`zero_order_ratio_lt_0_90 = true`。

**门限检查汇总（`gate_verdict.json::checks`，独立复算一致）**

| 检查项 | 脚本值 | 独立复算 |
|---|---|---|
| `zero_order_ratio_lt_0_90` | `true` | `true` |
| `same_exposure` | `true` | `true` |
| `same_geometry` | `true` | `true` |
| `same_plates_sha` | `true` | `true` |
| `same_frame_count` | `true` | `true` |
| `saturated_px_zero` | `true` | `true` |
| `ee_roi_not_worse` | `true` | `true` |
| `target_pearson_not_worse` | `true` | `true` |
| `core_cv_not_worse` | `false` | `false` |
| `pass` | `false` | `false` |
| `verdict` | `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED` | `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED` |

**独立复算说明**：从`zero_order_pair_device/*.npy`原始帧与`capture_manifest.json`逐帧重新读取，使用冻结的`camera_xy.npy`、`target_star.npy`/`target_cross.npy`、冻结`denominators`与`target_phase_inversion_bench_capture_20261211.py::_group_metrics`重新计算指标；逐帧指标与manifest、组中位数与`gate_verdict.json`、`R`与`gate_verdict.json`的数值差均为0。复算进程退出码`0`。

---

## 6. 原始证据路径与文件校验

证据目录：`data/debug/target_phase_next_capture_20261215/zero_order_pair_device/`（24个文件：20帧`.npy` + 4个JSON）。

| 文件 | 大小(B) | SHA256 |
|---|---:|---|
| `config.json` | 9146 | `97fbe5041414b96e8282c1aca8a5ae4a2cf30feee69fd492059ced617b490a7c` |
| `capture_manifest.json` | 27736 | `01188a7447ecdb80759b07347238bac68b7e2089d08f4b2ce06b9a324c9d90f3` |
| `gate_verdict.json` | 1742 | `851cc90800fb88d9b7ecb1f9369a40a55410802ca752964fa8b63b126152b63b` |
| `device_release.json` | 259 | `f1aafb1b4f701660bf04bd2ce58c99b42efac27e8bbf5fc661d65363f4a74fcf` |

逐帧`.npy`文件SHA256记录在`capture_manifest.json::frames[*].sha256`，已逐帧独立核对一致。

**相位盘SHA256（来自v4既有文件，只校验未生成）**

| 盘 | gray993 SHA256 | phase SHA256 |
|---|---|---|
| `star_net_tto` | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` | `af4ef3afb34b2ef5eed598c038690b2ab0e78045c762b069734a3168b449a818` |
| `cross_net_tto` | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` | `79239983c855d7cfde89eda4921f3fa312520360e80ebd117836c6aa1b9dfc65` |
| `star_transfer` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | `6c9d2be677a0d995e355bc5f0d07abdb9230306a40c916779880d1a1bf95856c` |
| `cross_transfer` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | `14937fe61ac2e4797baaa259f6acefcf0723fd4a2a68a9610b346bc3a8d8c5ff` |

---

## 7. 设备释放审计

`data/debug/target_phase_next_capture_20261215/zero_order_pair_device/device_release.json`：

| 字段 | 值 |
|---|---|
| `released_at_utc` | `2026-12-16T02:14:36Z` |
| `release_sequence` | `SLM gray0 -> SLM close -> camera close -> bench.lock release` |
| `slm_closed` | `true` |
| `camera_closed` | `true` |
| `lock_released` | `true` |
| `capture_complete` | `true` |
| `errors` | `[]` |

采后核查：`.slim/bench.lock`不存在（`False`）；`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`不存在（`False`）。采后未重开设备、未追加设备探针、未重跑采集。

---

## 8. 局限与未决事项

1. 本次仅有每形每法5帧、共20帧的单轮采集，未做跨日或重复实验；结论仅对应冻结曝光`1.2 ms`、冻结几何与冻结平场分母原样沿用。
2. 冻结判定为`ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`，直接未通过项是`core_cv`非劣门：`net_tto`组中位数`0.1421751597081289`明显高于`transfer`组中位数`0.002647001432099231`。虽然零级占比比值`R=0.78025436116834<0.90`通过且`ee_roi`、`target_pearson`非劣通过，但按冻结判据任一项不过即不宣称零级抑制有效；本次未以扣背景、扣零级等诊断口径翻案，也未放宽任何门限。
3. 本次为唯一一次设备放行，已按冻结命令完成并释放；不因本报告落地而关闭issue #268，后续是否追加上机实验或调整方案须另行放行与另行立项。
