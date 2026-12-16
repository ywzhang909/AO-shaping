# 纵轴半平面边界加密重跑离线诊断报告（2026年12月16日）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py`](../../../scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py`
> **数据/关联脚本**: [`scripts/slm/verify_halfplane_dense_raw_20261216.py`](../../../scripts/slm/verify_halfplane_dense_raw_20261216.py)
> **数据/关联脚本**: [`tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py`](../../../tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py)
> **数据/关联脚本**: [`tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py`](../../../tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py)
> **运行环境**: 离线；只读12月16日加密重跑与12月15日原采样原始帧、清单与释放记录，未占用SLM/CCD/激光
> **说明**: 纵轴半平面边界加密重跑离线诊断：保持两批硬失败，加密后两遍半径差55.218901px超4px、第二遍曲线拟合稳定性20.362895%超10%；5种十五像素起点降采样显示半径估计对起点敏感，仅作诊断不翻案；两组后续实验不依赖失败半径，按裁定未启动。
<!-- provenance:end -->

## 摘要

按用户裁定，本次仅做离线诊断：不开设备、不取锁、不启动刀口复测与零级抑制对照，不放宽冻结判据，也不重新冻结方案。对`data/capture/halfplane_boundary_20261216_y_dense1/`的519个原始帧、清单与释放记录做了独立复算，并与12月15日原采样逐项对照。

结论：12月16日加密重跑的冻结裁决维持`PUPIL_RADIUS_HARD_FAIL`。514个扫描帧中，第一遍拟合半径230.931757px、第二遍175.712856px，两遍差55.218901px，超过4px门限；第二遍曲线拟合稳定性因`|R_quad-R_lin|/R_lin=20.362895%`超过10%而失败。5%下降位置`d*`两遍差2.633675px，仍在4px门限内。加密确实把平台区与过渡区采样点由19/16点提高到94/76点，但没有消除拟合敏感性。用3px数据按5种起点降采样至15px仅作诊断：半径极差第一遍29.014672px、第二遍41.700157px，均远超4px；这不是5次独立采集，不能据此重判或外推。刀口复测与零级抑制对照均不读取失败半径链路，但遵裁定仍未启动。

## 1 任务范围与设备边界

- 数据源：12月16日加密重跑目录`data/capture/halfplane_boundary_20261216_y_dense1/`，对照目录`data/capture/halfplane_boundary_20261215_y/`。
- 设备边界：全程离线只读。未打开SLM、CCD或激光，未获取`bench.lock`，未运行任何采集脚本；原采集目录只读，未覆盖或修改。
- 冻结边界：`scripts/slm/hwverify_halfplane_20261214.py`保持原样，SHA256为`c4747c6a5cc365abdeb8296b1317236e08f72385761ad18402a0bdd3ca7a6476`，与加密重跑溯源记录一致；所有门限、预注册和裁决原文未改。

## 2 证据清单与复算方法

- 原始帧身份与设备释放复算脚本：[`scripts/slm/verify_halfplane_dense_raw_20261216.py`](../../../scripts/slm/verify_halfplane_dense_raw_20261216.py)，定向测试[`test_verify_halfplane_dense_raw_20261216.py`](../../../tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py)，证据`data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json`。
- 拟合、漂移与降采样诊断脚本：[`scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py`](../../../scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py)，定向测试[`test_diagnose_halfplane_y_dense_fit_20261216.py`](../../../tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py)，证据`data/debug/target_phase_next_capture_20261216/fit_diagnosis/fit_diagnosis.json`。
- 复算方法：通过`importlib`按路径加载冻结脚本，仅把`SWEEP_Y`赋值为`(420,1190,3)`，不复制或改写判据。冻结脚本不保存逐点一级窗能量，故从原始`.npy`帧用冻结模块的`S2B1._first_order_peak`与`S2B1._window_energy`重算；重算拟合与两份`summary.json`的全部数值和布尔项差异为0.0，日志抽查能量最大差为0.0。
- 前序诊断依据：[12月15日既有采集证据离线核验与复算报告](../target_phase_existing_analysis_20261215/README.md)§7。

## 3 原始帧、曝光与设备释放核验

| 项目 | 12月16日加密重跑 | 12月15日原采样 |
|---|---|---|
| 帧数 | 519个`.npy`＝514扫描帧（每遍257）＋5参考帧 | 109个`.npy`＝104扫描帧（每遍52）＋5参考帧 |
| 帧形状与类型 | `(1944,2592)`，`uint16` | `(1944,2592)`，`uint16` |
| 帧集合SHA256 | `6f9935839f3e6d1268ea71bd68d10410d64d0852e4531224893781722675a4c0` | 本次未纳入集合哈希对照 |
| `halfplane_manifest.json` SHA256 | `3d857c8ac0a6f3d3d28a96401616c46c5c35d63fbd3323999ee6a96b2d9e8dca` | `6f8ac69077ab24d8cb6c96618091a9f9a6d9a3793082cb4c46b1605238681359` |
| `config.json` SHA256 | `58827cf062f0112916b28874becd47c98b8281c846154402d498b15b7f331bc2` | `8d183a44a355576fc1494098f76b84c312f668157bc168400a414f690c01786c` |
| 饱和复算 | 饱和像素0、饱和帧0，最大像素值3718 | 饱和像素0、饱和帧0 |
| 曝光 | 起始0.02ms，平场调至0.047ms | 起始0.02ms，平场调至0.034ms |

曝光调整时点：清单`exposure.tune.history`只有0.02ms与0.047ms两档，平场峰值分别为1186与2833 counts，均无饱和像素；日志给出平场行`exp=0.0470ms`与预检行，扫描期间没有新的曝光调整行。3px网格共514帧，日志每30px抽样打印一遍各26行，其余462帧未逐帧打印曝光，因此“扫描中曝光恒定”只能由清单无后续调整间接推断，不能由日志逐帧证明。

设备与释放：`halfplane_manifest.json.cleanup`与`device_release.json`的`slm_closed`、`camera_closed`、`lock_released`均为true，释放时间为`2026-12-16T01:45:40+00:00`；最终只读检查设备互斥锁文件不存在。SLM SDK只`open`一次且成功，标识`22030108`，无`-10002`。激光没有独立占用或释放字段；可证证据为`config.devices_planned.laser_nm=1064`、`optical_path_record.slm.wavelength_nm=1064`与平场峰值2833 counts，不能据此证明激光开关时序或联锁状态。

## 4 两遍拟合、覆盖与漂移量化

### 4.1 曲线拟合稳定性C5b两项

门限：半径相对差不超过10%，中心绝对差不超过40px。“冻结分母”列为按冻结脚本最大值口径复核的相对差。

| 数据与遍次 | `R_quad` | `R_lin` | 相对差 | 冻结分母口径 | `cx_quad` | `cx_lin` | `|Δcx|` | C5b |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 12月16日第一遍 | 230.931757 | 216.142830 | 6.842201% | 6.404025% | 744.532340 | 769.863160 | 25.330820px | 通过 |
| 12月16日第二遍 | 175.712856 | 220.641944 | 20.362895% | 20.362895% | 777.611797 | 749.806198 | 27.805599px | 失败：半径项超限 |
| 12月15日第一遍 | 226.888499 | 255.886624 | 11.332411% | 11.332411% | 767.774542 | 743.460174 | 24.314368px | 失败：半径项超限 |
| 12月15日第二遍 | 222.421262 | 231.664123 | 3.989768% | 3.989768% | 764.899939 | 751.427774 | 13.472165px | 通过 |

两批次都出现“一遍过、一遍不过”，但失败遍次相反；12月16日的超限幅度更大。中心项两遍都未超40px，因此失败来自半径拟合而非中心拟合。12月16日两遍RMS残差比例第一遍0.019922/0.022676、第二遍0.021319/0.023779，均小于5%。

### 4.2 半径、中心与5%下降位置联动

| 指标 | 12月16日加密重跑 | 12月15日原采样 |
|---|---:|---:|
| 第一遍半径 | 230.931757px | 226.888499px |
| 第二遍半径 | 175.712856px | 222.421262px |
| 半径比 | 1.314256 | 1.020085 |
| 两遍半径差 | 55.218901px，超4px | 4.467237px，超4px |
| 第一遍中心 | 744.532340 | 767.774542 |
| 第二遍中心 | 777.611797 | 764.899939 |
| 两遍中心差 | 33.079456px | 2.874604px |
| 第一遍先验偏差 | 79.967660px | 56.725458px |
| 第二遍先验偏差 | 46.888203px | 59.600061px |
| 第一遍`d*` | 989.260616px | 996.208722px |
| 第二遍`d*` | 986.626941px | 995.300492px |
| 两遍`d*`差 | 2.633675px，通过 | 0.908230px，通过 |

先验中心为`(1320,824.5)`。12月16日第一遍偏差79.967660px接近80px上限，第二遍46.888203px；两遍半径一起变化时中心也移动33.079456px，而`d*`几乎不变，说明下降尾部位置稳定、半高段形状估计不稳定。

### 4.3 平台区、过渡区与下降支覆盖

| 指标 | 12月16日加密重跑 | 12月15日原采样 |
|---|---:|---:|
| 平台区`420–700`点数 | 94 | 19 |
| 过渡区`824.5–1050`点数 | 76 | 16 |
| 尾部`>1050`点数 | 46 | 9 |
| 第一遍`x95`、`x50`、`x5/d*` | 504.755599、761.079767、989.260616 | 456.084586、733.965875、996.208722 |
| 第二遍`x95`、`x50`、`x5/d*` | 437.728438、743.934620、986.626941 | 445.786290、751.982094、995.300492 |
| 第一遍`x95–x50`点数 | 85 | 18 |
| 第二遍`x95–x50`点数 | 102 | 21 |
| `E≥0.95·Emax`高平台点数 | 第一遍32、第二遍20 | 第一遍2、第二遍3 |

加密确实覆盖了前序报告要求的平台到半高过渡区，平台点数由19增至94、过渡区由16增至76、下降支`x95–x50`由18/21点增至85/102点。但加密后平台段能量并非单调，标准差第一遍78807 counts、第二遍97258 counts，增加点数没有自动消除曲线拟合敏感性。

### 4.4 强度与位置漂移

12月16日两遍同边界一级窗能量比（第二遍/第一遍）：平台区均值比0.979543、中位数比0.965957；过渡区0.968072、1.002735；尾部1.106813、1.106580；全段0.971394。逐点比值中位数平台0.966398、过渡0.977801、尾部1.097618。12月15日对应平台1.0170、过渡1.0006、尾部0.9266、全段1.0190。两批次的尾部漂移方向相反，且12月16日平台段逐点比值范围较宽`[0.853441,1.208787]`。

位置漂移：12月16日`d*`差-2.633675px；一级峰（倾斜参考）差`(+0.225086,+0.448020)px`；一级窗能量质心平均差`(+0.251236,-0.485628)px`，平均绝对差`0.347719/1.081526px`；一级窗峰值坐标平均差`(+0.431907,-0.933852)px`，平均绝对差`7.428016/7.509728px`，尾部低信噪处最大88/90px。12月15日`d*`差-0.908230px，一级峰差`(+0.082506,+0.757559)px`，能量质心平均差`(-0.139693,+0.402986)px`。窗口内峰值抖动主要出现在尾部低信噪段，`d*`邻域差在1px到2px量级。

![两遍能量曲线与12月15日对照](figures/fig01_energy_curves_dense_vs_1215.png)

![二次与线性拟合对照](figures/fig02_quad_vs_lin_fits.png)

![两遍漂移与位置量](figures/fig03_pass_drift_and_positions.png)

## 5 三像素数据降采样至十五像素的敏感性诊断

仅作诊断：把12月16日3px曲线按`offset=0,3,6,9,12`取点形成15px子网格，重新计算冻结拟合量；不改判据、不改采集裁决，也不代表5次独立采集。

| 遍次 | 指标 | offset0 | offset3 | offset6 | offset9 | offset12 | 极差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第一遍 | `R_quad` | 232.397 | 245.596 | 228.415 | 216.581 | 219.107 | 29.014672px |
| 第一遍 | `R_lin` | 213.250 | 223.960 | 212.460 | 213.617 | 214.539 | 11.499520px |
| 第一遍 | 半径相对差 | 8.979% | 9.661% | 7.509% | 1.387% | 2.129% | 最大9.660734% |
| 第一遍 | `|Δcx|` | 25.989 | 41.233 | 20.930 | 10.983 | 21.812 | 最大41.232657px |
| 第二遍 | `R_quad` | 211.403 | 186.278 | 169.703 | 180.136 | 未收敛 | 41.700157px |
| 第二遍 | `R_lin` | 231.068 | 201.910 | 172.726 | 240.759 | 226.890 | 68.033075px |
| 第二遍 | 半径相对差 | 8.510% | 7.742% | 1.750% | 25.180% | 未收敛 | 最大25.180077% |
| 第二遍 | `|Δcx|` | 21.166 | 17.570 | 23.895 | 32.739 | 未收敛 | 最大32.739333px |

第一遍5个起点中C5b通过4个，offset3因`|Δcx|=41.232657px`超过40px失败；半径相对差最高9.660734%，仍在10%内。第二遍通过3个，offset9因半径相对差25.180077%失败，offset12的二次拟合因初值越界未收敛。第一遍半径极差是4px门限的7.254倍，第二遍是10.425倍；线性半径极差分别是2.875倍与17.008倍。`d*`极差第一遍4.626240px、第二遍3.170738px。这说明在同一批3px数据上，仅改变15px子网格起点就能让半径估计跨越门限区间，拟合结果对采样相位敏感；但它不是独立重采，不能证明未来采集必然稳定或必然失败，也不能作为翻案依据。

![降采样起点敏感性](figures/fig04_downsampling_offsets.png)

## 6 两组后续实验对失败半径的实际依赖

- 刀口复测：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`只读复用冻结脚本与预注册，先验半径`R_PRIOR=262.0`和先验中心`(1050,712.5)`来自独立预注册，不读取`halfplane_manifest.json`、`r_star`、`cx`或`d*`。`G6`是`s∈[5,70]`内的模拟可辨识门，`V8`是跨轴形状比门，不是半平面半径门。12月16日半径失败不使刀口复测前提失效；唯一提示是机上`s`超出设计区间时设计不适用，且`G6`通过不等于真实可辨识。
- 零级抑制同曝光配对：`scripts/slm/zero_order_suppression_pair_20261215.py`只读既有第四版冻结配置、清单与四个相位盘，目标中心`(1654.8,1107.1)`、零级盘中心`(1234,1106)`、半径40px均为独立冻结几何；判据中的`R`是零级能量占比中位数比，不是光瞳半径。该组不读取半平面结果，因此在各自设计检查与门限下可独立判定。

两组都没有“必须先解决失败半径”的代码依赖；但按本次裁定，设备未放行，两者均未启动。

## 7 可证与不明

可证：

- 复算能量与日志抽样最大差0.0，复算拟合与两份摘要全部差0.0，冻结脚本哈希一致。
- 12月16日第一遍C5b通过、第二遍因半径相对差20.362895%失败；两遍半径差55.218901px超4px，`d*`差2.633675px通过。
- 加密把平台、过渡区与下降支点数显著提高，但拟合对15px子网格起点敏感。
- SLM与CCD释放三项均为true，互斥锁已清；无`-10002`。

不明：

- 扫描期间逐帧曝光是否恒定：清单支持间接推断，日志没有逐帧曝光字段。
- 激光开关时序与联锁状态：记录没有独立激光占用/释放字段。
- 平台段起伏与两遍能量漂移的物理根因：不能由离线数据区分激光功率漂移、零级泄漏、散斑或相位误差。
- 降采样5种起点不是5次独立采集，不能外推未来机上的稳定性。
- 未做设备侧验证，不对设备状态或未来复现性作结论。

## 8 最小下一步建议

1. 维持12月16日`PUPIL_RADIUS_HARD_FAIL`与12月15日原hard_fail结论，两批证据并列保留；不以降采样诊断重判、不放宽门限、不重新冻结。
2. 按本次裁定继续不启动刀口复测与零级抑制对照，直到用户另行放行设备。
3. 若日后放行设备，两组可各自按已冻结门限独立进行，不需要先取得#267半径结论；这属于后续放行决策，本次不执行。
4. 归档本报告、四张图和两份证据JSON；所有代码与报告只提交本任务路径，不push。

## 9 可复核命令与产物

```powershell
# 原始帧、饱和、曝光与释放核验
.venv\Scripts\python.exe scripts/slm/verify_halfplane_dense_raw_20261216.py
# EXIT=0

.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py -q --disable-warnings
# 4 passed in 1.22s，PYTEST_EXIT=0

# 拟合、漂移与降采样诊断
.venv\Scripts\python.exe scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py
# EXIT=0

.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py -q --disable-warnings
# 5 passed in 2.23s，PYTEST_EXIT=0

# 两项定向测试合并重跑（脚本修订后）
.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py -q --disable-warnings
# 9 passed in 3.96s，PYTEST_EXIT=0

# 溯源登记校验
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
# SYNC_CHECK_EXIT=0

.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q --disable-warnings -k halfplane_y_dense_offline_diagnosis
# 4 passed，1486 deselected，PYTEST_EXIT=0
# 说明：全量溯源测试另有20项既有失败，均为其他未登记报告，与本任务无关。

# 代码风格
ruff check scripts/slm/verify_halfplane_dense_raw_20261216.py scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py
# All checks passed!，RUFF_EXIT=0

# 报告渲染与本地发布
.venv\Scripts\python.exe scripts/report/render_report_artifact.py report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md
# 内联4张图，RENDER_EXIT=0
# publish_artifact({"file_path": ".../README.artifact.html"})，版本1
```

本地发布地址：`http://127.0.0.1:3425/a/4u2ut7djpqwbhn53zwgxipl6cm/`（本机私有）。

产物：

- 证据：`data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json`、`data/debug/target_phase_next_capture_20261216/fit_diagnosis/fit_diagnosis.json`及同目录逐项指标JSON。
- 图件：`figures/fig01_energy_curves_dense_vs_1215.png`至`figures/fig04_downsampling_offsets.png`。
- 本报告只做离线复核，未生成新的采集目录。

## 10 任务项与完成状态

| 任务项 | 状态 |
|---|---|
| 核对graphify规则、报告规约与冻结脚本能量提取路径 | 完成 |
| 独立复算519帧、帧集合SHA、饱和、曝光时序与释放记录 | 完成 |
| 两遍C5b两项、半径中心联动、`d*`、平台过渡区、强度与位置漂移量化 | 完成 |
| 3px数据5起点降采样至15px的敏感性诊断 | 完成 |
| 刀口复测与零级抑制对失败半径的依赖核查 | 完成 |
| 中文报告、图表、溯源登记与本地发布 | 完成 |
| 仅本任务路径提交，不push | 完成 |
