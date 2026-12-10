# 冻结前向重标定三项修正的离线实施与验证（2026-12-10）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/validate_forward_recalib_20261210.py`](../../../scripts/slm/validate_forward_recalib_20261210.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/validate_forward_recalib_20261210.py --device cpu`
> **运行环境**: 离线；仅读 2026-11-28 采集与 2026-12-09 平场，未占用 SLM/CCD/激光
> **说明**: 冻结前向三项修正（PSF 低通、光瞳门控、跨曝光归一化）的离线实施与验证。
<!-- provenance:end -->

## 摘要

按《离线重标定分析（2026-12-10）》与《模型侧修正建议（2026-12-10）》的结论，在模型侧落地三项修正：点扩散函数的低通宽度、受照光瞳门控及其能量账本、跨曝光归一化。三项都只作用于已冻结的 `FrozenDefocusForward` 及其输入/输出层，没有新增第二套传播，也没有改动既有的判定阈值。离线验证使用 2026-11-28 的 8 组真实采集与 2026-12-09 的真实平场：定向测试 28 项全部通过，脚本对 8 组采集输出前后对照，跨曝光平场比值 0.8007 判为 warn。结论是修正本身可复现，但修正后模型与实测的窗口能量差仍然很大，不能据此宣称模型已在机上对齐。

## 一、改动

### 1. 点扩散函数低通宽度

新增 `src/ao_shaping/algorithm/signal_processing/psf_kernel.py`，把“存储参数”和“实际高斯标准差”分开：

- 历史 `sigma_ccd_px` 的核分母写成 `sigma_ccd_px / 2`，因此存储值 4.33 对应的实际标准差是 2.165  CCD 像元；`stored_to_actual_sigma_ccd_px` / `actual_to_stored_sigma_ccd_px` 明确这一换算。
- `sigma_from_fwhm_ccd_px((16, 14)) = (6.7946, 5.9453)`，与实测平场半高全宽 16×14 CCD 像元一致；按此设置部署目标实际标准差 `(6.79, 5.94)`，等效存储参数约 `(13.58, 11.88)`。
- 历史 12 抽头核对：以实际标准差 2.165 构造 25×25 核，实测核标准差为 `(2.1650, 2.1650)`；部署目标用 24 抽头（49×49）构造，实测 `(6.7756, 5.9381)`，与配置值相差 0.2% 以内。12 抽头会把标准差 6.79 截断在约 1.8σ，因此部署路径单独使用 24 抽头。

`FrozenDefocusParameters` 增加可选字段 `blaze_sigma_actual_ccd_px`，`from_dicts` / `to_dict` / `dataclasses.replace` 均可往返；`None` 时历史 25×25 路径逐位保持不变。`FrozenDefocusForward._build_blaze_kernel` 按配置选择路径，`conv2d` 补边由核尺寸推导，不再硬编码 12。部署检查点的 `sigma_ccd_px=0.0`，所以本次验证的“修正前”是没有低通的，而不是 4.33 的历史拟合值。

### 2. 受照光瞳门控与能量账本

新增 `src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py`，从 `bench_geometry.json` 读取半径：优先 `aperture_radius_panel_px`，回退 `panel_disc_radius`，两者缺失时报错；两份几何记录都给出 262.0 面板像元。JSON 不含圆心，因此沿用 `(1050.0, 712.5)`。`gates_from_bench_geometry` 用同一个半径和圆心生成两个独立实例，分别接到 `pupil_gate=`（命令相位门）与 `amplitude_gate=`（照明幅度门），避免两侧圆盘漂移。该圆盘面积约为 1920×1200 面板的 9.4%。

`src/ao_shaping/utils/wavefront/pupil_gate.py` 的 `PupilResidual` 在末尾追加 `phase_energy_inside_rad2` / `phase_energy_outside_rad2`（带默认值，保持原有 5 字段位置构造兼容），`pupil_residual` 返回环形区域内外平方和；`gate_energy_ledger` 再给出内侧能量占比与丢弃比例。同时去掉该文件原有的 UTF-8 BOM：此前 `test_forward_core_single_import.py` 因第 1 行的 BOM 报 `SyntaxError: invalid non-printable character U+FEFF`，本次改动后该项通过。

### 3. 跨曝光归一化

新增 `src/ao_shaping/algorithm/signal_processing/exposure_normalization.py`。暗电平按全帧统一基底 15 counts 扣除，不做逐像素暗场也不截断：`sum(frame) − 15 × 像素数`。在两张真实平场上得到 465,928（0.05 ms）与 1,492,217（0.20 ms），与分析报告表格逐项一致；每毫秒通量为 9,318,560 与 7,461,085，比值 0.8007。比值在 `[0.85, 1/0.85]` 内判 ok，在 `[0.6, 1/0.6]` 内判 warn，否则 reject；本次 0.8007 判 warn，含义是绝对每毫秒刻度有偏，结构类比较仍可用。

## 二、离线验证表

复现命令见第四节，原始数值见 `data/debug/forward_recalib_apply_20261210/validation.json`。表中 EE 为窗口能量占比，CV 为窗口变异系数，目标 Pearson 为预测帧与目标掩膜的相关，模型-实测 Pearson 为同一采集下预测帧与实测帧的相关；`丢弃` 为光瞳能量账本中被门控丢弃的相位平方比例。

| 采集 | EE 修正前 | EE 修正后 | EE 实测 | 目标 Pearson 前→后 | 模型-实测 Pearson 前→后 | 丢弃 |
|---|---:|---:|---:|---:|---:|---:|
| square_seed | 0.126 | 0.073 | 0.315 | 0.944→0.869 | 0.608→0.617 | 0.935 |
| square_final | 0.123 | 0.073 | 0.320 | 0.952→0.866 | 0.595→0.629 | 0.937 |
| triangle_seed | 0.105 | 0.042 | 0.277 | 0.935→0.793 | 0.778→0.751 | 0.956 |
| triangle_final | 0.103 | 0.042 | 0.281 | 0.943→0.800 | 0.822→0.750 | 0.957 |
| circle_seed | 0.118 | 0.064 | 0.324 | 0.953→0.881 | 0.734→0.717 | 0.949 |
| circle_final | 0.116 | 0.064 | 0.310 | 0.960→0.881 | 0.678→0.701 | 0.950 |
| star_seed | 0.100 | 0.041 | 0.260 | 0.917→0.808 | 0.794→0.863 | 0.908 |
| star_final | 0.099 | 0.042 | 0.261 | 0.916→0.813 | 0.798→0.860 | 0.911 |

跨曝光核对：0.05 ms 每毫秒通量 9,318,560，0.20 ms 每毫秒通量 7,461,085，比值 0.8007，判定 warn。

## 三、结论

1. 三项修正都已落到可调用的代码路径上，并有单元测试钉住数值口径：实际高斯标准差、11.88/13.58 等效存储参数、25×25 与 49×49 核宽度、光瞳半径与面积占比、能量账本求和、真实平场的两行通量与判定带。
2. 修正后窗口能量占比从 0.100–0.126 降到 0.041–0.073，与实测的 0.260–0.324 差距反而更大；模型-实测 Pearson 按形状有增有减（方形 +0.009 / +0.034，三角 −0.027 / −0.072，圆形 −0.017 / +0.023，星形 +0.069 / +0.062）。因此不能把这次改动表述为“全局更贴近实测”；它修正的是物理口径，不是重新拟合出的精度提升。目标 Pearson 普遍下降，是因为低通后的预测不再像原先那样“完美”复现目标形状，这与分析报告关于模型过度乐观的判断一致。
3. 光瞳账本显示 90.8%–95.7% 的命令相位落在受照圆盘之外，说明门控修正针对的是主要矛盾；但门控本身没有把窗口能量补到实测水平，仍需后续的光瞳内相位与幅度联合标定。
4. 跨曝光的 20% 偏差会影响 `diff_snr` 的绝对刻度但不影响结构比较；本次以 warn 记录，没有自动改写任何冻结判据（β 区间、余弦阈值、差值信噪比、漂移与饱和阈值均未改动）。

## 四、局限

- 圆心不是几何记录里的测量值，而是沿用 `(1050.0, 712.5)`；若后续测到新的光瞳圆心，需要同时更新相位门与幅度门。
- 门控是硬边圆盘，实测边界下降宽度约 30–37.5 面板像元，本次没有把该软化写入冻结前向。
- 点扩散函数用各向同性高斯近似实测平场的 16×14 半高全宽，未拟合翼部；核半宽 24 是按标准差截断误差选取，不是独立测量量。
- 曝光比值只来自 2026-12-09 批次的两张平场，且暗电平按中位数 15 counts 的统一基底处理；不同批次需重新核对。
- 本次没有重拟合检查点，也没有新增“目标→相位”训练对；收敛性问题不在这三项修正的范围内。

## 五、复现命令

```bash
# 定向测试（含曾因 BOM 失败的独立导入测试）
.venv/Scripts/python.exe -m pytest \
  tests/ao_shaping/algorithm/signal_processing/test_psf_kernel.py \
  tests/ao_shaping/algorithm/signal_processing/test_pupil_gate_geometry.py \
  tests/ao_shaping/algorithm/signal_processing/test_exposure_normalization.py \
  tests/ao_shaping/algorithm/signal_processing/test_psf_forward_wiring.py \
  tests/ao_shaping/algorithm/test_forward_core_single_import.py -q

# 静态检查
.venv/Scripts/python.exe -m ruff check <本次改动的十个文件>
.venv/Scripts/python.exe -m py_compile <本次改动的十个文件>

# 8 组采集的前后对照与曝光核对（离线，不打开设备）
.venv/Scripts/python.exe scripts/slm/validate_forward_recalib_20261210.py --device cpu
```

执行结果：`28 passed in 18.36s`，`PYTEST_EXIT=0`；`RUFF_EXIT=0`，`PYCOMPILE_EXIT=0`；验证脚本 `EXIT=0`。本机偶发的 `Windows fatal exception: code 0xc0000139` 只影响进程退出阶段，判定只看 pytest 汇总行。

## 六、产物清单

- `src/ao_shaping/algorithm/signal_processing/psf_kernel.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/exposure_normalization.py`（新增）
- `src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py`（修改）
- `src/ao_shaping/utils/wavefront/pupil_gate.py`（修改：能量账本字段与 BOM 清除）
- `scripts/slm/validate_forward_recalib_20261210.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_psf_kernel.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_pupil_gate_geometry.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_exposure_normalization.py`（新增）
- `tests/ao_shaping/algorithm/signal_processing/test_psf_forward_wiring.py`（新增）
- `data/debug/forward_recalib_apply_20261210/validation.json`（验证原始数值）
- 本报告：`report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md`
