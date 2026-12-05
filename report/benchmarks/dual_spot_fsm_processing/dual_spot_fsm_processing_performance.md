# dual_spot_fsm processing 后端逐帧耗时

<!-- provenance:start -->
> **生成脚本**: [`scripts/generate_processing_backend_report.py`](../../../scripts/generate_processing_backend_report.py)
> **复现命令**: `python scripts/generate_processing_backend_report.py`
> **运行环境**: 离线
> **说明**: dual_spot_fsm processing 逐帧热路径 NumPy/Numba/Cython 三后端耗时（2592x1944 与 400x400，uint8/uint16）；Cython 扩展需先 build_ext --inplace；.pyd 被 .gitignore 忽略
<!-- provenance:end -->

## 结论

`process_frame` 逐帧中位耗时相对 NumPy 融合基线：2592×1944 全帧 uint8 由 cython 取得 4.78×；2592×1944 全帧 uint16 由 numba 取得 4.74×；400×400 ROI uint8 由 numba 取得 3.94×；400×400 ROI uint16 由 numba 取得 3.04×。

## 环境

| 项目 | 值 |
|------|----|
| Python | 3.13.2 |
| numba | 0.65.1 |
| Cython | 3.2.4 |
| available_backends() | `['cython', 'numba', 'numpy']` |

## 计时方法

- 图像：`np.random.default_rng(42).integers(0, full_scale+1)`，按用例尺寸与 dtype 生成（固定种子，可复现）。
- 暗场：常量偏移的同尺寸数组（偏移 5，无随机成分）。
- 阈值：`threshold = 40`（0..255 标度；uint16 内部按 65535/255 放大为 10280）。
- 计时对象：公开 API `process_frame(image, dark, threshold)` 端到端，含阈值换算与 `SpotResult` 构造。
- 每个后端先预热 W 次（已含 Numba JIT 与 Cython 扩展导入），再计时 R 次，取每次 `time.perf_counter()` 的中位数。
- 用 `set_backend(name)` 强制后端；全部用例后 `set_backend(None)` 恢复自动选择。

### 预热 / 计时次数

| Case | W（预热） | R（计时） |
|------|-----------|-----------|
| 2592×1944 全帧 | 3 | 15 |
| 400×400 ROI | 5 | 40 |

## 耗时表

| Case | dtype | NumPy (ms) | Numba (ms) | Cython (ms) | Numba vs NumPy | Cython vs NumPy |
|------|-------|------------|-----------|------------|----------------|-----------------|
| 2592×1944 全帧 | uint8 | 66.73 | 21.17 | 13.95 | 3.15× | 4.78× |
| 2592×1944 全帧 | uint16 | 76.86 | 16.21 | 19.03 | 4.74× | 4.04× |
| 400×400 ROI | uint8 | 1.09 | 0.28 | 0.28 | 3.94× | 3.83× |
| 400×400 ROI | uint16 | 1.64 | 0.54 | 0.77 | 3.04× | 2.14× |

## 后端可用性

- 三个后端全部可用，无 N/A。

## 说明

- Cython 后端需先编译原生扩展：`cd src/ao_shaping/tools/dual_spot_fsm` 后用本仓库 venv 执行 `python setup.py build_ext --inplace`。
- 编译产出的 `.pyd` 被 `.gitignore` 忽略，因此全新检出时 Cython 后端不可用，自动回退 Numba/NumPy，对应的 Cython 数值一致性测试按设计跳过。
- 上表数字为本机中位耗时（原始样本见 `report/benchmarks/dual_spot_fsm_processing/dual_spot_fsm_processing_performance_results.json`）；改动机器后重跑 `python scripts/generate_processing_backend_report.py` 即可复现。
- 全帧用例单次成本高，R 相对 ROI 小；若机器更慢可进一步降低 R 并同步记录。
