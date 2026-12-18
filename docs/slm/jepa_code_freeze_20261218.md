# JEPA 离线协议：代码冻结说明

冻结时的代码指纹。冻结后任何会影响结果的代码改动（数据生成、臂、指标、
统计、运行入口）都必须在此登记并说明是否重跑；纯注释、文档与报告层改动
只登记不重跑。

## 冻结时刻与指纹

- 冻结时刻：2026-12-18 14:38（本机时间），在 seed2/3/4 正式重跑之前。
- `src/ml/jepa/` 与 `scripts/ml/jepa/` 共 27 个 Python 文件的 blob 哈希清单：
  `docs/slm/frozen_code_fingerprint.txt`（`git hash-object` 口径，与行尾无关）。
- 冻结前已完成的改动（因此不在“冻结后改动”表内）：

| 文件 | 改动 | 影响 |
| --- | --- | --- |
| `scripts/ml/jepa/compare_arms.py` | 新增 `_load_rows`：臂目录缺席时回落到 `--alias` 指定的单文件基线 | 无，仅读取路径 |
| `scripts/ml/jepa/make_task_a_figures.py` | 图集别名/种子契约修正 | 无，只读产物 |
| `scripts/ml/jepa/generate_data.py` | 0 维 `sha256` 缓存命中修复 | 无，标签已生成并校验 |
| `scripts/ml/jepa/baseline_task_a.py` | 默认走冻结 `TaskAConfig`（`--subset 0`），与学习臂同场景编号 | 是：基线在本冻结之后才重跑，属正式产物 |

- 冻结之后除了新建本说明文件与指纹文件，`src/ml/jepa/`、`scripts/ml/jepa/`、
  `tests/ao_shaping/ml/jepa/` 没有任何改动。

## 冻结后已重跑的范围

| 改动 | 影响 | 处置 |
| --- | --- | --- |
| 无（冻结后学习臂与数据生成代码零改动） | — | seed2/3/4 与基线按冻结代码重跑 |

- 冻结之后 `scripts/ml/jepa/compare_arms.py` 有一处改动并**因此重跑统计**：
  `DIRECTION["shape_sum_delta"]` 由 `"lower"` 改为 `"higher"`。协议 §3.3 的
  口径是“越接近 0 越好”，而该量恒不为正（参照是理想二值目标掩膜），
  所以“更接近 0”等价于“更大”；原 `"lower"` 让单侧检验的方向反了。此改动
  只影响统计方向，不影响任何指标的数值、场景划分、臂的实现与训练，故只需
  重跑 `compare_arms.py`，学习臂与基线产物一律不动。依据见
  `docs/slm/jepa_task_a_metric_reference_20261218.md`。

## 不在此列

任务 A/B 的学习臂与基线由此前冻结的配置决定（协议 §3.2、§4.2），未在
冻结后修改。
