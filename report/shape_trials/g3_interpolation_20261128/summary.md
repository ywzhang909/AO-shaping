# G3 `cv_phase` / `cv_intensity` 插值对比审计（2026-11-28）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/g3_interpolation_audit_20261128.py`](../../../scripts/slm/g3_interpolation_audit_20261128.py)
> **复现命令**: `python scripts/slm/g3_interpolation_audit_20261128.py`
> **运行环境**: 离线（AO_CPU_THREADS=4；只读仓库文本与既有 sim2f 数据，无硬件窗口）
> **说明**: issue #233 G3 插值对比审计：cv_phase/cv_intensity 实现定位 0/2、共同 sim2f 配对样本 0 ⇒ FAIL_NOT_EVALUABLE，g3_passed=false；不生成仿真改善量，G1+G3+G4 门控保持关闭。
<!-- provenance:end -->

## 1. 裁定

**FAIL（不可评估）**：当前不能给出 `cv_phase` 与 `cv_intensity` 的择优结论，G3 不放行。

- 候选实现定位：`0 / 2`。
- 同一 sim2f 数据上的候选配对样本：`0` 条已定位记录。
- 可选候选：`null`；所有候选性能值均为 `null`，不是 `0`。
- 搜索到的 `cv_phase` / `cv_intensity` 文字只来自 #233 计划，不是实现或数据。

## 2. 量化对比表

| 候选 | 实现已定位 | 同一 sim2f 配对样本 | 性能值 | 是否择优 |
|---|---:|---:|---:|---|
| `cv_phase` | 0 | 0 | `null` | `null` |
| `cv_intensity` | 0 | 0 | `null` | `null` |

表中的 `0` 是本次定位数量，不表示算法误差、相关性或运行时间为零。由于两候选没有共同输入及配对输出，不能计算差值、相对改善或排序。

## 3. 现有 sim2f 实现的边界

1. `src/ml/sim2f/optics.py::Sim2f._lut_round_trip` 使用 `lut_gamma`、`lut_phase_max_rad` 与 `gray_levels` 完成 gamma 形式的相位—灰度—相位往返；它不是 `cv_phase` 或 `cv_intensity` 插值实现。
2. `src/ml/sim2f/config.py::OpticsErrors` 明确记录 `lut_table` 未携带，当前只建模 generalised gamma 形式。因此不能把该路径改名后当作任一候选。
3. 数据清单检查定位到 `25` 个路径名含 `sim2f` 的既有文件，但没有定位到同时包含两候选结果的数据契约。路径清单见 [`compare.json`](compare.json)；仅含 `sim2f` 的文件名不证明其适用于 G3。
4. 本次文本审计扫描 `2989` 个文件，逐行命中与证据文件 SHA256 见 `compare.json`。

## 4. 缺项

- `cv_phase` 的实现、输入节点、相位 wrap 与外推规则。
- `cv_intensity` 的实现、输入节点、强度到相位的映射与外推规则。
- 同一 sim2f 输入下两候选的配对输出及参考值。
- G3 的量化指标与择优阈值；现有 #233 的 freeform 验证集判据不能自动替代 G3 插值对比判据。

## 5. 下一步

先补齐上述实现与共同数据，再在同一输入上计算配对指标并冻结择优规则。以下命令复跑本次缺项审计：

```powershell
$env:AO_CPU_THREADS='4'
.venv\Scripts\python.exe scripts\slm\g3_interpolation_audit_20261128.py
```

脚本只写本目录的 `compare.json` 与本文件；输入补齐前保持 `g3_passed=false` 和 `slm_nonlinearity_integration_released=false`。补齐实现与数据后，还须扩展本脚本读取候选输出并计算冻结指标，才能得到择优结论。
