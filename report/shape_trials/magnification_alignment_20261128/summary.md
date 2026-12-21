# catA / catB / C06 倍率与归一化对齐审计（2026-11-28）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/magnification_alignment_audit_20261128.py`](../../../scripts/slm/magnification_alignment_audit_20261128.py)
> **复现命令**: `python scripts/slm/magnification_alignment_audit_20261128.py`
> **数据/关联脚本**: [`scripts/slm/capture_missing_data_unified_20261127.py`](../../../scripts/slm/capture_missing_data_unified_20261127.py)
> **运行环境**: 离线（AO_CPU_THREADS=4；只读仓库文本，无硬件窗口）
> **说明**: issue #156 倍率口径对齐审计：catA/catB/C06 权威数据源定义定位 0/3，归一化常数与相对差均为 null ⇒ FAIL_NOT_EVALUABLE，paired_closed_loop_planning_released=false；不编造数值。
<!-- provenance:end -->

## 1. 裁定

**FAIL（不可评估）**：三源归一化常数一致、相对差 `<= 0.05` 的判据当前不能计算，因此不放行后续 `paired_closed_loop` 规划。

- 已定位的数据源定义：`0 / 3`。
- `catA` / `catB` / `C06` 归一化常数：均为 `null`。
- 两两相对差：均为 `null`，不是 `0`，也不代表判据通过。
- 当前仅定位到计划、门控和测试中的名称引用；这些引用不是数据源映射或归一化定义。

## 2. 归一化常数表

| 数据源 | 定位状态 | 归一化常数 | 相对差 | 缺项 |
|---|---|---:|---:|---|
| `catA` | `not_located` | `null` | `null` | 数据源映射、定义与数值输入均缺失 |
| `catB` | `not_located` | `null` | `null` | 数据源映射、定义与数值输入均缺失 |
| `C06` | `not_located` | `null` | `null` | 数据源映射、定义与数值输入均缺失 |

## 3. 可核对证据

1. `../../../docs/dev/issue_validity_verdict_20261127.md` 的 §3.9 与 §6.1 给出任务名和 `<= 5%` 判据，但没有给出三个名称对应的路径、公式或数值输入。
2. `scripts/slm/capture_missing_data_unified_20261127.py` 只把该任务用作 stage D 的门控文字；`--confirm-magnification-alignment` 是操作员确认参数，不含三源常数。
3. 仓库内 `focal_magnification` 记录属于 #247 几何标定上下文，且既有记录明确写有缺失或反推状态；没有证据把它指派给 `catA`、`catB` 或 `C06`，故本报告不作该映射。
4. 本次文本审计扫描 `2714` 个文件，完整逐行命中与证据文件 SHA256 见 [`alignment.json`](alignment.json)。

## 4. 差异来源与阻塞项

当前不能列出“常数之间的数值差异来源”；能确认的是计算输入缺失：

- 缺少 `catA`、`catB`、`C06` 到既有数据目录或报告产物的权威映射。
- 缺少每个数据源的倍率/归一化公式、单位与数值输入。
- 未计算相对差；在常数与权威定义缺失时，不自行选择分母或配对方式。
- 因上述缺项，§3.9 所述“既有 docstring 冲突”未能在当前工作树中定位到可复核的三个定义。

## 5. 下一步

以下命令复跑本次缺项审计：

```powershell
$env:AO_CPU_THREADS='4'
.venv\Scripts\python.exe scripts\slm\magnification_alignment_audit_20261128.py
```

脚本只写本目录的 `alignment.json` 与本文件；在输入补齐前保持 `paired_closed_loop_planning_released=false`。补齐三源映射及数值输入后，还须把权威定义与冻结计算式接入分析，才能计算常数和相对差。
