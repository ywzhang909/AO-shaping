"""Offline, fail-closed audit for issue #156 magnification alignment.

The audit deliberately does not infer an alias for catA/catB/C06.  A numeric
constant is emitted only when an authoritative source definition and its
numeric inputs are present in the repository.  No device modules are imported.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ANALYSIS_DATE = "2026-11-28"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "report/shape_trials/magnification_alignment_20261128"
SCRIPT_KEY = "scripts/slm/magnification_alignment_audit_20261128.py"
SEARCH_ROOTS = ("docs/dev", "report/shape_trials", "scripts", "src", "tests")
SOURCE_NAMES = ("catA", "catB", "C06")
TEXT_SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".csv"}
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "node_modules", "graphify-out"}
EVIDENCE_FILES = (
    "docs/dev/issue_validity_verdict_20261127.md",
    "scripts/slm/capture_missing_data_unified_20261127.py",
    "docs/dev/issue238_issue247_capture_scripts_20261120.md",
    "docs/dev/next_experiment_plan_issue247_mapping_validation_20261121.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def head_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def iter_text_files():
    for relative_root in SEARCH_ROOTS:
        search_root = ROOT / relative_root
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if OUT_DIR == path or OUT_DIR in path.parents:
                continue
            if any(part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts):
                continue
            yield path


def find_tokens(tokens: tuple[str, ...]) -> tuple[list[dict], int]:
    patterns = {token: re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])") for token in tokens}
    hits: list[dict] = []
    scanned_files = 0
    for path in iter_text_files():
        scanned_files += 1
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for line_number, line in enumerate(lines, start=1):
            matched = [token for token, pattern in patterns.items() if pattern.search(line)]
            if matched:
                hits.append(
                    {
                        "path": path.relative_to(ROOT).as_posix(),
                        "line": line_number,
                        "tokens": matched,
                        "text": line.strip(),
                    }
                )
    return hits, scanned_files


def build_summary(result: dict) -> str:
    rows = []
    for name in SOURCE_NAMES:
        source = result["sources"][name]
        rows.append(
            f"| `{name}` | `{source['status']}` | `null` | `null` | "
            "数据源映射、定义与数值输入均缺失 |"
        )
    return f"""# catA / catB / C06 倍率与归一化对齐审计（{ANALYSIS_DATE}）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/magnification_alignment_audit_20261128.py`](../../../scripts/slm/magnification_alignment_audit_20261128.py)
> **数据/关联脚本**: [`issue_validity_verdict_20261127.md`](../../../docs/dev/issue_validity_verdict_20261127.md)；[`capture_missing_data_unified_20261127.py`](../../../scripts/slm/capture_missing_data_unified_20261127.py)
> **运行环境**: 纯离线；未占用 SLM / CCD / 激光。
> **说明**: 本报告只审计仓库内可定位的定义与数值输入；未把计划中的名称推断为任何既有数据集，未改判冻结判据。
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
{chr(10).join(rows)}

## 3. 可核对证据

1. `docs/dev/issue_validity_verdict_20261127.md` 的 §3.9 与 §6.1 给出任务名和 `<= 5%` 判据，但没有给出三个名称对应的路径、公式或数值输入。
2. `scripts/slm/capture_missing_data_unified_20261127.py` 只把该任务用作 stage D 的门控文字；`--confirm-magnification-alignment` 是操作员确认参数，不含三源常数。
3. 仓库内 `focal_magnification` 记录属于 #247 几何标定上下文，且既有记录明确写有缺失或反推状态；没有证据把它指派给 `catA`、`catB` 或 `C06`，故本报告不作该映射。
4. 本次文本审计扫描 `{result['search']['scanned_files']}` 个文件，完整逐行命中与证据文件 SHA256 见 [`alignment.json`](alignment.json)。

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
.venv\\Scripts\\python.exe scripts\\slm\\magnification_alignment_audit_20261128.py
```

脚本只写本目录的 `alignment.json` 与本文件；在输入补齐前保持 `paired_closed_loop_planning_released=false`。补齐三源映射及数值输入后，还须把权威定义与冻结计算式接入分析，才能计算常数和相对差。
"""


def main() -> None:
    hits, scanned_files = find_tokens(SOURCE_NAMES)
    focal_hits, _ = find_tokens(("focal_magnification",))
    sources = {
        name: {
            "status": "not_located",
            "authoritative_data_path": None,
            "definition": None,
            "normalization_constant": None,
            "unit": None,
            "numeric_inputs": None,
            "relative_differences": {other: None for other in SOURCE_NAMES if other != name},
            "missing": [
                "authoritative source-to-data mapping",
                "magnification/normalization definition",
                "numeric inputs and units",
            ],
        }
        for name in SOURCE_NAMES
    }
    evidence = {}
    for relative_path in EVIDENCE_FILES:
        path = ROOT / relative_path
        evidence[relative_path] = {
            "exists": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
        }
    result = {
        "schema": "ao_shaping.shape_trials.magnification_alignment/1",
        "analysis_date": ANALYSIS_DATE,
        "issue": "#156",
        "repository": {"head": head_commit()},
        "execution": {
            "mode": "offline",
            "hardware_used": False,
            "devices_opened": [],
            "script": SCRIPT_KEY,
        },
        "search": {
            "roots": list(SEARCH_ROOTS),
            "tokens": list(SOURCE_NAMES),
            "scanned_files": scanned_files,
            "excluded_output_directory": OUT_DIR.relative_to(ROOT).as_posix(),
            "hits": hits,
            "unassigned_focal_magnification_hits": focal_hits,
        },
        "located_source_definition_count": 0,
        "sources": sources,
        "criterion": {
            "description": "three-source normalization constants agree within relative difference <= 0.05",
            "relative_difference_threshold": 0.05,
            "evaluable": False,
            "pass": False,
            "result": "FAIL_NOT_EVALUABLE",
            "reason": "0/3 authoritative source definitions and 0/3 normalization constants located",
        },
        "paired_closed_loop_planning_released": False,
        "blocking_missing_items": [
            "catA/catB/C06 authoritative source-to-data mappings",
            "per-source magnification/normalization formulas, units and numeric inputs",
            "locatable docstrings for the alleged three-source conflict",
        ],
        "evidence_files": evidence,
    }
    (OUT_DIR / "alignment.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "summary.md").write_text(build_summary(result), encoding="utf-8")
    print(json.dumps({"result": result["criterion"]["result"], "located_sources": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
