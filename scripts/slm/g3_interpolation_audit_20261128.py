"""Offline, fail-closed audit for issue #233 G3 interpolation comparison.

No synthetic replacement is created for cv_phase or cv_intensity.  The script
reports missing implementations/data as null and never turns the absence of a
comparison into an algorithm-selection result.  No device modules are imported.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ANALYSIS_DATE = "2026-11-28"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "report/shape_trials/g3_interpolation_20261128"
SCRIPT_KEY = "scripts/slm/g3_interpolation_audit_20261128.py"
SEARCH_ROOTS = ("docs/dev", "report", "scripts", "src", "tests")
CANDIDATES = ("cv_phase", "cv_intensity")
TEXT_SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".csv"}
DATA_SUFFIXES = {".json", ".npz", ".npy", ".pkl", ".pt", ".pth", ".csv"}
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "node_modules", "graphify-out"}
EVIDENCE_FILES = (
    "docs/dev/issue_validity_verdict_20261127.md",
    "src/ml/sim2f/optics.py",
    "src/ml/sim2f/config.py",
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


def excluded(path: Path) -> bool:
    return OUT_DIR == path or OUT_DIR in path.parents or any(
        part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts
    )


def iter_text_files():
    for relative_root in SEARCH_ROOTS:
        search_root = ROOT / relative_root
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES or excluded(path):
                continue
            yield path


def find_candidate_tokens() -> tuple[list[dict], int]:
    patterns = {
        token: re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])")
        for token in CANDIDATES
    }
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


def sim2f_data_inventory() -> tuple[list[str], int, bool]:
    paths: list[str] = []
    total = 0
    for relative_root in ("data", "report", "src/ml/sim2f/assets"):
        search_root = ROOT / relative_root
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in DATA_SUFFIXES or excluded(path):
                continue
            relative = path.relative_to(ROOT).as_posix()
            if "sim2f" not in relative.lower():
                continue
            total += 1
            if len(paths) < 200:
                paths.append(relative)
    return sorted(paths), total, total > len(paths)


def build_summary(result: dict) -> str:
    return f"""# G3 `cv_phase` / `cv_intensity` 插值对比审计（{ANALYSIS_DATE}）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/g3_interpolation_audit_20261128.py`](../../../scripts/slm/g3_interpolation_audit_20261128.py)
> **数据/关联脚本**: [`issue_validity_verdict_20261127.md`](../../../docs/dev/issue_validity_verdict_20261127.md)；[`src/ml/sim2f/optics.py`](../../../src/ml/sim2f/optics.py)；[`src/ml/sim2f/config.py`](../../../src/ml/sim2f/config.py)
> **运行环境**: 纯离线；未占用 SLM / CCD / 激光。
> **说明**: 本报告只审计当前仓库中的候选实现与既有 sim2f 数据；未构造替代插值器，未生成仿真改善量，未改判 G1+G3+G4 门控。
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
3. 数据清单检查定位到 `{result['data_inventory']['sim2f_file_count']}` 个路径名含 `sim2f` 的既有文件，但没有定位到同时包含两候选结果的数据契约。路径清单见 [`compare.json`](compare.json)；仅含 `sim2f` 的文件名不证明其适用于 G3。
4. 本次文本审计扫描 `{result['search']['scanned_files']}` 个文件，逐行命中与证据文件 SHA256 见 `compare.json`。

## 4. 缺项

- `cv_phase` 的实现、输入节点、相位 wrap 与外推规则。
- `cv_intensity` 的实现、输入节点、强度到相位的映射与外推规则。
- 同一 sim2f 输入下两候选的配对输出及参考值。
- G3 的量化指标与择优阈值；现有 #233 的 freeform 验证集判据不能自动替代 G3 插值对比判据。

## 5. 下一步

先补齐上述实现与共同数据，再在同一输入上计算配对指标并冻结择优规则。以下命令复跑本次缺项审计：

```powershell
$env:AO_CPU_THREADS='4'
.venv\\Scripts\\python.exe scripts\\slm\\g3_interpolation_audit_20261128.py
```

脚本只写本目录的 `compare.json` 与本文件；输入补齐前保持 `g3_passed=false` 和 `slm_nonlinearity_integration_released=false`。补齐实现与数据后，还须扩展本脚本读取候选输出并计算冻结指标，才能得到择优结论。
"""


def main() -> None:
    hits, scanned_files = find_candidate_tokens()
    inventory, inventory_count, inventory_truncated = sim2f_data_inventory()
    evidence = {}
    for relative_path in EVIDENCE_FILES:
        path = ROOT / relative_path
        evidence[relative_path] = {
            "exists": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
        }
    candidates = {
        name: {
            "implementation_located": False,
            "implementation_path": None,
            "paired_sim2f_sample_count": 0,
            "metrics": None,
            "selected": None,
        }
        for name in CANDIDATES
    }
    result = {
        "schema": "ao_shaping.shape_trials.g3_interpolation_comparison/1",
        "analysis_date": ANALYSIS_DATE,
        "issue": "#233",
        "gate": "G3",
        "repository": {"head": head_commit()},
        "execution": {
            "mode": "offline",
            "hardware_used": False,
            "devices_opened": [],
            "script": SCRIPT_KEY,
        },
        "search": {
            "roots": list(SEARCH_ROOTS),
            "tokens": list(CANDIDATES),
            "scanned_files": scanned_files,
            "excluded_output_directory": OUT_DIR.relative_to(ROOT).as_posix(),
            "hits": hits,
        },
        "existing_sim2f_lut_round_trip": {
            "path": "src/ml/sim2f/optics.py",
            "symbol": "Sim2f._lut_round_trip",
            "form": "generalized_gamma",
            "uses_lut_gamma": True,
            "uses_lut_phase_max_rad": True,
            "uses_gray_levels": True,
            "lut_table_carried": False,
            "config_evidence": "src/ml/sim2f/config.py::OpticsErrors",
            "is_cv_phase": False,
            "is_cv_intensity": False,
        },
        "data_inventory": {
            "sim2f_file_count": inventory_count,
            "sim2f_files": inventory,
            "list_truncated": inventory_truncated,
            "common_cv_phase_cv_intensity_dataset_located": False,
            "common_dataset_path": None,
            "located_common_sim2f_sample_count": 0,
        },
        "candidates": candidates,
        "comparison": {
            "evaluable": False,
            "selected_candidate": None,
            "metrics": None,
            "relative_improvement": None,
            "reason": "0/2 candidate implementations and no paired candidate outputs on common sim2f inputs",
        },
        "g3_passed": False,
        "result": "FAIL_NOT_EVALUABLE",
        "slm_nonlinearity_integration_released": False,
        "blocking_missing_items": [
            "cv_phase implementation, knots, phase wrapping and extrapolation rules",
            "cv_intensity implementation, knots, intensity-to-phase mapping and extrapolation rules",
            "paired candidate outputs and references on identical sim2f inputs",
            "G3 quantitative metrics and frozen selection threshold",
        ],
        "evidence_files": evidence,
    }
    (OUT_DIR / "compare.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "summary.md").write_text(build_summary(result), encoding="utf-8")
    print(json.dumps({"result": result["result"], "selected_candidate": None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
