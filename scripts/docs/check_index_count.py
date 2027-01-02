"""钉住 docs/INDEX.md 声明的文档计数与 git 跟踪的 docs/**/*.md 实测一致。

## 为什么需要这道闸

`docs/INDEX.md` 首屏声明「共 N 个 Markdown 文档」，但这个 N 是**手写**的：新增、
迁移、归档文档时若不手动改，它就静默漂移，而治理门禁 `check_governance.py` 只查
落点、元信息、链接与登记，**不查这个计数**，所以漂移可以一路绿着进主干。

实测踩过的坑（2027-01-02）：INDEX 写「共 180 个」并声称口径是
`Path('docs').rglob('*.md')`，而那个口径实测是 **183**，不是 180。差的 3 份是
`.gitignore` 显式忽略的 TestReport 设备验收报告：

* `docs/micro-dm/micro-dm_report.md`
* `docs/slm-200/slm-200_report.md`
* `docs/wfs/wfs_report.md`

`rglob` 扫磁盘，会扫到这 3 份；`git ls-files` 只数入库的，得 180。**数字 180
是对的，错的是它标注的口径**——索引不登记不入库的机器本地产物，所以权威口径是
git 跟踪计数。本脚本把「声明值 == git 跟踪实测值」钉死，并把口径写进错误信息，
避免下一个人又用 `rglob` 去"修正"成 183。

## 口径（唯一权威）

```bash
git ls-files 'docs/**/*.md' 'docs/*.md' | wc -l
```

不含 `.gitignore` 忽略项，不含 `report/`（那边另有溯源登记 `REPORTS` 把关）。

## 用法

```bash
python3 scripts/docs/check_index_count.py            # 报告（永远 exit 0）
python3 scripts/docs/check_index_count.py --check     # 门禁（不一致 exit 1）
```

CI 的 documentation 作业调用 `--check`。Stdlib-only，无额外依赖。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = 'docs/INDEX.md'
#: 首屏那句「共 N 个 Markdown 文档」。只认第一处，避免历史盘点段落里的旧数字
#: （146/149/157/160/184/246）被误当声明值。
CLAIMED = re.compile(r'共\s+(\d+)\s+个\s+Markdown\s+文档')
#: 口径锚：声明句所在行必须点明 git 跟踪口径，否则等于口径没写清。
CALIPER = 'git ls-files'


def tracked_docs_markdown() -> int:
    """git 跟踪的 docs Markdown 数（本脚本的唯一权威口径）。"""
    out = subprocess.check_output(
        ['git', 'ls-files', 'docs'], cwd=ROOT,
    ).decode()
    return len([p for p in out.splitlines() if p.endswith('.md')])


def claimed_count(text: str) -> tuple[int | None, str]:
    """返回 (声明值, 声明句所在行原文)。找不到返回 (None, '')。"""
    for line in text.splitlines():
        found = CLAIMED.search(line)
        if found:
            return int(found.group(1)), line.strip()
    return None, ''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='钉住 docs/INDEX.md 声明的文档计数与实测一致')
    parser.add_argument('--check', action='store_true', help='不一致时 exit 1（CI 门禁用）')
    args = parser.parse_args(argv)

    path = ROOT / INDEX
    if not path.exists():
        print(f'拒绝 {INDEX} 不存在')
        return int(args.check)
    text = path.read_text(encoding='utf-8-sig')

    claimed, line = claimed_count(text)
    actual = tracked_docs_markdown()

    if claimed is None:
        print(f'拒绝 {INDEX} 首屏未声明「共 N 个 Markdown 文档」')
        return int(args.check)
    if claimed != actual:
        print(
            f'拒绝 {INDEX} 声明 {claimed} 个 Markdown 文档，'
            f'git 跟踪实测 {actual} 个（差 {claimed - actual:+d}）\n'
            f'  权威口径：git ls-files docs | grep \\.md$ | wc -l\n'
            f'  不要用磁盘 rglob 复核——.gitignore 忽略的 TestReport 设备验收报告\n'
            f'  （docs/micro-dm/micro-dm_report.md、docs/slm-200/slm-200_report.md、\n'
            f'  docs/wfs/wfs_report.md）会被 rglob 扫到，比权威口径多 3。\n'
            f'  新增/迁移/归档文档后请同步本行声明。'
        )
        return 1
    if CALIPER not in line:
        print(
            f'警告 {INDEX} 声明值 {claimed} 与实测一致，但声明句未点明 '
            f'{CALIPER} 口径，下一个人可能用 rglob 误"修正"'
        )
        return 0
    print(f'通过：{INDEX} 声明 {claimed} 个 == git 跟踪实测 {actual} 个，口径已点明。')
    return 0


if __name__ == '__main__':
    sys.exit(main())