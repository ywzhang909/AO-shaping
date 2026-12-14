'''注释审计：分类 + 机械可删清单（delete-comment 流程的共享工具）。

用法:
    python3 scripts/comment_audit.py                   # 统计（exit 0）
    python3 scripts/comment_audit.py --json out.json   # 每条注释的记录
    python3 scripts/comment_audit.py --dry-run-delete  # 打印可删清单
    python3 scripts/comment_audit.py --delete          # 删除 TAUTOLOGY 整行注释
    python3 scripts/comment_audit.py --delete --check-only  # 只统计删除量，不写

只删 TAUTOLOGY 且整行的注释；行内注释不动（避免误伤字符串里的 #）。
'''

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tokenize
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCOPES = ('src', 'scripts', 'tests')
SKIP_DIRS = {'__pycache__', '.git', 'node_modules', 'graphify-out', '.worktrees',
             '.venv', '.pytest_cache', 'dist', 'build', 'data', 'dump'}

PROTECTED_PREFIXES = ('noqa', 'type: ignore', 'type:ignore', 'fmt: off', 'fmt: on',
                      'fmt:off', 'fmt:on', 'coding:', 'coding=', 'isort', 'pragma',
                      '-*-', ':', 'shellcheck', 'nosec', 'ruff:')

RE_MARKER = re.compile(r'\b(TODO|FIXME|XXX|HACK)\b', re.I)
RE_EXCUSE = re.compile(
    r'\b(hack|work ?around|temporar(?:y|ily)|quick(?: and)? dirty|kludge|'
    r'known (?:limitation|issue|problem)|limitation)\b|绕过|绕开|临时|暂不|先这样')
RE_DECISION = re.compile(
    r'\b(because|why|rationale|reason|must|never|do not|should not|cannot|'
    r'must not|decision|otherwise)\b|因为|必须|不能|不要|原因|务必|否则|'
    r'issue\s*#|#\s*\d{2,5}\b', re.I)
RE_REF = re.compile(r'^(see|see:|@see|ref|ref:|see also|详见|参见)\b', re.I)
RE_DEF_NAME = re.compile(r'(?:def|class)\s+([A-Za-z_]\w*)')
RE_ASSIGN_NAME = re.compile(r'([A-Za-z_]\w*)\s*(?::[^=]+)?=(?!=)')


def is_protected(body: str) -> bool:
    low = body.lower()
    return any(low.startswith(p) for p in PROTECTED_PREFIXES)


def classify(body: str) -> str:
    if not body:
        return 'TAUTOLOGY'
    if RE_MARKER.search(body):
        return 'MARKER'
    if RE_EXCUSE.search(body):
        return 'EXCUSE'
    if RE_REF.search(body):
        return 'REF'
    if RE_DECISION.search(body):
        return 'DECISION'
    return 'OTHER'


def code_part(line: str) -> str:
    return line.split('#', 1)[0].strip()


def is_code_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith('#') and bool(code_part(line))


def nearest_next_code(lines: list, row: int) -> str:
    '''row 是 1-based；返回其后第一条代码行（去注释、去空白）。'''
    for i in range(row, len(lines)):
        if is_code_line(lines[i]):
            return code_part(lines[i])
    return ''


def name_echo(code: str, name: str) -> bool:
    m = RE_DEF_NAME.match(code) or RE_ASSIGN_NAME.match(code)
    return bool(m) and m.group(1) == name


def iter_py(root: Path):
    for scope in SCOPES:
        base = root / scope
        if not base.is_dir():
            continue
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in SKIP_DIRS]
            for f in fns:
                if f.endswith('.py'):
                    yield Path(dp) / f


def scan(root: Path) -> list:
    records = []
    for path in iter_py(root):
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        lines = text.splitlines()
        rel = path.relative_to(root).as_posix()
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, SyntaxError):
            continue
        for tok in toks:
            if tok.type != tokenize.COMMENT:
                continue
            row = tok.start[0]
            line = lines[row - 1] if row - 1 < len(lines) else ''
            body = tok.string.lstrip('#').strip()
            comment_only = line[:tok.start[1]].strip() == ''
            if is_protected(body):
                bucket = 'PROTECTED'
            else:
                bucket = classify(body)
                if bucket == 'OTHER' and comment_only:
                    prev_line = lines[row - 2].strip() if row >= 2 else ''
                    if prev_line.startswith('#') and prev_line.lstrip('#').strip() == body:
                        bucket = 'TAUTOLOGY'  # 连续重复注释行
                    elif re.fullmatch(r'[A-Za-z_]\w*', body) and name_echo(nearest_next_code(lines, row), body):
                        bucket = 'TAUTOLOGY'  # '# name' 紧贴 name = / def name
            records.append({'file': rel, 'row': row, 'text': body,
                            'bucket': bucket, 'comment_only': comment_only})
    return records


def delete_rows(root: Path, deletable: list, write: bool) -> tuple:
    per_file = defaultdict(set)
    for r in deletable:
        per_file[r['file']].add(r['row'])
    removed = changed = 0
    for rel, rows in sorted(per_file.items()):
        path = root / rel
        with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:
            lines = fh.readlines()
        keep = [ln for idx, ln in enumerate(lines, start=1) if idx not in rows]
        n = len(lines) - len(keep)
        if n:
            removed += n
            changed += 1
            if write:
                with open(path, 'w', encoding='utf-8', errors='replace', newline='') as fh:
                    fh.writelines(keep)
    return removed, changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', metavar='PATH')
    ap.add_argument('--dry-run-delete', action='store_true')
    ap.add_argument('--delete', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--root', type=Path, default=REPO)
    args = ap.parse_args(argv)

    records = scan(args.root)
    counts = defaultdict(int)
    for r in records:
        counts[r['bucket']] += 1
    deletable = [r for r in records if r['bucket'] == 'TAUTOLOGY' and r['comment_only']]

    print('=== 注释审计（src/scripts/tests, .py） ===')
    print(f'总注释 token：{len(records)}')
    for b in BUCKETS_ORDER():
        print(f'  {b:<10} {counts.get(b, 0):>6}')
    print(f'机械可删（TAUTOLOGY 且整行）：{len(deletable)}')

    if args.json:
        Path(args.json).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'记录 -> {args.json}')

    if args.dry_run_delete:
        for r in deletable:
            print(f"  {r['file']}:{r['row']}  # {r['text']}")

    if args.delete or args.check_only:
        removed, changed = delete_rows(args.root, deletable, write=args.delete)
        mode = '已写入' if args.delete else 'check-only 未写'
        print(f'删除：{removed} 条注释，{changed} 个文件（{mode}）')
    return 0


def BUCKETS_ORDER():
    return ('PROTECTED', 'MARKER', 'EXCUSE', 'DECISION', 'REF', 'TAUTOLOGY', 'OTHER')


if __name__ == '__main__':
    sys.exit(main())
