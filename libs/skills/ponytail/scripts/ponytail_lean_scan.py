#!/usr/bin/env python3
"""ponytail-lean 快速扫描：死函数 / 未 import 模块候选 / 同名孪生候选。

用法:
    python3 ponytail_lean_scan.py <repo_root> [extra_dir ...]

默认扫描 <repo_root>/src（定义收集范围）；额外目录（如 tests scripts）仅计入引用。
AO-shaping 全量（src+tests+scripts，~70 万行）单次约 35s。

输出 JSON:
  dead_strict        全树 0 命中（除 def 行）且本文件 0 额外使用 —— 可报死
  dead_maybe         全树 0 命中，本文件 1+ 额外使用（可能 docstring 自述）—— 需人眼
  unimported_candidates  import 图未命中的 src 模块 —— 全部是误报候选，
                         必须按 references/dead-code-audit.md 第 2 步全树
                         grep（含字符串惰性 import/测试常量表）逐个复核后才能报
  unimported_entry_points 上面一组里带 `__main__` 守卫的子集 —— `python -m` /
                         streamlit 入口，误报来源 #2，看一眼就能排除
  twin_name_candidates   跨 >=3 个 src 模块的同名顶层函数 —— 只是**同名候选**，
                         本脚本不算相似度；报孪生必须再跑 difflib
                         SequenceMatcher 行级 ratio >= 0.4（见该 reference）

注意：import 图只含 level-0 的 import / from import。相对导入、字符串惰性
注册（register_*_lazy）、延迟 import 均不在图内，这是 unimported 列表必须
人工复核的原因。
"""
from __future__ import annotations

import ast
import collections
import json
import os
import re
import sys

IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]+")  # 2 字符起（`DM` 这类名字必须能数到）
# 派生副本目录：命中的 `.py` 会把死符号"救活"（worktree 里躺着同名的旧副本），
# 也会污染 import 图，所以引用语料只取活仓库。以 `.` 开头的目录（.history 编辑器
# 历史、.worktrees/.slim 并行 worktree、.tmp 临时目录、.deja）一律跳过。
SKIP_DIRS = ("__pycache__", ".venv", ".git", "node_modules", "graphify-out")


def _skip_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.startswith(".")


def py_files(roots):
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if not _skip_dir(d)]
            for f in fn:
                if f.endswith(".py"):
                    yield os.path.join(dp, f)


def main() -> None:
    repo = os.path.abspath(sys.argv[1])
    ref_dirs = [repo] + [os.path.abspath(a) for a in sys.argv[2:]]

    texts: dict[str, str] = {}
    per_file: dict[str, collections.Counter] = {}
    all_words: collections.Counter = collections.Counter()
    for p in py_files(ref_dirs):
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                t = fh.read()
        except OSError:
            continue
        rel = os.path.relpath(p, repo).replace(os.sep, "/")  # 后续判定按 "/" 比；Windows 不归一化会全量 miss
        texts[rel] = t
        words = IDENT.findall(t)
        per_file[rel] = collections.Counter(words)
        all_words.update(words)

    # import 图（level-0 仅；前缀全展开）
    imported: set[str] = set()
    for rel, t in texts.items():
        try:
            tree = ast.parse(t)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    parts = a.name.split(".")
                    imported.update(".".join(parts[:k]) for k in range(1, len(parts) + 1))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                parts = node.module.split(".")
                imported.update(".".join(parts[:k]) for k in range(1, len(parts) + 1))

    # src/ 顶层定义
    defns: dict[str, dict[str, int]] = {}
    for p in py_files([os.path.join(repo, "src")]):
        if "egg-info" in p:
            continue
        rel = os.path.relpath(p, repo).replace(os.sep, "/")  # 后续判定按 "/" 比；Windows 不归一化会全量 miss
        if not rel.startswith("src/") or rel.endswith("__init__.py"):
            continue
        t = texts.get(rel)
        if t is None:
            continue
        try:
            tree = ast.parse(t)
        except SyntaxError:
            continue
        defs: dict[str, int] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs[node.name] = node.lineno
            elif isinstance(node, ast.ClassDef):
                defs[node.name] = node.lineno
        if defs:
            defns[rel] = defs

    def modpath(rel: str):
        r = rel[len("src/"):]
        if r.endswith("__init__.py"):
            return None
        if r.endswith(".py"):
            r = r[:-3]
        return r.replace("/", ".")

    unimported = []
    for rel in defns:
        m = modpath(rel)
        if m and not any(x == m or x.startswith(m + ".") for x in imported):
            unimported.append(rel)
    # 误报来源 #2：`python -m` / streamlit 入口不被任何模块 import，但活着。
    # 先把这类挑出来，剩下的才值得按 reference 第 2 步逐个全树复核。
    entry_points = [rel for rel in unimported if "__main__" in texts[rel]]

    dead_strict: list[list] = []
    dead_maybe: list[list] = []
    for rel, defs in defns.items():
        own = per_file[rel]
        for name, ln in defs.items():
            if len(name) < 2:
                continue  # 单字符名 IDENT 数不到，own_c 会是 0 ⇒ 会算出 own_extra=-1 的假行
            total = all_words[name]
            own_c = own[name]
            own_extra = own_c - 1  # 扣掉 def 行本身
            other = total - own_c
            if other == 0:
                row = [rel, ln, name, own_extra]
                (dead_strict if own_extra == 0 else dead_maybe).append(row)

    name_locs: dict[str, list] = collections.defaultdict(list)
    for rel, defs in defns.items():
        for name, ln in defs.items():
            name_locs[name].append([rel, ln])
    twins = {
        n: v
        for n, v in name_locs.items()
        if len({x[0] for x in v}) >= 3
        and n not in ("main", "run", "__init__")
        and not n.startswith("_")
    }
    twins = dict(sorted(twins.items(), key=lambda kv: -len({x[0] for x in kv[1]}))[:30])

    if not defns:
        print(
            "ponytail_lean_scan: 0 definitions collected — 检查 <repo_root>/src 与路径分隔符"
            "（本仓另外会把 `.history` / `.worktrees` 等副本目录排除在引用语料外）",
            file=sys.stderr,
        )

    out = {
        "dead_strict": sorted(dead_strict),
        "dead_maybe": sorted(dead_maybe),
        "unimported_candidates": sorted(unimported),
        "unimported_entry_points": sorted(entry_points),
        "twin_name_candidates": twins,
    }
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
