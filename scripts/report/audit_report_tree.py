"""按设备任务启动脚本给 ``report/`` 分拣并生成迁移索引（只读审计）。

``report/`` 现在有 48 个主题目录（另有 ``report/_migration/`` 审计工件目录）、2700+ 文件、
约 750 MB 数据，而唯一的骨架其实已经存在：``scripts/_common/provenance.py::REPORTS`` 把每份报告映射到**生成它的设备任务启动脚本**。
本脚本就以这条映射为轴，把报告树重读一遍，判出每份报告的归属与处置：

- **时间线融合**：同一启动脚本家族（去掉日期后的同名）的多份报告归为一条 timeline，
  最新一份为现行结论，较早的标为 ``SUPERSEDED``（结论唯一来源要求，见
  ``docs/dev/document_writing_rules.md``）。
- **过期与临时**：文件名带 ``tmp/draft/old/副本``、空目录、零字节、未被任何报告引用的资产、
  指向不存在目标的相对链接。
- **越界资产**：物理设备原始数据（``.npy/.npz`` 等）留在 ``report/`` 里——项目约束要求落在
  ``data/debug/``（见 ``report/AGENTS.md`` 的「报告与其独占资产同住」与数据存放约束）。
- **结构违规**：平铺在主题根的报告（违反 ``report/AGENTS.md`` §2.0）、未登记且不属豁免区的
  markdown、``script`` 字段为空的溯源缺口。

输出三份工件，全部落在 ``report/_migration/``（``MIGRATION_INDEX.md`` 与两份 JSON 入库，
``migration_plan.csv`` 被 ``.gitignore`` 的 ``*.csv`` 规则忽略，不入库）::

    migration_index.json    机器可读，逐条含 evidence 与建议动作
    MIGRATION_INDEX.md      人读索引，按任务域分组
    migration_plan.csv      评审表：把 decision 列改成 yes/no 后再执行 --apply

用法::

    python scripts/report/audit_report_tree.py                 # 审计，写三份工件
    python scripts/report/audit_report_tree.py --top 20        # 只看最大的问题簇
    python scripts/report/apply_report_migration.py --csv report/_migration/migration_plan.csv

本脚本**只读**：不改报告、不动 ``provenance.py``、不执行任何 ``git mv``。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._common.provenance import REPORTS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "report"
OUT_DIR = REPORT_DIR / "_migration"

#: 不参与审计的目录名（过程产物与依赖，不是报告内容）。
SKIP_DIR_NAMES: frozenset[str] = frozenset({".git", "__pycache__", ".pytest_cache", "node_modules", ".mypy_cache"})

#: 豁免区：``report/<topic>/{logs,plans,archive}/`` 按 ``report/AGENTS.md`` 不要求溯源登记。
EXEMPT_RE = re.compile(r"^report/[^/]+/(logs|plans|archive|daily)/")

#: 文件名里表示"临时/过期"的标记。
STALE_RE = re.compile(r"(^|[\\/_\-.])(tmp|temp|draft|old|bak|backup|scratch|wip|副本)([._\-\d]|$)", re.I)

#: ``xxx_20261208`` / ``xxx-20261208b`` 形式的日期后缀。
DATE_RE = re.compile(r"[ _\-](20\d{2})(\d{2})(\d{2})([a-z])?(?=$|[ _\-.])")

#: 家族名归一化时剥掉的噪声后缀。
NOISE_SUFFIX_RE = re.compile(r"(_report|_summary|_results|_notes|_run|_final|_v\d+)*$", re.I)

#: 设备原始数据（应住 data/debug/，不该留在 report/）。
RAW_DATA_SUFFIXES: frozenset[str] = frozenset({".npy", ".npz", ".h5", ".hdf5", ".pkl", ".pickle", ".pt", ".bin"})

#: 可再生成的渲染产物（体积大、可由报告脚本重建）。
DERIVED_SUFFIXES: frozenset[str] = frozenset({".gif", ".mp4", ".artifact.html", ".html"})

MD_SUFFIXES: frozenset[str] = frozenset({".md", ".rst"})

#: 任务域 = 启动脚本的第一层归属，用于分组呈现。
DOMAIN_LABELS: dict[str, str] = {
    "src/ao_shaping/tools": "常驻设备工具（tools 入口，长期复用）",
    "src/ao_shaping/runners": "CLI 设备任务（main.py 命令）",
    "src/ao_shaping/gui": "GUI 设备任务",
    "scripts/slm": "SLM 一次性实验脚本",
    "scripts/ml": "模型训练/评估脚本",
    "scripts/ccd": "CCD 采集与标定脚本",
    "scripts/oopao": "OOPAO 对照脚本",
    "scripts/zernike_bench": "Zernike 基准脚本",
    "scripts/dm": "DM 驱动脚本",
    "scripts/wfs": "WFS 脚本",
    "scripts/tuning_devices": "器件调参脚本",
    "scripts/docs": "文档生成脚本",
    "scripts/report": "报告工具脚本",
    "scripts/_common": "公共脚本",
    "tests": "测试内联生成",
    "(无溯源脚本)": "手工撰写 / 溯源缺口",
}

#: 处置动作与建议优先级（数字小=先做）。
ACTION_ORDER: dict[str, int] = {
    "DROP_EMPTY": 0,
    "PRUNE_UNREFERENCED": 1,
    "RELOCATE_RAW": 2,
    "WRAP_FLAT": 3,
    "FILL_PROVENANCE": 4,
    "REGISTER": 5,
    "MERGE_TIMELINE": 6,
    "ARCHIVE_STALE": 7,
    "REMAP_TOPIC": 8,
    "KEEP_CURRENT": 9,
}


@dataclass
class Finding:
    """一条被分拣出来的报告/资产及其处置建议。"""

    path: str
    kind: str
    topic: str
    domain: str
    launcher: str
    family: str
    date: str
    action: str
    reason: str
    target: str
    size: int = 0
    refs: int = 0
    siblings: tuple[str, ...] = ()
    decision: str = "pending"


@dataclass
class Node:
    """report 树上的一个报告单元（markdown 或系列目录）。"""

    path: str
    topic: str
    series: str
    stem: str
    size: int
    launcher: str = ""
    domain: str = "(无溯源脚本)"
    family: str = ""
    date: str = ""
    referenced: bool = False


# --------------------------------------------------------------------------------------
# 采集
# --------------------------------------------------------------------------------------


def walk_report() -> list[str]:
    """列出 ``report/`` 下全部文件的仓库相对 posix 路径。"""
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPORT_DIR):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        for name in filenames:
            full = Path(dirpath) / name
            files.append(full.relative_to(REPO_ROOT).as_posix())
    logger.info("report/ 扫描到 {} 个文件", len(files))
    return sorted(files)


def extract_dates(stem: str) -> list[str]:
    """取出名字里所有 ``YYYYMMDD``，用于时间线排序。"""
    return ["".join(g[:3]) for g in DATE_RE.findall(stem) if all(g[:3])]


def family_of(stem: str) -> str:
    """剥掉日期与噪声后缀，得到任务家族名。"""
    stripped = DATE_RE.sub("", stem)
    stripped = NOISE_SUFFIX_RE.sub("", stripped.strip(" _-"))
    return stripped.lower() or stem.lower()


def parse_header_script(text: str) -> str:
    """从报告正文的 ``> 生成脚本`` 溯源块里抓脚本路径（登记缺失时的兜底）。"""
    m = re.search(r"^\s*>\s*生成脚本.*?`([^`]+\.py)`", text, re.M)
    return m.group(1).replace("\\", "/") if m else ""


def resolve_launcher(node: Node, files: list[str]) -> tuple[str, str]:
    """给出 (启动脚本, 任务域)。登记优先，其次正文溯源块，最后按名字反查脚本。"""
    entry = REPORTS.get(node.path)
    if entry is not None:
        script = (entry.script or "").strip().replace("\\", "/")
        if not script:
            extras = [s for s in getattr(entry, "extra_scripts", ()) if str(s).strip()]
            script = str(extras[0]).strip().replace("\\", "/") if extras else ""
        if script:
            # 只接受 scripts/、src/ao_shaping/、tests/ 绝对路径命中的启动脚本作为归属。其余一律记为无溯源。
            if script.startswith(("scripts/", "src/ao_shaping/", "tests/")):
                return script, "/".join(script.split("/")[:2])
            else:
                return "", "(无溯源脚本)"
    try:
        text = (REPO_ROOT / node.path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    header = parse_header_script(text)
    if header:
        return header, "/".join(header.split("/")[:2])
    for cand in _scripts_by_stem(files):
        if cand in node.stem.lower() or node.stem.lower().rstrip("0123456789") in cand:
            return _scripts_by_stem(files)[cand], "/".join(_scripts_by_stem(files)[cand].split("/")[:2])
    return "", "(无溯源脚本)"


_SCRIPT_CACHE: dict[str, dict[str, str]] = {}


def _scripts_by_stem(files: list[str]) -> dict[str, str]:
    """仓库内全部 ``.py`` 的 ``stem -> path`` 索引（同名保留层级最浅者）。"""
    if "idx" not in _SCRIPT_CACHE:
        idx: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [
                d for d in dirnames if d not in SKIP_DIR_NAMES and not Path(dirpath, d).is_symlink()
            ]
            rel_dir = Path(dirpath).relative_to(REPO_ROOT).as_posix()
            if rel_dir.startswith(("report", "data", "build", "graphify-out")):
                continue
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir != "." else name
                stem = name[:-3].lower()
                if stem not in idx or rel.count("/") < idx[stem].count("/"):
                    idx[stem] = rel
        _SCRIPT_CACHE["idx"] = idx
        logger.debug("脚本索引 {} 条", len(idx))
    return _SCRIPT_CACHE["idx"]


def collect_nodes(files: list[str]) -> list[Node]:
    """把每个 markdown 变成一个待分拣节点。"""
    nodes: list[Node] = []
    for rel in files:
        if not rel.lower().endswith(tuple(MD_SUFFIXES)):
            continue
        if rel in ("report/README.md", "report/AGENTS.md", "report/INDEX.md"):
            continue
        parts = rel.split("/")
        topic = parts[1] if len(parts) > 2 else "(report 根)"
        series = parts[2] if len(parts) > 3 else "(平铺)"
        stem = Path(rel).stem.lower()
        try:
            size = (REPO_ROOT / rel).stat().st_size
        except OSError:
            size = 0
        node = Node(path=rel, topic=topic, series=series, stem=stem, size=size)
        node.launcher, node.domain = resolve_launcher(node, files)
        dates = extract_dates(stem) or extract_dates(node.series.lower()) or extract_dates(node.launcher)
        node.date = max(dates) if dates else ""
        node.family = family_of(stem) if not node.launcher else family_of(Path(node.launcher).stem.lower())
        nodes.append(node)
    logger.info("待分拣报告单元 {} 份", len(nodes))
    return nodes


def build_reference_graph(files: list[str], nodes: list[Node]) -> dict[str, int]:
    """统计每个文件被多少份报告正文引用（相对链接按磁盘存在性判死链，不限 report/）。"""
    counts: dict[str, int] = defaultdict(int)
    owned = set(files)
    dead: list[tuple[str, str]] = []
    node_paths = {n.path for n in nodes}
    for rel in node_paths | {f for f in files if f in REPORTS}:
        try:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        base = (REPO_ROOT / rel).parent
        for target in re.findall(r"!?\[[^\]]*\]\(\s*(?!https?:)([^)\s#]+)", text):
            clean = target.replace("%20", " ")
            cand = (base / clean).resolve()
            exists = cand.exists()
            try:
                key = cand.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                key = cand.as_posix()
            if exists and key in owned:
                counts[key] += 1
            elif not exists and Path(clean).suffix:
                dead.append((rel, target))
    for n in nodes:
        counts[n.path] += 1
    logger.info("引用图：被引用文件 {} 个，死链 {} 条", len(counts), len(dead))
    _DEAD_LINKS.extend(dead)
    return dict(counts)


_DEAD_LINKS: list[tuple[str, str]] = []


def registered_target(topic: str, stem: str, date: str) -> str:
    """按 §2.0 模板给出平铺报告的规范路径。"""
    stamp = f"_{date}" if date else ""
    return f"report/{topic}/{stem}{stamp}/README.md"


# --------------------------------------------------------------------------------------
# 判定
# --------------------------------------------------------------------------------------


def classify(nodes: list[Node], files: list[str], refs: dict[str, int]) -> list[Finding]:
    """产出全部分拣结论：时间线、越界资产、结构违规、过期临时。"""
    findings: list[Finding] = []
    by_family: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        # 家族必须可命名且带日期，否则不构成时间线（手工撰写笔记不该被当作早期版本）。
        if not n.family or not n.date or EXEMPT_RE.match(n.path):
            continue
        by_family[f"{n.domain}::{n.family}"].append(n)

    # 1) 时间线：同家族多份报告，最新为现行，较早者归档并留指针。
    for fam, group in by_family.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda n: (n.date or "0", n.path))
        newest = ordered[-1]
        for n in ordered[:-1]:
            findings.append(
                Finding(
                    path=n.path,
                    kind="report",
                    topic=n.topic,
                    domain=fam.split("::")[0],
                    launcher=n.launcher,
                    family=n.family,
                    date=n.date,
                    action="MERGE_TIMELINE",
                    reason=f"家族『{n.family}』共 {len(ordered)} 份，现行结论应为 {newest.path}",
                    target=f"report/{n.topic}/_superseded/{Path(n.path).name}",
                    size=n.size,
                    refs=refs.get(n.path, 0),
                    siblings=tuple(x.path for x in ordered),
                )
            )
        if newest.path not in {f.path for f in findings}:
            findings.append(_keep(newest, refs, timeline=len(ordered)))

    # 2) 单份报告：现行/溯源缺口/平铺/未登记。
    for n in nodes:
        if n.family and any(f.path == n.path for f in findings):
            continue
        parts = n.path.split("/")
        flat = len(parts) == 3 and parts[2] != "README.md"
        unregistered = n.path not in REPORTS and not EXEMPT_RE.match(n.path)
        gap = n.path in REPORTS and not (REPORTS[n.path].script or "").strip()
        if flat:
            findings.append(
                Finding(
                    path=n.path,
                    kind="report",
                    topic=n.topic,
                    domain=n.domain,
                    launcher=n.launcher,
                    family=n.family,
                    date=n.date,
                    action="WRAP_FLAT",
                    reason="平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」",
                    target=registered_target(n.topic, Path(n.path).stem, n.date),
                    size=n.size,
                    refs=refs.get(n.path, 0),
                )
            )
        elif unregistered:
            findings.append(
                Finding(
                    path=n.path,
                    kind="report",
                    topic=n.topic,
                    domain=n.domain,
                    launcher=n.launcher,
                    family=n.family,
                    date=n.date,
                    action="REGISTER",
                    reason="不在 provenance.REPORTS 且不属 logs/plans/archive 豁免区",
                    target=n.path,
                    size=n.size,
                    refs=refs.get(n.path, 0),
                )
            )
        elif gap:
            findings.append(
                Finding(
                    path=n.path,
                    kind="report",
                    topic=n.topic,
                    domain=n.domain,
                    launcher=n.launcher,
                    family=n.family,
                    date=n.date,
                    action="FILL_PROVENANCE",
                    reason="已登记但 script 为空：无法从报告追到设备任务启动脚本",
                    target=n.path,
                    size=n.size,
                    refs=refs.get(n.path, 0),
                )
            )
        else:
            findings.append(_keep(n, refs))

    # 3) 资产：越界原始数据、无引用渲染产物、临时命名、空目录。
    report_md = {n.path for n in nodes}
    dirs = defaultdict(list)
    for rel in files:
        parts = rel.split("/")
        if len(parts) > 2:
            dirs["/".join(parts[: 4 if len(parts) > 3 else 3])].append(rel)
    for d, members in dirs.items():
        has_md = any(m in report_md for m in members)
        raw = [m for m in members if Path(m).suffix.lower() in RAW_DATA_SUFFIXES]
        if raw and not has_md:
            # 原始文件体积>1MB才归类为遗漏资产，否则留给手动判。
            size = sum(_size(m) for m in raw)
            if size > 1e6:
                findings.append(
                    Finding(
                        path=d + "/",
                        kind="raw-data",
                        topic=d.split("/")[1],
                        domain="(设备原始数据)",
                        launcher="",
                        family="",
                        date="",
                        action="RELOCATE_RAW",
                        reason=f"{len(raw)} 个设备原始文件、{size / 1e6:.1f} MB，无报告同住：应迁 data/debug/",
                        target="data/debug/" + d[len("report/") :] + "/",
                        size=size,
                    )
                )
    for rel in files:
        base = Path(rel).name
        suffix = Path(rel).suffix.lower()
        if rel in report_md:
            continue
        if _size(rel) == 0:
            findings.append(_asset_finding(rel, "DROP_EMPTY", "零字节占位文件", refs, kind="asset"))
        elif STALE_RE.search(base):
            findings.append(_asset_finding(rel, "ARCHIVE_STALE", "文件名含临时/过期标记", refs, kind="asset"))
        elif suffix in DERIVED_SUFFIXES and refs.get(rel, 0) == 0:
            findings.append(
                _asset_finding(rel, "PRUNE_UNREFERENCED", "渲染产物未被任何报告引用（可由脚本重建）", refs, kind="asset")
            )
    for rel in _empty_dirs():
        findings.append(Finding(path=rel + "/", kind="empty-dir", topic=rel.split("/")[1], domain="()", launcher="", family="", date="", action="DROP_EMPTY", reason="空目录", target="", refs=0))
    return findings


def _keep(n: Node, refs: dict[str, int], timeline: int = 1) -> Finding:
    return Finding(
        path=n.path,
        kind="report",
        topic=n.topic,
        domain=n.domain,
        launcher=n.launcher,
        family=n.family,
        date=n.date,
        action="KEEP_CURRENT",
        reason=f"家族『{n.family}』现行版（共 {timeline} 份）" if timeline > 1 else "无同名家族，判为现行",
        target=n.path,
        size=n.size,
        refs=refs.get(n.path, 0),
    )


def _asset_finding(rel: str, action: str, reason: str, refs: dict[str, int], kind: str) -> Finding:
    parts = rel.split("/")
    return Finding(
        path=rel,
        kind=kind,
        topic=parts[1] if len(parts) > 2 else "(report 根)",
        domain="(资产)",
        launcher="",
        family="",
        date="",
        action=action,
        reason=reason,
        target="",
        size=_size(rel),
        refs=refs.get(rel, 0),
    )


def _size(rel: str) -> int:
    try:
        return (REPO_ROOT / rel).stat().st_size
    except OSError:
        return 0


def _empty_dirs() -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPORT_DIR):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        if not filenames and not dirnames:
            out.append(Path(dirpath).relative_to(REPO_ROOT).as_posix())
    return out


# --------------------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------------------


def topic_remap(findings: list[Finding]) -> dict[str, list[str]]:
    """按主题目录汇总其任务域构成，给出 49→ 收敛映射建议。"""
    per_topic: dict[str, set[str]] = defaultdict(set)
    for f in findings:
        if f.kind == "report":
            per_topic[f.topic].add(f.domain)
    return {t: sorted(d) for t, d in sorted(per_topic.items())}


def render_markdown(findings: list[Finding], dead_links: list[tuple[str, str]]) -> str:
    by_action: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_action[f.action].append(f)
    lines: list[str] = [
        "# report/ 迁移索引（自动生成，只读审计）",
        "",
        "> 生成：`python scripts/report/audit_report_tree.py`  ；骨架＝`scripts/_common/provenance.py::REPORTS`",
        "> 的「报告 → 设备任务启动脚本」映射。本文件每次重跑覆盖，请勿手改；评审请改 `migration_plan.csv`。",
        "",
        "## 一、处置汇总",
        "",
        "| 动作 | 条数 | 体量 | 含义 |",
        "|------|------|------|------|",
    ]
    meanings = {
        "KEEP_CURRENT": "现行结论，留在原位",
        "MERGE_TIMELINE": "同一家族的早期版本，并入时间线/归档并留指针",
        "ARCHIVE_STALE": "临时或过期命名，移入 archive",
        "WRAP_FLAT": "平铺在主题根，改成一报告一目录",
        "RELOCATE_RAW": "设备原始数据越界住进 report，迁回 data/debug",
        "PRUNE_UNREFERENCED": "无引用的可再生成产物，删或重建后再引用",
        "REGISTER": "未登记溯源，需补 REPORTS",
        "FILL_PROVENANCE": "登记了但没有生成脚本，需补 script 字段",
        "DROP_EMPTY": "空目录/零字节占位",
    }
    for action in sorted(by_action, key=lambda a: ACTION_ORDER.get(a, 99)):
        grp = by_action[action]
        lines.append(
            f"| `{action}` | {len(grp)} | {sum(g.size for g in grp) / 1e6:.1f} MB | {meanings.get(action, '')} |"
        )
    lines += ["", "## 二、按任务域分组的迁移索引", ""]
    by_domain: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_domain[f.domain].append(f)
    for domain in sorted(by_domain, key=lambda d: (d.startswith("("), d)):
        grp = sorted(by_domain[domain], key=lambda f: (ACTION_ORDER.get(f.action, 99), f.path))
        keep = [f for f in grp if f.action == "KEEP_CURRENT"]
        moves = [f for f in grp if f.action != "KEEP_CURRENT"]
        lines += [f"### {DOMAIN_LABELS.get(domain, domain)}", "", f"- 条目 {len(grp)}（现行 {len(keep)}，需处置 {len(moves)}）", ""]
        if moves:
            lines += ["| 现路径 | 动作 | 建议目标 | 依据 |", "|---|---|---|---|"]
            lines += [f"| `{f.path}` | `{f.action}` | `{f.target or '—'}` | {f.reason} |" for f in moves]
        if keep:
            lines += ["", "<details><summary>现行报告清单（不动）</summary>", ""]
            lines += [f"- `{f.path}`  ← `{f.launcher or '手工撰写'}`" for f in keep]
            lines += ["", "</details>"]
        lines.append("")
    remap = topic_remap(findings)
    lines += [
        "## 三、主题目录收敛建议",
        "",
        f"`report/` 现有 {len(remap)} 个主题目录，实际任务域只有 {sum(1 for d in DOMAIN_LABELS if not d.startswith('('))} 类；"
        "下表给每个主题目录按报告数量占优的任务域，建议按占优域合并。",
        "",
        "| 主题目录 | 报告条目 | 任务域构成（条目数） | 建议 |",
        "|---|---|---|---|",
    ]
    for topic, domains in remap.items():
        cnt: dict[str, int] = defaultdict(int)
        for f in findings:
            if f.topic == topic and f.kind == "report":
                cnt[f.domain] += 1
        best = max(cnt, key=lambda d: cnt[d]) if cnt else "-"
        lines.append(
            f"| `{topic}` | {sum(cnt.values())} | "
            + "; ".join(f"{d}({c})" for d, c in sorted(cnt.items(), key=lambda kv: -kv[1]))
            + f" | 归入 `{best}` |"
        )
    lines += ["", "## 四、时间线合并簇（同名家族多版本）", "", "| 家族 | 任务域 | 版本数 | 现行 | 早期版本 |", "|---|---|---|---|---|"]
    fams: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.action in {"MERGE_TIMELINE", "KEEP_CURRENT"} and f.siblings:
            fams[f"{f.domain}::{f.family}"].append(f)
    for fam, grp in sorted(fams.items()):
        dates = sorted({g.date for g in grp if g.date})
        current = max(grp, key=lambda g: g.date or "0")
        others = [g.path for g in grp if g.path != current.path]
        shown = ", ".join(f"`{o}`" for o in others[:5]) + (" …" if len(others) > 5 else "")
        lines.append(f"| `{fam.split('::')[-1]}` | {fam.split('::')[0]} | {len(set(g.path for g in grp))} ({'→'.join(dates)}) | `{current.path}` | {shown} |")
    lines += ["", "## 五、正文死链（迁移前须修，否则索引校验不过）", ""]
    if dead_links:
        lines += [f"- `{a}` → `{b}`" for a, b in sorted(set(dead_links))[:80]]
        if len(set(dead_links)) > 80:
            lines.append(f"- …共 {len(set(dead_links))} 条")
    else:
        lines.append("无。")
    lines += [
        "",
        "## 六、执行顺序（建议分四批，每批后跑门禁）",
        "",
        "1. `DROP_EMPTY` + `PRUNE_UNREFERENCED` + `RELOCATE_RAW`：先减负（体积与噪声），不触碰结论。",
        "2. `WRAP_FLAT`：改结构，同步改 `REPORTS` 键、`_PREEXISTING_BROKEN` 与正文引用。",
        "3. `MERGE_TIMELINE` + `ARCHIVE_STALE`：只移早期版本，正文留一行指针，保证结论唯一来源。",
        "4. `REGISTER` + `FILL_PROVENANCE`：补溯源，跑 `python scripts/sync_report_provenance.py` 与",
        "   `python scripts/docs/check_governance.py`、`pytest tests/ao_shaping/scripts/test_report_provenance.py tests/ao_shaping/utils/test_check_documentation_links.py`。",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(findings: list[Finding], dead_links: list[tuple[str, str]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sorted(findings, key=lambda f: (ACTION_ORDER.get(f.action, 99), f.domain, f.path))
    (OUT_DIR / "migration_index.json").write_text(
        json.dumps(
            {
                "generated_by": "scripts/report/audit_report_tree.py",
                "spine": "scripts/_common/provenance.py::REPORTS",
                "findings": [asdict(f) for f in ordered],
                "dead_links": [{"from": a, "to": b} for a, b in sorted(set(dead_links))],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    with (OUT_DIR / "migration_plan.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["decision", "action", "path", "target", "kind", "domain", "launcher", "size_bytes", "reason"])
        writer.writeheader()
        for f in ordered:
            writer.writerow(
                {
                    "decision": f.decision,
                    "action": f.action,
                    "path": f.path,
                    "target": f.target,
                    "kind": f.kind,
                    "domain": f.domain,
                    "launcher": f.launcher,
                    "size_bytes": f.size,
                    "reason": f.reason,
                }
            )
    (OUT_DIR / "MIGRATION_INDEX.md").write_text(render_markdown(ordered, dead_links), encoding="utf-8", newline="\n")
    logger.info("写出 {} 条结论 → {}", len(ordered), OUT_DIR.relative_to(REPO_ROOT).as_posix())


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="按设备任务启动脚本审计 report/ 并生成迁移索引（只读）")
    parser.add_argument("--top", type=int, default=0, help="控制台只打印前 N 条非 KEEP 结论")
    parser.add_argument("--quiet", action="store_true", help="只写文件，不打印摘要")
    args = parser.parse_args()

    files = walk_report()
    nodes = collect_nodes(files)
    refs = build_reference_graph(files, nodes)
    findings = classify(nodes, files, refs)
    write_outputs(findings, _DEAD_LINKS)

    if not args.quiet:
        counts: dict[str, int] = defaultdict(int)
        sizes: dict[str, int] = defaultdict(int)
        for f in findings:
            counts[f.action] += 1
            sizes[f.action] += f.size
        print("\n动作汇总（条数 / 体量）")
        for action in sorted(counts, key=lambda a: ACTION_ORDER.get(a, 99)):
            print(f"  {action:22s} {counts[action]:5d}  {sizes[action] / 1e6:9.1f} MB")
        print(f"\n死链 {_DEAD_LINKS and len(set(_DEAD_LINKS)) or 0} 条")
        print(f"工件：report/_migration/{{MIGRATION_INDEX.md, migration_index.json, migration_plan.csv}}")
        if args.top:
            print(f"\n前 {args.top} 条待处置")
            for f in sorted((x for x in findings if x.action != "KEEP_CURRENT"), key=lambda x: (ACTION_ORDER.get(x.action, 99), -x.size))[: args.top]:
                print(f"  [{f.action}] {f.path} → {f.target or '—'} :: {f.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
