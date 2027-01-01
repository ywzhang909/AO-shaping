"""从既有报告正文抽取失败记录与排障条目，生成对照台账（默认只读）。

``report/`` 里的失败经验散落在 317 份报告的章节中（「本次实验失败的记录」「根因」「修复」
「故障判定」……），既查不到也串不起来。本脚本把它们抽成两层可交叉引用的台账::

    report/software-infra/logs/failure/<topic>.md            个案台账（F-<日期>-<序号>）
    report/software-infra/logs/troubleshooting/<topic>.md    可复用排障条目（T-<主题>-<序号>）
    report/software-infra/logs/FAILURE_TROUBLESHOOTING_MAP.md  个案 ↔ 条目 ↔ 正式报告 ↔ 启动脚本

设计取舍：

- **按主题聚合成台账，而不是一条记录一个文件**——400 条碎文件只会重演「一团乱麻」；
  ID 化条目 + 顶层对照表保证可检索、可引用、可增补。
- **台账是过程记录，不是结论来源**：每条都回链正式报告与设备任务启动脚本
  （``report/<topic>/...`` + ``provenance.REPORTS``），符合 ``docs/dev/agent_rules.md``
  「日志不得作为现行结论唯一来源」的红线。
- **只抽标题成节的正文**，无小节结构的散句忽略，避免把「复现」章节误判为失败记录。

用法::

    python scripts/report/extract_failure_notes.py                 # 干跑，打印分诊统计
    python scripts/report/extract_failure_notes.py --write         # 生成/刷新台账
    python scripts/report/extract_failure_notes.py --write --topic shape_trials
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._common.provenance import REPORTS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "report"
LOGS_DIR = REPORT_DIR / "software-infra" / "logs"
FAILURE_DIR = LOGS_DIR / "failure"
TROUBLE_DIR = LOGS_DIR / "troubleshooting"
MAP_FILE = LOGS_DIR / "FAILURE_TROUBLESHOOTING_MAP.md"
EVIDENCE_JSON = REPORT_DIR / "_migration" / "failure_notes.json"

SKIP_DIR_NAMES: frozenset[str] = frozenset({".git", "__pycache__", "node_modules"})

#: 个案信号（强）：标题须表达「这次确实受阻/失败」，避免把结果表、参数清单判成失败记录。
FAILURE_HEAD_RE = re.compile(
    r"(失败|未通过|不通过|未复现|报错|异常|超时|卡死|崩溃|死锁|挂起|中断|拒绝|失效|不可用"
    r"|退化|丢失|污染|陷阱|假读数|误判|推翻|返工|中止|弃用|搁置|跑废"
    r"|\bfailure\b|\bfailed\b|\bcrash(?:ed|ing)?\b|\btimeout\b|\bblocked\b|\breject(?:ed|ion)?\b"
    r"|\bincomplete\b|\btraceback\b|\bincident\b|\bbug\b|\babort\b)",
    re.I,
)


#: 排障信号（强）：标题须落在因果／处置链路上，不含「清单·判定·阈值·方案」这类结果词。
TROUBLE_HEAD_RE = re.compile(
    r"(根因|原因|机制|归因|诊断|排查|排障|定位|修复|处理|对策|措施|规避|绕过|兜底|订正|纠错|教训|复盘"
    r"|root cause|workaround|\bfix(?:es|ed)?\b|diagnos|triage|lessons|postmortem)",
    re.I,
)


#: 明确排除：纯复现/可复现性章节不是失败记录。
REPRO_ONLY_RE = re.compile(r"^\s*(\d+[.、]\s*)?(复现|可复现性?|复现命令|复现步骤|复现与自检|复现与门禁|附录\s*[A-Z]?[:：]?\s*复现)")

#: 聚类停用词：中文 2-gram 与英文词，出现即无区分度（标题里的编号词、通用动词）。
_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "本文", "本节", "本次", "该次", "相关", "说明", "记录", "小结", "问题", "情况", "结果", "结论",
        "分析", "数据", "实验", "报告", "内容", "方式", "方法", "使用", "进行", "无法", "已经", "未能",
        "一个", "为什么", "如何", "是否", "以下", "上述", "其中", "通过", "需要", "可以", "两种", "三类",
        "the", "and", "for", "with", "from", "this", "that", "are", "was", "how", "why", "not",
    }
)

#: 状态词：正文已自我标注处置结果时优先采用。
STATUS_RE = re.compile(r"(已修复|已解决|未解决|待复现|已替代|已推翻|不再采用|保留为|规避成功|无法修复)")

#: 正文硬异常证据：标题无信号时，正文前部出现这些才算一次真实受阻记录。
HARD_EVIDENCE_RE = re.compile(
    r"(Traceback|\bOSError\b|\bRuntimeError\b|\bValueError\b|exit\s*code|退出码|EXIT=|out of memory|\bOOM\b"
    r"|device busy|not connected|超时|无响应|挂死|未响应|code 0x[0-9A-Fa-f]{8})",
)

#: 结构性标题：清单／概览／目录一类的组织性小节，不是失败也不是排障。
STRUCTURAL_HEAD_RE = re.compile(
    r"(参数清单|关键参数|文件清单|目录结构|索引|概览|总览|背景|术语|参考文献|作者|署名|版本历史|变更日志|交付物|产出清单)"
    r"|\bcontents\b|\boverview\b|\bglossary\b|\breferences\b",
    re.I,
)

DATE_IN_NAME_RE = re.compile(r"20\d{6}")
CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.M)
NUMBER_RE = re.compile(r"\d+\.\d+|0x[0-9A-Fa-f]{4,}|\bEXIT\b|exit\s*code")

#: 每条个案正文的截断长度（台账要一眼读完，长证据回链原报告）。
MAX_BODY_CHARS = 1400

#: 正文短于此长度视为证据不足，不入库（过滤标题党式小节）。
MIN_BODY_CHARS = 120

_REPORT_PREFIX = "report/"


@dataclass
class Note:
    """一条从报告正文抽出的记录。"""

    note_id: str
    kind: str  # failure | troubleshooting
    topic: str
    date: str
    source_report: str
    launcher: str
    heading: str
    body: str
    status: str
    evidence: int
    links: list[str] = field(default_factory=list)
    rule_refs: list[str] = field(default_factory=list)
    signature: str = ""
    terms: list[str] = field(default_factory=list)
    launcher_src: str = "none"  # registered | inferred | none
    evidence_kind: str = "heading"  # heading | body（标题无信号、正文硬异常证据兜底）


@dataclass
class Rule:
    """聚合后的可复用排障条目。"""

    rule_id: str
    topic: str
    title: str
    signature: str
    causes: list[str]
    fixes: list[str]
    note_ids: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def iter_markdown() -> list[str]:
    """report/ 下全部 markdown 的仓库相对路径。"""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPORT_DIR):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        for name in filenames:
            if name.endswith(".md"):
                out.append((Path(dirpath) / name).relative_to(REPO_ROOT).as_posix())
    return sorted(out)




def split_sections(text: str) -> list[tuple[str, str, int]]:
    """把正文切成 (标题, 该节内容, 标题层级)。"""
    matches = list(re.finditer(r"^(#{1,6})\s*(.+?)\s*$", text, re.M))
    sections: list[tuple[str, str, int]] = []
    for idx, m in enumerate(matches):
        level = len(m.group(1))
        start = m.end()
        end = len(text)
        for nxt in matches[idx + 1 :]:
            if len(nxt.group(1)) <= level:
                end = nxt.start()
                break
        sections.append((m.group(2).strip(), text[start:end].strip(), level))
    return sections


def date_of(rel: str, body: str) -> str:
    """取记录日期：文件名里的 YYYYMMDD 优先，其次正文首个日期。"""
    m = DATE_IN_NAME_RE.search(Path(rel).name) or DATE_IN_NAME_RE.search(body[:400])
    if not m:
        return ""
    d = m.group(0)
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def launcher_src_of(rel: str, hint: str = "") -> str:
    """标注回链脚本来源：``registered``（溯源登记）／``inferred``（正文推断）／``none``。"""
    entry = REPORTS.get(rel)
    if entry is not None and (entry.script or "").strip():
        return "registered"
    if launcher_of(rel, hint):
        return "inferred"
    return "none"


def launcher_of(rel: str, hint: str = "") -> str:
    """回链设备任务启动脚本。溯源唯一来源是 ``provenance.REPORTS``；

    登记缺失或 ``script`` 为空时，退回在报告正文里找脚本路径作为**推断值**，
    只用于台账回链，不作为溯源依据（``launcher_src`` 会标注来源）。
    """
    entry = REPORTS.get(rel)
    if entry is not None:
        script = (entry.script or "").strip()
        if script:
            return script
        extras = [str(s).strip() for s in getattr(entry, "extra_scripts", ()) if str(s).strip()]
        if extras:
            return extras[0]
    m = re.search(r"scripts/[\w/\-]+\.py", hint or "")
    return m.group(0) if m else ""


def trim(body: str) -> str:
    """压缩证据正文：保留代码块与表格行，去掉图片与冗余空行。"""
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) > MAX_BODY_CHARS:
        cut = body[:MAX_BODY_CHARS]
        fence = cut.count("```") % 2
        cut = cut.rsplit("\n", 1)[0] + ("\n\n…（正文截断，完整证据见来源报告）" if not fence else "\n```")
        body = cut
    return body


def head_terms(heading: str) -> list[str]:
    """标题切词：英文/数字词整取，中文串切成 2-gram，供跨报告聚类用。"""
    terms: list[str] = []
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_.\-]{1,}|[一-鿿]+", heading):
        chunk = m.group(0)
        if chunk[0].isascii():
            low = chunk.lower().strip("._-")
            if len(low) > 1 and low not in _STOP_TOKENS:
                terms.append(low)
            continue
        for i in range(len(chunk) - 1):
            gram = chunk[i : i + 2]
            if gram not in _STOP_TOKENS:
                terms.append(gram)
    return terms


def key_term(terms: list[str], freq: Counter[str], generic: int) -> str:
    """取标题里「不算太泛、也不算太偏」的最高频词作为聚类键；无则退回首词。"""
    ranked = [t for t in terms if 2 <= freq[t] <= generic]
    if not ranked:
        ranked = [t for t in terms if freq[t] >= 2] or terms
    if not ranked:
        return ""
    return max(ranked, key=lambda t: (freq[t], -terms.index(t)))


def extract(topic_filter: str | None) -> list[Note]:
    """扫描全部报告，抽出个案与排障两类记录（签名在第二轮按词频回填）。"""
    notes: list[Note] = []
    seq: Counter[str] = Counter()
    for rel in iter_markdown():
        topic = rel.split("/")[1] if len(rel.split("/")) > 2 else "(report 根)"
        if topic_filter and topic != topic_filter:
            continue
        if topic == "software-infra" and "/logs/" in rel:
            continue  # 台账自身不参与再抽取，避免自我循环
        if topic == "_migration":
            continue  # 审计工具产物，不是实验报告
        try:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for heading, raw_body, _level in split_sections(text):
            if REPRO_ONLY_RE.match(heading) or STRUCTURAL_HEAD_RE.search(heading):
                continue
            head_fail = bool(FAILURE_HEAD_RE.search(heading))
            head_trouble = bool(TROUBLE_HEAD_RE.search(heading))
            if head_fail or head_trouble:
                evidence_kind = "heading"
            else:
                # 标题无信号时，只有正文前部带硬异常证据（Traceback/退出码/设备失联…）才收。
                if not HARD_EVIDENCE_RE.search(raw_body[:400]):
                    continue
                evidence_kind = "body"
            body = trim(raw_body)
            if len(body) < MIN_BODY_CHARS:
                continue
            kind = "troubleshooting" if head_trouble and not head_fail else "failure"
            date = date_of(rel, body)
            seq[(topic, date, kind)] += 1
            stamp = date.replace("-", "") if date else "undated"
            note_id = f"{'F' if kind == 'failure' else 'T'}-{stamp}-{seq[(topic, date, kind)]:02d}"
            st = STATUS_RE.search(body)
            notes.append(
                Note(
                    note_id=note_id,
                    kind=kind,
                    topic=topic,
                    date=date,
                    source_report=rel,
                    launcher=launcher_of(rel, text),
                    launcher_src=launcher_src_of(rel, text),
                    evidence_kind=evidence_kind,
                    heading=heading,
                    body=body,
                    status=st.group(1) if st else "",
                    evidence=len(CODE_FENCE_RE.findall(body)) * 2
                    + len(TABLE_ROW_RE.findall(body))
                    + min(len(NUMBER_RE.findall(body)), 12),
                    links=sorted(set(re.findall(r"\((?!https?:)([^)#\s]+\.md)\)", raw_body))),
                    terms=head_terms(heading),
                )
            )
    freq = Counter(t for n in notes for t in n.terms)
    generic = max(3, int(len(notes) * 0.12))  # 出现在 >12% 记录里的词太泛，不作聚类键
    for n in notes:
        n.signature = key_term(n.terms, freq, generic)
    logger.info(
        "抽出记录 {} 条（个案 {}，排障素材 {}），聚类键 {} 个",
        len(notes),
        sum(1 for n in notes if n.kind == "failure"),
        sum(1 for n in notes if n.kind == "troubleshooting"),
        len({(n.topic, n.signature) for n in notes}),
    )
    return notes


def build_rules(notes: list[Note]) -> list[Rule]:
    """把记录按 (主题, 聚类键) 聚成可复用排障条目：≥2 条同源才成条目，单条留在个案台账。"""
    groups: dict[tuple[str, str], list[Note]] = defaultdict(list)
    for n in notes:
        if n.signature:
            groups[(n.topic, n.signature)].append(n)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rules: list[Rule] = []
    per_topic: Counter[str] = Counter()
    for (topic, sig), grp in ordered:
        if len(grp) < 2:
            continue
        per_topic[topic] += 1
        causes: list[str] = []
        fixes: list[str] = []
        for n in sorted(grp, key=lambda x: -x.evidence):
            for line in n.body.splitlines():
                s = line.strip(" ->·*|0123456789.")
                if len(s) < 8 or s.startswith("|") or s.startswith("```"):
                    continue
                if re.match(r"^(修复|处理|对策|措施|规避|绕过|建议|改法|方案|解决|应)", s):
                    fixes.append(s[:240])
                elif re.match(r"^(根因|原因|机制|为何|为什么|诊断|由于|因为|导致|失效|问题)", s):
                    causes.append(s[:240])
        rules.append(
            Rule(
                rule_id=f"T-{topic[:16].replace('_', '')}-{per_topic[topic]:02d}",
                topic=topic,
                title=max(grp, key=lambda x: x.evidence).heading[:90],
                signature=sig,
                causes=list(dict.fromkeys(causes))[:6],
                fixes=list(dict.fromkeys(fixes))[:6],
                note_ids=[g.note_id for g in sorted(grp, key=lambda x: x.note_id)],
                sources=sorted({g.source_report for g in grp}),
            )
        )
    logger.info("聚合排障条目 {} 条（覆盖 {} 组，单条不成组 {} 组）", len(rules), len(groups), sum(1 for g in groups.values() if len(g) < 2))
    return rules


def link_cases_to_rules(notes: list[Note], rules: list[Rule]) -> None:
    """把失败个案挂到排障条目上：同主题同聚类键优先，其次同来源报告。"""
    by_key: dict[tuple[str, str], Rule] = {}
    by_source: dict[str, list[Rule]] = defaultdict(list)
    for r in rules:
        by_key.setdefault((r.topic, r.signature), r)
        for s in r.sources:
            by_source[s].append(r)
    for n in notes:
        refs: list[str] = []
        if r := by_key.get((n.topic, n.signature)):
            refs.append(r.rule_id)
        refs += [r.rule_id for r in by_source.get(n.source_report, []) if r.rule_id not in refs]
        n.rule_refs = refs[:6]


def render_failure_ledger(topic: str, items: list[Note]) -> str:
    """个案台账（一个主题一份，条目按日期倒序）。"""
    lines = [
        f"# {topic} 失败个案台账",
        "",
        "> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；",
        "> 补充经验请写回对应的正式报告，再重跑本脚本。",
        "> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。",
        "> 文档状态：历史冻结（个案事实以来源报告为准）。",
        "",
        f"共 {len(items)} 条。",
        "",
    ]
    for n in sorted(items, key=lambda x: (x.date or "0", x.note_id), reverse=True):
        src = n.source_report.removeprefix("report/")
        lines += [
            f"## {n.note_id} {n.heading}",
            "",
            f"- **日期**：{n.date or '未标注'}　**状态**：{n.status or '未标注'}　**证据密度**：{n.evidence}",
            f"- **证据来源**：{'标题信号' if n.evidence_kind == 'heading' else '正文硬异常证据兜底（标题本身无信号）'}",
            f"- **来源报告**：[{Path(n.source_report).name}](../../../{src})" ,
            f"- **设备任务启动脚本**：`{n.launcher or '未登记溯源'}`{'（正文推断）' if n.launcher_src == 'inferred' else ''}"
            f"{'（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）' if n.launcher_src == 'none' else ''}",
            f"- **关联排障条目**：{', '.join(n.rule_refs) or '待归纳'}",
            "",
            n.body,
            "",
        ]
    return "\n".join(lines) + "\n"


def render_troubleshooting(topic: str, rules: list[Rule]) -> str:
    """可复用排障条目（症状→根因→处置→验证）。"""
    lines = [
        f"# {topic} 排障对照条目",
        "",
        "> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；",
        "> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。",
        "> **不作为现行结论依据**——现行结论以正式报告为准。",
        "> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。",
        "",
        f"共 {len(rules)} 条。",
        "",
    ]
    for r in sorted(rules, key=lambda x: x.rule_id):
        lines += [f"## {r.rule_id} {r.title}", ""]
        lines += [f"- **症状**：{r.signature}", f"- **支撑个案**：{', '.join(r.note_ids[:8])}{' …' if len(r.note_ids) > 8 else ''}"]
        lines += ["- **根因**：" + "；".join(r.causes[:3]) if r.causes else "- **根因**：来源正文未写成因果句，见下方处置与个案"]
        lines += ["- **处置**：" + "；".join(r.fixes[:3]) if r.fixes else "- **处置**：见来源报告"]
        lines += [f"- **验证入口**：{'、'.join(f'[{Path(s).name}](../../../{s.removeprefix(_REPORT_PREFIX)})' for s in r.sources[:3])}"]
        lines.append("")
    return "\n".join(lines) + "\n"


def render_map(notes: list[Note], rules: list[Rule]) -> str:
    """顶层对照表：个案 ↔ 排障条目 ↔ 正式报告 ↔ 启动脚本。"""
    by_topic: dict[str, list[Note]] = defaultdict(list)
    for n in notes:
        by_topic[n.topic].append(n)
    lines = [
        "# 失败与排障对照总表",
        "",
        "> 由 `python scripts/report/extract_failure_notes.py --write` 生成。",
        "> 用途：新实验开工前先按症状扫一遍本表，避免重复踩同一坑；",
        "> 台账条目是过程记录，**现行结论一律以「正式报告」列为准**。",
        "",
        "## 一、主题概览",
        "",
        "| 主题 | 个案 | 排障条目 | 个案台账 | 排障条目表 |",
        "|---|---|---|---|---|",
    ]
    for topic in sorted(by_topic):
        fr = [r for r in rules if r.topic == topic]
        lines.append(
            f"| `{topic}` | {len(by_topic[topic])} | {len(fr)} | "
            f"[failure/{topic}.md](failure/{topic}.md) | [troubleshooting/{topic}.md](troubleshooting/{topic}.md) |"
        )
    lines += [
        "",
        "## 二、高频症状 TOP 20（按证据密度）",
        "",
        "| 个案 | 日期 | 症状 | 关联排障条目 | 正式报告 | 启动脚本 |",
        "|---|---|---|---|---|---|",
    ]
    top = sorted(notes, key=lambda n: -n.evidence)[:20]
    for n in top:
        rules_for = ", ".join(n.rule_refs) or "待归纳"
        lines.append(
            f"| {n.note_id} | {n.date or '—'} | {n.heading[:36].replace('|', '/')} | {rules_for} | "
            f"[报告](../../{n.source_report.removeprefix(_REPORT_PREFIX)}) | `{n.launcher or '—'}` |"
        )
    lines += ["", "## 三、排障条目索引", "", "| 条目 | 主题 | 症状签名 | 支撑个案数 | 来源报告 |", "|---|---|---|---|---|"]
    for r in sorted(rules, key=lambda x: (-len(x.note_ids), x.rule_id))[:60]:
        lines.append(f"| {r.rule_id} | `{r.topic}` | {r.signature[:40] or '—'} | {len(r.note_ids)} | {'、'.join(f'`{Path(s).name}`' for s in r.sources[:2])} |")
    lines += ["", "## 四、溯源缺口（个案所在报告未登记生成脚本）", ""]
    gaps = [n for n in notes if n.launcher_src != "registered"]
    inferred = [n for n in gaps if n.launcher_src == "inferred"]
    none = [n for n in gaps if n.launcher_src == "none"]
    lines += [
        f"- **推断回链**：{len(inferred)} 条（报告未登记 `script`，正文中查到脚本路径，仅作参考，不构成溯源）。",
        f"- **完全缺位**：{len(none)} 条，涉及 {len({n.source_report for n in none})} 份报告；清单见 `report/_migration/migration_plan.csv` 的 `FILL_PROVENANCE` 行。",
    ]
    lines.append("")
    return "\n".join(lines) + "\n"


def write_ledgers(notes: list[Note], rules: list[Rule]) -> list[str]:
    """落盘三份台账与证据 JSON，返回写出的路径。"""
    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    TROUBLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_JSON.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    by_topic: dict[str, list[Note]] = defaultdict(list)
    for n in notes:
        by_topic[n.topic].append(n)
    for topic, items in sorted(by_topic.items()):
        cases = [n for n in items if n.kind == "failure"]
        if not cases:
            continue  # 无个案的主题不落 failure 台账，避免空文件
        p = FAILURE_DIR / f"{topic}.md"
        p.write_text(render_failure_ledger(topic, cases), encoding="utf-8", newline="\n")
        written.append(p.relative_to(REPO_ROOT).as_posix())
    rule_topic: dict[str, list[Rule]] = defaultdict(list)
    for r in rules:
        rule_topic[r.topic].append(r)
    for topic, rs in sorted(rule_topic.items()):
        if len(rs) < 2:
            continue  # 单条不成「条目表」，留在个案台账里即可
        p = TROUBLE_DIR / f"{topic}.md"
        p.write_text(render_troubleshooting(topic, rs), encoding="utf-8", newline="\n")
        written.append(p.relative_to(REPO_ROOT).as_posix())
    MAP_FILE.write_text(render_map(notes, rules), encoding="utf-8", newline="\n")
    written.append(MAP_FILE.relative_to(REPO_ROOT).as_posix())
    EVIDENCE_JSON.write_text(
        json.dumps({"generated_by": "scripts/report/extract_failure_notes.py", "notes": [asdict(n) for n in notes], "rules": [asdict(r) for r in rules]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    written.append(EVIDENCE_JSON.relative_to(REPO_ROOT).as_posix())
    return written


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="从报告正文抽取失败记录与排障条目，生成对照台账")
    parser.add_argument("--topic", help="只处理指定主题目录")
    parser.add_argument("--write", action="store_true", help="落盘台账（默认只干跑统计）")
    parser.add_argument("--min-evidence", type=int, default=0, help="过滤证据密度低于阈值的条目")
    args = parser.parse_args()

    notes = extract(args.topic)
    if args.min_evidence:
        notes = [n for n in notes if n.evidence >= args.min_evidence]
    rules = build_rules(notes)
    link_cases_to_rules(notes, rules)

    cases = [n for n in notes if n.kind == "failure"]
    print(f"\n分诊结果：个案 {len(cases)} 条 / 排障素材 {len(notes) - len(cases)} 条 / 聚合条目 {len(rules)} 条")
    print("\n按主题（个案 | 条目 | 未登记溯源脚本的个案）")
    for topic in sorted({n.topic for n in notes}):
        c = [n for n in cases if n.topic == topic]
        r = [x for x in rules if x.topic == topic]
        print(f"  {topic:26s} {len(c):4d} | {len(r):4d} | 未登记溯源 {sum(1 for n in c if n.launcher_src != 'registered'):3d}")
    if args.write:
        for rel in write_ledgers(notes, rules):
            print("  写出", rel)
        print("\n下一步：python scripts/sync_report_provenance.py && python scripts/docs/check_governance.py")
    else:
        print("\n（干跑，未写文件；加 --write 落盘）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
