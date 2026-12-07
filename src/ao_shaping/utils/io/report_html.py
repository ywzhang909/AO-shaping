"""Render an experiment report's markdown as one self-contained HTML page.

Every hardware session in this repository ends in a markdown report under
``report/`` (three phases for MIL sessions, one probe report for an optical-path
probe). Those reports are readable in an editor but awkward to share and to
read on a phone, so each one can be published as a private page through
``magpie-artifacts``. This module is the device-free half of that: markdown in,
one HTML document out, with images inlined as ``data:`` URIs.

The conversion is deliberately a fixed subset of GitHub-flavoured markdown --
the subset the reports actually use (headings, GFM tables, fenced code,
nested lists, blockquotes, links, images, bold / italic / inline code, ``<br>``,
and the ``<!-- provenance:start -->`` block the repo's reporting rules require).
It is pure: file access and image size limits live in the caller
(``scripts/report/render_report_artifact.py``), which passes an ``image_resolver``.

Usage from the CLI is in ``docs/dev/report_artifact.md``; the skills that
prescribe reports (``slm-mil-transfer``, ``ao-optical-path-calibration``,
``ao-diffraction-efficiency``) each point at it.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConvertedReport",
    "ImageResolver",
    "InlineImage",
    "convert_markdown",
    "render_report_html",
]


@dataclass(frozen=True)
class InlineImage:
    """A resolved image reference.

    ``src`` is what goes into the ``<img src>`` attribute: a ``data:`` URI for an
    inlined local file, or an unchanged ``http(s)`` URL. ``note`` is shown under
    the figure when the caller had to degrade the embed (too large, missing);
    ``None`` means the image is embedded as-is.
    """

    src: str
    note: str | None = None


ImageResolver = Callable[[str], InlineImage | None]


@dataclass(frozen=True)
class ConvertedReport:
    """The pieces of one rendered report.

    ``headings`` holds ``(level, text, anchor)`` in document order, with the
    document title (the first ``#`` line) removed -- it becomes the page header,
    not a heading inside the body.
    """

    title: str
    body_html: str
    headings: tuple[tuple[int, str, str], ...] = ()
    image_notes: tuple[str, ...] = ()

    def toc_html(self) -> str:
        """A two-level table of contents: sections, each with its sub-sections."""
        entries = [(level, text, anchor) for level, text, anchor in self.headings if level >= 2]
        if not entries:
            return ""
        sections: list[tuple[str, str, list[tuple[str, str]]]] = []
        for level, text, anchor in entries:
            if level == 2 or not sections:
                sections.append((text, anchor, []))
            else:
                sections[-1][2].append((text, anchor))
        items: list[str] = []
        for text, anchor, subs in sections:
            label = _inline(text, None, None, anchors=False)
            if subs:
                inner = "".join(
                    f'<li><a href="#{sub_anchor}">{_inline(sub_text, None, None, anchors=False)}</a></li>'
                    for sub_text, sub_anchor in subs
                )
                items.append(f'<li><a href="#{anchor}">{label}</a><ul class="toc-sub">{inner}</ul></li>')
            else:
                items.append(f'<li><a href="#{anchor}">{label}</a></li>')
        return '<nav class="toc" aria-label="目录"><p class="toc-title">目录</p><ul>' + "".join(items) + "</ul></nav>"


# --------------------------------------------------------------------------- #
# Inline conversion
# --------------------------------------------------------------------------- #

_TOKEN = "\x00{}\x00"
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
_LINK_RE = re.compile(r"(?<!!)\[(?P<text>[^\]]+)\]\((?P<href>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
_BOLD_RE = re.compile(r"\*\*(?!\s)(.+?)(?<!\s)\*\*|__(?!\s)(.+?)(?<!\s)__")
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_BR_RE = re.compile(r"<br\s*/?>")


def _image_html(match: re.Match[str], resolver: ImageResolver | None, notes: list[str]) -> str:
    alt = match.group("alt").strip()
    target = match.group("src").strip()
    caption = alt or target
    resolved = resolver(target) if resolver is not None else None
    if resolved is None or not resolved.src:
        reason = resolved.note if resolved is not None else None
        notes.append(f"{target}（{reason}）" if reason else target)
        why = f'<br>{html.escape(reason, quote=False)}' if reason else ""
        return (
            '<figure class="missing">'
            f'<div class="missing-box">图片未内联：<code>{html.escape(target)}</code>{why}</div>'
            f"<figcaption>{html.escape(caption, quote=False)}</figcaption></figure>"
        )
    note = ""
    if resolved.note:
        notes.append(f"{target}（{resolved.note}）")
        note = f'<span class="img-note">{html.escape(resolved.note)}</span>'
    return (
        f'<figure><img src="{html.escape(resolved.src)}" alt="{html.escape(caption)}" loading="lazy">'
        f"<figcaption>{html.escape(caption, quote=False)}{note}</figcaption></figure>"
    )


def _link_html(match: re.Match[str]) -> str:
    text = html.escape(match.group("text").strip(), quote=False)
    href = match.group("href").strip()
    cls = ' class="xref"' if href.split("#", 1)[0].endswith(".md") else ""
    return f'<a href="{html.escape(href)}"{cls}>{text}</a>'


def _inline(
    text: str,
    resolver: ImageResolver | None,
    notes: list[str] | None = None,
    *,
    anchors: bool = True,
) -> str:
    """Convert one line of inline markdown, keeping code and links verbatim.

    ``anchors=False`` renders a markdown link as its text only: the table of
    contents already wraps every entry in an ``<a>``, and a nested anchor
    would be invalid HTML and steal the entry's own target.
    """
    held: list[str] = []
    image_notes: list[str] = notes if notes is not None else []

    def hold(fragment: str) -> str:
        held.append(fragment)
        return _TOKEN.format(len(held) - 1)

    text = _CODE_SPAN_RE.sub(lambda m: hold(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = _BR_RE.sub(lambda _m: hold("<br>"), text)
    text = _IMAGE_RE.sub(lambda m: hold(_image_html(m, resolver, image_notes)), text)
    if anchors:
        text = _LINK_RE.sub(lambda m: hold(_link_html(m)), text)
    else:
        text = _LINK_RE.sub(lambda m: hold(html.escape(m.group("text").strip(), quote=False)), text)
    text = html.escape(text, quote=False)
    text = _BOLD_RE.sub(lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>", text)
    text = _ITALIC_RE.sub(r"<em>\1</em>", text)
    text = _STRIKE_RE.sub(r"<del>\1</del>", text)
    for index in range(len(held) - 1, -1, -1):
        text = text.replace(_TOKEN.format(index), held[index])
    return text


# --------------------------------------------------------------------------- #
# Block conversion
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_FENCE_RE = re.compile(r"^\s*```(\S*)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
_HR_RE = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
_COMMENT_ONLY_RE = re.compile(r"^\s*<!--.*-->\s*$")


def _split_row(line: str) -> list[str]:
    inner = line.strip()
    inner = inner.replace("\\|", "\x01")
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    return [cell.strip().replace("\x01", "|") for cell in inner.split("|")]


def _is_table_start(lines: Sequence[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    head, sep = lines[index], lines[index + 1]
    if "|" not in head or "|" not in sep:
        return False
    if not _TABLE_SEP_RE.match(sep):
        return False
    return sum(1 for chunk in sep.split("|") if "-" in chunk) >= 1


def _render_table(lines: Sequence[str], index: int, resolver: ImageResolver | None, notes: list[str]) -> tuple[str, int]:
    header = _split_row(lines[index])
    aligns: list[str] = []
    for cell in _split_row(lines[index + 1]):
        stripped = cell.strip()
        if stripped.startswith(":") and stripped.endswith(":"):
            aligns.append("center")
        elif stripped.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    rows: list[list[str]] = []
    cursor = index + 2
    while cursor < len(lines) and "|" in lines[cursor] and lines[cursor].strip():
        rows.append(_split_row(lines[cursor]))
        cursor += 1

    def body_of(text: str) -> str:
        return _inline(text, resolver, notes)

    def cell(tag: str, text: str, column: int) -> str:
        align = aligns[column] if column < len(aligns) else "left"
        cls = f' class="{align}"' if align != "left" else ""
        return f"<{tag}{cls}>{body_of(text)}</{tag}>"

    head = "".join(cell("th", text, column) for column, text in enumerate(header))
    body = "".join(
        "<tr>" + "".join(cell("td", row[column] if column < len(row) else "", column) for column in range(len(header))) + "</tr>"
        for row in rows
    )
    column_count = len(header)
    # 窄屏 (max-width:900px) 换一份「标签: 值」的堆叠版：宽表在手机上必然
    # 把第 5、6 列挤出屏幕且滚动条不显眼，读者以为数据缺失。堆叠版把每一行
    # 摊成若干标签-值对，首列作为该组的标题，全部内容都在屏内。
    stacked = "".join(
        "<div class=\"stack-row\">"
        + f'<div class="stack-lead">{body_of(row[0] if row else "")}</div>'
        + "".join(
            f'<div class="stack-item"><span class="stack-key">{body_of(header[column])}</span>'
            f'<span class="stack-val">{body_of(row[column] if column < len(row) else "")}</span></div>'
            for column in range(1, column_count)
        )
        + "</div>"
        for row in rows
    )
    return (
        '<div class="table-wrap">'
        f'<table class="table-wide"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
        f'<div class="table-stack">{stacked}</div>'
        "</div>",
        cursor,
    )


def _render_list(lines: Sequence[str], index: int, resolver: ImageResolver | None, notes: list[str]) -> tuple[str, int]:
    items: list[tuple[int, bool, str]] = []
    cursor = index
    while cursor < len(lines):
        unordered = _UL_RE.match(lines[cursor])
        ordered = _OL_RE.match(lines[cursor])
        if unordered:
            items.append((len(unordered.group(1).expandtabs(2)), False, unordered.group(2)))
        elif ordered:
            items.append((len(ordered.group(1).expandtabs(2)), True, ordered.group(2)))
        elif lines[cursor].strip() and items and items[-1][0] > 0 and lines[cursor].startswith((" ", "\t")):
            # A wrapped continuation line belongs to the item above.
            indent, kind, text = items[-1]
            items[-1] = (indent, kind, f"{text} {lines[cursor].strip()}")
        else:
            break
        cursor += 1

    def build(start: int, indent: int) -> tuple[str, int]:
        tag = "ol" if items[start][1] else "ul"
        parts: list[str] = [f"<{tag}>"]
        position = start
        while position < len(items):
            item_indent, ordered, text = items[position]
            if item_indent < indent:
                break
            if item_indent > indent:
                nested, position = build(position, item_indent)
                parts.append(nested)
                continue
            if ordered != (tag == "ol"):
                break
            parts.append(f"<li>{_inline(text, resolver, notes)}")
            position += 1
            if position < len(items) and items[position][0] > indent:
                nested, position = build(position, items[position][0])
                parts.append(nested)
            parts.append("</li>")
        parts.append(f"</{tag}>")
        return "".join(parts), position

    rendered, position = build(0, items[0][0])
    while position < len(items):
        more, position = build(position, items[position][0])
        rendered += more
    return rendered, cursor


def _render_provenance(lines: Sequence[str], index: int, resolver: ImageResolver | None, notes: list[str]) -> tuple[str, int]:
    rows: list[tuple[str, str]] = []
    cursor = index + 1
    while cursor < len(lines) and "provenance:end" not in lines[cursor]:
        raw = lines[cursor].strip().lstrip(">").strip()
        if raw:
            label_match = re.match(r"^\*\*(?P<label>.+?)\*\*\s*[:：]\s*(?P<value>.*)$", raw)
            if label_match:
                label = html.escape(label_match.group("label").strip(), quote=False)
                value = _inline(label_match.group("value").strip(), resolver, notes)
                # 同一键在报告里常被作者重复使用（连续的"数据/关联脚本"），逐条渲染
                # 视觉上像缺陷。合并为一行、以分号续接，语义不变、条数更少。
                if rows and rows[-1][0] == label:
                    rows[-1] = (label, f"{rows[-1][1]}；{value}")
                else:
                    rows.append((label, value))
            else:
                rows.append(("", _inline(raw, resolver, notes)))
        cursor += 1
    body = "".join(
        f'<div class="prov-row"><span class="prov-key">{label}</span><span class="prov-val">{value}</span></div>'
        if label
        else f'<div class="prov-row"><span class="prov-val">{value}</span></div>'
        for label, value in rows
    )
    return f'<aside class="provenance"><p class="prov-title">溯源</p>{body}</aside>', min(cursor + 1, len(lines))


def convert_markdown(markdown_text: str, *, image_resolver: ImageResolver | None = None) -> ConvertedReport:
    """Convert a report's markdown into a page title and body HTML.

    ``image_resolver`` maps an image reference as written in the report to an
    :class:`InlineImage`, or to ``None`` when the file cannot be embedded (the
    figure then renders as a labelled placeholder). Resolution is the caller's
    job so this function stays free of file-system access and can be tested
    offline.
    """
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    notes: list[str] = []
    title = ""
    headings: list[tuple[int, str, str]] = []
    blocks: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if "provenance:start" in stripped and stripped.startswith("<!--"):
            fragment, index = _render_provenance(lines, index, image_resolver, notes)
            blocks.append(fragment)
            continue

        if _COMMENT_ONLY_RE.match(line):
            index += 1
            continue

        fence = _FENCE_RE.match(line)
        if fence:
            language = fence.group(1)
            cursor = index + 1
            body: list[str] = []
            while cursor < len(lines) and not _FENCE_RE.match(lines[cursor]):
                body.append(lines[cursor])
                cursor += 1
            lang_attr = f' data-lang="{html.escape(language)}"' if language else ""
            blocks.append(f"<pre{lang_attr}><code>{html.escape(chr(10).join(body))}</code></pre>")
            index = min(cursor + 1, len(lines))
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2).strip()
            if level == 1 and not title:
                title = re.sub(r"[`*_]", "", text)
            else:
                anchor = f"sec-{len(headings) + 1}"
                headings.append((level, text, anchor))
                blocks.append(f'<h{level} id="{anchor}">{_inline(text, image_resolver, notes)}</h{level}>')
            index += 1
            continue

        if _is_table_start(lines, index):
            fragment, index = _render_table(lines, index, image_resolver, notes)
            blocks.append(fragment)
            continue

        if _UL_RE.match(line) or _OL_RE.match(line):
            fragment, index = _render_list(lines, index, image_resolver, notes)
            blocks.append(fragment)
            continue

        if stripped.startswith(">"):
            quoted: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quoted.append(lines[index].strip().lstrip(">").strip())
                index += 1
            blocks.append(f'<blockquote><p>{_inline(" ".join(quoted), image_resolver, notes)}</p></blockquote>')
            continue

        if _HR_RE.match(line):
            blocks.append("<hr>")
            index += 1
            continue

        paragraph: list[str] = []
        while index < len(lines):
            candidate = lines[index]
            if not candidate.strip():
                break
            if (
                _HEADING_RE.match(candidate)
                or _FENCE_RE.match(candidate)
                or _UL_RE.match(candidate)
                or _OL_RE.match(candidate)
                or candidate.strip().startswith(">")
                or _HR_RE.match(candidate)
                or _COMMENT_ONLY_RE.match(candidate)
                or _is_table_start(lines, index)
            ):
                break
            paragraph.append(candidate.strip())
            index += 1
        if paragraph:
            blocks.append(f"<p>{_inline(' '.join(paragraph), image_resolver, notes)}</p>")

    return ConvertedReport(
        title=title or "实验报告",
        body_html="\n".join(blocks),
        headings=tuple(headings),
        image_notes=tuple(notes),
    )


# --------------------------------------------------------------------------- #
# Document shell
# --------------------------------------------------------------------------- #

_CSS = """
:root{
  --bg:#f5f6f8;--panel:#ffffff;--ink:#1b1f24;--muted:#5c6672;--line:#e1e5ea;
  --accent:#0f766e;--accent-soft:#e7f4f2;--code-bg:#101820;--code-ink:#e6edf3;
  --head:#f0f3f6;--zebra:#fafbfc;--warn:#8a5a00;--warn-bg:#fff6e0;
}
@media (prefers-color-scheme:dark){
  :root{--bg:#14171b;--panel:#1b1f24;--ink:#e6e9ec;--muted:#9aa5b1;--line:#2c323a;
  --accent:#5eead4;--accent-soft:#12312e;--code-bg:#0b0f14;--code-ink:#dfe7ee;
  --head:#20262d;--zebra:#1e2329;--warn:#f3c969;--warn-bg:#3a2f14;}
}
*{box-sizing:border-box}
html{color-scheme:light dark}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15.5px/1.75 "Segoe UI","Source Han Sans SC","Noto Sans SC",system-ui,-apple-system,sans-serif;
  -webkit-font-smoothing:antialiased}
.page{max-width:1180px;margin:0 auto;padding:36px 24px 72px}
.report-head{padding-bottom:20px;margin-bottom:28px;border-bottom:1px solid var(--line)}
.eyebrow{margin:0 0 6px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.report-head h1{margin:0 0 10px;font-size:30px;line-height:1.3;font-weight:650;letter-spacing:-.01em}
.meta{margin:0;font-size:13.5px;color:var(--muted)}
.meta code{background:var(--head);padding:1px 6px;border-radius:5px}
.layout{display:grid;grid-template-columns:212px minmax(0,1fr);gap:44px;align-items:start}
.toc{position:sticky;top:28px;max-height:calc(100vh - 56px);overflow-y:auto;overflow-x:hidden;
  font-size:13.5px;line-height:1.65;border-left:2px solid var(--line);padding-left:14px;
  padding-bottom:10px;margin:0 0 24px}
.toc-title{margin:0 0 8px;font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.toc ul{list-style:none;margin:0;padding:0}
.toc li{margin:3px 0}
.toc a{color:var(--muted);text-decoration:none;display:block;padding:2px 0;overflow-wrap:anywhere}
.toc a:hover{color:var(--accent)}
.toc code{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:.9em;
  color:var(--accent);background:none;padding:0}
.toc .toc-sub ul{margin-left:10px;padding-left:10px;border-left:1px solid var(--line)}
.report h2{margin:44px 0 14px;padding-bottom:8px;font-size:22px;font-weight:640;border-bottom:1px solid var(--line);scroll-margin-top:24px}
.report h3{margin:30px 0 10px;font-size:17px;font-weight:640;color:var(--accent);scroll-margin-top:24px}
.report h4{margin:22px 0 8px;font-size:15px;font-weight:640}
.report p{margin:0 0 14px}
.report a{color:var(--accent);text-decoration:none;border-bottom:1px solid color-mix(in srgb,var(--accent) 40%,transparent);overflow-wrap:anywhere}
.report a:hover{border-bottom-color:var(--accent)}
.report a.xref{border-bottom-style:dashed;color:var(--muted)}
.report ul,.report ol{margin:0 0 16px;padding-left:22px}
.report li{margin:5px 0}
.report code{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:.88em;
  background:var(--head);padding:1.5px 5px;border-radius:5px;overflow-wrap:break-word;word-break:normal}
.report pre{background:var(--code-bg);color:var(--code-ink);padding:14px 16px;border-radius:10px;
  overflow:auto;margin:0 0 18px;font-size:13px;line-height:1.6}
.report pre code{background:none;padding:0;color:inherit;font-size:inherit;white-space:pre}
.report pre[data-lang]::before{content:attr(data-lang);display:block;margin:-14px -16px 10px;
  padding:5px 16px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;
  color:#8ba1b6;background:rgba(255,255,255,.05)}
.report blockquote{margin:0 0 16px;padding:10px 16px;border-left:3px solid var(--accent);
  background:var(--accent-soft);border-radius:0 8px 8px 0}
.report blockquote p{margin:0}
.report hr{border:0;border-top:1px solid var(--line);margin:30px 0}
.table-wrap{overflow-x:auto;margin:0 0 20px;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
.report table{border-collapse:collapse;width:100%;font-size:13.5px;line-height:1.55}
.report th,.report td{padding:8px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line);
  overflow-wrap:break-word}.report th{background:var(--head);font-weight:620;white-space:normal}
/* 标识符 (clipped_px、target_pearson) 在表头允许断开, 避免 nowrap 把整张表
   撑宽到必须横向滚动; break-word 只在单个词本身放不下时才断, 不会把
   "final" 拆成 "fina" / "l"。 */
.report th code{overflow-wrap:break-word;word-break:break-word}
.report tbody tr:nth-child(even){background:var(--zebra)}
.report tbody tr:last-child td{border-bottom:0}
.report td.right,.report th.right{text-align:right;font-variant-numeric:tabular-nums}
.report td.center,.report th.center{text-align:center}
/* 窄屏用的堆叠版默认不显示；桌面端只有对照表。 */
.table-stack{display:none}
.report figure{margin:0 0 22px}
.report figure img{display:block;max-width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
.report figcaption{margin-top:7px;font-size:12.5px;color:var(--muted)}
.img-note{display:inline-block;margin-left:8px;padding:0 6px;border-radius:4px;
  background:var(--warn-bg);color:var(--warn);font-size:11.5px}
.report figure.missing .missing-box{padding:16px;border:1px dashed var(--line);border-radius:10px;
  background:var(--warn-bg);color:var(--warn);font-size:13px}
.provenance{margin:0 0 26px;padding:14px 18px;background:var(--panel);border:1px solid var(--line);
  border-radius:10px;font-size:13px}
.prov-title{margin:0 0 8px;font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.prov-row{display:grid;grid-template-columns:110px minmax(0,1fr);gap:12px;padding:5px 0;
  border-bottom:1px solid var(--line)}
.prov-row:last-child{border-bottom:0}
.prov-key{color:var(--muted);white-space:nowrap}
.prov-val{word-break:break-word}
.report-foot{margin-top:56px;padding-top:16px;border-top:1px solid var(--line);
  font-size:12px;color:var(--muted)}
@media (max-width:900px){
  .page{padding:24px 16px 56px}
  .layout{grid-template-columns:minmax(0,1fr);gap:24px}
  .toc{position:static;max-height:none;order:-1;border-left:0;padding-left:0;
    border-bottom:1px solid var(--line);padding-bottom:14px}
  .report-head h1{font-size:24px}
  .prov-row{grid-template-columns:1fr}
  /* 窄屏上表格不再横向滚动：换成「标签: 值」的堆叠版，每一行摊成若干
     标签-值对，首列作为该组标题，全部列都在屏幕内可读。 */
  .table-wrap{overflow-x:visible}
  .table-wide{display:none}
  .table-stack{display:block}
  .stack-row{padding:10px 12px;border-bottom:1px solid var(--line)}
  .stack-row:last-child{border-bottom:0}
  .stack-lead{font-weight:620;margin-bottom:4px}
  /* 数值 (0.565 [0.556, 0.566]) 在空格处折行, 不断在数字中间: 表格里的
     数字是证据, 折断等于改数。 */
  .stack-val{white-space:normal}
  .stack-val code{overflow-wrap:break-word;word-break:normal}
  .stack-item{display:block;padding:2px 0;font-size:13px}
  /* 键一行、值一行: 值占满整行宽度, 数值 (0.565) 不会被从中间折断,
     长文本 (实测 cv_gain 全部为负: ...) 也不会被挤成细长条。 */
  .stack-key{display:block;color:var(--muted);font-size:12px}
  .stack-val{display:block;padding-left:12px;overflow-wrap:break-word;word-break:normal}
  .stack-key code,.stack-val code{font-size:.9em}
}
@media print{
  body{background:#fff}
  .toc{display:none}
  .layout{grid-template-columns:1fr}
  .report a{color:inherit;border:0}
  /* 打印用对照表，堆叠版只在窄屏出现。 */
  .table-wide{display:table}
  .table-stack{display:none}
}
"""


def render_report_html(
    report: ConvertedReport,
    *,
    source_label: str = "",
    generated_at: str = "",
) -> str:
    """Wrap a converted report in the standalone page template."""
    title = html.escape(report.title, quote=False)
    toc = report.toc_html()
    toc_block = toc if toc else ""
    meta_bits = []
    if source_label:
        meta_bits.append(f'<span>源文件 <code>{html.escape(source_label)}</code></span>')
    if generated_at:
        meta_bits.append(f"<span>页面生成 {html.escape(generated_at)}</span>")
    meta = " · ".join(meta_bits)
    notes = ""
    if report.image_notes:
        listed = "；".join(html.escape(note, quote=False) for note in report.image_notes)
        notes = f'<p class="meta" style="margin-top:8px">未内联：{listed}</p>'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="page">
<header class="report-head">
<p class="eyebrow">AO-Shaping · 实验报告</p>
<h1>{title}</h1>
<p class="meta">{meta}</p>
{notes}
</header>
<div class="layout">
{toc_block}
<main class="report">
{report.body_html}
</main>
</div>
<footer class="report-foot">由 <code>scripts/report/render_report_artifact.py</code> 渲染；原始证据以报告源文件与 <code>data/</code> 采集目录为准，本页面仅为其可读呈现。</footer>
</div>
</body>
</html>
"""
