"""Report markdown becomes one page without inventing or losing evidence.

The reports under ``report/`` are the only cross-session record of a hardware
session, and ``scripts/dev/render_report_artifact.py`` republishes them as pages.
A renderer bug is therefore a fidelity bug: it must keep the source's numbers,
tables and captions intact, and it must not turn report text into live HTML.
The contracts below pin the conversion, using the markdown features the reports
actually use, with no file access and no device.
"""

from __future__ import annotations

from ao_shaping.utils.io.report_html import (
    InlineImage,
    convert_markdown,
    render_report_html,
)

REPORT = """# 方向自适应 ABBA 复核

<!-- provenance:start -->
> **生成脚本**: 人工撰写
> **运行环境**: 硬件采集 + 离线判读
<!-- provenance:end -->

## 摘要

本轮把逐 Zernike 均匀 ABBA 换成**去相关方向**，可测方向从 1/7 提到 4/4。

### 细节

1. 第一步
   - 子项 A
   - 子项 B

| 方向 | 余弦 | 结论 |
|---|--:|:--:|
| E1 | 0.8306 | 可用 |
| E2 | 0.0137 | 弃用 |

```powershell
python scripts/dev/render_report_artifact.py --help
```

![方向对比](figures/e1.png)
![缺失图](figures/missing.png)
"""


def _resolve(target: str) -> InlineImage | None:
    if target.endswith("missing.png"):
        return None
    return InlineImage(f"data:image/png;base64,{target}")


def test_first_heading_is_the_title_and_headings_keep_anchors() -> None:
    page = convert_markdown(REPORT, image_resolver=_resolve)

    assert page.title == "方向自适应 ABBA 复核"
    assert "<h1" not in page.body_html
    assert '<h2 id="sec-1">摘要</h2>' in page.body_html
    assert (3, "细节", "sec-2") in page.headings

    toc = page.toc_html()
    assert 'href="#sec-1"' in toc and 'href="#sec-2"' in toc
    # The sub-section nests under its parent section rather than beside it.
    assert toc.index('href="#sec-1"') < toc.index("toc-sub") < toc.index('href="#sec-2"')


def test_toc_renders_heading_markup_without_markers_or_nested_links() -> None:
    md = (
        "# 报告标题\n\n## 1 摘要\n\n## 2 `pilot_report.json` 与 [依据](report/x.md)\n\n### 2.1 细节\n"
    )
    page = convert_markdown(md)
    toc = page.toc_html()

    # 目录条目走与正文相同的行内转换：反引号变成 <code>，链接只留文字，
    # 因为每条目录本身已经是一个 <a>（嵌套锚点是非法 HTML）。
    assert "`" not in toc
    assert "<code>pilot_report.json</code>" in toc
    assert "依据" in toc and "<a href=\"report/x.md\"" not in toc
    assert toc.count("<a ") == 3


def test_table_alignment_and_cells_survive() -> None:
    page = convert_markdown(REPORT, image_resolver=_resolve)

    assert "<thead>" in page.body_html
    assert "<th>方向</th>" in page.body_html
    assert '<th class="right">余弦</th>' in page.body_html
    assert '<th class="center">结论</th>' in page.body_html
    assert '<td class="right">0.8306</td>' in page.body_html
    # A number is never reformatted or rounded by the renderer.
    assert "0.0137" in page.body_html


def test_table_headers_keep_identifiers_intact() -> None:
    md = "| 形状 | target_pearson | clipped_px |\n| --- | --- | --- |\n| 方框 | 0.565 | 0 |\n"
    page = convert_markdown(md, image_resolver=_resolve)

    # 表头是列名: 不得被插入断点元素 (会让读者以为是两个字段), 也不得被
    # 换成 <wbr> 之类的标记。折行交给 CSS 的 break-word。
    assert "<th>target_pearson</th>" in page.body_html
    assert "<th>clipped_px</th>" in page.body_html
    assert "<wbr>" not in page.body_html


def test_table_also_renders_a_stacked_view_for_narrow_screens() -> None:
    md = "| 形状 | cv | 阶段 |\n| --- | --- | --- |\n| 方框 | 1.240 | seed |\n"
    page = convert_markdown(md, image_resolver=_resolve)

    # 宽表在手机上会把第 5、6 列挤出屏幕且滚动条不显眼，因此同时输出一份
    # 「标签: 值」的堆叠版，由 CSS 在窄屏切换。
    assert '<div class="table-stack">' in page.body_html
    assert '<div class="stack-lead">方框</div>' in page.body_html
    assert '<span class="stack-key">cv</span>' in page.body_html
    assert '<span class="stack-val">1.240</span>' in page.body_html
    # 两份视图内容一致：堆叠版不丢数字。
    assert "1.240" in page.body_html
    assert '<table class="table-wide">' in page.body_html


def test_code_fence_is_escaped_and_language_tagged() -> None:
    page = convert_markdown("```powershell\nGet-Item *.md | Where-Object { $_.Name -like '*a*' }\n```\n", image_resolver=_resolve)

    assert '<pre data-lang="powershell">' in page.body_html
    assert "Get-Item *.md" in page.body_html
    assert "<em>" not in page.body_html  # no italic conversion inside code


def test_nested_list_nests() -> None:
    page = convert_markdown(REPORT, image_resolver=_resolve)

    body = page.body_html
    assert body.index("<ol>") < body.index("<ul>") < body.index("子项 A")


def test_images_are_resolved_and_unresolved_ones_are_labelled() -> None:
    page = convert_markdown(REPORT, image_resolver=_resolve)

    assert '<img src="data:image/png;base64,figures/e1.png"' in page.body_html
    assert "图片未内联" in page.body_html and "figures/missing.png" in page.body_html
    assert page.image_notes == ("figures/missing.png",)


def test_report_text_is_escaped_not_executed() -> None:
    page = convert_markdown("普通段落 <script>alert(1)</script> 继续\n", image_resolver=_resolve)

    assert "<script>" not in page.body_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.body_html


def test_provenance_block_becomes_a_card() -> None:
    page = convert_markdown(REPORT, image_resolver=_resolve)

    assert "provenance:start" not in page.body_html
    assert 'class="provenance"' in page.body_html
    assert '<span class="prov-key">生成脚本</span>' in page.body_html
    assert "人工撰写" in page.body_html


def test_repeated_provenance_keys_merge_into_one_row() -> None:
    md = (
        "<!-- provenance:start -->\n"
        "> **数据/关联脚本**: `scripts/slm/a.py`\n"
        "> **数据/关联脚本**: `scripts/slm/b.py`\n"
        "> **运行环境**: 实测\n"
        "<!-- provenance:end -->\n"
    )
    page = convert_markdown(md, image_resolver=_resolve)

    assert page.body_html.count('<span class="prov-key">数据/关联脚本</span>') == 1
    assert "scripts/slm/a.py" in page.body_html
    assert "scripts/slm/b.py" in page.body_html
    # 两条命令在同一段值里以分号续接，顺序保留。
    assert page.body_html.index("scripts/slm/a.py") < page.body_html.index("scripts/slm/b.py")
    assert '<span class="prov-key">运行环境</span>' in page.body_html


def test_page_shell_carries_title_source_and_content() -> None:
    report = convert_markdown(REPORT, image_resolver=_resolve)
    html = render_report_html(report, source_label="report/shape_trials/x/r.md", generated_at="2026-12-01 10:00")

    assert html.startswith("<!doctype html>")
    assert "<title>方向自适应 ABBA 复核</title>" in html
    assert "report/shape_trials/x/r.md" in html
    assert "figures/missing.png" in html  # the skipped image is disclosed on the page
