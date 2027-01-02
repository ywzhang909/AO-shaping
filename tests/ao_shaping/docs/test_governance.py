"""文档治理规则的纯函数验证，不读写仓库正式文档。"""

from __future__ import annotations

import pytest

from scripts.docs import check_governance as governance

FIELD_VALUES = {
    "类型": "实验报告",
    "领域": "beam-shaping",
    "证据类型": "实测",
    "复现状态": "已验证",
    "实验结论": "达标",
    "实验日期": "2026-12-22",
    "代码版本": "HEAD",
    "原始数据": "data/debug/demo",
    "冻结判据": "判据",
    "文档状态": "正式",
}
FIELDS = "\n".join(f"{key}: {value}" for key, value in FIELD_VALUES.items())
SECTIONS = "\n".join(f"## {section}\n\n证据与复现说明。" for section in governance.SECTIONS)


def test_flat_report_is_rejected() -> None:
    key = "report/shape_trials/flat_20261222.md"
    errors = governance.check_document(key, f"---\n{FIELDS}\n---\n# 报告\n{SECTIONS}")
    assert any("一份一目录" in error for error in errors)


def test_report_directory_requires_filled_fields_and_sections() -> None:
    key = "report/shape_trials/case_20261222/README.md"
    assert any("元信息" in error for error in governance.check_document(key, "# 报告\n"))
    errors = governance.check_document(key, f"---\n{FIELDS}\n---\n# 报告\n{SECTIONS}")
    assert not errors


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("report/beam-shaping/logs/plans/issue000_test.md", None),
        ("report/shape_trials/logs/plans/test.md", "四域"),
        ("report/beam-shaping/subject/logs/daily/test.md", "四域"),
        ("report/beam-shaping/logs/other/test.md", "plans"),
    ],
)
def test_logs_only_allow_direct_children_of_four_domains(key: str, expected: str | None) -> None:
    errors = governance.check_document(key, "# 过程记录\n")
    assert bool(errors) == bool(expected)
    if expected:
        assert any(expected in error for error in errors)


@pytest.mark.parametrize("filename", ["result_final_v2.md", "result_backup.md", "result_copy.md"])
def test_temporary_copy_names_are_rejected(filename: str) -> None:
    assert any("临时副本" in error for error in governance.check_document("docs/dev/" + filename, "# 规范\n"))


def test_links_ignore_urls_coordinates_and_code_fences() -> None:
    text = (
        "# 规范\n\n[外部](https://example.com)\n[坐标](2,0)\n\n"
        "```md\n[代码块](../removed.md)\n```\n\n[有效](./a.md)\n"
    )
    assert governance.links("docs/dev/manual.md", text) == {"docs/dev/a.md"}


def test_registered_reads_reports_from_dict_literal() -> None:
    source = (
        "REPORTS: dict[str, ReportProvenance] = {\n"
        '    "report/a/x_20260101/README.md": ReportProvenance(script=HANDWRITTEN),\n'
        '    "report/b/y_20260101/README.md": ReportProvenance(script="scripts/gen.py"),\n'
        "}\n"
    )
    assert governance.registered(source) == {
        "report/a/x_20260101/README.md",
        "report/b/y_20260101/README.md",
    }


def test_oneoff_plans_cannot_enter_knowledge_base() -> None:
    errors = governance.check_document("docs/dev/plans/measurement_contract.md", "# 规范\n\n证据与验证方式。\n")
    assert any("一次性计划" in error for error in errors)


def test_valid_knowledge_document_passes() -> None:
    text = (
        "---\n类型: 规范\n领域: 软件\n状态: 有效\n适用范围: 全局\n"
        "最后验证日期: 2026-12-22\n验证依据: 测试\n替代文档: 无\n---\n# 规范\n\n证据与验证方式。\n"
    )
    assert not governance.check_document("docs/dev/manual.md", text)


def test_paper_and_process_log_are_exempt_from_report_layout() -> None:
    assert not governance.check_document("report/papers/draft.md", "# 草稿\n")
    assert not governance.check_document("report/software-infra/logs/daily/20261222.md", "# 日志\n")


def test_report_header_enum_values_are_checked() -> None:
    key = "report/shape_trials/case_20261222/README.md"
    text = f"---\n{FIELDS}\n---\n# 报告\n{SECTIONS}"
    assert not governance.check_document(key, text)
    errors = governance.check_document(key, text.replace("复现状态: 已验证", "复现状态: 已通过"))
    assert any("复现状态取值无效" in error for error in errors)


def test_new_plan_must_bind_issue_and_use_issue_filename() -> None:
    good = governance.check_plan_binding(
        "report/beam-shaping/logs/plans/issue000_demo_20261222.md",
        "# 示例\n\n> **GitHub issue**: #0（待建）\n",
    )
    assert not good
    bad = governance.check_plan_binding("report/beam-shaping/logs/plans/demo_20261222.md", "# 示例\n")
    assert any("命名" in error for error in bad)
    assert any("GitHub issue" in error for error in bad)


def test_manifest_sources_reads_src_values() -> None:
    source = '{"plans":[{"src":"report/a/logs/plans/x_20260101.md"},{"file":"y.md"}]}'
    assert governance.manifest_sources(source) == {"report/a/logs/plans/x_20260101.md"}


def test_skill_registry_rejects_missing_or_undeclared_entries() -> None:
    from scripts.docs import check_skill_registry as skills

    text = "---\nname: demo\ndescription: 示例\n---\n# Demo\n"
    assert not skills.check_registry("[demo](demo/SKILL.md)", {"demo": text})
    assert any("未登记" in error for error in skills.check_registry("# 空\n", {"demo": text}))
    assert any("缺少description" in error for error in skills.check_registry("[demo](demo/SKILL.md)", {"demo": "---\nname: demo\n---\n"}))
    assert any("不存在的技能" in error for error in skills.check_registry("[gone](gone/SKILL.md)", {"demo": text}))


def test_index_count_reads_only_the_headline_declaration() -> None:
    from scripts.docs import check_index_count as gate

    # 历史盘点段落里的旧数字（146/184/246）不得被当成声明值。
    claimed, line = gate.claimed_count(
        "# 索引\n\n> 共 180 个 Markdown 文档（git ls-files 口径）。\n\n"
        "历史盘点口径：2026-10-29 = 157；2026-12-25 复核记 184。\n"
    )
    assert claimed == 180
    assert "git ls-files" in line
    assert gate.claimed_count("# 索引\n\n没有计数句。\n") == (None, "")


def test_index_declared_count_matches_tracked_docs() -> None:
    """INDEX 首屏计数必须等于 git 跟踪实测，且声明句点明权威口径。

    权威口径是 git ls-files（入库集合），不是磁盘 rglob：.gitignore 忽略的
    TestReport 设备验收报告会被 rglob 多算。详见 check_index_count.py 的模块文档。
    """
    from scripts.docs import check_index_count as gate

    claimed, line = gate.claimed_count((gate.ROOT / gate.INDEX).read_text(encoding="utf-8-sig"))
    assert claimed is not None, "docs/INDEX.md 首屏未声明「共 N 个 Markdown 文档」"
    assert claimed == gate.tracked_docs_markdown(), (
        f"docs/INDEX.md 声明 {claimed} 个，git 跟踪实测 {gate.tracked_docs_markdown()} 个"
    )
    assert gate.CALIPER in line, "声明句未点明 git ls-files 口径"


def test_index_count_gate_ignores_gitignored_device_reports() -> None:
    """口径必须是入库集合：磁盘 rglob 会多算 .gitignore 忽略的设备验收报告。"""
    import subprocess

    from scripts.docs import check_index_count as gate

    tracked = gate.tracked_docs_markdown()
    on_disk = len(list((gate.ROOT / "docs").rglob("*.md")))
    ignored = subprocess.check_output(
        ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "docs"], cwd=gate.ROOT
    ).decode().splitlines()
    ignored_md = [p for p in ignored if p.endswith(".md")]
    assert on_disk - tracked == len(ignored_md), (
        f"磁盘多出 {on_disk - tracked} 份，但 gitignore 的 .md 有 {len(ignored_md)} 份"
    )
