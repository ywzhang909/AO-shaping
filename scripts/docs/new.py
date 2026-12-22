"""按文档类型创建唯一落点、模板和报告目录。

使用时从仓库根运行：

    uv run python scripts/docs/new.py report --topic shape_trials --title "衍射效率复核" --slug efficiency_recheck

工具只创建文件，不改索引、溯源登记表或已有论文；这些共享文件由调用方按日志提示同步，
避免覆盖其他会话的改动。
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().parent / "templates"
LOG_DOMAINS = (
    "beam-shaping",
    "adaptive-optics",
    "device-calibration",
    "software-infra",
)
SAFE_TOKEN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _normalise_date(value: str) -> str:
    try:
        parsed = datetime.strptime(value, "%Y%m%d").date()
    except ValueError:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            raise argparse.ArgumentTypeError("日期须为 YYYYMMDD 或 YYYY-MM-DD") from exc
    return parsed.strftime("%Y%m%d")


def _slug(value: str) -> str:
    token = value.strip().lower().replace(" ", "_")
    if not SAFE_TOKEN.fullmatch(token):
        raise argparse.ArgumentTypeError("slug 只能含小写字母、数字、下划线和连字符，且以字母或数字开头")
    return token


def _derive_slug(title: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_")
    return token if token else ""


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="创建符合 AO-shaping 文档治理规则的新文档")
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("manual", "report", "plan", "daily", "archive", "paper"):
        child = sub.add_parser(kind)
        child.add_argument("--title", required=True, help="文档标题")
        child.add_argument("--slug", type=_slug, help="文件名用的英文短名；标题无 ASCII 字符时必填")
        child.add_argument("--date", type=_normalise_date, default=date.today().strftime("%Y%m%d"))
        if kind != "paper":
            child.add_argument("--topic", required=True, help="文档所属领域或主题")
        if kind == "plan":
            child.add_argument("--issue", default="#0（待建）", help="GitHub 议题号，如 #270")
    args = parser.parse_args(argv)
    if args.kind == "paper":
        args.topic = "论文"
    slug = args.slug or _derive_slug(args.title)
    if not slug:
        parser.error("标题没有可用于文件名的 ASCII 字符，请显式传 --slug")
    args.slug = slug
    if args.kind != "paper" and not SAFE_TOKEN.fullmatch(args.topic.replace("_", "-")):
        parser.error("topic 只能含小写字母、数字、下划线和连字符")
    if args.kind in {"plan", "daily", "archive"} and args.topic not in LOG_DOMAINS:
        parser.error(f"{args.kind} 的 topic 必须是以下四域之一：{', '.join(LOG_DOMAINS)}")
    return args


def _target(args: argparse.Namespace) -> tuple[Path, str]:
    day = args.date
    if args.kind == "plan":
        match = re.fullmatch(r"#(\d+)(?:（待建）)?", args.issue)
        if not match:
            raise SystemExit("议题号须为#加数字")
        prefix = f"issue{int(match[1]):03d}_"
        if not args.slug.startswith(prefix):
            args.slug = prefix + args.slug
    mapping: dict[str, tuple[Path, str]] = {
        "manual": (ROOT / "docs" / args.topic / f"{args.slug}.md", "manual"),
        "report": (
            ROOT / "report" / args.topic / f"{args.slug}_{day}" / "README.md",
            "report",
        ),
        "plan": (
            ROOT / "report" / args.topic / "logs" / "plans" / f"{args.slug}_{day}.md",
            "plan",
        ),
        "daily": (
            ROOT / "report" / args.topic / "logs" / "daily" / f"{day}_{args.slug}.md",
            "daily",
        ),
        "archive": (
            ROOT / "report" / args.topic / "logs" / "archive" / f"{args.slug}_{day}.md",
            "archive",
        ),
        "paper": (ROOT / "report" / "papers" / f"{args.slug}_{day}.md", "paper"),
    }
    path, template = mapping[args.kind]
    return path, template


def _render(template_name: str, args: argparse.Namespace) -> str:
    text = (TEMPLATES / f"{template_name}.md.tpl").read_text(encoding="utf-8")
    replacements = {
        "__TITLE__": args.title,
        "__TOPIC__": getattr(args, "topic", "论文"),
        "__DATE__": datetime.strptime(args.date, "%Y%m%d").date().isoformat(),
    }
    if template_name == "plan":
        replacements["#<n>（<议题标题>）"] = f"{args.issue}（待补议题标题）"
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    path, template_name = _target(args)
    if path.exists():
        logger.error("文件已存在，未覆盖：{}", path.relative_to(ROOT).as_posix())
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "report":
        for child in ("figures", "images", "artifacts"):
            (path.parent / child).mkdir(exist_ok=True)
    path.write_text(_render(template_name, args), encoding="utf-8", newline="\n")
    logger.info("已创建：{}", path.relative_to(ROOT).as_posix())
    if args.kind in {"paper", "report"}:
        logger.info("下一步：在 scripts/_common/provenance.py::REPORTS 登记，再运行 python scripts/sync_report_provenance.py")
    if args.kind in {"manual", "paper", "report"}:
        logger.info("下一步：按 docs/INDEX.md 或 report/README.md 的导航结构补索引")
    if args.kind == "plan":
        logger.info("下一步：核对 docs/dev/plans/issue_manifest.json 中的议题绑定")
    return 0


if __name__ == "__main__":
    sys.exit(main())
