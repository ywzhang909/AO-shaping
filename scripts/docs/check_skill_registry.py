"""校验技能目录与入口登记表一致。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / 'libs' / 'skills'
LINK = re.compile(r'\]\(([^)#]+)/SKILL\.md(?:#[^)]*)?\)')


def frontmatter(text: str) -> dict[str, str]:
    if not text.startswith('---\n'):
        return {}
    parts = text.split('---', 2)
    if len(parts) < 3:
        return {}
    result = {}
    for line in parts[1].splitlines():
        match = re.match(r'^([A-Za-z0-9_-]+):[ \t]*(.*)$', line)
        if match:
            result[match.group(1)] = match.group(2).strip().strip('"\'')
    return result


def check_registry(readme: str, skills: dict[str, str]) -> list[str]:
    errors = []
    for directory, text in sorted(skills.items()):
        meta = frontmatter(text)
        if not meta.get('name'):
            errors.append(f'libs/skills/{directory}/SKILL.md 缺少name')
        elif meta['name'] != directory:
            errors.append(f'libs/skills/{directory}/SKILL.md name与目录不一致')
        if not meta.get('description'):
            errors.append(f'libs/skills/{directory}/SKILL.md 缺少description')
        if f'({directory}/SKILL.md)' not in readme:
            errors.append(f'libs/skills/README.md 未登记 {directory}')
    for target in LINK.findall(readme):
        if target not in skills:
            errors.append(f'libs/skills/README.md 引用了不存在的技能 {target}')
    return errors


def main() -> int:
    readme_path = SKILLS / 'README.md'
    if not readme_path.is_file():
        print('缺少 libs/skills/README.md')
        return 1
    readme = readme_path.read_text('utf-8')
    skills = {
        path.parent.name: path.read_text('utf-8', errors='replace')
        for path in sorted(SKILLS.glob('*/SKILL.md'))
    }
    if not skills:
        print('未找到 SKILL.md')
        return 1
    errors = check_registry(readme, skills)
    for message in errors:
        print(f'拒绝 {message}')
    if errors:
        print(f'技能登记检查失败：{len(errors)} 项。')
        return 1
    print(f'技能登记检查通过：{len(skills)} 项。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
