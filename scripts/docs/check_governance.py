"""校验暂存文档或CI提交范围。全库模式同时列出历史问题。"""

from __future__ import annotations

import argparse
import ast
import json
import posixpath
import re
import subprocess
import sys
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts._common.provenance import LOG_PREFIXES

REGISTRY = 'scripts/_common/provenance.py'
MANIFEST = 'docs/dev/plans/issue_manifest.json'
FIELDS = ('类型','领域','证据类型','复现状态','实验结论','实验日期','代码版本','原始数据','冻结判据','文档状态')
SECTIONS = ('摘要','实验目的','实验条件','实验方法','判定依据','实验结果','讨论','结论','复现')
ENUMS = {
    '证据类型': {'实测','仿真','离线分析','文献综述','混合'},
    '复现状态': {'已验证','部分可复现','待验证','历史数据缺失'},
    '实验结论': {'达标','未达标','证据不足','不适用'},
    '文档状态': {'正式','已替代','历史冻结'},
}
IMAGES = ('.png','.jpg','.jpeg','.gif','.webp','.svg')
COPY = re.compile(r'(?:^|[_ -])(?:final_v\d+|new|backup|copy|未命名|tmp)(?:[_ .-]|$)',re.I)
PLAN_NAME = re.compile(r'issue\d+_[^/\\]+_\d{8}\.md')


def git(*args: str) -> bytes:
    return subprocess.check_output(['git',*args], cwd=ROOT)


def paths(*args: str) -> set[str]:
    return set(git(*args).decode().split('\0')) - {''}


def registered(source: str) -> set[str]:
    for node in ast.parse(source).body:
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) and node.target.id=='REPORTS' and isinstance(node.value,ast.Dict):
            return {k.value for k in node.value.keys if isinstance(k,ast.Constant)}
    raise ValueError('未找到REPORTS登记表')


def links(key: str,text: str) -> set[str]:
    text=re.sub(r'```.*?```','',text,flags=re.S)
    result=set()
    for value in re.findall(r'!?\[[^\]\n]*\]\(([^)\n]+)\)',text):
        value=unquote(value.split('#')[0].strip().strip('<>').split(' "')[0])
        if not value or re.match(r'(?:[a-z]+:|//|\d+,\d+$)',value,re.I):
            continue
        result.add(posixpath.normpath(posixpath.join(posixpath.dirname(key),value)))
    return result


def formal(key: str) -> bool:
    return key.startswith('report/') and key.endswith('.md') and key not in {'report/README.md','report/AGENTS.md'} and not key.startswith(LOG_PREFIXES)


def plan_key(key: str) -> bool:
    parts=PurePosixPath(key).parts
    return len(parts)==5 and parts[0]=='report' and parts[2]=='logs' and parts[3]=='plans' and key.endswith('.md')


def check_plan_binding(key: str,text: str) -> list[str]:
    errors=[]
    if not PLAN_NAME.fullmatch(PurePosixPath(key).name):
        errors.append('计划文件命名须为issue<编号>_<语义>_<YYYYMMDD>.md')
    head=text.splitlines()[:15]
    if not any(re.search(r'#\d+',line) and re.search(r'GitHub|issue|议题',line,re.I) for line in head):
        errors.append('计划首屏须绑定GitHub issue')
    return errors


def manifest_sources(source: str) -> set[str]:
    data=json.loads(source)
    return {item['src'] for item in data.get('plans',[]) if isinstance(item,dict) and isinstance(item.get('src'),str)}


def check_document(key: str,text: str) -> list[str]:
    errors=[]
    parts=PurePosixPath(key).parts
    if COPY.search(parts[-1]) or re.search(r'[<>:"|?*]',parts[-1]):
        errors.append('临时副本或非法文件名')
    if not key.endswith('.md'):
        return errors
    fields=dict(re.findall(r'^([^:\n]+):[ \t]*(.+)$',text.split('---',2)[1],re.M)) if text.startswith('---\n') else {}
    title=next(iter(re.findall(r'^# (.+)$',text,re.M)),'')
    if key.startswith('docs/'):
        if re.search('预注册|复测清单|待审|待执行|过程日志|论文草稿|采集计划|排查记录',title+fields.get('类型','')) or key.startswith('docs/dev/plans/'):
            errors.append('一次性计划、草稿和过程记录不得进入知识库')
        if not all(fields.get(k) for k in ('类型','领域','状态','适用范围','最后验证日期','验证依据','替代文档')):
            errors.append('知识文档缺少元信息')
    elif 'logs' in parts:
        if not key.startswith(LOG_PREFIXES):
            errors.append('日志限四域直属logs目录')
        elif len(parts)!=5 or parts[3] not in {'plans','daily','archive'}:
            errors.append('日志须归入plans、daily或archive')
    elif formal(key) and not key.startswith('report/papers/'):
        if len(parts)!=4 or parts[-1]!='README.md' or not re.fullmatch(r'[a-zA-Z0-9_-]+_\d{8}',parts[2]):
            errors.append('正式报告须一份一目录，以README.md为入口')
        if not all(fields.get(k) and fields[k]!='待填写' for k in FIELDS):
            errors.append('报告缺少元信息或存在未填写字段')
        for name,allowed in ENUMS.items():
            if fields.get(name) and fields[name] not in allowed:
                errors.append(f'{name}取值无效：{fields[name]}')
        sections=('问题','证据','处理','验证') if fields.get('类型')=='软件排查' else SECTIONS
        for section in sections:
            if not re.search(rf'^##+\s*(?:\d+[.、 ]*\s*)?{section}',text,re.M):
                errors.append(f'报告缺少{section}章节')
    return errors


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--diff',action='store_true',help='仅检查Git暂存区')
    mode.add_argument('--all',action='store_true',help='全库核对登记和引用，历史问题单列')
    parser.add_argument('--base',default='HEAD',help='CI变更前的提交')
    args=parser.parse_args(argv)
    staged=not args.all
    base=args.base
    before=paths('ls-tree','-r','--name-only','-z',base)
    if staged:
        files=paths('ls-files','-z','--cached')
        files={p for p in files if (ROOT/p).exists()}
        head=paths('ls-tree','-r','--name-only','-z','HEAD')
        changed=paths('diff','--name-only','-z','--no-renames','--cached') | (files-head)
    else:
        files=paths('ls-tree','-r','--name-only','-z','HEAD')
        changed=paths('diff','--name-only','-z','--no-renames',base,'HEAD') | (files-before)
    if staged and not any(k.startswith(('docs/','report/')) or k==REGISTRY for k in changed):
        print('暂存区没有文档变更。')
        return 0

    if staged:
        added=paths('diff','--name-only','-z','--cached','--diff-filter=A','-M')
    else:
        added=paths('diff','--name-only','-z','--diff-filter=A','-M',base,'HEAD')
    added_plans={k for k in added if plan_key(k)}

    unstaged=paths('diff','--name-only','-z','--no-renames') if staged else set()

    def read(key: str) -> str:
        raw=git('show',f'HEAD:{key}') if not staged else (git('show',f':{key}') if key in unstaged else (ROOT/key).read_bytes())
        return raw.decode('utf-8-sig').replace('\r\n','\n')

    registry=registered(git('show',':'+REGISTRY).decode() if staged else read(REGISTRY))
    manifest=manifest_sources(read(MANIFEST)) if MANIFEST in files else set()
    docs={k for k in files if k.startswith(('docs/','report/')) and k.endswith('.md')}
    targets=files | {str(parent) for k in files for parent in PurePosixPath(k).parents}
    deleted=before-files
    errors=[]
    warnings=[]
    titles={}
    used=set()
    for key in sorted(docs):
        fresh=key not in before
        if formal(key) and key not in registry:
            if fresh or key in changed:
                errors.append(f'{key} 未登记')
            elif args.all:
                warnings.append(f'{key} 历史报告未登记待复核')
        text=read(key)
        title=next(iter(re.findall(r'^# (.+)$',text,re.M)),'')
        if title:
            titles.setdefault(title,[]).append(key)
        if fresh:
            errors.extend(f'{key} {e}' for e in check_document(key,text))
        elif key.startswith('docs/') and check_document(key,text):
            warnings.append(f'{key} 历史知识文档元信息待复核')
        refs=links(key,text)
        used.update(refs)
        previous=set()
        if key in changed and not fresh:
            old=git('show',f'{base}:{key}').decode('utf-8-sig',errors='replace').replace('\r\n','\n')
            previous=links(key,old)
            if old.startswith('---\n'):
                errors.extend(f'{key} {e}' for e in set(check_document(key,text))-set(check_document(key,old)))
        for ref in refs:
            new_link=key in changed and ref not in previous
            if ref not in targets:
                if fresh or new_link:
                    errors.append(f'{key} 失效链接 {ref}')
                elif args.all:
                    warnings.append(f'{key} 历史引用待复核 {ref}')
            if new_link and formal(key) and ref.startswith('report/') and ref.lower().endswith(IMAGES) and not ref.startswith(posixpath.dirname(key)+'/'):
                errors.append(f'{key} 跨报告图片 {ref}')
        if key in changed:
            if '待填写' in text or ('达标' in text and '证据' not in text):
                warnings.append(f'{key} 需复核证据和结论')
            verified=re.search(r'^最后验证日期: (\d{4}-\d\d-\d\d)$',text,re.M)
            if verified and (date.today()-date.fromisoformat(verified[1])).days>365:
                warnings.append(f'{key} 上次验证已超过一年')
    for key in sorted(added_plans & files):
        text=read(key)
        errors.extend(f'{key} {e}' for e in check_plan_binding(key,text))
        if '#0' in '\n'.join(text.splitlines()[:15]) and key not in manifest:
            errors.append(f'{key} 待建计划未在issue_manifest登记')
    for key in registry-files:
        errors.append(f'{key} 登记文件缺失')
    for key in files-before:
        if key.startswith(('docs/','report/')) and key.lower().endswith(IMAGES):
            if key not in used:
                errors.append(f'{key} 孤立图片')
            errors.extend(f'{key} {e}' for e in check_document(key,''))
    for title,keys in titles.items():
        if len(keys)>1 and changed.intersection(keys):
            warnings.append(f'同名标题需复核 {title} {keys}')
    for message in warnings:
        print('警告',message)
    for message in errors:
        print('拒绝',message)
    print(f'核对{len(docs)}篇文档，{len(errors)}项拒绝，{len(warnings)}项警告。')
    return int(bool(errors))


if __name__=='__main__':
    sys.exit(main())
