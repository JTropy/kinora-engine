"""python -m engine qa <编号>：按风格模板的 checks 列表跑质检，写出 out/<编号>/质检.md 和 质检.json。

先出片（要用到成片、镜头.json 和联系表），再跑质检。"""
import json
from dataclasses import asdict
from importlib import import_module

from engine.production import Production
from engine.qa import FAIL, REVIEW, SKIP


def at(where):
    """用到这一项才加载它的模块：各做法要的检查不同，公开版引擎里也只带一部分。"""
    module, name = where.split(':')
    return lambda prod: getattr(import_module(f'engine.qa.checks.{module}'), name)(prod)


CHECKS = {
    "独立画稿": at('frames:run_drawings'),
    '角色动作帧': at('frames:run_actions'),
    "参考节拍": at('reference:run'),
    '配音来源': at('voice_source:run'),
    '整体变速': at('tempo:run'),
    '语速范围': at('speech:run_pace'),
    '句内停顿': at('speech:run_pauses'),
    '句间空当': at('speech:run_gaps'),
    '开头多音': at('onset:run'),
    '字幕断词': at('subtitle_breaks:run'),
    '重复帧': at('frames:run_held'),
    '重复构图': at('frames:run_composition'),
    '道具透明': at('props:run'),
    '风格漂移': at('review:style_drift'),
    '关键词对画': at('review:keywords'),
    '对话信息流': at('review:dialogue'),
    '脚底打滑': at('footing:run'),
    '声音体检': at('sound:run'),
    '字幕停留': at('reading:run'),
    '站位镜头': at('blocking:run'),
    '擅编期数': at('episode:run'),
}


OPTIONAL = {'小样体检': at('preview:run'), '小样复现': at('replay:run')}  # 手动指定，默认成片质检不比较小样
ALWAYS = ['擅编期数']  # 不分做法，每部片都查
OPTIONAL['重点遮挡'] = at('occlusion:run')
OPTIONAL['第一视角过门'] = at('eyelevel:run')
MARKS = '重点遮挡.json'  # 片子里有这份标记就自动加查重点遮挡
SPOKEN = ['配音来源', '整体变速', '语速范围', '句内停顿', '句间空当', '开头多音']


def check(prod, names=None):
    if not names:
        names = list(prod.style.get('checks', CHECKS))
        if prod.meta.get('voice'):  # 风格本来没有旁白、这部片有的，补上配音的检查
            names += [n for n in SPOKEN if n not in names]
        names += [n for n in ALWAYS if n not in names]
        if hasattr(prod, 'file') and prod.file(MARKS).is_file() and '重点遮挡' not in names:
            names.append('重点遮挡')
    checks = {**CHECKS, **OPTIONAL}
    return [checks[n](prod) for n in names]


def report(prod, results):
    order = {FAIL: 0, REVIEW: 1, SKIP: 2}
    rows = sorted(results, key=lambda r: order.get(r.status, 3))
    md = [f'# {prod.id}《{prod.title}》质检', '']
    for r in rows:
        md.append(f'## [{r.status}] {r.name}')
        md.append('')
        md.append(r.summary)
        md += [f'- {f}' for f in r.findings]
        if r.limits:
            md += ['', f'局限：{r.limits}']
        if r.files:
            md += ['', '材料：' + '、'.join(r.files)]
        md.append('')
    (prod.out / '质检.md').write_text('\n'.join(md))
    (prod.out / '质检.json').write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1) + '\n')
    return rows


def main(pid, names=None):
    prod = Production(pid)
    unknown = [n for n in names or () if n not in CHECKS and n not in OPTIONAL]
    if unknown:
        raise ValueError(f"没有这项检查：{'、'.join(unknown)}")
    results = check(prod, names)
    rows = results if names else report(prod, results)
    for r in rows:
        print(r.line())
        for f in r.findings[:8]:
            print('    ' + f)
        if len(r.findings) > 8:
            print(f'    …共 {len(r.findings)} 条，见 out/{pid}/质检.md')
    if not names:
        print(f'报告：out/{pid}/质检.md')
    return 1 if any(r.status == FAIL for r in rows) else 0
