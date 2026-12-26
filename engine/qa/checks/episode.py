"""擅编期数：画面和字幕里不能自己编“第几期”“上集”“下期见”这类发布顺序。

发几条、先发哪条由用户决定。用户亲口定了期数的，把原话写进 production.json 的 episode，这项就放行。
"""
import ast
import re

from engine.qa import FAIL, PASS, Result

NAME = '擅编期数'
# 去掉空格再比：画面大字常写成“第 二 期”
WORDS = re.compile(r'第[一二三四五六七八九十百两\d]+(?:期|集|话|弹|季(?!度))|[上下](?:一)?(?:期|集)(?:见|再见|预告|回顾|[）)]|$)|未完待续|(?<![A-Za-z])EP\.?\d+', re.I)


def guess(text):
    m = WORDS.search(re.sub(r'\s', '', text))
    return m.group(0) if m else None


def drawn(source):
    """代码里会画出来的文字：所有字符串，说明文字（docstring）除外。返回 (行号, 文字)。"""
    tree = ast.parse(source)
    notes = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in notes]


def findings(title, lines, source=''):
    rows = [('片名', title)] + [(f"第 {x['id']} 句", x['text']) for x in lines] + [(f'shots.py 第 {n} 行', s) for n, s in drawn(source)]
    return [f'{where}写了“{w}”' for where, s in rows if (w := guess(s))]


def run(prod):
    limits = '只查片名、剧本和 shots.py 里的字；图片素材里自带的字查不到。'
    if prod.meta.get('episode'):
        return Result(NAME, PASS, f"期数是用户定的：{prod.meta['episode']}", limits=limits)
    f = prod.dir / 'shots.py'
    found = findings(prod.title, prod.script(), f.read_text() if f.is_file() else '')
    if found:
        return Result(NAME, FAIL, '编了发布顺序，用户没定过期数', found, limits=limits)
    return Result(NAME, PASS, '没有自己编的期数、集数', limits=limits)
