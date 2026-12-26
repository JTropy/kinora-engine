"""图集与贴纸代号。

图集放在 assets/sheets/<图集名>.png，旁边的同名 .json 写明宫格、切法、出图来源，
以及每一格属于哪个资产、有没有分层姿势。镜头脚本里用“字母+格号”的短代号
（如 N9、O3）取贴纸，字母对应哪张图集由每部片的 production.json 的 sheets 字段决定。
"""
import json
from functools import lru_cache

import cv2 as cv

from engine import ROOT

from . import cutout
from .puppet import Pose

SHEETS = ROOT / 'assets' / 'sheets'


@lru_cache(None)
def info(name):
    return json.loads((SHEETS / f'{name}.json').read_text())


@lru_cache(None)
def image(name):
    im = cv.imread(str(SHEETS / info(name)['file']))
    if im is None:
        raise FileNotFoundError(f'图集 {name} 的图片读不出来')
    return im


class Art:
    """art('N9') 返回切好的预乘 BGRA 贴纸。用过哪些格会记在 used 里，方便登记资产用在了哪些片。"""

    def __init__(self, letters):
        self.letters = dict(letters)
        self.used = set()
        self.trace = []            # 出片时挂上若干个 set，记下这一帧画了哪些贴纸（质检用，不影响画面）
        self._cache = {}

    def touch(self, code):
        self.used.add(code)
        for s in self.trace:
            s.add(code)

    def where(self, code):
        if code[0] not in self.letters:
            raise KeyError(f'代号 {code} 的字母没有对应的图集，检查 production.json 的 sheets')
        return self.letters[code[0]], int(code[1:])

    def __call__(self, code):
        if code not in self._cache:
            name, n = self.where(code)
            meta = info(name)
            recipe = dict(meta['cutout'])
            method = recipe.pop('method')
            recipe.update(meta.get('cells', {}).get(str(n), {}).get('cutout', {}))
            rows, cols = meta.get('grid', [4, 4])
            self._cache[code] = cutout.RECIPES[method](cutout.cell(image(name), n, cols, rows), **recipe)
        self.touch(code)
        return self._cache[code]

    def poses(self):
        out = {}
        for letter, name in self.letters.items():
            for n, c in info(name).get('cells', {}).items():
                if c.get('pose'):
                    out[letter + n] = Pose(c['pose'])
        return out

    def assets(self):
        """用过的格对应到资产编号。"""
        found = {}
        for code in sorted(self.used):
            name, n = self.where(code)
            asset = info(name).get('cells', {}).get(str(n), {}).get('asset')
            if asset:
                found.setdefault(asset, []).append(f'{name}:{n}')
        return found
