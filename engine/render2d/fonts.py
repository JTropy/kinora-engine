"""找字体。代码里写的是 Mac 自带字体的路径，这里决定实际用哪个文件。


苹果字体的授权不允许拷到别的机器上用，所以不拷，按 OPEN 逐个字重对应。没写对应关系的字体直接报错，
不悄悄换成别的字。

"""
import os
from pathlib import Path

from PIL import ImageFont

NOTO = '/usr/share/fonts/opentype/noto/'
ADF = '/usr/share/fonts/truetype/adf/BaskervaldADFStd'
# (字体文件名, 第几个字重) → (开源字体, 第几个)。Noto CJK 的 2 是简体、3 是繁体
OPEN = {
    ('Songti.ttc', 0): (NOTO + 'NotoSerifCJK-Black.ttc', 2),
    ('Songti.ttc', 1): (NOTO + 'NotoSerifCJK-Bold.ttc', 2),
    ('Songti.ttc', 3): (NOTO + 'NotoSerifCJK-Light.ttc', 2),
    ('Songti.ttc', 6): (NOTO + 'NotoSerifCJK-Regular.ttc', 2),
    ('STHeiti Medium.ttc', 0): (NOTO + 'NotoSansCJK-Medium.ttc', 2),  # 原字体这一个是繁体，但繁体字形的逗号句号居中，新片一律用简体
    ('STHeiti Medium.ttc', 1): (NOTO + 'NotoSansCJK-Medium.ttc', 2),
    ('Baskerville.ttc', 0): (ADF + '.otf', 0),
    ('Baskerville.ttc', 1): (ADF + '-Bold.otf', 0),
    ('Baskerville.ttc', 2): (ADF + '-Italic.otf', 0),
    ('Baskerville.ttc', 3): (ADF + '-BoldItalic.otf', 0),
}

# 同一批字重在 KINORA_FONTS 目录里的文件名，都能从网上单个下载，都是 OFL 授权。西文没有粗体，用常规体代替
LOCAL = {
    ('Songti.ttc', 0): 'NotoSerifSC-Black.otf',
    ('Songti.ttc', 1): 'NotoSerifSC-Bold.otf',
    ('Songti.ttc', 3): 'NotoSerifSC-Light.otf',
    ('Songti.ttc', 6): 'NotoSerifSC-Regular.otf',
    ('STHeiti Medium.ttc', 0): 'NotoSansSC-Medium.otf',
    ('STHeiti Medium.ttc', 1): 'NotoSansSC-Medium.otf',
    ('Baskerville.ttc', 0): 'Baskervville-Regular.ttf',
    ('Baskerville.ttc', 1): 'Baskervville-Regular.ttf',
    ('Baskerville.ttc', 2): 'Baskervville-Italic.ttf',
    ('Baskerville.ttc', 3): 'Baskervville-Italic.ttf',
}


_only_open = False


def use(which):
    """这部片用哪套字体：open 或 mac。出片前由 Production.context 设好，子进程跟着继承。"""
    global _only_open
    if which not in ('open', 'mac'):
        raise ValueError(f'fonts 只能写 open 或 mac，现在是 {which}')
    _only_open = which == 'open'


def resolve(path, index=0):
    """实际要用的 (字体文件, 第几个字重)。"""
    own = os.environ.get('KINORA_FONTS')
    if not own and not _only_open and Path(path).is_file():
        return str(path), index
    try:
        if own:
            return str(Path(own) / LOCAL[Path(path).name, index]), 0
        return OPEN[Path(path).name, index]
    except KeyError:
        raise FileNotFoundError(f'这台机器没有字体 {path}（第 {index} 个字重），engine/render2d/fonts.py 里也没写用什么代替') from None


def truetype(path, size, index=0):
    path, index = resolve(path, index)
    if not Path(path).is_file():
        raise FileNotFoundError(f'这台机器没有字体 {path}。新片用思源宋体等开源字体；在装了这些字体的机器上出，或用 KINORA_FONTS 指到字体目录')
    return ImageFont.truetype(path, size, index)
