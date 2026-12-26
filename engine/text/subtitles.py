"""字幕：每句分上下两屏（剧本里用 | 分开），换屏时刻就是换句点。

字幕断点由人按语义定（要求：不在词中间换屏），这里只负责排版和导出。"""
from engine.render2d.canvas import text

DEFAULT = {'face': 'hei', 'max_size': 47, 'width': 1120, 'color': '#fffdf7', 'stroke': 2,
           'stroke_color': '#162431', 'y': 646, 'strip': '，。'}


def plate(s, style=DEFAULT):
    """一屏字幕的图（非预乘 BGRA）：去掉句尾逗号句号，字号随字数收小。"""
    st = {**DEFAULT, **style}
    if st.get('stack'):
        return stacked(s.strip(st['strip']), st)
    size = min(st['max_size'], st['width'] // len(s))
    s = s.strip(st['strip'])
    if st.get('tracking'):
        return tracked(s, size, st)
    layer = text(s, size, st['color'], st['stroke'], st['face'], None, st['stroke_color'])
    for key in st.get('accent', []):
        if key and key in s:
            from engine.render2d.canvas import font
            ft = font(size, st['face'])
            start = s.index(key)
            left = 19 + round(ft.getlength(s[:start]))
            right = left + round(ft.getlength(key))
            gold = text(s, size, '#ffcb6b', st['stroke'], st['face'], None, st['stroke_color'])
            layer = layer.copy()
            layer[:, left:right] = gold[:, left:right]
            break
    return layer


def stacked(s, st):
    """竖屏用的多行字幕：字号固定，一行放不下时在全角空格处换行，还放不下就在标点后换行（行尾的逗号句号不显示），绝不在词中间断。"""
    import re
    import numpy as np
    from engine.render2d.canvas import font
    ft, gap = font(st['max_size'], st['face']), st.get('tracking', 0)
    wide = lambda q: sum(ft.getlength(c) + gap for c in q)  # noqa: E731
    rows = []
    for part in s.split('　'):
        if rows and wide(rows[-1] + '　' + part) <= st['width']:
            rows[-1] += '　' + part
        else:
            rows.append(part)
    rows = [r for q in rows for r in ([q] if wide(q) <= st['width'] else punctuated(re.findall(r'[^，。；：？！]+[，。；：？！]*[”’」』》]*', q), wide, st['width']))]
    for q in rows:
        if wide(q) > st['width']:
            raise ValueError(f'字幕“{q}”一行放不下，在剧本里加个全角空格断开')
    ims = [tracked(q, st['max_size'], st) for q in rows]
    step = round(st['max_size'] * st.get('leading', 1.4))
    h, w = ims[0].shape[0] + step * (len(ims) - 1), max(im.shape[1] for im in ims)
    out = np.zeros((h, w, 4), np.float32)
    for k, im in enumerate(ims):
        y, x = k * step, (w - im.shape[1]) // 2
        roi = out[y:y + im.shape[0], x:x + im.shape[1]]
        a = im[:, :, 3:] / 255
        alpha = a + roi[:, :, 3:] * (1 - a)
        roi[:, :, :3] = (im[:, :, :3] * a + roi[:, :, :3] * roi[:, :, 3:] * (1 - a)) / np.maximum(alpha, 1e-6)
        roi[:, :, 3:] = alpha
    out[:, :, 3] *= 255
    return np.uint8(np.clip(out + .5, 0, 255))


def punctuated(parts, wide, width):
    """按标点断开的几段拼成行，不拆词。"""
    trim = lambda q: ''.join(q).rstrip('，。')  # noqa: E731
    two = [(trim(parts[:k]), trim(parts[k:])) for k in range(1, len(parts))]
    two = [q for q in two if max(map(wide, q)) <= width]
    if two:  # 能排成两行时，取最匀的断法；一样匀就让上行短
        return list(min(two, key=lambda q: (round(max(map(wide, q))), wide(q[0]))))
    rows = []
    for part in parts:
        if rows and wide((rows[-1] + part).rstrip('，。')) <= width:
            rows[-1] += part
        else:
            rows.append(part)
    return [r.rstrip('，。') for r in rows]


def tracked(s, size, st):
    """加字距的字幕：重点词换成金色，字后面垫一层柔和的投影。返回非预乘 BGRA。"""
    import cv2 as cv
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    from engine.render2d.canvas import font
    ft = font(size, st['face'])
    key = next((k for k in st.get('accent', []) if k and k in s), '')
    start = s.index(key) if key else -1
    adv = [ft.getlength(c) + st['tracking'] for c in s]
    pad = 24
    im = Image.new('RGBA', (round(sum(adv)) + 2 * pad, round(size * 1.5) + 2 * pad))
    shade = im.copy()
    x = pad
    for j, (c, a) in enumerate(zip(s, adv)):
        col = st.get('accent_color', '#ffcb6b') if key and start <= j < start + len(key) else st['color']
        ImageDraw.Draw(im).text((x, pad), c, col, font=ft)
        ImageDraw.Draw(shade).text((x, pad + 2), c, '#000000', font=ft)
        x += a
    out = shade.filter(ImageFilter.GaussianBlur(st.get('shadow', 4)))
    out.alpha_composite(shade.filter(ImageFilter.GaussianBlur(1)))
    out.alpha_composite(im)
    return cv.cvtColor(np.array(out), cv.COLOR_RGBA2BGRA)


def _capsule_cached(s, size, face, lit, fg, dim, bg, radius, pad_x, pad_y, accent, accent_color):
    import cv2 as cv
    import numpy as np
    from PIL import Image, ImageDraw
    from engine.render2d.canvas import font
    ft = font(size, face)
    s = s or ' '
    x0, y0, x1, y1 = ft.getbbox(s)
    tw, th = max(1, x1 - x0), max(1, y1 - y0)
    w, h = round(tw + 2 * pad_x), round(max(th, size) + 2 * pad_y)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius, fill=bg)
    tx, ty = pad_x - x0, (h - th) / 2 - y0
    acc_start = s.index(accent) if accent and accent in s else -1
    acc_end = acc_start + len(accent) if acc_start >= 0 else -1
    cx = tx
    for j, ch in enumerate(s):
        if lit is None or j < lit:
            col = accent_color if acc_start <= j < acc_end else fg
        else:
            col = dim
        d.text((cx, ty), ch, col, font=ft)
        cx += ft.getlength(ch)
    return cv.cvtColor(np.array(im), cv.COLOR_RGBA2BGRA)


from functools import lru_cache
_capsule_cached = lru_cache(512)(_capsule_cached)


def capsule(s, style=DEFAULT, lit=None):
    """深灰圆角胶囊底 + 逐字由灰变白高亮的字幕（非预乘 BGRA）。lit 为已点亮字数，None 表示全亮。"""
    st = {**DEFAULT, **style}
    s = s.strip(st['strip'])
    if not s:
        import numpy as np
        return np.zeros((2, 2, 4), np.uint8)
    size = min(st['max_size'], max(20, st['width'] // len(s)))
    bg = st.get('capsule_bg', (34, 33, 29, 212))
    if isinstance(bg, list):
        bg = tuple(bg)
    fg = st.get('color', '#fffdf7')
    dim = st.get('dim_color', '#9f9b93')
    radius = round(st.get('capsule_radius', size * .36))
    pad_x = round(st.get('capsule_pad_x', size * .68))
    pad_y = round(st.get('capsule_pad_y', size * .26))
    key = next((k for k in st.get('accent', []) if k and k in s), '')
    acc_col = st.get('accent_color', '#ffcb6b')
    n = None if lit is None else max(0, min(len(s), int(lit)))
    return _capsule_cached(s, size, st['face'], n, fg, dim, bg, radius, pad_x, pad_y, key, acc_col)


def turns(text, words, last, lead=.055):
    """一句分成三屏以上时，第 2 屏起每屏的开始秒数。words：这句的 [[词, 全片第几秒], …]；最后一屏用混音量好的换句点 last。"""
    at = [t for w, t in words for c in w if c.isalnum()]
    parts = [sum(c.isalnum() for c in s) for s in text.split('|')]
    if len(at) != sum(parts):                              # 数字念出来多一个字的（28 念二十八），按念法再数一遍
        from engine.voice.lines import aloud
        parts = [sum(c.isalnum() for c in s) for s in aloud(text).split('|')]
    if len(at) != sum(parts):
        raise ValueError(f'“{text}”有 {sum(parts)} 个字，录音时间只有 {len(at)} 个，换屏对不上')
    out = [at[sum(parts[:k])] - lead for k in range(1, len(parts) - 1)] + [last]
    if any(a >= b for a, b in zip(out, out[1:])):
        raise ValueError(f'“{text}”换屏的先后不对：{out}')
    return out


def screens(shots, duration, windows=None, cuts=None):
    """把镜头表展开成一屏屏字幕：[(起, 止, 文字)]。cuts：{第几个镜头: turns 的结果}，只有三屏以上的句子要写。"""
    out = []
    for j, (a, b, k, words) in enumerate(shots):
        end = shots[j + 1][0] if j + 1 < len(shots) else duration
        if windows:
            a, end = windows[j]
        parts = words.split('|')
        if len(parts) == 1:
            out.append((a, end, parts[0]))
        else:
            at = [a, *(cuts or {}).get(j, [b]), end]
            if len(at) != len(parts) + 1:
                raise ValueError(f'第 {k} 句有 {len(parts)} 屏字幕，没有中间几屏的换屏时间')
            out += list(zip(at, at[1:], parts))
    return out


def linger(starts, said, duration, seconds):
    """每句字幕的 (起, 止)：念完再留 seconds 秒就收起来，下一句来得更早就直接换。said 是每句念完的时刻。"""
    return [(a, min(b, e + seconds)) for a, b, e in zip(starts, [*starts[1:], duration], said)]


def srt(shots, duration, strip='，。', windows=None, cuts=None):
    def stamp(t):
        ms = round(t * 1000)
        return f'{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}'
    rows = [f'{n}\n{stamp(a)} --> {stamp(b)}\n{s.strip(strip)}\n' for n, (a, b, s) in enumerate(screens(shots, duration, windows, cuts), 1)]
    return '\n'.join(rows) + '\n'
