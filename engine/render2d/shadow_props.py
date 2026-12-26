"""剪影说理风的道具和布景：聊天界面、牌、灯、楼群、箱子、沙发、乌鸦、树、门。

函数第一个参数都是 Stage，坐标是设计单位。需要贴图的（聊天界面、牌）先用 Pillow 画好并缓存。"""
import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .fonts import truetype
from .shadow import C, HEI, SERIF, SONG, smooth, turn

AVATARS = ['#7c9aa8', '#b98d6a', '#8aa37b', '#a0839f', '#6f86b5', '#c2a35c', '#8c8c8c', '#b5736f']


def _bgra(im):
    return cv.cvtColor(np.array(im.convert('RGBA')), cv.COLOR_RGBA2BGRA)


def _avatar(z, n):
    """人像头像：圆角方块里一个半身剪影，n 决定底色和发型。"""
    im = Image.new('RGB', (z, z), AVATARS[n % len(AVATARS)])
    d = ImageDraw.Draw(im)
    x = y = 0
    ink = '#26303a'
    cx = x + z / 2
    d.pieslice((cx - z * .36, y + z * .62, cx + z * .36, y + z * 1.34), 180, 360, fill=ink)
    d.ellipse((cx - z * .19, y + z * .2, cx + z * .19, y + z * .64), fill='#e9d3bd')
    if n % 2:
        d.pieslice((cx - z * .23, y + z * .12, cx + z * .23, y + z * .6), 180, 360, fill=ink)
        d.rectangle((cx - z * .23, y + z * .34, cx - z * .15, y + z * .66), fill=ink)
        d.rectangle((cx + z * .15, y + z * .34, cx + z * .23, y + z * .66), fill=ink)
    else:
        d.pieslice((cx - z * .2, y + z * .13, cx + z * .22, y + z * .52), 170, 350, fill=ink)
    return im


@lru_cache(64)
def chat(title, msgs, h=1000, w=720, dots=0):
    """微信式聊天界面。msgs 是 ((是不是自己, 头像号, 文字), …)；dots>0 时末尾多一个正在输入的气泡。"""
    S = 2
    im = Image.new('RGBA', (w * S, h * S), '#cfd3d6')
    d = ImageDraw.Draw(im)
    f = lambda z: truetype(HEI, z * S, 1)  # noqa: E731
    d.rectangle((0, 0, w * S, 104 * S), fill='#c3c8cc')
    d.text((w * S / 2, 54 * S), title, '#1b1b1b', font=f(36), anchor='mm')
    d.line([(44 * S, 38 * S), (28 * S, 54 * S), (44 * S, 70 * S)], '#333333', 5 * S)
    for k in range(3):
        d.ellipse([(w - 72 + k * 16) * S, 50 * S, (w - 64 + k * 16) * S, 58 * S], fill='#333333')
    y = 150
    z = 82
    for me, who, s in msgs:
        lines = s.split('/')
        bw = max(d.textlength(q, f(38)) for q in lines) / S + 48
        bh = 32 + 54 * len(lines)
        ax = w - 28 - z if me else 28
        im.paste(_avatar(z * S, who), (int(ax * S), int(y * S)))
        x0 = w - 28 - z - 22 - bw if me else 28 + z + 22
        col = '#95ec69' if me else '#ffffff'
        d.rounded_rectangle((x0 * S, y * S, (x0 + bw) * S, (y + bh) * S), 12 * S, fill=col)
        tip = x0 + bw if me else x0
        q = 11 if me else -11
        d.polygon([(tip * S, (y + 28) * S), ((tip + q) * S, (y + 41) * S), (tip * S, (y + 54) * S)], fill=col)
        for k, q in enumerate(lines):
            d.text(((x0 + 24) * S, (y + 22 + 54 * k) * S), q, '#111111', font=f(38))
        y += max(bh, z) + 34
    if dots:
        im.paste(_avatar(z * S, 4), (28 * S, int(y * S)))
        d.rounded_rectangle((132 * S, y * S, 268 * S, (y + 82) * S), 12 * S, fill='#ffffff')
        for k in range(3):
            on = k < dots
            d.ellipse([(162 + 30 * k) * S, (y + 34) * S, (176 + 30 * k) * S, (y + 48) * S], fill='#333333' if on else '#c4c4c4')
    d.rectangle((0, (h - 96) * S, w * S, h * S), fill='#f6f6f6')
    d.rounded_rectangle((86 * S, (h - 78) * S, (w - 150) * S, (h - 18) * S), 10 * S, fill='#ffffff')
    for cx in (48, w - 108, w - 46):
        d.ellipse([(cx - 22) * S, (h - 70) * S, (cx + 22) * S, (h - 26) * S], outline='#444444', width=4 * S)
    m = Image.new('L', im.size)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * S - 1, h * S - 1), 34 * S, fill=255)
    im.putalpha(m)
    return _bgra(im.resize((w, h), Image.LANCZOS))


def phone(st, x, y, h, rot=0, screen=None, gain=1, glow='#bfe0ff', spill=.5, ratio=.5):
    """一部亮着的手机：黑边、屏幕、散出来的光。"""
    w = h * ratio
    if spill:
        st.halo(x, y, h * 1.25, glow, .5 * spill * gain)
    st.ink(st.rect(st.mask(), x, y, w + h * .06, h + h * .06, h * .07, rot=rot), '#05070a')
    if screen is None:
        m = st.rect(st.mask(), x, y, w, h, h * .045, rot=rot)
        st.ink(m, C(glow) * gain, None, texture=.3)
    else:
        st.image(screen, x, y, w, rot, gain=gain)


@lru_cache(64)
def card(name, en, front, wide=False):
    """塔罗式的牌；wide 是展开后的横版大牌。"""
    S = 2
    w, h = (1000, 600) if wide else (340, 480)
    im = Image.new('RGBA', (w * S, h * S))
    d = ImageDraw.Draw(im)
    gold, lite = '#c9a15a', '#ffe9b4'
    d.rounded_rectangle((2, 2, w * S - 3, h * S - 3), 22 * S, fill='#241a12', outline=gold, width=4 * S)
    d.rounded_rectangle((14 * S, 14 * S, (w - 14) * S, (h - 14) * S), 14 * S, outline=gold, width=int(1.6 * S))

    def diamond(x, y, r, c):
        d.polygon([(x * S, (y - r) * S), ((x + r * .62) * S, y * S), (x * S, (y + r) * S), ((x - r * .62) * S, y * S)], fill=c)
    for x in (32, w - 32):
        for y in (32, h - 32):
            diamond(x, y, 8, lite)
    if not front:
        for k in range(-h, w, 18):
            d.line([(k * S, (h - 22) * S), ((k + h) * S, 22 * S)], '#5b4526', S)
            d.line([(k * S, 22 * S), ((k + h) * S, (h - 22) * S)], '#5b4526', S)
        d.rectangle((0, 0, 14 * S, h * S), fill=(0, 0, 0, 0))
        d.rectangle(((w - 14) * S, 0, w * S, h * S), fill=(0, 0, 0, 0))
        d.rounded_rectangle((2, 2, w * S - 3, h * S - 3), 22 * S, outline=gold, width=14 * S)
        cx, cy, r = w / 2, h / 2, 96
        d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill='#f1d99a', outline=gold, width=5 * S)
        # 牌背：并肩的两个人
        for x, k in ((cx - 36, 1), (cx + 38, .86)):
            d.ellipse([(x - 22 * k) * S, (cy - 52 * k) * S, (x + 22 * k) * S, (cy + 2 * k) * S], fill='#241a12')
            d.pieslice([(x - 42 * k) * S, (cy + 8 * k) * S, (x + 42 * k) * S, (cy + 130 * k) * S], 180, 360, fill='#241a12')
    else:
        if wide:
            ft = truetype(SONG, 148 * S, 0)
            glow = Image.new('RGBA', im.size)
            ImageDraw.Draw(glow).text((w * S / 2, 280 * S), name, '#ffb638', font=ft, anchor='mm')
            im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(16 * S)))
            im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(5 * S)))
            d = ImageDraw.Draw(im)
            d.text((w * S / 2, 280 * S), name, '#fff3cf', font=ft, anchor='mm')
            d.line([(340 * S, 408 * S), (660 * S, 408 * S)], gold, 2 * S)
            d.text((w * S / 2, 456 * S), en, '#f0d596', font=truetype(SERIF, 46 * S, 3), anchor='mm')
            diamond(w / 2, 100, 22, lite)
            diamond(w / 2, 408, 9, lite)
        else:
            ft = truetype(SONG, 76 * S, 0)
            k = (len(name) + 1) // 2
            for j, q in enumerate((name[:k], name[k:])):
                z = ft if len(q) < 4 else truetype(SONG, 64 * S, 0)
                d.text((w * S / 2, (186 + 92 * j) * S), q, '#f2dba6', font=z, anchor='mm')
            d.line([(90 * S, 350 * S), (250 * S, 350 * S)], gold, 2 * S)
            d.text((w * S / 2, 382 * S), en, '#c9a866', font=truetype(SERIF, 24 * S, 3), anchor='mm')
            diamond(w / 2, 82, 15, lite)
        d = ImageDraw.Draw(im)
    m = Image.new('L', im.size)
    ImageDraw.Draw(m).rounded_rectangle((1, 1, w * S - 2, h * S - 2), 22 * S, fill=255)
    im.putalpha(m)
    return _bgra(im.resize((w, h), Image.LANCZOS))


def place_card(st, im, x, y, w, rot=0, sx=1, gain=1, alpha=1, glow=.5):
    """放一张牌，四边带金光。"""
    h = w * im.shape[0] / im.shape[1]
    if glow:
        m = st.rect(st.mask(), x, y, max(2, (w + 5) * abs(sx)), h + 5, 12, rot=rot)
        st.light(m, '#e08a24', 7, glow)
        st.light(m, '#ffce73', 2, glow * .8)
    st.image(im, x, y, w, rot, alpha, max(.02, abs(sx)), gain)


def lamp(st, x, y, on=1, color='#fff0c4', size=1, top=-60):
    """吊灯。"""
    m = st.line(st.mask(), [(x, top), (x, y - 34 * size)], 2.2)
    st.poly(m, [(x - 13 * size, y - 36 * size), (x + 13 * size, y - 36 * size), (x + 72 * size, y), (x - 72 * size, y)])
    st.ink(m, '#0b0c0e', '#8c7a5c' if on else '#3c434c', (x, y + 60), soft=.1)
    if on:
        st.light(st.rect(st.mask(), x, y + 1, 138 * size, 6 * size, 3), color, 0, on)
        st.halo(x, y + 16, 95 * size, color, .45 * on)


@lru_cache(16)
def _city(seed, n):
    rng = np.random.default_rng(seed)
    out, x = [], -260.
    while x < 1560:
        w = rng.uniform(70, 170)
        out.append((x, w, rng.uniform(.25, 1), rng.uniform() < .34, rng.uniform() < .4, rng.uniform(size=12)))
        x += w - 4
    return out


def city(st, base, tall, color, seed=2, rim=None, light=None, windows='#ffe7ac', lit=.5, now=0):
    """一排楼的剪影，base 是地平线高度，tall 是最高的楼高。lit 是亮灯的比例。"""
    m, g, win = st.mask(), st.mask(), st.mask()
    for x, w, h, roof, antenna, r in _city(seed, 0):
        top = base - tall * h
        st.poly(m, [(x, 900), (x, top), (x + w, top), (x + w, 900)])
        if roof:
            st.poly(m, [(x - 5, top + 1), (x + w * .5, top - w * .27), (x + w + 5, top + 1)])
        elif antenna:
            ax = x + w * .3
            st.line(g, [(ax, top), (ax, top - 42)], 1.6)
            for k in range(3):
                st.line(g, [(ax - 11 + k * 2, top - 38 + k * 8), (ax + 11 - k * 2, top - 38 + k * 8)], 1.2)
        for k in range(4):
            if r[k] < lit and top + 24 + 34 * (k // 2) < base + 60:
                st.rect(win, x + w * (.28 + .42 * (k % 2)) + 8 * r[k + 4], top + 26 + 34 * (k // 2), 9, 13)
    st.ink(cv.max(m, g), color, rim, light, .12)
    if windows:
        st.light(win, windows, 0, .9)
        st.light(win, windows, 5, .7)


def carton(st, x, y, w, h, rot=0, rim='#cfe0ee', light=None, color='#0d1117', tape=True, alpha=1):
    """搬家纸箱，(x, y) 是底边中点。"""
    c = np.array([x, y - h / 2])
    a = math.radians(rot)
    q = lambda p: turn(np.asarray(p, float), a) + c  # noqa: E731
    m = st.poly(st.mask(), q([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]))
    st.ink(m, color, rim, light, .3, alpha=alpha)
    if tape:
        t = st.poly(st.mask(), q([(-w * .07, -h / 2), (w * .07, -h / 2), (w * .07, -h * .16), (-w * .07, -h * .16)]))
        st.line(t, q([(w * .22, h * .3), (w * .4, h * .3)]), 2)
        st.line(t, q([(w * .22, h * .2), (w * .4, h * .2)]), 2)
        st.light(t, rim, 0, .13 * alpha)


def sofa(st, x, y, w, rot=0, rim='#cfe0ee', light=None, color='#0a0c11'):
    """双人沙发侧立面，(x, y) 是底部中点。"""
    u = w / 4
    a = math.radians(rot)
    q = lambda p: turn(np.asarray(p, float) * u, a) + [x, y]  # noqa: E731
    m = st.mask()
    st.blob(m, q([(-1.6, -.5), (-1.62, -1.5), (-1.45, -1.78), (0, -1.84), (1.45, -1.78), (1.62, -1.5), (1.6, -.5)]), n=6)
    for k in (-1, 1):
        st.blob(m, q([(k * 1.5, -.18), (k * 1.48, -1.0), (k * 1.56, -1.22), (k * 1.8, -1.28), (k * 1.99, -1.16), (k * 2.0, -.9),
                      (k * 1.93, -.18)]), n=6)
        st.poly(m, q([(k * 1.6, -.2), (k * 1.8, -.2), (k * 1.76, 0), (k * 1.66, 0)]))
    st.poly(m, q([(-1.7, -.8), (1.7, -.8), (1.7, -.18), (-1.7, -.18)]))
    st.ink(m, color, rim, light, .35)
    s = st.mask()
    st.line(s, q([(0, -.82), (0, -.42)]), 1.6)
    st.line(s, q([(-1.48, -.84), (1.48, -.84)]), 1.6)
    st.line(s, q([(-1.5, -.42), (1.5, -.42)]), 1.6)
    st.line(s, q([(0, -1.78), (0, -.9)]), 1.3)
    st.light(s, rim, 0, .22)
    return q([(-1.95, -.35), (1.95, -.35)])


def crow(st, x, y, z, face=1, dip=0, open_=0, flap=None, rim='#b9d2f2', light=None):
    """停在线上的乌鸦，(x, y) 是爪子的位置；open_ 张嘴，flap 不为 None 时扇翅膀。"""
    q = lambda p: turn(np.asarray(p, float) * z, dip) * [face, 1] + [x, y]  # noqa: E731
    m = st.mask()
    st.blob(m, q([(-1.5, .25), (-1.0, -.35), (-.5, -.85), (.1, -1.12), (.3, -1.45), (.62, -1.62), (.92, -1.45), (.95, -1.15),
                  (.8, -.8), (.62, -.4), (.2, -.12), (-.4, -.1), (-.9, .12)]), n=6)
    st.poly(m, q([(.86, -1.48), (1.5, -1.3 - .18 * open_), (.9, -1.24)]))
    st.poly(m, q([(.86, -1.3), (1.42, -1.2 + .2 * open_), (.86, -1.12)]))
    for k in (-.05, .2):
        st.line(m, q([(k, -.2), (k, .04)]), .09 * z)
    if flap is not None:
        a = -1.2 * flap
        wing = np.array([(0, 0), (-.5, -.5), (-1.5, -.9), (-2.2, -.7), (-1.6, -.4), (-1.9, -.1), (-1.2, -.05), (-.5, .3)])
        st.blob(m, q(turn(wing, a) + [.1, -.8]), n=5)
    st.ink(m, '#06080e', rim, light, .3)
    st.light(st.disc(st.mask(), *q([(.7, -1.36)])[0], .075 * z), '#ffffff', 0, .9)


def wire(st, x0, y0, x1, y1, sag, w=2, color='#080b14'):
    t = np.linspace(0, 1, 26)
    pts = np.c_[x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + 4 * sag * t * (1 - t)]
    st.ink(st.line(st.mask(), pts, w), color, None)
    return lambda u: (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u + 4 * sag * u * (1 - u))


def grove(st, seed=5, ground=640):
    """两侧的银杏林：树干和一簇簇的叶子，中间留出光。"""
    rng = np.random.default_rng(seed)
    rows = [(.45, '#b4701c', '#d98f2a', 9), (.68, '#8a4d10', '#b86f18', 7), (1, '#4c2607', '#8d4f10', 5)]
    for depth, trunk, leaf, n in rows:
        m, g, hi = st.mask(), st.mask(), st.mask()
        for j in range(n):
            side = -1 if j % 2 else 1
            x = 640 + side * (90 + (560 - 300 * (1 - depth)) * ((j // 2 + rng.uniform(.2, .8)) / (n / 2)) * (.55 + .6 * depth))
            w = 22 * depth
            st.poly(m, [(x - w * .5, 80), (x + w * .5, 80), (x + w * .8, ground + 40 * depth), (x - w * .8, ground + 40 * depth)])
            for _ in range(int(110 + 90 * depth)):
                r = rng.uniform(6, 17) * depth
                q = rng.normal(0, 1, 2) * [82 * depth, 66 * depth]
                cx, cy = x + q[0], 190 - 110 * depth + 60 * (1 - depth) + q[1]
                pts = [(cx + r * rng.uniform(.7, 1.2) * math.cos(k * .9), cy + r * rng.uniform(.7, 1.2) * math.sin(k * .9)) for k in range(7)]
                st.blob(g, pts, n=3)
                if rng.uniform() < .5:
                    st.blob(hi, [(a * .55 + cx * .45 + 3, b * .55 + cy * .45 - 4) for a, b in pts], rng.uniform(40, 150), n=3)
        st.ink(m, trunk, '#ffcf70' if depth == 1 else None, (640, 340), .3)
        st.ink(g, leaf, '#ffdc8a', (640, 340), .25, texture=1.5)
        st.light(hi, '#ffb84a', 0, .22)


def leaves(st, now, color='#ffd873', n=46, seed=9, gain=1):
    """飘落的叶子。"""
    rng = np.random.default_rng(seed)
    m = st.mask()
    for j in range(n):
        x, y, v, p, z = rng.uniform(size=5)
        yy = (y * 800 + now * (50 + 70 * v)) % 800 - 40
        xx = x * 1360 - 40 + 34 * math.sin(now * (1 + v) + 7 * p)
        r = 4 + 7 * z
        a = now * 2.4 * (v - .4) + 6 * p
        f = .35 + .65 * abs(math.sin(now * 2.2 * (.5 + v) + 5 * p))
        fan = np.array([(0, r), (-r, -r * .3), (-r * .4, -r * .8), (0, -r * .5), (r * .4, -r * .8), (r, -r * .3)]) * [f, 1]
        st.poly(m, turn(fan, a) + [xx, yy], 150 + 105 * z)
    st.ink(m, color, None, alpha=gain)


# ---------- 野外：云、山、倒影、马 ----------

@lru_cache(4)
def _noise(seed, n=512):
    """可以无缝平移的云斑，0~1。"""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n), 'f4')
    for k, a in ((4, 1), (8, .55), (16, .3), (32, .17), (64, .09)):
        g = rng.normal(size=(k, k)).astype('f4')
        g = np.pad(g, 4, 'wrap')
        z = n // k
        out += a * cv.resize(g, None, fx=z, fy=z, interpolation=cv.INTER_CUBIC)[4 * z:4 * z + n, 4 * z:4 * z + n]
    return np.clip((out - out.mean()) / out.std() * .28 + .5, 0, 1)


def clouds(st, now, y0, y1, color, gain=.5, seed=3, speed=10, cover=.5, scale=1.6):
    """横着飘的云带，两头淡出。gain 为正是发光的薄云，为负是压暗的乌云。"""
    n = _noise(seed)
    a, b = (int(st.to([(0, y)])[0][1]) for y in (y0, y1))
    a, b = max(0, a), min(st.H, b)
    if b - a < 8:
        return st
    k = st.k * scale
    yy, xx = np.mgrid[a:b:4, 0:st.W:4].astype('f4')
    left = st.to([(0, 0)])[0]
    u = ((xx - left[0]) / k + now * speed) % 512
    v = ((yy - left[1]) / k * 2.6) % 512
    m = cv.remap(np.pad(n, ((0, 1), (0, 1)), 'wrap'), u.astype('f4'), v.astype('f4'), cv.INTER_LINEAR)
    m = np.clip((m - cover) / (1 - cover + 1e-6), 0, 1) * np.sin(np.pi * (yy - a) / (b - a)) ** .8
    m = cv.resize(m, (st.W, b - a), interpolation=cv.INTER_LINEAR)[:, :, None]
    if gain > 0:
        st.f[a:b] += m * C(color) * gain
    else:
        st.f[a:b] = st.f[a:b] * (1 + m * gain) - C(color) * m * gain
    return st


def ridge(st, y, h, color, seed=1, rough=1., alpha=1, rim=None, light=None, x0=-120, x1=840):
    """一道远山，(y 是山脚，h 是最高处离山脚多远)。几道叠起来，越远越淡，就有纵深。"""
    rng = np.random.default_rng(seed)
    x = np.linspace(x0, x1, 150)
    e = np.zeros_like(x)
    for k in range(1, 8):
        e += np.sin(x / (230 / k ** 1.25) + rng.uniform(0, 7)) * rng.uniform(.5, 1) / k ** (1.35 / rough)
    e = (e - e.min()) / (e.max() - e.min())
    return st.ink(st.poly(st.mask(), np.vstack([np.c_[x, y - h * (.12 + .88 * e)], [(x1, y + 4), (x0, y + 4)]])), color, rim, light, .3, alpha=alpha)


def reflect(st, y, now, gain=.6, tint='#0a1420', keep=.55, wave=5):
    """y 以下变成水面，映出上面已经画好的东西；越近倒影越淡、晃得越厉害。镜头不能倾斜。"""
    h = int(round(st.to([(0, y)])[0][1]))
    if not 4 < h < st.H - 4:
        return st
    d = np.arange(st.H - h, dtype='f4')[:, None]
    u = d / st.k
    src = np.clip(h - 1 - d * 1.15, 0, h - 1)
    shift = wave * st.k * (.12 + u / 260) * (np.sin(u * (.9 - .5 * np.minimum(u / 400, 1)) + now * 3.1) + .6 * np.sin(u * .23 - now * 2))
    xx = st.xx[h:] + shift
    im = cv.remap(st.f[:h].astype('f4'), xx.astype('f4'), np.broadcast_to(src, xx.shape).astype('f4').copy(), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    a = (keep * np.exp(-u / 210))[:, :, None]
    st.f[h:] = (im * gain * a + C(tint) * (1 - a) * (1 + .5 * np.exp(-u / 60))[:, :, None]) * (.97 + .03 * st.paper[h:])
    return st


def horse(st, x, y, z, face=1, rear=0., phase=None, now=0, color='#07090d', rim='#cfe0ee', light=None, rider=True, soft=.4, alpha=1, spear=True):
    """马和骑手。(x, y) 是蹄下地面，z 是肩高；rear 是前身扬起的弧度；phase 是奔跑的步伐相位，不写就站着。"""
    q = lambda p: np.asarray(p, float).reshape(-1, 2) * [face * z, z] + [x, y]  # noqa: E731
    pivot = np.array([-.5, -.62])
    up = lambda p: turn(np.asarray(p, float).reshape(-1, 2) - pivot, -rear) + pivot  # noqa: E731
    dy = 0 if phase is None else -.05 * abs(np.sin(2 * np.pi * phase))
    lift = lambda p: up(p) + [0, dy]  # noqa: E731
    far, m = st.mask(), st.mask()
    step = (lambda o: 0.) if phase is None else (lambda o: math.sin(2 * math.pi * (phase + o)))
    for j, (o, side) in enumerate(((.12, far), (0, m))):
        hx = -.5 + .05 * j
        s = step(o)
        top = lift([(hx, -.68)])[0]
        foot = np.array([hx - .06 + .42 * s - .12 * rear, -.04 - .16 * max(0, step(o + .25))])
        st.limb(side, q([top, (hx + .06 + .2 * s, -.4), ((hx - .1 + .36 * s + foot[0]) / 2, (-.34 + foot[1]) / 2), foot]), [.17 * z, .085 * z, .046 * z, .04 * z])
        st.poly(side, q([foot + [-.05, -.05], foot + [.05, -.05], foot + [.085, .04], foot + [-.06, .04]]))
        hx = .36 + .06 * j
        s = step(o + .55)
        top = lift([(hx, -.66)])[0]
        if rear > .15:  # 扬起时前腿蜷着乱蹬
            w = .12 * math.sin(now * 8 + 2 * j)
            knee, foot = top + [.3, -.02 + .1 * j + w], top + [.24 + .12 * j, .3 + w]
        else:
            knee, foot = np.array([hx + .04 + .22 * s, -.38]), np.array([hx + .44 * s, -.04 - .2 * max(0, step(o + .8))])
        st.limb(side, q([top, knee, (knee + foot) / 2, foot]), [.12 * z, .062 * z, .042 * z, .038 * z])
        st.poly(side, q([foot + [-.05, -.05], foot + [.05, -.05], foot + [.085, .04], foot + [-.06, .04]]))
    st.blob(m, q(lift([(-.6, -.95), (-.72, -.78), (-.64, -.55), (-.35, -.5), (0, -.44), (.32, -.47), (.52, -.6), (.54, -.82), (.36, -1.0), (.1, -.93), (-.25, -.94)])), n=6)
    st.blob(m, q(lift([(.26, -.98), (.5, -.62), (.66, -.92), (.8, -1.13), (.74, -1.38), (.62, -1.36), (.44, -1.2)])), n=6)
    st.blob(m, q(lift([(.63, -1.38), (.655, -1.53), (.71, -1.42), (.8, -1.38), (.98, -1.15), (1.06, -1.04), (1.02, -.96), (.92, -.98), (.82, -1.08), (.7, -1.14)])), n=5)
    w = .04 * math.sin(now * 6)
    st.blob(m, q(lift([(.64, -1.44), (.5, -1.38 + w), (.34, -1.22 + w), (.2, -1.04), (.34, -1.02), (.56, -1.26)])), n=5)
    st.blob(m, q(np.vstack([lift([(-.62, -.92), (-.8, -.86)]), lift([(-.96 - w, -.6)]), lift([(-.9 - 2 * w, -.26), (-.82, -.42), (-.72, -.72)])])), n=5)
    st.ink(far, color, rim, light, soft * .5, alpha=alpha)
    st.ink(m, color, rim, light, soft, alpha=alpha)
    if rider:  # 骑手另画一层，和马分得开
        m = st.mask()
        pad = st.blob(st.mask(), q(lift([(-.3, -.98), (.16, -.99), (.2, -.62), (-.02, -.54), (-.28, -.6)])), n=5)
        st.ink(pad, color, rim, light, soft * 1.4, 1.6, alpha=alpha)
        lean = .3 * rear
        sit = lift([(-.04, -.98)])[0]
        R = lambda p: turn(np.asarray(p, float).reshape(-1, 2) * .86, lean + .04) + sit  # noqa: E731
        leg = st.limb(st.mask(), q([R((.0, .02))[0], sit + [.27, .15], sit + [.17, .46]]), [.12 * z, .085 * z, .05 * z])
        st.blob(leg, q(sit + [[.11, .44], [.17, .4], [.33, .49], [.32, .54], [.11, .53]]), n=4)
        st.blob(m, q(R([(-.17, .1), (-.2, -.2), (-.17, -.5), (-.07, -.6), (.08, -.6), (.17, -.48), (.15, -.2), (.19, .08)])), n=6)
        st.blob(m, q(R([(-.17, .06), (-.36, .2), (-.46 - w, .36), (-.2, .3), (.1, .14)])), n=5)  # 战袍下摆
        st.blob(m, q(R([(-.09, -.6), (-.12, -.74), (-.06, -.86), (.05, -.87), (.105, -.78), (.12, -.7), (.09, -.64), (.03, -.56)])), n=5)
        st.poly(m, q(R([(-.155, -.75), (-.11, -.88), (-.015, -.98), (.015, -.98), (.1, -.88), (.15, -.76)])))  # 尖顶盔
        st.poly(m, q(R([(-.03, -.78), (-.15, -.77), (-.2, -.56), (-.07, -.57)])))
        st.line(m, q(R([(0, -.96), (0, -1.15)])), .022 * z)
        st.blob(m, q(R([(0, -1.14), (-.05, -1.05), (-.03, -.98), (.03, -.98), (.05, -1.05)])), n=4)
        hand = R((.34, -.34))[0]
        st.limb(m, q([R((.02, -.47))[0], R((.16, -.24))[0], hand]), [.07 * z, .052 * z, .036 * z])
        if spear:
            a, b = hand + [-.12, .75], hand + [.12, -1.15]
            st.line(m, q([a, b]), .026 * z)
            st.poly(m, q([b + [-.035, .02], b + [.02, -.2], b + [.05, .02]]))
        st.line(m, q([R((.2, -.2))[0], lift([(.9, -1.03)])[0]]), .012 * z)
        st.ink(m, color, rim, light, soft * 1.5, 1.6, alpha=alpha)
        st.ink(leg, color, rim, light, soft * 1.6, 1.6, alpha=alpha)
    return st
