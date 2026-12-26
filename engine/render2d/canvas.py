"""画布与合成：缓动曲线、贴图、圆角框、投影、文字。所有 2D 风格共用。

公式的写法和运算顺序都保持原样；改动前后都要跑回归（python -m engine verify）。
"""
import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .fonts import truetype

cv.setNumThreads(1)  # 多线程会让个别像素的舍入不稳定，逐帧复现靠它

FONTS = {
    'hei': '/System/Library/Fonts/STHeiti Medium.ttc',
    'song': '/System/Library/Fonts/Supplemental/Songti.ttc',
}


# ---------- 缓动 ----------

def clamp(a):
    return min(1, max(0, a))


def ease(a):
    """先快后慢。"""
    return 1 - (1 - clamp(a)) ** 3


easeout = ease


def tween(a):
    """两头慢、中间快。"""
    return (1 - math.cos(math.pi * clamp(a))) * .5


easeio = tween


def spring(u):
    """弹入：略冲过头再回来。"""
    u = clamp(u)
    return 1 - (1 - u) ** 3 * math.cos(5.1 * u)


def settle(t):
    """落定：上下弹几下后停住。"""
    return 1 if t > .95 else 1 - abs(math.cos(5.5 * clamp(t / .95))) * (1 - clamp(t / .95)) ** 2


def beat(v, dur=.64):
    """一拍的起落，0→1→0。"""
    return math.sin(math.pi * clamp(v / dur)) ** 2


# ---------- 几何 ----------

def xy(x, y, r, angle):
    """从 (x, y) 沿 angle 度（12 点方向为 0，顺时针）走 r 像素。"""
    a = angle * math.pi / 180
    return round(x + r * math.sin(a)), round(y - r * math.cos(a))


def rod(f, x, y, r, angle, c, w):
    cv.line(f, (round(x), round(y)), xy(x, y, r, angle), c, w, cv.LINE_AA)


# ---------- 合成 ----------

def prep(a):
    """BGRA 转成预乘透明度，over() 只接受预乘图。"""
    a = a.copy()
    a[:, :, :3] = cv.multiply(a[:, :, :3], cv.merge([a[:, :, 3]] * 3), scale=1 / 255)
    return a


def over(f, a, x, y, w=0, rot=0, flip=False, alpha=1, pivot=(.5, .5)):
    """把预乘 BGRA 图 a 缩放到宽 w、绕 pivot 旋转 rot 度，贴到画面 f 的 (x, y)。"""
    if alpha < .005 or w < 1:
        return
    h0, w0 = a.shape[:2]
    z = w / w0
    m = cv.getRotationMatrix2D((w0 * pivot[0], h0 * pivot[1]), rot, z)
    if flip:
        m[:2, 0] *= -1
    m[:, 2] = np.array([x, y]) - m[:, :2] @ np.array([pivot[0] * w0, pivot[1] * h0])
    pts = cv.transform(np.float32([[[0, 0], [w0, 0], [w0, h0], [0, h0]]]), m)[0]
    left, top = np.maximum(0, np.floor(pts.min(0) - 1).astype(int))
    right, bot = np.minimum((f.shape[1], f.shape[0]), np.ceil(pts.max(0) + 1).astype(int))
    if right <= left or bot <= top:
        return
    m[:, 2] -= [left, top]
    b = cv.warpAffine(a, m, (right - left, bot - top))
    if alpha < 1:
        b = cv.convertScaleAbs(b, alpha=alpha)
    dest = f[top:bot, left:right]
    B, G, R, A = cv.split(b)
    cv.multiply(dest, cv.merge([cv.bitwise_not(A)] * 3), dest, scale=1 / 255)
    cv.add(dest, cv.merge([B, G, R]), dest)


def paste(f, img, x, y):
    """把非预乘 BGRA 图居中贴到 (x, y)，按透明度混合。"""
    h, w = img.shape[:2]
    x = round(x - w / 2)
    y = round(y - h / 2)
    x1 = max(x, 0); x2 = min(x + w, f.shape[1]); y1 = max(y, 0); y2 = min(y + h, f.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    a = img[y1 - y:y2 - y, x1 - x:x2 - x]
    b = f[y1:y2, x1:x2]
    al = a[:, :, 3:4].astype('uint16')
    b[:] = ((a[:, :, :3] * al + b * (255 - al) + 127) // 255).astype('uint8')


def stamp(im, a, x, y):
    """把 a 原样盖到 im 上（不混合），中心对准 (x, y)。用于拼纸面内容。"""
    h, w = a.shape[:2]
    x = int(x - w / 2)
    y = int(y - h / 2)
    im[y:y + h, x:x + w] = a


def box(f, x, y, w, h, r, c):
    """以 (x, y) 为中心的圆角矩形。"""
    l, t, rgt, bot = int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)
    cv.rectangle(f, (l + r, t), (rgt - r, bot), c, -1)
    cv.rectangle(f, (l, t + r), (rgt, bot - r), c, -1)
    for xx in (l + r, rgt - r):
        for yy in (t + r, bot - r):
            cv.circle(f, (xx, yy), r, c, -1, cv.LINE_AA)


def shade(f, x, y, w, h, a=.26):
    """椭圆形落地阴影。"""
    x0 = max(0, int(x - w)); y0 = max(0, int(y - h)); x1 = min(f.shape[1], int(x + w)); y1 = min(f.shape[0], int(y + h))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    m = np.maximum(0, 1 - ((xx - x) / w) ** 2 - ((yy - y) / h) ** 2) ** 2
    mask = np.uint8((1 - m * a) * 255)
    z = f[y0:y1, x0:x1]
    cv.multiply(z, cv.merge([mask] * 3), z, scale=1 / 255)


def fill(f, pts, c):
    cv.fillPoly(f, [np.int32(pts)], c, cv.LINE_AA)


def panel(f, a, corners):
    """把 BGRA 图 a 按透视贴到四个角点上，用于纸面、屏幕上的文字。"""
    h, w = a.shape[:2]
    mat = cv.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners))
    a = a.copy()
    a[:, :, :3] = np.uint8(a[:, :, :3] * (a[:, :, 3:] / 255))
    out = cv.warpPerspective(a, mat, (f.shape[1], f.shape[0]))
    f[:] = cv.add(out[:, :, :3], cv.multiply(f, cv.merge([255 - out[:, :, 3]] * 3), scale=1 / 255))


# ---------- 文字 ----------

@lru_cache(None)
def font(size, face='hei'):
    return truetype(FONTS.get(face, face), size, 0)


@lru_cache(300)
def text(txt, z, clr='white', stroke=0, face='hei', bg=None, stroke_fill='#162431'):
    """一行字，带描边和可选圆角底，返回非预乘 BGRA。"""
    ft = font(z, face)
    x, y, w, h = ft.getbbox(txt)
    im = Image.new('RGBA', (w - x + 38, h - y + 24))
    d = ImageDraw.Draw(im)
    if bg:
        d.rounded_rectangle((0, 0, im.width - 1, im.height - 1), 13, fill=bg)
    d.text((19 - x, 12 - y), txt, clr, font=ft, stroke_width=stroke, stroke_fill=stroke_fill)
    return cv.cvtColor(np.array(im), cv.COLOR_RGBA2BGRA)


def word(s, z, col, bold=1, face='hei'):
    """紧凑的单色字块（col 为 BGR），返回非预乘 BGRA，常配合 prep() 或 panel() 用。"""
    ft = font(z, face)
    l, t, r, b = ft.getbbox(s)
    im = Image.new('RGBA', (r - l + 12, b - t + 12))
    c = col[::-1] + (255,)
    ImageDraw.Draw(im).text((6 - l, 6 - t), s, font=ft, fill=c, stroke_width=bold, stroke_fill=c)
    return np.array(im)[:, :, [2, 1, 0, 3]].copy()
