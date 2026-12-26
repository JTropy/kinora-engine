"""剪影木偶：逆光纸影画面的全部底层能力。剪影说理风（styles/shadow）用它。

坐标一律用设计单位：横屏 1280×720，竖屏 720×1280（画幅高大于宽时自动换），Stage 按实际画幅换算，再叠一层可推拉、平移、倾斜的镜头。
画面是 0~1 的浮点 BGR。基本流程：wash() 铺逆光底色 → 各种图形画进遮罩 → ink() 把遮罩变成
带边缘光的剪影 → light()/burst() 加光 → finish() 统一加辉光、暗角、颗粒。

人物 figure() 是分关节的木偶：躯干、头、两条手臂、两条腿各自成层，手臂按目标点反解肘部位置，
所以手能真的拿着、指着、托着东西，不是整张图晃。
"""
import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .canvas import clamp, ease, spring, tween
from .fonts import truetype

SONG = '/System/Library/Fonts/Supplemental/Songti.ttc'
HEI = '/System/Library/Fonts/STHeiti Medium.ttc'
SERIF = '/System/Library/Fonts/Supplemental/Baskerville.ttc'


def C(h):
    """'#rrggbb' → 浮点 BGR。"""
    h = h.lstrip('#')
    return np.float32([int(h[i:i + 2], 16) / 255 for i in (4, 2, 0)])


def seg(v, a, b, f=tween):
    """v 从 a 走到 b 时，按缓动曲线 f 从 0 到 1。"""
    return f(clamp((v - a) / (b - a)))


def mix(a, b, u):
    return a + (b - a) * u


def smooth(pts, n=8, closed=True):
    """过所有点的 Catmull-Rom 曲线。"""
    p = np.asarray(pts, float)
    if closed:
        q = np.vstack([p[-1:], p, p[:2]])
    else:
        q = np.vstack([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for a, b, c, d in zip(q[:-3], q[1:-2], q[2:-1], q[3:]):
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.vstack(out)
    return out if closed else np.vstack([out, p[-1:]])


def turn(p, a):
    """把点绕原点转 a 弧度（屏幕坐标，y 向下，正值为顺时针）。"""
    c, s = math.cos(a), math.sin(a)
    return np.asarray(p, float) @ np.array([[c, s], [-s, c]])


@lru_cache(200)
def glyphs(s, size, face=SONG, index=0, tracking=0):
    """一行字的灰度遮罩（四周留边）。"""
    ft = truetype(face, size, index)
    adv = [ft.getlength(c) + tracking for c in s]
    pad = size // 3
    im = Image.new('L', (int(sum(adv)) + 2 * pad, int(size * 1.3) + 2 * pad))
    d = ImageDraw.Draw(im)
    x = pad
    for c, a in zip(s, adv):
        d.text((x, pad), c, 255, font=ft)
        x += a
    return np.array(im)


# ---------- 木偶的零件（单位 u，身高 8.4u，面朝右，y 向下） ----------

HEADS = {
    'm': [(-.17, .42), (-.21, .08), (-.36, -.12), (-.47, -.42), (-.46, -.74), (-.32, -1.02), (-.04, -1.17), (.24, -1.16),
          (.41, -1.0), (.37, -.82), (.36, -.66), (.35, -.56), (.43, -.42), (.50, -.34), (.40, -.28), (.43, -.21), (.39, -.15),
          (.40, -.06), (.31, .03), (.17, .06), (.12, .2), (.13, .42)],
    'f': [(-.14, .42), (-.17, .16), (-.45, .1), (-.50, -.2), (-.49, -.62), (-.36, -.98), (-.06, -1.15), (.22, -1.08),
          (.36, -.86), (.35, -.66), (.34, -.55), (.41, -.42), (.47, -.35), (.38, -.28), (.41, -.21), (.37, -.15),
          (.38, -.06), (.28, .03), (.14, .06), (.10, .2), (.11, .42)],
    'backf': [(-.15, .42), (-.17, .2), (-.5, .16), (-.55, -.2), (-.5, -.7), (-.36, -1.02), (-.1, -1.15), (.12, -1.15), (.36, -1.02),
              (.5, -.7), (.55, -.2), (.5, .16), (.17, .2), (.15, .42)],
    'back': [(-.17, .42), (-.18, .16), (-.3, .02), (-.4, -.16), (-.5, -.3), (-.5, -.5), (-.43, -.56), (-.46, -.8), (-.36, -1.04),
             (-.12, -1.16), (.14, -1.2), (.36, -1.04), (.46, -.8), (.43, -.56), (.5, -.5), (.5, -.3), (.4, -.16), (.3, .02), (.18, .16),
             (.17, .42)],
}
TAIL = [(-.36, -.82), (-.62, -.86), (-.82, -.6), (-.86, -.15), (-.74, .22), (-.66, -.1), (-.62, -.42), (-.44, -.55)]
SIDE = [(-.16, -3.5), (-.28, -3.28), (-.50, -2.95), (-.58, -2.3), (-.50, -1.3), (-.47, -.4), (-.55, .6), (-.66, 1.75),
        (-.2, 1.84), (.52, 1.78), (.44, .6), (.38, -.3), (.39, -1.1), (.46, -2.0), (.41, -2.75), (.26, -3.2), (.18, -3.5)]
FRONT = [(-.2, -3.5), (-.34, -3.26), (-.74, -3.04), (-.93, -2.72), (-.78, -1.7), (-.68, -.5), (-.76, .6), (-.84, 1.75),
         (0, 1.82), (.84, 1.75), (.76, .6), (.68, -.5), (.78, -1.7), (.93, -2.72), (.74, -3.04), (.34, -3.26), (.2, -3.5)]
HANDS = {
    'open': [(-.1, -.11), (.12, -.17), (.3, -.36), (.42, -.4), (.4, -.27), (.36, -.16), (.6, -.14), (.98, -.1), (1.02, -.03),
             (.7, .04), (.4, .13), (.15, .17), (-.1, .11)],
    'fist': [(-.1, -.12), (.12, -.22), (.4, -.25), (.56, -.1), (.55, .13), (.36, .25), (.1, .2), (-.1, .12)],
    'thumb': [(-.1, -.12), (.1, -.22), (.16, -.5), (.2, -.78), (.32, -.82), (.38, -.68), (.36, -.4), (.42, -.26), (.58, -.1),
              (.57, .14), (.38, .28), (.1, .22), (-.1, .12)],
    'point': [(-.1, -.12), (.12, -.2), (.4, -.2), (.98, -.19), (1.06, -.12), (.98, -.05), (.58, -.02), (.54, .16),
              (.34, .25), (.1, .2), (-.1, .12)],
    'wave': [(-.1, -.12), (.12, -.2), (.2, -.46), (.31, -.46), (.36, -.22), (.62, -.34), (.72, -.26), (.6, -.15), (.96, -.13),
             (.98, -.02), (.62, 0), (.86, .14), (.8, .22), (.5, .16), (.2, .2), (-.1, .12)],
}


WALK, RUN = .5, .35  # 一只脚着地的时间占一个步伐周期的多少；跑步有一段两脚都离地
REACH = 1.05         # 脚离身体中线最远几个 u


def gait(phase, duty=WALK):
    """一只脚在步伐里的位置：(前后 -1~1, 抬起 0~1, 是否着地)。

    着地时相对身体匀速后移，身体按 stride 前进就正好抵消，脚钉在地上；离地时才抬起来往前迈。"""
    k = (phase - .25) % 1
    if k < duty:
        return 1 - 2 * k / duty, 0., True
    s = (k - duty) / (1 - duty)
    return -math.cos(math.pi * s), math.sin(math.pi * s), False


def stride(h, duty=WALK):
    """身高 h 的人，walk 每加 1 应该前进多远（和 h 同单位）。"""
    return 2 * REACH * h / 8.4 / duty


class Stage:
    def __init__(self, width=1920, height=1080, seed=7):
        self.W, self.H = width, height
        self.w, self.h = (720, 1280) if height > width else (1280, 720)  # 设计画幅
        self.s = width / self.w
        rng = np.random.default_rng(seed)
        self.paper = self._paper(rng)
        g = rng.normal(0, 1, (height + 128, width + 128)).astype('f4')
        self.grain = cv.GaussianBlur(g, (0, 0), .7) * 1.6
        yy, xx = np.mgrid[:height, :width].astype('f4')
        self.xx, self.yy = xx, yy
        r = np.hypot((xx / width - .5) / .62, (yy / height - .47) / .66)
        self.vignette = np.clip(1.16 - .52 * r ** 2.2, .12, 1).astype('f4')[:, :, None]
        u = np.clip((yy / height - .77) / .12, 0, 1)
        band = np.exp(-((xx / width - .5) / .46) ** 4)
        self.floor = (1 - .86 * u * u * (3 - 2 * u) * (.45 + .55 * band)).astype('f4')[:, :, None]
        self.dust = rng.uniform(size=(90, 4))
        self.f = None
        self.restart()
        self.cam()

    def _paper(self, rng):
        """纸纹：横向纤维加大小不一的云斑，均值 1。"""
        H, W = self.H, self.W
        out = np.zeros((H, W), 'f4')
        for sx, sy, a in [(1, 1, .022), (9, 1.6, .022), (3, 3, .016), (60, 22, .04), (170, 60, .06)]:
            z = max(1, int(min(sx, sy) / 2))
            n = rng.normal(0, 1, (H // z + 2, W // z + 2)).astype('f4')
            n = cv.GaussianBlur(n, (0, 0), sx / z, sigmaY=sy / z)
            n = cv.resize(n, (W, H), interpolation=cv.INTER_CUBIC)
            out += a * (n - n.mean()) / n.std()
        return (1 + out)[:, :, None]

    # ---------- 镜头 ----------

    def cam(self, x=None, y=None, z=1, r=0, shake=0, now=0):
        """镜头对准设计坐标 (x, y)，放大 z 倍，倾斜 r 度；不写就对准画面正中。"""
        x = self.w / 2 if x is None else x
        y = self.h / 2 if y is None else y
        if shake:
            x += shake * math.sin(now * 71) * 9
            y += shake * math.cos(now * 83) * 9
        a = math.radians(r)
        k = self.s * z
        c, s = math.cos(a) * k, math.sin(a) * k
        self.M = np.float64([[c, -s, self.W / 2 - c * x + s * y], [s, c, self.H / 2 - s * x - c * y]])
        self.k = k
        return self

    def to(self, pts):
        p = np.asarray(pts, float).reshape(-1, 2)
        return p @ self.M[:, :2].T + self.M[:, 2]

    # ---------- 遮罩 ----------

    def mask(self):
        return np.zeros((self.H, self.W), np.uint8)

    def poly(self, m, pts, v=255):
        q = np.clip(self.to(pts), -9000, 9000)
        cv.fillPoly(m, [np.int32(np.round(q * 16))], int(v), cv.LINE_AA, 4)
        return m

    def blob(self, m, pts, v=255, n=8):
        return self.poly(m, smooth(pts, n), v)

    def disc(self, m, x, y, r, v=255):
        p = self.to([(x, y)])[0]
        if -9000 < p[0] < 9000 and -9000 < p[1] < 9000:
            cv.circle(m, tuple(np.int32(np.round(p * 16))), max(1, round(r * self.k * 16)), int(v), -1, cv.LINE_AA, 4)
        return m

    def rect(self, m, x, y, w, h, r=0, v=255, rot=0):
        """以 (x, y) 为中心的圆角矩形。"""
        r = min(r, w / 2, h / 2)
        if r > 0:
            t = np.linspace(0, math.pi / 2, 7)
            arc = np.c_[np.cos(t), np.sin(t)] * r
            pts = np.vstack([turn(arc, j * math.pi / 2) + [(w / 2 - r) * sx, (h / 2 - r) * sy]
                             for j, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)])])
        else:
            pts = np.array([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])
        return self.poly(m, turn(pts, math.radians(rot)) + [x, y], v)

    def line(self, m, pts, w=2, v=255, curve=False):
        p = smooth(pts, 10, False) if curve else np.asarray(pts, float)
        q = np.int32(np.round(np.clip(self.to(p), -9000, 9000) * 16))
        cv.polylines(m, [q], False, int(v), max(1, round(w * self.k)), cv.LINE_AA, 4)
        return m

    def limb(self, m, pts, radii):
        """几个关节连成的一条肢体，粗细逐段过渡。"""
        for (p, a), (q, b) in zip(zip(pts, radii), zip(pts[1:], radii[1:])):
            p, q = np.array(p, float), np.array(q, float)
            d = q - p
            n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-6)
            self.poly(m, [p + n * a, q + n * b, q - n * b, p - n * a])
            self.disc(m, *p, a)
            self.disc(m, *q, b)
        return m

    # ---------- 底色与上色 ----------

    def wash(self, dark, mid, glow=None, at=(640, 300), r=420, squash=.8, power=1, texture=1):
        """逆光底：dark 到 mid 的大渐变，加一团以 at 为中心的光 glow。颜色用 '#rrggbb'。"""
        h, w = self.H // 4, self.W // 4
        p = self.to([at])[0] / 4
        yy, xx = np.mgrid[:h, :w].astype('f4')
        d = np.hypot(xx - p[0], (yy - p[1]) / squash) / (r * self.k / 4)
        a = np.exp(-.5 * d * d)[:, :, None]
        b = np.exp(-1.6 * d * d)[:, :, None] * power
        f = C(dark) + (C(mid) - C(dark)) * a
        if glow is not None:
            f = f + (C(glow) - f) * np.clip(b, 0, 1)
        f = cv.resize(f.astype('f4'), (self.W, self.H), interpolation=cv.INTER_LINEAR)
        self.f = f * (self.paper if texture == 1 else 1 + (self.paper - 1) * texture)
        return self

    def _roi(self, m, pad):
        x, y, w, h = cv.boundingRect(m)
        if not w:
            return None
        pad = int(pad) + 2
        return slice(max(0, y - pad), min(self.H, y + h + pad)), slice(max(0, x - pad), min(self.W, x + w + pad))

    def ink(self, m, color='#07090d', rim=None, light=None, soft=.4, width=1.2, reach=900, alpha=1, texture=.6):
        """遮罩变剪影：填 color，朝向光源 light 的边缘描一线 rim，再向内晕一点。"""
        roi = self._roi(m, 4)
        if roi is None or alpha <= 0:
            return self
        a = m[roi].astype('f4') / 255
        col = C(color) if isinstance(color, str) else color
        col = col * (1 + (self.paper[roi] - 1) * texture)
        if rim is not None:
            rc = C(rim)
            z = min(2.2, max(.7, self.k / self.s))
            b1 = cv.GaussianBlur(a, (0, 0), width * self.s * z)
            b2 = cv.GaussianBlur(a, (0, 0), 5.5 * self.s * z)
            if light is None:
                d = fall = 1
            else:
                l = self.to([light])[0]
                lx, ly = l[0] - self.xx[roi], l[1] - self.yy[roi]
                dist = np.sqrt(lx * lx + ly * ly) + 1
                gx, gy = cv.Sobel(b2, cv.CV_32F, 1, 0), cv.Sobel(b2, cv.CV_32F, 0, 1)
                n = np.sqrt(gx * gx + gy * gy) + 1e-4
                d = np.clip(.28 - (gx * lx + gy * ly) / n / dist, 0, 1)
                fall = .25 + .75 * np.exp(-(dist / (reach * self.k)) ** 2)
            edge = np.clip((1 - b1) * 2.5 - .12, 0, 1)
            col = col + rc * ((edge + np.clip(1 - b2, 0, 1) * soft) * d * fall)[:, :, None]
        a = a[:, :, None] * alpha
        self.f[roi] = self.f[roi] * (1 - a) + col * a
        return self

    def light(self, m, color='#ffffff', blur=0, gain=1):
        """把遮罩当成发光体加到画面上；blur 为晕开的半径。"""
        roi = self._roi(m, blur * self.k * 3)
        if roi is None or gain <= 0:
            return self
        a = m[roi].astype('f4') / 255
        if blur:
            q = 4 if blur * self.k > 12 else 1
            if q > 1:
                small = cv.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv.INTER_AREA)
                small = cv.GaussianBlur(small, (0, 0), blur * self.k / q)
                a = cv.resize(small, (a.shape[1], a.shape[0]), interpolation=cv.INTER_LINEAR)
            else:
                a = cv.GaussianBlur(a, (0, 0), blur * self.k)
        self.f[roi] += a[:, :, None] * C(color) * gain
        return self

    def halo(self, x, y, r, color='#ffffff', gain=1):
        """一团圆光。"""
        p = self.to([(x, y)])[0]
        q = r * self.k
        x0, x1 = max(0, int(p[0] - 3 * q)), min(self.W, int(p[0] + 3 * q))
        y0, y1 = max(0, int(p[1] - 3 * q)), min(self.H, int(p[1] + 3 * q))
        if x1 <= x0 or y1 <= y0 or gain <= 0:
            return self
        gx = np.exp(-((self.xx[0, x0:x1] - p[0]) / q) ** 2)
        gy = np.exp(-((self.yy[y0:y1, 0] - p[1]) / q) ** 2)
        self.f[y0:y1, x0:x1] += (gy[:, None] * gx[None])[:, :, None] * C(color) * gain
        return self

    def beam(self, x, y0, y1, w0, w1, color='#ffd98a', gain=.8, blur=10):
        """自上而下的一束光。"""
        m = self.poly(self.mask(), [(x - w0, y0), (x + w0, y0), (x + w1, y1), (x - w1, y1)])
        p0, p1 = self.to([(x, y0), (x, y1)])
        u = np.clip((self.yy[:, :1] - p0[1]) / max(1, p1[1] - p0[1]), 0, 1)
        m = np.uint8(m * (1 - .62 * u))
        return self.light(m, color, blur, gain)

    def rays(self, x, y, color, gain=.4, n=15, turnby=0, r=900, seed=3):
        """放射状的光芒。"""
        rng = np.random.default_rng(seed)
        m = self.mask()
        for j in range(n):
            a = 2 * math.pi * (j + rng.uniform(-.3, .3)) / n + turnby
            w = rng.uniform(.025, .085)
            self.poly(m, [(x, y), (x + r * math.cos(a - w), y + r * math.sin(a - w)), (x + r * math.cos(a + w), y + r * math.sin(a + w))],
                      rng.uniform(90, 255))
        p = self.to([(x, y)])[0]
        small = cv.resize(m, None, fx=.25, fy=.25, interpolation=cv.INTER_AREA).astype('f4') / 255
        small = cv.GaussianBlur(small, (0, 0), 3 * self.k)
        d = np.hypot(self.xx[::4, ::4][:small.shape[0], :small.shape[1]] - p[0], self.yy[::4, ::4][:small.shape[0], :small.shape[1]] - p[1])
        small *= np.exp(-d / (r * .42 * self.k))
        a = cv.resize(small, (self.W, self.H), interpolation=cv.INTER_LINEAR)
        self.f += a[:, :, None] * C(color) * gain
        return self

    def burst(self, x, y, t, color='#fff3d0', n=90, r=420, life=.8, seed=1, gain=.9, width=1.4, arc=(0, 2 * math.pi), fall=120):
        """t 秒前炸开的火花，带拖尾。"""
        if not 0 <= t < life:
            return self
        rng = np.random.default_rng(seed)
        m = self.mask()
        a = rng.uniform(*arc, n)
        v = rng.uniform(.18, 1, n) ** .8 * r
        own = rng.uniform(.45, 1, n) * life
        for j in range(n):
            if t >= own[j]:
                continue
            def at(q):
                e = 1 - math.exp(-4.2 * max(0, q) / life)
                e = .16 + .84 * e  # 从一圈外面炸开，不糊住中间的字
                return x + math.cos(a[j]) * v[j] * e, y + math.sin(a[j]) * v[j] * e + fall * q * q
            self.line(m, [at(t - .05), at(t)], width * rng.uniform(.5, 1.2), 255 * (1 - t / own[j]) ** .6)
        self.light(m, color, 0, gain)
        return self.light(m, color, 5, gain * .8)

    def ring(self, x, y, t, color='#ffe2a0', r=700, life=.55, gain=.5):
        """一圈扩散的冲击波。"""
        if not 0 <= t < life:
            return self
        u = ease(t / life)
        m = self.mask()
        p = self.to([(x, y)])[0]
        cv.circle(m, tuple(np.int32(p)), max(1, int(u * r * self.k)), 255, max(2, int(16 * self.k * (1 - u) + 2)), cv.LINE_AA)
        return self.light(m, color, 5, gain * (1 - t / life))

    # ---------- 字和图 ----------

    def lettering(self, s, x, y, size, color='#f3f6ff', rot=0, scale=1, alpha=1, glow=.35, glow_color=None, shadow=.75,
                  face=SONG, index=0, tracking=0, skew=0, reveal=1):
        """立体感的大字，跟着镜头走。size 是设计单位的字号；reveal 小于 1 时从左到右显出。"""
        if alpha <= 0 or scale <= 0:
            return self
        px = max(8, int(size * self.s * 1.25))
        g = glyphs(s, px, face, index, int(tracking * self.s * 1.25))
        if reveal < 1:
            g = g.copy()
            w = g.shape[1]
            edge = reveal * 1.15 * w
            g = np.uint8(g * np.clip((edge - np.arange(w)) / (.15 * w), 0, 1))
        h, w = g.shape
        z = size * scale / px
        a = math.radians(rot)
        A = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[1, skew], [0, 1]]) * z
        L = self.M[:, :2] @ A
        o = self.M[:, :2] @ np.array([x, y]) + self.M[:, 2] - L @ np.array([w / 2, h / 2])
        m = cv.warpAffine(g, np.c_[L, o], (self.W, self.H), flags=cv.INTER_AREA if z * self.k < .6 else cv.INTER_LINEAR)
        if shadow:
            off = np.float64([[1, 0, 5 * self.k], [0, 1, 7 * self.k]])
            sh = cv.warpAffine(m, off, (self.W, self.H))
            roi = self._roi(sh, 24 * self.k)
            if roi:
                d = cv.GaussianBlur(sh[roi], (0, 0), 5 * self.k).astype('f4')[:, :, None] / 255
                self.f[roi] *= 1 - np.clip(d * 1.3, 0, 1) * shadow * alpha
        if glow:
            self.light(m, glow_color or color, 9, glow * alpha)
        return self.ink(m, color, None, alpha=alpha, texture=.8)

    def image(self, im, x, y, w, rot=0, alpha=1, sx=1, gain=1, skew=0):
        """贴一张 BGRA 图（uint8，非预乘），宽 w 个设计单位；sx 是横向压扁，用来翻牌。"""
        h0, w0 = im.shape[:2]
        z = w / w0
        a = math.radians(rot)
        A = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[z * sx, 0], [skew * z, z]])
        L = self.M[:, :2] @ A
        o = self.M[:, :2] @ np.array([x, y]) + self.M[:, 2] - L @ np.array([w0 / 2, h0 / 2])
        c = np.array([(0, 0), (w0, 0), (w0, h0), (0, h0)]) @ L.T + o
        x0, y0 = np.maximum(0, np.floor(c.min(0)) - 1).astype(int)
        x1, y1 = np.minimum((self.W, self.H), np.ceil(c.max(0)) + 1).astype(int)
        if x1 <= x0 or y1 <= y0 or alpha <= 0:
            return self
        src = im
        k = math.sqrt(abs(np.linalg.det(L)))
        while k < .5 and min(src.shape[:2]) > 8:
            src = cv.resize(src, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
            L = L @ np.diag([w0 / src.shape[1], h0 / src.shape[0]])
            h0, w0 = src.shape[:2]
            k *= 2
        b = cv.warpAffine(src, np.c_[L, o - [x0, y0]], (int(x1 - x0), int(y1 - y0)), flags=cv.INTER_LINEAR).astype('f4') / 255
        a = b[:, :, 3:] * alpha
        roi = slice(y0, y1), slice(x0, x1)
        self.f[roi] = self.f[roi] * (1 - a) + b[:, :, :3] * gain * a * (1 + (self.paper[roi] - 1) * .7)
        return self

    # ---------- 木偶 ----------

    def restart(self):
        """新的一帧：清掉脚步记录（steps 供“脚底打滑”检查用，不影响画面）。"""
        self.steps, self.count = [], 0

    def figure(self, x, y, h, face=1, view='side', hair='m', lean=0, nod=0, near=None, far=None, walk=None, sway=0,
               duty=WALK, crouch=0, color='#07090d', rim='#cfe0ee', light=None, soft=.4, alpha=1, into=None, reach=900, between=None):
        """一个人。(x, y) 是脚底中点，h 是身高，face=1 朝右、-1 朝左，view 取 side/back。

        near/far：靠近、远离镜头的那只手，写成 (dx, dy, 手型, 手腕转角)，(dx, dy) 是手腕相对肩膀的位置
        （单位 u = h/8.4，dx 正方向是脸朝的方向），不写就自然下垂；写 False 就不画。
        walk 是步伐相位（每走两步加 1），要用走过的距离除以 stride(h, duty) 来算，脚才不打滑；duty 是一只脚着地的
        时间占比，走路 WALK，跑步 RUN；crouch 让身子下沉几个 u；into 给一张遮罩时只把人画进遮罩，不上色。
        between(关节) 在画近侧手臂之前调用，用来画手里的东西。返回各关节的设计坐标。"""
        u = h / 8.4
        self.count += 1
        step = 0 if walk is None else math.sin(2 * math.pi * walk)
        bob = 0 if walk is None else -.07 * abs(math.cos(2 * math.pi * walk)) + .05
        hip = np.array([0, -4.15 + crouch + bob])
        put = lambda p: np.asarray(p, float) * [face * u, u] + [x, y]  # noqa: E731

        def bend(p):
            """躯干按离髋的高度逐渐前倾；衣摆跟着摆。"""
            p = np.asarray(p, float)
            up = np.clip(-p[:, 1:] / 3.2, 0, 1)
            an = lean * up[:, 0] ** 1.1
            c, s = np.cos(an), np.sin(an)
            q = np.c_[p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c]
            q[:, 0] += sway * np.clip(p[:, 1] / 1.8, 0, 1)
            return q + hip

        wide = view == 'back'
        neck = bend([(0, -3.42)])[0]
        sh = bend([(.74 if wide else -.02, -2.72)])[0]
        sh2 = bend([(-.74 if wide else .06, -2.72)])[0]
        joints = {'neck': put(neck), 'shoulder': put(sh), 'head': put(neck + turn([(0, -.6)], lean * .6 + nod)[0]), 'u': u}
        layers = []

        def arm(s, spec, back):
            if spec is False:
                return None
            hang = spec is None
            dx, dy, hand, rot = spec if spec else (.12 + (.9 * step * (1 if back else -1)), 2.62 - .12 * abs(step), 'fist', 0)
            side = 1
            if wide:
                if hang:
                    dx, dy = .17, 2.81
                side = -1 if back else 1
            t = np.array([dx * (side if wide else 1), dy], float)
            a, b = 1.42, 1.42
            L = min(np.hypot(*t), a + b - .02)
            t = t / (np.hypot(*t) + 1e-6) * L
            base = math.atan2(t[1], t[0])
            k = math.acos(clamp((a * a + L * L - b * b) / (2 * a * L + 1e-6)))
            flip = -1 if wide and dy > 0 else 1
            e = s + a * np.array([math.cos(base + k * flip * (side if wide else 1)), math.sin(base + k * flip * (side if wide else 1))])
            w = s + t
            m = body if wide and hang else self.mask() if into is None else into
            self.limb(m, put([s, e, w]), [.25 * u, .19 * u, .115 * u])
            # 竖大拇指时手是正的，其余手型顺着小臂
            an = math.radians(rot) + (0 if hand == 'thumb' else math.atan2(w[1] - e[1], w[0] - e[0]))
            pts = turn(np.array(HANDS[hand]) * .62, an)
            self.blob(m, put(pts + w), n=5)
            joints['far' if back else 'near'] = put(w + turn([(.3, 0)], an)[0])
            joints['elbow2' if back else 'elbow'] = put(e)
            return None if m is body else m

        body = self.mask() if into is None else into
        layers.append(arm(sh2, far, True) if not wide else None)
        m = body
        if wide:
            # 背面自然下垂的手臂并进身体，肩膀上不露接缝
            for s_, spec, back in ((sh, near, False), (sh2, far, True)):
                if spec is None:
                    arm(s_, None, back)
        for j, q in enumerate((-1, 1)):
            d, lift, down = gait(walk + (0 if q > 0 else .5), duty) if walk is not None else (0, 0, True)
            off = .42 * q if wide else .16 * q
            top = hip + [off * .8, 0]
            foot = np.array([off + (0 if wide else REACH * d), -.12 - .5 * lift])
            mid = (top + foot) / 2 + [.0 if wide else .1 + .34 * crouch + .22 * abs(d) + .3 * lift, 0]
            if walk is not None and not wide:
                self.steps.append({'who': self.count, 'foot': j, 'x': float(put(foot)[0]), 'u': u, 'face': face, 'down': down})
            self.limb(m, put([top, mid, foot]), [.3 * u, (.2 if hair == 'f' else .24) * u, (.12 if hair == 'f' else .17) * u])
            shoe = [(-.2, -.06), (-.16, -.24), (.14, -.22), (.5, -.06), (.52, .06), (-.18, .06)] if not wide else \
                   [(-.2, .06), (-.18, -.2), (.18, -.2), (.2, .06)]
            self.blob(m, put(np.array(shoe) + foot + [0, .06]), n=4)
        shape = np.array(FRONT if wide else SIDE, float)
        if hair != 'f' and not wide:  # 裙摆只留给短发女性造型，其余是直筒长外套
            shape[:, 0] *= 1 - .2 * np.clip((shape[:, 1] - .2) / 1.5, 0, 1)
        self.blob(m, put(bend(shape)), n=7)
        # 领子
        collar = [(-.27, -3.2), (-.23, -3.56), (.06, -3.5), (.27, -3.42), (.3, -3.14)] if not wide else \
                 [(-.34, -3.15), (-.29, -3.56), (0, -3.5), (.29, -3.56), (.34, -3.15)]
        self.poly(m, put(bend(collar)))
        an = lean * .55 + nod
        key = ('backf' if hair == 'f' else 'back') if wide else ('f' if hair == 'f' else 'm')
        size = 1.04
        hd = turn(np.array(HEADS[key]) * size, an) + neck + [0, -.12]
        self.blob(m, put(hd), n=6)
        if hair == 'tail' and wide:
            self.blob(m, put(np.array([(-.12, -.9), (-.2, -.5), (-.17, .1), (0, .5), (.17, .1), (.2, -.5), (.12, -.9)]) + neck), n=6)
            self.disc(m, *put(neck + [0, -1.28]), .2 * u)
        elif hair == 'tail':
            self.blob(m, put(turn(np.array(TAIL) * size + [0, .02], an - .06 * math.sin(6 * sway)) + neck + [0, -.12]), n=6)
        layers.append(m)
        for m in layers:
            if m is not None and into is None:
                self.ink(m, color, rim, light, soft, alpha=alpha, reach=reach)
        if between:
            between(joints)
        if wide:
            m = arm(sh2, far, True) if far is not None else None
            if m is not None and into is None:
                self.ink(m, color, rim, light, soft, alpha=alpha, reach=reach)
        m = arm(sh, near, False) if not (wide and near is None) else None
        if m is not None and into is None:
            self.ink(m, color, rim, light, soft, alpha=alpha, reach=reach)
        return joints

    # ---------- 收尾 ----------

    def motes(self, now, color='#ffffff', gain=.35, drift=14):
        """空气里飘的灰尘。"""
        m = self.mask()
        for a, b, v, r in self.dust:
            x = (a * self.w + drift * now * (v - .3)) % self.w
            y = (b * self.h - 18 * v * now) % self.h
            tw = .5 + .5 * math.sin(now * (1 + 2 * v) + 9 * a)
            cv.circle(m, (int(x * self.s * 16), int(y * self.s * 16)), int((.5 + 1.1 * r * r) * self.s * 16), int(60 + 195 * tw * v), -1, cv.LINE_AA, 4)
        return self.light(m, color, 0, gain)

    def whip(self, amount):
        """横向甩镜的拖影，amount 是拖影长度（设计单位）。"""
        n = int(amount * self.s) | 1
        if n > 2:
            self.f = cv.blur(self.f, (n, 1))
        return self

    def finish(self, frame=0, caption=True, expose=1, bloom=.75, grain=.013, tint=None, vignette=1):
        f = self.f
        small = cv.resize(f, None, fx=.25, fy=.25, interpolation=cv.INTER_AREA)
        hot = np.clip(small - .62, 0, 2)
        hot = cv.GaussianBlur(hot, (0, 0), 5 * self.s) + .7 * cv.GaussianBlur(hot, (0, 0), 17 * self.s)
        f = f + cv.resize(hot, (self.W, self.H), interpolation=cv.INTER_LINEAR) * bloom
        f *= self.vignette if vignette == 1 else 1 + (self.vignette - 1) * vignette
        if caption:
            f *= self.floor
        if tint is not None:
            f *= tint
        if expose != 1:
            f *= expose
        # 高光压缩，免得大片死白
        f = np.where(f > .8, .8 + .2 * np.tanh((f - .8) / .32), f)
        j, i = (frame * 37) % 128, (frame * 59) % 128
        g = self.grain[j:j + self.H, i:i + self.W, None]
        f = f + g * grain * (.5 + f)
        return np.uint8(np.clip(f * 255 + .5, 0, 255))
