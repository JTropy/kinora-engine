"""无旁白音乐片的配乐：按拍编曲，再把音效钉在画面动作上。全部程序合成，不用外部采样。

混音.json 的 score 段：
- bpm、beats（全片拍数）、seed、key（根音 Hz）、lead（主奏：piano、marimba、pluck 拨弦或 flute 箫）、swing（0–1，反拍往后拖多少）
- parts：[{at, chords, tune}]，at 是这一部分第一小节的起拍。和弦每 4 拍换一个，从 at 起循环，写成 [根音半音, 'min'|'maj']；
  tune 是跟着和弦循环的旋律 [[第几拍, 半音, 时值拍数], …]。全片只用一两句旋律，反复出现，才有主题
- layers：[{at, to, play, gain}]，乐器逐层加减：pad、keys、arp、bass、sub、kick、half（半速鼓）、snare、hat、drum（大鼓）、lead、high（高八度叠旋律）
- cues：[[第几拍, 音效名, 音量, 声像(-1~1，可省)]]，音效名见 SFX。写的是音效从哪一拍开始。音效是点缀，密了会盖住音乐
- hits：写法和 cues 一样，但写的是最响的那一刻落在第几拍，起点由引擎按 attack() 往前推。新片都用它：
  撕纸、甩动、升调这类音效开头很轻，按起点写会比画面晚
- duck：每个音效响的那一下，配乐让开多少分贝，默认 0
结果写成 production.json 里 mix.file 指的文件。输入和代码不变时，合成结果逐位相同。"""
import json
import math
import subprocess
import zlib

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

R = 44100
FX = .4   # 合成时音效统一乘的倍数
TRIAD = {'min': (0, 3, 7), 'maj': (0, 4, 7), 'sus': (0, 5, 7)}


def T(d):
    return np.arange(int(R * d)) / R


def filt(x, f, kind='low', order=2):
    return sosfilt(butter(order, np.asarray(f) / (R / 2), kind, output='sos'), x, axis=0)


def saw(f, t, n=24, ph=0.):
    top = min(n, int(9000 / f))
    return sum(np.sin(2 * np.pi * f * k * t + ph * k) / k for k in range(1, top + 1)) * .6


# ---------- 乐器 ----------

def kick(rng):
    t = T(.38)
    return np.sin(2 * np.pi * (48 * t + 3.4 * (1 - np.exp(-t * 38)))) * np.exp(-t * 10) + .08 * filt(rng.normal(size=len(t)), 3500) * np.exp(-t * 220)


def snare(rng):
    """刷子加拍手，不要硬响。"""
    t = T(.3)
    x = filt(rng.normal(size=len(t)), (700, 6000), 'band') * np.exp(-t * 19) * np.minimum(1, t * 300)
    return .42 * x + .3 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 26)


def hat(rng, d=.04):
    t = T(d * 3)
    return filt(rng.normal(size=len(t)), (6000, 12000), 'band') * np.exp(-t / d * 1.8) * np.minimum(1, t * 800) * .4


def piano(f, d, v=.7):
    """加法合成的毡音钢琴：泛音略微不谐、双弦微失谐、先快后慢的衰减，弹得越轻越暗。"""
    t = T(d + .35)
    x = np.zeros((len(t), 2))
    for k in range(1, 15):
        g = f * k * math.sqrt(1 + .00035 * k * k)
        if g > 9000:
            break
        a = k ** -1.15 * math.exp(-(k - 1) * (.62 - .42 * v)) * abs(math.sin(math.pi * k / 7.6) + .12)
        s = (.9 + .42 * k) * (f / 260) ** .45
        e = .62 * np.exp(-t * s * 2.6) + .38 * np.exp(-t * s * .55)
        for c, det in ((0, -.00035), (1, .00045)):
            x[:, c] += a * e * np.sin(2 * np.pi * g * (1 + det) * t + k * c * .3)
    knock = filt(np.random.default_rng(3).normal(size=len(t)), (180, 1400), 'band') * np.exp(-t * 70) * .05 * v
    off = np.where(t < d, 1, np.exp(-(t - d) * 14))
    return (x + knock[:, None]) * (np.minimum(1, t * 350) * off)[:, None]


def marimba(f, d, v=.7):
    t = T(.95)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 6.5 * (f / 440) ** .5) + .3 * v * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 22) \
        + .1 * v * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 60)
    return np.c_[x, x] * np.minimum(1, t * 700)[:, None]


def pluck(f, d, v=.7):
    """拨弦（古筝、琵琶一类）：一小段噪声在弦里来回反射，越传越暗；起音带一点往上滑。"""
    n = int(R * (d + 1.1))
    p = R / f
    m = int(p - .5)
    c = (1 - (p - .5 - m)) / (1 + (p - .5 - m))  # 全通滤波补足不满一个采样的弦长，音才准
    x = np.zeros(n)
    x[:m] = filt(np.random.default_rng(int(f)).uniform(-1, 1, m), min(9000, 1800 + 7000 * v))
    x[:m] -= x[:m].mean()
    # y[i] = x[i] + 衰减 × 半采样平均 × 全通(y[i-m])
    g = .5 * 10 ** (-3 * p / R / (2.6 * (260 / f) ** .5))
    a = np.zeros(m + 3)
    a[0], a[1] = 1, c
    a[m:m + 3] -= g * np.array([c, 1 + c, 1])
    from scipy.signal import lfilter
    y = lfilter([1, c], a, x)
    t = np.arange(n) / R
    y = y / (np.abs(y).max() + 1e-9) * np.minimum(1, (t[-1] - t) * 6)
    return np.c_[y, np.r_[np.zeros(18), y[:-18]]] * .8


def flute(f, d, v=.7):
    """箫：几乎只有基音，慢起，气声跟着音走，后半段才起颤音。"""
    t = T(d + .18)
    vib = .005 * np.clip((t - .25) * 2.5, 0, 1) * np.sin(2 * np.pi * 5.1 * t)
    ph = 2 * np.pi * np.cumsum(f * (1 + vib - .012 * np.exp(-t * 26))) / R
    air = filt(np.random.default_rng(int(f)).normal(size=len(t)), (f * .8, min(f * 3.2, 12000)), 'band')
    x = np.sin(ph) + .2 * np.sin(2 * ph) + .09 * np.sin(3 * ph) + air * (.05 + .22 * np.exp(-t * 16))
    x *= np.minimum(1, t / .07) * np.where(t < d, 1, np.maximum(0, 1 - (t - d) / .18)) * (.86 + .14 * v)
    return np.c_[x, x] * .55


def drum(rng):
    """大鼓：低而松，带一下鼓皮声。"""
    t = T(1.1)
    x = np.sin(2 * np.pi * (58 * t + 2.6 * (1 - np.exp(-t * 26)))) * np.exp(-t * 4.6) + .35 * np.sin(2 * np.pi * 93 * t) * np.exp(-t * 9)
    return np.tanh(1.3 * x + .3 * filt(rng.normal(size=len(t)), 1500) * np.exp(-t * 60))


def bass(f, d):
    """圆润的指弹贝斯：基音为主，少量泛音。"""
    t = T(d + .06)
    x = np.sin(2 * np.pi * f * t) + (.42 * np.sin(4 * np.pi * f * t) + .16 * np.sin(6 * np.pi * f * t)) * np.exp(-t * 7)
    return np.tanh(1.25 * x) * np.minimum(1, t * 160) * np.exp(-1.1 * t) * np.minimum(1, (t[-1] - t) * 18)


def bell(f, d=2.2):
    t = T(d)
    return sum(a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * s) for k, a, s in ((1, 1, 2), (2.01, .5, 3.2), (3.03, .3, 5), (5.4, .16, 9))) * np.minimum(1, t * 600)


def strings(fs, d, rng):
    """铺底的弦乐：每个音三把琴微失谐、慢起慢收，高频压掉。"""
    t = T(d + .5)
    out = np.zeros((len(t), 2))
    for f in fs:
        for k, det in enumerate((-.0035, .0004, .0038)):
            vib = .0016 * np.sin(2 * np.pi * (4.7 + .4 * k) * t + rng.uniform(0, 6)) / (2 * np.pi * 4.9)
            ph = 2 * np.pi * f * (1 + det) * (t + vib) + rng.uniform(0, 6)
            x = sum(np.sin(n * ph) / n ** 1.35 for n in range(1, 8))
            out[:, 0] += x * (1 - .3 * k)
            out[:, 1] += x * (.4 + .3 * k)
    env = np.minimum(1, t / .45) * np.minimum(1, (t[-1] - t) / .5)
    return filt(out, 1900) * env[:, None] * .1


# ---------- 音效 ----------

def sweep(rng, d, f0, f1, shape):
    """噪声扫频：分段带通，交叉叠加。"""
    n = int(R * d)
    x = rng.normal(size=n + 2048)
    out = np.zeros(n + 2048)
    w = np.hanning(2048)
    for j in range(0, n, 1024):
        u = j / n
        f = f0 * (f1 / f0) ** u
        spec = np.fft.rfft(x[j:j + 2048] * w)
        q = np.fft.rfftfreq(2048, 1 / R)
        spec *= np.exp(-.5 * (np.log2(np.maximum(q, 1) / f) / .55) ** 2)
        out[j:j + 2048] += np.fft.irfft(spec)
    t = np.linspace(0, 1, n)
    return out[:n] * shape(t) * 1.3


def boom(rng):
    t = T(1.9)
    low = np.sin(2 * np.pi * (34 * t + 7 * (1 - np.exp(-t * 11)))) * np.exp(-t * 2.6)
    hit = filt(rng.normal(size=len(t)), 2600) * np.exp(-t * 15)
    return np.tanh(1.5 * low + .8 * hit)


def caw(rng):
    out = np.zeros(int(R * .9))
    for s in (0, .42):
        t = T(.3)
        f = 620 * (1 + .25 * np.sin(np.pi * t / .3)) * (1 + .03 * np.sin(2 * np.pi * 47 * t))
        x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / R)) * (.6 + .4 * np.sin(2 * np.pi * 71 * t)) + .5 * rng.normal(size=len(t))
        x = filt(x, (1100, 2900), 'band') * np.sin(np.pi * t / .3) ** .6
        j = int(s * R)
        out[j:j + len(t)] += x
    return out * .6


def shimmer(rng, up=True):
    out = np.zeros(int(R * 2.4))
    for k in range(16):
        f = 1174.7 * 2 ** (rng.choice([0, 3, 5, 7, 10, 12, 15, 17]) / 12)
        b = bell(f, 1.2) * (.3 + .7 * k / 16 if up else 1 - .6 * k / 16)
        j = int(R * k * .045)
        out[j:j + len(b)] += b * .16
    return out


def tear(rng):
    d = .95
    t = T(d)
    x = filt(rng.normal(size=len(t)), (1400, 7800), 'band')
    grain = np.repeat(rng.uniform(0, 1, len(t) // 190 + 1) ** 2.4, 190)[:len(t)]
    return x * grain * np.minimum(1, t * 6) * np.minimum(1, (d - t) * 9) * 2.2


def blip(f0, f1, d):
    t = T(d)
    f = f0 * (f1 / f0) ** (t / d)
    return np.sin(2 * np.pi * np.cumsum(f) / R) * np.minimum(1, t * 400) * np.exp(-4.5 * t / d)


def tone_gate(f, d, rng):
    t = T(d)
    return (np.sin(2 * np.pi * f * t) * (np.sin(2 * np.pi * 4.4 * t) > 0) * .5 + .02 * rng.normal(size=len(t))) * np.minimum(1, t * 20) * np.minimum(1, (d - t) * 8)


def crowd(rng, d, rate, bright=1.):
    """一大群人走路：每秒几十下轻重不一的脚步，落得不齐，夹着甲片磕碰。"""
    n = len(T(d)); x = np.zeros(n + R)
    for t in np.sort(rng.uniform(0, d - .1, int(d * rate * 2))):
        g, j = rng.uniform(.25, 1), int(t * R); y = filt(rng.normal(size=len(T(.13))), (110, 1100 * bright), 'band') * np.exp(-T(.13) * 38) * g
        x[j:j + len(y)] += y
        if rng.uniform() < .3:
            c = filt(rng.normal(size=len(T(.05))), (2300, 6000), 'band') * np.exp(-T(.05) * 90) * g * .35; x[j:j + len(c)] += c
    return x[:n] * np.sin(np.pi * T(d) / d) ** .35 * 1.3


def volley(rng):
    """一轮箭：几十张弩先后松弦，箭从头顶刷过去，钉进土里和甲上。"""
    n = len(T(1.5)); x = np.zeros(n + R)
    for t in rng.exponential(.055, 34):
        y = blip(rng.uniform(210, 330), rng.uniform(110, 170), .12) * .30 + filt(rng.normal(size=len(T(.12))), (900, 4500), 'band') * np.exp(-T(.12) * 70) * .8; j = int(min(t, .4) * R); x[j:j + len(y)] += y * rng.uniform(.3, 1)
    for t in rng.uniform(.08, .5, 16): y = sweep(rng, .30, 5200, 1300, lambda u: np.sin(np.pi * u) ** 2) * rng.uniform(.2, .6); j = int(t * R); x[j:j + len(y)] += y
    for t in rng.uniform(.32, .95, 26): y = filt(rng.normal(size=len(T(.10))), (140, 1700), 'band') * np.exp(-T(.10) * 55) * rng.uniform(.4, 1.2); j = int(t * R); x[j:j + len(y)] += y
    return x[:n] * .8


# ---------- 环境声里的人 ----------
VOWELS = ((730, 1090, 2440), (570, 840, 2410), (530, 1840, 2480), (400, 2000, 2550), (640, 1190, 2390), (440, 1020, 2240))


def syllable(rng, f0, d, vowel, bend=0., rough=.0):
    """一个音节：声带的锯齿波过三个共振峰。听得出是人在喊，听不出在说什么。"""
    t = T(d)
    f = f0 * (1 + bend * (t / d - .3) - .08 * (t / d) ** 2) * (1 + .012 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 6)))
    ph = np.cumsum(f) / R + rng.uniform()
    x = filt(2 * (ph % 1) - 1 + rough * rng.normal(size=len(t)), 5200)
    y = sum(filt(x, (c * .88, c * 1.13), 'band', 1) * a for c, a in zip(vowel, (1., .75, .4)))
    y[:int(R * .018)] += filt(rng.normal(size=int(R * .018)), (1800, 6000), 'band') * rng.uniform(0, .5)   # 辅音
    return y * np.minimum(1, t / .025) * np.minimum(1, (d - t) / .05)


def babble(rng, d, people, low, high, pace, shout=0., far=3200):
    """一群人各说各的。pace 每秒几个音节；shout 越大越是扯着嗓子喊。"""
    out = np.zeros(len(T(d)) + R)
    for _ in range(people):
        base, t, g = rng.uniform(low, high), rng.uniform(-.3, .5), rng.uniform(.35, 1)
        while t < d:
            if rng.uniform() < .16:
                t += rng.uniform(.2, .9)      # 换气
            n = rng.uniform(.6, 1.5) / pace * (1 + shout * rng.uniform(0, 1.6))
            if t >= 0:
                y = syllable(rng, base * rng.uniform(.85, 1.25 + .35 * shout), n, VOWELS[rng.integers(6)], rng.uniform(-.2, .25), .15 + .5 * shout)
                i = int(t * R)
                y = y[:len(out) - i]
                out[i:i + len(y)] += y * g
            t += n * rng.uniform(.85, 1.15)
    x = filt(out[:len(T(d))], far)
    room = sum(np.r_[np.zeros(k), x[:-k]] * a for k, a in ((1370, .4), (2690, .3), (4410, .2), (7010, .12)))   # 街道的回声
    x = x + room
    t = T(d)
    return x / np.percentile(np.abs(x), 99.5) * .5 * np.minimum(1, t / .35) * np.minimum(1, (d - t) / .8)


def chant(rng, d=4.2, beat=.42):
    """一群人齐声喊口号：三个字一停。"""
    out = np.zeros(len(T(d)) + R)
    who = [(rng.uniform(170, 330), rng.uniform(.4, 1)) for _ in range(16)]
    for k in range(int(d / beat)):
        if k % 4 == 3:
            continue
        for f, g in who:
            y = syllable(rng, f * (1.0, 1.12, .94)[k % 4], beat * (.7 if k % 4 < 2 else 1.1), VOWELS[(0, 3, 4)[k % 4]], .06, .4) * g
            i = int((k * beat + rng.uniform(0, .05)) * R)
            y = y[:len(out) - i]
            out[i:i + len(y)] += y
    x, t = filt(out[:len(T(d))], 3600), T(d)
    return x / np.percentile(np.abs(x), 99.5) * .5 * np.minimum(1, (d - t) / .6)


def cheer(rng, d=4.2):
    """看台上的欢呼：拖长的喊声，加一层掌声。"""
    t = T(d)
    clap = filt(rng.normal(size=len(t)) * (rng.uniform(size=len(t)) > .9975) * 7, (900, 5000), 'band')
    return np.tanh(babble(rng, d, 26, 190, 420, 1.5, 1., 4200) + .28 * clap * np.sin(np.pi * t / d) ** .5)


def whistle(rng, d=.75):
    """警哨：哨子里的小球把声音打得一颤一颤。"""
    t = T(d)
    a = .55 + .45 * np.sin(2 * np.pi * 31 * t)
    y = np.sin(2 * np.pi * np.cumsum(2850 + 70 * np.sin(2 * np.pi * 31 * t)) / R) + .5 * np.sin(2 * np.pi * np.cumsum(3120 + 70 * np.sin(2 * np.pi * 31 * t)) / R)
    return (y * a + .25 * filt(rng.normal(size=len(t)), (2400, 5000), 'band')) * np.minimum(1, t / .02) * np.minimum(1, (d - t) / .06) * .35


def radio(rng, d=4.):
    """电台：先拧过一段杂音，然后一个人对着话筒喊话，窄带、发破。"""
    t = T(d)
    hiss = filt(rng.normal(size=len(t)), (900, 3600), 'band') * (.10 + .5 * np.exp(-t * 4.5))
    tune = np.sin(2 * np.pi * np.cumsum(700 + 1500 * np.exp(-t * 6)) / R) * .22 * np.exp(-t * 5)
    talk = np.tanh(3.2 * babble(rng, d, 1, 150, 165, 5.2, .25, 3400)) * np.clip((t - .35) / .1, 0, 1)
    return filt(talk * .8 + tune + hiss, (420, 3100), 'band') * np.minimum(1, (d - t) / .3) * .8


def prop_plane(rng, d=4.):
    """活塞式飞机一直在飞：桨叶一下下打空气。"""
    t = T(d)
    f = 88 + 5 * np.sin(2 * np.pi * .35 * t) + rng.uniform(-3, 3)
    ph = np.cumsum(f) / R
    x = sum(np.sin(2 * np.pi * k * ph + k * k) / k ** .8 for k in range(1, 14)) * (.7 + .3 * np.sin(np.pi * ph))
    return np.tanh(filt(x * .5 + rng.normal(size=len(t)) * .25, (70, 1900), 'band')) * np.minimum(1, t / .6) * np.minimum(1, (d - t) / .9) * .6


def engine_idle(rng, d=4.):
    """老公交车的柴油机，突突地拖着走。"""
    t = T(d)
    ph = np.cumsum(23 + 7 * np.clip(t / d, 0, 1) + 1.2 * np.sin(2 * np.pi * .8 * t)) / R
    knock = np.exp(-(ph % 1) * 9) * (1 + .4 * np.sin(np.pi * np.floor(ph)))
    return np.tanh(filt(knock * rng.normal(size=len(t)) * 1.6 + knock * .8, (55, 1400), 'band') * 1.5) * np.minimum(1, t / .4) * np.minimum(1, (d - t) / .8) * .6


def crackers(rng, d=3.4):
    """一挂鞭炮。"""
    out, t = np.zeros(len(T(d))), .0
    while t < d - .2:
        y = np.exp(-T(.09) * rng.uniform(45, 90)) * filt(rng.normal(size=len(T(.09))), (300, 7500), 'band') * rng.uniform(.5, 1.3)
        i = int(t * R)
        out[i:i + len(y)] += y[:len(out) - i]
        t += rng.uniform(.05, .22)
    return np.tanh(out * 1.6 + .25 * np.r_[np.zeros(3300), out[:-3300]])


SFX = {
    'street': lambda r: babble(r, 5., 18, 105, 260, 3.6, .35), 'riot': lambda r: babble(r, 5., 26, 120, 330, 2.6, .9, 4200), 'quarrel': lambda r: babble(r, 5., 3, 95, 165, 4.6, .35, 2600),
    'murmur': lambda r: babble(r, 5., 9, 90, 170, 4., 0., 1700), 'chant': chant, 'cheer': cheer, 'whistle': whistle, 'radio': radio, 'props': prop_plane, 'motor': engine_idle, 'crackers': crackers,
    'boom': boom,
    'kick': kick,
    'whoosh': lambda r: sweep(r, .55, 300, 3800, lambda t: np.sin(np.pi * t ** .7) ** 2),
    'swish': lambda r: sweep(r, .26, 900, 5200, lambda t: np.sin(np.pi * t) ** 2) * .9,
    'fly': lambda r: sweep(r, 1.1, 2600, 320, lambda t: np.sin(np.pi * t ** .5) ** 2),
    'riser': lambda r: sweep(r, 1.5, 300, 7000, lambda t: t ** 2.4) + .012 * blip(110, 880, 1.5) * np.exp(5 * T(1.5)),
    'flip': lambda r: filt(r.normal(size=len(T(.07))), (1800, 8200), 'band') * np.exp(-T(.07) * 55) * 1.4,
    'tick': lambda r: blip(2100, 1500, .05) + .3 * r.normal(size=len(T(.05))) * np.exp(-T(.05) * 300),
    'pop': lambda r: blip(420, 1150, .13),
    'send': lambda r: np.r_[blip(620, 930, .1), blip(930, 1400, .22)],
    'ding': lambda r: bell(1318.5, 1.4) * .6 + np.pad(bell(1760, 1.4), (int(R * .09), 0))[:int(R * 1.4)] * .6,
    'buzz': lambda r: filt(saw(152, T(.34), 12) * (np.sin(2 * np.pi * 27 * T(.34)) > -.4), 1400) * np.minimum(1, (.34 - T(.34)) * 40) * .7,
    'click': lambda r: np.exp(-T(.06) * 120) * r.normal(size=len(T(.06))) * .8 + blip(1500, 700, .06) * .4,
    'scratch': lambda r: filt(r.normal(size=len(T(.3))), (1900, 6500), 'band') * np.sin(np.pi * T(.3) / .3) * (.6 + .4 * np.sin(2 * np.pi * 34 * T(.3))),
    'caw': caw,
    'shimmer': shimmer,
    'tear': tear,
    'thud': lambda r: np.tanh(1.4 * (np.sin(2 * np.pi * (72 * T(.3) + 2.2 * (1 - np.exp(-T(.3) * 40)))) * np.exp(-T(.3) * 15) + .35 * filt(r.normal(size=len(T(.3))), 900) * np.exp(-T(.3) * 45))),
    'step': lambda r: filt(r.normal(size=len(T(.12))), (160, 1500), 'band') * np.exp(-T(.12) * 42) * 2,
    'shatter': lambda r: filt(r.normal(size=len(T(.6))), 3400, 'high') * np.exp(-T(.6) * 8) * (np.repeat(r.uniform(0, 1, 400) ** 3, 80)[:len(T(.6))]) * 2.2,
    'alarm': lambda r: tone_gate(466, 2.1, r) * .6,
    'drag': lambda r: filt(r.normal(size=len(T(.8))), (90, 620), 'band') * np.sin(np.pi * T(.8) / .8) ** 1.5 * (.7 + .3 * np.sin(2 * np.pi * 13 * T(.8))) * 1.6,
    'train': lambda r: filt(r.normal(size=len(T(1.6))), (60, 420), 'band') * np.sin(np.pi * T(1.6) / 1.6) ** .6 * 1.5,
    'lift': lambda r: (np.sin(2 * np.pi * np.cumsum(150 + 70 * T(1.05)) / R) * .4 + filt(r.normal(size=len(T(1.05))), (200, 700), 'band') * .4) * np.sin(np.pi * T(1.05) / 1.05) ** .5,
    'leaves': lambda r: filt(r.normal(size=len(T(2.2))), (2400, 7000), 'band') * np.sin(np.pi * T(2.2) / 2.2) ** 2 * (.5 + .5 * np.sin(2 * np.pi * 1.3 * T(2.2)) ** 2) * .7,
    'rain': lambda r: filt(r.normal(size=len(T(6.))), (900, 9000), 'band') * .5 + filt(r.normal(size=len(T(6.))) * (r.uniform(size=len(T(6.))) > .9985) * 9, (1500, 6000), 'band'),
    'wind': lambda r: filt(r.normal(size=len(T(6.))), (170, 950), 'band') * (.55 + .45 * np.sin(2 * np.pi * T(6.) / 3) * np.sin(2 * np.pi * T(6.) / 2)) * 1.5,
    'march': lambda r: crowd(r, 4.2, 9), 'dash': lambda r: crowd(r, 4.2, 22, 1.25),
    'fire': lambda r: np.tanh(filt(r.normal(size=len(T(6.))), (120, 700), 'band') * .35 * np.sin(np.pi * T(6.) / 6) ** .4 + filt(r.normal(size=len(T(6.))) * np.convolve(r.uniform(size=len(T(6.))) > .9996, np.exp(-T(.012) * 420), 'same')[:len(T(6.))] * 1.4, (1200, 7000), 'band')),
    'bow': lambda r: (blip(260, 150, .16) * .7 + filt(r.normal(size=len(T(.16))), (700, 4200), 'band') * np.exp(-T(.16) * 60) * 1.5),
    'volley': volley,
    'sword': lambda r: filt(r.normal(size=len(T(.8))), (2600, 9000), 'band') * np.clip(T(.8) / .5, 0, 1) ** 1.5 * np.exp(-np.maximum(0, T(.8) - .5) * 14) * .8 + sum(np.sin(2 * np.pi * f * T(.8)) * a for f, a in ((3120, .10), (4710, .07), (6890, .04))) * np.exp(-np.maximum(0, T(.8) - .5) * 7) * (T(.8) > .42),
    'heart': lambda r: np.r_[kick(r)[:int(R * .16)] * .8, kick(r)[:int(R * .3)] * .6],
    'boing': lambda r: np.sin(2 * np.pi * np.cumsum(175 * (1 + .65 * np.exp(-T(.48) * 5) * np.sin(2 * np.pi * 13 * T(.48)) + .45 * T(.48) / .48)) / R) * np.minimum(1, T(.48) * 180) * np.exp(-T(.48) * 5.2) * .75,
    'zap': lambda r: (filt(r.normal(size=len(T(.36))) * (np.sin(2 * np.pi * 68 * T(.36)) > -.1), (1600, 8800), 'band') * 1.4 + saw(290, T(.36), 14) * .32 * (np.sin(2 * np.pi * 55 * T(.36)) > 0)) * np.minimum(1, T(.36) * 260) * np.exp(-T(.36) * 7.5),
    'bubble': lambda r: np.r_[blip(360, 880, .09), np.zeros(int(R * .03)), blip(440, 1080, .1), np.zeros(int(R * .03)), blip(520, 1280, .12)] * .7,
}


# 这些不找最响处：几个音连着响的，和持续一阵的，动作都对着开头
FROM_START = {'send', 'ding', 'heart', 'shimmer', 'alarm', 'drag', 'train', 'lift', 'leaves', 'caw', 'buzz', 'rain', 'wind', 'march', 'dash', 'fire', 'volley', 'sword', 'street', 'riot', 'quarrel', 'murmur', 'chant', 'cheer', 'whistle', 'radio', 'props', 'motor', 'crackers', 'boing', 'zap', 'bubble'}


def effect(name, beat):
    """每个音效用自己的随机数，增删一个不影响别的。"""
    return SFX[name](np.random.default_rng(zlib.crc32(f'{beat}{name}'.encode())))


def attack(name, x):
    """音效从开头到最响的那一刻有多少个采样，按 10 毫秒的平均响度找。"""
    if name in FROM_START:
        return 0
    n = R // 100
    level = np.convolve(np.asarray(x) ** 2, np.ones(n), 'valid')
    k = int(level.argmax())
    return k + n // 2 if k else 0


def placed(cfg):
    """全部音效：[(名称, 起点采样, 最响处采样, 波形, 音量, 声像, 怎么写的)]。"""
    out = []
    for how in ('cues', 'hits'):
        for beat, name, gain, *pan in cfg.get(how, []):
            x = effect(name, beat)
            j, lag = round(beat * 60 / cfg['bpm'] * R), attack(name, x)
            if how == 'hits':
                j -= lag
            out.append((name, j, j + lag, x, gain, pan[0] if pan else 0, how))
    return out


LEAD = {'piano': piano, 'marimba': marimba, 'pluck': pluck, 'flute': flute}


def room(x, seed=5):
    """混响：先空 22 毫秒，再慢慢衰减，越往后越暗。"""
    r = np.random.default_rng(seed)
    t = T(2.4)
    ir = r.normal(size=(len(t), 2))
    ir = filt(ir, 6000) * np.exp(-t * 6)[:, None] + filt(ir, 2200) * np.exp(-t * 2.5)[:, None]
    ir = np.pad(filt(ir, 240, 'high'), ((int(.022 * R), 0), (0, 0)))
    ir /= np.sqrt((ir ** 2).sum(0))
    return np.c_[fftconvolve(x[:, 0], ir[:, 0]), fftconvolve(x[:, 1], ir[:, 1])][:len(x)]


def dip(n, hits, db):
    """每个音效最响处前后，歌的音量：提前 15 毫秒让开，保持 60 毫秒，再用 180 毫秒回来。"""
    down = np.zeros(n)
    pre, hold, back = (round(s * R) for s in (.015, .06, .18))
    shape = np.r_[np.linspace(0, 1, pre), np.ones(hold), np.linspace(1, 0, back)]
    for _, _, peak, *_ in hits:
        a, z = max(0, peak - pre), min(n, peak - pre + len(shape))
        if a < z:
            down[a:z] = np.maximum(down[a:z], shape[a - peak + pre:z - peak + pre])
    return 10 ** (-db * down / 20)


def stage(cfg, items=()):
    """音效和配乐叠在一起，还没收尾、没统一音量。写了 duck 的，配乐在 items 响的时候让开（不写 items 就是 cfg 自己的音效）。"""
    B = 60 / cfg['bpm']
    n = round(cfg['beats'] * B * R)
    dry, drums, wet = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    rng = np.random.default_rng(cfg.get('seed', 1))
    key = cfg.get('key', 73.42)
    swing = cfg.get('swing', 0)
    lead = LEAD[cfg.get('lead', 'piano')]
    duck = np.ones(n)
    notes = {}

    def put(buf, beat, x, g=1., pan=0., send=0.):
        j = round((beat + (swing / 6 if abs(beat * 2 % 2 - 1) < 1e-6 else 0)) * B * R)
        if x.ndim == 1:
            x = np.c_[x, x]
        x = x * [math.cos((pan + 1) * math.pi / 4) * 1.414, math.sin((pan + 1) * math.pi / 4) * 1.414]
        m = min(len(x), n - j)
        if m > 0 and j >= 0:
            buf[j:j + m] += x[:m] * g
            if send:
                wet[j:j + m] += x[:m] * g * send

    def note(play, semi, beats, v):
        k = play, semi, beats, v
        if k not in notes:
            notes[k] = play(key * 2 ** (semi / 12), beats * B, v)
        return notes[k]

    def playing(beat):
        for a in cfg['layers']:
            if a['at'] - 1e-6 <= beat < a['to'] - 1e-6:
                return a['play'], a.get('gain', 1)
        return (), 0

    parts = cfg['parts']
    for p, part in enumerate(parts):
        stop = parts[p + 1]['at'] if p + 1 < len(parts) else cfg['beats']
        ch, tune = part['chords'], part.get('tune', [])
        bar, low = 0, None
        while part['at'] + 4 * bar < stop:
            at = part['at'] + 4 * bar
            root, kind = ch[bar % len(ch)]
            # 和弦的三个音挪到最靠近中音区的位置，换和弦时手不乱跳
            mid = sorted((root + k) % 12 + 12 + (12 if (root + k) % 12 < 3 else 0) for k in TRIAD[kind])
            low = root if root >= -5 else root + 12
            for q in range(16):
                b = at + q / 4
                if b >= stop:
                    break
                play, G = playing(b)
                left = min(4 - q / 4, stop - b)
                if 'pad' in play and (q == 0 or 'pad' not in playing(b - .25)[0]):
                    put(dry, b, strings([key * 2 ** (k / 12) for k in mid], left * B, rng), .32 * G, send=.5)
                if 'keys' in play and q in (0, 6, 12):  # 3-3-2 的切分，带着走
                    for i, k in enumerate(mid):
                        put(dry, b + .012 * i, note(piano, k, 1.4, .5 if q else .62), (.17 if q else .21) * G, -.22, .3)
                if 'arp' in play and q % 2 == 0:
                    k = [mid[0], mid[1], mid[2], mid[1] + 12, mid[2], mid[1], mid[0] + 12, mid[1]][q // 2]
                    put(dry, b, note(lead, k + 12, .5, .35), (.26 if q % 4 == 0 else .2) * G, .35, .4)
                if 'bass' in play and q in (0, 6, 8, 14):
                    put(dry, b, bass(key * 2 ** (low / 12 + (1 if q == 14 else 0)), (1.3 if q in (0, 8) else .45) * B), (.31 if q in (0, 8) else .21) * G)
                if 'sub' in play and q == 0:
                    put(dry, b, bass(key * 2 ** (low / 12), left * B), .34 * G)
                if 'kick' in play and q % 4 == 0 or 'half' in play and q in (0, 10):
                    put(drums, b, kick(rng), .5 * G)
                    j = round(b * B * R)
                    e = (1 - .32 * np.exp(-T(.26) * 14))[:max(0, n - j)]
                    duck[j:j + len(e)] = np.minimum(duck[j:j + len(e)], e)
                if 'drum' in play and q in (0, 6, 8, 14, 15):
                    put(drums, b, drum(rng), (.62 if q == 0 else .42 if q == 8 else .26) * G, -.05, .35)
                if 'snare' in play and q in (4, 12) or 'half' in play and q == 8:
                    put(drums, b, snare(rng), .5 * G, .04, .25)
                if 'hat' in play and q % 2 == 0:
                    put(drums, b, hat(rng, .09 if q == 14 else .035), (.2 if q % 4 == 2 else .1) * G, .25, .05)
            loop = at - 4 * (bar % len(ch))
            for k, semi, d in tune:
                b = loop + k
                if at <= b < min(at + 4, stop):
                    play, G = playing(b)
                    if 'lead' in play:
                        v = .8 if k % 1 == 0 else .66
                        put(dry, b, note(lead, semi + 24, d, v), .42 * G, .08, .4)
                        if 'high' in play:
                            put(dry, b, note(lead, semi + 36, d, .5), .13 * G, -.2, .5)
            bar += 1
    mine = placed(cfg)
    if cfg.get('duck'):
        g = dip(n, items or mine, cfg['duck'])[:, None]
        dry, drums, wet = dry * g, drums * g, wet * g
    for _, j, _, x, gain, pan, _ in mine:
        if j < 0:  # 片头第一下的铺垫放不下，从中间开始
            x, j = x[-j:], 0
        m = min(len(x), n - j)
        if m <= 0:
            continue
        a = (pan + 1) * math.pi / 4
        y = x[:m, None] * [math.cos(a) * 1.414, math.sin(a) * 1.414] * FX * gain
        drums[j:j + m] += y
        wet[j:j + m] += y * .25
    out = dry * duck[:, None] + drums + .55 * room(wet)
    for a, b in cfg.get('silence', []):
        i, j = round(a * B * R), round(b * B * R)
        e = np.ones(n)
        e[i:j] = 0
        k = int(.03 * R)
        e[i - k:i] = np.linspace(1, 0, k)
        out *= e[:, None]
    return out


def render(cfg):
    out = stage(cfg)
    tail = round(cfg.get('fade', 2) * 60 / cfg['bpm'] * R)
    out[-tail:] *= np.linspace(1, 0, tail)[:, None] ** 1.5
    out = filt(out, 28, 'high')
    out = np.tanh(out * cfg.get('drive', 1.1))
    return out / np.abs(out).max() * cfg.get('peak', .7)


def build(prod):
    mix = prod.meta['mix']
    cfg = json.loads(prod.file(mix.get('score', '混音.json')).read_text())['score']
    return write(render(cfg), prod.file(mix['file']))


def write(x, dst, gain=1.):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(R), '-ac', '2', '-i', '-', '-c:a', 'aac', '-b:a', '192k', str(dst)],
                   input=(np.clip(x * gain, -1, 1) * 32767).astype('<i2').tobytes(), check=True)
    return dst
