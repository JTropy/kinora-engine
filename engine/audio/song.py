"""用现成的歌当配乐：从歌里截几段接起来，需要的话再点缀几个音效。

混音文件写 {"asset": "MU020", "song": {...}}，歌和它的 节拍.json 都在资产目录里（先跑 music hear MU020）：
- take：[[从第几拍, 到第几拍], …]，歌的拍号，几段首尾相接，每段要是整数拍。片子的第 0 拍就是第一段的开头，之后连着数。
  后面的段可以写第三项：和上一段在拍点前交叉淡化几秒。刀口别落在鼓点回来、换乐句的地方，前一句的余音会被切断；
  让歌自己走过去，挪到两边旋律和鼓点都一样的拍上，再写 .2 左右慢慢换过去。
- fade：片尾几秒渐弱，默认 1.5。
- peak：峰值压到多高，默认 .8。音效又密又脆的，压缩成片后真峰值会冒上去，写 .65 左右。
- ring：[片子的第几拍, 多少]，可省。从那一拍起给歌加混响余音，用在最后的收束和弦上：歌自己收得太干时，让它慢慢散掉。
- swell：[片子的第几拍, 几秒, 多少]，可省。安静段突然进鼓点像硬切时用：把那一拍的声音化成余音再倒放，
  在它前面由弱到强地引进来，到那一拍正好收住。
- hits、cues：和 score 段的写法一样，拍号用片子的拍。
- duck：每个音效响的那一下，歌让开多少分贝，默认 0。歌很满、很响时，不让一让音效会被盖住；质检“声音体检”会报哪几个听不见。
改了混音文件，下次出片会自动重新合成，不会拿旧声音配新拍点。
production.json 的 bpm 写歌的速度；速度会飘的歌，每一拍的时刻按 节拍.json 走，不按等距算。
"""
import hashlib
import json
import subprocess as sp

import numpy as np

from engine import assets
from engine.audio import listen, loudness, score

R = score.R
LEVEL = -15      # 歌先调到这个响度，再加音效
FX = .3          # 合成时音效统一乘的倍数
SEAM = .015      # 接缝在拍点前这么久交叉淡化，不切掉起音


def beats_of(aid):
    p = assets.ASSETS / aid / '节拍.json'
    if not p.is_file():
        raise FileNotFoundError(f'{aid} 还没听过，先跑 music hear {aid}')
    return json.loads(p.read_text())


def grid(cfg):
    """(片子每一拍的秒数, 各段在歌里的起止秒数)。"""
    b = np.array(beats_of(cfg['asset'])['beats'])
    out, spans, now = [], [], 0.
    for a, z, *_ in cfg['song']['take']:
        if not 0 <= a < z < len(b):
            raise ValueError(f"{cfg['asset']} 只有第 0 到 {len(b) - 1} 拍，截不出 {a} 到 {z}")
        if abs(z - a - round(z - a)) > 1e-6:
            raise ValueError(f'每段要截整数拍，{a} 到 {z} 不是')
        edge = np.interp([a, z], np.arange(len(b)), b)
        k = np.arange(round(z - a))
        out += list(np.interp(a + k, np.arange(len(b)), b) - edge[0] + now)
        spans.append(tuple(edge))
        now += edge[1] - edge[0]
    return np.array(out + [now]), spans


def when(times, beat):
    """第几拍（可以是小数）在片子的几秒；超出末尾的按最后一拍的间隔往后推。"""
    n = len(times) - 1
    return float(times[-1] + (beat - n) * (times[-1] - times[-2]) if beat > n else np.interp(beat, np.arange(n + 1), times))


def beat_at(times, now):
    """when 的反过来：片子的第几秒是第几拍。"""
    n = len(times) - 1
    return float(n + (now - times[-1]) / (times[-1] - times[-2]) if now > times[-1] else np.interp(now, times, np.arange(n + 1)))


def placed(cfg, times=None):
    """全部音效，格式同 score.placed。"""
    times = grid(cfg)[0] if times is None else times
    out = []
    for how in ('cues', 'hits'):
        for beat, name, gain, *pan in cfg['song'].get(how, []):
            x = score.effect(name, beat)
            j, lag = round(when(times, beat) * R), score.attack(name, x)
            j -= lag if how == 'hits' else 0
            out.append((name, j, j + lag, x, gain, pan[0] if pan else 0, how))
    return out


def splice(x, spans, seams=None):
    """seams 是每段开头的淡化秒数，不写就用 SEAM。"""
    parts = []
    for k, (a, z) in enumerate(spans):
        i, j = round(a * R), round(z * R)
        pre = round((seams[k] if seams else SEAM) * R)
        parts.append((x[max(0, i - pre):j], i - max(0, i - pre)))
    out = parts[0][0][parts[0][1]:].copy()
    pre = round(SEAM * R)
    out[:pre] *= np.linspace(0, 1, pre)[:, None] ** .5
    for part, lead in parts[1:]:
        if lead:
            u = np.linspace(0, 1, lead)[:, None]
            old, new, c, w = out[-lead:], part[:lead], np.cos(u * np.pi / 2), np.sin(u * np.pi / 2)
            mixed = old * c + new * w
            if lead > round(SEAM * R):      # 两边越像，叠起来越响，按相似程度压回去
                like = max(0, float((old * new).sum() / (np.sqrt((old ** 2).sum() * (new ** 2).sum()) + 1e-12)))
                mixed /= np.sqrt(1 + 2 * like * c * w)
            out[-lead:] = mixed
        out = np.r_[out, part[lead:]]
    return out


def render(cfg, seconds=None):
    """seconds 是片长：歌截到片长再渐弱。"""
    a = assets.usable(cfg['asset'])
    if not a.get('file'):
        raise ValueError(f"{a['id']}“{a['name']}”没有存文件，只能在发布平台上配，不能混进成片")
    times, spans = grid(cfg)
    y = splice(listen.decode(assets.ASSETS / a['id'] / a['file'], R, 2), spans,
               [t[2] if len(t) > 2 else SEAM for t in cfg['song']['take']])
    if seconds:
        y = y[:round(seconds * R)]
    y *= 10 ** ((LEVEL - level(y)) / 20)
    if cfg['song'].get('swell'):
        beat, long, wet = cfg['song']['swell']
        j = round((when(times, beat) - SEAM) * R)
        n = min(round(long * R), j)
        src = np.zeros((n + round(.5 * R), 2))
        got = y[j:j + round(.5 * R)]
        src[:len(got)] = got * np.linspace(1, 0, len(got))[:, None]
        y[j - n:j] += wet * score.room(src)[:n][::-1] * (np.linspace(0, 1, n) ** 1.5)[:, None]
    if cfg['song'].get('ring'):
        beat, wet = cfg['song']['ring']
        j = max(0, round((when(times, beat) - SEAM) * R))
        y[j:] += wet * score.room(y[j:])
    fade = round(min(cfg['song'].get('fade', 1.5) * R, len(y)))
    if fade:
        y[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None]
    hits = placed(cfg, times)
    if cfg['song'].get('duck'):
        y *= score.dip(len(y), hits, cfg['song']['duck'])[:, None]
    for _, j, _, x, gain, pan, _ in hits:
        if j < 0:
            x, j = x[-j:], 0
        m = min(len(x), len(y) - j)
        if m > 0:
            p = (pan + 1) * np.pi / 4
            y[j:j + m] += x[:m, None] * [np.cos(p) * 1.414, np.sin(p) * 1.414] * FX * gain
    return limit(y, cfg['song'].get('peak', .8))


def limit(y, top=.8):
    """只压冒尖的峰值，整体响度不变；整首压低会让鼓点尖的歌比别的轻一大截。"""
    if np.abs(y).max() <= top:
        return y
    raw = sp.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(R), '-ac', '2', '-i', '-', '-af', f'alimiter=limit={top}:attack=2:release=60:level=0:latency=1',
                  '-f', 'f32le', '-'], input=y.astype('<f4').tobytes(), capture_output=True, check=True).stdout
    z = np.zeros_like(y)
    got = np.frombuffer(raw, '<f4').reshape(-1, 2)[:len(y)]
    z[:len(got)] = got
    return z


def level(y):
    log = sp.run(['ffmpeg', '-hide_banner', '-nostats', '-f', 'f32le', '-ar', str(R), '-ac', '2', '-i', '-', '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                 input=y.astype('<f4').tobytes(), capture_output=True, check=True).stderr.decode()
    return loudness.read(log)[0]


# ---------- 两种配乐走同一个口子：自己编的（score 段）和现成的（song 段） ----------

def body(cfg):
    return cfg['song'] if 'song' in cfg else cfg['score']


def compose(cfg, seconds=None):
    """seconds 是片长。截的歌不够长就拒绝，不让片子后半段没声音。"""
    if 'song' not in cfg:
        return score.render(cfg['score'])
    end = grid(cfg)[0][-1]
    if seconds and seconds > end + .05:
        raise ValueError(f"{cfg['asset']} 截的歌只有 {end:.2f} 秒，片子要 {seconds} 秒")
    return render(cfg, seconds)


def effects(cfg):
    """混音文件里的全部音效，格式同 score.placed。"""
    return placed(cfg) if 'song' in cfg else score.placed(cfg['score'])


def bed(cfg, items, seconds=None):
    """(去掉音效的配乐, 合成时音效统一乘的倍数)。items 是音效，写了 duck 的，配乐已经在它们响的时候让开。"""
    bare = {**body(cfg), 'cues': [], 'hits': []}
    if 'song' not in cfg:
        return score.stage(bare, items), score.FX
    y = render({**cfg, 'song': bare}, seconds)
    return y * score.dip(len(y), items, bare.get('duck', 0))[:, None], FX


def bpm(cfg):
    return beats_of(cfg['asset'])['bpm'] if 'song' in cfg else cfg['score']['bpm']


def mark(cfg, seconds):
    """配乐由什么合成的指纹：混音内容、拍点、歌文件、片长。"""
    a = assets.load(cfg['asset'])
    parts = json.dumps([cfg['asset'], cfg['song'], beats_of(cfg['asset']), seconds], sort_keys=True).encode()
    return hashlib.sha256(parts + (assets.ASSETS / a['id'] / a['file']).read_bytes()).hexdigest()


def stamp(prod, cfg):
    p = prod.file(prod.meta['mix']['file'] + '.指纹')
    if 'song' in cfg:
        p.write_text(mark(cfg, prod.duration) + '\n')
    else:
        p.unlink(missing_ok=True)


def fresh(prod):
    """用歌的片子：配乐文件和混音文件对不上就重新合成。"""
    cfg = config(prod)
    if 'song' in cfg:
        p, dst = prod.file(prod.meta['mix']['file'] + '.指纹'), prod.file(prod.meta['mix']['file'])
        if not dst.is_file() or not p.is_file() or p.read_text().strip() != mark(cfg, prod.duration):
            build(prod)


def config(prod):
    """这部片的混音文件；没有的返回空字典。"""
    m = prod.meta.get('mix', {})
    p = prod.file(m.get('score', '混音.json'))
    return json.loads(p.read_text()) if 'file' in m and p.is_file() else {}


def build(prod):
    cfg = config(prod)
    if 'song' in cfg:
        want = bpm(cfg)
        if abs(prod.meta.get('bpm', 0) / want - 1) > .003:
            raise ValueError(f"production.json 的 bpm 要写 {cfg['asset']} 的速度 {want}")
    dst = score.write(compose(cfg, prod.duration), prod.file(prod.meta['mix']['file']))
    stamp(prod, cfg)
    return dst


# ---------- 命令 ----------

def main(action, ref=None):
    if action == 'list':
        for a in assets.all('MU'):
            p = assets.ASSETS / a['id'] / '节拍.json'
            speed = f"{json.loads(p.read_text())['bpm']:g} 拍" if p.is_file() else ''
            print('  '.join(filter(None, [a['id'], a['status'], a['name'], a.get('mood'), speed, '' if a.get('file') or a.get('generator') else '没存文件',
                                           '用过：' + '、'.join(a['used_in']) if a['used_in'] else ''])))
        return 0
    if not ref:
        raise ValueError('要写配乐编号或音频文件')
    known = assets.path(ref).is_file()
    if known and not assets.load(ref).get('file'):
        raise ValueError(f'{ref} 没有存文件，听不了；程序编的配乐，速度就写在混音文件里')
    src = assets.ASSETS / ref / assets.load(ref)['file'] if known else ref
    m = listen.hear(src)
    print(listen.show(m))
    if known:
        (assets.ASSETS / ref / '节拍.json').write_text(json.dumps(m, ensure_ascii=False) + '\n')
        from engine.production import OUT
        (OUT / '配乐库').mkdir(parents=True, exist_ok=True)
        print('带拍点提示音的试听：', listen.click(src, m, OUT / '配乐库' / f'{ref}-拍点.m4a'))
    return 0
