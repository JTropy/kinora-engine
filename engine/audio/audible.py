"""音效听不听得见：在每个音效最响的那一刻，逐个频段和配乐比谁响。

耳朵按频段听声音，所以比总音量没用：低频很满的歌里，一声清脆的“叮”照样听得见。取最突出的那个频段，
音效比配乐高多少分贝，就是它的突出程度。低于 0 的，这一下大概率被盖住。
"""
import numpy as np

from engine.audio import score

R = score.R
BANDS = np.array([60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000])
WIN = round(.06 * R)


def bands(x):
    """一小段声音在各频段的能量。"""
    x = np.asarray(x, float)
    x = x.mean(1) if x.ndim == 2 else x
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / R)
    return np.array([p[(f >= a) & (f < b)].sum() for a, b in zip(BANDS, BANDS[1:])])


def cut(x, mid):
    a = mid - WIN // 2
    seg = np.asarray(x)[max(0, a):max(0, a + WIN)]
    pad = [(max(0, -a), max(0, WIN - max(0, -a) - len(seg)))] + [(0, 0)] * (seg.ndim - 1)
    return np.pad(seg, pad)[:WIN]


def standout(bed, items, scale=.3):
    """[(名称, 最响的那一刻在第几秒, 比配乐突出多少分贝)]。bed 是没有音效的配乐，items 是 placed 的结果，scale 是合成时统一乘的倍数。"""
    out = []
    for name, start, peak, x, gain, *_ in items:
        # 连响的和持续的从头开始找最响处
        lag = max(peak - start, WIN // 2) if peak > start else int(np.convolve(np.asarray(x) ** 2, np.ones(WIN), 'same').argmax())
        fx, song = bands(cut(np.asarray(x) * gain * scale, lag)), bands(cut(bed, start + lag))
        loud = fx > fx.max() * .03           # 只看这个音效真正有声音的频段
        out.append((name, (start + lag) / R, float((10 * np.log10((fx[loud] + 1e-12) / (song[loud] + 1e-9))).max())))
    return out


# 三档：大撞击、一般动作、脚步滴答。(比歌突出多少分贝, 音量下限, 音量上限)
TIERS = {'big': (9, .9, 2.6), 'mid': (6, .5, 2.), 'small': (1, .3, 1.2)}
SHARP = {'click': .9, 'tick': 1., 'shatter': .6}   # 又尖又短的，再响就刺耳、冲破峰值；small 档再打七折


def fit(cfg, marks, seconds=None):
    """按落点上歌有多满，给每个音效定音量。marks 是 [(第几拍, 音效名, 档, 声像)]，返回混音文件里 hits 的写法。
    cfg 是整份混音文件（song 段或 score 段），除了音效别的先写好。"""
    from engine.audio import song
    marks = sorted(marks)
    key = 'song' if 'song' in cfg else 'score'
    items = song.effects({**cfg, key: {**cfg[key], 'cues': [], 'hits': [[b, n, 1., p] for b, n, _, p in marks]}})
    bed, scale = song.bed(cfg, items, seconds)
    out = []
    for (beat, name, tier, pan), (_, _, now) in zip(marks, standout(bed, items, scale)):
        want, low, high = TIERS[tier]
        if name in SHARP:
            high = SHARP[name] * (.7 if tier == 'small' else 1)
        gain = float(np.clip(10 ** ((want - now) / 20), min(low, high), high))
        out.append([beat, name, round(gain, 2)] + ([pan] if pan else []))
    return out


MARKS = '音效.json'


def tidy(cfg):
    """混音文件的写法：段落、分层、音效一项一行，人好读好改。"""
    import json
    one = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
    many = lambda v: isinstance(v, list) and len(v) > 1 and all(isinstance(x, (list, dict)) for x in v)  # noqa: E731
    field = lambda k, v, pad: f'{pad}{one(k)}: ' + ('[\n' + ',\n'.join(f'{pad} {one(x)}' for x in v) + f'\n{pad}]' if many(v) else one(v))  # noqa: E731
    rows = [f' {one(k)}: {{\n' + ',\n'.join(field(a, b, '  ') for a, b in v.items()) + '\n }' if isinstance(v, dict) else field(k, v, ' ')
            for k, v in cfg.items()]
    return '{\n' + ',\n'.join(rows) + '\n}\n'


def place(prod):
    """片子里有 音效.json 的，按它重写混音文件的 hits；没有就不动。音效.json 只写 [第几拍, 音效名, big|mid|small, 声像（可省）]，
    音量由 fit 按落点上配乐有多满来定，换了配乐不用逐个重调。返回写了几个。"""
    import json
    f = prod.file(MARKS)
    if not f.is_file():
        return 0
    marks = [(m[0], m[1], m[2], m[3] if len(m) > 3 else 0) for m in json.loads(f.read_text())]
    for beat, name, tier, _ in marks:
        if name not in score.SFX or tier not in TIERS:
            raise ValueError(f'{MARKS} 第 {beat} 拍写了“{name}, {tier}”。音效有：{"、".join(score.SFX)}；档位有：{"、".join(TIERS)}')
    path = prod.file(prod.meta['mix'].get('score', '混音.json'))
    cfg = json.loads(path.read_text())
    cfg['song' if 'song' in cfg else 'score']['hits'] = fit(cfg, marks, prod.duration)
    path.write_text(tidy(cfg))
    return len(marks)
