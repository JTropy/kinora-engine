"""听一首现成的歌，把 AI 听不见的东西量成数据：每一拍在几秒、哪几拍是小节头、哪里换段、每小节多响、低音多重。

这里只量，不规定怎么剪。哪里换景、哪里砸大字、用哪一段，由做片的 AI 看着这张表和画面自己定。

- hear(文件)：返回全部数据；meter 是每小节几拍（只分得出三拍和四拍）；steady 为假说明速度会飘，beats 是逐拍跟出来的，不是等距的。
- show(数据)：给 AI 看的一页表。
- click(文件, 数据, 输出)：在每一拍上叠一声短响（小节头音高），给人听准不准。
拍子可能认成实际速度的一半或两倍，小节头也可能错开一两拍；confidence 低时尤其要核对。
"""
import subprocess as sp

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import stft

R, HOP = 22050, 220
FPS = R / HOP
SLOW, FAST = 60, 190


def decode(path, rate=R, channels=1):
    raw = sp.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-vn', '-ac', str(channels), '-ar', str(rate), '-f', 'f32le', '-'])
    x = np.frombuffer(raw, '<f4')
    return x.reshape(-1, channels) if channels > 1 else x


def spectrum(x):
    """(各频带的对数能量 [帧, 带], 十二个音级 [帧, 12], 每帧响度)。第 k 帧的中心在 k/FPS 秒。"""
    f, _, z = stft(x, R, nperseg=1024, noverlap=1024 - HOP, padded=True, boundary='zeros')
    p = np.abs(z.T) ** 2
    edges = np.geomspace(30, 10000, 37)
    bands = np.stack([p[:, (f >= a) & (f < b) | (np.arange(len(f)) == np.abs(f - (a * b) ** .5).argmin())].sum(1)
                      for a, b in zip(edges, edges[1:])], 1)
    f2, _, z2 = stft(x, R, nperseg=8192, noverlap=8192 - HOP * 4, padded=True, boundary='zeros')
    p2 = np.abs(z2.T)
    use = (f2 > 65) & (f2 < 2000)
    pitch = np.round(12 * np.log2(f2[use] / 440)).astype(int) % 12
    chroma = np.stack([p2[:, use][:, pitch == k].sum(1) for k in range(12)], 1)
    chroma = np.repeat(chroma, 4, 0)[:len(p)]
    chroma = np.pad(chroma, ((0, len(p) - len(chroma)), (0, 0)), 'edge')
    top = bands.max()
    return np.log10(np.maximum(bands / (top + 1e-20), 1e-7)), chroma, np.sqrt(p.sum(1))


def onsets(bands):
    """每帧有多少新声音冒出来（全频、低频）。"""
    past = maximum_filter1d(bands, 3, axis=1)
    rise = np.maximum(0, bands[2:] - past[:-2])
    rise = np.pad(rise, ((2, 0), (0, 0)))  # 涨到第 k 帧，算第 k 帧的；窗口早一步碰到声音，下面校正
    full, low = rise.mean(1), rise[:, :8].mean(1)
    clean = lambda e: np.maximum(0, e - uniform_filter1d(e, int(FPS)))  # noqa: E731
    full, low = clean(full), clean(low)
    return full / (full.std() + 1e-9), low / (low.std() + 1e-9)


def tempo(env):
    """最可能的几个速度 [(bpm, 分数)]，分数高的在前。自相关定大致，梳状滤波定准。"""
    n = len(env)
    ac = np.fft.irfft(np.abs(np.fft.rfft(env, 2 * n)) ** 2)[:n] / np.arange(n, 0, -1)
    grid = np.arange(SLOW, FAST, .25)
    lag = FPS * 60 / grid
    at = lambda q: np.interp(q, np.arange(n), ac)  # noqa: E731
    score = at(lag) + .5 * at(2 * lag) + .5 * at(4 * lag) + .25 * at(8 * lag) - .5 * at(1.5 * lag)
    score *= np.exp(-.5 * (np.log2(grid / 118) / .9) ** 2)
    out = []
    for k in np.argsort(-score):
        if all(abs(grid[k] / b - 1) > .04 for b, _ in out):
            out.append((float(grid[k]), float(max(score[k], 1e-6))))
        if len(out) == 5:
            break
    return out


def local(env, bpm, window=8, room=.06):
    """这个速度在曲子各处合不合得上：每几秒一段，在附近找最合的速度，看起音是不是都落在拍、半拍、四分之一拍上。
    返回 (合得上的程度, 各段中点秒数, 各段速度)。认成实际速度的三分之二时，四分之一拍的格子就对不上了。"""
    t = np.arange(len(env)) / FPS
    near = bpm * (1 + np.linspace(-room, room, 25))
    size = int(window * FPS)
    at, best, fit = [], [], []
    for a in range(0, max(1, len(env) - size // 2), size // 2):
        e, q = env[a:a + size] * np.hanning(len(env[a:a + size])), t[a:a + size]
        wave = np.exp(-2j * np.pi * np.outer(near / 60, q))
        got = (np.abs(wave @ e) + np.abs(wave ** 2 @ e) + np.abs(wave ** 4 @ e)) / (e.sum() + 1e-9)
        # 差不多合适时，靠近整体速度的优先
        k = (got - .3 * np.abs(near / bpm - 1) / room).argmax()
        at.append(q.mean())
        best.append(near[k])
        fit.append(got[k])
    return float(np.mean(fit)), np.array(at), np.array(best)


def follow(env, at, speeds, tight=100):
    """逐拍跟：每一拍既要落在响处，又要和前一拍隔得匀（动态规划），间隔随当地的速度变。返回帧号。"""
    period = FPS * 60 / np.interp(np.arange(len(env)) / FPS, at, speeds)
    e = np.convolve(env, np.exp(-.5 * (np.arange(-6, 7) / 2) ** 2), 'same')
    back = np.arange(round(-1.6 * period.max()), -round(period.min() * .6) + 1)
    reach = np.log(-back)
    total, prev = e.copy(), np.full(len(e), -1)
    for i in range(-back[0], len(e)):
        c = total[i + back] - tight * (reach - np.log(period[i])) ** 2
        k = c.argmax()
        if c[k] > 0:
            total[i] += c[k]
            prev[i] = i + back[k]
    last = int(period[-1])
    beats = [len(e) - last + int(total[-last:].argmax())]
    while prev[beats[-1]] >= 0:
        beats.append(prev[beats[-1]])
    return np.array(beats[::-1])


def lattice(env, bpm):
    """等距的拍子：在大致速度附近细找最合得上的速度和起点。返回 (bpm, 第一拍秒数)。"""
    e = np.convolve(env, np.exp(-.5 * (np.arange(-4, 5) / 1.5) ** 2), 'same')
    t = np.arange(len(e)) / FPS
    span = len(e) / FPS
    best = bpm
    for width, step in ((.03 * bpm, 6 / span), (12 / span, .6 / span)):
        cand = np.arange(best - width, best + width, step)
        best = cand[np.array([np.abs((e * np.exp(-2j * np.pi * t * b / 60)).sum()) + .5 * np.abs((e * np.exp(-4j * np.pi * t * b / 60)).sum())
                              for b in cand]).argmax()]
    # 做音乐的软件里速度多半是整数，差得极小就取整
    if abs(best - round(best)) * span / 60 < .06:
        best = round(best)
    p = 60 / best
    shifts = np.arange(0, p, .002)
    hit = np.array([np.interp(np.arange(s, span, p), t, e).mean() for s in shifts])
    k = hit.argmax()
    return float(best), float(shifts[k])


def settled(env, bpm, first, window=8):
    """把全曲切成几秒一段，各段自己找最合的起点；和全曲的起点一致的占多少。
    速度会飘的曲子，各段的起点会一路错开。鼓点落在反拍上也算一致。"""
    t = np.arange(len(env)) / FPS
    e = np.convolve(env, np.exp(-.5 * (np.arange(-4, 5) / 1.5) ** 2), 'same')
    half = 30 / bpm
    shifts = np.arange(0, half, .004)
    good = []
    for a in np.arange(first, max(first + .1, t[-1] - window), window / 2):
        ticks = first + (round((a - first) / half) + np.arange(int(window / half))) * half
        s = np.array([np.interp(ticks + q, t, e).mean() for q in shifts])
        if s.max() < .3 * e.std():
            continue  # 这一段没有清楚的起音
        off = (shifts[s.argmax()] + half / 2) % half - half / 2
        good.append(abs(off) < .035)
    return float(np.mean(good)) if good else 0.


def hear(path):
    x = decode(path)
    if len(x) < 8 * R:
        raise ValueError(f'只有 {len(x) / R:.1f} 秒，太短了，听不出拍子（至少 8 秒）')
    if np.abs(x).max() < 1e-3:
        raise ValueError('整段没有声音')
    bands, chroma, level = spectrum(x)
    full, low = onsets(bands)
    guesses = sorted(tempo(full), key=lambda g: -g[1] ** .5 * local(full, g[0])[0] ** 2 * np.exp(-.5 * (np.log2(g[0] / 112) / .55) ** 2))
    span = len(x) / R
    bpm, first = lattice(full, guesses[0][0])
    agree = settled(full, bpm, first)
    clear, _, speeds = local(full, bpm)
    steady = agree > .6 and (np.abs(speeds / bpm - 1) < .015).mean() > .7
    if not steady:
        traced = follow(full, *local(full, guesses[0][0])[1:]) / FPS
    if 60 / bpm - first < .03:
        first -= 60 / bpm  # 文件一开头就是第一拍
    beats = np.maximum(0, np.arange(first, span, 60 / bpm)) if steady else traced
    if not steady:
        clear = local(full, guesses[0][0])[0]
    # 噪声的 clear 不到 0.3，有节奏的音乐在 0.9 以上
    confidence = agree * float(np.clip((clear - .25) / .6, 0, 1)) if steady else .9 * float(np.clip((clear - .25) / 1.4, 0, 1))

    # 小节头：低音重、和弦在这里换
    edge = np.r_[beats, span]
    idx = np.clip((edge * FPS).astype(int), 0, len(full) - 1)
    mean = lambda a: np.stack([a[i:max(j, i + 1)].mean(0) for i, j in zip(idx, idx[1:])])  # noqa: E731
    ch = mean(chroma)
    ch /= np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9
    turn = np.r_[0, 1 - (ch[1:] * ch[:-1]).sum(1)]
    bump = lambda a: np.interp(beats, np.arange(len(a)) / FPS, maximum_filter1d(a, 7))  # noqa: E731
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)  # noqa: E731
    weight = z(turn) * 1.2 + z(bump(low)) + .3 * z(bump(full))
    # 三拍、四拍各试一遍，看哪种分法里小节头比别的拍突出得更稳
    odds = {m: phases(weight, m) for m in (4, 3)}
    meter = 3 if odds[3][1] > max(.25, 1.3 * odds[4][1]) else 4
    down, lead = odds[meter]
    bar_confidence = float(np.clip((lead - .6 * odds[7 - meter][1]) / .6, 0, 1))

    # 每小节的响度、低音、起音密度（0~9），和换段的地方
    starts = list(range(down, len(beats), meter))
    if starts[0] > 0:
        starts = [0] + starts
    cut = np.clip((np.r_[beats[starts], span] * FPS).astype(int), 0, len(full))
    per = lambda a: np.stack([a[i:max(j, i + 1)].mean(0) for i, j in zip(cut, cut[1:])])  # noqa: E731
    db = 20 * np.log10(per(level[:, None] ** 2)[:, 0] ** .5 + 1e-9)
    bass = 10 * np.log10(per(10 ** bands[:, :8].astype(float)).sum(1) + 1e-9)
    ten = lambda a, room: np.clip(np.round(9 + (a - np.percentile(a, 97)) * 9 / room), 0, 9).astype(int)  # noqa: E731
    dense = per(full[:, None])[:, 0]
    feat = np.c_[per(bands), 2 * per(chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9))]
    marks = changes(feat)
    return {'seconds': round(span, 2), 'bpm': round(bpm, 2) if steady else round(float(60 / np.median(np.diff(traced))), 1),
            'steady': bool(steady), 'confidence': round(confidence, 2), 'other_bpm': [round(b, 1) for b, _ in guesses[1:3]],
            'bar_confidence': round(bar_confidence, 2), 'meter': meter, 'first_bar': down,
            'beats': [round(float(b), 3) for b in beats],
            'bars': [{'beat': int(b), 'loud': int(a), 'bass': int(c), 'busy': int(d), **({'new': True} if k in marks else {})}
                     for k, (b, a, c, d) in enumerate(zip(starts, ten(db, 24), ten(bass, 24), np.clip(np.round(9 * dense / (np.percentile(dense, 97) + 1e-9)), 0, 9)))]}


def phases(weight, m):
    """每 m 拍一小节时，(小节头是第几拍, 突出多少)。分成几截各算各的，只在个别地方碰巧突出的不算。"""
    n = max(1, len(weight) // (8 * m))
    size = len(weight) // n // m * m
    rows = np.array([[weight[a:a + size][k::m].mean() for k in range(m)] for a in range(0, n * size, size)])
    mean = rows.mean(0)
    k = int(mean.argmax())
    others = np.delete(rows, k, 1).max(1)
    return k, float(max(0, np.median(rows[:, k] - others)))


def changes(feat, half=4):
    """换段的小节：前后各四小节里面像、彼此不像。"""
    n = len(feat)
    if n < 2 * half:
        return {0}
    f = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
    d = np.linalg.norm(f[:, None] - f[None], axis=2)
    gain = np.zeros(n)
    for k in range(2, n - 1):
        a, b = slice(max(0, k - half), k), slice(k, min(n, k + half))
        gain[k] = d[a, b].mean() - (d[a, a].mean() + d[b, b].mean()) / 2
    line = gain[2:-1].mean() + .6 * gain[2:-1].std()
    return {0} | {k for k in range(2, n - 1) if gain[k] > line and gain[k] == gain[max(0, k - 3):k + 4].max()}


def show(m):
    """给 AI 看的一页：先总览，再逐小节。"""
    out = [f"{m['seconds']} 秒，{m['bpm']} 拍/分，{'速度稳' if m['steady'] else '速度会飘，按逐拍的时刻用'}，每小节 {m['meter']} 拍，"
           f"拍子把握 {m['confidence']:.0%}，小节头把握 {m['bar_confidence']:.0%}，也可能是 {'、'.join(map(str, m['other_bpm']))}",
           '小节头拍号  秒     响度 低音 密度（0~9）']
    for b in m['bars']:
        out.append(f"{'── 换段 ──' + chr(10) if b.get('new') and b['beat'] else ''}{b['beat']:>6} {m['beats'][b['beat']]:>8.2f}   {b['loud']}    {b['bass']}    {b['busy']}  {'█' * b['loud']}")
    return '\n'.join(out)


def click(path, m, dst):
    """原曲压低，叠上拍点的短响。"""
    rate = 44100
    x = decode(path, rate, 2) * .6
    t = np.arange(int(.05 * rate)) / rate
    heads = {b['beat'] for b in m['bars'] if (b['beat'] - m['first_bar']) % m['meter'] == 0}
    for k, b in enumerate(m['beats']):
        j = round(b * rate)
        y = np.sin(2 * np.pi * (1760 if k in heads else 1100) * t) * np.exp(-t * 90) * (.6 if k in heads else .35)
        n = min(len(y), len(x) - j)
        if n > 0:
            x[j:j + n] += y[:n, None]
    sp.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(rate), '-ac', '2', '-i', '-', '-c:a', 'aac', '-b:a', '160k', str(dst)],
           input=np.clip(x, -1, 1).astype('<f4').tobytes(), check=True)
    return dst
