"""声音体检（半自动）：整片响度、真峰值，以及程序配乐里音效的密度和对位。

响度范围是通用做法，不是哪个平台的官方标准；密度没有可靠的线，只报数。
"""
from collections import Counter

from engine.audio import audible, loudness, score, song
from engine.qa import PASS, REVIEW, SKIP, Result

RANGE, PEAK = (-16, -12), -1.
LATE = 2 / 30     # 音效比写的时刻晚这么多才最响，就提醒
CLASH = .04       # 两个音效的最响处挨得这么近，听起来是一团
BURIED = 1 / 3
LIMITS = '量不出好不好听、合不合画面。最响处是算出来的，长音效的重点未必在那里，要对着画面听。'


def effects(cfg, items=None):
    """(个数, [提醒])。cfg 是 混音.json 的 score 段。"""
    items = sorted(score.placed(cfg) if items is None else items, key=lambda e: e[2])
    notes = []
    late = {}
    for name, start, hit, *_, how in items:
        if how == 'cues' and (hit - start) / score.R > LATE:
            late.setdefault(name, []).append((start / score.R, (hit - start) / score.R))
    for name, rows in late.items():
        notes.append(f"{name} 开始后约 {rows[0][1]:.2f} 秒才最响（{len(rows)} 处，第一处在 {rows[0][0]:.1f} 秒），想让它砸在动作上要写进 hits")
    close = [(a, b) for a, b in zip(items, items[1:]) if (b[2] - a[2]) / score.R < CLASH]
    if close:
        notes.append(f'{len(close)} 处两个音效几乎同时响：' + '、'.join(f'{a[2] / score.R:.1f} 秒 {a[0]}+{b[0]}' for a, b in close))
    top = Counter(e[0] for e in items).most_common(3)
    if top:
        notes.append('用得最多：' + '、'.join(f'{n} {k} 次' for n, k in top))
    return len(items), notes


def buried(cfg, seconds=None):
    """[(名称, 第几秒, 比配乐突出多少分贝)]，只留被配乐盖住的；外加总数。"""
    items = song.effects(cfg)
    if not items:
        return [], 0
    bed, scale = song.bed(cfg, items, seconds)
    return [r for r in audible.standout(bed, items, scale) if r[2] < 0], len(items)


def run(prod):
    video = prod.out / f'{prod.id} {prod.title}.mp4'
    if not video.is_file():
        return Result('声音体检', SKIP, '还没出片，先出片再查')
    level, peak = loudness.measure(video)
    findings = []
    if not RANGE[0] <= level <= RANGE[1]:
        findings.append(f'整片响度 {level:.1f} LUFS，不在 {RANGE[0]} 到 {RANGE[1]} 之间')
    if peak > PEAK:
        findings.append(f'真峰值 {peak:.1f} dBTP，高于 {PEAK:g}，压缩后可能破音')
    summary = f'响度 {level:.1f} LUFS，真峰值 {peak:.1f} dBTP'
    cfg = song.config(prod)
    if 'song' in cfg or 'score' in cfg:
        n, notes = effects(cfg.get('score'), song.placed(cfg) if 'song' in cfg else None)
        summary += f'，音效 {n} 个（每分钟 {n * 60 / prod.duration:.0f} 个）'
        findings += notes
        lost, total = buried(cfg, prod.duration)
        if not total:
            findings.append('没有音效')
        elif len(lost) > BURIED * total:
            findings.append(f'{total} 个音效里有 {len(lost)} 个被配乐盖住，等于没加：' + '、'.join(f'{t:.1f} 秒 {n}' for n, t, _ in lost[:6]))
    return Result('声音体检', REVIEW if findings else PASS, summary, findings, LIMITS)
