"""出片：混音 → 逐帧画面 + 字幕 → 编码。

顺带留给质检的材料（out/<编号>/，不进 git）：
- 镜头.json：每句、每个半句的关键帧（半句的正中间）画了哪些贴纸，以及整句里出现过的所有贴纸；
- 联系表.jpg：所有关键帧排成一张图，给人看构图、风格、视线这些自动查不了的项。
"""
import json
import os
import time
from contextlib import closing
from pathlib import Path

import cv2

from engine import sample, timeline
from engine.deliver.encode import Encoder
from engine.production import Production
from engine.render2d.canvas import paste
from engine.text import subtitles

THUMB = 320  # 缩略图长边


def drawn(draw, jobs, workers):
    """按顺序给出每一帧画面。风格写了 workers 时分给多个进程同时画，前提是每帧只由时刻决定、
    不依赖上一帧；只有矢量画面（剪影说理）这样用，贴纸风仍逐帧顺序画。"""
    from multiprocessing import get_all_start_methods, get_context
    workers = min(workers, os.cpu_count() or 1)
    if workers < 2 or 'fork' not in get_all_start_methods():  # Windows 开不了这种子进程，只能一帧帧画，慢但画面一样
        for j in jobs:
            yield draw(*j)
        return
    from collections import deque
    global _draw
    _draw = draw
    with get_context('fork').Pool(workers) as pool:
        waiting, jobs = deque(), iter(jobs)
        for j in jobs:
            waiting.append(pool.apply_async(_work, (j,)))
            if len(waiting) >= workers * 3:  # 限住排队的帧数，免得占满内存
                yield waiting.popleft().get()
        while waiting:
            yield waiting.popleft().get()


def _work(job):
    return _draw(*job)


def keyframes(shots, duration, fps, cuts=None):
    """每个半句正中间那一帧：{帧号: (第几个镜头, 第几个半句)}。"""
    out = {}
    for j, a, b, end, k, words in timeline.spans(shots, duration):
        at = [a, *(cuts or {}).get(j, [b] if '|' in words else []), end]
        halves = list(zip(at, at[1:]))
        for h, (s, e) in enumerate(halves):
            out[round(fps * (s + e) / 2)] = (j, h)
    return out


def contact_sheet(thumbs, cols=8):
    import numpy as np
    h, w = thumbs[0].shape[:2]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for n, im in enumerate(thumbs):
        y, x = divmod(n, cols)
        sheet[y * h:(y + 1) * h, x * w:(x + 1) * w] = im
    return sheet


class Film:
    """一部片画面这一侧的全部准备：镜头表、分镜、字幕。整片、片段和小样都从这里取帧，画法完全一样。"""

    def __init__(self, prod):
        self.prod = prod
        self.shots, self.duration = prod.shots(), prod.duration
        problems = timeline.check(self.shots, self.duration)
        if problems:
            raise ValueError('；'.join(problems))
        self.audio = prod.mix()
        self.ctx = prod.context(self.audio)
        self.draw = prod.module('shots').setup(self.ctx)
        self.canvas = prod.canvas
        self.sub = sub = {**subtitles.DEFAULT, **prod.style.get('subtitle', {}), **prod.meta.get('subtitle', {})}
        self.windows = None
        if sub.get('voice_only'):
            placed = json.loads((prod.out / '混音清单.json').read_text())['placements']
            self.windows = [(v['start'], v['start'] + v['seconds']) for v in placed]
        elif 'linger' in sub:                              # 念完再留这么多秒就收起来；下一句来得更早就直接换
            placed = json.loads((prod.out / '混音清单.json').read_text())['placements']
            self.windows = subtitles.linger([s[0] for s in self.shots], [v['start'] + v['seconds'] for v in placed], self.duration, sub['linger'])
        long = {j: (words, b) for j, (a, b, k, words) in enumerate(self.shots) if words.count('|') > 1}
        self.cuts = {}
        if long:                                           # 一句三屏以上，中间几屏按录音里念到的时刻换
            placed = json.loads((prod.out / '混音清单.json').read_text())['placements']
            self.cuts = {j: subtitles.turns(words, placed[j]['words'], b) for j, (words, b) in long.items()}
        self.titles = {l['id'] for l in prod.script() if l.get('display') == 'title'}
        accents = {l['id']: l['accent'] for l in prod.script() if 'accent' in l}
        self.accents = accents
        self.screen_texts = [words.split('|') for _, _, _, words in self.shots]
        self.placed_words = None
        manifest = prod.out / '混音清单.json'
        if manifest.is_file():
            try:
                self.placed_words = {v['line']: v.get('words', []) for v in json.loads(manifest.read_text()).get('placements', [])}
            except (KeyError, ValueError):
                self.placed_words = None
        self.plates = [[subtitles.plate(s, {**sub, 'accent': [accents[k]]} if k in accents else sub) for s in words.split('|')]
                       for a, b, k, words in self.shots]
        self.ends = [s[0] for s in self.shots[1:]] + [self.duration]
        self.ticks = list(timeline.frames(self.shots, self.duration, self.canvas['fps']))
        self.per_shot = [set() for _ in self.shots]

    def frames(self, ticks):
        """逐帧给出 (时刻, 这一帧画了哪些贴纸, 画面)。用完或中途出错都要关掉（closing），好收回子进程。"""
        workers = self.prod.style.get('workers', 1)
        ready = drawn(self.draw, [(k, t, p, d, now) for _, _, k, t, p, d, now in ticks], workers) if workers > 1 else None
        try:
            for tick in ticks:
                _, j, k, t, p, d, now = tick
                here = set()
                self.ctx.art.trace = [self.per_shot[j], here]
                f = next(ready) if ready else self.draw(k, t, p, d, now)
                self.ctx.art.trace = []
                self._subtitle(f, j, k, t, d, now)
                yield tick, here, f
        finally:
            if ready:
                ready.close()  # 子进程继承了编码器的管道，不先收掉它们，ffmpeg 等不到输入结束

    def _capsule_lit(self, j, k, screen_idx, screen_text, now):
        """胶囊字幕当前点亮到第几个字：优先吃录音字级时间戳，纯配乐模式按本屏时段线性推进。"""
        clean = screen_text.strip(self.sub['strip'])
        if not clean:
            return 0
        a, b, _, _ = self.shots[j]
        end = self.windows[j][1] if self.windows else self.ends[j]
        if self.windows:
            a = self.windows[j][0]
        parts = self.screen_texts[j]
        at = [a, *(self.cuts[j] if j in self.cuts else ([b] if len(parts) > 1 else [])), end]
        s0, s1 = at[screen_idx], at[screen_idx + 1]
        if self.placed_words and k in self.placed_words and self.placed_words[k]:
            # 按字级时间戳对齐到本屏起始字符偏移
            offset = sum(sum(c.isalnum() for c in p) for p in parts[:screen_idx])
            times = [t for w, t in self.placed_words[k] for c in w if c.isalnum()]
            sub_times = times[offset:offset + sum(c.isalnum() for c in clean)]
            if sub_times:
                spoken = sum(now + .04 >= ts for ts in sub_times)
                # 把已念到的字数映射回含标点的 clean 长度
                lit = 0
                seen = 0
                for ch in clean:
                    if ch.isalnum():
                        if seen >= spoken:
                            break
                        seen += 1
                    lit += 1
                return lit
        span = max(.15, (s1 - s0) * .88)
        u = min(1., max(0., (now - s0) / span))
        return round(u * len(clean) + .499)

    def _subtitle(self, f, j, k, t, d, now):
        sub, windows = self.sub, self.windows
        if k in self.titles or (windows and not windows[j][0] <= now < windows[j][1]):
            return
        idx = sum(now >= x for x in self.cuts[j]) if j in self.cuts else (-1 if d >= 0 else 0)
        if idx < 0:
            idx = len(self.screen_texts[j]) - 1
        if sub.get('capsule'):
            st = {**sub, 'accent': [self.accents[k]]} if k in self.accents else sub
            txt = self.screen_texts[j][idx]
            img = subtitles.capsule(txt, st, self._capsule_lit(j, k, idx, txt, now))
        else:
            img = self.plates[j][idx]
        if sub.get('fade'):
            a = min(1, t / sub['fade'], (self.ends[j] - now) / sub['fade'])
            img = img.copy()
            img[:, :, 3] = img[:, :, 3] * max(0, a)
        paste(f, img, self.canvas['width'] / 2, sub['y'])

    def encoder(self, out, clip=None):
        cv = self.canvas
        return Encoder(out, self.audio, cv['width'], cv['height'], cv['fps'], crf=self.prod.style.get('crf', 16), clip=clip)

    def between(self, start, end):
        """[start, end) 秒之间的帧；范围不对就报错。"""
        if not 0 <= start < end <= self.duration:
            raise ValueError(f'时间范围 {start:g}-{end:g} 秒不对，全片是 0-{self.duration:g} 秒')
        return [x for x in self.ticks if start <= x[-1] < end]

    def clip(self, out, start, end):
        """只出 [start, end) 这一段，带对应的声音。不写镜头.json、联系表和字幕文件，那些只属于整片。"""
        ticks = self.between(start, end)
        fps = self.canvas['fps']
        with self.encoder(out, (ticks[0][0] / fps, len(ticks) / fps)) as enc, closing(self.frames(ticks)) as frames:
            for _, _, f in frames:
                enc.write(f)
        return out


def render(pid, out=None, log=print, span=None):
    """出整片；给了 span=(起秒, 止秒) 就只出这一段，存成 out/<编号>/片段.mp4。两种都要先过小样关。"""
    prod = pid if isinstance(pid, Production) else Production(pid)
    sample.require(prod)
    start = time.time()
    if 'full_plate' in prod.meta:
        from importlib import import_module
        film = import_module(f"styles.{prod.meta['style']}.finish").PlateFilm(prod)
    else:
        film = Film(prod)
    if span:
        out = film.clip(out or prod.out / '片段.mp4', *span)
        log(f'{prod.id}《{prod.title}》{span[0]:g}-{span[1]:g} 秒片段：{out}，用时 {time.time() - start:.0f} 秒')
        return out, film.ctx
    shots, duration, sub = film.shots, film.duration, film.sub
    out = out or prod.out / f'{prod.id} {prod.title}.mp4'
    keys = keyframes(shots, duration, film.canvas['fps'], film.cuts)
    records, thumbs = [], []
    with film.encoder(out) as enc, closing(film.frames(film.ticks)) as frames:
        for (frame, j, k, _, _, _, now), here, f in frames:
            if frame in keys:
                records.append({'shot': j, 'line': k, 'half': keys[frame][1], 'frame': frame, 'time': round(now, 3),
                                'stickers': sorted(here)})
                z = THUMB / max(f.shape[:2])
                thumbs.append(cv2.resize(f, None, fx=z, fy=z, interpolation=cv2.INTER_AREA))
            enc.write(f)
    draw = film.draw
    if hasattr(draw,'register'):
        draw.register.write()
    if hasattr(draw,'meter'):
        (prod.out/'动作帧.json').write_text(json.dumps(draw.meter.rows, indent=1)+'\n')
    if sub is not None:
        Path(out).with_suffix('.srt').write_text(subtitles.srt(shots, duration, sub['strip'], film.windows, film.cuts))
    (prod.out / '镜头.json').write_text(json.dumps({
        'keyframes': records,
        'shots': [{'shot': j, 'line': k, 'stickers': sorted(s)} for j, ((a, b, k, w), s) in enumerate(zip(shots, film.per_shot))],
    }, ensure_ascii=False, indent=1) + '\n')
    cv2.imwrite(str(prod.out / '联系表.jpg'), contact_sheet(thumbs), [cv2.IMWRITE_JPEG_QUALITY, 85])
    note = '（另有同名 .srt 字幕）' if sub is not None else ''
    log(f'{prod.id}《{prod.title}》出片完成：{out}{note}，用时 {time.time() - start:.0f} 秒')
    return out, film.ctx
