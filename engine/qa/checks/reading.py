"""字幕停留（半自动）：没有旁白的片子全靠读字，一屏字要来得及读完。

按“字数 ÷ 停留秒数”算，标点和空格不算字。超过风格的 reading（字/秒）就列出来给人看。
只依赖剧本和时间轴，写完稿就能跑，不用等出片。
"""
from engine import timeline
from engine.qa import PASS, REVIEW, Result

LIMIT = 6.5
LIMITS = '上限只按一部片定，读不读得完还看字的生熟和画面有多忙。画面里另外画的字（出处、大数字）没算。'


def rates(shots, duration):
    """逐屏 (第几句, 文字, 字数, 秒数)。"""
    out = []
    for _, a, b, end, k, words in timeline.spans(shots, duration):
        parts = words.split('|')
        for s, (start, stop) in zip((parts[0], parts[-1]), [(a, b), (b, end)] if len(parts) > 1 else [(a, end)]):
            out.append((k, s, sum(c.isalnum() for c in s), stop - start))
    return out


def run(prod):
    limit = prod.style.get('reading', LIMIT)
    rows = rates(prod.shots(), prod.duration)
    fast = sorted((r for r in rows if r[2] / r[3] > limit), key=lambda r: -r[2] / r[3])
    k, s, n, sec = max(rows, key=lambda r: r[2] / r[3])
    return Result('字幕停留', REVIEW if fast else PASS, f'最紧的是第 {k} 句，{n / sec:.1f} 字/秒（上限 {limit:g}）',
                  [f'第 {k} 句“{s}”{n} 个字只停 {sec:.2f} 秒（{n / sec:.1f} 字/秒）' for k, s, n, sec in fast], LIMITS)
