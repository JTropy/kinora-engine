"""字幕断词：字幕按语义断句，不能在一个词中间换屏。

做法：把同一句话里相邻两屏拼起来，用 jieba 分词（只用词典、不猜新词，减少误报），
看换屏的位置是否落在某个词的中间。片子的剧本里“|”就是换屏处，直接查剧本；外来的 .srt 也能查：
同一个说话人、上一屏不以句末标点结尾、两屏之间几乎没有空档，就当作同一句话里的换屏。

“你完全可以把飞船定 | 义为自己的身体”。
局限：分词靠 jieba 的通用词典，人名、新词可能分不准；报出来的要人看一眼。
"""
import logging
import re
import warnings

from engine.qa import FAIL, PASS, Result

NAME = '字幕断词'
SPEAKER = re.compile(r'^([^：:\s]{1,6})[：:]')
FINAL = '。！？…!?」』”'
TIME = re.compile(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)')


def _jieba():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        import jieba
    jieba.setLogLevel(logging.WARNING)
    return jieba


def splits_word(left, right):
    """left、right 是同一句里相邻的两段。换屏处落在词中间，返回被切开的词，否则返回 None。"""
    if re.search(r'[^\w\s]\s*$', left) or re.match(r'\s*[^\w\s]', right):
        return None            # 换屏处本来就有标点，是分句的地方
    a = re.sub(r'\W', '', left)
    b = re.sub(r'\W', '', right)
    if not a or not b:
        return None
    cut = len(a)
    for word, start, end in _jieba().tokenize(a + b, HMM=False):
        if start < cut < end:
            return word
    return None


def parse_srt(text):
    out = []
    for block in re.split(r'\n\s*\n', text.strip()):
        rows = block.strip().splitlines()
        for j, row in enumerate(rows):
            m = TIME.search(row)
            if m:
                g = list(map(int, m.groups()))
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                out.append((a, b, ' '.join(rows[j + 1:]).strip()))
                break
    return out


def srt_findings(text, max_gap=.3):
    screens = parse_srt(text)
    found = []
    speaker = None
    for (a0, a1, s0), (b0, b1, s1) in zip(screens, screens[1:]):
        m0, m1 = SPEAKER.match(s0), SPEAKER.match(s1)
        who0 = m0.group(1) if m0 else speaker
        speaker = who0
        if m1 and m1.group(1) != who0:
            continue
        body0 = SPEAKER.sub('', s0).strip()
        body1 = SPEAKER.sub('', s1).strip()
        if not body0 or body0[-1] in FINAL or b0 - a1 > max_gap:
            continue
        w = splits_word(body0, body1)
        if w:
            found.append(f'{_stamp(b0)} “{body0[-6:]} | {body1[:6]}” 把“{w}”切开了')
    return found


def script_findings(lines):
    found = []
    for line in lines:
        parts = line['text'].split('|')
        for left, right in zip(parts, parts[1:]):
            w = splits_word(left, right)
            if w:
                found.append(f"第 {line['id']} 句“{left[-6:]} | {right[:6]}”把“{w}”切开了")
    return found


def _stamp(t):
    return f'{int(t // 60):02}:{t % 60:05.2f}'


def run(prod):
    found = script_findings(prod.script())
    if found:
        return Result(NAME, FAIL, f'{len(found)} 处在词中间换屏', found)
    return Result(NAME, PASS, '剧本里每个换屏处都在词与词之间')
