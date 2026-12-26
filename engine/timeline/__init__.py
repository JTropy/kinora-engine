"""时间轴：镜头表和逐帧时刻。

镜头表是 [(起点秒, 换句秒, 镜头号, '上半句|下半句'), …]，按播放顺序排列，首个镜头从 0 开始。
每个镜头放到下一个镜头开始（最后一个放到全片结束）。"""
import json

from engine.render2d.canvas import clamp

GUESS = 5.5   # 没录音时每秒几个字


def spans(shots, duration):
    for j, (a, b, k, words) in enumerate(shots):
        end = shots[j + 1][0] if j + 1 < len(shots) else duration
        yield j, a, b, end, k, words


def check(shots, duration):
    problems = []
    if not shots or shots[0][0] != 0:
        problems.append('第一个镜头要从 0 秒开始')
    for j, a, b, end, k, words in spans(shots, duration):
        if not a < b < end:
            problems.append(f'第 {j + 1} 个镜头（句 {k}）的时刻不对：起 {a:.3f} 换句 {b:.3f} 止 {end:.3f}')
    return problems


def frames(shots, duration, fps=30):
    """逐帧给出 (帧号, 第几个镜头, 镜头号, 镜头内秒数 t, 进度 p, 相对换句秒 d, 全片秒数 now)。"""
    for j, a, b, end, k, words in spans(shots, duration):
        for frame in range(round(fps * a), round(fps * end)):
            now = frame / fps
            dt = max(0, now - a)
            yield frame, j, k, dt, clamp(dt / (end - a)), now - b, now


def moments(prod):
    """每句 (起秒, 止秒, 逐字时间)。逐字时间的写法和录音库一样，毫秒是全片的。"""
    from engine.audio.mix import clean
    starts = [a for a, _ in prod.timing()]      # 先取时间轴：改过稿子时它会重新混音，下面读到的才是新录音的字
    manifest = prod.out / '混音清单.json'
    said = {p['line']: p.get('words') for p in json.loads(manifest.read_text())['placements']} if manifest.is_file() else {}
    starts[0] = 0
    out = []
    for line, a, b in zip(prod.script(), starts, [*starts[1:], prod.duration]):
        words = said.get(line['id'])
        if words:
            words = [{'text': w, 'begin_time': t * 1000} for w, t in words]
        else:
            words = [{'text': c, 'begin_time': (a + .1 + k / GUESS) * 1000} for k, c in enumerate(clean(line['text']))]
        out.append((a, b, words))
    return out
