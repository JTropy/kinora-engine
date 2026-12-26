"""脚底打滑：走路时着地的那只脚应该钉在地上，不能跟着身体往前溜。

剪影木偶（engine.render2d.shadow）每画一个在走的人，就记下两只脚的横坐标和是否着地。这里把全片按小画幅
重画一遍，只取这份记录，逐次着地量脚移动了多远，单位是身高的百分比。
"""
import copy
from contextlib import closing

from engine.build import Film, drawn
from engine.qa import FAIL, PASS, SKIP, Result

LIMIT = .02  # 一次着地最多滑动身高的 2%
LIMITS = ('只查侧面走路的剪影木偶；站着不动却整个人平移的、背面走路的查不到。人原地走、背景在后退的镜头会被误报，同一句里人数不变、画的先后却变了也会。'
          '脚不打滑不等于走得好看，步态自不自然仍要人看。')


def taken(stage):
    """一帧的脚步记录，附上这一帧共画了几个人。"""
    return [{**s, 'of': stage.count} for s in stage.steps]


def slips(frames, limit=LIMIT):
    """frames 是逐帧的 (第几句, 秒, 这一帧的脚步记录)。返回打滑的着地：[(句, 起秒, 滑动占身高的比例)]。"""
    runs, out, crowd = {}, [], None

    def close(run):
        # 量这次着地期间横坐标的最大跨度，来回滑也算
        share = (max(run['x']) - min(run['x'])) / (8.4 * run['u'])
        if share > limit:
            out.append((run['line'], run['at'], share))

    for line, now, steps in frames:
        here = {(line, s['who'], s['foot'], s['face']): s for s in steps if s['down']}
        # 人是按这一帧第几个画的来认的；有人进场或离场，编号会错位，这时一律重新量
        same, crowd = crowd in (None, (line, steps[0]['of'] if steps else 0)), (line, steps[0]['of'] if steps else 0)
        for key in [k for k in runs if k not in here or not same]:
            close(runs.pop(key))
        for key, s in here.items():
            run = runs.setdefault(key, {'line': line, 'at': now, 'x': [], 'u': s['u']})
            run['x'].append(s['x'])
    for run in runs.values():
        close(run)
    return out


def record(prod):
    small = copy.copy(prod)
    small.meta = {**prod.meta, 'canvas': {'width': 160, 'height': 90} if prod.canvas['width'] >= prod.canvas['height'] else {'width': 90, 'height': 160}}
    film = Film(small)
    stage = getattr(film.draw, 'stage', None)
    if stage is None:
        return None

    def steps(*job):
        film.draw(*job)
        return taken(stage)
    jobs = [(k, t, p, d, now) for _, _, k, t, p, d, now in film.ticks]
    with closing(drawn(steps, jobs, prod.style.get('workers', 1))) as got:
        return [(j[0], j[4], s) for j, s in zip(jobs, got)]


def run(prod):
    frames = record(prod)
    if frames is None:
        return Result('脚底打滑', SKIP, '这个风格不用剪影木偶，没有脚步记录')
    bad = slips(frames)
    walkers = len({(k, s['who']) for k, _, steps in frames for s in steps})
    worst = {}
    for line, at, share in bad:
        if share > worst.get(line, (0, 0))[1]:
            worst[line] = at, share
    return Result('脚底打滑', FAIL if bad else PASS,
                  f'{walkers} 个侧面走路的人，' + (f'{len(bad)} 次着地打滑' if bad else '着地的脚都没有滑'),
                  [f'第 {line} 句 {at:.1f} 秒：着地的脚滑出身高的 {share:.0%}' for line, (at, share) in sorted(worst.items())], LIMITS)
