"""小样关：新做法、新配乐，先给用户看便宜的小样，认可了再做整片。


  做法不单独审：老祖视频（style.json 的 ancestor）定稿就算认可，见 production.style_approved。
  角色、道具、背景等画面素材不设待认可状态，小样关不再单独拦角色。
- 出小样：python -m engine sample <编号> --stills 3,20,40 --range 12-22
  写到 out/<编号>/小样/：定调-1.png 起的几张画面、动作.mp4、声音.m4a、小样.json（这份小样请用户看的是哪几项）。
  只画取到的那几帧，其余镜头没写完也能出。动作最长 20 秒，免得拿小样当整片出。
- 新配乐一次给两三版：--music 混音.json,混音-钢琴.json，每份 混音 文件写明 asset（配乐资产编号）。同一段、
  响度调成一样，各存一份 配乐-<编号>.m4a；认可时加 --pick <编号>，本片就改用那一版并重新合成。
  自己编的（score 段）和现成的歌（song 段）可以混着比。
  以后又换了没认可过的角色或配乐，还要再过一次。资产和风格本身的状态不在这里改。
- require(片)：出片前调用，有没过关的就拒绝。
"""
import hashlib
import json
import os
import subprocess as sp
from datetime import date

from engine import assets, production

LONGEST = 20   # 动作小样最长秒数
LISTEN = 30    # 声音小样秒数


class NotApproved(ValueError):
    pass


def pending(prod):
    """还没认可、也没在本片登记过认可的项：{代号: 说明}。"""
    m = prod.meta
    found = {}
    if not production.style_approved(prod.style):
        found['style:' + m['style']] = f"做法“{prod.style['name']}”（还没有定稿的老祖视频）"
    music, unknown = _music(prod)
    if unknown:
        found['music:未登记'] = unknown
    for aid in sorted(music):
        a = assets.load(aid)
        if a['status'] != '已认可':
            found[aid] = f"{assets.TYPES[aid[:2]]} {aid}“{a['name']}”（{a['status']}）"
    covered = m.get('sample', {})
    return {k: v for k, v in found.items() if k not in covered}


def _music(prod):
    """(配乐资产, 没登记的说明)。"""
    m = prod.meta
    used = {m.get('soundtrack')}
    if 'file' in m['mix']:
        # 混音文件写明的才是实际会合成的那版，和 soundtrack 对不上时两个都要过关
        cfg = prod.file(m['mix'].get('score', '混音.json'))
        if cfg.is_file():
            used.add(json.loads(cfg.read_text()).get('asset'))
        elif (m['mix'].get('ambience_only') is True and set(m['mix']) == {'file', 'ambience_only'}
              and not m.get('soundtrack') and m['mix']['file'].lower().endswith('.wav')):
            # 只有以登记过的现场声为原料的独立混音才不需要挑配乐。
            ids = m.get('assets', [])
            effects = [aid for aid in ids if aid.startswith('SX')]
            if effects and not any(aid.startswith('MU') for aid in ids):
                for aid in effects:
                    assets.usable(aid)
                return set(), None
    used.discard(None)
    if used:
        return used, None
    if 'build' in m['mix']:
        cfg = json.loads(prod.file(m['mix']['build']).read_text())
        if 'score' in cfg or 'underlay' in cfg:
            return ({cfg['asset']}, None) if cfg.get('asset') else (set(), '配乐没有登记成资产')
        bed = cfg.get('bed')
        if not bed:
            return set(), None
        if bed.get('asset'):
            return {bed['asset']}, None
    return set(), '配乐没有登记成资产'


def require(prod):
    left = pending(prod)
    if left:
        raise NotApproved(f"{prod.id} 还没过小样关：{'、'.join(left.values())}。先用 sample 出小样给用户看，"
                          '用户同意后登记，再出整片')


def audition(prod, names, out, start):
    """几版配乐各出一段试听，响度对齐到最轻的那版（只降不升，不会破音）。返回 {资产编号: [混音文件名, 曲谱指纹]}。"""
    from engine.audio import loudness, score, song
    if 'file' not in prod.meta['mix']:
        raise ValueError('多版试听只支持没有旁白、按拍走的片子')
    options = {}
    for name in names:
        cfg = json.loads(prod.file(name).read_text())
        aid = cfg.get('asset')
        if not aid:
            raise ValueError(f'{name} 没写 asset（配乐资产编号），用户选了也对不上是哪一版')
        assets.usable(aid)
        if aid in options:
            raise ValueError(f'{name} 和 {options[aid][0]} 都写着 {aid}')
        x = song.compose(cfg, prod.duration)
        a = round(max(0, min(start, len(x) / score.R - LISTEN)) * score.R)
        clip = x[a:a + LISTEN * score.R]
        path = score.write(clip, out / f'配乐-{aid}.m4a')
        options[aid] = name, fingerprint(cfg), clip, path, loudness.measure(path)[0]
    if len(options) < 2:
        raise ValueError('试听至少要给两版')
    target = min(level for *_, level in options.values())
    for *_, clip, path, level in options.values():
        score.write(clip, path, 10 ** ((target - level) / 20))
    return {aid: [name, mark] for aid, (name, mark, *_) in options.items()}


def fingerprint(cfg):
    from engine.audio import song
    return hashlib.sha256(json.dumps(song.body(cfg), sort_keys=True).encode()).hexdigest()


def build(prod, stills=None, span=None, music=None, log=print):
    from contextlib import closing

    import cv2

    if 'sample_plate' in prod.meta:
        from importlib import import_module
        if music:
            raise ValueError('独立底片已配好同期声，不能替换配乐')
        finish = import_module(f"styles.{prod.meta['style']}.finish")
        return finish.build_sample(prod, stills, span, log)

    from engine.build import Film
    if music and not prod.file(prod.meta['mix'].get('file', '.')).exists():
        from engine.audio import song
        song.build(prod)  # 新片还没合成过配乐，先有一份才能出画面
    film = Film(prod)
    end = film.duration
    stills = stills or [end / 6, end / 2, end * 5 / 6]
    span = span or (0, min(10, end))
    if span[1] - span[0] > LONGEST:
        raise ValueError(f'动作小样最长 {LONGEST} 秒，现在是 {span[1] - span[0]:g} 秒')
    film.between(*span)
    fps = film.canvas['fps']
    if any(not 0 <= s < end for s in stills):
        raise ValueError(f'定调画面的时刻要在 0-{end:g} 秒之内')
    out = prod.out / '小样'
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob('定调-*.png'), *out.glob('配乐-MU*.m4a'), out / '动作.mp4', out / '声音.m4a', out / '小样.json']:
        old.unlink(missing_ok=True)
    want = sorted({min(round(s * fps), len(film.ticks) - 1) for s in stills})
    with closing(film.frames([film.ticks[n] for n in want])) as frames:
        for n, (_, _, f) in enumerate(frames, 1):
            cv2.imwrite(str(out / f'定调-{n}.png'), f)
    film.clip(out / '动作.mp4', *span)
    a = max(0, min(span[0], end - LISTEN))
    sp.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(a), '-t', str(min(LISTEN, end)), '-i', str(film.audio),
            '-vn', '-c:a', 'aac', '-b:a', '160k', str(out / '声音.m4a')], check=True)
    options = audition(prod, music, out, span[0]) if music else {}
    return record(prod, out, stills, span, options, log)


def record(prod, out, stills, span, options, log):
    """两种取帧方式共用的待审清单，只有 approve 才能登记认可。"""
    left = pending(prod)
    if options:
        left = {k: v for k, v in left.items() if not k.startswith(('MU', 'music:'))}
    (out / '小样.json').write_text(json.dumps({'pending': left, 'music': options, 'stills': stills, 'range': span}, ensure_ascii=False, indent=1) + '\n')
    log(f'{prod.id}《{prod.title}》小样：{out}')
    if options:
        log('请用户挑配乐：' + '、'.join(f"{a}“{assets.load(a)['name']}”" for a in options))
    log('请用户看：' + ('、'.join(left.values()) or ('只需要挑配乐' if options else '没有新东西，不用过关')))
    return out


def approve(prod, words, pick=None, log=print):
    """见代码。"""
    shown = prod.out / '小样' / '小样.json'
    if not words.strip():
        raise ValueError('要写上用户同意的原话')
    if not shown.is_file():
        raise ValueError(f'{prod.id} 还没出过小样，不能登记认可')
    data = json.loads(shown.read_text())
    seen, options = dict(data['pending']), data.get('music', {})
    if options and pick not in options:
        raise ValueError(f"这份小样有几版配乐，要用 --pick 写明用户选了哪一版：{'、'.join(options)}")
    if pick and not options:
        raise ValueError('这份小样没有几版配乐可选')
    fresh = None
    if pick:
        name, mark = options[pick]
        cfg = json.loads(prod.file(name).read_text())
        if cfg.get('asset') != pick or fingerprint(cfg) != mark:
            raise ValueError(f'{name} 在出小样之后改过，用户听的不是这一版，要重新出小样')
        a = assets.usable(pick)
        seen[pick] = f"配乐 {pick}“{a['name']}”"
        from engine.audio import score, song
        prod.meta['soundtrack'] = pick
        prod.meta['mix'] = {**prod.meta['mix'], 'score': name}
        prod.meta['bpm'] = song.bpm(cfg)
        # 先合成到旁边，登记写好了再换上，中途出错不会留下对不上的配乐
        fresh = score.write(song.compose(cfg, prod.duration), prod.file('.选中的配乐.m4a'))
    note = f'{date.today().isoformat()} {words.strip()}'
    prod.meta['sample'] = {**prod.meta.get('sample', {}), **{k: note for k in seen}}
    try:
        prod.file('production.json').write_text(json.dumps(prod.meta, ensure_ascii=False, indent=1) + '\n')
        if fresh:
            os.replace(fresh, prod.file(prod.meta['mix']['file']))
            song.stamp(prod, cfg)
    finally:
        if fresh:
            fresh.unlink(missing_ok=True)
    log(f"{prod.id} 已登记认可：{'、'.join(seen.values()) or '无新项'}")
    left = pending(prod)
    if left:
        log('仍未过关：' + '、'.join(left.values()))


def main(pid, stills=None, span=None, words=None, music=None, pick=None):
    from engine.production import Production
    prod = Production(pid)
    if words is not None:
        approve(prod, words, pick)
    else:
        build(prod, stills, span, music)
    return 0
