"""资产库：assets/<编号>/asset.json。

编号 = 类型前缀 + 三位序号（CH 角色、VO 音色、PR 道具、BG 背景、UI 界面套件、MO 动作、MU 配乐、
SX 音效、LX 读音词典、CV 封面），一经分配永不更改、永不复用。状态：候选 / 已认可 / 已否决 / 停用。
图集（assets/sheets/）里每一格写明它属于哪个资产；资产记录里写名称、来源、授权、用在了哪些片。

命令（python -m engine assets …）：
  list [类型]      列出资产
  show <编号>      看一条
  check            检查编号、状态、引用是否齐全
  （配乐另有 python -m engine music list|hear）
  usage            按各片实际用到的贴纸，重算每个资产的 used_in
"""
import json
import re
from pathlib import Path

from engine import ROOT

ASSETS = ROOT / 'assets'
TYPES = {'CH': '角色', 'VO': '音色', 'PR': '道具', 'BG': '背景', 'UI': '界面套件', 'MO': '动作',
         'MU': 'BGM', 'SX': '音效', 'LX': '读音词典', 'CV': '封面'}
PICK = ('VO', 'MU')   # 只有音色和配乐有“候选 / 已认可”的挑选流程；角色、道具、背景等不设待认可状态
STATUS = ('候选', '已认可', '已否决', '停用')
ID = re.compile(r'^(%s)\d{3}$' % '|'.join(TYPES))


def path(aid):
    return ASSETS / aid / 'asset.json'


def load(aid):
    p = path(aid)
    if not p.is_file():
        raise KeyError(f'资产库里没有 {aid}')
    return json.loads(p.read_text())


def save(record):
    p = path(record['id'])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n')


def all(kind=None):
    for p in sorted(ASSETS.glob('*/asset.json')):
        if ID.match(p.parent.name) and (kind is None or p.parent.name.startswith(kind)):
            yield json.loads(p.read_text())


def usable(aid):
    """被否决或停用的资产不再拿出来用。"""
    a = load(aid)
    if a['status'] in ('已否决', '停用'):
        raise ValueError(f"资产 {aid}（{a['name']}）状态是“{a['status']}”，不能再用")
    return a


# ---------- 命令 ----------

REQUIRED = ('id', 'type', 'name', 'status', 'source', 'license', 'used_in')


def check():
    """返回问题列表。"""
    from engine.render2d import sheets
    problems = []
    ids = set()
    for p in sorted(ASSETS.glob('*/asset.json')):
        a = json.loads(p.read_text())
        aid = p.parent.name
        ids.add(aid)
        if not ID.match(aid) or a.get('id') != aid:
            problems.append(f'{aid}：目录名和编号不符或编号格式不对')
        for k in REQUIRED:
            if k not in a:
                problems.append(f'{aid}：缺 {k}')
        if a.get('status') not in STATUS:
            problems.append(f"{aid}：状态“{a.get('status')}”不在 {STATUS} 里")
        if a.get('type') != aid[:2]:
            problems.append(f'{aid}：type 和前缀不一致')
        if aid.startswith('VO'):
            from engine.voice.providers import REGISTRY
            if a.get('provider') not in REGISTRY:
                problems.append(f"{aid}：服务“{a.get('provider')}”没有登记")
            for k in ('model', 'voice_id'):
                if not a.get(k):
                    problems.append(f'{aid}：缺 {k}')
        if aid.startswith('CV') and not a.get('file'):
            problems.append(f'{aid}：缺 file（封面图）')
        if a.get('file') and not (p.parent / a['file']).is_file():
            problems.append(f"{aid}：文件 {a['file']} 不在")
    for sp in sorted(sheets.SHEETS.glob('*.json')):
        for n, c in json.loads(sp.read_text()).get('cells', {}).items():
            if c.get('asset') and c['asset'] not in ids:
                problems.append(f"图集 {sp.stem} 第 {n} 格指向不存在的资产 {c['asset']}")
    for pj in sorted((ROOT / 'productions').glob('*/production.json')):
        m = json.loads(pj.read_text())
        refs = list(m.get('voice', {}).get('cast', {}).values()) + m.get('voice', {}).get('lexicons', [])
        style = json.loads((ROOT / 'styles' / m['style'] / 'style.json').read_text()) if m.get('style') else {}
        refs.extend(r for r in [m.get('ui'), m.get('soundtrack'), style.get('background'), style.get('support')] if r)
        refs.extend(m.get('characters', []))
        refs.extend(m.get('assets', []))
        mix = pj.parent / m.get('mix', {}).get('build', '-')
        if mix.is_file():
            bed = json.loads(mix.read_text()).get('bed', {}).get('asset')
            refs += [bed] if bed else []
        for r in refs:
            if r not in ids:
                if m.get('status') not in ('已废弃', '定稿'):
                    problems.append(f"{m['id']} 引用了不存在的资产 {r}")
            elif m.get('status') not in ('已废弃', '定稿') and load(r)['status'] in ('已否决', '停用'):
                problems.append(f"{m['id']} 引用了{load(r)['status']}的资产 {r}")
    return problems


def effect_names(cfg):
    """按混音文件引用的原名查音效。老片的逐句提示与同名的按拍音效分开。"""
    for block in (cfg, cfg.get('score', {}), cfg.get('song', {})):
        for key in ('hits', 'cues'):
            for cue in block.get(key, []):
                if isinstance(cue, dict):
                    yield 'synth:' + cue['kind']
                else:
                    yield cue[1]
    for key in ('effects', 'ambience'):
        for item in cfg.get(key, []):
            yield item[2]
    if cfg.get('line_cues'):
        yield 'synth:line_cues'


def used_effects(meta, folder, effects):
    """从现有混音与动作音效记录找 SX 编号，不需要重新合成声音。"""
    refs = set()
    mix = meta.get('mix', {})
    file = mix.get('build') or mix.get('score') or ('混音.json' if 'file' in mix else None)
    if file and (folder / file).is_file():
        cfg = json.loads((folder / file).read_text())
        refs.update(effects[k] for k in effect_names(cfg) if k in effects)
    log = ROOT / 'out' / meta['id'] / '混音-音效.json'
    if meta.get('style') == 'zhapi' and log.is_file():
        from styles.zhapi.staging import ALIAS
        for event in json.loads(log.read_text())['effects']:
            key = ALIAS.get(event[1], event[1])
            aid = effects.get('zhapi:' + key, effects.get(key))
            if aid:
                refs.add(aid)
    return refs


def usage():
    """按各片实际用到的东西，重算每个资产的 used_in（Kinora 以外的记录原样保留）。返回 {资产: [片]}。"""
    from engine.render2d import sheets
    found = {}
    effects = {a['effect']: a['id'] for a in all('SX') if a.get('effect')}
    for pj in sorted((ROOT / 'productions').glob('*/production.json')):
        m = json.loads(pj.read_text())
        pid = m['id']
        style = json.loads((ROOT / 'styles' / m['style'] / 'style.json').read_text()) if m.get('style') else {}
        voice = {**style.get('voice', {}), **m.get('voice', {})}  # 风格里固定了音色的，单片不用再写
        refs = set(voice.get('cast', {}).values()) | set(m.get('voices', {}).values())
        refs |= set(voice.get('lexicons', []))
        refs |= {style.get('background'), style.get('support'), m.get('soundtrack'), m.get('ui')} - {None}
        refs |= set(m.get('characters', [])) | set(m.get('assets', []))
        refs |= used_effects(m, pj.parent, effects)
        mix = pj.parent / m.get('mix', {}).get('build', '-')
        if mix.is_file():
            refs |= {json.loads(mix.read_text()).get('bed', {}).get('asset')} - {None}
        shots = ROOT / 'out' / pid / '镜头.json'
        if shots.is_file():
            for s in json.loads(shots.read_text())['shots']:
                for code in s['stickers']:
                    name = m['sheets'].get(code[0])
                    cell = sheets.info(name).get('cells', {}).get(code[1:], {}) if name else {}
                    if cell.get('asset'):
                        refs.add(cell['asset'])
        for r in refs:
            found.setdefault(r, set()).add(pid)
    for a in all():
        kinora = {u for u in a.get('used_in', []) if re.match(r'^V\d{3}$', u)}
        keep = [u for u in a.get('used_in', []) if u not in kinora]
        new = keep + sorted(found.get(a['id'], set()))
        if new != a.get('used_in'):
            a['used_in'] = new
            save(a)
    return {k: sorted(v) for k, v in sorted(found.items())}


def main(action='list', ref=None):
    if action == 'list':
        for a in all(ref):
            print(f"{a['id']}  {TYPES[a['id'][:2]]}  {a['status']}  {a['name']}  {'、'.join(a.get('used_in', []))}")
    elif action == 'show':
        print(json.dumps(load(ref), ensure_ascii=False, indent=1))
    elif action == 'check':
        problems = check()
        for p in problems:
            print(p)
        print(f'资产库检查：{len(problems)} 个问题')
        return 1 if problems else 0
    elif action == 'usage':
        for aid, pids in usage().items():
            print(aid, '、'.join(pids))
    return 0
