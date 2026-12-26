"""一部片的工程：productions/<编号>/。

production.json 写明：编号、片名、风格、画幅、时长、贴纸代号对应的图集、剧本和时间轴文件、
混音从哪来（现成文件，或由 engine.audio 按 混音.json 合成）。镜头脚本 shots.py 提供 setup(ctx)，
返回 draw(i, t, p, d, now)。"""
import importlib.util
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from engine import ROOT

PRODUCTIONS = ROOT / 'productions'
OUT = ROOT / 'out'


def style_config(name):
    return json.loads((ROOT / 'styles' / name / 'style.json').read_text())


def style_approved(style):
    """视频即风格：做法不单独审，老祖视频（style.json 的 ancestor，这种做法的第一部片）定稿就算认可。
    用户亲口认可过的（status 为已认可）不用等定稿；否决了的、停用了的，老祖定过稿也不算。"""
    if style.get('status') in ('已认可', '已否决', '停用'):
        return style['status'] == '已认可'
    f = PRODUCTIONS / (style.get('ancestor') or '-') / 'production.json'
    return f.is_file() and json.loads(f.read_text()).get('status') == '定稿'


class Production:
    def __init__(self, pid):
        self.id = pid
        self.dir = PRODUCTIONS / pid
        if not (self.dir / 'production.json').is_file():
            raise FileNotFoundError(f'没有这部片：{pid}（productions/{pid}/production.json 不存在）')
        self.meta = json.loads((self.dir / 'production.json').read_text())
        if not self.meta.get('style'):
            where = self.meta.get('archive')
            raise ValueError(f'{pid} 没有风格模板' + (f'，是归档在 {where} 的旧工程，重建进 Kinora 之前不能在这里出片'
                                                   if where else '，在 production.json 里写上 style'))
        self.style = style_config(self.meta['style'])
        self.out = OUT / pid
        self._mix = None

    @property
    def title(self):
        return self.meta['title']

    @property
    def canvas(self):
        return {**self.style['canvas'], **self.meta.get('canvas', {})}

    @property
    def duration(self):
        return self.meta['duration']

    def file(self, name):
        return self.dir / name

    def script(self):
        return json.loads(self.file(self.meta['script']).read_text())['lines']

    def timing(self):
        """每句 [开始秒, 换句点秒]。现成的时间轴文件直接读；写了 bpm 的按剧本的拍数换算；混音由 engine.audio 合成的，时间轴跟着混音排出来。"""
        if 'timing' in self.meta:
            return json.loads(self.file(self.meta['timing']).read_text())['shots']
        lines = self.script()
        if 'bpm' in self.meta:  # 按音乐卡点的片子，剧本里写的是拍数
            at = [self.at(line['beat']) for line in lines] + [self.duration]
            return [[a, (a + b) / 2] for a, b in zip(at, at[1:])]
        self.mix()
        return json.loads((self.out / '时间轴.json').read_text())['shots']

    def at(self, beat):
        """第几拍在几秒。用现成的歌时按歌里实际的拍点走。"""
        from engine.audio import song
        cfg = song.config(self)
        if 'song' not in cfg:
            return beat * (60 / self.meta['bpm'])
        return song.when(song.grid(cfg)[0], beat)

    def beats_since(self):
        """返回函数 (这一句已过的秒数, 全片秒数) → 这一句已过的拍数。旁白片没有 bpm，直接用秒。"""
        from engine.audio import song
        cfg = song.config(self)
        if 'song' not in cfg and 'bpm' not in self.meta:
            return lambda t, now: t
        if 'song' not in cfg:
            beat = self.meta['bpm'] / 60
            return lambda t, now: t * beat
        times = song.grid(cfg)[0]
        return lambda t, now: song.beat_at(times, now) - song.beat_at(times, now - t)

    def shots(self):
        lines, timing = self.script(), self.timing()
        if len(lines) != len(timing):
            raise ValueError(f'剧本 {len(lines)} 句，时间轴 {len(timing)} 个镜头，对不上')
        return [(a, b, line['id'], line['text']) for line, (a, b) in zip(lines, timing)]

    def mix(self):
        """混好的声音文件。现成的直接用；要合成的交给 engine.audio.mix（按 混音.json 和录音锁）。"""
        if self._mix is None:
            m = self.meta['mix']
            if 'file' in m:
                from engine.audio import song
                song.fresh(self)
                self._mix = self.file(m['file'])
            else:
                from engine.audio import mix
                self._mix = mix.build(self)
            if self.style.get('foley'):                    # 风格按画面里的动作自动配的脚步、摔倒等音效，叠在混音上
                self._mix = import_module(self.style['foley']).sound(self, self._mix)
        return self._mix

    def module(self, name):
        path = self.file(name + '.py')
        spec = importlib.util.spec_from_file_location(f'productions_{self.id}_{name}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def context(self, audio):
        from engine.audio.envelope import loudness
        from engine.render2d import Art, Puppeteer, fonts
        fonts.use(self.meta.get('fonts', 'open'))
        art = Art(self.meta['sheets'])
        puppet = Puppeteer(art, art.poses(), loudness(audio))
        return SimpleNamespace(production=self, art=art, puppet=puppet, style=self.style)
