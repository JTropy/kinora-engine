"""配音供应商的统一接口。

新接一家服务：在 providers/ 下写一个模块，定义 Provider 的子类，实现 request / synthesize /
"""
import hashlib
import json
from dataclasses import dataclass, field


class Unavailable(RuntimeError):
    """配音服务用不了。消息写清原因和恢复办法。

    调用方不得捕获它之后改用别家服务或系统朗读，只能停下来把原因告诉用户。
    """


@dataclass
class Synthesis:
    """一次合成的结果。pcm 是 16 位小端单声道。words 是逐字（逐词）时间戳，毫秒：
    [{'text': '周六', 'begin_time': 120, 'end_time': 480}, …]。没有时间戳的服务给空列表，"""
    pcm: bytes
    rate: int
    words: list
    usage: dict = field(default_factory=dict)
    request_id: str = ''
    extra: dict = field(default_factory=dict)

    @property
    def seconds(self):
        return len(self.pcm) / 2 / self.rate


# 能力名。适配器在 capabilities 里声明自己支持哪些，工具箱按这个决定能不能用某个参数。
CAPABILITIES = {
    'word_timestamps': '返回逐字时间戳（排时间轴、字幕换句、口型都靠它）',
    'instruction': '接受自然语言的表演提示（语气、情绪、节奏）',
    'rate': '接受语速参数（合成时的语速，不是后期变速）',
    'seed': '接受随机种子，同样的请求能复现',
    'pronunciation': '接受读音纠正（多音字、专名）',
    'design': '能按文字描述设计新音色',
    'clone': '能按授权原声复刻音色',
}


class Provider:
    name = ''           # 登记名，也是录音库的子目录名，例如 'qwen'
    title = ''          # 给人看的名字，例如 '千问 TTS（阿里云百炼）'
    capabilities = frozenset()

    def request(self, voice, text, *, instruction=None, rate=None, seed=None, pronunciation=()):
        """组装一次合成请求（可 JSON 序列化的 dict，不含密钥）。voice 是音色资产的内容
        （assets/VO…/asset.json 读出来的 dict）。请求就是录音库的指纹来源：同样的请求，取同一条录音。"""
        raise NotImplementedError

    def synthesize(self, request):
        """真正调用服务，返回 Synthesis。用不了时抛 Unavailable。会产生费用。"""
        raise NotImplementedError

    def ready(self):
        """检查能不能用（密钥、网络等），不能用就抛 Unavailable。不产生费用。"""
        raise NotImplementedError

    def characters(self, request):
        """这次请求计费的字数，用来在批量合成前估算费用。"""
        return 0

    def key(self, request):
        """见代码。"""
        return fingerprint(request)

    def check_voice(self, voice):
        if voice.get('provider') != self.name:
            raise ValueError(f"音色 {voice.get('id')} 属于 {voice.get('provider')}，不能交给 {self.name} 合成")


def fingerprint(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
