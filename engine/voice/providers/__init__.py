"""已登记的配音服务。

这里是配音服务的唯一入口。只登记真正的配音服务；系统朗读（Mac 的 say 等）永远不登记，
也不做“服务用不了时的备用”。新接一家：写好 providers/<名字>.py，在 REGISTRY 里加一行。
"""
import importlib

from ..base import Unavailable

REGISTRY = {
    'qwen': 'engine.voice.providers.qwen:Qwen',
}

# 测试时可以临时登记假服务（tests/ 里用），假服务出的录音不能进成片，质检会拦。
_extra = {}
_cache = {}


def names():
    return sorted({*REGISTRY, *_extra})


def get(name):
    if name in _extra:
        return _extra[name]
    if name not in REGISTRY:
        raise Unavailable(f'配音服务 {name!r} 没有登记（已登记：{"、".join(names())}）。'
                          '不能用系统朗读代替，先在 engine/voice/providers 接入这家服务。')
    if name not in _cache:
        module, cls = REGISTRY[name].split(':')
        _cache[name] = getattr(importlib.import_module(module), cls)()
    return _cache[name]


def register_for_tests(provider):
    """只给测试用。登记的服务名必须以 test- 开头，质检会把这类录音当作不合格来源。"""
    if not provider.name.startswith('test-'):
        raise ValueError('测试用的配音服务名字必须以 test- 开头')
    _extra[provider.name] = provider


def unregister_for_tests(name):
    _extra.pop(name, None)
