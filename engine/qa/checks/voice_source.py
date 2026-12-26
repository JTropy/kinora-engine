"""配音来源：配音只能来自工具箱里登记的服务，绝不能是 Mac 的 say 等系统朗读。

三层：
1. 来历：录音锁里每句的录音都在录音库里，录音出自已登记、非测试的服务，和音色资产的服务、音色 ID 对得上；
   混音清单里用到的录音都在锁里。
2. 代码：片子目录、引擎和风格模板的代码里不能调用系统朗读（say、NSSpeechSynthesizer、AVSpeechSynthesizer、
   pyttsx3、espeak 等），也不能在登记的适配器以外直接用别的 TTS 库。Python 用语法树判断，注释和说明文字不算。
3. 文件：工程、录音库、资产库里不能有 AIFF（say 默认输出的格式）。

"""
import ast
import json
import re
from pathlib import Path

import engine
from engine import ROOT, assets
from engine.qa import FAIL, PASS, Result
from engine.voice.providers import REGISTRY

NAME = '配音来源'
SYSTEM_TTS_NAMES = {'NSSpeechSynthesizer', 'AVSpeechSynthesizer', 'AVSpeechUtterance'}
TTS_MODULES = {'pyttsx3', 'gtts', 'edge_tts', 'TTS', 'espeak', 'espeakng', 'py_espeak_ng', 'macspeech'}
# say 出现在命令的位置：行首、分隔符或管道之后、$( 之后，或 do/then/sudo/xargs 等之后
_SAY_AT = r'(?:^\s*|[;&|({`]\s*|\$\(\s*|\b(?:do|then|else|exec|xargs|nohup|time|sudo|command|env)\s+)(?:/usr/bin/)?say'
# 脚本里：say 后面跟什么都算
SHELL_SAY = re.compile(_SAY_AT + r'(?=\s|$|[;&|)])')
# Python 字符串（可能是交给 shell 的命令行）：say 后跟选项、引号、变量、中文，或者整串就是 say
SAY_CMD = re.compile(_SAY_AT + r'(?:\s+[-"\'$]|\s+[^\x00-\x7f]|\s*$|\s*[;&|])')
AUDIO_SUFFIX = {'.aif', '.aiff', '.aifc', '.caf'}
CODE_SUFFIX = {'.py', '.sh', '.zsh', '.bash', '.command'}


def _is_say(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and \
        node.value.strip() in ('say', '/usr/bin/say')


STRING_TESTS = {'startswith', 'endswith', 'find', 'rfind', 'index', 'rindex', 'count', 'partition', 'split'}
RUNNERS = {'system', 'popen', 'run', 'call', 'check_call', 'check_output', 'Popen', 'getoutput',
           'getstatusoutput', 'create_subprocess_shell', 'create_subprocess_exec'}


def _call_name(call):
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ''


def _leading_text(node):
    """字符串或 f-string 开头的固定文字。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return node.values[0].value
    return ''


def scan_python(src, where=''):
    """返回 [(行号, 说明)]。"""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [(e.lineno or 0, f'{where} 解析不了，没法确认有没有调用系统朗读')]
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    checks = set()          # x in ('say', ...)、x == 'say'、s.startswith('say ') 是判断，不是运行命令
    for node in ast.walk(tree):
        sides = []
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in STRING_TESTS:
            sides = node.args
        for side in sides:
            checks.add(id(side))
            if isinstance(side, (ast.List, ast.Tuple, ast.Set)):
                checks.update(id(e) for e in side.elts)
    found = []
    for node in ast.walk(tree):
        if id(node) in checks:
            continue
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and _is_say(node.elts[0]):
            found.append((node.lineno, '把 say 当命令运行'))
        elif isinstance(node, ast.Call) and node.args and id(node.args[0]) not in checks and _is_say(node.args[0]):
            found.append((node.lineno, '把 say 当命令运行'))
        elif isinstance(node, ast.Call) and node.args and _call_name(node) in RUNNERS \
                and _leading_text(node.args[0]).lstrip().startswith(('say ', '/usr/bin/say ')):
            found.append((node.lineno, '把 say 当命令运行'))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings \
                and SAY_CMD.search(node.value):
            found.append((node.lineno, '命令行字符串里调用 say'))
        elif isinstance(node, ast.Name) and node.id in SYSTEM_TTS_NAMES:
            found.append((node.lineno, f'用了系统朗读接口 {node.id}'))
        elif isinstance(node, ast.Attribute) and node.attr in SYSTEM_TTS_NAMES:
            found.append((node.lineno, f'用了系统朗读接口 {node.attr}'))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            for m in mods:
                if m.split('.')[0] in TTS_MODULES:
                    found.append((node.lineno, f'直接用了 TTS 库 {m}，没有走配音工具箱'))
    return sorted(set(found))


def scan_shell(src):
    found = []
    for n, line in enumerate(src.splitlines(), 1):
        s = line.split('#', 1)[0]
        if SHELL_SAY.search(s):
            found.append((n, '脚本里调用 say'))
    return found


def is_aiff(path):
    p = Path(path)
    if p.suffix.lower() in AUDIO_SUFFIX:
        return True
    try:
        head = p.read_bytes()[:12] if p.stat().st_size >= 12 else b''
    except OSError:
        return False
    return head[:4] == b'FORM' and head[8:12] in (b'AIFF', b'AIFC')


def scan_paths(paths, allow=()):
    """扫目录或文件。allow：允许直接用 TTS 库的目录（登记过的适配器）。返回 [(文件, 行号, 说明)]。"""
    out = []
    allow = [Path(a).resolve() for a in allow]
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob('*') if p.is_file())
        for f in files:
            if any(part in ('.venv', '.git', '__pycache__', 'out', '.cache') for part in f.parts):
                continue
            if is_aiff(f):
                out.append((str(f), 0, 'AIFF 音频（Mac say 的默认输出格式）'))
                continue
            suffix = f.suffix.lower()
            if suffix not in CODE_SUFFIX and not suffix.endswith('.txt'):
                continue
            try:
                src = f.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            if suffix == '.py' or f.name.endswith('.py.txt'):
                hits = scan_python(src, str(f))
                if any(str(f.resolve()).startswith(str(a)) for a in allow):
                    hits = [h for h in hits if 'TTS 库' not in h[1]]
            elif suffix in CODE_SUFFIX:
                hits = scan_shell(src)
            else:
                continue
            out += [(str(f), n, why) for n, why in hits]
    return out


def provenance(prod):
    """录音锁、录音库、音色资产、混音清单之间的来历核对。返回问题列表。"""
    from engine.voice import lines
    from engine.voice.store import Store
    store = Store()
    problems = []
    locked = lines.lock(prod)
    if not locked:
        return ['没有录音锁：这部片的配音不是经配音工具箱合成或导入的，来历查不了']
    for line in prod.script():
        entry = locked.get(str(line['id']))
        if not entry:
            problems.append(f"第 {line['id']} 句没有锁定录音")
            continue
        take = entry['take']
        if not store.has(take):
            problems.append(f"第 {line['id']} 句的录音 {take} 不在录音库里")
            continue
        info = store.meta(take)
        prov = info.get('provider', '')
        if prov not in REGISTRY:
            problems.append(f"第 {line['id']} 句的录音出自未登记的服务“{prov}”")
            continue
        try:
            voice = assets.load(info.get('voice') or entry.get('voice'))
        except KeyError as e:
            if prod.meta.get('status') != '定稿':
                problems.append(f"第 {line['id']} 句：{e}")
            continue
        if voice.get('provider') != prov:
            problems.append(f"第 {line['id']} 句：音色 {voice['id']} 属于 {voice.get('provider')}，录音却出自 {prov}")
        req_voice = (info.get('request') or {}).get('input', {}).get('voice')
        if req_voice and req_voice != voice.get('voice_id'):
            problems.append(f"第 {line['id']} 句：录音请求里的音色和音色资产 {voice['id']} 对不上")
    manifest = prod.out / '混音清单.json'
    if manifest.is_file():
        used = {p['take'] for p in json.loads(manifest.read_text())['placements']}
        stray = used - {e['take'] for e in locked.values()}
        if stray:
            problems.append(f'混音用了 {len(stray)} 条不在录音锁里的录音')
    return problems


def run(prod):
    root, code = ROOT, Path(engine.__file__).resolve().parent
    hits = scan_paths([prod.dir, code, root / 'styles', root / 'takes', root / 'assets'],
                      allow=[code / 'voice' / 'providers'])
    findings = [f'{Path(f).relative_to(root) if f.startswith(str(root)) else f}:{n} {why}' for f, n, why in hits]
    if 'file' in prod.meta.get('mix', {}):
        findings_prov = []
        note = '混音是现成文件，逐句录音的来历无从核对（只查了代码和文件）'
    else:
        findings_prov = provenance(prod)
        note = ''
    findings += findings_prov
    if findings:
        return Result(NAME, FAIL, f'{len(findings)} 处问题', findings, note)
    ok = '代码和文件里没有系统朗读' + ('' if note else '，每句录音都出自登记的服务、和音色资产对得上')
    return Result(NAME, PASS, ok, [], note)
