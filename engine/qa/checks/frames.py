"""重复帧、重复构图。

重复帧：动画要流畅，不能低帧率凑数，也不能大段画面不动。成片解码成 160×90 灰度，相邻两帧的平均像素差
小于 0.15 记为“没动”。编码噪声会让完全相同的画面解码出来也不同，所以不用帧指纹判断。
- 奇偶帧（或每三帧）里“没动”的比例相差超过 30%：画面其实是 15（或 10）帧/秒，每帧重复了两（三）次。
- 超过 60% 的帧没动：大部分时间是静止画面。
- 最长一段一动不动超过 3 秒：列出来给人看。

重复构图（半自动）：出片时记下每个半句的关键帧画了哪些贴纸（镜头.json）。贴纸组合完全相同、
又不挨着的两个镜头列出来；同一张道具贴纸出场太多次也列出来。是不是真的“偷懒重复”，对着联系表由人判断。
按“同样的贴纸摆在同样位置”量，复用程度差不多。所以这一项不自动判不通过。
"""
import json
import subprocess as sp
from collections import Counter

import numpy as np

from engine.qa import FAIL, PASS, REVIEW, Result

W, H = 160, 90


def motion(path):
    """成片每对相邻帧的平均像素差（0–255）。"""
    b = sp.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'scale={W}:{H}:flags=area,format=gray',
                '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
    v = np.frombuffer(b, np.uint8).reshape(-1, H, W).astype(np.float32)
    return np.abs(np.diff(v, axis=0)).mean((1, 2))


def held_report(mad, fps=30, still=.15, cadence=.3, frozen_share=.6, longest=3.):
    held = np.asarray(mad) < still
    findings, status = [], PASS
    for step, name in ((2, f'{fps // 2}'), (3, f'{fps // 3}')):
        shares = [held[k::step].mean() for k in range(step)]
        if max(shares) - min(shares) > cadence:
            findings.append(f'画面其实是 {name} 帧/秒：每 {step} 帧里有一帧在动，其余重复（相位差 {max(shares) - min(shares):.0%}）')
            status = FAIL
            break
    if held.mean() > frozen_share:
        findings.append(f'{held.mean():.0%} 的帧一动不动')
        status = FAIL
    run = best = end = 0
    for i, h in enumerate(held):
        run = run + 1 if h else 0
        if run > best:
            best, end = run, i
    if best / fps > longest:
        findings.append(f'最长一段 {best / fps:.1f} 秒一动不动（{(end - best + 1) / fps:.1f}–{(end + 1) / fps:.1f} 秒）')
        status = REVIEW if status == PASS else status
    summary = f'{held.mean():.0%} 的帧几乎没动，最长静止 {best / fps:.1f} 秒' + ('' if status == PASS else '')
    return status, summary, findings


def run_held(prod):
    video = prod.out / f'{prod.id} {prod.title}.mp4'
    if not video.is_file():
        return Result('重复帧', REVIEW, '还没出片，先出片再查')
    status, summary, findings = held_report(motion(video), prod.canvas['fps'])
    return Result('重复帧', status, summary, findings)


def repeats(keyframes, min_stickers=2):
    """keyframes：镜头.json 的 keyframes。返回贴纸组合相同、又不相邻的镜头对。"""
    groups = {}
    for kf in keyframes:
        if len(kf['stickers']) >= min_stickers:
            groups.setdefault(tuple(kf['stickers']), []).append(kf)
    out = []
    for codes, kfs in groups.items():
        shots = sorted({kf['shot'] for kf in kfs})
        if len(shots) > 1 and max(b - a for a, b in zip(shots, shots[1:])) > 1:
            out.append((codes, [kf['line'] for kf in kfs], [kf['time'] for kf in kfs]))
    return out


def overused(shots, kinds=('P', 'O'), limit=8):
    """同一张道具贴纸出场的镜头数。返回 [(代号, 次数)]。"""
    c = Counter(code for s in shots for code in s['stickers'] if code[0] in kinds)
    return [(code, n) for code, n in c.most_common() if n > limit]


def run_composition(prod):
    path = prod.out / '镜头.json'
    if not path.is_file():
        return Result('重复构图', REVIEW, '还没出片，先出片再查')
    data = json.loads(path.read_text())
    reps = repeats(data['keyframes'])
    props = prod.meta.get('qa', {}).get('prop_letters', ['P', 'O'])
    over = overused(data['shots'], tuple(props))
    findings = [f"贴纸组合 {'+'.join(c)} 出现在第 {'、'.join(map(str, dict.fromkeys(lines)))} 句" for c, lines, _ in reps]
    findings += [f'道具 {code} 在 {n} 句里出场，看看是不是该画出不同状态' for code, n in over]
    status = REVIEW if findings else PASS
    summary = (f'{len(reps)} 组贴纸组合在不相邻的镜头里重复，{len(over)} 张道具出场偏多，对着联系表看'
               if findings else '没有贴纸组合完全相同的不相邻镜头')
    return Result('重复构图', status, summary, findings,
                  '半自动：用图像方法在历史样本（快节奏版 vs 磨砂修正版）上分不开，不自动判不通过。',
                  [str(prod.out / '联系表.jpg')])


def run_actions(prod):
    path = prod.out/'动作帧.json'
    if not path.exists():
        return Result('角色动作帧', FAIL, '未生成动作记录')
    rows = json.loads(path.read_text())
    n = sum(r['changes'] for r in rows)
    frames = sum(r['frames'] for r in rows)
    target = prod.meta.get('action_target',0)
    status = FAIL if frames != round(prod.duration*prod.canvas['fps']) or n < target else REVIEW
    return Result('角色动作帧', status, f'{frames} 帧中角色区域有 {n} 次有效变化，目标至少 {target} 次。',
                  limits='相邻帧在取景和字幕之前比较。同镜角色区域缩至 240×160，至少 96 个像素灰度差达到 4 计一次。'
                         '不含切镜首帧，包含局部骨骼运动和新绘表情；不能代表独立原画张数或证明动作自然。',
                  files=[str(path)])


def run_drawings(prod):
    from engine.render2d.exposure import audit
    root = prod.out/'动作画稿'
    if not (root/'曝光表.json').exists():
        return Result('独立画稿',FAIL,'缺少曝光表')
    n,issues = audit(root,round(prod.canvas['fps']*prod.duration))
    low,high = prod.meta['drawing_range']
    return Result('独立画稿',FAIL if issues or not low<=n<=high else REVIEW,
                  f'入片独立角色画稿 {n} 张，目标 {low}–{high} 张。',issues,
                  '逐张校验画稿文件，按合成前角色层的像素摘要去重；需另看动作幅度、表演和造型。',
                  [str(root/'曝光表.json')])
