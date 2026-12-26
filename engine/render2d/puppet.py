"""分层贴纸人偶：把一张角色贴纸切成身体、头、手臂几层，按时间驱动点头、眨眼、口型和手势。

每个姿势的分层数据（脖子分界线、眼睛、嘴、手臂的转轴和轮廓）和动作习惯
存在图集说明文件里，见 assets/sheets/*.json 的 cells.<格号>.pose。坐标以
200×200 的姿势框为准。

动作习惯（pose.motion）：
- look_down：开场时低头看手里的东西。
- tilt：头部的专属动作，watch 看表、present 摊手讲解、sag 泄气。
- tilt_scale：头部摆动幅度的倍数，表情收着的姿势用 0.58。
- arm：手臂的专属动作，watch / present / press 按键 / type 打字 / swing 甩手走路 / lift 举起。
- arm_amp：手臂摆动幅度，默认 0.83。
- mouth：口型做法，patch 拉伸原画的嘴（默认）、drawn 小嘴改画、none 不动嘴。
- jaw：有胡子的角色填上唇线的纵坐标，只拉伸这条线以下的部分。
- head_clear_left：头部遮罩左侧清掉多少像素（400 像素框），用来修正发型和手臂相连的姿势。
"""
from math import sin

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .canvas import beat, over, tween

SKIN = (214, 235, 255, 255)
INK = (25, 19, 19, 255)
TONGUE = (94, 113, 241, 255)


class Pose:
    def __init__(self, data):
        self.edge = list(data['edge'])
        self.eyes = [tuple(e) for e in data.get('eyes', [])]
        self.mouth = tuple(data['mouth']) if data.get('mouth') else None
        self.arms = [(a[0], a[1], a[2], tuple(a[3])) for a in data.get('arms', [])]
        m = data.get('motion', {})
        self.look_down = m.get('look_down', False)
        self.tilt = m.get('tilt')
        self.tilt_scale = m.get('tilt_scale', 1)
        self.arm = m.get('arm')
        self.arm_amp = m.get('arm_amp', .83)
        self.mouth_style = m.get('mouth', 'patch')
        self.jaw = m.get('jaw')
        self.head_clear_left = m.get('head_clear_left', 0)


def cut(pose, img):
    """把贴纸切成 (身体, 头, [手臂…])，每层是 (图, 左上角 x, 左上角 y)。"""
    h, w = img.shape[:2]
    a = np.zeros((400, 400, 4), np.uint8)
    h, w = round(h * 400 / max(h, w)), round(w * 400 / max(h, w))
    a[(400 - h) // 2:(400 - h) // 2 + h, (400 - w) // 2:(400 - w) // 2 + w] = cv.resize(img, (w, h), interpolation=cv.INTER_AREA)
    boundary = pose.edge
    a[a[:, :, 3] < 99] = 0

    def mask(pts):
        m = np.zeros((400, 400), np.uint8)
        cv.fillPoly(m, [np.int32(pts).reshape(-1, 2) * 2], 255, cv.LINE_AA)
        return m

    head = mask([0, 0, 0, boundary[1]] + boundary + [200, boundary[-1], 200, 0])
    if pose.head_clear_left:
        head[:, 0:pose.head_clear_left] = 0
    am = [mask(pts) for x, y, r, pts in pose.arms]
    for m in am:
        head[m > 0] = 0
    body = a.copy()
    body[head > 0] = 0
    for m in am:
        body[m > 0] = 0

    def part(arr):
        x, y, w, h = cv.boundingRect(arr[:, :, 3])
        return arr[y:y + h, x:x + w].copy(), x / 2, y / 2

    def piece(m):
        z = a.copy()
        z[m == 0] = 0
        return part(z)

    # 身体层在头和手臂下面留出缝份，用邻近的不透明衣服像素补上
    dist, near = distance_transform_edt(body[:, :, 3] < 248, return_indices=True)
    overlap = (dist > 0) & (dist < 13) & (a[:, :, 3] > 220) & (body[:, :, 3] == 0)
    body[overlap] = body[near[0][overlap], near[1][overlap]]
    return part(body), piece(head), [piece(m) for m in am]


class Puppeteer:
    """art(code) 给出预乘 BGRA 贴纸；poses 是 code → Pose；loudness 是每帧（30 fps）的人声响度。"""

    def __init__(self, art, poses, loudness=None, skin=SKIN, ink=INK, tongue=TONGUE):
        self.art = art
        self.poses = poses
        self.loudness = loudness
        self.skin, self.ink, self.tongue = skin, ink, tongue
        self._cuts = {}

    def layers(self, k):
        if k not in self._cuts:
            self._cuts[k] = cut(self.poses[k], self.art(k))
        return self._cuts[k]

    def play(self, f, k, x, y, h, rev, t, seed, d, now, say, wobble=0):
        """在 (x, y) 画姿势 k，身高约 h 像素。rev 为真时水平翻转（面朝左）。
        t 是镜头内秒数，d 是相对换句点的秒数，now 是全片秒数；say 为真时按人声响度动嘴。
        seed 决定呼吸相位和眨眼时刻，同一镜头里的角色用同一个 seed 时靠 rev 错开。
        wobble 是整个人左右晃的幅度（度），只在个别镜头里用。"""
        if hasattr(self.art, 'touch'):
            self.art.touch(k)
        pose = self.poses.get(k)
        if pose is None:
            im = self.art(k)
            over(f, im, x, y, h * 1.135 * im.shape[1] / max(im.shape[:2]), 0, rev)
            return
        bd, eyes, mouth, arms = pose.edge, pose.eyes, pose.mouth, pose.arms
        base, head, parts = self.layers(k)
        z = h * 1.135 / 200
        side = -1 if rev else 1

        def render(part, px, py, angle=0, dy=0):
            im, ox, oy = part
            over(f, im, x + (px - 100) * side * z, y + (py - 100 + dy) * z, im.shape[1] * z / 2, angle * side, rev, 1,
                 ((px - ox) * 2 / im.shape[1], (py - oy) * 2 / im.shape[0]))

        phase = 0.29 * seed + rev * 2.7
        lead = t - .25 if d < 0 else d - .03
        gesture = beat(lead, .93) + .54 * beat(lead - 1, 1.08)
        nod = beat(lead - .04, .58) + .48 * beat(lead - .74, .52)
        lift = sin(3.6 * t + phase) * .55
        loud = self.loudness[min(len(self.loudness) - 1, round(now * 30))] if say else 0
        render(base, 100, 100)
        tilt = 1.25 * sin(2.1 * t + phase) - (5.7 if say else 3.4) * nod + 2.8 * gesture
        if pose.look_down:
            tilt -= 3.6 * tween((t - .28) / .57)
        if pose.tilt == 'watch':
            tilt = -1 - 6.2 * beat(t - .31, 1.69) - 4 * beat(d - .1, 1.42)
        elif pose.tilt == 'present':
            tilt += 3.6 * beat(lead - .08, .92)
        elif pose.tilt == 'sag':
            tilt -= 3 * tween(t / .85)
        if wobble:
            tilt += wobble * sin(3 * t)
        if pose.tilt_scale != 1:
            tilt *= pose.tilt_scale
        im, ox, oy = head
        blink = beat(t - (.66 + (seed * 7 % 9) * .094 + .31 * rev), .192) + beat(t - (2.86 + .51 * rev), .19)
        if blink or say:
            im = im.copy()
            skin, ink = self.skin, self.ink

            def pos(x, y):
                return round(2 * (x - ox)), round(2 * (y - oy))

            if blink:
                for ex, ey, rx, ry in eyes:
                    cx, cy = pos(ex, ey)
                    w = rx * 2 + 8
                    hh = ry * 2 + 4
                    if cy - hh < 0 or cx - w < 0:
                        continue
                    if blink < .13:
                        continue
                    top = round(cy - hh + hh * 1.37 * min(1, blink * 1.45))
                    m = np.zeros(im.shape[:2], np.uint8)
                    cv.ellipse(m, (cx, cy), (w, hh), 0, 0, 360, 255, -1)
                    if blink < .66:
                        m[top:] = 0
                    im[m > 0] = skin
                    if blink >= .66:
                        cv.ellipse(im, (cx, cy + 4), (w - 7, 5), -7, 4, 178, ink, 4, cv.LINE_AA)
                    else:
                        r = int((w - 3) * max(.3, 1 - ((top - cy) / hh) ** 2) ** .5)
                        cv.ellipse(im, (cx, top), (r, 3), 0, 0, 180, ink, 4, cv.LINE_AA)
            if say and mouth and pose.mouth_style != 'none':
                mx, my, rx, ry = mouth
                cx, cy = pos(mx, my)
                w, h0 = rx * 2 + 5, ry * 2 + 3
                patch = im[cy - h0:cy + h0, cx - w:cx + w]
                if pose.jaw is not None:
                    # 有胡子的角色：上唇线以上的墨线不动，只拉伸下面
                    y0 = round(2 * (pose.jaw - oy))
                    y1 = min(im.shape[0], cy + h0)
                    block = im[y0:y1, cx - w:cx + w]
                    length = len(block)
                    if length > 2:
                        raw = block.copy()
                        m = cv.dilate(np.uint8((raw[:, :, 0] < 148) & (raw[:, :, 3] > 225)), np.ones((3, 3), np.uint8))
                        block[m > 0] = skin
                        span = max(3, round(length * (.28 + .72 * loud)))
                        strip = cv.resize(raw, (2 * w, span), interpolation=cv.INTER_AREA)
                        use = cv.resize(m, (2 * w, span)) > 0
                        block[:span][use] = strip[use]
                elif rx <= 6 and pose.mouth_style == 'drawn':
                    cv.ellipse(im, (cx, cy), (rx * 2 + 4, ry * 2 + 3), -6, 0, 360, skin, -1, cv.LINE_AA)
                    if loud < .16:
                        cv.ellipse(im, (cx, cy - 1), (7, 4), -5, 8, 170, ink, 3, cv.LINE_AA)
                    else:
                        cv.ellipse(im, (cx, cy), (9, round(2 + 7 * loud)), -6, 0, 360, ink, -1, cv.LINE_AA)
                        cv.ellipse(im, (cx, cy + 2), (5, round(3 * loud)), 0, 0, 360, self.tongue, -1, cv.LINE_AA)
                elif patch.shape[:2] == (2 * h0, 2 * w):
                    raw = patch.copy()
                    # 从原画的墨线和舌头里取出嘴，和下巴分开
                    label = cv.connectedComponents(np.uint8((raw[:, :, 0] < 152) & (raw[:, :, 3] > 225)))[1]
                    code = label[h0, w]
                    if code == 0:
                        code = label[h0 + 1, w]
                    if code and (label == code).sum() < patch.shape[0] * patch.shape[1] * .82:
                        m = cv.dilate(np.uint8(label == code), np.ones((3, 3), np.uint8))
                        patch[m > 0] = skin
                        span = max(2, round(h0 * (.21 + .78 * loud)))
                        strip = cv.resize(raw, (w * 2, span * 2), interpolation=cv.INTER_AREA)
                        use = cv.resize(m, (w * 2, span * 2)) > 0
                        patch[h0 - span:h0 + span][use] = strip[use]
                        if rx <= 6 and loud > .21:
                            cv.ellipse(im, (cx, cy), (8, round(2 + 6 * loud)), -6, 0, 360, ink, -1, cv.LINE_AA)
                            cv.ellipse(im, (cx, cy + 2), (5, round(3 * loud)), 0, 0, 360, self.tongue, -1, cv.LINE_AA)
        render((im, ox, oy), bd[4], bd[5], tilt, lift + nod * 1.8)
        for (ax, ay, r, pts), piece in zip(arms, parts):
            v = gesture * (.9 if say else .58) + .095 * sin(t * 3.8 + phase)
            if pose.arm == 'watch':
                v = -.39 + .95 * beat(t - .28, 1.53) + .69 * beat(d - .06, 1.51)
            elif pose.arm == 'present':
                v = -.39 + 1.47 * beat(lead, 1.15) + .52 * beat(lead - 1.04, .84)
            elif pose.arm == 'press':
                v = -.7 * tween(d / .76)
            elif pose.arm == 'type':
                v = .55 * sin(14 * t)
            elif pose.arm == 'swing':
                v = sin(t * 7)
            elif pose.arm == 'lift':
                v = beat(t - .1, 1.36)
            render(piece, ax, ay, r * v * pose.arm_amp, 0)
