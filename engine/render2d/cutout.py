"""从整张图集里切出单个贴纸，做成预乘 BGRA。

图集是 4×4 宫格的出图（白底、黑描边）。不同批次的图用不同的切法，
切法名写在图集的说明文件里（assets/sheets/<图集>.json 的 cutout 字段）：

"""
import cv2 as cv
import numpy as np
from scipy import ndimage as nd

from .canvas import prep


def cell(sheet, n, cols=4, rows=4):
    """取图集第 n 格（从 1 开始，按行数）。"""
    h, w = sheet.shape[:2]
    n -= 1
    x = n % cols
    y = n // cols
    return sheet[round(y * h / rows):round((y + 1) * h / rows), round(x * w / cols):round((x + 1) * w / cols)].copy()


def shadowed(a, threshold=209, bridges=()):
    """bridges：[(x0, y0, x1, y1, 线宽), …]，在描边缺口处补线，只用于算遮罩，
    防止纸张这类开口轮廓的内部被当成背景抠掉（道具透明）。"""
    contour = a.min(2) < threshold
    for x0, y0, x1, y1, width in bridges:
        cv.line(contour.view(np.uint8), (x0, y0), (x1, y1), 1, width)
    mask = nd.binary_fill_holes(contour)
    lab, _ = nd.label(mask)
    mask = ((np.bincount(lab.ravel())[lab] > 48) & mask).astype('uint8') * 255
    x, y, w, h = cv.boundingRect(mask)
    a = a[y:y + h, x:x + w]
    mask = mask[y:y + h, x:x + w]
    r = 600 / max(h, w)
    w, h = round(w * r), round(h * r)
    a = cv.resize(a, (w, h), interpolation=cv.INTER_LANCZOS4)
    mask = cv.resize(mask, (w, h), interpolation=cv.INTER_CUBIC)
    a[mask < 60] = 255
    a = cv.copyMakeBorder(a, 42, 42, 42, 42, cv.BORDER_CONSTANT, value=(255, 255, 255))
    mask = cv.copyMakeBorder(mask, 42, 42, 42, 42, cv.BORDER_CONSTANT, value=0)
    rim = cv.GaussianBlur(cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21))), (5, 5), .95)
    sh = cv.GaussianBlur(np.roll(rim, 12, 0), (55, 55), 12).astype(float) / 255 * .24
    opacity = rim.astype(float) / 255
    out = np.uint8(a * opacity[:, :, None] + np.array([55, 51, 19]) * ((1 - opacity) * sh)[:, :, None])
    return np.dstack([out, np.uint8(255 * (opacity + (1 - opacity) * sh))])


def flat(a, threshold=205, bridges=()):
    b = np.uint8(a.min(2) < threshold)
    for x0, y0, x1, y1, width in bridges:
        cv.line(b, (x0, y0), (x1, y1), 1, width)
    _, l, st, _ = cv.connectedComponentsWithStats(b)
    b[st[l, 4] < 80] = 0
    m = np.uint8(nd.binary_fill_holes(cv.morphologyEx(b, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)))) * 255
    x, y, w, h = cv.boundingRect(m)
    m = m[y:y + h, x:x + w]
    a = a[y:y + h, x:x + w]
    a[m == 0] = 255
    z = 570 / max(w, h)
    a = cv.resize(a, None, fx=z, fy=z, interpolation=cv.INTER_LANCZOS4)
    m = cv.resize(m, None, fx=z, fy=z, interpolation=cv.INTER_CUBIC)
    a = cv.copyMakeBorder(a, 40, 40, 40, 40, cv.BORDER_CONSTANT, value=(255, 255, 255))
    m = cv.copyMakeBorder(m, 40, 40, 40, 40, cv.BORDER_CONSTANT, value=0)
    m = cv.GaussianBlur(cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21))), (5, 5), 1)
    return prep(np.dstack([a, m]))


RECIPES = {'shadowed': shadowed, 'flat': flat}
