"""多数字手写图像预处理：二值化 -> 连通域分割 -> 单个数字归一化为 MNIST 风格 28x28。"""
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _odd(v: int) -> int:
    v = int(v)
    return v if v % 2 == 1 else v + 1


def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """把背景为浅色、笔迹为深色的灰度图转换成白字黑底的二值图（255=笔迹）。"""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    side = _odd(max(21, min(gray.shape) // 8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))

    def _run(img: np.ndarray) -> np.ndarray:
        bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)  # 估计光照背景，抹掉深色笔迹
        norm = cv2.divide(img, np.maximum(bg, 1), scale=255)
        _, m = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return m

    ink = _run(gray)
    if (ink > 0).mean() > 0.5:  # 深底浅字时反转极性
        ink = _run(255 - gray)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink


def merge_boxes(boxes: List[List[int]]) -> List[List[int]]:
    """合并水平重叠、竖直方向靠近的框（处理断笔、偏旁分离等情况）。"""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                ox = min(ax + aw, bx + bw) - max(ax, bx)
                overlap_ratio = ox / max(1, min(aw, bw))
                vgap = max(by - (ay + ah), ay - (by + bh))
                hgap = max(bx - (ax + aw), ax - (bx + bw))
                same_col = overlap_ratio > 0.35 and vgap < 0.3 * max(ah, bh)
                very_near = hgap < 0.12 * max(ah, bh) and overlap_ratio > 0.1
                if same_col or very_near:
                    x0, y0 = min(ax, bx), min(ay, by)
                    x1, y1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
                    boxes[i] = [x0, y0, x1 - x0, y1 - y0]
                    boxes.pop(j)
                    changed = True
                    break
            if changed:
                break
    return boxes


def segment_digits(ink: np.ndarray) -> List[List[int]]:
    """对二值图做连通域分割，返回按从左到右排序的数字外接框 [x, y, w, h]。"""
    h, w = ink.shape
    ksize = _odd(max(3, round(min(h, w) * 0.012)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    merged = cv2.dilate(ink, kernel)

    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    min_side = max(8, int(min(h, w) * 0.035))
    boxes: List[List[int]] = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < min_side or bh < min_side:
            continue
        sub = ink[y:y + bh, x:x + bw]
        ys, xs = np.where(sub > 0)
        if len(xs) == 0:
            continue
        x0, x1 = int(x + xs.min()), int(x + xs.max())
        y0, y1 = int(y + ys.min()), int(y + ys.max())
        boxes.append([x0, y0, x1 - x0 + 1, y1 - y0 + 1])

    boxes = merge_boxes(boxes)
    boxes.sort(key=lambda b: b[0])
    return boxes


def to_mnist_28(ink: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    """把单个数字裁剪缩放为 MNIST 风格 28x28（长边 20 像素，按质心居中），返回 0~1 浮点图。"""
    x, y, w, h = box
    crop = ink[y:y + h, x:x + w]
    scale = 20.0 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    ys, xs = np.where(resized > 127)
    cy, cx = (ys.mean(), xs.mean()) if len(xs) else (nh / 2.0, nw / 2.0)
    ox, oy = int(round(14 - cx)), int(round(14 - cy))
    canvas = np.zeros((28, 28), np.float32)
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw, ch = min(nw - sx0, 28 - dx0), min(nh - sy0, 28 - dy0)
    if cw > 0 and ch > 0:
        canvas[dy0:dy0 + ch, dx0:dx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw] / 255.0
    return canvas


def preprocess_multi(img_bgr: np.ndarray) -> Dict[str, object]:
    """输入 BGR 图像，输出二值图、数字框列表以及每个数字的 28x28 图像。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    ink = binarize_ink(gray)
    boxes = segment_digits(ink)
    digits = [to_mnist_28(ink, tuple(b)) for b in boxes]
    return {"ink": ink, "boxes": boxes, "digits": digits}