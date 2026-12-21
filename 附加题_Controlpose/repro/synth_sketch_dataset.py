"""合成 ControlPose 风格的草图对数据集（高质量合成线稿 vs 退化手绘草图）。

- target：干净、比例标准的人体线稿（模拟论文中的 synthetic sketch X_s）
- source：带关节抖动、断线、粗细不均、重影、涂抹噪声的退化草图（模拟 hand-drawn sketch X_h）
- prompt：姿态描述文本（模拟 Florence-2 生成的 T_p）
- rho_target：按论文定义取 SSIM(X_h, X_s)

输出目录与官方 AdaptiveQualityDataset 期望的 ./training/sketch/ 完全一致：
    training/sketch/source/*.png
    training/sketch/target/*.png
    training/sketch/smart_descriptions_simple_wb.json
"""
import json
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity as ssim

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent / "Controlpose"
DATA = REPO / "training" / "sketch"
SRC = DATA / "source"
TGT = DATA / "target"
RESULTS = REPRO / "results"
META = REPRO / "results" / "dataset_meta.json"

GRID = 256          # 绘制分辨率（抗锯齿），最终保存 128
OUT = 128
N_TRAIN = 1400
N_TEST = 200
SEED = 2026


def rot(v, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


def make_pose(rng):
    """随机生成一个 2D 人体骨架（以骨盆为原点，y 向下）。"""
    lean = rng.uniform(-0.20, 0.20)
    scale = rng.uniform(0.86, 1.02)
    neck = np.array([0.0, -58.0]) * scale
    neck = rot(neck, lean)
    head_c = neck + rot(np.array([0.0, -26.0]), lean) * scale
    sh_l = neck + rot(np.array([-24.0, 4.0]), lean) * scale
    sh_r = neck + rot(np.array([24.0, 4.0]), lean) * scale

    def arm(sh, sgn, rng):
        a1 = rng.uniform(-150, 120) + (180 if sgn < 0 else 0) * 0
        # 以自然下垂为 0，向外为正
        a1 = rng.uniform(-20, 165) * sgn if rng.random() < 0.7 else rng.uniform(20, 165) * (-sgn)
        a1 = math.radians(a1)
        elbow_dir = np.array([math.sin(a1), math.cos(a1)]) * scale
        elbow = sh + 36 * elbow_dir
        bend = math.radians(rng.uniform(0, 120)) * (1 if a1 > 0 else -1)
        fore_dir = rot(elbow_dir, bend)
        wrist = elbow + 34 * fore_dir
        return elbow, wrist, a1

    elbow_l, wrist_l, a1l = arm(sh_l, -1, rng)
    elbow_r, wrist_r, a1r = arm(sh_r, 1, rng)

    hip_l = np.array([-14.0, 2.0]) * scale
    hip_r = np.array([14.0, 2.0]) * scale

    def leg(hip, sgn, rng):
        a = math.radians(rng.uniform(2, 38) * sgn)
        d1 = np.array([math.sin(a), math.cos(a)])
        knee = hip + 46 * d1 * scale
        b = math.radians(rng.uniform(0, 75)) * (-1 if sgn > 0 else 1)
        d2 = rot(d1, b)
        ankle = knee + 44 * d2 * scale
        return knee, ankle, a

    knee_l, ankle_l, al = leg(hip_l, -1, rng)
    knee_r, ankle_r, ar = leg(hip_r, 1, rng)

    joints = dict(pelvis=np.zeros(2), neck=neck, head_c=head_c, head_r=15.5 * scale,
                  sh_l=sh_l, sh_r=sh_r, elbow_l=elbow_l, elbow_r=elbow_r,
                  wrist_l=wrist_l, wrist_r=wrist_r, hip_l=hip_l, hip_r=hip_r,
                  knee_l=knee_l, knee_r=knee_r, ankle_l=ankle_l, ankle_r=ankle_r,
                  lean=lean, scale=scale)

    # 姿态描述文本
    wy = (wrist_l[1] + wrist_r[1]) / 2
    if wrist_l[1] < head_c[1] or wrist_r[1] < head_c[1]:
        arm_txt = "arms raised"
    elif abs(wrist_l[0] - wrist_r[0]) > 95:
        arm_txt = "arms stretched out"
    elif abs(wrist_l[0]) < 42 and abs(wrist_r[0]) < 42:
        arm_txt = "arms at the sides"
    else:
        arm_txt = "arms bent in a dynamic gesture"
    if abs(ankle_l[0] - ankle_r[0]) > 62:
        leg_txt = "legs apart in a wide stance"
    elif abs(ankle_l[0] - ankle_r[0]) < 24:
        leg_txt = "standing upright"
    else:
        leg_txt = "one leg stepping forward"
    gender = rng.choice(["a male figure", "a female figure", "a person"])
    prompt = f"{gender} {arm_txt}, {leg_txt}, full body pose"
    return joints, prompt


def to_canvas(p):
    return (float(p[0] + GRID / 2 + 4), float(p[1] + GRID * 0.56))


def draw_clean(joints, rng):
    img = Image.new("RGB", (GRID, GRID), (255, 255, 255))
    d = ImageDraw.Draw(img)
    j = joints
    w = int(rng.integers(3, 5))

    def line(a, b, width=w, fill=(18, 20, 24)):
        d.line([to_canvas(a), to_canvas(b)], fill=fill, width=width)

    def circle(c, r, width=w, fill=(18, 20, 24)):
        x, y = to_canvas(c)
        d.ellipse([x - r, y - r, x + r, y + r], outline=fill, width=width)

    # 躯干：肩线 + 脊柱到骨盆
    line(j["sh_l"], j["sh_r"])
    mid_sh = (j["sh_l"] + j["sh_r"]) / 2
    line(mid_sh, j["neck"], width=w + 1)
    line(j["neck"], j["pelvis"])
    line(j["pelvis"], j["hip_l"]); line(j["pelvis"], j["hip_r"])
    line(j["hip_l"], j["hip_r"])
    # 手臂
    line(j["sh_l"], j["elbow_l"]); line(j["elbow_l"], j["wrist_l"])
    line(j["sh_r"], j["elbow_r"]); line(j["elbow_r"], j["wrist_r"])
    # 腿
    line(j["hip_l"], j["knee_l"]); line(j["knee_l"], j["ankle_l"])
    line(j["hip_r"], j["knee_r"]); line(j["knee_r"], j["ankle_r"])
    # 脚
    for side in ("l", "r"):
        a = j[f"ankle_{side}"]
        sgn = -1 if side == "l" else 1
        line(a, a + np.array([12 * sgn, 1]))
    # 头
    circle(j["head_c"], j["head_r"])
    # 颈
    line(j["neck"], j["head_c"] + np.array([0, j["head_r"] * 0.9]))
    return np.array(img).astype(np.uint8)


def degrade(target_shape, joints, rng, level):
    """在 0~1 的退化等级内生成手绘风格草图。level=0 轻微，level=4 严重。"""
    lv = level / 4.0
    # 纸张底色随退化程度变暗（模拟纸张发黄/污损/拍照光照不均）
    bg_val = int(rng.integers(0, 8) + 250 - 58 * lv)
    img = Image.new("RGB", (GRID, GRID), (bg_val, bg_val, max(0, bg_val - 4)))
    d = ImageDraw.Draw(img)

    # 关节抖动 + 全局比例/倾斜畸变
    j = {}
    noise_sigma = 1.0 + 7.5 * lv
    for k, v in joints.items():
        if isinstance(v, np.ndarray):
            j[k] = v + rng.normal(0, noise_sigma, size=2)
    j["head_r"] = max(10.0, joints["head_r"] * rng.uniform(0.85, 1.2) + rng.normal(0, 2 * lv))
    sx = rng.uniform(1 - 0.10 * lv, 1 + 0.10 * lv)
    shear = rng.uniform(-0.10 * lv, 0.10 * lv)
    for k, v in list(j.items()):
        if isinstance(v, np.ndarray):
            j[k] = np.array([v[0] * sx + v[1] * shear, v[1]])
    # 头是椭圆（比例失真）
    head_major = j["head_r"] * rng.uniform(1.0, 1.25)

    ink = int(rng.integers(35, 70 + int(80 * lv)))
    gray_ink = (ink, ink, int(min(255, ink + rng.integers(0, 15))))

    def dashed_line(a, b, width, p_gap):
        A, B = to_canvas(a), to_canvas(b)
        L = math.hypot(B[0] - A[0], B[1] - A[1])
        n = max(2, int(L / 6))
        for i in range(n):
            if rng.random() < p_gap:
                continue
            t0, t1 = i / n, (i + 0.9) / n
            p0 = (A[0] + (B[0] - A[0]) * t0, A[1] + (B[1] - A[1]) * t0)
            p1 = (A[0] + (B[0] - A[0]) * t1, A[1] + (B[1] - A[1]) * t1)
            if rng.random() < 0.35 * lv:
                p1 = (p1[0] + rng.normal(0, 3.0 * lv), p1[1] + rng.normal(0, 3.0 * lv))
            d.line([p0, p1], fill=gray_ink, width=int(width))

    def stroke(a, b, width=None):
        width = width or int(max(1, rng.normal(1 + 0.8, 0.6 + 1.2 * lv)))
        p_gap = 0.03 + 0.30 * lv * rng.random()
        # 重影：偏移的第二笔
        if rng.random() < 0.25 + 0.5 * lv:
            off = rng.normal(0, 1.2 + 3.2 * lv, size=2) / GRID
            dashed_line(a + off * 30, b + off * 30, max(1, width - 1), p_gap)
        dashed_line(a, b, width, p_gap)

    # 躯干与四肢
    stroke(j["sh_l"], j["sh_r"]); mid_sh = (j["sh_l"] + j["sh_r"]) / 2
    stroke(mid_sh, j["neck"]); stroke(j["neck"], j["pelvis"])
    stroke(j["pelvis"], j["hip_l"]); stroke(j["pelvis"], j["hip_r"]); stroke(j["hip_l"], j["hip_r"])
    for side in ("l", "r"):
        stroke(j[f"sh_{side}"], j[f"elbow_{side}"]); stroke(j[f"elbow_{side}"], j[f"wrist_{side}"])
        stroke(j[f"hip_{side}"], j[f"knee_{side}"]); stroke(j[f"knee_{side}"], j[f"ankle_{side}"])
        a = j[f"ankle_{side}"]; sgn = -1 if side == "l" else 1
        stroke(a, a + np.array([12 * sgn, 1]))
    # 头：粗糙椭圆（多笔）
    cx, cy = to_canvas(j["head_c"])
    for k in range(int(rng.integers(1, 3 + int(3 * lv)))):
        ex = max(4.0, head_major + rng.normal(0, 1.5 + 3 * lv))
        ey = max(4.0, j["head_r"] + rng.normal(0, 1.5 + 3 * lv))
        ox, oy = rng.normal(0, 1.5 + 4 * lv, size=2)
        d.ellipse([cx - ex + ox, cy - ey + oy, cx + ex + ox, cy + ey + oy],
                  outline=gray_ink, width=int(max(1, rng.normal(2, 0.8))))
    stroke(j["neck"], j["head_c"] + np.array([0, j["head_r"] * 0.9]))

    # 多余乱笔 / 排线阴影
    if rng.random() < 0.4 + 0.5 * lv:
        mids = [j["pelvis"], (j["sh_l"] + j["sh_r"]) / 2, j["knee_l"], j["sh_r"]]
        for _ in range(int(rng.integers(1, 3 + int(4 * lv)))):
            c = mids[int(rng.integers(0, len(mids)))] + rng.normal(0, 14 + 20 * lv, size=2)
            for _h in range(int(rng.integers(2, 6))):
                p0 = to_canvas(c + rng.normal(0, 8, size=2))
                p1 = (p0[0] + rng.normal(8, 6), p0[1] + rng.normal(8, 6))
                d.line([p0, p1], fill=(ink + 40, ink + 40, ink + 45), width=1)
    # 随机孤立笔迹
    for _ in range(int(rng.integers(0, 1 + int(5 * lv)))):
        p0 = (rng.uniform(30, GRID - 30), rng.uniform(30, GRID - 30))
        p1 = (p0[0] + rng.normal(0, 15), p0[1] + rng.normal(0, 15))
        d.line([p0, p1], fill=(120, 120, 125), width=1)

    arr = np.array(img).astype(np.float32)
    # 纸张噪声、污渍与轻度模糊
    if lv > 0.05:
        noise = rng.normal(0, 2.0 + 10.0 * lv, size=(GRID, GRID, 1))
        arr = arr + noise
        for _ in range(int(rng.integers(0, 1 + int(5 * lv)))):
            cx, cy = rng.integers(30, GRID - 30, size=2)
            r = int(rng.integers(10, 34))
            stain = (bg_val - int(rng.integers(8, 28)),) * 3
            cv2.circle(arr, (int(cx), int(cy)), r, stain, -1, lineType=cv2.LINE_AA)
        k = int(round(3 * lv))
        if k > 0:
            arr = cv2.GaussianBlur(arr, (2 * k + 1, 2 * k + 1), 0)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def resize(arr):
    return cv2.resize(arr, (OUT, OUT), interpolation=cv2.INTER_AREA)


def ssim_gray(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_RGB2GRAY)
    return float(ssim(ga, gb, data_range=255))


def main():
    rng = np.random.default_rng(SEED)
    if DATA.exists():
        shutil.rmtree(DATA)
    SRC.mkdir(parents=True, exist_ok=True)
    TGT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    total = N_TRAIN + N_TEST
    records = []
    preview = []
    for i in range(total):
        joints, prompt = make_pose(rng)
        clean = draw_clean(joints, rng)
        level = int(i % 5)                     # 0~4 均匀覆盖退化等级
        deg = degrade(clean.shape, joints, rng, level)
        clean_s = resize(clean)
        deg_s = resize(deg)
        s = ssim_gray(clean_s, deg_s)
        rel_src = f"source/{i:05d}.png"
        rel_tgt = f"target/{i:05d}.png"
        cv2.imencode(".png", cv2.cvtColor(deg_s, cv2.COLOR_RGB2BGR))[1].tofile(str(SRC / f"{i:05d}.png"))
        cv2.imencode(".png", cv2.cvtColor(clean_s, cv2.COLOR_RGB2BGR))[1].tofile(str(TGT / f"{i:05d}.png"))
        records.append(dict(id=i, source=rel_src, target=rel_tgt, prompt=prompt,
                            level=level, ssim=round(s, 5), split="train" if i < N_TRAIN else "test"))
        if i % 20 == 0 and len(preview) < 100:
            preview.append((clean_s, deg_s, s, level, prompt))

    # 官方数据格式 JSONL
    with open(DATA / "smart_descriptions_simple_wb.json", "w", encoding="utf-8") as f:
        for r in records[:N_TRAIN]:
            f.write(json.dumps({"source": r["source"], "target": r["target"], "prompt": r["prompt"]},
                               ensure_ascii=False) + "\n")
    META.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    arr_s = np.array([r["ssim"] for r in records])
    print(f"total={len(records)} ssim mean={arr_s.mean():.4f} std={arr_s.std():.4f} min={arr_s.min():.4f} max={arr_s.max():.4f}")
    for lv in range(5):
        v = np.array([r["ssim"] for r in records if r["level"] == lv])
        print(f"  level {lv}: n={len(v)} ssim {v.mean():.4f} ± {v.std():.4f} [{v.min():.4f}, {v.max():.4f}]")

    # 预览网格：按 SSIM 从高到低取 6 个
    sel = sorted(preview, key=lambda x: -x[2])[:8]
    sel = sorted(sel, key=lambda x: -x[2])
    rows = []
    for clean_img, deg_img, s, lv, prompt in sel[:6]:
        pair = np.concatenate([deg_img, np.full((OUT, 4, 3), 255, np.uint8), clean_img,
                               np.full((OUT, 16, 3), 255, np.uint8)], axis=1)
        rows.append(pair)
    grid = np.concatenate(rows, axis=0)
    cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))[1].tofile(str(RESULTS / "dataset_preview_raw.png"))
    print("saved ->", DATA)


if __name__ == "__main__":
    main()