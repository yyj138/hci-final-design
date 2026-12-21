"""将合成草图对预处理为 64x64 归一化张量，供 torch 训练脚本与评估脚本共用。

运行环境：D:\\python\\python.exe（常规 Python，含 cv2 / numpy）
产物：results/sac_data64.npz
"""
import json
from pathlib import Path

import cv2
import numpy as np

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent / "Controlpose"
BASE = REPO / "training" / "sketch"
RESULTS = REPRO / "results"
IMG = 64


def read_img(rel):
    im = cv2.imdecode(np.fromfile(str(BASE / rel), dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32) / 127.5 - 1.0


def main():
    meta = json.loads((RESULTS / "dataset_meta.json").read_text(encoding="utf-8"))
    out = {}
    for split in ("train", "test"):
        recs = [r for r in meta if r["split"] == split]
        clean = np.stack([read_img(r["target"]) for r in recs])
        hint = np.stack([read_img(r["source"]) for r in recs])
        ssim = np.array([r["ssim"] for r in recs], dtype=np.float32)
        rho = np.clip(0.7 + (ssim - 0.5) * 0.4, 0.7, 0.9).astype(np.float32)
        level = np.array([r["level"] for r in recs], dtype=np.int64)
        out[f"clean_{split}"] = clean
        out[f"hint_{split}"] = hint
        out[f"rho_{split}"] = rho
        out[f"level_{split}"] = level
        out[f"ssim_{split}"] = ssim
        print(split, clean.shape, hint.shape, "rho", float(rho.min()), float(rho.max()))
    np.savez(RESULTS / "sac_data64.npz", **out)


if __name__ == "__main__":
    main()