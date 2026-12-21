"""人机交互期末设计 · Flask 主程序（Controller 层）。

MVC 划分：
    Model      -> models/ 下的网络结构（DigitFCNet / LeNet5）、权重文件与 segment.py 预处理
    View       -> templates/ 模板 + static/ 下的 CSS / JS
    Controller -> 本文件的路由与 JSON API
"""
import base64
import io
import random
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import datasets, transforms

from models import DigitFCNet, LeNet5
from models.cifar_data import CIFAR100_CLASSES
from models.segment import preprocess_multi

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "models" / "weights"

CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD = (0.2675, 0.2565, 0.2761)
DIGIT_MEAN, DIGIT_STD = 0.1307, 0.3081

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.json.ensure_ascii = False

_state = {"digit": None, "lenet": None, "digit_acc": None, "lenet_acc": None, "cifar": {}}
_lock = threading.Lock()


def init_models():
    """启动时加载两个模型的权重（只加载一次）。"""
    digit_path = WEIGHTS / "digit_fc.pth"
    lenet_path = WEIGHTS / "lenet_cifar100.pth"
    if digit_path.exists():
        ckpt = torch.load(digit_path, map_location="cpu", weights_only=False)
        net = DigitFCNet()
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _state["digit"], _state["digit_acc"] = net, ckpt.get("test_acc")
    if lenet_path.exists():
        ckpt = torch.load(lenet_path, map_location="cpu", weights_only=False)
        net = LeNet5(100)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _state["lenet"], _state["lenet_acc"] = net, ckpt.get("test_acc")


def decode_data_url(data: str) -> np.ndarray | None:
    """解码 data:image/...;base64,xxx 为 BGR 图像。"""
    if not data:
        return None
    if "," in data:
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data)
    except Exception:  # noqa: BLE001
        return None
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def png_data_url(img: np.ndarray, size: int = 0) -> str:
    if size and max(img.shape[:2]) != size:
        h, w = img.shape[:2]
        scale = size / max(h, w)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def get_cifar(split: str):
    if split not in _state["cifar"]:
        _state["cifar"][split] = datasets.CIFAR100(str(DATA), train=(split == "train"), download=True)
    return _state["cifar"][split]


# ---------------------------------------------------------------- View 路由
@app.get("/")
def index():
    return render_template("index.html", digit_ok=_state["digit"] is not None, lenet_ok=_state["lenet"] is not None,
                           digit_acc=_state["digit_acc"], lenet_acc=_state["lenet_acc"])


@app.get("/board")
def board():
    return render_template("board.html", active="board")


@app.get("/classify")
def classify():
    return render_template("classify.html", active="classify")


# ---------------------------------------------------------------- API
@app.get("/api/status")
def api_status():
    return jsonify({
        "digit_model": _state["digit"] is not None, "digit_acc": _state["digit_acc"],
        "lenet_model": _state["lenet"] is not None, "lenet_acc": _state["lenet_acc"],
    })


@app.post("/api/recognize")
def api_recognize():
    """手写多数字识别：画板图像 -> 二值化 -> 连通域分割 -> 逐个送入全连接网络。"""
    if _state["digit"] is None:
        return jsonify({"error": "手写数字模型权重不存在，请先运行 train/train_mnist.py"}), 503
    payload = request.get_json(silent=True) or {}
    img = decode_data_url(payload.get("image", ""))
    if img is None:
        return jsonify({"error": "图像数据无效"}), 400

    pre = preprocess_multi(img)
    boxes, digits = pre["boxes"], pre["digits"]
    if not boxes:
        return jsonify({"result": "", "count": 0, "digits": [], "message": "没有检测到数字，请先在画板上书写"})

    x = np.stack([(d - DIGIT_MEAN) / DIGIT_STD for d in digits]).astype(np.float32)[:, None, :, :]
    with torch.no_grad(), _lock:
        probs = torch.softmax(_state["digit"](torch.from_numpy(x)), dim=1)

    out = []
    for i, box in enumerate(boxes):
        top3 = torch.topk(probs[i], 3)
        out.append({
            "index": i + 1,
            "box": [int(v) for v in box],
            "digit": int(top3.indices[0]),
            "prob": round(float(top3.values[0]), 4),
            "top3": [{"digit": int(idx), "prob": round(float(v), 4)} for v, idx in zip(top3.values, top3.indices)],
            "thumb": png_data_url((digits[i] * 255).astype(np.uint8), 56),
        })

    return jsonify({
        "result": "".join(str(d["digit"]) for d in out),
        "count": len(out),
        "digits": out,
        "boxes": boxes,
        "ink_thumb": "",
    })


@app.post("/api/classify")
def api_classify():
    """CIFAR-100 图像分类：支持文件上传或 base64 JSON。"""
    if _state["lenet"] is None:
        return jsonify({"error": "LeNet 模型权重不存在，请先运行 train/train_cifar100.py"}), 503

    img = None
    if "file" in request.files and request.files["file"].filename:
        try:
            img = Image.open(io.BytesIO(request.files["file"].read())).convert("RGB")
        except Exception:  # noqa: BLE001
            return jsonify({"error": "无法解析上传的图片"}), 400
    else:
        payload = request.get_json(silent=True) or {}
        bgr = decode_data_url(payload.get("image", ""))
        if bgr is not None:
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if img is None:
        return jsonify({"error": "请上传一张图片"}), 400

    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    x = tf(img).unsqueeze(0)
    with torch.no_grad(), _lock:
        probs = torch.softmax(_state["lenet"](x), dim=1)[0]

    names = CIFAR100_CLASSES
    top5 = torch.topk(probs, 5)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return jsonify({
        "top5": [{"class_id": int(i), "name": names[int(i)], "prob": round(float(p), 4)}
                 for p, i in zip(top5.values, top5.indices)],
        "probs": [round(float(p), 4) for p in probs],
        "preview": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
    })


@app.get("/api/sample")
def api_sample():
    """从 CIFAR-100 测试集随机抽一张图，用于演示。"""
    ds = get_cifar("test")
    idx = random.randrange(len(ds))
    img, label = ds[idx]
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return jsonify({
        "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "label": int(label), "name": ds.classes[label],
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "图片过大（上限 16MB）"}), 413


init_models()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)