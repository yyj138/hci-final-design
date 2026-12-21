"""在测试集上评估两个模型，输出总体指标与每个类别的 Precision / Recall / F1 表格。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.digit_fc import DigitFCNet  # noqa: E402
from models.lenet_cifar100 import LeNet5  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"


def collect_predictions(model, loader):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            ys.append(y.numpy())
            preds.append(out.argmax(1).numpy())
    return np.concatenate(ys), np.concatenate(preds)


def eval_digits():
    model = DigitFCNet()
    ckpt = torch.load(ROOT / "models" / "weights" / "digit_fc.pth", map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    test_set = datasets.MNIST(str(DATA), train=False, download=True, transform=tf)
    y, p = collect_predictions(model, DataLoader(test_set, batch_size=512))
    classes = [str(i) for i in range(10)]
    return y, p, classes


def eval_cifar():
    model = LeNet5(100)
    ckpt = torch.load(ROOT / "models" / "weights" / "lenet_cifar100.pth", map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
    test_set = datasets.CIFAR100(str(DATA), train=False, download=True, transform=tf)
    y, p = collect_predictions(model, DataLoader(test_set, batch_size=256))
    return y, p, list(test_set.classes)


def write_metrics(name, y, p, classes):
    np.savez(RESULTS / f"pred_{name}.npz", y=y, p=p, classes=np.array(classes))
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(len(classes))), zero_division=0)
    rows = []
    for i, cname in enumerate(classes):
        rows.append({"class_id": i, "class_name": cname, "precision": round(float(prec[i]), 4),
                     "recall": round(float(rec[i]), 4), "f1": round(float(f1[i]), 4), "support": int(sup[i])})
    csv_path = RESULTS / f"metrics_{name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(rows)

    acc = (y == p).mean()
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    summary = {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4), "macro_recall": round(float(macro_r), 4), "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4), "weighted_recall": round(float(weighted_r), 4), "weighted_f1": round(float(weighted_f1), 4),
        "num_samples": int(len(y)), "num_classes": len(classes),
        "best_class": max(rows, key=lambda r: r["f1"])["class_name"],
        "worst_class": min(rows, key=lambda r: r["f1"])["class_name"],
    }
    (RESULTS / f"summary_{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n===== {name} =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for r in rows[:10]:
        print(f"{r['class_id']:>3} {r['class_name']:<18} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
    print(f"... saved to {csv_path}")
    return rows, summary


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    if (ROOT / "models" / "weights" / "digit_fc.pth").exists():
        y_d, p_d, c_d = eval_digits()
        write_metrics("digit_fc", y_d, p_d, c_d)
    if (ROOT / "models" / "weights" / "lenet_cifar100.pth").exists():
        y_c, p_c, c_c = eval_cifar()
        write_metrics("lenet_cifar100", y_c, p_c, c_c)