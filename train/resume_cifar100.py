"""在已训练权重基础上继续训练 LeNet-5（余弦退火重启），提升 CIFAR-100 准确率。"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.lenet_cifar100 import LeNet5  # noqa: E402

DATA = ROOT / "data"
WEIGHTS = ROOT / "models" / "weights" / "lenet_cifar100.pth"
HISTORY = ROOT / "results" / "history_lenet_cifar100.json"
EXTRA_EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
BATCH = 128
LR = 8e-4
MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss_sum += criterion(out, y).item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def main():
    torch.manual_seed(123)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_set = datasets.CIFAR100(str(DATA), train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR100(str(DATA), train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=256, num_workers=2, persistent_workers=True)

    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = LeNet5(100)
    model.load_state_dict(ckpt["state_dict"])
    best_acc = ckpt.get("test_acc", 0.0)
    history = json.loads(HISTORY.read_text(encoding="utf-8"))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EXTRA_EPOCHS)

    t0 = time.time()
    for step in range(EXTRA_EPOCHS):
        epoch = len(history["train_loss"]) + 1
        ep_t = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()
        train_loss, train_acc = loss_sum / total, correct / total
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_sec"].append(round(time.time() - ep_t, 2))
        mark = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"state_dict": model.state_dict(), "test_acc": best_acc, "epoch": epoch}, WEIGHTS)
            mark = " *"
        HISTORY.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} acc {train_acc * 100:.2f}% "
              f"| test_loss {test_loss:.4f} acc {test_acc * 100:.2f}% | {time.time() - ep_t:.1f}s{mark}", flush=True)
    print(f"best test acc = {best_acc * 100:.2f}%, extra {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()