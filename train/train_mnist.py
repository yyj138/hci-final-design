"""训练手写数字全连接网络（MNIST）。"""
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
from models.digit_fc import DigitFCNet  # noqa: E402

DATA = ROOT / "data"
WEIGHTS = ROOT / "models" / "weights" / "digit_fc.pth"
HISTORY = ROOT / "results" / "history_digit_fc.json"
EPOCHS = 12
BATCH = 128
LR = 1e-3
MEAN, STD = 0.1307, 0.3081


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
    torch.manual_seed(42)
    train_tf = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    train_set = datasets.MNIST(str(DATA), train=True, download=True, transform=train_tf)
    test_set = datasets.MNIST(str(DATA), train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=512)

    model = DigitFCNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "epoch_sec": []}
    best_acc, t0 = 0.0, time.time()
    for epoch in range(EPOCHS):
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
            torch.save({"state_dict": model.state_dict(), "test_acc": best_acc, "epoch": epoch + 1}, WEIGHTS)
            mark = " *"
        print(f"epoch {epoch + 1:02d}/{EPOCHS} | train_loss {train_loss:.4f} acc {train_acc * 100:.2f}% "
              f"| test_loss {test_loss:.4f} acc {test_acc * 100:.2f}% | {time.time() - ep_t:.1f}s{mark}", flush=True)

    HISTORY.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best test acc = {best_acc * 100:.2f}%, total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()