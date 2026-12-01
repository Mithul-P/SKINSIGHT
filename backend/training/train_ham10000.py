"""Train SkinSightCNN on HAM10000.

    pip install -r training/requirements.txt
    python -m training.train_ham10000 --csv data/HAM10000_metadata.csv --images data/images --epochs 8

Then set SKINSIGHT_CHECKPOINT=checkpoints/skinsight_cnn.pt (and install torch)
for the API to use the network instead of the feature-based estimator.
"""
import argparse
import os

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from training.dataset import HAM10000Dataset, get_transforms
from training.model import SkinSightCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="checkpoints/skinsight_cnn.pt")
    args = ap.parse_args()

    train_tf, val_tf = get_transforms()
    full = HAM10000Dataset(args.csv, args.images, transform=train_tf)
    n_val = len(full) // 10
    train_set, val_set = random_split(full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(42))
    val_set.dataset = HAM10000Dataset(args.csv, args.images, transform=val_tf)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SkinSightCNN(num_classes=7).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    train_dl = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_set, batch_size=args.batch, num_workers=2)

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                total += len(y)
        acc = correct / max(total, 1)
        print(f"epoch {epoch + 1}: val accuracy {acc:.3f}")
        if acc > best:
            best = acc
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save(model.state_dict(), args.out)
    print(f"best val accuracy {best:.3f}, saved to {args.out}")


if __name__ == "__main__":
    main()
