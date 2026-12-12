import json
import os

NAMES = [
    ("sgd",      "SGD (lr 0.05)"),
    ("momentum", "Momentum (lr 0.01)"),
    ("adam",     "Adam (lr 0.001)"),
    ("adam_l2",  "Adam + L2 + early stopping"),
    ("adam_aug", "Adam + L2 + early stopping + shift augmentation (final)"),
]

print("| Run | Epochs run | Train acc | Val acc | Test acc |")
print("|---|---|---|---|---|")
for key, label in NAMES:
    path = f"results/{key}.json"
    if not os.path.exists(path):
        print(f"| {label} | missing: run python src/experiments.py {key} | | | |")
        continue
    with open(path) as f:
        h = json.load(f)
    # with early stopping the model was restored to its best epoch, so report that epoch
    i = (h["best_epoch"] - 1) if h.get("best_epoch") else len(h["val_acc"]) - 1
    print(f"| {label} | {len(h['val_acc'])} (reported: epoch {i + 1}) | "
          f"{h['train_acc'][i] * 100:.1f}% | {h['val_acc'][i] * 100:.1f}% | "
          f"{h['test_acc'] * 100:.1f}% |")