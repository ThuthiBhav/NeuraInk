import json
import os
import matplotlib.pyplot as plt


def load(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


os.makedirs("results", exist_ok=True)

# Graph 1: which optimizer learns fastest?
plt.figure(figsize=(7, 4))
for name in ["sgd", "momentum", "adam"]:
    h = load(name)
    plt.plot(range(1, len(h["train_loss"]) + 1), h["train_loss"], label=name)
plt.xlabel("epoch"); plt.ylabel("training loss"); plt.title("Optimizer comparison")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("results/optimizers.png", dpi=150)

# Graph 2: overfitting, before vs after the fix
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name, title in zip(axes, ["adam", "adam_l2"],
                           ["Before: Adam only", "After: Adam + L2 + early stopping"]):
    h = load(name)
    ep = range(1, len(h["train_acc"]) + 1)
    ax.plot(ep, h["train_acc"], label="train")
    ax.plot(ep, h["val_acc"], label="validation")
    ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend()
axes[0].set_ylabel("accuracy")
plt.tight_layout()
plt.savefig("results/overfitting.png", dpi=150)

print("Saved results/optimizers.png and results/overfitting.png")
for name in ["sgd", "momentum", "adam", "adam_l2"]:
    print(name, "test accuracy:", load(name)["test_acc"])