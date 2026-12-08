import sys
import os
import json
from data import load_emnist
from network import NeuralNetwork
from optimizers import SGD, Momentum, Adam
from train import train, accuracy, save_model

# each experiment = a name + how to train
EXPERIMENTS = {
    "sgd":      dict(opt=lambda: SGD(lr=0.05),        epochs=10),
    "momentum": dict(opt=lambda: Momentum(lr=0.01),   epochs=10),
    "adam":     dict(opt=lambda: Adam(lr=0.001),      epochs=10),
    # adam + L2 + early stopping: the overfitting fix
    "adam_l2":  dict(opt=lambda: Adam(lr=0.001),      epochs=15, l2=1e-4, patience=3),
    # adam + L2 + early stopping + random shifts
    "adam_aug": dict(opt=lambda: Adam(lr=0.001),      epochs=20, l2=1e-4, patience=5, augment=True),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    X_train, y_train, X_val, y_val, X_test, y_test = load_emnist()
    os.makedirs("results", exist_ok=True)

    for name in names:
        cfg = EXPERIMENTS[name]
        print(f"\n===== {name} =====")
        net = NeuralNetwork((784, 256, 128, 47))        # same start for every run
        hist = train(net, X_train, y_train, X_val, y_val,
                     optimizer=cfg["opt"](), epochs=cfg["epochs"],
                     l2=cfg.get("l2", 0.0), patience=cfg.get("patience"),
                     augment=cfg.get("augment", False))
        test_acc = float(accuracy(net, X_test, y_test))
        hist["test_acc"] = test_acc
        print(f"{name}: TEST accuracy {test_acc:.4f}")
        with open(f"results/{name}.json", "w") as f:
            json.dump(hist, f)
        save_model(net, f"models/{name}.npz")