import sys
import os
import json
import mlflow
from data import load_emnist
from network import NeuralNetwork
from optimizers import SGD, Momentum, Adam
from train import train, accuracy, save_model

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("neuraink")

# each experiment = a name + how to train
EXPERIMENTS = {
    "sgd":      dict(opt=lambda: SGD(lr=0.05),        epochs=10),
    "momentum": dict(opt=lambda: Momentum(lr=0.01),   epochs=10),
    "adam":     dict(opt=lambda: Adam(lr=0.001),      epochs=10),
    # adam + L2 + early stopping: the overfitting fix
    "adam_l2":  dict(opt=lambda: Adam(lr=0.001),      epochs=15, l2=1e-4, patience=3),
    # adam + L2 + early stopping + random shifts
    "adam_aug": dict(opt=lambda: Adam(lr=0.001),      epochs=20, l2=1e-4, patience=5, augment=True),
    # quick test run
    "smoke":    dict(opt=lambda: Adam(lr=0.001),      epochs=2),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    X_train, y_train, X_val, y_val, X_test, y_test = load_emnist()
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    for name in names:
        cfg = EXPERIMENTS[name]
        print(f"\n===== {name} =====")
        net = NeuralNetwork((784, 256, 128, 47))        # same start for every run

        with mlflow.start_run(run_name=name):           # everything inside is recorded
            mlflow.log_params({
                "optimizer": cfg["opt"]().__class__.__name__,
                "epochs": cfg["epochs"],
                "l2": cfg.get("l2", 0.0),
                "patience": cfg.get("patience"),
                "augment": cfg.get("augment", False),
            })

            hist = train(net, X_train, y_train, X_val, y_val,
                         optimizer=cfg["opt"](), epochs=cfg["epochs"],
                         l2=cfg.get("l2", 0.0), patience=cfg.get("patience"),
                         augment=cfg.get("augment", False))

            for e, (tl, vl, ta, va) in enumerate(
                    zip(hist["train_loss"], hist["val_loss"],
                        hist["train_acc"], hist["val_acc"]), start=1):
                mlflow.log_metrics({"train_loss": tl, "val_loss": vl,
                                    "train_acc": ta, "val_acc": va}, step=e)

            test_acc = float(accuracy(net, X_test, y_test))
            mlflow.log_metric("test_acc", test_acc)

            save_model(net, f"models/{name}.npz")
            mlflow.log_artifact(f"models/{name}.npz")

        hist["test_acc"] = test_acc
        print(f"{name}: TEST accuracy {test_acc:.4f}")
        with open(f"results/{name}.json", "w") as f:
            json.dump(hist, f)