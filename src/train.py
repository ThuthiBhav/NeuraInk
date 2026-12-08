import numpy as np
from data import one_hot


def accuracy(net, X, y):
    return np.mean(net.predict(X) == y)


def random_shift(X, rng, max_shift=2):
    """Shift every picture in the batch by the same random amount (no wrap-around)."""
    dy, dx = rng.integers(-max_shift, max_shift + 1, size=2)
    img = X.reshape(-1, 28, 28)
    out = np.zeros_like(img)
    out[:, max(dy, 0):28 + min(dy, 0), max(dx, 0):28 + min(dx, 0)] = \
        img[:, max(-dy, 0):28 + min(-dy, 0), max(-dx, 0):28 + min(-dx, 0)]
    return out.reshape(-1, 784)


def train(net, X_train, y_train, X_val, y_val, optimizer,
          epochs=10, batch_size=64, num_classes=47,
          l2=0.0, patience=None, augment=False, seed=0):
    """
    l2:       penalty that keeps weights small (fights overfitting). 0 = off.
    patience: stop if validation accuracy hasn't improved for this many epochs. None = off.
    augment:  whether to apply data augmentation (random shifts).
    """
    rng = np.random.default_rng(seed)
    Y_train = one_hot(y_train, num_classes)
    Y_val = one_hot(y_val, num_classes)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "best_epoch": None}
    n = len(X_train)
    best_acc, best_weights, bad_epochs = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            Xb = X_train[idx]
            if augment:
                Xb = random_shift(Xb, rng)             # shifted copies teach it to ignore exact position
            net.forward(Xb)                            # 1. make guesses
            dW, db = net.backward(Y_train[idx])        # 2. find the blame
            if l2 > 0:
                dW = [g + l2 * w for g, w in zip(dW, net.W)]   # L2: pull weights toward 0
            optimizer.step(net.W + net.b, dW + db)     # 3. update the weights

        tr_loss = net.loss(net.forward(X_train), Y_train)
        va_loss = net.loss(net.forward(X_val), Y_val)
        tr_acc = accuracy(net, X_train, y_train)
        va_acc = accuracy(net, X_val, y_val)
        for k, v in zip(["train_loss", "val_loss", "train_acc", "val_acc"],
                        (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(float(v))
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

        if patience is not None:                       # early stopping
            if va_acc > best_acc:
                best_acc, bad_epochs = va_acc, 0
                best_weights = ([w.copy() for w in net.W], [b.copy() for b in net.b])
                history["best_epoch"] = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stopping: no improvement for {patience} epochs.")
                    break

    if patience is not None and best_weights is not None:
        net.W, net.b = best_weights                    # go back to the best moment
        print(f"Restored best weights from epoch {history['best_epoch']}")
    return history


def save_model(net, path="models/model.npz"):
    arrays = {}
    for i, (w, b) in enumerate(zip(net.W, net.b), start=1):
        arrays[f"W{i}"] = w
        arrays[f"b{i}"] = b
    np.savez(path, **arrays)