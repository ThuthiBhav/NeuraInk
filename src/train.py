import numpy as np
from data import one_hot, load_emnist, CLASSES
from network import NeuralNetwork


def accuracy(net, X, y):
    return np.mean(net.predict(X) == y)


def train(net, X_train, y_train, X_val, y_val,
          epochs=20, lr=0.1, batch_size=64, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    Y_train = one_hot(y_train, num_classes)
    Y_val = one_hot(y_val, num_classes)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    n = len(X_train)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)                 # shuffle the pictures every epoch
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]  # take 64 pictures
            Xb, Yb = X_train[idx], Y_train[idx]

            net.forward(Xb)                        # 1. make guesses
            dW, db = net.backward(Yb)              # 2. find the blame

            for i in range(len(net.W)):            # 3. gradient descent step
                net.W[i] -= lr * dW[i]
                net.b[i] -= lr * db[i]

        # end of epoch: measure progress
        tr_loss = net.loss(net.forward(X_train), Y_train)
        va_loss = net.loss(net.forward(X_val), Y_val)
        tr_acc = accuracy(net, X_train, y_train)
        va_acc = accuracy(net, X_val, y_val)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f}")
    return history


def save_model(net, path="models/model.npz"):
    arrays = {}
    for i, (w, b) in enumerate(zip(net.W, net.b), start=1):
        arrays[f"W{i}"] = w
        arrays[f"b{i}"] = b
    np.savez(path, **arrays)


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_emnist()
    net = NeuralNetwork((784, 256, 128, 47))       # bigger brain, 47 outputs
    train(net, X_train, y_train, X_val, y_val,
          epochs=20, lr=0.05, num_classes=47)
    print("TEST accuracy (final exam):", accuracy(net, X_test, y_test))
    save_model(net)
    with open("models/classes.txt", "w") as f:     # the drawing pad will need this
        f.write(CLASSES)
    print("Saved models/model.npz")