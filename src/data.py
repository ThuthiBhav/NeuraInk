import os
import urllib.request
import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILE = os.path.join(DATA_DIR, "mnist.npz")

def load_mnist():
    # download once, then reuse the saved file
    if not os.path.exists(FILE):
        os.makedirs(DATA_DIR, exist_ok=True)
        print("Downloading MNIST...")
        urllib.request.urlretrieve(URL, FILE)
    d = np.load(FILE)
    X = d["x_train"].reshape(-1, 784) / 255.0   # pixels 0-255 -> 0-1
    y = d["y_train"].astype(int)
    X_train, y_train = X[:50000], y[:50000]
    X_val,   y_val   = X[50000:], y[50000:]
    X_test  = d["x_test"].reshape(-1, 784) / 255.0
    y_test  = d["y_test"].astype(int)
    return X_train, y_train, X_val, y_val, X_test, y_test

def one_hot(y, num_classes=10):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out

if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist()
    print(X_train.shape, X_val.shape, X_test.shape)