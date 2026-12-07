import os
import gzip
import zipfile
import urllib.request
import numpy as np

# ---------- folders ----------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept": "*/*",
}


def download(url, dest):
    """Download a file with a browser-like User-Agent and a progress display."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)          # only becomes the real file when fully downloaded


# ---------- MNIST (digits only) ----------
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_FILE = os.path.join(DATA_DIR, "mnist.npz")


def load_mnist():
    if not os.path.exists(MNIST_FILE):
        print("Downloading MNIST...")
        download(MNIST_URL, MNIST_FILE)
    d = np.load(MNIST_FILE)
    X = d["x_train"].reshape(-1, 784) / 255.0
    y = d["y_train"].astype(int)
    X_train, y_train = X[:50000], y[:50000]
    X_val, y_val = X[50000:], y[50000:]
    X_test = d["x_test"].reshape(-1, 784) / 255.0
    y_test = d["y_test"].astype(int)
    return X_train, y_train, X_val, y_val, X_test, y_test


def one_hot(y, num_classes=10):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out


# ---------- EMNIST Balanced (digits + letters, 47 classes) ----------
EMNIST_URLS = [
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip",
]
EMNIST_ZIP = os.path.join(DATA_DIR, "emnist.zip")
# the 47 classes in order: digits, capital letters, then 11 lowercase letters
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"


def _read_idx(path, is_images):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if is_images:
        return data[16:].reshape(-1, 28, 28)
    return data[8:]


def _get_emnist_zip():
    if os.path.exists(EMNIST_ZIP) and not zipfile.is_zipfile(EMNIST_ZIP):
        print("Found a broken emnist.zip, deleting it.")
        os.remove(EMNIST_ZIP)
    if os.path.exists(EMNIST_ZIP):
        return
    for url in EMNIST_URLS:
        try:
            print(f"Downloading EMNIST (about 560 MB) from {url}")
            download(url, EMNIST_ZIP)
            return
        except Exception as e:
            print(f"  failed: {e}")
    raise RuntimeError(
        "Could not download EMNIST automatically. Download gzip.zip manually in your "
        "browser and save it as NeuraInk/data/emnist.zip, then run again."
    )


def load_emnist():
    names = ["train-images", "train-labels", "test-images", "test-labels"]
    files = {n: os.path.join(DATA_DIR, f"emnist-balanced-{n}-idx{'3' if 'images' in n else '1'}-ubyte.gz")
             for n in names}

    if not all(os.path.exists(p) for p in files.values()):
        _get_emnist_zip()
        wanted = [os.path.basename(p) for p in files.values()]
        with zipfile.ZipFile(EMNIST_ZIP) as z:
            for member in z.namelist():
                if os.path.basename(member) in wanted:
                    with z.open(member) as src, open(os.path.join(DATA_DIR, os.path.basename(member)), "wb") as dst:
                        dst.write(src.read())

    def images(path):
        # EMNIST pictures are stored sideways, so swap rows and columns
        x = _read_idx(path, True).transpose(0, 2, 1)
        return (x.reshape(-1, 784) / 255.0).astype(np.float32)

    X = images(files["train-images"])
    y = _read_idx(files["train-labels"], False).astype(int)
    X_test = images(files["test-images"])
    y_test = _read_idx(files["test-labels"], False).astype(int)

    rng = np.random.default_rng(0)           # shuffle once so the split is fair
    order = rng.permutation(len(X))
    X, y = X[order], y[order]
    X_train, y_train = X[:-10000], y[:-10000]
    X_val, y_val = X[-10000:], y[-10000:]
    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist()
    print(X_train.shape, X_val.shape, X_test.shape)