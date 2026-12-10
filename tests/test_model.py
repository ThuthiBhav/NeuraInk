import os
import sys
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from predict import load_net
from preprocess import preprocess

MODEL = os.path.join(HERE, "..", "models", "model.npz")


def test_model_loads_with_47_outputs():
    net = load_net(MODEL)
    probs = net.forward(np.zeros((2, 784)))
    assert probs.shape == (2, 47)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_empty_canvas_returns_none():
    blank = np.zeros((280, 280, 4), dtype=np.uint8)
    assert preprocess(blank) is None


def test_preprocess_output_shape_and_range():
    canvas = np.zeros((280, 280, 4), dtype=np.uint8)
    canvas[60:220, 120:160, :3] = 255          # a white vertical bar
    out = preprocess(canvas)
    assert out.shape == (28, 28)
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_model_accuracy_on_real_data():
    # only runs if the EMNIST files are already on this computer
    data_dir = os.path.join(HERE, "..", "data")
    if not os.path.exists(os.path.join(data_dir, "emnist-balanced-test-images-idx3-ubyte.gz")):
        import pytest
        pytest.skip("EMNIST not downloaded here (e.g. on GitHub's server)")
    from data import load_emnist
    *_, X_test, y_test = load_emnist()
    net = load_net(MODEL)
    acc = np.mean(net.predict(X_test[:3000]) == y_test[:3000])
    assert acc > 0.80