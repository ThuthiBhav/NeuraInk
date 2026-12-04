import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from network import NeuralNetwork
from data import one_hot


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    net = NeuralNetwork((4, 5, 3), seed=1)          # a tiny brain
    X = rng.standard_normal((6, 4))
    y = one_hot(np.array([0, 1, 2, 0, 1, 2]), 3)

    net.forward(X)
    dW, db = net.backward(y)                         # my backprop answer

    eps = 1e-5
    for params, grads in ((net.W, dW), (net.b, db)):
        for p, g in zip(params, grads):
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                loss_up = net.loss(net.forward(X), y)
                p[idx] = old - eps
                loss_down = net.loss(net.forward(X), y)
                p[idx] = old                          # put it back
                numerical = (loss_up - loss_down) / (2 * eps)
                assert abs(numerical - g[idx]) < 1e-6