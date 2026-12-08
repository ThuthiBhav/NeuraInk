import numpy as np
from network import NeuralNetwork
from data import CLASSES


def load_net(path):
    d = np.load(path)
    n = len([k for k in d.files if k.startswith("W")])
    W = [d[f"W{i}"] for i in range(1, n + 1)]
    b = [d[f"b{i}"] for i in range(1, n + 1)]
    net = NeuralNetwork(tuple([W[0].shape[0]] + [w.shape[1] for w in W]))
    net.W, net.b = W, b
    return net


def top_k(net, img28, k=3, mode="Both"):
    probs = net.forward(img28.reshape(1, 784))[0].copy()
    if mode == "Digits only":
        probs[10:] = 0              # classes 0-9 are the digits
    elif mode == "Letters only":
        probs[:10] = 0
    probs /= probs.sum()            # re-scale so the percentages add to 100%
    best = np.argsort(probs)[::-1][:k]
    return [(CLASSES[i], float(probs[i])) for i in best]