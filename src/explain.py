import numpy as np


def layer_activations(net, img28):
    """Run the brain on one picture and return the outputs of the 3 layers."""
    net.forward(img28.reshape(1, 784))
    return [a[0] for a in net.activations[1:]]       # hidden layer 1, hidden layer 2, output


def heatmap_rgb(net, img28, class_idx):
    """For each pixel: if I made it brighter, would the score for this class go up (red)
    or down (blue)? This is backprop run all the way to the input pixels."""
    net.forward(img28.reshape(1, 784))
    delta = np.zeros((1, net.W[-1].shape[1]))
    delta[0, class_idx] = 1.0                         # start from the chosen class's score
    for i in reversed(range(len(net.W))):
        delta = delta @ net.W[i].T                    # pass the blame backward
        if i > 0:
            delta = delta * (net.zs[i - 1] > 0)       # ReLU: switched-off neurons block it
    g = delta[0].reshape(28, 28)
    g = g / (np.abs(g).max() + 1e-12)                 # scale to -1 .. 1
    rgb = np.zeros((28, 28, 3))
    rgb[..., 0] = np.clip(g, 0, 1)                    # red  = pixel supports this answer
    rgb[..., 2] = np.clip(-g, 0, 1)                   # blue = pixel argues against it
    rgb += 0.25 * img28[..., None]                    # faint copy of your drawing underneath
    return np.clip(rgb, 0, 1)


def weight_image(net, j):
    """The 28x28 picture of what first-layer neuron j responds to (bright = likes this pixel)."""
    w = net.W[0][:, j].reshape(28, 28)
    return w / (np.abs(w).max() + 1e-12) * 0.5 + 0.5   # gray = ignores, white = likes, black = dislikes


def enlarge(img, k=6):
    """Make a small picture bigger so it's easy to see."""
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)