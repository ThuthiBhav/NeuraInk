import numpy as np

def relu(z):
    return np.maximum(0, z)          # negative numbers become 0


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # subtract the max so numbers don't explode
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)  # turn scores into percentages


class NeuralNetwork:
    def __init__(self, layer_sizes=(784, 128, 64, 10), seed=0):
        rng = np.random.default_rng(seed)
        self.W = []   # weights: how much to trust each input
        self.b = []   # biases: a small nudge per neuron
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization: random numbers scaled by sqrt(2 / n_in)
            self.W.append(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))
            self.b.append(np.zeros((1, n_out)))

    def forward(self, X):
        """X has shape (number_of_pictures, 784). Returns probabilities (number_of_pictures, 10)."""
        self.zs = []                 # scores before the rule is applied
        self.activations = [X]       # outputs of every layer (we keep them for learning and the "why" panel)
        a = X
        last = len(self.W) - 1
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]          # multiply by weights, add bias
            a = softmax(z) if i == last else relu(z)
            self.zs.append(z)
            self.activations.append(a)
        return a

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)   # the biggest score is the guess

    def loss(self, probs, y_onehot):
        # cross-entropy: small when the brain is confident AND right, big when confident and wrong
        return -np.mean(np.sum(y_onehot * np.log(probs + 1e-12), axis=1))

    def backward(self, y_onehot):
        """Call after forward(). Returns the blame for every weight and bias."""
        m = y_onehot.shape[0]                  # number of pictures in the batch
        L = len(self.W)
        dW = [None] * L
        db = [None] * L

        # blame at the output: (guess - correct answer) / batch size
        delta = (self.activations[-1] - y_onehot) / m

        for i in reversed(range(L)):           # walk backward, last layer first
            dW[i] = self.activations[i].T @ delta
            db[i] = delta.sum(axis=0, keepdims=True)
            if i > 0:
                # pass the blame to the previous layer, but only through neurons that were "on"
                delta = (delta @ self.W[i].T) * (self.zs[i - 1] > 0)
        return dW, db


if __name__ == "__main__":
    from data import load_mnist, one_hot
    X_train, y_train, *_ = load_mnist()
    net = NeuralNetwork()
    probs = net.forward(X_train[:5])
    print("shape:", probs.shape)                 # expect (5, 10)
    print("row sums:", probs.sum(axis=1))        # expect all 1.0
    print("loss:", net.loss(probs, one_hot(y_train[:5])))   # expect roughly 2 to 3
