import numpy as np
import matplotlib.pyplot as plt
from data import load_emnist, CLASSES

X, y, *_ = load_emnist()
fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for ax, i in zip(axes.ravel(), range(12)):
    ax.imshow(X[i].reshape(28, 28), cmap="gray")
    ax.set_title(CLASSES[y[i]])
    ax.axis("off")
plt.show()