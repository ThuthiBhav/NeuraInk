# NeuraInk: Handwritten Digit and Letter Recognition from Scratch

A neural network built with **NumPy only** (no PyTorch, TensorFlow or scikit-learn). It recognizes handwritten digits and letters (47 classes) from a live drawing pad, and includes a "Why did it predict this?" panel that shows what happens inside the network.

**Live demo:** https://neuraink.streamlit.app/

![App screenshot](docs/app1.png)

---

## What I built

- Forward pass, cross-entropy loss and **backpropagation written by hand**
- Backprop verified with a **numerical gradient check** (unit test)
- Optimizers implemented from scratch: **SGD, Momentum, Adam**
- Overfitting experiments: **L2 regularization, early stopping, shift augmentation**
- Streamlit drawing pad with an **MNIST/EMNIST-style preprocessing pipeline**
- **Explainability panel:** layer activations, first-layer weight images, pixel-influence heatmap
- MLOps basics: pytest, GitHub Actions CI, MLflow experiment tracking, free cloud deployment

## Results

| Dataset | Classes | Test accuracy |
|---|---|---|
| MNIST (digits) | 10 | **97.9%** |
| EMNIST Balanced (digits + letters) | 47 | **XX.X%** (final model) |

Architecture: `784 -> 256 -> 128 -> 47`, ReLU hidden layers, softmax output, He initialization.

### Optimizer comparison (EMNIST, 10 epochs)

| Optimizer | Test accuracy | Notes |
|---|---|---|
| SGD (lr 0.05) | XX.X% | Slowest to converge |
| Momentum (lr 0.01) | XX.X% | Smoother than SGD |
| Adam (lr 0.001) | XX.X% | Fastest early progress |

![Optimizer comparison](results/optimizers.png)

### Overfitting experiment

Plain Adam showed a gap between training and validation accuracy. I reduced it with L2 regularization, early stopping and random-shift data augmentation.

| Run | Train acc | Val acc | Test acc |
|---|---|---|---|
| Adam only | XX.X% | XX.X% | XX.X% |
| Adam + L2 + early stopping | XX.X% | XX.X% | XX.X% |
| Adam + L2 + early stopping + shift augmentation (**final**) | XX.X% | XX.X% | XX.X% |

![Overfitting before and after](results/overfitting.png)

## How backpropagation was verified

`tests/test_gradients.py` builds a tiny network, nudges every weight and bias up and down by `1e-5`, measures the loss change, and checks that it matches my backprop gradient to within `1e-6`. This test passes, which confirms the backward pass is mathematically correct.

For softmax with cross-entropy, the output-layer gradient simplifies to `(predicted probabilities - one-hot labels) / batch size`. Hidden-layer blame is passed backward through the weights and gated by the ReLU derivative.

## The "Why did it predict this?" panel

1. **Layer activations:** which neurons fired in each layer. Most hidden neurons are off for any single input.
2. **What neurons look for:** the first-layer weights of the most active neurons, shown as 28x28 images.
3. **Pixel influence:** a heatmap of the gradient of the predicted class score with respect to the input pixels. Red pixels support the answer, blue pixels argue against it.

![Layer activations : Hidden layer 1](docs/explain1.png)
![Layer activations : Hidden layer 2](docs/explain2.png)
![Layer activations : Output layer](docs/explain3.png)
![What neurons look for](docs/explain4.png)
![Pixel influence](docs/explain5.png)

## Failure analysis

- **6 vs G (and B/H):** handwritten 6 and G look very similar in EMNIST, and a plain fully connected network has no built-in way to separate them. My hand-drawn 6 was often predicted as G before augmentation.
- **Stroke style mismatch:** my drawing-pad strokes were thicker and larger than EMNIST characters. I reduced the pen width and the character box size, which helped.
- **Position sensitivity:** an MLP sees raw pixels, so small shifts change its input a lot. Shift augmentation improved robustness on my own drawings.
- **Merged classes:** EMNIST Balanced merges look-alike upper and lower case letters (for example c/C, o/O, s/S), so those come out as capitals.
- **Mitigation in the app:** a "Digits only / Letters only" switch removes impossible answers when the user knows what they're drawing.
- **Possible next steps:** a convolutional network, more augmentation (rotation, scaling), and fine-tuning on my own saved drawings.

## MLOps

- **Tests:** `pytest` covers the gradient check, model loading and output shape, preprocessing, and accuracy on real data.
- **CI:** GitHub Actions runs the tests on every push (`.github/workflows/test.yml`).
- **Experiment tracking:** MLflow logs parameters, per-epoch metrics, test accuracy and the model file for every run.
- **Deployment:** Streamlit Community Cloud with pinned dependencies and Python 3.12.

## Project structure

```
NeuraInk/
├── app.py                  # Streamlit app
├── src/
│   ├── network.py          # layers, forward pass, loss, backprop
│   ├── optimizers.py       # SGD, Momentum, Adam
│   ├── train.py            # training loop, L2, early stopping, augmentation
│   ├── experiments.py      # runs experiments, logs to MLflow
│   ├── data.py             # MNIST and EMNIST loaders
│   ├── preprocess.py       # canvas drawing -> 28x28 input
│   ├── predict.py          # model loading, top-k predictions
│   ├── explain.py          # activations, weight images, heatmap
│   └── plot.py             # result graphs
├── tests/                  # pytest tests
├── models/                 # saved weights (.npz)
├── results/                # metrics (.json) and plots (.png)
├── requirements.txt        # app dependencies
└── requirements-dev.txt    # training and testing dependencies
```

## Run it yourself

Requires **Python 3.12** (newer versions may lack prebuilt packages for the pinned libraries).

```bash
git clone https://github.com/ThuthiBhav/NeuraInk.git
cd NeuraInk
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
pip install -r requirements-dev.txt
```

**Run the app:**
```bash
streamlit run app.py
```

**Run the tests:**
```bash
pytest
```

**Train (downloads EMNIST, about 560 MB, on the first run):**
```bash
python src/experiments.py adam_aug
python src/plot.py
```

**View MLflow runs:**
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Tech stack

Python, NumPy, Streamlit, pandas, Pillow, matplotlib, pytest, MLflow, GitHub Actions

## What I learned

Implementing backpropagation by hand and verifying it with numerical gradients, how optimizers differ in practice, how to diagnose and reduce overfitting, why preprocessing must match the training data, and how to debug dependency conflicts across local and cloud environments.