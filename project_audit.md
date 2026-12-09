# Audit Report: Project.ipynb

## Assignment Requirements Recap

1. Build NN from scratch (no deep learning libraries) with **Sigmoid output**
2. Apply on **IRIS** and **MNIST**
3. Handle **binary vs multi-class** differences, explain design choices
4. Implement same task using a **library** (TF/Keras/PyTorch)
5. Compare: **performance**, **training behavior**, **limitations**, **advantages**
6. **Clean code**, clear explanations, proper evaluation

---

## Compliance Check

### ✅ Requirements Met

| Requirement | Status | Notes |
|---|---|---|
| NN from scratch (no DL libs) | ✅ | Uses only NumPy for the `MLP` class |
| Sigmoid on output layer | ✅ | Last layer uses `sigmoid(z)` |
| IRIS dataset | ✅ | Loaded via `load_iris()` |
| MNIST dataset | ✅ | Loaded via `fetch_openml('mnist_784')` — real MNIST |
| Library implementation | ✅ | Uses TensorFlow/Keras (`Sequential`, `Dense`) |
| Loss curves comparison | ✅ | Side-by-side training loss plots |
| Accuracy comparison | ✅ | Table with all 4 models |
| Limitations discussed | ✅ | Vanishing gradient section |
| Advantages of libraries discussed | ✅ | 4 clear points |
| Binary vs multi-class explained | ✅ | Markdown section explains one-vs-all approach |

---

### ⚠️ Issues & Concerns

#### 1. **CRITICAL: Incorrect Backpropagation Gradient**

```python
delta = (y_pred - y_true) * sigmoid_derivative(self.z_values[-1])
```

This multiplies `(a - y)` by `sigmoid_derivative(z)`. But when using **MSE loss** with sigmoid output, the gradient is:

```
dL/dz = -(y - a) * sigmoid'(z) = (a - y) * sigmoid'(z)
```

So the code IS correct **for MSE loss**. However, there's a subtle issue:

- The `sigmoid_derivative` function computes `sigmoid(x) * (1 - sigmoid(x))` — it takes the raw `z` and applies sigmoid **again** inside the derivative. This is correct only if you pass in `z_values` (pre-activation), which the code does.
- But the function calls `sigmoid(x)` internally on the already-raw z, so it's computing `sig(z) * (1 - sig(z))`, which **is correct**.

**Verdict:** The backprop math is actually correct for MSE + Sigmoid. No bug here.

---

#### 2. **Uses MSE Loss Instead of BCE**

The scratch model uses **Mean Squared Error** (SSE/MSE):
```python
def compute_loss(self, X, y_true):
    y_pred = self.forward(X)
    return 0.5 * np.mean(np.sum((y_true - y_pred)**2, axis=1))
```

And the Keras model also uses MSE:
```python
loss='mse'
```

> [!WARNING]
> **This is a questionable design choice.** While MSE works for classification, it's not the standard or optimal loss for sigmoid outputs. **Binary Cross-Entropy (BCE)** is the natural loss for sigmoid because:
> - BCE penalizes confident wrong predictions much more heavily
> - The gradient `(a - y)` simplifies cleanly for BCE+sigmoid (no need to multiply by sigmoid derivative)
> - MSE+sigmoid can lead to slower convergence due to the extra sigmoid derivative term
>
> **Suggestion:** The markdown should explicitly acknowledge that MSE was chosen and explain why (or better: switch to BCE).

---

#### 3. **MNIST Data Subset**

```python
X_mnist = mnist.data.values[:20000] / 255.0
y_mnist = mnist.target.astype(int).values[:20000]
```

> [!IMPORTANT]
> Only **20,000 samples** are used out of 70,000. This should be explicitly noted and justified. Using `fetch_openml` is also much slower than loading from `keras.datasets.mnist`. There's no mention of why only 20k were used.

---

#### 4. **No Binary Classification Example**

The markdown explains binary vs multi-class conceptually:
> "For binary classification, a single output node with a Sigmoid activation is sufficient..."

But **there is no actual binary classification implementation** in the notebook. Both IRIS and MNIST are treated as multi-class (one-hot + multiple sigmoid outputs).

> [!WARNING]
> The assignment says: *"You must handle the differences between binary and multi-class classification properly."* Without a concrete binary classification example (e.g., Setosa vs Not-Setosa with 1 output neuron), the notebook only **explains** the difference — it doesn't **demonstrate** it.

---

#### 5. **No Validation Loss Tracking**

- The scratch model only computes training loss — no validation loss is tracked
- The Keras model also doesn't pass `validation_data`
- There are **no validation loss curves** — only training loss

> [!NOTE]
> Without validation tracking, there's no way to evaluate overfitting, which is an important part of "training behavior."

---

#### 6. **No Classification Report or Confusion Matrix**

Only accuracy is reported. No per-class metrics (precision, recall, F1) and no confusion matrix.

> [!NOTE]
> The assignment says *"accuracy and any relevant metrics."* Per-class metrics would strengthen the evaluation significantly.

---

#### 7. **Weight Initialization**

```python
self.weights = [np.random.randn(...) * np.sqrt(1. / self.sizes[i]) ...]
```

Uses Xavier-like initialization (`sqrt(1/fan_in)`) for **all layers**, including ReLU layers. He initialization (`sqrt(2/fan_in)`) is recommended for ReLU layers to maintain stable variance.

> [!NOTE]
> Not a critical issue, but using He init for ReLU layers and Xavier for the sigmoid output is the standard practice.

---

#### 8. **TensorFlow Imported at the Top**

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
```

TensorFlow is imported in the **same cell** as NumPy, before the "from scratch" section. This blurs the line between "scratch" and "library" stages.

> [!NOTE]
> **Suggestion:** Move TF imports to a separate cell just before Stage 2 to make the separation clearer.

---

#### 9. **No Separate Train/Test Evaluation for Keras Accuracy**

```python
tf_iris_acc = tf_iris.evaluate(X_test_ir, y_test_ir, verbose=0)[1]
```

The Keras `evaluate` returns the `accuracy` metric, but with sigmoid + MSE + one-hot targets, Keras's built-in accuracy metric reports **per-neuron binary accuracy**, not multi-class accuracy. This could inflate the number.

> [!WARNING]
> For a fair comparison, both scratch and Keras should use `sklearn.accuracy_score` on the argmax predictions. The scratch model does this correctly, but the Keras model uses Keras's own metric.

---

#### 10. **No Markdown Between Code Sections**

The notebook has only **1 markdown cell** (at the very end). All training, evaluation, and plotting are in code cells without explanatory text between them.

> [!WARNING]
> The assignment says: *"Clear explanation of architecture and training process."* Having all explanations crammed into one final markdown block makes the notebook hard to follow. Section headers and brief explanations should precede each code cell.

---

## Summary of Suggested Improvements

| # | Issue | Priority | Fix |
|---|---|---|---|
| 1 | No binary classification example | **High** | Add Setosa vs Not-Setosa with 1 output neuron |
| 2 | MSE loss instead of BCE | **Medium** | Either switch to BCE or explicitly justify MSE |
| 3 | Keras accuracy metric is misleading | **High** | Use `sklearn.accuracy_score` for Keras too |
| 4 | Only 20k MNIST samples with no justification | **Medium** | Use full dataset or explain why subset |
| 5 | No validation loss tracking | **Medium** | Add validation_data to both models |
| 6 | No classification report / confusion matrix | **Medium** | Add per-class metrics for all models |
| 7 | All explanations in one markdown at the end | **High** | Add section headers and markdown throughout |
| 8 | TF imported before scratch section | **Low** | Move TF imports to Stage 2 |
| 9 | Xavier init used for ReLU layers | **Low** | Use He init for ReLU, Xavier for sigmoid |
| 10 | No progress printing during scratch training | **Low** | Add periodic loss printing |

---

## Overall Assessment

The notebook covers most of the assignment requirements and the mathematical explanations in the final markdown section are strong. However, it has several structural and technical issues that could cost points:

- **Biggest gap:** No actual binary classification implementation (only explanation)
- **Unfair comparison:** Keras accuracy metric differs from scratch metric
- **Poor structure:** All markdown at the end instead of throughout
- **Missing metrics:** No confusion matrix or per-class evaluation
