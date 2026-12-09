# Deep Learning from First Principles: Vectorized MLP in NumPy vs. TensorFlow / Keras

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Engine-013243.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%202.x-Benchmark%20Baseline-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics%20%26%20EDA-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)

A vectorized **Multilayer Perceptron (MLP)** implemented from first principles in pure **NumPy**, verified with finite-difference gradient checking and 1-step **TensorFlow / Keras** autograd parity, and benchmarked across 5 random seeds on **Iris** and **MNIST**.

---

## Multi-Seed Benchmark Summary

Evaluated across **5 random seeds** (`[42, 101, 202, 303, 404]`) on identical stratified hold-out test sets using `scikit-learn` accuracy and Macro F1:

| Task / Dataset | Architecture | Loss | Implementation | Test Accuracy (%) | Test Macro F1 | Training Time (s) |
|---|---|---|---|:---:|:---:|:---:|
| **Iris Binary** (*Setosa vs. Other*) | $4 \to 8 \to 1$ | BCE | **NumPy Scratch MLP** | **100.00% ± 0.00%** | **1.0000 ± 0.0000** | **0.049s ± 0.005s** |
| **Iris Binary** (*Setosa vs. Other*) | $4 \to 8 \to 1$ | BCE | TensorFlow / Keras | 100.00% ± 0.00% | 1.0000 ± 0.0000 | 4.592s ± 0.309s |
| **MNIST Binary** (*Digit 0 vs. 1*) | $784 \to 32 \to 1$ | BCE | **NumPy Scratch MLP** | **99.82% ± 0.07%** | **0.9982 ± 0.0008** | **0.579s ± 0.087s** |
| **MNIST Binary** (*Digit 0 vs. 1*) | $784 \to 32 \to 1$ | BCE | TensorFlow / Keras | 99.88% ± 0.04% | 0.9988 ± 0.0004 | 2.780s ± 0.381s |
| **Iris Multi-Class** (*3 Species*) | $4 \to 16 \to 8 \to 3$ | BCE (OvA) | **NumPy Scratch MLP** | **96.00% ± 2.49%** | **0.9600 ± 0.0249** | **0.116s ± 0.009s** |
| **Iris Multi-Class** (*3 Species*) | $4 \to 16 \to 8 \to 3$ | BCE (OvA) | TensorFlow / Keras | 96.67% ± 2.11% | 0.9666 ± 0.0211 | 8.464s ± 0.100s |
| **MNIST 10-Class** (*OvA BCE*) | $784 \to 64 \to 10$ | BCE (OvA) | **NumPy Scratch MLP** | **93.31% ± 0.29%** | **0.9323 ± 0.0029** | **4.795s ± 0.088s** |
| **MNIST 10-Class** (*OvA BCE*) | $784 \to 64 \to 10$ | BCE (OvA) | TensorFlow / Keras | 93.44% ± 0.11% | 0.9335 ± 0.0012 | 8.266s ± 0.273s |
| **MNIST 10-Class** (*Softmax CCE*) | $784 \to 64 \to 10$ | CCE (Softmax) | **NumPy Scratch MLP** | **95.03% ± 0.41%** | **0.9497 ± 0.0042** | **4.869s ± 0.042s** |
| **MNIST 10-Class** (*Softmax CCE*) | $784 \to 64 \to 10$ | CCE (Softmax) | TensorFlow / Keras | 94.70% ± 0.42% | 0.9464 ± 0.0042 | 8.103s ± 0.233s |

![5-Seed Accuracy and Training Latency Comparison](assets/benchmark_summary.png)

---

## Visual Highlights

### BCE vs. MSE Output Gradient Saturation ($b^{[L]} = -4.5$)
Under adverse saturated initialization ($\hat{y} \approx 0.011$), BCE sustains a **$34.6\times$ stronger** initial output gradient norm than MSE and jumps to **98.7%** test accuracy in Epoch 1, while MSE stalls at **46.3%**.

![BCE vs. MSE Gradient Saturation Diagnostics](assets/bce_vs_mse_saturation.png)

### MNIST 10-Class Learning Curves (NumPy Scratch vs. TensorFlow / Keras)
Pure NumPy tracks TensorFlow / Keras loss and accuracy trajectories across epochs without deep learning framework dependencies.

![MNIST 10-Class Loss and Accuracy Curves](assets/mnist_10class_diagnostics.png)

---

## Key Technical Highlights

* **Pure-NumPy Backpropagation:** Arbitrary layer widths, ReLU hidden units, Sigmoid and Softmax outputs, mini-batch SGD, BCE/MSE/CCE losses, and configurable `dtype` (`float64` default).
* **Numerical Verification:**
  * Two-sided finite-difference gradient checks across binary and 2-hidden-layer multi-class networks (relative Frobenius error $\le 1.8 \times 10^{-10}$).
  * Weight-injection parity tests against Keras autograd matching forward passes and 1-step SGD updates to $< 10^{-7}$ (`float32` precision floor vs. `ScratchMLP`'s `float64`).
* **One-vs-All vs. Softmax CCE:** Explains the $1/K$ gradient attenuation in multi-output BCE and compares OvA Sigmoid against Softmax + CCE on 10-class MNIST ($93.31\%$ vs. $95.03\%$).
* **Variance-Compensated Initialization:** Truncated normal He and Glorot initializers on $[-2\sigma, 2\sigma]$ divided by $c = \sqrt{1 - \frac{4\phi(2)}{2\Phi(2) - 1}} \approx 0.8796$ to match Keras target variance.
* **Leak-Free Pipeline:** `StandardScaler` fit strictly on training splits, unified stratified splits across all datasets, and passive diagnostic curve logging (`X_eval`) with zero test-set tuning.

---

## Mathematical Formulation

### 1. Forward Propagation
Given a mini-batch $a^{[0]} = X \in \mathbb{R}^{m \times d_{\text{in}}}$:
$$z^{[l]} = a^{[l-1]} W^{[l]} + b^{[l]}, \quad a^{[l]} = g^{[l]}(z^{[l]}), \quad l = 1, \dots, L$$
* **Hidden Layers (ReLU):** $g(z) = \max(0, z)$
* **Output Layer (Sigmoid — Binary & OvA):** $\sigma(z) = \frac{1}{1 + e^{-z}}$
* **Output Layer (Softmax — Categorical):** $\operatorname{softmax}(z)_k = \frac{e^{z_k - \max_j z_j}}{\sum_{j=1}^K e^{z_j - \max_j z_j}}$

### 2. Weight Initialization
Weights are sampled from a truncated normal distribution on $[-2\sigma, 2\sigma]$ with truncation standard-deviation factor:
$$c = \sqrt{\operatorname{Var}(Z \mid |Z| \le 2)} = \sqrt{1 - \frac{4\phi(2)}{2\Phi(2) - 1}} \approx 0.8796$$
* **He Normal (ReLU):** $\sigma_{\text{sample}} = \frac{1}{c}\sqrt{\frac{2}{n^{[l-1]}}}$
* **Glorot / Xavier Normal (Sigmoid / Softmax):** $\sigma_{\text{sample}} = \frac{1}{c}\sqrt{\frac{2}{n^{[l-1]} + n^{[l]}}}$

### 3. Loss Functions & Output Gradients
With $\delta_i^{[L]} \triangleq m \frac{\partial \mathcal{L}}{\partial z_i^{[L]}}$ for batch size $m$ and $K$ output units:
* **BCE + Sigmoid:**
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{m K} \sum_{i=1}^m \sum_{k=1}^K \left[ y_{ik} \log(\hat{y}_{ik}) + (1 - y_{ik}) \log(1 - \hat{y}_{ik}) \right] \implies \delta_i^{[L]} = \frac{1}{K}(\hat{y}_i - y_i)$$
* **MSE + Sigmoid:**
  $$\mathcal{L}_{\text{MSE}} = \frac{1}{m K} \sum_{i=1}^m \sum_{k=1}^K (y_{ik} - \hat{y}_{ik})^2 \implies \delta_i^{[L]} = \frac{2}{K}(\hat{y}_i - y_i) \odot \hat{y}_i(1 - \hat{y}_i)$$
* **CCE + Softmax (one-hot targets, $\sum_k y_{ik} = 1$):**
  $$\mathcal{L}_{\text{CCE}} = -\frac{1}{m} \sum_{i=1}^m \sum_{k=1}^K y_{ik} \log(\hat{y}_{ik}) \implies \delta_i^{[L]} = \hat{y}_i - y_i$$

### 4. Backpropagation & SGD Updates
For hidden layers $l = L-1, \dots, 1$:
$$\delta^{[l]} = \left( \delta^{[l+1]} (W^{[l+1]})^T \right) \odot \mathbb{I}(z^{[l]} > 0)$$
$$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{1}{m} (a^{[l-1]})^T \delta^{[l]}, \quad \frac{\partial \mathcal{L}}{\partial b^{[l]}} = \frac{1}{m} \sum_{i=1}^m \delta_i^{[l]}$$
$$W^{[l]} \leftarrow W^{[l]} - \eta \frac{\partial \mathcal{L}}{\partial W^{[l]}}, \quad b^{[l]} \leftarrow b^{[l]} - \eta \frac{\partial \mathcal{L}}{\partial b^{[l]}}$$

---

## Setup & Reproduction

```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Unix/macOS:
source venv/bin/activate

pip install -r requirements.txt
jupyter notebook Neural_Network_From_Scratch.ipynb
```

All cells in [Neural_Network_From_Scratch.ipynb](Neural_Network_From_Scratch.ipynb) are pre-executed in order (`[1]`–`[16]`).
