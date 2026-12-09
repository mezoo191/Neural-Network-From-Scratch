# Deep Learning from First Principles: Vectorized Multilayer Perceptron (MLP)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Engine-013243.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%202.x-Benchmark%20Baseline-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics%20%26%20EDA-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)

An end-to-end Machine Learning and Deep Learning project implementing a fully vectorized **Multilayer Perceptron (MLP)** from mathematical first principles using pure **NumPy**, verified with finite-difference gradient checking and step-by-step **TensorFlow / Keras** autograd parity, and benchmarked across 5 random seeds on **Iris** and **MNIST**.

---

## Project Overview & Technical Highlights

Rather than treating neural network frameworks as black boxes, this project derives, implements, verifies, and benchmarks deep feedforward networks from scratch:

* **Vectorized Analytical Backpropagation:** Complete derivation and pure-NumPy implementation of mini-batch SGD, activations (`ReLU`, `Sigmoid`, `Softmax`), and the multivariate chain rule across arbitrary layer depths.
* **Numerical & Framework Verification:**
  * Two-sided finite-difference gradient checks across all 4 loss/activation configurations (including 2-hidden-layer networks), achieving relative Frobenius errors $\le 1.8 \times 10^{-10}$.
  * Exact weight-injection parity testing against Keras autograd, matching forward activations and 1-step SGD updates to $< 10^{-7}$ (the `float32` precision floor).
* **Binary & Multi-Class Architectures:**
  * **Binary Classification ($K = 1$):** Single Sigmoid output unit on **Iris (Setosa vs. Other)** and **MNIST (Digit 0 vs. Digit 1)**.
  * **Multi-Class Classification ($K > 1$):** Comparison of **One-vs-All multi-sigmoid (BCE)** (including the $1/K$ gradient attenuation effect) and **Softmax + Categorical Cross-Entropy (CCE)** on **Iris (3 Species)** and **MNIST (10 Digits)**.
* **Loss Dynamics & Gradient Saturation (BCE vs. MSE):** Mathematical proof and adverse-initialization stress test ($b^{[L]} = -4.5$) showing BCE sustains a $33.6\times$ stronger initial output gradient norm than MSE and recovers to $98.10\%$ accuracy in 1 epoch vs. $47.50\%$ for MSE.
* **Variance-Compensated Initialization:** Truncated normal He Normal (for ReLU hidden layers) and Glorot/Xavier Normal (for output layers), scaled by $c = 0.87962566103423978$ to match Keras's exact post-truncation variance.
* **Leak-Free Workflow & Multi-Seed Benchmarking:** `StandardScaler` fit strictly on training splits, unified stratified partitioning, and 5-seed evaluation ($[42, 101, 202, 303, 404]$) reported as $\text{mean} \pm \text{std}$.

---

## Final Multi-Seed Benchmark Results: NumPy Scratch vs. TensorFlow / Keras

All models were evaluated across **5 random seeds** (`[42, 101, 202, 303, 404]`) on identical stratified hold-out test sets using `scikit-learn` accuracy and Macro F1:

| Task / Dataset | Architecture | Loss | Implementation | Test Accuracy (%) | Test Macro F1 | Training Time (s) |
|---|---|---|---|:---:|:---:|:---:|
| **Iris Binary** (*Setosa vs. Other*) | $4 \to 8 \to 1$ | BCE | **NumPy Scratch MLP** | **100.00% ± 0.00%** | **1.0000 ± 0.0000** | **0.039s ± 0.003s** |
| **Iris Binary** (*Setosa vs. Other*) | $4 \to 8 \to 1$ | BCE | TensorFlow / Keras | 100.00% ± 0.00% | 1.0000 ± 0.0000 | 3.677s ± 0.026s |
| **MNIST Binary** (*Digit 0 vs. 1*) | $784 \to 32 \to 1$ | BCE | **NumPy Scratch MLP** | **99.90% ± 0.00%** | **0.9990 ± 0.0000** | **0.527s ± 0.020s** |
| **MNIST Binary** (*Digit 0 vs. 1*) | $784 \to 32 \to 1$ | BCE | TensorFlow / Keras | 99.90% ± 0.00% | 0.9990 ± 0.0000 | 1.884s ± 0.030s |
| **Iris Multi-Class** (*3 Species*) | $4 \to 16 \to 8 \to 3$ | BCE (OvA) | **NumPy Scratch MLP** | **96.00% ± 2.49%** | **0.9600 ± 0.0249** | **0.092s ± 0.002s** |
| **Iris Multi-Class** (*3 Species*) | $4 \to 16 \to 8 \to 3$ | BCE (OvA) | TensorFlow / Keras | 96.67% ± 2.11% | 0.9666 ± 0.0211 | 7.126s ± 0.048s |
| **MNIST 10-Class** (*OvA BCE*) | $784 \to 64 \to 10$ | BCE (OvA) | **NumPy Scratch MLP** | **93.31% ± 0.29%** | **0.9323 ± 0.0029** | **3.607s ± 0.136s** |
| **MNIST 10-Class** (*OvA BCE*) | $784 \to 64 \to 10$ | BCE (OvA) | TensorFlow / Keras | 93.44% ± 0.11% | 0.9335 ± 0.0012 | 6.306s ± 0.090s |
| **MNIST 10-Class** (*Softmax CCE*) | $784 \to 64 \to 10$ | CCE (Softmax) | **NumPy Scratch MLP** | **95.03% ± 0.41%** | **0.9497 ± 0.0042** | **3.633s ± 0.172s** |
| **MNIST 10-Class** (*Softmax CCE*) | $784 \to 64 \to 10$ | CCE (Softmax) | TensorFlow / Keras | 94.70% ± 0.42% | 0.9464 ± 0.0042 | 6.180s ± 0.071s |

---

## Mathematical Formulation

### 1. Forward Propagation
Given input mini-batch $a^{[0]} = X \in \mathbb{R}^{m \times d_{\text{in}}}$:
$$z^{[l]} = a^{[l-1]} W^{[l]} + b^{[l]}, \quad a^{[l]} = g^{[l]}(z^{[l]}), \quad l = 1, \dots, L$$
* **Hidden Layers:** $g(z) = \max(0, z)$ (ReLU)
* **Output Layer (Binary & OvA Multi-Class):** $\sigma(z) = \frac{1}{1 + e^{-z}}$ (Sigmoid)
* **Output Layer (Categorical Multi-Class):** $\text{softmax}(z)_k = \frac{e^{z_k - \max_j z_j}}{\sum_{j=1}^K e^{z_j - \max_j z_j}}$

### 2. Loss Functions & Output Gradients (Aligned with Keras Scaling)
For mini-batch size $m$ and $K$ output units:

* **Binary Cross-Entropy (BCE) + Sigmoid:**
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{m \cdot K} \sum_{i=1}^m \sum_{k=1}^K \left[ y_{ik} \log(\hat{y}_{ik}) + (1 - y_{ik}) \log(1 - \hat{y}_{ik}) \right] \implies \delta_i^{[L]} = \frac{1}{K}(\hat{y}_i - y_i)$$
  The $\hat{y}(1 - \hat{y})$ Sigmoid derivative cancels out cleanly, preventing output gradient saturation.

* **Mean Squared Error (MSE) + Sigmoid:**
  $$\mathcal{L}_{\text{MSE}} = \frac{1}{m \cdot K} \sum_{i=1}^m \sum_{k=1}^K (y_{ik} - \hat{y}_{ik})^2 \implies \delta_i^{[L]} = \frac{2}{K}(\hat{y}_i - y_i) \odot \hat{y}_i(1 - \hat{y}_i)$$
  Retains the uncancelled $\sigma'(z) = \hat{y}(1 - \hat{y})$ term, causing severe vanishing gradients when predictions are confidently wrong.

* **Categorical Cross-Entropy (CCE) + Softmax (one-hot targets, $\sum_k y_{ik} = 1$):**
  $$\mathcal{L}_{\text{CCE}} = -\frac{1}{m} \sum_{i=1}^m \sum_{k=1}^K y_{ik} \log(\hat{y}_{ik}) \implies \delta_i^{[L]} = \hat{y}_i - y_i$$
  Avoids the $1/K$ gradient dilution of One-vs-All BCE, yielding faster and higher-accuracy convergence on 10-class MNIST ($95.03\%$ vs. $93.31\%$).

### 3. Backpropagation & SGD Updates
For hidden layers $l = L-1, \dots, 1$:
$$\delta^{[l]} = \left( \delta^{[l+1]} (W^{[l+1]})^T \right) \odot \mathbb{I}(z^{[l]} > 0)$$
$$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{1}{m} (a^{[l-1]})^T \delta^{[l]}, \quad \frac{\partial \mathcal{L}}{\partial b^{[l]}} = \frac{1}{m} \sum_{i=1}^m \delta^{[l]}_i$$
$$W^{[l]} \leftarrow W^{[l]} - \eta \frac{\partial \mathcal{L}}{\partial W^{[l]}}, \quad b^{[l]} \leftarrow b^{[l]} - \eta \frac{\partial \mathcal{L}}{\partial b^{[l]}}$$

---

## Getting Started & Reproduction

### 1. Clone & Set Up Environment
```bash
git clone <your-repo-url>
cd <repo-name>

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Unix/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Notebook
```bash
jupyter notebook Neural_Network_From_Scratch.ipynb
```
The notebook is cleanly pre-executed top-to-bottom (`[1]`–`[16]`), so all derivations, verification checks, training curves, confusion matrices, and multi-seed benchmark tables render immediately on GitHub or nbviewer.

---

## Suggested CV & LinkedIn Descriptions

### For your CV / Resume:
> **Deep Learning from First Principles: Vectorized Multilayer Perceptron (NumPy vs. TensorFlow / Keras)**
> * Built a fully vectorized MLP from scratch in pure NumPy supporting arbitrary depth, ReLU/Sigmoid/Softmax activations, BCE/MSE/CCE losses, and variance-compensated truncated normal He/Glorot initialization.
> * Verified analytical backpropagation with two-sided finite-difference gradient checks (relative Frobenius error $\le 1.8 \times 10^{-10}$) and 1-step SGD parity testing against Keras autograd ($< 10^{-7}$).
> * Proved mathematically and empirically under adverse saturation ($b^{[L]} = -4.5$) that BCE preserves a $33.6\times$ stronger initial output gradient than MSE and recovers to $98.1\%$ test accuracy in 1 epoch vs. $47.5\%$.
> * Benchmarked 5-seed accuracy, Macro F1, and CPU training runtime against TensorFlow/Keras across Iris and MNIST, matching Keras parity (**100.0%** Iris Binary, **99.9%** MNIST Binary, **96.0%** Iris 3-Class, **95.0%** MNIST 10-Class Softmax).

### For your LinkedIn Post:
> **Deep Learning from First Principles: Building & Verifying a Vectorized Neural Network in Pure NumPy vs. TensorFlow / Keras**
>
> Calling `model.fit()` is easy, but deriving and verifying the linear algebra and calculus underneath completely changes how you debug real models.
>
> In this project, I built a vectorized **Multilayer Perceptron (MLP)** from scratch in **pure NumPy** and benchmarked it across 5 random seeds against **TensorFlow / Keras**:
>
> * **Verified to Floating-Point Precision:** Passed two-sided finite-difference gradient checks across binary and 2-hidden-layer multi-class networks (relative error $\le 1.8 \times 10^{-10}$) and matched Keras autograd forward passes + 1-step SGD updates to $< 10^{-7}$ (`float32` floor).
> * **BCE vs. MSE Saturation Stress Test:** Under an adverse saturated initialization ($b^{[L]} = -4.5$), BCE maintained a $33.6\times$ stronger initial gradient norm than MSE and jumped to **98.1%** test accuracy in Epoch 1 (while MSE stayed stalled at **47.5%**).
> * **One-vs-All Sigmoid vs. Softmax + CCE:** Analyzed why multi-output BCE dilutes gradients by $1/K$ and showed Softmax + CCE boosting 10-class MNIST accuracy from **93.3%** to **95.0%**.
> * **5-Seed Benchmark Parity:** Matched TensorFlow / Keras across every task (**100%** Iris Binary, **99.9%** MNIST Binary, **96.0%** Iris 3-Class, **95.0%** MNIST 10-Class) with significantly lower CPU training overhead on small-to-medium workloads.
>
> Full notebook, derivations, and diagnostics on GitHub: [link]
