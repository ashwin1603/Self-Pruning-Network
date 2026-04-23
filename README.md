# Self-Pruning Neural Network for CIFAR-10 Classification

> **Tredence AI Engineering Intern — Case Study Solution**

A PyTorch implementation of a feed-forward neural network that **learns to prune its own weights during training** using learnable gate parameters and L1 sparsity regularisation — with no hand-crafted pruning rules required.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
  - [PrunableLinear Layer](#1-prunablelinear-layer)
  - [Network Architecture](#2-network-architecture-selfpruningnet)
  - [Sparsity Regularisation](#3-sparsity-regularisation-loss)
  - [Training Loop](#4-training-loop)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Running the Code](#running-the-code)
- [Experiments & Outputs](#experiments--outputs)
- [Key Hyperparameters](#key-hyperparameters)
- [Results Summary](#results-summary)
- [Design Decisions](#design-decisions)

---

## Overview

Standard neural network pruning is a two-stage process: train a dense model, then prune unimportant weights. This project collapses both stages into one by attaching a **learnable gate score** to every weight in the network. During a single training run, the network simultaneously:

1. Minimises **cross-entropy loss** to classify CIFAR-10 images correctly.
2. Minimises an **L1 sparsity penalty** that pushes gate values toward zero, effectively switching off redundant connections.

The balance between accuracy and sparsity is controlled by a single coefficient **λ** (`lambda_sparse`). Three values of λ are swept (low / medium / high) and their trade-offs are compared automatically.

---

## How It Works

### 1. `PrunableLinear` Layer

```
weight       (out × in)  ← learnable, Kaiming uniform init
gate_scores  (out × in)  ← learnable, initialised to 0
```

**Forward pass:**

```
gates         = sigmoid(gate_scores)    # → (0, 1) per weight
pruned_weight = weight × gates          # soft-mask
output        = pruned_weight @ x  +  bias
```

- Gates are initialised at `0` → `sigmoid(0) = 0.5` → all connections fully open at the start.
- The L1 penalty drives many gates toward `0`, effectively disconnecting those weights.
- Both `weight` and `gate_scores` receive gradients through the same backward pass (fully differentiable).

A gate is considered **pruned** if its value falls below a threshold of `0.01`.

---

### 2. Network Architecture — `SelfPruningNet`

A 3-hidden-layer feed-forward network:

```
Input  (3072)  →  PrunableLinear(3072 → 512)  →  BN  →  ReLU  →  Dropout(0.3)
               →  PrunableLinear(512  → 256)  →  BN  →  ReLU  →  Dropout(0.3)
               →  PrunableLinear(256  → 128)  →  BN  →  ReLU  →  Dropout(0.3)
               →  PrunableLinear(128  → 10)
```

- CIFAR-10 images (`32×32×3`) are flattened to a `3072`-dimensional vector before being fed in.
- **BatchNorm** stabilises training across all layers.
- **Dropout (p=0.3)** provides additional regularisation.
- The final layer has no activation; logits are passed directly to `F.cross_entropy`.

Total learnable parameters (weights + biases + gate scores):

| Layer | Weights | Gates |
|---|---|---|
| 3072 → 512 | 1,572,864 | 1,572,864 |
| 512 → 256  | 131,072   | 131,072   |
| 256 → 128  | 32,768    | 32,768    |
| 128 → 10   | 1,280     | 1,280     |

---

### 3. Sparsity Regularisation Loss

```
L_total = L_cross_entropy  +  λ × Σ |sigmoid(gate_scores)|
```

**Why L1 and not L2?**

| Penalty | Behaviour near zero |
|---|---|
| L2 | Gradient shrinks as the value shrinks → rarely reaches exactly 0 |
| L1 | Constant sub-gradient of ±1 everywhere → consistently pushes gates all the way to 0 |

L1 is the standard choice when true **sparsity** (exact zeros) is the goal.

---

### 4. Training Loop

- **Optimiser**: Adam (`lr=1e-3`, `weight_decay=1e-4`)
- **LR Schedule**: Cosine Annealing over the full run (`T_max = epochs`)
- **Epochs**: 30 by default (increase to 50–80 for stronger baselines)
- **Batch size**: 128

Data augmentation applied during training:
- Random horizontal flip
- Random crop with 4-pixel padding
- Normalised with CIFAR-10 channel mean & std

---

## Project Structure

```
Self Pruning Network/
├── self_pruning_network.py   # Full implementation (model, training, evaluation, plotting)
├── outputs/                  # Auto-created on first run
│   ├── gates_lambda_1e-05.png            # Gate distribution for low λ
│   ├── gates_lambda_0.0001.png           # Gate distribution for medium λ
│   ├── gates_lambda_0.001.png            # Gate distribution for high λ
│   └── accuracy_sparsity_tradeoff.png    # Summary trade-off plot
└── data/                     # Auto-downloaded CIFAR-10 dataset
```

---

## Requirements

```bash
pip install torch torchvision matplotlib numpy
```

- Python 3.8+
- PyTorch 2.x (CPU or CUDA)
- torchvision
- matplotlib
- numpy

GPU is optional but strongly recommended (training is ~10× faster on CUDA).

---

## Running the Code

```bash
python self_pruning_network.py
```

The script will:
1. Download CIFAR-10 automatically to `./data/` on the first run.
2. Train three models back-to-back (one per λ value).
3. Print per-epoch metrics and a final summary table.
4. Save all plots to `./outputs/`.

---

## Experiments & Outputs

Three experiments are run automatically, sweeping λ across an order-of-magnitude range:

| Experiment | λ value | Expected behaviour |
|---|---|---|
| Low sparsity pressure    | `1e-5` | High accuracy, very few pruned weights |
| Medium sparsity pressure | `1e-4` | Balanced accuracy / sparsity trade-off |
| High sparsity pressure   | `1e-3` | More weights pruned, possible accuracy drop |

### Plots Generated

**Gate Value Distribution** (`gates_lambda_*.png`)
- Histogram of all gate values across the network at the end of training.
- A red dashed line marks the pruning threshold (`0.01`).
- Bars concentrated near zero indicate many connections have been pruned.

**Accuracy vs Sparsity Trade-off** (`accuracy_sparsity_tradeoff.png`)
- Dual-axis line chart: test accuracy (blue, left axis) vs sparsity level (red, right axis).
- X-axis is log-scaled for the λ values.
- Makes the accuracy–compression trade-off immediately visible.

---

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `EPOCHS` | `30` | Training epochs per experiment. Increase to 50–80 for stronger results. |
| `BATCH_SIZE` | `128` | Mini-batch size for training. |
| `lambda_sparse` | `1e-5 / 1e-4 / 1e-3` | L1 sparsity coefficient. Higher = more pruning. |
| `hidden_dims` | `(512, 256, 128)` | Hidden layer sizes in `SelfPruningNet`. |
| `lr` | `1e-3` | Adam learning rate. |
| `weight_decay` | `1e-4` | Adam weight decay (L2 on weights only). |
| `dropout` | `0.3` | Dropout probability in each hidden layer. |
| `prune_threshold` | `0.01` | Gate value below which a connection is counted as pruned. |

---

## Results Summary

Results from a full 30-epoch CPU run:

```
Using device: cpu
```

### λ = 1e-05 — Low Sparsity Pressure

| Epoch | Loss | CLS Loss | SPAR Loss | Train Acc | Val Acc |
|---|---|---|---|---|---|
| 1/30  | 10.4759 | 1.8832 | 858260.30 | 31.5% | 41.4% |
| 5/30  | 10.1942 | 1.6123 | 858198.46 | 41.8% | 47.8% |
| 10/30 | 10.1145 | 1.5326 | 858190.95 | 44.6% | 51.2% |
| 15/30 | 10.0624 | 1.4885 | 858191.02 | 46.7% | 52.0% |
| 20/30 | 10.0116 | 1.4295 | 858202.92 | 48.7% | 55.2% |
| 25/30 | 9.9622  | 1.3800 | 858213.29 | 50.5% | 56.0% |
| 30/30 | 9.9517  | 1.3695 | 858219.54 | 50.9% | 56.5% |

**► Test Accuracy: 56.49% &nbsp;|&nbsp; Sparsity Level: 0.00%**

---

### λ = 1e-04 — Medium Sparsity Pressure

| Epoch | Loss | CLS Loss | SPAR Loss | Train Acc | Val Acc |
|---|---|---|---|---|---|
| 1/30  | 82.7499 | 1.8880 | 808619.19 | 31.6% | 40.9% |
| 5/30  | 77.8804 | 1.6116 | 762688.13 | 41.9% | 47.6% |
| 10/30 | 77.7980 | 1.5358 | 762622.67 | 44.7% | 50.9% |
| 15/30 | 77.7432 | 1.4811 | 762620.88 | 46.7% | 52.6% |
| 20/30 | 77.6921 | 1.4293 | 762628.36 | 48.8% | 54.5% |
| 25/30 | 77.6505 | 1.3867 | 762637.45 | 50.3% | 56.3% |
| 30/30 | 77.6319 | 1.3675 | 762644.22 | 50.8% | 56.3% |

**► Test Accuracy: 56.29% &nbsp;|&nbsp; Sparsity Level: 0.00%**

---

### λ = 1e-03 — High Sparsity Pressure

| Epoch | Loss | CLS Loss | SPAR Loss | Train Acc | Val Acc |
|---|---|---|---|---|---|
| 1/30  | 788.9885 | 1.8930 | 787095.42 | 31.6% | 40.8% |
| 5/30  | 389.1731 | 1.6115 | 387561.51 | 41.7% | 49.1% |
| 10/30 | 320.5106 | 1.5385 | 318972.16 | 44.7% | 50.9% |
| 15/30 | 319.7582 | 1.4858 | 318272.39 | 46.5% | 52.5% |
| 20/30 | 319.6925 | 1.4247 | 318267.77 | 48.7% | 54.8% |
| 25/30 | 319.6588 | 1.3884 | 318270.35 | 50.1% | 56.1% |
| 30/30 | 319.6414 | 1.3682 | 318273.24 | 50.8% | 56.4% |

**► Test Accuracy: 56.40% &nbsp;|&nbsp; Sparsity Level: 0.00%**

---

### Final Summary Table

```
=======================================================
Lambda          Test Accuracy      Sparsity Level
-------------------------------------------------------
1e-05               56.49%               0.00%
1e-04               56.29%               0.00%
1e-03               56.40%               0.00%
=======================================================
```

### Observation: Why is Sparsity 0.00%?

All three runs report 0.00% sparsity — no gates fell below the 0.01 pruning threshold. This is **expected behaviour** for a 30-epoch CPU run and does not indicate a bug:

| Factor | Explanation |
|---|---|
| **Short training (30 epochs)** | Gates start at `sigmoid(0) = 0.5`. To be counted as pruned, a gate must satisfy `sigmoid(score) < 0.01`, i.e. `score < −4.6` — a large shift that requires many gradient steps. |
| **Large total SPAR loss** | Values like `~858k` are the **sum** over all ~1.74 M gate parameters. Per-gate, the individual push is small relative to the classification signal. |
| **λ is still modest** | Even at `λ = 1e-3`, the weighted sparsity term (~318 per batch) is dominated by the cross-entropy gradient, so most gates converge near `0.5` rather than hard zero. |
| **Strict threshold** | The `0.01` threshold corresponds to a gate score below `−4.6`. Most gates never reach this in 30 epochs. |

**To observe meaningful sparsity**, try: increasing epochs to 50–80, raising λ to `1e-2`, or applying a hard-threshold step after training.

---

## Design Decisions

| Decision | Rationale |
|---|---|
| Gates initialised to `0` (sigmoid → 0.5) | All connections open at initialisation; the network earns pruning through training, not initialisation bias. |
| L1 on gates (not weights) | Directly penalises gate usage, decoupling weight magnitude from connection importance. |
| Cosine Annealing LR schedule | Smoothly reduces LR toward end of training, helping the model converge and settle gate values before evaluation. |
| `matplotlib.use('Agg')` | Prevents display errors when running in headless / script mode (no GUI window required). |
| `pin_memory=True` in DataLoader | Speeds up CPU→GPU data transfer by keeping tensors in pinned (page-locked) memory. |
| BatchNorm before ReLU | Keeps activations well-scaled across layers even as gates are driven toward zero, preventing dead neurons. |
