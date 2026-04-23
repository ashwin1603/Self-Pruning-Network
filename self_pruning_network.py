"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
Tredence AI Engineering Intern – Case Study Solution

This script implements a feed-forward neural network that learns to prune its own
weights during training using learnable gate parameters and L1 sparsity regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script mode
import numpy as np
import os


# ──────────────────────────────────────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ──────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that associates a learnable scalar gate
    with every weight. During the forward pass, each weight is multiplied by
    sigmoid(gate_score) before the matrix multiplication, so the gate value lies
    in (0, 1).  An L1 penalty on these gates (see Part 2) drives many of them to
    (near) zero, effectively pruning those connections.

    Gradient flow:
        dL/d(gate_scores)  flows through  sigmoid → element-wise mul → F.linear
        dL/d(weight)       flows through  element-wise mul → F.linear
    Both paths are differentiable, so a standard autograd optimizer (e.g. Adam)
    can update both sets of parameters jointly.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias – same initialisation as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

        # Gate scores: one scalar per weight, initialised near 0 so sigmoid ≈ 0.5
        # (fully open gates at the start – the network learns to close them).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Transform gate_scores → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)          # shape: (out, in)

        # Pruned weights: element-wise product keeps gradient flowing to both
        pruned_weights = self.weight * gates             # shape: (out, in)

        # Standard affine operation with pruned weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached) for analysis."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ──────────────────────────────────────────────────────────────────────────────
# Neural Network Architecture
# ──────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A 3-hidden-layer feed-forward network built entirely from PrunableLinear
    layers, designed for CIFAR-10 (32×32×3 = 3072 input features, 10 classes).
    """

    def __init__(self, input_dim: int = 3072, hidden_dims=(512, 256, 128),
                 num_classes: int = 10):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [num_classes]

        layers = []
        for i in range(len(dims) - 1):
            layers.append(PrunableLinear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:          # no activation after the last layer
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(0.3))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten (B, 3, 32, 32) → (B, 3072)
        return self.net(x)

    def prunable_layers(self):
        """Yield all PrunableLinear modules in the network."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m


# ──────────────────────────────────────────────────────────────────────────────
# PART 2: Sparsity Regularisation Loss
# ──────────────────────────────────────────────────────────────────────────────

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    L1 norm of all gate values across every PrunableLinear layer.

    Why L1 encourages sparsity:
        Unlike L2 (which shrinks values smoothly toward 0 but rarely reaches it),
        the L1 norm has a constant sub-gradient of ±1 everywhere except 0.  This
        means the optimiser always receives the same 'push' toward zero regardless
        of how small a gate already is, so many gates are driven all the way to 0.
    """
    total = torch.tensor(0.0, device=next(model.parameters()).device)
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total = total + gates.abs().sum()          # abs() is a no-op (gates > 0)
    return total


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128, data_dir: str = "./data"):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# PART 3: Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lambda_sparse, device):
    model.train()
    total_loss = total_cls_loss = total_spar_loss = correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        cls_loss  = F.cross_entropy(logits, labels)
        spar_loss = sparsity_loss(model)
        loss      = cls_loss + lambda_sparse * spar_loss

        loss.backward()
        optimizer.step()

        total_loss      += loss.item()       * images.size(0)
        total_cls_loss  += cls_loss.item()   * images.size(0)
        total_spar_loss += spar_loss.item()  * images.size(0)
        correct += logits.argmax(1).eq(labels).sum().item()
        n       += images.size(0)

    return {
        "loss":       total_loss      / n,
        "cls_loss":   total_cls_loss  / n,
        "spar_loss":  total_spar_loss / n,
        "accuracy":   100.0 * correct / n,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(1)
            correct += preds.eq(labels).sum().item()
            n       += images.size(0)
    return 100.0 * correct / n


def compute_sparsity(model, threshold: float = 1e-2) -> float:
    """Fraction of gates below *threshold* (treated as pruned)."""
    all_gates = []
    for layer in model.prunable_layers():
        all_gates.append(layer.get_gates().cpu().flatten())
    all_gates = torch.cat(all_gates)
    pruned    = (all_gates < threshold).sum().item()
    return 100.0 * pruned / all_gates.numel(), all_gates.numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Full Experiment for a Single Lambda
# ──────────────────────────────────────────────────────────────────────────────

def run_experiment(lambda_sparse: float, epochs: int, train_loader,
                   test_loader, device, label: str):
    print(f"\n{'='*60}")
    print(f"  λ = {lambda_sparse}  ({label})")
    print(f"{'='*60}")

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer,
                                lambda_sparse, device)
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            val_acc = evaluate(model, test_loader, device)
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss {stats['loss']:.4f} | "
                  f"CLS {stats['cls_loss']:.4f} | "
                  f"SPAR {stats['spar_loss']:.2f} | "
                  f"Train Acc {stats['accuracy']:.1f}% | "
                  f"Val Acc {val_acc:.1f}%")

    test_acc = evaluate(model, test_loader, device)
    sparsity_pct, gate_values = compute_sparsity(model)
    print(f"\n  ► Test Accuracy : {test_acc:.2f}%")
    print(f"  ► Sparsity Level: {sparsity_pct:.2f}%")

    return test_acc, sparsity_pct, gate_values, model


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(gate_values, lambda_val, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gate_values, bins=100, color="#2196F3", edgecolor="none", alpha=0.85)
    ax.set_xlabel("Gate Value", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lambda_val})", fontsize=13)
    ax.axvline(x=0.01, color="#F44336", linestyle="--",
               linewidth=1.2, label="Pruning threshold (0.01)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved gate distribution plot → {save_path}")


def plot_tradeoff(results, save_path):
    lambdas   = [r["lambda"] for r in results]
    accs      = [r["accuracy"] for r in results]
    sparsities= [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    color1, color2 = "#1565C0", "#C62828"

    ax1.set_xlabel("λ (Sparsity Coefficient)", fontsize=11)
    ax1.set_ylabel("Test Accuracy (%)", color=color1, fontsize=11)
    ax1.plot(lambdas, accs, "o-", color=color1, linewidth=2, markersize=7)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Sparsity Level (%)", color=color2, fontsize=11)
    ax2.plot(lambdas, sparsities, "s--", color=color2, linewidth=2, markersize=7)
    ax2.tick_params(axis="y", labelcolor=color2)

    ax1.set_xscale("log")
    plt.title("Accuracy vs Sparsity Trade-off", fontsize=13)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved trade-off plot → {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    EPOCHS     = 30          # increase to 50–80 for stronger baselines
    BATCH_SIZE = 128
    OUTPUT_DIR = "outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

    # Three lambda values: low / medium / high
    experiments = [
        (1e-5, "Low sparsity pressure"),
        (1e-4, "Medium sparsity pressure"),
        (1e-3, "High sparsity pressure"),
    ]

    results = []
    best_gates = None
    best_lambda = None

    for lam, label in experiments:
        acc, sparsity, gate_values, model = run_experiment(
            lambda_sparse=lam,
            epochs=EPOCHS,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            label=label,
        )
        results.append({"lambda": lam, "accuracy": acc, "sparsity": sparsity})

        # Save gate plot for each run
        plot_gate_distribution(
            gate_values, lam,
            save_path=os.path.join(OUTPUT_DIR, f"gates_lambda_{lam}.png")
        )

        # Track "best" model (highest accuracy, used for the report's feature plot)
        if best_gates is None or acc > results[-2]["accuracy"] if len(results) > 1 else True:
            best_gates  = gate_values
            best_lambda = lam

    # Summary table
    print("\n" + "="*55)
    print(f"{'Lambda':<12}{'Test Accuracy':>16}{'Sparsity Level':>18}")
    print("-"*55)
    for r in results:
        print(f"{r['lambda']:<12.0e}{r['accuracy']:>14.2f}%{r['sparsity']:>16.2f}%")
    print("="*55)

    # Trade-off plot
    plot_tradeoff(results,
                  save_path=os.path.join(OUTPUT_DIR, "accuracy_sparsity_tradeoff.png"))

    print("\nAll outputs saved to:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
