# 05 — Pruning
## Remove Weights Intelligently to Make Models Smaller and Faster

> Project 1: Unstructured Pruning — global magnitude pruning  
> Project 2: Structured Pruning — remove entire filters

---

## What Is Pruning?

Pruning removes weights (or entire neurons/filters) from a neural network.

**Intuition:** Not all weights contribute equally. Many are close to zero or redundant. Remove them without hurting accuracy much.

The lottery ticket hypothesis (Frankle & Carlin, 2019) shows that large networks contain small "winning" subnetworks that could have been trained to the same accuracy from scratch. Pruning finds these subnetworks.

---

## Two Types of Pruning

### Unstructured Pruning
Remove individual weights anywhere in the tensor, regardless of position.

```
Before: [[0.8, -0.1, 0.03, 0.7],       After: [[0.8,  0,    0,   0.7],
          [0.02, 0.6, -0.4, 0.01]]               [0,    0.6, -0.4,  0  ]]
```

- **Pros:** Fine-grained control, can achieve very high sparsity (90%+)
- **Cons:** Sparse tensors — need special hardware/software for real speedup (standard GPUs are bad at sparse ops)
- **Real speedup:** Only on specialized hardware (A100 sparse tensor cores, CPUs with sparse libs)

### Structured Pruning
Remove entire filters, channels, or layers.

```
Before: Conv2d(256 → 256)    After: Conv2d(256 → 192)
        All 256 output filters        64 filters removed
```

- **Pros:** Actual speedup on any hardware (reduces C_out → smaller tensors everywhere)
- **Cons:** Coarser — harder to maintain accuracy at high sparsity
- **Real speedup:** Immediate on any GPU/CPU

**Rule of thumb:** Structured pruning gives real-world speedup. Unstructured pruning needs sparse hardware support.

---

## Pruning Criteria — How to Decide What to Remove

### 1. Magnitude Pruning (Most Common)

Remove weights with the smallest absolute values — they contribute least.

```python
import numpy as np

weights = np.array([0.8, -0.1, 0.03, 0.7, 0.02, 0.6, -0.4, 0.01])
threshold = np.percentile(np.abs(weights), 50)  # remove bottom 50%
pruned = np.where(np.abs(weights) > threshold, weights, 0)
print(f"Threshold: {threshold:.3f}")
print(f"Pruned:    {pruned}")
```

### 2. Gradient-based Pruning

Remove weights with the smallest gradient × weight product (measures sensitivity to output):
```
importance = |weight × gradient|
```

### 3. L1-norm Filter Pruning (Structured)

For structured pruning, rank filters by their L1 norm and remove the weakest:
```python
def filter_importance(weight_tensor):
    # weight_tensor shape: (C_out, C_in, K, K)
    # L1 norm of each filter
    return weight_tensor.abs().sum(dim=(1, 2, 3))  # shape: (C_out,)
```

---

## Project 1: Unstructured Pruning with PyTorch

PyTorch has a built-in pruning API at `torch.nn.utils.prune`.

```python
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torchvision.models import resnet18
from torchvision.datasets import CIFAR10
import torchvision.transforms as T

# ── Setup ──────────────────────────────────────────────────────────────────
model = resnet18(pretrained=False, num_classes=10)

# ── Step 1: Train (or load pretrained weights) ─────────────────────────────
# (assume model is already trained)

# ── Step 2: Baseline scorecard ─────────────────────────────────────────────
def count_zeros(model):
    total = 0
    zeros = 0
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            total += module.weight.numel()
            zeros += (module.weight == 0).sum().item()
    sparsity = 100 * zeros / total
    print(f"Sparsity: {sparsity:.1f}%  ({zeros}/{total} zeros)")
    return sparsity

print("Before pruning:")
count_zeros(model)  # 0% sparsity

# ── Step 3: Apply Global Magnitude Pruning ─────────────────────────────────
# Global = considers all weights across all layers together
# This is better than per-layer pruning because it respects relative importance

# Collect all conv and linear modules
parameters_to_prune = [
    (module, 'weight')
    for name, module in model.named_modules()
    if isinstance(module, (nn.Conv2d, nn.Linear))
]

# Apply 30% global unstructured pruning
prune.global_unstructured(
    parameters_to_prune,
    pruning_method=prune.L1Unstructured,
    amount=0.30,  # prune 30% of all weights globally
)

print("\nAfter 30% pruning:")
count_zeros(model)  # ~30% sparsity

# ── Step 4: Make pruning permanent (remove masks) ──────────────────────────
# PyTorch uses masks by default (weight_orig * mask = weight)
# To actually remove the parameter and reduce model size, call remove()

for module, param_name in parameters_to_prune:
    prune.remove(module, param_name)

# ── Step 5: Fine-tune to recover accuracy ─────────────────────────────────
# After pruning, accuracy usually drops. Retrain for a few epochs.
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

def fine_tune(model, loader, epochs=3):
    model.train()
    for epoch in range(epochs):
        for imgs, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} done")
```

### Iterative Pruning (Better Results)

Instead of pruning 30% at once, prune in rounds:
```python
def iterative_pruning(model, parameters_to_prune, target_sparsity=0.7, rounds=7):
    """
    Prune in rounds. Much better accuracy retention than one-shot.
    After each round: prune → fine-tune → prune more → fine-tune...
    """
    # Amount per round to reach target_sparsity
    # target = 1 - (1 - amount)^rounds
    # amount = 1 - (1 - target)^(1/rounds)
    import math
    amount_per_round = 1 - (1 - target_sparsity) ** (1.0 / rounds)

    for r in range(rounds):
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount_per_round,
        )
        # Fine-tune for a few steps
        fine_tune(model, train_loader, epochs=2)
        current = count_zeros(model)
        print(f"Round {r+1}: sparsity = {current:.1f}%")
```

---

## Project 2: Structured Pruning (Filter Pruning)

Structured pruning requires manual implementation — PyTorch's prune API only handles unstructured well.

```python
import torch
import torch.nn as nn
import numpy as np

def get_filter_importances(conv_layer):
    """L1 norm of each output filter."""
    with torch.no_grad():
        # weight shape: (C_out, C_in, K, K)
        importances = conv_layer.weight.abs().sum(dim=(1, 2, 3))
    return importances

def prune_conv_layer(conv, bn, prune_ratio=0.3):
    """
    Prune a Conv2d + BatchNorm2d pair.
    Returns new (conv, bn) with fewer output channels.
    """
    n_filters = conv.out_channels
    n_to_prune = int(n_filters * prune_ratio)
    n_to_keep = n_filters - n_to_prune

    # Rank filters by importance
    importances = get_filter_importances(conv)
    _, keep_indices = torch.topk(importances, n_to_keep)
    keep_indices = keep_indices.sort().values

    # Build new conv with fewer output channels
    new_conv = nn.Conv2d(
        conv.in_channels,
        n_to_keep,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None
    )

    # Copy kept filters' weights
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[keep_indices])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias[keep_indices])

    # Prune corresponding BN parameters
    new_bn = nn.BatchNorm2d(n_to_keep)
    with torch.no_grad():
        new_bn.weight.copy_(bn.weight[keep_indices])
        new_bn.bias.copy_(bn.bias[keep_indices])
        new_bn.running_mean.copy_(bn.running_mean[keep_indices])
        new_bn.running_var.copy_(bn.running_var[keep_indices])

    return new_conv, new_bn, keep_indices

# ── A Simple 3-layer CNN Example ───────────────────────────────────────────

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Linear(128, 10)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)

model = SimpleCNN()

# Prune conv1: remove 30% of its 64 filters → keep 45
new_conv1, new_bn1, keep_idx = prune_conv_layer(model.conv1, model.bn1, prune_ratio=0.3)

# The next layer (conv2) must also be updated to accept fewer input channels
new_conv2 = nn.Conv2d(
    len(keep_idx),           # new in_channels
    model.conv2.out_channels,
    kernel_size=model.conv2.kernel_size,
    padding=model.conv2.padding
)
with torch.no_grad():
    # Keep the input weights corresponding to kept output channels of conv1
    new_conv2.weight.copy_(model.conv2.weight[:, keep_idx, :, :])

# Update model
model.conv1 = new_conv1
model.bn1   = new_bn1
model.conv2 = new_conv2

print(f"Original: conv1 has 64 filters")
print(f"Pruned:   conv1 has {model.conv1.out_channels} filters")
```

---

## Sparsity vs Accuracy Tradeoff

Typical results for well-implemented iterative pruning:

| Sparsity | Accuracy Drop | Notes |
|---------|---------------|-------|
| 20% | ~0% | Free lunch |
| 40% | ~0-1% | Usually acceptable |
| 60% | ~1-3% | Fine-tune needed |
| 80% | ~3-8% | Heavy fine-tuning needed |
| 90%+ | 5-15%+ | Task-dependent |

---

## Lottery Ticket Hypothesis

A key insight that explains why pruning works:

> Large networks contain "winning tickets" — small subnetworks that can be trained to the same accuracy as the full network, from scratch, given the same initialization.

**Implication:** Over-parameterized models are essentially ensembles of many subnetworks. We train a large model not because we need all the parameters, but because it makes the optimization landscape easier to traverse. Pruning extracts the essential subnetwork.

---

## When to Use Structured vs Unstructured

| Situation | Recommendation |
|-----------|---------------|
| Need immediate speedup on any GPU | Structured pruning |
| Have NVIDIA A100 (sparse tensor cores) | Unstructured, 2:4 sparsity |
| Targeting mobile/edge CPU | Structured |
| High sparsity target (>70%) | Unstructured (dense hardware can't use this anyway) |
| Deployment with TensorRT | Structured (cleaner computation graph) |

### NVIDIA 2:4 Structured Sparsity (Special Case)

NVIDIA Ampere GPUs support 2:4 sparsity: exactly 2 zeros in every 4 consecutive weights. This gives **2× speedup** on Ampere with minimal accuracy loss.

```python
# Enable fine-grained structured 2:4 sparsity
from torch.ao.pruning import WeightNormSparsifier
sparsifier = WeightNormSparsifier(sparsity_level=0.5, sparse_block_shape=(1, 4), zeros_per_block=2)
sparsifier.prepare(model, config=[{"tensor_fqn": "layer1.weight"}])
```

---

## Key Takeaways

1. **Unstructured pruning** creates sparse tensors — need special hardware for real speedup
2. **Structured pruning** removes entire filters — immediate speedup on any hardware
3. **Magnitude pruning** is simple and works well as a baseline
4. **Iterative pruning + fine-tuning** is far better than one-shot pruning
5. **30-40% sparsity** is often nearly free — do this first before more complex techniques
6. After pruning, **always run the scorecard** (file 01) to measure real gains

---

## Practice Exercises

### Project 1 (Unstructured)
1. Train a ResNet-18 on CIFAR-10
2. Apply global magnitude pruning at 20%, 40%, 60%, 80%
3. For each: measure accuracy drop and FPS change
4. Apply iterative pruning to reach 70% sparsity with minimal accuracy loss

### Project 2 (Structured)
1. Build a simple CNN (3 conv layers)
2. Train on CIFAR-10
3. Apply L1-norm filter pruning to each conv layer (keep top-70%)
4. Measure FPS speedup using `model_scorecard`
5. Fine-tune and recover accuracy
