# 07 — Knowledge Distillation
## 1000% Speedup: Heavy Teachers Training Light Students

> "In Knowledge Distillation, you have BIG, HEAVY models teaching  
> SMALL and LIGHT networks to produce the same results."

---

## The Problem Distillation Solves

The models that win benchmarks (ViT-L, Swin-L, heavy ResNets) are too large for edge deployment:
- A 300M parameter transformer doesn't fit on a Jetson Nano
- Even with quantization, you may not hit your latency budget
- But you need the accuracy that those big models provide

**Distillation's answer:** Don't deploy the big model. Deploy a small model that *learned from* the big model.

---

## The Core Idea

```
TEACHER: Large, accurate, slow model (e.g., ResNet-101, ViT-Large)
STUDENT: Small, fast model (e.g., MobileNetV2, DepthwiseCNN)

Goal: Transfer knowledge from Teacher → Student
      so Student approximates Teacher's output on new inputs
```

**Why not just train the student directly?**

The teacher's "soft" probability distributions contain far more information than hard one-hot labels. A teacher that says `{cat: 0.7, dog: 0.2, fox: 0.1}` teaches the student about similarities between classes. A hard label `{cat: 1.0}` does not.

This "extra" information in soft probabilities is what Hinton et al. called **Dark Knowledge**.

---

## KL Divergence — The Heart of Distillation

### What It Is

**KL Divergence** (Kullback-Leibler Divergence) measures how different two probability distributions are:

```
KL(P || Q) = Σ P(x) × log(P(x) / Q(x))
```

Where:
- **P** = teacher's output distribution (target)
- **Q** = student's output distribution (what we're optimizing)

KL Divergence is:
- Always ≥ 0
- = 0 when P = Q exactly
- Asymmetric: KL(P||Q) ≠ KL(Q||P)

In distillation, we minimize KL(teacher_probs || student_probs), which is equivalent to minimizing cross-entropy between them.

```python
import torch
import torch.nn.functional as F

def kl_divergence_loss(student_logits, teacher_logits, temperature=4.0):
    """
    KL divergence between teacher and student distributions.
    Temperature T > 1 softens the distributions (more informative).
    """
    # Soften with temperature
    student_soft = F.log_softmax(student_logits / temperature, dim=1)
    teacher_soft = F.softmax(teacher_logits / temperature, dim=1)

    # KL divergence: sum(teacher * log(teacher/student))
    # PyTorch's kl_div expects log-probabilities for input
    kl_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean')

    # Scale by T² to compensate for gradient scaling by temperature
    return kl_loss * (temperature ** 2)
```

### Why Temperature Matters

Without temperature (T=1), the teacher's softmax is very "peaky" — one class has nearly probability 1, others near 0. This is almost as uninformative as a hard label.

With temperature T > 1, probabilities are spread out — "softened":

```python
import torch
import matplotlib.pyplot as plt

logits = torch.tensor([8.0, 2.0, -1.0, 3.0, 0.5])

for T in [1, 2, 4, 8, 20]:
    soft = torch.softmax(logits / T, dim=0)
    print(f"T={T:2d}: {soft.tolist()}")

# T=1:  [0.977, 0.003, 0.000, 0.018, 0.001]  <- very peaky
# T=4:  [0.534, 0.146, 0.069, 0.197, 0.093]  <- spread out
# T=20: [0.234, 0.187, 0.164, 0.194, 0.171]  <- almost uniform
```

The "sweet spot" is T=3–8 in practice. At T=20, too much noise. At T=1, no dark knowledge.

---

## Dark Knowledge

Hinton coined "dark knowledge" to describe the information encoded in the soft probabilities beyond just the argmax.

**Example:** A teacher classifies an image of a cat:
```
cat: 0.82
leopard: 0.09    ← cat LOOKS like a leopard
dog: 0.05        ← cat LOOKS somewhat like a dog  
car: 0.001       ← cat looks NOTHING like a car
```

The student learning from these soft probabilities learns:
- Cats are visually similar to leopards (structural similarity in feature space)
- Cats are somewhat similar to dogs
- Cats are nothing like cars

This geometric/relational information in the representation space is the "dark knowledge" — it's not in the ground-truth label, but it's in the teacher's learned representation.

**Without distillation,** the student sees only `cat: 1.0` and misses all these relationships.

---

## The Full Distillation Loss

```python
def distillation_loss(student_logits, teacher_logits, labels,
                      temperature=4.0, alpha=0.7):
    """
    Combined distillation loss.

    alpha: weight for distillation vs ground truth
           alpha=1.0 → pure distillation (ignore ground truth)
           alpha=0.0 → pure cross-entropy (ignore teacher)
           alpha=0.7 → 70% distillation, 30% ground truth (typical)
    """
    # 1. Soft distillation loss (teacher → student)
    soft_loss = kl_divergence_loss(student_logits, teacher_logits, temperature)

    # 2. Hard cross-entropy loss (ground truth labels)
    hard_loss = F.cross_entropy(student_logits, labels)

    # 3. Combined
    total_loss = alpha * soft_loss + (1 - alpha) * hard_loss
    return total_loss, soft_loss.item(), hard_loss.item()
```

---

## Types of Distillation

### 1. Response-Based (Output Distillation) — Easiest

Student mimics the teacher's final output (logits or probabilities).

```
Teacher output → softmax(logits/T) → soft labels
Student learns to match these soft labels
```

### 2. Feature-Based (Intermediate) — More Powerful

Student mimics the teacher's intermediate feature maps.

```python
class FeatureDistillationLoss(nn.Module):
    def __init__(self, teacher_channels, student_channels):
        super().__init__()
        # Adapter: align channels since teacher/student may differ
        self.adapter = nn.Conv2d(student_channels, teacher_channels, 1)

    def forward(self, student_feat, teacher_feat):
        # Align student features to teacher's channel dimension
        aligned = self.adapter(student_feat)
        # L2 loss on feature maps
        return F.mse_loss(aligned, teacher_feat.detach())
```

### 3. Relation-Based — Advanced

Student mimics the *relationships* between examples, not the features themselves:

```python
def relation_kd_loss(student_feats, teacher_feats):
    """
    Students learn pairwise relationships between examples.
    More robust to architecture differences.
    """
    # Normalize features
    s_norm = F.normalize(student_feats, dim=1)  # (B, D)
    t_norm = F.normalize(teacher_feats, dim=1)  # (B, D)

    # Pairwise similarity matrices
    s_sim = s_norm @ s_norm.T  # (B, B)
    t_sim = t_norm @ t_norm.T  # (B, B)

    # Student learns to match teacher's similarity structure
    return F.mse_loss(s_sim, t_sim)
```

---

## Project: Distill a Segmentation Teacher into a Light Student

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

# ── 1. Define Teacher and Student ─────────────────────────────────────────
teacher = smp.DeepLabV3Plus(
    encoder_name="resnet101",       # Heavy teacher
    encoder_weights="imagenet",
    in_channels=3,
    classes=21
)

student = smp.DeepLabV3Plus(
    encoder_name="mobilenet_v2",    # Lightweight student
    encoder_weights="imagenet",
    in_channels=3,
    classes=21
)

# ── 2. Freeze teacher ─────────────────────────────────────────────────────
teacher.eval()
for p in teacher.parameters():
    p.requires_grad = False

# ── 3. Distillation Loss ──────────────────────────────────────────────────
def segmentation_distillation_loss(student_logits, teacher_logits, true_masks,
                                   temperature=4.0, alpha=0.7):
    """
    Distillation for segmentation: KL divergence per-pixel.
    student_logits, teacher_logits: (B, C, H, W)
    true_masks: (B, H, W) with class indices
    """
    B, C, H, W = student_logits.shape

    # Reshape to (B*H*W, C) for loss computation
    s = student_logits.permute(0, 2, 3, 1).reshape(-1, C)
    t = teacher_logits.permute(0, 2, 3, 1).reshape(-1, C)
    labels = true_masks.reshape(-1)

    # Soft KL loss
    s_soft = F.log_softmax(s / temperature, dim=1)
    t_soft = F.softmax(t / temperature, dim=1)
    soft_loss = F.kl_div(s_soft, t_soft, reduction='batchmean') * (temperature**2)

    # Hard cross-entropy with ground truth
    hard_loss = F.cross_entropy(s, labels, ignore_index=255)

    return alpha * soft_loss + (1 - alpha) * hard_loss

# ── 4. Training Loop ──────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
teacher = teacher.to(device)
student = student.to(device)

optimizer = optim.AdamW(student.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

def train_distillation(teacher, student, loader, epochs=50):
    teacher.eval()

    for epoch in range(epochs):
        student.train()
        total_loss = 0

        for batch_idx, (imgs, masks) in enumerate(loader):
            imgs = imgs.to(device)
            masks = masks.to(device)

            # Teacher inference (no grad)
            with torch.no_grad():
                teacher_logits = teacher(imgs)

            # Student forward
            student_logits = student(imgs)

            # Distillation loss
            loss = segmentation_distillation_loss(
                student_logits, teacher_logits, masks,
                temperature=4.0, alpha=0.7
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

# ── 5. Compare Results ────────────────────────────────────────────────────
# After distillation:
# teacher: ResNet-101 based, ~60M params, ~50ms latency
# student: MobileNetV2 based, ~5M params, ~3-5ms latency
# student accuracy: ~85-90% of teacher mIoU
```

---

## When to Use What (Distillation Variants)

| Scenario | Best Approach |
|----------|---------------|
| Classification, any model | Response-based (logit distillation) |
| Segmentation, detection | Response-based + feature-based |
| Architecture mismatch | Adapter layers for feature matching |
| No ground-truth labels | Pure distillation (alpha=1.0) — teacher as oracle |
| Tiny student (10× smaller) | Feature + relation distillation |

---

## Practical Tips

**Temperature selection:**
- T=1: no distillation benefit (same as cross-entropy)
- T=3–6: typical range for most tasks
- T=10–20: use when teacher is very confident, for very different architectures

**Alpha selection:**
- α=1.0: pure distillation (no true labels) — works for unlabeled data
- α=0.5: balanced
- α=0.7–0.9: mostly distillation, slight hard-label guidance (typical)

**Student capacity:**
- Student needs to be "big enough" to absorb teacher's knowledge
- If student is too small (e.g., 0.5M params → teacher 100M params), distillation gap is too large
- Rule of thumb: student should be at least 1/20 the teacher's params for reasonable transfer

---

## Key Takeaways

1. Distillation transfers **dark knowledge** — the relational structure in soft probabilities — not just labels
2. **KL divergence** minimizes the gap between teacher and student output distributions
3. **Temperature** softens probability distributions to reveal more information
4. **Response-based** (output distillation) is the simplest and often sufficient
5. **Feature-based** distillation gives better results but needs adapter layers
6. The combined loss `α × soft_loss + (1-α) × hard_loss` is standard
7. Expected speedup: 10-1000× depending on teacher-student size gap

---

## Practice Exercises

1. Implement `kl_divergence_loss` from scratch. Verify it equals 0 when `student_logits == teacher_logits`.
2. Plot how temperature T affects the entropy of a softmax distribution.
3. Build a teacher (ResNet-34) and student (ResNet-10 or custom CNN) for CIFAR-10.
4. Train the student three ways:
   - a) Direct training (no distillation)
   - b) Response-based distillation from teacher
   - c) Vary α (0.3, 0.5, 0.7, 0.9) and compare accuracy
5. Implement feature-based distillation: add an MSE loss on the last conv feature map.
