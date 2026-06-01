# 03 — Efficient Convolutions
## How a Minor Change Makes Networks Up to 96% Faster

> The trick that makes MobileNets so fast — almost nobody outside research uses it on purpose.

---

## The Problem With Standard Convolutions

A standard Conv2d is powerful but computationally heavy. It applies every filter to every input channel simultaneously. This generality comes at a steep computational cost.

For a single Conv2d layer:
```
FLOPs = 2 × K × K × C_in × C_out × H × W
```

**Example:** K=3, C_in=C_out=256, H=W=28
```
FLOPs = 2 × 3 × 3 × 256 × 256 × 28 × 28 = 1.85 GFLOPs
```

This is just ONE layer. A typical backbone has 50+ such layers.

---

## Solution: Depthwise Separable Convolutions

The key insight: **separate the spatial filtering from the channel mixing**.

Split one expensive convolution into two cheap ones:
1. **Depthwise Convolution** — apply K×K filters but each filter only looks at ONE channel
2. **Pointwise Convolution** — apply 1×1 filters to mix channels

### Standard Conv (baseline)

```
Input: (H, W, C_in) → Conv(K×K, C_out) → Output: (H, W, C_out)
FLOPs = 2 × K² × C_in × C_out × H × W
```

### Depthwise Conv

```
Input: (H, W, C_in) → DepthwiseConv(K×K, groups=C_in) → (H, W, C_in)
FLOPs = 2 × K² × C_in × H × W          ← no C_out here!
```

Each channel gets its own K×K filter. No cross-channel mixing yet.

### Pointwise Conv (1×1)

```
Input: (H, W, C_in) → Conv(1×1, C_out) → Output: (H, W, C_out)
FLOPs = 2 × C_in × C_out × H × W        ← no K² here!
```

### Combined DSC FLOPs

```
FLOPs_DSC = 2 × K² × C_in × H × W  +  2 × C_in × C_out × H × W
```

### Reduction Ratio

```
FLOPs_DSC / FLOPs_Standard = (K² × C_in + C_in × C_out) / (K² × C_in × C_out)
                            = 1/C_out + 1/K²
```

For K=3, C_out=256:
```
ratio = 1/256 + 1/9 ≈ 0.115 → DSC uses only 11.5% of standard Conv FLOPs
```

**That is ~8.8× cheaper, or ~89% fewer FLOPs.**

For K=3, C_out=512:
```
ratio = 1/512 + 1/9 ≈ 0.115 → still ~89% reduction
```

This is where "96% faster" can come from when combined with other optimizations.

---

## PyTorch Implementation

```python
import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,   # <-- KEY: groups=in_channels makes it depthwise
            bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x

# Compare FLOPs
from thop import profile

std_conv = nn.Conv2d(256, 256, 3, padding=1)
dsc_conv = DepthwiseSeparableConv(256, 256)

x = torch.randn(1, 256, 28, 28)
std_macs, _ = profile(std_conv, inputs=(x,), verbose=False)
dsc_macs, _ = profile(dsc_conv, inputs=(x,), verbose=False)

print(f"Standard Conv:  {std_macs/1e6:.1f} MMACs")
print(f"DSC:            {dsc_macs/1e6:.1f} MMACs")
print(f"Reduction:      {dsc_macs/std_macs:.3f} ({(1-dsc_macs/std_macs)*100:.1f}% fewer)")
```

---

## Grouped Convolutions

A generalization: instead of groups=C_in (depthwise), use groups=G where 1 < G < C_in.

```python
# Grouped conv: 4 groups (each group sees C_in/4 channels)
grouped_conv = nn.Conv2d(256, 256, 3, padding=1, groups=4)

# FLOPs = standard / G
# groups=4 → 4× fewer FLOPs than standard conv
```

Used in: ResNeXt, ShuffleNet, many efficient architectures.

---

## MobileNet Family — The Practical Application

### MobileNetV1 (Howard et al., 2017)

Pure depthwise separable convolutions stacked as a backbone.

```
Architecture: Conv | DWConv+PW | DWConv+PW | ... | AvgPool | FC
Width multiplier α: scale all channels by α (0.25, 0.5, 0.75, 1.0)
Resolution multiplier ρ: scale input resolution
```

```python
import torchvision.models as models

# Available in torchvision
from torchvision.models import MobileNetV2
mn1 = models.mobilenet_v2()  # V2 is standard now
```

### MobileNetV2 (Sandler et al., 2018) — Inverted Residuals

Key innovation: **inverted residual with linear bottleneck**

Standard residual: wide → narrow → wide (squeeze then expand)  
Inverted residual: narrow → wide → narrow (expand then project back)

```python
class InvertedResidual(nn.Module):
    """
    MobileNetV2 building block.
    expand_ratio: channel expansion factor (t in the paper, typically 6)
    """
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_residual = (stride == 1 and in_channels == out_channels)

        layers = []
        if expand_ratio != 1:
            # Pointwise expand
            layers += [
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=stride,
                      padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise project (NO activation - this is the "linear bottleneck")
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)
```

### MobileNetV3 (Howard et al., 2019)

Additions on top of V2:
- **Hard-Swish activation** (approximation of Swish, faster on mobile)
- **Squeeze-and-Excitation (SE) blocks** for channel attention
- Architecture found via **Neural Architecture Search (NAS)**

```python
from torchvision.models import mobilenet_v3_small, mobilenet_v3_large

model_s = mobilenet_v3_small(pretrained=False)  # 2.5M params
model_l = mobilenet_v3_large(pretrained=False)  # 5.4M params
```

---

## EfficientNet — Compound Scaling

EfficientNet (Tan & Le, 2019) asks: what's the best way to scale a network?

Three dimensions to scale:
- **Width** (channels)
- **Depth** (number of layers)
- **Resolution** (input image size)

They found these should be scaled together via a **compound coefficient φ**:
```
width    ∝ α^φ
depth    ∝ β^φ
resolution ∝ γ^φ

subject to: α × β² × γ² ≈ 2
```

EfficientNet-B0 to B7 are just different φ values:

| Model | Params | GMACs | Top-1 Acc |
|-------|--------|-------|-----------|
| EfficientNet-B0 | 5.3M | 0.39 | 77.1% |
| EfficientNet-B3 | 12M | 1.8 | 81.6% |
| EfficientNet-B7 | 66M | 37 | 84.3% |
| ResNet-50 (baseline) | 25.6M | 4.1 | 76.0% |

```python
from torchvision.models import efficientnet_b0, efficientnet_b3
model = efficientnet_b0(pretrained=False)
```

---

## ShuffleNet — Channel Shuffle

For very constrained devices, grouped convolutions lose cross-group information.  
ShuffleNet adds a **channel shuffle** operation to fix this:

```python
def channel_shuffle(x, groups):
    B, C, H, W = x.shape
    channels_per_group = C // groups
    x = x.view(B, groups, channels_per_group, H, W)
    x = x.transpose(1, 2).contiguous()
    x = x.view(B, C, H, W)
    return x
```

---

## Replacing Conv2d in Your Own Models

A practical recipe: drop-in replacement to make any model faster.

```python
def replace_conv_with_dsc(model):
    """
    Replace all 3x3 Conv2d with depthwise separable equivalents.
    Good starting point for optimization — often 3-5x speedup.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
            in_c = module.in_channels
            out_c = module.out_channels
            stride = module.stride[0]
            padding = module.padding[0]
            
            dsc = DepthwiseSeparableConv(in_c, out_c, 3, stride, padding)
            setattr(model, name, dsc)
        else:
            replace_conv_with_dsc(module)  # recurse into nested modules
    return model
```

> **Warning:** This is a rough replacement. You'll need to fine-tune after replacing, since the weights change. Use it as a starting point and retrain.

---

## Comparison Summary

| Architecture | FLOPs vs Std Conv | Accuracy Tradeoff | Best For |
|---|---|---|---|
| Standard Conv2d | 1× (baseline) | Best | Cloud, large GPU |
| Depthwise Separable | 8-9× less | ~1-2% lower | Mobile, edge |
| Grouped Conv (G=4) | 4× less | Slight drop | Mid-range |
| MobileNetV2 | ~8× less vs ResNet | ~5% lower | Edge real-time |
| EfficientNet-B0 | ~10× less vs ResNet | Similar | Balanced |

---

## Key Takeaways

1. **Standard Conv** mixes channels and spatial features simultaneously — expensive
2. **Depthwise Separable Conv** splits these operations — ~8-9× fewer FLOPs
3. The reduction ratio is `1/C_out + 1/K²` — larger C_out → bigger savings
4. MobileNets are just DSC applied systematically at scale
5. EfficientNet achieves better accuracy than ResNet with 10× fewer FLOPs
6. Use the `model_scorecard` (file 01) to verify gains after any change

---

## Practice Exercise

1. Implement `DepthwiseSeparableConv` from scratch
2. Compare FLOPs vs standard Conv2d for (C_in=512, C_out=512, K=3, H=W=14)
3. Build a mini CNN using DSC blocks only
4. Load a pretrained ResNet-18 and use `replace_conv_with_dsc`, measure speedup
5. Why does MobileNetV2 use a linear (no activation) bottleneck projection?
