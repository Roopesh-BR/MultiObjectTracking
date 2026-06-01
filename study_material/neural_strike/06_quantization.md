# 06 — Quantization
## Float → Integer Magic: 2-4× Faster, 2× Smaller

> Projects: PTQ for Classification | PTQ for Segmentation | QAT  
> Advanced: FP4/INT4 — what NVIDIA Blackwell's architecture enables

---

## What Is Quantization?

Quantization converts model weights (and optionally activations) from high-precision floating point (FP32) to lower-precision integers (INT8, INT4).

**Why it works:**
- INT8 multiplication uses fewer transistors than FP32
- INT8 tensors are 4× smaller → less memory bandwidth → less time waiting for data
- Modern hardware has dedicated INT8 units (Tensor Cores, NPUs) that are much faster

**Typical gains (FP32 → INT8):**
- **Speed:** 2-4× faster
- **Memory:** 2-4× smaller
- **Accuracy drop:** < 1% with proper calibration

---

## Number Representations

### FP32 (Single Precision Float)
```
Sign (1 bit) | Exponent (8 bits) | Mantissa (23 bits)
Range: ~±3.4 × 10^38,  Precision: ~7 decimal digits
Size:  4 bytes per value
```

### FP16 (Half Precision Float)
```
Sign (1 bit) | Exponent (5 bits) | Mantissa (10 bits)
Range: ~±65504,         Precision: ~3 decimal digits
Size:  2 bytes per value
Speedup over FP32: ~2× on GPU Tensor Cores
```

### BF16 (Brain Float 16)
```
Sign (1 bit) | Exponent (8 bits) | Mantissa (7 bits)
Same range as FP32, less precision
Better for training than FP16 (less overflow)
Used in: TPUs, NVIDIA Ampere+
```

### INT8
```
Integer range: -128 to 127 (signed)
Size: 1 byte per value
Speedup over FP32: ~2-4× on GPU, ~4-8× on NPU
```

### INT4
```
Integer range: -8 to 7 (signed)
Size: 0.5 bytes per value
Speedup over FP32: ~4-8× — what NVIDIA Blackwell's FP4/INT4 enables
```

---

## Quantization Math

### Uniform Affine Quantization

Map a float range [min, max] to integer range [-128, 127]:

```
scale = (max_val - min_val) / (2^bits - 1)
zero_point = round(-min_val / scale) - 128

# Quantize
x_int = round(x / scale) + zero_point
x_int = clip(x_int, -128, 127)

# Dequantize (back to float, approx)
x_float_approx = (x_int - zero_point) * scale
```

**Scale and zero_point** are stored per tensor (or per-channel) and allow recovery.

```python
import torch

def quantize_tensor(x, num_bits=8):
    x_min, x_max = x.min(), x.max()
    scale = (x_max - x_min) / (2**num_bits - 1)
    zero_point = (-x_min / scale).round().int()
    x_q = torch.clamp(torch.round(x / scale) + zero_point, 0, 2**num_bits - 1).int()
    return x_q, scale, zero_point

def dequantize_tensor(x_q, scale, zero_point):
    return (x_q.float() - zero_point) * scale

# Example
weights = torch.randn(64, 64, 3, 3)
w_q, scale, zp = quantize_tensor(weights)
w_approx = dequantize_tensor(w_q, scale, zp)
error = (weights - w_approx).abs().mean()
print(f"Mean quantization error: {error:.6f}")
```

### Per-Tensor vs Per-Channel Quantization

- **Per-tensor:** One scale/zero_point for the entire tensor → simpler, slightly less accurate
- **Per-channel:** One scale/zero_point per output channel → more accurate, slight overhead

```python
# PyTorch uses per-channel for weights by default
torch.quantization.default_per_channel_qconfig
```

---

## Two Roads: PTQ vs QAT

### Post-Training Quantization (PTQ)

Quantize a pretrained model **without retraining**.

**Pros:** Fast, no training needed, works on any pretrained model  
**Cons:** Some accuracy drop, especially for small models or unusual distributions

**When to use:** You have a trained model and want to deploy quickly.

### Quantization-Aware Training (QAT)

Simulate quantization effects **during training**.

**Pros:** Best accuracy (model learns to be robust to quantization)  
**Cons:** Requires access to training loop, ~20% longer training

**When to use:** You need maximum accuracy at INT8, or the model is sensitive to quantization (e.g., small models, segmentation).

---

## Project 1: Post-Training Quantization (PTQ) — Classification

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.datasets import CIFAR10
import torchvision.transforms as T
from torch.utils.data import DataLoader

# ── 1. Load pretrained model ───────────────────────────────────────────────
model = resnet18(pretrained=False, num_classes=10)
# assume model is trained: model.load_state_dict(torch.load('resnet18_cifar10.pth'))
model.eval()

# ── 2. Fuse operations (critical step for speed) ──────────────────────────
# Fusing conv+bn+relu into a single op is faster and necessary for proper quantization
model_fused = torch.quantization.fuse_modules(model, [
    ['layer1.0.conv1', 'layer1.0.bn1', 'layer1.0.relu'],
    ['layer1.0.conv2', 'layer1.0.bn2'],
    # ... add all conv+bn pairs
], inplace=False)
# For ResNet, you'd need to fuse all blocks. See torch.quantization.fuse_modules docs.

# ── 3. Set quantization config ────────────────────────────────────────────
# 'fbgemm' for x86 servers/desktops
# 'qnnpack' for ARM mobile (Android, Raspberry Pi)
model_fused.qconfig = torch.quantization.get_default_qconfig('fbgemm')

# ── 4. Prepare model (insert fake-quantization observers) ─────────────────
model_prepared = torch.quantization.prepare(model_fused)

# ── 5. Calibrate with representative data ─────────────────────────────────
# Run ~100-1000 samples to collect activation statistics
transform = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
calib_dataset = CIFAR10(root='./data', train=False, transform=transform, download=True)
calib_loader = DataLoader(calib_dataset, batch_size=32, shuffle=False)

model_prepared.eval()
with torch.no_grad():
    for i, (images, _) in enumerate(calib_loader):
        model_prepared(images)
        if i >= 10:  # 320 samples is enough for calibration
            break

print("Calibration done!")

# ── 6. Convert to quantized model ─────────────────────────────────────────
model_int8 = torch.quantization.convert(model_prepared)
model_int8.eval()

# ── 7. Compare size and speed ─────────────────────────────────────────────
import os

torch.save(model.state_dict(), '/tmp/model_fp32.pth')
torch.save(model_int8.state_dict(), '/tmp/model_int8.pth')

fp32_size = os.path.getsize('/tmp/model_fp32.pth') / 1e6
int8_size = os.path.getsize('/tmp/model_int8.pth') / 1e6
print(f"FP32 size: {fp32_size:.1f} MB")
print(f"INT8 size: {int8_size:.1f} MB")
print(f"Compression: {fp32_size/int8_size:.1f}×")

# ── 8. Measure latency ────────────────────────────────────────────────────
import time

def measure_cpu_latency(model, input_tensor, runs=100):
    model.eval()
    with torch.no_grad():
        for _ in range(10):  # warmup
            model(input_tensor)
    
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            model(input_tensor)
    end = time.perf_counter()
    
    avg_ms = (end - start) / runs * 1000
    print(f"Avg latency: {avg_ms:.2f} ms | FPS: {1000/avg_ms:.1f}")
    return avg_ms

dummy = torch.randn(1, 3, 32, 32)
print("FP32:"); fp32_ms = measure_cpu_latency(model, dummy)
print("INT8:"); int8_ms = measure_cpu_latency(model_int8, dummy)
print(f"Speedup: {fp32_ms/int8_ms:.2f}×")
```

---

## Project 2: Advanced PTQ — Segmentation Model

Segmentation models are more challenging to quantize because:
- They have feature pyramid networks (FPN) with skip connections
- Multiple decoder stages
- More sensitive to quantization noise in spatial predictions

```python
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# ── 1. Load segmentation model ────────────────────────────────────────────
model = smp.DeepLabV3Plus(
    encoder_name="mobilenet_v2",
    encoder_weights=None,
    in_channels=3,
    classes=21
)
model.eval()

# ── 2. Dynamic Quantization (quickest to apply, no calibration needed) ────
# Quantizes linear layers and LSTMs only — not convolutions
# Good starting point before full PTQ
model_dynamic = torch.quantization.quantize_dynamic(
    model,
    qconfig_spec={nn.Linear},  # or {nn.Conv2d, nn.Linear}
    dtype=torch.qint8
)

# ── 3. Check which layers got quantized ───────────────────────────────────
for name, module in model_dynamic.named_modules():
    if 'quantized' in type(module).__name__.lower():
        print(f"Quantized: {name} -> {type(module).__name__}")

# ── 4. Full Static PTQ for Segmentation ───────────────────────────────────
# Important: not all operations are quantizable
# Check which operations need to be handled manually

class SegmentationModelQuantized(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # PyTorch requires QuantStub/DeQuantStub to mark quantization boundaries
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

wrapper = SegmentationModelQuantized(model)
wrapper.qconfig = torch.quantization.get_default_qconfig('fbgemm')
wrapper_prepared = torch.quantization.prepare(wrapper)

# Calibrate
with torch.no_grad():
    dummy_imgs = torch.randn(4, 3, 512, 512)
    wrapper_prepared(dummy_imgs)

model_int8 = torch.quantization.convert(wrapper_prepared)

# ── 5. Evaluate accuracy preservation ─────────────────────────────────────
def compute_miou(model, dataloader, num_classes=21):
    """Simplified mIoU computation."""
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)

    model.eval()
    with torch.no_grad():
        for imgs, masks in dataloader:
            preds = model(imgs).argmax(1)
            for cls in range(num_classes):
                pred_mask = (preds == cls)
                true_mask = (masks == cls)
                intersection[cls] += (pred_mask & true_mask).sum()
                union[cls] += (pred_mask | true_mask).sum()

    iou = intersection / (union + 1e-6)
    return iou.mean().item()
```

---

## Project 3: Quantization-Aware Training (QAT)

QAT inserts "fake quantization" ops during training — the model learns to handle quantization noise.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18

# ── 1. Define QAT-ready model ─────────────────────────────────────────────
model = resnet18(num_classes=10)

# Fuse layers first
# (simplified: in practice you need to fuse all conv+bn+relu triplets)

# ── 2. Set QAT config ─────────────────────────────────────────────────────
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')

# Prepare for QAT (inserts FakeQuantize nodes)
torch.quantization.prepare_qat(model, inplace=True)

# ── 3. Train with QAT ─────────────────────────────────────────────────────
# Train normally — the fake quantization ops make gradients flow through
# quantization noise, so the model adapts

optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
criterion = nn.CrossEntropyLoss()

model.train()

# QAT training trick: freeze BN stats after some epochs
for epoch in range(10):
    for imgs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # After epoch 3: freeze BN running stats (helps stability)
    if epoch == 3:
        model.apply(torch.quantization.disable_observer)

    # After epoch 5: freeze quantization range (observer disabled)
    if epoch == 5:
        model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)

    print(f"Epoch {epoch+1} done")

# ── 4. Convert to INT8 ────────────────────────────────────────────────────
model.eval()
model_int8 = torch.quantization.convert(model)
print("QAT model converted to INT8")
```

---

## FP4 and INT4 — The Future (Blackwell / Hopper)

NVIDIA Blackwell (GB200) introduced **FP4** and **INT4** quantization support.

### What's New
- FP4: 4-bit floating point — maintains a small dynamic range
- INT4: 4-bit integer — extreme compression
- These give **2× improvement over INT8** on the same hardware

### Why It Matters
- LLMs (billions of params) are too large for embedded systems at FP32 or even INT8
- INT4 makes deployment of larger models on smaller hardware feasible
- NVIDIA Blackwell: up to 20 PFLOPS of FP4 performance (vs 5 PFLOPS FP32)

### Theoretical Speedup Chain
```
FP32    → baseline
FP16    → 2×  faster  (Tensor Cores)
INT8    → 4×  faster  (Tensor Cores INT8)
INT4    → 8×  faster  (Blackwell FP4 units)
```

### INT4 with bitsandbytes / GPTQ
```python
# For LLMs and large models (Hugging Face + bitsandbytes)
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",        # NormalFloat4 — best quality
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,   # Quantize the scale factors too
)

model = AutoModelForCausalLM.from_pretrained(
    "model_name",
    quantization_config=bnb_config,
    device_map="auto"
)
```

### GPTQ (Post-Training Quantization for LLMs)
```python
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

quantize_config = BaseQuantizeConfig(
    bits=4,           # INT4
    group_size=128,   # per-group quantization (better accuracy)
    desc_act=False,
)

model = AutoGPTQForCausalLM.from_pretrained("model_path", quantize_config)
model.quantize(calibration_dataset)
model.save_quantized("model_int4")
```

---

## PTQ vs QAT Decision Guide

```
Is your model large (ResNet, EfficientNet, most CNNs)?
    → PTQ with calibration usually works (< 1% accuracy drop)

Is your model small (MobileNet-small, tiny YOLO)?
    → QAT likely needed (small models are more sensitive)

Do you need to deploy quickly without retraining?
    → PTQ

Do you have access to training code + data?
    → QAT for best results

Is accuracy drop from PTQ acceptable (< 1-2%)?
    → Ship with PTQ

Is accuracy drop unacceptable?
    → QAT
```

---

## Quantization in TensorRT (Preview — covered in Module 2)

```python
# TensorRT INT8 calibration (covered in detail in 09_tensorrt_deployment.md)
import tensorrt as trt

builder.int8_mode = True
builder.int8_calibrator = MyCalibrator(calib_data)
# TensorRT handles the rest: fuses layers, picks optimal precision per op
```

---

## Key Takeaways

1. **Quantization converts FP32 → INT8/INT4**, reducing memory by 4×, speeding inference 2-4×
2. **Scale + zero_point** encode the float range into integers
3. **PTQ** = quantize after training (fast, ~1% accuracy drop)
4. **QAT** = simulate quantization during training (best accuracy)
5. **Layer fusion (conv+bn+relu)** must happen before quantization for best results
6. **Per-channel quantization** is more accurate than per-tensor
7. **INT4** (Blackwell, GPTQ) provides another 2× over INT8 for large models

---

## Practice Exercises

### Project 1 (PTQ Classification)
1. Train ResNet-18 on CIFAR-10 (or use a pretrained checkpoint)
2. Apply PTQ: fuse → calibrate → convert
3. Compare FP32 vs INT8: size, latency, accuracy
4. Try both `fbgemm` and `qnnpack` qconfig

### Project 2 (PTQ Segmentation)
1. Load a pretrained DeepLabV3+ (or UNet from `segmentation_models_pytorch`)
2. Apply PTQ with 200 calibration samples
3. Measure mIoU on a validation set (FP32 vs INT8)
4. Visualize the segmentation output side-by-side

### Project 3 (QAT)
1. Start with Project 1's ResNet-18
2. Apply QAT for 5 epochs
3. Compare QAT INT8 accuracy vs PTQ INT8 accuracy
4. Which is better? By how much?
