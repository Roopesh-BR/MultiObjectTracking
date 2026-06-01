# 01 — Model KPIs & Metrics
## The 4 Numbers Every Serious DL Model Is Judged On

> "You can't improve what you don't measure."  
> Before touching optimization, build a scoring system you'll run on every network.

---

## Why This Matters

When a model is deployed on a self-driving car running 20+ networks simultaneously, no one cares about your validation accuracy alone. The questions that matter in production are:

- How many frames per second does it run? (**Latency / FPS**)
- How much compute does one forward pass need? (**FLOPs / MACs**)
- How much GPU/CPU memory does it consume? (**Memory Footprint**)
- How many learnable weights does it have? (**Parameter Count**)

These four form your **model scorecard**. Every optimization decision should be measured against them.

---

## KPI 1 — Parameter Count

**What it is:** Total number of learnable weights in the model.

**Why it matters:**
- Determines model file size on disk (roughly: `params × 4 bytes` for FP32)
- A proxy for memory at load time
- Large param count → harder to run on embedded devices

**Formula for a Conv layer:**
```
params = (kernel_h × kernel_w × C_in + bias) × C_out
```

**PyTorch code:**
```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}")
    return total, trainable

# Example
import torchvision.models as models
model = models.resnet50()
count_parameters(model)
# Total params: 25,557,032
```

---

## KPI 2 — FLOPs and MACs

**FLOPs** = Floating Point Operations  
**MACs** = Multiply-Accumulate Operations (1 MAC = 2 FLOPs: one multiply + one add)

> In the industry, "FLOPs" and "MACs" are often used interchangeably. Most papers report GMACs.

**Why it matters:**
- Measures computational cost per forward pass
- Independent of hardware — lets you compare architectures fairly
- Used by researchers to decide if an architecture is worth building

**Formula for a Conv2d layer:**
```
MACs = kernel_h × kernel_w × C_in × C_out × H_out × W_out
```

**Using `thop` (recommended library):**
```python
pip install thop

import torch
from thop import profile
from torchvision.models import resnet50

model = resnet50()
input_tensor = torch.randn(1, 3, 224, 224)

macs, params = profile(model, inputs=(input_tensor,))
print(f"MACs:   {macs / 1e9:.2f} GMACs")
print(f"Params: {params / 1e6:.2f} M")
# MACs:   4.11 GMACs
# Params: 25.56 M
```

**Using `fvcore` (Facebook's library):**
```python
pip install fvcore

from fvcore.nn import FlopCountAnalysis
flops = FlopCountAnalysis(model, input_tensor)
print(f"FLOPs: {flops.total() / 1e9:.2f} GFLOPs")
```

---

## KPI 3 — Latency and FPS

**Latency** = time for one forward pass (milliseconds)  
**FPS** = Frames Per Second = 1000 / latency_ms

**Why it matters:**
- Real-time systems (cars, drones) need at least 10–30 FPS minimum, often 30–60+
- Latency depends on hardware — measure on the **target device**, not your laptop

**Measuring correctly in PyTorch:**
```python
import torch
import time

def measure_latency(model, input_tensor, warmup=50, runs=200, device='cuda'):
    model = model.to(device).eval()
    input_tensor = input_tensor.to(device)

    # GPU requires synchronization for accurate timing
    # Warmup — GPU needs a few runs to reach stable clock speeds
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # Actual measurement
    if device == 'cuda':
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(input_tensor)
            if device == 'cuda':
                torch.cuda.synchronize()  # CRITICAL: wait for GPU to finish
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # ms

    avg_ms = sum(latencies) / len(latencies)
    fps = 1000 / avg_ms
    print(f"Avg latency: {avg_ms:.2f} ms")
    print(f"FPS:         {fps:.1f}")
    return avg_ms, fps

# Example
model = models.resnet50()
inp = torch.randn(1, 3, 224, 224)
measure_latency(model, inp)
```

> **Common mistake:** Forgetting `torch.cuda.synchronize()`. Without it, Python measures only when the kernel was *launched*, not when it *finished*. Your numbers will look falsely fast.

**Using CUDA Events (more precise):**
```python
def measure_latency_cuda_events(model, input_tensor, warmup=50, runs=200):
    model.cuda().eval()
    input_tensor = input_tensor.cuda()

    with torch.no_grad():
        for _ in range(warmup):
            model(input_tensor)

    starter = torch.cuda.Event(enable_timing=True)
    ender   = torch.cuda.Event(enable_timing=True)
    timings = []

    with torch.no_grad():
        for _ in range(runs):
            starter.record()
            model(input_tensor)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))

    mean_ms = sum(timings) / len(timings)
    print(f"Mean latency: {mean_ms:.3f} ms | FPS: {1000/mean_ms:.1f}")
```

---

## KPI 4 — Memory Footprint

**Memory footprint** = GPU/RAM memory consumed when the model runs.

**Two components:**
1. **Model weights** — stored in VRAM
2. **Activations** — intermediate tensors during forward pass (often larger than weights!)

**Measuring GPU memory:**
```python
import torch

def measure_memory(model, input_tensor, device='cuda'):
    model = model.to(device).eval()
    input_tensor = input_tensor.to(device)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    with torch.no_grad():
        _ = model(input_tensor)

    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak GPU memory: {peak_mb:.1f} MB")
    return peak_mb

# Model weights only (no forward pass)
param_memory_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
print(f"Model weights: {param_memory_mb:.1f} MB")
```

---

## The Complete Scoring System

Put it all together into a reusable benchmark function:

```python
import torch
import time
from thop import profile

def model_scorecard(model, input_shape=(1, 3, 224, 224), device='cuda', warmup=50, runs=200):
    """
    Run on every network before and after optimization.
    """
    model = model.to(device).eval()
    dummy_input = torch.randn(*input_shape).to(device)
    cpu_input = torch.randn(*input_shape)

    # 1. Parameters
    total_params = sum(p.numel() for p in model.parameters())

    # 2. MACs (run on CPU for thop compatibility)
    cpu_model = model.cpu().eval()
    macs, _ = profile(cpu_model, inputs=(cpu_input,), verbose=False)
    model = model.to(device)

    # 3. Latency
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy_input)

    starter = torch.cuda.Event(enable_timing=True)
    ender   = torch.cuda.Event(enable_timing=True)
    timings = []
    with torch.no_grad():
        for _ in range(runs):
            starter.record()
            model(dummy_input)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))
    avg_ms = sum(timings) / len(timings)

    # 4. Memory
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(dummy_input)
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    print("=" * 45)
    print(f"  PARAMETER COUNT : {total_params/1e6:.2f} M")
    print(f"  MACs             : {macs/1e9:.2f} GMACs")
    print(f"  LATENCY          : {avg_ms:.2f} ms")
    print(f"  FPS              : {1000/avg_ms:.1f}")
    print(f"  PEAK GPU MEMORY  : {peak_mb:.1f} MB")
    print("=" * 45)

    return {
        "params_M": total_params / 1e6,
        "gmacs": macs / 1e9,
        "latency_ms": avg_ms,
        "fps": 1000 / avg_ms,
        "memory_mb": peak_mb,
    }

# Usage
from torchvision.models import resnet50, mobilenet_v2

print("ResNet-50:")
r50 = model_scorecard(resnet50())

print("\nMobileNetV2:")
mn2 = model_scorecard(mobilenet_v2())
```

---

## Quick Reference — Common Models

| Model | Params | GMACs | Notes |
|-------|--------|-------|-------|
| ResNet-50 | 25.6M | 4.1 | Baseline heavyweight |
| MobileNetV2 | 3.4M | 0.3 | Efficient mobile model |
| EfficientNet-B0 | 5.3M | 0.4 | Best acc/FLOP ratio |
| YOLOv5s | 7.2M | 16.5 | Fast detector |
| YOLOv5x | 86.7M | 205.7 | Heavy detector |
| SegFormer-B0 | 3.8M | 8.4 | Efficient segmentation |
| ViT-B/16 | 86M | 17.6 | Transformer baseline |

---

## Key Takeaways

1. **Always run the scorecard before and after any optimization** — this is how you prove the optimization worked
2. **MACs are hardware-independent** — use them to compare architectures fairly
3. **Always synchronize CUDA** when measuring GPU latency
4. **Activations often use more memory than weights** — especially in segmentation models
5. **FPS is what your manager cares about; MACs are what you use to understand why**

---

## Practice Exercise

1. Load `resnet50`, `mobilenet_v2`, and `efficientnet_b0` from torchvision
2. Run the `model_scorecard` on all three with input `(1, 3, 224, 224)`
3. Calculate the **speedup ratio** of MobileNetV2 vs ResNet-50
4. Calculate the **MAC reduction ratio** of EfficientNet-B0 vs ResNet-50
5. Answer: which model gives the best accuracy-per-GMAC tradeoff?
