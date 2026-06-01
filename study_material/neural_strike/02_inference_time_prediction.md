# 02 — Inference Time Prediction
## Predict a Model's Speed Before Writing a Single Line

> The same formulas researchers use to decide if an architecture is even worth building.

---

## Why Predict Before Building?

Imagine spending 3 weeks training a transformer-based segmentation model, only to find it runs at 2 FPS on your Jetson Orin. Prediction lets you catch this **at design time**.

The process: estimate MACs → find hardware throughput → compute theoretical latency → add memory overhead.

---

## The Roofline Model

The **Roofline Model** is the standard tool for predicting performance. It says:

> A model's performance is limited by whichever is the bottleneck: **compute** or **memory bandwidth**.

### Two Limits

**1. Compute Bound (Peak FLOPs)**  
Hardware has a maximum FLOP/s (e.g., NVIDIA Jetson Orin: ~275 TOPS INT8).  
`Theoretical compute time = FLOPs / Peak_FLOP/s`

**2. Memory Bound (Bandwidth)**  
Data must move from memory to compute units. Bandwidth is limited.  
`Memory time = bytes_transferred / bandwidth`

**The actual time is the maximum of the two:**
```
t = max(FLOPs / peak_compute, bytes / bandwidth)
```

### Arithmetic Intensity

**Arithmetic Intensity (AI)** = FLOPs per byte of memory access:
```
AI = FLOPs / bytes_accessed
```

- **High AI (compute bound):** Dense matrix multiplications, large convolutions → bottleneck is FLOP/s
- **Low AI (memory bound):** Element-wise ops, batch norm, small convolutions → bottleneck is bandwidth

### Hardware Ridge Point

The "ridge point" separates compute-bound from memory-bound operation:
```
Ridge_Point = peak_FLOP/s / bandwidth
```

If AI > ridge_point → compute bound.  
If AI < ridge_point → memory bound.

### Example — Jetson Orin

| Spec | Value |
|------|-------|
| Peak INT8 TOPS | 275 TOPS (275e12 ops/s) |
| Memory Bandwidth | 204 GB/s |
| Ridge Point | 275e12 / 204e9 ≈ 1348 ops/byte |

A standard Conv2d has AI ≈ 200-2000 depending on kernel size and channels.  
Large filters (7×7) → compute bound.  
Small filters (1×1, pointwise) → often memory bound.

---

## Predicting Inference Time — Step by Step

### Step 1: Count FLOPs

For a Conv2d layer:
```
FLOPs = 2 × K × K × C_in × C_out × H_out × W_out
```
(The factor of 2 accounts for multiply + add)

```python
def flops_conv2d(k, c_in, c_out, h_out, w_out):
    return 2 * k * k * c_in * c_out * h_out * w_out

# Example: First layer of ResNet-50 (conv1: 7x7, 3->64, output 112x112)
flops = flops_conv2d(7, 3, 64, 112, 112)
print(f"FLOPs: {flops/1e6:.1f} MFLOPs")  # 235.9 MFLOPs
```

For a Linear (fully connected) layer:
```
FLOPs = 2 × C_in × C_out
```

### Step 2: Count Memory Accesses

Memory accesses = reading inputs + reading weights + writing outputs:
```
bytes = (H_in × W_in × C_in  +  K × K × C_in × C_out  +  H_out × W_out × C_out) × dtype_bytes
```

```python
def memory_bytes_conv2d(k, c_in, c_out, h_in, w_in, h_out, w_out, dtype_bytes=4):
    input_bytes  = h_in * w_in * c_in * dtype_bytes
    weight_bytes = k * k * c_in * c_out * dtype_bytes
    output_bytes = h_out * w_out * c_out * dtype_bytes
    return input_bytes + weight_bytes + output_bytes
```

### Step 3: Compute Arithmetic Intensity
```python
def arithmetic_intensity(flops, memory_bytes):
    return flops / memory_bytes
```

### Step 4: Predict Time
```python
def predict_time_ms(flops, memory_bytes, peak_flops_per_sec, bandwidth_bytes_per_sec):
    compute_time = flops / peak_flops_per_sec
    memory_time  = memory_bytes / bandwidth_bytes_per_sec
    bottleneck_time = max(compute_time, memory_time)
    return bottleneck_time * 1000  # ms
```

### Full Example
```python
# NVIDIA RTX 3090 specs
RTX3090_TFLOPS_FP32 = 35.6e12   # 35.6 TFLOPS FP32
RTX3090_BANDWIDTH   = 936e9     # 936 GB/s

# Jetson Orin specs
ORIN_TOPS_INT8   = 275e12   # 275 TOPS
ORIN_BANDWIDTH   = 204e9    # 204 GB/s

# ResNet-50 total: ~8.2 GFLOPs, ~102 MB memory access
resnet50_flops  = 8.2e9
resnet50_bytes  = 102e6

ai = arithmetic_intensity(resnet50_flops, resnet50_bytes)
print(f"Arithmetic Intensity: {ai:.1f} FLOPs/byte")

t_rtx   = predict_time_ms(resnet50_flops, resnet50_bytes, RTX3090_TFLOPS_FP32, RTX3090_BANDWIDTH)
t_orin  = predict_time_ms(resnet50_flops, resnet50_bytes, ORIN_TOPS_INT8, ORIN_BANDWIDTH)

print(f"Predicted RTX 3090:  {t_rtx:.2f} ms")   # ~0.23 ms
print(f"Predicted Jetson Orin: {t_orin:.2f} ms") # ~0.03 ms (INT8 is fast)
```

---

## Practical Formulas for Architecture Design

### Predicting Throughput Gain from INT8

INT8 gives roughly 2-4× more TOPS than FP32 on the same chip:
```
speedup ≈ FP32_TOPS_INT8 / FP32_TOPS_FP32  (usually 2-4×)
```

On NVIDIA Ampere: FP32 = 35T FLOPS, INT8 = 280 TOPS → **8× theoretical gain**  
In practice, ~2-4× because of memory and other overheads.

### Predicting Speedup from Reducing Channels

If you halve the number of output channels (C_out → C_out/2):
- FLOPs reduce by ~2× 
- Parameters reduce by ~2×
- Speedup is roughly 1.5–1.8× (not 2× because other layers don't change)

### Predicting Speedup from Changing Resolution

FLOPs scale with spatial dimensions (H × W):
```
FLOPs ∝ H_out × W_out
```

Reducing input from 640×640 → 320×320:
- Spatial dims: 4× smaller
- Most FLOPs: ~4× fewer
- Speedup: ~3-4× (with memory bottleneck reality)

This is why resizing images is a valid but crude technique — you lose 4× FLOPs but also 4× spatial information.

---

## The Latency Budget

For a self-driving system targeting **30 FPS** total:
```
Total budget per frame: 1000ms / 30 = 33.3ms
```

If you have 10 models running in sequence:
```
Budget per model: 33.3ms / 10 ≈ 3.3ms per model
```

This is the kind of calculation that tells you: your 50ms segmentation model is **not deployable** without optimization.

### Parallelization (CUDA Streams)
Models can run in parallel on GPU using CUDA streams (covered in Module 2):
```
Effective budget = max(model1_time, model2_time, ...)  instead of sum
```

---

## Key Hardware Numbers to Know

| Hardware | Peak FP32 | Peak INT8 | Memory BW | Notes |
|---------|-----------|-----------|-----------|-------|
| RTX 3090 | 35.6 TFLOPS | 285 TOPS | 936 GB/s | Workstation |
| A100 (40GB) | 77.6 TFLOPS | 624 TOPS | 2 TB/s | Data center |
| Jetson Orin | 2 TFLOPS | 275 TOPS | 204 GB/s | Embedded AV |
| Jetson Nano | 0.47 TFLOPS | ~4 TOPS | 25.6 GB/s | Small embedded |
| Raspberry Pi 4 | ~13 GFLOPS | — | 25.6 GB/s | Edge (CPU) |
| Intel Myriad X | 1 TOPS | — | ~2 GB/s | VPU |
| Hailo-8 | — | 26 TOPS | ~50 GB/s | NPU |

---

## Key Takeaways

1. **Roofline model** tells you whether you're compute-bound or memory-bound
2. **High arithmetic intensity** (dense matmul, large convolutions) → compute bound
3. **Low arithmetic intensity** (pointwise, batch norm) → memory bound
4. **Reducing resolution** reduces FLOPs quadratically but costs spatial accuracy
5. **INT8** gives 4-8× theoretical improvement over FP32 on modern hardware
6. Build a **latency budget** before designing your system architecture

---

## Practice Exercise

1. Calculate FLOPs and memory bytes for a Conv2d layer with:
   - kernel=3×3, C_in=256, C_out=512, H_out=28, W_out=28
2. Compute its Arithmetic Intensity
3. Is it compute-bound or memory-bound on Jetson Orin?
4. Predict its runtime on RTX 3090 and Jetson Orin
5. What happens to FLOPs if you change the input resolution from 56×56 to 28×28?
