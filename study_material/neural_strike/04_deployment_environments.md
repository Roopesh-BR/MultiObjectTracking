# 04 — Deployment Environments
## GPU, CPU, VPU, NPU, and FPGA — What You Need to Know About Each

> Many embedded AI systems actually run on CPU or VPU. We're now seeing tons of NPUs.  
> Understanding each environment determines what optimization path you follow.

---

## The Deployment Landscape

A model trained on a cloud GPU doesn't automatically run fast everywhere else. Each hardware type has different strengths, weaknesses, and preferred optimization formats.

```
Cloud Training         → NVIDIA A100/H100 GPU
Developer Workstation  → NVIDIA RTX GPU
Autonomous Vehicle     → Jetson Orin GPU + CPU + optionally Hailo NPU
Drone                  → Jetson Nano / Hailo / VPU
Robot                  → Jetson / Intel NUC CPU / VPU
Industrial Edge        → Intel Myriad VPU / FPGA
Raspberry Pi           → CPU (with optional Hailo HAT for NPU)
```

---

## Environment 1 — GPU (Graphics Processing Unit)

### What It Is
General-purpose parallel processor. Originally for graphics, now dominates AI training and inference.

### Architecture
- Thousands of small CUDA cores (SIMD: Single Instruction, Multiple Data)
- Dedicated Tensor Cores for matrix multiply (introduced Volta/Turing)
- High memory bandwidth (HBM2 or GDDR6)
- Works best when you have **large batches** of operations

### Key NVIDIA Products for Deployment

| Product | Tier | Peak TOPS (INT8) | TDP |
|---------|------|-----------------|-----|
| RTX 4090 | Workstation | 1457 TOPS | 450W |
| Jetson Orin NX 16GB | Embedded | 157 TOPS | 25W |
| Jetson Orin Nano 8GB | Embedded | 40 TOPS | 15W |
| Jetson Xavier NX | Embedded | 21 TOPS | 15W |
| Jetson Nano | Embedded | ~4 TOPS | 10W |

### Optimization Path for GPU
```
PyTorch Model → ONNX → TensorRT → .engine file → C++ / Python inference
```

Quantization supported: FP32, FP16, INT8, INT4 (Hopper+)  
Key tool: **TensorRT** (Module 2 focus)

### When to Use
- You need maximum throughput
- Real-time with many models
- CUDA ecosystem available

---

## Environment 2 — CPU (Central Processing Unit)

### What It Is
General-purpose processor. Fewer cores than GPU but each core is much more powerful and flexible.

### Why CPU Deployment Is Relevant
Many small embedded systems don't have a GPU. Some applications don't justify the cost/power of a GPU. CPU inference is:
- Universal (every system has a CPU)
- Lower power than GPU
- Simpler to deploy (no CUDA drivers needed)

### Modern CPU AI Acceleration
Modern CPUs have SIMD extensions for vectorized computation:
- **Intel AVX-512:** 512-bit vector registers, 16 FP32 ops per instruction
- **ARM NEON:** 128-bit SIMD, used in Jetson CPUs, Raspberry Pi
- **Intel VNNI:** Vector Neural Network Instructions for INT8

### Optimization Path for CPU
```
PyTorch Model → TorchScript / ONNX → ONNX Runtime / OpenVINO → INT8 quantized
```

Or using PyTorch's native CPU quantization:
```python
# Post-training static quantization for CPU
import torch

model = YourModel()
model.eval()

# Fuse layers (conv + bn + relu become one op)
model_fused = torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']])

# Configure for x86 CPU
model_fused.qconfig = torch.quantization.get_default_qconfig('fbgemm')  # x86
# or 'qnnpack' for ARM (Raspberry Pi, Android)

# Prepare (insert fake quantization ops)
model_prepared = torch.quantization.prepare(model_fused)

# Calibrate with representative data
for batch in calibration_loader:
    model_prepared(batch)

# Convert to true integer model
model_int8 = torch.quantization.convert(model_prepared)
```

### ONNX Runtime for CPU
```python
import onnxruntime as ort
import numpy as np

# Load ONNX model
session = ort.InferenceSession(
    "model.onnx",
    providers=['CPUExecutionProvider']  # or 'CUDAExecutionProvider'
)

# Get input name
input_name = session.get_inputs()[0].name

# Run inference
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
outputs = session.run(None, {input_name: input_data})
```

### When to Use
- Raspberry Pi, industrial PCs, robots without GPU
- When power consumption is critical
- When CUDA is unavailable
- Batch size = 1, occasional inference

---

## Environment 3 — VPU (Vision Processing Unit)

### What It Is
A specialized processor optimized specifically for vision (computer vision) inference. Intel's **Myriad X** is the most common VPU.

The Intel **Neural Compute Stick 2 (NCS2)** is a USB stick containing a Myriad X VPU — you plug it into a Raspberry Pi and suddenly have ~4 TOPS inference capability.

### Key Specs — Intel Myriad X

| Spec | Value |
|------|-------|
| Peak Performance | ~4 TOPS INT8 |
| Power | ~1.5W (USB powered!) |
| Memory | 4 GB LPDDR4 |
| Interface | USB 3.0 |

### Architecture
- 16 SHAVE (Streaming Hybrid Architecture Vector Engine) processors
- Dedicated hardware for convolutions, pooling
- Optimized for **FP16** and **INT8**

### Optimization Path for VPU
```
PyTorch Model → ONNX → OpenVINO IR (model optimizer) → Myriad X inference
```

```python
# Intel OpenVINO deployment
from openvino.runtime import Core, Layout, Type
from openvino.preprocess import PrePostProcessor

core = Core()

# Load IR model (converted from ONNX)
model = core.read_model("model.xml")
compiled_model = core.compile_model(model, "MYRIAD")  # VPU target

# Inference
infer_request = compiled_model.create_infer_request()
input_tensor = np.random.randn(1, 3, 224, 224).astype(np.float16)
results = infer_request.infer({0: input_tensor})
```

### When to Use
- Ultra-low power edge devices
- USB-attached AI accelerator on Raspberry Pi
- Systems without discrete GPU
- Drones and small robots

---

## Environment 4 — NPU (Neural Processing Unit)

### What It Is
A chip designed from scratch specifically for neural network inference. Unlike GPUs (adapted from graphics) and CPUs (general purpose), NPUs are purpose-built for matrix operations.

This is the **fastest-growing** category. We're now seeing NPUs in:
- Smartphones (Apple Neural Engine, Qualcomm Hexagon DSP)
- Laptops (Intel Meteor Lake NPU, Apple M-series)
- Edge AI boards (Hailo-8, Google Coral TPU)
- Even Raspberry Pi (with Hailo-8L HAT)

### Key NPU Products

| Product | Peak TOPS | Power | Notes |
|---------|-----------|-------|-------|
| Apple Neural Engine (M3) | 18 TOPS | <5W | In MacBook |
| Google Coral USB TPU | 4 TOPS | <2W | USB stick |
| Hailo-8 | 26 TOPS | 2.5W | Common in AV |
| Hailo-8L (Raspberry Pi) | 13 TOPS | 1W | For Pi HAT |
| Qualcomm Hexagon NPU | 75 TOPS | varies | Snapdragon |
| Intel Meteor Lake NPU | 10 TOPS | varies | Laptop |

### Hailo — Emerging Standard for AV

Hailo is specifically targeting autonomous vehicles and robotics. Their chips are now available as:
- A module for automotive integration
- A HAT (Hardware Attached on Top) board for Raspberry Pi 5

```python
# Hailo deployment workflow
# 1. Export PyTorch → ONNX
# 2. Convert ONNX → HEF (Hailo Executable Format) using Hailo Dataflow Compiler
# 3. Deploy using HailoRT Python API

import hailo_platform as hp
from hailo_platform import HEF, VDevice, FormatType

# Load HEF file
hef = HEF("model.hef")
target = VDevice()

with hp.InferVStreams(target, hef) as pipeline:
    input_data = {
        "input_layer": np.random.randn(1, 3, 224, 224).astype(np.float32)
    }
    with pipeline as infer_pipeline:
        result = infer_pipeline.infer(input_data)
```

### Google Coral TPU

```python
import tflite_runtime.interpreter as tflite

# Load Edge TPU compiled model
interpreter = tflite.Interpreter(
    model_path="model_edgetpu.tflite",
    experimental_delegates=[tflite.load_delegate('libedgetpu.so.1')]
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
```

### When to Use
- When you need efficient inference at the absolute edge
- Raspberry Pi + Hailo HAT for <$100 AI inference
- Production AV systems (Hailo-8)
- Mobile applications (Qualcomm NPU)

---

## Environment 5 — FPGA (Field-Programmable Gate Array)

### What It Is
Reprogrammable hardware. You configure it to be the exact circuit you need — including custom neural network accelerators.

### Why FPGAs?

| Property | Value |
|----------|-------|
| Power | Very low (often < 10W) |
| Latency | Deterministic (critical for safety systems) |
| Flexibility | Reprogrammable — update without hardware change |
| Cost | Expensive to develop for |
| Throughput | Lower than GPU |

**Deterministic latency** is why FPGAs appear in safety-critical systems. A self-driving car's emergency braking system needs to respond within a hard time limit, every time — FPGAs guarantee this.

### Major FPGA Vendors
- **Xilinx (AMD):** Zynq, Versal AI Core series
- **Intel (Altera):** Agilex, Cyclone series

### Optimization Path for FPGA
```
PyTorch → ONNX → Quantized ONNX (INT8) → Vivado HLS / Vitis AI → FPGA bitstream
```

### When to Use
- Hard real-time latency requirements
- Very low power budget
- Custom signal processing + AI in one chip
- Industrial applications (not typical in consumer AV)

---

## Environment Decision Chart

```
Is power severely constrained? (< 3W)
    YES → VPU (Myriad X) or NPU (Hailo-8L, Coral TPU)
    NO ↓

Do you need deterministic latency for safety?
    YES → FPGA
    NO ↓

Is this a mobile/embedded platform with no discrete GPU?
    YES → NPU (Hailo-8, Coral) or CPU with quantization
    NO ↓

Do you need max throughput with CUDA ecosystem?
    YES → NVIDIA GPU + TensorRT
    NO → CPU + ONNX Runtime
```

---

## Choosing Your Optimization Format

| Target | Best Format | Key Library |
|--------|-------------|-------------|
| NVIDIA GPU | TensorRT .engine | TensorRT |
| CPU (x86) | INT8 via ONNX | ONNX Runtime |
| CPU (ARM) | TFLite | TensorFlow Lite |
| Intel VPU | OpenVINO IR | OpenVINO |
| Hailo NPU | HEF | Hailo SDK |
| Google TPU | EdgeTPU TFLite | TFLite + EdgeTPU |
| FPGA | VHDL/HLS | Vitis AI |

---

## Key Takeaways

1. Know your **target hardware** before you start optimizing — the path differs for each
2. **GPU** → TensorRT path (covered in Module 2)
3. **CPU** → ONNX Runtime or PyTorch quantization
4. **VPU** → OpenVINO (Intel Myriad X)
5. **NPU** → Hailo (AV) or Coral/TFLite (general)
6. **FPGA** → specialist use only (hard real-time, industrial)
7. NPUs are growing fast — learning Hailo now puts you ahead

---

## Practice Exercise

1. List the 5 environment types and write one sentence describing each
2. A self-driving shuttle has: Jetson Orin, Intel NCS2 (USB), and Hailo-8. Assign which models should run on which hardware:
   - LiDAR point cloud processing (heavy, 3D)
   - YOLO object detection (medium)
   - Lane detection (lightweight)
3. Why would you choose FPGA over GPU for an emergency braking trigger?
4. What is the optimization path for deploying to Intel Myriad X?
