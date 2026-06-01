# 11 — Case Studies & Advanced Topics
## Autoware, Neolix, OpenVINO, and the Rise of NPUs

> How real autonomous vehicle companies deploy neural networks in production.

---

## Case Study 1: Autoware — Open-Source Autonomous Driving

**Autoware** is the leading open-source autonomous driving software stack, deployed on real vehicles worldwide. Their neural network deployment uses ONNX + TensorRT in C++.

### Autoware's Deployment Architecture

```
Camera Input (ROS2 topic)
        ↓
Image Preprocessing (CUDA)
        ↓
ONNX → TensorRT Engine
        ↓
NMS (Non-Maximum Suppression, CUDA)
        ↓
ROS2 Detection/Segmentation Message
```

### How Autoware Loads TensorRT Models

```cpp
// From autoware.universe/perception/tensorrt_yolox/
// File: lib/src/tensorrt_yolox.cpp

#include "tensorrt_yolox/tensorrt_yolox.hpp"
#include <NvInfer.h>

namespace tensorrt_yolox {

TrtYolox::TrtYolox(const std::string & model_path, const std::string & precision)
{
    // 1. Create TRT builder
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(gLogger)
    );

    // 2. Parse ONNX
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder->createNetworkV2(
            1U << static_cast<uint32_t>(
                nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH
            )
        )
    );
    auto parser = nvonnxparser::createParser(*network, gLogger);
    parser->parseFromFile(model_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING));

    // 3. Configure precision
    auto config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1U << 30);  // 1 GB

    if (precision == "fp16") {
        config->setFlag(BuilderFlag::kFP16);
    } else if (precision == "int8") {
        config->setFlag(BuilderFlag::kINT8);
        // Autoware uses entropy calibrator
        config->setInt8Calibrator(calibrator_.get());
    }

    // 4. Build engine
    engine_ = builder->buildEngineWithConfig(*network, *config);

    // 5. Create execution context
    context_ = engine_->createExecutionContext();
}

// Inference call
void TrtYolox::doInference(
    const cv::Mat & input_img,
    ObjectArrays & objects)
{
    // Preprocess on GPU (avoids CPU bottleneck)
    preprocessGpu(input_img, input_d_);

    // Execute
    context_->executeV2(buffers_.data());

    // Post-process: decode bounding boxes + NMS
    postprocessGpu(output_d_, objects);
}

} // namespace tensorrt_yolox
```

### The Key Takeaway From Autoware

Autoware's deployment code shows the production pattern:
1. **Build engine once** (offline, before deployment) and save to disk
2. **Load engine at startup** (fast: just deserialize)
3. **Preprocessing on GPU** (not CPU!) — major performance win
4. **Post-processing on GPU** — NMS in CUDA, not Python

---

## Case Study 2: Neolix — The 3-Step Deployment Framework

Neolix operates one of the world's largest autonomous delivery fleets (street-level pods). Their AI deployment head shared the framework they use on their Nvidia Jetson-based platforms.

### Neolix's 3-Step Framework

```
STEP 1: TRAIN
━━━━━━━━━━━━
- Train on cloud GPU cluster (V100s/A100s)
- Track: accuracy, FPS (on Jetson), model size
- Never train on target hardware (too slow)
- Use mixed precision (FP16) training if possible

STEP 2: OPTIMIZE
━━━━━━━━━━━━━━━
- Quantize: PTQ if accuracy acceptable, QAT if not
- Prune: structured pruning for real speedup
- Distill: if model is too heavy (teacher → student)
- Validate: re-measure accuracy after EACH step
- Run model scorecard on TARGET HARDWARE

STEP 3: DEPLOY
━━━━━━━━━━━━━
- Export to ONNX → simplify graph
- Build TensorRT engine ON THE JETSON (not on desktop)
- Calibrate with representative field data
- Validate: TRT output matches ONNX output (< 0.5% mAP drop)
- Deploy via ROS2/custom inference server
- Monitor: log FPS, latency, accuracy in production
```

### Why Build the Engine on the Jetson?

The `.engine` file is hardware-specific. A Jetson Orin has different compute units than a desktop RTX 3090. TensorRT's kernel autotuning selects the best CUDA kernels for the specific chip. Building on the wrong machine and copying the engine gives wrong results.

```bash
# On the Jetson (not on desktop):
trtexec \
    --onnx=detector.onnx \
    --saveEngine=detector_orin.engine \
    --fp16 \
    --workspace=2048
```

### Neolix's Runtime Architecture

```python
class Neolix_InferenceServer:
    """
    Simplified version of Neolix's multi-model inference server.
    Manages multiple TRT engines with CUDA streams.
    """

    def __init__(self, model_configs):
        self.engines = {}
        self.streams = {}

        for name, config in model_configs.items():
            self.engines[name] = TRTInferenceEngine(config['engine_path'])
            self.streams[name] = cuda.Stream()
            print(f"Loaded: {name}")

    def run_parallel(self, frame):
        """Run all models on the same frame, using separate CUDA streams."""
        results = {}

        # Launch all inferences async
        for name, engine in self.engines.items():
            engine.infer_async(frame, self.streams[name])

        # Synchronize all streams and collect results
        for name, engine in self.engines.items():
            self.streams[name].synchronize()
            results[name] = engine.get_output()

        return results

# Production usage:
server = Neolix_InferenceServer({
    'detector': {'engine_path': 'yolox_orin_int8.engine'},
    'segmentor': {'engine_path': 'bisenet_orin_fp16.engine'},
    'depth': {'engine_path': 'monodepth_orin_fp16.engine'},
})

# Each frame: all models run in parallel
for frame in camera_stream:
    detections, segmentation, depth = server.run_parallel(frame).values()
```

---

## Intel OpenVINO — CPU and VPU Deployment

**OpenVINO** (Open Visual Inference & Neural network Optimization toolkit) is Intel's equivalent of TensorRT, targeting Intel CPUs, integrated GPUs, and Myriad VPUs.

### The OpenVINO Pipeline

```
PyTorch → ONNX → Model Optimizer → IR (Intermediate Representation)
                                         ↓
                                  OpenVINO Runtime
                                  (CPU / iGPU / VPU)
```

### Converting ONNX to OpenVINO IR

```bash
# Install OpenVINO
pip install openvino openvino-dev

# Convert ONNX to IR
mo --input_model resnet50.onnx \
   --output_dir openvino_models/ \
   --model_name resnet50 \
   --input_shape [1,3,224,224]
   # Creates: resnet50.xml (graph) + resnet50.bin (weights)
```

### OpenVINO Python Inference

```python
from openvino.runtime import Core
import numpy as np
import time

ie = Core()
print("Available devices:", ie.available_devices)
# ['CPU', 'GPU', 'MYRIAD']

# Load model
model = ie.read_model("openvino_models/resnet50.xml")
compiled = ie.compile_model(model, device_name="CPU")
# Or: "GPU" for Intel integrated GPU, "MYRIAD" for Neural Compute Stick 2

# Get input/output info
input_layer  = compiled.input(0)
output_layer = compiled.output(0)
print(f"Input shape:  {input_layer.shape}")
print(f"Output shape: {output_layer.shape}")

# Run inference
infer_request = compiled.create_infer_request()
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

# Warm up
for _ in range(10):
    infer_request.infer({input_layer: input_data})

# Benchmark
start = time.perf_counter()
for _ in range(100):
    infer_request.infer({input_layer: input_data})
elapsed = (time.perf_counter() - start) * 1000 / 100
print(f"Avg latency (CPU): {elapsed:.2f} ms | FPS: {1000/elapsed:.1f}")
```

### OpenVINO INT8 Quantization (Post-Training)

```python
from openvino.runtime import Core
import nncf  # Neural Network Compression Framework

# NNCF provides PTQ for OpenVINO models
from nncf import Dataset, quantize

# Load FP32 OpenVINO model
core = Core()
ov_model = core.read_model("resnet50.xml")

# Create calibration dataset
def transform_fn(data_item):
    images, _ = data_item
    return images.numpy()

calibration_dataset = nncf.Dataset(val_loader, transform_fn)

# Quantize
quantized_model = quantize(
    ov_model,
    calibration_dataset,
    preset=nncf.QuantizationPreset.PERFORMANCE,  # or MIXED for accuracy
)

# Save quantized model
from openvino.runtime import serialize
serialize(quantized_model, "resnet50_int8.xml")

# Compare performance
compiled_fp32 = core.compile_model(ov_model, "CPU")
compiled_int8 = core.compile_model(quantized_model, "CPU")
# INT8 is typically 1.5-2x faster on CPU
```

### VPU Deployment (Intel Neural Compute Stick 2)

```python
# Connect NCS2 via USB, then:
compiled_vpu = ie.compile_model(model, device_name="MYRIAD")
infer_request = compiled_vpu.create_infer_request()

# Inference is the same — just slower than GPU but USB-powered
results = infer_request.infer({input_layer: input_data})
```

---

## Hailo — The Emerging NPU Standard

**Hailo** is an Israeli AI chip company whose chips are increasingly common in:
- Automotive (Hailo-8 and Hailo-8L)
- Raspberry Pi 5 (official Hailo AI HAT+ with Hailo-8L)
- Industrial edge AI

### Why Hailo Matters

The Hailo-8 delivers 26 TOPS at 2.5W. This is:
- More efficient than Jetson Nano (4 TOPS at 10W)
- More power efficient than Jetson Xavier NX (21 TOPS at 15W)
- Designed exclusively for inference (not training)

### Hailo Deployment Pipeline

```
PyTorch → ONNX → Hailo Dataflow Compiler (HDF) → HEF (Hailo Executable Format)
                                                          ↓
                                               HailoRT Python API
```

```python
# Step 1: Export ONNX (standard, file 08)
# Step 2: Use Hailo Dataflow Compiler (offline tool) to create .hef

# Step 3: Deploy with HailoRT
from hailo_platform import (
    HEF, VDevice, HailoStreamInterface, InferVStreams, ConfigureParams
)
import numpy as np

# Load HEF
hef = HEF("yolov5s_hailo8.hef")
target = VDevice()

# Configure
configure_params = ConfigureParams.create_from_hef(
    hef, interface=HailoStreamInterface.PCIe
)
network_groups = target.configure(hef, configure_params)
network_group = network_groups[0]

# Create input/output streams
input_vstreams_params  = InputVStreamParams.make(network_group)
output_vstreams_params = OutputVStreamParams.make(network_group)

with InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as pipeline:
    input_data = {
        "input_layer": np.random.randn(1, 3, 640, 640).astype(np.float32)
    }
    with network_group.activate():
        output = pipeline.infer(input_data)
        detections = output["output_layer"]
        print(f"Detections shape: {detections.shape}")
```

### Hailo-8 vs Hailo-8L

| Model | TOPS | Watt | Target |
|-------|------|------|--------|
| Hailo-8 | 26 | 2.5W | Automotive |
| Hailo-8L | 13 | 1W | Raspberry Pi, drones |
| Hailo-15 | 40 | 4W | Cameras, dashcam |

### Raspberry Pi 5 + Hailo-8L Setup

```bash
# Install HailoRT on Raspberry Pi 5
sudo apt install hailo-all

# Verify
hailortcli fw-control identify

# Run a demo
hailortcli run yolov5s.hef
```

---

## Putting It All Together: Full Production Stack

```
[TRAINING CLUSTER]
  ├── Train model in PyTorch (FP32 or mixed precision)
  ├── Run model scorecard
  └── Apply optimization (prune/quantize/distill)
            ↓
[EXPORT & VALIDATE]
  ├── Export to ONNX
  ├── Simplify ONNX graph
  └── Validate PyTorch == ONNX outputs
            ↓
[TARGET HARDWARE]
  ├── NVIDIA Jetson → TensorRT engine + calibrate → C++ runtime
  ├── Intel CPU/VPU → OpenVINO IR + NNCF quantize → OpenVINO runtime
  ├── Hailo NPU → Hailo Dataflow Compiler → HEF → HailoRT
  └── Raspberry Pi (no accelerator) → ONNX Runtime INT8 (ARM/qnnpack)
            ↓
[PRODUCTION MONITORING]
  ├── Log per-model latency and FPS
  ├── Alert on accuracy drift
  └── Re-calibrate periodically as data distribution shifts
```

---

## Key Takeaways

1. **Autoware** shows the gold standard: ONNX → TRT → C++ ROS2 nodes
2. **Build engines on target hardware** — not on your desktop
3. **CUDA stream-based multi-model inference** is how real AV stacks handle 10+ models
4. **OpenVINO** is the go-to for CPU and Intel VPU deployment
5. **Hailo** is the fastest-growing NPU platform — especially with Raspberry Pi 5 support
6. Always monitor production — accuracy drifts as data distribution changes
7. The production cycle: train → optimize → export → validate → deploy → monitor

---

## Recommended Reading and Resources

- **Autoware source code:** `github.com/autowarefoundation/autoware.universe` — browse `perception/` directory
- **TensorRT documentation:** developer.nvidia.com/tensorrt
- **ONNX operator spec:** onnx.ai/onnx/operators/
- **OpenVINO docs:** docs.openvino.ai
- **Hailo developer zone:** hailo.ai/developer-zone/
- **HuggingFace Optimum:** github.com/huggingface/optimum (ONNX Runtime + TRT integrations)

---

## Final Practice Project: End-to-End Deployment

Build a complete deployment pipeline for a YOLO object detector:

1. **Export** YOLOv8n to ONNX (use ultralytics: `model.export(format='onnx')`)
2. **Validate** ONNX outputs match PyTorch (use validate_onnx_export)
3. **Simplify** with onnxsim
4. **Build TRT engines:**
   - FP32 engine
   - FP16 engine
   - INT8 engine (with calibrator using COCO val2017 images)
5. **Benchmark** all three: latency, FPS, model size
6. **Evaluate accuracy**: run COCO mAP on each engine
7. **Build OpenVINO IR** and benchmark on CPU
8. **Final report:** table showing all configs with speed, size, accuracy tradeoff
