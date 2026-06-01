# 09 — TensorRT Deployment
## 4–6× Faster: NVIDIA's Inference Optimizer

> Learn to execute CUDA streams, build inference engines,  
> deploy models 4× faster (FP16) and 6× faster (INT8 calibrated).

---

## What Is TensorRT?

**TensorRT** is NVIDIA's SDK for high-performance deep learning inference. It takes your model and applies a suite of hardware-specific optimizations:

1. **Layer fusion** — merges Conv+BN+ReLU into one CUDA kernel (fewer kernel launches)
2. **Precision calibration** — INT8/FP16 quantization with hardware-aware tuning
3. **Kernel auto-tuning** — benchmarks multiple CUDA implementations, picks the fastest for your specific GPU
4. **Memory optimization** — reuses activation memory across layers
5. **Graph optimization** — removes redundant operations

**Speedup over vanilla PyTorch (typical):**
- FP32 → TRT FP32: 1.5-2×
- FP32 → TRT FP16: 3-4×
- FP32 → TRT INT8: 4-6×

---

## TensorRT Workflow

```
PyTorch Model
     ↓
ONNX (file 08)
     ↓
TensorRT Builder
     ↓
TensorRT Engine (.engine)  ← GPU-specific, non-portable
     ↓
TensorRT Runtime
     ↓
Inference (C++ or Python)
```

**Important:** A `.engine` file is tied to a specific GPU architecture. You can't run a Jetson Orin engine on a desktop RTX. You must rebuild on each target hardware.

---

## Installation

```bash
# On Jetson devices: TensorRT comes pre-installed with JetPack
# On desktop: install via pip (nightly or from NVIDIA)
pip install tensorrt
pip install pycuda
pip install cuda-python  # newer alternative to pycuda

# Verify
python -c "import tensorrt as trt; print(trt.__version__)"
```

---

## Method 1: ONNX → TensorRT via Python API

### Building the Engine

```python
import tensorrt as trt
import numpy as np
import os

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine_from_onnx(onnx_path, engine_path,
                            precision='fp16',
                            max_batch_size=1,
                            max_workspace_gb=4):
    """
    Build a TensorRT engine from an ONNX model.
    precision: 'fp32', 'fp16', or 'int8'
    """
    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        # ── Builder Config ────────────────────────────────────────────────
        config = builder.create_builder_config()

        # Workspace memory (larger = more optimization options found)
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            max_workspace_gb * 1024**3
        )

        # ── Precision ─────────────────────────────────────────────────────
        if precision == 'fp16':
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                print("FP16 mode enabled")
            else:
                print("WARNING: FP16 not supported on this GPU, using FP32")

        elif precision == 'int8':
            config.set_flag(trt.BuilderFlag.INT8)
            # INT8 requires a calibrator (see file 10)
            # config.int8_calibrator = MyCalibrator(...)

        # ── Parse ONNX ────────────────────────────────────────────────────
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(f"ONNX parse error: {parser.get_error(error)}")
                raise RuntimeError("Failed to parse ONNX model")
        print(f"ONNX parsed: {network.num_layers} layers")

        # ── Build Engine ──────────────────────────────────────────────────
        print("Building TensorRT engine (this may take several minutes)...")
        serialized_engine = builder.build_serialized_network(network, config)

        if serialized_engine is None:
            raise RuntimeError("Failed to build TensorRT engine")

        # ── Save Engine ───────────────────────────────────────────────────
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)

        print(f"Engine saved: {engine_path}")
        print(f"Engine size:  {os.path.getsize(engine_path) / 1e6:.1f} MB")

# Build FP16 engine
build_engine_from_onnx(
    onnx_path='resnet50_simplified.onnx',
    engine_path='resnet50_fp16.engine',
    precision='fp16'
)
```

### Loading and Running the Engine

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit   # Automatically initializes CUDA
import numpy as np
import time

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class TRTInferenceEngine:
    """
    TensorRT inference engine wrapper.
    Handles memory allocation, transfers, and inference.
    """

    def __init__(self, engine_path):
        self.engine_path = engine_path
        self._load_engine()
        self._allocate_buffers()

    def _load_engine(self):
        with open(self.engine_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        print(f"Engine loaded: {self.engine_path}")

    def _allocate_buffers(self):
        """Allocate pinned host memory and device memory for all I/O tensors."""
        self.inputs  = []
        self.outputs = []
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape))

            # Pinned (page-locked) host memory for fast DMA transfers
            host_mem = cuda.pagelocked_empty(size, dtype)
            # Device memory
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append({'host': host_mem, 'device': device_mem,
                                    'name': name, 'shape': shape})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem,
                                     'name': name, 'shape': shape})

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run inference on a single input.
        input_data: numpy array, shape matching engine input
        """
        # Copy input data to pinned memory → GPU
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod(self.inputs[0]['device'], self.inputs[0]['host'])

        # Set tensor addresses
        for inp in self.inputs:
            self.context.set_tensor_address(inp['name'], inp['device'])
        for out in self.outputs:
            self.context.set_tensor_address(out['name'], out['device'])

        # Execute
        self.context.execute_async_v3(stream_handle=0)  # stream=0 (default)

        # Copy output from GPU → pinned memory → numpy
        cuda.memcpy_dtoh(self.outputs[0]['host'], self.outputs[0]['device'])

        return self.outputs[0]['host'].reshape(self.outputs[0]['shape'])

    def benchmark(self, input_shape, warmup=50, runs=500):
        dummy = np.random.randn(*input_shape).astype(np.float32)

        # Warmup
        for _ in range(warmup):
            self.infer(dummy)

        start = time.perf_counter()
        for _ in range(runs):
            self.infer(dummy)
        elapsed = time.perf_counter() - start

        avg_ms = elapsed / runs * 1000
        fps = 1000 / avg_ms
        print(f"TRT Inference — {avg_ms:.2f} ms | {fps:.1f} FPS")
        return avg_ms, fps

# Usage
engine = TRTInferenceEngine('resnet50_fp16.engine')
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
output = engine.infer(input_data)
print(f"Output shape: {output.shape}")
engine.benchmark(input_shape=(1, 3, 224, 224))
```

---

## CUDA Streams — Parallel Execution

**Default behavior:** One inference blocks the next (sequential).  
**With CUDA streams:** Multiple inferences can run concurrently.

This is how production AV systems run 10+ models without multiplying latency:

```python
import pycuda.driver as cuda
import tensorrt as trt
import numpy as np

class TRTStreamedEngine:
    """
    TensorRT engine with CUDA stream support for async execution.
    """

    def __init__(self, engine_path):
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        # Create CUDA stream
        self.stream = cuda.Stream()
        self._allocate_buffers()

    def _allocate_buffers(self):
        self.host_inputs  = []
        self.host_outputs = []
        self.device_inputs  = []
        self.device_outputs = []
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            name  = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size  = int(np.prod(shape))

            host_mem   = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.host_inputs.append(host_mem)
                self.device_inputs.append(device_mem)
            else:
                self.host_outputs.append(host_mem)
                self.device_outputs.append(device_mem)

    def infer_async(self, input_data: np.ndarray):
        """Non-blocking async inference. Call synchronize() when you need results."""
        np.copyto(self.host_inputs[0], input_data.ravel())

        # Async H2D transfer
        cuda.memcpy_htod_async(self.device_inputs[0],
                                self.host_inputs[0],
                                self.stream)

        # Set tensor addresses
        for i, name in enumerate([self.engine.get_tensor_name(j)
                                   for j in range(self.engine.num_io_tensors)]):
            self.context.set_tensor_address(name, self.bindings[i])

        # Async execute on stream
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # Async D2H transfer
        cuda.memcpy_dtoh_async(self.host_outputs[0],
                                self.device_outputs[0],
                                self.stream)

    def synchronize(self):
        """Wait for stream to finish, then return output."""
        self.stream.synchronize()
        return self.host_outputs[0].copy()

# Running two models in parallel via streams
engine1 = TRTStreamedEngine('detector.engine')
engine2 = TRTStreamedEngine('segmentor.engine')

frame = np.random.randn(1, 3, 640, 640).astype(np.float32)

# Both start immediately — overlap execution
engine1.infer_async(frame)
engine2.infer_async(frame)

# Wait for both to finish
det_output = engine1.synchronize()
seg_output = engine2.synchronize()

# With no streams:    time = t1 + t2
# With streams:       time = max(t1, t2)  ← much faster
```

---

## Dynamic Shapes in TensorRT

For models that need variable input sizes (e.g., different image resolutions):

```python
def build_engine_dynamic(onnx_path, engine_path, precision='fp16'):
    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)
        if precision == 'fp16':
            config.set_flag(trt.BuilderFlag.FP16)

        with open(onnx_path, 'rb') as f:
            parser.parse(f.read())

        # ── Define optimization profile for dynamic shapes ─────────────────
        profile = builder.create_optimization_profile()
        profile.set_shape(
            'input',
            min=(1, 3, 320, 320),   # minimum input size
            opt=(1, 3, 640, 640),   # optimal (used for calibration)
            max=(4, 3, 1280, 1280)  # maximum input size
        )
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        with open(engine_path, 'wb') as f:
            f.write(serialized)
        print("Dynamic engine built")

# At inference time, set the shape dynamically:
# context.set_input_shape('input', (1, 3, 480, 640))
```

---

## Using trtexec (Command-Line Tool)

NVIDIA provides `trtexec` — a standalone tool for building and benchmarking engines:

```bash
# Build FP16 engine from ONNX
trtexec \
    --onnx=resnet50.onnx \
    --saveEngine=resnet50_fp16.engine \
    --fp16 \
    --workspace=4096 \
    --verbose

# Build INT8 engine with calibration
trtexec \
    --onnx=resnet50.onnx \
    --saveEngine=resnet50_int8.engine \
    --int8 \
    --calib=calibration_cache.cache \
    --workspace=4096

# Benchmark an existing engine
trtexec \
    --loadEngine=resnet50_fp16.engine \
    --iterations=500 \
    --warmUp=50 \
    --avgRuns=100

# Dynamic shapes
trtexec \
    --onnx=model.onnx \
    --saveEngine=model_dynamic.engine \
    --fp16 \
    --minShapes=input:1x3x320x320 \
    --optShapes=input:1x3x640x640 \
    --maxShapes=input:4x3x1280x1280
```

---

## TensorRT in C++

```cpp
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>

// Logger
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity != Severity::kINFO)
            std::cout << "[TRT] " << msg << std::endl;
    }
};

// Load engine from file
nvinfer1::ICudaEngine* loadEngine(const std::string& path, Logger& logger) {
    std::ifstream file(path, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    return runtime->deserializeCudaEngine(data.data(), data.size());
}

// Run inference
void runInference(nvinfer1::ICudaEngine* engine,
                  float* input, float* output,
                  int input_size, int output_size) {
    nvinfer1::IExecutionContext* context = engine->createExecutionContext();

    void* device_input;
    void* device_output;
    cudaMalloc(&device_input,  input_size  * sizeof(float));
    cudaMalloc(&device_output, output_size * sizeof(float));

    cudaMemcpy(device_input, input, input_size * sizeof(float),
               cudaMemcpyHostToDevice);

    void* bindings[] = {device_input, device_output};

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);

    cudaMemcpy(output, device_output, output_size * sizeof(float),
               cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);
    cudaStreamDestroy(stream);
    context->destroy();
}
```

---

## Speedup Summary

| Configuration | Typical FPS (ResNet-50, RTX 3080) | vs FP32 |
|--------------|----------------------------------|---------|
| PyTorch FP32 | ~350 FPS | 1× |
| TRT FP32 | ~500 FPS | 1.4× |
| TRT FP16 | ~1200 FPS | 3.4× |
| TRT INT8 (calibrated) | ~1800 FPS | 5.1× |

---

## Key Takeaways

1. TensorRT builds a **device-specific engine** — must rebuild for each GPU model
2. **FP16** is the sweet spot: 3-4× speedup with minimal accuracy loss
3. **INT8** gives 4-6× but requires calibration (file 10)
4. **Layer fusion** is TensorRT's biggest win — fewer kernel launches
5. **CUDA streams** enable parallel model execution — critical for multi-model AV stacks
6. Always use `pinned (page-locked) memory` for host-device transfers
7. Use `trtexec` for quick benchmarking before writing inference code

---

## Practice

1. Export ResNet-50 to ONNX (file 08), then build FP16 TRT engine
2. Benchmark PyTorch FP32 vs TRT FP16 vs TRT INT8 — log speedup
3. Build two engines (detector + segmentor), run them with CUDA streams and compare serial vs parallel latency
4. Build a dynamic-shape engine and test with 3 different input resolutions
