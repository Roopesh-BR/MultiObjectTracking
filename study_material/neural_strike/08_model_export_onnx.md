# 08 — Model Export & ONNX
## How Self-Driving Car Companies Actually Save Models (Not .pth)

> Most engineers save .pth files after training. This is the WRONG way.  
> The 3-step flow companies like Neolix implement in production.

---

## Why `.pth` Is Wrong for Production

A `.pth` file stores PyTorch-specific weight tensors. To use them:
- You need PyTorch installed
- You need the exact model class definition in Python
- You cannot run it in C++ without extra PyTorch C++ bindings
- You cannot send it to TensorRT, OpenVINO, or CoreML without an intermediate format

**Production reality:** Your inference runtime (C++ on a car, TensorRT on a Jetson) doesn't speak PyTorch.

---

## The Export Ecosystem

```
PyTorch (.pth)
    │
    ├── TorchScript (.pt)       → Run PyTorch in C++ (libtorch)
    │                            → Intermediate for TensorRT
    │
    ├── ONNX (.onnx)            → Universal format → runs anywhere
    │       │
    │       ├── TensorRT (.engine)   → NVIDIA GPU (fastest)
    │       ├── OpenVINO (.xml/.bin) → Intel CPU/VPU
    │       ├── ONNX Runtime         → CPU/GPU (cross-platform)
    │       ├── TFLite (.tflite)     → Mobile/Edge
    │       └── CoreML (.mlmodel)    → Apple devices
    │
    └── TorchDynamo/torch.compile  → Dynamic graph optimization (newer)
```

**ONNX is the universal intermediate format.** Most production pipelines go:
```
PyTorch → ONNX → [target runtime]
```

---

## What Is ONNX?

**ONNX** = Open Neural Network Exchange

An open format for representing neural networks as a computation graph.

- Defines a common set of operators (Conv, ReLU, BatchNorm, etc.)
- Stores the graph structure and weights in a `.onnx` file (protobuf)
- Supported by: Microsoft, Facebook, Amazon, NVIDIA, Intel, and others

The graph is **static** — no Python, no dynamic control flow (mostly), just nodes and edges.

---

## The 3-Step Production Export Flow

```
Step 1: Train & validate in PyTorch (you're here already)
Step 2: Export to ONNX and validate
Step 3: Convert ONNX to target runtime (TensorRT / OpenVINO / ONNX Runtime)
```

### Step 1: Prepare Your Model

```python
import torch
import torch.nn as nn
from torchvision.models import resnet50

model = resnet50(pretrained=True)
model.eval()  # CRITICAL: set to eval before export
              # Eval mode: BN uses running stats, dropout disabled

# Always test a forward pass before export
dummy_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    output = model(dummy_input)
print(f"Model output shape: {output.shape}")
```

### Step 2: Export to ONNX

```python
import torch
import torch.onnx

def export_to_onnx(model, save_path, input_shape=(1, 3, 224, 224),
                   dynamic_batch=False):
    """
    Export PyTorch model to ONNX format.

    dynamic_batch: if True, batch size can change at inference time
    """
    model.eval()
    dummy_input = torch.randn(*input_shape)

    # Define dynamic axes (allows variable-size inputs)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }

    torch.onnx.export(
        model,
        dummy_input,
        save_path,

        # Operator set version (14+ is recommended)
        opset_version=17,

        # Input/output names for easier debugging
        input_names=['input'],
        output_names=['output'],

        # Dynamic axes if needed
        dynamic_axes=dynamic_axes,

        # Export with gradient info? Usually False for inference
        export_params=True,
        training=torch.onnx.TrainingMode.EVAL,

        # Verbose for debugging
        verbose=False,
    )
    print(f"Model exported to {save_path}")

# Usage
export_to_onnx(model, 'resnet50.onnx')
```

### Step 3: Validate the ONNX Export

**CRITICAL:** Always validate that ONNX output matches PyTorch output.

```python
import numpy as np
import onnx
import onnxruntime as ort

def validate_onnx_export(pytorch_model, onnx_path, input_shape=(1, 3, 224, 224),
                          tolerance=1e-4):
    """
    Verify ONNX model produces same output as PyTorch model.
    """
    # 1. Check ONNX model is valid
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model structure: valid")

    # 2. Run PyTorch inference
    test_input = torch.randn(*input_shape)
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_out = pytorch_model(test_input).numpy()

    # 3. Run ONNX Runtime inference
    ort_session = ort.InferenceSession(onnx_path,
                                        providers=['CPUExecutionProvider'])
    ort_out = ort_session.run(None, {'input': test_input.numpy()})[0]

    # 4. Compare
    max_diff = np.abs(pytorch_out - ort_out).max()
    mean_diff = np.abs(pytorch_out - ort_out).mean()

    print(f"Max absolute difference:  {max_diff:.6f}")
    print(f"Mean absolute difference: {mean_diff:.6f}")

    if max_diff < tolerance:
        print(f"✓ ONNX export validated (diff < {tolerance})")
    else:
        print(f"✗ WARNING: Large numerical difference! Check your export settings.")

    return max_diff < tolerance

validate_onnx_export(model, 'resnet50.onnx')
```

---

## Inspecting ONNX Graphs

```python
import onnx

model = onnx.load('resnet50.onnx')

# Print basic info
print(f"IR version:    {model.ir_version}")
print(f"Opset version: {model.opset_import[0].version}")
print(f"Input name:    {model.graph.input[0].name}")
print(f"Output name:   {model.graph.output[0].name}")

# Count operations
op_counts = {}
for node in model.graph.node:
    op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
print("\nOperator counts:")
for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
    print(f"  {op:20s}: {count}")
```

**Using Netron** (visual ONNX inspector):
```bash
pip install netron
netron resnet50.onnx
# Opens in browser — interactive graph visualization
```

---

## Exporting Different Model Types

### Object Detection (YOLO)

```python
# YOLOv5 has its own export script
# git clone https://github.com/ultralytics/yolov5
# python export.py --weights yolov5s.pt --include onnx --opset 17

# Or manually for YOLOv8/YOLO-World:
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', opset=17, simplify=True)
```

### Segmentation Model

```python
import segmentation_models_pytorch as smp

seg_model = smp.Unet(
    encoder_name="efficientnet-b3",
    in_channels=3,
    classes=21
)
seg_model.eval()

dummy = torch.randn(1, 3, 512, 512)
torch.onnx.export(
    seg_model,
    dummy,
    'unet_efficientb3.onnx',
    opset_version=17,
    input_names=['input'],
    output_names=['segmentation_mask'],
    dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                  'segmentation_mask': {0: 'batch', 2: 'height', 3: 'width'}}
)
```

### Model With Custom Ops

Sometimes PyTorch operations don't have ONNX equivalents. Handle with a custom symbolic:
```python
# Register custom ONNX op for a custom PyTorch op
@torch.onnx.symbolic_helper.parse_args('v', 'i')
def symbolic_custom_op(g, input, some_param):
    return g.op("CustomOp", input, some_param_i=some_param)

torch.onnx.register_custom_op_symbolic('my_module::custom_op', symbolic_custom_op, 17)
```

---

## ONNX Simplification

Raw ONNX exports often have unnecessary operations (redundant reshapes, shape inference ops). Simplify for smaller, faster models:

```bash
pip install onnxsim
python -m onnxsim resnet50.onnx resnet50_simplified.onnx
```

```python
import onnx
from onnxsim import simplify

model = onnx.load('resnet50.onnx')
model_simplified, check = simplify(model)
assert check, "Simplified ONNX model could not be validated"
onnx.save(model_simplified, 'resnet50_simplified.onnx')
print("Simplified successfully")
```

Always simplify before passing to TensorRT — it improves the engine compilation speed and final performance.

---

## TorchScript — The C++ Alternative

TorchScript compiles PyTorch models to a serialized format runnable in C++ (libtorch).

**Two modes:**
1. **Tracing** — record operations on a sample input
2. **Scripting** — compile Python code directly (handles dynamic control flow)

```python
import torch

model = resnet50(pretrained=True).eval()
dummy = torch.randn(1, 3, 224, 224)

# Mode 1: Tracing (simpler, works for most CNNs)
traced_model = torch.jit.trace(model, dummy)
traced_model.save('resnet50_traced.pt')

# Mode 2: Scripting (for models with if/for/dynamic logic)
@torch.jit.script
def custom_forward(x: torch.Tensor) -> torch.Tensor:
    if x.mean() > 0:
        return x * 2
    return x

scripted_model = torch.jit.script(model)
scripted_model.save('resnet50_scripted.pt')

# Load and use in Python
loaded = torch.jit.load('resnet50_traced.pt')
output = loaded(dummy)

# Load in C++ (inference side):
# auto module = torch::jit::load("resnet50_traced.pt");
# auto output = module.forward({input}).toTensor();
```

---

## The Neolix 3-Step Deployment Flow

Based on how real AV companies deploy (Neolix pattern):

```
1. TRAIN
   - Train in PyTorch on cloud GPU cluster
   - Validate FP32 accuracy on full validation set
   - Run model scorecard (file 01)

2. OPTIMIZE
   - Apply PTQ or QAT (file 06)
   - Apply pruning if needed (file 05)
   - Run scorecard again — verify accuracy maintained

3. EXPORT & VALIDATE
   - Export to ONNX (this file)
   - Simplify ONNX graph
   - Validate ONNX output matches PyTorch output (tolerance < 1e-4)
   - Convert ONNX → TensorRT engine (file 09)
   - Validate TensorRT output matches ONNX output
   - Final accuracy + speed benchmark on target hardware
```

Validate at **every step**. A bug in the export silently breaks your model.

---

## Common Export Gotchas

| Issue | Cause | Fix |
|-------|-------|-----|
| Output mismatch | Model in train mode | Always `model.eval()` before export |
| Dynamic shapes fail | Fixed-shape export | Use `dynamic_axes` parameter |
| Custom op error | Op not in ONNX spec | Decompose into standard ops or register custom symbolic |
| Large file | Training artifacts in weights | Strip optimizer state before exporting |
| NaN outputs | Quantization overflow | Check input normalization, use calibration |

---

## ONNX Runtime Inference

```python
import onnxruntime as ort
import numpy as np

# Create session
session = ort.InferenceSession(
    'resnet50_simplified.onnx',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']  # GPU preferred
)

# Print available providers
print("Available providers:", ort.get_available_providers())
print("Using providers:", session.get_providers())

# Run inference
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
outputs = session.run(None, {'input': input_data})
print(f"Output shape: {outputs[0].shape}")

# Batch inference
batch_data = np.random.randn(8, 3, 224, 224).astype(np.float32)
outputs = session.run(None, {'input': batch_data})
```

---

## Key Takeaways

1. `.pth` is for **research and checkpointing** — not for production deployment
2. **ONNX** is the universal intermediate format — export once, run anywhere
3. **Always validate**: PyTorch output == ONNX output (max diff < 1e-4)
4. **Always simplify** the ONNX graph before passing to TensorRT
5. Use `dynamic_axes` for models that need to handle variable batch sizes or resolutions
6. The **3-step flow**: train → optimize → export+validate

---

## Practice Exercises

1. Export ResNet-50 to ONNX with opset 17
2. Validate the export (run `validate_onnx_export`)
3. Open the model in Netron and identify the first Conv2d node
4. Apply onnxsim and compare file sizes before/after simplification
5. Export with `dynamic_axes` for batch, then run ONNX Runtime with batch sizes 1, 4, and 16
6. Export a segmentation model (UNet) and validate pixel-level predictions match
