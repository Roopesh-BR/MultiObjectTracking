# 10 — Neural Calibration
## Keeping Accuracy After Compression

> Every time you 2× your model, you slightly decrease its accuracy.  
> Pros use calibrators to reduce the error.

---

## Why Calibration Is Needed

When you quantize a model to INT8, you need to decide:
- What float range maps to [-128, 127]?
- If you choose a range that's too narrow: **clipping** — values outside are clipped, losing information
- If you choose a range that's too wide: **poor resolution** — the 256 integer steps are spread thin

**Calibration** answers: "For this specific model on this specific data distribution, what is the optimal float-to-int mapping?"

It does this by running a sample dataset through the model and observing the actual distribution of activations.

---

## The Clipping vs Resolution Tradeoff

```
Float range: [-10.0, 10.0]
INT8 range: -128 to 127 (256 steps)
Scale = 20.0 / 255 ≈ 0.078

But if 99.9% of your activation values are in [-2.0, 2.0]:
- Most INT8 steps map to empty space (-10 to -2 and 2 to 10)
- Only 51/256 steps actually get used
- Resolution in the [-2, 2] range is terrible
```

**Good calibration:** Find the range that captures the data well with minimal clipping.

---

## Calibration Algorithms

### 1. MinMax Calibration

Simply use the observed min/max of activations.

```python
class MinMaxCalibrator:
    def __init__(self):
        self.min_val = float('inf')
        self.max_val = float('-inf')

    def observe(self, tensor):
        self.min_val = min(self.min_val, tensor.min().item())
        self.max_val = max(self.max_val, tensor.max().item())

    def compute_range(self):
        return self.min_val, self.max_val
```

**Problem:** Sensitive to outliers. A single activation value of 100 when 99.9% are in [-2, 2] wastes the entire scale.

### 2. Percentile / Histogram Calibration

Collect a histogram of activations, then choose a percentile (e.g., 99.9%) as the clipping range.

```python
import numpy as np

class PercentileCalibrator:
    def __init__(self, percentile=99.9):
        self.percentile = percentile
        self.data = []

    def observe(self, tensor):
        self.data.extend(tensor.abs().flatten().tolist())

    def compute_range(self):
        arr = np.array(self.data)
        clip_val = np.percentile(arr, self.percentile)
        return -clip_val, clip_val

calib = PercentileCalibrator(percentile=99.9)
```

**Trade-off:** Some clipping but much better resolution for the common case.

### 3. Entropy / KL Divergence Calibration

This is TensorRT's default and the most accurate method.

**Idea:** Find the threshold T that minimizes the information loss (KL divergence) between:
- The true float distribution P
- The quantized INT8 distribution Q(T) — which depends on the threshold T

```python
import numpy as np
from scipy.stats import entropy

def kl_calibration(histogram, num_bins, num_quantization_levels=256):
    """
    Find optimal calibration threshold via KL divergence minimization.
    histogram: array of activation frequencies
    """
    best_threshold = None
    best_kl = float('inf')

    # Try all possible thresholds
    for i in range(num_quantization_levels, len(histogram)):
        # Clip histogram at threshold i
        reference = histogram[:i].copy()
        reference[i-1] += histogram[i:].sum()  # accumulate clipped mass

        # Quantize the reference to num_quantization_levels bins
        quantized = np.zeros(i)
        bins_per_level = i / num_quantization_levels
        for j in range(num_quantization_levels):
            start = int(j * bins_per_level)
            end = int((j + 1) * bins_per_level)
            quantized[start:end] = reference[start:end].sum() / (end - start + 1e-10)

        # Normalize both distributions
        reference = reference / (reference.sum() + 1e-10)
        quantized  = quantized  / (quantized.sum()  + 1e-10)

        # KL divergence (lower is better)
        kl = entropy(reference + 1e-10, quantized + 1e-10)

        if kl < best_kl:
            best_kl = kl
            best_threshold = i

    return best_threshold
```

**TensorRT uses this algorithm internally** — this is why TRT INT8 often outperforms PyTorch INT8 with the same model.

---

## TensorRT INT8 Calibration

TensorRT requires a **calibration dataset** — a small, representative subset of your data (100–1000 samples).

### Step 1: Create a Calibrator

```python
import tensorrt as trt
import pycuda.driver as cuda
import numpy as np
import os

class ImageCalibrator(trt.IInt8EntropyCalibrator2):
    """
    INT8 calibrator for image classification/detection models.
    Uses KL-divergence-based entropy minimization (TRT default).
    """

    def __init__(self, calibration_data, cache_file='calibration.cache',
                 batch_size=8):
        """
        calibration_data: list of numpy arrays, each shape (H, W, 3) or (3, H, W)
        cache_file: save calibration results to avoid rerunning
        """
        super().__init__()
        self.calibration_data = calibration_data
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_index = 0

        # Allocate device memory for one batch
        # Assuming NCHW input: (batch, 3, H, W)
        sample = calibration_data[0]
        if len(sample.shape) == 3:  # (C, H, W)
            H, W = sample.shape[1], sample.shape[2]
        else:
            H, W = sample.shape[0], sample.shape[1]

        self.device_input = cuda.mem_alloc(
            batch_size * 3 * H * W * 4  # float32 = 4 bytes
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        """Called by TensorRT to get the next calibration batch."""
        if self.current_index >= len(self.calibration_data):
            return None  # Calibration done

        # Get next batch
        end = min(self.current_index + self.batch_size,
                  len(self.calibration_data))
        batch = self.calibration_data[self.current_index:end]

        # Pad if last batch is smaller
        if len(batch) < self.batch_size:
            batch = batch + [batch[-1]] * (self.batch_size - len(batch))

        # Stack and normalize
        batch_array = np.stack(batch, axis=0).astype(np.float32)

        # Normalize (ImageNet mean/std)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        batch_array = (batch_array / 255.0 - mean) / std

        cuda.memcpy_htod(self.device_input, batch_array.ravel())
        self.current_index += self.batch_size

        print(f"Calibration batch {self.current_index}/{len(self.calibration_data)}")
        return [self.device_input]

    def read_calibration_cache(self):
        """Load cache if it exists (skip re-calibration)."""
        if os.path.exists(self.cache_file):
            print(f"Loading calibration cache: {self.cache_file}")
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        """Save calibration results for future use."""
        with open(self.cache_file, 'wb') as f:
            f.write(cache)
        print(f"Calibration cache saved: {self.cache_file}")
```

### Step 2: Load Calibration Data

```python
from torchvision.datasets import ImageNet
from torchvision import transforms
from PIL import Image
import glob

def load_calibration_data(data_dir, num_samples=500, img_size=224):
    """Load representative calibration images as numpy arrays."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])

    images = []
    for img_path in glob.glob(f"{data_dir}/**/*.jpg", recursive=True)[:num_samples]:
        img = Image.open(img_path).convert('RGB')
        tensor = transform(img)
        images.append(tensor.numpy())  # (3, H, W)

    print(f"Loaded {len(images)} calibration images")
    return images
```

### Step 3: Build INT8 Engine with Calibrator

```python
import tensorrt as trt

def build_int8_engine(onnx_path, engine_path, calibration_data,
                      cache_file='calibration.cache'):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    calibrator = ImageCalibrator(
        calibration_data=calibration_data,
        cache_file=cache_file,
        batch_size=8
    )

    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)

        # Enable INT8 mode
        config.set_flag(trt.BuilderFlag.INT8)
        # Also enable FP16 as fallback for layers TRT can't do in INT8
        config.set_flag(trt.BuilderFlag.FP16)

        # Attach calibrator
        config.int8_calibrator = calibrator

        with open(onnx_path, 'rb') as f:
            parser.parse(f.read())

        print("Building INT8 engine (calibration running)...")
        serialized = builder.build_serialized_network(network, config)

        with open(engine_path, 'wb') as f:
            f.write(serialized)
        print(f"INT8 engine saved: {engine_path}")

# Usage
calib_data = load_calibration_data('./imagenet_val', num_samples=500)
build_int8_engine(
    onnx_path='resnet50_simplified.onnx',
    engine_path='resnet50_int8.engine',
    calibration_data=calib_data
)
```

---

## Per-Layer vs Per-Tensor Calibration

```python
# In PyTorch quantization, per-channel is more accurate for weights
# For TensorRT, you can control per-layer precision

# Set specific layers to run in FP32 (for sensitive layers)
def set_layer_precision(network, sensitive_layers, precision=trt.DataType.FLOAT):
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in sensitive_layers:
            layer.precision = precision
            layer.set_output_type(0, precision)
            print(f"Layer {layer.name}: forced to FP32")
```

---

## Measuring Accuracy After Quantization

```python
import torch
import numpy as np
from sklearn.metrics import accuracy_score

def measure_accuracy_onnx(ort_session, dataloader, top_k=1):
    """Measure top-k accuracy of ONNX model."""
    all_preds = []
    all_labels = []

    for images, labels in dataloader:
        images_np = images.numpy().astype(np.float32)
        output = ort_session.run(None, {'input': images_np})[0]

        if top_k == 1:
            preds = output.argmax(axis=1)
        else:
            preds = output.argsort(axis=1)[:, -top_k:]

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    if top_k == 1:
        acc = accuracy_score(all_labels, all_preds)
    else:
        acc = sum(l in p for l, p in zip(all_labels, all_preds)) / len(all_labels)

    print(f"Top-{top_k} Accuracy: {acc*100:.2f}%")
    return acc

# Compare FP32 vs INT8 accuracy
import onnxruntime as ort

fp32_session = ort.InferenceSession('resnet50.onnx')
# TRT INT8 would be compared via a TRT-based evaluator
```

---

## Calibration Quality Checklist

| Check | Method |
|-------|--------|
| Calibration data is representative | Same distribution as deployment data |
| Enough samples | 100–1000 images (more = more stable) |
| No preprocessing mismatch | Same normalization as training |
| Accuracy within budget | Compare FP32 vs INT8 mIoU / accuracy |
| Cache saved | Re-use the `.cache` file on same model/data |

---

## Typical Accuracy Drop Expectations

| Model Type | FP32 Baseline | INT8 (good calib) | INT8 (bad calib) |
|------------|--------------|-------------------|------------------|
| ResNet-50 ImageNet | 76.1% | 75.8% (-0.3%) | 73.0% (-3.1%) |
| MobileNetV2 | 71.9% | 71.3% (-0.6%) | 65.0% (-6.9%) |
| YOLO detection | 55.2 mAP | 54.8 mAP (-0.4) | 50.1 mAP (-5.1) |
| DeepLabV3+ | 77.3 mIoU | 76.9 mIoU (-0.4) | 73.0 mIoU (-4.3) |

**Key insight:** Good calibration is the difference between -0.3% and -6.9% accuracy drop. This is why calibration matters.

---

## Key Takeaways

1. Calibration finds the optimal float→int mapping for your specific model + data
2. **KL entropy calibration** (TRT default) is the most accurate algorithm
3. **Percentile calibration** (99.9%) is simpler and nearly as good
4. **MinMax calibration** is sensitive to outliers — avoid for production
5. Always **save the calibration cache** — re-running calibration is expensive
6. Use the same preprocessing as training — a mismatch is a common bug
7. Target accuracy drop < 1% — if it's more, investigate layer sensitivities

---

## Practice

1. Implement a `MinMaxCalibrator` and `PercentileCalibrator` in PyTorch
2. Apply both to a ResNet-18 quantization and compare accuracy
3. Build an INT8 TensorRT engine with 100 calibration images, then 500, then 1000 — compare accuracy stability
4. Intentionally use wrong preprocessing in calibration and observe the accuracy drop
5. Use `trtexec --int8 --calib` to build a calibrated engine from command line
