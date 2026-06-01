# Neural Strike — Complete Study Guide
## Deep Learning Optimization & Deployment

> Based on the **Neural Strike** course by ThinkAutonomous.ai  
> Focus: Take you from **Player** (trains models) → **Pro** (ships models to production)

---

## What This Course Is About

Most engineers can train a model and get good validation metrics. Very few can take that same model and run it **in the real world** — on a self-driving car, drone, or robot — at real speed, alongside 10+ other models, on constrained hardware.

This course teaches the skills that separate those two groups.

**Two Core Pillars:**
- **Optimization** — Make a model lighter and faster (reduce size, ops, or parameters)
- **Deployment** — Get the model running on real inference hardware, tuned for that device

---

## Course Structure

```
Module I — Model Optimization
├── 01_model_kpis_and_metrics.md        ← Measure before you optimize
├── 02_inference_time_prediction.md     ← Predict speed before writing code
├── 03_efficient_convolutions.md        ← 96% faster with one architecture change
├── 04_deployment_environments.md       ← GPU, CPU, VPU, NPU, FPGA explained
├── 05_pruning.md                        ← Remove weights intelligently (2 projects)
├── 06_quantization.md                  ← Float → Integer magic (3 projects)
└── 07_knowledge_distillation.md        ← 1000% speedup via teacher-student (1 project)

Module II — Edge Deployment
├── 08_model_export_onnx.md             ← Export models portably (not .pth)
├── 09_tensorrt_deployment.md           ← 4–6x faster with TensorRT
├── 10_neural_calibration.md            ← Keep accuracy after compression
└── 11_case_studies_advanced.md         ← Autoware, Neolix, OpenVINO, Hailo/NPU
```

---

## Prerequisites

- Python proficiency
- Familiarity with PyTorch (training loops, models, loss functions)
- Basic understanding of CNNs and deep learning concepts
- Some experience with object detection or segmentation is helpful

---

## Learning Path

**Week 1:** Files 01–04 (KPIs, theory, efficient architectures, hardware)  
**Week 2:** Files 05–07 (Pruning, Quantization, Distillation — do the projects)  
**Week 3:** Files 08–11 (Export, TensorRT, Calibration, Case Studies)

---

## Key Mindset Shift

| Player | Pro |
|--------|-----|
| Trains a model | Ships a model |
| Checks validation accuracy | Checks FPS, latency, memory |
| Resizes input when slow | Uses pruning/quantization/distillation |
| Saves `.pth` and calls it done | Exports to ONNX → TensorRT → calibrates |
| Asks for a bigger GPU | Makes the current GPU work |

---

## Tools You'll Use

| Tool | Purpose |
|------|---------|
| PyTorch | Training, optimization primitives |
| `torch.profiler` | Measuring FLOPs, latency |
| `torch.nn.utils.prune` | Pruning |
| `torch.quantization` | PTQ and QAT |
| ONNX / `torch.onnx` | Model export |
| TensorRT (`tensorrt`, `pycuda`) | GPU inference engine |
| Intel OpenVINO | VPU/CPU deployment |
| Hailo SDK | NPU deployment |

---

*Start with `01_model_kpis_and_metrics.md` — you can't improve what you don't measure.*
