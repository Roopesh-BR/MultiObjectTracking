# Sensor Fusion and 3D Object Tracking

**Udacity Self-Driving Car Engineer Nanodegree — Course 2 Final Project**

Real-time multi-object tracking on the Waymo Open Dataset using a deep-learning LiDAR detector fused with camera measurements through an Extended Kalman Filter.

![Tracking output](img/tracking_sample_1.png)

---

## What I Built

This project implements the full perception-to-tracking pipeline from scratch across four steps:

| Step | Module | What I implemented |
|------|--------|--------------------|
| 1 | `student/filter.py` | 6-DOF constant-velocity Extended Kalman Filter — state transition matrix **F**, process noise **Q**, predict and update steps |
| 2 | `student/trackmanagement.py` | Track lifecycle (initialized → tentative → confirmed → deleted), sliding-window track score, covariance-based deletion |
| 3 | `student/association.py` | Single Nearest Neighbor data association with Mahalanobis distance matrix and chi-squared gating (99.5%) |
| 4 | `student/measurements.py` | Nonlinear camera measurement model (pinhole projection + Jacobian), camera FOV check, camera-lidar sensor fusion |

![Pipeline](img/img_title_2_new.png)

---

## Tech Stack

- **Python 3.7**, NumPy, SciPy
- **PyTorch** — FPN-ResNet-18 and Complex-YOLOv4 3D object detectors
- **Waymo Open Dataset** — real autonomous driving sequences
- **Extended Kalman Filter** — hand-derived state transition, process noise, and camera Jacobian
- **Bird's-Eye View (BEV)** projection for LiDAR point-cloud representation

---

## Key Results

- Confirmed vehicle tracks maintained across 200-frame sequences with low RMSE
- Camera-lidar fusion improved lateral position accuracy over lidar-only tracking
- Ghost tracks suppressed by Mahalanobis gating and score-based deletion

![Tracking output 2](img/tracking_sample_2.png)

See [writeup.md](writeup.md) for a full discussion of results, camera-lidar fusion benefits, real-world challenges, and ideas for improvement.

---

## Project Structure

```
├── student/
│   ├── filter.py           # Extended Kalman Filter (Step 1)
│   ├── trackmanagement.py  # Track lifecycle management (Step 2)
│   ├── association.py      # SNN data association (Step 3)
│   ├── measurements.py     # Sensor & measurement models (Step 4)
│   ├── objdet_detect.py    # Model-based 3D object detection
│   ├── objdet_eval.py      # Detection performance evaluation
│   └── objdet_pcl.py       # Point-cloud / BEV functions
├── misc/
│   ├── evaluation.py       # RMSE calculation and tracking visualization
│   ├── helpers.py          # File I/O helpers
│   ├── objdet_tools.py     # Object detection utilities
│   └── params.py           # EKF and tracking parameters
├── tools/
│   └── objdet_models/
│       ├── darknet/        # Complex-YOLOv4 model
│       └── resnet/         # FPN-ResNet-18 model
├── loop_over_dataset.py    # Main entry point
└── writeup.md              # Project reflection and analysis
```

---

## Setup

### Prerequisites
Python 3.7+

```bash
pip install -r requirements.txt
```

### Waymo Open Dataset Reader
Follow the instructions in `tools/waymo_reader/README.md`.

### Dataset Files
Register at [Waymo Open Dataset](https://waymo.com/open/terms) (note "Udacity" as institution), then download these three sequences from the [Google Cloud bucket](https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_1_2_0_individual_files) and place them in `dataset/`:

- `training_segment-1005081002024129653_5313_150_5333_150_with_camera_labels.tfrecord`
- `training_segment-10072231702153043603_5725_000_5745_000_with_camera_labels.tfrecord`
- `training_segment-10963653239323173269_1924_000_1944_000_with_camera_labels.tfrecord`

### Pre-Trained Models
Download and place in the corresponding `pretrained/` directory:
- [darknet (Complex-YOLOv4)](https://drive.google.com/file/d/1Pqx7sShlqKSGmvshTYbNDcUEYyZwfn3A/view?usp=sharing) → `tools/objdet_models/darknet/pretrained/`
- [fpn_resnet](https://drive.google.com/file/d/1RcEfUIF1pzDZco8PJkZ10OL-wLL2usEj/view?usp=sharing) → `tools/objdet_models/resnet/pretrained/`

### Pre-Computed Intermediate Results (optional)
To skip recomputing detections, download pre-computed results and extract to `results/`:
- [Mid-term results (darknet)](https://drive.google.com/drive/folders/1-s46dKSrtx8rrNwnObGbly2nO3i4D7r7?usp=sharing)
- [Final project results (~1 GB)](https://drive.google.com/drive/folders/1IkqFGYTF6Fh_d8J3UjQOSNJ2V42UDZpO?usp=sharing)

### Running

Edit `loop_over_dataset.py` to select which steps to execute, then:

```bash
python loop_over_dataset.py
```

Key configuration options at the top of `loop_over_dataset.py`:
- `data_filename` — select which Waymo sequence to use
- `exec_data`, `exec_detection`, `exec_tracking`, `exec_visualization` — choose which pipeline steps to run or load from cache

---

## External Dependencies

- [Simple Waymo Open Dataset Reader](https://github.com/gdlg/simple-waymo-open-dataset-reader)
- [SFA3D — Super Fast 3D Object Detection](https://github.com/maudzung/SFA3D)
- [Complex-YOLOv4](https://github.com/maudzung/Complex-YOLOv4-Pytorch)

---

## License

[License](LICENSE.md)
