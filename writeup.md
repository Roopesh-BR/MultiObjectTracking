# Writeup: Track 3D-Objects Over Time

### 1. Write a short recap of the four tracking steps and what you implemented there (filter, track management, association, camera fusion). Which results did you achieve? Which part of the project was most difficult for you to complete, and why?

**Step 1 – Extended Kalman Filter (`student/filter.py`)**

I implemented a 6-DOF constant-velocity EKF with state vector `[x, y, z, vx, vy, vz]`. The system matrix `F` encodes constant-velocity kinematics with timestep `dt`. The process noise covariance `Q` was derived from a continuous white-noise acceleration model, with terms scaled by `dt`, `dt²`, and `dt³` and the noise spectral density `q`. The `predict` step propagates state and covariance (`x = F·x`, `P = F·P·Fᵀ + Q`). The `update` step computes the residual `γ = z − h(x)`, residual covariance `S = H·P·Hᵀ + R`, Kalman gain `K = P·Hᵀ·S⁻¹`, and updates `x` and `P` accordingly.

**Step 2 – Track Management (`student/trackmanagement.py`)**

Tracks follow a three-stage lifecycle: *initialized → tentative → confirmed*. A new track is created from any unassigned lidar measurement and initialized with position transformed from sensor to vehicle coordinates and covariance seeded from measurement noise `R` (position) and fixed params (velocity). Track score is maintained as a sliding-window detection rate (incremented on each match, decremented when a track is in FOV but unmatched). A track is promoted to *confirmed* once its score exceeds `confirmed_threshold`, and deleted when its score drops below `delete_threshold` or either diagonal covariance term exceeds `max_P`.

**Step 3 – Data Association (`student/association.py`)**

I implemented Single Nearest Neighbor (SNN) association. An N×M association matrix is built using Mahalanobis distance between every track–measurement pair. Chi-squared gating at 99.5% confidence (degrees of freedom = sensor measurement dimension) gates out implausible pairs by setting them to `inf`. The iterative assignment loop picks the global minimum, removes that row and column, and repeats until no valid pairs remain. Unassigned tracks and measurements are passed to track management for deletion and initialization respectively.

**Step 4 – Camera Fusion (`student/measurements.py`)**

I implemented the nonlinear camera measurement function `h(x)` using the pinhole projection model: the vehicle-frame 3D position is first transformed to camera coordinates, then projected to image coordinates using focal lengths and principal point. A `ZeroDivisionError` is raised if the depth component is zero. The Jacobian `H` (provided by the framework) linearizes `h(x)` for the EKF update. The camera `Measurement` class initializes a 2D measurement vector `z = [i, j]` with diagonal noise covariance `R` parameterized by `sigma_cam_i` and `sigma_cam_j`. The `generate_measurement` function was extended to accept camera measurements in addition to lidar.

**Results**

With lidar-only tracking, vehicles were reliably confirmed and tracked across the sequence. Adding camera fusion improved lateral position estimates, reduced RMSE, and produced smoother trajectories — particularly during frames where lidar point density was lower. Ghost tracks were effectively suppressed by the gating and score-based deletion logic.

**Most Difficult Part**

The camera measurement model (Step 4) was the most challenging. Deriving `h(x)` correctly required careful bookkeeping of coordinate frame transformations (vehicle → camera → image) and ensuring the Jacobian linearization was consistent with the nonlinear function. The partial derivatives in `get_H` for the camera case are verbose and easy to get wrong; verifying them against finite-difference checks helped confirm correctness.

---

### 2. Do you see any benefits in camera-lidar fusion compared to lidar-only tracking (in theory and in your concrete results)?

**In theory**, LiDAR and camera are highly complementary:
- LiDAR provides accurate 3D geometry and depth but has sparse point density at longer ranges and no texture/color information.
- Camera provides rich appearance information, precise angular position, and works at longer range, but lacks direct depth and is sensitive to lighting conditions.
- Fusing both sensors improves state estimation accuracy (tighter covariance), increases robustness to individual sensor failures or noise, and reduces the time needed to confirm a track.

**In the project**, enabling camera measurements produced a measurable improvement in RMSE for lateral position (`y` dimension), where the camera's angular precision complemented LiDAR's stronger depth estimates. Tracks that would remain *tentative* for longer in lidar-only mode were confirmed faster when camera detections contributed to the update step, since both sensors independently support the same target. Occlusion scenarios where one sensor has reduced coverage also benefit from the other sensor continuing to provide updates.

---

### 3. Which challenges will a sensor fusion system face in real-life scenarios? Did you see any of these challenges in the project?

**Sensor calibration drift** – Extrinsic (position/orientation between sensors) and intrinsic (lens distortion, focal length) parameters change over time due to vibration and temperature. Even small errors in `sens_to_veh` corrupt every measurement transformation. This was visible in the project as occasional position offsets when fusing camera and lidar.

**Temporal synchronization** – Camera and LiDAR operate at different frame rates and with hardware trigger jitter. Measurements that are assumed simultaneous may actually be offset by tens of milliseconds, introducing apparent position errors for fast-moving objects.

**Missed detections and occlusion** – Objects partially occluded by other vehicles or infrastructure produce intermittent detections. The track management score mechanism handles this gracefully within the sliding window, but a long occlusion can still cause a valid track to be deleted.

**False positives (ghost tracks)** – Specular reflections on wet roads or infrastructure (e.g., guardrails) can generate spurious lidar detections. Without gating and score thresholding, these would accumulate as confirmed ghost tracks. In the project, a few short-lived tracks appeared from reflections but were deleted quickly due to low scores.

**Association ambiguity in dense traffic** – When vehicles are close together, Mahalanobis distances between multiple tracks and measurements are similar. SNN can make incorrect assignments in such cases, whereas more advanced methods (JPDA, MHT) handle ambiguity probabilistically.

**Varying sensor fields of view** – Camera FOV is narrower than LiDAR FOV in this setup. Objects at the edges of the camera FOV receive lidar-only updates for part of their trajectory, reducing the benefit of fusion unless FOV boundaries are handled carefully (as implemented in `in_fov()`).

---

### 4. Can you think of ways to improve your tracking results in the future?

- **More sophisticated association**: Replace Single Nearest Neighbor with Joint Probabilistic Data Association (JPDA) or Multi-Hypothesis Tracking (MHT) to better handle dense scenarios and association ambiguity.

- **Adaptive noise models**: The process noise `q` and measurement noise `sigma` are fixed. Adaptive estimation (e.g., interacting multiple models or noise covariance estimation) would better handle vehicles that switch between stopped, slow, and highway speeds.

- **Interacting Multiple Models (IMM)**: Running parallel filters for different motion models (constant velocity, constant turn rate) and blending their outputs would improve tracking during turning maneuvers, where the CV model accumulates more process noise.

- **Adding radar**: Radar directly measures radial velocity via Doppler, which would immediately constrain velocity estimates that currently rely on position differences across frames. This is especially valuable at track initialization.

- **Deep learning-based detection improvement**: The quality of detections fed into the tracker directly limits tracking accuracy. Using a larger backbone (e.g., FPN-ResNet-50/101 instead of ResNet-18) or an ensemble would reduce missed detections and false positives entering the tracker.

- **Track-level appearance models**: Storing a visual appearance descriptor per track and using re-identification features during association would help recover tracks after long occlusions, where purely geometric association fails.

- **Non-maximum suppression and score calibration**: Better calibration of detection confidence scores from the deep learning model would allow the tracker to weight measurements by detection quality, giving higher-confidence detections more influence in the EKF update.
