# package_vision

ROS 2 Jazzy C++ vision package for Builder direct-RGB omni camera detection of **Earth Block Biru** (`eart_block_biru`), **Earth Block Merah** (`eart_block_merah`), and **Sky Block** (`skyblock`), implementing `PRD_OmniCameraHSV.txt` (v0.2).

## Pipeline

```
/omni/image_raw (sensor_msgs/Image -> BGR8)
  -> Letterbox 640x640
  -> YOLOv8s-seg (OpenVINO CPU)
  -> Unmap boxes & masks to source frame pixels
  -> Per-mask HSV verification & Sky-vs-Earth disambiguation
  -> Mask centroid (with bbox center fallback)
  -> /omni/detections + /omni/detections_json + /omni/debug_image + /diagnostics
```

## Build & Test

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select package_vision
source install/setup.bash
colcon test --packages-select package_vision
colcon test-result --verbose
```

## Run

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# Default launch
ros2 launch package_vision omni_vision.launch.py

# Override input topic, model path, or debug flag
ros2 launch package_vision omni_vision.launch.py \
  image_topic:=/camera/image_raw \
  model_path:=/path/to/best.xml \
  publish_debug:=false

# Direct run with topic remapping
ros2 run package_vision omni_vision_node --ros-args -r /omni/image_raw:=/my_omni/image_raw
```

## ROS 2 Interfaces

| Direction | Topic | Type | Notes |
| --- | --- | --- | --- |
| Input | `/omni/image_raw` | `sensor_msgs/msg/Image` | Convertible to `bgr8`; remappable |
| Output | `/omni/detections` | `package_vision/msg/BlockDetectionArray` | Includes source header; publishes empty list on valid frame with no objects; stops publishing when camera disconnects |
| Output | `/omni/detections_json` | `std_msgs/msg/String` | JSON representation matching PRD Section 6 schema |
| Debug | `/omni/debug_image` | `sensor_msgs/msg/Image` | Mask contours, centroid, initial/final label, red/blue ratios, FPS/latency HUD |
| Diagnostics | `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Reports `WAITING` / `OK` / `STALLED` (ERROR) / `RECOVERED` |
| Optional (VR-06) | `/omni/transfer_area` | `package_vision/msg/TransferArea` | Enabled when `transfer_area.enable:=true` |

## Configuration

HSV thresholds, model settings, and watchdog timeouts are stored in `config/omni_vision.yaml` (installed to `share/package_vision/config/omni_vision.yaml`).
