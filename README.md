# OmniCamera-360 (Hybrid YOLO + HSV)

Workspace ROS 2 Jazzy untuk sistem vision kamera omni 360° yang menggabungkan **YOLOv8s-seg** (OpenVINO CPU / CUDA GPU) dengan **HSV disambiguation** untuk mendeteksi:
- **Earth Block Biru** (`eart_block_biru`)
- **Earth Block Merah** (`eart_block_merah`)
- **Sky Block** (`skyblock`)

> **Catatan:** Repository ini adalah arsip versi **Hybrid (YOLO + HSV)** sebelum rebuild ke versi **HSV-only**. Lihat juga [PRD_OmniCameraHSV.txt](PRD_OmniCameraHSV.txt) dan [Issue OmniCameraHSV Yang.txt](Issue%20OmniCameraHSV%20Yang.txt) untuk konteks desain dan catatan hasil uji.

---

## Struktur Repository

```text
.
├── src/package_vision/          # ROS 2 Jazzy package (C++ OpenVINO + Python GPU node)
│   ├── config/omni_vision.yaml  # Konfigurasi HSV, model, dan parameter watchdog
│   ├── launch/                  # Launch file ROS 2
│   ├── models/                  # Model YOLOv8s-seg (best.pt, best.xml, best.bin)
│   ├── msg/                     # Custom ROS 2 messages
│   ├── scripts/                 # Node Python GPU & hybrid_vision_core.py
│   ├── src/ & include/          # Node C++ (OpenVINO CPU)
│   └── test/                    # Unit test C++ (GTest) & Python
├── omni_vision_gpu.py           # Script standalone GPU (tanpa ROS 2)
├── run_omni_vision.sh           # Helper jalankan kamera + ROS 2 node + rqt_image_view
├── run_omni_gpu.sh              # Helper jalankan mode standalone GPU
├── backup_v1_legacy/            # Backup kode v1 (diabaikan oleh colcon via COLCON_IGNORE)
├── Test1.webm                   # Video rekaman untuk pengujian
├── PRD_OmniCameraHSV.txt        # Dokumen PRD
└── Issue OmniCameraHSV Yang.txt # Catatan issue hasil tes
```

---

## Prasyarat (Prerequisites)

1. **Ubuntu 24.04** + **ROS 2 Jazzy** terpasang di `/opt/ros/jazzy`
2. **Paket ROS 2 & build tools:**
   ```bash
   sudo apt update
   sudo apt install -y \
     python3-colcon-common-extensions \
     ros-jazzy-image-tools \
     ros-jazzy-rqt-image-view \
     ros-jazzy-cv-bridge \
     ros-jazzy-yaml-cpp-vendor
   ```
3. **OpenVINO Runtime** (untuk backend C++ CPU di `package_vision`)
4. **NVIDIA CUDA Driver** (opsional, jika ingin menjalankan backend GPU)

---

## Setup Awal Setelah Clone

### 1. Clone Repository
```bash
git clone https://github.com/Rebbla/OmniCamera-360.git
cd OmniCamera-360
```

### 2. Build Workspace ROS 2
```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select package_vision
source install/setup.bash
```

### 3. Setup Virtual Environment GPU (`.venv_gpu`)
Folder `.venv_gpu/` tidak ikut di-push ke GitHub (ukuran ~7 GB). Jika ingin menjalankan mode GPU (`run_omni_gpu.sh` atau `BACKEND=gpu`), buat ulang virtual environment-nya:

```bash
python3 -m venv .venv_gpu
source .venv_gpu/bin/activate
pip install --upgrade pip

# Install PyTorch sesuai versi CUDA (contoh: CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install dependency vision
pip install ultralytics opencv-python numpy PyYAML
deactivate
```

> Pastikan `run_omni_vision.sh` dan `run_omni_gpu.sh` memiliki izin eksekusi:
> ```bash
> chmod +x run_omni_vision.sh run_omni_gpu.sh omni_vision_gpu.py
> ```

---

## Cara Menjalankan

### A. Mode ROS 2 Lengkap (Kamera + Deteksi + Preview)
Script ini otomatis mendeteksi kamera `3.0 USB Camera` (default `/dev/video2`), menjalankan `cam2image`, `omni_vision.launch.py`, dan membuka `rqt_image_view`:

```bash
./run_omni_vision.sh
```

Override parameter lewat environment variable jika diperlukan:
```bash
# Contoh: pakai backend GPU, kamera /dev/video0, resolusi 640x480 @ 30 FPS
BACKEND=gpu DEVICE_ID=0 WIDTH=640 HEIGHT=480 CAM_FPS=30.0 SHOW_VIEW=1 ./run_omni_vision.sh

# Tanpa membuka window preview (headless)
SHOW_VIEW=0 ./run_omni_vision.sh
```

### B. Mode Manual ROS 2 Launch
```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch package_vision omni_vision.launch.py

# Dengan override parameter
ros2 launch package_vision omni_vision.launch.py \
  image_topic:=/camera/image_raw \
  model_path:=/path/to/best.xml \
  publish_debug:=false
```

### C. Mode Standalone GPU (Tanpa ROS 2)
```bash
./run_omni_gpu.sh

# Override kamera atau model
DEVICE_ID=0 WIDTH=640 HEIGHT=480 FPS_CAP=30 ./run_omni_gpu.sh
```

---

## Menjalankan Unit Test

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon test --packages-select package_vision
colcon test-result --verbose
```

---

## Interface ROS 2

| Arah | Topic | Tipe Message | Keterangan |
| --- | --- | --- | --- |
| Input | `/omni/image_raw` | `sensor_msgs/msg/Image` | Frame kamera (BGR8, dapat di-remap) |
| Output | `/omni/detections` | `package_vision/msg/BlockDetectionArray` | Daftar deteksi blok + header frame sumber |
| Output | `/omni/detections_json` | `std_msgs/msg/String` | Output deteksi format JSON |
| Debug | `/omni/debug_image` | `sensor_msgs/msg/Image` | Visualisasi mask, centroid, label, rasio HSV, FPS |
| Diagnostics | `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Status node (`WAITING` / `OK` / `STALLED` / `RECOVERED`) |
| Opsional | `/omni/transfer_area` | `package_vision/msg/TransferArea` | Aktif jika `transfer_area.enable:=true` |

---

## Konfigurasi

Seluruh threshold HSV, konfigurasi model, dan parameter watchdog ada di:
- `src/package_vision/config/omni_vision.yaml`

Setelah mengubah file config atau source C++, jalankan ulang:
```bash
colcon build --packages-select package_vision
```
