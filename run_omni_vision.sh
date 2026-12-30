#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Configurable overrides via environment variables:
#   BACKEND=gpu DEVICE_ID=2 WIDTH=640 HEIGHT=480 CAM_FPS=30.0 SHOW_VIEW=1 ./run_omni_vision.sh
BACKEND="${BACKEND:-auto}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
CAM_FPS="${CAM_FPS:-30.0}"
SHOW_VIEW="${SHOW_VIEW:-1}"
PUBLISH_DEBUG="${PUBLISH_DEBUG:-true}"
DEVICE="${DEVICE:-}"

# Auto-detect 3.0 USB Camera (omni) if DEVICE_ID is not explicitly set
if [[ -z "${DEVICE_ID:-}" ]]; then
  DEVICE_ID=""
  for dev_path in /sys/class/video4linux/video*; do
    [[ -f "${dev_path}/name" ]] || continue
    dev_name="$(cat "${dev_path}/name")"
    if [[ "${dev_name}" == *"3.0 USB Camera"* ]]; then
      dev_num="${dev_path##*video}"
      DEVICE_ID="${dev_num}"
      break
    fi
  done
  DEVICE_ID="${DEVICE_ID:-2}"
fi

if [[ ! -e "/dev/video${DEVICE_ID}" ]]; then
  echo "[ERROR] /dev/video${DEVICE_ID} tidak ditemukan. Cek kamera USB atau set DEVICE_ID=<angka>." >&2
  exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
if [[ ! -f "${SCRIPT_DIR}/install/setup.bash" ]]; then
  echo "[ERROR] ${SCRIPT_DIR}/install/setup.bash belum ada. Jalankan 'colcon build --packages-select package_vision' dulu." >&2
  exit 1
fi
source "${SCRIPT_DIR}/install/setup.bash"
set -u

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

# Clean up any stale leftover omni vision processes before starting
pkill -f "omni_vision_gpu_node.py" 2>/dev/null || true
pkill -f "cam2image.*image:=/omni/image_raw" 2>/dev/null || true

PIDS=()
cleanup() {
  echo ""
  echo "[INFO] Menghentikan semua proses omni vision..."
  for pid in "${PIDS[@]}"; do
    pkill -P "${pid}" 2>/dev/null || true
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "[INFO] Menggunakan kamera /dev/video${DEVICE_ID} (${WIDTH}x${HEIGHT} @ ${CAM_FPS} Hz) -> /omni/image_raw"
ros2 run image_tools cam2image --ros-args \
  --log-level WARN \
  -r image:=/omni/image_raw \
  -p device_id:="${DEVICE_ID}" \
  -p width:="${WIDTH}" \
  -p height:="${HEIGHT}" \
  -p frequency:="${CAM_FPS}" &
PIDS+=($!)

sleep 1

LAUNCH_ARGS=(backend:="${BACKEND}" publish_debug:="${PUBLISH_DEBUG}")
if [[ -n "${DEVICE}" ]]; then
  LAUNCH_ARGS+=(device:="${DEVICE}")
fi
if [[ -n "${TARGET_CLASS:-}" ]]; then
  LAUNCH_ARGS+=(target_class:="${TARGET_CLASS}")
fi
if [[ -n "${LEGACY_V1:-}" ]]; then
  LAUNCH_ARGS+=(legacy_v1_mode:="${LEGACY_V1}")
fi

echo "[INFO] Menjalankan package_vision omni_vision.launch.py (${LAUNCH_ARGS[*]})"
ros2 launch package_vision omni_vision.launch.py "${LAUNCH_ARGS[@]}" &
PIDS+=($!)

if [[ "${SHOW_VIEW}" == "1" ]]; then
  sleep 1
  echo "[INFO] Membuka rqt_image_view untuk /omni/debug_image (tutup window atau tekan Ctrl+C untuk berhenti)"
  ros2 run rqt_image_view rqt_image_view /omni/debug_image &
  VIEW_PID=$!
  PIDS+=("${VIEW_PID}")
  wait "${VIEW_PID}"
else
  wait
fi
