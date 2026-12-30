#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv_gpu/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[ERROR] ${PYTHON_BIN} tidak ditemukan. Pastikan .venv_gpu sudah terpasang." >&2
  exit 1
fi

# Stop any stale standalone vision instance so two GPU processes never stack up in RAM
pkill -f "${SCRIPT_DIR}/omni_vision_gpu.py" 2>/dev/null || true

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

DEFAULT_MODEL="${SCRIPT_DIR}/src/package_vision/models/best.pt"
if [[ ! -f "${DEFAULT_MODEL}" ]]; then
  DEFAULT_MODEL="/home/pilja/pt_to_openvino/best.pt"
fi

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL}}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
DEVICE_ID="${DEVICE_ID:--1}"
FPS_CAP="${FPS_CAP:-30}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/omni_vision_gpu.py" \
  --model "${MODEL_PATH}" \
  --width "${WIDTH}" \
  --height "${HEIGHT}" \
  --fps-cap "${FPS_CAP}" \
  --device-id "${DEVICE_ID}" \
  "$@"
