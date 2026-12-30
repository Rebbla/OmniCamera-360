#!/usr/bin/env python3
"""
Omni Camera Hybrid Vision Standalone Runner (NVIDIA CUDA FP16 best.pt + Strict Cube/HSV Gate + Target Lock).

Keyboard shortcuts in OpenCV window:
  Q / ESC : Quit
  R       : Reset current target lock
  C       : Cycle target class filter (all -> eart_block_biru -> eart_block_merah -> skyblock)
  L       : Toggle Legacy v1 mode vs Hybrid Lock v2 mode live
"""

from __future__ import annotations

import argparse
import gc
import glob
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_DIR / "src" / "package_vision" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from hybrid_vision_core import (
    BlockObs,
    BlockTracker,
    HsvConfig,
    LockConfig,
    ShapeConfig,
    TargetLocker,
    TrackerConfig,
    TransferAreaRes,
    draw_hybrid_debug_overlay,
    extract_roi_mask_from_tensor,
    make_warmup_frame,
    verify_hsv_and_geometry,
)


def _apply_dict_to_dataclass(dc_obj, data: dict) -> None:
    if not isinstance(data, dict):
        return
    for field in dc_obj.__dataclass_fields__:
        if field in data:
            cur = getattr(dc_obj, field)
            setattr(dc_obj, field, type(cur)(data[field]))


def load_all_configs(
    yaml_path: str,
) -> Tuple[HsvConfig, ShapeConfig, TrackerConfig, LockConfig, float, float, bool]:
    hsv = HsvConfig()
    shape = ShapeConfig()
    tracker = TrackerConfig()
    lock = LockConfig()
    conf = 0.50
    iou = 0.45
    legacy_v1 = False

    if yaml_path and os.path.isfile(yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        params = raw.get("omni_vision_node", {}).get("ros__parameters", raw)
        conf = float(params.get("conf", conf))
        iou = float(params.get("iou", iou))
        legacy_v1 = bool(params.get("legacy_v1_mode", False))
        _apply_dict_to_dataclass(hsv, params.get("hsv_disambiguation", {}))
        _apply_dict_to_dataclass(shape, params.get("shape_filter", {}))
        _apply_dict_to_dataclass(tracker, params.get("tracker", {}))
        _apply_dict_to_dataclass(lock, params.get("lock", {}))

    return hsv, shape, tracker, lock, conf, iou, legacy_v1


def detect_omni_device_id(default_id: int = 2) -> int:
    for dev_path in sorted(glob.glob("/sys/class/video4linux/video*")):
        name_file = os.path.join(dev_path, "name")
        if os.path.isfile(name_file):
            with open(name_file, "r", encoding="utf-8", errors="ignore") as f:
                name = f.read().strip()
            if "3.0 USB Camera" in name:
                num = os.path.basename(dev_path).replace("video", "")
                if num.isdigit():
                    return int(num)
    return default_id


class LatestFrameGrabber:
    """
    1-slot background camera reader that drains V4L2 frames continuously so inference
    always receives the freshest frame without queueing stale frames or stuttering.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._seq: int = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1

    def get_latest(self, last_seq: int, timeout_s: float = 0.1) -> Tuple[Optional[np.ndarray], int]:
        deadline = time.perf_counter() + timeout_s
        while not self._stopped:
            with self._lock:
                if self._frame is not None and self._seq != last_seq:
                    return self._frame.copy(), self._seq
            if time.perf_counter() >= deadline:
                return None, last_seq
            time.sleep(0.002)
        return None, last_seq

    def stop(self) -> None:
        self._stopped = True
        self._thread.join(timeout=0.5)


def main() -> int:
    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    default_repo_pt = str(REPO_DIR / "src" / "package_vision" / "models" / "best.pt")
    fallback_pt = "/home/pilja/pt_to_openvino/best.pt"
    default_model = default_repo_pt if os.path.isfile(default_repo_pt) else fallback_pt

    parser = argparse.ArgumentParser(
        description="Omni Camera Hybrid Vision using YOLOv8s-seg best.pt on NVIDIA GPU + Strict Cube/HSV Gate + Target Lock"
    )
    parser.add_argument("--model", default=default_model, help="Path to best.pt or best.engine")
    parser.add_argument("--config", default=str(REPO_DIR / "src/package_vision/config/omni_vision.yaml"))
    parser.add_argument("--device-id", type=int, default=-1, help="V4L2 camera index (-1 = auto-detect 3.0 USB Camera)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps-cap", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--target-class", default="", help="Override lock target class ('all', 'eart_block_biru', ...)")
    parser.add_argument("--legacy-v1", action="store_true", help="Start in legacy stateless v1 mode")
    parser.add_argument("--resizable", action="store_true", help="Use resizable Qt window instead of lightweight 1:1 autosize")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16 on CUDA")
    args = parser.parse_args()

    model_path = args.model
    if not os.path.isfile(model_path) and os.path.isfile(default_repo_pt):
        print(f"[WARN] Model '{model_path}' tidak ada, memakai '{default_repo_pt}'")
        model_path = default_repo_pt
    if not os.path.isfile(model_path):
        print(f"[ERROR] Model tidak ditemukan: {model_path}", file=sys.stderr)
        return 1

    hsv_cfg, shape_cfg, tracker_cfg, lock_cfg, conf_th, iou_th, yaml_legacy = load_all_configs(args.config)
    if args.target_class:
        lock_cfg.target_class = args.target_class

    saved_hybrid_flags = (
        hsv_cfg.reject_unverified,
        shape_cfg.enable,
        tracker_cfg.enable,
        lock_cfg.enable,
    )
    legacy_mode = bool(args.legacy_v1 or yaml_legacy)

    def apply_mode(is_legacy: bool) -> None:
        if is_legacy:
            hsv_cfg.reject_unverified = False
            shape_cfg.enable = False
            tracker_cfg.enable = False
            lock_cfg.enable = False
        else:
            (
                hsv_cfg.reject_unverified,
                shape_cfg.enable,
                tracker_cfg.enable,
                lock_cfg.enable,
            ) = saved_hybrid_flags

    apply_mode(legacy_mode)
    tracker = BlockTracker(tracker_cfg)
    locker = TargetLocker(lock_cfg)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    use_half = use_cuda and not args.no_half
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    base_device_label = "CUDA FP16" if use_half else ("CUDA FP32" if use_cuda else "CPU")

    print(f"[INFO] Loading model: {model_path}")
    print(f"[INFO] Inference device: {gpu_name} ({base_device_label})")
    model = YOLO(model_path)
    class_names: Dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    print(f"[INFO] Classes: {class_names}")
    print("[INFO] Controls: [Q]=Quit | [R]=Reset Lock | [C]=Cycle Target Class | [L]=Toggle Legacy v1 / Hybrid v2")

    class_cycle = ["all"] + [class_names[k] for k in sorted(class_names.keys())]

    cam_id = args.device_id if args.device_id >= 0 else detect_omni_device_id(2)
    cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka kamera /dev/video{cam_id}", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps_cap)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Kamera /dev/video{cam_id} aktif: {actual_w}x{actual_h} @ {actual_fps:.0f} fps")

    predict_kwargs = {
        "imgsz": args.imgsz,
        "conf": conf_th,
        "iou": iou_th,
        "device": device,
        "retina_masks": False,
        "verbose": False,
    }
    if use_half:
        predict_kwargs["quantize"] = "fp16"

    # Pre-warm GPU with synthetic 2-block frame so NMS & mask CUDA kernels are ready before live loop
    warm_img = make_warmup_frame(actual_h, actual_w)
    with torch.inference_mode():
        for _ in range(2):
            model.predict(warm_img, **predict_kwargs)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()

    grabber = LatestFrameGrabber(cap)

    win_name = "Omni Vision GPU (Q:Quit | R:Reset Lock | C:Class | L:Legacy/Hybrid)"
    if args.resizable:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, actual_w, actual_h)
    else:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    fps_ema = 0.0
    prev_t = time.perf_counter()
    empty_ta = TransferAreaRes()
    last_seq = -1

    try:
        while True:
            frame, last_seq = grabber.get_latest(last_seq, timeout_s=0.1)
            if frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue

            t0 = time.perf_counter()
            H, W = frame.shape[:2]

            with torch.inference_mode():
                results = model.predict(frame, **predict_kwargs)

            raw_observations: List[BlockObs] = []
            res = results[0]
            if res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                masks_t = res.masks.data if res.masks is not None else None

                for idx in range(len(clss)):
                    x1 = int(np.clip(round(boxes_xyxy[idx][0]), 0, W))
                    y1 = int(np.clip(round(boxes_xyxy[idx][1]), 0, H))
                    x2 = int(np.clip(round(boxes_xyxy[idx][2]), 0, W))
                    y2 = int(np.clip(round(boxes_xyxy[idx][3]), 0, H))
                    bw, bh = x2 - x1, y2 - y1
                    if bw <= 0 or bh <= 0:
                        continue

                    mask_roi_u8 = extract_roi_mask_from_tensor(masks_t, idx, x1, y1, x2, y2, W, H)

                    u_px = x1 + bw * 0.5
                    v_px = y1 + bh * 0.5
                    src = "bbox"
                    if mask_roi_u8 is not None:
                        mom = cv2.moments(mask_roi_u8, binaryImage=True)
                        if mom["m00"] > 0.0:
                            u_px = x1 + mom["m10"] / mom["m00"]
                            v_px = y1 + mom["m01"] / mom["m00"]
                            src = "mask"

                    cid = int(clss[idx])
                    cname = class_names.get(cid, str(cid))
                    raw_observations.append(
                        BlockObs(
                            class_id=cid,
                            class_name=cname,
                            original_class_id=cid,
                            original_class_name=cname,
                            confidence=float(confs[idx]),
                            bbox=(x1, y1, bw, bh),
                            u_px=float(u_px),
                            v_px=float(v_px),
                            centroid_source=src,
                            mask_roi=mask_roi_u8,
                            mask_bbox=(x1, y1, bw, bh),
                        )
                    )

            accepted_obs, rejected_obs = verify_hsv_and_geometry(
                frame, raw_observations, class_names, hsv_cfg, shape_cfg
            )
            confirmed_obs, tentative_obs = tracker.update(accepted_obs, class_names, t0)
            lock_state = locker.update(confirmed_obs, W, H, t0)

            dev_tag = f"{base_device_label}{'[V1]' if legacy_mode else ''}"
            dbg_rej = (rejected_obs + tentative_obs) if (lock_cfg.show_rejected_debug and not legacy_mode) else None

            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0
            dt = t1 - prev_t
            prev_t = t1
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

            draw_hybrid_debug_overlay(
                frame,
                confirmed_obs,
                lock_state,
                empty_ta,
                fps_ema,
                latency_ms,
                dev_tag,
                target_class_filter=locker.target_class,
                rejected_obs=dbg_rej,
            )
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                locker.reset()
                print("[INFO] Target lock reset")
            elif key in (ord("c"), ord("C")):
                cur = locker.target_class
                idx_c = (class_cycle.index(cur) + 1) % len(class_cycle) if cur in class_cycle else 0
                locker.set_target_class(class_cycle[idx_c])
                print(f"[INFO] Target lock class filter -> {locker.target_class}")
            elif key in (ord("l"), ord("L")):
                legacy_mode = not legacy_mode
                apply_mode(legacy_mode)
                tracker.reset()
                locker.reset()
                print(f"[INFO] Mode switched -> {'LEGACY v1' if legacy_mode else 'HYBRID LOCK v2'}")
    finally:
        grabber.stop()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
