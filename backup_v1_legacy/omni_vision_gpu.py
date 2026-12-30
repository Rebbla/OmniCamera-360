#!/usr/bin/env python3
"""
Omni Camera Vision (GPU PyTorch / TensorRT via Ultralytics best.pt + Per-Mask HSV).

Implements the same VR-01..VR-05 logic as package_vision (PRD_OmniCameraHSV.txt)
using NVIDIA CUDA FP16 instead of OpenVINO CPU for maximum FPS on RTX GPUs.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


@dataclass
class HsvConfig:
    enable: bool = True
    red_h1_max: int = 10
    red_h2_min: int = 165
    red_s_min: int = 70
    red_v_min: int = 50
    blue_h_min: int = 95
    blue_h_max: int = 130
    blue_s_min: int = 70
    blue_v_min: int = 50
    sky_min_red_ratio: float = 0.15
    sky_min_blue_ratio: float = 0.15
    earth_min_primary_ratio: float = 0.30
    earth_max_opposite_ratio: float = 0.08
    min_mask_pixels: int = 20
    containment_ios_threshold: float = 0.60
    cross_class_iou_threshold: float = 0.55


@dataclass
class BlockObs:
    class_id: int
    class_name: str
    original_class_id: int
    original_class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    u_px: float
    v_px: float
    centroid_source: str  # "mask" or "bbox"
    red_ratio: float = 0.0
    blue_ratio: float = 0.0
    relabeled: bool = False
    mask: Optional[np.ndarray] = None  # CV_8UC1 in ROI or full frame


def load_config(yaml_path: str) -> Tuple[HsvConfig, float, float]:
    hsv = HsvConfig()
    conf = 0.50
    iou = 0.45
    if yaml_path and os.path.isfile(yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        params = data.get("omni_vision_node", {}).get("ros__parameters", data)
        conf = float(params.get("conf", conf))
        iou = float(params.get("iou", iou))
        hc = params.get("hsv_disambiguation", {})
        if isinstance(hc, dict):
            for field in hsv.__dataclass_fields__:
                if field in hc:
                    cur = getattr(hsv, field)
                    setattr(hsv, field, type(cur)(hc[field]))
    return hsv, conf, iou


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


def resolve_block_classes(class_names: Dict[int, str]) -> Tuple[int, int, int]:
    blue_id, red_id, sky_id = -1, -1, -1
    for cid, cname in class_names.items():
        low = cname.lower()
        if "sky" in low:
            sky_id = int(cid)
        elif "biru" in low or "blue" in low:
            blue_id = int(cid)
        elif "merah" in low or "red" in low:
            red_id = int(cid)
    return blue_id, red_id, sky_id


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def box_containment(outer: Tuple[int, int, int, int], inner: Tuple[int, int, int, int]) -> float:
    ox1, oy1, ow, oh = outer
    ix1, iy1, iw, ih = inner
    inner_area = iw * ih
    if inner_area <= 0:
        return 0.0
    x1, y1 = max(ox1, ix1), max(oy1, iy1)
    x2, y2 = min(ox1 + ow, ix1 + iw), min(oy1 + oh, iy1 + ih)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return float(inter) / float(inner_area)


def refine_hsv(
    frame_bgr: np.ndarray,
    observations: List[BlockObs],
    class_names: Dict[int, str],
    cfg: HsvConfig,
) -> List[BlockObs]:
    if not cfg.enable or not observations:
        return observations

    blue_id, red_id, sky_id = resolve_block_classes(class_names)
    if blue_id < 0 and red_id < 0 and sky_id < 0:
        return observations

    H, W = frame_bgr.shape[:2]
    min_px = max(1, cfg.min_mask_pixels)

    # Stage 1: Per-mask HSV color verification
    for obs in observations:
        if obs.class_id not in (blue_id, red_id, sky_id):
            continue
        x, y, w, h = obs.bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        if obs.mask is None or obs.mask.shape[:2] != (H, W):
            continue

        mask_roi = obs.mask[y1:y2, x1:x2]
        mask_px = int(cv2.countNonZero(mask_roi))
        if mask_px < min_px:
            # PRD VR-03: retain original YOLO label when mask is empty or too small
            continue

        hsv_roi = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv_roi, (0, cfg.red_s_min, cfg.red_v_min), (cfg.red_h1_max, 255, 255))
        red2 = cv2.inRange(hsv_roi, (cfg.red_h2_min, cfg.red_s_min, cfg.red_v_min), (180, 255, 255))
        red_mask = cv2.bitwise_and(cv2.bitwise_or(red1, red2), mask_roi)
        blue_mask = cv2.bitwise_and(
            cv2.inRange(hsv_roi, (cfg.blue_h_min, cfg.blue_s_min, cfg.blue_v_min), (cfg.blue_h_max, 255, 255)),
            mask_roi,
        )

        obs.red_ratio = float(cv2.countNonZero(red_mask)) / float(mask_px)
        obs.blue_ratio = float(cv2.countNonZero(blue_mask)) / float(mask_px)

        new_class = obs.class_id
        if sky_id >= 0 and obs.red_ratio >= cfg.sky_min_red_ratio and obs.blue_ratio >= cfg.sky_min_blue_ratio:
            new_class = sky_id
        elif blue_id >= 0 and obs.blue_ratio >= cfg.earth_min_primary_ratio and obs.red_ratio < cfg.earth_max_opposite_ratio:
            new_class = blue_id
        elif red_id >= 0 and obs.red_ratio >= cfg.earth_min_primary_ratio and obs.blue_ratio < cfg.earth_max_opposite_ratio:
            new_class = red_id

        if new_class != obs.class_id:
            obs.class_id = new_class
            obs.class_name = class_names.get(new_class, str(new_class))
            obs.relabeled = True

    # Stage 2: Sky-vs-Earth containment & cross-class overlap suppression
    n = len(observations)
    if n <= 1:
        return observations

    suppressed = [False] * n
    earth_ids = {cid for cid in (blue_id, red_id) if cid >= 0}

    # Pass 1: Suppress Earth blocks contained inside a Sky block
    for i in range(n):
        if suppressed[i] or observations[i].class_id != sky_id:
            continue
        for j in range(n):
            if i == j or suppressed[j] or observations[j].class_id not in earth_ids:
                continue
            contained = box_containment(observations[i].bbox, observations[j].bbox)
            iou_val = box_iou(observations[i].bbox, observations[j].bbox)
            if contained >= cfg.containment_ios_threshold or iou_val >= cfg.cross_class_iou_threshold:
                suppressed[j] = True

    # Pass 2: Confidence-ordered heavy overlap suppression
    order = sorted(range(n), key=lambda k: observations[k].confidence, reverse=True)
    for oi, i in enumerate(order):
        if suppressed[i]:
            continue
        for j in order[oi + 1 :]:
            if suppressed[j]:
                continue
            if box_iou(observations[i].bbox, observations[j].bbox) >= cfg.cross_class_iou_threshold:
                suppressed[j] = True

    return [observations[i] for i in range(n) if not suppressed[i]]


def class_color_bgr(name: str) -> Tuple[int, int, int]:
    low = name.lower()
    if "sky" in low:
        return (255, 0, 255)
    if "biru" in low or "blue" in low:
        return (255, 140, 0)
    if "merah" in low or "red" in low:
        return (40, 40, 255)
    return (0, 255, 0)


def draw_overlay(
    canvas: np.ndarray,
    observations: List[BlockObs],
    fps: float,
    latency_ms: float,
    device_label: str,
) -> None:
    H, W = canvas.shape[:2]
    for obs in observations:
        color = class_color_bgr(obs.class_name)
        x, y, w, h = obs.bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 <= x1 or y2 <= y1:
            continue

        if obs.mask is not None:
            mask_roi = obs.mask[y1:y2, x1:x2]
            if cv2.countNonZero(mask_roi) > 0:
                roi = canvas[y1:y2, x1:x2]
                tint = np.full_like(roi, color, dtype=np.uint8)
                blended = cv2.addWeighted(roi, 0.72, tint, 0.28, 0.0)
                roi[mask_roi > 0] = blended[mask_roi > 0]
                contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1))
                cv2.drawContours(canvas, contours, -1, color, 2)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        cx = int(np.clip(round(obs.u_px), 0, W - 1))
        cy = int(np.clip(round(obs.v_px), 0, H - 1))
        if obs.centroid_source == "mask":
            cv2.circle(canvas, (cx, cy), 5, (0, 255, 0), -1)
            cv2.drawMarker(canvas, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        else:
            cv2.drawMarker(canvas, (cx, cy), (0, 165, 255), cv2.MARKER_TILTED_CROSS, 12, 2)

        if obs.relabeled:
            line1 = f"{obs.class_name} {obs.confidence:.2f} (YOLO:{obs.original_class_name})"
        else:
            line1 = f"{obs.class_name} {obs.confidence:.2f} [orig:{obs.original_class_id}]"
        line2 = f"R:{obs.red_ratio * 100:.0f}% B:{obs.blue_ratio * 100:.0f}% ({cx},{cy} {obs.centroid_source})"

        (w1, h1), b1 = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        (w2, h2), b2 = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bg_w = max(w1, w2) + 8
        bg_h = h1 + h2 + b1 + b2 + 10
        tx = max(0, min(x1, W - bg_w))
        ty = y1 - bg_h - 2
        if ty < 0:
            ty = min(y1 + 2, max(0, H - bg_h))

        cv2.rectangle(canvas, (tx, ty), (min(W, tx + bg_w), min(H, ty + bg_h)), color, -1)
        cv2.putText(canvas, line1, (tx + 4, ty + h1 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (tx + 4, ty + h1 + b1 + h2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 1, cv2.LINE_AA)

    hud = f"FPS: {fps:.1f} | Lat: {latency_ms:.1f} ms | Obj: {len(observations)} | {W}x{H} | {device_label}"
    (hw, hh), hb = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(canvas, (8, 8), (min(W, 20 + hw), min(H, 18 + hh + hb)), (0, 0, 0), -1)
    cv2.putText(canvas, hud, (14, 13 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Omni Camera Vision using YOLOv8s-seg best.pt on NVIDIA GPU + HSV")
    parser.add_argument("--model", default="/home/pilja/pt_to_openvino/best.pt", help="Path to best.pt or best.engine")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "src/package_vision/config/omni_vision.yaml"))
    parser.add_argument("--device-id", type=int, default=-1, help="V4L2 camera index (-1 = auto-detect 3.0 USB Camera)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps-cap", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-half", action="store_true", help="Disable FP16 on CUDA")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        print(f"[ERROR] Model tidak ditemukan: {args.model}", file=sys.stderr)
        return 1

    hsv_cfg, conf_th, iou_th = load_config(args.config)
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    use_half = use_cuda and not args.no_half
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    device_label = f"CUDA FP16" if use_half else ("CUDA FP32" if use_cuda else "CPU")

    print(f"[INFO] Loading model: {args.model}")
    print(f"[INFO] Inference device: {gpu_name} ({device_label})")
    model = YOLO(args.model)
    class_names: Dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    print(f"[INFO] Classes: {class_names}")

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

    # Warmup GPU
    dummy = np.zeros((actual_h, actual_w, 3), dtype=np.uint8)
    predict_kwargs = {
        "imgsz": args.imgsz,
        "conf": conf_th,
        "iou": iou_th,
        "device": device,
        "retina_masks": True,
        "verbose": False,
    }
    if use_half:
        predict_kwargs["quantize"] = "fp16"

    model.predict(dummy, **predict_kwargs)

    win_name = "Omni Vision GPU (best.pt + HSV) - tekan Q untuk keluar"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(1280, max(640, actual_w)), min(720, max(480, actual_h)))

    fps_ema = 0.0
    prev_t = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Frame kosong / kamera terputus, mencoba ulang...", file=sys.stderr)
                time.sleep(0.05)
                continue

            t0 = time.perf_counter()
            H, W = frame.shape[:2]

            results = model.predict(frame, **predict_kwargs)

            observations: List[BlockObs] = []
            res = results[0]
            if res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                masks_np = res.masks.data.cpu().numpy() if res.masks is not None else None

                for idx in range(len(clss)):
                    x1 = int(np.clip(round(boxes_xyxy[idx][0]), 0, W))
                    y1 = int(np.clip(round(boxes_xyxy[idx][1]), 0, H))
                    x2 = int(np.clip(round(boxes_xyxy[idx][2]), 0, W))
                    y2 = int(np.clip(round(boxes_xyxy[idx][3]), 0, H))
                    bw, bh = x2 - x1, y2 - y1
                    if bw <= 0 or bh <= 0:
                        continue

                    mask_u8: Optional[np.ndarray] = None
                    if masks_np is not None and idx < masks_np.shape[0]:
                        m = (masks_np[idx] > 0.5).astype(np.uint8) * 255
                        if m.shape[:2] != (H, W):
                            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                        mask_u8 = m

                    u_px = x1 + bw * 0.5
                    v_px = y1 + bh * 0.5
                    src = "bbox"
                    if mask_u8 is not None:
                        m_roi = mask_u8[y1:y2, x1:x2]
                        mom = cv2.moments(m_roi, binaryImage=True)
                        if mom["m00"] > 0.0:
                            u_px = x1 + mom["m10"] / mom["m00"]
                            v_px = y1 + mom["m01"] / mom["m00"]
                            src = "mask"

                    cid = int(clss[idx])
                    cname = class_names.get(cid, str(cid))
                    observations.append(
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
                            mask=mask_u8,
                        )
                    )

            observations = refine_hsv(frame, observations, class_names, hsv_cfg)

            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0
            dt = t1 - prev_t
            prev_t = t1
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

            draw_overlay(frame, observations, fps_ema, latency_ms, device_label)
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
