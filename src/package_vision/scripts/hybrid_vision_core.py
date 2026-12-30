#!/usr/bin/env python3
"""
Core Hybrid Vision Pipeline for OmniCameraHSV:
  1. Strict Per-Mask HSV Verification, Anti-White-Logo Interior Check & Disambiguation
  2. Strict Cube Polygon Geometry Gate (4-6 straight vertices, convexity defects, perimeter waviness, solidity, rotated rectangularity, aspect ratio)
  3. Multi-Object Temporal Confirmation Tracker (anti-flicker N-frame confirmation + EMA smoothing)
  4. Single-Target Lock Engine (size + centerline acquisition, sticky hysteresis, coasting, live class filter & reset)
  5. Lightweight ROI Mask Decoding (retina_masks=False) & Fast Debug HUD Renderer

Pure Python + OpenCV/NumPy (no rclpy dependency) so it is shared by:
  - ROS 2 GPU node (omni_vision_gpu_node.py)
  - Standalone GPU runner (omni_vision_gpu.py)
  - Automated unit tests (test_hybrid_vision_core.py)
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class HsvConfig:
    enable: bool = True
    red_h1_max: int = 10
    red_h2_min: int = 165
    red_s_min: int = 105
    red_v_min: int = 85
    blue_h_min: int = 95
    blue_h_max: int = 130
    blue_s_min: int = 130
    blue_v_min: int = 95
    sky_min_red_ratio: float = 0.15
    sky_min_blue_ratio: float = 0.15
    earth_min_primary_ratio: float = 0.60
    earth_max_opposite_ratio: float = 0.08
    min_mask_pixels: int = 20
    containment_ios_threshold: float = 0.60
    cross_class_iou_threshold: float = 0.55
    # Hybrid v2 additions (set reject_unverified=False for legacy v1 behavior)
    reject_unverified: bool = True
    relabel_min_rectangularity: float = 0.78
    # Anti-white-logo / solid-face interior verification (blocks white-logo KFS boxes & patterned props)
    max_white_ratio: float = 0.12
    white_s_max: int = 55
    white_v_min: int = 140
    min_hull_color_fill: float = 0.65


@dataclass
class ShapeConfig:
    enable: bool = True
    min_area_ratio: float = 0.0015
    max_area_ratio: float = 0.60
    min_solidity: float = 0.91
    min_rectangularity: float = 0.76
    max_aspect_ratio: float = 1.95
    # Strict 3D-cube 2D-projection polygon checks (4=front, 5=clipped, 6=isometric 3-face)
    min_poly_vertices: int = 4
    max_poly_vertices: int = 6
    poly_epsilon_ratio: float = 0.028
    max_convexity_defect_ratio: float = 0.085
    max_perimeter_waviness: float = 1.08
    roi_y_min_ratio: float = 0.0
    roi_y_max_ratio: float = 1.0


@dataclass
class TrackerConfig:
    enable: bool = True
    confirm_frames: int = 4
    max_missed_frames: int = 8
    max_match_dist_px: float = 110.0
    min_match_iou: float = 0.15
    ema_alpha: float = 0.65


@dataclass
class LockConfig:
    enable: bool = True
    target_class: str = "all"
    size_weight: float = 0.65
    center_weight: float = 0.35
    coast_timeout_ms: float = 450.0
    show_rejected_debug: bool = True


@dataclass
class TransferAreaCfg:
    enable: bool = False
    downscale_factor: float = 0.5
    yellow_h_min: int = 18
    yellow_h_max: int = 35
    yellow_s_min: int = 80
    yellow_v_min: int = 70
    min_area_ratio: float = 0.02


@dataclass
class TransferAreaRes:
    detected: bool = False
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    centroid: Tuple[float, float] = (0.0, 0.0)
    area_ratio: float = 0.0
    contour: Optional[np.ndarray] = None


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
    solidity: float = 0.0
    rectangularity: float = 0.0
    aspect_ratio: float = 1.0
    area_ratio: float = 0.0
    poly_vertices: int = 0
    defect_ratio: float = 0.0
    waviness: float = 1.0
    white_ratio: float = 0.0
    hull_color_fill: float = 0.0
    track_id: int = -1
    is_locked: bool = False
    confirmed: bool = True
    hits: int = 1
    rejected_reason: str = ""
    # Full-frame (H, W) mask or None; mask_roi stores cropped (bh, bw) mask corresponding to mask_bbox
    mask: Optional[np.ndarray] = None
    mask_roi: Optional[np.ndarray] = None
    mask_bbox: Optional[Tuple[int, int, int, int]] = None


@dataclass
class LockedTargetState:
    locked: bool = False
    coasting: bool = False
    track_id: int = -1
    class_id: int = -1
    class_name: str = ""
    confidence: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    u_px: float = 0.0
    v_px: float = 0.0
    center_offset_x_px: float = 0.0
    center_offset_x_norm: float = 0.0
    area_ratio: float = 0.0


def make_warmup_frame(height: int = 480, width: int = 640) -> np.ndarray:
    """Synthetic 2-block frame so CUDA NMS & mask kernels are fully pre-warmed at startup."""
    frame = np.full((height, width, 3), 40, dtype=np.uint8)
    bw, bh = max(40, width // 5), max(40, height // 4)
    cv2.rectangle(frame, (width // 6, height // 3), (width // 6 + bw, height // 3 + bh), (200, 70, 20), -1)
    cv2.rectangle(frame, (width // 2 + 20, height // 3), (width // 2 + 20 + bw, height // 3 + bh), (20, 25, 200), -1)
    return frame


def extract_roi_mask_from_tensor(
    masks_t,
    idx: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_w: int,
    frame_h: int,
) -> Optional[np.ndarray]:
    """
    Fast ROI mask extraction supporting both retina_masks=False (proto resolution, e.g. 120x160)
    and retina_masks=True (full frame resolution). Uses bilinear upsampling on the tiny ROI
    probability map before thresholding to preserve smooth straight cube edges without full-frame GPU upsampling.
    """
    if masks_t is None or idx >= masks_t.shape[0]:
        return None
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None

    mh, mw = int(masks_t.shape[-2]), int(masks_t.shape[-1])
    if (mh, mw) == (frame_h, frame_w):
        crop = masks_t[idx, y1:y2, x1:x2]
        return ((crop > 0.5).cpu().numpy().astype(np.uint8)) * 255

    # Exact Ultralytics symmetric letterbox mapping from (frame_h, frame_w) -> (mh, mw)
    gain = min(float(mh) / float(max(1, frame_h)), float(mw) / float(max(1, frame_w)))
    pad_x = (mw - frame_w * gain) * 0.5
    pad_y = (mh - frame_h * gain) * 0.5

    mx1 = max(0, min(mw - 1, int(math.floor(x1 * gain + pad_x))))
    my1 = max(0, min(mh - 1, int(math.floor(y1 * gain + pad_y))))
    mx2 = max(mx1 + 1, min(mw, int(math.ceil(x2 * gain + pad_x))))
    my2 = max(my1 + 1, min(mh, int(math.ceil(y2 * gain + pad_y))))

    prob_small = masks_t[idx, my1:my2, mx1:mx2].float().cpu().numpy()
    if prob_small.size == 0:
        return None
    prob_roi = cv2.resize(prob_small, (bw, bh), interpolation=cv2.INTER_LINEAR)
    return (prob_roi > 0.5).astype(np.uint8) * 255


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


def matches_target_class(class_name: str, target_filter: str) -> bool:
    flt = (target_filter or "").strip().lower()
    if flt in ("", "all", "*", "any"):
        return True
    low = (class_name or "").strip().lower()
    if low == flt:
        return True
    if flt in ("biru", "blue") and ("biru" in low or "blue" in low):
        return True
    if flt in ("merah", "red") and ("merah" in low or "red" in low):
        return True
    if flt in ("sky", "skyblock") and "sky" in low:
        return True
    return False


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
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


def get_obs_mask_roi(obs: BlockObs, frame_h: int, frame_w: int) -> Tuple[Optional[np.ndarray], int, int, int, int]:
    ref_box = obs.mask_bbox if obs.mask_bbox is not None else obs.bbox
    x, y, w, h = ref_box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame_w, x + w), min(frame_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return None, x1, y1, x2, y2
    rw, rh = x2 - x1, y2 - y1
    if obs.mask_roi is not None:
        mh, mw = obs.mask_roi.shape[:2]
        if (mh, mw) == (rh, rw):
            return obs.mask_roi, x1, y1, x2, y2
        ch, cw = min(mh, rh), min(mw, rw)
        if ch > 0 and cw > 0:
            return obs.mask_roi[:ch, :cw], x1, y1, x1 + cw, y1 + ch
    if obs.mask is not None:
        if obs.mask.shape[:2] == (frame_h, frame_w):
            return obs.mask[y1:y2, x1:x2], x1, y1, x2, y2
        mh, mw = obs.mask.shape[:2]
        if (mh, mw) == (rh, rw):
            return obs.mask, x1, y1, x2, y2
    return None, x1, y1, x2, y2


def compute_mask_geometry(
    mask_roi: np.ndarray,
    poly_epsilon_ratio: float = 0.028,
) -> Tuple[float, float, float, int, float, float, Optional[np.ndarray]]:
    """
    Return (solidity, rectangularity, aspect_ratio, poly_vertices, defect_ratio, waviness, convex_hull)
    of the primary external contour in mask_roi.
    """
    contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0, 1.0, 0, 1.0, 9.9, None

    cnt = max(contours, key=cv2.contourArea)
    cnt_area = float(cv2.contourArea(cnt))
    if cnt_area <= 1.0:
        px_area = float(cv2.countNonZero(mask_roi))
        h, w = mask_roi.shape[:2]
        box_area = float(max(1, h * w))
        ar = float(max(h, w)) / float(max(1, min(h, w)))
        rect_est = min(1.0, px_area / box_area)
        return rect_est, rect_est, ar, 0, 0.0, 1.0, None

    perim = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))
    solidity = min(1.0, cnt_area / hull_area) if hull_area > 1e-3 else 1.0
    waviness = perim / hull_perim if hull_perim > 1e-3 else 1.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    if rw <= 1e-3 or rh <= 1e-3:
        _, _, bw, bh = cv2.boundingRect(cnt)
        rw, rh = float(max(1, bw)), float(max(1, bh))

    rect_area = float(rw * rh)
    rectangularity = min(1.0, cnt_area / rect_area) if rect_area > 1e-3 else 0.0
    short_side = max(1.0, min(rw, rh))
    long_side = max(rw, rh)
    aspect_ratio = float(long_side / short_side)

    poly = cv2.approxPolyDP(cnt, max(1e-3, poly_epsilon_ratio * perim), True)
    poly_vertices = int(len(poly))

    defect_ratio = 0.0
    if len(cnt) > 3:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) > 3:
            try:
                defs = cv2.convexityDefects(cnt, hull_idx)
                if defs is not None and defs.size > 0:
                    max_depth_px = float(np.max(defs.reshape(-1, 4)[:, 3])) / 256.0
                    defect_ratio = max_depth_px / short_side
            except cv2.error:
                defect_ratio = 0.0

    return (
        float(solidity),
        float(rectangularity),
        float(aspect_ratio),
        poly_vertices,
        float(defect_ratio),
        float(waviness),
        hull,
    )


def suppress_overlapping_blocks(
    observations: List[BlockObs],
    sky_id: int,
    earth_ids: set,
    cfg: HsvConfig,
) -> List[BlockObs]:
    n = len(observations)
    if n <= 1:
        return observations

    suppressed = [False] * n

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


def verify_hsv_and_geometry(
    frame_bgr: np.ndarray,
    observations: List[BlockObs],
    class_names: Dict[int, str],
    hsv_cfg: HsvConfig,
    shape_cfg: ShapeConfig,
) -> Tuple[List[BlockObs], List[BlockObs]]:
    """
    Stage 2 Hybrid Verification Gate:
      - Evaluates strict 3D-cube 2D-projection polygon geometry (area, ROI, solidity, rotated rectangularity,
        aspect ratio, 4-6 straight vertices, convexity defect depth, and perimeter waviness)
      - Evaluates calibrated per-mask HSV red/blue ratios, interior anti-white-logo / hull-fill purity,
        Sky-vs-Earth disambiguation, and rejects non-block objects
      - Suppresses Sky/Earth containment & cross-class heavy overlaps
    Returns (accepted_observations, rejected_observations).
    """
    if not observations:
        return [], []

    H, W = frame_bgr.shape[:2]
    frame_area = float(max(1, H * W))
    blue_id, red_id, sky_id = resolve_block_classes(class_names)
    known_ids = {cid for cid in (blue_id, red_id, sky_id) if cid >= 0}
    earth_ids = {cid for cid in (blue_id, red_id) if cid >= 0}
    min_px = max(1, hsv_cfg.min_mask_pixels)

    accepted: List[BlockObs] = []
    rejected: List[BlockObs] = []

    for obs in observations:
        mask_roi, x1, y1, x2, y2 = get_obs_mask_roi(obs, H, W)
        if x2 <= x1 or y2 <= y1:
            obs.rejected_reason = "shape:empty_bbox"
            rejected.append(obs)
            continue

        mask_px = int(cv2.countNonZero(mask_roi)) if mask_roi is not None else 0
        obs.area_ratio = float(mask_px) / frame_area if mask_px > 0 else float((x2 - x1) * (y2 - y1)) / frame_area

        hull = None
        if mask_roi is not None and mask_px >= min_px:
            (
                obs.solidity,
                obs.rectangularity,
                obs.aspect_ratio,
                obs.poly_vertices,
                obs.defect_ratio,
                obs.waviness,
                hull,
            ) = compute_mask_geometry(mask_roi, shape_cfg.poly_epsilon_ratio)
        else:
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            obs.solidity = 0.0
            obs.rectangularity = 0.0
            obs.aspect_ratio = float(max(bw, bh)) / float(min(bw, bh))
            obs.poly_vertices = 0
            obs.defect_ratio = 1.0
            obs.waviness = 9.9

        # 2A. Strict Cube Polygon / Geometry Gate
        if shape_cfg.enable:
            v_norm = obs.v_px / float(max(1, H))
            if v_norm < shape_cfg.roi_y_min_ratio or v_norm > shape_cfg.roi_y_max_ratio:
                obs.rejected_reason = "shape:roi"
                rejected.append(obs)
                continue
            if mask_roi is None or mask_px < min_px or obs.area_ratio < shape_cfg.min_area_ratio:
                obs.rejected_reason = "shape:min_area"
                rejected.append(obs)
                continue
            if obs.area_ratio > shape_cfg.max_area_ratio:
                obs.rejected_reason = "shape:max_area"
                rejected.append(obs)
                continue
            if obs.solidity < shape_cfg.min_solidity:
                obs.rejected_reason = f"shape:sol({obs.solidity:.2f})"
                rejected.append(obs)
                continue
            if obs.rectangularity < shape_cfg.min_rectangularity:
                obs.rejected_reason = f"shape:rect({obs.rectangularity:.2f})"
                rejected.append(obs)
                continue
            if obs.aspect_ratio > shape_cfg.max_aspect_ratio:
                obs.rejected_reason = f"shape:ar({obs.aspect_ratio:.2f})"
                rejected.append(obs)
                continue
            if obs.poly_vertices < shape_cfg.min_poly_vertices or obs.poly_vertices > shape_cfg.max_poly_vertices:
                obs.rejected_reason = f"shape:verts({obs.poly_vertices})"
                rejected.append(obs)
                continue
            if obs.defect_ratio > shape_cfg.max_convexity_defect_ratio:
                obs.rejected_reason = f"shape:def({obs.defect_ratio:.2f})"
                rejected.append(obs)
                continue
            if obs.waviness > shape_cfg.max_perimeter_waviness:
                obs.rejected_reason = f"shape:wav({obs.waviness:.2f})"
                rejected.append(obs)
                continue

        # 2B. Calibrated Per-Mask HSV Verification, Anti-White-Logo & Disambiguation Gate
        if hsv_cfg.enable and known_ids and obs.class_id in known_ids:
            if mask_roi is None or mask_px < min_px:
                if hsv_cfg.reject_unverified:
                    obs.rejected_reason = "hsv:small_mask"
                    rejected.append(obs)
                    continue
            else:
                hsv_roi = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
                red1 = cv2.inRange(hsv_roi, (0, hsv_cfg.red_s_min, hsv_cfg.red_v_min), (hsv_cfg.red_h1_max, 255, 255))
                red2 = cv2.inRange(
                    hsv_roi, (hsv_cfg.red_h2_min, hsv_cfg.red_s_min, hsv_cfg.red_v_min), (180, 255, 255)
                )
                red_mask = cv2.bitwise_and(cv2.bitwise_or(red1, red2), mask_roi)
                blue_mask = cv2.bitwise_and(
                    cv2.inRange(
                        hsv_roi,
                        (hsv_cfg.blue_h_min, hsv_cfg.blue_s_min, hsv_cfg.blue_v_min),
                        (hsv_cfg.blue_h_max, 255, 255),
                    ),
                    mask_roi,
                )

                red_px = int(cv2.countNonZero(red_mask))
                blue_px = int(cv2.countNonZero(blue_mask))
                obs.red_ratio = float(red_px) / float(mask_px)
                obs.blue_ratio = float(blue_px) / float(mask_px)

                # Check interior solid-face purity inside convex hull (catches white-logo KFS boxes)
                if hull is not None:
                    hull_mask = np.zeros_like(mask_roi)
                    cv2.drawContours(hull_mask, [hull], -1, 255, -1)
                    hull_px = max(1, int(cv2.countNonZero(hull_mask)))
                else:
                    hull_mask = mask_roi
                    hull_px = mask_px

                white_mask = cv2.bitwise_and(
                    cv2.inRange(hsv_roi, (0, 0, hsv_cfg.white_v_min), (180, hsv_cfg.white_s_max, 255)),
                    hull_mask,
                )
                obs.white_ratio = float(cv2.countNonZero(white_mask)) / float(hull_px)
                obs.hull_color_fill = float(red_px + blue_px) / float(hull_px)

                if hsv_cfg.reject_unverified:
                    if obs.white_ratio > hsv_cfg.max_white_ratio:
                        obs.rejected_reason = f"hsv:white({obs.white_ratio*100:.0f}%)"
                        rejected.append(obs)
                        continue
                    if obs.hull_color_fill < hsv_cfg.min_hull_color_fill:
                        obs.rejected_reason = f"hsv:fill({obs.hull_color_fill*100:.0f}%)"
                        rejected.append(obs)
                        continue

                verified_class = -1
                if (
                    sky_id >= 0
                    and obs.red_ratio >= hsv_cfg.sky_min_red_ratio
                    and obs.blue_ratio >= hsv_cfg.sky_min_blue_ratio
                ):
                    verified_class = sky_id
                elif (
                    blue_id >= 0
                    and obs.blue_ratio >= hsv_cfg.earth_min_primary_ratio
                    and obs.red_ratio < hsv_cfg.earth_max_opposite_ratio
                ):
                    verified_class = blue_id
                elif (
                    red_id >= 0
                    and obs.red_ratio >= hsv_cfg.earth_min_primary_ratio
                    and obs.blue_ratio < hsv_cfg.earth_max_opposite_ratio
                ):
                    verified_class = red_id

                if verified_class < 0:
                    if hsv_cfg.reject_unverified:
                        obs.rejected_reason = f"hsv:color(R{obs.red_ratio*100:.0f}/B{obs.blue_ratio*100:.0f})"
                        rejected.append(obs)
                        continue
                elif verified_class != obs.class_id:
                    # Guard against non-cubic objects (e.g. blue bottle cap) misclassified as skyblock then relabeled
                    if (
                        hsv_cfg.reject_unverified
                        and obs.original_class_id == sky_id
                        and verified_class in earth_ids
                        and obs.rectangularity < hsv_cfg.relabel_min_rectangularity
                    ):
                        obs.rejected_reason = f"hsv:relabel_guard({obs.rectangularity:.2f})"
                        rejected.append(obs)
                        continue

                    obs.class_id = verified_class
                    obs.class_name = class_names.get(verified_class, str(verified_class))
                    obs.relabeled = True

        accepted.append(obs)

    if hsv_cfg.enable and len(accepted) > 1:
        accepted = suppress_overlapping_blocks(accepted, sky_id, earth_ids, hsv_cfg)

    return accepted, rejected


@dataclass
class _TrackEntry:
    track_id: int
    class_id: int
    class_name: str
    u_px: float
    v_px: float
    bbox: Tuple[float, float, float, float]
    area_ratio: float
    confidence: float
    consecutive_hits: int
    total_hits: int
    missed_frames: int
    confirmed: bool
    last_seen_t: float
    class_history: Deque[int]


class BlockTracker:
    """Multi-object temporal confirmation tracker with EMA position smoothing."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self._tracks: Dict[int, _TrackEntry] = {}
        self._next_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        detections: List[BlockObs],
        class_names: Dict[int, str],
        now_t: float,
    ) -> Tuple[List[BlockObs], List[BlockObs]]:
        """
        Matches frame detections to active tracks.
        Returns (confirmed_observations, tentative_observations).
        """
        if not self.cfg.enable:
            for obs in detections:
                obs.track_id = -1
                obs.confirmed = True
                obs.hits = 1
            return detections, []

        track_ids = list(self._tracks.keys())
        matched_tracks: set = set()
        matched_dets: set = set()

        pairs: List[Tuple[float, int, int]] = []
        max_dist = max(1.0, self.cfg.max_match_dist_px)

        for tid in track_ids:
            tr = self._tracks[tid]
            tr_box_int = (round(tr.bbox[0]), round(tr.bbox[1]), round(tr.bbox[2]), round(tr.bbox[3]))
            for di, det in enumerate(detections):
                iou_val = box_iou(tr_box_int, det.bbox)
                dist = math.hypot(det.u_px - tr.u_px, det.v_px - tr.v_px)
                if iou_val < self.cfg.min_match_iou and dist > max_dist:
                    continue
                same_cls = tr.class_id == det.class_id
                dist_score = max(0.0, 1.0 - dist / max_dist)
                score = 2.0 * iou_val + dist_score + (0.35 if same_cls else 0.0)
                pairs.append((score, tid, di))

        pairs.sort(key=lambda item: item[0], reverse=True)

        alpha = min(1.0, max(0.05, self.cfg.ema_alpha))
        need_hits = max(1, self.cfg.confirm_frames)

        confirmed_out: List[BlockObs] = []
        tentative_out: List[BlockObs] = []

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)

            tr = self._tracks[tid]
            det = detections[di]

            tr.consecutive_hits += 1
            tr.total_hits += 1
            tr.missed_frames = 0
            tr.last_seen_t = now_t
            tr.u_px = alpha * det.u_px + (1.0 - alpha) * tr.u_px
            tr.v_px = alpha * det.v_px + (1.0 - alpha) * tr.v_px
            tr.bbox = (
                alpha * det.bbox[0] + (1.0 - alpha) * tr.bbox[0],
                alpha * det.bbox[1] + (1.0 - alpha) * tr.bbox[1],
                alpha * det.bbox[2] + (1.0 - alpha) * tr.bbox[2],
                alpha * det.bbox[3] + (1.0 - alpha) * tr.bbox[3],
            )
            tr.area_ratio = alpha * det.area_ratio + (1.0 - alpha) * tr.area_ratio
            tr.confidence = det.confidence

            tr.class_history.append(det.class_id)
            counts = Counter(tr.class_history)
            best_cls, best_cnt = counts.most_common(1)[0]
            if counts[det.class_id] == best_cnt:
                best_cls = det.class_id
            tr.class_id = best_cls
            tr.class_name = class_names.get(best_cls, det.class_name)

            if tr.consecutive_hits >= need_hits:
                tr.confirmed = True

            det.track_id = tr.track_id
            det.u_px = float(tr.u_px)
            det.v_px = float(tr.v_px)
            det.bbox = (
                int(round(tr.bbox[0])),
                int(round(tr.bbox[1])),
                max(1, int(round(tr.bbox[2]))),
                max(1, int(round(tr.bbox[3]))),
            )
            if tr.class_id != det.class_id:
                det.class_id = tr.class_id
                det.class_name = tr.class_name
                det.relabeled = det.class_id != det.original_class_id
            det.confirmed = tr.confirmed
            det.hits = tr.total_hits

            if tr.confirmed:
                confirmed_out.append(det)
            else:
                det.rejected_reason = f"tentative({tr.consecutive_hits}/{need_hits})"
                tentative_out.append(det)

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            is_conf = need_hits <= 1
            hist: Deque[int] = deque([det.class_id], maxlen=5)
            self._tracks[tid] = _TrackEntry(
                track_id=tid,
                class_id=det.class_id,
                class_name=det.class_name,
                u_px=det.u_px,
                v_px=det.v_px,
                bbox=(float(det.bbox[0]), float(det.bbox[1]), float(det.bbox[2]), float(det.bbox[3])),
                area_ratio=det.area_ratio,
                confidence=det.confidence,
                consecutive_hits=1,
                total_hits=1,
                missed_frames=0,
                confirmed=is_conf,
                last_seen_t=now_t,
                class_history=hist,
            )
            det.track_id = tid
            det.confirmed = is_conf
            det.hits = 1
            if is_conf:
                confirmed_out.append(det)
            else:
                det.rejected_reason = f"tentative(1/{need_hits})"
                tentative_out.append(det)

        expired: List[int] = []
        for tid in track_ids:
            if tid in matched_tracks:
                continue
            tr = self._tracks[tid]
            tr.missed_frames += 1
            tr.consecutive_hits = 0
            if tr.missed_frames > self.cfg.max_missed_frames:
                expired.append(tid)

        for tid in expired:
            del self._tracks[tid]

        confirmed_out.sort(key=lambda o: o.track_id)
        return confirmed_out, tentative_out


class TargetLocker:
    """
    Single-Target Lock Engine:
      - Selects 1 primary target among confirmed blocks based on closeness (area) & centerline alignment.
      - Maintains sticky lock on that track_id across frames (no jumping to newly appearing distractors).
      - Coasts across short occlusions/blur up to coast_timeout_ms before releasing.
    """

    def __init__(self, cfg: LockConfig) -> None:
        self.cfg = cfg
        self._locked_id: int = -1
        self._last_seen_t: float = 0.0
        self._last_state: LockedTargetState = LockedTargetState()

    @property
    def target_class(self) -> str:
        return self.cfg.target_class

    def set_target_class(self, target_class: str) -> None:
        new_cls = (target_class or "all").strip()
        self.cfg.target_class = new_cls
        if self._locked_id >= 0 and not matches_target_class(self._last_state.class_name, new_cls):
            self.reset()

    def reset(self) -> None:
        self._locked_id = -1
        self._last_seen_t = 0.0
        self._last_state = LockedTargetState()

    def _score_candidate(self, obs: BlockObs, frame_w: int) -> float:
        half_w = max(1.0, frame_w * 0.5)
        center_err = abs(obs.u_px - half_w) / half_w
        size_term = math.sqrt(max(0.0, obs.area_ratio))
        return self.cfg.size_weight * size_term - self.cfg.center_weight * center_err

    def _build_state(self, obs: BlockObs, frame_w: int, coasting: bool) -> LockedTargetState:
        half_w = max(1.0, frame_w * 0.5)
        offset_px = float(obs.u_px - half_w)
        offset_norm = float(max(-1.0, min(1.0, offset_px / half_w)))
        return LockedTargetState(
            locked=True,
            coasting=coasting,
            track_id=obs.track_id,
            class_id=obs.class_id,
            class_name=obs.class_name,
            confidence=obs.confidence,
            bbox=obs.bbox,
            u_px=obs.u_px,
            v_px=obs.v_px,
            center_offset_x_px=offset_px,
            center_offset_x_norm=offset_norm,
            area_ratio=obs.area_ratio,
        )

    def update(
        self,
        confirmed_obs: List[BlockObs],
        frame_w: int,
        frame_h: int,
        now_t: float,
    ) -> LockedTargetState:
        for obs in confirmed_obs:
            obs.is_locked = False

        if not self.cfg.enable:
            self.reset()
            return LockedTargetState()

        eligible = [o for o in confirmed_obs if matches_target_class(o.class_name, self.cfg.target_class)]

        if self._locked_id >= 0:
            for obs in eligible:
                if obs.track_id >= 0 and obs.track_id == self._locked_id:
                    obs.is_locked = True
                    self._last_seen_t = now_t
                    self._last_state = self._build_state(obs, frame_w, coasting=False)
                    return self._last_state

            elapsed_ms = (now_t - self._last_seen_t) * 1000.0
            if (
                elapsed_ms <= self.cfg.coast_timeout_ms
                and matches_target_class(self._last_state.class_name, self.cfg.target_class)
            ):
                self._last_state.coasting = True
                self._last_state.locked = True
                return self._last_state

            self.reset()

        if not eligible:
            return LockedTargetState()

        best_obs = max(eligible, key=lambda o: self._score_candidate(o, frame_w))
        best_obs.is_locked = True
        self._locked_id = best_obs.track_id
        self._last_seen_t = now_t
        self._last_state = self._build_state(best_obs, frame_w, coasting=False)
        return self._last_state


def detect_transfer_area(frame_bgr: np.ndarray, cfg: TransferAreaCfg, morph_kernel: np.ndarray) -> TransferAreaRes:
    res = TransferAreaRes()
    if not cfg.enable or frame_bgr.size == 0:
        return res

    H, W = frame_bgr.shape[:2]
    scale = max(0.1, min(1.0, cfg.downscale_factor))
    if scale < 0.99:
        sw, sh = max(16, round(W * scale)), max(16, round(H * scale))
        src = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        src = frame_bgr

    hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (cfg.yellow_h_min, cfg.yellow_s_min, cfg.yellow_v_min), (cfg.yellow_h_max, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return res

    best = max(contours, key=cv2.contourArea)
    area_ratio = float(cv2.contourArea(best)) / float(src.shape[0] * src.shape[1])
    if area_ratio < cfg.min_area_ratio:
        return res

    inv_sx = float(W) / float(src.shape[1])
    inv_sy = float(H) / float(src.shape[0])
    sx, sy, sw, sh = cv2.boundingRect(best)
    bx = max(0, min(W - 1, round(sx * inv_sx)))
    by = max(0, min(H - 1, round(sy * inv_sy)))
    bw = min(W - bx, round(sw * inv_sx))
    bh = min(H - by, round(sh * inv_sy))

    mom = cv2.moments(best)
    if mom["m00"] > 1e-6:
        cx = float((mom["m10"] / mom["m00"]) * inv_sx)
        cy = float((mom["m01"] / mom["m00"]) * inv_sy)
    else:
        cx, cy = bx + bw * 0.5, by + bh * 0.5

    scaled_cnt = best.astype(np.float32)
    scaled_cnt[:, 0, 0] = np.clip(np.round(scaled_cnt[:, 0, 0] * inv_sx), 0, W - 1)
    scaled_cnt[:, 0, 1] = np.clip(np.round(scaled_cnt[:, 0, 1] * inv_sy), 0, H - 1)

    res.detected = True
    res.bbox = (bx, by, bw, bh)
    res.centroid = (cx, cy)
    res.area_ratio = area_ratio
    res.contour = scaled_cnt.astype(np.int32)
    return res


def class_color_bgr(name: str) -> Tuple[int, int, int]:
    low = name.lower()
    if "sky" in low:
        return (255, 0, 255)
    if "biru" in low or "blue" in low:
        return (255, 140, 0)
    if "merah" in low or "red" in low:
        return (40, 40, 255)
    return (0, 255, 0)


def draw_hybrid_debug_overlay(
    canvas: np.ndarray,
    observations: List[BlockObs],
    lock_state: LockedTargetState,
    ta: TransferAreaRes,
    fps: float,
    latency_ms: float,
    device_label: str,
    target_class_filter: str = "all",
    rejected_obs: Optional[List[BlockObs]] = None,
) -> None:
    """Fast debug overlay renderer without full-ROI np.full_like heap allocations."""
    H, W = canvas.shape[:2]
    mid_x = W // 2

    cv2.line(canvas, (mid_x, 36), (mid_x, H - 8), (80, 80, 80), 1)

    if ta.detected and ta.contour is not None:
        cv2.drawContours(canvas, [ta.contour], 0, (0, 255, 255), 2)
        cv2.drawMarker(
            canvas,
            (round(ta.centroid[0]), round(ta.centroid[1])),
            (0, 255, 255),
            cv2.MARKER_DIAMOND,
            12,
            2,
        )

    if rejected_obs:
        for r_obs in rejected_obs:
            rx, ry, rw, rh = r_obs.bbox
            rx1, ry1 = max(0, rx), max(0, ry)
            rx2, ry2 = min(W, rx + rw), min(H, ry + rh)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            rej_col = (150, 150, 150) if not r_obs.rejected_reason.startswith("tentative") else (0, 200, 200)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), rej_col, 1)
            cv2.putText(
                canvas,
                r_obs.rejected_reason,
                (rx1 + 2, max(14, ry1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                rej_col,
                1,
                cv2.LINE_AA,
            )

    for obs in observations:
        color = class_color_bgr(obs.class_name)
        mask_roi, x1, y1, x2, y2 = get_obs_mask_roi(obs, H, W)
        if x2 <= x1 or y2 <= y1:
            continue

        if mask_roi is not None:
            contours, _ = cv2.findContours(
                mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1)
            )
            if contours:
                sub_roi = canvas[y1:y2:2, x1:x2:2]
                sub_mask = mask_roi[::2, ::2] > 0
                if sub_roi.size > 0 and np.any(sub_mask):
                    c_arr = np.array(color, dtype=np.uint16)
                    sub_roi[sub_mask] = ((sub_roi[sub_mask].astype(np.uint16) * 3 + c_arr) >> 2).astype(np.uint8)
                cv2.drawContours(canvas, contours, -1, color, 2)

        box_thick = 3 if obs.is_locked else 2
        box_col = (0, 230, 255) if obs.is_locked else color
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_col, box_thick)

        cx = int(np.clip(round(obs.u_px), 0, W - 1))
        cy = int(np.clip(round(obs.v_px), 0, H - 1))
        if obs.centroid_source == "mask":
            cv2.circle(canvas, (cx, cy), 5, (0, 255, 0), -1)
            cv2.drawMarker(canvas, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        else:
            cv2.drawMarker(canvas, (cx, cy), (0, 165, 255), cv2.MARKER_TILTED_CROSS, 12, 2)

        id_prefix = f"#{obs.track_id} " if obs.track_id >= 0 else ""
        lock_tag = " [LOCK]" if obs.is_locked else ""
        if obs.relabeled:
            line1 = f"{id_prefix}{obs.class_name} {obs.confidence:.2f} (YOLO:{obs.original_class_name}){lock_tag}"
        else:
            line1 = f"{id_prefix}{obs.class_name} {obs.confidence:.2f}{lock_tag}"
        line2 = (
            f"R:{obs.red_ratio * 100:.0f}% B:{obs.blue_ratio * 100:.0f}% "
            f"V:{obs.poly_vertices} S:{obs.solidity:.2f} Rc:{obs.rectangularity:.2f}"
        )

        (w1, h1), b1 = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        (w2, h2), b2 = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        bg_w = max(w1, w2) + 8
        bg_h = h1 + h2 + b1 + b2 + 10
        tx = max(0, min(x1, W - bg_w))
        ty = y1 - bg_h - 2
        if ty < 0:
            ty = min(y1 + 2, max(0, H - bg_h))

        cv2.rectangle(canvas, (tx, ty), (min(W, tx + bg_w), min(H, ty + bg_h)), box_col, -1)
        cv2.putText(canvas, line1, (tx + 4, ty + h1 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(
            canvas, line2, (tx + 4, ty + h1 + b1 + h2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA
        )

    if lock_state.locked:
        lx = int(np.clip(round(lock_state.u_px), 0, W - 1))
        ly = int(np.clip(round(lock_state.v_px), 0, H - 1))
        ret_col = (0, 165, 255) if lock_state.coasting else (0, 240, 255)
        cv2.circle(canvas, (lx, ly), 16, ret_col, 2)
        cv2.line(canvas, (mid_x, ly), (lx, ly), ret_col, 2)
        if lock_state.coasting:
            bx, by, bw, bh = lock_state.bbox
            cv2.rectangle(canvas, (max(0, bx), max(0, by)), (min(W, bx + bw), min(H, by + bh)), ret_col, 1)
            cv2.putText(
                canvas,
                f"COAST #{lock_state.track_id}",
                (lx + 18, max(20, ly)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                ret_col,
                1,
                cv2.LINE_AA,
            )

    lock_hud = (
        f"LOCK:#{lock_state.track_id}({lock_state.class_name} dx={lock_state.center_offset_x_px:+.0f}px"
        f"{' COAST' if lock_state.coasting else ''})"
        if lock_state.locked
        else f"LOCK:NONE(flt={target_class_filter})"
    )
    hud = f"FPS:{fps:.1f} | Lat:{latency_ms:.1f}ms | Obj:{len(observations)} | {lock_hud} | {device_label}"
    (hw, hh), hb = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.rectangle(canvas, (6, 6), (min(W, 18 + hw), min(H, 16 + hh + hb)), (0, 0, 0), -1)
    hud_col = (0, 240, 255) if lock_state.locked else (0, 255, 0)
    cv2.putText(canvas, hud, (12, 11 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.46, hud_col, 1, cv2.LINE_AA)
