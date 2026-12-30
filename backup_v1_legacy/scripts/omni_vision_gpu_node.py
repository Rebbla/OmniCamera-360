#!/home/pilja/Documents/OmniCameraHSV/.venv_gpu/bin/python
"""
ROS 2 GPU Vision Node for package_vision (NVIDIA CUDA FP16 via Ultralytics best.pt).

Implements the exact same ROS 2 I/O contract, per-mask HSV disambiguation,
centroid fallback, VR-05 debug overlay, optional VR-06 Transfer Area, and
camera-disconnect /diagnostics watchdog as the C++ OpenVINO omni_vision_node.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
import torch
import yaml
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String
from ultralytics import YOLO

from package_vision.msg import BBoxPx, BlockDetection, BlockDetectionArray, TransferArea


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
    mask: Optional[np.ndarray] = None


def imgmsg_to_bgr8(msg: Image) -> np.ndarray:
    """Convert ROS 2 sensor_msgs/Image to OpenCV BGR8 without cv_bridge C-ABI issues."""
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0 or not msg.data:
        return np.empty((0, 0, 3), dtype=np.uint8)

    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "bgr8":
        return buf.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3)).copy()
    if enc == "rgb8":
        rgb = buf.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        bgra = buf.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        rgba = buf.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    if enc in ("mono8", "8uc1"):
        gray = buf.reshape((h, msg.step))[:, :w]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported image encoding '{msg.encoding}' for BGR8 conversion")


def bgr8_to_imgmsg(frame: np.ndarray, header: Header) -> Image:
    msg = Image()
    msg.header = header
    msg.height = int(frame.shape[0])
    msg.width = int(frame.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(frame.shape[1] * 3)
    msg.data = frame.tobytes()
    return msg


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

    n = len(observations)
    if n <= 1:
        return observations

    suppressed = [False] * n
    earth_ids = {cid for cid in (blue_id, red_id) if cid >= 0}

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


def draw_debug_overlay(
    canvas: np.ndarray,
    observations: List[BlockObs],
    ta: TransferAreaRes,
    fps: float,
    latency_ms: float,
    device_label: str,
) -> None:
    H, W = canvas.shape[:2]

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
                contours, _ = cv2.findContours(
                    mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1)
                )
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
        cv2.putText(
            canvas, line2, (tx + 4, ty + h1 + b1 + h2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 1, cv2.LINE_AA
        )

    hud = f"FPS: {fps:.1f} | Lat: {latency_ms:.1f} ms | Obj: {len(observations)} | {W}x{H} | {device_label}"
    (hw, hh), hb = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(canvas, (8, 8), (min(W, 20 + hw), min(H, 18 + hh + hb)), (0, 0, 0), -1)
    cv2.putText(canvas, hud, (14, 13 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)


class OmniVisionGpuNode(Node):
    def __init__(self) -> None:
        super().__init__("omni_vision_node")

        pkg_share = get_package_share_directory("package_vision")
        default_cfg = os.path.join(pkg_share, "config", "omni_vision.yaml")
        default_pt = os.path.join(pkg_share, "models", "best.pt")

        config_file = self.declare_parameter("config_file", default_cfg).value
        yaml_cfg: dict = {}
        if config_file and os.path.isfile(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            yaml_cfg = raw.get("omni_vision_node", {}).get("ros__parameters", raw)

        def get_param(name: str, default):
            self.declare_parameter(name, default)
            val = self.get_parameter(name).value
            if "." in name:
                sec, key = name.split(".", 1)
                if sec in yaml_cfg and isinstance(yaml_cfg[sec], dict) and key in yaml_cfg[sec]:
                    if val == default:
                        return type(default)(yaml_cfg[sec][key])
            elif name in yaml_cfg and val == default:
                return type(default)(yaml_cfg[name])
            return val

        self.image_topic = get_param("image_topic", "/omni/image_raw")
        self.detections_topic = get_param("detections_topic", "/omni/detections")
        self.detections_json_topic = get_param("detections_json_topic", "/omni/detections_json")
        self.debug_image_topic = get_param("debug_image_topic", "/omni/debug_image")
        self.transfer_area_topic = get_param("transfer_area_topic", "/omni/transfer_area")

        pt_model_path = get_param("pt_model_path", "")
        model_path_param = get_param("model_path", "")
        if pt_model_path:
            self.model_path = pt_model_path
        elif model_path_param and (model_path_param.endswith(".pt") or model_path_param.endswith(".engine")):
            self.model_path = model_path_param
        else:
            self.model_path = default_pt

        self.conf = float(get_param("conf", 0.50))
        self.iou = float(get_param("iou", 0.45))
        self.max_detections = int(get_param("max_detections", 20))
        self.imgsz = int(get_param("imgsz", 640))
        self.image_qos_mode = get_param("image_qos", "best_effort")
        self.publish_debug = bool(get_param("publish_debug", True))
        self.publish_json = bool(get_param("publish_json", True))
        self.debug_qos_mode = get_param("debug_qos", "reliable")
        self.input_timeout_ms = float(get_param("input_timeout_ms", 1000.0))
        diagnostics_period_ms = float(get_param("diagnostics_period_ms", 250.0))

        self.hsv_cfg = HsvConfig(
            enable=bool(get_param("hsv_disambiguation.enable", True)),
            red_h1_max=int(get_param("hsv_disambiguation.red_h1_max", 10)),
            red_h2_min=int(get_param("hsv_disambiguation.red_h2_min", 165)),
            red_s_min=int(get_param("hsv_disambiguation.red_s_min", 70)),
            red_v_min=int(get_param("hsv_disambiguation.red_v_min", 50)),
            blue_h_min=int(get_param("hsv_disambiguation.blue_h_min", 95)),
            blue_h_max=int(get_param("hsv_disambiguation.blue_h_max", 130)),
            blue_s_min=int(get_param("hsv_disambiguation.blue_s_min", 70)),
            blue_v_min=int(get_param("hsv_disambiguation.blue_v_min", 50)),
            sky_min_red_ratio=float(get_param("hsv_disambiguation.sky_min_red_ratio", 0.15)),
            sky_min_blue_ratio=float(get_param("hsv_disambiguation.sky_min_blue_ratio", 0.15)),
            earth_min_primary_ratio=float(get_param("hsv_disambiguation.earth_min_primary_ratio", 0.30)),
            earth_max_opposite_ratio=float(get_param("hsv_disambiguation.earth_max_opposite_ratio", 0.08)),
            min_mask_pixels=int(get_param("hsv_disambiguation.min_mask_pixels", 20)),
            containment_ios_threshold=float(get_param("hsv_disambiguation.containment_ios_threshold", 0.60)),
            cross_class_iou_threshold=float(get_param("hsv_disambiguation.cross_class_iou_threshold", 0.55)),
        )

        self.ta_cfg = TransferAreaCfg(
            enable=bool(get_param("transfer_area.enable", False)),
            downscale_factor=float(get_param("transfer_area.downscale_factor", 0.5)),
            yellow_h_min=int(get_param("transfer_area.yellow_h_min", 18)),
            yellow_h_max=int(get_param("transfer_area.yellow_h_max", 35)),
            yellow_s_min=int(get_param("transfer_area.yellow_s_min", 80)),
            yellow_v_min=int(get_param("transfer_area.yellow_v_min", 70)),
            min_area_ratio=float(get_param("transfer_area.min_area_ratio", 0.02)),
        )
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        if not os.path.isfile(self.model_path):
            raise RuntimeError(f"Failed to load PyTorch/TensorRT model at '{self.model_path}': file not found")

        self.use_cuda = torch.cuda.is_available()
        self.device = 0 if self.use_cuda else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.use_cuda else "CPU"
        self.device_label = "CUDA FP16" if self.use_cuda else "CPU"

        self.model = YOLO(self.model_path)
        self.class_names: Dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        if not self.class_names:
            raise RuntimeError(f"Model at '{self.model_path}' has empty class names")

        self.predict_kwargs = {
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "max_det": self.max_detections,
            "device": self.device,
            "retina_masks": True,
            "verbose": False,
        }
        if self.use_cuda:
            self.predict_kwargs["quantize"] = "fp16"

        # Warmup GPU so first live frame is instant
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.model.predict(dummy, **self.predict_kwargs)

        cls_summary = ", ".join(f"{k}:{v}" for k, v in sorted(self.class_names.items()))
        self.get_logger().info(f"Loaded GPU model: {self.model_path}")
        self.get_logger().info(f"Inference device: {self.gpu_name} ({self.device_label}) | imgsz={self.imgsz}")
        self.get_logger().info(f"Classes ({len(self.class_names)}): [{cls_summary}]")
        self.get_logger().info(
            f"Topics: in='{self.image_topic}' | out='{self.detections_topic}' | "
            f"debug='{self.debug_image_topic}' (enabled={self.publish_debug}) | "
            f"transfer_area='{self.transfer_area_topic}' (enabled={self.ta_cfg.enable})"
        )

        # Publishers
        self.detections_pub = self.create_publisher(BlockDetectionArray, self.detections_topic, 10)
        self.detections_json_pub = (
            self.create_publisher(String, self.detections_json_topic, 10) if self.publish_json else None
        )
        self.debug_pub = None
        if self.publish_debug:
            dbg_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=(
                    ReliabilityPolicy.BEST_EFFORT
                    if self.debug_qos_mode == "best_effort"
                    else ReliabilityPolicy.RELIABLE
                ),
            )
            self.debug_pub = self.create_publisher(Image, self.debug_image_topic, dbg_qos)

        self.ta_pub = (
            self.create_publisher(TransferArea, self.transfer_area_topic, 10) if self.ta_cfg.enable else None
        )
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)

        # Subscriber (KeepLast(1) so GPU always runs on the freshest frame)
        img_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=(
                ReliabilityPolicy.RELIABLE
                if self.image_qos_mode == "reliable"
                else ReliabilityPolicy.BEST_EFFORT
            ),
        )
        self.image_sub = self.create_subscription(Image, self.image_topic, self.image_callback, img_qos)

        # Watchdog state
        self.has_received_frame = False
        self.stream_stalled = False
        self.last_frame_steady = 0.0
        self.last_header = Header()
        self.last_width = 0
        self.last_height = 0
        self.last_det_count = 0
        self.last_latency_ms = 0.0
        self.fps_ema = 0.0
        self.last_fps_t = time.perf_counter()

        self.watchdog_timer = self.create_timer(diagnostics_period_ms / 1000.0, self.watchdog_callback)

    def image_callback(self, msg: Image) -> None:
        t_start = time.perf_counter()
        try:
            frame = imgmsg_to_bgr8(msg)
        except Exception as exc:
            self.get_logger().warn(f"Image conversion failed ({msg.encoding}): {exc}")
            self._publish_diagnostics(DiagnosticStatus.WARN, "CONVERSION_ERROR", str(exc), -1.0)
            return

        if frame.size == 0:
            return

        recovered = self.stream_stalled
        self.has_received_frame = True
        self.stream_stalled = False
        self.last_frame_steady = t_start
        self.last_header = msg.header
        H, W = frame.shape[:2]
        self.last_width, self.last_height = W, H

        if recovered:
            self.get_logger().info(
                f"Input stream recovered on '{self.image_topic}' "
                f"(stamp={msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}, {W}x{H})"
            )

        results = self.model.predict(frame, **self.predict_kwargs)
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
                    mom = cv2.moments(mask_u8[y1:y2, x1:x2], binaryImage=True)
                    if mom["m00"] > 0.0:
                        u_px = x1 + mom["m10"] / mom["m00"]
                        v_px = y1 + mom["m01"] / mom["m00"]
                        src = "mask"

                cid = int(clss[idx])
                cname = self.class_names.get(cid, str(cid))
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

        observations = refine_hsv(frame, observations, self.class_names, self.hsv_cfg)

        out_msg = BlockDetectionArray()
        out_msg.header = msg.header
        out_msg.image_width = W
        out_msg.image_height = H
        json_dets = []

        for obs in observations:
            det = BlockDetection()
            det.class_id = obs.class_id
            det.class_name = obs.class_name
            det.original_class_id = obs.original_class_id
            det.original_class_name = obs.original_class_name
            det.confidence = obs.confidence
            det.bbox_px = BBoxPx(x=obs.bbox[0], y=obs.bbox[1], width=obs.bbox[2], height=obs.bbox[3])
            det.u_px = obs.u_px
            det.v_px = obs.v_px
            det.centroid_source = obs.centroid_source
            det.red_ratio = obs.red_ratio
            det.blue_ratio = obs.blue_ratio
            det.relabeled = obs.relabeled
            out_msg.detections.append(det)

            json_dets.append(
                {
                    "class_id": obs.class_id,
                    "class_name": obs.class_name,
                    "original_class_id": obs.original_class_id,
                    "original_class_name": obs.original_class_name,
                    "confidence": round(obs.confidence, 4),
                    "bbox_px": {"x": obs.bbox[0], "y": obs.bbox[1], "width": obs.bbox[2], "height": obs.bbox[3]},
                    "u_px": round(obs.u_px, 2),
                    "v_px": round(obs.v_px, 2),
                    "centroid_source": obs.centroid_source,
                    "red_ratio": round(obs.red_ratio, 4),
                    "blue_ratio": round(obs.blue_ratio, 4),
                    "relabeled": obs.relabeled,
                }
            )

        self.detections_pub.publish(out_msg)

        if self.publish_json and self.detections_json_pub is not None:
            payload = {
                "header": {
                    "stamp": {"sec": msg.header.stamp.sec, "nanosec": msg.header.stamp.nanosec},
                    "frame_id": msg.header.frame_id,
                },
                "image_width": W,
                "image_height": H,
                "detections": json_dets,
            }
            self.detections_json_pub.publish(String(data=json.dumps(payload, separators=(",", ":"))))

        ta_res = TransferAreaRes()
        if self.ta_cfg.enable:
            ta_res = detect_transfer_area(frame, self.ta_cfg, self.morph_kernel)
            if self.ta_pub is not None:
                ta_msg = TransferArea()
                ta_msg.header = msg.header
                ta_msg.detected = ta_res.detected
                ta_msg.bbox_px = BBoxPx(
                    x=ta_res.bbox[0], y=ta_res.bbox[1], width=ta_res.bbox[2], height=ta_res.bbox[3]
                )
                ta_msg.u_px = float(ta_res.centroid[0])
                ta_msg.v_px = float(ta_res.centroid[1])
                ta_msg.area_ratio = float(ta_res.area_ratio)
                self.ta_pub.publish(ta_msg)

        t_end = time.perf_counter()
        self.last_latency_ms = (t_end - t_start) * 1000.0
        self.last_det_count = len(observations)
        dt = t_end - self.last_fps_t
        self.last_fps_t = t_end
        if dt > 0.0:
            inst_fps = 1.0 / dt
            self.fps_ema = inst_fps if self.fps_ema == 0.0 else (0.9 * self.fps_ema + 0.1 * inst_fps)

        if self.publish_debug and self.debug_pub is not None:
            draw_debug_overlay(frame, observations, ta_res, self.fps_ema, self.last_latency_ms, self.device_label)
            self.debug_pub.publish(bgr8_to_imgmsg(frame, msg.header))

        if recovered:
            self._publish_diagnostics(DiagnosticStatus.OK, "RECOVERED", "Input stream recovered", 0.0)

    def watchdog_callback(self) -> None:
        if not self.has_received_frame:
            self._publish_diagnostics(
                DiagnosticStatus.WARN, "WAITING", f"Waiting for first frame on {self.image_topic}", -1.0
            )
            return

        elapsed_ms = (time.perf_counter() - self.last_frame_steady) * 1000.0
        if elapsed_ms > self.input_timeout_ms:
            if not self.stream_stalled:
                self.stream_stalled = True
                self.get_logger().warn(
                    f"Input stream stalled on '{self.image_topic}': {elapsed_ms:.1f} ms since last frame "
                    f"(timeout={self.input_timeout_ms:.1f} ms). Stopping /omni/detections until new frame arrives."
                )
            self._publish_diagnostics(
                DiagnosticStatus.ERROR,
                "STALLED",
                "Input stream stalled (camera disconnected or no frames within timeout)",
                elapsed_ms,
            )
        else:
            self._publish_diagnostics(DiagnosticStatus.OK, "OK", "Input stream active", elapsed_ms)

    def _publish_diagnostics(self, level: bytes, state: str, message: str, ms_since_last: float) -> None:
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        st = DiagnosticStatus()
        st.level = level
        st.name = "package_vision/omni_vision_node"
        st.message = message
        st.hardware_id = self.image_topic
        st.values = [
            KeyValue(key="state", value=state),
            KeyValue(key="backend", value=f"pytorch_{self.device_label}"),
            KeyValue(key="gpu", value=self.gpu_name),
            KeyValue(key="input_topic", value=self.image_topic),
            KeyValue(key="ms_since_last_frame", value=f"{ms_since_last:.1f}"),
            KeyValue(key="fps", value=f"{self.fps_ema:.1f}"),
            KeyValue(key="last_latency_ms", value=f"{self.last_latency_ms:.2f}"),
            KeyValue(key="last_detection_count", value=str(self.last_det_count)),
            KeyValue(key="resolution", value=f"{self.last_width}x{self.last_height}"),
        ]
        arr.status.append(st)
        self.diag_pub.publish(arr)


def main(args=None) -> int:
    rclpy.init(args=args)
    exit_code = 0
    node = None
    try:
        node = OmniVisionGpuNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] package_vision GPU node failure: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
