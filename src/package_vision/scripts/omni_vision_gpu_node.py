#!/home/pilja/Documents/OmniCameraHSV/.venv_gpu/bin/python
"""
ROS 2 GPU Hybrid Vision Node for package_vision (NVIDIA CUDA FP16 via Ultralytics best.pt).

Combines:
  - YOLOv8s-seg GPU inference (best.pt / best.engine, retina_masks=False + fast ROI mask decoding)
  - Strict per-mask HSV disambiguation + Anti-White-Logo & 4-6 Vertex Cube Polygon Filter
  - Multi-Object Temporal Confirmation Tracker (anti-flicker + persistent track_id)
  - Single-Target Lock Engine (/omni/locked_target + live class filter & reset topics)
  - Full backward compatibility with legacy v1 mode (legacy_v1_mode:=true)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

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
from std_msgs.msg import Empty, Header, String
from ultralytics import YOLO

from hybrid_vision_core import (
    BlockObs,
    BlockTracker,
    HsvConfig,
    LockConfig,
    LockedTargetState,
    ShapeConfig,
    TargetLocker,
    TrackerConfig,
    TransferAreaCfg,
    TransferAreaRes,
    detect_transfer_area,
    draw_hybrid_debug_overlay,
    extract_roi_mask_from_tensor,
    make_warmup_frame,
    verify_hsv_and_geometry,
)
from package_vision.msg import BBoxPx, BlockDetection, BlockDetectionArray, LockedTarget, TransferArea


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


class OmniVisionGpuNode(Node):
    def __init__(self) -> None:
        super().__init__("omni_vision_node")

        # Cap CPU threads so PyTorch & OpenCV do not starve desktop / ROS DDS / camera threads
        torch.set_num_threads(2)
        cv2.setNumThreads(2)

        pkg_share = get_package_share_directory("package_vision")
        default_cfg = os.path.join(pkg_share, "config", "omni_vision.yaml")
        default_pt = os.path.join(pkg_share, "models", "best.pt")

        config_file = self.declare_parameter("config_file", default_cfg).value
        yaml_cfg: dict = {}
        if config_file and os.path.isfile(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            yaml_cfg = raw.get("omni_vision_node", {}).get("ros__parameters", raw)

        overrides = self._parameter_overrides

        def get_param(name: str, default):
            self.declare_parameter(name, default)
            if name in overrides:
                return self.get_parameter(name).value
            if "." in name:
                sec, key = name.split(".", 1)
                if sec in yaml_cfg and isinstance(yaml_cfg[sec], dict) and key in yaml_cfg[sec]:
                    return type(default)(yaml_cfg[sec][key])
            elif name in yaml_cfg:
                return type(default)(yaml_cfg[name])
            return self.get_parameter(name).value

        self.image_topic = get_param("image_topic", "/omni/image_raw")
        self.detections_topic = get_param("detections_topic", "/omni/detections")
        self.detections_json_topic = get_param("detections_json_topic", "/omni/detections_json")
        self.debug_image_topic = get_param("debug_image_topic", "/omni/debug_image")
        self.transfer_area_topic = get_param("transfer_area_topic", "/omni/transfer_area")
        self.locked_target_topic = get_param("locked_target_topic", "/omni/locked_target")
        self.lock_target_class_topic = get_param("lock_target_class_topic", "/omni/lock_target_class")
        self.lock_reset_topic = get_param("lock_reset_topic", "/omni/lock_reset")
        self.legacy_v1_mode = bool(get_param("legacy_v1_mode", False))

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
            red_s_min=int(get_param("hsv_disambiguation.red_s_min", 105)),
            red_v_min=int(get_param("hsv_disambiguation.red_v_min", 85)),
            blue_h_min=int(get_param("hsv_disambiguation.blue_h_min", 95)),
            blue_h_max=int(get_param("hsv_disambiguation.blue_h_max", 130)),
            blue_s_min=int(get_param("hsv_disambiguation.blue_s_min", 130)),
            blue_v_min=int(get_param("hsv_disambiguation.blue_v_min", 95)),
            sky_min_red_ratio=float(get_param("hsv_disambiguation.sky_min_red_ratio", 0.15)),
            sky_min_blue_ratio=float(get_param("hsv_disambiguation.sky_min_blue_ratio", 0.15)),
            earth_min_primary_ratio=float(get_param("hsv_disambiguation.earth_min_primary_ratio", 0.60)),
            earth_max_opposite_ratio=float(get_param("hsv_disambiguation.earth_max_opposite_ratio", 0.08)),
            min_mask_pixels=int(get_param("hsv_disambiguation.min_mask_pixels", 20)),
            containment_ios_threshold=float(get_param("hsv_disambiguation.containment_ios_threshold", 0.60)),
            cross_class_iou_threshold=float(get_param("hsv_disambiguation.cross_class_iou_threshold", 0.55)),
            reject_unverified=bool(get_param("hsv_disambiguation.reject_unverified", True)),
            relabel_min_rectangularity=float(get_param("hsv_disambiguation.relabel_min_rectangularity", 0.78)),
            max_white_ratio=float(get_param("hsv_disambiguation.max_white_ratio", 0.12)),
            white_s_max=int(get_param("hsv_disambiguation.white_s_max", 55)),
            white_v_min=int(get_param("hsv_disambiguation.white_v_min", 140)),
            min_hull_color_fill=float(get_param("hsv_disambiguation.min_hull_color_fill", 0.65)),
        )

        self.shape_cfg = ShapeConfig(
            enable=bool(get_param("shape_filter.enable", True)),
            min_area_ratio=float(get_param("shape_filter.min_area_ratio", 0.0015)),
            max_area_ratio=float(get_param("shape_filter.max_area_ratio", 0.60)),
            min_solidity=float(get_param("shape_filter.min_solidity", 0.91)),
            min_rectangularity=float(get_param("shape_filter.min_rectangularity", 0.76)),
            max_aspect_ratio=float(get_param("shape_filter.max_aspect_ratio", 1.95)),
            min_poly_vertices=int(get_param("shape_filter.min_poly_vertices", 4)),
            max_poly_vertices=int(get_param("shape_filter.max_poly_vertices", 6)),
            poly_epsilon_ratio=float(get_param("shape_filter.poly_epsilon_ratio", 0.028)),
            max_convexity_defect_ratio=float(get_param("shape_filter.max_convexity_defect_ratio", 0.085)),
            max_perimeter_waviness=float(get_param("shape_filter.max_perimeter_waviness", 1.08)),
            roi_y_min_ratio=float(get_param("shape_filter.roi_y_min_ratio", 0.0)),
            roi_y_max_ratio=float(get_param("shape_filter.roi_y_max_ratio", 1.0)),
        )

        self.tracker_cfg = TrackerConfig(
            enable=bool(get_param("tracker.enable", True)),
            confirm_frames=int(get_param("tracker.confirm_frames", 4)),
            max_missed_frames=int(get_param("tracker.max_missed_frames", 8)),
            max_match_dist_px=float(get_param("tracker.max_match_dist_px", 110.0)),
            min_match_iou=float(get_param("tracker.min_match_iou", 0.15)),
            ema_alpha=float(get_param("tracker.ema_alpha", 0.65)),
        )

        self.lock_cfg = LockConfig(
            enable=bool(get_param("lock.enable", True)),
            target_class=str(get_param("lock.target_class", "all")),
            size_weight=float(get_param("lock.size_weight", 0.65)),
            center_weight=float(get_param("lock.center_weight", 0.35)),
            coast_timeout_ms=float(get_param("lock.coast_timeout_ms", 450.0)),
            show_rejected_debug=bool(get_param("lock.show_rejected_debug", True)),
        )

        if self.legacy_v1_mode:
            self.hsv_cfg.reject_unverified = False
            self.shape_cfg.enable = False
            self.tracker_cfg.enable = False
            self.lock_cfg.enable = False

        self.tracker = BlockTracker(self.tracker_cfg)
        self.locker = TargetLocker(self.lock_cfg)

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
            "retina_masks": False,
            "verbose": False,
        }
        if self.use_cuda:
            self.predict_kwargs["quantize"] = "fp16"

        # Pre-warm GPU with a synthetic 2-block frame so NMS & mask CUDA kernels are faulted in before live stream
        warm_img = make_warmup_frame(480, 640)
        with torch.inference_mode():
            for _ in range(2):
                self.model.predict(warm_img, **self.predict_kwargs)
        if self.use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

        cls_summary = ", ".join(f"{k}:{v}" for k, v in sorted(self.class_names.items()))
        mode_tag = "LEGACY_V1" if self.legacy_v1_mode else "HYBRID_LOCK_V2"
        self.get_logger().info(f"Loaded GPU model: {self.model_path} [{mode_tag}]")
        self.get_logger().info(f"Inference device: {self.gpu_name} ({self.device_label}) | imgsz={self.imgsz}")
        self.get_logger().info(f"Classes ({len(self.class_names)}): [{cls_summary}]")
        self.get_logger().info(
            f"Topics: in='{self.image_topic}' | out='{self.detections_topic}' | "
            f"lock='{self.locked_target_topic}' (flt='{self.locker.target_class}') | "
            f"debug='{self.debug_image_topic}' (enabled={self.publish_debug}, qos={self.debug_qos_mode})"
        )

        # Publishers
        self.detections_pub = self.create_publisher(BlockDetectionArray, self.detections_topic, 10)
        self.locked_target_pub = self.create_publisher(LockedTarget, self.locked_target_topic, 10)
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

        # Control subscribers for live lock filtering & manual/transfer-area reset
        self.lock_class_sub = self.create_subscription(
            String, self.lock_target_class_topic, self._on_lock_target_class, 10
        )
        self.lock_reset_sub = self.create_subscription(Empty, self.lock_reset_topic, self._on_lock_reset, 10)

        # Image subscriber (KeepLast(1) so GPU always runs on the freshest frame)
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

        # Watchdog & telemetry state
        self.has_received_frame = False
        self.stream_stalled = False
        self.last_frame_steady = 0.0
        self.last_header = Header()
        self.last_width = 0
        self.last_height = 0
        self.last_det_count = 0
        self.last_locked_id = -1
        self.last_latency_ms = 0.0
        self.fps_ema = 0.0
        self.last_fps_t = time.perf_counter()

        self.watchdog_timer = self.create_timer(diagnostics_period_ms / 1000.0, self.watchdog_callback)

    def _on_lock_target_class(self, msg: String) -> None:
        new_cls = (msg.data or "all").strip()
        self.locker.set_target_class(new_cls)
        self.get_logger().info(f"Updated target lock class filter -> '{self.locker.target_class}'")

    def _on_lock_reset(self, _msg: Empty) -> None:
        self.locker.reset()
        self.get_logger().info("Target lock manually reset via ROS topic")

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

        # Stage 1: YOLOv8s-seg GPU Inference (inference_mode + fast ROI mask decoding)
        with torch.inference_mode():
            results = self.model.predict(frame, **self.predict_kwargs)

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
                cname = self.class_names.get(cid, str(cid))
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

        # Stage 2: Strict Cube Polygon & Calibrated HSV + Anti-White-Logo Gate
        accepted_obs, rejected_obs = verify_hsv_and_geometry(
            frame, raw_observations, self.class_names, self.hsv_cfg, self.shape_cfg
        )

        # Stage 3: Multi-Object Temporal Confirmation Tracker
        confirmed_obs, tentative_obs = self.tracker.update(accepted_obs, self.class_names, t_start)

        # Stage 4: Single-Target Lock Engine
        lock_state: LockedTargetState = self.locker.update(confirmed_obs, W, H, t_start)

        locked_tid = lock_state.track_id if lock_state.locked else -1
        self.last_locked_id = locked_tid

        # Publish /omni/detections (all confirmed blocks + track_id + is_locked)
        out_msg = BlockDetectionArray()
        out_msg.header = msg.header
        out_msg.image_width = W
        out_msg.image_height = H
        out_msg.locked_track_id = locked_tid
        json_dets = []

        for obs in confirmed_obs:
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
            det.track_id = obs.track_id
            det.is_locked = obs.is_locked
            det.solidity = obs.solidity
            det.rectangularity = obs.rectangularity
            out_msg.detections.append(det)

            json_dets.append(
                {
                    "track_id": obs.track_id,
                    "is_locked": obs.is_locked,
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
                    "solidity": round(obs.solidity, 4),
                    "rectangularity": round(obs.rectangularity, 4),
                    "poly_vertices": obs.poly_vertices,
                    "relabeled": obs.relabeled,
                }
            )

        self.detections_pub.publish(out_msg)

        # Publish /omni/locked_target
        lock_msg = LockedTarget()
        lock_msg.header = msg.header
        lock_msg.locked = lock_state.locked
        lock_msg.coasting = lock_state.coasting
        lock_msg.track_id = lock_state.track_id
        lock_msg.class_id = lock_state.class_id
        lock_msg.class_name = lock_state.class_name
        lock_msg.confidence = float(lock_state.confidence)
        lock_msg.bbox_px = BBoxPx(
            x=lock_state.bbox[0], y=lock_state.bbox[1], width=lock_state.bbox[2], height=lock_state.bbox[3]
        )
        lock_msg.u_px = float(lock_state.u_px)
        lock_msg.v_px = float(lock_state.v_px)
        lock_msg.center_offset_x_px = float(lock_state.center_offset_x_px)
        lock_msg.center_offset_x_norm = float(lock_state.center_offset_x_norm)
        lock_msg.area_ratio = float(lock_state.area_ratio)
        self.locked_target_pub.publish(lock_msg)

        if self.publish_json and self.detections_json_pub is not None:
            payload = {
                "header": {
                    "stamp": {"sec": msg.header.stamp.sec, "nanosec": msg.header.stamp.nanosec},
                    "frame_id": msg.header.frame_id,
                },
                "image_width": W,
                "image_height": H,
                "locked_track_id": locked_tid,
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

        # Render & publish /omni/debug_image ONLY when a subscriber (e.g. rqt_image_view) is actively listening
        if (
            self.publish_debug
            and self.debug_pub is not None
            and self.debug_pub.get_subscription_count() > 0
        ):
            dbg_rej = (rejected_obs + tentative_obs) if self.lock_cfg.show_rejected_debug else None
            draw_hybrid_debug_overlay(
                frame,
                confirmed_obs,
                lock_state,
                ta_res,
                self.fps_ema,
                self.last_latency_ms,
                self.device_label,
                target_class_filter=self.locker.target_class,
                rejected_obs=dbg_rej,
            )
            self.debug_pub.publish(bgr8_to_imgmsg(frame, msg.header))

        t_end = time.perf_counter()
        self.last_latency_ms = (t_end - t_start) * 1000.0
        self.last_det_count = len(confirmed_obs)
        dt = t_end - self.last_fps_t
        self.last_fps_t = t_end
        if dt > 0.0:
            inst_fps = 1.0 / dt
            self.fps_ema = inst_fps if self.fps_ema == 0.0 else (0.9 * self.fps_ema + 0.1 * inst_fps)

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
                self.tracker.reset()
                self.locker.reset()
                self.last_locked_id = -1
                self.get_logger().warn(
                    f"Input stream stalled on '{self.image_topic}': {elapsed_ms:.1f} ms since last frame "
                    f"(timeout={self.input_timeout_ms:.1f} ms). Cleared target lock & stopping publications."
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
            KeyValue(key="mode", value="legacy_v1" if self.legacy_v1_mode else "hybrid_lock_v2"),
            KeyValue(key="gpu", value=self.gpu_name),
            KeyValue(key="input_topic", value=self.image_topic),
            KeyValue(key="ms_since_last_frame", value=f"{ms_since_last:.1f}"),
            KeyValue(key="fps", value=f"{self.fps_ema:.1f}"),
            KeyValue(key="last_latency_ms", value=f"{self.last_latency_ms:.2f}"),
            KeyValue(key="last_detection_count", value=str(self.last_det_count)),
            KeyValue(key="locked_track_id", value=str(self.last_locked_id)),
            KeyValue(key="lock_target_class", value=self.locker.target_class),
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
