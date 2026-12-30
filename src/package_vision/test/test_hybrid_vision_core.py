#!/usr/bin/env python3
"""Unit tests for Hybrid Vision Core (Strict 4-6 Vertex Cube Polygon, Calibrated HSV/Anti-White-Logo, BlockTracker, TargetLocker)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cv2
import numpy as np
import torch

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
    verify_hsv_and_geometry,
)

CLASS_NAMES = {0: "eart_block_biru", 1: "eart_block_merah", 2: "skyblock"}

# Bright competition block BGR colors matching calibrated OpenCV HSV ranges:
# Blue: H~110, S~230, V~200 -> BGR(200, 70, 20)
BGR_BLUE = (200, 70, 20)
# Dark navy clothes: H~117, S~150, V~65 -> BGR(65, 35, 25)
BGR_DARK_NAVY = (65, 35, 25)
# Red: H~2, S~230, V~200 -> BGR(20, 25, 200)
BGR_RED = (20, 25, 200)
# White logo / glare: S~0, V~245
BGR_WHITE = (245, 245, 245)
# Gray/clear plastic: S~0 -> BGR(160, 160, 160)
BGR_GRAY = (160, 160, 160)


def make_square_block_obs(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    class_id: int,
    bgr_top: tuple,
    bgr_bottom: tuple | None = None,
    conf: float = 0.90,
) -> BlockObs:
    cv2.rectangle(frame, (x, y), (x + w, y + h), bgr_top, -1)
    if bgr_bottom is not None:
        cv2.rectangle(frame, (x, y + h // 2), (x + w, y + h), bgr_bottom, -1)
    mask_roi = np.full((h, w), 255, dtype=np.uint8)
    return BlockObs(
        class_id=class_id,
        class_name=CLASS_NAMES[class_id],
        original_class_id=class_id,
        original_class_name=CLASS_NAMES[class_id],
        confidence=conf,
        bbox=(x, y, w, h),
        u_px=float(x + w * 0.5),
        v_px=float(y + h * 0.5),
        centroid_source="mask",
        mask_roi=mask_roi,
        mask_bbox=(x, y, w, h),
    )


class TestHybridVisionCore(unittest.TestCase):
    def setUp(self) -> None:
        self.hsv_cfg = HsvConfig()
        self.shape_cfg = ShapeConfig()

    def test_valid_4gon_5gon_and_6gon_3d_cubes_pass_hybrid_gate(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # 4-gon front blue block
        b_obs = make_square_block_obs(frame, 40, 150, 90, 90, 0, BGR_BLUE)
        # 4-gon skyblock
        s_obs = make_square_block_obs(frame, 200, 150, 90, 100, 2, BGR_RED, bgr_bottom=BGR_BLUE)

        # 6-gon 3D isometric red cube (like seq_24s in Test1.webm)
        hx, hy, hw, hh = 380, 130, 180, 170
        cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), BGR_RED, -1)
        m_hex = np.zeros((hh, hw), dtype=np.uint8)
        pts_hex = np.array([[50, 8], [140, 12], [172, 120], [120, 162], [18, 154], [10, 65]], dtype=np.int32)
        cv2.fillPoly(m_hex, [pts_hex], 255)
        r_hex = BlockObs(
            class_id=1,
            class_name="eart_block_merah",
            original_class_id=1,
            original_class_name="eart_block_merah",
            confidence=0.95,
            bbox=(hx, hy, hw, hh),
            u_px=float(hx + 90),
            v_px=float(hy + 85),
            centroid_source="mask",
            mask_roi=m_hex,
            mask_bbox=(hx, hy, hw, hh),
        )

        accepted, rejected = verify_hsv_and_geometry(
            frame, [b_obs, s_obs, r_hex], CLASS_NAMES, self.hsv_cfg, self.shape_cfg
        )
        self.assertEqual(len(rejected), 0, f"Unexpected rejections: {[r.rejected_reason for r in rejected]}")
        self.assertEqual(len(accepted), 3)
        self.assertEqual([o.class_name for o in accepted], ["eart_block_biru", "skyblock", "eart_block_merah"])
        self.assertTrue(4 <= accepted[2].poly_vertices <= 6)

    def test_round_cap_or_ball_rejected_by_polygon_vertices(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        x, y, w, h = 200, 140, 140, 140
        cv2.rectangle(frame, (x, y), (x + w, y + h), BGR_RED, -1)
        m_circ = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(m_circ, (70, 70), 62, 255, -1)
        obs = BlockObs(
            class_id=1,
            class_name="eart_block_merah",
            original_class_id=1,
            original_class_name="eart_block_merah",
            confidence=0.88,
            bbox=(x, y, w, h),
            u_px=float(x + 70),
            v_px=float(y + 70),
            centroid_source="mask",
            mask_roi=m_circ,
            mask_bbox=(x, y, w, h),
        )
        accepted, rejected = verify_hsv_and_geometry(frame, [obs], CLASS_NAMES, self.hsv_cfg, self.shape_cfg)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].rejected_reason.startswith("shape:verts"))

    def test_curved_red_chair_with_arm_cutout_rejected_by_geometry(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        x, y, w, h = 20, 220, 220, 200
        cv2.rectangle(frame, (x, y), (x + w, y + h), BGR_RED, -1)
        m_chair = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(m_chair, (110, 180), (110, 170), 0, 180, 360, 255, -1)
        cv2.rectangle(m_chair, (0, 110), (219, 199), 255, -1)
        # Arm indentation on top-right (just like Test1.webm t=0.5s)
        cv2.ellipse(m_chair, (175, 55), (60, 55), 25, 0, 360, 0, -1)
        obs = BlockObs(
            class_id=1,
            class_name="eart_block_merah",
            original_class_id=1,
            original_class_name="eart_block_merah",
            confidence=0.87,
            bbox=(x, y, w, h),
            u_px=float(x + 95),
            v_px=float(y + 130),
            centroid_source="mask",
            mask_roi=m_chair,
            mask_bbox=(x, y, w, h),
        )
        accepted, rejected = verify_hsv_and_geometry(frame, [obs], CLASS_NAMES, self.hsv_cfg, self.shape_cfg)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].rejected_reason.startswith("shape:"))

    def test_white_logo_red_kfs_box_rejected_by_anti_white_logo_gate(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        obs = make_square_block_obs(frame, 180, 140, 140, 140, 1, BGR_RED, conf=0.92)
        # Paint a large white hand/logo occupying ~25% of the interior (like KFS box in Test1.webm)
        cv2.rectangle(frame, (215, 175), (285, 245), BGR_WHITE, -1)
        accepted, rejected = verify_hsv_and_geometry(frame, [obs], CLASS_NAMES, self.hsv_cfg, self.shape_cfg)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].rejected_reason.startswith("hsv:white"))

    def test_dark_navy_hoodie_rejected_by_calibrated_blue_v_min(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        hoodie = make_square_block_obs(frame, 200, 150, 120, 120, 0, BGR_DARK_NAVY, conf=0.89)
        accepted, rejected = verify_hsv_and_geometry(frame, [hoodie], CLASS_NAMES, self.hsv_cfg, self.shape_cfg)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].rejected_reason.startswith("hsv:"))

    def test_elongated_blue_bottle_rejected_by_aspect_ratio(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bottle = make_square_block_obs(frame, 200, 100, 50, 150, 0, BGR_BLUE, conf=0.82)
        accepted, rejected = verify_hsv_and_geometry(frame, [bottle], CLASS_NAMES, self.hsv_cfg, self.shape_cfg)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].rejected_reason.startswith("shape:ar"))

    def test_legacy_v1_mode_preserves_unverified_detection(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        obs_v1 = make_square_block_obs(frame, 200, 150, 100, 100, 0, BGR_GRAY)
        cv2.rectangle(frame, (200, 150), (300, 160), BGR_BLUE, -1)
        legacy_hsv = HsvConfig(reject_unverified=False)
        legacy_shape = ShapeConfig(enable=False)
        acc_v1, rej_v1 = verify_hsv_and_geometry(frame, [obs_v1], CLASS_NAMES, legacy_hsv, legacy_shape)
        self.assertEqual(len(acc_v1), 1)
        self.assertEqual(len(rej_v1), 0)
        self.assertEqual(acc_v1[0].class_name, "eart_block_biru")

    def test_extract_roi_mask_from_proto_and_letterbox_tensors(self) -> None:
        # 480x640 -> 120x160 proto (no padding)
        proto = torch.zeros((1, 120, 160), dtype=torch.float32)
        proto[0, 30:70, 50:90] = 1.0  # maps to y=120..280, x=200..360
        roi = extract_roi_mask_from_tensor(proto, 0, 200, 120, 360, 280, 640, 480)
        self.assertIsNotNone(roi)
        self.assertEqual(roi.shape, (160, 160))
        self.assertGreater(cv2.countNonZero(roi), 150 * 150)

        # 720x1280 -> 96x160 letterbox (3px top & bottom padding)
        lb = torch.zeros((1, 96, 160), dtype=torch.float32)
        lb[0, 3:93, 0:160] = 1.0
        roi_lb = extract_roi_mask_from_tensor(lb, 0, 100, 100, 300, 300, 1280, 720)
        self.assertIsNotNone(roi_lb)
        self.assertEqual(roi_lb.shape, (200, 200))
        self.assertEqual(cv2.countNonZero(roi_lb), 200 * 200)

    def test_tracker_filters_three_frame_flicker_and_confirms_on_fourth_frame(self) -> None:
        tracker = BlockTracker(TrackerConfig(enable=True, confirm_frames=4, max_missed_frames=4))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 3-frame flicker -> never confirmed
        for step in range(3):
            det = make_square_block_obs(frame, 100, 100, 80, 80, 0, BGR_BLUE)
            conf, tent = tracker.update([det], CLASS_NAMES, 1.0 + step * 0.033)
            self.assertEqual(len(conf), 0)
            self.assertEqual(len(tent), 1)

        tracker.update([], CLASS_NAMES, 1.15)

        # Persistent block -> confirmed on 4th frame
        t_base = 2.0
        confirmed_tid = -1
        for step in range(4):
            det = make_square_block_obs(frame, 300, 200, 90, 90, 1, BGR_RED)
            conf, tent = tracker.update([det], CLASS_NAMES, t_base + step * 0.033)
            if step < 3:
                self.assertEqual(len(conf), 0)
            else:
                self.assertEqual(len(conf), 1)
                confirmed_tid = conf[0].track_id

        # Brief 1-frame miss keeps confirmed track_id
        tracker.update([], CLASS_NAMES, t_base + 0.16)
        det_again = make_square_block_obs(frame, 304, 202, 90, 90, 1, BGR_RED)
        conf_after, _ = tracker.update([det_again], CLASS_NAMES, t_base + 0.19)
        self.assertEqual(len(conf_after), 1)
        self.assertEqual(conf_after[0].track_id, confirmed_tid)

    def test_target_locker_sticky_lock_coasting_class_filter_and_reset(self) -> None:
        locker = TargetLocker(LockConfig(enable=True, target_class="all", coast_timeout_ms=450.0))

        def mk_confirmed(tid: int, cid: int, u_px: float, area_ratio: float) -> BlockObs:
            return BlockObs(
                class_id=cid,
                class_name=CLASS_NAMES[cid],
                original_class_id=cid,
                original_class_name=CLASS_NAMES[cid],
                confidence=0.92,
                bbox=(int(u_px - 40), 200, 80, 80),
                u_px=u_px,
                v_px=240.0,
                centroid_source="mask",
                area_ratio=area_ratio,
                track_id=tid,
                confirmed=True,
            )

        b1 = mk_confirmed(1, 0, 310.0, 0.08)
        b2 = mk_confirmed(2, 1, 580.0, 0.04)
        st = locker.update([b1, b2], 640, 480, now_t=10.0)
        self.assertTrue(st.locked and not st.coasting and st.track_id == 1)

        # Sticky lock holds #1 even when #2 gets closer & larger
        b1_moved = mk_confirmed(1, 0, 220.0, 0.05)
        b2_bigger = mk_confirmed(2, 1, 320.0, 0.20)
        st2 = locker.update([b1_moved, b2_bigger], 640, 480, now_t=10.05)
        self.assertEqual(st2.track_id, 1)

        # Coasting for 200ms -> still holds #1
        st_coast = locker.update([b2_bigger], 640, 480, now_t=10.25)
        self.assertTrue(st_coast.locked and st_coast.coasting and st_coast.track_id == 1)

        # Timeout exceeded -> switches to #2
        st_switch = locker.update([b2_bigger], 640, 480, now_t=10.70)
        self.assertTrue(st_switch.locked and not st_switch.coasting and st_switch.track_id == 2)

        # Class filter switch -> drops red #2 and locks blue #1
        locker.set_target_class("eart_block_biru")
        st_flt = locker.update([b1_moved, b2_bigger], 640, 480, now_t=10.75)
        self.assertTrue(st_flt.locked and st_flt.track_id == 1)

        locker.reset()
        st_empty = locker.update([], 640, 480, now_t=10.80)
        self.assertFalse(st_empty.locked)

    def test_fast_debug_overlay_renders_under_budget(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        obs = make_square_block_obs(frame, 140, 80, 300, 300, 0, BGR_BLUE)
        obs.track_id = 7
        obs.is_locked = True
        obs.solidity = 0.98
        obs.rectangularity = 0.96
        obs.poly_vertices = 4

        locker = TargetLocker(LockConfig())
        st = locker.update([obs], 640, 480, 1.0)
        rej = make_square_block_obs(frame, 20, 20, 40, 120, 1, BGR_RED)
        rej.rejected_reason = "hsv:white(24%)"

        draw_hybrid_debug_overlay(frame, [obs], st, TransferAreaRes(), 30.0, 10.0, "CUDA FP16", "all", [rej])
        t0 = time.perf_counter()
        for _ in range(20):
            draw_hybrid_debug_overlay(frame, [obs], st, TransferAreaRes(), 30.0, 10.0, "CUDA FP16", "all", [rej])
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        self.assertLess(avg_ms, 5.0, f"Overlay rendering too slow: {avg_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
