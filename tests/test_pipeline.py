"""Unit tests for perturbations, ConveyorSortTracker, and ConveyorSortingSimulator."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.conveyor_sim import ConveyorSortingSimulator, nms_detections
from src.perturbations import (
    adjust_brightness_and_glare,
    apply_gaussian_noise,
    apply_motion_blur,
    apply_partial_occlusion,
)
from src.tracker import ConveyorSortTracker, Detection, compute_iou


class TestPerturbations(unittest.TestCase):
    def setUp(self) -> None:
        self.img = np.full((120, 160, 3), 128, dtype=np.uint8)

    def test_brightness_and_glare_shapes_and_range(self) -> None:
        dim = adjust_brightness_and_glare(self.img, brightness_factor=0.5, glare_intensity=0.0)
        self.assertEqual(dim.shape, self.img.shape)
        self.assertEqual(dim.dtype, np.uint8)
        self.assertLess(float(dim.mean()), float(self.img.mean()))

        glare = adjust_brightness_and_glare(self.img, brightness_factor=1.0, glare_intensity=0.5)
        self.assertGreater(float(glare.max()), float(self.img.max()))

    def test_motion_blur_and_noise(self) -> None:
        blurred = apply_motion_blur(self.img, kernel_size=7)
        self.assertEqual(blurred.shape, self.img.shape)
        noisy = apply_gaussian_noise(self.img, sigma=15.0)
        self.assertEqual(noisy.shape, self.img.shape)
        self.assertGreater(float(noisy.std()), 0.0)

    def test_partial_occlusion(self) -> None:
        occluded = apply_partial_occlusion(self.img, [(20, 20, 100, 100)], occlusion_fraction=0.25)
        self.assertFalse(np.array_equal(occluded, self.img))


class TestConveyorTracker(unittest.TestCase):
    def test_motion_compensated_tracking_and_temporal_smoothing(self) -> None:
        tracker = ConveyorSortTracker(temporal_window=5, temporal_decay=0.85, reject_conf_threshold=0.45)
        dt = 1.0 / 30.0
        belt_speed_px_s = 300.0

        seq = [
            (100.0, 5, 0.90),
            (110.0, 5, 0.88),
            (120.0, 5, 0.91),
            (130.0, 2, 0.48),
        ]
        last_tracks = []
        for x, cls_id, conf in seq:
            det = Detection(bbox_xyxy=(x, 200.0, x + 80.0, 280.0), class_id=cls_id, confidence=conf)
            last_tracks = tracker.update([det], dt_sec=dt, belt_speed_px_s=belt_speed_px_s)

        self.assertEqual(len(last_tracks), 1)
        tr = last_tracks[0]
        self.assertEqual(tr.track_id, 1)
        self.assertEqual(tr.smoothed_class_id, 5)
        self.assertFalse(tr.is_uncertain)

        gx, gy = tracker.predict_grasp_point(
            tr,
            belt_speed_px_s=belt_speed_px_s,
            inference_latency_sec=0.020,
            actuation_delay_sec=0.045,
        )
        self.assertAlmostEqual(gx, 170.0 + 19.5, places=2)
        self.assertAlmostEqual(gy, 240.0, places=2)

    def test_iou_zero_and_overlap(self) -> None:
        self.assertEqual(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)


class TestConveyorSimulator(unittest.TestCase):
    def test_synthetic_simulation_end_to_end(self) -> None:
        classes = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
        sim = ConveyorSortingSimulator(class_names=classes, fps=15, seed=7)
        tracker = ConveyorSortTracker()

        def mock_detector(frame: np.ndarray):
            belt = frame[sim.belt_y_min + 10 : sim.belt_y_max - 10, :]
            gray = belt.mean(axis=2)
            mask = (np.abs(gray - 189.0) > 24.0).astype(np.uint8) * 255
            import cv2

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dets = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w >= 50 and h >= 50:
                    dets.append(
                        Detection(
                            bbox_xyxy=(float(x), float(y + sim.belt_y_min + 10), float(x + w), float(y + sim.belt_y_min + 10 + h)),
                            class_id=5,
                            confidence=0.85,
                        )
                    )
            return dets

        with tempfile.TemporaryDirectory() as tmpdir:
            keyframe = Path(tmpdir) / "keyframe.png"
            metrics = sim.run_scenario(
                scenario_name="UnitTest_S1",
                scenario_cfg={
                    "belt_speed_mps": 0.35,
                    "spawn_interval_sec": 1.2,
                    "brightness_factor": 1.0,
                    "glare_intensity": 0.0,
                    "motion_blur_k": 0,
                    "noise_sigma": 0.0,
                    "overlap_prob": 0.0,
                    "duration_sec": 6,
                },
                detector_fn=mock_detector,
                tracker=tracker,
                keyframe_out_path=keyframe,
            )
            self.assertTrue(keyframe.exists())
            self.assertGreaterEqual(metrics["evaluated_items"], 1)
            self.assertIn("success_rate_pct", metrics)

    def test_nms_detections_merges_tile_overlaps(self) -> None:
        d1 = Detection((100.0, 200.0, 200.0, 300.0), class_id=3, confidence=0.90)
        d2 = Detection((105.0, 204.0, 202.0, 298.0), class_id=3, confidence=0.65)
        d3 = Detection((500.0, 200.0, 600.0, 300.0), class_id=5, confidence=0.80)
        kept = nms_detections([d2, d1, d3], iou_threshold=0.45)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].confidence, 0.90)


if __name__ == "__main__":
    unittest.main()
