"""Python + OpenCV simulation of a waste-sorting conveyor belt and robotic picker."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.perturbations import apply_scenario_degradation
from src.tracker import ConveyorSortTracker, Detection, compute_iou


CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "biodegradable": (46, 160, 67),
    "cardboard": (55, 130, 210),
    "glass": (215, 165, 45),
    "metal": (150, 155, 168),
    "paper": (220, 195, 115),
    "plastic": (60, 95, 235),
}


@dataclass
class BeltItem:
    """Ground-truth waste object travelling along the simulated conveyor."""

    item_id: int
    class_id: int
    class_name: str
    patch: np.ndarray
    x: float
    y: float
    w: int
    h: int
    sorted_done: bool = False
    outcome: Optional[str] = None

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + 0.5 * self.w, self.y + 0.5 * self.h)


def _make_synthetic_patch(class_name: str, size: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Create a synthetic textured waste object patch when test crops are unavailable."""
    w, h = size
    base = np.array(CLASS_COLORS_BGR.get(class_name, (150, 150, 150)), dtype=np.float32)
    patch = np.tile(base, (h, w, 1))
    noise = rng.normal(0.0, 14.0, size=(h, w, 3)).astype(np.float32)
    patch = np.clip(patch + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(patch, (2, 2), (w - 3, h - 3), (240, 240, 240), 2)
    cv2.putText(patch, class_name[:4].upper(), (8, h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)
    return patch


def nms_detections(detections: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    """Merge duplicate detections across overlapping conveyor ROI tiles via class-agnostic NMS."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    for det in ordered:
        if all(compute_iou(det.bbox_xyxy, k.bbox_xyxy) < iou_threshold for k in kept):
            kept.append(det)
    return kept


def make_belt_roi_detector(
    ultralytics_model,
    belt_y_min: int = 180,
    belt_y_max: int = 540,
    frame_width: int = 1280,
    imgsz: int = 416,
    conf: float = 0.35,
    iou_nms: float = 0.45,
    min_box_px: int = 45,
    max_tile_frac: float = 0.80,
) -> Callable[[np.ndarray], List[Detection]]:
    """Create a batched ROI-tiling detector focused solely on the conveyor belt strip.

    Splits the belt strip [belt_y_min:belt_y_max, 0:frame_width] into overlapping square
    tiles matching the detector's native training scale instead of shrinking the entire
    1280x720 scene (including HUD and sorting bins). Filters out tile-spanning background
    hallucinations and tiny sub-part noise.
    """
    tile_size = max(64, belt_y_max - belt_y_min)
    if frame_width <= tile_size:
        x_starts = [0]
    else:
        n_tiles = max(2, int(np.ceil((frame_width - tile_size) / (tile_size * 0.78))) + 1)
        x_starts = [int(round(v)) for v in np.linspace(0, frame_width - tile_size, n_tiles)]

    max_dim_px = float(tile_size) * max_tile_frac

    def _detect(frame_bgr: np.ndarray) -> List[Detection]:
        tiles = [frame_bgr[belt_y_min:belt_y_max, xs : xs + tile_size] for xs in x_starts]
        results = ultralytics_model.predict(tiles, imgsz=imgsz, conf=conf, verbose=False)
        raw_dets: List[Detection] = []
        for xs, res in zip(x_starts, results):
            for b in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                bw, bh = x2 - x1, y2 - y1
                if bw < min_box_px or bh < min_box_px:
                    continue
                if bw > max_dim_px and bh > max_dim_px:
                    continue
                raw_dets.append(
                    Detection(
                        bbox_xyxy=(x1 + xs, y1 + belt_y_min, x2 + xs, y2 + belt_y_min),
                        class_id=int(b.cls[0].item()),
                        confidence=float(b.conf[0].item()),
                    )
                )
        return nms_detections(raw_dets, iou_threshold=iou_nms)

    return _detect


class ConveyorSortingSimulator:
    """Simulates overhead RGB inspection, conveyor motion, tracking, and robotic pick-and-place."""

    def __init__(
        self,
        class_names: List[str],
        test_crops: Optional[Dict[int, List[np.ndarray]]] = None,
        frame_width: int = 1280,
        frame_height: int = 720,
        mm_per_pixel: float = 0.80,
        belt_y_min: int = 180,
        belt_y_max: int = 540,
        pick_zone_x: Tuple[int, int] = (780, 930),
        fps: int = 30,
        seed: int = 42,
    ) -> None:
        self.class_names = class_names
        self.test_crops = test_crops or {}
        self.available_crop_classes = [
            cid for cid in range(len(class_names)) if len(self.test_crops.get(cid, [])) > 0
        ]
        self.w = frame_width
        self.h = frame_height
        self.mm_per_pixel = mm_per_pixel
        self.belt_y_min = belt_y_min
        self.belt_y_max = belt_y_max
        self.pick_zone_x = pick_zone_x
        self.fps = fps
        self.rng = np.random.default_rng(seed)

    def _spawn_item(self, item_id: int, existing_items: List[BeltItem], overlap_prob: float) -> BeltItem:
        if self.available_crop_classes:
            cls_id = int(self.rng.choice(self.available_crop_classes))
            crops = self.test_crops[cls_id]
            raw = crops[int(self.rng.integers(0, len(crops)))]
            max_dim = max(1, max(raw.shape[0], raw.shape[1]))
            target_max = float(self.rng.uniform(125.0, 185.0))
            scale = target_max / float(max_dim)
            tw = int(np.clip(raw.shape[1] * scale, 88, 195))
            th = int(np.clip(raw.shape[0] * scale, 88, 195))
            patch = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_LINEAR)
        else:
            cls_id = int(self.rng.integers(0, len(self.class_names)))
            tw = int(self.rng.integers(95, 145))
            th = int(self.rng.integers(95, 145))
            patch = _make_synthetic_patch(self.class_names[cls_id], (tw, th), self.rng)

        cls_name = self.class_names[cls_id]
        y_low = self.belt_y_min + 22
        y_high = max(y_low + 1, self.belt_y_max - th - 22)
        y = float(self.rng.integers(y_low, y_high))

        x = -float(tw) + 12.0
        if existing_items and self.rng.random() < overlap_prob:
            near_entry = [it for it in existing_items if it.x < 220]
            if near_entry:
                ref = near_entry[-1]
                x = ref.x - float(tw) * float(self.rng.uniform(0.55, 0.85))
                y = float(np.clip(ref.y + self.rng.integers(-40, 41), y_low, y_high))

        return BeltItem(
            item_id=item_id,
            class_id=cls_id,
            class_name=cls_name,
            patch=patch,
            x=x,
            y=y,
            w=tw,
            h=th,
        )

    def _draw_raw_belt(self, belt_offset_px: float) -> np.ndarray:
        """Render clean overhead camera surface without AR overlays (Pick Zone / bins)."""
        canvas = np.full((self.h, self.w, 3), (38, 42, 48), dtype=np.uint8)
        cv2.rectangle(canvas, (0, self.belt_y_min - 14), (self.w, self.belt_y_min), (95, 102, 112), -1)
        cv2.rectangle(canvas, (0, self.belt_y_max), (self.w, self.belt_y_max + 14), (95, 102, 112), -1)

        cv2.rectangle(canvas, (0, self.belt_y_min), (self.w, self.belt_y_max), (190, 193, 198), -1)
        stripe_step = 110
        offset = int(belt_offset_px) % stripe_step
        for sx in range(offset, self.w, stripe_step):
            cv2.line(canvas, (sx, self.belt_y_min - 10), (sx, self.belt_y_min + 6), (145, 150, 158), 3)
            cv2.line(canvas, (sx, self.belt_y_max - 6), (sx, self.belt_y_max + 10), (145, 150, 158), 3)
        return canvas

    def _draw_ar_overlays(self, vis: np.ndarray, bin_counts: Dict[str, int]) -> None:
        """Draw Pick Zone gate and sorting bin counters on the visualization frame only."""
        pz1, pz2 = self.pick_zone_x
        overlay = vis.copy()
        cv2.rectangle(overlay, (pz1, self.belt_y_min), (pz2, self.belt_y_max), (255, 195, 50), -1)
        cv2.addWeighted(overlay, 0.14, vis, 0.86, 0, vis)
        cv2.rectangle(vis, (pz1, self.belt_y_min), (pz2, self.belt_y_max), (255, 200, 60), 2)
        cv2.putText(vis, "PICK ZONE", (pz1 + 14, self.belt_y_min + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 225, 90), 2)

        bin_w = 155
        gap = 18
        start_x = 40
        bin_labels = self.class_names + ["REJECT"]
        for i, bname in enumerate(bin_labels):
            bx1 = start_x + i * (bin_w + gap)
            bx2 = bx1 + bin_w
            by1 = self.belt_y_max + 36
            by2 = self.h - 24
            color = CLASS_COLORS_BGR.get(bname, (90, 90, 190))
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (44, 48, 56), -1)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(vis, bname.upper(), (bx1 + 10, by1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
            cnt = bin_counts.get(bname, 0)
            cv2.putText(vis, f"Count: {cnt}", (bx1 + 12, by1 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2)

    def _paste_item(self, frame: np.ndarray, item: BeltItem) -> None:
        x1 = int(round(item.x))
        y1 = int(round(item.y))
        x2 = x1 + item.w
        y2 = y1 + item.h
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(self.w, x2), min(self.h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return
        px1 = cx1 - x1
        py1 = cy1 - y1
        px2 = px1 + (cx2 - cx1)
        py2 = py1 + (cy2 - cy1)

        sub_patch = item.patch[py1:py2, px1:px2].astype(np.float32)
        sub_bg = frame[cy1:cy2, cx1:cx2].astype(np.float32)
        ph, pw = sub_patch.shape[:2]
        alpha = np.ones((ph, pw, 1), dtype=np.float32)
        fade = 4
        for k in range(min(fade, ph // 2, pw // 2)):
            val = (k + 1) / float(fade + 1)
            alpha[k, :, :] = np.minimum(alpha[k, :, :], val)
            alpha[ph - 1 - k, :, :] = np.minimum(alpha[ph - 1 - k, :, :], val)
            alpha[:, k, :] = np.minimum(alpha[:, k, :], val)
            alpha[:, pw - 1 - k, :] = np.minimum(alpha[:, pw - 1 - k, :], val)
        blended = sub_patch * alpha + sub_bg * (1.0 - alpha)
        frame[cy1:cy2, cx1:cx2] = np.clip(blended, 0, 255).astype(np.uint8)

    def _draw_robot_arm(self, frame: np.ndarray, gripper_pos: Tuple[float, float], active: bool) -> None:
        base = (855, 70)
        gx, gy = int(round(gripper_pos[0])), int(round(gripper_pos[1]))
        mid = (int(0.45 * base[0] + 0.55 * gx), int(0.45 * base[1] + 0.55 * gy) - 25)
        cv2.circle(frame, base, 18, (180, 190, 200), -1)
        cv2.line(frame, base, mid, (130, 180, 240), 7)
        cv2.line(frame, mid, (gx, gy), (160, 210, 255), 5)
        cup_color = (50, 230, 110) if active else (180, 180, 180)
        cv2.circle(frame, (gx, gy), 11, cup_color, -1)
        cv2.circle(frame, (gx, gy), 14, (255, 255, 255), 2)

    def run_scenario(
        self,
        scenario_name: str,
        scenario_cfg: Dict,
        detector_fn: Callable[[np.ndarray], List[Detection]],
        tracker: ConveyorSortTracker,
        video_out_path: Optional[str | Path] = None,
        keyframe_out_path: Optional[str | Path] = None,
        use_temporal_smoothing: bool = True,
    ) -> Dict:
        """Execute a full conveyor simulation scenario and collect robotics metrics."""
        tracker.reset()
        dt = 1.0 / float(self.fps)
        belt_speed_mps = float(scenario_cfg["belt_speed_mps"])
        belt_speed_px_s = (belt_speed_mps * 1000.0) / self.mm_per_pixel
        total_frames = int(float(scenario_cfg["duration_sec"]) * self.fps)
        spawn_every_frames = max(1, int(round(float(scenario_cfg["spawn_interval_sec"]) * self.fps)))

        writer = None
        if video_out_path is not None:
            Path(video_out_path).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_out_path), fourcc, float(self.fps), (self.w, self.h))

        items: List[BeltItem] = []
        completed_items: List[BeltItem] = []
        next_item_id = 1
        belt_offset_px = 0.0
        gripper_pos = (855.0, 240.0)
        pick_flash_frames = 0
        last_pick_label = ""

        latencies_ms: List[float] = []
        grasp_errors_mm: List[float] = []
        bin_counts: Dict[str, int] = {c: 0 for c in self.class_names}
        bin_counts["REJECT"] = 0
        keyframe_saved = False

        for frame_idx in range(total_frames):
            if frame_idx % spawn_every_frames == 0:
                items.append(
                    self._spawn_item(
                        next_item_id,
                        items,
                        overlap_prob=float(scenario_cfg.get("overlap_prob", 0.05)),
                    )
                )
                next_item_id += 1

            belt_offset_px += belt_speed_px_s * dt
            for it in items:
                it.x += belt_speed_px_s * dt

            clean_frame = self._draw_raw_belt(belt_offset_px)
            for it in items:
                if not it.sorted_done:
                    self._paste_item(clean_frame, it)

            camera_frame = apply_scenario_degradation(
                clean_frame,
                brightness_factor=float(scenario_cfg.get("brightness_factor", 1.0)),
                glare_intensity=float(scenario_cfg.get("glare_intensity", 0.0)),
                motion_blur_k=int(scenario_cfg.get("motion_blur_k", 0)),
                noise_sigma=float(scenario_cfg.get("noise_sigma", 0.0)),
                rng=self.rng,
            )

            t0 = time.perf_counter()
            detections = detector_fn(camera_frame)
            infer_sec = time.perf_counter() - t0
            latencies_ms.append(infer_sec * 1000.0)

            tracks = tracker.update(detections, dt_sec=dt, belt_speed_px_s=belt_speed_px_s)

            pz1, pz2 = self.pick_zone_x
            if pick_flash_frames > 0:
                pick_flash_frames -= 1
            for tr in tracks:
                if tr.picked:
                    continue
                tcx, tcy = tr.center
                if pz1 <= tcx <= pz2:
                    pred_x, pred_y = tracker.predict_grasp_point(
                        tr,
                        belt_speed_px_s=belt_speed_px_s,
                        inference_latency_sec=infer_sec,
                        actuation_delay_sec=0.045,
                    )
                    gripper_pos = (pred_x, pred_y)
                    pick_flash_frames = 5
                    tr.picked = True

                    chosen_cls_id = tr.smoothed_class_id if use_temporal_smoothing else tr.raw_class_id
                    chosen_conf = tr.smoothed_confidence if use_temporal_smoothing else tr.raw_confidence

                    best_gt: Optional[BeltItem] = None
                    best_iou = 0.0
                    for it in items:
                        if it.sorted_done:
                            continue
                        iou = compute_iou(tr.bbox_xyxy, it.bbox_xyxy)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt = it

                    if best_gt is not None and best_iou >= 0.15:
                        true_cx, true_cy = best_gt.center
                        true_x_at_pick = true_cx + belt_speed_px_s * (infer_sec + 0.045)
                        err_px = float(np.hypot(pred_x - true_x_at_pick, pred_y - true_cy))
                        grasp_errors_mm.append(err_px * self.mm_per_pixel)

                        best_gt.sorted_done = True
                        if chosen_conf < tracker.reject_conf_threshold:
                            best_gt.outcome = "rejected"
                            bin_counts["REJECT"] += 1
                            last_pick_label = "-> REJECT"
                        elif chosen_cls_id == best_gt.class_id:
                            best_gt.outcome = "correct"
                            cname = self.class_names[chosen_cls_id]
                            bin_counts[cname] += 1
                            last_pick_label = f"-> {cname.upper()} (OK)"
                        else:
                            best_gt.outcome = "contaminated"
                            cname = self.class_names[chosen_cls_id]
                            bin_counts[cname] += 1
                            last_pick_label = f"-> {cname.upper()} (ERR)"

            remaining: List[BeltItem] = []
            for it in items:
                if it.sorted_done:
                    completed_items.append(it)
                elif it.x > self.w + 10:
                    it.outcome = "missed"
                    completed_items.append(it)
                else:
                    remaining.append(it)
            items = remaining

            vis = camera_frame.copy()
            self._draw_ar_overlays(vis, bin_counts)

            for tr in tracks:
                if tr.picked:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox_xyxy]
                cls_idx = tr.smoothed_class_id if use_temporal_smoothing else tr.raw_class_id
                conf_val = tr.smoothed_confidence if use_temporal_smoothing else tr.raw_confidence
                cname = self.class_names[cls_idx] if 0 <= cls_idx < len(self.class_names) else "unknown"
                color = (0, 140, 255) if conf_val < tracker.reject_conf_threshold else CLASS_COLORS_BGR.get(cname, (0, 200, 0))
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                tag = f"#{tr.track_id} {cname} {conf_val:.2f}"
                if conf_val < tracker.reject_conf_threshold:
                    tag += " [REJ]"
                cv2.putText(vis, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2)

            self._draw_robot_arm(vis, gripper_pos, pick_flash_frames > 0)
            if pick_flash_frames > 0 and last_pick_label:
                cv2.putText(
                    vis,
                    last_pick_label,
                    (int(gripper_pos[0]) - 55, max(120, int(gripper_pos[1]) - 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (40, 240, 110),
                    2,
                )

            total_done = len(completed_items)
            correct_n = sum(1 for it in completed_items if it.outcome == "correct")
            contam_n = sum(1 for it in completed_items if it.outcome == "contaminated")
            rej_n = sum(1 for it in completed_items if it.outcome == "rejected")
            miss_n = sum(1 for it in completed_items if it.outcome == "missed")
            mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
            fps_est = 1000.0 / mean_lat if mean_lat > 0 else 0.0

            hud_1 = (
                f"Scenario: {scenario_name} | Belt: {belt_speed_mps:.2f} m/s | "
                f"Latency: {mean_lat:.1f} ms ({fps_est:.1f} FPS)"
            )
            hud_2 = (
                f"Processed: {total_done} | Correct: {correct_n} | "
                f"Contaminated: {contam_n} | Rejected: {rej_n} | Missed: {miss_n}"
            )
            cv2.rectangle(vis, (16, 12), (self.w - 16, 86), (20, 24, 30), -1)
            cv2.putText(vis, hud_1, (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2)
            cv2.putText(vis, hud_2, (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 230, 170), 2)

            if writer is not None:
                writer.write(vis)

            if keyframe_out_path is not None and not keyframe_saved and frame_idx >= int(total_frames * 0.45):
                Path(keyframe_out_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(keyframe_out_path), vis)
                keyframe_saved = True

        if writer is not None:
            writer.release()

        evaluated = completed_items
        n_eval = max(1, len(evaluated))
        correct_n = sum(1 for it in evaluated if it.outcome == "correct")
        contam_n = sum(1 for it in evaluated if it.outcome == "contaminated")
        rej_n = sum(1 for it in evaluated if it.outcome == "rejected")
        miss_n = sum(1 for it in evaluated if it.outcome == "missed")
        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        duration_min = float(scenario_cfg["duration_sec"]) / 60.0

        return {
            "scenario": scenario_name,
            "belt_speed_mps": belt_speed_mps,
            "evaluated_items": len(evaluated),
            "correct_count": correct_n,
            "contaminated_count": contam_n,
            "rejected_count": rej_n,
            "missed_count": miss_n,
            "success_rate_pct": round(100.0 * correct_n / n_eval, 2),
            "contamination_rate_pct": round(100.0 * contam_n / n_eval, 2),
            "reject_rate_pct": round(100.0 * rej_n / n_eval, 2),
            "miss_rate_pct": round(100.0 * miss_n / n_eval, 2),
            "mean_grasp_error_mm": round(float(np.mean(grasp_errors_mm)) if grasp_errors_mm else 0.0, 2),
            "mean_latency_ms": round(mean_lat, 2),
            "fps": round(1000.0 / mean_lat if mean_lat > 0 else 0.0, 2),
            "throughput_items_per_min": round(correct_n / max(duration_min, 1e-6), 1),
        }
