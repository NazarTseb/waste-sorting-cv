"""Conveyor-aware multi-object tracker with temporal class smoothing and grasp prediction."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Detection:
    """Single-frame object detection result."""

    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    confidence: float


@dataclass
class TrackState:
    """Tracked waste item state along the sorting conveyor."""

    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    raw_class_id: int
    raw_confidence: float
    smoothed_class_id: int
    smoothed_confidence: float
    is_uncertain: bool
    age: int = 1
    lost_frames: int = 0
    picked: bool = False
    history: Deque[Tuple[int, float]] = field(default_factory=deque)

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


class ConveyorSortTracker:
    """Tracks waste items on a moving conveyor and stabilizes per-track class predictions.

    Key domain adaptations over a generic centroid tracker:
      1. Linear belt-motion compensation (dx = belt_speed_px_s * dt) before association.
      2. Optimal Hungarian matching combining IoU and normalized center distance.
      3. Exponentially decayed confidence-weighted temporal voting across frames.
      4. Latency-compensated grasp coordinate prediction and uncertainty rejection.
    """

    def __init__(
        self,
        iou_weight: float = 0.55,
        dist_weight: float = 0.45,
        max_cost: float = 0.75,
        max_lost_frames: int = 6,
        temporal_window: int = 7,
        temporal_decay: float = 0.85,
        reject_conf_threshold: float = 0.45,
        norm_distance_px: float = 160.0,
    ) -> None:
        self.iou_weight = iou_weight
        self.dist_weight = dist_weight
        self.max_cost = max_cost
        self.max_lost_frames = max_lost_frames
        self.temporal_window = temporal_window
        self.temporal_decay = temporal_decay
        self.reject_conf_threshold = reject_conf_threshold
        self.norm_distance_px = norm_distance_px

        self._next_id = 1
        self.tracks: Dict[int, TrackState] = {}

    def reset(self) -> None:
        """Reset all active tracks and ID counter."""
        self._next_id = 1
        self.tracks.clear()

    def _predict_bbox(
        self,
        bbox: Tuple[float, float, float, float],
        dx: float,
    ) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + dx, y1, x2 + dx, y2)

    def _smooth_class(self, history: Deque[Tuple[int, float]]) -> Tuple[int, float]:
        """Compute exponentially weighted confidence voting over recent observations."""
        scores: Dict[int, float] = defaultdict(float)
        total_weight = 0.0
        n = len(history)
        for idx, (cls_id, conf) in enumerate(history):
            weight = self.temporal_decay ** (n - 1 - idx)
            scores[cls_id] += weight * conf
            total_weight += weight
        best_cls = max(scores.items(), key=lambda kv: kv[1])[0]
        smoothed_conf = scores[best_cls] / max(total_weight, 1e-6)
        return best_cls, float(np.clip(smoothed_conf, 0.0, 1.0))

    def update(
        self,
        detections: List[Detection],
        dt_sec: float,
        belt_speed_px_s: float,
    ) -> List[TrackState]:
        """Advance tracks by dt_sec and associate incoming frame detections."""
        dx = belt_speed_px_s * dt_sec
        predicted_boxes: Dict[int, Tuple[float, float, float, float]] = {
            tid: self._predict_bbox(track.bbox_xyxy, dx)
            for tid, track in self.tracks.items()
        }

        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        matched_dets = set()

        if track_ids and detections:
            cost_matrix = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float32)
            for r, tid in enumerate(track_ids):
                pbox = predicted_boxes[tid]
                pcx = 0.5 * (pbox[0] + pbox[2])
                pcy = 0.5 * (pbox[1] + pbox[3])
                for c, det in enumerate(detections):
                    iou = compute_iou(pbox, det.bbox_xyxy)
                    dcx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
                    dcy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
                    dist = float(np.hypot(dcx - pcx, dcy - pcy))
                    norm_dist = min(1.0, dist / self.norm_distance_px)
                    cost = self.iou_weight * (1.0 - iou) + self.dist_weight * norm_dist
                    if cost <= self.max_cost:
                        cost_matrix[r, c] = cost

            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] <= self.max_cost:
                    tid = track_ids[r]
                    det = detections[c]
                    track = self.tracks[tid]
                    track.bbox_xyxy = det.bbox_xyxy
                    track.raw_class_id = det.class_id
                    track.raw_confidence = det.confidence
                    track.lost_frames = 0
                    track.age += 1
                    track.history.append((det.class_id, det.confidence))
                    if len(track.history) > self.temporal_window:
                        track.history.popleft()
                    s_cls, s_conf = self._smooth_class(track.history)
                    track.smoothed_class_id = s_cls
                    track.smoothed_confidence = s_conf
                    track.is_uncertain = s_conf < self.reject_conf_threshold
                    matched_tracks.add(tid)
                    matched_dets.add(c)

        for tid in list(self.tracks.keys()):
            if tid not in matched_tracks:
                track = self.tracks[tid]
                track.lost_frames += 1
                track.bbox_xyxy = predicted_boxes[tid]
                if track.lost_frames > self.max_lost_frames:
                    del self.tracks[tid]

        for idx, det in enumerate(detections):
            if idx in matched_dets:
                continue
            hist: Deque[Tuple[int, float]] = deque([(det.class_id, det.confidence)])
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = TrackState(
                track_id=tid,
                bbox_xyxy=det.bbox_xyxy,
                raw_class_id=det.class_id,
                raw_confidence=det.confidence,
                smoothed_class_id=det.class_id,
                smoothed_confidence=det.confidence,
                is_uncertain=det.confidence < self.reject_conf_threshold,
                history=hist,
            )

        return list(self.tracks.values())

    @staticmethod
    def predict_grasp_point(
        track: TrackState,
        belt_speed_px_s: float,
        inference_latency_sec: float,
        actuation_delay_sec: float,
    ) -> Tuple[float, float]:
        """Predict (x_grasp, y_grasp) compensating for inference and actuator latency."""
        cx, cy = track.center
        total_delay = max(0.0, inference_latency_sec) + max(0.0, actuation_delay_sec)
        return (cx + belt_speed_px_s * total_delay, cy)
