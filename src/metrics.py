"""Evaluation metrics, latency benchmarking, and failure-case visualization."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def compute_f1(precision: float, recall: float) -> float:
    """Compute harmonic mean F1 score."""
    if precision + recall <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def benchmark_inference_speed(
    predict_fn: Callable[[np.ndarray], object],
    sample_images: List[np.ndarray],
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure per-frame inference latency (ms) and throughput (FPS)."""
    if not sample_images:
        return {"mean_latency_ms": 0.0, "p95_latency_ms": 0.0, "fps": 0.0}

    for i in range(warmup):
        predict_fn(sample_images[i % len(sample_images)])

    latencies_ms: List[float] = []
    for i in range(runs):
        img = sample_images[i % len(sample_images)]
        t0 = time.perf_counter()
        predict_fn(img)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
    }


def save_failure_cases_grid(
    failures: List[Dict],
    class_names: List[str],
    save_path: str | Path,
    max_cases: int = 6,
) -> None:
    """Render annotated visual grid of representative model failure cases.

    Each item in `failures` should contain:
      - image: BGR uint8 array
      - gt_box: (x1, y1, x2, y2)
      - gt_cls: int
      - pred_box: optional (x1, y1, x2, y2)
      - pred_cls: optional int
      - pred_conf: optional float
      - failure_type: str (e.g. 'Misclassification', 'Missed (FN)', 'False Positive')
    """
    selected = failures[:max_cases]
    if not selected:
        return

    cols = min(3, len(selected))
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), dpi=140)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, case in zip(axes_flat, selected):
        vis = case["image"].copy()
        if case.get("gt_box") is not None:
            x1, y1, x2, y2 = [int(v) for v in case["gt_box"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
            gt_name = class_names[case["gt_cls"]] if case.get("gt_cls") is not None else "?"
            cv2.putText(vis, f"GT: {gt_name}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2)

        if case.get("pred_box") is not None:
            px1, py1, px2, py2 = [int(v) for v in case["pred_box"]]
            cv2.rectangle(vis, (px1, py1), (px2, py2), (239, 68, 68), 2)
            p_name = class_names[case["pred_cls"]] if case.get("pred_cls") is not None else "?"
            p_conf = case.get("pred_conf", 0.0)
            cv2.putText(
                vis,
                f"Pred: {p_name} ({p_conf:.2f})",
                (px1, min(vis.shape[0] - 8, py2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (239, 68, 68),
                2,
            )

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(case.get("failure_type", "Error"), fontsize=10, fontweight="bold")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
