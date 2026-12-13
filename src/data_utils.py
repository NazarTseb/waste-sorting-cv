"""Dataset download, cleaning, anti-leakage deduplication, YOLO export, and EDA."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml


DEFAULT_CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_hf_garbage_dataset(
    repo_id: str = "keremberke/garbage-object-detection",
    output_dir: str | Path = "data/garbage_yolo",
    deduplicate_splits: bool = True,
) -> Dict:
    """Download HuggingFace garbage detection dataset and convert to clean YOLO format.

    Supports both zipped COCO exports inside the HF repo (data/*.zip) and fallback
    via `datasets.load_dataset`. Performs bounding-box validation and cross-split
    MD5 deduplication to prevent train/val/test leakage.
    """
    from huggingface_hub import snapshot_download

    out_root = Path(output_dir)
    raw_dir = out_root / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
    )

    zip_files = sorted(snapshot_path.rglob("*.zip"))
    extracted_dir = out_root / "_extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    split_map: Dict[str, Path] = {}
    if zip_files:
        for zf_path in zip_files:
            stem = zf_path.stem.lower()
            if "train" in stem:
                split_name = "train"
            elif "valid" in stem or "val" in stem:
                split_name = "valid"
            elif "test" in stem:
                split_name = "test"
            else:
                continue
            target = extracted_dir / split_name
            if not target.exists():
                with zipfile.ZipFile(zf_path, "r") as zf:
                    zf.extractall(target)
            split_map[split_name] = target
    else:
        for candidate in ["train", "valid", "validation", "test"]:
            p = snapshot_path / candidate
            if p.exists():
                norm = "valid" if candidate == "validation" else candidate
                split_map[norm] = p

    if not split_map:
        raise RuntimeError(
            f"No train/valid/test zip archives or folders found in snapshot of {repo_id}."
        )

    seen_train_hashes = set()
    stats = {
        "splits": {},
        "removed_duplicates": 0,
        "dropped_invalid_boxes": 0,
        "dropped_corrupted_images": 0,
        "class_names": list(DEFAULT_CLASSES),
    }

    canonical_names = list(DEFAULT_CLASSES)
    for split_name in ["train", "valid", "test"]:
        if split_name not in split_map:
            continue
        split_src = split_map[split_name]
        coco_jsons = list(split_src.rglob("*.json"))
        if not coco_jsons:
            raise RuntimeError(f"COCO annotation JSON not found in {split_src}")
        coco_path = coco_jsons[0]
        with coco_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_id_to_idx: Dict[int, int] = {}
        for cat in coco.get("categories", []):
            cname = str(cat["name"]).strip().lower()
            if cname in canonical_names:
                cat_id_to_idx[int(cat["id"])] = canonical_names.index(cname)

        img_by_id = {int(im["id"]): im for im in coco.get("images", [])}
        anns_by_img: Dict[int, List[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        yolo_img_dir = out_root / split_name / "images"
        yolo_lbl_dir = out_root / split_name / "labels"
        yolo_img_dir.mkdir(parents=True, exist_ok=True)
        yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

        class_counts = Counter()
        box_areas: List[float] = []
        valid_images = 0

        file_lookup = {
            p.name: p for p in split_src.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        }

        for img_id, im_info in img_by_id.items():
            fname = Path(im_info["file_name"]).name
            src_img = file_lookup.get(fname)
            if src_img is None or not src_img.exists():
                continue

            md5 = _file_md5(src_img)
            if deduplicate_splits:
                if split_name == "train":
                    seen_train_hashes.add(md5)
                elif md5 in seen_train_hashes:
                    stats["removed_duplicates"] += 1
                    continue

            img = cv2.imread(str(src_img))
            if img is None:
                stats["dropped_corrupted_images"] += 1
                continue
            h, w = img.shape[:2]
            if h <= 1 or w <= 1:
                stats["dropped_corrupted_images"] += 1
                continue

            yolo_lines = []
            for ann in anns_by_img.get(img_id, []):
                cid = int(ann.get("category_id", -1))
                if cid not in cat_id_to_idx:
                    continue
                cls_idx = cat_id_to_idx[cid]
                bx, by, bw, bh = [float(v) for v in ann["bbox"]]
                if bw <= 2.0 or bh <= 2.0:
                    stats["dropped_invalid_boxes"] += 1
                    continue
                cx = np.clip((bx + 0.5 * bw) / w, 0.0, 1.0)
                cy = np.clip((by + 0.5 * bh) / h, 0.0, 1.0)
                nw = np.clip(bw / w, 1e-4, 1.0)
                nh = np.clip(bh / h, 1e-4, 1.0)
                yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                class_counts[canonical_names[cls_idx]] += 1
                box_areas.append(float(nw * nh))

            if not yolo_lines:
                continue

            dst_img = yolo_img_dir / fname
            shutil.copy2(src_img, dst_img)
            dst_lbl = yolo_lbl_dir / (Path(fname).stem + ".txt")
            dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            valid_images += 1

        stats["splits"][split_name] = {
            "images": valid_images,
            "instances": int(sum(class_counts.values())),
            "class_counts": dict(class_counts),
            "median_rel_area": float(np.median(box_areas)) if box_areas else 0.0,
        }

    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(canonical_names),
        "names": canonical_names,
    }
    yaml_path = out_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    stats["data_yaml"] = str(yaml_path)
    return stats


def plot_eda_summary(stats: Dict, save_path: str | Path) -> None:
    """Plot dataset split sizes and per-class instance counts for the coursework report."""
    classes = stats["class_names"]
    splits = [s for s in ["train", "valid", "test"] if s in stats["splits"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    x = np.arange(len(classes))
    width = 0.25
    colors = ["#2563eb", "#16a34a", "#ea580c"]
    for i, sp in enumerate(splits):
        counts = [stats["splits"][sp]["class_counts"].get(c, 0) for c in classes]
        axes[0].bar(x + (i - 1) * width, counts, width, label=sp.capitalize(), color=colors[i % len(colors)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=20, ha="right")
    axes[0].set_ylabel("Кількість анотованих об'єктів")
    axes[0].set_title("Розподіл класів відходів за вибірками")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()

    img_counts = [stats["splits"][sp]["images"] for sp in splits]
    bars = axes[1].bar([sp.capitalize() for sp in splits], img_counts, color=colors[: len(splits)])
    for bar, val in zip(bars, img_counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(img_counts) * 0.02,
            str(val),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[1].set_ylabel("Кількість зображень")
    axes[1].set_title("Розподіл зображень між вибірками (після очищення)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def extract_test_waste_crops(
    dataset_root: str | Path,
    class_names: List[str],
    max_per_class: int = 25,
    min_box_px: int = 36,
) -> Dict[int, List[np.ndarray]]:
    """Extract real waste item crops from the held-out test split for conveyor simulation."""
    root = Path(dataset_root)
    img_dir = root / "test" / "images"
    lbl_dir = root / "test" / "labels"
    crops: Dict[int, List[np.ndarray]] = defaultdict(list)
    if not img_dir.exists() or not lbl_dir.exists():
        return crops

    for img_path in sorted(img_dir.glob("*")):
        if all(len(crops[c]) >= max_per_class for c in range(len(class_names))):
            break
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            if len(crops[cls_id]) >= max_per_class:
                continue
            cx, cy, bw, bh = [float(v) for v in parts[1:]]
            x1 = max(0, int((cx - 0.5 * bw) * w))
            y1 = max(0, int((cy - 0.5 * bh) * h))
            x2 = min(w, int((cx + 0.5 * bw) * w))
            y2 = min(h, int((cy + 0.5 * bh) * h))
            if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                continue
            if (x2 - x1) * (y2 - y1) > 0.78 * w * h:
                continue
            crop = img[y1:y2, x1:x2].copy()
            crops[cls_id].append(crop)
    return crops
