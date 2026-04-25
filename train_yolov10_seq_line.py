import argparse
import csv
import json
import os
import random
import time
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset

from ultralytics.nn.tasks import SeqLineModel, attempt_load_one_weight

from train_yolov10_seq_points import ROOT, format_gpu_memory, save_json, set_seed
from ultralytics.utils import YAML
from seqline_postprocess import PostprocessConfig, sample_points_from_prob_map
from seqline_multitask import SeqLineAngularWrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RDK X5 / BPU-friendly YOLOv10 path-line model.")
    parser.add_argument("--data-config", type=Path, default=None, help="Optional prepared data config JSON/YAML.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_1\train\annote\frames"),
        help="Directory containing training images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_1\train\annote\labels_out"),
        help="Directory containing JSON labels.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=Path(r"D:\dachuang\test_8\yolov10n.pt"),
        help="YOLO weights used to initialize the backbone and neck.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_line_x5"),
        help="Directory for checkpoints and logs.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--split", choices=["chronological", "random"], default="chronological")
    parser.add_argument("--target-width", type=int, default=1920)
    parser.add_argument("--target-height", type=int, default=1080)
    parser.add_argument("--num-points", type=int, default=15, help="Point count only for evaluation and inference sampling.")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--mask-line-width", type=int, default=7, help="Polyline width on the training mask.")
    parser.add_argument("--mask-point-radius", type=int, default=3, help="Radius for endpoint reinforcement.")
    parser.add_argument("--pos-weight", type=float, default=8.0, help="Positive class weight for BCE.")
    parser.add_argument("--lambda-bce", type=float, default=1.0)
    parser.add_argument("--lambda-dice", type=float, default=1.0)
    parser.add_argument("--sample-threshold", type=float, default=0.35, help="Threshold for CPU point extraction metrics.")
    parser.add_argument("--use-bottom-crop", action="store_true", help="Crop away the top region before training.")
    parser.add_argument("--bottom-crop-ratio", type=float, default=0.45, help="Crop top ratio when --use-bottom-crop is enabled.")
    parser.add_argument("--aug-photometric-prob", type=float, default=0.85, help="Random color/brightness augmentation probability.")
    parser.add_argument("--aug-blur-prob", type=float, default=0.45, help="Random gaussian/motion blur probability.")
    parser.add_argument("--aug-shadow-prob", type=float, default=0.35, help="Random shadow augmentation probability.")
    parser.add_argument("--aug-occluder-prob", type=float, default=0.40, help="Random obstacle occluder augmentation probability.")
    parser.add_argument("--aug-max-occluders", type=int, default=2, help="Max synthetic occluders per training image.")
    parser.add_argument("--aug-distractor-prob", type=float, default=0.30, help="Random fake-line / distractor augmentation probability.")
    parser.add_argument("--aug-max-distractors", type=int, default=3, help="Max synthetic distractor lines per training image.")
    parser.add_argument("--log-interval", type=int, default=10, help="Print batch progress every N batches. 0 disables batch logging.")
    parser.add_argument("--enable-angular-z", action="store_true", help="Enable joint angular_z regression (SeqLine + angular_z).")
    parser.add_argument("--frames-csv", type=Path, default=None, help="Optional frames.csv containing angular_z labels.")
    parser.add_argument("--control-csv", type=Path, default=None, help="Optional control.csv used when frames.csv lacks angular_z.")
    parser.add_argument("--angular-field", type=str, default="angular_z", help="Column/key name used as angular target.")
    parser.add_argument("--angular-weight", type=float, default=0.2, help="Loss weight for angular_z regression branch.")
    parser.add_argument("--angular-huber-beta", type=float, default=0.05, help="SmoothL1 beta for angular_z regression.")
    parser.add_argument("--angular-head-dim", type=int, default=32, help="Hidden channels for the angular_z regression head.")
    parser.add_argument(
        "--val-px-each-epoch",
        action="store_true",
        help="Compute the CPU-heavy val_px metric after every epoch instead of only once after training.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def make_divisible(value: int, divisor: int = 32) -> int:
    return int(np.ceil(value / divisor) * divisor)


def load_data_config(path: Path) -> Dict:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return YAML.load(path)


def to_float(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def load_csv_rows(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None or not path.exists():
        return []
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8", errors="ignore")
    text = text.replace("\x00", "")
    reader = csv.DictReader(text.splitlines())
    rows: List[Dict[str, str]] = []
    for row in reader:
        if not isinstance(row, dict):
            continue
        rows.append({str(key): str(value) for key, value in row.items() if key is not None and value is not None})
    return rows


def build_angular_lookup(
    frames_csv: Optional[Path],
    control_csv: Optional[Path],
    angular_field: str,
) -> Dict[str, float]:
    lookup: Dict[str, float] = {}
    control_map: Dict[str, float] = {}
    for row in load_csv_rows(control_csv):
        control_time = row.get("control_time_ns")
        if not control_time:
            continue
        angular_value = to_float(row.get(angular_field))
        if math.isfinite(angular_value):
            control_map[control_time] = angular_value

    for row in load_csv_rows(frames_csv):
        image_file = row.get("image_file") or row.get("image_name")
        if not image_file:
            continue
        angular_value = to_float(row.get(angular_field))
        if not math.isfinite(angular_value):
            control_time = row.get("control_time_ns")
            if control_time:
                angular_value = control_map.get(control_time, float("nan"))
        if not math.isfinite(angular_value):
            continue
        image_name = Path(image_file).name
        image_stem = Path(image_file).stem
        lookup[image_file] = angular_value
        lookup[image_name] = angular_value
        lookup[image_stem] = angular_value
    return lookup


def normalize_points_array(points: Sequence[Sequence[float]]) -> np.ndarray:
    if not points:
        return np.zeros((0, 2), dtype=np.float32)
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2:
        return np.zeros((0, 2), dtype=np.float32)
    return array


def evenly_sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if len(points) == 1:
        return np.repeat(points, num_points, axis=0)
    indices = np.linspace(0, len(points) - 1, num_points).round().astype(np.int32)
    return points[indices]


def sort_bottom_to_top(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    order = np.argsort(-points[:, 1])
    return points[order]


def crop_points(points: np.ndarray, crop_y: int, crop_h: int) -> np.ndarray:
    if len(points) == 0:
        return points
    cropped = points.copy()
    cropped[:, 1] -= float(crop_y)
    valid = (cropped[:, 1] >= 0.0) & (cropped[:, 1] < float(crop_h))
    return cropped[valid]


def draw_line_mask_from_points(
    points: np.ndarray,
    canvas_size: Tuple[int, int],
    line_width: int,
    point_radius: int,
) -> np.ndarray:
    height, width = canvas_size
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    if len(points) == 0:
        return np.zeros((height, width), dtype=np.float32)
    coords = [(float(x), float(y)) for x, y in points]
    if len(coords) >= 2:
        draw.line(coords, fill=255, width=max(1, line_width))
    for x, y in coords:
        draw.ellipse((x - point_radius, y - point_radius, x + point_radius, y + point_radius), fill=255)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def build_motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    center = (kernel_size / 2.0 - 0.5, kernel_size / 2.0 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (kernel_size, kernel_size))
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 1e-6:
        kernel[kernel_size // 2, :] = 1.0
        kernel_sum = float(kernel.sum())
    return kernel / kernel_sum


def apply_photometric_augmentation(image_array: np.ndarray) -> np.ndarray:
    image = image_array.astype(np.float32)
    channel_scale = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    image = np.clip(image * channel_scale, 0.0, 1.0)
    gain = random.uniform(0.85, 1.15)
    bias = random.uniform(-0.08, 0.08)
    image = np.clip(image * gain + bias, 0.0, 1.0)
    if random.random() < 0.7:
        gamma = random.uniform(0.85, 1.20)
        image = np.clip(np.power(np.clip(image, 0.0, 1.0), gamma), 0.0, 1.0)
    if random.random() < 0.35:
        noise_sigma = random.uniform(0.003, 0.02)
        noise = np.random.normal(0.0, noise_sigma, size=image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)
    return image


def apply_blur_augmentation(image_array: np.ndarray) -> np.ndarray:
    image = image_array.astype(np.float32)
    if random.random() < 0.55:
        kernel_size = random.choice([3, 5, 7, 9])
        sigma = random.uniform(0.6, 2.2)
        image = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma)
    else:
        kernel_size = random.choice([5, 7, 9, 11])
        angle = random.uniform(-75.0, 75.0)
        kernel = build_motion_kernel(kernel_size, angle)
        image = cv2.filter2D(image, -1, kernel)
    return np.clip(image, 0.0, 1.0)


def apply_shadow_augmentation(image_array: np.ndarray) -> np.ndarray:
    height, width = image_array.shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    point_count = random.randint(4, 6)
    points = []
    for _ in range(point_count):
        points.append(
            [
                random.randint(0, width - 1),
                random.randint(int(height * 0.15), height - 1),
            ]
        )
    polygon = np.asarray(points, dtype=np.int32)
    cv2.fillConvexPoly(mask, polygon, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=15.0, sigmaY=15.0)
    strength = random.uniform(0.35, 0.65)
    shaded = image_array * (1.0 - mask[..., None] * strength)
    return np.clip(shaded, 0.0, 1.0)


def apply_distractor_line_augmentation(image_array: np.ndarray, max_distractors: int) -> np.ndarray:
    height, width = image_array.shape[:2]
    canvas = np.clip(image_array * 255.0, 0.0, 255.0).astype(np.uint8)
    distractor_count = random.randint(1, max(1, max_distractors))
    dark_palette = [
        (18, 18, 18),
        (30, 30, 30),
        (24, 32, 40),
        (36, 28, 18),
    ]

    for _ in range(distractor_count):
        shape_type = random.choice(["polyline", "dash", "edge"])
        color = dark_palette[random.randint(0, len(dark_palette) - 1)]
        thickness = random.randint(3, 10)

        if shape_type == "polyline":
            point_count = random.randint(3, 5)
            xs = np.linspace(
                random.randint(0, int(width * 0.35)),
                random.randint(int(width * 0.55), width - 1),
                point_count,
            )
            points = []
            for x in xs:
                y = random.randint(int(height * 0.30), height - 1)
                points.append([int(x), int(y)])
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)
        elif shape_type == "dash":
            y = random.randint(int(height * 0.35), height - 1)
            start_x = random.randint(0, int(width * 0.65))
            seg_count = random.randint(3, 6)
            for seg_idx in range(seg_count):
                seg_w = random.randint(max(10, width // 30), max(16, width // 12))
                x0 = start_x + seg_idx * random.randint(max(12, width // 25), max(20, width // 10))
                if x0 >= width - 1:
                    break
                x1 = min(width - 1, x0 + seg_w)
                y_jitter = random.randint(-10, 10)
                cv2.line(canvas, (x0, np.clip(y + y_jitter, 0, height - 1)), (x1, np.clip(y + y_jitter, 0, height - 1)), color, thickness, cv2.LINE_AA)
        else:
            x = random.choice([random.randint(0, int(width * 0.12)), random.randint(int(width * 0.88), width - 1)])
            y0 = random.randint(int(height * 0.20), int(height * 0.65))
            y1 = min(height - 1, y0 + random.randint(max(20, height // 10), max(40, height // 3)))
            cv2.line(canvas, (x, y0), (x, y1), color, thickness, cv2.LINE_AA)

    if random.random() < 0.65:
        kernel = random.choice([3, 5])
        canvas = cv2.GaussianBlur(canvas, (kernel, kernel), sigmaX=random.uniform(0.4, 1.2), sigmaY=random.uniform(0.4, 1.2))
    return canvas.astype(np.float32) / 255.0


def apply_occluder_augmentation(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    padded_points: np.ndarray,
    valid_mask: np.ndarray,
    max_occluders: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image_array.shape[:2]
    occlusion_mask = np.zeros((height, width), dtype=np.uint8)
    occluder_count = random.randint(1, max(1, max_occluders))
    color_bank = np.asarray(
        [
            [0.92, 0.44, 0.08],
            [0.18, 0.46, 0.92],
            [0.25, 0.25, 0.25],
            [0.80, 0.80, 0.80],
            [0.85, 0.20, 0.20],
        ],
        dtype=np.float32,
    )

    for _ in range(occluder_count):
        shape_type = random.choice(["rect", "ellipse", "polygon"])
        occ_w = random.randint(max(18, int(width * 0.07)), max(24, int(width * 0.22)))
        occ_h = random.randint(max(18, int(height * 0.06)), max(24, int(height * 0.20)))
        center_x = random.randint(int(width * 0.15), int(width * 0.85))
        center_y = random.randint(int(height * 0.38), int(height * 0.95))

        if shape_type == "rect":
            x0 = max(0, center_x - occ_w // 2)
            y0 = max(0, center_y - occ_h // 2)
            x1 = min(width - 1, center_x + occ_w // 2)
            y1 = min(height - 1, center_y + occ_h // 2)
            cv2.rectangle(occlusion_mask, (x0, y0), (x1, y1), 255, thickness=-1)
        elif shape_type == "ellipse":
            axes = (max(8, occ_w // 2), max(8, occ_h // 2))
            angle = random.uniform(0.0, 180.0)
            cv2.ellipse(occlusion_mask, (center_x, center_y), axes, angle, 0.0, 360.0, 255, thickness=-1)
        else:
            point_count = random.randint(5, 7)
            pts = []
            for idx in range(point_count):
                theta = (2.0 * math.pi * idx) / point_count + random.uniform(-0.25, 0.25)
                radius_x = occ_w * random.uniform(0.35, 0.55)
                radius_y = occ_h * random.uniform(0.35, 0.55)
                pts.append(
                    [
                        int(np.clip(center_x + math.cos(theta) * radius_x, 0, width - 1)),
                        int(np.clip(center_y + math.sin(theta) * radius_y, 0, height - 1)),
                    ]
                )
            cv2.fillConvexPoly(occlusion_mask, np.asarray(pts, dtype=np.int32), 255)

    obstacle_color = color_bank[random.randint(0, len(color_bank) - 1)]
    image = image_array.copy()
    occ = occlusion_mask > 0
    image[occ] = image[occ] * 0.22 + obstacle_color * 0.78

    shadow_shift = random.randint(4, 16)
    shadow_mask = np.zeros_like(occlusion_mask)
    if shadow_shift < height:
        shadow_mask[shadow_shift:, :] = occlusion_mask[:-shadow_shift, :]
        shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=6.0, sigmaY=6.0)
        shadow_strength = (shadow_mask.astype(np.float32) / 255.0) * random.uniform(0.08, 0.20)
        image *= (1.0 - shadow_strength[..., None])

    mask_array = mask_array.copy()
    mask_array[occ] = 0.0
    valid_mask = valid_mask.copy()
    for point_index in range(len(valid_mask)):
        if valid_mask[point_index] <= 0:
            continue
        px = int(round(padded_points[point_index, 0] * max(width - 1, 1)))
        py = int(round(padded_points[point_index, 1] * max(height - 1, 1)))
        px = int(np.clip(px, 0, width - 1))
        py = int(np.clip(py, 0, height - 1))
        if occlusion_mask[py, px] > 0:
            valid_mask[point_index] = 0.0
    return np.clip(image, 0.0, 1.0), mask_array, valid_mask


class SequenceLineDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        target_size: Tuple[int, int],
        num_points: int,
        mask_line_width: int,
        mask_point_radius: int,
        augment: bool,
        use_bottom_crop: bool,
        bottom_crop_ratio: float,
        aug_photometric_prob: float,
        aug_blur_prob: float,
        aug_shadow_prob: float,
        aug_occluder_prob: float,
        aug_max_occluders: int,
        aug_distractor_prob: float,
        aug_max_distractors: int,
        angular_lookup: Optional[Dict[str, float]] = None,
        angular_field: str = "angular_z",
    ) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.num_points = num_points
        self.mask_line_width = mask_line_width
        self.mask_point_radius = mask_point_radius
        self.augment = augment
        self.use_bottom_crop = use_bottom_crop
        self.bottom_crop_ratio = bottom_crop_ratio
        self.aug_photometric_prob = aug_photometric_prob
        self.aug_blur_prob = aug_blur_prob
        self.aug_shadow_prob = aug_shadow_prob
        self.aug_occluder_prob = aug_occluder_prob
        self.aug_max_occluders = aug_max_occluders
        self.aug_distractor_prob = aug_distractor_prob
        self.aug_max_distractors = aug_max_distractors
        self.angular_lookup = angular_lookup or {}
        self.angular_field = angular_field
        self.train_size = (
            make_divisible(target_size[0]),
            make_divisible(target_size[1]),
        )
        self.items = self._build_items()
        if not self.items:
            raise RuntimeError(f"No usable samples found in {labels_dir}")

    def _resolve_image_path(self, payload: Dict, label_path: Path) -> Optional[Path]:
        candidates: List[Path] = []
        image_name = payload.get("image_name")
        image_path = payload.get("image_path")
        if image_name:
            candidates.append(self.images_dir / image_name)
        if image_path:
            raw_path = Path(str(image_path))
            if raw_path.is_absolute():
                candidates.append(raw_path)
            else:
                candidates.append(self.images_dir.parent / raw_path)
                candidates.append(self.images_dir / raw_path.name)
                candidates.append(label_path.parent / raw_path)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _extract_full_points(self, payload: Dict) -> np.ndarray:
        if "points_img_padded" in payload:
            points = normalize_points_array(payload.get("points_img_padded", []))
            valid_mask = np.asarray(payload.get("valid_mask", []), dtype=np.float32)
            if len(valid_mask) == len(points) and len(points) > 0:
                points = points[valid_mask > 0]
            return sort_bottom_to_top(points)
        for key in ("curve_points", "fit_points", "scan_points", "points_img", "sample_points"):
            points = normalize_points_array(payload.get(key, []))
            if len(points) > 0:
                return sort_bottom_to_top(points)
        return np.zeros((0, 2), dtype=np.float32)

    def _extract_anchor_points(self, payload: Dict, full_points: np.ndarray) -> np.ndarray:
        for key in ("sample_points", "points_img", "curve_points", "fit_points", "scan_points"):
            points = normalize_points_array(payload.get(key, []))
            if len(points) > 0:
                return sort_bottom_to_top(evenly_sample_points(sort_bottom_to_top(points), self.num_points))
        return sort_bottom_to_top(evenly_sample_points(full_points, self.num_points))

    def _build_items(self) -> List[Dict]:
        items: List[Dict] = []
        for label_path in sorted(self.labels_dir.glob("*.json"), key=lambda path: path.name):
            if label_path.name == "all_labels.json":
                continue
            with label_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            if not isinstance(payload, dict):
                continue
            image_path = self._resolve_image_path(payload, label_path)
            if image_path is None:
                continue
            full_points = self._extract_full_points(payload)
            anchor_points = self._extract_anchor_points(payload, full_points)
            angular_value = to_float(payload.get(self.angular_field))
            if not math.isfinite(angular_value):
                image_name = str(payload.get("image_name", image_path.name))
                candidates = [image_name, Path(image_name).name, Path(image_name).stem, image_path.name, image_path.stem]
                for key in candidates:
                    value = self.angular_lookup.get(key)
                    if value is not None and math.isfinite(value):
                        angular_value = float(value)
                        break
            items.append(
                {
                    "image_path": image_path,
                    "image_name": payload.get("image_name", image_path.name),
                    "label_path": label_path,
                    "full_points": full_points,
                    "anchor_points": anchor_points,
                    "has_target": bool(len(full_points) > 0),
                    "angular_z": float(angular_value) if math.isfinite(angular_value) else 0.0,
                    "has_angular_z": bool(math.isfinite(angular_value)),
                }
            )
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        image = Image.open(item["image_path"]).convert("RGB")
        orig_w, orig_h = image.size

        full_points = item["full_points"].copy()
        anchor_points = item["anchor_points"].copy()

        proc_w, proc_h = orig_w, orig_h
        crop_y = 0
        if self.use_bottom_crop:
            crop_y = int(orig_h * self.bottom_crop_ratio)
            image = image.crop((0, crop_y, orig_w, orig_h))
            proc_w, proc_h = image.size
            full_points = crop_points(full_points, crop_y, proc_h)
            anchor_points = crop_points(anchor_points, crop_y, proc_h)

        image = image.resize(self.train_size, Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0

        mask_points = full_points.copy()
        if len(mask_points) > 0:
            mask_points[:, 0] *= float(self.train_size[0]) / max(float(proc_w), 1.0)
            mask_points[:, 1] *= float(self.train_size[1]) / max(float(proc_h), 1.0)
        mask_array = draw_line_mask_from_points(
            mask_points,
            canvas_size=(self.train_size[1], self.train_size[0]),
            line_width=self.mask_line_width,
            point_radius=self.mask_point_radius,
        )
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).float()

        padded_points = np.zeros((self.num_points, 2), dtype=np.float32)
        valid_mask = np.zeros((self.num_points,), dtype=np.float32)
        count = min(len(anchor_points), self.num_points)
        if count > 0:
            anchor_points = anchor_points[:count]
            anchor_points[:, 0] /= max(float(proc_w), 1.0)
            anchor_points[:, 1] /= max(float(proc_h), 1.0)
            padded_points[:count] = np.clip(anchor_points, 0.0, 1.0)
            valid_mask[:count] = 1.0

        if self.augment and random.random() < 0.5:
            image_array = np.ascontiguousarray(np.flip(image_array, axis=1))
            mask_array = np.ascontiguousarray(np.flip(mask_array, axis=1))
            valid = valid_mask > 0
            padded_points[valid, 0] = 1.0 - padded_points[valid, 0]

        if self.augment and random.random() < self.aug_photometric_prob:
            image_array = apply_photometric_augmentation(image_array)
        if self.augment and random.random() < self.aug_shadow_prob:
            image_array = apply_shadow_augmentation(image_array)
        if self.augment and random.random() < self.aug_distractor_prob:
            image_array = apply_distractor_line_augmentation(image_array, self.aug_max_distractors)
        if self.augment and item["has_target"] and random.random() < self.aug_occluder_prob:
            image_array, mask_array, valid_mask = apply_occluder_augmentation(
                image_array=image_array,
                mask_array=mask_array,
                padded_points=padded_points,
                valid_mask=valid_mask,
                max_occluders=self.aug_max_occluders,
            )
        if self.augment and random.random() < self.aug_blur_prob:
            image_array = apply_blur_augmentation(image_array)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image_array)).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_array)).unsqueeze(0).float()
        proc_size = torch.tensor([float(proc_w), float(proc_h)], dtype=torch.float32)
        angular_target = torch.tensor(float(item["angular_z"]), dtype=torch.float32)
        angular_valid = torch.tensor(1.0 if item["has_angular_z"] else 0.0, dtype=torch.float32)
        meta = {
            "image_name": item["image_name"],
            "label_path": str(item["label_path"]),
            "has_target": item["has_target"],
            "has_angular_z": item["has_angular_z"],
            "crop_y": crop_y,
        }
        return (
            image_tensor,
            mask_tensor,
            torch.from_numpy(padded_points),
            torch.from_numpy(valid_mask),
            proc_size,
            angular_target,
            angular_valid,
            meta,
        )


def split_indices(dataset: SequenceLineDataset, val_ratio: float, split_mode: str, seed: int) -> Tuple[List[int], List[int]]:
    positives = [idx for idx, item in enumerate(dataset.items) if item["has_target"]]
    negatives = [idx for idx, item in enumerate(dataset.items) if not item["has_target"]]

    def split_bucket(indices: Sequence[int], bucket_seed: int) -> Tuple[List[int], List[int]]:
        if not indices:
            return [], []
        if len(indices) == 1:
            return list(indices), []
        ordered = list(indices)
        if split_mode == "random":
            rng = random.Random(bucket_seed)
            rng.shuffle(ordered)
        val_count = max(1, int(round(len(ordered) * val_ratio)))
        val_count = min(val_count, len(ordered) - 1)
        return ordered[:-val_count], ordered[-val_count:]

    pos_train, pos_val = split_bucket(positives, seed)
    neg_train, neg_val = split_bucket(negatives, seed + 1)
    train_indices = sorted(pos_train + neg_train)
    val_indices = sorted(pos_val + neg_val)
    if not train_indices or not val_indices:
        raise RuntimeError("Split failed to produce both train and val subsets.")
    return train_indices, val_indices


def collate_fn_line(batch):
    images, masks, points, point_masks, proc_sizes, angular_targets, angular_masks, metas = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(masks),
        torch.stack(points),
        torch.stack(point_masks),
        torch.stack(proc_sizes),
        torch.stack(angular_targets),
        torch.stack(angular_masks),
        list(metas),
    )


def build_datasets(args: argparse.Namespace) -> Tuple[Dataset, Dataset, Dict[str, object]]:
    target_size = (args.target_width, args.target_height)
    angular_lookup = build_angular_lookup(
        frames_csv=args.frames_csv if args.enable_angular_z else None,
        control_csv=args.control_csv if args.enable_angular_z else None,
        angular_field=args.angular_field,
    )

    if args.data_config:
        data_config_path = Path(args.data_config)
        if not data_config_path.exists():
            raise FileNotFoundError(f"Data config not found: {data_config_path}")
        data_cfg = load_data_config(data_config_path)
        train_cfg = data_cfg["train"]
        val_cfg = data_cfg["val"]
        args.num_points = int(data_cfg.get("num_points", data_cfg.get("seq_shape", [args.num_points, 2])[0]))
        args.hidden_dim = int(data_cfg.get("hidden_dim", args.hidden_dim))

        train_dataset = SequenceLineDataset(
            images_dir=Path(train_cfg["images"]),
            labels_dir=Path(train_cfg["labels"]),
            target_size=target_size,
            num_points=args.num_points,
            mask_line_width=args.mask_line_width,
            mask_point_radius=args.mask_point_radius,
            augment=True,
            use_bottom_crop=args.use_bottom_crop,
            bottom_crop_ratio=args.bottom_crop_ratio,
            aug_photometric_prob=args.aug_photometric_prob,
            aug_blur_prob=args.aug_blur_prob,
            aug_shadow_prob=args.aug_shadow_prob,
            aug_occluder_prob=args.aug_occluder_prob,
            aug_max_occluders=args.aug_max_occluders,
            aug_distractor_prob=args.aug_distractor_prob,
            aug_max_distractors=args.aug_max_distractors,
            angular_lookup=angular_lookup,
            angular_field=args.angular_field,
        )
        val_dataset = SequenceLineDataset(
            images_dir=Path(val_cfg["images"]),
            labels_dir=Path(val_cfg["labels"]),
            target_size=target_size,
            num_points=args.num_points,
            mask_line_width=args.mask_line_width,
            mask_point_radius=args.mask_point_radius,
            augment=False,
            use_bottom_crop=args.use_bottom_crop,
            bottom_crop_ratio=args.bottom_crop_ratio,
            aug_photometric_prob=0.0,
            aug_blur_prob=0.0,
            aug_shadow_prob=0.0,
            aug_occluder_prob=0.0,
            aug_max_occluders=args.aug_max_occluders,
            aug_distractor_prob=0.0,
            aug_max_distractors=args.aug_max_distractors,
            angular_lookup=angular_lookup,
            angular_field=args.angular_field,
        )
        split_summary = {
            "data_config": str(data_config_path),
            "train_images_dir": str(train_cfg["images"]),
            "train_labels_dir": str(train_cfg["labels"]),
            "val_images_dir": str(val_cfg["images"]),
            "val_labels_dir": str(val_cfg["labels"]),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "train_positive": sum(1 for item in train_dataset.items if item["has_target"]),
            "val_positive": sum(1 for item in val_dataset.items if item["has_target"]),
            "train_angular_supervised": sum(1 for item in train_dataset.items if item["has_angular_z"]),
            "val_angular_supervised": sum(1 for item in val_dataset.items if item["has_angular_z"]),
            "train_size": list(train_dataset.train_size),
            "angular_lookup_count": len(angular_lookup),
        }
        return train_dataset, val_dataset, split_summary

    dataset = SequenceLineDataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        target_size=target_size,
        num_points=args.num_points,
        mask_line_width=args.mask_line_width,
        mask_point_radius=args.mask_point_radius,
        augment=True,
        use_bottom_crop=args.use_bottom_crop,
        bottom_crop_ratio=args.bottom_crop_ratio,
        aug_photometric_prob=args.aug_photometric_prob,
        aug_blur_prob=args.aug_blur_prob,
        aug_shadow_prob=args.aug_shadow_prob,
        aug_occluder_prob=args.aug_occluder_prob,
        aug_max_occluders=args.aug_max_occluders,
        aug_distractor_prob=args.aug_distractor_prob,
        aug_max_distractors=args.aug_max_distractors,
        angular_lookup=angular_lookup,
        angular_field=args.angular_field,
    )
    train_indices, val_indices = split_indices(dataset, args.val_ratio, args.split, args.seed)
    train_dataset = Subset(dataset, train_indices)
    val_source = SequenceLineDataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        target_size=target_size,
        num_points=args.num_points,
        mask_line_width=args.mask_line_width,
        mask_point_radius=args.mask_point_radius,
        augment=False,
        use_bottom_crop=args.use_bottom_crop,
        bottom_crop_ratio=args.bottom_crop_ratio,
        aug_photometric_prob=0.0,
        aug_blur_prob=0.0,
        aug_shadow_prob=0.0,
        aug_occluder_prob=0.0,
        aug_max_occluders=args.aug_max_occluders,
        aug_distractor_prob=0.0,
        aug_max_distractors=args.aug_max_distractors,
        angular_lookup=angular_lookup,
        angular_field=args.angular_field,
    )
    val_dataset = Subset(val_source, val_indices)
    split_summary = {
        "data_config": None,
        "train_images_dir": str(args.images_dir),
        "train_labels_dir": str(args.labels_dir),
        "val_images_dir": str(args.images_dir),
        "val_labels_dir": str(args.labels_dir),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "train_positive": sum(1 for idx in train_indices if dataset.items[idx]["has_target"]),
        "val_positive": sum(1 for idx in val_indices if dataset.items[idx]["has_target"]),
        "train_angular_supervised": sum(1 for idx in train_indices if dataset.items[idx]["has_angular_z"]),
        "val_angular_supervised": sum(1 for idx in val_indices if dataset.items[idx]["has_angular_z"]),
        "train_size": list(dataset.train_size),
        "angular_lookup_count": len(angular_lookup),
    }
    return train_dataset, val_dataset, split_summary


class LineMaskLoss(nn.Module):
    def __init__(self, pos_weight: float, lambda_bce: float, lambda_dice: float) -> None:
        super().__init__()
        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = 1.0 - ((2.0 * intersection + 1.0) / (denom + 1.0))
        dice = dice.mean()
        total = self.lambda_bce * bce + self.lambda_dice * dice
        return total, {
            "loss_total": total.detach(),
            "loss_bce": bce.detach(),
            "loss_dice": dice.detach(),
        }


def compute_avg_l2_pixel_error(
    logits: torch.Tensor,
    target_points: torch.Tensor,
    target_mask: torch.Tensor,
    proc_size: torch.Tensor,
    num_points: int,
    threshold: float,
) -> float:
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    target_points_np = target_points.detach().cpu().numpy()
    target_mask_np = target_mask.detach().cpu().numpy()
    proc_size_np = proc_size.detach().cpu().numpy()
    total_dist = 0.0
    total_count = 0
    post_cfg = PostprocessConfig(threshold=threshold, num_points=num_points)
    for prob_map, gt_points, gt_mask, size in zip(probs, target_points_np, target_mask_np, proc_size_np):
        pred_points, _ = sample_points_from_prob_map(prob_map[0], post_cfg)
        valid = gt_mask > 0
        if not np.any(valid):
            continue
        width, height = float(size[0]), float(size[1])
        pred_px = pred_points.copy()
        gt_px = gt_points.copy()
        pred_px[:, 0] *= width
        pred_px[:, 1] *= height
        gt_px[:, 0] *= width
        gt_px[:, 1] *= height
        dist = np.sqrt(((pred_px[valid] - gt_px[valid]) ** 2).sum(axis=1))
        total_dist += float(dist.sum())
        total_count += int(valid.sum())
    return total_dist / max(total_count, 1)


def print_run_summary(args: argparse.Namespace, split_summary: Dict[str, object], device: torch.device) -> None:
    print("[TRAIN] SeqLine X5 training")
    print(f"[DATA] train={split_summary.get('train_samples', 0)} val={split_summary.get('val_samples', 0)}")
    print(f"[DATA] train_positive={split_summary.get('train_positive', 0)} val_positive={split_summary.get('val_positive', 0)}")
    if args.enable_angular_z:
        print(
            f"[DATA] train_angular={split_summary.get('train_angular_supervised', 0)} "
            f"val_angular={split_summary.get('val_angular_supervised', 0)} "
            f"lookup={split_summary.get('angular_lookup_count', 0)}"
        )
    print(f"[ARGS] device={device} batch={args.batch_size} imgsz={args.target_width}x{args.target_height}")
    print(f"[ARGS] crop={args.use_bottom_crop} crop_ratio={args.bottom_crop_ratio:.2f} num_points={args.num_points}")
    print(
        f"[ARGS] aug photo={args.aug_photometric_prob:.2f} "
        f"blur={args.aug_blur_prob:.2f} shadow={args.aug_shadow_prob:.2f} "
        f"occluder={args.aug_occluder_prob:.2f} max_occ={args.aug_max_occluders} "
        f"distractor={args.aug_distractor_prob:.2f} max_dis={args.aug_max_distractors}"
    )
    print(f"[ARGS] val_px_each_epoch={args.val_px_each_epoch}")
    print(
        f"[ARGS] angular_z={args.enable_angular_z} weight={args.angular_weight:.3f} "
        f"beta={args.angular_huber_beta:.4f} field={args.angular_field}"
    )
    print(f"[OUT ] {args.output_dir}")


def print_progress_header(compute_val_px: bool, enable_angular_z: bool) -> None:
    header = (
        f"\n{'Epoch':>9}{'GPU_mem':>10}{'lr':>12}{'tr_bce':>12}{'tr_dice':>12}"
        f"{'val_bce':>12}{'val_dice':>12}"
    )
    if enable_angular_z:
        header += f"{'tr_ang':>12}{'val_ang':>12}{'val_a_mae':>12}"
    if compute_val_px:
        header += f"{'val_px':>12}{'best_px':>12}"
    header += f"{'time':>10}"
    print(header)


def format_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    return max((float(group.get("lr", 0.0)) for group in optimizer.param_groups), default=0.0)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: LineMaskLoss,
    device: torch.device,
    train: bool,
    epoch: int,
    total_epochs: int,
    num_points: int,
    sample_threshold: float,
    log_interval: int,
    compute_pixel_error: bool,
    enable_angular_z: bool,
    angular_weight: float,
    angular_huber_beta: float,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.train(mode=train)
    total_samples = 0
    total_loss = 0.0
    total_bce = 0.0
    total_dice = 0.0
    total_pixel_error = 0.0
    total_angular_loss = 0.0
    total_angular_abs = 0.0
    total_angular_sq = 0.0
    total_angular_samples = 0
    positive_samples = 0
    total_batches = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    mode = "train" if train else "val"
    print(f"[{mode.upper():5}] epoch {epoch + 1:03d}/{total_epochs:03d} batches={total_batches}", flush=True)
    for batch_idx, (images, masks, points, point_masks, proc_sizes, angular_targets, angular_masks, metas) in enumerate(loader):
        if batch_idx >= total_batches:
            break

        images = images.to(device)
        masks = masks.to(device)
        points = points.to(device)
        point_masks = point_masks.to(device)
        proc_sizes = proc_sizes.to(device)
        angular_targets = angular_targets.to(device)
        angular_masks = angular_masks.to(device)
        positive_samples += sum(1 for meta in metas if meta["has_target"])

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            outputs = model(images)
            angular_pred = None
            if isinstance(outputs, (tuple, list)):
                logits = outputs[0]
                if len(outputs) > 1:
                    angular_pred = outputs[1].reshape(-1)
            else:
                logits = outputs
            target_masks = F.interpolate(masks, size=tuple(logits.shape[-2:]), mode="nearest")
            line_loss, loss_items = criterion(logits, target_masks)
            angular_loss = logits.new_zeros(())
            angular_sample_count = 0
            angular_abs_sum = 0.0
            angular_sq_sum = 0.0
            if enable_angular_z and angular_pred is not None:
                valid = angular_masks > 0.5
                angular_sample_count = int(valid.sum().item())
                if angular_sample_count > 0:
                    pred_valid = angular_pred[valid]
                    target_valid = angular_targets[valid]
                    angular_loss = F.smooth_l1_loss(pred_valid, target_valid, beta=angular_huber_beta)
                    delta = pred_valid - target_valid
                    angular_abs_sum = float(delta.abs().sum().item())
                    angular_sq_sum = float((delta * delta).sum().item())
            loss = line_loss + angular_weight * angular_loss
            if train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size
        total_loss += float(loss.item()) * batch_size
        total_bce += float(loss_items["loss_bce"].item()) * batch_size
        total_dice += float(loss_items["loss_dice"].item()) * batch_size
        if enable_angular_z and angular_sample_count > 0:
            total_angular_loss += float(angular_loss.item()) * angular_sample_count
            total_angular_abs += angular_abs_sum
            total_angular_sq += angular_sq_sum
            total_angular_samples += angular_sample_count
        if not train and compute_pixel_error:
            total_pixel_error += compute_avg_l2_pixel_error(
                logits, points, point_masks, proc_sizes, num_points=num_points, threshold=sample_threshold
            ) * batch_size
        if log_interval > 0 and ((batch_idx + 1) % log_interval == 0 or batch_idx + 1 == total_batches):
            avg_bce = total_bce / max(1, total_samples)
            avg_dice = total_dice / max(1, total_samples)
            image_size = images.shape[-1]
            log_message = (
                f"[{mode.upper():5}] "
                f"epoch {epoch + 1:03d}/{total_epochs:03d} "
                f"batch {batch_idx + 1:03d}/{total_batches:03d} "
                f"gpu={format_gpu_memory(device)} "
                f"bce={avg_bce:.4f} "
                f"dice={avg_dice:.4f} "
                f"inst={batch_size} "
                f"imgsz={image_size}"
            )
            if enable_angular_z and total_angular_samples > 0:
                avg_ang = total_angular_loss / max(1, total_angular_samples)
                avg_ang_mae = total_angular_abs / max(1, total_angular_samples)
                log_message += f" ang={avg_ang:.4f} ang_mae={avg_ang_mae:.4f}"
            if not train and compute_pixel_error:
                avg_px = total_pixel_error / max(1, total_samples)
                log_message += f" px={avg_px:.2f}"
            print(log_message, flush=True)
    angular_loss_mean = total_angular_loss / total_angular_samples if total_angular_samples > 0 else float("nan")
    angular_mae = total_angular_abs / total_angular_samples if total_angular_samples > 0 else float("nan")
    angular_rmse = math.sqrt(total_angular_sq / total_angular_samples) if total_angular_samples > 0 else float("nan")
    return {
        "loss": total_loss / max(1, total_samples),
        "bce_loss": total_bce / max(1, total_samples),
        "dice_loss": total_dice / max(1, total_samples),
        "pixel_error": total_pixel_error / max(1, total_samples) if compute_pixel_error else float("nan"),
        "angular_loss": angular_loss_mean,
        "angular_mae": angular_mae,
        "angular_rmse": angular_rmse,
        "angular_samples": total_angular_samples,
        "samples": total_samples,
        "positive_samples": positive_samples,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

    train_dataset, val_dataset, split_summary = build_datasets(args)
    config = {
        "task": "seqline_x5",
        "data_config": str(args.data_config) if args.data_config else None,
        "images_dir": str(args.images_dir),
        "labels_dir": str(args.labels_dir),
        "frames_csv": str(args.frames_csv) if args.frames_csv else None,
        "control_csv": str(args.control_csv) if args.control_csv else None,
        "yolo_weights": str(args.yolo_weights),
        "output_dir": str(args.output_dir),
        "num_points": args.num_points,
        "hidden_dim": args.hidden_dim,
        "mask_line_width": args.mask_line_width,
        "mask_point_radius": args.mask_point_radius,
        "sample_threshold": args.sample_threshold,
        "val_px_each_epoch": args.val_px_each_epoch,
        "use_bottom_crop": args.use_bottom_crop,
        "bottom_crop_ratio": args.bottom_crop_ratio,
        "aug_photometric_prob": args.aug_photometric_prob,
        "aug_blur_prob": args.aug_blur_prob,
        "aug_shadow_prob": args.aug_shadow_prob,
        "aug_occluder_prob": args.aug_occluder_prob,
        "aug_max_occluders": args.aug_max_occluders,
        "aug_distractor_prob": args.aug_distractor_prob,
        "aug_max_distractors": args.aug_max_distractors,
        "enable_angular_z": args.enable_angular_z,
        "angular_field": args.angular_field,
        "angular_weight": args.angular_weight,
        "angular_huber_beta": args.angular_huber_beta,
        "angular_head_dim": args.angular_head_dim,
    }
    save_json(args.output_dir / "config.json", config)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn_line
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn_line
    )

    model_cfg = ROOT / "ultralytics" / "cfg" / "models" / "v10" / "yolov10n-seqline-x5.yaml"
    line_model = SeqLineModel(
        cfg=str(model_cfg),
        ch=3,
        nc=1,
        hidden_dim=args.hidden_dim,
        verbose=False,
    )
    model: nn.Module = (
        SeqLineAngularWrapper(line_model=line_model, angular_head_dim=args.angular_head_dim)
        if args.enable_angular_z
        else line_model
    )
    model = model.to(device)

    criterion = LineMaskLoss(
        pos_weight=args.pos_weight,
        lambda_bce=args.lambda_bce,
        lambda_dice=args.lambda_dice,
    ).to(device)
    if args.enable_angular_z:
        backbone = model.line_model.model[:-1]
        line_head = model.line_model.model[-1]
        optimizer = torch.optim.Adam(
            [
                {"params": backbone.parameters(), "lr": args.lr * 0.1},
                {"params": line_head.parameters(), "lr": args.lr},
                {"params": model.angular_head.parameters(), "lr": args.lr},
            ]
        )
    else:
        head = model.model[-1]
        optimizer = torch.optim.Adam(
            [
                {"params": model.model[:-1].parameters(), "lr": args.lr * 0.1},
                {"params": head.parameters(), "lr": args.lr},
            ]
        )
    save_json(args.output_dir / "split_summary.json", split_summary)
    print_run_summary(args, split_summary, device)

    history: List[Dict] = []
    best_val_loss = float("inf")
    best_val_px = float("inf")
    best_path = args.output_dir / "best.pt"
    best_px_path = args.output_dir / "best_px.pt"
    last_path = args.output_dir / "last.pt"
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        checkpoint_enable_angular = bool(
            checkpoint.get("enable_angular_z", checkpoint.get("config", {}).get("enable_angular_z", False))
        )
        if checkpoint_enable_angular != args.enable_angular_z:
            raise RuntimeError(
                "Checkpoint/task mismatch: "
                f"checkpoint enable_angular_z={checkpoint_enable_angular}, args enable_angular_z={args.enable_angular_z}."
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint.get("history", []))
        start_epoch = int(checkpoint.get("epoch", len(history)))
        best_val_loss = min((float(item["val"]["loss"]) for item in history if "val" in item), default=float("inf"))
        best_val_px_values = [
            float(item["val"]["pixel_error"])
            for item in history
            if "val" in item and math.isfinite(float(item["val"].get("pixel_error", float("nan"))))
        ]
        best_val_px = min(best_val_px_values, default=float("inf"))
        print(f"[RESUME] loaded {args.resume}")
        print(f"[RESUME] continuing from epoch {start_epoch + 1}/{args.epochs}")
    else:
        pretrained_model, _ = attempt_load_one_weight(str(args.yolo_weights))
        if args.enable_angular_z:
            model.line_model.load(pretrained_model)
        else:
            model.load(pretrained_model)

    if start_epoch >= args.epochs:
        print(f"[DONE] checkpoint already reached epoch {start_epoch}; set --epochs greater than {start_epoch} to continue.")
        return

    print_progress_header(args.val_px_each_epoch, args.enable_angular_z)
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=True,
            epoch=epoch,
            total_epochs=args.epochs,
            num_points=args.num_points,
            sample_threshold=args.sample_threshold,
            log_interval=args.log_interval,
            compute_pixel_error=False,
            enable_angular_z=args.enable_angular_z,
            angular_weight=args.angular_weight,
            angular_huber_beta=args.angular_huber_beta,
            max_batches=args.max_train_batches,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=False,
            epoch=epoch,
            total_epochs=args.epochs,
            num_points=args.num_points,
            sample_threshold=args.sample_threshold,
            log_interval=args.log_interval,
            compute_pixel_error=args.val_px_each_epoch,
            enable_angular_z=args.enable_angular_z,
            angular_weight=args.angular_weight,
            angular_huber_beta=args.angular_huber_beta,
            max_batches=args.max_val_batches,
        )

        epoch_record = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}
        history.append(epoch_record)
        save_json(args.output_dir / "history.json", {"epochs": history, "split_summary": split_summary})

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "best_val_px": best_val_px,
            "num_points": args.num_points,
            "hidden_dim": args.hidden_dim,
            "mask_line_width": args.mask_line_width,
            "mask_point_radius": args.mask_point_radius,
            "sample_threshold": args.sample_threshold,
            "use_bottom_crop": args.use_bottom_crop,
            "bottom_crop_ratio": args.bottom_crop_ratio,
            "aug_photometric_prob": args.aug_photometric_prob,
            "aug_blur_prob": args.aug_blur_prob,
            "aug_shadow_prob": args.aug_shadow_prob,
            "aug_occluder_prob": args.aug_occluder_prob,
            "aug_max_occluders": args.aug_max_occluders,
            "aug_distractor_prob": args.aug_distractor_prob,
            "aug_max_distractors": args.aug_max_distractors,
            "enable_angular_z": args.enable_angular_z,
            "angular_field": args.angular_field,
            "angular_weight": args.angular_weight,
            "angular_huber_beta": args.angular_huber_beta,
            "angular_head_dim": args.angular_head_dim,
            "yolo_weights": str(args.yolo_weights),
            "history": history,
            "config": config,
        }
        torch.save(checkpoint, last_path)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(checkpoint, best_path)
        if args.val_px_each_epoch and val_metrics["pixel_error"] < best_val_px:
            best_val_px = val_metrics["pixel_error"]
            torch.save(checkpoint, best_px_path)

        summary = (
            f"{epoch + 1:>4}/{args.epochs:<4}"
            f"{format_gpu_memory(device):>10}"
            f"{get_current_lr(optimizer):>12.6g}"
            f"{train_metrics['bce_loss']:>12.4f}"
            f"{train_metrics['dice_loss']:>12.4f}"
            f"{val_metrics['bce_loss']:>12.4f}"
            f"{val_metrics['dice_loss']:>12.4f}"
        )
        if args.enable_angular_z:
            summary += (
                f"{train_metrics['angular_loss']:>12.4f}"
                f"{val_metrics['angular_loss']:>12.4f}"
                f"{val_metrics['angular_mae']:>12.4f}"
            )
        if args.val_px_each_epoch:
            summary += f"{val_metrics['pixel_error']:>12.3f}{best_val_px:>12.3f}"
        summary += f"{format_duration(time.time() - epoch_start):>10}"
        print(
            summary,
            flush=True,
        )

    final_eval = None
    if not args.val_px_each_epoch and best_path.exists():
        print("[FINAL] computing val_px on best.pt", flush=True)
        best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
        final_eval = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=False,
            epoch=args.epochs - 1,
            total_epochs=args.epochs,
            num_points=args.num_points,
            sample_threshold=args.sample_threshold,
            log_interval=args.log_interval,
            compute_pixel_error=True,
            enable_angular_z=args.enable_angular_z,
            angular_weight=args.angular_weight,
            angular_huber_beta=args.angular_huber_beta,
            max_batches=args.max_val_batches,
        )
        best_val_px = final_eval["pixel_error"]
        best_checkpoint["best_val_px"] = best_val_px
        best_checkpoint["final_eval"] = final_eval
        torch.save(best_checkpoint, best_path)
        torch.save(best_checkpoint, best_px_path)

        history_payload = {"epochs": history, "split_summary": split_summary, "final_eval": final_eval}
        save_json(args.output_dir / "history.json", history_payload)
        print(f"[FINAL] best.pt val_px={best_val_px:.3f}", flush=True)

    print(f"[DONE] best checkpoint: {best_path}")
    if args.val_px_each_epoch or final_eval is not None:
        print(f"[DONE] best_px checkpoint: {best_px_path}")
    print(f"[DONE] last checkpoint: {last_path}")


if __name__ == "__main__":
    main()
