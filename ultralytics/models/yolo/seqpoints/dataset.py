# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ultralytics.utils import YAML


def make_divisible(value: int, divisor: int = 32) -> int:
    return int(np.ceil(value / divisor) * divisor)


def load_seqpoints_data(data) -> Dict:
    """Load a seqpoints data config from a dict, JSON, or YAML file."""
    if isinstance(data, dict):
        cfg = data
        base = Path(".")
    else:
        data_path = Path(str(data))
        base = data_path.parent
        if data_path.suffix.lower() == ".json":
            with data_path.open("r", encoding="utf-8") as file:
                cfg = json.load(file)
        else:
            cfg = YAML.load(data_path)

    def resolve_split(split_name: str) -> Dict:
        split = cfg.get(split_name)
        if isinstance(split, str):
            split = {"images": split, "labels": cfg.get(f"{split_name}_labels", "")}
        if not isinstance(split, dict):
            raise KeyError(f"`{split_name}` must be a dict with `images` and `labels` for seqpoints data.")
        images = Path(split["images"])
        labels = Path(split["labels"])
        if not images.is_absolute():
            images = base / images
        if not labels.is_absolute():
            labels = base / labels
        return {"images": images, "labels": labels}

    names = cfg.get("names", {0: "seqpoints"})
    if isinstance(names, list):
        names = dict(enumerate(names))
    num_points = int(cfg.get("num_points", cfg.get("seq_shape", [8, 2])[0]))
    return {
        "train": resolve_split("train"),
        "val": resolve_split("val"),
        "nc": int(cfg.get("nc", 1)),
        "names": names,
        "channels": int(cfg.get("channels", 3)),
        "num_points": num_points,
        "seq_shape": [num_points, 2],
        "hidden_dim": int(cfg.get("hidden_dim", 256)),
    }


class SequencePointDataset(Dataset):
    """JSON-label dataset for one ordered point sequence per image."""

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        target_size: Tuple[int, int],
        num_points: int,
        augment: bool = True,
    ) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.num_points = num_points
        self.augment = augment
        self.train_size = (make_divisible(target_size[0]), make_divisible(target_size[1]))
        self.items = self._build_items()
        if not self.items:
            raise RuntimeError(f"No usable seqpoints samples found in {labels_dir}")

    def _resolve_image_path(self, payload: Dict, label_path: Path) -> Optional[Path]:
        candidates: List[Path] = []
        image_name = payload.get("image_name")
        image_path = payload.get("image_path")
        if image_name:
            candidates.append(self.images_dir / image_name)
        if image_path:
            raw_path = Path(image_path)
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

    def _pad_points(self, points: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        padded_points = np.zeros((self.num_points, 2), dtype=np.float32)
        padded_mask = np.zeros((self.num_points,), dtype=np.float32)
        count = min(len(points), self.num_points)
        if count > 0:
            padded_points[:count] = points[:count]
            padded_mask[:count] = valid_mask[:count]
        return padded_points, padded_mask

    def _extract_points(self, payload: Dict) -> Tuple[np.ndarray, np.ndarray]:
        if "points_img_padded" in payload:
            points = np.asarray(payload.get("points_img_padded", []), dtype=np.float32)
            valid_mask = np.asarray(payload.get("valid_mask", []), dtype=np.float32)
            if valid_mask.size == 0 and points.size > 0:
                valid_mask = np.ones((len(points),), dtype=np.float32)
            return self._pad_points(points, valid_mask)

        for key in ("curve_points", "points_img", "sample_points"):
            points = payload.get(key, [])
            if points:
                point_array = np.asarray(points, dtype=np.float32)
                valid_mask = np.ones((len(point_array),), dtype=np.float32)
                return self._pad_points(point_array, valid_mask)

        return self._pad_points(np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32))

    def _build_items(self) -> List[Dict]:
        items: List[Dict] = []
        for label_path in sorted(self.labels_dir.glob("*.json"), key=lambda path: path.name):
            with label_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            image_path = self._resolve_image_path(payload, label_path)
            if image_path is None:
                continue
            points, valid_mask = self._extract_points(payload)
            items.append(
                {
                    "image_path": image_path,
                    "image_name": payload.get("image_name", image_path.name),
                    "label_path": label_path,
                    "points": points,
                    "valid_mask": valid_mask,
                }
            )
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict:
        item = self.items[index]
        image = Image.open(item["image_path"]).convert("RGB")
        orig_w, orig_h = image.size
        image = image.resize(self.train_size, Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

        points = item["points"].copy()
        valid_mask = item["valid_mask"].copy()
        valid = valid_mask > 0
        if np.any(valid):
            points[valid, 0] /= float(orig_w)
            points[valid, 1] /= float(orig_h)
        if self.augment and random.random() < 0.5:
            image_tensor = torch.flip(image_tensor, dims=[2])
            points[valid, 0] = 1.0 - points[valid, 0]

        return {
            "img": image_tensor,
            "points": torch.from_numpy(np.clip(points, 0.0, 1.0)),
            "valid_mask": torch.from_numpy(valid_mask.astype(np.float32)),
            "orig_size": torch.tensor([float(orig_w), float(orig_h)], dtype=torch.float32),
            "im_file": str(item["image_path"]),
        }


def seqpoints_collate_fn(batch: List[Dict]) -> Dict:
    return {
        "img": torch.stack([sample["img"] for sample in batch]),
        "points": torch.stack([sample["points"] for sample in batch]),
        "valid_mask": torch.stack([sample["valid_mask"] for sample in batch]),
        "orig_size": torch.stack([sample["orig_size"] for sample in batch]),
        "im_file": [sample["im_file"] for sample in batch],
    }


def compute_avg_l2_pixel_error(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, orig_size: torch.Tensor) -> torch.Tensor:
    pred_px = pred.clone()
    target_px = target.clone()
    pred_px[:, :, 0] *= orig_size[:, 0].unsqueeze(1)
    pred_px[:, :, 1] *= orig_size[:, 1].unsqueeze(1)
    target_px[:, :, 0] *= orig_size[:, 0].unsqueeze(1)
    target_px[:, :, 1] *= orig_size[:, 1].unsqueeze(1)
    dist = torch.sqrt(torch.sum((pred_px - target_px) ** 2, dim=-1)) * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return dist.sum() / denom
