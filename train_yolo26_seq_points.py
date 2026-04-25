import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO-backed sequence-point regressor on ordered point labels."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_1\train_yolo26\dataset_merged\frames"),
        help="Directory containing training images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_1\train_yolo26\dataset_merged\labels"),
        help="Directory containing JSON labels.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=Path(r"D:\dachuang\test_1\train_yolo26\yolo26n.pt"),
        help="Ultralytics YOLO checkpoint used as backbone initializer.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolo26_seq_points"),
        help="Directory for checkpoints and logs.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base learning rate.")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", type=str, default="cuda", help="Training device, e.g. cuda or cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio.")
    parser.add_argument(
        "--split",
        choices=["chronological", "random"],
        default="chronological",
        help="Split policy.",
    )
    parser.add_argument("--target-width", type=int, default=1920, help="Resized training width.")
    parser.add_argument("--target-height", type=int, default=1080, help="Resized training height.")
    parser.add_argument("--num-points", type=int, default=8, help="Sequence length.")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Decoder hidden size.")
    parser.add_argument(
        "--point-weights",
        type=float,
        nargs="*",
        default=[1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.8, 2.0],
        help="Per-point loss weights. Will be clipped or padded to num-points.",
    )
    parser.add_argument("--lambda-coord", type=float, default=1.0, help="Coordinate loss weight.")
    parser.add_argument("--lambda-diff", type=float, default=0.5, help="First-order smoothness loss weight.")
    parser.add_argument("--lambda-curv", type=float, default=0.2, help="Second-order smoothness loss weight.")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="For smoke tests only. 0 means use the full train loader.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="For smoke tests only. 0 means use the full val loader.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def make_divisible(value: int, divisor: int = 32) -> int:
    return int(np.ceil(value / divisor) * divisor)


def normalize_point_weights(weights: Sequence[float], num_points: int) -> List[float]:
    values = list(weights)
    if not values:
        values = [1.0] * num_points
    if len(values) >= num_points:
        return [float(item) for item in values[:num_points]]
    return [float(item) for item in (values + [values[-1]] * (num_points - len(values)))]


class SequencePointDataset(Dataset):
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
        self.train_size = (
            make_divisible(target_size[0]),
            make_divisible(target_size[1]),
        )
        self.items = self._build_items()
        if not self.items:
            raise RuntimeError(f"No usable samples found in {labels_dir}")

    def _resolve_image_path(self, payload: Dict, label_path: Path) -> Path | None:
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
                    "has_target": bool(valid_mask.sum() > 0),
                }
            )
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        image = Image.open(item["image_path"]).convert("RGB")
        orig_w, orig_h = image.size
        image = image.resize(self.train_size, Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

        points = item["points"].copy()
        valid_mask = item["valid_mask"].copy()
        if orig_w <= 0 or orig_h <= 0:
            raise RuntimeError(f"Invalid image size: {item['image_path']}")

        valid = valid_mask > 0
        if np.any(valid):
            points[valid, 0] /= float(orig_w)
            points[valid, 1] /= float(orig_h)

        if self.augment and random.random() < 0.5:
            image_tensor = torch.flip(image_tensor, dims=[2])
            points[valid, 0] = 1.0 - points[valid, 0]

        points = np.clip(points, 0.0, 1.0)
        orig_size = torch.tensor([float(orig_w), float(orig_h)], dtype=torch.float32)
        meta = {
            "image_name": item["image_name"],
            "label_path": str(item["label_path"]),
            "has_target": item["has_target"],
        }
        return (
            image_tensor,
            torch.from_numpy(points),
            torch.from_numpy(valid_mask.astype(np.float32)),
            orig_size,
            meta,
        )


def split_indices(dataset: SequencePointDataset, val_ratio: float, split_mode: str, seed: int) -> Tuple[List[int], List[int]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("--val-ratio must be in range (0, 1)")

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
        train_part = ordered[:-val_count]
        val_part = ordered[-val_count:]
        return train_part, val_part

    pos_train, pos_val = split_bucket(positives, seed)
    neg_train, neg_val = split_bucket(negatives, seed + 1)
    train_indices = sorted(pos_train + neg_train)
    val_indices = sorted(pos_val + neg_val)
    if not train_indices or not val_indices:
        raise RuntimeError("Split failed to produce both train and val subsets.")
    return train_indices, val_indices


def collate_fn(batch):
    images, points, masks, orig_sizes, metas = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(points),
        torch.stack(masks),
        torch.stack(orig_sizes),
        list(metas),
    )


class YOLOSequencePointModel(nn.Module):
    def __init__(self, yolo_model, num_points: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_points = num_points
        self.hidden_dim = hidden_dim
        self.backbone_feature = None
        self.yolo_backbone = yolo_model.model
        self.feature_proj = nn.Sequential(
            nn.LazyConv2d(hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.spatial_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.point_embed = nn.Parameter(torch.randn(num_points, hidden_dim))
        self.decoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.point_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 2),
        )

        def hook(_module, _inputs, outputs):
            self.backbone_feature = outputs

        self.yolo_backbone.model[-2].register_forward_hook(hook)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.backbone_feature = None
        _ = self.yolo_backbone(x)
        if self.backbone_feature is None:
            raise RuntimeError("Backbone hook did not capture features.")

        features = self.feature_proj(self.backbone_feature)
        batch_size = features.shape[0]
        tokens = features.flatten(2).permute(0, 2, 1)
        attn_tokens, _ = self.spatial_attn(tokens, tokens, tokens)
        tokens = tokens + attn_tokens
        context = self.context_proj(tokens.mean(dim=1))
        point_tokens = context.unsqueeze(1).expand(batch_size, self.num_points, self.hidden_dim)
        point_tokens = point_tokens + self.point_embed.unsqueeze(0)
        seq_features, _ = self.decoder(point_tokens)
        return torch.sigmoid(self.point_head(seq_features))


def smooth_l1_elementwise(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target)
    return torch.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)


def masked_mean_loss(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded_mask = mask.unsqueeze(-1)
    loss = loss * expanded_mask
    denom = torch.clamp(expanded_mask.sum() * loss.shape[-1], min=1.0)
    return loss.sum() / denom


class SequencePointLoss(nn.Module):
    def __init__(
        self,
        num_points: int,
        lambda_coord: float,
        lambda_diff: float,
        lambda_curv: float,
        point_weights: Sequence[float],
    ) -> None:
        super().__init__()
        self.num_points = num_points
        self.lambda_coord = lambda_coord
        self.lambda_diff = lambda_diff
        self.lambda_curv = lambda_curv
        self.register_buffer(
            "point_weights",
            torch.tensor(point_weights, dtype=torch.float32).view(1, num_points, 1),
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        coord_loss_raw = smooth_l1_elementwise(pred, target) * self.point_weights
        coord_loss = masked_mean_loss(coord_loss_raw, mask)

        if self.num_points > 1:
            pred_diff = pred[:, 1:, :] - pred[:, :-1, :]
            target_diff = target[:, 1:, :] - target[:, :-1, :]
            diff_mask = mask[:, 1:] * mask[:, :-1]
            diff_loss = masked_mean_loss(smooth_l1_elementwise(pred_diff, target_diff), diff_mask)
        else:
            diff_loss = torch.zeros((), device=pred.device)

        if self.num_points > 2:
            pred_curv = pred[:, 2:, :] - 2 * pred[:, 1:-1, :] + pred[:, :-2, :]
            target_curv = target[:, 2:, :] - 2 * target[:, 1:-1, :] + target[:, :-2, :]
            curv_mask = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
            curv_loss = masked_mean_loss(smooth_l1_elementwise(pred_curv, target_curv), curv_mask)
        else:
            curv_loss = torch.zeros((), device=pred.device)

        total_loss = (
            self.lambda_coord * coord_loss
            + self.lambda_diff * diff_loss
            + self.lambda_curv * curv_loss
        )
        metrics = {
            "loss_total": total_loss.detach(),
            "loss_coord": coord_loss.detach(),
            "loss_diff": diff_loss.detach(),
            "loss_curv": curv_loss.detach(),
        }
        return total_loss, metrics


def compute_avg_l2_pixel_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    orig_size: torch.Tensor,
) -> float:
    pred_px = pred.clone()
    target_px = target.clone()
    pred_px[:, :, 0] *= orig_size[:, 0].unsqueeze(1)
    pred_px[:, :, 1] *= orig_size[:, 1].unsqueeze(1)
    target_px[:, :, 0] *= orig_size[:, 0].unsqueeze(1)
    target_px[:, :, 1] *= orig_size[:, 1].unsqueeze(1)
    dist = torch.sqrt(torch.sum((pred_px - target_px) ** 2, dim=-1)) * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return float((dist.sum() / denom).item())


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SequencePointLoss,
    device: torch.device,
    train: bool,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.train(mode=train)
    total_samples = 0
    total_loss = 0.0
    total_coord = 0.0
    total_diff = 0.0
    total_curv = 0.0
    total_pixel_error = 0.0
    positive_samples = 0

    for batch_idx, (images, points, masks, orig_sizes, metas) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        images = images.to(device)
        points = points.to(device)
        masks = masks.to(device)
        orig_sizes = orig_sizes.to(device)
        positive_samples += sum(1 for meta in metas if meta["has_target"])

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            preds = model(images)
            loss, loss_items = criterion(preds, points, masks)
            if train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size
        total_loss += float(loss_items["loss_total"].item()) * batch_size
        total_coord += float(loss_items["loss_coord"].item()) * batch_size
        total_diff += float(loss_items["loss_diff"].item()) * batch_size
        total_curv += float(loss_items["loss_curv"].item()) * batch_size
        total_pixel_error += compute_avg_l2_pixel_error(preds.detach(), points, masks, orig_sizes) * batch_size

    return {
        "loss": total_loss / max(1, total_samples),
        "coord_loss": total_coord / max(1, total_samples),
        "diff_loss": total_diff / max(1, total_samples),
        "curv_loss": total_curv / max(1, total_samples),
        "pixel_error": total_pixel_error / max(1, total_samples),
        "samples": total_samples,
        "positive_samples": positive_samples,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(__file__).resolve().parent / ".ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required in the selected environment.") from exc

    point_weights = normalize_point_weights(args.point_weights, args.num_points)
    config = {
        "images_dir": str(args.images_dir),
        "labels_dir": str(args.labels_dir),
        "yolo_weights": str(args.yolo_weights),
        "output_dir": str(args.output_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_workers": args.num_workers,
        "device": str(device),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "split": args.split,
        "target_width": args.target_width,
        "target_height": args.target_height,
        "num_points": args.num_points,
        "hidden_dim": args.hidden_dim,
        "point_weights": point_weights,
        "lambda_coord": args.lambda_coord,
        "lambda_diff": args.lambda_diff,
        "lambda_curv": args.lambda_curv,
    }
    save_json(args.output_dir / "config.json", config)

    dataset = SequencePointDataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        target_size=(args.target_width, args.target_height),
        num_points=args.num_points,
        augment=True,
    )
    train_indices, val_indices = split_indices(dataset, args.val_ratio, args.split, args.seed)
    train_dataset = Subset(dataset, train_indices)
    val_source = SequencePointDataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        target_size=(args.target_width, args.target_height),
        num_points=args.num_points,
        augment=False,
    )
    val_dataset = Subset(val_source, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    yolo_model = YOLO(str(args.yolo_weights))
    model = YOLOSequencePointModel(
        yolo_model=yolo_model,
        num_points=args.num_points,
        hidden_dim=args.hidden_dim,
    ).to(device)

    with torch.no_grad():
        dummy = torch.zeros(1, 3, dataset.train_size[1], dataset.train_size[0], device=device)
        _ = model(dummy)

    criterion = SequencePointLoss(
        num_points=args.num_points,
        lambda_coord=args.lambda_coord,
        lambda_diff=args.lambda_diff,
        lambda_curv=args.lambda_curv,
        point_weights=point_weights,
    )
    optimizer = torch.optim.Adam(
        [
            {"params": model.yolo_backbone.parameters(), "lr": args.lr * 0.1},
            {"params": model.feature_proj.parameters(), "lr": args.lr},
            {"params": model.spatial_attn.parameters(), "lr": args.lr},
            {"params": model.context_proj.parameters(), "lr": args.lr},
            {"params": [model.point_embed], "lr": args.lr},
            {"params": model.decoder.parameters(), "lr": args.lr},
            {"params": model.point_head.parameters(), "lr": args.lr},
        ]
    )

    split_summary = {
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "train_positive": sum(1 for idx in train_indices if dataset.items[idx]["has_target"]),
        "train_negative": sum(1 for idx in train_indices if not dataset.items[idx]["has_target"]),
        "val_positive": sum(1 for idx in val_indices if dataset.items[idx]["has_target"]),
        "val_negative": sum(1 for idx in val_indices if not dataset.items[idx]["has_target"]),
        "train_size": list(dataset.train_size),
    }
    save_json(args.output_dir / "split_summary.json", split_summary)

    history: List[Dict] = []
    best_val_loss = float("inf")
    best_path = args.output_dir / "best.pt"
    last_path = args.output_dir / "last.pt"

    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=True,
            max_batches=args.max_train_batches,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=False,
            max_batches=args.max_val_batches,
        )

        epoch_record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_record)
        save_json(args.output_dir / "history.json", {"epochs": history, "split_summary": split_summary})

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_size": dataset.train_size,
            "num_points": args.num_points,
            "hidden_dim": args.hidden_dim,
            "yolo_weights": str(args.yolo_weights),
            "history": history,
            "config": config,
        }
        torch.save(checkpoint, last_path)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(checkpoint, best_path)

        print(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_px={val_metrics['pixel_error']:.2f} "
            f"train_pos={train_metrics['positive_samples']} "
            f"val_pos={val_metrics['positive_samples']}"
        )

    print(f"[DONE] best checkpoint: {best_path}")
    print(f"[DONE] last checkpoint: {last_path}")


if __name__ == "__main__":
    main()
