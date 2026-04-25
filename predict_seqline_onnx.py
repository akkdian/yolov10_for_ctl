import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, UnidentifiedImageError

from seqline_postprocess import PostprocessConfig, extract_seqline_from_prob_map, sigmoid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run seqline ONNX inference and recover ordered points on CPU.")
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_line_x5\best.onnx"),
        help="ONNX model path.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\e2e_20260418_171556\images"),
        help="Directory containing images.",
    )
    parser.add_argument(
        "--frames-csv",
        type=Path,
        default=Path(r"D:\dachuang\test_8\e2e_20260418_171556\frames.csv"),
        help="Optional frames.csv for metadata merge.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\e2e_20260418_171556\seqline_onnx_results"),
        help="Output directory.",
    )
    parser.add_argument("--height", type=int, default=1088)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--num-points", type=int, default=15)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--min-confidence", type=float, default=0.50, help="Reject low-confidence path predictions.")
    parser.add_argument("--min-component-mean", type=float, default=0.36)
    parser.add_argument("--min-component-peak", type=float, default=0.50)
    parser.add_argument("--min-skeleton-points", type=int, default=10)
    parser.add_argument("--min-vertical-span-ratio", type=float, default=0.10)
    parser.add_argument("--min-bottom-y-ratio", type=float, default=0.55)
    parser.add_argument("--use-bottom-crop", action="store_true", help="Use the same bottom crop preprocessing as training.")
    parser.add_argument("--bottom-crop-ratio", type=float, default=0.45, help="Top crop ratio when --use-bottom-crop is enabled.")
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--save-mask", action="store_true")
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def get_session(onnx_path: Path, provider: str) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    providers = [item for item in providers if item in available]
    return ort.InferenceSession(str(onnx_path), providers=providers)


def preprocess(
    image_path: Path,
    width: int,
    height: int,
    use_bottom_crop: bool,
    bottom_crop_ratio: float,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    orig_size = image.size
    crop_y = 0
    crop_h = orig_size[1]
    if use_bottom_crop:
        crop_y = int(round(orig_size[1] * bottom_crop_ratio))
        crop_y = max(0, min(crop_y, orig_size[1] - 1))
        crop_h = orig_size[1] - crop_y
        image = image.crop((0, crop_y, orig_size[0], orig_size[1]))
    image = image.resize((width, height), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))[None, ...]
    return array, orig_size, (crop_y, crop_h)


def load_frames_csv(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8", errors="ignore")
    text = text.replace("\x00", "")
    reader = csv.DictReader(text.splitlines())
    return {row["image_file"]: row for row in reader if row.get("image_file")}


def draw_points(image_path: Path, points: List[Tuple[float, float]], save_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = 7
    if len(points) >= 2:
        draw.line(points, fill=(0, 255, 0), width=4)
    for index, (x, y) in enumerate(points):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(255, 64, 64), width=3)
        draw.text((x + 10, y - 18), str(index + 1), fill=(255, 255, 0))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path, quality=92)


def save_mask(prob_map: np.ndarray, save_path: Path) -> None:
    array = np.clip(prob_map * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(array, mode="L").save(save_path)


def main() -> None:
    args = parse_args()
    session = get_session(args.onnx, args.provider)
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]
    angular_output_name = output_names[1] if len(output_names) > 1 else None

    image_paths = sorted([path for path in args.image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}], key=lambda p: p.name)
    if not image_paths:
        raise RuntimeError(f"No images found in {args.image_dir}")
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_frames_csv(args.frames_csv)

    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    json_dir = args.output_dir / "json"
    vis_dir = args.output_dir / "visualizations"
    mask_dir = args.output_dir / "masks"
    json_dir.mkdir(parents=True, exist_ok=True)
    if args.save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)
    post_cfg = PostprocessConfig(
        threshold=args.threshold,
        num_points=args.num_points,
        min_path_confidence=args.min_confidence,
        min_component_mean=args.min_component_mean,
        min_component_peak=args.min_component_peak,
        min_skeleton_points=args.min_skeleton_points,
        min_vertical_span_ratio=args.min_vertical_span_ratio,
        min_bottom_y_ratio=args.min_bottom_y_ratio,
    )

    for index, image_path in enumerate(image_paths, start=1):
        try:
            input_tensor, (orig_w, orig_h), (crop_y, crop_h) = preprocess(
                image_path,
                args.width,
                args.height,
                args.use_bottom_crop,
                args.bottom_crop_ratio,
            )
        except (UnidentifiedImageError, OSError) as exc:
            skipped.append({"image_name": image_path.name, "reason": str(exc)})
            print(f"[WARN] skipped unreadable image: {image_path.name}")
            continue

        raw_outputs = session.run(output_names, {input_name: input_tensor})
        logits = raw_outputs[0][0, 0]
        pred_angular_z = (
            float(np.asarray(raw_outputs[1], dtype=np.float32).reshape(-1)[0]) if angular_output_name is not None else None
        )
        prob_map = sigmoid(logits)
        result = extract_seqline_from_prob_map(prob_map, post_cfg)
        points_norm = result.points_norm if result.valid else np.zeros((0, 2), dtype=np.float32)
        mask = result.mask
        pixel_points = [(float(point[0]) * orig_w, crop_y + float(point[1]) * crop_h) for point in points_norm]

        payload = {
            "image_name": image_path.name,
            "image_size": [orig_w, orig_h],
            "crop_y": crop_y,
            "crop_h": crop_h,
            "prob_map_shape": list(prob_map.shape),
            "valid": result.valid,
            "line_confidence": round(float(result.confidence), 6),
            "component_mean": round(float(result.component_mean), 6),
            "component_peak": round(float(result.component_peak), 6),
            "component_area": int(result.component_area),
            "skeleton_points": int(result.skeleton_points),
            "vertical_span_ratio": round(float(result.vertical_span_ratio), 6),
            "bottom_y_ratio": round(float(result.bottom_y_ratio), 6),
            "points_norm": [[float(point[0]), float(point[1])] for point in points_norm],
            "points_img": [[float(x), float(y)] for x, y in pixel_points],
        }
        if pred_angular_z is not None:
            payload["pred_angular_z"] = round(pred_angular_z, 6)
        with (json_dir / f"{image_path.stem}.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        row: Dict[str, object] = {
            "index": index,
            "image_name": image_path.name,
            "image_path": str(image_path),
            "image_width": orig_w,
            "image_height": orig_h,
            "valid": int(result.valid),
            "line_confidence": round(float(result.confidence), 6),
            "component_mean": round(float(result.component_mean), 6),
            "component_peak": round(float(result.component_peak), 6),
            "component_area": int(result.component_area),
            "skeleton_points": int(result.skeleton_points),
            "vertical_span_ratio": round(float(result.vertical_span_ratio), 6),
            "bottom_y_ratio": round(float(result.bottom_y_ratio), 6),
        }
        if pred_angular_z is not None:
            row["pred_angular_z"] = round(pred_angular_z, 6)
        if image_path.name in metadata:
            row.update(metadata[image_path.name])
        for point_index, (x, y) in enumerate(pixel_points, start=1):
            row[f"p{point_index}_x"] = round(x, 3)
            row[f"p{point_index}_y"] = round(y, 3)
        rows.append(row)

        if args.save_vis:
            draw_points(image_path, pixel_points, vis_dir / f"{image_path.stem}_vis.jpg")
        if args.save_mask:
            save_mask(mask.astype(np.float32) / 255.0, mask_dir / f"{image_path.stem}_mask.png")

        if index % 100 == 0 or index == len(image_paths):
            print(f"[INFO] processed {index}/{len(image_paths)} images")

    csv_path = args.output_dir / "predictions.csv"
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    valid_count = sum(int(row.get("valid", 0)) for row in rows)
    report = {
        "onnx": str(args.onnx),
        "image_dir": str(args.image_dir),
        "count": len(image_paths),
        "processed_count": len(rows),
        "valid_count": valid_count,
        "skipped_count": len(skipped),
        "predictions_csv": str(csv_path),
        "json_dir": str(json_dir),
        "visualizations_dir": str(vis_dir) if args.save_vis else None,
        "masks_dir": str(mask_dir) if args.save_mask else None,
        "providers": session.get_providers(),
        "has_angular_output": angular_output_name is not None,
        "threshold": args.threshold,
        "min_confidence": args.min_confidence,
        "num_points": args.num_points,
        "use_bottom_crop": args.use_bottom_crop,
        "bottom_crop_ratio": args.bottom_crop_ratio,
        "skipped": skipped,
    }
    with (args.output_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"[DONE] predictions csv: {csv_path}")
    print(f"[DONE] report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
