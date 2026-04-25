import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, UnidentifiedImageError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run seqpoints ONNX inference on an image directory.")
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_points_415\best.onnx"),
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
        default=Path(r"D:\dachuang\test_8\e2e_20260418_171556\seqpoints_onnx_results"),
        help="Output directory.",
    )
    parser.add_argument("--height", type=int, default=1088, help="Model input height.")
    parser.add_argument("--width", type=int, default=1920, help="Model input width.")
    parser.add_argument("--save-vis", action="store_true", help="Save overlay visualizations.")
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="ONNXRuntime provider.")
    parser.add_argument("--max-images", type=int, default=0, help="Process at most this many images. 0 means all.")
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


def preprocess(image_path: Path, width: int, height: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    orig_size = image.size
    image = image.resize((width, height), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))[None, ...]
    return array, orig_size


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


def main() -> None:
    args = parse_args()
    session = get_session(args.onnx, args.provider)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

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
    json_dir.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(image_paths, start=1):
        try:
            input_tensor, (orig_w, orig_h) = preprocess(image_path, args.width, args.height)
        except (UnidentifiedImageError, OSError) as exc:
            skipped.append({"image_name": image_path.name, "reason": str(exc)})
            print(f"[WARN] skipped unreadable image: {image_path.name}")
            continue
        points = session.run([output_name], {input_name: input_tensor})[0][0]
        pixel_points = [(float(point[0]) * orig_w, float(point[1]) * orig_h) for point in points]

        payload = {
            "image_name": image_path.name,
            "image_size": [orig_w, orig_h],
            "points_norm": [[float(point[0]), float(point[1])] for point in points],
            "points_img": [[float(x), float(y)] for x, y in pixel_points],
        }
        with (json_dir / f"{image_path.stem}.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        row: Dict[str, object] = {
            "index": index,
            "image_name": image_path.name,
            "image_path": str(image_path),
            "image_width": orig_w,
            "image_height": orig_h,
        }
        if image_path.name in metadata:
            row.update(metadata[image_path.name])
        for point_index, (x, y) in enumerate(pixel_points, start=1):
            row[f"p{point_index}_x"] = round(x, 3)
            row[f"p{point_index}_y"] = round(y, 3)
        rows.append(row)

        if args.save_vis:
            draw_points(image_path, pixel_points, vis_dir / f"{image_path.stem}_vis.jpg")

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

    report = {
        "onnx": str(args.onnx),
        "image_dir": str(args.image_dir),
        "count": len(image_paths),
        "processed_count": len(rows),
        "skipped_count": len(skipped),
        "predictions_csv": str(csv_path),
        "json_dir": str(json_dir),
        "visualizations_dir": str(vis_dir) if args.save_vis else None,
        "providers": session.get_providers(),
        "skipped": skipped,
    }
    with (args.output_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"[DONE] predictions csv: {csv_path}")
    print(f"[DONE] report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
