import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

MAPPING_MODES = ("label_stem_1based", "label_stem_0based", "sorted_compact")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare D:\\dachuang\\test_8\\4.15 for the seqpoints task and render label visualizations."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\4.15"),
        help="Source folder containing `images` and `labels`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\4.15_prepared"),
        help="Output folder for prepared labels, config, and visualizations.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio for labeled samples.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=0,
        help="Target point count. 0 means infer from the maximum label length.",
    )
    parser.add_argument(
        "--mapping-mode",
        choices=MAPPING_MODES,
        default="label_stem_1based",
        help=(
            "How labels are paired to images. `label_stem_1based` maps 0001.json to the first sorted image; "
            "`label_stem_0based` maps 0001.json to the second sorted image; `sorted_compact` keeps the old "
            "compact sorted label order and is usually wrong when label numbers have gaps."
        ),
    )
    parser.add_argument(
        "--check-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\4.15_mapping_check"),
        help="Output folder for mapping comparison visualizations.",
    )
    parser.add_argument(
        "--check-samples",
        nargs="*",
        default=["0001", "0386", "0497", "0528", "0982", "1063", "1137", "1166"],
        help="Label stems to render as mapping comparison images.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Do not render mapping comparison images.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def clamp_ratio(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("--val-ratio must be in range (0, 1)")
    return value


def extract_points(payload: Dict) -> List[Tuple[float, float]]:
    raw_points = payload.get("points", [])
    points: List[Tuple[float, float]] = []
    for point in raw_points:
        if not isinstance(point, dict):
            continue
        if "x" not in point or "y" not in point:
            continue
        points.append((float(point["x"]), float(point["y"])))
    return points


def pad_points(points: Sequence[Tuple[float, float]], num_points: int) -> Tuple[List[List[float]], List[int]]:
    valid_count = min(len(points), num_points)
    valid_mask = [1] * valid_count + [0] * (num_points - valid_count)
    padded = [[0.0, 0.0] for _ in range(num_points)]
    for index in range(valid_count):
        padded[index] = [float(points[index][0]), float(points[index][1])]
    return padded, valid_mask


def image_for_label(image_paths: Sequence[Path], label_path: Path, label_order_index: int, mapping_mode: str) -> Path:
    if mapping_mode == "sorted_compact":
        image_index = label_order_index
    else:
        try:
            frame_number = int(label_path.stem)
        except ValueError as exc:
            raise ValueError(f"Label filename stem must be numeric for {mapping_mode}: {label_path.name}") from exc
        image_index = frame_number - 1 if mapping_mode == "label_stem_1based" else frame_number

    if image_index < 0 or image_index >= len(image_paths):
        raise RuntimeError(
            f"Label {label_path.name} maps to image index {image_index}, "
            f"but only {len(image_paths)} images were found."
        )
    return image_paths[image_index]


def build_mapping(
    image_paths: Sequence[Path],
    label_paths: Sequence[Path],
    mapping_mode: str,
) -> List[Tuple[Path, Path]]:
    if len(label_paths) > len(image_paths):
        raise RuntimeError("Label count is greater than image count; cannot pair by sorted order.")
    return [
        (image_for_label(image_paths, label_path, label_order_index, mapping_mode), label_path)
        for label_order_index, label_path in enumerate(label_paths)
    ]


def split_pairs(pairs: Sequence[Tuple[Path, Path]], val_ratio: float) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    val_count = max(1, int(round(len(pairs) * val_ratio)))
    val_count = min(val_count, max(1, len(pairs) - 1))
    train_pairs = list(pairs[:-val_count])
    val_pairs = list(pairs[-val_count:])
    if not train_pairs or not val_pairs:
        raise RuntimeError("Split failed to create both train and val subsets.")
    return train_pairs, val_pairs


def draw_points(
    image: Image.Image,
    points: Sequence[Tuple[float, float]],
    label: Optional[str] = None,
) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = 8
    if len(points) >= 2:
        draw.line(points, fill=(0, 255, 0), width=4)
    for index, (x, y) in enumerate(points):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(255, 64, 64), width=3)
        draw.text((x + 10, y - 18), str(index), fill=(255, 255, 0))
    if label:
        text_box = (0, 0, min(image.width, 1200), 42)
        draw.rectangle(text_box, fill=(0, 0, 0))
        draw.text((10, 12), label, fill=(255, 255, 255))
    return image


def render_visualization(image_path: Path, points: Sequence[Tuple[float, float]], save_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    image = draw_points(image, points)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path, quality=95)


def render_mapping_checks(
    image_paths: Sequence[Path],
    label_paths: Sequence[Path],
    check_samples: Sequence[str],
    check_dir: Path,
) -> List[Path]:
    label_by_stem = {path.stem: path for path in label_paths}
    label_order = {path.stem: index for index, path in enumerate(label_paths)}
    rendered_paths: List[Path] = []
    check_dir.mkdir(parents=True, exist_ok=True)

    for sample in check_samples:
        stem = Path(sample).stem
        label_path = label_by_stem.get(stem)
        if label_path is None:
            continue
        points = extract_points(load_json(label_path))
        panels: List[Image.Image] = []
        for mode in MAPPING_MODES:
            image_path = image_for_label(image_paths, label_path, label_order[stem], mode)
            image = Image.open(image_path)
            tag = f"{mode} | {label_path.name} -> {image_path.name}"
            panel = draw_points(image, points, tag)
            target_width = 640
            target_height = int(panel.height * target_width / panel.width)
            panels.append(panel.resize((target_width, target_height), Image.Resampling.LANCZOS))
            image.close()

        if not panels:
            continue
        sheet_width = sum(panel.width for panel in panels)
        sheet_height = max(panel.height for panel in panels)
        sheet = Image.new("RGB", (sheet_width, sheet_height), (0, 0, 0))
        x_offset = 0
        for panel in panels:
            sheet.paste(panel, (x_offset, 0))
            x_offset += panel.width

        save_path = check_dir / f"{stem}_mapping_compare.jpg"
        sheet.save(save_path, quality=95)
        rendered_paths.append(save_path)

    return rendered_paths


def write_mapping_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "index", "image_name", "label_name", "image_index_0based", "mapping_mode", "point_count"],
        )
        writer.writeheader()
        writer.writerows(rows)


def render_full_dataset_visualizations(pairs: Sequence[Tuple[Path, Path]], output_dir: Path) -> Path:
    vis_dir = output_dir / "all_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in pairs:
        points = extract_points(load_json(label_path))
        if not points:
            continue
        render_visualization(image_path, points, vis_dir / f"{label_path.stem}_vis.jpg")
    return vis_dir


def prepare_split(
    pairs: Sequence[Tuple[Path, Path]],
    split_name: str,
    output_dir: Path,
    num_points: int,
    mapping_mode: str,
    image_index_lookup: Dict[str, int],
    mapping_rows: List[Dict[str, object]],
) -> Dict[str, int]:
    labels_out = output_dir / split_name / "labels"
    vis_out = output_dir / split_name / "visualizations"
    labels_out.mkdir(parents=True, exist_ok=True)
    vis_out.mkdir(parents=True, exist_ok=True)

    min_points: Optional[int] = None
    max_points = 0
    total_points = 0

    for index, (image_path, label_path) in enumerate(pairs, start=1):
        payload = load_json(label_path)
        points = extract_points(payload)
        if not points:
            continue

        image = Image.open(image_path)
        width, height = image.size
        image.close()

        padded_points, valid_mask = pad_points(points, num_points)
        prepared = {
            "image_name": image_path.name,
            "image_path": image_path.name,
            "image_size": [width, height],
            "num_points": len(points),
            "points_img": [[float(x), float(y)] for x, y in points],
            "points_img_padded": padded_points,
            "valid_mask": valid_mask,
            "meta": {
                "source_label": label_path.name,
                "mapping_mode": mapping_mode,
                "prepared_for": "seqpoints",
            },
        }
        save_json(labels_out / label_path.name, prepared)
        render_visualization(image_path, points, vis_out / f"{label_path.stem}_vis.jpg")

        point_count = len(points)
        total_points += point_count
        max_points = max(max_points, point_count)
        min_points = point_count if min_points is None else min(min_points, point_count)
        mapping_rows.append(
            {
                "split": split_name,
                "index": index,
                "image_name": image_path.name,
                "label_name": label_path.name,
                "image_index_0based": image_index_lookup[image_path.name],
                "mapping_mode": mapping_mode,
                "point_count": point_count,
            }
        )

    sample_count = len(pairs)
    return {
        "samples": sample_count,
        "min_points": min_points or 0,
        "max_points": max_points,
        "avg_points": round(total_points / sample_count, 4) if sample_count else 0.0,
    }


def main() -> None:
    args = parse_args()
    val_ratio = clamp_ratio(args.val_ratio)

    images_dir = args.source_dir / "images"
    labels_dir = args.source_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected `{images_dir}` and `{labels_dir}` to exist.")

    image_paths = sorted(images_dir.glob("*.jpg"), key=lambda path: path.name)
    label_paths = sorted(labels_dir.glob("*.json"), key=lambda path: path.name)
    if not image_paths:
        raise RuntimeError(f"No JPG images found in {images_dir}")
    if not label_paths:
        raise RuntimeError(f"No JSON labels found in {labels_dir}")

    all_point_counts = []
    for label_path in label_paths:
        points = extract_points(load_json(label_path))
        if not points:
            raise RuntimeError(f"No usable `points` found in {label_path}")
        all_point_counts.append(len(points))

    inferred_num_points = max(all_point_counts)
    num_points = args.num_points if args.num_points > 0 else inferred_num_points
    if num_points < inferred_num_points:
        raise ValueError(
            f"--num-points={num_points} is smaller than the maximum label length {inferred_num_points}."
        )

    pairs = build_mapping(image_paths, label_paths, args.mapping_mode)
    train_pairs, val_pairs = split_pairs(pairs, val_ratio)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_rows: List[Dict[str, object]] = []
    image_index_lookup = {path.name: index for index, path in enumerate(image_paths)}

    rendered_checks: List[Path] = []
    if not args.skip_check:
        rendered_checks = render_mapping_checks(image_paths, label_paths, args.check_samples, args.check_dir)
    all_vis_dir = render_full_dataset_visualizations(pairs, output_dir)

    train_stats = prepare_split(train_pairs, "train", output_dir, num_points, args.mapping_mode, image_index_lookup, mapping_rows)
    val_stats = prepare_split(val_pairs, "val", output_dir, num_points, args.mapping_mode, image_index_lookup, mapping_rows)
    write_mapping_csv(mapping_rows, output_dir / "mapping.csv")

    data_config = {
        "train": {
            "images": str(images_dir),
            "labels": str(output_dir / "train" / "labels"),
        },
        "val": {
            "images": str(images_dir),
            "labels": str(output_dir / "val" / "labels"),
        },
        "nc": 1,
        "names": ["line"],
        "channels": 3,
        "num_points": num_points,
        "seq_shape": [num_points, 2],
        "hidden_dim": 256,
        "meta": {
            "source_dir": str(args.source_dir),
            "mapping_mode": args.mapping_mode,
            "notes": "Current dataset appears to use numeric label stems as original frame indices.",
        },
    }
    save_json(output_dir / "seqpoints_data.json", data_config)

    report = {
        "source_dir": str(args.source_dir),
        "images_count": len(image_paths),
        "labels_count": len(label_paths),
        "paired_count": len(pairs),
        "unused_images_count": len(image_paths) - len(pairs),
        "mapping_mode": args.mapping_mode,
        "num_points_inferred": inferred_num_points,
        "num_points_output": num_points,
        "train": train_stats,
        "val": val_stats,
        "outputs": {
            "train_labels": str(output_dir / "train" / "labels"),
            "val_labels": str(output_dir / "val" / "labels"),
            "train_visualizations": str(output_dir / "train" / "visualizations"),
            "val_visualizations": str(output_dir / "val" / "visualizations"),
            "all_visualizations": str(all_vis_dir),
            "data_config": str(output_dir / "seqpoints_data.json"),
            "mapping_csv": str(output_dir / "mapping.csv"),
            "mapping_check_dir": str(args.check_dir),
        },
        "mapping_check_samples_rendered": [str(path) for path in rendered_checks],
    }
    save_json(output_dir / "report.json", report)

    print("[DONE] prepared dataset written to:", output_dir)
    print("[INFO] mapping assumption:", args.mapping_mode)
    print("[INFO] inferred num_points:", inferred_num_points)
    print("[INFO] output num_points:", num_points)
    print("[INFO] train samples:", len(train_pairs))
    print("[INFO] val samples:", len(val_pairs))
    if rendered_checks:
        print("[INFO] mapping checks:", args.check_dir)


if __name__ == "__main__":
    main()
