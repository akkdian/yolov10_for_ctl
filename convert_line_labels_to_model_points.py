import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def normalize_points_array(points: Sequence[Sequence[float]]) -> np.ndarray:
    if not points:
        return np.zeros((0, 2), dtype=np.float32)
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2:
        return np.zeros((0, 2), dtype=np.float32)
    return array


def sort_bottom_to_top(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    order = np.argsort(-points[:, 1])
    return points[order]


def deduplicate_by_y(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    ordered = points[np.argsort(points[:, 1])]
    y_rounded = np.round(ordered[:, 1], 3)
    merged: List[List[float]] = []
    start = 0
    for index in range(1, len(ordered) + 1):
        is_group_end = index == len(ordered) or y_rounded[index] != y_rounded[start]
        if not is_group_end:
            continue
        group = ordered[start:index]
        merged.append([float(np.mean(group[:, 0])), float(np.mean(group[:, 1]))])
        start = index
    return np.asarray(merged, dtype=np.float32)


def resample_points_by_y(points: np.ndarray, num_points: int) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    points = deduplicate_by_y(points.astype(np.float32))
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if len(points) == 1:
        return np.repeat(points, num_points, axis=0)
    xs = points[:, 0]
    ys = points[:, 1]
    y_targets = np.linspace(float(np.min(ys)), float(np.max(ys)), num_points, dtype=np.float32)
    x_targets = np.interp(y_targets, ys, xs).astype(np.float32)
    return np.stack([x_targets, y_targets], axis=1)


def extract_source_points(payload: Dict, source_key: str) -> Tuple[np.ndarray, Optional[str]]:
    if source_key != "auto":
        points = normalize_points_array(payload.get(source_key, []))
        return points, source_key
    for key in ("sample_points", "points_img", "curve_points", "fit_points", "scan_points"):
        points = normalize_points_array(payload.get(key, []))
        if len(points) > 0:
            return points, key
    return np.zeros((0, 2), dtype=np.float32), None


def convert_one(payload: Dict, num_points: int, source_key: str) -> Dict:
    source_points, used_key = extract_source_points(payload, source_key=source_key)
    sampled = resample_points_by_y(source_points, num_points=num_points)
    sampled = sort_bottom_to_top(sampled)
    padded_points = np.zeros((num_points, 2), dtype=np.float32)
    valid_mask = np.zeros((num_points,), dtype=np.float32)
    count = min(len(sampled), num_points)
    if count > 0:
        padded_points[:count] = sampled[:count]
        valid_mask[:count] = 1.0
    out = dict(payload)
    out["sample_points"] = [[float(x), float(y)] for x, y in padded_points[:count]]
    out["points_img"] = [[float(x), float(y)] for x, y in padded_points[:count]]
    out["points_img_padded"] = [[float(x), float(y)] for x, y in padded_points]
    out["valid_mask"] = [float(value) for value in valid_mask]
    out["model_point_count"] = int(num_points)
    out["model_point_source"] = used_key
    return out


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert line labels to fixed-count model points.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing raw label json files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for converted label json files.")
    parser.add_argument("--num-points", type=int, default=15, help="Fixed model point count.")
    parser.add_argument(
        "--source-key",
        type=str,
        default="auto",
        choices=["auto", "sample_points", "points_img", "curve_points", "fit_points", "scan_points"],
        help="Which source point field to convert.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f"input dir not found: {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(path for path in args.input_dir.glob("*.json") if path.is_file())
    if not json_files:
        raise RuntimeError(f"no json files found in: {args.input_dir}")
    converted_count = 0
    empty_count = 0
    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        converted = convert_one(payload, num_points=max(2, int(args.num_points)), source_key=args.source_key)
        output_path = args.output_dir / json_path.name
        save_json(output_path, converted)
        converted_count += 1
        if sum(converted.get("valid_mask", [])) <= 0:
            empty_count += 1
    manifest = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "num_points": int(max(2, int(args.num_points))),
        "source_key": args.source_key,
        "total_files": int(converted_count),
        "empty_files": int(empty_count),
    }
    save_json(args.output_dir / "manifest.json", manifest)
    print(f"[DONE] converted files: {converted_count}")
    print(f"[DONE] empty files: {empty_count}")
    print(f"[DONE] manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
