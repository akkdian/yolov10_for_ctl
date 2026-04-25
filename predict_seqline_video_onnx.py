import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from seqline_postprocess import PostprocessConfig, extract_seqline_from_prob_map, sigmoid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run seqline ONNX inference on a video and save an overlay video.")
    parser.add_argument("--onnx", type=Path, required=True, help="ONNX model path.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument("--output-video", type=Path, required=True, help="Output overlay video path.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional per-frame point CSV path.")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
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
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-frames", type=int, default=0, help="0 means process the whole video.")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--line-width", type=int, default=4)
    parser.add_argument("--point-radius", type=int, default=6)
    parser.add_argument("--line-only", action="store_true", help="Draw only the smoothed center line without points.")
    parser.add_argument("--hide-point-labels", action="store_true", help="Hide point index labels.")
    parser.add_argument("--draw-mask", action="store_true", help="Also draw a translucent probability mask on the crop area.")
    parser.add_argument(
        "--mask-style",
        type=str,
        default="heatmap",
        choices=["heatmap", "contour", "blocks"],
        help="Overlay style for the predicted line area.",
    )
    parser.add_argument("--mask-alpha", type=float, default=0.22, help="Overlay opacity for heatmap/block mask rendering.")
    parser.add_argument("--use-prev-when-low-conf", action="store_true", help="Reuse the previous valid path when current confidence is too low.")
    parser.add_argument("--max-prev-hold", type=int, default=3, help="Max consecutive low-confidence frames to reuse the previous path.")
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


def preprocess_frame(
    frame_bgr: np.ndarray,
    width: int,
    height: int,
    use_bottom_crop: bool,
    bottom_crop_ratio: float,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    frame_h, frame_w = frame_bgr.shape[:2]
    crop_y = 0
    crop_h = frame_h
    frame_for_model = frame_bgr
    if use_bottom_crop:
        crop_y = int(round(frame_h * bottom_crop_ratio))
        crop_y = max(0, min(crop_y, frame_h - 1))
        crop_h = frame_h - crop_y
        frame_for_model = frame_bgr[crop_y:frame_h, :]

    resized = cv2.resize(frame_for_model, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return tensor, (crop_y, crop_h)


def points_to_pixels(points_norm: np.ndarray, frame_w: int, crop_y: int, crop_h: int) -> List[Tuple[float, float]]:
    return [(float(point[0]) * frame_w, crop_y + float(point[1]) * crop_h) for point in points_norm]


def build_smooth_polyline(points: List[Tuple[float, float]], samples_per_seg: int = 12) -> np.ndarray:
    if len(points) <= 2:
        return np.asarray(points, dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32)
    padded = np.vstack([pts[0], pts, pts[-1]])
    smooth: List[np.ndarray] = []
    for idx in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[idx - 1], padded[idx], padded[idx + 1], padded[idx + 2]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False, dtype=np.float32)
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            point = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            smooth.append(point)
    smooth.append(pts[-1])
    return np.asarray(smooth, dtype=np.float32)


def draw_prob_overlay(
    crop: np.ndarray,
    prob_map: np.ndarray,
    threshold: float,
    mask_style: str,
    mask_alpha: float,
) -> np.ndarray:
    crop_h, crop_w = crop.shape[:2]
    prob_resized = cv2.resize(prob_map, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
    if mask_style == "blocks":
        mask = (prob_resized >= threshold).astype(np.uint8) * 255
        color_mask = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        color_mask[:, :, 1] = mask
        return cv2.addWeighted(crop, 1.0 - mask_alpha, color_mask, mask_alpha, 0.0)

    active = np.clip((prob_resized - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    if mask_style == "heatmap":
        blurred = cv2.GaussianBlur(active, (0, 0), sigmaX=5.0, sigmaY=5.0)
        heatmap = cv2.applyColorMap(np.clip(blurred * 255.0, 0.0, 255.0).astype(np.uint8), cv2.COLORMAP_SUMMER)
        alpha = (blurred[..., None] * mask_alpha).astype(np.float32)
        blended = crop.astype(np.float32) * (1.0 - alpha) + heatmap.astype(np.float32) * alpha
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    contour_mask = (active >= 0.15).astype(np.uint8) * 255
    contour_mask = cv2.GaussianBlur(contour_mask, (0, 0), sigmaX=2.5, sigmaY=2.5)
    contour_mask = (contour_mask >= 80).astype(np.uint8) * 255
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = crop.copy()
    if contours:
        cv2.drawContours(output, contours, -1, (0, 220, 120), 2, cv2.LINE_AA)
    return output


def draw_overlay(
    frame: np.ndarray,
    points: List[Tuple[float, float]],
    prob_map: np.ndarray,
    crop_y: int,
    crop_h: int,
    threshold: float,
    line_width: int,
    point_radius: int,
    line_only: bool,
    hide_point_labels: bool,
    draw_mask: bool,
    mask_style: str,
    mask_alpha: float,
    confidence: float,
    pred_angular_z: Optional[float],
    valid: bool,
    reused_previous: bool,
) -> np.ndarray:
    output = frame.copy()
    frame_h, frame_w = output.shape[:2]

    if draw_mask:
        crop = output[crop_y:frame_h, :]
        output[crop_y:frame_h, :] = draw_prob_overlay(crop, prob_map, threshold, mask_style, mask_alpha)

    if len(points) >= 2:
        smooth_points = build_smooth_polyline(points)
        int_points = np.round(smooth_points).astype(np.int32)
        cv2.polylines(output, [int_points], False, (0, 255, 0), line_width, cv2.LINE_AA)
    if not line_only:
        for index, (x, y) in enumerate(points, start=1):
            center = (int(round(x)), int(round(y)))
            cv2.circle(output, center, point_radius, (0, 0, 255), 2, cv2.LINE_AA)
            if hide_point_labels:
                continue
            cv2.putText(
                output,
                str(index),
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
    status = "valid" if valid else "low_conf"
    if reused_previous:
        status = "reuse_prev"
    cv2.putText(
        output,
        f"conf={confidence:.3f} {status}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0) if valid else (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    if pred_angular_z is not None:
        cv2.putText(
            output,
            f"angular_z={pred_angular_z:.4f}",
            (20, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return output


def write_report(path: Path, report: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not args.onnx.exists():
        raise FileNotFoundError(f"ONNX not found: {args.onnx}")

    session = get_session(args.onnx, args.provider)
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]
    angular_output_name = output_names[1] if len(output_names) > 1 else None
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

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    process_total = min(total_frames, args.max_frames) if args.max_frames > 0 and total_frames > 0 else total_frames

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.output_video), fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {args.output_video}")

    csv_path = args.output_csv or args.output_video.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    start_time = time.time()
    frame_index = 0
    processed = 0
    previous_points: List[Tuple[float, float]] | None = None
    previous_confidence = 0.0
    prev_hold_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames > 0 and processed >= args.max_frames:
                break

            input_tensor, (crop_y, crop_h) = preprocess_frame(
                frame,
                args.width,
                args.height,
                args.use_bottom_crop,
                args.bottom_crop_ratio,
            )
            raw_outputs = session.run(output_names, {input_name: input_tensor})
            logits = raw_outputs[0][0, 0]
            pred_angular_z = (
                float(np.asarray(raw_outputs[1], dtype=np.float32).reshape(-1)[0]) if angular_output_name is not None else None
            )
            prob_map = sigmoid(logits)
            result = extract_seqline_from_prob_map(prob_map, post_cfg)
            points = points_to_pixels(result.points_norm, frame_w, crop_y, crop_h) if result.valid else []
            reused_previous = False
            if not result.valid and args.use_prev_when_low_conf and previous_points and prev_hold_count < args.max_prev_hold:
                points = previous_points
                reused_previous = True
                prev_hold_count += 1
            elif result.valid:
                previous_points = points
                previous_confidence = result.confidence
                prev_hold_count = 0
            else:
                previous_points = None
                previous_confidence = 0.0
                prev_hold_count = 0
            output = draw_overlay(
                frame,
                points,
                prob_map,
                crop_y,
                crop_h,
                args.threshold,
                args.line_width,
                args.point_radius,
                args.line_only,
                args.hide_point_labels,
                args.draw_mask,
                args.mask_style,
                args.mask_alpha,
                previous_confidence if reused_previous else result.confidence,
                pred_angular_z,
                result.valid,
                reused_previous,
            )
            writer.write(output)

            row: Dict[str, object] = {
                "frame_index": frame_index,
                "valid": int(result.valid),
                "reused_previous": int(reused_previous),
                "line_confidence": round(float(previous_confidence if reused_previous else result.confidence), 6),
                "component_mean": round(float(result.component_mean), 6),
                "component_peak": round(float(result.component_peak), 6),
                "component_area": int(result.component_area),
                "skeleton_points": int(result.skeleton_points),
                "vertical_span_ratio": round(float(result.vertical_span_ratio), 6),
                "bottom_y_ratio": round(float(result.bottom_y_ratio), 6),
            }
            if pred_angular_z is not None:
                row["pred_angular_z"] = round(pred_angular_z, 6)
            for point_index, (x, y) in enumerate(points, start=1):
                row[f"p{point_index}_x"] = round(x, 3)
                row[f"p{point_index}_y"] = round(y, 3)
            rows.append(row)

            processed += 1
            frame_index += 1
            if args.log_interval > 0 and (processed % args.log_interval == 0 or processed == process_total):
                elapsed = max(time.time() - start_time, 1e-6)
                print(f"[INFO] processed {processed}/{process_total or '?'} frames fps={processed / elapsed:.2f}", flush=True)
    finally:
        cap.release()
        writer.release()

    valid_frames = sum(int(row.get("valid", 0)) for row in rows)
    reused_frames = sum(int(row.get("reused_previous", 0)) for row in rows)
    fieldnames = [
        "frame_index",
        "valid",
        "reused_previous",
        "line_confidence",
        "pred_angular_z",
        "component_mean",
        "component_peak",
        "component_area",
        "skeleton_points",
        "vertical_span_ratio",
        "bottom_y_ratio",
    ]
    for point_index in range(1, args.num_points + 1):
        fieldnames.extend([f"p{point_index}_x", f"p{point_index}_y"])
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer_csv = csv.DictWriter(file, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    report = {
        "onnx": str(args.onnx),
        "video": str(args.video),
        "output_video": str(args.output_video),
        "output_csv": str(csv_path),
        "providers": session.get_providers(),
        "has_angular_output": angular_output_name is not None,
        "input_shape": [1, 3, args.height, args.width],
        "video_size": [frame_w, frame_h],
        "fps": fps,
        "total_frames": total_frames,
        "processed_frames": processed,
        "valid_frames": valid_frames,
        "reused_previous_frames": reused_frames,
        "threshold": args.threshold,
        "min_confidence": args.min_confidence,
        "num_points": args.num_points,
        "line_only": args.line_only,
        "hide_point_labels": args.hide_point_labels,
        "use_bottom_crop": args.use_bottom_crop,
        "bottom_crop_ratio": args.bottom_crop_ratio,
        "mask_style": args.mask_style,
        "mask_alpha": args.mask_alpha,
        "use_prev_when_low_conf": args.use_prev_when_low_conf,
        "max_prev_hold": args.max_prev_hold,
    }
    report_path = args.output_video.with_suffix(".json")
    write_report(report_path, report)
    print(f"[DONE] output video: {args.output_video}")
    print(f"[DONE] output csv: {csv_path}")
    print(f"[DONE] report: {report_path}")


if __name__ == "__main__":
    main()
