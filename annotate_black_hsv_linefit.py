import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


WIN_CONTROLS = "Controls"
WIN_IMAGE = "Image"
WIN_MASK = "Mask"
WIN_OVERLAY = "Overlay"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_CONFIG = {
    "h_min": 0,
    "h_max": 179,
    "s_min": 0,
    "s_max": 120,
    "v_min": 0,
    "v_max": 90,
    "blur": 3,
    "kernel_open": 3,
    "kernel_close": 5,
    "roi_enable": 1,
    "roi_y_percent": 45,
    "cc_min_area": 120,
    "scan_step": 10,
    "min_pixels_per_row": 6,
    "smooth_window": 5,
    "scan_outlier_dx": 40,
    "seed_band_rows": 80,
    "max_dx_per_step": 90,
    "fit_mode": 1,
    "fit_outlier_px": 45,
    "fit_num_samples": 24,
    "model_num_points": 15,
    "sample_radius": 4,
    "auto_margin_h": 8,
    "auto_margin_s": 20,
    "auto_margin_v": 20,
}

TRACKBAR_TO_KEY = {
    "H min": "h_min",
    "H max": "h_max",
    "S min": "s_min",
    "S max": "s_max",
    "V min": "v_min",
    "V max": "v_max",
    "Blur": "blur",
    "Open": "kernel_open",
    "Close": "kernel_close",
    "ROI enable": "roi_enable",
    "ROI y(%)": "roi_y_percent",
    "CC min area": "cc_min_area",
    "Scan step": "scan_step",
    "Row min px": "min_pixels_per_row",
    "Smooth win": "smooth_window",
    "Scan outlier": "scan_outlier_dx",
    "Seed band": "seed_band_rows",
    "Max dX": "max_dx_per_step",
    "Fit mode": "fit_mode",
    "Fit outlier": "fit_outlier_px",
    "Fit samples": "fit_num_samples",
    "Model points": "model_num_points",
    "Sample r": "sample_radius",
    "Auto H mgn": "auto_margin_h",
    "Auto S mgn": "auto_margin_s",
    "Auto V mgn": "auto_margin_v",
}

TRACKBAR_MAX = {
    "H min": 179,
    "H max": 179,
    "S min": 255,
    "S max": 255,
    "V min": 255,
    "V max": 255,
    "Blur": 21,
    "Open": 21,
    "Close": 21,
    "ROI enable": 1,
    "ROI y(%)": 100,
    "CC min area": 5000,
    "Scan step": 60,
    "Row min px": 80,
    "Smooth win": 31,
    "Scan outlier": 200,
    "Seed band": 300,
    "Max dX": 400,
    "Fit mode": 2,
    "Fit outlier": 200,
    "Fit samples": 120,
    "Model points": 80,
    "Sample r": 30,
    "Auto H mgn": 90,
    "Auto S mgn": 120,
    "Auto V mgn": 120,
}


def list_images(image_dir: Path) -> List[Path]:
    files = [path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTS]
    files.sort(key=lambda path: path.name)
    return files


def odd_at_least(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value


def get_config_from_trackbars() -> Dict[str, int]:
    config = {}
    for trackbar_name, key in TRACKBAR_TO_KEY.items():
        config[key] = int(cv2.getTrackbarPos(trackbar_name, WIN_CONTROLS))
    config["blur"] = odd_at_least(config["blur"], minimum=1)
    config["kernel_open"] = odd_at_least(config["kernel_open"], minimum=1)
    config["kernel_close"] = odd_at_least(config["kernel_close"], minimum=1)
    config["scan_step"] = max(1, config["scan_step"])
    config["min_pixels_per_row"] = max(1, config["min_pixels_per_row"])
    config["smooth_window"] = odd_at_least(config["smooth_window"], minimum=1)
    config["scan_outlier_dx"] = max(0, config["scan_outlier_dx"])
    config["seed_band_rows"] = max(1, config["seed_band_rows"])
    config["max_dx_per_step"] = max(1, config["max_dx_per_step"])
    config["fit_mode"] = int(np.clip(config["fit_mode"], 0, 2))
    config["fit_outlier_px"] = max(1, config["fit_outlier_px"])
    config["fit_num_samples"] = max(2, config["fit_num_samples"])
    config["model_num_points"] = max(2, config["model_num_points"])
    config["sample_radius"] = max(0, config["sample_radius"])
    config["auto_margin_h"] = max(0, config["auto_margin_h"])
    config["auto_margin_s"] = max(0, config["auto_margin_s"])
    config["auto_margin_v"] = max(0, config["auto_margin_v"])
    if config["h_min"] > config["h_max"]:
        config["h_min"], config["h_max"] = config["h_max"], config["h_min"]
    if config["s_min"] > config["s_max"]:
        config["s_min"], config["s_max"] = config["s_max"], config["s_min"]
    if config["v_min"] > config["v_max"]:
        config["v_min"], config["v_max"] = config["v_max"], config["v_min"]
    return config


def set_trackbars_from_config(config: Dict[str, int]) -> None:
    for trackbar_name, key in TRACKBAR_TO_KEY.items():
        if key not in config:
            continue
        max_value = TRACKBAR_MAX[trackbar_name]
        value = int(np.clip(int(config[key]), 0, max_value))
        cv2.setTrackbarPos(trackbar_name, WIN_CONTROLS, value)


def get_trackbar_value(trackbar_name: str, default: int = 0) -> int:
    try:
        return int(cv2.getTrackbarPos(trackbar_name, WIN_CONTROLS))
    except cv2.error:
        return int(default)


def sample_patch_hsv(hsv_image: np.ndarray, x_value: int, y_value: int, radius: int) -> np.ndarray:
    height, width = hsv_image.shape[:2]
    if height == 0 or width == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    x_int = int(np.clip(x_value, 0, width - 1))
    y_int = int(np.clip(y_value, 0, height - 1))
    r_int = max(0, int(radius))
    x0 = max(0, x_int - r_int)
    x1 = min(width - 1, x_int + r_int)
    y0 = max(0, y_int - r_int)
    y1 = min(height - 1, y_int + r_int)
    patch = hsv_image[y0 : y1 + 1, x0 : x1 + 1]
    if patch.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    return patch.reshape(-1, 3).astype(np.uint8)


def rebuild_sample_hsv_from_points(
    sample_points: Sequence[Tuple[int, int]],
    hsv_image: Optional[np.ndarray],
    radius: int,
) -> np.ndarray:
    if hsv_image is None or len(sample_points) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    chunks: List[np.ndarray] = []
    for x_value, y_value in sample_points:
        patch = sample_patch_hsv(hsv_image, x_value, y_value, radius)
        if patch.size > 0:
            chunks.append(patch)
    if not chunks:
        return np.zeros((0, 3), dtype=np.uint8)
    return np.concatenate(chunks, axis=0).astype(np.uint8)


def auto_hsv_from_samples(sample_hsv_values: np.ndarray, config: Dict[str, int]) -> Optional[Dict[str, int]]:
    if sample_hsv_values.size == 0:
        return None
    values = sample_hsv_values.astype(np.float32)
    low = np.percentile(values, 5, axis=0)
    high = np.percentile(values, 95, axis=0)
    h_min = int(np.clip(np.floor(low[0] - config["auto_margin_h"]), 0, 179))
    h_max = int(np.clip(np.ceil(high[0] + config["auto_margin_h"]), 0, 179))
    s_min = int(np.clip(np.floor(low[1] - config["auto_margin_s"]), 0, 255))
    s_max = int(np.clip(np.ceil(high[1] + config["auto_margin_s"]), 0, 255))
    v_min = int(np.clip(np.floor(low[2] - config["auto_margin_v"]), 0, 255))
    v_max = int(np.clip(np.ceil(high[2] + config["auto_margin_v"]), 0, 255))
    return {
        "h_min": min(h_min, h_max),
        "h_max": max(h_min, h_max),
        "s_min": min(s_min, s_max),
        "s_max": max(s_min, s_max),
        "v_min": min(v_min, v_max),
        "v_max": max(v_min, v_max),
    }


def draw_sample_points(image: np.ndarray, sample_points: Sequence[Tuple[int, int]]) -> None:
    for point_index, (x_value, y_value) in enumerate(sample_points, start=1):
        cv2.circle(image, (x_value, y_value), 6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"S{point_index}",
            (x_value + 6, y_value + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def find_nearest_point_index(
    points: Sequence[Tuple[int, int]],
    x_value: int,
    y_value: int,
    max_dist: float,
) -> int:
    if len(points) == 0:
        return -1
    arr = np.asarray(points, dtype=np.float32)
    deltas = arr - np.asarray([x_value, y_value], dtype=np.float32)
    distances = np.sqrt(np.sum(deltas * deltas, axis=1))
    nearest = int(np.argmin(distances))
    if float(distances[nearest]) > float(max_dist):
        return -1
    return nearest


def push_manual_history(state: Dict, max_history: int = 40) -> None:
    history: List[List[Tuple[int, int]]] = state.setdefault("manual_history", [])
    manual_points: List[Tuple[int, int]] = state.get("manual_points", [])
    snapshot = [(int(x_value), int(y_value)) for x_value, y_value in manual_points]
    history.append(snapshot)
    if len(history) > max_history:
        del history[: len(history) - max_history]


def on_mouse_collect_samples(event: int, x_value: int, y_value: int, flags: int, state: Dict) -> None:
    hsv_image = state.get("current_hsv")
    if hsv_image is None:
        return
    height, width = hsv_image.shape[:2]
    if height == 0 or width == 0:
        return
    x_int = int(np.clip(x_value, 0, width - 1))
    y_int = int(np.clip(y_value, 0, height - 1))
    state["cursor_hsv"] = tuple(int(v) for v in hsv_image[y_int, x_int].tolist())
    state["cursor_xy"] = (x_int, y_int)
    if state.get("edit_mode", False):
        manual_points: List[Tuple[int, int]] = state["manual_points"]
        auto_points: List[Tuple[int, int]] = state.get("auto_model_points", [])
        pick_dist = max(12, get_trackbar_value("Sample r", DEFAULT_CONFIG["sample_radius"]) * 3)
        if event == cv2.EVENT_LBUTTONDOWN:
            selected = find_nearest_point_index(manual_points, x_int, y_int, max_dist=pick_dist)
            state["drag_index"] = selected
            if selected >= 0:
                push_manual_history(state)
                manual_points[selected] = (x_int, y_int)
                state["manual_dirty"] = True
        elif event == cv2.EVENT_MOUSEMOVE:
            drag_index = int(state.get("drag_index", -1))
            if (flags & cv2.EVENT_FLAG_LBUTTON) and 0 <= drag_index < len(manual_points):
                manual_points[drag_index] = (x_int, y_int)
                state["manual_dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag_index"] = -1
        elif event == cv2.EVENT_RBUTTONDOWN:
            selected = find_nearest_point_index(manual_points, x_int, y_int, max_dist=pick_dist)
            if 0 <= selected < len(auto_points):
                push_manual_history(state)
                manual_points[selected] = (int(auto_points[selected][0]), int(auto_points[selected][1]))
                state["manual_dirty"] = True
                print(f"[EDIT] reset point {selected + 1} to auto")
        return
    radius = get_trackbar_value("Sample r", DEFAULT_CONFIG["sample_radius"])
    sample_points: List[Tuple[int, int]] = state["sample_points"]
    if event == cv2.EVENT_LBUTTONDOWN:
        sample_points.append((x_int, y_int))
        patch = sample_patch_hsv(hsv_image, x_int, y_int, radius)
        if patch.size > 0:
            current = state["sample_hsv_values"]
            if current.size == 0:
                state["sample_hsv_values"] = patch
            else:
                state["sample_hsv_values"] = np.concatenate([current, patch], axis=0).astype(np.uint8)
        print(
            f"[SAMPLE] add ({x_int},{y_int}) r={radius} "
            f"points={len(sample_points)} hsv_px={int(state['sample_hsv_values'].shape[0])}"
        )
    elif event == cv2.EVENT_RBUTTONDOWN:
        if not sample_points:
            return
        deltas = np.asarray(sample_points, dtype=np.float32) - np.asarray([x_int, y_int], dtype=np.float32)
        distances = np.sqrt(np.sum(deltas * deltas, axis=1))
        remove_index = int(np.argmin(distances))
        removed = sample_points.pop(remove_index)
        state["sample_hsv_values"] = rebuild_sample_hsv_from_points(sample_points, hsv_image, radius)
        print(
            f"[SAMPLE] remove ({removed[0]},{removed[1]}) "
            f"points={len(sample_points)} hsv_px={int(state['sample_hsv_values'].shape[0])}"
        )


def build_mask(image_bgr: np.ndarray, config: Dict[str, int]) -> Tuple[np.ndarray, int]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower = np.asarray([config["h_min"], config["s_min"], config["v_min"]], dtype=np.uint8)
    upper = np.asarray([config["h_max"], config["s_max"], config["v_max"]], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    height, width = mask.shape[:2]
    roi_y = 0
    if config["roi_enable"] == 1:
        roi_y = int(round(height * config["roi_y_percent"] / 100.0))
        roi_y = int(np.clip(roi_y, 0, max(0, height - 1)))
        roi_mask = np.zeros_like(mask)
        roi_mask[roi_y:, :] = 255
        mask = cv2.bitwise_and(mask, roi_mask)
    if config["blur"] > 1:
        mask = cv2.medianBlur(mask, odd_at_least(config["blur"]))
    if config["kernel_open"] > 1:
        kernel_open = np.ones((odd_at_least(config["kernel_open"]), odd_at_least(config["kernel_open"])), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    if config["kernel_close"] > 1:
        kernel_close = np.ones((odd_at_least(config["kernel_close"]), odd_at_least(config["kernel_close"])), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    if config["cc_min_area"] > 0:
        filtered = np.zeros_like(mask)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label_index in range(1, num_labels):
            area = int(stats[label_index, cv2.CC_STAT_AREA])
            if area >= config["cc_min_area"]:
                filtered[labels == label_index] = 255
        mask = filtered
    return mask, roi_y


def extract_row_segments(row: np.ndarray, min_pixels_per_row: int) -> List[Tuple[int, int, int, int]]:
    xs = np.where(row > 0)[0]
    if len(xs) < min_pixels_per_row:
        return []
    start = int(xs[0])
    prev = int(xs[0])
    segments_raw: List[Tuple[int, int]] = []
    for x_value in xs[1:]:
        x_int = int(x_value)
        if x_int == prev + 1:
            prev = x_int
            continue
        segments_raw.append((start, prev))
        start = x_int
        prev = x_int
    segments_raw.append((start, prev))
    segments: List[Tuple[int, int, int, int]] = []
    for x0, x1 in segments_raw:
        length = int(x1 - x0 + 1)
        if length < min_pixels_per_row:
            continue
        center_x = int(round((x0 + x1) * 0.5))
        segments.append((x0, x1, center_x, length))
    return segments


def extract_scan_points(
    mask: np.ndarray,
    scan_step: int,
    min_pixels_per_row: int,
    seed_band_rows: int,
    max_dx_per_step: int,
) -> List[Tuple[int, int]]:
    height, width = mask.shape[:2]
    points: List[Tuple[int, int]] = []
    if height == 0 or width == 0:
        return points
    center_x = (width - 1) * 0.5
    seed_y_start = max(0, height - int(seed_band_rows))
    seed_point: Optional[Tuple[int, int]] = None
    for y in range(height - 1, seed_y_start - 1, -1):
        segments = extract_row_segments(mask[y], min_pixels_per_row=min_pixels_per_row)
        if not segments:
            continue
        seed_segment = max(segments, key=lambda seg: float(seg[3]) - 0.25 * abs(float(seg[2]) - center_x))
        seed_point = (int(seed_segment[2]), int(y))
        break
    if seed_point is None:
        return points
    points.append(seed_point)
    prev_cx = int(seed_point[0])
    for y in range(int(seed_point[1]) - int(scan_step), -1, -int(scan_step)):
        segments = extract_row_segments(mask[y], min_pixels_per_row=min_pixels_per_row)
        if not segments:
            continue
        next_segment = min(segments, key=lambda seg: abs(int(seg[2]) - prev_cx))
        next_cx = int(next_segment[2])
        if abs(next_cx - prev_cx) > int(max_dx_per_step):
            continue
        points.append((next_cx, int(y)))
        prev_cx = next_cx
    points.sort(key=lambda point: point[1])
    return points


def smooth_scan_points(
    scan_points: Sequence[Tuple[int, int]],
    smooth_window: int,
    scan_outlier_dx: int,
    width: int,
    height: int,
) -> List[Tuple[int, int]]:
    if len(scan_points) == 0:
        return []
    merged = deduplicate_by_y(scan_points)
    if len(merged) == 0:
        return []
    points = merged.copy()
    if len(points) >= 3 and scan_outlier_dx > 0:
        for index in range(1, len(points) - 1):
            pred_x = 0.5 * float(points[index - 1, 0] + points[index + 1, 0])
            if abs(float(points[index, 0]) - pred_x) > float(scan_outlier_dx):
                points[index, 0] = pred_x
    window = odd_at_least(smooth_window, minimum=1)
    window = min(window, len(points) if len(points) % 2 == 1 else max(1, len(points) - 1))
    if window > 1 and len(points) >= 3:
        pad = window // 2
        kernel = np.ones(window, dtype=np.float32) / float(window)
        padded_x = np.pad(points[:, 0], (pad, pad), mode="edge")
        points[:, 0] = np.convolve(padded_x, kernel, mode="valid")
    output: List[Tuple[int, int]] = []
    for x_value, y_value in points:
        x_int = int(np.clip(round(float(x_value)), 0, width - 1))
        y_int = int(np.clip(round(float(y_value)), 0, height - 1))
        output.append((x_int, y_int))
    output.sort(key=lambda point: point[1])
    return output


def robust_polyfit_by_y(
    ys: np.ndarray,
    xs: np.ndarray,
    degree: int,
    fit_outlier_px: int,
    max_iter: int = 3,
) -> np.poly1d:
    mask = np.ones(len(xs), dtype=bool)
    threshold = max(1.0, float(fit_outlier_px))
    deg = int(max(1, degree))
    for _ in range(max_iter):
        if int(np.sum(mask)) < deg + 1:
            break
        coeffs = np.polyfit(ys[mask], xs[mask], deg=deg)
        poly = np.poly1d(coeffs)
        residual = np.abs(xs - poly(ys))
        new_mask = residual <= threshold
        if int(np.sum(new_mask)) < deg + 1:
            break
        if np.array_equal(new_mask, mask):
            mask = new_mask
            break
        mask = new_mask
    coeffs = np.polyfit(ys[mask], xs[mask], deg=deg)
    return np.poly1d(coeffs)


def fit_straight_line_points(
    scan_points: Sequence[Tuple[int, int]],
    sample_count: int,
    width: int,
    height: int,
) -> List[Tuple[int, int]]:
    if len(scan_points) == 0:
        return []
    points = np.asarray(scan_points, dtype=np.float32)
    points = points[np.argsort(points[:, 1])]
    ys = points[:, 1]
    xs = points[:, 0]
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    if len(scan_points) == 1 or abs(y_max - y_min) < 1e-6:
        x_const = float(xs[0])
        y_targets = np.linspace(max(0.0, y_min), min(float(height - 1), y_max + 1.0), sample_count, dtype=np.float32)
        fit_points = [(int(np.clip(round(x_const), 0, width - 1)), int(np.clip(round(y), 0, height - 1))) for y in y_targets]
        return fit_points
    slope, intercept = np.polyfit(ys, xs, deg=1)
    y_targets = np.linspace(y_min, y_max, sample_count, dtype=np.float32)
    x_targets = slope * y_targets + intercept
    fit_points = []
    for x_value, y_value in zip(x_targets, y_targets):
        x_int = int(np.clip(round(float(x_value)), 0, width - 1))
        y_int = int(np.clip(round(float(y_value)), 0, height - 1))
        fit_points.append((x_int, y_int))
    fit_points.sort(key=lambda point: point[1])
    return fit_points


def fit_curve_points(
    scan_points: Sequence[Tuple[int, int]],
    sample_count: int,
    width: int,
    height: int,
    fit_mode: int,
    fit_outlier_px: int,
) -> List[Tuple[int, int]]:
    if len(scan_points) == 0:
        return []
    if fit_mode == 0:
        return fit_straight_line_points(scan_points, sample_count=sample_count, width=width, height=height)
    if fit_mode == 1:
        points = resample_points_by_y(scan_points, num_points=sample_count)
        clipped = [
            (int(np.clip(x_value, 0, width - 1)), int(np.clip(y_value, 0, height - 1)))
            for x_value, y_value in points
        ]
        clipped.sort(key=lambda point: point[1])
        return clipped
    merged = deduplicate_by_y(scan_points)
    if len(merged) < 3:
        points = resample_points_by_y(scan_points, num_points=sample_count)
        points.sort(key=lambda point: point[1])
        return points
    ys = merged[:, 1]
    xs = merged[:, 0]
    degree = min(2, len(merged) - 1)
    poly = robust_polyfit_by_y(ys, xs, degree=degree, fit_outlier_px=fit_outlier_px, max_iter=3)
    y_targets = np.linspace(float(np.min(ys)), float(np.max(ys)), sample_count, dtype=np.float32)
    x_targets = poly(y_targets).astype(np.float32)
    fit_points: List[Tuple[int, int]] = []
    for x_value, y_value in zip(x_targets, y_targets):
        x_int = int(np.clip(round(float(x_value)), 0, width - 1))
        y_int = int(np.clip(round(float(y_value)), 0, height - 1))
        fit_points.append((x_int, y_int))
    fit_points.sort(key=lambda point: point[1])
    return fit_points


def deduplicate_by_y(points: Sequence[Tuple[int, int]]) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    array = np.asarray(points, dtype=np.float32)
    order = np.argsort(array[:, 1])
    array = array[order]
    y_rounded = np.round(array[:, 1], 3)
    merged: List[List[float]] = []
    start = 0
    for index in range(1, len(array) + 1):
        group_end = index == len(array) or y_rounded[index] != y_rounded[start]
        if not group_end:
            continue
        group = array[start:index]
        merged.append([float(np.mean(group[:, 0])), float(np.mean(group[:, 1]))])
        start = index
    return np.asarray(merged, dtype=np.float32)


def resample_points_by_y(points: Sequence[Tuple[int, int]], num_points: int) -> List[Tuple[int, int]]:
    if len(points) == 0:
        return []
    merged = deduplicate_by_y(points)
    if len(merged) == 1:
        x_value = int(round(float(merged[0, 0])))
        y_value = int(round(float(merged[0, 1])))
        return [(x_value, y_value) for _ in range(num_points)]
    ys = merged[:, 1]
    xs = merged[:, 0]
    y_targets = np.linspace(float(np.min(ys)), float(np.max(ys)), num_points, dtype=np.float32)
    x_targets = np.interp(y_targets, ys, xs).astype(np.float32)
    sampled = [(int(round(float(x_value))), int(round(float(y_value)))) for x_value, y_value in zip(x_targets, y_targets)]
    sampled.sort(key=lambda point: point[1])
    return sampled


def compute_manual_edit_count(
    auto_model_points: Sequence[Tuple[int, int]],
    manual_model_points: Sequence[Tuple[int, int]],
) -> int:
    auto_points_list = [(int(x_value), int(y_value)) for x_value, y_value in auto_model_points]
    manual_points_list = [(int(x_value), int(y_value)) for x_value, y_value in manual_model_points]
    overlap_len = min(len(auto_points_list), len(manual_points_list))
    edit_count = abs(len(auto_points_list) - len(manual_points_list))
    edit_count += sum(
        1
        for index in range(overlap_len)
        if auto_points_list[index][0] != manual_points_list[index][0]
        or auto_points_list[index][1] != manual_points_list[index][1]
    )
    return int(edit_count)


def draw_hud_panel(
    view: np.ndarray,
    rows: Sequence[Tuple[str, Tuple[int, int, int]]],
    origin: Tuple[int, int] = (8, 8),
) -> None:
    if len(rows) == 0:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 1
    line_height = 22
    text_widths = [cv2.getTextSize(text, font, scale, thickness)[0][0] for text, _ in rows]
    panel_width = int(min(view.shape[1] - 16, max(text_widths) + 24))
    panel_height = int(line_height * len(rows) + 16)
    x0, y0 = origin
    x1 = max(x0 + 10, x0 + panel_width)
    y1 = max(y0 + 10, y0 + panel_height)
    x1 = min(x1, view.shape[1] - 4)
    y1 = min(y1, view.shape[0] - 4)
    layer = view.copy()
    cv2.rectangle(layer, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(layer, 0.52, view, 0.48, 0.0, dst=view)
    for line_index, (text, color) in enumerate(rows):
        y_text = y0 + 24 + line_index * line_height
        cv2.putText(view, text, (x0 + 11, y_text), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(view, text, (x0 + 10, y_text), font, scale, color, 1, cv2.LINE_AA)


def draw_visualization(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    scan_points: Sequence[Tuple[int, int]],
    fit_points: Sequence[Tuple[int, int]],
    auto_model_points: Sequence[Tuple[int, int]],
    manual_model_points: Sequence[Tuple[int, int]],
    image_name: str,
    index: int,
    total: int,
    config: Dict[str, int],
    output_path: Path,
    manual_sample_points: Sequence[Tuple[int, int]],
    sample_hsv_count: int,
    cursor_hsv: Optional[Tuple[int, int, int]],
    cursor_xy: Optional[Tuple[int, int]],
    edit_mode: bool,
    drag_index: int,
    show_help: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    image_view = image_bgr.copy()
    overlay = image_bgr.copy()
    mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    color_mask = np.zeros_like(overlay)
    color_mask[:, :, 1] = mask
    overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.35, 0.0)
    roi_y = int(np.clip(round(image_bgr.shape[0] * config["roi_y_percent"] / 100.0), 0, image_bgr.shape[0] - 1))
    if config["roi_enable"] == 1:
        for view in (image_view, overlay, mask_view):
            cv2.line(view, (0, roi_y), (view.shape[1] - 1, roi_y), (255, 160, 0), 1, cv2.LINE_AA)
    for x_value, y_value in scan_points:
        cv2.circle(overlay, (x_value, y_value), 2, (255, 0, 0), -1, cv2.LINE_AA)
    if len(fit_points) >= 2:
        fit_array = np.asarray(fit_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [fit_array], False, (0, 0, 0), 3, cv2.LINE_AA)
    if len(auto_model_points) >= 2:
        auto_array = np.asarray(auto_model_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [auto_array], False, (0, 255, 255), 1, cv2.LINE_AA)
    for x_value, y_value in auto_model_points:
        cv2.circle(overlay, (x_value, y_value), 3, (0, 255, 255), 1, cv2.LINE_AA)
    if len(manual_model_points) >= 2:
        manual_array = np.asarray(manual_model_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [manual_array], False, (0, 80, 255), 2, cv2.LINE_AA)
    for point_index, (x_value, y_value) in enumerate(manual_model_points, start=1):
        is_active = point_index - 1 == int(drag_index)
        if is_active:
            cv2.circle(overlay, (x_value, y_value), 10, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(overlay, (x_value, y_value), 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(point_index),
            (x_value + 5, y_value - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    draw_sample_points(image_view, manual_sample_points)
    draw_sample_points(overlay, manual_sample_points)
    if cursor_xy is not None:
        marker_x = int(np.clip(cursor_xy[0], 0, image_bgr.shape[1] - 1))
        marker_y = int(np.clip(cursor_xy[1], 0, image_bgr.shape[0] - 1))
        cv2.drawMarker(overlay, (marker_x, marker_y), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    cursor_text = "cursor=NA"
    if cursor_hsv is not None:
        cursor_text = f"cursor=H{cursor_hsv[0]} S{cursor_hsv[1]} V{cursor_hsv[2]}"
    if cursor_xy is not None:
        cursor_text = f"{cursor_text} xy=({cursor_xy[0]},{cursor_xy[1]})"
    fit_mode_text = {0: "line", 1: "curve_interp", 2: "curve_poly2"}.get(int(config["fit_mode"]), "unknown")
    edit_text = "EDIT ON" if edit_mode else "EDIT OFF"
    manual_edit_count = compute_manual_edit_count(auto_model_points, manual_model_points)
    status_color = (60, 220, 120) if edit_mode else (0, 210, 255)
    hud_rows: List[Tuple[str, Tuple[int, int, int]]] = [
        (f"[{index + 1}/{total}] {image_name}", (255, 255, 255)),
        (f"{edit_text}  fit={fit_mode_text}  edits={manual_edit_count}  active={max(0, drag_index) + 1 if drag_index >= 0 else '-'}", status_color),
        (f"scan={len(scan_points)} fit_pts={len(fit_points)} model={len(manual_model_points)}  roi={config['roi_y_percent']}% dx={config['max_dx_per_step']}", (255, 255, 255)),
        (f"smooth={config['smooth_window']} scan_out={config['scan_outlier_dx']} fit_out={config['fit_outlier_px']}", (255, 255, 255)),
        (f"HSV H[{config['h_min']},{config['h_max']}] S[{config['s_min']},{config['s_max']}] V[{config['v_min']},{config['v_max']}]", (255, 255, 255)),
        (f"samples={len(manual_sample_points)} hsv_px={sample_hsv_count} r={config['sample_radius']} {cursor_text}", (255, 255, 255)),
    ]
    if show_help:
        hud_rows.extend(
            [
                ("mode1: LMB/RMB HSV sample  | mode2: drag point / RMB reset point", (180, 220, 255)),
                ("keys: e edit  r reset  u undo  v fit_mode  m auto_hsv  x clear_sample", (180, 220, 255)),
                ("keys: j save  k save+next  a/f prev  d next  s save_cfg  l load_cfg  h help  q quit", (180, 220, 255)),
                (f"output: {output_path}", (190, 190, 190)),
            ]
        )
    else:
        hud_rows.append(("press h to show key help", (180, 220, 255)))
    for view in (image_view, overlay, mask_view):
        draw_hud_panel(view, hud_rows, origin=(8, 8))
    return image_view, mask_view, overlay


def build_label_payload(
    image_path: Path,
    image_bgr: np.ndarray,
    config: Dict[str, int],
    scan_points: Sequence[Tuple[int, int]],
    fit_points: Sequence[Tuple[int, int]],
    auto_model_points: Sequence[Tuple[int, int]],
    manual_model_points: Sequence[Tuple[int, int]],
    manual_sample_points: Sequence[Tuple[int, int]],
    manual_sample_hsv: np.ndarray,
) -> Dict:
    height, width = image_bgr.shape[:2]
    auto_points_list = [(int(x_value), int(y_value)) for x_value, y_value in auto_model_points]
    manual_points_list = [(int(x_value), int(y_value)) for x_value, y_value in manual_model_points]
    edit_count = compute_manual_edit_count(auto_points_list, manual_points_list)
    payload = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "image_size": {"height": int(height), "width": int(width)},
        "hsv_range": {
            "h_min": int(config["h_min"]),
            "h_max": int(config["h_max"]),
            "s_min": int(config["s_min"]),
            "s_max": int(config["s_max"]),
            "v_min": int(config["v_min"]),
            "v_max": int(config["v_max"]),
        },
        "params": {
            "blur": int(config["blur"]),
            "kernel_open": int(config["kernel_open"]),
            "kernel_close": int(config["kernel_close"]),
            "roi_enable": int(config["roi_enable"]),
            "roi_y_percent": int(config["roi_y_percent"]),
            "cc_min_area": int(config["cc_min_area"]),
            "scan_step": int(config["scan_step"]),
            "min_pixels_per_row": int(config["min_pixels_per_row"]),
            "smooth_window": int(config["smooth_window"]),
            "scan_outlier_dx": int(config["scan_outlier_dx"]),
            "seed_band_rows": int(config["seed_band_rows"]),
            "max_dx_per_step": int(config["max_dx_per_step"]),
            "fit_mode": int(config["fit_mode"]),
            "fit_outlier_px": int(config["fit_outlier_px"]),
            "fit_num_samples": int(config["fit_num_samples"]),
            "model_num_points": int(config["model_num_points"]),
            "sample_radius": int(config["sample_radius"]),
            "auto_margin_h": int(config["auto_margin_h"]),
            "auto_margin_s": int(config["auto_margin_s"]),
            "auto_margin_v": int(config["auto_margin_v"]),
        },
        "scan_points": [[int(x_value), int(y_value)] for x_value, y_value in scan_points],
        "fit_points": [[int(x_value), int(y_value)] for x_value, y_value in fit_points],
        "curve_points": [[int(x_value), int(y_value)] for x_value, y_value in fit_points],
        "sample_points": [[x_value, y_value] for x_value, y_value in manual_points_list],
        "points_img": [[x_value, y_value] for x_value, y_value in manual_points_list],
        "auto_points_img": [[x_value, y_value] for x_value, y_value in auto_points_list],
        "manual_points_img": [[x_value, y_value] for x_value, y_value in manual_points_list],
        "manual_edit_count": int(edit_count),
        "manual_hsv_sample_points": [[int(x_value), int(y_value)] for x_value, y_value in manual_sample_points],
        "manual_hsv_sample_pixel_count": int(manual_sample_hsv.shape[0]) if manual_sample_hsv.size > 0 else 0,
    }
    if manual_sample_hsv.size > 0:
        payload["manual_hsv_summary"] = {
            "min": [int(v) for v in np.min(manual_sample_hsv, axis=0).tolist()],
            "max": [int(v) for v in np.max(manual_sample_hsv, axis=0).tolist()],
            "mean": [float(v) for v in np.mean(manual_sample_hsv, axis=0).tolist()],
        }
    return payload


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def save_config(path: Path, config: Dict[str, int]) -> None:
    save_json(path, config)


def load_config(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    merged = dict(DEFAULT_CONFIG)
    for key, value in data.items():
        if key in merged:
            merged[key] = int(value)
    return merged


def build_windows() -> None:
    cv2.namedWindow(WIN_CONTROLS, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_IMAGE, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_MASK, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_OVERLAY, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(WIN_CONTROLS, 460, 920)
        cv2.moveWindow(WIN_CONTROLS, 20, 20)
        cv2.resizeWindow(WIN_IMAGE, 960, 540)
        cv2.moveWindow(WIN_IMAGE, 500, 20)
        cv2.resizeWindow(WIN_OVERLAY, 960, 540)
        cv2.moveWindow(WIN_OVERLAY, 500, 590)
        cv2.resizeWindow(WIN_MASK, 520, 320)
        cv2.moveWindow(WIN_MASK, 1480, 20)
    except cv2.error:
        pass


def create_trackbars(initial_config: Dict[str, int]) -> None:
    for trackbar_name, key in TRACKBAR_TO_KEY.items():
        initial_value = int(np.clip(initial_config.get(key, DEFAULT_CONFIG[key]), 0, TRACKBAR_MAX[trackbar_name]))
        cv2.createTrackbar(trackbar_name, WIN_CONTROLS, initial_value, TRACKBAR_MAX[trackbar_name], lambda _: None)
    set_trackbars_from_config(initial_config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Black-line HSV annotation with auto-point extraction, curve fitting and manual-point editing.")
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory containing images.")
    parser.add_argument("--label-dir", type=Path, required=True, help="Directory to save per-image labels.")
    parser.add_argument("--config", type=Path, default=None, help="Path to HSV/processing config json.")
    parser.add_argument("--start-index", type=int, default=0, help="Start image index.")
    parser.add_argument("--unlabeled-only", action="store_true", help="Only iterate images that do not have saved labels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image_dir.exists():
        raise FileNotFoundError(f"image dir not found: {args.image_dir}")
    args.label_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(args.image_dir)
    if args.unlabeled_only:
        image_paths = [path for path in image_paths if not (args.label_dir / f"{path.stem}.json").exists()]
    if not image_paths:
        raise RuntimeError(f"no images to annotate in: {args.image_dir}")
    config_path = args.config or (args.label_dir / "black_hsv_config.json")
    initial_config = dict(DEFAULT_CONFIG)
    if config_path.exists():
        initial_config = load_config(config_path)
    build_windows()
    create_trackbars(initial_config)
    runtime_state = {
        "current_hsv": None,
        "sample_points": [],
        "sample_hsv_values": np.zeros((0, 3), dtype=np.uint8),
        "auto_model_points": [],
        "manual_points": [],
        "manual_history": [],
        "manual_dirty": False,
        "edit_mode": False,
        "drag_index": -1,
        "cursor_hsv": None,
        "cursor_xy": None,
        "show_help": True,
        "current_image_name": None,
    }
    cv2.setMouseCallback(WIN_IMAGE, on_mouse_collect_samples, runtime_state)
    cv2.setMouseCallback(WIN_OVERLAY, on_mouse_collect_samples, runtime_state)
    index = int(np.clip(args.start_index, 0, max(0, len(image_paths) - 1)))
    while True:
        image_path = image_paths[index]
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            index = min(index + 1, len(image_paths) - 1)
            continue
        hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        if runtime_state["current_image_name"] != image_path.name:
            runtime_state["sample_points"] = []
            runtime_state["sample_hsv_values"] = np.zeros((0, 3), dtype=np.uint8)
            runtime_state["auto_model_points"] = []
            runtime_state["manual_points"] = []
            runtime_state["manual_history"] = []
            runtime_state["manual_dirty"] = False
            runtime_state["drag_index"] = -1
            runtime_state["cursor_hsv"] = None
            runtime_state["cursor_xy"] = None
            runtime_state["current_image_name"] = image_path.name
        runtime_state["current_hsv"] = hsv_image
        config = get_config_from_trackbars()
        mask, _ = build_mask(image_bgr, config)
        raw_scan_points = extract_scan_points(
            mask,
            scan_step=config["scan_step"],
            min_pixels_per_row=config["min_pixels_per_row"],
            seed_band_rows=config["seed_band_rows"],
            max_dx_per_step=config["max_dx_per_step"],
        )
        scan_points = smooth_scan_points(
            raw_scan_points,
            smooth_window=config["smooth_window"],
            scan_outlier_dx=config["scan_outlier_dx"],
            width=image_bgr.shape[1],
            height=image_bgr.shape[0],
        )
        fit_points = fit_curve_points(
            scan_points,
            sample_count=config["fit_num_samples"],
            width=image_bgr.shape[1],
            height=image_bgr.shape[0],
            fit_mode=config["fit_mode"],
            fit_outlier_px=config["fit_outlier_px"],
        )
        auto_model_points = resample_points_by_y(fit_points if fit_points else scan_points, num_points=config["model_num_points"])
        runtime_state["auto_model_points"] = list(auto_model_points)
        if (not runtime_state["manual_dirty"]) or len(runtime_state["manual_points"]) != len(auto_model_points):
            runtime_state["manual_points"] = list(auto_model_points)
            runtime_state["manual_history"] = []
        model_points = runtime_state["manual_points"]
        label_path = args.label_dir / f"{image_path.stem}.json"
        image_view, mask_view, overlay_view = draw_visualization(
            image_bgr=image_bgr,
            mask=mask,
            scan_points=scan_points,
            fit_points=fit_points,
            auto_model_points=auto_model_points,
            manual_model_points=model_points,
            image_name=image_path.name,
            index=index,
            total=len(image_paths),
            config=config,
            output_path=label_path,
            manual_sample_points=runtime_state["sample_points"],
            sample_hsv_count=int(runtime_state["sample_hsv_values"].shape[0]),
            cursor_hsv=runtime_state["cursor_hsv"],
            cursor_xy=runtime_state["cursor_xy"],
            edit_mode=bool(runtime_state["edit_mode"]),
            drag_index=int(runtime_state["drag_index"]),
            show_help=bool(runtime_state["show_help"]),
        )
        cv2.imshow(WIN_IMAGE, image_view)
        cv2.imshow(WIN_MASK, mask_view)
        cv2.imshow(WIN_OVERLAY, overlay_view)
        key = cv2.waitKey(25) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s"):
            save_config(config_path, config)
            print(f"[OK] saved config: {config_path}")
        elif key == ord("l"):
            if config_path.exists():
                loaded = load_config(config_path)
                set_trackbars_from_config(loaded)
                print(f"[OK] loaded config: {config_path}")
            else:
                print(f"[WARN] config not found: {config_path}")
        elif key == ord("j"):
            payload = build_label_payload(
                image_path,
                image_bgr,
                config,
                scan_points,
                fit_points,
                auto_model_points,
                model_points,
                manual_sample_points=runtime_state["sample_points"],
                manual_sample_hsv=runtime_state["sample_hsv_values"],
            )
            save_json(label_path, payload)
            print(f"[OK] saved label: {label_path}")
        elif key == ord("k"):
            payload = build_label_payload(
                image_path,
                image_bgr,
                config,
                scan_points,
                fit_points,
                auto_model_points,
                model_points,
                manual_sample_points=runtime_state["sample_points"],
                manual_sample_hsv=runtime_state["sample_hsv_values"],
            )
            save_json(label_path, payload)
            print(f"[OK] saved label: {label_path}")
            index = min(index + 1, len(image_paths) - 1)
            runtime_state["manual_dirty"] = False
            runtime_state["manual_history"] = []
        elif key == ord("m"):
            if runtime_state["sample_hsv_values"].size == 0:
                print("[WARN] no sampled hsv pixels, use mouse left-click first")
            else:
                auto_result = auto_hsv_from_samples(runtime_state["sample_hsv_values"], config)
                if auto_result is not None:
                    set_trackbars_from_config(auto_result)
                    print(
                        "[OK] auto hsv -> "
                        f"H[{auto_result['h_min']},{auto_result['h_max']}] "
                        f"S[{auto_result['s_min']},{auto_result['s_max']}] "
                        f"V[{auto_result['v_min']},{auto_result['v_max']}]"
                    )
        elif key == ord("x"):
            runtime_state["sample_points"] = []
            runtime_state["sample_hsv_values"] = np.zeros((0, 3), dtype=np.uint8)
            runtime_state["cursor_hsv"] = None
            runtime_state["cursor_xy"] = None
            print("[OK] cleared sampled points and hsv pixels")
        elif key == ord("e"):
            runtime_state["edit_mode"] = not bool(runtime_state["edit_mode"])
            runtime_state["drag_index"] = -1
            print(f"[OK] edit mode: {'ON' if runtime_state['edit_mode'] else 'OFF'}")
        elif key == ord("r"):
            push_manual_history(runtime_state)
            runtime_state["manual_points"] = list(runtime_state["auto_model_points"])
            runtime_state["manual_dirty"] = False
            runtime_state["drag_index"] = -1
            print("[OK] reset manual points to auto points")
        elif key == ord("u"):
            history = runtime_state.get("manual_history", [])
            if history:
                runtime_state["manual_points"] = history.pop()
                runtime_state["drag_index"] = -1
                runtime_state["manual_dirty"] = runtime_state["manual_points"] != runtime_state["auto_model_points"]
                print("[OK] undo manual edit")
            else:
                print("[WARN] no manual edit history")
        elif key == ord("v"):
            current_mode = int(config["fit_mode"])
            next_mode = (current_mode + 1) % 3
            cv2.setTrackbarPos("Fit mode", WIN_CONTROLS, next_mode)
            mode_text = {0: "line", 1: "curve_interp", 2: "curve_poly2"}[next_mode]
            print(f"[OK] fit mode -> {next_mode} ({mode_text})")
        elif key == ord("h"):
            runtime_state["show_help"] = not bool(runtime_state["show_help"])
            print(f"[OK] show help: {'ON' if runtime_state['show_help'] else 'OFF'}")
        elif key in (ord("d"), 83):
            index = min(index + 1, len(image_paths) - 1)
        elif key in (ord("a"), ord("f"), 81):
            index = max(index - 1, 0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
