from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np


@dataclass
class PostprocessConfig:
    threshold: float = 0.35
    num_points: int = 15
    min_component_area: int = 16
    close_kernel: int = 3
    min_path_confidence: float = 0.50
    min_component_mean: float = 0.36
    min_component_peak: float = 0.50
    min_skeleton_points: int = 10
    min_vertical_span_ratio: float = 0.10
    min_bottom_y_ratio: float = 0.55


@dataclass
class PathExtractionResult:
    points_norm: np.ndarray
    mask: np.ndarray
    skeleton: np.ndarray
    confidence: float
    valid: bool
    component_area: int
    component_mean: float
    component_peak: float
    skeleton_points: int
    vertical_span_ratio: float
    bottom_y_ratio: float


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _ensure_odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def mask_from_prob_map(prob_map: np.ndarray, threshold: float, close_kernel: int = 3) -> np.ndarray:
    mask = (prob_map >= threshold).astype(np.uint8) * 255
    kernel_size = _ensure_odd(close_kernel)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def keep_strongest_component(mask: np.ndarray, prob_map: np.ndarray, min_component_area: int = 16) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    best_index = 0
    best_score = -1.0
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        score = float(prob_map[labels == label].sum())
        if score > best_score:
            best_score = score
            best_index = label
    if best_index == 0:
        return mask
    out = np.zeros_like(mask)
    out[labels == best_index] = 255
    return out


def component_stats(mask: np.ndarray, prob_map: np.ndarray) -> Dict[str, float]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {
            "area": 0.0,
            "mean_prob": 0.0,
            "peak_prob": 0.0,
            "bottom_y_ratio": 0.0,
            "vertical_span_ratio": 0.0,
        }
    probs = prob_map[ys, xs]
    height, _ = prob_map.shape
    y_min = float(ys.min())
    y_max = float(ys.max())
    return {
        "area": float(len(xs)),
        "mean_prob": float(probs.mean()),
        "peak_prob": float(probs.max()),
        "bottom_y_ratio": float(y_max / max(height - 1, 1)),
        "vertical_span_ratio": float((y_max - y_min + 1.0) / max(height, 1)),
    }


def skeletonize(binary_mask: np.ndarray) -> np.ndarray:
    mask = (binary_mask > 0).astype(np.uint8) * 255
    skeleton = np.zeros_like(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(mask, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(mask, opened)
        skeleton = cv2.bitwise_or(skeleton, temp)
        mask = eroded
        if cv2.countNonZero(mask) == 0:
            break
    return skeleton


def _neighbors(point: Tuple[int, int], point_set: set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    x, y = point
    found: List[Tuple[int, int]] = []
    for ny in range(y - 1, y + 2):
        for nx in range(x - 1, x + 2):
            if nx == x and ny == y:
                continue
            candidate = (nx, ny)
            if candidate in point_set:
                found.append(candidate)
    return found


def _build_neighbor_map(points: Iterable[Tuple[int, int]]) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    point_list = list(points)
    point_set = set(point_list)
    return {point: _neighbors(point, point_set) for point in point_list}


def _choose_start(neighbor_map: Dict[Tuple[int, int], List[Tuple[int, int]]]) -> Tuple[int, int]:
    endpoints = [point for point, neighbors in neighbor_map.items() if len(neighbors) <= 1]
    if endpoints:
        return max(endpoints, key=lambda point: (point[1], -point[0]))
    return max(neighbor_map.keys(), key=lambda point: (point[1], -point[0]))


def order_skeleton_points(skeleton: np.ndarray) -> List[Tuple[float, float]]:
    ys, xs = np.where(skeleton > 0)
    if len(xs) == 0:
        return []
    points = list(zip(xs.tolist(), ys.tolist()))
    neighbor_map = _build_neighbor_map(points)
    start = _choose_start(neighbor_map)
    ordered: List[Tuple[int, int]] = [start]
    visited = {start}
    previous: Tuple[int, int] | None = None
    current = start

    while True:
        candidates = [point for point in neighbor_map[current] if point not in visited]
        if not candidates:
            break
        if previous is None:
            next_point = min(candidates, key=lambda point: (point[1], abs(point[0] - current[0])))
        else:
            prev_vec = np.array([current[0] - previous[0], current[1] - previous[1]], dtype=np.float32)

            def _score(candidate: Tuple[int, int]) -> Tuple[float, float, float]:
                cand_vec = np.array([candidate[0] - current[0], candidate[1] - current[1]], dtype=np.float32)
                norm = float(np.linalg.norm(prev_vec) * np.linalg.norm(cand_vec))
                alignment = float(np.dot(prev_vec, cand_vec) / norm) if norm > 1e-6 else -1.0
                upward = float(candidate[1] - current[1])
                distance = float(np.linalg.norm(cand_vec))
                return (-alignment, upward, distance)

            next_point = min(candidates, key=_score)
        ordered.append(next_point)
        visited.add(next_point)
        previous = current
        current = next_point

    if len(ordered) < len(points):
        leftovers = [point for point in points if point not in visited]
        leftovers = sorted(leftovers, key=lambda point: (-point[1], point[0]))
        ordered.extend(leftovers)
    return [(float(x), float(y)) for x, y in ordered]


def sample_polyline_by_arclength(polyline: List[Tuple[float, float]], num_points: int) -> np.ndarray:
    if not polyline:
        return np.zeros((num_points, 2), dtype=np.float32)
    points = np.asarray(polyline, dtype=np.float32)
    if len(points) == 1:
        return np.repeat(points, num_points, axis=0)
    seg_lengths = np.linalg.norm(points[1:] - points[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-6:
        return np.repeat(points[:1], num_points, axis=0)
    targets = np.linspace(0.0, total, num_points)
    sampled = np.zeros((num_points, 2), dtype=np.float32)
    for index, target in enumerate(targets):
        right = int(np.searchsorted(cumulative, target, side="right"))
        right = min(max(1, right), len(points) - 1)
        left = right - 1
        span = float(cumulative[right] - cumulative[left])
        ratio = 0.0 if span <= 1e-6 else float((target - cumulative[left]) / span)
        sampled[index] = points[left] + ratio * (points[right] - points[left])
    return sampled


def extract_seqline_from_prob_map(prob_map: np.ndarray, config: PostprocessConfig) -> PathExtractionResult:
    mask = mask_from_prob_map(prob_map, threshold=config.threshold, close_kernel=config.close_kernel)
    mask = keep_strongest_component(mask, prob_map, min_component_area=config.min_component_area)
    skeleton = skeletonize(mask)
    ordered = order_skeleton_points(skeleton)

    if len(ordered) < 2:
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            fallback = sorted(zip(xs.tolist(), ys.tolist()), key=lambda point: (-point[1], point[0]))
            ordered = [(float(x), float(y)) for x, y in fallback]

    sampled = sample_polyline_by_arclength(ordered, config.num_points)
    height, width = prob_map.shape
    normalized = sampled.copy()
    normalized[:, 0] /= max(width - 1, 1)
    normalized[:, 1] /= max(height - 1, 1)
    normalized = np.clip(normalized, 0.0, 1.0)
    stats = component_stats(mask, prob_map)
    skeleton_points = int(cv2.countNonZero(skeleton))
    length_score = float(np.clip(skeleton_points / max(height * 0.18, 1.0), 0.0, 1.0))
    vertical_score = float(np.clip(stats["vertical_span_ratio"] / 0.30, 0.0, 1.0))
    bottom_score = float(np.clip((stats["bottom_y_ratio"] - 0.40) / 0.50, 0.0, 1.0))
    confidence = (
        0.35 * stats["mean_prob"]
        + 0.25 * stats["peak_prob"]
        + 0.20 * length_score
        + 0.10 * vertical_score
        + 0.10 * bottom_score
    )
    valid = (
        stats["area"] >= config.min_component_area
        and stats["mean_prob"] >= config.min_component_mean
        and stats["peak_prob"] >= config.min_component_peak
        and skeleton_points >= config.min_skeleton_points
        and stats["vertical_span_ratio"] >= config.min_vertical_span_ratio
        and stats["bottom_y_ratio"] >= config.min_bottom_y_ratio
        and confidence >= config.min_path_confidence
    )
    return PathExtractionResult(
        points_norm=normalized,
        mask=mask,
        skeleton=skeleton,
        confidence=float(confidence),
        valid=bool(valid),
        component_area=int(stats["area"]),
        component_mean=float(stats["mean_prob"]),
        component_peak=float(stats["peak_prob"]),
        skeleton_points=skeleton_points,
        vertical_span_ratio=float(stats["vertical_span_ratio"]),
        bottom_y_ratio=float(stats["bottom_y_ratio"]),
    )


def sample_points_from_prob_map(prob_map: np.ndarray, config: PostprocessConfig) -> Tuple[np.ndarray, np.ndarray]:
    result = extract_seqline_from_prob_map(prob_map, config)
    return result.points_norm, result.mask
