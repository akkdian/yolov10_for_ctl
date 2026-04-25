import argparse
import json
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageTk

Point = Tuple[float, float]


@dataclass
class ProgressReport:
    image_count: int
    label_count: int
    complete_count: int
    partial_count: int
    missing_count: int
    num_points: int
    first_incomplete_indices: List[int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "image_count": self.image_count,
            "label_count": self.label_count,
            "complete_count": self.complete_count,
            "partial_count": self.partial_count,
            "missing_count": self.missing_count,
            "num_points": self.num_points,
            "first_incomplete_indices": self.first_incomplete_indices,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annotate D:\\dachuang\\test_8\\4.15 images with exactly 5 ordered points per image."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(r"D:\dachuang\test_8\4.15"),
        help="Folder containing `images` and `labels`.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=5,
        help="Required number of ordered points per image.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="1-based image index to open first. 0 means jump to the first incomplete sample.",
    )
    parser.add_argument(
        "--canvas-width",
        type=int,
        default=1400,
        help="Initial canvas width.",
    )
    parser.add_argument(
        "--canvas-height",
        type=int,
        default=860,
        help="Initial canvas height.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Only scan the dataset and write an annotation progress report, then exit.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def extract_points(payload: Dict[str, object]) -> List[Point]:
    raw_points = payload.get("points", [])
    if not isinstance(raw_points, list):
        return []
    points: List[Point] = []
    for item in raw_points:
        if not isinstance(item, dict):
            continue
        x = item.get("x")
        y = item.get("y")
        if x is None or y is None:
            continue
        points.append((float(x), float(y)))
    return points


def points_to_payload(points: Sequence[Point]) -> Dict[str, object]:
    return {
        "points": [{"x": round(float(x), 3), "y": round(float(y), 3)} for x, y in points]
    }


def list_images(images_dir: Path) -> List[Path]:
    return sorted([path for path in images_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}], key=lambda p: p.name)


def label_stem_for_index(index_0based: int, width: int) -> str:
    return f"{index_0based + 1:0{width}d}"


def scan_progress(source_dir: Path, num_points: int) -> Tuple[ProgressReport, Dict[int, int]]:
    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"
    image_paths = list_images(images_dir)
    label_counts: Dict[int, int] = {}
    label_count = 0
    width = max(4, len(str(max(len(image_paths), 1))))

    for index in range(len(image_paths)):
        stem = label_stem_for_index(index, width)
        label_path = labels_dir / f"{stem}.json"
        if not label_path.exists():
            label_counts[index] = 0
            continue
        label_count += 1
        try:
            label_counts[index] = len(extract_points(load_json(label_path)))
        except Exception:
            label_counts[index] = 0

    complete = [index for index, count in label_counts.items() if count == num_points]
    partial = [index for index, count in label_counts.items() if 0 < count < num_points]
    missing = [index for index, count in label_counts.items() if count == 0]
    report = ProgressReport(
        image_count=len(image_paths),
        label_count=label_count,
        complete_count=len(complete),
        partial_count=len(partial),
        missing_count=len(missing),
        num_points=num_points,
        first_incomplete_indices=[index + 1 for index in partial[:20] + missing[:20] if index not in complete][:20],
    )
    return report, label_counts


class PointAnnotatorApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.source_dir = args.source_dir
        self.images_dir = self.source_dir / "images"
        self.labels_dir = self.source_dir / "labels"
        self.report_path = self.source_dir / "annotation_progress.json"
        self.num_points = args.num_points
        self.image_paths = list_images(self.images_dir)
        if not self.image_paths:
            raise RuntimeError(f"No images found in {self.images_dir}")

        self.stem_width = max(4, len(str(max(len(self.image_paths), 1))))
        self.progress_report, self.label_counts = scan_progress(self.source_dir, self.num_points)

        self.root = tk.Tk()
        self.root.title("4.15 五点标注工具")
        self.root.geometry(f"{max(1500, args.canvas_width + 280)}x{max(980, args.canvas_height + 140)}")

        self.current_index = self.resolve_start_index()
        self.current_points: List[Point] = []
        self.current_image: Optional[Image.Image] = None
        self.current_photo: Optional[ImageTk.PhotoImage] = None
        self.display_scale = 1.0
        self.fit_mode = True
        self.dragging_point_index: Optional[int] = None
        self.selected_point_index: Optional[int] = None
        self.history: List[List[Point]] = []
        self.dirty = False

        self.status_var = tk.StringVar(value="就绪")
        self.progress_var = tk.StringVar()
        self.current_var = tk.StringVar()
        self.point_summary_var = tk.StringVar()
        self.zoom_var = tk.StringVar()

        self.point_rows: List[tk.StringVar] = []

        self.build_ui()
        self.bind_shortcuts()
        self.load_current_sample(reset_zoom=True)
        self.root.after(150, self.fit_to_window)

    def resolve_start_index(self) -> int:
        if self.args.start_index > 0:
            index = self.args.start_index - 1
            return min(max(index, 0), len(self.image_paths) - 1)
        for index in range(len(self.image_paths)):
            if self.label_counts.get(index, 0) != self.num_points:
                return index
        return 0

    def build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="上一张 ←", command=self.prev_image).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="下一张 →", command=self.next_image).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="下一张未完成 N", command=self.next_incomplete).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="跳转 G", command=self.jump_to_index).pack(side=tk.LEFT, padx=3)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(toolbar, text="保存 Ctrl+S", command=self.save_current_label).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="保存并下一张 Space", command=self.save_and_next).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="复制上一张 V", command=self.copy_previous_points).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="撤销 U", command=self.undo).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="清空 C", command=self.clear_points).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="删除标签", command=self.delete_current_label).pack(side=tk.LEFT, padx=3)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(toolbar, text="适配 F", command=self.fit_to_window).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="100%", command=lambda: self.set_zoom(1.0, keep_fit=False)).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="放大 +", command=self.zoom_in).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="缩小 -", command=self.zoom_out).pack(side=tk.LEFT, padx=3)

        info_bar = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        info_bar.pack(fill=tk.X)
        ttk.Label(info_bar, textvariable=self.progress_var).pack(side=tk.LEFT)
        ttk.Label(info_bar, text="   ").pack(side=tk.LEFT)
        ttk.Label(info_bar, textvariable=self.current_var).pack(side=tk.LEFT)
        ttk.Label(info_bar, text="   ").pack(side=tk.LEFT)
        ttk.Label(info_bar, textvariable=self.zoom_var).pack(side=tk.LEFT)

        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.pack(fill=tk.BOTH, expand=True)

        canvas_frame = ttk.Frame(body)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(canvas_frame, bg="#111111", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.v_scroll = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.h_scroll = ttk.Scrollbar(self.root, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.h_scroll.pack(fill=tk.X, padx=8, pady=(0, 8))
        self.canvas.configure(xscrollcommand=self.h_scroll.set, yscrollcommand=self.v_scroll.set)

        side = ttk.Frame(body, width=280)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        side.pack_propagate(False)

        ttk.Label(side, text="当前状态", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor=tk.W, pady=(0, 6))
        ttk.Label(side, textvariable=self.point_summary_var, justify=tk.LEFT, wraplength=260).pack(anchor=tk.W)
        ttk.Label(side, text="点位坐标", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor=tk.W, pady=(12, 6))

        for _ in range(self.num_points):
            var = tk.StringVar(value="未标注")
            self.point_rows.append(var)
            ttk.Label(side, textvariable=var, justify=tk.LEFT).pack(anchor=tk.W)

        ttk.Label(side, text="快捷键", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor=tk.W, pady=(12, 6))
        shortcuts = [
            "左键：新增点 / 拖动点",
            "右键：删除最近的点",
            "Ctrl+S：保存",
            "Space：保存并下一张",
            "A / D：切换图片",
            "← / →：切换图片",
            "N：下一张未完成",
            "U：撤销",
            "V：复制上一张点位",
            "F：适配窗口",
            "+ / -：缩放",
            "G：跳转到指定序号",
        ]
        for text in shortcuts:
            ttk.Label(side, text=text, justify=tk.LEFT, wraplength=260).pack(anchor=tk.W)

        status_bar = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        status_bar.pack(fill=tk.X)
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)

        self.canvas.bind("<Button-1>", self.on_left_press)
        self.canvas.bind("<B1-Motion>", self.on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_release)
        self.canvas.bind("<Button-3>", self.on_right_click)

    def bind_shortcuts(self) -> None:
        self.root.bind("<Left>", lambda _event: self.prev_image())
        self.root.bind("<Right>", lambda _event: self.next_image())
        self.root.bind("<KeyPress-a>", lambda _event: self.prev_image())
        self.root.bind("<KeyPress-A>", lambda _event: self.prev_image())
        self.root.bind("<KeyPress-d>", lambda _event: self.next_image())
        self.root.bind("<KeyPress-D>", lambda _event: self.next_image())
        self.root.bind("<Control-s>", lambda _event: self.save_current_label())
        self.root.bind("<space>", lambda _event: self.save_and_next())
        self.root.bind("<KeyPress-n>", lambda _event: self.next_incomplete())
        self.root.bind("<KeyPress-u>", lambda _event: self.undo())
        self.root.bind("<BackSpace>", lambda _event: self.undo())
        self.root.bind("<Delete>", lambda _event: self.delete_current_label())
        self.root.bind("<KeyPress-c>", lambda _event: self.clear_points())
        self.root.bind("<KeyPress-v>", lambda _event: self.copy_previous_points())
        self.root.bind("<KeyPress-f>", lambda _event: self.fit_to_window())
        self.root.bind("<KeyPress-g>", lambda _event: self.jump_to_index())
        self.root.bind("<KeyPress-plus>", lambda _event: self.zoom_in())
        self.root.bind("<KeyPress-equal>", lambda _event: self.zoom_in())
        self.root.bind("<KeyPress-minus>", lambda _event: self.zoom_out())
        self.root.bind("<KeyPress-underscore>", lambda _event: self.zoom_out())

    def current_image_path(self) -> Path:
        return self.image_paths[self.current_index]

    def current_label_path(self) -> Path:
        stem = label_stem_for_index(self.current_index, self.stem_width)
        return self.labels_dir / f"{stem}.json"

    def load_current_sample(self, reset_zoom: bool = False) -> None:
        image_path = self.current_image_path()
        self.current_image = Image.open(image_path).convert("RGB")

        label_path = self.current_label_path()
        if label_path.exists():
            try:
                self.current_points = extract_points(load_json(label_path))
            except Exception as exc:
                self.current_points = []
                self.set_status(f"读取标签失败：{label_path.name} ({exc})")
        else:
            self.current_points = []

        self.selected_point_index = None
        self.dragging_point_index = None
        self.history = []
        self.dirty = False

        if reset_zoom:
            self.fit_mode = True
        self.render_current_image()
        self.update_sidebar()
        self.update_progress_text()

    def render_current_image(self) -> None:
        if self.current_image is None:
            return

        if self.fit_mode:
            self.display_scale = self.compute_fit_scale()

        width = max(1, int(round(self.current_image.width * self.display_scale)))
        height = max(1, int(round(self.current_image.height * self.display_scale)))
        display_image = self.current_image.resize((width, height), Image.Resampling.LANCZOS)
        self.current_photo = ImageTk.PhotoImage(display_image)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.current_photo)

        if len(self.current_points) >= 2:
            flat_points: List[float] = []
            for x, y in self.current_points:
                flat_points.extend([x * self.display_scale, y * self.display_scale])
            self.canvas.create_line(*flat_points, fill="#00ff7f", width=max(2, int(3 * self.display_scale)))

        radius = max(5, int(7 * self.display_scale))
        for index, (x, y) in enumerate(self.current_points):
            dx = x * self.display_scale
            dy = y * self.display_scale
            outline = "#ffd400" if index == self.selected_point_index else "#ff4d4f"
            self.canvas.create_oval(dx - radius, dy - radius, dx + radius, dy + radius, outline=outline, width=3)
            self.canvas.create_text(dx + radius + 12, dy - radius - 6, text=str(index + 1), fill="#fff275", anchor=tk.NW, font=("Arial", 12, "bold"))

        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.zoom_var.set(f"缩放：{self.display_scale * 100:.0f}%")

    def update_sidebar(self) -> None:
        image_path = self.current_image_path()
        label_path = self.current_label_path()
        point_count = len(self.current_points)
        state_text = "完整" if point_count == self.num_points else ("未开始" if point_count == 0 else "未完成")
        dirty_text = "，未保存修改" if self.dirty else ""
        self.current_var.set(
            f"当前：{self.current_index + 1}/{len(self.image_paths)} | {image_path.name} | {label_path.name}"
        )
        self.point_summary_var.set(
            f"点数：{point_count}/{self.num_points}\n状态：{state_text}{dirty_text}\n标签文件：{label_path}"
        )
        for index in range(self.num_points):
            if index < point_count:
                x, y = self.current_points[index]
                self.point_rows[index].set(f"{index + 1}. x={x:.1f}, y={y:.1f}")
            else:
                self.point_rows[index].set(f"{index + 1}. 未标注")

    def update_progress_text(self) -> None:
        report, _ = scan_progress(self.source_dir, self.num_points)
        self.progress_report = report
        self.progress_var.set(
            f"进度：完整 {report.complete_count} | 未完成 {report.partial_count} | 缺失 {report.missing_count} | 总图 {report.image_count}"
        )
        save_json(self.report_path, report.to_dict())

    def set_status(self, message: str) -> None:
        self.status_var.set(message)

    def compute_fit_scale(self) -> float:
        if self.current_image is None:
            return 1.0
        self.root.update_idletasks()
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        scale = min(canvas_width / self.current_image.width, canvas_height / self.current_image.height)
        return max(0.1, min(scale, 3.0))

    def set_zoom(self, scale: float, keep_fit: bool = False) -> None:
        self.fit_mode = keep_fit
        self.display_scale = max(0.1, min(scale, 6.0))
        self.render_current_image()

    def fit_to_window(self) -> None:
        self.fit_mode = True
        self.render_current_image()
        self.set_status("已适配到窗口大小")

    def zoom_in(self) -> None:
        base = self.compute_fit_scale() if self.fit_mode else self.display_scale
        self.set_zoom(base * 1.25, keep_fit=False)
        self.set_status("已放大")

    def zoom_out(self) -> None:
        base = self.compute_fit_scale() if self.fit_mode else self.display_scale
        self.set_zoom(base / 1.25, keep_fit=False)
        self.set_status("已缩小")

    def canvas_to_image(self, canvas_x: float, canvas_y: float) -> Point:
        x = self.canvas.canvasx(canvas_x) / self.display_scale
        y = self.canvas.canvasy(canvas_y) / self.display_scale
        if self.current_image is None:
            return (x, y)
        x = min(max(x, 0.0), float(self.current_image.width - 1))
        y = min(max(y, 0.0), float(self.current_image.height - 1))
        return (x, y)

    def nearest_point_index(self, point: Point, tolerance_px: float = 16.0) -> Optional[int]:
        tolerance = tolerance_px / max(self.display_scale, 1e-6)
        best_index: Optional[int] = None
        best_distance = tolerance
        px, py = point
        for index, (x, y) in enumerate(self.current_points):
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def push_history(self) -> None:
        self.history.append([(x, y) for x, y in self.current_points])
        if len(self.history) > 100:
            self.history = self.history[-100:]

    def mark_dirty(self) -> None:
        self.dirty = True
        self.update_sidebar()

    def on_left_press(self, event: tk.Event) -> None:
        point = self.canvas_to_image(event.x, event.y)
        nearest = self.nearest_point_index(point)
        if nearest is not None:
            self.push_history()
            self.dragging_point_index = nearest
            self.selected_point_index = nearest
            self.render_current_image()
            return
        if len(self.current_points) >= self.num_points:
            self.set_status(f"已达到 {self.num_points} 个点，可拖动或右键删除后再加")
            return
        self.push_history()
        self.current_points.append(point)
        self.selected_point_index = len(self.current_points) - 1
        self.mark_dirty()
        self.render_current_image()
        self.set_status(f"已添加第 {len(self.current_points)} 个点")

    def on_left_drag(self, event: tk.Event) -> None:
        if self.dragging_point_index is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        self.current_points[self.dragging_point_index] = point
        self.selected_point_index = self.dragging_point_index
        self.mark_dirty()
        self.render_current_image()

    def on_left_release(self, _event: tk.Event) -> None:
        if self.dragging_point_index is None:
            return
        self.set_status(f"已移动第 {self.dragging_point_index + 1} 个点")
        self.dragging_point_index = None
        self.update_sidebar()

    def on_right_click(self, event: tk.Event) -> None:
        point = self.canvas_to_image(event.x, event.y)
        nearest = self.nearest_point_index(point)
        if nearest is None:
            return
        self.push_history()
        self.current_points.pop(nearest)
        self.selected_point_index = None
        self.mark_dirty()
        self.render_current_image()
        self.set_status(f"已删除第 {nearest + 1} 个点")

    def undo(self) -> None:
        if not self.history:
            self.set_status("没有可撤销的操作")
            return
        self.current_points = self.history.pop()
        self.selected_point_index = None
        self.dragging_point_index = None
        self.mark_dirty()
        self.render_current_image()
        self.set_status("已撤销")

    def clear_points(self) -> None:
        if not self.current_points:
            self.set_status("当前没有点可清空")
            return
        if not messagebox.askyesno("确认清空", "确定清空当前图片上的所有点位吗？"):
            return
        self.push_history()
        self.current_points = []
        self.selected_point_index = None
        self.dragging_point_index = None
        self.mark_dirty()
        self.render_current_image()
        self.set_status("已清空当前点位，记得保存")

    def delete_current_label(self) -> None:
        label_path = self.current_label_path()
        if not label_path.exists():
            self.current_points = []
            self.selected_point_index = None
            self.dragging_point_index = None
            self.dirty = False
            self.render_current_image()
            self.update_sidebar()
            self.set_status("当前标签文件不存在")
            return
        if not messagebox.askyesno("确认删除", f"确定删除 {label_path.name} 吗？"):
            return
        label_path.unlink()
        self.current_points = []
        self.selected_point_index = None
        self.dragging_point_index = None
        self.dirty = False
        self.label_counts[self.current_index] = 0
        self.render_current_image()
        self.update_sidebar()
        self.update_progress_text()
        self.set_status(f"已删除 {label_path.name}")

    def save_current_label(self, silent: bool = False) -> bool:
        label_path = self.current_label_path()
        point_count = len(self.current_points)
        if point_count == 0:
            if not silent:
                self.set_status("当前没有点，未保存")
            return False

        save_json(label_path, points_to_payload(self.current_points))
        self.dirty = False
        self.label_counts[self.current_index] = point_count
        self.update_sidebar()
        self.update_progress_text()

        if point_count == self.num_points:
            message = f"已保存 {label_path.name}（{point_count}/{self.num_points}，完整）"
        else:
            message = f"已保存 {label_path.name}（{point_count}/{self.num_points}，未完成）"
        if not silent:
            self.set_status(message)
        return True

    def autosave_if_needed(self) -> None:
        if self.dirty and self.current_points:
            self.save_current_label(silent=True)

    def go_to_index(self, index: int, reset_zoom: bool = False) -> None:
        index = min(max(index, 0), len(self.image_paths) - 1)
        if index == self.current_index and not reset_zoom:
            return
        self.autosave_if_needed()
        self.current_index = index
        self.load_current_sample(reset_zoom=reset_zoom)

    def prev_image(self) -> None:
        if self.current_index == 0:
            self.set_status("已经是第一张")
            return
        self.go_to_index(self.current_index - 1)
        self.set_status("已切换到上一张")

    def next_image(self) -> None:
        if self.current_index >= len(self.image_paths) - 1:
            self.set_status("已经是最后一张")
            return
        self.go_to_index(self.current_index + 1)
        self.set_status("已切换到下一张")

    def save_and_next(self) -> None:
        self.save_current_label()
        if self.current_index < len(self.image_paths) - 1:
            self.go_to_index(self.current_index + 1)
            self.set_status("已保存并切换到下一张")
        else:
            self.set_status("已保存，当前已经是最后一张")

    def next_incomplete(self) -> None:
        total = len(self.image_paths)
        for offset in range(1, total + 1):
            candidate = (self.current_index + offset) % total
            if self.label_counts.get(candidate, 0) != self.num_points:
                self.go_to_index(candidate)
                self.set_status("已跳到下一张未完成图片")
                return
        self.set_status("所有图片都已经达到目标点数")

    def jump_to_index(self) -> None:
        target = simpledialog.askinteger("跳转", f"输入图片序号（1 到 {len(self.image_paths)}）", minvalue=1, maxvalue=len(self.image_paths))
        if target is None:
            return
        self.go_to_index(target - 1)
        self.set_status(f"已跳转到第 {target} 张")

    def copy_previous_points(self) -> None:
        if self.current_index <= 0:
            self.set_status("当前已经是第一张，没有上一张可复制")
            return
        previous_label_path = self.labels_dir / f"{label_stem_for_index(self.current_index - 1, self.stem_width)}.json"
        if not previous_label_path.exists():
            self.set_status("上一张没有标签可复制")
            return
        try:
            previous_points = extract_points(load_json(previous_label_path))
        except Exception as exc:
            self.set_status(f"读取上一张标签失败：{exc}")
            return
        if not previous_points:
            self.set_status("上一张标签为空，无法复制")
            return
        self.push_history()
        self.current_points = previous_points[: self.num_points]
        self.selected_point_index = None
        self.dragging_point_index = None
        self.mark_dirty()
        self.render_current_image()
        self.set_status(f"已复制上一张的 {len(self.current_points)} 个点")

    def run(self) -> None:
        self.root.mainloop()


def write_progress_report(source_dir: Path, num_points: int) -> ProgressReport:
    report, _ = scan_progress(source_dir, num_points)
    save_json(source_dir / "annotation_progress.json", report.to_dict())
    return report


def main() -> None:
    args = parse_args()
    if args.num_points <= 0:
        raise ValueError("--num-points must be greater than 0")

    source_dir = args.source_dir
    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected `{images_dir}` and `{labels_dir}` to exist.")

    if args.report_only:
        report = write_progress_report(source_dir, args.num_points)
        print("[REPORT]", source_dir)
        print("[IMAGES]", report.image_count)
        print("[LABELS]", report.label_count)
        print("[COMPLETE]", report.complete_count)
        print("[PARTIAL]", report.partial_count)
        print("[MISSING]", report.missing_count)
        print("[FIRST_INCOMPLETE]", report.first_incomplete_indices)
        return

    app = PointAnnotatorApp(args)
    app.run()


if __name__ == "__main__":
    main()
