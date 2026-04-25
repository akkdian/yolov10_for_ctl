import argparse
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.nn.tasks import SeqPointsModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained seqpoints checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_points_415\best.pt"),
        help="Checkpoint saved by train_yolov10_seq_points.py.",
    )
    parser.add_argument(
        "--model-cfg",
        type=Path,
        default=Path(r"D:\dachuang\test_8\ultralytics\cfg\models\v10\yolov10n-seqpoints.yaml"),
        help="Model YAML config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_points_415\best.onnx"),
        help="Output ONNX path.",
    )
    parser.add_argument("--height", type=int, default=1088, help="Model input height.")
    parser.add_argument("--width", type=int, default=1920, help="Model input width.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset.")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    num_points = int(checkpoint["num_points"])
    hidden_dim = int(checkpoint["hidden_dim"])

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = SeqPointsModel(
        cfg=str(args.model_cfg),
        ch=3,
        nc=1,
        data_seq_shape=(num_points, 2),
        hidden_dim=hidden_dim,
        verbose=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    dummy = torch.zeros((1, 3, args.height, args.width), dtype=torch.float32, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.backends.mha.set_fastpath_enabled(False)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(args.output),
            input_names=["images"],
            output_names=["points"],
            dynamic_axes={"images": {0: "batch"}, "points": {0: "batch"}},
            opset_version=args.opset,
            do_constant_folding=True,
        )

    print(f"[DONE] exported ONNX: {args.output}")
    print(f"[INFO] num_points: {num_points}")
    print(f"[INFO] input_shape: [1, 3, {args.height}, {args.width}]")


if __name__ == "__main__":
    main()
