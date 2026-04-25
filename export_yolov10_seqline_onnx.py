import argparse
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.nn.tasks import SeqLineModel
from seqline_multitask import SeqLineAngularWrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained seqline checkpoint to ONNX for RDK X5.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_line_x5\best.pt"),
        help="Checkpoint saved by train_yolov10_seq_line.py.",
    )
    parser.add_argument(
        "--model-cfg",
        type=Path,
        default=Path(r"D:\dachuang\test_8\ultralytics\cfg\models\v10\yolov10n-seqline-x5.yaml"),
        help="Model YAML config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\dachuang\test_8\runs\yolov10_seq_line_x5\best.onnx"),
        help="Output ONNX path.",
    )
    parser.add_argument("--height", type=int, default=1088, help="Model input height.")
    parser.add_argument("--width", type=int, default=1920, help="Model input width.")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset, keep 10/11 for X5.")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--dynamic-batch", action="store_true", help="Enable dynamic batch axis. Keep off for X5 by default.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    enable_angular_z = bool(checkpoint.get("enable_angular_z", checkpoint.get("config", {}).get("enable_angular_z", False)))
    angular_head_dim = int(checkpoint.get("angular_head_dim", checkpoint.get("config", {}).get("angular_head_dim", 32)))

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    line_model = SeqLineModel(
        cfg=str(args.model_cfg),
        ch=3,
        nc=1,
        hidden_dim=hidden_dim,
        verbose=False,
    )
    model = (
        SeqLineAngularWrapper(line_model=line_model, angular_head_dim=angular_head_dim)
        if enable_angular_z
        else line_model
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    dummy = torch.zeros((1, 3, args.height, args.width), dtype=torch.float32, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    output_names = ["line_logits", "angular_z"] if enable_angular_z else ["line_logits"]
    if args.dynamic_batch:
        dynamic_axes = {"images": {0: "batch"}}
        dynamic_axes["line_logits"] = {0: "batch"}
        if enable_angular_z:
            dynamic_axes["angular_z"] = {0: "batch"}
    else:
        dynamic_axes = None
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(args.output),
            input_names=["images"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
        )

    print(f"[DONE] exported ONNX: {args.output}")
    print(f"[INFO] hidden_dim: {hidden_dim}")
    print(f"[INFO] input_shape: [1, 3, {args.height}, {args.width}]")
    print(f"[INFO] opset: {args.opset}")
    print(f"[INFO] enable_angular_z: {enable_angular_z}")
    if enable_angular_z:
        print("[INFO] outputs: line_logits (path map), angular_z (regression scalar)")
    else:
        print("[INFO] output: line_logits (single-channel path map)")


if __name__ == "__main__":
    main()
