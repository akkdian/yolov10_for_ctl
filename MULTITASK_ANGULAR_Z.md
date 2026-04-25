# SeqLine + angular_z Multi-task Notes

Date: 2026-04-23

## What was added

- Multi-task training mode in `train_yolov10_seq_line.py` with `--enable-angular-z`.
- Optional supervision alignment from `frames.csv`/`control.csv`.
- Angular regression branch output in ONNX export (second output: `angular_z`).
- Image/video ONNX inference scripts now auto-detect and save `pred_angular_z` when present.

## Training example

```powershell
python -u D:\dachuang\test_8\train_yolov10_seq_line.py `
  --images-dir D:\dachuang\test_1\train\annote\frames `
  --labels-dir D:\dachuang\test_1\train\annote\labels_out `
  --output-dir D:\dachuang\test_8\runs\seqline_mt_angular_z `
  --epochs 100 `
  --batch-size 4 `
  --device cuda `
  --target-width 640 `
  --target-height 384 `
  --use-bottom-crop `
  --bottom-crop-ratio 0.45 `
  --enable-angular-z `
  --frames-csv D:\dachuang\test_8\datasets\e2e_20260423_145558\frames.csv `
  --control-csv D:\dachuang\test_8\datasets\e2e_20260423_145558\control.csv `
  --angular-field angular_z `
  --angular-weight 0.2 `
  --angular-huber-beta 0.05
```

## Export example

```powershell
python D:\dachuang\test_8\export_yolov10_seqline_onnx.py `
  --checkpoint D:\dachuang\test_8\runs\seqline_mt_angular_z\best.pt `
  --output D:\dachuang\test_8\runs\seqline_mt_angular_z\best_640x384.onnx `
  --height 384 `
  --width 640
```

## ONNX outputs

- Single-task model: `line_logits`
- Multi-task model: `line_logits`, `angular_z`
