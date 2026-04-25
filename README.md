# yolov10_for_ctl

面向控制任务的 YOLOv10/Ultralytics 改造仓库，整理自 `D:\dachuang\test_8` 的可复用源码。

## 主要内容

- `SeqLine` 训练脚本：`train_yolov10_seq_line.py`
- `SeqPoints` 训练脚本：`train_yolov10_seq_points.py`
- `YOLO26 SeqPoints` 旧版训练脚本：`train_yolo26_seq_points.py`
- ONNX 导出脚本：
  - `export_yolov10_seqline_onnx.py`
  - `export_yolov10_seqpoints_onnx.py`
- ONNX 推理脚本：
  - `predict_seqline_onnx.py`
  - `predict_seqline_video_onnx.py`
  - `predict_seqpoints_onnx.py`
- 标注/数据准备脚本：
  - `annotate_415_points.py`
  - `annotate_black_hsv_linefit.py`
  - `convert_line_labels_to_model_points.py`
  - `prepare_415_seqpoints.py`
- `SeqLine + angular_z` 多任务支持：
  - `seqline_multitask.py`
  - `MULTITASK_ANGULAR_Z.md`
- 自定义 `ultralytics/` 源码，包含 `SeqLine`、`SeqPoints` 相关模型与配置

## 仓库说明

- 已保留核心源码与说明文档
- 已移除数据集、训练产物、缓存、权重和导出结果
- 适合继续开发、训练、导出和部署

## 关键文档

- 版本整理：`MODEL_VERSIONS.md`
- 交接摘要：`HANDOFF_SUMMARY_20260423.md`
- 多任务说明：`MULTITASK_ANGULAR_Z.md`
- 黑线拟合标注说明：`README_annotate_black_hsv_linefit.md`

## 不包含内容

- `datasets/`
- `runs/`
- `__pycache__/`
- `.ultralytics/`
- 本地权重与导出文件，如 `*.pt`、`*.onnx`
- 本地压缩包与样例结果

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

训练 `SeqLine` 示例：

```powershell
python -u train_yolov10_seq_line.py `
  --images-dir D:\path\to\frames `
  --labels-dir D:\path\to\labels_out `
  --output-dir .\runs\seqline_exp `
  --epochs 100 `
  --batch-size 4 `
  --device cuda `
  --target-width 640 `
  --target-height 384 `
  --use-bottom-crop `
  --bottom-crop-ratio 0.45 `
  --num-points 15
```

导出 ONNX 示例：

```powershell
python export_yolov10_seqline_onnx.py `
  --checkpoint .\runs\seqline_exp\best.pt `
  --output .\runs\seqline_exp\best_640x384.onnx `
  --height 384 `
  --width 640
```
