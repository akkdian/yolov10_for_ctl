# 交接摘要（2026-04-23）

## 1. 已完成的核心工作

- 训练主线已统一为 `SeqLine`（线分割 + 后处理取点），`SeqPoints` 仅保留对比版本。
- 训练流程已优化：默认训练中不逐 epoch 计算 `val_px`，改为训练结束后单独评估一次，终端更流畅。
- 后处理已加入 `line_confidence` 置信度过滤，并支持低置信度拒识。
- 视频推理支持“干净显示”模式：只画平滑中心线，不画点编号。
- 训练增强已升级到 `v2-blur-obstacle` 方向：光照扰动、运动/高斯模糊、阴影、障碍物遮挡、假线干扰。
- 已做版本管理和目录清理：删除 smoke/debug/预览测试输出，保留正式产物。

## 2. 关键改动文件

- `D:\dachuang\test_8\train_yolov10_seq_line.py`
- `D:\dachuang\test_8\seqline_postprocess.py`
- `D:\dachuang\test_8\predict_seqline_onnx.py`
- `D:\dachuang\test_8\predict_seqline_video_onnx.py`
- `D:\dachuang\test_8\export_yolov10_seqline_onnx.py`
- `D:\dachuang\test_8\MODEL_VERSIONS.md`
- `D:\dachuang\test_8\README.md`

## 3. 当前主模型与结果

- 主权重目录：`D:\dachuang\test_8\runs\seqline_test1_full_b4`
- 主 ONNX：`D:\dachuang\test_8\runs\seqline_test1_full_b4\best_640x384.onnx`
- `trtr.mp4` 干净线结果：
  - `D:\dachuang\test_8\runs\seqline_test1_full_b4\trtr_seqline_clean_line.mp4`

- 在 `D:\dachuang\test_8\datasets\e2e_20260423_145558\images` 的验证结果：
  - 总数：`392`
  - `valid`：`355`
  - `invalid`：`37`
  - 输出目录：
    - `D:\dachuang\test_8\datasets\e2e_20260423_145558\seqline_test1_full_b4_onnx_results`

## 4. 尚未实现但已确认的方向

- 尚未实现 `angular_z` 多任务训练头（`SeqLine + 角速度回归`）。
- 尚未实现“障碍物切断后动态多段线输出”的后处理。

## 5. 下一步建议（优先顺序）

1. 实现 `SeqLine + angular_z` 多任务训练（利用 `frames.csv/control.csv` 对齐监督）。
2. 训练 `seqline_v2_blur_obstacle` 并导出 ONNX。
3. 在同一 e2e 数据集上做 A/B（当前主模型 vs v2）。
4. 若遮挡误检仍明显，再实现“多连通域动态多段线”后处理。

## 6. 当前 v2 训练命令（可直接执行）

```powershell
python -u D:\dachuang\test_8\train_yolov10_seq_line.py --images-dir D:\dachuang\test_1\train\annote\frames --labels-dir D:\dachuang\test_1\train\annote\labels_out --output-dir D:\dachuang\test_8\runs\seqline_v2_blur_obstacle --epochs 100 --batch-size 4 --num-workers 0 --device cuda --target-width 640 --target-height 384 --use-bottom-crop --bottom-crop-ratio 0.45 --num-points 15 --aug-photometric-prob 0.85 --aug-blur-prob 0.45 --aug-shadow-prob 0.35 --aug-occluder-prob 0.40 --aug-max-occluders 2 --aug-distractor-prob 0.30 --aug-max-distractors 3 --log-interval 5
```

