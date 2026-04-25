# 模型版本管理

## 当前状态

当前主线只保留一条：

- **主用版本**：`SeqLine v1.3-cleanline`
- **主权重目录**：`test_8/runs/seqline_test1_full_b4`
- **主 ONNX**：`test_8/runs/seqline_test1_full_b4/best_640x384.onnx`
- **主视频结果**：`test_8/runs/seqline_test1_full_b4/trtr_seqline_clean_line.mp4`

---

## 版本表

### `SeqPoints` 系列

| 版本 | 状态 | 说明 | 主要目录 |
|---|---|---|---|
| `SeqPoints v0.1-yolo26` | 归档 | 最早基于 `yolo26` 的序列点回归尝试 | `train_yolo26_seq_points.py` |
| `SeqPoints v0.2-yolov10` | 归档 | 切到 `yolov10n.pt` 的点回归方案 | `runs/yolov10_seq_points_415` |
| `SeqPoints v0.3-heatmap` | 归档 | 点热力图版本，效果仍不如线分割稳定 | `runs/yolov10_seq_points_heatmap_415` |

### `SeqLine` 系列

| 版本 | 状态 | 说明 | 主要目录 |
|---|---|---|---|
| `SeqLine v1.0-smoke` | 已清理 | 早期烟雾测试与结构验证 | 已删除 smoke/debug 输出 |
| `SeqLine v1.1-full` | 保留 | 第一版完整训练结果 | `runs/seqline_test1_full` |
| `SeqLine v1.2-full-b4` | 保留 | `batch=4` 完整训练结果 | `runs/seqline_test1_full_b4` |
| `SeqLine v1.3-conf-gated` | 融合到当前 | 加入置信度过滤与低置信度拒识 | 已合并到当前脚本 |
| `SeqLine v1.3-cleanline` | 当前主用 | 视频只保留平滑中心线显示 | `runs/seqline_test1_full_b4` |
| `SeqLine v2-blur-obstacle` | 准备训练 | 加入动态模糊、阴影、颜色扰动、假线干扰和障碍物遮挡增强 | 推荐目录：`runs/seqline_v2_blur_obstacle` |

---

## 当前主用脚本

- 训练：`test_8/train_yolov10_seq_line.py`
- ONNX 导出：`test_8/export_yolov10_seqline_onnx.py`
- 图片推理：`test_8/predict_seqline_onnx.py`
- 视频推理：`test_8/predict_seqline_video_onnx.py`
- 后处理：`test_8/seqline_postprocess.py`

---

## 当前主用配置

- 骨干初始化权重：`test_8/yolov10n.pt`
- 输入尺寸：`640x384`
- 预处理：`bottom_crop_ratio=0.45`
- 点数：`15`
- 输出形式：单通道线概率图
- 视频显示：平滑中心线

## `SeqLine v2-blur-obstacle` 增强内容

- `photometric`：亮度、对比度、颜色偏移、轻微噪声
- `blur`：高斯模糊 + 运动模糊
- `shadow`：随机暗影区域
- `occluder`：随机障碍物遮挡，并同步擦除遮挡区域标签
- `distractor`：随机生成假线/黑色细长干扰结构，强化“不是所有黑线都是引导线”

---

## 当前保留策略

### 保留

- 正式训练结果
- 当前主用 ONNX
- 当前主用视频结果
- 关键对比版本（`SeqPoints v0.2/v0.3`、`SeqLine v1.1/v1.2`）

### 已清理

- `smoke`
- `debug`
- 中间预览视频
- 中间预览帧
- 可再生成的测试输出

---

## 后续命名建议

后面新增版本统一按下面命名：

- 训练目录：`runs/seqline_v{主版本}_{关键词}`
- ONNX 文件：`best_{宽}x{高}.onnx`
- 视频结果：`{视频名}_seqline_{显示方式}.mp4`

例如：

- `runs/seqline_v2_obstacle`
- `best_640x384.onnx`
- `trtr_seqline_obstacle_clean.mp4`
