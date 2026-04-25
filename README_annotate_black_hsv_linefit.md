# `annotate_black_hsv_linefit.py` 使用说明

这个脚本用于巡线标注：  
- 黑线 HSV 分割  
- 自动取点与曲线拟合  
- 固定点数输出（模型输入）  
- 手动拖点修正并保存

## 1) 运行（`yolov10` 环境）

```powershell
conda run -n yolov10 python D:\dachuang\test_8\annotate_black_hsv_linefit.py `
  --image-dir D:\dachuang\test_8\datasets\e2e_20260423_143745\images `
  --label-dir D:\dachuang\test_8\datasets\e2e_20260423_143745\labels_black_fit `
  --config D:\dachuang\test_8\datasets\e2e_20260423_143745\black_hsv_config.json
```

可选参数：
- `--start-index`
- `--unlabeled-only`

## 2) 自动流程

每张图执行：
1. HSV + ROI + 形态学 + 连通域过滤，生成 `mask`  
2. 从底部种子连续跟踪，生成 `scan_points`  
3. 对扫描点做抗噪平滑（新增）  
4. 按 `Fit mode` 拟合生成 `fit_points`  
5. 重采样到 `Model points` 个，得到自动点  
6. 可手动拖点修正，保存最终 `points_img`

## 3) 鼠标/快捷键

### 普通模式（`edit=OFF`）
- `LMB`：加 HSV 采样点
- `RMB`：删最近 HSV 采样点
- `m`：按采样自动估阈值
- `x`：清空 HSV 采样

### 编辑模式（`edit=ON`）
- `e`：开/关编辑模式
- `LMB 拖动`：拖动最近模型点
- `RMB`：将最近点恢复为自动点
- `r`：全部点恢复为自动点
- `u`：撤销上一步手动改点（新增）

### 其他
- `v`：循环切换拟合模式（新增）
- `j`：保存
- `k`：保存并下一张
- `a/f`：上一张
- `d`：下一张
- `s`：保存当前配置
- `l`：加载配置
- `q`/`Esc`：退出

## 4) 关键滑条

- `H/S/V min/max`：黑线 HSV 阈值
- `ROI enable`, `ROI y(%)`：下半区域搜索
- `CC min area`：连通域过滤
- `Scan step`, `Row min px`：扫描密度
- `Seed band`, `Max dX`：底部起点 + 连续跟踪约束
- `Smooth win`：扫描点平滑窗口（新增）
- `Scan outlier`：扫描点离群抑制阈值（新增）
- `Fit mode`：`0=直线`，`1=插值曲线(推荐)`，`2=二次曲线`
- `Fit outlier`：曲线拟合离群阈值（新增）
- `Fit samples`：拟合曲线采样点数量
- `Model points`：模型最终点数量

## 5) 建议起步参数（黑线）

- `H: 0~179`
- `S: 0~80`
- `V: 0~75`
- `ROI y(%): 50`
- `Fit mode: 1`
- `Scan step: 8~10`
- `Seed band: 100~140`
- `Max dX: 30~45`
- `Smooth win: 5~9`
- `Scan outlier: 25~45`
- `Fit outlier: 30~55`
- `CC min area: 220~350`

## 6) 输出 JSON 关键字段

- `scan_points`：用于拟合的扫描点
- `fit_points` / `curve_points`：拟合曲线点
- `auto_points_img`：自动模型点
- `manual_points_img`：手动修正点
- `points_img`：最终模型点（训练可直接用）
- `manual_edit_count`：手动修改数量
- `hsv_range` / `params`：当帧参数

## 7) 转换到统一模型点格式（可选）

```powershell
conda run -n yolov10 python D:\dachuang\test_8\convert_line_labels_to_model_points.py `
  --input-dir D:\dachuang\test_8\datasets\e2e_20260423_143745\labels_black_fit `
  --output-dir D:\dachuang\test_8\datasets\e2e_20260423_143745\labels_model_15 `
  --num-points 15 `
  --source-key auto
```

