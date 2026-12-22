# B04 预训练目标检测模型推理（Faster R-CNN）

## 任务
使用 torchvision 提供的 COCO 预训练 `fasterrcnn_resnet50_fpn_v2`，对课程提供的 COCO 风格图像做无梯度纯推理，并按置信度阈值过滤检测结果。不需要训练，也不需要上传权重（教师端已缓存 COCO 权重）。

## 实现要点
### TODO S1 `run_inference`
1. `image_tensor.to(device)`；
2. 计时前后在 CUDA 上执行同步；
3. 在 `with torch.inference_mode():` 内执行 `prediction = model([image_tensor])[0]`；
4. 返回 `inference_time`（秒），随后把各预测张量 detach 到 CPU。

### TODO S2 `filter_predictions`
对每个 `(box, label, score)`：
- `score_value = float(score.item())`；
- 若 `score_value + 1e-6 < score_threshold` 则跳过，epsilon 避免 float32 边界歧义；
- 否则记录 `{"label_id": int, "score": float, "box": (x1,y1,x2,y2)}`，保持原始顺序。

## 评测结果
教师在缓存 COCO 权重下，对 10 张图像比较 `run_inference` 与 `filter_predictions` 的输出：

| 指标 | 结果 |
| --- | ---: |
| `run_inference_agreement` 数值一致率 | **1.0（100%）** |
| `filter_predictions_agreement` 一致率 | **1.0（100%）** |
| 参考检测框数量（阈值 0.5） | 118 |
| 课程平台得分 | **100** |

## 本地运行
```bash
python student.py --input-dir data/images --score-threshold 0.5 --device cpu
```
首次运行由 torchvision 自动下载约 170 MB 的 COCO 预训练权重。输出包括 `results/detections.csv`、`results/detection_summary.csv`、`results/benchmark_results.json` 及可视化检测图（`*_detected.jpg`）。仓库未提交 COCO 权重和课程图像数据，以尊重第三方许可并控制仓库体积。

## 参考
- Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*.
- He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV*.（ResNet-FPN 骨干与 RoIAlign）
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV*.
