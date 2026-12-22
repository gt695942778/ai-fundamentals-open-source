# B16 经典 CNN 图像分类架构对比（延长训练改进版）

## 任务
同一MNIST训练/测试划分、相同Adam(lr1e-3)、batch64、seed42，比较LeNet、AlexNetMini、VGGNetMini的准确率、参数量与推理时延。

## 三种网络（严格按题）
- **LeNet**（61,706参数）：`Conv(1→6,5×5,pad2)-ReLU-Pool → Conv(6→16,5×5)-ReLU-Pool → Flatten(400) → Linear120-ReLU-Linear84-ReLU-Linear10`。
- **AlexNetMini**（422,538参数）：`Conv(1→32,5×5,pad2)-ReLU-Pool → Conv(32→64,3×3,pad1)-ReLU-Pool → Conv(64→128,3×3,pad1)-ReLU → AdaptiveAvgPool(3×3)`；分类头`Flatten(1152)→Linear256-ReLU-Dropout0.5→Linear128-ReLU-Dropout0.5→Linear10`。
- **VGGNetMini**（584,170参数）：3个连续3×3卷积块`32-32 / 64-64 / 128-128`，每卷积后ReLU，前两块后MaxPool(2,2)，末端AdaptiveAvgPool(3×3)；分类头`Flatten(1152)→Linear256-ReLU-Dropout0.5→Linear10`。

## 改进：5 epochs → 10 epochs
初版按模板5epochs，本地和平台分数尚有上升空间。保持三模型结构/超参数/seed完全不变，把每个模型都训练到 **10 epochs** 后重新提交平台：

| 模型 | 参数量 | 初版5ep本地 | 初版平台 | **最终10ep本地** | **最终10ep平台** |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeNet | 61,706 | 98.30% | 95.50% | 98.80% | **95.90%** |
| AlexNetMini | 422,538 | 98.90% | 96.45% | 99.30% | **97.70%** |
| VGGNetMini | 584,170 | 99.10% | 97.15% | 99.40% | **97.35%** |
| **平均** | — | — | 96.3667 | — | **96.9833** |

最终平台平均准确率 **96.9833**，较初版96.3667提高 **+0.6167分**。本地最终训练损失LeNet/Alex/VGG均继续下降、本地准确率均提升0.5个百分点左右；平台隐藏测试中LeNet+0.40、AlexNetMini+1.25、VGGNetMini+0.20，均正向改进。VGG本地略高但平台AlexNetMini最高，说明本地小测试集与隐藏数据存在抽样波动，模型选择应看独立测试集而非只依赖本地排名。效率与参数权衡仍成立：LeNet参数最少、时延最低，精度略低；更深更宽模型精度略高但成本显著增加。权重用相同数据/seed延长训练即得，无结构改动。

## 文件
`student.py`、`model.pt`（`models-v1`最终10epoch三模型权重）、`results/benchmark_results.json`、`cnn_comparison_results.csv`、`cnn_loss_comparison.png`（最终本地真实指标）。

## 参考
- LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*.
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *NeurIPS*.
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
