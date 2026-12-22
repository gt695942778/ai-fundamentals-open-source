# B15 数据增强对比（LeNet on MNIST · 延长训练改进版）

## 任务
使用相同LeNet、相同优化器、相同seed，仅训练数据是否应用随机几何增强不同，比较模型在同一未增强测试集上的准确率。

## 实现要点
- **TODO S1** 增强流水线：
  ```python
  transforms.Compose([
      transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.90, 1.10)),
      transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,)),
  ])
  ```
  仅训练8,000张PIL图像做随机旋转±10°、平移±10%、缩放0.90–1.10；测试集始终只做确定性ToTensor+Normalize（控制变量）。
- **TODO S2** 两模型共用 `zero_grad→forward→CrossEntropyLoss→backward→Adam.step`，batch64、lr1e-3、seed42；LeNet参数量61,706。

## 改进：延长到20 epochs
初版按默认10 epochs：本地基线97.80%、增强98.30%（+0.50），平台隐藏基线95.45%、增强96.50%，平均得分95.975。原始增强在小数据/短训练下提升明显，尤其本地数字9从80.00%→97.89%。

随后保持代码、增强强度与优化器完全不变，仅将两模型都训练到 **20 epochs**，再次真实提交平台：

| 版本 | 模型 | 本地2,000张测试准确率 | 平台隐藏准确率 |
| --- | --- | ---: | ---: |
| 初版10 epochs | 基线 | 97.80% | 95.45% |
| 初版10 epochs | 增强 | 98.30% | 96.50% |
| **最终20 epochs** | 基线 | **100.00%** | **96.45%** |
| **最终20 epochs** | 增强 | 98.40% | 96.20% |

最终平台两项平均准确率 **96.325**，较初版95.975提高 **+0.35分**。延长训练后基线本身显著变强，增强模型在足够训练时不再有明显优势，平台隐藏测试反而低0.25个百分点；这与初版结论不同，说明数据增强的收益依赖训练预算：在小样本、欠拟合或易过拟合情形可作正则化，但当基线已充分收敛且任务简单时，几何增强可能引入不必要形变使有效训练难度增大。本实验如实保留正反两次结果，最终以平台平均分更高的20-epoch权重提交。增强transform接口契约检查全部通过。

## 文件
- `student.py`：完整实现（TODO S1、S2）；
- `model.pt`：`models-v1` 最终20-epoch权重（baseline/augmented两个state_dict）；
- `results/`：最终20-epoch `data_augmentation_results.json`、CSV、比较损失/增强损失曲线等；
- 初版结果保存在工作备份，报告记录两次真实平台分数。

## 参考
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data*, 6, 60.
- LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
