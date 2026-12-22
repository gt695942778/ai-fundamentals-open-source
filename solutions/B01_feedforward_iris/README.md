# B01 前馈神经网络实现（Iris 三分类）

## 任务
在 `FeedForwardNN` 中用 `nn.Sequential` 构建 `Linear(4,16) → ReLU → Linear(16,8) → ReLU → Linear(8,3)`，并在 `train_model` 中完成单 batch 的五步训练：清梯度、前向、交叉熵损失、反向传播、Adam 更新。输出为 3 类 logits，不额外加 Softmax。

## 实现要点
- `self.network` 的属性名、层顺序、维数严格按题目规定，参数量为 `4×16+16 + 16×8+8 + 8×3+3 = 243`；
- 使用 `CrossEntropyLoss`（内含 LogSoftmax + NLLLoss）与 `Adam(lr=0.01)`；
- 训练：Iris 固定划分 120/30，batch size 16，epochs 100，seed 42；
- 平台只加载导出的 `model.pt` 做纯推理，训练在本地完成。

## 本地运行结果
| 指标 | 数值 |
| --- | ---: |
| 测试集准确率 | **100.00%**（30/30） |
| Setosa / Versicolor / Virginica 准确率 | 100% / 100% / 100% |
| 可训练参数量 | 243 |
| 单样本推理时延（CPU） | 约 0.44 ms |
| 课程平台得分 | **100** |

## 文件
- `student.py`：完整单文件实现（已填补 TODO S1、S2）；
- `model.pt`：`state-dict-v1` 权重容器；
- `results/`：`benchmark_results.json`、`feedforward_results.csv`、`loss_history.csv`、`loss_curve.png`。

## 参考
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
