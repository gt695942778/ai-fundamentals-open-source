# B05 基础 RNN 实现（序列模式二分类）

## 任务
判断长度为 20、取值为 0–9 的数字序列中是否包含模式 `[7, 5]`（正类=1，否则=0）。输入形状 `[B,20,1]`，输出 2 类 logits。训练集 8,000 条、测试集 2,000 条（固定划分 seed=42）。

## 模型与实现
- `self.rnn = nn.RNN(input_size=1, hidden_size=64, batch_first=True)`；
- `self.fc = nn.Linear(64, 2)`；
- 前向：`output, hidden = self.rnn(x)`，取最后时间步隐藏状态 `h = hidden[-1]`，返回 `self.fc(h)`；
- 训练五步：`zero_grad → forward → CrossEntropyLoss → backward → clip_grad_norm_(1.0) → Adam.step`；
- 梯度裁剪把参数梯度全局范数限制在 1.0，缓解简单 RNN 沿时间反向传播时的梯度爆炸；
- 默认配置：Adam(lr=1e-3)、batch size 64、30 epochs。为获得更高准确率，本地将训练轮次延长到 **150 epochs** 后导出权重，其余超参数不变，seed 42。

## 本地运行结果
| 指标 | 默认 30 epochs | 最终提交（150 epochs） |
| --- | ---: | ---: |
| 测试集准确率 | 94.10% | **95.90%** |
| 训练集准确率（末轮） | 90.26% | 96.15% |
| 最终训练损失 | 0.2822 | 0.1383 |
| 可训练参数量 | 4,418 | 4,418 |
| 单样本推理时延（CPU） | 约 0.011 ms | 约 0.015 ms |
| 课程平台复评分 | — | **95.0** |

分析：随着训练轮次增加，训练损失持续下降，测试准确率由 94.1% 提升到 95.9%，说明在当前学习率下模型仍处于欠拟合阶段，更多训练有益。但纯 RNN 依赖隐藏状态传递长距离信息，模式可能出现在序列任意位置，简单模型仍有约 4% 的错误；可考虑 GRU/LSTM 或注意力池化进一步提升。

## 文件
- `student.py`：完整实现（TODO S1–S3）；
- `model.pt`：`state-dict-v1` 权重容器（RNNClassifier state_dict）；
- `results/benchmark_results.json`、`rnn_test_results.csv`、`rnn_loss_curve.png`。

## 参考
- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
