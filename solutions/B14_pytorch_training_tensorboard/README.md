# B14 PyTorch 训练流程与 TensorBoard（MNIST CNN）

## 任务
补全一个两层卷积 + 两层全连接的 MNIST 分类器的训练循环，并在训练过程中用 TensorBoard 记录标量、参数直方图与样本图像，掌握 PyTorch 训练五步与可视化流程。

## 网络结构
```text
features:
  Conv2d(1, 16, kernel=3, padding=1) → ReLU → MaxPool2d(2)    # 28×28 → 14×14
  Conv2d(16, 32, kernel=3, padding=1) → ReLU → MaxPool2d(2)   # 14×14 → 7×7
classifier:
  Flatten → Linear(32×7×7=1568, 128) → ReLU → Linear(128, 10)
```
可训练参数 206,922 个。

## 实现要点
- **TODO S1**：每个 batch 执行 `optimizer.zero_grad()` → `outputs=model(images)` → `loss=criterion(outputs,labels)` → `loss.backward()` → `optimizer.step()`；优化器 Adam(lr=1e-3)，batch size 64，10 epochs，seed 42；
- **TODO S2**：每个 epoch 用 `writer.add_scalar("Train/Loss", avg_loss, epoch)`、`writer.add_scalar("Test/Accuracy", test_acc, epoch)` 记录标量，并用 `writer.add_histogram(name, param, epoch)` 记录全部可训练参数的分布；
- **TODO S3**：取一个训练 batch 的前 16 张图像，以 `writer.add_images("MNIST/Samples", sample_batch[0][:16], epoch)` 写入可视化；
- 同时保留模板提供的 `writer.add_graph` 计算图、`evaluate` 与模型保存逻辑。

## 本地运行结果
| 指标 | 数值 |
| --- | ---: |
| 测试集准确率 | **99.90%** |
| 参数量 | 206,922 |
| 单样本推理时延（CPU） | 约 0.040 ms |
| TensorBoard 事件文件 | 1 个，`tensorboard_log_complete=True` |
| 测试准确率变化（epoch 1→10） | 98.50% → 99.90% |
| 训练损失（epoch 1→10） | 0.1678 → 0.0067 |

TensorBoard 中记录了 `Train/Loss`、`Test/Accuracy` 两个标量序列、各层权重/偏置直方图、`MNIST/Samples` 图片与模型计算图。本地日志位于运行时生成的 `runs/mnist_tensorboard/`（已加入 `.gitignore`，不提交事件文件）。

## 文件
- `student.py`：完整实现（TODO S1–S3）；
- `model.pt`：`state-dict-v1` 权重容器；
- `results/pytorch_tensorboard_results.json`、`pytorch_tensorboard_results.csv`、`loss_curve.png`。

## 参考
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Abadi, M., et al. (2016). TensorFlow: A system for large-scale machine learning. *OSDI*.（TensorBoard 可视化工具）
