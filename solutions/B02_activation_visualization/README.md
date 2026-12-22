# B02 激活函数对比可视化

## 任务
不调用 PyTorch 内置激活层，用基本张量运算手写四种激活函数：

| 名称 | 公式 | 定义域上的特性 |
| --- | --- | --- |
| Sigmoid | $1/(1+e^{-x})$ | 输出 (0,1)，饱和区梯度趋近 0 |
| Tanh | $(e^x-e^{-x})/(e^x+e^{-x})$ | 零中心，输出 (-1,1) |
| ReLU | $\max(0,x)$ | 正半轴梯度 1，负半轴 0；约定 x=0 处梯度为 0 |
| LeakyReLU | $x>0$ 取 $x$，否则 $\alpha x$（$\alpha=0.01$） | 负半轴保留小梯度，缓解神经元死亡 |

## 实现要点
- Sigmoid：`1.0 / (1.0 + torch.exp(-x))`；
- Tanh：分别计算 `exp(x)` 与 `exp(-x)` 后相除；
- ReLU：`torch.where(x > 0, x, torch.zeros_like(x))`，保证 x=0 处梯度为 0；
- LeakyReLU：`torch.where(x > 0, x, alpha * x)`，保证 x=0 处梯度为 alpha；
- 通过 `torch.autograd.grad` 自动求导，与解析导数在 1001 个校验点比较，容差 $10^{-4}$；
- 绘制函数曲线/梯度曲线，并将 5 个采样点的数值写入 CSV。

## 本地运行结果
| 激活函数 | 函数值最大误差 | 梯度最大误差 | 通过项 |
| --- | ---: | ---: | ---: |
| Sigmoid | 5.96e-08 | 8.20e-08 | 2/2 |
| Tanh | 1.19e-07 | 1.64e-07 | 2/2 |
| ReLU | 0 | 0 | 2/2 |
| LeakyReLU | 0 | 0 | 2/2 |

8/8 项通过，课程平台得分 **100**。

## 文件
- `student.py`：完整实现（TODO S1–S4）；
- `results/activation_function_curve.png`、`results/gradient_curve.png`：对比曲线；
- `results/activation_values.csv`：采样点函数值与梯度；
- `results/benchmark_results.json`、`results/activation_comparison_results.csv`：误差指标。

## 参考
- Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
- Maas, A. L., Hannun, A. Y., & Ng, A. Y. (2013). Rectifier nonlinearities improve neural network acoustic models. *ICML Workshop*.
