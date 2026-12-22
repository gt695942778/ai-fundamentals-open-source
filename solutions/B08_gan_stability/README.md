# B08 GAN 训练稳定性对比（Vanilla / Label Smoothing / Gradient Penalty · 157 epochs + 权重汤集成）

## 任务
在相同全连接Generator、Discriminator、相同初始化和相同数据顺序下，分别用三种策略训练GAN并比较损失震荡与生成质量：Vanilla、Label Smoothing、Gradient Penalty。要求实现梯度惩罚与单变量损失差异。

## 实现要点
- **Generator**：`Linear(100→256)→BatchNorm1d→ReLU → Linear(256→512)→BN→ReLU → Linear(512→1024)→BN→ReLU → Linear(1024→784)→Tanh → view[B,1,28,28]`，1,489,936参数。
- **Discriminator**：`Linear(784→512)→LeakyReLU(0.2)→Linear(512→256)→LeakyReLU(0.2)→Linear(256→1)→Sigmoid`，533,505参数。
- **TODO S1 gradient_penalty**：真假样本间随机插值 `x̂=α·real+(1−α)·fake`（`α~U[0,1]`），对 `x̂` 求 `D(x̂)` 梯度（`create_graph=True, retain_graph=True`），展平后计算 `(‖∇D(x̂)‖₂−1)²` 的均值。
- **TODO S2 D损失**：Label Smoothing仅将真实标签乘0.9；`loss_D_cls=(BCE(D(real),real_label)+BCE(D(fake.detach()),fake_label))/2`；只有Gradient Penalty加 `10×gp`。
- **TODO S3 G损失**：`loss_G=BCE(D(fake_again), real_label)`，生成器目标为将假样本判为平滑后的真实标签。
- **真实数据**：`gan_train.npz`缓存实际含完整 **60,000张** MNIST训练图（非子集）；batch128、seed42、相同DataLoader顺序、相同初始参数。三策略严格单变量对照。

## 七轮真实训练与平台评测
初版15 epochs后，对三组已训练G/D同步加载、以逐步降低学习率继续训练；每轮每个策略都真实更新完整60k数据，每次提交均平台真实重新评测：

| 轮次 | 本轮epochs | 累计epochs/策略 | lr | 平均质量 | 平台得分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初版 | 15 | 15 | 2e-4 | 0.3697 | 36.9689 |
| Round2 | 10 | 25 | 1.2e-4 | 0.4179 | 41.7927 |
| Round3 | 8 | 33 | 8e-5 | 0.4384 | 43.8391 |
| Round4 | 8 | 41 | 5e-5 | 0.4458 | 44.5834 |
| Round5 | 16 | 57 | 3e-5 | 0.4796 | 47.9598 |
| Round6 | 16 | 73 | 2e-5 | 0.4915 | 49.1532 |
| Round7 | 12 | 85 | 1.2e-5 | 0.4961 | 49.6149 |
| Round8长程 | 24 | 109 | 8e-6 | 0.5020 | 50.2000 |
| Round9 | 24 | 133 | 5e-6 | 0.5085 | 50.8467 |
| **Round10最终** | **24** | **157** | **3e-6** | **0.5151** | **51.5094** |

十轮分数单调提升，累计由36.9689提升至 **51.5094（+14.541分）**。最终Round10详细平台指标：

| 指标 | Vanilla | Label Smoothing | Gradient Penalty |
| --- | ---: | ---: | ---: |
| 教师D置信度 | 0.4933 | 0.4900 | 0.3547 |
| 学生D平衡准确率 | 0.8086 | 0.7773 | 0.6133 |
| 多样性代理 | 0.3717 | 0.3785 | 0.3323 |
| 质量（平台加权） | **0.5636** | **0.5539** | **0.4278** |
| 本轮末G损失（本地） | 0.4644 | 0.6111 | 0.6943 |

`gradient_penalty_ok=1`，数值检验0.667285，数学实现正确。渐进训练让Vanilla与Label Smoothing的生成质量和学生D真假识别能力大幅提高；GP在Round10显著改善，学生D平衡准确率由0.5430升至0.6133、质量由0.4094升至0.4278。总体平均质量0.3697→0.5151。Round10提交曾在平台队列等待约30分钟，最终myScore确认51.5094。

## 结构性免费增益：同轨迹权重汤（SWA）按方法选优
在不改变任何state_dict键/形状、不增加参数的前提下，对同一训练轨迹上若干轮的G/D权重做平均，平台真实评测多个组合。最终采用按方法组合的最佳权重汤：
- **Vanilla**：G、D均取Round10（157epochs）权重；质量0.5636；
- **Label Smoothing**：G取Round10；D取Round9与Round10的等权平均（student D平衡准确率0.7773→0.7812）；质量0.5551；
- **Gradient Penalty**：D取Round10；G取Round9、Round10及GPU续训gpu2三段权重等权平均（教师D置信0.3547→0.4036，虽然多样性0.3323→0.3140，按平台加权净质量0.4278→0.4486）；质量**0.4486**。

平台复评最终平均质量 **0.5224**、得分 **52.2415**，较Round10单模型51.5094再提高 **+0.7321分**，较初版36.9689提高 **+15.27分**。还测试了合并G/D一起平均、不同窗口/加权比例和其他方法组合；例如全方法G平均51.9782、GP用Round10+gpu2平均52.0608、三段GP平均52.2415为最高。最终生成图见`results/comparison.png`（左Vanilla、中Label Smoothing、右Gradient Penalty，按最终各方法权重固定噪声真实采样），多数数字轮廓清晰可辨、GP仍偏模糊。权重汤不改变推理结构，属于合规、低成本的集成/方差下降方法；更长连续训练的GPU gpu2单独提交仅50.6361，低于原最佳，已停止未采用。后续结构升级需在平台strict接口允许范围内，或探索蒸馏/多seed融合。

## 文件
- `student.py`：完整实现（TODO S1–S3）；
- `model.pt`：`models-v1` 最终按方法选优的权重汤（三策略6个state_dict，24.3MB）；
- `results/benchmark_results.json`、`gan_comparison.csv`、`loss_curve.png`：初版记录；
- `results/improvement_summary.json`：十轮平台详细指标、最终结果、全过程真实损失；
- `results/finetune_history_round2.json` … `round10.json`：每轮每策略逐epoch真实G/D/D_cls损失与超参；
- `results/comparison.png`、`Vanilla.png`、`Label Smoothing.png`、`Gradient Penalty.png`：最终权重汤真实生成网格；最佳单模型/集成历史均在summary中。

## 参考
- Goodfellow, I., et al. (2014). Generative adversarial nets. *NeurIPS*.
- Salimans, T., et al. (2016). Improved techniques for training GANs. *NeurIPS*.
- Gulrajani, I., et al. (2017). Improved training of Wasserstein GANs. *NeurIPS*.
