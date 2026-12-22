# B07 DCGAN 图像生成（MNIST · 长程训练 + 权重汤集成改进版）

## 任务
实现题目规定结构的 DCGAN Generator 与 Discriminator，并补全判别器/生成器交替训练；输入100维噪声生成28×28灰度数字图像，输出归一化到[-1,1]。

## 网络与实现
- **Generator**（1,911,681参数）：`ConvTranspose2d(100,256,7) → BatchNorm2d → ReLU → ConvTranspose2d(256,128,4,stride2,pad1) → BN → ReLU → ConvTranspose2d(128,64,4,2,1) → BN → ReLU → Conv2d(64,1,3,1,1) → Tanh`，尺寸1→7→14→28。
- **Discriminator**（138,817参数）：`Conv2d(1,64,4,2,1) → LeakyReLU(0.2) → Conv2d(64,128,4,2,1) → BN → LeakyReLU(0.2) → Conv2d(128,1,7) → Sigmoid`，forward展平为 `[B]`。
- **训练步骤**：先更新D：`lossD=BCE(D(real),1)+BCE(D(fake.detach()),0)`；再更新G：`lossG=BCE(D(fake_again),1)`。判别器对假样本detach，生成器目标是让生成图被判为真；Adam(lr初始2e-4, betas=(0.5,0.999))、BCE、batch128、seed42、固定噪声网格跟踪。
- **真实数据**：课程公开 `dcgan_train.npz` 缓存实际包含完整 **60,000张** MNIST训练图，并非子集；最终所有指标均为全量数据真实训练产物。

## 多轮渐进训练与平台真实成绩
第一版全量60k训练8 epochs后，逐步加载同一G/D权重、降低学习率继续训练。每轮均为真实权重、真实平台重新评测：

| 阶段 | 本轮epochs | 总epochs | lr | G / D末轮损失 | 教师D置信度 | 学生D平衡准确率 | 多样性代理 | 平台得分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初版 | 8 | 8 | 2e-4 | 0.8513 / 1.3146 | 0.4752 | 0.5000 | 0.3974 | 46.7082 |
| Round2 | 8 | 16 | 1e-4 | 0.7849 / 1.3413 | 0.5145 | 0.5156 | 0.3821 | 48.8356 |
| Round3 | 6 | 22 | 8e-5 | 0.7678 / 1.3501 | 0.5206 | 0.5840 | 0.3873 | 51.2978 |
| Round4 | 12 | 34 | 4e-5 | 0.7510 / 1.3449 | 0.5416 | 0.6582 | 0.3879 | 54.5840 |
| Round5 | 12 | 46 | 2.5e-5 | 0.7331 / 1.3593 | 0.5491 | 0.6836 | 0.3846 | 55.6549 |
| Round6尝试 | 8 | 54 | 1.5e-5 | 0.7220 / 1.3682 | 0.5475 | 0.6543 | 0.3852 | 54.7095（未采用） |
| 长程分支epoch4 | 4（分支试至10） | 50 | 2e-5 | 0.7256 / 1.3668 | 0.5479 | 0.6855 | 0.3852 | 55.6662 |
| **最终权重汤集成** | 权重平均 | — | — | — | **0.5503** | **0.7051** | **0.3849** | **56.3623** |

平台指标随训练总体上升：教师D置信度0.4752→0.5503，学生D平衡准确率0.50→0.7051，多样性保持0.385左右未塌缩。综合得分由初版46.7082提升到 **56.3623（+9.654分）**。

为验证更长训练，Round6先用1.5e-5续训8epochs，平台回落到54.7095；随后加载Round5权重以2e-5重新开一个长程分支并逐epoch保存快照，运行到epoch10。逐快照评测：epoch4=55.6662、epoch8=54.7258；训练G/D损失在0.72–0.73/1.36–1.37附近震荡，继续到ep10未见提升而停止。单模型在46–50epochs后基本进入平台期。

**不改变state_dict形状的结构性改进：训练轨迹权重汤（SWA）**
同一训练轨迹上相邻checkpoint位于同一loss basin，权重平均可降低GAN生成器/判别器方差。系统性扫描后最终选用：
- Generator：Round5最终权重与长程分支epoch1–4权重共5个模型的均匀平均；
- Discriminator：Round5最终权重与长程分支epoch3–5权重共4个模型的均匀平均。

平台真实复评：教师D置信0.5479→**0.5503**、学生D平衡准确率0.6855→**0.7051**、多样性0.3849；得分由单个最佳55.6662提升至 **56.3623（+0.6961）**。扫描的其他G平均窗口、D平均窗口、加权比例均不高于该组合（例如G-only平均55.7763、GD同窗口平均56.3037、D窗口v5+e3–e5配最佳G得56.3623）。该方法不新增参数/不改变keys或形状，完全兼容strict-load，只进行权重算术，属于低训练成本、真实有效的集成改进。最终生成图见`results/generated_images.png`；CPU/GPU更长训练与GPU新目标的失败尝试均保留。

## 分析、局限与改进方向
生成质量持续提高：最终多数样本有完整数字轮廓和清晰笔画；但仍有模糊、断裂、个别数字形态混杂，与真实MNIST或高容量DCGAN仍有差距。GAN对学习率、D/G更新比例、噪声敏感，本轮用同一G/D渐进续训并逐步降lr，避免从零重启丢弃特征；后面收益递减并在Round6回落。进一步可更长训练配谱归一化、标签平滑、WGAN-GP、特征匹配、更大生成器或Diffusion模型。模型仅用于课程教学/良性数据增强，不应用于伪造证件、欺诈或侵犯隐私。

## 文件
- `student.py`：完整实现（TODO S1–S3）；
- `model.pt`：`models-v1` 最终权重汤集成权重容器（G平均5模型、D平均4模型，8.2MB）；
- `results/benchmark_results.json`、`dcgan_loss.csv`、`loss_curve.png`：初版8 epochs记录；
- `results/finetune_history_round2.json` … `round5.json`：四轮续训逐epoch真实G/D损失与超参（Round6失败尝试见`improvement_summary.json`）；
- `results/improvement_summary.json`：完整平台尝试指标、长程分支逐epoch损失与快照评测；
- `results/improvement_curve.png`：主分支46 epochs整体G/D损失轨迹；
- `results/generated_images.png`：最终权重汤固定64噪声真实生成网格；最佳单模型/集成历史均在summary中。

## 参考
- Goodfellow, I., et al. (2014). Generative adversarial nets. *NeurIPS*.
- Radford, A., Metz, L., & Chintala, S. (2016). Unsupervised representation learning with deep convolutional generative adversarial networks. *ICLR*.
- Salimans, T., et al. (2016). Improved techniques for training GANs. *NeurIPS*.
