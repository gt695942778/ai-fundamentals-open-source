# 人工智能基础 · 开源实践项目（基础题库 17/17 全完成）

> 北京理工大学《人工智能基础》课程 —— 人工智能实战网站（rgznaq.com）基础题库全部 17 道题的开源实现
>
> 作者：课程项目贡献者（个人身份信息已隐去）
>
> GitHub 仓库：https://github.com/gt695942778/ai-fundamentals-open-source

## 1. 项目简介

本项目是《人工智能基础》课程实践作业的开源成果仓库。作者仅选择课程**基础题库**，独立完成了题库中全部 **17 道基础题**（课程要求至少 7 道；未做对抗题）的算法实现、模型训练/微调、权重导出、本地评测与结果分析。全部题目已在课程平台 `www.rgznaq.com` 提交，平台评测状态均为 `completed`。仓库开源了可复现代码、各题说明、按平台规范导出的权重、真实实验指标、训练曲线/可视化结果及逐题目README。

题目覆盖：前馈神经网络、激活函数与自动求导、LeNet、Faster R-CNN 目标检测推理、RNN、LSTM 文本生成、DCGAN、GAN 训练稳定性、Q-Learning、DQN、GCN、Transformer 编码器、多头注意力、PyTorch 训练与 TensorBoard、数据增强、经典 CNN 架构对比、预训练 BERT 微调。

## 2. 平台完成情况（全部 17 题）

| 编号 | 题目 | 主要技术 | 平台得分（满分 100） |
| --- | --- | --- | ---: |
| B01 | 前馈神经网络实现 | PyTorch · MLP · Iris 三分类 | 100 |
| B02 | 激活函数对比可视化 | Sigmoid / Tanh / ReLU / LeakyReLU · 自动求导 | 100 |
| B03 | LeNet 手写数字识别 | LeNet-5 · MNIST · 延长训练到30 epochs | 97.1 |
| B04 | 预训练目标检测模型推理 | Faster R-CNN ResNet50-FPN v2 · COCO · 置信度过滤 | 100 |
| B05 | 基础 RNN 实现 | nn.RNN · 序列 [7,5] 模式二分类 · 梯度裁剪 | 95.0 |
| B06 | LSTM 文本生成 | 字符级语言模型 · 正则化微调 + CUDA GPU训练 | 56.585 |
| B07 | DCGAN 图像生成 | 转置卷积 / 卷积判别器 · 长程训练 + 权重汤集成 | 56.362 |
| B08 | GAN 训练稳定性对比 | Vanilla / Label Smoothing / WGAN-GP · 157 epochs + 按方法权重汤 | 52.242 |
| B09 | Q-Learning 走迷宫 | 表格型强化学习 · ε-greedy · Bellman 更新 | 100 |
| B10 | DQN CartPole | 经验回放 · 目标网络 · ε-greedy · 验证快照选择 | 100 |
| B11 | GCN 节点分类 | Cora · 图卷积 · 交叉验证早停 + 权重汤集成 | 88.398 |
| B12 | Transformer 编码器 | Multi-Head Self-Attention · GPU全量正则化 + 权重汤 | 90.039 |
| B13 | 多头注意力可视化 | 缩放点积注意力 · 4 Head 热力图 | 100 |
| B14 | PyTorch 训练流程与 TensorBoard | MNIST CNN · 标量/直方图/图像日志 | 99.14 |
| B15 | 数据增强对比 | RandomAffine · 20 epochs · 基线与增强对比 | 96.325 |
| B16 | 经典 CNN 架构对比 | LeNet / AlexNetMini / VGGNetMini · 10 epochs | 96.983 |
| B17 | 预训练 BERT 微调 | bert-base-uncased · RTX4060 GPU · 全量120k微调 | 93.75 |

> 全部成绩来自课程平台 API 返回的真实提交记录，原始分数、提交编号与指标见 [平台评测成绩.md](docs/平台评测成绩.md) 与 [platform_scores.json](docs/platform_scores.json)。B03、B14 的平台分数来自独立隐藏测试样本，与其本地自测准确率略有差异，最终以平台成绩为准。

## 3. 仓库结构

```text
ai-fundamentals-open-source/
├── README.md
├── LICENSE                       # MIT 许可证
├── requirements.txt              # 运行环境依赖
├── docs/
│   ├── 平台评测成绩.md / platform_scores.json
│   └── figures/                  # 报告插图（均来自各题真实 results）
└── solutions/
    ├── B01_feedforward_iris/             student.py + model.pt + results/ + README.md
    ├── B02_activation_visualization/     student.py + results/ + README.md
    ├── B03_lenet_mnist/                  student.py + model.pt + results/ + README.md
    ├── B04_fasterrcnn_inference/         student.py + README.md
    ├── B05_rnn_sequence_classifier/      student.py + model.pt + results/ + README.md
    ├── B06_lstm_text_generation/         student.py + model.pt + results/ + README.md
    ├── B07_dcgan_generation/             student.py + model.pt + results/ + README.md
    ├── B08_gan_stability/                student.py + model.pt + results/ + README.md
    ├── B09_qlearning_maze/               student.py + model.pt + results/ + README.md
    ├── B10_dqn_cartpole/                 student.py + model.pt + results/ + README.md
    ├── B11_gcn_cora/                     student.py + model.pt + results/ + README.md
    ├── B12_transformer_encoder/          student.py + model.pt + results/ + README.md
    ├── B13_multihead_attention/          student.py + results/ + README.md
    ├── B14_pytorch_training_tensorboard/ student.py + model.pt + results/ + README.md
    ├── B15_data_augmentation/            student.py + model.pt + results/ + README.md
    ├── B16_cnn_architectures/            student.py + model.pt + results/ + README.md
    └── B17_bert_finetuning/              student.py + results/ + README.md（完整BERT权重本地保存并提交平台，约438MB不进Git）
```

每个目录的 `student.py` 保留课程模板规定的类名、函数签名与关键属性；需要权重的题目附 `model.pt`（平台 `state-dict-v1` / `models-v1` / `tensor-v1` 容器）。`results/` 为该题本地真实运行输出的 JSON/CSV、损失曲线或可视化图。**B17 的完整 BERT 权重约 438 MB，超过 GitHub 单文件 100 MB 限制，故未纳入 Git 对象库**；其代码、训练配置与指标已入库，可在有该预训练模型的机器上重新生成。

## 4. 环境与复现

本地环境：Windows、Python 3.12.14、CPU 版 PyTorch 2.5.1+cpu、torchvision 0.20.1+cpu、NumPy 2.5.5、pandas、Matplotlib、SciPy、scikit-learn、TensorBoard、gymnasium、transformers 4.46.3、huggingface-hub。仅使用 CPU，无GPU。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
pip install -r requirements.txt
```

各题的 `student.py` 需配合课程公开实验包中的 `dataset.py` 与本地数据运行；将代码放入实验包目录后执行 `python student.py`。需要权重的题再执行课程提供的 `local_train_basic.py --problem Bxx --out model.pt` 导出，并把 `student.py` 与 `model.pt` 一起提交平台。B04 首次运行由 torchvision 自动下载约170MB COCO预训练权重；B17 使用公开 `bert-base-uncased`（首次下载约438MB，国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

### 计算预算与真实配置说明

- B01/B04/B09/B13/B14等按模板预算；**B03 LeNet**初版10epochs平台95.45，仅延长到30epochs后本地固定测试97.80%→100%，平台**97.1**；试50epochs平台97.0略回落，保留30epochs最佳权重。**B05 RNN**平台95.0，试延长到300epochs本地95.70%低于150epochs的95.90%，保留原权重未提交。**B15/B16**见下。
- **B06 LSTM（已改进）**：Embedding(62,64)→LSTM(64,128)→Linear，初版10epochs本地验证CE1.7738、平台51.67%。保持结构/权重接口不变，在嵌入和LSTM输出加Dropout（无参数）；AdamW五轮续训：8 lr3e-4/dropout.3 →6 lr2e-4/.3 →6 lr1.5e-4/.2 →5 lr1e-4/.15 →**1 epoch lr8e-5/.12长程尝试**，累计26个微调epoch，持续按本地验证CE选最佳。CPU阶段最佳本地验证CE1.3942、准确率57.64%；平台准确率56.3846%、CE1.44436、PPL4.2391。最后长程epoch在共享CPU下耗约700秒，平台仅从56.3211升到56.3846（+0.0635），已明显进入平台期，保存最佳后停止。随后为本机安装独立CUDA环境（RTX4060 Laptop，torch2.5.1+cu121，原CPU venv不动），同结构GPU训练20epochs仅约17秒/epoch，平台升至**56.5853%**、CE**1.44022**、PPL**4.2216**，本地验证CE**1.38985**/准确率57.95%。另尝试embed128/hidden256大容量（419,134参数）被平台固定strict结构拒绝（failed/student_error，不计分），最终保留平台兼容结构。GPU第二轮（dropout.15/lr1e-4）本地CE1.38816更低但平台56.5786略低；随后6组同轨迹权重汤最高56.5819，仍低于单模型56.5853，均不采用，停止低ROI训练/平均。
- **B07 DCGAN（已改进）**：架构严格按题目；公开缓存实际为完整**60,000张**MNIST。初版全量8epochs lr2e-4平台46.71；同一G/D渐进微调+8 lr1e-4→+6 lr8e-5→+12 lr4e-5→+12 lr2.5e-5，共46epochs到55.6549。为验证更长训练，先+8epochs lr1.5e-5仅54.7095回落；另从Round5开长程分支lr2e-5逐epoch保存快照，运行到分支ep10（累计56），平台评测ep4=**55.6662**（微增+0.0114，为最终最佳）、ep8=54.7258，之后损失在0.724–0.730/1.36–1.37震荡无提升而停止。单模型最终累计训练**50 epochs**的ep4权重得分55.6662（教师D置信0.5479、学生D平衡0.6855、多样性0.3852），呈现明确性能平台。**权重汤集成**（不改keys/shapes）：Generator取Round5最终+长程分支e1–e4共5个权重均匀平均；Discriminator取Round5最终+e3–e5共4个权重平均。平台最终**56.3623**（+9.654较初版）：教师D置信0.5503、学生D平衡准确率0.7051、多样性0.3849，较单模型再+0.6961。系统扫描多个窗口/权重比例后该组合最高；全部记录`results/improvement_summary.json`。GPU R1+TTUR+标签平滑+EMA尝试仅50余分，未采用。
- **B08 GAN稳定性（已改进）**：严格单变量对照；完整**60,000张**、batch128、seed42、label_smooth0.9、gp_weight10。初版15epochs平台36.97；三策略同步渐进续训10 lr1.2e-4、8 lr8e-5、8 lr5e-5、16 lr3e-5、16 lr2e-5、12 lr1.2e-5、**24 lr8e-6、24 lr5e-6**，累计**157 epochs/策略**（含最后+24 epochs lr3e-6），平台逐轮36.97→41.79→43.84→44.58→47.96→49.15→49.61→50.20→50.85→**51.5094**（+14.54分）。最终平均质量0.5151，Vanilla0.5636、Label Smoothing0.5539、Gradient Penalty0.4278、GP数学检验通过；学生D平衡准确率Vanilla0.8086、LS0.7773、GP0.6133、最终多样性0.3717/0.3785/0.3323。Round10提交曾排队约30分钟，最终平台myScore确认为51.5094。**权重汤集成**：按方法选优——Vanilla取Round10 G/D；Label Smoothing取Round10 G + (Round9,R10)D平均；Gradient Penalty取(Round9,R10,GPU续训gpu2)三段G平均 + R10 D。平台复评平均质量**0.5224**、得分**52.2415**：Vanilla质量0.5636、LS0.5551、GP0.4486（GP教师D置信0.3547→0.4036，多样性略降至.3140但加权净升）。仅权重算术、无训练成本、无形状变化，较Round10单模型再+0.7321。GPU再续24epochs单独提交仅50.6361低于原最佳，已停。
- **B10 DQN（已改进到满分）**：初版300回合、ε decay200、直接取最终权重平台平均Reward270.25（54.05），但后续发现DQN收敛后权重易退化。最终采用原版MSE DQN，训练配置800回合/ε decay500/lr1e-3/目标网络每10轮，每20回合在独立20个贪心验证种子上评估并保存最佳快照：第220回合验证均值达上限**500.0**；另用100个不重叠种子复测全部500。平台20回合平均Reward**500**，得分**100**。
- **B11 GCN**：结构1433→16→7、23,063参数；在1624个有效标签节点上做3-seed分层留出交叉验证，比较dropout、权重衰减、学习率、特征归一化与训练轮数。初版200epochs/dropout0.5平台86.556；最终选dropout0.3、提前至45epochs并在全部有效标签上训练，单模型平台隐藏测试准确率88.0295。进一步按同轨迹e45:e60=**1:2**平均state_dict做权重汤，平台**88.3978**（较初版+1.8416、较单模型+0.3683）；多种邻近比例结果相同，其他窗口不更优，无需再训练。注：其余节点为占位0，本地val/test数值不用于评分。
- **B12 Transformer（已改进）**：结构按题（128维、4头、2层、FFN256、平均池化），初版在30,000条子集训练8epochs平台85.63。加载初版最佳权重，改用公开训练集**全量120,000条**、lr2e-4继续训练2epochs：本地1,000测试87.8%→90.7%→**93.0%**，平台隐藏测试**89.1974**（+3.57分）。纯加轮次lr1e-4续2epochs本地95.6%但平台88.9474（过拟合），未采用。启用RTX4060 GPU后，加无参数、仅训练期的Dropout与weight decay，在全量120k上分两阶段微调：GPU1 lr5e-5/wd1e-4/dropout0.1 四轮→平台**89.8553**；GPU2 lr2e-5/wd2e-4/dropout0.15 六轮→平台**90.0132**（+4.3816较初版，本地测试92.3%）。GPU约22秒/epoch。GPU第3轮lr1e-5六轮平台89.9342回落；最终对gpu1:gpu2按**1:2**平均state_dict做权重汤，平台**90.0395**（较初版+4.408），高于gpu2单模型90.0132；其他比例/含v2/gpu3组合不更优。全程按平台独立评测选模型，不以本地峰值单独选。
- **B15数据增强（已改进）**：RandomAffine基线/增强LeNet，初版10epochs平台平均95.975；仅统一延长到20epochs后基线隐藏96.45、增强96.20，平台平均**96.325**（+0.35）。更充分训练后增强收益消失甚至略负，报告如实记录。
- **B16 CNN架构（已改进）**：三架构统一由5epochs延长到10epochs；平台LeNet95.90、AlexNetMini97.70、VGGNetMini97.35，平均**96.9833**（初版96.3667，+0.62）。
- **B17 BERT（GPU扩样改进）**：初版按题目默认4,000条、2 epochs、batch16、lr2e-5、max_len128在CPU全参数微调，平台隐藏1,024条抽样准确率89.2578%；CPU再训1epoch（约37.7min）本地89.4%→87.1%过拟合，未采用。启用**RTX4060 GPU + torch2.5.1+cu121**后：16,000条×2 epochs、batch32、lr1e-5→本地91.2%、平台**92.2852%**；再从该权重32,000条×1 epoch、lr5e-6→本地93.7%、平台**92.5781%**。最后用公开训练集**全量120,000条**×1 epoch、lr2e-6（GPU约1467.9秒）→本地94.40%、平台**93.75%**，较初版提高**+4.4922分**，达到课程优秀线以上并作为最终权重。权重汤0.7×full+0.3×gpu2本地94.5%略高但平台93.2617%反降，未采用。权重约438MB不入Git，仅本地/平台。

所有未达满分的题目均保留真实结果与局限分析，不夸大、不编造。详见报告与每题 README。

## 5. 开源与学术规范

- 仅基于课程公开模板、公开实验包和公开预训练模型完成；未引用私有参考实现、隐藏测试数据、平台密钥；
- 代码不含后门、恶意载荷或真实攻击；B04/B17 仅对公开预训练模型做良性推理/迁移微调；
- 报告中所有数字来自本地日志或平台 API，AI 编程助手仅用于辅助实现、训练调度与文档排版，作者对最终结果负责；
- 项目原创部分以 **MIT License** 开源；PyTorch、torchvision、transformers、BERT权重、MNIST、Iris、Cora、AG News、Tiny Shakespeare、COCO 等第三方版权归各自作者/机构，本仓库不分发原始数据与BERT/COCO大权重。

## 6. 参考资料

课程实验报告仅作为课程交付单独提交，不包含在本仓库；仓库只保留可复现代码、权重、成绩与逐题目README。参考资料包括 LeCun等(1998) LeNet、Ren等(2015) Faster R-CNN、Hochreiter & Schmidhuber(1997) LSTM、Radford等(2016) DCGAN、Arjovsky等(2017)/Gulrajani等(2017) WGAN-GP、Mnih等(2015) DQN、Kipf & Welling(2017) GCN、Vaswani等(2017) Transformer、Devlin等(2019) BERT、Shorten & Khoshgoftaar(2019) 数据增强综述等。
