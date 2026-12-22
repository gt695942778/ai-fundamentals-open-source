# B17 预训练 BERT 微调（AG News · GPU扩样训练改进版）

## 任务
加载公开预训练 `bert-base-uncased`（109,485,316参数），接 BertModel + Dropout(0.3) + Linear(768→4) 分类头；实现Tokenizer分词、attention_mask、池化输出与端到端AdamW微调。权重约438MB，超过GitHub单文件100MB限制，因此本目录只保存可复现代码与指标/历史，不保存大权重；最终权重保存在本地工作区并上传平台。

## 初版CPU训练
按课程默认：从AG News公开训练集抽4,000条、batch16、epochs2、lr2e-5、max_len128、seed42，CPU全参数微调。本地1,000条测试：86.00%→89.40%；平台从隐藏7,600条中按sampling_seed=42抽1,024条评测：**89.2578%**。CPU每epoch耗时很长。另试CPU再训1epoch（约37.7分钟），本地89.4%→87.1%过拟合，未采用。

## GPU环境与改进过程
发现本机有**NVIDIA GeForce RTX 4060 Laptop GPU（8GB，驱动支持CUDA12.6）**，但原工作环境为torch2.5.1+cpu。因此复制独立环境安装**torch2.5.1+cu121 / torchvision0.20.1+cu121**，原CPU环境保持不动。固定题目要求的BERT结构（strict-load不变），在GPU上用AdamW、batch32继续训练：

| 阶段 | 训练数据 | epochs | lr | 本地1,000条测试 | 平台隐藏1,024条 | 相对初版 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 初版CPU | 4,000 | 2 | 2e-5 | 89.40% | 89.2578% | — |
| GPU1（增数据） | 16,000 | 2 | 1e-5 | 88.10→91.20% | **92.2852%** | +3.0273 |
| GPU2（再扩数据+降lr） | 32,000 | 1 | 5e-6 | **93.70%** | **92.5781%** | **+3.3203** |
| **GPU全量最终** | **120,000** | **1** | **2e-6** | **94.40%** | **93.75%** | **+4.4922** |

GPU1从初版权重启动，先在16k上训练2epochs；随后从GPU1权重以更低学习率在32k上再1epoch，本地由91.2%提高到93.7%，平台由92.2852%提高到92.5781%；最后用完整 **全部120,000条** 公开训练样本、lr2e-6在GPU上训练1epoch（1467.9秒），本地1,000条测试升至 **94.40%**，平台隐藏1,024条抽样评分升至 **93.75%**，达到课程优秀线以上，并作为最终权重。最终平台得分较初版89.2578提高 **+4.4922分**。按GPU实测，16k×2epochs约9分钟，32k×1epoch约8分钟，全量120k×1epoch约24.5分钟；相比CPU每epoch约半小时量级，增幅明显。全部真实loss/accuracy历史保存于`results/finetune_history_gpu1.json`、`finetune_history_gpu2.json`、`finetune_history_gpu_full.json`，汇总见`results/improvement_summary.json`。

## 分析、局限与后续
- 更多样化公开训练样本 + 较低lr显著改善泛化；仅堆同4000样本会过拟合。
- 本地1,000条测试与平台隐藏1,024条抽样不完全一致，但两阶段方向一致；GPU2本地提升、平台也提升，因此最终采用。
- 权重汤/模型集成尝试：全量权重与GPU2权重按0.7:0.3平均后本地94.5%（略高于全量94.4%），但平台隐藏仅93.2617%，低于全量93.75%，故不采用、保留全量最佳。BERT全参数权重平均的隐藏泛化收益未获平台证实；其它比例/等权平均本地也未超过94.4%。
- BERT全参数微调参数109M，显存/算力需求较高；进一步可尝试在更多数据（如全量120k）上低lr训练、层冻结/LoRA、warmup+权重衰减、多个seed权重平均（权重平均需同架构）、或RoBERTa/DeBERTa；必须以独立隐藏评测/交叉验证选模型，避免用公开本地测试过拟合。
- 预训练模型仅用于课程良性文本分类迁移，须遵守模型卡许可，注意数据偏见与隐私。

## 文件与复现
- `student.py`：完整题目实现与训练入口；`results/bert_finetune_results.json`、`loss_curve.png`：初版CPU记录；
- `results/finetune_history_gpu1.json`、`finetune_history_gpu2.json`、`improvement_summary.json`：GPU阶段真实训练历史与平台成绩；
- 本地大权重：`work/solutions/B17/model_full120k.pt`（最终平台最高93.75）；仓库README及报告记录限制，不纳入Git大文件。
- GPU训练脚本在工作区`tools/finetune_B17_long.py`（支持`--device cuda`、数据量、lr、batch等参数）。

## 参考
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
- Sun, C., et al. (2019). How to fine-tune BERT for text classification? *arXiv:1905.05583*.
