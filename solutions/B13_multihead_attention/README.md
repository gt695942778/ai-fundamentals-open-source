# B13 多头注意力可视化（Multi-Head Self-Attention）

## 任务
实现 `embed_dim=128, num_heads=4, head_dim=32` 的多头自注意力，对 10 个 token 的嵌入序列做前向计算，返回 `[B,10,128]` 输出与 `[B,4,10,10]` 注意力权重，并绘制 4 个 Head 的热力图。无训练，参数为随机初始化（seed 42）。

## 计算过程
1. **线性映射**：$Q=XW_Q,\ K=XW_K,\ V=XW_V$，四个 `nn.Linear(128,128)` 含偏置，共 66,048 参数；
2. **分头**：`view(B, -1, H, D_head).transpose(1, 2)` 得到 `[B,H,L,D_head]`；
3. **缩放点积注意力**：
   $$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
   其中 $d_k=32$，softmax 沿最后的 Key 维，每个 Query 行的权重和为 1；
4. **合头与输出映射**：`transpose(1,2).contiguous().view(B,L,E)` 后经 `out_linear` 输出 `[B,10,128]`。

题目以确定性随机种子与固定输入校验数值，因此实现需严格遵循指定的 `view/transpose`、缩放因子与 softmax 维度。

## 本地运行结果
| 指标 | 数值 |
| --- | ---: |
| 输出形状 / 注意力形状 | `[1,10,128]` / `[1,4,10,10]`，均正确 |
| 行和最大绝对误差 | 1.19e-07 |
| 行和平均绝对误差 | 2.98e-08 |
| 行和是否全部接近 1 | 是 |
| Head 两两平均绝对差（min/avg/max） | 0.0362 / 0.0384 / 0.0422 |
| 平台检查项 | **5/5 全部通过** |
| 课程平台得分 | **100** |

各 Head 的最高关注位置：Head1 `data→models` (0.237)；Head2 `representations→from` (0.212)；Head3 `data→from` (0.205)；Head4 `deep→data` (0.262)。不同 Head 的最高关注关系与权重分布不同，体现了多头机制在不同表示子空间提取不同关系的能力。由于参数未训练，这里的权重只反映随机初始化下的计算行为，并不构成语义结论。

## 文件
- `student.py`：完整实现（TODO S1 分头、S2 缩放点积、S3 合头输出）；
- `results/attention_head_1.png` ~ `attention_head_4.png`：4 个 Head 热力图；
- `results/attention_benchmark_results.json`、`attention_results.csv`：形状、行和误差、Head 差异与最高关注位置。

## 参考
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR*.
