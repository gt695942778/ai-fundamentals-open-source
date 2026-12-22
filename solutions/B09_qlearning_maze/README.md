# B09 Q-Learning 走迷宫

## 任务
在 12×12 网格迷宫（144 个状态、4 个动作：上/右/下/左）中，用表格型 Q-Learning 从起点学习到达终点的策略。训练 2,000 回合，每回合最多 200 步；训练结束后关闭探索，以贪心策略提取路径。

## 算法
每个状态–动作对的 Q 值按 Bellman 最优方程迭代：

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') \cdot \mathbb{1}_{\neg done} - Q(s,a) \right]
$$

- 学习率 $\alpha=0.1$，折扣因子 $\gamma=0.95$；
- 行为策略为 ε-greedy：以概率 ε 随机探索，否则在 Q 值并列最优的动作中随机选一个；
- ε 每回合按 $\epsilon \leftarrow \max(\epsilon_{min}, \epsilon \cdot \epsilon_{decay})$ 衰减，初始 1.0，最小值 0.05，衰减率 0.995；
- 终止状态不进行下一步自举（`target = reward`）；
- `training=False` 时完全关闭探索，按 Q 表贪心选动作；路径提取时若同一状态访问超过 4 次则判定陷入循环。

## 本地训练结果（seed=42，2000 回合）
| 指标 | 前 100 回合 | 末 100 回合 |
| --- | ---: | ---: |
| 平均累计奖励 | -349.86 | **75.78** |
| 平均步数 | 154.50 | 23.14 |
| 到达终点成功率 | — | **100%** |

全程成功率 97.60%，最终 ε=0.05，Q 表形状 144×4，非零项 336。贪心路径成功到达终点，长度 **22 步**；平台 BFS 校验最短路亦为 22 步，因此最短比例 = 1，平台得分 **100**。

## 文件
- `student.py`：完整实现（TODO S1 choose_action、S2 update、S3 decay_epsilon）；
- `model.pt`：`tensor-v1` 容器，内含 `q_table` 张量（144×4）；
- `results/qlearning_results.json`、`qlearning_metrics.csv`；
- `results/reward_curve.png`、`steps_curve.png`：训练过程曲线；
- `results/maze_solution.png`：最优路径可视化；
- `results/best_path.txt`、`policy.txt`：路径与贪心策略。

## 参考
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
