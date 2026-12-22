# B10 DQN CartPole（改进版：验证集最佳快照选择）

## 任务
在 Gymnasium `CartPole-v1` 倒立摆环境中训练深度 Q 网络（DQN）智能体，使杆尽可能久地保持平衡。状态4维连续观测，动作2个（左/右推），使用经验回放与目标网络稳定训练；评估时取贪心动作。

## 网络与算法
- Q网络 `DQN.network`：`Linear(4,128) → ReLU → Linear(128,128) → ReLU → Linear(128,2)`，17,410参数；
- ε-greedy：ε = ε_end + (ε_start−ε_end)·exp(−steps/ε_decay)，1.0→0.05；
- 经验回放容量10,000，batch size64，γ=0.99，Adam(lr=1e-3)；
- 每步以 MSE 拟合TD目标 `r + γ·max_a Q_target(s′,a)·(1−done)`（终止样本屏蔽自举），目标网络每10回合同步；
- **稳定性改进**：①修复模板中命令行ε参数未传回全局的问题；②每20个训练回合在独立的20个贪心验证种子上评估当前策略，保存平均回报最高的快照（`dqn_best_model.pth`），最终返回并导出最佳快照，而非盲目使用最后一轮权重。

## 改进前后结果
| 版本 | 训练配置 | 本地贪心评估 | 平台20回合平均Reward | 平台得分 |
| --- | --- | ---: | ---: | ---: |
| v1 初版 | 300回合，ε decay200，固定取最终权重 | 10回合平均294.60 | 270.25 | 54.05 |
| **v2 改进版（最终）** | 配置800回合，实际运行至340回合提前停止；ε decay500，每20回合验证20回合并保存最佳 | **100个独立测试种子全部500，平均500.0（min=max=500）** | **500** | **100** |

改进版训练日志显示：第20回合验证均值9.3，第140回合升至371.4，第220回合达到满分500.0（连续20个独立贪心测试回合全部500步），随后策略又出现波动（第240–340回合验证均值153–375），说明DQN在收敛后权重并不稳定。通过验证快照选择回滚到第220回合最佳权重后，本地另取100个测试种子（与验证种子不重叠）评估全部取得500满分，平台独立20回合评测平均Reward=500、最高500、得分100。这直观体现了早停/模型选择对深度强化学习的重要性。

## 文件
- `student.py`：完整实现（TODO S1–S4）及验证快照选择逻辑；
- `model.pt`：`state-dict-v1` 权重容器（最佳验证快照，episode220）；
- `results/dqn_results.json`、`dqn_metrics.csv`：最终指标与17个验证点历史；
- `results/reward_curve.png`：验证均值随训练回合变化曲线（可见峰值与后续波动）。

## 复现命令
```bash
python student.py --episodes 800 --eps-decay 500 --lr 0.001 --target-update 10 \
  --batch-size 64 --gamma 0.99 --seed 42 --eval-episodes 30 \
  --validate-every 20 --val-episodes 20 --output-dir results
```

## 参考
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
