"""32. 多轮 REINFORCE 更新 / Multi-Turn REINFORCE Update

Tutorial ZH: [第 19 章](../docs/zh/part3-agentic-rl/ch19_agentic_environments.md)
Tutorial EN: [Chapter 19](../docs/en/part3-agentic-rl/ch19_agentic_environments.md)

概览 / Overview
独立完成一条轨迹的采样与训练，不导入其他练习。
Collect and train on one episode in a standalone implementation. Do not import other exercises.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 32
    POSTTRAINLAB_TARGET=reference bash run-test 32
"""

import torch
import torch.nn.functional as F


def agentic_step(actor, optimizer, env, generator, *, max_turns, gamma=1.):
    """在给定 CPU 环境中执行一次 REINFORCE 更新。 / Run one REINFORCE episode on CPU.

    公式与步骤 / Formula & Steps:
        无梯度采样：重置一次取得初始观测 ID，每轮输入完整交替历史，从末位分布抽一个动作。
        Collect without gradients. Reset once for an observation ID. Feed the full alternating
        history each turn and sample via torch.multinomial(probs, 1, generator=generator).
        env.step(int_action) -> (observation_id, reward, terminated, truncated).
        保留末次观测。固定整段历史，用一次可导的教师强制前向计算动作分数，不重新采样。
        观测只作为后续动作的上下文，不作为训练目标。
        Keep the final observation. Teacher-force the fixed sequence in one differentiable
        forward. Observations condition later actions but are never prediction targets.
        从后向前算回报，最小化负加权和；反传前清空梯度，优化器只执行一次。
        G_t = reward_t + gamma * G_(t+1); minimize -sum_t G_t log p(action_t | history_t).
        Clear gradients before backward and step the optimizer once.

    参数与形状 / Args & Shapes:
        actor 是确定性因果模型，optimizer 更新其参数；env 提供观测，generator 控制采样。
        Causal actor: IDs [1,L] -> logits [1,L,V], dropout disabled. max_turns is the action
        budget; gamma is the scalar discount (default 1).

    返回 / Returns:
        实际执行 K 轮，返回脱离计算图的历史、回报和更新前损失。
        Detached tuple for K turns: history [1,2K+1], returns [K], scalar pre-step loss.

    约束与边界 / Rules & Edge Cases:
        max_turns < 1 抛出 ValueError。任一标志或预算耗尽即停。动作 0 不是 EOS，截断也用零自举。
        Raise ValueError for max_turns < 1. Stop on either flag or after max_turns actions,
        whichever comes first. Action 0 is ordinary, not EOS. Bootstrap with zero even at truncation.
        即使输出为半精度，概率、分数和损失也用单精度。
        Compute probabilities, scores and loss in float32 even for fp16/bf16 logits.

    提示 / Hint:
        观测位置预测下一动作。 / In the shifted sequence, position 2t predicts action 2t+1.
    """
    if max_turns < 1:
        raise ValueError("Expected a positive turn budget")
    history = torch.tensor([[env.reset()]])
    rewards = []
    with torch.no_grad():
        for _ in range(max_turns):
            probs = actor(history)[:, -1].float().softmax(-1)
            action = torch.multinomial(probs, 1, generator=generator).item()
            obs, reward, done, truncated = env.step(action)
            history = torch.cat((history, torch.tensor([[action, obs]])), dim=1)
            rewards.append(reward)
            if done or truncated:
                break
    optimizer.zero_grad(set_to_none=True)
    # Even positions predict the following odd-position action IDs.
    logits = actor(history[:, :-1])[0, ::2].float()
    logp = logits.log_softmax(-1).gather(1, history[0, 1::2, None]).squeeze(1)
    returns = logp.new_empty(len(rewards))
    # This episode estimator uses zero bootstrap even at a time limit.
    future = 0.
    for i in reversed(range(len(rewards))):
        future = rewards[i] + gamma * future
        returns[i] = future
    loss = -(logp * returns).sum()
    loss.backward()
    optimizer.step()
    return history, returns, loss.detach()
