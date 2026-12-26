"""33. 验证成功轨迹与回放 / Verified Trajectories and Replay

Tutorial ZH: [第 21 章](../docs/zh/part3-agentic-rl/ch21_agentic_coldstart.md)
Tutorial EN: [Chapter 21](../docs/en/part3-agentic-rl/ch21_agentic_coldstart.md)
Tutorial ZH: [第 25 章](../docs/zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md)
Tutorial EN: [Chapter 25](../docs/en/part3-agentic-rl/ch25_agentic_replay_hybrid.md)

概览 / Overview
用最终成功的轨迹做拒绝采样微调，再把回放模仿作为独立损失加入在线训练。
Fine-tune on verified successes, then add replay imitation as a separate online training term.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 33
"""

from torch import Tensor


def rft_loss(log_probs: Tensor, action_mask: Tensor, verified: Tensor) -> Tensor:
    """对最终成功的轨迹做 RFT。 / Apply rejection fine-tuning to verified trajectories.

    公式与步骤 / Formula & Steps:
        每条保留轨迹先求动作词元的平均负对数似然，再对轨迹等权平均。
        Average action-token NLL within each kept trajectory, then average those means equally.

    参数与形状 / Args & Shapes:
        log_probs 是对数概率，action_mask 标记动作，verified 表示最终成功。
        log_probs and bool action_mask: [B,T]; bool verified: terminal success [B].

    返回 / Returns:
        标量模仿损失。 / Scalar imitation loss.

    约束与边界 / Rules & Edge Cases:
        跳过失败轨迹和无动作行；观测不参与训练。无可用行时返回可导零。
        Exclude rejected episodes, empty action rows and observations. Return a differentiable
        zero if no row remains.

    提示 / Hint:
        成功补救也算成功，保留工具报错前的动作。 / For a successful recovery, keep actions
        on both sides of the tool error.
    """
    raise NotImplementedError("TODO 33a: verified trajectory RFT")


def hybrid_replay_loss(online_loss: Tensor, replay_log_probs: Tensor, replay_mask: Tensor,
                       verified: Tensor, weight: float) -> Tensor:
    """把回放模仿独立加入在线目标。 / Add replay imitation separately to the online objective.

    公式与步骤 / Formula & Steps:
        回放项沿用上面的轨迹等权归约。 / Use the trajectory-balanced RFT reduction above.
        L = online_loss + weight * replay_NLL.

    参数与形状 / Args & Shapes:
        online_loss 为已有标量损失，weight 为标量系数；回放输入与 RFT 一致。
        Precomputed scalar online_loss, scalar weight, replay_log_probs and bool replay_mask
        [B,T], bool terminal verified [B].

    返回 / Returns:
        两个策略分支均可求导的标量。 / Scalar loss with gradients through both policy branches.

    约束与边界 / Rules & Edge Cases:
        不把回放并入在线分组，也不修改传入的损失。 / Keep replay out of online groups and
        leave the supplied online loss unchanged.

    提示 / Hint:
        检查在线项的系数始终为 1。 / The coefficient of the online term stays at one.
    """
    raise NotImplementedError("TODO 33b: separate replay imitation")
