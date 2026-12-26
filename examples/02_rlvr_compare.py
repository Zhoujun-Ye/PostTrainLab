"""Part II: separate length normalization from ratio clipping."""

import torch

from _loader import load_topic

grpo = load_topic("15_grpo")
variants = load_topic("20_rlvr_variants")


def magnitude(loss, new):
    return torch.autograd.grad(loss, new)[0].abs()[0]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    rewards = torch.tensor([[1., 1., 0., 0.]])
    lengths = torch.tensor([[2, 16, 2, 16]])
    mask = torch.arange(16) < lengths[..., None]
    old = torch.full(mask.shape, -2.)
    new = old.clone().requires_grad_()
    adv = grpo.group_advantages(rewards)
    loo = grpo.rloo_advantages(rewards)
    centered = rewards - rewards.mean(-1, keepdim=True)

    print("II  长度偏差 / Length bias   2 + 2 = ?")
    print("短答和长答各一对 / Short (2) and long (16): correct 4, wrong 5")
    print("优势与每词梯度 / Advantage and |dL/d log p| at r=1")
    print("Method       A(right)  A(wrong)     Short      Long   Short/Long")
    for name, credit, loss in [
        ("GRPO", adv, grpo.grpo_loss(new, old, mask, adv, 0.2)),
        ("RLOO", loo, grpo.rloo_loss(new, mask, loo)),
        ("Dr. GRPO", centered, variants.dr_grpo_loss(new, old, mask, rewards, 0.2, 16)),
    ]:
        short, long = magnitude(loss, new)[:2, 0]
        print(f"{name:<12} {credit[0, 0]:+8.3f} {credit[0, 2]:+9.3f}"
              f" {short:10.5f} {long:9.5f} {short / long:10.1f}x")
    print("只有 GRPO 按回答长度取平均。 / Only GRPO here divides by response length.")

    # Two positive-advantage probes in the long correct completion.
    ratios = torch.ones_like(old)
    ratios[0, 1, :2] = torch.tensor([1.3, 1.8])
    new = (old + ratios.log()).requires_grad_()
    keep = variants.informative_groups(rewards.bool())
    seq_ratio = ratios[0, 1].log().mean().exp()
    print(f"\n长正确回答 / Long correct answer   sequence ratio={seq_ratio:.3f}")
    print("裁剪后每词梯度 / Token gradient magnitude after clipping")
    print("Method          Upper     r=1.30    r=1.80")
    for name, cap, loss in [
        ("PPO/GRPO", 1.2, grpo.grpo_loss(new, old, mask, adv, 0.2)),
        ("DAPO", 1.4, variants.dapo_loss(new, old, mask, adv, keep, 0.2, 0.4)),
        ("GSPO (seq)", 1.2, variants.gspo_loss(new, old, mask, adv, 0.2)),
        ("CISPO", 1.4, variants.cispo_loss(new, old, mask, adv[..., None].expand_as(new), 1.4)),
    ]:
        first, second = magnitude(loss, new)[1, :2]
        print(f"{name:<15} {cap:5.2f} {first:10.5f} {second:9.5f}")
    print("GSPO 看整句；CISPO 截断权重，梯度仍在。")
    print("GSPO clips the sequence. CISPO caps a detached weight, not the gradient.")


if __name__ == "__main__":
    main()
