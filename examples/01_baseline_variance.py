"""Part I: compare unbiased estimators on the same Bernoulli draws."""

import torch

from _loader import load_topic

rl = load_topic("03_reinforce")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Enumerate the exact population, not the Monte Carlo evaluation batches.
    population = torch.tensor([0] * 9 + [1])
    p = population.double().mean()
    rewards = torch.tensor([5., 7.], dtype=torch.double)
    scores = population - p
    mean = rewards[population].mean()
    optimal = rl.optimal_baseline(rewards[population], scores[:, None])

    draws = torch.randint(10, (8192, 64))
    print("I  基线与方差 / Baselines and variance   p(1)=0.1   R=(5, 7)")
    print("上升梯度 / Ascent gradient wrt logit   8192 batches x 64")
    print("Baseline          b      Exact     MC mean     Variance")
    for name, b in [("Raw", 0.), ("Mean", mean.item()), ("Score-weighted", optimal.item())]:
        # One independent logit per population entry gives all ten ascent gradients.
        logits = p.logit().repeat(10).requires_grad_()
        logs = torch.nn.functional.logsigmoid(logits * (2 * population - 1))[:, None]
        loss = rl.reinforce_loss(logs, torch.ones_like(logs, dtype=torch.bool),
                                 rewards[population], b)
        gradients = -torch.autograd.grad(loss, logits)[0] * population.numel()
        estimates = gradients[draws].mean(1)
        print(f"{name:<15} {b:4.1f} {gradients.mean():10.4f} {estimates.mean():11.4f}"
              f" {estimates.var():12.7f}")
    print("期望不变；此例最优基线使两个动作的梯度相同。")
    print("Same expectation. Here the optimal baseline makes both gradients identical.")


if __name__ == "__main__":
    main()
