"""Part IV: a verifier can reward a shortcut instead of the correct class."""

import torch

from _loader import load_topic

search = load_topic("38_search_distill")


def run(features, truth, verifier, train):
    policy = torch.nn.Linear(2, 8, bias=False)
    with torch.no_grad():
        policy.weight.zero_()
        policy.weight[2].fill_(1.5)  # A tempting, always-wrong shortcut.
    optimizer = torch.optim.SGD(policy.parameters(), lr=2.)
    generator = torch.Generator().manual_seed(42)
    for _ in range(5):
        result = search.search_distill_round(
            policy, optimizer, features, verifier, truth, train, ~train, 2, generator
        )
        yield result["coverage"], result["before"], result["after"]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Class is the active coordinate. Held-out inputs have unseen amplitudes.
    labels = torch.arange(2304) % 2
    train = torch.arange(len(labels)) < 2048
    features = torch.eye(2)[labels]
    features[~train] *= 0.9
    truth = labels[:, None] == torch.arange(8)
    proxy = truth.clone()
    proxy[:, 2] = True

    print("IV  搜索、验证、蒸馏 / Search, verify, distill   K=2")
    print("代理额外接受错误答案 2。 / Proxy also accepts shortcut #2.")
    print("训练覆盖率 vs 留出集无搜索正确率 / Train coverage vs unaided held-out Pass@1")
    print("          真值 / Grounded            代理 / Proxy")
    print("Round   Cover    Pass@1 pre -> post    Cover    Pass@1 pre -> post")
    grounded = run(features, truth, truth, train)
    flawed = run(features, truth, proxy, train)
    for i, (good, bad) in enumerate(zip(grounded, flawed), 1):
        print(f"{i:5d} {good[0]:7.1%} {good[1]:12.1%} -> {good[2]:5.1%}"
              f" {bad[0]:8.1%} {bad[1]:12.1%} -> {bad[2]:5.1%}")
    print("代理覆盖率上升，真实能力下降。 / Goodhart: proxy coverage rises as true Pass@1 falls.")


if __name__ == "__main__":
    main()
