"""Part III: who receives the update, and how much?"""

import torch

from _loader import load_topic

rollout = load_topic("31_agentic_rollout")
objectives = load_topic("34_agentic_objectives")
diagnostics = load_topic("35_agentic_diagnostics")


def transcript(task, query):
    # Whitespace tokens; observations follow the action that triggered them.
    spans = [
        (0, -1, f"Find the total for {task}"),
        (1, 0, query),
        (2, 0, "row id amount status ok " * 48),
        (1, 1, "sum amounts"),
        (2, 1, "checking subtotal " * 32 + "result 42"),
        (1, 2, "answer 42"),
    ]
    return torch.tensor([(role, turn) for role, turn, span in spans for _ in span.split()])


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    tasks = [transcript("sales", "fetch sales"),
             transcript("returns", "fetch returns " + "include details " * 24)]
    roles, turns = torch.nn.utils.rnn.pad_sequence(
        tasks, batch_first=True, padding_value=3
    ).unbind(-1)
    actions = rollout.action_mask(roles)
    stdout = roles == 2
    print("III  观测掩码 / Observation masking   |dL/d log p|")
    print("两项任务，各三轮 / Two tasks, three turns each: fetch, sum, answer")
    print("Mask      Action mass    Tool mass    Tool share")
    # Pair successful and failed trajectories per task. Only stdout eligibility changes.
    old = torch.full((2, 2, roles.size(1)), -2.)
    outcomes = torch.tensor([[1., 0.], [1., 0.]])
    for name, valid in [("OFF", actions | stdout), ("ON", actions)]:
        new = old.clone().requires_grad_()
        loss = objectives.mt_dapo_loss(
            new, old, valid[:, None].expand_as(old), turns[:, None].expand_as(old),
            outcomes, torch.zeros_like(outcomes, dtype=torch.bool), 1., 0.2, 0.2
        )
        mass = torch.autograd.grad(loss, new)[0].abs().sum(1)
        tool = mass[stdout].sum()
        print(f"{name:<6} {mass[actions].sum():14.5f} {tool:12.5f} {tool / mass.sum():13.1%}")
    print("掩码排除工具输出。 / Masking removes all gradient on tool output.")

    print("\n任务份额 / Task shares   equal credit, actions only")
    print(f"Reduction     Sales ({actions[0].sum():2d})    Returns ({actions[1].sum():2d})")
    coefficients = diagnostics.token_coefficients(actions, turns, torch.ones(2))
    for name, weights in zip(("Token", "Turn"), coefficients):
        sales, returns = diagnostics.task_shares(weights, torch.arange(2), 2)
        print(f"{name:<10} {sales:13.1%} {returns:15.1%}")
    print("按轮平均后，长调用不再主导。 / Equal turns remove the long call's extra weight.")


if __name__ == "__main__":
    main()
