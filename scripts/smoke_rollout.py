"""Sample one training prompt without scoring or updating the model."""
import torch

from posttrainlab.core.data import read_examples
from posttrainlab.core.policy import load_policy, response_log_prob
from posttrainlab.core.rollout import rollout_batch
from posttrainlab.environments.math.dataset import DEFAULT_DATA


def main():
    model, tokenizer = load_policy()
    example = read_examples(DEFAULT_DATA / "validation.jsonl")[0]

    torch.manual_seed(123)
    batch = rollout_batch(model, tokenizer, [example.prompt], precision="bf16", max_new_tokens=128)
    sequences, prompt_width = batch.sequences, batch.prompt_width
    response_ids = sequences[:, prompt_width:]
    if response_ids.numel() == 0:
        raise RuntimeError("Rollout produced no response tokens.")

    print("prompt_id:", example.id)
    print("prompt:", example.prompt)
    print("response_ids:", response_ids.tolist())
    print("response_text:", repr(batch.response_texts[0]))
    log_prob = response_log_prob(model, sequences, prompt_width, precision="bf16",
                                attention_mask=batch.attention_mask, response_mask=batch.response_mask)
    if log_prob.shape != (1,) or not log_prob.requires_grad or not torch.isfinite(log_prob).all():
        raise RuntimeError("Expected one finite sequence log-prob with gradients enabled.")
    print("response_log_prob:", log_prob.item())
    print("requires_grad:", log_prob.requires_grad)


if __name__ == "__main__":
    main()
