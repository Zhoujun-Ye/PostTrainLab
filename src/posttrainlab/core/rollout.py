"""Single-turn rollout and response masks."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RolloutBatch:
    """Full token sequences for scoring, plus the decoded answer for each prompt."""

    sequences: torch.Tensor
    prompt_width: int
    attention_mask: torch.Tensor
    response_mask: torch.Tensor
    response_texts: list[str]
    ended: torch.Tensor


def _decode_responses(tokenizer, response_ids, eos_token_ids):
    """Keep EOS in the policy loss, but omit it and subsequent padding from the text."""
    is_eos = torch.zeros_like(response_ids, dtype=torch.bool)
    for token_id in eos_token_ids:
        is_eos |= response_ids == token_id
    previous_eos_count = is_eos.cumsum(dim=1) - is_eos.long()
    response_mask = previous_eos_count == 0
    ended = is_eos.any(dim=1)

    text_lengths = response_mask.sum(dim=1) - ended.long()
    text_ids = [ids[:length] for ids, length in zip(response_ids.tolist(), text_lengths.tolist(), strict=True)]
    texts = tokenizer.batch_decode(text_ids, skip_special_tokens=False)
    return texts, response_mask, ended


def rollout_batch(
    model, tokenizer, prompts: list[str], *,
    max_new_tokens: int = 192, greedy: bool = False, precision: str = "fp32",
) -> RolloutBatch:
    """Sample one response per prompt (or decode greedily), in the original order."""
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        tokenizer_kwargs={"padding_side": "left"},
    ).to(model.device)

    model.eval()
    prompt_width = inputs["input_ids"].shape[1]

    # top_k=0 samples the full distribution; greedy decoding ignores top_k.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        sequences = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=not greedy,
            temperature=1.0, top_p=1.0, top_k=50 if greedy else 0,
        )

    # Autograd may need to save these IDs during the scoring forward pass.
    sequences = sequences.clone()
    response_ids = sequences[:, prompt_width:]
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
    texts, response_mask, ended = _decode_responses(tokenizer, response_ids, eos_ids)
    attention_mask = torch.cat((inputs["attention_mask"], response_mask.long()), dim=1)
    return RolloutBatch(
        sequences=sequences, prompt_width=prompt_width, attention_mask=attention_mask,
        response_mask=response_mask, response_texts=texts, ended=ended,
    )


def rollout_one(model, tokenizer, prompt: str, *, max_new_tokens: int = 192):
    batch = rollout_batch(model, tokenizer, [prompt], max_new_tokens=max_new_tokens)
    response_ids = batch.sequences[0, batch.prompt_width:]
    return response_ids, batch.response_texts[0], batch.sequences, batch.prompt_width
