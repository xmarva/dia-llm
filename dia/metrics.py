"""Reply quality: perplexity, BLEU, ROUGE-L and reply length."""

from __future__ import annotations

import re

import sacrebleu
import torch
from peft import PeftModel

from dia.formatting import IGNORE

# Gemma, Granite and Cohere rescale logits after the output layer, so they need the full pass.
_LOGIT_TWEAKS = ("final_logit_softcapping", "logits_scaling", "logit_scale")


def words(text: str) -> list[str]:
    # The usual rouge-score tokenizer drops everything outside a-z, so Russian would score 0.
    return re.findall(r"\w+", text.lower())


def rouge_l(prediction: str, reference: str) -> float:
    a, b = words(prediction), words(reference)
    if not a or not b:
        return 0.0
    row = [0] * (len(b) + 1)
    for x in a:
        diag = 0
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], diag + 1 if x == y else max(row[j], row[j - 1])
    lcs = row[-1]
    return 2 * lcs / (len(a) + len(b))


def score_replies(predictions: list[str], references: list[str]) -> dict[str, float]:
    n = max(len(predictions), 1)
    return {
        "bleu": sacrebleu.corpus_bleu(predictions, [references]).score,
        "rouge_l": 100 * sum(map(rouge_l, predictions, references)) / n,
        "words": sum(len(words(p)) for p in predictions) / n,
    }


def collate(samples, pad_id: int, device: str) -> dict[str, torch.Tensor]:
    """Right-pad to a multiple of 32, so the GPU sees only a few distinct shapes."""
    width = max(len(ids) for ids, _ in samples)
    width = -(-width // 32) * 32
    batch = {
        "input_ids": [ids + [pad_id] * (width - len(ids)) for ids, _ in samples],
        "attention_mask": [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in samples],
        "labels": [lab + [IGNORE] * (width - len(lab)) for _, lab in samples],
    }
    return {k: torch.tensor(v, device=device) for k, v in batch.items()}


def reply_loss(model, batch) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy over reply tokens, and how many there were."""
    inputs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    labels = batch["labels"][:, 1:]
    keep = labels != IGNORE
    causal = model.get_base_model() if isinstance(model, PeftModel) else model
    if any(getattr(causal.config, name, None) for name in _LOGIT_TWEAKS):
        logits = model(**inputs).logits[:, :-1][keep]
    else:
        # Only reply positions go through the vocabulary: for Qwen that is 150 thousand numbers
        # per token, and computing them everywhere takes gigabytes.
        hidden = causal.base_model(**inputs, use_cache=False).last_hidden_state
        logits = causal.get_output_embeddings()(hidden[:, :-1][keep])
    loss = torch.nn.functional.cross_entropy(logits.float(), labels[keep], reduction="sum")
    return loss, int(keep.sum())


@torch.no_grad()
def mean_loss(model, samples, pad_id: int, batch_size: int) -> float:
    total, count = 0.0, 0
    ordered = sorted(samples, key=lambda s: len(s[0]))
    for i in range(0, len(ordered), batch_size):
        loss, n = reply_loss(model, collate(ordered[i : i + batch_size], pad_id, model.device))
        total, count = total + loss.item(), count + n
    return total / max(count, 1)
