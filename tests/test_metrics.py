import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from dia.formatting import IGNORE
from dia.metrics import collate, reply_loss, rouge_l, score_replies


def test_rouge_l():
    assert rouge_l("the cat sat", "the cat sat") == 1
    assert rouge_l("the cat", "the big cat sat") == pytest.approx(2 * 2 / 6)
    assert rouge_l("", "x") == 0


def test_russian_counts():
    scores = score_replies(["да, приду завтра в семь"], ["Да, приду завтра в семь!"])
    assert scores["rouge_l"] == 100
    assert scores["words"] == 5


def test_loss_matches_transformers(tiny_model):
    model = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(target_modules="all-linear", init_lora_weights=False))
    samples = [([5, 6, 7, 8, 9], [IGNORE, IGNORE, 7, 8, 9]), ([5, 6, 7], [IGNORE, 6, IGNORE])]
    batch = collate(samples, 0, "cpu")
    loss, count = reply_loss(model.eval(), batch)
    assert count == 4
    assert loss.item() / count == pytest.approx(model(**batch).loss.item(), rel=1e-5)
    with model.disable_adapter():
        assert reply_loss(model, batch)[0].item() != pytest.approx(loss.item(), rel=1e-3)
