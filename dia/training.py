"""LoRA fine-tuning with a plain loop, so every step can be watched and stopped."""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from dia.dialogs import Chat, DialogError
from dia.engine import Sampling, free_memory, generate, load_base
from dia.formatting import IGNORE, ChatFormat
from dia.metrics import collate, mean_loss, reply_loss, score_replies

MIN_CHATS = 10
TOKENS_AT_ONCE = 1024


@dataclass
class TrainConfig:
    model: str = "EleutherAI/pythia-160m"
    steps: int = 400
    batch_size: int = 8
    learning_rate: float = 2e-4
    rank: int = 8
    max_len: int = 256
    eval_samples: int = 32
    seed: int = 7


def split(chats: list[Chat], seed: int) -> tuple[list[Chat], list[Chat], list[Chat]]:
    """Whole dialogues go to train, validation (picks the checkpoint) or test (final score)."""
    if len(chats) < MIN_CHATS:
        raise DialogError(
            f"Dialogues found: {len(chats)}. Training needs at least {MIN_CHATS}, "
            "and a few hundred work much better."
        )
    chats = random.Random(seed).sample(chats, len(chats))
    held = min(max(len(chats) // 10, 2), 400)
    half = held // 2
    return chats[held:], chats[:half], chats[half:held]


def batches(samples, size: int, seed: int):
    """Endless shuffled batches of similar length, which wastes less padding."""
    rng = random.Random(seed)
    while True:
        order = rng.sample(samples, len(samples))
        chunks = []
        for i in range(0, len(order), size * 20):
            block = sorted(order[i : i + size * 20], key=lambda s: len(s[0]))
            chunks += [block[j : j + size] for j in range(0, len(block), size)]
        rng.shuffle(chunks)
        yield from chunks


def train(
    chats: list[Chat],
    config: TrainConfig,
    adapter_dir: Path,
    emit: Callable[[dict], None],
    stop: threading.Event,
) -> dict:
    """Fine-tune, save the adapter and return the before/after report."""
    train_chats, val_chats, test_chats = split(chats, config.seed)
    torch.manual_seed(config.seed)

    emit({"type": "phase", "phase": "model"})
    tok, base = load_base(config.model)
    fmt = ChatFormat(tok)

    emit({"type": "phase", "phase": "encode"})
    need = config.steps * config.batch_size
    data = _encode(train_chats, fmt, config.max_len, need)
    val = _encode(val_chats, fmt, config.max_len, 64)
    test = _encode(test_chats, fmt, config.max_len, 64)
    if not data or not val or not test:
        raise DialogError(
            "No usable replies were left after splitting the data. Add more dialogues."
        )

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.rank,
        lora_alpha=2 * config.rank,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    model = get_peft_model(base, lora)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.01)
    warmup = max(1, config.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            min(1, (s + 1) / warmup)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, s / config.steps))))
        ),
    )

    probes = _probes(val_chats)
    checkpoints = {round(config.steps * i / 8) for i in range(1, 9)}
    best_loss, best_step, best_state = math.inf, 0, None

    def checkpoint(step: int) -> None:
        nonlocal best_loss, best_step, best_state
        model.eval()
        loss = mean_loss(model, val, tok.pad_token_id, config.batch_size)
        greedy = Sampling(temperature=0, max_new_tokens=40)
        replies = ["".join(generate(model, fmt, p, greedy)) for p in probes]
        if loss < best_loss:
            best_loss, best_step = loss, step
            best_state = {
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
            }
        emit({"type": "eval", "step": step, "loss": loss, "replies": replies})
        model.train()

    emit(
        {
            "type": "phase",
            "phase": "train",
            "steps": config.steps,
            "samples": len(data),
            "trainable": sum(p.numel() for p in params),
            "total": sum(p.numel() for p in model.parameters()),
            "probes": [p[-1]["content"] for p in probes],
        }
    )
    checkpoint(0)

    step, spent = 0, 0.0
    for step, samples in enumerate(batches(data, config.batch_size, config.seed), 1):
        started = time.perf_counter()
        # Long batches go through in parts: same gradient, a fraction of the memory.
        count = sum(label != IGNORE for _, labels in samples for label in labels[1:])
        part = max(1, TOKENS_AT_ONCE // max(len(ids) for ids, _ in samples))
        value = 0.0
        for i in range(0, len(samples), part):
            batch = collate(samples[i : i + part], tok.pad_token_id, model.device)
            loss = reply_loss(model, batch)[0] / max(count, 1)
            loss.backward()
            value += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if not math.isfinite(value):
            raise RuntimeError("Training diverged. Lower the learning rate.")
        spent += time.perf_counter() - started
        eta = spent / step * (config.steps - step)
        emit({"type": "step", "step": step, "loss": value, "eta": eta})
        if step % 10 == 0:
            free_memory()  # batches differ in width, and the GPU cache keeps a pile for each
        stopping = stop.is_set()
        if step in checkpoints or stopping:
            checkpoint(step)
        if step >= config.steps or stopping:
            break

    set_peft_model_state_dict(model, best_state)
    model.eval()
    model.save_pretrained(adapter_dir)

    emit({"type": "phase", "phase": "score"})
    report = _report(model, fmt, test, test_chats, config)
    report |= {"steps": step, "best_step": best_step}
    return report


def _encode(chats, fmt: ChatFormat, max_len: int, limit: int):
    out = []
    for chat in chats:
        for window in fmt.windows(chat, max_len):
            ids, labels = fmt.encode(window, max_len)
            if any(x != IGNORE for x in labels):
                out.append((ids, labels))
        if len(out) >= limit:
            break
    return out


def _probes(chats: list[Chat]) -> list[Chat]:
    """Three short unseen openers; their answers show how the model's speech changes."""
    openers = {c[0]["content"]: c[:1] for c in chats}
    ranked = sorted(openers.values(), key=lambda c: abs(len(c[0]["content"]) - 45))
    return ranked[:3]


def _report(model, fmt, test, test_chats, config: TrainConfig) -> dict:
    prompts = [c[: i + 1] for c in test_chats for i in range(0, min(len(c), 4), 2)]
    answers = [c[i + 1]["content"] for c in test_chats for i in range(0, min(len(c), 4), 2)]
    prompts, answers = prompts[: config.eval_samples], answers[: config.eval_samples]

    greedy = Sampling(temperature=0, max_new_tokens=60)

    def measure(adapter: bool) -> dict:
        with nullcontext() if adapter else model.disable_adapter():
            loss = mean_loss(model, test, fmt.tok.pad_token_id, config.batch_size)
        replies = ["".join(generate(model, fmt, p, greedy, adapter=adapter)) for p in prompts]
        return {"perplexity": math.exp(min(loss, 50)), **score_replies(replies, answers)}

    tuned, base = measure(adapter=True), measure(adapter=False)
    human = score_replies(answers, answers)["words"]
    return {"base": base, "tuned": tuned, "human_words": human, "scored": len(answers)}
