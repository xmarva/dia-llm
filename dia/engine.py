"""Loading models and generating text, token by token."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dia.formatting import ChatFormat

# One model computes at a time: training and chatting share the same GPU.
GPU = threading.Lock()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def device_label() -> str:
    device = pick_device()
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return "Apple GPU" if device == "mps" else "CPU (no GPU found)"


def load_base(name: str):
    """Tokenizer and model in float32: LoRA training is unstable in float16."""
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = pick_device()
    # torch 2.16 on Apple GPUs: with Pythia, the default attention (sdpa) gives the right loss but
    # wrong gradients (cosine to the CPU from -0.5 to 0.7), so training silently goes astray.
    # The eager one matches the CPU. Checked by test_gpu_gradients_match_the_cpu.
    attention = {"attn_implementation": "eager"} if device == "mps" else {}
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, **attention)
    return tok, model.to(device)


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eos_ids(model, tok) -> set[int]:
    configured = model.generation_config.eos_token_id
    ids = configured if isinstance(configured, list) else [configured]
    return {i for i in [*ids, tok.eos_token_id] if i is not None}


@dataclass
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.92
    repetition_penalty: float = 1.1
    max_new_tokens: int = 120
    seed: int | None = None


def _next_token(logits: torch.Tensor, seen: list[int], s: Sampling, rng) -> int:
    logits = logits.float().cpu().clone()  # on a CPU this would still be the frozen original
    if seen and s.repetition_penalty != 1:
        idx = torch.tensor(sorted(set(seen)))
        picked = logits[idx]
        logits[idx] = torch.where(
            picked > 0, picked / s.repetition_penalty, picked * s.repetition_penalty
        )
    if s.temperature <= 0:
        return int(logits.argmax())
    probs, order = torch.softmax(logits / s.temperature, -1).sort(descending=True)
    probs[probs.cumsum(-1) - probs > s.top_p] = 0
    return int(order[torch.multinomial(probs, 1, generator=rng)])


def generate(
    model,
    fmt: ChatFormat,
    chat,
    sampling: Sampling,
    *,
    max_context: int = 1024,
    adapter: bool = True,
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[str]:
    """Yield the reply in pieces. `adapter=False` answers with the untouched base model."""
    tok, stop_at = fmt.tok, eos_ids(model, fmt.tok)
    rng = torch.Generator()
    if sampling.seed is None:
        rng.seed()
    else:
        rng.manual_seed(sampling.seed)

    step_input = torch.tensor([fmt.prompt(chat, max_context)], device=model.device)
    cache, out, sent = None, [], 0
    text = ""
    for _ in range(sampling.max_new_tokens):
        if cancelled():
            return
        # Entered per step, not per reply, so two replies can stream interleaved.
        off = model.disable_adapter() if not adapter and isinstance(model, PeftModel) else None
        with torch.inference_mode(), off or nullcontext():
            result = model(input_ids=step_input, cache=cache, use_cache=True)
        cache = result.cache if "cache" in result else result.past_key_values
        token = _next_token(result.logits[0, -1], out, sampling, rng)
        if token in stop_at:
            break
        out.append(token)
        step_input = torch.tensor([[token]], device=model.device)

        text = tok.decode(out, skip_special_tokens=True).lstrip()
        cut = min((i for s in fmt.stops if (i := text.find(s)) >= 0), default=-1)
        if cut >= 0:
            text = text[:cut]
            break
        if text.endswith("\ufffd"):  # half of a multi-byte character
            continue
        # Hold back what may turn out to be the beginning of a stop string.
        held = max(
            (n for s in fmt.stops for n in range(1, len(s)) if text.endswith(s[:n])), default=0
        )
        ready = len(text) - held
        if ready > sent:
            yield text[sent:ready]
            sent = ready
    text = text.rstrip("\ufffd").rstrip()
    if len(text) > sent:
        yield text[sent:]


class Engine:
    """Keeps the most recently used run in memory."""

    def __init__(self):
        self._key: Path | None = None
        self._loaded = None

    def get(self, base: str, adapter: Path):
        if self._key != adapter:
            self.unload()
            tok, model = load_base(base)
            model = PeftModel.from_pretrained(model, adapter).eval()
            self._key, self._loaded = adapter, (model, ChatFormat(tok))
        return self._loaded

    def unload(self) -> None:
        self._key = self._loaded = None
        free_memory()
