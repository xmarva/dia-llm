import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from peft import LoraConfig, get_peft_model

import dia.engine as engine
from dia.dialogs import DialogError
from dia.metrics import collate, reply_loss
from dia.training import batches, split

PYTHIA = "EleutherAI/pythia-160m"


def lora_gradients(name, device, monkeypatch, samples):
    monkeypatch.setattr(engine, "pick_device", lambda: device)
    _, model = engine.load_base(name)
    torch.manual_seed(1)
    config = LoraConfig(r=4, target_modules="all-linear", init_lora_weights="gaussian")
    model = get_peft_model(model.cpu(), config).to(device)
    loss, count = reply_loss(model, collate(samples, 0, device))
    (loss / count).backward()
    return torch.cat([p.grad.flatten().cpu() for p in model.parameters() if p.grad is not None])


@pytest.mark.skipif(engine.pick_device() == "cpu", reason="needs a GPU to compare with")
@pytest.mark.parametrize("name", ["tiny_model", PYTHIA])
def test_gpu_gradients_match_the_cpu(name, request, monkeypatch):
    """Only trained weights expose the torch bug, so Pythia joins in if it is on the disk."""
    if name == PYTHIA and not isinstance(try_to_load_from_cache(PYTHIA, "config.json"), str):
        pytest.skip("Pythia is not downloaded")
    device = "cuda" if torch.cuda.is_available() else "mps"
    path = name if name == PYTHIA else request.getfixturevalue(name)
    generator = torch.Generator().manual_seed(0)
    samples = []
    for n in (40, 60, 64, 90):
        ids = torch.randint(3, 250, (n,), generator=generator).tolist()
        samples.append((ids, ids))
    expected = lora_gradients(path, "cpu", monkeypatch, samples)
    actual = lora_gradients(path, device, monkeypatch, samples)
    assert torch.nn.functional.cosine_similarity(expected, actual, dim=0) > 0.999


def test_split_keeps_dialogues_apart():
    chats = [[{"role": "user", "content": str(i)}] for i in range(100)]
    parts = split(chats, seed=1)
    seen = [c[0]["content"] for part in parts for c in part]
    assert [len(p) for p in parts] == [90, 5, 5]
    assert sorted(seen) == sorted(c[0]["content"] for c in chats)
    with pytest.raises(DialogError):
        split(chats[:9], seed=1)


def test_batches_visit_everything_every_epoch():
    samples = [([i] * (i % 7 + 1), []) for i in range(50)]
    stream = batches(samples, 8, seed=1)
    epoch = [s for _ in range(7) for s in next(stream)]
    assert sorted(s[0][0] for s in epoch) == list(range(50))
