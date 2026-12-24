# DiaLLM

A studio that teaches a small language model to talk like someone you know. Upload a chat, choose whose voice the model should learn, and watch its replies change as it trains. Then chat with it and compare the answers before and after.

Everything runs on your computer: on Apple Silicon, on NVIDIA or, more slowly, on the CPU. Your dialogues are never sent anywhere. You only need the internet to download the base model once, and DailyDialog if you use it.

![Training: the model's replies change from step to step](docs/training.jpg)

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
uv run dia
```

The studio opens at http://localhost:7860.

## What you can upload

| Source | How to get it |
|---|---|
| Telegram | Telegram Desktop, chat menu, “Export chat history”, no media, JSON format |
| WhatsApp | “Export chat”, “Without media”; both the zip and the txt work |
| JSONL, JSON | `messages`, `conversations`, `utterances`, or `prompt` / `response` pairs |
| CSV, TSV | two columns: question and answer |
| Plain text | `Name: message` on each line, an empty line between dialogues |
| DailyDialog | a button in the studio: 10,000 everyday conversations in English, CC BY-NC-SA 4.0 license |

A chat is split into dialogues at pauses longer than three hours. Forwarded Telegram messages are skipped, because they are someone else's words. Phone numbers, emails, card numbers and links are replaced with labels by default. Names and addresses stay in the text, and a model can memorize and repeat what it has read, so do not publish a model trained on private chats.

You need at least 10 dialogues. A few hundred give a noticeable result.

## Which model to choose

| Model | Download | Language |
|---|---|---|
| Pythia 160M | 375 MB | English |
| SmolLM2 360M | 724 MB | English |
| Qwen 2.5 0.5B | 988 MB | English, Russian and many others |

You can also enter any other text model from Hugging Face. These are small models: they pick up the manner and length of replies, but do not trust them on facts.

## Without a browser

```bash
uv run dia train result.json --persona "Anna" --model Qwen/Qwen2.5-0.5B-Instruct
uv run dia runs
uv run dia chat ID
uv run dia export ID
uv run dia push ID user/model --space
```

`export` writes a regular transformers model and a ready-to-run Gradio app to `workspace/exports`. `push` uploads them to Hugging Face, private by default. It needs `hf auth login` or the `HF_TOKEN` variable.

## How it works

* `dia/dialogs.py` reads chat exports and masks private data.
* `dia/formatting.py` turns a dialogue into tokens. Training and chatting share this code, so their formats cannot drift apart. The loss is computed on replies only.
* `dia/training.py` fine-tunes a LoRA adapter with a plain training loop. Whole dialogues go into one of three parts: the model learns from the first, the second picks the best step, and the third gives the final numbers.
* `dia/engine.py` loads models and generates replies. On Apple GPUs it uses plain attention instead of the accelerated kind, because accelerated attention in PyTorch 2.16 computes wrong gradients for Pythia.
* `dia/metrics.py` computes perplexity, BLEU and ROUGE-L, for non-Latin scripts too.
* `dia/server.py` and `dia/web` are the studio itself. It listens on localhost only.

Datasets, trained models and exports live in the `workspace` folder, which git ignores.

## Development

```bash
uv run pytest
uv run ruff check .
```

The tests need neither a network nor a GPU: they train a tiny model built on the spot.
