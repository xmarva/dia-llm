from dia.formatting import IGNORE, ChatFormat

CHAT = [
    {"role": "user", "content": "Where is the bank?"},
    {"role": "assistant", "content": "Five blocks away."},
    {"role": "user", "content": "Thanks for that"},
    {"role": "assistant", "content": "You are welcome."},
]


def test_only_replies_are_trained(tokenizer):
    """The original project trained on the question and never showed the answer."""
    ids, labels = ChatFormat(tokenizer).encode(CHAT, 1000)
    learned = tokenizer.decode([x for x in labels if x != IGNORE])
    seen = tokenizer.decode(ids)
    assert "Five blocks away." in learned and "You are welcome." in learned
    assert "bank" not in learned and "Thanks for that" not in learned
    assert all(m["content"] in seen for m in CHAT)
    assert learned.count(tokenizer.eos_token) == 2  # the model learns to stop
    assert all(a == b for a, b in zip(ids, labels, strict=True) if b != IGNORE)


def test_chatting_uses_the_training_format(tokenizer):
    fmt = ChatFormat(tokenizer)
    ids, labels = fmt.encode(CHAT, 1000)
    prompt = fmt.prompt(CHAT[:3], 1000)
    assert ids[: len(prompt)] == prompt
    assert labels[len(prompt) - 1] == IGNORE and labels[len(prompt)] != IGNORE


def test_long_history_forgets_the_oldest_exchange(tokenizer):
    fmt = ChatFormat(tokenizer)
    text = tokenizer.decode(fmt.prompt([*CHAT, {"role": "user", "content": "Goodbye."}], 110))
    assert "bank" not in text and "Goodbye." in text


def test_windows_keep_whole_exchanges(tokenizer):
    windows = ChatFormat(tokenizer).windows(CHAT * 5, 120)
    assert sum(windows, []) == CHAT * 5
    assert len(windows) > 1
    assert all(w[0]["role"] == "user" and len(w) % 2 == 0 for w in windows)


def test_template_that_rewrites_history(tokenizer):
    """Reasoning models drop earlier thoughts; then only the last reply is a target."""
    tokenizer.chat_template = (
        "{% for m in messages %}[{{ m['role'] }}{% if loop.last %}!{% endif %}]{{ m['content'] }}"
        "{% endfor %}{% if add_generation_prompt %}[assistant!]{% endif %}"
    )
    _, labels = ChatFormat(tokenizer).encode(CHAT, 1000)
    learned = tokenizer.decode([x for x in labels if x != IGNORE])
    assert "You are welcome." in learned and "Five" not in learned
