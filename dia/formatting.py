"""One text format for training and for chatting, so the two can never drift apart."""

from __future__ import annotations

from dia.dialogs import Chat

IGNORE = -100


class ChatFormat:
    """Encodes chats with the model's own template, or as `Human: / Assistant:` without one."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.templated = bool(getattr(tokenizer, "chat_template", None))
        self.stops = [] if self.templated else ["\nHuman:"]

    def _render(self, chat: Chat, generate: bool) -> str:
        if self.templated:
            return self.tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=generate
            )
        text = ""
        for m in chat:
            if m["role"] == "user":
                text += ("\n" if text else "") + f"Human: {m['content']}\nAssistant:"
            else:
                text += f" {m['content']}{self.tok.eos_token}"
        return text

    def _segments(self, chat: Chat) -> list[tuple[str, bool]]:
        """Split the rendered chat into (text, is_reply) pieces."""
        out, done = [], ""
        for i, m in enumerate(chat):
            if m["role"] != "assistant":
                continue
            prompt = self._render(chat[:i], generate=True)
            full = self._render(chat[: i + 1], generate=False)
            if not prompt.startswith(done) or not full.startswith(prompt):
                # Some templates rewrite earlier turns. Then only the last reply is a target.
                last = max(j for j, x in enumerate(chat) if x["role"] == "assistant")
                prompt = self._render(chat[:last], generate=True)
                full = self._render(chat[: last + 1], generate=False)
                reply = chat[last]["content"] + self.tok.eos_token
                if full.startswith(prompt):
                    reply = full[len(prompt) :]
                return [(prompt, False), (reply, True)]
            out += [(prompt[len(done) :], False), (full[len(prompt) :], True)]
            done = full
        return out

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def encode(self, chat: Chat, max_len: int) -> tuple[list[int], list[int]]:
        """Token ids and labels. Only the replies carry labels, everything else is IGNORE."""
        ids: list[int] = []
        labels: list[int] = []
        for text, is_reply in self._segments(chat):
            piece = self._ids(text)
            ids += piece
            labels += piece if is_reply else [IGNORE] * len(piece)
        return ids[:max_len], labels[:max_len]

    def prompt(self, chat: Chat, max_len: int) -> list[int]:
        """Token ids that end where the model should start its reply."""
        start = 0
        while True:
            window = chat[start:]
            ids = []
            for text, _ in self._segments(window[:-1]):
                ids += self._ids(text)
            head = "".join(t for t, _ in self._segments(window[:-1]))
            full = self._render(window, generate=True)
            ids = ids + self._ids(full[len(head) :]) if full.startswith(head) else self._ids(full)
            if len(ids) <= max_len or start + 2 >= len(chat):
                return ids[-max_len:]
            start += 2  # forget the oldest exchange first

    def windows(self, chat: Chat, max_len: int) -> list[Chat]:
        """Cut a long chat into pieces that fit, always starting from a user turn."""
        out: list[Chat] = [[]]
        used = 0
        for i in range(0, len(chat) - 1, 2):
            pair = chat[i : i + 2]
            cost = sum(len(self._ids(m["content"])) + 8 for m in pair)
            if out[-1] and used + cost > max_len:
                out.append([])
                used = 0
            out[-1] += pair
            used += cost
        return [w for w in out if w]
