"""Read dialogues from chat exports and turn them into user/assistant chats.

Everything is parsed locally and as plain data. No dataset scripts are executed.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta

SESSION_GAP = timedelta(hours=3)  # a longer silence starts a new dialogue
MAX_UNZIPPED = 300_000_000


class DialogError(ValueError):
    """The file cannot be used; the message is shown to the user."""


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


Dialog = list[Turn]
Chat = list[dict[str, str]]


@dataclass
class Corpus:
    kind: str
    dialogs: list[Dialog]
    persona: str | None = None  # the speaker the format itself marks as the model
    title: str | None = None

    def speakers(self) -> list[tuple[str, int]]:
        return Counter(t.speaker for d in self.dialogs for t in d).most_common()

    def default_persona(self) -> str:
        return self.persona or self.speakers()[0][0]


# ---------------------------------------------------------------- parsing


def parse(filename: str, raw: bytes) -> Corpus:
    name = filename.lower()
    if name.endswith(".zip"):
        return _parse_zip(raw)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp1251")
        except UnicodeDecodeError as e:
            raise DialogError("Could not read the text. Save the file as UTF-8.") from e

    if name.endswith((".json", ".jsonl", ".ndjson")):
        corpus = _parse_json(text)
    elif name.endswith((".csv", ".tsv")):
        corpus = _parse_csv(text, "\t" if name.endswith(".tsv") else None)
    elif name.endswith(".txt"):
        corpus = _parse_txt(text)
    else:
        raise DialogError(
            "Supported files: .json, .jsonl, .csv, .tsv, .txt, or a .zip with one of them."
        )

    corpus.dialogs = _unique([d for d in corpus.dialogs if len(d) >= 2])
    if not corpus.dialogs:
        raise DialogError("No dialogue with at least two messages was found in this file.")
    if len(corpus.speakers()) < 2:
        raise DialogError("Only one person speaks in this file. A dialogue needs two.")
    return corpus


def _unique(dialogs: list[Dialog]) -> list[Dialog]:
    return list({tuple(d): d for d in dialogs}.values())


def _parse_zip(raw: bytes) -> Corpus:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e:
        raise DialogError("The archive is damaged or is not a zip.") from e
    # DailyDialog ships act/emotion label files next to the dialogues.
    files = [
        i
        for i in archive.infolist()
        if i.filename.lower().endswith((".json", ".jsonl", ".csv", ".tsv", ".txt"))
        and "__macosx" not in i.filename.lower()
        and not re.search(r"dialogues_(act|emotion)_", i.filename)
    ]
    if not files:
        raise DialogError("The archive has no .json, .jsonl, .csv, .tsv or .txt files.")
    best = max(files, key=lambda i: i.file_size)
    if best.file_size > MAX_UNZIPPED:
        raise DialogError("The file inside the archive is over 300 MB. Export the chat in parts.")
    return parse(best.filename, archive.read(best))


def _parse_json(text: str) -> Corpus:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            raise DialogError(f"This is not valid JSON: see line {e.lineno}.") from e

    if isinstance(data, dict):
        if isinstance(data.get("chats"), dict):
            chats = data["chats"].get("list", [])
            return Corpus("Telegram", [d for c in chats for d in _telegram(c)])
        messages = data.get("messages")
        if isinstance(messages, list) and any(
            isinstance(m, dict) and "date" in m and "type" in m for m in messages
        ):
            # In a personal chat the export is named after the other person.
            name = data.get("name")
            dialogs = _telegram(data)
            known = any(t.speaker == name for d in dialogs for t in d)
            return Corpus("Telegram", dialogs, name if known else None, name)
        data = [data]
    if not isinstance(data, list):
        raise DialogError("Expected a list of dialogues.")
    return Corpus("Dialogues", [_record(r) for r in data if isinstance(r, dict)], "assistant")


def _telegram(chat: dict) -> list[Dialog]:
    items = []
    for m in chat.get("messages", []):
        # Forwards are somebody else's words, they must not leak into the persona.
        if m.get("type") != "message" or m.get("forwarded_from"):
            continue
        body = m.get("text", "")
        if isinstance(body, list):
            body = "".join(p if isinstance(p, str) else p.get("text", "") for p in body)
        if body.strip():
            when = datetime.fromisoformat(m["date"])
            items.append((when, m.get("from") or "Deleted account", body))
    return _sessions(items)


def _sessions(items: list[tuple[datetime, str, str]]) -> list[Dialog]:
    dialogs: list[Dialog] = []
    last = None
    for when, who, text in items:
        if last is None or when - last > SESSION_GAP:
            dialogs.append([])
        dialogs[-1].append(Turn(who, text.strip()))
        last = when
    return [_merge(d) for d in dialogs]


def _merge(dialog: Dialog) -> Dialog:
    """People send several messages in a row; the model should answer with one turn."""
    out: Dialog = []
    for t in dialog:
        if out and out[-1].speaker == t.speaker:
            out[-1] = Turn(t.speaker, out[-1].text + "\n" + t.text)
        else:
            out.append(t)
    return out


_ROLES = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}
_ROLES |= {"bot": "assistant", "model": "assistant"}
_PAIRS = [
    ("prompt", "response"),
    ("prompt", "completion"),
    ("question", "answer"),
    ("instruction", "output"),
    ("input", "output"),
    ("user", "assistant"),
]


def _record(r: dict) -> Dialog:
    for key in ("messages", "conversations", "conversation"):
        if isinstance(r.get(key), list):
            turns = []
            for m in r[key]:
                role = _ROLES.get(str(m.get("role") or m.get("from") or "").lower())
                text = m.get("content") or m.get("value") or ""
                if role and isinstance(text, str) and text.strip():
                    turns.append(Turn(role, text.strip()))
            return _merge(turns)
    for key in ("utterances", "dialog", "dialogue"):
        if isinstance(r.get(key), list):
            return _alternate([str(u) for u in r[key]])
    for q, a in _PAIRS:
        if r.get(q) and r.get(a):
            return [Turn("user", str(r[q]).strip()), Turn("assistant", str(r[a]).strip())]
    return []


def _alternate(utterances: list[str]) -> Dialog:
    texts = [u.strip() for u in utterances if u.strip()]
    return [Turn("assistant" if i % 2 else "user", t) for i, t in enumerate(texts)]


def _parse_csv(text: str, delimiter: str | None) -> Corpus:
    if delimiter is None:
        head = text.split("\n", 1)[0]
        delimiter = max(",;\t", key=head.count)
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if any(r)]
    if not rows or len(rows[0]) < 2:
        raise DialogError("The table needs at least two columns: a question and an answer.")
    head = [c.strip().lower() for c in rows[0]]
    q, a, body = 0, 1, rows
    for qn, an in [*_PAIRS, ("вопрос", "ответ")]:
        if qn in head and an in head:
            q, a, body = head.index(qn), head.index(an), rows[1:]
            break
    dialogs = [
        [Turn("user", r[q].strip()), Turn("assistant", r[a].strip())]
        for r in body
        if len(r) > max(q, a) and r[q].strip() and r[a].strip()
    ]
    return Corpus("Table", dialogs, "assistant")


_WHATSAPP = re.compile(
    r"^\[?(\d{1,2})[./](\d{1,2})[./](\d{2,4}),? (\d{1,2}):(\d{2})(?::\d{2})?"
    r"\s?([AaPp][Mm])?\]?(?: -)? ([^:]{1,60}): (.*)$"
)
_WHATSAPP_DATE = re.compile(r"^\[?\d{1,2}[./]\d{1,2}[./]\d{2,4},? \d{1,2}:\d{2}")
_NAMED = re.compile(r"^([^\s:][^:\n]{0,39}):\s+(.+)$")
_MEDIA = re.compile(r"^<[^>]*(omitted|медиа|прикреп|attached)[^>]*>$|(image|video|audio) omitted$")


def _parse_txt(text: str) -> Corpus:
    text = re.sub(r"[\u200e\u200f]", "", text).replace("\u202f", " ").replace("\xa0", " ")
    if "__eou__" in text:
        lines = [_alternate(_untokenize(line).split("__eou__")) for line in text.splitlines()]
        return Corpus("DailyDialog", lines, "assistant")
    if sum(bool(_WHATSAPP.match(line)) for line in text.splitlines()[:50]) >= 2:
        return Corpus("WhatsApp", _whatsapp(text))

    dialogs = []
    for block in re.split(r"\n\s*\n", text):
        turns: Dialog = []
        for line in block.splitlines():
            if m := _NAMED.match(line):
                turns.append(Turn(m[1].strip(), m[2].strip()))
            elif turns and line.strip():
                turns[-1] = Turn(turns[-1].speaker, turns[-1].text + "\n" + line.strip())
        dialogs.append(_merge(turns))
    if not any(dialogs):
        raise DialogError(
            "No messages found. In a .txt file each one starts with a name: “Anna: hi”."
        )
    return Corpus("Text", dialogs)


def _untokenize(text: str) -> str:
    """DailyDialog separates punctuation with spaces; the model would learn to write that way."""
    text = re.sub(r"\s+([.,?!;:%])", r"\1", text.replace("’", "'"))
    text = re.sub(r"(\w)\s?'\s?(s|t|m|re|ve|ll|d)\b", r"\1'\2", text)
    text = re.sub(r"([$£])\s+(?=\d)", r"\1", text)
    return re.sub(r"([a-z][.?!,])(?=[A-Z])", r"\1 ", text)


def _whatsapp(text: str) -> list[Dialog]:
    matches = [m for line in text.splitlines() if (m := _WHATSAPP.match(line))]
    # 12/24/26 is month-first, 24.12.26 is day-first: the numbers in the file tell which.
    month_first = any(int(m[2]) > 12 for m in matches)
    items: list[tuple[datetime, str, str]] = []
    for line in text.splitlines():
        if m := _WHATSAPP.match(line):
            a, b, year, hour = int(m[1]), int(m[2]), int(m[3]), int(m[4])
            day, month = (b, a) if month_first else (a, b)
            if m[6]:
                hour = hour % 12 + (12 if m[6].lower() == "pm" else 0)
            when = datetime(year + 2000 if year < 100 else year, month, day, hour, int(m[5]))
            items.append((when, m[7].strip(), m[8]))
        elif items and not _WHATSAPP_DATE.match(line):
            when, who, body = items[-1]
            items[-1] = (when, who, body + "\n" + line)
    return _sessions([i for i in items if i[2].strip() and not _MEDIA.search(i[2].strip())])


# --------------------------------------------------------------- cleaning

_MASKS = [
    (re.compile(r"https?://\S+|www\.\S+"), "[link]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "[card]"),
    (
        re.compile(r"(?<![\d+])\+?\d[\s(-]{0,2}\d{3}[\s)-]{0,2}\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"),
        "[phone]",
    ),
]


def mask_private(text: str) -> str:
    for pattern, label in _MASKS:
        text = pattern.sub(label, text)
    return text


def to_chats(corpus: Corpus, persona: str, mask: bool = True) -> list[Chat]:
    """The persona becomes the assistant, everyone else becomes the user."""
    if persona not in dict(corpus.speakers()):
        raise DialogError(f"“{persona}” does not speak in these dialogues.")
    chats = []
    for dialog in corpus.dialogs:
        turns = _merge(
            [Turn("assistant" if t.speaker == persona else "user", t.text) for t in dialog]
        )
        if turns and turns[0].speaker == "assistant":
            turns = turns[1:]
        if turns and turns[-1].speaker == "user":
            turns = turns[:-1]
        if turns:
            clean = mask_private if mask else str
            chats.append([{"role": t.speaker, "content": clean(t.text)} for t in turns])
    return chats


def cyrillic_share(chats: list[Chat]) -> float:
    letters = [c for chat in chats[:200] for m in chat for c in m["content"] if c.isalpha()]
    return sum("а" <= c.lower() <= "я" or c in "ёЁ" for c in letters) / max(len(letters), 1)
