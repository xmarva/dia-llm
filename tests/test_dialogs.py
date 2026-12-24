import io
import json
import zipfile

import pytest

from dia.dialogs import DialogError, cyrillic_share, mask_private, parse, to_chats


def tg(messages):
    return json.dumps({"name": "Anna", "type": "personal_chat", "messages": messages}).encode()


def msg(who, text, when="2026-01-01T10:00:00", **extra):
    return {"type": "message", "date": when, "from": who, "text": text, **extra}


def test_telegram_merges_splits_and_skips_foreign_words():
    corpus = parse(
        "result.json",
        tg(
            [
                msg("Anna", "hi"),
                msg("Anna", ["where ", {"type": "bold", "text": "are you"}, "?"]),
                msg("Me", "at home"),
                msg("Me", "not my words", forwarded_from="Channel"),
                {"type": "service", "date": "2026-01-01T10:01:00", "action": "phone_call"},
                msg("Anna", "", photo="x.jpg"),
                msg("Anna", "morning", when="2026-01-02T09:00:00"),
                msg("Me", "good morning", when="2026-01-02T09:01:00"),
            ]
        ),
    )
    texts = [[(t.speaker, t.text) for t in d] for d in corpus.dialogs]
    assert texts == [
        [("Anna", "hi\nwhere are you?"), ("Me", "at home")],
        [("Anna", "morning"), ("Me", "good morning")],
    ]


def test_telegram_chat_is_named_after_the_other_person():
    corpus = parse("result.json", tg([msg("Me", "one"), msg("Anna", "two"), msg("Me", "three")]))
    assert corpus.title == corpus.default_persona() == "Anna"


def test_telegram_full_account_export():
    chat = json.loads(tg([msg("A", "one"), msg("B", "two")]))
    corpus = parse("result.json", json.dumps({"chats": {"list": [chat, chat]}}).encode())
    assert len(corpus.dialogs) == 1  # exact duplicates are dropped


@pytest.mark.parametrize(
    "text",
    [
        "24.12.2026, 10:15 - Anna: hi\nhow are you?\n24.12.2026, 10:16 - Boris: fine\n",
        "[24.12.2026, 10:15:01] Anna: hi\nhow are you?\n[24.12.2026, 10:16:09] Boris: fine\n",
        "12/24/26, 10:15\u202fAM - Anna: hi\nhow are you?\n12/24/26, 10:16\u202fAM - Boris: fine\n",
    ],
)
@pytest.mark.parametrize("media", ["<Media omitted>", "<Без медиафайлов>"])
def test_whatsapp_flavours(text, media):
    text += text.splitlines()[-1].replace("fine", media) + "\n"
    corpus = parse("chat.txt", text.encode())
    assert corpus.kind == "WhatsApp"
    assert [(t.speaker, t.text) for t in corpus.dialogs[0]] == [
        ("Anna", "hi\nhow are you?"),
        ("Boris", "fine"),
    ]


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "a.jsonl",
            '{"messages":[{"role":"system","content":"x"},{"role":"user","content":"q"},'
            '{"role":"assistant","content":"a"}]}',
        ),
        ("a.json", '[{"conversations":[{"from":"human","value":"q"},{"from":"gpt","value":"a"}]}]'),
        ("a.json", '[{"utterances":["q","a"]}]'),
        ("a.jsonl", '{"prompt":"q","response":"a"}'),
        ("a.csv", "id;вопрос;ответ\n1;q;a\n"),
        ("a.tsv", "q\ta\n"),
        ("a.txt", "q __eou__ a __eou__\n"),
    ],
)
def test_dataset_formats(name, body):
    corpus = parse(name, body.encode())
    assert to_chats(corpus, "assistant") == [
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    ]


def test_russian_text_in_cp1251_and_zip():
    raw = "Аня: привет\nБорис: привет!\nещё строка\n\nАня: пока\nБорис: пока".encode("cp1251")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("chat.txt", raw)
    corpus = parse("export.zip", buf.getvalue())
    assert corpus.dialogs[0][1].text == "привет!\nещё строка"
    assert len(corpus.dialogs) == 2
    assert cyrillic_share(to_chats(corpus, "Борис")) == 1


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("a.json", b"{oops"),
        ("a.txt", b"nothing here"),
        ("a.pdf", b"%PDF"),
        ("a.zip", b"no"),
        ("a.csv", b"one\ntwo"),
        ("a.json", b"[]"),
    ],
)
def test_bad_files_explain_themselves(name, raw):
    with pytest.raises(DialogError):
        parse(name, raw)


def test_persona_is_the_assistant():
    corpus = parse("a.txt", b"Anna: one\nBoris: two\nAnna: three\nBoris: four")
    chat = to_chats(corpus, "Anna")
    assert chat == [[{"role": "user", "content": "two"}, {"role": "assistant", "content": "three"}]]
    with pytest.raises(DialogError):
        to_chats(corpus, "Vera")


def test_masking():
    text = (
        "write to a.b@mail.com or +7 (912) 345-67-89, card 4111 1111 1111 1111, https://x.y/z?q=1"
    )
    assert mask_private(text) == "write to [email] or [phone], card [card], [link]"
    assert mask_private("in 2026 there were 1500 people, score 10:15") == (
        "in 2026 there were 1500 people, score 10:15"
    )


def test_dailydialog_reads_like_normal_text():
    raw = "Is it far ? __eou__ No , I ’ m sure it's not.Let ' s go for $ 20 ! __eou__"
    assert [t.text for t in parse("d.txt", raw.encode()).dialogs[0]] == [
        "Is it far?",
        "No, I'm sure it's not. Let's go for $20!",
    ]
