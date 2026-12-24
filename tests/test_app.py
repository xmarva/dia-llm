"""The whole path through the HTTP API with a tiny real model: upload, train, chat, export."""

import json
import time

import pytest
from fastapi.testclient import TestClient
from transformers import AutoModelForCausalLM, AutoTokenizer

import dia.server as server
from dia.store import Store


@pytest.fixture
def client(tmp_path, tiny_model, monkeypatch):
    # Real model names look like author/name; the tests point one at the tiny local model.
    import dia.engine
    import dia.export

    real = {"model": AutoModelForCausalLM.from_pretrained, "tok": AutoTokenizer.from_pretrained}

    class Models:
        from_pretrained = staticmethod(lambda name, **kw: real["model"](tiny_model, **kw))

    class Tokenizers:
        from_pretrained = staticmethod(lambda name, **kw: real["tok"](tiny_model, **kw))

    for module in (dia.engine, dia.export):
        monkeypatch.setattr(module, "AutoModelForCausalLM", Models)
        monkeypatch.setattr(module, "AutoTokenizer", Tokenizers)
    with TestClient(server.create_app(Store(tmp_path)), base_url="http://localhost") as c:
        yield c


def upload(client, n=60):
    text = "\n\n".join(f"Anna: question {i}\nBoris: yes yes yes" for i in range(n))
    return client.post("/api/datasets", files={"file": ("chat.txt", text.encode())}).json()


def start(client, dataset, **extra):
    body = {"dataset": dataset["id"], "persona": "Boris", "model": "tiny/tiny", "steps": 40}
    return client.post("/api/runs", json=body | {"learning_rate": 0.01} | extra)


def finish(client, run_id):
    for _ in range(600):
        run = next(r for r in client.get("/api/state").json()["runs"] if r["id"] == run_id)
        if run["status"] != "running" and not client.get("/api/state").json()["active"]:
            return run
        time.sleep(0.1)
    raise AssertionError("training did not finish")


def sse(response):
    lines = response.text.splitlines()
    return [json.loads(x[6:]) for x in lines if x.startswith("data: ") and x != "data: {}"]


def test_upload_train_chat_export(client, tmp_path):
    dataset = upload(client)
    preview = client.get(f"/api/datasets/{dataset['id']}", params={"persona": "Boris"}).json()
    assert preview["chats"] == 60 and not preview["russian"]

    run = start(client, dataset).json()
    assert client.post("/api/runs/x/stop").status_code == 200
    run = finish(client, run["id"])
    assert run["status"] == "done", run
    assert run["report"]["tuned"]["perplexity"] < run["report"]["base"]["perplexity"] / 2

    events = sse(client.get(f"/api/runs/{run['id']}/events"))
    assert [e["step"] for e in events if e["type"] == "step"] == list(range(1, 41))
    assert events[-1]["type"] == "end"

    ask = [{"role": "user", "content": "question 7"}]
    body = {"run": run["id"], "tuned": ask, "base": ask, "temperature": 0, "max_new_tokens": 40}
    said = {"tuned": "", "base": ""}
    for e in sse(client.post("/api/chat", json=body)):
        assert "error" not in e, e
        said[e["side"]] += e.get("text", "")
    assert said["tuned"] == "yes yes yes"
    assert said["base"] != said["tuned"]

    path = tmp_path / "exports" / run["id"]
    assert client.post(f"/api/runs/{run['id']}/export").json() == {"path": str(path)}
    merged = AutoModelForCausalLM.from_pretrained(path / "model").float()
    tok = AutoTokenizer.from_pretrained(path / "model")
    prompt = tok.apply_chat_template(ask, tokenize=False, add_generation_prompt=True)
    batch = tok(prompt, return_tensors="pt", add_special_tokens=False)
    out = merged.generate(**batch, max_new_tokens=40, do_sample=False)
    reply = tok.decode(out[0, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    assert reply.strip().rstrip("\ufffd") == "yes yes yes"  # the chat trims broken bytes too
    compile((path / "space" / "app.py").read_text("utf-8"), "app.py", "exec")


def test_keep_alives_do_not_disturb_training(client, monkeypatch):
    """Keep-alives are sent outside the lock that training needs to report progress."""
    monkeypatch.setattr(server, "PING", 0.001)
    run = start(client, upload(client), steps=10).json()
    assert sse(client.get(f"/api/runs/{run['id']}/events"))[-1]["type"] == "end"
    assert finish(client, run["id"])["status"] == "done"


def test_stop_keeps_what_was_learned(client):
    run = start(client, upload(client), steps=5000).json()
    for _ in range(400):
        if any(e["type"] in ("step", "end") for e in _log(client, run["id"])):
            break
        time.sleep(0.05)
    assert start(client, upload(client)).status_code == 422  # one training at a time
    busy = {"run": run["id"], "tuned": [{"role": "user", "content": "?"}]}
    assert client.post("/api/chat", json=busy).status_code == 409
    client.post(f"/api/runs/{run['id']}/stop")
    run = finish(client, run["id"])
    assert run["status"] == "done" and 0 < run["report"]["steps"] < 5000


def _log(client, run_id):
    path = client.app.state.store.events(run_id)
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def test_errors_are_readable(client):
    small = upload(client, n=3)
    r = start(client, small)
    assert r.status_code == 422 and "10" in r.json()["detail"]
    assert client.get("/api/datasets/..%2f..%2fetc").status_code == 404
    assert client.get("/api/datasets/nope").status_code == 404
    bad = client.post("/api/datasets", files={"file": ("a.pdf", b"%PDF")})
    assert bad.status_code == 422 and ".json" in bad.json()["detail"]


def test_other_websites_cannot_reach_the_api(client):
    assert client.get("/api/state", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/").status_code == 200


def test_interrupted_run_is_marked(client, tmp_path):
    store = client.app.state.store
    run = store.new_run(name="x", config={})
    server.create_app(store)
    assert store.run(run["id"])["status"] == "failed"
