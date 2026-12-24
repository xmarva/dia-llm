"""Local web app. It listens on this computer only."""

from __future__ import annotations

import json
import queue
import threading
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import try_to_load_from_cache
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dia.dialogs import DialogError, cyrillic_share, parse, to_chats
from dia.engine import GPU, Engine, Sampling, device_label, generate
from dia.export import export
from dia.jobs import Trainer, explain
from dia.store import Store
from dia.training import MIN_CHATS, TrainConfig

WEB = Path(__file__).parent / "web"
LOCAL_HOSTS = ["localhost", "127.0.0.1"]
MAX_UPLOAD = 200_000_000
PING = 10.0  # seconds of silence before a keep-alive

MODELS = [
    {
        "id": "EleutherAI/pythia-160m",
        "title": "Pythia 160M",
        "mb": 375,
        "russian": False,
        "about": "Small and fast. English only, cannot hold a conversation until trained.",
    },
    {
        "id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "title": "SmolLM2 360M",
        "mb": 724,
        "russian": False,
        "about": "Already knows how to chat. English only.",
    },
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "title": "Qwen 2.5 0.5B",
        "mb": 988,
        "russian": True,
        "about": "Speaks many languages. Pick it for chats that are not in English.",
    },
]


class RunRequest(BaseModel):
    dataset: str
    persona: str
    mask: bool = True
    model: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    steps: int = Field(400, ge=10, le=20_000)
    learning_rate: float = Field(2e-4, gt=0, le=0.01)
    rank: int = Field(8, ge=1, le=128)


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    run: str
    base: list[Message] | None = None
    tuned: list[Message] | None = None
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.92, gt=0, le=1)
    max_new_tokens: int = Field(120, ge=1, le=1000)


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    engine = Engine()
    trainer = Trainer(store, engine)
    app = FastAPI(title="DiaLLM", docs_url=None, redoc_url=None)
    app.state.store = store
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        # Private chats live here: no other website may drive this API.
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(DialogError)
    async def dialog_error(_, e: DialogError):
        return JSONResponse({"detail": str(e)}, 422)

    @app.exception_handler(KeyError)
    async def missing(_, e: KeyError):
        return JSONResponse({"detail": "Not found. It may have been deleted."}, 404)

    @app.get("/api/state")
    def state():
        def cached(m):
            return isinstance(try_to_load_from_cache(m["id"], "model.safetensors"), str)

        return {
            "device": device_label(),
            "models": [m | {"cached": cached(m)} for m in MODELS],
            "datasets": store.list_datasets(),
            "runs": store.list_runs(),
            "active": trainer.active,
            "min_chats": MIN_CHATS,
        }

    @app.post("/api/datasets")
    def upload(file: UploadFile):
        raw = file.file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise DialogError("The file is over 200 MB. Export the chat without media or in parts.")
        name = Path(file.filename or "dialogues.txt").name
        corpus = parse(name, raw)
        return store.add_dataset(corpus.title or name, corpus)

    @app.post("/api/datasets/dailydialog")
    def dailydialog():
        return store.add_dailydialog()

    # Datasets never change once loaded, so a preview is worth computing only once.
    corpus_of = lru_cache(maxsize=2)(store.corpus)

    @lru_cache(maxsize=8)
    def summary(dataset_id: str, persona: str, mask: bool) -> dict:
        chats = to_chats(corpus_of(dataset_id), persona, mask)
        replies = [m["content"] for c in chats for m in c if m["role"] == "assistant"]
        length = sum(len(r.split()) for r in replies) / max(len(replies), 1)
        # Chats of a few turns read best in the preview.
        shown = sorted(chats[:400], key=lambda c: abs(len(c) - 6))[:12]
        return {
            "persona": persona,
            "chats": len(chats),
            "replies": len(replies),
            "words": length,
            "russian": cyrillic_share(chats) > 0.3,
            "sample": [c[:16] for c in shown],
        }

    @app.get("/api/datasets/{dataset_id}")
    def preview(dataset_id: str, persona: str | None = None, mask: bool = True):
        dataset = store.dataset(dataset_id)
        return dataset | summary(dataset_id, persona or dataset["persona"], mask)

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        store.delete_dataset(dataset_id)
        return {}

    @app.post("/api/runs")
    def start(r: RunRequest):
        config = TrainConfig(
            model=r.model, steps=r.steps, learning_rate=r.learning_rate, rank=r.rank
        )
        return trainer.start(r.dataset, r.persona, r.mask, config)

    @app.post("/api/runs/{run_id}/stop")
    def stop(run_id: str):
        trainer.stop(run_id)
        return {}

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str):
        if trainer.active == run_id:
            raise HTTPException(409, "Stop the training first.")
        with GPU:
            engine.unload()
            store.delete_run(run_id)
        return {}

    @app.post("/api/runs/{run_id}/export")
    def export_run(run_id: str):
        if trainer.active:
            raise HTTPException(409, "Wait for the training to finish.")
        if store.run(run_id)["status"] != "done":
            raise HTTPException(409, "This model has not been trained.")
        with GPU:
            return {"path": str(export(store, run_id))}

    @app.get("/api/runs/{run_id}/events")
    def events(run_id: str):
        """Replays the run from its first event, then follows it live."""
        store.run(run_id)
        path = store.events(run_id)

        def follow():
            position = 0
            while True:
                live = trainer.active == run_id
                if path.exists():
                    with path.open(encoding="utf-8") as f:
                        f.seek(position)
                        chunk = f.read()
                        complete = chunk.rfind("\n") + 1
                        position += len(chunk[:complete].encode())
                    if complete:
                        yield "".join(f"data: {x}\n\n" for x in chunk[:complete].splitlines())
                if not live:
                    yield "event: close\ndata: {}\n\n"
                    return
                with trainer.changed:
                    news = trainer.changed.wait(timeout=PING)
                if not news:  # never yield inside the lock: training needs it to report
                    yield ": ping\n\n"

        return StreamingResponse(follow(), media_type="text/event-stream")

    @app.post("/api/chat")
    async def chat(r: ChatRequest, request: Request):
        run = store.run(r.run)
        if run["status"] != "done":
            raise HTTPException(409, "This model has not been trained.")
        if trainer.active:
            raise HTTPException(409, "A model is training right now. You can chat when it is done.")
        sampling = Sampling(r.temperature, r.top_p, max_new_tokens=r.max_new_tokens)
        out: queue.Queue = queue.Queue()
        cancel = threading.Event()

        def work():
            # Owns the GPU lock for the whole reply and always lets it go.
            try:
                with GPU:
                    model, fmt = engine.get(run["config"]["model"], store.adapter(r.run))
                    streams = {
                        side: generate(
                            model,
                            fmt,
                            [m.model_dump() for m in history],
                            sampling,
                            adapter=side == "tuned",
                            cancelled=cancel.is_set,
                        )
                        for side, history in (("tuned", r.tuned), ("base", r.base))
                        if history
                    }
                    while streams:
                        for side, stream in list(streams.items()):
                            piece = next(stream, None)
                            if piece is None:
                                del streams[side]
                                out.put({"side": side, "done": True})
                            else:
                                out.put({"side": side, "text": piece})
            except Exception as e:  # noqa: BLE001 - reported in the chat
                out.put({"error": explain(e)})
            out.put(None)

        async def stream():
            threading.Thread(target=work, daemon=True).start()
            try:
                while (item := await run_in_threadpool(out.get)) is not None:
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    if await request.is_disconnected():
                        return
            finally:
                cancel.set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
