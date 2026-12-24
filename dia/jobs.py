"""Runs one training at a time in the background and keeps its event log."""

from __future__ import annotations

import json
import threading
import traceback
from dataclasses import asdict

from dia.dialogs import DialogError, to_chats
from dia.engine import GPU, Engine, free_memory
from dia.store import Store
from dia.training import MIN_CHATS, TrainConfig, train


class Trainer:
    def __init__(self, store: Store, engine: Engine):
        self.store, self.engine = store, engine
        self.active: str | None = None
        self._stop = threading.Event()
        self._start_lock = threading.Lock()
        self.changed = threading.Condition()
        for run in store.list_runs():  # the server was closed in the middle of a run
            if run["status"] == "running":
                store.save_run(
                    run
                    | {"status": "failed", "error": "The program was closed before it finished."}
                )

    def start(self, dataset_id: str, persona: str, mask: bool, config: TrainConfig) -> dict:
        with self._start_lock:
            if self.active:
                raise DialogError("A model is already training. Wait for it or stop it.")
            dataset = self.store.dataset(dataset_id)
            chats = to_chats(self.store.corpus(dataset_id), persona, mask)
            if len(chats) < MIN_CHATS:
                raise DialogError(
                    f"Dialogues found: {len(chats)}. Training needs at least {MIN_CHATS}, "
                    "and a few hundred work much better."
                )
            named = dataset["name"] if persona in ("user", "assistant") else persona
            run = self.store.new_run(
                name=named, dataset=dataset["name"], persona=persona, config=asdict(config)
            )
            self.active = run["id"]
            self._stop.clear()
        threading.Thread(target=self._work, args=(run, chats, config), daemon=True).start()
        return run

    def stop(self, run_id: str) -> None:
        if self.active == run_id:
            self._stop.set()

    def _work(self, run: dict, chats, config: TrainConfig) -> None:
        with self.store.events(run["id"]).open("a", encoding="utf-8") as log:

            def emit(event: dict) -> None:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
                log.flush()
                with self.changed:
                    self.changed.notify_all()

            try:
                emit({"type": "phase", "phase": "wait"})
                with GPU:
                    self.engine.unload()
                    report = train(chats, config, self.store.adapter(run["id"]), emit, self._stop)
                run |= {"status": "done", "report": report}
            except Exception as e:  # noqa: BLE001 - the user has to see why it failed
                traceback.print_exc()
                run |= {"status": "failed", "error": explain(e)}
            free_memory()
            self.store.save_run(run)
            self.active = None
            emit({"type": "end", "run": run})


def explain(e: Exception) -> str:
    if isinstance(e, DialogError):
        return str(e)
    if "out of memory" in str(e).lower():
        return "The GPU ran out of memory. Pick a smaller model or close other programs."
    if isinstance(e, OSError):
        return f"Could not load the model. Check your connection and the model name. {str(e)[:200]}"
    return f"{type(e).__name__}: {str(e)[:300]}"
