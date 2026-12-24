"""Datasets and runs as plain files in the workspace folder."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

from dia.dialogs import Corpus, DialogError, Turn, parse

DAILYDIALOG = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip"


class Store:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("DIA_HOME") or "workspace").resolve()
        self.datasets = self.root / "datasets"
        self.runs = self.root / "runs"
        self.exports = self.root / "exports"
        for folder in (self.datasets, self.runs):
            folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _checked(item_id: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]{1,64}", item_id):
            raise KeyError(item_id)
        return item_id

    @staticmethod
    def _new_id() -> str:
        return time.strftime("%m%d-%H%M-") + secrets.token_hex(2)

    # datasets

    def add_dataset(self, name: str, corpus: Corpus) -> dict:
        item = {
            "id": self._new_id(),
            "name": name,
            "kind": corpus.kind,
            "persona": corpus.default_persona(),
            "speakers": corpus.speakers()[:12],
            "dialogs": len(corpus.dialogs),
            "created": time.time(),
        }
        folder = self.datasets / item["id"]
        folder.mkdir()
        dialogs = [[asdict(t) for t in d] for d in corpus.dialogs]
        write_json(folder / "dialogs.json", dialogs)
        write_json(folder / "dataset.json", item)
        return item

    def add_dailydialog(self) -> dict:
        try:
            with urllib.request.urlopen(DAILYDIALOG, timeout=60) as r:
                corpus = parse("train.zip", r.read())
        except OSError as e:
            raise DialogError("Could not download DailyDialog. Check your connection.") from e
        return self.add_dataset("DailyDialog", corpus)

    def corpus(self, dataset_id: str) -> Corpus:
        meta = self.dataset(dataset_id)
        dialogs = read_json(self.datasets / dataset_id / "dialogs.json")
        return Corpus(meta["kind"], [[Turn(**t) for t in d] for d in dialogs], meta["persona"])

    def dataset(self, dataset_id: str) -> dict:
        return read_json(self.datasets / self._checked(dataset_id) / "dataset.json")

    def list_datasets(self) -> list[dict]:
        return _newest(self.datasets, "dataset.json")

    def delete_dataset(self, dataset_id: str) -> None:
        shutil.rmtree(self.datasets / self._checked(dataset_id))

    # runs

    def new_run(self, **meta) -> dict:
        run = {"id": self._new_id(), "created": time.time(), "status": "running", **meta}
        (self.runs / run["id"]).mkdir()
        self.save_run(run)
        return run

    def save_run(self, run: dict) -> None:
        write_json(self.runs / run["id"] / "run.json", run)

    def run(self, run_id: str) -> dict:
        return read_json(self.runs / self._checked(run_id) / "run.json")

    def list_runs(self) -> list[dict]:
        return _newest(self.runs, "run.json")

    def adapter(self, run_id: str) -> Path:
        return self.runs / self._checked(run_id) / "adapter"

    def events(self, run_id: str) -> Path:
        return self.runs / self._checked(run_id) / "events.jsonl"

    def delete_run(self, run_id: str) -> None:
        shutil.rmtree(self.runs / self._checked(run_id))


def _newest(folder: Path, filename: str) -> list[dict]:
    items = [read_json(p) for p in folder.glob(f"*/{filename}")]
    return sorted(items, key=lambda i: -i["created"])


def read_json(path: Path):
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError as e:
        raise KeyError(path.parent.name) from e


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    tmp.replace(path)
