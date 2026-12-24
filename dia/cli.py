"""Command line: `dia` opens the studio, the other commands do the same without a browser."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from dia.dialogs import DialogError
from dia.store import Store


def main() -> None:
    p = argparse.ArgumentParser(prog="dia", description=__doc__)
    p.add_argument("--home", help="workspace folder (default: ./workspace or $DIA_HOME)")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("serve", help="open the studio in the browser (default)")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--no-browser", action="store_true")

    t = sub.add_parser("train", help="fine-tune on a chat export or on `dailydialog`")
    t.add_argument("file", help="path to a chat export, or the word `dailydialog`")
    t.add_argument("--persona", help="whose voice the model learns")
    t.add_argument("--model", default="EleutherAI/pythia-160m")
    t.add_argument("--steps", type=int, default=400)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--keep-private", action="store_true", help="do not mask phones, emails, links")

    for name, about in (("chat", "talk to a trained run"), ("export", "write a standalone model")):
        c = sub.add_parser(name, help=about)
        c.add_argument("run")
    h = sub.add_parser("push", help="upload a run to the Hugging Face Hub, private by default")
    h.add_argument("run")
    h.add_argument("repo", help="user/name")
    h.add_argument("--public", action="store_true")
    h.add_argument("--space", action="store_true", help="also create a Gradio Space")
    sub.add_parser("runs", help="list trained runs")

    args = p.parse_args()
    store = Store(args.home)
    try:
        _COMMANDS[args.command or "serve"](args, store)
    except DialogError as e:
        sys.exit(str(e))
    except KeyError as e:
        sys.exit(f"Not found: {e.args[0]}. To list trained runs: dia runs")
    except KeyboardInterrupt:
        pass


def _serve(args, store: Store) -> None:
    import uvicorn

    from dia.server import create_app

    port, host = getattr(args, "port", 7860), getattr(args, "host", "127.0.0.1")
    url = f"http://localhost:{port}"
    print(f"DiaLLM: {url}\nData: {store.root}")
    if not getattr(args, "no_browser", False):
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(create_app(store), host=host, port=port, log_level="warning")


def _train(args, store: Store) -> None:
    from dia.dialogs import parse
    from dia.engine import Engine
    from dia.jobs import Trainer
    from dia.store import read_json
    from dia.training import TrainConfig

    if args.file == "dailydialog":
        dataset = store.add_dailydialog()
    else:
        path = Path(args.file)
        corpus = parse(path.name, path.read_bytes())
        dataset = store.add_dataset(corpus.title or path.name, corpus)
    trainer = Trainer(store, Engine())
    config = TrainConfig(model=args.model, steps=args.steps, learning_rate=args.lr)
    persona = args.persona or dataset["persona"]
    run = trainer.start(dataset["id"], persona, not args.keep_private, config)
    print(f"{run['id']}: {persona}, {args.model}")
    shown = 0
    try:
        while trainer.active:
            with trainer.changed:
                trainer.changed.wait(1)
            shown = _progress(store.events(run["id"]), shown)
    except KeyboardInterrupt:
        print("\nStopping and saving…")
        trainer.stop(run["id"])
        while trainer.active:
            with trainer.changed:
                trainer.changed.wait(1)
    run = read_json(store.runs / run["id"] / "run.json")
    if run["status"] == "failed":
        sys.exit("\n" + run["error"])
    r = run["report"]
    print(f"\nPerplexity {r['base']['perplexity']:.1f} -> {r['tuned']['perplexity']:.1f}")
    print(f"Talk to it: dia chat {run['id']}")


def _progress(path: Path, shown: int) -> int:
    """Print the latest step once; on a terminal the line updates in place."""
    import json

    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    steps = [e for e in map(json.loads, lines[-3:]) if e["type"] == "step"]
    if steps and (step := steps[-1]["step"]) != shown and (sys.stdout.isatty() or step % 50 == 0):
        line = f"step {step}  loss {steps[-1]['loss']:.2f}  {steps[-1]['eta']:.0f} s left"
        print(f"\r{line:<50}", end="" if sys.stdout.isatty() else "\n", flush=True)
        return step
    return shown


def _chat(args, store: Store) -> None:
    from dia.engine import Engine, Sampling, generate

    run = store.run(args.run)
    model, fmt = Engine().get(run["config"]["model"], store.adapter(args.run))
    history: list[dict[str, str]] = []
    print("Say something. An empty line ends the chat.")
    while text := input("\nyou: ").strip():
        history.append({"role": "user", "content": text})
        print(f"{run['name']}: ", end="")
        reply = ""
        for piece in generate(model, fmt, history, Sampling()):
            print(piece, end="", flush=True)
            reply += piece
        print()
        history.append({"role": "assistant", "content": reply})


def _export(args, store: Store) -> None:
    from dia.export import export

    print(export(store, args.run))


def _push(args, store: Store) -> None:
    from dia.export import push

    print(push(store, args.run, args.repo, args.public, args.space))


def _runs(args, store: Store) -> None:
    for r in store.list_runs():
        print(f"{r['id']}  {r['status']:<8}  {r['name']}  ({r['config']['model']})")


_COMMANDS = {
    "serve": _serve,
    "train": _train,
    "chat": _chat,
    "export": _export,
    "push": _push,
    "runs": _runs,
}
