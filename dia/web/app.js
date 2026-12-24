import { act, api, duration, h, num, plural, toast } from "./ui.js";
import { lossChart, smooth } from "./chart.js";

const view = document.getElementById("view");
let state = null;
let leave = () => {}; // cleanup of the current screen
let turn = 0; // grows on every navigation, so a slow screen cannot replace a newer one
const draft = { dataset: null, persona: null, mask: true, model: null, steps: 400, lr: 0.0002, rank: 8 };

const pickRun = (id) => state.runs.find((r) => r.id === id);
const doneRuns = () => state.runs.filter((r) => r.status === "done");
const modelTitle = (id) => state.models.find((m) => m.id === id)?.title ?? id;
const personaName = (p) => ({ assistant: "Responder", user: "Asker" })[p] ?? p;

async function refresh() {
  state = await (await api("state")).json();
  document.getElementById("device").textContent =
    `Running on ${state.device}. Your dialogues never leave this computer.`;
}

async function route() {
  leave();
  leave = () => {};
  const mine = ++turn;
  const [, screen = "data", id] = location.hash.split("/");
  try {
    await refresh();
    if (mine !== turn) return;
    for (const a of document.querySelectorAll("nav a")) {
      const on = a.hash === `#/${screen}`;
      on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
    }
    view.className = screen === "chat" ? "wide" : "";
    await (({ train: trainScreen, chat: chatScreen })[screen] ?? dataScreen)(id);
  } catch (e) {
    view.className = "wide";
    view.replaceChildren(h("div", { className: "panel" }, h("h1", {}, "Could not open this page"), h("p", {}, e.message)));
  }
}

// ------------------------------------------------------------ dialogues

async function dataScreen(id) {
  const current = state.datasets.find((d) => d.id === id) ?? state.datasets[0];
  const mine = turn;
  const open = (d) => {
    if (mine === turn) location.hash = `#/data/${d.id}`;
    else toast(`“${d.name}” is loaded.`);
  };

  const send = async (file) => {
    const body = new FormData();
    body.append("file", file);
    drop.querySelector("p").textContent = "Reading the chat…";
    try {
      open(await (await api("datasets", { method: "POST", body })).json());
    } catch (e) {
      drop.querySelector("p").textContent = formats;
      toast(e.message);
    }
  };
  const formats = "Telegram, WhatsApp, CSV, JSONL or plain text.";
  const input = h("input", {
    type: "file", hidden: true, accept: ".json,.jsonl,.ndjson,.csv,.tsv,.txt,.zip",
    onchange: () => input.files[0] && send(input.files[0]),
  });
  const drop = h(
    "div",
    {
      className: "drop",
      ondragover: (e) => (e.preventDefault(), drop.classList.add("over")),
      ondragleave: () => drop.classList.remove("over"),
      ondrop: (e) => {
        e.preventDefault();
        drop.classList.remove("over");
        if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]);
      },
    },
    h("h2", {}, "Drop a chat export here"),
    h("p", { className: "soft" }, formats),
    h("button", { className: "btn main", onclick: () => input.click() }, "Choose a file"),
    input,
  );

  const side = h(
    "div", { className: "side" }, drop,
    state.datasets.length > 0 &&
      h("ul", { className: "items" }, state.datasets.map((d) =>
        h("li", { className: d.id === current.id ? "on" : "" },
          h("a", { href: `#/data/${d.id}` }, h("b", {}, d.name),
            h("span", { className: "small soft" }, `${d.kind}, ${plural(d.dialogs, "dialogue", "dialogues")}`)),
          h("button", {
            className: "x", ariaLabel: `Remove “${d.name}”`, title: "Remove",
            onclick: act(async () => {
              if (!confirm(`Remove “${d.name}” from the studio? Trained models will stay.`)) return;
              await api(`datasets/${d.id}`, { method: "DELETE" });
              await route();
            }),
          }, "×")))),
    h("div", { className: "stack" },
      h("button", {
        className: "btn",
        onclick: act(async ({ target }) => {
          target.textContent = "Downloading and reading…";
          try {
            open(await (await api("datasets/dailydialog", { method: "POST" })).json());
          } finally {
            target.textContent = "Use ready-made DailyDialog";
          }
        }),
      }, "Use ready-made DailyDialog"),
      h("p", { className: "small soft" }, "Everyday conversations in English, a 2 MB download. Non-commercial use only.")),
    h("details", { className: "small" }, h("summary", {}, "How to export your own chat"),
      h("div", { className: "stack" },
        h("p", {}, h("b", {}, "Telegram. "), "In Telegram Desktop, open the chat, then the “⋮” menu and “Export chat history”. Untick all media and choose JSON as the format."),
        h("p", {}, h("b", {}, "WhatsApp. "), "On your phone, open the chat, then “Export chat” and “Without media”. You can upload the zip as it is."),
        h("p", {}, h("b", {}, "Plain text. "), "One message per line: “Anna: hi”. Leave an empty line between dialogues."))),
  );

  if (!current) {
    view.replaceChildren(side, h("div", { className: "panel" },
      h("h1", {}, "A small model that talks like someone you know"),
      h("p", {}, "Upload a chat and choose whose voice the model should learn. It trains right on this computer, and you compare its replies before and after."),
      h("div", { className: "talk" },
        h("p", { className: "say user" }, "Hi! How was your day?"),
        h("p", { className: "say model", style: { "--voice": "var(--base)" } }, "As a language model, I do not experience…"),
        h("p", { className: "say model" }, "ugh, don't even ask 😅 tell you tonight"))));
    return;
  }
  if (draft.dataset !== current.id) Object.assign(draft, { dataset: current.id, persona: current.persona, model: null });
  const panel = h("div", { className: "panel" }, h("h1", {}, current.name), h("p", { className: "soft" }, "Reading the dialogues…"));
  view.replaceChildren(side, panel);

  let shown = 0;
  const load = async () => {
    const query = new URLSearchParams({ persona: draft.persona, mask: draft.mask });
    const d = await (await api(`datasets/${current.id}?${query}`)).json();
    const talk = h("div", { className: "talk" });
    const show = () => {
      const chat = d.sample[shown % d.sample.length] ?? [];
      talk.replaceChildren(...chat.map((m) => h("p", { className: `say ${m.role === "user" ? "user" : "model"}` }, m.content)));
    };
    show();
    const enough = d.chats >= state.min_chats;
    panel.replaceChildren(
      h("h1", {}, d.name),
      h("fieldset", {}, h("legend", {}, "Whose voice the model learns"),
        h("div", { className: "pills" }, d.speakers.map(([name, count]) =>
          h("label", { title: plural(count, "message", "messages") },
            h("input", {
              type: "radio", name: "persona", checked: name === draft.persona,
              onchange: act(() => ((draft.persona = name), (shown = 0), load())),
            }), h("span", {}, personaName(name)))))),
      h("dl", { className: "facts" },
        [[num(d.chats), "usable dialogues"], [num(d.replies), "replies to learn from"], [num(d.words, 1), "words in an average reply"]]
          .map(([v, k]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))),
      h("label", { className: "check" },
        h("input", { type: "checkbox", checked: draft.mask, onchange: act((e) => ((draft.mask = e.target.checked), load())) }),
        "Hide phone numbers, emails, card numbers and links"),
      h("div", { className: "row apart" }, h("h2", {}, "What the model will see"),
        d.sample.length > 1 && h("button", { className: "link", onclick: () => (shown++, show()) }, "Another dialogue")),
      talk,
      enough
        ? h("a", { className: "btn main", href: "#/train" }, "Go to training")
        : h("p", { className: "note" }, `Training needs at least ${state.min_chats} dialogues with replies from this person. Choose someone else or upload a longer chat.`),
    );
  };
  await load();
}

// ------------------------------------------------------------- training

async function trainScreen(id) {
  if (!draft.dataset || !state.datasets.some((d) => d.id === draft.dataset)) {
    const first = state.datasets[0];
    Object.assign(draft, { dataset: first?.id, persona: first?.persona, model: null });
  }
  const run = pickRun(id) ?? pickRun(state.active) ?? state.runs[0];
  const panel = h("div", { className: "panel" });
  const mine = turn;
  const form = await setupForm();
  if (mine !== turn) return;
  view.replaceChildren(h("div", { className: "side" }, form, runList(run)), panel);
  if (run) follow(run, panel);
  else panel.append(h("h1", {}, "Watch the model learn to talk here"),
    h("p", { className: "soft" }, "During training it keeps answering the same questions, so you can see its speech change."));
}

async function setupForm() {
  if (!draft.dataset)
    return h("div", { className: "stack" }, h("p", {}, "You need some dialogues first."),
      h("a", { className: "btn main", href: "#/data" }, "Upload dialogues"));

  const query = new URLSearchParams({ persona: draft.persona, mask: draft.mask });
  const data = await (await api(`datasets/${draft.dataset}?${query}`)).json();
  draft.model ??= (state.models.find((m) => m.russian === data.russian) ?? state.models[0]).id;
  const known = state.models.some((m) => m.id === draft.model);

  const warning = h("p", { className: "note" }, "These dialogues are in Russian, but this model only knows English. Its replies will make no sense.");
  const check = () => (warning.hidden = !(data.russian && state.models.find((m) => m.id === draft.model)?.russian === false));
  const custom = h("input", {
    type: "text", placeholder: "author/model", value: known ? "" : draft.model, ariaLabel: "Model name on Hugging Face",
    oninput: () => {
      if (custom.value.trim()) draft.model = custom.value.trim();
      for (const r of models.querySelectorAll("input")) r.checked = r.value === draft.model;
      check();
    },
  });
  const models = h("div", { className: "choice" }, state.models.map((m) =>
    h("label", {}, h("input", {
      type: "radio", name: "model", value: m.id, checked: m.id === draft.model,
      onchange: () => ((draft.model = m.id), (custom.value = ""), check()),
    }), h("span", {}, h("b", {}, m.title),
      h("small", {}, `${m.about} ${m.cached ? "Already on disk." : `${num(m.mb)} MB download.`}`)))));
  check();

  const steps = h("input", { type: "number", min: 10, max: 20000, value: draft.steps, oninput: () => ((draft.steps = +steps.value), sync()) });
  const presets = h("div", { className: "choice three" },
    [["Quick", 100], ["Normal", 400], ["Thorough", 1500]].map(([name, n]) =>
      h("label", {}, h("input", { type: "radio", name: "steps", value: n, onchange: () => ((draft.steps = n), (steps.value = n)) }),
        h("span", {}, h("b", {}, name), h("small", {}, plural(n, "step", "steps"))))));
  const sync = () => presets.querySelectorAll("input").forEach((r) => (r.checked = +r.value === draft.steps));
  sync();

  const start = act(async () => {
    const run = await (await api("runs", { json: {
      dataset: draft.dataset, persona: draft.persona, mask: draft.mask, model: draft.model,
      steps: draft.steps, learning_rate: draft.lr, rank: draft.rank,
    } })).json();
    location.hash = `#/train/${run.id}`;
  });
  return h("div", { className: "side" },
    h("p", {}, "Dialogues: ", h("a", { href: `#/data/${draft.dataset}` }, data.name), `. Voice: ${personaName(draft.persona)}.`),
    h("fieldset", { className: "stack" }, h("legend", {}, "Base model"), models,
      h("details", { className: "small", open: !known }, h("summary", {}, "Another one from Hugging Face"), custom)),
    h("fieldset", {}, h("legend", {}, "How long to train"), presets),
    h("details", { className: "small" }, h("summary", {}, "Advanced settings"),
      h("div", { className: "stack" },
        h("label", { className: "field" }, "Steps", steps),
        h("label", { className: "field" }, "Learning rate",
          h("input", { type: "number", step: "any", min: 0, max: 0.01, value: draft.lr, oninput: (e) => (draft.lr = +e.target.value) })),
        h("label", { className: "field" }, "LoRA rank: higher remembers more but overfits sooner",
          h("input", { type: "number", min: 1, max: 128, value: draft.rank, oninput: (e) => (draft.rank = +e.target.value) })))),
    warning,
    h("button", { className: "btn main", disabled: !!state.active, onclick: start }, state.active ? "Training in progress" : "Start training"),
  );
}

function runList(current) {
  if (!state.runs.length) return null;
  const status = { done: "ready", failed: "failed", running: "training" };
  return h("div", {}, h("h2", {}, "Trained models"), h("ul", { className: "items" }, state.runs.map((r) =>
    h("li", { className: r.id === current?.id ? "on" : "" },
      h("a", { href: `#/train/${r.id}` }, h("b", {}, personaName(r.name)),
        h("span", { className: "small soft" }, `${modelTitle(r.config.model)}, ${plural(r.report?.steps ?? r.config.steps, "step", "steps")}, ${status[r.status]}`)),
      r.status !== "running" && h("button", {
        className: "x", ariaLabel: `Delete the model “${r.name}”`, title: "Delete",
        onclick: act(async () => {
          if (!confirm(`Delete the trained model “${r.name}”? This cannot be undone.`)) return;
          await api(`runs/${r.id}`, { method: "DELETE" });
          location.hash === "#/train" ? await route() : (location.hash = "#/train");
        }),
      }, "×")))));
}

function follow(run, panel) {
  const live = { phase: "open", steps: run.config.steps, probes: [], train: [], evals: [], run };
  const reset = () => Object.assign(live, { train: [], evals: [] });
  let probe = 0;
  const chart = lossChart();
  const head = h("div", { className: "stack" });
  const result = h("div", { className: "stack" });
  const speech = h("div", { className: "stack" });
  const table = h("tbody");
  const loss = h("div", { className: "stack" },
    h("h2", {}, "Loss on replies: lower is better"),
    h("div", { className: "legend" },
      h("span", {}, h("i", { className: "key", style: { "border-color": "var(--series-train)" } }), "on training dialogues"),
      h("span", {}, h("i", { className: "key", style: { "border-color": "var(--series-val)" } }), "on unseen dialogues")),
    chart.root,
    h("details", { className: "small" }, h("summary", {}, "The same numbers as a table"),
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Step"), h("th", {}, "Training"), h("th", {}, "Unseen"))), table)));
  panel.replaceChildren(head, result, speech, loss);

  const draw = () => {
    const { run } = live;
    const step = live.train.at(-1)?.x ?? 0;
    const phases = {
      open: "Opening the training log",
      wait: "Waiting for the GPU",
      model: `Loading ${modelTitle(run.config.model)}. The first time, it has to be downloaded`,
      encode: "Preparing the dialogues",
      train: step ? `Step ${num(step)} of ${num(live.steps)}, ${duration(live.eta)} left` : "The model is answering before training",
      score: "Comparing replies before and after",
    };
    const running = run.status === "running";
    head.replaceChildren(
      h("h1", {}, personaName(run.name)),
      h("p", { className: "soft" }, `${modelTitle(run.config.model)} trained on “${run.dataset}”`),
      ...(running ? [
        h("div", { className: "row apart" }, h("p", {}, live.stopping && live.phase === "train" ? "Saving what the model has learned" : phases[live.phase]),
          live.phase === "train" && !live.stopping && h("button", { className: "btn", onclick: act(async () => {
            await api(`runs/${run.id}/stop`, { method: "POST" });
            live.stopping = true;
            draw();
          }) }, "Stop and save")),
        h("div", { className: `bar${live.phase === "train" && !live.stopping ? "" : " wait"}` },
          h("i", { style: live.phase === "train" && !live.stopping ? { width: `${(100 * step) / live.steps}%` } : {} })),
      ] : []),
      ...(run.status === "failed" ? [h("p", { className: "note" }, `Training did not finish. ${run.error}`)] : []),
    );
    result.replaceChildren(...(run.status === "done" ? report(run) : []));

    speech.hidden = !live.evals.length;
    const last = live.steps || 1;
    speech.replaceChildren(
      h("div", { className: "row apart" }, h("h2", {}, "How its speech changes"),
        live.probes.length > 1 && h("button", { className: "link", onclick: () => ((probe = (probe + 1) % live.probes.length), draw()) }, "Another question")),
      h("p", { className: "say user" }, live.probes[probe] ?? ""),
      h("div", { className: "evolve" }, live.evals.flatMap((e) => {
        const share = Math.round(100 * Math.min(1, e.step / last));
        const reply = e.replies[probe]?.trim();
        return [
          h("time", {}, e.step ? `step ${num(e.step)}` : "before"),
          h("p", { className: `say model${reply ? "" : " empty"}`, style: { "--voice": `color-mix(in oklab, var(--tuned) ${share}%, var(--base))` } }, reply || "no reply"),
        ];
      })),
    );
    loss.hidden = !live.train.length;
    const curve = smooth(live.train);
    chart.update({ train: curve, val: live.evals.map((e) => ({ x: e.step, y: e.loss })), steps: live.steps });
    table.replaceChildren(...live.evals.map((e) =>
      h("tr", {}, h("th", {}, num(e.step)), h("td", {}, e.step ? num(curve[e.step - 1]?.y ?? 0, 2) : ""), h("td", {}, num(e.loss, 2)))));
  };

  // Not requestAnimationFrame: training should stay visible in a background tab too.
  let queued = null;
  const redraw = () => (queued ??= setTimeout(() => ((queued = null), draw()), 150));
  const source = new EventSource(`/api/runs/${run.id}/events`);
  source.onopen = reset; // a reconnect replays the run from the start
  source.onmessage = ({ data }) => {
    const e = JSON.parse(data);
    if (e.type === "phase") Object.assign(live, e);
    if (e.type === "step") (live.train.push({ x: e.step, y: e.loss }), (live.eta = e.eta));
    if (e.type === "eval") live.evals.push(e);
    if (e.type === "end") {
      live.run = e.run;
      if (run.status === "running") route();
    }
    redraw();
  };
  source.addEventListener("close", () => source.close());
  leave = () => (source.close(), clearTimeout(queued));
  draw();
}

function report(run) {
  const { base, tuned, human_words, scored, best_step, steps } = run.report;
  const row = (name, about, key, digits) =>
    h("tr", {}, h("th", {}, name, h("small", {}, about)), h("td", {}, num(base[key], digits)), h("td", { className: "big" }, num(tuned[key], digits)));
  const saved = h("p", { className: "note", hidden: true });
  return [
    h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, `Test on unseen dialogues, ${plural(scored, "reply", "replies")}`),
        h("th", {}, h("i", { className: "dot", style: { background: "var(--base)" } }), "before"),
        h("th", {}, h("i", { className: "dot", style: { background: "var(--tuned)" } }), "after"))),
      h("tbody", {},
        row("Perplexity", "how much the real replies surprise the model, lower is better", "perplexity", 1),
        row("Reply length, words", `people in these dialogues: ${num(human_words, 1)}`, "words", 1),
        row("ROUGE-L", "overlap with the real reply, out of 100", "rouge_l", 1),
        row("BLEU", "phrases shared with the real reply, out of 100", "bleu", 1))),
    best_step < steps && h("p", { className: "small soft" },
      best_step ? `The model did best at step ${num(best_step)}, so that version was saved.` : "Training did not improve the replies, so the original version was kept. Try more dialogues."),
    h("div", { className: "row" },
      h("a", { className: "btn main", href: `#/chat/${run.id}` }, "Chat with the model"),
      h("button", { className: "btn", onclick: act(async () => {
        const { path } = await (await api(`runs/${run.id}/export`, { method: "POST" })).json();
        saved.textContent = `Model saved to ${path}`;
        saved.hidden = false;
      }) }, "Save to disk")),
    saved,
  ].filter(Boolean);
}

// --------------------------------------------------------- conversation

const talks = {}; // conversations survive switching screens
const voice = { compare: true, temperature: 0.7, top_p: 0.92, max_new_tokens: 120 };

async function chatScreen(id) {
  const runs = doneRuns();
  const run = runs.find((r) => r.id === id) ?? runs[0];
  if (!run) {
    const [text, href, label] = state.active
      ? ["The model is still training. When it is done, you can compare it with the original here.", "#/train", "Watch it learn"]
      : ["Train your first model, then compare it with the original here.",
         ...(state.datasets.length ? ["#/train", "Go to training"] : ["#/data", "Upload dialogues"])];
    view.replaceChildren(h("div", { className: "panel" }, h("h1", {}, "No one to talk to yet"),
      h("p", {}, text), h("a", { className: "btn main", href }, label)));
    return;
  }
  const talk = (talks[run.id] ??= { base: [], tuned: [] });
  let abort = null;
  leave = () => abort?.abort();

  const columns = { base: h("div", { className: "talk" }), tuned: h("div", { className: "talk" }) };
  const paint = () => {
    for (const [side, el] of Object.entries(columns)) {
      el.replaceChildren(...talk[side].map((m) =>
        h("p", {
          className: `say ${m.role === "user" ? "user" : "model"}${m.waiting && !m.content ? " wait" : ""}`,
          style: side === "base" ? { "--voice": "var(--base)" } : {},
        }, m.content || (m.waiting ? "" : "no reply"))));
      el.scrollTop = el.scrollHeight;
    }
    again.hidden = !talk.tuned.length;
    send.textContent = abort ? "Stop" : "Send";
  };

  const say = act(async () => {
    if (abort) return abort.abort();
    const text = box.value.trim();
    if (!text) return box.focus();
    box.value = "";
    const sides = voice.compare ? ["tuned", "base"] : ["tuned"];
    const body = { run: run.id, temperature: voice.temperature, top_p: voice.top_p, max_new_tokens: voice.max_new_tokens };
    for (const side of sides) {
      talk[side].push({ role: "user", content: text });
      // An empty reply is not a turn the model can continue from.
      body[side] = talk[side].filter((m) => m.content).map(({ role, content }) => ({ role, content }));
      body[side] = body[side].filter((m, i, all) => !(m.role === "user" && all[i + 1]?.role === "user"));
      talk[side].push({ role: "assistant", content: "", waiting: true });
    }
    abort = new AbortController();
    paint();
    try {
      const response = await api("chat", { json: body, signal: abort.signal });
      for await (const e of events(response)) {
        if (e.error) throw new Error(e.error);
        const reply = talk[e.side].at(-1);
        if (e.done) reply.waiting = false;
        else reply.content += e.text;
        paint();
      }
    } catch (e) {
      if (e.name !== "AbortError") throw e;
    } finally {
      abort = null;
      for (const side of sides) talk[side].at(-1).waiting = false;
      paint();
      box.focus();
    }
  });

  const box = h("textarea", {
    rows: 1, placeholder: "Write something", ariaLabel: "Message",
    onkeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) (e.preventDefault(), abort || say());
    },
  });
  const send = h("button", { className: "btn main", onclick: () => say() }, "Send");
  const again = h("button", { className: "link", onclick: () => (abort?.abort(), (talk.base = []), (talk.tuned = []), paint()) }, "Start over");
  const slider = (label, key, min, max, step, digits) => {
    const value = h("span", {}, num(voice[key], digits));
    return h("label", { className: "field" }, h("span", {}, label, ": ", value),
      h("input", { type: "range", min, max, step, value: voice[key], oninput: (e) => ((voice[key] = +e.target.value), (value.textContent = num(voice[key], digits))) }));
  };
  const versus = h("div", { className: "versus" });
  const arrange = () => {
    versus.className = `versus${voice.compare ? "" : " single"}`;
    versus.replaceChildren(...(voice.compare ? [h("section", { className: "voice" },
      h("header", {}, h("h2", {}, "Before training"), h("p", { className: "small soft" }, modelTitle(run.config.model))), columns.base)] : []),
      h("section", { className: "voice" },
        h("header", {}, h("h2", {}, "After training"), h("p", { className: "small soft" }, `Voice: ${personaName(run.name)}`)), columns.tuned));
    paint();
  };

  view.replaceChildren(h("div", { className: "stack" },
    h("div", { className: "row apart" },
      h("div", { className: "row" },
        h("select", { ariaLabel: "Model", style: { width: "auto" }, onchange: (e) => (location.hash = `#/chat/${e.target.value}`) },
          runs.map((r) => h("option", { value: r.id, selected: r.id === run.id }, `${personaName(r.name)}, ${modelTitle(r.config.model)}, ${plural(r.report.steps, "step", "steps")}`))),
        h("label", { className: "check" }, h("input", { type: "checkbox", checked: voice.compare, onchange: (e) => ((voice.compare = e.target.checked), abort?.abort(), (talk.base = []), (talk.tuned = []), arrange()) }), "Compare with the original")),
      again),
    versus,
    h("div", { className: "composer" }, box, send),
    h("details", { className: "small" }, h("summary", {}, "Reply settings"),
      h("div", { className: "tune" },
        slider("Boldness (temperature)", "temperature", 0, 1.5, 0.05, 2),
        slider("Word variety (top-p)", "top_p", 0.1, 1, 0.01, 2),
        slider("Reply length, tokens", "max_new_tokens", 20, 400, 10, 0)))));
  arrange();
  box.focus();
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const p of parts) if (p.startsWith("data: ")) yield JSON.parse(p.slice(6));
  }
}

addEventListener("hashchange", route);
route();
