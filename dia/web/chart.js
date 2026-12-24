import { h, num, s } from "./ui.js";

const M = { left: 40, right: 12, top: 10, bottom: 26 };
const H = 240;

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((x) => x >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step / 1e6; v += step) out.push(+v.toFixed(6));
  return out;
}

// Loss by step: a smoothed training line and the checkpoints on unseen dialogues.
export function lossChart() {
  const svg = s("svg", { role: "img", tabindex: "0", "aria-label": "Loss by training step" });
  const tip = h("div", { className: "tip", hidden: true });
  const root = h("div", { className: "chart" }, svg, tip);
  let data = { train: [], val: [], steps: 1 };
  let hover = null;

  function draw() {
    const W = root.clientWidth;
    if (!W) return;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const all = [...data.train, ...data.val].map((p) => p.y);
    if (!all.length) return svg.replaceChildren();
    const pad = (Math.max(...all) - Math.min(...all)) * 0.08 || 0.1;
    const lo = Math.min(...all) - pad;
    const hi = Math.max(...all) + pad;
    const x = (v) => M.left + (v / data.steps) * (W - M.left - M.right);
    const y = (v) => M.top + ((hi - v) / (hi - lo)) * (H - M.top - M.bottom);
    const line = (points) => points.map((p, i) => `${i ? "L" : "M"}${x(p.x)} ${y(p.y)}`).join("");
    const stroke = { fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" };

    svg.replaceChildren(
      ...ticks(lo, hi, 4).flatMap((v) => [
        s("line", { class: "grid", x1: M.left, x2: W - M.right, y1: y(v), y2: y(v) }),
        s("text", { x: M.left - 8, y: y(v) + 4, "text-anchor": "end" }, num(v, 1)),
      ]),
      ...ticks(0, data.steps, W < 500 ? 3 : 6).map((v) =>
        s("text", { x: x(v), y: H - 6, "text-anchor": v ? "middle" : "start" }, num(v)),
      ),
      s("path", { d: line(data.train), stroke: "var(--series-train)", ...stroke }),
      s("path", { d: line(data.val), stroke: "var(--series-val)", ...stroke }),
      ...data.val.map((p) =>
        s("circle", { cx: x(p.x), cy: y(p.y), r: 5, fill: "var(--series-val)", stroke: "var(--panel)", "stroke-width": 2 }),
      ),
    );

    tip.hidden = hover == null;
    if (hover == null) return;
    const at = Math.max(0, Math.min(hover, Math.max(...[...data.train, ...data.val].map((p) => p.x))));
    const near = (points) => points.reduce((a, b) => (Math.abs(b.x - at) < Math.abs(a.x - at) ? b : a), points[0]);
    const t = near(data.train);
    const v = near(data.val);
    svg.append(s("line", { class: "cross", x1: x(at), x2: x(at), y1: M.top, y2: H - M.bottom }));
    const row = (color, value, label) =>
      h("div", {}, h("i", { className: "key", style: { "border-color": color } }), h("b", {}, num(value, 2)), label);
    tip.replaceChildren(
      h("div", {}, `Step ${num(at)}`),
      t && row("var(--series-train)", t.y, "training"),
      v && row("var(--series-val)", v.y, `unseen, step ${num(v.x)}`),
    );
    const left = x(at) + 14;
    tip.style.left = `${left + tip.offsetWidth > W ? x(at) - 14 - tip.offsetWidth : left}px`;
  }

  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const share = (e.clientX - box.left - M.left) / (box.width - M.left - M.right);
    hover = Math.round(share * data.steps);
    draw();
  });
  const leave = () => ((hover = null), draw());
  svg.addEventListener("pointerleave", leave);
  svg.addEventListener("blur", leave);
  svg.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!move) return;
    e.preventDefault();
    hover = Math.max(0, Math.min(data.steps, (hover ?? 0) + move * Math.ceil(data.steps / 40)));
    draw();
  });
  new ResizeObserver(draw).observe(root);
  return { root, update: (next) => ((data = next), draw()) };
}

export function smooth(points) {
  let mean = 0;
  return points.map((p, i) => {
    mean = 0.93 * mean + 0.07 * p.y;
    return { x: p.x, y: mean / (1 - 0.93 ** (i + 1)) };
  });
}
