// Small DOM helpers. All text goes through text nodes: chat content is never parsed as HTML.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value == null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "style") for (const [k, v] of Object.entries(value)) el.style.setProperty(k, v);
    else if (key in el && key !== "list") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat(3).filter((c) => c != null && c !== false));
  return el;
}

export function s(tag, props = {}, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) if (v != null) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

export async function api(path, options = {}) {
  if (options.json) {
    options = { method: "POST", ...options, body: JSON.stringify(options.json) };
    options.headers = { "Content-Type": "application/json" };
  }
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error("The server is not responding. Check that dia is still running.");
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    throw new Error(typeof detail === "string" ? detail : "Check the values you entered.");
  }
  return response;
}

let timer;
export function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (el.hidden = true), 7000);
}

// Runs an action, blocks its button meanwhile and shows any error.
export const act = (fn) => async (event) => {
  const button = event?.currentTarget?.tagName === "BUTTON" ? event.currentTarget : null;
  if (button) button.disabled = true;
  try {
    await fn(event);
  } catch (e) {
    toast(e.message);
  } finally {
    if (button) button.disabled = false;
  }
};

export const num = (n, digits = 0) =>
  n.toLocaleString("en", { maximumFractionDigits: digits, minimumFractionDigits: digits });
export const plural = (n, one, many) => `${num(n)} ${n === 1 ? one : many}`;
export function duration(sec) {
  if (sec < 60) return `${Math.max(1, Math.round(sec))} s`;
  return sec < 5400 ? `${Math.round(sec / 60)} min` : `${num(sec / 3600, 1)} h`;
}
