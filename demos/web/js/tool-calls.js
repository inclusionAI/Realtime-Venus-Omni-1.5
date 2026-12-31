import { t } from "./i18n.js?v=1.5.0-privacy.1";

const live = document.getElementById("tool-calls");
const transcript = document.getElementById("transcript");
const template = document.getElementById("tool-template");
// Each call can finish after a newer one has reached the stage. Keep both
// nodes until completion, then retain only the ID to reject duplicate frames.
const calls = new Map();
let sequence = 0;

function cardFor(event, time) {
  const card = template.content.firstElementChild.cloneNode(true);
  const name = card.querySelector(".tool-name");
  const args = card.querySelector(".tool-args");
  const raw = card.querySelector(".tool-raw");
  const toggle = card.querySelector(".tool-toggle");

  card.querySelector(".tool-time").textContent = time;
  if (event.valid) {
    if (event.name === "ask_backend") card.querySelector(".tool-meta span").dataset.i18n = "agentCall";
    if (event.status === "running" && event.call_id) {
      card.dataset.status = "running";
      card.querySelector(".tool-status").dataset.i18n = "toolRunning";
    }
    name.textContent = event.name;
    for (const [key, value] of Object.entries(event.arguments ?? {})) {
      const label = document.createElement("dt");
      const content = document.createElement("dd");
      label.textContent = key;
      content.dir = "auto";
      content.textContent = typeof value === "string" && value ? value : JSON.stringify(value);
      args.append(label, content);
    }
  } else {
    card.classList.add("is-invalid");
    name.dataset.i18n = "invalidCall";
  }

  raw.id = "delegate-" + ++sequence;
  if (event.raw) raw.textContent = event.raw;
  else raw.dataset.i18n = "toolNoRaw";
  toggle.setAttribute("aria-controls", raw.id);
  toggle.addEventListener("click", () => {
    raw.hidden = !raw.hidden;
    toggle.setAttribute("aria-expanded", String(!raw.hidden));
  });
  for (const node of card.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  return card;
}

export function showToolCall(event, time) {
  if (event.call_id && calls.has(event.call_id)) return;
  const current = cardFor(event, time);
  const history = cardFor(event, time);
  if (event.call_id) {
    calls.set(event.call_id, current.dataset.status === "running" ? [current, history] : null);
  }
  live.replaceChildren(current);
  live.hidden = false;
  transcript.querySelector(".empty-copy")?.remove();
  transcript.append(history);
  transcript.scrollTop = transcript.scrollHeight;
}

function updateCall(id, status, key, text) {
  const cards = calls.get(id);
  if (!cards) return;
  if (status !== "running") calls.set(id, null);
  for (const card of cards) {
    if (!card.isConnected) continue;
    card.dataset.status = status;
    const badge = card.querySelector(".tool-status");
    badge.dataset.i18n = key;
    badge.textContent = t(key);
    const result = card.querySelector(".tool-result");
    result.textContent = typeof text === "string" ? text.trim() : "";
    result.hidden = !result.textContent;
  }
}

export function showToolResult(event) {
  if (event.status === "running") {
    updateCall(event.call_id, "running", "toolRunning", event.text);
  } else if (event.status === "completed") {
    updateCall(event.call_id, "completed", "toolCompleted", event.text);
  } else if (event.status === "partial") {
    updateCall(event.call_id, "partial", "toolPartial", event.text);
  } else if (event.status === "incomplete") {
    updateCall(event.call_id, "incomplete", "toolIncomplete", event.text);
  } else if (event.status === "failed") {
    updateCall(event.call_id, "failed", "toolFailed", event.text);
  }
}

export function endToolCalls() {
  for (const id of calls.keys()) updateCall(id, "interrupted", "toolInterrupted");
}

export function clearToolCalls() {
  calls.clear();
  live.hidden = true;
  live.replaceChildren();
}
