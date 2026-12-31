import {getLanguage, t} from "./i18n.js?v=1.5.0-privacy.1";

const list = document.getElementById("agent-tool-list");
const count = document.getElementById("agent-tool-count");
const message = document.getElementById("agent-tool-message");
let catalog, request, rendered;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function toolRow(tool, agent) {
  const row = node("details");
  row.dataset.tool = tool.name;
  row.name = "agent-tool";
  row.addEventListener("toggle", () => {
    if (row.open && row.isConnected) row.scrollIntoView({block: "nearest"});
  });
  const summary = node("summary");
  const title = node("code", tool.name);
  const key = tool.name === "ask_backend" ? "agentTool_" + agent : "tool_" + tool.name;
  summary.append(title, node("span", t(key, tool.description)));
  row.append(summary);

  const params = node("dl");
  const schema = tool.parameters ?? {};
  for (const [name, field] of Object.entries(schema.properties || {})) {
    const term = node("dt");
    const required = schema.required?.includes(name);
    term.append(node("code", name), node("span", field.type, "param-type"),
      node("span", t(required ? "paramRequired" : "paramOptional"), required ? "required" : ""));
    const hint = t("param_" + tool.name + "_" + name, field.description);
    params.append(term, node("dd", hint));
  }
  if (params.children.length) row.append(params);
  else row.append(node("div", t("noParams"), "no-params"));
  return row;
}

// A draft follows the selected radio button. During a call only the frozen
// definitions returned with that socket's ready message are authoritative.
export function showTools(agent, sessionTools = null) {
  const definitions = sessionTools ?? catalog?.[agent || "direct"];
  const language = getLanguage();
  if (definitions && rendered && rendered.definitions === definitions && rendered.language === language &&
      rendered.agent === agent) return;
  rendered = {definitions, language, agent};
  list.replaceChildren();
  count.textContent = "";
  message.hidden = true;
  if (!Array.isArray(definitions)) {
    message.hidden = catalog === undefined && sessionTools === null;
    message.textContent = t("toolsUnavailable");
    return;
  }
  count.textContent = String(definitions.length);
  if (!definitions.length) {
    message.textContent = t(sessionTools === null ? "noTools" : "noSessionTools");
    message.hidden = false;
  }
  for (const tool of definitions) list.append(toolRow(tool, agent));
}

export async function loadCatalog() {
  if (!request) {
    catalog = undefined;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    request = fetch("/api/tools", {cache: "no-store", signal: controller.signal})
      .then(response => {
        if (!response.ok) throw Error();
        return response.json();
      })
      .then(data => { catalog = data; })
      .catch(() => { catalog = null; })
      .finally(() => { clearTimeout(timer); request = null; });
  }
  await request;
}

export function resetTools() {
  catalog = undefined;
  rendered = null;
  list.replaceChildren();
  count.textContent = "";
  message.hidden = true;
}
