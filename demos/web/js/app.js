import { loadCatalog, resetTools, showTools } from "./tool-catalog.js?v=1.5.0-privacy.1";
import { showToolCall, showToolResult, endToolCalls, clearToolCalls } from "./tool-calls.js?v=1.5.0-privacy.1";
import { t, getLanguage, setLanguage } from "./i18n.js?v=1.5.0-privacy.1";
import { Presence } from "./presence.js?v=1.5.0-name.1";
import { AudioPlayer, encode } from "./audio.js?v=1.5.0-name.1";
import { MediaCapture } from "./capture.js?v=1.5.0-name.1";
import { MicrophoneWaveform } from "./waveform.js?v=1.5.0-privacy.1";

const $ = (id) => document.getElementById(id);
const state = {
  mode: "camera",
  modelType: "omni",
  phase: "idle",
  connected: false,
  connecting: false,
  stopping: false,
  epoch: 0,
  socket: null,
  sessionId: null,
  speaker: "Realtime-Venus",
  token: null,
  startedAt: 0,
  configured: null,
  waitingFor: "notConfigured",
  busyElsewhere: false,
  agents: null,
  agent: "",
  shareFramesOnce: false,
  sessionSharesFrames: false,
  sessionTools: null,
  ticket: "",
  openingDevice: false,
  file: null,
  fileUrl: null,
  upload: null,
  uploadState: "",
  muted: false,
  outputMuted: false,
  transcript: new Map(),
  lastBackpressure: 0,
  online: true,
};
const audioTextKeys = new Set(["replaceVideo", "videoReady", "startVideo", "chooseVideo", "uploading", "watching", "videoFinished", "videoFailed", "videoHint"]);
function audioFile() {
  return state.mode === "file" && isAudio(state.file);
}
function isAudio(file) {
  return !!file && (file.type.startsWith("audio/") || /\.(wav|mp3|m4a|flac|ogg|opus|aac|aiff|aif|wma)$/i.test(file.name));
}
function mediaText(key) {
  return t(audioFile() && audioTextKeys.has(key) ? `audio_${key}` : key);
}
function previewMedia() { return $(audioFile() ? "preview-audio" : "preview-video"); }

const devices = { microphone: "", camera: "" };
try {
  Object.assign(
    devices,
    JSON.parse(localStorage.getItem("venus-devices") || "{}"),
  );
} catch {}
const presence = new Presence($("presence-canvas"));
const microphoneWaveform = new MicrophoneWaveform($("mic-visualizer"));
const player = new AudioPlayer({
  ack: send,
  onPlaybackStats: send,
  onText: appendText,
  onActivity: (active) => {
    // A burst of PCM packets can arrive in one tick. Render only on transitions.
    const phase = active ? "speaking" : "listening";
    if (state.connected && phase !== state.phase) setPhase(phase);
  },
  onError: () => {
    notify(t("browserAudio"), true);
    void stopSession().catch(() => {});
  },
});
const capture = new MediaCapture($("preview-video"), {
  onChunk: sendInput,
  onFrame: (jpeg) => {
    if (state.connected && state.socket.bufferedAmount < 128 * 1024)
      send({ type: "video_frame", format: "jpeg", data: jpeg });
  },
  onLevel: (level) => (presence.inputLevel = level),
  onEnded: () => {
    notify(t("deviceEnded"), true);
    void stopSession().catch(() => {});
  },
});
let toastTimer;
function notify(message, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").classList.toggle("error", error);
  $("toast").hidden = false;
  toastTimer = setTimeout(
    () => ($("toast").hidden = true),
    error ? 7000 : 4200,
  );
}
function humanError(error) {
  const key = {
    NotAllowedError: "permissionDenied",
    PermissionDeniedError: "permissionDenied",
    NotFoundError: "deviceMissing",
    NotReadableError: "deviceBusy",
    OverconstrainedError: "deviceMissing",
    InsecureContextError: "insecure",
  }[error?.name];
  return key ? t(key) : error?.message || t("connectionFailed");
}
function setPhase(phase) {
  state.phase = phase;
  document.body.dataset.phase = phase;
  presence.phase = phase;
  render();
}
function send(message) {
  if (state.socket?.readyState === WebSocket.OPEN) {
    state.socket.send(JSON.stringify(message));
    return true;
  }
  return false;
}
function backpressure() {
  if (Date.now() - state.lastBackpressure > 20000) {
    state.lastBackpressure = Date.now();
    notify(t("slowConnection"));
  }
}
function sendInput(pcm, format = "pcm16", sampleRate = 16000) {
  if (!state.connected) return false;
  if (state.socket.bufferedAmount > 256 * 1024) {
    backpressure();
    return false;
  }
  return send({
    type: "audio",
    format,
    sample_rate: sampleRate,
    data: encode(pcm),
  });
}
// Local consent lives in this tab only, separate from an unconfirmed dialog
// selection and from any other tab's active agent reported by the host.
const agentNames = { codex: "Codex", gemini: "Gemini API", deepseek: "DeepSeek API" };
const providers = ["gemini", "deepseek"];
const profiles = new Map(); // Only short-lived tokens and model names, never keys.
const agentDialog = $("agent-dialog");
const agentChoices = $("agent-form").elements.namedItem("agent");
const framePermission = $("agent-share-frames");
const keyField = $("agent-key");
const modelField = $("agent-model");
let saving = null;
function canUseAgent(id) {
  return !!state.ticket && (id === "codex" ? state.agents?.codex?.ready === true :
    providers.includes(id) && profiles.has(id));
}
function updateAgents(status) {
  if (state.ticket && state.ticket !== status.delegate_ticket) {
    // A restarted host may have a different account or workspace.
    state.agent = "";
    $("agent-off").checked = true;
    profiles.clear();
    if (agentDialog.open) closeAgentDialog();
  }
  const previous = state.agents;
  state.agents = status.agents ?? {};
  state.ticket = typeof status.delegate_ticket === "string" ? status.delegate_ticket : "";
  const changed = previous?.codex?.workspace !== state.agents.codex?.workspace;
  if (!canUseAgent(state.agent) || (state.agent === "codex" && changed)) state.agent = "";
  if (state.agent !== "codex") state.shareFramesOnce = false;
  if (agentChoices.value === "codex" && (changed || !canUseAgent("codex"))) {
    $("agent-off").checked = true;
    framePermission.checked = false;
  }
}
function renderAgents(busy) {
  const button = $("agent-button");
  button.disabled = state.connecting || state.stopping;
  button.dataset.active = String(Boolean(state.agent));
  const selected = agentNames[state.agent];
  $("agent-name").textContent = selected || "Agent";
  const title = t(state.connected ? "sessionTools" : "agentTitle");
  button.title = [title, selected || t("agentOff")].join(" · ");
  button.setAttribute("aria-label", button.title);
  if (!agentDialog.open) return;

  $("agent-title").textContent = title;
  const form = $("agent-form");
  form.querySelector("fieldset").hidden = state.connected;
  form.querySelector(".dialog-footer").hidden = state.connected;
  $("agent-intro").textContent = state.connected ? selected || t("agentOff") : t("agentIntro");
  if (state.connected) {
    $("agent-local").hidden = $("agent-api").hidden = true;
    if (state.agent === "codex") {
      $("agent-intro").textContent += " · " + t(state.sessionSharesFrames ? "framesOn" : "framesOff");
    }
    showTools(state.agent, state.sessionTools);
    return;
  }

  const codex = state.agents?.codex;
  const ready = canUseAgent("codex");
  $("agent-codex").disabled = !ready;
  const hint = $("agent-codex-hint");
  const hints = {not_installed: "codexInstall", signed_out: "codexLogin", workspace: "agentNoWorkspace"};
  hint.hidden = !hints[codex?.reason];
  hint.textContent = hint.hidden ? "" : t(hints[codex.reason]);
  $("agent-workspace").textContent = codex?.workspace || t("agentNoWorkspace");

  const choice = agentChoices.value;
  showTools(choice);
  const api = providers.includes(choice);
  $("agent-local").hidden = choice !== "codex";
  framePermission.disabled = choice !== "codex" || !ready || busy || !!saving;
  $("agent-api").hidden = !api;
  keyField.disabled = modelField.disabled = !api || !!saving;
  if (api) {
    const profile = state.agents?.[choice];
    keyField.required = !profiles.has(choice) && profile?.configured !== true;
    keyField.placeholder = t(keyField.required ? "apiEnter" : "apiReuse");
    if (!modelField.value && !modelField.dataset.edited)
      modelField.value = profiles.get(choice)?.model || profile?.model || "";
  }
  $("agent-form").querySelector("fieldset").disabled = busy || !!saving;
  $("agent-save").disabled = busy || !!saving || (api ? !state.ticket : choice === "codex" && !ready);
  $("agent-save").textContent = t(saving ? "apiSaving" : "agentSave");
}
function resetFields() {
  keyField.value = modelField.value = "";
  framePermission.checked = false;
  delete modelField.dataset.edited;
  $("agent-error").hidden = true;
}
function closeAgentDialog() {
  saving?.abort();
  saving = null;
  resetFields();
  agentDialog.close();
}
$("agent-button").onclick = () => {
  resetFields();
  $("agent-" + (state.agent || "off")).checked = true;
  framePermission.checked = state.shareFramesOnce;
  resetTools();
  agentDialog.showModal();
  renderAgents(state.connected);
  agentDialog.querySelector(".agent-body").scrollTop = 0;
  if (!state.connected) {
    cancelStatus();
    void refreshStatus();
    void loadCatalog().then(() => {
      if (agentDialog.open && !state.connected) showTools(agentChoices.value);
    });
  }
};
modelField.oninput = () => { modelField.dataset.edited = "true"; };
$("agent-form").onchange = event => {
  if (event.target.name !== "agent") return;
  resetFields();
  renderAgents(false);
};
$("agent-cancel").onclick = closeAgentDialog;
agentDialog.oncancel = event => {
  event.preventDefault();
  closeAgentDialog();
};
agentDialog.onclose = () => {
  if (!agentDialog.open) closeAgentDialog();
};
$("agent-form").onsubmit = async event => {
  event.preventDefault();
  if (state.connected || state.connecting || state.stopping || saving) return;
  const choice = agentChoices.value;
  if (providers.includes(choice)) {
    const model = modelField.value.trim();
    if (!state.ticket || !model || (keyField.required && !keyField.value.trim())) {
      $("agent-error").textContent = t("apiError");
      $("agent-error").hidden = false;
      return;
    }
    const controller = new AbortController();
    saving = controller;
    const timer = setTimeout(() => controller.abort(), 8000);
    $("agent-error").hidden = true;
    renderAgents(false);
    try {
      const pending = fetch("/api/providers/" + choice, {
        method: "POST", credentials: "omit", redirect: "error", cache: "no-store",
        headers: {"Content-Type": "application/json", "x-venus-ticket": state.ticket},
        body: JSON.stringify({model, api_key: keyField.value.trim(), token: profiles.get(choice)?.token || ""}),
        signal: controller.signal,
      });
      keyField.value = "";
      const response = await pending;
      if (!response.ok) throw Error();
      const {token} = await response.json();
      if (controller !== saving || !agentDialog.open) return;
      if (typeof token !== "string" || !token) throw Error();
      profiles.set(choice, {token, model});
    } catch {
      if (controller === saving && agentDialog.open) {
        $("agent-error").textContent = t("apiError");
        $("agent-error").hidden = false;
      }
      return;
    } finally {
      clearTimeout(timer);
      if (saving === controller) {
        keyField.value = "";
        saving = null;
        renderAgents(false);
      }
    }
  }
  if (choice && !canUseAgent(choice)) return;
  state.agent = choice;
  state.shareFramesOnce = choice === "codex" && !framePermission.disabled && framePermission.checked;
  closeAgentDialog();
  renderAgents(false);
};

function render() {
  const busy = state.connected || state.connecting || state.stopping;
  renderAgents(busy);
  document.body.dataset.mode = state.mode;
  document.body.classList.toggle("in-session", state.connected);
  document.body.dataset.modelType = state.modelType || "loading";
  for (const node of document.querySelectorAll("[data-media-key]")) node.textContent = mediaText(node.dataset.mediaKey);
  $("preview-video").hidden = audioFile();
  $("preview-audio").hidden = !audioFile();
  $("media-preview").classList.toggle("camera", state.mode === "camera");
  $("media-preview").classList.toggle("audio-file", audioFile());
  $("settings-button").disabled = busy;
  const micActive = Boolean(capture.stream) && state.mode !== "file" && !state.stopping;
  microphoneWaveform.setState(micActive, state.muted);
  document.body.classList.toggle("mic-open", micActive);
  for (const button of document.querySelectorAll(".mode-button[data-mode]")) {
    button.classList.toggle("selected", button.dataset.mode === state.mode);
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.mode === state.mode),
    );
    button.disabled = busy;
  }
  $("start-button").hidden = state.connected || state.connecting;
  $("start-button").disabled = busy;
  $("start-label").textContent = mediaText(
    state.stopping
      ? "ending"
      : state.mode === "file"
        ? state.file ? "startVideo" : "chooseVideo"
        : "start",
  );
  $("stop-button").hidden = !(state.connected || state.connecting);
  $("stop-button").lastElementChild.textContent = t(state.connecting ? "cancel" : "end");
  $("stop-button").disabled = state.stopping;
  $("mute-mic").hidden = !state.connected || state.mode === "file";
  $("mute-mic").setAttribute("aria-pressed", String(state.muted));
  $("mute-mic")
    .querySelector("use")
    .setAttribute("href", state.muted ? "#i-mic-off" : "#i-mic");
  $("mute-output").hidden = !state.connected;
  $("mute-output").setAttribute("aria-pressed", String(state.outputMuted));
  $("upload-zone").hidden = state.mode !== "file" || Boolean(state.file);
  const preview = state.mode === "camera" ? Boolean(capture.stream) : state.mode === "file" && Boolean(state.file);
  $("media-preview").hidden = !preview;
  $("experience").classList.toggle("previewing", preview);
  $("replace-video").hidden = state.mode !== "file" || !state.file || busy;
  $("preview-label").textContent = mediaText(state.mode === "camera" ? "yourView" : state.connected ? "watching" : "videoReady");
  previewMedia().controls = state.mode === "file" && !busy;
  const presenceKey = state.connecting
    ? "connecting"
    : state.phase === "speaking"
      ? "speaking"
      : state.connected
        ? state.mode === "file"
          ? "watching"
          : "listening"
        : state.mode === "file"
          ? "videoReady"
          : null;
  $("orb-caption").hidden = !presenceKey;
  $("presence-label").textContent = presenceKey ? mediaText(presenceKey) : "";
  let hint = state.mode === "camera" ? "cameraHint" : state.mode === "file" ? "videoHint" : "startHint";
  if (state.connected)
    hint =
      state.mode === "file"
        ? state.uploadState === "complete"
          ? "videoFinished"
          : "watching"
        : state.muted
          ? "mutedHint"
          : "liveHint";
  if (state.uploadState === "uploading") hint = "uploading";
  if (state.connecting) hint = state.openingDevice ? "openingDevice" : "connecting";
  if (state.stopping) hint = "ending";
  if (!busy && state.busyElsewhere) hint = "busy";
  if (!busy && state.configured === false) hint = state.waitingFor;
  if (!busy && !state.online) hint = "network";
  $("control-hint").textContent = mediaText(hint);
  const status = $("connection-state");
  status.classList.toggle("pending", state.connecting || state.stopping || state.configured === false);
  status.classList.toggle("offline", !state.online);
  status.lastElementChild.textContent = state.stopping
    ? t("ending")
    : state.connecting
      ? t("connecting")
      : state.connected
        ? `${t("live")} · ${elapsed()}`
        : t(!state.online ? "offline" : !state.configured ? "setupNeeded" : state.busyElsewhere ? "inUse" : "available");
  $("reset-button").disabled = state.connecting || state.stopping;
  if (!state.transcript.size)
    $("caption-text").textContent = state.mode === "file" ? mediaText("videoHint") : "";
}
function elapsed() {
  const seconds = Math.max(
    0,
    Math.floor((Date.now() - state.startedAt) / 1000),
  );
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}
function setMode(mode) {
  if (state.connected || state.connecting || state.stopping) return;
  state.mode = mode;
  state.uploadState = "";
  for (const media of [$("preview-video"), $("preview-audio")]) {
    media.pause();
    media.srcObject = null;
    media.removeAttribute("src");
    media.load();
  }
  if (mode === "file" && state.fileUrl) previewMedia().src = state.fileUrl;
  $("video-name").textContent =
    mode === "file" && state.file ? state.file.name : "";
  $("video-time").textContent = "";
  render();
}
// A slow status request must never hold the controls or gate a WebSocket.
let statusRequest = null;
function cancelStatus() {
  statusRequest?.abort();
  statusRequest = null;
}
async function refreshStatus() {
  if (statusRequest || state.connected || state.connecting || state.stopping) return;
  const request = new AbortController();
  statusRequest = request;
  const timer = setTimeout(() => request.abort(), 6000);
  try {
    const probeCodex = agentDialog.open || state.agent === "codex";
    const response = await fetch(probeCodex ? "/api/status?codex=1" : "/api/status",
      {cache: "no-store", signal: request.signal});
    if (!response.ok) throw Error();
    const status = await response.json();
    if (request !== statusRequest) return;
    if (status.model_type !== "omni") throw Error("Expected " + document.title);
    updateAgents(status);
    state.online = true;
    $("frontend-model-name").textContent = status.model;
    state.configured = status.configured;
    state.busyElsewhere = status.busy;
    const workers = status.workers || {};
    state.waitingFor = workers.thinker ? "noTalker" : workers.talker ? "noThinker" : "notConfigured";
  } catch {
    if (request !== statusRequest) return;
    updateAgents({});
    state.online = false;
    state.configured = false;
  } finally {
    clearTimeout(timer);
    if (request === statusRequest) {
      statusRequest = null;
      render();
    }
  }
}
async function bounded(operation, ms, message) {
  let timer;
  try {
    return await Promise.race([
      operation,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(Error(t(message))), ms);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}
function chooseVideo() {
  if (state.connected || state.connecting || state.stopping) return;
  $("video-file").click();
}
async function startSession() {
  if (state.connected || state.connecting || state.stopping) return;
  if (state.mode === "file" && !state.file) {
    chooseVideo();
    return;
  }
  const epoch = ++state.epoch;
  const language = getLanguage();
  cancelStatus();
  state.connecting = true;
  setPhase("connecting");
  try {
    // Unlock both audio contexts during the click. Devices stay closed until ready.
    await bounded(Promise.all([
      player.prime(),
      state.mode === "file" ? null : capture.prepare(),
    ]), 8000, "browserAudio");
    if (epoch !== state.epoch) return;
    state.muted = false;
    state.uploadState = "";
    const ready = await connect(epoch, language);
    if (epoch !== state.epoch) return;
    state.speaker = ready.assistant_name || "Realtime-Venus";
    state.online = state.configured = true;
    state.busyElsewhere = false;
    if (state.mode !== "file") {
      state.openingDevice = true;
      render();
      const started = await bounded(capture.start(state.mode, devices), 30000, "deviceTimeout");
      if (!started || epoch !== state.epoch) return;
      state.openingDevice = false;
      void enumerateDevices();
    }
    if (epoch !== state.epoch) return;
    clearTranscript();
    player.setPlaybackBuffer({ ...ready.playback_buffer, startup_ms: Number($("startup-buffer").value) });
    state.sessionTools = ready.tool_definitions ?? [];
    state.sessionSharesFrames = ready.share_frames === true;
    state.sessionId = ready.session_id;
    state.token = ready.upload_token;
    state.connected = true;
    state.connecting = false;
    state.startedAt = Date.now();
    capture.active = true;
    setPhase("listening");
    if (state.mode === "file") await uploadVideo(epoch);
  } catch (error) {
    if (epoch !== state.epoch) return;
    if (error.code === "configuration") {
      state.configured = false;
      notify(t(state.waitingFor), true);
    } else notify(humanError(error), true);
    await stopSession().catch(() => {});
  }
}
function connect(epoch, language) {
  // Each socket owns its interruptions. Late packets from a stopped reply
  // must not restart speech or clear the next reply.
  const aborted = new Set();
  return new Promise((resolve, reject) => {
    const source = state.mode === "file" ? (audioFile() ? "audio_file" : "video") : "live";
    const query = new URLSearchParams({ mode: state.mode, source, language });
    // A confirmed grant is single-use, including when this attempt is audio-only.
    const visualCodex = state.agent === "codex" && (state.mode === "camera" || source === "video");
    const shareFrames = visualCodex && state.shareFramesOnce;
    state.shareFramesOnce = false;
    if (shareFrames) query.set("share_frames", "1");
    if (state.agent) {
      if (!canUseAgent(state.agent)) return reject(Error(t("agentFailed")));
      query.set("agent", state.agent);
    }
    const protocols = state.agent ? ["venus-v1", "venus." + state.ticket] : [];
    if (profiles.has(state.agent)) protocols.push("provider." + profiles.get(state.agent).token);
    if (assistantName) {
      // Keep names out of URLs and bind the setting to this connection only.
      if (!state.agent) protocols.push("venus-v1");
      const value = encode(new TextEncoder().encode(assistantName));
      protocols.push("assistant." + value.replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, ""));
    }
    const socket = new WebSocket(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?${query}`,
      protocols,
    );
    state.socket = socket;
    let settled = false;
    let serverRejected = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        reject(Error(t("connectionFailed")));
        socket.close();
      }
    }, 20000);
    socket.onmessage = (event) => {
      if (epoch !== state.epoch) return;
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.type === "ready" && ((message.agent ?? "") !== state.agent ||
          (visualCodex ? message.share_frames !== shareFrames : message.share_frames === true) ||
          !Array.isArray(message.tools) ||
          (state.agent ? !message.tools.includes("ask_backend") : message.tools.length !== 0))) {
        message = {type: "fatal_error", code: "agent_unavailable"};
      }
      if (message.type === "ready") {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          resolve(message);
        }
        return;
      }
      if (message.type === "fatal_error") {
        serverRejected = true;
        if (message.code === "invalid_assistant_name") message.error = t("invalidName");
        if (message.code === "agent_unavailable") {
          profiles.delete(state.agent);
          state.agent = "";
          message.error = t("agentFailed");
        }
        const error = Error(
          message.code === "busy"
            ? t("busy")
            : message.code === "configuration"
              ? t(state.waitingFor)
              : message.error || t("connectionFailed"),
        );
        error.code = message.code;
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          reject(error);
        } else {
          notify(humanError(error), true);
          void stopSession().catch(() => {});
        }
        return;
      }
      if (message.type === "tool_call" || message.type === "tool_event") {
        showToolCall(message, elapsed());
        return;
      }
      if (message.type === "tool_result") {
        showToolResult(message);
        return;
      }
      const id = message.utterance_id;
      if (message.type === "playback_abort" || (message.type === "response_end" && message.interrupted)) {
        if (!aborted.has(id)) {
          aborted.add(id);
          player.clear();
        }
      }
      if (message.type === "response_end") finishResponse(message);
      else if (message.type === "playback" && !aborted.has(id)) player.enqueue(message);
      else if (message.type === "playback_end" && !aborted.has(id)) player.finish(id);
      else if (message.type === "text" && !aborted.has(id)) appendText(message.text, id);
      else if (message.type === "model_state" && !player.active) setPhase(message.state);
      else if (message.type === "media_status" || message.type === "video_status") videoStatus(message);
      else if (message.type === "command_error") notify(message.error, true);
    };
    socket.onerror = () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(Error(t("network")));
      }
    };
    socket.onclose = () => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        reject(Error(t("network")));
      }
      if (epoch === state.epoch && !state.stopping && !serverRejected) {
        notify(t("network"), true);
        void stopSession(false).catch(() => {});
      }
    };
  });
}
async function stopSession(notifyServer = true) {
  if (state.stopping) return state.stopPromise;
  if (agentDialog.open) closeAgentDialog();
  state.sessionTools = null;
  state.sessionSharesFrames = false;
  state.stopping = true;
  state.openingDevice = false;
  if (state.connecting && player.context?.state !== "running") player.releaseContext();
  state.connecting = false;
  state.connected = false;
  state.epoch++;
  endToolCalls();
  setPhase("ending");
  state.upload?.abort();
  state.upload = null;
  player.clear();
  capture.active = false;
  const socket = state.socket;
  state.stopPromise = (async () => {
    const stopped = capture.stop();
    try {
      if (socket && socket.readyState !== WebSocket.CLOSED) {
        await new Promise((resolve, reject) => {
          const timer = setTimeout(() => {
            socket.close();
            reject(Error(t("sessionClosing")));
          }, 4000);
          socket.addEventListener(
            "close",
            () => {
              clearTimeout(timer);
              resolve();
            },
            { once: true },
          );
          if (notifyServer && socket.readyState === WebSocket.OPEN)
            socket.send(JSON.stringify({ type: "stop_session" }));
          else socket.close();
        });
      }
      await stopped;
    } finally {
      state.socket = null;
      state.sessionId = null;
      state.token = null;
      state.stopping = false;
      state.uploadState = "";
      $("upload-progress").hidden = true;
      previewMedia().pause();
      setPhase("idle");
      void refreshStatus();
    }
  })();
  try {
    await state.stopPromise;
  } catch (error) {
    notify(humanError(error), true);
    throw error;
  } finally {
    state.stopPromise = null;
  }
}
function selectFile(file) {
  if (!file || state.connected || state.connecting || state.stopping) return;
  if (file.size > 200 * 1024 * 1024) {
    notify(mediaText("fileTooLarge"), true);
    return;
  }
  const validFile = isAudio(file) || file.type.startsWith("video/") || /\.(mp4|mov|webm|mkv|avi)$/i.test(file.name);
  if (!validFile) {
    notify(mediaText("invalidVideo"), true);
    return;
  }
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.file = file;
  state.fileUrl = URL.createObjectURL(file);
  setMode("file");
}
async function uploadVideo(epoch) {
  state.uploadState = "uploading";
  $("upload-progress").hidden = false;
  const bar = $("upload-progress").querySelector("span");
  bar.style.width = "0%";
  render();
  await new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    state.upload = xhr;
    xhr.open(
      "POST",
      `/api/sessions/${encodeURIComponent(state.sessionId)}/${audioFile() ? "audio" : "video"}`,
    );
    xhr.setRequestHeader("X-Venus-Session-Token", state.token);
    xhr.setRequestHeader(
      "Content-Type",
      state.file.type || "application/octet-stream",
    );
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable)
        bar.style.width = `${Math.round((event.loaded / event.total) * 100)}%`;
    };
    xhr.onload = () => {
      state.upload = null;
      if (xhr.status >= 200 && xhr.status < 300) resolve();
      else {
        let detail;
        try {
          detail = JSON.parse(xhr.responseText).detail;
        } catch {}
        reject(Error(detail || mediaText("videoFailed")));
      }
    };
    xhr.onerror = () => reject(Error(t("network")));
    xhr.onabort = () =>
      reject(Object.assign(Error("Upload cancelled"), { name: "AbortError" }));
    xhr.send(state.file);
  });
  if (epoch !== state.epoch) return;
  state.uploadState = "feeding";
  $("upload-progress").hidden = true;
  const video = previewMedia();
  video.currentTime = 0;
  await video.play().catch(() => {});
  render();
}
function videoStatus(message) {
  state.uploadState = message.state;
  if (message.seconds !== undefined)
    $("video-time").textContent = `${+message.seconds.toFixed(1)}s`;
  if (message.state === "feeding") {
    const video = previewMedia();
    if (
      Number.isFinite(video.duration) &&
      Math.abs(video.currentTime - message.seconds) > 2
    )
      video.currentTime = Math.min(video.duration, message.seconds);
  }
  if (message.state === "complete") previewMedia().pause();
  if (message.state === "error") {
    notify(mediaText("videoFailed"), true);
    previewMedia().pause();
  }
  render();
}
function clearTranscript() {
  clearToolCalls();
  state.transcript.clear();
  state.currentResponseId = null;
  $("transcript").replaceChildren();
  const empty = document.createElement("p");
  empty.className = "empty-copy";
  empty.dataset.i18n = "historyEmpty";
  empty.textContent = t("historyEmpty");
  $("transcript").append(empty);
  $("caption").classList.remove("has-speech");
  $("caption-speaker").hidden = true;
  $("caption-text").textContent = "";
}
function finishResponse(message) {
  const entry = state.transcript.get(message.utterance_id);
  if (entry) {
    entry.finished = true;
    entry.node.dataset.status = message.interrupted ? "interrupted" : "completed";
    if (message.interrupted && !entry.node.querySelector("[data-i18n='interrupted']")) {
      const label = document.createElement("span");
      label.dataset.i18n = "interrupted";
      label.textContent = t("interrupted");
      entry.node.querySelector("header").append(" · ", label);
    }
  }
  if (state.currentResponseId === message.utterance_id) {
    if (!player.active) setPhase("listening");
    if (message.interrupted) {
      $("caption-speaker").textContent = `${state.speaker} · ${t("interrupted")}`;
      notify(t("interruptedListening"));
    }
  }
}
function appendText(text, id) {
  if (!text) return;
  const key = id || `text-${state.transcript.size}`;
  let entry = state.transcript.get(key);
  if (!entry) {
    $("transcript").querySelector(".empty-copy")?.remove();
    const node = document.createElement("article");
    node.className = "transcript-entry";
    const heading = document.createElement("header");
    heading.textContent = state.speaker;
    const time = document.createElement("time");
    time.textContent = new Date().toLocaleTimeString(getLanguage(), {
      hour: "2-digit",
      minute: "2-digit",
    });
    heading.append(time);
    const paragraph = document.createElement("p");
    node.append(heading, paragraph);
    $("transcript").append(node);
    entry = { text: "", node, paragraph, time: Date.now(), speaker: state.speaker };
    state.transcript.set(key, entry);
  }
  if (entry.finished) return;
  state.currentResponseId = key;
  $("caption-speaker").textContent = state.speaker;
  // A four-digit year can arrive as two numeric chunks separated by a space.
  entry.text = (entry.text + text).replace(/\b\d(?: ?\d){3}年/g, year => year.replaceAll(" ", ""));
  entry.paragraph.textContent = entry.text;
  $("caption").classList.add("has-speech");
  $("caption-speaker").hidden = false;
  $("caption-text").textContent = entry.text;
  $("caption-text").scrollTop = $("caption-text").scrollHeight;
  $("transcript").scrollTop = $("transcript").scrollHeight;
}
function saveBlob(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
async function enumerateDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const available = await navigator.mediaDevices.enumerateDevices();
    for (const [key, kind] of [
      ["microphone", "audioinput"],
      ["camera", "videoinput"],
    ]) {
      const select = $(key + "-device");
      select.replaceChildren(new Option(t("defaultDevice"), ""));
      for (const [i, device] of available
        .filter((value) => value.kind === kind)
        .entries())
        select.add(
          new Option(device.label || `${t(key === "camera" ? "cameraMode" : key)} ${i + 1}`, device.deviceId),
        );
      select.value = devices[key];
    }
  } catch {}
}
const nameInput = $("assistant-name");
const nameKey = "venus-assistant-name";
let assistantName = "";
function validName(name) {
  return !name || (Array.from(name).length <= 32 && /[\p{L}\p{N}]/u.test(name)
    && !/[^\p{L}\p{M}\p{N} ._·'’-]/u.test(name));
}
try {
  const saved = (localStorage.getItem(nameKey) || "").normalize("NFC").trim();
  if (validName(saved)) assistantName = saved;
} catch {}
function checkName() {
  const valid = validName(nameInput.value.normalize("NFC").trim());
  $("assistant-error").hidden = valid;
  $("assistant-hint").hidden = !valid;
  $("settings-done").disabled = !valid;
  nameInput.setAttribute("aria-invalid", String(!valid));
  nameInput.setCustomValidity(valid ? "" : t("invalidName"));
  return valid;
}
function saveName() {
  if (!checkName()) return;
  assistantName = nameInput.value.normalize("NFC").trim();
  try {
    if (assistantName) localStorage.setItem(nameKey, assistantName);
    else localStorage.removeItem(nameKey);
  } catch {}
}
nameInput.addEventListener("input", checkName);
nameInput.addEventListener("change", saveName);
$("settings-form").addEventListener("submit", saveName);
$("settings-dialog").addEventListener("close", saveName);
const startupBuffer = $("startup-buffer");
try {
  const saved = localStorage.getItem("venus-startup-ms");
  if ([...startupBuffer.options].some(option => option.value === saved)) startupBuffer.value = saved;
} catch {}
startupBuffer.onchange = () => {
  try { localStorage.setItem("venus-startup-ms", startupBuffer.value); } catch {}
};
$("camera-device").onchange = (event) => {
  devices.camera = event.target.value;
  try { localStorage.setItem("venus-devices", JSON.stringify(devices)); } catch {}
};
$("microphone-device").onchange = (event) => {
  devices.microphone = event.target.value;
  try { localStorage.setItem("venus-devices", JSON.stringify(devices)); } catch {}
};
for (const button of document.querySelectorAll(".mode-button[data-mode]"))
  button.onclick = () => setMode(button.dataset.mode);
$("start-button").onclick = () => void startSession();
$("stop-button").onclick = () => void stopSession().catch(() => {});
$("mute-mic").onclick = () => {
  state.muted = !state.muted;
  capture.setMuted(state.muted);
  render();
};
$("mute-output").onclick = () => {
  state.outputMuted = !state.outputMuted;
  player.setMuted(state.outputMuted);
  render();
};
$("video-file").onchange = (event) => void selectFile(event.target.files[0]);
$("replace-video").onclick = () => void chooseVideo();
$("upload-zone").onclick = (event) => {
  event.preventDefault();
  void chooseVideo();
};
$("upload-zone").onkeydown = (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    void chooseVideo();
  }
};
for (const name of ["dragenter", "dragover"])
  $("upload-zone").addEventListener(name, (event) => {
    event.preventDefault();
    $("upload-zone").classList.add("dragging");
  });
for (const name of ["dragleave", "drop"])
  $("upload-zone").addEventListener(name, (event) => {
    event.preventDefault();
    $("upload-zone").classList.remove("dragging");
    if (name === "drop") void selectFile(event.dataTransfer.files[0]);
  });
$("settings-button").onclick = () => {
  void enumerateDevices();
  nameInput.value = assistantName;
  checkName();
  $("settings-dialog").showModal();
};
$("history-button").onclick = () => $("history-dialog").showModal();
for (const dialog of document.querySelectorAll("dialog")) {
  const close = dialog === agentDialog ? closeAgentDialog : () => dialog.close();
  dialog.querySelector(".dialog-close").onclick = close;
  dialog.addEventListener("click", (event) => {
    const rect = dialog.getBoundingClientRect();
    if (
      event.target === dialog &&
      (event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom)
    )
      close();
  });
}
$("reset-button").onclick = async () => {
  const restart = state.connected;
  $("history-dialog").close();
  try {
    await stopSession();
    clearTranscript();
    if (restart && state.mode !== "file") await startSession();
    else notify(t("resetDone"));
  } catch (error) { notify(humanError(error), true); }
};
$("save-transcript").onclick = () => {
  if (!state.transcript.size) {
    notify(t("noTranscript"));
    return;
  }
  saveBlob(
    new Blob(
      [
        [...state.transcript.values()]
          .map(
            (entry) =>
              `${entry.speaker} · ${new Date(entry.time).toLocaleString()}\n${entry.text}`,
          )
          .join("\n\n"),
      ],
      { type: "text/plain;charset=utf-8" },
    ),
    document.title + "-conversation.txt",
  );
};
$("language-button").onclick = () =>
  setLanguage(getLanguage() === "en" ? "zh" : "en");
function renderTheme() {
  const label = t(document.documentElement.dataset.theme === "dark" ? "lightTheme" : "darkTheme");
  $("theme-button").setAttribute("aria-label", label);
  $("theme-button").title = label;
}
window.addEventListener("venus-theme", renderTheme);
window.addEventListener("venus-language", () => {
  renderTheme();
  render();
  void enumerateDevices();
});
window.addEventListener("pagehide", () => {
  profiles.clear();
  closeAgentDialog();
  state.epoch++;
  cancelStatus();
  player.clear();
  state.upload?.abort();
  capture.stop();
  if (state.socket?.readyState === WebSocket.OPEN)
    send({ type: "stop_session" });
  state.socket?.close();
});
window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  updateAgents({});
  state.connected = state.connecting = state.stopping = state.openingDevice = false;
  state.socket = state.sessionId = state.token = state.upload = state.sessionTools = null;
  state.uploadState = "";
  $("upload-progress").hidden = true;
  setPhase("idle");
  void refreshStatus();
});
navigator.mediaDevices?.addEventListener?.(
  "devicechange",
  () => void enumerateDevices(),
);
setInterval(() => {
  if (state.connected) render();
}, 1000);
setInterval(refreshStatus, 5000);
function animate(time) {
  presence.outputLevel = player.amplitude();
  if (microphoneWaveform.active && !document.hidden)
    microphoneWaveform.draw(capture.readWaveform(), time);
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
renderTheme();
render();
void refreshStatus();
