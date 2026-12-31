"""Connect the PA stream to local tools and an optional task backend."""
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
import json
import logging
import unicodedata

from harness import open_omni
from harness.tools import ToolRegistry, load_catalog

LOG = logging.getLogger("uvicorn.error")
ROOT = Path(__file__).resolve().parent


DEFAULT_ASSISTANT_NAME = "Realtime-Venus"


def normalize_assistant_name(value: str) -> str:
    """Keep a short display name inside the identity slot of the model prompt."""
    if not isinstance(value, str):
        raise ValueError("Invalid assistant name")
    name = unicodedata.normalize("NFC", value).strip(" ")
    if not name:
        return DEFAULT_ASSISTANT_NAME
    if (len(name) > 32 or not any(c.isalnum() for c in name)
            or any(not (c.isalnum() or unicodedata.category(c).startswith("M")
                        or c in " ._·-'’") for c in name)):
        raise ValueError("Invalid assistant name")
    return name


def tool_definitions(registry, agent=""):
    """Present only the functions in this conversation's execution registry."""
    if bool(agent) != registry.ask_backend or (not agent and registry.names):
        raise ValueError("unexpected PA tool registry")
    return registry.definitions(agent)


def tool_catalog(catalog=None):
    """Preview the exact same tool definitions without starting any backend."""
    registry = catalog if catalog is not None else load_catalog()
    return {
        "direct": [],
        **{agent: tool_definitions(registry, agent) for agent in ("codex", "gemini", "deepseek")},
    }


def system_prompt(registry, agent="", *, assistant_name=DEFAULT_ASSISTANT_NAME):
    return _render_prompt(tool_definitions(registry, agent), assistant_name)


def _render_prompt(definitions, assistant_name):
    """Only the assistant name and the registered schemas vary between PA sessions."""
    name = normalize_assistant_name(assistant_name)
    entries = [
        json.dumps({"type": "function", "function": spec}, ensure_ascii=False, separators=(",", ":"))
        for spec in definitions
    ]
    tools = "[\n  " + ",\n  ".join(entries) + "\n]" if entries else "[]"
    # The native PA template contains literal JSON braces in its delegate example.
    profile = (ROOT / "pa-profile.txt").read_text(encoding="utf-8").rstrip("\n")
    return profile.replace("{assistant_name}", name).replace("{tools_json}", tools)


def names(enabled, catalog=None):
    if not enabled:
        return ()
    return (catalog if catalog is not None else load_catalog()).names


def describe(agent="", catalog=None, *, assistant_name=DEFAULT_ASSISTANT_NAME):
    if not agent:
        return system_prompt(ToolRegistry(), assistant_name=assistant_name)
    return system_prompt(catalog if catalog is not None else load_catalog(), agent,
                         assistant_name=assistant_name)


class Unavailable(RuntimeError):
    """Delegation was requested but the local owner could not be bound."""


@asynccontextmanager
async def connect(config, tokenizer, *, agent="", api_profile=None,
                  assistant_name=DEFAULT_ASSISTANT_NAME, share_frames=False, language="zh"):
    if language not in ("zh", "en"):
        raise ValueError("Unsupported feedback language")
    delegate = bool(agent)
    async with AsyncExitStack() as stack:
        owner = None
        if agent not in ("", "codex"):
            if api_profile is None or api_profile.provider != agent:
                raise Unavailable()
            from harness.agents.api import create_api_owner

            owner = create_api_owner(api_profile, language=language)
            stack.push_async_callback(owner.aclose)
        catalog = getattr(config, "tool_catalog", None)
        if not delegate:
            catalog = ToolRegistry()
        elif catalog is None:
            catalog = load_catalog(getattr(config, "tools_module", None),
                                   data_file=getattr(config, "harness_data", None))
        session = await stack.enter_async_context(open_omni(
            traces=catalog, tokenizer=tokenizer, language=language, owner=owner,
            config_path=config.agent.path if agent == "codex" else None,
            direct_general=delegate, polish_tools=delegate,
            share_frames=agent == "codex" and share_frames is True,
        ))
        if delegate != session.registry.ask_backend:
            raise Unavailable()
        yield DailyLink(session, agent, assistant_name=assistant_name)


def _tool_status(row, work):
    """Keep direct call results separate from the outcome of a mixed Work."""
    status = row.get("status")
    if status == "ok":
        return "completed"
    if status not in {"delegated", "duplicate", "covered"}:
        return "failed"
    if status == "duplicate" and any(
        other.get("name") == row.get("name") and other.get("arguments") == row.get("arguments")
        and other.get("status") == "failed" for other in work.get("tool_calls", ())
    ):
        return "failed"
    outcome = work.get("outcome")
    if outcome == "partial" and work.get("incomplete_reason"):
        return "incomplete"
    return outcome if outcome in {"completed", "partial", "incomplete"} else "failed"


class DailyLink:
    """The model emits call IDs. Only sampled output IDs may start a Work."""
    def __init__(self, session, agent="", *, assistant_name=DEFAULT_ASSISTANT_NAME):
        self.session = session
        self.tool_definitions = tool_definitions(session.registry, agent)
        self.prompt = _render_prompt(self.tool_definitions, assistant_name)
        self.requests = []
        self.works = {}
        self.feedback = None
        self.reply_to = None

    @property
    def pending(self):
        return bool(self.works) or self.session.protocol.busy

    async def before(self, index, pcm, jpeg):
        self.feedback = await self.session.begin_unit(index, pcm, jpeg)
        self.reply_to = None
        if self.feedback:
            ids = self.works.get(self.feedback.work_id)
            self.reply_to = ids[0] if ids else self.feedback.work_id
            return self.feedback.text
        return None

    async def after(self, index, result, outputs):
        chunk = result["native"]
        ids = list(chunk.token_ids)
        if ids and ids[-1] == self.session.protocol.ids["</unit>"]:
            ids.pop()
        # A length stop can append a synthetic closing tag. Never dispatch it.
        # ThinkerStream accepts only calls closed naturally by the decoder.
        forced = ids.count(self.session.protocol.ids["</delegate>"]) != len(chunk.calls)
        if not self.session.registry.names:
            return await self.session.finish_unit(index, ids, forced=forced)
        self.requests.extend(c["request_id"] for c in chunk.calls)
        outcome = await self.session.finish_unit(index, ids, forced=forced)

        if self.feedback:
            work_id = self.feedback.work_id
            terminal = self.feedback.terminal
            info = self.session.work(work_id) or {}
            records = info.get("tool_calls", [])
            callers = self.works.pop(work_id, []) if terminal else self.works.get(work_id, [])
            LOG.info("feedback injected unit=%s work=%s terminal=%s", index, work_id[:8], terminal)
            text = self.feedback.text.removeprefix("<backend>").removesuffix("</backend>")
            for pos, key in enumerate(callers):
                row = records[pos] if pos < len(records) else {}
                if not terminal and row.get("name") != "ask_backend":
                    continue
                state = _tool_status(row, info) if terminal else "running"
                await outputs.put(dict(type="tool_result", call_id=key, status=state,
                                       text=row.get("text") or text))
        self.feedback = None
        if outcome.aborted:
            for key in self.requests:
                await outputs.put(dict(type="tool_result", call_id=key, status="failed",
                                       text=("The call was interrupted before it returned a result."
                                             if self.session.language == "en" else "调用被打断，未回传结果。")))
            self.requests = []
        elif outcome.work_ids:
            for work_id in outcome.work_ids:
                self.works[work_id] = []
            # Work IDs are in native span order even for a mixed turn.
            if len(self.requests) == len(outcome.call_work_ids):
                for key, work_id in zip(self.requests, outcome.call_work_ids):
                    self.works[work_id].append(key)
            else:
                # Never associate a mismatched or rejected span with another task.
                for key in self.requests:
                    await outputs.put(dict(type="tool_result", call_id=key, status="failed",
                                           text=("Call records do not match. Please refer to the spoken reply."
                                                 if self.session.language == "en" else "调用记录不匹配，请以语音回执为准。")))
            self.requests = []
        return outcome
