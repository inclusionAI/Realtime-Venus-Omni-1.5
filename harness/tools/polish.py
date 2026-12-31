"""Verbalize only the facts approved by the registered tool."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import tempfile

from harness._timeout import timeout
from harness.agents.api import TextAPIAgent
from harness.agents.codex import CodexAgentProvider
from harness.agents.config import codex_environment
from harness.agents.llm.backends import _stop_process


class ToolPolishError(ValueError):
    """Only the generic message is safe to expose outside this boundary."""


def _prompt(subject, facts, required, en):
    return (
        f"Turn this verified JSON result for {subject} into one short spoken sentence in "
        + ("English" if en else "Simplified Chinese")
        + ". Output the sentence only. Copy each required phrase verbatim in order, even if repeated. "
          "Add only natural linking words and punctuation. No new facts, weekdays, extra numbers, "
          "explanations, formatting or links. Do not use any tools or files.\n"
          "Required phrases: " + json.dumps(required, ensure_ascii=False)
        + "\nVerified JSON: " + json.dumps(facts, ensure_ascii=False, allow_nan=False)
    )


def _verify(text, required, en, days):
    """Keep the provider's wording, checking immutable facts and unsafe additions."""
    text = text.strip()
    if not 1 <= len(text) <= 240:
        raise ValueError
    rest = text
    gaps = []
    for fact in required:
        before, found, rest = rest.partition(fact)
        if not found:
            raise ValueError
        gaps.append(before)
    gaps.append(rest)
    # No further numbers, markup, new status claims or backend diagnostics.
    if not en and days:
        # Accept a consistent spoken clarification following the calendar status.
        for i, day in enumerate(days, start=1):
            phrase = (r"(?:需要|要|正常|照常)上班" if day["is_workday"]
                      else r"(?:不用|不需要|无需)上班|(?:可以|可)休息")
            gaps[2 * i] = re.sub(phrase, "", gaps[2 * i])
    extra = " ".join(gaps)
    if en:
        valid = re.fullmatch("[a-zA-Z ,.;']*", extra)
        forbidden = (
            r"\b(?:no|not|non|never|minus|makeup|holiday|weekend|workday|off|"
            r"error|key|token|failed|secret|api|backend)\b|n't|[a-z]{16,}|[a-z]\.[a-z]"
        )
    else:
        valid = re.fullmatch(r"[\u3400-\u9fff ，。；、,.;]*", extra)
        forbidden = r"不|非|无|负|没|万|亿|千|百|十|周[一二三四五六日天]|补班|上班|休息|工作日|放假|错误|失败|密钥|异常"
    if not valid or re.search(forbidden, extra, re.IGNORECASE):
        raise ValueError
    return text


async def _codex(config, prompt):
    # Keep the existing CLI login but load no project, user tools or conversation.
    with tempfile.TemporaryDirectory(prefix="venus-polish-") as directory:
        output = Path(directory, "speech.txt")
        args = [
            config.command[0], "exec", "--ephemeral", "--ignore-user-config",
            "--skip-git-repo-check", "--sandbox", "read-only", "--cd", directory,
            "--output-last-message", str(output), "--color", "never",
            "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
            "-c", 'history.persistence="none"', "-c", "project_doc_max_bytes=0",
            "-c", "mcp_servers={}", "-c", 'model_reasoning_effort="low"',
        ]
        for flag in ("shell_tool", "unified_exec", "apps", "hooks", "memories",
                     "multi_agent", "view_image", "remote_plugin"):
            args.extend(("-c", f"features.{flag}=false"))
        if config.model:
            args.extend(("--model", config.model))
        process = await asyncio.create_subprocess_exec(
            *args, "-", cwd=directory, env=codex_environment(), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await process.communicate(prompt.encode("utf-8"))
        finally:
            if process.returncode is None:
                await _stop_process(process)
        if process.returncode or output.is_symlink() or not output.is_file() or output.stat().st_size > 1024:
            raise ValueError
        return output.read_text(encoding="utf-8")


async def polish_tool_result(agent, name: str, data: dict, language: str, *, rule=None) -> str:
    """Use the selected backend outside normal Work, progress and history."""
    try:
        if language not in ("zh", "en"):
            raise ValueError
        en = language == "en"
        if rule is None:
            # Keep standalone callers of this helper compatible with the default catalogue.
            from harness.tools.daily.queries import daily_tools
            rule = daily_tools(structured=True).registry().tools[name].speech
        facts, required = rule.select(data, en)
        if not isinstance(facts, dict) or not facts or not required or not all(
            isinstance(item, str) and item.strip() for item in required
        ):
            raise ValueError("empty speech facts")
        prompt = _prompt(rule.subject, facts, required, en)
        async with timeout(30):
            if isinstance(agent, TextAPIAgent):
                text = await agent.polish_text(prompt, language)
            elif isinstance(agent, CodexAgentProvider):
                text = await _codex(agent.config, prompt)
            else:
                raise ValueError
        return _verify(text, required, en, facts.get("days") if rule.calendar else None)
    except Exception:
        raise ToolPolishError("tool feedback unavailable") from None
