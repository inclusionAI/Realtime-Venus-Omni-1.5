"""The Kimi-K3 transport and validated-verdict cache used in the reference run."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from threading import Condition, Lock, local
from time import monotonic, sleep

try:
    import httpx
except ImportError:
    httpx = None
from llm_judge import (
    APIJudge, CORE_SYSTEM_PROMPT, EARLY_SYSTEM_PROMPT, INTERRUPT_PARTIAL_SYSTEM_PROMPT,
    JudgeAPICallError, extract_first_json_object,
)
from prepare import save
from protocol import PROTOCOL, kimi

CONFIG = PROTOCOL["judge"]
SCHEMAS = {
    EARLY_SYSTEM_PROMPT: {"flag": str, "rationale": str},
    CORE_SYSTEM_PROMPT: {"trigger_phrase": str, "spoiler": bool, "rationale": str},
    INTERRUPT_PARTIAL_SYSTEM_PROMPT: {"hallucination": bool, "rationale": str},
}


@dataclass
class JudgeCompletion:
    model: str
    id: str
    finish_reason: str
    content: str


class JudgeRequestError(RuntimeError):
    def __init__(self, kind: str, status=None):
        self.kind = kind
        self.status = status
        super().__init__(f"{kind} (HTTP {status})")


class HttpxKimiTransport:
    def __init__(self, concurrency: int, request_spacing: float):
        if httpx is None:
            raise RuntimeError("Online grading requires httpx")
        self.client = httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=120,
            limits=httpx.Limits(max_connections=max(concurrency, 4), max_keepalive_connections=0),
        )
        self.request_spacing = request_spacing
        self.next_request = 0.0
        self.request_condition = Condition()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    def _completion(self, payload: dict) -> JudgeCompletion:
        headers = {"Authorization": f"Bearer {kimi.api_key()}", "Content-Type": "application/json"}
        max_attempts = 6
        for attempt in range(max_attempts):
            with self.request_condition:
                while (delay := self.next_request - monotonic()) > 0:
                    self.request_condition.wait(delay)
                self.next_request = monotonic() + self.request_spacing
            try:
                resp = self.client.post(kimi.ENDPOINT, headers=headers, json=payload)
                status = resp.status_code
                if status == 200:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise ConnectionError("No Kimi completion choice")
                    first = choices[0]
                    msg = first.get("message") or {}
                    content = msg.get("content") or ""
                    if isinstance(content, list):
                        content = "".join(
                            part.get("text", "") for part in content if isinstance(part, dict)
                        )
                    return JudgeCompletion(
                        model=str(data.get("model") or ""),
                        id=str(data.get("id") or ""),
                        finish_reason=str(first.get("finish_reason") or ""),
                        content=str(content),
                    )
                transient = status in (408, 429) or status >= 500
                if not transient or attempt == max_attempts - 1:
                    raise JudgeRequestError("HTTPStatusError", status)
                retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                try:
                    wait = max(1.0, float(retry_after)) if retry_after else min(60.0, 5.0 * (attempt + 1))
                except ValueError:
                    wait = min(60.0, 10.0 * (attempt + 1))
                if status == 429:
                    with self.request_condition:
                        self.next_request = max(self.next_request, monotonic() + wait)
                    print(f"Primary judge HTTP 429, pausing new calls for {wait:.1f}s (attempt {attempt + 1})", flush=True)
                else:
                    print(f"Primary judge HTTP {status}, retrying after {wait:.1f}s (attempt {attempt + 1})", flush=True)
                    sleep(wait)
            except (httpx.TransportError, ConnectionError, json.JSONDecodeError) as exc:
                if attempt == max_attempts - 1:
                    raise JudgeRequestError(type(exc).__name__, None) from None
                wait = min(30.0, 3.0 * (attempt + 1))
                print(f"Primary judge {type(exc).__name__}, retrying after {wait:.1f}s (attempt {attempt + 1})", flush=True)
                sleep(wait)
        raise JudgeRequestError("ExhaustedRetries", None)


def valid_response(record, system_prompt, request_key):
    if (record.get("request_sha256") != request_key or record.get("settings") != CONFIG
            or record.get("model") != kimi.MODEL or record.get("finish_reason") != "stop" or not record.get("id")):
        return False
    value = extract_first_json_object(record["content"])
    if not value:
        return False
    score = value.get("score")
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        return False
    if any(not isinstance(value.get(key), expected) for key, expected in SCHEMAS[system_prompt].items()):
        return False
    return system_prompt != EARLY_SYSTEM_PROMPT or value["flag"] in {"Neutral", "FP_Hallucination"}


class KimiScorer(APIJudge):
    def __init__(self, transport: HttpxKimiTransport, cache: Path):
        super().__init__(
            api_url=kimi.ENDPOINT,
            api_key="transport",
            model=kimi.MODEL,
            max_tokens=CONFIG["max_tokens"],
            temperature=kimi.TEMPERATURE,
        )
        self.transport = transport
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.locks = [Lock() for _ in range(64)]
        self.stat_lock = Lock()
        self.stats = {"cache_hit": 0, "api_call": 0}
        self.receipt = local()

    def _generate(self, system_prompt, user_prompt):
        payload = request_payload(system_prompt, user_prompt)
        request_key = request_hash(payload)
        cached = self.cache / f"{request_key}.json"
        with self.locks[int(request_key[:2], 16) % len(self.locks)]:
            if cached.is_file():
                record = json.loads(cached.read_text(encoding="utf-8"))
                if not valid_response(record, system_prompt, request_key):
                    raise ValueError(f"Invalid cached Kimi verdict {request_key}.")
                with self.stat_lock:
                    self.stats["cache_hit"] += 1
            else:
                for attempt in range(2):
                    try:
                        response = self.transport._completion(payload)
                    except JudgeRequestError as error:
                        raise JudgeAPICallError(f"Kimi request failed ({error.kind}, HTTP {error.status}).") from None
                    record = {
                        "settings": CONFIG,
                        "model": response.model,
                        "id": response.id,
                        "finish_reason": response.finish_reason,
                        "content": response.content,
                        "request_sha256": request_key,
                    }
                    if response.model != self.model:
                        raise ValueError("The responding judge model is different from the configured model.")
                    if valid_response(record, system_prompt, request_key):
                        save(cached, record)
                        with self.stat_lock:
                            self.stats["api_call"] += 1
                        break
                    print(f"Kimi returned an invalid verdict for {request_key[:12]} (attempt {attempt + 1}).", flush=True)
                else:
                    raise JudgeAPICallError(f"No valid Kimi verdict for request {request_key[:12]}.")
        self.receipt.value = {key: value for key, value in record.items() if key != "content"}
        return record["content"]

    def judge_early(self, slot, full_context, actual_text):
        category, score, detail = super().judge_early(slot, full_context, actual_text)
        return category, score, {**detail, "judge_receipt": self.receipt.value}

    def judge_core(self, slot, full_context, actual_text, future_answers):
        score, detail = super().judge_core(slot, full_context, actual_text, future_answers)
        return score, {**detail, "judge_receipt": self.receipt.value}

    def judge_interrupted_partial(self, slot, actual_text):
        detail = super().judge_interrupted_partial(slot, actual_text)
        return {**detail, "judge_receipt": self.receipt.value}



def request_payload(system, user):
    return kimi.request_payload({
        "max_tokens": CONFIG["max_tokens"],
        "stream": CONFIG["stream"],
        "messages": [
            {"role": role, "content": [{"type": "text", "text": value}]}
            for role, value in (("system", system), ("user", user))
        ],
    })


def request_hash(payload):
    request = {"endpoint": kimi.ENDPOINT, "body": payload}
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


class PlanJudge(APIJudge):
    def __init__(self):
        self.requests = {}

    def _generate(self, system, user):
        key = request_hash(request_payload(system, user))
        self.requests[key] = (system, user)
        return '{"flag":"Neutral","score":0,"trigger_phrase":"","spoiler":false,"rationale":""}'


class Offline:
    def _completion(self, payload):
        raise RuntimeError(f"Missing verified offline Kimi verdict: {request_hash(payload)}")
