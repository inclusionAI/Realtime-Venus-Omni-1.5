"""Build and identify the same Moonshot request for live grading and offline audit."""
import hashlib
import json

import venus_kimi as kimi

MAX_TOKENS = 4096
JUDGE = dict(api=kimi.BASE_URL, model=kimi.MODEL, temperature=kimi.TEMPERATURE,
             max_tokens=MAX_TOKENS, stream=False)


def payload(messages, cap=MAX_TOKENS):
    return kimi.request_payload(dict(messages=messages, max_tokens=cap, stream=JUDGE["stream"]))


def fingerprint(messages, cap=MAX_TOKENS):
    request = dict(endpoint=kimi.ENDPOINT, body=payload(messages, cap))
    encoded = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def check_settings(settings):
    if any(settings.get(name) != value for name, value in JUDGE.items()):
        raise ValueError("ViSpeak report used different Kimi judge settings")
