"""Moonshot Chat Completions settings shared by the Omni scoring runners."""

import os
from urllib.request import HTTPRedirectHandler

BASE_URL = "https://api.moonshot.cn/v1"
ENDPOINT = f"{BASE_URL}/chat/completions"
MODEL = "kimi-k3"
TEMPERATURE = 1.0


def api_key() -> str:
    """Read the key only when making a request, never during data preparation."""
    key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set MOONSHOT_API_KEY to score with Kimi K3.")
    if not key.isascii() or not key.isprintable() or " " in key:
        raise RuntimeError("Invalid MOONSHOT_API_KEY format.")
    return key


def request_payload(payload: dict) -> dict:
    """Keep benchmark messages and token budgets intact on the official API."""
    body = dict(payload, model=MODEL, temperature=TEMPERATURE)
    if "max_tokens" in body:
        budget = body.pop("max_tokens")
        if body.setdefault("max_completion_tokens", budget) != budget:
            raise ValueError("Conflicting Kimi completion token budgets")
    return body


class RejectRedirects(HTTPRedirectHandler):
    """Never forward a judge credential to a redirect target."""

    def redirect_request(self, *args, **kwargs):
        return None
