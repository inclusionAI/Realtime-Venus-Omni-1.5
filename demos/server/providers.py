"""Web-host-only API profiles. Browsers get opaque handles, never stored keys."""
import os
import secrets
from collections import OrderedDict
from time import monotonic

from harness.agents.api import APIProfile


DEFAULTS = {"gemini": "gemini-flash-latest", "deepseek": "deepseek-flash"}


class Profiles:
    """Each tab keeps its own handles, which are rotated on save."""

    def __init__(self, environ=None):
        env = os.environ if environ is None else environ
        self.models = {}
        for name, default in DEFAULTS.items():
            model = env.get(name.upper() + "_MODEL", "").strip() or default
            try:
                APIProfile(name, model, "validation")
            except ValueError:
                # Never echo an unrelated environment value into the page.
                model = default
            self.models[name] = model
        self._keys = {name: env.get(name.upper() + "_API_KEY", "").strip()
                      for name in DEFAULTS}
        self._profiles = OrderedDict()

    def public(self):
        self.expire()
        return {name: {"model": self.models[name], "configured": bool(self._keys[name])}
                for name in DEFAULTS}

    def expire(self):
        now = monotonic()
        while self._profiles and next(iter(self._profiles.values()))[0] <= now:
            self._profiles.popitem(last=False)
        return now

    def resolve(self, name, handle):
        now = self.expire()
        entry = self._profiles.get(handle)
        if not entry or entry[1].provider != name:
            return None
        self._profiles[handle] = (now + 3600, entry[1])
        self._profiles.move_to_end(handle)
        return entry[1]

    def save(self, name, body):
        if name not in DEFAULTS or not isinstance(body, dict):
            raise ValueError()
        if set(body) - {"api_key", "model", "token"} or not all(
            isinstance(value, str) for value in body.values()
        ):
            raise ValueError()
        handle = body.get("token", "")
        previous = self.resolve(name, handle)
        if handle and previous is None and not body.get("api_key"):
            raise ValueError()
        key = body.get("api_key") or (previous.api_key if previous else self._keys[name])
        if not (1 <= len(key) <= 4096 and key.isascii() and key.isprintable() and " " not in key):
            raise ValueError()
        profile = APIProfile(name, body.get("model", self.models[name]), key)
        if previous:
            del self._profiles[handle]
        token = secrets.token_urlsafe(32)
        self._profiles[token] = (monotonic() + 3600, profile)
        if len(self._profiles) > 64:
            self._profiles.popitem(last=False)
        return token
