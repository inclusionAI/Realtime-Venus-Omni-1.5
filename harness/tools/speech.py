"""Describe exactly which facts an external provider may see and must repeat."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SpeechRule:
    subject: str
    select: Callable[[dict, bool], tuple[dict, list[str]]]
    calendar: bool = False

    def __post_init__(self):
        if not isinstance(self.subject, str) or not self.subject.strip() or not callable(self.select):
            raise ValueError("A speech rule requires a subject and a fact selector")


def field_rule(fields) -> SpeechRule:
    """Select explicit, ordered scalar fields. Never forward a whole result object."""
    if (not isinstance(fields, (tuple, list)) or not 1 <= len(fields) <= 12
            or any(not isinstance(k, str) or not k.isidentifier() or len(k) > 64 for k in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("speak_fields must list distinct result keys")
    keys = tuple(fields)

    def select(data, en):
        facts, required = {}, []
        for key in keys:
            value = data[key]
            if type(value) is bool:
                phrase = ("yes" if value else "no") if en else ("是" if value else "否")
            elif type(value) in (int, float) and math.isfinite(value):
                phrase = str(value)
            elif type(value) is str and value.strip() and value.isprintable():
                phrase = value.strip()
            else:
                raise ValueError("a spoken result must be a scalar")
            if len(phrase) > 120 or re.search(r"[<>]|://", phrase):
                raise ValueError("invalid spoken value")
            facts[key] = value
            required.append(phrase)
        if sum(map(len, required)) > 220:
            raise ValueError("spoken result too long")
        return facts, required

    return SpeechRule("a read-only lookup", select)
