"""Immutable exchange rate and workday facts for spoken feedback."""
from datetime import date
from decimal import Decimal
import re

from harness.tools.speech import SpeechRule


def _date(value, en):
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError
    return value if en else f"{day.year}年{day.month}月{day.day}日"


def _money(value, code, en):
    from .queries import _NAMES

    if not re.fullmatch(r"[A-Z]{3}", code):
        raise ValueError
    value = str(value)
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,23})(?:\.[0-9]{1,24})?", value) or Decimal(value) <= 0:
        raise ValueError
    unit = " " + code if en else ("元人民币" if code == "CNY" else _NAMES.get(code, code))
    return value + unit


def rate_facts(data, en):
    facts = {k: data[k] for k in ("as_of", "amount", "from_currency", "converted", "to_currency")}
    if facts["from_currency"] == facts["to_currency"]:
        raise ValueError
    return facts, [
        _date(facts["as_of"], en),
        _money(facts["amount"], facts["from_currency"], en),
        _money(facts["converted"], facts["to_currency"], en),
    ]


def calendar_facts(data, en):
    if not 1 <= len(data["days"]) <= 2:
        raise ValueError
    from .queries import _EN_HOLIDAYS

    rows, required = [], []
    for row in data["days"]:
        status, holiday = row["status"], row.get("holiday", "")
        if row["is_workday"] is not (status in ("workday", "makeup_workday")):
            raise ValueError
        if bool(holiday) != (status in ("holiday", "makeup_workday")):
            raise ValueError
        # The public calendar can combine two statutory holidays in a single entry.
        names = re.split(r"[、，和]", holiday) if holiday else []
        occasion = " and ".join(_EN_HOLIDAYS[h] for h in names)
        label = {
            "workday": ("工作日", "workday"),
            "weekend": ("周末休息", "weekend day off"),
            "holiday": (holiday + "放假", "day off for " + occasion),
            "makeup_workday": (holiday + "补班", "makeup workday for " + occasion),
        }[status][int(en)]
        required.extend((_date(row["date"], en), label))
        rows.append({"date": row["date"], "status": status, "is_workday": row["is_workday"],
                     "holiday": holiday})
    return {"days": rows}, required


RATE_SPEECH = SpeechRule("an ECB reference conversion (approximate)", rate_facts)
CALENDAR_SPEECH = SpeechRule("the mainland China work calendar", calendar_facts, calendar=True)
