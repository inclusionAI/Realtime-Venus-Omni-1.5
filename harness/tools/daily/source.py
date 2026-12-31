"""Public, read-only tables. No voice, account, amount or individual day leaves the host."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

RATES_URL = "https://api.frankfurter.dev/v2/rates?providers=ecb"
CALENDAR_URLS = (
    "https://raw.githubusercontent.com/NateScarlet/holiday-cn/master/{year}.json",
    "https://cdn.jsdelivr.net/gh/NateScarlet/holiday-cn@master/{year}.json",
)
MAX_BYTES = 256_000


def china_today():
    return datetime.now(timezone(timedelta(hours=8))).date()


class NoData(Exception):
    """The provider or explicit offline bundle cannot answer this lookup."""


def _rates(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty rate table")
    values = {}
    published = rows[0]["date"]
    date.fromisoformat(published)
    for row in rows:
        code, rate = row["quote"], row["rate"]
        if (
            row["base"] != "EUR"
            or row["date"] != published
            or not re.fullmatch(r"[A-Z]{3}", code)
            or code in values
            or type(rate) not in (float, int)
            or not math.isfinite(rate)
            or not 0 < rate < 10**9
        ):
            raise ValueError("inconsistent reference rates")
        values[code] = rate
    if values.setdefault("EUR", 1) != 1 or "CNY" not in values or "USD" not in values:
        raise ValueError("incomplete reference rates")
    return published, values


def _calendar(table, year):
    if (
        table["year"] != year
        or not isinstance(table["days"], list)
        or not table["days"]
    ):
        raise ValueError("wrong or empty calendar")
    days = {}
    for row in table["days"]:
        d = date.fromisoformat(row["date"])
        if (
            d in days
            or d.year not in (year - 1, year)
            or type(row["isOffDay"]) is not bool
            or not re.fullmatch(r"[\u3400-\u9fff、，和·（）() -]{1,32}", row["name"])
        ):
            raise ValueError("invalid holiday")
        days[d] = (row["name"], row["isOffDay"])
    if not any(off and d.year == year for d, (_, off) in days.items()):
        raise ValueError("no holidays in requested year")
    return days


async def _get(url):
    async with (
        httpx.AsyncClient(
            timeout=3.0, follow_redirects=False, trust_env=False
        ) as client,
        client.stream("GET", url, headers={"Accept": "application/json"}) as res,
    ):
        res.raise_for_status()
        raw = bytearray()
        async for part in res.aiter_bytes(16384):
            if len(raw) + len(part) > MAX_BYTES:
                raise ValueError("unexpectedly large table")
            raw.extend(part)
    return json.loads(raw)


async def _fetch(url, *, retry):
    # The calendar has a mirror. The rate table gets one retry on transport
    # failures only. Both attempts fit the default eight-second tool budget.
    try:
        return await asyncio.wait_for(_get(url), timeout=3.5)
    except (httpx.TransportError, asyncio.TimeoutError):
        if not retry:
            raise
        await asyncio.sleep(0.1)
        return await asyncio.wait_for(_get(url), timeout=3.5)


class DailyData:
    """Share validated tables within a registry. Explicit file mode never contacts a network."""

    def __init__(self, data_file=None):
        self.data_file = data_file
        self._locks = {}
        self._cached = {}

    def _read_file(self, key):
        with Path(self.data_file).expanduser().open("rb") as stream:
            body = stream.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("oversized bundle")
        snapshot = json.loads(body)
        if snapshot["format"] != "venus-daily-v1":
            raise ValueError("not a valid daily data bundle")
        return snapshot["tables"][key]

    async def _table(self, key, urls, validate, ttl):
        async with self._locks.setdefault(key, asyncio.Lock()):
            cached = self._cached.get(key)
            if cached and cached[0] > time.monotonic():
                return cached[1:]
            if self.data_file:
                try:
                    raw = await asyncio.to_thread(self._read_file, key)
                    return validate(raw), raw
                except (
                    OSError,
                    KeyError,
                    ValueError,
                    TypeError,
                    OverflowError,
                    RecursionError,
                ) as exc:
                    raise NoData(key) from exc
            for url in urls:
                try:
                    raw = await _fetch(url, retry=len(urls) == 1)
                    value = validate(raw)
                except (
                    httpx.HTTPError,
                    asyncio.TimeoutError,
                    ValueError,
                    KeyError,
                    TypeError,
                    OverflowError,
                    RecursionError,
                ):
                    continue
                self._cached[key] = (time.monotonic() + ttl, value, raw)
                return value, raw
            raise NoData(key)

    async def rates(self):
        return (await self._table("rates", [RATES_URL], _rates, 1800))[0]

    async def holidays(self, year):
        if type(year) is not int or not 2008 <= year <= china_today().year + 1:
            raise NoData(year)
        urls = [url.format(year=year) for url in CALENDAR_URLS]
        table = await self._table(
            str(year), urls, lambda raw: _calendar(raw, year), 43200
        )
        return table[0]

    async def export(self, filename):
        """Fetch fresh public tables only. The destination must be a new file."""
        if self.data_file:
            raise ValueError("use a live source to export data")
        today = china_today()
        (published, _), _ = await asyncio.gather(
            self.rates(), self.holidays(today.year)
        )
        require_fresh(published, today)
        try:
            await self.holidays(today.year + 1)
        except NoData:
            pass  # Next year's notice may not yet exist.
        tables = {k: entry[2] for k, entry in self._cached.items()}
        bundle = {
            "format": "venus-daily-v1",
            "as_of": today.isoformat(),
            "tables": tables,
        }
        body = json.dumps(bundle, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(body) > MAX_BYTES:
            raise ValueError("oversized public tables")
        with Path(filename).expanduser().open("xb") as stream:
            stream.write(body)
        return published, sorted(k for k in tables if k != "rates")


def require_fresh(published, today):
    # ECB rates are published on working days. Do not silently serve stale snapshots.
    if not 0 <= (today - date.fromisoformat(published)).days <= 7:
        raise NoData("stale reference date")


def configured_source(data_file=None):
    return DailyData(data_file or os.environ.get("VENUS_HARNESS_DATA") or None)
