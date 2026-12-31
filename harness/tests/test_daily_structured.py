"""Offline contracts for data-only daily tools and custom trace return values."""

import unittest
from datetime import date
from unittest.mock import AsyncMock, patch

from harness import Fact, Traces, daily_tools
from harness.tools.daily.source import CALENDAR_URLS, RATES_URL


class StructuredDaily(unittest.IsolatedAsyncioTestCase):
    async def test_data_mode_skips_presenters_and_preserves_business_fields(self):
        today = date(2026, 12, 29)
        source = AsyncMock()
        source.rates.return_value = (today.isoformat(), {"USD": 1.2, "CNY": 8.1})
        source.holidays.return_value = {date(2027, 1, 2): ("元旦", True)}
        fx = {"amount": 100, "from_currency": "美元", "to_currency": "rmb"}
        schedule = {"date": "这个周末"}
        with (
            patch("harness.tools.daily.queries.china_today", return_value=today),
            patch("harness.tools.daily.queries.configured_source", return_value=source),
        ):
            raw = daily_tools(structured=True).registry().tools
            with (
                patch("harness.tools.daily.queries._spoken_amount", side_effect=AssertionError),
                patch("harness.tools.daily.queries._spoken_workday", side_effect=AssertionError),
            ):
                money = await raw["get_exchange_rate"].execute(fx, "zh")
                days = await raw["check_workday"].execute(schedule, "zh")
            for lang in ("zh", "en"):
                legacy = daily_tools(language=lang).registry().tools
                for name, args, fact in (
                    ("get_exchange_rate", fx, money),
                    ("check_workday", schedule, days),
                ):
                    original = await legacy[name].execute(args, lang)
                    self.assertTrue(original.text)
                    self.assertEqual(fact, Fact("", original.data))

        self.assertEqual(money.data, {
            "as_of": "2026-12-29", "amount": "100", "converted": "675",
            "from_currency": "USD", "to_currency": "CNY", "source": RATES_URL,
        })
        self.assertEqual(days.data, {
            "days": [
                {"date": "2027-01-02", "status": "holiday", "holiday": "元旦", "is_workday": False},
                {"date": "2027-01-03", "status": "weekend", "holiday": "", "is_workday": False},
            ],
            "calendar": CALENDAR_URLS[0].format(year=2027),
        })

    async def test_custom_tool_data_and_legacy_envelopes(self):
        traces = Traces()

        @traces.trace
        def lookup():
            return value

        tool = traces.registry().tools["lookup"]
        for value, expected in (
            ({"count": 2}, Fact("", {"count": 2})),
            ({"text": "sku", "id": 7}, Fact("", {"text": "sku", "id": 7})),
            ("done", Fact("done")),
            (Fact("done", {"count": 2}), Fact("done", {"count": 2})),
            ({"text": "done", "data": {"count": 2}}, Fact("done", {"count": 2})),
            ({"text": "done"}, Fact("done")),
        ):
            with self.subTest(value=value):
                self.assertEqual(await tool.execute({}, "zh"), expected)
