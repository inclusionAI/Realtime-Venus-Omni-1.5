"""Two read-only conversation tools, ready to use without keys."""

from __future__ import annotations

import re
from datetime import date as Day
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal

from ..registry import Fact, ToolError
from ..traces import Traces, tool_language

from .speech import CALENDAR_SPEECH, RATE_SPEECH
from .source import (
    CALENDAR_URLS,
    RATES_URL,
    NoData,
    china_today,
    configured_source,
    require_fresh,
)

_NAMES = {
    "CNY": "人民币",
    "USD": "美元",
    "EUR": "欧元",
    "JPY": "日元",
    "GBP": "英镑",
    "HKD": "港元",
    "SGD": "新加坡元",
    "AUD": "澳元",
    "CAD": "加元",
    "KRW": "韩元",
    "THB": "泰铢",
    "CHF": "瑞士法郎",
    "INR": "印度卢比",
    "NZD": "新西兰元",
    "MYR": "马来西亚林吉特",
    "BRL": "巴西雷亚尔",
    "CZK": "捷克克朗",
    "DKK": "丹麦克朗",
    "HUF": "匈牙利福林",
    "IDR": "印尼盾",
    "ILS": "以色列新谢克尔",
    "ISK": "冰岛克朗",
    "MXN": "墨西哥比索",
    "NOK": "挪威克朗",
    "PHP": "菲律宾比索",
    "PLN": "波兰兹罗提",
    "RON": "罗马尼亚列伊",
    "SEK": "瑞典克朗",
    "TRY": "土耳其里拉",
    "ZAR": "南非兰特",
}
_ALIASES = {v: k for k, v in _NAMES.items()}
_ALIASES.update(
    {
        "美金": "USD",
        "美刀": "USD",
        "RMB": "CNY",
        "元人民币": "CNY",
        "港币": "HKD",
        "日币": "JPY",
        "新币": "SGD",
        "新元": "SGD",
        "马币": "MYR",
        "马来西亚令吉": "MYR",
        "澳洲元": "AUD",
        "英磅": "GBP",
        "纽币": "NZD",
        "澳币": "AUD",
        "加币": "CAD",
        "韩币": "KRW",
    }
)
_EN_HOLIDAYS = {
    "元旦": "New Year's Day",
    "春节": "Spring Festival",
    "清明节": "Qingming Festival",
    "劳动节": "Labour Day",
    "端午节": "Dragon Boat Festival",
    "中秋节": "Mid-Autumn Festival",
    "国庆节": "National Day",
}
_WEEK = "一二三四五六日"
_EN_DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
_RELATIVE = {
    "昨天": -1,
    "今天": 0,
    "今日": 0,
    "明日": 1,
    "明天": 1,
    "后天": 2,
    "大后天": 3,
    "yesterday": -1,
    "today": 0,
    "tomorrow": 1,
}


def _currency(name):
    code = name.strip().upper()
    return _ALIASES.get(code, code)


def _amount(value):
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def _readable_number(value):
    """Spell long amounts in Mandarin to preserve place value during voice readback."""
    digits = "零一二三四五六七八九"
    raw = _amount(value)
    whole, _, fraction = raw.partition(".")
    if len(whole) <= 4 and len(fraction) <= 4:
        return raw

    def cardinal(n):
        if n < 10:
            return digits[n]
        for base, unit in (
            (10**12, "万亿"),
            (10**8, "亿"),
            (10**4, "万"),
            (1000, "千"),
            (100, "百"),
            (10, "十"),
        ):
            if n >= base:
                head, tail = divmod(n, base)
                text = cardinal(head) + unit
                if tail == 0:
                    return text
                return text + ("零" if tail < base // 10 else "") + cardinal(tail)

    result = cardinal(int(whole))
    if result.startswith("一十"):
        result = result[1:]
    if fraction:
        result += "点" + "".join(digits[int(d)] for d in fraction)
    return result


def _spoken_amount(value, code, en):
    if en:
        return f"{_amount(value)} {code}"
    return f"{_readable_number(value)}{'元人民币' if code == 'CNY' else _NAMES.get(code, code)}"


_DIGITS = str.maketrans("〇零一二两三四五六七八九", "001223456789")


def _calendar_numbers(text):
    """Normalize a spoken Gregorian date without changing weekday names."""
    if "月" not in text:
        return text
    key = text.replace("元月", "一月").translate(_DIGITS)
    return re.sub(
        r"(\d?)十(\d?)",
        lambda match: (match[1] or "1") + (match[2] or "0"),
        key,
    )


def _dates(text, today):
    """China Standard Time. Weeks start on Monday, even at year boundaries."""
    key = " ".join(text.lower().split())
    if key in _RELATIVE:
        return [today + timedelta(days=_RELATIVE[key])]
    monday = today - timedelta(days=today.weekday())
    week = re.fullmatch(
        r"(上|这|本|下|下下)?个?(?:周|星期|礼拜)([一二三四五六日天末1-7])", key
    )
    if week:
        when, weekday = week.groups()
        start = monday + timedelta(weeks={"上": -1, "下": 1, "下下": 2}.get(when, 0))
        if weekday == "末":
            return [start + timedelta(days=i) for i in (5, 6)]
        day = (
            int(weekday) - 1
            if weekday.isdigit()
            else _WEEK.index(weekday.replace("天", "日"))
        )
        return [start + timedelta(days=day)]
    day = re.fullmatch(r"(?:(this|next) )?([a-z]+)", key)
    if day and day[2] == "weekend":
        return [monday + timedelta(weeks=int(day[1] == "next"), days=i) for i in (5, 6)]
    if day and day[2].title() in _EN_DAYS:
        return [
            monday
            + timedelta(
                weeks=int(day[1] == "next"), days=_EN_DAYS.index(day[2].title())
            )
        ]
    key = re.sub(r"\s*([年月日号])\s*", r"\1", key)
    key = _calendar_numbers(key)
    parts = re.fullmatch(
        r"(?:(\d{4}|今年|明年)[年/-]?)?(\d{1,2})[月/-](\d{1,2})[日号]?", key
    )
    if not parts:
        raise ValueError("expected calendar date")
    y, m, d = parts.groups()
    year = (
        today.year + 1 if y == "明年" else today.year if y in (None, "今年") else int(y)
    )
    return [Day(year, int(m), int(d))]


async def _workday(day, source):
    data = await source.holidays(day.year)
    special = data.get(day)
    if day.month == 12 and day.day >= 25 and not special:
        # A New Year notice can designate a workday in the preceding December.
        special = (await source.holidays(day.year + 1)).get(day)
    name, off = special or ("", day.weekday() >= 5)
    if special:
        status = "holiday" if off else "makeup_workday"
    else:
        status = "weekend" if off else "workday"
    return {
        "date": day.isoformat(),
        "status": status,
        "is_workday": not off,
        "holiday": name,
    }


def _spoken_workday(day, row, en):
    name, status = row["holiday"], row["status"]
    if en:
        occasion = _EN_HOLIDAYS.get(name, "a public holiday")
        summary = {
            "holiday": f"a day off for {occasion}",
            "makeup_workday": f"a makeup workday for {occasion}",
            "weekend": "a regular weekend day off",
            "workday": "a regular workday",
        }[status]
        text = f"{day} ({_EN_DAYS[day.weekday()]}) is {summary}."
    else:
        summary = {
            "holiday": f"{name}放假，休息",
            "makeup_workday": f"{name}调休补班，需要上班",
            "weekend": "正常周末，休息",
            "workday": "正常工作日，需要上班",
        }[status]
        text = f"{day.year}年{day.month}月{day.day}日是周{_WEEK[day.weekday()]}，{summary}。"
    return text


def daily_tools(*, language="zh", data_file=None, structured=False) -> Traces:
    """Return data alone for a downstream presenter when structured is enabled."""
    data = configured_source(data_file)
    # Tool definitions are in English for all conversation languages.
    # The language option controls actual feedback and expected errors.
    traces = Traces(prompt_language="en")

    @traces.trace(
        speech=RATE_SPEECH,
        pa_description="查询最新参考汇率并换算金额。",
        pa_parameters={
            "amount": "换算金额，默认1。",
            "from_currency": "原货币三字母代码。",
            "to_currency": "目标货币三字母代码。",
        },
        description="Look up the latest reference exchange rate and convert an amount.",
        parameters={
            "amount": "amount to convert, default 1",
            "from_currency": "source currency, three-letter code",
            "to_currency": "target currency, three-letter code",
        },
    )
    async def get_exchange_rate(
        *, amount: float = 1, from_currency: str, to_currency: str
    ) -> Fact | dict:
        en = (tool_language(language) if structured else language) == "en"
        src, dst = _currency(from_currency), _currency(to_currency)
        value = Decimal(str(amount))
        if not Decimal("0.000001") <= value <= Decimal(1000000000):
            raise ToolError(
                "Please check the amount." if en else "金额超出可换算范围，请核对金额。"
            )
        if any(not re.fullmatch("[A-Z]{3}", v) for v in (src, dst)) or src == dst:
            raise ToolError(
                "Please specify two different currencies."
                if en
                else "请确认需要换算的两种不同货币。"
            )
        try:
            published, rates = await data.rates()
            require_fresh(published, china_today())
        except NoData as exc:
            raise ToolError(
                "No recent reference rate is available. Please refresh the data."
                if en
                else "暂时无法获取近期参考汇率，请稍后重试或更新数据。"
            ) from exc
        if src not in rates or dst not in rates:
            raise ToolError(
                "No reference rate is available for that currency pair."
                if en
                else "这两种货币暂时没有可用的参考汇率。"
            )
        converted = value * Decimal(str(rates[dst])) / Decimal(str(rates[src]))
        # Keep small unit rates legible instead of rounding one yen to zero.
        places = "0.000001" if converted < 1 else "0.0001" if converted < 10 else "0.01"
        rounded = converted.quantize(Decimal(places), rounding=ROUND_HALF_UP)
        if rounded == 0:
            raise ToolError(
                "Please use a larger amount."
                if en
                else "换算结果太小，请换个更大的金额。"
            )
        result = {
            "as_of": published,
            "amount": _amount(value),
            "from_currency": src,
            "to_currency": dst,
            "converted": _amount(rounded),
            "source": RATES_URL,
        }
        if structured:
            return result
        left, right = _spoken_amount(value, src, en), _spoken_amount(rounded, dst, en)
        day = Day.fromisoformat(published)
        text = (
            f"At the ECB reference rate for {day}, {left} is about {right}."
            if en
            else f"按{day.year}年{day.month}月{day.day}日欧洲央行参考汇率，{left}约合{right}。"
        )
        return Fact(text, result)

    @traces.trace(
        speech=CALENDAR_SPEECH,
        pa_description="查询中国内地工作日、节假日及调休安排。",
        pa_parameters={"date": "查询日期，支持明天、这周六、下周一或具体年月日。"},
        description="Check workdays, holidays and makeup workdays in mainland China.",
        parameters={
            "date": "calendar date or relative expression such as tomorrow or next Monday",
        },
    )
    async def check_workday(date: str) -> Fact | dict:
        en = (tool_language(language) if structured else language) == "en"
        try:
            dates = _dates(date, china_today())
        except (OverflowError, ValueError) as exc:
            raise ToolError(
                "Please specify a valid date." if en else "请确认要查询的日期。"
            ) from exc
        rows = []
        for day in dates:
            try:
                rows.append(await _workday(day, data))
            except NoData as exc:
                raise ToolError(
                    f"No verified schedule for {day} is available."
                    if en
                    else f"暂时查不到{day.year}年{day.month}月{day.day}日的调休安排，无法确定是否上班。"
                ) from exc
        result = {
            "days": rows,
            "calendar": CALENDAR_URLS[0].format(year=dates[0].year),
        }
        if structured:
            return result
        intro = "On mainland China's calendar, " if en else "按中国内地放假安排，"
        descriptions = (_spoken_workday(day, row, en) for day, row in zip(dates, rows))
        return Fact(intro + (" " if en else "").join(descriptions), result)

    return traces


__all__ = ["daily_tools"]
