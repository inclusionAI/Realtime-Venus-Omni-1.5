"""Daily API and offline office demonstrations."""

from contextlib import AsyncExitStack

from harness.core.bridge.runtime import VenusOmniAgentHarness
from harness.core.contracts.config import HarnessConfig
from harness.core.jobs.feedback import FeedbackConfig
from harness.protocol import open_omni
from harness.core.contracts.skills import SkillRegistry

from .office import traces
from .replay import DemoTokenizer, Replay, block


class OfficeRouter:
    """An offline router restricted to the demo handbook."""

    async def route_capability(self, objective, available_capabilities, **kwargs):
        if "领用" not in objective:
            raise ValueError("the example handbook only covers device pickup")
        return {"capability": "office_handbook", "arguments": {}}


class OfficeHandbook:
    name = "office_handbook"
    capabilities = frozenset({name})
    routing_description = "查阅示例办公室的设备领用规则"

    async def plan(self, planner, arguments, *, session_context, **kwargs):
        devices = session_context.get("tool_facts", [])
        text = " ".join(o["text"] for o in devices if o["status"] == "ok")
        return {
            "speech": (
                text + " 领用设备请带工牌到 A 栋一层服务台核对资产编号。"
            ).strip()
        }


def demo_owner():
    return VenusOmniAgentHarness(
        None,
        planner=OfficeRouter(),
        skills=SkillRegistry([OfficeHandbook()]),
        config=HarnessConfig(),
        feedback_config=FeedbackConfig(journal_path=":memory:"),
    )


def cases():
    assets = block("get_employee_assets", {"employee_id": "E001"}, as_string=True)
    desk = block("check_desk_availability", {"building_code": "A", "floor_code": "3"})
    info = block("get_asset_record", {"asset_tag": "V202"})
    missing = block("get_asset_record", {"asset_tag": "V404"})
    task = block("ask_backend", {"task": "查一下示例办公室的设备领用流程。"})
    return {
        "direct": ("查询 A 栋 3 层的空闲工位。", [desk]),
        "parallel": ("查一下 E001 名下的设备和 A 栋 3 层的空闲工位。", [assets, desk]),
        "followup": ("再查一下 V202 的状态。", [info]),
        "partial": ("查 V202 和 V404 的状态。", [info, missing]),
        "backend": ("如何领用设备？", [task]),
        "mixed": (
            "查询 E001 的设备，并告诉我领用流程。",
            [
                assets,
                block("ask_backend", {"task": "根据 E001 的设备清单说明领用流程。"}),
            ],
        ),
    }


def daily_cases(language="zh"):
    en = language == "en"
    return {
        "exchange": (
            "How much is 100 USD in Chinese yuan?"
            if en
            else "帮我查一下，100 美元能换多少人民币？",
            [
                block(
                    "get_exchange_rate",
                    {"amount": 100, "from_currency": "USD", "to_currency": "CNY"},
                )
            ],
        ),
        "workday": (
            "Is this Saturday a makeup workday in China?"
            if en
            else "这个周六要不要调休上班？",
            [
                block(
                    "check_workday",
                    {"date": "this Saturday" if en else "这周六"},
                    as_string=True,
                )
            ],
        ),
    }


async def run(
    *,
    office=False,
    case=None,
    tokenizer=None,
    config=None,
    prompt=False,
    ids=False,
    language="zh",
    data_file=None,
):
    """Replay scripted model calls while running each registered function for real."""
    tok = tokenizer or DemoTokenizer()
    sample = cases() if office else daily_cases(language)
    if office:
        print("回放模型调用，使用虚构的办公室数据。")
    elif language == "en":
        print(
            "Scripted model calls. Sources:",
            "local snapshot" if data_file else "public APIs",
        )
    else:
        print(
            "回放模型调用，查询" + ("本地数据快照。" if data_file else "公开在线数据。")
        )
    async with AsyncExitStack() as stack:
        owner = None
        if office and not config:
            owner = demo_owner()
            stack.push_async_callback(owner.aclose)
        session = await stack.enter_async_context(
            open_omni(
                traces if office else None,
                tok,
                config_path=config,
                owner=owner,
                language=language,
                data_file=data_file,
            )
        )
        print("Tools", ", ".join(session.registry.names))
        if prompt:
            print(session.system_prompt)
        replay = Replay(session, tok)
        failed = False
        for name in [case] if case else sample:
            if name in ("backend", "mixed") and not session.registry.ask_backend:
                print("后台未配置，跳过委托示例。")
                failed = True
                continue
            question, calls = sample[name]
            print(f"\n[{name}] {question}")
            for call in calls:
                print("  Omni →", call)
            feedback = await replay.turn(calls, timeout=180 if config else 15)
            result = session.work(feedback.work_id)
            outcome = result.get("outcome", "completed")
            print("  Work", outcome, "·", len(result.get("tool_calls", [])), "calls")
            print("  Harness →", feedback.text)
            if ids:
                print("  IDs", feedback.token_ids[0], feedback.token_ids[-1])
            expected = "partial" if name == "partial" else "completed"
            failed |= outcome != expected
        return int(failed)


if __name__ == "__main__":
    import sys

    from harness.__main__ import main

    raise SystemExit(main(["demo", *sys.argv[1:]]))
