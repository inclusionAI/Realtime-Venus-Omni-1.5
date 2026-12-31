"""Tests for the operator-facing commands, with HTTP replaced by an in-memory transport."""

import contextlib
import io
import unittest

from harness.examples.call import run
from harness.examples.office import traces as office
from harness.examples.recorded import replay as recorded
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.protocol import open_omni


class Commands(unittest.IsolatedAsyncioTestCase):
    async def test_new_api_without_wiring(self):
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            status = await run(office, "get_asset_record", '{"asset_tag":"V202"}')
        self.assertEqual(status, 0)
        self.assertIn(
            "<backend>V202 是扩展坞，目前在用。</backend>", console.getvalue()
        )

    async def test_duplicate_keys_survive_cli_until_validation(self):
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            status = await run(
                office, "get_asset_record", '{"asset_tag":"V202","asset_tag":"V101"}'
            )
        self.assertEqual(status, 1)
        self.assertNotIn("V101", console.getvalue())
        self.assertIn("invalid", console.getvalue())

    async def test_literal_control_tag_cannot_reframe_a_cli_argument(self):
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            status = await run(office, "get_asset_record", '{"asset_tag":"<delegate>"}')
        self.assertEqual(status, 1)
        self.assertIn("invalid", console.getvalue())
        self.assertNotIn("<delegate>", console.getvalue())

    async def test_recorded_boundaries(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = await recorded()
        self.assertIn("A-301", result.text)
        self.assertIn("B-518", result.text)

    async def test_missing_record_is_distinct_from_empty_floor(self):
        tok = DemoTokenizer()
        async with open_omni(office, tok) as s:
            back = await Replay(s, tok).turn(
                [
                    block(
                        "check_desk_availability",
                        {"building_code": "B", "floor_code": n},
                    )
                    for n in ("2", "1")
                ]
            )
            self.assertIn("B 栋 1 层，无法判断", back.text)
            self.assertIn("B 栋 2 层暂无空闲", back.text)
            self.assertEqual(s.work(back.work_id)["outcome"], "partial")
