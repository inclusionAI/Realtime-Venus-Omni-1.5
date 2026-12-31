# Harness for Realtime-Venus-Omni-1.5

**English** · [简体中文](README_ZH.md) · [Web demo](../demos/README.md)

Harness lets Realtime-Venus-Omni-1.5 look up exchange rates, check workdays and query your own APIs during a conversation.

## Install and try it

Run these commands from the directory containing `harness/` and `demos/` with Python 3.10 or later. The queries need internet access but no GPU or API key.

```bash
python -m pip install ./harness
python -m harness call get_exchange_rate '{"amount":100,"from_currency":"USD","to_currency":"CNY"}' --language en
python -m harness call check_workday '{"date":"this Saturday"}' --language en
```

- `get_exchange_rate` accepts three-letter currency codes. The default `amount` is 1.
- `check_workday` checks holidays and makeup workdays in mainland China using Beijing time. For `date`, try “tomorrow”, “next weekend” or `2027-01-02`.

## Register your own tool

Save this room capacity lookup as `my_api.py` in the project root.

```python
from harness import Fact, ToolError


def lookup_seats(code):
    return {"R301": 8, "R502": 12}.get(code)


def register(traces):
    @traces.trace(
        parameters={"room": "Room ID, for example R301."},
        speak_fields=("room", "seats"),
        timeout_s=3,
    )
    def room_capacity(room: str) -> Fact:
        """Look up the seating capacity of a meeting room."""
        code = room.upper()
        seats = lookup_seats(code)
        if seats is None:
            raise ToolError("Room not found. Check the room ID.")
        return Fact(f"Room {code} seats {seats} people.", {"room": code, "seats": seats})
```

Replace `lookup_seats` with a call to your own read-only API. Keep credentials on the server. `Fact` contains the CLI reply and structured data. The web demo sends only the fields listed in `speak_fields` to the backend to compose a spoken reply.

```bash
python -m harness.examples.call ./my_api.py room_capacity '{"room":"R301"}' --language en
```

The reply should read “Room R301 seats 8 people.”

## Use it in the web demo

After [installing the demo](../demos/README.md), run one of the commands below. Restart the web service after editing the module.

```bash
# Single machine, with REALTIME_VENUS_MODEL_PATH set
bash demos/start.sh --tools-module ./my_api.py

# Remote GPU, with the model and SSH tunnel running
bash demos/start.sh web --model-port 19325 --port 18039 --tools-module ./my_api.py
```

Choose a backend under **Agent**, check that `room_capacity` appears under **Available tools**, then start a conversation and ask “How many people can sit in room R301?”

Sharing camera or uploaded video frames with Codex requires [consent for each web conversation](../demos/README.md#enable-tools). Integrations using `open_omni(direct_general=True)` start with sharing off. Pass `share_frames=True` only for a session the user has authorized. Temporary input frames are removed when the task ends. Generated files stay in the workspace.
