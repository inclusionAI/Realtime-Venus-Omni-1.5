"""Adapt the merged model's completed ThinkerStream events for the local demo."""
import json


class ToolEvents:
    """Write-only event_log for one session. No tool dispatch, storage or audio."""

    def __init__(self, emit):
        self.emit = emit
        self.count = 0

    def write(self, line):
        # ThinkerStream.write_line writes one complete JSON line per event.
        event = json.loads(line)
        if event.get("type") not in {"delegate", "delegate_rejected"}:
            return len(line)

        self.count += 1
        call = event.get("call") or {}
        valid = event["type"] == "delegate" and bool(event.get("dispatchable"))
        self.emit({
            "type": "tool_call",
            "call_id": event.get("request_id") or f"rejected-{self.count}",
            "name": call["name"] if valid else "",
            "arguments": call["arguments"] if valid else {},
            "raw": event.get("raw", ""),
            "valid": valid,
            "reason": event.get("reason"),
            "status": "running" if valid else "not_executed",
        })
        return len(line)

    def flush(self):
        pass
