"""Select devices with enough free memory for an OpenMMI worker."""

import os
import subprocess
import sys


def query(field):
    tool = os.getenv("VENUS_DEVICE_SMI", "nvidia-smi")
    return subprocess.check_output(
        [tool, field, "--format=csv,noheader,nounits"], text=True, timeout=20
    ).splitlines()


def available():
    devices = {}
    for row in query("--query-gpu=index,uuid,memory.used"):
        index, uuid, used = (value.strip() for value in row.split(","))
        devices[uuid] = (int(index), int(used))
    selected = os.getenv("CUDA_VISIBLE_DEVICES")
    visible = None if selected is None else set(selected.split(","))
    # An explicit allocation can include a device with a small live context.
    # Keep the memory check and the caller's device mask in both modes.
    allocated = bool(visible) and os.getenv("VENUS_OPENMMI_ALLOCATED") == "1"
    busy = set()
    for row in [] if allocated else query("--query-compute-apps=gpu_uuid,pid"):
        if not row.strip() or row.strip() == "No running processes found":
            continue
        uuid, _ = (value.strip() for value in row.split(","))
        if uuid not in devices:
            continue
        busy.add(devices[uuid][0])
    return sorted(
        card for uuid, (card, used) in devices.items()
        if (visible is None or str(card) in visible or uuid in visible)
        and card not in busy and used < 512
    )


if __name__ == "__main__":
    cards = available()
    print("available", cards)
    if len(sys.argv) > 1:
        assert int(sys.argv[1]) in cards
