"""Run the 500 ms OmniInteract profile with the Talker."""

import realtime_venus_v15 as venus
import runner
from protocol import CODE


if __name__ == "__main__":
    runner.run_model(venus.MODEL, __file__, venus.load, venus.identify, checkpoints=True,
                     dependencies=[CODE / name for name in (
                         "venus_cache.py", "realtime_venus_v15.py", "venus_talker.py", "venus_merged.py",
                     )])
