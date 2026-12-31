"""Run the interactionbench-memory evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from run_eval import main

if __name__ == "__main__":
    raise SystemExit(main(suite="omni-online", bench="interactionbench-memory"))
