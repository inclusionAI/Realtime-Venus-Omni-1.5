"""Run the speech-cmmlu evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_eval import main

if __name__ == "__main__":
    raise SystemExit(main(suite="audio-offline", bench="speech-cmmlu"))
