"""Replay a pa conversation through the public duplex API."""
import sys
from infer import main

if __name__ == "__main__":
    main(["--mode", "pa", *sys.argv[1:]])
