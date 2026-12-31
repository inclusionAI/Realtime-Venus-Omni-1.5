"""Replay a fdbv3 conversation through the public duplex API."""
import sys
from infer import main

if __name__ == "__main__":
    main(["--mode", "fdbv3", *sys.argv[1:]])
