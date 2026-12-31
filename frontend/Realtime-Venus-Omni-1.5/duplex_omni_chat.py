"""Watch a cooking video and listen for the request to flag when the water boils."""
import sys

from infer import main

if __name__ == "__main__":
    main(["--mode", "omni", *sys.argv[1:]])
