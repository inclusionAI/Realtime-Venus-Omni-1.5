"""Replay a road trip planning request and a follow-up about breaks and meals."""
import sys

from infer import HERE, build_argparser, main

if __name__ == "__main__":
    argv = ["--mode", "audio", *sys.argv[1:]]
    args = build_argparser().parse_args(argv)
    if args.mode == "audio" and (
        args.input is None or args.input.resolve() == HERE / "cases" / "road_trip.wav"
    ):
        argv = ["--tail-seconds", "15", *argv]
    main(argv)
