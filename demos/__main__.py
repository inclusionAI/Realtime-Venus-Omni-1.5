"""Start the merged GPU worker, a local web client, or both on one machine."""
import argparse
import os


def port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("expected a port from 1 to 65535")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "model", "web"], nargs="?", default="all")
    parser.add_argument("--port", type=port, default=18039, help="web port on this computer")
    parser.add_argument("--model-port", type=port, default=19325, help="loopback port or local SSH forward")
    parser.add_argument("--workspace", help="dedicated Codex directory (default ~/Venus/Workspace)")
    parser.add_argument("--codex-network", action="store_true",
                        help="allow network access for commands executed by Codex")
    parser.add_argument("--daily-data", help="optional local public-data snapshot")
    parser.add_argument("--tools-module", metavar="MODULE_OR_FILE",
                        help="trusted Python module or .py file exporting register(traces) for web or all")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.mode == "model" and args.tools_module is not None:
        parser.error("--tools-module belongs on the web host")
    if args.workspace is not None and not args.workspace.strip():
        parser.error("choose a dedicated --workspace or omit the flag")
    if args.mode == "web" and args.port == args.model_port:
        parser.error("--port and --model-port must differ in web mode")
    if args.mode != "web":
        from .model.load import model_root
        try:
            model_root()
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    if args.mode == "model":
        for key in ("GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
            os.environ.pop(key, None)
        from .model.worker import serve_model
        serve_model(args.model_port)
        return
    from .server.host import run
    run(args)


if __name__ == "__main__":
    main()
