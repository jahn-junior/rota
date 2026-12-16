"""The `rota` command. One subcommand: run.

    rota run [--input PATH] [--output PATH] [--prompts DIR]
            [--harness NAME] [--max-steps N]

Runs ./rota.yaml. Flags mirror the run() keywords one-to-one; resolution is
flag > YAML key > error. Exit codes: 0 completed, 1 failed/aborted, 2 startup
error.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rota", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run the network in ./rota.yaml")
    run_p.add_argument("--input", help="input path (file or directory)")
    run_p.add_argument("--output", help="output path (file or directory)")
    run_p.add_argument("--prompts", help="directory of prompt files")
    run_p.add_argument("--harness", help="built-in harness name (e.g. opencode)")
    run_p.add_argument("--max-steps", type=int, help="safety cap on agent executions")

    args = parser.parse_args(argv)

    import rota
    from rota.harnesses.base import HarnessError
    from rota.models import ConfigError

    try:
        net = rota.load("rota.yaml")
        result = net.run(
            input=args.input,
            output=args.output,
            prompts=args.prompts,
            harness=args.harness,
            max_steps=args.max_steps,
        )
    except (ConfigError, HarnessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if result.status == "completed":
        print(f"{result.name}: {result.status}")
        print(f"output: {result.output}")
        return 0

    print(f"{result.name}: {result.status}", file=sys.stderr)
    if result.error is not None:
        cause = result.error.cause
        where = result.error.agent or "run"
        print(f"error: {where}: {cause}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
