"""Command-line entry points for Experiment 02."""

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path


_SUBCOMMANDS: dict[str, Callable[[argparse.ArgumentParser], None]] = {}


def register_subcommand(
    name: str, configure_parser: Callable[[argparse.ArgumentParser], None]
) -> None:
    """Register a parser configurator that sets a ``handler(namespace)`` default."""
    if name in _SUBCOMMANDS:
        raise ValueError(f"Subcommand already registered: {name}")
    _SUBCOMMANDS[name] = configure_parser


def _configure_problems(parser: argparse.ArgumentParser) -> None:
    parser.description = "Build the frozen, create-only LiveCodeBench problem pool."
    parser.set_defaults(handler=_problems)


def _problems(_args: argparse.Namespace) -> int:
    from .problems import build_problem_files

    summary = build_problem_files()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


register_subcommand("problems", _configure_problems)


def _register_module_commands() -> None:
    from . import analysis, benchmark, bpool, build_loop, contexts, curve, llm_server, manifest, protocol, rehearsal, scorer

    for module in (build_loop, bpool, contexts, scorer, curve, llm_server, analysis, benchmark, manifest, protocol, rehearsal):
        for name, configure in module.CLI_COMMANDS.items():
            register_subcommand(name, configure)


_register_module_commands()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m exp02.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, configure in _SUBCOMMANDS.items():
        configure(subparsers.add_parser(name))
    args = parser.parse_args(argv)
    try:
        if hasattr(args, "run_id") and (
            not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}
        ):
            raise ValueError("run_id must be one directory name")
        if args.command in ("build", "screen", "contexts"):
            from .common import runs_dir
            from .problems import bind_run_dataset

            from .hard_scoring import is_hard_run

            if is_hard_run(runs_dir(args.run_id)):
                raise ValueError("Use python -m exp02.hard_rehearsal for hard-development stages; never reuse v2 build/screen")
            bind_run_dataset(runs_dir(args.run_id), getattr(args, "split", None))
        if args.command == "score":
            from .common import runs_dir
            from .problems import DATASET_VERSION
            from .protocol import verify_freeze

            root = runs_dir(args.run_id)
            identity = json.loads((root / "dataset.json").read_text())
            from .hard_scoring import is_hard_run

            if not is_hard_run(root, identity):
                if identity.get("dataset_version") != DATASET_VERSION:
                    raise ValueError("Scoring requires the current dataset; use a new run id")
                if identity.get("split") != "dev" and any(c.strip() != "d" for c in args.conditions.split(",")):
                    verify_freeze(root)
        return args.handler(args) or 0
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
