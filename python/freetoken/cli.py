from __future__ import annotations

import platform
import sys
from collections.abc import Sequence
from typing import TextIO


_APPLE_SILICON_REQUIRED = (
    "FreeToken on macOS requires a native Apple Silicon arm64 Python. "
    "Intel Macs and Python processes running under Rosetta are unsupported."
)


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _reject_unsupported_macos() -> bool:
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        print(_APPLE_SILICON_REQUIRED, file=sys.stderr)
        return True
    return False


def _reject_cuda_only_on_mlx(command: str) -> bool:
    if not _is_apple_silicon():
        return False
    print(
        f'{command} requires the Linux NVIDIA CUDA runtime and is not '
        "available with the Apple Silicon MLX runtime.",
        file=sys.stderr,
    )
    return True


def _print_help(file: TextIO) -> None:
    print(
        """usage: ft <command> [args]

Commands:
  generate    Generate locally with the Apple Silicon MLX backend
  serve       Start the FreeToken API server
  shell       Chat with a FreeToken server in the terminal
  ctl         Query and manage a running FreeToken server
  daemon      Run the FreeToken supervisor (persistent engine service)
  launch      Configure and launch an agent against a FreeToken server
  checkpoint  Convert an HF safetensors checkpoint to FTW
  bench       Run a micro-benchmark (e.g. "bench bw" = CPU vs PCIe bandwidth)

Use "ft <command> --help" for command-specific options.
Use "ft --version" to print the FreeToken version.""",
        file=file,
    )


def _run_serve(argv: list[str]) -> int:
    if argv in (["-V"], ["--version"]):
        from freetoken.version import __version__

        print(f"freetoken version {__version__}")
        return 0
    runtime, serve_argv = _serve_runtime(argv)
    if runtime == "mlx":
        from freetoken.mlx_server import main

        return main(serve_argv)
    if platform.system() == "Darwin":
        print(
            "ft serve --runtime cuda requires Linux and an NVIDIA CUDA GPU; "
            "use --runtime mlx on a native Apple Silicon Mac.",
            file=sys.stderr,
        )
        return 2
    from freetoken.server import launch_server

    launch_server(argv=serve_argv, prog="ft serve")
    return 0


def _serve_runtime(argv: list[str]) -> tuple[str, list[str]]:
    """Consume the whole-runtime selector before importing CUDA or MLX."""
    selected = None
    remaining = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--runtime":
            if selected is not None or index + 1 == len(argv):
                raise ValueError("--runtime must be provided exactly once with a value")
            selected = argv[index + 1]
            index += 2
            continue
        if argument.startswith("--runtime="):
            if selected is not None:
                raise ValueError("--runtime must be provided exactly once")
            selected = argument.partition("=")[2]
            index += 1
            continue
        remaining.append(argument)
        index += 1

    selected = selected or "auto"
    if selected == "auto":
        selected = (
            "mlx"
            if platform.system() == "Darwin" and platform.machine() == "arm64"
            else "cuda"
        )
    if selected not in {"cuda", "mlx"}:
        raise ValueError("--runtime must be auto, cuda, or mlx")
    return selected, remaining


def _run_generate(argv: list[str]) -> int:
    # Keep this lazy: Apple Silicon commands must not import torch or CUDA.
    if not _is_apple_silicon() and not any(
        argument in {"-h", "--help"} for argument in argv
    ):
        print(
            "ft generate requires the Apple Silicon MLX runtime on a native "
            "arm64 Python process.",
            file=sys.stderr,
        )
        return 2
    from freetoken.mlx_backend import main

    return main(argv)


def _run_shell(argv: list[str]) -> int:
    from freetoken.shell import main

    return main(argv, prog="ft shell")


def _run_launch(argv: list[str]) -> int:
    from freetoken.launch import main

    return main(argv, prog="ft launch")


def _run_checkpoint(argv: list[str]) -> int:
    if _reject_cuda_only_on_mlx("ft checkpoint"):
        return 2
    from freetoken.checkpoint.__main__ import main

    return main(argv, prog="ft checkpoint")


def _run_ctl(argv: list[str]) -> int:
    from freetoken.control_cli import main

    return main(argv, prog="ft ctl")


def _run_daemon(argv: list[str]) -> int:
    from freetoken.daemon import main  # torch-free supervisor

    return main(argv, prog="ft daemon")


def _print_bench_help(file: TextIO) -> None:
    print(
        """usage: ft bench <subcommand> [args]

Subcommands:
  bw   Benchmark CPU vs PCIe bandwidth and pick the MoE backend (hybrid/offload)

Use "ft bench <subcommand> --help" for subcommand-specific options.""",
        file=file,
    )


def _run_bench(argv: list[str]) -> int:
    if not argv:
        _print_bench_help(sys.stderr)
        return 2
    sub = argv[0]
    if sub in {"-h", "--help"}:
        _print_bench_help(sys.stdout)
        return 0
    if sub == "bw":
        if _reject_cuda_only_on_mlx("ft bench bw"):
            return 2
        from freetoken.moe.benchbw import main

        return main(argv[1:], prog="ft bench bw")
    print(f"unknown ft bench subcommand: {sub}", file=sys.stderr)
    _print_bench_help(sys.stderr)
    return 2


COMMANDS = {
    "generate": "_run_generate",
    "serve": "_run_serve",
    "shell": "_run_shell",
    "ctl": "_run_ctl",
    "daemon": "_run_daemon",
    "launch": "_run_launch",
    "checkpoint": "_run_checkpoint",
    "bench": "_run_bench",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _print_help(sys.stderr)
        return 2
    if args[0] in {"-h", "--help"}:
        _print_help(sys.stdout)
        return 0
    if args[0] in {"-V", "--version"}:
        from freetoken.version import __version__

        print(f"freetoken version {__version__}")
        return 0

    command = args[0]
    runner_name = COMMANDS.get(command)
    if runner_name is None:
        print(f"unknown ft command: {command}", file=sys.stderr)
        _print_help(sys.stderr)
        return 2

    if _reject_unsupported_macos():
        return 2

    runner = globals()[runner_name]
    return runner(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
