import sys

from .cli import _run_serve


if __name__ == "__main__":
    raise SystemExit(_run_serve(sys.argv[1:]))
