"""`manifold-kv-serve` -- pick a ManifoldKV KV-cache dtype and hand off to vLLM.

Thirty seconds on stock vLLM::

    pip install 'manifold-kv[vllm]'
    manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b

This launcher is deliberately thin: it validates `--kv-cache-dtype` against the
presets that ship in :mod:`manifold_kv.layout`, exports `MANIFOLD_KV=<preset>`
(the knob the in-tree backend reads), then execs vLLM's own CLI -- see
:func:`main`.  Nothing about model loading, batching or the HTTP server is
reimplemented here.

``--help`, `--list-kv-cache-dtypes` and `--dry-run` all work with **no vLLM
installed**; a real launch without vLLM prints an install hint and exits 2
instead of raising `ModuleNotFoundError`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Any, List, Optional, Sequence

from . import __version__
from .plugin import (
    DTYPE_ENV_VAR,
    INSTALL_HINT,
    describe_dtypes,
    have_vllm,
    normalize_dtype,
    preset_name_for_dtype,
    supported_dtypes,
)

PROG = "manifold-kv-serve"

DEFAULT_DTYPE = "manifold_4b2b"

#: Where vLLM's console entry point lives, in preference order.
_VLLM_CLI_MODULES = ("vllm.entrypoints.cli.main",)

_EPILOG = """\
examples:
  manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b
  manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b4b --port 8000
  manifold-kv-serve --list-kv-cache-dtypes
  manifold-kv-serve --dry-run Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_2b2b

presets: %s
""" % ", ".join(supported_dtypes())


def build_parser() -> argparse.ArgumentParser:
    """Argument parser; every flag is pass-through apart from the dtype handling."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Launch vLLM with a ManifoldKV KV cache (out-of-tree plugin).",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument(
        "--version", action="version", version="%s %s" % (PROG, __version__)
    )
    parser.add_argument(
        "--kv-cache-dtype",
        dest="kv_cache_dtype",
        default=os.environ.get(DTYPE_ENV_VAR) or DEFAULT_DTYPE,
        metavar="DTYPE",
        help="ManifoldKV preset to store K/V in (default: %s; env %s)"
        % (DEFAULT_DTYPE, DTYPE_ENV_VAR),
    )
    parser.add_argument(
        "--list-kv-cache-dtypes",
        action="store_true",
        help="print the ManifoldKV presets and their byte accounting, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the vLLM command line that would run, then exit (works without vLLM)",
    )
    parser.add_argument(
        "model", nargs="?", metavar="MODEL", help="model path or Hugging Face repo id"
    )
    return parser


def build_vllm_argv(model: str, dtype: str, extra: Sequence[str]) -> List[str]:
    """The argv handed to vLLM's CLI (without the executable)."""
    return ["serve", model, "--kv-cache-dtype", dtype, *extra]


def _print_dtype_table() -> int:
    print("ManifoldKV kv_cache_dtypes (v2 B=64 wire format; K+V bytes per head/token)")
    print(
        "%-24s %3s %3s %10s %14s %10s"
        % ("dtype", "K", "V", "bpw/coord", "B/head/token", "vs BF16")
    )
    for row in describe_dtypes():
        print(
            "%-24s %3d %3d %10.3f %14.1f %9.3fx"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
            )
        )
    return 0


def _launch(argv: List[str], dtype: str) -> int:
    """Run vLLM's CLI with `argv`; returns a process exit status, never tracebacks."""
    os.environ[DTYPE_ENV_VAR] = dtype

    # 1. Preferred: call vLLM's CLI in-process so the plugin entry point and any
    #    --kv-cache-dtype validation happen exactly as in `vllm serve`.
    for mod_path in _VLLM_CLI_MODULES:
        try:
            import importlib

            cli = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001 - fall through to the console script
            continue
        entry = getattr(cli, "main", None)
        if callable(entry):
            try:
                rc = entry(argv)
            except SystemExit as exc:  # argparse inside vLLM
                return int(exc.code or 0)
            return int(rc or 0)

    # 2. Fall back to the `vllm` console script if it is on PATH.
    exe = shutil.which("vllm")
    if exe:
        os.execv(exe, [exe, *argv])  # pragma: no cover - replaces this process

    # 3. Last resort: the module form.
    try:
        import vllm.entrypoints.cli.main  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - never traceback at the user
        print("%s (%s)" % (INSTALL_HINT, exc), file=sys.stderr)
        print(
            "hint: pip install 'manifold-kv[vllm]'  (or: uv pip install 'manifold-kv[vllm]')",
            file=sys.stderr,
        )
        return 2
    os.execv(  # pragma: no cover - replaces this process
        sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *argv]
    )
    return 2  # unreachable


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for both `manifold-kv-serve` and `python -m manifold_kv.serve`."""
    args = list(sys.argv[1:] if argv is None else argv)

    # `--` is the conventional separator; argparse.REMAINDER keeps a literal "--".
    if "--" in args:
        args.remove("--")

    parser = build_parser()
    # Unknown flags (--port, --tensor-parallel-size, ...) are passed straight to
    # `vllm serve` in the order the user wrote them.
    ns, vllm_passthrough = parser.parse_known_args(args)

    if ns.list_kv_cache_dtypes:
        return _print_dtype_table()

    try:
        dtype = preset_name_for_dtype(ns.kv_cache_dtype)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        print("presets: %s" % ", ".join(supported_dtypes()), file=sys.stderr)
        return 2

    if not ns.model:
        parser.error("MODEL is required unless --list-kv-cache-dtypes/--dry-run is used")
    assert ns.model is not None

    vllm_argv = build_vllm_argv(ns.model, dtype, vllm_passthrough)
    if ns.dry_run:
        print(
            "%s=%s vllm %s"
            % (DTYPE_ENV_VAR, dtype, " ".join(_shell_quote(a) for a in vllm_argv))
        )
        return 0

    if not have_vllm():
        print(INSTALL_HINT, file=sys.stderr)
        print("presets: %s" % ", ".join(supported_dtypes()), file=sys.stderr)
        return 2

    return _launch(vllm_argv, dtype)


def _shell_quote(arg: str) -> str:
    """Quote `arg` for display only."""
    if arg and all(c.isalnum() or c in "-_/=.:,@" for c in arg):
        return arg
    return "'%s'" % arg.replace("'", "'\\''")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
