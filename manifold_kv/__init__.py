"""manifold_kv -- training-free 2-5 bit paged KV-cache compression for vLLM.

v2 wire format: `B=64` sub-blocks, FP16 rotated DC centering `mu_b`, and a
**0-byte** sign gate `g_t` packed into bit 15 of the positive FP16 per-token
scale.  K and V may use different widths, so `manifold_4b2b` (108.0 B/head/token
at `D=128` = 3.375 bpw = 4.7407x over BF16) is a first-class preset.

Public surface::

    import manifold_kv
    manifold_kv.PRESETS["manifold_4b2b"].compression_ratio   # 4.7407x

    from manifold_kv import codec
    packed = codec.encode(k, v, manifold_kv.PRESETS["manifold_4b2b"])
    k_hat, v_hat = codec.decode(packed, manifold_kv.PRESETS["manifold_4b2b"])

    import manifold_kv.plugin as plugin           # safe with no vLLM installed
    plugin.register()                             # what vLLM's general_plugins entry point calls

The vLLM integration is out-of-tree: nothing here imports vLLM at module scope
except :mod:`manifold_kv.vllm_backend`, which degrades to `HAVE_VLLM = False`.
"""
from __future__ import annotations

from typing import Any, Dict

from .layout import PRESETS, ManifoldKVConfig

#: Package version; keep in sync with `pyproject.toml`.
__version__ = "2.0.0"

#: Convenience: the headline asymmetric preset.
DEFAULT_PRESET = "manifold_4b2b"

__all__ = [
    "__version__",
    "DEFAULT_PRESET",
    "PRESETS",
    "ManifoldKVConfig",
    "register",
    "list_dtypes",
    "preset",
]

# Submodules imported lazily so that `import manifold_kv` stays cheap and never
# pulls in triton (`kernels` probes for it) or vLLM.
_LAZY = {
    "codec": "manifold_kv.codec",
    "conformance": "manifold_kv.conformance",
    "kernels": "manifold_kv.kernels",
    "layout": "manifold_kv.layout",
    "plugin": "manifold_kv.plugin",
    "serve": "manifold_kv.serve",
    "vllm_backend": "manifold_kv.vllm_backend",
}


def __getattr__(name: str) -> Any:
    """Import codec/kernels/plugin/serve/vllm_backend on first attribute access."""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib

    return importlib.import_module(target)


def preset(name: str = DEFAULT_PRESET) -> ManifoldKVConfig:
    """Look up a preset by name (`manifold_4b2b` is the default headline preset)."""
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(
            "unknown preset %r; expected one of %s" % (name, ", ".join(sorted(PRESETS)))
        ) from None


def list_dtypes() -> Dict[str, float]:
    """`{kv_cache_dtype: bytes_per_head_per_token}` for every shipped preset."""
    return {name: float(cfg.bytes_per_head_per_token) for name, cfg in PRESETS.items()}


def register(*args: Any, **kwargs: Any) -> Any:
    """Register the ManifoldKV kv_cache_dtypes with vLLM (no-op without vLLM).

    Thin forwarder to :func:`manifold_kv.plugin.register` so that both
    `manifold_kv.register()` and the `vllm.general_plugins` entry point
    `manifold_kv.plugin:register` work.
    """
    from . import plugin

    return plugin.register(*args, **kwargs)
