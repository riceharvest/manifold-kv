"""Tests for the packaging layer: the vLLM out-of-tree plugin, the serve launcher
and the shipped distribution metadata.

None of these require vLLM: every vLLM-facing path is exercised with a stub module
tree injected into ``sys.modules``, and the "no vLLM installed" path is exercised
by hiding the real module.  Run with::

    pytest -q tests/test_plugin.py
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import manifold_kv
import manifold_kv.plugin as plugin
import manifold_kv.serve as serve
import manifold_kv.vllm_backend as vllm_backend
from manifold_kv.layout import PRESETS

REPO_ROOT = Path(__file__).resolve().parents[1]

ALL_DTYPES = tuple(PRESETS)
HEADLINE = "manifold_4b2b"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hide_vllm(monkeypatch):
    """Make vLLM unimportable for the duration of a test."""
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(plugin, "HAVE_VLLM", False)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", False)
    plugin.reset_registration()


def install_fake_vllm(monkeypatch, hook_style="two_arg", with_hook=True):
    """Inject a minimal fake ``vllm`` package into ``sys.modules``.

    Returns a dict the test can inspect: ``captured`` (dtype -> handler),
    ``calls`` (raw hook calls) and ``str_map`` (the dtype table vLLM validates
    ``--kv-cache-dtype`` against).
    """
    state = {"captured": {}, "calls": [], "str_map": {}}

    def make_pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []  # mark as a package so submodule imports look plausible
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    vllm = make_pkg("vllm")
    config = make_pkg("vllm.config")
    utils = make_pkg("vllm.utils")
    vllm.config = config
    vllm.utils = utils

    state["str_map"] = {"auto": torch.bfloat16, "fp8": torch.uint8}
    utils.STR_DTYPE_TO_TORCH_DTYPE = state["str_map"]

    if with_hook:
        cache = make_pkg("vllm.config.cache")
        config.cache = cache
        cache.KVQuantMode = types.SimpleNamespace(CUSTOM="CUSTOM")

        if hook_style == "two_arg":

            def register_kv_cache_dtype(name, handler, *args, **kwargs):
                state["calls"].append((name, handler))
                state["captured"][name] = handler

        elif hook_style == "decorator":

            def register_kv_cache_dtype(name, *args, **kwargs):
                state["calls"].append((name,))

                def _decorate(handler):
                    state["captured"][name] = handler
                    return handler

                return _decorate

        elif hook_style == "handler_only":

            def register_kv_cache_dtype(handler, *args, **kwargs):
                state["calls"].append((handler,))
                state["captured"][handler.dtype] = handler

        else:  # pragma: no cover - guards against typos
            raise AssertionError(hook_style)

        cache.register_kv_cache_dtype = register_kv_cache_dtype

    monkeypatch.setattr(plugin, "HAVE_VLLM", True)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", True)
    plugin.reset_registration()
    return state


# ---------------------------------------------------------------------------
# 1. import + no-op without vLLM
# ---------------------------------------------------------------------------
def test_plugin_imports_and_noops_without_vllm(monkeypatch):
    hide_vllm(monkeypatch)
    # A fresh import must not raise even though vllm is unimportable.
    fresh = importlib.reload(plugin)

    result = fresh.register(force=True)
    assert result.vllm_available is False
    assert result.registered == ()
    assert result.ok is False
    assert bool(result) is False
    assert "vllm is not installed" in result.reason.lower()
    assert "pip install" in result.reason
    assert fresh.registered_dtypes() == ()
    # The local registry still describes every shipped preset.
    assert tuple(fresh.handlers()) == ALL_DTYPES


def test_package_import_does_not_pull_vllm():
    code = (
        "import sys, manifold_kv, manifold_kv.plugin as p, manifold_kv.serve\n"
        "print('vllm-imported' if 'vllm' in sys.modules else 'vllm-absent')\n"
        "print(p.handlers()['manifold_4b2b'].bytes_per_head_per_token())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[0] == "vllm-absent"
    assert float(proc.stdout.splitlines()[1]) == pytest.approx(108.0)


def test_register_is_idempotent(monkeypatch):
    install_fake_vllm(monkeypatch)
    first = plugin.register(force=True)
    second = plugin.register()
    assert first == second
    assert plugin.registered_dtypes() == ALL_DTYPES


# ---------------------------------------------------------------------------
# 2. registry contents
# ---------------------------------------------------------------------------
def test_registry_contents():
    registry = plugin.handlers()
    assert tuple(registry) == ALL_DTYPES
    assert len(registry) == len(PRESETS) >= 9
    for name, handler in registry.items():
        assert handler.dtype == name
        assert handler.cfg is PRESETS[name]
        # what vLLM asks of a custom kv_cache_dtype
        assert handler.is_quantized() is True
        assert handler.torch_dtype() is torch.uint8
        assert vllm_backend.PACKED_TORCH_DTYPE is torch.uint8

    # symmetric and asymmetric presets, including the headline one
    assert {"manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"} <= set(registry)
    assert registry[HEADLINE].num_bits_key != registry[HEADLINE].num_bits_value


def test_supported_dtypes_covers_presets():
    assert plugin.supported_dtypes() == ALL_DTYPES
    assert manifold_kv.list_dtypes() == {
        name: float(cfg.bytes_per_head_per_token) for name, cfg in PRESETS.items()
    }


# ---------------------------------------------------------------------------
# 3. dtype -> preset mapping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_dtype_maps_to_its_preset(dtype):
    assert plugin.normalize_dtype(dtype) == dtype
    assert plugin.preset_name_for_dtype(dtype) == dtype
    assert plugin.config_for_dtype(dtype) is PRESETS[dtype]
    assert plugin.is_manifold_dtype(dtype) is True
    assert plugin.handler_for_dtype(dtype).cfg is PRESETS[dtype]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("manifold_4b2b", "manifold_4b2b"),
        ("  MANIFOLD_4B2B ", "manifold_4b2b"),
        ("manifold-4b2b", "manifold_4b2b"),
        ("mkv_4b2b", "manifold_4b2b"),
        ("MKV-2b2b", "manifold_2b2b"),
        ("manifoldkv_5b5b_fp16", "manifold_5b5b_fp16"),
    ],
)
def test_dtype_aliases_normalise(raw, expected):
    assert plugin.normalize_dtype(raw) == expected
    assert plugin.preset_name_for_dtype(raw) == expected


@pytest.mark.parametrize("bad", ["fp8", "auto", "bfloat16", "manifold_9b9b", "", "manifold_"])
def test_unknown_dtype_is_rejected(bad):
    assert plugin.is_manifold_dtype(bad) is False
    with pytest.raises(ValueError) as excinfo:
        plugin.config_for_dtype(bad)
    assert "expected one of" in str(excinfo.value)
    assert "manifold_4b2b" in str(excinfo.value)


def test_non_string_dtype_is_rejected():
    for bad in (None, 4, 4.0):
        assert plugin.is_manifold_dtype(bad) is False
        with pytest.raises(TypeError):
            plugin.normalize_dtype(bad)


def test_preset_from_env(monkeypatch):
    monkeypatch.delenv(plugin.DTYPE_ENV_VAR, raising=False)
    assert plugin.preset_from_env() is None
    monkeypatch.setenv(plugin.DTYPE_ENV_VAR, "mkv_4b2b")
    assert plugin.preset_from_env() == "manifold_4b2b"


# ---------------------------------------------------------------------------
# 4. registration against a (fake) vLLM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("style", ["two_arg", "decorator", "handler_only"])
def test_register_against_pluggable_hook(monkeypatch, style):
    state = install_fake_vllm(monkeypatch, hook_style=style)
    result = plugin.register(force=True)

    assert result.vllm_available is True
    assert result.hook == "vllm.config.cache"
    assert result.registered == ALL_DTYPES
    assert result.ok and bool(result)
    assert set(state["captured"]) == set(ALL_DTYPES)
    assert len(state["calls"]) == len(ALL_DTYPES)
    for name, handler in state["captured"].items():
        assert handler.dtype == name
        assert handler.bytes_per_head_per_token() == pytest.approx(
            float(PRESETS[name].bytes_per_head_per_token)
        )
        # KVQuantMode.CUSTOM was advertised by the fake vLLM and must be tagged
        assert getattr(handler, "kv_quant_mode", None) == "CUSTOM"


def test_register_falls_back_to_str_dtype_map(monkeypatch):
    state = install_fake_vllm(monkeypatch, with_hook=False)
    result = plugin.register(force=True)

    assert result.vllm_available is True
    assert result.hook == "str_dtype_map_fallback"
    assert result.registered == ALL_DTYPES
    assert "no pluggable kv_cache_dtype hook" in result.reason
    for name in ALL_DTYPES:
        assert state["str_map"][name] is torch.uint8
    # pre-existing entries are untouched
    assert state["str_map"]["auto"] is torch.bfloat16


def test_register_survives_a_broken_hook(monkeypatch):
    state = install_fake_vllm(monkeypatch)
    cache = sys.modules["vllm.config.cache"]
    calls = {"n": 0}

    def boom(name, handler, *args, **kwargs):
        calls["n"] += 1
        if name == HEADLINE:
            raise RuntimeError("upstream hook rejected this dtype")
        state["captured"][name] = handler

    cache.register_kv_cache_dtype = boom
    result = plugin.register(force=True)

    assert calls["n"] == len(ALL_DTYPES)
    assert HEADLINE not in result.registered
    assert len(result.registered) == len(ALL_DTYPES) - 1
    assert any("upstream hook rejected" in e for e in result.errors)


# ---------------------------------------------------------------------------
# 5. advertised byte accounting per dtype
# ---------------------------------------------------------------------------
def test_headline_4b2b_byte_accounting():
    bytes_per_head = plugin.bytes_per_head_per_token(HEADLINE)
    assert bytes_per_head == pytest.approx(108.0, abs=1e-9)
    # 3.375 bits per K/V coordinate at D=128; 512 B BF16 / 108 B = 4.7407x
    assert plugin.handler_for_dtype(HEADLINE).bits_per_coordinate == pytest.approx(3.375, abs=1e-9)
    assert plugin.compression_ratio(HEADLINE) == pytest.approx(4.7407, abs=1e-3)
    assert 2 * 128 * 2 / bytes_per_head == pytest.approx(4.7407, abs=1e-3)
    assert plugin.bytes_per_token(HEADLINE, 8) == pytest.approx(864.0, abs=1e-9)
    assert plugin.bytes_per_token(HEADLINE, 1) == pytest.approx(108.0, abs=1e-9)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_advertised_bytes_match_the_layout(dtype):
    cfg = PRESETS[dtype]
    handler = plugin.handler_for_dtype(dtype)
    advertised = float(cfg.bytes_per_head_per_token)

    assert plugin.bytes_per_head_per_token(dtype) == pytest.approx(advertised)
    assert handler.bytes_per_head_per_token() == pytest.approx(advertised)
    for heads in (1, 2, 4, 8, 16):
        assert handler.bytes_per_token(heads) == pytest.approx(heads * advertised)
    assert handler.compression_ratio > 1.0
    assert isinstance(handler.describe()["head_dim"], int)
    # Self-consistency: the ratio is vs BF16 K+V at the same head_dim (2% slack for
    # pool-vs-wire accounting differences).
    bf16_bytes = 2.0 * float(handler.describe()["head_dim"]) * 2.0
    assert handler.compression_ratio == pytest.approx(bf16_bytes / advertised, rel=0.02)
    # bpw sits between the raw payload and payload + ~2 bits of per-token overhead.
    payload_bpw = (handler.num_bits_key + handler.num_bits_value) / 2.0
    assert payload_bpw <= handler.bits_per_coordinate <= payload_bpw + 2.0


def test_describe_dtypes_table():
    rows = plugin.describe_dtypes(num_kv_heads=8)
    assert [r["dtype"] for r in rows] == list(ALL_DTYPES)
    for row in rows:
        for key in (
            "dtype",
            "k_bits",
            "v_bits",
            "asymmetric",
            "head_dim",
            "sub_block",
            "bytes_per_head_per_token",
            "bits_per_coordinate",
            "compression_ratio",
            "num_kv_heads",
            "bytes_per_token",
        ):
            assert key in row
        assert row["k_bits"] in (1, 2, 3, 4, 5)
        assert row["v_bits"] in (1, 2, 3, 4, 5)
        assert row["asymmetric"] == (row["k_bits"] != row["v_bits"])
        assert row["sub_block"] >= 1
        assert row["bytes_per_token"] == pytest.approx(8 * row["bytes_per_head_per_token"])
    headline = [r for r in rows if r["dtype"] == HEADLINE][0]
    assert headline["asymmetric"] is True
    assert (headline["k_bits"], headline["v_bits"]) == (4, 2)


def test_page_geometry():
    geom = plugin.page_geometry(num_kv_heads=8, dtype=HEADLINE)
    cfg = PRESETS[HEADLINE]
    assert geom["sub_block_size"] == 64
    assert geom["sub_blocks_per_page"] == 4
    assert geom["block_size"] == 256
    assert geom["packed_bytes"] == pytest.approx(8 * 108.0 * 256)
    assert geom["sink_bytes"] == pytest.approx(4 * 2 * 8 * 128 * 2)
    assert geom["page_bytes"] == pytest.approx(geom["packed_bytes"] + geom["sink_bytes"])
    assert geom["page_bytes_padded"] % 4096 == 0
    assert geom["page_bytes_padded"] >= geom["page_bytes"]
    assert geom["effective_bytes_per_token"] >= plugin.bytes_per_token(HEADLINE, 8)
    # the geometry we hand vLLM is the geometry the layout declares, not a guess
    if hasattr(cfg, "sub_block"):
        assert geom["sub_block_size"] == cfg.sub_block
    if hasattr(cfg, "num_exact_sinks"):
        assert geom["num_exact_sinks"] == cfg.num_exact_sinks


def test_bits_per_coordinate_mirrors_the_layout():
    for dtype in ALL_DTYPES:
        cfg = PRESETS[dtype]
        handler = plugin.handler_for_dtype(dtype)
        if hasattr(cfg, "bits_per_weight"):
            assert handler.bits_per_coordinate == pytest.approx(float(cfg.bits_per_weight))
        assert handler.bits_per_coordinate == pytest.approx(
            8.0 * float(cfg.bytes_per_head_per_token) / (2.0 * float(cfg.head_dim))
        )


def test_kv_cache_specs_need_vllm():
    if vllm_backend.HAVE_VLLM:  # pragma: no cover - only where vLLM is installed
        pytest.skip("vLLM present; the spec builder is exercised by the backend tests")
    with pytest.raises(RuntimeError, match=r"pip install 'manifold-kv\[vllm\]'"):
        vllm_backend.make_kv_cache_specs(8, HEADLINE)


# ---------------------------------------------------------------------------
# 6. serve launcher
# ---------------------------------------------------------------------------
def test_serve_lists_dtypes(capsys):
    assert serve.main(["--list-kv-cache-dtypes"]) == 0
    out = capsys.readouterr().out
    for dtype in ALL_DTYPES:
        assert dtype in out
    assert "108.0" in out


def test_serve_help_needs_no_vllm(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        serve.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype" in out
    assert HEADLINE in out  # the preset list lives in the epilog


def test_serve_dry_run_forwards_to_vllm(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(
        [
            "--dry-run",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--kv-cache-dtype",
            "mkv_4b2b",
            "--port",
            "8001",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("MANIFOLD_KV=manifold_4b2b vllm serve Qwen/Qwen3-4B-Instruct-2507")
    assert "--kv-cache-dtype manifold_4b2b" in out
    assert out.endswith("--port 8001")


def test_serve_defaults_to_headline_dtype(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    monkeypatch.delenv(plugin.DTYPE_ENV_VAR, raising=False)
    assert serve.main(["--dry-run", "some/model"]) == 0
    out = capsys.readouterr().out
    assert ("MANIFOLD_KV=%s" % serve.DEFAULT_DTYPE) in out
    assert serve.DEFAULT_DTYPE == HEADLINE


def test_serve_rejects_unknown_dtype(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(["some/model", "--kv-cache-dtype", "fp8"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unknown ManifoldKV kv_cache_dtype" in err
    assert HEADLINE in err


def test_serve_without_vllm_prints_hint_not_traceback(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(["some/model", "--kv-cache-dtype", HEADLINE])
    assert rc == 2
    err = capsys.readouterr().err
    assert "vLLM is not installed" in err
    assert "pip install 'manifold-kv[vllm]'" in err


def test_serve_launch_uses_vllm_cli(monkeypatch):
    seen = {}

    def fake_cli_main(argv):
        seen["argv"] = list(argv)
        seen["dtype_env"] = os.environ.get(plugin.DTYPE_ENV_VAR)
        return 0

    pkg = types.ModuleType("vllm.entrypoints.cli.main")
    pkg.main = fake_cli_main
    for name in ("vllm", "vllm.entrypoints", "vllm.entrypoints.cli"):
        fake = types.ModuleType(name)
        fake.__path__ = []
        monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", pkg)
    monkeypatch.setattr(plugin, "HAVE_VLLM", True)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)

    assert serve.main(["some/model", "--kv-cache-dtype", "manifold_4b4b", "--port", "8002"]) == 0
    assert seen["argv"] == [
        "serve",
        "some/model",
        "--kv-cache-dtype",
        "manifold_4b4b",
        "--port",
        "8002",
    ]
    assert seen["dtype_env"] == "manifold_4b4b"


def test_module_entry_points_run():
    for args in (["--help"], ["--list-kv-cache-dtypes"], ["--version"]):
        proc = subprocess.run(
            [sys.executable, "-m", "manifold_kv.serve", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        )
        assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, "-m", "manifold_kv.plugin", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert [row["dtype"] for row in payload["dtypes"]] == list(ALL_DTYPES)
    assert payload["registered"] == []


# ---------------------------------------------------------------------------
# 7. shipped distribution metadata
# ---------------------------------------------------------------------------
def test_pyproject_metadata():
    tomllib = pytest.importorskip("tomllib")
    with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
        meta = tomllib.load(handle)

    project = meta["project"]
    assert project["name"] == "manifold-kv"
    license_field = project["license"]
    assert (license_field == "Apache-2.0") or (license_field.get("text") == "Apache-2.0")
    assert ">=3.10" in project["requires-python"]
    assert any(dep.replace(" ", "").startswith("torch>=2.3") for dep in project["dependencies"])
    extras = project["optional-dependencies"]
    assert any(dep.startswith("triton") for dep in extras["triton"])
    assert any(dep.startswith("vllm") for dep in extras["vllm"])
    assert project["scripts"]["manifold-kv-serve"] == "manifold_kv.serve:main"
    entry_points = project["entry-points"]["vllm.general_plugins"]
    assert entry_points["manifold_kv"] == "manifold_kv.plugin:register"
    assert meta["build-system"]["build-backend"] == "setuptools.build_meta"


def test_package_is_the_root_package():
    # Guards against the stale vllm_pr/ v1 prototype being imported by mistake.
    assert Path(manifold_kv.__file__).parent == REPO_ROOT / "manifold_kv"
    assert manifold_kv.__version__ == "2.0.0"
    assert manifold_kv.DEFAULT_PRESET == HEADLINE
    assert manifold_kv.preset(HEADLINE) is PRESETS[HEADLINE]
    with pytest.raises(ValueError):
        manifold_kv.preset("manifold_9b9b")
    assert callable(manifold_kv.register)
