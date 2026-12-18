#!/usr/bin/env python3
"""
Empirical multi-slot batch decode scaling benchmark on SergiioB/Qwen4-35B-A3B-XeBit4.9
via SergiioB/xe-serve on 1x Intel Arc Pro B70 (30.30 GiB VRAM).

For each of the 7 KV quant modes (bf16, int8, manifold_5b, int4, manifold_4b, manifold_3b, manifold_2b)
and each per-user context depth (256K, 128K, 64K):
  - Empirically allocates real 2 MiB paged KV + 76 MiB GDN recurrent state per slot until hitting the B70's
    real 30.30 GiB VRAM ceiling (yielding the exact empirical B_max).
  - Measures warm batched decode aggregate throughput (total tok/s) and per-user latency across B = 1 .. B_max.
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from tokenizers import Tokenizer

MODES = ["bf16", "int8", "manifold_5b", "int4", "manifold_4b", "manifold_3b", "manifold_2b"]
DEPTHS = [262144, 131072, 65536]

LINE_RE = re.compile(
    r"\[bench-batch\]\s+mode=(\S+)\s+depth=(\d+)\s+B=(\d+)\s+B_max=(\d+)\s+"
    r"agg_tok_s=([0-9.]+)\s+user_tok_s=([0-9.]+)\s+step_ms=([0-9.]+)\s+kv_gib=([0-9.]+)\s+total_vram_gib=([0-9.]+)"
)


def wait_for_idle_b70(max_wait_s=600):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        out = subprocess.run(["lsof", "/dev/dri/renderD128"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
        busy = [l for l in out.splitlines()[1:] if not l.startswith("brave")]
        if not busy:
            return
        print(f"  [wait] B70 renderD128 busy ({len(busy)} fds), waiting 5s...", flush=True)
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xe-bin", default="/mnt/ssd/xe-serve-manifold-kv/build/xe-serve")
    ap.add_argument("--kernels", default="/mnt/ssd/xe-serve-manifold-kv/kernels")
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen4-35B-A3B-XeBit4.9")
    ap.add_argument("--ngram", default="/mnt/ssd/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin")
    ap.add_argument("--wiki", default="/home/dario/b70_prep/bolt/data/wiki.test.raw")
    ap.add_argument("--out-json", default="/home/dario/manifold-kv/results/xe_serve_qwen4_kv_batch.json")
    ap.add_argument("--modes", default=",".join(MODES))
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    raw = Path(args.wiki).read_text(encoding="utf-8")
    seed_ids = tok.encode("\n".join(l for l in raw.splitlines() if l.strip()), add_special_tokens=False).ids[:4096]
    assert len(seed_ids) == 4096

    depths_csv = ",".join(str(d) for d in DEPTHS)
    max_seq = max(DEPTHS) + 256

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if out_path.exists() and set(modes) != set(MODES):
        try:
            results = json.loads(out_path.read_text()).get("modes", {})
        except Exception:
            results = {}

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=True) as tf:
        tf.write(",".join(map(str, seed_ids)))
        tf.flush()
        for mode in modes:
            wait_for_idle_b70()
            print(f"\n=== Multi-slot batch decode sweep (256K / 128K / 64K): {mode} ===", flush=True)
            cmd = [
                args.xe_bin,
                "--model", args.model,
                "--ngram-table", args.ngram,
                "--kernels", args.kernels,
                "--kv-quant", mode,
                "--no-vision", "--no-mtp", "--no-update-check",
                "--max-seq", str(max_seq),
                "--max-concurrent", "32",
                "--prefill-chunk", "4096",
                "--prompt-file", tf.name,
                "--bench-batch-decode", depths_csv,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            tail = []
            mode_res = {}
            assert proc.stdout is not None
            for line in proc.stdout:
                tail.append(line)
                if len(tail) > 60:
                    tail.pop(0)
                if "[bench-parity]" in line:
                    print(f"  {line.strip()}", flush=True)
                m = LINE_RE.search(line)
                if m:
                    _, d_str, b_str, bmax_str, agg, usr, ms, kvg, totg = m.groups()
                    d_entry = mode_res.setdefault(d_str, {"B_max": int(bmax_str), "kv_gib_at_bmax": float(kvg), "total_vram_gib_at_bmax": float(totg), "points": []})
                    d_entry["points"].append({
                        "B": int(b_str),
                        "agg_tok_s": float(agg),
                        "user_tok_s": float(usr),
                        "step_ms": float(ms),
                    })
                    print(f"  depth={int(d_str):6d} | B={int(b_str):2d}/{int(bmax_str):2d} | agg={float(agg):7.1f} tok/s | user={float(usr):5.1f} tok/s | kv={float(kvg):5.2f} GiB | vram={float(totg):5.2f} GiB", flush=True)
            rc = proc.wait()
            if rc != 0:
                print("".join(tail))
                raise RuntimeError(f"xe-serve failed for mode={mode} (rc={rc})")
            results[mode] = mode_res
            out_path.write_text(json.dumps({"depths": DEPTHS, "max_seq": max_seq, "modes": results}, indent=2))

    print(f"\nSaved batch decode scaling results -> {out_path}")


if __name__ == "__main__":
    main()
