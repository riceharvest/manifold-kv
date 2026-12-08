#!/usr/bin/env python3
"""
7-mode x 7-depth (64 .. 256K) decode throughput & mapped KV VRAM benchmark
on SergiioB/Qwen4-35B-A3B-XeBit4.9 via SergiioB/xe-serve on 1x Intel Arc Pro B70.

Runs real prefill for <=8192 tokens, then tiles the real quantized KV cache + scales + QSA indexer pool
across physically mapped 2 MiB GPU VRAM pages up to 256K (262,144 tokens) and times 64 warm M=1 decode steps
at each depth (64, 2000, 8192, 32768, 65536, 131072, 262144).
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from tokenizers import Tokenizer

MODES = ["bf16", "int8", "manifold_5b", "int4", "manifold_4b", "manifold_3b", "manifold_2b"]
DEPTHS = [64, 2000, 8192, 32768, 65536, 131072, 262144]

LINE_RE = re.compile(
    r"\[bench-kv\]\s+mode=(\S+)\s+depth=(\d+)\s+prefill_tok_s=([0-9.]+)\s+decode_tok_s=([0-9.]+)\s+step_ms=([0-9.]+)\s+kv_vram_mib=([0-9.]+)"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xe-bin", default="/mnt/ssd/xe-serve-manifold-kv/build/xe-serve")
    ap.add_argument("--kernels", default="/mnt/ssd/xe-serve-manifold-kv/kernels")
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen4-35B-A3B-XeBit4.9")
    ap.add_argument("--ngram", default="/mnt/ssd/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin")
    ap.add_argument("--wiki", default="/home/dario/b70_prep/bolt/data/wiki.test.raw")
    ap.add_argument("--out-json", default="/home/dario/manifold-kv/results/xe_serve_qwen4_kv_speed.json")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    raw = Path(args.wiki).read_text(encoding="utf-8")
    text = "\n".join(line for line in raw.splitlines() if line.strip())
    seed_ids = tok.encode(text, add_special_tokens=False).ids[:8192]
    assert len(seed_ids) == 8192

    depths_csv = ",".join(str(d) for d in DEPTHS)
    max_seq = max(DEPTHS) + 256  # 262,400

    results = {}
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=True) as tf:
        tf.write(",".join(map(str, seed_ids)))
        tf.flush()
        for mode in MODES:
            print(f"\n=== Depth sweep (64 .. 256K): {mode} ===")
            cmd = [
                args.xe_bin,
                "--model", args.model,
                "--ngram-table", args.ngram,
                "--kernels", args.kernels,
                "--kv-quant", mode,
                "--no-vision", "--no-mtp", "--no-update-check",
                "--max-seq", str(max_seq),
                "--prompt-file", tf.name,
                "--bench-kv-depths", depths_csv,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                print(proc.stdout[-3000:])
                raise RuntimeError(f"xe-serve failed for mode={mode} (rc={proc.returncode})")
            mode_res = {}
            for line in proc.stdout.splitlines():
                m = LINE_RE.search(line)
                if m:
                    _, d_str, pre_s, dec_s, ms_s, vram_s = m.groups()
                    mode_res[d_str] = {
                        "prefill_tok_s": float(pre_s),
                        "decode_tok_s": float(dec_s),
                        "step_ms": float(ms_s),
                        "kv_vram_mib": float(vram_s),
                    }
                    print(f"  depth={int(d_str):6d} | decode={float(dec_s):6.2f} tok/s ({float(ms_s):6.2f} ms/tok) | kv_vram={float(vram_s):7.1f} MiB | prefill={float(pre_s):7.1f} tok/s")
            assert len(mode_res) == len(DEPTHS), f"Missing depths for {mode}: got {list(mode_res.keys())}"
            results[mode] = mode_res

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"depths": DEPTHS, "max_seq": max_seq, "modes": results}, indent=2))
    print(f"\nSaved 64..256K speed & VRAM results -> {out_path}")


if __name__ == "__main__":
    main()
