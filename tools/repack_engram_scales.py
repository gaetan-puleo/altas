#!/usr/bin/env python3
"""Precompute lossless 1-bit packed Engram E8M0 scale caches for fast startup.

Writes <weights>/repack_v2/engram_scales_l{L}.npz for every Engram layer:
  packed (N,1) uint8 with 8x1-bit codes per row, table[4], sparse exception rows
  (top-4 2-bit codes for exception rows + raw fallback for values outside table).
model.py loads these directly into RAM (~0.5 GB/layer) and falls back to building on the fly.
Legacy 2-bit (N,2) npz files still load for backward compatibility.
"""
import argparse, json, mmap, os, struct, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))
from engram_cache import EngramScaleTable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--layers", default="", help="comma-separated layer ids (default: all engram layers)")
    ap.add_argument("--out-dir", default="", help="cache output dir (default: <weights>/repack_v2)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.weights, "config.json")))
    t = cfg.get("text_config", cfg)
    layers = [int(x) for x in a.layers.split(",") if x.strip()] or list(t["engram_layer_ids"])
    index = json.load(open(os.path.join(a.weights, "model.safetensors.index.json")))["weight_map"]
    out_dir = a.out_dir or os.path.join(a.weights, "repack_v2")
    os.makedirs(out_dir, exist_ok=True)
    for L in layers:
        name = f"layers.{L}.engram.embed.scale"
        fname = index[name]
        path = os.path.join(a.weights, fname)
        with open(path, "rb") as fp:
            hl = struct.unpack("<Q", fp.read(8))[0]
            h = json.loads(fp.read(hl))[name]
        lo, hi = h["data_offsets"]
        fh = open(path, "rb")
        mm = mmap.mmap(fh.fileno(), 0, prot=mmap.PROT_READ)
        es = np.frombuffer(mm, dtype=np.uint8, count=hi - lo, offset=8 + hl + lo).reshape(h["shape"])
        t0 = time.time()
        tab = EngramScaleTable(es, verbose=True)
        out_p = os.path.join(out_dir, f"engram_scales_l{L}.npz")
        tab.save_npz(out_p)
        print(f"[engram-scales] L{L}: built in {time.time()-t0:.1f}s -> {out_p} "
              f"({os.path.getsize(out_p)/1e6:.0f} MB, {tab.bits}-bit, {tab.nbytes/1e6:.0f} MB RAM, "
              f"{tab.exc_ids.size} exception rows, {tab.raw_ids.size} raw)", flush=True)
        del tab, es
        mm.close()
        fh.close()


if __name__ == "__main__":
    main()
