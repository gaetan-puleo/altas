#!/usr/bin/env python3
"""Bit-exact verification of a single-file model.athena container against original safetensors.

Samples: dense/MTP/engram tensors, packed Engram E8M0 scales (incl. exception rows), and
repacked experts from both ranks (weights + decoded scales, incl. layer-38 outliers).
"""
import argparse, json, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))
from repack_codec import decode_scales_into
from engram_cache import EngramScaleTable


def read_header(path):
    with open(path, "rb") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(hl))
        return h, 8 + hl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="original safetensors checkpoint")
    ap.add_argument("--container", required=True, help="model.athena")
    ap.add_argument("--sample-experts", type=int, default=12)
    a = ap.parse_args()
    weights = os.path.abspath(a.weights)
    path = os.path.abspath(a.container)
    hdr, data_start = read_header(path)
    assert hdr.get("format") == "athena-pack" and int(hdr.get("version", 0)) == 1
    wmap = json.load(open(os.path.join(weights, "model.safetensors.index.json")))["weight_map"]
    cf = open(path, "rb")

    def src_meta(name):
        f = wmap[name]
        with open(os.path.join(weights, f), "rb") as fp:
            hl = struct.unpack("<Q", fp.read(8))[0]
            h = json.loads(fp.read(hl))[name]
        lo, hi = h["data_offsets"]
        return os.path.join(weights, f), 8 + hl + lo, hi - lo, h

    rng = np.random.default_rng(20261216)
    # 1. tensors: check all names present (except dropped raw engram scales/main experts) + sample bytes
    # expected container tensors = original minus main experts and raw engram embed scale
    import re
    main_re = re.compile(r"^layers\.\d+\.ffn\.experts\.")
    exp_names = []
    for n in wmap:
        if main_re.match(n) or re.match(r"^layers\.\d+\.engram\.embed\.scale$", n):
            continue
        exp_names.append(n)
    man = hdr["tensors"]
    if set(exp_names) != set(man.keys()):
        raise SystemExit(f"tensor manifest mismatch: missing={len(set(exp_names)-set(man))} extra={len(set(man)-set(exp_names))}")
    # pick representative tensors
    sample_names = [n for n in ("embed.weight", "head.weight", "layers.0.attn.wq_a.weight", "layers.20.ffn.shared_experts.w1.weight") if n in man]
    sample_names += [n for n in sorted(man) if n.startswith("mtp.") and ".ffn.experts." in n][:4]
    sample_names += [n for n in sorted(man) if "engram" in n and "embed.scale" not in n][:4]
    for n in sample_names:
        lo, hi = man[n]["data_offsets"]
        sp, soff, nb, h = src_meta(n)
        if hi - lo != nb or int(lo) % 4096 != 0:
            raise SystemExit(f"bad offsets for {n}: {lo}..{hi} vs {nb}")
        chunks = [(0, min(nb, 1 << 20)), (max(0, nb - (1 << 20)), min(nb, 1 << 20))]
        with open(sp, "rb") as sf:
            for o, ln in chunks:
                sf.seek(soff + o)
                cf.seek(lo + o)
                if sf.read(ln) != cf.read(ln):
                    raise SystemExit(f"tensor mismatch {n} at {o}")
        if "engram.embed.weight" in n:
            shape = man[n]["shape"]
            for _ in range(100):
                row = int(rng.integers(0, shape[0]))
                with open(sp, "rb") as sf:
                    sf.seek(soff + row * 256)
                    a1 = sf.read(256)
                cf.seek(lo + row * 256)
                if a1 != cf.read(256):
                    raise SystemExit(f"engram row mismatch {n} row={row}")
    print(f"[verify] tensors OK: {len(man)} in manifest, {len(sample_names)} sampled bit-exact", flush=True)

    # 2. engram scales
    for L in sorted(int(x) for x in hdr["engram_scales"]):
        meta = hdr["engram_scales"][str(L)]
        n_rows = int(meta["n_rows"])
        ec = int(meta["exc_count"])
        bits = int(meta.get("bits", 2))
        def rd(off, n):
            cf.seek(off); return cf.read(n) if n else b""
        exc_ids = np.frombuffer(rd(meta["exc_ids_off"], ec * 4), dtype="<u4").copy()
        if bits == 1:
            packed = np.frombuffer(rd(meta["packed_off"], n_rows), dtype=np.uint8).reshape(n_rows, 1).copy()
            exc_codes = np.frombuffer(rd(meta["exc_codes_off"], ec * 2), dtype=np.uint8).reshape(ec, 2).copy()
            rc = int(meta.get("raw_count", 0))
            raw_ids = np.frombuffer(rd(meta["raw_ids_off"], rc * 4), dtype="<u4").copy()
            raw_vals = np.frombuffer(rd(meta["raw_vals_off"], rc * 8), dtype=np.uint8).reshape(rc, 8).copy()
            tab = EngramScaleTable.from_arrays(np.array(meta["table"], np.uint8), packed, exc_ids,
                                               exc_codes, raw_ids, raw_vals)
        else:
            packed = np.frombuffer(rd(meta["packed_off"], n_rows * 2), dtype=np.uint8).reshape(n_rows, 2).copy()
            exc_vals = np.frombuffer(rd(meta["exc_vals_off"], ec * 8), dtype=np.uint8).reshape(ec, 8).copy()
            raw_ids = np.empty(0, dtype=np.uint32)
            tab = EngramScaleTable.from_arrays(np.array(meta["table"], np.uint8), packed, exc_ids, exc_vals)
        name = f"layers.{L}.engram.embed.scale"
        sp, soff, nb, h = src_meta(name)
        rows = rng.integers(0, n_rows, size=2000, dtype=np.int64)
        pos = 0
        if ec:
            k = min(32, ec); rows[pos:pos + k] = exc_ids[:k]; pos += k
        if raw_ids.size:
            k = min(32, raw_ids.size); rows[pos:pos + k] = raw_ids[:k]; pos += k
        ref = bytearray()
        with open(sp, "rb") as sf:
            for r in rows:
                sf.seek(soff + int(r) * 8)
                ref += sf.read(8)
        ref = np.frombuffer(bytes(ref), dtype=np.uint8).reshape(len(rows), 8)
        if not np.array_equal(tab[rows], ref):
            raise SystemExit(f"engram scale mismatch L{L}")
        print(f"[verify] engram scales L{L}: OK ({len(rows)} rows, {bits}-bit, {ec} exceptions, "
              f"{int(raw_ids.size)} raw, {tab.nbytes/1e6:.0f} MB RAM)", flush=True)

    # 3. experts (both ranks)
    exp = hdr["experts"]
    wb = int(exp["weights_bytes"])
    sb = int(exp["slot_bytes"])
    W, S = 5898240, 368640
    total_entries = sum(len(v) for v in exp["ranks"].values())
    if total_entries != 15360:
        raise SystemExit(f"expected 15360 expert entries, got {total_entries}")
    all_entries = [tuple(x) for v in exp["ranks"].values() for x in v]
    picks = [all_entries[int(i)] for i in rng.integers(0, len(all_entries), size=a.sample_experts)]
    l38 = [x for x in all_entries if int(x[0]) == 38][:2]
    picks += [x for x in l38 if x not in picks]
    for L, e, off, sl in picks:
        L, e, off, sl = int(L), int(e), int(off), int(sl)
        if off % 4096:
            raise SystemExit(f"unaligned expert offset L={L} e={e}")
        cf.seek(off); rw = cf.read(wb)
        cf.seek(off + wb); blob = cf.read(sl)
        slot = np.empty(3 * (W + S), dtype=np.uint8)
        slot[:wb] = np.frombuffer(rw, dtype=np.uint8)
        wv = [slot[0:W], slot[W:2 * W], slot[2 * W:3 * W]]
        sv = [slot[3 * W:3 * W + S], slot[3 * W + S:3 * W + 2 * S], slot[3 * W + 2 * S:3 * W + 3 * S]]
        decode_scales_into(blob, sv)
        base = f"layers.{L}.ffn.experts.{e}"
        for tn, arr in zip(("w1.weight", "w3.weight", "w2.weight"), wv):
            sp, soff, nb, _ = src_meta(f"{base}.{tn}")
            with open(sp, "rb") as sf:
                sf.seek(soff)
                if sf.read(nb) != arr.tobytes():
                    raise SystemExit(f"expert weight mismatch L={L} e={e} {tn}")
        for tn, arr in zip(("w1.scale", "w3.scale", "w2.scale"), sv):
            sp, soff, nb, _ = src_meta(f"{base}.{tn}")
            with open(sp, "rb") as sf:
                sf.seek(soff)
                if sf.read(nb) != arr.tobytes():
                    raise SystemExit(f"expert scale mismatch L={L} e={e} {tn}")
    print(f"[verify] experts OK: {total_entries} records, {len(picks)} sampled bit-exact (weights+scales, both ranks)", flush=True)
    print("[verify] ALL OK", flush=True)


if __name__ == "__main__":
    main()
