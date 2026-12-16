#!/usr/bin/env python3
"""Repack routed experts into per-rank contiguous O_DIRECT records, losslessly compressing E8M0 scales.

Outputs under <weights>/repack_v2/ (or --out-dir):
  rank{R}_experts.bin        variable 4KiB-aligned records per owned expert:
                             [w1.weight | w3.weight | w2.weight] (17,694,720 B, contiguous for 1 pread)
                             + compressed scale blob for [w1.scale | w3.scale | w2.scale] (~145 KB vs 1.1 MB)
                             + zero padding to 4KiB.
  rank{R}_experts.bin.idx.json
                             {"version": 2, "layout": "weights_first_compressed_scales",
                              "weights_bytes": 17694720, "slot_bytes": 18800640, ...,
                              "experts": [[L, eid, offset, scale_blob_len], ...]}

Weights are moved byte-for-byte; scales use the lossless adaptive bit-pack codec in
repack_codec.py (typically 1-bit + rare escapes, ~5.1% smaller total expert store).
Ownership is computed from --owners-map (default ds41-pop.f32, independent of ATHENA_POP).
Records are written in descending normalized-popularity order for sequential boot preload.
"""
import argparse, ctypes, errno, json, mmap, os, struct, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))
from ssd_opt import load_owners_asym
from repack_codec import encode_scales

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t

TENSOR_NAMES = ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")
WEIGHT_NAMES = ("w1.weight", "w3.weight", "w2.weight")
SCALE_NAMES = ("w1.scale", "w3.scale", "w2.scale")


def _pread_into(fd, ptr, off, aligned_n, need):
    """O_DIRECT pread of aligned_n bytes/offset; stop once `need` logical bytes are read (EOF at last shard is fine)."""
    got = 0
    while got < need:
        r = _LIBC.pread(fd, ptr + got, aligned_n - got, off + got)
        if r < 0:
            if ctypes.get_errno() == errno.EINTR:
                continue
            raise OSError(ctypes.get_errno(), f"repack source pread failed off={off} got={got}/{need}")
        if r == 0:
            raise OSError(errno.EIO, f"repack source pread EOF off={off} got={got}/{need}")
        got += r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rank", type=int, choices=(0, 1), required=True)
    ap.add_argument("--owners-map", default=os.environ.get("ATHENA_OWNERS_MAP", "ds41-pop.f32"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N owned experts")
    ap.add_argument("--atomic", action="store_true", help="write .tmp and atomic replace (keeps previous store on failure)")
    a = ap.parse_args()
    os.environ["ATHENA_OWNERS_MAP"] = a.owners_map

    cfg = json.load(open(os.path.join(a.weights, "config.json")))
    t = cfg.get("text_config", cfg)
    n_layers, n_routed = int(t["num_hidden_layers"]), int(t["n_routed_experts"])
    index = json.load(open(os.path.join(a.weights, "model.safetensors.index.json")))["weight_map"]
    pop = np.fromfile(os.path.join(a.weights, a.owners_map), dtype=np.float32)
    if pop.size != n_layers * n_routed:
        sys.exit(f"bad owners map size {pop.size} != {n_layers*n_routed}")
    own, label = load_owners_asym(a.weights, n_layers, n_routed)
    print(f"[repack] rank {a.rank}: owners from {label}", flush=True)

    pop2 = pop.reshape(n_layers, n_routed)
    p_norm = (pop2 / np.maximum(pop2.sum(axis=1, keepdims=True), 1e-12)).reshape(-1)
    order = np.argsort(-p_norm, kind="stable")
    my_keys = []
    for flat in order.tolist():
        L, eid = divmod(flat, n_routed)
        if int(own[L, eid]) == a.rank:
            my_keys.append((L, eid))
    if a.limit:
        my_keys = my_keys[:a.limit]
    print(f"[repack] rank {a.rank}: {len(my_keys)} owned experts ({len(my_keys) * 18800640 / 1e9:.1f} GB)", flush=True)

    hdrs = {}
    bases = {}
    fds = {}

    def meta(name):
        f = index[name]
        if f not in hdrs:
            with open(os.path.join(a.weights, f), "rb") as fp:
                hl = struct.unpack("<Q", fp.read(8))[0]
                hdrs[f] = json.loads(fp.read(hl))
                bases[f] = 8 + hl
        h = hdrs[f][name]
        lo, hi = h["data_offsets"]
        return f, bases[f] + lo, bases[f] + hi

    def fd_of(f):
        fd = fds.get(f)
        if fd is None:
            fd = os.open(os.path.join(a.weights, f), os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            fds[f] = fd
        return fd

    out_dir = a.out_dir or os.path.join(a.weights, "repack_v2")
    os.makedirs(out_dir, exist_ok=True)
    bin_p = os.path.join(out_dir, f"rank{a.rank}_experts.bin")
    idx_p = bin_p + ".idx.json"
    write_bin_p = bin_p + ".tmp" if a.atomic else bin_p

    BUF_SZ = 20 << 20
    mmaps = []
    ptrs = []
    for _ in range(4):
        mm = mmap.mmap(-1, BUF_SZ)
        arr = np.frombuffer(mm, dtype=np.uint8)
        mmaps.append((mm, arr))
        ptrs.append(arr.ctypes.data)

    # expected sizes from one real expert
    sizes = {}
    for tn in TENSOR_NAMES:
        f, lo, hi = meta(f"layers.0.ffn.experts.0.{tn}")
        sizes[tn] = hi - lo
    weights_bytes = sum(sizes[tn] for tn in WEIGHT_NAMES)
    scales_raw = sum(sizes[tn] for tn in SCALE_NAMES)
    slot_bytes = weights_bytes + scales_raw
    assert (sizes["w1.weight"], sizes["w1.scale"]) == (5898240, 368640), sizes
    assert weights_bytes % 4096 == 0 and slot_bytes == 18800640, (weights_bytes, slot_bytes)

    out = open(write_bin_p, "wb", buffering=8 << 20)
    entries = []
    t0 = time.time()
    written = 0
    for i, (L, eid) in enumerate(my_keys):
        p = f"layers.{L}.ffn.experts.{eid}"
        items = []
        for tn in TENSOR_NAMES:
            f, lo, hi = meta(f"{p}.{tn}")
            items.append((f, lo, hi, tn))
        its = sorted(items, key=lambda x: (x[0], x[1]))
        groups = []
        for it in its:
            if groups and groups[-1][0] == it[0] and it[1] - groups[-1][2] <= 65536:
                groups[-1][2] = max(groups[-1][2], it[2])
                groups[-1][3].append(it)
            else:
                groups.append([it[0], it[1], it[2], [it]])
        if len(groups) > len(ptrs):
            sys.exit(f"unexpected >{len(ptrs)} source groups for L={L} e={eid}")
        rel = {}
        for gi, (f, glo, ghi, subs) in enumerate(groups):
            a_lo = glo & ~4095
            a_sz = ((ghi + 4095) & ~4095) - a_lo
            if a_sz > BUF_SZ:
                sys.exit(f"source group too large {a_sz}")
            _pread_into(fd_of(f), ptrs[gi], a_lo, a_sz, ghi - a_lo)
            for (_, tlo, thi, tn) in subs:
                rel[tn] = (gi, tlo - a_lo, thi - tlo)
        start = written
        w_written = 0
        for tn in WEIGHT_NAMES:
            gi, ro, ln = rel[tn]
            out.write(memoryview(mmaps[gi][1])[ro:ro + ln])
            w_written += ln
        if w_written != weights_bytes:
            sys.exit(f"weights size mismatch at L={L} e={eid}: {w_written} != {weights_bytes}")
        scale_arrs = []
        for tn in SCALE_NAMES:
            gi, ro, ln = rel[tn]
            scale_arrs.append(mmaps[gi][1][ro:ro + ln])
        blob = encode_scales(scale_arrs)
        out.write(blob)
        pad = (-len(blob)) & 4095
        if pad:
            out.write(b"\0" * pad)
        written += weights_bytes + len(blob) + pad
        entries.append([L, eid, start, len(blob)])
        if (i + 1) % 250 == 0 or i + 1 == len(my_keys):
            dt = time.time() - t0
            print(f"  [{i+1:5d}/{len(my_keys)}] {written/1e9:6.1f} GB written ({written/1e6/max(dt,1e-6):5.0f} MB/s, elapsed={dt:.0f}s)", flush=True)
    out.close()
    for fd in fds.values():
        os.close(fd)
    if a.atomic:
        os.replace(write_bin_p, bin_p)
    idx_tmp = idx_p + ".tmp" if a.atomic else idx_p
    with open(idx_tmp, "w", encoding="utf-8") as fh:
        json.dump({
            "version": 2,
            "layout": "weights_first_compressed_scales",
            "rank": a.rank,
            "weights_bytes": weights_bytes,
            "slot_bytes": slot_bytes,
            "scales_raw_bytes": scales_raw,
            "record_align": 4096,
            "owners_map": a.owners_map,
            "order": "owners_popularity",
            "experts": entries,
        }, fh)
    if a.atomic:
        os.replace(idx_tmp, idx_p)
    print(f"[repack] done rank {a.rank}: {bin_p} ({written/1e9:.2f} GB, {(1-written/(len(my_keys)*slot_bytes))*100:.2f}% smaller) + {idx_p}", flush=True)


if __name__ == "__main__":
    main()
