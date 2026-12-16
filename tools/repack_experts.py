#!/usr/bin/env python3
"""Repack routed experts into per-rank contiguous O_DIRECT records for faster SSD reads.

Outputs under <weights>/repack/ (or --out-dir):
  rank{R}_experts.bin        one contiguous 4KiB-aligned 18,800,640-byte record per owned expert
                             layout = [w1.weight | w1.scale | w3.weight | w3.scale | w2.weight | w2.scale]
                             = exactly the slot view order expected by model.py:_fill_expert_slot
  rank{R}_experts.bin.idx.json   {"rank", "record_bytes", "owners_map", "experts": [[L, eid, offset], ...]}

Ownership is computed from --owners-map (default ds41-pop.f32, independent of ATHENA_POP).
Records are written in descending normalized-popularity order for sequential boot preload.
"""
import argparse, ctypes, errno, json, mmap, os, struct, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))
from ssd_opt import load_owners_asym

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t

TENSOR_NAMES = ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")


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

    out_dir = a.out_dir or os.path.join(a.weights, "repack")
    os.makedirs(out_dir, exist_ok=True)
    bin_p = os.path.join(out_dir, f"rank{a.rank}_experts.bin")
    idx_p = bin_p + ".idx.json"

    BUF_SZ = 20 << 20
    mmaps = []
    ptrs = []
    for _ in range(4):
        mm = mmap.mmap(-1, BUF_SZ)
        arr = np.frombuffer(mm, dtype=np.uint8)
        mmaps.append((mm, arr))
        ptrs.append(arr.ctypes.data)

    # expected record size from one real expert
    rec_bytes = 0
    for tn in TENSOR_NAMES:
        f, lo, hi = meta(f"layers.0.ffn.experts.0.{tn}")
        rec_bytes += hi - lo
    assert rec_bytes == 18800640, rec_bytes

    out = open(bin_p, "wb", buffering=8 << 20)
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
        for tn in TENSOR_NAMES:
            gi, ro, ln = rel[tn]
            out.write(memoryview(mmaps[gi][1])[ro:ro + ln])
            written += ln
        if written - start != rec_bytes:
            sys.exit(f"record size mismatch at L={L} e={eid}: {written-start} != {rec_bytes}")
        entries.append([L, eid, start])
        if (i + 1) % 250 == 0 or i + 1 == len(my_keys):
            dt = time.time() - t0
            print(f"  [{i+1:5d}/{len(my_keys)}] {written/1e9:6.1f} GB written ({written/1e6/max(dt,1e-6):5.0f} MB/s, elapsed={dt:.0f}s)", flush=True)
    out.close()
    for fd in fds.values():
        os.close(fd)
    with open(idx_p, "w", encoding="utf-8") as fh:
        json.dump({
            "rank": a.rank,
            "record_bytes": rec_bytes,
            "owners_map": a.owners_map,
            "order": "owners_popularity",
            "experts": entries,
        }, fh)
    print(f"[repack] done rank {a.rank}: {bin_p} ({written/1e9:.2f} GB) + {idx_p}", flush=True)


if __name__ == "__main__":
    main()
