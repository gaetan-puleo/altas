#!/usr/bin/env python3
"""Slim the checkpoint by removing tensors that are now stored in repack_v2/.

Keeps every tensor EXCEPT main routed experts `layers.{L}.ffn.experts.*` (which live in
repack_v2/rank{R}_experts.bin). Engram embed files (model-00047/48...) are left untouched
in place; all other kept tensors (dense, BF16, MTP drafter experts, engram scales) are
packed byte-for-byte into compact `slim-*.safetensors` files + a new index JSON.

Usage:
  python tools/slim_weights.py --weights <dir> [--verify]
Then atomically switch `<dir>/model.safetensors.index.json` to the generated slim index
(original full shards can then be removed).
"""
import argparse, hashlib, json, os, re, struct, sys, time

MAIN_EXP_RE = re.compile(r"^layers\.\d+\.ffn\.experts\.")


def read_header(path):
    with open(path, "rb") as fp:
        hl = struct.unpack("<Q", fp.read(8))[0]
        h = json.loads(fp.read(hl))
        return h, 8 + hl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="original full checkpoint (read-only)")
    ap.add_argument("--out-dir", default="", help="output dir for slim files (default: --weights)")
    ap.add_argument("--prefix", default="slim")
    ap.add_argument("--max-file-gb", type=float, default=6.0)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    weights = a.weights
    out_dir = os.path.abspath(a.out_dir) if a.out_dir else weights
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(weights, "model.safetensors.index.json")
    orig = json.load(open(idx_path))
    wmap = orig["weight_map"]

    # Cache original shard headers/data offsets.
    headers = {}
    bases = {}
    src_sizes = {}
    for name, fname in wmap.items():
        if fname not in headers:
            h, base = read_header(os.path.join(weights, fname))
            headers[fname] = h
            bases[fname] = base
            src_sizes[fname] = os.path.getsize(os.path.join(weights, fname))

    # Decide which tensors are kept and where.
    # Engram files (giant 95 GiB each containing only engram embed weight+scale) stay untouched.
    engram_files = set()
    for name, fname in wmap.items():
        if ".engram.embed." in name:
            engram_files.add(fname)
    new_wmap = {}
    to_pack = []  # (name, src_fname, abs_off, nbytes, dtype, shape)
    dropped = 0
    dropped_bytes = 0
    engram_refs = 0
    for name, fname in wmap.items():
        if MAIN_EXP_RE.match(name):
            h = headers[fname][name]
            lo, hi = h["data_offsets"]
            dropped += 1
            dropped_bytes += hi - lo
            continue
        if fname in engram_files:
            new_wmap[name] = fname
            engram_refs += 1
            continue
        h = headers[fname][name]
        lo, hi = h["data_offsets"]
        to_pack.append((name, fname, bases[fname] + lo, hi - lo, h["dtype"], h["shape"]))
    to_pack.sort(key=lambda x: (x[1], x[0]))
    print(f"[slim] dropping {dropped} main expert tensors ({dropped_bytes/1e9:.1f} GB); "
          f"keeping {len(to_pack)} packed tensors ({sum(x[3] for x in to_pack)/1e9:.2f} GB) + "
          f"{engram_refs} engram tensors in {len(engram_files)} files", flush=True)

    # Group packed tensors into output files.
    max_bytes = int(a.max_file_gb * (1000 ** 3))
    groups = []
    cur = []
    cur_sz = 0
    for item in to_pack:
        n = item[3]
        if cur and cur_sz + n > max_bytes:
            groups.append(cur)
            cur = []
            cur_sz = 0
        cur.append(item)
        cur_sz += n
    if cur:
        groups.append(cur)

    out_files = []
    src_fds = {}
    t0 = time.time()
    written_total = 0
    for gi, grp in enumerate(groups):
        out_name = f"{a.prefix}-{gi:03d}-of-{len(groups)+len(engram_files):03d}.safetensors"
        out_path = os.path.join(out_dir, out_name)
        tmp_path = out_path + ".tmp"
        # Build header with data offsets sequential after header.
        header = {"__metadata__": {"format": "pt"}}
        off = 0
        for name, sf, soff, n, dtype, shape in grp:
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
            off += n
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(hb)) % 8
        hb += b" " * pad
        total_sz = 8 + len(hb) + off
        with open(tmp_path, "wb", buffering=16 << 20) as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for name, sf, soff, n, dtype, shape in grp:
                fd = src_fds.get(sf)
                if fd is None:
                    fd = os.open(os.path.join(weights, sf), os.O_RDONLY)
                    src_fds[sf] = fd
                hsh = hashlib.sha256() if a.verify else None
                done = 0
                buf = bytearray(8 << 20)
                mv = memoryview(buf)
                while done < n:
                    k = min(len(buf), n - done)
                    r = os.preadv(fd, [mv[:k]], soff + done)
                    if r <= 0:
                        raise OSError(f"pread EOF {sf} {name} at {done}/{n}")
                    out.write(mv[:r])
                    if hsh is not None:
                        hsh.update(mv[:r])
                    done += r
                if hsh is not None:
                    # Read back and verify destination bytes match source digest.
                    out.flush()
                    with open(tmp_path, "rb") as chk:
                        chk.seek(8 + len(hb) + header[name]["data_offsets"][0])
                        h2 = hashlib.sha256()
                        left = n
                        while left:
                            b = chk.read(min(8 << 20, left))
                            if not b:
                                raise OSError("verify EOF")
                            h2.update(b)
                            left -= len(b)
                    if h2.digest() != hsh.digest():
                        raise OSError(f"verify mismatch {name}")
        os.replace(tmp_path, out_path)
        out_files.append((out_name, total_sz))
        for name, *_ in grp:
            new_wmap[name] = out_name
        written_total += off
        print(f"[slim] wrote {out_name}: {off/1e9:.2f} GB ({len(grp)} tensors) in {time.time()-t0:.1f}s", flush=True)
    for fd in src_fds.values():
        os.close(fd)

    engram_bytes = sum(headers[f][n]["data_offsets"][1] - headers[f][n]["data_offsets"][0]
                       for n, f in new_wmap.items() if f in engram_files)
    new_index = {
        "metadata": {
            **orig.get("metadata", {}),
            "slimmed": True,
            "dropped_main_experts": dropped,
            "dropped_main_expert_bytes": dropped_bytes,
            "total_size": int(written_total + engram_bytes),
            "slim_files": [x[0] for x in out_files],
            "engram_files": sorted(engram_files),
        },
        "weight_map": new_wmap,
    }
    slim_index_path = os.path.join(out_dir, f"{a.prefix}.index.json")
    with open(slim_index_path, "w") as fh:
        json.dump(new_index, fh)
    print(f"[slim] done: {len(new_wmap)} tensors -> {slim_index_path} "
          f"(packed {written_total/1e9:.2f} GB, dropped {dropped_bytes/1e9:.1f} GB, elapsed {time.time()-t0:.1f}s)",
          flush=True)


if __name__ == "__main__":
    main()
