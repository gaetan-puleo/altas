#!/usr/bin/env python3
"""Split a unified model.altas container into common.altas + per-rank expert stores.

Output layout (same directory, symlinkable from a runtime dir):
  common.altas          dense/BF16/MTP tensors + Engram weight tensors + packed Engram scales
                         (header JSON has experts.mode = "split" + rank_file_pattern)
  experts_rank0.bin      rank 0 routed-expert records (4 KiB-aligned weights+compressed scales)
  experts_rank1.bin      rank 1 routed-expert records (same layout)
  experts_rank{r}.bin header: 8-byte reserve length + JSON manifest
      {"format":"altas-experts","version":1,"rank":r,"layout":"weights_first_compressed_scales",
       "weights_bytes":..., "slot_bytes":..., "record_align":4096, "owners_map":...,
       "entries":[[L,eid,off,scale_len],...]}

The source model.altas is only READ. Use --ranks 0 or --ranks 1 on each node to produce only
that node's expert shard (e.g. leader: common + experts_rank0.bin, peer: common +
experts_rank1.bin). Both nodes can then hold ~362 / ~346 GB instead of 490 GB.
"""
import argparse, json, os, shutil, struct, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))

HEADER_RESERVE = 8 << 20
DATA_START = 8 + HEADER_RESERVE
CHUNK = 16 << 20


def _align(x, a=4096):
    return (x + a - 1) & ~(a - 1)


class _Writer:
    def __init__(self, path, reserve=HEADER_RESERVE):
        self.path = os.path.abspath(path)
        self.tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.reserve = int(reserve)
        self.fh = open(self.tmp, "wb", buffering=32 << 20)
        self.fh.write(struct.pack("<Q", self.reserve))
        self.fh.seek(8 + self.reserve)
        self._buf = memoryview(bytearray(CHUNK))

    def align(self, a=4096):
        cur = self.fh.tell()
        nxt = _align(cur, a)
        if nxt > cur:
            self.fh.write(b"\0" * (nxt - cur))
        return nxt

    def copy_from(self, src_fd, src_off, nbytes, progress=None, t0=None):
        """Copy nbytes at src_off to current output position; returns output start offset."""
        out_off = self.fh.tell()
        done = 0
        mv = self._buf
        step = CHUNK
        while done < nbytes:
            k = min(step, nbytes - done)
            r = os.preadv(src_fd, [mv[:k]], src_off + done)
            if r <= 0:
                raise OSError(f"source pread EOF at {src_off + done} (wanted {k})")
            self.fh.write(mv[:r])
            done += r
            if progress is not None and t0 is not None:
                progress(done, nbytes, t0)
        return out_off

    def finalize(self, header):
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(hb) > self.reserve:
            raise RuntimeError(f"header too large for {self.path}: {len(hb)} > {self.reserve}")
        self.fh.flush()
        os.fsync(self.fh.fileno())
        end = self.fh.tell()
        self.fh.seek(0)
        self.fh.write(struct.pack("<Q", self.reserve))
        self.fh.write(hb)
        if len(hb) < self.reserve:
            self.fh.write(b" " * (self.reserve - len(hb)))
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        os.replace(self.tmp, self.path)
        return end


def read_header(path):
    with open(path, "rb") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(hl)), hl


def _scale_parts(meta):
    """Return [(field_name, bytes_to_copy), ...] for an engram_scales meta entry."""
    n_rows = int(meta["n_rows"])
    ec = int(meta["exc_count"])
    bits = int(meta.get("bits", 2))
    if bits == 1:
        rc = int(meta.get("raw_count", 0))
        return [
            ("packed_off", n_rows),
            ("exc_ids_off", ec * 4),
            ("exc_codes_off", ec * 2),
            ("raw_ids_off", rc * 4),
            ("raw_vals_off", rc * 8),
        ]
    return [
        ("packed_off", n_rows * 2),
        ("exc_ids_off", ec * 4),
        ("exc_vals_off", ec * 8),
    ]


def _copy_support_files(weights_dir, runtime_dir, extra_exclude=()):
    skip_exact = {"model.altas", "common.altas", "model.athena", "common.athena", "model.safetensors.index.json",
                  "repack", "repack_v2"}
    skip_prefixes = ("slim-", "engram_scales", "experts_rank") + tuple(extra_exclude)
    for name in os.listdir(weights_dir):
        if name in skip_exact or name.endswith(".safetensors"):
            continue
        if any(name.startswith(p) for p in skip_prefixes):
            continue
        src = os.path.join(weights_dir, name)
        dst = os.path.join(runtime_dir, name)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def split_container(container, out_dir, ranks, rank_pattern="experts_rank{rank}.bin",
                    common_name="common.altas", runtime_dir="", weights_dir="", verbose=True,
                    skip_common=False):
    container = os.path.abspath(container)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    hdr, _ = read_header(container)
    if hdr.get("format") not in ("altas-pack", "athena-pack") or int(hdr.get("version", 0)) != 1:
        raise SystemExit(f"not an altas-pack v1 container: {container}")
    exp = hdr.get("experts") or {}
    if exp.get("mode") == "split":
        raise SystemExit(f"container is already split: {container}")
    if int(exp.get("version", 0)) != 2 or exp.get("layout") != "weights_first_compressed_scales":
        raise SystemExit(f"unsupported expert layout in {container}")
    wb = int(exp["weights_bytes"])
    sb = int(exp.get("slot_bytes", 0))
    rec_align = int(exp.get("record_align", 4096))
    src_fd = os.open(container, os.O_RDONLY | os.O_CLOEXEC)

    # 1) common.altas: all dense/BF16/MTP/Engram tensors, then packed Engram scales
    common_path = os.path.join(out_dir, common_name)
    if skip_common:
        if not os.path.isfile(common_path):
            raise SystemExit(f"--skip-common: missing existing {common_path}")
        print(f"[split] skipping common write; reusing {common_path} "
              f"({os.path.getsize(common_path)/1e9:.2f} GB)", flush=True)
    else:
        cw = _Writer(common_path)
        new_tensors = {}
        tnames = sorted(hdr["tensors"], key=lambda n: int(hdr["tensors"][n]["data_offsets"][0]))
        n_total = len(tnames)
        copied = 0
        for i, n in enumerate(tnames):
            meta = hdr["tensors"][n]
            lo, hi = meta["data_offsets"]
            nb = int(hi) - int(lo)
            start = cw.align(4096)
            cw.copy_from(src_fd, int(lo), nb)
            new_tensors[n] = {"dtype": meta["dtype"], "shape": meta["shape"],
                              "data_offsets": [start, start + nb]}
            copied += nb
            if verbose and ((i + 1) % 400 == 0 or i + 1 == n_total):
                dt = max(time.time() - t_start, 1e-6)
                print(f"[split] common tensors {i+1}/{n_total} ({copied/1e9:.1f} GB, {copied/1e6/dt:.0f} MB/s)", flush=True)
        new_scales = {}
        for L in sorted(int(x) for x in hdr["engram_scales"]):
            old = hdr["engram_scales"][str(L)]
            new = dict(old)
            for field, nbytes in _scale_parts(old):
                off = cw.align(4096)
                if nbytes:
                    cw.copy_from(src_fd, int(old[field]), nbytes)
                new[field] = off
            new_scales[str(L)] = new
        rank_files = {str(r): rank_pattern.format(rank=int(r)) for r in sorted(set(ranks) | {0, 1})}
        rank_counts = {str(r): len(exp["ranks"][str(r)]) for r in sorted(set(ranks) | {0, 1})}
        common_hdr = dict(hdr)
        common_hdr["tensors"] = new_tensors
        common_hdr["engram_scales"] = new_scales
        common_hdr["experts"] = {
            "mode": "split",
            "version": 2,
            "layout": exp["layout"],
            "weights_bytes": wb,
            "slot_bytes": sb,
            "record_align": rec_align,
            "owners_map": exp.get("owners_map"),
            "rank_file_pattern": rank_pattern,
            "rank_files": rank_files,
            "rank_counts": rank_counts,
        }
        csize = cw.finalize(common_hdr)
        print(f"[split] wrote {common_path} ({csize/1e9:.2f} GB, {len(new_tensors)} tensors, "
              f"{len(new_scales)} scale tables)", flush=True)

    # 2) per-rank expert stores
    produced = []
    for r in ranks:
        r = int(r)
        entries = exp["ranks"][str(r)]
        if not entries:
            raise SystemExit(f"rank {r} has no expert entries")
        # Sort by source offset and check contiguous span inside single container.
        ent_sorted = sorted(entries, key=lambda e: int(e[2]))
        span_lo = int(ent_sorted[0][2])
        span_hi = max(int(e[2]) + wb + _align(int(e[3]), 4096) for e in ent_sorted)
        if span_lo % rec_align or span_hi <= span_lo:
            raise SystemExit(f"bad expert span rank {r}: {span_lo}..{span_hi}")
        rpath = os.path.join(out_dir, rank_pattern.format(rank=r))
        rw = _Writer(rpath)
        data_base = rw.align(4096)
        t0 = time.time()
        last_print = t0
        def progress(done, total, _t0):
            nonlocal last_print
            now = time.time()
            if now - last_print >= 5.0 or done >= total:
                print(f"[split] rank {r} copy {done/1e9:.1f}/{total/1e9:.1f} GB "
                      f"({done/1e6/max(now-_t0,1e-6):.0f} MB/s)", flush=True)
                last_print = now
        got_base = rw.copy_from(src_fd, span_lo, span_hi - span_lo, progress=progress, t0=t0)
        if got_base != data_base:
            raise RuntimeError(f"rank writer position mismatch {got_base} != {data_base}")
        new_entries = [[int(e[0]), int(e[1]), data_base + (int(e[2]) - span_lo), int(e[3])]
                       for e in ent_sorted]
        rh = {
            "format": "altas-experts",
            "version": 1,
            "rank": r,
            "layout": exp["layout"],
            "weights_bytes": wb,
            "slot_bytes": sb,
            "record_align": rec_align,
            "owners_map": exp.get("owners_map"),
            "entries": new_entries,
        }
        rsize = rw.finalize(rh)
        produced.append((r, rpath))
        print(f"[split] wrote {rpath} ({rsize/1e9:.2f} GB, {len(new_entries)} expert records)", flush=True)

    # 3) optional ready-to-run runtime dir with symlinks + copied support files
    if runtime_dir:
        runtime_dir = os.path.abspath(runtime_dir)
        os.makedirs(runtime_dir, exist_ok=True)
        for name in ("common.altas", "model.altas") + tuple(rank_pattern.format(rank=r) for r in (0, 1)):
            p = os.path.join(runtime_dir, name)
            if os.path.lexists(p):
                os.remove(p)
        os.symlink(common_path, os.path.join(runtime_dir, "common.altas"))
        for r, rpath in produced:
            os.symlink(rpath, os.path.join(runtime_dir, rank_pattern.format(rank=r)))
        if weights_dir:
            _copy_support_files(os.path.abspath(weights_dir), runtime_dir)
        else:
            print(f"[split] warning: --weights not provided; support files not copied into {runtime_dir}", flush=True)
        print(f"[split] runtime dir ready: {runtime_dir} "
              f"(common + {', '.join(rank_pattern.format(rank=r) for r, _ in produced)})", flush=True)

    os.close(src_fd)
    total_out = os.path.getsize(common_path) + sum(os.path.getsize(p) for _, p in produced)
    print(f"[split] DONE in {time.time()-t_start:.1f}s: outputs total {total_out/1e9:.2f} GB", flush=True)
    return common_path, produced


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--container", required=True, help="existing unified model.altas (read-only)")
    ap.add_argument("--out-dir", required=True, help="output directory")
    ap.add_argument("--ranks", default="0,1", help="comma-separated ranks to write (e.g. 0 or 1 or 0,1)")
    ap.add_argument("--rank-pattern", default="experts_rank{rank}.bin")
    ap.add_argument("--common-name", default="common.altas")
    ap.add_argument("--runtime-dir", default="", help="optional ready-to-run dir with symlinks + support files")
    ap.add_argument("--weights", default="", help="original weights dir providing config/tokenizer/pop maps (for --runtime-dir)")
    ap.add_argument("--skip-common", action="store_true", help="reuse existing common.altas in --out-dir; append/update only rank file(s)")
    a = ap.parse_args()
    ranks = [int(x) for x in a.ranks.split(",") if x.strip() != ""]
    for r in ranks:
        if r not in (0, 1):
            ap.error("--ranks accepts only 0 and/or 1")
    if not ranks:
        ap.error("--ranks must not be empty")
    split_container(a.container, a.out_dir, ranks, a.rank_pattern, a.common_name,
                    a.runtime_dir, a.weights, skip_common=a.skip_common)


if __name__ == "__main__":
    main()
