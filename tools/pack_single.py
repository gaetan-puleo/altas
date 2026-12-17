#!/usr/bin/env python3
"""Pack the complete DeepSeek-V4.1-Flash model into ONE optimized ALTAS container file.

Input is the original safetensors checkpoint directory (READ-ONLY). Output is a single file:
  <out>/model.altas    (or exact --out file path)

Layout (absolute offsets recorded in an 8 MiB JSON header at file start, 4 KiB aligned data):
  - all non-main-expert tensors copied byte-for-byte in source order (dense, BF16, MTP, engram weights)
  - packed 1-bit lossless Engram E8M0 scale tables (layer 1 & 14) + exception rows
  - repacked MXFP4 routed experts for BOTH ranks (rank0 + rank1) with contiguous weights-first
    records and lossless compressed E8M0 scales. Any node can read any expert (handles spill).
The raw engram scale tensors are omitted (replaced by the packed 1-bit in-RAM representation).

Usage:
  python tools/pack_single.py --weights /path/to/original-checkpoint \
      --out /path/to/model.altas [--cold-r0-ratio 0.65] [--runtime-dir /path/to/run-dir]

With --runtime-dir, a ready-to-run weights directory is created with small support files copied
(config/tokenizer/pop maps) and model.altas symlinked to the single file.
"""
import argparse, ctypes, errno, json, mmap, os, re, shutil, struct, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))

from ssd_opt import load_owners_asym
from repack_codec import encode_scales, decode_scales_into
from engram_cache import EngramScaleTable

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t
_LIBC.preadv.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]
_LIBC.preadv.restype = ctypes.c_ssize_t

class Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]

HEADER_RESERVE = 8 << 20  # 8 MiB JSON header (actual lattice moved into place at end)
DATA_START = 8 + HEADER_RESERVE
MAIN_EXP_RE = re.compile(r"^layers\.\d+\.ffn\.experts\.")
ENGRAM_SCALE_RE = re.compile(r"^layers\.\d+\.engram\.embed\.scale$")
TENSOR_NAMES = ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")
WEIGHT_NAMES = ("w1.weight", "w3.weight", "w2.weight")
SCALE_NAMES = ("w1.scale", "w3.scale", "w2.scale")


def _pread_into(fd, ptr, off, aligned_n, need):
    got = 0
    while got < need:
        r = _LIBC.pread(fd, ptr + got, aligned_n - got, off + got)
        if r < 0:
            if ctypes.get_errno() == errno.EINTR:
                continue
            raise OSError(ctypes.get_errno(), f"source pread failed off={off} got={got}/{need}")
        if r == 0:
            raise OSError(errno.EIO, f"source pread EOF off={off} got={got}/{need}")
        got += r


class PackWriter:
    def __init__(self, out_path, weights):
        self.weights = weights
        self.out_path = out_path
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.tmp_path = out_path + ".tmp"
        self.out = open(self.tmp_path, "wb", buffering=32 << 20)
        self.out.write(struct.pack("<Q", HEADER_RESERVE))
        self.out.seek(DATA_START)
        self.tensors = {}
        self.engram_scales = {}
        self.experts = None
        self.src_fds = {}
        self.src_hdrs = {}
        self._copy_buf = bytearray(16 << 20)
        self.wmap = json.load(open(os.path.join(weights, "model.safetensors.index.json")))["weight_map"]

    def _align(self, align=4096):
        cur = self.out.tell()
        pad = (-cur) % align
        if pad:
            self.out.write(b"\0" * pad)
        return cur + pad

    def src_meta(self, name):
        f = self.wmap[name]
        if f not in self.src_hdrs:
            with open(os.path.join(self.weights, f), "rb") as fp:
                hl = struct.unpack("<Q", fp.read(8))[0]
                self.src_hdrs[f] = (json.loads(fp.read(hl)), 8 + hl)
        h, base = self.src_hdrs[f]
        m = h[name]
        lo, hi = m["data_offsets"]
        return f, base + lo, hi - m["data_offsets"][0], m

    def src_fd(self, fname, od=False):
        key = (fname, od)
        fd = self.src_fds.get(key)
        if fd is None:
            flags = os.O_RDONLY | os.O_CLOEXEC | (os.O_DIRECT if od else 0)
            fd = os.open(os.path.join(self.weights, fname), flags)
            self.src_fds[key] = fd
        return fd

    def copy_tensor(self, name):
        fname, abs_off, nbytes, meta = self.src_meta(name)
        start = self._align(4096)
        fd = self.src_fd(fname, od=False)
        done = 0
        mv = memoryview(self._copy_buf)
        while done < nbytes:
            k = min(len(mv), nbytes - done)
            r = os.preadv(fd, [mv[:k]], abs_off + done)
            if r <= 0:
                raise OSError(f"copy_tensor EOF {name}")
            self.out.write(mv[:r])
            done += r
        self.tensors[name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                              "data_offsets": [start, start + nbytes]}

    def write_engram_scales(self, L, raw_name, verbose=True):
        fname, abs_off, nbytes, meta = self.src_meta(raw_name)
        n_rows = int(meta["shape"][0])
        # mmap source and build the packed table
        fh = open(os.path.join(self.weights, fname), "rb")
        mm = mmap.mmap(fh.fileno(), 0, prot=mmap.PROT_READ)
        es = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=abs_off).reshape(meta["shape"])
        t0 = time.time()
        tab = EngramScaleTable(es, verbose=verbose)
        self._align(2 << 20)
        packed_off = self._align(4096)
        self.out.write(memoryview(tab.packed))
        exc_ids_off = self._align(4096)
        self.out.write(memoryview(tab.exc_ids))
        if tab.bits == 2:
            exc_vals_off = self._align(4096)
            self.out.write(memoryview(tab.exc_vals))
            self.engram_scales[str(L)] = {
                "format": "2bit_exc",
                "bits": 2,
                "n_rows": n_rows,
                "table": [int(x) for x in tab.table],
                "packed_off": packed_off,
                "exc_ids_off": exc_ids_off,
                "exc_vals_off": exc_vals_off,
                "exc_count": int(tab.exc_ids.size),
            }
        else:
            exc_codes_off = self._align(4096)
            self.out.write(memoryview(tab.exc_codes))
            raw_ids_off = self._align(4096)
            self.out.write(memoryview(tab.raw_ids))
            raw_vals_off = self._align(4096)
            self.out.write(memoryview(tab.raw_vals))
            self.engram_scales[str(L)] = {
                "format": "1bit_exc",
                "bits": 1,
                "n_rows": n_rows,
                "table": [int(x) for x in tab.table],
                "packed_off": packed_off,
                "exc_ids_off": exc_ids_off,
                "exc_codes_off": exc_codes_off,
                "exc_count": int(tab.exc_ids.size),
                "raw_count": int(tab.raw_ids.size),
                "raw_ids_off": raw_ids_off,
                "raw_vals_off": raw_vals_off,
            }
        print(f"[pack] engram scales L{L}: {tab.bits}-bit packed {tab.packed.nbytes/1e6:.0f} MB "
              f"+ {tab.exc_ids.size} exc rows ({tab.nbytes/1e6:.0f} MB RAM total), "
              f"built in {time.time()-t0:.1f}s", flush=True)
        del es, tab
        # leave mmap/fh open until process exit to avoid BufferError; pages are page-cache reclaimable

    def write_experts(self, n_layers, n_routed, owners_map, expert_order="popularity", verbose=True):
        own, label = load_owners_asym(self.weights, n_layers, n_routed)
        print(f"[pack] experts ownership: {label}, order={expert_order}", flush=True)
        if expert_order == "original":
            order = list(range(n_layers * n_routed))
        else:
            pop = np.fromfile(os.path.join(self.weights, owners_map), dtype=np.float32).reshape(n_layers, n_routed)
            p_norm = (pop / np.maximum(pop.sum(axis=1, keepdims=True), 1e-12)).reshape(-1)
            order = np.argsort(-p_norm, kind="stable").tolist()
        # source pread buffers
        BUF_SZ = 20 << 20
        bufs = []
        ptrs = []
        mmaps = []
        for _ in range(4):
            mm = mmap.mmap(-1, BUF_SZ)
            arr = np.frombuffer(mm, dtype=np.uint8)
            mmaps.append((mm, arr))
            ptrs.append(arr.ctypes.data)
        # weight sizes from first expert
        sizes = {}
        for tn in TENSOR_NAMES:
            _, _, nb, _ = self.src_meta(f"layers.0.ffn.experts.0.{tn}")
            sizes[tn] = nb
        weights_bytes = sum(sizes[t] for t in WEIGHT_NAMES)
        scales_raw = sum(sizes[t] for t in SCALE_NAMES)
        assert weights_bytes % 4096 == 0 and weights_bytes + scales_raw == 18800640
        ranks = {"0": [], "1": []}
        t_all = time.time()
        total_written = 0
        total_records = 0
        for rank in (0, 1):
            self._align(2 << 20)
            my_keys = []
            for flat in order:
                L, eid = divmod(flat, n_routed)
                if int(own[L, eid]) == rank:
                    my_keys.append((L, eid))
            entries = []
            for i, (L, eid) in enumerate(my_keys):
                p = f"layers.{L}.ffn.experts.{eid}"
                items = []
                for tn in TENSOR_NAMES:
                    f, off, nb, _ = self.src_meta(f"{p}.{tn}")
                    items.append((f, off, off + nb, tn))
                its = sorted(items, key=lambda x: (x[0], x[1]))
                groups = []
                for it in its:
                    if groups and groups[-1][0] == it[0] and it[1] - groups[-1][2] <= 65536:
                        groups[-1][2] = max(groups[-1][2], it[2])
                        groups[-1][3].append(it)
                    else:
                        groups.append([it[0], it[1], it[2], [it]])
                if len(groups) > len(ptrs):
                    raise RuntimeError(f"unexpected >{len(ptrs)} source groups for L={L} e={eid}")
                rel = {}
                for gi, (f, glo, ghi, subs) in enumerate(groups):
                    a_lo = glo & ~4095
                    a_sz = ((ghi + 4095) & ~4095) - a_lo
                    if a_sz > BUF_SZ:
                        raise RuntimeError(f"source group too large {a_sz}")
                    _pread_into(self.src_fd(f, od=True), ptrs[gi], a_lo, a_sz, ghi - a_lo)
                    for (_, tlo, thi, tn) in subs:
                        rel[tn] = (gi, tlo - a_lo, thi - tlo)
                start = self._align(4096)
                w_written = 0
                for tn in WEIGHT_NAMES:
                    gi, ro, ln = rel[tn]
                    self.out.write(memoryview(mmaps[gi][1])[ro:ro + ln])
                    w_written += ln
                if w_written != weights_bytes:
                    raise RuntimeError(f"weights size mismatch L={L} e={eid}")
                scale_arrs = []
                for tn in SCALE_NAMES:
                    gi, ro, ln = rel[tn]
                    scale_arrs.append(mmaps[gi][1][ro:ro + ln])
                blob = encode_scales(scale_arrs)
                self.out.write(blob)
                pad = (-len(blob)) & 4095
                if pad:
                    self.out.write(b"\0" * pad)
                rec_bytes = weights_bytes + len(blob) + pad
                entries.append([L, eid, start, len(blob)])
                total_written += rec_bytes
                total_records += 1
                if verbose and ((i + 1) % 500 == 0 or i + 1 == len(my_keys)):
                    dt = time.time() - t_all
                    print(f"[pack] rank {rank}: {i+1}/{len(my_keys)} experts, "
                          f"{total_written/1e9:.1f} GB total written ({total_written/1e6/max(dt,1e-6):.0f} MB/s), "
                          f"elapsed={dt:.0f}s", flush=True)
            ranks[str(rank)] = entries
        self.experts = {
            "version": 2,
            "layout": "weights_first_compressed_scales",
            "weights_bytes": weights_bytes,
            "slot_bytes": weights_bytes + scales_raw,
            "record_align": 4096,
            "owners_map": owners_map,
            "ranks": ranks,
        }

    def finalize(self, metadata):
        header = {
            "format": "altas-pack",
            "version": 1,
            "header_reserve": HEADER_RESERVE,
            "data_start": DATA_START,
            "tensors": self.tensors,
            "engram_scales": self.engram_scales,
            "experts": self.experts,
            "metadata": metadata,
        }
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(hb) > HEADER_RESERVE:
            raise RuntimeError(f"container header too large ({len(hb)} > {HEADER_RESERVE})")
        self.out.flush()
        os.fsync(self.out.fileno())
        end = self.out.tell()
        self.out.seek(0)
        self.out.write(struct.pack("<Q", HEADER_RESERVE))
        self.out.write(hb)
        self.out.write(b" " * (HEADER_RESERVE - len(hb)))
        self.out.flush()
        os.fsync(self.out.fileno())
        self.out.close()
        for fd in self.src_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        os.replace(self.tmp_path, self.out_path)
        print(f"[pack] finalized {self.out_path}: {end/1e9:.2f} GB, header JSON {len(hb)} B, "
              f"{len(self.tensors)} tensors, {sum(len(v) for v in self.experts['ranks'].values())} expert records", flush=True)
        return end


def create_runtime_dir(weights_src, out_file, runtime_dir):
    os.makedirs(runtime_dir, exist_ok=True)
    link_p = os.path.join(runtime_dir, "model.altas")
    if os.path.lexists(link_p):
        os.remove(link_p)
    os.symlink(os.path.abspath(out_file), link_p)
    for name in os.listdir(weights_src):
        if name.endswith(".safetensors") or name.startswith("model.safetensors.index") or name in ("repack", "repack_v2", "model.altas", "model.athena", "common.altas", "common.athena"):
            continue
        if name.startswith("slim-") or name.startswith("engram_scales"):
            continue
        src = os.path.join(weights_src, name)
        dst = os.path.join(runtime_dir, name)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    print(f"[pack] runtime dir ready: {runtime_dir} (model.altas -> {out_file}, support files copied)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="original safetensors checkpoint (read-only)")
    ap.add_argument("--out", required=True, help="output single container path, e.g. /path/model.altas")
    ap.add_argument("--owners-map", default=os.environ.get("ALTAS_OWNERS_MAP", "ds41-pop.f32"))
    ap.add_argument("--hot-frac", type=float, default=None)
    ap.add_argument("--hot-r0-ratio", type=float, default=None)
    ap.add_argument("--cold-r0-ratio", type=float, default=None)
    ap.add_argument("--expert-order", choices=("popularity", "original"), default="popularity",
                    help="order experts inside each rank store: popularity (hot prefix) or original layer/eid order")
    ap.add_argument("--runtime-dir", default="", help="optional ready-to-run dir with symlink + small support files")
    a = ap.parse_args()
    weights = os.path.abspath(a.weights)
    out_file = os.path.abspath(a.out)
    os.environ["ALTAS_OWNERS_MAP"] = a.owners_map
    if a.hot_frac is not None: os.environ["ALTAS_HOT_FRAC"] = str(a.hot_frac)
    if a.hot_r0_ratio is not None: os.environ["ALTAS_HOT_R0_RATIO"] = str(a.hot_r0_ratio)
    if a.cold_r0_ratio is not None: os.environ["ALTAS_COLD_R0_RATIO"] = str(a.cold_r0_ratio)
    cfg = json.load(open(os.path.join(weights, "config.json")))
    t = cfg.get("text_config", cfg)
    n_layers, n_routed = int(t["num_hidden_layers"]), int(t["n_routed_experts"])
    engram_layers = [int(x) for x in t["engram_layer_ids"]]
    wmap = json.load(open(os.path.join(weights, "model.safetensors.index.json")))["weight_map"]
    if "layers.0.ffn.experts.0.w1.weight" not in wmap:
        raise SystemExit("[pack] source index has no main experts (not an original checkpoint)")
    free = shutil.disk_usage(os.path.dirname(out_file) or ".").free
    print(f"[pack] source={weights} output={out_file} free={free/1e9:.0f} GB", flush=True)
    writer = PackWriter(out_file, weights)
    t0 = time.time()
    # Read-optimized physical section order:
    #   1) dense/BF16/MTP tensors (small, read at boot)
    #   2) expert stores rank 0 then rank 1, each sorted by popularity (hot prefix sequential)
    #   3) engram weight tables (contiguous 256-byte rows)
    #   4) engram packed 1-bit scales
    groups = {"dense": [], "engram": []}
    for name in wmap:
        if MAIN_EXP_RE.match(name) or ENGRAM_SCALE_RE.match(name):
            continue
        f, off, nb, meta = writer.src_meta(name)
        groups["engram" if "engram" in name else "dense"].append((f, off, name, nb))
    for g in groups.values():
        g.sort(key=lambda x: (x[0], x[1]))
    keep = groups["dense"] + groups["engram"]
    print(f"[pack] copying {len(keep)} tensors ({sum(x[3] for x in keep)/1e9:.2f} GB): "
          f"dense/mtp={sum(x[3] for x in groups['dense'])/1e9:.2f} GB, engram={sum(x[3] for x in groups['engram'])/1e9:.2f} GB",
          flush=True)
    done_b = 0

    def copy_group(grp, label, align_before=False):
        nonlocal done_b
        if align_before:
            writer._align(2 << 20)
        for i, (f, off, name, nb) in enumerate(grp):
            writer.copy_tensor(name)
            done_b += nb
            if (i + 1) % 200 == 0 or i + 1 == len(grp):
                print(f"[pack] {label} {i+1}/{len(grp)} (total {done_b/1e9:.1f} GB)", flush=True)

    # 1) dense / BF16 / MTP
    copy_group(groups["dense"], "dense")
    # 2) both-rank compressed expert stores (rank0 then rank1, popularity order)
    writer.write_experts(n_layers, n_routed, a.owners_map, expert_order=a.expert_order)
    # 3) engram weight tables (2 MiB aligned)
    copy_group(groups["engram"], "engram", align_before=True)
    # 4) engram packed scales (2 MiB aligned per layer)
    for L in engram_layers:
        writer.write_engram_scales(L, f"layers.{L}.engram.embed.scale")
    meta = {
        "source_checkpoint": weights,
        "owners_map": a.owners_map,
        "hot_frac": float(os.environ.get("ALTAS_HOT_FRAC", "0.80")),
        "hot_r0_ratio": float(os.environ.get("ALTAS_HOT_R0_RATIO", "0.50")),
        "cold_r0_ratio": float(os.environ.get("ALTAS_COLD_R0_RATIO", "0.50")),
        "n_layers": n_layers,
        "n_routed": n_routed,
        "engram_layers": engram_layers,
        "expert_order": a.expert_order,
    }
    size = writer.finalize(meta)
    if a.runtime_dir:
        create_runtime_dir(weights, out_file, a.runtime_dir)
    print(f"[pack] DONE in {time.time()-t0:.1f}s -> {out_file} ({size/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
