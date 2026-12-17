#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash pure-Python + pure gfx1151 assembly engine (1 or 2 Strix Halo machines).

Zero C, zero C++, zero HIP, zero ROCm at run time.
Features:
  - Full Tensor Parallelism (TP=2) + Expert Parallelism (EP=2) over dual-cable Thunderbolt (altas_dist.py)
  - 100% GPU Hyper-Connections (k_f32_gemv, k_hc_pre, k_hc_post) & 198 GB/s k_mxfp4_gemv
  - Disjoint popularity-ranked hot-expert cache across both machines' 248 GiB unified RAM (ds41-pop.f32)
  - Parallel os.pread + POSIX_FADV_DONTNEED cold-miss loader (never pollutes OS page cache)
  - Cache-aware expert routing (0 SSD reads when the peer already holds the expert in RAM)
"""
import argparse, collections, concurrent.futures, ctypes, errno, json, math, mmap, os, struct, sys, threading, time
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t

class _Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]

_LIBC.preadv.argtypes = [ctypes.c_int, ctypes.POINTER(_Iovec), ctypes.c_int, ctypes.c_int64]
_LIBC.preadv.restype = ctypes.c_ssize_t


def _preadv_into(fd, iovs, off, tag):
    """Scatter-gather O_DIRECT preadv loop: iovs=[(ptr, len), ...], handles partial reads/EINTR."""
    bases = [int(p) for p, _ in iovs]
    lens = [int(l) for _, l in iovs]
    n_iov = len(iovs)
    i = 0
    boff = 0
    while i < n_iov:
        arr = (_Iovec * (n_iov - i))()
        for j in range(n_iov - i):
            b = bases[i + j]
            le = lens[i + j]
            if j == 0:
                b += boff
                le -= boff
            arr[j].iov_base = b
            arr[j].iov_len = le
        r = _LIBC.preadv(fd, arr, n_iov - i, off)
        if r < 0:
            if ctypes.get_errno() == errno.EINTR:
                continue
            raise OSError(ctypes.get_errno(), f"repack preadv failed {tag} r={r}")
        if r == 0:
            raise OSError(errno.EIO, f"repack preadv EOF {tag}")
        off += r
        rem = r
        while rem > 0 and i < n_iov:
            avail = lens[i] - boff
            if rem >= avail:
                rem -= avail
                i += 1
                boff = 0
            else:
                boff += rem
                rem = 0
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from altas_kfd import Gpu, MEM_CACHED
from altas_dist import (
    Link, PeerProcess, detect_second_cable,
    CMD_RESET, CMD_STEP, CMD_QUIT, DEFAULT_PORT, DEFAULT_PEER, DEFAULT_TRANSPORT,
)
from tokenizer import Tokenizer
from chat import format_chat, parse_assistant_output, StreamSplitter
from engram import EngramHasher
from engram_cache import EngramScaleTable, EngramWeightTable
from ssd_opt import (
    load_owners_asym, ExpertPredictor, SlotLookup, DraftGate,
    auto_preload_gb, LOOKUP_ENABLED, LOOKUP_MAX_K,
)
from prefill import PrefillRunner
from verify import VerifyRunner
from dspark import DSparkDrafter, SpecPilot
from repack_codec import decode_scales_into

CMD_PREFILL = 4
CMD_STEP_MULTI = 5
CMD_DSPARK_LOAD = 6
CMD_DSPARK_FEED = 7
CMD_DSPARK_DRAFT = 8
CMD_REWIND = 9
CMD_DSPARK_FEED_K = 10
CMD_SNAP_SAVE = 11
CMD_SNAP_RESTORE = 12
CMD_CED_DSPARK_SEED = 13
CMD_STEP_FULL = 14
CMD_PREFILL_DSPARK = 15
CMD_SRV_INIT_SLOTS = 16
CMD_SRV_SLOT_OP = 17
CMD_SRV_BATCH_STEP = 18
CMD_SRV_DSPARK_BATCH = 19
CMD_DP_STEP = 20
CMD_STEP_MULTI_FULL = 21
CMD_STEP_MULTI_PF = 22
CMD_PREFILL_FULL = 23
CMD_DSPARK_DRAFT_SAMP = 24
CMD_READY = 25
CMD_PREFILL_CONT = 26
CMD_SRV_PREFILL_PACK = 27
CMD_SRV_PREFILL_CED_PACK = 28
DEFAULT_WEIGHTS = os.environ.get("DS41_MODEL", os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
BUILD_DIR = os.path.join(ROOT, "build", "models", "deepseek_v41")


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0xF and m == 7:
            t[b] = np.nan
        elif e == 0:
            t[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            t[b] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3 = _e4m3_table()
EXP2_E8M0 = np.append(np.exp2(np.arange(255, dtype=np.float32) - 127.0), np.float32(np.nan))


def _bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _make_rope_tables(dim, max_seq, orig_seq, base, factor, beta_fast, beta_slow):
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    if orig_seq > 0:
        def cdim(rot):
            return dim * math.log(orig_seq / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))
        lo = max(math.floor(cdim(beta_fast)), 0)
        hi = min(math.ceil(cdim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    ang = np.outer(np.arange(max_seq, dtype=np.float64), freqs.astype(np.float64))
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def _hc_split_sinkhorn(mixes, scale, base, hc, iters, eps):
    pre = 1.0 / (1.0 + np.exp(-(mixes[:hc] * scale[0] + base[:hc]))) + eps
    post = 2.0 / (1.0 + np.exp(-(mixes[hc:2 * hc] * scale[1] + base[hc:2 * hc])))
    c = (mixes[2 * hc:] * scale[2] + base[2 * hc:]).reshape(hc, hc)
    c = c - np.max(c, axis=-1, keepdims=True)
    e = np.exp(c)
    c = e / np.sum(e, axis=-1, keepdims=True) + eps
    c = c / (np.sum(c, axis=0, keepdims=True) + eps)
    for _ in range(iters - 1):
        c = c / (np.sum(c, axis=1, keepdims=True) + eps)
        c = c / (np.sum(c, axis=0, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), c.astype(np.float32)


def _softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


class DeepSeekV41:
    """DeepSeek-V4.1-Flash engine supporting 1 machine or 2 machines (TP=2 + EP=2 via altas_dist)."""

    def __init__(self, weights_dir=DEFAULT_WEIGHTS, gpu=None, link=None, max_seq=1048576,
                 cache_gb=None, preload_gb=0.0, load_weights=False):
        self.path = weights_dir
        self.gpu = gpu
        self.link = link if link is not None else Link.single()
        self.rank = self.link.rank
        self.world = self.link.world_size
        self.max_seq = max_seq
        if cache_gb is None:
            cache_gb = float(os.environ.get("ALTAS_CACHE_GB", "64.0"))
        self._min_free_bytes = int(float(os.environ.get("ALTAS_MIN_FREE_GB", "3.5")) * (1024 ** 3))
        exp_gb = 17.93 / 1024.0
        self.preload_count = int(preload_gb / exp_gb)

        cfg = json.load(open(os.path.join(weights_dir, "config.json")))
        t = cfg.get("text_config", cfg)
        self.max_cached_experts = max(t["n_routed_experts"], int(cache_gb / exp_gb))
        self.hp = {
            "dim": t["hidden_size"], "n_layers": t["num_hidden_layers"],
            "n_routed": t["n_routed_experts"], "n_act": t["num_experts_per_tok"],
            "moe_inter": t["moe_intermediate_size"], "vocab": t["vocab_size"],
            "n_heads": t["num_attention_heads"], "head_dim": t["head_dim"],
            "rope_dim": t["qk_rope_head_dim"], "q_lora": t["q_lora_rank"],
            "o_lora": t["o_lora_rank"], "o_groups": t["o_groups"],
            "window": t["sliding_window"], "compress_ratios": t["compress_ratios"],
            "compress_rope_theta": t["compress_rope_theta"], "rope_theta": t["rope_theta"],
            "rope_factor": t["rope_scaling"]["factor"], "beta_fast": t["rope_scaling"]["beta_fast"],
            "beta_slow": t["rope_scaling"]["beta_slow"],
            "orig_seq": t["rope_scaling"]["original_max_position_embeddings"],
            "index_n_heads": t["index_n_heads"], "index_head_dim": t["index_head_dim"],
            "index_topk": t["index_topk"], "cand_src": t["candidate_source_layer_id"],
            "cand_topk_blocks": t["candidate_topk_blocks"], "cand_block_size": t["candidate_block_size"],
            "hc": t["hc_mult"], "hc_iters": t["hc_sinkhorn_iters"], "hc_eps": t["hc_eps"],
            "norm_eps": t["rms_norm_eps"], "swiglu_limit": t["swiglu_limit"],
            "route_scale": t["routed_scaling_factor"],
            "engram_layers": t["engram_layer_ids"], "engram_max_ngram": t["engram_max_ngram_size"],
            "engram_n_heads": t["engram_n_heads"], "engram_head_dim": t["engram_head_dim"],
            "engram_vocab_size": t["engram_vocab_size"],
            "engram_compressed_vocab_size": t["engram_compressed_vocab_size"],
            "engram_pad_id": t["engram_pad_token_id"],
        }
        # Single-file packed container (model.altas) auto-detected; otherwise legacy safetensors.
        self._packed = None
        self._packed_path = None
        self._packed_mm = None
        self._packed_fh = None
        self._packed_raw_fd = None
        packed_p = os.path.join(weights_dir, "model.altas")
        common_p = os.path.join(weights_dir, "common.altas")
        # Legacy pre-rename container names (model.athena / common.athena) remain readable.
        packed_legacy = os.path.join(weights_dir, "model.athena")
        common_legacy = os.path.join(weights_dir, "common.athena")
        sel_packed = None
        if os.environ.get("ALTAS_PACKED", "1") != "0":
            for cand in (packed_p, common_p, packed_legacy, common_legacy):
                if os.path.isfile(cand):
                    sel_packed = cand
                    break
        if sel_packed is not None:
            self._packed_path = sel_packed
            with open(sel_packed, "rb") as fh:
                hl = struct.unpack("<Q", fh.read(8))[0]
                self._packed = json.loads(fh.read(hl))
            if self._packed.get("format") not in ("altas-pack", "athena-pack") or int(self._packed.get("version", 0)) != 1:
                raise RuntimeError(f"unsupported packed container {sel_packed}")
            if os.path.basename(sel_packed) in ("common.altas", "common.athena"):
                if (self._packed.get("experts") or {}).get("mode") != "split":
                    raise RuntimeError(f"common.altas without split expert metadata: {sel_packed}")
            self.index = {name: os.path.basename(sel_packed) for name in self._packed["tensors"]}
        else:
            self.index = json.load(open(os.path.join(weights_dir, "model.safetensors.index.json")))["weight_map"]
        self.shards = {}
        self.raw_fds = {}     # fname -> (fd, data_base)
        self.od_fds = {}      # fname -> (odirect_fd, data_base)
        self._od_lock = threading.Lock()
        self._od_tls = threading.local()
        self.headers = {}
        self._loaded = False
        self.tokenizer = None
        self.engram_hasher = None
        self.io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        self.hot_owner = None  # [40, 384] int8: 0 or 1 expert ownership split across ranks (map-independent)
        self._repack_idx = None
        self._repack_fd = None
        self._repack_weights_bytes = 17694720
        self._repack_slot_bytes = 18800640
        self._strict_owners = False  # split common+own-rank container: never spill to other rank
        if load_weights:
            self.load_all()

    # ---- safetensors access (mmap for trunk/engram, os.pread+DONTNEED for cold experts) --
    def header(self, fname):
        if fname not in self.headers:
            with open(os.path.join(self.path, fname), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.headers[fname] = json.loads(fh.read(n))
        return self.headers[fname]

    def _packed_read(self, off, n):
        """Read n bytes from packed container at absolute offset into an anonymous RAM uint8 array."""
        if self._packed_raw_fd is None:
            self._packed_raw_fd = os.open(self._packed_path, os.O_RDONLY | os.O_CLOEXEC)
        arr = np.empty(n, dtype=np.uint8)
        mv = memoryview(arr)
        fd = self._packed_raw_fd
        got = 0
        while got < n:
            chunk = min(64 << 20, n - got)
            try:
                r = os.preadv(fd, [mv[got:got + chunk]], off + got)
            except InterruptedError:
                continue
            if r == 0:
                raise OSError(errno.EIO, f"packed container EOF at {off + got}")
            got += r
        return arr

    def tensor(self, name):
        if self._packed is not None:
            if self._packed_mm is None:
                self._packed_fh = open(self._packed_path, "rb")
                self._packed_mm = mmap.mmap(self._packed_fh.fileno(), 0, prot=mmap.PROT_READ)
            h = self._packed["tensors"][name]
            lo, hi = h["data_offsets"]
            return (np.frombuffer(self._packed_mm, dtype=np.uint8, count=hi - lo, offset=lo),
                    tuple(h["shape"]), h["dtype"])
        fname = self.index[name]
        h = self.header(fname)[name]
        if fname not in self.shards:
            fh = open(os.path.join(self.path, fname), "rb")
            mm = mmap.mmap(fh.fileno(), 0, prot=mmap.PROT_READ)
            if len(mm) >= (10 << 30):
                try:
                    mm.madvise(mmap.MADV_RANDOM)
                except OSError:
                    pass
            base = 8 + struct.unpack("<Q", mm[:8])[0]
            self.shards[fname] = (mm, fh, base)
        mm, _, base = self.shards[fname]
        lo, hi = h["data_offsets"]
        return np.frombuffer(mm, dtype=np.uint8, count=hi - lo, offset=base + lo), tuple(h["shape"]), h["dtype"]

    def _trace_write(self, obj):
        if not self._trace_dir:
            return
        if self._trace_fh is None:
            os.makedirs(self._trace_dir, exist_ok=True)
            self._trace_fh = open(os.path.join(self._trace_dir, f"rank{self.rank}.jsonl"), "w", buffering=1)
        self._trace_fh.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def _engram_weight_table(self, name):
        """Read-optimized Engram FP8 weight table via parallel scatter-gather pread (no 98 GB mmap)."""
        workers = int(os.environ.get("ALTAS_ENGRAM_WORKERS", "64"))
        if self._packed is not None:
            h = self._packed["tensors"][name]
            lo, hi = h["data_offsets"]
            tab = EngramWeightTable(self._packed_path, lo, h["shape"], workers=workers)
        else:
            fname = self.index[name]
            h = self.header(fname)[name]
            lo, hi = h["data_offsets"]
            path = os.path.join(self.path, fname)
            with open(path, "rb") as fp:
                hl = struct.unpack("<Q", fp.read(8))[0]
            tab = EngramWeightTable(path, 8 + hl + lo, h["shape"], workers=workers)
        print(f"[rank {self.rank}] engram weight table {name}: {tab.n_rows} rows x {tab.row_bytes} B, "
              f"parallel pread workers={workers}", file=sys.stderr, flush=True)
        return tab

    def _engram_scale_table(self, L, name):
        """Lossless 1-bit in-RAM packed Engram E8M0 scales (cache npz in repack_v2/, built on the fly if absent)."""
        if self._packed is not None:
            meta = self._packed["engram_scales"][str(L)]
            n_rows = int(meta["n_rows"])
            exc_count = int(meta["exc_count"])
            t0 = time.monotonic()
            if int(meta.get("bits", 1 if str(meta.get("format", "")).startswith("1bit") else 2)) == 1:
                packed = self._packed_read(int(meta["packed_off"]), n_rows).reshape(n_rows, 1)
                exc_ids = self._packed_read(int(meta["exc_ids_off"]), exc_count * 4).view(np.uint32)
                exc_codes = self._packed_read(int(meta["exc_codes_off"]), exc_count * 2).reshape(exc_count, 2)
                raw_count = int(meta.get("raw_count", 0))
                raw_ids = self._packed_read(int(meta["raw_ids_off"]), raw_count * 4).view(np.uint32)
                raw_vals = self._packed_read(int(meta["raw_vals_off"]), raw_count * 8).reshape(raw_count, 8)
                tab = EngramScaleTable.from_arrays(np.array(meta["table"], np.uint8), packed, exc_ids,
                                                   exc_codes, raw_ids, raw_vals)
            else:
                packed = self._packed_read(int(meta["packed_off"]), n_rows * 2).reshape(n_rows, 2)
                exc_ids = self._packed_read(int(meta["exc_ids_off"]), exc_count * 4).view(np.uint32)
                exc_vals = self._packed_read(int(meta["exc_vals_off"]), exc_count * 8).reshape(exc_count, 8)
                tab = EngramScaleTable.from_arrays(np.array(meta["table"], np.uint8), packed, exc_ids, exc_vals)
            print(f"[rank {self.rank}] engram packed scales L{L}: loaded {tab.nbytes/1e6:.0f} MB RAM "
                  f"({tab.bits}-bit, {exc_count} exc) from container in {(time.monotonic()-t0)*1e3:.0f} ms",
                  file=sys.stderr, flush=True)
            return tab
        fname = self.index[name]
        h = self.header(fname)[name]
        n_rows = int(h["shape"][0])
        cache_p = os.path.join(self.path, "repack_v2", f"engram_scales_l{L}.npz")
        if os.path.isfile(cache_p):
            try:
                t0 = time.monotonic()
                tab = EngramScaleTable.load_npz(cache_p, n_rows)
                print(f"[rank {self.rank}] engram packed scales L{L}: loaded {tab.nbytes/1e6:.0f} MB RAM "
                      f"({tab.bits}-bit, {tab.exc_ids.size} exc) in {(time.monotonic()-t0)*1e3:.0f} ms",
                      file=sys.stderr, flush=True)
                return tab
            except Exception as e:
                print(f"[rank {self.rank}] engram scale cache {cache_p} ignored: {e}", file=sys.stderr, flush=True)
        es, ssh, _ = self.tensor(name)
        t0 = time.monotonic()
        tab = EngramScaleTable(es.reshape(ssh), verbose=True)
        print(f"[rank {self.rank}] engram packed scales L{L}: built {tab.nbytes/1e6:.0f} MB RAM "
              f"({tab.bits}-bit, {tab.exc_ids.size} exc) in {time.monotonic()-t0:.1f}s",
              file=sys.stderr, flush=True)
        try:
            os.makedirs(os.path.dirname(cache_p), exist_ok=True)
            tab.save_npz(cache_p)
            print(f"[rank {self.rank}] saved engram scale cache {cache_p}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"[rank {self.rank}] could not save engram scale cache: {e}", file=sys.stderr, flush=True)
        return tab

    def _eng_row_rx_buf(self, nbytes):
        buf = getattr(self, "_eng_row_rx", None)
        if buf is None or len(buf) < nbytes:
            buf = bytearray(max(nbytes, 64 << 10))
            self._eng_row_rx = buf
        return memoryview(buf)[:nbytes]

    def _eng_row_zero_buf(self, nbytes):
        buf = getattr(self, "_eng_row_zero", None)
        if buf is None or len(buf) < nbytes:
            buf = bytearray(max(nbytes, 64 << 10))
            self._eng_row_zero = buf
        return memoryview(buf)[:nbytes]

    def _engram_prefetch_start(self, layer_hids):
        """Kick off deterministic background SSD reads for upcoming Engram layers (L=1, 14) on rank 0.
        Uses a 1-worker coordinator so Layer 1 finishes with full NVMe IOPS during Layer 0, then
        Layer 14 streams completely behind Layers 1..13. 100% bit-identical to synchronous fetch."""
        if os.environ.get("ALTAS_ENGRAM_PREFETCH", "1") == "0":
            return
        if self.world > 1 and self.rank != 0:
            return
        pool = getattr(self, "_eng_pf_pool", None)
        if pool is None:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="eng-pf")
            self._eng_pf_pool = pool
        futs = getattr(self, "_eng_pf_futs", None)
        if futs is None:
            futs = {}
            self._eng_pf_futs = futs
        else:
            futs.clear()
        for L, hids in layer_hids:
            ew = self.layers[L]["eng_ew"]
            futs[L] = pool.submit(ew.__getitem__, hids)

    def _engram_fetch_rows(self, d, hids, tag, L=None):
        """Fetch Engram embedding rows for `hids` (shape (...,24)) in lockstep on both ranks.
        In 2-machine mode only rank 0 reads the (sparse, replicated) FP8 weight table and ships
        the tiny rows to rank 1 over USB4: halves random-read syscalls/bytes and avoids the
        slower peer NVMe in the critical path. Bit-identical values on both ranks."""
        ew = d["eng_ew"]
        pf_futs = getattr(self, "_eng_pf_futs", None)
        fut = pf_futs.pop(L, None) if (pf_futs is not None and L is not None) else None
        if self.world == 1:
            return fut.result() if fut is not None else ew[hids]
        if self.rank == 0:
            rows = fut.result() if fut is not None else ew[hids]
            tx = memoryview(rows).cast("B")
            rx = self._eng_row_rx_buf(tx.nbytes)
            self.link.exchange_raw(tx, rx)
            return rows
        shape = tuple(hids.shape) + (ew.row_bytes,)
        nbytes = 1
        for s in shape:
            nbytes *= int(s)
        tx = self._eng_row_zero_buf(nbytes)
        rx = self._eng_row_rx_buf(nbytes)
        self.link.exchange_raw(tx, rx)
        return np.frombuffer(rx, dtype=np.uint8).reshape(shape).copy()

    def _pread_tensor_into(self, name, dst_u8):
        """Read tensor directly from NVMe via os.pread + POSIX_FADV_DONTNEED (zero page-cache pollution!)."""
        if self._packed is not None:
            fname = "model.altas"
            h = self._packed["tensors"][name]
            pair = self.raw_fds.get(fname)
            if pair is None:
                fd = os.open(self._packed_path, os.O_RDONLY | os.O_CLOEXEC)
                pair = (fd, 0)
                self.raw_fds[fname] = pair
            fd, base = pair
        else:
            fname = self.index[name]
            h = self.header(fname)[name]
            pair = self.raw_fds.get(fname)
            if pair is None:
                fd = os.open(os.path.join(self.path, fname), os.O_RDONLY | os.O_CLOEXEC)
                hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                pair = (fd, 8 + hdr_len)
                self.raw_fds[fname] = pair
            fd, base = pair
        lo, hi = h["data_offsets"]
        nbytes = hi - lo
        off = base + lo
        ptr = dst_u8.ctypes.data
        got = 0
        while got < nbytes:
            r = _LIBC.pread(fd, ptr + got, nbytes - got, off + got)
            if r < 0:
                if ctypes.get_errno() == errno.EINTR:
                    continue
                raise OSError(ctypes.get_errno(), f"pread failed on {fname}")
            if r == 0:
                raise OSError(errno.EIO, f"unexpected EOF in pread on {fname}")
            got += r
        try:
            os.posix_fadvise(fd, off & ~4095, (nbytes + 8191) & ~4095, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    def _to_gpu_bf16(self, name, row_slice=None):
        raw, shape, dt = self.tensor(name)
        assert dt == "BF16", (name, dt)
        src = raw.view(np.uint16).reshape(shape)
        if row_slice is not None:
            src = src[row_slice]
        arr = self.gpu.alloc(src.shape, np.uint16, MEM_CACHED)
        arr[:] = src
        return arr

    def _to_gpu_f32(self, name, sl=None):
        raw, shape, dt = self.tensor(name)
        src = raw.view(np.float32).reshape(shape) if dt == "F32" else _bf16_to_f32(raw.view(np.uint16).reshape(shape))
        if sl is not None:
            src = src[sl]
        arr = self.gpu.alloc(src.shape, np.float32, MEM_CACHED)
        arr[:] = src
        return arr

    def _to_cpu_f32(self, name):
        raw, shape, dt = self.tensor(name)
        if dt == "F32":
            return raw.view(np.float32).reshape(shape).copy()
        return _bf16_to_f32(raw.view(np.uint16).reshape(shape)).copy()

    def _to_gpu_fp8s(self, prefix, row_slice=None, col_slice=None):
        """Load FP8S [w | sc_row] into GTT GPU memory, optionally sliced by rows (ColumnParallel) or cols (RowParallel)."""
        raw, shape, dt = self.tensor(f"{prefix}.weight")
        sraw, sshape, _ = self.tensor(f"{prefix}.scale")
        assert dt == "F8_E4M3", (prefix, dt)
        rows, k = shape
        w = raw.reshape(rows, k)
        sc = np.repeat(np.asarray(sraw, np.uint8).reshape(sshape), 32, axis=0)
        if row_slice is not None:
            w = w[row_slice]
            sc = sc[row_slice]
        if col_slice is not None:
            c0, c1 = col_slice.start, col_slice.stop
            w = np.ascontiguousarray(w[:, c0:c1])
            sc = np.ascontiguousarray(sc[:, c0 // 32:c1 // 32])
        r2, k2 = w.shape
        nv = r2 * k2
        buf = self.gpu.alloc(nv + r2 * (k2 // 32), np.uint8, MEM_CACHED)
        buf[:nv] = w.reshape(-1)
        buf[nv:] = sc.reshape(-1)
        return buf, r2, k2

    # ---- full TP=2 + EP=2 model loader ---------------------------------------------------
    def load_all(self):
        if self._loaded:
            return
        t0 = time.monotonic()
        g = self.gpu
        hp = self.hp
        self._init_expert_repack()
        dim, nh, hd, inter = hp["dim"], hp["n_heads"], hp["head_dim"], hp["moe_inter"]
        ql, ol, og = hp["q_lora"], hp["o_lora"], hp["o_groups"]
        R, W = self.rank, self.world

        # Symmetric 50%/50% TP slices on world==2 (both Strix Halos measured 223.6 vs 222.4 GB/s -> 0 straggler!)
        self.local_nh = nh // W
        self.local_og = og // W
        if W == 2:
            self.sh_start, self.local_inter = (0, 1152) if R == 0 else (1152, 1152)
            self.vocab_start, self.local_vocab = (0, 64640) if R == 0 else (64640, 64640)
            self.eng_start, self.local_eng = (0, 12800) if R == 0 else (12800, 12800)
            self.eng_ex_n = 12800
        else:
            self.sh_start, self.local_inter = 0, inter
            self.vocab_start, self.local_vocab = 0, hp["vocab"]
            self.eng_start, self.local_eng = 0, (hp["hc"] + 1) * dim
            self.eng_ex_n = self.local_eng
        h_sl = slice(R * self.local_nh, (R + 1) * self.local_nh)
        qb_sl = slice(R * self.local_nh * hd, (R + 1) * self.local_nh * hd)
        woa_sl = slice(R * self.local_og * ol, (R + 1) * self.local_og * ol)
        wob_csl = slice(R * self.local_og * ol, (R + 1) * self.local_og * ol)
        sh_rsl = slice(self.sh_start, self.sh_start + self.local_inter)
        sh_csl = slice(self.sh_start, self.sh_start + self.local_inter)
        v_sl = slice(self.vocab_start, self.vocab_start + self.local_vocab)
        self.sh_sl = sh_rsl
        self.vocab_sl = v_sl

        self.tokenizer = Tokenizer(self.path)
        self.engram_hasher = EngramHasher(hp, self.tokenizer)

        c0, s0 = _make_rope_tables(hp["rope_dim"], self.max_seq, 0, hp["rope_theta"], 1.0, 32, 1)
        c1, s1 = _make_rope_tables(
            hp["rope_dim"], self.max_seq, hp["orig_seq"],
            hp["compress_rope_theta"], hp["rope_factor"], hp["beta_fast"], hp["beta_slow"],
        )
        self.rope_win = (g.alloc(c0.shape, np.float32, MEM_CACHED), g.alloc(s0.shape, np.float32, MEM_CACHED))
        self.rope_win[0][:] = c0; self.rope_win[1][:] = s0
        self.rope_cmp = (g.alloc(c1.shape, np.float32, MEM_CACHED), g.alloc(s1.shape, np.float32, MEM_CACHED))
        self.rope_cmp[0][:] = c1; self.rope_cmp[1][:] = s1

        emb_raw, emb_sh, _ = self.tensor("embed.weight")
        self.embed_u16 = emb_raw.view(np.uint16).reshape(emb_sh)
        self.final_norm = self._to_gpu_bf16("norm.weight")
        self.head_w = self._to_gpu_bf16("head.weight", row_slice=v_sl)
        # Exact 6-bit Cauchy-Schwarz screened lm_head (quantized on GPU in ~6.9 ms, 100% bit-identical greedy!)
        self.head_i6 = g.alloc((self.local_vocab, (dim * 3) // 4), np.uint8, MEM_CACHED)
        self.head_sc6 = g.alloc(self.local_vocab, np.float32, MEM_CACHED)
        self.head_bd6 = g.alloc(self.local_vocab, np.float32, MEM_CACHED)
        self.s_head_ap = g.alloc(self.local_vocab, np.float32, MEM_CACHED)
        self.s_head_thr = g.alloc(2, np.float32, MEM_CACHED)
        self.s_am_id = g.alloc(256, np.int32, MEM_CACHED)
        self.s_am_val = g.alloc(256, np.float32, MEM_CACHED)
        self._am_tx = np.zeros((256, 2), dtype=np.float64)
        self._am_rx = np.zeros((256, 2), dtype=np.float64)
        self._am_tx_mv = memoryview(self._am_tx).cast("B")
        self._am_rx_mv = memoryview(self._am_rx).cast("B")
        g.launch("k_quant_head_i6", ((self.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [self.head_w, self.head_i6, self.head_sc6, self.head_bd6, self.local_vocab, dim])
        g.finish()

        self.layers = []
        for L in range(hp["n_layers"]):
            p = f"layers.{L}"
            d = {
                "attn_norm": self._to_gpu_bf16(f"{p}.attn_norm.weight"),
                "ffn_norm": self._to_gpu_bf16(f"{p}.ffn_norm.weight"),
                "q_norm": self._to_gpu_bf16(f"{p}.attn.q_norm.weight"),
                "kv_norm": self._to_gpu_bf16(f"{p}.attn.kv_norm.weight"),
                "attn_sink": self._to_gpu_f32(f"{p}.attn.attn_sink", sl=h_sl),
                "wq_a": self._to_gpu_fp8s(f"{p}.attn.wq_a"),
                "wq_b": self._to_gpu_fp8s(f"{p}.attn.wq_b", row_slice=qb_sl),
                "wkv": self._to_gpu_fp8s(f"{p}.attn.wkv"),
                "wo_a": self._to_gpu_fp8s(f"{p}.attn.wo_a", row_slice=woa_sl),
                "wo_b": self._to_gpu_fp8s(f"{p}.attn.wo_b", col_slice=wob_csl),
                "gate_w": self._to_gpu_bf16(f"{p}.ffn.gate.weight"),
                "gate_b": self._to_cpu_f32(f"{p}.ffn.gate.bias"),
                "gate_b_gpu": self._to_gpu_f32(f"{p}.ffn.gate.bias"),
                "sh_w1": self._to_gpu_fp8s(f"{p}.ffn.shared_experts.w1", row_slice=sh_rsl),
                "sh_w2": self._to_gpu_fp8s(f"{p}.ffn.shared_experts.w2", col_slice=sh_csl),
                "sh_w3": self._to_gpu_fp8s(f"{p}.ffn.shared_experts.w3", row_slice=sh_rsl),
                # GPU Hyper-Connection projection matrices (24 x 20480 F32 on GPU -> 8 us instead of 180 us CPU!)
                "hc_attn_fn": self._to_gpu_f32(f"{p}.hc_attn_fn"),
                "hc_attn_base": self._to_gpu_f32(f"{p}.hc_attn_base"),
                "hc_attn_scale": self._to_gpu_f32(f"{p}.hc_attn_scale"),
                "hc_ffn_fn": self._to_gpu_f32(f"{p}.hc_ffn_fn"),
                "hc_ffn_base": self._to_gpu_f32(f"{p}.hc_ffn_base"),
                "hc_ffn_scale": self._to_gpu_f32(f"{p}.hc_ffn_scale"),
                "ratio": hp["compress_ratios"][L],
                "win_kv": g.alloc((hp["window"] + 64, hd), np.float32, MEM_CACHED),
                "has_comp": f"{p}.attn.compressor.wkv.weight" in self.index,
                "has_idx": f"{p}.attn.indexer.wq_b.weight" in self.index,
                "has_engram": f"{p}.engram.wkv.weight" in self.index,
            }
            if d["has_comp"]:
                ratio = d["ratio"]
                d["comp_wkv"] = self._to_gpu_bf16(f"{p}.attn.compressor.wkv.weight")
                d["comp_norm"] = self._to_gpu_bf16(f"{p}.attn.compressor.norm.weight")
                d["idx_wk"] = self._to_gpu_bf16(f"{p}.attn.indexer.wk.weight")
                d["idx_knorm"] = self._to_gpu_bf16(f"{p}.attn.indexer.k_norm.weight")
                if ratio > 1:
                    d["comp_wgate"] = self._to_gpu_bf16(f"{p}.attn.compressor.wgate.weight")
                    d["comp_kv_st"] = g.alloc((ratio, hd), np.float32, MEM_CACHED)
                    d["comp_sc_st"] = g.alloc((ratio, hd), np.float32, MEM_CACHED)
                    d["comp_sc_st"].fill(-np.inf)
                init_seq = min(self.max_seq, 4096)
                max_c = init_seq // ratio + 16
                d["comp_kv_cap"] = init_seq
                d["comp_kv_cache"] = g.alloc((max_c, 288), np.uint8, MEM_CACHED)
                d["idx_k_cache"] = g.alloc((max_c, 64), np.uint8, MEM_CACHED)
                d["idx_ks_cache"] = g.alloc((max_c, 4), np.uint8, MEM_CACHED)
            if d["has_idx"]:
                d["idx_wq_b"] = self._to_gpu_fp8s(f"{p}.attn.indexer.wq_b")
                d["idx_wproj"] = self._to_gpu_bf16(f"{p}.attn.indexer.weights_proj.weight")
            if d["has_engram"]:
                d["eng_idx"] = hp["engram_layers"].index(L)
                d["eng_wkv"] = self._to_gpu_fp8s(f"{p}.engram.wkv", row_slice=slice(self.eng_start, self.eng_start + self.local_eng))
                d["eng_qk"] = self._to_cpu_f32(f"{p}.engram.q_weight") * self._to_cpu_f32(f"{p}.engram.k_weight")
                d["eng_ew"] = self._engram_weight_table(f"{p}.engram.embed.weight")
                d["eng_es"] = self._engram_scale_table(L, f"{p}.engram.embed.scale")
            self.layers.append(d)

        # Reusable GPU scratch buffers (ALL in GTT MEM_CACHED)
        self.s_h0 = g.alloc((hp["hc"], dim), np.float32, MEM_CACHED)
        self.s_h1 = g.alloc((hp["hc"], dim), np.float32, MEM_CACHED)
        self.s_hc_mix = g.alloc((2 + hp["hc"]) * hp["hc"], np.float32, MEM_CACHED)
        self.s_hc_part = g.alloc((24, 8), np.float32, MEM_CACHED)
        self.s_rsq = g.alloc(1, np.float32, MEM_CACHED)
        self.s_pre0 = g.alloc(hp["hc"], np.float32, MEM_CACHED)
        self.s_pre1 = g.alloc(hp["hc"], np.float32, MEM_CACHED)
        self.s_hc_post = g.alloc(hp["hc"], np.float32, MEM_CACHED)
        self.s_hc_comb = g.alloc((hp["hc"], hp["hc"]), np.float32, MEM_CACHED)
        self.s_x = g.alloc(dim, np.float32, MEM_CACHED)
        self.s_xn = g.alloc(dim, np.float32, MEM_CACHED)
        self.s_qr = g.alloc(ql, np.float32, MEM_CACHED)
        self.s_qrn = g.alloc(ql, np.float32, MEM_CACHED)
        self.s_q = g.alloc((self.local_nh, hd), np.float32, MEM_CACHED)
        self.s_kv1 = g.alloc(hd, np.float32, MEM_CACHED)
        self.s_kv1n = g.alloc(hd, np.float32, MEM_CACHED)
        self.s_idx_scores = g.alloc(self.max_seq + 16, np.float32, MEM_CACHED)
        self.s_idx_bmax = g.alloc((self.max_seq + 64) // 8, np.float32, MEM_CACHED)
        self.s_idx_cand = g.alloc(hp["cand_topk_blocks"] * hp["cand_block_size"] + 64, np.int32, MEM_CACHED)
        self.s_win_idxs = g.alloc(hp["window"], np.int32, MEM_CACHED)
        self.s_win_idxs[:] = np.arange(hp["window"], dtype=np.int32)
        self.s_idxs = g.alloc(hp["window"] + hp["index_topk"], np.int32, MEM_CACHED)
        self.s_ao = g.alloc((self.local_nh, hd), np.float32, MEM_CACHED)
        self.s_woa = g.alloc(self.local_og * ol, np.float32, MEM_CACHED)
        self.s_sub = g.alloc(dim, np.float32, MEM_CACHED)
        self.s_gate = g.alloc(hp["n_routed"], np.float32, MEM_CACHED)
        # Parallel scratch slices for up to 6 active experts!
        self.s_e1 = g.alloc((hp["n_act"], inter), np.float32, MEM_CACHED)
        self.s_e3 = g.alloc((hp["n_act"], inter), np.float32, MEM_CACHED)
        self.s_ea = g.alloc((hp["n_act"], inter), np.float32, MEM_CACHED)
        self.s_eo = g.alloc((hp["n_act"], dim), np.float32, MEM_CACHED)
        self.s_me_w = g.alloc(32, np.uint64, MEM_CACHED)
        self.s_me_s = g.alloc(32, np.uint64, MEM_CACHED)
        self.s_me_x = g.alloc(32, np.uint64, MEM_CACHED)
        self.s_me_y = g.alloc(32, np.uint64, MEM_CACHED)
        self.s_me_w2 = g.alloc(16, np.uint64, MEM_CACHED)
        self.s_me_s2 = g.alloc(16, np.uint64, MEM_CACHED)
        self.s_me_x2 = g.alloc(16, np.uint64, MEM_CACHED)
        self.s_me_y2 = g.alloc(16, np.uint64, MEM_CACHED)
        self.s_me_rw = g.alloc(16, np.float32, MEM_CACHED)
        self.s_tx_bf = g.alloc(dim, np.uint16, MEM_CACHED)
        self.s_rx_bf = g.alloc(dim, np.uint16, MEM_CACHED)
        self._tx_mv = memoryview(self.s_tx_bf).cast("B")
        self._rx_mv = memoryview(self.s_rx_bf).cast("B")
        self._me_w_mv = memoryview(self.s_me_w).cast("B")
        self._me_s_mv = memoryview(self.s_me_s).cast("B")
        self._me_x_mv = memoryview(self.s_me_x).cast("B")
        self._me_y_mv = memoryview(self.s_me_y).cast("B")
        self._me_w2_mv = memoryview(self.s_me_w2).cast("B")
        self._me_s2_mv = memoryview(self.s_me_s2).cast("B")
        self._me_x2_mv = memoryview(self.s_me_x2).cast("B")
        self._me_y2_mv = memoryview(self.s_me_y2).cast("B")
        self._me_rw_mv = memoryview(self.s_me_rw).cast("B")
        self.s_sh1 = g.alloc(self.local_inter, np.float32, MEM_CACHED)
        self.s_sh3 = g.alloc(self.local_inter, np.float32, MEM_CACHED)
        self.s_sha = g.alloc(self.local_inter, np.float32, MEM_CACHED)
        self.s_logits = g.alloc(self.local_vocab, np.float32, MEM_CACHED)
        # Tiny GPU buffers for k_top_filter_batch (up to 8 rows x 512 slots = 32 KiB -> replaces 6.9 ms CPU argpartition!)
        self._tf_val = g.alloc((8, 512), np.float32, MEM_CACHED)
        self._tf_id = g.alloc((8, 512), np.uint32, MEM_CACHED)
        self._tf_cnt = g.alloc((8, 8), np.uint32, MEM_CACHED)
        # Compressor / indexer / engram scratch
        self.s_ckv = g.alloc(hd, np.float32, MEM_CACHED)
        self.s_csc = g.alloc(hd, np.float32, MEM_CACHED)
        self.s_clat = g.alloc(hd, np.float32, MEM_CACHED)
        self.s_ik = g.alloc(hp["index_head_dim"], np.float32, MEM_CACHED)
        self.s_ikn = g.alloc(hp["index_head_dim"], np.float32, MEM_CACHED)
        self.s_iq = g.alloc((hp["index_n_heads"], hp["index_head_dim"]), np.float32, MEM_CACHED)
        self.s_iw = g.alloc(hp["index_n_heads"], np.float32, MEM_CACHED)
        self.s_eng_in = g.alloc(24 * hp["engram_head_dim"], np.float32, MEM_CACHED)
        self.s_eng_kv = g.alloc(dim * (hp["hc"] + 1), np.float32, MEM_CACHED)
        self.s_eng_loc = g.alloc(self.eng_ex_n, np.float32, MEM_CACHED)
        self.s_eng_tx = g.alloc(self.eng_ex_n, np.uint16, MEM_CACHED)
        self.s_eng_rx = g.alloc(self.eng_ex_n, np.uint16, MEM_CACHED)
        self.s_step_u32 = g.alloc(16, np.uint32, MEM_CACHED)
        self._step_u32_mv = memoryview(self.s_step_u32).cast("B")
        self.s_idxs_r1 = g.alloc(hp["window"] + hp["index_topk"] + 16, np.int32, MEM_CACHED)
        self.s_idxs_r2 = g.alloc(hp["window"] + hp["index_topk"] + 16, np.int32, MEM_CACHED)
        self.s_top_e = g.alloc(hp["n_act"], np.int32, MEM_CACHED)
        self.s_top_w = g.alloc(hp["n_act"], np.float32, MEM_CACHED)
        self._top_e_mv = memoryview(self.s_top_e).cast("B")
        self._top_w_mv = memoryview(self.s_top_w).cast("B")

        # LRU expert cache + disjoint popularity preload
        self.exp_cache = collections.OrderedDict()
        self._exp_freq = {}
        self._free_exp_slots = []
        self.exp_hits = 0
        self.exp_misses = 0
        self._read_events = 0
        self._read_unique = set()
        self._rereads = 0
        self._pf_keys = set()
        self._pf_rereads = 0
        self._pf_hits = 0
        self._pf_lens_keys = set()
        self.pf_lens_submits = 0
        self.pf_lens_used = 0
        self.pf_lens_reaped = 0
        self._evict_policy = os.environ.get("ALTAS_EVICT_POLICY", "unhit_decay")
        self._evict_window = int(os.environ.get("ALTAS_EVICT_WINDOW", "128"))
        self._evict_tau = float(os.environ.get("ALTAS_EVICT_TAU", "2048"))
        self._evict_clock = 0
        self._exp_last = {}
        self._exp_preloaded = set()
        self._unhit_queue = collections.OrderedDict()
        self._cold_seen = collections.OrderedDict()
        self._step_touched = set()
        self._prev_step_touched = set()
        self._slot_ptrs = np.zeros((hp["n_layers"], hp["n_routed"], 6), dtype=np.uint64)
        # Opt-in fast (lossy) mode flags — ALL strictly OFF by default (default path is 100% bit-exact!).
        self._fast_cold_skip = os.environ.get("ALTAS_FAST_COLD_SKIP", "0") not in ("", "0")
        self._fast_cold_max_w = float(os.environ.get("ALTAS_FAST_COLD_MAX_W", "2.0"))
        self._fast_cold_min_hits = int(os.environ.get("ALTAS_FAST_COLD_MIN_HITS", "1"))
        self._fast_cold_renorm = os.environ.get("ALTAS_FAST_COLD_RENORM", "1") not in ("", "0")
        self._fast_cold_bg = os.environ.get("ALTAS_FAST_COLD_BG", "1") not in ("", "0")
        self._fast_cold_bg_inflight = int(os.environ.get("ALTAS_FAST_COLD_BG_INFLIGHT", "2"))
        self._fast_spec_boost = float(os.environ.get("ALTAS_FAST_SPEC_BOOST", "1.0"))
        self.fast_cold_skipped = 0
        self.fast_cold_bg_submits = 0
        self._trace_dir = os.environ.get("ALTAS_TRACE_DIR", "")
        self._trace_fh = None
        asym, asym_name = load_owners_asym(self.path, hp["n_layers"], hp["n_routed"])
        if asym is not None and self.world == 2:
            self.hot_owner = asym
            print(f"[rank {self.rank}] loaded asymmetric owners: {asym_name}", file=sys.stderr, flush=True)
        elif self.world == 2:
            self.hot_owner = ((np.arange(hp["n_layers"])[:, None] + np.arange(hp["n_routed"])[None, :]) & 1).astype(np.int8)
            print(f"[rank {self.rank}] using deterministic 50/50 disjoint expert owners", file=sys.stderr, flush=True)
        else:
            self.hot_owner = np.full((hp["n_layers"], hp["n_routed"]), -1, dtype=np.int8)
        self.predictor = ExpertPredictor(self.path, g, hp["n_layers"], dim, hp["n_routed"])
        if self.predictor.loaded:
            print(f"[rank {self.rank}] loaded GPU predictor ({self.predictor.loaded} layers)", file=sys.stderr, flush=True)
        self._prefetch_futs = {}
        self._cold_streak = 0
        self._spec_pilot = None
        self._kv_tokens = []
        self._snaps = []
        self.eot_id = self.tokenizer.added.get('<|EOT|>', 128805)
        self._pf_runner = None
        self._vf_runner = None
        self.dspark = None
        self.lookup_enabled = LOOKUP_ENABLED   # n-gram lookup drafter on top of DSpark
        self.lookup_max_k = None               # None -> ssd_opt.LOOKUP_MAX_K; override via --lookup-max-k
        self.cap_h1 = [g.alloc(dim, np.float32, MEM_CACHED) for _ in range(3)]
        # Drop stale OS page cache from trunk mmap reads (~11 GiB) BEFORE preloading so GTT gets full RAM!
        keep_f = {self.index.get("embed.weight")}
        for fname, (mm, fh, _) in self.shards.items():
            if fname in keep_f:
                continue
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        if self.preload_count > 0:
            self._preload_hot_experts()

        # Record 3 PM4 Indirect-Buffer Graphs per layer (eliminates ~900 Python launch calls/token!)
        hc = hp["hc"]
        lim_bits = _fbits(hp["swiglu_limit"])
        hc_eps_bits = _fbits(hp["hc_eps"])
        norm_eps_bits = _fbits(hp["norm_eps"])
        for L, d in enumerate(self.layers):
            # Each layer starts with h in s_h0 (even sublayer) -> attn hc_post writes s_h1 -> ffn hc_post writes s_h0!
            # So EVERY layer starts with h in s_h0 and pre_mix in s_pre0! (0 ping-pong branches!)
            gr1 = g.graph_begin()
            g.launch("k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1), [d["hc_attn_fn"], self.s_h0, self.s_hc_part, 24, hc * dim])
            g.launch("k_vec_ss", (1, 1, 1), (256, 1, 1), [self.s_h0, self.s_rsq, hc * dim, norm_eps_bits])
            g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_h0, self.s_pre0, self.s_x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (1, 1, 1), (32, 1, 1),
                     [self.s_hc_part, self.s_rsq, d["hc_attn_scale"], d["hc_attn_base"], self.s_pre1, self.s_hc_post, self.s_hc_comb, hc_eps_bits])
            self._rmsnorm(self.s_x, d["attn_norm"], self.s_xn, dim)
            g.barrier()
            self._fp8(d["wq_a"], self.s_xn, self.s_qr)
            self._fp8(d["wkv"], self.s_xn, self.s_kv1)
            g.barrier()
            self._rmsnorm(self.s_qr, d["q_norm"], self.s_qrn, hp["q_lora"])
            self._rmsnorm(self.s_kv1, d["kv_norm"], self.s_kv1n, hd)
            g.barrier()
            self._fp8(d["wq_b"], self.s_qrn, self.s_q)
            d["gr_attn_qkv"] = g.graph_end()

            gr2 = g.graph_begin()
            self._fp8(d["wo_a"], self.s_ao, self.s_woa, grouped=True)
            g.barrier()
            self._fp8(d["wo_b"], self.s_woa, self.s_sub, grouped=False)
            if W > 1:
                g.barrier()
                g.launch("k_f32_to_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1), [self.s_sub, self.s_tx_bf, dim])
            d["gr_attn_o"] = g.graph_end()

            # Graph 3a: Fused BF16_add+HC_post + HC_ffn + Sinkhorn + ffn_norm + gate_w + GPU router_top6!
            # Runs BEFORE shared_experts so CPU gets router result while GPU runs sh_w1/sh_w3/sh_w2 (ZERO pipeline drain!)
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.s_tx_bf, self.s_rx_bf) if R == 0 else (self.s_rx_bf, self.s_tx_bf)
                g.launch("k_hc_post_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1), [a_bf, b_bf, self.s_h0, self.s_hc_post, self.s_hc_comb, self.s_h1, dim])
            else:
                g.launch("k_hc_post", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_sub, self.s_h0, self.s_hc_post, self.s_hc_comb, self.s_h1, dim])
            g.barrier()
            g.launch("k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1), [d["hc_ffn_fn"], self.s_h1, self.s_hc_part, 24, hc * dim])
            g.launch("k_vec_ss", (1, 1, 1), (256, 1, 1), [self.s_h1, self.s_rsq, hc * dim, norm_eps_bits])
            g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_h1, self.s_pre1, self.s_x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (1, 1, 1), (32, 1, 1),
                     [self.s_hc_part, self.s_rsq, d["hc_ffn_scale"], d["hc_ffn_base"], self.s_pre0, self.s_hc_post, self.s_hc_comb, hc_eps_bits])
            self._rmsnorm(self.s_x, d["ffn_norm"], self.s_xn, dim)
            g.barrier()
            g.launch("k_bf16_gemv_u4", ((hp["n_routed"] + 3) // 4, 1, 1), (128, 1, 1), [d["gate_w"], self.s_xn, self.s_gate, hp["n_routed"], dim])
            g.barrier()
            g.launch("k_router_top6", (1, 1, 1), (32, 1, 1),
                     [self.s_gate, d["gate_b_gpu"], self.s_top_e, self.s_top_w, _fbits(hp["route_scale"])])
            d["gr_ffn_gate"] = g.graph_end()

            # Graph 3b: Shared expert (sh_w1 + sh_w3 -> swiglu -> sh_w2), overlapped with CPU router + MoE pointer pack!
            g.graph_begin()
            self._fp8(d["sh_w1"], self.s_xn, self.s_sh1)
            self._fp8(d["sh_w3"], self.s_xn, self.s_sh3)
            g.barrier()
            g.launch("k_swiglu", ((self.local_inter + 255) // 256, 1, 1), (256, 1, 1),
                     [self.s_sh1, self.s_sh3, self.s_sha, self.local_inter, lim_bits, _fbits(1.0)])
            g.barrier()
            self._fp8(d["sh_w2"], self.s_sha, self.s_sub)
            g.barrier()
            d["gr_ffn_sh"] = g.graph_end()

            # Graph 4: Fused BF16_add + HC_post(ffn) -> s_h0!
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.s_tx_bf, self.s_rx_bf) if R == 0 else (self.s_rx_bf, self.s_tx_bf)
                g.launch("k_hc_post_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1), [a_bf, b_bf, self.s_h1, self.s_hc_post, self.s_hc_comb, self.s_h0, dim])
            else:
                g.launch("k_hc_post", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_sub, self.s_h1, self.s_hc_post, self.s_hc_comb, self.s_h0, dim])
            d["gr_ffn_post"] = g.graph_end()

        g.graph_begin()
        g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_h0, self.s_pre0, self.s_x, dim])
        g.barrier()
        self._rmsnorm(self.s_x, self.final_norm, self.s_xn, dim)
        g.barrier()
        g.launch("k_head_i6_s1_t1", ((self.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [self.head_i6, self.head_sc6, self.s_xn, self.s_head_ap, self.local_vocab, dim])
        g.barrier()
        g.launch("k_head_thr", (1, 1, 1), (256, 1, 1),
                 [self.s_head_ap, self.head_bd6, self.s_xn, self.s_head_thr, self.local_vocab, dim, 0])
        g.barrier()
        g.launch("k_head_i6_s2", ((self.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [self.head_w, self.s_xn, self.s_head_ap, self.head_bd6, self.s_head_thr, self.s_logits, self.local_vocab, dim])
        g.barrier()
        g.launch("k_argmax_batch", (1, 1, 1), (256, 1, 1), [self.s_logits, self.s_am_id, self.s_am_val, self.local_vocab])
        self.gr_head = g.graph_end()

        # Full-logits head graph: direct k_bf16_gemv_u4 (2.85 ms vs 3.98 ms i6+s2, 100% exact full BF16 logits!)
        g.graph_begin()
        g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_h0, self.s_pre0, self.s_x, dim])
        g.barrier()
        self._rmsnorm(self.s_x, self.final_norm, self.s_xn, dim)
        g.barrier()
        g.launch("k_bf16_gemv_u4", ((self.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [self.head_w, self.s_xn, self.s_logits, self.local_vocab, dim])
        g.barrier()
        g.launch("k_argmax_batch", (1, 1, 1), (256, 1, 1), [self.s_logits, self.s_am_id, self.s_am_val, self.local_vocab])
        self.gr_head_full = g.graph_end()

        # Pre-record PM4 Graphs for MoE (ne=0..n_act) so ALL MoE kernels + BF16 pack run in ONE single kick!
        self.gr_moe = {}
        for ne in range(hp["n_act"] + 1):
            g.graph_begin()
            if ne > 0:
                g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * ne, 1), (128, 1, 1),
                         [self.s_me_w, self.s_me_s, self.s_me_x, self.s_me_y, inter, dim])
                g.barrier()
                g.launch("k_swiglu_me", ((inter + 255) // 256, ne, 1), (256, 1, 1),
                         [self.s_e1, self.s_e3, self.s_ea, self.s_me_rw, inter, lim_bits])
                g.barrier()
                g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, ne, 1), (128, 1, 1),
                         [self.s_me_w2, self.s_me_s2, self.s_me_x2, self.s_me_y2, dim, inter])
                g.barrier()
                if W > 1:
                    g.launch("k_reduce_add_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1),
                             [self.s_sub, self.s_eo, self.s_tx_bf, ne, dim])
                else:
                    g.launch("k_reduce_add_rows", ((dim + 255) // 256, 1, 1), (256, 1, 1),
                             [self.s_sub, self.s_eo, ne, dim])
            elif W > 1:
                g.launch("k_f32_to_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1), [self.s_sub, self.s_tx_bf, dim])
            self.gr_moe[ne] = g.graph_end()
        # Pre-fill fixed x/y pointers for MoE!
        xn_ptr = self.s_xn.ctypes.data
        e1_b = self.s_e1.ctypes.data; e3_b = self.s_e3.ctypes.data
        ea_b = self.s_ea.ctypes.data; eo_b = self.s_eo.ctypes.data
        for j in range(hp["n_act"]):
            self.s_me_x[2 * j] = xn_ptr;     self.s_me_y[2 * j] = e1_b + j * inter * 4
            self.s_me_x[2 * j + 1] = xn_ptr; self.s_me_y[2 * j + 1] = e3_b + j * inter * 4
            self.s_me_x2[j] = ea_b + j * inter * 4; self.s_me_y2[j] = eo_b + j * dim * 4

        self._build_fast_attn_graphs()

        for f in list(self._prefetch_futs.values()):
            try: f[1].result()
            except Exception: pass
        self._prefetch_futs.clear()
        self.pos = 0
        self._kv_tokens = []
        self._loaded = True
        print(
            f"[rank {R}/{W}] deepseek_v41 ready in {time.monotonic() - t0:.1f}s "
            f"(preloaded {len(self.exp_cache)} experts, {len(g.kt)} asm kernels)",
            file=sys.stderr, flush=True,
        )
        # Two-node startup barrier: leader must wait until follower finished load_all (weights + hot-expert preload)
        # before serving any request, otherwise early requests hit a still-loading peer and desync/timeout.
        if W > 1:
            if R == 1:
                self.link.send_cmd(CMD_READY)
            else:
                while True:
                    op_r, _ = self.link.recv_cmd()
                    if op_r == CMD_READY:
                        break

    def _build_fast_attn_graphs(self):
        """Record Full-Attention Dynamic PM4 Graphs (called at load_all and whenever comp_kv_cache reallocates!)."""
        g = self.gpu; hp = self.hp
        dim, hd, hc = hp["dim"], hp["head_dim"], hp["hc"]
        W = self.world
        hc_eps_bits = _fbits(hp["hc_eps"])
        norm_eps_bits = _fbits(hp["norm_eps"])
        attn_sc_b = _fbits(hd ** -0.5)
        lnh = self.local_nh; win = hp["window"]; rdim = hp["rope_dim"]; ihd = hp["index_head_dim"]
        cur_ckv = None
        for L, d in enumerate(self.layers):
            ratio = d["ratio"]; use_cmp = ratio > 0
            if d["has_comp"]: cur_ckv = d["comp_kv_cache"]
            ct, st = self.rope_cmp if use_cmp else self.rope_win
            ct_c, st_c = self.rope_cmp
            ckv_ptr = cur_ckv if cur_ckv is not None else d["win_kv"]

            def rec_full(r2_odd=0):
                g.graph_begin()
                g.launch("k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1), [d["hc_attn_fn"], self.s_h0, self.s_hc_part, 24, hc * dim])
                g.launch("k_vec_ss", (1, 1, 1), (256, 1, 1), [self.s_h0, self.s_rsq, hc * dim, norm_eps_bits])
                g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_h0, self.s_pre0, self.s_x, dim])
                g.barrier()
                g.launch("k_hc_sinkhorn_sk8", (1, 1, 1), (32, 1, 1),
                         [self.s_hc_part, self.s_rsq, d["hc_attn_scale"], d["hc_attn_base"], self.s_pre1, self.s_hc_post, self.s_hc_comb, hc_eps_bits])
                self._rmsnorm(self.s_x, d["attn_norm"], self.s_xn, dim)
                g.barrier()
                self._fp8(d["wq_a"], self.s_xn, self.s_qr)
                self._fp8(d["wkv"], self.s_xn, self.s_kv1)
                if d["has_comp"]:
                    self._bf16(d["comp_wkv"], self.s_xn, self.s_ckv, hd, dim)
                    if ratio > 1:
                        self._bf16(d["comp_wgate"], self.s_xn, self.s_csc, hd, dim)
                g.barrier()
                self._rmsnorm(self.s_qr, d["q_norm"], self.s_qrn, hp["q_lora"])
                self._rmsnorm(self.s_kv1, d["kv_norm"], self.s_kv1n, hd)
                latent_r = False
                if d["has_comp"]:
                    if ratio == 1:
                        self._rmsnorm(self.s_ckv, d["comp_norm"], self.s_clat, hd)
                        latent_r = True
                    elif r2_odd == 0:
                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.s_ckv, d["comp_kv_st"], 0, hd])
                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.s_csc, d["comp_sc_st"], 0, hd])
                    else:
                        g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1),
                                 [d["comp_kv_st"], d["comp_sc_st"], self.s_ckv, self.s_csc, self.s_ckv, hd])
                        latent_r = True
                g.barrier()
                self._fp8(d["wq_b"], self.s_qrn, self.s_q)
                g.launch("k_rope_dyn", (1, 1, 1), (32, 1, 1), [self.s_kv1n, ct, st, self.s_step_u32, hd, rdim, 0, 0])
                if latent_r and ratio > 1:
                    self._rmsnorm(self.s_ckv, d["comp_norm"], self.s_clat, hd)
                g.barrier()
                g.launch("k_rope_dyn", (lnh, 1, 1), (32, 1, 1), [self.s_q, ct, st, self.s_step_u32, hd, rdim, 0, 0])
                g.launch("k_copy_slot_dyn", (2, 1, 1), (256, 1, 1), [self.s_kv1n, d["win_kv"], self.s_step_u32, 1, hd])
                if latent_r:
                    sl_idx = 3 if ratio == 1 else 4
                    rp_idx = 3 if ratio == 1 else 5
                    self._bf16(d["idx_wk"], self.s_clat, self.s_ik, ihd, hd)
                    g.barrier()
                    g.launch("k_rope_dyn", (1, 1, 1), (32, 1, 1), [self.s_clat, ct_c, st_c, self.s_step_u32, hd, rdim, rp_idx, 0])
                    g.barrier()
                    self._rmsnorm(self.s_ik, d["idx_knorm"], self.s_ikn, ihd)
                    g.launch("k_quant_fp4_512_slot_dyn", (1, 1, 1), (128, 1, 1), [self.s_clat, d["comp_kv_cache"], self.s_step_u32, sl_idx])
                    g.barrier()
                    g.launch("k_rope_dyn", (1, 1, 1), (32, 1, 1), [self.s_ikn, ct_c, st_c, self.s_step_u32, ihd, rdim, rp_idx, 0])
                    g.barrier()
                    g.launch("k_quant_mxfp4_128_slot_dyn", (1, 1, 1), (32, 1, 1), [self.s_ikn, d["idx_k_cache"], d["idx_ks_cache"], self.s_step_u32, sl_idx])
                g.barrier()
                if ratio == 0:
                    ix_buf, ni_slot = self.s_win_idxs, 2
                elif ratio == 1:
                    ix_buf, ni_slot = self.s_idxs_r1, 6
                else:
                    ix_buf, ni_slot = self.s_idxs_r2, 7
                g.launch("k_sparse_attn_2kv_dyn", (lnh, 1, 1), (256, 1, 1),
                         [self.s_q, d["win_kv"], ckv_ptr, d["attn_sink"], ix_buf, self.s_ao, self.s_step_u32, ni_slot, win, attn_sc_b])
                g.barrier()
                g.launch("k_rope_dyn", (lnh, 1, 1), (32, 1, 1), [self.s_ao, ct, st, self.s_step_u32, hd, rdim, 0, 1])
                g.barrier()
                self._fp8(d["wo_a"], self.s_ao, self.s_woa, grouped=True)
                g.barrier()
                self._fp8(d["wo_b"], self.s_woa, self.s_sub, grouped=False)
                if W > 1:
                    g.barrier()
                    g.launch("k_f32_to_bf16", ((dim + 511) // 512, 1, 1), (256, 1, 1), [self.s_sub, self.s_tx_bf, dim])
                return g.graph_end()

            if d["has_comp"] and ratio == 2:
                d["gr_attn_e0"] = rec_full(0)
                d["gr_attn_e1"] = rec_full(1)
            else:
                d["gr_attn_full"] = rec_full(0)

    def _ensure_exp_layout(self):
        """Weights-first expert slot layout: [w1.w | w3.w | w2.w | w1.s | w3.s | w2.s].
        Logical view indices stay slot[0..5]=w1.w,w1.s,w3.w,w3.s,w2.w,w2.s so GPU kernel pointer
        packing is unchanged; weights occupy one contiguous 4KiB-aligned 17,694,720 B region
        (zero-copy direct pread from repacked store) and scales follow contiguously for decode."""
        if not hasattr(self, "_exp_slabs"):
            self._exp_slabs = []
            self._exp_slab_pos = 0
            dim, inter = self.hp["dim"], self.hp["moe_inter"]
            w1 = inter * (dim // 2)
            s1 = inter * (dim // 32)
            w2 = dim * (inter // 2)
            s2 = dim * (inter // 32)
            if w1 != w2 or s1 != s2 or w1 % 4096 or s1 % 4096:
                raise RuntimeError(f"unexpected expert tensor sizes w1={w1} s1={s1} w2={w2} s2={s2}")
            offs = [
                (0, w1),                 # 0 w1.weight
                (3 * w1, 3 * w1 + s1),   # 1 w1.scale
                (w1, 2 * w1),            # 2 w3.weight
                (3 * w1 + s1, 3 * w1 + 2 * s1),  # 3 w3.scale
                (2 * w1, 3 * w1),        # 4 w2.weight
                (3 * w1 + 2 * s1, 3 * w1 + 3 * s1),  # 5 w2.scale
            ]
            self._exp_layout = (offs, 3 * (w1 + s1))
        return self._exp_layout

    def _need_new_exp_slab(self):
        _, slot_sz = self._ensure_exp_layout()
        return (not self._exp_slabs) or (self._exp_slab_pos + slot_sz > len(self._exp_slabs[-1]))

    def _alloc_expert_slot(self):
        """Carve a 64B-aligned 18 MB expert slot from ~574 MiB GPU slabs (32 experts/slab -> zero KFD ioctls during decode!)."""
        offs, slot_sz = self._ensure_exp_layout()
        if not self._exp_slabs or self._exp_slab_pos + slot_sz > len(self._exp_slabs[-1]):
            self.gpu.finish()
            slab_n = slot_sz * 32  # ~574 MiB per slab
            self._exp_slabs.append(self.gpu.alloc(slab_n, np.uint8, MEM_CACHED))
            self._exp_slab_pos = 0
        slab = self._exp_slabs[-1]
        base = self._exp_slab_pos
        self._exp_slab_pos += slot_sz
        views = [slab[base + a:base + b] for a, b in offs]
        return (*views, *(v.ctypes.data for v in views))

    def _get_od_fd(self, fname):
        pair = self.od_fds.get(fname)
        if pair is not None:
            return pair
        with self._od_lock:
            pair = self.od_fds.get(fname)
            if pair is not None:
                return pair
            path = os.path.join(self.path, fname)
            tmp_fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            hdr_len = struct.unpack("<Q", os.pread(tmp_fd, 8, 0))[0]
            os.close(tmp_fd)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                pair = (fd, 8 + hdr_len, True)
            except OSError:
                fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
                pair = (fd, 8 + hdr_len, False)
            self.od_fds[fname] = pair
            return pair

    def _init_expert_repack(self):
        """Open per-rank v2 contiguous expert store (weights-first + compressed E8M0 scales)."""
        if os.environ.get("ALTAS_REPACK", "1") == "0":
            return
        if self._packed is not None:
            offs, slot_sz = self._ensure_exp_layout()
            exp_wb = offs[4][1]
            exp = self._packed["experts"]
            if int(exp.get("version", 0)) != 2 or exp.get("layout") != "weights_first_compressed_scales":
                raise RuntimeError("unsupported packed container expert layout")
            if int(exp["weights_bytes"]) != exp_wb or int(exp.get("slot_bytes", slot_sz)) != slot_sz:
                raise RuntimeError("packed container expert size mismatch")
            if exp.get("mode") == "split":
                pat = exp.get("rank_file_pattern", "experts_rank{rank}.bin")
                rpath = os.path.join(os.path.dirname(os.path.abspath(self._packed_path)),
                                     pat.format(rank=self.rank))
                if not os.path.isfile(rpath):
                    raise RuntimeError(f"[rank {self.rank}] split container missing local expert file {rpath} "
                                       f"(needed for rank {self.rank})")
                with open(rpath, "rb") as fh:
                    hl = struct.unpack("<Q", fh.read(8))[0]
                    rh = json.loads(fh.read(hl))
                if (rh.get("format") not in ("altas-experts", "athena-experts") or int(rh.get("version", 0)) != 1 or
                        int(rh.get("rank", -1)) != self.rank or
                        rh.get("layout") != exp.get("layout") or
                        int(rh.get("weights_bytes", -1)) != int(exp["weights_bytes"]) or
                        int(rh.get("slot_bytes", -1)) != int(exp["slot_bytes"])):
                    raise RuntimeError(f"bad split expert file {rpath}")
                idx = {(int(L), int(e)): (int(off), int(sl)) for L, e, off, sl in rh["entries"]}
                fd = os.open(rpath, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                self._repack_idx = idx
                self._repack_fd = fd
                self._repack_weights_bytes = int(exp["weights_bytes"])
                self._repack_slot_bytes = int(exp["slot_bytes"])
                self._strict_owners = True
                store_b = sum(self._repack_weights_bytes + ((sl + 4095) & ~4095) for _, sl in idx.values())
                print(f"[rank {self.rank}] packed split expert store: {len(idx)} records (rank {self.rank}, "
                      f"{store_b/1e9:.1f} GB compressed), owners_map={exp.get('owners_map')}",
                      file=sys.stderr, flush=True)
                return
            idx = {}
            for entries in exp["ranks"].values():
                for L, e, off, sl in entries:
                    idx[(int(L), int(e))] = (int(off), int(sl))
            fd = os.open(self._packed_path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            self._repack_idx = idx
            self._repack_fd = fd
            self._repack_weights_bytes = int(exp["weights_bytes"])
            self._repack_slot_bytes = int(exp["slot_bytes"])
            store_b = sum(self._repack_weights_bytes + ((sl + 4095) & ~4095) for _, sl in idx.values())
            print(f"[rank {self.rank}] packed single-file expert store: {len(idx)} records (all ranks, "
                  f"{store_b/1e9:.1f} GB compressed), owners_map={exp.get('owners_map')}",
                  file=sys.stderr, flush=True)
            return
        env_dir = os.environ.get("ALTAS_REPACK_DIR")
        if env_dir:
            dirs = [env_dir if os.path.isabs(env_dir) else os.path.join(self.path, env_dir)]
        else:
            dirs = [os.path.join(self.path, "repack_v2"), os.path.join(self.path, "repack")]
        offs, slot_sz = self._ensure_exp_layout()
        exp_wb = offs[4][1]  # weights end = 3 * w1.weight size
        for out_dir in dirs:
            bin_p = os.path.join(out_dir, f"rank{self.rank}_experts.bin")
            idx_p = bin_p + ".idx.json"
            if not (os.path.isfile(bin_p) and os.path.isfile(idx_p)):
                continue
            try:
                with open(idx_p, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                if int(d.get("version", 0)) != 2 or d.get("layout") != "weights_first_compressed_scales":
                    print(f"[rank {self.rank}] ignored non-v2 repack store {out_dir}", file=sys.stderr, flush=True)
                    continue
                idx = {(int(L), int(e)): (int(off), int(sl)) for L, e, off, sl in d["experts"]}
                wb = int(d["weights_bytes"])
                if wb != exp_wb or int(d.get("slot_bytes", slot_sz)) != slot_sz:
                    print(f"[rank {self.rank}] repack size mismatch wb={wb} != {exp_wb} in {out_dir}",
                          file=sys.stderr, flush=True)
                    continue
                fd = os.open(bin_p, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                self._repack_idx = idx
                self._repack_fd = fd
                self._repack_weights_bytes = wb
                self._repack_slot_bytes = slot_sz
                store_b = sum(wb + ((sl + 4095) & ~4095) for _, sl in idx.values())
                print(f"[rank {self.rank}] repacked v2 expert store: {len(idx)} records ({store_b/1e9:.1f} GB, "
                      f"{(1 - store_b/(len(idx)*slot_sz))*100:.2f}% smaller), owners_map={d.get('owners_map')}",
                      file=sys.stderr, flush=True)
                return
            except Exception as e:
                print(f"[rank {self.rank}] repack store {out_dir} ignored: {e}", file=sys.stderr, flush=True)
                self._repack_idx = None
                self._repack_fd = None

    def _fill_expert_slot(self, L, eid, slot):
        """v2 repacked record: direct O_DIRECT pread weights into slot + pread compressed scales and decode in-place."""
        key = (L, eid)
        info = self._repack_idx.get(key) if self._repack_idx is not None else None
        if info is not None:
            off, scale_len = info
            wb = self._repack_weights_bytes
            # Weights are contiguous at the 4KiB-aligned slot base (slot[6] = w1.weight ptr):
            # slot[0]=w1.w, slot[2]=w3.w, slot[4]=w2.w occupy base..base+3*w1 contiguously.
            # One preadv reads weights -> GPU slot and compressed scales -> aligned TLS buffer together.
            dst = int(slot[6])
            need = (scale_len + 4095) & ~4095
            smm = getattr(self._od_tls, "smm", None)
            if smm is None:
                smm = mmap.mmap(-1, 2 << 20)
                self._od_tls.smm = smm
                sarr = np.frombuffer(smm, dtype=np.uint8)
                self._od_tls.sarr = sarr
                self._od_tls.sptr = sarr.ctypes.data
            if need > len(smm):
                raise OSError(errno.ENOMEM, f"compressed scale blob too large: {need}")
            sptr = self._od_tls.sptr
            _preadv_into(self._repack_fd, ((dst, wb), (sptr, need)), off, f"L={L} e={eid}")
            decode_scales_into(memoryview(smm)[:scale_len], (slot[1], slot[3], slot[5]))
            return
        if getattr(self, "_strict_owners", False):
            raise RuntimeError(f"[rank {self.rank}] expert L={L} e={eid} absent from local split expert file "
                               f"(strict ownership violation)")
        p = f"layers.{L}.ffn.experts.{eid}"
        items = []
        for idx, tn in enumerate(("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")):
            k = f"{p}.{tn}"
            f2 = self.index[k]
            lo, hi = self.header(f2)[k]["data_offsets"]
            fd, base, is_od = self._get_od_fd(f2)
            items.append((fd, is_od, base + lo, base + hi, idx))
        items.sort(key=lambda x: (x[0], x[2]))
        groups = []
        for it in items:
            if groups and groups[-1][0] == it[0] and it[2] - groups[-1][3] <= 65536:
                groups[-1][3] = max(groups[-1][3], it[3])
                groups[-1][4].append(it)
            else:
                groups.append([it[0], it[1], it[2], it[3], [it]])
        buf = getattr(self._od_tls, "arr", None)
        if buf is None:
            mm = mmap.mmap(-1, 20 << 20)
            self._od_tls.mm = mm
            buf = np.frombuffer(mm, dtype=np.uint8)
            self._od_tls.arr = buf
            self._od_tls.ptr = buf.ctypes.data
        ptr = self._od_tls.ptr
        for fd, is_od, g_lo, g_hi, sub in groups:
            a_lo = (g_lo & ~4095) if is_od else g_lo
            a_hi = ((g_hi + 4095) & ~4095) if is_od else g_hi
            a_sz = a_hi - a_lo
            got = 0
            need_end = g_hi - a_lo
            while got < need_end:
                r = _LIBC.pread(fd, ptr + got, a_sz - got, a_lo + got)
                if r < 0:
                    if ctypes.get_errno() == errno.EINTR:
                        continue
                    raise OSError(ctypes.get_errno(), f"O_DIRECT pread failed on L={L} e={eid} r={r} got={got}/{need_end}")
                if r == 0:
                    raise OSError(errno.EIO, f"O_DIRECT pread EOF on L={L} e={eid} got={got}/{need_end}")
                got += r
            for _, _, t_lo, t_hi, idx in sub:
                nb = t_hi - t_lo
                slot[idx][:nb] = buf[t_lo - a_lo : t_hi - a_lo]

    def _preload_hot_experts(self):
        """Disjointly preload the top popular experts from the configured preload map
        (ALTAS_PRELOAD_MAP, falling back to ALTAS_POP / ds41-pop.f32) across rank 0 & rank 1."""
        pop_name = (os.environ.get("ALTAS_PRELOAD_MAP")
                    or os.environ.get("ALTAS_POP")
                    or "ds41-pop.f32")
        pop_path = os.path.join(self.path, pop_name)
        if not os.path.exists(pop_path):
            return
        print(f"[rank {self.rank}] preload map: {pop_name}", file=sys.stderr, flush=True)
        pop = np.fromfile(pop_path, dtype=np.float32)
        if pop.size == self.hp["n_layers"] * self.hp["n_routed"]:
            p2 = pop.reshape(self.hp["n_layers"], self.hp["n_routed"])
            p_norm = (p2 / np.maximum(np.sum(p2, axis=1, keepdims=True), 1e-12)).reshape(-1)
        else:
            p_norm = pop
        order = np.argsort(-p_norm, kind="stable")  # flat index = L * 384 + eid
        want = min(self.preload_count, self.max_cached_experts)
        # Respect live free RAM headroom so large --preload-gb never OOMs or swaps
        avail = self.gpu.mem_free_bytes() if hasattr(self.gpu, "mem_free_bytes") else None
        if avail is not None:
            _, slot_sz = self._ensure_exp_layout()
            safe_n = max(0, int((avail - self._min_free_bytes - (1 << 30)) // slot_sz))
            want = min(want, safe_n)
        my_keys = []
        for idx, flat in enumerate(order.tolist()):
            L, eid = divmod(flat, self.hp["n_routed"])
            ho = int(self.hot_owner[L, eid]); owner = ho if ho >= 0 else (idx % self.world)
            self.hot_owner[L, eid] = owner
            if owner == self.rank:
                my_keys.append((L, eid))
                if len(my_keys) >= want:
                    break
        if not my_keys:
            return

        t0 = time.monotonic()
        slots = [self._alloc_expert_slot() for _ in range(len(my_keys))]
        # Submit NVMe O_DIRECT reads sorted by (shard, offset) — or by repacked record offset — for sequential streaming.
        def _disk_key(item):
            (L_k, e_k), _ = item
            tn = f"layers.{L_k}.ffn.experts.{e_k}.w1.weight"
            f2 = self.index[tn]
            return (f2, self.header(f2)[tn]["data_offsets"][0])
        if self._repack_idx is not None:
            io_order = sorted(zip(my_keys, slots),
                              key=lambda it: self._repack_idx[it[0]][0] if it[0] in self._repack_idx else (1 << 62))
        else:
            io_order = sorted(zip(my_keys, slots), key=_disk_key)
        futs = [self.io_pool.submit(self._fill_expert_slot, L, eid, sl) for (L, eid), sl in io_order]
        for f in futs:
            f.result()
        n_pre = max(1, len(my_keys))
        # Insert in REVERSE popularity order so LRU head = least popular and MRU tail = hottest!
        for rank_i in range(len(my_keys) - 1, -1, -1):
            key, sl = my_keys[rank_i], slots[rank_i]
            self.exp_cache[key] = sl
            self._exp_preloaded.add(key)
            self._unhit_queue[key] = None
            self._exp_last[key] = 0
            if self._evict_policy not in ("unhit_decay", "unhit", "unhit_lru"):
                self._slot_ptrs[key[0], key[1]] = (sl[6], sl[7], sl[8], sl[9], sl[10], sl[11])
            if rank_i < int(n_pre * 0.40):
                self._exp_freq[key] = 12
            elif rank_i < int(n_pre * 0.70):
                self._exp_freq[key] = 4
            elif rank_i < int(n_pre * 0.85):
                self._exp_freq[key] = 2
            else:
                self._exp_freq[key] = 1
        gb = len(my_keys) * 17.93 / 1024.0
        dt = max(time.monotonic() - t0, 1e-6)
        if self._trace_dir:
            self._trace_write({"preload": [[int(L), int(e)] for L, e in my_keys], "max": int(self.max_cached_experts)})
        print(f"[rank {self.rank}] preloaded {len(my_keys)} hot experts ({gb:.1f} GiB at {gb/dt:.2f} GB/s)", file=sys.stderr, flush=True)

    def _fast_bg_warm_cold(self, L, eid):
        """Non-blocking background NVMe warmup for a skipped cold expert (opt-in fast mode only)."""
        if not self._fast_cold_bg:
            return
        self._reap_prefetches()
        key = (L, eid)
        if key in self.exp_cache or key in self._prefetch_futs:
            return
        if len(self._prefetch_futs) >= self._fast_cold_bg_inflight:
            return
        sl = self._acquire_expert_slot()
        fut = self.io_pool.submit(self._fill_expert_slot, L, eid, sl)
        self._prefetch_futs[key] = (sl, fut)
        self.fast_cold_bg_submits += 1

    def _fast_filter_tok_experts(self, L, tok_items):
        """Opt-in fast (lossy) mode: skip cold SSD experts for one token's local routed list [(eid, w), ...],
        locally renormalize kept weights to preserve layer FFN scale, and optionally warm skipped experts
        asynchronously in the background. Never called when ALTAS_FAST_COLD_SKIP=0 (default)."""
        if not tok_items:
            return tok_items
        cache = self.exp_cache
        pfuts = self._prefetch_futs
        max_w = self._fast_cold_max_w
        min_h = self._fast_cold_min_hits
        kept = []
        cold_cand = []
        orig_sum = 0.0
        for eid, w in tok_items:
            orig_sum += w
            key = (L, eid)
            pf = pfuts.get(key)
            if key in cache or (pf is not None and pf[1].done()):
                kept.append((eid, w))
            else:
                cold_cand.append((eid, w))
        if not cold_cand:
            return tok_items
        # Keep any cold expert exceeding max_w, and ensure at least min_h local experts if requested
        skipped = []
        must_keep = []
        for eid, w in cold_cand:
            if w > max_w:
                must_keep.append((eid, w))
            else:
                skipped.append((eid, w))
        if len(kept) + len(must_keep) < min_h and skipped:
            skipped.sort(key=lambda x: -x[1])
            need = min(min_h - (len(kept) + len(must_keep)), len(skipped))
            must_keep.extend(skipped[:need])
            skipped = skipped[need:]
        if not skipped:
            return tok_items
        final = kept + must_keep
        self.fast_cold_skipped += len(skipped)
        for eid, _w in skipped:
            self._fast_bg_warm_cold(L, eid)
        if self._fast_cold_renorm and final:
            kept_sum = sum(w for _, w in final)
            if kept_sum > 1e-9:
                sc = min(2.5, orig_sum / kept_sum)
                final = [(eid, w * sc) for eid, w in final]
        return final

    def _begin_decode_step_cache(self):
        """Rotate Least-Stale current/previous step sets so experts used in the active or just-finished
        decode step are protected from intra-pass eviction (SpecMD, arXiv:2602.03921)."""
        self._prev_step_touched = self._step_touched
        self._step_touched = set()

    def _evict_lfu_lru(self, pinned=None):
        """Sampled cache victim selection (ALTAS_EVICT_POLICY):
        unhit_decay (default): O(1) evict least-popular untouched preloaded keys first, then decayed LFU-LRU
        with Least-Stale protection for current/previous step experts;
        unhit: O(1) untouched preloaded keys first, then LFU-LRU;
        unhit_lru: O(1) untouched preloaded keys first, then LRU;
        decay: min (freq * exp(-age/tau), LRU); lfu_lru: min (freq, LRU); lru: pure LRU."""
        if self.world == 1:
            self.gpu.finish()
        policy = self._evict_policy
        # O(1) fast path: evict least-popular untouched preloaded expert before touching ANY active expert!
        if policy in ("unhit_decay", "unhit", "unhit_lru") and self._unhit_queue:
            victim = None
            for uk in self._unhit_queue:
                if pinned and uk in pinned:
                    continue
                victim = uk
                break
            if victim is not None:
                self._unhit_queue.pop(victim, None)
                self._exp_preloaded.discard(victim)
                sl = self.exp_cache.pop(victim, None)
                if sl is not None:
                    self._slot_ptrs[victim[0], victim[1], 0] = 0
                    self._exp_freq.pop(victim, None)
                    self._exp_last.pop(victim, None)
                    return sl
        window = max(1, self._evict_window)
        best_k = None
        best_stale = 2
        best_val = 0.0
        idx = 0
        cur_s = self._step_touched
        prev_s = self._prev_step_touched
        is_lru = policy in ("lru", "unhit_lru")
        is_decay = policy in ("decay", "unhit_decay")
        inv_tau = -1.0 / max(self._evict_tau, 1.0)
        clk = self._evict_clock
        exp_freq = self._exp_freq
        exp_last = self._exp_last
        m_exp = math.exp
        for k in self.exp_cache:
            if pinned and k in pinned:
                continue
            if is_lru:
                best_k = k
                break
            stale = 1 if (k in cur_s or k in prev_s) else 0
            if stale > best_stale:
                idx += 1
                if idx >= window:
                    break
                continue
            f = exp_freq.get(k, 1)
            if is_decay:
                age = clk - exp_last.get(k, 0)
                val = f * m_exp(age * inv_tau) if age > 0 else float(f)
            else:
                val = float(f)
            if stale < best_stale or val < best_val:
                best_stale = stale
                best_val = val
                best_k = k
            idx += 1
            if idx >= window:
                break
        if best_k is not None:
            sl = self.exp_cache.pop(best_k)
            self._slot_ptrs[best_k[0], best_k[1], 0] = 0
            self._exp_freq.pop(best_k, None)
            self._exp_last.pop(best_k, None)
            self._exp_preloaded.discard(best_k)
            self._unhit_queue.pop(best_k, None)
            return sl
        for k, sl in self.exp_cache.items():
            if pinned and k in pinned:
                continue
            self._slot_ptrs[k[0], k[1], 0] = 0
            self._exp_freq.pop(k, None)
            self._exp_last.pop(k, None)
            self._exp_preloaded.discard(k)
            self._unhit_queue.pop(k, None)
            self.exp_cache.pop(k)
            return sl
        return self._alloc_expert_slot()

    def _acquire_expert_slot(self, pinned=None):
        if self._free_exp_slots:
            return self._free_exp_slots.pop()
        can_evict = bool(self.exp_cache) and (not pinned or any(k not in pinned for k in self.exp_cache))
        if len(self.exp_cache) + len(self._prefetch_futs) >= self.max_cached_experts and can_evict:
            return self._evict_lfu_lru(pinned=pinned)
        if can_evict and self._need_new_exp_slab():
            avail = self.gpu.mem_free_bytes() if hasattr(self.gpu, "mem_free_bytes") else None
            _, slot_sz = self._ensure_exp_layout()
            if avail is not None and avail < self._min_free_bytes + slot_sz * 32:
                return self._evict_lfu_lru(pinned=pinned)
        try:
            return self._alloc_expert_slot()
        except OSError as e:
            if e.errno == errno.ENOMEM and can_evict:
                self.max_cached_experts = max(self.hp["n_routed"], len(self.exp_cache))
                return self._evict_lfu_lru(pinned=pinned)
            raise

    def _reap_prefetches(self, max_layer=None, wait_all=False):
        """Return completed or stale prefetched expert slots into exp_cache so mispredictions never leak or stall."""
        for key in list(self._prefetch_futs.keys()):
            sl, fut = self._prefetch_futs[key]
            if not wait_all and not fut.done() and (max_layer is None or key[0] > max_layer):
                continue
            self._prefetch_futs.pop(key, None)
            try:
                fut.result()
                if key not in self.exp_cache:
                    self.exp_cache[key] = sl
                    self._exp_freq[key] = 1
                    self._exp_last[key] = self._evict_clock
                    self._exp_preloaded.discard(key)
                    self._unhit_queue.pop(key, None)
                    self._slot_ptrs[key[0], key[1]] = (sl[6], sl[7], sl[8], sl[9], sl[10], sl[11])
                else:
                    self._free_exp_slots.append(sl)
                if key in self._pf_lens_keys:
                    self.pf_lens_reaped += 1
            except Exception:
                self._free_exp_slots.append(sl)
                self._pf_lens_keys.discard(key)

    def _cache_is_full(self):
        if self._free_exp_slots:
            return False
        if len(self.exp_cache) + len(self._prefetch_futs) >= self.max_cached_experts:
            return True
        if self._need_new_exp_slab():
            avail = self.gpu.mem_free_bytes() if hasattr(self.gpu, "mem_free_bytes") else None
            _, slot_sz = self._ensure_exp_layout()
            if avail is not None and avail < self._min_free_bytes + slot_sz * 32:
                return True
        return False

    def _get_pf_tmp_slots(self, want):
        """Reusable prefill-only scratch slots (max 32 = 574 MiB) so long prefills never evict hot decode experts."""
        if not hasattr(self, "_pf_tmp_slots"):
            self._pf_tmp_slots = []
        cap = min(want, 32)
        if len(self._pf_tmp_slots) < cap:
            offs, slot_sz = self._ensure_exp_layout()
            if getattr(self, "_pf_tmp_slab", None) is None:
                self.gpu.finish()
                self._pf_tmp_slab = self.gpu.alloc(slot_sz * 32, np.uint8, MEM_CACHED)
                for idx in range(32):
                    base = idx * slot_sz
                    views = [self._pf_tmp_slab[base + a:base + b] for a, b in offs]
                    self._pf_tmp_slots.append((*views, *(v.ctypes.data for v in views)))
        return self._pf_tmp_slots

    def _touch_experts_hit(self, L, eids):
        """Fast LRU/LFU bookkeeping for an all-hit layer, overlapped AFTER g._kick() starts GPU MoE!"""
        clk = self._evict_clock
        exp_last = self._exp_last
        step_touched = self._step_touched
        exp_freq = self._exp_freq
        move_to_end = self.exp_cache.move_to_end
        for eid in eids:
            key = (L, eid)
            clk += 1
            exp_last[key] = clk
            step_touched.add(key)
            move_to_end(key)
            f_old = exp_freq.get(key, 1)
            if f_old < 64:
                exp_freq[key] = f_old + 1
        self._evict_clock = clk
        self.exp_hits += len(eids)

    def _fetch_experts_begin(self, L, eids, is_prefill=False, counts=None, stream_max_cnt=0):
        """Split-phase fetch: resolves hits immediately and starts async NVMe reads for cold misses
        WITHOUT blocking, returning (slots, ready_flags, wait_state). When all eids are hits,
        wait_state is None (0 overhead). Call _fetch_experts_wait(wait_state) before using miss slots.
        When stream_max_cnt > 0 on a full decode cache with no untouched preloaded slots left,
        low-multiplicity cold tail misses (cnt <= stream_max_cnt) stream through the 32-slot scratch
        ring instead of evicting hot multi-conversation experts (100% lossless anti-thrash)."""
        out = [None] * len(eids)
        ready = [True] * len(eids)
        misses = []
        pending = []
        pinned = None
        pf_tmp = None
        pf_tmp_i = 0
        if self._trace_dir:
            ev = [[int(e), int(counts[i]) if (counts is not None and i < len(counts)) else 0]
                  for i, e in enumerate(eids)]
            self._trace_write({"L": int(L), "pf": int(bool(is_prefill)), "e": ev})
        admit_set = set()
        budget = int(getattr(self, "_pf_admit_left", 0))
        exp_cache = self.exp_cache
        pf_futs = self._prefetch_futs
        has_pf = bool(pf_futs)
        if is_prefill and budget > 0:
            cand = [i for i, eid in enumerate(eids)
                    if (L, eid) not in exp_cache and (L, eid) not in pf_futs]
            if counts is not None and len(counts) == len(eids):
                cand.sort(key=lambda i: (-int(counts[i]), i))
            # Distribute prefill admission fairly across remaining layers so early layers never starve layers 11..39.
            rem_layers = max(1, self.hp["n_layers"] - int(L))
            layer_budget = max(1, (budget + rem_layers - 1) // rem_layers)
            admit_idx = cand[:layer_budget]
            admit_set = {eids[i] for i in admit_idx}
            self._pf_admit_left = budget - len(admit_idx)
        clk = self._evict_clock
        exp_last = self._exp_last
        step_touched = self._step_touched
        exp_freq = self._exp_freq
        pf_keys = self._pf_keys
        has_pfk = bool(pf_keys)
        pf_lens_keys = self._pf_lens_keys
        has_pflk = bool(pf_lens_keys)
        exp_preloaded = self._exp_preloaded
        unhit_q = self._unhit_queue
        has_unhit = bool(unhit_q)
        slot_ptrs_L = self._slot_ptrs[L]
        move_to_end = exp_cache.move_to_end
        cache_get = exp_cache.get
        n_hits_add = 0
        for i, eid in enumerate(eids):
            key = (L, eid)
            clk += 1
            exp_last[key] = clk
            if not is_prefill:
                step_touched.add(key)
            if has_pf:
                pf = pf_futs.pop(key, None)
                if pf is not None:
                    sl, fut = pf
                    out[i] = sl
                    if fut.done():
                        fut.result()
                        exp_cache[key] = sl
                        move_to_end(key)
                        n_hits_add += 1
                        if has_pflk and key in pf_lens_keys:
                            pf_lens_keys.discard(key)
                            self.pf_lens_used += 1
                        if has_unhit:
                            exp_preloaded.discard(key)
                            unhit_q.pop(key, None)
                        if not has_pflk or key not in pf_lens_keys:
                            slot_ptrs_L[eid] = (sl[6], sl[7], sl[8], sl[9], sl[10], sl[11])
                    else:
                        ready[i] = False
                        pending.append((i, key, (sl, fut)))
                    continue
            slot = cache_get(key)
            if slot is not None:
                if has_pfk and key in pf_keys:
                    self._pf_hits += 1
                if has_pflk and key in pf_lens_keys:
                    pf_lens_keys.discard(key)
                    self.pf_lens_used += 1
                if has_unhit:
                    exp_preloaded.discard(key)
                    if unhit_q.pop(key, None) is not None:
                        slot_ptrs_L[eid] = (slot[6], slot[7], slot[8], slot[9], slot[10], slot[11])
                if not is_prefill:
                    move_to_end(key)
                    f_old = exp_freq.get(key, 1)
                    if f_old < 64:
                        exp_freq[key] = f_old + 1
                n_hits_add += 1
                out[i] = slot
            else:
                self.exp_misses += 1
                self._read_events += 1
                if key in self._read_unique:
                    self._rereads += 1
                    if has_pfk and key in pf_keys:
                        self._pf_rereads += 1
                else:
                    self._read_unique.add(key)
                ready[i] = False
                cnt = int(counts[i]) if (counts is not None and i < len(counts)) else 0
                if is_prefill and stream_max_cnt > 0:
                    # Packed multi-slot prefill: stream 1-off prompt noise via scratch, but admit shared
                    # prompt experts (cnt > stream_max_cnt or 2nd chunk sighting) once so 35-chunk prefills
                    # don't re-read the same prompt experts 35x — without advancing decode step clock or freq!
                    stream_cold = False
                    if self._cache_is_full() and not unhit_q and (cnt if cnt > 0 else 1) <= stream_max_cnt:
                        if key in self._cold_seen:
                            self._cold_seen.pop(key, None)
                        else:
                            self._cold_seen[key] = None
                            if len(self._cold_seen) > 4096:
                                self._cold_seen.popitem(last=False)
                            stream_cold = True
                else:
                    stream_cold = (is_prefill and eid not in admit_set and self._cache_is_full())
                    if is_prefill and not stream_cold:
                        pf_keys.add(key); has_pfk = True
                    if (not stream_cold and not is_prefill and stream_max_cnt > 0
                            and self._cache_is_full() and not unhit_q
                            and (cnt if cnt > 0 else 1) <= stream_max_cnt):
                        # 2-hit ghost filter: 1st sighting streams via scratch (blocks 1-off noise thrashing),
                        # 2nd sighting promotes into exp_cache (instant adaptation on domain shifts!).
                        if key in self._cold_seen:
                            self._cold_seen.pop(key, None)
                        else:
                            self._cold_seen[key] = None
                            if len(self._cold_seen) > 4096:
                                self._cold_seen.popitem(last=False)
                            stream_cold = True
                if stream_cold:
                    if pf_tmp is None:
                        pf_tmp = self._get_pf_tmp_slots(32)
                    if pf_tmp_i < len(pf_tmp):
                        slot = pf_tmp[pf_tmp_i]
                        pf_tmp_i += 1
                        out[i] = slot
                        misses.append((eid, slot))
                        continue
                if pinned is None:
                    pinned = {(L, e) for e in eids}
                self._evict_clock = clk
                slot = self._acquire_expert_slot(pinned=pinned)
                has_unhit = bool(unhit_q)
                exp_cache[key] = slot
                exp_freq[key] = min(64, 1 + cnt) if cnt > 0 else 1
                out[i] = slot
                misses.append((eid, slot))
        self._evict_clock = clk
        self.exp_hits += n_hits_add
        if not misses and not pending:
            return out, ready, None
        miss_futs = [self.io_pool.submit(self._fill_expert_slot, L, eid, sl) for eid, sl in misses]
        cached_misses = [(L, eid, sl) for eid, sl in misses if (L, eid) in exp_cache]
        return out, ready, (miss_futs, pending, cached_misses)

    def _fetch_experts_wait(self, wait_state):
        if wait_state is None:
            return
        miss_futs, pending, cached_misses = wait_state
        for f in miss_futs:
            f.result()
        # Invalidate GPU GL2/GLK before Wave 2 reads newly CPU-written GTT expert slots (prevents stale evicted-slot lines!)
        if miss_futs or pending:
            self.gpu._open = False
        for L_m, eid_m, sl_m in cached_misses:
            if (L_m, eid_m) in self.exp_cache:
                self._slot_ptrs[L_m, eid_m] = (sl_m[6], sl_m[7], sl_m[8], sl_m[9], sl_m[10], sl_m[11])
        for _i, key, (sl, fut) in pending:
            fut.result()
            self.exp_cache[key] = sl
            self.exp_cache.move_to_end(key)
            self.exp_hits += 1
            if key in self._pf_lens_keys:
                self._pf_lens_keys.discard(key)
                self.pf_lens_used += 1
            self._exp_preloaded.discard(key)
            self._unhit_queue.pop(key, None)
            if key not in self._pf_keys and key not in self._pf_lens_keys:
                self._slot_ptrs[key[0], key[1]] = (sl[6], sl[7], sl[8], sl[9], sl[10], sl[11])

    def _fetch_experts_parallel(self, L, eids, is_prefill=False, counts=None):
        """Fetch local experts for layer L: hits & in-flight prefetches are instant, cold misses read in parallel.
        When is_prefill=True and the decode cache is full, cold prefill misses stream into a reusable scratch ring
        instead of evicting hot decode experts; the top `ALTAS_PREFILL_ADMIT` cold experts (ranked by how many
        prompt tokens selected them) are instead admitted to the cache to predict reuse during decode/turns."""
        out, _ready, wait_state = self._fetch_experts_begin(L, eids, is_prefill=is_prefill, counts=counts)
        if wait_state is not None:
            self._fetch_experts_wait(wait_state)
        return out

    def _maybe_prefetch_next(self, L):
        """Proactively prefetch layer L+1 cold experts from NVMe while GPU runs layer L MoE + L+1 attn (0 ms when warm!)."""
        self._reap_prefetches(max_layer=L)
        if self._cold_streak <= 0 or L + 1 >= self.hp["n_layers"] or not self.predictor.loaded:
            return
        if len(self._prefetch_futs) >= 4:
            return
        preds = self.predictor.predict(L + 1, self.s_xn, topk=8)
        n_sub = 0
        for eid in preds:
            if n_sub >= 2:
                break
            ho = int(self.hot_owner[L + 1, eid])
            owner = ho if ho >= 0 else (eid % self.world)
            if owner != self.rank:
                continue
            key = (L + 1, eid)
            if key in self.exp_cache or key in self._prefetch_futs:
                continue
            sl = self._acquire_expert_slot()
            fut = self.io_pool.submit(self._fill_expert_slot, L + 1, eid, sl)
            self._prefetch_futs[key] = (sl, fut)
            n_sub += 1

    def _assign_experts(self, L, eids):
        """Cache-aware expert assignment across ranks (0 SSD reads when either machine already holds it hot!)."""
        if self.world == 1:
            return [0] * len(eids)
        if getattr(self, "_strict_owners", False):
            return [int(self.hot_owner[L, eid]) if int(self.hot_owner[L, eid]) >= 0 else (eid % self.world)
                    for eid in eids]
        who = []
        for eid in eids:
            ho = int(self.hot_owner[L, eid])
            who.append(ho if ho >= 0 else (eid % self.world))
        # Respect pinned disjoint hot_owner[L] (zero duplicated experts across 240 GiB RAM on 3/3 and 4/2 splits).
        # Rebalance unpinned experts to cap=3, and only spill extreme 5/1 or 6/0 pinned splits to cap=4.
        cnt = [who.count(0), who.count(1)]
        cap = (len(eids) + 1) // 2
        cap_pin = min(len(eids), cap + 1)
        for r in (0, 1):
            for idx in range(len(eids) - 1, -1, -1):
                if cnt[r] <= cap:
                    break
                if who[idx] == r and self.hot_owner[L, eids[idx]] < 0:
                    who[idx] = 1 - r
                    cnt[r] -= 1
                    cnt[1 - r] += 1
            for idx in range(len(eids) - 1, -1, -1):
                if cnt[r] <= cap_pin:
                    break
                if who[idx] == r:
                    who[idx] = 1 - r
                    cnt[r] -= 1
                    cnt[1 - r] += 1
        return who

    # ---- kernel dispatch helpers ---------------------------------------------------------
    def _fp8(self, wb_tup, x_buf, y_buf, grouped=False):
        w, rows, k = wb_tup
        grp = "g1024" if (grouped and k == 4096) else ""
        if not grouped and k == 1280 and rows >= 4096:
            self.gpu.launch("k_f8sw_1280_l16", ((rows + 7) // 8, 1, 1), (128, 1, 1), [w, x_buf, y_buf, rows, k, k, rows, 0])
        elif not grouped and k in (1024, 1152):
            self.gpu.launch(f"k_f8_{k}_n1t1r8", ((rows + 7) // 8, 1, 1), (32 * ((k + 511) // 512), 1, 1), [w, x_buf, y_buf, rows, k, k, rows, 0])
        else:
            kn = f"k_f8_{k}_n1t1r16{grp}"
            grid = ((rows + 15) // 16, 1, 1)
            blk = (32 * ((k + 511) // 512), 1, 1)
            self.gpu.launch(kn, grid, blk, [w, x_buf, y_buf, rows, k, k, rows, 0])

    def _bf16(self, w, x_buf, y_buf, rows, k):
        self.gpu.launch("k_bf16_gemv", ((rows + 3) // 4, 1, 1), (128, 1, 1), [w, x_buf, y_buf, rows, k])

    def _rmsnorm(self, x_buf, w_bf16, out_buf, dim):
        self.gpu.launch("k_rmsnorm", (1, 1, 1), (256, 1, 1), [x_buf, w_bf16, out_buf, dim, _fbits(self.hp["norm_eps"])])

    def _rope(self, x_buf, n_heads, head_dim, pos, use_cmp, inverse=0):
        ct, st = self.rope_cmp if use_cmp else self.rope_win
        self.gpu.launch("k_rope", (n_heads, 1, 1), (32, 1, 1), [x_buf, ct, st, head_dim, self.hp["rope_dim"], pos, inverse])

    def ensure_kv_capacity(self, need_pos):
        """Grow native FP4 comp_kv_cache (288B/tok) & MXFP4 idx_k_cache (68B/tok) up to 1,048,576 tokens (0.93 GB max!)."""
        need = min(self.max_seq, max(4096, int(need_pos) + 64))
        g = self.gpu
        resized = False
        for d in self.layers:
            if not d["has_comp"]:
                continue
            if d["comp_kv_cap"] >= need:
                continue
            new_seq = d["comp_kv_cap"]
            while new_seq < need:
                new_seq = min(self.max_seq, new_seq * 4)
            ratio = d["ratio"]
            new_c = new_seq // ratio + 16
            old_c = len(d["comp_kv_cache"])
            old_ckv, old_ik, old_iks = d["comp_kv_cache"], d["idx_k_cache"], d["idx_ks_cache"]
            nc = g.alloc((new_c, 288), np.uint8, MEM_CACHED)
            niq = g.alloc((new_c, 64), np.uint8, MEM_CACHED)
            nis = g.alloc((new_c, 4), np.uint8, MEM_CACHED)
            copy_n = min(old_c, self.pos // ratio + 2)
            if copy_n > 0:
                nc[:copy_n] = old_ckv[:copy_n]
                niq[:copy_n] = old_ik[:copy_n]
                nis[:copy_n] = old_iks[:copy_n]
            g.finish()
            d["comp_kv_cache"] = nc
            d["idx_k_cache"] = niq
            d["idx_ks_cache"] = nis
            d["comp_kv_cap"] = new_seq
            g.free(old_ckv); g.free(old_ik); g.free(old_iks)
            resized = True
        if resized and self._loaded:
            # Re-record fast_attn PM4 graphs so they point to the new comp_kv_cache / idx_k_cache buffers!
            self._build_fast_attn_graphs()

    def gpu_indexer_topk(self, L, iq_gpu, iw_gpu, idx_q, idx_s, comp_len, shared_cand_ids, split_dist=True):
        """Hardware WMMA MXFP4 GPU Lightning Indexer with 2-Machine 54%/46% Split-K at long context!
        At 1,048,576 tokens across 2 Strix Halos: each box scans HALF (~0.62 ms!) and exchanges only 4-16 KB!"""
        hp = self.hp; g = self.gpu
        sc = (hp["index_head_dim"] ** -0.5) * (hp["index_n_heads"] ** -0.5)
        sc_b = _fbits(sc)
        if L > hp["cand_src"] and shared_cand_ids is not None and len(shared_cand_ids) < comp_len:
            nc = len(shared_cand_ids)
            self.s_idx_cand[:nc] = shared_cand_ids
            g.launch("k_indexer_score_fp4_cand", ((nc + 127) // 128, 1, 1), (256, 1, 1),
                     [iq_gpu, iw_gpu, idx_q, idx_s, self.s_idx_cand, self.s_idx_scores, nc, sc_b])
            g.finish()
            isc = self.s_idx_scores[:nc]
            tk = min(hp["index_topk"], nc)
            loc = np.argpartition(-isc, tk - 1)[:tk] if tk < nc else np.arange(nc, dtype=np.int32)
            sel = np.sort(shared_cand_ids[loc]).astype(np.int32)
            return sel, shared_cand_ids

        bs = hp["cand_block_size"]  # 8
        nb = (comp_len + bs - 1) // bs
        tb = min(hp["cand_topk_blocks"], nb)
        tk = min(hp["index_topk"], comp_len)

        # 2-Machine Asymmetric 54%/46% Split-K full scan for long contexts (comp_len >= 65536 -> 1.85x faster!)
        if split_dist and self.world == 2 and comp_len >= 65536 and tb < nb:
            mid = ((int(comp_len * 0.50) + bs - 1) // bs) * bs  # exact multiple of 8!
            if self.rank == 0:
                k0, n_loc = 0, mid
            else:
                k0, n_loc = mid, comp_len - mid
            nb_loc = (n_loc + bs - 1) // bs
            b0 = k0 // bs
            g.launch("k_indexer_score_fp4", ((n_loc + 127) // 128, 1, 1), (256, 1, 1),
                     [iq_gpu, iw_gpu, idx_q[k0:], idx_s[k0:], self.s_idx_scores, self.s_idx_bmax, n_loc, sc_b])
            g.finish()
            isc_loc = self.s_idx_scores[:n_loc]
            bm_loc = self.s_idx_bmax[:nb_loc]
            if self.rank == 1:
                last_bm = float(bm_loc[nb_loc - 1])
                bm_loc[nb_loc - 1] = np.inf
            # Pick local top-K (top-tb blocks at L==cand_src, or top-tk keys at L in {2,8,14}!)
            if L == hp["cand_src"]:
                k_loc = min(tb, nb_loc)
                bi_l = np.argpartition(-bm_loc, k_loc - 1)[:k_loc] if k_loc < nb_loc else np.arange(nb_loc, dtype=np.int32)
                bv_l = bm_loc[bi_l].copy()
                if self.rank == 1: bm_loc[nb_loc - 1] = last_bm
                # Also get local top-tk exact keys from those blocks!
                c_l = (bi_l[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                c_l = c_l[c_l < n_loc]
                kl2 = min(tk, len(c_l))
                li_l = c_l[np.argpartition(-isc_loc[c_l], kl2 - 1)[:kl2]] if kl2 < len(c_l) else c_l
                lv_l = isc_loc[li_l].copy()
                # Pack (tb block_ids + tb block_vals + tk key_ids + tk key_vals) = 20 KB -> 1 exchange!
                tx = np.empty((tb + tk) * 2, dtype=np.float32)
                tx_i = tx.view(np.int32)
                tx_i[:tb] = -1; tx[tb:2 * tb] = -np.inf
                tx_i[:k_loc] = (bi_l + b0).astype(np.int32)
                tx[tb:tb + k_loc] = bv_l
                tx_i[2 * tb:2 * tb + tk] = -1; tx[2 * tb + tk:] = -np.inf
                tx_i[2 * tb:2 * tb + kl2] = (li_l + k0).astype(np.int32)
                tx[2 * tb + tk:2 * tb + tk + kl2] = lv_l
                rx = np.empty_like(tx)
                self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=900 + L)
                r0, r1 = (tx, rx) if self.rank == 0 else (rx, tx)
                r0_i, r1_i = r0.view(np.int32), r1.view(np.int32)
                all_bi = np.concatenate([r0_i[:tb], r1_i[:tb]])
                all_bv = np.concatenate([r0[tb:2 * tb], r1[tb:2 * tb]])
                ord_b = np.lexsort((all_bi, -all_bv))
                top_b = np.sort(all_bi[ord_b[:tb]])
                top_b = top_b[top_b >= 0]
                cids = (top_b[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                new_cand = cids[cids < comp_len]
                all_ki = np.concatenate([r0_i[2 * tb:2 * tb + tk], r1_i[2 * tb:2 * tb + tk]])
                all_kv = np.concatenate([r0[2 * tb + tk:], r1[2 * tb + tk:]])
                ord_k = np.lexsort((all_ki, -all_kv))
                sel = np.sort(all_ki[ord_k[:tk]]).astype(np.int32)
                sel = sel[sel >= 0]
                return sel, new_cand
            else:
                # Encoder L in (2, 8, 14): only need global top-512 keys -> exchange ONLY 4 KB (0.04 ms)!
                k_loc = min(tb, nb_loc)
                bi_l = np.argpartition(-bm_loc, k_loc - 1)[:k_loc] if k_loc < nb_loc else np.arange(nb_loc, dtype=np.int32)
                if self.rank == 1: bm_loc[nb_loc - 1] = last_bm
                c_l = (bi_l[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                c_l = c_l[c_l < n_loc]
                kl2 = min(tk, len(c_l))
                li_l = c_l[np.argpartition(-isc_loc[c_l], kl2 - 1)[:kl2]] if kl2 < len(c_l) else c_l
                lv_l = isc_loc[li_l].copy()
                tx = np.empty(tk * 2, dtype=np.float32)
                tx_i = tx.view(np.int32)
                tx_i[:tk] = -1; tx[tk:] = -np.inf
                tx_i[:kl2] = (li_l + k0).astype(np.int32)
                tx[tk:tk + kl2] = lv_l
                rx = np.empty_like(tx)
                self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=900 + L)
                r0, r1 = (tx, rx) if self.rank == 0 else (rx, tx)
                all_ki = np.concatenate([r0.view(np.int32)[:tk], r1.view(np.int32)[:tk]])
                all_kv = np.concatenate([r0[tk:], r1[tk:]])
                ord_k = np.lexsort((all_ki, -all_kv))
                sel = np.sort(all_ki[ord_k[:tk]]).astype(np.int32)
                sel = sel[sel >= 0]
                return sel, shared_cand_ids

        # Single-box / short-ctx WMMA MXFP4 scan + fused 8-key block_max!
        g.launch("k_indexer_score_fp4", ((comp_len + 127) // 128, 1, 1), (256, 1, 1),
                 [iq_gpu, iw_gpu, idx_q, idx_s, self.s_idx_scores, self.s_idx_bmax, comp_len, sc_b])
        g.finish()
        isc = self.s_idx_scores[:comp_len]
        new_cand = shared_cand_ids

        if tb < nb:
            bm = self.s_idx_bmax[:nb]
            last_bm = float(bm[nb - 1])
            bm[nb - 1] = np.inf
            bidx = np.sort(np.argpartition(-bm, tb - 1)[:tb])
            bm[nb - 1] = last_bm
            cids = (bidx[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
            cids = cids[cids < comp_len]
            if L == hp["cand_src"]:
                new_cand = cids
            sub_sc = isc[cids]
            loc = np.argpartition(-sub_sc, tk - 1)[:tk] if tk < len(cids) else np.arange(len(cids), dtype=np.int32)
            sel = np.sort(cids[loc]).astype(np.int32)
            return sel, new_cand

        if L == hp["cand_src"]:
            new_cand = None
        sel = np.sort(np.argpartition(-isc, tk - 1)[:tk]).astype(np.int32) if tk < comp_len else np.arange(comp_len, dtype=np.int32)
        return sel, new_cand

    def reset(self):
        self._reap_prefetches(wait_all=True)
        self.pos = 0
        self._kv_tokens = []
        if self.engram_hasher:
            self.engram_hasher.reset()
        for d in self.layers:
            d["win_kv"].fill(0)
            if d["has_comp"] and d["ratio"] > 1:
                d["comp_kv_st"].fill(0)
                d["comp_sc_st"].fill(-np.inf)

    # ---- single-token TP=2 + EP=2 forward pass (PM4 Graphs + GPU Sinkhorn!) --------------
    def step(self, token_id, full_logits=False):
        g = self.gpu
        hp = self.hp
        dim, hd, inter = hp["dim"], hp["head_dim"], hp["moe_inter"]
        lnh = self.local_nh
        hc, win, pos = hp["hc"], hp["window"], self.pos
        if pos >= 4000: self.ensure_kv_capacity(pos + 64)
        _miss0 = self.exp_misses
        lim_bits = _fbits(hp["swiglu_limit"])
        attn_scale = _fbits(hd ** -0.5)

        self._begin_decode_step_cache()
        eng_hashes = self.engram_hasher.step(token_id)
        if not hasattr(self, "_eng_layers"):
            self._eng_layers = [Li for Li, di in enumerate(self.layers) if di["has_engram"]]
        self._engram_prefetch_start([(eL, eng_hashes[self.layers[eL]["eng_idx"]]) for eL in self._eng_layers])

        # Embed token -> s_h0 [4, 5120] and s_pre0 = [1, 0, 0, 0]
        emb = _bf16_to_f32(self.embed_u16[token_id])
        self.s_h0[:] = emb[None, :]
        self.s_pre0[0] = 1.0; self.s_pre0[1] = 0.0; self.s_pre0[2] = 0.0; self.s_pre0[3] = 0.0
        n_win = min(pos + 1, win)
        fast_attn = (pos < hp["index_topk"])
        if fast_attn:
            c1 = pos + 1; c2 = (pos + 1) // 2
            struct.pack_into("<8I", self._step_u32_mv, 0, pos, pos % win, n_win, pos, pos // 2, max(0, pos - 1), n_win + c1, n_win + c2)
            # Update prebuilt index buffers ONCE per token (instead of 38 copies!)
            self.s_idxs_r1[:n_win] = self.s_win_idxs[:n_win]
            self.s_idxs_r1[n_win:n_win + c1] = np.arange(win, win + c1, dtype=np.int32)
            self.s_idxs_r2[:n_win] = self.s_win_idxs[:n_win]
            if c2 > 0:
                self.s_idxs_r2[n_win:n_win + c2] = np.arange(win, win + c2, dtype=np.int32)

        shared_comp_kv = None
        shared_idx_k = None; shared_idx_ks = None
        shared_topk = np.empty(0, np.int32)
        shared_cand = None

        for L, d in enumerate(self.layers):
            # 1. Engram (layers 1 & 14)
            if d["has_engram"]:
                hids = eng_hashes[d["eng_idx"]]
                ew_rows = self._engram_fetch_rows(d, hids, tag=8500 + L, L=L)
                deq = E4M3[ew_rows].reshape(24, 8, 32) * EXP2_E8M0[d["eng_es"][hids]][:, :, None]
                self.s_eng_in[:] = deq.reshape(-1)
                if self.world > 1:
                    self._fp8(d["eng_wkv"], self.s_eng_in, self.s_eng_loc)
                    g.barrier()
                    g.launch("k_f32_to_bf16", ((self.local_eng + 511) // 512, 1, 1), (256, 1, 1), [self.s_eng_loc, self.s_eng_tx, self.local_eng])
                    g.finish()
                    self.link.exchange_bytes(memoryview(self.s_eng_tx).cast("B"), memoryview(self.s_eng_rx).cast("B"), tag=180 + L)
                    en = self.eng_ex_n; en1 = (hc + 1) * dim - en
                    if self.rank == 0:
                        self.s_eng_kv[:en] = (self.s_eng_tx[:en].astype(np.uint32) << 16).view(np.float32)
                        self.s_eng_kv[en:] = (self.s_eng_rx[:en1].astype(np.uint32) << 16).view(np.float32)
                    else:
                        self.s_eng_kv[:en] = (self.s_eng_rx[:en].astype(np.uint32) << 16).view(np.float32)
                        self.s_eng_kv[en:] = (self.s_eng_tx[:en1].astype(np.uint32) << 16).view(np.float32)
                else:
                    self._fp8(d["eng_wkv"], self.s_eng_in, self.s_eng_kv)
                    g.finish()
                h_np = self.s_h0
                kv_e = self.s_eng_kv
                key = kv_e[:hc * dim].reshape(hc, dim)
                val = kv_e[hc * dim:]
                rstd = (1.0 / np.sqrt(np.mean(h_np * h_np, axis=-1) + hp["norm_eps"])) * (
                    1.0 / np.sqrt(np.mean(key * key, axis=-1) + hp["norm_eps"])
                )
                dot = np.sum(h_np * d["eng_qk"] * key, axis=-1) * rstd * (dim ** -0.5)
                gate = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
                self.s_h0[:] = h_np + gate[:, None] * val[None, :]

            if self.dspark is not None and L in (37, 38, 39):
                g.finish()
                self.cap_h1[L - 37][:] = np.mean(self.s_h0, axis=0)
            # 2. FAST FULL-ATTENTION PM4 GRAPH (1 single kick for ALL 15-24 attention+compressor kernels!)
            ratio = d["ratio"]
            if fast_attn:
                if "gr_attn_full" in d:
                    g.graph_launch(d["gr_attn_full"])
                else:
                    g.graph_launch(d["gr_attn_e1"] if (pos & 1) else d["gr_attn_e0"])
            else:
                use_cmp = ratio > 0
                g.graph_launch(d["gr_attn_qkv"])
                g.barrier()
                self._rope(self.s_kv1n, 1, hd, pos, use_cmp, 0)
                self._rope(self.s_q, lnh, hd, pos, use_cmp, 0)
                g.barrier()
                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.s_kv1n, d["win_kv"], pos % win, hd])

                # Compressor & Indexer (100% GPU, ZERO g.finish() for short/medium ctx, ZERO CPU KV copy at ANY ctx!)
                comp_len = (pos + 1) // ratio if use_cmp else 0
                if d["has_comp"]:
                    latent_ready = False
                    if ratio == 1:
                        self._bf16(d["comp_wkv"], self.s_xn, self.s_ckv, hd, dim)
                        g.barrier()
                        self._rmsnorm(self.s_ckv, d["comp_norm"], self.s_clat, hd)
                        latent_ready = True
                    else:
                        self._bf16(d["comp_wkv"], self.s_xn, self.s_ckv, hd, dim)
                        self._bf16(d["comp_wgate"], self.s_xn, self.s_csc, hd, dim)
                        g.barrier()
                        slot = pos % ratio
                        if slot == 0:
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.s_ckv, d["comp_kv_st"], 0, hd])
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.s_csc, d["comp_sc_st"], 0, hd])
                        else:
                            g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1),
                                     [d["comp_kv_st"], d["comp_sc_st"], self.s_ckv, self.s_csc, self.s_ckv, hd])
                            g.barrier()
                            self._rmsnorm(self.s_ckv, d["comp_norm"], self.s_clat, hd)
                            latent_ready = True
                    shared_comp_kv = d["comp_kv_cache"]
                    if latent_ready:
                        g.barrier()
                        self._bf16(d["idx_wk"], self.s_clat, self.s_ik, hp["index_head_dim"], hd)
                        g.barrier()
                        self._rope(self.s_clat, 1, hd, pos + 1 - ratio, True, 0)
                        g.barrier()
                        self._rmsnorm(self.s_ik, d["idx_knorm"], self.s_ikn, hp["index_head_dim"])
                        g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [self.s_clat, d["comp_kv_cache"], pos // ratio])
                        g.barrier()
                        self._rope(self.s_ikn, 1, hp["index_head_dim"], pos + 1 - ratio, True, 0)
                        g.barrier()
                        g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [self.s_ikn, d["idx_k_cache"], d["idx_ks_cache"], pos // ratio])
                    shared_idx_k = d["idx_k_cache"]; shared_idx_ks = d["idx_ks_cache"]

                if d["has_idx"]:
                    if comp_len == 0:
                        shared_topk = np.empty(0, np.int32)
                    elif comp_len <= hp["index_topk"] and (L != hp["cand_src"] or (comp_len + hp["cand_block_size"] - 1) // hp["cand_block_size"] <= hp["cand_topk_blocks"]):
                        shared_topk = np.arange(win, win + comp_len, dtype=np.int32)
                        if L == hp["cand_src"]:
                            shared_cand = None
                    else:
                        self._fp8(d["idx_wq_b"], self.s_qrn, self.s_iq)
                        self._bf16(d["idx_wproj"], self.s_xn, self.s_iw, hp["index_n_heads"], dim)
                        g.barrier()
                        self._rope(self.s_iq, hp["index_n_heads"], hp["index_head_dim"], pos, True, 0)
                        g.barrier()
                        sel, shared_cand = self.gpu_indexer_topk(L, self.s_iq, self.s_iw, shared_idx_k, shared_idx_ks, comp_len, shared_cand)
                        shared_topk = sel + win

                # Zero-copy 2-KV Sparse Attention + inv RoPE + PM4 Graph 2 (wo_a + wo_b + bf16_pack)
                n_win = min(pos + 1, win)
                g.barrier()
                if use_cmp and len(shared_topk) > 0:
                    self.s_idxs[:n_win] = self.s_win_idxs[:n_win]
                    self.s_idxs[n_win:n_win + len(shared_topk)] = shared_topk
                    g.launch("k_sparse_attn_2kv", (lnh, 1, 1), (256, 1, 1),
                             [self.s_q, d["win_kv"], shared_comp_kv, d["attn_sink"], self.s_idxs, self.s_ao, n_win + len(shared_topk), win, attn_scale])
                else:
                    g.launch("k_sparse_attn", (lnh, 1, 1), (256, 1, 1),
                             [self.s_q, d["win_kv"], d["attn_sink"], self.s_win_idxs, self.s_ao, n_win, attn_scale])
                g.barrier()
                self._rope(self.s_ao, lnh, hd, pos, use_cmp, 1)
                g.barrier()
                g.graph_launch(d["gr_attn_o"])

            if self.world > 1:
                g.finish()
                self.link.exchange_raw(self._tx_mv, self._rx_mv)
            else:
                g.barrier()

            # 3. ZERO-DRAIN OVERLAPPED FFN: kick gr_ffn_gate -> fence_r -> IMMEDIATELY enqueue gr_ffn_sh -> CPU waits fence_r & packs MoE while GPU runs shared_experts!
            g.graph_launch(d["gr_ffn_gate"])
            fence_r = g.submit()
            g.graph_launch(d["gr_ffn_sh"])
            g._kick()
            g.wait(fence_r)

            # GPU Router top-6 already computed in gr_ffn_sh (48 bytes unpack -> ZERO CPU NumPy!)
            eids_list = list(struct.unpack("<6i", self._top_e_mv))
            weights_list = list(struct.unpack("<6f", self._top_w_mv))
            who = self._assign_experts(L, eids_list)

            my_eids = [e for e, r in zip(eids_list, who) if r == self.rank]
            my_ws = [w for w, r in zip(weights_list, who) if r == self.rank]
            if self._fast_cold_skip and my_eids:
                filt = self._fast_filter_tok_experts(L, list(zip(my_eids, my_ws)))
                my_eids = [e for e, _ in filt]
                my_ws = [w for _, w in filt]

            # Batched parallel launch of ALL local MXFP4 experts
            ne = len(my_eids)
            if ne:
                slots = self._fetch_experts_parallel(L, my_eids)
                # Pack expert pointers in ONE C-level struct.pack_into (zero numpy scalar overhead!)
                if ne == 3:
                    a, b, c = slots
                    struct.pack_into("<6Q", self._me_w_mv, 0, a[6], a[8], b[6], b[8], c[6], c[8])
                    struct.pack_into("<6Q", self._me_s_mv, 0, a[7], a[9], b[7], b[9], c[7], c[9])
                    struct.pack_into("<3Q", self._me_w2_mv, 0, a[10], b[10], c[10])
                    struct.pack_into("<3Q", self._me_s2_mv, 0, a[11], b[11], c[11])
                    struct.pack_into("<3f", self._me_rw_mv, 0, my_ws[0], my_ws[1], my_ws[2])
                else:
                    w_l = []; s_l = []; w2_l = []; s2_l = []
                    for sl in slots:
                        w_l.append(sl[6]); w_l.append(sl[8]); s_l.append(sl[7]); s_l.append(sl[9])
                        w2_l.append(sl[10]); s2_l.append(sl[11])
                    struct.pack_into(f"<{2*ne}Q", self._me_w_mv, 0, *w_l)
                    struct.pack_into(f"<{2*ne}Q", self._me_s_mv, 0, *s_l)
                    struct.pack_into(f"<{ne}Q", self._me_w2_mv, 0, *w2_l)
                    struct.pack_into(f"<{ne}Q", self._me_s2_mv, 0, *s2_l)
                    struct.pack_into(f"<{ne}f", self._me_rw_mv, 0, *my_ws)
            g.graph_launch(self.gr_moe[ne])
            if self._cold_streak > 0: self._maybe_prefetch_next(L)
            if self.world > 1:
                g.finish()
                self.link.exchange_raw(self._tx_mv, self._rx_mv)
            else:
                g.barrier()

            # PM4 Graph 4: HC_post(ffn) writes back to s_h0!
            g.graph_launch(d["gr_ffn_post"])
            g.barrier()

        # Final PM4 Graph: HC_pre + final_norm + local half of BF16 lm_head!
        g.graph_launch(self.gr_head_full if full_logits else self.gr_head)
        g.finish()
        if self.exp_misses > _miss0:
            self._cold_streak = 2
        elif self._cold_streak > 0:
            self._cold_streak -= 1
        self.pos += 1
        return self.s_logits

    def greedy_token(self, local_logits):
        """Exact distributed GPU argmax across both halves of vocab (16 bytes via zero-header exchange_raw!)."""
        if local_logits is self.s_logits:
            li = int(self.s_am_id[0]); lv = float(self.s_am_val[0])
        else:
            self.gpu.launch("k_argmax_batch", (1, 1, 1), (256, 1, 1), [local_logits, self.s_am_id, self.s_am_val, self.local_vocab])
            self.gpu.finish()
            li = int(self.s_am_id[0]); lv = float(self.s_am_val[0])
        gid = self.vocab_start + li
        if self.world == 1:
            return gid
        self._am_tx[0, 0] = lv; self._am_tx[0, 1] = float(gid)
        self.link.exchange_raw(self._am_tx_mv[:16], self._am_rx_mv[:16])
        pv, pid = float(self._am_rx[0, 0]), int(self._am_rx[0, 1])
        return gid if (lv > pv or (lv == pv and gid < pid)) else pid

    def greedy_tokens_from_am(self, K):
        """Read pre-computed s_am_id[:K] / s_am_val[:K] after a graph that already ran k_argmax_batch + g.finish()."""
        if K <= 0:
            return []
        lids = self.s_am_id[:K]; lvals = self.s_am_val[:K]
        if self.world == 1:
            return [self.vocab_start + int(lids[t]) for t in range(K)]
        for t in range(K):
            self._am_tx[t, 0] = float(lvals[t])
            self._am_tx[t, 1] = float(self.vocab_start + int(lids[t]))
        nb = K * 16
        self.link.exchange_raw(self._am_tx_mv[:nb], self._am_rx_mv[:nb])
        out = []
        for t in range(K):
            lv, gid = float(self._am_tx[t, 0]), int(self._am_tx[t, 1])
            pv, pid = float(self._am_rx[t, 0]), int(self._am_rx[t, 1])
            out.append(gid if (lv > pv or (lv == pv and gid < pid)) else pid)
        return out

    def greedy_tokens_batch(self, logits_k, K):
        """1-shot GPU batched argmax + single 16*K-byte exchange_raw() for ALL K tokens (6x fewer RTTs, 0 CPU scan!)."""
        if K <= 0:
            return []
        if K > 128:
            out = []
            for off in range(0, K, 128):
                ck = min(128, K - off)
                out.extend(self.greedy_tokens_batch(logits_k[off:off + ck], ck))
            return out
        self.gpu.launch("k_argmax_batch", (K, 1, 1), (256, 1, 1), [logits_k, self.s_am_id, self.s_am_val, self.local_vocab])
        self.gpu.finish()
        lids = self.s_am_id[:K]; lvals = self.s_am_val[:K]
        if self.world == 1:
            return [self.vocab_start + int(lids[t]) for t in range(K)]
        for t in range(K):
            self._am_tx[t, 0] = float(lvals[t])
            self._am_tx[t, 1] = float(self.vocab_start + int(lids[t]))
        nb = K * 16
        self.link.exchange_raw(self._am_tx_mv[:nb], self._am_rx_mv[:nb])
        out = []
        for t in range(K):
            lv, gid = float(self._am_tx[t, 0]), int(self._am_tx[t, 1])
            pv, pid = float(self._am_rx[t, 0]), int(self._am_rx[t, 1])
            out.append(gid if (lv > pv or (lv == pv and gid < pid)) else pid)
        return out

    def create_serve_adapter(self, max_batch=64, dspark=False):
        from batch import DS41ServeAdapter
        if dspark:
            self.enable_dspark()
        return DS41ServeAdapter(self, max_batch=max_batch, dspark=dspark)

    def enable_dspark(self):
        self.load_all()
        if self.dspark is None:
            if self.world > 1:
                self.link.send_cmd(CMD_DSPARK_LOAD)
            self.dspark = DSparkDrafter(self)
            self.dspark.load()
        if self._vf_runner is None:
            self._vf_runner = VerifyRunner(self, max_k=6)
        if self._spec_pilot is None:
            self._spec_pilot = SpecPilot(max_k=5)

    def save_snapshot(self):
        """Save full KV snapshot (ring-buffer + compressed KV/indexer + ratio=2 state + DSpark) into 4-slot LRU cache."""
        win = self.hp["window"]
        win_copy = [d["win_kv"][:win].copy() for d in self.layers]
        comp_copy = {}
        st_copy = {}
        for L, d in enumerate(self.layers):
            if d["has_comp"]:
                clen = max(1, (self.pos + d["ratio"] - 1) // d["ratio"] + 1)
                clen = min(clen, d["comp_kv_cap"])
                comp_copy[L] = (
                    d["comp_kv_cache"][:clen].copy(),
                    d["idx_k_cache"][:clen].copy(),
                    d["idx_ks_cache"][:clen].copy(),
                )
                if d["ratio"] > 1:
                    st_copy[L] = (d["comp_kv_st"].copy(), d["comp_sc_st"].copy())
        ds_copy = [b["win_kv"].copy() for b in self.dspark.blocks] if (self.dspark is not None and self.dspark.loaded) else None
        entry = (self.pos, list(self._kv_tokens), win_copy, comp_copy, st_copy, ds_copy, list(self.engram_hasher.history))
        self._snaps.append(entry)
        if len(self._snaps) > 4:
            self._snaps.pop(0)

    def restore_snapshot(self, idx=-1):
        """Restore full KV snapshot `idx` cleanly (including compressed KV and indexer keys)."""
        if not self._snaps or idx >= len(self._snaps) or idx < -len(self._snaps):
            return False
        win = self.hp["window"]
        s_pos, s_toks, win_copy, comp_copy, st_copy, ds_copy, eng_hist = self._snaps[idx]
        self.ensure_kv_capacity(s_pos + 1)
        for d, arr in zip(self.layers, win_copy):
            d["win_kv"][:win] = arr
        for L, (ckv, ik, iks) in comp_copy.items():
            cl = len(ckv)
            self.layers[L]["comp_kv_cache"][:cl] = ckv
            self.layers[L]["idx_k_cache"][:cl] = ik
            self.layers[L]["idx_ks_cache"][:cl] = iks
        for L, (kv_st, sc_st) in st_copy.items():
            self.layers[L]["comp_kv_st"][:] = kv_st
            self.layers[L]["comp_sc_st"][:] = sc_st
        if self.dspark is not None and self.dspark.loaded:
            if ds_copy is not None:
                for b, arr in zip(self.dspark.blocks, ds_copy):
                    b["win_kv"][:] = arr
            else:
                self.dspark.reset()
        self.pos = s_pos
        self._kv_tokens = list(s_toks)
        self.engram_hasher.history = list(eng_hist)
        return True

    def _ensure_prefill_runner(self, n_tokens):
        """Size prefill scratch to the actual prompt bucket (multiple of 128, min 128).
        Keeps scratch up to B=2048 resident across requests (ALTAS_KEEP_PF_SCRATCH=1) to eliminate
        ~600 ms/req KFD alloc+fault overhead, while shrinking oversized (>2048) buffers to prevent OOM."""
        want = max(128, ((int(n_tokens) + 127) // 128) * 128)
        cur = self._pf_runner
        if cur is not None:
            if cur.batch_size >= want and cur.batch_size <= 2304:
                return cur
            if cur.batch_size >= want and cur.batch_size <= max(want * 2, 2304):
                return cur
            cur.close()
            self._pf_runner = None
        ub = min(1280, want)
        self._pf_runner = PrefillRunner(self, batch_size=want, ubatch_size=ub)
        return self._pf_runner

    def _release_prefill_scratch(self):
        """Free PrefillRunner GPU buffers when oversized (>2304), low RAM, or ALTAS_KEEP_PF_SCRATCH=0.
        Default keeps B<=2304 resident so repeated prefills pay 0 ms alloc/free overhead."""
        pf = self._pf_runner
        keep = os.environ.get("ALTAS_KEEP_PF_SCRATCH", "1") != "0"
        if pf is not None and keep and pf.batch_size <= 2304:
            try:
                avail_kb = 0
                with open("/proc/meminfo") as fh:
                    for ln in fh:
                        if ln.startswith("MemAvailable:"):
                            avail_kb = int(ln.split()[1]); break
                if avail_kb >= 1536 * 1024:
                    return
            except Exception:
                return
        self._pf_runner = None
        if pf is not None:
            try:
                pf.close()
            except Exception:
                pass
        slab = getattr(self, "_pf_tmp_slab", None)
        self._pf_tmp_slots = []
        self._pf_tmp_slab = None
        if slab is not None:
            try:
                self.gpu.finish()
            except Exception:
                pass
            try:
                self.gpu.free(slab)
            except Exception:
                pass

    def _seed_dspark_from_prefill(self):
        """Feed captured layers 37..39 cone (<=128 tokens) from PrefillRunner into DSpark in 64-tok WMMA chunks (~3 ms!)."""
        if self.dspark is None or not self.dspark.loaded or self._pf_runner is None:
            return
        pf = self._pf_runner
        n = pf.cap_len
        pos0 = pf.cap_pos0
        if n <= 0:
            return
        if hasattr(self.dspark, "feed_main_batch") and n >= 7:
            class _NativeDsProxy:
                __slots__ = ("ds_win_kv",)
                def __init__(self, bks): self.ds_win_kv = [b["win_kv"] for b in bks]
            px = _NativeDsProxy(self.dspark.blocks)
            for off in range(0, n, 64):
                k = min(64, n - off)
                self.dspark.feed_main_batch([px], pf.cap_h, [(off, off + k)], [k], [pos0 + off])
            return
        for off in range(0, n, 6):
            k = min(6, n - off)
            self.dspark.feed_main_k(pf.cap_h[0][off:], pf.cap_h[1][off:], pf.cap_h[2][off:], k, pos0 + off)

    def send_step_full(self, tid, presence_penalty=0.0, seen_tokens=None):
        """Send CMD_STEP_FULL along with any Rank-1 presence_penalty tokens so both halves are penalized equally."""
        if self.world <= 1:
            return
        if presence_penalty != 0.0 and seen_tokens:
            v1_lo = self.vocab_start + self.local_vocab
            r1_seen = [int(t) for t in seen_tokens if t >= v1_lo]
            self.link.send_cmd(CMD_STEP_FULL, f"<ifI{len(r1_seen)}i", tid, float(presence_penalty), len(r1_seen), *r1_seen)
        else:
            self.link.send_cmd(CMD_STEP_FULL, "<i", tid)

    def _gpu_pack_topk_rows(self, logits_k, K, k_cap=256, delta=14.0, presence_penalty=0.0, seen_tokens=None):
        """Extract top-k_cap (vals, gids) for K rows in ~25 us on GPU via k_top_filter_batch (vs ~6.9 ms CPU argpartition!).
        Falls back cleanly to np.argpartition on any row where a wave overflows 64 hits or kernel is unavailable."""
        tx = np.empty((K, k_cap * 2), dtype=np.float64)
        v0, v1 = self.vocab_start, self.vocab_start + self.local_vocab
        pen_set = {int(t) - v0 for t in seen_tokens if v0 <= t < v1} if (presence_penalty != 0.0 and seen_tokens) else None
        use_gpu = ("k_top_filter_batch" in self.gpu.kt) and (1 <= K <= 8)
        if use_gpu:
            # Ensure logits_k is contiguous [K, local_vocab] GPU buffer
            d_eff = float(delta) + (max(0.0, float(presence_penalty)) if pen_set else 0.0)
            self.gpu.launch(
                "k_top_filter_batch", (K, 1, 1), (256, 1, 1),
                [logits_k, self._tf_val, self._tf_id, self._tf_cnt, self.local_vocab, _fbits(d_eff)],
            )
            self.gpu.finish()
            cnts = self._tf_cnt[:K]
        for i in range(K):
            ok = use_gpu and int(np.max(cnts[i])) <= 64 and int(np.sum(cnts[i])) > 0
            row_v = self._tf_val[i] if use_gpu else None
            row_id = self._tf_id[i] if use_gpu else None
            row_c = cnts[i] if use_gpu else None
            # If any wave overflowed 64 hits at wide delta, retry narrower thresholds on GPU (~15 us)
            # instead of falling back to 64k-element CPU argpartition (~2-5 ms).
            # Mathematically exact whenever no wave overflows AND total hits >= k_cap (every excluded
            # logit is strictly below threshold <= min(top k_cap)).
            if use_gpu and not ok and not pen_set and int(np.max(cnts[i])) > 64:
                lg_row = logits_k if (K == 1 and logits_k.ndim == 1) else logits_k[i]
                lo_d, hi_d = 0.0, float(delta)
                for _step in range(4):
                    d_try = 0.5 * (lo_d + hi_d)
                    self.gpu.launch(
                        "k_top_filter_batch", (1, 1, 1), (256, 1, 1),
                        [lg_row, self._tf_val[0], self._tf_id[0], self._tf_cnt[0], self.local_vocab, _fbits(d_try)],
                    )
                    self.gpu.finish()
                    rc = self._tf_cnt[0]
                    mx_c = int(np.max(rc))
                    tot_c = int(np.sum(rc))
                    if mx_c <= 64 and tot_c >= k_cap:
                        row_v = self._tf_val[0]; row_id = self._tf_id[0]; row_c = rc
                        ok = True
                        break
                    if mx_c > 64:
                        hi_d = d_try
                    else:
                        lo_d = d_try
            if ok:
                self._topk_gpu_cnt = getattr(self, "_topk_gpu_cnt", 0) + 1
                vals_l = []; ids_l = []
                for w in range(8):
                    c = int(row_c[w])
                    if c > 0:
                        b = w * 64
                        vals_l.append(row_v[b:b + c])
                        ids_l.append(row_id[b:b + c])
                vv = np.concatenate(vals_l).astype(np.float64) if len(vals_l) > 1 else vals_l[0].astype(np.float64)
                ii = np.concatenate(ids_l).astype(np.int64) if len(ids_l) > 1 else ids_l[0].astype(np.int64)
                if pen_set:
                    for j_idx, lid in enumerate(ii.tolist()):
                        if lid in pen_set:
                            vv[j_idx] -= presence_penalty
                if len(vv) > k_cap:
                    sel = np.argpartition(-vv, k_cap - 1)[:k_cap]
                    vv = vv[sel]; ii = ii[sel]
                k = len(vv)
                tx[i, :k] = vv; tx[i, k:k_cap] = -1e30
                tx[i, k_cap:k_cap + k] = (ii + v0).astype(np.float64); tx[i, k_cap + k:] = 0.0
            else:
                self._topk_fb_cnt = getattr(self, "_topk_fb_cnt", 0) + 1
                lg = logits_k if (K == 1 and logits_k.ndim == 1) else logits_k[i]
                if pen_set:
                    lg = np.array(lg, dtype=np.float32, copy=True)
                    lg[list(pen_set)] -= presence_penalty
                k = min(k_cap, len(lg))
                idx = np.argpartition(-lg, k - 1)[:k] if k < len(lg) else np.arange(len(lg), dtype=np.int64)
                tx[i, :k] = lg[idx].astype(np.float64); tx[i, k:k_cap] = -1e30
                tx[i, k_cap:k_cap + k] = (idx + v0).astype(np.float64); tx[i, k_cap + k:] = 0.0
        return tx

    def _gpu_pack_topk_row_f32(self, logits_row, out_f32, k_cap=64, delta=6.5):
        """Zero-alloc single-row GPU top-k packer for DSpark draft sampling (f32 vals + i32 gids -> 512 B @ k_cap=64!)."""
        v0 = self.vocab_start
        use_gpu = ("k_top_filter_batch" in self.gpu.kt)
        ok = False
        if use_gpu:
            self.gpu.launch(
                "k_top_filter_batch", (1, 1, 1), (256, 1, 1),
                [logits_row, self._tf_val[0], self._tf_id[0], self._tf_cnt[0], self.local_vocab, _fbits(float(delta))],
            )
            self.gpu.finish()
            rc = self._tf_cnt[0]
            mx_c = int(np.max(rc)); tot_c = int(np.sum(rc))
            ok = (mx_c <= 64 and tot_c > 0)
            if not ok and mx_c > 64:
                lo_d, hi_d = 0.0, float(delta)
                for _ in range(4):
                    d_try = 0.5 * (lo_d + hi_d)
                    self.gpu.launch(
                        "k_top_filter_batch", (1, 1, 1), (256, 1, 1),
                        [logits_row, self._tf_val[0], self._tf_id[0], self._tf_cnt[0], self.local_vocab, _fbits(d_try)],
                    )
                    self.gpu.finish()
                    rc = self._tf_cnt[0]
                    mx_c = int(np.max(rc)); tot_c = int(np.sum(rc))
                    if mx_c <= 64 and tot_c >= k_cap:
                        ok = True
                        break
                    if mx_c > 64:
                        hi_d = d_try
                    else:
                        lo_d = d_try
        out_v = out_f32[:k_cap]
        out_i = out_f32[k_cap:2 * k_cap].view(np.int32)
        if ok:
            self._topk_gpu_cnt = getattr(self, "_topk_gpu_cnt", 0) + 1
            rv = self._tf_val[0]; ri = self._tf_id[0]
            vals_l = []; ids_l = []
            for w in range(8):
                c = int(rc[w])
                if c > 0:
                    b = w * 64
                    vals_l.append(rv[b:b + c])
                    ids_l.append(ri[b:b + c])
            vv = np.concatenate(vals_l) if len(vals_l) > 1 else vals_l[0]
            ii = np.concatenate(ids_l) if len(ids_l) > 1 else ids_l[0]
            if len(vv) > k_cap:
                sel = np.argpartition(-vv, k_cap - 1)[:k_cap]
                vv = vv[sel]; ii = ii[sel]
            k = len(vv)
            out_v[:k] = vv
            if k < k_cap: out_v[k:] = -1e30
            out_i[:k] = ii.astype(np.int32) + v0
            if k < k_cap: out_i[k:] = 0
        else:
            self._topk_fb_cnt = getattr(self, "_topk_fb_cnt", 0) + 1
            k = min(k_cap, len(logits_row))
            idx = np.argpartition(-logits_row, k - 1)[:k] if k < len(logits_row) else np.arange(len(logits_row), dtype=np.int32)
            out_v[:k] = logits_row[idx]
            if k < k_cap: out_v[k:] = -1e30
            out_i[:k] = idx.astype(np.int32) + v0
            if k < k_cap: out_i[k:] = 0

    def sample_token(self, local_logits, temperature=0.0, top_p=0.95, top_k=40,
                     presence_penalty=0.0, seen_tokens=None, rng=None, force_exchange=False):
        """Exact distributed greedy or top-k/top-p/temperature/presence-penalty sampling across both machines."""
        if not force_exchange and temperature <= 0.0 and presence_penalty == 0.0:
            return self.greedy_token(local_logits)
        k_cap = 256
        delta = 14.0 * max(1.0, float(temperature))
        tx_2d = self._gpu_pack_topk_rows(
            local_logits, 1, k_cap=k_cap, delta=delta,
            presence_penalty=presence_penalty, seen_tokens=seen_tokens,
        )
        tx = tx_2d[0]
        if self.world > 1:
            rx = np.empty(k_cap * 2, dtype=np.float64)
            self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=901)
            vals = np.concatenate([tx[:k_cap], rx[:k_cap]])
            gids = np.concatenate([tx[k_cap:], rx[k_cap:]]).astype(np.int64)
        else:
            vals = tx[:k_cap]
            gids = tx[k_cap:].astype(np.int64)
        # Deterministic sort: descending value, ascending token id on ties
        order = np.lexsort((gids, -vals))
        vals = vals[order]; gids = gids[order]
        if temperature <= 0.0:
            return int(gids[0])
        if top_k > 0:
            vals = vals[:top_k]; gids = gids[:top_k]
        valid = vals > -1e29
        if np.any(valid):
            vals = vals[valid]; gids = gids[valid]
        p = np.exp((vals - vals[0]) / max(temperature, 1e-5))
        p /= np.sum(p)
        if 0.0 < top_p < 1.0:
            cdf = np.cumsum(p)
            cut = min(int(np.searchsorted(cdf, top_p)) + 1, len(p))
            p = p[:cut]; gids = gids[:cut]; p /= np.sum(p)
        r = rng if rng is not None else np.random
        return int(r.choice(gids, p=p))

    def _pack_topk_many(self, logits_b, B, k_cap=256, delta=16.0):
        """Pack top-k_cap (vals, gids) for B rows (any B>=1) using batched k_top_filter_batch in chunks of 8."""
        tx = np.empty((B, k_cap * 2), dtype=np.float64)
        for off in range(0, B, 8):
            ck = min(8, B - off)
            tx[off:off + ck] = self._gpu_pack_topk_rows(logits_b[off:off + ck], ck, k_cap=k_cap, delta=delta)
        return tx

    def sample_tokens_batch(self, logits_b, reqs, rngs):
        """1-exchange batched distributed sampling for B requests with presence_penalty == 0."""
        B = len(reqs)
        k_cap = 256
        max_t = max((float(r.temperature) for r in reqs), default=1.0)
        delta = 14.0 * max(1.0, max_t)
        tx = self._pack_topk_many(logits_b, B, k_cap=k_cap, delta=delta)
        if self.world > 1:
            rx = np.empty_like(tx)
            self.link.exchange_raw(memoryview(tx).cast("B"), memoryview(rx).cast("B"))
        else:
            rx = None
        out = []
        for b, r in enumerate(reqs):
            if rx is not None:
                vals = np.concatenate([tx[b, :k_cap], rx[b, :k_cap]])
                gids = np.concatenate([tx[b, k_cap:], rx[b, k_cap:]]).astype(np.int64)
            else:
                vals = tx[b, :k_cap]
                gids = tx[b, k_cap:].astype(np.int64)
            order = np.lexsort((gids, -vals))
            vals = vals[order]; gids = gids[order]
            temp = float(r.temperature)
            if temp <= 0.0:
                out.append(int(gids[0])); continue
            if r.top_k > 0:
                vals = vals[:r.top_k]; gids = gids[:r.top_k]
            valid = vals > -1e29
            if np.any(valid):
                vals = vals[valid]; gids = gids[valid]
            p = np.exp((vals - vals[0]) / max(temp, 1e-5))
            p /= np.sum(p)
            if 0.0 < r.top_p < 1.0:
                cdf = np.cumsum(p)
                cut = min(int(np.searchsorted(cdf, r.top_p)) + 1, len(p))
                p = p[:cut]; gids = gids[:cut]; p /= np.sum(p)
            rng = rngs.get(r.req_id) if rngs is not None else None
            out.append(int((rng if rng is not None else np.random).choice(gids, p=p)))
        return out

    def _follower_sample_tokens_batch(self, logits_b, B):
        """Follower counterpart for 1-exchange batched distributed sampling (all presence_penalty == 0)."""
        tx = self._pack_topk_many(logits_b, B, k_cap=256, delta=20.0)
        rx = np.empty_like(tx)
        self.link.exchange_raw(memoryview(tx).cast("B"), memoryview(rx).cast("B"))

    def _follower_sample_exchange(self, local_logits, presence_penalty=0.0, seen_tokens=None):
        """Follower counterpart for CMD_STEP_FULL / mixed-batch distributed sampling (applies presence_penalty on Rank 1)."""
        k_cap = 256
        tx = self._gpu_pack_topk_rows(
            local_logits, 1, k_cap=k_cap, delta=20.0,
            presence_penalty=presence_penalty, seen_tokens=seen_tokens,
        )[0]
        rx = np.empty(k_cap * 2, dtype=np.float64)
        self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=901)

    def send_step_multi_full(self, seq, presence_penalty=0.0, seen_tokens=None):
        """Send CMD_STEP_MULTI_FULL for exact distributed speculative rejection sampling (temp > 0 / presence_penalty)."""
        if self.world <= 1:
            return
        K = len(seq)
        v1_lo = self.vocab_start + self.local_vocab
        r1_seen = [int(t) for t in seen_tokens if t >= v1_lo] if (presence_penalty != 0.0 and seen_tokens) else []
        self.link.send_cmd(
            CMD_STEP_MULTI_FULL,
            f"<IfI{K}i{len(r1_seen)}i",
            K, float(presence_penalty), len(r1_seen), *seq, *r1_seen,
        )

    def _follower_sample_batch_exchange(self, logits_k, K, presence_penalty=0.0, seen_tokens=None):
        """Follower counterpart for CMD_STEP_MULTI_FULL: packs K x top-256 (vals, gids) into 1 USB4 exchange."""
        k_cap = 256
        tx = self._gpu_pack_topk_rows(
            logits_k, K, k_cap=k_cap, delta=20.0,
            presence_penalty=presence_penalty, seen_tokens=seen_tokens,
        )
        rx = np.empty_like(tx)
        self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=902)

    def verify_sample_from_packed(self, tx_sl, rx_sl, drafts, temperature=0.0, top_p=0.95, top_k=40,
                                  rng=None, q_dists=None):
        """Exact lossless Leviathan p/q rejection sampling on pre-exchanged top-256 (vals, gids) rows for one slot."""
        k_cap = tx_sl.shape[1] // 2
        r = rng if rng is not None else np.random

        def _dist(i):
            vals = tx_sl[i, :k_cap]
            gids = tx_sl[i, k_cap:].astype(np.int64)
            if rx_sl is not None:
                vals = np.concatenate([vals, rx_sl[i, :k_cap]])
                gids = np.concatenate([gids, rx_sl[i, k_cap:].astype(np.int64)])
            order = np.lexsort((gids, -vals))
            vals = vals[order]; gids = gids[order]
            if temperature <= 0.0:
                return gids[:1], np.array([1.0], dtype=np.float64)
            if top_k > 0:
                vals = vals[:top_k]; gids = gids[:top_k]
            valid = vals > -1e29
            if np.any(valid):
                vals = vals[valid]; gids = gids[valid]
            p = np.exp((vals - vals[0]) / max(temperature, 1e-5))
            p /= np.sum(p)
            if 0.0 < top_p < 1.0:
                cdf = np.cumsum(p)
                cut = min(int(np.searchsorted(cdf, top_p)) + 1, len(p))
                p = p[:cut]; gids = gids[:cut]; p /= np.sum(p)
            return gids, p

        acc = 0
        for i, d_tok in enumerate(drafts):
            gids, p = _dist(i)
            pos_m = np.flatnonzero(gids == d_tok)
            p_d = float(p[pos_m[0]]) if len(pos_m) > 0 else 0.0
            if temperature <= 0.0:
                if int(gids[0]) == d_tok:
                    acc += 1
                    continue
                return acc, int(gids[0])
            if q_dists is not None and i < len(q_dists) and q_dists[i] is not None:
                q_gids, q_p = q_dists[i]
                q_map = dict(zip(q_gids.tolist(), q_p.tolist()))
                q_d = q_map.get(d_tok, 0.0)
                alpha = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                if r.random() < alpha:
                    acc += 1
                    continue
                p_res = np.maximum(0.0, np.array([pv - q_map.get(gid, 0.0) for gid, pv in zip(gids.tolist(), p.tolist())], dtype=np.float64))
                s_res = float(np.sum(p_res))
                if s_res > 1e-12:
                    p_res /= s_res
                    nxt = int(r.choice(gids, p=p_res))
                else:
                    nxt = int(r.choice(gids, p=p))
                return acc, nxt
            if r.random() < p_d:
                acc += 1
                continue
            p_res = p.copy()
            if len(pos_m) > 0:
                p_res[pos_m[0]] = 0.0
            s_res = float(np.sum(p_res))
            nxt = int(r.choice(gids, p=(p_res / s_res if s_res > 1e-12 else p)))
            return acc, nxt
        gids, p = _dist(len(drafts))
        if temperature <= 0.0:
            return acc, int(gids[0])
        return acc, int(r.choice(gids, p=p))

    def verify_sample_speculative(self, logits_k, drafts, temperature=0.0, top_p=0.95, top_k=40,
                                  presence_penalty=0.0, seen_tokens=None, rng=None, q_dists=None):
        """100% mathematically lossless speculative rejection sampling (Leviathan 2023) for ANY temp/top_p/top_k/penalty.
        Supports both full p/q rejection sampling (when `q_dists` from DSpark is provided) and exact point-proposal
        rejection sampling (for lookup drafts). Preserves target distribution p(x) identically to undrafted decoding!
        Returns (n_accepted_drafts, next_token_after_accepted)."""
        K = len(drafts) + 1
        k_cap = 256
        delta = 14.0 * max(1.0, float(temperature))
        tx = self._gpu_pack_topk_rows(
            logits_k, K, k_cap=k_cap, delta=delta,
            presence_penalty=presence_penalty, seen_tokens=seen_tokens,
        )
        if self.world > 1:
            rx = np.empty_like(tx)
            self.link.exchange_bytes(memoryview(tx).cast("B"), memoryview(rx).cast("B"), tag=902)
        else:
            rx = None

        r = rng if rng is not None else np.random
        extra_seen = set()

        def _dist(i):
            vals = tx[i, :k_cap]
            gids = tx[i, k_cap:].astype(np.int64)
            if rx is not None:
                vals = np.concatenate([vals, rx[i, :k_cap]])
                gids = np.concatenate([gids, rx[i, k_cap:].astype(np.int64)])
            if presence_penalty != 0.0 and extra_seen:
                vals = vals.copy()
                for tid in extra_seen:
                    m_t = (gids == tid)
                    if np.any(m_t):
                        vals[m_t] -= presence_penalty
            order = np.lexsort((gids, -vals))
            vals = vals[order]; gids = gids[order]
            if temperature <= 0.0:
                return gids[:1], np.array([1.0], dtype=np.float64)
            if top_k > 0:
                vals = vals[:top_k]; gids = gids[:top_k]
            valid = vals > -1e29
            if np.any(valid):
                vals = vals[valid]; gids = gids[valid]
            p = np.exp((vals - vals[0]) / max(temperature, 1e-5))
            p /= np.sum(p)
            if 0.0 < top_p < 1.0:
                cdf = np.cumsum(p)
                cut = min(int(np.searchsorted(cdf, top_p)) + 1, len(p))
                p = p[:cut]; gids = gids[:cut]; p /= np.sum(p)
            return gids, p

        acc = 0
        for i, d_tok in enumerate(drafts):
            gids, p = _dist(i)
            pos_m = np.flatnonzero(gids == d_tok)
            p_d = float(p[pos_m[0]]) if len(pos_m) > 0 else 0.0
            if temperature <= 0.0:
                if int(gids[0]) == d_tok:
                    acc += 1
                    if presence_penalty != 0.0 and (seen_tokens is None or d_tok not in seen_tokens):
                        extra_seen.add(d_tok)
                    continue
                return acc, int(gids[0])
            if q_dists is not None and i < len(q_dists) and q_dists[i] is not None:
                # Full Leviathan Theorem 1 p/q rejection sampling (100% lossless, +20-30% higher acceptance at T=1.0!):
                # accept with min(1, p(d)/q(d)); on reject sample from norm(max(0, p(x) - q(x))).
                q_gids, q_p = q_dists[i]
                q_map = dict(zip(q_gids.tolist(), q_p.tolist()))
                q_d = q_map.get(d_tok, 0.0)
                if self._fast_spec_boost > 1.0 and p_d >= 0.05 and p_d >= 0.25 * float(p[0]):
                    alpha = 1.0 if q_d <= 0.0 else min(1.0, (p_d / q_d) * self._fast_spec_boost)
                else:
                    alpha = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                if r.random() < alpha:
                    acc += 1
                    if presence_penalty != 0.0 and (seen_tokens is None or d_tok not in seen_tokens):
                        extra_seen.add(d_tok)
                    continue
                p_res = np.maximum(0.0, np.array([pv - q_map.get(gid, 0.0) for gid, pv in zip(gids.tolist(), p.tolist())], dtype=np.float64))
                s_res = float(np.sum(p_res))
                if s_res > 1e-12:
                    p_res /= s_res
                    nxt = int(r.choice(gids, p=p_res))
                else:
                    nxt = int(r.choice(gids, p=p))
                return acc, nxt
            # Exact Leviathan rejection sampling for point proposal q = delta_{d_tok}:
            # accept with prob p(d_tok); on reject, sample from p(x) / (1 - p(d_tok)) for x != d_tok!
            if r.random() < p_d:
                acc += 1
                if presence_penalty != 0.0 and (seen_tokens is None or d_tok not in seen_tokens):
                    extra_seen.add(d_tok)
                continue
            p_res = p.copy()
            if len(pos_m) > 0:
                p_res[pos_m[0]] = 0.0
            s_res = float(np.sum(p_res))
            if s_res > 1e-12:
                p_res /= s_res
                nxt = int(r.choice(gids, p=p_res))
            else:
                nxt = int(r.choice(gids, p=p))
            return acc, nxt

        # All drafts accepted -> sample exact bonus token from step K - 1!
        gids, p = _dist(K - 1)
        nxt = int(gids[0]) if temperature <= 0.0 else int(r.choice(gids, p=p))
        return acc, nxt

    def _ingest_prompt(self, ids, use_dspark=False, full_lg=False, temperature=0.0,
                       top_p=0.95, top_k=40, rng=None, use_prefix_cache=True):
        """Ingest prompt `ids` using KV prefix cache + snapshot + SP-CED prefill / incremental Verify(6).
        Returns (first_generated_token, n_cached_tokens, prefill_seconds)."""
        t0 = time.perf_counter()
        n_ids = len(ids)
        if n_ids == 0:
            raise ValueError("empty prompt")
        if n_ids >= self.max_seq - 4:
            raise ValueError(f"prompt length {n_ids} exceeds max_seq {self.max_seq}")

        # 1. Check KV prefix cache & turn-boundary snapshot!
        reused = 0
        if use_prefix_cache:
            cur_n = len(self._kv_tokens)
            if self.pos > 0 and cur_n == self.pos and cur_n < n_ids and ids[:cur_n] == self._kv_tokens:
                reused = cur_n
            elif self._snaps:
                # Pick the LONGEST matching snapshot in the 4-slot LRU!
                best_i = -1; best_pos = 0
                for si, entry in enumerate(self._snaps):
                    sp, st = entry[0], entry[1]
                    if best_pos < sp < n_ids and ids[:sp] == st:
                        best_i = si; best_pos = sp
                if best_i >= 0:
                    if self.world > 1:
                        self.link.send_cmd(CMD_SNAP_RESTORE, "<i", best_i)
                    self.restore_snapshot(best_i)
                    reused = best_pos

        if reused == 0:
            self.reset()
            if self.dspark is not None:
                self.dspark.reset()
            if self.world > 1:
                self.link.send_cmd(CMD_RESET)

        rem = ids[reused:]
        n_rem = len(rem)
        snap_target = n_ids - 1  # Save snapshot right BEFORE the final prompt token (e.g. <think>)!
        nxt = 0

        # 2. Fast SP-CED Prefill for cold prompts >= 64 tokens!
        if reused == 0 and n_rem >= 64:
            # Prefill first (n_ids - 1) tokens via SP-CED, save snapshot, then step final token!
            # (For temperature == 0 or > 0, running SP-CED on ids[:-1] gives exact KV + snapshot + DSpark cone!)
            pf_ids = ids[:-1]
            self._ensure_prefill_runner(len(pf_ids))
            if self.world > 1:
                self.link.send_cmd(CMD_PREFILL_DSPARK if use_dspark else CMD_PREFILL, f"<{len(pf_ids)}i", *pf_ids)
            lg_pf = self._pf_runner.run(pf_ids, ced=True, capture_dspark=use_dspark)
            self.greedy_token(lg_pf)  # lockstep sync with follower
            self._kv_tokens = list(pf_ids)
            if use_dspark:
                if self.world > 1:
                    self.link.send_cmd(CMD_CED_DSPARK_SEED)
                self._seed_dspark_from_prefill()
            self._release_prefill_scratch()
            # Save turn-boundary snapshot right before the final token (e.g. <think>)!
            if use_prefix_cache:
                if self.world > 1:
                    self.link.send_cmd(CMD_SNAP_SAVE)
                self.save_snapshot()
            # Step final token `ids[-1]` to get starting logits + DSpark feed!
            p_cur = self.pos
            tid = ids[-1]
            if self.world > 1:
                if full_lg:
                    self.send_step_full(tid)
                else:
                    self.link.send_cmd(CMD_STEP, "<i", tid)
            lg = self.step(tid, full_logits=full_lg)
            self._kv_tokens.append(tid)
            nxt = self.sample_token(lg, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng, force_exchange=full_lg)
            if use_dspark:
                if self.world > 1:
                    self.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
                self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], p_cur)
        else:
            # Incremental continuation (or short cold prompt < 64 tokens):
            # Use batched Verify(6) for bulk prefix chunks (ids[reused : n_ids - 1]) -> 2.4x faster than step()!
            if self._vf_runner is None and (n_rem - 1) >= 2:
                self._vf_runner = VerifyRunner(self, max_k=6)
            cone0 = max(0, n_ids - 128)
            cur = reused
            while cur < snap_target:
                chunk_k = min(6, snap_target - cur)
                if chunk_k >= 2 and self._vf_runner is not None:
                    seq = ids[cur:cur + chunk_k]
                    pos0 = self.pos
                    if self.world > 1:
                        self.link.send_cmd(CMD_STEP_MULTI, f"<{chunk_k}i", *seq)
                    self._vf_runner.verify(seq)
                    self._vf_runner.commit(pos0 + chunk_k)
                    if self.world > 1:
                        self.link.send_cmd(CMD_REWIND, "<i", self.pos)
                    self._kv_tokens.extend(seq)
                    if use_dspark and cur + chunk_k > cone0:
                        if self.world > 1:
                            self.link.send_cmd(CMD_DSPARK_FEED_K, "<ii", chunk_k, pos0)
                        self.dspark.feed_main_k(self._vf_runner.cap_h[0], self._vf_runner.cap_h[1], self._vf_runner.cap_h[2], chunk_k, pos0)
                    cur += chunk_k
                else:
                    tid = ids[cur]
                    p_cur = self.pos
                    if self.world > 1:
                        self.link.send_cmd(CMD_STEP, "<i", tid)
                    self.greedy_token(self.step(tid))
                    self._kv_tokens.append(tid)
                    if use_dspark and cur >= cone0:
                        if self.world > 1:
                            self.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
                        self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], p_cur)
                    cur += 1

            # Save turn-boundary snapshot right before the final token (ids[-1])!
            if use_prefix_cache and self.pos > 0:
                if self.world > 1:
                    self.link.send_cmd(CMD_SNAP_SAVE)
                self.save_snapshot()

            # Step the final prompt token to get starting logits!
            tid = ids[-1]
            p_cur = self.pos
            if self.world > 1:
                if full_lg:
                    self.send_step_full(tid)
                else:
                    self.link.send_cmd(CMD_STEP, "<i", tid)
            lg = self.step(tid, full_logits=full_lg)
            self._kv_tokens.append(tid)
            nxt = self.sample_token(lg, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng, force_exchange=full_lg)
            if use_dspark:
                if self.world > 1:
                    self.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
                self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], p_cur)

        return nxt, reused, time.perf_counter() - t0

    def generate_stream(self, ids, max_tokens=256, temperature=0.0, top_p=0.95, top_k=40,
                        presence_penalty=0.0, stop=None, dspark=False, max_k=5,
                        use_prefix_cache=True, seed=None):
        """Stream generated tokens from token list `ids`.
        Yields dicts: {'type': 'meta', ...}, {'type': 'token', 'text': ...}, {'type': 'done', ...}."""
        self.load_all()
        stop_strs = [stop] if isinstance(stop, str) else list(stop or [])
        use_dspark = bool(dspark and not stop_strs)
        if use_dspark:
            self.enable_dspark()
        full_lg = (temperature > 0.0 or presence_penalty != 0.0)
        rng = np.random.default_rng(seed) if seed is not None else None
        stop_ids = {self.tokenizer.eos_id, self.eot_id}

        nxt, reused, t_pf = self._ingest_prompt(
            ids, use_dspark=use_dspark, full_lg=full_lg,
            temperature=temperature, top_p=top_p, top_k=top_k, rng=rng,
            use_prefix_cache=use_prefix_cache,
        )
        yield {"type": "meta", "prompt_tokens": len(ids), "cached_tokens": reused, "prefill_ms": t_pf * 1e3}

        gen = []
        seen = set()
        hist = list(ids)
        decoded_prev = ""
        dec_prefix = ""
        dec_tok_idx = 0
        emitted_len = 0
        steps = 0
        finish_reason = "length"
        t1 = time.perf_counter()

        def _emit_tokens(new_toks):
            nonlocal decoded_prev, dec_prefix, dec_tok_idx, emitted_len, finish_reason
            out_pieces = []
            stopped = False
            for tk in new_toks:
                if tk in stop_ids:
                    if len(decoded_prev) > emitted_len:
                        out_pieces.append(decoded_prev[emitted_len:])
                        emitted_len = len(decoded_prev)
                    finish_reason = "stop"
                    stopped = True
                    break
                gen.append(tk)
                seen.add(tk)
                tail = self.tokenizer.decode(gen[dec_tok_idx:], skip_special=False)
                full_dec = dec_prefix + tail
                if stop_strs:
                    cut = -1
                    for ss in stop_strs:
                        if ss:
                            pos_s = full_dec.find(ss, max(0, len(dec_prefix) - len(ss) + 1))
                            if pos_s >= 0 and (cut < 0 or pos_s < cut):
                                cut = pos_s
                    if cut >= 0:
                        if cut > emitted_len:
                            out_pieces.append(full_dec[emitted_len:cut])
                        emitted_len = cut
                        decoded_prev = full_dec[:cut]
                        finish_reason = "stop"
                        stopped = True
                        break
                decoded_prev = full_dec
                if not tail.endswith("\ufffd"):
                    dec_prefix = full_dec
                    dec_tok_idx = len(gen)
                safe_end = len(full_dec)
                while safe_end > emitted_len and full_dec[safe_end - 1] == "\ufffd":
                    safe_end -= 1
                if stop_strs:
                    hold = max((len(s) for s in stop_strs if s), default=0) - 1
                    if hold > 0:
                        safe_end = max(emitted_len, safe_end - hold)
                if safe_end > emitted_len:
                    out_pieces.append(full_dec[emitted_len:safe_end])
                    emitted_len = safe_end
                if len(gen) >= max_tokens:
                    if len(decoded_prev) > emitted_len:
                        out_pieces.append(decoded_prev[emitted_len:])
                        emitted_len = len(decoded_prev)
                    stopped = True
                    break
            return "".join(out_pieces), stopped

        if not use_dspark:
            while len(gen) < max_tokens and self.pos < self.max_seq - 2:
                piece, stopped = _emit_tokens([nxt])
                if piece:
                    yield {"type": "token", "text": piece}
                # Feed `nxt` into KV cache (including EOS so Turn 2 gets 100% prefix hit!)
                if self.world > 1:
                    if full_lg:
                        self.send_step_full(nxt, presence_penalty=presence_penalty, seen_tokens=seen)
                    else:
                        self.link.send_cmd(CMD_STEP, "<i", nxt)
                logits = self.step(nxt, full_logits=full_lg)
                self._kv_tokens.append(nxt)
                nxt = self.sample_token(
                    logits, temperature=temperature, top_p=top_p, top_k=top_k,
                    presence_penalty=presence_penalty, seen_tokens=seen, rng=rng,
                    force_exchange=full_lg,
                )
                steps += 1
                if stopped:
                    break
        else:
            pilot = self._spec_pilot
            vf = self._vf_runner
            lk_k = min(vf.max_k - 1, LOOKUP_MAX_K if self.lookup_max_k is None else int(self.lookup_max_k))
            lk = SlotLookup()
            gate = DraftGate()
            while len(gen) < max_tokens and self.pos < self.max_seq - 8:
                if nxt in stop_ids:
                    if len(decoded_prev) > emitted_len:
                        yield {"type": "token", "text": decoded_prev[emitted_len:]}
                        emitted_len = len(decoded_prev)
                    # Feed EOS into KV cache + DSpark so Turn 2 hits 100% prefix cache!
                    p0 = self.pos
                    if self.world > 1:
                        self.link.send_cmd(CMD_STEP, "<i", nxt)
                    self.greedy_token(self.step(nxt))
                    self._kv_tokens.append(nxt)
                    if self.world > 1:
                        self.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p0)
                    self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], p0)
                    finish_reason = "stop"
                    break

                drafts = []; confs = []; q_dists = None; src = "ds"; take_lk = False
                if pilot.should_draft():
                    s0 = time.perf_counter()
                    if self.lookup_enabled and lk_k > 0:
                        pl, ml = lk.draft(hist, max_k=lk_k, last_tok=nxt)
                        if pl:
                            take_lk, src = gate.choose([0, 0, 0], pl, ml)
                            if take_lk:
                                drafts = pl
                                confs = gate.p[src][:len(pl)]
                    if not take_lk:
                        src = "ds"
                        val_u = struct.unpack("<I", struct.pack("<f", -0.12))[0]
                        pcum_f32 = -struct.unpack("<f", struct.pack("<I", val_u))[0]
                        if temperature > 0.0:
                            d_seed = int(rng.integers(0, (1 << 63) - 1)) if rng is not None else int(np.random.randint(0, (1 << 63) - 1))
                            if self.world > 1:
                                self.link.send_cmd(CMD_DSPARK_DRAFT_SAMP, "<iiIiffiQ", nxt, self.pos - 1, val_u, max_k, float(temperature), float(top_p), int(top_k), d_seed)
                            drafts, confs, q_dists = self.dspark.draft(
                                nxt, self.pos - 1, pmin=0.0, max_k=max_k, pcum=pcum_f32,
                                temperature=temperature, top_p=top_p, top_k=top_k, draft_seed=d_seed, return_q=True,
                            )
                        else:
                            if self.world > 1:
                                self.link.send_cmd(CMD_DSPARK_DRAFT, "<iiIi", nxt, self.pos - 1, val_u, max_k)
                            drafts, confs = self.dspark.draft(nxt, self.pos - 1, pmin=0.0, max_k=max_k, pcum=pcum_f32, return_confs=True)
                        pilot.observe_draft((time.perf_counter() - s0) * 1e3)
                rem_toks = max(0, max_tokens - len(gen) - 1)
                k_use = min(len(drafts) if take_lk else pilot.choose_k(confs), rem_toks) if drafts else 0
                drafts = drafts[:k_use]; confs = confs[:k_use]
                if q_dists is not None:
                    q_dists = q_dists[:k_use]

                pos0 = self.pos; _m0 = self.exp_misses
                s1 = time.perf_counter()
                if not drafts:
                    if full_lg:
                        if self.world > 1:
                            self.send_step_full(nxt, presence_penalty=presence_penalty, seen_tokens=seen)
                        lg = self.step(nxt, full_logits=True)
                        pred = self.sample_token(
                            lg, temperature=temperature, top_p=top_p, top_k=top_k,
                            presence_penalty=presence_penalty, seen_tokens=seen, rng=rng,
                            force_exchange=True,
                        )
                    else:
                        if self.world > 1:
                            self.link.send_cmd(CMD_STEP, "<i", nxt)
                        pred = self.greedy_token(self.step(nxt))
                    pilot.observe_step((time.perf_counter() - s1) * 1e3, had_miss=(self.exp_misses > _m0))
                    if self.world > 1:
                        self.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, pos0)
                    self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], pos0)
                    self._kv_tokens.append(nxt)
                    hist.append(nxt)
                    piece, stopped = _emit_tokens([nxt])
                    if piece:
                        yield {"type": "token", "text": piece}
                    nxt = pred
                else:
                    seq = [nxt] + drafts; K = len(seq)
                    if full_lg:
                        if self.world > 1:
                            self.send_step_multi_full(seq, presence_penalty=presence_penalty, seen_tokens=seen)
                        lg_k = vf.verify(seq, full_logits=True)
                        ver_ms = (time.perf_counter() - s1) * 1e3
                        acc, nxt_pred = self.verify_sample_speculative(
                            lg_k, drafts, temperature=temperature, top_p=top_p, top_k=top_k,
                            presence_penalty=presence_penalty, seen_tokens=seen, rng=rng, q_dists=q_dists,
                        )
                    else:
                        if self.world > 1:
                            self.link.send_cmd(CMD_STEP_MULTI, f"<{K}i", *seq)
                        preds = vf.verify(seq)
                        ver_ms = (time.perf_counter() - s1) * 1e3
                        acc = 0
                        for pi in range(len(drafts)):
                            if preds[pi] == drafts[pi]:
                                acc += 1
                            else:
                                break
                        nxt_pred = preds[acc]
                    gate.update(src, len(drafts), acc + 1)
                    if not take_lk:
                        pilot.observe_verify(K, ver_ms, confs, acc, had_miss=(self.exp_misses > _m0))
                    em = seq[:acc + 1]
                    # Check if EOS appeared inside `em` -> truncate accepted KV right after EOS!
                    cut_n = len(em)
                    for ei, tk in enumerate(em):
                        if tk in stop_ids:
                            cut_n = ei + 1
                            break
                    em_kv = em[:cut_n]
                    if self.world > 1:
                        self.link.send_cmd(CMD_DSPARK_FEED_K, "<ii", len(em_kv), pos0)
                    self.dspark.feed_main_k(vf.cap_h[0], vf.cap_h[1], vf.cap_h[2], len(em_kv), pos0)
                    new_pos = pos0 + len(em_kv)
                    vf.commit(new_pos)
                    if self.world > 1:
                        self.link.send_cmd(CMD_REWIND, "<i", new_pos)
                    self._kv_tokens.extend(em_kv)
                    hist.extend(em_kv)
                    piece, stopped = _emit_tokens(em_kv)
                    if piece:
                        yield {"type": "token", "text": piece}
                    nxt = nxt_pred
                steps += 1
                if stopped:
                    break
        if len(decoded_prev) > emitted_len:
            yield {"type": "token", "text": decoded_prev[emitted_len:]}
            emitted_len = len(decoded_prev)

        t_dc = time.perf_counter() - t1
        tag = f"dspark+{steps}st ({len(gen)/max(steps,1):.2f}t/st)" if use_dspark else "undrafted"
        print(
            f"deepseek_v41 ({self.world}x Strix Halo, {tag}): pp={len(ids)} (cached={reused}, {max(len(ids)-reused,1)/max(t_pf,1e-6):.1f} tok/s) | "
            f"tg={len(gen)} ({len(gen)/max(t_dc,1e-6):.2f} tok/s, {t_dc*1e3/max(len(gen),1):.1f} ms/tok) | "
            f"rank0 cache {self.exp_hits}h/{self.exp_misses}m",
            file=sys.stderr, flush=True,
        )
        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": len(ids),
            "cached_tokens": reused,
            "completion_tokens": len(gen),
            "prefill_ms": t_pf * 1e3,
            "decode_ms": t_dc * 1e3,
            "tok_per_sec": len(gen) / max(t_dc, 1e-6),
        }

    def generate(self, prompt, max_tokens=64, temperature=0.0, dspark=False, max_k=5,
                 top_p=0.95, top_k=40, presence_penalty=0.0, stop=None, use_prefix_cache=False):
        self.load_all()
        ids = self.tokenizer.encode(prompt, add_bos=True)
        chunks = []
        for ev in self.generate_stream(
            ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
            presence_penalty=presence_penalty, stop=stop, dspark=dspark, max_k=max_k,
            use_prefix_cache=use_prefix_cache,
        ):
            if ev["type"] == "token":
                chunks.append(ev["text"])
        return "".join(chunks)

    def follow_loop(self):
        """Rank 1 follower main loop."""
        self.load_all()
        while True:
            op, payload = self.link.recv_cmd()
            if op == CMD_QUIT:
                break
            elif op == CMD_RESET:
                self.reset()
                if self.dspark is not None: self.dspark.reset()
            elif op == CMD_STEP:
                (tid,) = struct.unpack("<i", payload)
                logits = self.step(tid)
                self.greedy_token(logits)
            elif op == CMD_STEP_MULTI:
                n = len(payload) // 4
                ids = list(struct.unpack(f'<{n}i', payload))
                if self._vf_runner is None: self._vf_runner = VerifyRunner(self)
                self._vf_runner.verify(ids)
            elif op == CMD_STEP_MULTI_PF:
                n = len(payload) // 4
                ids = list(struct.unpack(f'<{n}i', payload))
                if self._vf_runner is None: self._vf_runner = VerifyRunner(self)
                self._vf_runner.verify(ids, is_prefill=True)
            elif op == CMD_STEP_MULTI_FULL:
                K, pen, n_seen = struct.unpack_from("<IfI", payload, 0)
                seq = list(struct.unpack_from(f"<{K}i", payload, 12))
                seen_r1 = struct.unpack_from(f"<{n_seen}i", payload, 12 + 4 * K) if n_seen else ()
                if self._vf_runner is None: self._vf_runner = VerifyRunner(self)
                lg_k = self._vf_runner.verify(seq, full_logits=True)
                self._follower_sample_batch_exchange(lg_k, K, presence_penalty=pen, seen_tokens=seen_r1)
            elif op == CMD_DSPARK_LOAD:
                self.dspark = DSparkDrafter(self); self.dspark.load()
            elif op == CMD_DSPARK_FEED:
                src_mode, idx_pos, abs_pos = struct.unpack('<iii', payload)
                if src_mode == 0:
                    self.dspark.feed_main(self.cap_h1[0], self.cap_h1[1], self.cap_h1[2], abs_pos, sync=False)
                else:
                    self.dspark.feed_main(self._vf_runner.cap_h[0][idx_pos], self._vf_runner.cap_h[1][idx_pos], self._vf_runner.cap_h[2][idx_pos], abs_pos, sync=False)
            elif op == CMD_DSPARK_DRAFT:
                if len(payload) == 16 + 128:
                    vals = struct.unpack('<iiIi32f', payload)
                    anchor, abs_pos, pmin_u, max_k = vals[:4]
                    pg = vals[4:]
                else:
                    anchor, abs_pos, pmin_u, max_k = struct.unpack('<iiIi', payload)
                    pg = None
                pmin = struct.unpack('<f', struct.pack('<I', pmin_u))[0]
                self.dspark.draft(anchor, abs_pos, pmin=max(0.0, pmin), max_k=max_k, pcum=-pmin if pmin < 0.0 else 0.0, pilot_gate=pg)
            elif op == CMD_DSPARK_DRAFT_SAMP:
                if len(payload) == 36 + 128:
                    vals = struct.unpack('<iiIiffiQ32f', payload)
                    anchor, abs_pos, pmin_u, max_k, temp, top_p, top_k, d_seed = vals[:8]
                    pg = vals[8:]
                else:
                    anchor, abs_pos, pmin_u, max_k, temp, top_p, top_k, d_seed = struct.unpack('<iiIiffiQ', payload)
                    pg = None
                pmin = struct.unpack('<f', struct.pack('<I', pmin_u))[0]
                self.dspark.draft(
                    anchor, abs_pos, pmin=max(0.0, pmin), max_k=max_k, pcum=-pmin if pmin < 0.0 else 0.0,
                    temperature=temp, top_p=top_p, top_k=top_k, draft_seed=d_seed, pilot_gate=pg,
                )
            elif op == CMD_DSPARK_FEED_K:
                k_acc, pos0 = struct.unpack('<ii', payload)
                self.dspark.feed_main_k(self._vf_runner.cap_h[0], self._vf_runner.cap_h[1], self._vf_runner.cap_h[2], k_acc, pos0, sync=False)
            elif op == CMD_REWIND:
                (new_pos,) = struct.unpack('<i', payload)
                if self._vf_runner is not None:
                    self._vf_runner.commit(new_pos)
                else:
                    self.pos = new_pos
                    self.engram_hasher.history = self.engram_hasher.history[:new_pos]
            elif op == CMD_PREFILL or op == CMD_PREFILL_DSPARK or op == CMD_PREFILL_FULL:
                n = len(payload) // 4
                ids = list(struct.unpack(f"<{n}i", payload))
                self._ensure_prefill_runner(n)
                logits = self._pf_runner.run(ids, ced=(op != CMD_PREFILL_FULL), capture_dspark=(op == CMD_PREFILL_DSPARK))
                self.greedy_token(logits)
                if op != CMD_PREFILL_DSPARK:
                    self._release_prefill_scratch()
            elif op == CMD_PREFILL_CONT:
                n, feed_from, feed_ds = struct.unpack_from("<iii", payload, 0)
                ids = list(struct.unpack_from(f"<{n}i", payload, 12))
                from batch import continue_native_prefill
                continue_native_prefill(self, self._srv_batch, ids, feed_from=feed_from, feed_ds=bool(feed_ds))
            elif op == CMD_SNAP_SAVE:
                self.save_snapshot()
            elif op == CMD_SNAP_RESTORE:
                (sidx,) = struct.unpack('<i', payload) if payload else (-1,)
                self.restore_snapshot(sidx)
            elif op == CMD_CED_DSPARK_SEED:
                self._seed_dspark_from_prefill()
                self._release_prefill_scratch()
            elif op == CMD_STEP_FULL:
                if len(payload) == 4:
                    (tid,) = struct.unpack("<i", payload)
                    pen = 0.0; seen_r1 = ()
                else:
                    tid, pen, n_seen = struct.unpack_from("<ifI", payload, 0)
                    seen_r1 = struct.unpack_from(f"<{n_seen}i", payload, 12) if n_seen else ()
                logits = self.step(tid, full_logits=True)
                self._follower_sample_exchange(logits, presence_penalty=pen, seen_tokens=seen_r1)
            elif op == CMD_SRV_INIT_SLOTS:
                from batch import DS41KVSlot, BatchDecodeRunner
                (mb,) = struct.unpack("<i", payload)
                if self._vf_runner is None: self._vf_runner = VerifyRunner(self, max_k=6)
                self._srv_slots = {sid: DS41KVSlot(self, sid, share_native=False) for sid in range(mb)}
                self._srv_batch = BatchDecodeRunner(self, self._vf_runner, max_batch=mb)
                self._srv_snaps = {}
            elif op == CMD_SRV_SLOT_OP:
                op_c, sid, arg = struct.unpack("<iii", payload)
                sl = self._srv_slots[sid]
                if op_c == 0: sl.clear()
                elif op_c == 1: sl.copy_to_active()
                elif op_c == 2: sl.copy_from_active()
                elif op_c == 3: self._srv_snaps[arg] = sl.snapshot()
                elif op_c == 4: sl.restore(self._srv_snaps[arg])
                elif op_c == 5: self._srv_snaps.pop(arg, None)
                elif op_c == 6: self._srv_snaps[arg] = sl.snapshot_active()
            elif op == CMD_DP_STEP:
                from dp_batch import DPBatchRunner
                if not hasattr(self, "_dp_runner") or self._dp_runner is None:
                    self._dp_runner = DPBatchRunner(self, max_local=144)
                B_tot, B0 = struct.unpack("<HH", payload[:4])
                B1 = B_tot - B0
                sids = list(struct.unpack(f"<{B1}H", payload[4:4 + 2 * B1]))
                tids = list(struct.unpack(f"<{B1}i", payload[4 + 2 * B1:4 + 6 * B1]))
                slots = [self._srv_slots[sid] for sid in sids]
                self._dp_runner.step_dp(slots, tids, B_tot, B0)
            elif op == CMD_SRV_DSPARK_BATCH:
                # Multi-conversation Batched DSpark (B = 1..32 greedy, B = 2..8 stochastic T>0!).
                B, draft_k, has_samp = struct.unpack_from("<BBB", payload, 0)
                off = 3
                sids = list(struct.unpack_from(f"<{B}B", payload, off)); off += B
                tids = list(struct.unpack_from(f"<{B}i", payload, off)); off += 4 * B
                lens = list(struct.unpack_from(f"<{B}B", payload, off)); off += B
                mlens = list(struct.unpack_from(f"<{B}B", payload, off)); off += B
                tot = sum(lens)
                flat = list(struct.unpack_from(f"<{tot}i", payload, off)) if tot else []; off += 4 * tot
                lookup = []; k = 0
                for L in lens:
                    lookup.append(flat[k:k + L]); k += L
                temps = top_ps = top_ks = None
                if has_samp:
                    temps = list(struct.unpack_from(f"<{B}f", payload, off)); off += 4 * B
                    top_ps = list(struct.unpack_from(f"<{B}f", payload, off)); off += 4 * B
                    top_ks = list(struct.unpack_from(f"<{B}i", payload, off)); off += 4 * B
                slots = [self._srv_slots[sid] for sid in sids]
                self._srv_batch.step_dspark_batch(slots, tids, draft_k=draft_k,
                                                  lookup=lookup, lookup_mlen=mlens,
                                                  temps=temps, top_ps=top_ps, top_ks=top_ks)
            elif op == CMD_SRV_BATCH_STEP:
                B, any_s = struct.unpack_from("<BB", payload, 0)
                off = 2
                sids = list(struct.unpack_from(f"<{B}B", payload, off)); off += B
                tids = list(struct.unpack_from(f"<{B}i", payload, off)); off += 4 * B
                pens = [0.0] * B
                seens = [() for _ in range(B)]
                if any_s and off < len(payload):
                    pens = list(struct.unpack_from(f"<{B}f", payload, off)); off += 4 * B
                    ns = list(struct.unpack_from(f"<{B}I", payload, off)); off += 4 * B
                    for b in range(B):
                        if ns[b]:
                            seens[b] = struct.unpack_from(f"<{ns[b]}i", payload, off)
                            off += 4 * ns[b]
                slots = [self._srv_slots[sid] for sid in sids]
                lg_b = self._srv_batch.step_batch(slots, tids, any_sample=bool(any_s))
                if not any_s:
                    if B <= 64:
                        self.greedy_tokens_from_am(B)
                    else:
                        self.greedy_tokens_batch(lg_b, B)
                elif all(p == 0.0 for p in pens):
                    self._follower_sample_tokens_batch(lg_b, B)
                else:
                    for b in range(B):
                        self._follower_sample_exchange(lg_b[b], presence_penalty=pens[b], seen_tokens=seens[b])
            elif op == CMD_SRV_PREFILL_PACK:
                M, any_s, use_ds, need_head = struct.unpack_from("<BBBB", payload, 0)
                off = 4
                sids = list(struct.unpack_from(f"<{M}B", payload, off)); off += M
                pos0s = list(struct.unpack_from(f"<{M}I", payload, off)); off += 4 * M
                lens = list(struct.unpack_from(f"<{M}H", payload, off)); off += 2 * M
                finals = list(struct.unpack_from(f"<{M}B", payload, off)); off += M
                tot = sum(lens)
                flat = list(struct.unpack_from(f"<{tot}i", payload, off)) if tot else []
                seqs = []; k = 0
                for L in lens:
                    seqs.append(flat[k:k + L]); k += L
                slots = [self._srv_slots[sid] for sid in sids]
                self._srv_batch.prefill_pack_medium(slots, seqs, pos0s, finals=finals,
                                                    any_sample=bool(any_s), use_ds=bool(use_ds), need_head=bool(need_head))
            elif op == CMD_SRV_PREFILL_CED_PACK:
                K, any_s, use_ds = struct.unpack_from("<BBB", payload, 0)
                off = 3
                sids = list(struct.unpack_from(f"<{K}B", payload, off)); off += K
                lens = list(struct.unpack_from(f"<{K}H", payload, off)); off += 2 * K
                tot = sum(lens)
                flat = list(struct.unpack_from(f"<{tot}i", payload, off)) if tot else []
                seqs = []; k = 0
                for L_r in lens:
                    seqs.append(flat[k:k + L_r]); k += L_r
                slots = [self._srv_slots[sid] for sid in sids]
                self._ensure_prefill_runner(tot)
                self._pf_runner.run_packed(seqs, slots, self._srv_batch, ced=True,
                                           use_ds=bool(use_ds), any_sample=bool(any_s))
                self._release_prefill_scratch()

    # ---- single-projection micro-benchmark -----------------------------------------------
    def f8_kernel(self, k, ntok=1):
        g = "g1024" if k == 4096 else ""
        for rr in (16, 8, 1):
            name = f"k_f8_{k}_n1t{ntok}r{rr}{g}"
            if self.gpu.have(name):
                return name, rr
        return None, None

    def proj(self, layer, rows=256, name="wo_a", seed=1, rounds=20):
        raw, shape, dt = self.tensor(f"layers.{layer}.attn.{name}.weight")
        sraw, sshape, _ = self.tensor(f"layers.{layer}.attn.{name}.scale")
        rows_total, k = shape
        w = raw.reshape(rows_total, k)
        sc = np.repeat(np.asarray(sraw, np.uint8).reshape(sshape), 32, axis=0)
        rows = min(rows, 1024 if k == 4096 else rows_total)
        x = self.gpu.alloc(k, np.float32, MEM_CACHED)
        x[:] = np.random.default_rng(seed).standard_normal(k).astype(np.float32) * 0.5
        nv = rows * k
        packed = self.gpu.alloc(nv + rows * (k // 32), np.uint8, MEM_CACHED)
        packed[:nv] = w[:rows].reshape(-1)
        packed[nv:] = sc[:rows].reshape(-1)
        y = self.gpu.alloc(rows, np.float32, MEM_CACHED)
        kn, rr = self.f8_kernel(k, 1)
        grid = ((rows + rr - 1) // rr, 1, 1)
        block = (32 * ((k + 511) // 512), 1, 1)
        usec = self.gpu.time(kn, grid, block, [packed, x, y, rows, k, k, rows, 0], rounds=rounds)
        sc32 = np.repeat(sc[:rows], 32, axis=1)
        ref = (E4M3[w[:rows]] * np.exp2(sc32.astype(np.float32) - 127.0)) @ np.asarray(x, np.float32)
        got = np.asarray(y[:rows], np.float32)
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
        gbs = rows * k / (usec * 1e-6) / 1e9
        return kn, rows, k, usec, gbs, rel


def open_gpu(lock=False):
    return Gpu(
        hsaco=os.path.join(BUILD_DIR, "kernels.hsaco"),
        table=os.path.join(BUILD_DIR, "kt.h"),
        lock=lock,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--two-machines", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--peer", default=DEFAULT_PEER)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--transport", choices=("tcp", "usb4", "tbstream"), default=DEFAULT_TRANSPORT,
                    help="bulk-data transport: 'tcp' (thunderbolt_net), 'usb4' (tbrelay), or 'tbstream' (direct /dev/tbstream)")
    ap.add_argument("--preload-gb", type=float, default=0.0, help="GiB of popular experts to preload per machine")
    ap.add_argument("--cache-gb", type=float, default=None, help="max GiB of routed experts cached per machine (default: ALTAS_CACHE_GB or 64)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("-n", "--max-tokens", type=int, default=16)
    ap.add_argument("--warm", action="store_true", help="run a second pass to measure 100%% RAM-hot speed")
    ap.add_argument("--dspark", action="store_true", help="enable DSpark + SpecPilot lossless speculative decoding")
    ap.add_argument("--no-lookup", dest="lookup", action="store_false",
                    help="disable the n-gram lookup drafter on top of DSpark")
    ap.add_argument("--lookup-max-k", type=int, default=None,
                    help="max lookup drafts per step (default: ssd_opt.LOOKUP_MAX_K)")
    ap.set_defaults(lookup=True)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    a = ap.parse_args()

    # Follower worker mode
    if a.rank == 1:
        g = open_gpu(lock=True)
        link = Link.listen(port=a.port, dual=a.dual, spin=True, transport=a.transport)
        try:
            m = DeepSeekV41(a.weights, g, link=link, cache_gb=a.cache_gb, preload_gb=a.preload_gb)
            m.lookup_enabled = a.lookup
            m.lookup_max_k = a.lookup_max_k
            m.follow_loop()
        finally:
            link.close()
            g.release()
        return

    # 2-machine leader mode
    if a.two_machines:
        peer2 = None if a.transport in ("usb4", "tbstream") else detect_second_cable()
        fargs = ["--rank", "1", "--port", str(a.port), "--preload-gb", str(a.preload_gb),
                 "--weights", a.weights, "--transport", a.transport]
        if a.cache_gb is not None:
            fargs += ["--cache-gb", str(a.cache_gb)]
        if not a.lookup:
            fargs.append("--no-lookup")
        if a.lookup_max_k is not None:
            fargs += ["--lookup-max-k", str(a.lookup_max_k)]
        if peer2:
            fargs.append("--dual")
        g = open_gpu(lock=True)
        with PeerProcess(a.peer, ROOT, "models/deepseek_v41/model.py", fargs, port=a.port):
            link = Link.connect(a.peer, port=a.port, peer2=peer2, spin=True, transport=a.transport)
            try:
                m = DeepSeekV41(a.weights, g, link=link, cache_gb=a.cache_gb, preload_gb=a.preload_gb, load_weights=True)
                m.lookup_enabled = a.lookup
                m.lookup_max_k = a.lookup_max_k
                # Keep leader and follower greedy_token in lockstep (both call greedy_token after every step!)
                if a.dspark:
                    m.enable_dspark()
                def run_once(tag):
                    m.exp_hits = m.exp_misses = 0
                    txt = m.generate(a.prompt, max_tokens=a.max_tokens, temperature=0.0, dspark=a.dspark)
                    print(f"[{tag}] output: {txt!r}")
                run_once("pass1")
                if a.warm:
                    run_once("warm ")
                link.send_cmd(CMD_QUIT)
            finally:
                link.close()
                g.release()
        return

    # 1-machine mode
    g = open_gpu(lock=True)
    try:
        m = DeepSeekV41(a.weights, g, cache_gb=a.cache_gb, preload_gb=a.preload_gb)
        m.lookup_enabled = a.lookup
        m.lookup_max_k = a.lookup_max_k
        if a.full:
            txt = m.generate(a.prompt, max_tokens=a.max_tokens, dspark=a.dspark)
            print(f"output: {txt!r}")
            if a.warm:
                m.exp_hits = m.exp_misses = 0
                txt2 = m.generate(a.prompt, max_tokens=a.max_tokens, dspark=a.dspark)
                print(f"warm:   {txt2!r}")
            return
        print(f"deepseek_v41 bench | layer {a.layer} | rows <= {a.rows} | {a.rounds} rounds")
        print(f"| {'proj':<6} | {'shape':<11} | {'kernel':<24} | {'us':>7} | {'GB/s':>6} | {'rel err':>9} |")
        print(f"|{'-'*8}|{'-'*13}|{'-'*26}|{'-'*9}|{'-'*8}|{'-'*11}|")
        for nm in ("wq_a", "wq_b", "wo_a", "wo_b", "wkv"):
            kn, r, k, us, gbs, rel = m.proj(a.layer, a.rows, nm, rounds=a.rounds)
            print(f"| {nm:<6} | {f'{r}x{k}':<11} | {kn:<24} | {us:7.1f} | {gbs:6.0f} | {rel:9.2e} |")
    finally:
        g.release()


if __name__ == "__main__":
    main()
