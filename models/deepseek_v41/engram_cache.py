"""In-RAM lossless packed E8M0 scale table for Engram embedding rows.

Engram scales are separate (384M rows x 8 bytes = 3 GB/layer) from the 98 GB weight table;
every decode token gathers 24 scales per layer from a random 3 GB mmap, triggering a second
random page fault per row (~30 ms/token on NVMe). In practice each layer has <=6 distinct
E8M0 exponent values (117..122); the top-2 cover ~97-92% of rows (all 8 bytes in {top0, top1}),
so packing each compact row into 1 byte (8 x 1-bit codes) + an exception table is lossless:
  - packed     (N, 1) uint8 : 8 x 1-bit codes for top-2 symbols (1 byte/row)
  - exc_ids    (M,) uint32  : sorted row ids needing top-4 symbols (codes 2/3)
  - exc_codes  (M, 2) uint8 : 2-bit packed codes for those rows (uses table[0..3])
  - raw_ids    (R,) uint32  : rare rows with values outside top-4 (raw fallback)
  - raw_vals   (R, 8) uint8 : exact original bytes for those raw rows
Total ~1.0 GB for the 2 layers (vs 1.54 GB at 2-bit), with microsecond lookups and zero
page faults. Legacy 2-bit tables (packed shape (N,2)) remain supported by the loader.
"""
import collections
import ctypes
import errno
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _MLOCK = _LIBC.mlock
    _MLOCK.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _MLOCK.restype = ctypes.c_int
    _PREAD = _LIBC.pread
    _PREAD.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
    _PREAD.restype = ctypes.c_ssize_t
except Exception:
    _LIBC = None
    _MLOCK = None
    _PREAD = None


def _mlock_arrays(arrays, what="engram"):
    """Pin RAM arrays with mlock so the kernel does not swap out hot runtime tables.
    Opt-out with ATHENA_MLOCK_ENGRAM=0; harmless fallback if mlock fails or RLIMIT forbids it."""
    if _MLOCK is None or os.environ.get("ATHENA_MLOCK_ENGRAM", "1") == "0":
        return False
    total = 0
    ok = True
    for arr in arrays:
        if arr is None or arr.size == 0:
            continue
        try:
            if _MLOCK(ctypes.c_void_p(int(arr.ctypes.data)), ctypes.c_size_t(int(arr.nbytes))) == 0:
                total += int(arr.nbytes)
            else:
                err = ctypes.get_errno()
                reason = os.strerror(err) if _LIBC is not None else f"errno {err}"
                print(f"[engram-scale] mlock {what} {arr.nbytes / 1e6:.0f} MB failed: {reason} (continuing unlocked)", flush=True)
                ok = False
        except Exception as exc:
            print(f"[engram-scale] mlock {what} failed: {exc} (continuing unlocked)", flush=True)
            ok = False
    if total:
        print(f"[engram-scale] mlock {what} {total / 1e6:.0f} MB {'OK' if ok else 'PARTIAL'}", flush=True)
    return ok


# packed byte -> four 2-bit codes (little-endian code order)
_CODES2 = ((np.arange(256, dtype=np.uint16)[:, None] >> (2 * np.arange(4, dtype=np.uint16)[None, :])) & 3).astype(np.uint8)
# packed byte -> eight 1-bit codes (bit j = symbol 0/1 for row byte j)
_BITS1 = ((np.arange(256, dtype=np.uint16)[:, None] >> np.arange(8, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
_SAMPLE_ROWS = 4096
_SAMPLE_CHUNKS = 128


class EngramScaleTable:
    """Drop-in replacement for the (N, 8) uint8 scale array supporting fancy indexing `tab[hids]`."""

    def __init__(self, es_2d, chunk_rows=1 << 20, verbose=False):
        es = es_2d
        n = int(es.shape[0])
        # Sample ~524k rows spread across the table for top-4 symbol table.
        step = max(1, n // (_SAMPLE_ROWS * _SAMPLE_CHUNKS))
        hist = np.zeros(256, dtype=np.int64)
        for k in range(_SAMPLE_CHUNKS):
            r0 = min(n, k * _SAMPLE_ROWS * step)
            r1 = min(n, r0 + _SAMPLE_ROWS)
            if r1 <= r0:
                break
            hist += np.bincount(es[r0:r1].reshape(-1), minlength=256)
        nz = np.flatnonzero(hist)
        order = nz[np.argsort(-hist[nz], kind="stable")]
        table = np.zeros(4, dtype=np.uint8)
        top = order[:4]
        table[:len(top)] = top.astype(np.uint8)
        remap = np.full(256, -1, dtype=np.int16)
        remap[table[:len(top)]] = np.arange(len(top), dtype=np.int16)
        self.table = table
        self.bits = 1
        self.lut = table[_CODES2]       # 2-bit decode (exception rows + legacy/2-bit)
        self.lut1 = table[_BITS1]       # 1-bit decode -> (256, 8)

        packed = np.empty((n, 1), dtype=np.uint8)
        exc_ids = []
        exc_codes = []
        raw_ids = []
        raw_vals = []
        for start in range(0, n, chunk_rows):
            end = min(n, start + chunk_rows)
            s = np.asarray(es[start:end])
            codes = remap[s]  # (m, 8) int16, -1 = outside top-4
            bad4 = codes < 0
            row_raw = bad4.any(axis=1)
            row_exc = row_raw | (codes >= 2).any(axis=1)
            # 1-bit base: table[0] -> 0, table[1] -> 1 (exception rows are overridden)
            bits = (codes[:, 0] == 1).astype(np.uint8)
            for j in range(1, 8):
                bits |= (codes[:, j] == 1).astype(np.uint8) << j
            packed[start:end, 0] = bits
            if row_exc.any():
                ridx = np.flatnonzero(row_exc)
                exc_ids.append((start + ridx).astype(np.uint32))
                c = codes[ridx].copy()
                if bad4.any():
                    c[c < 0] = 0  # placeholder; exact bytes come from raw_ids/raw_vals
                cu = c.astype(np.uint8)
                ec = np.empty((len(ridx), 2), dtype=np.uint8)
                ec[:, 0] = cu[:, 0] | (cu[:, 1] << 2) | (cu[:, 2] << 4) | (cu[:, 3] << 6)
                ec[:, 1] = cu[:, 4] | (cu[:, 5] << 2) | (cu[:, 6] << 4) | (cu[:, 7] << 6)
                exc_codes.append(ec)
                if row_raw.any():
                    raw_ids.append((start + np.flatnonzero(row_raw)).astype(np.uint32))
                    raw_vals.append(s[row_raw].copy())
        self.packed = packed
        self.exc_ids = np.concatenate(exc_ids) if exc_ids else np.empty(0, dtype=np.uint32)
        if exc_codes:
            self.exc_codes = np.concatenate(exc_codes, axis=0).reshape(-1, 2)
        else:
            self.exc_codes = np.empty((0, 2), dtype=np.uint8)
        self.raw_ids = np.concatenate(raw_ids) if raw_ids else np.empty(0, dtype=np.uint32)
        self.raw_vals = np.concatenate(raw_vals, axis=0) if raw_vals else np.empty((0, 8), dtype=np.uint8)
        self.exc_vals = None
        self._lock_ram()
        if verbose:
            print(f"[engram-scale] {n} rows -> 1-bit {packed.nbytes/1e6:.0f} MB + "
                  f"{self.exc_ids.size} exc rows ({self.exc_ids.size/n*100:.3f}%, "
                  f"{self.exc_codes.nbytes/1e6:.0f} MB codes; {self.raw_ids.size} raw) = "
                  f"{self.nbytes/1e6:.0f} MB RAM total, table={table.tolist()}",
                  flush=True)

    def _lock_ram(self):
        if self.bits == 2:
            arrays = (self.packed, self.exc_ids, self.exc_vals)
        else:
            arrays = (self.packed, self.exc_ids, self.exc_codes, self.raw_ids, self.raw_vals)
        _mlock_arrays(arrays, "scales")

    @property
    def nbytes(self):
        if self.bits == 2:
            return int(self.packed.nbytes + self.exc_ids.nbytes + self.exc_vals.nbytes)
        return int(self.packed.nbytes + self.exc_ids.nbytes + self.exc_codes.nbytes +
                   self.raw_ids.nbytes + self.raw_vals.nbytes)

    @classmethod
    def from_arrays(cls, table, packed, exc_ids, exc_codes_or_vals, raw_ids=None, raw_vals=None):
        obj = cls.__new__(cls)
        obj.table = np.ascontiguousarray(table, dtype=np.uint8)
        obj.lut = obj.table[_CODES2]
        obj.lut1 = obj.table[_BITS1]
        obj.packed = np.ascontiguousarray(packed, dtype=np.uint8)
        obj.exc_ids = np.ascontiguousarray(exc_ids, dtype=np.uint32)
        if obj.packed.ndim != 2:
            raise ValueError(f"bad packed shape {obj.packed.shape}")
        if obj.packed.shape[1] == 2:
            obj.bits = 2
            obj.exc_vals = np.ascontiguousarray(exc_codes_or_vals, dtype=np.uint8).reshape(-1, 8)
            obj.exc_codes = None
            obj.raw_ids = None
            obj.raw_vals = None
            if obj.exc_vals.shape[0] != obj.exc_ids.size:
                raise ValueError("exc_ids / exc_vals count mismatch")
        elif obj.packed.shape[1] == 1:
            obj.bits = 1
            obj.exc_vals = None
            obj.exc_codes = np.ascontiguousarray(exc_codes_or_vals, dtype=np.uint8).reshape(-1, 2)
            if obj.exc_codes.shape[0] != obj.exc_ids.size:
                raise ValueError("exc_ids / exc_codes count mismatch")
            obj.raw_ids = np.ascontiguousarray(
                raw_ids if raw_ids is not None else np.empty(0, dtype=np.uint32), dtype=np.uint32)
            obj.raw_vals = np.ascontiguousarray(
                raw_vals if raw_vals is not None else np.empty((0, 8), dtype=np.uint8),
                dtype=np.uint8).reshape(-1, 8)
            if obj.raw_vals.shape[0] != obj.raw_ids.size:
                raise ValueError("raw_ids / raw_vals count mismatch")
        else:
            raise ValueError(f"bad packed shape {obj.packed.shape}")
        obj._lock_ram()
        return obj

    def save_npz(self, path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            if self.bits == 2:
                np.savez(fh, table=self.table, packed=self.packed,
                         exc_ids=self.exc_ids, exc_vals=self.exc_vals)
            else:
                np.savez(fh, table=self.table, packed=self.packed,
                         exc_ids=self.exc_ids, exc_codes=self.exc_codes,
                         raw_ids=self.raw_ids, raw_vals=self.raw_vals)
        os.replace(tmp, path)

    @classmethod
    def load_npz(cls, path, n_rows):
        with np.load(path, allow_pickle=False) as z:
            packed = np.array(z["packed"], dtype=np.uint8, copy=True)
            if packed.shape == (n_rows, 2):
                if "exc_vals" not in z.files:
                    raise ValueError("legacy 2-bit npz missing exc_vals")
                tab = cls.from_arrays(np.array(z["table"]), packed,
                                      np.array(z["exc_ids"]), np.array(z["exc_vals"]))
            elif packed.shape == (n_rows, 1):
                raw_ids = np.array(z["raw_ids"]) if "raw_ids" in z.files else None
                raw_vals = np.array(z["raw_vals"]) if "raw_vals" in z.files else None
                tab = cls.from_arrays(np.array(z["table"]), packed,
                                      np.array(z["exc_ids"]), np.array(z["exc_codes"]),
                                      raw_ids, raw_vals)
            else:
                raise ValueError(f"packed shape {packed.shape} != {(n_rows, 1)} or {(n_rows, 2)}")
            return tab

    def __getitem__(self, hids):
        ids = np.asarray(hids)
        flat = ids.reshape(-1)
        if flat.dtype != np.int64:
            flat = flat.astype(np.int64, copy=False)
        out = np.empty((flat.size, 8), dtype=np.uint8)
        if self.bits == 2:
            b = self.packed[flat]  # (K, 2)
            out[:, :4] = self.lut[b[:, 0]]
            out[:, 4:] = self.lut[b[:, 1]]
            if self.exc_ids.size:
                q = flat.astype(self.exc_ids.dtype, copy=False)
                idx = np.searchsorted(self.exc_ids, q)
                idx_c = np.minimum(idx, self.exc_ids.size - 1)
                valid = self.exc_ids[idx_c] == q
                if np.any(valid):
                    out[valid] = self.exc_vals[idx_c[valid]]
            return out.reshape(ids.shape + (8,))
        b = self.packed[flat]  # (K, 1)
        out[:] = self.lut1[b[:, 0]]
        if self.exc_ids.size:
            q = flat.astype(self.exc_ids.dtype, copy=False)
            idx = np.searchsorted(self.exc_ids, q)
            idx_c = np.minimum(idx, self.exc_ids.size - 1)
            valid = self.exc_ids[idx_c] == q
            if np.any(valid):
                ec = self.exc_codes[idx_c[valid]]
                out[valid, :4] = self.lut[ec[:, 0]]
                out[valid, 4:] = self.lut[ec[:, 1]]
        if self.raw_ids.size:
            q = flat.astype(self.raw_ids.dtype, copy=False)
            ridx = np.searchsorted(self.raw_ids, q)
            ridx_c = np.minimum(ridx, self.raw_ids.size - 1)
            rvalid = self.raw_ids[ridx_c] == q
            if np.any(rvalid):
                out[rvalid] = self.raw_vals[ridx_c[rvalid]]
        return out.reshape(ids.shape + (8,))


class EngramWeightTable:
    """Read-optimized Engram FP8 weight table: scatter-gather random rows with parallel O_RDONLY
    buffered pread + small host LRU row cache (lossless, adaptive to actual n-gram traffic).
    Native fancy indexing `tab[hids]` returns shape hids.shape + (row_bytes,)."""

    def __init__(self, path, data_offset, shape, workers=32, cache_rows=None):
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            pass
        want_od = (os.environ.get("ATHENA_ENGRAM_ODIRECT", "1") != "0") and (_PREAD is not None)
        self.fd_od = -1
        if want_od and hasattr(os, "O_DIRECT"):
            try:
                self.fd_od = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            except OSError:
                self.fd_od = -1
        self._od_min_rows = int(os.environ.get("ATHENA_ENGRAM_ODIRECT_MIN_ROWS", "192"))
        self._tls = threading.local()
        self.base = int(data_offset)
        self.shape = tuple(int(s) for s in shape)
        self.n_rows = self.shape[0]
        self.row_bytes = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else 1
        if self.row_bytes <= 0:
            raise ValueError(shape)
        self.workers = int(workers)
        if cache_rows is None:
            cache_rows = int(os.environ.get("ATHENA_ENGRAM_ROW_CACHE", "0"))
        self.cache_rows = max(0, int(cache_rows))
        self._cache = collections.OrderedDict() if self.cache_rows else None
        self.hits = 0
        self.misses = 0
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="engram-w")

    def _od_buf(self, need):
        mm = getattr(self._tls, "mm", None)
        if mm is None or len(mm) < need:
            sz = max(8192, (need + 4095) & ~4095)
            mm = mmap.mmap(-1, sz)
            arr = np.frombuffer(mm, dtype=np.uint8)
            self._tls.mm = mm
            self._tls.arr = arr
            self._tls.ptr = arr.ctypes.data
        return self._tls.arr, self._tls.ptr

    def _read_group_od(self, args):
        offs, out, i0 = args
        fd = self.fd_od
        rb = self.row_bytes
        arr, ptr = self._od_buf(rb + 8192)
        for j, o in enumerate(offs):
            a = o & ~4095
            pad = o - a
            ln = ((pad + rb) + 4095) & ~4095
            got = 0
            while got < pad + rb:
                r = _PREAD(fd, ptr + got, ln - got, a + got)
                if r < 0:
                    e = ctypes.get_errno()
                    if e == errno.EINTR:
                        continue
                    raise OSError(e, f"engram O_DIRECT pread failed off={o}")
                if r == 0:
                    break
                got += r
            out[i0 + j] = arr[pad:pad + rb]

    def _read_group(self, offs):
        fd = self.fd
        rb = self.row_bytes
        return b"".join(os.pread(fd, rb, o) for o in offs)

    def _read_rows_into(self, offs, out):
        n = len(offs)
        if self.fd_od >= 0 and n >= self._od_min_rows:
            n_tasks = min(n, self.workers)
            gs = (n + n_tasks - 1) // n_tasks
            tasks = [(offs[i:i + gs], out, i) for i in range(0, n, gs)]
            for _ in self._pool.map(self._read_group_od, tasks):
                pass
            return
        raw = self._read_rows(offs)
        out[:] = np.frombuffer(raw, dtype=np.uint8).reshape(n, self.row_bytes)

    def _read_rows(self, offs):
        n = len(offs)
        rb = self.row_bytes
        if n <= 2:
            fd = self.fd
            return b"".join(os.pread(fd, rb, o) for o in offs)
        n_tasks = min(n, self.workers)
        gs = (n + n_tasks - 1) // n_tasks
        groups = [offs[i:i + gs] for i in range(0, n, gs)]
        return b"".join(self._pool.map(self._read_group, groups))

    def __getitem__(self, hids):
        ids = np.asarray(hids)
        flat = ids.reshape(-1)
        if flat.dtype != np.int64:
            flat = flat.astype(np.int64, copy=False)
        n = flat.size
        rb = self.row_bytes
        if n == 0:
            return np.empty(ids.shape + (rb,), dtype=np.uint8)
        # Batch lookups (verify/prefill/batched decode) dedup repeated n-gram rows; single
        # decode token (24 rows) keeps the low-overhead direct path.
        if n >= 32:
            uniq, inv = np.unique(flat, return_inverse=True)
        else:
            uniq, inv = flat, None
        nu = uniq.size
        cache = self._cache
        if cache is None:
            offs = (self.base + uniq * rb).tolist()
            out = np.empty((nu, rb), dtype=np.uint8)
            self._read_rows_into(offs, out)
        else:
            out = np.empty((nu, rb), dtype=np.uint8)
            miss_pos = []
            miss_ids = []
            for i, rid in enumerate(uniq.tolist()):
                val = cache.get(rid)
                if val is not None:
                    out[i] = np.frombuffer(val, dtype=np.uint8)
                    cache.move_to_end(rid)
                    self.hits += 1
                else:
                    miss_pos.append(i)
                    miss_ids.append(rid)
                    self.misses += 1
            if miss_ids:
                offs = [self.base + rid * rb for rid in miss_ids]
                arr = np.empty((len(offs), rb), dtype=np.uint8)
                self._read_rows_into(offs, arr)
                out[miss_pos] = arr
                for rid, row in zip(miss_ids, arr):
                    cache[rid] = row.tobytes()
                    if len(cache) > self.cache_rows:
                        cache.popitem(last=False)
        if inv is not None:
            out = out[inv]
        return out.reshape(ids.shape + (rb,))
