"""In-RAM lossless 2-bit packed E8M0 scale table for Engram embedding rows.

Engram scales are separate (384M rows x 8 bytes = 3 GB/layer) from the 98 GB weight table;
every decode token gathers 24 scales per layer from a random 3 GB mmap, triggering a second
random page fault per row (~30 ms/token on NVMe). In practice each layer has <=6 distinct
E8M0 exponent values (117..122) and the top-4 account for >99.998% of bytes, so packing each
row into 2 bytes (8 x 2-bit codes) + a tiny exception table is lossless and fits in ~768 MB
per layer of RAM, turning scale lookups into ~microseconds with zero page faults.
"""
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _MLOCK = _LIBC.mlock
    _MLOCK.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _MLOCK.restype = ctypes.c_int
except Exception:
    _LIBC = None
    _MLOCK = None


def _mlock_array(arr, what="engram"):
    """Pin a RAM array with mlock so the kernel does not swap out hot runtime tables.
    Opt-out with ATHENA_MLOCK_ENGRAM=0; harmless fallback if mlock fails or RLIMIT forbids it."""
    if _MLOCK is None or arr is None or arr.size == 0:
        return False
    if os.environ.get("ATHENA_MLOCK_ENGRAM", "1") == "0":
        return False
    try:
        addr = int(arr.ctypes.data)
        size = int(arr.nbytes)
        if _MLOCK(ctypes.c_void_p(addr), ctypes.c_size_t(size)) == 0:
            print(f"[engram-scale] mlock {what} {size / 1e6:.0f} MB OK", flush=True)
            return True
        err = ctypes.get_errno()
        reason = os.strerror(err) if _LIBC is not None else f"errno {err}"
        print(f"[engram-scale] mlock {what} {size / 1e6:.0f} MB failed: {reason} (continuing unlocked)", flush=True)
    except Exception as exc:
        print(f"[engram-scale] mlock {what} failed: {exc} (continuing unlocked)", flush=True)
    return False

# packed byte -> four 2-bit codes (little-endian code order)
_CODES2 = ((np.arange(256, dtype=np.uint16)[:, None] >> (2 * np.arange(4, dtype=np.uint16)[None, :])) & 3).astype(np.uint8)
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
        self.lut = table[_CODES2]  # (256, 4) -> decoded scale values
        packed = np.empty((n, 2), dtype=np.uint8)
        exc_ids = []
        exc_vals = []
        for start in range(0, n, chunk_rows):
            end = min(n, start + chunk_rows)
            s = np.asarray(es[start:end])
            codes = remap[s]  # (m, 8) int16
            bad = codes < 0
            if bad.any():
                rb = np.flatnonzero(bad.any(axis=1))
                exc_ids.append((start + rb).astype(np.uint32))
                exc_vals.append(s[rb].copy())
                codes = codes.copy()
                codes[bad] = 0
            c = codes.astype(np.uint8)
            out = packed[start:end]
            out[:, 0] = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
            out[:, 1] = c[:, 4] | (c[:, 5] << 2) | (c[:, 6] << 4) | (c[:, 7] << 6)
        self.packed = packed
        self.exc_ids = np.concatenate(exc_ids) if exc_ids else np.empty(0, dtype=np.uint32)
        self.exc_vals = np.concatenate(exc_vals, axis=0) if exc_vals else np.empty((0, 8), dtype=np.uint8)
        _mlock_array(self.packed, "scales")
        if verbose:
            print(f"[engram-scale] {n} rows -> {packed.nbytes/1e6:.0f} MB packed, "
                  f"{self.exc_ids.size} exception rows ({self.exc_ids.size/n*100:.4f}%), table={table.tolist()}",
                  flush=True)

    @classmethod
    def from_arrays(cls, table, packed, exc_ids, exc_vals):
        obj = cls.__new__(cls)
        obj.table = np.ascontiguousarray(table, dtype=np.uint8)
        obj.lut = obj.table[_CODES2]
        obj.packed = np.ascontiguousarray(packed, dtype=np.uint8)
        obj.exc_ids = np.ascontiguousarray(exc_ids, dtype=np.uint32)
        obj.exc_vals = np.ascontiguousarray(exc_vals, dtype=np.uint8).reshape(-1, 8)
        _mlock_array(obj.packed, "scales")
        return obj

    def save_npz(self, path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, table=self.table, packed=self.packed,
                     exc_ids=self.exc_ids, exc_vals=self.exc_vals)
        os.replace(tmp, path)

    @classmethod
    def load_npz(cls, path, n_rows):
        with np.load(path, allow_pickle=False) as z:
            packed = np.array(z["packed"], dtype=np.uint8, copy=True)
            if packed.shape != (n_rows, 2):
                raise ValueError(f"packed shape {packed.shape} != {(n_rows, 2)}")
            return cls.from_arrays(np.array(z["table"]), packed,
                                   np.array(z["exc_ids"]), np.array(z["exc_vals"]))

    def __getitem__(self, hids):
        ids = np.asarray(hids)
        flat = ids.reshape(-1)
        if flat.dtype != np.int64:
            flat = flat.astype(np.int64, copy=False)
        b = self.packed[flat]  # (K, 2)
        out = np.empty((flat.size, 8), dtype=np.uint8)
        out[:, :4] = self.lut[b[:, 0]]
        out[:, 4:] = self.lut[b[:, 1]]
        if self.exc_ids.size:
            idx = np.searchsorted(self.exc_ids, flat)
            idx_c = np.minimum(idx, self.exc_ids.size - 1)
            valid = self.exc_ids[idx_c] == flat
            if np.any(valid):
                out[valid] = self.exc_vals[idx_c[valid]]
        return out.reshape(ids.shape + (8,))


class EngramWeightTable:
    """Read-optimized Engram FP8 weight table: scatter-gather random rows with parallel O_RDONLY
    buffered pread (16-32 NVMe reads in flight) instead of sequential mmap page faults.
    Native fancy indexing `tab[hids]` returns shape hids.shape + (row_bytes,)."""

    def __init__(self, path, data_offset, shape, workers=24):
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        self.base = int(data_offset)
        self.shape = tuple(int(s) for s in shape)
        self.n_rows = self.shape[0]
        self.row_bytes = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else 1
        if self.row_bytes <= 0:
            raise ValueError(shape)
        self.workers = int(workers)
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="engram-w")

    def _read_group(self, offs):
        fd = self.fd
        rb = self.row_bytes
        return b"".join(os.pread(fd, rb, o) for o in offs)

    def __getitem__(self, hids):
        ids = np.asarray(hids)
        flat = ids.reshape(-1)
        if flat.dtype != np.int64:
            flat = flat.astype(np.int64, copy=False)
        n = flat.size
        if n == 0:
            return np.empty(ids.shape + (self.row_bytes,), dtype=np.uint8)
        # Batch with duplicate rows (prefill/verify) benefits from dedup; single decode (24) skips overhead.
        if n >= 256:
            uniq, inv = np.unique(flat, return_inverse=True)
            offs = (self.base + uniq * self.row_bytes).tolist()
            n_tasks = min(len(offs), self.workers * 4)
            gs = (len(offs) + n_tasks - 1) // n_tasks
            groups = [offs[i:i + gs] for i in range(0, len(offs), gs)]
            raw = b"".join(self._pool.map(self._read_group, groups))
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(len(offs), self.row_bytes)
            out = arr[inv]
        else:
            offs = (self.base + flat * self.row_bytes).tolist()
            n_tasks = min(n, self.workers * 2)
            gs = (n + n_tasks - 1) // n_tasks
            groups = [offs[i:i + gs] for i in range(0, n, gs)]
            raw = b"".join(self._pool.map(self._read_group, groups))
            out = np.frombuffer(raw, dtype=np.uint8).reshape(n, self.row_bytes)
        return out.reshape(ids.shape + (self.row_bytes,))
