"""Lossless adaptive bit-pack codec for DeepSeek MXFP4 expert E8M0 scale tensors.

E8M0 scales are byte exponents with very low entropy (~0.93 bits/scale in practice:
~99.9% are 0x78/0x79). For every tensor we pick the smallest lossless mode among:
  bits=0 : raw bytes (368,640 B)
  bits=1 : 1-bit index into top-2 table + escape list (pos uint32, val uint8)
  bits=2 : 2-bit index into top-4 table + escapes
  bits=4 : 4-bit index into top-16 table + escapes
Blob header per tensor: <B bits><I n_esc>[table K bytes][packed bytes][esc positions uint32*n_esc][esc values uint8*n_esc]
Blob decode writes directly into the target numpy uint8 views (weights-first GPU slot layout).
"""
import struct
import numpy as np

# Per-byte LUTs mapping packed byte -> k-bit code values in little-endian value order.
_BYTES = np.arange(256, dtype=np.uint16)
_LUT1 = ((_BYTES[:, None] >> np.arange(8, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
_LUT2 = ((_BYTES[:, None] >> (2 * np.arange(4, dtype=np.uint16)[None, :])) & 3).astype(np.uint8)
_LUT4 = ((_BYTES[:, None] >> (4 * np.arange(2, dtype=np.uint16)[None, :])) & 15).astype(np.uint8)
_LUTS = {1: _LUT1, 2: _LUT2, 4: _LUT4}


def encode_scale_tensor(s):
    """Choose the smallest lossless encoding for one E8M0 scale tensor (uint8 1-D array)."""
    s = np.ascontiguousarray(s, dtype=np.uint8)
    n = int(s.size)
    assert n % 8 == 0, n
    cnt = np.bincount(s, minlength=256)
    best = None
    for bits in (1, 2, 4):
        K = 1 << bits
        top = np.argsort(-cnt, kind="stable")[:K].astype(np.uint8)
        # Stable ordering by (count desc, value asc) already; keep table compact.
        lut = np.full(256, -1, dtype=np.int16)
        lut[top] = np.arange(K, dtype=np.int16)
        codes = lut[s]
        esc_pos = np.flatnonzero(codes < 0).astype("<u4")
        n_esc = int(esc_pos.size)
        if n_esc > 0xFFFFFFFF:
            continue
        safe = codes.copy()
        safe[codes < 0] = 0
        safe = safe.astype(np.uint8)
        if bits == 1:
            packed = np.packbits(safe, bitorder="little")
        elif bits == 2:
            c = safe.reshape(-1, 4).astype(np.uint8)
            packed = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
        else:
            c = safe.reshape(-1, 2).astype(np.uint8)
            packed = c[:, 0] | (c[:, 1] << 4)
        packed = np.ascontiguousarray(packed, dtype=np.uint8)
        esc_vals = s[esc_pos]
        blob = (struct.pack("<BI", bits, n_esc) + top.tobytes() +
                packed.tobytes() + esc_pos.tobytes() + esc_vals.tobytes())
        if best is None or len(blob) < len(best):
            best = blob
    raw = struct.pack("<BI", 0, 0) + s.tobytes()
    if len(raw) < len(best):
        best = raw
    return best


def encode_scales(scale_arrays):
    return b"".join(encode_scale_tensor(s) for s in scale_arrays)


def decode_scales_into(blob, out_arrays):
    """Decode a blob produced by encode_scales() into the given uint8 1-D arrays (in-place)."""
    mv = memoryview(blob)
    pos = 0
    for out in out_arrays:
        bits, n_esc = struct.unpack_from("<BI", mv, pos)
        pos += 5
        n = int(out.size)
        if bits == 0:
            out[:] = np.frombuffer(mv, dtype=np.uint8, count=n, offset=pos)
            pos += n
            continue
        K = 1 << bits
        table = np.frombuffer(mv, dtype=np.uint8, count=K, offset=pos)
        pos += K
        packed_len = n * bits // 8
        packed = np.frombuffer(mv, dtype=np.uint8, count=packed_len, offset=pos)
        pos += packed_len
        if bits == 1:
            # 2-symbol fast path: unpack bits then map in-place with uint8 wrap arithmetic.
            bitv = np.unpackbits(packed, bitorder="little")
            out[:] = bitv
            out *= np.uint8((int(table[1]) - int(table[0])) & 255)
            out += np.uint8(table[0])
        else:
            mapped = table[_LUTS[bits]]  # (256, 8/bits) -> values
            np.take(mapped, packed, axis=0, out=out.reshape(-1, 8 // bits))
        if n_esc:
            esc_pos = np.frombuffer(mv, dtype="<u4", count=n_esc, offset=pos)
            pos += 4 * n_esc
            esc_vals = np.frombuffer(mv, dtype=np.uint8, count=n_esc, offset=pos)
            pos += n_esc
            out[esc_pos] = esc_vals
    return pos
