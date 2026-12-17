"""Multi-conversation Continuous Batching (B=2..6) & Radix KV Slot Pool for DeepSeek-V4.1-Flash.

Implements the model-agnostic `athena_serve` adapter contract for DeepSeek-V4.1-Flash:
  - DS41KVSlot        : isolated per-conversation GPU KV state (~32 MB/slot for max_seq=8192)
  - BatchDecodeRunner : true iteration-level continuous batching for B=2..6 independent conversations
                        in ONE shared-weight PM4-Graph pass (using k_rope_multi, k_copy_slot_multi,
                        k_sparse_attn_2kv_multi, k_head_i6_s1_t{B}, k_argmax_batch)!
  - DS41ServeAdapter  : plugs into athena_serve.ContinuousScheduler + RadixPrefixCache (B=1 -> DSpark, B>=2 -> BatchDecodeRunner).
"""
import copy, ctypes, os, struct, sys, time
import numpy as np
from athena_kfd import MEM_CACHED
from engram import EngramHasher
from chat import format_chat, parse_assistant_output, StreamSplitter
from ssd_opt import (SlotLookup, DraftGate,
                     LOOKUP_ENABLED, LOOKUP_MAX_K, VERIFY_ROWS)
try:
    from verify import _C_MOE_FAST, _C_ENG_DEQ, _C_ENG_UNPACK, _flib as _FAST_LIB, _KfdQueue, _KfdKernel
except Exception:
    _C_MOE_FAST = _C_ENG_DEQ = _C_ENG_UNPACK = _FAST_LIB = _KfdQueue = _KfdKernel = None


class _MdPackBufs(ctypes.Structure):
    _fields_ = [
        ("me_w", ctypes.c_void_p), ("me_s", ctypes.c_void_p), ("me_x", ctypes.c_void_p), ("me_y", ctypes.c_void_p),
        ("me_w2", ctypes.c_void_p), ("me_s2", ctypes.c_void_p), ("me_x2", ctypes.c_void_p), ("me_y2", ctypes.c_void_p),
        ("wm_a", ctypes.c_void_p), ("wm_w", ctypes.c_void_p), ("wm_s", ctypes.c_void_p), ("wm_c", ctypes.c_void_p),
        ("wm_m", ctypes.c_void_p),
        ("wm_a2", ctypes.c_void_p), ("wm_w2", ctypes.c_void_p), ("wm_s2", ctypes.c_void_p), ("wm_c2", ctypes.c_void_p),
        ("wm_m2", ctypes.c_void_p),
        ("p8_w", ctypes.c_void_p), ("p8_s", ctypes.c_void_p), ("p8_x", ctypes.c_void_p), ("p8_y", ctypes.c_void_p),
        ("p8_t", ctypes.c_void_p),
        ("p8_w2", ctypes.c_void_p), ("p8_s2", ctypes.c_void_p), ("p8_x2", ctypes.c_void_p), ("p8_y2", ctypes.c_void_p),
        ("p8_t2", ctypes.c_void_p),
        ("va_xn", ctypes.c_uint64), ("va_ex_bf", ctypes.c_uint64), ("va_eh1", ctypes.c_uint64), ("va_eh3", ctypes.c_uint64),
        ("va_eha", ctypes.c_uint64), ("va_eha_bf", ctypes.c_uint64), ("va_eo", ctypes.c_uint64),
    ]


_C_MD_PREP = None
_C_MD_PACK = None
_C_MD_EMIT = None
_C_GATHER_SPTR = None
if _FAST_LIB is not None:
    try:
        _mp_fn = _FAST_LIB.c_medium_moe_prep
        _mp_fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _mp_fn.restype = ctypes.c_int32
        _C_MD_PREP = _mp_fn
        _mw_fn = _FAST_LIB.c_medium_moe_pack_wave
        _mw_fn.argtypes = [
            ctypes.POINTER(_MdPackBufs),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _mw_fn.restype = None
        _C_MD_PACK = _mw_fn
        if _KfdQueue is not None and _KfdKernel is not None:
            _me_fn = _FAST_LIB.c_medium_moe_emit_wave
            _me_fn.argtypes = [
                ctypes.POINTER(_KfdQueue), ctypes.POINTER(_KfdKernel), ctypes.POINTER(_MdPackBufs),
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_void_p,
            ]
            _me_fn.restype = ctypes.c_int
            _C_MD_EMIT = _me_fn
            _gs_fn = _FAST_LIB.c_gather_slot_ptrs
            _gs_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
            _gs_fn.restype = ctypes.c_int32
            _C_GATHER_SPTR = _gs_fn
    except AttributeError:
        _C_MD_PREP = _C_MD_PACK = _C_MD_EMIT = _C_GATHER_SPTR = None


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class DS41KVSlot:
    """Isolated GPU KV state for one active conversation (shared buffers for sid=0 -> 0-copy B=1!)."""

    def __init__(self, model, sid, share_native=False):
        self.m = model
        self.sid = sid
        self.share_native = share_native
        g = model.gpu; hp = model.hp
        hd, win, ms = hp["head_dim"], hp["window"], model.max_seq
        ihd = hp["index_head_dim"]

        self.pos = 0
        self.tokens = []
        self._lk = None    # SlotLookup, built lazily for lookup drafting
        self._gate = None  # per-slot DraftGate (DSpark vs lookup)
        self.engram = model.engram_hasher if share_native else copy.copy(model.engram_hasher); self.engram.history = [] if not share_native else self.engram.history
        self.win_kv = []
        self.comp_kv = {}
        self.idx_k = {}
        self.idx_ks = {}
        self.comp_kv_st = {}
        self.comp_sc_st = {}

        for L, d in enumerate(model.layers):
            if share_native:
                self.win_kv.append(d["win_kv"])
                if d["has_comp"]:
                    self.comp_kv[L] = d["comp_kv_cache"]
                    self.idx_k[L] = d["idx_k_cache"]
                    self.idx_ks[L] = d["idx_ks_cache"]
                    if d["ratio"] > 1:
                        self.comp_kv_st[L] = d["comp_kv_st"]
                        self.comp_sc_st[L] = d["comp_sc_st"]
            else:
                self.win_kv.append(g.alloc((win + 64, hd), np.float32, MEM_CACHED))
                if d["has_comp"]:
                    init_seq = min(ms, 4096)
                    cap = init_seq // d["ratio"] + 16
                    self.comp_kv[L] = g.alloc((cap, 288), np.uint8, MEM_CACHED)
                    self.idx_k[L] = g.alloc((cap, 64), np.uint8, MEM_CACHED)
                    self.idx_ks[L] = g.alloc((cap, 4), np.uint8, MEM_CACHED)
                    if d["ratio"] > 1:
                        self.comp_kv_st[L] = g.alloc((d["ratio"], hd), np.float32, MEM_CACHED)
                        self.comp_sc_st[L] = g.alloc((d["ratio"], hd), np.float32, MEM_CACHED)
        if share_native:
            self.cap_seq = min(
                (d["comp_kv_cap"] * d["ratio"] for d in model.layers if d["has_comp"]),
                default=ms,
            )
        else:
            self.cap_seq = min(ms, 4096)

        self.ds_win_kv = []
        if model.dspark is not None and model.dspark.loaded:
            for b in model.dspark.blocks:
                self.ds_win_kv.append(b["win_kv"] if share_native else g.alloc(b["win_kv"].shape, np.float32, MEM_CACHED))
        self._win_kv_ptrs = [w.ctypes.data for w in self.win_kv]
        self._win_kv_ptrs_arr = np.array(self._win_kv_ptrs, dtype=np.uint64)
        self._comp_kv_ptrs = {L: arr.ctypes.data for L, arr in self.comp_kv.items()}
        self._idx_k_ptrs = {L: arr.ctypes.data for L, arr in self.idx_k.items()}
        self._idx_ks_ptrs = {L: arr.ctypes.data for L, arr in self.idx_ks.items()}
        self._comp_kv_st_ptrs = {L: arr.ctypes.data for L, arr in self.comp_kv_st.items()}
        self._comp_sc_st_ptrs = {L: arr.ctypes.data for L, arr in self.comp_sc_st.items()}
        self._ds_win_ptrs = [dw.ctypes.data for dw in self.ds_win_kv]

    def ensure_capacity(self, need_pos):
        """Grow this slot's compressed KV caches on demand up to model.max_seq (1,048,576 tokens!)."""
        m = self.m; ms = m.max_seq
        need = min(ms, max(4096, int(need_pos) + 64))
        if self.cap_seq >= need:
            return
        if self.share_native:
            m.ensure_kv_capacity(need)
            for L, d in enumerate(m.layers):
                if d["has_comp"]:
                    self.comp_kv[L] = d["comp_kv_cache"]
                    self.idx_k[L] = d["idx_k_cache"]
                    self.idx_ks[L] = d["idx_ks_cache"]
                    self._comp_kv_ptrs[L] = self.comp_kv[L].ctypes.data
                    self._idx_k_ptrs[L] = self.idx_k[L].ctypes.data
                    self._idx_ks_ptrs[L] = self.idx_ks[L].ctypes.data
            self.cap_seq = min(
                (d["comp_kv_cap"] * d["ratio"] for d in m.layers if d["has_comp"]),
                default=ms,
            )
            return
        new_seq = self.cap_seq
        while new_seq < need:
            new_seq = min(ms, new_seq * 4)
        g = m.gpu; hp = m.hp; hd = hp["head_dim"]; ihd = hp["index_head_dim"]
        for L, d in enumerate(m.layers):
            if not d["has_comp"]:
                continue
            ratio = d["ratio"]
            new_c = new_seq // ratio + 16
            old_c = len(self.comp_kv[L])
            old_ckv, old_ik, old_iks = self.comp_kv[L], self.idx_k[L], self.idx_ks[L]
            nc = g.alloc((new_c, 288), np.uint8, MEM_CACHED)
            niq = g.alloc((new_c, 64), np.uint8, MEM_CACHED)
            nis = g.alloc((new_c, 4), np.uint8, MEM_CACHED)
            copy_n = min(old_c, self.pos // ratio + 2)
            if copy_n > 0:
                nc[:copy_n] = old_ckv[:copy_n]
                niq[:copy_n] = old_ik[:copy_n]
                nis[:copy_n] = old_iks[:copy_n]
            g.finish()
            self.comp_kv[L] = nc
            self.idx_k[L] = niq
            self.idx_ks[L] = nis
            self._comp_kv_ptrs[L] = nc.ctypes.data
            self._idx_k_ptrs[L] = niq.ctypes.data
            self._idx_ks_ptrs[L] = nis.ctypes.data
            g.free(old_ckv); g.free(old_ik); g.free(old_iks)
        self.cap_seq = new_seq

    def clear(self):
        self.pos = 0
        self.tokens = []
        self._lk = None
        self._gate = None
        self.engram.reset()
        for w in self.win_kv: w.fill(0)
        for st in self.comp_kv_st.values(): st.fill(0)
        for sc in self.comp_sc_st.values(): sc.fill(-np.inf)
        for dw in self.ds_win_kv: dw.fill(0)

    def copy_from_active(self):
        """Copy model's native active KV state into this slot (no-op if share_native)."""
        m = self.m
        self.ensure_capacity(m.pos)
        if m.pos < self.pos:
            self._lk = None
            self._gate = None
        self.pos = m.pos
        self.tokens = list(m._kv_tokens)
        if self.share_native:
            return
        self.engram.history = list(m.engram_hasher.history)
        win = m.hp["window"]
        for L, d in enumerate(m.layers):
            self.win_kv[L][:win] = d["win_kv"][:win]
            if d["has_comp"]:
                clen = max(1, (m.pos + d["ratio"] - 1) // d["ratio"] + 1)
                clen = min(clen, len(d["comp_kv_cache"]))
                self.comp_kv[L][:clen] = d["comp_kv_cache"][:clen]
                self.idx_k[L][:clen] = d["idx_k_cache"][:clen]
                self.idx_ks[L][:clen] = d["idx_ks_cache"][:clen]
                if d["ratio"] > 1:
                    self.comp_kv_st[L][:] = d["comp_kv_st"]
                    self.comp_sc_st[L][:] = d["comp_sc_st"]
        if self.ds_win_kv and m.dspark is not None and m.dspark.loaded:
            m.gpu.finish()
            for s, b in enumerate(m.dspark.blocks):
                self.ds_win_kv[s][:] = b["win_kv"]

    def copy_to_active(self):
        """Load this slot's KV state into model's native active buffers (no-op if share_native)."""
        m = self.m
        m.ensure_kv_capacity(self.pos)
        m.pos = self.pos
        m._kv_tokens = list(self.tokens)
        if self.share_native:
            return
        m.engram_hasher.history = list(self.engram.history)
        win = m.hp["window"]
        for L, d in enumerate(m.layers):
            d["win_kv"][:win] = self.win_kv[L][:win]
            if d["has_comp"]:
                clen = max(1, (self.pos + d["ratio"] - 1) // d["ratio"] + 1)
                d["comp_kv_cache"][:clen] = self.comp_kv[L][:clen]
                d["idx_k_cache"][:clen] = self.idx_k[L][:clen]
                d["idx_ks_cache"][:clen] = self.idx_ks[L][:clen]
                if d["ratio"] > 1:
                    d["comp_kv_st"][:] = self.comp_kv_st[L]
                    d["comp_sc_st"][:] = self.comp_sc_st[L]
        if self.ds_win_kv and m.dspark is not None and m.dspark.loaded:
            for s, b in enumerate(m.dspark.blocks):
                b["win_kv"][:] = self.ds_win_kv[s]

    def snapshot(self):
        """Capture compact CPU copy of this slot's full KV state (~4-18 MB depending on seq len)."""
        p = self.pos
        win = self.m.hp["window"]
        nw = min(p, win)
        w_cp = [w[:nw].copy() for w in self.win_kv]
        c_cp = {}; i_cp = {}; is_cp = {}; st_cp = {}; sc_cp = {}
        for L, d in enumerate(self.m.layers):
            if d["has_comp"]:
                clen = max(1, (p + d["ratio"] - 1) // d["ratio"] + 1)
                c_cp[L] = self.comp_kv[L][:clen].copy()
                i_cp[L] = self.idx_k[L][:clen].copy()
                is_cp[L] = self.idx_ks[L][:clen].copy()
                if d["ratio"] > 1:
                    st_cp[L] = self.comp_kv_st[L].copy()
                    sc_cp[L] = self.comp_sc_st[L].copy()
        ds_cp = [dw[:nw].copy() for dw in self.ds_win_kv] if self.ds_win_kv else None
        return (p, list(self.tokens), list(self.engram.history), w_cp, c_cp, i_cp, is_cp, st_cp, sc_cp, ds_cp)

    def snapshot_active(self):
        """Capture compact CPU snapshot directly from model's active GPU buffers (skips copy_from_active + copy_to_active!)."""
        m = self.m
        p = m.pos
        win = m.hp["window"]
        nw = min(p, win)
        w_cp = [d["win_kv"][:nw].copy() for d in m.layers]
        c_cp = {}; i_cp = {}; is_cp = {}; st_cp = {}; sc_cp = {}
        for L, d in enumerate(m.layers):
            if d["has_comp"]:
                clen = max(1, (p + d["ratio"] - 1) // d["ratio"] + 1)
                clen = min(clen, len(d["comp_kv_cache"]))
                c_cp[L] = d["comp_kv_cache"][:clen].copy()
                i_cp[L] = d["idx_k_cache"][:clen].copy()
                is_cp[L] = d["idx_ks_cache"][:clen].copy()
                if d["ratio"] > 1:
                    st_cp[L] = d["comp_kv_st"].copy()
                    sc_cp[L] = d["comp_sc_st"].copy()
        ds_cp = None
        if self.ds_win_kv and m.dspark is not None and m.dspark.loaded:
            m.gpu.finish()
            ds_cp = [b["win_kv"][:nw].copy() for b in m.dspark.blocks]
        return (p, list(m._kv_tokens), list(m.engram_hasher.history), w_cp, c_cp, i_cp, is_cp, st_cp, sc_cp, ds_cp)

    def restore(self, snap):
        """Restore compact CPU snapshot into this slot's GPU buffers in ~1.5 ms."""
        p, toks, ehist, w_cp, c_cp, i_cp, is_cp, st_cp, sc_cp, ds_cp = snap
        self.ensure_capacity(p)
        self.pos = p
        self.tokens = list(toks)
        self._lk = None
        self._gate = None
        self.engram.history = list(ehist)
        for L, arr in enumerate(w_cp):
            if len(arr): self.win_kv[L][:len(arr)] = arr
        for L, arr in c_cp.items(): self.comp_kv[L][:len(arr)] = arr
        for L, arr in i_cp.items(): self.idx_k[L][:len(arr)] = arr
        for L, arr in is_cp.items(): self.idx_ks[L][:len(arr)] = arr
        for L, arr in st_cp.items(): self.comp_kv_st[L][:] = arr
        for L, arr in sc_cp.items(): self.comp_sc_st[L][:] = arr
        if ds_cp is not None and self.ds_win_kv:
            for s, arr in enumerate(ds_cp):
                if len(arr): self.ds_win_kv[s][:len(arr)] = arr


class BatchDecodeRunner:
    """True iteration-level Continuous Batching runner for B=2..6 independent conversations!

    Reuses VerifyRunner's saturated PM4-Graph buffers & kernels, replacing only:
      - k_rope_batch           -> k_rope_multi (per-slot pos[b])
      - k_copy_slot_batch      -> k_copy_slot_multi (per-slot win_kv[b] & pos[b])
      - k_sparse_attn_2kv_batch-> k_sparse_attn_2kv_multi (per-slot kv0[b] & kv1[b] & idxs[b])
    """

    def __init__(self, model, verify_runner, max_batch=64):
        self.m = model
        self.vf = verify_runner
        self.g = model.gpu
        self.max_batch = max(verify_runner.max_k, max_batch)
        K = self.max_batch
        self.pos_arr = self.g.alloc(K, np.uint32, MEM_CACHED)
        self.kv0_ptrs = self.g.alloc(K, np.uint64, MEM_CACHED)
        self.kv1_ptrs = self.g.alloc(K, np.uint64, MEM_CACHED)
        self.idxs = self.g.alloc((K, verify_runner.idx_stride), np.int32, MEM_CACHED)
        self.n_idxs = self.g.alloc(K, np.uint32, MEM_CACHED)
        self._lg_ready = False
        self._head_samp = {}

    def _get_head_samp(self, B):
        gr = self._head_samp.get(B)
        if gr is not None:
            return gr
        _, gr = self.vf._build_graphs(B)
        self._head_samp[B] = gr
        return gr



    def _ensure_medium(self):
        """Allocate ZERO-COPY PM4-Graph buffers for N_tot = 2..192 (B=7..64 undrafted & B=2..64 Batched DSpark verify!)."""
        if getattr(self, "_med_ready", False):
            return
        m = self.m; g = self.g; hp = m.hp
        M = 192
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        n_act = hp["n_act"]
        self.md_h0 = g.alloc((M, hc, dim), np.float32, MEM_CACHED)
        self.md_h1 = g.alloc((M, hc, dim), np.float32, MEM_CACHED)
        self.md_pre0 = g.alloc((M, hc), np.float32, MEM_CACHED)
        self.md_pre1 = g.alloc((M, hc), np.float32, MEM_CACHED)
        self.md_post = g.alloc((M, hc), np.float32, MEM_CACHED)
        self.md_comb = g.alloc((M, hc, hc), np.float32, MEM_CACHED)
        self.md_hc_part = g.alloc((M, 24, 8), np.float32, MEM_CACHED)
        self.md_rsq = g.alloc(M, np.float32, MEM_CACHED)
        self.md_x = g.alloc((M, dim), np.float32, MEM_CACHED)
        self.md_xn = g.alloc((M, dim), np.float32, MEM_CACHED)
        self.md_xbf = g.alloc(max(128 * dim, M * max(6144, lnh * hd)), np.uint16, MEM_CACHED)
        self.md_ao_bf = g.alloc((M, lnh * hd), np.uint16, MEM_CACHED)
        self.md_qr = g.alloc((M, ql), np.float32, MEM_CACHED)
        self.md_qrn = g.alloc((M, ql), np.float32, MEM_CACHED)
        self.md_kv1 = g.alloc((M, hd), np.float32, MEM_CACHED)
        self.md_kv1n = g.alloc((M, hd), np.float32, MEM_CACHED)
        self.md_q = g.alloc((M, lnh, hd), np.float32, MEM_CACHED)
        self.md_ao = g.alloc((M, lnh, hd), np.float32, MEM_CACHED)
        self.md_woa = g.alloc((M, log_, ol), np.float32, MEM_CACHED)
        self.md_sub = g.alloc((M, dim), np.float32, MEM_CACHED)
        self.md_sh1 = g.alloc((M, m.local_inter), np.float32, MEM_CACHED)
        self.md_sh3 = g.alloc((M, m.local_inter), np.float32, MEM_CACHED)
        self.md_sha = g.alloc((M, m.local_inter), np.float32, MEM_CACHED)
        self.md_gate = g.alloc((256, hp["n_routed"]), np.float32, MEM_CACHED)
        self.md_top_e = g.alloc((M, n_act), np.int32, MEM_CACHED)
        self.md_top_w = g.alloc((M, n_act), np.float32, MEM_CACHED)
        self._md_top_e_mv = memoryview(self.md_top_e).cast("B")
        self._md_top_w_mv = memoryview(self.md_top_w).cast("B")
        self.md_tx_bf = g.alloc((M, dim), np.uint16, MEM_CACHED)
        self.md_rx_bf = g.alloc((M, dim), np.uint16, MEM_CACHED)
        self._md_tx_mv = memoryview(self.md_tx_bf).cast("B")
        self._md_rx_mv = memoryview(self.md_rx_bf).cast("B")
        self.md_cap_h = [g.alloc((M, dim), np.float32, MEM_CACHED) for _ in range(3)]
        self.md_logits = g.alloc((256, m.local_vocab), np.float32, MEM_CACHED)
        self.md_head_ap = g.alloc((16, m.local_vocab), np.float32, MEM_CACHED)
        self.md_head_thr = g.alloc((16, 2), np.float32, MEM_CACHED)
        # GPU Engram buffers (eliminates slow CPU Engram loop for N >= 7!)
        self.md_eng_ew = g.alloc((M, 6144), np.uint8, MEM_CACHED)
        self.md_eng_es = g.alloc((M, 192), np.uint8, MEM_CACHED)
        self.md_eng_kv = g.alloc((M, (hc + 1) * dim), np.float32, MEM_CACHED)
        self.md_eng_full = g.alloc((M, (hc + 1) * dim), np.float32, MEM_CACHED)
        self.md_eng_tx = g.alloc((M, m.eng_ex_n), np.uint16, MEM_CACHED)
        self.md_eng_rx = g.alloc((M, m.eng_ex_n), np.uint16, MEM_CACHED)
        self._md_eng_tx_mv = memoryview(self.md_eng_tx).cast("B")
        self._md_eng_rx_mv = memoryview(self.md_eng_rx).cast("B")
        self.md_eng_qk = {}
        for L_i, d_i in enumerate(m.layers):
            if d_i["has_engram"]:
                qb = g.alloc((hc, dim), np.float32, MEM_CACHED); qb[:] = d_i["eng_qk"]
                self.md_eng_qk[L_i] = qb
        # Zero-drain GPU snapshot buffer for ratio=2 compressor rollback in Batched DSpark!
        self._md_comp_layers = [L_i for L_i, d_i in enumerate(m.layers) if d_i["has_comp"]]
        self._md_comp_map = {L_i: ci for ci, L_i in enumerate(self._md_comp_layers)}
        self.md_st_kv = g.alloc((max(1, len(self._md_comp_layers)), M, hd), np.float32, MEM_CACHED)
        self.md_st_sc = g.alloc((max(1, len(self._md_comp_layers)), M, hd), np.float32, MEM_CACHED)
        # Batched compressor scratch for N >= 7 (1 WMMA BF16 GEMM + 1-dispatch multi-slot copy/merge/quant!)
        n_cl = max(1, len(self._md_comp_layers))
        self.md_ckv = g.alloc((256, hd), np.float32, MEM_CACHED)
        self.md_csc = g.alloc((256, hd), np.float32, MEM_CACHED)
        self.md_clat_in = g.alloc((M, hd), np.float32, MEM_CACHED)
        self.md_clat = g.alloc((M, hd), np.float32, MEM_CACHED)
        self.md_ik = g.alloc((M, hp["index_head_dim"]), np.float32, MEM_CACHED)
        self.md_ikn = g.alloc((M, hp["index_head_dim"]), np.float32, MEM_CACHED)
        self.md_odd_pos = g.alloc((n_cl, 6, M), np.uint32, MEM_CACHED)
        self.md_cp_src_i = g.alloc((n_cl, 6, 2 * M), np.uint32, MEM_CACHED)
        self.md_cp_dst_p = g.alloc((n_cl, 6, 2 * M), np.uint64, MEM_CACHED)
        self.md_cp_dst_s = g.alloc((n_cl, 6, 2 * M), np.uint32, MEM_CACHED)
        self.md_cp_sc_dst_p = g.alloc((n_cl, 6, 2 * M), np.uint64, MEM_CACHED)
        self.md_cm_k0_p = g.alloc((n_cl, 6, M), np.uint64, MEM_CACHED)
        self.md_cm_s0_p = g.alloc((n_cl, 6, M), np.uint64, MEM_CACHED)
        self.md_cm_ti = g.alloc((n_cl, 6, M), np.uint32, MEM_CACHED)
        self.md_qf_dst_p = g.alloc((n_cl, 6, M), np.uint64, MEM_CACHED)
        self.md_qm_q_p = g.alloc((n_cl, 6, M), np.uint64, MEM_CACHED)
        self.md_qm_s_p = g.alloc((n_cl, 6, M), np.uint64, MEM_CACHED)
        self.md_q_slot = g.alloc((n_cl, 6, M), np.uint32, MEM_CACHED)
        self._has_comp_multi = all(
            k in g.kernels for k in ("k_copy_slot_ptrs", "k_comp_merge2_multi", "k_quant_fp4_512_multi", "k_quant_mxfp4_128_multi")
        )
        # MoE scratch for up to 64 * 6 = 384 slots
        MS = M * n_act
        self.md_gidx = g.alloc(MS, np.uint32, MEM_CACHED)
        self.md_ex_bf = g.alloc((MS, dim), np.uint16, MEM_CACHED)
        self.md_eh1 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.md_eh3 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.md_eha = self.md_eh1
        self.md_eha_bf = g.alloc((MS, inter), np.uint16, MEM_CACHED)
        self.md_eo = g.alloc((MS, dim), np.float32, MEM_CACHED)
        self.md_tok_map = g.alloc((M, 8), np.uint32, MEM_CACHED)
        self.md_tok_w = g.alloc((M, 8), np.float32, MEM_CACHED)
        self.md_tok_cnt = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_me_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_me_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_me_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_me_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_me_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_me_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_me_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_me_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        # Multi-expert k_p8_*_t{2,3,4}_me pointer tables!
        self.md_p8_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_p8_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_p8_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_p8_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.md_p8_t = g.alloc(MS * 8, np.uint32, MEM_CACHED)
        self.md_p8_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_p8_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_p8_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_p8_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.md_p8_t2 = g.alloc(MS * 4, np.uint32, MEM_CACHED)
        self.md_wm_a = g.alloc((MS + 64) * 2, np.uint64, MEM_CACHED)
        self.md_wm_w = g.alloc((MS + 64) * 2, np.uint64, MEM_CACHED)
        self.md_wm_s = g.alloc((MS + 64) * 2, np.uint64, MEM_CACHED)
        self.md_wm_c = g.alloc((MS + 64) * 2, np.uint64, MEM_CACHED)
        self.md_wm_m = g.alloc((MS + 64) * 2, np.uint32, MEM_CACHED)
        self.md_wm_a2 = g.alloc(MS + 64, np.uint64, MEM_CACHED)
        self.md_wm_w2 = g.alloc(MS + 64, np.uint64, MEM_CACHED)
        self.md_wm_s2 = g.alloc(MS + 64, np.uint64, MEM_CACHED)
        self.md_wm_c2 = g.alloc(MS + 64, np.uint64, MEM_CACHED)
        self.md_wm_m2 = g.alloc(MS + 64, np.uint32, MEM_CACHED)
        # C fastpath scratch for c_medium_moe_prep / c_medium_moe_pack_wave (zero per-layer alloc!)
        self._c_md_ue = np.empty(384, dtype=np.int32)
        self._c_md_st = np.empty(384, dtype=np.int32)
        self._c_md_ct = np.empty(384, dtype=np.int32)
        self._c_md_meta = np.empty(3, dtype=np.int32)
        self._c_md_sptr = np.empty((384, 6), dtype=np.uint64)
        self._c_md_rdy = np.empty(384, dtype=np.uint8)
        self._c_md_res = np.empty(6, dtype=np.uint32)
        self._c_md_rgs = np.empty((3, 7), dtype=np.uint32)
        self._c_md_bufs = _MdPackBufs(
            self.md_me_w.ctypes.data, self.md_me_s.ctypes.data, self.md_me_x.ctypes.data, self.md_me_y.ctypes.data,
            self.md_me_w2.ctypes.data, self.md_me_s2.ctypes.data, self.md_me_x2.ctypes.data, self.md_me_y2.ctypes.data,
            self.md_wm_a.ctypes.data, self.md_wm_w.ctypes.data, self.md_wm_s.ctypes.data, self.md_wm_c.ctypes.data,
            self.md_wm_m.ctypes.data,
            self.md_wm_a2.ctypes.data, self.md_wm_w2.ctypes.data, self.md_wm_s2.ctypes.data, self.md_wm_c2.ctypes.data,
            self.md_wm_m2.ctypes.data,
            self.md_p8_w.ctypes.data, self.md_p8_s.ctypes.data, self.md_p8_x.ctypes.data, self.md_p8_y.ctypes.data,
            self.md_p8_t.ctypes.data,
            self.md_p8_w2.ctypes.data, self.md_p8_s2.ctypes.data, self.md_p8_x2.ctypes.data, self.md_p8_y2.ctypes.data,
            self.md_p8_t2.ctypes.data,
            self.md_xn.ctypes.data, self.md_ex_bf.ctypes.data, self.md_eh1.ctypes.data, self.md_eh3.ctypes.data,
            self.md_eha.ctypes.data, self.md_eha_bf.ctypes.data, self.md_eo.ctypes.data,
        )
        # Pre-bind direct-PM4 C kernel table for c_medium_moe_emit_wave (~3 us/layer vs ~400 us Python!)
        self._c_md_emit_ok = False
        if _C_MD_EMIT is not None and _KfdQueue is not None and _KfdKernel is not None:
            _mkn = (
                "k_mxfp4_w1w3_me", "k_mxfp4_w2_me", "k_wmma_mxfp4_v3_me",
                "k_p8_5120_t2_me", "k_p8_5120_t3_me", "k_p8_5120_t4_me",
                "k_p8_2304_t2_me", "k_p8_2304_t3_me", "k_p8_2304_t4_me",
                "k_swiglu", "k_f32_to_bf16", "k_reduce_tok_w_f32", "k_gather_rows_bf16",
            )
            if all(kn in g.kernels for kn in _mkn):
                self._c_md_ks = (_KfdKernel * 13)()
                for idx_k, kn in enumerate(_mkn):
                    kk = g.kernels[kn]
                    self._c_md_ks[idx_k] = _KfdKernel(
                        kk.pgm, kk.pgm_lo, kk.pgm_hi, kk.rsrc1, kk.rsrc2_eff, kk.rsrc3,
                        kk.lds, kk.kernarg_size, kk.kcp, 0,
                    )
                self._c_md_q = _KfdQueue(
                    ring=g._ring_va, rptr=g._gart_va, wptr=g._gart_va + 64,
                    doorbell=ctypes.addressof(g._doorbell),
                    karg_base=g._karg_va, karg_va=g._karg_va,
                    put=0, committed=0, rmask=g._rmask, koff=0, karg_sz=g._karg_sz,
                    open=0, code_dirty=0,
                    st_pgm=0, st_rsrc1=0, st_rsrc2=0, st_rsrc3=0, st_bx=0, st_by=0, st_bz=0, st_valid=0,
                )
                self._c_md_emit_ok = True
        self.md_pos = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_wpos = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_kv0_p = g.alloc(M, np.uint64, MEM_CACHED)
        self.md_kv1_p = g.alloc(M, np.uint64, MEM_CACHED)
        n_lay = len(m.layers)
        self.md_kv0_p_all = g.alloc((n_lay, M), np.uint64, MEM_CACHED)
        self.md_kv1_p_all = g.alloc((n_lay, M), np.uint64, MEM_CACHED)
        self.md_cm_ptrs = g.alloc((n_lay, M), np.uint64, MEM_CACHED)
        self.md_cm_pos0 = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_cm_nacc = g.alloc(M, np.uint32, MEM_CACHED)
        self._has_commit_kv = ("k_commit_win_kv" in g.kt)
        self._has_bf16_m64n16 = ("k_wmma_bf16_m64n16" in g.kt)
        self.md_idxs = g.alloc((M, self.vf.idx_stride), np.int32, MEM_CACHED)
        self.md_n_idxs = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_idxs_r0 = g.alloc((M, self.vf.idx_stride), np.int32, MEM_CACHED)
        self.md_idxs_r1 = g.alloc((M, self.vf.idx_stride), np.int32, MEM_CACHED)
        self.md_idxs_r2 = g.alloc((M, self.vf.idx_stride), np.int32, MEM_CACHED)
        self.md_n_idxs_r0 = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_n_idxs_r1 = g.alloc(M, np.uint32, MEM_CACHED)
        self.md_n_idxs_r2 = g.alloc(M, np.uint32, MEM_CACHED)
        self._md_ar = np.arange(hp["window"] + 64 + hp["index_topk"] + 16, dtype=np.int32)
        self._md_graphs = {}
        self._med_ready = True

    def _commit_win_kv_batch(self, slots, pos0s, n_accs, sync=False):
        """Commit staged win_kv[win:win+n_acc] -> ring buffer across ALL B slots x 40 layers in 1 GPU dispatch (~35 us!)."""
        m = self.m; g = self.g; hp = m.hp
        win, hd = hp["window"], hp["head_dim"]
        B = len(slots); NL = len(m.layers)
        if B == 0 or not any(n_accs):
            return
        if self._has_commit_kv and B <= 64:
            ptrs_v = self.md_cm_ptrs.reshape(-1)[:NL * B].reshape(NL, B)
            ptrs_v[:] = np.stack([sl._win_kv_ptrs_arr for sl in slots], axis=1)
            self.md_cm_pos0[:B] = pos0s
            self.md_cm_nacc[:B] = n_accs
            g.launch("k_commit_win_kv", (B, NL, 1), (256, 1, 1),
                     [self.md_cm_ptrs, self.md_cm_pos0, self.md_cm_nacc, B, win, hd])
            if sync:
                g.finish()
            else:
                g.barrier()
            return
        for sl, p0, na in zip(slots, pos0s, n_accs):
            if na > 0:
                idx = [(p0 + j) & (win - 1) for j in range(na)]
                for L in range(NL):
                    sl.win_kv[L][idx] = sl.win_kv[L][win:win + na]

    def _get_md_graphs(self, N, fast_ctx=False, stage_win=False):
        """Record ZERO-COPY PM4 graphs for N tokens (2..64): 1-pass k_wmma_fp8_v3 + fused gr_attn_full on 36/40 layers!"""
        gkey = (N, bool(fast_ctx), bool(stage_win))
        if gkey in self._md_graphs:
            return self._md_graphs[gkey]
        m = self.m; vf = self.vf; g = self.g; hp = m.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        R, W = m.rank, m.world
        win = hp["window"]
        split_at = win + (64 if stage_win else 0)
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"])
        hc_eps_bits = _fbits(hp["hc_eps"]); rt_sc_bits = _fbits(hp["route_scale"])
        attn_scale = _fbits(hd ** -0.5)
        use_v3 = (N >= 7)
        if N <= 6:
            chunks = [(0, N)]
        elif N <= 12:
            c0 = (N + 1) // 2; chunks = [(0, c0), (c0, N)]
        else:
            chunks = []; c0 = 0
            while c0 < N:
                ck = min(6, N - c0)
                if 0 < N - (c0 + ck) < 2 and ck == 6: ck = 5
                chunks.append((c0, c0 + ck)); c0 += ck

        gy64 = (N + 63) // 64
        gy128 = (N + 127) // 128

        def fp8_op(wb, x_buf, y_buf, grouped=False, convert_x=True):
            if not use_v3:
                for c0, c1 in chunks:
                    vf._fp8_k(wb, x_buf[c0:], y_buf[c0:], c1 - c0, grouped=grouped)
                return
            w, rows, k = wb
            if grouped:
                g.launch("k_f32_to_bf16", ((N * lnh * hd + 511) // 512, 1, 1), (256, 1, 1), [x_buf, self.md_ao_bf, N * lnh * hd])
                g.barrier()
                g.launch("k_wmma_fp8_v3_grp4", (ol // 64, gy64, log_), (128, 1, 1), [self.md_ao_bf, w, y_buf, N, log_])
            else:
                if convert_x:
                    g.launch("k_f32_to_bf16", ((N * k + 511) // 512, 1, 1), (256, 1, 1), [x_buf, self.md_xbf, N * k])
                    g.barrier()
                g.launch("k_wmma_fp8_v3", ((rows + 63) // 64, gy64, 1), (128, 1, 1), [self.md_xbf, w, y_buf, N, rows, k])

        # Use 16/8-token HC chunks (k_f32_gemv_sk8_t16/t8 -> 1 chunk at B=8,16; 4 chunks at B=64!)
        hc_chunks = []; c_hc = 0
        while c_hc < N:
            r = N - c_hc
            ck = 16 if r >= 16 else (8 if r >= 8 else min(6, r))
            hc_chunks.append((c_hc, c_hc + ck)); c_hc += ck

        layer_grs = []
        for L, d in enumerate(m.layers):
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            fuse_attn = bool(fast_ctx and not d["has_comp"])
            # Graph 1 (or FUSED full attention graph on 36/40 layers when fast_ctx=True!)
            g.graph_begin()
            if L in (37, 38, 39):
                g.launch("k_hc_mean", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h0, self.md_cap_h[L - 37], dim])
            for c0, c1 in hc_chunks:
                ck = c1 - c0
                g.launch(f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1),
                         [d["hc_attn_fn"], self.md_h0[c0:], self.md_hc_part[c0:], 24, hc * dim])
            g.launch("k_vec_ss_batch", (N, 1, 1), (256, 1, 1), [self.md_h0, self.md_rsq, hc * dim, eps_bits])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h0, self.md_pre0, self.md_x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (N, 1, 1), (32, 1, 1),
                     [self.md_hc_part, self.md_rsq, d["hc_attn_scale"], d["hc_attn_base"], self.md_pre1, self.md_post, self.md_comb, hc_eps_bits])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_x, d["attn_norm"], self.md_xn, dim, eps_bits])
            g.barrier()
            fp8_op(d["wq_a"], self.md_xn, self.md_qr, convert_x=True)
            fp8_op(d["wkv"], self.md_xn, self.md_kv1, convert_x=False)
            g.barrier()
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_qr, d["q_norm"], self.md_qrn, ql, eps_bits])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_kv1, d["kv_norm"], self.md_kv1n, hd, eps_bits])
            g.barrier()
            fp8_op(d["wq_b"], self.md_qrn, self.md_q, convert_x=True)
            if fuse_attn:
                g.barrier()
                g.launch("k_rope_multi", (1, N, 1), (32, 1, 1), [self.md_kv1n, ct, st, 1, hd, hp["rope_dim"], self.md_pos, 0])
                g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.md_q, ct, st, lnh, hd, hp["rope_dim"], self.md_pos, 0])
                g.barrier()
                if stage_win:
                    g.launch("k_copy_slot_multi", (2, N, 1), (256, 1, 1), [self.md_kv1n, self.md_kv0_p_all[L], self.md_wpos, 0x7fffffff, hd])
                else:
                    g.launch("k_copy_slot_multi", (2, N, 1), (256, 1, 1), [self.md_kv1n, self.md_kv0_p_all[L], self.md_pos, win - 1, hd])
                g.barrier()
                ix_b, ni_b = (self.md_idxs_r0, self.md_n_idxs_r0) if ratio == 0 else ((self.md_idxs_r1, self.md_n_idxs_r1) if ratio == 1 else (self.md_idxs_r2, self.md_n_idxs_r2))
                if N >= 16:
                    g.launch("k_wmma_mqa_2kv_multi", (lnh // 16, N, 1), (128, 1, 1),
                             [self.md_q, self.md_kv0_p_all[L], self.md_kv1_p_all[L], d["attn_sink"], ix_b, ni_b, self.md_ao, lnh, vf.idx_stride, split_at, attn_scale])
                else:
                    g.launch("k_sparse_attn_2kv_multi", (lnh, N, 1), (256, 1, 1),
                             [self.md_q, self.md_kv0_p_all[L], self.md_kv1_p_all[L], d["attn_sink"], ix_b, ni_b, self.md_ao, lnh, vf.idx_stride, split_at, attn_scale])
                g.barrier()
                g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.md_ao, ct, st, lnh, hd, hp["rope_dim"], self.md_pos, 1])
                g.barrier()
                fp8_op(d["wo_a"], self.md_ao, self.md_woa, grouped=True, convert_x=True)
                g.barrier()
                fp8_op(d["wo_b"], self.md_woa, self.md_sub, convert_x=True)
                if W > 1:
                    g.barrier()
                    g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_sub, self.md_tx_bf, N * dim])
                gr1 = g.graph_end()
                gr2 = None
            else:
                gr1 = g.graph_end()
                # Graph 2: wo_a + wo_b + BF16 pack for AR1!
                g.graph_begin()
                fp8_op(d["wo_a"], self.md_ao, self.md_woa, grouped=True, convert_x=True)
                g.barrier()
                fp8_op(d["wo_b"], self.md_woa, self.md_sub, convert_x=True)
                if W > 1:
                    g.barrier()
                    g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_sub, self.md_tx_bf, N * dim])
                gr2 = g.graph_end()

            # Graph 3A: HC post(attn) + HC mix(ffn) + ffn_norm + gate + GPU router!
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.md_tx_bf, self.md_rx_bf) if R == 0 else (self.md_rx_bf, self.md_tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, N, 1), (256, 1, 1), [a_bf, b_bf, self.md_h0, self.md_post, self.md_comb, self.md_h1, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_sub, self.md_h0, self.md_post, self.md_comb, self.md_h1, dim])
            g.barrier()
            for c0, c1 in hc_chunks:
                ck = c1 - c0
                g.launch(f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1),
                         [d["hc_ffn_fn"], self.md_h1[c0:], self.md_hc_part[c0:], 24, hc * dim])
            g.launch("k_vec_ss_batch", (N, 1, 1), (256, 1, 1), [self.md_h1, self.md_rsq, hc * dim, eps_bits])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h1, self.md_pre1, self.md_x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (N, 1, 1), (32, 1, 1),
                     [self.md_hc_part, self.md_rsq, d["hc_ffn_scale"], d["hc_ffn_base"], self.md_pre0, self.md_post, self.md_comb, hc_eps_bits])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_x, d["ffn_norm"], self.md_xn, dim, eps_bits])
            g.barrier()
            if use_v3:
                g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_xn, self.md_xbf, N * dim])
                g.barrier()
            if N >= 13:
                if self._has_bf16_m64n16:
                    g.launch("k_wmma_bf16_m64n16", ((hp["n_routed"] + 15) // 16, gy64, 1), (128, 1, 1),
                             [self.md_xbf, d["gate_w"], self.md_gate, N, hp["n_routed"], dim])
                else:
                    g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, gy128, 1), (256, 1, 1),
                             [self.md_xbf, d["gate_w"], self.md_gate, N, hp["n_routed"], dim])
            else:
                for c0, c1 in chunks:
                    ck = c1 - c0
                    g.launch(f"k_bf16_gemv_t{ck}" if ck >= 2 else "k_bf16_gemv", ((hp["n_routed"] + 3) // 4, 1, 1), (128, 1, 1),
                             [d["gate_w"], self.md_xn[c0:], self.md_gate[c0:], hp["n_routed"], dim])
            g.barrier()
            g.launch("k_router_top6_batch", (N, 1, 1), (32, 1, 1), [self.md_gate, d["gate_b_gpu"], self.md_top_e, self.md_top_w, rt_sc_bits])
            gr3_g = g.graph_end()

            # Graph 3B: Shared Expert (runs OVERLAPPED while CPU packs MoE! Reuses md_xbf already converted in gr3_g!)
            g.graph_begin()
            fp8_op(d["sh_w1"], self.md_xn, self.md_sh1, convert_x=False)
            fp8_op(d["sh_w3"], self.md_xn, self.md_sh3, convert_x=False)
            g.barrier()
            g.launch("k_swiglu", ((N * m.local_inter + 255) // 256, 1, 1), (256, 1, 1), [self.md_sh1, self.md_sh3, self.md_sha, N * m.local_inter, lim_bits, _fbits(1.0)])
            g.barrier()
            fp8_op(d["sh_w2"], self.md_sha, self.md_sub, convert_x=True)
            g.barrier()
            gr3_s = g.graph_end()

            # Graph 4: HC post(ffn) after AR2!
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.md_tx_bf, self.md_rx_bf) if R == 0 else (self.md_rx_bf, self.md_tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, N, 1), (256, 1, 1), [a_bf, b_bf, self.md_h1, self.md_post, self.md_comb, self.md_h0, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_sub, self.md_h1, self.md_post, self.md_comb, self.md_h0, dim])
            gr4 = g.graph_end()
            layer_grs.append((gr1, gr2, gr3_g, gr3_s, gr4))

        # Head Graph: 6-bit screened for N<=12, 1-dispatch WMMA BF16 for N>=13 (1 single read for ALL 13..64 tokens!)
        g.graph_begin()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h0, self.md_pre0, self.md_x, dim])
        g.barrier()
        g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_x, m.final_norm, self.md_xn, dim, eps_bits])
        g.barrier()
        if N >= 13:
            g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_xn, self.md_xbf, N * dim])
            g.barrier()
            g.launch("k_wmma_bf16_gemm", ((m.local_vocab + 127) // 128, gy128, 1), (256, 1, 1),
                     [self.md_xbf, m.head_w, self.md_logits, N, m.local_vocab, dim])
        elif hasattr(m, "head_i6") and "k_head_i6_s1_t6" in g.kt:
            # 100% bit-exact 6-bit Cauchy-Schwarz greedy head for N = 2..12 (~2 ms vs ~6 ms BF16!)
            for c0, c1 in chunks:
                ck = c1 - c0; rpw6 = 2 if ck >= 3 else 1
                g.launch(f"k_head_i6_s1_t{ck}", ((m.local_vocab + 4 * rpw6 - 1) // (4 * rpw6), 1, 1), (128, 1, 1),
                         [m.head_i6, m.head_sc6, self.md_xn[c0:], self.md_head_ap[c0:], m.local_vocab, dim])
            g.barrier()
            g.launch("k_head_thr", (N, 1, 1), (256, 1, 1),
                     [self.md_head_ap, m.head_bd6, self.md_xn, self.md_head_thr, m.local_vocab, dim, 0])
            g.barrier()
            g.launch("k_head_i6_s2", ((m.local_vocab + 3) // 4, N, 1), (128, 1, 1),
                     [m.head_w, self.md_xn, self.md_head_ap, m.head_bd6, self.md_head_thr, self.md_logits, m.local_vocab, dim])
        else:
            for c0, c1 in chunks:
                ck = c1 - c0
                kn = f"k_bf16_gemv_t{ck}" if ck >= 2 else "k_bf16_gemv_u4"
                g.launch(kn, ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                         [m.head_w, self.md_xn[c0:], self.md_logits[c0:], m.local_vocab, dim])
        g.barrier()
        g.launch("k_argmax_batch", (N, 1, 1), (256, 1, 1), [self.md_logits, m.s_am_id, m.s_am_val, m.local_vocab])
        gr_head = g.graph_end()

        self._md_graphs[gkey] = (chunks, layer_grs, gr_head)
        return self._md_graphs[gkey]

    def _step_tokens_medium(self, tok_slots, token_ids, tok_pos, any_sample=False, capture_h=False, win_guard=0, st_snaps=None, stage_win=False, is_prefill=False):
        """ZERO-COPY PM4-Graph multi-token/multi-slot forward pass for N = 2..64!
        When `stage_win=True` (multi-token speculative verify), stages each slot's speculative KVs
        into win_kv[win : win + Lk] so every token sees the EXACT 128-key causal sliding window."""
        from model import E4M3, EXP2_E8M0
        self._ensure_medium()
        m = self.m; vf = self.vf; g = self.g; hp = m.hp
        N = len(token_ids)
        assert 2 <= N <= 192
        for sl, p in zip(tok_slots, tok_pos):
            if p >= sl.cap_seq - 64: sl.ensure_capacity(p + 64)
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, win, n_act = m.local_nh, hp["window"], hp["n_act"]
        win_ext = 64 if stage_win else 0
        split_at = win + win_ext
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"]); attn_scale = _fbits(hd ** -0.5)
        fast_ctx = all(p < hp["index_topk"] for p in tok_pos)
        chunks, layer_grs, gr_head = self._get_md_graphs(N, fast_ctx=fast_ctx, stage_win=stage_win)

        self.md_pos[:N] = tok_pos
        eng_all = [sl.engram.step(tid) for sl, tid in zip(tok_slots, token_ids)]
        if not hasattr(m, "_eng_layers"):
            m._eng_layers = [Li for Li, di in enumerate(m.layers) if di["has_engram"]]
        eng_hids = {eL: np.stack([eng_all[ti][m.layers[eL]["eng_idx"]] for ti in range(N)], axis=0)
                    for eL in m._eng_layers}
        m._engram_prefetch_start([(eL, eng_hids[eL]) for eL in m._eng_layers])
        if not is_prefill:
            m._begin_decode_step_cache()
        emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
        self.md_h0[:N] = emb[:, None, :]
        self.md_pre0[:N] = 0.0; self.md_pre0[:N, 0] = 1.0
        # Fill per-layer kv0/kv1 pointer tables ONCE before Layer 0 (enables fused 1-kick gr_attn_full on 36/40 layers!)
        self.md_kv0_p_all[:, :N] = np.stack([sl._win_kv_ptrs_arr for sl in tok_slots], axis=1)
        _sc_L = None
        for L_p, d_p in enumerate(m.layers):
            if d_p["has_comp"]:
                _sc_L = L_p
            if d_p["ratio"] > 0 and _sc_L is not None:
                self.md_kv1_p_all[L_p, :N] = [sl._comp_kv_ptrs[_sc_L] for sl in tok_slots]
            else:
                self.md_kv1_p_all[L_p, :N] = self.md_kv0_p_all[L_p, :N]
        ar = self._md_ar
        # Per-slot base position for exact staged causal windows
        slot_min_p = {}
        for sl, p_i in zip(tok_slots, tok_pos):
            sk = id(sl)
            if sk not in slot_min_p or p_i < slot_min_p[sk]:
                slot_min_p[sk] = p_i
        if stage_win:
            self.md_wpos[:N] = [win + (p_i - slot_min_p[id(sl)]) for sl, p_i in zip(tok_slots, tok_pos)]
            w_ixs = []
            for sl, p_i in zip(tok_slots, tok_pos):
                p0_s = slot_min_p[id(sl)]
                j_s = p_i - p0_s
                lo_w = max(0, p_i - win + 1)
                n_past = max(0, p0_s - lo_w)
                n_cur = j_s + 1
                w_ix = np.empty(n_past + n_cur, dtype=np.int32)
                if n_past > 0:
                    w_ix[:n_past] = (np.arange(lo_w, p0_s, dtype=np.int32) & (win - 1))
                w_ix[n_past:] = np.arange(win, win + n_cur, dtype=np.int32)
                w_ixs.append(w_ix)
        else:
            w_ixs = [ar[:min(p_i + 1, win)] for p_i in tok_pos]

        # Precompute r0/r1/r2 attention index tables ONCE per step
        if fast_ctx:
            for ti, (p_i, w_ix) in enumerate(zip(tok_pos, w_ixs)):
                nw = len(w_ix)
                self.md_idxs_r0[ti, :nw] = w_ix; self.md_n_idxs_r0[ti] = nw
                c1 = p_i + 1
                self.md_idxs_r1[ti, :nw] = w_ix; self.md_idxs_r1[ti, nw:nw + c1] = ar[split_at:split_at + c1]; self.md_n_idxs_r1[ti] = nw + c1
                c2 = (p_i + 1) // 2
                self.md_idxs_r2[ti, :nw] = w_ix
                if c2 > 0: self.md_idxs_r2[ti, nw:nw + c2] = ar[split_at:split_at + c2]
                self.md_n_idxs_r2[ti] = nw + c2
        shared_comp_L = None
        shared_topk = [np.empty(0, np.int32) for _ in range(N)]
        shared_cand = [None] * N
        nb_ar = N * dim * 2
        rt_fmt_e = f"<{N * n_act}i"; rt_fmt_w = f"<{N * n_act}f"; rt_nb = N * n_act * 4
        _md_prof = (os.environ.get("ATHENA_MD_PROF") == "1") and (m.rank == 0)
        _mp = {"eng": 0.0, "attn_cpu": 0.0, "comp": 0.0, "gpu_ar1": 0.0, "net_ar1": 0.0,
               "ffn_sh": 0.0, "moe_pack": 0.0, "nvme_wait": 0.0, "gpu_ar2": 0.0, "net_ar2": 0.0,
               "head": 0.0, "hits": 0, "misses": 0} if _md_prof else None

        # Group token indices into distinct-slot waves so batched ratio=2 compressor works even for stage_win=True!
        comp_waves = []
        if N >= 7:
            _slot_ord = {}
            for ti, sl in enumerate(tok_slots):
                sk = id(sl)
                oi = _slot_ord.get(sk, 0)
                _slot_ord[sk] = oi + 1
                if oi >= len(comp_waves):
                    comp_waves.append([])
                comp_waves[oi].append((ti, sl, tok_pos[ti]))
        for L, (d, (gr1, gr2, gr3_g, gr3_s, gr4)) in enumerate(zip(m.layers, layer_grs)):
            # 0. Multi-token Engram (L=1, 14) — prefetched before L0 + 100% GPU k_wmma_fp8_v3 when N >= 7!
            if d["has_engram"]:
                if _md_prof: _t0 = time.perf_counter()
                hids_all = eng_hids[L]
                rows_all = m._engram_fetch_rows(d, hids_all, tag=8700 + L, L=L)
                es_all = d["eng_es"][hids_all]
                if N >= 7:
                    self.md_eng_ew[:N] = rows_all.reshape(N, 6144)
                    self.md_eng_es[:N] = es_all.reshape(N, 192)
                    w_e, r_e, k_e = d["eng_wkv"]
                    g.launch("k_engram_deq_bf16", (192, N, 1), (32, 1, 1), [self.md_eng_ew, self.md_eng_es, self.md_xbf, N])
                    g.barrier()
                    g.launch("k_wmma_fp8_v3", ((r_e + 63) // 64, (N + 63) // 64, 1), (128, 1, 1), [self.md_xbf, w_e, self.md_eng_kv, N, r_e, k_e])
                    if m.world == 1:
                        g.barrier()
                        kv_e = self.md_eng_kv
                    else:
                        g.barrier()
                        ex_n = m.eng_ex_n
                        ne_tot = N * ex_n
                        g.launch("k_f32_to_bf16", ((ne_tot + 511) // 512, 1, 1), (256, 1, 1),
                                 [self.md_eng_kv, self.md_eng_tx, ne_tot])
                        g.finish()
                        nb_e = ne_tot * 2
                        m.link.exchange_raw(self._md_eng_tx_mv[:nb_e], self._md_eng_rx_mv[:nb_e])
                        en = ex_n; en1 = (hc + 1) * dim - en
                        if _C_ENG_UNPACK is not None:
                            lo_p, hi_p = (self.md_eng_tx.ctypes.data, self.md_eng_rx.ctypes.data) if m.rank == 0 else (self.md_eng_rx.ctypes.data, self.md_eng_tx.ctypes.data)
                            _C_ENG_UNPACK(lo_p, hi_p, self.md_eng_full.ctypes.data, N, ex_n, en, en1)
                        else:
                            tx_f = (self.md_eng_tx[:N].astype(np.uint32) << 16).view(np.float32)
                            rx_f = (self.md_eng_rx[:N].astype(np.uint32) << 16).view(np.float32)
                            if m.rank == 0:
                                self.md_eng_full[:N, :en] = tx_f[:, :en]; self.md_eng_full[:N, en:] = rx_f[:, :en1]
                            else:
                                self.md_eng_full[:N, :en] = rx_f[:, :en]; self.md_eng_full[:N, en:] = tx_f[:, :en1]
                        kv_e = self.md_eng_full
                    g.launch("k_engram_gate_batch", (hc, N, 1), (256, 1, 1),
                             [self.md_h0, kv_e, self.md_eng_qk[L], hc, dim, eps_bits, _fbits(dim ** -0.5)])
                    g.barrier()
                else:
                    for c0, c1 in chunks:
                        ck = c1 - c0
                        for ti in range(ck):
                            deq = E4M3[rows_all[c0 + ti]].reshape(24, 8, 32) * EXP2_E8M0[es_all[c0 + ti]][:, :, None]
                            vf.eng_in[ti] = deq.reshape(-1)
                        if m.world > 1:
                            vf._fp8_k(d["eng_wkv"], vf.eng_in, vf.eng_loc, ck, ys=m.eng_ex_n); g.barrier()
                            ne_t = ck * m.eng_ex_n
                            g.launch("k_f32_to_bf16", ((ne_t + 511) // 512, 1, 1), (256, 1, 1), [vf.eng_loc, vf.eng_tx, ne_t]); g.finish()
                            m.link.exchange_raw(memoryview(vf.eng_tx).cast("B")[:ne_t * 2], memoryview(vf.eng_rx).cast("B")[:ne_t * 2])
                            en = m.eng_ex_n; en1 = (hc + 1) * dim - en
                            for ti in range(ck):
                                if m.rank == 0:
                                    vf.eng_kv[ti, :en] = (vf.eng_tx[ti, :en].astype(np.uint32) << 16).view(np.float32)
                                    vf.eng_kv[ti, en:] = (vf.eng_rx[ti, :en1].astype(np.uint32) << 16).view(np.float32)
                                else:
                                    vf.eng_kv[ti, :en] = (vf.eng_rx[ti, :en].astype(np.uint32) << 16).view(np.float32)
                                    vf.eng_kv[ti, en:] = (vf.eng_tx[ti, :en1].astype(np.uint32) << 16).view(np.float32)
                        else:
                            vf._fp8_k(d["eng_wkv"], vf.eng_in, vf.eng_loc, ck); g.finish()
                            vf.eng_kv[:ck] = vf.eng_loc[:ck]
                        for ti in range(ck):
                            h_np = self.md_h0[c0 + ti]; kv_e = vf.eng_kv[ti]
                            key = kv_e[:hc * dim].reshape(hc, dim); val = kv_e[hc * dim:]
                            rstd = (1.0 / np.sqrt(np.mean(h_np * h_np, -1) + hp["norm_eps"])) * (1.0 / np.sqrt(np.mean(key * key, -1) + hp["norm_eps"]))
                            dot = np.sum(h_np * d["eng_qk"] * key, -1) * rstd * (dim ** -0.5)
                            gate = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
                            self.md_h0[c0 + ti] = h_np + gate[:, None] * val[None, :]
                if _md_prof: _mp["eng"] += time.perf_counter() - _t0

            # 1. ZERO-COPY Fused PM4 Attention Graph (1 kick on 36/40 layers when fast_ctx=True; split on comp/long-ctx!)
            if _md_prof: _t0 = time.perf_counter()
            if gr2 is None:
                g.graph_launch(gr1)
            else:
                ratio = d["ratio"]; use_cmp = ratio > 0
                ct, st = m.rope_cmp if use_cmp else m.rope_win
                g.graph_launch(gr1)
                g.barrier()
                g.launch("k_rope_multi", (1, N, 1), (32, 1, 1), [self.md_kv1n, ct, st, 1, hd, hp["rope_dim"], self.md_pos, 0])
                g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.md_q, ct, st, lnh, hd, hp["rope_dim"], self.md_pos, 0])
                g.barrier()
                if stage_win:
                    g.launch("k_copy_slot_multi", (2, N, 1), (256, 1, 1), [self.md_kv1n, self.md_kv0_p_all[L], self.md_wpos, 0x7fffffff, hd])
                else:
                    g.launch("k_copy_slot_multi", (2, N, 1), (256, 1, 1), [self.md_kv1n, self.md_kv0_p_all[L], self.md_pos, win - 1, hd])

                # Per-token causal Compressor (batched WMMA BF16 GEMM for N>=7, ZERO g.finish()!)
                if d["has_comp"]:
                    if _md_prof: _tc0 = time.perf_counter()
                    shared_comp_L = L
                    c_idx = self._md_comp_map[L]
                    if N >= 7:
                        g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_xn, self.md_xbf, N * dim]); g.barrier()
                        gy64_c = (N + 63) // 64; gy128_c = (N + 127) // 128
                        if self._has_bf16_m64n16:
                            g.launch("k_wmma_bf16_m64n16", (hd // 16, gy64_c, 1), (128, 1, 1), [self.md_xbf, d["comp_wkv"], self.md_ckv, N, hd, dim])
                            if ratio > 1:
                                g.launch("k_wmma_bf16_m64n16", (hd // 16, gy64_c, 1), (128, 1, 1), [self.md_xbf, d["comp_wgate"], self.md_csc, N, hd, dim])
                        else:
                            g.launch("k_wmma_bf16_gemm", (hd // 128, gy128_c, 1), (256, 1, 1), [self.md_xbf, d["comp_wkv"], self.md_ckv, N, hd, dim])
                            if ratio > 1:
                                g.launch("k_wmma_bf16_gemm", (hd // 128, gy128_c, 1), (256, 1, 1), [self.md_xbf, d["comp_wgate"], self.md_csc, N, hd, dim])
                        g.barrier()
                    if N >= 7 and ratio == 1:
                        # Fully batched ratio=1 compressor (L=20): 5 barriers + 1-dispatch multi-slot quantizers!
                        ihd = hp["index_head_dim"]
                        g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_ckv, d["comp_norm"], self.md_clat, hd, eps_bits]); g.barrier()
                        for c0, c1 in chunks:
                            ck = c1 - c0
                            kn_i = f"k_bf16_gemv_t{ck}" if ck >= 2 else "k_bf16_gemv"
                            g.launch(kn_i, ((ihd + 3) // 4, 1, 1), (128, 1, 1), [d["idx_wk"], self.md_clat[c0:], self.md_ik[c0:], ihd, hd])
                        g.barrier()
                        g.launch("k_rope_multi", (1, N, 1), (32, 1, 1), [self.md_clat, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.md_pos, 0])
                        g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_ik, d["idx_knorm"], self.md_ikn, ihd, eps_bits]); g.barrier()
                        g.launch("k_rope_multi", (1, N, 1), (32, 1, 1), [self.md_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.md_pos, 0]); g.barrier()
                        if self._has_comp_multi:
                            self.md_qf_dst_p[c_idx, 0, :N] = [sl._comp_kv_ptrs[L] for sl in tok_slots]
                            self.md_qm_q_p[c_idx, 0, :N] = [sl._idx_k_ptrs[L] for sl in tok_slots]
                            self.md_qm_s_p[c_idx, 0, :N] = [sl._idx_ks_ptrs[L] for sl in tok_slots]
                            self.md_q_slot[c_idx, 0, :N] = tok_pos
                            g.launch("k_quant_fp4_512_multi", (N, 1, 1), (128, 1, 1),
                                     [self.md_clat, self.md_qf_dst_p[c_idx, 0], self.md_q_slot[c_idx, 0]])
                            g.launch("k_quant_mxfp4_128_multi", (N, 1, 1), (32, 1, 1),
                                     [self.md_ikn, self.md_qm_q_p[c_idx, 0], self.md_qm_s_p[c_idx, 0], self.md_q_slot[c_idx, 0]])
                        else:
                            for ti, (sl, p_i) in enumerate(zip(tok_slots, tok_pos)):
                                g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [self.md_clat[ti], sl.comp_kv[L], p_i])
                                g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [self.md_ikn[ti], sl.idx_k[L], sl.idx_ks[L], p_i])
                        g.barrier()
                    elif N >= 7 and ratio == 2 and len(comp_waves) <= 6:
                        # Distinct-slot wave-batched ratio=2 compressor with 1-dispatch multi-slot copy/merge/quant!
                        ihd = hp["index_head_dim"]
                        st_kv_base = self.md_st_kv[c_idx].ctypes.data
                        st_sc_base = self.md_st_sc[c_idx].ctypes.data
                        for w_idx, wave in enumerate(comp_waves):
                            even_list = []
                            odd_list = []
                            for ti, sl, p_i in wave:
                                if (p_i & 1) == 0:
                                    even_list.append((ti, sl, p_i))
                                else:
                                    odd_list.append((ti, sl, p_i))
                            if even_list:
                                if self._has_comp_multi:
                                    cp_si = []; cp_dp = []; cp_sp = []; cp_ds = []
                                    for ti, sl, _p_i in even_list:
                                        cp_si.append(ti); cp_dp.append(sl._comp_kv_st_ptrs[L]); cp_sp.append(sl._comp_sc_st_ptrs[L]); cp_ds.append(0)
                                        if st_snaps is not None:
                                            cp_si.append(ti); cp_dp.append(st_kv_base); cp_sp.append(st_sc_base); cp_ds.append(ti)
                                            st_snaps[(ti, L)] = (c_idx, ti)
                                    n_cp = len(cp_si)
                                    self.md_cp_src_i[c_idx, w_idx, :n_cp] = cp_si
                                    self.md_cp_dst_p[c_idx, w_idx, :n_cp] = cp_dp
                                    self.md_cp_sc_dst_p[c_idx, w_idx, :n_cp] = cp_sp
                                    self.md_cp_dst_s[c_idx, w_idx, :n_cp] = cp_ds
                                    g.launch("k_copy_slot_ptrs", (2, n_cp, 1), (256, 1, 1),
                                             [self.md_ckv, self.md_cp_src_i[c_idx, w_idx], self.md_cp_dst_p[c_idx, w_idx], self.md_cp_dst_s[c_idx, w_idx], hd])
                                    g.launch("k_copy_slot_ptrs", (2, n_cp, 1), (256, 1, 1),
                                             [self.md_csc, self.md_cp_src_i[c_idx, w_idx], self.md_cp_sc_dst_p[c_idx, w_idx], self.md_cp_dst_s[c_idx, w_idx], hd])
                                else:
                                    for ti, sl, _p_i in even_list:
                                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.md_ckv[ti], sl.comp_kv_st[L], 0, hd])
                                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.md_csc[ti], sl.comp_sc_st[L], 0, hd])
                                        if st_snaps is not None:
                                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.md_ckv[ti], self.md_st_kv[c_idx], ti, hd])
                                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.md_csc[ti], self.md_st_sc[c_idx], ti, hd])
                                            st_snaps[(ti, L)] = (c_idx, ti)
                            if odd_list:
                                n_odd = len(odd_list)
                                if self._has_comp_multi:
                                    self.md_cm_k0_p[c_idx, w_idx, :n_odd] = [sl._comp_kv_st_ptrs[L] for _ti, sl, _p in odd_list]
                                    self.md_cm_s0_p[c_idx, w_idx, :n_odd] = [sl._comp_sc_st_ptrs[L] for _ti, sl, _p in odd_list]
                                    self.md_cm_ti[c_idx, w_idx, :n_odd] = [ti for ti, _sl, _p in odd_list]
                                    self.md_odd_pos[c_idx, w_idx, :n_odd] = [p_i - 1 for _ti, _sl, p_i in odd_list]
                                    g.launch("k_comp_merge2_multi", (2, n_odd, 1), (256, 1, 1),
                                             [self.md_cm_k0_p[c_idx, w_idx], self.md_cm_s0_p[c_idx, w_idx],
                                              self.md_ckv, self.md_csc, self.md_cm_ti[c_idx, w_idx], self.md_clat_in, hd])
                                else:
                                    for oi, (ti, sl, p_i) in enumerate(odd_list):
                                        g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1),
                                                 [sl.comp_kv_st[L], sl.comp_sc_st[L], self.md_ckv[ti], self.md_csc[ti], self.md_clat_in[oi], hd])
                                        self.md_odd_pos[c_idx, w_idx, oi] = p_i - 1
                                g.barrier()
                                g.launch("k_rmsnorm", (n_odd, 1, 1), (256, 1, 1), [self.md_clat_in, d["comp_norm"], self.md_clat, hd, eps_bits]); g.barrier()
                                co = 0
                                while co < n_odd:
                                    ck = min(6, n_odd - co)
                                    kn_i = f"k_bf16_gemv_t{ck}" if ck >= 2 else "k_bf16_gemv"
                                    g.launch(kn_i, ((ihd + 3) // 4, 1, 1), (128, 1, 1), [d["idx_wk"], self.md_clat[co:], self.md_ik[co:], ihd, hd])
                                    co += ck
                                g.barrier()
                                g.launch("k_rope_multi", (1, n_odd, 1), (32, 1, 1), [self.md_clat, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.md_odd_pos[c_idx, w_idx], 0])
                                g.launch("k_rmsnorm", (n_odd, 1, 1), (256, 1, 1), [self.md_ik, d["idx_knorm"], self.md_ikn, ihd, eps_bits]); g.barrier()
                                g.launch("k_rope_multi", (1, n_odd, 1), (32, 1, 1), [self.md_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.md_odd_pos[c_idx, w_idx], 0]); g.barrier()
                                if self._has_comp_multi:
                                    self.md_qf_dst_p[c_idx, w_idx, :n_odd] = [sl._comp_kv_ptrs[L] for _ti, sl, _p in odd_list]
                                    self.md_qm_q_p[c_idx, w_idx, :n_odd] = [sl._idx_k_ptrs[L] for _ti, sl, _p in odd_list]
                                    self.md_qm_s_p[c_idx, w_idx, :n_odd] = [sl._idx_ks_ptrs[L] for _ti, sl, _p in odd_list]
                                    self.md_q_slot[c_idx, w_idx, :n_odd] = [p_i >> 1 for _ti, _sl, p_i in odd_list]
                                    g.launch("k_quant_fp4_512_multi", (n_odd, 1, 1), (128, 1, 1),
                                             [self.md_clat, self.md_qf_dst_p[c_idx, w_idx], self.md_q_slot[c_idx, w_idx]])
                                    g.launch("k_quant_mxfp4_128_multi", (n_odd, 1, 1), (32, 1, 1),
                                             [self.md_ikn, self.md_qm_q_p[c_idx, w_idx], self.md_qm_s_p[c_idx, w_idx], self.md_q_slot[c_idx, w_idx]])
                                else:
                                    for oi, (_ti, sl, p_i) in enumerate(odd_list):
                                        g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [self.md_clat[oi], sl.comp_kv[L], p_i >> 1])
                                        g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [self.md_ikn[oi], sl.idx_k[L], sl.idx_ks[L], p_i >> 1])
                                g.barrier()
                            elif even_list:
                                g.barrier()
                    else:
                        for ti, (sl, p_i) in enumerate(zip(tok_slots, tok_pos)):
                            latent_ready = False
                            if N >= 7:
                                ckv_src = self.md_ckv[ti]; csc_src = self.md_csc[ti]
                            else:
                                ckv_src = m.s_ckv; csc_src = m.s_csc
                                m._bf16(d["comp_wkv"], self.md_xn[ti], m.s_ckv, hd, dim)
                                if ratio > 1: m._bf16(d["comp_wgate"], self.md_xn[ti], m.s_csc, hd, dim)
                                g.barrier()
                            if ratio == 1:
                                m._rmsnorm(ckv_src, d["comp_norm"], m.s_clat, hd); latent_ready = True
                            else:
                                if p_i % ratio == 0:
                                    g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [ckv_src, sl.comp_kv_st[L], 0, hd])
                                    g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [csc_src, sl.comp_sc_st[L], 0, hd])
                                    if st_snaps is not None:
                                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [ckv_src, self.md_st_kv[c_idx], ti, hd])
                                        g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [csc_src, self.md_st_sc[c_idx], ti, hd])
                                        st_snaps[(ti, L)] = (c_idx, ti)
                                    g.barrier()
                                else:
                                    g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1), [sl.comp_kv_st[L], sl.comp_sc_st[L], ckv_src, csc_src, m.s_ckv, hd]); g.barrier()
                                    m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                            if latent_ready:
                                g.barrier()
                                m._bf16(d["idx_wk"], m.s_clat, m.s_ik, hp["index_head_dim"], hd); g.barrier()
                                m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                                m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, hp["index_head_dim"])
                                g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, sl.comp_kv[L], p_i // ratio]); g.barrier()
                                m._rope(m.s_ikn, 1, hp["index_head_dim"], p_i + 1 - ratio, True, 0); g.barrier()
                                g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, sl.idx_k[L], sl.idx_ks[L], p_i // ratio]); g.barrier()
                    if _md_prof: _mp["comp"] += time.perf_counter() - _tc0

                # Split-Batch GPU Indexer when long context
                if d["has_idx"] and not fast_ctx:
                    if m.world == 2 and N >= 2:
                        b_split = N // 2
                        my_ts = range(0, b_split) if m.rank == 0 else range(b_split, N)
                        peer_ts = range(b_split, N) if m.rank == 0 else range(0, b_split)
                        tk_cap = hp["index_topk"]; bs_c = hp["cand_block_size"]; tb_cap = hp["cand_topk_blocks"]
                        b_max = max(b_split, N - b_split); is_csrc = (L == hp["cand_src"])
                        row_w = 1 + tk_cap + (1 + tb_cap if is_csrc else 0)
                        tx_b = np.full((b_max, row_w), -1, dtype=np.int32)
                        for il, ti in enumerate(my_ts):
                            sl = tok_slots[ti]; p_i = tok_pos[ti]; cl = (p_i + 1) // ratio if use_cmp else 0
                            if cl == 0:
                                shared_topk[ti] = np.empty(0, np.int32); tx_b[il, 0] = 0
                            elif cl <= tk_cap and (not is_csrc or (cl + bs_c - 1) // bs_c <= tb_cap):
                                sel = ar[:cl]; shared_topk[ti] = sel + split_at; tx_b[il, 0] = cl; tx_b[il, 1:1 + cl] = sel
                                if is_csrc: shared_cand[ti] = None; tx_b[il, 1 + tk_cap] = 0
                            else:
                                m._fp8(d["idx_wq_b"], self.md_qrn[ti], m.s_iq)
                                m._bf16(d["idx_wproj"], self.md_xn[ti], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                                m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                                sel, shared_cand[ti] = m.gpu_indexer_topk(L, m.s_iq, m.s_iw, sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], cl, shared_cand[ti], split_dist=False)
                                shared_topk[ti] = sel + split_at; tx_b[il, 0] = len(sel); tx_b[il, 1:1 + len(sel)] = sel
                                if is_csrc:
                                    if shared_cand[ti] is not None:
                                        bids = np.unique(shared_cand[ti] // bs_c)
                                        tx_b[il, 1 + tk_cap] = len(bids); tx_b[il, 2 + tk_cap:2 + tk_cap + len(bids)] = bids
                                    else: tx_b[il, 1 + tk_cap] = 0
                        rx_b = np.empty_like(tx_b)
                        m.link.exchange_bytes(memoryview(tx_b).cast("B"), memoryview(rx_b).cast("B"), tag=940 + L)
                        for il, ti in enumerate(peer_ts):
                            nt = int(rx_b[il, 0])
                            shared_topk[ti] = (rx_b[il, 1:1 + nt].copy() + split_at) if nt > 0 else np.empty(0, np.int32)
                            if is_csrc:
                                nb_r = int(rx_b[il, 1 + tk_cap])
                                if nb_r > 0:
                                    bids = rx_b[il, 2 + tk_cap:2 + tk_cap + nb_r]; cl_p = (tok_pos[ti] + 1) // ratio
                                    cids = (bids[:, None].astype(np.int32) * bs_c + np.arange(bs_c, dtype=np.int32)[None, :]).reshape(-1)
                                    shared_cand[ti] = cids[cids < cl_p]
                                else: shared_cand[ti] = None
                    else:
                        for ti, (sl, p_i) in enumerate(zip(tok_slots, tok_pos)):
                            cl = (p_i + 1) // ratio if use_cmp else 0
                            if cl == 0: shared_topk[ti] = np.empty(0, np.int32)
                            else:
                                m._fp8(d["idx_wq_b"], self.md_qrn[ti], m.s_iq)
                                m._bf16(d["idx_wproj"], self.md_xn[ti], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                                m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                                sel, shared_cand[ti] = m.gpu_indexer_topk(L, m.s_iq, m.s_iw, sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], cl, shared_cand[ti], split_dist=False)
                                shared_topk[ti] = sel + split_at

                # Exact causal 2-KV Sparse Attention + inv RoPE + PM4 Graph 2 + AR1!
                g.barrier()
                if fast_ctx:
                    ix_b, ni_b = (self.md_idxs_r0, self.md_n_idxs_r0) if ratio == 0 else ((self.md_idxs_r1, self.md_n_idxs_r1) if ratio == 1 else (self.md_idxs_r2, self.md_n_idxs_r2))
                else:
                    for ti, w_ix in enumerate(w_ixs):
                        nw = len(w_ix)
                        self.md_idxs[ti, :nw] = w_ix
                        if use_cmp:
                            tk = shared_topk[ti]; ntk = len(tk)
                            if ntk > 0: self.md_idxs[ti, nw:nw + ntk] = tk
                            self.md_n_idxs[ti] = nw + ntk
                        else:
                            self.md_n_idxs[ti] = nw
                    ix_b, ni_b = self.md_idxs, self.md_n_idxs

                if N >= 16:
                    g.launch("k_wmma_mqa_2kv_multi", (lnh // 16, N, 1), (128, 1, 1),
                             [self.md_q, self.md_kv0_p_all[L], self.md_kv1_p_all[L], d["attn_sink"], ix_b, ni_b, self.md_ao, lnh, vf.idx_stride, split_at, attn_scale])
                else:
                    g.launch("k_sparse_attn_2kv_multi", (lnh, N, 1), (256, 1, 1),
                             [self.md_q, self.md_kv0_p_all[L], self.md_kv1_p_all[L], d["attn_sink"], ix_b, ni_b, self.md_ao, lnh, vf.idx_stride, split_at, attn_scale])
                g.barrier()
                g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.md_ao, ct, st, lnh, hd, hp["rope_dim"], self.md_pos, 1])
                g.barrier()
                g.graph_launch(gr2)
            if _md_prof: _t1 = time.perf_counter(); _mp["attn_cpu"] += _t1 - _t0
            if m.world > 1:
                g.finish()
                if _md_prof: _t2 = time.perf_counter(); _mp["gpu_ar1"] += _t2 - _t1
                m.link.exchange_raw(self._md_tx_mv[:nb_ar], self._md_rx_mv[:nb_ar])
                if _md_prof: _mp["net_ar1"] += time.perf_counter() - _t2
            else:
                g.barrier()

            # 2. ZERO-DRAIN OVERLAPPED FFN: kick gr3_g -> fence_r -> IMMEDIATELY kick gr3_s -> CPU packs MoE while GPU runs shared_experts!
            if _md_prof: _t0 = time.perf_counter()
            g.graph_launch(gr3_g)
            fence_r = g.submit()
            g.graph_launch(gr3_s)
            g._kick()
            g.wait(fence_r)
            if _md_prof: _t1 = time.perf_counter(); _mp["ffn_sh"] += _t1 - _t0; _t0 = _t1

            # 3. ONE UNIFIED MoE PASS ACROSS ALL N TOKENS! (C fastpath c_medium_moe_prep/emit_wave for N >= 8!)
            use_c_md = (_C_MD_PREP is not None and _C_MD_PACK is not None and (N >= 8 or m.world == 1))
            tx_emitted = False
            if use_c_md:
                n_uniq = _C_MD_PREP(
                    self.md_top_e.ctypes.data, self.md_top_w.ctypes.data, m.hot_owner[L].ctypes.data,
                    N, n_act, m.rank, m.world,
                    self.md_tok_cnt.ctypes.data, self.md_tok_map.ctypes.data, self.md_tok_w.ctypes.data,
                    self.md_gidx.ctypes.data,
                    self._c_md_ue.ctypes.data, self._c_md_st.ctypes.data, self._c_md_ct.ctypes.data,
                    self._c_md_meta.ctypes.data,
                )
                n_all = int(self._c_md_meta[1])
                has_wmma = bool(self._c_md_meta[2])
                if n_uniq > 0:
                    sptr_v = self._c_md_sptr
                    def _emit_c_wave_py(want_r, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2, do_g, do_red):
                        if do_g:
                            g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1),
                                     [self.md_xn, self.md_gidx, self.md_ex_bf, dim])
                            g.barrier()
                        _C_MD_PACK(
                            ctypes.byref(self._c_md_bufs),
                            sptr_v.ctypes.data,
                            self._c_md_rdy.ctypes.data if want_r >= 0 else 0,
                            want_r,
                            self._c_md_st.ctypes.data, self._c_md_ct.ctypes.data, self.md_gidx.ctypes.data,
                            n_uniq, dim, inter,
                            b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2,
                            self._c_md_res.ctypes.data, self._c_md_rgs.ctypes.data,
                        )
                        n1 = int(self._c_md_res[0]); nw = int(self._c_md_res[1])
                        o1_e = int(self._c_md_res[2]); ot1_e = int(self._c_md_res[3])
                        o2_e = int(self._c_md_res[4]); ot2_e = int(self._c_md_res[5])
                        if n1:
                            i1 = 2 * b_n1
                            g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                                     [self.md_me_w[i1:], self.md_me_s[i1:], self.md_me_x[i1:], self.md_me_y[i1:], inter, dim])
                        if nw:
                            iw = 2 * b_nw
                            g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw), (128, 1, 1),
                                     [self.md_wm_a[iw:], self.md_wm_w[iw:], self.md_wm_s[iw:], self.md_wm_c[iw:], self.md_wm_m[iw:], inter, dim])
                        rgs = self._c_md_rgs
                        for ri in range(3):
                            rn1c = int(rgs[ri, 2])
                            if rn1c:
                                cnt_r = int(rgs[ri, 0]); ro1 = int(rgs[ri, 1]); rot1 = int(rgs[ri, 3])
                                g.launch(f"k_p8_5120_t{cnt_r}_me", ((inter + 31) // 32, rn1c, 1), (128, 1, 1),
                                         [self.md_p8_w[ro1:], self.md_p8_s[ro1:], self.md_p8_x[ro1:], self.md_p8_y[ro1:], self.md_p8_t[rot1:], dim, inter, inter])
                        g.barrier()
                        g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1),
                                 [self.md_eh1, self.md_eh3, self.md_eha, n_all * inter, lim_bits, _fbits(1.0)])
                        g.barrier()
                        if nw:
                            g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1),
                                     [self.md_eha, self.md_eha_bf, n_all * inter])
                            g.barrier()
                        if n1:
                            g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                                     [self.md_me_w2[b_n1:], self.md_me_s2[b_n1:], self.md_me_x2[b_n1:], self.md_me_y2[b_n1:], dim, inter])
                        if nw:
                            g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw), (128, 1, 1),
                                     [self.md_wm_a2[b_nw:], self.md_wm_w2[b_nw:], self.md_wm_s2[b_nw:], self.md_wm_c2[b_nw:], self.md_wm_m2[b_nw:], dim, inter])
                        for ri in range(3):
                            rn2c = int(rgs[ri, 5])
                            if rn2c:
                                cnt_r = int(rgs[ri, 0]); ro2 = int(rgs[ri, 4]); rot2 = int(rgs[ri, 6])
                                g.launch(f"k_p8_2304_t{cnt_r}_me", ((dim + 31) // 32, rn2c, 1), (128, 1, 1),
                                         [self.md_p8_w2[ro2:], self.md_p8_s2[ro2:], self.md_p8_x2[ro2:], self.md_p8_y2[ro2:], self.md_p8_t2[rot2:], inter, dim, dim])
                        g.barrier()
                        if do_red:
                            g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, N, 1), (256, 1, 1),
                                     [self.md_sub, self.md_eo, self.md_tok_map, self.md_tok_w, self.md_tok_cnt, dim])
                            g.barrier()
                        return b_n1 + n1, b_nw + nw, o1_e, ot1_e, o2_e, ot2_e, False

                    def _emit_c_wave(want_r, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2, do_g, do_red):
                        if self._c_md_emit_ok:
                            cq = self._c_md_q
                            cq.put = g._put; cq.committed = g._committed; cq.koff = g._koff
                            cq.open = 1 if g._open else 0; cq.code_dirty = 1 if g.code_dirty else 0
                            st = g._state
                            if st:
                                cq.st_valid = 1
                                cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz = st
                            else:
                                cq.st_valid = 0
                            va_tx = (self.md_tx_bf.ctypes.data if (do_red and m.world > 1) else 0)
                            rc_e = _C_MD_EMIT(
                                ctypes.byref(cq), self._c_md_ks, ctypes.byref(self._c_md_bufs),
                                sptr_v.ctypes.data,
                                self._c_md_rdy.ctypes.data if want_r >= 0 else 0,
                                want_r,
                                self._c_md_st.ctypes.data, self._c_md_ct.ctypes.data, self.md_gidx.ctypes.data,
                                n_uniq, n_all, N, dim, inter, lim_bits,
                                b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2,
                                1 if do_g else 0, 1 if do_red else 0,
                                self.md_gidx.ctypes.data, self.md_sub.ctypes.data,
                                self.md_tok_map.ctypes.data, self.md_tok_w.ctypes.data, self.md_tok_cnt.ctypes.data,
                                va_tx, self._c_md_res.ctypes.data,
                            )
                            if rc_e == 0:
                                g._put = cq.put; g._committed = cq.committed; g._koff = cq.koff
                                g._open = bool(cq.open); g.code_dirty = bool(cq.code_dirty)
                                if cq.st_valid:
                                    g._state = (cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz)
                                return (int(self._c_md_res[0]), int(self._c_md_res[1]),
                                        int(self._c_md_res[2]), int(self._c_md_res[3]),
                                        int(self._c_md_res[4]), int(self._c_md_res[5]), bool(va_tx))
                        return _emit_c_wave_py(want_r, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2, do_g, do_red)

                    # GPU-first all-hit fastpath: gather pointers in C (~1 us); if 100% cached hits,
                    # kick GPU MoE IMMEDIATELY and overlap Python LRU/freq touch with ~3 ms GPU MoE!
                    fast_hit = False
                    if (_C_GATHER_SPTR is not None and not is_prefill and not m._unhit_queue
                            and not m._prefetch_futs and not m._trace_dir and not m._pf_lens_keys):
                        nm_pre = _C_GATHER_SPTR(m._slot_ptrs[L].ctypes.data, self._c_md_ue.ctypes.data, n_uniq, sptr_v.ctypes.data)
                        if nm_pre == 0:
                            fast_hit = True
                            if _md_prof: _mp["hits"] += n_uniq
                            _, _, _, _, _, _, tx_emitted = _emit_c_wave(-1, 0, 0, 0, 0, 0, 0, has_wmma, True)
                            g._kick()
                            m._touch_experts_hit(L, self._c_md_ue[:n_uniq].tolist())

                    if not fast_hit:
                        ue_list = self._c_md_ue[:n_uniq].tolist()
                        cnt_list = self._c_md_ct[:n_uniq].tolist()
                        _thr_env = os.environ.get("ATHENA_BATCH_STREAM_THR")
                        if _thr_env is not None and _thr_env != "":
                            s_thr = int(_thr_env)
                        else:
                            s_thr = 2 if is_prefill else (0 if N < 8 else 1)
                        slots_e, ready_e, wait_st = m._fetch_experts_begin(L, ue_list, is_prefill=is_prefill, counts=cnt_list, stream_max_cnt=s_thr)
                        if _C_GATHER_SPTR is not None:
                            nm_sp = _C_GATHER_SPTR(m._slot_ptrs[L].ctypes.data, self._c_md_ue.ctypes.data, n_uniq, sptr_v.ctypes.data)
                            if nm_sp > 0:
                                for ii in range(n_uniq):
                                    if sptr_v[ii, 0] == 0:
                                        sl_e = slots_e[ii]
                                        sptr_v[ii, 0] = sl_e[6]; sptr_v[ii, 1] = sl_e[7]; sptr_v[ii, 2] = sl_e[8]
                                        sptr_v[ii, 3] = sl_e[9]; sptr_v[ii, 4] = sl_e[10]; sptr_v[ii, 5] = sl_e[11]
                        else:
                            for ii, sl_e in enumerate(slots_e):
                                sptr_v[ii, 0] = sl_e[6]; sptr_v[ii, 1] = sl_e[7]; sptr_v[ii, 2] = sl_e[8]
                                sptr_v[ii, 3] = sl_e[9]; sptr_v[ii, 4] = sl_e[10]; sptr_v[ii, 5] = sl_e[11]

                        if wait_st is None:
                            if _md_prof: _mp["hits"] += n_uniq
                            _, _, _, _, _, _, tx_emitted = _emit_c_wave(-1, 0, 0, 0, 0, 0, 0, has_wmma, True)
                        else:
                            rdy_arr = self._c_md_rdy
                            n_hit = 0
                            for ii, ok in enumerate(ready_e):
                                rdy_arr[ii] = 1 if ok else 0
                                if ok: n_hit += 1
                            n_miss = n_uniq - n_hit
                            if _md_prof: _mp["hits"] += n_hit; _mp["misses"] += n_miss
                            b_n1 = b_nw = b_o1 = b_ot1 = b_o2 = b_ot2 = 0
                            gathered = False
                            if n_hit:
                                b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2, _ = _emit_c_wave(1, 0, 0, 0, 0, 0, 0, has_wmma, n_miss == 0)
                                gathered = has_wmma
                                if n_miss:
                                    g._kick()
                            if _md_prof: _tn0 = time.perf_counter()
                            m._fetch_experts_wait(wait_st)
                            if _md_prof: _mp["nvme_wait"] += time.perf_counter() - _tn0
                            if n_miss:
                                _, _, _, _, _, _, tx_emitted = _emit_c_wave(0, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2, has_wmma and not gathered, True)
                            elif not n_hit:
                                g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, N, 1), (256, 1, 1),
                                         [self.md_sub, self.md_eo, self.md_tok_map, self.md_tok_w, self.md_tok_cnt, dim])
                                g.barrier()
            else:
                flat_e_all = struct.unpack(rt_fmt_e, self._md_top_e_mv[:rt_nb])
                flat_w_all = struct.unpack(rt_fmt_w, self._md_top_w_mv[:rt_nb])
                flat_t = np.repeat(np.arange(N, dtype=np.int32), n_act)
                flat_e = np.array(flat_e_all, dtype=np.int32)
                flat_w = np.array(flat_w_all, dtype=np.float32)
                who = vf._assign_distinct_balanced(L, sorted(set(flat_e_all)))
                mask = np.array([who[e] == m.rank for e in flat_e_all], dtype=bool)
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]
                if len(le):
                    order = np.argsort(le, kind="stable"); le, lt, lw = le[order], lt[order], lw[order]
                    uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
                    n_all = len(lt)
                    cnt_list = counts.tolist()
                    st_list = starts.tolist()
                    slots_e, ready_e, wait_st = m._fetch_experts_begin(L, uniq_e.tolist(), is_prefill=is_prefill, counts=cnt_list, stream_max_cnt=0)
                    ord_t = np.argsort(lt, kind="stable"); lt_s = lt[ord_t]
                    t_cnt = np.bincount(lt_s, minlength=N).astype(np.uint32); t_cnt_i = t_cnt.astype(np.int64)
                    pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                    t_map = np.zeros((N, 8), dtype=np.uint32); t_w = np.zeros((N, 8), dtype=np.float32)
                    t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32); t_w[lt_s, pos_in_tok] = lw[ord_t]
                    self.md_tok_cnt[:N] = t_cnt; self.md_tok_map[:N] = t_map; self.md_tok_w[:N] = t_w

                    lt_list = lt.tolist()
                    has_wmma = any(c >= 5 for c in cnt_list)
                    if has_wmma:
                        self.md_gidx[:n_all] = lt
                        g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.md_xn, self.md_gidx, self.md_ex_bf, dim])
                        g.barrier()

                    xn_b = self.md_xn.ctypes.data; ex_b = self.md_ex_bf.ctypes.data
                    e1_b = self.md_eh1.ctypes.data; e3_b = self.md_eh3.ctypes.data
                    ea_b = self.md_eha.ctypes.data; eab_b = self.md_eha_bf.ctypes.data; eo_b = self.md_eo.ctypes.data

                    def _emit_md_wave(idxs, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2):
                        w_l=[]; s_l=[]; x_l=[]; y_l=[]; w2_l=[]; s2_l=[]; x2_l=[]; y2_l=[]
                        wa_l=[]; ww_l=[]; ws_l=[]; wc_l=[]; wm_l=[]
                        wa2_l=[]; ww2_l=[]; ws2_l=[]; wc2_l=[]; wm2_l=[]
                        p8_by = {2: [], 3: [], 4: []}
                        for ii in idxs:
                            sl_e = slots_e[ii]; s0 = st_list[ii]; cnt = cnt_list[ii]
                            if cnt == 1:
                                w_l += [sl_e[6], sl_e[8]]; s_l += [sl_e[7], sl_e[9]]
                                xt = xn_b + lt_list[s0] * dim * 4; x_l += [xt, xt]; y_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]
                                w2_l.append(sl_e[10]); s2_l.append(sl_e[11]); x2_l.append(ea_b + s0 * inter * 4); y2_l.append(eo_b + s0 * dim * 4)
                            elif cnt <= 4:
                                p8_by[cnt].append((sl_e, s0, lt_list[s0:s0 + cnt]))
                            else:
                                xp = ex_b + s0 * dim * 2
                                wa_l += [xp, xp]; ww_l += [sl_e[6], sl_e[8]]; ws_l += [sl_e[7], sl_e[9]]
                                wc_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]; wm_l += [cnt, cnt]
                                wa2_l.append(eab_b + s0 * inter * 2); ww2_l.append(sl_e[10]); ws2_l.append(sl_e[11])
                                wc2_l.append(eo_b + s0 * dim * 4); wm2_l.append(cnt)
                        n1 = len(w2_l); nw = len(wa2_l)
                        if n1:
                            i1 = 2 * b_n1
                            self.md_me_w[i1:i1+2*n1]=w_l; self.md_me_s[i1:i1+2*n1]=s_l; self.md_me_x[i1:i1+2*n1]=x_l; self.md_me_y[i1:i1+2*n1]=y_l
                            self.md_me_w2[b_n1:b_n1+n1]=w2_l; self.md_me_s2[b_n1:b_n1+n1]=s2_l; self.md_me_x2[b_n1:b_n1+n1]=x2_l; self.md_me_y2[b_n1:b_n1+n1]=y2_l
                            g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                                     [self.md_me_w[i1:], self.md_me_s[i1:], self.md_me_x[i1:], self.md_me_y[i1:], inter, dim])
                        if nw:
                            iw = 2 * b_nw
                            self.md_wm_a[iw:iw+2*nw]=wa_l; self.md_wm_w[iw:iw+2*nw]=ww_l; self.md_wm_s[iw:iw+2*nw]=ws_l; self.md_wm_c[iw:iw+2*nw]=wc_l; self.md_wm_m[iw:iw+2*nw]=wm_l
                            self.md_wm_a2[b_nw:b_nw+nw]=wa2_l; self.md_wm_w2[b_nw:b_nw+nw]=ww2_l; self.md_wm_s2[b_nw:b_nw+nw]=ws2_l; self.md_wm_c2[b_nw:b_nw+nw]=wc2_l; self.md_wm_m2[b_nw:b_nw+nw]=wm2_l
                            g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw), (128, 1, 1),
                                     [self.md_wm_a[iw:], self.md_wm_w[iw:], self.md_wm_s[iw:], self.md_wm_c[iw:], self.md_wm_m[iw:], inter, dim])
                        p8_ranges = []
                        o1 = b_o1; ot1 = b_ot1; o2 = b_o2; ot2 = b_ot2
                        pw_l=[]; ps_l=[]; px_l=[]; py_l=[]; pt_l=[]
                        pw2_l=[]; ps2_l=[]; px2_l=[]; py2_l=[]; pt2_l=[]
                        for cnt in (2, 3, 4):
                            jlist = p8_by[cnt]
                            if not jlist: continue
                            nj = len(jlist)
                            p8_ranges.append((cnt, o1, 2 * nj, ot1, o2, nj, ot2))
                            seq_c = list(range(cnt))
                            for sl_e, s0, tc in jlist:
                                pw_l += [sl_e[6], sl_e[8]]; ps_l += [sl_e[7], sl_e[9]]
                                px_l += [xn_b, xn_b]; py_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]
                                pt_l.extend(tc); pt_l.extend(tc)
                                pw2_l.append(sl_e[10]); ps2_l.append(sl_e[11])
                                px2_l.append(ea_b + s0 * inter * 4); py2_l.append(eo_b + s0 * dim * 4)
                                pt2_l.extend(seq_c)
                            o1 += 2 * nj; ot1 += 2 * nj * cnt; o2 += nj; ot2 += nj * cnt
                        if o1 > b_o1:
                            self.md_p8_w[b_o1:o1]=pw_l; self.md_p8_s[b_o1:o1]=ps_l; self.md_p8_x[b_o1:o1]=px_l; self.md_p8_y[b_o1:o1]=py_l; self.md_p8_t[b_ot1:ot1]=pt_l
                            self.md_p8_w2[b_o2:o2]=pw2_l; self.md_p8_s2[b_o2:o2]=ps2_l; self.md_p8_x2[b_o2:o2]=px2_l; self.md_p8_y2[b_o2:o2]=py2_l; self.md_p8_t2[b_ot2:ot2]=pt2_l
                            for cnt, ro1, rn1c, rot1, _, _, _ in p8_ranges:
                                g.launch(f"k_p8_5120_t{cnt}_me", ((inter + 31) // 32, rn1c, 1), (128, 1, 1),
                                         [self.md_p8_w[ro1:], self.md_p8_s[ro1:], self.md_p8_x[ro1:], self.md_p8_y[ro1:], self.md_p8_t[rot1:], dim, inter, inter])
                        g.barrier()
                        g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1), [self.md_eh1, self.md_eh3, self.md_eha, n_all * inter, lim_bits, _fbits(1.0)])
                        g.barrier()
                        if nw:
                            g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.md_eha, self.md_eha_bf, n_all * inter])
                            g.barrier()
                        if n1:
                            g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                                     [self.md_me_w2[b_n1:], self.md_me_s2[b_n1:], self.md_me_x2[b_n1:], self.md_me_y2[b_n1:], dim, inter])
                        if nw:
                            g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw), (128, 1, 1),
                                     [self.md_wm_a2[b_nw:], self.md_wm_w2[b_nw:], self.md_wm_s2[b_nw:], self.md_wm_c2[b_nw:], self.md_wm_m2[b_nw:], dim, inter])
                        if o2 > b_o2:
                            for cnt, _, _, _, ro2, rn2c, rot2 in p8_ranges:
                                g.launch(f"k_p8_2304_t{cnt}_me", ((dim + 31) // 32, rn2c, 1), (128, 1, 1),
                                         [self.md_p8_w2[ro2:], self.md_p8_s2[ro2:], self.md_p8_x2[ro2:], self.md_p8_y2[ro2:], self.md_p8_t2[rot2:], inter, dim, dim])
                        g.barrier()
                        return b_n1 + n1, b_nw + nw, o1, ot1, o2, ot2

                    if wait_st is None:
                        if _md_prof: _mp["hits"] += len(slots_e)
                        _emit_md_wave(range(len(slots_e)), 0, 0, 0, 0, 0, 0)
                    else:
                        hit_idx = [ii for ii, ok in enumerate(ready_e) if ok]
                        miss_idx = [ii for ii, ok in enumerate(ready_e) if not ok]
                        if _md_prof: _mp["hits"] += len(hit_idx); _mp["misses"] += len(miss_idx)
                        b_n1 = b_nw = b_o1 = b_ot1 = b_o2 = b_ot2 = 0
                        if hit_idx:
                            b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2 = _emit_md_wave(hit_idx, 0, 0, 0, 0, 0, 0)
                            g._kick()
                        if _md_prof: _tn0 = time.perf_counter()
                        m._fetch_experts_wait(wait_st)
                        if _md_prof: _mp["nvme_wait"] += time.perf_counter() - _tn0
                        if miss_idx:
                            _emit_md_wave(miss_idx, b_n1, b_nw, b_o1, b_ot1, b_o2, b_ot2)

                    g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_sub, self.md_eo, self.md_tok_map, self.md_tok_w, self.md_tok_cnt, dim])
                    g.barrier()
            if _md_prof: _t1 = time.perf_counter(); _mp["moe_pack"] += (_t1 - _t0)

            if m.world > 1:
                if not tx_emitted:
                    g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_sub, self.md_tx_bf, N * dim])
                g.finish()
                if _md_prof: _t2 = time.perf_counter(); _mp["gpu_ar2"] += _t2 - _t1
                m.link.exchange_raw(self._md_tx_mv[:nb_ar], self._md_rx_mv[:nb_ar])
                if _md_prof: _mp["net_ar2"] += time.perf_counter() - _t2
            g.graph_launch(gr4)
            g.barrier()

        # 4. ZERO-COPY PM4 lm_head (6-bit screened greedy N<=12, full WMMA BF16 for N>=13 OR any_sample N>=7!)
        if _md_prof: _th0 = time.perf_counter()
        if not any_sample or N >= 13:
            g.graph_launch(gr_head); g.finish()
        elif N >= 7:
            # For N=7..12 T>0 sampling, 1-dispatch WMMA BF16 (~4.5 ms) beats 6-bit delta=14.0 s2 (~11.9 ms) by 2.6x!
            eps_b = _fbits(hp["norm_eps"])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h0, self.md_pre0, self.md_x, dim]); g.barrier()
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_x, m.final_norm, self.md_xn, dim, eps_b]); g.barrier()
            g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.md_xn, self.md_xbf, N * dim]); g.barrier()
            g.launch("k_wmma_bf16_gemm", ((m.local_vocab + 127) // 128, (N + 127) // 128, 1), (256, 1, 1),
                     [self.md_xbf, m.head_w, self.md_logits, N, m.local_vocab, dim]); g.finish()
        else:
            eps_b = _fbits(hp["norm_eps"])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.md_h0, self.md_pre0, self.md_x, dim]); g.barrier()
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.md_x, m.final_norm, self.md_xn, dim, eps_b]); g.barrier()
            for c0, c1 in chunks:
                ck = c1 - c0; rpw = 2 if ck >= 3 else 1
                g.launch(f"k_head_i6_s1_t{ck}", ((m.local_vocab + 4 * rpw - 1) // (4 * rpw), 1, 1), (128, 1, 1),
                         [m.head_i6, m.head_sc6, self.md_xn[c0:], self.md_head_ap[c0:], m.local_vocab, dim])
            g.barrier()
            g.launch("k_head_thr", (N, 1, 1), (256, 1, 1), [self.md_head_ap, m.head_bd6, self.md_xn, self.md_head_thr, m.local_vocab, dim, _fbits(14.0)]); g.barrier()
            g.launch("k_head_i6_s2", ((m.local_vocab + 3) // 4, N, 1), (128, 1, 1),
                     [m.head_w, self.md_xn, self.md_head_ap, m.head_bd6, self.md_head_thr, self.md_logits, m.local_vocab, dim]); g.finish()
        if _md_prof:
            _mp["head"] = time.perf_counter() - _th0
            _mp["moe_pack"] -= _mp["nvme_wait"]
            tot = sum(v for k, v in _mp.items() if k not in ("hits", "misses")) * 1e3
            print(f"MD_PROF(N={N:2d}, h={_mp['hits']:4d}, m={_mp['misses']:3d}): "
                  + " ".join(f"{k}={_mp[k]*1e3:.1f}" for k in ("eng","attn_cpu","comp","gpu_ar1","net_ar1","ffn_sh","moe_pack","nvme_wait","gpu_ar2","net_ar2","head"))
                  + f" | tot={tot:.1f}ms ({N/(tot*1e-3):.1f} tok/s)", file=sys.stderr, flush=True)
        return self.md_logits[:N]

    def compute_lookup(self, slots, last_tokens, max_k=None):
        """Per-slot longest-match lookup drafts + match lengths (leader only in 2-machine mode)."""
        if not getattr(self.m, "lookup_enabled", LOOKUP_ENABLED):
            return None, None
        if max_k is None:
            mk = getattr(self.m, "lookup_max_k", None)
            max_k = LOOKUP_MAX_K if mk is None else int(mk)
        if max_k <= 0:
            return [[] for _ in slots], [0 for _ in slots]
        drafts = []; mlens = []
        for b, sl in enumerate(slots):
            if sl._lk is None:
                sl._lk = SlotLookup()
            d, ml = sl._lk.draft(sl.tokens, max_k=max_k, last_tok=last_tokens[b])
            drafts.append(d); mlens.append(ml)
        return drafts, mlens

    def step_dspark_batch(self, slots, last_tokens, draft_k=3, lookup=None, lookup_mlen=None,
                          temps=None, top_ps=None, top_ks=None, rngs=None):
        """TRUE 1-PASS Batched DSpark for B = 1..32 greedy and B = 2..8 stochastic (exact Leviathan p/q)!
        Uses 1-pass ds.draft_batch() + 1-pass PM4 v3 target verify + 1-pass ds.feed_main_batch().
        `lookup`/`lookup_mlen`: leader-computed longest-match lookup drafts and their match lengths.
        Rank 0 is the sole authority for DraftGate & sampling decisions."""
        m = self.m; ds = m.dspark; hp = m.hp; win = hp["window"]
        B = len(slots)
        do_samp = (temps is not None)
        assert ds is not None and ds.loaded and 1 <= B <= 64
        dk = min(draft_k, max(1, (192 // B) - 1))
        pcum_b = 0.14 if do_samp else (0.18 if B <= 4 else (0.20 if B <= 16 else 0.22))

        _dsb_prof = (os.environ.get("ATHENA_DSB_PROF") == "1") and (m.rank == 0)
        if _dsb_prof: _td0 = time.perf_counter()
        if do_samp:
            all_drafts, all_q = ds.draft_batch(slots, last_tokens, draft_k=dk, pcum=pcum_b,
                                               temps=temps, top_ps=top_ps, top_ks=top_ks, rngs=rngs)
        else:
            all_drafts = ds.draft_batch(slots, last_tokens, draft_k=dk, pcum=pcum_b)
            all_q = None
        if _dsb_prof: _td1 = time.perf_counter()
        # ---- lookup vs DSpark: compete per slot on Rank 0 (greedy mode; stochastic keeps DSpark q(x)) ----
        src = ["ds"] * B; used_n = [len(d) for d in all_drafts]
        gates = []
        for sl in slots:
            if sl._gate is None:
                sl._gate = DraftGate()
            gates.append(sl._gate)
        if not do_samp:
            take_lens = bytearray(B)
            if m.rank == 0:
                if lookup is None:
                    lookup, lookup_mlen = self.compute_lookup(slots, last_tokens)
                if lookup is not None and getattr(m, "lookup_enabled", LOOKUP_ENABLED):
                    mk_cfg = getattr(m, "lookup_max_k", None)
                    mk = LOOKUP_MAX_K if mk_cfg is None else int(mk_cfg)
                    cap_b = min(mk, 63, max(1, VERIFY_ROWS // B - 1)) if mk > 0 else 0
                    for b in range(B):
                        D = all_drafts[b]
                        L = lookup[b][:cap_b] if (cap_b > 0 and b < len(lookup)) else []
                        ml = lookup_mlen[b] if lookup_mlen and b < len(lookup_mlen) else 0
                        take, s = gates[b].choose(D, L, ml)
                        if take and L:
                            all_drafts[b] = L
                            take_lens[b] = min(255, len(L))
                        else:
                            all_drafts[b] = D[:dk]
                            take_lens[b] = 0
                        src[b] = s; used_n[b] = len(all_drafts[b])
                        if getattr(m, "lookup_stats", False):
                            if L: m.lk_fire += 1
                            if take:
                                m.lk_win += 1
                                m.lk_extra += max(0, len(L) - len(D))
                                m.lk_toks = getattr(m, "lk_toks", 0) + len(L)
            if m.world > 1:
                rx_take = bytearray(B)
                m.link.exchange_raw(memoryview(take_lens), memoryview(rx_take))
                if m.rank != 0:
                    for b in range(B):
                        ln = rx_take[b]
                        if ln > 0 and lookup is not None and b < len(lookup):
                            all_drafts[b] = lookup[b][:ln]
                        else:
                            all_drafts[b] = all_drafts[b][:dk]
                        used_n[b] = len(all_drafts[b])
        seqs = [[last_tokens[b]] + all_drafts[b] for b in range(B)]

        saves = []
        tok_slots = []; flat_toks = []; tok_pos = []; offsets = []
        cur_o = 0; max_seq_k = 1
        for b, (sl, seq) in enumerate(zip(slots, seqs)):
            Lk = len(seq); max_seq_k = max(max_seq_k, Lk)
            p0 = sl.pos
            w_idx = [(p0 + j) % win for j in range(Lk)]
            st_bak = {L: (sl.comp_kv_st[L].copy(), sl.comp_sc_st[L].copy()) for L in sl.comp_kv_st}
            eng_len = len(sl.engram.history)
            saves.append((p0, w_idx, st_bak, eng_len))
            offsets.append((cur_o, cur_o + Lk))
            for j, tid in enumerate(seq):
                tok_slots.append(sl); flat_toks.append(tid); tok_pos.append(p0 + j)
            cur_o += Lk

        if _dsb_prof: _td2 = time.perf_counter()
        N_tot = len(flat_toks)
        st_snaps = {}
        staged = (N_tot > 1)
        if N_tot == 1:
            sl0 = slots[0]; sl0.copy_to_active()
            lg_all = m.step(flat_toks[0], full_logits=do_samp)[None, :]
            preds = None if do_samp else [m.greedy_token(lg_all[0])]
            cap_h = [m.cap_h1[0][None, :], m.cap_h1[1][None, :], m.cap_h1[2][None, :]]
            sl0.copy_from_active()
            sl0.pos = saves[0][0]
        else:
            lg_all = self._step_tokens_medium(tok_slots, flat_toks, tok_pos, any_sample=do_samp, capture_h=True, win_guard=max_seq_k - 1, st_snaps=st_snaps, stage_win=True)
            preds = None if do_samp else m.greedy_tokens_from_am(N_tot)
            cap_h = self.md_cap_h
        if _dsb_prof: _td3 = time.perf_counter()

        stop_ids = {m.tokenizer.eos_id, m.eot_id}
        out_accepted = []
        n_accs = []; pos0s = []
        if do_samp:
            # 1-exchange batched target top-256 + exact Leviathan p/q rejection sampling on Rank 0!
            max_t = max((float(t) for t in temps), default=1.0)
            delta_t = (14.0 * max(1.0, max_t)) if m.rank == 0 else 20.0
            tx_t = m._pack_topk_many(lg_all, N_tot, k_cap=256, delta=delta_t)
            if m.world > 1:
                rx_t = np.empty_like(tx_t)
                m.link.exchange_raw(memoryview(tx_t).cast("B"), memoryview(rx_t).cast("B"))
            else:
                rx_t = None
            n_acc_tx = bytearray(B)
            r0_acc_toks = [None] * B
            if m.rank == 0:
                for b in range(B):
                    o0, o1 = offsets[b]
                    rng_b = rngs[b] if (rngs is not None and b < len(rngs)) else None
                    acc_b, nxt_b = m.verify_sample_from_packed(
                        tx_t[o0:o1], (rx_t[o0:o1] if rx_t is not None else None),
                        all_drafts[b], temperature=float(temps[b]), top_p=float(top_ps[b]),
                        top_k=int(top_ks[b]), rng=rng_b, q_dists=all_q[b],
                    )
                    at = all_drafts[b][:acc_b] + [nxt_b]
                    na = acc_b + 1
                    for j_s in range(na):
                        if seqs[b][j_s] in stop_ids:
                            na = j_s + 1; at = at[:na]; break
                    r0_acc_toks[b] = at
                    n_acc_tx[b] = na
                    gates[b].update("ds", used_n[b], na)
            if m.world > 1:
                n_acc_rx = bytearray(B)
                m.link.exchange_raw(memoryview(n_acc_tx), memoryview(n_acc_rx))
                n_acc_use = n_acc_tx if m.rank == 0 else n_acc_rx
            else:
                n_acc_use = n_acc_tx
            for b, (sl, seq, (o0, o1), (p0, w_idx, st_bak, eng_len)) in enumerate(zip(slots, seqs, offsets, saves)):
                Lk = o1 - o0
                n_acc = int(n_acc_use[b])
                acc_toks = r0_acc_toks[b] if m.rank == 0 else [0] * n_acc
                if n_acc < Lk:
                    sl.engram.history = sl.engram.history[:eng_len + n_acc]
                    if ((p0 + n_acc) & 1) == 1:
                        even_ti = o0 + n_acc - 1
                        for L in sl.comp_kv_st:
                            if (even_ti, L) in st_snaps:
                                c_idx, snap_ti = st_snaps[(even_ti, L)]
                                sl.comp_kv_st[L][0] = self.md_st_kv[c_idx, snap_ti]
                                sl.comp_sc_st[L][0] = self.md_st_sc[c_idx, snap_ti]
                            else:
                                sl.comp_kv_st[L][:] = st_bak[L][0]
                                sl.comp_sc_st[L][:] = st_bak[L][1]
                sl.pos = p0 + n_acc
                sl.tokens.extend(seq[:n_acc])
                n_accs.append(n_acc); pos0s.append(p0)
                out_accepted.append(acc_toks)
            if staged:
                self._commit_win_kv_batch(slots, pos0s, n_accs, sync=False)
        else:
            for b, (sl, seq, (o0, o1), (p0, w_idx, st_bak, eng_len)) in enumerate(zip(slots, seqs, offsets, saves)):
                Lk = o1 - o0
                acc_toks = []
                n_acc = 0
                for j in range(Lk - 1):
                    t_pred = preds[o0 + j]
                    acc_toks.append(t_pred)
                    n_acc += 1
                    if t_pred != seq[j + 1]:
                        break
                else:
                    acc_toks.append(preds[o0 + Lk - 1])
                    n_acc = Lk

                if m.rank == 0:
                    gates[b].update(src[b], used_n[b], n_acc)

                # Truncate committed KV at EOS/EOT so RadixPrefixCache never stores post-EOS tokens.
                for j_s in range(n_acc):
                    if seq[j_s] in stop_ids:
                        n_acc = j_s + 1
                        acc_toks = acc_toks[:n_acc]
                        break

                if n_acc < Lk:
                    sl.engram.history = sl.engram.history[:eng_len + n_acc]
                    if ((p0 + n_acc) & 1) == 1:
                        even_ti = o0 + n_acc - 1
                        for L in sl.comp_kv_st:
                            if (even_ti, L) in st_snaps:
                                c_idx, snap_ti = st_snaps[(even_ti, L)]
                                sl.comp_kv_st[L][0] = self.md_st_kv[c_idx, snap_ti]
                                sl.comp_sc_st[L][0] = self.md_st_sc[c_idx, snap_ti]
                            else:
                                sl.comp_kv_st[L][:] = st_bak[L][0]
                                sl.comp_sc_st[L][:] = st_bak[L][1]

                sl.pos = p0 + n_acc
                sl.tokens.extend(seq[:n_acc])
                n_accs.append(n_acc); pos0s.append(p0)
                out_accepted.append(acc_toks)
            if staged:
                self._commit_win_kv_batch(slots, pos0s, n_accs, sync=False)

        if _dsb_prof: _td4 = time.perf_counter()
        if B == 1 and n_accs[0] <= 6:
            sl0 = slots[0]
            for s_i, blk in enumerate(ds.blocks): blk["win_kv"][:] = sl0.ds_win_kv[s_i]
            if n_accs[0] == 1:
                ds.feed_main(cap_h[0][0], cap_h[1][0], cap_h[2][0], pos0s[0])
            else:
                ds.feed_main_k(cap_h[0][:n_accs[0]], cap_h[1][:n_accs[0]], cap_h[2][:n_accs[0]], n_accs[0], pos0s[0])
            for s_i, blk in enumerate(ds.blocks): sl0.ds_win_kv[s_i][:] = blk["win_kv"]
        else:
            ds.feed_main_batch(slots, cap_h, offsets, n_accs, pos0s)
        if _dsb_prof:
            _td5 = time.perf_counter()
            print(f"DSB_PROF(B={B:2d}, dk={dk}, N={N_tot:2d}, acc={sum(n_accs):2d}/{N_tot:2d}, samp={int(do_samp)}): "
                  f"draft={(_td1-_td0)*1e3:.1f} save={(_td2-_td1)*1e3:.1f} ver={(_td3-_td2)*1e3:.1f} "
                  f"commit={(_td4-_td3)*1e3:.1f} feed={(_td5-_td4)*1e3:.1f} | tot={(_td5-_td0)*1e3:.1f}ms",
                  file=sys.stderr, flush=True)
        return out_accepted

    def _ensure_large(self):
        """Lazily allocate WMMA-batched buffers for B=7..64 simultaneous conversations (~68 MB total)."""
        if self._lg_ready:
            return
        m = self.m; g = self.g; hp = m.hp
        B64, B128 = 128, 128
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]

        self.lg_h0 = g.alloc((B128, hc, dim), np.float32, MEM_CACHED)
        self.lg_h1 = g.alloc((B128, hc, dim), np.float32, MEM_CACHED)
        self.lg_pre0 = g.alloc((B128, hc), np.float32, MEM_CACHED)
        self.lg_pre1 = g.alloc((B128, hc), np.float32, MEM_CACHED)
        self.lg_post = g.alloc((B128, hc), np.float32, MEM_CACHED)
        self.lg_comb = g.alloc((B128, hc, hc), np.float32, MEM_CACHED)
        self.lg_rsq = g.alloc(B128, np.float32, MEM_CACHED)
        self.lg_hc_part = g.alloc((B64, 24, 8), np.float32, MEM_CACHED)

        self.lg_x = g.alloc((B128, dim), np.float32, MEM_CACHED)
        self.lg_xn = g.alloc((B128, dim), np.float32, MEM_CACHED)
        self.lg_xbf = g.alloc(B128 * max(hc * dim, 6144, lnh * hd), np.uint16, MEM_CACHED)
        self.lg_qr = g.alloc((B64, ql), np.float32, MEM_CACHED)
        self.lg_qrn = g.alloc((B64, ql), np.float32, MEM_CACHED)
        self.lg_kv = g.alloc((B64, hd), np.float32, MEM_CACHED)
        self.lg_kvn = g.alloc((B64, hd), np.float32, MEM_CACHED)
        self.lg_q = g.alloc((B64, lnh, hd), np.float32, MEM_CACHED)
        self.lg_ao = g.alloc((B64, lnh, hd), np.float32, MEM_CACHED)
        self.lg_ao_bf = g.alloc((B128, lnh * hd), np.uint16, MEM_CACHED)
        self.lg_woa = g.alloc((B128, log_, ol), np.float32, MEM_CACHED)
        self.lg_sub = g.alloc((B128, dim), np.float32, MEM_CACHED)
        self.lg_tx_bf = g.alloc((B64, dim), np.uint16, MEM_CACHED)
        self.lg_rx_bf = g.alloc((B64, dim), np.uint16, MEM_CACHED)
        self._lg_tx_mv = memoryview(self.lg_tx_bf).cast("B")
        self._lg_rx_mv = memoryview(self.lg_rx_bf).cast("B")

        # Shared expert & router
        self.lg_gate = g.alloc((B128, hp["n_routed"]), np.float32, MEM_CACHED)
        self.lg_sh1 = g.alloc((B64, m.local_inter), np.float32, MEM_CACHED)
        self.lg_sh3 = g.alloc((B64, m.local_inter), np.float32, MEM_CACHED)
        self.lg_sha = g.alloc((B64, m.local_inter), np.float32, MEM_CACHED)

        # Batched MoE (up to 64 * 6 = 384 token-expert slots!)
        MS = B64 * hp["n_act"]
        self.lg_gidx = g.alloc(MS, np.uint32, MEM_CACHED)
        self.lg_ex_bf = g.alloc((MS, dim), np.uint16, MEM_CACHED)
        self.lg_eh1 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.lg_eh3 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.lg_eha = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.lg_eha_bf = g.alloc((MS, inter), np.uint16, MEM_CACHED)
        self.lg_eo = g.alloc((MS, dim), np.float32, MEM_CACHED)
        self.lg_tok_map = g.alloc((B64, 8), np.uint32, MEM_CACHED)
        self.lg_tok_w = g.alloc((B64, 8), np.float32, MEM_CACHED)
        self.lg_tok_cnt = g.alloc(B64, np.uint32, MEM_CACHED)
        # 1-token multi-expert pointer tables (up to 384!)
        self.lg_me_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.lg_me_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.lg_me_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.lg_me_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.lg_me_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.lg_me_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.lg_me_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.lg_me_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.lg_wm_a = g.alloc(768, np.uint64, MEM_CACHED)
        self.lg_wm_w = g.alloc(768, np.uint64, MEM_CACHED)
        self.lg_wm_s = g.alloc(768, np.uint64, MEM_CACHED)
        self.lg_wm_c = g.alloc(768, np.uint64, MEM_CACHED)
        self.lg_wm_m = g.alloc(768, np.uint32, MEM_CACHED)
        self.lg_wm_a2 = g.alloc(384, np.uint64, MEM_CACHED)
        self.lg_wm_w2 = g.alloc(384, np.uint64, MEM_CACHED)
        self.lg_wm_s2 = g.alloc(384, np.uint64, MEM_CACHED)
        self.lg_wm_c2 = g.alloc(384, np.uint64, MEM_CACHED)
        self.lg_wm_m2 = g.alloc(384, np.uint32, MEM_CACHED)

        # Engram GPU buffers
        self.lg_eng_ew = g.alloc((B64, 6144), np.uint8, MEM_CACHED)
        self.lg_eng_es = g.alloc((B64, 192), np.uint8, MEM_CACHED)
        self.lg_eng_kv = g.alloc((B64, (hc + 1) * dim), np.float32, MEM_CACHED)
        self.lg_eng_full = g.alloc((B64, (hc + 1) * dim), np.float32, MEM_CACHED)
        self.lg_eng_qk = {}
        for L_i, d_i in enumerate(m.layers):
            if d_i["has_engram"]:
                qb = g.alloc((hc, dim), np.float32, MEM_CACHED); qb[:] = d_i["eng_qk"]
                self.lg_eng_qk[L_i] = qb

        # Padded idx_wproj (32 -> 128 rows) + Compressor/Indexer scratch
        self.lg_wproj_bf = {}
        for L_i, d_i in enumerate(m.layers):
            if d_i["has_idx"]:
                wp = g.alloc((128, dim), np.uint16, MEM_CACHED)
                wp[:inh] = d_i["idx_wproj"]
                self.lg_wproj_bf[L_i] = wp
        self.lg_ckv = g.alloc((B128, hd), np.float32, MEM_CACHED)
        self.lg_csc = g.alloc((B128, hd), np.float32, MEM_CACHED)
        self.lg_iq = g.alloc((B64, inh, ihd), np.float32, MEM_CACHED)
        self.lg_iw128 = g.alloc((B128, 128), np.float32, MEM_CACHED)
        self.lg_iw = g.alloc((B64, inh), np.float32, MEM_CACHED)

        # Full BF16 WMMA lm_head output (B128 x local_vocab = 32 MB) -> 1 dispatch for ALL 64 conversations (~5 ms!)
        self.lg_logits = g.alloc((B128, m.local_vocab), np.float32, MEM_CACHED)
        self.lg_cap_h = [g.alloc((B128, dim), np.float32, MEM_CACHED) for _ in range(3)]
        self._lg_ar = np.arange(hp["window"] + hp["index_topk"] + 16, dtype=np.int32)
        self._lg_ready = True

    def _lg_fp8(self, wb_tup, x_f32, y_f32, M_pad=64, convert_x=True):
        w, N, K = wb_tup; g = self.g
        if convert_x:
            g.launch("k_f32_to_bf16", ((M_pad * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.lg_xbf, M_pad * K])
            g.barrier()
        g.launch("k_wmma_fp8_v2", ((N + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.lg_xbf, w, y_f32, M_pad, N, K])
        g.barrier()

    def _lg_hc_mix(self, h_buf, hc_fn, sc_buf, base_buf, pre_in, pre_out, x_out, B):
        g = self.g; hp = self.m.hp; dim, hc = hp["dim"], hp["hc"]; hc_dim = hc * dim
        # Chunked Split-K k_f32_gemv_sk8_t{c} (192 WGs saturating all 40 CUs -> ~4 ms vs 37.7 ms for 1-WG WMMA!)
        for c0 in range(0, B, 6):
            ck = min(6, B - c0)
            g.launch(f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1), [hc_fn, h_buf[c0:], self.lg_hc_part[c0:], 24, hc_dim])
        g.launch("k_vec_ss_batch", (B, 1, 1), (256, 1, 1), [h_buf, self.lg_rsq, hc_dim, _fbits(hp["norm_eps"])])
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, B, 1), (256, 1, 1), [h_buf, pre_in, x_out, dim])
        g.barrier()
        g.launch("k_hc_sinkhorn_sk8", (B, 1, 1), (32, 1, 1),
                 [self.lg_hc_part, self.lg_rsq, sc_buf, base_buf, pre_out, self.lg_post, self.lg_comb, _fbits(hp["hc_eps"])])
        g.barrier()

    def _lg_allreduce(self, f32_buf, B, dim):
        m = self.m
        if m.world == 1:
            return
        g = self.g; n = B * dim
        g.launch("k_f32_to_bf16", ((n + 511) // 512, 1, 1), (256, 1, 1), [f32_buf, self.lg_tx_bf, n])
        g.finish()
        nb = n * 2
        m.link.exchange_bytes(self._lg_tx_mv[:nb], self._lg_rx_mv[:nb], tag=680)
        a, b = (self.lg_tx_bf, self.lg_rx_bf) if m.rank == 0 else (self.lg_rx_bf, self.lg_tx_bf)
        g.launch("k_bf16_add_f32", ((n + 511) // 512, 1, 1), (256, 1, 1), [a, b, f32_buf, n])
        g.barrier()

    def _step_batch_large(self, slots, token_ids, any_sample=False):
        """WMMA-Batched continuous batching for B=7..64 simultaneous conversations (1M-token FP4 KV per slot!)."""
        self._ensure_large()
        m = self.m; g = self.g; hp = m.hp
        B = len(slots)
        assert 7 <= B <= 128
        M_pad = 64 if B <= 64 else 128
        gy64 = (M_pad + 63) // 64
        for sl in slots:
            if sl.pos >= sl.cap_seq - 64: sl.ensure_capacity(sl.pos + 64)
        pos_list = [sl.pos for sl in slots]
        self.pos_arr[:B] = pos_list
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]
        win = hp["window"]; n_act = hp["n_act"]
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"]); attn_scale = _fbits(hd ** -0.5)

        eng_all = [sl.engram.step(tid) for sl, tid in zip(slots, token_ids)]
        emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
        self.lg_h0[:B] = emb[:, None, :]
        if B < 128: self.lg_h0[B:128] = 0.0
        self.lg_pre0[:B] = 0.0; self.lg_pre0[:B, 0] = 1.0

        fast_ctx = all(p < hp["index_topk"] for p in pos_list)
        ar = self._lg_ar
        shared_comp_L = None
        shared_topk = [np.empty(0, np.int32) for _ in range(B)]
        shared_cand = [None] * B
        idx_stride = self.vf.idx_stride

        for L, d in enumerate(m.layers):
            if L in (37, 38, 39) and m.dspark is not None and m.dspark.loaded:
                g.launch("k_hc_mean", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.lg_h0, self.lg_cap_h[L - 37], dim])
            # 0. 100% GPU Engram (L=1, 14)
            if d["has_engram"]:
                hids_all = np.stack([eng_all[b][d["eng_idx"]] for b in range(B)], axis=0)
                rows_all = m._engram_fetch_rows(d, hids_all, tag=8800 + L)
                es_all = d["eng_es"][hids_all]
                self.lg_eng_ew[:B] = rows_all.reshape(B, 6144)
                self.lg_eng_es[:B] = es_all.reshape(B, 192)
                if B < M_pad: self.lg_xbf[B * 6144:M_pad * 6144] = 0
                w_e, r_e, k_e = d["eng_wkv"]
                g.launch("k_engram_deq_bf16", (192, B, 1), (32, 1, 1), [self.lg_eng_ew, self.lg_eng_es, self.lg_xbf, B])
                g.barrier()
                g.launch("k_wmma_fp8_v2", ((r_e + 127) // 128, gy64, 1), (256, 1, 1), [self.lg_xbf, w_e, self.lg_eng_kv, M_pad, r_e, k_e])
                g.finish()
                if m.world == 1:
                    kv_e = self.lg_eng_kv
                else:
                    loc = self.lg_eng_kv.reshape(-1)[:B * r_e].reshape(B, r_e)
                    ex_n = m.eng_ex_n
                    tx_u16 = np.zeros((B, ex_n), dtype=np.uint16)
                    tx_u16[:, :r_e] = (loc.view(np.uint32) >> 16).astype(np.uint16)
                    rx_u16 = np.empty((B, ex_n), dtype=np.uint16)
                    m.link.exchange_bytes(memoryview(tx_u16).cast("B"), memoryview(rx_u16).cast("B"), tag=380 + L)
                    rx_f = (rx_u16.astype(np.uint32) << 16).view(np.float32)
                    loc_f = (tx_u16[:, :r_e].astype(np.uint32) << 16).view(np.float32)
                    if m.rank == 0:
                        self.lg_eng_full[:B, :ex_n] = loc_f; self.lg_eng_full[:B, ex_n:] = rx_f[:, :((hc + 1) * dim - ex_n)]
                    else:
                        self.lg_eng_full[:B, :ex_n] = rx_f[:, :ex_n]; self.lg_eng_full[:B, ex_n:] = loc_f
                    kv_e = self.lg_eng_full
                g.launch("k_engram_gate_batch", (hc, B, 1), (256, 1, 1),
                         [self.lg_h0, kv_e, self.lg_eng_qk[L], hc, dim, eps_bits, _fbits(dim ** -0.5)])
                g.barrier()

            # 1. HC mix(attn) + attn_norm + QKV projections (1 weight read for ALL B<=64 conversations!)
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            self.kv0_ptrs[:B] = [sl.win_kv[L].ctypes.data for sl in slots]
            self._lg_hc_mix(self.lg_h0, d["hc_attn_fn"], d["hc_attn_scale"], d["hc_attn_base"], self.lg_pre0, self.lg_pre1, self.lg_x, B)
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.lg_x, d["attn_norm"], self.lg_xn, dim, eps_bits])
            g.barrier()
            self._lg_fp8(d["wq_a"], self.lg_xn, self.lg_qr, M_pad, convert_x=True)
            self._lg_fp8(d["wkv"], self.lg_xn, self.lg_kv, M_pad, convert_x=False)
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.lg_qr, d["q_norm"], self.lg_qrn, ql, eps_bits])
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.lg_kv, d["kv_norm"], self.lg_kvn, hd, eps_bits])
            g.barrier()
            self._lg_fp8(d["wq_b"], self.lg_qrn, self.lg_q, M_pad, convert_x=True)
            g.launch("k_rope_multi", (1, B, 1), (32, 1, 1), [self.lg_kvn, ct, st, 1, hd, hp["rope_dim"], self.pos_arr, 0])
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [self.lg_q, ct, st, lnh, hd, hp["rope_dim"], self.pos_arr, 0])
            g.barrier()
            g.launch("k_copy_slot_multi", (2, B, 1), (256, 1, 1), [self.lg_kvn, self.kv0_ptrs, self.pos_arr, win - 1, hd])

            # Batched Compressor (1 WMMA GEMM for all B conversations!)
            if d["has_comp"]:
                shared_comp_L = L
                g.launch("k_f32_to_bf16", ((128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.lg_xn, self.lg_xbf, 128 * dim])
                g.barrier()
                g.launch("k_wmma_bf16_gemm", (hd // 128, 1, 1), (256, 1, 1), [self.lg_xbf, d["comp_wkv"], self.lg_ckv, 128, hd, dim])
                if ratio > 1:
                    g.launch("k_wmma_bf16_gemm", (hd // 128, 1, 1), (256, 1, 1), [self.lg_xbf, d["comp_wgate"], self.lg_csc, 128, hd, dim])
                g.barrier()
                for b, sl in enumerate(slots):
                    p_i = pos_list[b]
                    latent_ready = False
                    if ratio == 1:
                        m._rmsnorm(self.lg_ckv[b], d["comp_norm"], m.s_clat, hd); latent_ready = True
                    else:
                        if p_i % ratio == 0:
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.lg_ckv[b], sl.comp_kv_st[L], 0, hd])
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.lg_csc[b], sl.comp_sc_st[L], 0, hd]); g.barrier()
                        else:
                            g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1), [sl.comp_kv_st[L], sl.comp_sc_st[L], self.lg_ckv[b], self.lg_csc[b], m.s_ckv, hd]); g.barrier()
                            m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                    if latent_ready:
                        g.barrier()
                        m._bf16(d["idx_wk"], m.s_clat, m.s_ik, ihd, hd); g.barrier()
                        m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                        m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, ihd)
                        g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, sl.comp_kv[L], p_i // ratio]); g.barrier()
                        m._rope(m.s_ikn, 1, ihd, p_i + 1 - ratio, True, 0); g.barrier()
                        g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, sl.idx_k[L], sl.idx_ks[L], p_i // ratio]); g.barrier()

            # Batched Split-Batch WMMA MXFP4 Indexer (1 batched Q+W GEMM, 54%/46% split across 2 boxes!)
            if d["has_idx"] and not fast_ctx:
                self._lg_fp8(d["idx_wq_b"], self.lg_qrn, self.lg_iq[:M_pad].reshape(M_pad, inh * ihd), M_pad, convert_x=True)
                g.launch("k_f32_to_bf16", ((128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.lg_xn, self.lg_xbf, 128 * dim])
                g.barrier()
                g.launch("k_wmma_bf16_gemm", (1, 1, 1), (256, 1, 1), [self.lg_xbf, self.lg_wproj_bf[L], self.lg_iw128, 128, 128, dim])
                g.barrier()
                g.launch("k_copy_slice2d", (1, B, 1), (256, 1, 1), [self.lg_iw128, self.lg_iw, 128, inh, 0, 0, inh])
                g.launch("k_rope_multi", (inh, B, 1), (32, 1, 1), [self.lg_iq, m.rope_cmp[0], m.rope_cmp[1], inh, ihd, hp["rope_dim"], self.pos_arr, 0])
                g.barrier()
                if m.world == 2:
                    b_split = B // 2
                    my_bs = range(0, b_split) if m.rank == 0 else range(b_split, B)
                    peer_bs = range(b_split, B) if m.rank == 0 else range(0, b_split)
                    tk_cap = hp["index_topk"]; bs_c = hp["cand_block_size"]; tb_cap = hp["cand_topk_blocks"]
                    b_max = max(b_split, B - b_split); is_csrc = (L == hp["cand_src"])
                    row_w = 1 + tk_cap + (1 + tb_cap if is_csrc else 0)
                    tx_b = np.full((b_max, row_w), -1, dtype=np.int32)
                    for il, b in enumerate(my_bs):
                        sl = slots[b]; p_i = pos_list[b]; cl = (p_i + 1) // ratio if use_cmp else 0
                        if cl == 0:
                            shared_topk[b] = np.empty(0, np.int32); tx_b[il, 0] = 0
                        elif cl <= tk_cap and (not is_csrc or (cl + bs_c - 1) // bs_c <= tb_cap):
                            sel = ar[:cl]; shared_topk[b] = sel + win; tx_b[il, 0] = cl; tx_b[il, 1:1 + cl] = sel
                            if is_csrc: shared_cand[b] = None; tx_b[il, 1 + tk_cap] = 0
                        else:
                            sel, shared_cand[b] = m.gpu_indexer_topk(L, self.lg_iq[b], self.lg_iw[b], sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], cl, shared_cand[b], split_dist=False)
                            shared_topk[b] = sel + win; tx_b[il, 0] = len(sel); tx_b[il, 1:1 + len(sel)] = sel
                            if is_csrc:
                                if shared_cand[b] is not None:
                                    bids = np.unique(shared_cand[b] // bs_c)
                                    tx_b[il, 1 + tk_cap] = len(bids); tx_b[il, 2 + tk_cap:2 + tk_cap + len(bids)] = bids
                                else:
                                    tx_b[il, 1 + tk_cap] = 0
                    rx_b = np.empty_like(tx_b)
                    m.link.exchange_bytes(memoryview(tx_b).cast("B"), memoryview(rx_b).cast("B"), tag=940 + L)
                    for il, b in enumerate(peer_bs):
                        nt = int(rx_b[il, 0])
                        shared_topk[b] = (rx_b[il, 1:1 + nt].copy() + win) if nt > 0 else np.empty(0, np.int32)
                        if is_csrc:
                            nb_r = int(rx_b[il, 1 + tk_cap])
                            if nb_r > 0:
                                bids = rx_b[il, 2 + tk_cap:2 + tk_cap + nb_r]; cl_p = (pos_list[b] + 1) // ratio
                                cids = (bids[:, None].astype(np.int32) * bs_c + np.arange(bs_c, dtype=np.int32)[None, :]).reshape(-1)
                                shared_cand[b] = cids[cids < cl_p]
                            else:
                                shared_cand[b] = None
                else:
                    for b, sl in enumerate(slots):
                        p_i = pos_list[b]; cl = (p_i + 1) // ratio if use_cmp else 0
                        if cl == 0: shared_topk[b] = np.empty(0, np.int32)
                        else:
                            sel, shared_cand[b] = m.gpu_indexer_topk(L, self.lg_iq[b], self.lg_iw[b], sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], cl, shared_cand[b], split_dist=False)
                            shared_topk[b] = sel + win

            # WMMA MQA 2-KV Multi-Conversation Attention (Grid = (2, B, 1) -> 128 WGs at B=64!)
            g.barrier()
            self.kv1_ptrs[:B] = [sl.comp_kv[shared_comp_L].ctypes.data for sl in slots] if (use_cmp and shared_comp_L is not None) else self.kv0_ptrs[:B]
            for b in range(B):
                p_i = pos_list[b]; nw = min(p_i + 1, win)
                self.idxs[b, :nw] = m.s_win_idxs[:nw]
                if use_cmp:
                    if fast_ctx:
                        cl = (p_i + 1) // ratio
                        if cl > 0: self.idxs[b, nw:nw + cl] = ar[win:win + cl]
                        self.n_idxs[b] = nw + cl
                    else:
                        tk = shared_topk[b]; ntk = len(tk)
                        if ntk > 0: self.idxs[b, nw:nw + ntk] = tk
                        self.n_idxs[b] = nw + ntk
                else:
                    self.n_idxs[b] = nw
            g.launch("k_wmma_mqa_2kv_multi", (lnh // 16, B, 1), (128, 1, 1),
                     [self.lg_q, self.kv0_ptrs, self.kv1_ptrs, d["attn_sink"], self.idxs, self.n_idxs, self.lg_ao, lnh, idx_stride, win, attn_scale])
            g.barrier()
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [self.lg_ao, ct, st, lnh, hd, hp["rope_dim"], self.pos_arr, 1])
            g.barrier()
            # wo_a (grouped WMMA) + wo_b (WMMA 64) + AR1!
            g.launch("k_f32_to_bf16", ((M_pad * lnh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.lg_ao, self.lg_ao_bf, M_pad * lnh * hd])
            g.barrier()
            g.launch("k_wmma_fp8_v2_grp4", (ol // 128, gy64, log_), (256, 1, 1), [self.lg_ao_bf, d["wo_a"][0], self.lg_woa, M_pad, log_])
            g.barrier()
            self._lg_fp8(d["wo_b"], self.lg_woa, self.lg_sub, M_pad, convert_x=True)
            self._lg_allreduce(self.lg_sub, B, dim)

            # 2. HC post(attn) + HC mix(ffn) + ffn_norm + gate + Shared Expert!
            g.launch("k_hc_batch_post", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.lg_sub, self.lg_h0, self.lg_post, self.lg_comb, self.lg_h1, dim])
            g.barrier()
            self._lg_hc_mix(self.lg_h1, d["hc_ffn_fn"], d["hc_ffn_scale"], d["hc_ffn_base"], self.lg_pre1, self.lg_pre0, self.lg_x, B)
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.lg_x, d["ffn_norm"], self.lg_xn, dim, eps_bits])
            g.barrier()
            g.launch("k_f32_to_bf16", ((128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.lg_xn, self.lg_xbf, 128 * dim])
            g.barrier()
            g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, 1, 1), (256, 1, 1), [self.lg_xbf, d["gate_w"], self.lg_gate, 128, hp["n_routed"], dim])
            w1, n1, k1 = d["sh_w1"]; w3, n3, k3 = d["sh_w3"]
            g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, gy64, 1), (256, 1, 1), [self.lg_xbf, w1, self.lg_sh1, M_pad, n1, k1])
            g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, gy64, 1), (256, 1, 1), [self.lg_xbf, w3, self.lg_sh3, M_pad, n3, k3])
            g.barrier()
            g.launch("k_swiglu", ((M_pad * m.local_inter + 255) // 256, 1, 1), (256, 1, 1), [self.lg_sh1, self.lg_sh3, self.lg_sha, M_pad * m.local_inter, lim_bits, _fbits(1.0)])
            g.barrier()
            self._lg_fp8(d["sh_w2"], self.lg_sha, self.lg_sub, M_pad, convert_x=True)
            g.finish()

            # 3. 54%/46% Token-Weighted Balanced Batched MoE across ALL B conversations!
            gl = self.lg_gate[:B]
            sp_g = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
            sc_g = np.sqrt(sp_g)
            top_e = np.argpartition(-(sc_g + d["gate_b"][None, :]), n_act - 1, axis=-1)[:, :n_act]
            tw = np.take_along_axis(sc_g, top_e, axis=-1)
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]

            flat_t = np.repeat(np.arange(B, dtype=np.int32), n_act)
            flat_e = top_e.reshape(-1).astype(np.int32)
            flat_w = tw.reshape(-1).astype(np.float32)

            if m.world == 1:
                le, lt, lw = flat_e, flat_t, flat_w
            else:
                ho_L = m.hot_owner[L]
                owners = ho_L[flat_e]
                owners = np.where(owners >= 0, owners, flat_e & 1)
                mask = owners == m.rank
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]

            if len(le):
                order = np.argsort(le, kind="stable"); le, lt, lw = le[order], lt[order], lw[order]
                uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
                n_all = len(lt)
                slots_e = m._fetch_experts_parallel(L, uniq_e.tolist())
                # Build vectorized token reduction map!
                ord_t = np.argsort(lt, kind="stable"); lt_s = lt[ord_t]
                t_cnt = np.bincount(lt_s, minlength=B).astype(np.uint32)
                t_cnt_i = t_cnt.astype(np.int64)
                pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                t_map = np.zeros((B, 8), dtype=np.uint32); t_w = np.zeros((B, 8), dtype=np.float32)
                t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32); t_w[lt_s, pos_in_tok] = lw[ord_t]
                self.lg_tok_cnt[:B] = t_cnt; self.lg_tok_map[:B] = t_map; self.lg_tok_w[:B] = t_w

                # Separate cnt==1 (1-dispatch k_mxfp4_w1w3_me!), cnt in 2..4 (k_p8_t2..4!), cnt>=5 (WMMA 32x128 / 64x64!)
                lt_list = lt.tolist()
                has_wmma = any(c >= 5 for c in counts.tolist())
                if has_wmma:
                    self.lg_gidx[:n_all] = lt
                    g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.lg_xn, self.lg_gidx, self.lg_ex_bf, dim])
                    g.barrier()

                xn_b = self.lg_xn.ctypes.data; ex_b = self.lg_ex_bf.ctypes.data
                e1_b = self.lg_eh1.ctypes.data; e3_b = self.lg_eh3.ctypes.data
                ea_b = self.lg_eha.ctypes.data; eab_b = self.lg_eha_bf.ctypes.data; eo_b = self.lg_eo.ctypes.data
                w_l = []; s_l = []; x_l = []; y_l = []; w2_l = []; s2_l = []; x2_l = []; y2_l = []
                wa_l = []; ww_l = []; ws_l = []; wc_l = []; wm_l = []
                wa2_l = []; ww2_l = []; ws2_l = []; wc2_l = []; wm2_l = []
                p8_jobs = []; wm_big = []
                for sl_e, s0, cnt in zip(slots_e, starts.tolist(), counts.tolist()):
                    if cnt == 1:
                        w_l += [sl_e[6], sl_e[8]]; s_l += [sl_e[7], sl_e[9]]
                        xt = xn_b + lt_list[s0] * dim * 4
                        x_l += [xt, xt]; y_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]
                        w2_l.append(sl_e[10]); s2_l.append(sl_e[11])
                        x2_l.append(ea_b + s0 * inter * 4); y2_l.append(eo_b + s0 * dim * 4)
                    elif cnt <= 4:
                        p8_jobs.append((sl_e, s0, cnt))
                    elif cnt <= 64:
                        xp = ex_b + s0 * dim * 2
                        wa_l += [xp, xp]; ww_l += [sl_e[6], sl_e[8]]; ws_l += [sl_e[7], sl_e[9]]
                        wc_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]; wm_l += [cnt, cnt]
                        wa2_l.append(eab_b + s0 * inter * 2); ww2_l.append(sl_e[10]); ws2_l.append(sl_e[11])
                        wc2_l.append(eo_b + s0 * dim * 4); wm2_l.append(cnt)
                    else:
                        wm_big.append((sl_e, s0, cnt))
                n1 = len(w2_l); nw = len(wa2_l)
                if n1:
                    self.lg_me_w[:2 * n1] = w_l; self.lg_me_s[:2 * n1] = s_l
                    self.lg_me_x[:2 * n1] = x_l; self.lg_me_y[:2 * n1] = y_l
                    self.lg_me_w2[:n1] = w2_l; self.lg_me_s2[:n1] = s2_l
                    self.lg_me_x2[:n1] = x2_l; self.lg_me_y2[:n1] = y2_l
                    g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                             [self.lg_me_w, self.lg_me_s, self.lg_me_x, self.lg_me_y, inter, dim])
                if nw:
                    self.lg_wm_a[:2 * nw] = wa_l; self.lg_wm_w[:2 * nw] = ww_l; self.lg_wm_s[:2 * nw] = ws_l
                    self.lg_wm_c[:2 * nw] = wc_l; self.lg_wm_m[:2 * nw] = wm_l
                    self.lg_wm_a2[:nw] = wa2_l; self.lg_wm_w2[:nw] = ww2_l; self.lg_wm_s2[:nw] = ws2_l
                    self.lg_wm_c2[:nw] = wc2_l; self.lg_wm_m2[:nw] = wm2_l
                    g.launch("k_wmma_mxfp4_v2_me", ((inter + 127) // 128, 1, 2 * nw), (256, 1, 1),
                             [self.lg_wm_a, self.lg_wm_w, self.lg_wm_s, self.lg_wm_c, self.lg_wm_m, inter, dim])
                for sl_e, s0, cnt in p8_jobs:
                    t_c = lt_list[s0:s0 + cnt]
                    g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl_e[0], sl_e[1], xn_b, e1_b + s0 * inter * 4, dim, inter, inter] + t_c)
                    g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl_e[2], sl_e[3], xn_b, e3_b + s0 * inter * 4, dim, inter, inter] + t_c)
                for sl_e, s0, cnt in wm_big:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[0], sl_e[1], e1_b + s0 * inter * 4, cnt, inter, dim])
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[2], sl_e[3], e3_b + s0 * inter * 4, cnt, inter, dim])
                g.barrier()
                g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1), [self.lg_eh1, self.lg_eh3, self.lg_eha, n_all * inter, lim_bits, _fbits(1.0)])
                g.barrier()
                if has_wmma:
                    g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.lg_eha, self.lg_eha_bf, n_all * inter])
                    g.barrier()
                if n1:
                    g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                             [self.lg_me_w2, self.lg_me_s2, self.lg_me_x2, self.lg_me_y2, dim, inter])
                if nw:
                    g.launch("k_wmma_mxfp4_v2_me", ((dim + 127) // 128, 1, nw), (256, 1, 1),
                             [self.lg_wm_a2, self.lg_wm_w2, self.lg_wm_s2, self.lg_wm_c2, self.lg_wm_m2, dim, inter])
                for sl_e, s0, cnt in p8_jobs:
                    g.launch(f"k_p8_2304_t{cnt}", ((dim + 31) // 32, 1, 1), (128, 1, 1), [sl_e[4], sl_e[5], ea_b + s0 * inter * 4, eo_b + s0 * dim * 4, inter, dim, dim] + list(range(cnt)))
                for sl_e, s0, cnt in wm_big:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((dim + 127) // 128, gy, 1), (256, 1, 1), [eab_b + s0 * inter * 2, sl_e[4], sl_e[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                g.barrier()
                g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.lg_sub, self.lg_eo, self.lg_tok_map, self.lg_tok_w, self.lg_tok_cnt, dim])
                g.barrier()

            self._lg_allreduce(self.lg_sub, B, dim)
            g.launch("k_hc_batch_post", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.lg_sub, self.lg_h1, self.lg_post, self.lg_comb, self.lg_h0, dim])
            g.barrier()

        # 4. 1-Dispatch Full-BF16 WMMA lm_head for ALL B<=64 conversations (~5 ms total = 0.08 ms/tok @ B=64!)
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.lg_h0, self.lg_pre0, self.lg_x, dim])
        g.barrier()
        g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.lg_x, m.final_norm, self.lg_xn, dim, eps_bits])
        g.barrier()
        g.launch("k_f32_to_bf16", ((128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.lg_xn, self.lg_xbf, 128 * dim])
        g.barrier()
        g.launch("k_wmma_bf16_gemm", ((m.local_vocab + 127) // 128, 1, 1), (256, 1, 1), [self.lg_xbf, m.head_w, self.lg_logits, 128, m.local_vocab, dim])
        g.barrier()
        g.launch("k_argmax_batch", (B, 1, 1), (256, 1, 1), [self.lg_logits, m.s_am_id, m.s_am_val, m.local_vocab])
        g.finish()

        for sl, tid in zip(slots, token_ids):
            sl.pos += 1
            sl.tokens.append(tid)
        if m.dspark is not None and m.dspark.loaded and all(sl.ds_win_kv for sl in slots):
            for c0 in range(0, B, 64):
                c1 = min(c0 + 64, B)
                m.dspark.feed_main_batch(slots[c0:c1], self.lg_cap_h, [(i, i + 1) for i in range(c0, c1)], [1] * (c1 - c0), pos_list[c0:c1])
        return self.lg_logits[:B]

    def prefill_pack_medium(self, slots, seqs, pos0s, finals=None, any_sample=False, use_ds=False, need_head=True, reqs=None, rngs=None):
        """Chunk-packed multi-request prefill (total tokens N <= 64) in ONE _step_tokens_medium pass!
        `finals[j]`: 1 if seqs[j] ends prompt j (returns first_tok for those slices only). 100% bit-exact!"""
        m = self.m; hp = m.hp; win = hp["window"]
        M = len(slots)
        if finals is None:
            finals = [1] * M
        tok_slots = []; flat_toks = []; tok_pos = []; offsets = []
        cur = 0
        for sl, seq, p0 in zip(slots, seqs, pos0s):
            Lk = len(seq)
            sl.pos = p0
            offsets.append((cur, cur + Lk))
            for j, tid in enumerate(seq):
                tok_slots.append(sl); flat_toks.append(tid); tok_pos.append(p0 + j)
            cur += Lk
        N = len(flat_toks)
        assert 2 <= N <= 64
        lg_all = self._step_tokens_medium(tok_slots, flat_toks, tok_pos, any_sample=(any_sample and need_head), capture_h=use_ds, stage_win=True)
        n_accs = [len(seq) for seq in seqs]
        do_ds = bool(use_ds and m.dspark is not None and m.dspark.loaded and all(sl.ds_win_kv for sl in slots))
        self._commit_win_kv_batch(slots, pos0s, n_accs, sync=(not do_ds))
        for sl, seq, p0 in zip(slots, seqs, pos0s):
            sl.pos = p0 + len(seq)
            sl.tokens.extend(seq)
        if do_ds:
            m.dspark.feed_main_batch(slots, self.md_cap_h, offsets, n_accs, pos0s)
        fin_idxs = [j for j, f in enumerate(finals) if f]
        if not fin_idxs or not need_head:
            return {}
        if not any_sample:
            preds = m.greedy_tokens_from_am(N)
            return {j: preds[offsets[j][1] - 1] for j in fin_idxs}
        k_cap = 256
        nf = len(fin_idxs)
        max_t = max((float(reqs[j].temperature) for j in fin_idxs), default=1.0) if reqs else 1.0
        delta = (14.0 * max(1.0, max_t)) if m.rank == 0 else 20.0
        tx = np.empty((nf, k_cap * 2), dtype=np.float64)
        for fi, j in enumerate(fin_idxs):
            tx[fi] = m._gpu_pack_topk_rows(lg_all[offsets[j][1] - 1], 1, k_cap=k_cap, delta=delta)[0]
        if m.world > 1:
            rx = np.empty_like(tx)
            m.link.exchange_raw(memoryview(tx).cast("B"), memoryview(rx).cast("B"))
        else:
            rx = None
        if m.rank != 0:
            return {}
        out = {}
        for fi, j in enumerate(fin_idxs):
            r = reqs[j]
            if rx is not None:
                vals = np.concatenate([tx[fi, :k_cap], rx[fi, :k_cap]])
                gids = np.concatenate([tx[fi, k_cap:], rx[fi, k_cap:]]).astype(np.int64)
            else:
                vals = tx[fi, :k_cap]; gids = tx[fi, k_cap:].astype(np.int64)
            order = np.lexsort((gids, -vals))
            vals = vals[order]; gids = gids[order]
            temp = float(r.temperature)
            if temp <= 0.0:
                out[j] = int(gids[0]); continue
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
            out[j] = int((rng if rng is not None else np.random).choice(gids, p=p))
        return out

    def step_batch(self, slots, token_ids, any_sample=False):
        """Run ONE shared-weight forward step for B (2..6) independent conversations simultaneously.
        Updates each slot's KV caches, engram history, tokens, and pos += 1. Returns vf.logits[:B]."""
        from model import E4M3, EXP2_E8M0
        m = self.m; g = self.g; vf = self.vf; hp = m.hp
        B = len(slots)
        if vf.max_k < B <= 64:
            pos_list = [sl.pos for sl in slots]
            lg = self._step_tokens_medium(slots, token_ids, pos_list, any_sample=any_sample, capture_h=False)
            for sl, tid in zip(slots, token_ids):
                sl.pos += 1; sl.tokens.append(tid)
            if m.dspark is not None and m.dspark.loaded and all(sl.ds_win_kv for sl in slots):
                m.dspark.feed_main_batch(slots, self.md_cap_h, [(b, b + 1) for b in range(B)], [1] * B, pos_list)
            return lg
        if B > 64:
            return self._step_batch_large(slots, token_ids, any_sample=any_sample)
        assert 2 <= B <= vf.max_k
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, win = m.local_nh, hp["window"]
        lim_bits = _fbits(hp["swiglu_limit"])
        attn_scale = _fbits(hd ** -0.5)
        layer_grs, gr_head = vf._build_graphs(B, fused_attn=False)
        if any_sample:
            gr_head = self._get_head_samp(B)
        elif B in vf._gr_head_greedy:
            gr_head = vf._gr_head_greedy[B]

        nb_ar = B * dim * 2
        tx_ar = vf._tx_mv[:nb_ar]; rx_ar = vf._rx_mv[:nb_ar]
        for sl in slots:
            if sl.pos >= sl.cap_seq - 64: sl.ensure_capacity(sl.pos + 64)
        pos_list = [sl.pos for sl in slots]
        self.pos_arr[:B] = pos_list

        # Per-conversation Engram hash + prefetch L1/L14 + embeddings
        eng_all = [sl.engram.step(tid) for sl, tid in zip(slots, token_ids)]
        if not hasattr(m, "_eng_layers"):
            m._eng_layers = [Li for Li, di in enumerate(m.layers) if di["has_engram"]]
        eng_hids = {eL: np.stack([eng_all[b][m.layers[eL]["eng_idx"]] for b in range(B)], axis=0)
                    for eL in m._eng_layers}
        m._engram_prefetch_start([(eL, eng_hids[eL]) for eL in m._eng_layers])
        m._begin_decode_step_cache()
        emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
        vf.h0[:B] = emb[:, None, :]
        vf.pre0[:B] = 0.0; vf.pre0[:B, 0] = 1.0

        # Precompute r0/r1/r2 fast index tables when all slots <= index_topk
        fast_ctx = all(p < hp["index_topk"] for p in pos_list)
        if fast_ctx:
            for b, p_i in enumerate(pos_list):
                nw = min(p_i + 1, win)
                w_ix = m.s_win_idxs[:nw]
                vf.idxs_r0[b, :nw] = w_ix; vf.n_idxs_r0[b] = nw
                c1 = p_i + 1
                vf.idxs_r1[b, :nw] = w_ix; vf.idxs_r1[b, nw:nw + c1] = vf._cmp_arange[:c1]; vf.n_idxs_r1[b] = nw + c1
                c2 = (p_i + 1) // 2
                vf.idxs_r2[b, :nw] = w_ix
                if c2 > 0: vf.idxs_r2[b, nw:nw + c2] = vf._cmp_arange[:c2]
                vf.n_idxs_r2[b] = nw + c2

        n_act = hp["n_act"]
        rt_fmt_e = f"<{B * n_act}i"; rt_fmt_w = f"<{B * n_act}f"; rt_nb = B * n_act * 4
        shared_comp_L = None
        shared_topk = [np.empty(0, np.int32) for _ in range(B)]
        shared_cand = [None] * B

        for L, (d, (gr1, gr2, gr3_gate, gr3_sh, gr4)) in enumerate(zip(m.layers, layer_grs)):
            # 0. Multi-conversation Engram (C AVX2 deq/unpack + exchange_raw + GPU k_engram_gate_batch!)
            if d["has_engram"]:
                hids_all = eng_hids[L]
                rows_all = m._engram_fetch_rows(d, hids_all, tag=8900 + L, L=L)
                es_all = np.ascontiguousarray(d["eng_es"][hids_all])
                if _C_ENG_DEQ is not None and rows_all.flags["C_CONTIGUOUS"]:
                    _C_ENG_DEQ(rows_all.ctypes.data, es_all.ctypes.data, E4M3.ctypes.data, EXP2_E8M0.ctypes.data, vf.eng_in.ctypes.data, B)
                else:
                    for b in range(B):
                        deq = E4M3[rows_all[b]].reshape(24, 8, 32) * EXP2_E8M0[es_all[b]][:, :, None]
                        vf.eng_in[b] = deq.reshape(-1)
                if m.world > 1:
                    vf._fp8_k(d["eng_wkv"], vf.eng_in, vf.eng_loc, B, ys=m.eng_ex_n)
                    g.barrier()
                    ne_tot = B * m.eng_ex_n
                    g.launch("k_f32_to_bf16", ((ne_tot + 511) // 512, 1, 1), (256, 1, 1), [vf.eng_loc, vf.eng_tx, ne_tot])
                    g.finish()
                    nb_e = ne_tot * 2
                    m.link.exchange_raw(vf._eng_tx_mv[:nb_e], vf._eng_rx_mv[:nb_e])
                    en = m.eng_ex_n; en1 = (hc + 1) * dim - en
                    if _C_ENG_UNPACK is not None:
                        lo_p, hi_p = (vf.eng_tx.ctypes.data, vf.eng_rx.ctypes.data) if m.rank == 0 else (vf.eng_rx.ctypes.data, vf.eng_tx.ctypes.data)
                        _C_ENG_UNPACK(lo_p, hi_p, vf.eng_kv.ctypes.data, B, m.eng_ex_n, en, en1)
                    else:
                        tx_f = (vf.eng_tx[:B].astype(np.uint32) << 16).view(np.float32)
                        rx_f = (vf.eng_rx[:B].astype(np.uint32) << 16).view(np.float32)
                        if m.rank == 0:
                            vf.eng_kv[:B, :en] = tx_f[:, :en]; vf.eng_kv[:B, en:] = rx_f[:, :en1]
                        else:
                            vf.eng_kv[:B, :en] = rx_f[:, :en]; vf.eng_kv[:B, en:] = tx_f[:, :en1]
                else:
                    vf._fp8_k(d["eng_wkv"], vf.eng_in, vf.eng_loc, B)
                    if vf._has_eng_gate_gpu:
                        g.barrier()
                    else:
                        g.finish(); vf.eng_kv[:B] = vf.eng_loc[:B]
                if vf._has_eng_gate_gpu:
                    kv_g = vf.eng_kv if m.world > 1 else vf.eng_loc
                    g.launch("k_engram_gate_batch", (hc, B, 1), (256, 1, 1),
                             [vf.h0, kv_g, vf._eng_qk_gpu[L], hc, dim, _fbits(hp["norm_eps"]), _fbits(dim ** -0.5)])
                    g.barrier()
                else:
                    for b in range(B):
                        h_np = vf.h0[b]; kv_e = vf.eng_kv[b]
                        key = kv_e[:hc * dim].reshape(hc, dim); val = kv_e[hc * dim:]
                        rstd = (1.0 / np.sqrt(np.mean(h_np * h_np, -1) + hp["norm_eps"])) * (
                            1.0 / np.sqrt(np.mean(key * key, -1) + hp["norm_eps"])
                        )
                        dot = np.sum(h_np * d["eng_qk"] * key, -1) * rstd * (dim ** -0.5)
                        gate = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
                        vf.h0[b] = h_np + gate[:, None] * val[None, :]

            # 1. PM4 Graph 1 + Per-slot RoPE + Per-slot win_kv copy!
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            self.kv0_ptrs[:B] = [sl.win_kv[L].ctypes.data for sl in slots]
            g.graph_launch(gr1)
            g.barrier()
            g.launch("k_rope_multi", (1, B, 1), (32, 1, 1), [vf.kv1n, ct, st, 1, hd, hp["rope_dim"], self.pos_arr, 0])
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [vf.q, ct, st, lnh, hd, hp["rope_dim"], self.pos_arr, 0])
            g.barrier()
            g.launch("k_copy_slot_multi", (2, B, 1), (256, 1, 1), [vf.kv1n, self.kv0_ptrs, self.pos_arr, win - 1, hd])

            # Per-slot Compressor & Indexer (only layers with has_comp or long-ctx has_idx)
            if d["has_comp"]:
                for b, sl in enumerate(slots):
                    p_i = pos_list[b]
                    latent_ready = False
                    if ratio == 1:
                        m._bf16(d["comp_wkv"], vf.xn[b], m.s_ckv, hd, dim); g.barrier()
                        m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                    else:
                        m._bf16(d["comp_wkv"], vf.xn[b], m.s_ckv, hd, dim)
                        m._bf16(d["comp_wgate"], vf.xn[b], m.s_csc, hd, dim); g.barrier()
                        if p_i % ratio == 0:
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_ckv, sl.comp_kv_st[L], 0, hd])
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_csc, sl.comp_sc_st[L], 0, hd]); g.barrier()
                        else:
                            g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1), [sl.comp_kv_st[L], sl.comp_sc_st[L], m.s_ckv, m.s_csc, m.s_ckv, hd]); g.barrier()
                            m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                    shared_comp_L = L
                    if latent_ready:
                        g.barrier()
                        m._bf16(d["idx_wk"], m.s_clat, m.s_ik, hp["index_head_dim"], hd); g.barrier()
                        m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                        m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, hp["index_head_dim"])
                        g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, sl.comp_kv[L], p_i // ratio]); g.barrier()
                        m._rope(m.s_ikn, 1, hp["index_head_dim"], p_i + 1 - ratio, True, 0); g.barrier()
                        g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, sl.idx_k[L], sl.idx_ks[L], p_i // ratio]); g.barrier()

            if d["has_idx"] and not fast_ctx:
                # 2-Machine Split-Batch Indexer: Rank 0 indexes first half of slots, Rank 1 indexes second half -> 2x faster!
                if m.world == 2 and B >= 2:
                    b_split = (B + 1) // 2
                    my_bs = range(0, b_split) if m.rank == 0 else range(b_split, B)
                    peer_bs = range(b_split, B) if m.rank == 0 else range(0, b_split)
                    tk_cap = hp["index_topk"]
                    b_max = max(b_split, B - b_split)
                    # Exchange only top-512 indices + (at cand_src) top-2048 block IDs = 12-48 KB total!
                    is_csrc = (L == hp["cand_src"])
                    bs = hp["cand_block_size"]
                    tb_cap = hp["cand_topk_blocks"]
                    row_w = (1 + tk_cap + (1 + tb_cap if is_csrc else 0))
                    tx_b = np.full((b_max, row_w), -1, dtype=np.int32)
                    for idx_local, b in enumerate(my_bs):
                        sl = slots[b]; p_i = pos_list[b]
                        comp_len = (p_i + 1) // ratio if use_cmp else 0
                        if comp_len == 0:
                            shared_topk[b] = np.empty(0, np.int32); tx_b[idx_local, 0] = 0
                        else:
                            m._fp8(d["idx_wq_b"], vf.qrn[b], m.s_iq)
                            m._bf16(d["idx_wproj"], vf.xn[b], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                            m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                            sel, shared_cand[b] = m.gpu_indexer_topk(
                                L, m.s_iq, m.s_iw, sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L],
                                comp_len, shared_cand[b], split_dist=False
                            )
                            shared_topk[b] = sel + win
                            tx_b[idx_local, 0] = len(sel)
                            tx_b[idx_local, 1:1 + len(sel)] = sel
                            if is_csrc:
                                if shared_cand[b] is not None:
                                    # Compress candidate key IDs back to block IDs (8x smaller transfer!)
                                    bids = np.unique(shared_cand[b] // bs)
                                    tx_b[idx_local, 1 + tk_cap] = len(bids)
                                    tx_b[idx_local, 2 + tk_cap:2 + tk_cap + len(bids)] = bids
                                else:
                                    tx_b[idx_local, 1 + tk_cap] = 0
                    rx_b = np.empty_like(tx_b)
                    m.link.exchange_bytes(memoryview(tx_b).cast("B"), memoryview(rx_b).cast("B"), tag=940 + L)
                    for idx_local, b in enumerate(peer_bs):
                        nt = int(rx_b[idx_local, 0])
                        shared_topk[b] = (rx_b[idx_local, 1:1 + nt].copy() + win) if nt > 0 else np.empty(0, np.int32)
                        if is_csrc:
                            nb_r = int(rx_b[idx_local, 1 + tk_cap])
                            if nb_r > 0:
                                bids = rx_b[idx_local, 2 + tk_cap:2 + tk_cap + nb_r]
                                cl_p = (pos_list[b] + 1) // ratio
                                cids = (bids[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                                shared_cand[b] = cids[cids < cl_p]
                            else:
                                shared_cand[b] = None
                else:
                    for b, sl in enumerate(slots):
                        p_i = pos_list[b]
                        comp_len = (p_i + 1) // ratio if use_cmp else 0
                        if comp_len == 0:
                            shared_topk[b] = np.empty(0, np.int32)
                        else:
                            m._fp8(d["idx_wq_b"], vf.qrn[b], m.s_iq)
                            m._bf16(d["idx_wproj"], vf.xn[b], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                            m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                            sel, shared_cand[b] = m.gpu_indexer_topk(L, m.s_iq, m.s_iw, sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], comp_len, shared_cand[b])
                            shared_topk[b] = sel + win

            # 1-DISPATCH MULTI-CONVERSATION 2-KV SPARSE ATTENTION!
            g.barrier()
            if use_cmp and shared_comp_L is not None:
                self.kv1_ptrs[:B] = [sl.comp_kv[shared_comp_L].ctypes.data for sl in slots]
            else:
                self.kv1_ptrs[:B] = self.kv0_ptrs[:B]

            if fast_ctx:
                ix_b, ni_b = (vf.idxs_r0, vf.n_idxs_r0) if ratio == 0 else ((vf.idxs_r1, vf.n_idxs_r1) if ratio == 1 else (vf.idxs_r2, vf.n_idxs_r2))
            else:
                for b in range(B):
                    nw = min(pos_list[b] + 1, win)
                    self.idxs[b, :nw] = m.s_win_idxs[:nw]
                    if use_cmp and len(shared_topk[b]) > 0:
                        ntk = len(shared_topk[b])
                        self.idxs[b, nw:nw + ntk] = shared_topk[b]
                        self.n_idxs[b] = nw + ntk
                    else:
                        self.n_idxs[b] = nw
                ix_b, ni_b = self.idxs, self.n_idxs

            if B >= 8:
                g.launch("k_wmma_mqa_2kv_multi", (lnh // 16, B, 1), (128, 1, 1),
                         [vf.q, self.kv0_ptrs, self.kv1_ptrs, d["attn_sink"], ix_b, ni_b, vf.ao, lnh, vf.idx_stride, win, attn_scale])
            else:
                g.launch("k_sparse_attn_2kv_multi", (lnh, B, 1), (256, 1, 1),
                         [vf.q, self.kv0_ptrs, self.kv1_ptrs, d["attn_sink"], ix_b, ni_b, vf.ao, lnh, vf.idx_stride, win, attn_scale])
            g.barrier()
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [vf.ao, ct, st, lnh, hd, hp["rope_dim"], self.pos_arr, 1])
            g.barrier()
            g.graph_launch(gr2)
            if m.world > 1:
                g.finish()
                m.link.exchange_raw(tx_ar, rx_ar)
            else:
                g.barrier()

            # 2. Zero-drain overlapped FFN + C Warm-Hit MoE Fastpath (identical to VerifyRunner!)
            g.graph_launch(gr3_gate)
            fence_r = g.submit()
            g.graph_launch(gr3_sh)
            g._kick()
            g.wait(fence_r)

            c_done = False
            if (vf._c_moe_ok and _C_MOE_FAST is not None and not m._fast_cold_skip
                    and not m._trace_dir and not m._prefetch_futs):
                cq = vf._c_q
                cq.put = g._put; cq.committed = g._committed; cq.koff = g._koff
                cq.open = 1 if g._open else 0; cq.code_dirty = 1 if g.code_dirty else 0
                st = g._state
                if st:
                    cq.st_valid = 1
                    cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz = st
                else:
                    cq.st_valid = 0
                rc_c = _C_MOE_FAST(
                    ctypes.byref(cq), vf._c_ks, ctypes.byref(vf._c_ms),
                    vf.top_e.ctypes.data, vf.top_w.ctypes.data,
                    m.hot_owner[L].ctypes.data, m._slot_ptrs[L].ctypes.data,
                    B, n_act, m.rank, dim, inter, lim_bits,
                    vf._c_hit_eids.ctypes.data,
                )
                if rc_c >= 0:
                    g._put = cq.put; g._committed = cq.committed; g._koff = cq.koff
                    g._open = bool(cq.open); g.code_dirty = bool(cq.code_dirty)
                    if cq.st_valid:
                        g._state = (cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz)
                    m.exp_hits += rc_c
                    clk = m._evict_clock
                    el = m._exp_last; st_set = m._step_touched; ef = m._exp_freq
                    h_eids = vf._c_hit_eids
                    for hi in range(rc_c):
                        clk += 1
                        key = (L, int(h_eids[hi]))
                        el[key] = clk; st_set.add(key); ef[key] = min(ef.get(key, 1) + 1, 64)
                    m._evict_clock = clk
                    if m.world > 1:
                        g.finish()
                        m.link.exchange_raw(tx_ar, rx_ar)
                    c_done = True

            if not c_done:
                flat_e = struct.unpack(rt_fmt_e, vf._top_e_mv[:rt_nb])
                flat_w = struct.unpack(rt_fmt_w, vf._top_w_mv[:rt_nb])
                all_e = sorted(set(flat_e))
                who = vf._assign_distinct_balanced(L, all_e)
                by_exp = {}
                for b in range(B):
                    base_k = b * n_act
                    for ki in range(n_act):
                        eid = flat_e[base_k + ki]
                        if who[eid] == m.rank:
                            by_exp.setdefault(eid, []).append((b, flat_w[base_k + ki]))

                tok_slots = [[] for _ in range(B)]
                if by_exp:
                    eids_sorted = sorted(by_exp.keys())
                    slots_e = m._fetch_experts_parallel(L, eids_sorted)
                    jobs = []; cur_s = 0
                    w_l = []; s_l = []; x_l = []; y_l = []
                    w2_l = []; s2_l = []; x2_l = []; y2_l = []; rw_all = []
                    xn_b = vf.xn.ctypes.data; e1_b = vf.eh1.ctypes.data; e3_b = vf.eh3.ctypes.data
                    ea_b = vf.eha.ctypes.data; eo_b = vf.eo.ctypes.data
                    for sl_e, eid in zip(slots_e, eids_sorted):
                        pairs = by_exp[eid]
                        for off in range(0, len(pairs), 4):
                            ch = pairs[off:off + 4]
                            t_c = [p[0] for p in ch]; w_c = [p[1] for p in ch]
                            rw_all.extend(w_c)
                            for bi, tok in enumerate(t_c): tok_slots[tok].append(cur_s + bi)
                            if len(t_c) == 1:
                                w_l.append(sl_e[6]); w_l.append(sl_e[8]); s_l.append(sl_e[7]); s_l.append(sl_e[9])
                                xt = xn_b + t_c[0] * dim * 4
                                x_l.append(xt); x_l.append(xt)
                                y_l.append(e1_b + cur_s * inter * 4); y_l.append(e3_b + cur_s * inter * 4)
                                w2_l.append(sl_e[10]); s2_l.append(sl_e[11])
                                x2_l.append(ea_b + cur_s * inter * 4); y2_l.append(eo_b + cur_s * dim * 4)
                            jobs.append((sl_e, t_c, cur_s))
                            cur_s += len(ch)
                    n1 = len(w2_l)
                    if n1:
                        struct.pack_into(f"<{2*n1}Q", vf._me_w_mv, 0, *w_l)
                        struct.pack_into(f"<{2*n1}Q", vf._me_s_mv, 0, *s_l)
                        struct.pack_into(f"<{2*n1}Q", vf._me_x_mv, 0, *x_l)
                        struct.pack_into(f"<{2*n1}Q", vf._me_y_mv, 0, *y_l)
                        struct.pack_into(f"<{n1}Q", vf._me_w2_mv, 0, *w2_l)
                        struct.pack_into(f"<{n1}Q", vf._me_s2_mv, 0, *s2_l)
                        struct.pack_into(f"<{n1}Q", vf._me_x2_mv, 0, *x2_l)
                        struct.pack_into(f"<{n1}Q", vf._me_y2_mv, 0, *y2_l)
                    struct.pack_into(f"<{cur_s}f", vf._me_rw_mv, 0, *rw_all)
                    if n1:
                        g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                                 [vf.me_w, vf.me_s, vf.me_x, vf.me_y, inter, dim])
                    for sl_e, t_c, s0 in jobs:
                        nt = len(t_c)
                        if nt > 1:
                            g.launch(f"k_p8_5120_t{nt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                     [sl_e[0], sl_e[1], xn_b, e1_b + s0 * inter * 4, dim, inter, inter] + t_c)
                            g.launch(f"k_p8_5120_t{nt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                     [sl_e[2], sl_e[3], xn_b, e3_b + s0 * inter * 4, dim, inter, inter] + t_c)
                    g.barrier()
                    g.launch("k_swiglu_me", ((inter + 255) // 256, cur_s, 1), (256, 1, 1),
                             [vf.eh1, vf.eh3, vf.eha, vf.me_rw, inter, lim_bits])
                    g.barrier()
                    if n1:
                        g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                                 [vf.me_w2, vf.me_s2, vf.me_x2, vf.me_y2, dim, inter])
                    for sl_e, t_c, s0 in jobs:
                        nt = len(t_c)
                        if nt > 1:
                            g.launch(f"k_p8_2304_t{nt}", ((dim + 31) // 32, 1, 1), (128, 1, 1),
                                     [sl_e[4], sl_e[5], ea_b + s0 * inter * 4, eo_b + s0 * dim * 4, inter, dim, dim] + list(range(nt)))
                    g.barrier()

                t_cnts = [len(v) for v in tok_slots]
                struct.pack_into(f"<{B}I", vf._tok_cnt_mv, 0, *t_cnts)
                for tok, v in enumerate(tok_slots):
                    if v: struct.pack_into(f"<{len(v)}I", vf._tok_map_mv, tok * 32, *v)
                if m.world > 1:
                    g.launch("k_reduce_tok_bf16", ((dim + 511) // 512, B, 1), (256, 1, 1),
                             [vf.sub, vf.eo, vf.tok_map, vf.tok_cnt, vf.tx_bf16, dim])
                    g.finish()
                    m.link.exchange_raw(tx_ar, rx_ar)
                else:
                    for tok, v in enumerate(tok_slots):
                        for sl_i in v:
                            g.launch("k_add_scaled", ((dim + 255) // 256, 1, 1), (256, 1, 1), [vf.sub[tok], vf.eo[sl_i], _fbits(1.0), dim]); g.barrier()

            g.graph_launch(gr4)
            g.barrier()

        # 3. Screened 6-bit lm_head for all B conversations (greedy runs fused k_argmax_batch)!
        g.graph_launch(gr_head)
        if not any_sample and B not in vf._gr_head_greedy:
            g.barrier()
            g.launch("k_argmax_batch", (B, 1, 1), (256, 1, 1), [vf.logits, m.s_am_id, m.s_am_val, m.local_vocab])
        g.finish()

        # Advance each conversation's pos & tokens
        for sl, tid in zip(slots, token_ids):
            sl.pos += 1
            sl.tokens.append(tid)
        if m.dspark is not None and m.dspark.loaded and all(sl.ds_win_kv for sl in slots):
            m.dspark.feed_main_batch(slots, vf.cap_h, [(b, b + 1) for b in range(B)], [1] * B, pos_list)
        return vf.logits[:B]


def continue_native_prefill(m, batch_runner, token_ids, feed_from=0, feed_ds=False):
    """Batched continuation prefill (N=2..64 tokens) on the model's native active KV state.
    Replaces 6-token VerifyRunner chunks for cached-prefix extensions: one shared-weight
    multi-token pass instead of ceil(N/6) passes (fewer dense reads and fewer read stalls),
    with exact same KV/engram/DSpark state updates."""
    N = len(token_ids)
    assert 2 <= N <= 64
    hp = m.hp; win = hp["window"]
    batch_runner._ensure_medium()
    sl = getattr(batch_runner, "_native_cont_slot", None)
    if sl is None:
        sl = DS41KVSlot(m, -1, share_native=True)
        batch_runner._native_cont_slot = sl
    sl.m = m
    sl.engram = m.engram_hasher
    cap_seq = m.max_seq
    for L, d in enumerate(m.layers):
        if d["has_comp"]:
            sl.comp_kv[L] = d["comp_kv_cache"]
            sl.idx_k[L] = d["idx_k_cache"]
            sl.idx_ks[L] = d["idx_ks_cache"]
            if d["ratio"] > 1:
                sl.comp_kv_st[L] = d["comp_kv_st"]
                sl.comp_sc_st[L] = d["comp_sc_st"]
            cap_seq = min(cap_seq, d["comp_kv_cap"] * d["ratio"])
    sl.cap_seq = cap_seq
    pos0 = m.pos
    sl.pos = pos0
    tok_pos = [pos0 + i for i in range(N)]
    batch_runner._step_tokens_medium([sl] * N, token_ids, tok_pos,
                                     any_sample=False, capture_h=True, stage_win=True)
    # Commit staged causal-window rows to their ring positions (N <= 64 < win=128 -> distinct).
    idx = [(pos0 + j) & (win - 1) for j in range(N)]
    for L, _d in enumerate(m.layers):
        sl.win_kv[L][idx] = sl.win_kv[L][win:win + N]
    if feed_ds and m.dspark is not None and m.dspark.loaded and feed_from < N:
        cap_h = batch_runner.md_cap_h
        k = N - feed_from
        if k == 1:
            m.dspark.feed_main(cap_h[0][feed_from], cap_h[1][feed_from], cap_h[2][feed_from], pos0 + feed_from)
        else:
            m.dspark.feed_main_k(cap_h[0][feed_from:N], cap_h[1][feed_from:N], cap_h[2][feed_from:N],
                                 k, pos0 + feed_from)
    m.pos = pos0 + N
    m._kv_tokens.extend(token_ids)
    return m.pos


class DS41ServeAdapter:
    """Connects DeepSeekV41 to the model-agnostic athena_serve.ContinuousScheduler."""

    def __init__(self, model, max_batch=64, dspark=False):
        from verify import VerifyRunner
        if not (1 <= int(max_batch) <= 128):
            raise ValueError(f"max_batch must be in 1..128 (got {max_batch})")
        self.m = model
        self.max_batch = int(max_batch)
        self.max_seq = model.max_seq
        self.dspark_enabled = bool(dspark)
        self.stop_token_ids = {model.tokenizer.eos_id, model.eot_id}
        if model._vf_runner is None:
            model._vf_runner = VerifyRunner(model, max_k=6)
        self.batch_runner = BatchDecodeRunner(model, model._vf_runner, max_batch=self.max_batch)
        self.slots = {}
        self._active_sid = 0
        self._snap_counter = 0
        self._rngs = {}

        if model.world > 1:
            from model import CMD_SRV_INIT_SLOTS
            model.link.send_cmd(CMD_SRV_INIT_SLOTS, "<i", self.max_batch)

    def cleanup_request(self, req_id):
        self._rngs.pop(req_id, None)

    @property
    def max_spec_tokens(self):
        mk_cfg = getattr(self.m, "lookup_max_k", None)
        mk = (LOOKUP_MAX_K if mk_cfg is None else int(mk_cfg)) if getattr(self.m, "lookup_enabled", LOOKUP_ENABLED) else 0
        vf_k = (self.m._vf_runner.max_k - 1) if self.m._vf_runner is not None else 5
        return 1 + max(vf_k, mk)

    # ---- Tokenizer & Chat Template hooks ----
    def encode_chat(self, messages, **kwargs):
        prompt_str, is_think = format_chat(messages, add_generation_prompt=True, **kwargs)
        return self.m.tokenizer.encode(prompt_str, add_bos=False), is_think

    def encode_text(self, text):
        return self.m.tokenizer.encode(text, add_bos=True)

    def decode_tokens(self, ids):
        return self.m.tokenizer.decode(ids, skip_special=False)

    def parse_output(self, raw_text, is_thinking):
        return parse_assistant_output(raw_text, is_thinking=is_thinking)

    def make_stream_splitter(self, is_thinking):
        return StreamSplitter(is_thinking=is_thinking)

    # ---- KV Slot management (100% lockstep with Rank 1!) ----
    def alloc_slot(self, sid):
        sl = DS41KVSlot(self.m, sid, share_native=False)
        self.slots[sid] = sl
        return sl

    def _slot_rpc(self, op_code, sid, arg=0):
        if self.m.world > 1:
            from model import CMD_SRV_SLOT_OP
            self.m.link.send_cmd(CMD_SRV_SLOT_OP, "<iii", op_code, sid, arg)

    def clear_slot(self, sid):
        if self._active_sid == sid:
            self._active_sid = None
        self._slot_rpc(0, sid, 0)
        self.slots[sid].clear()

    def snapshot_slot(self, sid):
        if self._active_sid == sid:
            self._flush_active()
        self._snap_counter += 1
        snap_id = self._snap_counter
        self._slot_rpc(3, sid, snap_id)
        snap = self.slots[sid].snapshot()
        return (snap_id, snap), list(self.slots[sid].tokens)

    def snapshot_active_slot(self, sid):
        """Snapshot currently-bound slot directly from m's active buffers (0 redundant _unbind/_bind copies!)."""
        if self._active_sid != sid:
            return self.snapshot_slot(sid)
        self._snap_counter += 1
        snap_id = self._snap_counter
        self._slot_rpc(6, sid, snap_id)
        snap = self.slots[sid].snapshot_active()
        return (snap_id, snap), list(self.m._kv_tokens)

    def restore_slot(self, sid, snap_pair):
        if self._active_sid == sid:
            self._active_sid = None
        snap_id, snap = snap_pair
        self._slot_rpc(4, sid, snap_id)
        self.slots[sid].restore(snap)

    def free_snapshot(self, snap_pair):
        """Release Rank 1's cached KV snapshot when evicted from RadixPrefixCache."""
        if snap_pair is not None:
            snap_id, _ = snap_pair
            self._slot_rpc(5, 0, snap_id)

    def _flush_active(self):
        """Flush currently bound active slot back to its DS41KVSlot (no-op if none bound)."""
        if self._active_sid is not None:
            sid = self._active_sid
            self._slot_rpc(2, sid, 0)
            self.slots[sid].copy_from_active()
            self._active_sid = None

    def _bind(self, sid):
        """Ensure slot `sid` is loaded into m's native active buffers (0-copy when already bound!)."""
        if self._active_sid == sid:
            return
        if self._active_sid is not None:
            self._flush_active()
        self._slot_rpc(1, sid, 0)
        self.slots[sid].copy_to_active()
        self._active_sid = sid

    def _unbind(self, sid):
        """Flush m's native active buffers back to slot `sid`."""
        if self._active_sid == sid:
            self._flush_active()

    # ---- Prefill & Decode hooks ----
    def prefill_slot(self, sid, token_ids, cached_len, req):
        from model import (
            CMD_STEP, CMD_STEP_FULL, CMD_STEP_MULTI, CMD_STEP_MULTI_PF, CMD_REWIND,
            CMD_PREFILL, CMD_PREFILL_DSPARK, CMD_CED_DSPARK_SEED, CMD_PREFILL_CONT,
            CMD_DSPARK_FEED, CMD_DSPARK_FEED_K,
        )
        m = self.m
        n_ids = len(token_ids)
        if n_ids == 0:
            raise ValueError("empty prompt")
        if n_ids >= m.max_seq - 4:
            raise ValueError(f"prompt length {n_ids} exceeds max_seq {m.max_seq}")
        self._bind(sid)
        use_ds = bool(self.dspark_enabled and m.dspark is not None and m.dspark.loaded)
        full_lg = (req.temperature > 0.0 or req.presence_penalty != 0.0)
        rng = np.random.default_rng(req.seed) if req.seed is not None else None
        self._rngs[req.req_id] = rng

        rem = token_ids[cached_len:]
        turn_snap = None
        snap_target = n_ids - 1

        _pfs = (os.environ.get("ATHENA_PF_SUBPROF") == "1")
        _tp0 = time.perf_counter()
        if cached_len == 0 and len(rem) >= 64:
            pf_ids = token_ids[:-1]
            # Bound PrefillRunner to <= 2048 tokens so --cache-gb 102 NEVER OOMs on long contexts;
            # any tail > 2048 streams seamlessly via continue_native_prefill!
            pf_cap = min(len(pf_ids), int(os.environ.get("ATHENA_PF_MAX_CHUNK", "2048")))
            pf_head = pf_ids[:pf_cap]
            pf_tail = pf_ids[pf_cap:]
            if m.world > 1:
                m.link.send_cmd(CMD_PREFILL_DSPARK if use_ds else CMD_PREFILL, f"<{len(pf_head)}i", *pf_head)
            m._ensure_prefill_runner(len(pf_head))
            _tp1 = time.perf_counter()
            lg_pf = m._pf_runner.run(pf_head, ced=True, capture_dspark=(use_ds and not pf_tail))
            m.greedy_token(lg_pf)
            m._kv_tokens = list(pf_head)
            _tp2 = time.perf_counter()
            if use_ds and not pf_tail:
                if m.world > 1: m.link.send_cmd(CMD_CED_DSPARK_SEED)
                m._seed_dspark_from_prefill()
            m._release_prefill_scratch()
            if pf_tail:
                cur = len(pf_head)
                cone0 = max(0, n_ids - 128)
                cont_max = min(64, max(7, int(os.environ.get("ATHENA_PREFILL_CONT_MAX", "64"))))
                while cur < snap_target:
                    n_cont = min(cont_max, snap_target - cur)
                    seq = token_ids[cur:cur + n_cont]
                    feed_from = max(0, cone0 - cur)
                    if m.world > 1:
                        m.link.send_cmd(CMD_PREFILL_CONT, f"<iii{n_cont}i", n_cont, feed_from,
                                        1 if use_ds else 0, *seq)
                    continue_native_prefill(m, self.batch_runner, seq, feed_from=feed_from, feed_ds=use_ds)
                    cur += n_cont
            _tp3 = time.perf_counter()
            snap_pair, snap_toks = self.snapshot_active_slot(sid)
            turn_snap = (snap_toks, snap_pair)
            _tp4 = time.perf_counter()
            if _pfs:
                print(f"  [PF_SLOT M={n_ids}] ensure={(_tp1-_tp0)*1e3:.0f}ms run={(_tp2-_tp1)*1e3:.0f}ms "
                      f"seed_tail={(_tp3-_tp2)*1e3:.0f}ms snap={(_tp4-_tp3)*1e3:.0f}ms", file=sys.stderr, flush=True)
        else:
            cur = cached_len
            cone0 = max(0, n_ids - 128)
            cont_max = min(64, max(0, int(os.environ.get("ATHENA_PREFILL_CONT_MAX", "64"))))
            while cur < snap_target:
                remain = snap_target - cur
                if cont_max >= 7 and remain >= 7:
                    n_cont = min(cont_max, remain)
                    seq = token_ids[cur:cur + n_cont]
                    feed_from = max(0, cone0 - cur)
                    if m.world > 1:
                        m.link.send_cmd(CMD_PREFILL_CONT, f"<iii{n_cont}i", n_cont, feed_from,
                                        1 if use_ds else 0, *seq)
                    continue_native_prefill(m, self.batch_runner, seq, feed_from=feed_from,
                                            feed_ds=use_ds)
                    cur += n_cont
                    continue
                ck = min(m._vf_runner.max_k if m._vf_runner is not None else 6, snap_target - cur)
                if ck >= 2 and m._vf_runner is not None:
                    seq = token_ids[cur:cur + ck]; pos0 = m.pos
                    if m.world > 1: m.link.send_cmd(CMD_STEP_MULTI, f"<{ck}i", *seq)
                    m._vf_runner.verify(seq)
                    m._vf_runner.commit(pos0 + ck)
                    if m.world > 1: m.link.send_cmd(CMD_REWIND, "<i", m.pos)
                    m._kv_tokens.extend(seq)
                    if use_ds and cur + ck > cone0:
                        if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED_K, "<ii", ck, pos0)
                        m.dspark.feed_main_k(m._vf_runner.cap_h[0], m._vf_runner.cap_h[1], m._vf_runner.cap_h[2], ck, pos0)
                    cur += ck
                else:
                    tid = token_ids[cur]; p_cur = m.pos
                    if m.world > 1: m.link.send_cmd(CMD_STEP, "<i", tid)
                    m.greedy_token(m.step(tid))
                    m._kv_tokens.append(tid)
                    if use_ds and cur >= cone0:
                        if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
                        m.dspark.feed_main(m.cap_h1[0], m.cap_h1[1], m.cap_h1[2], p_cur)
                    cur += 1
            if m.pos > 0:
                self._unbind(sid)
                snap_pair, snap_toks = self.snapshot_slot(sid)
                turn_snap = (snap_toks, snap_pair)
                self._bind(sid)

        # Final prompt token
        tid = token_ids[-1]; p_cur = m.pos
        if m.world > 1:
            if full_lg:
                m.send_step_full(tid)
            else:
                m.link.send_cmd(CMD_STEP, "<i", tid)
        lg = m.step(tid, full_logits=full_lg)
        m._kv_tokens.append(tid)
        first_tok = m.sample_token(lg, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, rng=rng, force_exchange=full_lg)
        if use_ds:
            if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
            m.dspark.feed_main(m.cap_h1[0], m.cap_h1[1], m.cap_h1[2], p_cur)
        return first_tok, turn_snap

    def prefill_slots_batch(self, items):
        """Chunk-packed multi-request prefill: items = [(sid, seq_toks, pos0, is_final, req), ...], sum(len) <= 64."""
        self._flush_active()
        m = self.m
        use_ds = self.dspark_enabled and m.dspark is not None and m.dspark.loaded
        slots = []; sids = []; seqs = []; pos0s = []; finals = []; reqs = []
        for sid, seq_toks, pos0, is_fin, req in items:
            if req.seed is not None and req.req_id not in self._rngs:
                self._rngs[req.req_id] = np.random.default_rng(int(req.seed))
            sids.append(sid); slots.append(self.slots[sid])
            seqs.append(list(seq_toks)); pos0s.append(int(pos0))
            finals.append(1 if is_fin else 0); reqs.append(req)
        need_head = any(finals)
        any_sample = need_head and any(r.temperature > 0.0 for r, f in zip(reqs, finals) if f)
        M = len(items)
        if m.world > 1:
            from model import CMD_SRV_PREFILL_PACK
            lens = [len(s) for s in seqs]
            flat = [t for s in seqs for t in s]
            m.link.send_cmd(
                CMD_SRV_PREFILL_PACK,
                f"<BBBB{M}B{M}I{M}H{M}B{len(flat)}i",
                M, 1 if any_sample else 0, 1 if use_ds else 0, 1 if need_head else 0,
                *sids, *pos0s, *lens, *finals, *flat,
            )
        return self.batch_runner.prefill_pack_medium(
            slots, seqs, pos0s, finals=finals, any_sample=any_sample,
            use_ds=use_ds, need_head=need_head, reqs=reqs, rngs=self._rngs,
        )

    def prefill_slots_ced_pack(self, items):
        """Multi-Slot Packed CED + Request-Boundary SP-Encoder WMMA Prefill:
        items = [(sid, full_prompt_ids, req), ...], K >= 2, sum(len) <= 2048, cached_len == 0."""
        self._flush_active()
        m = self.m
        use_ds = bool(self.dspark_enabled and m.dspark is not None and m.dspark.loaded)
        sids = []; slots = []; seqs = []; reqs = []
        for sid, p_ids, req in items:
            if req.seed is not None and req.req_id not in self._rngs:
                self._rngs[req.req_id] = np.random.default_rng(int(req.seed))
            sids.append(sid); slots.append(self.slots[sid])
            seqs.append(list(p_ids)); reqs.append(req)
        any_sample = any(r.temperature > 0.0 for r in reqs)
        K = len(items)
        lens = [len(s) for s in seqs]
        tot = sum(lens)
        if m.world > 1:
            from model import CMD_SRV_PREFILL_CED_PACK
            flat = [t for s in seqs for t in s]
            m.link.send_cmd(
                CMD_SRV_PREFILL_CED_PACK,
                f"<BBB{K}B{K}H{tot}i",
                K, 1 if any_sample else 0, 1 if use_ds else 0,
                *sids, *lens, *flat,
            )
        m._ensure_prefill_runner(tot)
        first_toks = m._pf_runner.run_packed(
            seqs, slots, self.batch_runner, ced=True, use_ds=use_ds,
            any_sample=any_sample, reqs=reqs, rngs=self._rngs,
        )
        m._release_prefill_scratch()
        return first_toks

    def step_decode_dspark_batch(self, slot_ids, last_tokens, draft_k=3, reqs=None):
        """TRUE 1-PASS Multi-conversation Batched DSpark (B=2..32 greedy, B=2..8 stochastic T>0 exact Leviathan!)."""
        self._flush_active()
        m = self.m
        B = len(slot_ids)
        do_samp = (reqs is not None and any(r.temperature > 0.0 for r in reqs))
        max_b_ds = 16 if do_samp else 64
        if not self.dspark_enabled or m.dspark is None or not m.dspark.loaded or B > max_b_ds:
            return None
        slots = [self.slots[sid] for sid in slot_ids]
        if any(not sl.ds_win_kv for sl in slots):
            return None
        dk = min(draft_k, max(1, (192 // B) - 1))
        lookup, mlens = (None, None) if do_samp else self.batch_runner.compute_lookup(slots, last_tokens)
        temps = [float(r.temperature) for r in reqs] if do_samp else None
        top_ps = [float(r.top_p) for r in reqs] if do_samp else None
        top_ks = [int(r.top_k) for r in reqs] if do_samp else None
        rngs = [self._rngs.get(r.req_id) for r in reqs] if do_samp else None
        if m.world > 1:
            from model import CMD_SRV_DSPARK_BATCH
            lk = [x[:255] for x in lookup] if lookup is not None else [[] for _ in range(B)]
            ml = [min(255, int(x)) for x in mlens] if mlens is not None else [0] * B
            lens = [len(x) for x in lk]
            flat = [t for x in lk for t in x]
            if do_samp:
                m.link.send_cmd(CMD_SRV_DSPARK_BATCH, f"<BBB{B}B{B}i{B}B{B}B{len(flat)}i{B}f{B}f{B}i",
                                B, dk, 1, *slot_ids, *last_tokens, *lens, *ml, *flat, *temps, *top_ps, *top_ks)
            else:
                m.link.send_cmd(CMD_SRV_DSPARK_BATCH, f"<BBB{B}B{B}i{B}B{B}B{len(flat)}i",
                                B, dk, 0, *slot_ids, *last_tokens, *lens, *ml, *flat)
        return self.batch_runner.step_dspark_batch(slots, last_tokens, draft_k=dk,
                                                   lookup=lookup, lookup_mlen=mlens,
                                                   temps=temps, top_ps=top_ps, top_ks=top_ks, rngs=rngs)

    def step_speculative(self, sid, req):
        """B == 1 fast path: 1 DSpark + SpecPilot + Verify(K) burst (35-41 tok/s!)."""
        from model import (
            CMD_STEP, CMD_STEP_MULTI, CMD_DSPARK_DRAFT, CMD_DSPARK_DRAFT_SAMP, CMD_DSPARK_FEED, CMD_DSPARK_FEED_K, CMD_REWIND,
        )
        m = self.m
        if not (self.dspark_enabled and m.dspark is not None and m.dspark.loaded):
            nxts = self.step_batch([sid], [req.next_tok], [req])
            return [req.next_tok], nxts[0]

        self._bind(sid)
        sl = self.slots[sid]
        pilot = m._spec_pilot; vf = m._vf_runner
        nxt = req.next_tok
        if nxt in self.stop_token_ids:
            p0 = m.pos
            if m.world > 1: m.link.send_cmd(CMD_STEP, "<i", nxt)
            m.greedy_token(m.step(nxt))
            m._kv_tokens.append(nxt)
            if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p0)
            m.dspark.feed_main(m.cap_h1[0], m.cap_h1[1], m.cap_h1[2], p0)
            return [nxt], nxt

        max_k = vf.max_k - 1
        mk_cfg = getattr(m, "lookup_max_k", None)
        lk_k = min(max_k, LOOKUP_MAX_K if mk_cfg is None else int(mk_cfg))
        hist = m._kv_tokens
        if sl._lk is None:
            sl._lk = SlotLookup()
        if sl._gate is None:
            sl._gate = DraftGate()
        drafts = []; confs = []; q_dists = None; src = "ds"; take_lk = False
        rng = self._rngs.get(req.req_id)
        if pilot.should_draft():
            s0 = time.perf_counter()
            if getattr(m, "lookup_enabled", LOOKUP_ENABLED) and lk_k > 0:
                pl, ml = sl._lk.draft(hist, max_k=lk_k, last_tok=nxt)
                if pl:
                    # Compete against typical DSpark depth (3) before paying the ~6 ms draft pass.
                    take_lk, src = sl._gate.choose([0, 0, 0], pl, ml)
                    if take_lk:
                        drafts = pl
                        confs = sl._gate.p[src][:len(pl)]
            if not take_lk:
                src = "ds"
                pcum_cfg = float(os.environ.get("ATHENA_DSPARK_PCUM", "0.12"))
                val_u = struct.unpack("<I", struct.pack("<f", -pcum_cfg))[0]
                pcum_f32 = -struct.unpack("<f", struct.pack("<I", val_u))[0]
                rem_cap = max(0, req.max_tokens - len(req.gen_ids) - 1)
                eff_max_k = min(max_k, rem_cap)
                pg_bytes, pg_tuple = pilot.export_gate()
                if req.temperature > 0.0:
                    d_seed = int(rng.integers(0, (1 << 63) - 1)) if rng is not None else int(np.random.randint(0, (1 << 63) - 1))
                    if m.world > 1:
                        m.link.send_cmd(CMD_DSPARK_DRAFT_SAMP, "<iiIiffiQ32f", nxt, m.pos - 1, val_u, eff_max_k, float(req.temperature), float(req.top_p), int(req.top_k), d_seed, *pg_tuple)
                    drafts, confs, q_dists = m.dspark.draft(
                        nxt, m.pos - 1, pmin=0.0, max_k=eff_max_k, pcum=pcum_f32,
                        temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, draft_seed=d_seed, return_q=True,
                        pilot_gate=pg_tuple,
                    )
                else:
                    if m.world > 1: m.link.send_cmd(CMD_DSPARK_DRAFT, "<iiIi32f", nxt, m.pos - 1, val_u, eff_max_k, *pg_tuple)
                    drafts, confs = m.dspark.draft(nxt, m.pos - 1, pmin=0.0, max_k=eff_max_k, pcum=pcum_f32, return_confs=True, pilot_gate=pg_tuple)
                pilot.observe_draft((time.perf_counter() - s0) * 1e3)
        n_gen_drafts = len(drafts)
        rem_toks = max(0, req.max_tokens - len(req.gen_ids) - 1)
        k_use = min(len(drafts) if take_lk else pilot.choose_k(confs), rem_toks) if drafts else 0
        drafts = drafts[:k_use]; confs = confs[:k_use]
        if q_dists is not None:
            q_dists = q_dists[:k_use]

        pos0 = m.pos; _m0 = m.exp_misses; s1 = time.perf_counter()
        full_lg = (req.temperature > 0.0 or req.presence_penalty != 0.0)
        if not drafts:
            if full_lg:
                if m.world > 1:
                    m.send_step_full(nxt, presence_penalty=req.presence_penalty, seen_tokens=req.seen_set)
                lg = m.step(nxt, full_logits=True)
                pred = m.sample_token(
                    lg, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                    presence_penalty=req.presence_penalty, seen_tokens=req.seen_set, rng=rng,
                    force_exchange=True,
                )
            else:
                if m.world > 1: m.link.send_cmd(CMD_STEP, "<i", nxt)
                pred = m.greedy_token(m.step(nxt))
            pilot.observe_step((time.perf_counter() - s1) * 1e3, had_miss=(m.exp_misses > _m0))
            if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, pos0)
            m.dspark.feed_main(m.cap_h1[0], m.cap_h1[1], m.cap_h1[2], pos0, sync=False)
            m._kv_tokens.append(nxt)
            st = getattr(m, "_spec_kstats", None)
            if st is None:
                st = [[0, 0] for _ in range(8)]
                m._spec_kstats = st
            st[1][0] += 1; st[1][1] += 1
            return [nxt], pred

        seq = [nxt] + drafts; K = len(seq)
        s_samp0 = 0.0; samp_ms = 0.0
        if full_lg:
            if m.world > 1:
                m.send_step_multi_full(seq, presence_penalty=req.presence_penalty, seen_tokens=req.seen_set)
            lg_k = vf.verify(seq, full_logits=True)
            s_samp0 = time.perf_counter()
            acc, nxt_pred = m.verify_sample_speculative(
                lg_k, drafts, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                presence_penalty=req.presence_penalty, seen_tokens=req.seen_set, rng=rng, q_dists=q_dists,
            )
            s_samp1 = time.perf_counter()
            samp_ms = (s_samp1 - s_samp0) * 1e3
            ver_ms = (s_samp1 - s1) * 1e3
        else:
            if m.world > 1: m.link.send_cmd(CMD_STEP_MULTI, f"<{K}i", *seq)
            preds = vf.verify(seq)
            ver_ms = (time.perf_counter() - s1) * 1e3
            acc = 0
            for pi in range(len(drafts)):
                if preds[pi] == drafts[pi]: acc += 1
                else: break
            nxt_pred = preds[acc]
        sl._gate.update(src, len(drafts), acc + 1)
        if not take_lk:
            pilot.observe_verify(K, ver_ms, confs, acc, had_miss=(m.exp_misses > _m0))
            if os.environ.get("ATHENA_DS_DIAG") == "1":
                diag_items = []
                for bi in range(len(drafts)):
                    qt = -1.0; qm = -1.0
                    if q_dists is not None and bi < len(q_dists) and q_dists[bi] is not None:
                        qg, qp = q_dists[bi]
                        qm = float(qp[0]) if len(qp) > 0 else 0.0
                        pm = np.flatnonzero(qg == drafts[bi])
                        qt = float(qp[pm[0]]) if len(pm) > 0 else 0.0
                    diag_items.append(f"{bi}:{confs[bi]:.3f}:{qt:.3f}:{qm:.3f}:{1 if bi < acc else 0}")
                    if bi == acc:
                        break
                print(f"DS_DIAG n_gen={n_gen_drafts} k_use={len(drafts)} acc={acc} ver={ver_ms:.1f} dr={pilot.t_draft:.2f} | {' '.join(diag_items)}", file=sys.stderr, flush=True)
        em = seq[:acc + 1]
        cut_n = len(em)
        for ei, tk in enumerate(em):
            if tk in self.stop_token_ids:
                cut_n = ei + 1; break
        em_kv = em[:cut_n]
        _ds_prof = os.environ.get("ATHENA_DS_PROF") == "1"
        if _ds_prof: _tf0 = time.perf_counter()
        if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED_K, "<ii", len(em_kv), pos0)
        m.dspark.feed_main_k(vf.cap_h[0], vf.cap_h[1], vf.cap_h[2], len(em_kv), pos0, sync=False)
        if _ds_prof: _tf1 = time.perf_counter()
        new_pos = pos0 + len(em_kv)
        vf.commit(new_pos)
        if m.world > 1: m.link.send_cmd(CMD_REWIND, "<i", new_pos)
        if _ds_prof:
            _tf2 = time.perf_counter()
            print(f"DS_FEED(k={len(em_kv)}): feed={(_tf1-_tf0)*1e3:.2f} commit_rew={(_tf2-_tf1)*1e3:.2f}", file=sys.stderr, flush=True)
        m._kv_tokens.extend(em_kv)
        st = getattr(m, "_spec_kstats", None)
        if st is None:
            st = [[0, 0] for _ in range(8)]
            m._spec_kstats = st
        if K < 8:
            st[K][0] += 1
            st[K][1] += len(em_kv)
        if os.environ.get("ATHENA_PROFILE") == "1":
            pf = os.environ.get("ATHENA_PROFILE_FILE")
            if pf:
                with open(f"{pf}.step", "a") as fh:
                    fh.write(f"K={K} acc={acc} ver={ver_ms:.1f} samp={samp_ms:.2f} draft={pilot.t_draft:.2f} gpu_tk={getattr(m,'_topk_gpu_cnt',0)} fb_tk={getattr(m,'_topk_fb_cnt',0)}\n")
        return em_kv, nxt_pred

    def step_batch(self, slot_ids, token_ids, reqs):
        """Step B (1..max_batch) simultaneous independent conversations in ONE shared-weight GPU pass!"""
        from model import CMD_STEP, CMD_STEP_FULL, CMD_DSPARK_FEED, CMD_SRV_BATCH_STEP
        m = self.m
        B = len(slot_ids)
        if B == 1:
            sid, tid, req = slot_ids[0], token_ids[0], reqs[0]
            self._bind(sid)
            p_cur = m.pos
            full_lg = (req.temperature > 0.0 or req.presence_penalty != 0.0)
            if m.world > 1:
                if full_lg:
                    m.send_step_full(tid, presence_penalty=req.presence_penalty, seen_tokens=req.seen_set)
                else:
                    m.link.send_cmd(CMD_STEP, "<i", tid)
            lg = m.step(tid, full_logits=full_lg)
            m._kv_tokens.append(tid)
            rng = self._rngs.get(req.req_id)
            nxt = m.sample_token(lg, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                                 presence_penalty=req.presence_penalty, seen_tokens=req.seen_set, rng=rng,
                                 force_exchange=full_lg)
            if self.dspark_enabled and m.dspark is not None and m.dspark.loaded:
                if m.world > 1: m.link.send_cmd(CMD_DSPARK_FEED, "<iii", 0, 0, p_cur)
                m.dspark.feed_main(m.cap_h1[0], m.cap_h1[1], m.cap_h1[2], p_cur)
            return [nxt]

        # B >= 2 simultaneous conversations -> flush any active single-slot bind first!
        self._flush_active()
        any_sample = any(r.temperature > 0.0 or r.presence_penalty != 0.0 for r in reqs)
        slots = [self.slots[sid] for sid in slot_ids]
        if m.world > 1:
            if not any_sample:
                fmt = f"<BB{B}B{B}i"
                m.link.send_cmd(CMD_SRV_BATCH_STEP, fmt, B, 0, *slot_ids, *token_ids)
            else:
                v1_lo = m.vocab_start + m.local_vocab
                pens = [float(r.presence_penalty) for r in reqs]
                r1_lists = [[int(t) for t in r.seen_set if t >= v1_lo] if r.presence_penalty != 0.0 else [] for r in reqs]
                ns = [len(lst) for lst in r1_lists]
                flat_seen = [t for lst in r1_lists for t in lst]
                fmt = f"<BB{B}B{B}i{B}f{B}I{len(flat_seen)}i"
                m.link.send_cmd(CMD_SRV_BATCH_STEP, fmt, B, 1, *slot_ids, *token_ids, *pens, *ns, *flat_seen)
        logits_b = self.batch_runner.step_batch(slots, token_ids, any_sample=any_sample)
        if not any_sample:
            return m.greedy_tokens_from_am(B) if B <= 64 else m.greedy_tokens_batch(logits_b, B)
        if all(r.presence_penalty == 0.0 for r in reqs):
            return m.sample_tokens_batch(logits_b, reqs, self._rngs)
        # Mixed/sampled batch with presence_penalty: sample each conversation individually!
        out = []
        for b, r in enumerate(reqs):
            rng = self._rngs.get(r.req_id)
            out.append(m.sample_token(
                logits_b[b], temperature=r.temperature, top_p=r.top_p, top_k=r.top_k,
                presence_penalty=r.presence_penalty, seen_tokens=r.seen_set, rng=rng,
                force_exchange=True,
            ))
        return out
