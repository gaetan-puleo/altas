"""Ultra-fast PM4-Graph multi-token verification (K=2..6) for speculative decoding on 1 or 2 Strix Halos.

Saturated decode-path verification:
  - Single-pass multi-token Engram (k_f8_6144_n1t{K}r16, asymmetric 54%/46% TP split)
  - Batched 1-dispatch K-token KV copy (k_copy_slot_batch) & 2-KV attention (k_sparse_attn_2kv_batch)
  - Fused GPU k_hc_mean (layers 37..39) & k_router_top6_batch (0 CPU NumPy routing!)
  - Fused k_hc_batch_post_bf16 (0 k_bf16_add_f32 dispatches) & k_reduce_tok_bf16 (replaces ALL Wave 4 k_add_scaled!)
  - Zero-drain overlapped FFN (gr3_gate -> submit -> gr3_sh enqueued immediately behind!)
  - Zero-header exchange_raw() BF16 allreduce + 54%/46% bandwidth-balanced distinct-expert assignment!
"""
import ctypes, math, os, struct, sys, time
import numpy as np
from athena_kfd import MEM_CACHED


class _KfdQueue(ctypes.Structure):
    _fields_ = [
        ("ring", ctypes.c_void_p),
        ("rptr", ctypes.c_void_p),
        ("wptr", ctypes.c_void_p),
        ("doorbell", ctypes.c_void_p),
        ("karg_base", ctypes.c_void_p),
        ("karg_va", ctypes.c_uint64),
        ("put", ctypes.c_uint64),
        ("committed", ctypes.c_uint64),
        ("rmask", ctypes.c_uint32),
        ("koff", ctypes.c_uint32),
        ("karg_sz", ctypes.c_uint32),
        ("open", ctypes.c_int32),
        ("code_dirty", ctypes.c_int32),
        ("st_pgm", ctypes.c_uint64),
        ("st_rsrc1", ctypes.c_uint32),
        ("st_rsrc2", ctypes.c_uint32),
        ("st_rsrc3", ctypes.c_uint32),
        ("st_bx", ctypes.c_uint32),
        ("st_by", ctypes.c_uint32),
        ("st_bz", ctypes.c_uint32),
        ("st_valid", ctypes.c_int32),
    ]


class _KfdKernel(ctypes.Structure):
    _fields_ = [
        ("pgm", ctypes.c_uint64),
        ("pgm_lo", ctypes.c_uint32),
        ("pgm_hi", ctypes.c_uint32),
        ("rsrc1", ctypes.c_uint32),
        ("rsrc2_eff", ctypes.c_uint32),
        ("rsrc3", ctypes.c_uint32),
        ("lds", ctypes.c_uint32),
        ("karg_sz", ctypes.c_uint32),
        ("kcp", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _MoeScratch(ctypes.Structure):
    _fields_ = [
        ("me_w", ctypes.c_void_p), ("me_s", ctypes.c_void_p), ("me_x", ctypes.c_void_p), ("me_y", ctypes.c_void_p),
        ("me_w2", ctypes.c_void_p), ("me_s2", ctypes.c_void_p), ("me_x2", ctypes.c_void_p), ("me_y2", ctypes.c_void_p),
        ("p8_w", ctypes.c_void_p), ("p8_s", ctypes.c_void_p), ("p8_x", ctypes.c_void_p), ("p8_y", ctypes.c_void_p),
        ("p8_t", ctypes.c_void_p),
        ("p8_w2", ctypes.c_void_p), ("p8_s2", ctypes.c_void_p), ("p8_x2", ctypes.c_void_p), ("p8_y2", ctypes.c_void_p),
        ("p8_t2", ctypes.c_void_p),
        ("me_rw", ctypes.c_void_p), ("tok_map", ctypes.c_void_p), ("tok_cnt", ctypes.c_void_p),
        ("va_me_w", ctypes.c_uint64), ("va_me_s", ctypes.c_uint64), ("va_me_x", ctypes.c_uint64), ("va_me_y", ctypes.c_uint64),
        ("va_me_w2", ctypes.c_uint64), ("va_me_s2", ctypes.c_uint64), ("va_me_x2", ctypes.c_uint64), ("va_me_y2", ctypes.c_uint64),
        ("va_p8_w", ctypes.c_uint64), ("va_p8_s", ctypes.c_uint64), ("va_p8_x", ctypes.c_uint64), ("va_p8_y", ctypes.c_uint64), ("va_p8_t", ctypes.c_uint64),
        ("va_p8_w2", ctypes.c_uint64), ("va_p8_s2", ctypes.c_uint64), ("va_p8_x2", ctypes.c_uint64), ("va_p8_y2", ctypes.c_uint64), ("va_p8_t2", ctypes.c_uint64),
        ("va_me_rw", ctypes.c_uint64), ("va_tok_map", ctypes.c_uint64), ("va_tok_cnt", ctypes.c_uint64),
        ("va_xn", ctypes.c_uint64), ("va_eh1", ctypes.c_uint64), ("va_eh3", ctypes.c_uint64),
        ("va_eha", ctypes.c_uint64), ("va_eo", ctypes.c_uint64), ("va_sub", ctypes.c_uint64), ("va_tx_bf16", ctypes.c_uint64),
    ]


_C_MOE_FAST = None
_C_ENG_DEQ = None
_C_ENG_UNPACK = None
_C_DSPARK_MOE = None
try:
    _root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    _fast_so = os.path.join(_root_dir, "build", "libathena_fast.so")
    if os.path.isfile(_fast_so) and os.environ.get("ATHENA_C_FAST", "1") != "0":
        _flib = ctypes.CDLL(_fast_so)
        _cmf = _flib.c_verify_moe_fast
        _cmf.argtypes = [
            ctypes.POINTER(_KfdQueue), ctypes.POINTER(_KfdKernel), ctypes.POINTER(_MoeScratch),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        _cmf.restype = ctypes.c_int32
        _C_MOE_FAST = _cmf
        _ced = _flib.c_engram_deq_f32
        _ced.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        _ced.restype = None
        _C_ENG_DEQ = _ced
        _ceu = _flib.c_engram_unpack_bf16_pair
        _ceu.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        _ceu.restype = None
        _C_ENG_UNPACK = _ceu
        _cdm = _flib.c_dspark_route_and_moe
        _cdm.argtypes = [
            ctypes.POINTER(_KfdQueue), ctypes.POINTER(_KfdKernel), ctypes.POINTER(_MoeScratch),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        _cdm.restype = ctypes.c_int32
        _C_DSPARK_MOE = _cdm
except Exception:
    _C_MOE_FAST = None


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class VerifyRunner:
    """PM4-Graph multi-token decode-path verifier for K = 2..6 tokens."""

    def __init__(self, model, max_k=6):
        self.m = model
        self.g = model.gpu
        self.max_k = max_k
        hp = model.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = model.local_nh, model.local_og, hp["o_lora"], hp["q_lora"]
        K = max_k
        g = self.g

        self.h0 = g.alloc((K, hc, dim), np.float32, MEM_CACHED)
        self.h1 = g.alloc((K, hc, dim), np.float32, MEM_CACHED)
        self.pre0 = g.alloc((K, hc), np.float32, MEM_CACHED)
        self.pre1 = g.alloc((K, hc), np.float32, MEM_CACHED)
        self.post = g.alloc((K, hc), np.float32, MEM_CACHED)
        self.comb = g.alloc((K, hc, hc), np.float32, MEM_CACHED)
        self.rsq = g.alloc(K, np.float32, MEM_CACHED)
        self.hc_part = g.alloc((K, 24, 8), np.float32, MEM_CACHED)

        self.x = g.alloc((K, dim), np.float32, MEM_CACHED)
        self.xn = g.alloc((K, dim), np.float32, MEM_CACHED)
        self.qr = g.alloc((K, ql), np.float32, MEM_CACHED)
        self.qrn = g.alloc((K, ql), np.float32, MEM_CACHED)
        self.q = g.alloc((K, lnh, hd), np.float32, MEM_CACHED)
        self.kv1 = g.alloc((K, hd), np.float32, MEM_CACHED)
        self.kv1n = g.alloc((K, hd), np.float32, MEM_CACHED)
        self.ao = g.alloc((K, lnh, hd), np.float32, MEM_CACHED)
        self.woa = g.alloc((K, log_, ol), np.float32, MEM_CACHED)
        self.sub = g.alloc((K, dim), np.float32, MEM_CACHED)
        self.gate = g.alloc((K, hp["n_routed"]), np.float32, MEM_CACHED)
        self.top_e = g.alloc((K, hp["n_act"]), np.int32, MEM_CACHED)
        self.top_w = g.alloc((K, hp["n_act"]), np.float32, MEM_CACHED)
        self._top_e_mv = memoryview(self.top_e).cast("B")
        self._top_w_mv = memoryview(self.top_w).cast("B")
        self.sh1 = g.alloc((K, model.local_inter), np.float32, MEM_CACHED)
        self.sh3 = g.alloc((K, model.local_inter), np.float32, MEM_CACHED)
        self.sha = g.alloc((K, model.local_inter), np.float32, MEM_CACHED)

        # Multi-token Engram scratch (GPU-resident eng_kv + eng_qk_gpu -> k_engram_gate_batch on GPU, 0 CPU h0 copies!)
        self.eng_in = g.alloc((K, 6144), np.float32, MEM_CACHED)
        self.eng_loc = g.alloc((K, model.eng_ex_n), np.float32, MEM_CACHED)
        self.eng_tx = g.alloc((K, model.eng_ex_n), np.uint16, MEM_CACHED)
        self.eng_rx = g.alloc((K, model.eng_ex_n), np.uint16, MEM_CACHED)
        self._eng_tx_mv = memoryview(self.eng_tx).cast("B")
        self._eng_rx_mv = memoryview(self.eng_rx).cast("B")
        self.eng_kv = g.alloc((K, (hc + 1) * dim), np.float32, MEM_CACHED)
        self._eng_qk_gpu = {}
        for L_i, d_i in enumerate(model.layers):
            if d_i["has_engram"]:
                qb = g.alloc((hc, dim), np.float32, MEM_CACHED)
                qb[:] = d_i["eng_qk"]
                self._eng_qk_gpu[L_i] = qb
        self._has_eng_gate_gpu = ("k_engram_gate_batch" in g.kt)

        # Batched attention index tables [K, idx_stride] built ONCE per verify() for r0, r1, r2!
        self.win_ext = 64
        self.idx_stride = hp["window"] + hp["index_topk"] + 16
        self.idxs_r0 = g.alloc((K, self.idx_stride), np.int32, MEM_CACHED)
        self.idxs_r1 = g.alloc((K, self.idx_stride), np.int32, MEM_CACHED)
        self.idxs_r2 = g.alloc((K, self.idx_stride), np.int32, MEM_CACHED)
        self.n_idxs_r0 = g.alloc(K, np.uint32, MEM_CACHED)
        self.n_idxs_r1 = g.alloc(K, np.uint32, MEM_CACHED)
        self.n_idxs_r2 = g.alloc(K, np.uint32, MEM_CACHED)
        self._cmp_arange = np.arange(hp['window'], hp['window'] + hp['index_topk'] + 16, dtype=np.int32)
        self._cmp_arange_ext = np.arange(hp['window'] + self.win_ext, hp['window'] + self.win_ext + hp['index_topk'] + 16, dtype=np.int32)
        self._ring_2x = np.tile(np.arange(hp['window'], dtype=np.int32), 2)
        self._win_cur_seq = np.arange(hp['window'], hp['window'] + K, dtype=np.int32)
        self._comp_r2_layers = [L_i for L_i, d_i in enumerate(model.layers) if d_i["has_comp"] and d_i["ratio"] > 1]
        self._comp_r2_map = {L_i: ci for ci, L_i in enumerate(self._comp_r2_layers)}
        self._st_kv = g.alloc((max(1, len(self._comp_r2_layers)), K, hd), np.float32, MEM_CACHED)
        self._st_sc = g.alloc((max(1, len(self._comp_r2_layers)), K, hd), np.float32, MEM_CACHED)
        # Batched K-token compressor + indexer scratch (reads comp_wkv/comp_wgate/idx_wk ONCE for all K tokens!)
        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]
        self.ckv = g.alloc((K, hd), np.float32, MEM_CACHED)
        self.csc = g.alloc((K, hd), np.float32, MEM_CACHED)
        self.clat = g.alloc((K, hd), np.float32, MEM_CACHED)
        self.ik = g.alloc((K, ihd), np.float32, MEM_CACHED)
        self.ikn = g.alloc((K, ihd), np.float32, MEM_CACHED)
        self.idx_q = g.alloc((K, inh, ihd), np.float32, MEM_CACHED)
        self.idx_w = g.alloc((K, inh), np.float32, MEM_CACHED)
        self._idx_sc_cap = 0
        self.idx_scores = None
        self.idx_bmax = None
        self.idx_cand = g.alloc((K, hp["cand_topk_blocks"] * hp["cand_block_size"] + 16), np.int32, MEM_CACHED)
        self._last_verify = None

        # Up to 36 parallel expert slots per layer
        MAX_SLOTS = 36
        self.eh1 = g.alloc((MAX_SLOTS, inter), np.float32, MEM_CACHED)
        self.eh3 = g.alloc((MAX_SLOTS, inter), np.float32, MEM_CACHED)
        self.eha = g.alloc((MAX_SLOTS, inter), np.float32, MEM_CACHED)
        self.eo = g.alloc((MAX_SLOTS, dim), np.float32, MEM_CACHED)
        self.me_w = g.alloc(96, np.uint64, MEM_CACHED)
        self.me_s = g.alloc(96, np.uint64, MEM_CACHED)
        self.me_x = g.alloc(96, np.uint64, MEM_CACHED)
        self.me_y = g.alloc(96, np.uint64, MEM_CACHED)
        self.me_w2 = g.alloc(48, np.uint64, MEM_CACHED)
        self.me_s2 = g.alloc(48, np.uint64, MEM_CACHED)
        self.me_x2 = g.alloc(48, np.uint64, MEM_CACHED)
        self.me_y2 = g.alloc(48, np.uint64, MEM_CACHED)
        self.p8_w = g.alloc(72, np.uint64, MEM_CACHED)
        self.p8_s = g.alloc(72, np.uint64, MEM_CACHED)
        self.p8_x = g.alloc(72, np.uint64, MEM_CACHED)
        self.p8_y = g.alloc(72, np.uint64, MEM_CACHED)
        self.p8_t = g.alloc(288, np.uint32, MEM_CACHED)
        self.p8_w2 = g.alloc(36, np.uint64, MEM_CACHED)
        self.p8_s2 = g.alloc(36, np.uint64, MEM_CACHED)
        self.p8_x2 = g.alloc(36, np.uint64, MEM_CACHED)
        self.p8_y2 = g.alloc(36, np.uint64, MEM_CACHED)
        self.p8_t2 = g.alloc(144, np.uint32, MEM_CACHED)
        self.me_rw = g.alloc(MAX_SLOTS, np.float32, MEM_CACHED)
        self.tok_map = g.alloc((K, 8), np.uint32, MEM_CACHED)
        self.tok_cnt = g.alloc(K, np.uint32, MEM_CACHED)
        self._me_w_mv = memoryview(self.me_w).cast("B")
        self._me_s_mv = memoryview(self.me_s).cast("B")
        self._me_x_mv = memoryview(self.me_x).cast("B")
        self._me_y_mv = memoryview(self.me_y).cast("B")
        self._me_w2_mv = memoryview(self.me_w2).cast("B")
        self._me_s2_mv = memoryview(self.me_s2).cast("B")
        self._me_x2_mv = memoryview(self.me_x2).cast("B")
        self._me_y2_mv = memoryview(self.me_y2).cast("B")
        self._p8_w_mv = memoryview(self.p8_w).cast("B")
        self._p8_s_mv = memoryview(self.p8_s).cast("B")
        self._p8_x_mv = memoryview(self.p8_x).cast("B")
        self._p8_y_mv = memoryview(self.p8_y).cast("B")
        self._p8_t_mv = memoryview(self.p8_t).cast("B")
        self._p8_w2_mv = memoryview(self.p8_w2).cast("B")
        self._p8_s2_mv = memoryview(self.p8_s2).cast("B")
        self._p8_x2_mv = memoryview(self.p8_x2).cast("B")
        self._p8_y2_mv = memoryview(self.p8_y2).cast("B")
        self._p8_t2_mv = memoryview(self.p8_t2).cast("B")
        self._me_rw_mv = memoryview(self.me_rw).cast("B")
        self._tok_map_mv = memoryview(self.tok_map).cast("B")
        self._tok_cnt_mv = memoryview(self.tok_cnt).cast("B")
        self._xn_b = self.xn.ctypes.data
        self._e1_b = self.eh1.ctypes.data
        self._e3_b = self.eh3.ctypes.data
        self._ea_b = self.eha.ctypes.data
        self._eo_b = self.eo.ctypes.data
        self._split_moe = (os.environ.get("ATHENA_SPLIT_MOE", "1") != "0")
        self._seq_c = {2: (0, 1), 3: (0, 1, 2), 4: (0, 1, 2, 3)}
        self._has_p8_me = ("k_p8_5120_t2_me" in g.kt and "k_p8_2304_t2_me" in g.kt)

        self.logits = g.alloc((K, model.local_vocab), np.float32, MEM_CACHED)
        self.head_ap = g.alloc((K, model.local_vocab), np.float32, MEM_CACHED)
        self.head_thr = g.alloc((K, 2), np.float32, MEM_CACHED)
        self.tx_bf16 = g.alloc((K, dim), np.uint16, MEM_CACHED)
        self.rx_bf16 = g.alloc((K, dim), np.uint16, MEM_CACHED)
        self._tx_mv = memoryview(self.tx_bf16).cast("B")
        self._rx_mv = memoryview(self.rx_bf16).cast("B")
        self.cap_h = [g.alloc((K, dim), np.float32, MEM_CACHED) for _ in range(3)]

        # Optional n+1 router-lens measurement/prefetch (both default off):
        #   ATHENA_PRED_PROBE=1      -> log prediction accuracy (measurement only)
        #   ATHENA_PREFETCH_LENS=1   -> prefetch cold own-rank predicted experts for layer L+1
        self._probe_measure = os.environ.get("ATHENA_PRED_PROBE", "") not in ("", "0")
        self._pf_lens = os.environ.get("ATHENA_PREFETCH_LENS", "") not in ("", "0")
        self._pf_topk = int(os.environ.get("ATHENA_PF_TOPK", "2"))
        self._pf_max = int(os.environ.get("ATHENA_PF_MAX", "1"))
        self._pf_inflight = int(os.environ.get("ATHENA_PF_INFLIGHT", "8"))
        self._pf_min_layer = int(os.environ.get("ATHENA_PF_MIN_LAYER", "1"))
        self._pf_max_layer = int(os.environ.get("ATHENA_PF_MAX_LAYER", "39"))
        self._pf_skip = {int(x) for x in os.environ.get("ATHENA_PF_SKIP_LAYERS", "").split(",") if x.strip()}
        self._pf_min_votes = int(os.environ.get("ATHENA_PF_MIN_VOTES", "1"))
        self._pf_allow_evict = os.environ.get("ATHENA_PF_ALLOW_EVICT", "0") not in ("", "0")
        self._probe = self._probe_measure
        self._probe_prev = None
        self._probe_stats = None
        self._probe_calls = 0
        n_routed = hp["n_routed"]; n_act = hp["n_act"]
        if self._probe:
            self._probe_xn = g.alloc((K, dim), np.float32, MEM_CACHED)
            self._probe_gate = g.alloc((K, n_routed), np.float32, MEM_CACHED)
            self._probe_e = g.alloc((K, n_act), np.int32, MEM_CACHED)
            self._probe_w = g.alloc((K, n_act), np.float32, MEM_CACHED)
            self._probe_e_mv = memoryview(self._probe_e).cast("B")
            self._probe_w_mv = memoryview(self._probe_w).cast("B")
            self._probe_hist = {}
            self._probe_sp = {}  # target_L -> (preds_tok, c1, c6, c_hi)
            self._probe_stats = {
                "calls": 0,
                # FATE confidence-gated d=1: th -> [all_sub, all_hit, L28_sub, L28_hit]
                "fate": {th: [0, 0, 0, 0] for th in (0.0, 0.30, 0.35, 0.40, 0.45)},
                "cold_all": 0, "cold_L28": 0,
                # SP-MoE (DSpark hidden -> target L in 35..39): L -> [tok_n, r6, t1in, cold, c1_sub, c1_hit, c6_sub, c6_hit, chi_sub, chi_hit]
                "sp": {L_i: [0] * 10 for L_i in (35, 36, 37, 38, 39)},
            }
        if self._pf_lens:
            self._pf_pred_xn = g.alloc((K, dim), np.float32, MEM_CACHED)
            self._pf_pred_gate = g.alloc((K, n_routed), np.float32, MEM_CACHED)
            self._pf_pred_e = g.alloc((K, n_act), np.int32, MEM_CACHED)
            self._pf_pred_w = g.alloc((K, n_act), np.float32, MEM_CACHED)
            self._pf_pred_e_mv = memoryview(self._pf_pred_e).cast("B")

        self.pos_buf = g.alloc(K, np.uint32, MEM_CACHED)
        self._pos_buf_mv = memoryview(self.pos_buf).cast("B")
        self._comp_layers = [L_i for L_i, d_i in enumerate(model.layers) if d_i["has_comp"]]
        self._graphs = {}
        self._gr_head_greedy = {}
        # Pre-bind C warm-hit MoE fastpath structs (0.06 ms across 40 layers vs 6.0 ms Python!)
        self._c_moe_ok = False
        if _C_MOE_FAST is not None and self._has_p8_me and model.world > 1 and "k_reduce_tok_bf16" in g.kernels:
            knames = (
                "k_mxfp4_w1w3_me", "k_mxfp4_w2_me",
                "k_p8_5120_t2_me", "k_p8_5120_t3_me", "k_p8_5120_t4_me",
                "k_p8_2304_t2_me", "k_p8_2304_t3_me", "k_p8_2304_t4_me",
                "k_swiglu_me", "k_reduce_tok_bf16",
            )
            if all(kn in g.kernels for kn in knames):
                self._c_ks = (_KfdKernel * 10)()
                for idx_k, kn in enumerate(knames):
                    kk = g.kernels[kn]
                    self._c_ks[idx_k] = _KfdKernel(
                        kk.pgm, kk.pgm_lo, kk.pgm_hi, kk.rsrc1, kk.rsrc2_eff, kk.rsrc3,
                        kk.lds, kk.kernarg_size, kk.kcp, 0,
                    )
                self._c_q = _KfdQueue(
                    ring=g._ring_va,
                    rptr=g._gart_va,
                    wptr=g._gart_va + 64,
                    doorbell=ctypes.addressof(g._doorbell),
                    karg_base=g._karg_va,
                    karg_va=g._karg_va,
                    put=0, committed=0,
                    rmask=g._rmask, koff=0, karg_sz=g._karg_sz,
                    open=0, code_dirty=0,
                    st_pgm=0, st_rsrc1=0, st_rsrc2=0, st_rsrc3=0, st_bx=0, st_by=0, st_bz=0, st_valid=0,
                )
                self._c_ms = _MoeScratch(
                    me_w=self.me_w.ctypes.data, me_s=self.me_s.ctypes.data, me_x=self.me_x.ctypes.data, me_y=self.me_y.ctypes.data,
                    me_w2=self.me_w2.ctypes.data, me_s2=self.me_s2.ctypes.data, me_x2=self.me_x2.ctypes.data, me_y2=self.me_y2.ctypes.data,
                    p8_w=self.p8_w.ctypes.data, p8_s=self.p8_s.ctypes.data, p8_x=self.p8_x.ctypes.data, p8_y=self.p8_y.ctypes.data,
                    p8_t=self.p8_t.ctypes.data,
                    p8_w2=self.p8_w2.ctypes.data, p8_s2=self.p8_s2.ctypes.data, p8_x2=self.p8_x2.ctypes.data, p8_y2=self.p8_y2.ctypes.data,
                    p8_t2=self.p8_t2.ctypes.data,
                    me_rw=self.me_rw.ctypes.data, tok_map=self.tok_map.ctypes.data, tok_cnt=self.tok_cnt.ctypes.data,
                    va_me_w=self.me_w.ctypes.data, va_me_s=self.me_s.ctypes.data, va_me_x=self.me_x.ctypes.data, va_me_y=self.me_y.ctypes.data,
                    va_me_w2=self.me_w2.ctypes.data, va_me_s2=self.me_s2.ctypes.data, va_me_x2=self.me_x2.ctypes.data, va_me_y2=self.me_y2.ctypes.data,
                    va_p8_w=self.p8_w.ctypes.data, va_p8_s=self.p8_s.ctypes.data, va_p8_x=self.p8_x.ctypes.data, va_p8_y=self.p8_y.ctypes.data, va_p8_t=self.p8_t.ctypes.data,
                    va_p8_w2=self.p8_w2.ctypes.data, va_p8_s2=self.p8_s2.ctypes.data, va_p8_x2=self.p8_x2.ctypes.data, va_p8_y2=self.p8_y2.ctypes.data, va_p8_t2=self.p8_t2.ctypes.data,
                    va_me_rw=self.me_rw.ctypes.data, va_tok_map=self.tok_map.ctypes.data, va_tok_cnt=self.tok_cnt.ctypes.data,
                    va_xn=self.xn.ctypes.data, va_eh1=self.eh1.ctypes.data, va_eh3=self.eh3.ctypes.data,
                    va_eha=self.eha.ctypes.data, va_eo=self.eo.ctypes.data, va_sub=self.sub.ctypes.data, va_tx_bf16=self.tx_bf16.ctypes.data,
                )
                self._c_hit_eids = np.empty(48, dtype=np.int32)
                self._c_moe_ok = True
        self._hot_owner_py = [model.hot_owner[L].tolist() for L in range(hp["n_layers"])] if getattr(model, "hot_owner", None) is not None else None

    def _pf_submit(self, target_L, preds_flat, K, n_act):
        """Submit bounded async NVMe prefetch for cold, own-rank experts predicted for target_L."""
        if not self._pf_lens:
            return
        m = self.m
        if target_L < self._pf_min_layer or target_L > self._pf_max_layer or target_L in self._pf_skip:
            return
        votes = {}
        for ti in range(K):
            base = ti * n_act
            for eid in preds_flat[base:base + min(self._pf_topk, n_act)]:
                votes[int(eid)] = votes.get(int(eid), 0) + 1
        if not votes:
            return
        m._reap_prefetches()
        own = m.hot_owner[target_L] if getattr(m, "hot_owner", None) is not None else None
        n_sub = 0
        for eid, v in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
            if n_sub >= self._pf_max or v < self._pf_min_votes:
                break
            if m.world > 1:
                owner = int(own[eid]) if own is not None and eid < len(own) else (eid % m.world)
                if owner != m.rank:
                    continue
            key = (target_L, eid)
            if key in m.exp_cache or key in m._prefetch_futs:
                continue
            if len(m._prefetch_futs) >= self._pf_inflight:
                break
            if m._cache_is_full() and not self._pf_allow_evict:
                break
            sl = m._acquire_expert_slot()
            fut = m.io_pool.submit(m._fill_expert_slot, target_L, eid, sl)
            m._prefetch_futs[key] = (sl, fut)
            m._pf_lens_keys.add(key)
            m.pf_lens_submits = getattr(m, "pf_lens_submits", 0) + 1
            n_sub += 1

    def _probe_sp_start(self, K, n_act, rt_sc_bits):
        """SP-MoE probe: project DSpark's draft hidden states (dspark.x[:K]) through target layers 35..39 routers BEFORE Layer 0."""
        m = self.m; g = self.g; hp = m.hp
        self._probe_sp.clear()
        ds = getattr(m, "dspark", None)
        if ds is None or not getattr(ds, "loaded", False) or K > ds.block_size:
            return
        dim = hp["dim"]; n_routed = hp["n_routed"]; eps_bits = _fbits(hp["norm_eps"])
        nb = K * n_act * 4; fmt_e = f"<{K * n_act}i"; fmt_w = f"<{K * n_act}f"
        def _is_own(target_L, eid):
            if m.world <= 1: return True
            o = m.hot_owner[target_L] if getattr(m, "hot_owner", None) is not None else None
            return (int(o[eid]) if o is not None and eid < len(o) else (eid % m.world)) == m.rank
        for tL in (35, 36, 37, 38, 39):
            dn = m.layers[tL]
            g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [ds.x, dn["ffn_norm"], self._probe_xn, dim, eps_bits])
            g.barrier()
            g.launch(f"k_bf16_gemv_t{K}", ((n_routed + 3) // 4, 1, 1), (128, 1, 1),
                     [dn["gate_w"], self._probe_xn, self._probe_gate, n_routed, dim])
            g.barrier()
            g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1),
                     [self._probe_gate, dn["gate_b_gpu"], self._probe_e, self._probe_w, rt_sc_bits])
            fence = g.submit(); g.wait(fence)
            pe = struct.unpack(fmt_e, self._probe_e_mv[:nb])
            pw = struct.unpack(fmt_w, self._probe_w_mv[:nb])
            preds_tok = [pe[ti * n_act:(ti + 1) * n_act] for ti in range(K)]
            c1, c6, chi = set(), set(), set()
            for ti in range(K):
                b = ti * n_act
                e0 = pe[b]
                if _is_own(tL, e0) and (tL, e0) not in m.exp_cache:
                    c1.add(e0)
                    if pw[b] >= 0.35:
                        chi.add(e0)
                for k_i in range(n_act):
                    ek = pe[b + k_i]
                    if _is_own(tL, ek) and (tL, ek) not in m.exp_cache:
                        c6.add(ek)
            self._probe_sp[tL] = (preds_tok, c1, c6, chi)

    def _probe_layer(self, L, K, te_flat, n_act, rt_sc_bits):
        """Measure FATE confidence-gated cold precision (d=1) + SP-MoE (DSpark -> L35..39) accuracy."""
        m = self.m; g = self.g; hp = m.hp
        actual = [te_flat[ti * n_act:(ti + 1) * n_act] for ti in range(K)]
        actual_all = set(te_flat)
        def _is_own(target_L, eid):
            if m.world <= 1: return True
            o = m.hot_owner[target_L] if getattr(m, "hot_owner", None) is not None else None
            return (int(o[eid]) if o is not None and eid < len(o) else (eid % m.world)) == m.rank
        actual_cold_own = {e for e in actual_all if _is_own(L, e) and (L, e) not in m.exp_cache}
        st = self._probe_stats
        # Check SP-MoE predictions for L in 35..39
        sp_p = self._probe_sp.pop(L, None)
        if sp_p is not None:
            preds_tok, c1, c6, chi = sp_p
            row = st["sp"][L]
            for ti in range(K):
                aset = set(actual[ti]); p = preds_tok[ti]
                row[0] += 1; row[1] += len(set(p[:6]) & aset); row[2] += int(p[0] in aset)
            row[3] += len(actual_cold_own)
            row[4] += len(c1); row[5] += len(c1 & actual_cold_own)
            row[6] += len(c6); row[7] += len(c6 & actual_cold_own)
            row[8] += len(chi); row[9] += len(chi & actual_cold_own)
        # Check FATE confidence-gated d=1 predictions
        pend = self._probe_hist.pop(L, None)
        if pend is not None:
            st["cold_all"] += len(actual_cold_own)
            if L >= 28:
                st["cold_L28"] += len(actual_cold_own)
            for th, cset in pend.items():
                fr = st["fate"][th]
                nh = len(cset & actual_cold_own)
                fr[0] += len(cset); fr[1] += nh
                if L >= 28:
                    fr[2] += len(cset); fr[3] += nh
        if L + 1 >= hp["n_layers"]:
            return
        dim = hp["dim"]; n_routed = hp["n_routed"]; eps_bits = _fbits(hp["norm_eps"])
        nb = K * n_act * 4; fmt_e = f"<{K * n_act}i"; fmt_w = f"<{K * n_act}f"
        tL = L + 1; dn = m.layers[tL]
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, dn["ffn_norm"], self._probe_xn, dim, eps_bits])
        g.barrier()
        g.launch(f"k_bf16_gemv_t{K}", ((n_routed + 3) // 4, 1, 1), (128, 1, 1),
                 [dn["gate_w"], self._probe_xn, self._probe_gate, n_routed, dim])
        g.barrier()
        g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1),
                 [self._probe_gate, dn["gate_b_gpu"], self._probe_e, self._probe_w, rt_sc_bits])
        fence = g.submit(); g.wait(fence)
        pe = struct.unpack(fmt_e, self._probe_e_mv[:nb])
        pw = struct.unpack(fmt_w, self._probe_w_mv[:nb])
        by_th = {th: set() for th in (0.0, 0.30, 0.35, 0.40, 0.45)}
        for ti in range(K):
            b = ti * n_act
            for k_i in range(n_act):
                ek = pe[b + k_i]; wk = pw[b + k_i]
                if not (_is_own(tL, ek) and (tL, ek) not in m.exp_cache):
                    continue
                if k_i == 0:
                    by_th[0.0].add(ek)
                for th in (0.30, 0.35, 0.40, 0.45):
                    if wk >= th:
                        by_th[th].add(ek)
        self._probe_hist[tL] = by_th

    def _probe_report(self):
        """Print FATE confidence-gated cold precision & SP-MoE (DSpark -> L35..39) summary."""
        st = self._probe_stats; m = self.m
        ca = max(1, st["cold_all"]); c28 = max(1, st["cold_L28"])
        fparts = []
        for th in (0.0, 0.30, 0.35, 0.40, 0.45):
            a_s, a_h, l_s, l_h = st["fate"][th]
            fparts.append(f"w>={th:.2f}:all={a_h}/{a_s}({(a_h/a_s*100) if a_s else 0:.0f}%p,{a_h/ca*100:.0f}%r)"
                          f"/L28+={l_h}/{l_s}({(l_h/l_s*100) if l_s else 0:.0f}%p,{l_h/c28*100:.0f}%r)")
        sparts = []
        for L_i in (35, 36, 37, 38, 39):
            r = st["sp"][L_i]
            if not r[0]: continue
            ct = max(1, r[3])
            sparts.append(f"L{L_i}:r6={r[1]/(r[0]*6):.2f},t1={r[2]/r[0]:.2f},cold={r[3]},"
                          f"c1={r[5]}/{r[4]}({(r[5]/r[4]*100) if r[4] else 0:.0f}%p),"
                          f"c6={r[7]}/{r[6]}({(r[7]/r[6]*100) if r[6] else 0:.0f}%p,{r[7]/ct*100:.0f}%r),"
                          f"hi={r[9]}/{r[8]}({(r[9]/r[8]*100) if r[8] else 0:.0f}%p)")
        print(f"[predprobe rank {m.rank}] calls={st['calls']} cold={st['cold_all']}(L28+={st['cold_L28']}) | "
              + " ".join(fparts) + " || SP-MoE " + " ".join(sparts), file=sys.stderr, flush=True)

    def _fp8_k(self, wb_tup, x_buf, y_buf, K, grouped=False, ys=None):
        w, rows, k = wb_tup
        grp = "g1024" if (grouped and k == 4096) else ""
        xs = (rows // 1024) * k if (grouped and k == 4096) else k
        kn = f"k_f8_{k}_n1t{K}r16{grp}"
        grid = ((rows + 15) // 16, 1, 1)
        blk = (32 * ((k + 511) // 512), 1, 1)
        self.g.launch(kn, grid, blk, [w, x_buf, y_buf, rows, k, xs, ys if ys is not None else rows] + list(range(K)))

    def _build_graphs(self, K, fast_ctx=True, fused_attn=True):
        """Record PM4 Graphs per layer + head Graph for token count K & context regime.
        When fused_attn=True (VerifyRunner), fuses ALL attention dispatches (HC_attn + QKV + RoPE + KV copy +
        2-KV sparse attn + inv RoPE + Wo + bf16) into 1 single PM4 graph (`gr_attn_full`) for the 32 non-comp/idx layers.
        When fused_attn=False (BatchRunner B>=2 multi-slot), keeps gr1 (pre-RoPE) and gr2 (Wo+bf16) split."""
        m = self.m; g = self.g; hp = m.hp
        ckv_key = tuple(id(m.layers[cL]["comp_kv_cache"]) for cL in self._comp_layers)
        gkey = (K, bool(fast_ctx), bool(fused_attn), ckv_key)
        if gkey in self._graphs:
            return self._graphs[gkey]
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        ql = hp["q_lora"]; R, W = m.rank, m.world
        lnh, win = m.local_nh, hp["window"]
        split_at = win + self.win_ext
        lim_bits = _fbits(hp["swiglu_limit"])
        eps_bits = _fbits(hp["norm_eps"])
        hc_eps_bits = _fbits(hp["hc_eps"])
        rt_sc_bits = _fbits(hp["route_scale"])
        attn_scale = _fbits(hd ** -0.5)
        n_k = K * dim
        layer_grs = []
        cur_ckv = None

        for L, d in enumerate(m.layers):
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            if d["has_comp"]:
                cur_ckv = d["comp_kv_cache"]
            ckv_ptr = cur_ckv if (use_cmp and cur_ckv is not None) else d["win_kv"]
            if ratio == 0:
                ix_b, ni_b = self.idxs_r0, self.n_idxs_r0
            elif fast_ctx and ratio > 1:
                ix_b, ni_b = self.idxs_r2, self.n_idxs_r2
            else:
                ix_b, ni_b = self.idxs_r1, self.n_idxs_r1

            need_mid = bool(d["has_comp"] or (d["has_idx"] and not fast_ctx))

            def _emit_pre():
                if L in (37, 38, 39):
                    g.launch("k_hc_mean", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h0, self.cap_h[L - 37], dim])
                g.launch(f"k_f32_gemv_sk8_t{K}", (24, 8, 1), (128, 1, 1), [d["hc_attn_fn"], self.h0, self.hc_part, 24, hc * dim])
                g.launch("k_vec_ss_batch", (K, 1, 1), (256, 1, 1), [self.h0, self.rsq, hc * dim, eps_bits])
                g.launch("k_hc_batch_pre", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
                g.barrier()
                g.launch("k_hc_sinkhorn_sk8", (K, 1, 1), (32, 1, 1),
                         [self.hc_part, self.rsq, d["hc_attn_scale"], d["hc_attn_base"], self.pre1, self.post, self.comb, hc_eps_bits])
                g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, d["attn_norm"], self.xn, dim, eps_bits])
                g.barrier()
                self._fp8_k(d["wq_a"], self.xn, self.qr, K)
                self._fp8_k(d["wkv"], self.xn, self.kv1, K)
                g.barrier()
                g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.qr, d["q_norm"], self.qrn, ql, eps_bits])
                g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.kv1, d["kv_norm"], self.kv1n, hd, eps_bits])
                g.barrier()
                self._fp8_k(d["wq_b"], self.qrn, self.q, K)
                if fused_attn:
                    g.barrier()
                    g.launch("k_rope_multi", (1, K, 1), (32, 1, 1), [self.kv1n, ct, st, 1, hd, hp["rope_dim"], self.pos_buf, 0])
                    g.launch("k_rope_multi", (lnh, K, 1), (32, 1, 1), [self.q, ct, st, lnh, hd, hp["rope_dim"], self.pos_buf, 0])
                    g.barrier()
                    g.launch("k_copy_slot_batch", (2, K, 1), (256, 1, 1), [self.kv1n, d["win_kv"], win, 0x7fffffff, hd])

            def _emit_post():
                if fused_attn:
                    g.barrier()
                    g.launch("k_sparse_attn_2kv_batch", (lnh, K, 1), (256, 1, 1),
                             [self.q, d["win_kv"], ckv_ptr, d["attn_sink"], ix_b, ni_b, self.ao, lnh, self.idx_stride, split_at, attn_scale])
                    g.barrier()
                    g.launch("k_rope_multi", (lnh, K, 1), (32, 1, 1), [self.ao, ct, st, lnh, hd, hp["rope_dim"], self.pos_buf, 1])
                    g.barrier()
                self._fp8_k(d["wo_a"], self.ao, self.woa, K, grouped=True)
                g.barrier()
                self._fp8_k(d["wo_b"], self.woa, self.sub, K, grouped=False)
                if W > 1:
                    g.barrier()
                    g.launch("k_f32_to_bf16", ((n_k + 511) // 512, 1, 1), (256, 1, 1), [self.sub, self.tx_bf16, n_k])

            if fused_attn and not need_mid:
                g.graph_begin()
                _emit_pre()
                _emit_post()
                gr1 = g.graph_end()
                gr2 = None
            else:
                g.graph_begin()
                _emit_pre()
                gr1 = g.graph_end()
                g.graph_begin()
                _emit_post()
                gr2 = g.graph_end()

            # Graph 3a: Fused k_hc_batch_post_bf16 + HC_ffn + Sinkhorn + ffn_norm + gate_tK + GPU k_router_top6_batch!
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.tx_bf16, self.rx_bf16) if R == 0 else (self.rx_bf16, self.tx_bf16)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, K, 1), (256, 1, 1), [a_bf, b_bf, self.h0, self.post, self.comb, self.h1, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.sub, self.h0, self.post, self.comb, self.h1, dim])
            g.barrier()
            g.launch(f"k_f32_gemv_sk8_t{K}", (24, 8, 1), (128, 1, 1), [d["hc_ffn_fn"], self.h1, self.hc_part, 24, hc * dim])
            g.launch("k_vec_ss_batch", (K, 1, 1), (256, 1, 1), [self.h1, self.rsq, hc * dim, eps_bits])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h1, self.pre1, self.x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (K, 1, 1), (32, 1, 1),
                     [self.hc_part, self.rsq, d["hc_ffn_scale"], d["hc_ffn_base"], self.pre0, self.post, self.comb, hc_eps_bits])
            g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, d["ffn_norm"], self.xn, dim, eps_bits])
            g.barrier()
            g.launch(f"k_bf16_gemv_t{K}", ((hp["n_routed"] + 3) // 4, 1, 1), (128, 1, 1), [d["gate_w"], self.xn, self.gate, hp["n_routed"], dim])
            g.barrier()
            g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1), [self.gate, d["gate_b_gpu"], self.top_e, self.top_w, rt_sc_bits])
            gr3_gate = g.graph_end()

            # Graph 3b: Shared experts (overlapped with CPU balanced-assign + MoE packing!)
            g.graph_begin()
            self._fp8_k(d["sh_w1"], self.xn, self.sh1, K)
            self._fp8_k(d["sh_w3"], self.xn, self.sh3, K)
            g.barrier()
            n_sh = K * m.local_inter
            g.launch("k_swiglu", ((n_sh + 255) // 256, 1, 1), (256, 1, 1), [self.sh1, self.sh3, self.sha, n_sh, lim_bits, _fbits(1.0)])
            g.barrier()
            self._fp8_k(d["sh_w2"], self.sha, self.sub, K)
            if self._pf_lens and L + 1 < hp["n_layers"]:
                # n+1 router-lens prediction graph piggybacked on shared-expert graph (no CPU sync before MoE launch!)
                dn = m.layers[L + 1]
                g.barrier()
                g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, dn["ffn_norm"], self._pf_pred_xn, dim, eps_bits])
                g.barrier()
                g.launch(f"k_bf16_gemv_t{K}", ((hp["n_routed"] + 3) // 4, 1, 1), (128, 1, 1),
                         [dn["gate_w"], self._pf_pred_xn, self._pf_pred_gate, hp["n_routed"], dim])
                g.barrier()
                g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1),
                         [self._pf_pred_gate, dn["gate_b_gpu"], self._pf_pred_e, self._pf_pred_w, rt_sc_bits])
            g.barrier()
            gr3_sh = g.graph_end()

            # Graph 4: Fused k_hc_batch_post_bf16(ffn)
            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.tx_bf16, self.rx_bf16) if R == 0 else (self.rx_bf16, self.tx_bf16)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, K, 1), (256, 1, 1), [a_bf, b_bf, self.h1, self.post, self.comb, self.h0, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.sub, self.h1, self.post, self.comb, self.h0, dim])
            gr4 = g.graph_end()

            layer_grs.append((gr1, gr2, gr3_gate, gr3_sh, gr4))

        # Head Graph (full exact BF16 logits for T>0 sampling): HC_pre + final_norm + k_bf16_gemv_t{K}(head_w)
        g.graph_begin()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
        g.barrier()
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, m.final_norm, self.xn, dim, eps_bits])
        g.barrier()
        g.launch(f"k_bf16_gemv_t{K}", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [m.head_w, self.xn, self.logits, m.local_vocab, dim])
        gr_head = g.graph_end()

        # Greedy Head Graph (100% bit-exact Cauchy-Schwarz 6-bit screen + exact BF16 s2 + fused argmax: ~1.4 ms vs 3.0 ms!)
        if K not in self._gr_head_greedy and hasattr(m, "head_i6") and f"k_head_i6_s1_t{K}" in g.kt:
            rpw6 = 2 if K >= 3 else 1
            g.graph_begin()
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
            g.barrier()
            g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, m.final_norm, self.xn, dim, eps_bits])
            g.barrier()
            g.launch(f"k_head_i6_s1_t{K}", ((m.local_vocab + 4 * rpw6 - 1) // (4 * rpw6), 1, 1), (128, 1, 1),
                     [m.head_i6, m.head_sc6, self.xn, self.head_ap, m.local_vocab, dim])
            g.barrier()
            g.launch("k_head_thr", (K, 1, 1), (256, 1, 1),
                     [self.head_ap, m.head_bd6, self.xn, self.head_thr, m.local_vocab, dim, 0])
            g.barrier()
            g.launch("k_head_i6_s2", ((m.local_vocab + 3) // 4, K, 1), (128, 1, 1),
                     [m.head_w, self.xn, self.head_ap, m.head_bd6, self.head_thr, self.logits, m.local_vocab, dim])
            g.barrier()
            g.launch("k_argmax_batch", (K, 1, 1), (256, 1, 1), [self.logits, m.s_am_id, m.s_am_val, m.local_vocab])
            self._gr_head_greedy[K] = g.graph_end()

        self._graphs[gkey] = (layer_grs, gr_head)
        return layer_grs, gr_head

    def _assign_distinct_balanced(self, L, all_eids_sorted):
        """Deterministic 54%/46% expert ownership respecting disjoint `hot_owner[L]` (zero cross-batch SSD thrashing!).
        Only dynamically balances experts without a pinned hot_owner (< 0). Both ranks compute identical results."""
        m = self.m
        if m.world == 1:
            return {e: 0 for e in all_eids_sorted}
        ho = self._hot_owner_py[L] if self._hot_owner_py is not None else m.hot_owner[L]
        r0 = []; r1 = []
        free0 = []; free1 = []
        for e in all_eids_sorted:
            p = ho[e]
            if p >= 0:
                (r0 if p == 0 else r1).append(e)
            else:
                (free0 if (e & 1) == 0 else free1).append(e)
        n_tot = len(all_eids_sorted)
        target_r0 = n_tot // 2
        # Only rebalance unpinned experts so cached experts NEVER move to the peer and trigger SSD misses!
        while len(r0) + len(free0) > target_r0 + 1 and free0:
            free1.append(free0.pop())
        while len(r0) + len(free0) < target_r0 and free1:
            free0.append(free1.pop())
        who = {e: 0 for e in r0}
        for e in free0: who[e] = 0
        for e in r1: who[e] = 1
        for e in free1: who[e] = 1
        return who

    def verify(self, token_ids, profile=False, full_logits=False, is_prefill=False):
        """Verify K (2..6) tokens in ONE saturated PM4-Graph shared-weight pass.
        Stages speculative KVs into win_kv[win : win + K] so every token sees the EXACT 128-key
        causal sliding window (0 future-token leaks, 0 lost keys). Call commit(new_pos) afterwards."""
        from model import E4M3, EXP2_E8M0
        m = self.m; g = self.g; hp = m.hp
        K = len(token_ids)
        pos0 = m.pos
        if pos0 + K + 64 > 4000:
            m.ensure_kv_capacity(pos0 + K + 64)
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, win = m.local_nh, hp["window"]
        split_at = win + self.win_ext
        lim_bits = _fbits(hp["swiglu_limit"])
        attn_scale = _fbits(hd ** -0.5)
        fast_ctx = (pos0 + K <= hp["index_topk"])
        layer_grs, gr_head = self._build_graphs(K, fast_ctx=fast_ctx)
        nb_ar = K * dim * 2
        tx_ar = self._tx_mv[:nb_ar]; rx_ar = self._rx_mv[:nb_ar]
        struct.pack_into(f"<{K}I", self._pos_buf_mv, 0, *(pos0 + ti for ti in range(K)))

        # Snapshot ratio=2 compressor staging buffers so commit() can restore exact state on rejection
        st_bak = {L: (m.layers[L]["comp_kv_st"].copy(), m.layers[L]["comp_sc_st"].copy()) for L in self._comp_r2_layers}
        st_snaps = {}

        if os.environ.get("ATHENA_PROFILE") == "1":
            profile = True
        T = {"engram": 0.0, "read": 0.0, "attn": 0.0, "comp_idx": 0.0, "ffn_sh": 0.0, "moe": 0.0,
             "allred": 0.0, "gpu_ar1": 0.0, "net_ar1": 0.0, "gpu_ar2": 0.0, "net_ar2": 0.0, "head": 0.0}
        eng_all = [m.engram_hasher.step(tid) for tid in token_ids]
        if not hasattr(m, "_eng_layers"):
            m._eng_layers = [Li for Li, di in enumerate(m.layers) if di["has_engram"]]
        eng_hids = {eL: np.stack([eng_all[ti][m.layers[eL]["eng_idx"]] for ti in range(K)], axis=0) for eL in m._eng_layers}
        m._engram_prefetch_start([(eL, eng_hids[eL]) for eL in m._eng_layers])
        emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
        self.h0[:K] = emb[:, None, :]
        self.pre0[:K] = 0.0; self.pre0[:K, 0] = 1.0

        # Build exact causal window indices using zero-alloc ring slices
        w_ixs = []
        w_mask = win - 1
        for ti in range(K):
            p_i = pos0 + ti
            lo_w = max(0, p_i - win + 1)
            n_past = max(0, pos0 - lo_w)
            n_cur = ti + 1
            nw = n_past + n_cur
            if n_past > 0:
                s_lo = lo_w & w_mask
                past_sl = self._ring_2x[s_lo:s_lo + n_past]
                self.idxs_r0[ti, :n_past] = past_sl
                self.idxs_r0[ti, n_past:nw] = self._win_cur_seq[:n_cur]
            else:
                self.idxs_r0[ti, :n_cur] = self._win_cur_seq[:n_cur]
            self.n_idxs_r0[ti] = nw
            w_ixs.append(nw)
        if fast_ctx:
            for ti in range(K):
                p_i = pos0 + ti; nw = w_ixs[ti]
                c1 = p_i + 1
                self.idxs_r1[ti, :nw] = self.idxs_r0[ti, :nw]
                self.idxs_r1[ti, nw:nw + c1] = self._cmp_arange_ext[:c1]
                self.n_idxs_r1[ti] = nw + c1
                c2 = (p_i + 1) // 2
                self.idxs_r2[ti, :nw] = self.idxs_r0[ti, :nw]
                if c2 > 0:
                    self.idxs_r2[ti, nw:nw + c2] = self._cmp_arange_ext[:c2]
                self.n_idxs_r2[ti] = nw + c2
        else:
            for ti in range(K):
                nw = w_ixs[ti]
                self.idxs_r1[ti, :nw] = self.idxs_r0[ti, :nw]
                self.n_idxs_r1[ti] = nw

        shared_comp_kv = None
        shared_idx_k = None; shared_idx_ks = None
        shared_topk = [np.empty(0, np.int32) for _ in range(K)]
        shared_cand = [None] * K
        n_act = hp["n_act"]
        rt_fmt_e = f"<{K * n_act}i"
        rt_fmt_w = f"<{K * n_act}f"
        rt_nb = K * n_act * 4
        if not is_prefill:
            m._begin_decode_step_cache()
        rt_sc_bits = _fbits(hp["route_scale"])
        if self._probe_measure:
            self._probe_hist.clear()
            self._probe_stats["calls"] += 1
            if not is_prefill:
                self._probe_sp_start(K, n_act, rt_sc_bits)

        for L, (d, (gr1, gr2, gr3_gate, gr3_sh, gr4)) in enumerate(zip(m.layers, layer_grs)):
            # 0. Single-pass multi-token Engram
            if d["has_engram"]:
                t0 = time.perf_counter()
                hids_all = eng_hids[L]
                rows_all = m._engram_fetch_rows(d, hids_all, tag=8600 + L, L=L)
                es_all = np.ascontiguousarray(d["eng_es"][hids_all])
                if _C_ENG_DEQ is not None and rows_all.flags["C_CONTIGUOUS"]:
                    _C_ENG_DEQ(rows_all.ctypes.data, es_all.ctypes.data, E4M3.ctypes.data, EXP2_E8M0.ctypes.data, self.eng_in.ctypes.data, K)
                else:
                    for ti in range(K):
                        deq = E4M3[rows_all[ti]].reshape(24, 8, 32) * EXP2_E8M0[es_all[ti]][:, :, None]
                        self.eng_in[ti] = deq.reshape(-1)
                if m.world > 1:
                    self._fp8_k(d["eng_wkv"], self.eng_in, self.eng_loc, K, ys=m.eng_ex_n)
                    g.barrier()
                    ne_tot = K * m.eng_ex_n
                    g.launch("k_f32_to_bf16", ((ne_tot + 511) // 512, 1, 1), (256, 1, 1), [self.eng_loc, self.eng_tx, ne_tot])
                    g.finish()
                    nb_e = ne_tot * 2
                    m.link.exchange_raw(self._eng_tx_mv[:nb_e], self._eng_rx_mv[:nb_e])
                    en = m.eng_ex_n; en1 = (hc + 1) * dim - en
                    if _C_ENG_UNPACK is not None:
                        lo_p, hi_p = (self.eng_tx.ctypes.data, self.eng_rx.ctypes.data) if m.rank == 0 else (self.eng_rx.ctypes.data, self.eng_tx.ctypes.data)
                        _C_ENG_UNPACK(lo_p, hi_p, self.eng_kv.ctypes.data, K, m.eng_ex_n, en, en1)
                    else:
                        tx_f = (self.eng_tx[:K].astype(np.uint32) << 16).view(np.float32)
                        rx_f = (self.eng_rx[:K].astype(np.uint32) << 16).view(np.float32)
                        if m.rank == 0:
                            self.eng_kv[:K, :en] = tx_f[:, :en]
                            self.eng_kv[:K, en:] = rx_f[:, :en1]
                        else:
                            self.eng_kv[:K, :en] = rx_f[:, :en]
                            self.eng_kv[:K, en:] = tx_f[:, :en1]
                else:
                    self._fp8_k(d["eng_wkv"], self.eng_in, self.eng_loc, K)
                    if not self._has_eng_gate_gpu:
                        g.finish()
                        self.eng_kv[:K] = self.eng_loc[:K]
                    else:
                        g.barrier()
                if self._has_eng_gate_gpu:
                    kv_g = self.eng_kv if m.world > 1 else self.eng_loc
                    g.launch("k_engram_gate_batch", (hc, K, 1), (256, 1, 1),
                             [self.h0, kv_g, self._eng_qk_gpu[L], hc, dim, _fbits(hp["norm_eps"]), _fbits(dim ** -0.5)])
                    g.barrier()
                else:
                    for ti in range(K):
                        h_np = self.h0[ti]; kv_e = self.eng_kv[ti]
                        key = kv_e[:hc * dim].reshape(hc, dim); val = kv_e[hc * dim:]
                        rstd = (1.0 / np.sqrt(np.mean(h_np * h_np, -1) + hp["norm_eps"])) * (
                            1.0 / np.sqrt(np.mean(key * key, -1) + hp["norm_eps"])
                        )
                        dot = np.sum(h_np * d["eng_qk"] * key, -1) * rstd * (dim ** -0.5)
                        gate = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
                        self.h0[ti] = h_np + gate[:, None] * val[None, :]
                T["engram"] += time.perf_counter() - t0

            # 1. Fused Attention PM4 Graph (1 single kick on 32 layers; gr1 -> comp/idx -> gr2 on 4-8 layers!)
            t0 = time.perf_counter()
            ratio = d["ratio"]; use_cmp = ratio > 0
            g.graph_launch(gr1)
            if gr2 is not None:
                # Compressor & Batched K-token Indexer (1 g.finish() per indexer layer + comp_len <= 512 fast path!)
                tc0 = time.perf_counter()
                if d["has_comp"]:
                    eps_b = _fbits(hp["norm_eps"])
                    ihd = hp["index_head_dim"]
                    ct_c, st_c = m.rope_cmp
                    if ratio == 1:
                        g.launch(f"k_bf16_gemv_t{K}", ((hd + 3) // 4, 1, 1), (128, 1, 1), [d["comp_wkv"], self.xn, self.ckv, hd, dim])
                        g.barrier()
                        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.ckv, d["comp_norm"], self.clat, hd, eps_b])
                        g.barrier()
                        g.launch(f"k_bf16_gemv_t{K}", ((ihd + 3) // 4, 1, 1), (128, 1, 1), [d["idx_wk"], self.clat, self.ik, ihd, hd])
                        g.barrier()
                        g.launch("k_rope_batch", (1, K, 1), (32, 1, 1), [self.clat, ct_c, st_c, 1, hd, hp["rope_dim"], pos0, 0])
                        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.ik, d["idx_knorm"], self.ikn, ihd, eps_b])
                        g.barrier()
                        for ti in range(K):
                            g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [self.clat[ti], d["comp_kv_cache"], pos0 + ti])
                        g.launch("k_rope_batch", (1, K, 1), (32, 1, 1), [self.ikn, ct_c, st_c, 1, ihd, hp["rope_dim"], pos0, 0])
                        g.barrier()
                        for ti in range(K):
                            g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [self.ikn[ti], d["idx_k_cache"], d["idx_ks_cache"], pos0 + ti])
                        g.barrier()
                        shared_comp_kv = d["comp_kv_cache"]
                        shared_idx_k = d["idx_k_cache"]; shared_idx_ks = d["idx_ks_cache"]
                    else:
                        g.launch(f"k_bf16_gemv_t{K}", ((hd + 3) // 4, 1, 1), (128, 1, 1), [d["comp_wkv"], self.xn, self.ckv, hd, dim])
                        g.launch(f"k_bf16_gemv_t{K}", ((hd + 3) // 4, 1, 1), (128, 1, 1), [d["comp_wgate"], self.xn, self.csc, hd, dim])
                        g.barrier()
                        c_idx = self._comp_r2_map[L]
                        for ti in range(K):
                            p_i = pos0 + ti
                            if (p_i & 1) == 0:
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.ckv[ti], d["comp_kv_st"], 0, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.csc[ti], d["comp_sc_st"], 0, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.ckv[ti], self._st_kv[c_idx], ti, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.csc[ti], self._st_sc[c_idx], ti, hd])
                                st_snaps[(ti, L)] = (c_idx, ti)
                                g.barrier()
                            else:
                                g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1),
                                         [d["comp_kv_st"], d["comp_sc_st"], self.ckv[ti], self.csc[ti], m.s_ckv, hd])
                                g.barrier()
                                m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); g.barrier()
                                m._bf16(d["idx_wk"], m.s_clat, m.s_ik, ihd, hd); g.barrier()
                                m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                                m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, ihd)
                                g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, d["comp_kv_cache"], p_i // ratio]); g.barrier()
                                m._rope(m.s_ikn, 1, ihd, p_i + 1 - ratio, True, 0); g.barrier()
                                g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, d["idx_k_cache"], d["idx_ks_cache"], p_i // ratio]); g.barrier()
                        shared_comp_kv = d["comp_kv_cache"]
                        shared_idx_k = d["idx_k_cache"]; shared_idx_ks = d["idx_ks_cache"]
                if d["has_idx"] and not fast_ctx:
                    comp_lens = [((pos0 + ti + 1) // ratio if use_cmp else 0) for ti in range(K)]
                    max_cl = max(comp_lens)
                    bs = hp["cand_block_size"]
                    if max_cl == 0:
                        for ti in range(K):
                            self.n_idxs_r1[ti] = w_ixs[ti]
                    elif max_cl <= hp["index_topk"] and (L != hp["cand_src"] or (max_cl + bs - 1) // bs <= hp["cand_topk_blocks"]):
                        for ti in range(K):
                            cl = comp_lens[ti]; nw = w_ixs[ti]
                            if cl > 0:
                                self.idxs_r1[ti, nw:nw + cl] = self._cmp_arange_ext[:cl]
                            self.n_idxs_r1[ti] = nw + cl
                            if L == hp["cand_src"]:
                                shared_cand[ti] = None
                    elif max_cl < 65536:
                        if max_cl > self._idx_sc_cap:
                            new_cap = max(4096, 1 << (max_cl - 1).bit_length())
                            g.finish()
                            if self.idx_scores is not None:
                                g.free(self.idx_scores); g.free(self.idx_bmax)
                            self.idx_scores = g.alloc((self.max_k, new_cap), np.float32, MEM_CACHED)
                            self.idx_bmax = g.alloc((self.max_k, (new_cap + bs - 1) // bs + 8), np.float32, MEM_CACHED)
                            self._idx_sc_cap = new_cap
                        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]
                        sc_b = _fbits((ihd ** -0.5) * (inh ** -0.5))
                        ct_i, st_i = m.rope_cmp
                        self._fp8_k(d["idx_wq_b"], self.qrn, self.idx_q, K)
                        g.launch(f"k_bf16_gemv_t{K}", ((inh + 3) // 4, 1, 1), (128, 1, 1),
                                 [d["idx_wproj"], self.xn, self.idx_w, inh, dim])
                        g.barrier()
                        g.launch("k_rope_batch", (inh, K, 1), (32, 1, 1),
                                 [self.idx_q, ct_i, st_i, inh, ihd, hp["rope_dim"], pos0, 0])
                        g.barrier()
                        use_cand = [False] * K
                        for ti in range(K):
                            cl = comp_lens[ti]
                            if cl <= 0:
                                continue
                            sc_ids = shared_cand[ti]
                            if L > hp["cand_src"] and sc_ids is not None and len(sc_ids) < cl:
                                nc = len(sc_ids)
                                self.idx_cand[ti, :nc] = sc_ids
                                g.launch("k_indexer_score_fp4_cand", ((nc + 127) // 128, 1, 1), (256, 1, 1),
                                         [self.idx_q[ti], self.idx_w[ti], shared_idx_k, shared_idx_ks,
                                          self.idx_cand[ti], self.idx_scores[ti], nc, sc_b])
                                use_cand[ti] = True
                            else:
                                g.launch("k_indexer_score_fp4", ((cl + 127) // 128, 1, 1), (256, 1, 1),
                                         [self.idx_q[ti], self.idx_w[ti], shared_idx_k, shared_idx_ks,
                                          self.idx_scores[ti], self.idx_bmax[ti], cl, sc_b])
                        g.finish()
                        for ti in range(K):
                            cl = comp_lens[ti]; nw = w_ixs[ti]
                            if cl <= 0:
                                self.n_idxs_r1[ti] = nw
                                continue
                            if use_cand[ti]:
                                sc_ids = shared_cand[ti]; nc = len(sc_ids)
                                isc = self.idx_scores[ti, :nc]
                                tk = min(hp["index_topk"], nc)
                                loc = np.argpartition(-isc, tk - 1)[:tk] if tk < nc else np.arange(nc, dtype=np.int32)
                                sel = np.sort(sc_ids[loc]).astype(np.int32)
                            else:
                                nb = (cl + bs - 1) // bs
                                tb = min(hp["cand_topk_blocks"], nb)
                                tk = min(hp["index_topk"], cl)
                                isc = self.idx_scores[ti, :cl]
                                if tb < nb:
                                    bm = self.idx_bmax[ti, :nb]
                                    last_bm = float(bm[nb - 1]); bm[nb - 1] = np.inf
                                    bidx = np.sort(np.argpartition(-bm, tb - 1)[:tb])
                                    bm[nb - 1] = last_bm
                                    cids = (bidx[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                                    cids = cids[cids < cl]
                                    if L == hp["cand_src"]:
                                        shared_cand[ti] = cids
                                    sub_sc = isc[cids]
                                    loc = np.argpartition(-sub_sc, tk - 1)[:tk] if tk < len(cids) else np.arange(len(cids), dtype=np.int32)
                                    sel = np.sort(cids[loc]).astype(np.int32)
                                else:
                                    if L == hp["cand_src"]:
                                        shared_cand[ti] = None
                                    sel = np.sort(np.argpartition(-isc, tk - 1)[:tk]).astype(np.int32) if tk < cl else np.arange(cl, dtype=np.int32)
                            self.idxs_r1[ti, nw:nw + len(sel)] = sel + split_at
                            self.n_idxs_r1[ti] = nw + len(sel)
                    else:
                        for ti in range(K):
                            p_i = pos0 + ti; cl = comp_lens[ti]; nw = w_ixs[ti]
                            if cl == 0:
                                self.n_idxs_r1[ti] = nw
                            else:
                                m._fp8(d["idx_wq_b"], self.qrn[ti], m.s_iq)
                                m._bf16(d["idx_wproj"], self.xn[ti], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                                m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                                sel, shared_cand[ti] = m.gpu_indexer_topk(L, m.s_iq, m.s_iw, shared_idx_k, shared_idx_ks, cl, shared_cand[ti])
                                self.idxs_r1[ti, nw:nw + len(sel)] = sel + split_at
                                self.n_idxs_r1[ti] = nw + len(sel)
                T["comp_idx"] += time.perf_counter() - tc0
                g.graph_launch(gr2)
            T["attn"] += time.perf_counter() - t0

            # AR1: zero-header exchange_raw!
            t0 = time.perf_counter()
            if m.world > 1:
                g.finish()
                tg = time.perf_counter()
                T["gpu_ar1"] += tg - t0
                m.link.exchange_raw(tx_ar, rx_ar)
                T["net_ar1"] += time.perf_counter() - tg
            else:
                g.barrier()
            T["allred"] += time.perf_counter() - t0

            # 2. ZERO-DRAIN OVERLAPPED FFN: gr3_gate (with GPU router!) -> fence_r -> gr3_sh enqueued immediately behind!
            t0 = time.perf_counter()
            g.graph_launch(gr3_gate)
            fence_r = g.submit()
            g.graph_launch(gr3_sh)
            if self._pf_lens:
                fence_sh = g.submit()
            else:
                g._kick()
            g.wait(fence_r)
            T["ffn_sh"] += time.perf_counter() - t0

            # 3. C Warm-Hit MoE Fastpath (1.5 us/layer vs 150 us Python!) -> automatic seamless Python fallback on cold/unhit!
            t0 = time.perf_counter()
            c_done = False
            if (self._c_moe_ok and not is_prefill and not m._fast_cold_skip
                    and not self._probe_measure and not self._pf_lens
                    and not m._trace_dir and not m._prefetch_futs):
                cq = self._c_q
                cq.put = g._put; cq.committed = g._committed; cq.koff = g._koff
                cq.open = 1 if g._open else 0; cq.code_dirty = 1 if g.code_dirty else 0
                st = g._state
                if st:
                    cq.st_valid = 1
                    cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz = st
                else:
                    cq.st_valid = 0
                rc_c = _C_MOE_FAST(
                    ctypes.byref(cq), self._c_ks, ctypes.byref(self._c_ms),
                    self.top_e.ctypes.data, self.top_w.ctypes.data,
                    m.hot_owner[L].ctypes.data, m._slot_ptrs[L].ctypes.data,
                    K, n_act, m.rank, dim, inter, lim_bits,
                    self._c_hit_eids.ctypes.data,
                )
                if rc_c >= 0:
                    g._put = cq.put; g._committed = cq.committed; g._koff = cq.koff
                    g._open = bool(cq.open); g.code_dirty = bool(cq.code_dirty)
                    if cq.st_valid:
                        g._state = (cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz)
                    m.exp_hits += rc_c
                    clk = m._evict_clock
                    el = m._exp_last; st_set = m._step_touched; ef = m._exp_freq
                    h_eids = self._c_hit_eids
                    for hi in range(rc_c):
                        clk += 1
                        key = (L, int(h_eids[hi]))
                        el[key] = clk
                        st_set.add(key)
                        ef[key] = min(ef.get(key, 1) + 1, 64)
                    m._evict_clock = clk
                    c_done = True

            if not c_done:
                te_flat = struct.unpack(rt_fmt_e, self._top_e_mv[:rt_nb])
                tw_flat = struct.unpack(rt_fmt_w, self._top_w_mv[:rt_nb])
                if self._probe_measure and K >= 2:
                    self._probe_layer(L, K, te_flat, n_act, rt_sc_bits)

                all_e = sorted(set(te_flat))
                who = self._assign_distinct_balanced(L, all_e)
                by_exp = {}
                if m._fast_cold_skip and not is_prefill:
                    for ti in range(K):
                        base_i = ti * n_act
                        loc = [(te_flat[base_i + ki], tw_flat[base_i + ki])
                               for ki in range(n_act) if who[te_flat[base_i + ki]] == m.rank]
                        for eid, w in m._fast_filter_tok_experts(L, loc):
                            by_exp.setdefault(eid, []).append((ti, w))
                else:
                    for ti in range(K):
                        base_i = ti * n_act
                        for ki in range(n_act):
                            eid = te_flat[base_i + ki]
                            if who[eid] == m.rank:
                                by_exp.setdefault(eid, []).append((ti, tw_flat[base_i + ki]))

                tok_slots = [[] for _ in range(K)]
                if by_exp:
                    eids = sorted(by_exp.keys())
                    tr0 = time.perf_counter()
                    slots, ready_f, wait_st = m._fetch_experts_begin(L, eids, is_prefill=is_prefill)
                    use_split = (wait_st is not None and self._split_moe and any(ready_f))
                    xn_b = self._xn_b; e1_b = self._e1_b; e3_b = self._e3_b
                    ea_b = self._ea_b; eo_b = self._eo_b
                    inter4 = inter * 4; dim4 = dim * 4
                    use_p8_me = self._has_p8_me

                    def _launch_moe(items, slot_off, n1_off, p8_o1, p8_ot1, p8_o2, p8_ot2, fill_tok_slots):
                        cur_s = slot_off
                        w_l = []; s_l = []; x_l = []; y_l = []
                        w2_l = []; s2_l = []; x2_l = []; y2_l = []
                        p8_by = {2: [], 3: [], 4: []}
                        rw_s = []
                        for eid, sl in items:
                            pairs = by_exp[eid]
                            npairs = len(pairs)
                            for off in range(0, npairs, 4):
                                ch = pairs[off:off + 4]
                                nt = len(ch)
                                if nt == 1:
                                    tok0, w0 = ch[0]
                                    rw_s.append(w0)
                                    if fill_tok_slots:
                                        tok_slots[tok0].append(cur_s)
                                    w_l.append(sl[6]); w_l.append(sl[8]); s_l.append(sl[7]); s_l.append(sl[9])
                                    xt = xn_b + tok0 * dim4
                                    x_l.append(xt); x_l.append(xt)
                                    y_l.append(e1_b + cur_s * inter4); y_l.append(e3_b + cur_s * inter4)
                                    w2_l.append(sl[10]); s2_l.append(sl[11])
                                    x2_l.append(ea_b + cur_s * inter4); y2_l.append(eo_b + cur_s * dim4)
                                else:
                                    t_c = []
                                    for bi, (tok, wv) in enumerate(ch):
                                        t_c.append(tok); rw_s.append(wv)
                                        if fill_tok_slots:
                                            tok_slots[tok].append(cur_s + bi)
                                    p8_by[nt].append((sl, t_c, cur_s))
                                cur_s += nt

                        n1_s = len(w2_l)
                        if n1_s:
                            b2 = 2 * n1_off * 8; b1 = n1_off * 8
                            struct.pack_into(f"<{2*n1_s}Q", self._me_w_mv, b2, *w_l)
                            struct.pack_into(f"<{2*n1_s}Q", self._me_s_mv, b2, *s_l)
                            struct.pack_into(f"<{2*n1_s}Q", self._me_x_mv, b2, *x_l)
                            struct.pack_into(f"<{2*n1_s}Q", self._me_y_mv, b2, *y_l)
                            struct.pack_into(f"<{n1_s}Q", self._me_w2_mv, b1, *w2_l)
                            struct.pack_into(f"<{n1_s}Q", self._me_s2_mv, b1, *s2_l)
                            struct.pack_into(f"<{n1_s}Q", self._me_x2_mv, b1, *x2_l)
                            struct.pack_into(f"<{n1_s}Q", self._me_y2_mv, b1, *y2_l)
                        n_sl = cur_s - slot_off
                        struct.pack_into(f"<{n_sl}f", self._me_rw_mv, slot_off * 4, *rw_s)

                        p8_ranges = []
                        o1 = p8_o1; ot1 = p8_ot1; o2 = p8_o2; ot2 = p8_ot2
                        if use_p8_me:
                            pw_l = []; ps_l = []; px_l = []; py_l = []; pt_l = []
                            pw2_l = []; ps2_l = []; px2_l = []; py2_l = []; pt2_l = []
                            for cnt in (2, 3, 4):
                                jlist = p8_by[cnt]
                                if not jlist: continue
                                nj = len(jlist)
                                p8_ranges.append((cnt, o1, 2 * nj, ot1, o2, nj, ot2))
                                seq_c = self._seq_c[cnt]
                                for sl, t_c, s0 in jlist:
                                    pw_l.append(sl[6]); pw_l.append(sl[8])
                                    ps_l.append(sl[7]); ps_l.append(sl[9])
                                    px_l.append(xn_b); px_l.append(xn_b)
                                    py_l.append(e1_b + s0 * inter4); py_l.append(e3_b + s0 * inter4)
                                    pt_l.extend(t_c); pt_l.extend(t_c)
                                    pw2_l.append(sl[10]); ps2_l.append(sl[11])
                                    px2_l.append(ea_b + s0 * inter4); py2_l.append(eo_b + s0 * dim4)
                                    pt2_l.extend(seq_c)
                                o1 += 2 * nj; ot1 += 2 * nj * cnt; o2 += nj; ot2 += nj * cnt
                            if pw_l:
                                np1 = len(pw_l); npt1 = len(pt_l); np2 = len(pw2_l); npt2 = len(pt2_l)
                                struct.pack_into(f"<{np1}Q", self._p8_w_mv, p8_o1 * 8, *pw_l)
                                struct.pack_into(f"<{np1}Q", self._p8_s_mv, p8_o1 * 8, *ps_l)
                                struct.pack_into(f"<{np1}Q", self._p8_x_mv, p8_o1 * 8, *px_l)
                                struct.pack_into(f"<{np1}Q", self._p8_y_mv, p8_o1 * 8, *py_l)
                                struct.pack_into(f"<{npt1}I", self._p8_t_mv, p8_ot1 * 4, *pt_l)
                                struct.pack_into(f"<{np2}Q", self._p8_w2_mv, p8_o2 * 8, *pw2_l)
                                struct.pack_into(f"<{np2}Q", self._p8_s2_mv, p8_o2 * 8, *ps2_l)
                                struct.pack_into(f"<{np2}Q", self._p8_x2_mv, p8_o2 * 8, *px2_l)
                                struct.pack_into(f"<{np2}Q", self._p8_y2_mv, p8_o2 * 8, *py2_l)
                                struct.pack_into(f"<{npt2}I", self._p8_t2_mv, p8_ot2 * 4, *pt2_l)

                        if n1_s:
                            g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1_s, 1), (128, 1, 1),
                                     [self.me_w[2 * n1_off:], self.me_s[2 * n1_off:], self.me_x[2 * n1_off:], self.me_y[2 * n1_off:], inter, dim])
                        if p8_ranges:
                            for cnt, r_o1, r_n1c, r_ot1, _, _, _ in p8_ranges:
                                g.launch(f"k_p8_5120_t{cnt}_me", ((inter + 31) // 32, r_n1c, 1), (128, 1, 1),
                                         [self.p8_w[r_o1:], self.p8_s[r_o1:], self.p8_x[r_o1:], self.p8_y[r_o1:], self.p8_t[r_ot1:], dim, inter, inter])
                        elif not use_p8_me:
                            for cnt in (2, 3, 4):
                                for sl, t_c, s0 in p8_by[cnt]:
                                    g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                             [sl[0], sl[1], xn_b, e1_b + s0 * inter4, dim, inter, inter] + t_c)
                                    g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                             [sl[2], sl[3], xn_b, e3_b + s0 * inter4, dim, inter, inter] + t_c)
                        g.barrier()

                        g.launch("k_swiglu_me", ((inter + 255) // 256, n_sl, 1), (256, 1, 1),
                                 [self.eh1[slot_off:], self.eh3[slot_off:], self.eha[slot_off:], self.me_rw[slot_off:], inter, lim_bits])
                        g.barrier()

                        if n1_s:
                            g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1_s, 1), (128, 1, 1),
                                     [self.me_w2[n1_off:], self.me_s2[n1_off:], self.me_x2[n1_off:], self.me_y2[n1_off:], dim, inter])
                        if p8_ranges:
                            for cnt, _, _, _, r_o2, r_n2c, r_ot2 in p8_ranges:
                                g.launch(f"k_p8_2304_t{cnt}_me", ((dim + 31) // 32, r_n2c, 1), (128, 1, 1),
                                         [self.p8_w2[r_o2:], self.p8_s2[r_o2:], self.p8_x2[r_o2:], self.p8_y2[r_o2:], self.p8_t2[r_ot2:], inter, dim, dim])
                        elif not use_p8_me:
                            for cnt in (2, 3, 4):
                                seq_c = list(self._seq_c[cnt])
                                for sl, t_c, s0 in p8_by[cnt]:
                                    g.launch(f"k_p8_2304_t{cnt}", ((dim + 31) // 32, 1, 1), (128, 1, 1),
                                             [sl[4], sl[5], ea_b + s0 * inter4, eo_b + s0 * dim4, inter, dim, dim] + seq_c)
                        g.barrier()
                        return n1_s, o1, ot1, o2, ot2

                    if not use_split:
                        if wait_st is not None:
                            m._fetch_experts_wait(wait_st)
                        T["read"] += time.perf_counter() - tr0
                        _launch_moe(list(zip(eids, slots)), 0, 0, 0, 0, 0, 0, True)
                    else:
                        hit_items = [(eid, sl) for eid, sl, rdy in zip(eids, slots, ready_f) if rdy]
                        miss_items = [(eid, sl) for eid, sl, rdy in zip(eids, slots, ready_f) if not rdy]
                        eid_base = {}
                        cur_h = 0
                        for eid, _sl in hit_items:
                            eid_base[eid] = cur_h; cur_h += len(by_exp[eid])
                        cur_m = cur_h
                        for eid, _sl in miss_items:
                            eid_base[eid] = cur_m; cur_m += len(by_exp[eid])
                        for eid in eids:
                            b0 = eid_base[eid]
                            for bi, (tok, _w) in enumerate(by_exp[eid]):
                                tok_slots[tok].append(b0 + bi)
                        n1_h, po1, pot1, po2, pot2 = _launch_moe(hit_items, 0, 0, 0, 0, 0, 0, False)
                        g._kick()
                        m._fetch_experts_wait(wait_st)
                        T["read"] += time.perf_counter() - tr0
                        _launch_moe(miss_items, cur_h, n1_h, po1, pot1, po2, pot2, False)

                if self._pf_lens:
                    g.wait(fence_sh)
                    if L + 1 < hp["n_layers"]:
                        nb_p = K * n_act * 4
                        pred_e = struct.unpack(f"<{K * n_act}i", self._pf_pred_e_mv[:nb_p])
                        self._pf_submit(L + 1, pred_e, K, n_act)

                t_cnts = [len(v) for v in tok_slots]
                struct.pack_into(f"<{K}I", self._tok_cnt_mv, 0, *t_cnts)
                for tok, v in enumerate(tok_slots):
                    if v:
                        struct.pack_into(f"<{len(v)}I", self._tok_map_mv, tok * 32, *v)
                if m.world > 1:
                    g.launch("k_reduce_tok_bf16", ((dim + 511) // 512, K, 1), (256, 1, 1),
                             [self.sub, self.eo, self.tok_map, self.tok_cnt, self.tx_bf16, dim])
                else:
                    for tok, v in enumerate(tok_slots):
                        for sl_i in v:
                            g.launch("k_add_scaled", ((dim + 255) // 256, 1, 1), (256, 1, 1),
                                     [self.sub[tok], self.eo[sl_i], _fbits(1.0), dim]); g.barrier()
            T["moe"] += time.perf_counter() - t0

            # AR2: zero-header exchange_raw!
            t0 = time.perf_counter()
            if m.world > 1:
                g.finish()
                tg = time.perf_counter()
                T["gpu_ar2"] += tg - t0
                m.link.exchange_raw(tx_ar, rx_ar)
                T["net_ar2"] += time.perf_counter() - tg
            T["allred"] += time.perf_counter() - t0

            g.graph_launch(gr4)
            g.barrier()

        # 4. Head PM4 Graph (full exact BF16 for T>0; 100% bit-exact 6-bit Cauchy-Schwarz + fused argmax for greedy!)
        t0 = time.perf_counter()
        if full_logits:
            g.graph_launch(gr_head)
            g.finish()
            out_res = self.logits[:K]
        elif K in self._gr_head_greedy:
            g.graph_launch(self._gr_head_greedy[K])
            g.finish()
            lids = m.s_am_id[:K]; lvals = m.s_am_val[:K]
            if m.world == 1:
                out_res = [m.vocab_start + int(lids[t]) for t in range(K)]
            else:
                for t in range(K):
                    m._am_tx[t, 0] = float(lvals[t])
                    m._am_tx[t, 1] = float(m.vocab_start + int(lids[t]))
                nb = K * 16
                m.link.exchange_raw(m._am_tx_mv[:nb], m._am_rx_mv[:nb])
                out_res = []
                for t in range(K):
                    lv, gid = float(m._am_tx[t, 0]), int(m._am_tx[t, 1])
                    pv, pid = float(m._am_rx[t, 0]), int(m._am_rx[t, 1])
                    out_res.append(gid if (lv > pv or (lv == pv and gid < pid)) else pid)
        else:
            g.graph_launch(gr_head)
            g.finish()
            out_res = m.greedy_tokens_batch(self.logits, K)
        T["head"] += time.perf_counter() - t0

        self._last_verify = (pos0, K, st_bak, st_snaps)
        if self._probe_measure and (self._probe_stats["calls"] in (1, 2, 5) or self._probe_stats["calls"] % 10 == 0):
            self._probe_report()
        if profile:
            tot = sum(T.values())
            msg = f"  verify(K={K}) profile: " + " | ".join(f"{k}={v*1e3:.1f}ms" for k, v in sorted(T.items(), key=lambda x: -x[1])) + f" | sum={tot*1e3:.1f}ms"
            print(msg, flush=True)
            pf = os.environ.get("ATHENA_PROFILE_FILE")
            if pf:
                with open(f"{pf}.{m.rank}", "a") as fh:
                    fh.write(msg + "\n")
        return out_res

    def commit(self, new_pos):
        """Commit accepted staged win_kv rows [0..n_acc-1] into ring buffer and restore ratio=2 compressor state."""
        m = self.m; win = m.hp["window"]
        lv = self._last_verify
        self._last_verify = None
        if lv is not None:
            pos0, K, st_bak, st_snaps = lv
            n_acc = max(0, min(K, new_pos - pos0))
            if n_acc > 0:
                s0 = pos0 % win
                if s0 + n_acc <= win:
                    for d in m.layers:
                        d["win_kv"][s0:s0 + n_acc] = d["win_kv"][win:win + n_acc]
                else:
                    dst_idx = [(pos0 + j) % win for j in range(n_acc)]
                    for d in m.layers:
                        d["win_kv"][dst_idx] = d["win_kv"][win:win + n_acc]
            if n_acc < K and ((pos0 + n_acc) & 1) == 1:
                even_ti = n_acc - 1
                for L in self._comp_r2_layers:
                    d = m.layers[L]
                    if (even_ti, L) in st_snaps:
                        c_idx, snap_ti = st_snaps[(even_ti, L)]
                        d["comp_kv_st"][0] = self._st_kv[c_idx, snap_ti]
                        d["comp_sc_st"][0] = self._st_sc[c_idx, snap_ti]
                    else:
                        d["comp_kv_st"][:] = st_bak[L][0]
                        d["comp_sc_st"][:] = st_bak[L][1]
        m.pos = new_pos
        m.engram_hasher.history = m.engram_hasher.history[:new_pos]
