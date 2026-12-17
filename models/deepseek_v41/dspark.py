"""Ultra-fast 3-layer DSpark speculative drafter (mtp.0..2) on 1 or 2 Strix Halos (pure Python + gfx1151 ASM).

Optimizations (combining Athena saturated ASM + ds41x tricks):
  - Fixed barrier ordering in feed_main / feed_main_k (zero s_tmp data race -> full acceptance!)
  - FP8S quantized copy of lm_head for drafting (half the bytes: 1.5 ms vs 3.1 ms, target verify stays exact BF16!)
  - Early confidence cut BEFORE lm_head (skips head entirely when p0 < pmin_head) and BEFORE each mk_head_w!
  - Cumulative confidence gating (pcum = prod p_i): keeps deep chains when confident, cuts dead rows early!
  - Batched k_sparse_attn_2kv_batch + k_mxfp4_w1w3_me / k_swiglu_me / k_mxfp4_w2_me / k_reduce_tok_bf16 + k_hc_batch_post_bf16!
"""
import ctypes, math, os, struct, sys, time
import numpy as np
from athena_kfd import MEM_CACHED
try:
    from verify import _flib as _DS_FLIB, _KfdQueue as _DsKfdQueue, _KfdKernel as _DsKfdKernel
except Exception:
    _DS_FLIB = _DsKfdQueue = _DsKfdKernel = None


class _DsMdBufs(ctypes.Structure):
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


_C_DS_BATCH_MOE = None
if _DS_FLIB is not None and _DsKfdQueue is not None and _DsKfdKernel is not None:
    try:
        _db_fn = _DS_FLIB.c_dspark_batch_moe
        _db_fn.argtypes = [
            ctypes.POINTER(_DsKfdQueue), ctypes.POINTER(_DsKfdKernel), ctypes.POINTER(_DsMdBufs),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        _db_fn.restype = ctypes.c_int
        _C_DS_BATCH_MOE = _db_fn
    except AttributeError:
        _C_DS_BATCH_MOE = None


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _quant_bf16_to_fp8s_gpu(gpu, bf16_u16_2d):
    """Fast vectorized BF16 -> MXFP8 (E4M3 + E8M0 scale/32 cols) quantization at load time for DSpark draft head."""
    rows, k = bf16_u16_2d.shape
    # Quantize in row chunks to keep peak host RAM tiny (~150 MB)
    nv = rows * k
    ns = rows * (k // 32)
    buf = gpu.alloc(nv + ns, np.uint8, MEM_CACHED)
    w_out = buf[:nv].reshape(rows, k)
    s_out = buf[nv:].reshape(rows, k // 32)

    # Vectorized exact E4M3 quantization (round-to-nearest representable E4M3 via fast LUT on f16!)
    # Max E4M3 finite value = 448.0; for each 32-col block, pick E8M0 exponent exp_b = ceil(log2(max_abs / 448)) -> scale = 2^(exp_b)
    # Note: fp8k decodes w_f32 = f16_from_e4m3(byte) * 2^(sc + 8 - 127), where f16_from_e4m3 has bias 15 (so value = e4m3_val * 2^-8)!
    # Wait: in kernels.py: e4m3 byte (s, e4, m3) -> f16 (s, e4, m3<<7) -> value = (-1)^s * 2^(e4 - 15) * (1 + m3/8) = e4m3_raw * 2^-8!
    # Then multiplied by 2^(sc + 8 - 127) -> net value = e4m3_val * 2^(sc - 127)!
    # So for normal E4M3 (max 448.0), scale = 2^(sc - 127) >= max_abs / 448.0!
    chunk = 2048
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        f = (bf16_u16_2d[r0:r1].astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, k // 32, 32)
        mx = np.max(np.abs(f), axis=-1)  # [ch, k//32]
        # Compute E8M0 byte sc such that 2^(sc - 127) >= mx / 448.0 (use 256.0 for extra safety margin against 0x7f NaN!)
        ratio = np.maximum(mx / 240.0, 1e-30)
        bits = ratio.view(np.uint32)
        exp = ((bits >> 23) & 0xff).astype(np.int32)
        # Round up exponent if mantissa != 0
        exp += ((bits & 0x7fffff) != 0).astype(np.int32)
        sc = np.clip(exp, 1, 254).astype(np.uint8)
        s_out[r0:r1] = sc
        # Divide f by 2^(sc - 127)
        inv_sc = ((254 - sc.astype(np.uint32)) << 23).view(np.float32)  # 2^(127 - sc)
        fn = f * inv_sc[:, :, None]  # now in [-240, 240]
        # Convert float32 fn to E4M3 byte directly via IEEE-754 bit math!
        u = fn.view(np.uint32)
        sign = ((u >> 24) & 0x80).astype(np.uint8)
        au = u & 0x7fffffff
        e32 = (au >> 23).astype(np.int32) - 127  # unbiased exponent
        e4 = e32 + 7  # E4M3 bias is 7
        # Normal range: e4 in [1..15], m3 = round((au & 0x7fffff) / 2^20)
        m3 = ((au & 0x7fffff) + (1 << 19)) >> 20
        carry = (m3 >= 8)
        m3 = np.where(carry, 0, m3)
        e4 = np.where(carry, e4 + 1, e4)
        # Subnormal (e4 <= 0): value = m3 * 2^-9 -> m3 = round(|fn| * 512)
        sub_m = np.clip(np.rint(np.abs(fn) * 512.0).astype(np.int32), 0, 7)
        # Clamp max normal to e4=15, m3=6 (448.0, avoiding 0x7f NaN)
        ovf = (e4 > 15) | ((e4 == 15) & (m3 >= 7))
        e4_c = np.where(ovf, 15, np.clip(e4, 0, 15))
        m3_c = np.where(ovf, 6, m3)
        is_sub = (e4 <= 0)
        byte_mag = np.where(is_sub, sub_m, (e4_c << 3) | m3_c).astype(np.uint8)
        w_out[r0:r1] = (sign | byte_mag).reshape(r1 - r0, k)
    return (buf, rows, k)


class DSparkDrafter:
    def __init__(self, model):
        self.m = model
        self.g = model.gpu
        self.block_size = 5
        self.noise_id = 128799
        self.target_layers = (37, 38, 39)
        self.n_experts = 128
        self.top_k = 3
        self.rank = model.rank
        self.world = model.world
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        t0 = time.monotonic()
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        R, W = self.rank, self.world
        B = self.block_size

        h_sl = slice(R * lnh, (R + 1) * lnh)
        qb_sl = slice(R * lnh * hd, (R + 1) * lnh * hd)
        woa_sl = slice(R * log_ * ol, (R + 1) * log_ * ol)
        wob_csl = slice(R * log_ * ol, (R + 1) * log_ * ol)
        sh_rsl = m.sh_sl
        sh_csl = m.sh_sl
        v_sl = m.vocab_sl

        self.main_proj = [m._to_gpu_fp8s("mtp.0.main_proj", col_slice=slice(i * dim, (i + 1) * dim)) for i in range(3)]
        self.main_norm = m._to_gpu_bf16("mtp.0.main_norm.weight")
        self.final_norm = m._to_gpu_bf16("mtp.2.norm.weight")
        self.conf_proj = m._to_cpu_f32("mtp.2.confidence_head.proj.weight").reshape(-1)
        mk_e_raw, mk_e_sh, _ = m.tensor("mtp.2.markov_head.embed.weight")
        self.mk_embed_u16 = mk_e_raw.view(np.uint16).reshape(mk_e_sh)
        mk_bf16 = m._to_gpu_bf16("mtp.2.markov_head.head.weight", row_slice=v_sl)
        self.mk_i4 = g.alloc((m.local_vocab, 128), np.uint8, MEM_CACHED)
        self.mk_sc4 = g.alloc(m.local_vocab, np.float32, MEM_CACHED)
        g.launch("k_quant_mk_i4", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1), [mk_bf16, self.mk_i4, self.mk_sc4, m.local_vocab])
        g.finish()
        del mk_bf16

        # Quantize local slice of head.weight into 4-bit on GPU in ~4.8 ms (166 MB vs 691 MB BF16 -> 0.76 ms draft head!)
        # Optional ATHENA_DSPARK_HEAD=i6 reuses m.head_i6 (248 MB, already in GPU RAM) for A/B acceptance testing.
        self._head_mode = os.environ.get("ATHENA_DSPARK_HEAD", "i4").strip().lower()
        if self._head_mode == "i6" and hasattr(m, "head_i6"):
            self.head_i4 = None
            self.head_sc4 = None
        else:
            self._head_mode = "i4"
            self.head_i4 = g.alloc((m.local_vocab, dim // 2), np.uint8, MEM_CACHED)
            self.head_sc4 = g.alloc(m.local_vocab, np.float32, MEM_CACHED)
            g.launch("k_quant_head_i4", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                     [m.head_w, self.head_i4, self.head_sc4, m.local_vocab, dim])
            g.finish()

        self.blocks = []
        for s in range(3):
            p = f"mtp.{s}"
            b = {
                "attn_norm": m._to_gpu_bf16(f"{p}.attn_norm.weight"),
                "ffn_norm": m._to_gpu_bf16(f"{p}.ffn_norm.weight"),
                "q_norm": m._to_gpu_bf16(f"{p}.attn.q_norm.weight"),
                "kv_norm": m._to_gpu_bf16(f"{p}.attn.kv_norm.weight"),
                "attn_sink": m._to_gpu_f32(f"{p}.attn.attn_sink", sl=h_sl),
                "wq_a": m._to_gpu_fp8s(f"{p}.attn.wq_a"),
                "wq_b": m._to_gpu_fp8s(f"{p}.attn.wq_b", row_slice=qb_sl),
                "wkv": m._to_gpu_fp8s(f"{p}.attn.wkv"),
                "wo_a": m._to_gpu_fp8s(f"{p}.attn.wo_a", row_slice=woa_sl),
                "wo_b": m._to_gpu_fp8s(f"{p}.attn.wo_b", col_slice=wob_csl),
                "gate_w": m._to_gpu_bf16(f"{p}.ffn.gate.weight"),
                "gate_b": m._to_cpu_f32(f"{p}.ffn.gate.bias"),
                "sh_w1": m._to_gpu_fp8s(f"{p}.ffn.shared_experts.w1", row_slice=sh_rsl),
                "sh_w2": m._to_gpu_fp8s(f"{p}.ffn.shared_experts.w2", col_slice=sh_csl),
                "sh_w3": m._to_gpu_fp8s(f"{p}.ffn.shared_experts.w3", row_slice=sh_rsl),
                "hc_attn_fn": m._to_gpu_f32(f"{p}.hc_attn_fn"),
                "hc_attn_base": m._to_gpu_f32(f"{p}.hc_attn_base"),
                "hc_attn_scale": m._to_gpu_f32(f"{p}.hc_attn_scale"),
                "hc_ffn_fn": m._to_gpu_f32(f"{p}.hc_ffn_fn"),
                "hc_ffn_base": m._to_gpu_f32(f"{p}.hc_ffn_base"),
                "hc_ffn_scale": m._to_gpu_f32(f"{p}.hc_ffn_scale"),
                "win_kv": g.alloc((hp["window"] + B, hd), np.float32, MEM_CACHED),
                "experts": {},
                "slot_ptrs": np.zeros((self.n_experts, 6), dtype=np.uint64),
            }
            for eid in range(R, self.n_experts, W):
                sl = m._alloc_expert_slot()
                ep = f"{p}.ffn.experts.{eid}"
                m._pread_tensor_into(f"{ep}.w1.weight", sl[0]); m._pread_tensor_into(f"{ep}.w1.scale", sl[1])
                m._pread_tensor_into(f"{ep}.w3.weight", sl[2]); m._pread_tensor_into(f"{ep}.w3.scale", sl[3])
                m._pread_tensor_into(f"{ep}.w2.weight", sl[4]); m._pread_tensor_into(f"{ep}.w2.scale", sl[5])
                b["experts"][eid] = sl
                b["slot_ptrs"][eid] = (sl[6], sl[7], sl[8], sl[9], sl[10], sl[11])
            b["gate_b"] = np.ascontiguousarray(b["gate_b"], dtype=np.float32)
            self.blocks.append(b)

        # Dedicated B=5 GPU scratch buffers + PM4 graphs!
        self.h0 = g.alloc((B, hc, dim), np.float32, MEM_CACHED)
        self.h1 = g.alloc((B, hc, dim), np.float32, MEM_CACHED)
        self.pre0 = g.alloc((B, hc), np.float32, MEM_CACHED)
        self.pre1 = g.alloc((B, hc), np.float32, MEM_CACHED)
        self.post = g.alloc((B, hc), np.float32, MEM_CACHED)
        self.comb = g.alloc((B, hc, hc), np.float32, MEM_CACHED)
        self.rsq = g.alloc(B, np.float32, MEM_CACHED)
        self.hc_part = g.alloc((B, 24, 8), np.float32, MEM_CACHED)
        self.x = g.alloc((B, dim), np.float32, MEM_CACHED)
        self.xn = g.alloc((B, dim), np.float32, MEM_CACHED)
        self.qr = g.alloc((B, ql), np.float32, MEM_CACHED)
        self.qrn = g.alloc((B, ql), np.float32, MEM_CACHED)
        self.q = g.alloc((B, lnh, hd), np.float32, MEM_CACHED)
        self.kv1 = g.alloc((6, hd), np.float32, MEM_CACHED)
        self.kv1n = g.alloc((6, hd), np.float32, MEM_CACHED)
        self.ao = g.alloc((B, lnh, hd), np.float32, MEM_CACHED)
        self.woa = g.alloc((B, log_, ol), np.float32, MEM_CACHED)
        self.sub = g.alloc((B, dim), np.float32, MEM_CACHED)
        self.gate = g.alloc((B, self.n_experts), np.float32, MEM_CACHED)
        self.sh1 = g.alloc((B, m.local_inter), np.float32, MEM_CACHED)
        self.sh3 = g.alloc((B, m.local_inter), np.float32, MEM_CACHED)
        self.sha = g.alloc((B, m.local_inter), np.float32, MEM_CACHED)
        self.eh1 = g.alloc((20, inter), np.float32, MEM_CACHED)
        self.eh3 = g.alloc((20, inter), np.float32, MEM_CACHED)
        self.eha = g.alloc((20, inter), np.float32, MEM_CACHED)
        self.eo = g.alloc((20, dim), np.float32, MEM_CACHED)
        self.me_w = g.alloc(48, np.uint64, MEM_CACHED); self._me_w_mv = memoryview(self.me_w).cast("B")
        self.me_s = g.alloc(48, np.uint64, MEM_CACHED); self._me_s_mv = memoryview(self.me_s).cast("B")
        self.me_x = g.alloc(48, np.uint64, MEM_CACHED); self._me_x_mv = memoryview(self.me_x).cast("B")
        self.me_y = g.alloc(48, np.uint64, MEM_CACHED); self._me_y_mv = memoryview(self.me_y).cast("B")
        self.me_w2 = g.alloc(24, np.uint64, MEM_CACHED); self._me_w2_mv = memoryview(self.me_w2).cast("B")
        self.me_s2 = g.alloc(24, np.uint64, MEM_CACHED); self._me_s2_mv = memoryview(self.me_s2).cast("B")
        self.me_x2 = g.alloc(24, np.uint64, MEM_CACHED); self._me_x2_mv = memoryview(self.me_x2).cast("B")
        self.me_y2 = g.alloc(24, np.uint64, MEM_CACHED); self._me_y2_mv = memoryview(self.me_y2).cast("B")
        self.p8_w = g.alloc(32, np.uint64, MEM_CACHED); self._p8_w_mv = memoryview(self.p8_w).cast("B")
        self.p8_s = g.alloc(32, np.uint64, MEM_CACHED); self._p8_s_mv = memoryview(self.p8_s).cast("B")
        self.p8_x = g.alloc(32, np.uint64, MEM_CACHED); self._p8_x_mv = memoryview(self.p8_x).cast("B")
        self.p8_y = g.alloc(32, np.uint64, MEM_CACHED); self._p8_y_mv = memoryview(self.p8_y).cast("B")
        self.p8_t = g.alloc(128, np.uint32, MEM_CACHED); self._p8_t_mv = memoryview(self.p8_t).cast("B")
        self.p8_w2 = g.alloc(16, np.uint64, MEM_CACHED); self._p8_w2_mv = memoryview(self.p8_w2).cast("B")
        self.p8_s2 = g.alloc(16, np.uint64, MEM_CACHED); self._p8_s2_mv = memoryview(self.p8_s2).cast("B")
        self.p8_x2 = g.alloc(16, np.uint64, MEM_CACHED); self._p8_x2_mv = memoryview(self.p8_x2).cast("B")
        self.p8_y2 = g.alloc(16, np.uint64, MEM_CACHED); self._p8_y2_mv = memoryview(self.p8_y2).cast("B")
        self.p8_t2 = g.alloc(64, np.uint32, MEM_CACHED); self._p8_t2_mv = memoryview(self.p8_t2).cast("B")
        self._has_p8_me = ("k_p8_5120_t2_me" in g.kt and "k_p8_2304_t2_me" in g.kt)
        self._seq_c = {2: (0, 1), 3: (0, 1, 2), 4: (0, 1, 2, 3)}
        self.me_rw = g.alloc(24, np.float32, MEM_CACHED); self._me_rw_mv = memoryview(self.me_rw).cast("B")
        self.tok_map = g.alloc((B, 8), np.uint32, MEM_CACHED); self._tok_map_mv = memoryview(self.tok_map).cast("B")
        self.tok_cnt = g.alloc(B, np.uint32, MEM_CACHED); self._tok_cnt_mv = memoryview(self.tok_cnt).cast("B")

        self.logits = g.alloc((B, m.local_vocab), np.float32, MEM_CACHED)
        self.idx_stride = hp["window"] + B
        self.idxs = g.alloc((B, self.idx_stride), np.int32, MEM_CACHED)
        self.n_idxs = g.alloc(B, np.uint32, MEM_CACHED)
        self.tx_bf = g.alloc((B, dim), np.uint16, MEM_CACHED)
        self.rx_bf = g.alloc((B, dim), np.uint16, MEM_CACHED)
        self._tx_mv = memoryview(self.tx_bf).cast("B")
        self._rx_mv = memoryview(self.rx_bf).cast("B")
        self.s_main = g.alloc((6, dim), np.float32, MEM_CACHED)
        self.s_tmp = g.alloc((6, dim), np.float32, MEM_CACHED)
        self.s_mk_e = g.alloc(256, np.float32, MEM_CACHED)
        self.s_mk_l = g.alloc(m.local_vocab, np.float32, MEM_CACHED)
        self.pos_buf = g.alloc(B, np.uint32, MEM_CACHED)
        self._pos_buf_mv = memoryview(self.pos_buf).cast("B")
        self._fm_pos = g.alloc(6, np.uint32, MEM_CACHED)
        self._fm_pos_mv = memoryview(self._fm_pos).cast("B")
        self._fm_kv_ptrs = g.alloc((3, 6), np.uint64, MEM_CACHED)
        for s_i, b in enumerate(self.blocks):
            self._fm_kv_ptrs[s_i, :] = b["win_kv"].ctypes.data
        self._gr_feed = {}
        self._ds_kcap = max(32, min(256, int(os.environ.get("ATHENA_DSPARK_KCAP", "64"))))
        self._ds_tx = np.empty(self._ds_kcap * 2, dtype=np.float32)
        self._ds_rx = np.empty(self._ds_kcap * 2, dtype=np.float32)
        self._ds_tx_mv = memoryview(self._ds_tx).cast("B")
        self._ds_rx_mv = memoryview(self._ds_rx).cast("B")
        self._noise_emb_f32 = (m.embed_u16[self.noise_id].astype(np.uint32) << 16).view(np.float32)
        self._noise_h0 = np.broadcast_to(self._noise_emb_f32, (B - 1, hc, dim)).copy()
        self._last_n_win = -1

        eps_b = _fbits(hp["norm_eps"]); hc_b = _fbits(hp["hc_eps"]); lim_b = _fbits(hp["swiglu_limit"])
        attn_sc = _fbits(hd ** -0.5); win = hp["window"]; ct, st = m.rope_win
        n_b = B * dim
        def fp8_5(wb, xb, yb, grouped=False):
            w, rows, k = wb
            grp = "g1024" if (grouped and k == 4096) else ""
            xs = (rows // 1024) * k if (grouped and k == 4096) else k
            g.launch(f"k_f8_{k}_n1t{B}r16{grp}", ((rows + 15) // 16, 1, 1), (32 * ((k + 511) // 512), 1, 1),
                     [w, xb, yb, rows, k, xs, rows, 0, 1, 2, 3, 4])

        self._grs = []
        for b in self.blocks:
            # Fused Single-Graph Attention (HC_attn + QKV + RoPE + 1-dispatch KV copy + 2-KV attn + inv RoPE + Wo + bf16)!
            g.graph_begin()
            g.launch(f"k_f32_gemv_sk8_t{B}", (24, 8, 1), (128, 1, 1), [b["hc_attn_fn"], self.h0, self.hc_part, 24, hc * dim])
            g.launch("k_vec_ss_batch", (B, 1, 1), (256, 1, 1), [self.h0, self.rsq, hc * dim, eps_b])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (B, 1, 1), (32, 1, 1), [self.hc_part, self.rsq, b["hc_attn_scale"], b["hc_attn_base"], self.pre1, self.post, self.comb, hc_b])
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.x, b["attn_norm"], self.xn, dim, eps_b])
            g.barrier()
            fp8_5(b["wq_a"], self.xn, self.qr); fp8_5(b["wkv"], self.xn, self.kv1)
            g.barrier()
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.qr, b["q_norm"], self.qrn, ql, eps_b])
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.kv1, b["kv_norm"], self.kv1n, hd, eps_b])
            g.barrier()
            fp8_5(b["wq_b"], self.qrn, self.q)
            g.barrier()
            g.launch("k_rope_multi", (1, B, 1), (32, 1, 1), [self.kv1n, ct, st, 1, hd, hp["rope_dim"], self.pos_buf, 0])
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [self.q, ct, st, lnh, hd, hp["rope_dim"], self.pos_buf, 0])
            g.barrier()
            g.launch("k_copy_slot_batch", (2, B, 1), (256, 1, 1), [self.kv1n, b["win_kv"], win, 0x7fffffff, hd])
            g.barrier()
            g.launch("k_sparse_attn_2kv_batch", (lnh, B, 1), (256, 1, 1),
                     [self.q, b["win_kv"], b["win_kv"], b["attn_sink"], self.idxs, self.n_idxs, self.ao, lnh, self.idx_stride, win + B, attn_sc])
            g.barrier()
            g.launch("k_rope_multi", (lnh, B, 1), (32, 1, 1), [self.ao, ct, st, lnh, hd, hp["rope_dim"], self.pos_buf, 1])
            g.barrier()
            fp8_5(b["wo_a"], self.ao, self.woa, grouped=True); g.barrier()
            fp8_5(b["wo_b"], self.woa, self.sub, grouped=False)
            if W > 1:
                g.barrier()
                g.launch("k_f32_to_bf16", ((n_b + 511) // 512, 1, 1), (256, 1, 1), [self.sub, self.tx_bf, n_b])
            gr_attn = g.graph_end()

            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.tx_bf, self.rx_bf) if R == 0 else (self.rx_bf, self.tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, B, 1), (256, 1, 1), [a_bf, b_bf, self.h0, self.post, self.comb, self.h1, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.sub, self.h0, self.post, self.comb, self.h1, dim])
            g.barrier()
            g.launch(f"k_f32_gemv_sk8_t{B}", (24, 8, 1), (128, 1, 1), [b["hc_ffn_fn"], self.h1, self.hc_part, 24, hc * dim])
            g.launch("k_vec_ss_batch", (B, 1, 1), (256, 1, 1), [self.h1, self.rsq, hc * dim, eps_b])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.h1, self.pre1, self.x, dim])
            g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (B, 1, 1), (32, 1, 1), [self.hc_part, self.rsq, b["hc_ffn_scale"], b["hc_ffn_base"], self.pre0, self.post, self.comb, hc_b])
            g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.x, b["ffn_norm"], self.xn, dim, eps_b])
            g.barrier()
            g.launch(f"k_bf16_gemv_t{B}", ((self.n_experts + 3) // 4, 1, 1), (128, 1, 1), [b["gate_w"], self.xn, self.gate, self.n_experts, dim])
            gr3_gate = g.graph_end()

            g.graph_begin()
            fp8_5(b["sh_w1"], self.xn, self.sh1); fp8_5(b["sh_w3"], self.xn, self.sh3)
            g.barrier()
            g.launch("k_swiglu", ((B * m.local_inter + 255) // 256, 1, 1), (256, 1, 1), [self.sh1, self.sh3, self.sha, B * m.local_inter, lim_b, _fbits(1.0)])
            g.barrier()
            fp8_5(b["sh_w2"], self.sha, self.sub)
            g.barrier()
            gr3_sh = g.graph_end()

            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.tx_bf, self.rx_bf) if R == 0 else (self.rx_bf, self.tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, B, 1), (256, 1, 1), [a_bf, b_bf, self.h1, self.post, self.comb, self.h0, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.sub, self.h1, self.post, self.comb, self.h0, dim])
            gr4 = g.graph_end()
            self._grs.append((gr_attn, gr3_gate, gr3_sh, gr4))

        # Split head into: (1) gr_pre (collapse + norm -> 0.05 ms so CPU can check draft 0 confidence BEFORE head!)
        #                  (2) gr_head_fp8 (FP8S draft head -> 1.5 ms instead of 3.1 ms BF16!)
        g.graph_begin()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, B, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
        g.barrier()
        g.launch("k_rmsnorm", (B, 1, 1), (256, 1, 1), [self.x, self.final_norm, self.xn, dim, eps_b])
        self._gr_pre = g.graph_end()

        g.graph_begin()
        if self._head_mode == "i6":
            g.launch("k_head_i6_s1_t5", ((m.local_vocab + 7) // 8, 1, 1), (128, 1, 1),
                     [m.head_i6, m.head_sc6, self.xn, self.logits, m.local_vocab, dim])
        else:
            g.launch("k_head_i4_t5", ((m.local_vocab + 15) // 16, 1, 1), (128, 1, 1),
                     [self.head_i4, self.head_sc4, self.xn, self.logits, m.local_vocab, dim])
        self._gr_head = g.graph_end()

        self._c_ds_ok = False
        try:
            from verify import _C_DSPARK_MOE, _KfdQueue, _KfdKernel, _MoeScratch
            knames = (
                "k_mxfp4_w1w3_me", "k_mxfp4_w2_me",
                "k_p8_5120_t2_me", "k_p8_5120_t3_me", "k_p8_5120_t4_me",
                "k_p8_2304_t2_me", "k_p8_2304_t3_me", "k_p8_2304_t4_me",
                "k_swiglu_me", "k_reduce_tok_bf16",
            )
            if _C_DSPARK_MOE is not None and W > 1 and all(kn in g.kernels for kn in knames):
                self._c_ds_fn = _C_DSPARK_MOE
                self._c_ks = (_KfdKernel * 10)()
                for idx_k, kn in enumerate(knames):
                    kk = g.kernels[kn]
                    self._c_ks[idx_k] = _KfdKernel(
                        kk.pgm, kk.pgm_lo, kk.pgm_hi, kk.rsrc1, kk.rsrc2_eff, kk.rsrc3,
                        kk.lds, kk.kernarg_size, kk.kcp, 0,
                    )
                self._c_q = _KfdQueue(
                    ring=g._ring_va, rptr=g._gart_va, wptr=g._gart_va + 64,
                    doorbell=ctypes.addressof(g._doorbell),
                    karg_base=g._karg_va, karg_va=g._karg_va,
                    put=0, committed=0, rmask=g._rmask, koff=0, karg_sz=g._karg_sz,
                    open=0, code_dirty=0,
                    st_pgm=0, st_rsrc1=0, st_rsrc2=0, st_rsrc3=0, st_bx=0, st_by=0, st_bz=0, st_valid=0,
                )
                self._c_ms = _MoeScratch(
                    me_w=self.me_w.ctypes.data, me_s=self.me_s.ctypes.data, me_x=self.me_x.ctypes.data, me_y=self.me_y.ctypes.data,
                    me_w2=self.me_w2.ctypes.data, me_s2=self.me_s2.ctypes.data, me_x2=self.me_x2.ctypes.data, me_y2=self.me_y2.ctypes.data,
                    p8_w=self.p8_w.ctypes.data, p8_s=self.p8_s.ctypes.data, p8_x=self.p8_x.ctypes.data, p8_y=self.p8_y.ctypes.data, p8_t=self.p8_t.ctypes.data,
                    p8_w2=self.p8_w2.ctypes.data, p8_s2=self.p8_s2.ctypes.data, p8_x2=self.p8_x2.ctypes.data, p8_y2=self.p8_y2.ctypes.data, p8_t2=self.p8_t2.ctypes.data,
                    me_rw=self.me_rw.ctypes.data, tok_map=self.tok_map.ctypes.data, tok_cnt=self.tok_cnt.ctypes.data,
                    va_me_w=self.me_w.ctypes.data, va_me_s=self.me_s.ctypes.data, va_me_x=self.me_x.ctypes.data, va_me_y=self.me_y.ctypes.data,
                    va_me_w2=self.me_w2.ctypes.data, va_me_s2=self.me_s2.ctypes.data, va_me_x2=self.me_x2.ctypes.data, va_me_y2=self.me_y2.ctypes.data,
                    va_p8_w=self.p8_w.ctypes.data, va_p8_s=self.p8_s.ctypes.data, va_p8_x=self.p8_x.ctypes.data, va_p8_y=self.p8_y.ctypes.data, va_p8_t=self.p8_t.ctypes.data,
                    va_p8_w2=self.p8_w2.ctypes.data, va_p8_s2=self.p8_s2.ctypes.data, va_p8_x2=self.p8_x2.ctypes.data, va_p8_y2=self.p8_y2.ctypes.data, va_p8_t2=self.p8_t2.ctypes.data,
                    va_me_rw=self.me_rw.ctypes.data, va_tok_map=self.tok_map.ctypes.data, va_tok_cnt=self.tok_cnt.ctypes.data,
                    va_xn=self.xn.ctypes.data, va_eh1=self.eh1.ctypes.data, va_eh3=self.eh3.ctypes.data,
                    va_eha=self.eha.ctypes.data, va_eo=self.eo.ctypes.data, va_sub=self.sub.ctypes.data, va_tx_bf16=self.tx_bf.ctypes.data,
                )
                self._c_ds_ok = True
        except Exception:
            self._c_ds_ok = False

        self.loaded = True
        print(f"[rank {R}/{W}] DSpark 3-layer drafter ready in {time.monotonic() - t0:.1f}s ({self._head_mode} GPU head + kcap={self._ds_kcap} + early-cut + PM4 graphs)", file=sys.stderr, flush=True)

    def reset(self):
        if not self.loaded: return
        for b in self.blocks: b["win_kv"].fill(0)

    def _get_feed_graph(self, h37, h38, h39, K):
        """Lazily record a 1-dispatch PM4 graph for feed_main_k(K=1..6) on fixed capture buffers."""
        key = (h37.ctypes.data, h38.ctypes.data, h39.ctypes.data, K)
        gr = self._gr_feed.get(key)
        if gr is not None:
            return gr
        win = self.m.hp["window"]
        if (win & (win - 1)) != 0 or len(self._gr_feed) >= 16:
            return None
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd = hp["dim"], hp["head_dim"]
        eps_b = _fbits(hp["norm_eps"])
        toks = list(range(K))
        def fp8_k(wb, xb, yb):
            w, rows, k = wb
            g.launch(f"k_f8_{k}_n1t{K}r16", ((rows + 15) // 16, 1, 1), (32 * ((k + 511) // 512), 1, 1),
                     [w, xb, yb, rows, k, k, rows] + toks)
        ct, st = m.rope_win
        g.graph_begin()
        fp8_k(self.main_proj[0], h37, self.s_main)
        fp8_k(self.main_proj[1], h38, self.s_tmp); g.barrier()
        g.launch("k_add_scaled", ((K * dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main, self.s_tmp, _fbits(1.0), K * dim]); g.barrier()
        fp8_k(self.main_proj[2], h39, self.s_tmp); g.barrier()
        g.launch("k_add_scaled", ((K * dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main, self.s_tmp, _fbits(1.0), K * dim]); g.barrier()
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.s_main, self.main_norm, self.s_tmp, dim, eps_b]); g.barrier()
        for s_idx, b in enumerate(self.blocks):
            fp8_k(b["wkv"], self.s_tmp, self.kv1); g.barrier()
            g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.kv1, b["kv_norm"], self.kv1n, hd, eps_b]); g.barrier()
            g.launch("k_rope_multi", (1, K, 1), (32, 1, 1), [self.kv1n, ct, st, 1, hd, hp["rope_dim"], self._fm_pos, 0]); g.barrier()
            g.launch("k_copy_slot_multi", (2, K, 1), (256, 1, 1), [self.kv1n, self._fm_kv_ptrs[s_idx], self._fm_pos, win - 1, hd]); g.barrier()
        gr = g.graph_end()
        self._gr_feed[key] = gr
        return gr

    def feed_main(self, h37, h38, h39, pos, sync=True):
        gr = self._get_feed_graph(h37, h38, h39, 1)
        if gr is not None:
            struct.pack_into("<I", self._fm_pos_mv, 0, int(pos))
            self.g.graph_launch(gr)
            if sync: self.g.finish()
            else: self.g._kick()
            return
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, win = hp["dim"], hp["head_dim"], hp["window"]
        m._fp8(self.main_proj[0], h37, self.s_main[0])
        m._fp8(self.main_proj[1], h38, self.s_tmp[0]); g.barrier()
        g.launch("k_add_scaled", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main[0], self.s_tmp[0], _fbits(1.0), dim]); g.barrier()
        m._fp8(self.main_proj[2], h39, self.s_tmp[0]); g.barrier()
        g.launch("k_add_scaled", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main[0], self.s_tmp[0], _fbits(1.0), dim]); g.barrier()
        m._rmsnorm(self.s_main[0], self.main_norm, self.s_tmp[0], dim); g.barrier()
        slot = pos % win
        for b in self.blocks:
            m._fp8(b["wkv"], self.s_tmp[0], self.kv1[0]); g.barrier()
            m._rmsnorm(self.kv1[0], b["kv_norm"], self.kv1n[0], hd); g.barrier()
            m._rope(self.kv1n[0], 1, hd, pos, False, 0); g.barrier()
            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.kv1n[0], b["win_kv"], slot, hd]); g.barrier()
        if sync:
            g.finish()
        else:
            g._kick()

    def feed_main_k(self, h37, h38, h39, K, pos0, sync=True):
        """Batched K-token feed_main (1-dispatch PM4 graph for K=1..6, zero CPU launch overhead!)."""
        if K == 1:
            return self.feed_main(h37[0], h38[0], h39[0], pos0, sync=sync)
        if K > 6:
            for off in range(0, K, 6):
                ck = min(6, K - off)
                self.feed_main_k(h37[off:off + ck], h38[off:off + ck], h39[off:off + ck], ck, pos0 + off, sync=(sync and off + ck >= K))
            return
        gr = self._get_feed_graph(h37, h38, h39, K)
        if gr is not None:
            struct.pack_into(f"<{K}I", self._fm_pos_mv, 0, *(int(pos0 + j) for j in range(K)))
            self.g.graph_launch(gr)
            if sync: self.g.finish()
            else: self.g._kick()
            return
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, win = hp["dim"], hp["head_dim"], hp["window"]
        eps_b = _fbits(hp["norm_eps"])
        toks = list(range(K))
        def fp8_k(wb, xb, yb):
            w, rows, k = wb
            g.launch(f"k_f8_{k}_n1t{K}r16", ((rows + 15) // 16, 1, 1), (32 * ((k + 511) // 512), 1, 1),
                     [w, xb, yb, rows, k, k, rows] + toks)
        fp8_k(self.main_proj[0], h37, self.s_main)
        fp8_k(self.main_proj[1], h38, self.s_tmp); g.barrier()
        g.launch("k_add_scaled", ((K * dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main, self.s_tmp, _fbits(1.0), K * dim]); g.barrier()
        fp8_k(self.main_proj[2], h39, self.s_tmp); g.barrier()
        g.launch("k_add_scaled", ((K * dim + 255) // 256, 1, 1), (256, 1, 1), [self.s_main, self.s_tmp, _fbits(1.0), K * dim]); g.barrier()
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.s_main, self.main_norm, self.s_tmp, dim, eps_b]); g.barrier()
        ct, st = m.rope_win
        for b in self.blocks:
            fp8_k(b["wkv"], self.s_tmp, self.kv1); g.barrier()
            g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.kv1, b["kv_norm"], self.kv1n, hd, eps_b]); g.barrier()
            g.launch("k_rope_batch", (1, K, 1), (32, 1, 1), [self.kv1n, ct, st, 1, hd, hp["rope_dim"], pos0, 0]); g.barrier()
            g.launch("k_copy_slot_batch", (2, K, 1), (256, 1, 1), [self.kv1n, b["win_kv"], pos0, win - 1, hd]); g.barrier()
        if sync:
            g.finish()
        else:
            g._kick()

    def draft(self, anchor_token, pos, pmin=0.4, max_k=5, pcum=0.0, return_confs=False,
              temperature=0.0, top_p=1.0, top_k=0, draft_seed=0, return_q=False, pilot_gate=None):
        """Generate up to max_k drafts using 4-bit dot2+LDS draft head + early SpecPilot cut + batched MoE/attn.
        When temperature > 0.0, samples drafts from DSpark's temperature-scaled distribution q(x) in deterministic lockstep
        across both ranks so verify_sample_speculative performs full Leviathan p/q rejection sampling (100% lossless!)."""
        if not self.loaded or pos < 1:
            if return_q: return ([], [], [])
            return ([], []) if return_confs else []
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, inter = hp["dim"], hp["head_dim"], hp["moe_inter"]
        lnh, win = m.local_nh, hp["window"]
        B = self.block_size
        lim_b = _fbits(hp["swiglu_limit"]); attn_sc = _fbits(hd ** -0.5)

        _ds_prof = os.environ.get("ATHENA_DS_PROF") == "1"
        if _ds_prof:
            tp = {"init": 0.0, "attn": 0.0, "net": 0.0, "rt": 0.0, "moe": 0.0, "pre": 0.0, "head": 0.0, "mk": 0.0}
            _t0 = time.perf_counter()
        anc_emb = (m.embed_u16[anchor_token].astype(np.uint32) << 16).view(np.float32)
        self.h0[0] = anc_emb[None, :]
        self.h0[1:B] = self._noise_h0
        self.pre0[:B] = 0.0; self.pre0[:B, 0] = 1.0
        struct.pack_into(f"<{B}I", self._pos_buf_mv, 0, *(pos + 1 + bi for bi in range(B)))

        n_win = min(pos + 1, win)
        if not (n_win == win and self._last_n_win == win):
            n_idx = n_win + B
            row_ix = np.empty(n_idx, dtype=np.int32)
            row_ix[:n_win] = m.s_win_idxs[:n_win]
            row_ix[n_win:n_idx] = np.arange(win, win + B, dtype=np.int32)
            self.idxs[:, :n_idx] = row_ix[None, :]
            self.n_idxs[:] = n_idx
            self._last_n_win = n_win
        xn_b = self.xn.ctypes.data; e1_b = self.eh1.ctypes.data; e3_b = self.eh3.ctypes.data
        ea_b = self.eha.ctypes.data; eo_b = self.eo.ctypes.data
        if _ds_prof:
            tp["init"] = time.perf_counter() - _t0

        for s_idx, (b, (gr_attn, gr3_gate, gr3_sh, gr4)) in enumerate(zip(self.blocks, self._grs)):
            if _ds_prof: _t0 = time.perf_counter()
            g.graph_launch(gr_attn)
            if m.world > 1:
                g.finish()
                if _ds_prof: _t1 = time.perf_counter(); tp["attn"] += _t1 - _t0
                m.link.exchange_raw(self._tx_mv, self._rx_mv)
                if _ds_prof: tp["net"] += time.perf_counter() - _t1
            else:
                g.barrier()
                if _ds_prof: tp["attn"] += time.perf_counter() - _t0

            # Zero-drain overlapped FFN!
            if _ds_prof: _t0 = time.perf_counter()
            g.graph_launch(gr3_gate)
            fence_r = g.submit()
            g.graph_launch(gr3_sh)
            g._kick()
            g.wait(fence_r)

            c_ds_done = False
            if self._c_ds_ok:
                cq = self._c_q
                cq.put = g._put; cq.committed = g._committed; cq.koff = g._koff
                cq.open = 1 if g._open else 0; cq.code_dirty = 1 if g.code_dirty else 0
                st = g._state
                if st:
                    cq.st_valid = 1
                    cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz = st
                else:
                    cq.st_valid = 0
                rc_ds = self._c_ds_fn(
                    ctypes.byref(cq), self._c_ks, ctypes.byref(self._c_ms),
                    self.gate.ctypes.data, b["gate_b"].ctypes.data, b["slot_ptrs"].ctypes.data,
                    B, self.n_experts, self.top_k, float(hp["route_scale"]),
                    dim, inter, lim_b,
                )
                if rc_ds >= 0:
                    g._put = cq.put; g._committed = cq.committed; g._koff = cq.koff
                    g._open = bool(cq.open); g.code_dirty = bool(cq.code_dirty)
                    if cq.st_valid:
                        g._state = (cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz)
                    if _ds_prof: _t1 = time.perf_counter(); tp["rt"] += _t1 - _t0; _t0 = _t1
                    g.finish()
                    if _ds_prof: _t1 = time.perf_counter(); tp["moe"] += _t1 - _t0
                    m.link.exchange_raw(self._tx_mv, self._rx_mv)
                    if _ds_prof: tp["net"] += time.perf_counter() - _t1
                    c_ds_done = True

            if not c_ds_done:
                gl = np.array(self.gate[:B], copy=True)
                sp = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
                sc = np.sqrt(sp)
                top_e = np.sort(np.argpartition(-(sc + b["gate_b"][None, :]), self.top_k - 1, axis=-1)[:, :self.top_k], axis=-1)
                tw = np.take_along_axis(sc, top_e, axis=-1)
                tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]
                if _ds_prof: _t1 = time.perf_counter(); tp["rt"] += _t1 - _t0; _t0 = _t1

                by_exp = {}
                for bi in range(B):
                    for ki in range(self.top_k):
                        eid = int(top_e[bi, ki])
                        if eid in b["experts"]:
                            by_exp.setdefault(eid, []).append((bi, float(tw[bi, ki])))

                tok_slots = [[] for _ in range(B)]
                if by_exp:
                    cur = 0
                    w_l = []; s_l = []; x_l = []; y_l = []
                    w2_l = []; s2_l = []; x2_l = []; y2_l = []
                    p8_by = {2: [], 3: [], 4: []}
                    rw_all = []
                    inter4 = inter * 4; dim4 = dim * 4
                    for eid in sorted(by_exp):
                        sl = b["experts"][eid]; pairs = by_exp[eid]
                        for off in range(0, len(pairs), 4):
                            ch = pairs[off:off + 4]
                            nt = len(ch)
                            if nt == 1:
                                tok0, w0 = ch[0]
                                rw_all.append(w0); tok_slots[tok0].append(cur)
                                w_l.append(sl[6]); w_l.append(sl[8]); s_l.append(sl[7]); s_l.append(sl[9])
                                xt = xn_b + tok0 * dim4
                                x_l.append(xt); x_l.append(xt)
                                y_l.append(e1_b + cur * inter4); y_l.append(e3_b + cur * inter4)
                                w2_l.append(sl[10]); s2_l.append(sl[11])
                                x2_l.append(ea_b + cur * inter4); y2_l.append(eo_b + cur * dim4)
                            else:
                                t_c = []
                                for bi, (tok, wv) in enumerate(ch):
                                    t_c.append(tok); rw_all.append(wv); tok_slots[tok].append(cur + bi)
                                p8_by[nt].append((sl, t_c, cur))
                            cur += nt
                    n1 = len(w2_l)
                    if n1:
                        struct.pack_into(f"<{2*n1}Q", self._me_w_mv, 0, *w_l)
                        struct.pack_into(f"<{2*n1}Q", self._me_s_mv, 0, *s_l)
                        struct.pack_into(f"<{2*n1}Q", self._me_x_mv, 0, *x_l)
                        struct.pack_into(f"<{2*n1}Q", self._me_y_mv, 0, *y_l)
                        struct.pack_into(f"<{n1}Q", self._me_w2_mv, 0, *w2_l)
                        struct.pack_into(f"<{n1}Q", self._me_s2_mv, 0, *s2_l)
                        struct.pack_into(f"<{n1}Q", self._me_x2_mv, 0, *x2_l)
                        struct.pack_into(f"<{n1}Q", self._me_y2_mv, 0, *y2_l)
                    struct.pack_into(f"<{cur}f", self._me_rw_mv, 0, *rw_all)
                    p8_ranges = []
                    if self._has_p8_me:
                        o1 = 0; ot1 = 0; o2 = 0; ot2 = 0
                        pw_l = []; ps_l = []; px_l = []; py_l = []; pt_l = []
                        pw2_l = []; ps2_l = []; px2_l = []; py2_l = []; pt2_l = []
                        for cnt in (2, 3, 4):
                            jlist = p8_by[cnt]
                            if not jlist: continue
                            nj = len(jlist)
                            p8_ranges.append((cnt, o1, 2 * nj, ot1, o2, nj, ot2))
                            seq_c = self._seq_c[cnt]
                            for sl, t_c, s0 in jlist:
                                pw_l.append(sl[6]); pw_l.append(sl[8]); ps_l.append(sl[7]); ps_l.append(sl[9])
                                px_l.append(xn_b); px_l.append(xn_b)
                                py_l.append(e1_b + s0 * inter4); py_l.append(e3_b + s0 * inter4)
                                pt_l.extend(t_c); pt_l.extend(t_c)
                                pw2_l.append(sl[10]); ps2_l.append(sl[11])
                                px2_l.append(ea_b + s0 * inter4); py2_l.append(eo_b + s0 * dim4)
                                pt2_l.extend(seq_c)
                            o1 += 2 * nj; ot1 += 2 * nj * cnt; o2 += nj; ot2 += nj * cnt
                        if pw_l:
                            struct.pack_into(f"<{len(pw_l)}Q", self._p8_w_mv, 0, *pw_l)
                            struct.pack_into(f"<{len(ps_l)}Q", self._p8_s_mv, 0, *ps_l)
                            struct.pack_into(f"<{len(px_l)}Q", self._p8_x_mv, 0, *px_l)
                            struct.pack_into(f"<{len(py_l)}Q", self._p8_y_mv, 0, *py_l)
                            struct.pack_into(f"<{len(pt_l)}I", self._p8_t_mv, 0, *pt_l)
                            struct.pack_into(f"<{len(pw2_l)}Q", self._p8_w2_mv, 0, *pw2_l)
                            struct.pack_into(f"<{len(ps2_l)}Q", self._p8_s2_mv, 0, *ps2_l)
                            struct.pack_into(f"<{len(px2_l)}Q", self._p8_x2_mv, 0, *px2_l)
                            struct.pack_into(f"<{len(py2_l)}Q", self._p8_y2_mv, 0, *py2_l)
                            struct.pack_into(f"<{len(pt2_l)}I", self._p8_t2_mv, 0, *pt2_l)
                    if n1:
                        g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                                 [self.me_w, self.me_s, self.me_x, self.me_y, inter, dim])
                    if p8_ranges:
                        for cnt, r_o1, r_n1c, r_ot1, _, _, _ in p8_ranges:
                            g.launch(f"k_p8_5120_t{cnt}_me", ((inter + 31) // 32, r_n1c, 1), (128, 1, 1),
                                     [self.p8_w[r_o1:], self.p8_s[r_o1:], self.p8_x[r_o1:], self.p8_y[r_o1:], self.p8_t[r_ot1:], dim, inter, inter])
                    elif not self._has_p8_me:
                        for cnt in (2, 3, 4):
                            for sl, t_c, s0 in p8_by[cnt]:
                                g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl[0], sl[1], xn_b, e1_b + s0 * inter4, dim, inter, inter] + t_c)
                                g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl[2], sl[3], xn_b, e3_b + s0 * inter4, dim, inter, inter] + t_c)
                    g.barrier()
                    g.launch("k_swiglu_me", ((inter + 255) // 256, cur, 1), (256, 1, 1),
                             [self.eh1, self.eh3, self.eha, self.me_rw, inter, lim_b])
                    g.barrier()
                    if n1:
                        g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                                 [self.me_w2, self.me_s2, self.me_x2, self.me_y2, dim, inter])
                    if p8_ranges:
                        for cnt, _, _, _, r_o2, r_n2c, r_ot2 in p8_ranges:
                            g.launch(f"k_p8_2304_t{cnt}_me", ((dim + 31) // 32, r_n2c, 1), (128, 1, 1),
                                     [self.p8_w2[r_o2:], self.p8_s2[r_o2:], self.p8_x2[r_o2:], self.p8_y2[r_o2:], self.p8_t2[r_ot2:], inter, dim, dim])
                    elif not self._has_p8_me:
                        for cnt in (2, 3, 4):
                            seq_c = list(self._seq_c[cnt])
                            for sl, t_c, s0 in p8_by[cnt]:
                                g.launch(f"k_p8_2304_t{cnt}", ((dim + 31) // 32, 1, 1), (128, 1, 1), [sl[4], sl[5], ea_b + s0 * inter4, eo_b + s0 * dim4, inter, dim, dim] + seq_c)
                    g.barrier()

                t_cnts = [len(v) for v in tok_slots]
                struct.pack_into(f"<{B}I", self._tok_cnt_mv, 0, *t_cnts)
                for tok, v in enumerate(tok_slots):
                    if v: struct.pack_into(f"<{len(v)}I", self._tok_map_mv, tok * 32, *v)
                if m.world > 1:
                    g.launch("k_reduce_tok_bf16", ((dim + 511) // 512, B, 1), (256, 1, 1),
                             [self.sub, self.eo, self.tok_map, self.tok_cnt, self.tx_bf, dim])
                    g.finish()
                    if _ds_prof: _t1 = time.perf_counter(); tp["moe"] += _t1 - _t0
                    m.link.exchange_raw(self._tx_mv, self._rx_mv)
                    if _ds_prof: tp["net"] += time.perf_counter() - _t1
                else:
                    for tok, v in enumerate(tok_slots):
                        for sl_i in v:
                            g.launch("k_add_scaled", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.sub[tok], self.eo[sl_i], _fbits(1.0), dim]); g.barrier()
                    if _ds_prof: tp["moe"] += time.perf_counter() - _t0
            g.graph_launch(gr4); g.barrier()

        # 1. Collapse + norm ONLY (0.05 ms!) -> check draft 0 confidence & SpecPilot gate BEFORE running the draft head!
        if _ds_prof: _t0 = time.perf_counter()
        g.graph_launch(self._gr_pre); g.finish()
        lim_k = min(B, max_k)
        pmin_head = pcum if pcum > 0.0 else min(pmin, 0.25)
        x_conf_dots = np.dot(np.array(self.x[:B], copy=True), self.conf_proj[:dim])
        mk0 = (self.mk_embed_u16[anchor_token].astype(np.uint32) << 16).view(np.float32)
        c0_l = float(x_conf_dots[0] + np.dot(self.conf_proj[dim:], mk0))
        c0 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, c0_l))))
        if _ds_prof: tp["pre"] = time.perf_counter() - _t0
        cut0 = (lim_k <= 0) or (pmin_head > 0.0 and c0 < pmin_head)
        pg_pchain = 1.0; pg_exp = 1.0; pg_best = 0.0
        if not cut0 and pilot_gate is not None:
            pg_best = 1.0 / (pilot_gate[0] + pilot_gate[1])
            can_imp, _, _, _ = SpecPilot.can_improve_from(
                pilot_gate, 0, pg_pchain, pg_exp, pg_best, c0, lim_k
            )
            if not can_imp:
                cut0 = True
        if cut0:
            if _ds_prof and m.rank == 0:
                print("DS_PROF(cut0):", " ".join(f"{k}={v*1e3:.2f}" for k, v in tp.items()), f"tot={sum(tp.values())*1e3:.2f}", file=sys.stderr, flush=True)
            if return_q: return ([], [], [])
            return ([], []) if return_confs else []

        # 2. Fast 4-bit draft head + FUSED bi=0 Markov add in ONE submission (keeps logits[0] hot in 32 MB MALL!)
        if _ds_prof: _t0 = time.perf_counter()
        self.s_mk_e[:] = mk0
        g.graph_launch(self._gr_head)
        g.barrier()
        g.launch("k_mk_i4_add", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1), [self.mk_i4, self.mk_sc4, self.s_mk_e, self.logits[0], m.local_vocab])
        g.barrier()
        if _ds_prof: g.finish(); tp["head"] = time.perf_counter() - _t0; _t0 = time.perf_counter()

        # 3. Sequential confidence + SpecPilot gate (BEFORE mk_head_w!) + Markov bias + greedy or p/q sampled token!
        drafts = []; confs = []; q_dists = []
        prev_tok = anchor_token
        cum_p = 1.0
        do_samp = (temperature > 0.0)
        d_rng = np.random.default_rng(int(draft_seed)) if do_samp else None
        k_cap = min(self._ds_kcap, max(32, int(top_k))) if (do_samp and top_k > 0) else self._ds_kcap
        ds_nb = k_cap * 8
        # Narrower delta_q for 4-bit draft proposal q(x) avoids 64/wave overflow retries (target verify stays 100% exact!)
        delta_q = 6.5 * max(1.0, float(temperature)) if do_samp else 6.5
        for bi in range(lim_k):
            if bi == 0:
                conf = c0
                if pcum > 0.0:
                    if cum_p * conf < pcum: break
                else:
                    if pmin_head > 0.0 and conf < pmin_head: break
            else:
                mk_e = (self.mk_embed_u16[prev_tok].astype(np.uint32) << 16).view(np.float32)
                conf_l = float(x_conf_dots[bi] + np.dot(self.conf_proj[dim:], mk_e))
                conf = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, conf_l))))
                if pcum > 0.0:
                    if cum_p * conf < pcum: break
                else:
                    if pmin > 0.0 and conf < pmin: break
                if pilot_gate is not None:
                    can_imp, _, _, _ = SpecPilot.can_improve_from(
                        pilot_gate, bi, pg_pchain, pg_exp, pg_best, conf, lim_k
                    )
                    if not can_imp:
                        break
                self.s_mk_e[:] = mk_e
                g.launch("k_mk_i4_add", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1), [self.mk_i4, self.mk_sc4, self.s_mk_e, self.logits[bi], m.local_vocab])
                g.barrier()
            if not do_samp:
                nxt = m.greedy_token(self.logits[bi])
                q_dists.append(None)
                eff_conf = conf
            else:
                m._gpu_pack_topk_row_f32(self.logits[bi], self._ds_tx, k_cap=k_cap, delta=delta_q)
                tx_v = self._ds_tx[:k_cap]
                tx_i = self._ds_tx[k_cap:2 * k_cap].view(np.int32)
                if m.world > 1:
                    m.link.exchange_raw(self._ds_tx_mv[:ds_nb], self._ds_rx_mv[:ds_nb])
                    rx_v = self._ds_rx[:k_cap]
                    rx_i = self._ds_rx[k_cap:2 * k_cap].view(np.int32)
                    m_tx = tx_v > -1e29; m_rx = rx_v > -1e29
                    if np.any(m_tx) and np.any(m_rx):
                        vals = np.concatenate([tx_v[m_tx], rx_v[m_rx]]).astype(np.float64)
                        gids = np.concatenate([tx_i[m_tx], rx_i[m_rx]]).astype(np.int64)
                    elif np.any(m_tx):
                        vals = tx_v[m_tx].astype(np.float64); gids = tx_i[m_tx].astype(np.int64)
                    elif np.any(m_rx):
                        vals = rx_v[m_rx].astype(np.float64); gids = rx_i[m_rx].astype(np.int64)
                    else:
                        vals = np.concatenate([tx_v, rx_v]).astype(np.float64)
                        gids = np.concatenate([tx_i, rx_i]).astype(np.int64)
                else:
                    m_tx = tx_v > -1e29
                    if np.any(m_tx):
                        vals = tx_v[m_tx].astype(np.float64); gids = tx_i[m_tx].astype(np.int64)
                    else:
                        vals = tx_v.astype(np.float64); gids = tx_i.astype(np.int64)
                order = np.lexsort((gids, -vals))
                vals = vals[order]; gids = gids[order]
                if top_k > 0:
                    vals = vals[:top_k]; gids = gids[:top_k]
                qp = np.exp((vals - vals[0]) / max(float(temperature), 1e-5))
                qp /= np.sum(qp)
                if 0.0 < top_p < 1.0:
                    cdf = np.cumsum(qp)
                    cut = min(int(np.searchsorted(cdf, top_p)) + 1, len(qp))
                    qp = qp[:cut]; gids = gids[:cut]; qp /= np.sum(qp)
                idx_ch = int(d_rng.choice(len(gids), p=qp))
                nxt = int(gids[idx_ch])
                q_tok = float(qp[idx_ch])
                # At T>0, geometric mean of confidence_head and sampled token probability q(nxt)
                # separates accepted top-samples (q_tok>=0.70 -> 84-93% acc) from doomed tail samples (q_tok<0.15 -> 17-23% acc).
                eff_conf = math.sqrt(max(0.0, conf * q_tok))
                q_dists.append((gids, qp))
            cum_p *= eff_conf
            if pilot_gate is not None:
                _, pg_pchain, pg_exp, pg_best = SpecPilot.can_improve_from(
                    pilot_gate, bi, pg_pchain, pg_exp, pg_best, eff_conf, bi + 1
                )
            drafts.append(nxt); confs.append(eff_conf)
            prev_tok = nxt
        if _ds_prof and m.rank == 0:
            tp["mk"] = time.perf_counter() - _t0
            print(f"DS_PROF(n={len(drafts)}):", " ".join(f"{k}={v*1e3:.2f}" for k, v in tp.items()), f"tot={sum(tp.values())*1e3:.2f}", file=sys.stderr, flush=True)
        if return_q:
            return drafts, confs, q_dists
        return (drafts, confs) if return_confs else drafts

    def _ensure_batch(self):
        """Lazily allocate batched DSpark buffers for B = 2..32 simultaneous conversations (N_ds <= 160)."""
        if getattr(self, "_b_ready", False):
            return
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        MAX_B = 64
        MAX_N = MAX_B * self.block_size  # 320
        MS = MAX_N * self.top_k          # 960

        self.b_h0 = g.alloc((MAX_N, hc, dim), np.float32, MEM_CACHED)
        self.b_h1 = g.alloc((MAX_N, hc, dim), np.float32, MEM_CACHED)
        self.b_pre0 = g.alloc((MAX_N, hc), np.float32, MEM_CACHED)
        self.b_pre1 = g.alloc((MAX_N, hc), np.float32, MEM_CACHED)
        self.b_post = g.alloc((MAX_N, hc), np.float32, MEM_CACHED)
        self.b_comb = g.alloc((MAX_N, hc, hc), np.float32, MEM_CACHED)
        self.b_rsq = g.alloc(MAX_N, np.float32, MEM_CACHED)
        self.b_hc_part = g.alloc((MAX_N, 24, 8), np.float32, MEM_CACHED)
        self.b_x = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_xn = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_xn_hd = g.alloc((192, dim), np.float32, MEM_CACHED)
        self.b_xbf = g.alloc(max(320 * dim, MAX_N * lnh * hd), np.uint16, MEM_CACHED)
        self.b_ao_bf = g.alloc((MAX_N, lnh * hd), np.uint16, MEM_CACHED)
        self.b_qr = g.alloc((MAX_N, ql), np.float32, MEM_CACHED)
        self.b_qrn = g.alloc((MAX_N, ql), np.float32, MEM_CACHED)
        self.b_q = g.alloc((MAX_N, lnh, hd), np.float32, MEM_CACHED)
        self.b_kv1 = g.alloc((MAX_N, hd), np.float32, MEM_CACHED)
        self.b_kv1n = g.alloc((MAX_N, hd), np.float32, MEM_CACHED)
        self.b_ao = g.alloc((MAX_N, lnh, hd), np.float32, MEM_CACHED)
        self.b_woa = g.alloc((MAX_N, log_, ol), np.float32, MEM_CACHED)
        self.b_sub = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_gate = g.alloc((max(320, MAX_N), self.n_experts), np.float32, MEM_CACHED)
        self.b_sh1 = g.alloc((MAX_N, m.local_inter), np.float32, MEM_CACHED)
        self.b_sh3 = g.alloc((MAX_N, m.local_inter), np.float32, MEM_CACHED)
        self.b_sha = g.alloc((MAX_N, m.local_inter), np.float32, MEM_CACHED)
        self.b_tx_bf = g.alloc((MAX_N, dim), np.uint16, MEM_CACHED)
        self.b_rx_bf = g.alloc((MAX_N, dim), np.uint16, MEM_CACHED)
        self._b_tx_mv = memoryview(self.b_tx_bf).cast("B")
        self._b_rx_mv = memoryview(self.b_rx_bf).cast("B")
        self.b_pos = g.alloc(MAX_N, np.uint32, MEM_CACHED)
        self.b_wpos = g.alloc(MAX_N, np.uint32, MEM_CACHED)
        self.b_kv0_p = g.alloc((3, MAX_N), np.uint64, MEM_CACHED)
        self.b_idxs = g.alloc((MAX_N, self.idx_stride), np.int32, MEM_CACHED)
        self.b_n_idxs = g.alloc(MAX_N, np.uint32, MEM_CACHED)

        # Batched MoE scratch (MS = 480)
        self.b_gidx = g.alloc(MS, np.uint32, MEM_CACHED)
        self.b_ex_bf = g.alloc((MS, dim), np.uint16, MEM_CACHED)
        self.b_eh1 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.b_eh3 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.b_eha = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.b_eha_bf = g.alloc((MS, inter), np.uint16, MEM_CACHED)
        self.b_eo = g.alloc((MS, dim), np.float32, MEM_CACHED)
        self.b_tok_map = g.alloc((MAX_N, 8), np.uint32, MEM_CACHED)
        self.b_tok_w = g.alloc((MAX_N, 8), np.float32, MEM_CACHED)
        self.b_tok_cnt = g.alloc(MAX_N, np.uint32, MEM_CACHED)
        self.b_me_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_me_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_me_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_me_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_me_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_me_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_me_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_me_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_p8_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_p8_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_p8_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_p8_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_p8_t = g.alloc(MS * 8, np.uint32, MEM_CACHED)
        self.b_p8_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_p8_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_p8_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_p8_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_p8_t2 = g.alloc(MS * 4, np.uint32, MEM_CACHED)
        self.b_wm_a = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_wm_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_wm_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_wm_c = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.b_wm_m = g.alloc(MS * 2, np.uint32, MEM_CACHED)
        self.b_wm_a2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_wm_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_wm_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_wm_c2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.b_wm_m2 = g.alloc(MS, np.uint32, MEM_CACHED)

        # Position-packed draft head (<= 192 active rows!) + batched Markov + batched feed_main buffers
        self.b_logits = g.alloc((192, m.local_vocab), np.float32, MEM_CACHED)
        self.b_mk_e = g.alloc((MAX_B, 256), np.float32, MEM_CACHED)
        self.b_mk_ridx = g.alloc(MAX_B, np.uint32, MEM_CACHED)
        self.b_fm0 = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_fm1 = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_fm2 = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_fm_out = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self.b_fm_tmp = g.alloc((MAX_N, dim), np.float32, MEM_CACHED)
        self._c_db_ok = False
        if _C_DS_BATCH_MOE is not None:
            _dkn = (
                "k_mxfp4_w1w3_me", "k_mxfp4_w2_me", "k_wmma_mxfp4_v3_me",
                "k_p8_5120_t2_me", "k_p8_5120_t3_me", "k_p8_5120_t4_me",
                "k_p8_2304_t2_me", "k_p8_2304_t3_me", "k_p8_2304_t4_me",
                "k_swiglu", "k_f32_to_bf16", "k_reduce_tok_w_f32", "k_gather_rows_bf16",
            )
            if all(kn in g.kernels for kn in _dkn):
                self._c_db_ks = (_DsKfdKernel * 13)()
                for idx_k, kn in enumerate(_dkn):
                    kk = g.kernels[kn]
                    self._c_db_ks[idx_k] = _DsKfdKernel(
                        kk.pgm, kk.pgm_lo, kk.pgm_hi, kk.rsrc1, kk.rsrc2_eff, kk.rsrc3,
                        kk.lds, kk.kernarg_size, kk.kcp, 0,
                    )
                self._c_db_q = _DsKfdQueue(
                    ring=g._ring_va, rptr=g._gart_va, wptr=g._gart_va + 64,
                    doorbell=ctypes.addressof(g._doorbell),
                    karg_base=g._karg_va, karg_va=g._karg_va,
                    put=0, committed=0, rmask=g._rmask, koff=0, karg_sz=g._karg_sz,
                    open=0, code_dirty=0,
                    st_pgm=0, st_rsrc1=0, st_rsrc2=0, st_rsrc3=0, st_bx=0, st_by=0, st_bz=0, st_valid=0,
                )
                self._c_db_bufs = _DsMdBufs(
                    self.b_me_w.ctypes.data, self.b_me_s.ctypes.data, self.b_me_x.ctypes.data, self.b_me_y.ctypes.data,
                    self.b_me_w2.ctypes.data, self.b_me_s2.ctypes.data, self.b_me_x2.ctypes.data, self.b_me_y2.ctypes.data,
                    self.b_wm_a.ctypes.data, self.b_wm_w.ctypes.data, self.b_wm_s.ctypes.data, self.b_wm_c.ctypes.data,
                    self.b_wm_m.ctypes.data,
                    self.b_wm_a2.ctypes.data, self.b_wm_w2.ctypes.data, self.b_wm_s2.ctypes.data, self.b_wm_c2.ctypes.data,
                    self.b_wm_m2.ctypes.data,
                    self.b_p8_w.ctypes.data, self.b_p8_s.ctypes.data, self.b_p8_x.ctypes.data, self.b_p8_y.ctypes.data,
                    self.b_p8_t.ctypes.data,
                    self.b_p8_w2.ctypes.data, self.b_p8_s2.ctypes.data, self.b_p8_x2.ctypes.data, self.b_p8_y2.ctypes.data,
                    self.b_p8_t2.ctypes.data,
                    self.b_xn.ctypes.data, self.b_ex_bf.ctypes.data, self.b_eh1.ctypes.data, self.b_eh3.ctypes.data,
                    self.b_eha.ctypes.data, self.b_eha_bf.ctypes.data, self.b_eo.ctypes.data,
                )
                self._c_db_ok = True
        self._b_graphs = {}
        self._b_ready = True

    def _get_b_graphs(self, B_s):
        """Pre-record PM4 graphs for the 3 DSpark layers at batch size B_s (cuts 6-10 ms Python launch overhead!)."""
        if B_s in self._b_graphs:
            return self._b_graphs[B_s]
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, hc = hp["dim"], hp["head_dim"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        BLK = self.block_size; N = B_s * BLK; gy64 = (N + 63) // 64
        eps_b = _fbits(hp["norm_eps"]); hc_b = _fbits(hp["hc_eps"]); lim_b = _fbits(hp["swiglu_limit"])
        R, W = self.rank, self.world
        hc_chunks = self._hc_chunks(N)
        gt_chunks = [(c, min(c + 6, N)) for c in range(0, N, 6)]

        def fp8_v3(wb, xb, yb, convert_x=True):
            w, rows, k = wb
            if convert_x:
                g.launch("k_f32_to_bf16", ((N * k + 511) // 512, 1, 1), (256, 1, 1), [xb, self.b_xbf, N * k]); g.barrier()
            g.launch("k_wmma_fp8_v3", ((rows + 63) // 64, gy64, 1), (128, 1, 1), [self.b_xbf, w, yb, N, rows, k])

        blk_grs = []
        for s_idx, blk in enumerate(self.blocks):
            g.graph_begin()
            for c0, c1 in hc_chunks:
                ck = c1 - c0
                g.launch(f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1),
                         [blk["hc_attn_fn"], self.b_h0[c0:], self.b_hc_part[c0:], 24, hc * dim])
            g.launch("k_vec_ss_batch", (N, 1, 1), (256, 1, 1), [self.b_h0, self.b_rsq, hc * dim, eps_b])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_h0, self.b_pre0, self.b_x, dim]); g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (N, 1, 1), (32, 1, 1),
                     [self.b_hc_part, self.b_rsq, blk["hc_attn_scale"], blk["hc_attn_base"], self.b_pre1, self.b_post, self.b_comb, hc_b])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.b_x, blk["attn_norm"], self.b_xn, dim, eps_b]); g.barrier()
            fp8_v3(blk["wq_a"], self.b_xn, self.b_qr, convert_x=True)
            fp8_v3(blk["wkv"], self.b_xn, self.b_kv1, convert_x=False); g.barrier()
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.b_qr, blk["q_norm"], self.b_qrn, ql, eps_b])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.b_kv1, blk["kv_norm"], self.b_kv1n, hd, eps_b]); g.barrier()
            fp8_v3(blk["wq_b"], self.b_qrn, self.b_q, convert_x=True); g.barrier()
            ct, st = m.rope_win
            g.launch("k_rope_multi", (1, N, 1), (32, 1, 1), [self.b_kv1n, ct, st, 1, hd, hp["rope_dim"], self.b_pos, 0])
            g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.b_q, ct, st, lnh, hd, hp["rope_dim"], self.b_pos, 0]); g.barrier()
            g.launch("k_copy_slot_multi", (2, N, 1), (256, 1, 1), [self.b_kv1n, self.b_kv0_p[s_idx], self.b_wpos, 0x7fffffff, hd]); g.barrier()
            if N >= 16:
                g.launch("k_wmma_mqa_2kv_multi", (lnh // 16, N, 1), (128, 1, 1),
                         [self.b_q, self.b_kv0_p[s_idx], self.b_kv0_p[s_idx], blk["attn_sink"], self.b_idxs, self.b_n_idxs, self.b_ao, lnh, self.idx_stride, hp["window"] + BLK, _fbits(hd ** -0.5)])
            else:
                g.launch("k_sparse_attn_2kv_multi", (lnh, N, 1), (256, 1, 1),
                         [self.b_q, self.b_kv0_p[s_idx], self.b_kv0_p[s_idx], blk["attn_sink"], self.b_idxs, self.b_n_idxs, self.b_ao, lnh, self.idx_stride, hp["window"] + BLK, _fbits(hd ** -0.5)])
            g.barrier()
            g.launch("k_rope_multi", (lnh, N, 1), (32, 1, 1), [self.b_ao, ct, st, lnh, hd, hp["rope_dim"], self.b_pos, 1]); g.barrier()
            g.launch("k_f32_to_bf16", ((N * lnh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.b_ao, self.b_ao_bf, N * lnh * hd]); g.barrier()
            g.launch("k_wmma_fp8_v3_grp4", (ol // 64, gy64, log_), (128, 1, 1), [self.b_ao_bf, blk["wo_a"][0], self.b_woa, N, log_]); g.barrier()
            fp8_v3(blk["wo_b"], self.b_woa, self.b_sub, convert_x=True)
            if W > 1:
                g.barrier()
                g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.b_sub, self.b_tx_bf, N * dim])
            gr_attn = g.graph_end()

            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.b_tx_bf, self.b_rx_bf) if R == 0 else (self.b_rx_bf, self.b_tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, N, 1), (256, 1, 1), [a_bf, b_bf, self.b_h0, self.b_post, self.b_comb, self.b_h1, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_sub, self.b_h0, self.b_post, self.b_comb, self.b_h1, dim])
            g.barrier()
            for c0, c1 in hc_chunks:
                ck = c1 - c0
                g.launch(f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8", (24, 8, 1), (128, 1, 1),
                         [blk["hc_ffn_fn"], self.b_h1[c0:], self.b_hc_part[c0:], 24, hc * dim])
            g.launch("k_vec_ss_batch", (N, 1, 1), (256, 1, 1), [self.b_h1, self.b_rsq, hc * dim, eps_b])
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_h1, self.b_pre1, self.b_x, dim]); g.barrier()
            g.launch("k_hc_sinkhorn_sk8", (N, 1, 1), (32, 1, 1),
                     [self.b_hc_part, self.b_rsq, blk["hc_ffn_scale"], blk["hc_ffn_base"], self.b_pre0, self.b_post, self.b_comb, hc_b])
            g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.b_x, blk["ffn_norm"], self.b_xn, dim, eps_b]); g.barrier()
            g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.b_xn, self.b_xbf, N * dim]); g.barrier()
            if N >= 13:
                if "k_wmma_bf16_m64n16" in g.kt:
                    g.launch("k_wmma_bf16_m64n16", ((self.n_experts + 15) // 16, (N + 63) // 64, 1), (128, 1, 1),
                             [self.b_xbf, blk["gate_w"], self.b_gate, N, self.n_experts, dim])
                else:
                    g.launch("k_wmma_bf16_gemm", ((self.n_experts + 127) // 128, (N + 127) // 128, 1), (256, 1, 1),
                             [self.b_xbf, blk["gate_w"], self.b_gate, N, self.n_experts, dim])
            else:
                for c0, c1 in gt_chunks:
                    ck = c1 - c0
                    g.launch(f"k_bf16_gemv_t{ck}" if ck >= 2 else "k_bf16_gemv", ((self.n_experts + 3) // 4, 1, 1), (128, 1, 1),
                             [blk["gate_w"], self.b_xn[c0:], self.b_gate[c0:], self.n_experts, dim])
            gr_gate = g.graph_end()

            g.graph_begin()
            fp8_v3(blk["sh_w1"], self.b_xn, self.b_sh1, convert_x=False)
            fp8_v3(blk["sh_w3"], self.b_xn, self.b_sh3, convert_x=False); g.barrier()
            g.launch("k_swiglu", ((N * m.local_inter + 255) // 256, 1, 1), (256, 1, 1), [self.b_sh1, self.b_sh3, self.b_sha, N * m.local_inter, lim_b, _fbits(1.0)]); g.barrier()
            fp8_v3(blk["sh_w2"], self.b_sha, self.b_sub, convert_x=True); g.barrier()
            gr_sh = g.graph_end()

            g.graph_begin()
            if W > 1:
                a_bf, b_bf = (self.b_tx_bf, self.b_rx_bf) if R == 0 else (self.b_rx_bf, self.b_tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, N, 1), (256, 1, 1), [a_bf, b_bf, self.b_h1, self.b_post, self.b_comb, self.b_h0, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_sub, self.b_h1, self.b_post, self.b_comb, self.b_h0, dim])
            gr_post = g.graph_end()
            blk_grs.append((gr_attn, gr_gate, gr_sh, gr_post))

        g.graph_begin()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_h0, self.b_pre0, self.b_x, dim]); g.barrier()
        g.launch("k_rmsnorm", (N, 1, 1), (256, 1, 1), [self.b_x, self.final_norm, self.b_xn, dim, eps_b])
        gr_pre = g.graph_end()

        self._b_graphs[B_s] = (blk_grs, gr_pre)
        return self._b_graphs[B_s]

    @staticmethod
    def _hc_chunks(N):
        out = []; c = 0
        while c < N:
            r = N - c
            ck = 16 if r >= 16 else (8 if r >= 8 else min(6, r))
            out.append((c, c + ck)); c += ck
        return out

    def feed_main_batch(self, slots, cap_h, offsets, n_accs, pos0s):
        """1-pass Batched feed_main for ALL B slots simultaneously (~0.7 ms total, ZERO CPU win_kv copies!)."""
        self._ensure_batch()
        m, g, hp = self.m, self.g, self.m.hp
        dim, hd, win = hp["dim"], hp["head_dim"], hp["window"]
        eps_b = _fbits(hp["norm_eps"])
        N_acc = sum(n_accs)
        if N_acc == 0:
            return
        cur = 0; pos_acc = []; sl_acc = []
        for sl, (o0, _), na, p0 in zip(slots, offsets, n_accs, pos0s):
            if na <= 0:
                continue
            self.b_fm0[cur:cur + na] = cap_h[0][o0:o0 + na]
            self.b_fm1[cur:cur + na] = cap_h[1][o0:o0 + na]
            self.b_fm2[cur:cur + na] = cap_h[2][o0:o0 + na]
            for j in range(na):
                pos_acc.append(p0 + j); sl_acc.append(sl)
            cur += na
        self.b_pos[:N_acc] = pos_acc
        gy64 = (N_acc + 63) // 64

        def fm_fp8(wb, xb, yb):
            w, rows, k = wb
            if N_acc <= 6:
                g.launch(f"k_f8_{k}_n1t{N_acc}r16", ((rows + 15) // 16, 1, 1), (32 * ((k + 511) // 512), 1, 1),
                         [w, xb, yb, rows, k, k, rows] + list(range(N_acc)))
            else:
                g.launch("k_f32_to_bf16", ((N_acc * k + 511) // 512, 1, 1), (256, 1, 1), [xb, self.b_xbf, N_acc * k]); g.barrier()
                g.launch("k_wmma_fp8_v3", ((rows + 63) // 64, gy64, 1), (128, 1, 1), [self.b_xbf, w, yb, N_acc, rows, k])

        fm_fp8(self.main_proj[0], self.b_fm0, self.b_fm_out); g.barrier()
        fm_fp8(self.main_proj[1], self.b_fm1, self.b_fm_tmp); g.barrier()
        g.launch("k_add_scaled", ((N_acc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.b_fm_out, self.b_fm_tmp, _fbits(1.0), N_acc * dim]); g.barrier()
        fm_fp8(self.main_proj[2], self.b_fm2, self.b_fm_tmp); g.barrier()
        g.launch("k_add_scaled", ((N_acc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.b_fm_out, self.b_fm_tmp, _fbits(1.0), N_acc * dim]); g.barrier()
        g.launch("k_rmsnorm", (N_acc, 1, 1), (256, 1, 1), [self.b_fm_out, self.main_norm, self.b_fm_tmp, dim, eps_b]); g.barrier()
        if N_acc >= 7:
            g.launch("k_f32_to_bf16", ((N_acc * dim + 511) // 512, 1, 1), (256, 1, 1), [self.b_fm_tmp, self.b_xbf, N_acc * dim]); g.barrier()

        ct, st = m.rope_win
        for s_idx, blk in enumerate(self.blocks):
            self.b_kv0_p[s_idx, :N_acc] = [sl.ds_win_kv[s_idx].ctypes.data for sl in sl_acc]
            w, rows, k = blk["wkv"]
            if N_acc <= 6:
                g.launch(f"k_f8_{k}_n1t{N_acc}r16", ((rows + 15) // 16, 1, 1), (32 * ((k + 511) // 512), 1, 1),
                         [w, self.b_fm_tmp, self.b_kv1, rows, k, k, rows] + list(range(N_acc)))
            else:
                g.launch("k_wmma_fp8_v3", ((rows + 63) // 64, gy64, 1), (128, 1, 1), [self.b_xbf, w, self.b_kv1, N_acc, rows, k])
            g.barrier()
            g.launch("k_rmsnorm", (N_acc, 1, 1), (256, 1, 1), [self.b_kv1, blk["kv_norm"], self.b_kv1n, hd, eps_b]); g.barrier()
            g.launch("k_rope_multi", (1, N_acc, 1), (32, 1, 1), [self.b_kv1n, ct, st, 1, hd, hp["rope_dim"], self.b_pos, 0]); g.barrier()
            g.launch("k_copy_slot_multi", (2, N_acc, 1), (256, 1, 1), [self.b_kv1n, self.b_kv0_p[s_idx], self.b_pos, win - 1, hd]); g.barrier()
        g.finish()

    def draft_batch(self, slots, last_tokens, draft_k=4, pmin=0.25, pcum=0.18,
                    temps=None, top_ps=None, top_ks=None, rngs=None):
        """TRUE 1-PASS Batched DSpark for B = 2..16 simultaneous conversations (~5-12 ms total instead of B * 6 ms!).
        Reads all 3 DSpark layers + draft head ONCE for all B conversations, with per-slot confidence gating.
        When temps is provided (non-greedy T>0), samples exact q(x) proposals via f32/i32 exchange_raw and returns (drafts, q_dists)."""
        B_s = len(slots)
        do_samp = (temps is not None)
        if B_s == 1:
            sl0 = slots[0]
            for s_i, blk in enumerate(self.blocks): blk["win_kv"][:] = sl0.ds_win_kv[s_i]
            if do_samp:
                d0, _c0, q0 = self.draft(last_tokens[0], sl0.pos - 1, pmin=0.0 if pcum > 0.0 else pmin, max_k=draft_k, pcum=pcum,
                                         return_confs=True, return_q=True, temperature=float(temps[0]),
                                         top_p=float(top_ps[0]), top_k=int(top_ks[0]), rng=(rngs[0] if rngs else None))
                return [d0], [q0]
            return [self.draft(last_tokens[0], sl0.pos - 1, pmin=0.0 if pcum > 0.0 else pmin, max_k=draft_k, pcum=pcum)]
        self._ensure_batch()
        m, g, hp = self.m, self.g, self.m.hp
        _sp = (os.environ.get("ATHENA_DSB_SUBPROF", "0") == "1" and self.rank == 0)
        if _sp:
            _t0 = time.perf_counter()
            _dt = {"prep": 0.0, "attn": 0.0, "ar1": 0.0, "moe": 0.0, "ar2": 0.0, "head": 0.0, "mk": 0.0}
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        win = hp["window"]; BLK = self.block_size
        N = B_s * BLK
        gy64 = (N + 63) // 64
        eps_b = _fbits(hp["norm_eps"]); hc_b = _fbits(hp["hc_eps"])
        lim_b = _fbits(hp["swiglu_limit"]); attn_sc = _fbits(hd ** -0.5)
        R, W = self.rank, self.world

        in_toks = []; pos_list = []; wpos_list = []
        win_tail = np.arange(win, win + BLK, dtype=np.int32)
        for b, sl in enumerate(slots):
            p_b = max(0, sl.pos - 1)
            in_toks.append(last_tokens[b])
            in_toks.extend([self.noise_id] * (BLK - 1))
            n_win = min(p_b + 1, win)
            n_idx = n_win + BLK
            for j in range(BLK):
                row_i = b * BLK + j
                pos_list.append(p_b + 1 + j)
                wpos_list.append(win + j)
                self.b_idxs[row_i, :n_win] = m.s_win_idxs[:n_win]
                self.b_idxs[row_i, n_win:n_idx] = win_tail
                self.b_n_idxs[row_i] = n_idx

        emb = (m.embed_u16[in_toks].astype(np.uint32) << 16).view(np.float32)
        self.b_h0[:N] = emb[:, None, :]
        self.b_pre0[:N] = 0.0; self.b_pre0[:N, 0] = 1.0
        self.b_pos[:N] = pos_list
        self.b_wpos[:N] = wpos_list

        blk_grs, gr_pre = self._get_b_graphs(B_s)
        nb_ar = N * dim * 2
        if _sp: _dt["prep"] += time.perf_counter() - _t0

        for s_idx, (blk, (gr_attn, gr_gate, gr_sh, gr_post)) in enumerate(zip(self.blocks, blk_grs)):
            if _sp: _ta = time.perf_counter()
            self.b_kv0_p[s_idx, :N] = [sl._ds_win_ptrs[s_idx] for sl in slots for _ in range(BLK)]
            # 1. Prebuilt PM4 Graph: HC attn + QKV + RoPE + Attention + wo_a + wo_b + BF16 pack!
            g.graph_launch(gr_attn)
            if W > 1:
                g.finish()
                if _sp: _tb = time.perf_counter(); _dt["attn"] += _tb - _ta
                m.link.exchange_raw(self._b_tx_mv[:nb_ar], self._b_rx_mv[:nb_ar])
                if _sp: _dt["ar1"] += time.perf_counter() - _tb
            else:
                g.barrier()
                if _sp: _dt["attn"] += time.perf_counter() - _ta

            # 2. Overlapped FFN: gr_gate -> submit -> gr_sh immediately behind while C routes & emits MoE!
            if _sp: _ta = time.perf_counter()
            g.graph_launch(gr_gate)
            fence_r = g.submit()
            g.graph_launch(gr_sh)
            g._kick()
            g.wait(fence_r)

            c_db_done = False
            if self._c_db_ok:
                cq = self._c_db_q
                cq.put = g._put; cq.committed = g._committed; cq.koff = g._koff
                cq.open = 1 if g._open else 0; cq.code_dirty = 1 if g.code_dirty else 0
                st = g._state
                if st:
                    cq.st_valid = 1
                    cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz = st
                else:
                    cq.st_valid = 0
                rc_db = _C_DS_BATCH_MOE(
                    ctypes.byref(cq), self._c_db_ks, ctypes.byref(self._c_db_bufs),
                    self.b_gate.ctypes.data, blk["gate_b"].ctypes.data, blk["slot_ptrs"].ctypes.data,
                    self.b_tok_cnt.ctypes.data, self.b_tok_map.ctypes.data, self.b_tok_w.ctypes.data,
                    self.b_gidx.ctypes.data,
                    N, self.n_experts, self.top_k, float(hp["route_scale"]),
                    dim, inter, lim_b,
                    self.b_gidx.ctypes.data, self.b_sub.ctypes.data,
                    self.b_tok_map.ctypes.data, self.b_tok_w.ctypes.data, self.b_tok_cnt.ctypes.data,
                    self.b_tx_bf.ctypes.data if W > 1 else 0,
                )
                if rc_db == 0:
                    g._put = cq.put; g._committed = cq.committed; g._koff = cq.koff
                    g._open = bool(cq.open); g.code_dirty = bool(cq.code_dirty)
                    if cq.st_valid:
                        g._state = (cq.st_pgm, cq.st_rsrc1, cq.st_rsrc2, cq.st_rsrc3, cq.st_bx, cq.st_by, cq.st_bz)
                    if W > 1:
                        g.finish()
                        if _sp: _tb = time.perf_counter(); _dt["moe"] += _tb - _ta
                        m.link.exchange_raw(self._b_tx_mv[:nb_ar], self._b_rx_mv[:nb_ar])
                        if _sp: _dt["ar2"] += time.perf_counter() - _tb
                    elif _sp:
                        _dt["moe"] += time.perf_counter() - _ta
                    c_db_done = True

            if not c_db_done:
                gl = self.b_gate[:N]
                sp = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
                sc = np.sqrt(sp)
                top_e = np.argpartition(-(sc + blk["gate_b"][None, :]), self.top_k - 1, axis=-1)[:, :self.top_k]
                tw = np.take_along_axis(sc, top_e, axis=-1)
                tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]

                flat_t = np.repeat(np.arange(N, dtype=np.int32), self.top_k)
                flat_e = top_e.reshape(-1).astype(np.int32)
                flat_w = tw.reshape(-1).astype(np.float32)
                mask = (flat_e % W) == R if W > 1 else np.ones(len(flat_e), dtype=bool)
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]

                if len(le):
                    order = np.argsort(le, kind="stable"); le, lt, lw = le[order], lt[order], lw[order]
                    uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
                    n_all = len(lt)
                    ord_t = np.argsort(lt, kind="stable"); lt_s = lt[ord_t]
                    t_cnt = np.bincount(lt_s, minlength=N).astype(np.uint32); t_cnt_i = t_cnt.astype(np.int64)
                    pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                    t_map = np.zeros((N, 8), dtype=np.uint32); t_w = np.zeros((N, 8), dtype=np.float32)
                    t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32); t_w[lt_s, pos_in_tok] = lw[ord_t]
                    self.b_tok_cnt[:N] = t_cnt; self.b_tok_map[:N] = t_map; self.b_tok_w[:N] = t_w

                    lt_list = lt.tolist()
                    has_wmma = any(c >= 5 for c in counts.tolist())
                    if has_wmma:
                        self.b_gidx[:n_all] = lt
                        g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.b_xn, self.b_gidx, self.b_ex_bf, dim]); g.barrier()

                    xn_b = self.b_xn.ctypes.data; ex_b = self.b_ex_bf.ctypes.data
                    e1_b = self.b_eh1.ctypes.data; e3_b = self.b_eh3.ctypes.data
                    ea_b = self.b_eha.ctypes.data; eab_b = self.b_eha_bf.ctypes.data; eo_b = self.b_eo.ctypes.data
                    w_l=[]; s_l=[]; x_l=[]; y_l=[]; w2_l=[]; s2_l=[]; x2_l=[]; y2_l=[]
                    wa_l=[]; ww_l=[]; ws_l=[]; wc_l=[]; wm_l=[]
                    wa2_l=[]; ww2_l=[]; ws2_l=[]; wc2_l=[]; wm2_l=[]
                    p8_by = {2: [], 3: [], 4: []}; wm_big = []
                    exps_d = blk["experts"]
                    for eid, s0, cnt in zip(uniq_e.tolist(), starts.tolist(), counts.tolist()):
                        sl_e = exps_d[eid]
                        if cnt == 1:
                            w_l += [sl_e[6], sl_e[8]]; s_l += [sl_e[7], sl_e[9]]
                            xt = xn_b + lt_list[s0] * dim * 4; x_l += [xt, xt]; y_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]
                            w2_l.append(sl_e[10]); s2_l.append(sl_e[11]); x2_l.append(ea_b + s0 * inter * 4); y2_l.append(eo_b + s0 * dim * 4)
                        elif cnt <= 4:
                            p8_by[cnt].append((sl_e, s0, lt_list[s0:s0 + cnt]))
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
                        self.b_me_w[:2*n1]=w_l; self.b_me_s[:2*n1]=s_l; self.b_me_x[:2*n1]=x_l; self.b_me_y[:2*n1]=y_l
                        self.b_me_w2[:n1]=w2_l; self.b_me_s2[:n1]=s2_l; self.b_me_x2[:n1]=x2_l; self.b_me_y2[:n1]=y2_l
                        g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1), [self.b_me_w, self.b_me_s, self.b_me_x, self.b_me_y, inter, dim])
                    if nw:
                        self.b_wm_a[:2*nw]=wa_l; self.b_wm_w[:2*nw]=ww_l; self.b_wm_s[:2*nw]=ws_l; self.b_wm_c[:2*nw]=wc_l; self.b_wm_m[:2*nw]=wm_l
                        self.b_wm_a2[:nw]=wa2_l; self.b_wm_w2[:nw]=ww2_l; self.b_wm_s2[:nw]=ws2_l; self.b_wm_c2[:nw]=wc2_l; self.b_wm_m2[:nw]=wm2_l
                        g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw), (128, 1, 1), [self.b_wm_a, self.b_wm_w, self.b_wm_s, self.b_wm_c, self.b_wm_m, inter, dim])
                    p8_ranges = []; off1 = off1_t = off2 = off2_t = 0
                    pw_l=[]; ps_l=[]; px_l=[]; py_l=[]; pt_l=[]; pw2_l=[]; ps2_l=[]; px2_l=[]; py2_l=[]; pt2_l=[]
                    for cnt in (2, 3, 4):
                        jlist = p8_by[cnt]
                        if not jlist: continue
                        nj = len(jlist); p8_ranges.append((cnt, off1, 2 * nj, off1_t, off2, nj, off2_t)); seq_c = list(range(cnt))
                        for sl_e, s0, tc in jlist:
                            pw_l += [sl_e[6], sl_e[8]]; ps_l += [sl_e[7], sl_e[9]]; px_l += [xn_b, xn_b]
                            py_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]; pt_l.extend(tc); pt_l.extend(tc)
                            pw2_l.append(sl_e[10]); ps2_l.append(sl_e[11]); px2_l.append(ea_b + s0 * inter * 4); py2_l.append(eo_b + s0 * dim * 4); pt2_l.extend(seq_c)
                        off1 += 2 * nj; off1_t += 2 * nj * cnt; off2 += nj; off2_t += nj * cnt
                    if off1:
                        self.b_p8_w[:off1]=pw_l; self.b_p8_s[:off1]=ps_l; self.b_p8_x[:off1]=px_l; self.b_p8_y[:off1]=py_l; self.b_p8_t[:off1_t]=pt_l
                        self.b_p8_w2[:off2]=pw2_l; self.b_p8_s2[:off2]=ps2_l; self.b_p8_x2[:off2]=px2_l; self.b_p8_y2[:off2]=py2_l; self.b_p8_t2[:off2_t]=pt2_l
                        for cnt, o1, n1c, ot1, _, _, _ in p8_ranges:
                            g.launch(f"k_p8_5120_t{cnt}_me", ((inter + 31) // 32, n1c, 1), (128, 1, 1),
                                     [self.b_p8_w[o1:], self.b_p8_s[o1:], self.b_p8_x[o1:], self.b_p8_y[o1:], self.b_p8_t[ot1:], dim, inter, inter])
                    for sl_e, s0, cnt in wm_big:
                        gy = (cnt + 63) // 64
                        g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[0], sl_e[1], e1_b + s0 * inter * 4, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[2], sl_e[3], e3_b + s0 * inter * 4, cnt, inter, dim])
                    g.barrier()
                    g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1), [self.b_eh1, self.b_eh3, self.b_eha, n_all * inter, lim_b, _fbits(1.0)]); g.barrier()
                    if has_wmma:
                        g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.b_eha, self.b_eha_bf, n_all * inter]); g.barrier()
                    if n1:
                        g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1), [self.b_me_w2, self.b_me_s2, self.b_me_x2, self.b_me_y2, dim, inter])
                    if nw:
                        g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw), (128, 1, 1), [self.b_wm_a2, self.b_wm_w2, self.b_wm_s2, self.b_wm_c2, self.b_wm_m2, dim, inter])
                    if off2:
                        for cnt, _, _, _, o2, n2c, ot2 in p8_ranges:
                            g.launch(f"k_p8_2304_t{cnt}_me", ((dim + 31) // 32, n2c, 1), (128, 1, 1),
                                     [self.b_p8_w2[o2:], self.b_p8_s2[o2:], self.b_p8_x2[o2:], self.b_p8_y2[o2:], self.b_p8_t2[ot2:], inter, dim, dim])
                    for sl_e, s0, cnt in wm_big:
                        gy = (cnt + 63) // 64
                        g.launch("k_wmma_mxfp4_v2", ((dim + 127) // 128, gy, 1), (256, 1, 1), [eab_b + s0 * inter * 2, sl_e[4], sl_e[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    g.barrier()
                    g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, N, 1), (256, 1, 1), [self.b_sub, self.b_eo, self.b_tok_map, self.b_tok_w, self.b_tok_cnt, dim]); g.barrier()

                if W > 1:
                    g.launch("k_f32_to_bf16", ((N * dim + 511) // 512, 1, 1), (256, 1, 1), [self.b_sub, self.b_tx_bf, N * dim])
                    g.finish()
                    m.link.exchange_raw(self._b_tx_mv[:nb_ar], self._b_rx_mv[:nb_ar])
            g.graph_launch(gr_post); g.barrier()

        # 3. Collapse + norm -> per-slot confidence check -> position-major packed draft head (ONLY B_s * dk rows!) -> batched Markov loop!
        if _sp: _th = time.perf_counter()
        g.graph_launch(gr_pre); g.finish()

        pmin_head = pcum if pcum > 0.0 else min(pmin, 0.25)
        mk0_all = (self.mk_embed_u16[last_tokens].astype(np.uint32) << 16).view(np.float32)  # [B_s, 256]
        x0_all = self.b_x[0:N:BLK]  # [B_s, dim]
        c0_l = x0_all @ self.conf_proj[:dim] + mk0_all @ self.conf_proj[dim:]
        c0 = 1.0 / (1.0 + np.exp(-np.clip(c0_l, -30.0, 30.0)))
        eligible = [b for b in range(B_s) if slots[b].pos >= 1 and (pmin_head <= 0.0 or float(c0[b]) >= pmin_head)]
        if not eligible:
            empty_d = [[] for _ in range(B_s)]
            return (empty_d, [[] for _ in range(B_s)]) if do_samp else empty_d

        dk_use = min(BLK, max(1, int(draft_k)))
        if B_s * dk_use > 192:
            dk_use = max(1, 192 // B_s)
        n_el = len(eligible)
        n_hd = n_el * dk_use
        hd_slot_ei = {b: ei for ei, b in enumerate(eligible)}
        # Position-major packing: row = bi * n_el + ei so each Markov step's active rows are contiguous [bi*n_el : (bi+1)*n_el]!
        for bi_p in range(dk_use):
            base_p = bi_p * n_el
            for ei, b in enumerate(eligible):
                self.b_xn_hd[base_p + ei] = self.b_xn[b * BLK + bi_p]
        if n_hd <= 20:
            for c0_h in range(0, n_hd, 5):
                g.launch("k_head_i4_t5", ((m.local_vocab + 15) // 16, 1, 1), (128, 1, 1),
                         [self.head_i4, self.head_sc4, self.b_xn_hd[c0_h:], self.b_logits[c0_h:], m.local_vocab, dim])
        else:
            g.launch("k_f32_to_bf16", ((n_hd * dim + 511) // 512, 1, 1), (256, 1, 1), [self.b_xn_hd, self.b_xbf, n_hd * dim]); g.barrier()
            g.launch("k_wmma_bf16_gemm", ((m.local_vocab + 127) // 128, (n_hd + 127) // 128, 1), (256, 1, 1),
                     [self.b_xbf, m.head_w, self.b_logits, n_hd, m.local_vocab, dim])
        g.barrier()
        if _sp:
            g.finish()
            _tm = time.perf_counter(); _dt["head"] += _tm - _th

        drafts = [[] for _ in range(B_s)]
        q_dists = [[] for _ in range(B_s)] if do_samp else None
        prev_tok = list(last_tokens)
        cum_p = [1.0] * B_s
        active = list(eligible)
        k_cap = self._ds_kcap
        has_mk_m = ("k_mk_i4_add_m" in g.kernels)
        for bi in range(dk_use):
            next_active = []
            mk_rows = []
            r_idxs = []
            confs_bi = {}
            base_bi = bi * n_el
            for b in active:
                mk_e = mk0_all[b] if bi == 0 else (self.mk_embed_u16[prev_tok[b]].astype(np.uint32) << 16).view(np.float32)
                conf = float(c0[b]) if bi == 0 else (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(np.dot(self.conf_proj[:dim], self.b_x[b * BLK + bi]) + np.dot(self.conf_proj[dim:], mk_e)))))))
                confs_bi[b] = conf
                if not do_samp:
                    cum_p[b] *= conf
                    if pcum > 0.0:
                        if cum_p[b] < pcum: continue
                    else:
                        th = pmin_head if bi == 0 else pmin
                        if th > 0.0 and conf < th: continue
                next_active.append(b)
                mk_rows.append(mk_e)
                r_idxs.append(base_bi + hd_slot_ei[b])
            if not next_active:
                break
            na = len(next_active)
            self.b_mk_e[:na] = np.stack(mk_rows, axis=0)
            self.b_mk_ridx[:na] = r_idxs
            if has_mk_m:
                g.launch("k_mk_i4_add_m", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                         [self.mk_i4, self.mk_sc4, self.b_mk_e, self.b_logits, self.b_mk_ridx, m.local_vocab, na]); g.barrier()
            else:
                g.launch("k_mk_i4_add_batch", ((m.local_vocab + 3) // 4, na, 1), (128, 1, 1),
                         [self.mk_i4, self.mk_sc4, self.b_mk_e, self.b_logits, self.b_mk_ridx, m.local_vocab]); g.barrier()
            if not do_samp:
                preds = m.greedy_tokens_batch(self.b_logits[base_bi:], n_el)
                for b in next_active:
                    nxt = preds[hd_slot_ei[b]]
                    drafts[b].append(nxt)
                    prev_tok[b] = nxt
                active = next_active
            else:
                g.finish()
                max_t = max(float(temps[b]) for b in next_active)
                delta_q = 6.5 * max(1.0, max_t)
                tx_all = np.empty((na, 2 * k_cap), dtype=np.float32)
                for j_a, b in enumerate(next_active):
                    m._gpu_pack_topk_row_f32(self.b_logits[base_bi + hd_slot_ei[b]], tx_all[j_a], k_cap=k_cap, delta=delta_q)
                if W > 1:
                    rx_all = np.empty_like(tx_all)
                    m.link.exchange_raw(memoryview(tx_all).cast("B"), memoryview(rx_all).cast("B"))
                else:
                    rx_all = None
                dec_tx = np.full(na, -1, dtype=np.int32)
                if R == 0:
                    for j_a, b in enumerate(next_active):
                        tv = tx_all[j_a, :k_cap]; ti_ = tx_all[j_a, k_cap:].view(np.int32)
                        if rx_all is not None:
                            rv = rx_all[j_a, :k_cap]; ri_ = rx_all[j_a, k_cap:].view(np.int32)
                            vals = np.concatenate([tv, rv]).astype(np.float64)
                            gids = np.concatenate([ti_, ri_]).astype(np.int64)
                        else:
                            vals = tv.astype(np.float64); gids = ti_.astype(np.int64)
                        order = np.lexsort((gids, -vals))
                        vals = vals[order]; gids = gids[order]
                        tk_b = int(top_ks[b]); tp_b = float(top_ps[b]); tm_b = float(temps[b])
                        if tk_b > 0:
                            vals = vals[:tk_b]; gids = gids[:tk_b]
                        valid = vals > -1e29
                        if np.any(valid):
                            vals = vals[valid]; gids = gids[valid]
                        if tm_b <= 0.0:
                            nxt = int(gids[0]); q_gids = gids[:1]; q_p = np.array([1.0], dtype=np.float64); q_tok = 1.0
                        else:
                            p = np.exp((vals - vals[0]) / max(tm_b, 1e-5))
                            p /= np.sum(p)
                            if 0.0 < tp_b < 1.0:
                                cdf = np.cumsum(p)
                                cut = min(int(np.searchsorted(cdf, tp_b)) + 1, len(p))
                                p = p[:cut]; gids = gids[:cut]; p /= np.sum(p)
                            rng_b = rngs[b] if (rngs is not None and b < len(rngs) and rngs[b] is not None) else np.random
                            ci = int(rng_b.choice(len(gids), p=p))
                            nxt = int(gids[ci]); q_gids = gids; q_p = p; q_tok = float(p[ci])
                        eff_c = math.sqrt(max(0.0, confs_bi[b] * q_tok))
                        if pcum > 0.0 and cum_p[b] * eff_c < pcum:
                            dec_tx[j_a] = -1
                        else:
                            cum_p[b] *= eff_c
                            dec_tx[j_a] = nxt
                            q_dists[b].append((q_gids, q_p))
                if W > 1:
                    dec_rx = np.empty_like(dec_tx)
                    m.link.exchange_raw(memoryview(dec_tx).cast("B"), memoryview(dec_rx).cast("B"))
                    dec = dec_tx if R == 0 else dec_rx
                else:
                    dec = dec_tx
                kept_active = []
                for j_a, b in enumerate(next_active):
                    nxt = int(dec[j_a])
                    if nxt >= 0:
                        drafts[b].append(nxt)
                        prev_tok[b] = nxt
                        kept_active.append(b)
                active = kept_active
                if not active:
                    break
        if _sp:
            _dt["mk"] += time.perf_counter() - _tm
            _tot = time.perf_counter() - _t0
            print(f"DSB_SUB(B={B_s:2d}, dk={dk_use}, nhd={n_hd:2d}): " +
                  " ".join(f"{k}={_dt[k]*1e3:.2f}" for k in ("prep", "attn", "ar1", "moe", "ar2", "head", "mk")) +
                  f" | tot={_tot*1e3:.2f}ms", file=sys.stderr, flush=True)
        return (drafts, q_dists) if do_samp else drafts


class SpecPilot:
    """Adaptive online speculative decoding controller (inspired by ds41x + q4 cost gate).

    Measures real step(), Verify(K), and draft() latencies + per-(pos, conf_bucket) acceptance rates
    online and picks the throughput-maximizing verification depth k in 0..max_k (never slower than step()).
    """

    def __init__(self, max_k=5):
        self.max_k = max_k
        # Clean warm (0-miss) timings + shared cold-miss overhead per distinct-expert scale unit.
        # Keeps predicted step costs monotonic in K and immune to single-step SSD outlier spikes.
        self._warm_step = 48.0
        self._warm_ver = {2: 60.0, 3: 70.0, 4: 80.0, 5: 90.0, 6: 100.0}
        self._cold_extra = 0.0
        self.t_step = self._warm_step
        self.t_draft = 6.0
        self.t_ver = dict(self._warm_ver)
        # Beta-smoothed acceptance counts: [pos][bucket] -> [hits, trials]
        # 5 Buckets: 0 (<0.22 dead/tail), 1 (0.22..0.42), 2 (0.42..0.65), 3 (0.65..0.85), 4 (>=0.85)
        # Isolates doomed T>0 tail samples (<0.22 -> ~15%) while keeping 0.42..0.65 (~55%) above cold break-even
        # and unlocking K=5,6 deep chains on >=0.85 (~85-96%).
        priors = [
            [(0.6, 4.0), (1.5, 4.0), (2.2, 4.0), (3.25, 4.0), (3.85, 4.0)],
            [(0.5, 4.0), (1.2, 4.0), (1.9, 4.0), (2.90, 4.0), (3.65, 4.0)],
            [(0.4, 4.0), (1.0, 4.0), (1.7, 4.0), (2.70, 4.0), (3.55, 4.0)],
            [(0.4, 4.0), (0.9, 4.0), (1.5, 4.0), (2.50, 4.0), (3.45, 4.0)],
            [(0.4, 4.0), (0.8, 4.0), (1.4, 4.0), (2.40, 4.0), (3.35, 4.0)],
        ]
        self.stats = [[list(x) for x in row] for row in priors]
        self.skip_left = 0
        self.bad_streak = 0

    @staticmethod
    def _miss_scale(K):
        # Distinct MoE experts grow sublinearly across K consecutive tokens (~1 + 0.55*(K-1)).
        return 1.0 + 0.55 * max(0, K - 1)

    def _sync_effective(self):
        # Enforce physical warm slope (5..14 ms per extra verified row) so peer-only SSD misses
        # on rank 1 can never create an unphysical cliff between K and K+1.
        prev = self._warm_step
        for K in sorted(self._warm_ver):
            lo = prev + 5.0
            hi = prev + 14.0
            if self._warm_ver[K] < lo:
                self._warm_ver[K] = lo
            elif self._warm_ver[K] > hi:
                self._warm_ver[K] = hi
            prev = self._warm_ver[K]
        self.t_step = self._warm_step + self._cold_extra * self._miss_scale(1)
        for K in self._warm_ver:
            self.t_ver[K] = self._warm_ver[K] + self._cold_extra * self._miss_scale(K)

    @staticmethod
    def _bucket(c):
        if c < 0.22: return 0
        if c < 0.42: return 1
        if c < 0.65: return 2
        if c < 0.85: return 3
        return 4

    def should_draft(self):
        if self.skip_left > 0:
            self.skip_left -= 1
            return False
        return True

    def export_gate(self):
        """Export deterministic float32 gate tuple (32 floats = 128 B) for lockstep early cut inside draft()."""
        vals = [
            float(self.t_step), float(self.t_draft),
            float(self.t_ver.get(2, self.t_step + 12.0)),
            float(self.t_ver.get(3, self.t_step + 24.0)),
            float(self.t_ver.get(4, self.t_step + 36.0)),
            float(self.t_ver.get(5, self.t_step + 48.0)),
            float(self.t_ver.get(6, self.t_step + 60.0)),
        ]
        for i in range(5):
            for b in range(5):
                h, t = self.stats[i][b]
                vals.append(float(h / t))
        packed = struct.pack("<32f", *vals)
        return packed, struct.unpack("<32f", packed)

    @staticmethod
    def can_improve_from(gate, bi, p_chain, exp_tok, best_rate, c_bi, lim_k):
        """Exact lockstep check: given conf c_bi at position bi, can k = bi+1 (or any future k <= lim_k
        under optimistic bucket=4) beat best_rate? If False, choose_k() is guaranteed to cut at <= bi,
        so draft() can skip k_mk_i4_add + top_filter + USB4 RTT for bi..lim_k-1 immediately!"""
        b = 0 if c_bi < 0.22 else (1 if c_bi < 0.42 else (2 if c_bi < 0.65 else (3 if c_bi < 0.85 else 4)))
        p_i = gate[7 + bi * 5 + b]
        p_ch = p_chain * p_i
        exp_t = exp_tok + p_ch
        t_dr = gate[1]
        r_now = exp_t / (gate[2 + bi] + t_dr)
        if r_now > best_rate:
            return True, p_ch, exp_t, r_now
        # Optimistic upper bound on future positions j = bi+1 .. lim_k-1 (assuming max bucket 4)
        p_opt = p_ch; exp_opt = exp_t
        for j in range(bi + 1, lim_k):
            p_opt *= gate[7 + j * 5 + 4]
            exp_opt += p_opt
            if exp_opt / (gate[2 + j] + t_dr) > best_rate:
                return True, p_ch, exp_t, best_rate
        return False, p_ch, exp_t, best_rate

    def choose_k(self, confs):
        """Pick k in 0..len(confs) maximizing expected tok/ms given live timings & confidence-conditioned acceptance."""
        if not confs:
            return 0
        best_k = 0
        # Baseline: undrafted step() gives 1 token in t_step (draft already paid on this step, so compare marginal rate)
        best_rate = 1.0 / (self.t_step + self.t_draft)
        p_chain = 1.0
        exp_tok = 1.0
        for i, c in enumerate(confs[:self.max_k]):
            b = self._bucket(c)
            hits, trials = self.stats[i][b]
            p_i = hits / trials
            p_chain *= p_i
            exp_tok += p_chain
            k = i + 1
            t_k = self.t_ver.get(k + 1, self.t_step + 12.0 * k) + self.t_draft
            rate = exp_tok / t_k
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return best_k

    def observe_step(self, ms, had_miss=False):
        if not had_miss and ms <= self._warm_step * 1.25:
            a = 0.15 if ms < self._warm_step else 0.04
            self._warm_step = (1.0 - a) * self._warm_step + a * ms
            self._cold_extra *= 0.88
        else:
            extra = min(80.0, max(0.0, ms - self._warm_step) / self._miss_scale(1))
            self._cold_extra = 0.88 * self._cold_extra + 0.12 * extra
        self._sync_effective()

    def observe_draft(self, ms):
        ms_c = min(ms, max(self.t_draft * 1.5, 12.0))
        a = 0.15 if ms_c < self.t_draft else 0.05
        self.t_draft = (1.0 - a) * self.t_draft + a * ms_c

    def observe_verify(self, K, ms, confs, acc, had_miss=False):
        if K in self._warm_ver:
            # Asymmetric lower-envelope update: peer-only rank-1 cold misses appear as high ms
            # even when rank 0 had_miss=False, so treat ms > 1.22 * warm as cold-miss overhead!
            if not had_miss and ms <= self._warm_ver[K] * 1.22:
                a = 0.15 if ms < self._warm_ver[K] else 0.04
                self._warm_ver[K] = (1.0 - a) * self._warm_ver[K] + a * ms
                self._cold_extra *= 0.88
            else:
                extra = min(80.0, max(0.0, ms - self._warm_ver[K]) / self._miss_scale(K))
                self._cold_extra = 0.88 * self._cold_extra + 0.12 * extra
            self._sync_effective()
        for i in range(min(len(confs), K - 1)):
            b = self._bucket(confs[i])
            self.stats[i][b][1] += 1.0
            if i < acc:
                self.stats[i][b][0] += 1.0
            # Keep EMA window responsive (~40 samples) even on rejected positions
            if self.stats[i][b][1] > 40.0:
                self.stats[i][b][0] *= 0.85
                self.stats[i][b][1] *= 0.85
            if i == acc:
                break  # later positions were not reachable due to earlier mismatch
        # Adaptive cooldown ONLY on warm (0-miss) steps so SSD I/O never disables DSpark!
        if had_miss:
            return
        rate_ver = (acc + 1.0) / max(ms + self.t_draft, 1.0)
        rate_base = 1.0 / max(self.t_step, 1.0)
        if rate_ver < 0.90 * rate_base:
            self.bad_streak += 1
            if self.bad_streak >= 3:
                self.skip_left = 3
                self.bad_streak = 0
        else:
            self.bad_streak = 0
