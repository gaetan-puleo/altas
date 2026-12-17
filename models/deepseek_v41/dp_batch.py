"""Data-Parallel Attention + Expert-Parallel MoE (DP=2 + EP=2) Runner for DeepSeek-V4.1-Flash on 2x Strix Halo!

Matches official DeepSeek-V4.1 DeepInfer architecture:
  - Rank 0 (BIOS 3.10, 237.8 GB/s) owns 54% of active conversations (slots 0..B0-1, up to 64/box!)
  - Rank 1 (BIOS 1.07, 206.3 GB/s) owns 46% of active conversations (slots B0..B-1, up to 64/box!)
  - ZERO Attention Allreduce (-40 allreduces/step!), ZERO Engram Allreduce, ZERO Shared-Expert Allreduce, ZERO Head Allreduce!
  - 2x LESS KV RAM per box, 2x LESS dense compute per box, 100% disjoint 9,700-expert EP=2 MoE cache across 2 boxes!
  - Supports B = 2, 4, 8, 16, 32, 64, 128 simultaneous 1M-token FP4-KV conversations!
"""
import struct
import time
import sys
import numpy as np
from athena_kfd import MEM_CACHED


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class DPBatchRunner:
    """DP=2 + EP=2 continuous batching engine (B = 2..128 simultaneous conversations, <=64 local slots/box!)."""

    def __init__(self, model, max_local=144):
        self.m = model
        self.g = model.gpu
        self.hp = model.hp
        self.max_local = max_local
        self.max_total = max_local * model.world
        self._ready = False

    def ensure_ready(self):
        """Lazily load full-width dense weights (~3.4 GB) + full BF16 lm_head (1.31 GB) + GPU scratch (~90 MB)."""
        if self._ready:
            return
        t0 = time.monotonic()
        m = self.m; g = self.g; hp = self.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        nh, og, ol, ql = hp["n_heads"], hp["o_groups"], hp["o_lora"], hp["q_lora"]
        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]
        n_act = hp["n_act"]
        B_LOC = ((self.max_local + 127) // 128) * 128  # 128 or 256 aligned for WMMA
        B_TOT = self.max_total

        # 1. Load full-width dense weights for all 40 layers (~3.38 GB/box, parallel on both boxes in ~1.0s!)
        self.dp_w = []
        for L in range(hp["n_layers"]):
            lp = f"layers.{L}"
            d = m.layers[L]
            if m.world == 1:
                w = {
                    "attn_sink": d["attn_sink"], "wq_b": d["wq_b"],
                    "wo_a": d["wo_a"], "wo_b": d["wo_b"],
                    "sh_w1": d["sh_w1"], "sh_w2": d["sh_w2"], "sh_w3": d["sh_w3"],
                }
                if d["has_engram"]:
                    w["eng_wkv"] = d["eng_wkv"]
            else:
                w = {
                    "attn_sink": m._to_gpu_f32(f"{lp}.attn.attn_sink"),
                    "wq_b": m._to_gpu_fp8s(f"{lp}.attn.wq_b"),
                    "wo_a": m._to_gpu_fp8s(f"{lp}.attn.wo_a"),
                    "wo_b": m._to_gpu_fp8s(f"{lp}.attn.wo_b"),
                    "sh_w1": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w1"),
                    "sh_w2": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w2"),
                    "sh_w3": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w3"),
                }
                if d["has_engram"]:
                    w["eng_wkv"] = m._to_gpu_fp8s(f"{lp}.engram.wkv")
            self.dp_w.append(w)

        # Full vocab lm_head (128,000 x 5,120 BF16 = 1.31 GB -> ZERO vocab allreduce!)
        if m.world == 1:
            self.head_w_full = m.head_w
        else:
            self.head_w_full = m._to_gpu_bf16("head.weight")
        self.vocab_full = hp["vocab"]

        # 2. Local DP scratch (B_LOC = 64 -> M_pad = 64 ALWAYS for B <= 128!)
        self.h0 = g.alloc((B_LOC, hc, dim), np.float32, MEM_CACHED)
        self.h1 = g.alloc((B_LOC, hc, dim), np.float32, MEM_CACHED)
        self.pre0 = g.alloc((B_LOC, hc), np.float32, MEM_CACHED)
        self.pre1 = g.alloc((B_LOC, hc), np.float32, MEM_CACHED)
        self.post = g.alloc((B_LOC, hc), np.float32, MEM_CACHED)
        self.comb = g.alloc((B_LOC, hc, hc), np.float32, MEM_CACHED)
        self.hc_part = g.alloc((B_LOC, 24, 8), np.float32, MEM_CACHED)
        self.rsq = g.alloc(B_LOC, np.float32, MEM_CACHED)

        self.x = g.alloc((B_LOC, dim), np.float32, MEM_CACHED)
        self.xn = g.alloc((B_LOC, dim), np.float32, MEM_CACHED)
        self.xbf = g.alloc(B_LOC * max(hc * dim, 6144, nh * hd), np.uint16, MEM_CACHED)
        self.qr = g.alloc((B_LOC, ql), np.float32, MEM_CACHED)
        self.qrn = g.alloc((B_LOC, ql), np.float32, MEM_CACHED)
        self.kv = g.alloc((B_LOC, hd), np.float32, MEM_CACHED)
        self.kvn = g.alloc((B_LOC, hd), np.float32, MEM_CACHED)
        self.q = g.alloc((B_LOC, nh, hd), np.float32, MEM_CACHED)
        self.ao = g.alloc((B_LOC, nh, hd), np.float32, MEM_CACHED)
        self.ao_bf = g.alloc((B_LOC, nh * hd), np.uint16, MEM_CACHED)
        self.woa = g.alloc((B_LOC, og, ol), np.float32, MEM_CACHED)
        self.sub = g.alloc((B_LOC, dim), np.float32, MEM_CACHED)

        self.gate = g.alloc((B_LOC, hp["n_routed"]), np.float32, MEM_CACHED)
        self.top_e = g.alloc((B_LOC, n_act), np.int32, MEM_CACHED)
        self.top_w = g.alloc((B_LOC, n_act), np.float32, MEM_CACHED)
        self.sh1 = g.alloc((B_LOC, inter), np.float32, MEM_CACHED)
        self.sh3 = g.alloc((B_LOC, inter), np.float32, MEM_CACHED)
        self.sha = g.alloc((B_LOC, inter), np.float32, MEM_CACHED)

        # EP=2 MoE exchange & global buffers (ALL B_TOT = 128 tokens!)
        self.xn_tx_bf = g.alloc((B_LOC, dim), np.uint16, MEM_CACHED)
        self.xn_rx_bf = g.alloc((B_LOC, dim), np.uint16, MEM_CACHED)
        self.xn_all = g.alloc((B_TOT, dim), np.float32, MEM_CACHED)
        self.moe_all = g.alloc((B_TOT, dim), np.float32, MEM_CACHED)
        self.rt_tx = np.empty(B_LOC * n_act * 8, dtype=np.uint8)
        self.rt_rx = np.empty(B_LOC * n_act * 8, dtype=np.uint8)
        self._xn_tx_mv = memoryview(self.xn_tx_bf).cast("B")
        self._xn_rx_mv = memoryview(self.xn_rx_bf).cast("B")
        self._rt_tx_mv = memoryview(self.rt_tx)
        self._rt_rx_mv = memoryview(self.rt_rx)

        MS = B_TOT * n_act  # 768 token-expert slots!
        self.gidx = g.alloc(MS, np.uint32, MEM_CACHED)
        self.ex_bf = g.alloc((MS, dim), np.uint16, MEM_CACHED)
        self.eh1 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.eh3 = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.eha = g.alloc((MS, inter), np.float32, MEM_CACHED)
        self.eha_bf = g.alloc((MS, inter), np.uint16, MEM_CACHED)
        self.eo = g.alloc((MS, dim), np.float32, MEM_CACHED)
        self.tok_map = g.alloc((B_TOT, 8), np.uint32, MEM_CACHED)
        self.tok_w = g.alloc((B_TOT, 8), np.float32, MEM_CACHED)
        self.tok_cnt = g.alloc(B_TOT, np.uint32, MEM_CACHED)
        # Pointer tables for 1-dispatch multi-expert kernels (cnt=1 and cnt>=5!)
        self.me_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.me_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.me_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.me_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.me_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.me_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.me_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.me_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.wm_a = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.wm_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.wm_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.wm_c = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.wm_m = g.alloc(MS * 2, np.uint32, MEM_CACHED)
        self.wm_a2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.wm_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.wm_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.wm_c2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.wm_m2 = g.alloc(MS, np.uint32, MEM_CACHED)
        # Pointer tables for 1-dispatch multi-expert k_p8_*_t{2,3,4}_me!
        self.p8_w = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.p8_s = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.p8_x = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.p8_y = g.alloc(MS * 2, np.uint64, MEM_CACHED)
        self.p8_t = g.alloc(MS * 8, np.uint32, MEM_CACHED)
        self.p8_w2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.p8_s2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.p8_x2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.p8_y2 = g.alloc(MS, np.uint64, MEM_CACHED)
        self.p8_t2 = g.alloc(MS * 4, np.uint32, MEM_CACHED)

        # Engram GPU scratch
        self.eng_ew = g.alloc((B_LOC, 6144), np.uint8, MEM_CACHED)
        self.eng_es = g.alloc((B_LOC, 192), np.uint8, MEM_CACHED)
        self.eng_kv = g.alloc((B_LOC, (hc + 1) * dim), np.float32, MEM_CACHED)
        self.eng_qk = {}
        for L_i, d_i in enumerate(m.layers):
            if d_i["has_engram"]:
                qb = g.alloc((hc, dim), np.float32, MEM_CACHED); qb[:] = d_i["eng_qk"]
                self.eng_qk[L_i] = qb

        # Attention metadata + Compressor/Indexer scratch
        self.pos_arr = g.alloc(B_LOC, np.uint32, MEM_CACHED)
        self.kv0_ptrs = g.alloc(B_LOC, np.uint64, MEM_CACHED)
        self.kv1_ptrs = g.alloc(B_LOC, np.uint64, MEM_CACHED)
        self.idx_stride = hp["window"] + hp["index_topk"] + 16
        self.idxs = g.alloc((B_LOC, self.idx_stride), np.int32, MEM_CACHED)
        self.n_idxs = g.alloc(B_LOC, np.uint32, MEM_CACHED)
        self.ckv = g.alloc((B_LOC, hd), np.float32, MEM_CACHED)
        self.csc = g.alloc((B_LOC, hd), np.float32, MEM_CACHED)
        self.iq = g.alloc((B_LOC, inh, ihd), np.float32, MEM_CACHED)
        self.iw128 = g.alloc((B_LOC, 128), np.float32, MEM_CACHED)
        self.iw = g.alloc((B_LOC, inh), np.float32, MEM_CACHED)
        self.wproj_bf = {}
        for L_i, d_i in enumerate(m.layers):
            if d_i["has_idx"]:
                wp = g.alloc((128, dim), np.uint16, MEM_CACHED); wp[:inh] = d_i["idx_wproj"]
                self.wproj_bf[L_i] = wp
        self._ar = np.arange(hp["window"] + hp["index_topk"] + 16, dtype=np.int32)

        # Full-vocab local logits (128 x 128,000 f32 = 64 MB) + local argmax!
        self.logits_full = g.alloc((B_LOC, self.vocab_full), np.float32, MEM_CACHED)
        self.am_id = g.alloc(B_LOC, np.int32, MEM_CACHED)
        self.am_val = g.alloc(B_LOC, np.float32, MEM_CACHED)

        self._ready = True
        print(f"[rank {m.rank}] DP=2+EP=2 full dense + head weights ready in {time.monotonic()-t0:.2f}s (~4.0 GB)", file=sys.stderr, flush=True)

    def _dp_fp8(self, wb_tup, x_f32, y_f32, M=64, convert_x=True):
        w, N, K = wb_tup; g = self.g
        if convert_x:
            g.launch("k_f32_to_bf16", ((M * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.xbf, M * K])
            g.barrier()
        g.launch("k_wmma_fp8_v3", ((N + 63) // 64, (M + 63) // 64, 1), (128, 1, 1), [self.xbf, w, y_f32, M, N, K])
        g.barrier()

    def _dp_hc_mix(self, h_buf, hc_fn, sc_buf, base_buf, pre_in, pre_out, x_out, B_loc):
        g = self.g; hp = self.hp; dim, hc = hp["dim"], hp["hc"]; hc_dim = hc * dim
        c0 = 0
        while c0 < B_loc:
            r = B_loc - c0
            ck = 16 if r >= 16 else (8 if r >= 8 else min(6, r))
            kn = f"k_f32_gemv_sk8_t{ck}" if ck >= 2 else "k_f32_gemv_sk8"
            g.launch(kn, (24, 8, 1), (128, 1, 1), [hc_fn, h_buf[c0:], self.hc_part[c0:], 24, hc_dim])
            c0 += ck
        g.launch("k_vec_ss_batch", (B_loc, 1, 1), (256, 1, 1), [h_buf, self.rsq, hc_dim, _fbits(hp["norm_eps"])])
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, B_loc, 1), (256, 1, 1), [h_buf, pre_in, x_out, dim])
        g.barrier()
        g.launch("k_hc_sinkhorn_sk8", (B_loc, 1, 1), (32, 1, 1),
                 [self.hc_part, self.rsq, sc_buf, base_buf, pre_out, self.post, self.comb, _fbits(hp["hc_eps"])])
        g.barrier()

    def step_dp(self, local_slots, local_tids, B_tot, B0, profile=False):
        """Execute ONE full 40-layer DP=2 + EP=2 decode step for B_tot (up to 128) simultaneous conversations!
        Rank 0 passes its B0 local slots & token IDs; Rank 1 passes its B1 = B_tot - B0 local slots & token IDs.
        ZERO Attention Allreduce, ZERO Engram Allreduce, ZERO Shared-Expert Allreduce, ZERO Head Allreduce!
        Returns ALL B_tot greedy next token IDs on BOTH ranks."""
        self.ensure_ready()
        m = self.m; g = self.g; hp = self.hp
        B1 = B_tot - B0
        B_loc = B0 if m.rank == 0 else B1
        B_peer = B1 if m.rank == 0 else B0
        B_max = max(B0, B1)
        loc_start = 0 if m.rank == 0 else B0
        peer_start = B0 if m.rank == 0 else 0
        assert len(local_slots) == B_loc and 1 <= B_loc <= self.max_local, (
            f"DPBatchRunner.step_dp requires 1 <= B_loc <= {self.max_local}, got B_loc={B_loc} (B_tot={B_tot}, B0={B0})"
        )
        M64 = ((B_loc + 63) // 64) * 64; gy64 = M64 // 64
        M128 = ((B_loc + 127) // 128) * 128; gy128 = M128 // 128

        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        nh, og, ol, ql = hp["n_heads"], hp["o_groups"], hp["o_lora"], hp["q_lora"]
        inh, ihd = hp["index_n_heads"], hp["index_head_dim"]
        win, n_act = hp["window"], hp["n_act"]
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"]); attn_scale = _fbits(hd ** -0.5)
        rt_sc_bits = _fbits(hp["route_scale"])

        for sl in local_slots:
            if sl.pos >= sl.cap_seq - 64: sl.ensure_capacity(sl.pos + 64)
        pos_list = [sl.pos for sl in local_slots]
        self.pos_arr[:B_loc] = pos_list

        eng_all = [sl.engram.step(tid) for sl, tid in zip(local_slots, local_tids)]
        emb = (m.embed_u16[local_tids].astype(np.uint32) << 16).view(np.float32)
        self.h0[:B_loc] = emb[:, None, :]
        if B_loc < M128: self.h0[B_loc:M128] = 0.0
        self.pre0[:B_loc] = 0.0; self.pre0[:B_loc, 0] = 1.0

        fast_ctx = all(p < hp["index_topk"] for p in pos_list)
        ar = self._ar
        shared_comp_L = None
        shared_topk = [np.empty(0, np.int32) for _ in range(B_loc)]
        shared_cand = [None] * B_loc

        ex_xn_bytes = B_max * dim * 2
        ex_te_bytes = B_max * n_act * 4
        ex_rt_bytes = ex_te_bytes * 2
        T = {"engram": 0.0, "hc": 0.0, "attn": 0.0, "ffn_sh": 0.0, "ex1": 0.0, "moe": 0.0, "ex2": 0.0, "head": 0.0}

        for L, (d, dw) in enumerate(zip(m.layers, self.dp_w)):
            # 0. 100% LOCAL Engram (ZERO network!)
            if d["has_engram"]:
                t0 = time.perf_counter()
                hids_all = np.stack([eng_all[b][d["eng_idx"]] for b in range(B_loc)], axis=0)
                self.eng_ew[:B_loc] = d["eng_ew"][hids_all].reshape(B_loc, 6144)
                self.eng_es[:B_loc] = d["eng_es"][hids_all].reshape(B_loc, 192)
                if B_loc < M64: self.xbf[B_loc * 6144:M64 * 6144] = 0
                w_e, r_e, k_e = dw["eng_wkv"]
                g.launch("k_engram_deq_bf16", (192, B_loc, 1), (32, 1, 1), [self.eng_ew, self.eng_es, self.xbf, B_loc]); g.barrier()
                g.launch("k_wmma_fp8_v3", ((r_e + 63) // 64, gy64, 1), (128, 1, 1), [self.xbf, w_e, self.eng_kv, B_loc, r_e, k_e]); g.barrier()
                g.launch("k_engram_gate_batch", (hc, B_loc, 1), (256, 1, 1),
                         [self.h0, self.eng_kv, self.eng_qk[L], hc, dim, eps_bits, _fbits(dim ** -0.5)]); g.barrier()
                T["engram"] += time.perf_counter() - t0

            # 1. 100% LOCAL Attention (64 heads on B_loc <= 64 slots — ZERO Attention Allreduce!)
            t0 = time.perf_counter()
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            self.kv0_ptrs[:B_loc] = [sl.win_kv[L].ctypes.data for sl in local_slots]
            self._dp_hc_mix(self.h0, d["hc_attn_fn"], d["hc_attn_scale"], d["hc_attn_base"], self.pre0, self.pre1, self.x, B_loc)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_rmsnorm", (B_loc, 1, 1), (256, 1, 1), [self.x, d["attn_norm"], self.xn, dim, eps_bits]); g.barrier()
            self._dp_fp8(d["wq_a"], self.xn, self.qr, B_loc, convert_x=True)
            self._dp_fp8(d["wkv"], self.xn, self.kv, B_loc, convert_x=False)
            g.launch("k_rmsnorm", (B_loc, 1, 1), (256, 1, 1), [self.qr, d["q_norm"], self.qrn, ql, eps_bits])
            g.launch("k_rmsnorm", (B_loc, 1, 1), (256, 1, 1), [self.kv, d["kv_norm"], self.kvn, hd, eps_bits]); g.barrier()
            self._dp_fp8(dw["wq_b"], self.qrn, self.q, B_loc, convert_x=True)
            g.launch("k_rope_multi", (1, B_loc, 1), (32, 1, 1), [self.kvn, ct, st, 1, hd, hp["rope_dim"], self.pos_arr, 0])
            g.launch("k_rope_multi", (nh, B_loc, 1), (32, 1, 1), [self.q, ct, st, nh, hd, hp["rope_dim"], self.pos_arr, 0]); g.barrier()
            g.launch("k_copy_slot_multi", (2, B_loc, 1), (256, 1, 1), [self.kvn, self.kv0_ptrs, self.pos_arr, win - 1, hd])

            # Local Compressor (100% independent per rank's own slots!)
            if d["has_comp"]:
                shared_comp_L = L
                g.launch("k_f32_to_bf16", ((M128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn, self.xbf, M128 * dim]); g.barrier()
                g.launch("k_wmma_bf16_gemm", (hd // 128, gy128, 1), (256, 1, 1), [self.xbf, d["comp_wkv"], self.ckv, M128, hd, dim])
                if ratio > 1:
                    g.launch("k_wmma_bf16_gemm", (hd // 128, gy128, 1), (256, 1, 1), [self.xbf, d["comp_wgate"], self.csc, M128, hd, dim])
                g.barrier()
                for b, sl in enumerate(local_slots):
                    p_i = pos_list[b]; latent_ready = False
                    if ratio == 1:
                        m._rmsnorm(self.ckv[b], d["comp_norm"], m.s_clat, hd); latent_ready = True
                    else:
                        if p_i % ratio == 0:
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.ckv[b], sl.comp_kv_st[L], 0, hd])
                            g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [self.csc[b], sl.comp_sc_st[L], 0, hd]); g.barrier()
                        else:
                            g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1), [sl.comp_kv_st[L], sl.comp_sc_st[L], self.ckv[b], self.csc[b], m.s_ckv, hd]); g.barrier()
                            m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                    if latent_ready:
                        g.barrier()
                        m._bf16(d["idx_wk"], m.s_clat, m.s_ik, ihd, hd); g.barrier()
                        m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                        m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, ihd)
                        g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, sl.comp_kv[L], p_i // ratio]); g.barrier()
                        m._rope(m.s_ikn, 1, ihd, p_i + 1 - ratio, True, 0); g.barrier()
                        g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, sl.idx_k[L], sl.idx_ks[L], p_i // ratio]); g.barrier()

            # 100% LOCAL Indexer (each box ONLY indexes its own B_loc slots -> ZERO indexer exchange!)
            if d["has_idx"] and not fast_ctx:
                self._dp_fp8(d["idx_wq_b"], self.qrn, self.iq[:B_loc].reshape(B_loc, inh * ihd), B_loc, convert_x=True)
                g.launch("k_f32_to_bf16", ((M128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn, self.xbf, M128 * dim]); g.barrier()
                g.launch("k_wmma_bf16_gemm", (1, gy128, 1), (256, 1, 1), [self.xbf, self.wproj_bf[L], self.iw128, M128, 128, dim]); g.barrier()
                g.launch("k_copy_slice2d", (1, B_loc, 1), (256, 1, 1), [self.iw128, self.iw, 128, inh, 0, 0, inh])
                g.launch("k_rope_multi", (inh, B_loc, 1), (32, 1, 1), [self.iq, m.rope_cmp[0], m.rope_cmp[1], inh, ihd, hp["rope_dim"], self.pos_arr, 0]); g.barrier()
                for b, sl in enumerate(local_slots):
                    p_i = pos_list[b]; cl = (p_i + 1) // ratio if use_cmp else 0
                    if cl == 0: shared_topk[b] = np.empty(0, np.int32)
                    else:
                        sel, shared_cand[b] = m.gpu_indexer_topk(L, self.iq[b], self.iw[b], sl.idx_k[shared_comp_L], sl.idx_ks[shared_comp_L], cl, shared_cand[b], split_dist=False)
                        shared_topk[b] = sel + win

            # 64-Head WMMA MQA 2-KV Attention + inv RoPE + Full wo_a (v2_grp4!) + Full wo_b (v2!) — ZERO AR1!!
            g.barrier()
            self.kv1_ptrs[:B_loc] = [sl.comp_kv[shared_comp_L].ctypes.data for sl in local_slots] if (use_cmp and shared_comp_L is not None) else self.kv0_ptrs[:B_loc]
            for b, p_i in enumerate(pos_list):
                nw = min(p_i + 1, win)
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
            if B_loc >= 8:
                g.launch("k_wmma_mqa_2kv_multi", (nh // 16, B_loc, 1), (128, 1, 1),
                         [self.q, self.kv0_ptrs, self.kv1_ptrs, dw["attn_sink"], self.idxs, self.n_idxs, self.ao, nh, self.idx_stride, win, attn_scale])
            else:
                g.launch("k_sparse_attn_2kv_multi", (nh, B_loc, 1), (256, 1, 1),
                         [self.q, self.kv0_ptrs, self.kv1_ptrs, dw["attn_sink"], self.idxs, self.n_idxs, self.ao, nh, self.idx_stride, win, attn_scale])
            g.barrier()
            g.launch("k_rope_multi", (nh, B_loc, 1), (32, 1, 1), [self.ao, ct, st, nh, hd, hp["rope_dim"], self.pos_arr, 1]); g.barrier()
            g.launch("k_f32_to_bf16", ((B_loc * nh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.ao, self.ao_bf, B_loc * nh * hd]); g.barrier()
            g.launch("k_wmma_fp8_v3_grp4", (ol // 64, gy64, og), (128, 1, 1), [self.ao_bf, dw["wo_a"][0], self.woa, B_loc, og]); g.barrier()
            self._dp_fp8(dw["wo_b"], self.woa, self.sub, B_loc, convert_x=True)
            T["attn"] += time.perf_counter() - t0

            # 2. 100% LOCAL HC post(attn) + HC mix(ffn) + ffn_norm + gate + router + FULL Shared Expert!
            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, B_loc, 1), (256, 1, 1), [self.sub, self.h0, self.post, self.comb, self.h1, dim]); g.barrier()
            self._dp_hc_mix(self.h1, d["hc_ffn_fn"], d["hc_ffn_scale"], d["hc_ffn_base"], self.pre1, self.pre0, self.x, B_loc)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_rmsnorm", (B_loc, 1, 1), (256, 1, 1), [self.x, d["ffn_norm"], self.xn, dim, eps_bits]); g.barrier()
            g.launch("k_f32_to_bf16", ((M128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn, self.xn_tx_bf, M128 * dim]); g.barrier()
            g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, gy128, 1), (256, 1, 1), [self.xn_tx_bf, d["gate_w"], self.gate, M128, hp["n_routed"], dim])
            w1, n1, k1 = dw["sh_w1"]; w3, n3, k3 = dw["sh_w3"]
            g.launch("k_wmma_fp8_v3", ((n1 + 63) // 64, gy64, 1), (128, 1, 1), [self.xn_tx_bf, w1, self.sh1, B_loc, n1, k1])
            g.launch("k_wmma_fp8_v3", ((n3 + 63) // 64, gy64, 1), (128, 1, 1), [self.xn_tx_bf, w3, self.sh3, B_loc, n3, k3]); g.barrier()
            g.launch("k_router_top6_batch", (B_loc, 1, 1), (32, 1, 1), [self.gate, d["gate_b_gpu"], self.top_e, self.top_w, rt_sc_bits])
            g.launch("k_swiglu", ((B_loc * inter + 255) // 256, 1, 1), (256, 1, 1), [self.sh1, self.sh3, self.sha, B_loc * inter, lim_bits, _fbits(1.0)]); g.barrier()
            self._dp_fp8(dw["sh_w2"], self.sha, self.sub, B_loc, convert_x=True)
            g.finish()
            T["ffn_sh"] += time.perf_counter() - t0

            # 3. EP=2 MoE Exchange 1: ONLY B_loc tokens (HALF the tokens of TP=2 -> 2x less traffic!)
            t0 = time.perf_counter()
            top_e_loc = self.top_e[:B_loc].copy()
            tw_loc = self.top_w[:B_loc].copy()
            if m.world == 1:
                top_e_all = top_e_loc; tw_all = tw_loc
                self.xn_all[:B_loc] = self.xn[:B_loc]
            else:
                self.rt_tx[:B_loc * n_act * 4] = top_e_loc.view(np.uint8).reshape(-1)
                self.rt_tx[ex_te_bytes : ex_te_bytes + B_loc * n_act * 4] = tw_loc.view(np.uint8).reshape(-1)
                m.link.exchange_raw(self._xn_tx_mv[:ex_xn_bytes], self._xn_rx_mv[:ex_xn_bytes])
                m.link.exchange_raw(self._rt_tx_mv[:ex_rt_bytes], self._rt_rx_mv[:ex_rt_bytes])
                rx_te = np.frombuffer(self.rt_rx, dtype=np.int32, count=B_peer * n_act, offset=0).reshape(B_peer, n_act)
                rx_tw = np.frombuffer(self.rt_rx, dtype=np.float32, count=B_peer * n_act, offset=ex_te_bytes).reshape(B_peer, n_act)
                if m.rank == 0:
                    top_e_all = np.concatenate([top_e_loc, rx_te], axis=0)
                    tw_all = np.concatenate([tw_loc, rx_tw], axis=0)
                    g.launch("k_copy_slot_batch", (20, B0, 1), (256, 1, 1), [self.xn, self.xn_all, 0, 0x7fffffff, dim])
                    g.launch("k_bf16_to_f32", ((B1 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_rx_bf, self.xn_all[B0:], B1 * dim])
                else:
                    top_e_all = np.concatenate([rx_te, top_e_loc], axis=0)
                    tw_all = np.concatenate([rx_tw, tw_loc], axis=0)
                    g.launch("k_bf16_to_f32", ((B0 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_rx_bf, self.xn_all, B0 * dim])
                    g.launch("k_copy_slot_batch", (20, B1, 1), (256, 1, 1), [self.xn, self.xn_all[B0:], 0, 0x7fffffff, dim])
            g.launch("k_zero_f32", ((B_tot * dim + 1023) // 1024, 1, 1), (256, 1, 1), [self.moe_all, B_tot * dim])
            g.barrier()
            T["ex1"] += time.perf_counter() - t0

            # 4. Disjoint 54%/46% EP=2 MoE across ALL B_tot tokens!
            t0 = time.perf_counter()
            flat_t = np.repeat(np.arange(B_tot, dtype=np.int32), n_act)
            flat_e = top_e_all.reshape(-1)
            flat_w = tw_all.reshape(-1)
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
                ord_t = np.argsort(lt, kind="stable"); lt_s = lt[ord_t]
                t_cnt = np.bincount(lt_s, minlength=B_tot).astype(np.uint32); t_cnt_i = t_cnt.astype(np.int64)
                pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                t_map = np.zeros((B_tot, 8), dtype=np.uint32); t_w = np.zeros((B_tot, 8), dtype=np.float32)
                t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32); t_w[lt_s, pos_in_tok] = lw[ord_t]
                self.tok_cnt[:B_tot] = t_cnt; self.tok_map[:B_tot] = t_map; self.tok_w[:B_tot] = t_w

                lt_list = lt.tolist()
                has_wmma = any(c >= 5 for c in counts.tolist())
                if has_wmma:
                    self.gidx[:n_all] = lt
                    g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.xn_all, self.gidx, self.ex_bf, dim])
                    g.barrier()

                xn_b = self.xn_all.ctypes.data; ex_b = self.ex_bf.ctypes.data
                e1_b = self.eh1.ctypes.data; e3_b = self.eh3.ctypes.data
                ea_b = self.eha.ctypes.data; eab_b = self.eha_bf.ctypes.data; eo_b = self.eo.ctypes.data
                w_l=[]; s_l=[]; x_l=[]; y_l=[]; w2_l=[]; s2_l=[]; x2_l=[]; y2_l=[]
                wa_l=[]; ww_l=[]; ws_l=[]; wc_l=[]; wm_l=[]
                wa2_l=[]; ww2_l=[]; ws2_l=[]; wc2_l=[]; wm2_l=[]
                p8_by = {2: [], 3: [], 4: []}; wm_big = []
                for sl_e, s0, cnt in zip(slots_e, starts.tolist(), counts.tolist()):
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
                    self.me_w[:2*n1]=w_l; self.me_s[:2*n1]=s_l; self.me_x[:2*n1]=x_l; self.me_y[:2*n1]=y_l
                    self.me_w2[:n1]=w2_l; self.me_s2[:n1]=s2_l; self.me_x2[:n1]=x2_l; self.me_y2[:n1]=y2_l
                    g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1), [self.me_w, self.me_s, self.me_x, self.me_y, inter, dim])
                if nw:
                    self.wm_a[:2*nw]=wa_l; self.wm_w[:2*nw]=ww_l; self.wm_s[:2*nw]=ws_l; self.wm_c[:2*nw]=wc_l; self.wm_m[:2*nw]=wm_l
                    self.wm_a2[:nw]=wa2_l; self.wm_w2[:nw]=ww2_l; self.wm_s2[:nw]=ws2_l; self.wm_c2[:nw]=wc2_l; self.wm_m2[:nw]=wm2_l
                    g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw), (128, 1, 1), [self.wm_a, self.wm_w, self.wm_s, self.wm_c, self.wm_m, inter, dim])
                # 1-dispatch multi-expert k_p8_5120_t{2,3,4}_me (205 GB/s, bit-exact!)
                p8_ranges = []
                off1 = 0; off1_t = 0; off2 = 0; off2_t = 0
                pw_l=[]; ps_l=[]; px_l=[]; py_l=[]; pt_l=[]
                pw2_l=[]; ps2_l=[]; px2_l=[]; py2_l=[]; pt2_l=[]
                for cnt in (2, 3, 4):
                    jlist = p8_by[cnt]
                    if not jlist: continue
                    nj = len(jlist)
                    p8_ranges.append((cnt, off1, 2 * nj, off1_t, off2, nj, off2_t))
                    seq_c = list(range(cnt))
                    for sl_e, s0, tc in jlist:
                        pw_l += [sl_e[6], sl_e[8]]; ps_l += [sl_e[7], sl_e[9]]
                        px_l += [xn_b, xn_b]; py_l += [e1_b + s0 * inter * 4, e3_b + s0 * inter * 4]
                        pt_l.extend(tc); pt_l.extend(tc)
                        pw2_l.append(sl_e[10]); ps2_l.append(sl_e[11])
                        px2_l.append(ea_b + s0 * inter * 4); py2_l.append(eo_b + s0 * dim * 4)
                        pt2_l.extend(seq_c)
                    off1 += 2 * nj; off1_t += 2 * nj * cnt; off2 += nj; off2_t += nj * cnt
                if off1:
                    self.p8_w[:off1]=pw_l; self.p8_s[:off1]=ps_l; self.p8_x[:off1]=px_l; self.p8_y[:off1]=py_l; self.p8_t[:off1_t]=pt_l
                    self.p8_w2[:off2]=pw2_l; self.p8_s2[:off2]=ps2_l; self.p8_x2[:off2]=px2_l; self.p8_y2[:off2]=py2_l; self.p8_t2[:off2_t]=pt2_l
                    for cnt, o1, n1c, ot1, _, _, _ in p8_ranges:
                        g.launch(f"k_p8_5120_t{cnt}_me", ((inter + 31) // 32, n1c, 1), (128, 1, 1),
                                 [self.p8_w[o1:], self.p8_s[o1:], self.p8_x[o1:], self.p8_y[o1:], self.p8_t[ot1:], dim, inter, inter])
                for sl_e, s0, cnt in wm_big:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[0], sl_e[1], e1_b + s0 * inter * 4, cnt, inter, dim])
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [ex_b + s0 * dim * 2, sl_e[2], sl_e[3], e3_b + s0 * inter * 4, cnt, inter, dim])
                g.barrier()
                g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1), [self.eh1, self.eh3, self.eha, n_all * inter, lim_bits, _fbits(1.0)])
                g.barrier()
                if has_wmma:
                    g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.eha, self.eha_bf, n_all * inter])
                    g.barrier()
                if n1:
                    g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1), [self.me_w2, self.me_s2, self.me_x2, self.me_y2, dim, inter])
                if nw:
                    g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw), (128, 1, 1), [self.wm_a2, self.wm_w2, self.wm_s2, self.wm_c2, self.wm_m2, dim, inter])
                if off2:
                    for cnt, _, _, _, o2, n2c, ot2 in p8_ranges:
                        g.launch(f"k_p8_2304_t{cnt}_me", ((dim + 31) // 32, n2c, 1), (128, 1, 1),
                                 [self.p8_w2[o2:], self.p8_s2[o2:], self.p8_x2[o2:], self.p8_y2[o2:], self.p8_t2[ot2:], inter, dim, dim])
                for sl_e, s0, cnt in wm_big:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((dim + 127) // 128, gy, 1), (256, 1, 1), [eab_b + s0 * inter * 2, sl_e[4], sl_e[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                g.barrier()
                g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, B_tot, 1), (256, 1, 1), [self.moe_all, self.eo, self.tok_map, self.tok_w, self.tok_cnt, dim])
                g.barrier()

            # Add local tokens' MoE output into sub[:B_loc] + pack peer's MoE partial sum to BF16!
            g.launch("k_add_scaled", ((B_loc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.sub, self.moe_all[loc_start:], _fbits(1.0), B_loc * dim])
            if m.world > 1:
                g.launch("k_f32_to_bf16", ((B_peer * dim + 511) // 512, 1, 1), (256, 1, 1), [self.moe_all[peer_start:], self.xn_tx_bf, B_peer * dim])
            g.finish()
            T["moe"] += time.perf_counter() - t0

            # 5. EP=2 MoE Exchange 2: ONLY peer's B_peer tokens (HALF the bytes of TP=2 AR2!)
            t0 = time.perf_counter()
            if m.world > 1:
                m.link.exchange_raw(self._xn_tx_mv[:ex_xn_bytes], self._xn_rx_mv[:ex_xn_bytes])
                g.launch("k_f32_to_bf16", ((B_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sub, self.xn_tx_bf, B_loc * dim]); g.barrier()
                a_bf, b_bf = (self.xn_tx_bf, self.xn_rx_bf) if m.rank == 0 else (self.xn_rx_bf, self.xn_tx_bf)
                g.launch("k_hc_batch_post_bf16", ((dim + 511) // 512, B_loc, 1), (256, 1, 1), [a_bf, b_bf, self.h1, self.post, self.comb, self.h0, dim])
            else:
                g.launch("k_hc_batch_post", ((dim + 255) // 256, B_loc, 1), (256, 1, 1), [self.sub, self.h1, self.post, self.comb, self.h0, dim])
            g.barrier()
            T["ex2"] += time.perf_counter() - t0

        # 6. 100% LOCAL Full-Vocab lm_head + argmax -> exchange ONLY B_max * 4 B (256 bytes!)
        t0 = time.perf_counter()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, B_loc, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim]); g.barrier()
        g.launch("k_rmsnorm", (B_loc, 1, 1), (256, 1, 1), [self.x, m.final_norm, self.xn, dim, eps_bits]); g.barrier()
        g.launch("k_f32_to_bf16", ((M128 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn, self.xbf, M128 * dim]); g.barrier()
        g.launch("k_wmma_bf16_gemm", ((self.vocab_full + 127) // 128, gy128, 1), (256, 1, 1),
                 [self.xbf, self.head_w_full, self.logits_full, M128, self.vocab_full, dim]); g.barrier()
        g.launch("k_argmax_batch", (B_loc, 1, 1), (256, 1, 1), [self.logits_full, self.am_id, self.am_val, self.vocab_full])
        g.finish()

        for sl, tid in zip(local_slots, local_tids):
            sl.pos += 1; sl.tokens.append(tid)

        loc_out = self.am_id[:B_loc].copy()
        if m.world == 1:
            all_out = loc_out.tolist()
        else:
            tx_id = np.zeros(B_max, dtype=np.int32); tx_id[:B_loc] = loc_out
            rx_id = np.empty(B_max, dtype=np.int32)
            m.link.exchange_raw(memoryview(tx_id).cast("B"), memoryview(rx_id).cast("B"))
            if m.rank == 0:
                all_out = loc_out.tolist() + rx_id[:B1].tolist()
            else:
                all_out = rx_id[:B0].tolist() + loc_out.tolist()
        T["head"] += time.perf_counter() - t0
        if profile:
            tot = sum(T.values())
            print("  DP=2+EP=2 profile:", " | ".join(f"{k}={v*1e3:.1f}ms" for k, v in sorted(T.items(), key=lambda x: -x[1])), f"| sum={tot*1e3:.1f}ms", flush=True)
        return all_out
