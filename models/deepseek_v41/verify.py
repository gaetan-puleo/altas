"""Ultra-fast PM4-Graph multi-token verification (K=2..6) for speculative decoding on 1 or 2 Strix Halos.

Saturated decode-path verification:
  - Single-pass multi-token Engram (k_f8_6144_n1t{K}r16, asymmetric 54%/46% TP split)
  - Batched 1-dispatch K-token KV copy (k_copy_slot_batch) & 2-KV attention (k_sparse_attn_2kv_batch)
  - Fused GPU k_hc_mean (layers 37..39) & k_router_top6_batch (0 CPU NumPy routing!)
  - Fused k_hc_batch_post_bf16 (0 k_bf16_add_f32 dispatches) & k_reduce_tok_bf16 (replaces ALL Wave 4 k_add_scaled!)
  - Zero-drain overlapped FFN (gr3_gate -> submit -> gr3_sh enqueued immediately behind!)
  - Zero-header exchange_raw() BF16 allreduce + 54%/46% bandwidth-balanced distinct-expert assignment!
"""
import math, os, struct, sys, time
import numpy as np
from athena_kfd import MEM_CACHED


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

        # Multi-token Engram scratch
        self.eng_in = g.alloc((K, 6144), np.float32, MEM_CACHED)
        self.eng_loc = g.alloc((K, model.eng_ex_n), np.float32, MEM_CACHED)
        self.eng_tx = g.alloc((K, model.eng_ex_n), np.uint16, MEM_CACHED)
        self.eng_rx = g.alloc((K, model.eng_ex_n), np.uint16, MEM_CACHED)
        self.eng_kv = np.empty((K, (hc + 1) * dim), np.float32)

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
        self._comp_r2_layers = [L_i for L_i, d_i in enumerate(model.layers) if d_i["has_comp"] and d_i["ratio"] > 1]
        self._comp_r2_map = {L_i: ci for ci, L_i in enumerate(self._comp_r2_layers)}
        self._st_kv = g.alloc((max(1, len(self._comp_r2_layers)), K, hd), np.float32, MEM_CACHED)
        self._st_sc = g.alloc((max(1, len(self._comp_r2_layers)), K, hd), np.float32, MEM_CACHED)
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
        self._me_rw_mv = memoryview(self.me_rw).cast("B")
        self._tok_map_mv = memoryview(self.tok_map).cast("B")
        self._tok_cnt_mv = memoryview(self.tok_cnt).cast("B")

        self.logits = g.alloc((K, model.local_vocab), np.float32, MEM_CACHED)
        self.head_ap = g.alloc((K, model.local_vocab), np.float32, MEM_CACHED)
        self.head_thr = g.alloc((K, 2), np.float32, MEM_CACHED)
        self.tx_bf16 = g.alloc((K, dim), np.uint16, MEM_CACHED)
        self.rx_bf16 = g.alloc((K, dim), np.uint16, MEM_CACHED)
        self._tx_mv = memoryview(self.tx_bf16).cast("B")
        self._rx_mv = memoryview(self.rx_bf16).cast("B")
        self.cap_h = [g.alloc((K, dim), np.float32, MEM_CACHED) for _ in range(3)]

        # Optional n+1 router-lens probe (ATHENA_PRED_PROBE=1): measurement only, never changes routing/outputs.
        self._probe = os.environ.get("ATHENA_PRED_PROBE", "") not in ("", "0")
        self._probe_prev = None
        self._probe_stats = None
        self._probe_calls = 0
        if self._probe:
            n_routed = hp["n_routed"]; n_act = hp["n_act"]
            self._probe_xn = g.alloc((K, dim), np.float32, MEM_CACHED)
            self._probe_gate = g.alloc((K, n_routed), np.float32, MEM_CACHED)
            self._probe_e = g.alloc((K, n_act), np.int32, MEM_CACHED)
            self._probe_w = g.alloc((K, n_act), np.float32, MEM_CACHED)
            self._probe_gate2 = g.alloc((K, n_routed), np.float32, MEM_CACHED)
            self._probe_e2 = g.alloc((K, n_act), np.int32, MEM_CACHED)
            self._probe_w2 = g.alloc((K, n_act), np.float32, MEM_CACHED)
            self._probe_e_mv = memoryview(self._probe_e).cast("B")
            self._probe_e2_mv = memoryview(self._probe_e2).cast("B")
            nL = hp["n_layers"]
            self._probe_stats = {
                "calls": 0, "variants": {
                    "lens": [[0, 0, 0, 0, 0, 0, 0, 0] for _ in range(nL)],
                    "gatein": [[0, 0, 0, 0, 0, 0, 0, 0] for _ in range(nL)],
                },
            }

        self._graphs = {}

    def _probe_layer(self, L, K, te_flat, n_act, rt_sc_bits):
        """Compare last layer's predictions for layer L with actual top-k; predict layer L+1.
        Expects self.x = pre-FFN residual at layer L, self.xn = current router input at layer L."""
        m = self.m; g = self.g; hp = m.hp
        actual = [te_flat[ti * n_act:(ti + 1) * n_act] for ti in range(K)]
        prev = self._probe_prev
        if prev is not None:
            st = self._probe_stats
            for vi, name in enumerate(("lens", "gatein")):
                preds = prev[vi]
                rows = st["variants"][name]
                for ti in range(K):
                    a = actual[ti]; p = preds[ti]
                    aset = set(a)
                    row = rows[L]
                    row[0] += 1
                    for mi, M in enumerate((1, 2, 4, 6)):
                        row[1 + mi] += len(set(p[:M]) & aset)
                    row[5] += int(p[0] == a[0])
                    row[6] += int(p[0] in aset)
                    row[7] += int(set(p) == aset)
        if L + 1 >= hp["n_layers"]:
            self._probe_prev = None
            return
        dim = hp["dim"]; n_routed = hp["n_routed"]
        eps_bits = _fbits(hp["norm_eps"])
        dn = m.layers[L + 1]
        # Router lens (paper 2612.13265): RMSNorm_target(pre-FFN residual_L) @ W_target^T, target bias applied by top6 kernel.
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, dn["ffn_norm"], self._probe_xn, dim, eps_bits])
        g.barrier()
        g.launch(f"k_bf16_gemv_t{K}", ((n_routed + 3) // 4, 1, 1), (128, 1, 1),
                 [dn["gate_w"], self._probe_xn, self._probe_gate, n_routed, dim])
        g.barrier()
        g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1),
                 [self._probe_gate, dn["gate_b_gpu"], self._probe_e, self._probe_w, rt_sc_bits])
        # FATE/gate-in baseline: current layer's normalized gate input fed straight into next layer's gate.
        g.launch(f"k_bf16_gemv_t{K}", ((n_routed + 3) // 4, 1, 1), (128, 1, 1),
                 [dn["gate_w"], self.xn, self._probe_gate2, n_routed, dim])
        g.barrier()
        g.launch("k_router_top6_batch", (K, 1, 1), (32, 1, 1),
                 [self._probe_gate2, dn["gate_b_gpu"], self._probe_e2, self._probe_w2, rt_sc_bits])
        fence = g.submit()
        g.wait(fence)
        nb = K * n_act * 4
        fmt = f"<{K * n_act}i"
        lens = struct.unpack(fmt, self._probe_e_mv[:nb])
        gatein = struct.unpack(fmt, self._probe_e2_mv[:nb])
        self._probe_prev = ([lens[ti * n_act:(ti + 1) * n_act] for ti in range(K)],
                            [gatein[ti * n_act:(ti + 1) * n_act] for ti in range(K)])

    def _probe_report(self):
        """Print cumulative prediction accuracy summary (called sparingly)."""
        st = self._probe_stats
        m = self.m
        out = [f"[predprobe rank {m.rank}] calls={st['calls']}"]
        for name in ("lens", "gatein"):
            rows = st["variants"][name]
            n = sum(r[0] for r in rows)
            if n == 0:
                continue
            h1 = sum(r[1] for r in rows); h2 = sum(r[2] for r in rows)
            h4 = sum(r[3] for r in rows); h6 = sum(r[4] for r in rows)
            t1 = sum(r[5] for r in rows); t1in = sum(r[6] for r in rows); full = sum(r[7] for r in rows)
            out.append(f"{name}: n={n} r@1={h1/(n*6):.3f} r@2={h2/(n*6):.3f} r@4={h4/(n*6):.3f} r@6={h6/(n*6):.3f} top1exact={t1/n:.3f} top1in={t1in/n:.3f} full={full/n:.3f}")
        # Per-layer r@6 for lens and gatein (only layers with data)
        if st["variants"]["lens"]:
            vals = []
            for L in range(len(st["variants"]["lens"])):
                rl = st["variants"]["lens"][L]; rg = st["variants"]["gatein"][L]
                if rl[0]:
                    vals.append(f"{L}:{rl[4]/(rl[0]*6):.2f}/{rg[4]/(rg[0]*6):.2f}")
            out.append("layer r@6 lens/gatein " + " ".join(vals))
        print(" | ".join(out), file=sys.stderr, flush=True)

    def _fp8_k(self, wb_tup, x_buf, y_buf, K, grouped=False, ys=None):
        w, rows, k = wb_tup
        grp = "g1024" if (grouped and k == 4096) else ""
        xs = (rows // 1024) * k if (grouped and k == 4096) else k
        kn = f"k_f8_{k}_n1t{K}r16{grp}"
        grid = ((rows + 15) // 16, 1, 1)
        blk = (32 * ((k + 511) // 512), 1, 1)
        self.g.launch(kn, grid, blk, [w, x_buf, y_buf, rows, k, xs, ys if ys is not None else rows] + list(range(K)))

    def _build_graphs(self, K):
        """Record PM4 Graphs per layer + head Graph for token count K."""
        if K in self._graphs:
            return self._graphs[K]
        m = self.m; g = self.g; hp = m.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        ql = hp["q_lora"]; R, W = m.rank, m.world
        lim_bits = _fbits(hp["swiglu_limit"])
        eps_bits = _fbits(hp["norm_eps"])
        hc_eps_bits = _fbits(hp["hc_eps"])
        rt_sc_bits = _fbits(hp["route_scale"])
        n_k = K * dim
        layer_grs = []

        for L, d in enumerate(m.layers):
            # Graph 1: (optional k_hc_mean on L=37..39!) + HC_attn + Sinkhorn + attn_norm + wq_a/wkv + q_norm/kv_norm + wq_b
            g.graph_begin()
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
            gr1 = g.graph_end()

            # Graph 2: wo_a (grouped!) + wo_b + fused k_f32_to_bf16 for AR1!
            g.graph_begin()
            self._fp8_k(d["wo_a"], self.ao, self.woa, K, grouped=True)
            g.barrier()
            self._fp8_k(d["wo_b"], self.woa, self.sub, K, grouped=False)
            if W > 1:
                g.barrier()
                g.launch("k_f32_to_bf16", ((n_k + 511) // 512, 1, 1), (256, 1, 1), [self.sub, self.tx_bf16, n_k])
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

        # Head Graph: HC_pre + final_norm + k_bf16_gemv_t{K}(head_w) -> ALL K tokens full exact BF16 in 2.8 ms!
        # (2.4x-5.3x faster than k_head_i6_s1+s2 which took 6.8-15.3 ms for K=2..5, and 100% full exact logits!)
        g.graph_begin()
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, K, 1), (256, 1, 1), [self.h0, self.pre0, self.x, dim])
        g.barrier()
        g.launch("k_rmsnorm", (K, 1, 1), (256, 1, 1), [self.x, m.final_norm, self.xn, dim, eps_bits])
        g.barrier()
        g.launch(f"k_bf16_gemv_t{K}", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [m.head_w, self.xn, self.logits, m.local_vocab, dim])
        gr_head = g.graph_end()

        self._graphs[K] = (layer_grs, gr_head)
        return layer_grs, gr_head

    def _assign_distinct_balanced(self, L, all_eids_sorted):
        """Deterministic 54%/46% expert ownership respecting disjoint `hot_owner[L]` (zero cross-batch SSD thrashing!).
        Only dynamically balances experts without a pinned hot_owner (< 0). Both ranks compute identical results."""
        m = self.m
        if m.world == 1:
            return {e: 0 for e in all_eids_sorted}
        ho = m.hot_owner[L]
        r0 = []; r1 = []
        free0 = []; free1 = []
        for e in all_eids_sorted:
            p = int(ho[e])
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
        layer_grs, gr_head = self._build_graphs(K)
        nb_ar = K * dim * 2
        tx_ar = self._tx_mv[:nb_ar]; rx_ar = self._rx_mv[:nb_ar]
        fast_ctx = (pos0 + K <= hp["index_topk"])

        # Snapshot ratio=2 compressor staging buffers so commit() can restore exact state on rejection
        st_bak = {L: (m.layers[L]["comp_kv_st"].copy(), m.layers[L]["comp_sc_st"].copy()) for L in self._comp_r2_layers}
        st_snaps = {}

        if os.environ.get("ATHENA_PROFILE") == "1":
            profile = True
        T = {"engram": 0.0, "read": 0.0, "attn": 0.0, "comp_idx": 0.0, "ffn_sh": 0.0, "moe": 0.0, "allred": 0.0, "gpu_wait": 0.0, "net": 0.0, "head": 0.0}
        eng_all = [m.engram_hasher.step(tid) for tid in token_ids]
        emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
        self.h0[:K] = emb[:, None, :]
        self.pre0[:K] = 0.0; self.pre0[:K, 0] = 1.0

        # Build exact causal window indices: past [lo_w .. pos0-1] in ring [0..win-1] + staged [win .. win+ti]
        w_ixs = []
        for ti in range(K):
            p_i = pos0 + ti
            lo_w = max(0, p_i - win + 1)
            n_past = max(0, pos0 - lo_w)
            n_cur = ti + 1
            w_ix = np.empty(n_past + n_cur, dtype=np.int32)
            if n_past > 0:
                w_ix[:n_past] = (np.arange(lo_w, pos0, dtype=np.int32) & (win - 1))
            w_ix[n_past:] = np.arange(win, win + n_cur, dtype=np.int32)
            w_ixs.append(w_ix)
        if fast_ctx:
            for ti in range(K):
                p_i = pos0 + ti
                w_ix = w_ixs[ti]; nw = len(w_ix)
                self.idxs_r0[ti, :nw] = w_ix; self.n_idxs_r0[ti] = nw
                c1 = p_i + 1
                self.idxs_r1[ti, :nw] = w_ix
                self.idxs_r1[ti, nw:nw + c1] = self._cmp_arange_ext[:c1]
                self.n_idxs_r1[ti] = nw + c1
                c2 = (p_i + 1) // 2
                self.idxs_r2[ti, :nw] = w_ix
                if c2 > 0:
                    self.idxs_r2[ti, nw:nw + c2] = self._cmp_arange_ext[:c2]
                self.n_idxs_r2[ti] = nw + c2

        shared_comp_kv = None
        shared_idx_k = None; shared_idx_ks = None
        shared_topk = [np.empty(0, np.int32) for _ in range(K)]
        shared_cand = [None] * K
        n_act = hp["n_act"]
        rt_fmt_e = f"<{K * n_act}i"
        rt_fmt_w = f"<{K * n_act}f"
        rt_nb = K * n_act * 4
        if self._probe:
            self._probe_prev = None
            self._probe_stats["calls"] += 1
        rt_sc_bits = _fbits(hp["route_scale"])

        for L, (d, (gr1, gr2, gr3_gate, gr3_sh, gr4)) in enumerate(zip(m.layers, layer_grs)):
            # 0. Single-pass multi-token Engram
            if d["has_engram"]:
                t0 = time.perf_counter()
                hids_all = np.stack([eng_all[ti][d["eng_idx"]] for ti in range(K)], axis=0)
                rows_all = m._engram_fetch_rows(d, hids_all, tag=8600 + L)
                es_all = d["eng_es"][hids_all]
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
                    m.link.exchange_bytes(memoryview(self.eng_tx).cast("B")[:nb_e], memoryview(self.eng_rx).cast("B")[:nb_e], tag=380 + L)
                    en = m.eng_ex_n; en1 = (hc + 1) * dim - en
                    for ti in range(K):
                        if m.rank == 0:
                            self.eng_kv[ti, :en] = (self.eng_tx[ti, :en].astype(np.uint32) << 16).view(np.float32)
                            self.eng_kv[ti, en:] = (self.eng_rx[ti, :en1].astype(np.uint32) << 16).view(np.float32)
                        else:
                            self.eng_kv[ti, :en] = (self.eng_rx[ti, :en].astype(np.uint32) << 16).view(np.float32)
                            self.eng_kv[ti, en:] = (self.eng_tx[ti, :en1].astype(np.uint32) << 16).view(np.float32)
                else:
                    self._fp8_k(d["eng_wkv"], self.eng_in, self.eng_loc, K)
                    g.finish()
                    self.eng_kv[:K] = self.eng_loc[:K]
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

            # 1. PM4 Graph 1 + Batched RoPE + Batched KV copy!
            t0 = time.perf_counter()
            ratio = d["ratio"]; use_cmp = ratio > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            g.graph_launch(gr1)
            g.barrier()
            g.launch("k_rope_batch", (1, K, 1), (32, 1, 1), [self.kv1n, ct, st, 1, hd, hp["rope_dim"], pos0, 0])
            g.launch("k_rope_batch", (lnh, K, 1), (32, 1, 1), [self.q, ct, st, lnh, hd, hp["rope_dim"], pos0, 0])
            g.barrier()
            g.launch("k_copy_slot_batch", (2, K, 1), (256, 1, 1), [self.kv1n, d["win_kv"], win, 0x7fffffff, hd])

            # Compressor & Indexer (100% GPU for fast_ctx -> ZERO g.finish()!)
            if d["has_comp"] or (d["has_idx"] and not fast_ctx):
                tc0 = time.perf_counter()
                for ti in range(K):
                    p_i = pos0 + ti
                    comp_len = (p_i + 1) // ratio if use_cmp else 0
                    if d["has_comp"]:
                        latent_ready = False
                        if ratio == 1:
                            m._bf16(d["comp_wkv"], self.xn[ti], m.s_ckv, hd, dim); g.barrier()
                            m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                        else:
                            m._bf16(d["comp_wkv"], self.xn[ti], m.s_ckv, hd, dim)
                            m._bf16(d["comp_wgate"], self.xn[ti], m.s_csc, hd, dim); g.barrier()
                            sl_i = p_i % ratio
                            if sl_i == 0:
                                c_idx = self._comp_r2_map[L]
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_ckv, d["comp_kv_st"], 0, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_csc, d["comp_sc_st"], 0, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_ckv, self._st_kv[c_idx], ti, hd])
                                g.launch("k_copy_slot", (2, 1, 1), (256, 1, 1), [m.s_csc, self._st_sc[c_idx], ti, hd])
                                st_snaps[(ti, L)] = (c_idx, ti)
                                g.barrier()
                            else:
                                g.launch("k_comp_merge2", (2, 1, 1), (256, 1, 1),
                                         [d["comp_kv_st"], d["comp_sc_st"], m.s_ckv, m.s_csc, m.s_ckv, hd])
                                g.barrier()
                                m._rmsnorm(m.s_ckv, d["comp_norm"], m.s_clat, hd); latent_ready = True
                        shared_comp_kv = d["comp_kv_cache"]
                        if latent_ready:
                            g.barrier()
                            m._bf16(d["idx_wk"], m.s_clat, m.s_ik, hp["index_head_dim"], hd); g.barrier()
                            m._rope(m.s_clat, 1, hd, p_i + 1 - ratio, True, 0); g.barrier()
                            m._rmsnorm(m.s_ik, d["idx_knorm"], m.s_ikn, hp["index_head_dim"])
                            g.launch("k_quant_fp4_512_slot", (1, 1, 1), (128, 1, 1), [m.s_clat, d["comp_kv_cache"], p_i // ratio]); g.barrier()
                            m._rope(m.s_ikn, 1, hp["index_head_dim"], p_i + 1 - ratio, True, 0); g.barrier()
                            g.launch("k_quant_mxfp4_128_slot", (1, 1, 1), (32, 1, 1), [m.s_ikn, d["idx_k_cache"], d["idx_ks_cache"], p_i // ratio]); g.barrier()
                        shared_idx_k = d["idx_k_cache"]; shared_idx_ks = d["idx_ks_cache"]
                    if d["has_idx"] and not fast_ctx:
                        if comp_len == 0:
                            shared_topk[ti] = np.empty(0, np.int32)
                        else:
                            m._fp8(d["idx_wq_b"], self.qrn[ti], m.s_iq)
                            m._bf16(d["idx_wproj"], self.xn[ti], m.s_iw, hp["index_n_heads"], dim); g.barrier()
                            m._rope(m.s_iq, hp["index_n_heads"], hp["index_head_dim"], p_i, True, 0); g.barrier()
                            sel, shared_cand[ti] = m.gpu_indexer_topk(L, m.s_iq, m.s_iw, shared_idx_k, shared_idx_ks, comp_len, shared_cand[ti])
                            shared_topk[ti] = sel + split_at
                T["comp_idx"] += time.perf_counter() - tc0

            # 1-DISPATCH BATCHED K-TOKEN 2-KV SPARSE ATTENTION!
            g.barrier()
            ckv_ptr = shared_comp_kv if shared_comp_kv is not None else d["win_kv"]
            if fast_ctx:
                if ratio == 0:
                    ix_b, ni_b = self.idxs_r0, self.n_idxs_r0
                elif ratio == 1:
                    ix_b, ni_b = self.idxs_r1, self.n_idxs_r1
                else:
                    ix_b, ni_b = self.idxs_r2, self.n_idxs_r2
            else:
                for ti in range(K):
                    w_ix = w_ixs[ti]; nw = len(w_ix)
                    tk = shared_topk[ti] if use_cmp else np.empty(0, np.int32)
                    self.idxs_r1[ti, :nw] = w_ix
                    if len(tk) > 0: self.idxs_r1[ti, nw:nw + len(tk)] = tk
                    self.n_idxs_r1[ti] = nw + len(tk)
                ix_b, ni_b = self.idxs_r1, self.n_idxs_r1
            g.launch("k_sparse_attn_2kv_batch", (lnh, K, 1), (256, 1, 1),
                     [self.q, d["win_kv"], ckv_ptr, d["attn_sink"], ix_b, ni_b, self.ao, lnh, self.idx_stride, split_at, attn_scale])
            g.barrier()

            g.launch("k_rope_batch", (lnh, K, 1), (32, 1, 1), [self.ao, ct, st, lnh, hd, hp["rope_dim"], pos0, 1])
            g.barrier()
            g.graph_launch(gr2)
            T["attn"] += time.perf_counter() - t0

            # AR1: zero-header exchange_raw!
            t0 = time.perf_counter()
            if m.world > 1:
                g.finish()
                tg = time.perf_counter()
                T["gpu_wait"] += tg - t0
                m.link.exchange_raw(tx_ar, rx_ar)
                T["net"] += time.perf_counter() - tg
            else:
                g.barrier()
            T["allred"] += time.perf_counter() - t0

            # 2. ZERO-DRAIN OVERLAPPED FFN: gr3_gate (with GPU router!) -> fence_r -> gr3_sh enqueued immediately behind!
            t0 = time.perf_counter()
            g.graph_launch(gr3_gate)
            fence_r = g.submit()
            g.graph_launch(gr3_sh)
            g._kick()
            g.wait(fence_r)
            T["ffn_sh"] += time.perf_counter() - t0

            # 3. Unpack GPU Router (0 CPU NumPy!) + Bandwidth-Balanced Distinct-Expert Assignment (overlapped with gr3_sh!)
            t0 = time.perf_counter()
            te_flat = struct.unpack(rt_fmt_e, self._top_e_mv[:rt_nb])
            tw_flat = struct.unpack(rt_fmt_w, self._top_w_mv[:rt_nb])
            if self._probe and K >= 2:
                self._probe_layer(L, K, te_flat, n_act, rt_sc_bits)

            all_e = sorted(set(te_flat))
            who = self._assign_distinct_balanced(L, all_e)
            by_exp = {}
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
                slots = m._fetch_experts_parallel(L, eids, is_prefill=is_prefill)
                T["read"] += time.perf_counter() - tr0
                jobs = []; cur = 0
                w_l = []; s_l = []; x_l = []; y_l = []
                w2_l = []; s2_l = []; x2_l = []; y2_l = []
                rw_all = []
                xn_b = self.xn.ctypes.data; e1_b = self.eh1.ctypes.data; e3_b = self.eh3.ctypes.data
                ea_b = self.eha.ctypes.data; eo_b = self.eo.ctypes.data

                for eid, sl in zip(eids, slots):
                    pairs = by_exp[eid]
                    for off in range(0, len(pairs), 4):
                        ch = pairs[off:off + 4]
                        t_c = [p[0] for p in ch]; w_c = [p[1] for p in ch]
                        rw_all.extend(w_c)
                        for bi, tok in enumerate(t_c):
                            tok_slots[tok].append(cur + bi)
                        if len(t_c) == 1:
                            w_l.append(sl[6]); w_l.append(sl[8]); s_l.append(sl[7]); s_l.append(sl[9])
                            xt = xn_b + t_c[0] * dim * 4
                            x_l.append(xt); x_l.append(xt)
                            y_l.append(e1_b + cur * inter * 4); y_l.append(e3_b + cur * inter * 4)
                            w2_l.append(sl[10]); s2_l.append(sl[11])
                            x2_l.append(ea_b + cur * inter * 4); y2_l.append(eo_b + cur * dim * 4)
                        jobs.append((sl, t_c, cur))
                        cur += len(ch)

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

                # Wave 1: 1 batched dispatch for ALL nt==1 w1+w3 + k_p8_5120_t{2..4} for nt>=2
                if n1:
                    g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                             [self.me_w, self.me_s, self.me_x, self.me_y, inter, dim])
                for sl, t_c, s0 in jobs:
                    nt = len(t_c)
                    if nt > 1:
                        g.launch(f"k_p8_5120_t{nt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[0], sl[1], xn_b, e1_b + s0 * inter * 4, dim, inter, inter] + t_c)
                        g.launch(f"k_p8_5120_t{nt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[2], sl[3], xn_b, e3_b + s0 * inter * 4, dim, inter, inter] + t_c)
                g.barrier()

                # Wave 2: 1 SINGLE batched k_swiglu_me for ALL `cur` expert slots!
                g.launch("k_swiglu_me", ((inter + 255) // 256, cur, 1), (256, 1, 1),
                         [self.eh1, self.eh3, self.eha, self.me_rw, inter, lim_bits])
                g.barrier()

                # Wave 3: 1 batched dispatch for ALL nt==1 w2 + k_p8_2304_t{2..4} for nt>=2
                if n1:
                    g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                             [self.me_w2, self.me_s2, self.me_x2, self.me_y2, dim, inter])
                for sl, t_c, s0 in jobs:
                    nt = len(t_c)
                    if nt > 1:
                        g.launch(f"k_p8_2304_t{nt}", ((dim + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[4], sl[5], ea_b + s0 * inter * 4, eo_b + s0 * dim * 4, inter, dim, dim] + list(range(nt)))
                g.barrier()

            # Wave 4 + AR2 pack in ONE SINGLE DISPATCH (k_reduce_tok_bf16 kills 760 k_add_scaled + 40 f32_to_bf16!)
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
                T["gpu_wait"] += tg - t0
                m.link.exchange_raw(tx_ar, rx_ar)
                T["net"] += time.perf_counter() - tg
            T["allred"] += time.perf_counter() - t0

            g.graph_launch(gr4)
            g.barrier()

        # 4. Head PM4 Graph (ALL K tokens full exact BF16 in 2.8 ms!)
        t0 = time.perf_counter()
        g.graph_launch(gr_head)
        g.finish()
        if full_logits:
            out_res = self.logits[:K]
        else:
            out_res = m.greedy_tokens_batch(self.logits, K)
        T["head"] += time.perf_counter() - t0

        self._last_verify = (pos0, K, st_bak, st_snaps)
        if self._probe and (self._probe_stats["calls"] in (1, 2, 5) or self._probe_stats["calls"] % 10 == 0):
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
