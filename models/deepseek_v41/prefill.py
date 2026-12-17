"""DeepSeek-V4.1-Flash CED (Causal Encoder-Decoder) WMMA prefill on 1 or 2 Strix Halo machines.

Implements Section 2.2 & 3.2.2 of DeepSeek_V41_Tech_Report.pdf:
  - Causal Encoder (layers 0..19): runs on ALL M prompt tokens (batch / ubatch).
  - Layer 20 Global KV projection: projects all M tokens' global KV directly from H_20 (1 BF16 WMMA!).
  - Causal Decoder (layers 20..39): Decoder SWA Bounded Replay -> runs ONLY on the last min(M, 128) tokens!
    Halves total prefill FLOPs, expert reads, and network allreduce for M >> 128!
  - GPU-side BF16 allreduce (k_f32_to_bf16 -> dual-cable Thunderbolt -> k_bf16_add_f32): ZERO CPU conversion!
"""
import concurrent.futures, math, os, struct, sys, time
import numpy as np
from athena_kfd import MEM_CACHED


def _fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class PrefillRunner:
    """Reusable GPU workspace for CED batch/ubatch WMMA prefill."""

    def __init__(self, model, batch_size=2048, ubatch_size=1024):
        self.m = model
        self.g = model.gpu
        self.batch_size = ((batch_size + 127) // 128) * 128
        self.ubatch_size = ((ubatch_size + 127) // 128) * 128
        hp = model.hp
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        lnh, log_, ol, ql = model.local_nh, model.local_og, hp["o_lora"], hp["q_lora"]
        B = self.batch_size
        U = self.ubatch_size
        g = self.g
        self._base_bufs = []
        self._sp_bufs = []
        self._sp_ready = False
        self._sp_max_loc = 0
        self.w_bf = None

        def _alloc(shape, dtype=np.float32, kind=MEM_CACHED):
            arr = g.alloc(shape, dtype, kind)
            self._base_bufs.append(arr)
            return arr

        try:
            self.h0 = _alloc((B, hc, dim), np.float32, MEM_CACHED)
            self.h1 = _alloc((B, hc, dim), np.float32, MEM_CACHED)
            self.pre0 = _alloc((B, hc), np.float32, MEM_CACHED)
            self.pre1 = _alloc((B, hc), np.float32, MEM_CACHED)
            self.post_b = _alloc((B, hc), np.float32, MEM_CACHED)
            self.comb_b = _alloc((B, hc, hc), np.float32, MEM_CACHED)
            self.rsq_b = _alloc(B, np.float32, MEM_CACHED)
            self.mix24 = _alloc((B, 24), np.float32, MEM_CACHED)

            self.x_f32 = _alloc((B, dim), np.float32, MEM_CACHED)
            self.xn_f32 = _alloc((B, dim), np.float32, MEM_CACHED)
            self.sub_f32 = _alloc((B, dim), np.float32, MEM_CACHED)
            self.tx_bf16 = _alloc((B, dim), np.uint16, MEM_CACHED)
            self.rx_bf16 = _alloc((B, dim), np.uint16, MEM_CACHED)
            self.gate_f32 = _alloc((B, hp["n_routed"]), np.float32, MEM_CACHED)
            self.sh1_f32 = _alloc((B, model.local_inter), np.float32, MEM_CACHED)
            self.sh3_f32 = _alloc((B, model.local_inter), np.float32, MEM_CACHED)
            self.sha_f32 = _alloc((B, model.local_inter), np.float32, MEM_CACHED)

            self.qr_f32 = _alloc((U, ql), np.float32, MEM_CACHED)
            self.qrn_f32 = _alloc((U, ql), np.float32, MEM_CACHED)
            self.q_f32 = _alloc((U, lnh, hd), np.float32, MEM_CACHED)
            self.kv_f32 = _alloc((B, hd), np.float32, MEM_CACHED)
            self.kvn_f32 = _alloc((B, hd), np.float32, MEM_CACHED)
            self.ao_f32 = _alloc((U, lnh, hd), np.float32, MEM_CACHED)
            self.woa_f32 = _alloc((U, log_, ol), np.float32, MEM_CACHED)
            self.x_bf = _alloc(B * max(hc * dim, 6144), np.uint16, MEM_CACHED)

            MAX_TE = (int(B * hp["n_act"] * 0.72) + 256) if model.world == 2 else (B * hp["n_act"])
            self._max_te = MAX_TE
            self.e_x_bf = _alloc((MAX_TE, dim), np.uint16, MEM_CACHED)
            self.e_h1 = _alloc((MAX_TE, inter), np.float32, MEM_CACHED)
            self.e_h3 = _alloc((MAX_TE, inter), np.float32, MEM_CACHED)
            # k_swiglu is element-wise in-place safe -> alias e_ha to e_h1 (-111 MB at B=2048!)
            self.e_ha = self.e_h1
            self.e_ha_bf = _alloc((MAX_TE, inter), np.uint16, MEM_CACHED)
            self.e_out = _alloc((MAX_TE, dim), np.float32, MEM_CACHED)
            self.g_idx = _alloc(MAX_TE + 64, np.int32, MEM_CACHED)
            self.tok_map = _alloc((B, 8), np.uint32, MEM_CACHED)
            self.tok_w = _alloc((B, 8), np.float32, MEM_CACHED)
            self.tok_cnt = _alloc(B, np.uint32, MEM_CACHED)
            # Multi-expert batched pointer tables (for cnt==1, 2..4, 5..64 hit-first split-launch MoE!)
            ME_MAX = hp["n_routed"]
            self.me_w13 = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.me_s13 = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.me_x13 = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.me_y13 = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.me_w2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.me_s2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.me_x2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.me_y2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.p8_w1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.p8_s1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.p8_x1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.p8_y1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.p8_t1  = _alloc(2 * ME_MAX * 4, np.uint32, MEM_CACHED)
            self.p8_w2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.p8_s2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.p8_x2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.p8_y2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.p8_t2  = _alloc(ME_MAX * 4, np.uint32, MEM_CACHED)
            self.wm_a1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.wm_w1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.wm_s1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.wm_c1  = _alloc(2 * ME_MAX, np.uint64, MEM_CACHED)
            self.wm_m1  = _alloc(2 * ME_MAX, np.uint32, MEM_CACHED)
            self.wm_a2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.wm_w2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.wm_s2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.wm_c2  = _alloc(ME_MAX, np.uint64, MEM_CACHED)
            self.wm_m2  = _alloc(ME_MAX, np.uint32, MEM_CACHED)
            self._has_me = all(
                k in g.kernels for k in (
                    "k_mxfp4_w1w3_me", "k_mxfp4_w2_me", "k_wmma_mxfp4_v3_me",
                    "k_p8_5120_t2_me", "k_p8_5120_t3_me", "k_p8_5120_t4_me",
                    "k_p8_2304_t2_me", "k_p8_2304_t3_me", "k_p8_2304_t4_me",
                )
            )
            self._has_v2_me = ("k_wmma_mxfp4_v2_me" in g.kernels) and ("k_wmma_mxfp4_v2" in g.kernels)
            self._has_comp_multi = ("k_comp_merge2_multi" in g.kernels)
            self._has_mqa_bf16 = all(k in g.kernels for k in ("k_wmma_mqa_bf16_32h", "k_f32_to_bf16_rn", "k_deq_fp4_512_bf16"))
            self.kvn_bf = _alloc((B + hp["window"], hd), np.uint16, MEM_CACHED)
            self.comp_bf = _alloc((B, hd), np.uint16, MEM_CACHED)
            self._comp_bf_key = None
            self.cm_k0_p = _alloc(B // 2 + 1, np.uint64, MEM_CACHED)
            self.cm_s0_p = _alloc(B // 2 + 1, np.uint64, MEM_CACHED)
            self.cm_ti   = _alloc(B // 2 + 1, np.uint32, MEM_CACHED)
            self._eng_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

            # Cache static prefill BF16/F32 weight copies on model so resizing PrefillRunner never re-copies them
            st_w = getattr(model, "_pf_static_w", None)
            if st_w is None:
                hc_attn_bf = []
                hc_ffn_bf = []
                for d in model.layers:
                    for key, dst_list in (("hc_attn_fn", hc_attn_bf), ("hc_ffn_fn", hc_ffn_bf)):
                        src = np.asarray(d[key], np.float32)
                        w_bf = g.alloc((src.shape[0], hc * dim), np.uint16, MEM_CACHED)
                        w_bf[:] = (src.view(np.uint32) >> 16).astype(np.uint16)
                        dst_list.append(w_bf)
                dsa_wproj_bf = {}
                inh_w = hp["index_n_heads"]
                for L_i, d_i in enumerate(model.layers):
                    if d_i["has_idx"]:
                        wp = g.alloc((inh_w, dim), np.uint16, MEM_CACHED)
                        wp[:] = d_i["idx_wproj"][:inh_w]
                        dsa_wproj_bf[L_i] = wp
                eng_qk_gpu = {}
                for L_i, d_i in enumerate(model.layers):
                    if d_i["has_engram"]:
                        qb = g.alloc((hc, dim), np.float32, MEM_CACHED)
                        qb[:] = d_i["eng_qk"]
                        eng_qk_gpu[L_i] = qb
                st_w = (hc_attn_bf, hc_ffn_bf, dsa_wproj_bf, eng_qk_gpu)
                model._pf_static_w = st_w
            self.hc_attn_bf, self.hc_ffn_bf, self.dsa_wproj_bf, self.eng_qk_gpu = st_w

            self.eng_ew_u8 = _alloc((B, 6144), np.uint8, MEM_CACHED)
            self.eng_es_u8 = _alloc((B, 192), np.uint8, MEM_CACHED)
            self.ao_bf = _alloc((U, lnh * hd), np.uint16, MEM_CACHED)
            self.eng_kv_full = _alloc((B, dim * (hc + 1)), np.float32, MEM_CACHED)
            self.eng_kv = self.eng_kv_full
            self.pk_pos_enc = _alloc(B, np.uint32, MEM_CACHED)
            self.pk_pos_dec = _alloc(B, np.uint32, MEM_CACHED)
            self.cap_h = [_alloc((hp["window"], dim), np.float32, MEM_CACHED) for _ in range(3)]
            self.cap_len = 0
            self.cap_pos0 = 0
            # DeepSeek Sparse Attention (DSA) prefill scratch (for Compressor ratio=2 + Indexer + 2-KV sparse attn!)
            self.dsa_ckv = _alloc((B, hd), np.float32, MEM_CACHED)
            self.dsa_csc = _alloc((B, hd), np.float32, MEM_CACHED)
            self.dsa_ik = _alloc((B, hp["index_head_dim"]), np.float32, MEM_CACHED)
            self.dsa_ikn = _alloc((B, hp["index_head_dim"]), np.float32, MEM_CACHED)
            self.dsa_iq = _alloc((U, hp["index_n_heads"], hp["index_head_dim"]), np.float32, MEM_CACHED)
            self.dsa_iw = _alloc((U, hp["index_n_heads"]), np.float32, MEM_CACHED)
            self.dsa_idx_stride = hp["window"] + hp["index_topk"] + 16
            self.dsa_idxs = _alloc((U, self.dsa_idx_stride), np.int32, MEM_CACHED)
            self.dsa_n_idxs = _alloc(U, np.uint32, MEM_CACHED)
            self.dsa_pos = _alloc(B, np.uint32, MEM_CACHED)
            self.dsa_ckv_fp4 = _alloc((B, 288), np.uint8, MEM_CACHED)
            self.dsa_ik_q = _alloc((B, 64), np.uint8, MEM_CACHED)
            self.dsa_ik_s = _alloc((B, 4), np.uint8, MEM_CACHED)
            self.dsa_isc_b = _alloc((64, B), np.float32, MEM_CACHED)
            self.dsa_bm_b = _alloc((64, (B + 7) // 8), np.float32, MEM_CACHED)
            self._dsa_ar = np.arange(B + hp["window"] + 16, dtype=np.int32)
        except Exception:
            self.close()
            raise

    def close(self):
        """Free all GPU scratch buffers owned by this PrefillRunner (SP dense weights stay cached on model)."""
        g = self.g
        try:
            g.finish()
        except Exception:
            pass
        pool = getattr(self, "_eng_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False)
            except Exception:
                pass
            self._eng_pool = None
        if self.w_bf is not None:
            g.free(self.w_bf)
            self.w_bf = None
        for arr in self._sp_bufs:
            g.free(arr)
        self._sp_bufs.clear()
        self._sp_ready = False
        self._sp_max_loc = 0
        for arr in self._base_bufs:
            g.free(arr)
        self._base_bufs.clear()

    def _exchange_fast(self, tx_mv, rx_mv, tag):
        lnk = self.m.link
        if getattr(lnk, "_is_tbstream", False):
            lnk.exchange_raw(tx_mv, rx_mv)
        else:
            lnk.exchange_bytes(tx_mv, rx_mv, tag=tag)

    def _run_moe_local(self, L, le, lt, lw, M_out, xn_buf, out_buf, lim_bits, T, sub_S=None, finish_out=False):
        """Hit-First Split-Launch + Multi-Expert (_me) MoE for Prefill (100% bit-exact reduction order!).
        Overlaps ALL NVMe cold expert reads behind GPU hit-expert compute, and batches cnt=1..64 via _me kernels."""
        m = self.m; g = self.g; hp = m.hp
        dim, inter = hp["dim"], hp["moe_inter"]
        n_all = len(lt)
        if n_all == 0:
            return
        t0 = time.perf_counter()
        # Grow TE scratch safely if an unbalanced layer ever exceeds 72% of B*n_act on world=2
        if n_all > self._max_te:
            g.finish()
            new_te = n_all + 256
            for nm in ("e_x_bf", "e_h1", "e_h3", "e_ha", "e_ha_bf", "e_out", "g_idx"):
                old = getattr(self, nm)
                if old in self._base_bufs: self._base_bufs.remove(old)
                g.free(old)
            def _ra(sh, dt):
                a = g.alloc(sh, dt, MEM_CACHED); self._base_bufs.append(a); return a
            self.e_x_bf = _ra((new_te, dim), np.uint16)
            self.e_h1 = _ra((new_te, inter), np.float32)
            self.e_h3 = _ra((new_te, inter), np.float32)
            self.e_ha = _ra((new_te, inter), np.float32)
            self.e_ha_bf = _ra((new_te, inter), np.uint16)
            self.e_out = _ra((new_te, dim), np.float32)
            self.g_idx = _ra(new_te + 64, np.int32)
            self._max_te = new_te

        order = np.argsort(le, kind="stable")
        le, lt, lw = le[order], lt[order], lw[order]
        uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
        ue_list = uniq_e.tolist(); st_list = starts.tolist(); ct_list = counts.tolist()

        # Partition experts into [HITS | MISSES] BEFORE fetching so hit rows are contiguous [0..n_hit_rows)
        # and miss rows are contiguous [n_hit_rows..n_all), enabling 1-shot SwiGLU/BF16 per wave!
        exp_cache = m.exp_cache
        hit_i = [i for i, e in enumerate(ue_list) if (L, e) in exp_cache]
        miss_i = [i for i, e in enumerate(ue_list) if (L, e) not in exp_cache]
        if hit_i and miss_i:
            perm_e = hit_i + miss_i
            new_ue = [ue_list[i] for i in perm_e]
            new_ct = [ct_list[i] for i in perm_e]
            row_slices = [np.arange(st_list[i], st_list[i] + ct_list[i], dtype=np.int32) for i in perm_e]
            row_perm = np.concatenate(row_slices)
            le = le[row_perm]; lt = lt[row_perm]; lw = lw[row_perm]
            new_st = []; acc = 0
            for c in new_ct:
                new_st.append(acc); acc += c
            ue_list, st_list, ct_list = new_ue, new_st, new_ct
            n_hit_e = len(hit_i)
            n_hit_rows = new_st[n_hit_e]
        elif hit_i:
            n_hit_e = len(ue_list); n_hit_rows = n_all
        else:
            n_hit_e = 0; n_hit_rows = 0

        # Begin parallel NVMe reads IMMEDIATELY for any misses (overlaps behind GPU hit MoE!)
        slots_all, ready_all, wait_state = m._fetch_experts_begin(L, ue_list, is_prefill=True, counts=ct_list)
        # If an in-flight prefetch wasn't ready yet inside hit_i (rare), fall back cleanly to synchronous wait
        if wait_state is not None and n_hit_e > 0 and not all(ready_all[:n_hit_e]):
            tr0 = time.perf_counter()
            m._fetch_experts_wait(wait_state)
            dt_rd = time.perf_counter() - tr0
            T["read"] += dt_rd
            if sub_S is not None: sub_S["e_mrd"] += dt_rd
            wait_state = None
            n_hit_e = len(ue_list); n_hit_rows = n_all

        # Build exact ascending-eid reduction map (np.lexsort((le, lt)) guarantees 100% bit-exact sum order!)
        self.g_idx[:n_all] = lt
        ord_t = np.lexsort((le, lt))
        lt_s = lt[ord_t]
        t_cnt = np.bincount(lt_s, minlength=M_out).astype(np.uint32)
        t_cnt_i = t_cnt.astype(np.int64)
        pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
        t_map = np.zeros((M_out, 8), dtype=np.uint32)
        t_w = np.zeros((M_out, 8), dtype=np.float32)
        t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32)
        t_w[lt_s, pos_in_tok] = lw[ord_t]
        self.tok_cnt[:M_out] = t_cnt; self.tok_map[:M_out] = t_map; self.tok_w[:M_out] = t_w
        lt_list = lt.tolist()
        if sub_S is not None:
            sub_S["e_mpk"] += time.perf_counter() - t0
        tg0 = time.perf_counter()

        ex_b = self.e_x_bf.ctypes.data; e1_b = self.e_h1.ctypes.data; e3_b = self.e_h3.ctypes.data
        hab_b = self.e_ha_bf.ctypes.data; haf_b = self.e_ha.ctypes.data; eo_b = self.e_out.ctypes.data
        xn_b = xn_buf.ctypes.data
        use_me = self._has_me

        # Gather BF16 inputs ONCE for all rows if any expert uses WMMA (cnt >= 5)
        any_wmma_all = any(c >= 5 for c in ct_list)
        if any_wmma_all:
            g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [xn_buf, self.g_idx, self.e_x_bf, dim])
            g.barrier()

        def _launch_wave(e0, e1, r0, r1, b1, bw, bp1, bpt1, bp2, bpt2):
            n_rows = r1 - r0
            if n_rows <= 0:
                return b1, bw, bp1, bpt1, bp2, bpt2
            if not use_me:
                for i in range(e0, e1):
                    sl = slots_all[i]; s0 = st_list[i]; cnt = ct_list[i]
                    if cnt >= 65:
                        gy = (cnt + 127) // 128
                        x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                        g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                    elif cnt >= 33:
                        x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((inter + 63) // 64, 1, 1), (128, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((inter + 63) // 64, 1, 1), (128, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                    elif cnt >= 5:
                        x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                        g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, 1, 1), (256, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, 1, 1), (256, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                    else:
                        t_c = lt_list[s0:s0 + cnt]
                        g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl[0], sl[1], xn_b, e1_b + s0 * inter * 4, dim, inter, inter] + t_c)
                        g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1), [sl[2], sl[3], xn_b, e3_b + s0 * inter * 4, dim, inter, inter] + t_c)
                g.barrier()
                g.launch("k_swiglu", ((n_rows * inter + 255) // 256, 1, 1), (256, 1, 1),
                         [e1_b + r0 * inter * 4, e3_b + r0 * inter * 4, haf_b + r0 * inter * 4, n_rows * inter, lim_bits, _fbits(1.0)])
                g.barrier()
                g.launch("k_f32_to_bf16", ((n_rows * inter + 511) // 512, 1, 1), (256, 1, 1),
                         [haf_b + r0 * inter * 4, hab_b + r0 * inter * 2, n_rows * inter])
                g.barrier()
                for i in range(e0, e1):
                    sl = slots_all[i]; s0 = st_list[i]; cnt = ct_list[i]
                    if cnt >= 65:
                        gy = (cnt + 127) // 128
                        g.launch("k_wmma_mxfp4_gemm_128", ((dim + 127) // 128, gy, 1), (256, 1, 1), [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    elif cnt >= 33:
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((dim + 63) // 64, 1, 1), (128, 1, 1), [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    elif cnt >= 5:
                        g.launch("k_wmma_mxfp4_v2", ((dim + 127) // 128, 1, 1), (256, 1, 1), [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    else:
                        g.launch(f"k_p8_2304_t{cnt}", ((dim + 31) // 32, 1, 1), (128, 1, 1), [sl[4], sl[5], haf_b + s0 * inter * 4, eo_b + s0 * dim * 4, inter, dim, dim] + list(range(cnt)))
                g.barrier()
                return b1, bw, bp1, bpt1, bp2, bpt2

            # Multi-expert batched path (measured optimal split on gfx1151:
            # cnt==1 -> w1w3_me/w2_me; cnt==2..4 -> p8_me; cnt==5..16 -> v3_me; cnt==17..64 -> v2_me; cnt>=65 -> v2!)
            n1 = 0; nw_s = []; nw_m = []; big_e = []
            p8_g = {2: [], 3: [], 4: []}
            for i in range(e0, e1):
                sl = slots_all[i]; s0 = st_list[i]; cnt = ct_list[i]
                if cnt == 1:
                    k1 = b1 + n1; k13 = 2 * k1
                    xp = xn_b + lt_list[s0] * dim * 4
                    self.me_w13[k13] = sl[6]; self.me_s13[k13] = sl[7]; self.me_x13[k13] = xp; self.me_y13[k13] = e1_b + s0 * inter * 4
                    self.me_w13[k13 + 1] = sl[8]; self.me_s13[k13 + 1] = sl[9]; self.me_x13[k13 + 1] = xp; self.me_y13[k13 + 1] = e3_b + s0 * inter * 4
                    self.me_w2[k1] = sl[10]; self.me_s2[k1] = sl[11]; self.me_x2[k1] = haf_b + s0 * inter * 4; self.me_y2[k1] = eo_b + s0 * dim * 4
                    n1 += 1
                elif cnt <= 4:
                    p8_g[cnt].append((sl, s0, lt_list[s0:s0 + cnt]))
                elif cnt <= 16:
                    nw_s.append((sl, s0, cnt))
                elif cnt <= 64:
                    nw_m.append((sl, s0, cnt))
                else:
                    big_e.append((sl, s0, cnt))

            # Pack contiguous WMMA-ME tables: [v3_me (cnt 5..16) | v2_me (cnt 17..64)]
            nw_v3 = len(nw_s); nw_v2 = len(nw_m); nw = nw_v3 + nw_v2
            kw_cur = bw
            for sl, s0, cnt in nw_s + nw_m:
                kw1 = 2 * kw_cur
                xp = ex_b + s0 * dim * 2
                self.wm_a1[kw1] = xp; self.wm_w1[kw1] = sl[6]; self.wm_s1[kw1] = sl[7]; self.wm_c1[kw1] = e1_b + s0 * inter * 4; self.wm_m1[kw1] = cnt
                self.wm_a1[kw1 + 1] = xp; self.wm_w1[kw1 + 1] = sl[8]; self.wm_s1[kw1 + 1] = sl[9]; self.wm_c1[kw1 + 1] = e3_b + s0 * inter * 4; self.wm_m1[kw1 + 1] = cnt
                self.wm_a2[kw_cur] = hab_b + s0 * inter * 2; self.wm_w2[kw_cur] = sl[10]; self.wm_s2[kw_cur] = sl[11]; self.wm_c2[kw_cur] = eo_b + s0 * dim * 4; self.wm_m2[kw_cur] = cnt
                kw_cur += 1

            # Pack p8_t{2,3,4}_me tables
            p8_runs = []
            o1, ot1, o2, ot2 = bp1, bpt1, bp2, bpt2
            for cnt_r in (2, 3, 4):
                grp = p8_g[cnt_r]
                if not grp: continue
                r_o1, r_ot1, r_o2, r_ot2 = o1, ot1, o2, ot2
                for sl, s0, t_c in grp:
                    self.p8_w1[o1] = sl[6]; self.p8_s1[o1] = sl[7]; self.p8_x1[o1] = xn_b; self.p8_y1[o1] = e1_b + s0 * inter * 4
                    self.p8_w1[o1 + 1] = sl[8]; self.p8_s1[o1 + 1] = sl[9]; self.p8_x1[o1 + 1] = xn_b; self.p8_y1[o1 + 1] = e3_b + s0 * inter * 4
                    for j, tv in enumerate(t_c):
                        self.p8_t1[ot1 + j] = tv
                        self.p8_t1[ot1 + cnt_r + j] = tv
                    o1 += 2; ot1 += 2 * cnt_r
                    self.p8_w2[o2] = sl[10]; self.p8_s2[o2] = sl[11]; self.p8_x2[o2] = haf_b + s0 * inter * 4; self.p8_y2[o2] = eo_b + s0 * dim * 4
                    for j in range(cnt_r):
                        self.p8_t2[ot2 + j] = j
                    o2 += 1; ot2 += cnt_r
                p8_runs.append((cnt_r, r_o1, 2 * len(grp), r_ot1, r_o2, len(grp), r_ot2))

            # Wave A: w1 & w3
            if n1:
                i1 = 2 * b1
                g.launch("k_mxfp4_w1w3_me", ((inter + 3) // 4, 2 * n1, 1), (128, 1, 1),
                         [self.me_w13[i1:], self.me_s13[i1:], self.me_x13[i1:], self.me_y13[i1:], inter, dim])
            if nw_v3:
                iw = 2 * bw
                g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw_v3), (128, 1, 1),
                         [self.wm_a1[iw:], self.wm_w1[iw:], self.wm_s1[iw:], self.wm_c1[iw:], self.wm_m1[iw:], inter, dim])
            if nw_v2:
                iw = 2 * (bw + nw_v3)
                if self._has_v2_me:
                    g.launch("k_wmma_mxfp4_v2_me", ((inter + 127) // 128, 1, 2 * nw_v2), (256, 1, 1),
                             [self.wm_a1[iw:], self.wm_w1[iw:], self.wm_s1[iw:], self.wm_c1[iw:], self.wm_m1[iw:], inter, dim])
                else:
                    g.launch("k_wmma_mxfp4_v3_me", ((inter + 63) // 64, 1, 2 * nw_v2), (128, 1, 1),
                             [self.wm_a1[iw:], self.wm_w1[iw:], self.wm_s1[iw:], self.wm_c1[iw:], self.wm_m1[iw:], inter, dim])
            for cnt_r, r_o1, rn1c, r_ot1, _ro2, _rn2c, _rot2 in p8_runs:
                g.launch(f"k_p8_5120_t{cnt_r}_me", ((inter + 31) // 32, rn1c, 1), (128, 1, 1),
                         [self.p8_w1[r_o1:], self.p8_s1[r_o1:], self.p8_x1[r_o1:], self.p8_y1[r_o1:], self.p8_t1[r_ot1:], dim, inter, inter])
            for sl, s0, cnt in big_e:
                x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                if self._has_v2_me:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                    g.launch("k_wmma_mxfp4_v2", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                else:
                    gy = (cnt + 127) // 128
                    g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                    g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
            g.barrier()

            # Wave B: SwiGLU (+ BF16 convert only if any WMMA expert in this wave)
            g.launch("k_swiglu", ((n_rows * inter + 255) // 256, 1, 1), (256, 1, 1),
                     [e1_b + r0 * inter * 4, e3_b + r0 * inter * 4, haf_b + r0 * inter * 4, n_rows * inter, lim_bits, _fbits(1.0)])
            g.barrier()
            if nw or big_e:
                g.launch("k_f32_to_bf16", ((n_rows * inter + 511) // 512, 1, 1), (256, 1, 1),
                         [haf_b + r0 * inter * 4, hab_b + r0 * inter * 2, n_rows * inter])
                g.barrier()

            # Wave C: w2
            if n1:
                g.launch("k_mxfp4_w2_me", ((dim + 7) // 8, n1, 1), (128, 1, 1),
                         [self.me_w2[b1:], self.me_s2[b1:], self.me_x2[b1:], self.me_y2[b1:], dim, inter])
            if nw_v3:
                g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw_v3), (128, 1, 1),
                         [self.wm_a2[bw:], self.wm_w2[bw:], self.wm_s2[bw:], self.wm_c2[bw:], self.wm_m2[bw:], dim, inter])
            if nw_v2:
                bw2 = bw + nw_v3
                if self._has_v2_me:
                    g.launch("k_wmma_mxfp4_v2_me", ((dim + 127) // 128, 1, nw_v2), (256, 1, 1),
                             [self.wm_a2[bw2:], self.wm_w2[bw2:], self.wm_s2[bw2:], self.wm_c2[bw2:], self.wm_m2[bw2:], dim, inter])
                else:
                    g.launch("k_wmma_mxfp4_v3_me", ((dim + 63) // 64, 1, nw_v2), (128, 1, 1),
                             [self.wm_a2[bw2:], self.wm_w2[bw2:], self.wm_s2[bw2:], self.wm_c2[bw2:], self.wm_m2[bw2:], dim, inter])
            for cnt_r, _ro1, _rn1c, _rot1, r_o2, rn2c, r_ot2 in p8_runs:
                g.launch(f"k_p8_2304_t{cnt_r}_me", ((dim + 31) // 32, rn2c, 1), (128, 1, 1),
                         [self.p8_w2[r_o2:], self.p8_s2[r_o2:], self.p8_x2[r_o2:], self.p8_y2[r_o2:], self.p8_t2[r_ot2:], inter, dim, dim])
            for sl, s0, cnt in big_e:
                if self._has_v2_me:
                    gy = (cnt + 63) // 64
                    g.launch("k_wmma_mxfp4_v2", ((dim + 127) // 128, gy, 1), (256, 1, 1),
                             [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                else:
                    gy = (cnt + 127) // 128
                    g.launch("k_wmma_mxfp4_gemm_128", ((dim + 127) // 128, gy, 1), (256, 1, 1),
                             [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
            g.barrier()
            return b1 + n1, bw + nw, o1, ot1, o2, ot2

        # Launch Wave 1 (ALL HIT EXPERTS) and kick GPU immediately so NVMe reads overlap behind GPU compute!
        b1, bw, bp1, bpt1, bp2, bpt2 = 0, 0, 0, 0, 0, 0
        if n_hit_rows > 0:
            b1, bw, bp1, bpt1, bp2, bpt2 = _launch_wave(0, n_hit_e, 0, n_hit_rows, b1, bw, bp1, bpt1, bp2, bpt2)
            if wait_state is not None:
                g._kick()

        # Reap NVMe cold reads (hidden behind GPU Wave 1 hits!)
        dt_rd_w = 0.0
        if wait_state is not None:
            tr0 = time.perf_counter()
            m._fetch_experts_wait(wait_state)
            dt_rd_w = time.perf_counter() - tr0
            T["read"] += dt_rd_w
            if sub_S is not None: sub_S["e_mrd"] += dt_rd_w

        # Launch Wave 2 (ONLY MISS EXPERTS, rows [n_hit_rows..n_all))
        if n_hit_rows < n_all:
            _launch_wave(n_hit_e, len(ue_list), n_hit_rows, n_all, b1, bw, bp1, bpt1, bp2, bpt2)

        # Single weighted token reduction (100% bit-exact ascending eid order!)
        g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, M_out, 1), (256, 1, 1),
                 [out_buf, self.e_out, self.tok_map, self.tok_w, self.tok_cnt, dim])
        if finish_out:
            g.finish()
        else:
            g.barrier()
        t_end = time.perf_counter()
        if sub_S is not None:
            sub_S["e_mgpu"] += (t_end - tg0) - dt_rd_w
        T["moe"] += (t_end - t0) - dt_rd_w

    def _wmma_fp8(self, wb_tup, x_f32, y_f32, M_pad, convert_x=True):
        w, N, K = wb_tup
        g = self.g
        if convert_x:
            g.launch("k_f32_to_bf16", ((M_pad * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.x_bf, M_pad * K])
            g.barrier()
        if (M_pad % 128 == 0) and (N % 128 == 0):
            g.launch("k_wmma_fp8_gemm", (N // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w, y_f32, M_pad, N, K])
        elif M_pad <= 128 and (N % 64 == 0) and N <= 5120:
            g.launch("k_wmma_fp8_gemm_64", ((N + 63) // 64, (M_pad + 63) // 64, 1), (128, 1, 1), [self.x_bf, w, y_f32, M_pad, N, K])
        else:
            g.launch("k_wmma_fp8_v2", ((N + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.x_bf, w, y_f32, M_pad, N, K])
        g.barrier()

    def _wmma_bf16(self, w_bf16, N, K, x_f32, y_f32, M_pad):
        g = self.g
        g.launch("k_f32_to_bf16", ((M_pad * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.x_bf, M_pad * K])
        g.barrier()
        g.launch("k_wmma_bf16_gemm", ((N + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w_bf16, y_f32, M_pad, N, K])
        g.barrier()

    def _wmma_mxfp4(self, w_u8, s_u8, N, K, x_f32, y_f32, M_pad):
        g = self.g
        if self.w_bf is None or self.w_bf.size < N * K:
            if self.w_bf is not None:
                g.finish()
                g.free(self.w_bf)
            self.w_bf = g.alloc(N * K + 128 * K, np.uint16, MEM_CACHED)
        g.launch("k_f32_to_bf16", ((M_pad * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.x_bf, M_pad * K])
        g.launch("k_mxfp4_to_bf16", (N, 1, 1), (128, 1, 1), [w_u8, s_u8, self.w_bf, K])
        g.barrier()
        g.launch("k_wmma_bf16_gemm", ((N + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, self.w_bf, y_f32, M_pad, N, K])
        g.barrier()

    def _gpu_bf16_allreduce(self, f32_buf, M, dim, tag):
        """100% GPU-converted BF16 allreduce over dual-cable Thunderbolt (ZERO CPU conversion!)."""
        m = self.m
        if m.world == 1:
            return
        g = self.g
        n = M * dim
        g.launch("k_f32_to_bf16", ((n + 511) // 512, 1, 1), (256, 1, 1), [f32_buf, self.tx_bf16, n])
        g.finish()
        nbytes = n * 2
        tx_mv = memoryview(self.tx_bf16).cast("B")[:nbytes]
        rx_mv = memoryview(self.rx_bf16).cast("B")[:nbytes]
        self._exchange_fast(tx_mv, rx_mv, tag=tag)
        # Deterministic rank0 + rank1 order on GPU!
        a, b = (self.tx_bf16, self.rx_bf16) if m.rank == 0 else (self.rx_bf16, self.tx_bf16)
        g.launch("k_bf16_add_f32", ((n + 511) // 512, 1, 1), (256, 1, 1), [a, b, f32_buf, n])
        g.barrier()

    def _gpu_hc_mix(self, h_buf, hc_bf, sc_buf, base_buf, pre_in, pre_out, x_out, M, M_pad):
        g = self.g
        hp = self.m.hp
        dim, hc = hp["dim"], hp["hc"]
        hc_dim = hc * dim
        self._wmma_bf16(hc_bf, hc_bf.shape[0], hc_dim, h_buf, self.mix24, M_pad)
        g.launch("k_vec_ss_batch", (M, 1, 1), (256, 1, 1), [h_buf, self.rsq_b, hc_dim, _fbits(hp["norm_eps"])])
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, M, 1), (256, 1, 1), [h_buf, pre_in, x_out, dim])
        g.barrier()
        g.launch("k_hc_sinkhorn_batch", (M, 1, 1), (32, 1, 1),
                 [self.mix24, self.rsq_b, sc_buf, base_buf, pre_out, self.post_b, self.comb_b, _fbits(hp["hc_eps"])])
        g.barrier()



    def _prefill_compress_r2(self, L, d, xn_f32, M_loc, M_pad, pos_start, M_full, M0, M1, is_sp):
        """Run official DeepSeek-V4.1 Compressor(ratio=2) softmax-gated pair pooling + Indexer K for Encoder L in (2,8,14)!"""
        self._comp_bf_key = None
        m = self.m; g = self.g; hp = m.hp
        dim, hd, ihd = hp["dim"], hp["head_dim"], hp["index_head_dim"]
        eps_bits = _fbits(hp["norm_eps"])
        m.ensure_kv_capacity(M_full)
        # 1. Project comp_wkv & comp_wgate for local M_loc tokens
        self._wmma_bf16(d["comp_wkv"], hd, dim, xn_f32, self.dsa_ckv, M_pad)
        self._wmma_bf16(d["comp_wgate"], hd, dim, xn_f32, self.dsa_csc, M_pad)
        n_pairs = M_loc // 2
        if n_pairs == 0:
            g.finish()
            if (M_loc & 1) == 1 and (not is_sp or m.world == 1):
                d["comp_kv_st"][0] = self.dsa_ckv[M_loc - 1]
                d["comp_sc_st"][0] = self.dsa_csc[M_loc - 1]
            return
        # Softmax-weighted pair pooling (100% GPU k_comp_merge2_multi -> ZERO g.finish() + CPU exp roundtrip!)
        if self._has_comp_multi:
            row_b = hd * 4
            ev = np.arange(n_pairs, dtype=np.uint64) * (2 * row_b)
            self.cm_k0_p[:n_pairs] = self.dsa_ckv.ctypes.data + ev
            self.cm_s0_p[:n_pairs] = self.dsa_csc.ctypes.data + ev
            self.cm_ti[:n_pairs] = np.arange(1, 2 * n_pairs, 2, dtype=np.uint32)
            g.launch("k_comp_merge2_multi", ((hd + 255) // 256, n_pairs, 1), (256, 1, 1),
                     [self.cm_k0_p, self.cm_s0_p, self.dsa_ckv, self.dsa_csc, self.cm_ti, self.kv_f32, hd])
            g.barrier()
        else:
            g.finish()
            kv2 = self.dsa_ckv[:n_pairs * 2].reshape(n_pairs, 2, hd)
            sc2 = self.dsa_csc[:n_pairs * 2].reshape(n_pairs, 2, hd)
            mx = np.maximum(sc2[:, 0, :], sc2[:, 1, :])
            e0 = np.exp(sc2[:, 0, :] - mx); e1 = np.exp(sc2[:, 1, :] - mx)
            inv = 1.0 / (e0 + e1)
            pooled = (kv2[:, 0, :] * (e0 * inv) + kv2[:, 1, :] * (e1 * inv)).astype(np.float32)
            self.kv_f32[:n_pairs] = pooled
        # RMSNorm -> idx_wk -> idx_knorm -> RoPE(compress_rope_theta at pos = (pos_start//2 + j)*2!)
        g.launch("k_rmsnorm", (n_pairs, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits])
        g.barrier()
        np_pad = ((n_pairs + 127) // 128) * 128
        if np_pad > n_pairs:
            g.launch("k_zero_f32", (((np_pad - n_pairs) * hd + 1023) // 1024, 1, 1), (256, 1, 1), [self.kvn_f32[n_pairs:], (np_pad - n_pairs) * hd])
            g.barrier()
        self._wmma_bf16(d["idx_wk"], ihd, hd, self.kvn_f32, self.dsa_ik, np_pad)
        ik_out = self.dsa_ikn
        g.launch("k_rmsnorm", (n_pairs, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], ik_out, ihd, eps_bits])
        g.barrier()
        # RoPE at positions (pos_start + 2*j) -> apply per pair via k_rope_multi with even positions!
        self.dsa_pos[:n_pairs] = np.arange(pos_start, pos_start + n_pairs * 2, 2, dtype=np.uint32)
        pos_g = self.dsa_pos
        g.launch("k_rope_multi", (1, n_pairs, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], pos_g, 0])
        g.launch("k_rope_multi", (1, n_pairs, 1), (32, 1, 1), [ik_out, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], pos_g, 0])
        g.barrier()
        if not is_sp or m.world == 1:
            g.launch("k_quant_fp4_512", (n_pairs, 1, 1), (128, 1, 1), [self.kvn_f32, d["comp_kv_cache"], 0])
            g.launch("k_quant_mxfp4_128", (n_pairs, 1, 1), (32, 1, 1), [ik_out, d["idx_k_cache"], d["idx_ks_cache"], 0])
            g.finish()
            if (M_loc & 1) == 1:
                d["comp_kv_st"][0] = self.dsa_ckv[M_loc - 1]
                d["comp_sc_st"][0] = self.dsa_csc[M_loc - 1]
        else:
            g.launch("k_quant_fp4_512", (n_pairs, 1, 1), (128, 1, 1), [self.kvn_f32, self.dsa_ckv_fp4, 0])
            g.launch("k_quant_mxfp4_128", (n_pairs, 1, 1), (32, 1, 1), [ik_out, self.dsa_ik_q, self.dsa_ik_s, 0])
            g.finish()
            np0, np1 = M0 // 2, M1 // 2
            np_max = max(np0, np1)
            c_tx = np.zeros((np_max, 356), dtype=np.uint8)
            c_tx[:n_pairs, :288] = self.dsa_ckv_fp4[:n_pairs]
            c_tx[:n_pairs, 288:352] = self.dsa_ik_q[:n_pairs]
            c_tx[:n_pairs, 352:356] = self.dsa_ik_s[:n_pairs]
            c_rx = np.empty_like(c_tx)
            self._exchange_fast(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=830 + L)
            if m.rank == 0:
                d["comp_kv_cache"][:np0] = c_tx[:np0, :288]; d["comp_kv_cache"][np0:np0 + np1] = c_rx[:np1, :288]
                d["idx_k_cache"][:np0] = c_tx[:np0, 288:352]; d["idx_k_cache"][np0:np0 + np1] = c_rx[:np1, 288:352]
                d["idx_ks_cache"][:np0] = c_tx[:np0, 352:356]; d["idx_ks_cache"][np0:np0 + np1] = c_rx[:np1, 352:356]
            else:
                d["comp_kv_cache"][:np0] = c_rx[:np0, :288]; d["comp_kv_cache"][np0:np0 + np1] = c_tx[:np1, :288]
                d["idx_k_cache"][:np0] = c_rx[:np0, 288:352]; d["idx_k_cache"][np0:np0 + np1] = c_tx[:np1, 288:352]
                d["idx_ks_cache"][:np0] = c_rx[:np0, 352:356]; d["idx_ks_cache"][np0:np0 + np1] = c_tx[:np1, 352:356]
            if (M_full & 1) == 1:
                st_tx = np.zeros(2 * hd, dtype=np.float32)
                if m.rank == 1:
                    st_tx[:hd] = self.dsa_ckv[M_loc - 1]; st_tx[hd:] = self.dsa_csc[M_loc - 1]
                st_rx = np.empty_like(st_tx)
                m.link.exchange_bytes(memoryview(st_tx).cast("B"), memoryview(st_rx).cast("B"), tag=860 + L)
                st_src = st_rx if m.rank == 0 else st_tx
                d["comp_kv_st"][0] = st_src[:hd]; d["comp_sc_st"][0] = st_src[hd:]

    def _prefill_dsa_attn(self, L, d, q_buf, kv_win_buf, kv_off, sink_buf, ao_buf, x_u, qrn_u, um, pos_u, nh_cur,
                          shared_comp_kv, shared_idx_k, shared_idx_ks, shared_cand_list, shared_topk_list, need_sync=True, reuse_idxs=False):
        """Official DeepSeek Sparse Attention (DSA) for prefill (WMMA MQA 2-KV + 64-batched WMMA MXFP4 Indexer!)."""
        m = self.m; g = self.g; hp = m.hp
        dim, hd, ihd, inh = hp["dim"], hp["head_dim"], hp["index_head_dim"], hp["index_n_heads"]
        win = hp["window"]; ratio = d["ratio"]; attn_scale = _fbits(hd ** -0.5)
        tk_max = hp["index_topk"]; bs = hp["cand_block_size"]; tb_max = hp["cand_topk_blocks"]

        if d["has_idx"] and shared_idx_k is not None:
            upad = ((um + 127) // 128) * 128
            max_cl = (pos_u + um) // ratio
            need_idx = (max_cl > tk_max) or (L == hp["cand_src"] and (max_cl + bs - 1) // bs > tb_max)
            if need_idx:
                self._wmma_fp8(d["idx_wq_b"], qrn_u, self.dsa_iq[:upad].reshape(upad, inh * ihd), upad)
                self._wmma_bf16(self.dsa_wproj_bf[L], inh, dim, x_u, self.dsa_iw, upad)
                g.barrier()
                g.launch("k_rope_batch", (inh, um, 1), (32, 1, 1), [self.dsa_iq, m.rope_cmp[0], m.rope_cmp[1], inh, ihd, hp["rope_dim"], pos_u, 0])
                g.barrier()

            idx_todo = []
            ar_w = self._dsa_ar
            for ti in range(um):
                p_i = pos_u + ti
                comp_len = (p_i + 1) // ratio
                if comp_len == 0:
                    shared_topk_list[ti] = np.empty(0, np.int32)
                elif comp_len <= tk_max and (L != hp["cand_src"] or (comp_len + bs - 1) // bs <= tb_max):
                    shared_topk_list[ti] = ar_w[win:win + comp_len]
                    if L == hp["cand_src"]:
                        shared_cand_list[ti] = None
                else:
                    idx_todo.append((ti, comp_len))

            if idx_todo:
                sc_b = _fbits((ihd ** -0.5) * (inh ** -0.5))
                if L <= hp["cand_src"] and max_cl <= self.batch_size:
                    for c0 in range(0, len(idx_todo), 64):
                        ch = idx_todo[c0:c0 + 64]
                        for bi, (ti, cl) in enumerate(ch):
                            g.launch("k_indexer_score_fp4", ((cl + 127) // 128, 1, 1), (256, 1, 1),
                                     [self.dsa_iq[ti], self.dsa_iw[ti], shared_idx_k, shared_idx_ks, self.dsa_isc_b[bi], self.dsa_bm_b[bi], cl, sc_b])
                        g.finish()
                        for bi, (ti, cl) in enumerate(ch):
                            isc = self.dsa_isc_b[bi, :cl]
                            if L == hp["cand_src"]:
                                nb = (cl + bs - 1) // bs
                                tb = min(tb_max, nb)
                                if tb < nb:
                                    bm = self.dsa_bm_b[bi, :nb]; lb = float(bm[nb - 1]); bm[nb - 1] = np.inf
                                    bidx = np.sort(np.argpartition(-bm, tb - 1)[:tb]); bm[nb - 1] = lb
                                    cids = (bidx[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                                    shared_cand_list[ti] = cids[cids < cl]
                                else:
                                    shared_cand_list[ti] = None
                            tk = min(tk_max, cl)
                            sel = np.sort(np.argpartition(-isc, tk - 1)[:tk]).astype(np.int32) if tk < cl else ar_w[:cl]
                            shared_topk_list[ti] = sel + win
                else:
                    for ti, cl in idx_todo:
                        sel, shared_cand_list[ti] = m.gpu_indexer_topk(
                            L, self.dsa_iq[ti], self.dsa_iw[ti], shared_idx_k, shared_idx_ks, cl, shared_cand_list[ti], split_dist=False
                        )
                        shared_topk_list[ti] = sel + win

        split_at = kv_off + um
        if not (reuse_idxs and not d["has_idx"]):
            delta_s = split_at - win
            ar = self._dsa_ar
            idxs_np = self.dsa_idxs[:um]
            nidxs_np = self.dsa_n_idxs[:um]
            if kv_off >= win:
                lo_all = np.arange(kv_off + 1 - win, kv_off + um + 1 - win, dtype=np.int32)
                idxs_np[:, :win] = lo_all[:, None] + ar[None, :win]
                for ti in range(um):
                    tk = shared_topk_list[ti]; ntk = len(tk)
                    if ntk > 0: idxs_np[ti, win:win + ntk] = tk + delta_s
                    nidxs_np[ti] = win + ntk
            else:
                for ti in range(um):
                    hi_w = kv_off + ti + 1
                    lo_w = 0 if hi_w <= win else hi_w - win
                    nw = hi_w - lo_w
                    idxs_np[ti, :nw] = ar[lo_w:hi_w]
                    tk = shared_topk_list[ti]; ntk = len(tk)
                    if ntk > 0: idxs_np[ti, nw:nw + ntk] = tk + delta_s
                    nidxs_np[ti] = nw + ntk

        if self._has_mqa_bf16 and (nh_cur % 32 == 0) and split_at <= self.kvn_bf.shape[0]:
            n_cmp = min(self.comp_bf.shape[0], (pos_u + um) // ratio) if ratio > 0 else 0
            g.launch("k_f32_to_bf16_rn", ((split_at * hd + 511) // 512, 1, 1), (256, 1, 1),
                     [kv_win_buf, self.kvn_bf, split_at * hd])
            if n_cmp > 0:
                c_tag = (id(shared_comp_kv), n_cmp)
                if self._comp_bf_key != c_tag:
                    g.launch("k_deq_fp4_512_bf16", (n_cmp, 1, 1), (32, 1, 1), [shared_comp_kv, self.comp_bf])
                    self._comp_bf_key = c_tag
            g.barrier()
            g.launch("k_wmma_mqa_bf16_32h", (nh_cur // 32, um, 1), (256, 1, 1),
                     [q_buf, self.kvn_bf, self.comp_bf, sink_buf, self.dsa_idxs, self.dsa_n_idxs, ao_buf,
                      nh_cur, self.dsa_idx_stride, split_at, attn_scale])
        else:
            g.launch("k_wmma_mqa_2kv_batch", (nh_cur // 16, um, 1), (128, 1, 1),
                     [q_buf, kv_win_buf, shared_comp_kv, sink_buf, self.dsa_idxs, self.dsa_n_idxs, ao_buf, nh_cur, self.dsa_idx_stride, split_at, attn_scale])
        if need_sync:
            g.finish()
        else:
            g.barrier()

    def _ensure_sp_encoder(self, max_m_loc):
        """Lazily load full dense Encoder weights (layers 0..19, ~1.69 GB/box) for Sequence-Parallel 2-machine prefill."""
        if getattr(self, "_sp_ready", False) and self._sp_max_loc >= max_m_loc:
            return
        m = self.m; g = self.g; hp = m.hp
        dim, hd, hc, nh, og, ol = hp["dim"], hp["head_dim"], hp["hc"], hp["n_heads"], hp["o_groups"], hp["o_lora"]
        inter = hp["moe_inter"]
        enc_layers = hp["n_layers"] // 2
        if not getattr(m, "_sp_weights", None):
            t0 = time.monotonic()
            spw = []
            for L in range(enc_layers):
                lp = f"layers.{L}"
                w = {
                    "attn_sink": m._to_gpu_f32(f"{lp}.attn.attn_sink"),
                    "wq_b": m._to_gpu_fp8s(f"{lp}.attn.wq_b"),
                    "wo_a": m._to_gpu_fp8s(f"{lp}.attn.wo_a"),
                    "wo_b": m._to_gpu_fp8s(f"{lp}.attn.wo_b"),
                    "sh_w1": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w1"),
                    "sh_w2": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w2"),
                    "sh_w3": m._to_gpu_fp8s(f"{lp}.ffn.shared_experts.w3"),
                }
                if m.layers[L]["has_engram"]:
                    w["eng_wkv"] = m._to_gpu_fp8s(f"{lp}.engram.wkv")
                spw.append(w)
            m._sp_weights = spw
            print(f"[rank {m.rank}] SP-Encoder full dense weights loaded in {time.monotonic()-t0:.2f}s (1.69 GB)", file=sys.stderr, flush=True)
        self._sp_weights = m._sp_weights

        if self._sp_bufs:
            g.finish()
            for arr in self._sp_bufs:
                g.free(arr)
            self._sp_bufs.clear()
            self._sp_ready = False
            self._sp_max_loc = 0

        def _salloc(shape, dtype=np.float32, kind=MEM_CACHED):
            arr = g.alloc(shape, dtype, kind)
            self._sp_bufs.append(arr)
            return arr

        U_sp = min(self.ubatch_size, ((max_m_loc + 127) // 128) * 128)
        B_sp = ((max_m_loc + 127) // 128) * 128
        self._sp_u = U_sp
        self._sp_max_loc = B_sp
        self.sp_q = _salloc((U_sp, nh, hd), np.float32, MEM_CACHED)
        self.sp_ao = _salloc((U_sp, nh, hd), np.float32, MEM_CACHED)
        self.sp_ao_bf = _salloc((U_sp, nh * hd), np.uint16, MEM_CACHED)
        self.sp_woa = _salloc((U_sp, og, ol), np.float32, MEM_CACHED)
        self.sp_sh1 = _salloc((B_sp, inter), np.float32, MEM_CACHED)
        self.sp_sh3 = _salloc((B_sp, inter), np.float32, MEM_CACHED)
        self.sp_sha = _salloc((B_sp, inter), np.float32, MEM_CACHED)
        self.sp_kvn_ext = _salloc((B_sp + hp["window"], hd), np.float32, MEM_CACHED)
        self.sp_halo_tx = _salloc((hp["window"], hd), np.float32, MEM_CACHED)
        self.sp_halo_rx = _salloc((hp["window"], hd), np.float32, MEM_CACHED)
        self.sp_xn_all = _salloc((self.batch_size, dim), np.float32, MEM_CACHED)
        self.sp_moe_all = _salloc((self.batch_size, dim), np.float32, MEM_CACHED)
        self.sp_tx_bf = _salloc((B_sp, dim), np.uint16, MEM_CACHED)
        self.sp_rx_bf = _salloc((B_sp, dim), np.uint16, MEM_CACHED)
        self.sp_rt_tx = np.empty(B_sp * hp["n_act"] * 8, dtype=np.uint8)
        self.sp_rt_rx = np.empty(B_sp * hp["n_act"] * 8, dtype=np.uint8)
        self.sp_xn_bf_tx = _salloc((B_sp, dim), np.uint16, MEM_CACHED)
        self.sp_idx_k = _salloc((B_sp, hp["index_head_dim"]), np.float32, MEM_CACHED)
        self.sp_idx_kn = _salloc((B_sp, hp["index_head_dim"]), np.float32, MEM_CACHED)
        self._sp_ready = True

    def _run_sp_encoder(self, token_ids, eng_all, T):
        """Sequence-Parallel Encoder (layers 0..19) on 2 Strix Halos:
        Rank 0 owns tokens [0..M0-1] (~56%, BIOS 3.10), Rank 1 owns [M0..M-1] (~44%, BIOS 1.07).
        ZERO Attention Allreduce (only 256 KB KV halo = 0.25 ms!), ZERO Engram Allreduce, 50% less replicated compute!"""
        m = self.m; g = self.g; hp = m.hp
        M_full = len(token_ids)
        dim, hd, inter, hc = hp["dim"], hp["head_dim"], hp["moe_inter"], hp["hc"]
        nh, og, ol, ql, win = hp["n_heads"], hp["o_groups"], hp["o_lora"], hp["q_lora"], hp["window"]
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"]); attn_scale = _fbits(hd ** -0.5)
        enc_layers = hp["n_layers"] // 2

        # Causal-aware SP split: 50/50 for M <= 1024; 54/46 (64-tok aligned -> M0=1088, M1=917 at M=2005) balances causal KV+indexer!
        r0_frac = 0.50 if M_full <= 1024 else 0.54
        M0 = max(128, min(M_full - 128, ((int(M_full * r0_frac) + 32) // 64) * 64))
        M1 = M_full - M0
        M_max = max(M0, M1)
        self._ensure_sp_encoder(M_max)
        M_loc = M0 if m.rank == 0 else M1
        M_peer = M1 if m.rank == 0 else M0
        pos_start = 0 if m.rank == 0 else M0
        peer_start = M0 if m.rank == 0 else 0
        M_pad = ((M_loc + 127) // 128) * 128
        U = min(self._sp_u, M_pad)

        # Initialize local slice of embeddings in self.h0[:M_loc]
        loc_ids = token_ids[pos_start:pos_start + M_loc]
        emb = (m.embed_u16[loc_ids].astype(np.uint32) << 16).view(np.float32)
        self.h0[:M_loc] = emb[:, None, :]
        if M_pad > M_loc: self.h0[M_loc:M_pad] = 0.0
        self.pre0[:M_loc] = 0.0; self.pre0[:M_loc, 0] = 1.0

        n_act = hp["n_act"]
        ex_xn_bytes = M_max * dim * 2
        ex_te_bytes = M_max * n_act * 4
        ex_rt_bytes = ex_te_bytes * 2
        xn_tx_mv = memoryview(self.sp_xn_bf_tx).cast("B")[:ex_xn_bytes]
        xn_rx_mv = memoryview(self.sp_rx_bf).cast("B")[:ex_xn_bytes]
        rt_tx_mv = memoryview(self.sp_rt_tx)[:ex_rt_bytes]
        rt_rx_mv = memoryview(self.sp_rt_rx)[:ex_rt_bytes]
        halo_bytes = win * hd * 4
        halo_tx_mv = memoryview(self.sp_halo_tx).cast("B")[:halo_bytes]
        halo_rx_mv = memoryview(self.sp_halo_rx).cast("B")[:halo_bytes]

        sp_comp_kv = None; sp_idx_k = None; sp_idx_ks = None
        n_ub = (M_loc + U - 1) // U
        sp_cand = [[None] * U for _ in range(n_ub)]
        sp_topk = [[np.empty(0, np.int32) for _ in range(U)] for _ in range(n_ub)]
        _sp_prof = (os.environ.get("ATHENA_PF_SUBPROF") == "1")
        _S = {"e_eng": 0.0, "e_wkv": 0.0, "e_comp": 0.0, "e_h0": 0.0, "e_h1n": 0.0, "e_attn": 0.0,
              "e_ffn": 0.0, "e_ex1": 0.0, "e_mpk": 0.0, "e_mrd": 0.0, "e_mgpu": 0.0, "e_ex2": 0.0, "ced": 0.0}
        _dsa_built = False
        _swa_built = False
        # Async Engram NVMe prefetch: kick L1 BEFORE Layer 0 (hides 100% behind L0!), and L14 right after L1!
        _eng_futs = {}
        _eng_layers = [Li for Li in range(enc_layers) if m.layers[Li]["has_engram"]]
        def _kick_eng(Li):
            d_e = m.layers[Li]
            hids_e = eng_all[pos_start:pos_start + M_loc, d_e["eng_idx"], :]
            _eng_futs[Li] = (hids_e, self._eng_pool.submit(lambda tbl, ids: tbl[ids], d_e["eng_ew"], hids_e))
        if _eng_layers:
            _kick_eng(_eng_layers[0])
        for L in range(enc_layers):
            d = m.layers[L]
            sw = self._sp_weights[L]

            # 1. Local Engram (ZERO network exchange + async pre-fetched NVMe rows!)
            if d["has_engram"]:
                t0 = time.perf_counter()
                if L in _eng_futs:
                    hids, fut_e = _eng_futs.pop(L)
                    ew_rows = fut_e.result()
                else:
                    hids = eng_all[pos_start:pos_start + M_loc, d["eng_idx"], :]
                    ew_rows = d["eng_ew"][hids]
                # Kick next Engram layer (e.g. L14 right after L1 completes!)
                for Li_next in _eng_layers:
                    if Li_next > L and Li_next not in _eng_futs:
                        _kick_eng(Li_next)
                        break
                self.eng_ew_u8[:M_loc] = ew_rows.reshape(M_loc, 6144)
                self.eng_es_u8[:M_loc] = d["eng_es"][hids].reshape(M_loc, 192)
                if M_pad > M_loc: self.x_bf[M_loc * 6144:M_pad * 6144] = 0
                w_e, r_e, k_e = sw["eng_wkv"]
                g.launch("k_engram_deq_bf16", (192, M_loc, 1), (32, 1, 1), [self.eng_ew_u8, self.eng_es_u8, self.x_bf, M_loc])
                g.barrier()
                g.launch("k_wmma_fp8_gemm", ((r_e + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w_e, self.eng_kv_full, M_pad, r_e, k_e])
                g.barrier()
                g.launch("k_engram_gate_batch", (hc, M_loc, 1), (256, 1, 1),
                         [self.h0, self.eng_kv_full, self.eng_qk_gpu[L], hc, dim, eps_bits, _fbits(dim ** -0.5)])
                g.barrier()
                dt_ = time.perf_counter() - t0
                T["engram"] += dt_; _S["e_eng"] += dt_

            # 2. Local HC mix(attn)
            t0 = time.perf_counter()
            self._gpu_hc_mix(self.h0, self.hc_attn_bf[L], d["hc_attn_scale"], d["hc_attn_base"], self.pre0, self.pre1, self.x_f32, M_loc, M_pad)
            T["hc"] += time.perf_counter() - t0

            # 3. Sequence-Parallel Attention (64 heads on M_loc tokens, 256 KB KV halo = 0.25 ms, ZERO Attn Allreduce!)
            t0 = time.perf_counter()
            ct, st = m.rope_cmp if d["ratio"] > 0 else m.rope_win
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits])
            g.barrier()
            if d["has_comp"] and d["ratio"] == 2:
                tc0 = time.perf_counter()
                self._prefill_compress_r2(L, d, self.xn_f32, M_loc, M_pad, pos_start, M_full, M0, M1, is_sp=True)
                sp_comp_kv = d["comp_kv_cache"]; sp_idx_k = d["idx_k_cache"]; sp_idx_ks = d["idx_ks_cache"]
                _S["e_comp"] += time.perf_counter() - tc0
            tw0 = time.perf_counter()
            self._wmma_fp8(d["wkv"], self.xn_f32, self.kv_f32, M_pad)
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.kv_f32, d["kv_norm"], self.kvn_f32, hd, eps_bits])
            g.barrier()
            g.launch("k_rope_batch", (1, M_loc, 1), (32, 1, 1), [self.kvn_f32, ct, st, 1, hd, hp["rope_dim"], pos_start, 0])
            g.barrier()
            # Rank 0 sends kvn[M0-128:M0] (halo for Rank 1); Rank 1 sends kvn[M1-128:M1] (win_kv tail for Rank 0!)
            g.launch("k_copy_slot_batch", (2, win, 1), (256, 1, 1), [self.kvn_f32[M_loc - win:], self.sp_halo_tx, 0, win - 1, hd])
            if m.rank == 1:
                g.launch("k_copy_slot_batch", (2, win, 1), (256, 1, 1), [self.kvn_f32[M1 - win:], d["win_kv"], M_full - win, win - 1, hd])
            g.finish()
            _S["e_wkv"] += time.perf_counter() - tw0

            # Full-duplex 256 KB KV halo exchange (~0.17 ms!)
            ta = time.perf_counter()
            self._exchange_fast(halo_tx_mv, halo_rx_mv, tag=700 + L)
            dt_halo = time.perf_counter() - ta
            T["allred"] += dt_halo
            if L == 0: _S["e_h0"] += dt_halo
            else: _S["e_h1n"] += dt_halo
            ta_q = time.perf_counter()

            if m.rank == 1:
                g.launch("k_copy_slot_batch", (2, win, 1), (256, 1, 1), [self.sp_halo_rx, self.sp_kvn_ext, 0, 0x7fffffff, hd])
                g.launch("k_copy_slot_batch", (2, M1, 1), (256, 1, 1), [self.kvn_f32, self.sp_kvn_ext[win:], 0, 0x7fffffff, hd])
                g.barrier()
                kv_base_buf = self.sp_kvn_ext
                kv_base_off = win
            else:
                g.launch("k_copy_slot_batch", (2, win, 1), (256, 1, 1), [self.sp_halo_rx, d["win_kv"], M_full - win, win - 1, hd])
                kv_base_buf = self.kvn_f32
                kv_base_off = 0

            woa_w = sw["wo_a"][0]
            wob_w, wob_n, wob_k = sw["wo_b"]
            for u0 in range(0, M_loc, U):
                um = min(U, M_loc - u0)
                upad = ((um + 127) // 128) * 128
                x_u = self.xn_f32[u0:u0 + upad]
                sub_u = self.sub_f32[u0:u0 + upad]
                self._wmma_fp8(d["wq_a"], x_u, self.qr_f32, upad)
                g.launch("k_rmsnorm", (um, 1, 1), (256, 1, 1), [self.qr_f32, d["q_norm"], self.qrn_f32, ql, eps_bits])
                g.barrier()
                self._wmma_fp8(sw["wq_b"], self.qrn_f32, self.sp_q, upad)
                g.launch("k_rope_batch", (nh, um, 1), (32, 1, 1), [self.sp_q, ct, st, nh, hd, hp["rope_dim"], pos_start + u0, 0])
                g.barrier()
                if kv_base_off + u0 >= win:
                    kv_ptr_u = kv_base_buf[kv_base_off + u0 - win:]
                    kv_off_u = win
                else:
                    kv_ptr_u = kv_base_buf
                    kv_off_u = kv_base_off + u0
                if d["ratio"] > 0 and sp_comp_kv is not None:
                    ub_i = u0 // U
                    self._prefill_dsa_attn(L, d, self.sp_q, kv_ptr_u, kv_off_u, sw["attn_sink"], self.sp_ao,
                                           x_u, self.qrn_f32, um, pos_start + u0, nh, sp_comp_kv, sp_idx_k, sp_idx_ks,
                                           sp_cand[ub_i], sp_topk[ub_i], need_sync=(n_ub > 1), reuse_idxs=(_dsa_built and n_ub == 1))
                    _dsa_built = True
                elif self._has_mqa_bf16 and (nh % 32 == 0) and (kv_off_u + um) <= self.kvn_bf.shape[0]:
                    split_at = kv_off_u + um
                    if not (_swa_built and n_ub == 1):
                        idxs_np = self.dsa_idxs[:um]
                        nidxs_np = self.dsa_n_idxs[:um]
                        ar = self._dsa_ar
                        for ti in range(um):
                            k_end = kv_off_u + ti + 1
                            nw = win if k_end >= win else k_end
                            idxs_np[ti, :nw] = ar[k_end - nw:k_end]
                            nidxs_np[ti] = nw
                        _swa_built = True
                    g.launch("k_f32_to_bf16_rn", ((split_at * hd + 511) // 512, 1, 1), (256, 1, 1),
                             [kv_ptr_u, self.kvn_bf, split_at * hd])
                    g.barrier()
                    g.launch("k_wmma_mqa_bf16_32h", (nh // 32, um, 1), (256, 1, 1),
                             [self.sp_q, self.kvn_bf, self.comp_bf, sw["attn_sink"], self.dsa_idxs, self.dsa_n_idxs, self.sp_ao,
                              nh, self.dsa_idx_stride, split_at, attn_scale])
                    if n_ub > 1:
                        g.finish()
                    else:
                        g.barrier()
                else:
                    g.launch("k_wmma_causal_win_attn", (nh, (um + 15) // 16, 1), (128, 1, 1),
                             [self.sp_q, kv_ptr_u, sw["attn_sink"], self.sp_ao, um, nh, win, attn_scale, kv_off_u])
                    g.barrier()
                g.launch("k_rope_batch", (nh, um, 1), (32, 1, 1), [self.sp_ao, ct, st, nh, hd, hp["rope_dim"], pos_start + u0, 1])
                g.barrier()
                g.launch("k_f32_to_bf16", ((upad * nh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.sp_ao, self.sp_ao_bf, upad * nh * hd])
                g.barrier()
                g.launch("k_wmma_fp8_v2_grp4", (ol // 128, (upad + 63) // 64, og), (256, 1, 1), [self.sp_ao_bf, woa_w, self.sp_woa, upad, og])
                g.barrier()
                g.launch("k_f32_to_bf16", ((upad * wob_k + 511) // 512, 1, 1), (256, 1, 1), [self.sp_woa, self.x_bf, upad * wob_k])
                g.barrier()
                if (upad % 128 == 0) and (wob_n % 128 == 0):
                    g.launch("k_wmma_fp8_gemm", (wob_n // 128, upad // 128, 1), (256, 1, 1), [self.x_bf, wob_w, sub_u, upad, wob_n, wob_k])
                else:
                    g.launch("k_wmma_fp8_v2", ((wob_n + 127) // 128, (upad + 63) // 64, 1), (256, 1, 1), [self.x_bf, wob_w, sub_u, upad, wob_n, wob_k])
                g.barrier()
            _S["e_attn"] += time.perf_counter() - ta_q
            T["attn"] += time.perf_counter() - t0 - dt_halo

            # 4. Local HC post(attn) + HC mix(ffn) + ffn_norm + gate + FULL Shared Expert (ZERO Allreduce!)
            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M_loc, 1), (256, 1, 1),
                     [self.sub_f32, self.h0, self.post_b, self.comb_b, self.h1, dim])
            g.barrier()
            self._gpu_hc_mix(self.h1, self.hc_ffn_bf[L], d["hc_ffn_scale"], d["hc_ffn_base"], self.pre1, self.pre0, self.x_f32, M_loc, M_pad)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d["ffn_norm"], self.xn_f32, dim, eps_bits])
            g.barrier()
            g.launch("k_f32_to_bf16", ((M_pad * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_bf_tx, M_pad * dim])
            g.barrier()
            g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, d["gate_w"], self.gate_f32, M_pad, hp["n_routed"], dim])
            fence_g = g.submit()
            w1, n1, k1 = sw["sh_w1"]; w3, n3, k3 = sw["sh_w3"]; w2, n2, k2 = sw["sh_w2"]
            if (M_pad % 128 == 0) and (n1 % 128 == 0) and (n2 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n1 // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, w1, self.sp_sh1, M_pad, n1, k1])
                g.launch("k_wmma_fp8_gemm", (n3 // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, w3, self.sp_sh3, M_pad, n3, k3])
            else:
                g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w1, self.sp_sh1, M_pad, n1, k1])
                g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w3, self.sp_sh3, M_pad, n3, k3])
            g.barrier()
            g.launch("k_swiglu", ((M_pad * inter + 255) // 256, 1, 1), (256, 1, 1), [self.sp_sh1, self.sp_sh3, self.sp_sha, M_pad * inter, lim_bits, _fbits(1.0)])
            g.barrier()
            g.launch("k_f32_to_bf16", ((M_pad * inter + 511) // 512, 1, 1), (256, 1, 1), [self.sp_sha, self.e_ha_bf, M_pad * inter])
            g.barrier()
            if (M_pad % 128 == 0) and (n2 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n2 // 128, M_pad // 128, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
            else:
                g.launch("k_wmma_fp8_v2", ((n2 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
            g._kick()
            g.wait(fence_g)
            dt_ffn = time.perf_counter() - t0
            T["ffn_sh"] += dt_ffn; _S["e_ffn"] += dt_ffn

            # 5. ZERO-COPY EP=2 MoE Exchange 1 (runs IN PARALLEL with sh_w1/sh_w3/sh_w2 on GPU!)
            ta = time.perf_counter()
            gl = self.gate_f32[:M_loc]
            sp_g = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
            sc_g = np.sqrt(sp_g)
            top_e_loc = np.argpartition(-(sc_g + d["gate_b"][None, :]), n_act - 1, axis=-1)[:, :n_act].astype(np.int32)
            tw_loc = np.take_along_axis(sc_g, top_e_loc, axis=-1)
            tw_loc = ((tw_loc / (np.sum(tw_loc, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]).astype(np.float32)

            self.sp_rt_tx[:M_loc * n_act * 4] = top_e_loc.view(np.uint8).reshape(-1)
            self.sp_rt_tx[ex_te_bytes : ex_te_bytes + M_loc * n_act * 4] = tw_loc.view(np.uint8).reshape(-1)
            self._exchange_fast(xn_tx_mv, xn_rx_mv, tag=740 + L)
            self._exchange_fast(rt_tx_mv, rt_rx_mv, tag=760 + L)
            dt_ex1 = time.perf_counter() - ta
            T["allred"] += dt_ex1; _S["e_ex1"] += dt_ex1

            rx_te = np.frombuffer(self.sp_rt_rx, dtype=np.int32, count=M_peer * n_act, offset=0).reshape(M_peer, n_act)
            rx_tw = np.frombuffer(self.sp_rt_rx, dtype=np.float32, count=M_peer * n_act, offset=ex_te_bytes).reshape(M_peer, n_act)
            if m.rank == 0:
                top_e_all = np.concatenate([top_e_loc, rx_te], axis=0)
                tw_all = np.concatenate([tw_loc, rx_tw], axis=0)
                g.launch("k_copy_slot_batch", (20, M0, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_all, 0, 0x7fffffff, dim])
                g.launch("k_bf16_to_f32", ((M1 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_rx_bf, self.sp_xn_all[M0:], M1 * dim])
            else:
                top_e_all = np.concatenate([rx_te, top_e_loc], axis=0)
                tw_all = np.concatenate([rx_tw, tw_loc], axis=0)
                g.launch("k_bf16_to_f32", ((M0 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_rx_bf, self.sp_xn_all, M0 * dim])
                g.launch("k_copy_slot_batch", (20, M1, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_all[M0:], 0, 0x7fffffff, dim])
            g.launch("k_zero_f32", ((M_full * dim + 1023) // 1024, 1, 1), (256, 1, 1), [self.sp_moe_all, M_full * dim])
            g.barrier()

            # Symmetric 50%/50% load-balanced EP=2 MoE across ALL M_full tokens!
            flat_t = np.repeat(np.arange(M_full, dtype=np.int32), n_act)
            flat_e = top_e_all.reshape(-1)
            if getattr(m, "_pop_accum", None) is not None:
                np.add.at(m._pop_accum[L], flat_e, 1.0)
            flat_w = tw_all.reshape(-1)
            u_all, inv_idx, cnt_all = np.unique(flat_e, return_inverse=True, return_counts=True)
            by_w = np.argsort(-cnt_all, kind="stable")
            load = [0.0, 0.0]; inv_cap = [1.0, 1.0]
            e_owner = np.empty(len(u_all), dtype=np.int8); ho_L = m.hot_owner[L]
            strict_own = getattr(m, "_strict_owners", False)
            for idx_u in by_w.tolist():
                eid = int(u_all[idx_u]); w_cost = 18.0 + float(cnt_all[idx_u]) * 0.25
                pref = int(ho_L[eid]); pref = pref if pref >= 0 else (eid & 1)
                other = 1 - pref
                if strict_own:
                    r_pick = pref
                else:
                    r_pick = pref if load[pref] * inv_cap[pref] <= load[other] * inv_cap[other] * 1.15 else other
                e_owner[idx_u] = r_pick; load[r_pick] += w_cost
            mask = e_owner[inv_idx] == m.rank
            le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]
            if len(le):
                self._run_moe_local(L, le, lt, lw, M_full, self.sp_xn_all, self.sp_moe_all, lim_bits, T, sub_S=_S, finish_out=False)

            # Add local tokens' MoE output into sub_f32[:M_loc] + convert peer's MoE output to BF16!
            tg_f0 = time.perf_counter()
            g.launch("k_add_scaled", ((M_loc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_moe_all[pos_start:], _fbits(1.0), M_loc * dim])
            g.launch("k_f32_to_bf16", ((M_peer * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_moe_all[peer_start:], self.sp_tx_bf, M_peer * dim])
            g.finish()
            dt_gf = time.perf_counter() - tg_f0
            _S["e_mgpu"] += dt_gf; T["moe"] += dt_gf

            # EP=2 MoE Exchange 2: send peer's MoE partial sum (~4.1 ms at M=2048!)
            ta = time.perf_counter()
            nb_m = M_max * dim * 2
            self._exchange_fast(memoryview(self.sp_tx_bf).cast("B")[:nb_m], memoryview(self.sp_rx_bf).cast("B")[:nb_m], tag=780 + L)
            g.launch("k_f32_to_bf16", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_tx_bf, M_loc * dim])
            g.barrier()
            a_bf, b_bf = (self.sp_tx_bf, self.sp_rx_bf) if m.rank == 0 else (self.sp_rx_bf, self.sp_tx_bf)
            g.launch("k_bf16_add_f32", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [a_bf, b_bf, self.sub_f32, M_loc * dim])
            g.barrier()
            dt_ex2 = time.perf_counter() - ta
            T["allred"] += dt_ex2; _S["e_ex2"] += dt_ex2

            # 6. Local HC post(ffn)
            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M_loc, 1), (256, 1, 1),
                     [self.sub_f32, self.h1, self.post_b, self.comb_b, self.h0, dim])
            g.barrier()
            T["hc"] += time.perf_counter() - t0

        # ---- CED Transition at Layer 20: project local comp_kv + idx_k, exchange 2.5 MB + last 128 h0! ----
        t0 = time.perf_counter()
        m.ensure_kv_capacity(M_full)
        d20 = m.layers[enc_layers]
        g.launch("k_hc_batch_pre", ((dim + 255) // 256, M_loc, 1), (256, 1, 1), [self.h0, self.pre0, self.x_f32, dim])
        g.barrier()
        g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d20["attn_norm"], self.xn_f32, dim, eps_bits])
        g.barrier()
        self._wmma_bf16(d20["comp_wkv"], hd, dim, self.xn_f32, self.kv_f32, M_pad)
        g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.kv_f32, d20["comp_norm"], self.kvn_f32, hd, eps_bits])
        g.barrier()
        self._wmma_bf16(d20["idx_wk"], hp["index_head_dim"], hd, self.kvn_f32, self.sp_idx_k, M_pad)
        g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.sp_idx_k, d20["idx_knorm"], self.sp_idx_kn, hp["index_head_dim"], eps_bits])
        g.barrier()
        g.launch("k_rope_batch", (1, M_loc, 1), (32, 1, 1), [self.sp_idx_kn, m.rope_cmp[0], m.rope_cmp[1], 1, hp["index_head_dim"], hp["rope_dim"], pos_start, 0])
        g.launch("k_rope_batch", (1, M_loc, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], pos_start, 0])
        g.barrier()
        g.launch("k_quant_fp4_512", (M_loc, 1, 1), (128, 1, 1), [self.kvn_f32, self.dsa_ckv_fp4, 0])
        g.launch("k_quant_mxfp4_128", (M_loc, 1, 1), (32, 1, 1), [self.sp_idx_kn, self.dsa_ik_q, self.dsa_ik_s, 0])
        g.finish()

        # Exchange FP4 comp_kv (288B) + MXFP4 idx_k (68B) = ONLY 356 B/tok (7.2x smaller over Thunderbolt!)
        c_tx = np.zeros((M_max, 356), dtype=np.uint8)
        c_tx[:M_loc, :288] = self.dsa_ckv_fp4[:M_loc]
        c_tx[:M_loc, 288:352] = self.dsa_ik_q[:M_loc]
        c_tx[:M_loc, 352:356] = self.dsa_ik_s[:M_loc]
        c_rx = np.empty_like(c_tx)
        self._exchange_fast(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=810)
        if m.rank == 0:
            d20["comp_kv_cache"][:M0] = c_tx[:M0, :288]; d20["comp_kv_cache"][M0:M_full] = c_rx[:M1, :288]
            d20["idx_k_cache"][:M0] = c_tx[:M0, 288:352]; d20["idx_k_cache"][M0:M_full] = c_rx[:M1, 288:352]
            d20["idx_ks_cache"][:M0] = c_tx[:M0, 352:356]; d20["idx_ks_cache"][M0:M_full] = c_rx[:M1, 352:356]
        else:
            d20["comp_kv_cache"][:M0] = c_rx[:M0, :288]; d20["comp_kv_cache"][M0:M_full] = c_tx[:M1, :288]
            d20["idx_k_cache"][:M0] = c_rx[:M0, 288:352]; d20["idx_k_cache"][M0:M_full] = c_tx[:M1, 288:352]
            d20["idx_ks_cache"][:M0] = c_rx[:M0, 352:356]; d20["idx_ks_cache"][M0:M_full] = c_tx[:M1, 352:356]

        # Send last `win=128` tokens' h0 + pre0 from Rank 1 -> Rank 0 (10.5 MB F32 exact, ~3.6 ms!)
        tail_tx = np.zeros(win * (hc * dim + hc), dtype=np.float32)
        if m.rank == 1:
            tail_tx[:win * hc * dim] = self.h0[M1 - win:M1].reshape(-1)
            tail_tx[win * hc * dim:] = self.pre0[M1 - win:M1].reshape(-1)
        tail_rx = np.empty_like(tail_tx)
        self._exchange_fast(memoryview(tail_tx).cast("B"), memoryview(tail_rx).cast("B"), tag=811)
        src_t = tail_rx if m.rank == 0 else tail_tx
        self.h0[:win] = src_t[:win * hc * dim].reshape(win, hc, dim)
        self.pre0[:win] = src_t[win * hc * dim:].reshape(win, hc)
        dt_ced = time.perf_counter() - t0
        T["attn"] += dt_ced; _S["ced"] += dt_ced
        if _sp_prof:
            print(f"  [PF_SUB r={m.rank} M={M_full} Mloc={M_loc} U={U}] " +
                  " ".join(f"{k}={v*1e3:.0f}" for k, v in _S.items()) +
                  f" | enc_tot={sum(_S.values())*1e3:.0f}ms", file=sys.stderr, flush=True)

    def run(self, token_ids, ced=True, profile=False, capture_dspark=False):
        from model import E4M3, EXP2_E8M0
        m = self.m
        g = self.g
        hp = m.hp
        M_full = len(token_ids)
        assert M_full <= self.batch_size
        dim, hd, inter = hp["dim"], hp["head_dim"], hp["moe_inter"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        hc, win = hp["hc"], hp["window"]
        lim_bits = _fbits(hp["swiglu_limit"])
        eps_bits = _fbits(hp["norm_eps"])
        attn_scale = _fbits(hd ** -0.5)
        enc_layers = hp["n_layers"] // 2  # 20 encoder layers (0..19), 20 decoder layers (20..39)

        T = {"engram": 0.0, "read": 0.0, "hc": 0.0, "attn": 0.0, "ffn_sh": 0.0, "moe": 0.0, "allred": 0.0}
        self._comp_bf_key = None
        m._pf_admit_left = max(0, int(os.environ.get("ATHENA_PREFILL_ADMIT", "512")))
        m.engram_hasher.reset()
        eng_all = np.stack([m.engram_hasher.step(tid) for tid in token_ids], axis=0)

        if m.world == 2 and ced and M_full >= 512:
            self._run_sp_encoder(token_ids, eng_all, T)
            self._comp_bf_key = None
            pos_off = M_full - win
            M = win
            M_pad = win
            start_L = enc_layers
        else:
            M = M_full
            M_pad = ((M + 127) // 128) * 128
            pos_off = 0
            emb = (m.embed_u16[token_ids].astype(np.uint32) << 16).view(np.float32)
            self.h0[:M] = emb[:, None, :]
            if M_pad > M: self.h0[M:M_pad] = 0.0
            self.pre0[:M] = 0.0; self.pre0[:M, 0] = 1.0
            start_L = 0

        dsa_comp_kv = m.layers[enc_layers]["comp_kv_cache"] if (start_L == enc_layers) else None
        dsa_idx_k = m.layers[enc_layers]["idx_k_cache"] if (start_L == enc_layers) else None
        dsa_idx_ks = m.layers[enc_layers]["idx_ks_cache"] if (start_L == enc_layers) else None
        n_ub_max = max(1, (M + self.ubatch_size - 1) // self.ubatch_size)
        dsa_cand_list = [[None] * self.ubatch_size for _ in range(n_ub_max)]
        dsa_topk_list = [[np.empty(0, np.int32) for _ in range(self.ubatch_size)] for _ in range(n_ub_max)]
        for L in range(start_L, len(m.layers)):
            d = m.layers[L]
            # Capture DSpark target layer inputs BEFORE layers 37..39 (matches model.py / verify.py / batch.py!).
            if capture_dspark and L in (37, 38, 39):
                n_cap = min(M, win)
                off_c = M - n_cap
                g.launch("k_hc_mean", ((dim + 255) // 256, n_cap, 1), (256, 1, 1), [self.h0[off_c:], self.cap_h[L - 37], dim])
                g.barrier()
                self.cap_len = n_cap
                self.cap_pos0 = pos_off + off_c
            # ---- CED transition at layer 20 (Section 2.2 & 3.2.2 of DeepSeek-V4.1 Tech Report!) ----
            # 1) Project ALL M_full tokens' global KV cache for Decoder (layers 20..39) directly from H_20!
            # 2) Truncate Decoder SWA Bounded Replay to ONLY the last `win=128` tokens!
            if L == enc_layers and ced and M_full > win and start_L == 0:
                t0 = time.perf_counter()
                # Compute H_20 pre-collapsed + attn_norm for all M_full tokens -> project layer 20 global KV + index K!
                g.launch("k_hc_batch_pre", ((dim + 255) // 256, M_full, 1), (256, 1, 1), [self.h0, self.pre0, self.x_f32, dim])
                g.barrier()
                g.launch("k_rmsnorm", (M_full, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits])
                g.barrier()
                m.ensure_kv_capacity(M_full)
                # Global KV (ratio=1): comp_norm(comp_wkv(xn)) -> index_k + RoPE -> d["comp_kv_cache"][:M_full]!
                self._wmma_bf16(d["comp_wkv"], hd, dim, self.xn_f32, self.kv_f32, M_pad)
                g.launch("k_rmsnorm", (M_full, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits])
                g.barrier()
                # Index K (before RoPE on compressed latent)
                self._wmma_bf16(d["idx_wk"], hp["index_head_dim"], hd, self.kvn_f32, self.dsa_ik, M_pad)
                g.launch("k_rmsnorm", (M_full, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], self.dsa_ikn, hp["index_head_dim"], eps_bits])
                g.barrier()
                g.launch("k_rope_batch", (1, M_full, 1), (32, 1, 1), [self.dsa_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, hp["index_head_dim"], hp["rope_dim"], 0, 0])
                g.launch("k_rope_batch", (1, M_full, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], 0, 0])
                g.barrier()
                g.launch("k_quant_fp4_512", (M_full, 1, 1), (128, 1, 1), [self.kvn_f32, d["comp_kv_cache"], 0])
                g.launch("k_quant_mxfp4_128", (M_full, 1, 1), (32, 1, 1), [self.dsa_ikn, d["idx_k_cache"], d["idx_ks_cache"], 0])
                g.finish()
                dsa_comp_kv = d["comp_kv_cache"]; dsa_idx_k = d["idx_k_cache"]; dsa_idx_ks = d["idx_ks_cache"]

                # Now truncate Decoder forward pass to ONLY the last `win = 128` tokens!
                pos_off = M_full - win
                self.h0[:win] = self.h0[pos_off:M_full]
                self.pre0[:win] = self.pre0[pos_off:M_full]
                M = win
                M_pad = win
                dsa_cand_list = [[None] * self.ubatch_size]
                dsa_topk_list = [[np.empty(0, np.int32) for _ in range(self.ubatch_size)]]
                T["attn"] += time.perf_counter() - t0

            U = min(self.ubatch_size, M_pad)

            # 1. Engram (layers 1 & 14)
            if d["has_engram"]:
                t0 = time.perf_counter()
                hids = eng_all[pos_off:pos_off + M, d["eng_idx"], :]
                self.eng_ew_u8[:M] = m._engram_fetch_rows(d, hids, tag=8300 + L).reshape(M, 6144)
                self.eng_es_u8[:M] = d["eng_es"][hids].reshape(M, 192)
                if M_pad > M:
                    self.x_bf[M * 6144:M_pad * 6144] = 0
                w_e, r_e, k_e = d["eng_wkv"]
                g.launch("k_engram_deq_bf16", (192, M, 1), (32, 1, 1), [self.eng_ew_u8, self.eng_es_u8, self.x_bf, M])
                g.barrier()
                g.launch("k_wmma_fp8_gemm", ((r_e + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w_e, self.eng_kv, M_pad, r_e, k_e])
                g.finish()
                if m.world == 1:
                    kv_gpu = self.eng_kv
                else:
                    loc = self.eng_kv.reshape(-1)[:M * r_e].reshape(M, r_e)
                    ex_n = m.eng_ex_n
                    tx_u16 = np.zeros((M, ex_n), dtype=np.uint16)
                    tx_u16[:, :r_e] = (loc.view(np.uint32) >> 16).astype(np.uint16)
                    rx_u16 = np.empty((M, ex_n), dtype=np.uint16)
                    m.link.exchange_bytes(memoryview(tx_u16).cast("B"), memoryview(rx_u16).cast("B"), tag=600 + L)
                    rx_f = (rx_u16.astype(np.uint32) << 16).view(np.float32)
                    loc_f = (tx_u16[:, :r_e].astype(np.uint32) << 16).view(np.float32)
                    if m.rank == 0:
                        self.eng_kv_full[:M, :ex_n] = loc_f
                        self.eng_kv_full[:M, ex_n:] = rx_f[:, :((hc + 1) * dim - ex_n)]
                    else:
                        self.eng_kv_full[:M, :ex_n] = rx_f[:, :ex_n]
                        self.eng_kv_full[:M, ex_n:] = loc_f
                    kv_gpu = self.eng_kv_full
                g.launch("k_engram_gate_batch", (hc, M, 1), (256, 1, 1),
                         [self.h0, kv_gpu, self.eng_qk_gpu[L], hc, dim, eps_bits, _fbits(dim ** -0.5)])
                g.barrier()
                T["engram"] += time.perf_counter() - t0

            # 2. 100% GPU HC mix + pre collapse
            t0 = time.perf_counter()
            self._gpu_hc_mix(self.h0, self.hc_attn_bf[L], d["hc_attn_scale"], d["hc_attn_base"], self.pre0, self.pre1, self.x_f32, M, M_pad)
            T["hc"] += time.perf_counter() - t0

            # 3. Attention (100% GPU)
            t0 = time.perf_counter()
            use_cmp = d["ratio"] > 0
            ct, st = m.rope_cmp if use_cmp else m.rope_win
            g.launch("k_rmsnorm", (M, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits])
            g.barrier()
            if d["has_comp"] and d["ratio"] == 2:
                self._prefill_compress_r2(L, d, self.xn_f32, M, M_pad, pos_off, M_full, M, 0, is_sp=False)
                dsa_comp_kv = d["comp_kv_cache"]; dsa_idx_k = d["idx_k_cache"]; dsa_idx_ks = d["idx_ks_cache"]
            elif d["has_comp"] and d["ratio"] == 1 and not (ced and M_full > win):
                m.ensure_kv_capacity(M_full)
                self._wmma_bf16(d["comp_wkv"], hd, dim, self.xn_f32, self.kv_f32, M_pad)
                g.launch("k_rmsnorm", (M, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
                self._wmma_bf16(d["idx_wk"], hp["index_head_dim"], hd, self.kvn_f32, self.dsa_ik, M_pad)
                g.launch("k_rmsnorm", (M, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], self.dsa_ikn, hp["index_head_dim"], eps_bits]); g.barrier()
                g.launch("k_rope_batch", (1, M, 1), (32, 1, 1), [self.dsa_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, hp["index_head_dim"], hp["rope_dim"], 0, 0])
                g.launch("k_rope_batch", (1, M, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], 0, 0])
                g.barrier()
                g.launch("k_quant_fp4_512", (M, 1, 1), (128, 1, 1), [self.kvn_f32, d["comp_kv_cache"], 0])
                g.launch("k_quant_mxfp4_128", (M, 1, 1), (32, 1, 1), [self.dsa_ikn, d["idx_k_cache"], d["idx_ks_cache"], 0])
                g.finish()
                dsa_comp_kv = d["comp_kv_cache"]; dsa_idx_k = d["idx_k_cache"]; dsa_idx_ks = d["idx_ks_cache"]
            self._wmma_fp8(d["wkv"], self.xn_f32, self.kv_f32, M_pad)
            g.launch("k_rmsnorm", (M, 1, 1), (256, 1, 1), [self.kv_f32, d["kv_norm"], self.kvn_f32, hd, eps_bits])
            g.barrier()
            g.launch("k_rope_batch", (1, M, 1), (32, 1, 1), [self.kvn_f32, ct, st, 1, hd, hp["rope_dim"], pos_off, 0])
            g.barrier()

            woa_w, woa_r, woa_k = d["wo_a"]
            n_ub_d = (M + U - 1) // U
            for u0 in range(0, M, U):
                um = min(U, M - u0)
                upad = ((um + 127) // 128) * 128
                x_u = self.xn_f32[u0:u0 + upad]
                sub_u = self.sub_f32[u0:u0 + upad]
                self._wmma_fp8(d["wq_a"], x_u, self.qr_f32, upad)
                g.launch("k_rmsnorm", (um, 1, 1), (256, 1, 1), [self.qr_f32, d["q_norm"], self.qrn_f32, ql, eps_bits])
                g.barrier()
                self._wmma_fp8(d["wq_b"], self.qrn_f32, self.q_f32, upad)
                g.launch("k_rope_batch", (lnh, um, 1), (32, 1, 1), [self.q_f32, ct, st, lnh, hd, hp["rope_dim"], pos_off + u0, 0])
                g.barrier()
                if d["ratio"] > 0 and dsa_comp_kv is not None:
                    ub_i = u0 // U
                    kv_ptr_u = self.kvn_f32[max(0, u0 - win):]
                    kv_off_u = u0 - max(0, u0 - win)
                    self._prefill_dsa_attn(L, d, self.q_f32, kv_ptr_u, kv_off_u, d["attn_sink"], self.ao_f32,
                                           x_u, self.qrn_f32, um, pos_off + u0, lnh, dsa_comp_kv, dsa_idx_k, dsa_idx_ks, dsa_cand_list[ub_i], dsa_topk_list[ub_i], need_sync=(n_ub_d > 1))
                else:
                    kv_ptr_u = self.kvn_f32[max(0, u0 - win):]
                    kv_off_u = u0 - max(0, u0 - win)
                    g.launch("k_wmma_causal_win_attn", (lnh, (um + 15) // 16, 1), (128, 1, 1), [self.q_f32, kv_ptr_u, d["attn_sink"], self.ao_f32, um, lnh, win, attn_scale, kv_off_u])
                    g.barrier()
                g.launch("k_rope_batch", (lnh, um, 1), (32, 1, 1), [self.ao_f32, ct, st, lnh, hd, hp["rope_dim"], pos_off + u0, 1])
                g.barrier()

                g.launch("k_f32_to_bf16", ((upad * lnh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.ao_f32, self.ao_bf, upad * lnh * hd])
                g.barrier()
                g.launch("k_wmma_fp8_v2_grp4", (ol // 128, (upad + 63) // 64, log_), (256, 1, 1), [self.ao_bf, woa_w, self.woa_f32, upad, log_])
                g.barrier()
                self._wmma_fp8(d["wo_b"], self.woa_f32, sub_u, upad)

            # Seed win_kv ring buffer directly on GPU (ZERO g.finish() / CPU copy!)
            n_win_c = min(M, win)
            src_kv = self.kvn_f32[M - n_win_c:]
            g.launch("k_copy_slot_batch", (2, n_win_c, 1), (256, 1, 1),
                     [src_kv, d["win_kv"], pos_off + M - n_win_c, win - 1, hd])
            g.barrier()
            T["attn"] += time.perf_counter() - t0

            # GPU-converted BF16 allreduce (ZERO CPU conversion!)
            t0 = time.perf_counter()
            self._gpu_bf16_allreduce(self.sub_f32, M, dim, tag=500 + L * 4)
            T["allred"] += time.perf_counter() - t0

            # 4. 100% GPU HC post(attn) + HC mix(ffn) + ffn_norm + gate + shared_expert
            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M, 1), (256, 1, 1),
                     [self.sub_f32, self.h0, self.post_b, self.comb_b, self.h1, dim])
            g.barrier()
            self._gpu_hc_mix(self.h1, self.hc_ffn_bf[L], d["hc_ffn_scale"], d["hc_ffn_base"], self.pre1, self.pre0, self.x_f32, M, M_pad)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_rmsnorm", (M, 1, 1), (256, 1, 1), [self.x_f32, d["ffn_norm"], self.xn_f32, dim, eps_bits])
            g.barrier()
            g.launch("k_f32_to_bf16", ((M_pad * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_f32, self.x_bf, M_pad * dim])
            g.barrier()
            g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, d["gate_w"], self.gate_f32, M_pad, hp["n_routed"], dim])
            g.barrier()
            fence_g = g.submit()
            w1, n1, k1 = d["sh_w1"]; w3, n3, k3 = d["sh_w3"]; w2, n2, k2 = d["sh_w2"]
            if (M_pad % 128 == 0) and (n1 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n1 // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w1, self.sh1_f32, M_pad, n1, k1])
                g.launch("k_wmma_fp8_gemm", (n3 // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w3, self.sh3_f32, M_pad, n3, k3])
            else:
                g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.x_bf, w1, self.sh1_f32, M_pad, n1, k1])
                g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.x_bf, w3, self.sh3_f32, M_pad, n3, k3])
            g.barrier()
            n_sh = M_pad * m.local_inter
            g.launch("k_swiglu", ((n_sh + 255) // 256, 1, 1), (256, 1, 1), [self.sh1_f32, self.sh3_f32, self.sha_f32, n_sh, lim_bits, _fbits(1.0)])
            g.barrier()
            g.launch("k_f32_to_bf16", ((n_sh + 511) // 512, 1, 1), (256, 1, 1), [self.sha_f32, self.e_ha_bf, n_sh])
            g.barrier()
            if (M_pad % 128 == 0) and (n2 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n2 // 128, M_pad // 128, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
            else:
                g.launch("k_wmma_fp8_v2", ((n2 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
            g.barrier()
            g._kick()
            g.wait(fence_g)
            T["ffn_sh"] += time.perf_counter() - t0

            # 5. 100% GPU Batched MoE
            t0 = time.perf_counter()
            gl = self.gate_f32[:M]
            sp = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
            sc = np.sqrt(sp)
            biased = sc + d["gate_b"][None, :]
            top_e = np.argpartition(-biased, hp["n_act"] - 1, axis=-1)[:, :hp["n_act"]]
            tw = np.take_along_axis(sc, top_e, axis=-1)
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]

            if L == hp["n_layers"] - 1:
                flat_t = np.full(hp["n_act"], M - 1, dtype=np.int32)
                flat_e = top_e[M - 1].astype(np.int32)
                flat_w = tw[M - 1].astype(np.float32)
            else:
                flat_t = np.repeat(np.arange(M, dtype=np.int32), hp["n_act"])
                flat_e = top_e.reshape(-1).astype(np.int32)
                flat_w = tw.reshape(-1).astype(np.float32)
            if getattr(m, "_pop_accum", None) is not None:
                np.add.at(m._pop_accum[L], top_e.reshape(-1), 1.0)

            if m.world == 1:
                le, lt, lw = flat_e, flat_t, flat_w
            else:
                # Balance active experts 54%/46% by token-work (preferring cached owner first, zero straggler wait!)
                u_all, inv_idx, cnt_all = np.unique(flat_e, return_inverse=True, return_counts=True)
                # Sort unique experts by token count descending (heavy experts placed first -> perfect balance!)
                by_w = np.argsort(-cnt_all, kind="stable")
                load = [0.0, 0.0]
                # Symmetric 50%/50% target ratio (both Strix Halos measured 233-235 GB/s!)
                inv_cap = [1.0, 1.0]
                e_owner = np.empty(len(u_all), dtype=np.int8)
                ho_L = m.hot_owner[L]
                strict_own = getattr(m, "_strict_owners", False)
                for idx_u in by_w.tolist():
                    eid = int(u_all[idx_u])
                    w_cost = 18.0 + float(cnt_all[idx_u]) * 0.25  # weight-read + compute cost
                    pref = int(ho_L[eid])
                    if pref < 0: pref = eid & 1
                    # Keep preferred owner unless it creates >15% imbalance (never in split strict mode)
                    other = 1 - pref
                    if strict_own or load[pref] * inv_cap[pref] <= load[other] * inv_cap[other] * 1.15:
                        r_pick = pref
                    else:
                        r_pick = other
                    e_owner[idx_u] = r_pick
                    load[r_pick] += w_cost
                mask = e_owner[inv_idx] == m.rank
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]

            if len(le):
                self._run_moe_local(L, le, lt, lw, M, self.xn_f32, self.sub_f32, lim_bits, T, finish_out=True)
            else:
                T["moe"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            self._gpu_bf16_allreduce(self.sub_f32, M, dim, tag=502 + L * 4)
            T["allred"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M, 1), (256, 1, 1),
                     [self.sub_f32, self.h1, self.post_b, self.comb_b, self.h0, dim])
            g.barrier()
            T["hc"] += time.perf_counter() - t0

        g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.h0[M - 1], self.pre0[M - 1], m.s_x, dim])
        g.barrier()
        m._rmsnorm(m.s_x, m.final_norm, m.s_xn, dim)
        g.barrier()
        g.launch("k_head_i6_s1_t1", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [m.head_i6, m.head_sc6, m.s_xn, m.s_head_ap, m.local_vocab, dim])
        g.barrier()
        g.launch("k_head_thr", (1, 1, 1), (256, 1, 1),
                 [m.s_head_ap, m.head_bd6, m.s_xn, m.s_head_thr, m.local_vocab, dim, 0])
        g.barrier()
        g.launch("k_head_i6_s2", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1),
                 [m.head_w, m.s_xn, m.s_head_ap, m.head_bd6, m.s_head_thr, m.s_logits, m.local_vocab, dim])
        g.barrier()
        g.launch("k_argmax_batch", (1, 1, 1), (256, 1, 1), [m.s_logits, m.s_am_id, m.s_am_val, m.local_vocab])
        g.finish()
        m.pos = M_full
        if profile or os.environ.get("ATHENA_PROFILE") == "1":
            tot = sum(T.values())
            msg = "  CED prefill profile: " + " | ".join(f"{k}={v*1e3:.0f}ms" for k, v in sorted(T.items(), key=lambda x: -x[1])) + f" | sum={tot*1e3:.0f}ms"
            print(msg)
            pf = os.environ.get("ATHENA_PROFILE_FILE")
            if pf:
                with open(f"{pf}.{m.rank}", "a") as fh:
                    fh.write(msg + "\n")
        return m.s_logits

    def _scatter_win_kv(self, slot_win, src_rows, L_r, win):
        """Write last min(L_r, win) rows of a request's kvn_f32 into slot.win_kv[L] at ring positions p % win."""
        n_w = min(L_r, win)
        if n_w <= 0:
            return
        p0 = L_r - n_w
        s0 = p0 & (win - 1)
        part1 = min(n_w, win - s0)
        slot_win[s0:s0 + part1] = src_rows[:part1]
        if part1 < n_w:
            slot_win[:n_w - part1] = src_rows[part1:n_w]

    def _packed_dsa_attn(self, L, d, q_buf, kv_win_buf, sink_buf, ao_buf, x_u, qrn_u, um, nh_cur,
                         req_specs, shared_comp_kv, shared_idx_k, shared_idx_ks,
                         cand_list, topk_list, need_sync=True, reuse_idxs=False, is_dec=False, idxs_cache=None):
        """Block-diagonal causal DSA / SWA attention for packed multi-request batches (100% bit-exact!).
        req_specs: list of (u_off, n_tok, pos0_req, c_off_req) for each request in this ubatch."""
        m = self.m; g = self.g; hp = m.hp
        dim, hd, ihd, inh = hp["dim"], hp["head_dim"], hp["index_head_dim"], hp["index_n_heads"]
        win = hp["window"]; ratio = d["ratio"]; attn_scale = _fbits(hd ** -0.5)
        tk_max = hp["index_topk"]; bs = hp["cand_block_size"]; tb_max = hp["cand_topk_blocks"]
        ar = self._dsa_ar

        if ratio > 0 and shared_comp_kv is not None and d["has_idx"] and shared_idx_k is not None:
            upad = ((um + 127) // 128) * 128
            max_cl = max(((pos0_r + nt_r) // ratio for _uo, nt_r, pos0_r, _co in req_specs), default=0)
            need_idx = (max_cl > tk_max) or (L == hp["cand_src"] and (max_cl + bs - 1) // bs > tb_max)
            if need_idx:
                self._wmma_fp8(d["idx_wq_b"], qrn_u, self.dsa_iq[:upad].reshape(upad, inh * ihd), upad)
                self._wmma_bf16(self.dsa_wproj_bf[L], inh, dim, x_u, self.dsa_iw, upad)
                g.barrier()
                pos_tmp = np.empty(um, dtype=np.uint32)
                for uo, nt_r, pos0_r, _co in req_specs:
                    pos_tmp[uo:uo + nt_r] = np.arange(pos0_r, pos0_r + nt_r, dtype=np.uint32)
                self.dsa_pos[:um] = pos_tmp
                g.launch("k_rope_multi", (inh, um, 1), (32, 1, 1),
                         [self.dsa_iq, m.rope_cmp[0], m.rope_cmp[1], inh, ihd, hp["rope_dim"], self.dsa_pos, 0])
                g.barrier()
            idx_todo = []
            for uo, nt_r, pos0_r, c_off_r in req_specs:
                for j in range(nt_r):
                    ti = uo + j
                    p_i = pos0_r + j
                    cl = (p_i + 1) // ratio
                    if cl == 0:
                        topk_list[ti] = np.empty(0, np.int32)
                    elif cl <= tk_max and (L != hp["cand_src"] or (cl + bs - 1) // bs <= tb_max):
                        topk_list[ti] = ar[c_off_r:c_off_r + cl]
                        if L == hp["cand_src"]:
                            cand_list[ti] = None
                    else:
                        idx_todo.append((ti, cl, c_off_r))
            if idx_todo:
                sc_b = _fbits((ihd ** -0.5) * (inh ** -0.5))
                if L <= hp["cand_src"]:
                    for c0 in range(0, len(idx_todo), 64):
                        ch = idx_todo[c0:c0 + 64]
                        for bi, (ti, cl, c_off_r) in enumerate(ch):
                            g.launch("k_indexer_score_fp4", ((cl + 127) // 128, 1, 1), (256, 1, 1),
                                     [self.dsa_iq[ti], self.dsa_iw[ti], shared_idx_k[c_off_r:], shared_idx_ks[c_off_r:],
                                      self.dsa_isc_b[bi], self.dsa_bm_b[bi], cl, sc_b])
                        g.finish()
                        for bi, (ti, cl, c_off_r) in enumerate(ch):
                            isc = self.dsa_isc_b[bi, :cl]
                            if L == hp["cand_src"]:
                                nb = (cl + bs - 1) // bs
                                tb = min(tb_max, nb)
                                if tb < nb:
                                    bm = self.dsa_bm_b[bi, :nb]; lb = float(bm[nb - 1]); bm[nb - 1] = np.inf
                                    bidx = np.sort(np.argpartition(-bm, tb - 1)[:tb]); bm[nb - 1] = lb
                                    cids = (bidx[:, None].astype(np.int32) * bs + np.arange(bs, dtype=np.int32)[None, :]).reshape(-1)
                                    cand_list[ti] = cids[cids < cl]
                                else:
                                    cand_list[ti] = None
                            tk = min(tk_max, cl)
                            sel = np.sort(np.argpartition(-isc, tk - 1)[:tk]).astype(np.int32) if tk < cl else ar[:cl]
                            topk_list[ti] = sel + c_off_r
                else:
                    for ti, cl, c_off_r in idx_todo:
                        sel, cand_list[ti] = m.gpu_indexer_topk(
                            L, self.dsa_iq[ti], self.dsa_iw[ti], shared_idx_k[c_off_r:], shared_idx_ks[c_off_r:],
                            cl, cand_list[ti], split_dist=False
                        )
                        topk_list[ti] = sel + c_off_r

        split_at = um
        if not (reuse_idxs and not d["has_idx"]):
            if idxs_cache is not None and not d["has_idx"] and idxs_cache[0] is not None:
                self.dsa_idxs[:um] = idxs_cache[0]
                self.dsa_n_idxs[:um] = idxs_cache[1]
            else:
                idxs_np = self.dsa_idxs[:um]
                nidxs_np = self.dsa_n_idxs[:um]
                use_comp = (ratio > 0 and shared_comp_kv is not None)
                for uo, nt_r, pos0_r, _c_off_r in req_specs:
                    for j in range(nt_r):
                        ti = uo + j
                        nw = j + 1 if j + 1 <= win else win
                        idxs_np[ti, :nw] = ar[ti + 1 - nw:ti + 1]
                        if use_comp:
                            tk = topk_list[ti]; ntk = len(tk)
                            if ntk > 0:
                                idxs_np[ti, nw:nw + ntk] = tk + split_at
                            nidxs_np[ti] = nw + ntk
                        else:
                            nidxs_np[ti] = nw
                if idxs_cache is not None:
                    idxs_cache[0] = idxs_np.copy()
                    idxs_cache[1] = nidxs_np.copy()

        comp_ptr = shared_comp_kv if (ratio > 0 and shared_comp_kv is not None) else self.dsa_ckv_fp4
        if self._has_mqa_bf16 and (nh_cur % 32 == 0) and split_at <= self.kvn_bf.shape[0]:
            g.launch("k_f32_to_bf16_rn", ((split_at * hd + 511) // 512, 1, 1), (256, 1, 1),
                     [kv_win_buf, self.kvn_bf, split_at * hd])
            if ratio > 0 and shared_comp_kv is not None:
                n_cmp = min(self.comp_bf.shape[0], max((co_r + (pos0_r + nt_r) // ratio for _uo, nt_r, pos0_r, co_r in req_specs), default=0))
                if n_cmp > 0:
                    ck = self._comp_bf_key
                    if ck is None or ck[0] != id(shared_comp_kv) or ck[1] < n_cmp:
                        g.launch("k_deq_fp4_512_bf16", (n_cmp, 1, 1), (32, 1, 1), [shared_comp_kv, self.comp_bf])
                        self._comp_bf_key = (id(shared_comp_kv), n_cmp)
            g.barrier()
            g.launch("k_wmma_mqa_bf16_32h", (nh_cur // 32, um, 1), (256, 1, 1),
                     [q_buf, self.kvn_bf, self.comp_bf, sink_buf, self.dsa_idxs, self.dsa_n_idxs, ao_buf,
                      nh_cur, self.dsa_idx_stride, split_at, attn_scale])
        else:
            g.launch("k_wmma_mqa_2kv_batch", (nh_cur // 16, um, 1), (128, 1, 1),
                     [q_buf, kv_win_buf, comp_ptr, sink_buf, self.dsa_idxs, self.dsa_n_idxs, ao_buf,
                      nh_cur, self.dsa_idx_stride, split_at, attn_scale])
        if need_sync:
            g.finish()
        else:
            g.barrier()

    def run_packed(self, seqs, slots, batch_runner, ced=True, use_ds=True, any_sample=False, reqs=None, rngs=None):
        """Multi-Slot Packed CED + Request-Boundary SP-Encoder WMMA Prefill (C2..C64, 100% bit-exact!).
        Packs K >= 2 independent prompts (sum(len) <= self.batch_size) into ONE SP=2 Encoder + TP=2 CED Decoder pass:
          - Request-boundary SP=2 split -> ZERO KV halo exchange, ZERO Encoder comp_kv cross-rank dependency!
          - Per-request RoPE (k_rope_multi), per-request block-diagonal causal DSA/SWA, per-request Engram!
          - Populates ALL K slots' win_kv[0..39], comp_kv[2,8,14,20], DSpark ds_win_kv, and returns all K first tokens!"""
        m = self.m; g = self.g; hp = m.hp
        K = len(seqs)
        assert K >= 2
        lens = [len(s) for s in seqs]
        M_full = sum(lens)
        assert M_full <= self.batch_size
        dim, hd, inter = hp["dim"], hp["head_dim"], hp["moe_inter"]
        lnh, log_, ol, ql = m.local_nh, m.local_og, hp["o_lora"], hp["q_lora"]
        nh, og = hp["n_heads"], hp["o_groups"]
        hc, win, ihd = hp["hc"], hp["window"], hp["index_head_dim"]
        lim_bits = _fbits(hp["swiglu_limit"]); eps_bits = _fbits(hp["norm_eps"])
        enc_layers = hp["n_layers"] // 2
        n_act = hp["n_act"]

        t_all0 = time.perf_counter()
        T = {"engram": 0.0, "read": 0.0, "hc": 0.0, "attn": 0.0, "ffn_sh": 0.0, "moe": 0.0, "allred": 0.0}
        self._comp_bf_key = None
        m._pf_admit_left = max(0, int(os.environ.get("ATHENA_PREFILL_ADMIT", "512")))
        for sl, L_r in zip(slots, lens):
            sl.ensure_capacity(L_r)

        # Ensure lazy packed Layer-20 flat compressed KV buffer (only 729 KB for B=2048!)
        if not hasattr(self, "pk_l20_ckv") or self.pk_l20_ckv.shape[0] < self.batch_size:
            self.pk_l20_ckv = g.alloc((self.batch_size, 288), np.uint8, MEM_CACHED)
            self.pk_l20_ik  = g.alloc((self.batch_size, 64), np.uint8, MEM_CACHED)
            self.pk_l20_iks = g.alloc((self.batch_size, 4), np.uint8, MEM_CACHED)
            self._base_bufs.extend([self.pk_l20_ckv, self.pk_l20_ik, self.pk_l20_iks])

        # Compute per-request offsets and independent Engram hashes
        offs = []
        cur = 0
        eng_list = []
        for s in seqs:
            offs.append(cur); cur += len(s)
            m.engram_hasher.reset()
            eng_list.append(np.stack([m.engram_hasher.step(tid) for tid in s], axis=0))
        eng_all = np.concatenate(eng_list, axis=0)
        flat_toks = [t for s in seqs for t in s]

        # Decide request-boundary SP=2 split for Encoder (layers 0..19)
        use_sp = (m.world == 2 and ced and M_full >= 256)
        if use_sp:
            best_k, best_diff = 1, M_full
            acc = 0
            for ks in range(1, K):
                acc += lens[ks - 1]
                df = abs(acc * 2 - M_full)
                if df < best_diff:
                    best_diff = df; best_k = ks
            k_split = best_k
            r0_rng = list(range(0, k_split))
            r1_rng = list(range(k_split, K))
            M0 = sum(lens[r] for r in r0_rng)
            M1 = M_full - M0
            M_max = max(M0, M1)
            self._ensure_sp_encoder(M_max)
            r_loc = r0_rng if m.rank == 0 else r1_rng
            r_peer = r1_rng if m.rank == 0 else r0_rng
            M_loc = M0 if m.rank == 0 else M1
            M_peer = M1 if m.rank == 0 else M0
            pos_start_tok = 0 if m.rank == 0 else M0
            peer_start_tok = M0 if m.rank == 0 else 0
            M_pad = ((M_loc + 127) // 128) * 128
            U = min(self._sp_u, M_pad)

            # Build local request specs & positions
            loc_specs = []
            loc_tok_ids = []
            pos_loc_np = np.empty(M_loc, dtype=np.uint32)
            l_off = 0; c_off = 0
            for r in r_loc:
                L_r = lens[r]
                loc_specs.append((l_off, L_r, 0, c_off))
                pos_loc_np[l_off:l_off + L_r] = np.arange(L_r, dtype=np.uint32)
                loc_tok_ids.extend(seqs[r])
                l_off += L_r; c_off += L_r // 2
            n_pairs_loc = c_off
            n_pairs_r0 = sum(lens[r] // 2 for r in r0_rng)
            n_pairs_r1 = sum(lens[r] // 2 for r in r1_rng)
            n_pairs_max = max(n_pairs_r0, n_pairs_r1)
            n_tail_r0 = sum(min(lens[r], win) for r in r0_rng)
            n_tail_r1 = sum(min(lens[r], win) for r in r1_rng)
            n_tail_max = max(n_tail_r0, n_tail_r1)

            # Partition local requests into SP ubatches (<= U tokens, strictly at request boundaries!)
            sp_ubs = []
            cur_u = []; cur_um = 0
            for spc in loc_specs:
                uo, nt_r, p0_r, co_r = spc
                if cur_u and cur_um + nt_r > U:
                    sp_ubs.append((cur_u[0][0], cur_um, [(x[0] - cur_u[0][0], x[1], x[2], x[3]) for x in cur_u]))
                    cur_u = []; cur_um = 0
                cur_u.append(spc); cur_um += nt_r
            if cur_u:
                sp_ubs.append((cur_u[0][0], cur_um, [(x[0] - cur_u[0][0], x[1], x[2], x[3]) for x in cur_u]))
            n_sp_ub = len(sp_ubs)

            # Embed local tokens into h0[:M_loc] and upload static pk_pos_enc once (zero per-layer CPU writes!)
            self.pk_pos_enc[:M_loc] = pos_loc_np
            emb = (m.embed_u16[loc_tok_ids].astype(np.uint32) << 16).view(np.float32)
            self.h0[:M_loc] = emb[:, None, :]
            if M_pad > M_loc: self.h0[M_loc:M_pad] = 0.0
            self.pre0[:M_loc] = 0.0; self.pre0[:M_loc, 0] = 1.0

            ex_xn_bytes = M_max * dim * 2
            ex_te_bytes = M_max * n_act * 4
            ex_rt_bytes = ex_te_bytes * 2
            xn_tx_mv = memoryview(self.sp_xn_bf_tx).cast("B")[:ex_xn_bytes]
            xn_rx_mv = memoryview(self.sp_rx_bf).cast("B")[:ex_xn_bytes]
            rt_tx_mv = memoryview(self.sp_rt_tx)[:ex_rt_bytes]
            rt_rx_mv = memoryview(self.sp_rt_rx)[:ex_rt_bytes]
            win_tx = np.zeros((n_tail_max, hd), dtype=np.float32)
            win_rx = np.empty_like(win_tx)

            sp_comp_kv = None; sp_idx_k = None; sp_idx_ks = None
            sp_cand = [[None] * ub[1] for ub in sp_ubs]
            sp_topk = [[np.empty(0, np.int32) for _ in range(ub[1])] for ub in sp_ubs]
            _dsa_built_swa = False
            _dsa_built_cmp = False

            # Async Engram NVMe prefetch for L1 & L14
            _eng_futs = {}
            _eng_layers = [Li for Li in range(enc_layers) if m.layers[Li]["has_engram"]]
            def _kick_eng_pk(Li):
                d_e = m.layers[Li]
                hids_e = eng_all[pos_start_tok:pos_start_tok + M_loc, d_e["eng_idx"], :]
                _eng_futs[Li] = (hids_e, self._eng_pool.submit(lambda tbl, ids: tbl[ids], d_e["eng_ew"], hids_e))
            if _eng_layers:
                _kick_eng_pk(_eng_layers[0])

            # Precompute pair-merge GPU pointer tables for local requests (identical across L=2,8,14!)
            if n_pairs_loc > 0:
                k0_arr = np.empty(n_pairs_loc, dtype=np.uint64)
                s0_arr = np.empty(n_pairs_loc, dtype=np.uint64)
                ti_arr = np.empty(n_pairs_loc, dtype=np.uint32)
                pp_arr = np.empty(n_pairs_loc, dtype=np.uint32)
                ckv_b = self.dsa_ckv.ctypes.data; csc_b = self.dsa_csc.ctypes.data; row_b = hd * 4
                pi = 0
                for uo, nt_r, _p0_r, _co_r in loc_specs:
                    np_r = nt_r // 2
                    if np_r == 0: continue
                    ev_tok = uo + np.arange(0, 2 * np_r, 2, dtype=np.uint64)
                    k0_arr[pi:pi + np_r] = ckv_b + ev_tok * row_b
                    s0_arr[pi:pi + np_r] = csc_b + ev_tok * row_b
                    ti_arr[pi:pi + np_r] = (ev_tok + 1).astype(np.uint32)
                    pp_arr[pi:pi + np_r] = np.arange(0, 2 * np_r, 2, dtype=np.uint32)
                    pi += np_r

            for L in range(enc_layers):
                d = m.layers[L]
                sw = self._sp_weights[L]
                if d["has_engram"]:
                    t0 = time.perf_counter()
                    if L in _eng_futs:
                        hids, fut_e = _eng_futs.pop(L)
                        ew_rows = fut_e.result()
                    else:
                        hids = eng_all[pos_start_tok:pos_start_tok + M_loc, d["eng_idx"], :]
                        ew_rows = d["eng_ew"][hids]
                    for Li_next in _eng_layers:
                        if Li_next > L and Li_next not in _eng_futs:
                            _kick_eng_pk(Li_next); break
                    self.eng_ew_u8[:M_loc] = ew_rows.reshape(M_loc, 6144)
                    self.eng_es_u8[:M_loc] = d["eng_es"][hids].reshape(M_loc, 192)
                    if M_pad > M_loc: self.x_bf[M_loc * 6144:M_pad * 6144] = 0
                    w_e, r_e, k_e = sw["eng_wkv"]
                    g.launch("k_engram_deq_bf16", (192, M_loc, 1), (32, 1, 1), [self.eng_ew_u8, self.eng_es_u8, self.x_bf, M_loc]); g.barrier()
                    g.launch("k_wmma_fp8_gemm", ((r_e + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w_e, self.eng_kv_full, M_pad, r_e, k_e]); g.barrier()
                    g.launch("k_engram_gate_batch", (hc, M_loc, 1), (256, 1, 1), [self.h0, self.eng_kv_full, self.eng_qk_gpu[L], hc, dim, eps_bits, _fbits(dim ** -0.5)]); g.barrier()
                    T["engram"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                self._gpu_hc_mix(self.h0, self.hc_attn_bf[L], d["hc_attn_scale"], d["hc_attn_base"], self.pre0, self.pre1, self.x_f32, M_loc, M_pad)
                T["hc"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                ct, st = m.rope_cmp if d["ratio"] > 0 else m.rope_win
                g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()

                # Per-request ratio=2 Compressor (L=2, 8, 14) on GPU + tiny slot sync
                if d["has_comp"] and d["ratio"] == 2:
                    self._wmma_bf16(d["comp_wkv"], hd, dim, self.xn_f32, self.dsa_ckv, M_pad)
                    self._wmma_bf16(d["comp_wgate"], hd, dim, self.xn_f32, self.dsa_csc, M_pad)
                    if n_pairs_loc > 0:
                        self.cm_k0_p[:n_pairs_loc] = k0_arr
                        self.cm_s0_p[:n_pairs_loc] = s0_arr
                        self.cm_ti[:n_pairs_loc] = ti_arr
                        g.launch("k_comp_merge2_multi", ((hd + 255) // 256, n_pairs_loc, 1), (256, 1, 1),
                                 [self.cm_k0_p, self.cm_s0_p, self.dsa_ckv, self.dsa_csc, self.cm_ti, self.kv_f32, hd]); g.barrier()
                        g.launch("k_rmsnorm", (n_pairs_loc, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
                        np_pad = ((n_pairs_loc + 127) // 128) * 128
                        if np_pad > n_pairs_loc:
                            g.launch("k_zero_f32", (((np_pad - n_pairs_loc) * hd + 1023) // 1024, 1, 1), (256, 1, 1), [self.kvn_f32[n_pairs_loc:], (np_pad - n_pairs_loc) * hd]); g.barrier()
                        self._wmma_bf16(d["idx_wk"], ihd, hd, self.kvn_f32, self.dsa_ik, np_pad)
                        g.launch("k_rmsnorm", (n_pairs_loc, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], self.dsa_ikn, ihd, eps_bits]); g.barrier()
                        self.dsa_pos[:n_pairs_loc] = pp_arr
                        g.launch("k_rope_multi", (1, n_pairs_loc, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.dsa_pos, 0])
                        g.launch("k_rope_multi", (1, n_pairs_loc, 1), (32, 1, 1), [self.dsa_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.dsa_pos, 0]); g.barrier()
                        g.launch("k_quant_fp4_512", (n_pairs_loc, 1, 1), (128, 1, 1), [self.kvn_f32, self.dsa_ckv_fp4, 0])
                        g.launch("k_quant_mxfp4_128", (n_pairs_loc, 1, 1), (32, 1, 1), [self.dsa_ikn, self.dsa_ik_q, self.dsa_ik_s, 0])
                    g.finish()
                    # Sync per-request compressed KV + odd leftovers to ALL K slots across both ranks
                    if n_pairs_max > 0:
                        c_tx = np.zeros((n_pairs_max, 356), dtype=np.uint8)
                        if n_pairs_loc > 0:
                            c_tx[:n_pairs_loc, :288] = self.dsa_ckv_fp4[:n_pairs_loc]
                            c_tx[:n_pairs_loc, 288:352] = self.dsa_ik_q[:n_pairs_loc]
                            c_tx[:n_pairs_loc, 352:356] = self.dsa_ik_s[:n_pairs_loc]
                        c_rx = np.empty_like(c_tx)
                        self._exchange_fast(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=900 + L)
                        for rng_s, buf_s in ((r_loc, c_tx), (r_peer, c_rx)):
                            pi_s = 0
                            for r in rng_s:
                                np_r = lens[r] // 2
                                if np_r > 0:
                                    slots[r].comp_kv[L][:np_r] = buf_s[pi_s:pi_s + np_r, :288]
                                    slots[r].idx_k[L][:np_r] = buf_s[pi_s:pi_s + np_r, 288:352]
                                    slots[r].idx_ks[L][:np_r] = buf_s[pi_s:pi_s + np_r, 352:356]
                                    pi_s += np_r
                    n_odd_max = max(sum(lens[r] & 1 for r in r0_rng), sum(lens[r] & 1 for r in r1_rng))
                    if n_odd_max > 0:
                        st_tx = np.zeros((n_odd_max, 2 * hd), dtype=np.float32)
                        oi = 0
                        for r, (uo, nt_r, _, _) in zip(r_loc, loc_specs):
                            if nt_r & 1:
                                st_tx[oi, :hd] = self.dsa_ckv[uo + nt_r - 1]
                                st_tx[oi, hd:] = self.dsa_csc[uo + nt_r - 1]
                                oi += 1
                        st_rx = np.empty_like(st_tx)
                        self._exchange_fast(memoryview(st_tx).cast("B"), memoryview(st_rx).cast("B"), tag=920 + L)
                        for rng_s, buf_s in ((r_loc, st_tx), (r_peer, st_rx)):
                            oi = 0
                            for r in rng_s:
                                if lens[r] & 1:
                                    slots[r].comp_kv_st[L][0] = buf_s[oi, :hd]
                                    slots[r].comp_sc_st[L][0] = buf_s[oi, hd:]
                                    oi += 1
                    sp_comp_kv = self.dsa_ckv_fp4; sp_idx_k = self.dsa_ik_q; sp_idx_ks = self.dsa_ik_s
                    self._comp_bf_key = None
                    _dsa_built_cmp = False

                # WKV + per-request RoPE + tail win_kv slot sync (ZERO cross-rank halo!)
                self._wmma_fp8(d["wkv"], self.xn_f32, self.kv_f32, M_pad)
                g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.kv_f32, d["kv_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
                g.launch("k_rope_multi", (1, M_loc, 1), (32, 1, 1), [self.kvn_f32, ct, st, 1, hd, hp["rope_dim"], self.pk_pos_enc, 0])
                g.finish()
                # Pack local tail win_kv & exchange so both ranks populate all K slots' win_kv[L]
                ta = time.perf_counter()
                wi = 0
                for r, (uo, nt_r, _, _) in zip(r_loc, loc_specs):
                    nw = min(nt_r, win)
                    win_tx[wi:wi + nw] = self.kvn_f32[uo + nt_r - nw:uo + nt_r]
                    self._scatter_win_kv(slots[r].win_kv[L], win_tx[wi:wi + nw], nt_r, win)
                    wi += nw
                self._exchange_fast(memoryview(win_tx).cast("B"), memoryview(win_rx).cast("B"), tag=940 + L)
                wi = 0
                for r in r_peer:
                    nt_r = lens[r]; nw = min(nt_r, win)
                    self._scatter_win_kv(slots[r].win_kv[L], win_rx[wi:wi + nw], nt_r, win)
                    wi += nw
                dt_ws = time.perf_counter() - ta
                T["allred"] += dt_ws

                # Local Block-Diagonal Causal Attention (64 heads, ZERO cross-rank halo!)
                woa_w = sw["wo_a"][0]; wob_w, wob_n, wob_k = sw["wo_b"]
                for ub_i, (u0, um, ub_specs) in enumerate(sp_ubs):
                    upad = ((um + 127) // 128) * 128
                    x_u = self.xn_f32[u0:u0 + upad]; sub_u = self.sub_f32[u0:u0 + upad]
                    self._wmma_fp8(d["wq_a"], x_u, self.qr_f32, upad)
                    g.launch("k_rmsnorm", (um, 1, 1), (256, 1, 1), [self.qr_f32, d["q_norm"], self.qrn_f32, ql, eps_bits]); g.barrier()
                    self._wmma_fp8(sw["wq_b"], self.qrn_f32, self.sp_q, upad)
                    g.launch("k_rope_multi", (nh, um, 1), (32, 1, 1), [self.sp_q, ct, st, nh, hd, hp["rope_dim"], self.pk_pos_enc[u0:], 0]); g.barrier()
                    use_c = (d["ratio"] > 0 and sp_comp_kv is not None)
                    reuse_ok = (n_sp_ub == 1) and (_dsa_built_cmp if use_c else _dsa_built_swa)
                    self._packed_dsa_attn(
                        L, d, self.sp_q, self.kvn_f32[u0:], sw["attn_sink"], self.sp_ao, x_u, self.qrn_f32, um, nh,
                        ub_specs, sp_comp_kv if use_c else None, sp_idx_k if use_c else None, sp_idx_ks if use_c else None,
                        sp_cand[ub_i], sp_topk[ub_i], need_sync=(n_sp_ub > 1), reuse_idxs=reuse_ok, is_dec=False,
                    )
                    if use_c: _dsa_built_cmp = True
                    else: _dsa_built_swa = True
                    g.launch("k_rope_multi", (nh, um, 1), (32, 1, 1), [self.sp_ao, ct, st, nh, hd, hp["rope_dim"], self.pk_pos_enc[u0:], 1]); g.barrier()
                    g.launch("k_f32_to_bf16", ((upad * nh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.sp_ao, self.sp_ao_bf, upad * nh * hd]); g.barrier()
                    g.launch("k_wmma_fp8_v2_grp4", (ol // 128, (upad + 63) // 64, og), (256, 1, 1), [self.sp_ao_bf, woa_w, self.sp_woa, upad, og]); g.barrier()
                    g.launch("k_f32_to_bf16", ((upad * wob_k + 511) // 512, 1, 1), (256, 1, 1), [self.sp_woa, self.x_bf, upad * wob_k]); g.barrier()
                    if (upad % 128 == 0) and (wob_n % 128 == 0):
                        g.launch("k_wmma_fp8_gemm", (wob_n // 128, upad // 128, 1), (256, 1, 1), [self.x_bf, wob_w, sub_u, upad, wob_n, wob_k])
                    else:
                        g.launch("k_wmma_fp8_v2", ((wob_n + 127) // 128, (upad + 63) // 64, 1), (256, 1, 1), [self.x_bf, wob_w, sub_u, upad, wob_n, wob_k])
                    if n_sp_ub > 1:
                        g.finish()
                    else:
                        g.barrier()
                T["attn"] += time.perf_counter() - t0 - dt_ws

                # Local HC post(attn) + HC mix(ffn) + ffn_norm + gate + Shared Expert
                t0 = time.perf_counter()
                g.launch("k_hc_batch_post", ((dim + 255) // 256, M_loc, 1), (256, 1, 1), [self.sub_f32, self.h0, self.post_b, self.comb_b, self.h1, dim]); g.barrier()
                self._gpu_hc_mix(self.h1, self.hc_ffn_bf[L], d["hc_ffn_scale"], d["hc_ffn_base"], self.pre1, self.pre0, self.x_f32, M_loc, M_pad)
                T["hc"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d["ffn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()
                g.launch("k_f32_to_bf16", ((M_pad * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_bf_tx, M_pad * dim]); g.barrier()
                g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, d["gate_w"], self.gate_f32, M_pad, hp["n_routed"], dim])
                fence_g = g.submit()
                w1, n1, k1 = sw["sh_w1"]; w3, n3, k3 = sw["sh_w3"]; w2, n2, k2 = sw["sh_w2"]
                if (M_pad % 128 == 0) and (n1 % 128 == 0) and (n2 % 128 == 0):
                    g.launch("k_wmma_fp8_gemm", (n1 // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, w1, self.sp_sh1, M_pad, n1, k1])
                    g.launch("k_wmma_fp8_gemm", (n3 // 128, M_pad // 128, 1), (256, 1, 1), [self.sp_xn_bf_tx, w3, self.sp_sh3, M_pad, n3, k3]); g.barrier()
                else:
                    g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w1, self.sp_sh1, M_pad, n1, k1])
                    g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w3, self.sp_sh3, M_pad, n3, k3]); g.barrier()
                g.launch("k_swiglu", ((M_pad * inter + 255) // 256, 1, 1), (256, 1, 1), [self.sp_sh1, self.sp_sh3, self.sp_sha, M_pad * inter, lim_bits, _fbits(1.0)]); g.barrier()
                g.launch("k_f32_to_bf16", ((M_pad * inter + 511) // 512, 1, 1), (256, 1, 1), [self.sp_sha, self.e_ha_bf, M_pad * inter]); g.barrier()
                if (M_pad % 128 == 0) and (n2 % 128 == 0):
                    g.launch("k_wmma_fp8_gemm", (n2 // 128, M_pad // 128, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
                else:
                    g.launch("k_wmma_fp8_v2", ((n2 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
                g._kick(); g.wait(fence_g)
                T["ffn_sh"] += time.perf_counter() - t0

                # EP=2 MoE Exchange 1 (in parallel with Shared Expert on GPU!)
                ta = time.perf_counter()
                gl = self.gate_f32[:M_loc]
                sp_g = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
                sc_g = np.sqrt(sp_g)
                top_e_loc = np.argpartition(-(sc_g + d["gate_b"][None, :]), n_act - 1, axis=-1)[:, :n_act].astype(np.int32)
                tw_loc = np.take_along_axis(sc_g, top_e_loc, axis=-1)
                tw_loc = ((tw_loc / (np.sum(tw_loc, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]).astype(np.float32)
                self.sp_rt_tx[:M_loc * n_act * 4] = top_e_loc.view(np.uint8).reshape(-1)
                self.sp_rt_tx[ex_te_bytes:ex_te_bytes + M_loc * n_act * 4] = tw_loc.view(np.uint8).reshape(-1)
                self._exchange_fast(xn_tx_mv, xn_rx_mv, tag=960 + L)
                self._exchange_fast(rt_tx_mv, rt_rx_mv, tag=980 + L)
                T["allred"] += time.perf_counter() - ta

                rx_te = np.frombuffer(self.sp_rt_rx, dtype=np.int32, count=M_peer * n_act, offset=0).reshape(M_peer, n_act)
                rx_tw = np.frombuffer(self.sp_rt_rx, dtype=np.float32, count=M_peer * n_act, offset=ex_te_bytes).reshape(M_peer, n_act)
                if m.rank == 0:
                    top_e_all = np.concatenate([top_e_loc, rx_te], axis=0)
                    tw_all = np.concatenate([tw_loc, rx_tw], axis=0)
                    g.launch("k_copy_slot_batch", (20, M0, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_all, 0, 0x7fffffff, dim])
                    g.launch("k_bf16_to_f32", ((M1 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_rx_bf, self.sp_xn_all[M0:], M1 * dim])
                else:
                    top_e_all = np.concatenate([rx_te, top_e_loc], axis=0)
                    tw_all = np.concatenate([rx_tw, tw_loc], axis=0)
                    g.launch("k_bf16_to_f32", ((M0 * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_rx_bf, self.sp_xn_all, M0 * dim])
                    g.launch("k_copy_slot_batch", (20, M1, 1), (256, 1, 1), [self.xn_f32, self.sp_xn_all[M0:], 0, 0x7fffffff, dim])
                g.launch("k_zero_f32", ((M_full * dim + 1023) // 1024, 1, 1), (256, 1, 1), [self.sp_moe_all, M_full * dim]); g.barrier()

                flat_t = np.repeat(np.arange(M_full, dtype=np.int32), n_act)
                flat_e = top_e_all.reshape(-1)
                if getattr(m, "_pop_accum", None) is not None:
                    np.add.at(m._pop_accum[L], flat_e, 1.0)
                flat_w = tw_all.reshape(-1)
                u_all, inv_idx, cnt_all = np.unique(flat_e, return_inverse=True, return_counts=True)
                by_w = np.argsort(-cnt_all, kind="stable")
                load = [0.0, 0.0]; e_owner = np.empty(len(u_all), dtype=np.int8); ho_L = m.hot_owner[L]
                strict_own = getattr(m, "_strict_owners", False)
                for idx_u in by_w.tolist():
                    eid = int(u_all[idx_u]); w_cost = 18.0 + float(cnt_all[idx_u]) * 0.25
                    pref = int(ho_L[eid]); pref = pref if pref >= 0 else (eid & 1); other = 1 - pref
                    r_pick = pref if (strict_own or load[pref] <= load[other] * 1.15) else other
                    e_owner[idx_u] = r_pick; load[r_pick] += w_cost
                mask = e_owner[inv_idx] == m.rank
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]
                if len(le):
                    self._run_moe_local(L, le, lt, lw, M_full, self.sp_xn_all, self.sp_moe_all, lim_bits, T, finish_out=False)

                tg_f0 = time.perf_counter()
                g.launch("k_add_scaled", ((M_loc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_moe_all[pos_start_tok:], _fbits(1.0), M_loc * dim])
                g.launch("k_f32_to_bf16", ((M_peer * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_moe_all[peer_start_tok:], self.sp_tx_bf, M_peer * dim])
                g.finish()
                T["moe"] += time.perf_counter() - tg_f0

                ta = time.perf_counter()
                nb_m = M_max * dim * 2
                self._exchange_fast(memoryview(self.sp_tx_bf).cast("B")[:nb_m], memoryview(self.sp_rx_bf).cast("B")[:nb_m], tag=1000 + L)
                g.launch("k_f32_to_bf16", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_tx_bf, M_loc * dim]); g.barrier()
                a_bf, b_bf = (self.sp_tx_bf, self.sp_rx_bf) if m.rank == 0 else (self.sp_rx_bf, self.sp_tx_bf)
                g.launch("k_bf16_add_f32", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [a_bf, b_bf, self.sub_f32, M_loc * dim]); g.barrier()
                T["allred"] += time.perf_counter() - ta

                t0 = time.perf_counter()
                g.launch("k_hc_batch_post", ((dim + 255) // 256, M_loc, 1), (256, 1, 1), [self.sub_f32, self.h1, self.post_b, self.comb_b, self.h0, dim]); g.barrier()
                T["hc"] += time.perf_counter() - t0

            # ---- CED Transition at Layer 20 (packed across all K requests!) ----
            t0 = time.perf_counter()
            d20 = m.layers[enc_layers]
            g.launch("k_hc_batch_pre", ((dim + 255) // 256, M_loc, 1), (256, 1, 1), [self.h0, self.pre0, self.x_f32, dim]); g.barrier()
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.x_f32, d20["attn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()
            self._wmma_bf16(d20["comp_wkv"], hd, dim, self.xn_f32, self.kv_f32, M_pad)
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.kv_f32, d20["comp_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
            self._wmma_bf16(d20["idx_wk"], ihd, hd, self.kvn_f32, self.sp_idx_k, M_pad)
            g.launch("k_rmsnorm", (M_loc, 1, 1), (256, 1, 1), [self.sp_idx_k, d20["idx_knorm"], self.sp_idx_kn, ihd, eps_bits]); g.barrier()
            self.dsa_pos[:M_loc] = pos_loc_np
            g.launch("k_rope_multi", (1, M_loc, 1), (32, 1, 1), [self.sp_idx_kn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.dsa_pos, 0])
            g.launch("k_rope_multi", (1, M_loc, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.dsa_pos, 0]); g.barrier()
            g.launch("k_quant_fp4_512", (M_loc, 1, 1), (128, 1, 1), [self.kvn_f32, self.dsa_ckv_fp4, 0])
            g.launch("k_quant_mxfp4_128", (M_loc, 1, 1), (32, 1, 1), [self.sp_idx_kn, self.dsa_ik_q, self.dsa_ik_s, 0])
            g.finish()

            c_tx = np.zeros((M_max, 356), dtype=np.uint8)
            c_tx[:M_loc, :288] = self.dsa_ckv_fp4[:M_loc]
            c_tx[:M_loc, 288:352] = self.dsa_ik_q[:M_loc]
            c_tx[:M_loc, 352:356] = self.dsa_ik_s[:M_loc]
            c_rx = np.empty_like(c_tx)
            self._exchange_fast(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=1030)
            b0, b1 = (c_tx, c_rx) if m.rank == 0 else (c_rx, c_tx)
            self.pk_l20_ckv[:M0] = b0[:M0, :288]; self.pk_l20_ckv[M0:M_full] = b1[:M1, :288]
            self.pk_l20_ik[:M0]  = b0[:M0, 288:352]; self.pk_l20_ik[M0:M_full] = b1[:M1, 288:352]
            self.pk_l20_iks[:M0] = b0[:M0, 352:356]; self.pk_l20_iks[M0:M_full] = b1[:M1, 352:356]
            for r in range(K):
                o0 = offs[r]; L_r = lens[r]
                slots[r].comp_kv[enc_layers][:L_r] = self.pk_l20_ckv[o0:o0 + L_r]
                slots[r].idx_k[enc_layers][:L_r] = self.pk_l20_ik[o0:o0 + L_r]
                slots[r].idx_ks[enc_layers][:L_r] = self.pk_l20_iks[o0:o0 + L_r]

            # Gather last min(L_r, win) tokens' h0 + pre0 for each local request and exchange -> BOTH ranks hold ALL M_dec!
            n_dec = [min(L_r, win) for L_r in lens]
            M_dec0 = sum(n_dec[r] for r in r0_rng)
            M_dec1 = sum(n_dec[r] for r in r1_rng)
            M_dec = M_dec0 + M_dec1
            M_dec_max = max(M_dec0, M_dec1)
            row_h_f32 = hc * dim + hc
            ht_tx = np.zeros((M_dec_max, row_h_f32), dtype=np.float32)
            di = 0
            for r, (uo, nt_r, _, _) in zip(r_loc, loc_specs):
                nd = n_dec[r]
                ht_tx[di:di + nd, :hc * dim] = self.h0[uo + nt_r - nd:uo + nt_r].reshape(nd, hc * dim)
                ht_tx[di:di + nd, hc * dim:] = self.pre0[uo + nt_r - nd:uo + nt_r]
                di += nd
            ht_rx = np.empty_like(ht_tx)
            self._exchange_fast(memoryview(ht_tx).cast("B"), memoryview(ht_rx).cast("B"), tag=1031)
            h0_src0, h0_src1 = (ht_tx, ht_rx) if m.rank == 0 else (ht_rx, ht_tx)
            self.h0[:M_dec0] = h0_src0[:M_dec0, :hc * dim].reshape(M_dec0, hc, dim)
            self.pre0[:M_dec0] = h0_src0[:M_dec0, hc * dim:]
            self.h0[M_dec0:M_dec] = h0_src1[:M_dec1, :hc * dim].reshape(M_dec1, hc, dim)
            self.pre0[M_dec0:M_dec] = h0_src1[:M_dec1, hc * dim:]
            M_dec_pad = ((M_dec + 127) // 128) * 128
            if M_dec_pad > M_dec: self.h0[M_dec:M_dec_pad] = 0.0
            T["attn"] += time.perf_counter() - t0
            self._comp_bf_key = None
            start_L = enc_layers
        else:
            # Non-SP packed fallback (world==1 or M_full < 256): run TP=2 packed layers 0..19 -> CED -> 20..39
            n_dec = [min(L_r, win) for L_r in lens]
            M_dec = sum(n_dec)
            M_pad = ((M_full + 127) // 128) * 128
            emb = (m.embed_u16[flat_toks].astype(np.uint32) << 16).view(np.float32)
            self.h0[:M_full] = emb[:, None, :]
            if M_pad > M_full: self.h0[M_full:M_pad] = 0.0
            self.pre0[:M_full] = 0.0; self.pre0[:M_full, 0] = 1.0
            M_dec = M_full; M_dec_pad = M_pad
            n_dec = list(lens)
            start_L = 0

        # ---- Decoder Loop (L = start_L .. 39, TP=2 on ALL M_dec tokens!) ----
        dec_offs = []
        dec_pos0 = []
        cur_d = 0
        pos_dec_np = np.empty(M_dec, dtype=np.uint32)
        for r in range(K):
            nd = n_dec[r]; p0_r = lens[r] - nd
            dec_offs.append(cur_d); dec_pos0.append(p0_r)
            pos_dec_np[cur_d:cur_d + nd] = np.arange(p0_r, lens[r], dtype=np.uint32)
            cur_d += nd

        U_d = min(self.ubatch_size, M_dec_pad)
        dec_ubs = []
        cur_u = []; cur_um = 0
        for r in range(K):
            nd = n_dec[r]; spc = (dec_offs[r], nd, dec_pos0[r], offs[r])
            if cur_u and cur_um + nd > U_d:
                dec_ubs.append((cur_u[0][0], cur_um, [(x[0] - cur_u[0][0], x[1], x[2], x[3]) for x in cur_u]))
                cur_u = []; cur_um = 0
            cur_u.append(spc); cur_um += nd
        if cur_u:
            dec_ubs.append((cur_u[0][0], cur_um, [(x[0] - cur_u[0][0], x[1], x[2], x[3]) for x in cur_u]))
        n_dec_ub = len(dec_ubs)
        dec_cand = [[None] * ub[1] for ub in dec_ubs]
        dec_topk = [[np.empty(0, np.int32) for _ in range(ub[1])] for ub in dec_ubs]
        dec_idxs_cache = [[None, None] for _ in dec_ubs] if n_dec_ub > 1 else None
        _dec_dsa_built = False

        # Alias pk_cap_h[0..2] inside self.sp_q (100% dead after L19 -> 0 bytes extra GPU RAM!)
        do_ds = bool(use_ds and m.dspark is not None and m.dspark.loaded and all(sl.ds_win_kv for sl in slots))
        self.pk_pos_dec[:M_dec] = pos_dec_np
        _pk_cap_owned = False
        if do_ds:
            if use_sp and self.sp_q.size >= 3 * M_dec * dim:
                sq_flat = self.sp_q.reshape(-1)
                pk_cap_h = [sq_flat[i * M_dec * dim:(i + 1) * M_dec * dim].reshape(M_dec, dim) for i in range(3)]
            else:
                pk_cap_h = [g.alloc((M_dec, dim), np.float32, MEM_CACHED) for _ in range(3)]
                _pk_cap_owned = True
        else:
            pk_cap_h = None

        enc_comp_kv = None; enc_idx_k = None; enc_idx_ks = None
        for L in range(start_L, len(m.layers)):
            d = m.layers[L]
            is_dec_L = (L >= enc_layers)
            if do_ds and L in (37, 38, 39):
                g.launch("k_hc_mean", ((dim + 255) // 256, M_dec, 1), (256, 1, 1), [self.h0, pk_cap_h[L - 37], dim]); g.barrier()

            # Non-SP CED transition if start_L == 0 and L == enc_layers
            if L == enc_layers and start_L == 0:
                t0 = time.perf_counter()
                g.launch("k_hc_batch_pre", ((dim + 255) // 256, M_dec, 1), (256, 1, 1), [self.h0, self.pre0, self.x_f32, dim]); g.barrier()
                g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()
                self._wmma_bf16(d["comp_wkv"], hd, dim, self.xn_f32, self.kv_f32, M_dec_pad)
                g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
                self._wmma_bf16(d["idx_wk"], ihd, hd, self.kvn_f32, self.dsa_ik, M_dec_pad)
                g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], self.dsa_ikn, ihd, eps_bits]); g.barrier()
                self.dsa_pos[:M_dec] = pos_dec_np
                g.launch("k_rope_multi", (1, M_dec, 1), (32, 1, 1), [self.dsa_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.dsa_pos, 0])
                g.launch("k_rope_multi", (1, M_dec, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.dsa_pos, 0]); g.barrier()
                g.launch("k_quant_fp4_512", (M_dec, 1, 1), (128, 1, 1), [self.kvn_f32, self.pk_l20_ckv, 0])
                g.launch("k_quant_mxfp4_128", (M_dec, 1, 1), (32, 1, 1), [self.dsa_ikn, self.pk_l20_ik, self.pk_l20_iks, 0])
                g.finish()
                for r in range(K):
                    o0 = offs[r]; L_r = lens[r]
                    slots[r].comp_kv[enc_layers][:L_r] = self.pk_l20_ckv[o0:o0 + L_r]
                    slots[r].idx_k[enc_layers][:L_r] = self.pk_l20_ik[o0:o0 + L_r]
                    slots[r].idx_ks[enc_layers][:L_r] = self.pk_l20_iks[o0:o0 + L_r]
                self._comp_bf_key = None
                _dec_dsa_built = False
                if dec_idxs_cache is not None:
                    for _ic in dec_idxs_cache: _ic[0] = None; _ic[1] = None
                T["attn"] += time.perf_counter() - t0

            if d["has_engram"]:
                t0 = time.perf_counter()
                hids = eng_all[:, d["eng_idx"], :]
                self.eng_ew_u8[:M_dec] = m._engram_fetch_rows(d, hids, tag=1050 + L).reshape(M_dec, 6144)
                self.eng_es_u8[:M_dec] = d["eng_es"][hids].reshape(M_dec, 192)
                if M_dec_pad > M_dec: self.x_bf[M_dec * 6144:M_dec_pad * 6144] = 0
                w_e, r_e, k_e = d["eng_wkv"]
                g.launch("k_engram_deq_bf16", (192, M_dec, 1), (32, 1, 1), [self.eng_ew_u8, self.eng_es_u8, self.x_bf, M_dec]); g.barrier()
                g.launch("k_wmma_fp8_gemm", ((r_e + 127) // 128, M_dec_pad // 128, 1), (256, 1, 1), [self.x_bf, w_e, self.eng_kv, M_dec_pad, r_e, k_e]); g.finish()
                if m.world == 1:
                    kv_gpu = self.eng_kv
                else:
                    loc = self.eng_kv.reshape(-1)[:M_dec * r_e].reshape(M_dec, r_e)
                    ex_n = m.eng_ex_n
                    tx_u16 = np.zeros((M_dec, ex_n), dtype=np.uint16); tx_u16[:, :r_e] = (loc.view(np.uint32) >> 16).astype(np.uint16)
                    rx_u16 = np.empty((M_dec, ex_n), dtype=np.uint16)
                    self._exchange_fast(memoryview(tx_u16).cast("B"), memoryview(rx_u16).cast("B"), tag=1060 + L)
                    rx_f = (rx_u16.astype(np.uint32) << 16).view(np.float32); loc_f = (tx_u16[:, :r_e].astype(np.uint32) << 16).view(np.float32)
                    if m.rank == 0:
                        self.eng_kv_full[:M_dec, :ex_n] = loc_f; self.eng_kv_full[:M_dec, ex_n:] = rx_f[:, :((hc + 1) * dim - ex_n)]
                    else:
                        self.eng_kv_full[:M_dec, :ex_n] = rx_f[:, :ex_n]; self.eng_kv_full[:M_dec, ex_n:] = loc_f
                    kv_gpu = self.eng_kv_full
                g.launch("k_engram_gate_batch", (hc, M_dec, 1), (256, 1, 1), [self.h0, kv_gpu, self.eng_qk_gpu[L], hc, dim, eps_bits, _fbits(dim ** -0.5)]); g.barrier()
                T["engram"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            self._gpu_hc_mix(self.h0, self.hc_attn_bf[L], d["hc_attn_scale"], d["hc_attn_base"], self.pre0, self.pre1, self.x_f32, M_dec, M_dec_pad)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            ct, st = m.rope_cmp if d["ratio"] > 0 else m.rope_win
            g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.x_f32, d["attn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()

            # Non-SP Encoder ratio=2 compressor if start_L == 0
            if d["has_comp"] and d["ratio"] == 2:
                self._wmma_bf16(d["comp_wkv"], hd, dim, self.xn_f32, self.dsa_ckv, M_dec_pad)
                self._wmma_bf16(d["comp_wgate"], hd, dim, self.xn_f32, self.dsa_csc, M_dec_pad)
                n_p_tot = sum(L_r // 2 for L_r in lens)
                if n_p_tot > 0:
                    ckv_b = self.dsa_ckv.ctypes.data; csc_b = self.dsa_csc.ctypes.data; row_b = hd * 4; pi = 0
                    for r in range(K):
                        np_r = lens[r] // 2
                        if np_r == 0: continue
                        ev_tok = offs[r] + np.arange(0, 2 * np_r, 2, dtype=np.uint64)
                        self.cm_k0_p[pi:pi + np_r] = ckv_b + ev_tok * row_b
                        self.cm_s0_p[pi:pi + np_r] = csc_b + ev_tok * row_b
                        self.cm_ti[pi:pi + np_r] = (ev_tok + 1).astype(np.uint32)
                        self.dsa_pos[pi:pi + np_r] = np.arange(0, 2 * np_r, 2, dtype=np.uint32)
                        pi += np_r
                    g.launch("k_comp_merge2_multi", ((hd + 255) // 256, n_p_tot, 1), (256, 1, 1),
                             [self.cm_k0_p, self.cm_s0_p, self.dsa_ckv, self.dsa_csc, self.cm_ti, self.kv_f32, hd]); g.barrier()
                    g.launch("k_rmsnorm", (n_p_tot, 1, 1), (256, 1, 1), [self.kv_f32, d["comp_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
                    np_pad = ((n_p_tot + 127) // 128) * 128
                    if np_pad > n_p_tot:
                        g.launch("k_zero_f32", (((np_pad - n_p_tot) * hd + 1023) // 1024, 1, 1), (256, 1, 1), [self.kvn_f32[n_p_tot:], (np_pad - n_p_tot) * hd]); g.barrier()
                    self._wmma_bf16(d["idx_wk"], ihd, hd, self.kvn_f32, self.dsa_ik, np_pad)
                    g.launch("k_rmsnorm", (n_p_tot, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], self.dsa_ikn, ihd, eps_bits]); g.barrier()
                    g.launch("k_rope_multi", (1, n_p_tot, 1), (32, 1, 1), [self.kvn_f32, m.rope_cmp[0], m.rope_cmp[1], 1, hd, hp["rope_dim"], self.dsa_pos, 0])
                    g.launch("k_rope_multi", (1, n_p_tot, 1), (32, 1, 1), [self.dsa_ikn, m.rope_cmp[0], m.rope_cmp[1], 1, ihd, hp["rope_dim"], self.dsa_pos, 0]); g.barrier()
                    g.launch("k_quant_fp4_512", (n_p_tot, 1, 1), (128, 1, 1), [self.kvn_f32, self.dsa_ckv_fp4, 0])
                    g.launch("k_quant_mxfp4_128", (n_p_tot, 1, 1), (32, 1, 1), [self.dsa_ikn, self.dsa_ik_q, self.dsa_ik_s, 0])
                g.finish()
                pi = 0
                for r in range(K):
                    np_r = lens[r] // 2
                    if np_r > 0:
                        slots[r].comp_kv[L][:np_r] = self.dsa_ckv_fp4[pi:pi + np_r]
                        slots[r].idx_k[L][:np_r] = self.dsa_ik_q[pi:pi + np_r]
                        slots[r].idx_ks[L][:np_r] = self.dsa_ik_s[pi:pi + np_r]
                        pi += np_r
                    if lens[r] & 1:
                        slots[r].comp_kv_st[L][0] = self.dsa_ckv[offs[r] + lens[r] - 1]
                        slots[r].comp_sc_st[L][0] = self.dsa_csc[offs[r] + lens[r] - 1]
                enc_comp_kv = self.dsa_ckv_fp4; enc_idx_k = self.dsa_ik_q; enc_idx_ks = self.dsa_ik_s
                self._comp_bf_key = None
                _dec_dsa_built = False
                if dec_idxs_cache is not None:
                    for _ic in dec_idxs_cache: _ic[0] = None; _ic[1] = None

            self._wmma_fp8(d["wkv"], self.xn_f32, self.kv_f32, M_dec_pad)
            g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.kv_f32, d["kv_norm"], self.kvn_f32, hd, eps_bits]); g.barrier()
            g.launch("k_rope_multi", (1, M_dec, 1), (32, 1, 1), [self.kvn_f32, ct, st, 1, hd, hp["rope_dim"], self.pk_pos_dec, 0])
            g.finish()
            # Scatter kvn_f32 into every slot's win_kv[L]
            for r in range(K):
                nd = n_dec[r]; d0 = dec_offs[r]
                nw = min(nd, win)
                self._scatter_win_kv(slots[r].win_kv[L], self.kvn_f32[d0 + nd - nw:d0 + nd], lens[r], win)

            woa_w, woa_r, woa_k = d["wo_a"]
            s_ckv = self.pk_l20_ckv if is_dec_L else enc_comp_kv
            s_ik  = self.pk_l20_ik  if is_dec_L else enc_idx_k
            s_iks = self.pk_l20_iks if is_dec_L else enc_idx_ks
            for ub_i, (u0, um, ub_specs) in enumerate(dec_ubs):
                upad = ((um + 127) // 128) * 128
                x_u = self.xn_f32[u0:u0 + upad]; sub_u = self.sub_f32[u0:u0 + upad]
                self._wmma_fp8(d["wq_a"], x_u, self.qr_f32, upad)
                g.launch("k_rmsnorm", (um, 1, 1), (256, 1, 1), [self.qr_f32, d["q_norm"], self.qrn_f32, ql, eps_bits]); g.barrier()
                self._wmma_fp8(d["wq_b"], self.qrn_f32, self.q_f32, upad)
                g.launch("k_rope_multi", (lnh, um, 1), (32, 1, 1), [self.q_f32, ct, st, lnh, hd, hp["rope_dim"], self.pk_pos_dec[u0:], 0]); g.barrier()
                # If non-SP Encoder ratio=2, c_off in ub_specs should be pair offset; for Decoder ratio=1, c_off is token offset offs[r]
                if not is_dec_L and d["ratio"] == 2:
                    c_p = 0; adj_specs = []
                    for uo_s, nt_s, p0_s, co_s in ub_specs:
                        # compute pair offset for request starting at offs[r]==co_s
                        r_i = offs.index(co_s)
                        adj_specs.append((uo_s, nt_s, p0_s, sum(lens[j] // 2 for j in range(r_i))))
                    cur_specs = adj_specs
                else:
                    cur_specs = ub_specs
                self._packed_dsa_attn(
                    L, d, self.q_f32, self.kvn_f32[u0:], d["attn_sink"], self.ao_f32, x_u, self.qrn_f32, um, lnh,
                    cur_specs, s_ckv, s_ik, s_iks, dec_cand[ub_i], dec_topk[ub_i],
                    need_sync=(n_dec_ub > 1), reuse_idxs=(_dec_dsa_built and n_dec_ub == 1 and is_dec_L), is_dec=is_dec_L,
                    idxs_cache=(dec_idxs_cache[ub_i] if (dec_idxs_cache is not None and is_dec_L) else None),
                )
                if is_dec_L: _dec_dsa_built = True
                g.launch("k_rope_multi", (lnh, um, 1), (32, 1, 1), [self.ao_f32, ct, st, lnh, hd, hp["rope_dim"], self.pk_pos_dec[u0:], 1]); g.barrier()
                g.launch("k_f32_to_bf16", ((upad * lnh * hd + 511) // 512, 1, 1), (256, 1, 1), [self.ao_f32, self.ao_bf, upad * lnh * hd]); g.barrier()
                g.launch("k_wmma_fp8_v2_grp4", (ol // 128, (upad + 63) // 64, log_), (256, 1, 1), [self.ao_bf, woa_w, self.woa_f32, upad, log_])
                g.barrier()
                self._wmma_fp8(d["wo_b"], self.woa_f32, sub_u, upad)
                if n_dec_ub > 1:
                    g.finish()
            T["attn"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            self._gpu_bf16_allreduce(self.sub_f32, M_dec, dim, tag=1100 + L * 4)
            T["allred"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M_dec, 1), (256, 1, 1), [self.sub_f32, self.h0, self.post_b, self.comb_b, self.h1, dim]); g.barrier()
            self._gpu_hc_mix(self.h1, self.hc_ffn_bf[L], d["hc_ffn_scale"], d["hc_ffn_base"], self.pre1, self.pre0, self.x_f32, M_dec, M_dec_pad)
            T["hc"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_rmsnorm", (M_dec, 1, 1), (256, 1, 1), [self.x_f32, d["ffn_norm"], self.xn_f32, dim, eps_bits]); g.barrier()
            g.launch("k_f32_to_bf16", ((M_dec_pad * dim + 511) // 512, 1, 1), (256, 1, 1), [self.xn_f32, self.x_bf, M_dec_pad * dim]); g.barrier()
            g.launch("k_wmma_bf16_gemm", ((hp["n_routed"] + 127) // 128, M_dec_pad // 128, 1), (256, 1, 1), [self.x_bf, d["gate_w"], self.gate_f32, M_dec_pad, hp["n_routed"], dim])
            g.barrier()
            fence_g = g.submit()
            w1, n1, k1 = d["sh_w1"]; w3, n3, k3 = d["sh_w3"]; w2, n2, k2 = d["sh_w2"]
            if (M_dec_pad % 128 == 0) and (n1 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n1 // 128, M_dec_pad // 128, 1), (256, 1, 1), [self.x_bf, w1, self.sh1_f32, M_dec_pad, n1, k1])
                g.launch("k_wmma_fp8_gemm", (n3 // 128, M_dec_pad // 128, 1), (256, 1, 1), [self.x_bf, w3, self.sh3_f32, M_dec_pad, n3, k3])
            else:
                g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, (M_dec_pad + 63) // 64, 1), (256, 1, 1), [self.x_bf, w1, self.sh1_f32, M_dec_pad, n1, k1])
                g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, (M_dec_pad + 63) // 64, 1), (256, 1, 1), [self.x_bf, w3, self.sh3_f32, M_dec_pad, n3, k3])
            g.barrier()
            n_sh_d = M_dec_pad * m.local_inter
            g.launch("k_swiglu", ((n_sh_d + 255) // 256, 1, 1), (256, 1, 1), [self.sh1_f32, self.sh3_f32, self.sha_f32, n_sh_d, lim_bits, _fbits(1.0)]); g.barrier()
            g.launch("k_f32_to_bf16", ((n_sh_d + 511) // 512, 1, 1), (256, 1, 1), [self.sha_f32, self.e_ha_bf, n_sh_d]); g.barrier()
            if (M_dec_pad % 128 == 0) and (n2 % 128 == 0):
                g.launch("k_wmma_fp8_gemm", (n2 // 128, M_dec_pad // 128, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_dec_pad, n2, k2])
            else:
                g.launch("k_wmma_fp8_v2", ((n2 + 127) // 128, (M_dec_pad + 63) // 64, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_dec_pad, n2, k2])
            g.barrier()
            g._kick(); g.wait(fence_g)
            T["ffn_sh"] += time.perf_counter() - t0

            # MoE (at final layer L==39, ONLY compute the K final tokens!)
            t0 = time.perf_counter()
            gl = self.gate_f32[:M_dec]
            sp = np.maximum(gl, 0.0) + np.log1p(np.exp(-np.abs(gl)))
            sc = np.sqrt(sp)
            top_e = np.argpartition(-(sc + d["gate_b"][None, :]), n_act - 1, axis=-1)[:, :n_act]
            tw = np.take_along_axis(sc, top_e, axis=-1)
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * hp["route_scale"]
            if L == hp["n_layers"] - 1:
                fin_rows = np.array([dec_offs[r] + n_dec[r] - 1 for r in range(K)], dtype=np.int32)
                flat_t = np.repeat(fin_rows, n_act)
                flat_e = top_e[fin_rows].reshape(-1).astype(np.int32)
                flat_w = tw[fin_rows].reshape(-1).astype(np.float32)
            else:
                flat_t = np.repeat(np.arange(M_dec, dtype=np.int32), n_act)
                flat_e = top_e.reshape(-1).astype(np.int32)
                flat_w = tw.reshape(-1).astype(np.float32)
            if getattr(m, "_pop_accum", None) is not None:
                np.add.at(m._pop_accum[L], top_e.reshape(-1), 1.0)
            if m.world == 1:
                le, lt, lw = flat_e, flat_t, flat_w
            else:
                u_all, inv_idx, cnt_all = np.unique(flat_e, return_inverse=True, return_counts=True)
                by_w = np.argsort(-cnt_all, kind="stable")
                load = [0.0, 0.0]; e_owner = np.empty(len(u_all), dtype=np.int8); ho_L = m.hot_owner[L]
                strict_own = getattr(m, "_strict_owners", False)
                for idx_u in by_w.tolist():
                    eid = int(u_all[idx_u]); w_cost = 18.0 + float(cnt_all[idx_u]) * 0.25
                    pref = int(ho_L[eid]); pref = pref if pref >= 0 else (eid & 1); other = 1 - pref
                    r_pick = pref if (strict_own or load[pref] <= load[other] * 1.15) else other
                    e_owner[idx_u] = r_pick; load[r_pick] += w_cost
                mask = e_owner[inv_idx] == m.rank
                le, lt, lw = flat_e[mask], flat_t[mask], flat_w[mask]
            if len(le):
                self._run_moe_local(L, le, lt, lw, M_dec, self.xn_f32, self.sub_f32, lim_bits, T, finish_out=True)
            else:
                T["moe"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            self._gpu_bf16_allreduce(self.sub_f32, M_dec, dim, tag=1102 + L * 4)
            T["allred"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            g.launch("k_hc_batch_post", ((dim + 255) // 256, M_dec, 1), (256, 1, 1), [self.sub_f32, self.h1, self.post_b, self.comb_b, self.h0, dim]); g.barrier()
            T["hc"] += time.perf_counter() - t0

        # ---- LM Head for ALL K final tokens (100% lossless i6 head!) ----
        batch_runner._ensure_medium()
        lg_out = batch_runner.md_logits
        for r in range(K):
            idx_f = dec_offs[r] + n_dec[r] - 1
            g.launch("k_hc_pre_buf", ((dim + 255) // 256, 1, 1), (256, 1, 1), [self.h0[idx_f], self.pre0[idx_f], m.s_x, dim]); g.barrier()
            m._rmsnorm(m.s_x, m.final_norm, m.s_xn, dim); g.barrier()
            g.launch("k_head_i6_s1_t1", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1), [m.head_i6, m.head_sc6, m.s_xn, m.s_head_ap, m.local_vocab, dim]); g.barrier()
            g.launch("k_head_thr", (1, 1, 1), (256, 1, 1), [m.s_head_ap, m.head_bd6, m.s_xn, m.s_head_thr, m.local_vocab, dim, 0]); g.barrier()
            g.launch("k_head_i6_s2", ((m.local_vocab + 3) // 4, 1, 1), (128, 1, 1), [m.head_w, m.s_xn, m.s_head_ap, m.head_bd6, m.s_head_thr, lg_out[r], m.local_vocab, dim]); g.barrier()
            if not any_sample:
                g.launch("k_argmax_batch", (1, 1, 1), (256, 1, 1), [lg_out[r], m.s_am_id[r:], m.s_am_val[r:], m.local_vocab]); g.barrier()
        g.finish()

        if not any_sample:
            first_toks = m.greedy_tokens_from_am(K)
        elif m.rank == 0:
            first_toks = m.sample_tokens_batch(lg_out, reqs, rngs)
        else:
            m._follower_sample_tokens_batch(lg_out, K)
            first_toks = []

        # Finalize slot metadata + seed DSpark in batched 64-tok chunks (~3-12 ms total!)
        for r, sl in enumerate(slots):
            sl.pos = lens[r]
            sl.tokens = list(seqs[r])
            sl.engram.history = list(seqs[r])
            sl._lk = None; sl._gate = None
        if do_ds:
            # Feed all K slots' Decoder cones (<= 128 tok each) via batched feed_main_batch in <=64-tok chunks!
            c_sl = []; c_off = []; c_na = []; c_p0 = []; c_tot = 0
            for r, sl in enumerate(slots):
                nd = n_dec[r]; d0 = dec_offs[r]; p0 = dec_pos0[r]
                pos_c = 0
                while pos_c < nd:
                    take = min(64 - c_tot, nd - pos_c)
                    c_sl.append(sl); c_off.append((d0 + pos_c, d0 + pos_c + take))
                    c_na.append(take); c_p0.append(p0 + pos_c); c_tot += take; pos_c += take
                    if c_tot >= 64:
                        m.dspark.feed_main_batch(c_sl, pk_cap_h, c_off, c_na, c_p0)
                        c_sl = []; c_off = []; c_na = []; c_p0 = []; c_tot = 0
            if c_tot > 0:
                m.dspark.feed_main_batch(c_sl, pk_cap_h, c_off, c_na, c_p0)
        if _pk_cap_owned and pk_cap_h is not None:
            g.finish()
            for arr in pk_cap_h:
                g.free(arr)

        if os.environ.get("ATHENA_PROFILE") == "1" or os.environ.get("ATHENA_PF_SUBPROF") == "1":
            dt_all = (time.perf_counter() - t_all0) * 1e3
            tot = sum(T.values())
            print(f"  [PF_PACK r={m.rank} K={K} M={M_full} Mdec={M_dec} sp={int(use_sp)}] " +
                  " | ".join(f"{k}={v*1e3:.0f}ms" for k, v in sorted(T.items(), key=lambda x: -x[1])) +
                  f" | sum={tot*1e3:.0f}ms wall={dt_all:.0f}ms ({M_full/(dt_all/1e3):.0f} tok/s)", file=sys.stderr, flush=True)
        return first_toks
