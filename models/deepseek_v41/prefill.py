"""DeepSeek-V4.1-Flash CED (Causal Encoder-Decoder) WMMA prefill on 1 or 2 Strix Halo machines.

Implements Section 2.2 & 3.2.2 of DeepSeek_V41_Tech_Report.pdf:
  - Causal Encoder (layers 0..19): runs on ALL M prompt tokens (batch / ubatch).
  - Layer 20 Global KV projection: projects all M tokens' global KV directly from H_20 (1 BF16 WMMA!).
  - Causal Decoder (layers 20..39): Decoder SWA Bounded Replay -> runs ONLY on the last min(M, 128) tokens!
    Halves total prefill FLOPs, expert reads, and network allreduce for M >> 128!
  - GPU-side BF16 allreduce (k_f32_to_bf16 -> dual-cable Thunderbolt -> k_bf16_add_f32): ZERO CPU conversion!
"""
import math, os, struct, sys, time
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

            MAX_TE = B * hp["n_act"]
            self.e_x_bf = _alloc((MAX_TE, dim), np.uint16, MEM_CACHED)
            self.e_h1 = _alloc((MAX_TE, inter), np.float32, MEM_CACHED)
            self.e_h3 = _alloc((MAX_TE, inter), np.float32, MEM_CACHED)
            self.e_ha = _alloc((MAX_TE, inter), np.float32, MEM_CACHED)
            self.e_ha_bf = _alloc((MAX_TE, inter), np.uint16, MEM_CACHED)
            self.e_out = _alloc((MAX_TE, dim), np.float32, MEM_CACHED)
            self.g_idx = _alloc(MAX_TE + 64, np.int32, MEM_CACHED)
            self.tok_map = _alloc((B, 8), np.uint32, MEM_CACHED)
            self.tok_w = _alloc((B, 8), np.float32, MEM_CACHED)
            self.tok_cnt = _alloc(B, np.uint32, MEM_CACHED)

            self.hc_attn_bf = []
            self.hc_ffn_bf = []
            for d in model.layers:
                for key, dst_list in (("hc_attn_fn", self.hc_attn_bf), ("hc_ffn_fn", self.hc_ffn_bf)):
                    src = np.asarray(d[key], np.float32)
                    w_bf = _alloc((src.shape[0], hc * dim), np.uint16, MEM_CACHED)
                    w_bf[:] = (src.view(np.uint32) >> 16).astype(np.uint16)
                    dst_list.append(w_bf)

            self.eng_ew_u8 = _alloc((B, 6144), np.uint8, MEM_CACHED)
            self.eng_es_u8 = _alloc((B, 192), np.uint8, MEM_CACHED)
            self.ao_bf = _alloc((U, lnh * hd), np.uint16, MEM_CACHED)
            self.eng_kv = _alloc((B, dim * (hc + 1)), np.float32, MEM_CACHED)
            self.eng_kv_full = _alloc((B, dim * (hc + 1)), np.float32, MEM_CACHED)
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
            self.dsa_wproj_bf = {}
            inh_w = hp["index_n_heads"]
            for L_i, d_i in enumerate(model.layers):
                if d_i["has_idx"]:
                    wp = _alloc((inh_w, dim), np.uint16, MEM_CACHED)
                    wp[:] = d_i["idx_wproj"][:inh_w]
                    self.dsa_wproj_bf[L_i] = wp
            self.eng_qk_gpu = {}
            for L_i, d_i in enumerate(model.layers):
                if d_i["has_engram"]:
                    qb = _alloc((hc, dim), np.float32, MEM_CACHED)
                    qb[:] = d_i["eng_qk"]
                    self.eng_qk_gpu[L_i] = qb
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

    def _wmma_fp8(self, wb_tup, x_f32, y_f32, M_pad, convert_x=True):
        w, N, K = wb_tup
        g = self.g
        if convert_x:
            g.launch("k_f32_to_bf16", ((M_pad * K + 511) // 512, 1, 1), (256, 1, 1), [x_f32, self.x_bf, M_pad * K])
            g.barrier()
        if M_pad <= 128 and (N % 64 == 0) and N <= 5120:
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
        m.link.exchange_bytes(tx_mv, rx_mv, tag=tag)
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
        m = self.m; g = self.g; hp = m.hp
        dim, hd, ihd = hp["dim"], hp["head_dim"], hp["index_head_dim"]
        eps_bits = _fbits(hp["norm_eps"])
        m.ensure_kv_capacity(M_full)
        # 1. Project comp_wkv & comp_wgate for local M_loc tokens
        self._wmma_bf16(d["comp_wkv"], hd, dim, xn_f32, self.dsa_ckv, M_pad)
        self._wmma_bf16(d["comp_wgate"], hd, dim, xn_f32, self.dsa_csc, M_pad)
        g.finish()
        n_pairs = M_loc // 2
        if n_pairs == 0:
            if (M_loc & 1) == 1 and (not is_sp or m.world == 1):
                d["comp_kv_st"][0] = self.dsa_ckv[M_loc - 1]
                d["comp_sc_st"][0] = self.dsa_csc[M_loc - 1]
            return
        # Softmax-weighted pair pooling (exact match with ref/model.py Compressor!)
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
        if np_pad > n_pairs: self.kvn_f32[n_pairs:np_pad] = 0.0
        self._wmma_bf16(d["idx_wk"], ihd, hd, self.kvn_f32, self.dsa_ik, np_pad)
        ik_out = self.dsa_ikn
        g.launch("k_rmsnorm", (n_pairs, 1, 1), (256, 1, 1), [self.dsa_ik, d["idx_knorm"], ik_out, ihd, eps_bits])
        g.barrier()
        # RoPE at positions (pos_start + 2*j) -> apply per pair via k_rope_multi with even positions!
        # Since compress_rope_theta uses pos = group_idx * 2, compute quickly via CPU or k_rope_multi!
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
            m.link.exchange_bytes(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=830 + L)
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
                          shared_comp_kv, shared_idx_k, shared_idx_ks, shared_cand_list, shared_topk_list):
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

        g.launch("k_wmma_mqa_2kv_batch", (nh_cur // 16, um, 1), (128, 1, 1),
                 [q_buf, kv_win_buf, shared_comp_kv, sink_buf, self.dsa_idxs, self.dsa_n_idxs, ao_buf, nh_cur, self.dsa_idx_stride, split_at, attn_scale])
        g.finish()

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

        # Causal-aware SP split: 50/50 for M <= 1024 (no indexer, equal work); 56/44 for M > 1024 (Rank 1 pays causal KV + indexer!)
        r0_frac = 0.50 if M_full <= 1024 else 0.56
        M0 = max(128, min(M_full - 128, ((int(M_full * r0_frac) + 64) // 128) * 128))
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
        for L in range(enc_layers):
            d = m.layers[L]
            sw = self._sp_weights[L]

            # 1. Local Engram (ZERO network exchange!)
            if d["has_engram"]:
                t0 = time.perf_counter()
                hids = eng_all[pos_start:pos_start + M_loc, d["eng_idx"], :]
                self.eng_ew_u8[:M_loc] = d["eng_ew"][hids].reshape(M_loc, 6144)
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
                T["engram"] += time.perf_counter() - t0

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
                self._prefill_compress_r2(L, d, self.xn_f32, M_loc, M_pad, pos_start, M_full, M0, M1, is_sp=True)
                sp_comp_kv = d["comp_kv_cache"]; sp_idx_k = d["idx_k_cache"]; sp_idx_ks = d["idx_ks_cache"]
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

            # Full-duplex 256 KB KV halo exchange (~0.25 ms!)
            ta = time.perf_counter()
            m.link.exchange_bytes(halo_tx_mv, halo_rx_mv, tag=700 + L)
            T["allred"] += time.perf_counter() - ta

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
                                           x_u, self.qrn_f32, um, pos_start + u0, nh, sp_comp_kv, sp_idx_k, sp_idx_ks, sp_cand[ub_i], sp_topk[ub_i])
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
                g.launch("k_wmma_fp8_v2", ((wob_n + 127) // 128, (upad + 63) // 64, 1), (256, 1, 1), [self.x_bf, wob_w, sub_u, upad, wob_n, wob_k])
                g.barrier()
            T["attn"] += time.perf_counter() - t0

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
            g.launch("k_wmma_fp8_v2", ((n1 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w1, self.sp_sh1, M_pad, n1, k1])
            g.launch("k_wmma_fp8_v2", ((n3 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.sp_xn_bf_tx, w3, self.sp_sh3, M_pad, n3, k3])
            g.barrier()
            g.launch("k_swiglu", ((M_pad * inter + 255) // 256, 1, 1), (256, 1, 1), [self.sp_sh1, self.sp_sh3, self.sp_sha, M_pad * inter, lim_bits, _fbits(1.0)])
            g.barrier()
            g.launch("k_f32_to_bf16", ((M_pad * inter + 511) // 512, 1, 1), (256, 1, 1), [self.sp_sha, self.e_ha_bf, M_pad * inter])
            g.barrier()
            g.launch("k_wmma_fp8_v2", ((n2 + 127) // 128, (M_pad + 63) // 64, 1), (256, 1, 1), [self.e_ha_bf, w2, self.sub_f32, M_pad, n2, k2])
            g._kick()
            g.wait(fence_g)
            T["ffn_sh"] += time.perf_counter() - t0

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
            m.link.exchange_bytes(xn_tx_mv, xn_rx_mv, tag=740 + L)
            m.link.exchange_bytes(rt_tx_mv, rt_rx_mv, tag=760 + L)
            T["allred"] += time.perf_counter() - ta

            t0 = time.perf_counter()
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
                order = np.argsort(le, kind="stable"); le, lt, lw = le[order], lt[order], lw[order]
                uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
                n_all = len(lt); self.g_idx[:n_all] = lt
                tr0 = time.perf_counter()
                slots = m._fetch_experts_parallel(L, uniq_e.tolist(), is_prefill=True, counts=counts.tolist())
                T["read"] += time.perf_counter() - tr0
                ord_t = np.argsort(lt, kind="stable"); lt_s = lt[ord_t]
                t_cnt = np.bincount(lt_s, minlength=M_full).astype(np.uint32)
                t_cnt_i = t_cnt.astype(np.int64)
                pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                t_map = np.zeros((M_full, 8), dtype=np.uint32); t_w = np.zeros((M_full, 8), dtype=np.float32)
                t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32); t_w[lt_s, pos_in_tok] = lw[ord_t]
                self.tok_cnt[:M_full] = t_cnt; self.tok_map[:M_full] = t_map; self.tok_w[:M_full] = t_w
                lt_list = lt.tolist()

                g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.sp_xn_all, self.g_idx, self.e_x_bf, dim])
                g.barrier()

                ex_b = self.e_x_bf.ctypes.data; e1_b = self.e_h1.ctypes.data; e3_b = self.e_h3.ctypes.data
                xn_b = self.sp_xn_all.ctypes.data
                for sl, s0, cnt in zip(slots, starts.tolist(), counts.tolist()):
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

                g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1), [self.e_h1, self.e_h3, self.e_ha, n_all * inter, lim_bits, _fbits(1.0)])
                g.barrier()
                g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.e_ha, self.e_ha_bf, n_all * inter])
                g.barrier()

                hab_b = self.e_ha_bf.ctypes.data; haf_b = self.e_ha.ctypes.data; eo_b = self.e_out.ctypes.data
                for sl, s0, cnt in zip(slots, starts.tolist(), counts.tolist()):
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

                g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, M_full, 1), (256, 1, 1),
                         [self.sp_moe_all, self.e_out, self.tok_map, self.tok_w, self.tok_cnt, dim])
                g.barrier()

            # Add local tokens' MoE output into sub_f32[:M_loc] + convert peer's MoE output to BF16!
            g.launch("k_add_scaled", ((M_loc * dim + 255) // 256, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_moe_all[pos_start:], _fbits(1.0), M_loc * dim])
            g.launch("k_f32_to_bf16", ((M_peer * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sp_moe_all[peer_start:], self.sp_tx_bf, M_peer * dim])
            g.finish()
            T["moe"] += time.perf_counter() - t0

            # EP=2 MoE Exchange 2: send peer's MoE partial sum (~6 ms at M=2048!)
            ta = time.perf_counter()
            nb_m = M_max * dim * 2
            m.link.exchange_bytes(memoryview(self.sp_tx_bf).cast("B")[:nb_m], memoryview(self.sp_rx_bf).cast("B")[:nb_m], tag=780 + L)
            g.launch("k_f32_to_bf16", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [self.sub_f32, self.sp_tx_bf, M_loc * dim])
            g.barrier()
            a_bf, b_bf = (self.sp_tx_bf, self.sp_rx_bf) if m.rank == 0 else (self.sp_rx_bf, self.sp_tx_bf)
            g.launch("k_bf16_add_f32", ((M_loc * dim + 511) // 512, 1, 1), (256, 1, 1), [a_bf, b_bf, self.sub_f32, M_loc * dim])
            g.barrier()
            T["allred"] += time.perf_counter() - ta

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
        m.link.exchange_bytes(memoryview(c_tx).cast("B"), memoryview(c_rx).cast("B"), tag=810)
        if m.rank == 0:
            d20["comp_kv_cache"][:M0] = c_tx[:M0, :288]; d20["comp_kv_cache"][M0:M_full] = c_rx[:M1, :288]
            d20["idx_k_cache"][:M0] = c_tx[:M0, 288:352]; d20["idx_k_cache"][M0:M_full] = c_rx[:M1, 288:352]
            d20["idx_ks_cache"][:M0] = c_tx[:M0, 352:356]; d20["idx_ks_cache"][M0:M_full] = c_rx[:M1, 352:356]
        else:
            d20["comp_kv_cache"][:M0] = c_rx[:M0, :288]; d20["comp_kv_cache"][M0:M_full] = c_tx[:M1, :288]
            d20["idx_k_cache"][:M0] = c_rx[:M0, 288:352]; d20["idx_k_cache"][M0:M_full] = c_tx[:M1, 288:352]
            d20["idx_ks_cache"][:M0] = c_rx[:M0, 352:356]; d20["idx_ks_cache"][M0:M_full] = c_tx[:M1, 352:356]

        # Send last `win=128` tokens' h0 + pre0 from Rank 1 -> Rank 0 (10.5 MB F32 exact, ~5.5 ms!)
        tail_tx = np.zeros(win * (hc * dim + hc), dtype=np.float32)
        if m.rank == 1:
            tail_tx[:win * hc * dim] = self.h0[M1 - win:M1].reshape(-1)
            tail_tx[win * hc * dim:] = self.pre0[M1 - win:M1].reshape(-1)
        tail_rx = np.empty_like(tail_tx)
        m.link.exchange_bytes(memoryview(tail_tx).cast("B"), memoryview(tail_rx).cast("B"), tag=811)
        src_t = tail_rx if m.rank == 0 else tail_tx
        self.h0[:win] = src_t[:win * hc * dim].reshape(win, hc, dim)
        self.pre0[:win] = src_t[win * hc * dim:].reshape(win, hc)
        T["attn"] += time.perf_counter() - t0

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
        m._pf_admit_left = max(0, int(os.environ.get("ATHENA_PREFILL_ADMIT", "512")))
        m.engram_hasher.reset()
        eng_all = np.stack([m.engram_hasher.step(tid) for tid in token_ids], axis=0)

        if m.world == 2 and ced and M_full >= 512:
            self._run_sp_encoder(token_ids, eng_all, T)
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
                                           x_u, self.qrn_f32, um, pos_off + u0, lnh, dsa_comp_kv, dsa_idx_k, dsa_idx_ks, dsa_cand_list[ub_i], dsa_topk_list[ub_i])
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
            w1, n1, k1 = d["sh_w1"]; w3, n3, k3 = d["sh_w3"]
            if M_pad <= 128 and (n1 % 64 == 0):
                g.launch("k_wmma_fp8_gemm_64", ((n1 + 63) // 64, (M_pad + 63) // 64, 1), (128, 1, 1), [self.x_bf, w1, self.sh1_f32, M_pad, n1, k1])
                g.launch("k_wmma_fp8_gemm_64", ((n3 + 63) // 64, (M_pad + 63) // 64, 1), (128, 1, 1), [self.x_bf, w3, self.sh3_f32, M_pad, n3, k3])
            else:
                g.launch("k_wmma_fp8_gemm", ((n1 + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w1, self.sh1_f32, M_pad, n1, k1])
                g.launch("k_wmma_fp8_gemm", ((n3 + 127) // 128, M_pad // 128, 1), (256, 1, 1), [self.x_bf, w3, self.sh3_f32, M_pad, n3, k3])
            g.barrier()
            n_sh = M_pad * m.local_inter
            g.launch("k_swiglu", ((n_sh + 255) // 256, 1, 1), (256, 1, 1), [self.sh1_f32, self.sh3_f32, self.sha_f32, n_sh, lim_bits, _fbits(1.0)])
            g.barrier()
            self._wmma_fp8(d["sh_w2"], self.sha_f32, self.sub_f32, M_pad)
            g.finish()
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
                order = np.argsort(le, kind="stable")
                le, lt, lw = le[order], lt[order], lw[order]
                uniq_e, starts, counts = np.unique(le, return_index=True, return_counts=True)
                n_all = len(lt)
                self.g_idx[:n_all] = lt
                tr0 = time.perf_counter()
                slots = m._fetch_experts_parallel(L, uniq_e.tolist(), is_prefill=True, counts=counts.tolist())
                T["read"] += time.perf_counter() - tr0

                # Vectorized per-token reduction table (0.04 ms vs 2.1 ms Python loop!)
                ord_t = np.argsort(lt, kind="stable")
                lt_s = lt[ord_t]
                t_cnt = np.bincount(lt_s, minlength=M).astype(np.uint32)
                t_cnt_i = t_cnt.astype(np.int64); pos_in_tok = np.arange(n_all, dtype=np.int64) - np.repeat(np.cumsum(t_cnt_i) - t_cnt_i, t_cnt_i)
                t_map = np.zeros((M, 8), dtype=np.uint32)
                t_w = np.zeros((M, 8), dtype=np.float32)
                t_map[lt_s, pos_in_tok] = ord_t.astype(np.uint32)
                t_w[lt_s, pos_in_tok] = lw[ord_t]
                self.tok_cnt[:M] = t_cnt
                self.tok_map[:M] = t_map
                self.tok_w[:M] = t_w
                lt_list = lt.tolist()

                # WAVE 1: Gather ALL n_all token rows + convert to BF16 in 2 dispatches (1 barrier!)
                g.launch("k_gather_rows_bf16", ((dim + 1023) // 1024, n_all, 1), (256, 1, 1), [self.xn_f32, self.g_idx, self.e_x_bf, dim])
                g.barrier()

                # WAVE 2: Launch w1 & w3 for ALL local experts BACK-TO-BACK with ZERO barriers between experts!
                ex_b = self.e_x_bf.ctypes.data; e1_b = self.e_h1.ctypes.data; e3_b = self.e_h3.ctypes.data
                xn_b = self.xn_f32.ctypes.data
                for sl, s0, cnt in zip(slots, starts.tolist(), counts.tolist()):
                    if cnt >= 65:
                        gy = (cnt + 127) // 128
                        x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                        g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_gemm_128", ((inter + 127) // 128, gy, 1), (256, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                    elif cnt >= 5:
                        x_p = ex_b + s0 * dim * 2; h1_p = e1_b + s0 * inter * 4; h3_p = e3_b + s0 * inter * 4
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((inter + 63) // 64, 1, 1), (128, 1, 1), [x_p, sl[0], sl[1], h1_p, cnt, inter, dim])
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((inter + 63) // 64, 1, 1), (128, 1, 1), [x_p, sl[2], sl[3], h3_p, cnt, inter, dim])
                    else:
                        t_c = lt_list[s0:s0 + cnt]
                        g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[0], sl[1], xn_b, e1_b + s0 * inter * 4, dim, inter, inter] + t_c)
                        g.launch(f"k_p8_5120_t{cnt}", ((inter + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[2], sl[3], xn_b, e3_b + s0 * inter * 4, dim, inter, inter] + t_c)
                g.barrier()

                # WAVE 3: Single SwiGLU + single BF16 convert for ALL n_all slots!
                g.launch("k_swiglu", ((n_all * inter + 255) // 256, 1, 1), (256, 1, 1),
                         [self.e_h1, self.e_h3, self.e_ha, n_all * inter, lim_bits, _fbits(1.0)])
                g.barrier()
                g.launch("k_f32_to_bf16", ((n_all * inter + 511) // 512, 1, 1), (256, 1, 1), [self.e_ha, self.e_ha_bf, n_all * inter])
                g.barrier()

                # WAVE 4: Launch w2 for ALL local experts BACK-TO-BACK with ZERO barriers between experts!
                hab_b = self.e_ha_bf.ctypes.data; haf_b = self.e_ha.ctypes.data; eo_b = self.e_out.ctypes.data
                for sl, s0, cnt in zip(slots, starts.tolist(), counts.tolist()):
                    if cnt >= 65:
                        gy = (cnt + 127) // 128
                        g.launch("k_wmma_mxfp4_gemm_128", ((dim + 127) // 128, gy, 1), (256, 1, 1),
                                 [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    elif cnt >= 5:
                        g.launch("k_wmma_mxfp4_gemm_64x64", ((dim + 63) // 64, 1, 1), (128, 1, 1),
                                 [hab_b + s0 * inter * 2, sl[4], sl[5], eo_b + s0 * dim * 4, cnt, dim, inter])
                    else:
                        g.launch(f"k_p8_2304_t{cnt}", ((dim + 31) // 32, 1, 1), (128, 1, 1),
                                 [sl[4], sl[5], haf_b + s0 * inter * 4, eo_b + s0 * dim * 4, inter, dim, dim] + list(range(cnt)))
                g.barrier()

                # WAVE 5: Single weighted token reduction into sub_f32 (ZERO atomics!)
                g.launch("k_reduce_tok_w_f32", ((dim + 255) // 256, M, 1), (256, 1, 1),
                         [self.sub_f32, self.e_out, self.tok_map, self.tok_w, self.tok_cnt, dim])
                g.finish()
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
