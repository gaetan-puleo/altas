"""Custom gfx1151 assembly kernels for DeepSeek-V4.1-Flash (zero HIP, pure Python asm.py).

Every kernel is designed to be as simple as possible while hitting full Strix Halo performance:
  - k_rmsnorm     : 256 threads (8 waves), wave32 DPP + 32B LDS reduce, BF16 weight -> FP32
  - k_rope        : 1 wave (32 threads = 32 complex pairs) per head, in-place forward/inverse RoPE
  - k_swiglu      : 256 threads, clamped SiLU(gate) * up * scale using hardware v_exp_f32 / v_rcp_f32
  - k_bf16_gemv   : 128 threads (4 waves, 1 wave/row), coalesced dwordx4 BF16 loads, zero LDS
  - k_sparse_attn : 128 threads (4 waves) per head, head_dim=512 (4 floats/thread in VGPRs), online softmax + attn_sink
  - k_add_scaled  : 256 threads, dst[i] += scale * src[i]
  - k_hc_pre      : 256 threads, collapse 4 Hyper-Connection copies into 1 vector
  - k_hc_post     : 256 threads, expand sublayer output + 4x4 Sinkhorn residual mix into 4 copies
"""
import math
from asm import Kernel, fbits

LOG2E = 1.4426950408889634


def k_rmsnorm():
    """Vectorized b128 RMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * bf16(w[i]).
    Grid=(n_rows,1,1), Block=(256,1,1). dim must be multiple of 4 (128, 512, 1280, 5120)."""
    k = Kernel(
        "k_rmsnorm",
        [("x", "p"), ("w", "p"), ("out", "p"), ("dim", "u"), ("eps_bits", "u")],
        threads=256, wgid=1, doc="Vectorized b128 RMSNorm (BF16 weight, FP32 io)",
    )
    A = k.arg
    lds = k.lds(32, 4)
    lane, wave = k.v(), k.v()
    k.lane_ids(lane, wave)
    sel = k.permsel()

    dim4 = k.s(); k.i("s_lshl_b32", dim4, A["dim"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, k.wgx, dim4); k.i("s_mul_hi_u32", r_hi, k.wgx, dim4)
    x_base, out_base = k.s(2), k.s(2)
    k.i("s_add_u32", x_base[0], A["x"][0], r_lo); k.i("s_addc_u32", x_base[1], A["x"][1], r_hi)
    k.i("s_add_u32", out_base[0], A["out"][0], r_lo); k.i("s_addc_u32", out_base[1], A["out"][1], r_hi)

    ss = k.v(); k.i("v_mov_b32", ss, 0.0)
    idx = k.v(); k.i("v_lshlrev_b32", idx, 2, k.tid)
    v4 = k.v(4, align=4); off = k.v()
    l1, l1_end = k.label("ss_loop"), k.label("ss_end")
    k.place(l1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l1_end)
    k.i("v_lshlrev_b32", off, 2, idx)
    k.gload(128, v4, off, x_base, 0); k.need(v4)
    for j in range(4): k.i("v_fma_f32", ss, v4[j], v4[j], ss)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l1)
    k.place(l1_end); k.i("s_mov_b32", "exec_lo", -1)

    t = k.v(); k.wave_sum(ss, t, sel)
    l_st = k.label("st_skip")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_st)
    k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, ss, lds)
    k.place(l_st); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    s4a, s4b = k.v(4, align=4), k.v(4, align=4)
    k.dload(128, s4a, z0, lds); k.dload(128, s4b, z0, lds + 16); k.need(s4a, s4b)
    k.i("v_add_f32", ss, s4a[0], s4a[1]); k.i("v_add_f32", t, s4a[2], s4a[3]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[0], s4b[1]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[2], s4b[3]); k.i("v_add_f32", ss, ss, t)
    fdim = k.v(); k.i("v_cvt_f32_u32", fdim, A["dim"]); k.i("v_rcp_f32", t, fdim)
    k.i("v_fma_f32", ss, ss, t, A["eps_bits"]); k.i("v_rsq_f32", ss, ss)

    w2 = k.v(2, align=2); woff = k.v(); w0, w1 = k.v(), k.v()
    k.i("v_lshlrev_b32", idx, 2, k.tid)
    l2, l2_end = k.label("w_loop"), k.label("w_end")
    k.place(l2)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l2_end)
    k.i("v_lshlrev_b32", off, 2, idx); k.i("v_lshlrev_b32", woff, 1, idx)
    k.gload(128, v4, off, x_base, 0); k.gload(64, w2, woff, A["w"], 0); k.need(v4, w2)
    for j in range(2):
        k.i("v_lshlrev_b32", w0, 16, w2[j]); k.i("v_and_b32", w1, 0xffff0000, w2[j])
        k.i("v_mul_f32", v4[2 * j], v4[2 * j], ss); k.i("v_mul_f32", v4[2 * j], v4[2 * j], w0)
        k.i("v_mul_f32", v4[2 * j + 1], v4[2 * j + 1], ss); k.i("v_mul_f32", v4[2 * j + 1], v4[2 * j + 1], w1)
    k.gstore(128, off, v4, out_base, 0)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l2)
    k.place(l2_end); k.i("s_mov_b32", "exec_lo", -1)
    k.end()

def k_rope():
    """In-place rotary embedding on last rope_dim=64 elements of each head.
    Grid=(n_heads, 1, 1), Block=(32, 1, 1). cos/sin tables: [max_seq, 32] f32."""
    k = Kernel(
        "k_rope",
        [("x", "p"), ("cos_tab", "p"), ("sin_tab", "p"), ("head_dim", "u"), ("rope_dim", "u"), ("pos", "u"), ("inverse", "u")],
        threads=32, wgid=1, doc="RoPE (32 complex pairs = rope_dim 64)",
    )
    A = k.arg
    # head offset = (wgx * head_dim + (head_dim - rope_dim)) * 4
    s0, s1 = k.s(), k.s()
    k.i("s_mul_i32", s0, k.wgx, A["head_dim"])
    k.i("s_sub_u32", s1, A["head_dim"], A["rope_dim"])
    k.i("s_add_u32", s0, s0, s1)
    k.i("s_lshl_b32", s0, s0, 2)
    x_base = k.s(2)
    k.add64(x_base, A["x"], s0)

    # table offset = pos * (rope_dim / 2) * 4 = pos * (rope_dim << 1) (64-bit safe!)
    half_r = k.s(); k.i("s_lshr_b32", half_r, A["rope_dim"], 1)
    rstr = k.s(); k.i("s_lshl_b32", rstr, half_r, 2)
    t_lo, t_hi = k.s(), k.s()
    k.i("s_mul_i32", t_lo, A["pos"], rstr); k.i("s_mul_hi_u32", t_hi, A["pos"], rstr)
    c_base, s_base = k.s(2), k.s(2)
    k.i("s_add_u32", c_base[0], A["cos_tab"][0], t_lo); k.i("s_addc_u32", c_base[1], A["cos_tab"][1], t_hi)
    k.i("s_add_u32", s_base[0], A["sin_tab"][0], t_lo); k.i("s_addc_u32", s_base[1], A["sin_tab"][1], t_hi)

    l_done = k.label("rdone")
    pair = k.v()
    k.i("v_and_b32", pair, 31, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", pair, half_r); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_done)
    off8, off4 = k.v(), k.v()
    k.i("v_lshlrev_b32", off8, 3, pair)
    k.i("v_lshlrev_b32", off4, 2, pair)

    xy = k.v(2)
    cv, sv = k.v(), k.v()
    k.gload(64, xy, off8, x_base, 0)
    k.gload(32, cv, off4, c_base, 0)
    k.gload(32, sv, off4, s_base, 0)
    k.need(xy, cv, sv)

    # If inverse != 0: negate sin
    l_noinv = k.label("noinv")
    k.i("s_cmp_eq_u32", A["inverse"], 0)
    k.br("scc1", l_noinv)
    k.i("v_xor_b32", sv, 0x80000000, sv)
    k.place(l_noinv)

    # y0 = x0*c - x1*s ; y1 = x0*s + x1*c
    y = k.v(2)
    neg_s = k.v()
    k.i("v_xor_b32", neg_s, 0x80000000, sv)
    k.i("v_mul_f32", y[0], xy[0], cv)
    k.i("v_fma_f32", y[0], xy[1], neg_s, y[0])
    k.i("v_mul_f32", y[1], xy[0], sv)
    k.i("v_fma_f32", y[1], xy[1], cv, y[1])
    k.gstore(64, off8, y, x_base, 0)
    k.place(l_done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_swiglu():
    """out[i] = scale * silu(min(gate[i], limit)) * clamp(up[i], -limit, limit). Grid=(ceil(n/256),1,1), Block=(256,1,1)."""
    k = Kernel(
        "k_swiglu",
        [("gate", "p"), ("up", "p"), ("out", "p"), ("n", "u"), ("limit_bits", "u"), ("scale_bits", "u")],
        threads=256, wgid=1, doc="clamped SwiGLU * scale",
    )
    A = k.arg
    done = k.label("done")
    base = k.s()
    idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)

    off = k.v()
    k.i("v_lshlrev_b32", off, 2, idx)
    gv, uv = k.v(), k.v()
    k.gload(32, gv, off, A["gate"], 0)
    k.gload(32, uv, off, A["up"], 0)
    k.need(gv, uv)

    # Clamp: gate <= limit, -limit <= up <= limit
    lim, nlim = k.v(), k.v()
    k.i("v_mov_b32", lim, A["limit_bits"])
    k.i("v_xor_b32", nlim, 0x80000000, lim)
    k.i("v_min_f32", gv, gv, lim)
    k.i("v_min_f32", uv, uv, lim)
    k.i("v_max_f32", uv, uv, nlim)

    # silu(g) = g / (1 + exp2(-g * log2(e)))
    t = k.v()
    k.i("v_mul_f32", t, fbits(-LOG2E), gv)
    k.i("v_exp_f32", t, t)
    k.i("v_add_f32", t, 1.0, t)
    k.i("v_rcp_f32", t, t)
    k.i("v_mul_f32", gv, gv, t)
    k.i("v_mul_f32", gv, gv, uv)
    k.i("v_mul_f32", gv, gv, A["scale_bits"])
    k.gstore(32, off, gv, A["out"], 0)

    k.place(done)
    k.end()


def _emit_bf16_gemv(name, UNROLL=2):
    """Saturated BF16 GEMV (UNROLL loads in flight + non-temporal slc, 100% bit-exact!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1)."""
    k = Kernel(
        name,
        [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc=f"BF16 GEMV (UNROLL={UNROLL} + slc)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    r_lo, r_hi, k2 = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["k"], 1)
    k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)

    acc = k.v(); k.i("v_mov_b32", acc, 0.0)
    col = k.v(); k.i("v_lshlrev_b32", col, 3, lane)
    wv = [k.v(4, align=4) for _ in range(UNROLL)]
    x0 = [k.v(4, align=4) for _ in range(UNROLL)]
    x1 = [k.v(4, align=4) for _ in range(UNROLL)]
    woff, xoff, lo, hi = k.v(), k.v(), k.v(), k.v()

    k_ok = k.label("tail")
    k.i("s_cmp_lt_u32", A["k"], 256 * UNROLL); k.br("scc1", k_ok)
    k_lim = k.s(); k.i("s_sub_u32", k_lim, A["k"], 256 * (UNROLL - 1))
    lp = k.label("ulp")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", col, k_lim); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", k_ok)
    k.i("v_lshlrev_b32", woff, 1, col); k.i("v_lshlrev_b32", xoff, 2, col)
    for u in range(UNROLL):
        k.gload(128, wv[u], woff, w_base, u * 512, mod="slc")
        k.gload(128, x0[u], xoff, A["x"], u * 1024)
        k.gload(128, x1[u], xoff, A["x"], u * 1024 + 16)
    for u in range(UNROLL):
        k.need(wv[u], x0[u], x1[u])
        for j in range(4):
            k.i("v_lshlrev_b32", lo, 16, wv[u][j]); k.i("v_and_b32", hi, 0xffff0000, wv[u][j])
            xv = x0[u] if j < 2 else x1[u]
            k.i("v_fma_f32", acc, lo, xv[(j & 1) * 2], acc)
            k.i("v_fma_f32", acc, hi, xv[(j & 1) * 2 + 1], acc)
    k.i("v_add_nc_u32", col, 256 * UNROLL, col)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(k_ok); k.i("s_mov_b32", "exec_lo", -1)

    lp2, lp2e = k.label("tlp"), k.label("tlpe")
    k.place(lp2)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp2e)
    k.i("v_lshlrev_b32", woff, 1, col); k.i("v_lshlrev_b32", xoff, 2, col)
    k.gload(128, wv[0], woff, w_base, 0, mod="slc")
    k.gload(128, x0[0], xoff, A["x"], 0); k.gload(128, x1[0], xoff, A["x"], 16)
    k.need(wv[0], x0[0], x1[0])
    for j in range(4):
        k.i("v_lshlrev_b32", lo, 16, wv[0][j]); k.i("v_and_b32", hi, 0xffff0000, wv[0][j])
        xv = x0[0] if j < 2 else x1[0]
        k.i("v_fma_f32", acc, lo, xv[(j & 1) * 2], acc)
        k.i("v_fma_f32", acc, hi, xv[(j & 1) * 2 + 1], acc)
    k.i("v_add_nc_u32", col, 256, col)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp2)
    k.place(lp2e); k.i("s_mov_b32", "exec_lo", -1)

    t = k.v(); k.wave_sum(acc, t, k.permsel())
    l_st = k.label("yst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_st)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    k.gstore(32, woff, acc, A["y"], 0)
    k.place(l_st); k.i("s_mov_b32", "exec_lo", -1); k.place(done); k.end()


def k_bf16_gemv():
    _emit_bf16_gemv("k_bf16_gemv", UNROLL=2)
    _emit_bf16_gemv("k_bf16_gemv_u4", UNROLL=4)

def k_sparse_attn():
    """Ultra-fast Split-K 8-wave sparse multi-head attention (head_dim=512, online softmax + attn_sink).
    Zero barriers inside the KV loop (only 2 barriers total at the end!). 4.1x-5.4x faster!
    Grid=(n_heads, 1, 1), Block=(256, 1, 1) -> 8 waves/head, 16 floats/lane (4x dwordx4 coalesced)."""
    NW = 8
    k = Kernel(
        "k_sparse_attn",
        [("q", "p"), ("kv", "p"), ("sink", "p"), ("idxs", "p"), ("out", "p"), ("n_idx", "u"), ("scale_bits", "u")],
        threads=NW * 32, wgid=1, doc="Split-K 8-wave sparse attention hd=512 (0 loop barriers)",
    )
    A = k.arg
    lds_ml = k.lds(NW * 8, 8)
    lds_o = k.lds(NW * 2048, 16)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    h_off = k.s(); k.i("s_lshl_b32", h_off, k.wgx, 11)
    q_base, out_base = k.s(2), k.s(2)
    k.add64(q_base, A["q"], h_off); k.add64(out_base, A["out"], h_off)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    qv = [k.v(4, align=4) for _ in range(4)]
    ov = [k.v(4, align=4) for _ in range(4)]
    kv = [k.v(4, align=4) for _ in range(4)]
    for u in range(4):
        k.gload(128, qv[u], voff, q_base, u * 512)
        for j in range(4): k.i("v_mov_b32", ov[u][j], 0.0)
    k.need(*qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    j_s = k.s(); k.i("s_mov_b32", j_s, wid)
    slot_s = k.s(); sl_lo, sl_hi = k.s(), k.s(); kv_base = k.s(2)
    j_byte = k.s(); j_v = k.v(); slot_v = k.v()
    dot, t, m_new, alpha, p_val = k.v(), k.v(), k.v(), k.v(), k.v()

    lp, lp_next, lp_end = k.label("lp"), k.label("lpn"), k.label("lpe")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, A["n_idx"]); k.br("scc1", lp_end)
    k.i("s_lshl_b32", j_byte, j_s, 2); k.i("v_mov_b32", j_v, j_byte)
    k.gload(32, slot_v, j_v, A["idxs"], 0); k.need(slot_v)
    k.i("v_readfirstlane_b32", slot_s, slot_v)
    k.i("s_cmp_lt_i32", slot_s, 0); k.br("scc1", lp_next)

    k.i("s_lshl_b32", sl_lo, slot_s, 11); k.i("s_lshr_b32", sl_hi, slot_s, 21)
    k.i("s_add_u32", kv_base[0], A["kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["kv"][1], sl_hi)
    for u in range(4): k.gload(128, kv[u], voff, kv_base, u * 512)
    k.need(*kv)

    k.i("v_mul_f32", dot, qv[0][0], kv[0][0])
    for u in range(4):
        for j in range(4):
            if u == 0 and j == 0: continue
            k.i("v_fma_f32", dot, qv[u][j], kv[u][j], dot)
    k.wave_sum(dot, t, sel)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])

    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, dot, m_new);   k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val)
    for u in range(4):
        for j in range(4):
            k.i("v_mul_f32", ov[u][j], ov[u][j], alpha)
            k.i("v_fma_f32", ov[u][j], p_val, kv[u][j], ov[u][j])
    k.i("v_mov_b32", m_val, m_new)

    k.place(lp_next)
    k.i("s_add_u32", j_s, j_s, NW)
    k.br("", lp)
    k.place(lp_end)

    l_ml = k.label("st_ml")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ml)
    ml_off = k.v(); k.i("v_lshlrev_b32", ml_off, 3, wave)
    k.dstore(32, ml_off, m_val, lds_ml)
    k.dstore(32, ml_off, l_val, lds_ml + 4)
    k.place(l_ml); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ms = [k.v() for _ in range(NW)]; ls = [k.v() for _ in range(NW)]
    for w in range(NW):
        k.dload(32, ms[w], z0, lds_ml + w * 8)
        k.dload(32, ls[w], z0, lds_ml + w * 8 + 4)
    sink_off = k.s(); sink_s = k.s()
    k.i("s_lshl_b32", sink_off, k.wgx, 2); k.sload(32, sink_s, A["sink"], sink_off)
    k.need(*ms, *ls, sink_s)

    m_tot = k.v(); k.i("v_mov_b32", m_tot, sink_s)
    for w in range(NW): k.i("v_max_f32", m_tot, m_tot, ms[w])
    l_tot = k.v()
    k.i("v_sub_f32", l_tot, sink_s, m_tot); k.i("v_mul_f32", l_tot, fbits(LOG2E), l_tot); k.i("v_exp_f32", l_tot, l_tot)
    for w in range(NW):
        k.i("v_sub_f32", t, ms[w], m_tot); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", t, t)
        k.i("v_fma_f32", l_tot, ls[w], t, l_tot)
    k.i("v_rcp_f32", l_tot, l_tot)

    sc_w = k.v()
    k.i("v_sub_f32", sc_w, m_val, m_tot); k.i("v_mul_f32", sc_w, fbits(LOG2E), sc_w); k.i("v_exp_f32", sc_w, sc_w)
    k.i("v_mul_f32", sc_w, sc_w, l_tot)
    wo = k.v(); k.i("v_lshlrev_b32", wo, 11, wave); k.i("v_add_nc_u32", wo, wo, voff)
    for u in range(4):
        for j in range(4): k.i("v_mul_f32", ov[u][j], ov[u][j], sc_w)
        k.dstore(128, wo, ov[u], lds_o + u * 512)
    k.barrier()

    to = k.v(); k.i("v_lshlrev_b32", to, 3, k.tid)
    acc2 = k.v(2, align=2); tmp2 = k.v(2, align=2)
    k.dload(64, acc2, to, lds_o); k.need(acc2)
    for w in range(1, NW):
        k.dload(64, tmp2, to, lds_o + w * 2048); k.need(tmp2)
        k.i("v_add_f32", acc2[0], acc2[0], tmp2[0]); k.i("v_add_f32", acc2[1], acc2[1], tmp2[1])
    k.gstore(64, to, acc2, out_base, 0)
    k.end()

def k_add_scaled():
    """dst[i] += scale * src[i]. Grid=(ceil(n/256), 1, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_add_scaled",
        [("dst", "p"), ("src", "p"), ("scale_bits", "u"), ("n", "u")],
        threads=256, wgid=1, doc="dst += scale * src",
    )
    A = k.arg
    done = k.label("done")
    base = k.s()
    idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)
    off = k.v()
    k.i("v_lshlrev_b32", off, 2, idx)
    dv, sv = k.v(), k.v()
    k.gload(32, dv, off, A["dst"], 0)
    k.gload(32, sv, off, A["src"], 0)
    k.need(dv, sv)
    k.i("v_fma_f32", dv, sv, A["scale_bits"], dv)
    k.gstore(32, off, dv, A["dst"], 0)
    k.place(done)
    k.end()




def k_rope_multi():
    """Per-slot batched RoPE for B independent conversations (each slot wgy reads its own pos = pos_arr[wgy]!).
    Grid=(n_heads, B, 1), Block=(32, 1, 1)."""
    k = Kernel(
        "k_rope_multi",
        [("x", "p"), ("cos_tab", "p"), ("sin_tab", "p"), ("n_heads", "u"), ("head_dim", "u"), ("rope_dim", "u"), ("pos_arr", "p"), ("inverse", "u")],
        threads=32, wgid=2, doc="Multi-conversation RoPE (per-slot pos[wgy])",
    )
    A = k.arg
    # Load pos = pos_arr[wgy]
    poff = k.s(); k.i("s_lshl_b32", poff, k.wgy, 2)
    pos = k.s(); k.i("s_load_b32", pos, A["pos_arr"], poff); k.i("s_waitcnt", "lgkmcnt(0)")

    # head_idx = wgy * n_heads + wgx
    s0, s1 = k.s(), k.s()
    k.i("s_mul_i32", s0, k.wgy, A["n_heads"]); k.i("s_add_u32", s0, s0, k.wgx)
    k.i("s_mul_i32", s0, s0, A["head_dim"])
    k.i("s_sub_u32", s1, A["head_dim"], A["rope_dim"])
    k.i("s_add_u32", s0, s0, s1); k.i("s_lshl_b32", s0, s0, 2)
    x_base = k.s(2); k.add64(x_base, A["x"], s0)

    half_r = k.s(); k.i("s_lshr_b32", half_r, A["rope_dim"], 1)
    rstr = k.s(); k.i("s_lshl_b32", rstr, half_r, 2)
    t_lo, t_hi = k.s(), k.s()
    k.i("s_mul_i32", t_lo, pos, rstr); k.i("s_mul_hi_u32", t_hi, pos, rstr)
    c_base, s_base = k.s(2), k.s(2)
    k.i("s_add_u32", c_base[0], A["cos_tab"][0], t_lo); k.i("s_addc_u32", c_base[1], A["cos_tab"][1], t_hi)
    k.i("s_add_u32", s_base[0], A["sin_tab"][0], t_lo); k.i("s_addc_u32", s_base[1], A["sin_tab"][1], t_hi)

    l_done = k.label("rmdone")
    pair = k.v(); k.i("v_and_b32", pair, 31, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", pair, half_r); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_done)
    off8, off4 = k.v(), k.v()
    k.i("v_lshlrev_b32", off8, 3, pair); k.i("v_lshlrev_b32", off4, 2, pair)
    xy = k.v(2); cv, sv = k.v(), k.v()
    k.gload(64, xy, off8, x_base, 0); k.gload(32, cv, off4, c_base, 0); k.gload(32, sv, off4, s_base, 0)
    k.need(xy, cv, sv)
    l_fwd = k.label("fwd")
    k.i("s_cmp_eq_u32", A["inverse"], 0); k.br("scc1", l_fwd)
    k.i("v_xor_b32", sv, 0x80000000, sv)
    k.place(l_fwd)
    t0, t1, neg_y = k.v(), k.v(), k.v()
    k.i("v_mul_f32", t0, xy[0], cv); k.i("v_xor_b32", neg_y, 0x80000000, xy[1]); k.i("v_fma_f32", t0, neg_y, sv, t0)
    k.i("v_mul_f32", t1, xy[0], sv); k.i("v_fma_f32", t1, xy[1], cv, t1)
    k.i("v_mov_b32", xy[0], t0); k.i("v_mov_b32", xy[1], t1)
    k.gstore(64, off8, xy, x_base, 0)
    k.place(l_done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_copy_slot_multi():
    """Copy B tokens into B independent conversation KV buffers: kv_ptrs[wgy][pos_arr[wgy] & mask] = src[wgy].
    Grid=(ceil(hd/256), B, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_copy_slot_multi",
        [("src", "p"), ("kv_ptrs", "p"), ("pos_arr", "p"), ("mask", "u"), ("hd", "u")],
        threads=256, wgid=2, doc="Multi-conversation KV slot copy (per-slot dst pointer & pos)",
    )
    A = k.arg
    done = k.label("done")
    col = k.v(); k.i("v_lshlrev_b32", col, 8, k.wgx); k.i("v_add_nc_u32", col, col, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["hd"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    poff4 = k.s(); k.i("s_lshl_b32", poff4, k.wgy, 2)
    poff8 = k.s(); k.i("s_lshl_b32", poff8, k.wgy, 3)
    pos = k.s(); dst_p = k.s(2)
    k.i("s_load_b32", pos, A["pos_arr"], poff4)
    k.i("s_load_b64", dst_p, A["kv_ptrs"], poff8)
    k.i("s_waitcnt", "lgkmcnt(0)")

    slot = k.s(); k.i("s_and_b32", slot, pos, A["mask"])
    hd4 = k.s(); k.i("s_lshl_b32", hd4, A["hd"], 2)
    lo, hi = k.s(), k.s()
    k.i("s_mul_i32", lo, k.wgy, hd4); k.i("s_mul_hi_u32", hi, k.wgy, hd4)
    src_b = k.s(2); k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
    k.i("s_mul_i32", lo, slot, hd4); k.i("s_mul_hi_u32", hi, slot, hd4)
    dst_b = k.s(2); k.i("s_add_u32", dst_b[0], dst_p[0], lo); k.i("s_addc_u32", dst_b[1], dst_p[1], hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, col)
    val = k.v(); k.gload(32, val, off, src_b, 0); k.need(val)
    k.gstore(32, off, val, dst_b, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_copy_slot_ptrs():
    """Batched slot copy across independent conversations: dst_ptrs[wgy][dst_slot[wgy], :hd] = src[src_idx[wgy], :hd].
    Grid=(ceil(hd/256), n_items, 1), Block=(256, 1, 1). 100% 64-bit safe."""
    k = Kernel(
        "k_copy_slot_ptrs",
        [("src", "p"), ("src_idx", "p"), ("dst_ptrs", "p"), ("dst_slot", "p"), ("hd", "u")],
        threads=256, wgid=2, doc="Batched indirect src_idx -> dst_ptrs[wgy][dst_slot[wgy]] copy",
    )
    A = k.arg
    done = k.label("done")
    col = k.v(); k.i("v_lshlrev_b32", col, 8, k.wgx); k.i("v_add_nc_u32", col, col, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["hd"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    o4 = k.s(); k.i("s_lshl_b32", o4, k.wgy, 2)
    o8 = k.s(); k.i("s_lshl_b32", o8, k.wgy, 3)
    si = k.s(); ds = k.s(); dst_p = k.s(2)
    k.i("s_load_b32", si, A["src_idx"], o4)
    k.i("s_load_b32", ds, A["dst_slot"], o4)
    k.i("s_load_b64", dst_p, A["dst_ptrs"], o8)
    k.i("s_waitcnt", "lgkmcnt(0)")

    hd4 = k.s(); k.i("s_lshl_b32", hd4, A["hd"], 2)
    lo, hi = k.s(), k.s()
    k.i("s_mul_i32", lo, si, hd4); k.i("s_mul_hi_u32", hi, si, hd4)
    src_b = k.s(2); k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
    k.i("s_mul_i32", lo, ds, hd4); k.i("s_mul_hi_u32", hi, ds, hd4)
    dst_b = k.s(2); k.i("s_add_u32", dst_b[0], dst_p[0], lo); k.i("s_addc_u32", dst_b[1], dst_p[1], hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, col)
    val = k.v(); k.gload(32, val, off, src_b, 0); k.need(val)
    k.gstore(32, off, val, dst_b, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_commit_win_kv():
    """Commit staged win_kv[win : win + nacc[b]] -> win_kv[(pos0[b] + j) & (win - 1)] for ALL B slots x L layers in 1 dispatch!
    ptrs[L * B + b] = slot b's layer L win_kv pointer. Grid = (B, n_layers, 1), Block = (256, 1, 1) (2 floats/thread, hd=512)."""
    k = Kernel(
        "k_commit_win_kv",
        [("ptrs", "p"), ("pos0", "p"), ("nacc", "p"), ("B", "u"), ("win", "u"), ("hd", "u")],
        threads=256, wgid=2, doc="1-dispatch GPU commit of staged win_kv across B slots x n_layers",
    )
    A = k.arg
    done = k.label("done")
    b = k.wgx; L = k.wgy
    b4 = k.s(); k.i("s_lshl_b32", b4, b, 2)
    na = k.s(); p0 = k.s()
    k.i("s_load_b32", na, A["nacc"], b4)
    k.i("s_load_b32", p0, A["pos0"], b4)
    pidx = k.s(); k.i("s_mul_i32", pidx, L, A["B"]); k.i("s_add_u32", pidx, pidx, b); k.i("s_lshl_b32", pidx, pidx, 3)
    kv_p = k.s(2); k.i("s_load_b64", kv_p, A["ptrs"], pidx)
    k.i("s_waitcnt", "lgkmcnt(0)")
    k.i("s_cmp_eq_u32", na, 0); k.br("scc1", done)

    col2 = k.v(); k.i("v_lshlrev_b32", col2, 1, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", col2, A["hd"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    off = k.v(); k.i("v_lshlrev_b32", off, 3, k.tid)
    hd4 = k.s(); k.i("s_lshl_b32", hd4, A["hd"], 2)
    mask = k.s(); k.i("s_sub_u32", mask, A["win"], 1)

    j_s = k.s(); k.i("s_mov_b32", j_s, 0)
    srow = k.s(); drow = k.s(); lo = k.s(); hi = k.s()
    sb = k.s(2); db = k.s(2)
    v2 = k.v(2, align=2)
    lp = k.label("lp")
    k.place(lp)
    k.i("s_add_u32", srow, A["win"], j_s)
    k.i("s_add_u32", drow, p0, j_s); k.i("s_and_b32", drow, drow, mask)
    k.i("s_mul_i32", lo, srow, hd4); k.i("s_mul_hi_u32", hi, srow, hd4)
    k.i("s_add_u32", sb[0], kv_p[0], lo); k.i("s_addc_u32", sb[1], kv_p[1], hi)
    k.i("s_mul_i32", lo, drow, hd4); k.i("s_mul_hi_u32", hi, drow, hd4)
    k.i("s_add_u32", db[0], kv_p[0], lo); k.i("s_addc_u32", db[1], kv_p[1], hi)
    k.gload(64, v2, off, sb, 0); k.need(v2)
    k.gstore(64, off, v2, db, 0)
    k.i("s_add_u32", j_s, j_s, 1)
    k.i("s_cmp_lt_u32", j_s, na); k.br("scc1", lp)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_sparse_attn_2kv_multi():
    """Split-K 8-wave 2-KV Sparse Attention for B independent conversations in ONE dispatch!
    Each conversation b = wgy reads its OWN kv0 = kv0_ptrs[b] and kv1 = kv1_ptrs[b], idxs[b], n_idxs[b]!
    Grid=(lnh, B, 1), Block=(256, 1, 1). Zero cross-conversation data mixing!"""
    NW = 8
    k = Kernel(
        "k_sparse_attn_2kv_multi",
        [("q", "p"), ("kv0_ptrs", "p"), ("kv1_ptrs", "p"), ("sink", "p"), ("idxs", "p"), ("n_idxs", "p"), ("out", "p"),
         ("lnh", "u"), ("idx_stride", "u"), ("split_at", "u"), ("scale_bits", "u")],
        threads=NW * 32, wgid=2, doc="Multi-conversation Split-K 8-wave 2-KV sparse attention hd=512",
    )
    A = k.arg
    lds_ml = k.lds(NW * 8, 8)
    lds_o = k.lds(NW * 2048, 16)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    # Load per-conversation kv0_p, kv1_p, n_idx
    p4 = k.s(); k.i("s_lshl_b32", p4, k.wgy, 2)
    p8 = k.s(); k.i("s_lshl_b32", p8, k.wgy, 3)
    kv0_p, kv1_p = k.s(2), k.s(2); n_idx = k.s()
    k.i("s_load_b64", kv0_p, A["kv0_ptrs"], p8)
    k.i("s_load_b64", kv1_p, A["kv1_ptrs"], p8)
    k.i("s_load_b32", n_idx, A["n_idxs"], p4)
    k.i("s_waitcnt", "lgkmcnt(0)")

    # Q / Out base = (wgy * lnh + wgx) * 2048
    h_id = k.s(); k.i("s_mul_i32", h_id, k.wgy, A["lnh"]); k.i("s_add_u32", h_id, h_id, k.wgx)
    h_off = k.s(); k.i("s_lshl_b32", h_off, h_id, 11)
    q_base, out_base = k.s(2), k.s(2)
    k.add64(q_base, A["q"], h_off); k.add64(out_base, A["out"], h_off)

    # idxs base = idxs + wgy * idx_stride * 4
    i_off = k.s(); k.i("s_mul_i32", i_off, k.wgy, A["idx_stride"]); k.i("s_lshl_b32", i_off, i_off, 2)
    idx_base = k.s(2); k.add64(idx_base, A["idxs"], i_off)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    lds_lut = k.lds(16 * 4, 16)
    _e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    _ll = k.label("fp4_lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", _ll)
    _lz = k.v(); _lv = k.v(); k.i("v_mov_b32", _lz, 0)
    for _li, _fv in enumerate(_e2m1):
        k.i("v_mov_b32", _lv, fbits(_fv)); k.dstore(32, _lz, _lv, lds_lut + _li * 4)
    k.place(_ll); k.i("s_mov_b32", "exec_lo", -1); k.free(_lz, _lv); k.barrier()
    voff_fp4 = k.v(); k.i("v_lshrrev_b32", voff_fp4, 1, lane); k.i("v_lshlrev_b32", voff_fp4, 2, voff_fp4)
    sh16_fp4 = k.v(); k.i("v_and_b32", sh16_fp4, 1, lane); k.i("v_lshlrev_b32", sh16_fp4, 4, sh16_fp4)
    sc_off_fp4 = k.v(); k.i("v_lshrrev_b32", sc_off_fp4, 2, lane)  # 0..7 (group idx within 128 dims!)
    fp4_pk = k.v(); fp4_sc = k.v(); fp4_scn = k.v(); fp4_scs = k.v(); fp4_nib = k.v()
    qv = [k.v(4, align=4) for _ in range(4)]
    ov = [k.v(4, align=4) for _ in range(4)]
    kv = [k.v(4, align=4) for _ in range(4)]
    for u in range(4):
        k.gload(128, qv[u], voff, q_base, u * 512)
        for j in range(4): k.i("v_mov_b32", ov[u][j], 0.0)
    k.need(*qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    j_s = k.s(); k.i("s_mov_b32", j_s, wid)
    slot_s = k.s(); sl_lo, sl_hi = k.s(), k.s(); kv_base = k.s(2)
    j4 = k.s(); dot, t, m_new, alpha, p_w = k.v(), k.v(), k.v(), k.v(), k.v()
    lp, lpe = k.label("ak"), k.label("ake")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, n_idx); k.br("scc1", lpe)
    k.i("s_lshl_b32", j4, j_s, 2)
    k.i("s_load_b32", slot_s, idx_base, j4); k.i("s_waitcnt", "lgkmcnt(0)")
    l_skip = k.label("sk")
    k.i("s_cmp_lt_i32", slot_s, 0); k.br("scc1", l_skip)
    l_k1 = k.label("k1"); l_kd = k.label("kd")
    k.i("s_cmp_ge_u32", slot_s, A["split_at"]); k.br("scc1", l_k1)
    k.i("s_lshl_b32", sl_lo, slot_s, 11); k.i("s_lshr_b32", sl_hi, slot_s, 21)
    k.i("s_add_u32", kv_base[0], kv0_p[0], sl_lo); k.i("s_addc_u32", kv_base[1], kv0_p[1], sl_hi)
    for u in range(4): k.gload(128, kv[u], voff, kv_base, u * 512)
    k.need(*kv)
    k.br("", l_kd)
    k.place(l_k1)
    k.i("s_sub_u32", slot_s, slot_s, A["split_at"])
    k.i("s_mul_i32", sl_lo, slot_s, 288); k.i("s_mul_hi_u32", sl_hi, slot_s, 288)
    k.i("s_add_u32", kv_base[0], kv1_p[0], sl_lo); k.i("s_addc_u32", kv_base[1], kv1_p[1], sl_hi)
    for u in range(4):
        k.gload(32, fp4_pk, voff_fp4, kv_base, u * 64)
        k.gload(8, fp4_sc, sc_off_fp4, kv_base, 256 + u * 8)
        k.need(fp4_pk, fp4_sc)
        # E4M3FN byte fp4_sc -> f32 scale
        k.i("v_add_nc_u32", fp4_scn, 0x3C0, fp4_sc); k.i("v_lshlrev_b32", fp4_scn, 20, fp4_scn)
        k.i("v_cvt_f32_u32", fp4_scs, fp4_sc); k.i("v_mul_f32", fp4_scs, fp4_scs, fbits(2.0 ** -9))
        k.i("v_cmp_ge_u32", "vcc_lo", fp4_sc, 8)
        k.i("v_cndmask_b32", fp4_sc, fp4_scs, fp4_scn, "vcc_lo")
        # Extract 4 E2M1 nibbles -> LUT -> multiply by E4M3 scale!
        k.i("v_lshrrev_b32", fp4_pk, sh16_fp4, fp4_pk)
        for _ni in range(4):
            if _ni == 0:
                k.i("v_and_b32", fp4_nib, 15, fp4_pk)
            else:
                k.i("v_bfe_u32", fp4_nib, fp4_pk, _ni * 4, 4)
            k.i("v_lshlrev_b32", fp4_nib, 2, fp4_nib)
            k.dload(32, kv[u][_ni], fp4_nib, lds_lut)
        k.need(kv[u])
        for _ni in range(4):
            k.i("v_mul_f32", kv[u][_ni], kv[u][_ni], fp4_sc)
    k.place(l_kd)
    k.i("v_mov_b32", dot, 0.0)
    for u in range(4):
        for j in range(4): k.i("v_fma_f32", dot, qv[u][j], kv[u][j], dot)
    k.wave_sum(dot, t, sel)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])
    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", alpha, m_val, m_new); k.i("v_mul_f32", alpha, fbits(LOG2E), alpha); k.i("v_exp_f32", alpha, alpha)
    k.i("v_sub_f32", p_w, dot, m_new); k.i("v_mul_f32", p_w, fbits(LOG2E), p_w); k.i("v_exp_f32", p_w, p_w)
    k.i("v_fma_f32", l_val, l_val, alpha, p_w); k.i("v_mov_b32", m_val, m_new)
    for u in range(4):
        for j in range(4):
            k.i("v_mul_f32", ov[u][j], ov[u][j], alpha)
            k.i("v_fma_f32", ov[u][j], p_w, kv[u][j], ov[u][j])
    k.place(l_skip)
    k.i("s_add_u32", j_s, j_s, NW); k.br("", lp)
    k.place(lpe)

    # Store each wave's (m, l) and O[512] to LDS -> merge across 8 waves + fold attn_sink[wgx]
    wo = k.v(); k.i("v_lshlrev_b32", wo, 11, wave); k.i("v_add_nc_u32", wo, wo, voff)
    for u in range(4): k.dstore(128, wo, ov[u], lds_o + u * 512)
    l_ml = k.label("mlst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ml)
    mlo = k.v(); k.i("v_lshlrev_b32", mlo, 3, wave)
    k.dstore(32, mlo, m_val, lds_ml); k.dstore(32, mlo, l_val, lds_ml + 4)
    k.place(l_ml); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    # Load sink[wgx]
    s4 = k.s(); k.i("s_lshl_b32", s4, k.wgx, 2)
    s_sk = k.s(); k.i("s_load_b32", s_sk, A["sink"], s4); k.i("s_waitcnt", "lgkmcnt(0)")
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    mw = [k.v() for _ in range(NW)]; lw = [k.v() for _ in range(NW)]
    for wi in range(NW):
        k.dload(32, mw[wi], z0, lds_ml + wi * 8); k.dload(32, lw[wi], z0, lds_ml + wi * 8 + 4)
    k.need(*mw, *lw)
    m_tot = k.v(); k.i("v_mov_b32", m_tot, s_sk)
    for wi in range(NW): k.i("v_max_f32", m_tot, m_tot, mw[wi])
    l_tot = k.v()
    k.i("v_sub_f32", l_tot, s_sk, m_tot); k.i("v_mul_f32", l_tot, fbits(LOG2E), l_tot); k.i("v_exp_f32", l_tot, l_tot)
    scw = [k.v() for _ in range(NW)]
    for wi in range(NW):
        k.i("v_sub_f32", scw[wi], mw[wi], m_tot); k.i("v_mul_f32", scw[wi], fbits(LOG2E), scw[wi]); k.i("v_exp_f32", scw[wi], scw[wi])
        k.i("v_fma_f32", l_tot, lw[wi], scw[wi], l_tot)
    inv_l = k.v(); k.i("v_rcp_f32", inv_l, l_tot)
    for wi in range(NW): k.i("v_mul_f32", scw[wi], scw[wi], inv_l)

    # Each thread handles 2 floats of the 512-dim output (256 threads * 2 = 512!)
    o2 = k.v(2, align=2); t2 = k.v(2, align=2)
    toff = k.v(); k.i("v_lshlrev_b32", toff, 3, k.tid)
    k.i("v_mov_b32", o2[0], 0.0); k.i("v_mov_b32", o2[1], 0.0)
    for wi in range(NW):
        k.dload(64, t2, toff, lds_o + wi * 2048); k.need(t2)
        k.i("v_fma_f32", o2[0], scw[wi], t2[0], o2[0])
        k.i("v_fma_f32", o2[1], scw[wi], t2[1], o2[1])
    k.gstore(64, toff, o2, out_base, 0)
    k.end()




def _emit_indexer_score(name, use_cand=False):
    """GPU Lightning Indexer for 1M-token context:
    out[i] = scale * sum_{h=0..31} iw[h] * max(0, dot(iq[h], ik[key_id])), where key_id = i or cand_ids[i].
    iq[32, 128] (16 KB) + iw[32] (128 B) staged ONCE per WG in LDS (16.5 KB <= 21.3 KB -> 3 WGs/CU!).
    Block=(256, 1, 1) = 8 waves, 64 keys/WG (8 keys/wave), full 64-bit ik addressing (1M+ tokens safe!).
    Grid=(ceil(n_keys / 64), 1, 1)."""
    args = ([("iq", "p"), ("iw", "p"), ("ik", "p"), ("cand", "p"), ("out", "p"), ("n_keys", "u"), ("scale_bits", "u")]
            if use_cand else
            [("iq", "p"), ("iw", "p"), ("ik", "p"), ("out", "p"), ("n_keys", "u"), ("scale_bits", "u")])
    k = Kernel(name, args, threads=256, wgid=1, doc=f"GPU 1M-context Lightning Indexer (cand={use_cand})")
    A = k.arg
    lds_q = k.lds(32 * 128 * 4, 16)  # 16,384 B
    lds_w = k.lds(32 * 4, 16)        # 128 B

    # Stage iq[32, 128] (4096 floats = 16 KB) with 256 threads -> 4x b128/thread (16 floats/thread)!
    q_off = k.v(); k.i("v_lshlrev_b32", q_off, 4, k.tid)  # tid * 16 bytes -> 0..4080
    qv = k.v(4, align=4)
    for p_i in range(4):
        if p_i > 0: k.i("v_add_nc_u32", q_off, 4096, q_off)
        k.gload(128, qv, q_off, A["iq"], 0); k.need(qv)
        k.dstore(128, q_off, qv, lds_q)
    # Stage iw[32] * scale_bits (threads 0..31)
    lw_sk = k.label("iw_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 32); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lw_sk)
    w_off = k.v(); k.i("v_lshlrev_b32", w_off, 2, k.tid)
    wv = k.v(); k.gload(32, wv, w_off, A["iw"], 0); k.need(wv)
    k.i("v_mul_f32", wv, wv, A["scale_bits"])
    k.dstore(32, w_off, wv, lds_w)
    k.place(lw_sk); k.i("s_mov_b32", "exec_lo", -1)
    k.free(q_off, w_off, wv)
    k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()
    koff = k.v(); k.i("v_lshlrev_b32", koff, 4, lane)  # lane * 16 bytes (4 floats/lane = 128 floats/wave!)
    kv = k.v(4, align=4)
    dot, sc, wi_v, tmp = k.v(), k.v(), k.v(), k.v()
    z0 = k.v(); k.i("v_mov_b32", z0, 0)

    # 8 keys per wave -> 64 keys per WG: idx = wgx * 64 + j * 8 + wid
    base_i = k.s(); k.i("s_lshl_b32", base_i, k.wgx, 6); k.i("s_add_u32", base_i, base_i, wid)
    j_s = k.s(); k.i("s_mov_b32", j_s, 0)
    cur_i = k.s(); key_id = k.s(); lo, hi = k.s(), k.s(); ik_b = k.s(2); c4 = k.s()
    h_s = k.s(); h_boff = k.v(); h_woff = k.v()

    lp, lpe = k.label("klp"), k.label("klpe")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, 8); k.br("scc1", lpe)
    k.i("s_lshl_b32", cur_i, j_s, 3); k.i("s_add_u32", cur_i, base_i, cur_i)
    k.i("s_cmp_ge_u32", cur_i, A["n_keys"]); k.br("scc1", lpe)

    if use_cand:
        k.i("s_lshl_b32", c4, cur_i, 2)
        k.i("s_load_b32", key_id, A["cand"], c4); k.i("s_waitcnt", "lgkmcnt(0)")
    else:
        k.i("s_mov_b32", key_id, cur_i)

    # Full 64-bit byte offset: key_id * 512 (128 floats * 4B)
    k.i("s_mul_i32", lo, key_id, 512); k.i("s_mul_hi_u32", hi, key_id, 512)
    k.i("s_add_u32", ik_b[0], A["ik"][0], lo); k.i("s_addc_u32", ik_b[1], A["ik"][1], hi)
    k.gload(128, kv, koff, ik_b, 0, mod="slc")
    k.need(kv)

    k.i("v_mov_b32", sc, 0.0)
    k.i("s_mov_b32", h_s, 0)
    hlp, hlpe = k.label("hlp"), k.label("hlpe")
    k.place(hlp)
    k.i("s_cmp_ge_u32", h_s, 32); k.br("scc1", hlpe)
    # Load iq[h, lane*4..+3] from lds_q + h*512 + koff and iw[h] from lds_w + h*4
    k.i("s_lshl_b32", lo, h_s, 9); k.i("v_add_nc_u32", h_boff, lo, koff)
    k.i("s_lshl_b32", hi, h_s, 2); k.i("v_mov_b32", h_woff, hi)
    k.dload(128, qv, h_boff, lds_q)
    k.dload(32, wi_v, h_woff, lds_w)
    k.need(qv, wi_v)
    k.i("v_mul_f32", dot, qv[0], kv[0])
    k.i("v_fma_f32", dot, qv[1], kv[1], dot)
    k.i("v_fma_f32", dot, qv[2], kv[2], dot)
    k.i("v_fma_f32", dot, qv[3], kv[3], dot)
    k.wave_sum(dot, tmp, sel)
    k.i("v_max_f32", dot, 0.0, dot)
    k.i("v_fma_f32", sc, dot, wi_v, sc)
    k.i("s_add_u32", h_s, h_s, 1); k.br("", hlp)
    k.place(hlpe)

    lst = k.label("ost")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", c4, cur_i, 2); k.i("v_mov_b32", h_woff, c4)
    k.gstore(32, h_woff, sc, A["out"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)

    k.i("s_add_u32", j_s, j_s, 1); k.br("", lp)
    k.place(lpe)
    k.end()


def k_indexer_score():
    _emit_indexer_score("k_indexer_score", use_cand=False)
    _emit_indexer_score("k_indexer_score_cand", use_cand=True)




def _emit_quant_mxfp4_128(name, mode="batch"):
    """Official DeepSeek-V4.1 MXFP4 Indexer K quantizer (E2M1 + UE8M0 per-32 = 68 B/token, 7.53x smaller than FP32!).
    mode='batch': src[M, 128] f32 -> dst_q[dst_off+M, 64] u8 + dst_s[dst_off+M, 4] u8. Grid=(M, 1, 1), Block=(32, 1, 1).
    mode='slot':  src[128] f32    -> dst_q[slot, 64] u8      + dst_s[slot, 4] u8.      Grid=(1, 1, 1), Block=(32, 1, 1).
    mode='dyn':   src[128] f32    -> dst_q[step_u32[slot_idx], 64] + dst_s[...].       Grid=(1, 1, 1), Block=(32, 1, 1).
    mode='multi': src[M, 128] f32 -> dst_q_ptrs[wgx][slots[wgx], 64] + dst_s_ptrs[wgx][slots[wgx], 4]. Grid=(M, 1, 1)."""
    if mode == "batch":
        args = [("src", "p"), ("dst_q", "p"), ("dst_s", "p"), ("dst_off", "u")]
    elif mode == "slot":
        args = [("src", "p"), ("dst_q", "p"), ("dst_s", "p"), ("slot", "u")]
    elif mode == "multi":
        args = [("src", "p"), ("dst_q_ptrs", "p"), ("dst_s_ptrs", "p"), ("slots", "p")]
    else:
        args = [("src", "p"), ("dst_q", "p"), ("dst_s", "p"), ("step_u32", "p"), ("slot_idx", "u")]
    k = Kernel(name, args, threads=32, wgid=1, doc=f"MXFP4 (E2M1+UE8M0/32) 128-dim quantizer ({mode})")
    A = k.arg
    lds_sc = k.lds(16, 4)

    # Resolve source base and destination slot (full 64-bit addressing!)
    src_b = k.s(2); slot_s = k.s()
    dq_p = k.s(2); ds_p = k.s(2)
    if mode == "batch":
        lo, hi = k.s(), k.s()
        k.i("s_mul_i32", lo, k.wgx, 512); k.i("s_mul_hi_u32", hi, k.wgx, 512)
        k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
        k.i("s_add_u32", slot_s, A["dst_off"], k.wgx)
        k.i("s_mov_b32", dq_p[0], A["dst_q"][0]); k.i("s_mov_b32", dq_p[1], A["dst_q"][1])
        k.i("s_mov_b32", ds_p[0], A["dst_s"][0]); k.i("s_mov_b32", ds_p[1], A["dst_s"][1])
    elif mode == "slot":
        k.i("s_mov_b32", src_b[0], A["src"][0]); k.i("s_mov_b32", src_b[1], A["src"][1])
        k.i("s_mov_b32", slot_s, A["slot"])
        k.i("s_mov_b32", dq_p[0], A["dst_q"][0]); k.i("s_mov_b32", dq_p[1], A["dst_q"][1])
        k.i("s_mov_b32", ds_p[0], A["dst_s"][0]); k.i("s_mov_b32", ds_p[1], A["dst_s"][1])
    elif mode == "multi":
        lo, hi = k.s(), k.s()
        k.i("s_mul_i32", lo, k.wgx, 512); k.i("s_mul_hi_u32", hi, k.wgx, 512)
        k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
        o4 = k.s(); o8 = k.s()
        k.i("s_lshl_b32", o4, k.wgx, 2); k.i("s_lshl_b32", o8, k.wgx, 3)
        k.i("s_load_b32", slot_s, A["slots"], o4)
        k.i("s_load_b64", dq_p, A["dst_q_ptrs"], o8)
        k.i("s_load_b64", ds_p, A["dst_s_ptrs"], o8)
        k.i("s_waitcnt", "lgkmcnt(0)")
    else:
        k.i("s_mov_b32", src_b[0], A["src"][0]); k.i("s_mov_b32", src_b[1], A["src"][1])
        off4 = k.s(); k.i("s_lshl_b32", off4, A["slot_idx"], 2)
        k.i("s_load_b32", slot_s, A["step_u32"], off4); k.i("s_waitcnt", "lgkmcnt(0)")
        k.i("s_mov_b32", dq_p[0], A["dst_q"][0]); k.i("s_mov_b32", dq_p[1], A["dst_q"][1])
        k.i("s_mov_b32", ds_p[0], A["dst_s"][0]); k.i("s_mov_b32", ds_p[1], A["dst_s"][1])

    # dst_q_base = dst_q + slot * 64; dst_s_base = dst_s + slot * 4
    q_lo, q_hi, s_lo, s_hi = k.s(), k.s(), k.s(), k.s()
    dq_b, ds_b = k.s(2), k.s(2)
    k.i("s_lshl_b32", q_lo, slot_s, 6); k.i("s_lshr_b32", q_hi, slot_s, 26)
    k.i("s_add_u32", dq_b[0], dq_p[0], q_lo); k.i("s_addc_u32", dq_b[1], dq_p[1], q_hi)
    k.i("s_lshl_b32", s_lo, slot_s, 2); k.i("s_lshr_b32", s_hi, slot_s, 30)
    k.i("s_add_u32", ds_b[0], ds_p[0], s_lo); k.i("s_addc_u32", ds_b[1], ds_p[1], s_hi)

    lane = k.v(); k.lane_ids(lane)
    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    voff_bf = k.v(); k.i("v_lshlrev_b32", voff_bf, 3, lane)
    xv = k.v(4, align=4)
    k.gload(128, xv, voff, src_b, 0); k.need(xv)

    # Per-32-element group max (8 lanes/group: lane 0..7, 8..15, 16..23, 24..31!)
    am = k.v(); t = k.v()
    k.i("v_and_b32", am, 0x7FFFFFFF, xv[0])
    for j in (1, 2, 3):
        k.i("v_and_b32", t, 0x7FFFFFFF, xv[j])
        k.i("v_max_f32", am, am, t)
    # 3 butterfly max reductions within each 8-lane group!
    for swz in (0x041F, 0x081F, 0x101F):  # xor 1, xor 2, xor 4
        k.o(f"\tds_swizzle_b32 {t}, {am} offset:{swz}")
        k.o("\ts_waitcnt lgkmcnt(0)")
        k.i("v_max_f32", am, am, t)

    # UE8M0 exponent: scale = 2^(exp - 127) >= amax / 6.0 -> exp = ceil(log2(amax/6)) + 127
    # If am == 0 -> exp = 127 (scale = 1.0, inv_scale = 1.0, all nibbles 0).
    sc_v = k.v(); exp_u = k.v(); inv_s = k.v()
    k.i("v_mul_f32", sc_v, am, fbits(1.0 / 6.0))
    k.i("v_add_nc_u32", exp_u, 0x7FFFFF, sc_v)
    k.i("v_lshrrev_b32", exp_u, 23, exp_u)
    # Clamp exp_u to [1, 254], and set 127 when am == 0
    k.i("v_max_u32", exp_u, 1, exp_u)
    k.i("v_min_u32", exp_u, 254, exp_u)
    k.i("v_cmp_eq_f32", "vcc_lo", 0.0, am)
    k.i("v_cndmask_b32", exp_u, exp_u, 127, "vcc_lo")
    # inv_scale = 2^(127 - exp_u) = (254 - exp_u) << 23
    k.i("v_sub_nc_u32", inv_s, 254, exp_u)
    k.i("v_lshlrev_b32", inv_s, 23, inv_s)

    # Quantize 4 floats -> 4 E2M1 nibbles packed in pk16 (bits [15:0])!
    # E2M1 magnitudes: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    # Midpoints:       0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    pk16 = k.v(); k.i("v_mov_b32", pk16, 0)
    av, sgn, code = k.v(), k.v(), k.v()
    mids = [fbits(x) for x in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)]
    for j in range(4):
        k.i("v_mul_f32", av, xv[j], inv_s)
        k.i("v_and_b32", sgn, 0x80000000, av)
        k.i("v_lshrrev_b32", sgn, 28, sgn)  # bit 3 = sign
        k.i("v_and_b32", av, 0x7FFFFFFF, av)
        k.i("v_mov_b32", code, 0)
        for ci, mid in enumerate(mids, start=1):
            k.i("v_cmp_ge_f32", "vcc_lo", av, mid)
            k.i("v_cndmask_b32", code, code, ci, "vcc_lo")
        k.i("v_or_b32", code, code, sgn)
        if j > 0:
            k.i("v_lshlrev_b32", code, j * 4, code)
        k.i("v_or_b32", pk16, pk16, code)

    # Combine even lane (bits 15:0) + odd neighbor (bits 31:16) via ds_swizzle xor-1 -> 16 even lanes store 64 B!
    odd_pk = k.v()
    k.o(f"\tds_swizzle_b32 {odd_pk}, {pk16} offset:0x041F")
    k.o("\ts_waitcnt lgkmcnt(0)")
    k.i("v_lshl_or_b32", pk16, odd_pk, 16, pk16)

    # Store 64 bytes (16 x u32 by even lanes 0,2,...,30)
    l_qsk = k.label("qsk")
    k.i("v_and_b32", t, 1, lane)
    k.i("v_cmp_eq_u32", "vcc_lo", 0, t); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_qsk)
    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 1, lane)  # even lane * 2 = 0,4,8,...,60!
    k.gstore(32, qoff, pk16, dq_b, 0)
    k.place(l_qsk); k.i("s_mov_b32", "exec_lo", -1)

    # Pack 4 UE8M0 scale bytes (from lanes 0, 8, 16, 24) into 1 u32 -> lane 0 stores 4 bytes to dst_s[slot]!
    s0_e, s1_e, s2_e, s3_e = k.s(), k.s(), k.s(), k.s()
    k.i("v_readlane_b32", s0_e, exp_u, 0)
    k.i("v_readlane_b32", s1_e, exp_u, 8)
    k.i("v_readlane_b32", s2_e, exp_u, 16)
    k.i("v_readlane_b32", s3_e, exp_u, 24)
    k.i("s_lshl_b32", s1_e, s1_e, 8); k.i("s_or_b32", s0_e, s0_e, s1_e)
    k.i("s_lshl_b32", s2_e, s2_e, 16); k.i("s_or_b32", s0_e, s0_e, s2_e)
    k.i("s_lshl_b32", s3_e, s3_e, 24); k.i("s_or_b32", s0_e, s0_e, s3_e)

    l_ssk = k.label("ssk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ssk)
    z0 = k.v(); sc_pk = k.v()
    k.i("v_mov_b32", z0, 0); k.i("v_mov_b32", sc_pk, s0_e)
    k.gstore(32, z0, sc_pk, ds_b, 0)
    k.place(l_ssk); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def _emit_indexer_score_fp4(name, use_cand=False):
    """WMMA-accelerated Official DeepSeek-V4.1 MXFP4 GPU Lightning Indexer (59 TFLOP/s matrix cores!):
    iq[32, 128] f32 staged as BF16 in LDS (8 KB) -> 16 keys/wave (128 keys/WG) via v_wmma_f32_16x16x16_bf16!
    ZERO wave_sum! Each wave computes 2 exact 8-key blocks and emits blk_max[block_id] in 3 swizzles!
    Grid=(ceil(n_keys / 128), 1, 1), Block=(256, 1, 1)."""
    if use_cand:
        args = [("iq", "p"), ("iw", "p"), ("ik_q", "p"), ("ik_s", "p"), ("cand", "p"), ("out", "p"), ("n_keys", "u"), ("scale_bits", "u")]
    else:
        args = [("iq", "p"), ("iw", "p"), ("ik_q", "p"), ("ik_s", "p"), ("out", "p"), ("blk_max", "p"), ("n_keys", "u"), ("scale_bits", "u")]
    k = Kernel(name, args, threads=256, wgid=1, doc=f"WMMA MXFP4 GPU 1M-context Lightning Indexer (cand={use_cand})")
    A = k.arg
    lds_q = k.lds(32 * 128 * 2, 16)   # 8,192 B: iq[32, 128] as BF16 (row stride = 256 B)
    lds_w = k.lds(32 * 4, 16)         # 128 B: iw[32] * scale_bits

    # 1. Stage iq[32, 128] f32 -> BF16 in lds_q (256 threads x 16 f32 = 4096 f32 -> 8 KB BF16!)
    # Thread tid handles f32 elements [tid*4 .. tid*4+3] across 4 passes (stride 1024 floats = 4096 B)!
    q_goff = k.v(); k.i("v_lshlrev_b32", q_goff, 4, k.tid)  # tid * 16 B
    q_doff = k.v(); k.i("v_lshlrev_b32", q_doff, 3, k.tid)  # tid * 8 B (4 BF16 = 8 B!)
    qv = k.v(4, align=4); bp = k.v(2, align=2); t0 = k.v()
    for p_i in range(4):
        if p_i > 0:
            k.i("v_add_nc_u32", q_goff, 4096, q_goff)
            k.i("v_add_nc_u32", q_doff, 2048, q_doff)
        k.gload(128, qv, q_goff, A["iq"], 0); k.need(qv)
        # Pack (qv[0], qv[1]) -> bp[0], (qv[2], qv[3]) -> bp[1] (truncation BF16)
        k.i("v_lshrrev_b32", t0, 16, qv[0]); k.i("v_and_b32", bp[0], 0xFFFF0000, qv[1]); k.i("v_or_b32", bp[0], bp[0], t0)
        k.i("v_lshrrev_b32", t0, 16, qv[2]); k.i("v_and_b32", bp[1], 0xFFFF0000, qv[3]); k.i("v_or_b32", bp[1], bp[1], t0)
        k.dstore(64, q_doff, bp, lds_q)

    # 2. Stage iw[32] * scale_bits into lds_w (threads 0..31)
    lw_sk = k.label("iw_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 32); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lw_sk)
    w_off = k.v(); k.i("v_lshlrev_b32", w_off, 2, k.tid)
    wv = k.v(); k.gload(32, wv, w_off, A["iw"], 0); k.need(wv)
    k.i("v_mul_f32", wv, wv, A["scale_bits"])
    k.dstore(32, w_off, wv, lds_w)
    k.place(lw_sk); k.i("s_mov_b32", "exec_lo", -1)


    k.free(q_goff, q_doff, qv, bp, t0, w_off, wv)
    k.barrier()

    # Wave owns 16 keys: base_i = (wgx * 8 + wid) * 16 = wgx * 128 + wid * 16
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    base_i = k.s()
    k.i("s_lshl_b32", base_i, k.wgx, 7)
    w16 = k.s(); k.i("s_lshl_b32", w16, wid, 4)
    k.i("s_add_u32", base_i, base_i, w16)
    l_done = k.label("wdone")
    k.i("s_cmp_ge_u32", base_i, A["n_keys"]); k.br("scc1", l_done)

    l15 = k.v(); half = k.v()
    k.i("v_and_b32", l15, 15, lane)
    k.i("v_lshrrev_b32", half, 4, lane)

    # Resolve key_id for lane's column (l15 = 0..15; clamp OOB to n_keys-1 for safe load!)
    cur_v = k.v(); key_v = k.v(); valid_v = k.v()
    k.i("v_add_nc_u32", cur_v, base_i, l15)
    n_m1 = k.s(); k.i("s_sub_u32", n_m1, A["n_keys"], 1)
    k.i("v_min_u32", valid_v, cur_v, n_m1)
    if use_cand:
        c_off = k.v(); k.i("v_lshlrev_b32", c_off, 2, valid_v)
        k.gload(32, key_v, c_off, A["cand"], 0); k.need(key_v)
        k.free(c_off)
    else:
        k.i("v_mov_b32", key_v, valid_v)

    # Compute 64-bit per-lane global pointers: ik_q_ptr = ik_q + key_v * 64, ik_s_ptr = ik_s + key_v * 4!
    qptr = k.v(2, align=2); sptr = k.v(2, align=2)
    lo_v, hi_v = k.v(), k.v()
    k.i("v_lshlrev_b32", lo_v, 6, key_v); k.i("v_lshrrev_b32", hi_v, 26, key_v)
    k.i("v_add_co_u32", qptr[0], "vcc_lo", A["ik_q"][0], lo_v)
    k.i("v_add_co_ci_u32", qptr[1], "vcc_lo", A["ik_q"][1], hi_v, "vcc_lo")

    k.i("v_lshlrev_b32", lo_v, 2, key_v); k.i("v_lshrrev_b32", hi_v, 30, key_v)
    k.i("v_add_co_u32", sptr[0], "vcc_lo", A["ik_s"][0], lo_v)
    k.i("v_add_co_ci_u32", sptr[1], "vcc_lo", A["ik_s"][1], hi_v, "vcc_lo")
    k.free(lo_v, hi_v, key_v, valid_v)

    # Load ALL 4 scale bytes + ALL 64 MXFP4 bytes for this key right up front (overlapped DRAM loads!)
    sc_pk = k.v()
    pk_all = [k.v(4, align=4) for _ in range(4)]  # 4 x 16 B = 64 B = 128 E2M1 nibbles!
    k.gload(32, sc_pk, sptr, "off", 0, mod="slc")
    for sg in range(4):
        k.gload(128, pk_all[sg], qptr, "off", sg * 16, mod="slc")
    k.free(qptr, sptr)

    # WMMA accumulators: C0 (heads 0..15 x 16 keys), C1 (heads 16..31 x 16 keys)
    C0 = k.v(8, align=4); C1 = k.v(8, align=4)
    for j in range(8):
        k.i("v_mov_b32", C0[j], 0.0); k.i("v_mov_b32", C1[j], 0.0)

    fa0 = k.v(8, align=4); fa1 = k.v(8, align=4); fb = k.v(8, align=4)
    ra_off = k.v(); k.i("v_lshlrev_b32", ra_off, 8, l15)  # l15 * 256 B (row stride of lds_q!)
    base_e, nib, mag, sgn, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()

    def decode_e2m1_bf16(dst, w32, bit_pos):
        """Pure 6-inst VALU E2M1*UE8M0 -> BF16 (ZERO LDS loads, ZERO s_waitcnt, ZERO f32 multiply!)."""
        if bit_pos == 0:
            k.i("v_and_b32", nib, 15, w32)
        else:
            k.i("v_bfe_u32", nib, w32, bit_pos, 4)
        k.i("v_and_b32", mag, 7, nib)
        k.i("v_and_b32", sgn, 8, nib); k.i("v_lshlrev_b32", sgn, 12, sgn)  # bit 15 = BF16 sign!
        # delta = (mag == 1) ? 0 : (mag << 6)
        k.i("v_lshlrev_b32", dst, 6, mag)
        k.i("v_cmp_eq_u32", "vcc_lo", 1, mag); k.i("v_cndmask_b32", dst, dst, 0, "vcc_lo")
        k.i("v_add_nc_u32", dst, base_e, dst)
        k.i("v_or_b32", dst, dst, sgn)
        k.i("v_cmp_eq_u32", "vcc_lo", 0, mag); k.i("v_cndmask_b32", dst, dst, 0, "vcc_lo")

    k.need(sc_pk)
    for sg in range(4):
        k.need(pk_all[sg])
        # base_e = ((e - 127) << 7) + 0x3F00 = ((e - 1) << 7)!! Wait: check!
        # e = 127 (scale=1.0): (127 - 1) << 7 = 126 << 7 = 0x3F00 (0.5 in BF16!) -> EXACT!!
        # e = 128 (scale=2.0): 127 << 7 = 0x3F80 (1.0 in BF16!) -> EXACT!!
        # e = 126 (scale=0.5): 125 << 7 = 0x3E80 (0.25 in BF16!) -> EXACT!!
        if sg == 0:
            k.i("v_and_b32", base_e, 0xFF, sc_pk)
        else:
            k.i("v_bfe_u32", base_e, sc_pk, sg * 8, 8)
        k.i("v_max_u32", base_e, 1, base_e)
        k.i("v_min_u32", base_e, 251, base_e)
        k.i("v_sub_nc_u32", base_e, base_e, 1)
        k.i("v_lshlrev_b32", base_e, 7, base_e)

        for kc in range(2):
            k_byte = (sg * 2 + kc) * 32
            k.dload(128, fa0[0:4], ra_off, lds_q + k_byte)
            k.dload(128, fa0[4:8], ra_off, lds_q + k_byte + 16)
            k.dload(128, fa1[0:4], ra_off, lds_q + 16 * 256 + k_byte)
            k.dload(128, fa1[4:8], ra_off, lds_q + 16 * 256 + k_byte + 16)

            for u2 in range(2):
                w32 = pk_all[sg][kc * 2 + u2]
                for p4 in range(4):
                    b_lo = p4 * 8
                    decode_e2m1_bf16(f0, w32, b_lo)
                    decode_e2m1_bf16(f1, w32, b_lo + 4)
                    k.i("v_lshl_or_b32", fb[u2 * 4 + p4], f1, 16, f0)

            k.need(fa0, fa1)
            k.i("v_wmma_f32_16x16x16_bf16", C0, fa0, fb, C0)
            k.i("v_wmma_f32_16x16x16_bf16", C1, fa1, fb, C1)

    # Weighted ReLU reduction over all 32 heads (C0[j] -> head 2*j + half, C1[j] -> head 16 + 2*j + half)!
    sc = k.v(); k.i("v_mov_b32", sc, 0.0)
    h_off = k.v(); k.i("v_lshlrev_b32", h_off, 2, half)  # 0 or 4
    w0, w1 = k.v(), k.v()
    for j in range(8):
        k.dload(32, w0, h_off, lds_w + j * 8)
        k.dload(32, w1, h_off, lds_w + 64 + j * 8)
        k.need(w0, w1)
        k.i("v_max_f32", C0[j], 0.0, C0[j]); k.i("v_fma_f32", sc, C0[j], w0, sc)
        k.i("v_max_f32", C1[j], 0.0, C1[j]); k.i("v_fma_f32", sc, C1[j], w1, sc)

    # Merge half=0 + half=1 via ds_bpermute (lane ^ 16)!
    p_idx = k.v(); p_sc = k.v()
    k.i("v_xor_b32", p_idx, 16, lane); k.i("v_lshlrev_b32", p_idx, 2, p_idx)
    k.o(f"\tds_bpermute_b32 {p_sc}, {p_idx}, {sc}")
    k.o("\ts_waitcnt lgkmcnt(0)")
    k.i("v_add_f32", sc, sc, p_sc)

    # Lanes 0..15 hold the exact final scores of keys base_i .. base_i+15!
    l_ost = k.label("ost")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 16)
    k.i("v_cmp_lt_u32", "s0", cur_v, A["n_keys"])
    k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
    k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ost)
    o_off = k.v(); k.i("v_lshlrev_b32", o_off, 2, cur_v)
    k.gstore(32, o_off, sc, A["out"], 0)
    k.place(l_ost); k.i("s_mov_b32", "exec_lo", -1)

    # Compute blk_max for 2 contiguous 8-key blocks (lanes 0..7 -> blk0, lanes 8..15 -> blk0+1)!
    if not use_cand:
        bm = k.v()
        k.i("v_cmp_lt_u32", "vcc_lo", cur_v, A["n_keys"])
        k.i("v_cndmask_b32", bm, fbits(-1e30), sc, "vcc_lo")
        t_bm = k.v()
        for swz in (0x041F, 0x081F, 0x101F):
            k.o(f"\tds_swizzle_b32 {t_bm}, {bm} offset:{swz}")
            k.o("\ts_waitcnt lgkmcnt(0)")
            k.i("v_max_f32", bm, bm, t_bm)
        # Lane 0 writes blk_id = base_i >> 3, Lane 8 writes blk_id + 1 (if base_i + 8 < n_keys)!
        l_bm = k.label("bmst")
        k.i("v_and_b32", t_bm, 7, lane)
        k.i("v_cmp_eq_u32", "vcc_lo", 0, t_bm)
        k.i("v_cmp_lt_u32", "s0", lane, 16); k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
        k.i("v_cmp_lt_u32", "s0", cur_v, A["n_keys"]); k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
        k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_bm)
        b_off = k.v(); k.i("v_lshrrev_b32", b_off, 3, cur_v); k.i("v_lshlrev_b32", b_off, 2, b_off)
        k.gstore(32, b_off, bm, A["blk_max"], 0)
        k.place(l_bm); k.i("s_mov_b32", "exec_lo", -1)

    k.place(l_done)
    k.end()


def k_mxfp4_indexer_suite():
    _emit_quant_mxfp4_128("k_quant_mxfp4_128", mode="batch")
    _emit_quant_mxfp4_128("k_quant_mxfp4_128_slot", mode="slot")
    _emit_quant_mxfp4_128("k_quant_mxfp4_128_slot_dyn", mode="dyn")
    _emit_quant_mxfp4_128("k_quant_mxfp4_128_multi", mode="multi")
    _emit_indexer_score_fp4("k_indexer_score_fp4", use_cand=False)
    _emit_indexer_score_fp4("k_indexer_score_fp4_cand", use_cand=True)




def _emit_copy_slot_bf16(name, dyn=False):
    """Copy src[dim] f32 -> dst_bf16[slot, dim] u16 (BF16 RNE), full 64-bit slot offset (1M+ tokens safe!).
    Grid=(ceil(dim/512), 1, 1), Block=(256, 1, 1). Each thread packs 2 f32 -> 1 u32 (2 BF16)."""
    args = ([("src", "p"), ("dst", "p"), ("step_u32", "p"), ("slot_idx", "u"), ("dim", "u")]
            if dyn else
            [("src", "p"), ("dst", "p"), ("slot", "u"), ("dim", "u")])
    k = Kernel(name, args, threads=256, wgid=1, doc=f"F32->BF16 RNE copy into 64-bit slot (dyn={dyn})")
    A = k.arg
    if dyn:
        o4 = k.s(); sl = k.s()
        k.i("s_lshl_b32", o4, A["slot_idx"], 2)
        k.i("s_load_b32", sl, A["step_u32"], o4); k.i("s_waitcnt", "lgkmcnt(0)")
    else:
        sl = A["slot"]
    d2, lo, hi = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", d2, A["dim"], 1)
    k.i("s_mul_i32", lo, sl, d2); k.i("s_mul_hi_u32", hi, sl, d2)
    db = k.s(2)
    k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    base = k.s(); idx = k.v(); done = k.label("done")
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    half_d = k.s(); k.i("s_lshr_b32", half_d, A["dim"], 1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, half_d); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    soff = k.v(); doff = k.v()
    k.i("v_lshlrev_b32", soff, 3, idx); k.i("v_lshlrev_b32", doff, 2, idx)
    v2 = k.v(2, align=2); r0, r1, pk = k.v(), k.v(), k.v()
    k.gload(64, v2, soff, A["src"], 0); k.need(v2)
    # RNE round f32 -> bf16 for both elements
    k.i("v_lshrrev_b32", r0, 16, v2[0]); k.i("v_and_b32", r0, 1, r0)
    k.i("v_add_nc_u32", r0, 0x7FFF, r0); k.i("v_add_nc_u32", v2[0], v2[0], r0)
    k.i("v_lshrrev_b32", r1, 16, v2[1]); k.i("v_and_b32", r1, 1, r1)
    k.i("v_add_nc_u32", r1, 0x7FFF, r1); k.i("v_add_nc_u32", v2[1], v2[1], r1)
    k.i("v_lshrrev_b32", r0, 16, v2[0]); k.i("v_and_b32", r1, 0xFFFF0000, v2[1])
    k.i("v_or_b32", pk, r1, r0)
    k.gstore(32, doff, pk, db, 0)
    k.place(done); k.end()


def k_copy_slot_bf16_suite():
    _emit_copy_slot_bf16("k_copy_slot_bf16", dyn=False)
    _emit_copy_slot_bf16("k_copy_slot_dyn_bf16", dyn=True)




def _emit_quant_fp4_512(name, mode="batch"):
    """Official DeepSeek-V4.1 Main KV FP4 quantizer (per-16 E4M3 scale, 288 B/token = 7.11x smaller than FP32!):
    Row layout (288 B): [0..255] = 512 E2M1 nibbles (2/byte, lo=even, hi=odd); [256..287] = 32 E4M3 scales (1/16 elems).
    Block=(128, 1, 1) = 4 waves (128 dims/wave, 4 elems/lane, 4 lanes/16-elem group!).
    mode='batch': src[M, 512] f32 -> dst[dst_off+M, 288] u8. Grid=(M, 1, 1).
    mode='slot':  src[512] f32    -> dst[slot, 288] u8.      Grid=(1, 1, 1).
    mode='dyn':   src[512] f32    -> dst[step_u32[slot_idx], 288] u8. Grid=(1, 1, 1).
    mode='multi': src[M, 512] f32 -> dst_ptrs[wgx][slots[wgx], 288] u8. Grid=(M, 1, 1)."""
    if mode == "batch":
        args = [("src", "p"), ("dst", "p"), ("dst_off", "u")]
    elif mode == "slot":
        args = [("src", "p"), ("dst", "p"), ("slot", "u")]
    elif mode == "multi":
        args = [("src", "p"), ("dst_ptrs", "p"), ("slots", "p")]
    else:
        args = [("src", "p"), ("dst", "p"), ("step_u32", "p"), ("slot_idx", "u")]
    k = Kernel(name, args, threads=128, wgid=1, doc=f"Official DeepSeek-V4.1 FP4 (per-16 E4M3, 288B) 512-dim KV quantizer ({mode})")
    A = k.arg

    src_b = k.s(2); slot_s = k.s(); dst_p = k.s(2)
    if mode == "batch":
        lo, hi = k.s(), k.s()
        k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
        k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
        k.i("s_add_u32", slot_s, A["dst_off"], k.wgx)
        k.i("s_mov_b32", dst_p[0], A["dst"][0]); k.i("s_mov_b32", dst_p[1], A["dst"][1])
    elif mode == "slot":
        k.i("s_mov_b32", src_b[0], A["src"][0]); k.i("s_mov_b32", src_b[1], A["src"][1])
        k.i("s_mov_b32", slot_s, A["slot"])
        k.i("s_mov_b32", dst_p[0], A["dst"][0]); k.i("s_mov_b32", dst_p[1], A["dst"][1])
    elif mode == "multi":
        lo, hi = k.s(), k.s()
        k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
        k.i("s_add_u32", src_b[0], A["src"][0], lo); k.i("s_addc_u32", src_b[1], A["src"][1], hi)
        o4 = k.s(); o8 = k.s()
        k.i("s_lshl_b32", o4, k.wgx, 2); k.i("s_lshl_b32", o8, k.wgx, 3)
        k.i("s_load_b32", slot_s, A["slots"], o4)
        k.i("s_load_b64", dst_p, A["dst_ptrs"], o8)
        k.i("s_waitcnt", "lgkmcnt(0)")
    else:
        k.i("s_mov_b32", src_b[0], A["src"][0]); k.i("s_mov_b32", src_b[1], A["src"][1])
        o4 = k.s(); k.i("s_lshl_b32", o4, A["slot_idx"], 2)
        k.i("s_load_b32", slot_s, A["step_u32"], o4); k.i("s_waitcnt", "lgkmcnt(0)")
        k.i("s_mov_b32", dst_p[0], A["dst"][0]); k.i("s_mov_b32", dst_p[1], A["dst"][1])

    # dst_base = dst + slot * 288 (full 64-bit byte offset -> safe up to 14M+ tokens!)
    d_lo, d_hi = k.s(), k.s(); dst_b = k.s(2)
    k.i("s_mul_i32", d_lo, slot_s, 288); k.i("s_mul_hi_u32", d_hi, slot_s, 288)
    k.i("s_add_u32", dst_b[0], dst_p[0], d_lo); k.i("s_addc_u32", dst_b[1], dst_p[1], d_hi)

    # 128 threads = 4 waves, tid = 0..127 -> each thread loads 4 contiguous f32 at tid * 16 bytes!
    # Every 4 consecutive lanes (lane & ~3 .. +3) form ONE exact 16-element E4M3 scale group!
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, k.tid)
    xv = k.v(4, align=4)
    k.gload(128, xv, voff, src_b, 0); k.need(xv)

    # Group max across 4 lanes (16 elements): 2 ds_swizzle butterfly maxes (xor 1, xor 2)!
    am = k.v(); t = k.v()
    k.i("v_and_b32", am, 0x7FFFFFFF, xv[0])
    for j in (1, 2, 3):
        k.i("v_and_b32", t, 0x7FFFFFFF, xv[j])
        k.i("v_max_f32", am, am, t)
    for swz in (0x041F, 0x081F):  # xor 1, xor 2 -> exact max over 4 lanes = 16 elements!
        k.o(f"\tds_swizzle_b32 {t}, {am} offset:{swz}")
        k.o("\ts_waitcnt lgkmcnt(0)")
        k.i("v_max_f32", am, am, t)

    # Convert sc = min(am / 6.0, 448.0) -> exact E4M3FN byte b in [0..126], and exact scale_f32!
    sc = k.v(); b_n = k.v(); b_s = k.v(); e4b = k.v(); sc_f = k.v(); inv_s = k.v()
    k.i("v_mul_f32", sc, am, fbits(1.0 / 6.0))
    k.i("v_min_f32", sc, fbits(448.0), sc)
    # Normal path (sc >= 2^-6 = 0.015625): round up slightly so scale >= am/6, or nearest E4M3 (use ceil/round-up for clipping safety -> add 0xFFFFF!)
    # Nearest E4M3: add 0x80000 -> >>20 - 0x3C0, clamp [8, 126]
    k.i("v_add_nc_u32", b_n, 0x80000, sc)
    k.i("v_lshrrev_b32", b_n, 20, b_n)
    k.i("v_sub_nc_u32", b_n, b_n, 0x3C0)
    k.i("v_max_u32", b_n, 8, b_n)
    k.i("v_min_u32", b_n, 126, b_n)
    # Subnormal path (sc < 0.015625): b_s = min(7, round(sc * 512.0))
    k.i("v_mul_f32", t, sc, fbits(512.0))
    k.i("v_add_f32", t, t, fbits(0.5))
    k.i("v_cvt_u32_f32", b_s, t)
    k.i("v_min_u32", b_s, 7, b_s)
    k.i("v_cmp_ge_f32", "vcc_lo", sc, fbits(0.015625))
    k.i("v_cndmask_b32", e4b, b_s, b_n, "vcc_lo")
    # Ensure non-zero amax never quantizes scale to 0 (floor at smallest subnormal 1 = 2^-9 if am > 0)
    k.i("v_cmp_gt_f32", "vcc_lo", am, 0.0)
    k.i("v_max_u32", t, 1, e4b)
    k.i("v_cndmask_b32", e4b, 0, t, "vcc_lo")

    # Reconstruct exact scale_f32 from e4b -> inv_s = rcp(scale_f32) (0 if e4b == 0)!
    k.i("v_add_nc_u32", b_n, 0x3C0, e4b); k.i("v_lshlrev_b32", b_n, 20, b_n)
    k.i("v_cvt_f32_u32", b_s, e4b); k.i("v_mul_f32", b_s, b_s, fbits(2.0 ** -9))
    k.i("v_cmp_ge_u32", "vcc_lo", e4b, 8)
    k.i("v_cndmask_b32", sc_f, b_s, b_n, "vcc_lo")
    k.i("v_rcp_f32", inv_s, sc_f)
    k.i("v_cmp_eq_u32", "vcc_lo", 0, e4b)
    k.i("v_cndmask_b32", inv_s, inv_s, 0.0, "vcc_lo")

    # Quantize 4 floats -> 4 E2M1 nibbles packed in pk16 (bits [15:0])!
    pk16 = k.v(); k.i("v_mov_b32", pk16, 0)
    av, sgn, code = k.v(), k.v(), k.v()
    mids = [fbits(x) for x in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)]
    for j in range(4):
        k.i("v_mul_f32", av, xv[j], inv_s)
        k.i("v_and_b32", sgn, 0x80000000, av)
        k.i("v_lshrrev_b32", sgn, 28, sgn)
        k.i("v_and_b32", av, 0x7FFFFFFF, av)
        k.i("v_mov_b32", code, 0)
        for ci, mid in enumerate(mids, start=1):
            k.i("v_cmp_ge_f32", "vcc_lo", av, mid)
            k.i("v_cndmask_b32", code, code, ci, "vcc_lo")
        k.i("v_or_b32", code, code, sgn)
        if j > 0:
            k.i("v_lshlrev_b32", code, j * 4, code)
        k.i("v_or_b32", pk16, pk16, code)

    # Combine even lane (lo 16b) + odd neighbor (hi 16b) -> 64 even threads store 256 B (64 x u32)!
    odd_pk = k.v()
    k.o(f"\tds_swizzle_b32 {odd_pk}, {pk16} offset:0x041F")
    k.o("\ts_waitcnt lgkmcnt(0)")
    k.i("v_lshl_or_b32", pk16, odd_pk, 16, pk16)

    l_qsk = k.label("qsk")
    k.i("v_and_b32", t, 1, k.tid)
    k.i("v_cmp_eq_u32", "vcc_lo", 0, t); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_qsk)
    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 1, k.tid)  # even tid * 2 = 0, 4, 8, ..., 252!
    k.gstore(32, qoff, pk16, dst_b, 0)
    k.place(l_qsk); k.i("s_mov_b32", "exec_lo", -1)

    # Each wave has 8 E4M3 scale bytes (at lanes 0,4,8,12,16,20,24,28)! Pack into 2 x u32 -> lane 0 stores 8 B at dst_b + 256 + wid*8!
    s_w0, s_w1, s_t = k.s(), k.s(), k.s()
    k.i("v_readlane_b32", s_w0, e4b, 0)
    for bi, ln in ((8, 4), (16, 8), (24, 12)):
        k.i("v_readlane_b32", s_t, e4b, ln); k.i("s_lshl_b32", s_t, s_t, bi); k.i("s_or_b32", s_w0, s_w0, s_t)
    k.i("v_readlane_b32", s_w1, e4b, 16)
    for bi, ln in ((8, 20), (16, 24), (24, 28)):
        k.i("v_readlane_b32", s_t, e4b, ln); k.i("s_lshl_b32", s_t, s_t, bi); k.i("s_or_b32", s_w1, s_w1, s_t)

    l_ssk = k.label("ssk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ssk)
    soff = k.v(); spk = k.v(2, align=2)
    w8 = k.s(); k.i("s_lshl_b32", w8, wid, 3)
    k.i("v_mov_b32", soff, w8); k.i("v_mov_b32", spk[0], s_w0); k.i("v_mov_b32", spk[1], s_w1)
    k.gstore(64, soff, spk, dst_b, 256)
    k.place(l_ssk); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_quant_fp4_512_suite():
    _emit_quant_fp4_512("k_quant_fp4_512", mode="batch")
    _emit_quant_fp4_512("k_quant_fp4_512_slot", mode="slot")
    _emit_quant_fp4_512("k_quant_fp4_512_slot_dyn", mode="dyn")
    _emit_quant_fp4_512("k_quant_fp4_512_multi", mode="multi")




def k_gather_rows_bf16():
    """Fused 128-bit row gather + F32->BF16 RNE pack: dst_bf[wgy, i] = bf16_rne(src[idx[wgy], i]).
    Eliminates intermediate F32 lg_ex buffer & 2nd dispatch (39 ms -> ~1.5 ms at B=64!).
    Grid=(ceil(dim/1024), n_rows, 1), Block=(256, 1, 1). Each thread handles 4 floats -> 2 packed BF16 u32s!"""
    k = Kernel(
        "k_gather_rows_bf16",
        [("src", "p"), ("idx", "p"), ("dst", "p"), ("dim", "u")],
        threads=256, wgid=2, doc="Fused 128-bit row gather + F32->BF16 RNE pack",
    )
    A = k.arg
    done = k.label("done")
    # Load row_idx = idx[wgy]
    r4 = k.s(); k.i("s_lshl_b32", r4, k.wgy, 2)
    src_r = k.s(); k.sload(32, src_r, A["idx"], r4); k.need(src_r)

    # src_base = src + src_r * dim * 4; dst_base = dst + wgy * dim * 2
    d4, d2, lo, hi = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", d4, A["dim"], 2); k.i("s_lshl_b32", d2, A["dim"], 1)
    sb, db = k.s(2), k.s(2)
    k.i("s_mul_i32", lo, src_r, d4); k.i("s_mul_hi_u32", hi, src_r, d4)
    k.i("s_add_u32", sb[0], A["src"][0], lo); k.i("s_addc_u32", sb[1], A["src"][1], hi)
    k.i("s_mul_i32", lo, k.wgy, d2); k.i("s_mul_hi_u32", hi, k.wgy, d2)
    k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    base = k.s(); col = k.v()
    k.i("s_lshl_b32", base, k.wgx, 10)  # wgx * 1024 floats
    t4 = k.v(); k.i("v_lshlrev_b32", t4, 2, k.tid)
    k.i("v_add_nc_u32", col, base, t4)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    soff, doff = k.v(), k.v()
    k.i("v_lshlrev_b32", soff, 2, col); k.i("v_lshlrev_b32", doff, 1, col)
    v4 = k.v(4, align=4); pk2 = k.v(2, align=2); r0, r1 = k.v(), k.v()
    k.gload(128, v4, soff, sb, 0); k.need(v4)
    for j in range(2):
        a, b = v4[2 * j], v4[2 * j + 1]
        k.i("v_lshrrev_b32", r0, 16, a); k.i("v_and_b32", r0, 1, r0); k.i("v_add_nc_u32", r0, 0x7FFF, r0); k.i("v_add_nc_u32", a, a, r0)
        k.i("v_lshrrev_b32", r1, 16, b); k.i("v_and_b32", r1, 1, r1); k.i("v_add_nc_u32", r1, 0x7FFF, r1); k.i("v_add_nc_u32", b, b, r1)
        k.i("v_lshrrev_b32", r0, 16, a); k.i("v_and_b32", r1, 0xFFFF0000, b); k.i("v_or_b32", pk2[j], r1, r0)
    k.gstore(64, doff, pk2, db, 0)
    k.place(done); k.end()


def build_all():
    k_rmsnorm()
    k_rope()
    k_swiglu()
    k_bf16_gemv()
    k_sparse_attn()
    k_add_scaled()
    k_hc_post()
    k_copy_slot()
    k_vec_ss()
    k_hc_pre_buf()
    for nt in (2, 3, 4, 5, 6): k_bf16_gemv_nt(nt)
    for nt in (1, 2, 3, 4, 5, 6, 8, 16): k_f32_gemv_sk8(nt)
    k_hc_sinkhorn_sk8()
    k_mxfp4_me('k_mxfp4_w1w3_me', RPW=1)
    k_mxfp4_me('k_mxfp4_w2_me', RPW=2)
    k_swiglu_me()
    k_reduce_add_rows()
    k_sparse_attn_2kv()
    k_comp_merge2()
    k_comp_merge2_multi()
    k_router_top6()
    k_rope_dyn()
    k_copy_slot_dyn()
    k_sparse_attn_2kv_dyn()
    k_reduce_add_bf16()
    k_f8sw_1280_l16()
    k_hc_post_bf16()
    k_router_top6_batch()
    k_copy_slot_batch()
    k_sparse_attn_2kv_batch()
    k_rope_multi()
    k_copy_slot_multi()
    k_copy_slot_ptrs()
    k_commit_win_kv()
    k_sparse_attn_2kv_multi()
    k_mxfp4_indexer_suite()
    k_quant_fp4_512_suite()
    k_gather_rows_bf16()
    k_reduce_tok_bf16()
    k_hc_batch_post_bf16()
    k_hc_mean()


def k_f32_gemv():
    """F32 GEMV + optional inv_rms scale: y[r] = dot(W[r,:], x[:]).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1) (4 waves, 1 wave/row, dwordx4 coalesced)."""
    k = Kernel(
        "k_f32_gemv",
        [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc="F32 GEMV (4 waves/block, dwordx4)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v()
    k.lane_ids(lane)
    wid = k.s()
    k.wave_id(wid)

    row = k.s()
    k.i("s_lshl_b32", row, k.wgx, 2)
    k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"])
    k.br("scc1", done)

    k4 = k.s()
    k.i("s_lshl_b32", k4, A["k"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, k4)
    k.i("s_mul_hi_u32", r_hi, row, k4)
    w_base = k.s(2)
    k.i("s_add_u32", w_base[0], A["w"][0], r_lo)
    k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)

    acc = k.v()
    k.i("v_mov_b32", acc, 0.0)
    col = k.v()
    k.i("v_lshlrev_b32", col, 2, lane)  # 4 floats/lane -> 128 floats/wave step
    wv = k.v(4, align=4)
    xv = k.v(4, align=4)
    off = k.v()

    lp = k.label("f32_lp")
    lp_end = k.label("f32_end")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", lp_end)
    k.i("v_lshlrev_b32", off, 2, col)
    k.gload(128, wv, off, w_base, 0)
    k.gload(128, xv, off, A["x"], 0)
    k.need(wv, xv)
    for j in range(4):
        k.i("v_fma_f32", acc, wv[j], xv[j], acc)
    k.i("v_add_nc_u32", col, 128, col)
    k.i("s_mov_b32", "exec_lo", -1)
    k.br("", lp)
    k.place(lp_end)
    k.i("s_mov_b32", "exec_lo", -1)

    t = k.v()
    k.wave_sum(acc, t, k.permsel())
    l_st = k.label("f32_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", l_st)
    k.i("s_lshl_b32", r_lo, row, 2)
    k.i("v_mov_b32", off, r_lo)
    k.gstore(32, off, acc, A["y"], 0)
    k.place(l_st)
    k.i("s_mov_b32", "exec_lo", -1)
    k.place(done)
    k.end()


def k_hc_pre():
    """Collapse 4 Hyper-Connection copies into 1: out[i] = sum_{c=0..3} pre[c] * h[c, i].
    Grid=(ceil(dim/256), 1, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_hc_pre",
        [("h", "p"), ("p0", "u"), ("p1", "u"), ("p2", "u"), ("p3", "u"), ("out", "p"), ("dim", "u")],
        threads=256, wgid=1, doc="HC pre collapse (hc_mult=4)",
    )
    A = k.arg
    done = k.label("done")
    base = k.s()
    idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)

    off = k.v()
    k.i("v_lshlrev_b32", off, 2, idx)
    stride = k.s()
    k.i("s_lshl_b32", stride, A["dim"], 2)
    hb = [A["h"]]
    for _ in range(3):
        nb = k.s(2)
        k.add64(nb, hb[-1], stride)
        hb.append(nb)

    v = [k.v() for _ in range(4)]
    for c in range(4):
        k.gload(32, v[c], off, hb[c], 0)
    k.need(*v)
    acc = k.v()
    k.i("v_mul_f32", acc, v[0], A["p0"])
    k.i("v_fma_f32", acc, v[1], A["p1"], acc)
    k.i("v_fma_f32", acc, v[2], A["p2"], acc)
    k.i("v_fma_f32", acc, v[3], A["p3"], acc)
    k.gstore(32, off, acc, A["out"], 0)
    k.place(done)
    k.end()


def k_hc_post():
    """Expand sublayer output + 4x4 Sinkhorn residual mix in-place:
    h_out[j, i] = post[j] * sub[i] + sum_{r=0..3} comb[r, j] * h_in[r, i].
    post: [4] f32, comb: [16] f32 (row-major comb[r*4 + j]). Grid=(ceil(dim/256),1,1), Block=(256,1,1)."""
    k = Kernel(
        "k_hc_post",
        [("sub", "p"), ("h_in", "p"), ("post", "p"), ("comb", "p"), ("h_out", "p"), ("dim", "u")],
        threads=256, wgid=1, doc="HC post expand + 4x4 mix",
    )
    A = k.arg
    done = k.label("done")
    base = k.s()
    idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)

    # Vector load post[0..3] and comb[0..15] (100% coherent with fresh GPU/CPU writes!)
    z0 = k.v()
    k.i("v_mov_b32", z0, 0)
    ps = k.v(4, align=4)
    cm = [k.v(4, align=4) for _ in range(4)]
    k.gload(128, ps, z0, A["post"], 0)
    for r in range(4):
        k.gload(128, cm[r], z0, A["comb"], r * 16)

    off = k.v()
    k.i("v_lshlrev_b32", off, 2, idx)
    stride = k.s()
    k.i("s_lshl_b32", stride, A["dim"], 2)
    hi_b = [A["h_in"]]
    ho_b = [A["h_out"]]
    for _ in range(3):
        b1, b2 = k.s(2), k.s(2)
        k.add64(b1, hi_b[-1], stride)
        k.add64(b2, ho_b[-1], stride)
        hi_b.append(b1); ho_b.append(b2)

    sv = k.v()
    rv = [k.v() for _ in range(4)]
    k.gload(32, sv, off, A["sub"], 0)
    for r in range(4):
        k.gload(32, rv[r], off, hi_b[r], 0)
    k.need(sv, *rv, ps, *cm)

    acc = k.v()
    for j in range(4):
        k.i("v_mul_f32", acc, sv, ps[j])
        for r in range(4):
            k.i("v_fma_f32", acc, rv[r], cm[r][j], acc)
        k.gstore(32, off, acc, ho_b[j], 0)

    k.place(done)
    k.end()


def k_copy_slot():
    """Copy dim floats from src into dst[slot * dim]. Grid=(ceil(dim/256),1,1), Block=(256,1,1)."""
    k = Kernel(
        "k_copy_slot",
        [("src", "p"), ("dst", "p"), ("slot", "u"), ("dim", "u")],
        threads=256, wgid=1, doc="copy vector to KV cache slot",
    )
    A = k.arg
    done = k.label("done")
    base = k.s()
    idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)

    d4, lo, hi = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", d4, A["dim"], 2)
    k.i("s_mul_i32", lo, A["slot"], d4); k.i("s_mul_hi_u32", hi, A["slot"], d4)
    db = k.s(2)
    k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)
    off = k.v()
    k.i("v_lshlrev_b32", off, 2, idx)
    v = k.v()
    k.gload(32, v, off, A["src"], 0)
    k.need(v)
    k.gstore(32, off, v, db, 0)
    k.place(done)
    k.end()


def k_mxfp4_gemv():
    """Ultra-fast 1-wave-per-row contiguous MXFP4 GEMV (128 threads = 4 waves = 4 rows/block).
    Each lane loads 16 bytes (dwordx4 = 32 MXFP4 weights = 1 scale block) + 1 scale byte + 32 x floats.
    Uses 2 KB LDS table (byte -> two f32 e2m1_raw values) so 2 weights decode in 1 ds_load_b64!
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). K must be multiple of 32."""
    k = Kernel(
        "k_mxfp4_gemv",
        [("w", "p"), ("s", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc="contiguous 1-wave/row MXFP4 GEMV",
    )
    A = k.arg
    done = k.label("done")
    tab = k.lds(2048, 8)

    # Build 256-entry f32x2 LDS lookup table (2 entries per thread for 128 threads)
    with k.phase():
        e, c, t1, t2, ta = k.v(), k.v(), k.v(), k.v(), k.v()
        f = k.v(2, align=2)
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, 128, k.tid)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, e)
                else: k.i("v_lshrrev_b32", c, 4, e)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2)
                k.i("v_cvt_f32_f16", f[h], t1)
            k.i("v_lshlrev_b32", ta, 3, e)
            k.dstore(64, ta, f, tab)
    k.barrier()

    lane = k.v()
    k.lane_ids(lane)
    wid = k.s()
    k.wave_id(wid)
    row = k.s()
    k.i("s_lshl_b32", row, k.wgx, 2)
    k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"])
    k.br("scc1", done)

    # w_base = w + row * (k/2), s_base = s + row * (k/32)
    kh, ks = k.s(), k.s()
    k.i("s_lshr_b32", kh, A["k"], 1)
    k.i("s_lshr_b32", ks, A["k"], 5)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, kh)
    k.i("s_mul_hi_u32", r_hi, row, kh)
    w_base = k.s(2)
    k.i("s_add_u32", w_base[0], A["w"][0], r_lo)
    k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)

    k.i("s_mul_i32", r_lo, row, ks)
    k.i("s_mul_hi_u32", r_hi, row, ks)
    s_base = k.s(2)
    k.i("s_add_u32", s_base[0], A["s"][0], r_lo)
    k.i("s_addc_u32", s_base[1], A["s"][1], r_hi)

    acc = k.v()
    k.i("v_mov_b32", acc, 0.0)
    blk = k.v()
    k.i("v_mov_b32", blk, lane)  # each lane handles block blk, blk+32, blk+64... (32 weights/block)

    wv = k.v(4, align=4)
    sc = k.v()
    xv = [k.v(4, align=4) for _ in range(4)]  # load x in 2 halves of 16 floats (4x dwordx4)
    woff, xoff = k.v(), k.v()
    pair = k.v(2, align=2)
    ta, b0, sub = k.v(), k.v(), k.v()

    lp = k.label("blp")
    lp_end = k.label("bend")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", blk, ks)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", lp_end)

    k.i("v_lshlrev_b32", woff, 4, blk)   # blk * 16 bytes
    k.i("v_lshlrev_b32", xoff, 7, blk)   # blk * 128 bytes (32 floats)
    k.gload(128, wv, woff, w_base, 0)
    k.gload(8, sc, blk, s_base, 0)
    for j in range(4):
        k.gload(128, xv[j], xoff, A["x"], j * 16)
    k.need(wv, sc, xv[0], xv[1], xv[2], xv[3])

    # scale = 2^(sc + 14 - 127) = float((sc + 14) << 23)
    k.i("v_add_nc_u32", sc, 14, sc)
    k.i("v_lshlrev_b32", sc, 23, sc)
    k.i("v_mov_b32", sub, 0.0)

    # First 16 weights (wv[0], wv[1]) with xv[0..3]
    for dw in range(2):
        for b in range(4):
            if b == 0: k.i("v_and_b32", b0, 255, wv[dw])
            else: k.i("v_bfe_u32", b0, wv[dw], b * 8, 8)
            k.i("v_lshlrev_b32", ta, 3, b0)
            k.dload(64, pair, ta, tab)
            k.need(pair)
            xi = xv[dw * 2 + (b >> 1)]
            k.i("v_fma_f32", sub, pair[0], xi[(b & 1) * 2], sub)
            k.i("v_fma_f32", sub, pair[1], xi[(b & 1) * 2 + 1], sub)

    # Load second half of x (floats 16..31)
    for j in range(4):
        k.gload(128, xv[j], xoff, A["x"], 64 + j * 16)
    k.need(xv[0], xv[1], xv[2], xv[3])

    for dw in range(2, 4):
        for b in range(4):
            if b == 0: k.i("v_and_b32", b0, 255, wv[dw])
            else: k.i("v_bfe_u32", b0, wv[dw], b * 8, 8)
            k.i("v_lshlrev_b32", ta, 3, b0)
            k.dload(64, pair, ta, tab)
            k.need(pair)
            xi = xv[(dw - 2) * 2 + (b >> 1)]
            k.i("v_fma_f32", sub, pair[0], xi[(b & 1) * 2], sub)
            k.i("v_fma_f32", sub, pair[1], xi[(b & 1) * 2 + 1], sub)

    k.i("v_fma_f32", acc, sub, sc, acc)
    k.i("v_add_nc_u32", blk, 32, blk)
    k.i("s_mov_b32", "exec_lo", -1)
    k.br("", lp)
    k.place(lp_end)
    k.i("s_mov_b32", "exec_lo", -1)

    t = k.v()
    k.wave_sum(acc, t, k.permsel())
    l_st = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", l_st)
    k.i("s_lshl_b32", r_lo, row, 2)
    k.i("v_mov_b32", woff, r_lo)
    k.gstore(32, woff, acc, A["y"], 0)
    k.place(l_st)
    k.i("s_mov_b32", "exec_lo", -1)
    k.place(done)
    k.end()




def k_vec_ss():
    """Vectorized b128 inv_rms: out[0] = rsqrt(mean(x[0..n-1]^2) + eps). Grid=(1,1,1), Block=(256,1,1)."""
    k = Kernel("k_vec_ss", [("x", "p"), ("out", "p"), ("n", "u"), ("eps_bits", "u")], threads=256, wgid=0, doc="b128 inv_rms")
    A = k.arg
    lds = k.lds(32, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    sel = k.permsel()
    ss, idx, off, t = k.v(), k.v(), k.v(), k.v()
    v4 = k.v(4, align=4)
    k.i("v_mov_b32", ss, 0.0); k.i("v_lshlrev_b32", idx, 2, k.tid)
    lp, lpe = k.label("l1"), k.label("l1e")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.i("v_lshlrev_b32", off, 2, idx); k.gload(128, v4, off, A["x"], 0); k.need(v4)
    for j in range(4): k.i("v_fma_f32", ss, v4[j], v4[j], ss)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)
    k.wave_sum(ss, t, sel)
    ls = k.label("ls")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls)
    k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, ss, lds)
    k.place(ls); k.i("s_mov_b32", "exec_lo", -1); k.barrier()
    lw = k.label("lw")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lw)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    s4a, s4b = k.v(4, align=4), k.v(4, align=4)
    k.dload(128, s4a, z0, lds); k.dload(128, s4b, z0, lds + 16); k.need(s4a, s4b)
    k.i("v_add_f32", ss, s4a[0], s4a[1]); k.i("v_add_f32", t, s4a[2], s4a[3]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[0], s4b[1]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[2], s4b[3]); k.i("v_add_f32", ss, ss, t)
    fn = k.v(); k.i("v_cvt_f32_u32", fn, A["n"]); k.i("v_rcp_f32", t, fn)
    k.i("v_fma_f32", ss, ss, t, A["eps_bits"]); k.i("v_rsq_f32", ss, ss)
    k.gstore(32, z0, ss, A["out"], 0)
    k.place(lw); k.i("s_mov_b32", "exec_lo", -1)
    k.end()

def k_hc_pre_buf():
    """Collapse 4 Hyper-Connection copies reading pre[0..3] from GPU buffer (PM4-graph-friendly!).
    Grid=(ceil(dim/256), 1, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_hc_pre_buf",
        [("h", "p"), ("pre", "p"), ("out", "p"), ("dim", "u")],
        threads=256, wgid=1, doc="HC pre collapse from GPU buffer",
    )
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", done)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    pr = k.v(4, align=4)
    k.gload(128, pr, z0, A["pre"], 0)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    hb = [A["h"]]
    for _ in range(3):
        nb = k.s(2); k.add64(nb, hb[-1], stride); hb.append(nb)
    v = [k.v() for _ in range(4)]
    for c in range(4):
        k.gload(32, v[c], off, hb[c], 0)
    k.need(pr, *v)

    acc = k.v()
    k.i("v_mul_f32", acc, v[0], pr[0])
    k.i("v_fma_f32", acc, v[1], pr[1], acc)
    k.i("v_fma_f32", acc, v[2], pr[2], acc)
    k.i("v_fma_f32", acc, v[3], pr[3], acc)
    k.gstore(32, off, acc, A["out"], 0)
    k.place(done)
    k.end()


def k_hc_sinkhorn():
    """1-wave GPU Sinkhorn-20 for hc_mult=4: reads mixes[24], rsq[1], scale[3], base[24] -> writes pre[4], post[4], comb[16].
    Eliminates CPU Sinkhorn + 80 GPU syncs/token! Grid=(1,1,1), Block=(32,1,1)."""
    k = Kernel(
        "k_hc_sinkhorn",
        [("mix", "p"), ("rsq", "p"), ("scale", "p"), ("base", "p"), ("pre", "p"), ("post", "p"), ("comb", "p"), ("eps_bits", "u")],
        threads=32, wgid=0, doc="GPU Sinkhorn-20 (hc=4, 1 wave)",
    )
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    rsqv = k.v(); sc = k.v(4, align=4)
    k.gload(32, rsqv, z0, A["rsq"], 0)
    k.gload(32, sc[0], z0, A["scale"], 0)
    k.gload(32, sc[1], z0, A["scale"], 4)
    k.gload(32, sc[2], z0, A["scale"], 8)

    # Lanes 0..23 load mix[lane] and base[lane]
    off = k.v(); k.i("v_lshlrev_b32", off, 2, lane)
    mv, bv = k.v(), k.v()
    l_ld = k.label("ld24")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 24)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", l_ld)
    k.gload(32, mv, off, A["mix"], 0)
    k.gload(32, bv, off, A["base"], 0)
    k.need(mv, bv)
    k.place(l_ld)
    k.i("s_mov_b32", "exec_lo", -1)
    k.need(rsqv, sc[0], sc[1], sc[2])

    # pre (lanes 0..3): sigmoid(mix*rsq*sc[0] + base) + eps
    t = k.v()
    l_pre = k.label("sk_pre")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 4)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", l_pre)
    k.i("v_mul_f32", t, mv, rsqv)
    k.i("v_fma_f32", t, t, sc[0], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t)
    k.i("v_exp_f32", t, t)
    k.i("v_add_f32", t, 1.0, t)
    k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, A["eps_bits"])
    k.gstore(32, off, t, A["pre"], 0)
    k.place(l_pre)
    k.i("s_mov_b32", "exec_lo", -1)

    # post (lanes 4..7): 2 * sigmoid(mix*rsq*sc[1] + base)
    l_post = k.label("sk_post")
    k.i("v_cmp_ge_u32", "vcc_lo", lane, 4)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 8)
    k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo")
    k.br("execz", l_post)
    k.i("v_mul_f32", t, mv, rsqv)
    k.i("v_fma_f32", t, t, sc[1], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t)
    k.i("v_exp_f32", t, t)
    k.i("v_add_f32", t, 1.0, t)
    k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, t)
    poff = k.v(); k.i("v_sub_nc_u32", poff, off, 16)
    k.gstore(32, poff, t, A["post"], 0)
    k.place(l_post)
    k.i("s_mov_b32", "exec_lo", -1)

    # comb (lanes 0..15 hold 4x4 matrix element (r = lane>>2, c = lane&3) loaded from mix[8..23], base[8..23])
    # Reload mix[8+lane] and base[8+lane] for lanes 0..15 so DPP row_xmask:1,2 = row sum and row_xmask:4,8 = col sum!!
    cv = k.v()
    off8 = k.v(); k.i("v_add_nc_u32", off8, 32, off)
    l_c = k.label("sk_c")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 16)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", l_c)
    k.gload(32, mv, off8, A["mix"], 0)
    k.gload(32, bv, off8, A["base"], 0)
    k.need(mv, bv)
    k.i("v_mul_f32", cv, mv, rsqv)
    k.i("v_fma_f32", cv, cv, sc[2], bv)

    # Row softmax: max over c (xor 1, xor 2) -> exp -> sum over c (xor 1, xor 2) -> / sum + eps
    rm, rs = k.v(), k.v()
    k.i("v_mov_b32", rm, cv)
    for m in (1, 2):
        k.i("v_mov_b32_dpp", t, rm, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_max_f32", rm, rm, t)
    k.i("v_sub_f32", cv, cv, rm)
    k.i("v_mul_f32", cv, fbits(LOG2E), cv)
    k.i("v_exp_f32", cv, cv)
    k.i("v_mov_b32", rs, cv)
    for m in (1, 2):
        k.i("v_mov_b32_dpp", t, rs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_add_f32", rs, rs, t)
    k.i("v_rcp_f32", t, rs)
    k.i("v_fma_f32", cv, cv, t, A["eps_bits"])

    # Col normalize: sum over r (xor 4, xor 8) -> / (sum + eps)
    cs = k.v()
    k.i("v_mov_b32", cs, cv)
    for m in (4, 8):
        k.i("v_mov_b32_dpp", t, cs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_add_f32", cs, cs, t)
    k.i("v_add_f32", cs, cs, A["eps_bits"])
    k.i("v_rcp_f32", t, cs)
    k.i("v_mul_f32", cv, cv, t)

    # 19 Sinkhorn iterations (row norm + col norm) using DPP xor 1,2 and xor 4,8!
    ctr = k.s()
    k.i("s_mov_b32", ctr, 19)
    with k.loop(ctr):
        k.i("v_mov_b32", rs, cv)
        for m in (1, 2):
            k.i("v_mov_b32_dpp", t, rs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
            k.i("v_add_f32", rs, rs, t)
        k.i("v_add_f32", rs, rs, A["eps_bits"])
        k.i("v_rcp_f32", t, rs)
        k.i("v_mul_f32", cv, cv, t)

        k.i("v_mov_b32", cs, cv)
        for m in (4, 8):
            k.i("v_mov_b32_dpp", t, cs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
            k.i("v_add_f32", cs, cs, t)
        k.i("v_add_f32", cs, cs, A["eps_bits"])
        k.i("v_rcp_f32", t, cs)
        k.i("v_mul_f32", cv, cv, t)

    k.gstore(32, off, cv, A["comb"], 0)
    k.place(l_c)
    k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_bf16_gemv_nt(NT):
    """Saturated multi-token BF16 GEMV (double-buffered wv + batched X + slc -> 92.7% bus, 100% bit-exact!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). K must be multiple of 512 (e.g. 5120)."""
    k = Kernel(
        f"k_bf16_gemv_t{NT}",
        [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc=f"BF16 GEMV {NT} tokens (double-buf wv + batched X + slc)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    k2 = k.s(); k.i("s_lshl_b32", k2, A["k"], 1)
    r_lo, r_hi = k.s(), k.s(); k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)

    k4 = k.s(); k.i("s_lshl_b32", k4, A["k"], 2)
    xb = [A["x"]]
    for _ in range(NT - 1): nb = k.s(2); k.add64(nb, xb[-1], k4); xb.append(nb)

    acc = [k.v() for _ in range(NT)]
    for t in range(NT): k.i("v_mov_b32", acc[t], 0.0)
    col = k.v(); k.i("v_lshlrev_b32", col, 3, lane)
    wv = [k.v(4, align=4), k.v(4, align=4)]
    wf = [k.v() for _ in range(8)]
    X0 = [k.v(4, align=4) for _ in range(NT)]
    X1 = [k.v(4, align=4) for _ in range(NT)]
    woff, xoff = k.v(), k.v()

    iters = k.s(); k.i("s_lshr_b32", iters, A["k"], 9)
    l_noloop = k.label("noloop")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_noloop)
    # Preload wv[0] for col=0, then double-buffered loop over pairs of 256 (512/iter)!
    k.i("v_lshlrev_b32", woff, 1, col)
    k.gload(128, wv[0], woff, w_base, 0, mod="slc")
    with k.loop(iters, carry=True):
        for half in range(2):
            cur = half; nxt = half ^ 1
            k.i("v_lshlrev_b32", xoff, 2, col)
            for t in range(NT):
                k.gload(128, X0[t], xoff, xb[t], 0)
                k.gload(128, X1[t], xoff, xb[t], 16)
            k.need(wv[cur])
            for j in range(4):
                k.i("v_lshlrev_b32", wf[2 * j], 16, wv[cur][j])
                k.i("v_and_b32", wf[2 * j + 1], 0xffff0000, wv[cur][j])
            k.need(*X0, *X1)
            k.i("v_add_nc_u32", col, 256, col)
            k.i("v_lshlrev_b32", woff, 1, col)
            k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"])
            k.i("v_cndmask_b32", woff, 0, woff, "vcc_lo")
            k.gload(128, wv[nxt], woff, w_base, 0, mod="slc")
            for t in range(NT):
                for j in range(4):
                    k.i("v_fma_f32", acc[t], wf[j], X0[t][j], acc[t])
                    k.i("v_fma_f32", acc[t], wf[4 + j], X1[t][j], acc[t])
    k.need(wv[0], wv[1])
    k.place(l_noloop)

    tmp = k.v(); sel = k.permsel()
    for t in range(NT): k.wave_sum(acc[t], tmp, sel)
    lst = k.label("yst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    r4 = k.s(); k.i("s_lshl_b32", r4, A["rows"], 2)
    yb = A["y"]
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    for t in range(NT):
        if t > 0: nb = k.s(2); k.add64(nb, yb, r4); yb = nb
        k.gstore(32, woff, acc[t], yb, 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.place(done); k.end()

def k_mxfp4_gemv_nt(NT):
    """Contiguous 1-wave-per-row MXFP4 GEMV for NT tokens (2..4): reads W & LDS table ONCE for all NT tokens!
    tok0..tok_{NT-1}: row indices inside x[t, 0..k-1]; outputs written to y[0..NT-1, 0..rows-1].
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1)."""
    tok_args = [(f"tok{t}", "u") for t in range(NT)]
    k = Kernel(
        f"k_mxfp4_gemv_t{NT}",
        [("w", "p"), ("s", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")] + tok_args,
        threads=128, wgid=1, doc=f"contiguous 1-wave/row MXFP4 GEMV ({NT} tokens)",
    )
    A = k.arg
    done = k.label("done")
    tab = k.lds(2048, 8)

    with k.phase():
        e, c, t1, t2, ta = k.v(), k.v(), k.v(), k.v(), k.v()
        f = k.v(2, align=2)
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, 128, k.tid)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, e)
                else: k.i("v_lshrrev_b32", c, 4, e)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2)
                k.i("v_cvt_f32_f16", f[h], t1)
            k.i("v_lshlrev_b32", ta, 3, e)
            k.dstore(64, ta, f, tab)
    k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s()
    k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    kh, ks, k4 = k.s(), k.s(), k.s()
    k.i("s_lshr_b32", kh, A["k"], 1)
    k.i("s_lshr_b32", ks, A["k"], 5)
    k.i("s_lshl_b32", k4, A["k"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, kh); k.i("s_mul_hi_u32", r_hi, row, kh)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    k.i("s_mul_i32", r_lo, row, ks); k.i("s_mul_hi_u32", r_hi, row, ks)
    s_base = k.s(2); k.i("s_add_u32", s_base[0], A["s"][0], r_lo); k.i("s_addc_u32", s_base[1], A["s"][1], r_hi)

    # Precompute x_base[t] = x + tok_t * k * 4
    xb = []
    for t in range(NT):
        k.i("s_mul_i32", r_lo, A[f"tok{t}"], k4); k.i("s_mul_hi_u32", r_hi, A[f"tok{t}"], k4)
        b_s = k.s(2); k.i("s_add_u32", b_s[0], A["x"][0], r_lo); k.i("s_addc_u32", b_s[1], A["x"][1], r_hi)
        xb.append(b_s)

    acc = [k.v() for _ in range(NT)]
    sub = [k.v() for _ in range(NT)]
    for t in range(NT): k.i("v_mov_b32", acc[t], 0.0)

    blk = k.v(); k.i("v_mov_b32", blk, lane)
    wv = k.v(4, align=4); sc = k.v()
    woff, xoff, b0, ta = k.v(), k.v(), k.v(), k.v()
    pair = k.v(2, align=2)
    # Process 8 weights (1 dword = 4 bytes) at a time so x fits in 2x dwordx4 per token -> low VGPRs, max occupancy!
    xv = [k.v(4, align=4) for _ in range(2)]
    wf = [k.v() for _ in range(8)]

    lp, lpe = k.label("mlp"), k.label("mlpe")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", blk, ks); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.i("v_lshlrev_b32", woff, 4, blk)
    k.i("v_lshlrev_b32", xoff, 7, blk)
    k.gload(128, wv, woff, w_base, 0)
    k.gload(8, sc, blk, s_base, 0)
    k.need(wv, sc)
    k.i("v_add_nc_u32", sc, 14, sc); k.i("v_lshlrev_b32", sc, 23, sc)
    for t in range(NT): k.i("v_mov_b32", sub[t], 0.0)

    # 4 dwords of weights (8 weights per dword = 32 weights total)
    for dw in range(4):
        # Decode 8 weights from wv[dw] ONCE via 4 LDS 64-bit loads!
        for b in range(4):
            if b == 0: k.i("v_and_b32", b0, 255, wv[dw])
            else: k.i("v_bfe_u32", b0, wv[dw], b * 8, 8)
            k.i("v_lshlrev_b32", ta, 3, b0)
            k.dload(64, pair, ta, tab); k.need(pair)
            k.i("v_mov_b32", wf[2 * b], pair[0])
            k.i("v_mov_b32", wf[2 * b + 1], pair[1])
        # Reuse those 8 decoded weights across all NT tokens!
        base_off = dw * 32
        for t in range(NT):
            k.gload(128, xv[0], xoff, xb[t], base_off)
            k.gload(128, xv[1], xoff, xb[t], base_off + 16)
            k.need(xv[0], xv[1])
            for j in range(4):
                k.i("v_fma_f32", sub[t], wf[j], xv[0][j], sub[t])
                k.i("v_fma_f32", sub[t], wf[4 + j], xv[1][j], sub[t])

    for t in range(NT):
        k.i("v_fma_f32", acc[t], sub[t], sc, acc[t])
    k.i("v_add_nc_u32", blk, 32, blk)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)

    tmp = k.v(); sel = k.permsel()
    for t in range(NT): k.wave_sum(acc[t], tmp, sel)
    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    r4 = k.s(); k.i("s_lshl_b32", r4, A["rows"], 2)
    yb = A["y"]
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    for t in range(NT):
        if t > 0: nb = k.s(2); k.add64(nb, yb, r4); yb = nb
        k.gstore(32, woff, acc[t], yb, 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done)
    k.end()


def k_f32_gemv_sk8(NT=1):
    """Split-K=8 F32 GEMV for hc_fn (24x20480): 4.91x faster on t=1 (10.1 us), 3.30x on t=6 (15.1 us)!
    Grid=(rows, 8, 1), Block=(128, 1, 1). Writes partial[t, row, seg] (seg=0..7) for k_hc_sinkhorn_sk8."""
    nm = "k_f32_gemv_sk8" if NT == 1 else f"k_f32_gemv_sk8_t{NT}"
    k = Kernel(nm, [("w", "p"), ("x", "p"), ("part", "p"), ("rows", "u"), ("k", "u")], threads=128, wgid=2, doc=f"Split-K=8 F32 GEMV t={NT}")
    A = k.arg
    lds = k.lds(16 * NT, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    row = k.wgx; seg = k.wgy
    k4 = k.s(); k.i("s_lshl_b32", k4, A["k"], 2)
    r_lo, r_hi = k.s(), k.s(); k.i("s_mul_i32", r_lo, row, k4); k.i("s_mul_hi_u32", r_hi, row, k4)
    seg_bytes = k.s(); k.i("s_lshr_b32", seg_bytes, k4, 3)
    s_off = k.s(); k.i("s_mul_i32", s_off, seg, seg_bytes)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    k.add64(w_base, w_base, s_off)
    xb = []
    for t in range(NT):
        b = k.s(2)
        if t == 0: k.add64(b, A["x"], s_off)
        else: k.add64(b, xb[-1], k4)
        xb.append(b)

    off = k.v(); k.i("v_lshlrev_b32", off, 4, k.tid)
    acc = [k.v() for _ in range(NT)]
    for t in range(NT): k.i("v_mov_b32", acc[t], 0.0)
    wv = k.v(4, align=4)
    xv = [k.v(4, align=4) for _ in range(NT)]

    lp, lpe = k.label("lp"), k.label("lpe")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", off, seg_bytes); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.gload(128, wv, off, w_base, 0, mod="slc")
    for t in range(NT): k.gload(128, xv[t], off, xb[t], 0)
    k.need(wv)
    for t in range(NT):
        k.need(xv[t])
        for j in range(4): k.i("v_fma_f32", acc[t], wv[j], xv[t][j], acc[t])
    k.i("v_add_nc_u32", off, 2048, off)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)

    tmp = k.v(); sel = k.permsel()
    for t in range(NT): k.wave_sum(acc[t], tmp, sel)
    lst = k.label("wds")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    woff = k.v(); k.i("v_lshlrev_b32", woff, 2, wave)
    for t in range(NT): k.dstore(32, woff, acc[t], lds + t * 16)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.barrier()
    lout = k.label("out")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lout)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    p4 = k.v(4, align=4)
    r8 = k.s(); k.i("s_lshl_b32", r8, A["rows"], 3)
    base_idx = k.s(); k.i("s_lshl_b32", base_idx, row, 3); k.i("s_add_u32", base_idx, base_idx, seg)
    for t in range(NT):
        k.dload(128, p4, z0, lds + t * 16); k.need(p4)
        k.i("v_add_f32", acc[0], p4[0], p4[1]); k.i("v_add_f32", tmp, p4[2], p4[3]); k.i("v_add_f32", acc[0], acc[0], tmp)
        idx = k.s(); k.i("s_mul_i32", idx, r8, t); k.i("s_add_u32", idx, idx, base_idx); k.i("s_lshl_b32", idx, idx, 2)
        k.i("v_mov_b32", z0, idx); k.gstore(32, z0, acc[0], A["part"], 0)
        k.free(idx); k.i("v_mov_b32", z0, 0)
    k.place(lout); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_hc_sinkhorn_sk8():
    """Batched 1-wave-per-token Sinkhorn-20 reading Split-K=8 partials [M, 24, 8] -> writes pre, post, comb.
    Grid=(M, 1, 1), Block=(32, 1, 1). Zero extra dispatch for Split-K reduction, 100% deterministic!"""
    k = Kernel(
        "k_hc_sinkhorn_sk8",
        [("part", "p"), ("rsq", "p"), ("scale", "p"), ("base", "p"), ("pre", "p"), ("post", "p"), ("comb", "p"), ("eps_bits", "u")],
        threads=32, wgid=1, doc="GPU Sinkhorn-20 + Split-K=8 reduction (M>=1 tokens)",
    )
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    m_s = k.wgx
    s0 = k.s()
    part_b, rsq_b, pre_b, post_b, comb_b = k.s(2), k.s(2), k.s(2), k.s(2), k.s(2)
    k.i("s_mul_i32", s0, m_s, 768); k.add64(part_b, A["part"], s0)
    k.i("s_lshl_b32", s0, m_s, 2);  k.add64(rsq_b, A["rsq"], s0)
    k.i("s_lshl_b32", s0, m_s, 4);  k.add64(pre_b, A["pre"], s0); k.add64(post_b, A["post"], s0)
    k.i("s_lshl_b32", s0, m_s, 6);  k.add64(comb_b, A["comb"], s0)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    rsqv = k.v(); sc = k.v(4, align=4)
    k.gload(32, rsqv, z0, rsq_b, 0)
    k.gload(32, sc[0], z0, A["scale"], 0)
    k.gload(32, sc[1], z0, A["scale"], 4)
    k.gload(32, sc[2], z0, A["scale"], 8)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, lane)
    poff = k.v(); k.i("v_lshlrev_b32", poff, 5, lane) # lane * 32 bytes (8 floats)
    p0, p1 = k.v(4, align=4), k.v(4, align=4)
    mv, bv, t = k.v(), k.v(), k.v()
    l_ld = k.label("sld")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 24); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ld)
    k.gload(128, p0, poff, part_b, 0); k.gload(128, p1, poff, part_b, 16)
    k.gload(32, bv, off, A["base"], 0); k.need(p0, p1, bv)
    k.i("v_add_f32", mv, p0[0], p0[1]); k.i("v_add_f32", t, p0[2], p0[3]); k.i("v_add_f32", mv, mv, t)
    k.i("v_add_f32", t, p1[0], p1[1]); k.i("v_add_f32", mv, mv, t)
    k.i("v_add_f32", t, p1[2], p1[3]); k.i("v_add_f32", mv, mv, t)
    k.place(l_ld); k.i("s_mov_b32", "exec_lo", -1)
    k.need(rsqv, sc[0], sc[1], sc[2])

    l_pre = k.label("spre")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 4); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pre)
    k.i("v_mul_f32", t, mv, rsqv); k.i("v_fma_f32", t, t, sc[0], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t); k.i("v_exp_f32", t, t); k.i("v_add_f32", t, 1.0, t); k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, A["eps_bits"]); k.gstore(32, off, t, pre_b, 0)
    k.place(l_pre); k.i("s_mov_b32", "exec_lo", -1)

    l_post = k.label("spost")
    k.i("v_cmp_ge_u32", "vcc_lo", lane, 4); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 8); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", l_post)
    k.i("v_mul_f32", t, mv, rsqv); k.i("v_fma_f32", t, t, sc[1], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t); k.i("v_exp_f32", t, t); k.i("v_add_f32", t, 1.0, t); k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, t); qo = k.v(); k.i("v_sub_nc_u32", qo, off, 16); k.gstore(32, qo, t, post_b, 0)
    k.place(l_post); k.i("s_mov_b32", "exec_lo", -1)

    cv = k.v(); off8 = k.v(); k.i("v_add_nc_u32", off8, 32, off)
    poff8 = k.v(); k.i("v_add_nc_u32", poff8, 256, poff) # (lane + 8) * 32 bytes
    l_c = k.label("sc")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_c)
    k.gload(128, p0, poff8, part_b, 0); k.gload(128, p1, poff8, part_b, 16)
    k.gload(32, bv, off8, A["base"], 0); k.need(p0, p1, bv)
    k.i("v_add_f32", mv, p0[0], p0[1]); k.i("v_add_f32", t, p0[2], p0[3]); k.i("v_add_f32", mv, mv, t)
    k.i("v_add_f32", t, p1[0], p1[1]); k.i("v_add_f32", mv, mv, t)
    k.i("v_add_f32", t, p1[2], p1[3]); k.i("v_add_f32", mv, mv, t)
    k.i("v_mul_f32", cv, mv, rsqv); k.i("v_fma_f32", cv, cv, sc[2], bv)
    rm, rs, cs = k.v(), k.v(), k.v()
    k.i("v_mov_b32", rm, cv)
    for m in (1, 2): k.i("v_mov_b32_dpp", t, rm, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf"); k.i("v_max_f32", rm, rm, t)
    k.i("v_sub_f32", cv, cv, rm); k.i("v_mul_f32", cv, fbits(LOG2E), cv); k.i("v_exp_f32", cv, cv)
    k.i("v_mov_b32", rs, cv)
    for m in (1, 2): k.i("v_mov_b32_dpp", t, rs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf"); k.i("v_add_f32", rs, rs, t)
    k.i("v_rcp_f32", t, rs); k.i("v_fma_f32", cv, cv, t, A["eps_bits"])
    k.i("v_mov_b32", cs, cv)
    for m in (4, 8): k.i("v_mov_b32_dpp", t, cs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf"); k.i("v_add_f32", cs, cs, t)
    k.i("v_add_f32", cs, cs, A["eps_bits"]); k.i("v_rcp_f32", t, cs); k.i("v_mul_f32", cv, cv, t)
    ctr = k.s(); k.i("s_mov_b32", ctr, 19)
    with k.loop(ctr):
        k.i("v_mov_b32", rs, cv)
        for m in (1, 2): k.i("v_mov_b32_dpp", t, rs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf"); k.i("v_add_f32", rs, rs, t)
        k.i("v_add_f32", rs, rs, A["eps_bits"]); k.i("v_rcp_f32", t, rs); k.i("v_mul_f32", cv, cv, t)
        k.i("v_mov_b32", cs, cv)
        for m in (4, 8): k.i("v_mov_b32_dpp", t, cs, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf"); k.i("v_add_f32", cs, cs, t)
        k.i("v_add_f32", cs, cs, A["eps_bits"]); k.i("v_rcp_f32", t, cs); k.i("v_mul_f32", cv, cv, t)
    k.gstore(32, off, cv, comb_b, 0)
    k.place(l_c); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_mxfp4_me(name, RPW=1, PER_EXP_X=0):
    """Multi-expert batched MXFP4 GEMV (1 dispatch for ALL local experts, 214-218 GB/s, 100% bit-exact!).
    Grid=(ceil(rows/(4*RPW)), n_mats, 1), Block=(128, 1, 1).
    PER_EXP_X=0: w1/w3 mode (all matrices share x_ptrs[wgy] or single x); PER_EXP_X=1: w2 mode (x = x_base + wgy*k*4)."""
    args = [("w_ptrs", "p"), ("s_ptrs", "p"), ("x_ptrs", "p"), ("y_ptrs", "p"), ("rows", "u"), ("k", "u")]
    k = Kernel(name, args, threads=128, wgid=2, doc=f"Multi-expert MXFP4 GEMV RPW={RPW}")
    A = k.arg
    done = k.label("done")
    tab = k.lds(2048, 8)
    with k.phase():
        e, c, t1, t2, ta = k.v(), k.v(), k.v(), k.v(), k.v()
        f = k.v(2, align=2)
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, 128, k.tid)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, e)
                else: k.i("v_lshrrev_b32", c, 4, e)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2); k.i("v_cvt_f32_f16", f[h], t1)
            k.i("v_lshlrev_b32", ta, 3, e); k.dstore(64, ta, f, tab)
    k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row0 = k.s(); k.i("s_mul_i32", row0, k.wgx, 4 * RPW)
    st_s = k.s(); k.i("s_mul_i32", st_s, wid, RPW); k.i("s_add_u32", row0, row0, st_s)
    k.i("s_cmp_ge_u32", row0, A["rows"]); k.br("scc1", done)

    e_off = k.v(); k.i("v_lshlrev_b32", e_off, 3, k.wgy)
    vp = [k.v(2, align=2) for _ in range(4)]
    k.gload(64, vp[0], e_off, A["w_ptrs"], 0)
    k.gload(64, vp[1], e_off, A["s_ptrs"], 0)
    k.gload(64, vp[2], e_off, A["x_ptrs"], 0)
    k.gload(64, vp[3], e_off, A["y_ptrs"], 0)
    k.need(*vp)
    w_ptr, s_ptr, x_ptr, y_ptr = k.s(2), k.s(2), k.s(2), k.s(2)
    for dst_s, src_v in ((w_ptr, vp[0]), (s_ptr, vp[1]), (x_ptr, vp[2]), (y_ptr, vp[3])):
        k.i("v_readfirstlane_b32", dst_s[0], src_v[0]); k.i("v_readfirstlane_b32", dst_s[1], src_v[1])
    k.free(*vp); k.free(e_off)

    kh, ks = k.s(), k.s(); k.i("s_lshr_b32", kh, A["k"], 1); k.i("s_lshr_b32", ks, A["k"], 5)
    rmax = k.s(); k.i("s_sub_u32", rmax, A["rows"], 1)
    r_lo, r_hi = k.s(), k.s()
    w_bases, s_bases = [], []
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri); k.i("s_min_u32", rc, rc, rmax)
        k.i("s_mul_i32", r_lo, rc, kh); k.i("s_mul_hi_u32", r_hi, rc, kh)
        wb = k.s(2); k.i("s_add_u32", wb[0], w_ptr[0], r_lo); k.i("s_addc_u32", wb[1], w_ptr[1], r_hi)
        k.i("s_mul_i32", r_lo, rc, ks); k.i("s_mul_hi_u32", r_hi, rc, ks)
        sb = k.s(2); k.i("s_add_u32", sb[0], s_ptr[0], r_lo); k.i("s_addc_u32", sb[1], s_ptr[1], r_hi)
        w_bases.append(wb); s_bases.append(sb); k.free(rc)

    acc = [k.v() for _ in range(RPW)]
    for ri in range(RPW): k.i("v_mov_b32", acc[ri], 0.0)
    blk = k.v(); k.i("v_mov_b32", blk, lane)
    wv = [k.v(4, align=4) for _ in range(RPW)]
    sc = [k.v() for _ in range(RPW)]
    xv = [k.v(4, align=4) for _ in range(4)]
    woff, xoff = k.v(), k.v()
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    sub = [k.v() for _ in range(RPW)]

    lp, lpe = k.label("blp"), k.label("bend")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", blk, ks); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.i("v_lshlrev_b32", woff, 4, blk); k.i("v_lshlrev_b32", xoff, 7, blk)
    for ri in range(RPW):
        k.gload(128, wv[ri], woff, w_bases[ri], 0)
        k.gload(8, sc[ri], blk, s_bases[ri], 0)
    for j in range(4): k.gload(128, xv[j], xoff, x_ptr, j * 16)
    k.need(*wv, *sc, xv[0], xv[1], xv[2], xv[3])
    for ri in range(RPW):
        k.i("v_add_nc_u32", sc[ri], 14, sc[ri]); k.i("v_lshlrev_b32", sc[ri], 23, sc[ri])
        k.i("v_mov_b32", sub[ri], 0.0)
    for ri in range(RPW):
        for dw in range(2):
            for b in range(4):
                if b == 0: k.i("v_lshlrev_b32", ta[b], 3, wv[ri][dw])
                else: k.i("v_lshrrev_b32", ta[b], 8 * b - 3, wv[ri][dw])
                k.i("v_and_b32", ta[b], 0x7f8, ta[b]); k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                xi = xv[dw * 2 + (b >> 1)]
                k.i("v_fma_f32", sub[ri], pairs[b][0], xi[(b & 1)*2], sub[ri])
                k.i("v_fma_f32", sub[ri], pairs[b][1], xi[(b & 1)*2 + 1], sub[ri])
    for j in range(4): k.gload(128, xv[j], xoff, x_ptr, 64 + j * 16)
    k.need(xv[0], xv[1], xv[2], xv[3])
    for ri in range(RPW):
        for dw in range(2, 4):
            for b in range(4):
                if b == 0: k.i("v_lshlrev_b32", ta[b], 3, wv[ri][dw])
                else: k.i("v_lshrrev_b32", ta[b], 8 * b - 3, wv[ri][dw])
                k.i("v_and_b32", ta[b], 0x7f8, ta[b]); k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                xi = xv[(dw - 2) * 2 + (b >> 1)]
                k.i("v_fma_f32", sub[ri], pairs[b][0], xi[(b & 1)*2], sub[ri])
                k.i("v_fma_f32", sub[ri], pairs[b][1], xi[(b & 1)*2 + 1], sub[ri])
        k.i("v_fma_f32", acc[ri], sub[ri], sc[ri], acc[ri])
    k.i("v_add_nc_u32", blk, 32, blk)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)

    t_r = k.v(); sel = k.permsel()
    for ri in range(RPW): k.wave_sum(acc[ri], t_r, sel)
    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri)
        sk = k.label(f"sk{ri}")
        k.i("s_cmp_ge_u32", rc, A["rows"]); k.br("scc1", sk)
        k.i("s_lshl_b32", r_lo, rc, 2); k.i("v_mov_b32", woff, r_lo)
        k.gstore(32, woff, acc[ri], y_ptr, 0)
        k.place(sk); k.free(rc)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.place(done); k.end()


def k_swiglu_me():
    """Batched SwiGLU for E experts in 1 dispatch: ea[e,i] = swiglu(e1[e,i], e3[e,i], lim) * rw[e].
    Grid=(ceil(inter/256), E, 1), Block=(256, 1, 1)."""
    k = Kernel("k_swiglu_me", [("e1", "p"), ("e3", "p"), ("ea", "p"), ("rw", "p"), ("inter", "u"), ("lim_bits", "u")],
               threads=256, wgid=2, doc="Batched SwiGLU for all E experts")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["inter"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    e_off = k.s(); k.i("s_mul_i32", e_off, k.wgy, A["inter"]); k.i("s_lshl_b32", e_off, e_off, 2)
    b1, b3, ba = k.s(2), k.s(2), k.s(2)
    k.add64(b1, A["e1"], e_off); k.add64(b3, A["e3"], e_off); k.add64(ba, A["ea"], e_off)
    rwo = k.v(); k.i("v_lshlrev_b32", rwo, 2, k.wgy)
    rw_v = k.v(); k.gload(32, rw_v, rwo, A["rw"], 0)
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    gv, uv = k.v(), k.v()
    k.gload(32, gv, off, b1, 0); k.gload(32, uv, off, b3, 0); k.need(gv, uv, rw_v)
    neg_lim = k.s(); k.i("s_xor_b32", neg_lim, A["lim_bits"], 0x80000000)
    k.i("v_min_f32", gv, A["lim_bits"], gv)
    k.i("v_min_f32", uv, A["lim_bits"], uv)
    k.i("v_max_f32", uv, neg_lim, uv)
    t = k.v()
    k.i("v_mul_f32", t, fbits(-LOG2E), gv); k.i("v_exp_f32", t, t)
    k.i("v_add_f32", t, 1.0, t); k.i("v_rcp_f32", t, t)
    k.i("v_mul_f32", gv, gv, t); k.i("v_mul_f32", gv, gv, uv); k.i("v_mul_f32", gv, gv, rw_v)
    k.gstore(32, off, gv, ba, 0)
    k.place(done); k.end()


def k_reduce_add_rows():
    """Single-dispatch deterministic reduce: dst[i] += sum_{e=0..n_rows-1} src[e*dim + i].
    Grid=(ceil(dim/256), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_reduce_add_rows", [("dst", "p"), ("src", "p"), ("n_rows", "u"), ("dim", "u")],
               threads=256, wgid=1, doc="Deterministic multi-row add into dst")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    acc = k.v(); k.gload(32, acc, off, A["dst"], 0); k.need(acc)
    sb = k.s(2); k.i("s_mov_b32", sb[0], A["src"][0]); k.i("s_mov_b32", sb[1], A["src"][1])
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    ctr = k.s(); k.i("s_mov_b32", ctr, A["n_rows"])
    sv = k.v()
    l_norow = k.label("norow")
    k.i("s_cmp_eq_u32", ctr, 0); k.br("scc1", l_norow)
    with k.loop(ctr):
        k.gload(32, sv, off, sb, 0); k.need(sv)
        k.i("v_add_f32", acc, acc, sv)
        k.add64(sb, sb, stride)
    k.place(l_norow)
    k.gstore(32, off, acc, A["dst"], 0)
    k.place(done); k.end()


def k_f8_1w_1280_t1():
    """1-wave-per-row contiguous FP8 GEMV for K=1280 (wq_b: 16384x1280 -> 212 GB/s, -0.52 ms/tok!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1)."""
    K = 1280; nsteps = 3; nsc = K // 32; rem_lanes = 16
    k = Kernel("k_f8_1w_1280_t1", [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("ws", "u"), ("xs", "u"), ("ys", "u"), ("tok0", "u")],
               threads=128, wgid=1, doc="1-wave/row FP8 GEMV K=1280 t=1")
    A = k.arg
    done = k.label("done")
    tab = k.lds(1024, 4)
    with k.phase():
        te, th, tf, tq, ta = k.v(), k.v(), k.v(), k.v(), k.v()
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", te, k.tid)
            else: k.i("v_add_nc_u32", te, 128, k.tid)
            k.i("v_and_b32", th, 0x80, te); k.i("v_lshlrev_b32", th, 8, th)
            k.i("v_and_b32", tf, 0x7f, te); k.i("v_lshlrev_b32", tf, 7, tf)
            k.i("v_or_b32", tq, th, tf); k.i("v_cvt_f32_f16", tq, tq)
            k.i("v_lshlrev_b32", ta, 2, te); k.dstore(32, ta, tq, tab)
    k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, K); k.i("s_mul_hi_u32", r_hi, row, K)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    tw_lo, tw_hi = k.s(), k.s(); k.i("s_mul_i32", tw_lo, A["rows"], K); k.i("s_mul_hi_u32", tw_hi, A["rows"], K)
    s_base = k.s(2); k.i("s_add_u32", s_base[0], A["w"][0], tw_lo); k.i("s_addc_u32", s_base[1], A["w"][1], tw_hi)
    k.i("s_mul_i32", r_lo, row, nsc); k.i("s_mul_hi_u32", r_hi, row, nsc)
    k.i("s_add_u32", s_base[0], s_base[0], r_lo); k.i("s_addc_u32", s_base[1], s_base[1], r_hi)

    W = [k.v(4, align=4) for _ in range(nsteps)]
    S = [k.v() for _ in range(nsteps)]
    woff = k.v(); soff = k.v()
    k.i("v_lshlrev_b32", woff, 4, lane); k.i("v_lshrrev_b32", soff, 1, lane)
    for st in range(nsteps):
        if st < 2:
            k.gload(128, W[st], woff, w_base, st * 512, mod="slc")
            k.gload(8, S[st], soff, s_base, st * 16, mod="slc")
        else:
            bl = k.v(); k.i("v_min_u32", bl, rem_lanes - 1, lane)
            wo2 = k.v(); k.i("v_lshlrev_b32", wo2, 4, bl)
            so2 = k.v(); k.i("v_lshrrev_b32", so2, 1, bl)
            k.gload(128, W[st], wo2, w_base, st * 512, mod="slc")
            k.gload(8, S[st], so2, s_base, st * 16, mod="slc")
            k.free(bl); k.free(wo2); k.free(so2)

    acc = k.v(); k.i("v_mov_b32", acc, 0.0)
    wq = [k.v() for _ in range(16)]
    ta = [k.v() for _ in range(4)]
    xv = [k.v(4, align=4) for _ in range(4)]
    xoff = k.v(); k.i("v_lshlrev_b32", xoff, 6, lane)
    sb = k.v(); z0 = k.v(); k.i("v_mov_b32", z0, 0)

    for st in range(nsteps):
        is_tail = (st == 2)
        if is_tail:
            bl = k.v(); k.i("v_min_u32", bl, rem_lanes - 1, lane)
            k.i("v_lshlrev_b32", xoff, 6, bl); k.i("v_add_nc_u32", xoff, 4096, xoff); k.free(bl)
        elif st > 0:
            k.i("v_add_nc_u32", xoff, 2048, xoff)
        k.need(W[st], S[st])
        k.i("v_add_nc_u32", S[st], 8, S[st]); k.i("v_lshlrev_b32", S[st], 23, S[st])
        if is_tail:
            k.i("v_cmp_lt_u32", "vcc_lo", lane, rem_lanes)
            k.i("v_cndmask_b32", S[st], z0, S[st], "vcc_lo")
        for p in range(16):
            q = p & 3; tr = ta[q]
            if q == 0: k.i("v_lshlrev_b32", tr, 2, W[st][p >> 2])
            else: k.i("v_lshrrev_b32", tr, 8 * q - 2, W[st][p >> 2])
            k.i("v_and_b32", tr, 0x3fc, tr); k.dload(32, wq[p], tr, tab)
        for j in range(4): k.gload(128, xv[j], xoff, A["x"], j * 16)
        k.need(*wq, xv[0], xv[1], xv[2], xv[3])
        k.i("v_mul_f32", sb, wq[0], xv[0][0])
        for j in range(4):
            for c in range(4):
                if j == 0 and c == 0: continue
                k.i("v_fma_f32", sb, wq[j * 4 + c], xv[j][c], sb)
        k.i("v_fma_f32", acc, sb, S[st], acc)

    tmp = k.v(); k.wave_sum(acc, tmp, k.permsel())
    lst = k.label("yst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    k.gstore(32, woff, acc, A["y"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.place(done); k.end()


def k_sparse_attn_2kv():
    """Split-K 8-wave sparse attention reading win_kv (slot < win) AND comp_kv (slot >= win) directly!
    Eliminates 100% of CPU KV copies and 38 g.finish() calls per token! Grid=(n_heads, 1, 1), Block=(256, 1, 1)."""
    NW = 8
    k = Kernel(
        "k_sparse_attn_2kv",
        [("q", "p"), ("win_kv", "p"), ("comp_kv", "p"), ("sink", "p"), ("idxs", "p"), ("out", "p"),
         ("n_idx", "u"), ("win", "u"), ("scale_bits", "u")],
        threads=NW * 32, wgid=1, doc="Split-K 8-wave 2-KV sparse attention hd=512",
    )
    A = k.arg
    lds_ml = k.lds(NW * 8, 8)
    lds_o = k.lds(NW * 2048, 16)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    h_off = k.s(); k.i("s_lshl_b32", h_off, k.wgx, 11)
    q_base, out_base = k.s(2), k.s(2)
    k.add64(q_base, A["q"], h_off); k.add64(out_base, A["out"], h_off)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    lds_lut = k.lds(16 * 4, 16)
    _e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    _ll = k.label("fp4_lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", _ll)
    _lz = k.v(); _lv = k.v(); k.i("v_mov_b32", _lz, 0)
    for _li, _fv in enumerate(_e2m1):
        k.i("v_mov_b32", _lv, fbits(_fv)); k.dstore(32, _lz, _lv, lds_lut + _li * 4)
    k.place(_ll); k.i("s_mov_b32", "exec_lo", -1); k.free(_lz, _lv); k.barrier()
    voff_fp4 = k.v(); k.i("v_lshrrev_b32", voff_fp4, 1, lane); k.i("v_lshlrev_b32", voff_fp4, 2, voff_fp4)
    sh16_fp4 = k.v(); k.i("v_and_b32", sh16_fp4, 1, lane); k.i("v_lshlrev_b32", sh16_fp4, 4, sh16_fp4)
    sc_off_fp4 = k.v(); k.i("v_lshrrev_b32", sc_off_fp4, 2, lane)  # 0..7 (group idx within 128 dims!)
    fp4_pk = k.v(); fp4_sc = k.v(); fp4_scn = k.v(); fp4_scs = k.v(); fp4_nib = k.v()
    qv = [k.v(4, align=4) for _ in range(4)]
    ov = [k.v(4, align=4) for _ in range(4)]
    kv = [k.v(4, align=4) for _ in range(4)]
    for u in range(4):
        k.gload(128, qv[u], voff, q_base, u * 512)
        for j in range(4): k.i("v_mov_b32", ov[u][j], 0.0)
    k.need(*qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    j_s = k.s(); k.i("s_mov_b32", j_s, wid)
    slot_s = k.s(); sl_lo, sl_hi = k.s(), k.s(); kv_base = k.s(2); base_s = k.s(2)
    j_byte = k.s(); j_v = k.v(); slot_v = k.v()
    dot, t, m_new, alpha, p_val = k.v(), k.v(), k.v(), k.v(), k.v()

    lp, lp_next, lp_end = k.label("lp"), k.label("lpn"), k.label("lpe")
    l_cmp, l_go = k.label("is_cmp"), k.label("do_ld")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, A["n_idx"]); k.br("scc1", lp_end)
    k.i("s_lshl_b32", j_byte, j_s, 2); k.i("v_mov_b32", j_v, j_byte)
    k.gload(32, slot_v, j_v, A["idxs"], 0); k.need(slot_v)
    k.i("v_readfirstlane_b32", slot_s, slot_v)
    k.i("s_cmp_lt_i32", slot_s, 0); k.br("scc1", lp_next)

    # Select win_kv (slot < win) vs comp_kv (slot >= win)
    k.i("s_cmp_ge_u32", slot_s, A["win"]); k.br("scc1", l_cmp)
    k.i("s_lshl_b32", sl_lo, slot_s, 11); k.i("s_lshr_b32", sl_hi, slot_s, 21)
    k.i("s_add_u32", kv_base[0], A["win_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["win_kv"][1], sl_hi)
    for u in range(4): k.gload(128, kv[u], voff, kv_base, u * 512)
    k.need(*kv)
    k.br("", l_go)
    k.place(l_cmp)
    k.i("s_sub_u32", slot_s, slot_s, A["win"])
    k.i("s_mul_i32", sl_lo, slot_s, 288); k.i("s_mul_hi_u32", sl_hi, slot_s, 288)
    k.i("s_add_u32", kv_base[0], A["comp_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["comp_kv"][1], sl_hi)
    for u in range(4):
        k.gload(32, fp4_pk, voff_fp4, kv_base, u * 64)
        k.gload(8, fp4_sc, sc_off_fp4, kv_base, 256 + u * 8)
        k.need(fp4_pk, fp4_sc)
        # E4M3FN byte fp4_sc -> f32 scale
        k.i("v_add_nc_u32", fp4_scn, 0x3C0, fp4_sc); k.i("v_lshlrev_b32", fp4_scn, 20, fp4_scn)
        k.i("v_cvt_f32_u32", fp4_scs, fp4_sc); k.i("v_mul_f32", fp4_scs, fp4_scs, fbits(2.0 ** -9))
        k.i("v_cmp_ge_u32", "vcc_lo", fp4_sc, 8)
        k.i("v_cndmask_b32", fp4_sc, fp4_scs, fp4_scn, "vcc_lo")
        # Extract 4 E2M1 nibbles -> LUT -> multiply by E4M3 scale!
        k.i("v_lshrrev_b32", fp4_pk, sh16_fp4, fp4_pk)
        for _ni in range(4):
            if _ni == 0:
                k.i("v_and_b32", fp4_nib, 15, fp4_pk)
            else:
                k.i("v_bfe_u32", fp4_nib, fp4_pk, _ni * 4, 4)
            k.i("v_lshlrev_b32", fp4_nib, 2, fp4_nib)
            k.dload(32, kv[u][_ni], fp4_nib, lds_lut)
        k.need(kv[u])
        for _ni in range(4):
            k.i("v_mul_f32", kv[u][_ni], kv[u][_ni], fp4_sc)
    k.place(l_go)

    k.i("v_mul_f32", dot, qv[0][0], kv[0][0])
    for u in range(4):
        for j in range(4):
            if u == 0 and j == 0: continue
            k.i("v_fma_f32", dot, qv[u][j], kv[u][j], dot)
    k.wave_sum(dot, t, sel)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])

    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, dot, m_new);   k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val)
    for u in range(4):
        for j in range(4):
            k.i("v_mul_f32", ov[u][j], ov[u][j], alpha)
            k.i("v_fma_f32", ov[u][j], p_val, kv[u][j], ov[u][j])
    k.i("v_mov_b32", m_val, m_new)

    k.place(lp_next)
    k.i("s_add_u32", j_s, j_s, NW)
    k.br("", lp)
    k.place(lp_end)

    l_ml = k.label("st_ml")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ml)
    ml_off = k.v(); k.i("v_lshlrev_b32", ml_off, 3, wave)
    k.dstore(32, ml_off, m_val, lds_ml); k.dstore(32, ml_off, l_val, lds_ml + 4)
    k.place(l_ml); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ms = [k.v() for _ in range(NW)]; ls = [k.v() for _ in range(NW)]
    for w in range(NW):
        k.dload(32, ms[w], z0, lds_ml + w * 8); k.dload(32, ls[w], z0, lds_ml + w * 8 + 4)
    sink_off = k.s(); sink_s = k.s()
    k.i("s_lshl_b32", sink_off, k.wgx, 2); k.sload(32, sink_s, A["sink"], sink_off)
    k.need(*ms, *ls, sink_s)

    m_tot = k.v(); k.i("v_mov_b32", m_tot, sink_s)
    for w in range(NW): k.i("v_max_f32", m_tot, m_tot, ms[w])
    l_tot = k.v()
    k.i("v_sub_f32", l_tot, sink_s, m_tot); k.i("v_mul_f32", l_tot, fbits(LOG2E), l_tot); k.i("v_exp_f32", l_tot, l_tot)
    for w in range(NW):
        k.i("v_sub_f32", t, ms[w], m_tot); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", t, t)
        k.i("v_fma_f32", l_tot, ls[w], t, l_tot)
    k.i("v_rcp_f32", l_tot, l_tot)

    sc_w = k.v()
    k.i("v_sub_f32", sc_w, m_val, m_tot); k.i("v_mul_f32", sc_w, fbits(LOG2E), sc_w); k.i("v_exp_f32", sc_w, sc_w)
    k.i("v_mul_f32", sc_w, sc_w, l_tot)
    wo = k.v(); k.i("v_lshlrev_b32", wo, 11, wave); k.i("v_add_nc_u32", wo, wo, voff)
    for u in range(4):
        for j in range(4): k.i("v_mul_f32", ov[u][j], ov[u][j], sc_w)
        k.dstore(128, wo, ov[u], lds_o + u * 512)
    k.barrier()

    to = k.v(); k.i("v_lshlrev_b32", to, 3, k.tid)
    acc2 = k.v(2, align=2); tmp2 = k.v(2, align=2)
    k.dload(64, acc2, to, lds_o); k.need(acc2)
    for w in range(1, NW):
        k.dload(64, tmp2, to, lds_o + w * 2048); k.need(tmp2)
        k.i("v_add_f32", acc2[0], acc2[0], tmp2[0]); k.i("v_add_f32", acc2[1], acc2[1], tmp2[1])
    k.gstore(64, to, acc2, out_base, 0)
    k.end()


def k_comp_merge2():
    """GPU 2-slot softmax merge for compressed KV (ratio=2): out[i] = w0*k0[i] + (1-w0)*k1[i], w0=sigmoid(s0[i]-s1[i]).
    Eliminates CPU g.finish() + softmax on all ratio=2 layers! Grid=(ceil(hd/256),1,1), Block=(256,1,1)."""
    k = Kernel("k_comp_merge2", [("k0", "p"), ("s0", "p"), ("k1", "p"), ("s1", "p"), ("out", "p"), ("n", "u")],
               threads=256, wgid=1, doc="2-slot softmax merge for compressed KV")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    vk0, vs0, vk1, vs1 = k.v(), k.v(), k.v(), k.v()
    k.gload(32, vk0, off, A["k0"], 0); k.gload(32, vs0, off, A["s0"], 0)
    k.gload(32, vk1, off, A["k1"], 0); k.gload(32, vs1, off, A["s1"], 0)
    k.need(vk0, vs0, vk1, vs1)
    # w0 = 1 / (1 + exp(-(s0 - s1))) = 1 / (1 + exp(s1 - s0))
    d, w0, w1, res = k.v(), k.v(), k.v(), k.v()
    k.i("v_sub_f32", d, vs1, vs0)
    k.i("v_mul_f32", d, fbits(LOG2E), d)
    k.i("v_exp_f32", d, d)
    k.i("v_add_f32", d, 1.0, d)
    k.i("v_rcp_f32", w0, d)
    k.i("v_sub_f32", w1, 1.0, w0)
    k.i("v_mul_f32", res, vk0, w0)
    k.i("v_fma_f32", res, vk1, w1, res)
    k.gstore(32, off, res, A["out"], 0)
    k.place(done); k.end()


def k_comp_merge2_multi():
    """Batched GPU 2-slot softmax merge across n_odd slots: out[wgy] = merge(k0_ptrs[wgy], s0_ptrs[wgy], k1[ti_idx[wgy]], s1[ti_idx[wgy]]).
    Grid=(ceil(n/256), n_odd, 1), Block=(256, 1, 1). 100% bit-exact with k_comp_merge2!"""
    k = Kernel(
        "k_comp_merge2_multi",
        [("k0_ptrs", "p"), ("s0_ptrs", "p"), ("k1_buf", "p"), ("s1_buf", "p"), ("ti_idx", "p"), ("out_buf", "p"), ("n", "u")],
        threads=256, wgid=2, doc="Batched 2-slot softmax merge for compressed KV",
    )
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    o4 = k.s(); o8 = k.s()
    k.i("s_lshl_b32", o4, k.wgy, 2); k.i("s_lshl_b32", o8, k.wgy, 3)
    k0_p = k.s(2); s0_p = k.s(2); ti = k.s()
    k.i("s_load_b64", k0_p, A["k0_ptrs"], o8)
    k.i("s_load_b64", s0_p, A["s0_ptrs"], o8)
    k.i("s_load_b32", ti, A["ti_idx"], o4)
    k.i("s_waitcnt", "lgkmcnt(0)")

    n4 = k.s(); lo = k.s(); hi = k.s()
    k.i("s_lshl_b32", n4, A["n"], 2)
    k1_p = k.s(2); s1_p = k.s(2); out_p = k.s(2)
    k.i("s_mul_i32", lo, ti, n4); k.i("s_mul_hi_u32", hi, ti, n4)
    k.i("s_add_u32", k1_p[0], A["k1_buf"][0], lo); k.i("s_addc_u32", k1_p[1], A["k1_buf"][1], hi)
    k.i("s_add_u32", s1_p[0], A["s1_buf"][0], lo); k.i("s_addc_u32", s1_p[1], A["s1_buf"][1], hi)
    k.i("s_mul_i32", lo, k.wgy, n4); k.i("s_mul_hi_u32", hi, k.wgy, n4)
    k.i("s_add_u32", out_p[0], A["out_buf"][0], lo); k.i("s_addc_u32", out_p[1], A["out_buf"][1], hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    vk0, vs0, vk1, vs1 = k.v(), k.v(), k.v(), k.v()
    k.gload(32, vk0, off, k0_p, 0); k.gload(32, vs0, off, s0_p, 0)
    k.gload(32, vk1, off, k1_p, 0); k.gload(32, vs1, off, s1_p, 0)
    k.need(vk0, vs0, vk1, vs1)
    d, w0, w1, res = k.v(), k.v(), k.v(), k.v()
    k.i("v_sub_f32", d, vs1, vs0)
    k.i("v_mul_f32", d, fbits(LOG2E), d)
    k.i("v_exp_f32", d, d)
    k.i("v_add_f32", d, 1.0, d)
    k.i("v_rcp_f32", w0, d)
    k.i("v_sub_f32", w1, 1.0, w0)
    k.i("v_mul_f32", res, vk0, w0)
    k.i("v_fma_f32", res, vk1, w1, res)
    k.gstore(32, off, res, out_p, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_router_top6():
    """1-wave GPU DeepSeek-V4.1 Router (n_routed=384, top_k=6): softplus -> sqrt -> +bias -> top6 -> sort ascending -> norm*scale.
    Writes 6 int32 eids to out_e and 6 f32 weights to out_w (48 bytes total, eliminates 40x CPU NumPy router!).
    Grid=(1, 1, 1), Block=(32, 1, 1). Each of 32 lanes owns 12 experts (32*12 = 384)."""
    k = Kernel("k_router_top6", [("gl", "p"), ("bias", "p"), ("out_e", "p"), ("out_w", "p"), ("scale_bits", "u")],
               threads=32, wgid=0, doc="1-wave GPU Router top-6 (384 experts)")
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    sel = k.permsel()
    LN2 = 0.6931471805599453

    # Each lane holds 12 scores sc[0..11] and 12 keys key[0..11] (sc + bias) for experts m*32 + lane!
    sc = [k.v() for _ in range(12)]
    key = [k.v() for _ in range(12)]
    off = k.v(); k.i("v_lshlrev_b32", off, 2, lane)
    gl_v = [k.v() for _ in range(12)]
    b_v = [k.v() for _ in range(12)]
    for m in range(12):
        k.gload(32, gl_v[m], off, A["gl"], m * 128)
        k.gload(32, b_v[m], off, A["bias"], m * 128)
    k.need(*gl_v, *b_v)

    # softplus(x) = max(x, 0) + log(1 + exp(-|x|)) = max(x,0) + log2(1 + exp2(-|x|*LOG2E)) * LN2; sc = sqrt(sp)
    t, a, mx = k.v(), k.v(), k.v()
    for m in range(12):
        k.i("v_max_f32", mx, 0.0, gl_v[m])
        k.i("v_and_b32", a, 0x7fffffff, gl_v[m]) # |x|
        k.i("v_mul_f32", t, fbits(-LOG2E), a)
        k.i("v_exp_f32", t, t)
        k.i("v_add_f32", t, 1.0, t)
        k.i("v_log_f32", t, t)
        k.i("v_fma_f32", t, t, fbits(LN2), mx)
        k.i("v_sqrt_f32", sc[m], t)
        k.i("v_add_f32", key[m], sc[m], b_v[m])

    # 6 rounds of argmax across 384 experts -> store (top_e[r], top_sc[r]) in SGPRs!
    top_e = [k.s() for _ in range(6)]
    top_sc = [k.s() for _ in range(6)]
    best_k, best_i, best_s = k.v(), k.v(), k.v()
    tk, ti, ts = k.v(), k.v(), k.v()
    neg_inf = k.v(); k.i("v_mov_b32", neg_inf, fbits(-1e30))
    excl_inf = k.v(); k.i("v_mov_b32", excl_inf, 0xFF800000)
    # Sanitize any NaN keys to -1e30 so NaN never beats finite scores; mask winners with -Inf
    for m in range(12):
        k.i("v_cmp_eq_f32", "vcc_lo", key[m], key[m])
        k.i("v_cndmask_b32", key[m], neg_inf, key[m], "vcc_lo")
        k.i("v_max_f32", key[m], key[m], neg_inf)
    gt_s, eq_s, lt_s = k.s(), k.s(), k.s()

    for r in range(6):
        # Local max over m=0..11 in this lane (ascending eid -> strict > preserves lower eid)
        k.i("v_mov_b32", best_k, key[0])
        k.i("v_mov_b32", best_i, lane)
        k.i("v_mov_b32", best_s, sc[0])
        for m in range(1, 12):
            k.i("v_cmp_gt_f32", "vcc_lo", key[m], best_k)
            k.i("v_cndmask_b32", best_k, best_k, key[m], "vcc_lo")
            k.i("v_cndmask_b32", best_s, best_s, sc[m], "vcc_lo")
            k.i("v_add_nc_u32", ti, m * 32, lane)
            k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")

        # Wave32 argmax reduction (exact tie-break: tk > best_k OR (tk == best_k AND ti < best_i))
        for m_x in (1, 2, 4, 8):
            k.i("v_mov_b32_dpp", tk, best_k, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_mov_b32_dpp", ti, best_i, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_mov_b32_dpp", ts, best_s, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_cmp_gt_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", gt_s, "vcc_lo")
            k.i("v_cmp_eq_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", eq_s, "vcc_lo")
            k.i("v_cmp_lt_u32", "vcc_lo", ti, best_i); k.i("s_mov_b32", lt_s, "vcc_lo")
            k.i("s_and_b32", eq_s, eq_s, lt_s); k.i("s_or_b32", "vcc_lo", gt_s, eq_s)
            k.i("v_cndmask_b32", best_k, best_k, tk, "vcc_lo")
            k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")
            k.i("v_cndmask_b32", best_s, best_s, ts, "vcc_lo")
        k.i("v_permlanex16_b32", tk, best_k, sel[0], sel[1])
        k.i("v_permlanex16_b32", ti, best_i, sel[0], sel[1])
        k.i("v_permlanex16_b32", ts, best_s, sel[0], sel[1])
        k.i("v_cmp_gt_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", gt_s, "vcc_lo")
        k.i("v_cmp_eq_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", eq_s, "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", ti, best_i); k.i("s_mov_b32", lt_s, "vcc_lo")
        k.i("s_and_b32", eq_s, eq_s, lt_s); k.i("s_or_b32", "vcc_lo", gt_s, eq_s)
        k.i("v_cndmask_b32", best_k, best_k, tk, "vcc_lo")
        k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")
        k.i("v_cndmask_b32", best_s, best_s, ts, "vcc_lo")

        k.i("v_readfirstlane_b32", top_e[r], best_i)
        k.i("v_readfirstlane_b32", top_sc[r], best_s)

        # Mask out winner in its lane
        if r < 5:
            for m in range(12):
                k.i("v_add_nc_u32", ti, m * 32, lane)
                k.i("v_cmp_eq_u32", "vcc_lo", ti, top_e[r])
                k.i("v_cndmask_b32", key[m], key[m], excl_inf, "vcc_lo")

    # Lane 0 sorts the 6 (eid, sc) pairs ascending by eid, normalizes weights, and stores out_e[0..5], out_w[0..5]!
    l_st = k.label("rt_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_st)
    ve = [k.v() for _ in range(6)]
    vw = [k.v() for _ in range(6)]
    for r in range(6):
        k.i("v_mov_b32", ve[r], top_e[r])
        k.i("v_mov_b32", vw[r], top_sc[r])
    # Bubble/network sort 6 elements ascending by eid
    for i in range(6):
        for j in range(i + 1, 6):
            k.i("v_cmp_gt_u32", "vcc_lo", ve[i], ve[j])
            k.i("v_cndmask_b32", ti, ve[i], ve[j], "vcc_lo")
            k.i("v_cndmask_b32", ve[j], ve[j], ve[i], "vcc_lo")
            k.i("v_mov_b32", ve[i], ti)
            k.i("v_cndmask_b32", ts, vw[i], vw[j], "vcc_lo")
            k.i("v_cndmask_b32", vw[j], vw[j], vw[i], "vcc_lo")
            k.i("v_mov_b32", vw[i], ts)
    # Normalize weights: w[i] = vw[i] / (sum + 1e-20) * route_scale
    sm = k.v(); k.i("v_add_f32", sm, vw[0], vw[1])
    for r in range(2, 6): k.i("v_add_f32", sm, sm, vw[r])
    k.i("v_add_f32", sm, sm, fbits(1e-20))
    k.i("v_rcp_f32", sm, sm)
    k.i("v_mul_f32", sm, sm, A["scale_bits"])
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    for r in range(6):
        k.i("v_mul_f32", vw[r], vw[r], sm)
        k.gstore(32, z0, ve[r], A["out_e"], r * 4)
        k.gstore(32, z0, vw[r], A["out_w"], r * 4)
    k.place(l_st); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_rope_dyn():
    """In-place RoPE reading `pos` dynamically from a GPU uint32 buffer `step_u32[pos_idx]` (PM4-graph-friendly!).
    Grid=(n_heads, 1, 1), Block=(32, 1, 1)."""
    k = Kernel(
        "k_rope_dyn",
        [("x", "p"), ("cos", "p"), ("sin", "p"), ("step_u32", "p"), ("head_dim", "u"), ("rope_dim", "u"), ("pos_idx", "u"), ("inverse", "u")],
        threads=32, wgid=1, doc="Dynamic-pos in-place RoPE for full-layer PM4 graphs",
    )
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    # Vector load pos = step_u32[pos_idx] (coherent!)
    pi_v = k.v(); pos_v = k.v(); pos_s = k.s()
    k.i("v_lshlrev_b32", pi_v, 2, A["pos_idx"])
    k.gload(32, pos_v, pi_v, A["step_u32"], 0); k.need(pos_v)
    k.i("v_readfirstlane_b32", pos_s, pos_v)

    half = k.s(); k.i("s_lshr_b32", half, A["rope_dim"], 1)
    done = k.label("done")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, half); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    # tab_off = (pos * half + lane) * 4
    p_off = k.s(); k.i("s_mul_i32", p_off, pos_s, half); k.i("s_lshl_b32", p_off, p_off, 2)
    cb, sb = k.s(2), k.s(2); k.add64(cb, A["cos"], p_off); k.add64(sb, A["sin"], p_off)
    t_off = k.v(); k.i("v_lshlrev_b32", t_off, 2, lane)
    cv, sv = k.v(), k.v()
    k.gload(32, cv, t_off, cb, 0); k.gload(32, sv, t_off, sb, 0)

    # x_base = x + (wgx * head_dim + (head_dim - rope_dim)) * 4  (last rope_dim=64 elements, exact match to k_rope!)
    h_off, h_sub = k.s(), k.s()
    k.i("s_mul_i32", h_off, k.wgx, A["head_dim"])
    k.i("s_sub_u32", h_sub, A["head_dim"], A["rope_dim"])
    k.i("s_add_u32", h_off, h_off, h_sub)
    k.i("s_lshl_b32", h_off, h_off, 2)
    xb = k.s(2); k.add64(xb, A["x"], h_off)
    o0 = k.v(); o1 = k.v()
    k.i("v_lshlrev_b32", o0, 3, lane); k.i("v_add_nc_u32", o1, 4, o0)
    x0, x1 = k.v(), k.v()
    k.gload(32, x0, o0, xb, 0); k.gload(32, x1, o1, xb, 0)
    k.need(cv, sv, x0, x1)

    # if inverse: sv = -sv
    inv_neg = k.v(); k.i("v_xor_b32", inv_neg, 0x80000000, sv)
    k.i("v_cmp_ne_u32", "vcc_lo", 0, A["inverse"])
    k.i("v_cndmask_b32", sv, sv, inv_neg, "vcc_lo")

    y0, y1, nsv = k.v(), k.v(), k.v()
    k.i("v_xor_b32", nsv, 0x80000000, sv)
    k.i("v_mul_f32", y0, x0, cv); k.i("v_fma_f32", y0, x1, nsv, y0)
    k.i("v_mul_f32", y1, x0, sv); k.i("v_fma_f32", y1, x1, cv, y1)
    k.gstore(32, o0, y0, xb, 0); k.gstore(32, o1, y1, xb, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_copy_slot_dyn():
    """Copy dim floats from src into dst[step_u32[slot_idx] * dim] (PM4-graph-friendly!).
    Grid=(ceil(dim/256), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_copy_slot_dyn", [("src", "p"), ("dst", "p"), ("step_u32", "p"), ("slot_idx", "u"), ("dim", "u")],
               threads=256, wgid=1, doc="Dynamic-slot KV cache copy")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    si_v = k.v(); sl_v = k.v(); slot_s = k.s()
    k.i("v_lshlrev_b32", si_v, 2, A["slot_idx"])
    k.gload(32, sl_v, si_v, A["step_u32"], 0); k.need(sl_v)
    k.i("v_readfirstlane_b32", slot_s, sl_v)

    s_b = k.s(2); db = k.s(2)
    k.i("s_mul_i32", s_b[0], slot_s, A["dim"]); k.i("s_mul_hi_u32", s_b[1], slot_s, A["dim"])
    k.i("s_lshl_b64", s_b, s_b, 2)
    k.i("s_add_u32", db[0], A["dst"][0], s_b[0]); k.i("s_addc_u32", db[1], A["dst"][1], s_b[1])
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = k.v(); k.gload(32, v, off, A["src"], 0); k.need(v)
    k.gstore(32, off, v, db, 0)
    k.place(done); k.end()


def k_sparse_attn_2kv_dyn():
    """Split-K 8-wave 2-KV sparse attention reading n_idx dynamically from step_u32[n_idx_slot] (PM4-graph-friendly!).
    Grid=(n_heads, 1, 1), Block=(256, 1, 1)."""
    NW = 8
    k = Kernel(
        "k_sparse_attn_2kv_dyn",
        [("q", "p"), ("win_kv", "p"), ("comp_kv", "p"), ("sink", "p"), ("idxs", "p"), ("out", "p"),
         ("step_u32", "p"), ("n_idx_slot", "u"), ("win", "u"), ("scale_bits", "u")],
        threads=NW * 32, wgid=1, doc="Dynamic-n_idx Split-K 8-wave 2-KV sparse attention",
    )
    A = k.arg
    lds_ml = k.lds(NW * 8, 8)
    lds_o = k.lds(NW * 2048, 16)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    # Load n_idx = step_u32[n_idx_slot]
    ni_v = k.v(); n_v = k.v(); n_idx_s = k.s()
    k.i("v_lshlrev_b32", ni_v, 2, A["n_idx_slot"])
    k.gload(32, n_v, ni_v, A["step_u32"], 0); k.need(n_v)
    k.i("v_readfirstlane_b32", n_idx_s, n_v)

    h_off = k.s(); k.i("s_lshl_b32", h_off, k.wgx, 11)
    q_base, out_base = k.s(2), k.s(2)
    k.add64(q_base, A["q"], h_off); k.add64(out_base, A["out"], h_off)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    lds_lut = k.lds(16 * 4, 16)
    _e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    _ll = k.label("fp4_lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", _ll)
    _lz = k.v(); _lv = k.v(); k.i("v_mov_b32", _lz, 0)
    for _li, _fv in enumerate(_e2m1):
        k.i("v_mov_b32", _lv, fbits(_fv)); k.dstore(32, _lz, _lv, lds_lut + _li * 4)
    k.place(_ll); k.i("s_mov_b32", "exec_lo", -1); k.free(_lz, _lv); k.barrier()
    voff_fp4 = k.v(); k.i("v_lshrrev_b32", voff_fp4, 1, lane); k.i("v_lshlrev_b32", voff_fp4, 2, voff_fp4)
    sh16_fp4 = k.v(); k.i("v_and_b32", sh16_fp4, 1, lane); k.i("v_lshlrev_b32", sh16_fp4, 4, sh16_fp4)
    sc_off_fp4 = k.v(); k.i("v_lshrrev_b32", sc_off_fp4, 2, lane)  # 0..7 (group idx within 128 dims!)
    fp4_pk = k.v(); fp4_sc = k.v(); fp4_scn = k.v(); fp4_scs = k.v(); fp4_nib = k.v()
    qv = [k.v(4, align=4) for _ in range(4)]
    ov = [k.v(4, align=4) for _ in range(4)]
    kv = [k.v(4, align=4) for _ in range(4)]
    for u in range(4):
        k.gload(128, qv[u], voff, q_base, u * 512)
        for j in range(4): k.i("v_mov_b32", ov[u][j], 0.0)
    k.need(*qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    j_s = k.s(); k.i("s_mov_b32", j_s, wid)
    slot_s = k.s(); sl_lo, sl_hi = k.s(), k.s(); kv_base = k.s(2); base_s = k.s(2)
    j_byte = k.s(); j_v = k.v(); slot_v = k.v()
    dot, t, m_new, alpha, p_val = k.v(), k.v(), k.v(), k.v(), k.v()

    lp, lp_next, lp_end = k.label("lp"), k.label("lpn"), k.label("lpe")
    l_cmp, l_go = k.label("is_cmp"), k.label("do_ld")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, n_idx_s); k.br("scc1", lp_end)
    k.i("s_lshl_b32", j_byte, j_s, 2); k.i("v_mov_b32", j_v, j_byte)
    k.gload(32, slot_v, j_v, A["idxs"], 0); k.need(slot_v)
    k.i("v_readfirstlane_b32", slot_s, slot_v)
    k.i("s_cmp_lt_i32", slot_s, 0); k.br("scc1", lp_next)

    k.i("s_cmp_ge_u32", slot_s, A["win"]); k.br("scc1", l_cmp)
    k.i("s_lshl_b32", sl_lo, slot_s, 11); k.i("s_lshr_b32", sl_hi, slot_s, 21)
    k.i("s_add_u32", kv_base[0], A["win_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["win_kv"][1], sl_hi)
    for u in range(4): k.gload(128, kv[u], voff, kv_base, u * 512)
    k.need(*kv)
    k.br("", l_go)
    k.place(l_cmp)
    k.i("s_sub_u32", slot_s, slot_s, A["win"])
    k.i("s_mul_i32", sl_lo, slot_s, 288); k.i("s_mul_hi_u32", sl_hi, slot_s, 288)
    k.i("s_add_u32", kv_base[0], A["comp_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["comp_kv"][1], sl_hi)
    for u in range(4):
        k.gload(32, fp4_pk, voff_fp4, kv_base, u * 64)
        k.gload(8, fp4_sc, sc_off_fp4, kv_base, 256 + u * 8)
        k.need(fp4_pk, fp4_sc)
        # E4M3FN byte fp4_sc -> f32 scale
        k.i("v_add_nc_u32", fp4_scn, 0x3C0, fp4_sc); k.i("v_lshlrev_b32", fp4_scn, 20, fp4_scn)
        k.i("v_cvt_f32_u32", fp4_scs, fp4_sc); k.i("v_mul_f32", fp4_scs, fp4_scs, fbits(2.0 ** -9))
        k.i("v_cmp_ge_u32", "vcc_lo", fp4_sc, 8)
        k.i("v_cndmask_b32", fp4_sc, fp4_scs, fp4_scn, "vcc_lo")
        # Extract 4 E2M1 nibbles -> LUT -> multiply by E4M3 scale!
        k.i("v_lshrrev_b32", fp4_pk, sh16_fp4, fp4_pk)
        for _ni in range(4):
            if _ni == 0:
                k.i("v_and_b32", fp4_nib, 15, fp4_pk)
            else:
                k.i("v_bfe_u32", fp4_nib, fp4_pk, _ni * 4, 4)
            k.i("v_lshlrev_b32", fp4_nib, 2, fp4_nib)
            k.dload(32, kv[u][_ni], fp4_nib, lds_lut)
        k.need(kv[u])
        for _ni in range(4):
            k.i("v_mul_f32", kv[u][_ni], kv[u][_ni], fp4_sc)
    k.place(l_go)

    k.i("v_mul_f32", dot, qv[0][0], kv[0][0])
    for u in range(4):
        for j in range(4):
            if u == 0 and j == 0: continue
            k.i("v_fma_f32", dot, qv[u][j], kv[u][j], dot)
    k.wave_sum(dot, t, sel)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])

    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, dot, m_new);   k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val)
    for u in range(4):
        for j in range(4):
            k.i("v_mul_f32", ov[u][j], ov[u][j], alpha)
            k.i("v_fma_f32", ov[u][j], p_val, kv[u][j], ov[u][j])
    k.i("v_mov_b32", m_val, m_new)

    k.place(lp_next)
    k.i("s_add_u32", j_s, j_s, NW)
    k.br("", lp)
    k.place(lp_end)

    l_ml = k.label("st_ml")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ml)
    ml_off = k.v(); k.i("v_lshlrev_b32", ml_off, 3, wave)
    k.dstore(32, ml_off, m_val, lds_ml); k.dstore(32, ml_off, l_val, lds_ml + 4)
    k.place(l_ml); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ms = [k.v() for _ in range(NW)]; ls = [k.v() for _ in range(NW)]
    for w in range(NW):
        k.dload(32, ms[w], z0, lds_ml + w * 8); k.dload(32, ls[w], z0, lds_ml + w * 8 + 4)
    sink_off = k.s(); sink_s = k.s()
    k.i("s_lshl_b32", sink_off, k.wgx, 2); k.sload(32, sink_s, A["sink"], sink_off)
    k.need(*ms, *ls, sink_s)

    m_tot = k.v(); k.i("v_mov_b32", m_tot, sink_s)
    for w in range(NW): k.i("v_max_f32", m_tot, m_tot, ms[w])
    l_tot = k.v()
    k.i("v_sub_f32", l_tot, sink_s, m_tot); k.i("v_mul_f32", l_tot, fbits(LOG2E), l_tot); k.i("v_exp_f32", l_tot, l_tot)
    for w in range(NW):
        k.i("v_sub_f32", t, ms[w], m_tot); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", t, t)
        k.i("v_fma_f32", l_tot, ls[w], t, l_tot)
    k.i("v_rcp_f32", l_tot, l_tot)

    sc_w = k.v()
    k.i("v_sub_f32", sc_w, m_val, m_tot); k.i("v_mul_f32", sc_w, fbits(LOG2E), sc_w); k.i("v_exp_f32", sc_w, sc_w)
    k.i("v_mul_f32", sc_w, sc_w, l_tot)
    wo = k.v(); k.i("v_lshlrev_b32", wo, 11, wave); k.i("v_add_nc_u32", wo, wo, voff)
    for u in range(4):
        for j in range(4): k.i("v_mul_f32", ov[u][j], ov[u][j], sc_w)
        k.dstore(128, wo, ov[u], lds_o + u * 512)
    k.barrier()

    to = k.v(); k.i("v_lshlrev_b32", to, 3, k.tid)
    acc2 = k.v(2, align=2); tmp2 = k.v(2, align=2)
    k.dload(64, acc2, to, lds_o); k.need(acc2)
    for w in range(1, NW):
        k.dload(64, tmp2, to, lds_o + w * 2048); k.need(tmp2)
        k.i("v_add_f32", acc2[0], acc2[0], tmp2[0]); k.i("v_add_f32", acc2[1], acc2[1], tmp2[1])
    k.gstore(64, to, acc2, out_base, 0)
    k.end()


def k_reduce_add_bf16():
    """Fused deterministic reduce + BF16 pack (eliminates 1 dispatch + 1 barrier per layer in MoE!):
    out_bf16[i] = bf16_rne(dst[i] + sum_{e=0..n_rows-1} src[e*dim + i]). Grid=(ceil(dim/512), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_reduce_add_bf16", [("dst", "p"), ("src", "p"), ("out_bf", "p"), ("n_rows", "u"), ("dim", "u")],
               threads=256, wgid=1, doc="Fused multi-row reduce + BF16 pack")
    A = k.arg
    done = k.label("done")
    base = k.s(); i2 = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", i2, base, k.tid) # pair index (2 floats/thread)
    half_d = k.s(); k.i("s_lshr_b32", half_d, A["dim"], 1)
    k.i("v_cmp_lt_u32", "vcc_lo", i2, half_d); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    off = k.v(); k.i("v_lshlrev_b32", off, 3, i2) # 8 bytes (2 floats)
    acc = k.v(2, align=2); k.gload(64, acc, off, A["dst"], 0); k.need(acc)
    sb = k.s(2); k.i("s_mov_b32", sb[0], A["src"][0]); k.i("s_mov_b32", sb[1], A["src"][1])
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    ctr = k.s(); k.i("s_mov_b32", ctr, A["n_rows"])
    sv = k.v(2, align=2)
    l_norow = k.label("norow")
    k.i("s_cmp_eq_u32", ctr, 0); k.br("scc1", l_norow)
    with k.loop(ctr):
        k.gload(64, sv, off, sb, 0); k.need(sv)
        k.i("v_add_f32", acc[0], acc[0], sv[0])
        k.i("v_add_f32", acc[1], acc[1], sv[1])
        k.add64(sb, sb, stride)
    k.place(l_norow)
    # RNE round f32 -> bf16 & pack 2 bf16s into 1 uint32 (exact match to k_f32_to_bf16!)
    t0, t1 = k.v(), k.v()
    k.i("v_lshrrev_b32", t0, 16, acc[0]); k.i("v_and_b32", t0, 1, t0); k.i("v_add_nc_u32", t0, 0x7fff, t0)
    k.i("v_add_nc_u32", acc[0], acc[0], t0); k.i("v_lshrrev_b32", acc[0], 16, acc[0])
    k.i("v_lshrrev_b32", t1, 16, acc[1]); k.i("v_and_b32", t1, 1, t1); k.i("v_add_nc_u32", t1, 0x7fff, t1)
    k.i("v_add_nc_u32", acc[1], acc[1], t1); k.i("v_and_b32", acc[1], 0xffff0000, acc[1])
    k.i("v_or_b32", acc[0], acc[0], acc[1])
    boff = k.v(); k.i("v_lshlrev_b32", boff, 2, i2)
    k.gstore(32, boff, acc[0], A["out_bf"], 0)
    k.place(done); k.end()


def k_f8sw_1280_l16():
    """Zero-tail 16-lanes/row FP8 GEMV for K=1280 (wq_b: 223.4 GB/s = 94% bus; sh_w2: 214.0 GB/s = 90% bus!).
    2 rows/wave = 8 rows/WG, 256B contiguous per step, 5 exact steps (0 tail, 0 LDS reduction barriers), slc weights.
    Grid=(ceil(rows/8), 1, 1), Block=(128, 1, 1)."""
    K = 1280; LPR = 16; rpw = 2; thr = 128; nsc = K // 32; lpr_sh = 4
    k = Kernel("k_f8sw_1280_l16", [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("ws", "u"), ("xs", "u"), ("ys", "u"), ("tok0", "u")],
               threads=thr, wgid=1, doc="Zero-tail 16-lane/row FP8 GEMV K=1280 (94% bus)")
    A = k.arg
    done = k.label("done")
    tab = k.lds(1024, 4)
    with k.phase():
        te, th, tf, tq, ta = k.v(), k.v(), k.v(), k.v(), k.v()
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", te, k.tid)
            else: k.i("v_add_nc_u32", te, 128, k.tid)
            k.i("v_and_b32", th, 0x80, te); k.i("v_lshlrev_b32", th, 8, th)
            k.i("v_and_b32", tf, 0x7f, te); k.i("v_lshlrev_b32", tf, 7, tf)
            k.i("v_or_b32", tq, th, tf); k.i("v_cvt_f32_f16", tq, tq)
            k.i("v_lshlrev_b32", ta, 2, te); k.dstore(32, ta, tq, tab)
    k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    srow0 = k.s(); k.i("s_lshl_b32", srow0, k.wgx, 3)
    st_s = k.s(); k.i("s_lshl_b32", st_s, wid, 1); k.i("s_add_u32", srow0, srow0, st_s)
    k.i("s_cmp_ge_u32", srow0, A["rows"]); k.br("scc1", done)

    sub_l = k.v(); vrow = k.v(); r_cl = k.v()
    k.i("v_and_b32", sub_l, 15, lane)
    k.i("v_lshrrev_b32", vrow, lpr_sh, lane); k.i("v_add_nc_u32", vrow, srow0, vrow)
    rmax = k.s(); k.i("s_sub_u32", rmax, A["rows"], 1); k.i("v_min_u32", r_cl, rmax, vrow)

    tw_lo, tw_hi = k.s(), k.s(); k.i("s_mul_i32", tw_lo, A["rows"], K); k.i("s_mul_hi_u32", tw_hi, A["rows"], K)
    s_ptr = k.s(2); k.i("s_add_u32", s_ptr[0], A["w"][0], tw_lo); k.i("s_addc_u32", s_ptr[1], A["w"][1], tw_hi)

    woff, soff, xoff = k.v(), k.v(), k.v()
    k.i("v_mul_lo_u32", woff, r_cl, K); k.i("v_lshl_add_u32", woff, sub_l, 4, woff)
    k.i("v_mul_lo_u32", soff, r_cl, nsc)
    st_v = k.v(); k.i("v_lshrrev_b32", st_v, 1, sub_l); k.i("v_add_nc_u32", soff, soff, st_v); k.free(st_v)
    k.i("v_lshlrev_b32", xoff, 6, sub_l)

    acc = k.v(); k.i("v_mov_b32", acc, 0.0)
    wv = k.v(4, align=4); sc = k.v()
    xv = [k.v(4, align=4) for _ in range(4)]
    wq = [k.v() for _ in range(16)]
    ta = [k.v() for _ in range(4)]; sb = k.v()

    iters = k.s(); k.i("s_mov_b32", iters, 5)
    with k.loop(iters):
        k.gload(128, wv, woff, A["w"], 0, mod="slc")
        k.gload(8, sc, soff, s_ptr, 0, mod="slc")
        for j in range(4): k.gload(128, xv[j], xoff, A["x"], j * 16)
        k.need(wv, sc)
        k.i("v_add_nc_u32", sc, 8, sc); k.i("v_lshlrev_b32", sc, 23, sc)
        for p in range(16):
            q = p & 3; tr = ta[q]
            if q == 0: k.i("v_lshlrev_b32", tr, 2, wv[p >> 2])
            else: k.i("v_lshrrev_b32", tr, 8 * q - 2, wv[p >> 2])
            k.i("v_and_b32", tr, 0x3fc, tr); k.dload(32, wq[p], tr, tab)
        k.need(*wq, xv[0], xv[1], xv[2], xv[3])
        k.i("v_mul_f32", sb, wq[0], xv[0][0])
        for j in range(4):
            for c in range(4):
                if j == 0 and c == 0: continue
                k.i("v_fma_f32", sb, wq[j * 4 + c], xv[j][c], sb)
        k.i("v_fma_f32", acc, sb, sc, acc)
        k.i("v_add_nc_u32", woff, 256, woff)
        k.i("v_add_nc_u32", soff, 8, soff)
        k.i("v_add_nc_u32", xoff, 1024, xoff)

    t = k.v()
    for m in (1, 2, 4, 8):
        k.i("v_mov_b32_dpp", t, acc, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_add_f32", acc, acc, t)

    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, sub_l); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("v_cmp_lt_u32", "vcc_lo", vrow, A["rows"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo")
    k.br("execz", lst)
    yoff = k.v(); k.i("v_lshlrev_b32", yoff, 2, vrow)
    k.gstore(32, yoff, acc, A["y"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.place(done); k.end()


def k_hc_post_bf16():
    """Fused BF16 allreduce add + HC post expand (eliminates 80 k_bf16_add_f32 dispatches + 80 barriers/tok!):
    sub = bf16(a_bf) + bf16(b_bf); h_out[j, i] = post[j] * sub + sum_{r=0..3} comb[r, j] * h_in[r, i].
    Grid=(ceil(dim/512), 1, 1), Block=(256, 1, 1) -> 2 elements/thread (b64 coalesced!)."""
    k = Kernel(
        "k_hc_post_bf16",
        [("a_bf", "p"), ("b_bf", "p"), ("h_in", "p"), ("post", "p"), ("comb", "p"), ("h_out", "p"), ("dim", "u")],
        threads=256, wgid=1, doc="Fused BF16 add + HC post expand (2 elems/thr)",
    )
    A = k.arg
    done = k.label("done")
    base = k.s(); i2 = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", i2, base, k.tid)
    half_d = k.s(); k.i("s_lshr_b32", half_d, A["dim"], 1)
    k.i("v_cmp_lt_u32", "vcc_lo", i2, half_d); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ps = k.v(4, align=4)
    cm = [k.v(4, align=4) for _ in range(4)]
    k.gload(128, ps, z0, A["post"], 0)
    for r in range(4): k.gload(128, cm[r], z0, A["comb"], r * 16)

    boff = k.v(); k.i("v_lshlrev_b32", boff, 2, i2) # 4 bytes = 2 bf16
    foff = k.v(); k.i("v_lshlrev_b32", foff, 3, i2) # 8 bytes = 2 f32
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    hi_b = [A["h_in"]]; ho_b = [A["h_out"]]
    for _ in range(3):
        b1, b2 = k.s(2), k.s(2); k.add64(b1, hi_b[-1], stride); k.add64(b2, ho_b[-1], stride)
        hi_b.append(b1); ho_b.append(b2)

    av, bv = k.v(), k.v()
    k.gload(32, av, boff, A["a_bf"], 0); k.gload(32, bv, boff, A["b_bf"], 0)
    rv = [k.v(2, align=2) for _ in range(4)]
    for r in range(4): k.gload(64, rv[r], foff, hi_b[r], 0)
    k.need(av, bv, *rv, ps, *cm)

    s0, s1, t0, t1 = k.v(), k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", s0, 16, av); k.i("v_lshlrev_b32", t0, 16, bv); k.i("v_add_f32", s0, s0, t0)
    k.i("v_and_b32", s1, 0xffff0000, av); k.i("v_and_b32", t1, 0xffff0000, bv); k.i("v_add_f32", s1, s1, t1)

    out2 = k.v(2, align=2)
    for j in range(4):
        k.i("v_mul_f32", out2[0], s0, ps[j]); k.i("v_mul_f32", out2[1], s1, ps[j])
        for r in range(4):
            k.i("v_fma_f32", out2[0], rv[r][0], cm[r][j], out2[0])
            k.i("v_fma_f32", out2[1], rv[r][1], cm[r][j], out2[1])
        k.gstore(64, foff, out2, ho_b[j], 0)
    k.place(done); k.end()


def k_router_top6_batch():
    """Batched 1-wave-per-token GPU Router (n_routed=384, top_k=6). Grid=(K, 1, 1), Block=(32, 1, 1)."""
    k = Kernel("k_router_top6_batch", [("gl", "p"), ("bias", "p"), ("out_e", "p"), ("out_w", "p"), ("scale_bits", "u")],
               threads=32, wgid=1, doc="Batched GPU Router top-6 (384 experts, K tokens)")
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    sel = k.permsel()
    LN2 = 0.6931471805599453

    # Token bases: gl + wgx*384*4, out_e + wgx*24, out_w + wgx*24
    s0 = k.s()
    gl_b, oe_b, ow_b = k.s(2), k.s(2), k.s(2)
    k.i("s_mul_i32", s0, k.wgx, 384 * 4); k.add64(gl_b, A["gl"], s0)
    k.i("s_mul_i32", s0, k.wgx, 24); k.add64(oe_b, A["out_e"], s0); k.add64(ow_b, A["out_w"], s0)

    sc = [k.v() for _ in range(12)]
    key = [k.v() for _ in range(12)]
    off = k.v(); k.i("v_lshlrev_b32", off, 2, lane)
    gl_v = [k.v() for _ in range(12)]
    b_v = [k.v() for _ in range(12)]
    for m in range(12):
        k.gload(32, gl_v[m], off, gl_b, m * 128)
        k.gload(32, b_v[m], off, A["bias"], m * 128)
    k.need(*gl_v, *b_v)

    t, a, mx = k.v(), k.v(), k.v()
    for m in range(12):
        k.i("v_max_f32", mx, 0.0, gl_v[m])
        k.i("v_and_b32", a, 0x7fffffff, gl_v[m])
        k.i("v_mul_f32", t, fbits(-LOG2E), a); k.i("v_exp_f32", t, t)
        k.i("v_add_f32", t, 1.0, t); k.i("v_log_f32", t, t)
        k.i("v_fma_f32", t, t, fbits(LN2), mx)
        k.i("v_sqrt_f32", sc[m], t)
        k.i("v_add_f32", key[m], sc[m], b_v[m])

    top_e = [k.s() for _ in range(6)]
    top_sc = [k.s() for _ in range(6)]
    best_k, best_i, best_s = k.v(), k.v(), k.v()
    tk, ti, ts = k.v(), k.v(), k.v()
    neg_inf = k.v(); k.i("v_mov_b32", neg_inf, fbits(-1e30))
    excl_inf = k.v(); k.i("v_mov_b32", excl_inf, 0xFF800000)
    for m in range(12):
        k.i("v_cmp_eq_f32", "vcc_lo", key[m], key[m])
        k.i("v_cndmask_b32", key[m], neg_inf, key[m], "vcc_lo")
        k.i("v_max_f32", key[m], key[m], neg_inf)
    gt_s, eq_s, lt_s = k.s(), k.s(), k.s()

    for r in range(6):
        k.i("v_mov_b32", best_k, key[0]); k.i("v_mov_b32", best_i, lane); k.i("v_mov_b32", best_s, sc[0])
        for m in range(1, 12):
            k.i("v_cmp_gt_f32", "vcc_lo", key[m], best_k)
            k.i("v_cndmask_b32", best_k, best_k, key[m], "vcc_lo")
            k.i("v_cndmask_b32", best_s, best_s, sc[m], "vcc_lo")
            k.i("v_add_nc_u32", ti, m * 32, lane)
            k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")
        for m_x in (1, 2, 4, 8):
            k.i("v_mov_b32_dpp", tk, best_k, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_mov_b32_dpp", ti, best_i, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_mov_b32_dpp", ts, best_s, mod=f"row_xmask:{m_x} row_mask:0xf bank_mask:0xf")
            k.i("v_cmp_gt_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", gt_s, "vcc_lo")
            k.i("v_cmp_eq_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", eq_s, "vcc_lo")
            k.i("v_cmp_lt_u32", "vcc_lo", ti, best_i); k.i("s_mov_b32", lt_s, "vcc_lo")
            k.i("s_and_b32", eq_s, eq_s, lt_s); k.i("s_or_b32", "vcc_lo", gt_s, eq_s)
            k.i("v_cndmask_b32", best_k, best_k, tk, "vcc_lo")
            k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")
            k.i("v_cndmask_b32", best_s, best_s, ts, "vcc_lo")
        k.i("v_permlanex16_b32", tk, best_k, sel[0], sel[1])
        k.i("v_permlanex16_b32", ti, best_i, sel[0], sel[1])
        k.i("v_permlanex16_b32", ts, best_s, sel[0], sel[1])
        k.i("v_cmp_gt_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", gt_s, "vcc_lo")
        k.i("v_cmp_eq_f32", "vcc_lo", tk, best_k); k.i("s_mov_b32", eq_s, "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", ti, best_i); k.i("s_mov_b32", lt_s, "vcc_lo")
        k.i("s_and_b32", eq_s, eq_s, lt_s); k.i("s_or_b32", "vcc_lo", gt_s, eq_s)
        k.i("v_cndmask_b32", best_k, best_k, tk, "vcc_lo")
        k.i("v_cndmask_b32", best_i, best_i, ti, "vcc_lo")
        k.i("v_cndmask_b32", best_s, best_s, ts, "vcc_lo")
        k.i("v_readfirstlane_b32", top_e[r], best_i)
        k.i("v_readfirstlane_b32", top_sc[r], best_s)
        if r < 5:
            for m in range(12):
                k.i("v_add_nc_u32", ti, m * 32, lane)
                k.i("v_cmp_eq_u32", "vcc_lo", ti, top_e[r])
                k.i("v_cndmask_b32", key[m], key[m], excl_inf, "vcc_lo")

    l_st = k.label("rtb_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_st)
    ve = [k.v() for _ in range(6)]; vw = [k.v() for _ in range(6)]
    for r in range(6): k.i("v_mov_b32", ve[r], top_e[r]); k.i("v_mov_b32", vw[r], top_sc[r])
    for i in range(6):
        for j in range(i + 1, 6):
            k.i("v_cmp_gt_u32", "vcc_lo", ve[i], ve[j])
            k.i("v_cndmask_b32", ti, ve[i], ve[j], "vcc_lo"); k.i("v_cndmask_b32", ve[j], ve[j], ve[i], "vcc_lo"); k.i("v_mov_b32", ve[i], ti)
            k.i("v_cndmask_b32", ts, vw[i], vw[j], "vcc_lo"); k.i("v_cndmask_b32", vw[j], vw[j], vw[i], "vcc_lo"); k.i("v_mov_b32", vw[i], ts)
    sm = k.v(); k.i("v_add_f32", sm, vw[0], vw[1])
    for r in range(2, 6): k.i("v_add_f32", sm, sm, vw[r])
    k.i("v_add_f32", sm, sm, fbits(1e-20)); k.i("v_rcp_f32", sm, sm); k.i("v_mul_f32", sm, sm, A["scale_bits"])
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    for r in range(6):
        k.i("v_mul_f32", vw[r], vw[r], sm)
        k.gstore(32, z0, ve[r], oe_b, r * 4)
        k.gstore(32, z0, vw[r], ow_b, r * 4)
    k.place(l_st); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_copy_slot_batch():
    """Copy K vectors src[t, :] into dst[((pos0 + t) & (win-1)) * dim] (win is power of 2 = 128!).
    Grid=(ceil(dim/256), K, 1), Block=(256, 1, 1)."""
    k = Kernel("k_copy_slot_batch", [("src", "p"), ("dst", "p"), ("pos0", "u"), ("win_mask", "u"), ("dim", "u")],
               threads=256, wgid=2, doc="Batched K-token KV copy")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    dim4 = k.s(); k.i("s_lshl_b32", dim4, A["dim"], 2)
    lo, hi = k.s(), k.s()
    k.i("s_mul_i32", lo, k.wgy, dim4); k.i("s_mul_hi_u32", hi, k.wgy, dim4)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], lo); k.i("s_addc_u32", sb[1], A["src"][1], hi)
    sl = k.s(); k.i("s_add_u32", sl, A["pos0"], k.wgy); k.i("s_and_b32", sl, sl, A["win_mask"])
    k.i("s_mul_i32", lo, sl, dim4); k.i("s_mul_hi_u32", hi, sl, dim4)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = k.v(); k.gload(32, v, off, sb, 0); k.need(v); k.gstore(32, off, v, db, 0)
    k.place(done); k.end()


def k_sparse_attn_2kv_batch():
    """Batched Split-K 8-wave 2-KV sparse attention for ALL K tokens in ONE dispatch!
    Grid=(lnh, K, 1), Block=(256, 1, 1).
    q: [K, lnh, 512], out: [K, lnh, 512], idxs: [K, idx_stride], n_idxs: [K] u32."""
    NW = 8
    k = Kernel(
        "k_sparse_attn_2kv_batch",
        [("q", "p"), ("win_kv", "p"), ("comp_kv", "p"), ("sink", "p"), ("idxs", "p"), ("n_idxs", "p"), ("out", "p"),
         ("lnh", "u"), ("idx_stride", "u"), ("win", "u"), ("scale_bits", "u")],
        threads=NW * 32, wgid=2, doc="Batched K-token Split-K 8-wave 2-KV sparse attention",
    )
    A = k.arg
    lds_ml = k.lds(NW * 8, 8)
    lds_o = k.lds(NW * 2048, 16)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    # Load n_idx = n_idxs[wgy]
    ni_v = k.v(); n_v = k.v(); n_idx_s = k.s()
    k.i("v_lshlrev_b32", ni_v, 2, k.wgy)
    k.gload(32, n_v, ni_v, A["n_idxs"], 0); k.need(n_v)
    k.i("v_readfirstlane_b32", n_idx_s, n_v)

    # q_base = q + (wgy * lnh + wgx) * 2048; out_base = out + (wgy * lnh + wgx) * 2048
    h_idx = k.s(); h_off = k.s()
    k.i("s_mul_i32", h_idx, k.wgy, A["lnh"]); k.i("s_add_u32", h_idx, h_idx, k.wgx)
    k.i("s_lshl_b32", h_off, h_idx, 11)
    q_base, out_base = k.s(2), k.s(2)
    k.add64(q_base, A["q"], h_off); k.add64(out_base, A["out"], h_off)
    # idx_base = idxs + wgy * idx_stride * 4
    io_s = k.s(); k.i("s_mul_i32", io_s, k.wgy, A["idx_stride"]); k.i("s_lshl_b32", io_s, io_s, 2)
    idx_base = k.s(2); k.add64(idx_base, A["idxs"], io_s)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, lane)
    lds_lut = k.lds(16 * 4, 16)
    _e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    _ll = k.label("fp4_lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", _ll)
    _lz = k.v(); _lv = k.v(); k.i("v_mov_b32", _lz, 0)
    for _li, _fv in enumerate(_e2m1):
        k.i("v_mov_b32", _lv, fbits(_fv)); k.dstore(32, _lz, _lv, lds_lut + _li * 4)
    k.place(_ll); k.i("s_mov_b32", "exec_lo", -1); k.free(_lz, _lv); k.barrier()
    voff_fp4 = k.v(); k.i("v_lshrrev_b32", voff_fp4, 1, lane); k.i("v_lshlrev_b32", voff_fp4, 2, voff_fp4)
    sh16_fp4 = k.v(); k.i("v_and_b32", sh16_fp4, 1, lane); k.i("v_lshlrev_b32", sh16_fp4, 4, sh16_fp4)
    sc_off_fp4 = k.v(); k.i("v_lshrrev_b32", sc_off_fp4, 2, lane)  # 0..7 (group idx within 128 dims!)
    fp4_pk = k.v(); fp4_sc = k.v(); fp4_scn = k.v(); fp4_scs = k.v(); fp4_nib = k.v()
    qv = [k.v(4, align=4) for _ in range(4)]
    ov = [k.v(4, align=4) for _ in range(4)]
    kv = [k.v(4, align=4) for _ in range(4)]
    for u in range(4):
        k.gload(128, qv[u], voff, q_base, u * 512)
        for j in range(4): k.i("v_mov_b32", ov[u][j], 0.0)
    k.need(*qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    j_s = k.s(); k.i("s_mov_b32", j_s, wid)
    slot_s = k.s(); sl_lo, sl_hi = k.s(), k.s(); kv_base = k.s(2); base_s = k.s(2)
    j_byte = k.s(); j_v = k.v(); slot_v = k.v()
    dot, t, m_new, alpha, p_val = k.v(), k.v(), k.v(), k.v(), k.v()

    lp, lp_next, lp_end = k.label("lp"), k.label("lpn"), k.label("lpe")
    l_cmp, l_go = k.label("is_cmp"), k.label("do_ld")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, n_idx_s); k.br("scc1", lp_end)
    k.i("s_lshl_b32", j_byte, j_s, 2); k.i("v_mov_b32", j_v, j_byte)
    k.gload(32, slot_v, j_v, idx_base, 0); k.need(slot_v)
    k.i("v_readfirstlane_b32", slot_s, slot_v)
    k.i("s_cmp_lt_i32", slot_s, 0); k.br("scc1", lp_next)

    k.i("s_cmp_ge_u32", slot_s, A["win"]); k.br("scc1", l_cmp)
    k.i("s_lshl_b32", sl_lo, slot_s, 11); k.i("s_lshr_b32", sl_hi, slot_s, 21)
    k.i("s_add_u32", kv_base[0], A["win_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["win_kv"][1], sl_hi)
    for u in range(4): k.gload(128, kv[u], voff, kv_base, u * 512)
    k.need(*kv)
    k.br("", l_go)
    k.place(l_cmp)
    k.i("s_sub_u32", slot_s, slot_s, A["win"])
    k.i("s_mul_i32", sl_lo, slot_s, 288); k.i("s_mul_hi_u32", sl_hi, slot_s, 288)
    k.i("s_add_u32", kv_base[0], A["comp_kv"][0], sl_lo); k.i("s_addc_u32", kv_base[1], A["comp_kv"][1], sl_hi)
    for u in range(4):
        k.gload(32, fp4_pk, voff_fp4, kv_base, u * 64)
        k.gload(8, fp4_sc, sc_off_fp4, kv_base, 256 + u * 8)
        k.need(fp4_pk, fp4_sc)
        # E4M3FN byte fp4_sc -> f32 scale
        k.i("v_add_nc_u32", fp4_scn, 0x3C0, fp4_sc); k.i("v_lshlrev_b32", fp4_scn, 20, fp4_scn)
        k.i("v_cvt_f32_u32", fp4_scs, fp4_sc); k.i("v_mul_f32", fp4_scs, fp4_scs, fbits(2.0 ** -9))
        k.i("v_cmp_ge_u32", "vcc_lo", fp4_sc, 8)
        k.i("v_cndmask_b32", fp4_sc, fp4_scs, fp4_scn, "vcc_lo")
        # Extract 4 E2M1 nibbles -> LUT -> multiply by E4M3 scale!
        k.i("v_lshrrev_b32", fp4_pk, sh16_fp4, fp4_pk)
        for _ni in range(4):
            if _ni == 0:
                k.i("v_and_b32", fp4_nib, 15, fp4_pk)
            else:
                k.i("v_bfe_u32", fp4_nib, fp4_pk, _ni * 4, 4)
            k.i("v_lshlrev_b32", fp4_nib, 2, fp4_nib)
            k.dload(32, kv[u][_ni], fp4_nib, lds_lut)
        k.need(kv[u])
        for _ni in range(4):
            k.i("v_mul_f32", kv[u][_ni], kv[u][_ni], fp4_sc)
    k.place(l_go)

    k.i("v_mul_f32", dot, qv[0][0], kv[0][0])
    for u in range(4):
        for j in range(4):
            if u == 0 and j == 0: continue
            k.i("v_fma_f32", dot, qv[u][j], kv[u][j], dot)
    k.wave_sum(dot, t, sel)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])

    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, dot, m_new);   k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val)
    for u in range(4):
        for j in range(4):
            k.i("v_mul_f32", ov[u][j], ov[u][j], alpha)
            k.i("v_fma_f32", ov[u][j], p_val, kv[u][j], ov[u][j])
    k.i("v_mov_b32", m_val, m_new)

    k.place(lp_next); k.i("s_add_u32", j_s, j_s, NW); k.br("", lp)
    k.place(lp_end)

    l_ml = k.label("st_ml")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ml)
    ml_off = k.v(); k.i("v_lshlrev_b32", ml_off, 3, wave)
    k.dstore(32, ml_off, m_val, lds_ml); k.dstore(32, ml_off, l_val, lds_ml + 4)
    k.place(l_ml); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ms = [k.v() for _ in range(NW)]; ls = [k.v() for _ in range(NW)]
    for w in range(NW):
        k.dload(32, ms[w], z0, lds_ml + w * 8); k.dload(32, ls[w], z0, lds_ml + w * 8 + 4)
    sink_off = k.s(); sink_s = k.s()
    k.i("s_lshl_b32", sink_off, k.wgx, 2); k.sload(32, sink_s, A["sink"], sink_off)
    k.need(*ms, *ls, sink_s)

    m_tot = k.v(); k.i("v_mov_b32", m_tot, sink_s)
    for w in range(NW): k.i("v_max_f32", m_tot, m_tot, ms[w])
    l_tot = k.v()
    k.i("v_sub_f32", l_tot, sink_s, m_tot); k.i("v_mul_f32", l_tot, fbits(LOG2E), l_tot); k.i("v_exp_f32", l_tot, l_tot)
    for w in range(NW):
        k.i("v_sub_f32", t, ms[w], m_tot); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", t, t)
        k.i("v_fma_f32", l_tot, ls[w], t, l_tot)
    k.i("v_rcp_f32", l_tot, l_tot)

    sc_w = k.v()
    k.i("v_sub_f32", sc_w, m_val, m_tot); k.i("v_mul_f32", sc_w, fbits(LOG2E), sc_w); k.i("v_exp_f32", sc_w, sc_w)
    k.i("v_mul_f32", sc_w, sc_w, l_tot)
    wo = k.v(); k.i("v_lshlrev_b32", wo, 11, wave); k.i("v_add_nc_u32", wo, wo, voff)
    for u in range(4):
        for j in range(4): k.i("v_mul_f32", ov[u][j], ov[u][j], sc_w)
        k.dstore(128, wo, ov[u], lds_o + u * 512)
    k.barrier()

    to = k.v(); k.i("v_lshlrev_b32", to, 3, k.tid)
    acc2 = k.v(2, align=2); tmp2 = k.v(2, align=2)
    k.dload(64, acc2, to, lds_o); k.need(acc2)
    for w in range(1, NW):
        k.dload(64, tmp2, to, lds_o + w * 2048); k.need(tmp2)
        k.i("v_add_f32", acc2[0], acc2[0], tmp2[0]); k.i("v_add_f32", acc2[1], acc2[1], tmp2[1])
    k.gstore(64, to, acc2, out_base, 0)
    k.end()


def k_reduce_tok_bf16():
    """Fused K-token MoE reduce + RNE BF16 pack in ONE single dispatch (kills 760 k_add_scaled + 40 f32_to_bf16!):
    For token t = wgy: out_bf[t, i] = bf16_rne(sub[t, i] + sum_{j=0..cnt[t]-1} eo[tok_map[t*8 + j], i]).
    Grid=(ceil(dim/512), K, 1), Block=(256, 1, 1)."""
    k = Kernel("k_reduce_tok_bf16",
               [("sub", "p"), ("eo", "p"), ("tok_map", "p"), ("tok_cnt", "p"), ("out_bf", "p"), ("dim", "u")],
               threads=256, wgid=2, doc="Fused K-token MoE reduce + BF16 pack")
    A = k.arg
    done = k.label("done")
    base = k.s(); i2 = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", i2, base, k.tid)
    half_d = k.s(); k.i("s_lshr_b32", half_d, A["dim"], 1)
    k.i("v_cmp_lt_u32", "vcc_lo", i2, half_d); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    # sub_b = sub + wgy * dim * 4; out_b = out_bf + wgy * dim * 2
    t_off4 = k.s(); k.i("s_mul_i32", t_off4, k.wgy, A["dim"]); k.i("s_lshl_b32", t_off4, t_off4, 2)
    t_off2 = k.s(); k.i("s_lshr_b32", t_off2, t_off4, 1)
    sub_b, out_b = k.s(2), k.s(2)
    k.add64(sub_b, A["sub"], t_off4); k.add64(out_b, A["out_bf"], t_off2)

    off = k.v(); k.i("v_lshlrev_b32", off, 3, i2)
    acc = k.v(2, align=2); k.gload(64, acc, off, sub_b, 0)

    # Vector-load cnt = tok_cnt[wgy]
    ci_v = k.v(); cnt_v = k.v(); cnt_s = k.s()
    k.i("v_lshlrev_b32", ci_v, 2, k.wgy); k.gload(32, cnt_v, ci_v, A["tok_cnt"], 0); k.need(acc, cnt_v)
    k.i("v_readfirstlane_b32", cnt_s, cnt_v)

    l_pack = k.label("do_pack")
    k.i("s_cmp_eq_u32", cnt_s, 0); k.br("scc1", l_pack)

    # Loop j = 0 .. cnt_s - 1 reading slot = tok_map[wgy * 8 + j]
    m_off = k.s(); k.i("s_lshl_b32", m_off, k.wgy, 5) # wgy * 8 * 4
    map_b = k.s(2); k.add64(map_b, A["tok_map"], m_off)
    j_s = k.s(); k.i("s_mov_b32", j_s, 0)
    j_v, sl_v = k.v(), k.v(); sl_s = k.s(); eo_off = k.s(); eo_b = k.s(2)
    sv = k.v(2, align=2)
    lp = k.label("rlp")
    k.place(lp)
    k.i("v_lshlrev_b32", j_v, 2, j_s); k.gload(32, sl_v, j_v, map_b, 0); k.need(sl_v)
    k.i("v_readfirstlane_b32", sl_s, sl_v)
    k.i("s_mul_i32", eo_off, sl_s, A["dim"]); k.i("s_lshl_b32", eo_off, eo_off, 2)
    k.add64(eo_b, A["eo"], eo_off)
    k.gload(64, sv, off, eo_b, 0); k.need(sv)
    k.i("v_add_f32", acc[0], acc[0], sv[0]); k.i("v_add_f32", acc[1], acc[1], sv[1])
    k.i("s_add_u32", j_s, j_s, 1); k.i("s_cmp_lt_u32", j_s, cnt_s); k.br("scc1", lp)

    k.place(l_pack)
    t0, t1 = k.v(), k.v()
    k.i("v_lshrrev_b32", t0, 16, acc[0]); k.i("v_and_b32", t0, 1, t0); k.i("v_add_nc_u32", t0, 0x7fff, t0)
    k.i("v_add_nc_u32", acc[0], acc[0], t0); k.i("v_lshrrev_b32", acc[0], 16, acc[0])
    k.i("v_lshrrev_b32", t1, 16, acc[1]); k.i("v_and_b32", t1, 1, t1); k.i("v_add_nc_u32", t1, 0x7fff, t1)
    k.i("v_add_nc_u32", acc[1], acc[1], t1); k.i("v_and_b32", acc[1], 0xffff0000, acc[1])
    k.i("v_or_b32", acc[0], acc[0], acc[1])
    boff = k.v(); k.i("v_lshlrev_b32", boff, 2, i2)
    k.gstore(32, boff, acc[0], out_b, 0)
    k.place(done); k.end()


def k_hc_batch_post_bf16():
    """Fused K-token BF16 add + HC post expand (kills 80 k_bf16_add_f32 + 80 barriers in verify.py!).
    Grid=(ceil(dim/512), K, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_hc_batch_post_bf16",
        [("a_bf", "p"), ("b_bf", "p"), ("h_in", "p"), ("post", "p"), ("comb", "p"), ("h_out", "p"), ("dim", "u")],
        threads=256, wgid=2, doc="Fused K-token BF16 add + HC post",
    )
    A = k.arg
    done = k.label("done")
    base = k.s(); i2 = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", i2, base, k.tid)
    half_d = k.s(); k.i("s_lshr_b32", half_d, A["dim"], 1)
    k.i("v_cmp_lt_u32", "vcc_lo", i2, half_d); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    # Token offsets for wgy
    t_bf = k.s(); k.i("s_mul_i32", t_bf, k.wgy, A["dim"]); k.i("s_lshl_b32", t_bf, t_bf, 1)
    t_h  = k.s(); k.i("s_lshl_b32", t_h, t_bf, 3) # wgy * 4 * dim * 4 = t_bf * 8
    t_p  = k.s(); k.i("s_lshl_b32", t_p, k.wgy, 4) # wgy * 16
    t_c  = k.s(); k.i("s_lshl_b32", t_c, k.wgy, 6) # wgy * 64
    ab, bb, pb, cb = k.s(2), k.s(2), k.s(2), k.s(2)
    k.add64(ab, A["a_bf"], t_bf); k.add64(bb, A["b_bf"], t_bf)
    k.add64(pb, A["post"], t_p);  k.add64(cb, A["comb"], t_c)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ps = k.v(4, align=4); cm = [k.v(4, align=4) for _ in range(4)]
    k.gload(128, ps, z0, pb, 0)
    for r in range(4): k.gload(128, cm[r], z0, cb, r * 16)

    boff = k.v(); k.i("v_lshlrev_b32", boff, 2, i2)
    foff = k.v(); k.i("v_lshlrev_b32", foff, 3, i2)
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    hi0, ho0 = k.s(2), k.s(2); k.add64(hi0, A["h_in"], t_h); k.add64(ho0, A["h_out"], t_h)
    hi_b = [hi0]; ho_b = [ho0]
    for _ in range(3):
        b1, b2 = k.s(2), k.s(2); k.add64(b1, hi_b[-1], stride); k.add64(b2, ho_b[-1], stride)
        hi_b.append(b1); ho_b.append(b2)

    av, bv = k.v(), k.v()
    k.gload(32, av, boff, ab, 0); k.gload(32, bv, boff, bb, 0)
    rv = [k.v(2, align=2) for _ in range(4)]
    for r in range(4): k.gload(64, rv[r], foff, hi_b[r], 0)
    k.need(av, bv, *rv, ps, *cm)

    s0, s1, t0, t1 = k.v(), k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", s0, 16, av); k.i("v_lshlrev_b32", t0, 16, bv); k.i("v_add_f32", s0, s0, t0)
    k.i("v_and_b32", s1, 0xffff0000, av); k.i("v_and_b32", t1, 0xffff0000, bv); k.i("v_add_f32", s1, s1, t1)

    out2 = k.v(2, align=2)
    for j in range(4):
        k.i("v_mul_f32", out2[0], s0, ps[j]); k.i("v_mul_f32", out2[1], s1, ps[j])
        for r in range(4):
            k.i("v_fma_f32", out2[0], rv[r][0], cm[r][j], out2[0])
            k.i("v_fma_f32", out2[1], rv[r][1], cm[r][j], out2[1])
        k.gstore(64, foff, out2, ho_b[j], 0)
    k.place(done); k.end()


def k_hc_mean():
    """Compute mean over hc=4 copies: out[t, i] = 0.25 * sum_{c=0..3} h[t, c, i]. Grid=(ceil(dim/256), K, 1), Block=(256, 1, 1)."""
    k = Kernel("k_hc_mean", [("h", "p"), ("out", "p"), ("dim", "u")], threads=256, wgid=2, doc="Mean over 4 HC copies")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    stride = k.s(); k.i("s_lshl_b32", stride, A["dim"], 2)
    to_s = k.s(); k.i("s_mul_i32", to_s, k.wgy, stride)
    th_s = k.s(); k.i("s_lshl_b32", th_s, to_s, 2)
    hb0, ob = k.s(2), k.s(2); k.add64(hb0, A["h"], th_s); k.add64(ob, A["out"], to_s)
    hb = [hb0]
    for _ in range(3): nb = k.s(2); k.add64(nb, hb[-1], stride); hb.append(nb)
    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = [k.v() for _ in range(4)]
    for c in range(4): k.gload(32, v[c], off, hb[c], 0)
    k.need(*v)
    k.i("v_add_f32", v[0], v[0], v[1]); k.i("v_add_f32", v[2], v[2], v[3]); k.i("v_add_f32", v[0], v[0], v[2])
    k.i("v_mul_f32", v[0], fbits(0.25), v[0])
    k.gstore(32, off, v[0], ob, 0)
    k.place(done); k.end()
