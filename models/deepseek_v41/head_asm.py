"""Exact 6-bit Cauchy-Schwarz screened lm_head + 4-bit DSpark draft head (pure gfx1151 ASM).

Kernels:
  - k_quant_head_i6   : GPU BF16 -> 6-bit packed (16 weights / 12 bytes) + sc + Cauchy-Schwarz bound bd (~4 ms!)
  - k_head_i6_s1_t1..6: Stage 1 exact 6-bit dot product for 1..6 tokens (~1.13 ms @ 235 GB/s, reads 265 MB once!)
  - k_head_thr        : computes ||x|| * 1.0001 and T = max_r(ap - bd * ||x||) - delta for K=1..6 tokens (~20 us!)
  - k_head_i6_s2      : Stage 2 exact BF16 dot product ONLY on surviving ~0.35% rows (100% bit-identical to k_bf16_gemv_u4!)
  - k_quant_head_i4   : GPU BF16 -> 4-bit packed (32 weights / 16 bytes) + sc4 (~3.8 ms!)
  - k_head_i4_t5      : 4-bit DSpark draft head for B=5 tokens (~0.75 ms @ 235 GB/s, 177 MB!)
"""
from asm import Kernel, fbits


def k_quant_head_i6():
    """Quantize BF16 [rows, k] -> 6-bit packed [rows, k*3/4], sc[rows], bd[rows].
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). k must be multiple of 512 (e.g. 5120)."""
    k = Kernel(
        "k_quant_head_i6",
        [("w", "p"), ("q", "p"), ("sc", "p"), ("bd", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc="GPU BF16->i6 quantizer + Cauchy-Schwarz bound",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    # Row bases: w_base = w + row * k * 2; q_base = q + row * (k * 3 / 4)
    r_lo, r_hi, k2, kq = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["k"], 1)
    k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    t_s = k.s()
    k.i("s_lshr_b32", kq, A["k"], 2); k.i("s_lshr_b32", t_s, A["k"], 1); k.i("s_add_u32", kq, kq, t_s)
    k.i("s_mul_i32", r_lo, row, kq); k.i("s_mul_hi_u32", r_hi, row, kq)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    # Pass 1: sum of squares (8 bf16 = 16 bytes per lane per step -> 256 cols/step)
    ss = k.v(); k.i("v_mov_b32", ss, 0.0)
    col = k.v(); k.i("v_lshlrev_b32", col, 3, lane)
    wv0 = k.v(4, align=4); wv1 = k.v(4, align=4)
    woff, lo, hi = k.v(), k.v(), k.v()
    lp1, lp1e = k.label("p1"), k.label("p1e")
    k.place(lp1)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp1e)
    k.i("v_lshlrev_b32", woff, 1, col)
    k.gload(128, wv0, woff, w_base, 0); k.need(wv0)
    for j in range(4):
        k.i("v_lshlrev_b32", lo, 16, wv0[j]); k.i("v_and_b32", hi, 0xffff0000, wv0[j])
        k.i("v_fma_f32", ss, lo, lo, ss); k.i("v_fma_f32", ss, hi, hi, ss)
    k.i("v_add_nc_u32", col, 256, col)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp1)
    k.place(lp1e); k.i("s_mov_b32", "exec_lo", -1)

    sel = k.permsel()
    k.wave_sum(ss, lo, sel)
    wn = k.v(); k.i("v_sqrt_f32", wn, ss)
    fk = k.v(); k.i("v_cvt_f32_u32", fk, A["k"]); k.i("v_rcp_f32", fk, fk)
    step = k.v(); k.i("v_mul_f32", step, ss, fk); k.i("v_sqrt_f32", step, step)
    k.i("v_mul_f32", step, fbits(0.104), step)
    k.i("v_max_f32", step, fbits(1e-12), step)
    inv_st = k.v(); k.i("v_rcp_f32", inv_st, step)

    # Pass 2: 16 weights/lane -> 32 bytes BF16 (2x b128) -> 12 bytes i6 (b96), 512 cols/step
    se = k.v(); k.i("v_mov_b32", se, 0.0)
    k.i("v_lshlrev_b32", col, 4, lane)
    qoff = k.v(); k.i("v_mul_lo_u32", qoff, lane, 12)
    p3 = k.v(3)
    qf = k.v(); qi = k.v(); diff = k.v()
    lp2, lp2e = k.label("p2"), k.label("p2e")
    k.place(lp2)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp2e)
    k.i("v_lshlrev_b32", woff, 1, col)
    k.gload(128, wv0, woff, w_base, 0); k.gload(128, wv1, woff, w_base, 16); k.need(wv0, wv1)
    k.i("v_mov_b32", p3[0], 0); k.i("v_mov_b32", p3[1], 0); k.i("v_mov_b32", p3[2], 0)

    # Pack 16 weights sequentially into p3[0..2]
    # Bit offsets: i -> bit b = i*6 in 96-bit word
    for idx in range(16):
        reg = wv0[idx // 2] if idx < 8 else wv1[(idx - 8) // 2]
        if idx % 2 == 0:
            k.i("v_lshlrev_b32", lo, 16, reg)
        else:
            k.i("v_and_b32", lo, 0xffff0000, reg)
        k.i("v_mul_f32", qf, lo, inv_st)
        k.i("v_rndne_f32", qf, qf)
        k.i("v_max_f32", qf, fbits(-32.0), qf)
        k.i("v_min_f32", qf, fbits(31.0), qf)
        # Residual error: (w - qf * step)^2
        k.i("v_mul_f32", diff, qf, step); k.i("v_sub_f32", diff, lo, diff)
        k.i("v_fma_f32", se, diff, diff, se)
        k.i("v_cvt_i32_f32", qi, qf)
        k.i("v_and_b32", qi, 63, qi)
        b = idx * 6
        dw = b // 32; sh = b % 32
        if sh == 0:
            k.i("v_or_b32", p3[dw], p3[dw], qi)
        else:
            k.i("v_lshlrev_b32", hi, sh, qi)
            k.i("v_or_b32", p3[dw], p3[dw], hi)
        if sh + 6 > 32:
            k.i("v_lshrrev_b32", hi, 32 - sh, qi)
            k.i("v_or_b32", p3[dw + 1], p3[dw + 1], hi)

    k.gstore(96, qoff, p3, q_base, 0)
    k.i("v_add_nc_u32", col, 512, col)
    k.i("v_add_nc_u32", qoff, 384, qoff)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp2)
    k.place(lp2e); k.i("s_mov_b32", "exec_lo", -1)

    k.wave_sum(se, lo, sel)
    k.i("v_sqrt_f32", se, se)
    k.i("v_fma_f32", se, fbits(5e-4), wn, se)
    k.i("v_mul_f32", se, fbits(1.002), se)

    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    k.gstore(32, woff, step, A["sc"], 0)
    k.gstore(32, woff, se, A["bd"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def _emit_head_i6_s1(NT):
    """Stage 1 exact 6-bit dot product for NT tokens (NT=1..6), pipelined + RPW=2 for NT>=3 (cuts L0 x traffic 2x!).
    Grid=(ceil(rows/(4*RPW)), 1, 1), Block=(128, 1, 1). k must be multiple of 1024."""
    RPW = 2 if NT >= 3 else 1
    k = Kernel(
        f"k_head_i6_s1_t{NT}",
        [("q", "p"), ("sc", "p"), ("x", "p"), ("ap", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc=f"6-bit head stage 1 (NT={NT}, RPW={RPW}, slc)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row0 = k.s()
    if RPW == 1:
        k.i("s_lshl_b32", row0, k.wgx, 2); k.i("s_add_u32", row0, row0, wid)
    else:
        k.i("s_lshl_b32", row0, k.wgx, 3); t_w = k.s(); k.i("s_lshl_b32", t_w, wid, 1); k.i("s_add_u32", row0, row0, t_w)
    k.i("s_cmp_ge_u32", row0, A["rows"]); k.br("scc1", done)

    r_lo, r_hi, kq, t_s = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshr_b32", kq, A["k"], 2); k.i("s_lshr_b32", t_s, A["k"], 1); k.i("s_add_u32", kq, kq, t_s)
    rmax = k.s(); k.i("s_sub_u32", rmax, A["rows"], 1)
    q_bases = []
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri); k.i("s_min_u32", rc, rc, rmax)
        k.i("s_mul_i32", r_lo, rc, kq); k.i("s_mul_hi_u32", r_hi, rc, kq)
        qb = k.s(2); k.i("s_add_u32", qb[0], A["q"][0], r_lo); k.i("s_addc_u32", qb[1], A["q"][1], r_hi)
        q_bases.append(qb); k.free(rc)

    k4 = k.s(); k.i("s_lshl_b32", k4, A["k"], 2)
    xb = [A["x"]]
    for t in range(1, NT):
        nb = k.s(2); k.add64(nb, xb[-1], k4); xb.append(nb)

    acc = [[k.v() for _ in range(NT)] for _ in range(RPW)]
    for ri in range(RPW):
        for t in range(NT): k.i("v_mov_b32", acc[ri][t], 0.0)

    wbuf = [[k.v(3) for _ in range(RPW)] for _ in range(2)]
    wf = [[k.v() for _ in range(16)] for _ in range(RPW)]
    xbuf = [[k.v(4, align=4) for _ in range(4)] for _ in range(2 if NT > 1 else 1)]
    qoff = k.v(); k.i("v_mul_lo_u32", qoff, lane, 12)
    xoff = k.v(); k.i("v_lshlrev_b32", xoff, 6, lane)
    tmp = k.v()

    def dot_chunk(wregs):
        for c in range(4):
            k.gload(128, xbuf[0][c], xoff, xb[0], c * 16)
        k.need(*wregs)
        for ri in range(RPW):
            wreg = wregs[ri]
            for idx in range(16):
                b = idx * 6; dw = b // 32; sh = b % 32
                if sh + 6 <= 32:
                    k.i("v_bfe_i32", wf[ri][idx], wreg[dw], sh, 6)
                else:
                    k.i("v_alignbit_b32", tmp, wreg[dw + 1], wreg[dw], sh)
                    k.i("v_bfe_i32", wf[ri][idx], tmp, 0, 6)
                k.i("v_cvt_f32_i32", wf[ri][idx], wf[ri][idx])
        for t in range(NT):
            cur = xbuf[t & 1] if NT > 1 else xbuf[0]
            if t + 1 < NT:
                nxt = xbuf[(t + 1) & 1]
                for c in range(4):
                    k.gload(128, nxt[c], xoff, xb[t + 1], c * 16)
            k.need(*cur)
            for ri in range(RPW):
                for c in range(4):
                    for j in range(4):
                        k.i("v_fma_f32", acc[ri][t], wf[ri][c * 4 + j], cur[c][j], acc[ri][t])

    n_pairs = k.s(); k.i("s_lshr_b32", n_pairs, A["k"], 10)
    l_nok = k.label("hnok")
    k.i("s_cmp_eq_u32", n_pairs, 0); k.br("scc1", l_nok)
    for ri in range(RPW):
        k.gload(96, wbuf[0][ri], qoff, q_bases[ri], 0, mod="slc")
    k.i("v_add_nc_u32", qoff, 384, qoff)

    k.i("s_sub_u32", n_pairs, n_pairs, 1)
    l_tail = k.label("htail")
    k.i("s_cmp_eq_u32", n_pairs, 0); k.br("scc1", l_tail)
    with k.loop(n_pairs):
        for ri in range(RPW): k.gload(96, wbuf[1][ri], qoff, q_bases[ri], 0, mod="slc")
        k.i("v_add_nc_u32", qoff, 384, qoff)
        dot_chunk(wbuf[0])
        k.i("v_add_nc_u32", xoff, 2048, xoff)
        for ri in range(RPW): k.gload(96, wbuf[0][ri], qoff, q_bases[ri], 0, mod="slc")
        k.i("v_add_nc_u32", qoff, 384, qoff)
        dot_chunk(wbuf[1])
        k.i("v_add_nc_u32", xoff, 2048, xoff)
    k.place(l_tail)

    for ri in range(RPW): k.gload(96, wbuf[1][ri], qoff, q_bases[ri], 0, mod="slc")
    dot_chunk(wbuf[0])
    k.i("v_add_nc_u32", xoff, 2048, xoff)
    dot_chunk(wbuf[1])
    k.place(l_nok)

    sel = k.permsel()
    for ri in range(RPW):
        for t in range(NT): k.wave_sum(acc[ri][t], tmp, sel)
    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    r4 = k.s(); k.i("s_lshl_b32", r4, A["rows"], 2)
    scv = k.v()
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri)
        lsk = k.label(f"rsk{ri}")
        k.i("s_cmp_ge_u32", rc, A["rows"]); k.br("scc1", lsk)
        k.i("s_lshl_b32", r_lo, rc, 2); k.i("v_mov_b32", qoff, r_lo)
        k.gload(32, scv, qoff, A["sc"], 0); k.need(scv)
        yb = A["ap"]
        for t in range(NT):
            if t > 0: nb = k.s(2); k.add64(nb, yb, r4); yb = nb
            k.i("v_mul_f32", acc[ri][t], acc[ri][t], scv)
            k.gstore(32, qoff, acc[ri][t], yb, 0)
        k.place(lsk); k.free(rc)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_head_thr():
    """Compute exact Cauchy-Schwarz screening threshold per token for K=1..6.
    Grid=(K, 1, 1), Block=(256, 1, 1).
    Writes thr[t, 0] = max_r(ap[t, r] - bd[r]*xn) - delta, thr[t, 1] = xn = ||x[t]||*1.0001."""
    k = Kernel(
        "k_head_thr",
        [("ap", "p"), ("bd", "p"), ("x", "p"), ("thr", "p"), ("rows", "u"), ("k", "u"), ("delta_bits", "u")],
        threads=256, wgid=1, doc="Cauchy-Schwarz head threshold (||x|| + max lower bound)",
    )
    A = k.arg
    lds = k.lds(32, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    sel = k.permsel()

    # Token offset: x_base = x + wgx * k * 4; ap_base = ap + wgx * rows * 4
    off_s = k.s()
    k.i("s_mul_i32", off_s, k.wgx, A["k"]); k.i("s_lshl_b32", off_s, off_s, 2)
    x_base = k.s(2); k.add64(x_base, A["x"], off_s)
    k.i("s_mul_i32", off_s, k.wgx, A["rows"]); k.i("s_lshl_b32", off_s, off_s, 2)
    ap_base = k.s(2); k.add64(ap_base, A["ap"], off_s)

    # 1. ||x||_2 * 1.0001
    ss = k.v(); k.i("v_mov_b32", ss, 0.0)
    idx = k.v(); k.i("v_lshlrev_b32", idx, 2, k.tid)
    v4 = k.v(4, align=4); off = k.v()
    l1, l1e = k.label("x1"), k.label("x1e")
    k.place(l1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l1e)
    k.i("v_lshlrev_b32", off, 2, idx)
    k.gload(128, v4, off, x_base, 0); k.need(v4)
    for j in range(4): k.i("v_fma_f32", ss, v4[j], v4[j], ss)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l1)
    k.place(l1e); k.i("s_mov_b32", "exec_lo", -1)

    t = k.v(); k.wave_sum(ss, t, sel)
    ls1 = k.label("ls1")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls1)
    k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, ss, lds)
    k.place(ls1); k.i("s_mov_b32", "exec_lo", -1); k.barrier()
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    s4a, s4b = k.v(4, align=4), k.v(4, align=4)
    k.dload(128, s4a, z0, lds); k.dload(128, s4b, z0, lds + 16); k.need(s4a, s4b)
    k.i("v_add_f32", ss, s4a[0], s4a[1]); k.i("v_add_f32", t, s4a[2], s4a[3]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[0], s4b[1]); k.i("v_add_f32", ss, ss, t)
    k.i("v_add_f32", t, s4b[2], s4b[3]); k.i("v_add_f32", ss, ss, t)
    xn = k.v(); k.i("v_sqrt_f32", xn, ss); k.i("v_mul_f32", xn, fbits(1.0001), xn)
    neg_xn = k.v(); k.i("v_xor_b32", neg_xn, 0x80000000, xn)

    # 2. T = max_r (ap[t, r] - bd[r] * xn)
    best = k.v(); k.i("v_mov_b32", best, fbits(-1e30))
    k.i("v_mov_b32", idx, k.tid)
    apv, bdv = k.v(), k.v()
    l2, l2e = k.label("m2"), k.label("m2e")
    k.place(l2)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["rows"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l2e)
    k.i("v_lshlrev_b32", off, 2, idx)
    k.gload(32, apv, off, ap_base, 0); k.gload(32, bdv, off, A["bd"], 0); k.need(apv, bdv)
    k.i("v_fma_f32", t, bdv, neg_xn, apv)
    k.i("v_max_f32", best, best, t)
    k.i("v_add_nc_u32", idx, 256, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l2)
    k.place(l2e); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_permlanex16_b32", t, best, sel[0], sel[1]); k.i("v_max_f32", best, best, t)
    for xm in (8, 4, 2, 1):
        k.i("v_mov_b32_dpp", t, best, mod=f"row_xmask:{xm} row_mask:0xf bank_mask:0xf")
        k.i("v_max_f32", best, best, t)
    ls2 = k.label("ls2")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls2)
    k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, best, lds)
    k.place(ls2); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    ls3 = k.label("ls3")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls3)
    k.dload(128, s4a, z0, lds); k.dload(128, s4b, z0, lds + 16); k.need(s4a, s4b)
    k.i("v_max_f32", best, s4a[0], s4a[1]); k.i("v_max_f32", t, s4a[2], s4a[3]); k.i("v_max_f32", best, best, t)
    k.i("v_max_f32", t, s4b[0], s4b[1]); k.i("v_max_f32", best, best, t)
    k.i("v_max_f32", t, s4b[2], s4b[3]); k.i("v_max_f32", best, best, t)
    k.i("v_sub_f32", best, best, A["delta_bits"])
    k.i("s_lshl_b32", off_s, k.wgx, 3); k.i("v_mov_b32", off, off_s)
    k.gstore(32, off, best, A["thr"], 0)
    k.gstore(32, off, xn, A["thr"], 4)
    k.place(ls3); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_head_i6_s2():
    """Stage 2 exact BF16 dot product ONLY on rows with ap[t, r] + bd[r]*xn >= T (100% bit-identical to k_bf16_gemv_u4!).
    Grid=(ceil(rows/4), K, 1), Block=(128, 1, 1). Non-candidates get -1e30 in ~3 cycles!"""
    UNROLL = 4
    k = Kernel(
        "k_head_i6_s2",
        [("w", "p"), ("x", "p"), ("ap", "p"), ("bd", "p"), ("thr", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=2, doc="Exact BF16 stage 2 on Cauchy-Schwarz survivors (0.35% rows)",
    )
    A = k.arg
    done = k.label("done")
    exact_lbl = k.label("exact")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    # Token-indexed bases: y_base = y + wgy*rows*4, ap_base = ap + wgy*rows*4, thr_base = thr + wgy*8
    t_off = k.s()
    k.i("s_mul_i32", t_off, k.wgy, A["rows"]); k.i("s_lshl_b32", t_off, t_off, 2)
    y_base = k.s(2); k.add64(y_base, A["y"], t_off)
    ap_base = k.s(2); k.add64(ap_base, A["ap"], t_off)

    r4 = k.s(); k.i("s_lshl_b32", r4, row, 2)
    t8 = k.s(); k.i("s_lshl_b32", t8, k.wgy, 3)

    # Scalar loads for ap[t, row], bd[row], thr[t, 0..1] (uniform across the entire wave!)
    s_ap = k.s(); s_bd = k.s(); s_thr = k.s(2)
    k.i("s_load_b32", s_ap, ap_base, r4)
    k.i("s_load_b32", s_bd, A["bd"], r4)
    k.i("s_load_b64", s_thr, A["thr"], t8)
    k.i("s_waitcnt", "lgkmcnt(0)")

    # Check ap + bd * xn < T (in VGPR; uniform across all 32 lanes!)
    v_hi = k.v(); v_T = k.v(); v_xn = k.v()
    k.i("v_mov_b32", v_xn, s_thr[1]); k.i("v_mov_b32", v_T, s_thr[0])
    k.i("v_fma_f32", v_hi, s_bd, v_xn, s_ap)
    k.i("v_cmp_lt_f32", "vcc_lo", v_hi, v_T)
    s_chk = k.s(); k.i("s_and_b32", s_chk, "vcc_lo", 1)
    k.i("s_cmp_eq_u32", s_chk, 0); k.br("scc1", exact_lbl)

    # Pruned (~99.65% of rows!): lane 0 writes -1e30 to y[t, row] and exits immediately!
    l_pr = k.label("pr")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pr)
    v_ro = k.v(); k.i("v_mov_b32", v_ro, r4)
    v_neg = k.v(); k.i("v_mov_b32", v_neg, fbits(-1e30))
    k.gstore(32, v_ro, v_neg, y_base, 0)
    k.place(l_pr); k.i("s_mov_b32", "exec_lo", -1); k.br("", done)

    # Surviving row (~0.35%!): EXACT k_bf16_gemv_u4 dot product!
    k.place(exact_lbl)
    k.i("s_mul_i32", t_off, k.wgy, A["k"]); k.i("s_lshl_b32", t_off, t_off, 2)
    x_base = k.s(2); k.add64(x_base, A["x"], t_off)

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
        k.gload(128, x0[u], xoff, x_base, u * 1024)
        k.gload(128, x1[u], xoff, x_base, u * 1024 + 16)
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
    k.gload(128, x0[0], xoff, x_base, 0); k.gload(128, x1[0], xoff, x_base, 16)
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
    k.i("v_mov_b32", woff, r4)
    k.gstore(32, woff, acc, y_base, 0)
    k.place(l_st); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_quant_head_i4():
    """Quantize BF16 [rows, k] -> 4-bit packed [rows, k/2] + sc4[rows] on GPU in ~3.8 ms (for DSpark draft head!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). k multiple of 1024."""
    k = Kernel(
        "k_quant_head_i4",
        [("w", "p"), ("q", "p"), ("sc", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc="GPU BF16->i4 quantizer for DSpark draft head",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    r_lo, r_hi, k2, kh = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["k"], 1); k.i("s_lshr_b32", kh, A["k"], 1)
    k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    k.i("s_mul_i32", r_lo, row, kh); k.i("s_mul_hi_u32", r_hi, row, kh)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    ss = k.v(); k.i("v_mov_b32", ss, 0.0)
    col = k.v(); k.i("v_lshlrev_b32", col, 3, lane)
    wv = k.v(4, align=4); woff, lo, hi = k.v(), k.v(), k.v()
    lp1, lp1e = k.label("p1"), k.label("p1e")
    k.place(lp1)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp1e)
    k.i("v_lshlrev_b32", woff, 1, col)
    k.gload(128, wv, woff, w_base, 0); k.need(wv)
    for j in range(4):
        k.i("v_lshlrev_b32", lo, 16, wv[j]); k.i("v_and_b32", hi, 0xffff0000, wv[j])
        k.i("v_fma_f32", ss, lo, lo, ss); k.i("v_fma_f32", ss, hi, hi, ss)
    k.i("v_add_nc_u32", col, 256, col)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp1)
    k.place(lp1e); k.i("s_mov_b32", "exec_lo", -1)

    k.wave_sum(ss, lo, k.permsel())
    fk = k.v(); k.i("v_cvt_f32_u32", fk, A["k"]); k.i("v_rcp_f32", fk, fk)
    step = k.v(); k.i("v_mul_f32", step, ss, fk); k.i("v_sqrt_f32", step, step)
    k.i("v_mul_f32", step, fbits(0.335), step); k.i("v_max_f32", step, fbits(1e-12), step)
    inv_st = k.v(); k.i("v_rcp_f32", inv_st, step)

    # Pass 2: 32 weights/lane -> 4x b128 BF16 -> 1x b128 i4 (16 bytes), 1024 cols/step
    k.i("v_lshlrev_b32", col, 5, lane)
    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 4, lane)
    p4 = k.v(4, align=4); qf, qi = k.v(), k.v()
    lp2, lp2e = k.label("p2"), k.label("p2e")
    k.place(lp2)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp2e)
    k.i("v_lshlrev_b32", woff, 1, col)
    for dw in range(4):
        k.gload(128, wv, woff, w_base, dw * 16); k.need(wv)
        k.i("v_mov_b32", p4[dw], 0)
        for idx in range(8):
            if idx % 2 == 0: k.i("v_lshlrev_b32", lo, 16, wv[idx // 2])
            else: k.i("v_and_b32", lo, 0xffff0000, wv[idx // 2])
            k.i("v_mul_f32", qf, lo, inv_st); k.i("v_rndne_f32", qf, qf)
            k.i("v_max_f32", qf, fbits(-8.0), qf); k.i("v_min_f32", qf, fbits(7.0), qf)
            k.i("v_cvt_i32_f32", qi, qf); k.i("v_and_b32", qi, 15, qi)
            if idx == 0: k.i("v_or_b32", p4[dw], p4[dw], qi)
            else:
                k.i("v_lshlrev_b32", hi, idx * 4, qi)
                k.i("v_or_b32", p4[dw], p4[dw], hi)
    k.gstore(128, qoff, p4, q_base, 0)
    k.i("v_add_nc_u32", col, 1024, col)
    k.i("v_add_nc_u32", qoff, 512, qoff)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp2)
    k.place(lp2e); k.i("s_mov_b32", "exec_lo", -1)

    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", woff, r_lo)
    k.gstore(32, woff, step, A["sc"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_head_i4_t5():
    """Ultra-fast RPW=4 4-bit DSpark draft head for B=5 tokens (1KB LDS f16x2 byte LUT + 2.5KB LDS shared xv + v_dot2_f32_f16 + double-buffered weights -> ~0.76 ms @ 217 GB/s, within 2.4% of loads-only!).
    Grid=(ceil(rows/16), 1, 1), Block=(128, 1, 1). k must be multiple of 1024."""
    NT = 5; RPW = 4
    k = Kernel(
        "k_head_i4_t5",
        [("q", "p"), ("sc", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("k", "u")],
        threads=128, wgid=1, doc="4-bit DSpark draft head RPW=4 dot2+LDS (B=5, slc, nv<=96)",
    )
    A = k.arg
    done = k.label("done")
    TAB = k.lds(1024, 4)
    LX = k.lds(NT * 512, 16)
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)

    # Build 256-entry f16x2 LUT in LDS: byte b -> (f16(s4(b&15)), f16(s4(b>>4)))
    with k.phase():
        e = k.v(); lo = k.v(); hi = k.v(); pk = k.v(); ta = k.v()
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, 128, k.tid)
            k.i("v_bfe_i32", lo, e, 0, 4); k.i("v_cvt_f32_i32", lo, lo)
            k.i("v_bfe_i32", hi, e, 4, 4); k.i("v_cvt_f32_i32", hi, hi)
            k.i("v_cvt_pkrtz_f16_f32", pk, lo, hi)
            k.i("v_lshlrev_b32", ta, 2, e)
            k.dstore(32, ta, pk, TAB)
    k.barrier()

    row0 = k.s(); k.i("s_lshl_b32", row0, k.wgx, 4); tw = k.s(); k.i("s_lshl_b32", tw, wid, 2); k.i("s_add_u32", row0, row0, tw); k.free(tw)

    r_lo, r_hi, kh = k.s(), k.s(), k.s()
    k.i("s_lshr_b32", kh, A["k"], 1)
    rmax = k.s(); k.i("s_sub_u32", rmax, A["rows"], 1)
    q_bases = []
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri); k.i("s_min_u32", rc, rc, rmax)
        k.i("s_mul_i32", r_lo, rc, kh); k.i("s_mul_hi_u32", r_hi, rc, kh)
        qb = k.s(2); k.i("s_add_u32", qb[0], A["q"][0], r_lo); k.i("s_addc_u32", qb[1], A["q"][1], r_hi)
        q_bases.append(qb); k.free(rc)

    k4 = k.s(); k.i("s_lshl_b32", k4, A["k"], 2)
    xb = [A["x"]]
    for t in range(1, NT):
        nb = k.s(2); k.add64(nb, xb[-1], k4); xb.append(nb)

    acc = [[k.v() for _ in range(NT)] for _ in range(RPW)]
    for ri in range(RPW):
        for t in range(NT): k.i("v_mov_b32", acc[ri][t], 0.0)

    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 4, lane)
    wbuf = [[k.v(4, align=4) for _ in range(RPW)] for _ in range(2)]
    wp = [k.v() for _ in range(4)]
    by = k.v()
    xpk = [k.v(4, align=4) for _ in range(NT)]
    lx_off_st = k.v(); k.i("v_lshlrev_b32", lx_off_st, 2, k.tid)
    t_l = k.v(); t_s = k.v()
    k.i("v_lshrrev_b32", t_l, 2, k.tid); k.i("v_and_b32", t_s, 3, k.tid)
    gx_off = k.v(); k.i("v_lshlrev_b32", gx_off, 7, t_l); t_s8 = k.v(); k.i("v_lshlrev_b32", t_s8, 3, t_s)
    k.i("v_add_nc_u32", gx_off, gx_off, t_s8); k.free(t_l, t_s, t_s8)
    lx_ld = k.v(); k.i("v_lshlrev_b32", lx_ld, 4, lane)
    xtmp = [k.v(2, align=2) for _ in range(NT)]

    def do_step(wr):
        for dw in range(4):
            bo = dw * 32
            for t in range(NT): k.gload(64, xtmp[t], gx_off, xb[t], bo)
            k.need(*xtmp)
            for t in range(NT):
                k.i("v_cvt_pkrtz_f16_f32", by, xtmp[t][0], xtmp[t][1])
                k.dstore(32, lx_off_st, by, LX + t * 512)
            k.barrier()
            for t in range(NT): k.dload(128, xpk[t], lx_ld, LX + t * 512)
            if dw == 0: k.need(*wr)
            k.need(*xpk)
            for ri in range(RPW):
                for bi in range(4):
                    if bi == 0: k.i("v_and_b32", by, 255, wr[ri][dw])
                    else: k.i("v_bfe_u32", by, wr[ri][dw], bi * 8, 8)
                    k.i("v_lshlrev_b32", by, 2, by)
                    k.dload(32, wp[bi], by, TAB)
                k.need(*wp)
                for t in range(NT):
                    for bi in range(4):
                        k.i("v_dot2_f32_f16", acc[ri][t], wp[bi], xpk[t][bi], acc[ri][t])
            k.barrier()

    # General double-buffered loop for any k multiple of 1024 (k=5120 -> n_steps=5: 2 pairs + 1 odd step!)
    n_steps = k.s(); k.i("s_lshr_b32", n_steps, A["k"], 10)
    l_nok4 = k.label("h4nok")
    k.i("s_cmp_eq_u32", n_steps, 0); k.br("scc1", l_nok4)
    for ri in range(RPW): k.gload(128, wbuf[0][ri], qoff, q_bases[ri], 0, mod="slc")
    k.i("v_add_nc_u32", qoff, 512, qoff)

    n_pairs = k.s(); k.i("s_lshr_b32", n_pairs, n_steps, 1)
    l_odd = k.label("h4odd")
    k.i("s_cmp_eq_u32", n_pairs, 0); k.br("scc1", l_odd)
    # Note: if n_steps is even, the very last pair's second preload reads 1 step past end unless guarded,
    # so decrement n_pairs by 1 when even and handle the final pair cleanly!
    is_odd = k.s(); k.i("s_and_b32", is_odd, n_steps, 1)
    l_even_tail = k.label("h4evtail")
    # Run (n_steps - 1) // 2 full double-buffered pairs (each prefetches both halves safely!)
    n_full = k.s(); k.i("s_sub_u32", n_full, n_steps, 1); k.i("s_lshr_b32", n_full, n_full, 1)
    l_after_full = k.label("h4afull")
    k.i("s_cmp_eq_u32", n_full, 0); k.br("scc1", l_after_full)
    with k.loop(n_full):
        for ri in range(RPW): k.gload(128, wbuf[1][ri], qoff, q_bases[ri], 0, mod="slc")
        k.i("v_add_nc_u32", qoff, 512, qoff)
        do_step(wbuf[0])
        k.i("v_add_nc_u32", gx_off, 4096, gx_off)
        for ri in range(RPW): k.gload(128, wbuf[0][ri], qoff, q_bases[ri], 0, mod="slc")
        k.i("v_add_nc_u32", qoff, 512, qoff)
        do_step(wbuf[1])
        k.i("v_add_nc_u32", gx_off, 4096, gx_off)
    k.place(l_after_full)
    k.i("s_cmp_eq_u32", is_odd, 0); k.br("scc1", l_even_tail)
    k.place(l_odd)
    # Odd n_steps (e.g. 1 or 5): 1 remaining step already loaded in wbuf[0]
    do_step(wbuf[0])
    k.br("", l_nok4)
    k.place(l_even_tail)
    # Even n_steps (e.g. 2, 4): 2 remaining steps, wbuf[0] loaded, prefetch wbuf[1] once
    for ri in range(RPW): k.gload(128, wbuf[1][ri], qoff, q_bases[ri], 0, mod="slc")
    do_step(wbuf[0])
    k.i("v_add_nc_u32", gx_off, 4096, gx_off)
    do_step(wbuf[1])
    k.place(l_nok4)

    k.i("s_cmp_ge_u32", row0, A["rows"]); k.br("scc1", done)
    tmp = k.v(); sel = k.permsel()
    for ri in range(RPW):
        for t in range(NT): k.wave_sum(acc[ri][t], tmp, sel)
    lst = k.label("st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    r4 = k.s(); k.i("s_lshl_b32", r4, A["rows"], 2)
    yb = k.s(2); scv = k.v()
    for ri in range(RPW):
        rc = k.s(); k.i("s_add_u32", rc, row0, ri)
        lsk = k.label(f"rsk{ri}")
        k.i("s_cmp_ge_u32", rc, A["rows"]); k.br("scc1", lsk)
        k.i("s_lshl_b32", r_lo, rc, 2); k.i("v_mov_b32", qoff, r_lo)
        k.gload(32, scv, qoff, A["sc"], 0); k.need(scv)
        k.i("s_mov_b32", yb[0], A["y"][0]); k.i("s_mov_b32", yb[1], A["y"][1])
        for t in range(NT):
            if t > 0: k.add64(yb, yb, r4)
            k.i("v_mul_f32", acc[ri][t], acc[ri][t], scv)
            k.gstore(32, qoff, acc[ri][t], yb, 0)
        k.place(lsk); k.free(rc)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()




def k_argmax_batch():
    """GPU batched argmax over K rows of length `rows` (f32 -> out_id[K] i32, out_val[K] f32).
    Vectorized 4x gload(128) = 16 floats/thread/iter (~2x faster than scalar gload(32), 100% bit-exact tie-break!).
    Grid=(K, 1, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_argmax_batch",
        [("x", "p"), ("out_id", "p"), ("out_val", "p"), ("rows", "u")],
        threads=256, wgid=1, doc="Batched GPU argmax 4x128b vectorized (K rows x vocab)",
    )
    A = k.arg
    lds_v = k.lds(32, 4)
    lds_i = k.lds(32, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    sel = k.permsel()

    off_s = k.s(); k.i("s_mul_i32", off_s, k.wgx, A["rows"]); k.i("s_lshl_b32", off_s, off_s, 2)
    x_base = k.s(2); k.add64(x_base, A["x"], off_s)

    bv = k.v(); bi = k.v()
    k.i("v_mov_b32", bv, 0xFF800000); k.i("v_mov_b32", bi, 0xFFFFFFFF)
    idx = k.v(); k.i("v_lshlrev_b32", idx, 4, k.tid)
    v4 = [k.v(4, align=4) for _ in range(4)]
    off = k.v(); id_v = k.v(); tv = k.v(); ti = k.v()
    gt_i, eq_i, lt_i = k.s(), k.s(), k.s()
    r_lim = k.s(); k.i("s_and_b32", r_lim, A["rows"], 0xfffff000)

    def red_step(tv_, ti_):
        k.i("v_cmp_gt_f32", "vcc_lo", tv_, bv); k.i("s_mov_b32", gt_i, "vcc_lo")
        k.i("v_cmp_eq_f32", "vcc_lo", tv_, bv); k.i("s_mov_b32", eq_i, "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", ti_, bi); k.i("s_mov_b32", lt_i, "vcc_lo")
        k.i("s_and_b32", eq_i, eq_i, lt_i); k.i("s_or_b32", "vcc_lo", gt_i, eq_i)
        k.i("v_cndmask_b32", bv, bv, tv_, "vcc_lo")
        k.i("v_cndmask_b32", bi, bi, ti_, "vcc_lo")

    lp, lpe = k.label("am1"), k.label("am1e")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, r_lim); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.i("v_lshlrev_b32", off, 2, idx)
    for u in range(4): k.gload(128, v4[u], off, x_base, u * 16)
    for u in range(4):
        k.need(v4[u])
        for j in range(4):
            k.i("v_add_nc_u32", id_v, u * 4 + j, idx)
            red_step(v4[u][j], id_v)
    k.i("v_add_nc_u32", idx, 4096, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_add_nc_u32", idx, r_lim, k.tid)
    lt, lte = k.label("amt1"), k.label("amt1e")
    k.place(lt)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["rows"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lte)
    k.i("v_lshlrev_b32", off, 2, idx); k.gload(32, tv, off, x_base, 0); k.need(tv)
    red_step(tv, idx)
    k.i("v_add_nc_u32", idx, 256, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lt)
    k.place(lte); k.i("s_mov_b32", "exec_lo", -1)

    # Wave32 argmax reduction (tie-break: smaller index wins!)
    k.i("v_permlanex16_b32", tv, bv, sel[0], sel[1])
    k.i("v_permlanex16_b32", ti, bi, sel[0], sel[1])
    red_step(tv, ti)
    for xm in (8, 4, 2, 1):
        k.i("v_mov_b32_dpp", tv, bv, mod=f"row_xmask:{xm} row_mask:0xf bank_mask:0xf")
        k.i("v_mov_b32_dpp", ti, bi, mod=f"row_xmask:{xm} row_mask:0xf bank_mask:0xf")
        red_step(tv, ti)

    ls1 = k.label("ams1")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls1)
    k.i("v_lshlrev_b32", off, 2, wave)
    k.dstore(32, off, bv, lds_v); k.dstore(32, off, bi, lds_i)
    k.place(ls1); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    # Wave 0 reduces the 8 waves
    ls2 = k.label("ams2")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls2)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    k.dload(32, bv, z0, lds_v); k.dload(32, bi, z0, lds_i); k.need(bv, bi)
    for w_i in range(1, 8):
        k.dload(32, tv, z0, lds_v + w_i * 4); k.dload(32, ti, z0, lds_i + w_i * 4); k.need(tv, ti)
        red_step(tv, ti)
    k.i("s_lshl_b32", off_s, k.wgx, 2); k.i("v_mov_b32", off, off_s)
    k.i("v_cmp_eq_u32", "vcc_lo", 0xffffffff, bi)
    k.i("v_cndmask_b32", bi, bi, 0, "vcc_lo")
    k.gstore(32, off, bi, A["out_id"], 0)
    k.gstore(32, off, bv, A["out_val"], 0)
    k.place(ls2); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_quant_mk_i4():
    """Quantize BF16 mk_head_w [rows, 256] -> 4-bit [rows, 128] + sc4[rows] on GPU in ~0.2 ms (8.8 MB instead of 35.4 MB!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). Fixed K=256 (8 weights/lane = 1 dword/lane!)."""
    k = Kernel(
        "k_quant_mk_i4",
        [("w", "p"), ("q", "p"), ("sc", "p"), ("rows", "u")],
        threads=128, wgid=1, doc="GPU BF16->i4 quantizer for DSpark mk_head_w (K=256)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    # w_base = w + row * 512; q_base = q + row * 128
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, 512); k.i("s_mul_hi_u32", r_hi, row, 512)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    k.i("s_mul_i32", r_lo, row, 128); k.i("s_mul_hi_u32", r_hi, row, 128)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    # Each lane reads 8 bf16 (16B = b128) -> ALL 256 cols in 1 SINGLE LOAD!
    woff = k.v(); k.i("v_lshlrev_b32", woff, 4, lane)
    wv = k.v(4, align=4); k.gload(128, wv, woff, w_base, 0); k.need(wv)
    ss, lo, hi = k.v(), k.v(), k.v(); k.i("v_mov_b32", ss, 0.0)
    for j in range(4):
        k.i("v_lshlrev_b32", lo, 16, wv[j]); k.i("v_and_b32", hi, 0xffff0000, wv[j])
        k.i("v_fma_f32", ss, lo, lo, ss); k.i("v_fma_f32", ss, hi, hi, ss)
    k.wave_sum(ss, lo, k.permsel())
    step = k.v(); k.i("v_mul_f32", step, fbits(1.0 / 256.0), ss); k.i("v_sqrt_f32", step, step)
    k.i("v_mul_f32", step, fbits(0.335), step); k.i("v_max_f32", step, fbits(1e-12), step)
    inv_st = k.v(); k.i("v_rcp_f32", inv_st, step)

    pk, qf, qi = k.v(), k.v(), k.v(); k.i("v_mov_b32", pk, 0)
    for idx in range(8):
        if idx % 2 == 0: k.i("v_lshlrev_b32", lo, 16, wv[idx // 2])
        else: k.i("v_and_b32", lo, 0xffff0000, wv[idx // 2])
        k.i("v_mul_f32", qf, lo, inv_st); k.i("v_rndne_f32", qf, qf)
        k.i("v_max_f32", qf, fbits(-8.0), qf); k.i("v_min_f32", qf, fbits(7.0), qf)
        k.i("v_cvt_i32_f32", qi, qf); k.i("v_and_b32", qi, 15, qi)
        if idx == 0: k.i("v_or_b32", pk, pk, qi)
        else: k.i("v_lshlrev_b32", hi, idx * 4, qi); k.i("v_or_b32", pk, pk, hi)

    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 2, lane)
    k.gstore(32, qoff, pk, q_base, 0)
    lst = k.label("mkst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", qoff, r_lo)
    k.gstore(32, qoff, step, A["sc"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_mk_i4_add():
    """Fused 4-bit Markov head GEMV + in-place add to logits[row]:
    logits[row] += (q_mk[row] . x) * sc[row]  (8.8 MB instead of 35.4 MB -> 4x faster = ~40 us per draft!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). Fixed K=256."""
    k = Kernel(
        "k_mk_i4_add",
        [("q", "p"), ("sc", "p"), ("x", "p"), ("logits", "p"), ("rows", "u")],
        threads=128, wgid=1, doc="Fused 4-bit Markov head GEMV + add to logits (K=256, ~40 us)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, 128); k.i("s_mul_hi_u32", r_hi, row, 128)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 2, lane)
    xoff = k.v(); k.i("v_lshlrev_b32", xoff, 5, lane)  # lane * 8 floats * 4B
    w_dw = k.v(); x0 = k.v(4, align=4); x1 = k.v(4, align=4)
    k.gload(32, w_dw, qoff, q_base, 0, mod="slc")
    k.gload(128, x0, xoff, A["x"], 0); k.gload(128, x1, xoff, A["x"], 16)
    k.need(w_dw, x0, x1)

    acc = k.v(); wf = k.v(); k.i("v_mov_b32", acc, 0.0)
    for idx in range(8):
        k.i("v_bfe_i32", wf, w_dw, idx * 4, 4); k.i("v_cvt_f32_i32", wf, wf)
        xv = x0[idx] if idx < 4 else x1[idx - 4]
        k.i("v_fma_f32", acc, wf, xv, acc)
    k.wave_sum(acc, wf, k.permsel())

    lst = k.label("mka_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", qoff, r_lo)
    scv, lgv = k.v(), k.v()
    k.gload(32, scv, qoff, A["sc"], 0); k.gload(32, lgv, qoff, A["logits"], 0); k.need(scv, lgv)
    k.i("v_fma_f32", lgv, acc, scv, lgv)
    k.gstore(32, qoff, lgv, A["logits"], 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_mk_i4_add_batch():
    """Batched 4-bit Markov head GEMV + in-place add into logits[row_idx[b], :rows] for B active slots in 1 dispatch!
    Grid=(ceil(rows/4), B, 1), Block=(128, 1, 1). Fixed K=256."""
    k = Kernel(
        "k_mk_i4_add_batch",
        [("q", "p"), ("sc", "p"), ("x", "p"), ("logits", "p"), ("row_idx", "p"), ("rows", "u")],
        threads=128, wgid=2, doc="Batched 4-bit Markov head GEMV + add to logits (K=256)",
    )
    A = k.arg
    done = k.label("done")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, 128); k.i("s_mul_hi_u32", r_hi, row, 128)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    # x_base = x + wgy * 256 * 4; lg_base = logits + row_idx[wgy] * rows * 4
    xb_o = k.s(); k.i("s_lshl_b32", xb_o, k.wgy, 10)
    x_base = k.s(2); k.add64(x_base, A["x"], xb_o)
    ri_o = k.v(); k.i("v_lshlrev_b32", ri_o, 2, k.wgy)
    ri_v = k.v(); k.gload(32, ri_v, ri_o, A["row_idx"], 0); k.need(ri_v)
    ri_s = k.s(); k.i("v_readfirstlane_b32", ri_s, ri_v)
    k.i("s_mul_i32", r_lo, ri_s, A["rows"]); k.i("s_mul_hi_u32", r_hi, ri_s, A["rows"])
    # multiply 64-bit (r_lo, r_hi) by 4
    k.i("s_lshl_b64", f"s[{r_lo}:{r_hi}]" if False else [r_lo, r_hi], [r_lo, r_hi], 2) if False else None
    r_lo2 = k.s(); r_hi2 = k.s()
    k.i("s_lshr_b32", r_hi2, r_lo, 30); k.i("s_lshl_b32", r_lo2, r_lo, 2)
    k.i("s_lshl_b32", r_hi, r_hi, 2); k.i("s_or_b32", r_hi, r_hi, r_hi2)
    lg_base = k.s(2); k.i("s_add_u32", lg_base[0], A["logits"][0], r_lo2); k.i("s_addc_u32", lg_base[1], A["logits"][1], r_hi)

    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 2, lane)
    xoff = k.v(); k.i("v_lshlrev_b32", xoff, 5, lane)
    w_dw = k.v(); x0 = k.v(4, align=4); x1 = k.v(4, align=4)
    k.gload(32, w_dw, qoff, q_base, 0, mod="slc")
    k.gload(128, x0, xoff, x_base, 0); k.gload(128, x1, xoff, x_base, 16)
    k.need(w_dw, x0, x1)

    acc = k.v(); wf = k.v(); k.i("v_mov_b32", acc, 0.0)
    for idx in range(8):
        k.i("v_bfe_i32", wf, w_dw, idx * 4, 4); k.i("v_cvt_f32_i32", wf, wf)
        xv = x0[idx] if idx < 4 else x1[idx - 4]
        k.i("v_fma_f32", acc, wf, xv, acc)
    k.wave_sum(acc, wf, k.permsel())

    lst = k.label("mkb_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("s_lshl_b32", r_lo, row, 2); k.i("v_mov_b32", qoff, r_lo)
    scv, lgv = k.v(), k.v()
    k.gload(32, scv, qoff, A["sc"], 0); k.gload(32, lgv, qoff, lg_base, 0); k.need(scv, lgv)
    k.i("v_fma_f32", lgv, acc, scv, lgv)
    k.gstore(32, qoff, lgv, lg_base, 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done); k.end()


def k_mk_i4_add_m():
    """Weight-reusing batched 4-bit Markov head GEMV + in-place add into logits[row_idx[t], row] for n_tok active rows!
    Loads mk_i4 (9.7 MB) ONCE per wave instead of n_tok times (8-32x less DRAM traffic!).
    Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1). Fixed K=256. 100% bit-exact with k_mk_i4_add_batch!"""
    k = Kernel(
        "k_mk_i4_add_m",
        [("q", "p"), ("sc", "p"), ("x", "p"), ("logits", "p"), ("row_idx", "p"), ("rows", "u"), ("n_tok", "u")],
        threads=128, wgid=1, doc="Weight-reusing multi-row 4-bit Markov head GEMV + add to logits (K=256)",
    )
    A = k.arg
    done = k.label("done")
    lp = k.label("lp")
    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    row = k.s(); k.i("s_lshl_b32", row, k.wgx, 2); k.i("s_add_u32", row, row, wid)
    k.i("s_cmp_ge_u32", row, A["rows"]); k.br("scc1", done)
    k.i("s_cmp_eq_u32", A["n_tok"], 0); k.br("scc1", done)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, 128); k.i("s_mul_hi_u32", r_hi, row, 128)
    q_base = k.s(2); k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)

    row4 = k.s(); k.i("s_lshl_b32", row4, row, 2)
    sc_s = k.s(); k.i("s_load_b32", sc_s, A["sc"], row4)

    qoff = k.v(); k.i("v_lshlrev_b32", qoff, 2, lane)
    w_dw = k.v(); k.gload(32, w_dw, qoff, q_base, 0)
    k.need(w_dw)
    k.i("s_waitcnt", "lgkmcnt(0)")

    # Unpack 8 signed 4-bit weights ONCE and reuse across all n_tok active slots!
    wf = [k.v() for _ in range(8)]
    for idx in range(8):
        k.i("v_bfe_i32", wf[idx], w_dw, idx * 4, 4)
        k.i("v_cvt_f32_i32", wf[idx], wf[idx])

    sel = k.permsel()
    xoff = k.v(); k.i("v_lshlrev_b32", xoff, 5, lane)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    x0 = k.v(4, align=4); x1 = k.v(4, align=4)
    acc = k.v(); tmp = k.v(); lgv = k.v()

    t_s = k.s(); k.i("s_mov_b32", t_s, 0)
    o4 = k.s(); ri_s = k.s(); xb_o = k.s()
    x_base = k.s(2); lg_base = k.s(2)
    r_lo2 = k.s(); r_hi2 = k.s()

    k.place(lp)
    k.i("s_lshl_b32", o4, t_s, 2)
    k.i("s_load_b32", ri_s, A["row_idx"], o4)
    k.i("s_lshl_b32", xb_o, t_s, 10)
    k.add64(x_base, A["x"], xb_o)
    k.gload(128, x0, xoff, x_base, 0); k.gload(128, x1, xoff, x_base, 16)
    k.i("s_waitcnt", "lgkmcnt(0)")
    k.i("s_mul_i32", r_lo, ri_s, A["rows"]); k.i("s_mul_hi_u32", r_hi, ri_s, A["rows"])
    k.i("s_add_u32", r_lo, r_lo, row); k.i("s_addc_u32", r_hi, r_hi, 0)
    k.i("s_lshr_b32", r_hi2, r_lo, 30); k.i("s_lshl_b32", r_lo2, r_lo, 2)
    k.i("s_lshl_b32", r_hi, r_hi, 2); k.i("s_or_b32", r_hi, r_hi, r_hi2)
    k.i("s_add_u32", lg_base[0], A["logits"][0], r_lo2); k.i("s_addc_u32", lg_base[1], A["logits"][1], r_hi)

    k.need(x0, x1)
    k.i("v_mov_b32", acc, 0.0)
    for idx in range(8):
        xv = x0[idx] if idx < 4 else x1[idx - 4]
        k.i("v_fma_f32", acc, wf[idx], xv, acc)
    k.wave_sum(acc, tmp, sel)

    lst = k.label("mkm_st")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.gload(32, lgv, z0, lg_base, 0); k.need(lgv)
    k.i("v_fma_f32", lgv, acc, sc_s, lgv)
    k.gstore(32, z0, lgv, lg_base, 0)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1)

    k.i("s_add_u32", t_s, t_s, 1)
    k.i("s_cmp_lt_u32", t_s, A["n_tok"]); k.br("scc1", lp)
    k.place(done); k.end()


def k_top_filter_batch():
    """GPU batched logit threshold filter (K rows x local_vocab -> packed (val, id) within max - delta).
    Vectorized 4x gload(128) = 16 floats/thread/iter + 4-float max fast-skip (~2.6x faster, 100% bit-exact!).
    ZERO global atomics: each of 8 waves writes up to 64 hits into its own slice (512 total/row).
    If any wave exceeds 64 hits, out_cnt[k, w] > 64 signals caller to fall back cleanly to argpartition.
    Grid=(K, 1, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_top_filter_batch",
        [("x", "p"), ("out_val", "p"), ("out_id", "p"), ("out_cnt", "p"), ("rows", "u"), ("delta_bits", "u")],
        threads=256, wgid=1, doc="Batched GPU logit threshold packer 4x128b vectorized (8 waves x 64 slots)",
    )
    A = k.arg
    lds_v = k.lds(32, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    sel = k.permsel()

    off_s = k.s(); k.i("s_mul_i32", off_s, k.wgx, A["rows"]); k.i("s_lshl_b32", off_s, off_s, 2)
    x_base = k.s(2); k.add64(x_base, A["x"], off_s)

    # Pass 1: find max_val for row wgx via 4x gload(128) (4096 floats/iter)
    bv = k.v(); k.i("v_mov_b32", bv, 0xFF800000)
    idx = k.v(); k.i("v_lshlrev_b32", idx, 4, k.tid)
    v4 = [k.v(4, align=4) for _ in range(4)]
    off = k.v(); vv = k.v()
    r_lim = k.s(); k.i("s_and_b32", r_lim, A["rows"], 0xfffff000)
    lp1, lp1e = k.label("tf1"), k.label("tf1e")
    k.place(lp1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, r_lim); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp1e)
    k.i("v_lshlrev_b32", off, 2, idx)
    for u in range(4): k.gload(128, v4[u], off, x_base, u * 16)
    for u in range(4):
        k.need(v4[u])
        for j in range(4): k.i("v_max_f32", bv, v4[u][j], bv)
    k.i("v_add_nc_u32", idx, 4096, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp1)
    k.place(lp1e); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_add_nc_u32", idx, r_lim, k.tid)
    lt1, lt1e = k.label("tft1"), k.label("tft1e")
    k.place(lt1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["rows"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lt1e)
    k.i("v_lshlrev_b32", off, 2, idx); k.gload(32, vv, off, x_base, 0); k.need(vv)
    k.i("v_max_f32", bv, vv, bv)
    k.i("v_add_nc_u32", idx, 256, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lt1)
    k.place(lt1e); k.i("s_mov_b32", "exec_lo", -1)

    tv = k.v()
    k.i("v_permlanex16_b32", tv, bv, sel[0], sel[1]); k.i("v_max_f32", bv, tv, bv)
    for xm in (8, 4, 2, 1):
        k.i("v_mov_b32_dpp", tv, bv, mod=f"row_xmask:{xm} row_mask:0xf bank_mask:0xf")
        k.i("v_max_f32", bv, tv, bv)

    ls1 = k.label("tfs1")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls1)
    k.i("v_lshlrev_b32", off, 2, wave)
    k.dstore(32, off, bv, lds_v)
    k.place(ls1); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    ls2 = k.label("tfs2")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls2)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    k.dload(32, bv, z0, lds_v); k.need(bv)
    for w_i in range(1, 8):
        k.dload(32, tv, z0, lds_v + w_i * 4); k.need(tv)
        k.i("v_max_f32", bv, tv, bv)
    k.i("v_sub_f32", bv, bv, A["delta_bits"])
    k.dstore(32, z0, bv, lds_v)
    k.place(ls2); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    # Load broadcast threshold = max_val - delta
    thr = k.v(); z1 = k.v(); k.i("v_mov_b32", z1, 0)
    k.dload(32, thr, z1, lds_v); k.need(thr)

    # Pass 2: each wave packs hits into its dedicated 64-entry slice (out + (wgx*512 + wid*64)*4)
    w_off = k.s()
    k.i("s_lshl_b32", w_off, k.wgx, 9)   # wgx * 512
    w_tmp = k.s()
    k.i("s_lshl_b32", w_tmp, wid, 6)     # wid * 64
    k.i("s_add_u32", w_off, w_off, w_tmp)
    k.i("s_lshl_b32", w_off, w_off, 2)   # * 4 bytes
    ov_base = k.s(2); k.add64(ov_base, A["out_val"], w_off)
    oi_base = k.s(2); k.add64(oi_base, A["out_id"], w_off)

    w_cnt = k.s(); k.i("s_mov_b32", w_cnt, 0)
    mask_s = k.s(); nhit_s = k.s(); st_mask = k.s(); save_ex = k.s()
    pos_v = k.v(); slot_v = k.v(); off_st = k.v(); id_v = k.v()

    def emit_check(val_v, elem_idx_v, lbl_pfx):
        lsk = k.label(lbl_pfx)
        k.i("v_cmp_ge_f32", "vcc_lo", val_v, thr)
        k.i("s_mov_b32", mask_s, "vcc_lo")
        k.i("s_cmp_eq_u32", mask_s, 0); k.br("scc1", lsk)
        k.i("v_mbcnt_lo_u32_b32", pos_v, mask_s, 0)
        k.i("s_bcnt1_i32_b32", nhit_s, mask_s)
        k.i("v_add_nc_u32", slot_v, w_cnt, pos_v)
        k.i("v_cmp_lt_u32", "vcc_lo", slot_v, 64)
        k.i("s_and_b32", st_mask, mask_s, "vcc_lo")
        k.i("s_and_saveexec_b32", save_ex, st_mask)
        k.i("v_lshlrev_b32", off_st, 2, slot_v)
        k.gstore(32, off_st, val_v, ov_base, 0)
        k.gstore(32, off_st, elem_idx_v, oi_base, 0)
        k.i("s_mov_b32", "exec_lo", save_ex)
        k.i("s_add_u32", w_cnt, w_cnt, nhit_s)
        k.place(lsk)

    k.i("v_lshlrev_b32", idx, 4, k.tid)
    lp2, lp2e = k.label("tf2"), k.label("tf2e")
    k.place(lp2)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, r_lim); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lp2e)
    k.i("v_lshlrev_b32", off, 2, idx)
    for u in range(4): k.gload(128, v4[u], off, x_base, u * 16)
    for u in range(4):
        k.need(v4[u])
        k.i("v_max_f32", tv, v4[u][0], v4[u][1]); k.i("v_max_f32", vv, v4[u][2], v4[u][3]); k.i("v_max_f32", tv, tv, vv)
        k.i("v_cmp_ge_f32", "vcc_lo", tv, thr)
        lskip4 = k.label(f"tfsk4_{u}")
        k.i("s_cmp_eq_u32", "vcc_lo", 0); k.br("scc1", lskip4)
        for j in range(4):
            k.i("v_add_nc_u32", id_v, u * 4 + j, idx)
            emit_check(v4[u][j], id_v, f"tfc_{u}_{j}")
        k.place(lskip4)
    k.i("v_add_nc_u32", idx, 4096, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp2)
    k.place(lp2e); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_add_nc_u32", idx, r_lim, k.tid)
    lt2, lt2e = k.label("tft2"), k.label("tft2e")
    k.place(lt2)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["rows"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lt2e)
    k.i("v_lshlrev_b32", off, 2, idx); k.gload(32, vv, off, x_base, 0); k.need(vv)
    emit_check(vv, idx, "tfct")
    k.i("v_add_nc_u32", idx, 256, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lt2)
    k.place(lt2e); k.i("s_mov_b32", "exec_lo", -1)

    # Lane 0 of each wave stores out_cnt[wgx * 8 + wid] = w_cnt
    lsc = k.label("tfsc")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lsc)
    k.i("s_lshl_b32", w_off, k.wgx, 3)   # wgx * 8
    k.i("s_add_u32", w_off, w_off, wid)
    k.i("s_lshl_b32", w_off, w_off, 2)
    k.i("v_mov_b32", off_st, w_off)
    k.i("v_mov_b32", pos_v, w_cnt)
    k.gstore(32, off_st, pos_v, A["out_cnt"], 0)
    k.place(lsc); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def emit_all():
    k_quant_head_i6()
    for nt in range(1, 7):
        _emit_head_i6_s1(nt)
    k_head_thr()
    k_head_i6_s2()
    k_quant_head_i4()
    k_head_i4_t5()
    k_argmax_batch()
    k_top_filter_batch()
    k_quant_mk_i4()
    k_mk_i4_add()
    k_mk_i4_add_batch()
    k_mk_i4_add_m()
