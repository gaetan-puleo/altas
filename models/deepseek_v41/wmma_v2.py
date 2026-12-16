"""High-efficiency gfx1151 WMMA v2 GEMM kernels (64x128x64, ROWB=144 zero bank conflicts, D=2 prefetch, FD=2 frag overlap).

Combines all proven Strix Halo gfx1151 WMMA techniques:
  - 64 x 128 x 64 tile, 8 waves (2x4 wave grid -> each wave owns 32x32 = 2x2 tiles -> 16 WMMAs per K=64 block!)
  - ROWB = 144 bytes (128B data + 16B pad): gcd(144, 256) = 16 -> ZERO LDS bank conflicts across all 16 fragment rows!
  - Total LDS = 64*144 + 128*144 = 27,648 B (+ 2 KB tab for MXFP4 = 29.7 KB <= 32 KB -> 2 workgroups/CU = 16 waves/CU!)
  - D = 2 global prefetch buffers in flight (hides full DRAM latency across 2 K=64 blocks!)
  - FD = 2 double-buffered LDS fragment register sets (100% of LDS fragment reads overlapped with WMMA!)
  - nfr wave-level early-skip (zero wasted WMMAs on padding rows when M < 64!)
"""
from asm import Kernel

ROWB = 144  # 64 bf16 = 128B + 16B pad -> ZERO LDS bank conflicts on gfx1151!


def _emit_wmma_v2(name, fmt, grp4=False, me=False):
    """fmt in ('fp8', 'mxfp4').
    fp8:   (a_bf16, w_fp8s, c_f32, M, N, K)
    mxfp4: (a_bf16, w_u8, s_u8, c_f32, M, N, K)
    Grid = ((N + 127) // 128, (M + 63) // 64, 1), Block = (256, 1, 1). K multiple of 128."""
    assert fmt in ("fp8", "mxfp4")
    is_fp8 = (fmt == "fp8")
    if grp4:
        args = [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("log_", "u")]
        wgid_n = 3
    elif me:
        args = [("a_ptrs", "p"), ("w_ptrs", "p"), ("s_ptrs", "p"), ("c_ptrs", "p"), ("m_arr", "p"), ("N", "u"), ("K", "u")]
        wgid_n = 3
    else:
        args = ([("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")] if is_fp8 else
                [("a", "p"), ("w", "p"), ("s", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")])
        wgid_n = 2
    k = Kernel(name, args, threads=256, wgid=wgid_n, doc=f"WMMA v2 {fmt} 64x128x64 (grp4={grp4}, me={me})")
    A = k.arg

    tab = k.lds(2048, 8) if not is_fp8 else 0
    lds_a = k.lds(64 * ROWB, 16)
    lds_b = k.lds(128 * ROWB, 16)

    if not is_fp8:
        with k.phase():
            c, t1, t2, ta = k.v(), k.v(), k.v(), k.v()
            f = k.v(2, align=2)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, k.tid)
                else: k.i("v_lshrrev_b32", c, 4, k.tid)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2); k.i("v_cvt_f32_f16", f[h], t1)
            k.i("v_lshlrev_b32", ta, 3, k.tid); k.dstore(64, ta, f, tab)
        k.barrier()

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    # 2x4 wave grid: wy = wid >> 2 (0..1 -> M off 0, 32), wx = wid & 3 (0..3 -> N off 0, 32, 64, 96)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 2)
    k.i("s_and_b32", wx, wid, 3)

    M_s, N_s, K_s = k.s(), k.s(), k.s()
    a_ptr, w_ptr, s_ptr, c_base = k.s(2), k.s(2), k.s(2), k.s(2)
    a_rstr = k.s(); c_rstr_b = k.s()
    if grp4:
        # Grouped wo_a: wgz = grp (0..log_-1), fixed N=1024, K=4096!
        k.i("s_mov_b32", M_s, A["M"]); k.i("s_mov_b32", N_s, 1024); k.i("s_mov_b32", K_s, 4096)
        k.i("s_lshl_b32", a_rstr, A["log_"], 13)      # log_ * 4096 * 2 B
        k.i("s_lshl_b32", c_rstr_b, A["log_"], 12)    # log_ * 1024 * 4 B
        g_ao = k.s(); k.i("s_lshl_b32", g_ao, k.wgz, 13); k.add64(a_ptr, A["a"], g_ao)
        g_wo = k.s(); k.i("s_lshl_b32", g_wo, k.wgz, 22); k.add64(w_ptr, A["w"], g_wo)  # grp * 4MB
        s0_o = k.s(); k.i("s_lshl_b32", s0_o, A["log_"], 22)
        g_so = k.s(); k.i("s_lshl_b32", g_so, k.wgz, 17); k.i("s_add_u32", s0_o, s0_o, g_so)  # log_*4MB + grp*128KB
        k.add64(s_ptr, A["w"], s0_o)
        g_co = k.s(); k.i("s_lshl_b32", g_co, k.wgz, 12); k.add64(c_base, A["c"], g_co)
    elif me:
        # Multi-expert 2D/3D grid: wgz = expert index -> load (a, w, s, c) ptrs + M from arrays!
        e8 = k.s(); k.i("s_lshl_b32", e8, k.wgz, 3)
        e4 = k.s(); k.i("s_lshl_b32", e4, k.wgz, 2)
        k.sload(64, a_ptr, A["a_ptrs"], e8)
        k.sload(64, w_ptr, A["w_ptrs"], e8)
        k.sload(64, s_ptr, A["s_ptrs"], e8)
        k.sload(64, c_base, A["c_ptrs"], e8)
        k.sload(32, M_s, A["m_arr"], e4)
        k.need(a_ptr, w_ptr, s_ptr, c_base, M_s)
        k.i("s_mov_b32", N_s, A["N"]); k.i("s_mov_b32", K_s, A["K"])
        k.i("s_lshl_b32", a_rstr, K_s, 1)
        k.i("s_lshl_b32", c_rstr_b, N_s, 2)
    else:
        k.i("s_mov_b32", M_s, A["M"]); k.i("s_mov_b32", N_s, A["N"]); k.i("s_mov_b32", K_s, A["K"])
        k.i("s_lshl_b32", a_rstr, K_s, 1); k.i("s_lshl_b32", c_rstr_b, N_s, 2)
        k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
        k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
        k.i("s_mov_b32", c_base[0], A["c"][0]); k.i("s_mov_b32", c_base[1], A["c"][1])
        if is_fp8:
            nk_lo, nk_hi = k.s(), k.s()
            k.i("s_mul_i32", nk_lo, N_s, K_s); k.i("s_mul_hi_u32", nk_hi, N_s, K_s)
            k.i("s_add_u32", s_ptr[0], A["w"][0], nk_lo); k.i("s_addc_u32", s_ptr[1], A["w"][1], nk_hi)
        else:
            k.i("s_mov_b32", s_ptr[0], A["s"][0]); k.i("s_mov_b32", s_ptr[1], A["s"][1])

    l_done = k.label("v2_done")
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)  # wgy * 64
    k.i("s_lshl_b32", n0, k.wgx, 7)  # wgx * 128
    ks, nb = k.s(), k.s()
    k.i("s_lshr_b32", ks, K_s, 5)
    k.i("s_lshr_b32", nb, K_s, 6)
    k.i("s_cmp_ge_u32", m0, M_s); k.br("scc1", l_done)
    k.i("s_cmp_ge_u32", n0, N_s); k.br("scc1", l_done)
    k.i("s_cmp_lt_u32", nb, 2); k.br("scc1", l_done)

    # 64-bit advance of a_ptr by m0 * a_rstr so tile-local a_off never overflows 32-bit
    a0_lo, a0_hi = k.s(), k.s()
    k.i("s_mul_i32", a0_lo, m0, a_rstr); k.i("s_mul_hi_u32", a0_hi, m0, a_rstr)
    k.i("s_add_u32", a_ptr[0], a_ptr[0], a0_lo); k.i("s_addc_u32", a_ptr[1], a_ptr[1], a0_hi)
    k.free(a0_lo, a0_hi)

    nfr, st_s = k.s(), k.s()
    k.i("s_lshl_b32", st_s, wy, 5); k.i("s_add_u32", st_s, m0, st_s)
    k.i("s_sub_u32", st_s, M_s, st_s)
    k.i("s_max_i32", st_s, st_s, 0)
    k.i("s_add_u32", st_s, st_s, 15); k.i("s_lshr_b32", st_s, st_s, 4); k.i("s_min_u32", nfr, st_s, 2)

    ra, qa = k.v(), k.v()
    k.i("v_lshrrev_b32", ra, 2, k.tid)
    k.i("v_and_b32", qa, 3, k.tid)
    mmax = k.s(); k.i("s_sub_u32", mmax, M_s, m0); k.i("s_sub_u32", mmax, mmax, 1)
    row_a = k.v(); k.i("v_min_u32", row_a, ra, mmax)
    a_off = k.v(); k.i("v_mul_lo_u32", a_off, row_a, a_rstr)
    qa32 = k.v(); k.i("v_lshlrev_b32", qa32, 5, qa); k.i("v_add_nc_u32", a_off, a_off, qa32)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, ra, ROWB); k.i("v_add_nc_u32", lds_wa, lds_wa, qa32)
    k.free(ra, qa, qa32)

    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)
    k.i("v_and_b32", hb, 1, k.tid)
    nmax = k.s(); k.i("s_sub_u32", nmax, N_s, 1)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb); k.i("v_min_u32", row_b, row_b, nmax)
    if is_fp8:
        w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, K_s)
        hb_o = k.v(); k.i("v_lshlrev_b32", hb_o, 5, hb); k.i("v_add_nc_u32", w_off, w_off, hb_o)
    else:
        kh = k.s(); k.i("s_lshr_b32", kh, K_s, 1)
        w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, kh)
        hb_o = k.v(); k.i("v_lshlrev_b32", hb_o, 4, hb); k.i("v_add_nc_u32", w_off, w_off, hb_o)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks); k.i("v_add_nc_u32", s_off, s_off, hb)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, ROWB)
    hb64 = k.v(); k.i("v_lshlrev_b32", hb64, 6, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb64)
    k.free(rb, hb, hb_o, hb64)

    # Wave LDS read bases (ROWB=144 -> ZERO bank conflicts!)
    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * ROWB)
    k.i("s_mul_i32", wx_o, wx, 32 * ROWB)
    k.i("v_mul_lo_u32", ra_off, l15, ROWB)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    # 2x2 = 4 WMMA accumulators per wave (32 VGPRs)
    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    # FD = 2 double-buffered fragment sets (2 sets x (2 A + 2 B) x 8 = 64 VGPRs -> 100% LDS-WMMA overlap!)
    FA = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    FB = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]

    # D = 2 global prefetch sets in flight!
    RA = [[k.v(4, align=4), k.v(4, align=4)] for _ in range(2)]
    RB = [[k.v(4, align=4), k.v(4, align=4)] if is_fp8 else [k.v(4, align=4)] for _ in range(2)]
    RS = [k.v(), k.v()]

    # Staging scratch
    pk = k.v(4, align=4)
    if is_fp8:
        b0, b1, sgn, mag, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
        # Fast packed 2x E4M3 -> 2x BF16 constants (from halo q4asm/gemm.py, generalized to MXFP8 E8M0 scale!)
        c7f, csign, sello, selhi, c78, c80 = [k.s() for _ in range(6)]
        for s_, c_ in ((c7f, 0x07f007f0), (csign, 0x80008000), (sello, 0x0c010c00), (selhi, 0x0c030c02), (c78, 0x78787878), (c80, 0x80808080)):
            k.i("s_mov_b32", s_, c_)
        det, bias2 = k.v(), k.v()
    else:
        pairs = [k.v(2, align=2) for _ in range(4)]
        ta = [k.v() for _ in range(4)]
        lo, hi = k.v(), k.v()

    def gload_set(d, pa_s, pw_s, ps_s):
        k.gload(128, RA[d][0], a_off, pa_s, 0)
        k.gload(128, RA[d][1], a_off, pa_s, 16)
        if is_fp8:
            k.gload(128, RB[d][0], w_off, pw_s, 0, mod="slc")
            k.gload(128, RB[d][1], w_off, pw_s, 16, mod="slc")
        else:
            k.gload(128, RB[d][0], w_off, pw_s, 0, mod="slc")
        k.gload(8, RS[d], s_off, ps_s, 0, mod="slc")

    def adv_ptrs():
        k.add64(a_ptr, a_ptr, 128)
        k.add64(w_ptr, w_ptr, 64 if is_fp8 else 32)
        k.add64(s_ptr, s_ptr, 2)

    def stage_set(d):
        k.need(RA[d][0], RA[d][1])
        k.dstore(128, lds_wa, RA[d][0], lds_a)
        k.dstore(128, lds_wa, RA[d][1], lds_a + 16)
        if is_fp8:
            k.need(RB[d][0], RB[d][1], RS[d])
            # Fast path when all 32 E4M3 bytes have non-zero exponent (checked in 10 ops!):
            # bf16 = sign | (((e4m3 & 0x7f) << 4) + ((sc - 7) << 7))!
            # (Fallback path handles 0x00 / subnormals exact via v_cvt_f32_f16!)
            src8 = [RB[d][0][0], RB[d][0][1], RB[d][0][2], RB[d][0][3], RB[d][1][0], RB[d][1][1], RB[d][1][2], RB[d][1][3]]
            k.i("v_and_b32", det, c78, src8[0]); k.i("v_add_nc_u32", det, c78, det)
            for dw in src8[1:]:
                k.i("v_and_b32", b0, c78, dw); k.i("v_add_nc_u32", b0, c78, b0); k.i("v_and_b32", det, det, b0)
            k.i("v_and_b32", det, c80, det)
            k.i("v_cmp_ne_u32", "vcc_lo", c80, det)
            ls, lb = k.label(f"fp8s{d}"), k.label(f"fp8b{d}")
            k.o(f"\ts_cbranch_vccnz {ls}")
            k.i("v_sub_nc_u32", b0, RS[d], 8)
            k.i("v_cmp_ge_u32", "vcc_lo", b0, 232)
            k.o(f"\ts_cbranch_vccnz {ls}")
            # Fast packed 2-weights-at-once path (only 5 ops per 2 weights!)
            k.i("v_sub_nc_u32", bias2, RS[d], 7); k.i("v_lshlrev_b32", bias2, 7, bias2)
            k.i("v_lshlrev_b32", b0, 16, bias2); k.i("v_or_b32", bias2, bias2, b0)
            for qd in range(4):
                for h in range(4):
                    dw = src8[qd * 2 + (h >> 1)]
                    k.i("v_perm_b32", b0, dw, dw, selhi if (h & 1) else sello)
                    k.i("v_lshlrev_b32", b0, 4, b0)
                    k.i("v_and_b32", b1, c7f, b0); k.i("v_add_nc_u32", b1, bias2, b1)
                    k.i("v_lshlrev_b32", b0, 4, b0)
                    k.i("v_and_or_b32", pk[h], b0, csign, b1)
                k.dstore(128, lds_wb, pk, lds_b + qd * 16)
            k.o(f"\ts_branch {lb}")
            # Slow exact path for blocks containing 0x00 or subnormals
            k.o(f"{ls}:")
            k.i("v_add_nc_u32", f0, 8, RS[d]); k.i("v_lshlrev_b32", bias2, 23, f0)
            for qd in range(4):
                for h in range(4):
                    dw = src8[qd * 2 + (h >> 1)]
                    sh0 = (h & 1) * 16
                    k.i("v_bfe_u32", b0, dw, sh0, 8); k.i("v_bfe_u32", b1, dw, sh0 + 8, 8)
                    for dst_f, sb in ((f0, b0), (f1, b1)):
                        k.i("v_and_b32", sgn, 0x80, sb); k.i("v_lshlrev_b32", sgn, 8, sgn)
                        k.i("v_and_b32", mag, 0x7f, sb); k.i("v_lshlrev_b32", mag, 7, mag)
                        k.i("v_or_b32", mag, mag, sgn); k.i("v_cvt_f32_f16", dst_f, mag); k.i("v_mul_f32", dst_f, dst_f, bias2)
                    k.i("v_add_nc_u32", f0, 0x8000, f0); k.i("v_lshrrev_b32", f0, 16, f0)
                    k.i("v_add_nc_u32", f1, 0x8000, f1); k.i("v_and_b32", f1, 0xffff0000, f1)
                    k.i("v_or_b32", pk[h], f0, f1)
                k.dstore(128, lds_wb, pk, lds_b + qd * 16)
            k.o(f"{lb}:")
        else:
            k.need(RB[d][0], RS[d])
            k.i("v_add_nc_u32", RS[d], 14, RS[d]); k.i("v_lshlrev_b32", RS[d], 23, RS[d])
            for dw in range(4):
                for b in range(4):
                    if b == 0: k.i("v_and_b32", ta[0], 255, RB[d][0][dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                    else: k.i("v_bfe_u32", ta[b], RB[d][0][dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                    k.dload(64, pairs[b], ta[b], tab)
                k.need(*pairs)
                for b in range(4):
                    k.i("v_mul_f32", pairs[b][0], pairs[b][0], RS[d])
                    k.i("v_mul_f32", pairs[b][1], pairs[b][1], RS[d])
                    k.i("v_lshrrev_b32", lo, 16, pairs[b][0])
                    k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                    k.i("v_or_b32", pk[b], lo, hi)
                k.dstore(128, lds_wb, pk, lds_b + dw * 16)

    def load_frags(fs, kk, ni):
        for i in range(ni):
            o = lds_a + i * 16 * ROWB + kk * 2
            k.dload(128, FA[fs][i][0:4], ra_off, o); k.dload(128, FA[fs][i][4:8], ra_off, o + 16)
        for j in range(2):
            o = lds_b + j * 16 * ROWB + kk * 2
            k.dload(128, FB[fs][j][0:4], rb_off, o); k.dload(128, FB[fs][j][4:8], rb_off, o + 16)

    def run_mma(fs, ni):
        k.need(*FA[fs][:ni], FB[fs][0], FB[fs][1])
        for i in range(ni):
            for j in range(2):
                k.i("v_wmma_f32_16x16x16_bf16", C[i][j], FA[fs][i], FB[fs][j], C[i][j])

    def compute_block():
        le = k.label("cb_done")
        for ni in (2, 1):
            nx = k.label(f"cb_lt{ni}")
            k.i("s_cmp_lt_u32", nfr, ni); k.o(f"\ts_cbranch_scc1 {nx}")
            # FD=2 double-buffered LDS fragment reads overlapped with WMMA!
            load_frags(0, 0, ni); load_frags(1, 16, ni)
            run_mma(0, ni)
            load_frags(0, 32, ni)
            run_mma(1, ni)
            load_frags(1, 48, ni)
            run_mma(0, ni)
            run_mma(1, ni)
            k.o(f"\ts_branch {le}")
            k.o(f"{nx}:")
        k.o(f"{le}:")

    # Prologue: prefetch D=2 blocks (0 and 1) into RA/RB/RS!
    ba = k.s(2); k.i("s_mov_b32", ba[0], a_ptr[0]); k.i("s_mov_b32", ba[1], a_ptr[1])
    bw = k.s(2); k.i("s_mov_b32", bw[0], w_ptr[0]); k.i("s_mov_b32", bw[1], w_ptr[1])
    bs = k.s(2); k.i("s_mov_b32", bs[0], s_ptr[0]); k.i("s_mov_b32", bs[1], s_ptr[1])
    sa = k.s(2); sw = k.s(2); ss = k.s(2)
    gload_set(0, a_ptr, w_ptr, s_ptr); adv_ptrs()
    gload_set(1, a_ptr, w_ptr, s_ptr); adv_ptrs()
    bi = k.s(); k.i("s_mov_b32", bi, 2)
    pairs_cnt = k.s(); k.i("s_lshr_b32", pairs_cnt, nb, 1)  # K / 128 pairs!

    def step_block(d):
        k.o("\ts_barrier")  # previous compute_block done reading LDS (keeps global prefetches in flight!)
        stage_set(d)
        k.o("\ts_waitcnt lgkmcnt(0)"); k.lg = []
        # Prefetch block `bi` into set `d` (clamped to block 0 once past nb -> valid memory, never used!)
        k.i("s_cmp_lt_u32", bi, nb)
        k.i("s_cselect_b64", sa, a_ptr, ba)
        k.i("s_cselect_b64", sw, w_ptr, bw)
        k.i("s_cselect_b64", ss, s_ptr, bs)
        gload_set(d, sa, sw, ss)
        adv_ptrs()
        k.i("s_add_u32", bi, bi, 1)
        k.o("\ts_barrier")  # LDS staged & visible to all 8 waves (keeps global prefetches in flight!)
        compute_block()

    with k.loop(pairs_cnt, carry=True):
        step_block(0)
        step_block(1)
    k.drain()

    # Store 2x2 output 16x16 tiles (64-bit tile base + bounds checked against M and N)
    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_mov_b32", n4, c_rstr_b)
    mw, nw, r_lo, r_hi = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)
    k.i("s_mul_i32", r_lo, mw, n4); k.i("s_mul_hi_u32", r_hi, mw, n4)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], c_base[0], r_lo); k.i("s_addc_u32", cb_w[1], c_base[1], r_hi)
    c_off, row_v, row_loc, col_v, tmp = k.v(), k.v(), k.v(), k.v(), k.v()
    for im in range(2):
        for in_ in range(2):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"v2st{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, M_s); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, N_s); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, n4)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()


def _emit_wmma_v3(name, grp4=False):
    """4-wave 64x64x64 FP8 WMMA v3 (18.4 KB LDS -> 3 WGs/CU, 2x more WGs, 4-lane/row A load, WG K-block stagger!).
    Eliminates power-of-2 DRAM channel conflicts on K=4096 (wo_a) & K=8192 (wo_b) and low-WG stalls on small N!
    Grid = ((N + 63) // 64, (M + 63) // 64, log_ if grp4 else 1), Block = (128, 1, 1). K multiple of 128."""
    if grp4:
        args = [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("log_", "u")]
        wgid_n = 3
    else:
        args = [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")]
        wgid_n = 2
    k = Kernel(name, args, threads=128, wgid=wgid_n, doc=f"WMMA v3 fp8 64x64x64 4-wave K-staggered (grp4={grp4})")
    A = k.arg

    lds_a = k.lds(64 * ROWB, 16)
    lds_b = k.lds(64 * ROWB, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    # 2x2 wave grid: wy = wid >> 1 (0..1 -> M off 0, 32), wx = wid & 1 (0..1 -> N off 0, 32)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    M_s, N_s, K_s = k.s(), k.s(), k.s()
    a_ptr, w_ptr, s_ptr, c_base = k.s(2), k.s(2), k.s(2), k.s(2)
    a_rstr = k.s(); c_rstr_b = k.s()
    if grp4:
        k.i("s_mov_b32", M_s, A["M"]); k.i("s_mov_b32", N_s, 1024); k.i("s_mov_b32", K_s, 4096)
        k.i("s_lshl_b32", a_rstr, A["log_"], 13)
        k.i("s_lshl_b32", c_rstr_b, A["log_"], 12)
        g_ao = k.s(); k.i("s_lshl_b32", g_ao, k.wgz, 13); k.add64(a_ptr, A["a"], g_ao)
        g_wo = k.s(); k.i("s_lshl_b32", g_wo, k.wgz, 22); k.add64(w_ptr, A["w"], g_wo)
        s0_o = k.s(); k.i("s_lshl_b32", s0_o, A["log_"], 22)
        g_so = k.s(); k.i("s_lshl_b32", g_so, k.wgz, 17); k.i("s_add_u32", s0_o, s0_o, g_so)
        k.add64(s_ptr, A["w"], s0_o)
        g_co = k.s(); k.i("s_lshl_b32", g_co, k.wgz, 12); k.add64(c_base, A["c"], g_co)
    else:
        k.i("s_mov_b32", M_s, A["M"]); k.i("s_mov_b32", N_s, A["N"]); k.i("s_mov_b32", K_s, A["K"])
        k.i("s_lshl_b32", a_rstr, K_s, 1); k.i("s_lshl_b32", c_rstr_b, N_s, 2)
        k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
        k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
        k.i("s_mov_b32", c_base[0], A["c"][0]); k.i("s_mov_b32", c_base[1], A["c"][1])
        nk_lo, nk_hi = k.s(), k.s()
        k.i("s_mul_i32", nk_lo, N_s, K_s); k.i("s_mul_hi_u32", nk_hi, N_s, K_s)
        k.i("s_add_u32", s_ptr[0], A["w"][0], nk_lo); k.i("s_addc_u32", s_ptr[1], A["w"][1], nk_hi)

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)  # wgy * 64
    k.i("s_lshl_b32", n0, k.wgx, 6)  # wgx * 64
    l_done = k.label("v3_done")
    ks, nb = k.s(), k.s()
    k.i("s_lshr_b32", ks, K_s, 5)
    k.i("s_lshr_b32", nb, K_s, 6)
    k.i("s_cmp_ge_u32", m0, M_s); k.br("scc1", l_done)
    k.i("s_cmp_ge_u32", n0, N_s); k.br("scc1", l_done)
    k.i("s_cmp_lt_u32", nb, 2); k.br("scc1", l_done)

    a0_lo, a0_hi = k.s(), k.s()
    k.i("s_mul_i32", a0_lo, m0, a_rstr); k.i("s_mul_hi_u32", a0_hi, m0, a_rstr)
    k.i("s_add_u32", a_ptr[0], a_ptr[0], a0_lo); k.i("s_addc_u32", a_ptr[1], a_ptr[1], a0_hi)
    k.free(a0_lo, a0_hi)

    nfr, st_s = k.s(), k.s()
    k.i("s_lshl_b32", st_s, wy, 5); k.i("s_add_u32", st_s, m0, st_s)
    k.i("s_sub_u32", st_s, M_s, st_s)
    k.i("s_max_i32", st_s, st_s, 0)
    k.i("s_add_u32", st_s, st_s, 15); k.i("s_lshr_b32", st_s, st_s, 4); k.i("s_min_u32", nfr, st_s, 2)

    # A load (128 threads -> 4 threads/row x 2 passes of 32 rows = 64x64 bf16, coalesced 128B/row!)
    ra, qa = k.v(), k.v()
    k.i("v_lshrrev_b32", ra, 2, k.tid)   # 0..31
    k.i("v_and_b32", qa, 3, k.tid)       # 0..3
    mmax = k.s(); k.i("s_sub_u32", mmax, M_s, m0); k.i("s_sub_u32", mmax, mmax, 1)
    row_a0, row_a1 = k.v(), k.v()
    k.i("v_min_u32", row_a0, ra, mmax)
    k.i("v_add_nc_u32", row_a1, 32, ra); k.i("v_min_u32", row_a1, row_a1, mmax)
    a_off0, a_off1 = k.v(), k.v()
    qa32 = k.v(); k.i("v_lshlrev_b32", qa32, 5, qa)
    k.i("v_mul_lo_u32", a_off0, row_a0, a_rstr); k.i("v_add_nc_u32", a_off0, a_off0, qa32)
    k.i("v_mul_lo_u32", a_off1, row_a1, a_rstr); k.i("v_add_nc_u32", a_off1, a_off1, qa32)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, ra, ROWB); k.i("v_add_nc_u32", lds_wa, lds_wa, qa32)
    k.free(ra, qa, qa32, row_a0, row_a1)

    # B load (128 threads -> 2 threads/row x 64 rows = 64x64 fp8)
    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)   # 0..63
    k.i("v_and_b32", hb, 1, k.tid)       # 0..1
    nmax = k.s(); k.i("s_sub_u32", nmax, N_s, 1)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb); k.i("v_min_u32", row_b, row_b, nmax)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, K_s)
    hb_o = k.v(); k.i("v_lshlrev_b32", hb_o, 5, hb); k.i("v_add_nc_u32", w_off, w_off, hb_o)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks); k.i("v_add_nc_u32", s_off, s_off, hb)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, ROWB)
    hb64 = k.v(); k.i("v_lshlrev_b32", hb64, 6, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb64)
    k.free(rb, hb, hb_o, hb64, row_b)

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * ROWB)
    k.i("s_mul_i32", wx_o, wx, 32 * ROWB)
    k.i("v_mul_lo_u32", ra_off, l15, ROWB)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    FA = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    FB = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]

    # D = 2 global prefetch sets!
    RA = [[k.v(4, align=4) for _ in range(4)] for _ in range(2)]
    RB = [[k.v(4, align=4), k.v(4, align=4)] for _ in range(2)]
    RS = [k.v(), k.v()]

    pk = k.v(4, align=4)
    b0, b1, sgn, mag, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
    c7f, csign, sello, selhi, c78, c80 = [k.s() for _ in range(6)]
    for s_, c_ in ((c7f, 0x07f007f0), (csign, 0x80008000), (sello, 0x0c010c00), (selhi, 0x0c030c02), (c78, 0x78787878), (c80, 0x80808080)):
        k.i("s_mov_b32", s_, c_)
    det, bias2 = k.v(), k.v()

    # Save K=0 bases & compute WG cyclic K-block start `b_cur` to eliminate DRAM channel conflicts!
    ba = k.s(2); k.i("s_mov_b32", ba[0], a_ptr[0]); k.i("s_mov_b32", ba[1], a_ptr[1])
    bw = k.s(2); k.i("s_mov_b32", bw[0], w_ptr[0]); k.i("s_mov_b32", bw[1], w_ptr[1])
    bs = k.s(2); k.i("s_mov_b32", bs[0], s_ptr[0]); k.i("s_mov_b32", bs[1], s_ptr[1])
    b_cur = k.s(); kmask = k.s(); ktmp = k.s()
    k.i("s_mov_b32", kmask, 0)
    k.i("s_cmp_ge_u32", nb, 16); k.i("s_cselect_b32", kmask, 7, kmask)
    k.i("s_cmp_ge_u32", nb, 64); k.i("s_cselect_b32", kmask, 31, kmask)
    k.i("s_mul_i32", b_cur, k.wgx, 3)
    if grp4:
        k.i("s_mul_i32", ktmp, k.wgz, 7); k.i("s_add_u32", b_cur, b_cur, ktmp)
    k.i("s_and_b32", b_cur, b_cur, kmask)
    k.i("s_lshl_b32", b_cur, b_cur, 1)  # even start block in [0, nb)
    k.i("s_lshl_b32", ktmp, b_cur, 7); k.add64(a_ptr, ba, ktmp)
    k.i("s_lshl_b32", ktmp, b_cur, 6); k.add64(w_ptr, bw, ktmp)
    k.i("s_lshl_b32", ktmp, b_cur, 1); k.add64(s_ptr, bs, ktmp)

    def gload_set(d):
        k.gload(128, RA[d][0], a_off0, a_ptr, 0)
        k.gload(128, RA[d][1], a_off0, a_ptr, 16)
        k.gload(128, RA[d][2], a_off1, a_ptr, 0)
        k.gload(128, RA[d][3], a_off1, a_ptr, 16)
        k.gload(128, RB[d][0], w_off, w_ptr, 0, mod="slc")
        k.gload(128, RB[d][1], w_off, w_ptr, 16, mod="slc")
        k.gload(8, RS[d], s_off, s_ptr, 0, mod="slc")

    def adv_ptrs():
        k.add64(a_ptr, a_ptr, 128)
        k.add64(w_ptr, w_ptr, 64)
        k.add64(s_ptr, s_ptr, 2)
        k.i("s_add_u32", b_cur, b_cur, 1)
        k.i("s_cmp_eq_u32", b_cur, nb)
        k.i("s_cselect_b32", b_cur, 0, b_cur)
        k.i("s_cselect_b64", a_ptr, ba, a_ptr)
        k.i("s_cselect_b64", w_ptr, bw, w_ptr)
        k.i("s_cselect_b64", s_ptr, bs, s_ptr)

    def stage_set(d):
        k.need(RA[d][0], RA[d][1], RA[d][2], RA[d][3])
        k.dstore(128, lds_wa, RA[d][0], lds_a)
        k.dstore(128, lds_wa, RA[d][1], lds_a + 16)
        k.dstore(128, lds_wa, RA[d][2], lds_a + 32 * ROWB)
        k.dstore(128, lds_wa, RA[d][3], lds_a + 32 * ROWB + 16)
        k.need(RB[d][0], RB[d][1], RS[d])
        src8 = [RB[d][0][0], RB[d][0][1], RB[d][0][2], RB[d][0][3], RB[d][1][0], RB[d][1][1], RB[d][1][2], RB[d][1][3]]
        k.i("v_and_b32", det, c78, src8[0]); k.i("v_add_nc_u32", det, c78, det)
        for dw in src8[1:]:
            k.i("v_and_b32", b0, c78, dw); k.i("v_add_nc_u32", b0, c78, b0); k.i("v_and_b32", det, det, b0)
        k.i("v_and_b32", det, c80, det)
        k.i("v_cmp_ne_u32", "vcc_lo", c80, det)
        ls, lb = k.label(f"v3s{d}"), k.label(f"v3b{d}")
        k.o(f"\ts_cbranch_vccnz {ls}")
        k.i("v_sub_nc_u32", b0, RS[d], 8)
        k.i("v_cmp_ge_u32", "vcc_lo", b0, 232)
        k.o(f"\ts_cbranch_vccnz {ls}")
        k.i("v_sub_nc_u32", bias2, RS[d], 7); k.i("v_lshlrev_b32", bias2, 7, bias2)
        k.i("v_lshlrev_b32", b0, 16, bias2); k.i("v_or_b32", bias2, bias2, b0)
        for qd in range(4):
            for h in range(4):
                dw = src8[qd * 2 + (h >> 1)]
                k.i("v_perm_b32", b0, dw, dw, selhi if (h & 1) else sello)
                k.i("v_lshlrev_b32", b0, 4, b0)
                k.i("v_and_b32", b1, c7f, b0); k.i("v_add_nc_u32", b1, bias2, b1)
                k.i("v_lshlrev_b32", b0, 4, b0)
                k.i("v_and_or_b32", pk[h], b0, csign, b1)
            k.dstore(128, lds_wb, pk, lds_b + qd * 16)
        k.o(f"\ts_branch {lb}")
        k.o(f"{ls}:")
        k.i("v_add_nc_u32", f0, 8, RS[d]); k.i("v_lshlrev_b32", bias2, 23, f0)
        for qd in range(4):
            for h in range(4):
                dw = src8[qd * 2 + (h >> 1)]
                sh0 = (h & 1) * 16
                k.i("v_bfe_u32", b0, dw, sh0, 8); k.i("v_bfe_u32", b1, dw, sh0 + 8, 8)
                for dst_f, sb in ((f0, b0), (f1, b1)):
                    k.i("v_and_b32", sgn, 0x80, sb); k.i("v_lshlrev_b32", sgn, 8, sgn)
                    k.i("v_and_b32", mag, 0x7f, sb); k.i("v_lshlrev_b32", mag, 7, mag)
                    k.i("v_or_b32", mag, mag, sgn); k.i("v_cvt_f32_f16", dst_f, mag); k.i("v_mul_f32", dst_f, dst_f, bias2)
                k.i("v_add_nc_u32", f0, 0x8000, f0); k.i("v_lshrrev_b32", f0, 16, f0)
                k.i("v_add_nc_u32", f1, 0x8000, f1); k.i("v_and_b32", f1, 0xffff0000, f1)
                k.i("v_or_b32", pk[h], f0, f1)
            k.dstore(128, lds_wb, pk, lds_b + qd * 16)
        k.o(f"{lb}:")

    def load_frags(fs, kk, ni):
        for i in range(ni):
            o = lds_a + i * 16 * ROWB + kk * 2
            k.dload(128, FA[fs][i][0:4], ra_off, o); k.dload(128, FA[fs][i][4:8], ra_off, o + 16)
        for j in range(2):
            o = lds_b + j * 16 * ROWB + kk * 2
            k.dload(128, FB[fs][j][0:4], rb_off, o); k.dload(128, FB[fs][j][4:8], rb_off, o + 16)

    def run_mma(fs, ni):
        k.need(*FA[fs][:ni], FB[fs][0], FB[fs][1])
        for i in range(ni):
            for j in range(2):
                k.i("v_wmma_f32_16x16x16_bf16", C[i][j], FA[fs][i], FB[fs][j], C[i][j])

    def compute_block():
        le = k.label("v3cb_done")
        for ni in (2, 1):
            nx = k.label(f"v3cb_lt{ni}")
            k.i("s_cmp_lt_u32", nfr, ni); k.o(f"\ts_cbranch_scc1 {nx}")
            load_frags(0, 0, ni); load_frags(1, 16, ni)
            run_mma(0, ni)
            load_frags(0, 32, ni)
            run_mma(1, ni)
            load_frags(1, 48, ni)
            run_mma(0, ni)
            run_mma(1, ni)
            k.o(f"\ts_branch {le}")
            k.o(f"{nx}:")
        k.o(f"{le}:")

    gload_set(0); adv_ptrs()
    gload_set(1); adv_ptrs()
    pairs_cnt = k.s(); k.i("s_lshr_b32", pairs_cnt, nb, 1)

    def step_block(d):
        k.o("\ts_barrier")
        stage_set(d)
        k.o("\ts_waitcnt lgkmcnt(0)"); k.lg = []
        gload_set(d); adv_ptrs()
        k.o("\ts_barrier")
        compute_block()

    with k.loop(pairs_cnt, carry=True):
        step_block(0)
        step_block(1)
    k.drain()

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_mov_b32", n4, c_rstr_b)
    mw, nw, r_lo, r_hi = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)
    k.i("s_mul_i32", r_lo, mw, n4); k.i("s_mul_hi_u32", r_hi, mw, n4)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], c_base[0], r_lo); k.i("s_addc_u32", cb_w[1], c_base[1], r_hi)
    c_off, row_v, row_loc, col_v, tmp = k.v(), k.v(), k.v(), k.v(), k.v()
    for im in range(2):
        for in_ in range(2):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"v3st{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, M_s); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, N_s); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, n4)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()


def _emit_wmma_v3_mxfp4_me(name):
    """4-wave 64x64x64 MXFP4 Multi-Expert WMMA v3 (20.4 KB LDS < 21.3 KiB -> 3 WGs/CU, 2x WGs/expert, K-stagger!).
    Grid = ((N + 63) // 64, 1, n_experts), Block = (128, 1, 1). K multiple of 128."""
    args = [("a_ptrs", "p"), ("w_ptrs", "p"), ("s_ptrs", "p"), ("c_ptrs", "p"), ("m_arr", "p"), ("N", "u"), ("K", "u")]
    k = Kernel(name, args, threads=128, wgid=3, doc="WMMA v3 mxfp4 64x64x64 4-wave multi-expert K-staggered")
    A = k.arg

    tab = k.lds(2048, 8)
    lds_a = k.lds(64 * ROWB, 16)
    lds_b = k.lds(64 * ROWB, 16)

    with k.phase():
        c, t1, t2, ta, e = k.v(), k.v(), k.v(), k.v(), k.v()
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
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    M_s, N_s, K_s = k.s(), k.s(), k.s()
    a_ptr, w_ptr, s_ptr, c_base = k.s(2), k.s(2), k.s(2), k.s(2)
    e8 = k.s(); k.i("s_lshl_b32", e8, k.wgz, 3)
    e4 = k.s(); k.i("s_lshl_b32", e4, k.wgz, 2)
    k.sload(64, a_ptr, A["a_ptrs"], e8)
    k.sload(64, w_ptr, A["w_ptrs"], e8)
    k.sload(64, s_ptr, A["s_ptrs"], e8)
    k.sload(64, c_base, A["c_ptrs"], e8)
    k.sload(32, M_s, A["m_arr"], e4)
    k.need(a_ptr, w_ptr, s_ptr, c_base, M_s)
    k.i("s_mov_b32", N_s, A["N"]); k.i("s_mov_b32", K_s, A["K"])
    a_rstr = k.s(); c_rstr_b = k.s()
    k.i("s_lshl_b32", a_rstr, K_s, 1)
    k.i("s_lshl_b32", c_rstr_b, N_s, 2)

    l_done = k.label("v3m_done")
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)
    k.i("s_lshl_b32", n0, k.wgx, 6)
    ks, nb = k.s(), k.s()
    k.i("s_lshr_b32", ks, K_s, 5)
    k.i("s_lshr_b32", nb, K_s, 6)
    k.i("s_cmp_ge_u32", m0, M_s); k.br("scc1", l_done)
    k.i("s_cmp_ge_u32", n0, N_s); k.br("scc1", l_done)
    k.i("s_cmp_lt_u32", nb, 2); k.br("scc1", l_done)

    a0_lo, a0_hi = k.s(), k.s()
    k.i("s_mul_i32", a0_lo, m0, a_rstr); k.i("s_mul_hi_u32", a0_hi, m0, a_rstr)
    k.i("s_add_u32", a_ptr[0], a_ptr[0], a0_lo); k.i("s_addc_u32", a_ptr[1], a_ptr[1], a0_hi)
    k.free(a0_lo, a0_hi)

    nfr, st_s = k.s(), k.s()
    k.i("s_lshl_b32", st_s, wy, 5); k.i("s_add_u32", st_s, m0, st_s)
    k.i("s_sub_u32", st_s, M_s, st_s)
    k.i("s_max_i32", st_s, st_s, 0)
    k.i("s_add_u32", st_s, st_s, 15); k.i("s_lshr_b32", st_s, st_s, 4); k.i("s_min_u32", nfr, st_s, 2)

    ra, qa = k.v(), k.v()
    k.i("v_lshrrev_b32", ra, 2, k.tid)
    k.i("v_and_b32", qa, 3, k.tid)
    mmax = k.s(); k.i("s_sub_u32", mmax, M_s, m0); k.i("s_sub_u32", mmax, mmax, 1)
    row_a0, row_a1 = k.v(), k.v()
    k.i("v_min_u32", row_a0, ra, mmax)
    k.i("v_add_nc_u32", row_a1, 32, ra); k.i("v_min_u32", row_a1, row_a1, mmax)
    a_off0, a_off1 = k.v(), k.v()
    qa32 = k.v(); k.i("v_lshlrev_b32", qa32, 5, qa)
    k.i("v_mul_lo_u32", a_off0, row_a0, a_rstr); k.i("v_add_nc_u32", a_off0, a_off0, qa32)
    k.i("v_mul_lo_u32", a_off1, row_a1, a_rstr); k.i("v_add_nc_u32", a_off1, a_off1, qa32)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, ra, ROWB); k.i("v_add_nc_u32", lds_wa, lds_wa, qa32)
    k.free(ra, qa, qa32, row_a0, row_a1)

    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)
    k.i("v_and_b32", hb, 1, k.tid)
    nmax = k.s(); k.i("s_sub_u32", nmax, N_s, 1)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb); k.i("v_min_u32", row_b, row_b, nmax)
    kh = k.s(); k.i("s_lshr_b32", kh, K_s, 1)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, kh)
    hb_o = k.v(); k.i("v_lshlrev_b32", hb_o, 4, hb); k.i("v_add_nc_u32", w_off, w_off, hb_o)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks); k.i("v_add_nc_u32", s_off, s_off, hb)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, ROWB)
    hb64 = k.v(); k.i("v_lshlrev_b32", hb64, 6, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb64)
    k.free(rb, hb, hb_o, hb64, row_b)

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * ROWB)
    k.i("s_mul_i32", wx_o, wx, 32 * ROWB)
    k.i("v_mul_lo_u32", ra_off, l15, ROWB)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    FA = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    FB = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    RA = [[k.v(4, align=4) for _ in range(4)] for _ in range(2)]
    RB = [k.v(4, align=4) for _ in range(2)]
    RS = [k.v(), k.v()]

    pk = k.v(4, align=4)
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    lo, hi = k.v(), k.v()

    ba = k.s(2); k.i("s_mov_b32", ba[0], a_ptr[0]); k.i("s_mov_b32", ba[1], a_ptr[1])
    bw = k.s(2); k.i("s_mov_b32", bw[0], w_ptr[0]); k.i("s_mov_b32", bw[1], w_ptr[1])
    bs = k.s(2); k.i("s_mov_b32", bs[0], s_ptr[0]); k.i("s_mov_b32", bs[1], s_ptr[1])
    b_cur = k.s(); kmask = k.s(); ktmp = k.s()
    k.i("s_mov_b32", kmask, 0)
    k.i("s_cmp_ge_u32", nb, 16); k.i("s_cselect_b32", kmask, 7, kmask)
    k.i("s_cmp_ge_u32", nb, 64); k.i("s_cselect_b32", kmask, 31, kmask)
    k.i("s_mul_i32", b_cur, k.wgx, 3); k.i("s_mul_i32", ktmp, k.wgz, 7); k.i("s_add_u32", b_cur, b_cur, ktmp)
    k.i("s_and_b32", b_cur, b_cur, kmask); k.i("s_lshl_b32", b_cur, b_cur, 1)
    k.i("s_lshl_b32", ktmp, b_cur, 7); k.add64(a_ptr, ba, ktmp)
    k.i("s_lshl_b32", ktmp, b_cur, 5); k.add64(w_ptr, bw, ktmp)
    k.i("s_lshl_b32", ktmp, b_cur, 1); k.add64(s_ptr, bs, ktmp)

    def gload_set(d):
        k.gload(128, RA[d][0], a_off0, a_ptr, 0)
        k.gload(128, RA[d][1], a_off0, a_ptr, 16)
        k.gload(128, RA[d][2], a_off1, a_ptr, 0)
        k.gload(128, RA[d][3], a_off1, a_ptr, 16)
        k.gload(128, RB[d], w_off, w_ptr, 0, mod="slc")
        k.gload(8, RS[d], s_off, s_ptr, 0, mod="slc")

    def adv_ptrs():
        k.add64(a_ptr, a_ptr, 128)
        k.add64(w_ptr, w_ptr, 32)
        k.add64(s_ptr, s_ptr, 2)
        k.i("s_add_u32", b_cur, b_cur, 1)
        k.i("s_cmp_eq_u32", b_cur, nb)
        k.i("s_cselect_b32", b_cur, 0, b_cur)
        k.i("s_cselect_b64", a_ptr, ba, a_ptr)
        k.i("s_cselect_b64", w_ptr, bw, w_ptr)
        k.i("s_cselect_b64", s_ptr, bs, s_ptr)

    def stage_set(d):
        k.need(RA[d][0], RA[d][1], RA[d][2], RA[d][3])
        k.dstore(128, lds_wa, RA[d][0], lds_a)
        k.dstore(128, lds_wa, RA[d][1], lds_a + 16)
        k.dstore(128, lds_wa, RA[d][2], lds_a + 32 * ROWB)
        k.dstore(128, lds_wa, RA[d][3], lds_a + 32 * ROWB + 16)
        k.need(RB[d], RS[d])
        k.i("v_add_nc_u32", RS[d], 14, RS[d]); k.i("v_lshlrev_b32", RS[d], 23, RS[d])
        for dw in range(4):
            for b in range(4):
                if b == 0: k.i("v_and_b32", ta[0], 255, RB[d][dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                else: k.i("v_bfe_u32", ta[b], RB[d][dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                k.i("v_mul_f32", pairs[b][0], pairs[b][0], RS[d])
                k.i("v_mul_f32", pairs[b][1], pairs[b][1], RS[d])
                k.i("v_lshrrev_b32", lo, 16, pairs[b][0])
                k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                k.i("v_or_b32", pk[b], lo, hi)
            k.dstore(128, lds_wb, pk, lds_b + dw * 16)

    def load_frags(fs, kk, ni):
        for i in range(ni):
            o = lds_a + i * 16 * ROWB + kk * 2
            k.dload(128, FA[fs][i][0:4], ra_off, o); k.dload(128, FA[fs][i][4:8], ra_off, o + 16)
        for j in range(2):
            o = lds_b + j * 16 * ROWB + kk * 2
            k.dload(128, FB[fs][j][0:4], rb_off, o); k.dload(128, FB[fs][j][4:8], rb_off, o + 16)

    def run_mma(fs, ni):
        k.need(*FA[fs][:ni], FB[fs][0], FB[fs][1])
        for i in range(ni):
            for j in range(2):
                k.i("v_wmma_f32_16x16x16_bf16", C[i][j], FA[fs][i], FB[fs][j], C[i][j])

    def compute_block():
        le = k.label("v3m_done")
        for ni in (2, 1):
            nx = k.label(f"v3m_lt{ni}")
            k.i("s_cmp_lt_u32", nfr, ni); k.o(f"\ts_cbranch_scc1 {nx}")
            load_frags(0, 0, ni); load_frags(1, 16, ni)
            run_mma(0, ni)
            load_frags(0, 32, ni)
            run_mma(1, ni)
            load_frags(1, 48, ni)
            run_mma(0, ni)
            run_mma(1, ni)
            k.o(f"\ts_branch {le}")
            k.o(f"{nx}:")
        k.o(f"{le}:")

    gload_set(0); adv_ptrs()
    gload_set(1); adv_ptrs()
    pairs_cnt = k.s(); k.i("s_lshr_b32", pairs_cnt, nb, 1)

    def step_block(d):
        k.o("\ts_barrier")
        stage_set(d)
        k.o("\ts_waitcnt lgkmcnt(0)"); k.lg = []
        gload_set(d); adv_ptrs()
        k.o("\ts_barrier")
        compute_block()

    with k.loop(pairs_cnt, carry=True):
        step_block(0)
        step_block(1)
    k.drain()

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_mov_b32", n4, c_rstr_b)
    mw, nw, r_lo, r_hi = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)
    k.i("s_mul_i32", r_lo, mw, n4); k.i("s_mul_hi_u32", r_hi, mw, n4)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], c_base[0], r_lo); k.i("s_addc_u32", cb_w[1], c_base[1], r_hi)
    c_off, row_v, row_loc, col_v, tmp = k.v(), k.v(), k.v(), k.v(), k.v()
    for im in range(2):
        for in_ in range(2):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"v3mst{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, M_s); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, N_s); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, n4)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()


def emit_all():
    _emit_wmma_v2("k_wmma_fp8_v2", "fp8")
    _emit_wmma_v2("k_wmma_mxfp4_v2", "mxfp4")
    _emit_wmma_v2("k_wmma_fp8_v2_grp4", "fp8", grp4=True)
    _emit_wmma_v2("k_wmma_mxfp4_v2_me", "mxfp4", me=True)
    _emit_wmma_v3("k_wmma_fp8_v3", grp4=False)
    _emit_wmma_v3("k_wmma_fp8_v3_grp4", grp4=True)
    _emit_wmma_v3_mxfp4_me("k_wmma_mxfp4_v3_me")
