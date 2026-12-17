"""High-throughput gfx1151 RDNA 3.5 WMMA BF16 GEMM & fast converters in pure Python assembly (zero HIP).

  - k_wmma_bf16_gemm : C[M, N] (f32) = A[M, K] (bf16) @ B[N, K]^T (bf16)
                       128x64 output tile, K_STEP=32, 4 waves (128 threads, 2x2):
                       each wave computes 64x32 (4x2 = 8 WMMA 16x16x16 tiles -> 16 WMMAs per K=32 step!),
                       double-buffered LDS (2 * (128*32*2 + 64*32*2) = 24 KB <= 32 KB -> 2 workgroups/CU),
                       overlapped global prefetch + WMMA compute!
  - k_f32_to_bf16    : f32 -> bf16 (2 elements/thread coalesced)
  - k_fp8_to_bf16    : FP8S -> BF16 dequant (~195+ GB/s R+W)
  - k_mxfp4_to_bf16  : MXFP4 -> BF16 dequant for batched WMMA prefill of MoE experts
"""
from asm import Kernel


def k_wmma_bf16_gemm():
    """C[M, N] (f32) = A[M, K] (bf16) @ B[N, K]^T (bf16).
    128x128 output tile, K_STEP=32, 8 waves (256 threads, 4x2 wave grid):
      - Each wave computes 32x64 (2x4 = 8 WMMA 16x16x16 tiles -> 16 WMMAs per K=32 step!)
      - 80-byte LDS row stride (64B data + 16B pad): gcd(80, 256) = 16 -> ZERO LDS bank conflicts!
      - Total LDS = 128*80 + 128*80 = 20,480 B (< 21.3 KiB -> up to 3 wg/CU!) + register prefetch!
    M multiple of 128, N multiple of 128 (or 64 padded), K multiple of 32.
    Grid = ((N + 127) // 128, (M + 127) // 128, 1), Block = (256, 1, 1)."""
    k = Kernel(
        "k_wmma_bf16_gemm",
        [("a", "p"), ("b", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=256, wgid=2, doc="WMMA BF16 128x128x32 8-wave conflict-free GEMM (gfx1151)",
    )
    A = k.arg
    STRIDE = 80  # 64B (32 bf16) + 16B pad -> ZERO 4-way LDS bank conflicts on gfx1151!
    lds_a = k.lds(128 * STRIDE, 16)
    lds_b = k.lds(128 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    # 8 waves in 4x2 grid: wy = wid >> 1 (0..3 -> M off 0,32,64,96), wx = wid & 1 (0..1 -> N off 0,64)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    done = k.label("bf16_done")
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 7)  # wgy * 128
    k.i("s_lshl_b32", n0, k.wgx, 7)  # wgx * 128
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", done)
    k.i("s_cmp_ge_u32", n0, A["N"]); k.br("scc1", done)
    k2 = k.s(); k.i("s_lshl_b32", k2, A["K"], 1)

    # 256 threads loading 128x32 bf16 (8192 B): 4 threads/row -> 64 rows per pass -> ONLY 2 passes!
    # Clamp tile-local row indices against M - 1 - m0 and N - 1 - n0 so unpadded M/N never reads OOB.
    r64, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r64, 2, k.tid)   # 0..63
    k.i("v_and_b32", c16, 3, k.tid)
    k.i("v_lshlrev_b32", c16, 4, c16)     # 0, 16, 32, 48

    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    nrem = k.s(); k.i("s_sub_u32", nrem, A["N"], n0); k.i("s_sub_u32", nrem, nrem, 1)
    rt = k.v()
    ga_off0, ga_off1 = k.v(), k.v()
    gb_off0, gb_off1 = k.v(), k.v()
    k.i("v_min_u32", rt, r64, mrem); k.i("v_mul_lo_u32", ga_off0, rt, k2); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 64, r64); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, k2); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.i("v_min_u32", rt, r64, nrem); k.i("v_mul_lo_u32", gb_off0, rt, k2); k.i("v_add_nc_u32", gb_off0, gb_off0, c16)
    k.i("v_add_nc_u32", rt, 64, r64); k.i("v_min_u32", rt, rt, nrem); k.i("v_mul_lo_u32", gb_off1, rt, k2); k.i("v_add_nc_u32", gb_off1, gb_off1, c16)
    k.free(rt, mrem, nrem)

    # LDS write offset for pass 0: r64 * 80 + c16 ; pass 1 adds 64 * 80 = 5120
    lds_w = k.v()
    k.i("v_mul_lo_u32", lds_w, r64, STRIDE)
    k.i("v_add_nc_u32", lds_w, lds_w, c16)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, k2); k.i("s_mul_hi_u32", r_hi, m0, k2)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)

    k.i("s_mul_i32", r_lo, n0, k2); k.i("s_mul_hi_u32", r_hi, n0, k2)
    b0 = k.s(2); k.i("s_add_u32", b0[0], A["b"][0], r_lo); k.i("s_addc_u32", b0[1], A["b"][1], r_hi)

    # Wave LDS read bases: A wave owns 32 rows (wy*32*80), B wave owns 64 rows (wx*64*80)
    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 64 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    mw = k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)  # m0 + wy * 32

    # 8 WMMA accumulators (2 in M x 4 in N = 64 VGPRs)
    C = [[k.v(8, align=4) for _ in range(4)] for _ in range(2)]
    for im in range(2):
        for in_ in range(4):
            for j in range(8):
                k.i("v_mov_b32", C[im][in_][j], 0.0)

    # Register prefetch buffers (ONLY 16 VGPRs total!)
    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    gb0, gb1 = k.v(4, align=4), k.v(4, align=4)

    # Fragment registers (2 A + 4 B = 48 VGPRs -> ZERO dload stalls between WMMAs!)
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)
    fb2, fb3 = k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0)
        k.gload(128, ga1, ga_off1, a0, 0)
        k.gload(128, gb0, gb_off0, b0, 0)
        k.gload(128, gb1, gb_off1, b0, 0)

    def advance_ptrs():
        k.add64(a0, a0, 64)
        k.add64(b0, b0, 64)

    def store_lds():
        k.need(ga0, ga1, gb0, gb1)
        k.dstore(128, lds_w, ga0, lds_a)
        k.dstore(128, lds_w, ga1, lds_a + 64 * STRIDE)
        k.dstore(128, lds_w, gb0, lds_b)
        k.dstore(128, lds_w, gb1, lds_b + 64 * STRIDE)

    def compute_tile():
        lc = k.label("wsk")
        k.i("s_cmp_ge_u32", mw, A["M"]); k.br("scc1", lc)
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff)
            k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            # Issue second pair of B dloads IMMEDIATELY so they overlap with the first 4 WMMAs!
            k.dload(128, fb2[0:4], rb_off, lds_b + 32 * STRIDE + koff)
            k.dload(128, fb2[4:8], rb_off, lds_b + 32 * STRIDE + 16 + koff)
            k.dload(128, fb3[0:4], rb_off, lds_b + 48 * STRIDE + koff)
            k.dload(128, fb3[4:8], rb_off, lds_b + 48 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])
            k.need(fb2, fb3)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][2], fa0, fb2, C[0][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][3], fa0, fb3, C[0][3])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][2], fa1, fb2, C[1][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][3], fa1, fb3, C[1][3])
        k.place(lc)

    # Prologue (guard K < 32 so iters never underflows to 0xFFFFFFFF)
    iters = k.s(); k.i("s_lshr_b32", iters, A["K"], 5)
    l_nok = k.label("w_nok")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    k.i("s_sub_u32", iters, iters, 1)
    l_tail = k.label("w_tail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        # Overlap next global load with current WMMA compute!
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    # Store 2x4 = 8 output 16x16 tiles (bounds checked against M and N!)
    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    nw = k.s()
    k.i("s_lshl_b32", r_lo, wx, 6); k.i("s_add_u32", nw, n0, r_lo)  # wx * 64
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", col_v, 2, l15)
    for im in range(2):
        rm = k.s(); k.i("s_add_u32", rm, mw, im * 16)
        l_sm = k.label(f"sm_{im}")
        k.i("s_cmp_ge_u32", rm, A["M"]); k.br("scc1", l_sm)
        for in_ in range(4):
            rn = k.s(); k.i("s_add_u32", rn, nw, in_ * 16)
            l_sn = k.label(f"sn_{im}_{in_}")
            k.i("s_cmp_ge_u32", rn, A["N"]); k.br("scc1", l_sn)
            k.i("s_mul_i32", r_lo, rm, n4); k.i("s_mul_hi_u32", r_hi, rm, n4)
            rn4 = k.s(); k.i("s_lshl_b32", rn4, rn, 2)
            k.i("s_add_u32", r_lo, r_lo, rn4); k.i("s_addc_u32", r_hi, r_hi, 0)
            cb = k.s(2); k.i("s_add_u32", cb[0], A["c"][0], r_lo); k.i("s_addc_u32", cb[1], A["c"][1], r_hi)
            cv = C[im][in_]
            col_g = k.v(); k.i("v_add_nc_u32", col_g, rn, l15)
            row_g = k.v()
            for j in range(8):
                k.i("v_add_nc_u32", row_v, 2 * j, half)
                k.i("v_add_nc_u32", row_g, rm, row_v)
                l_eb = k.label(f"eb_{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_g, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_g, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", l_eb)
                k.i("v_mul_lo_u32", c_off, row_v, n4)
                k.i("v_add_nc_u32", c_off, c_off, col_v)
                k.gstore(32, c_off, cv[j], cb, 0)
                k.place(l_eb); k.i("s_mov_b32", "exec_lo", -1)
            k.free(col_g, row_g)
            k.place(l_sn)
        k.place(l_sm)
    k.place(done)
    k.end()


def k_wmma_bf16_m64n16():
    """C[M, N] (f32) = A[M, K] (bf16) @ B[N, K]^T (bf16) for small-N BF16 matrices (gate_w 384, comp 512, dspark gate 128)!
    64x16x32 tile, 4 waves (128 threads, 4x1 wave grid -> 16x16 per wave, 6.25 KB LDS, ~42 VGPRs -> 24-32 WGs across 40 CUs!).
    Grid = ((N + 15) // 16, (M + 63) // 64, 1), Block = (128, 1, 1). K multiple of 32."""
    k = Kernel(
        "k_wmma_bf16_m64n16",
        [("a", "p"), ("b", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="WMMA BF16 64x16x32 high-CU-occupancy GEMM for small-N (gfx1151)",
    )
    A = k.arg
    STRIDE = 80
    lds_a = k.lds(64 * STRIDE, 16)
    lds_b = k.lds(16 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    wy = wid  # 0..3 -> rows 0, 16, 32, 48

    done = k.label("m64n16_done")
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)  # wgy * 64
    k.i("s_lshl_b32", n0, k.wgx, 4)  # wgx * 16
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", done)
    k.i("s_cmp_ge_u32", n0, A["N"]); k.br("scc1", done)
    k2 = k.s(); k.i("s_lshl_b32", k2, A["K"], 1)

    r32, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r32, 2, k.tid)   # 0..31
    k.i("v_and_b32", c16, 3, k.tid)
    k.i("v_lshlrev_b32", c16, 4, c16)     # 0, 16, 32, 48

    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    nrem = k.s(); k.i("s_sub_u32", nrem, A["N"], n0); k.i("s_sub_u32", nrem, nrem, 1)
    rt = k.v()
    ga_off0, ga_off1, gb_off0 = k.v(), k.v(), k.v()
    k.i("v_min_u32", rt, r32, mrem); k.i("v_mul_lo_u32", ga_off0, rt, k2); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 32, r32); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, k2); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.i("v_min_u32", rt, r32, nrem); k.i("v_mul_lo_u32", gb_off0, rt, k2); k.i("v_add_nc_u32", gb_off0, gb_off0, c16)
    k.free(rt, mrem, nrem)

    lds_w = k.v()
    k.i("v_mul_lo_u32", lds_w, r32, STRIDE)
    k.i("v_add_nc_u32", lds_w, lds_w, c16)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, k2); k.i("s_mul_hi_u32", r_hi, m0, k2)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)
    k.i("s_mul_i32", r_lo, n0, k2); k.i("s_mul_hi_u32", r_hi, n0, k2)
    b0 = k.s(2); k.i("s_add_u32", b0[0], A["b"][0], r_lo); k.i("s_addc_u32", b0[1], A["b"][1], r_hi)

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o = k.s(); k.i("s_mul_i32", wy_o, wy, 16 * STRIDE)
    k.i("v_mul_lo_u32", rb_off, l15, STRIDE)
    k.i("v_add_nc_u32", ra_off, wy_o, rb_off)

    rm = k.s(); k.i("s_lshl_b32", r_lo, wy, 4); k.i("s_add_u32", rm, m0, r_lo)

    C = k.v(8, align=4)
    for j in range(8): k.i("v_mov_b32", C[j], 0.0)
    ga0, ga1, gb0 = k.v(4, align=4), k.v(4, align=4), k.v(4, align=4)
    fa, fb = k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0)
        k.gload(128, ga1, ga_off1, a0, 0)
        lb = k.label("gb_sk")
        k.i("v_cmp_lt_u32", "vcc_lo", r32, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lb)
        k.gload(128, gb0, gb_off0, b0, 0)
        k.place(lb, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)

    def advance_ptrs():
        k.add64(a0, a0, 64)
        k.add64(b0, b0, 64)

    def store_lds():
        k.need(ga0, ga1, gb0)
        k.dstore(128, lds_w, ga0, lds_a)
        k.dstore(128, lds_w, ga1, lds_a + 32 * STRIDE)
        lb = k.label("db_sk")
        k.i("v_cmp_lt_u32", "vcc_lo", r32, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lb)
        k.dstore(128, lds_w, gb0, lds_b)
        k.place(lb, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)

    def compute_tile():
        lc = k.label("wsk")
        k.i("s_cmp_ge_u32", rm, A["M"]); k.br("scc1", lc)
        for koff in (0, 32):
            k.dload(128, fa[0:4], ra_off, lds_a + koff)
            k.dload(128, fa[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fb[0:4], rb_off, lds_b + koff)
            k.dload(128, fb[4:8], rb_off, lds_b + 16 + koff)
            k.need(fa, fb)
            k.i("v_wmma_f32_16x16x16_bf16", C, fa, fb, C)
        k.place(lc)

    iters = k.s(); k.i("s_lshr_b32", iters, A["K"], 5)
    l_nok = k.label("w_nok")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    k.i("s_sub_u32", iters, iters, 1)
    l_tail = k.label("w_tail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    k.i("s_cmp_ge_u32", rm, A["M"]); k.br("scc1", done)
    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    k.i("s_mul_i32", r_lo, rm, n4); k.i("s_mul_hi_u32", r_hi, rm, n4)
    rn4 = k.s(); k.i("s_lshl_b32", rn4, n0, 2)
    k.i("s_add_u32", r_lo, r_lo, rn4); k.i("s_addc_u32", r_hi, r_hi, 0)
    cb = k.s(2); k.i("s_add_u32", cb[0], A["c"][0], r_lo); k.i("s_addc_u32", cb[1], A["c"][1], r_hi)
    col_v = k.v(); k.i("v_lshlrev_b32", col_v, 2, l15)
    col_g = k.v(); k.i("v_add_nc_u32", col_g, n0, l15)
    row_v, row_g, c_off = k.v(), k.v(), k.v()
    for j in range(8):
        k.i("v_add_nc_u32", row_v, 2 * j, half)
        k.i("v_add_nc_u32", row_g, rm, row_v)
        l_eb = k.label(f"eb_{j}")
        k.i("v_cmp_lt_u32", "vcc_lo", row_g, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", col_g, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", l_eb)
        k.i("v_mul_lo_u32", c_off, row_v, n4)
        k.i("v_add_nc_u32", c_off, c_off, col_v)
        k.gstore(32, c_off, C[j], cb, 0)
        k.place(l_eb); k.i("s_mov_b32", "exec_lo", -1)
    k.place(done)
    k.end()


def k_wmma_bf16_m64n64():
    """C[M, N] (f32) = A[M, K] (bf16) @ B[N, K]^T (bf16) optimized for M <= 64 (lm_head 64512x5120!).
    64x64x32 tile, 4 waves (128 threads, 2x2 wave grid: each wave owns 32x32 = 4 WMMAs -> <=96 VGPRs -> 12 waves/CU!).
    ZERO wasted waves for M<=64 + wave-level early-skip for M<=32! 10.24 KB LDS!
    Grid = ((N + 63) // 64, (M + 63) // 64, 1), Block = (128, 1, 1). K multiple of 32."""
    k = Kernel(
        "k_wmma_bf16_m64n64",
        [("a", "p"), ("b", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="WMMA BF16 64x64x32 <=96 VGPR high-occupancy GEMM for M<=64 (gfx1151)",
    )
    A = k.arg
    STRIDE = 80
    lds_a = k.lds(64 * STRIDE, 16)
    lds_b = k.lds(64 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    done = k.label("m64n64_done")
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)  # wgy * 64
    k.i("s_lshl_b32", n0, k.wgx, 6)  # wgx * 64
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", done)
    k.i("s_cmp_ge_u32", n0, A["N"]); k.br("scc1", done)
    k2 = k.s(); k.i("s_lshl_b32", k2, A["K"], 1)

    r32, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r32, 2, k.tid)   # 0..31
    k.i("v_and_b32", c16, 3, k.tid)
    k.i("v_lshlrev_b32", c16, 4, c16)     # 0, 16, 32, 48

    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    nrem = k.s(); k.i("s_sub_u32", nrem, A["N"], n0); k.i("s_sub_u32", nrem, nrem, 1)
    rt = k.v()
    ga_off0, ga_off1 = k.v(), k.v()
    gb_off0, gb_off1 = k.v(), k.v()
    k.i("v_min_u32", rt, r32, mrem); k.i("v_mul_lo_u32", ga_off0, rt, k2); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 32, r32); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, k2); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.i("v_min_u32", rt, r32, nrem); k.i("v_mul_lo_u32", gb_off0, rt, k2); k.i("v_add_nc_u32", gb_off0, gb_off0, c16)
    k.i("v_add_nc_u32", rt, 32, r32); k.i("v_min_u32", rt, rt, nrem); k.i("v_mul_lo_u32", gb_off1, rt, k2); k.i("v_add_nc_u32", gb_off1, gb_off1, c16)
    k.free(rt, mrem, nrem)

    lds_w = k.v()
    k.i("v_mul_lo_u32", lds_w, r32, STRIDE)
    k.i("v_add_nc_u32", lds_w, lds_w, c16)

    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, k2); k.i("s_mul_hi_u32", r_hi, m0, k2)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)
    k.i("s_mul_i32", r_lo, n0, k2); k.i("s_mul_hi_u32", r_hi, n0, k2)
    b0 = k.s(2); k.i("s_add_u32", b0[0], A["b"][0], r_lo); k.i("s_addc_u32", b0[1], A["b"][1], r_hi)

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 32 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    mw, nw = k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)  # m0 + wy * 32
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)  # n0 + wx * 32
    mw16 = k.s(); k.i("s_add_u32", mw16, mw, 16)

    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8):
                k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    gb0, gb1 = k.v(4, align=4), k.v(4, align=4)
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0)
        k.gload(128, ga1, ga_off1, a0, 0)
        k.gload(128, gb0, gb_off0, b0, 0)
        k.gload(128, gb1, gb_off1, b0, 0)

    def advance_ptrs():
        k.add64(a0, a0, 64)
        k.add64(b0, b0, 64)

    def store_lds():
        k.need(ga0, ga1, gb0, gb1)
        k.dstore(128, lds_w, ga0, lds_a)
        k.dstore(128, lds_w, ga1, lds_a + 32 * STRIDE)
        k.dstore(128, lds_w, gb0, lds_b)
        k.dstore(128, lds_w, gb1, lds_b + 32 * STRIDE)

    def compute_tile():
        lc = k.label("wsk")
        k.i("s_cmp_ge_u32", mw, A["M"]); k.br("scc1", lc)
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff)
            k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])
        k.place(lc)

    iters = k.s(); k.i("s_lshr_b32", iters, A["K"], 5)
    l_nok = k.label("w_nok")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    k.i("s_sub_u32", iters, iters, 1)
    l_tail = k.label("w_tail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", col_v, 2, l15)
    for im in range(2):
        rm = mw if im == 0 else mw16
        l_sm = k.label(f"sm_{im}")
        k.i("s_cmp_ge_u32", rm, A["M"]); k.br("scc1", l_sm)
        for in_ in range(2):
            rn = k.s(); k.i("s_add_u32", rn, nw, in_ * 16)
            l_sn = k.label(f"sn_{im}_{in_}")
            k.i("s_cmp_ge_u32", rn, A["N"]); k.br("scc1", l_sn)
            k.i("s_mul_i32", r_lo, rm, n4); k.i("s_mul_hi_u32", r_hi, rm, n4)
            rn4 = k.s(); k.i("s_lshl_b32", rn4, rn, 2)
            k.i("s_add_u32", r_lo, r_lo, rn4); k.i("s_addc_u32", r_hi, r_hi, 0)
            cb = k.s(2); k.i("s_add_u32", cb[0], A["c"][0], r_lo); k.i("s_addc_u32", cb[1], A["c"][1], r_hi)
            cv = C[im][in_]
            col_g = k.v(); k.i("v_add_nc_u32", col_g, rn, l15)
            row_g = k.v()
            for j in range(8):
                k.i("v_add_nc_u32", row_v, 2 * j, half)
                k.i("v_add_nc_u32", row_g, rm, row_v)
                l_eb = k.label(f"eb_{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_g, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_g, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", l_eb)
                k.i("v_mul_lo_u32", c_off, row_v, n4)
                k.i("v_add_nc_u32", c_off, c_off, col_v)
                k.gstore(32, c_off, cv[j], cb, 0)
                k.place(l_eb); k.i("s_mov_b32", "exec_lo", -1)
            k.free(col_g, row_g)
            k.place(l_sn)
        k.place(l_sm)
    k.place(done)
    k.end()


def k_f32_to_bf16():
    """Convert n floats from src (f32) to dst (bf16 u16). Grid=(ceil(n/512),1,1), Block=(256,1,1)."""
    k = Kernel("k_f32_to_bf16", [("src", "p"), ("dst", "p"), ("n", "u")], threads=256, wgid=1, doc="f32 -> bf16")
    A = k.arg
    done = k.label("done")
    # 64-bit WG base advance (wgx * 512 elements -> wgx * 2048 B in src, wgx * 1024 B in dst)
    base = k.s(); k.i("s_lshl_b32", base, k.wgx, 9)
    lo, hi = k.s(), k.s()
    k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], lo); k.i("s_addc_u32", sb[1], A["src"][1], hi)
    k.i("s_lshl_b32", lo, k.wgx, 10); k.i("s_lshr_b32", hi, k.wgx, 22)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    idx = k.v()
    k.i("v_lshlrev_b32", idx, 1, k.tid)
    k.i("v_add_nc_u32", idx, base, idx)
    idx1 = k.v(); k.i("v_add_nc_u32", idx1, 1, idx)
    off8, off4 = k.v(), k.v()
    k.i("v_lshlrev_b32", off8, 3, k.tid)
    k.i("v_lshlrev_b32", off4, 2, k.tid)

    # Full pairs (idx + 1 < n)
    l_pair = k.label("pair_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pair)
    v = k.v(2, align=2)
    k.gload(64, v, off8, sb, 0); k.need(v)
    lo_v, hi_v = k.v(), k.v()
    k.i("v_lshrrev_b32", lo_v, 16, v[0])
    k.i("v_and_b32", hi_v, 0xffff0000, v[1])
    k.i("v_or_b32", lo_v, lo_v, hi_v)
    k.gstore(32, off4, lo_v, db, 0)
    k.place(l_pair); k.i("s_mov_b32", "exec_lo", -1)

    # Odd trailing element (idx < n and idx + 1 == n)
    k.i("v_cmp_eq_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    v1 = k.v(); k.gload(32, v1, off8, sb, 0); k.need(v1)
    k.i("v_lshrrev_b32", v1, 16, v1)
    k.gstore(16, off4, v1, db, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_fp8_to_bf16():
    """Dequantize FP8S [rows*k u8 | rows*(k/32) E8M0] -> out [rows, k] bf16 (u16). Grid=(rows,1,1), Block=(128,1,1)."""
    k = Kernel("k_fp8_to_bf16", [("w", "p"), ("out", "p"), ("rows", "u"), ("k", "u")], threads=128, wgid=1, doc="FP8S -> BF16")
    A = k.arg
    tab = k.lds(1024, 4)
    with k.phase():
        e, s, exp, man, fv, ta, sub = k.v(), k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
        for ei in range(2):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, 128, k.tid)
            k.i("v_and_b32", man, 7, e)
            k.i("v_bfe_u32", exp, e, 3, 4)
            k.i("v_lshrrev_b32", s, 7, e)
            k.i("v_add_nc_u32", fv, 8, exp)
            k.i("v_lshlrev_b32", fv, 10, fv)
            k.i("v_lshlrev_b32", ta, 7, man)
            k.i("v_or_b32", fv, fv, ta)
            k.i("v_lshlrev_b32", ta, 15, s)
            k.i("v_or_b32", fv, fv, ta)
            k.i("v_cvt_f32_f16", fv, fv)
            k.i("v_cvt_f32_u32", sub, man)
            k.i("v_mul_f32", sub, 0x3b000000, sub)
            k.i("v_lshlrev_b32", ta, 31, s)
            k.i("v_or_b32", sub, sub, ta)
            k.i("v_cmp_eq_u32", "vcc_lo", 0, exp)
            k.i("v_cndmask_b32", fv, fv, sub, "vcc_lo")
            k.i("v_lshlrev_b32", ta, 2, e)
            k.dstore(32, ta, fv, tab)
    k.barrier()

    row = k.wgx
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, A["k"]); k.i("s_mul_hi_u32", r_hi, row, A["k"])
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)

    t_lo, t_hi = k.s(), k.s()
    k.i("s_mul_i32", t_lo, A["rows"], A["k"]); k.i("s_mul_hi_u32", t_hi, A["rows"], A["k"])
    ks = k.s(); k.i("s_lshr_b32", ks, A["k"], 5)
    sr_lo, sr_hi = k.s(), k.s()
    k.i("s_mul_i32", sr_lo, row, ks); k.i("s_mul_hi_u32", sr_hi, row, ks)
    k.i("s_add_u32", t_lo, t_lo, sr_lo); k.i("s_addc_u32", t_hi, t_hi, sr_hi)
    s_base = k.s(2); k.i("s_add_u32", s_base[0], A["w"][0], t_lo); k.i("s_addc_u32", s_base[1], A["w"][1], t_hi)

    k2 = k.s(); k.i("s_lshl_b32", k2, A["k"], 1)
    k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    o_base = k.s(2); k.i("s_add_u32", o_base[0], A["out"][0], r_lo); k.i("s_addc_u32", o_base[1], A["out"][1], r_hi)

    col = k.v(); k.i("v_lshlrev_b32", col, 2, k.tid)
    wv, sc, sblk, ooff, b0, ta, f0, f1 = [k.v() for _ in range(8)]
    pack = k.v(2, align=2)
    lp, lp_end = k.label("dlp"), k.label("dend")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["k"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", lp_end)
    k.i("v_lshrrev_b32", sblk, 5, col)
    k.gload(32, wv, col, w_base, 0); k.gload(8, sc, sblk, s_base, 0); k.need(wv, sc)
    k.i("v_lshlrev_b32", sc, 23, sc)
    for p in range(2):
        if p == 0: k.i("v_and_b32", b0, 255, wv)
        else: k.i("v_bfe_u32", b0, wv, 16, 8)
        k.i("v_lshlrev_b32", ta, 2, b0); k.dload(32, f0, ta, tab)
        k.i("v_bfe_u32", b0, wv, p * 16 + 8, 8)
        k.i("v_lshlrev_b32", ta, 2, b0); k.dload(32, f1, ta, tab)
        k.need(f0, f1)
        k.i("v_mul_f32", f0, f0, sc); k.i("v_mul_f32", f1, f1, sc)
        k.i("v_lshrrev_b32", f0, 16, f0); k.i("v_and_b32", f1, 0xffff0000, f1)
        k.i("v_or_b32", pack[p], f0, f1)
    k.i("v_lshlrev_b32", ooff, 1, col)
    k.gstore(64, ooff, pack, o_base, 0)
    k.i("v_add_nc_u32", col, 512, col)
    k.i("s_mov_b32", "exec_lo", -1)
    k.br("", lp)
    k.place(lp_end)
    k.i("s_mov_b32", "exec_lo", -1)
    k.end()




def k_wmma_mxfp4_gemm():
    """Pipelined Fused MXFP4 -> BF16 -> WMMA GEMM (32x64x32, 4 waves, batched 4x LDS LUT loads + global prefetch).
    Used for small/medium M (cnt = 5..47). Grid=((N + 63) // 64, (M + 31) // 32, 1), Block=(128, 1, 1)."""
    k = Kernel(
        "k_wmma_mxfp4_gemm",
        [("a", "p"), ("w", "p"), ("s", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="Pipelined Fused MXFP4 WMMA 32x64x32 GEMM",
    )
    A = k.arg
    STRIDE = 80
    tab = k.lds(2048, 8)
    lds_a = k.lds(32 * STRIDE, 16)
    lds_b = k.lds(64 * STRIDE, 16)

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
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 5)
    k.i("s_lshl_b32", n0, k.wgx, 6)
    k2, kh, ks = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", kh, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)

    ra, ca = k.v(), k.v()
    k.i("v_lshrrev_b32", ra, 2, k.tid)
    k.i("v_and_b32", ca, 3, k.tid); k.i("v_lshlrev_b32", ca, 4, ca)
    row_a = k.v(); k.i("v_add_nc_u32", row_a, m0, ra)
    a_off = k.v(); k.i("v_mul_lo_u32", a_off, row_a, k2); k.i("v_add_nc_u32", a_off, a_off, ca)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, ra, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, ca)

    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)
    k.i("v_and_b32", hb, 1, k.tid)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1)
    k.i("v_min_u32", row_b, row_b, nmax)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, kh)
    hb8 = k.v(); k.i("v_lshlrev_b32", hb8, 3, hb); k.i("v_add_nc_u32", w_off, w_off, hb8)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    hb32 = k.v(); k.i("v_lshlrev_b32", hb32, 5, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb32)
    k.free(hb8, hb32)

    a_ptr = k.s(2); k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
    s_ptr = k.s(2); k.i("s_mov_b32", s_ptr[0], A["s"][0]); k.i("s_mov_b32", s_ptr[1], A["s"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 16 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 32 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C0, C1 = k.v(8, align=4), k.v(8, align=4)
    for j in range(8):
        k.i("v_mov_b32", C0[j], 0.0); k.i("v_mov_b32", C1[j], 0.0)

    ga = k.v(4, align=4)
    wb2 = k.v(2, align=2); scv = k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    lo, hi = k.v(), k.v()
    fa0 = k.v(8, align=4); fb0 = k.v(8, align=4); fb1 = k.v(8, align=4)

    def issue_gload():
        for j in range(4): k.i("v_mov_b32", ga[j], 0)
        la_sk = k.label("ask")
        k.i("v_cmp_lt_u32", "vcc_lo", row_a, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", la_sk)
        k.gload(128, ga, a_off, a_ptr, 0)
        k.place(la_sk, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)
        k.gload(64, wb2, w_off, w_ptr, 0, mod="slc")
        k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a_ptr, a_ptr, 64); k.add64(w_ptr, w_ptr, 16); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga)
        k.dstore(128, lds_wa, ga, lds_a)
        k.need(wb2, scv)
        k.i("v_add_nc_u32", scv, 14, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(2):
            pk = pk0 if dw == 0 else pk1
            # Batch ALL 4 LDS LUT loads in parallel before waiting!
            for b in range(4):
                if b == 0: k.i("v_and_b32", ta[0], 255, wb2[dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                else: k.i("v_bfe_u32", ta[b], wb2[dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                k.i("v_mul_f32", pairs[b][0], pairs[b][0], scv)
                k.i("v_mul_f32", pairs[b][1], pairs[b][1], scv)
                k.i("v_lshrrev_b32", lo, 16, pairs[b][0])
                k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                k.i("v_or_b32", pk[b], lo, hi)
        k.dstore(128, lds_wb, pk0, lds_b)
        k.dstore(128, lds_wb, pk1, lds_b + 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.need(fa0, fb0)
            k.i("v_wmma_f32_16x16x16_bf16", C0, fa0, fb0, C0)
            k.need(fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C1, fa0, fb1, C1)

    l_nok = k.label("m4nok")
    k.i("s_cmp_eq_u32", ks, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, ks, 1)
    l_tail = k.label("m4tail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw, tmp_s = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", tmp_s, wy, 4); k.i("s_add_u32", mw, m0, tmp_s)
    k.i("s_lshl_b32", tmp_s, wx, 5); k.i("s_add_u32", nw, n0, tmp_s)
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    for in_, Cv in ((0, C0), (1, C1)):
        k.i("v_add_nc_u32", col_v, nw, l15)
        if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
        for j in range(8):
            k.i("v_add_nc_u32", row_v, mw, half)
            if j: k.i("v_add_nc_u32", row_v, 2 * j, row_v)
            lst = k.label(f"st{in_}_{j}")
            k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
            k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
            k.i("v_mul_lo_u32", c_off, row_v, n4)
            k.i("v_lshlrev_b32", lo, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, lo)
            k.gstore(32, c_off, Cv[j], A["c"], 0)
            k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_wmma_mxfp4_gemm_128():
    """High-throughput 128x128x32 8-wave Fused MXFP4 -> BF16 -> WMMA GEMM (16+ TFLOP/s, zero intermediate BF16!).
    Used for large-M MoE experts (cnt >= 48). Grid=((N + 127) // 128, (M + 127) // 128, 1), Block=(256, 1, 1)."""
    k = Kernel(
        "k_wmma_mxfp4_gemm_128",
        [("a", "p"), ("w", "p"), ("s", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=256, wgid=2, doc="Fused MXFP4 WMMA 128x128x32 8-wave GEMM (16+ TFLOP/s)",
    )
    A = k.arg
    STRIDE = 80
    tab = k.lds(2048, 8)
    lds_a = k.lds(128 * STRIDE, 16)
    lds_b = k.lds(128 * STRIDE, 16)

    # 256 threads -> 1 LUT entry per thread!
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
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)  # 0..3 -> M off 0,32,64,96
    k.i("s_and_b32", wx, wid, 1)   # 0..1 -> N off 0,64

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 7)
    k.i("s_lshl_b32", n0, k.wgx, 7)
    k2, kh, ks = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", kh, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)

    # A loader: 256 threads -> 2 passes of 64 rows x 32 bf16 (bounds checked against M!)
    r64, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r64, 2, k.tid)
    k.i("v_and_b32", c16, 3, k.tid); k.i("v_lshlrev_b32", c16, 4, c16)
    row_a0 = k.v(); k.i("v_add_nc_u32", row_a0, m0, r64)
    row_a1 = k.v(); k.i("v_add_nc_u32", row_a1, 64, row_a0)
    a_off0 = k.v(); k.i("v_mul_lo_u32", a_off0, row_a0, k2); k.i("v_add_nc_u32", a_off0, a_off0, c16)
    a_off1 = k.v(); k.i("v_mul_lo_u32", a_off1, row_a1, k2); k.i("v_add_nc_u32", a_off1, a_off1, c16)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, r64, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, c16)

    # B loader: 256 threads -> 128 rows x 2 halves of 8 MXFP4 bytes (= 16 weights -> 32B bf16) in 1 pass!
    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)
    k.i("v_and_b32", hb, 1, k.tid)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1)
    k.i("v_min_u32", row_b, row_b, nmax)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, kh)
    hb8 = k.v(); k.i("v_lshlrev_b32", hb8, 3, hb); k.i("v_add_nc_u32", w_off, w_off, hb8)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    hb32 = k.v(); k.i("v_lshlrev_b32", hb32, 5, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb32)
    k.free(hb8, hb32)

    a_ptr = k.s(2); k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
    s_ptr = k.s(2); k.i("s_mov_b32", s_ptr[0], A["s"][0]); k.i("s_mov_b32", s_ptr[1], A["s"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 64 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(4)] for _ in range(2)]
    for im in range(2):
        for in_ in range(4):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    wb2 = k.v(2, align=2); scv = k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    lo, hi = k.v(), k.v()
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)
    fb2, fb3 = k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        for j in range(4): k.i("v_mov_b32", ga0[j], 0); k.i("v_mov_b32", ga1[j], 0)
        l0 = k.label("a0s")
        k.i("v_cmp_lt_u32", "vcc_lo", row_a0, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l0)
        k.gload(128, ga0, a_off0, a_ptr, 0)
        k.place(l0, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)
        l1 = k.label("a1s")
        k.i("v_cmp_lt_u32", "vcc_lo", row_a1, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l1)
        k.gload(128, ga1, a_off1, a_ptr, 0)
        k.place(l1, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)
        k.gload(64, wb2, w_off, w_ptr, 0, mod="slc")
        k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a_ptr, a_ptr, 64); k.add64(w_ptr, w_ptr, 16); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga0, ga1)
        k.dstore(128, lds_wa, ga0, lds_a)
        k.dstore(128, lds_wa, ga1, lds_a + 64 * STRIDE)
        k.need(wb2, scv)
        k.i("v_add_nc_u32", scv, 14, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(2):
            pk = pk0 if dw == 0 else pk1
            for b in range(4):
                if b == 0: k.i("v_and_b32", ta[0], 255, wb2[dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                else: k.i("v_bfe_u32", ta[b], wb2[dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                k.i("v_mul_f32", pairs[b][0], pairs[b][0], scv)
                k.i("v_mul_f32", pairs[b][1], pairs[b][1], scv)
                k.i("v_lshrrev_b32", lo, 16, pairs[b][0])
                k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                k.i("v_or_b32", pk[b], lo, hi)
        k.dstore(128, lds_wb, pk0, lds_b)
        k.dstore(128, lds_wb, pk1, lds_b + 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff)
            k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.dload(128, fb2[0:4], rb_off, lds_b + 32 * STRIDE + koff)
            k.dload(128, fb2[4:8], rb_off, lds_b + 32 * STRIDE + 16 + koff)
            k.dload(128, fb3[0:4], rb_off, lds_b + 48 * STRIDE + koff)
            k.dload(128, fb3[4:8], rb_off, lds_b + 48 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])
            k.need(fb2, fb3)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][2], fa0, fb2, C[0][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][3], fa0, fb3, C[0][3])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][2], fa1, fb2, C[1][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][3], fa1, fb3, C[1][3])

    l_nok = k.label("m128nok")
    k.i("s_cmp_eq_u32", ks, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, ks, 1)
    l_tail = k.label("m128tail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw, r_lo = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 6); k.i("s_add_u32", nw, n0, r_lo)
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    for im in range(2):
        for in_ in range(4):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, in_ * 16, col_v)
            for j in range(8):
                k.i("v_add_nc_u32", row_v, mw, half)
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_v, off_r, row_v)
                lst = k.label(f"m128st{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_v, n4)
                k.i("v_lshlrev_b32", lo, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, lo)
                k.gstore(32, c_off, C[im][in_][j], A["c"], 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_wmma_fp8_gemm():
    """Fused FP8S -> BF16 -> WMMA GEMM: C[M, N] (f32) = A[M, K] (bf16) @ dequant(W_fp8s[N, K])^T.
    128x128x32 tile, 8 waves (256 threads, 4x2 wave grid), ZERO intermediate BF16 DRAM buffer!
    Grid=((N + 127) // 128, (M + 127) // 128, 1), Block=(256, 1, 1). K multiple of 32."""
    k = Kernel(
        "k_wmma_fp8_gemm",
        [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=256, wgid=2, doc="Fused FP8S WMMA 128x128x32 GEMM (zero intermediate BF16)",
    )
    A = k.arg
    STRIDE = 80
    lds_a = k.lds(128 * STRIDE, 16)
    lds_b = k.lds(128 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)  # 0..3 -> M off 0,32,64,96
    k.i("s_and_b32", wx, wid, 1)   # 0..1 -> N off 0,64

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 7)
    k.i("s_lshl_b32", n0, k.wgx, 7)
    k2, ks = k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)

    # Scale base = w + N * K (64-bit!)
    nk_lo, nk_hi = k.s(), k.s()
    k.i("s_mul_i32", nk_lo, A["N"], A["K"]); k.i("s_mul_hi_u32", nk_hi, A["N"], A["K"])
    s_ptr = k.s(2); k.i("s_add_u32", s_ptr[0], A["w"][0], nk_lo); k.i("s_addc_u32", s_ptr[1], A["w"][1], nk_hi)

    # A loader: 256 threads -> 2 passes of 64 rows x 32 bf16 (4 threads/row, clamped to M - 1 - m0)
    l_done = k.label("fp8_done")
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", l_done)
    k.i("s_cmp_ge_u32", n0, A["N"]); k.br("scc1", l_done)
    r64, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r64, 2, k.tid)
    k.i("v_and_b32", c16, 3, k.tid); k.i("v_lshlrev_b32", c16, 4, c16)
    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    rt = k.v(); ga_off0, ga_off1 = k.v(), k.v()
    k.i("v_min_u32", rt, r64, mrem); k.i("v_mul_lo_u32", ga_off0, rt, k2); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 64, r64); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, k2); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.free(rt, mrem)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, r64, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, c16)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, k2); k.i("s_mul_hi_u32", r_hi, m0, k2)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)

    # B FP8S loader: 256 threads -> 128 rows x 2 halves of 16 FP8 bytes (= 32 bytes bf16) in 1 pass!
    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)       # 0..127
    k.i("v_and_b32", hb, 1, k.tid)           # 0..1
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1)
    k.i("v_min_u32", row_b, row_b, nmax)
    # 64-bit W offset for row_b * K + hb * 16 (since N*K can exceed 4 GB? No, max single tensor is 69120*5120=350MB, 32-bit safe!)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, A["K"])
    hb16 = k.v(); k.i("v_lshlrev_b32", hb16, 4, hb); k.i("v_add_nc_u32", w_off, w_off, hb16)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    hb32 = k.v(); k.i("v_lshlrev_b32", hb32, 5, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb32)
    k.free(hb16, hb32)
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])

    # Wave LDS read bases
    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 64 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(4)] for _ in range(2)]
    for im in range(2):
        for in_ in range(4):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    wf4 = k.v(4, align=4); scv = k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    b0, b1, sgn, mag, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)
    fb2, fb3 = k.v(8, align=4), k.v(8, align=4)

    def decode_e4m3_to_f32(dst_f, src_byte):
        k.i("v_and_b32", sgn, 0x80, src_byte); k.i("v_lshlrev_b32", sgn, 8, sgn)
        k.i("v_and_b32", mag, 0x7f, src_byte); k.i("v_lshlrev_b32", mag, 7, mag)
        k.i("v_or_b32", mag, mag, sgn)
        k.i("v_cvt_f32_f16", dst_f, mag)
        k.i("v_mul_f32", dst_f, dst_f, scv)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0)
        k.gload(128, ga1, ga_off1, a0, 0)
        k.gload(128, wf4, w_off, w_ptr, 0, mod="slc")
        k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a0, a0, 64)
        k.add64(w_ptr, w_ptr, 32); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga0, ga1)
        k.dstore(128, lds_wa, ga0, lds_a)
        k.dstore(128, lds_wa, ga1, lds_a + 64 * STRIDE)
        k.need(wf4, scv)
        k.i("v_add_nc_u32", scv, 8, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(4):
            pk = pk0 if dw < 2 else pk1
            p_base = (dw & 1) * 2
            for pair_i in range(2):
                k.i("v_bfe_u32", b0, wf4[dw], pair_i * 16, 8)
                k.i("v_bfe_u32", b1, wf4[dw], pair_i * 16 + 8, 8)
                decode_e4m3_to_f32(f0, b0)
                decode_e4m3_to_f32(f1, b1)
                # Round-to-nearest BF16: (f + 0x7fff + ((f>>16)&1)) >> 16 -> fast exact truncation sufficient for prefill (or +0x8000)
                k.i("v_add_nc_u32", f0, 0x8000, f0); k.i("v_lshrrev_b32", f0, 16, f0)
                k.i("v_add_nc_u32", f1, 0x8000, f1); k.i("v_and_b32", f1, 0xffff0000, f1)
                k.i("v_or_b32", pk[p_base + pair_i], f0, f1)
        k.dstore(128, lds_wb, pk0, lds_b)
        k.dstore(128, lds_wb, pk1, lds_b + 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff)
            k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.dload(128, fb2[0:4], rb_off, lds_b + 32 * STRIDE + koff)
            k.dload(128, fb2[4:8], rb_off, lds_b + 32 * STRIDE + 16 + koff)
            k.dload(128, fb3[0:4], rb_off, lds_b + 48 * STRIDE + koff)
            k.dload(128, fb3[4:8], rb_off, lds_b + 48 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])
            k.need(fb2, fb3)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][2], fa0, fb2, C[0][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][3], fa0, fb3, C[0][3])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][2], fa1, fb2, C[1][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][3], fa1, fb3, C[1][3])

    l_nok = k.label("fnok")
    k.i("s_cmp_eq_u32", ks, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, ks, 1)
    l_tail = k.label("ftail")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw = k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 6); k.i("s_add_u32", nw, n0, r_lo)
    c_off, row_v, col_v, tmp = k.v(), k.v(), k.v(), k.v()
    k.i("s_mul_i32", r_lo, mw, n4); k.i("s_mul_hi_u32", r_hi, mw, n4)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], A["c"][0], r_lo); k.i("s_addc_u32", cb_w[1], A["c"][1], r_hi)
    row_loc = k.v()
    for im in range(2):
        for in_ in range(4):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, in_ * 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"fst{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, n4)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()




def k_engram_gate_batch():
    """GPU batched Engram gating + residual add for M tokens:
    h[m, c, :] += sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))) * val[m, :]
    where dot = sum_d(h[m,c,d] * qk[c,d] * key[m,c,d]) * rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps) * dim^-0.5.
    Grid=(hc, M, 1), Block=(256, 1, 1). Eliminates ~170 ms of CPU NumPy in CED prefill!"""
    from asm import fbits
    import struct as _st
    def fbits(x): return _st.unpack("<I", _st.pack("<f", x))[0]
    LOG2E = 1.4426950408889634
    k = Kernel(
        "k_engram_gate_batch",
        [("h", "p"), ("kv", "p"), ("qk", "p"), ("hc", "u"), ("dim", "u"), ("eps_bits", "u"), ("inv_sq_dim", "u")],
        threads=256, wgid=2, doc="Batched GPU Engram gate + residual add",
    )
    A = k.arg
    lds = k.lds(96, 4)  # 3x 32B wave reductions (ss_h, ss_k, dot)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    sel = k.permsel()

    # c = wgx (0..hc-1), m = wgy (0..M-1)
    hc_p1 = k.s(); k.i("s_add_u32", hc_p1, A["hc"], 1)
    dim4 = k.s(); k.i("s_lshl_b32", dim4, A["dim"], 2)
    # h_ptr = h + (m * hc + c) * dim * 4
    s0 = k.s(); k.i("s_mul_i32", s0, k.wgy, A["hc"]); k.i("s_add_u32", s0, s0, k.wgx)
    lo, hi = k.s(), k.s(); k.i("s_mul_i32", lo, s0, dim4); k.i("s_mul_hi_u32", hi, s0, dim4)
    h_ptr = k.s(2); k.i("s_add_u32", h_ptr[0], A["h"][0], lo); k.i("s_addc_u32", h_ptr[1], A["h"][1], hi)
    # key_ptr = kv + (m * (hc+1) + c) * dim * 4; val_ptr = kv + (m * (hc+1) + hc) * dim * 4
    k.i("s_mul_i32", s0, k.wgy, hc_p1); k.i("s_add_u32", s0, s0, k.wgx)
    k.i("s_mul_i32", lo, s0, dim4); k.i("s_mul_hi_u32", hi, s0, dim4)
    k_ptr = k.s(2); k.i("s_add_u32", k_ptr[0], A["kv"][0], lo); k.i("s_addc_u32", k_ptr[1], A["kv"][1], hi)
    k.i("s_mul_i32", s0, k.wgy, hc_p1); k.i("s_add_u32", s0, s0, A["hc"])
    k.i("s_mul_i32", lo, s0, dim4); k.i("s_mul_hi_u32", hi, s0, dim4)
    v_ptr = k.s(2); k.i("s_add_u32", v_ptr[0], A["kv"][0], lo); k.i("s_addc_u32", v_ptr[1], A["kv"][1], hi)
    # qk_ptr = qk + c * dim * 4
    k.i("s_mul_i32", lo, k.wgx, dim4); k.i("s_mul_hi_u32", hi, k.wgx, dim4)
    qk_ptr = k.s(2); k.i("s_add_u32", qk_ptr[0], A["qk"][0], lo); k.i("s_addc_u32", qk_ptr[1], A["qk"][1], hi)

    sh, sk, sd = k.v(), k.v(), k.v()
    k.i("v_mov_b32", sh, 0.0); k.i("v_mov_b32", sk, 0.0); k.i("v_mov_b32", sd, 0.0)
    idx = k.v(); k.i("v_lshlrev_b32", idx, 2, k.tid)
    off = k.v()
    vh = k.v(4, align=4); vk = k.v(4, align=4); vq = k.v(4, align=4); tmp = k.v()
    l1, l1e = k.label("eg1"), k.label("eg1e")
    k.place(l1)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l1e)
    k.i("v_lshlrev_b32", off, 2, idx)
    k.gload(128, vh, off, h_ptr, 0); k.gload(128, vk, off, k_ptr, 0); k.gload(128, vq, off, qk_ptr, 0)
    k.need(vh, vk, vq)
    for j in range(4):
        k.i("v_fma_f32", sh, vh[j], vh[j], sh)
        k.i("v_fma_f32", sk, vk[j], vk[j], sk)
        k.i("v_mul_f32", tmp, vh[j], vq[j])
        k.i("v_fma_f32", sd, tmp, vk[j], sd)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l1)
    k.place(l1e); k.i("s_mov_b32", "exec_lo", -1)

    for reg, base_lds in ((sh, lds), (sk, lds + 32), (sd, lds + 64)):
        k.wave_sum(reg, tmp, sel)
        ls = k.label("egs")
        k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls)
        k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, reg, base_lds)
        k.place(ls); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    s4a, s4b = k.v(4, align=4), k.v(4, align=4)
    for dst, base_lds in ((sh, lds), (sk, lds + 32), (sd, lds + 64)):
        k.dload(128, s4a, z0, base_lds); k.dload(128, s4b, z0, base_lds + 16); k.need(s4a, s4b)
        k.i("v_add_f32", dst, s4a[0], s4a[1]); k.i("v_add_f32", tmp, s4a[2], s4a[3]); k.i("v_add_f32", dst, dst, tmp)
        k.i("v_add_f32", tmp, s4b[0], s4b[1]); k.i("v_add_f32", dst, dst, tmp)
        k.i("v_add_f32", tmp, s4b[2], s4b[3]); k.i("v_add_f32", dst, dst, tmp)

    fdim = k.v(); k.i("v_cvt_f32_u32", fdim, A["dim"]); k.i("v_rcp_f32", fdim, fdim)
    k.i("v_fma_f32", sh, sh, fdim, A["eps_bits"]); k.i("v_rsq_f32", sh, sh)
    k.i("v_fma_f32", sk, sk, fdim, A["eps_bits"]); k.i("v_rsq_f32", sk, sk)
    k.i("v_mul_f32", sd, sd, sh); k.i("v_mul_f32", sd, sd, sk); k.i("v_mul_f32", sd, sd, A["inv_sq_dim"])
    # gate = sigmoid(copysign(sqrt(max(|sd|, 1e-6)), sd))
    sgn_b = k.v(); k.i("v_and_b32", sgn_b, 0x80000000, sd)
    k.i("v_and_b32", tmp, 0x7fffffff, sd)
    k.i("v_max_f32", tmp, fbits(1e-6), tmp)
    k.i("v_sqrt_f32", tmp, tmp)
    k.i("v_or_b32", tmp, tmp, sgn_b)
    k.i("v_mul_f32", tmp, fbits(-LOG2E), tmp); k.i("v_exp_f32", tmp, tmp)
    k.i("v_add_f32", tmp, 1.0, tmp); k.i("v_rcp_f32", tmp, tmp)  # gate in tmp!

    k.i("v_lshlrev_b32", idx, 2, k.tid)
    l2, l2e = k.label("eg2"), k.label("eg2e")
    k.place(l2)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l2e)
    k.i("v_lshlrev_b32", off, 2, idx)
    k.gload(128, vh, off, h_ptr, 0); k.gload(128, vk, off, v_ptr, 0); k.need(vh, vk)
    for j in range(4): k.i("v_fma_f32", vh[j], tmp, vk[j], vh[j])
    k.gstore(128, off, vh, h_ptr, 0)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", l2)
    k.place(l2e); k.i("s_mov_b32", "exec_lo", -1)
    k.end()




def k_reduce_tok_w_f32():
    """Weighted reduction of batched MoE outputs into sub_f32[tok]:
    sub[tok, i] += sum_{s=0..cnt[tok]-1} w[tok, s] * eo[map[tok, s], i].
    Grid=(ceil(dim/256), M, 1), Block=(256, 1, 1). Zero atomics, 1 dispatch for ALL M tokens!"""
    k = Kernel(
        "k_reduce_tok_w_f32",
        [("sub", "p"), ("eo", "p"), ("tmap", "p"), ("tw", "p"), ("tcnt", "p"), ("dim", "u")],
        threads=256, wgid=2, doc="Weighted MoE token reduction into sub_f32 (zero atomics)",
    )
    A = k.arg
    done = k.label("done")
    col = k.v(); k.i("v_lshlrev_b32", col, 8, k.wgx); k.i("v_add_nc_u32", col, col, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", col, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    # Scalar load cnt = tcnt[wgy]
    tok = k.wgy
    t4 = k.s(); k.i("s_lshl_b32", t4, tok, 2)
    cnt = k.s(); k.i("s_load_b32", cnt, A["tcnt"], t4); k.i("s_waitcnt", "lgkmcnt(0)")
    k.i("s_cmp_eq_u32", cnt, 0); k.br("scc1", done)

    dim4 = k.s(); k.i("s_lshl_b32", dim4, A["dim"], 2)
    lo, hi = k.s(), k.s()
    k.i("s_mul_i32", lo, tok, dim4); k.i("s_mul_hi_u32", hi, tok, dim4)
    sub_b = k.s(2); k.i("s_add_u32", sub_b[0], A["sub"][0], lo); k.i("s_addc_u32", sub_b[1], A["sub"][1], hi)

    coff = k.v(); k.i("v_lshlrev_b32", coff, 2, col)
    acc = k.v(); k.gload(32, acc, coff, sub_b, 0); k.need(acc)

    # Load up to 6 slots from tmap[tok, 0..cnt-1] and tw[tok, 0..cnt-1] (stride 8 = 32 bytes!)
    m_off = k.s(); k.i("s_lshl_b32", m_off, tok, 5)  # tok * 8 * 4
    si = k.s(); k.i("s_mov_b32", si, 0)
    slot_s = k.s(); w_s = k.s(); eo_b = k.s(2); ev = k.v()
    lp, lpe = k.label("rlp"), k.label("rlpe")
    k.place(lp)
    k.i("s_cmp_ge_u32", si, cnt); k.br("scc1", lpe)
    k.i("s_lshl_b32", t4, si, 2); k.i("s_add_u32", t4, m_off, t4)
    k.i("s_load_b32", slot_s, A["tmap"], t4)
    k.i("s_load_b32", w_s, A["tw"], t4)
    k.i("s_waitcnt", "lgkmcnt(0)")
    k.i("s_mul_i32", lo, slot_s, dim4); k.i("s_mul_hi_u32", hi, slot_s, dim4)
    k.i("s_add_u32", eo_b[0], A["eo"][0], lo); k.i("s_addc_u32", eo_b[1], A["eo"][1], hi)
    k.gload(32, ev, coff, eo_b, 0); k.need(ev)
    k.i("v_fma_f32", acc, w_s, ev, acc)
    k.i("s_add_u32", si, si, 1); k.br("", lp)
    k.place(lpe)

    k.gstore(32, coff, acc, sub_b, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()




def k_wmma_mxfp4_gemm_32x128():
    """Fast 32x128x32 4-wave Fused MXFP4 -> BF16 -> WMMA GEMM (14.8 KB LDS -> 4 WG/CU, zero 4x M-padding for cnt=5..64!).
    128 threads = 1 thread per row of B (single b128 load per row!).
    Grid=((N + 127) // 128, (M + 31) // 32, 1), Block=(128, 1, 1)."""
    k = Kernel(
        "k_wmma_mxfp4_gemm_32x128",
        [("a", "p"), ("w", "p"), ("s", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="Fused MXFP4 WMMA 32x128x32 4-wave GEMM (small/med M)",
    )
    A = k.arg
    STRIDE = 80
    tab = k.lds(2048, 8)
    lds_a = k.lds(32 * STRIDE, 16)
    lds_b = k.lds(128 * STRIDE, 16)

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
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)  # 0..1 -> M off 0, 16
    k.i("s_and_b32", wx, wid, 1)   # 0..1 -> N off 0, 64

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 5)  # wgy * 32
    k.i("s_lshl_b32", n0, k.wgx, 7)  # wgx * 128
    k2, kh, ks = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", kh, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)

    # A: 128 threads -> 32 rows x 4 chunks of 16B = 32x32 bf16 in 1 pass
    ra, ca = k.v(), k.v()
    k.i("v_lshrrev_b32", ra, 2, k.tid)
    k.i("v_and_b32", ca, 3, k.tid); k.i("v_lshlrev_b32", ca, 4, ca)
    row_a = k.v(); k.i("v_add_nc_u32", row_a, m0, ra)
    a_off = k.v(); k.i("v_mul_lo_u32", a_off, row_a, k2); k.i("v_add_nc_u32", a_off, a_off, ca)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, ra, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, ca)

    # B: 128 threads = 1 thread per row of B (16B MXFP4 = 32 weights -> 4x b128 = 64B bf16!)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, k.tid)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1)
    k.i("v_min_u32", row_b, row_b, nmax)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, kh)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, k.tid, STRIDE)

    a_ptr = k.s(2); k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
    s_ptr = k.s(2); k.i("s_mov_b32", s_ptr[0], A["s"][0]); k.i("s_mov_b32", s_ptr[1], A["s"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 16 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 64 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    # 4 WMMA accumulators per wave (1x4 = 16x64 = 32 VGPRs)
    C = [k.v(8, align=4) for _ in range(4)]
    for in_ in range(4):
        for j in range(8): k.i("v_mov_b32", C[in_][j], 0.0)

    ga = k.v(4, align=4)
    wb4 = k.v(4, align=4); scv = k.v()
    pk = k.v(4, align=4)
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    lo, hi = k.v(), k.v()
    fa0 = k.v(8, align=4)
    fb0, fb1, fb2, fb3 = k.v(8, align=4), k.v(8, align=4), k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        for j in range(4): k.i("v_mov_b32", ga[j], 0)
        la_sk = k.label("ask32")
        k.i("v_cmp_lt_u32", "vcc_lo", row_a, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", la_sk)
        k.gload(128, ga, a_off, a_ptr, 0)
        k.place(la_sk, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)
        k.gload(128, wb4, w_off, w_ptr, 0, mod="slc")
        k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a_ptr, a_ptr, 64); k.add64(w_ptr, w_ptr, 16); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga)
        k.dstore(128, lds_wa, ga, lds_a)
        k.need(wb4, scv)
        k.i("v_add_nc_u32", scv, 14, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(4):
            for b in range(4):
                if b == 0: k.i("v_and_b32", ta[0], 255, wb4[dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                else: k.i("v_bfe_u32", ta[b], wb4[dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                k.i("v_mul_f32", pairs[b][0], pairs[b][0], scv)
                k.i("v_mul_f32", pairs[b][1], pairs[b][1], scv)
                k.i("v_lshrrev_b32", lo, 16, pairs[b][0])
                k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                k.i("v_or_b32", pk[b], lo, hi)
            k.dstore(128, lds_wb, pk, lds_b + dw * 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff)
            k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff)
            k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff)
            k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.dload(128, fb2[0:4], rb_off, lds_b + 32 * STRIDE + koff)
            k.dload(128, fb2[4:8], rb_off, lds_b + 32 * STRIDE + 16 + koff)
            k.dload(128, fb3[0:4], rb_off, lds_b + 48 * STRIDE + koff)
            k.dload(128, fb3[4:8], rb_off, lds_b + 48 * STRIDE + 16 + koff)
            k.need(fa0, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0], fa0, fb0, C[0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1], fa0, fb1, C[1])
            k.need(fb2, fb3)
            k.i("v_wmma_f32_16x16x16_bf16", C[2], fa0, fb2, C[2])
            k.i("v_wmma_f32_16x16x16_bf16", C[3], fa0, fb3, C[3])

    l_nok = k.label("m32nok")
    k.i("s_cmp_eq_u32", ks, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, ks, 1)
    l_tail = k.label("m32t")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs()
        compute_tile()
        k.barrier()
        store_lds()
        k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw, r_lo = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 4); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 6); k.i("s_add_u32", nw, n0, r_lo)
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    for in_ in range(4):
        k.i("v_add_nc_u32", col_v, nw, l15)
        if in_: k.i("v_add_nc_u32", col_v, in_ * 16, col_v)
        for j in range(8):
            k.i("v_add_nc_u32", row_v, mw, half)
            if j: k.i("v_add_nc_u32", row_v, 2 * j, row_v)
            lst = k.label(f"m32st{in_}_{j}")
            k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
            k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
            k.i("v_mul_lo_u32", c_off, row_v, n4)
            k.i("v_lshlrev_b32", lo, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, lo)
            k.gstore(32, c_off, C[in_][j], A["c"], 0)
            k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_wmma_causal_win_attn():
    """WMMA Tiled Causal Sliding-Window FlashAttention (hd=512, shared KV, online softmax + attn_sink)!
    16 queries x 16 keys per WMMA tile, 4 waves (128 threads, each wave owns 128 dims = 8 WMMAs).
    Grid=(lnh, (M + 15) // 16, 1), Block=(128, 1, 1). ~8x faster than scalar k_causal_win_attn!"""
    from asm import fbits
    LOG2E = 1.4426950408889634
    k = Kernel(
        "k_wmma_causal_win_attn",
        [("q", "p"), ("kv", "p"), ("sink", "p"), ("out", "p"), ("M", "u"), ("lnh", "u"), ("win", "u"), ("scale_bits", "u"), ("kv_off", "u")],
        threads=128, wgid=2, doc="WMMA FlashAttention hd=512 sliding-window + sink",
    )
    A = k.arg
    STR = 1040  # 512 bf16 = 1024B + 16B pad -> zero bank conflicts
    lds_q = k.lds(16 * STR, 16)
    lds_k = k.lds(16 * STR, 16)
    lds_s = k.lds(4 * 256 * 4, 16)  # 4 waves x 16x16 f32
    lds_p = k.lds(16 * 32, 16)      # 16x16 bf16 (512 B)
    lds_m = k.lds(16 * 4, 16)       # m[16]
    lds_l = k.lds(16 * 4, 16)       # l[16]
    lds_a = k.lds(16 * 4, 16)       # alpha[16]

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    h = k.wgx
    q0 = k.s(); k.i("s_lshl_b32", q0, k.wgy, 4)  # wgy * 16

    # Init m[0..15] = -1e30, l[0..15] = 0.0
    li_s = k.label("mli")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", li_s)
    o4 = k.v(); k.i("v_lshlrev_b32", o4, 2, k.tid)
    neg_v = k.v(); k.i("v_mov_b32", neg_v, fbits(-1e30))
    zr_v = k.v(); k.i("v_mov_b32", zr_v, 0.0)
    k.dstore(32, o4, neg_v, lds_m); k.dstore(32, o4, zr_v, lds_l)
    k.place(li_s); k.i("s_mov_b32", "exec_lo", -1)
    k.free(o4, neg_v, zr_v)

    # Load Q[q0..q0+15, h, 0..511] f32 -> bf16 into lds_q!
    # 128 threads: 16 rows x 8 threads/row -> each thread loads 64 floats (16x b128? 8 chunks of 8 floats = 2x b128 -> 1x b128 bf16!)
    # Even simpler: r16 = tid >> 3 (0..15), c8 = tid & 7 (0..7) -> 8 passes of 8 floats (= 16B bf16)!
    r16, c8 = k.v(), k.v()
    k.i("v_lshrrev_b32", r16, 3, k.tid)
    k.i("v_and_b32", c8, 7, k.tid)
    # Q stride per token = lnh * 512 * 4 = lnh << 11
    q_tstr = k.s(); k.i("s_lshl_b32", q_tstr, A["lnh"], 11)
    h_off = k.s(); k.i("s_lshl_b32", h_off, h, 11)
    q_base = k.s(2); k.add64(q_base, A["q"], h_off)
    row_q = k.v(); k.i("v_add_nc_u32", row_q, q0, r16)
    q_roff = k.v(); k.i("v_mul_lo_u32", q_roff, row_q, q_tstr)
    c_f32_off = k.v(); k.i("v_lshlrev_b32", c_f32_off, 5, c8)  # c8 * 8 floats * 4B = c8 * 32B
    k.i("v_add_nc_u32", q_roff, q_roff, c_f32_off)
    q_lds_w = k.v(); k.i("v_mul_lo_u32", q_lds_w, r16, STR)
    c_bf_off = k.v(); k.i("v_lshlrev_b32", c_bf_off, 4, c8)    # c8 * 16B bf16
    k.i("v_add_nc_u32", q_lds_w, q_lds_w, c_bf_off)

    v0, v1, pk = k.v(4, align=4), k.v(4, align=4), k.v(4, align=4)
    lo, hi = k.v(), k.v()
    for p_i in range(8):  # 8 passes * 64 floats/pass = 512 floats!
        for j in range(4): k.i("v_mov_b32", pk[j], 0)
        lq_sk = k.label(f"qsk{p_i}")
        k.i("v_cmp_lt_u32", "vcc_lo", row_q, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lq_sk)
        k.gload(128, v0, q_roff, q_base, p_i * 256)
        k.gload(128, v1, q_roff, q_base, p_i * 256 + 16)
        k.need(v0, v1)
        for j in range(2):
            k.i("v_add_nc_u32", lo, 0x8000, v0[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
            k.i("v_add_nc_u32", hi, 0x8000, v0[2 * j + 1]); k.i("v_and_b32", hi, 0xffff0000, hi)
            k.i("v_or_b32", pk[j], lo, hi)
            k.i("v_add_nc_u32", lo, 0x8000, v1[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
            k.i("v_add_nc_u32", hi, 0x8000, v1[2 * j + 1]); k.i("v_and_b32", hi, 0xffff0000, hi)
            k.i("v_or_b32", pk[2 + j], lo, hi)
        k.place(lq_sk); k.i("s_mov_b32", "exec_lo", -1)
        k.dstore(128, q_lds_w, pk, lds_q + p_i * 128)
    k.barrier()

    # Wave O accumulators: 8 tiles of 16x16 = 16x128 per wave (64 VGPRs!)
    O = [k.v(8, align=4) for _ in range(8)]
    for d_i in range(8):
        for j in range(8): k.i("v_mov_b32", O[d_i][j], 0.0)

    # Wave LDS read offsets for Q/K (wid owns dims wid*128 .. wid*128+127 -> byte off wid*256!)
    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    w_boff = k.s(); k.i("s_lshl_b32", w_boff, wid, 8)  # wid * 256 bytes
    qk_r = k.v(); k.i("v_mul_lo_u32", qk_r, l15, STR); k.i("v_add_nc_u32", qk_r, qk_r, w_boff)
    p_r = k.v(); k.i("v_lshlrev_b32", p_r, 5, l15)      # (lane & 15) * 32 bytes
    # V column read offset for P @ V: col = wid*128 + dk*16 + (lane & 15) -> byte off = wid*256 + l15*2
    v_col_base = k.v(); k.i("v_lshlrev_b32", v_col_base, 1, l15); k.i("v_add_nc_u32", v_col_base, v_col_base, w_boff)

    # Loop bounds with kv_off (0 or 128 halo): query q_idx corresponds to KV index q_idx + kv_off!
    kt = k.s(); kt_end = k.s(); t_s = k.s(); kv_m = k.s()
    k.i("s_add_u32", kv_m, A["M"], A["kv_off"])
    k.i("s_add_u32", t_s, q0, A["kv_off"]); k.i("s_add_u32", t_s, t_s, 1)
    k.i("s_sub_u32", kt, t_s, A["win"])
    l_cl = k.label("kcl")
    k.i("s_cmp_ge_u32", t_s, A["win"]); k.br("scc1", l_cl)
    k.i("s_mov_b32", kt, 0)
    k.place(l_cl)
    k.i("s_add_u32", kt_end, q0, A["kv_off"]); k.i("s_add_u32", kt_end, kt_end, 16)
    k.i("s_min_u32", kt_end, kt_end, kv_m)

    S_acc = k.v(8, align=4)
    fa = k.v(8, align=4); fb = k.v(8, align=4)
    s_wbase = k.s(); k.i("s_lshl_b32", s_wbase, wid, 10)  # wid * 1024 bytes in lds_s
    row_k = k.v(); k_roff = k.v()
    s_off = k.v(); a_v = k.v()

    # Main KV-tile loop!
    lp_k, lp_ke = k.label("kvlp"), k.label("kvlpe")
    k.place(lp_k)
    k.i("s_cmp_ge_u32", kt, kt_end); k.br("scc1", lp_ke)

    # 1. Load KV[kt..kt+15, 0..511] f32 -> bf16 into lds_k!
    k.i("v_add_nc_u32", row_k, kt, r16)
    k.i("v_lshlrev_b32", k_roff, 11, row_k); k.i("v_add_nc_u32", k_roff, k_roff, c_f32_off)
    for p_i in range(8):
        for j in range(4): k.i("v_mov_b32", pk[j], 0)
        lk_sk = k.label(f"ksk{p_i}")
        k.i("v_cmp_lt_u32", "vcc_lo", row_k, kv_m); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lk_sk)
        k.gload(128, v0, k_roff, A["kv"], p_i * 256)
        k.gload(128, v1, k_roff, A["kv"], p_i * 256 + 16)
        k.need(v0, v1)
        for j in range(2):
            k.i("v_add_nc_u32", lo, 0x8000, v0[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
            k.i("v_add_nc_u32", hi, 0x8000, v0[2 * j + 1]); k.i("v_and_b32", hi, 0xffff0000, hi)
            k.i("v_or_b32", pk[j], lo, hi)
            k.i("v_add_nc_u32", lo, 0x8000, v1[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
            k.i("v_add_nc_u32", hi, 0x8000, v1[2 * j + 1]); k.i("v_and_b32", hi, 0xffff0000, hi)
            k.i("v_or_b32", pk[2 + j], lo, hi)
        k.place(lk_sk); k.i("s_mov_b32", "exec_lo", -1)
        k.dstore(128, q_lds_w, pk, lds_k + p_i * 128)
    k.barrier()

    # 2. Q @ K^T (8 WMMAs per wave across its 128 dims!)
    for j in range(8): k.i("v_mov_b32", S_acc[j], 0.0)
    for dk in range(8):
        k.dload(128, fa[0:4], qk_r, lds_q + dk * 32)
        k.dload(128, fa[4:8], qk_r, lds_q + dk * 32 + 16)
        k.dload(128, fb[0:4], qk_r, lds_k + dk * 32)
        k.dload(128, fb[4:8], qk_r, lds_k + dk * 32 + 16)
        k.need(fa, fb)
        k.i("v_wmma_f32_16x16x16_bf16", S_acc, fa, fb, S_acc)
    # Store wave's S_acc[row, col] to lds_s[wid, row, col]
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half)
        k.i("v_lshlrev_b32", s_off, 4, s_off); k.i("v_add_nc_u32", s_off, s_off, l15)
        k.i("v_lshlrev_b32", s_off, 2, s_off); k.i("v_add_nc_u32", s_off, s_off, s_wbase)
        k.dstore(32, s_off, S_acc[j], lds_s)
    k.barrier()

    # 3. Online Softmax by threads 0..15 (1 thread per query row qi = tid!)
    l_sm = k.label("sm_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_sm)
    # Use fa[0..7] and fb[0..7] temporarily to hold the 16 scores s[0..15] for row qi = tid!
    qi = k.tid
    q_pos = k.v(); k.i("v_add_nc_u32", q_pos, q0, qi); k.i("v_add_nc_u32", q_pos, A["kv_off"], q_pos)
    m_old = k.v(); l_old = k.v(); m_new = k.v(); l_blk = k.v()
    k.i("v_lshlrev_b32", s_off, 2, qi)
    k.dload(32, m_old, s_off, lds_m); k.dload(32, l_old, s_off, lds_l); k.need(m_old, l_old)
    k.i("v_mov_b32", m_new, m_old)

    s_row_off = k.v(); k.i("v_lshlrev_b32", s_row_off, 6, qi)  # qi * 16 * 4 = qi * 64B
    sv = [fa[j] for j in range(8)] + [fb[j] for j in range(8)]
    # Sum 4 waves' partial scores for j=0..15 + apply scale & causal+window mask!
    k_pos = k.v(); q_diff = k.v()
    for j in range(16):
        k.dload(32, v0[0], s_row_off, lds_s + j * 4)
        k.dload(32, v0[1], s_row_off, lds_s + 1024 + j * 4)
        k.dload(32, v0[2], s_row_off, lds_s + 2048 + j * 4)
        k.dload(32, v0[3], s_row_off, lds_s + 3072 + j * 4)
        k.need(v0)
        k.i("v_add_f32", sv[j], v0[0], v0[1]); k.i("v_add_f32", lo, v0[2], v0[3]); k.i("v_add_f32", sv[j], sv[j], lo)
        k.i("v_mul_f32", sv[j], sv[j], A["scale_bits"])
        # Mask invalid: k_pos > q_pos OR k_pos >= M OR q_pos - k_pos >= win
        k.i("v_add_nc_u32", k_pos, kt, j)
        k.i("v_sub_nc_u32", q_diff, q_pos, k_pos)
        k.i("v_cmp_le_u32", "vcc_lo", k_pos, q_pos)
        k.i("v_cndmask_b32", sv[j], fbits(-1e30), sv[j], "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", k_pos, kv_m)
        k.i("v_cndmask_b32", sv[j], fbits(-1e30), sv[j], "vcc_lo")
        k.i("v_cmp_lt_u32", "vcc_lo", q_diff, A["win"])
        k.i("v_cndmask_b32", sv[j], fbits(-1e30), sv[j], "vcc_lo")
        k.i("v_max_f32", m_new, m_new, sv[j])

    # alpha = (m_old > -1e29 && m_new > -1e29) ? exp((m_old - m_new) * LOG2E) : 0.0
    k.i("v_sub_f32", a_v, m_old, m_new); k.i("v_mul_f32", a_v, fbits(LOG2E), a_v); k.i("v_exp_f32", a_v, a_v)
    k.i("v_cmp_gt_f32", "vcc_lo", m_old, fbits(-1e29)); k.i("v_cndmask_b32", a_v, 0.0, a_v, "vcc_lo")
    k.i("v_mov_b32", l_blk, 0.0)

    p_row_off = k.v(); k.i("v_lshlrev_b32", p_row_off, 5, qi)  # qi * 32B
    for j in range(16):
        k.i("v_sub_f32", lo, sv[j], m_new); k.i("v_mul_f32", lo, fbits(LOG2E), lo); k.i("v_exp_f32", lo, lo)
        k.i("v_cmp_gt_f32", "vcc_lo", sv[j], fbits(-1e29)); k.i("v_cndmask_b32", sv[j], 0.0, lo, "vcc_lo")
        k.i("v_add_f32", l_blk, l_blk, sv[j])
    # Pack sv[0..15] -> 8 BF16 dwords -> 2x dstore(128) to lds_p!
    for blk2 in range(2):
        for pair_i in range(4):
            jj = blk2 * 8 + pair_i * 2
            k.i("v_add_nc_u32", lo, 0x8000, sv[jj]); k.i("v_lshrrev_b32", lo, 16, lo)
            k.i("v_add_nc_u32", hi, 0x8000, sv[jj + 1]); k.i("v_and_b32", hi, 0xffff0000, hi)
            k.i("v_or_b32", pk[pair_i], lo, hi)
        k.dstore(128, p_row_off, pk, lds_p + blk2 * 16)

    k.i("v_fma_f32", l_old, l_old, a_v, l_blk)
    k.dstore(32, s_off, m_new, lds_m)
    k.dstore(32, s_off, l_old, lds_l)
    k.dstore(32, s_off, a_v, lds_a)
    k.free(q_pos, m_old, l_old, m_new, l_blk, s_row_off, k_pos, q_diff, p_row_off)
    k.place(l_sm); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    # 4. Rescale O[0..7] by alpha[2*j + half]!
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half); k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.dload(32, a_v, s_off, lds_a); k.need(a_v)
        for d_i in range(8):
            k.i("v_mul_f32", O[d_i][j], O[d_i][j], a_v)

    # 5. O[dk] += P[16, 16] @ V[16, wid*128 + dk*16 .. +15]!
    k.dload(128, fa[0:4], p_r, lds_p)
    k.dload(128, fa[4:8], p_r, lds_p + 16)
    k.need(fa)
    for dk in range(8):
        # Load 16 rows of column (wid*128 + dk*16 + l15) from lds_k into fb[0..7] (2 bf16 per dword)!
        for rr in range(8):
            k.i("ds_load_u16", lo, v_col_base, mod=f"offset:{lds_k + (2 * rr) * STR + dk * 32}")
            k.i("ds_load_u16", hi, v_col_base, mod=f"offset:{lds_k + (2 * rr + 1) * STR + dk * 32}")
            k.i("s_waitcnt", "lgkmcnt(0)")
            k.i("v_lshlrev_b32", hi, 16, hi)
            k.i("v_or_b32", fb[rr], lo, hi)
        k.i("v_wmma_f32_16x16x16_bf16", O[dk], fa, fb, O[dk])
    k.barrier()

    k.i("s_add_u32", kt, kt, 16); k.br("", lp_k)
    k.place(lp_ke)

    # Epilogue: fold attn_sink[h] and store O[q0+row, h, wid*128 + dk*16 + l15]!
    s_sink = k.s(); h4 = k.s(); k.i("s_lshl_b32", h4, h, 2)
    k.i("s_load_b32", s_sink, A["sink"], h4); k.i("s_waitcnt", "lgkmcnt(0)")
    out_base = k.s(2); k.add64(out_base, A["out"], h_off)
    w_d0 = k.s(); k.i("s_lshl_b32", w_d0, wid, 7)  # wid * 128
    m_f, l_f, inv_l, o_row, o_off = k.v(), k.v(), k.v(), k.v(), k.v()
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half); k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.dload(32, m_f, s_off, lds_m); k.dload(32, l_f, s_off, lds_l); k.need(m_f, l_f)
        # m_tot = max(m_f, sink); exp_o = exp((m_f - m_tot)*LOG2E); exp_s = exp((sink - m_tot)*LOG2E); inv_l = exp_o / (l_f*exp_o + exp_s)
        k.i("v_max_f32", lo, m_f, s_sink)
        k.i("v_sub_f32", hi, m_f, lo); k.i("v_mul_f32", hi, fbits(LOG2E), hi); k.i("v_exp_f32", hi, hi)
        k.i("v_sub_f32", a_v, s_sink, lo); k.i("v_mul_f32", a_v, fbits(LOG2E), a_v); k.i("v_exp_f32", a_v, a_v)
        k.i("v_fma_f32", a_v, l_f, hi, a_v); k.i("v_rcp_f32", a_v, a_v); k.i("v_mul_f32", inv_l, hi, a_v)
        k.i("v_add_nc_u32", o_row, 2 * j, half); k.i("v_add_nc_u32", o_row, q0, o_row)
        lst = k.label(f"ost{j}")
        k.i("v_cmp_lt_u32", "vcc_lo", o_row, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
        k.i("v_mul_lo_u32", o_off, o_row, q_tstr)
        k.i("v_add_nc_u32", lo, w_d0, l15); k.i("v_lshlrev_b32", lo, 2, lo); k.i("v_add_nc_u32", o_off, o_off, lo)
        for dk in range(8):
            k.i("v_mul_f32", O[dk][j], O[dk][j], inv_l)
            k.gstore(32, o_off, O[dk][j], out_base, dk * 64)
        k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.end()




def k_engram_deq_bf16():
    """GPU Engram FP8S -> BF16 dequantizer: ew[M, 6144] u8 + es[M, 192] u8 -> out[M, 6144] bf16!
    Eliminates ~270 ms of CPU NumPy E4M3[ew] * EXP2[es] in CED prefill!
    Grid=(192, M, 1), Block=(32, 1, 1) -> 1 wave per 32-element scale block."""
    k = Kernel(
        "k_engram_deq_bf16",
        [("ew", "p"), ("es", "p"), ("out", "p"), ("M", "u")],
        threads=32, wgid=2, doc="GPU Engram FP8S -> BF16 dequantizer",
    )
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    # blk = wgy * 192 + wgx
    blk = k.s(); k.i("s_mul_i32", blk, k.wgy, 192); k.i("s_add_u32", blk, blk, k.wgx)
    # Load single scale byte es[blk] (uniform across the 32 lanes!)
    sc_v = k.v(); b_v = k.v(); k.i("v_mov_b32", b_v, blk)
    k.gload(8, sc_v, b_v, A["es"], 0)
    # Load 1 weight byte per lane: ew[blk * 32 + lane]
    woff = k.v(); k.i("s_lshl_b32", blk, blk, 5); k.i("v_add_nc_u32", woff, blk, lane)
    wb = k.v(); k.gload(8, wb, woff, A["ew"], 0)
    k.need(sc_v, wb)
    k.i("v_add_nc_u32", sc_v, 8, sc_v); k.i("v_lshlrev_b32", sc_v, 23, sc_v)
    sgn, mag, fv = k.v(), k.v(), k.v()
    k.i("v_and_b32", sgn, 0x80, wb); k.i("v_lshlrev_b32", sgn, 8, sgn)
    k.i("v_and_b32", mag, 0x7f, wb); k.i("v_lshlrev_b32", mag, 7, mag)
    k.i("v_or_b32", mag, mag, sgn)
    k.i("v_cvt_f32_f16", fv, mag)
    k.i("v_mul_f32", fv, fv, sc_v)
    k.i("v_add_nc_u32", fv, 0x8000, fv); k.i("v_lshrrev_b32", fv, 16, fv)
    # Store 16-bit bf16 at out[blk*32 + lane] (byte off = woff << 1)
    k.i("v_lshlrev_b32", woff, 1, woff)
    k.i("global_store_b16", woff, fv, A["out"])
    k.end()


def k_wmma_fp8_gemm_grp4():
    """1-dispatch Fused Grouped FP8S WMMA for wo_a (log_ groups of 1024x4096 concurrently, ZERO k_fp8_to_bf16 / k_copy_slice2d!).
    A[M, log_*4096] (bf16) @ W_grp[log_, 1024, 4096]^T -> C[M, log_*1024] (f32).
    Grid=(1024//128, M//128, log_), Block=(256, 1, 1). wgz = group index."""
    k = Kernel(
        "k_wmma_fp8_gemm_grp4",
        [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("log_", "u")],
        threads=256, wgid=3, doc="1-dispatch fused grouped FP8S WMMA for wo_a (4 groups parallel)",
    )
    A = k.arg
    STRIDE = 80
    lds_a = k.lds(128 * STRIDE, 16)
    lds_b = k.lds(128 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)
    k.i("s_and_b32", wx, wid, 1)

    grp = k.wgz
    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 7)
    k.i("s_lshl_b32", n0, k.wgx, 7)  # 0..896 within group (1024 rows/grp)
    # Global row in W = grp * 1024 + n0
    gn0 = k.s(); k.i("s_lshl_b32", gn0, grp, 10); k.i("s_add_u32", gn0, gn0, n0)

    # A row stride = log_ * 4096 * 2 bytes = log_ << 13; group col offset = grp * 4096 * 2 = grp << 13
    a_rstr = k.s(); k.i("s_lshl_b32", a_rstr, A["log_"], 13)
    a_gcol = k.s(); k.i("s_lshl_b32", a_gcol, grp, 13)
    # Scale base = w + (log_ * 1024) * 4096 = w + (log_ << 22)
    nk_lo = k.s(); k.i("s_lshl_b32", nk_lo, A["log_"], 22)
    s_ptr = k.s(2); k.add64(s_ptr, A["w"], nk_lo)

    # A loader: 256 threads -> 2 passes of 64 rows x 32 bf16 (clamped to M - 1 - m0)
    l_done = k.label("g4_done")
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", l_done)
    r64, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r64, 2, k.tid)
    k.i("v_and_b32", c16, 3, k.tid); k.i("v_lshlrev_b32", c16, 4, c16)
    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    rt = k.v(); ga_off0, ga_off1 = k.v(), k.v()
    k.i("v_min_u32", rt, r64, mrem); k.i("v_mul_lo_u32", ga_off0, rt, a_rstr); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 64, r64); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, a_rstr); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.free(rt, mrem)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, r64, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, c16)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, a_rstr); k.i("s_mul_hi_u32", r_hi, m0, a_rstr)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)
    k.add64(a0, a0, a_gcol)

    # B FP8S loader: K = 4096 (ks = 128)
    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid)
    k.i("v_and_b32", hb, 1, k.tid)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, gn0, rb)
    w_off = k.v(); k.i("v_lshlrev_b32", w_off, 12, row_b)  # row_b * 4096
    hb16 = k.v(); k.i("v_lshlrev_b32", hb16, 4, hb); k.i("v_add_nc_u32", w_off, w_off, hb16)
    s_off = k.v(); k.i("v_lshlrev_b32", s_off, 7, row_b)   # row_b * 128
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    hb32 = k.v(); k.i("v_lshlrev_b32", hb32, 5, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb32)
    k.free(hb16, hb32)
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE)
    k.i("s_mul_i32", wx_o, wx, 64 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off)
    k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(4)] for _ in range(2)]
    for im in range(2):
        for in_ in range(4):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    wf4 = k.v(4, align=4); scv = k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    b0, b1, sgn, mag, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)
    fb2, fb3 = k.v(8, align=4), k.v(8, align=4)

    def dec(dst_f, src_byte):
        k.i("v_and_b32", sgn, 0x80, src_byte); k.i("v_lshlrev_b32", sgn, 8, sgn)
        k.i("v_and_b32", mag, 0x7f, src_byte); k.i("v_lshlrev_b32", mag, 7, mag)
        k.i("v_or_b32", mag, mag, sgn); k.i("v_cvt_f32_f16", dst_f, mag); k.i("v_mul_f32", dst_f, dst_f, scv)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0); k.gload(128, ga1, ga_off1, a0, 0)
        k.gload(128, wf4, w_off, w_ptr, 0, mod="slc"); k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a0, a0, 64); k.add64(w_ptr, w_ptr, 32); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga0, ga1); k.dstore(128, lds_wa, ga0, lds_a); k.dstore(128, lds_wa, ga1, lds_a + 64 * STRIDE)
        k.need(wf4, scv); k.i("v_add_nc_u32", scv, 8, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(4):
            pk = pk0 if dw < 2 else pk1; pb = (dw & 1) * 2
            for pi in range(2):
                k.i("v_bfe_u32", b0, wf4[dw], pi * 16, 8); k.i("v_bfe_u32", b1, wf4[dw], pi * 16 + 8, 8)
                dec(f0, b0); dec(f1, b1)
                k.i("v_add_nc_u32", f0, 0x8000, f0); k.i("v_lshrrev_b32", f0, 16, f0)
                k.i("v_add_nc_u32", f1, 0x8000, f1); k.i("v_and_b32", f1, 0xffff0000, f1)
                k.i("v_or_b32", pk[pb + pi], f0, f1)
        k.dstore(128, lds_wb, pk0, lds_b); k.dstore(128, lds_wb, pk1, lds_b + 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff); k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff); k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff); k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff); k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.dload(128, fb2[0:4], rb_off, lds_b + 32 * STRIDE + koff); k.dload(128, fb2[4:8], rb_off, lds_b + 32 * STRIDE + 16 + koff)
            k.dload(128, fb3[0:4], rb_off, lds_b + 48 * STRIDE + koff); k.dload(128, fb3[4:8], rb_off, lds_b + 48 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])
            k.need(fb2, fb3)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][2], fa0, fb2, C[0][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][3], fa0, fb3, C[0][3])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][2], fa1, fb2, C[1][2])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][3], fa1, fb3, C[1][3])

    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_mov_b32", iters, 127)  # 4096 / 32 - 1 = 127
    with k.loop(iters):
        issue_gload(); advance_ptrs(); compute_tile(); k.barrier(); store_lds(); k.barrier()
    compute_tile()

    # Store directly into C[row, grp * 1024 + col] (row stride = log_ * 1024 * 4 = log_ << 12)!
    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    c_rstr = k.s(); k.i("s_lshl_b32", c_rstr, A["log_"], 12)
    mw, nw = k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 6); k.i("s_add_u32", nw, gn0, r_lo)  # global col = grp*1024 + n0 + wx*64!
    c_off, row_v, col_v, tmp = k.v(), k.v(), k.v(), k.v()
    k.i("s_mul_i32", r_lo, mw, c_rstr); k.i("s_mul_hi_u32", r_hi, mw, c_rstr)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], A["c"][0], r_lo); k.i("s_addc_u32", cb_w[1], A["c"][1], r_hi)
    row_loc = k.v()
    for im in range(2):
        for in_ in range(4):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, in_ * 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"gst{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, c_rstr)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()


def k_wmma_fp8_gemm_64():
    """64x64x32 4-wave Fused FP8S WMMA for M=128 Decoder layers (4x more WGs -> saturates all 40 CUs!).
    Grid=((N + 63) // 64, (M + 63) // 64, 1), Block=(128, 1, 1)."""
    k = Kernel(
        "k_wmma_fp8_gemm_64",
        [("a", "p"), ("w", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="Fused FP8S WMMA 64x64x32 4-wave GEMM (M=128 Decoder)",
    )
    A = k.arg
    STRIDE = 80
    lds_a = k.lds(64 * STRIDE, 16)
    lds_b = k.lds(64 * STRIDE, 16)

    lane = k.v(); k.lane_ids(lane)
    wid = k.s(); k.wave_id(wid)
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)  # 0..1 -> M off 0, 32
    k.i("s_and_b32", wx, wid, 1)   # 0..1 -> N off 0, 32

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)
    k.i("s_lshl_b32", n0, k.wgx, 6)
    k2, ks = k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)

    nk_lo, nk_hi = k.s(), k.s()
    k.i("s_mul_i32", nk_lo, A["N"], A["K"]); k.i("s_mul_hi_u32", nk_hi, A["N"], A["K"])
    s_ptr = k.s(2); k.i("s_add_u32", s_ptr[0], A["w"][0], nk_lo); k.i("s_addc_u32", s_ptr[1], A["w"][1], nk_hi)

    # A: 128 threads -> 2 passes of 32 rows x 32 bf16 (4 threads/row, clamped to M - 1 - m0)
    l_done = k.label("fp864_done")
    k.i("s_cmp_ge_u32", m0, A["M"]); k.br("scc1", l_done)
    k.i("s_cmp_ge_u32", n0, A["N"]); k.br("scc1", l_done)
    r32, c16 = k.v(), k.v()
    k.i("v_lshrrev_b32", r32, 2, k.tid)
    k.i("v_and_b32", c16, 3, k.tid); k.i("v_lshlrev_b32", c16, 4, c16)
    mrem = k.s(); k.i("s_sub_u32", mrem, A["M"], m0); k.i("s_sub_u32", mrem, mrem, 1)
    rt = k.v(); ga_off0, ga_off1 = k.v(), k.v()
    k.i("v_min_u32", rt, r32, mrem); k.i("v_mul_lo_u32", ga_off0, rt, k2); k.i("v_add_nc_u32", ga_off0, ga_off0, c16)
    k.i("v_add_nc_u32", rt, 32, r32); k.i("v_min_u32", rt, rt, mrem); k.i("v_mul_lo_u32", ga_off1, rt, k2); k.i("v_add_nc_u32", ga_off1, ga_off1, c16)
    k.free(rt, mrem)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, r32, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, c16)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, m0, k2); k.i("s_mul_hi_u32", r_hi, m0, k2)
    a0 = k.s(2); k.i("s_add_u32", a0[0], A["a"][0], r_lo); k.i("s_addc_u32", a0[1], A["a"][1], r_hi)

    # B: 128 threads -> 64 rows x 2 halves of 16 FP8 bytes
    rb, hb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 1, k.tid); k.i("v_and_b32", hb, 1, k.tid)
    row_b = k.v(); k.i("v_add_nc_u32", row_b, n0, rb)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1); k.i("v_min_u32", row_b, row_b, nmax)
    w_off = k.v(); k.i("v_mul_lo_u32", w_off, row_b, A["K"])
    hb16 = k.v(); k.i("v_lshlrev_b32", hb16, 4, hb); k.i("v_add_nc_u32", w_off, w_off, hb16)
    s_off = k.v(); k.i("v_mul_lo_u32", s_off, row_b, ks)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    hb32 = k.v(); k.i("v_lshlrev_b32", hb32, 5, hb); k.i("v_add_nc_u32", lds_wb, lds_wb, hb32)
    k.free(hb16, hb32)
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE); k.i("s_mul_i32", wx_o, wx, 32 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off); k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga0, ga1 = k.v(4, align=4), k.v(4, align=4)
    wf4 = k.v(4, align=4); scv = k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    b0, b1, sgn, mag, f0, f1 = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)

    def dec(dst_f, src_byte):
        k.i("v_and_b32", sgn, 0x80, src_byte); k.i("v_lshlrev_b32", sgn, 8, sgn)
        k.i("v_and_b32", mag, 0x7f, src_byte); k.i("v_lshlrev_b32", mag, 7, mag)
        k.i("v_or_b32", mag, mag, sgn); k.i("v_cvt_f32_f16", dst_f, mag); k.i("v_mul_f32", dst_f, dst_f, scv)

    def issue_gload():
        k.gload(128, ga0, ga_off0, a0, 0); k.gload(128, ga1, ga_off1, a0, 0)
        k.gload(128, wf4, w_off, w_ptr, 0, mod="slc"); k.gload(8, scv, s_off, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a0, a0, 64); k.add64(w_ptr, w_ptr, 32); k.add64(s_ptr, s_ptr, 1)

    def store_lds():
        k.need(ga0, ga1); k.dstore(128, lds_wa, ga0, lds_a); k.dstore(128, lds_wa, ga1, lds_a + 32 * STRIDE)
        k.need(wf4, scv); k.i("v_add_nc_u32", scv, 8, scv); k.i("v_lshlrev_b32", scv, 23, scv)
        for dw in range(4):
            pk = pk0 if dw < 2 else pk1; pb = (dw & 1) * 2
            for pi in range(2):
                k.i("v_bfe_u32", b0, wf4[dw], pi * 16, 8); k.i("v_bfe_u32", b1, wf4[dw], pi * 16 + 8, 8)
                dec(f0, b0); dec(f1, b1)
                k.i("v_add_nc_u32", f0, 0x8000, f0); k.i("v_lshrrev_b32", f0, 16, f0)
                k.i("v_add_nc_u32", f1, 0x8000, f1); k.i("v_and_b32", f1, 0xffff0000, f1)
                k.i("v_or_b32", pk[pb + pi], f0, f1)
        k.dstore(128, lds_wb, pk0, lds_b); k.dstore(128, lds_wb, pk1, lds_b + 16)

    def compute_tile():
        for koff in (0, 32):
            k.dload(128, fa0[0:4], ra_off, lds_a + koff); k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff); k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff); k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff); k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])

    l_nok = k.label("f64nok")
    k.i("s_cmp_eq_u32", ks, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, ks, 1)
    l_tail = k.label("f64t")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs(); compute_tile(); k.barrier(); store_lds(); k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw = k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)
    c_off, row_v, col_v, tmp = k.v(), k.v(), k.v(), k.v()
    k.i("s_mul_i32", r_lo, mw, n4); k.i("s_mul_hi_u32", r_hi, mw, n4)
    cb_w = k.s(2); k.i("s_add_u32", cb_w[0], A["c"][0], r_lo); k.i("s_addc_u32", cb_w[1], A["c"][1], r_hi)
    row_loc = k.v()
    for im in range(2):
        for in_ in range(2):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
            for j in range(8):
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_loc, off_r, half)
                else: k.i("v_mov_b32", row_loc, half)
                k.i("v_add_nc_u32", row_v, mw, row_loc)
                lst = k.label(f"f64st{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_loc, n4)
                k.i("v_lshlrev_b32", tmp, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, tmp)
                k.gstore(32, c_off, C[im][in_][j], cb_w, 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.place(l_done)
    k.end()


def k_wmma_mxfp4_gemm_64x64():
    """64x64x64 4-wave Coalesced Fused MXFP4 WMMA (4 threads/row = 32B coalesced, 2x fewer barriers, 4x WGs for small/med cnt!).
    For cnt=5..64: 2x less wasted M work + 2x more WGs on N (36 WGs for inter=2304, 80 WGs for dim=5120 -> fills 40 CUs!).
    Grid=((N + 63) // 64, (M + 63) // 64, 1), Block=(128, 1, 1). K multiple of 64."""
    k = Kernel(
        "k_wmma_mxfp4_gemm_64x64",
        [("a", "p"), ("w", "p"), ("s", "p"), ("c", "p"), ("M", "u"), ("N", "u"), ("K", "u")],
        threads=128, wgid=2, doc="Coalesced Fused MXFP4 WMMA 64x64x64 4-wave GEMM",
    )
    A = k.arg
    STRIDE = 144  # 64 bf16 = 128B + 16B pad -> zero bank conflicts!
    tab = k.lds(2048, 8)
    lds_a = k.lds(64 * STRIDE, 16)   # 9,216 B
    lds_b = k.lds(64 * STRIDE, 16)   # 9,216 B -> total LDS = 20.5 KB (3 WGs/CU!)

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
    wy, wx = k.s(), k.s()
    k.i("s_lshr_b32", wy, wid, 1)  # 0..1 -> M off 0, 32
    k.i("s_and_b32", wx, wid, 1)   # 0..1 -> N off 0, 32

    m0, n0 = k.s(), k.s()
    k.i("s_lshl_b32", m0, k.wgy, 6)
    k.i("s_lshl_b32", n0, k.wgx, 6)
    k2, kh, ks, k64 = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", k2, A["K"], 1)
    k.i("s_lshr_b32", kh, A["K"], 1)
    k.i("s_lshr_b32", ks, A["K"], 5)
    k.i("s_lshr_b32", k64, A["K"], 6)  # K / 64 iterations!

    # A: 128 threads -> 4 passes of 16 rows x 64 bf16 (8 threads/row x 16B = 128B/row = 100% coalesced!)
    r16, c8 = k.v(), k.v()
    k.i("v_lshrrev_b32", r16, 3, k.tid)  # 0..15
    k.i("v_and_b32", c8, 7, k.tid); k.i("v_lshlrev_b32", c8, 4, c8)  # 0,16..112
    row_a = [k.v() for _ in range(4)]
    a_off = [k.v() for _ in range(4)]
    for p_i in range(4):
        k.i("v_add_nc_u32", row_a[p_i], m0, r16)
        if p_i: k.i("v_add_nc_u32", row_a[p_i], p_i * 16, row_a[p_i])
        k.i("v_mul_lo_u32", a_off[p_i], row_a[p_i], k2); k.i("v_add_nc_u32", a_off[p_i], a_off[p_i], c8)
    lds_wa = k.v(); k.i("v_mul_lo_u32", lds_wa, r16, STRIDE); k.i("v_add_nc_u32", lds_wa, lds_wa, c8)

    # B: 128 threads -> 2 passes of 32 rows x 4 threads/row x 8B (= 32B MXFP4 = 64 weights -> 128B bf16!)
    # 4 threads/row = 32B coalesced per row!
    rb, qb = k.v(), k.v()
    k.i("v_lshrrev_b32", rb, 2, k.tid)  # 0..31
    k.i("v_and_b32", qb, 3, k.tid)      # 0..3 (quarter of 64 weights: 0,1 -> scale block 0; 2,3 -> scale block 1)
    nmax = k.s(); k.i("s_sub_u32", nmax, A["N"], 1)
    row_b0 = k.v(); k.i("v_add_nc_u32", row_b0, n0, rb); k.i("v_min_u32", row_b0, row_b0, nmax)
    row_b1 = k.v(); k.i("v_add_nc_u32", row_b1, 32, row_b0); k.i("v_min_u32", row_b1, row_b1, nmax)
    qb8 = k.v(); k.i("v_lshlrev_b32", qb8, 3, qb)
    qb_blk = k.v(); k.i("v_lshrrev_b32", qb_blk, 1, qb)  # 0 or 1
    w_off0 = k.v(); k.i("v_mul_lo_u32", w_off0, row_b0, kh); k.i("v_add_nc_u32", w_off0, w_off0, qb8)
    w_off1 = k.v(); k.i("v_mul_lo_u32", w_off1, row_b1, kh); k.i("v_add_nc_u32", w_off1, w_off1, qb8)
    s_off0 = k.v(); k.i("v_mul_lo_u32", s_off0, row_b0, ks); k.i("v_add_nc_u32", s_off0, s_off0, qb_blk)
    s_off1 = k.v(); k.i("v_mul_lo_u32", s_off1, row_b1, ks); k.i("v_add_nc_u32", s_off1, s_off1, qb_blk)
    lds_wb = k.v(); k.i("v_mul_lo_u32", lds_wb, rb, STRIDE)
    qb32 = k.v(); k.i("v_lshlrev_b32", qb32, 5, qb); k.i("v_add_nc_u32", lds_wb, lds_wb, qb32)
    k.free(qb8, qb_blk, qb32)

    a_ptr = k.s(2); k.i("s_mov_b32", a_ptr[0], A["a"][0]); k.i("s_mov_b32", a_ptr[1], A["a"][1])
    w_ptr = k.s(2); k.i("s_mov_b32", w_ptr[0], A["w"][0]); k.i("s_mov_b32", w_ptr[1], A["w"][1])
    s_ptr = k.s(2); k.i("s_mov_b32", s_ptr[0], A["s"][0]); k.i("s_mov_b32", s_ptr[1], A["s"][1])

    l15 = k.v(); k.i("v_and_b32", l15, 15, lane)
    ra_off, rb_off = k.v(), k.v()
    wy_o, wx_o = k.s(), k.s()
    k.i("s_mul_i32", wy_o, wy, 32 * STRIDE); k.i("s_mul_i32", wx_o, wx, 32 * STRIDE)
    k.i("v_mul_lo_u32", ra_off, l15, STRIDE)
    k.i("v_add_nc_u32", rb_off, wx_o, ra_off); k.i("v_add_nc_u32", ra_off, wy_o, ra_off)

    C = [[k.v(8, align=4) for _ in range(2)] for _ in range(2)]
    for im in range(2):
        for in_ in range(2):
            for j in range(8): k.i("v_mov_b32", C[im][in_][j], 0.0)

    ga = [k.v(4, align=4) for _ in range(4)]
    wb0, wb1 = k.v(2, align=2), k.v(2, align=2)
    sc0, sc1 = k.v(), k.v()
    pk0, pk1 = k.v(4, align=4), k.v(4, align=4)
    pairs = [k.v(2, align=2) for _ in range(4)]
    ta = [k.v() for _ in range(4)]
    lo, hi = k.v(), k.v()
    fa0, fa1 = k.v(8, align=4), k.v(8, align=4)
    fb0, fb1 = k.v(8, align=4), k.v(8, align=4)

    def issue_gload():
        for p_i in range(4):
            for j in range(4): k.i("v_mov_b32", ga[p_i][j], 0)
            la_sk = k.label(f"a64s{p_i}")
            k.i("v_cmp_lt_u32", "vcc_lo", row_a[p_i], A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", la_sk)
            k.gload(128, ga[p_i], a_off[p_i], a_ptr, 0)
            k.place(la_sk, pending_ok=True); k.i("s_mov_b32", "exec_lo", -1)
        k.gload(64, wb0, w_off0, w_ptr, 0, mod="slc"); k.gload(8, sc0, s_off0, s_ptr, 0, mod="slc")
        k.gload(64, wb1, w_off1, w_ptr, 0, mod="slc"); k.gload(8, sc1, s_off1, s_ptr, 0, mod="slc")

    def advance_ptrs():
        k.add64(a_ptr, a_ptr, 128); k.add64(w_ptr, w_ptr, 32); k.add64(s_ptr, s_ptr, 2)

    def deq_b(wb_r, sc_r, lds_off):
        k.need(wb_r, sc_r)
        k.i("v_add_nc_u32", sc_r, 14, sc_r); k.i("v_lshlrev_b32", sc_r, 23, sc_r)
        for dw in range(2):
            pk = pk0 if dw == 0 else pk1
            for b in range(4):
                if b == 0: k.i("v_and_b32", ta[0], 255, wb_r[dw]); k.i("v_lshlrev_b32", ta[0], 3, ta[0])
                else: k.i("v_bfe_u32", ta[b], wb_r[dw], b * 8, 8); k.i("v_lshlrev_b32", ta[b], 3, ta[b])
                k.dload(64, pairs[b], ta[b], tab)
            k.need(*pairs)
            for b in range(4):
                k.i("v_mul_f32", pairs[b][0], pairs[b][0], sc_r); k.i("v_mul_f32", pairs[b][1], pairs[b][1], sc_r)
                k.i("v_lshrrev_b32", lo, 16, pairs[b][0]); k.i("v_and_b32", hi, 0xffff0000, pairs[b][1])
                k.i("v_or_b32", pk[b], lo, hi)
        k.dstore(128, lds_wb, pk0, lds_off); k.dstore(128, lds_wb, pk1, lds_off + 16)

    def store_lds():
        for p_i in range(4):
            k.need(ga[p_i]); k.dstore(128, lds_wa, ga[p_i], lds_a + p_i * 16 * STRIDE)
        deq_b(wb0, sc0, lds_b)
        deq_b(wb1, sc1, lds_b + 32 * STRIDE)

    def compute_tile():
        for koff in (0, 32, 64, 96):  # 4x 16-bf16 slices = 16 WMMAs per barrier!
            k.dload(128, fa0[0:4], ra_off, lds_a + koff); k.dload(128, fa0[4:8], ra_off, lds_a + 16 + koff)
            k.dload(128, fa1[0:4], ra_off, lds_a + 16 * STRIDE + koff); k.dload(128, fa1[4:8], ra_off, lds_a + 16 * STRIDE + 16 + koff)
            k.dload(128, fb0[0:4], rb_off, lds_b + koff); k.dload(128, fb0[4:8], rb_off, lds_b + 16 + koff)
            k.dload(128, fb1[0:4], rb_off, lds_b + 16 * STRIDE + koff); k.dload(128, fb1[4:8], rb_off, lds_b + 16 * STRIDE + 16 + koff)
            k.need(fa0, fa1, fb0, fb1)
            k.i("v_wmma_f32_16x16x16_bf16", C[0][0], fa0, fb0, C[0][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[0][1], fa0, fb1, C[0][1])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][0], fa1, fb0, C[1][0])
            k.i("v_wmma_f32_16x16x16_bf16", C[1][1], fa1, fb1, C[1][1])

    l_nok = k.label("m64nok")
    k.i("s_cmp_eq_u32", k64, 0); k.br("scc1", l_nok)
    issue_gload(); advance_ptrs(); store_lds(); k.barrier()
    iters = k.s(); k.i("s_sub_u32", iters, k64, 1)
    l_tail = k.label("m64t")
    k.i("s_cmp_eq_u32", iters, 0); k.br("scc1", l_tail)
    with k.loop(iters):
        issue_gload(); advance_ptrs(); compute_tile(); k.barrier(); store_lds(); k.barrier()
    k.place(l_tail)
    compute_tile()
    k.place(l_nok)

    half = k.v(); k.i("v_lshrrev_b32", half, 4, lane)
    n4 = k.s(); k.i("s_lshl_b32", n4, A["N"], 2)
    mw, nw, r_lo = k.s(), k.s(), k.s()
    k.i("s_lshl_b32", r_lo, wy, 5); k.i("s_add_u32", mw, m0, r_lo)
    k.i("s_lshl_b32", r_lo, wx, 5); k.i("s_add_u32", nw, n0, r_lo)
    c_off, row_v, col_v = k.v(), k.v(), k.v()
    for im in range(2):
        for in_ in range(2):
            k.i("v_add_nc_u32", col_v, nw, l15)
            if in_: k.i("v_add_nc_u32", col_v, 16, col_v)
            for j in range(8):
                k.i("v_add_nc_u32", row_v, mw, half)
                off_r = im * 16 + 2 * j
                if off_r: k.i("v_add_nc_u32", row_v, off_r, row_v)
                lst = k.label(f"m64st{im}_{in_}_{j}")
                k.i("v_cmp_lt_u32", "vcc_lo", row_v, A["M"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
                k.i("v_cmp_lt_u32", "vcc_lo", col_v, A["N"]); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", lst)
                k.i("v_mul_lo_u32", c_off, row_v, n4)
                k.i("v_lshlrev_b32", lo, 2, col_v); k.i("v_add_nc_u32", c_off, c_off, lo)
                k.gstore(32, c_off, C[im][in_][j], A["c"], 0)
                k.place(lst); k.i("s_mov_b32", "exec_lo", -1)
    k.end()




def k_bf16_to_f32():
    """Convert BF16 array to F32 (2 elements/thread coalesced). Grid=(ceil(n/512), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_bf16_to_f32", [("src", "p"), ("dst", "p"), ("n", "u")], threads=256, wgid=1, doc="BF16 -> F32")
    A = k.arg
    done = k.label("done")
    base = k.s(); k.i("s_lshl_b32", base, k.wgx, 9)
    lo, hi = k.s(), k.s()
    k.i("s_lshl_b32", lo, k.wgx, 10); k.i("s_lshr_b32", hi, k.wgx, 22)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], lo); k.i("s_addc_u32", sb[1], A["src"][1], hi)
    k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    idx = k.v(); k.i("v_lshlrev_b32", idx, 1, k.tid); k.i("v_add_nc_u32", idx, base, idx)
    idx1 = k.v(); k.i("v_add_nc_u32", idx1, 1, idx)
    soff, doff = k.v(), k.v()
    k.i("v_lshlrev_b32", soff, 2, k.tid); k.i("v_lshlrev_b32", doff, 3, k.tid)

    l_pair = k.label("b2f_pair")
    k.i("v_cmp_lt_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pair)
    w = k.v(); k.gload(32, w, soff, sb, 0); k.need(w)
    out = k.v(2, align=2)
    k.i("v_lshlrev_b32", out[0], 16, w); k.i("v_and_b32", out[1], 0xffff0000, w)
    k.gstore(64, doff, out, db, 0)
    k.place(l_pair); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_cmp_eq_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    w1 = k.v(); k.gload(16, w1, soff, sb, 0); k.need(w1)
    k.i("v_lshlrev_b32", w1, 16, w1)
    k.gstore(32, doff, w1, db, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()


def k_zero_f32():
    """Zero F32 array (4 floats/thread coalesced, 64-bit safe, tail-safe). Grid=(ceil(n/1024), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_zero_f32", [("dst", "p"), ("n", "u")], threads=256, wgid=1, doc="Zero F32 buffer")
    A = k.arg
    done = k.label("done")
    base = k.s(); k.i("s_lshl_b32", base, k.wgx, 10)
    lo, hi = k.s(), k.s()
    k.i("s_lshl_b32", lo, k.wgx, 12); k.i("s_lshr_b32", hi, k.wgx, 20)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    idx = k.v(); k.i("v_lshlrev_b32", idx, 2, k.tid); k.i("v_add_nc_u32", idx, base, idx)
    idx3 = k.v(); k.i("v_add_nc_u32", idx3, 3, idx)
    off = k.v(); k.i("v_lshlrev_b32", off, 4, k.tid)
    z4 = k.v(4, align=4)
    for j in range(4): k.i("v_mov_b32", z4[j], 0)

    l_vec = k.label("z_vec")
    k.i("v_cmp_lt_u32", "vcc_lo", idx3, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_vec)
    k.gstore(128, off, z4, db, 0)
    k.place(l_vec); k.i("s_mov_b32", "exec_lo", -1)

    # Tail elements when n % 4 != 0
    saved_ex = k.s()
    k.i("v_cmp_ge_u32", "vcc_lo", idx3, A["n"]); k.i("s_and_saveexec_b32", saved_ex, "vcc_lo"); k.br("execz", done)
    t_ex = k.s(); k.i("s_mov_b32", t_ex, "exec_lo")
    for j in range(3):
        ltj = k.label(f"zt{j}")
        tidx = k.v(); k.i("v_add_nc_u32", tidx, j, idx)
        k.i("v_cmp_lt_u32", "vcc_lo", tidx, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ltj)
        k.gstore(32, off, z4[0], db, j * 4)
        k.place(ltj); k.i("s_mov_b32", "exec_lo", t_ex); k.free(tidx)
    k.free(saved_ex, t_ex)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1); k.end()




def _emit_wmma_mqa_2kv(name, multi=False):
    """MQA-Head-Tiled Hardware WMMA 2-KV Sparse Attention (50 TFLOP/s v_wmma_f32_16x16x16_bf16!):
    All 16 heads of token t = wgy share ONE load + ONE FP4 dequant of each 16-key tile (16x less DRAM & dequant!).
    Q[16 heads, 128 dims/wave] lives in registers (ZERO lds_q!), total LDS = 21.3 KB (3 WGs/CU by LDS!).
    Supports BOTH F32 window KV (slot < split_at) AND Official DeepSeek-V4.1 FP4 KV (288B/slot, slot >= split_at)!
    Grid = (nh // 16, K, 1), Block = (128, 1, 1) = 4 waves (128 head dims per wave).
    multi=False: win_kv & comp_kv are direct pointers (Prefill + Verify + B=1).
    multi=True:  kv0_ptrs[wgy] & kv1_ptrs[wgy] are per-conversation pointer arrays (Batch B=2..6)."""
    if multi:
        args = [("q", "p"), ("kv0_ptrs", "p"), ("kv1_ptrs", "p"), ("sink", "p"), ("idxs", "p"), ("n_idxs", "p"), ("out", "p"),
                ("nh", "u"), ("idx_stride", "u"), ("split_at", "u"), ("scale_bits", "u")]
    else:
        args = [("q", "p"), ("win_kv", "p"), ("comp_kv", "p"), ("sink", "p"), ("idxs", "p"), ("n_idxs", "p"), ("out", "p"),
                ("nh", "u"), ("idx_stride", "u"), ("split_at", "u"), ("scale_bits", "u")]
    k = Kernel(name, args, threads=128, wgid=2, doc=f"WMMA 16-head MQA 2-KV (F32 win + FP4 comp) sparse attn (multi={multi})")
    A = k.arg
    import struct as _st
    def fbits(x): return _st.unpack("<I", _st.pack("<f", x))[0]
    LOG2E = 1.4426950408889634
    STR = 1040  # 512 BF16 = 1024 B + 16 B pad (16B aligned, avoids bank overlap!) -> 16 * 1040 = 16,640 B!
    lds_k = k.lds(16 * STR, 16)       # 16,512 B: 16 keys x 512 BF16
    lds_s = k.lds(4 * 16 * 16 * 4, 16) # 4,096 B: 4 waves' partial S[16, 16]
    lds_p = k.lds(16 * 16 * 2, 16)    # 512 B: softmax P[16 heads, 16 keys] BF16
    lds_m = k.lds(16 * 4, 16)         # 64 B
    lds_l = k.lds(16 * 4, 16)         # 64 B
    lds_a = k.lds(16 * 4, 16)         # 64 B
    lds_lut = k.lds(16 * 4, 16)       # 64 B: 16-entry E2M1 f32 LUT
    lds_val = k.lds(16 * 4, 16)       # 64 B: slot_v[0..15] for negative-slot softmax masking
    # Total LDS = 21,376 B <= 21,845 B (21.3 KiB -> 3 WGs/CU by LDS!)

    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    wid = k.s(); k.wave_id(wid)
    l15 = k.v(); half = k.v()
    k.i("v_and_b32", l15, 15, lane)
    k.i("v_lshrrev_b32", half, 4, lane)

    # Resolve per-token kv0_p / kv1_p, n_idx, idx_base, q_base, out_base!
    kv0_p, kv1_p = k.s(2), k.s(2)
    if multi:
        b8 = k.s(); k.i("s_lshl_b32", b8, k.wgy, 3)
        k.sload(64, kv0_p, A["kv0_ptrs"], b8)
        k.sload(64, kv1_p, A["kv1_ptrs"], b8)
    else:
        k.i("s_mov_b32", kv0_p[0], A["win_kv"][0]); k.i("s_mov_b32", kv0_p[1], A["win_kv"][1])
        k.i("s_mov_b32", kv1_p[0], A["comp_kv"][0]); k.i("s_mov_b32", kv1_p[1], A["comp_kv"][1])
    n_idx = k.s(); b4 = k.s(); k.i("s_lshl_b32", b4, k.wgy, 2)
    k.sload(32, n_idx, A["n_idxs"], b4)

    # h0 = wgx * 16; token head base = (wgy * nh + h0) * 2048 (64-bit safe!)
    h0 = k.s(); k.i("s_lshl_b32", h0, k.wgx, 4)
    th = k.s(); k.i("s_mul_i32", th, k.wgy, A["nh"]); k.i("s_add_u32", th, th, h0)
    lo_s, hi_s = k.s(), k.s()
    k.i("s_lshl_b32", lo_s, th, 11); k.i("s_lshr_b32", hi_s, th, 21)
    q_base, out_base = k.s(2), k.s(2)
    k.i("s_add_u32", q_base[0], A["q"][0], lo_s); k.i("s_addc_u32", q_base[1], A["q"][1], hi_s)
    k.i("s_add_u32", out_base[0], A["out"][0], lo_s); k.i("s_addc_u32", out_base[1], A["out"][1], hi_s)

    # idx_base = idxs + wgy * idx_stride * 4 (64-bit safe!)
    is4 = k.s(); k.i("s_lshl_b32", is4, A["idx_stride"], 2)
    k.i("s_mul_i32", lo_s, k.wgy, is4); k.i("s_mul_hi_u32", hi_s, k.wgy, is4)
    idx_base = k.s(2)
    k.i("s_add_u32", idx_base[0], A["idxs"][0], lo_s); k.i("s_addc_u32", idx_base[1], A["idxs"][1], hi_s)

    # Init lds_m = -1e30, lds_l = 0.0, lds_lut = E2M1 table (threads 0..15)
    e2m1_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    l_ini = k.label("ini_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ini)
    ioff = k.v(); tv = k.v(); k.i("v_lshlrev_b32", ioff, 2, k.tid)
    k.i("v_mov_b32", tv, fbits(-1e30)); k.dstore(32, ioff, tv, lds_m)
    k.i("v_mov_b32", tv, 0.0); k.dstore(32, ioff, tv, lds_l)
    k.place(l_ini); k.i("s_mov_b32", "exec_lo", -1)
    l_lut = k.label("lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_lut)
    k.i("v_mov_b32", ioff, 0)
    for li, fv in enumerate(e2m1_vals):
        k.i("v_mov_b32", tv, fbits(fv)); k.dstore(32, ioff, tv, lds_lut + li * 4)
    k.place(l_lut); k.i("s_mov_b32", "exec_lo", -1)
    k.free(ioff, tv)

    # 1. Load Q[h0 + l15, wid*128 .. wid*128+127] directly into wave registers Qf[0..7][0..7] (BF16 packed!)
    #    ZERO lds_q! Each wave keeps its 128 dims of 16 heads in 64 VGPRs for the entire KV loop!
    Qf = [k.v(8, align=4) for _ in range(8)]
    O = [k.v(8, align=4) for _ in range(8)]
    for dk in range(8):
        for j in range(8):
            k.i("v_mov_b32", O[dk][j], 0.0)

    w_qbyte = k.s(); k.i("s_lshl_b32", w_qbyte, wid, 9)  # wid * 128 * 4 = wid * 512 B
    q_off = k.v(); k.i("v_lshlrev_b32", q_off, 11, l15); k.i("v_add_nc_u32", q_off, w_qbyte, q_off)
    v0 = k.v(4, align=4); v1 = k.v(4, align=4); lo = k.v(); hi = k.v()
    for dk in range(8):
        # Load 16 f32 -> pack to 8 BF16 u32s in Qf[dk][0..7]!
        for ch in range(2):
            k.gload(128, v0, q_off, q_base, dk * 64 + ch * 32)
            k.gload(128, v1, q_off, q_base, dk * 64 + ch * 32 + 16)
            k.need(v0, v1)
            for j in range(2):
                k.i("v_add_nc_u32", lo, 0x8000, v0[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v0[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", Qf[dk][ch * 4 + j], lo, hi)
                k.i("v_add_nc_u32", lo, 0x8000, v1[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v1[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", Qf[dk][ch * 4 + 2 + j], lo, hi)
    k.free(q_off)

    # Precompute cooperative key-load addresses: 128 threads = 16 keys (kid = tid>>3) x 8 threads/key (sub = tid&7, 64 elems/thread)!
    kid = k.v(); sub = k.v()
    k.i("v_lshrrev_b32", kid, 3, k.tid)    # 0..15 (key in tile)
    k.i("v_and_b32", sub, 7, k.tid)        # 0..7  (64-elem chunk within 512 dims)
    k_lds_w = k.v(); k.i("v_mul_lo_u32", k_lds_w, kid, STR)
    sub128 = k.v(); k.i("v_lshlrev_b32", sub128, 7, sub); k.i("v_add_nc_u32", k_lds_w, k_lds_w, sub128)
    k.free(sub128)
    sub256 = k.v(); k.i("v_lshlrev_b32", sub256, 8, sub)   # sub * 256 B (F32 offset for 64 floats)
    sub32 = k.v(); k.i("v_lshlrev_b32", sub32, 5, sub)     # sub * 32 B (FP4 data offset for 64 nibbles)
    sub4 = k.v(); k.i("v_lshlrev_b32", sub4, 2, sub)       # sub * 4 B (4 E4M3 scale bytes)

    # Wave LDS read bases for K (Q@K^T) and V (P@V)
    w_boff = k.s(); k.i("s_lshl_b32", w_boff, wid, 8)      # wid * 256 B (128 BF16)
    k_r = k.v(); k.i("v_mul_lo_u32", k_r, l15, STR); k.i("v_add_nc_u32", k_r, k_r, w_boff)
    p_r = k.v(); k.i("v_lshlrev_b32", p_r, 5, l15)         # l15 * 32 B
    v_col = k.v(); k.i("v_lshlrev_b32", v_col, 1, l15); k.i("v_add_nc_u32", v_col, v_col, w_boff)
    s_wbase = k.s(); k.i("s_lshl_b32", s_wbase, wid, 10)   # wid * 1024 B

    S_acc = k.v(8, align=4)
    fa = k.v(8, align=4); fb = k.v(8, align=4)
    # Reuse v0, v1, lo, hi, S_acc, fa, fb during cooperative key load to keep VGPRs <= 192!
    kv_ptr = k.v(2, align=2); slot_v = k.v(); t_idx = k.v(); cslot_v = k.v()
    sc4 = k.v(); sc_f = k.v(); sc_n = k.v(); sc_s = k.v(); nib = k.v()
    s_off = k.v(); a_v = k.v()

    k.need(n_idx)
    if multi: k.need(kv0_p, kv1_p)
    k.barrier()

    kt = k.s(); k.i("s_mov_b32", kt, 0)
    lp_k, lp_ke = k.label("kvlp"), k.label("kvlpe")
    k.place(lp_k)
    k.i("s_cmp_ge_u32", kt, n_idx); k.br("scc1", lp_ke)

    # ---- STEP A: Cooperatively load & dequantize 16 keys (kt..kt+15) into lds_k[16, 512 BF16]! ----
    k.i("v_add_nc_u32", t_idx, kt, kid)
    k.i("v_mov_b32", slot_v, -1)
    l_iv = k.label("iv_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", t_idx, n_idx); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_iv)
    k.i("v_lshlrev_b32", s_off, 2, t_idx)
    k.gload(32, slot_v, s_off, idx_base, 0); k.need(slot_v)
    k.place(l_iv); k.i("s_mov_b32", "exec_lo", -1)
    # Record slot_v[0..15] into lds_val so Step C masks negative/OOB slots out of softmax!
    l_sv = k.label("sv_sk")
    k.i("v_and_b32", lo, 7, k.tid)
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lo); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_sv)
    k.i("v_lshlrev_b32", s_off, 2, kid)
    k.dstore(32, s_off, slot_v, lds_val)
    k.place(l_sv); k.i("s_mov_b32", "exec_lo", -1)

    # Zero 8 packed BF16 output regs (fa[0..7] & fb[0..7] hold 32 BF16 = 16 u32s -> wait: do 2 halves of 32 elems!)
    # Actually handle valid window keys (0 <= slot < split_at), valid FP4 keys (slot >= split_at), and OOB (slot < 0)!
    # Write 4 x 16-elem groups (4 x dstore(128) = 64 elems -> 128 B into lds_k)!
    # First zero lds_k slice for OOB slots (only if slot < 0), OR write fa[0..7] for each of 4 groups!
    # Branch 1: F32 window keys (0 <= slot < split_at)
    l_win = k.label("is_win_sk")
    k.i("v_cmp_ge_i32", "vcc_lo", slot_v, 0)
    k.i("v_cmp_lt_u32", "s0", slot_v, A["split_at"])
    k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
    k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_win)
    # 64-bit kv_ptr = kv0_p + slot_v * 2048 + sub256
    k.i("v_lshlrev_b32", lo, 11, slot_v); k.i("v_lshrrev_b32", hi, 21, slot_v)
    k.i("v_add_co_u32", lo, "vcc_lo", lo, sub256); k.i("v_add_co_ci_u32", hi, "vcc_lo", hi, 0, "vcc_lo")
    k.i("v_add_co_u32", kv_ptr[0], "vcc_lo", kv0_p[0], lo)
    k.i("v_add_co_ci_u32", kv_ptr[1], "vcc_lo", kv0_p[1], hi, "vcc_lo")
    for gr in range(4):  # 4 groups of 16 floats = 64 floats -> 8 BF16 u32s = 32 B!
        for ch in range(2):
            k.gload(128, v0, kv_ptr, "off", gr * 64 + ch * 32)
            k.gload(128, v1, kv_ptr, "off", gr * 64 + ch * 32 + 16)
            k.need(v0, v1)
            for j in range(2):
                k.i("v_add_nc_u32", lo, 0x8000, v0[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v0[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", fa[ch * 4 + j], lo, hi)
                k.i("v_add_nc_u32", lo, 0x8000, v1[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v1[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", fa[ch * 4 + 2 + j], lo, hi)
        k.dstore(128, k_lds_w, fa[0:4], lds_k + gr * 32)
        k.dstore(128, k_lds_w, fa[4:8], lds_k + gr * 32 + 16)
    k.place(l_win); k.i("s_mov_b32", "exec_lo", -1)

    # Branch 2: FP4 compressed keys (slot >= split_at, 288 B/slot: 256B E2M1 + 32B E4M3/16!)
    l_cmp = k.label("is_cmp_sk")
    k.i("v_cmp_ge_i32", "vcc_lo", slot_v, 0)
    k.i("v_cmp_ge_u32", "s0", slot_v, A["split_at"])
    k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
    k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_cmp)
    k.i("v_sub_nc_u32", cslot_v, slot_v, A["split_at"])
    # 64-bit base = kv1_p + cslot_v * 288! (288 = 256 + 32 -> exact 64-bit via v_mul_lo/hi_u32!)
    k.i("v_mul_lo_u32", lo, cslot_v, 288); k.i("v_mul_hi_u32", hi, cslot_v, 288)
    k.i("v_add_co_u32", kv_ptr[0], "vcc_lo", kv1_p[0], lo)
    k.i("v_add_co_ci_u32", kv_ptr[1], "vcc_lo", kv1_p[1], hi, "vcc_lo")
    # Load 4 E4M3 scale bytes at kv_ptr + 256 + sub*4 -> sc4, and 32 FP4 bytes at kv_ptr + sub*32 -> fb[0..7]!
    k.i("v_add_co_u32", lo, "vcc_lo", kv_ptr[0], sub4); k.i("v_add_co_ci_u32", hi, "vcc_lo", kv_ptr[1], 0, "vcc_lo")
    k.i("v_mov_b32", S_acc[0], lo); k.i("v_mov_b32", S_acc[1], hi)
    k.gload(32, sc4, S_acc[0:2], "off", 256)
    k.i("v_add_co_u32", kv_ptr[0], "vcc_lo", kv_ptr[0], sub32); k.i("v_add_co_ci_u32", kv_ptr[1], "vcc_lo", kv_ptr[1], 0, "vcc_lo")
    k.gload(128, fb[0:4], kv_ptr, "off", 0)
    k.gload(128, fb[4:8], kv_ptr, "off", 16)
    k.need(sc4, fb)
    for gr in range(4):  # 4 groups of 16 elements (each group = 1 E4M3 scale byte + 2 u32s of nibbles!)
        if gr == 0:
            k.i("v_and_b32", sc_f, 0xFF, sc4)
        else:
            k.i("v_bfe_u32", sc_f, sc4, gr * 8, 8)
        k.i("v_add_nc_u32", sc_n, 0x3C0, sc_f); k.i("v_lshlrev_b32", sc_n, 20, sc_n)
        k.i("v_cvt_f32_u32", sc_s, sc_f); k.i("v_mul_f32", sc_s, sc_s, fbits(2.0 ** -9))
        k.i("v_cmp_ge_u32", "vcc_lo", sc_f, 8)
        k.i("v_cndmask_b32", sc_f, sc_s, sc_n, "vcc_lo")
        # Decode 16 nibbles in fb[gr*2 : gr*2+2] -> batch ALL 8 LUT loads per u32 BEFORE 1 k.need!!
        for u2 in range(2):
            w32 = fb[gr * 2 + u2]
            # Issue all 8 dloads into v0[0..3], v1[0..3] back-to-back (ZERO serialized stalls!)
            for ni in range(4):
                if ni == 0: k.i("v_and_b32", nib, 15, w32)
                else:       k.i("v_bfe_u32", nib, w32, ni * 4, 4)
                k.i("v_lshlrev_b32", nib, 2, nib); k.dload(32, v0[ni], nib, lds_lut)
            for ni in range(4):
                k.i("v_bfe_u32", nib, w32, 16 + ni * 4, 4)
                k.i("v_lshlrev_b32", nib, 2, nib); k.dload(32, v1[ni], nib, lds_lut)
            k.need(v0, v1)
            for ni in range(4):
                k.i("v_mul_f32", v0[ni], v0[ni], sc_f)
                k.i("v_mul_f32", v1[ni], v1[ni], sc_f)
            for j in range(2):
                k.i("v_lshrrev_b32", lo, 16, v0[2 * j]); k.i("v_and_b32", hi, 0xFFFF0000, v0[2 * j + 1])
                k.i("v_or_b32", fa[u2 * 4 + j], hi, lo)
                k.i("v_lshrrev_b32", lo, 16, v1[2 * j]); k.i("v_and_b32", hi, 0xFFFF0000, v1[2 * j + 1])
                k.i("v_or_b32", fa[u2 * 4 + 2 + j], hi, lo)
        k.dstore(128, k_lds_w, fa[0:4], lds_k + gr * 32)
        k.dstore(128, k_lds_w, fa[4:8], lds_k + gr * 32 + 16)
    k.place(l_cmp); k.i("s_mov_b32", "exec_lo", -1)

    # Branch 3: OOB / negative slot -> zero lds_k slice so P @ V never sees NaN!
    l_oob = k.label("is_oob_sk")
    k.i("v_cmp_lt_i32", "vcc_lo", slot_v, 0); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_oob)
    for j in range(4): k.i("v_mov_b32", fa[j], 0)
    for gr in range(4):
        k.dstore(128, k_lds_w, fa[0:4], lds_k + gr * 32)
        k.dstore(128, k_lds_w, fa[0:4], lds_k + gr * 32 + 16)
    k.place(l_oob); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    # ---- STEP B: Q[16 heads, 128 dims] @ K[16 keys, 128 dims]^T (8 WMMAs/wave, ZERO lds_q!) ----
    for j in range(8): k.i("v_mov_b32", S_acc[j], 0.0)
    for dk in range(8):
        k.dload(128, fb[0:4], k_r, lds_k + dk * 32)
        k.dload(128, fb[4:8], k_r, lds_k + dk * 32 + 16)
        k.need(fb)
        k.i("v_wmma_f32_16x16x16_bf16", S_acc, Qf[dk], fb, S_acc)
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half)
        k.i("v_lshlrev_b32", s_off, 4, s_off); k.i("v_add_nc_u32", s_off, s_off, l15)
        k.i("v_lshlrev_b32", s_off, 2, s_off); k.i("v_add_nc_u32", s_off, s_off, s_wbase)
        k.dstore(32, s_off, S_acc[j], lds_s)
    k.barrier()

    # ---- STEP C: Online Softmax by threads 0..15 (1 thread per head hi = tid!) ----
    l_sm = k.label("sm_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_sm)
    qi = k.tid
    m_old, l_old, m_new, l_blk = k.v(), k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", s_off, 2, qi)
    k.dload(32, m_old, s_off, lds_m); k.dload(32, l_old, s_off, lds_l); k.need(m_old, l_old)
    k.i("v_mov_b32", m_new, m_old)

    s_row_off = k.v(); k.i("v_lshlrev_b32", s_row_off, 6, qi)
    sv = [fa[j] for j in range(8)] + [fb[j] for j in range(8)]
    k_pos = k.v()
    z0_s = k.v(); k.i("v_mov_b32", z0_s, 0)
    for j in range(16):
        k.dload(32, v0[0], s_row_off, lds_s + j * 4)
        k.dload(32, v0[1], s_row_off, lds_s + 1024 + j * 4)
        k.dload(32, v0[2], s_row_off, lds_s + 2048 + j * 4)
        k.dload(32, v0[3], s_row_off, lds_s + 3072 + j * 4)
        k.dload(32, k_pos, z0_s, lds_val + j * 4)
        k.need(v0, k_pos)
        k.i("v_add_f32", sv[j], v0[0], v0[1]); k.i("v_add_f32", lo, v0[2], v0[3]); k.i("v_add_f32", sv[j], sv[j], lo)
        k.i("v_mul_f32", sv[j], sv[j], A["scale_bits"])
        k.i("v_cmp_ge_i32", "vcc_lo", k_pos, 0)
        k.i("v_cndmask_b32", sv[j], fbits(-1e30), sv[j], "vcc_lo")
        k.i("v_max_f32", m_new, m_new, sv[j])
    k.free(z0_s)

    # alpha = exp((m_old - m_new) * LOG2E) (0 if m_old <= -1e29 sentinel)
    k.i("v_sub_f32", lo, m_old, m_new); k.i("v_mul_f32", lo, fbits(LOG2E), lo); k.i("v_exp_f32", a_v, lo)
    k.i("v_cmp_gt_f32", "vcc_lo", m_old, fbits(-1e29))
    k.i("v_cndmask_b32", a_v, 0, a_v, "vcc_lo")
    k.dstore(32, s_off, a_v, lds_a)
    k.i("v_mov_b32", l_blk, 0.0)
    p_row_off = k.v(); k.i("v_lshlrev_b32", p_row_off, 5, qi)  # qi * 32 B
    for j in range(0, 16, 2):
        k.i("v_sub_f32", lo, sv[j], m_new); k.i("v_mul_f32", lo, fbits(LOG2E), lo); k.i("v_exp_f32", lo, lo)
        k.i("v_cmp_gt_f32", "vcc_lo", sv[j], fbits(-1e29))
        k.i("v_cndmask_b32", lo, 0, lo, "vcc_lo")
        k.i("v_sub_f32", hi, sv[j + 1], m_new); k.i("v_mul_f32", hi, fbits(LOG2E), hi); k.i("v_exp_f32", hi, hi)
        k.i("v_cmp_gt_f32", "vcc_lo", sv[j + 1], fbits(-1e29))
        k.i("v_cndmask_b32", hi, 0, hi, "vcc_lo")
        k.i("v_add_f32", l_blk, l_blk, lo); k.i("v_add_f32", l_blk, l_blk, hi)
        k.i("v_add_nc_u32", lo, 0x8000, lo); k.i("v_lshrrev_b32", lo, 16, lo)
        k.i("v_add_nc_u32", hi, 0x8000, hi); k.i("v_and_b32", hi, 0xFFFF0000, hi)
        k.i("v_or_b32", lo, lo, hi)
        k.dstore(32, p_row_off, lo, lds_p + j * 2)
    k.i("v_fma_f32", l_old, l_old, a_v, l_blk)
    k.dstore(32, s_off, m_new, lds_m); k.dstore(32, s_off, l_old, lds_l)
    k.free(m_old, l_old, m_new, l_blk, s_row_off, k_pos, p_row_off)
    k.place(l_sm); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    # ---- STEP D: Rescale O *= alpha & O[dk] += P[16, 16] @ V[16, wid*128 + dk*16..+15]! ----
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half); k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.dload(32, a_v, s_off, lds_a); k.need(a_v)
        for d_i in range(8):
            k.i("v_mul_f32", O[d_i][j], O[d_i][j], a_v)

    k.dload(128, fa[0:4], p_r, lds_p)
    k.dload(128, fa[4:8], p_r, lds_p + 16)
    k.need(fa)
    for dk in range(8):
        # Batch 4 pairs of ds_load_u16 at a time into v0/v1 -> 2 waits per dk instead of 8!
        for rr0 in (0, 4):
            for r_i in range(4):
                rr = rr0 + r_i
                k.i("ds_load_u16", v0[r_i], v_col, mod=f"offset:{lds_k + (2 * rr) * STR + dk * 32}")
                k.i("ds_load_u16", v1[r_i], v_col, mod=f"offset:{lds_k + (2 * rr + 1) * STR + dk * 32}")
            k.o("\ts_waitcnt lgkmcnt(0)")
            for r_i in range(4):
                k.i("v_lshl_or_b32", fb[rr0 + r_i], v1[r_i], 16, v0[r_i])
        k.i("v_wmma_f32_16x16x16_bf16", O[dk], fa, fb, O[dk])
    k.barrier()

    k.i("s_add_u32", kt, kt, 16); k.br("", lp_k)
    k.place(lp_ke)

    # ---- EPILOGUE: Fold per-head attn_sink[h0 + hi] & store out[wgy, h0 + hi, wid*128 + dk*16 + l15]! ----
    w_d0 = k.s(); k.i("s_lshl_b32", w_d0, wid, 7)  # wid * 128
    m_f, l_f, inv_l, sk_v, o_off = k.v(), k.v(), k.v(), k.v(), k.v()
    h0_4 = k.s(); k.i("s_lshl_b32", h0_4, h0, 2)
    sk_base = k.s(2); k.add64(sk_base, A["sink"], h0_4)
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half)
        k.i("v_lshlrev_b32", o_off, 11, s_off)  # head row * 2048 B
        k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.dload(32, m_f, s_off, lds_m); k.dload(32, l_f, s_off, lds_l)
        k.gload(32, sk_v, s_off, sk_base, 0)
        k.need(m_f, l_f, sk_v)
        k.i("v_max_f32", lo, m_f, sk_v)
        k.i("v_sub_f32", hi, m_f, lo); k.i("v_mul_f32", hi, fbits(LOG2E), hi); k.i("v_exp_f32", hi, hi)
        k.i("v_sub_f32", a_v, sk_v, lo); k.i("v_mul_f32", a_v, fbits(LOG2E), a_v); k.i("v_exp_f32", a_v, a_v)
        k.i("v_fma_f32", a_v, l_f, hi, a_v); k.i("v_rcp_f32", a_v, a_v); k.i("v_mul_f32", inv_l, hi, a_v)
        k.i("v_add_nc_u32", lo, w_d0, l15); k.i("v_lshlrev_b32", lo, 2, lo); k.i("v_add_nc_u32", o_off, o_off, lo)
        for dk in range(8):
            k.i("v_mul_f32", O[dk][j], O[dk][j], inv_l)
            k.gstore(32, o_off, O[dk][j], out_base, dk * 64)
    k.end()


def k_wmma_mqa_2kv_suite():
    _emit_wmma_mqa_2kv("k_wmma_mqa_2kv_batch", multi=False)
    _emit_wmma_mqa_2kv("k_wmma_mqa_2kv_multi", multi=True)


def k_f32_to_bf16_rn():
    """Convert n floats from src (f32) to dst (bf16 u16) with +0x8000 rounding (bit-exact with k_wmma_mqa_2kv_batch).
    Grid=(ceil(n/512),1,1), Block=(256,1,1)."""
    k = Kernel("k_f32_to_bf16_rn", [("src", "p"), ("dst", "p"), ("n", "u")], threads=256, wgid=1, doc="f32 -> bf16 (+0x8000)")
    A = k.arg
    base = k.s(); k.i("s_lshl_b32", base, k.wgx, 9)
    lo, hi = k.s(), k.s()
    k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], lo); k.i("s_addc_u32", sb[1], A["src"][1], hi)
    k.i("s_lshl_b32", lo, k.wgx, 10); k.i("s_lshr_b32", hi, k.wgx, 22)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    idx = k.v(); k.i("v_lshlrev_b32", idx, 1, k.tid); k.i("v_add_nc_u32", idx, base, idx)
    idx1 = k.v(); k.i("v_add_nc_u32", idx1, 1, idx)
    off8 = k.v(); off4 = k.v()
    k.i("v_lshlrev_b32", off8, 3, k.tid); k.i("v_lshlrev_b32", off4, 2, k.tid)

    l_pair = k.label("pair_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pair)
    v = k.v(2, align=2)
    k.gload(64, v, off8, sb, 0); k.need(v)
    lo_v, hi_v, pk = k.v(), k.v(), k.v()
    k.i("v_add_nc_u32", lo_v, 0x8000, v[0]); k.i("v_lshrrev_b32", lo_v, 16, lo_v)
    k.i("v_add_nc_u32", hi_v, 0x8000, v[1]); k.i("v_and_b32", hi_v, 0xFFFF0000, hi_v)
    k.i("v_or_b32", pk, lo_v, hi_v)
    k.gstore(32, off4, pk, db, 0)
    k.place(l_pair); k.i("s_mov_b32", "exec_lo", -1)

    l_tail = k.label("tail_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"])
    k.i("v_cmp_ge_u32", "s0", idx1, A["n"])
    k.i("s_and_b32", "vcc_lo", "vcc_lo", "s0")
    k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_tail)
    vs = k.v()
    k.gload(32, vs, off8, sb, 0); k.need(vs)
    k.i("v_add_nc_u32", vs, 0x8000, vs); k.i("v_lshrrev_b32", vs, 16, vs)
    k.gstore(16, off4, vs, db, 0)
    k.place(l_tail); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_deq_fp4_512_bf16():
    """Dequantize n_rows of FP4 compressed KV (288 B/row: 256B E2M1 + 32B E4M3/16) -> BF16 (1024 B/row).
    Bit-exact with k_wmma_mqa_2kv_batch! Grid=(n_rows, 1, 1), Block=(32, 1, 1)."""
    import struct as _st
    fbits = lambda x: _st.unpack("<I", _st.pack("<f", float(x)))[0]
    k = Kernel("k_deq_fp4_512_bf16", [("src", "p"), ("dst", "p")], threads=32, wgid=1, doc="FP4 comp_kv (288B) -> BF16 (1024B)")
    A = k.arg
    lds_lut = k.lds(64, 16)
    e2m1_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    l_lut = k.label("lut_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_lut)
    ioff = k.v(); tv = k.v(); k.i("v_mov_b32", ioff, 0)
    for li, fv in enumerate(e2m1_vals):
        k.i("v_mov_b32", tv, fbits(fv)); k.dstore(32, ioff, tv, lds_lut + li * 4)
    k.place(l_lut); k.i("s_mov_b32", "exec_lo", -1)
    k.free(ioff, tv)
    k.o("\ts_waitcnt lgkmcnt(0)")

    lo_s, hi_s = k.s(), k.s()
    k.i("s_mul_i32", lo_s, k.wgx, 288); k.i("s_mul_hi_u32", hi_s, k.wgx, 288)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], lo_s); k.i("s_addc_u32", sb[1], A["src"][1], hi_s)
    k.i("s_lshl_b32", lo_s, k.wgx, 10); k.i("s_lshr_b32", hi_s, k.wgx, 22)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo_s); k.i("s_addc_u32", db[1], A["dst"][1], hi_s)

    off8 = k.v(); off32 = k.v()
    k.i("v_lshlrev_b32", off8, 3, k.tid)
    k.i("v_lshlrev_b32", off32, 5, k.tid)
    sc_b = k.v(); fb = k.v(2, align=2)
    k.gload(8, sc_b, k.tid, sb, 256)
    k.gload(64, fb, off8, sb, 0)
    k.need(sc_b, fb)

    sc_n, sc_s, sc_f = k.v(), k.v(), k.v()
    k.i("v_add_nc_u32", sc_n, 0x3C0, sc_b); k.i("v_lshlrev_b32", sc_n, 20, sc_n)
    k.i("v_cvt_f32_u32", sc_s, sc_b); k.i("v_mul_f32", sc_s, sc_s, fbits(2.0 ** -9))
    k.i("v_cmp_ge_u32", "vcc_lo", sc_b, 8)
    k.i("v_cndmask_b32", sc_f, sc_s, sc_n, "vcc_lo")

    v0 = k.v(4, align=4); v1 = k.v(4, align=4); out8 = k.v(8, align=4)
    nib = k.v(); lo = k.v(); hi = k.v()
    for u2 in range(2):
        w32 = fb[u2]
        for ni in range(4):
            if ni == 0: k.i("v_and_b32", nib, 15, w32)
            else:       k.i("v_bfe_u32", nib, w32, ni * 4, 4)
            k.i("v_lshlrev_b32", nib, 2, nib); k.dload(32, v0[ni], nib, lds_lut)
        for ni in range(4):
            k.i("v_bfe_u32", nib, w32, 16 + ni * 4, 4)
            k.i("v_lshlrev_b32", nib, 2, nib); k.dload(32, v1[ni], nib, lds_lut)
        k.need(v0, v1)
        for ni in range(4):
            k.i("v_mul_f32", v0[ni], v0[ni], sc_f)
            k.i("v_mul_f32", v1[ni], v1[ni], sc_f)
        for j in range(2):
            k.i("v_lshrrev_b32", lo, 16, v0[2 * j]); k.i("v_and_b32", hi, 0xFFFF0000, v0[2 * j + 1])
            k.i("v_or_b32", out8[u2 * 4 + j], hi, lo)
            k.i("v_lshrrev_b32", lo, 16, v1[2 * j]); k.i("v_and_b32", hi, 0xFFFF0000, v1[2 * j + 1])
            k.i("v_or_b32", out8[u2 * 4 + 2 + j], hi, lo)
    k.gstore(128, off32, out8[0:4], db, 0)
    k.gstore(128, off32, out8[4:8], db, 16)
    k.end()


def k_wmma_mqa_bf16_32h():
    """32-Head-per-WG Pre-Dequantized BF16 2-KV Sparse MQA Attention (8 waves = 2 head-groups sharing 1 lds_k!).
    100% BIT-EXACT with k_wmma_mqa_2kv_batch, ZERO FP4 LUT dequant, 2x less KV bandwidth, 2x fewer WGs!
    Grid = (nh // 32, B, 1), Block = (256, 1, 1)."""
    import struct as _st
    fbits = lambda x: _st.unpack("<I", _st.pack("<f", float(x)))[0]
    LOG2E = 1.4426950408889634
    args = [
        ("q", "p"), ("win_bf", "p"), ("comp_bf", "p"), ("sink", "p"),
        ("idxs", "p"), ("n_idxs", "p"), ("out", "p"),
        ("nh", "u"), ("idx_stride", "u"), ("split_at", "u"), ("scale_bits", "u"),
    ]
    k = Kernel("k_wmma_mqa_bf16_32h", args, threads=256, wgid=2,
               doc="32-head/WG BF16 2-KV sparse MQA attention (bit-exact with k_wmma_mqa_2kv_batch)")
    A = k.arg
    STR = 1040  # 512 BF16 = 1024 B + 16 B bank pad
    lds_k   = k.lds(16 * STR, 16)   # 16,640 B (SHARED across all 32 heads!)
    lds_s   = k.lds(2 * 4096, 16)   #  8,192 B (4096 B per 16-head group)
    lds_p   = k.lds(2 * 512, 16)    #  1,024 B (512 B per 16-head group)
    lds_m   = k.lds(2 * 64, 16)     #    128 B
    lds_l   = k.lds(2 * 64, 16)     #    128 B
    lds_a   = k.lds(2 * 64, 16)     #    128 B
    lds_val = k.lds(64, 16)         #     64 B (SHARED)

    wid = k.s(); k.wave_id(wid)
    hg = k.s(); wid4 = k.s()
    k.i("s_lshr_b32", hg, wid, 2)       # 0 or 1 (head-group)
    k.i("s_and_b32", wid4, wid, 3)      # 0..3 (128-dim slice within 512)
    lane = k.v(); k.lane_ids(lane)
    l15 = k.v(); half = k.v()
    k.i("v_and_b32", l15, 15, lane)
    k.i("v_lshrrev_b32", half, 4, lane)

    n_idx = k.s(); b4 = k.s(); k.i("s_lshl_b32", b4, k.wgy, 2)
    k.sload(32, n_idx, A["n_idxs"], b4)

    # h0 = wgx * 32 + hg * 16; token head base = (wgy * nh + h0) * 2048
    h0 = k.s(); tmp_s = k.s()
    k.i("s_lshl_b32", h0, k.wgx, 5)
    k.i("s_lshl_b32", tmp_s, hg, 4)
    k.i("s_add_u32", h0, h0, tmp_s)
    th = k.s(); k.i("s_mul_i32", th, k.wgy, A["nh"]); k.i("s_add_u32", th, th, h0)
    lo_s, hi_s = k.s(), k.s()
    k.i("s_lshl_b32", lo_s, th, 11); k.i("s_lshr_b32", hi_s, th, 21)
    q_base, out_base = k.s(2), k.s(2)
    k.i("s_add_u32", q_base[0], A["q"][0], lo_s); k.i("s_addc_u32", q_base[1], A["q"][1], hi_s)
    k.i("s_add_u32", out_base[0], A["out"][0], lo_s); k.i("s_addc_u32", out_base[1], A["out"][1], hi_s)

    is4 = k.s(); k.i("s_lshl_b32", is4, A["idx_stride"], 2)
    k.i("s_mul_i32", lo_s, k.wgy, is4); k.i("s_mul_hi_u32", hi_s, k.wgy, is4)
    idx_base = k.s(2)
    k.i("s_add_u32", idx_base[0], A["idxs"][0], lo_s); k.i("s_addc_u32", idx_base[1], A["idxs"][1], hi_s)

    # Init lds_m[0..31] = -1e30, lds_l[0..31] = 0.0 (threads 0..31)
    l_ini = k.label("ini_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 32); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ini)
    ioff = k.v(); tv = k.v(); k.i("v_lshlrev_b32", ioff, 2, k.tid)
    k.i("v_mov_b32", tv, fbits(-1e30)); k.dstore(32, ioff, tv, lds_m)
    k.i("v_mov_b32", tv, 0.0); k.dstore(32, ioff, tv, lds_l)
    k.place(l_ini); k.i("s_mov_b32", "exec_lo", -1)
    k.free(ioff, tv)

    # 1. Load Q[h0 + l15, wid4*128 .. +127] into wave registers Qf[0..7][0..7] (+0x8000 BF16 exact!)
    Qf = [k.v(8, align=4) for _ in range(8)]
    O = [k.v(8, align=4) for _ in range(8)]
    for dk in range(8):
        for j in range(8): k.i("v_mov_b32", O[dk][j], 0.0)

    w_qbyte = k.s(); k.i("s_lshl_b32", w_qbyte, wid4, 9)
    q_off = k.v(); k.i("v_lshlrev_b32", q_off, 11, l15); k.i("v_add_nc_u32", q_off, w_qbyte, q_off)
    v0 = k.v(4, align=4); v1 = k.v(4, align=4); lo = k.v(); hi = k.v()
    for dk in range(8):
        for ch in range(2):
            k.gload(128, v0, q_off, q_base, dk * 64 + ch * 32)
            k.gload(128, v1, q_off, q_base, dk * 64 + ch * 32 + 16)
            k.need(v0, v1)
            for j in range(2):
                k.i("v_add_nc_u32", lo, 0x8000, v0[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v0[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", Qf[dk][ch * 4 + j], lo, hi)
                k.i("v_add_nc_u32", lo, 0x8000, v1[2 * j]); k.i("v_lshrrev_b32", lo, 16, lo)
                k.i("v_add_nc_u32", hi, 0x8000, v1[2 * j + 1]); k.i("v_and_b32", hi, 0xFFFF0000, hi)
                k.i("v_or_b32", Qf[dk][ch * 4 + 2 + j], lo, hi)
    k.free(q_off)

    # Cooperative BF16 key-load addresses: 256 threads = 16 keys (kid=tid>>4) x 16 threads/key (sub=tid&15, 64B/thread!)
    kid = k.v(); sub = k.v(); sub64 = k.v()
    k.i("v_lshrrev_b32", kid, 4, k.tid)     # 0..15
    k.i("v_and_b32", sub, 15, k.tid)        # 0..15
    k.i("v_lshlrev_b32", sub64, 6, sub)     # sub * 64 B
    k_lds_w = k.v(); k.i("v_mul_lo_u32", k_lds_w, kid, STR); k.i("v_add_nc_u32", k_lds_w, k_lds_w, sub64)

    # Per-head-group LDS offsets
    hg_m = k.s(); k.i("s_lshl_b32", hg_m, hg, 6)    # hg * 64
    hg_p = k.s(); k.i("s_lshl_b32", hg_p, hg, 9)    # hg * 512
    hg_s = k.s(); k.i("s_lshl_b32", hg_s, hg, 12)   # hg * 4096

    w_boff = k.s(); k.i("s_lshl_b32", w_boff, wid4, 8)      # wid4 * 256 B
    k_r = k.v(); k.i("v_mul_lo_u32", k_r, l15, STR); k.i("v_add_nc_u32", k_r, k_r, w_boff)
    p_r = k.v(); k.i("v_lshlrev_b32", p_r, 5, l15); k.i("v_add_nc_u32", p_r, hg_p, p_r)
    v_col = k.v(); k.i("v_lshlrev_b32", v_col, 1, l15); k.i("v_add_nc_u32", v_col, v_col, w_boff)
    s_wbase = k.s(); k.i("s_lshl_b32", s_wbase, wid4, 10); k.i("s_add_u32", s_wbase, s_wbase, hg_s)

    S_acc = k.v(8, align=4)
    fa = k.v(8, align=4); fb = k.v(8, align=4)
    kv_ptr = k.v(2, align=2); slot_v = k.v(); t_idx = k.v(); eff_s = k.v()
    s_off = k.v(); a_v = k.v()

    k.need(n_idx)
    k.barrier()

    kt = k.s(); k.i("s_mov_b32", kt, 0)
    lp_k, lp_ke = k.label("kvlp"), k.label("kvlpe")
    k.place(lp_k)
    k.i("s_cmp_ge_u32", kt, n_idx); k.br("scc1", lp_ke)

    # ---- STEP A: Cooperatively load 16 pre-dequantized BF16 keys (4 x gload(128) per thread, ZERO dequant!) ----
    k.i("v_add_nc_u32", t_idx, kt, kid)
    k.i("v_mov_b32", slot_v, -1)
    l_iv = k.label("iv_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", t_idx, n_idx); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_iv)
    k.i("v_lshlrev_b32", s_off, 2, t_idx)
    k.gload(32, slot_v, s_off, idx_base, 0); k.need(slot_v)
    k.place(l_iv); k.i("s_mov_b32", "exec_lo", -1)

    l_sv = k.label("sv_sk")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, sub); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_sv)
    k.i("v_lshlrev_b32", s_off, 2, kid)
    k.dstore(32, s_off, slot_v, lds_val)
    k.place(l_sv); k.i("s_mov_b32", "exec_lo", -1)

    # Valid slots (slot_v >= 0): select win_bf vs comp_bf branchlessly, 4 x gload(128) -> 4 x dstore(128)!
    l_val = k.label("val_sk")
    k.i("v_cmp_ge_i32", "vcc_lo", slot_v, 0); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_val)
    k.i("v_sub_nc_u32", eff_s, slot_v, A["split_at"])
    k.i("v_cmp_ge_u32", "vcc_lo", slot_v, A["split_at"])
    k.i("v_cndmask_b32", eff_s, slot_v, eff_s, "vcc_lo")
    k.i("v_mov_b32", lo, A["comp_bf"][0]); k.i("v_mov_b32", hi, A["comp_bf"][1])
    k.i("v_cndmask_b32", kv_ptr[0], A["win_bf"][0], lo, "vcc_lo")
    k.i("v_cndmask_b32", kv_ptr[1], A["win_bf"][1], hi, "vcc_lo")
    k.i("v_lshlrev_b32", lo, 10, eff_s); k.i("v_lshrrev_b32", hi, 22, eff_s)
    k.i("v_add_co_u32", lo, "vcc_lo", lo, sub64); k.i("v_add_co_ci_u32", hi, "vcc_lo", hi, 0, "vcc_lo")
    k.i("v_add_co_u32", kv_ptr[0], "vcc_lo", kv_ptr[0], lo)
    k.i("v_add_co_ci_u32", kv_ptr[1], "vcc_lo", kv_ptr[1], hi, "vcc_lo")
    k.gload(128, fa[0:4], kv_ptr, "off", 0)
    k.gload(128, fa[4:8], kv_ptr, "off", 16)
    k.gload(128, fb[0:4], kv_ptr, "off", 32)
    k.gload(128, fb[4:8], kv_ptr, "off", 48)
    k.need(fa, fb)
    k.dstore(128, k_lds_w, fa[0:4], lds_k + 0)
    k.dstore(128, k_lds_w, fa[4:8], lds_k + 16)
    k.dstore(128, k_lds_w, fb[0:4], lds_k + 32)
    k.dstore(128, k_lds_w, fb[4:8], lds_k + 48)
    k.place(l_val); k.i("s_mov_b32", "exec_lo", -1)

    l_oob = k.label("oob_sk")
    k.i("v_cmp_lt_i32", "vcc_lo", slot_v, 0); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_oob)
    for j in range(4): k.i("v_mov_b32", fa[j], 0)
    k.dstore(128, k_lds_w, fa[0:4], lds_k + 0)
    k.dstore(128, k_lds_w, fa[0:4], lds_k + 16)
    k.dstore(128, k_lds_w, fa[0:4], lds_k + 32)
    k.dstore(128, k_lds_w, fa[0:4], lds_k + 48)
    k.place(l_oob); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    # ---- STEP B: Q[32 heads, 128 dims] @ K[16 keys, 128 dims]^T across all 8 waves! ----
    for j in range(8): k.i("v_mov_b32", S_acc[j], 0.0)
    for dk in range(8):
        k.dload(128, fb[0:4], k_r, lds_k + dk * 32)
        k.dload(128, fb[4:8], k_r, lds_k + dk * 32 + 16)
        k.need(fb)
        k.i("v_wmma_f32_16x16x16_bf16", S_acc, Qf[dk], fb, S_acc)
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half)
        k.i("v_lshlrev_b32", s_off, 4, s_off); k.i("v_add_nc_u32", s_off, s_off, l15)
        k.i("v_lshlrev_b32", s_off, 2, s_off); k.i("v_add_nc_u32", s_off, s_off, s_wbase)
        k.dstore(32, s_off, S_acc[j], lds_s)
    k.barrier()

    # ---- STEP C: Online Softmax for ALL 32 heads in parallel (wave 0: threads 0..31!) ----
    l_sm = k.label("sm_sk")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 32); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_sm)
    qi_all = k.tid
    hg_t = k.v(); qi = k.v()
    k.i("v_lshrrev_b32", hg_t, 4, qi_all)   # 0 or 1
    k.i("v_and_b32", qi, 15, qi_all)        # 0..15
    m_old, l_old, m_new, l_blk = k.v(), k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", s_off, 2, qi_all)
    k.dload(32, m_old, s_off, lds_m); k.dload(32, l_old, s_off, lds_l); k.need(m_old, l_old)
    k.i("v_mov_b32", m_new, m_old)

    s_row_off = k.v(); k.i("v_lshlrev_b32", s_row_off, 6, qi)
    k.i("v_lshlrev_b32", lo, 12, hg_t); k.i("v_add_nc_u32", s_row_off, s_row_off, lo)
    sv = [fa[j] for j in range(8)] + [fb[j] for j in range(8)]
    k_pos = k.v(); z0_s = k.v(); k.i("v_mov_b32", z0_s, 0)
    for j in range(16):
        k.dload(32, v0[0], s_row_off, lds_s + j * 4)
        k.dload(32, v0[1], s_row_off, lds_s + 1024 + j * 4)
        k.dload(32, v0[2], s_row_off, lds_s + 2048 + j * 4)
        k.dload(32, v0[3], s_row_off, lds_s + 3072 + j * 4)
        k.dload(32, k_pos, z0_s, lds_val + j * 4)
        k.need(v0, k_pos)
        k.i("v_add_f32", sv[j], v0[0], v0[1]); k.i("v_add_f32", lo, v0[2], v0[3]); k.i("v_add_f32", sv[j], sv[j], lo)
        k.i("v_mul_f32", sv[j], sv[j], A["scale_bits"])
        k.i("v_cmp_ge_i32", "vcc_lo", k_pos, 0)
        k.i("v_cndmask_b32", sv[j], fbits(-1e30), sv[j], "vcc_lo")
        k.i("v_max_f32", m_new, m_new, sv[j])
    k.free(z0_s)

    k.i("v_sub_f32", lo, m_old, m_new); k.i("v_mul_f32", lo, fbits(LOG2E), lo); k.i("v_exp_f32", a_v, lo)
    k.i("v_cmp_gt_f32", "vcc_lo", m_old, fbits(-1e29))
    k.i("v_cndmask_b32", a_v, 0, a_v, "vcc_lo")
    k.dstore(32, s_off, a_v, lds_a)
    k.i("v_mov_b32", l_blk, 0.0)
    p_row_off = k.v(); k.i("v_lshlrev_b32", p_row_off, 5, qi_all)  # qi_all * 32 B (0..1023!)
    for j in range(0, 16, 2):
        k.i("v_sub_f32", lo, sv[j], m_new); k.i("v_mul_f32", lo, fbits(LOG2E), lo); k.i("v_exp_f32", lo, lo)
        k.i("v_cmp_gt_f32", "vcc_lo", sv[j], fbits(-1e29))
        k.i("v_cndmask_b32", lo, 0, lo, "vcc_lo")
        k.i("v_sub_f32", hi, sv[j + 1], m_new); k.i("v_mul_f32", hi, fbits(LOG2E), hi); k.i("v_exp_f32", hi, hi)
        k.i("v_cmp_gt_f32", "vcc_lo", sv[j + 1], fbits(-1e29))
        k.i("v_cndmask_b32", hi, 0, hi, "vcc_lo")
        k.i("v_add_f32", l_blk, l_blk, lo); k.i("v_add_f32", l_blk, l_blk, hi)
        k.i("v_add_nc_u32", lo, 0x8000, lo); k.i("v_lshrrev_b32", lo, 16, lo)
        k.i("v_add_nc_u32", hi, 0x8000, hi); k.i("v_and_b32", hi, 0xFFFF0000, hi)
        k.i("v_or_b32", lo, lo, hi)
        k.dstore(32, p_row_off, lo, lds_p + j * 2)
    k.i("v_fma_f32", l_old, l_old, a_v, l_blk)
    k.dstore(32, s_off, m_new, lds_m); k.dstore(32, s_off, l_old, lds_l)
    k.free(hg_t, qi, m_old, l_old, m_new, l_blk, s_row_off, k_pos, p_row_off)
    k.place(l_sm); k.i("s_mov_b32", "exec_lo", -1)
    k.barrier()

    # ---- STEP D: Rescale O *= alpha & O[dk] += P[16, 16] @ V[16, wid4*128 + dk*16..+15] across all 8 waves! ----
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half); k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.i("v_add_nc_u32", s_off, hg_m, s_off)
        k.dload(32, a_v, s_off, lds_a); k.need(a_v)
        for d_i in range(8): k.i("v_mul_f32", O[d_i][j], O[d_i][j], a_v)

    k.dload(128, fa[0:4], p_r, lds_p)
    k.dload(128, fa[4:8], p_r, lds_p + 16)
    k.need(fa)
    for dk in range(8):
        for rr0 in (0, 4):
            for r_i in range(4):
                rr = rr0 + r_i
                k.i("ds_load_u16", v0[r_i], v_col, mod=f"offset:{lds_k + (2 * rr) * STR + dk * 32}")
                k.i("ds_load_u16", v1[r_i], v_col, mod=f"offset:{lds_k + (2 * rr + 1) * STR + dk * 32}")
            k.o("\ts_waitcnt lgkmcnt(0)")
            for r_i in range(4):
                k.i("v_lshl_or_b32", fb[rr0 + r_i], v1[r_i], 16, v0[r_i])
        k.i("v_wmma_f32_16x16x16_bf16", O[dk], fa, fb, O[dk])
    k.barrier()

    k.i("s_add_u32", kt, kt, 16); k.br("", lp_k)
    k.place(lp_ke)

    # ---- EPILOGUE: Fold per-head attn_sink[h0 + hi] & store out[wgy, h0 + hi, wid4*128 + dk*16 + l15]! ----
    w_d0 = k.s(); k.i("s_lshl_b32", w_d0, wid4, 7)
    m_f, l_f, inv_l, sk_v, o_off, s_off_m = k.v(), k.v(), k.v(), k.v(), k.v(), k.v()
    h0_4 = k.s(); k.i("s_lshl_b32", h0_4, h0, 2)
    sk_base = k.s(2); k.add64(sk_base, A["sink"], h0_4)
    for j in range(8):
        k.i("v_add_nc_u32", s_off, 2 * j, half)
        k.i("v_lshlrev_b32", o_off, 11, s_off)
        k.i("v_lshlrev_b32", s_off, 2, s_off)
        k.i("v_add_nc_u32", s_off_m, hg_m, s_off)
        k.dload(32, m_f, s_off_m, lds_m); k.dload(32, l_f, s_off_m, lds_l)
        k.gload(32, sk_v, s_off, sk_base, 0)
        k.need(m_f, l_f, sk_v)
        k.i("v_max_f32", lo, m_f, sk_v)
        k.i("v_sub_f32", hi, m_f, lo); k.i("v_mul_f32", hi, fbits(LOG2E), hi); k.i("v_exp_f32", hi, hi)
        k.i("v_sub_f32", a_v, sk_v, lo); k.i("v_mul_f32", a_v, fbits(LOG2E), a_v); k.i("v_exp_f32", a_v, a_v)
        k.i("v_fma_f32", a_v, l_f, hi, a_v); k.i("v_rcp_f32", a_v, a_v); k.i("v_mul_f32", inv_l, hi, a_v)
        k.i("v_add_nc_u32", lo, w_d0, l15); k.i("v_lshlrev_b32", lo, 2, lo); k.i("v_add_nc_u32", o_off, o_off, lo)
        for dk in range(8):
            k.i("v_mul_f32", O[dk][j], O[dk][j], inv_l)
            k.gstore(32, o_off, O[dk][j], out_base, dk * 64)
    k.end()


def build_all():
    k_wmma_bf16_gemm()
    k_wmma_bf16_m64n16()
    k_wmma_mxfp4_gemm_128()
    k_wmma_causal_win_attn()
    k_wmma_fp8_gemm()
    k_engram_gate_batch()
    k_wmma_mqa_2kv_suite()
    k_f32_to_bf16_rn()
    k_deq_fp4_512_bf16()
    k_wmma_mqa_bf16_32h()
    k_reduce_tok_w_f32()
    k_engram_deq_bf16()
    k_wmma_fp8_gemm_64()
    k_wmma_mxfp4_gemm_64x64()
    k_bf16_to_f32()
    k_zero_f32()
    k_f32_to_bf16()
    k_mxfp4_to_bf16()
    k_rope_batch()
    k_causal_win_attn()
    k_vec_ss_batch()
    k_hc_sinkhorn_batch()
    k_hc_batch_pre()
    k_hc_batch_post()
    k_copy_slice2d()
    k_bf16_add_f32()


def k_mxfp4_to_bf16():
    """Dequantize MXFP4 [rows, k//2] u8 + [rows, k//32] E8M0 -> [rows, k] bf16 (u16).
    Grid=(rows, 1, 1), Block=(128, 1, 1). Each thread handles 4 bytes = 8 weights -> 4 u32 bf16x2."""
    k = Kernel("k_mxfp4_to_bf16", [("w", "p"), ("s", "p"), ("out", "p"), ("k", "u")], threads=128, wgid=1, doc="MXFP4 -> BF16")
    A = k.arg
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

    row = k.wgx
    kh, ks, k2 = k.s(), k.s(), k.s()
    k.i("s_lshr_b32", kh, A["k"], 1)
    k.i("s_lshr_b32", ks, A["k"], 5)
    k.i("s_lshl_b32", k2, A["k"], 1)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row, kh); k.i("s_mul_hi_u32", r_hi, row, kh)
    w_base = k.s(2); k.i("s_add_u32", w_base[0], A["w"][0], r_lo); k.i("s_addc_u32", w_base[1], A["w"][1], r_hi)
    k.i("s_mul_i32", r_lo, row, ks); k.i("s_mul_hi_u32", r_hi, row, ks)
    s_base = k.s(2); k.i("s_add_u32", s_base[0], A["s"][0], r_lo); k.i("s_addc_u32", s_base[1], A["s"][1], r_hi)
    k.i("s_mul_i32", r_lo, row, k2); k.i("s_mul_hi_u32", r_hi, row, k2)
    o_base = k.s(2); k.i("s_add_u32", o_base[0], A["out"][0], r_lo); k.i("s_addc_u32", o_base[1], A["out"][1], r_hi)

    # 4 bytes (8 weights) per thread -> 512 bytes (1024 weights) per step
    boff = k.v(); k.i("v_lshlrev_b32", boff, 2, k.tid)
    wv, sc, sblk, ooff, b0, ta = [k.v() for _ in range(6)]
    pair = k.v(2, align=2)
    pack = k.v(4, align=4)
    lp, lpe = k.label("mlp"), k.label("mlpe")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", boff, kh)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.br("execz", lpe)
    k.i("v_lshrrev_b32", sblk, 4, boff)  # 16 bytes = 32 weights = 1 scale
    k.gload(32, wv, boff, w_base, 0); k.gload(8, sc, sblk, s_base, 0); k.need(wv, sc)
    k.i("v_add_nc_u32", sc, 14, sc); k.i("v_lshlrev_b32", sc, 23, sc)
    for b in range(4):
        if b == 0: k.i("v_and_b32", b0, 255, wv)
        else: k.i("v_bfe_u32", b0, wv, b * 8, 8)
        k.i("v_lshlrev_b32", ta, 3, b0); k.dload(64, pair, ta, tab); k.need(pair)
        k.i("v_mul_f32", pair[0], pair[0], sc)
        k.i("v_mul_f32", pair[1], pair[1], sc)
        k.i("v_lshrrev_b32", pair[0], 16, pair[0])
        k.i("v_and_b32", pair[1], 0xffff0000, pair[1])
        k.i("v_or_b32", pack[b], pair[0], pair[1])
    k.i("v_lshlrev_b32", ooff, 2, boff)  # 4 bytes -> 8 bf16 = 16 bytes
    k.gstore(128, ooff, pack, o_base, 0)
    k.i("v_add_nc_u32", boff, 512, boff)
    k.i("s_mov_b32", "exec_lo", -1)
    k.br("", lp)
    k.place(lpe)
    k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_rope_batch():
    """Batched in-place RoPE for [M, n_heads, head_dim]. Grid=(n_heads, M, 1), Block=(32, 1, 1)."""
    k = Kernel(
        "k_rope_batch",
        [("x", "p"), ("cos_tab", "p"), ("sin_tab", "p"), ("n_heads", "u"), ("head_dim", "u"), ("rope_dim", "u"), ("start_pos", "u"), ("inverse", "u")],
        threads=32, wgid=2, doc="batched RoPE (M x n_heads x head_dim)",
    )
    A = k.arg
    # head index across batch = wgy * n_heads + wgx
    s0, s1 = k.s(), k.s()
    k.i("s_mul_i32", s0, k.wgy, A["n_heads"])
    k.i("s_add_u32", s0, s0, k.wgx)
    r_lo, r_hi = k.s(), k.s()
    hd4 = k.s(); k.i("s_lshl_b32", hd4, A["head_dim"], 2)
    k.i("s_mul_i32", r_lo, s0, hd4); k.i("s_mul_hi_u32", r_hi, s0, hd4)
    k.i("s_sub_u32", s1, A["head_dim"], A["rope_dim"]); k.i("s_lshl_b32", s1, s1, 2)
    k.i("s_add_u32", r_lo, r_lo, s1); k.i("s_addc_u32", r_hi, r_hi, 0)
    x_base = k.s(2)
    k.i("s_add_u32", x_base[0], A["x"][0], r_lo)
    k.i("s_addc_u32", x_base[1], A["x"][1], r_hi)

    pos = k.s(); k.i("s_add_u32", pos, A["start_pos"], k.wgy)
    half_r = k.s(); k.i("s_lshr_b32", half_r, A["rope_dim"], 1)
    rstr = k.s(); k.i("s_lshl_b32", rstr, half_r, 2)
    t_lo, t_hi = k.s(), k.s()
    k.i("s_mul_i32", t_lo, pos, rstr); k.i("s_mul_hi_u32", t_hi, pos, rstr)
    c_base, s_base = k.s(2), k.s(2)
    k.i("s_add_u32", c_base[0], A["cos_tab"][0], t_lo); k.i("s_addc_u32", c_base[1], A["cos_tab"][1], t_hi)
    k.i("s_add_u32", s_base[0], A["sin_tab"][0], t_lo); k.i("s_addc_u32", s_base[1], A["sin_tab"][1], t_hi)

    l_done = k.label("rbdone")
    pair = k.v(); k.i("v_and_b32", pair, 31, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", pair, half_r); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_done)
    off8, off4 = k.v(), k.v()
    k.i("v_lshlrev_b32", off8, 3, pair); k.i("v_lshlrev_b32", off4, 2, pair)
    xy = k.v(2); cv, sv = k.v(), k.v()
    k.gload(64, xy, off8, x_base, 0); k.gload(32, cv, off4, c_base, 0); k.gload(32, sv, off4, s_base, 0)
    k.need(xy, cv, sv)
    l_ni = k.label("ni")
    k.i("s_cmp_eq_u32", A["inverse"], 0); k.br("scc1", l_ni)
    k.i("v_xor_b32", sv, 0x80000000, sv)
    k.place(l_ni)
    y = k.v(2); ns = k.v()
    k.i("v_xor_b32", ns, 0x80000000, sv)
    k.i("v_mul_f32", y[0], xy[0], cv); k.i("v_fma_f32", y[0], xy[1], ns, y[0])
    k.i("v_mul_f32", y[1], xy[0], sv); k.i("v_fma_f32", y[1], xy[1], cv, y[1])
    k.gstore(64, off8, y, x_base, 0)
    k.place(l_done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_causal_win_attn():
    """Batched causal sliding-window attention for prefill: Q[M, n_heads, 512], KV[M, 512] -> O[M, n_heads, 512].
    Each token t attends to max(0, t - window + 1) .. t, plus attn_sink[h].
    Grid=(n_heads, M, 1), Block=(128, 1, 1) (4 floats/thread in VGPRs)."""
    from asm import fbits
    LOG2E = 1.4426950408889634
    k = Kernel(
        "k_causal_win_attn",
        [("q", "p"), ("kv", "p"), ("sink", "p"), ("out", "p"), ("n_heads", "u"), ("window", "u"), ("scale_bits", "u")],
        threads=128, wgid=2, doc="batched causal sliding-window attention (head_dim=512)",
    )
    A = k.arg
    lds = k.lds(16, 4)
    lane, wave = k.v(), k.v()
    k.lane_ids(lane, wave)
    sel = k.permsel()

    # Global head slot = wgy * n_heads + wgx, byte offset = slot * 2048
    h_idx = k.s(); k.i("s_mul_i32", h_idx, k.wgy, A["n_heads"]); k.i("s_add_u32", h_idx, h_idx, k.wgx)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_lshl_b32", r_lo, h_idx, 11); k.i("s_lshr_b32", r_hi, h_idx, 21)
    q_base, o_base = k.s(2), k.s(2)
    k.i("s_add_u32", q_base[0], A["q"][0], r_lo); k.i("s_addc_u32", q_base[1], A["q"][1], r_hi)
    k.i("s_add_u32", o_base[0], A["out"][0], r_lo); k.i("s_addc_u32", o_base[1], A["out"][1], r_hi)

    voff = k.v(); k.i("v_lshlrev_b32", voff, 4, k.tid)
    qv, ov, kv = k.v(4, align=4), k.v(4, align=4), k.v(4, align=4)
    k.gload(128, qv, voff, q_base, 0)
    for j in range(4): k.i("v_mov_b32", ov[j], 0.0)
    k.need(qv)

    m_val, l_val = k.v(), k.v()
    k.i("v_mov_b32", m_val, fbits(-1e30)); k.i("v_mov_b32", l_val, 0.0)

    # j_start = max(0, wgy + 1 - window), j_end = wgy + 1
    j_end = k.s(); k.i("s_add_u32", j_end, k.wgy, 1)
    j_s = k.s()
    k.i("s_sub_u32", j_s, j_end, A["window"])
    k.i("s_cmp_lt_u32", j_end, A["window"])
    k.i("s_cselect_b32", j_s, 0, j_s)

    kv_base = k.s(2)
    dot, t, woff = k.v(), k.v(), k.v()
    m_new, alpha, p_val = k.v(), k.v(), k.v()
    w0, w1, w2, w3 = k.v(), k.v(), k.v(), k.v()

    lp, lpe = k.label("wlp"), k.label("wlpe")
    k.place(lp)
    k.i("s_cmp_ge_u32", j_s, j_end); k.br("scc1", lpe)
    k.i("s_lshl_b32", r_lo, j_s, 11); k.i("s_lshr_b32", r_hi, j_s, 21)
    k.i("s_add_u32", kv_base[0], A["kv"][0], r_lo); k.i("s_addc_u32", kv_base[1], A["kv"][1], r_hi)
    k.gload(128, kv, voff, kv_base, 0); k.need(kv)

    k.i("v_mul_f32", dot, qv[0], kv[0])
    k.i("v_fma_f32", dot, qv[1], kv[1], dot)
    k.i("v_fma_f32", dot, qv[2], kv[2], dot)
    k.i("v_fma_f32", dot, qv[3], kv[3], dot)
    k.wave_sum(dot, t, sel)
    lst = k.label("lst")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lst)
    k.i("v_lshlrev_b32", woff, 2, wave); k.dstore(32, woff, dot, lds)
    k.place(lst); k.i("s_mov_b32", "exec_lo", -1); k.barrier()

    k.i("v_mov_b32", woff, 0)
    k.dload(32, w0, woff, lds + 0); k.dload(32, w1, woff, lds + 4)
    k.dload(32, w2, woff, lds + 8); k.dload(32, w3, woff, lds + 12)
    k.need(w0, w1, w2, w3)
    k.i("v_add_f32", dot, w0, w1); k.i("v_add_f32", t, w2, w3); k.i("v_add_f32", dot, dot, t)
    k.i("v_mul_f32", dot, dot, A["scale_bits"])

    k.i("v_max_f32", m_new, m_val, dot)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, dot, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val)
    for j in range(4):
        k.i("v_mul_f32", ov[j], ov[j], alpha); k.i("v_fma_f32", ov[j], p_val, kv[j], ov[j])
    k.i("v_mov_b32", m_val, m_new)
    k.barrier()
    k.i("s_add_u32", j_s, j_s, 1); k.br("", lp)
    k.place(lpe)

    sink_off = k.v(); sink_v = k.v()
    k.i("v_mov_b32", sink_off, k.wgx); k.i("v_lshlrev_b32", sink_off, 2, sink_off)
    k.gload(32, sink_v, sink_off, A["sink"], 0); k.need(sink_v)
    k.i("v_max_f32", m_new, m_val, sink_v)
    k.i("v_sub_f32", t, m_val, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", alpha, t)
    k.i("v_sub_f32", t, sink_v, m_new); k.i("v_mul_f32", t, fbits(LOG2E), t); k.i("v_exp_f32", p_val, t)
    k.i("v_fma_f32", l_val, l_val, alpha, p_val); k.i("v_rcp_f32", l_val, l_val)
    k.i("v_mul_f32", l_val, alpha, l_val)
    for j in range(4): k.i("v_mul_f32", ov[j], ov[j], l_val)
    k.gstore(128, voff, ov, o_base, 0)
    k.end()


def k_vec_ss_batch():
    """out[m] = rsqrt(mean(x[m, 0..n-1]^2) + eps). Grid=(M, 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_vec_ss_batch", [("x", "p"), ("out", "p"), ("n", "u"), ("eps_bits", "u")], threads=256, wgid=1, doc="batched inv_rms")
    A = k.arg
    lds = k.lds(32, 4)
    lane, wave = k.v(), k.v(); k.lane_ids(lane, wave)
    sel = k.permsel()
    n4 = k.s(); k.i("s_lshl_b32", n4, A["n"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, k.wgx, n4); k.i("s_mul_hi_u32", r_hi, k.wgx, n4)
    xb = k.s(2); k.i("s_add_u32", xb[0], A["x"][0], r_lo); k.i("s_addc_u32", xb[1], A["x"][1], r_hi)

    ss, idx, off, t = k.v(), k.v(), k.v(), k.v()
    v4 = k.v(4, align=4)
    k.i("v_mov_b32", ss, 0.0); k.i("v_lshlrev_b32", idx, 2, k.tid)
    lp, lpe = k.label("b1"), k.label("b1e")
    k.place(lp)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lpe)
    k.i("v_lshlrev_b32", off, 2, idx); k.gload(128, v4, off, xb, 0); k.need(v4)
    for j in range(4): k.i("v_fma_f32", ss, v4[j], v4[j], ss)
    k.i("v_add_nc_u32", idx, 1024, idx)
    k.i("s_mov_b32", "exec_lo", -1); k.br("", lp)
    k.place(lpe); k.i("s_mov_b32", "exec_lo", -1)

    k.wave_sum(ss, t, sel)
    ls = k.label("bs")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", ls)
    k.i("v_lshlrev_b32", off, 2, wave); k.dstore(32, off, ss, lds)
    k.place(ls); k.i("s_mov_b32", "exec_lo", -1); k.barrier()
    lr = k.label("br")
    k.i("v_cmp_lt_u32", "vcc_lo", k.tid, 8); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lr)
    k.i("v_lshlrev_b32", off, 2, k.tid); k.dload(32, ss, off, lds); k.need(ss)
    k.place(lr); k.i("s_mov_b32", "exec_lo", -1)
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 8); k.i("v_cndmask_b32", ss, 0.0, ss, "vcc_lo")
    for m in (1, 2, 4):
        k.i("v_mov_b32_dpp", t, ss, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_add_f32", ss, ss, t)
    fn = k.v(); k.i("v_cvt_f32_u32", fn, A["n"]); k.i("v_rcp_f32", t, fn)
    k.i("v_fma_f32", ss, ss, t, A["eps_bits"]); k.i("v_rsq_f32", ss, ss)
    lw = k.label("bw")
    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", lw)
    k.i("s_lshl_b32", r_lo, k.wgx, 2); k.i("v_mov_b32", off, r_lo)
    k.gstore(32, off, ss, A["out"], 0)
    k.place(lw); k.i("s_mov_b32", "exec_lo", -1)
    k.end()


def k_hc_sinkhorn_batch():
    """Batched 1-wave-per-token Sinkhorn-20 (hc=4). Grid=(M, 1, 1), Block=(32, 1, 1)."""
    from asm import fbits
    LOG2E = 1.4426950408889634
    k = Kernel(
        "k_hc_sinkhorn_batch",
        [("mix", "p"), ("rsq", "p"), ("scale", "p"), ("base", "p"), ("pre", "p"), ("post", "p"), ("comb", "p"), ("eps_bits", "u")],
        threads=32, wgid=1, doc="batched GPU Sinkhorn-20 (M tokens)",
    )
    A = k.arg
    lane = k.v(); k.lane_ids(lane)
    m_s = k.wgx
    # Token bases: mix + m*96, rsq + m*4, pre + m*16, post + m*16, comb + m*64
    s0 = k.s()
    mix_b, rsq_b, pre_b, post_b, comb_b = k.s(2), k.s(2), k.s(2), k.s(2), k.s(2)
    k.i("s_mul_i32", s0, m_s, 96); k.add64(mix_b, A["mix"], s0)
    k.i("s_lshl_b32", s0, m_s, 2); k.add64(rsq_b, A["rsq"], s0)
    k.i("s_lshl_b32", s0, m_s, 4); k.add64(pre_b, A["pre"], s0); k.add64(post_b, A["post"], s0)
    k.i("s_lshl_b32", s0, m_s, 6); k.add64(comb_b, A["comb"], s0)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    rsqv = k.v(); sc = k.v(4, align=4)
    k.gload(32, rsqv, z0, rsq_b, 0)
    k.gload(32, sc[0], z0, A["scale"], 0)
    k.gload(32, sc[1], z0, A["scale"], 4)
    k.gload(32, sc[2], z0, A["scale"], 8)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, lane)
    mv, bv, t = k.v(), k.v(), k.v()
    l_ld = k.label("bld")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 24); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_ld)
    k.gload(32, mv, off, mix_b, 0); k.gload(32, bv, off, A["base"], 0); k.need(mv, bv)
    k.place(l_ld); k.i("s_mov_b32", "exec_lo", -1)
    k.need(rsqv, sc[0], sc[1], sc[2])

    l_pre = k.label("bpre")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 4); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pre)
    k.i("v_mul_f32", t, mv, rsqv); k.i("v_fma_f32", t, t, sc[0], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t); k.i("v_exp_f32", t, t); k.i("v_add_f32", t, 1.0, t); k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, A["eps_bits"]); k.gstore(32, off, t, pre_b, 0)
    k.place(l_pre); k.i("s_mov_b32", "exec_lo", -1)

    l_post = k.label("bpost")
    k.i("v_cmp_ge_u32", "vcc_lo", lane, 4); k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 8); k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo"); k.br("execz", l_post)
    k.i("v_mul_f32", t, mv, rsqv); k.i("v_fma_f32", t, t, sc[1], bv)
    k.i("v_mul_f32", t, fbits(-LOG2E), t); k.i("v_exp_f32", t, t); k.i("v_add_f32", t, 1.0, t); k.i("v_rcp_f32", t, t)
    k.i("v_add_f32", t, t, t); poff = k.v(); k.i("v_sub_nc_u32", poff, off, 16); k.gstore(32, poff, t, post_b, 0)
    k.place(l_post); k.i("s_mov_b32", "exec_lo", -1)

    cv = k.v(); off8 = k.v(); k.i("v_add_nc_u32", off8, 32, off)
    l_c = k.label("bc")
    k.i("v_cmp_lt_u32", "vcc_lo", lane, 16); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_c)
    k.gload(32, mv, off8, mix_b, 0); k.gload(32, bv, off8, A["base"], 0); k.need(mv, bv)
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


def k_hc_batch_pre():
    """Batched HC pre: out[m, i] = sum_{c=0..3} pre[m, c] * h[m, c, i]. Grid=(ceil(dim/256), M, 1), Block=(256, 1, 1)."""
    k = Kernel("k_hc_batch_pre", [("h", "p"), ("pre", "p"), ("out", "p"), ("dim", "u")], threads=256, wgid=2, doc="batched HC pre")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    d4 = k.s(); k.i("s_lshl_b32", d4, A["dim"], 2)
    d16 = k.s(); k.i("s_lshl_b32", d16, A["dim"], 4)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, k.wgy, d16); k.i("s_mul_hi_u32", r_hi, k.wgy, d16)
    hb = [k.s(2)]
    k.i("s_add_u32", hb[0][0], A["h"][0], r_lo); k.i("s_addc_u32", hb[0][1], A["h"][1], r_hi)
    for _ in range(3): nb = k.s(2); k.add64(nb, hb[-1], d4); hb.append(nb)

    k.i("s_mul_i32", r_lo, k.wgy, d4); k.i("s_mul_hi_u32", r_hi, k.wgy, d4)
    ob = k.s(2); k.i("s_add_u32", ob[0], A["out"][0], r_lo); k.i("s_addc_u32", ob[1], A["out"][1], r_hi)

    p_off = k.s(); k.i("s_lshl_b32", p_off, k.wgy, 4)
    pb = k.s(2); k.add64(pb, A["pre"], p_off)
    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    pr = k.v(4, align=4); k.gload(128, pr, z0, pb, 0)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = [k.v() for _ in range(4)]
    for c in range(4): k.gload(32, v[c], off, hb[c], 0)
    k.need(pr, *v)
    acc = k.v()
    k.i("v_mul_f32", acc, v[0], pr[0]); k.i("v_fma_f32", acc, v[1], pr[1], acc)
    k.i("v_fma_f32", acc, v[2], pr[2], acc); k.i("v_fma_f32", acc, v[3], pr[3], acc)
    k.gstore(32, off, acc, ob, 0)
    k.place(done)
    k.end()


def k_hc_batch_post():
    """Batched HC post: h_out[m, j, i] = post[m, j]*sub[m, i] + sum_r comb[m, r, j]*h_in[m, r, i].
    Grid=(ceil(dim/256), M, 1), Block=(256, 1, 1)."""
    k = Kernel("k_hc_batch_post", [("sub", "p"), ("h_in", "p"), ("post", "p"), ("comb", "p"), ("h_out", "p"), ("dim", "u")], threads=256, wgid=2, doc="batched HC post")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    d4 = k.s(); k.i("s_lshl_b32", d4, A["dim"], 2)
    d16 = k.s(); k.i("s_lshl_b32", d16, A["dim"], 4)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, k.wgy, d4); k.i("s_mul_hi_u32", r_hi, k.wgy, d4)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["sub"][0], r_lo); k.i("s_addc_u32", sb[1], A["sub"][1], r_hi)

    k.i("s_mul_i32", r_lo, k.wgy, d16); k.i("s_mul_hi_u32", r_hi, k.wgy, d16)
    hi_b = [k.s(2)]; ho_b = [k.s(2)]
    k.i("s_add_u32", hi_b[0][0], A["h_in"][0], r_lo); k.i("s_addc_u32", hi_b[0][1], A["h_in"][1], r_hi)
    k.i("s_add_u32", ho_b[0][0], A["h_out"][0], r_lo); k.i("s_addc_u32", ho_b[0][1], A["h_out"][1], r_hi)
    for _ in range(3):
        b1, b2 = k.s(2), k.s(2); k.add64(b1, hi_b[-1], d4); k.add64(b2, ho_b[-1], d4)
        hi_b.append(b1); ho_b.append(b2)

    p_off = k.s(); k.i("s_lshl_b32", p_off, k.wgy, 4)
    pb = k.s(2); k.add64(pb, A["post"], p_off)
    c_off = k.s(); k.i("s_lshl_b32", c_off, k.wgy, 6)
    cb = k.s(2); k.add64(cb, A["comb"], c_off)

    z0 = k.v(); k.i("v_mov_b32", z0, 0)
    ps = k.v(4, align=4); cm = [k.v(4, align=4) for _ in range(4)]
    k.gload(128, ps, z0, pb, 0)
    for r in range(4): k.gload(128, cm[r], z0, cb, r * 16)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    sv = k.v(); rv = [k.v() for _ in range(4)]
    k.gload(32, sv, off, sb, 0)
    for r in range(4): k.gload(32, rv[r], off, hi_b[r], 0)
    k.need(sv, *rv, ps, *cm)

    acc = k.v()
    for j in range(4):
        k.i("v_mul_f32", acc, sv, ps[j])
        for r in range(4): k.i("v_fma_f32", acc, rv[r], cm[r][j], acc)
        k.gstore(32, off, acc, ho_b[j], 0)
    k.place(done)
    k.end()


def k_copy_slice2d():
    """Copy dst[m, dst_off : dst_off+width] = src[m, src_off : src_off+width] (f32).
    Grid=(ceil(width/256), M, 1), Block=(256, 1, 1)."""
    k = Kernel("k_copy_slice2d", [("src", "p"), ("dst", "p"), ("s_str", "u"), ("d_str", "u"), ("s_off", "u"), ("d_off", "u"), ("width", "u")], threads=256, wgid=2, doc="2D GPU slice copy")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["width"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    s4, d4 = k.s(), k.s()
    k.i("s_lshl_b32", s4, A["s_str"], 2); k.i("s_lshl_b32", d4, A["d_str"], 2)
    r_lo, r_hi, so4, do4 = k.s(), k.s(), k.s(), k.s()
    k.i("s_lshl_b32", so4, A["s_off"], 2); k.i("s_lshl_b32", do4, A["d_off"], 2)
    k.i("s_mul_i32", r_lo, k.wgy, s4); k.i("s_mul_hi_u32", r_hi, k.wgy, s4)
    k.i("s_add_u32", r_lo, r_lo, so4); k.i("s_addc_u32", r_hi, r_hi, 0)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], r_lo); k.i("s_addc_u32", sb[1], A["src"][1], r_hi)

    k.i("s_mul_i32", r_lo, k.wgy, d4); k.i("s_mul_hi_u32", r_hi, k.wgy, d4)
    k.i("s_add_u32", r_lo, r_lo, do4); k.i("s_addc_u32", r_hi, r_hi, 0)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], r_lo); k.i("s_addc_u32", db[1], A["dst"][1], r_hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = k.v(); k.gload(32, v, off, sb, 0); k.need(v); k.gstore(32, off, v, db, 0)
    k.place(done)
    k.end()


def k_gather_rows():
    """dst[m, :] = src[idxs[m], :]. Grid=(ceil(dim/256), cnt, 1), Block=(256, 1, 1)."""
    k = Kernel("k_gather_rows", [("src", "p"), ("idxs", "p"), ("dst", "p"), ("dim", "u")], threads=256, wgid=2, doc="GPU row gather")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    ioff = k.v(); row_v = k.v(); row_s = k.s()
    k.i("v_mov_b32", ioff, k.wgy); k.i("v_lshlrev_b32", ioff, 2, ioff)
    k.gload(32, row_v, ioff, A["idxs"], 0); k.need(row_v)
    k.i("v_readfirstlane_b32", row_s, row_v)

    d4 = k.s(); k.i("s_lshl_b32", d4, A["dim"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, row_s, d4); k.i("s_mul_hi_u32", r_hi, row_s, d4)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], r_lo); k.i("s_addc_u32", sb[1], A["src"][1], r_hi)

    k.i("s_mul_i32", r_lo, k.wgy, d4); k.i("s_mul_hi_u32", r_hi, k.wgy, d4)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], r_lo); k.i("s_addc_u32", db[1], A["dst"][1], r_hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    v = k.v(); k.gload(32, v, off, sb, 0); k.need(v); k.gstore(32, off, v, db, 0)
    k.place(done)
    k.end()


def k_scatter_add_w():
    """dst[idxs[m], :] += weights[m] * src[m, :] (safe when idxs[m] are distinct per expert!).
    Grid=(ceil(dim/256), cnt, 1), Block=(256, 1, 1)."""
    k = Kernel("k_scatter_add_w", [("src", "p"), ("idxs", "p"), ("weights", "p"), ("dst", "p"), ("dim", "u")], threads=256, wgid=2, doc="GPU weighted scatter-add")
    A = k.arg
    done = k.label("done")
    base = k.s(); idx = k.v()
    k.i("s_lshl_b32", base, k.wgx, 8); k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["dim"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)

    ioff = k.v(); row_v = k.v(); wv = k.v(); row_s = k.s()
    k.i("v_mov_b32", ioff, k.wgy); k.i("v_lshlrev_b32", ioff, 2, ioff)
    k.gload(32, row_v, ioff, A["idxs"], 0)
    k.gload(32, wv, ioff, A["weights"], 0)
    k.need(row_v, wv)
    k.i("v_readfirstlane_b32", row_s, row_v)

    d4 = k.s(); k.i("s_lshl_b32", d4, A["dim"], 2)
    r_lo, r_hi = k.s(), k.s()
    k.i("s_mul_i32", r_lo, k.wgy, d4); k.i("s_mul_hi_u32", r_hi, k.wgy, d4)
    sb = k.s(2); k.i("s_add_u32", sb[0], A["src"][0], r_lo); k.i("s_addc_u32", sb[1], A["src"][1], r_hi)

    k.i("s_mul_i32", r_lo, row_s, d4); k.i("s_mul_hi_u32", r_hi, row_s, d4)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], r_lo); k.i("s_addc_u32", db[1], A["dst"][1], r_hi)

    off = k.v(); k.i("v_lshlrev_b32", off, 2, idx)
    sv, dv = k.v(), k.v()
    k.gload(32, sv, off, sb, 0); k.gload(32, dv, off, db, 0); k.need(sv, dv)
    k.i("v_fma_f32", dv, sv, wv, dv)
    k.gstore(32, off, dv, db, 0)
    k.place(done)
    k.end()


def k_bf16_add_f32():
    """dst_f32[i] = bf16_to_f32(a_bf16[i]) + bf16_to_f32(b_bf16[i]). Grid=(ceil(n/512), 1, 1), Block=(256, 1, 1)."""
    k = Kernel("k_bf16_add_f32", [("a", "p"), ("b", "p"), ("dst", "p"), ("n", "u")], threads=256, wgid=1, doc="add two bf16 arrays into f32")
    A = k.arg
    done = k.label("done")
    base = k.s(); k.i("s_lshl_b32", base, k.wgx, 9)
    lo, hi = k.s(), k.s()
    k.i("s_lshl_b32", lo, k.wgx, 10); k.i("s_lshr_b32", hi, k.wgx, 22)
    ab = k.s(2); k.i("s_add_u32", ab[0], A["a"][0], lo); k.i("s_addc_u32", ab[1], A["a"][1], hi)
    bb = k.s(2); k.i("s_add_u32", bb[0], A["b"][0], lo); k.i("s_addc_u32", bb[1], A["b"][1], hi)
    k.i("s_lshl_b32", lo, k.wgx, 11); k.i("s_lshr_b32", hi, k.wgx, 21)
    db = k.s(2); k.i("s_add_u32", db[0], A["dst"][0], lo); k.i("s_addc_u32", db[1], A["dst"][1], hi)

    idx = k.v(); k.i("v_lshlrev_b32", idx, 1, k.tid); k.i("v_add_nc_u32", idx, base, idx)
    idx1 = k.v(); k.i("v_add_nc_u32", idx1, 1, idx)
    off4, off8 = k.v(), k.v()
    k.i("v_lshlrev_b32", off4, 2, k.tid); k.i("v_lshlrev_b32", off8, 3, k.tid)

    l_pair = k.label("ba_pair")
    k.i("v_cmp_lt_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", l_pair)
    av, bv = k.v(), k.v()
    k.gload(32, av, off4, ab, 0); k.gload(32, bv, off4, bb, 0); k.need(av, bv)
    a0, a1, b0, b1 = k.v(), k.v(), k.v(), k.v()
    k.i("v_lshlrev_b32", a0, 16, av); k.i("v_and_b32", a1, 0xffff0000, av)
    k.i("v_lshlrev_b32", b0, 16, bv); k.i("v_and_b32", b1, 0xffff0000, bv)
    out = k.v(2, align=2)
    k.i("v_add_f32", out[0], a0, b0); k.i("v_add_f32", out[1], a1, b1)
    k.gstore(64, off8, out, db, 0)
    k.place(l_pair); k.i("s_mov_b32", "exec_lo", -1)

    k.i("v_cmp_eq_u32", "vcc_lo", idx1, A["n"]); k.i("s_and_saveexec_b32", "s0", "vcc_lo"); k.br("execz", done)
    av1, bv1 = k.v(), k.v()
    k.gload(16, av1, off4, ab, 0); k.gload(16, bv1, off4, bb, 0); k.need(av1, bv1)
    k.i("v_lshlrev_b32", av1, 16, av1); k.i("v_lshlrev_b32", bv1, 16, bv1)
    k.i("v_add_f32", av1, av1, bv1)
    k.gstore(32, off8, av1, db, 0)
    k.place(done); k.i("s_mov_b32", "exec_lo", -1)
    k.end()
