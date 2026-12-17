#!/usr/bin/env python3
"""Minimal gfx1151 Forge assembly kernels for Altas self-tests (zero HIP)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asm
from asm import Kernel, fbits


def k_empty():
    """Empty 1-wave kernel for dispatch latency tests."""
    k = Kernel("k_empty", [], threads=32, wgid=0, doc="empty kernel")
    k.end()


def k_fill():
    """out[i] = v + i for i < n (256 threads/block)."""
    k = Kernel("k_fill", [("out", "p"), ("v", "u"), ("n", "u")], threads=256, wgid=1, doc="fill u32 array")
    A = k.arg
    done = k.label("done")
    idx = k.v()
    val = k.v()
    off = k.v(2)
    base = k.s()

    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("s_cbranch_execz", done)

    k.i("v_add_nc_u32", val, A["v"], idx)
    k.i("v_lshlrev_b32", off[0], 2, idx)
    k.i("v_lshrrev_b32", off[1], 30, idx)
    k.i("v_add_co_u32", off[0], "vcc_lo", A["out"][0], off[0])
    k.i("v_add_co_ci_u32", off[1], "vcc_lo", A["out"][1], off[1], "vcc_lo")
    k.gstore(32, off, val)

    k.place(done)
    k.end()


def k_inc():
    """p[i] += 1 for i < n (256 threads/block)."""
    k = Kernel("k_inc", [("p", "p"), ("n", "u")], threads=256, wgid=1, doc="increment u32 array")
    A = k.arg
    done = k.label("done")
    idx = k.v()
    val = k.v()
    off = k.v(2)
    base = k.s()

    k.i("s_lshl_b32", base, k.wgx, 8)
    k.i("v_add_nc_u32", idx, base, k.tid)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, A["n"])
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("s_cbranch_execz", done)

    k.i("v_lshlrev_b32", off[0], 2, idx)
    k.i("v_lshrrev_b32", off[1], 30, idx)
    k.i("v_add_co_u32", off[0], "vcc_lo", A["p"][0], off[0])
    k.i("v_add_co_ci_u32", off[1], "vcc_lo", A["p"][1], off[1], "vcc_lo")
    k.gload(32, val, off)
    k.need(val)
    k.i("v_add_nc_u32", val, 1, val)
    k.gstore(32, off, val)

    k.place(done)
    k.end()


def k_chain_inc():
    """Dependent-kernel ordering test: busy-loop then out[0] = in[0] + 1.0f."""
    k = Kernel("k_chain_inc", [("src", "p"), ("dst", "p")], threads=32, wgid=0, doc="chain ordering test")
    A = k.arg
    done = k.label("done")
    loop = k.label("loop")

    k.i("v_cmp_eq_u32", "vcc_lo", 0, k.tid)
    k.i("s_and_saveexec_b32", "s0", "vcc_lo")
    k.i("s_cbranch_execz", done)

    zero = k.v()
    val = k.v()
    acc = k.v()
    k.i("v_mov_b32", zero, 0)
    k.gload(32, val, zero, A["src"], 0)
    k.need(val)
    k.i("v_mov_b32", acc, val)

    cnt = k.s()
    k.i("s_mov_b32", cnt, 40000)
    k.place(loop)
    k.i("v_fma_f32", acc, acc, fbits(1.0000001), 0.5)
    k.i("s_sub_u32", cnt, cnt, 1)
    k.i("s_cmp_gt_u32", cnt, 0)
    k.i("s_cbranch_scc1", loop)

    k.i("v_add_f32", val, val, 1.0)
    k.gstore(32, zero, val, A["dst"], 0)

    k.place(done)
    k.end()


def main():
    k_empty()
    k_fill()
    k_inc()
    k_chain_inc()
    asm.emit(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
