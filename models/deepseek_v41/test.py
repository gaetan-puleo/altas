#!/usr/bin/env python3
"""Isolated GPU tests for models/deepseek_v41 (all custom gfx1151 assembly kernels + tokenizer + FP8)."""
import os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from athena_kfd import MEM_VRAM
from model import DEFAULT_WEIGHTS, DeepSeekV41, open_gpu
from tokenizer import Tokenizer


def fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_to_bf16(a):
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def main():
    g = open_gpu(lock=False)
    rng = np.random.default_rng(7)
    try:
        # 1. k_tsum
        x, y = g.f32(32), g.f32(192)
        x[:] = np.arange(32, dtype=np.float32)
        y[:] = -1.0
        g.launch("k_tsum", (1, 1, 1), (32, 1, 1), [x, y])
        g.finish()
        assert float(y[128]) == 496.0
        print(f"  ok    deepseek_v41 k_tsum ({len(g.kt)} kernels, {len(g.missing())} missing)")

        # 2. k_rmsnorm
        x = g.alloc((2, 5120), np.float32, MEM_VRAM); x[:] = rng.standard_normal((2, 5120)).astype(np.float32)
        wb = g.alloc(5120, np.uint16, MEM_VRAM); wb[:] = f32_to_bf16(rng.standard_normal(5120) * 0.5 + 1.0)
        out = g.alloc((2, 5120), np.float32, MEM_VRAM)
        us = g.time("k_rmsnorm", (2, 1, 1), (256, 1, 1), [x, wb, out, 5120, fbits(1e-20)], rounds=50)
        ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-20) * bf16_to_f32(wb)
        rel = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
        assert rel < 1e-5
        print(f"  ok    deepseek_v41 k_rmsnorm ({us:.2f} us, rel {rel:.2e})")

        # 3. k_rope (forward + inverse)
        q = g.alloc((64, 512), np.float32, MEM_VRAM); q0 = rng.standard_normal((64, 512)).astype(np.float32); q[:] = q0
        ang = np.outer(np.arange(32, dtype=np.float32), 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64)))
        ct = g.alloc((32, 32), np.float32, MEM_VRAM); ct[:] = np.cos(ang)
        st = g.alloc((32, 32), np.float32, MEM_VRAM); st[:] = np.sin(ang)
        g.launch("k_rope", (64, 1, 1), (32, 1, 1), [q, ct, st, 512, 64, 11, 0])
        g.barrier()
        g.launch("k_rope", (64, 1, 1), (32, 1, 1), [q, ct, st, 512, 64, 11, 1])
        g.finish()
        assert float(np.linalg.norm(q - q0) / np.linalg.norm(q0)) < 1e-6
        print("  ok    deepseek_v41 k_rope (fwd + inv exact)")

        # 4. k_swiglu
        gt = g.alloc(2304, np.float32, MEM_VRAM); gt[:] = rng.standard_normal(2304).astype(np.float32) * 5.0
        up = g.alloc(2304, np.float32, MEM_VRAM); up[:] = rng.standard_normal(2304).astype(np.float32) * 5.0
        out = g.alloc(2304, np.float32, MEM_VRAM)
        g.launch("k_swiglu", (9, 1, 1), (256, 1, 1), [gt, up, out, 2304, fbits(10.0), fbits(0.75)])
        g.finish()
        gc, uc = np.minimum(gt, 10.0), np.clip(up, -10.0, 10.0)
        ref = 0.75 * (gc / (1.0 + np.exp(-gc))) * uc
        assert float(np.linalg.norm(out - ref) / np.linalg.norm(ref)) < 1e-5
        print("  ok    deepseek_v41 k_swiglu")

        # 5. k_bf16_gemv
        wb = g.alloc((512, 5120), np.uint16, MEM_VRAM); wb[:] = f32_to_bf16(rng.standard_normal((512, 5120)) * 0.1)
        xv = g.alloc(5120, np.float32, MEM_VRAM); xv[:] = rng.standard_normal(5120).astype(np.float32)
        yv = g.alloc(512, np.float32, MEM_VRAM)
        us = g.time("k_bf16_gemv", (128, 1, 1), (128, 1, 1), [wb, xv, yv, 512, 5120], rounds=50)
        ref = bf16_to_f32(wb) @ xv
        rel = float(np.linalg.norm(yv - ref) / np.linalg.norm(ref))
        assert rel < 1e-5
        print(f"  ok    deepseek_v41 k_bf16_gemv ({us:.1f} us, rel {rel:.2e})")

        # 5b. k_quant_head_i6 + k_head_i6_s1_t1 + k_head_thr + k_head_i6_s2 (100% bit-exact vs k_bf16_gemv_u4!)
        R6, K6 = 256, 5120
        wb6 = g.alloc((R6, K6), np.uint16)
        w_f = rng.standard_normal((R6, K6)).astype(np.float32) * 0.05
        wb6[:] = (w_f.view(np.uint32) >> 16).astype(np.uint16)
        w_f = (wb6.astype(np.uint32) << 16).view(np.float32)
        qi6 = g.alloc((R6, (K6 * 3) // 4), np.uint8)
        sc6 = g.alloc(R6, np.float32); bd6 = g.alloc(R6, np.float32)
        g.launch("k_quant_head_i6", ((R6 + 3) // 4, 1, 1), (128, 1, 1), [wb6, qi6, sc6, bd6, R6, K6]); g.finish()
        x6 = g.alloc((5, K6), np.float32)
        x6_np = rng.standard_normal((5, K6)).astype(np.float32) * 0.25
        for t in range(5): x6_np[t] += w_f[10 + t * 37] * (20.0 / float(np.dot(w_f[10 + t * 37], w_f[10 + t * 37])))
        x6[:] = x6_np
        y_u4 = g.alloc(R6, np.float32); ap6 = g.alloc(R6, np.float32)
        thr6 = g.alloc(2, np.float32); y_s2 = g.alloc(R6, np.float32)
        g.launch("k_bf16_gemv_u4", ((R6 + 3) // 4, 1, 1), (128, 1, 1), [wb6, x6[0], y_u4, R6, K6]); g.finish()
        g.launch("k_head_i6_s1_t1", ((R6 + 3) // 4, 1, 1), (128, 1, 1), [qi6, sc6, x6, ap6, R6, K6]); g.barrier()
        g.launch("k_head_thr", (1, 1, 1), (256, 1, 1), [ap6, bd6, x6, thr6, R6, K6, 0]); g.barrier()
        g.launch("k_head_i6_s2", ((R6 + 3) // 4, 1, 1), (128, 1, 1), [wb6, x6, ap6, bd6, thr6, y_s2, R6, K6]); g.finish()
        assert int(np.argmax(y_s2)) == int(np.argmax(y_u4)), "k_head_i6 argmax mismatch"
        surv = y_s2 > -1e29
        assert np.array_equal(y_s2[surv].view(np.uint32), y_u4[surv].view(np.uint32)), "k_head_i6 not bit-exact!"
        qi4 = g.alloc((R6, K6 // 2), np.uint8); sc4 = g.alloc(R6, np.float32); y4 = g.alloc((5, R6), np.float32)
        g.launch("k_quant_head_i4", ((R6 + 3) // 4, 1, 1), (128, 1, 1), [wb6, qi4, sc4, R6, K6]); g.barrier()
        g.launch("k_head_i4_t5", ((R6 + 15) // 16, 1, 1), (128, 1, 1), [qi4, sc4, x6, y4, R6, K6]); g.finish()
        assert all(int(np.argmax(y4[t])) == 10 + t * 37 for t in range(5)), "k_head_i4_t5 top1 mismatch"
        print(f"  ok    deepseek_v41 k_head_i6 (bit-exact, {int(surv.sum())}/{R6} surv) + k_head_i4_t5 (5/5)")

        # 5c. k_wmma_causal_win_attn (WMMA FlashAttention) vs k_causal_win_attn
        Mw, Hw, Dw, Ww = 64, 4, 512, 32
        qw = g.alloc((Mw, Hw, Dw), np.float32); qw[:] = rng.standard_normal((Mw, Hw, Dw)).astype(np.float32) * 0.2
        kvw = g.alloc((Mw, Dw), np.float32); kvw[:] = rng.standard_normal((Mw, Dw)).astype(np.float32) * 0.2
        skw = g.alloc(Hw, np.float32); skw[:] = rng.standard_normal(Hw).astype(np.float32) * 0.5
        orw = g.alloc((Mw, Hw, Dw), np.float32); onw = g.alloc((Mw, Hw, Dw), np.float32)
        scw = struct.unpack("<I", struct.pack("<f", Dw ** -0.5))[0]
        g.launch("k_causal_win_attn", (Hw, Mw, 1), (128, 1, 1), [qw, kvw, skw, orw, Hw, Ww, scw])
        g.launch("k_wmma_causal_win_attn", (Hw, (Mw + 15) // 16, 1), (128, 1, 1), [qw, kvw, skw, onw, Mw, Hw, Ww, scw, 0])
        g.finish()
        rel_w = float(np.linalg.norm(onw - orw) / max(np.linalg.norm(orw), 1e-30))
        assert rel_w < 5e-3, f"k_wmma_causal_win_attn rel {rel_w}"
        print(f"  ok    deepseek_v41 k_wmma_causal_win_attn (rel {rel_w:.2e})")

        # 6. k_sparse_attn
        q = g.alloc((64, 512), np.float32, MEM_VRAM); q[:] = rng.standard_normal((64, 512)).astype(np.float32) * 0.2
        kv = g.alloc((128, 512), np.float32, MEM_VRAM); kv[:] = rng.standard_normal((128, 512)).astype(np.float32) * 0.2
        sk = g.alloc(64, np.float32, MEM_VRAM); sk[:] = rng.standard_normal(64).astype(np.float32) * 0.5
        ix = g.alloc(128, np.int32, MEM_VRAM); ix[:] = np.arange(128, dtype=np.int32); ix[90:] = -1
        ao = g.alloc((64, 512), np.float32, MEM_VRAM)
        sc = 512 ** -0.5
        us = g.time("k_sparse_attn", (64, 1, 1), (256, 1, 1), [q, kv, sk, ix, ao, 128, fbits(sc)], rounds=30)
        s = (q @ kv[:90].T) * sc
        m = np.max(s, axis=-1, keepdims=True)
        e = np.exp(s - m)
        ref = (e / (np.sum(e, axis=-1, keepdims=True) + np.exp(sk[:, None] - m))) @ kv[:90]
        rel = float(np.linalg.norm(ao - ref) / np.linalg.norm(ref))
        assert rel < 1e-5
        print(f"  ok    deepseek_v41 k_sparse_attn ({us:.1f} us, rel {rel:.2e})")

        # 7. Real weights FP8 + tokenizer round-trip
        if os.path.isdir(DEFAULT_WEIGHTS):
            tok = Tokenizer(DEFAULT_WEIGHTS)
            txt = "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)"
            assert tok.decode(tok.encode(txt), skip_special=True) == txt
            m = DeepSeekV41(DEFAULT_WEIGHTS, g)
            kn, r, k, us, gbs, rel = m.proj(5, 256, "wo_a")
            assert rel < 1e-5
            print(f"  ok    deepseek_v41 tokenizer + layer 5 wo_a FP8 ({us:.1f} us, {gbs:.0f} GB/s, rel {rel:.2e})")
    finally:
        g.release()


if __name__ == "__main__":
    main()
