#!/usr/bin/env python3
"""Core Athena runtime tests (model-agnostic: /dev/kfd + smoke.hsaco)."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
from athena_kfd import Gpu


def main():
    build = os.path.join(ROOT, "build")
    g = Gpu(hsaco=os.path.join(build, "smoke.hsaco"), table=os.path.join(build, "kt-smoke.h"), lock=False)
    try:
        us = g.time("k_empty", (1, 1, 1), (32, 1, 1), [], rounds=200)
        print(f"  ok    core k_empty dispatch ({us:.2f} us/launch)")

        n = 4096
        buf = g.u32(n)
        g.launch("k_fill", (n // 256, 1, 1), (256, 1, 1), [buf, 100, n])
        g.barrier()
        for _ in range(10):
            g.launch("k_inc", (n // 256, 1, 1), (256, 1, 1), [buf, n])
            g.barrier()
        g.finish()
        assert np.array_equal(buf, np.arange(n, dtype=np.uint32) + 110)
        print(f"  ok    core k_fill + 10x k_inc ({n} u32 exact)")

        a, b = g.f32(1), g.f32(1)
        for _ in range(100):
            g.launch("k_chain_inc", (1, 1, 1), (32, 1, 1), [a, b])
            g.barrier()
            g.launch("k_chain_inc", (1, 1, 1), (32, 1, 1), [b, a])
            g.barrier()
        g.finish()
        assert float(a[0]) == 200.0
        print(f"  ok    core k_chain_inc ordering (200 dependent launches -> {a[0]:.0f})")
    finally:
        g.release()


if __name__ == "__main__":
    main()
