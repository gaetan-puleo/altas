#!/usr/bin/env python3
"""Two-machine /dev/kfd + dual-cable Thunderbolt test for athena_dist.py."""
import argparse, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
from athena_kfd import Gpu, MEM_VRAM
from athena_dist import (Link, PeerProcess, detect_second_cable, CMD_PING, CMD_QUIT,
                         DEFAULT_PORT, DEFAULT_PEER, DEFAULT_TRANSPORT)


def run_follower(port, dual, transport=DEFAULT_TRANSPORT):
    g = Gpu(hsaco=os.path.join(ROOT, "build", "smoke.hsaco"), table=os.path.join(ROOT, "build", "kt-smoke.h"), lock=True)
    link = Link.listen(port=port, dual=dual, spin=True, transport=transport)
    try:
        for _ in range(200):
            op, _ = link.recv_cmd()
            assert op == CMD_PING
            link.send_cmd(CMD_PING)

        # Deterministic GPU-buffer allreduce (F32 + BF16)
        buf = g.alloc(5120, np.float32, MEM_VRAM)
        buf[:] = 2.25
        link.allreduce_sum(buf)
        assert np.allclose(buf, 3.5), f"f32 follower mismatch: {buf[:4]}"

        buf[:] = 2.25
        link.allreduce_sum(buf, bf16=True)
        assert np.allclose(buf, 3.5, atol=1e-2), f"bf16 follower mismatch: {buf[:4]}"

        # Bandwidth sweep
        for n, bf in ((5120, False), (5120, True), (65536, False), (1 << 20, False)):
            arr = g.alloc(n, np.float32, MEM_VRAM)
            arr[:] = 1.0
            for _ in range(30):
                link.allreduce_sum(arr, bf16=bf)

        op, _ = link.recv_cmd()
        assert op == CMD_QUIT
    finally:
        link.close()
        g.release()


def run_leader(peer, peer2, port, transport=DEFAULT_TRANSPORT):
    dual = peer2 is not None
    g = Gpu(hsaco=os.path.join(ROOT, "build", "smoke.hsaco"), table=os.path.join(ROOT, "build", "kt-smoke.h"), lock=True)
    fargs = ["--rank", "1", "--port", str(port), "--transport", transport]
    if dual:
        fargs.append("--dual")
    with PeerProcess(peer, ROOT, "tests/test_dist.py", fargs, port=port):
        link = Link.connect(peer, port=port, peer2=peer2, spin=True, transport=transport)
        try:
            # 1. Ping RTT (SO_BUSY_POLL + spin)
            for _ in range(20):
                link.send_cmd(CMD_PING); link.recv_cmd()
            t0 = time.perf_counter()
            for _ in range(180):
                link.send_cmd(CMD_PING)
                op, _ = link.recv_cmd()
                assert op == CMD_PING
            rtt_us = (time.perf_counter() - t0) * 1e6 / 180
            print(f"  ok    dist ctrl ping RTT ({link.n_cables} data cable(s), transport={transport}): {rtt_us:.1f} us")

            # 2. Deterministic GPU-buffer allreduce (F32 + BF16)
            buf = g.alloc(5120, np.float32, MEM_VRAM)
            buf[:] = 1.25
            link.allreduce_sum(buf)
            assert np.allclose(buf, 3.5)
            buf[:] = 1.25
            link.allreduce_sum(buf, bf16=True)
            assert np.allclose(buf, 3.5, atol=1e-2)
            print("  ok    dist GPU-buffer allreduce_sum (F32 & BF16 exact on both Strix Halos)")

            # 3. Bandwidth sweep
            cases = [
                ("20 KB F32 (1 hidden)", 5120, False),
                ("10 KB BF16 (1 hidden)", 5120, True),
                ("256 KB F32 (striped)", 65536, False),
                ("4 MB F32 (striped)", 1 << 20, False),
            ]
            for label, n, bf in cases:
                arr = g.alloc(n, np.float32, MEM_VRAM)
                arr[:] = 1.0
                for _ in range(5):
                    link.allreduce_sum(arr, bf16=bf)
                t0 = time.perf_counter()
                for _ in range(25):
                    link.allreduce_sum(arr, bf16=bf)
                dt = (time.perf_counter() - t0) / 25
                wire = n * (2 if bf else 4)
                gbs = wire / dt / 1e9
                print(f"  ok    dist allreduce {label:<22} {dt*1e3:6.3f} ms  ({gbs:5.2f} GB/s each way)")

            link.send_cmd(CMD_QUIT)
        finally:
            link.close()
            g.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--peer", default=DEFAULT_PEER)
    ap.add_argument("--peer2", default=None)
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--transport", choices=("tcp", "usb4", "tbstream"), default=DEFAULT_TRANSPORT)
    a = ap.parse_args()
    if a.rank == 1:
        run_follower(a.port, a.dual, a.transport)
    else:
        # For usb4/tbstream the Thunderbolt stream rails decide the cable count; for tcp the 2nd cable is probed by IP.
        p2 = None if a.transport in ("usb4", "tbstream") else (a.peer2 if a.peer2 is not None else detect_second_cable())
        run_leader(a.peer, p2, a.port, a.transport)


if __name__ == "__main__":
    main()
