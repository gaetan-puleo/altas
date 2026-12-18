# Altas

100% pure-Python `/dev/kfd` GPU runtime + per-model gfx1151 **Forge** assembly kernels for AMD Strix Halo.
Zero C, zero C++, zero HIP, zero Make.

## Structure

Core (model-agnostic):
- `altas` — CLI & incremental assembler build (`build`, `check`, `models`, `kernels`, `clean`, `doctor`)
- `altas_kfd.py` — pure-Python `/dev/kfd` runtime (`ioctl`, `mmap`, `userptr`, ELF64 loader, PM4 packets)
- `forge/asm.py`, `forge/smoke_asm.py` — **Forge**: gfx1151 assembly kernel generator & runtime smoke kernels
- `altas_serve.py` — continuous batching, radix prefix cache & OpenAI-compatible serving engine
- `tools/kernel-table.py` — kernel argument metadata extractor
- `tests/test_altas.py` — core runtime GPU tests

Per-model (isolated under `models/<name>/`):
- `models/deepseek_v41/kernels.py` — DeepSeek-V4.1 Forge assembly kernels
- `models/deepseek_v41/model.py` — DeepSeek-V4.1 weights & execution in Python
- `models/deepseek_v41/test.py` — DeepSeek-V4.1 isolated GPU tests

## Documentation

- [`docs/CODEBASE.md`](docs/CODEBASE.md) — complete code documentation (architecture, runtime, kernels, serving, formats, tools, tests, environment variables)
- [`docs/SPEED_GUIDE.md`](docs/SPEED_GUIDE.md) — practical speed guide (prefill, decode, greedy, sampled decoding, DSpark strategies)
- [`docs/moe_expert_prediction_research.md`](docs/moe_expert_prediction_research.md) — research ledger on MoE expert prediction, prefetch and cache policy

## Usage

    ./altas build                 # build core + all models
    ./altas check                 # run core + all model GPU tests
    ./altas check deepseek_v41    # run one model's tests only
    ./altas check --two-machines [--transport tcp|usb4]   # 2-machine GPU + link tests
    ./altas models                # list models
    ./altas kernels deepseek_v41  # list a model's kernels

## 2-machine transports

`altas_dist.Link` supports two interchangeable bulk-data transports, selected with
`--transport` / `ALTAS_TRANSPORT`:

- `tcp` (default) — `thunderbolt_net` interfaces, one socket per cable, `SO_BUSY_POLL`
  busy-polling and dual-cable striping for payloads `>= 120 KiB`.
- `usb4` — raw USB4STREAM rails through the local `tbrelay` Unix relays
  (`/tmp/tbrelay.sock`, `/tmp/tbrelay1.sock`), one rail per physical Thunderbolt cable.
  The tiny control channel stays on TCP, so process launch/readiness is unchanged.

The USB4 relays are started outside Altas (root is needed for `/dev/tbstream*`):

    sudo systemctl start ds41-relays      # on both machines

Then run e.g. `./altas check --two-machines --transport usb4`. If the relay sockets are
absent, `usb4` fails fast with a message telling you to start `ds41-relays`.

## Speculative decoding

DSpark (batched, B = 1..16) competes with a zero-cost n-gram lookup drafter that reuses the
context already present in each slot (ported from halo's q4 `Q4_PLD`):

- lookup finds the **longest** earlier match of the last 3 tokens (up to 64 tokens) and proposes
  up to `ALTAS_LOOKUP_MAX_K` (6) following tokens;
- a learned per-source acceptance model (`DraftGate`, EMA by depth, short/long match buckets)
  picks lookup or DSpark **per slot** by expected accepted tokens per verify row; DSpark is the
  fallback on every step where lookup has no useful match;
- the choice stays inside the existing 64-row verify budget, and both ranks run the same gate.

Disable with `--no-lookup` / `ALTAS_LOOKUP=0`. Knobs: `ALTAS_LOOKUP_MIN` (3),
`ALTAS_LOOKUP_KEY` (3), `ALTAS_LOOKUP_CAP` (64), `ALTAS_LOOKUP_MAX_K` (6),
`ALTAS_LOOKUP_CHAIN` (8).
