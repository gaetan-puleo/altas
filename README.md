# Altas

Pure-Python `/dev/kfd` GPU runtime and per-model gfx1151 **Forge** assembly kernels for AMD Strix Halo, targeting **DeepSeek-V4.1-Flash-1214**.

- No HIP/ROCm at runtime: kernels are generated as gfx1151 assembly, assembled once with `clang`, and dispatched through pure-Python KFD `ioctl`/PM4.
- Optional C host fast paths in `altas_fast.c` (`build/libaltas_fast.so`) accelerate network exchanges, MoE pointer packing/PM4 emission, and Engram helpers; the Python fallback remains available.
- Runs on one machine or two machines (TP=2 + EP=2) with `tcp`, `usb4`, or direct `tbstream` transports.
- Default execution path is lossless (exact verification, lossless Engram/scale compression, exact 6-bit greedy head). Explicit lossy options are documented below.

## Structure

Core (model-agnostic):
- `altas` — CLI and incremental build (`build`, `check`, `bench`, `serve`, `models`, `kernels`, `clean`, `doctor`)
- `altas_kfd.py` — pure-Python `/dev/kfd` runtime (`ioctl`, `mmap`, `userptr`, ELF64 `.hsaco` loader, PM4 queue, graphs)
- `altas_dist.py` — 2-machine link, transports, collectives, ownership, `PeerProcess`
- `altas_fast.c` — optional C fast paths (socket/tbstream exchange, MoE prep/emission, Engram helpers)
- `forge/asm.py`, `forge/smoke_asm.py` — **Forge**: gfx1151 assembly kernel generator and smoke kernels
- `altas_serve.py` — continuous batching, prefix cache, scheduling engine
- `server.py` — OpenAI-compatible HTTP/SSE server
- `tools/kernel-table.py` — kernel argument metadata extractor
- `tests/test_altas.py`, `tests/test_dist.py` — core runtime and 2-machine link tests

Per-model (isolated under `models/<name>/`):
- `models/deepseek_v41/kernels.py` — DeepSeek-V4.1 Forge assembly kernel generation (176 kernels)
- `models/deepseek_v41/model.py` — weights, configuration, expert cache, decode graphs, generation, follower loop
- `models/deepseek_v41/prefill.py` — CED/SP/WMMA prefill and packed multi-slot prefill
- `models/deepseek_v41/batch.py` — KV slots, continuous batching, packed prefill, batched DSpark adapter
- `models/deepseek_v41/verify.py` — K=2..6 shared-pass verification
- `models/deepseek_v41/dspark.py` — 3-layer DSpark drafter and `SpecPilot`
- `models/deepseek_v41/ssd_opt.py` — ownership, preload/prefetch, lookup drafter, `DraftGate`
- `models/deepseek_v41/engram.py`, `engram_cache.py`, `repack_codec.py`, `tokenizer.py`, `chat.py` — Engram hashing/storage, lossless scale codec, tokenizer, chat/DSML handling
- `models/deepseek_v41/dp_batch.py` — DP=2 attention + EP=2 MoE batch engine
- `models/deepseek_v41/test.py` — isolated model GPU tests

## Documentation

- [`docs/CODEBASE.md`](docs/CODEBASE.md) — complete code documentation: architecture, runtime, Forge/kernels, serving, formats, tools, tests, environment variables.
- [`docs/SPEED_GUIDE.md`](docs/SPEED_GUIDE.md) — deep performance engineering guide: prefill, decode, greedy, sampled/non-greedy decoding, DSpark (including sampled DSpark), maps, rank-based lossy expert rerouting, benchmarks and pitfalls.
- [`docs/moe_expert_prediction_research.md`](docs/moe_expert_prediction_research.md) — research and measurement ledger on MoE expert prediction, prefetching, cache policy, transports, and DSpark experiments.

All documentation is in English. Weights, checkpoints, containers, and map files are **not stored in this repository**; only code/tools that generate, read, or verify them are tracked. See `docs/CODEBASE.md` §16 and `docs/SPEED_GUIDE.md` §9 for formats and workflows.

## Usage

```sh
./altas build                 # build core + all models
./altas check                 # run core + all model GPU tests
./altas check deepseek_v41    # run one model's tests only
./altas check --two-machines [--transport tcp|usb4|tbstream]   # 2-machine GPU + link tests
./altas bench deepseek_v41    # benchmark model projections
./altas serve deepseek_v41    # OpenAI-compatible server (default 127.0.0.1:8080)
./altas models                # list models
./altas kernels deepseek_v41  # list compiled kernels
./altas doctor                # check /dev/kfd, assembler, venv, artifacts
```

Build the optional C fast paths:

```sh
gcc -O3 -march=native -shared -fPIC -pthread altas_fast.c -o build/libaltas_fast.so -lm
```

`ALTAS_C_FAST=1` (default) uses the library when present; `ALTAS_C_FAST=0` forces Python fallback. Direct `tbstream` transport requires `c_tbstream_exchange`, hence the compiled library.

## 2-machine transports

`altas_dist.Link` selects a bulk-data transport with `--transport` or `ALTAS_TRANSPORT`:

- `tcp` (default) — `thunderbolt_net` sockets, one socket per cable, `SO_BUSY_POLL` (50 µs), `TCP_NODELAY`/`TCP_QUICKACK`, 8 MiB buffers, dual-cable striping from `ALTAS_STRIPE_MIN` (default 8192 B), threaded full-duplex at `>= SPLIT_MIN_BYTES` (128 KiB).
- `usb4` — USB4STREAM rails through local `tbrelay` Unix relays (`ALTAS_USB4_SOCK0=/tmp/tbrelay.sock`, `ALTAS_USB4_SOCK1=/tmp/tbrelay1.sock`); control stays on TCP. Start relays outside Altas on both machines:

  ```sh
  sudo systemctl start ds41-relays
  ```

  Then run e.g. `./altas check --two-machines --transport usb4`; missing relays fail fast with a hint.
- `tbstream` — direct `/dev/tbstream*` character devices (`ALTAS_TBSTREAM0=/dev/tbstream1`, `ALTAS_TBSTREAM1=/dev/tbstream0`), no relay hop; requires `build/libaltas_fast.so` and device permissions. Control still runs over TCP.

All transports support 1 or 2 cables/rails. The peer address must be supplied explicitly via `--peer` or `ALTAS_PEER` (`--peer2`/`ALTAS_PEER2` for a second TCP cable). The peer is launched over SSH with `PeerProcess` (repo sync via `rsync`, port readiness wait, cleanup).

## Serving

`server.py` exposes an OpenAI-compatible HTTP/SSE API and discovers any model under `models/<name>/` implementing `create_serve_adapter()`:

- `GET /health` — scheduler, expert cache, speculative timings (`t_step`, `t_draft`, `t_ver`), kernel count.
- `GET /v1/models`
- `POST /v1/completions`
- `POST /v1/chat/completions` (chat template, DSML tool calls, streaming reasoning/content split)
- `POST /v1/reset`

Useful server defaults/options: `--host 127.0.0.1`, `--port 8080`, `--max-seq 1048576`, `--max-batch 64`, `--max-sessions 128`, `--dspark`, `--no-lookup`, `--preload-gb`, `--cache-gb`, `--two-machines`, `--peer`, `--transport`. See `docs/CODEBASE.md` §15 and `docs/SPEED_GUIDE.md` for details.

## Speculative decoding

DSpark (3 layers, `mtp.0..2`, 128 experts top-3 per layer) is used for:

- **B=1**: up to 5 draft tokens (6 verified tokens including anchor), adaptive depth via `SpecPilot`, optional n-gram lookup competition via `DraftGate`.
- **B=2..64 greedy**: one-pass batched DSpark within the `VERIFY_ROWS=192` budget; scheduler draft depth scales with batch size (5 for `B<=32`, 3 for `B<=48`, 2 otherwise, bounded by remaining tokens).
- **Sampled (non-greedy)**: exact Leviathan p/q rejection sampling with DSpark `q` distributions; batched sampled DSpark supported for penalty-free, stop-free requests up to `ALTAS_BATCH_SPEC_MAX_SAMP` (default 16; adapter cap 16; ledger validated B=2..8). Single-slot sampled decode also supports exact point-proposal rejection for lookup drafts.

The n-gram lookup drafter reuses context already present in each slot:

- finds the **longest** earlier match of the last `ALTAS_LOOKUP_KEY` (3) tokens (up to `ALTAS_LOOKUP_CAP` = 64 tokens), and proposes up to `ALTAS_LOOKUP_MAX_K` (6) following tokens;
- `DraftGate` learns per-source acceptance probabilities (EMA by depth, short/long match buckets `lkS`/`lkL` vs `ds`) and chooses per slot by expected accepted tokens per verify row; periodic probes let demoted sources recover;
- lookup vs DSpark competition stays inside the verify-row budget and both ranks run the same gate. Disable lookup with `--no-lookup` / `ALTAS_LOOKUP=0`.

Knobs: `ALTAS_LOOKUP_MIN` (3), `ALTAS_LOOKUP_KEY` (3), `ALTAS_LOOKUP_CAP` (64), `ALTAS_LOOKUP_MAX_K` (6), `ALTAS_LOOKUP_CHAIN` (8), `ALTAS_LOOKUP_WINDOW` (65536); DSpark knobs `ALTAS_DSPARK_PCUM` (0.12), `ALTAS_DSPARK_KCAP` (64), `ALTAS_DSPARK_HEAD` (`i4` default, `i6` opt-in), `ALTAS_SPLIT_MOE` (1), `ALTAS_BATCH_SPEC_MAX_SAMP` (16). Exact sampling requires `ALTAS_FAST_SPEC_BOOST=1.0` (default).

## Maps and expert cache

SSD-avoidance placement uses external maps stored beside the weights (not in this repo):

- `ds41-pop*.f32` — float32 routing counts, generated by `tools/calibrate_pop.py`; used for ownership (`ALTAS_OWNERS_MAP`, `hot_frac`/hot/cold rank ratios) and/or preload ranking (`ALTAS_PRELOAD_MAP`, fallback `ALTAS_POP`).
- `ds41-owners*.bin` — optional precomputed ownership fallback (`DS41OWN1`).
- `ds41-predictor.bin` — optional `n+1` predictor (`DS41PRD1`), off by default for prefetch/probe.

Ownership map changes require rebuilding/splitting expert stores (`tools/repack_all.py`, `tools/pack_single.py`, `tools/split_container.py`) with matching options. The preload/hydration map can be changed independently of ownership. See `docs/SPEED_GUIDE.md` §9 for full map semantics, ranking formulas, and workflows.

## Exactness and lossy options

The default path is lossless: exact K-token verification, lossless Engram and expert-scale compression, exact 6-bit Cauchy-Schwarz greedy head, and exact sampled rejection sampling at `ALTAS_FAST_SPEC_BOOST=1.0`.

Explicit lossy options (off by default):

- `ALTAS_FAST_COLD_SKIP=1` — skip cold experts during decode with local weight renormalization and optional asynchronous background warm-up (`ALTAS_FAST_COLD_*` knobs).
- `ALTAS_FAST_SPEC_BOOST > 1` — biased speculative acceptance (not exact Leviathan sampling).
- **Rank-based expert rerouting** — replacing a cold selected expert with a resident same-rank expert to avoid an SSD read is a lossy strategy discussed in `docs/SPEED_GUIDE.md` §8; it is not implemented as a flag in the current code.

See `docs/CODEBASE.md` and `docs/SPEED_GUIDE.md` for complete environment variables, data formats, kernel inventory, and performance guidance.
