# Complete documentation of the Altas / DeepSeek-V4.1 codebase

This document describes the entire repository: low-level GPU runtime, Forge assembly generator, CLI, distributed transports, DeepSeek-V4.1-Flash model engine, prefill, batched decoding, speculative decoding, expert caching, weight formats, OpenAI-compatible server, weight preparation tools, tests, and environment variables.

> Related documents: `docs/SPEED_GUIDE.md` lists practical speed tips for prefill, decode, greedy/sampled decoding, and DSpark; `docs/moe_expert_prediction_research.md` contains the research and measurement ledger on MoE expert prediction, prefetching, and eviction. This document describes how the code actually works.

---

## 1. Overview

Altas is a GPU inference engine for **AMD Strix Halo (gfx1151, RDNA 3.5, wave32, 40 CU)**, primarily targeting **DeepSeek-V4.1-Flash-1214**:

- **No HIP/ROCm runtime at inference time**: `altas_kfd.py` talks directly to `/dev/kfd` and `/dev/dri/renderD*` through `ioctl`, `mmap`, ELF64 `.hsaco` loading, and PM4 packets.
- **GPU kernels generated in assembly**: `forge/asm.py` is a gfx1151 assembly generation library; model kernels are produced in Python and assembled by `clang` into `.hsaco` files.
- **Single-machine or two-machine execution**: `altas_dist.py` provides the transport and collectives between two machines (leader/rank 0 and peer/rank 1), over Thunderbolt TCP, USB4STREAM relays, or direct `/dev/tbstream*` devices.
- **Model**: DeepSeek-V4.1-Flash with 40 CED layers (20 encoder + 20 decoder), 384 routed experts with top-6 + 1 shared expert, Hyper-Connections, sliding-window + compressed KV/indexer attention, Engram on layers 1 and 14, quantized routers and heads, DSpark (3-layer speculative drafter).
- **Serving**: `altas_serve.py` + `server.py` expose an OpenAI-compatible HTTP/SSE API with continuous batching, radix prefix caching, packed prefill, and speculative decoding.
- **Weights**: loaded directly from a safetensors checkpoint or from a single `model.altas` container / split `common.altas` + `experts_rank{r}.bin` container, with reordered expert stores and losslessly compressed scales.
- **Optional C accelerator**: `altas_fast.c` can be compiled into `build/libaltas_fast.so` to accelerate network exchanges and MoE launch preparation. The default path remains pure Python with automatic fallback.

The repository does not contain the weight checkpoint or the production `llama-swap` configuration: it contains the engine, kernels, repack tools, and tests.

---

## 2. Repository map

| Path | Role |
|---|---|
| `altas` | Main CLI (`build`, `check`, `bench`, `serve`, `models`, `kernels`, `clean`, `doctor`). |
| `altas_kfd.py` | `/dev/kfd` runtime: GPU/GTT allocation, `.hsaco` loading, PM4 queue, graphs, fences, timestamps. |
| `forge/asm.py` | gfx1151 assembly generator: registers, phases, pending-load tracking, LDS, scheduling, metadata. |
| `forge/smoke_asm.py` | Four smoke-test kernels (`k_empty`, `k_fill`, `k_inc`, `k_chain_inc`). |
| `altas_dist.py` | Two-machine transport, framing, collectives, expert ownership, SSH `PeerProcess` launcher. |
| `altas_fast.c` | Optional C fast paths: socket/tbstream exchanges, MoE preparation, Engram dequantization, PM4 emission. |
| `altas_serve.py` | Model-agnostic engine: `RadixPrefixCache`, `ConversationRequest`, `ContinuousScheduler`. |
| `server.py` | OpenAI-compatible HTTP/SSE server, model discovery, CLI arguments. |
| `models/deepseek_v41/model.py` | `DeepSeekV41` class: configuration, weight loading, expert cache, decode graphs, sampling, generation, follower loop. |
| `models/deepseek_v41/prefill.py` | `PrefillRunner`: CED prefill, SP encoder, WMMA, packed multi-slot prefill. |
| `models/deepseek_v41/batch.py` | `DS41KVSlot`, `BatchDecodeRunner`, `DS41ServeAdapter`: KV slots, continuous batching, packed prefill, batched DSpark. |
| `models/deepseek_v41/verify.py` | `VerifyRunner`: single-pass shared K=2..6 multi-token verification, prediction/prefetch probes. |
| `models/deepseek_v41/dspark.py` | `DSparkDrafter` (3 layers, single-token and batched modes) and `SpecPilot` (adaptive controller). |
| `models/deepseek_v41/dp_batch.py` | `DPBatchRunner`: DP=2 attention + EP=2 MoE engine up to 128 conversations. |
| `models/deepseek_v41/ssd_opt.py` | Asymmetric expert ownership, `n+1` predictor, `SlotLookup` n-gram lookup, `DraftGate`, auto preload. |
| `models/deepseek_v41/engram.py` | Engram n-gram hashing and compressed vocabulary map. |
| `models/deepseek_v41/engram_cache.py` | Engram tables: lossless compressed E8M0 scales in RAM and weight-table row reads. |
| `models/deepseek_v41/repack_codec.py` | Adaptive lossless codec for MXFP4 E8M0 scales. |
| `models/deepseek_v41/tokenizer.py` | Pure-Python BPE tokenizer reading `tokenizer.json`. |
| `models/deepseek_v41/chat.py` | Chat formatting, DSML/tools, output parser, and streaming splitter. |
| `models/deepseek_v41/kernels.py` | Model kernel generation entry point (176 kernels): canonical MXFP4 experts, FP8S projections, variants. |
| `models/deepseek_v41/ops_asm.py` | Operation kernels: norm, RoPE, SwiGLU, GEMV, sparse attention, HC, router, FP4 quantizers, indexer, multi-token ops. |
| `models/deepseek_v41/wmma_asm.py` | WMMA kernels and conversions/dequantization, causal attention, batched Engram, multi-head suites. |
| `models/deepseek_v41/wmma_v2.py` | WMMA v2/v3 GEMMs (FP8/MXFP4) with tuned tiling and grouped/multi-expert variants. |
| `models/deepseek_v41/head_asm.py` | 6-bit Cauchy-Schwarz-screened LM head, 4-bit DSpark head, batched argmax/top-k, Markov head. |
| `models/deepseek_v41/test.py` | Isolated GPU tests for the model (kernels, tokenizer, real-weight projections). |
| `tools/kernel-table.py` | Extracts `.hsaco` argument metadata into a C header. |
| `tools/pack_single.py` | Builds the single `model.altas` container. |
| `tools/split_container.py` | Splits `model.altas` into `common.altas` + per-rank expert files. |
| `tools/repack_all.py` | Reproducible repack pipeline (Engram + experts + optional slim). |
| `tools/repack_engram_scales.py` | Precomputes compressed Engram scale caches. |
| `tools/repack_experts.py` | Repacks MXFP4 experts per rank with compressed scales. |
| `tools/slim_weights.py` | Removes duplicated routed experts from a safetensors checkpoint. |
| `tools/verify_packed.py` | Bit-exact verification of a container against original safetensors. |
| `tools/calibrate_pop.py` | Multilingual calibration of `ds41-pop.f32` from actual routing counts. |
| `tests/test_altas.py` | Core KFD runtime and PM4 ordering tests. |
| `tests/test_dist.py` | Two-machine link and collective tests. |
| `docs/moe_expert_prediction_research.md` | Research/optimization ledger (prediction, cache, prefetch). |
| `docs/CODEBASE.md` | This document. |

The code is mostly Python + NumPy; GPU kernels are generated assembly text. The only C files are `altas_fast.c` (optional) and the generated `build/kt*.h` headers.

---

## 3. Build pipeline and `altas` CLI

### 3.1 Commands

| Command | Effect |
|---|---|
| `./altas build [model]` | Generates and assembles core kernels (`forge/smoke_asm.py`) and, if no model is given, all models under `models/*` that contain `kernels.py`. |
| `./altas check [model]` | Builds, then runs core tests (if no model given), model test(s), and optionally two-machine tests. |
| `./altas check --two-machines [--transport tcp\|usb4\|tbstream]` | Adds `tests/test_dist.py` with the selected transport. |
| `./altas bench [model] [options]` | Builds the model, then runs `models/<model>/model.py --bench ...`. |
| `./altas serve <model> [options]` | Builds the model, then runs `server.py <model> ...`. |
| `./altas models` | Lists isolated models (directories containing `kernels.py`). |
| `./altas kernels [model]` | Lists kernels compiled in the `.hsaco` and prints total and missing counts. |
| `./altas clean` | Removes `build/`. |
| `./altas doctor` | Checks `/dev/kfd`, `clang` assembler, Python venv, and `.hsaco` artifacts. |

`altas check` parses `--two-machines`, `--transport <value>`, and `--transport=<value>`. It takes a GPU lock with `flock` on `ALTAS_LOCK` (a file in the user directory by default).

### 3.2 Build pipeline

For each target, `_build_asm(gen_script, out_dir, name, kt_name, kt_sym, check_scratch)`:

1. Dependencies = `forge/asm.py` + every `.py` file in the generator directory.
2. If `name.s` or `name.h` is missing or stale, runs the generator:
   `python gen_script build/.../kernels.s build/.../kernels.h`.
3. If `check_scratch` and the assembly text contains `private_segment_fixed_size [1-9]`, refuses the build and removes artifacts.
4. Assembles with:
   `$GPUAS -target amdgcn-amd-amdhsa -mcpu=gfx1151 -nostdlib kernels.s -o kernels.hsaco`.
   `GPUAS` defaults to `/opt/rocm/llvm/bin/clang`.
5. Generates the C argument table through `tools/kernel-table.py kernels.hsaco build/.../kt.h kt_<model>` (or `kt_smoke`).
6. Output paths:
   - core: `build/smoke.s`, `build/smoke.h`, `build/smoke.hsaco`, `build/kt-smoke.h`;
   - model: `build/models/<model>/kernels.s`, `kernels.h`, `kernels.hsaco`, `kt.h`.

The Python used by `altas` for tests/server is `.venv/bin/python` inside the repository.

### 3.3 `altas_fast.c`

The optional C library is compiled separately:

```sh
gcc -O3 -march=native -shared -fPIC -pthread altas_fast.c -o build/libaltas_fast.so -lm
```

It is not built automatically by `altas build`. If `build/libaltas_fast.so` exists and `ALTAS_C_FAST != 0`, `altas_dist.py` and `verify.py` load the C symbols; if missing or on error, the Python fallback is used. Direct `tbstream` transport requires `c_tbstream_exchange` (and therefore the C library).

---

## 4. GPU runtime: `altas_kfd.py`

### 4.1 Device discovery and opening

`Gpu.__init__(hsaco=None, table=None, lock=True)`:

- Optionally takes an `flock` lock (`ALTAS_LOCK`).
- Scans `/sys/class/kfd/kfd/topology/nodes/*/properties` for `gfx_target_version == 110501` (gfx1151). Checks 40 CUs (`simd_count / simd_per_cu == 40`).
- Reads `gpu_id`, `cwsr_size`, `ctl_stack_size`, `drm_render_minor`, computes debug memory size.
- Opens `/dev/kfd` and `/dev/dri/renderD<minor>`.
- Checks KFD version (`maj == 1`, `min >= 14`), acquires VM (`IOC_ACQUIRE_VM`), tries `IOC_RUNTIME_ENABLE`.
- Creates the compute queue (`IOC_CREATE_QUEUE`) and performs a startup fence probe.

### 4.2 Memory

- Constants: `PAGE = 4096`, `HUGE = 2 MiB`, `RING_BYTES = 1 MiB`, `KARG_BYTES = 64 MiB`.
- Allocation kinds:
  - `MEM_CACHED` (0): shared CPU/GPU GTT memory, writable/executable/public flags;
  - `MEM_UNCACHED` (1): GTT + `FLAG_COHERENT | FLAG_UNCACHED`;
  - `MEM_VRAM` (2): VRAM (`FLAG_VRAM`).
- `_reserve_va(size, align)` reserves a `PROT_NONE` virtual range then aligns it; `_alloc_raw` issues `IOC_ALLOC_MEMORY_OF_GPU`, `mmap(MAP_SHARED|MAP_FIXED)` on the DRM fd, then `IOC_MAP_MEMORY_TO_GPU`.
- `alloc(shape, dtype, kind)` returns a zero-filled NumPy view on GPU memory; helpers `f32`, `u32`, `u8`, `bf16`, `i32`.
- `alloc_guarded` adds a zeroed guard region after the buffer.
- `free` explicitly releases an allocation (`UNMAP`, `FREE`, `munmap`); `release` destroys the queue and frees everything.
- `register(ptr, size)` registers a page-aligned host mapping as `USERPTR` for zero-copy GPU reads.
- `mem_free_bytes()` estimates available memory as the minimum of `MemAvailable` (`/proc/meminfo`) and free GTT (`/sys/class/drm/card*/device/mem_info_gtt_*`).
- `ALTAS_MEM_TRACE_DIR` logs allocations >= 1 MiB (size + Python caller).

### 4.3 ELF64 `.hsaco` loading

`load(hsaco_path, table_path)`:

- Validates ELF64, `e_machine == 224` (AMDGPU), `e_type == ET_DYN`, gfx1151 target flags.
- Loads `PT_LOAD` segments into a single GTT allocation, applies `R_AMDGPU_RELATIVE64` relocations (type 13).
- Scans symbols ending in `.kd`, reads the kernel descriptor (LDS, private scratch, kernarg size, entry offset, `rsrc1/2/3`, `kcp`).
- Rejects kernels with non-zero private scratch, `KCP_BAD`, non-wave32, LDS > 64 KiB, or unaligned program pointer.
- Builds `Kernel(name, pgm, rsrc1, rsrc2, rsrc3, lds, kernarg_size, kcp)`.
- If `table_path` is provided, parses the C table generated by `tools/kernel-table.py`: for each kernel, kernarg size and `(offset, size, kind)` list. If explicit arguments are contiguous, prebuilds a `struct.Struct` for fast packing; hidden fields (workgroup id, grid sizes, etc.) are filled otherwise.

### 4.4 PM4 queue and launch

- The queue uses a 1 MiB ring, a 64 MiB kernarg buffer, a fence page, and doorbell mapped from `/dev/kfd`.
- `launch(name, grid, block, args)`:
  - packs arguments using `_kpack` or the `kt` table;
  - handles `KCP_KERNARG_PTR` and `KCP_DISPATCH_PTR` (indirect dispatch structure);
  - emits `PKT3_SET_SH_REG` packets only when state changes (program, resources, limits, user data, workgroup dimensions);
  - emits `PKT3_DISPATCH_DIRECT` with `DISPATCH_INIT_W32`.
- `barrier()` emits `EVENT_WRITE` (partial flush) + `ACQUIRE_MEM` with barrier invalidation.
- `submit()` emits `RELEASE_MEM` to the fence counter and rings the doorbell; `wait(fence)` waits for the fence with hang detection (5 s timeout).
- `finish()` = `wait(submit())`.
- `timestamp(slot_addr)` copies the GPU clock into a buffer (`COPY_DATA`); `time(...)` measures launches in µs (`GPU_TICKS_PER_US = 100.0`).

### 4.5 PM4 graphs

- `graph_begin()` reserves an indirect instruction buffer (16 MiB slab, max ~4 MiB per graph via 20-bit `IB_SIZE`) and a kernarg buffer (32 MiB slab).
- All `launch()` and `barrier()` calls are written into the IB instead of the ring.
- `graph_end()` aligns the IB to 256 bytes and makes it immutable.
- `graph_launch(g)` emits a `PKT3_INDIRECT_BUFFER`; the graph executes in one kick.
- `graph_abort()` abandons the current recording.

Launches use zero private scratch and SH_REG state is cached between launches to reduce packet count.

---

## 5. Forge: gfx1151 assembly generator (`forge/asm.py`)

Forge lets each kernel be written as a Python function driving a `Kernel` object; there is no HIP source.

### 5.1 Building a kernel

`Kernel(name, args, threads=256, knobs=(), wgid=2, doc="")`:

- `args`: list of `(name, type)` with `'p'` 8-byte pointer, `'u'` u32, `'f'` f32, `'r'`/`'q'` row pointer (offset added by `wgz * rs/qs`, allowing k rows to be launched with a z=k grid).
- Computes kernarg layout (4/8-byte aligned), emits prologue, `.globl`, `.p2align 8`, loads arguments via `s_load_b128/b64/b32/...` from `s[0:1]` (kernarg pointer).
- Allocates registers via pools: `k.v(n)` (VGPR) and `k.s(n)` (SGPR). Blocks `with k.phase():` release temporary registers at exit, allowing reuse across stages.
- `k.lds(nbytes, align)` allocates and returns an LDS offset; `k.lds_size` is checked <= 64 KiB.
- `k.i(op, *operands, mod="")` emits an instruction; helpers `gload`/`gstore`, `dload`/`dstore` (LDS), `sload`, `barrier`, `br`, `loop`, `lane_ids`, `wave_id`, `wave_sum`, `permsel`, `round_bf16`.
- **Pending-load tracking**: Forge records destination registers of global loads (`vmcnt`) and LDS/scalar loads (`lgkmcnt`); `k.need(...)` automatically inserts the exact `s_waitcnt`. LDS stores are tracked the same way and every `barrier()` waits for in-flight stores.
- `k.label()` / `k.place(label)` manage labels; `k.loop(ctr)` checks that pending loads across the loop back edge match.
- `k.knob("x")` enables a measurement variant: `kernels.py` can build `<name>_<tag>` with modified parameters.
- `k.end()` emits `s_endpgm`, applies optional scheduling (`sched`), then `.rodata` with `.amdhsa_kernel` metadata (LDS, private scratch always 0, kernarg size, user SGPRs, workgroup IDs, VGPR/SGPR counts, wave32, float modes, forward progress).
- `emit(path_s, path_h)` concatenates all kernels in `asm.ALL`, writes `.amdgpu_metadata` YAML, and a C header (`a_<name>` structs + `T_<name>` + `Q4_KERNELS` macro). It refuses any non-zero private scratch.

### 5.2 Scheduler

`schedule(lines, dist=4)` reorders straight-line segments so each consumer is at least 4 instructions away from its producer, without adding/removing/modifying instructions. It preserves register dependencies, memory access order, and `s_waitcnt`. Kernels can disable scheduling with the `nosched` knob.

### 5.3 Smoke-test kernels (`forge/smoke_asm.py`)

- `k_empty`: 1-wave, 32-thread kernel, dispatch latency test.
- `k_fill`: `out[i] = v + i` for `n` elements, 256 threads/block.
- `k_inc`: `p[i] += 1`.
- `k_chain_inc`: `dst[0] = src[0] + 1`, tests ordering between dependent launches.

---

## 6. Distributed transport: `altas_dist.py`

### 6.1 Transport configuration

Main variables and constants:

- `DEFAULT_TRANSPORT`: `ALTAS_TRANSPORT` (default `"tcp"`).
- `DEFAULT_PORT`: `ALTAS_DIST_PORT` (default `7741`).
- `DEFAULT_PEER` / `DEFAULT_PEER2`: from `ALTAS_PEER` / `ALTAS_PEER2`, **empty by default** (must be provided via CLI `--peer`/`--peer2` or environment).
- Three data transports:
  1. **`tcp`**: one control socket + one data socket per Thunderbolt cable (`thunderbolt_net`), with `SO_BUSY_POLL` (50 µs), `TCP_NODELAY`, `TCP_QUICKACK`, 8 MiB buffers. The second cable is detected by `detect_second_cable()` (short ICMP ping) or supplied via `--peer2`/`--dual`.
  2. **`usb4`**: USB4STREAM rails through local Unix relays (`ALTAS_USB4_SOCK0` default `/tmp/tbrelay.sock`, `ALTAS_USB4_SOCK1` default `/tmp/tbrelay1.sock`). Control stays on TCP. `usb4_rails()` returns 1 or 2 based on `ALTAS_USB4_RAILS` or socket presence. Fails fast if the relay is missing.
  3. **`tbstream`**: direct access to character devices `/dev/tbstream*` (`ALTAS_TBSTREAM0` default `/dev/tbstream1`, `ALTAS_TBSTREAM1` default `/dev/tbstream0`) through `_RawCharFD` (socket-like adapter over a file descriptor). Requires `libaltas_fast.so`.

### 6.2 Link protocol

- TCP handshake: each connection sends `ATHR` + a role byte (`0` control, `1` cable-0 data, `2` cable-1 data). `Link.listen` accepts exactly the required roles; `Link.connect` connects control then data.
- For `usb4`/`tbstream`, after attaching local rails: a `CMD_READY` (98) exchange with each side's rail count, equality check, then a 4-byte `ATHU` ping on each rail.
- TCP frame: `<III>` header `(magic 0x31345441 "AT41", tag, nbytes)` followed by payload. `exchange_bytes` expects equal sizes and checks magic/tag/size; `exchange_raw` is a fixed-size headerless full-duplex exchange used for tensors and small collectives.
- Performance tuning:
  - `SPLIT_MIN_BYTES = 131072`: above this, full-duplex transfer uses a persistent 3-thread pool;
  - `STRIPE_MIN_BYTES` (`ALTAS_STRIPE_MIN`, default `8192`): above this and with 2 cables, payload is split across both (midpoint aligned to 64 bytes);
  - below `SPLIT_MIN_BYTES*2`, a direct threadless path is used;
  - `ALTAS_TBSTREAM_STRIPE_MIN` (default `256`) controls two-rail striping in `tbstream` through `c_tbstream_exchange`.
- `ALTAS_C_FAST=0` disables the C socket fast path (`c_exchange_raw`); Python fallback is used.

### 6.3 `Link` API

- `Link.single()`: dummy single-machine link (`world_size=1`, `rank=0`).
- `Link.listen(host, port, dual, timeout, spin, transport)`: follower side (rank 1).
- `Link.connect(peer, port, peer2, timeout, spin, transport)`: leader side (rank 0).
- `Link.connect_unix(path1, path2, rank, ...)`: direct connection through Unix relays.
- `send_cmd(op, fmt, *vals)` / `recv_cmd(fmt)`: control channel (frame tag = op). In `spin` mode, `recv_cmd` briefly spins (max 2 ms) then blocks.
- `exchange_raw(tx_mv, rx_mv)`, `exchange_bytes(tx_mv, rx_mv, tag=101)`.
- `broadcast(arr, tag=100)`: rank 0 sends / rank 1 receives.
- `allreduce_sum(arr, tag=101, bf16=False)`: deterministic in-place sum (`rank0 + rank1` order on both ranks). In `bf16` mode, converts f32 to bf16 before exchange (2× fewer bytes), then sums the exact converted bf16 values.
- Ownership and balancing: `set_owners(table)`, `owner(item_id, layer=None)` (custom table or modulo), `assign_balanced(item_ids, layer=None)` (rebalances overflow to capacity `ceil(n/2)`).

### 6.4 Control commands

- `CMD_PING=1`, `CMD_RESET=2`, `CMD_STEP=3`, `CMD_READY=98`, `CMD_QUIT=99`.
- The full model protocol (prefill, verify, DSpark, slots, batch, DP) is defined by `CMD_*` constants in `models/deepseek_v41/model.py` (see §8.8); control remains model-agnostic at the `Link` level.

### 6.5 `PeerProcess`

`PeerProcess(peer, root, script_rel, args, port, log)`:

- Syncs the repository with `rsync -a --delete --exclude='.venv' --exclude='__pycache__'` to `peer`.
- Cleans up any stale process on the port, launches the remote script via `setsid`, redirects output to a log file, and writes a PID file in `/tmp`.
- Forwards `ALTAS_*` environment variables (except `ALTAS_PEER`/`ALTAS_PEER2`).
- Waits for the port to open (up to ~12 s, polling `ss`), checks that the PID is still alive; on failure prints the log tail and cleans up.
- `stop()` kills the PID (TERM then KILL); `__exit__` always calls `stop()`.

---

## 7. C fast paths: `altas_fast.c`

Exported symbols (loaded via `ctypes` when `build/libaltas_fast.so` exists and `ALTAS_C_FAST` is active):

| Function | Role |
|---|---|
| `c_exchange_raw` | GIL-free full-duplex exchange over 1 or 2 sockets, with optional busy-poll and striping. |
| `c_tbstream_exchange` | Direct full-duplex exchange over `/dev/tbstream*` fds (1 or 2 rails, chunks, threads). |
| `c_verify_moe_fast` | For `VerifyRunner`: expert selection, pointer-table construction, direct PM4 emission of the MoE wave. |
| `c_dspark_route_and_moe` | Single-token DSpark routing + MoE. |
| `c_engram_deq_f32` | Engram FP8/E8M0 dequantization to f32. |
| `c_engram_unpack_bf16_pair` | Unpack pairs of Engram rows into BF16. |
| `c_medium_moe_prep` | Prepares expert lists for `_step_tokens_medium` (multi-token batch). |
| `c_medium_moe_pack_wave` | Packs pointer and token tables for the medium MoE wave. |
| `c_medium_moe_emit_wave` | Directly emits the medium MoE wave into the PM4 ring (avoids hundreds of Python calls). |
| `c_gather_slot_ptrs` | Gathers expert slot pointers (`slot_ptrs`). |
| `c_dspark_batch_moe` | Routing + MoE for batched DSpark. |

GPU compute itself remains in Forge kernels; C only replaces critical host logic (memory copies, pointer loops, PM4 emission).

---

## 8. Model configuration and loading (`model.py`)

### 8.1 Parameters and model constants

`DeepSeekV41(weights_dir, gpu, link, max_seq=1048576, cache_gb=None, preload_gb=0.0, load_weights=False)`:

- `max_seq` defaults to 1,048,576.
- `cache_gb`: `ALTAS_CACHE_GB` (default 64 GiB); converted to max expert count at ~17.93 MiB/expert.
- `ALTAS_MIN_FREE_GB` (default 3.5): free-memory margin before new allocations.
- `preload_count = int(preload_gb / 17.93 MiB)`.
- `world_size` 1 or 2; `rank` 0 (leader) or 1 (follower).
- `DEFAULT_WEIGHTS`: `DS41_MODEL` or a default path under the user directory; overridden by `--weights`.
- Reads `config.json` (or `text_config`): hidden size, layer count, routed/active experts, MoE intermediate size, vocabulary, heads/head_dim, RoPE dims, q_lora/o_lora/o_groups, sliding window, compression ratios, RoPE theta/scaling factors, indexer parameters, Hyper-Connection width/iterations, RMSNorm epsilon, SwiGLU limit, routing scale, Engram parameters.
- Automatically detects `model.altas` or `common.altas` (unless `ALTAS_PACKED=0`), otherwise falls back to `model.safetensors.index.json`.

### 8.2 Tensor access formats

`tensor(name)` and helpers:

- **`altas-pack` v1 container**: non-expert tensors stored at absolute offsets in the file; JSON header at the start (8-byte length + 8 MiB reserve, data at `data_start = 8 + 8 MiB`). Experts live in the same file or in per-rank files (`experts.mode = "split"`).
- **Safetensors**: reads per-shard JSON headers; access via mmap or `pread`.
- Load-time conversions:
  - `_to_gpu_bf16`, `_to_gpu_f32`, `_to_cpu_f32`;
  - `_to_gpu_fp8s(prefix, row_slice, col_slice)`: loads FP8S weights (weights + E8M0 scales) with optional row/column slicing for TP;
  - `_to_gpu_fp8s` and `_to_gpu_bf16` can read from the container or safetensors.
- `tensor()` returns `(raw, shape, dtype)`; `header(fname)` caches shard headers.

### 8.3 Two-machine partitioning (TP=2 and EP=2)

When `world_size == 2`, dense weights are split symmetrically 50/50:

- attention heads: `local_nh = n_heads // 2`;
- output groups: `local_og = o_groups // 2`;
- shared expert: `inter / 2` per rank (range 0..1151 / 1152..2303 for `inter=2304`);
- LM head: half the vocabulary per rank (64640 entries per rank in the 1214 configuration);
- Engram `wkv`: 12800 rows per rank (25600 total = `(hc+1)*dim`).

Routed experts are **not** duplicated: each expert belongs to one rank (EP=2) according to the ownership map (`hot_owner`). Attention and FFN activations are exchanged between ranks (BF16 allreduce or raw exchange) to reconstruct the TP sum.

For `world_size == 1`, all weights are loaded in full and network exchanges are disabled (`Link.single()`).

### 8.4 Initial loading (`load_all`)

1. `_init_expert_repack()`: opens the v2 expert store (packed container, split per-rank file, or `repack_v2/rank{r}_experts.bin`). Validates `version == 2`, `layout == "weights_first_compressed_scales"`, `weights_bytes == 17,694,720`, `slot_bytes == 18,800,640`.
2. Builds the tokenizer and Engram hasher.
3. Prepares RoPE tables:
   - window RoPE: `rope_theta`, no scaling;
   - compressed RoPE: `compress_rope_theta`, NTK/YaRN scaling with `factor`, `beta_fast`, `beta_slow`, `original_max_position_embeddings`.
4. Loads BF16 embedding, BF16 final norm, local BF16 head, then quantizes the local head to 6 bits (`k_quant_head_i6`) with scales and Cauchy-Schwarz bounds.
5. For each layer:
   - BF16 norms, f32 `attn_sink`, FP8S projections `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`;
   - router `gate.weight` BF16, CPU/GPU bias;
   - shared expert `w1/w2/w3` FP8S;
   - Hyper-Connection matrices `hc_attn_fn/base/scale`, `hc_ffn_fn/base/scale` f32;
   - conditionally: compressor weights (`comp_wkv`, `comp_wgate`, `comp_norm`), indexer (`idx_wq_b`, `idx_wproj`, `idx_wk`, `idx_knorm`), Engram (`eng_wkv`, `eng_qk`, weight table, scale table);
   - window KV buffers `win_kv` (window+64, head_dim) and compressed/indexer KV caches (initial allocation up to 4096 tokens, extensible).
6. Allocates all reusable scratch buffers (HC, Q/KV, local logits, 6-expert buffers, BF16 exchange buffers, indexer/Engram buffers, top-k, etc.).
7. Initializes the expert cache (LRU OrderedDict + frequency + `_unhit_queue`), hit/miss counters, `hot_owner` map via `load_owners_asym` (or deterministic parity if absent), and `ExpertPredictor` (if `ds41-predictor.bin` exists).
8. Applies `posix_fadvise(DONTNEED)` to trunk shards to avoid keeping useless page cache before preload.
9. Optionally preloads hot experts (`_preload_hot_experts`).
10. Records per-layer PM4 graphs:
    - `gr_attn_qkv`: attention HC, RMSNorm, `wq_a`/`wkv`, Q/KV norms, `wq_b`;
    - `gr_attn_o`: grouped `wo_a` + `wo_b` + BF16 conversion;
    - `gr_ffn_gate`: attention post-HC, FFN HC, FFN RMSNorm, BF16 gate, GPU top-6 router;
    - `gr_ffn_sh`: shared expert (w1/w3, SwiGLU, w2);
    - `gr_ffn_post`: FFN post-HC;
    - fast attention graphs (`_build_fast_attn_graphs`) for short and long contexts;
    - MoE graphs `gr_moe[ne]` for `ne = 0..6` (multi-expert w1/w3, SwiGLU, w2, reduction + BF16 conversion);
    - head graph (`gr_head`) and full BF16 head graph (`gr_head_full`).
11. In two-machine mode, startup barrier: rank 1 sends `CMD_READY`; rank 0 waits for it before serving.

### 8.5 Architecture and layer computation (decode)

Configuration constants used in code (for the 1214 configuration): `dim=5120`, 40 CED layers, 384 routed experts, top-6 + 1 shared, `moe_inter=2304`, `head_dim=512`, sliding window 128, Hyper-Connections 4 copies, Engram on layers 1 and 14. The code reads these values from `config.json` to remain configurable.

`step(token_id, full_logits=False)`:

1. **Embedding**: BF16→f32 conversion of the token, copied into the 4 Hyper-Connection copies `s_h0`, `pre0 = [1,0,0,0]`.
2. **Engram** (layers 1 and 14):
   - `engram_hasher.step(token_id)` produces 24 n-gram hash indices per Engram layer;
   - asynchronous prefetch of Engram weight table rows (on rank 0 in two-machine mode, then raw exchange to rank 1);
   - FP8S/E8M0 dequantization into 24×8×32 values, `eng_wkv` projection (FP8S), then sigmoid gate computed from RMS of `h0`, key RMS, and `eng_qk` dot product; residual `h0 += gate * value`.
3. **Hyper-Connections**: `hc_pre` collapse (Sinkhorn mix of the 4 copies), attention RMSNorm, Q/KV projections:
   - `wq_a` → `q_norm` → `wq_b` → forward RoPE;
   - `wkv` → `kv_norm` → forward RoPE;
   - key written into the `win_kv` ring at `pos % window`.
4. **Compressor / indexer** (relevant layers):
   - depending on `ratio`: direct latent (`ratio == 1`) or merging `ratio` tokens via `comp_wkv`/`comp_wgate` then `comp_norm`;
   - compressed RoPE, FP4 quantization of compressed KV into a 288-byte slot (`k_quant_fp4_512_slot`) and MXFP4 indexer key into 64 bytes + 4 scales (`k_quant_mxfp4_128_slot`);
   - at long context, the indexer (`wq_b`, `weights_proj`, RoPE) selects top-k blocks/candidates (`k_indexer_score_fp4` + dedicated MXFP4 WMMA kernel); at short context, all compressed positions are used.
5. **Sparse attention**:
   - sliding window of 128 keys + selected compressed positions;
   - `k_sparse_attn_2kv` (or `_batch`/`_multi`/`_dyn` variants) with `attn_sink`;
   - inverse RoPE on attention output;
   - `wo_a` (grouped LoRA) + `wo_b`; in TP=2, BF16 conversion + raw exchange + sum on both ranks.
6. **FFN**:
   - attention `hc_post` writes `h1`;
   - FFN `hc_pre`, RMSNorm, BF16 gate (`k_bf16_gemv_u4`), and `k_router_top6` (top-6 + weights, bias, routing scale);
   - in parallel, the shared expert (`sh_w1`, `sh_w3`, `k_swiglu`, `sh_w2`) runs on GPU while the CPU fetches the routing result and prepares routed experts;
   - expert assignment across ranks by `_assign_experts` (cache-aware ownership, balancing without breaking pinned experts);
   - loading/reading local routed experts (`_fetch_experts_parallel`), slot acquisition, `gr_moe[ne]` launch with expert pointers;
   - expert output reduction into `s_sub`, BF16 conversion and TP exchange/sum if needed;
   - FFN `hc_post` writes `h0`.
7. **Output head**:
   - final `hc_pre` + final RMSNorm;
   - default greedy mode: two-stage 6-bit head (`k_head_i6_s1_t*`, `k_head_thr` computes the Cauchy-Schwarz threshold, `k_head_i6_s2` exactly recomputes only surviving rows in BF16), then `k_argmax_batch` — bit-identical to the BF16 head argmax;
   - `full_logits=True` mode (needed for temperature > 0 or `presence_penalty != 0`): full `k_bf16_gemv_u4` on local vocabulary for exact BF16 logits;
   - in two-machine mode, local argmax compared via a 16-byte exchange (`greedy_token`/`greedy_tokens_from_batch`); for sampling, top-256 packed per rank + exchange and exact draw over the combined distribution.

### 8.6 Expert management and SSD cache

- **Slot layout** (`_ensure_exp_layout`): `[w1.w | w3.w | w2.w | w1.s | w3.s | w2.s]` with contiguous weights (17,694,720 B, 4 KiB aligned) and scales after. Logical views remain `slot[0..5] = w1.w, w1.s, w3.w, w3.s, w2.w, w2.s`, so GPU pointer packets do not change.
- **Slabs**: ~18.8 MB slots carved in blocks of 32 inside GTT slabs (~574 MiB), avoiding KFD `ioctl` calls during decode.
- **v2 repack store**: file header of `rank{r}_experts.bin` = JSON length + manifest; each record is `[w1.weight | w3.weight | w2.weight]` (17,694,720 B) + compressed scale blob + zero padding to 4 KiB. `_fill_expert_slot` does an O_DIRECT `preadv` of weights into the slot and scales into a TLS buffer, then `decode_scales_into` into scale views.
- **Safetensors fallback**: `_fill_expert_slot` groups tensors by fd and offset proximity (<=64 KiB) to read via O_DIRECT `pread` into a 20 MiB TLS buffer, then copies into slot views.
- **Eviction policy** (`ALTAS_EVICT_POLICY`, default `unhit_decay`):
  - `unhit_decay`: O(1) eviction of never-used preloaded experts first, then samples a window (`ALTAS_EVICT_WINDOW`, 128) for minimum `freq * exp(-age/tau)` while protecting experts used in the current and previous step (Least-Stale); `tau = ALTAS_EVICT_TAU` (2048);
  - `unhit`, `unhit_lru`, `lru`, `lfu_lru`, `decay`: corresponding variants.
- **Counters**: hits/misses, unique reads/rereads, prefetch hits, prefill admission counters, etc., exposed in `/health`.
- **Preload** (`_preload_hot_experts`): ranks experts by normalized frequency (`ALTAS_PRELOAD_MAP` or `ALTAS_POP` or `ds41-pop.f32`), respects `hot_owner` ownership and free memory (`mem_free_bytes - margin - 1 GiB`), reads in parallel through the 8-thread I/O pool in offset order, inserts into `exp_cache` in reverse popularity order (hottest at MRU) and seeds frequencies in tiers (40% / 30% / 15% / rest).
- **Async fetch**: `_fetch_experts_begin` resolves hits and in-flight prefetches immediately, starts NVMe reads for misses, and returns a wait state; `_fetch_experts_wait` waits for reads and invalidates GL2/GLK (`gpu._open = False`) to prevent stale lines.
- **Prefill scratch ring** (`_get_pf_tmp_slots`, 32 slots): cold prefill misses can stream through a temporary ring without evicting hot decode experts.
- **Prefill admission** (`ALTAS_PREFILL_ADMIT`, default 512): the most-selected cold experts by prompt tokens are admitted to cache, distributed fairly across remaining layers; others go through scratch.
- **Noise filter** (`_cold_seen`, stream_max_cnt): during prefill or batched decode when cache is full and no unused preloaded expert remains, an expert seen once streams through scratch; a second sighting promotes it into cache (2-hit ghost filter).
- **n+1 predictor** (`ExpertPredictor`, `ds41-predictor.bin`): per-layer BF16 matrix + f32 bias, `k_bf16_gemv` (~17 µs); `_maybe_prefetch_next` starts up to 2 async reads of predicted experts for layer L+1 when cache is cold (`_cold_streak > 0`), with at most 4 in-flight prefetches. Also available through `VerifyRunner` with `ALTAS_PRED_PROBE` / `ALTAS_PREFETCH_LENS` (off by default).
- **Optional lossy fast mode** (`ALTAS_FAST_COLD_SKIP=1`, off by default): `_fast_filter_tok_experts` may skip low-weight cold experts, renormalize kept weights, and start async background warming. The default path remains strictly lossless.
- **Strict split**: for a split `common.altas` + rank file container, `_strict_owners=True` forbids any spill to an expert absent from the local file (explicit error).

### 8.7 Sampling, snapshots, and generation

- `sample_token(local_logits, temperature, top_p, top_k, presence_penalty, seen_tokens, rng, force_exchange)`:
  - exact greedy if `temperature <= 0` and no penalty;
  - otherwise GPU top-256 extraction (`k_top_filter_batch`), `presence_penalty` applied to seen tokens, merging both ranks if needed, deterministic sort (descending value, ascending id), temperature, top-k, top-p, RNG draw.
- `sample_tokens_batch`: same logic for B requests in one exchange (top-256 per rank).
- `greedy_token`, `greedy_tokens_from_am`, `greedy_tokens_batch`: local argmax + 16-byte exchange per token, tie-break by smaller token id.
- `save_snapshot` / `restore_snapshot`: 4-slot LRU cache of full snapshots (KV window, compressed KV, indexer keys, ratio>1 staging state, DSpark windows, Engram history) to reuse a conversation prefix.
- `_ingest_prompt`: checks the prefix cache (active state or 4 snapshots), otherwise prefills via SP-CED for a cold prompt >= 64 tokens (keeping the last token for a `step`), or advances through `VerifyRunner` blocks (K<=6) / `step` for short prompts or prefix continuation, then saves a snapshot before the last token. In two-machine mode, every operation is mirrored by control command.
- `generate_stream` / `generate`: token-by-token or speculative generation loop, stop tokens (EOS and `<|EOT|>`), stop strings, incomplete UTF-8 (replacement character held back), safe decode, final statistics.
- **Integrated speculative mode**: DSpark + SpecPilot + n-gram lookup (see §11); exact lossless verification, Leviathan rejection/sampling for T>0.

### 8.8 Follower protocol (`CMD_*`)

Rank 1 runs `follow_loop()` after `load_all()`; commands are sent by the leader via `Link.send_cmd(op, format, ...)`:

| Code | Command | Payload / effect |
|---:|---|---|
| 1/2/3/98/99 | `PING/RESET/STEP/READY/QUIT` | Defined in `altas_dist`; `STEP` = `<i` token, runs `step` + `greedy_token`. |
| 4 | `CMD_PREFILL` | `<N i` ids; CED prefill, then `greedy_token`. |
| 5 | `CMD_STEP_MULTI` | `<K i` ids; `VerifyRunner.verify(ids)`. |
| 6 | `CMD_DSPARK_LOAD` | Loads `DSparkDrafter`. |
| 7 | `CMD_DSPARK_FEED` | `<iii` `(src_mode, idx_pos, abs_pos)`; feeds DSpark from `cap_h1` or `VerifyRunner.cap_h`. |
| 8 | `CMD_DSPARK_DRAFT` | `<iiIi` (+ optional 32 floats `pilot_gate`); greedy draft. |
| 9 | `CMD_REWIND` | `<i` new position; `VerifyRunner.commit` or resets position/history. |
| 10 | `CMD_DSPARK_FEED_K` | `<ii` `(k_acc, pos0)`; feeds K accepted tokens. |
| 11/12 | `CMD_SNAP_SAVE/RESTORE` | Save/restore snapshot (optional index). |
| 13 | `CMD_CED_DSPARK_SEED` | Seeds DSpark from prefill capture. |
| 14 | `CMD_STEP_FULL` | `<i` or `<ifI...>` (token, penalty, rank-1 seen tokens); step with full logits + distributed sampling. |
| 15 | `CMD_PREFILL_DSPARK` | CED prefill with DSpark capture. |
| 16 | `CMD_SRV_INIT_SLOTS` | `<i` max_batch; creates `_srv_slots` and `_srv_batch`. |
| 17 | `CMD_SRV_SLOT_OP` | `<iii` `(op, sid, arg)`: clear, copy_to_active, copy_from_active, snapshot, restore, free_snapshot, snapshot_active. |
| 18 | `CMD_SRV_BATCH_STEP` | B requests, slot/token ids, optional penalties + seen-token lists; runs `_srv_batch.step_batch` and matching sampling. |
| 19 | `CMD_SRV_DSPARK_BATCH` | B, draft_k, sampling flag, slots, tokens, lookup drafts/lengths, sampling parameters; batched DSpark. |
| 20 | `CMD_DP_STEP` | `B_tot`, `B0`, rank-1 slots/tokens; `DPBatchRunner.step_dp`. |
| 21 | `CMD_STEP_MULTI_FULL` | Multi-token verification with full logits + batched sampling. |
| 22 | `CMD_STEP_MULTI_PF` | `VerifyRunner.verify(ids, is_prefill=True)`. |
| 23 | `CMD_PREFILL_FULL` | Full prefill without CED (all layers on all tokens). |
| 24 | `CMD_DSPARK_DRAFT_SAMP` | Sampled DSpark draft (temperature/top-p/top-k/seed + gate). |
| 25 | `CMD_READY` | Follower→leader load barrier. |
| 26 | `CMD_PREFILL_CONT` | `<iii...` `(N, feed_from, feed_ds, ids)`; prefill continuation via `continue_native_prefill`. |
| 27 | `CMD_SRV_PREFILL_PACK` | Packed prefill for several requests (M items, any_sample, use_ds, need_head). |
| 28 | `CMD_SRV_PREFILL_CED_PACK` | Packed multi-slot CED prefill (K prompts). |

`follow_loop` processes messages sequentially and maintains the same GPU/CPU state as the leader (slots, snapshots, DSpark, batch).

### 8.9 `model.py` CLI

`python models/deepseek_v41/model.py`:

- `--rank 1`: follower mode (listens on `Link.listen`, loads, runs `follow_loop`).
- `--two-machines --peer ... [--peer2 ...] [--dual] [--transport tcp|usb4|tbstream] [--port N]`: two-machine leader, launches `PeerProcess` then exchanges/generates.
- Single-machine: `--full` generates from the prompt; otherwise runs a projection micro-benchmark (`--layer`, `--rows`, `--rounds`) on `wq_a`, `wq_b`, `wo_a`, `wo_b`, `wkv`.
- Common options: `--weights`, `--cache-gb`, `--preload-gb`, `--dspark`, `--no-lookup`, `--lookup-max-k`, `--prompt`, `-n/--max-tokens`, `--warm`.

---

## 9. Prefill (`prefill.py`)

### 9.1 `PrefillRunner`

`PrefillRunner(model, batch_size=2048, ubatch_size=1024)` allocates reusable GPU workspace:

- state buffers `h0/h1`, HC pre/post, `x/xn`, `sub`, BF16 exchanges, gate, shared expert, Q/KV/AO/WOA, expert buffers `e_x/e_h/e_h3/e_out`, multi-expert pointer tables, DSA buffers (compressor, indexer, FP4 KV, MXFP4 keys), Engram buffers, and DSpark captures `cap_h[3]`.
- `batch_size` and `ubatch_size` are rounded up to multiples of 128.
- Static BF16/f32 copies of HC weights, DSA `wproj`, and Engram `qk` are cached on the model (`_pf_static_w`) to avoid recopying on resizes.
- `MAX_TE` (max token-expert slots) is `B * n_act` on one machine and `int(B * n_act * 0.72) + 256` on two machines.
- `_ensure_sp_encoder(max_m_loc)` lazily loads dense encoder weights for layers 0..19 (~1.69 GB/machine on two machines) for sequence-parallel (SP) prefill: `sp_q`, `sp_ao`, `sp_woa`, `sp_sh1/3/a`, KV halos, exchange buffers, indexer buffers.

### 9.2 CED (Causal Encoder-Decoder)

Standard prefill `run(token_ids, ced=True, profile=False, capture_dspark=False)` implements CED:

- **Encoder layers 0..19**: forward over all `M_full` prompt tokens.
- **Layer 20 transition**: projects global KV for all `M_full` tokens directly from `H_20` (BF16 WMMA), quantizes it to FP4 (288 B) and indexer keys to MXFP4 (64 B + 4 B); then **truncates the decoder**: only the last `window = 128` tokens are kept for layers 20..39 (bounded SWA replay).
- **Decoder layers 20..39**: forward over the last `min(M_full, 128)` tokens with causal attention over the projected global KV and the window.
- `capture_dspark=True`: captures the HC mean of layer 37, 38, 39 inputs for the last `min(M, 128)` tokens to seed DSpark after prefill.
- Optional profiling via `ALTAS_PROFILE=1` and log `ALTAS_PROFILE_FILE`.
- `m._pf_admit_left` initialized from `ALTAS_PREFILL_ADMIT` (512) for expert admission during prefill.

### 9.3 Two-machine SP encoder

When `world == 2`, `ced=True`, and `M_full >= 512`, `_run_sp_encoder` splits encoder layers:

- Each rank owns a subset of tokens: 50/50 if `M_full <= 1024`, otherwise 54/46 (64-token aligned) to balance causal cost (longer KV and indexer on the first rank).
- Each rank computes its block of layers 0..19 locally: **no attention allreduce**, only a `window * head_dim` KV halo (256 KiB) is exchanged at boundary positions.
- For the indexer, global candidates are exchanged compactly; tokens and Engram are local to the rank (no Engram allreduce).
- Tokens are processed in micro-batches (`ubatch`); routed experts remain EP=2 with necessary routing/token exchanges.
- At the end, rank 0 holds activations for its token range and rank 1 for the other range; the layer-20 CED transition projects global KV over all tokens, then the decoder processes only the last 128 tokens.

### 9.4 Prefill MoE

`_run_moe_local(...)` uses a "hit-first split-launch" strategy:

- Separates cached experts (processed immediately on GPU) from cold experts (NVMe reads launched in parallel).
- Groups tokens by expert and uses multi-expert kernels (`_me`) and WMMA variants (`k_wmma_mxfp4_v3_me`, `k_p8_*_me`) for experts receiving multiple tokens; single-token experts use dedicated GEMV kernels.
- For small counts, pointer tables launch several experts in one dispatch; for large counts, multi-expert WMMA.
- Reduces outputs in the exact required order to stay bit-exact.
- GPU BF16 allreduce (`_gpu_bf16_allreduce`): f32→bf16 conversion, raw/tagged exchange, then `k_bf16_add_f32` on GPU (no CPU conversion).

### 9.5 Packed multi-slot prefill (`run_packed`)

`run_packed(seqs, slots, batch_runner, ced=True, use_ds=True, any_sample=False, reqs=None, rngs=None)` processes K >= 2 independent prompts (sum <= `batch_size`) in one pass:

- Each prompt is hashed by Engram independently (hasher reset between prompts) and tokens are concatenated with per-request offsets.
- **Request-boundary SP=2**: picks the split point `k_split` that balances lengths across ranks; each rank processes whole requests, eliminating KV halo and any cross-rank encoder compressor dependency.
- Block-diagonal causal attention per request (per-request indices and positions, multi-token/multi-position kernels), per-request RoPE (`k_rope_multi`), per-request Engram.
- Flat layer-20 compressed KV buffer (`pk_l20_ckv`, `pk_l20_ik`, `pk_l20_iks`) shaped `(B, 288/64/4)`.
- Decoder: only the last `min(len, 128)` tokens of each request; LM head applied to the last token of each request (`k_argmax_batch` or batched sampling depending on `any_sample`).
- Updates each slot (`win_kv`, `comp_kv`, `idx_k`, `ds_win_kv`, `pos`, `tokens`, Engram history, `SlotLookup`/`DraftGate` reset) and feeds DSpark in 64-token batches (`feed_main_batch`).
- Returns the list of first tokens for each slot.

---

## 10. Continuous batching and serving adapter (`batch.py`)

### 10.1 `DS41KVSlot`

Isolated KV state per conversation:

- If `share_native=True` (used by the native B=1 active slot and `continue_native_prefill`), points directly to model buffers (`win_kv`, compressed caches, ratio>1 staging) → zero copy.
- Otherwise allocates its own `win_kv` (window+64), initial compressed/indexer KV caches (4096 tokens, ×4 growth up to `max_seq`), ratio>1 staging, and DSpark windows (`ds_win_kv` per DSpark block).
- `ensure_capacity(need_pos)` grows caches by reallocation and copy; for `share_native`, calls `model.ensure_kv_capacity`.
- `clear()` resets position/tokens/hasher and zeroes; `copy_from_active()` / `copy_to_active()` transfer state between slot and model; `snapshot()` / `snapshot_active()` capture a compact CPU state (window, compressed KV, indexer keys, staging, DSpark windows, Engram history) and `restore()` reinstalls it.

### 10.2 `BatchDecodeRunner`

Takes `model`, `verify_runner`, and `max_batch` (up to 128). It reuses `VerifyRunner` buffers and graphs for small batches and adds two engines:

- **Medium** (`_ensure_medium`, `_step_tokens_medium`): zero-copy PM4 graphs for `N = 2..192` tokens (covers B=2..64 undrafted and batched DSpark K*B <= 192):
  - `k_rope_multi`, `k_copy_slot_multi`, `k_sparse_attn_2kv_multi`, `k_commit_win_kv`, `k_router_top6_batch`, `k_hc_batch_post_bf16`, `k_reduce_tok_bf16`, `k_hc_mean`;
  - for `N >= 7`, WMMA v3 GEMMs (`k_wmma_fp8_v3`, `k_wmma_mxfp4_v3_me`) and C MoE preparation/emission (`c_medium_moe_*`);
  - multi-slot indexers, compressors (`k_copy_slot_ptrs`, `k_comp_merge2_multi`, `k_quant_fp4_512_multi`, `k_quant_mxfp4_128_multi`), GPU snapshots of ratio>1 state for rollback after speculative rejection.
  - `_get_md_graphs(N, fast_ctx, stage_win)` records graphs by N and context; `k_wmma_fp8_v3` for `N>=7`, chunking into groups of 6 for token-by-token kernels.
- **Large** (`_ensure_large`, `_step_batch_large`): WMMA batch for B=7..128 (WMMA FP8 v2, multi-expert/WMMA MoE, GPU Engram, BF16 WMMA head); used for large batches without DSpark (or above 64 conversations).
- `step_batch(slots, token_ids, any_sample=False)` selects:
  - `2 <= B <= 6`: `VerifyRunner` graphs with multi-slot variants;
  - `6 < B <= 64`: `_step_tokens_medium`;
  - `B > 64`: `_step_batch_large`.
- `prefill_pack_medium(slots, seqs, pos0s, finals, any_sample, use_ds, need_head, reqs, rngs)`: packed prefill for several requests (chunks <= 64 tokens) with slots, positions, optional head/sampling; updates window KV (staging then commit), Engram, DSpark, and returns final tokens.
- `continue_native_prefill(m, batch_runner, token_ids, feed_from=0, feed_ds=False)`: prefill continuation on active state via `_step_tokens_medium` (N=2..64) and window row commit, with optional DSpark feed.

### 10.3 Batched DSpark (`step_dspark_batch`)

`step_dspark_batch(slots, last_tokens, draft_k=3, lookup=None, lookup_mlen=None, temps=None, top_ps=None, top_ks=None, rngs=None)`:

- Limits `dk = min(draft_k, max(1, 192 // B - 1))` so total rows (`B*(1+dk)`) stay <= 192.
- Calls `DSparkDrafter.draft_batch` (one shared pass for all slots), with confidence cutoff `pcum_b` depending on B and sampled mode (0.14 in sampling, 0.18/0.20/0.22 in greedy depending on B).
- In greedy mode, computes per-slot lookups (`SlotLookup`) via `compute_lookup`, then per-slot `DraftGate` competition: leader (rank 0) chooses DSpark or lookup, caps draft count by budget `VERIFY_ROWS // B - 1`, and broadcasts chosen lengths to rank 1 via `take_lens` exchange.
- Concatenates `[last_token] + drafts` per slot, verifies everything in one pass (`_step_tokens_medium` or `step`), then:
  - **greedy**: accepts the prefix while `pred == draft`, then the bonus token; truncates at first EOS/EOT; updates slot (position, tokens, Engram, ratio>1 staging); grouped window commit (`_commit_win_kv_batch`).
  - **sampling T>0**: packs target top-256 logits, exchanges between ranks, then `verify_sample_from_packed` performs exact Leviathan p/q rejection with drafter distributions `q`; rank 0 decides accepted tokens and broadcasts `n_acc` counts to rank 1.
- Feeds DSpark with accepted tokens: `feed_main` for B=1 and `feed_main_batch` otherwise, restoring/updating slot `ds_win_kv` windows.

### 10.4 `DS41ServeAdapter`

Implements the `altas_serve` contract:

- `max_batch` 1..128, `max_seq`, `stop_token_ids = {eos, eot}`, `max_spec_tokens` = 1 + max(vf.max_k-1, lookup max k).
- Tokenizer/chat: `encode_chat`, `encode_text`, `decode_tokens`, `parse_output`, `make_stream_splitter`.
- Slot lifecycle: `alloc_slot`, `clear_slot`, `snapshot_slot`, `snapshot_active_slot`, `restore_slot`, `free_snapshot`, `_bind`, `_unbind`, `_flush_active` — every operation is mirrored to rank 1 via `CMD_SRV_SLOT_OP` in two-machine mode.
- `prefill_slot`:
  - for a cold prompt >= 64 tokens: SP-CED on the first `min(len-1, ALTAS_PF_MAX_CHUNK=2048)` tokens, then continuation of the rest in blocks <= `ALTAS_PREFILL_CONT_MAX` (default 64, clamped 7..64) via `continue_native_prefill`, then snapshot before the last token;
  - otherwise: resume from `cached_len`, advance in `continue_native_prefill` blocks (if `cont_max >= 7`), else `VerifyRunner` (K<=6), else `step`; intermediate snapshot;
  - final step and sampling of the first token; DSpark feed if enabled.
- `prefill_slots_batch(items)`: packed prefill for short requests/continuations (chunks <= 64 tokens, sum <= 64 per scheduler call), mirrored by `CMD_SRV_PREFILL_PACK`.
- `prefill_slots_ced_pack(items)`: packed multi-slot CED prefill (K>=2, sum <= 2048), mirrored by `CMD_SRV_PREFILL_CED_PACK`.
- `step_speculative(sid, req)`: B=1 path with DSpark + SpecPilot + lookup + `VerifyRunner`; greedy acceptance or exact T>0 sampling, EOS handling, `feed_main_k`, commit/rewind, `_spec_kstats` statistics.
- `step_batch(slot_ids, tokens, reqs)`: B=1 through native slot, B>=2 through `BatchDecodeRunner`; greedy or batched sampling; mirrored by `CMD_SRV_BATCH_STEP`.

---

## 11. Speculative decoding

### 11.1 `VerifyRunner` (`verify.py`)

`VerifyRunner(model, max_k=6)` verifies K=2..6 tokens in **one shared pass** on the decode path:

- Dedicated `[K, ...]` buffers for HC, Q/KV, AO/WOA, gate, shared experts, Engram, outputs, top-k, DSpark captures `cap_h[3]`.
- Exact causal attention indices for each verified token: the window is extended by `win_ext=64` ("win+k") and the K candidate keys are written into `win_kv[win : win+K]`, guaranteeing token i cannot see future tokens j>i; `commit(new_pos)` then writes accepted rows into the ring.
- Prebuilt index tables `idxs_r0/r1/r2` for window, ratio=1, and ratio=2.
- Per-K PM4 graphs (`_build_graphs(K, fast_ctx, fused_attn)`): multi-token Engram (one pass `k_f8_6144_n1t{K}r16` or GPU dequant + `k_engram_gate_batch`), KV copy `k_copy_slot_batch`, attention `k_sparse_attn_2kv_batch`, router `k_router_top6_batch`, HC `k_hc_batch_post_bf16`, reductions `k_reduce_tok_bf16`, multi-token head.
- Optimizations: zero-drain FFN (emit `gr3_gate` → `submit()` → `gr3_sh` right behind; CPU waits for the `gr3_gate` fence and prepares MoE while GPU runs the shared expert), headerless raw BF16 exchange, balanced 54/46 distinct-expert assignment based on bandwidth (when `ALTAS_SPLIT_MOE=1`).
- C fast path `c_verify_moe_fast` when available, otherwise Python preparation.
- `is_prefill=True`: does not update decode cache counters (used for prefill continuation).
- `commit(new_pos)`: updates `model.pos`, Engram history, and restores ratio>1 compressor staging state at the right token.

Measurement/prediction options in `VerifyRunner` (off by default):

- `ALTAS_PRED_PROBE=1`: measures n+1 prediction accuracy (`_probe_sp_start`, `_probe_layer`, `_probe_report`).
- `ALTAS_PREFETCH_LENS=1`: prefetches predicted cold experts for L+1; knobs: `ALTAS_PF_TOPK=2`, `ALTAS_PF_MAX=1`, `ALTAS_PF_INFLIGHT=8`, `ALTAS_PF_MIN_LAYER=1`, `ALTAS_PF_MAX_LAYER=39`, `ALTAS_PF_SKIP_LAYERS` (list), `ALTAS_PF_MIN_VOTES=1`, `ALTAS_PF_ALLOW_EVICT=0`.
- `ALTAS_SPLIT_MOE=0` disables distinct/balanced expert assignment across ranks.

### 11.2 `DSparkDrafter` (`dspark.py`)

DSpark is a **3-layer** speculative drafter (`mtp.0..2`), with block size 5, 128 experts, and top-3 per layer:

- Targets: HC-averaged hidden states of target layers 37, 38, 39 of the main model.
- `load()`:
  - `main_proj[0..2]` FP8S (projection of the 3 concatenated hidden states), `main_norm` BF16, `final_norm` BF16;
  - confidence head `mtp.2.confidence_head.proj` f32;
  - Markov head `mtp.2.markov_head`: BF16 embedding + 4-bit quantized output matrix (`k_quant_mk_i4`);
  - FP8S or 4-bit copy of `lm_head` for drafting: i4 head by default (`k_quant_head_i4`), or `ALTAS_DSPARK_HEAD=i6` to reuse `m.head_i6`;
  - DSpark block weights (attention/KV/experts) loaded from `mtp.*` and split TP/EP like the main model.
- `feed_main(h37,h38,h39,pos,sync)` / `feed_main_k(...,K,pos0,sync)`: updates KV windows and internal state of the 3 DSpark blocks from model hidden states (1 or K tokens), with correctly ordered barriers.
- `draft(anchor_token, pos, pmin, max_k, pcum, return_confs, temperature/top_p/top_k/draft_seed/return_q, pilot_gate)`:
  - proposes up to `max_k` tokens in one pass;
  - early confidence cut before the LM head (`pmin_head`) and before each Markov head;
  - cumulative confidence threshold `pcum`;
  - optionally returns per-position confidences and `q` distributions (for Leviathan T>0 rejection);
  - can receive the `pilot_gate` (32 floats) so rank 1 cuts at exactly the same point as the leader without extra round trips.
- Batched mode:
  - `feed_main_batch(slots, cap_h, offsets, n_accs, pos0s)`: feeds all slots in one pass; HC chunks 16/8/<=6; updates each slot's `ds_win_kv`;
  - `draft_batch(slots, last_tokens, draft_k, pmin, pcum, temps, top_ps, top_ks, rngs)`: one shared pass for B=2..16 (or more depending on budget); in T>0 generates exact `q` distributions; `draft_k` bounded by verification budget.
- `reset()` zeroes windows and state; `ALTAS_DSPARK_KCAP` (default 64, clamped 32..256) controls an internal capacity.
- `ALTAS_DSPARK_PCUM` (default 0.12) tunes the cumulative threshold on the single-token server path.

### 11.3 `SpecPilot`

Adaptive controller for single-token speculative decoding:

- Tracks `t_step`, `t_draft`, `t_ver[2..6]`, a cold-miss overhead per "miss unit" (`_miss_scale(K) = 1 + 0.55*(K-1)`), and Beta acceptance statistics per `(position, confidence bucket)`.
- 5 confidence buckets: `<0.22`, `0.22..0.42`, `0.42..0.65`, `0.65..0.85`, `>=0.85`.
- `choose_k(confs)` maximizes expected throughput `expected_tokens / (verify_time(k+1) + t_draft)`; `should_draft()` applies a 3-step cooldown after 3 warm steps that are too slow.
- `export_gate()` produces 32 deterministic floats (timings + probabilities) sent to rank 1 and/or the drafter for an identical early cut.
- `can_improve_from(...)` enables an exact early cut inside `draft()` (skip head computation if the tail cannot beat the current rate).
- `observe_step`, `observe_draft`, `observe_verify` update timings (asymmetric exponential averages, physical warm slope floor 5..14 ms per verified row) and acceptance rates; cold misses do not trigger cooldown.

### 11.4 N-gram lookup and `DraftGate` (`ssd_opt.py`)

- `SlotLookup`: incremental index `{key of LOOKUP_KEY tokens -> occurrence end(s)}`, up to `LOOKUP_CHAIN` candidates per key, window `LOOKUP_WINDOW` (65536 n-grams max per slot, purged beyond).
  - `draft(toks, max_k, last_tok)` searches for the longest earlier match of the current suffix (max length `LOOKUP_MATCH_CAP`, default 64), ties go to the latest occurrence, requires `LOOKUP_MIN_MATCH` (default 3), and proposes up to `max_k` following tokens.
  - `prompt_lookup_draft` provides a simple history version (suffix match up to 16 tokens, min 4, max_k 5).
- `DraftGate`: chooses per slot between DSpark (`ds`), short lookup (`lkS`, match < 8), and long lookup (`lkL`, match >= 8).
  - Conditional acceptance probabilities per depth, updated by EMA (`alpha=0.1`) after each step.
  - Compares expected accepted tokens (including anchor) per cost `(c0=2 + n_drafts + 1)`; periodic probe every 16 refusals lets a source recover after a conversation shift.
- Disable: `--no-lookup` or `ALTAS_LOOKUP=0`; `--lookup-max-k` or `ALTAS_LOOKUP_MAX_K` bounds draft count.

---

## 12. DP=2 + EP=2 engine (`dp_batch.py`)

`DPBatchRunner(model, max_local=144)` implements a data-parallel attention / expert-parallel MoE architecture across 2 machines:

- Conversation split: rank 0 owns ~54% of slots, rank 1 ~46% (`B0` passed to `step_dp`), up to `max_local` slots per machine (144 default; 64 in usage description), total up to 128 conversations.
- `ensure_ready()` lazily loads full-width dense weights (attention `wq_b/wo_a/wo_b`, shared expert, `attn_sink`, Engram `wkv`) and the full BF16 LM head (entire vocabulary), plus DP buffers (`B_LOC` aligned to 128, `B_TOT`, up to `B_TOT * n_act` token-expert slots).
- `step_dp(local_slots, local_tids, B_tot, B0, profile=False)` runs one full 40-layer step for `B_tot` conversations:
  - **Zero attention, Engram, shared-expert, or head allreduce**: each rank computes attention and Engram locally for its own slots with full-width weights.
  - Only EP=2 MoE exchanges occur: send BF16 normalized activations and routings (top-6 per token) between ranks, compute locally owned experts (disjoint cache), send outputs back and reduce weighted.
  - Uses WMMA kernels (`k_wmma_fp8_v3`, `k_wmma_bf16_gemm`, `k_engram_deq_bf16`, `k_engram_gate_batch`, etc.), local per-slot compressor/indexer, and full BF16 LM head.
  - Returns greedy next tokens for all `B_tot` conversations on both ranks.
- This engine is wired into the follower loop via `CMD_DP_STEP` and can be driven by a low-level client; it is not connected to the default HTTP `ContinuousScheduler` (`BatchDecodeRunner` + `DS41ServeAdapter` are the standard server path).

---

## 13. Engram, tokenizer, and chat

### 13.1 `engram.py`

- `build_compressed_token_map(tokenizer)` normalizes each token text: Unicode NFKC then NFD, strips diacritics (`Mn`), lowercases, collapses whitespace; special tokens kept as-is; builds a `token_id -> compressed id` table.
- `EngramHasher(hp, tokenizer)`:
  - generates distinct primes per `(Engram layer, n-gram order, head)` above `engram_vocab_size`;
  - generates deterministic pseudo-random multipliers (seed `10007 * layer_id`);
  - `step(token_id)` appends the compressed token to history, pads with `pad_id`, computes for each n-gram (`1..max_ngram-1`) a polynomial/XOR hash modulo the head prime, adds a per-layer/head offset to produce **24 hash indices** per Engram layer.
  - `reset()` clears history.

### 13.2 `engram_cache.py`

- `EngramScaleTable`: **lossless** compressed representation of E8M0 scales (8 bytes per row, 384M rows/layer ≈ 3 GB/layer).
  - 1-bit format: 4-symbol table (top-2 for common case + 2 exception codes), `packed (N,1) uint8` (1 byte/row), `exc_ids (M,) uint32`, `exc_codes (M,2) uint8` (top-4), and raw fallback `raw_ids (R,) uint32` + `raw_vals (R,8) uint8` for values outside top-4.
  - legacy 2-bit format: `packed (N,2) uint8`, `exc_ids`, `exc_vals (M,8)`.
  - ~1 GB for the 2 layers instead of 1.54 GB at 2-bit; `__getitem__(hids)` reconstructs exact 8 bytes in microseconds, without NVMe page faults.
  - `save_npz` / `load_npz` (atomic `.tmp` + `replace`), `from_arrays`, `nbytes`.
  - `_mlock_arrays` pins arrays in RAM (`mlock`) unless `ALTAS_MLOCK_ENGRAM=0`.
- `EngramWeightTable(path, data_offset, shape, workers=32, cache_rows=None)`:
  - reads FP8 Engram weight table rows (256 bytes/row) via parallel grouped `pread` (thread pool);
  - supports O_DIRECT (`ALTAS_ENGRAM_ODIRECT`, default 1) for batches >= `ALTAS_ENGRAM_ODIRECT_MIN_ROWS` (default 192), otherwise buffered `pread`;
  - optional byte LRU cache (`ALTAS_ENGRAM_ROW_CACHE`, default 0);
  - deduplicates indices for batches >= 32, then reindexes.
- `EngramScaleTable` and `EngramWeightTable` are registered in `model.py` via `m._engram_scale_table` / `_engram_weight_table`.

### 13.3 `tokenizer.py`

Pure-Python BPE tokenizer reading `tokenizer.json` (Hugging Face format):

- Loads `model.vocab`, `added_tokens` (special and non-special), `merges`; builds `id_to_tok`, `vocab_size`, `bos_id` (`<｜begin▁of▁sentence｜>`, default 0), `eos_id` (`<｜end▁of▁sentence｜>`, default 1), `pad_id` (`<｜▁pad▁｜>`, default 2).
- Pre-tokenization: split by added tokens (regex of longest strings first), then isolate numbers, CJK characters, then main patterns (regex `_find_main`).
- Encodes strings to UTF-8 bytes through the GPT-2 byte-level table (`_B2U`), applies BPE merges in rank order, handles character/byte fallbacks; merge cache (cleared beyond 65536 entries).
- `decode(ids, skip_special=False)` rebuilds UTF-8 bytes, handles added tokens (flushes buffer); `decode_single_raw(tid)` decodes a single token like the Rust backend for Engram hashing.

### 13.4 `chat.py`

- Token constants: `BOS`, `EOS`, `SYS`, `USR`, `AST`, `IMG`, `DSML`, `<think>`, `</think>`.
- `format_chat(messages, ...)`:
  - normalizes roles (`developer` → `system`), merges consecutive user messages, converts tool results into `tool_result` blocks and reorders them to match preceding assistant `tool_calls`;
  - handles multimodal blocks (`text`, `image`, `image_url`) and rejects the image placeholder in text;
  - supports `thinking_mode` (`thinking`/`chat`), `thinking`/`enable_thinking`, `reasoning_effort` (1..100 or `none/minimal/low/medium/high/xhigh/max` via `EFFORT_MAP`), `drop_thinking` (strips reasoning from older turns unless tools are present), `tools`, and `response_format`;
  - renders tool schemas in DSML format (`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter ...>`).
- `parse_tool_calls(text)`: extracts DSML calls and returns `(clean_text, tool_calls)` in OpenAI format (`id`, `type=function`, `function.name`, `function.arguments` JSON); handles string parameters (`string="true"`) or JSON parameters.
- `parse_assistant_output(raw_text, is_thinking)`: splits `reasoning_content` (before `</think>`) from `content`/`tool_calls`; if the model stops before `</think>`, returns everything as reasoning.
- `StreamSplitter(is_thinking)`: incremental parser emitting `(kind, text)` with `kind` = `reasoning` or `content`, holding partial suffixes of `</think>` and DSML tags, accumulating call blocks and returning them in `flush()` with `tool_calls`.

---

## 14. LM head and Forge kernels (`head_asm.py`, `ops_asm.py`, `wmma_asm.py`, `wmma_v2.py`, `kernels.py`)

### 14.1 `head_asm.py`

- `k_quant_head_i6`: quantizes `head.weight` BF16 to 6 bits (16 weights / 12 bytes) + scale + Cauchy-Schwarz bound `bd` (~4 ms).
- `k_head_i6_s1_t1..6`: stage 1 (approximate 6-bit dot product) for 1..6 tokens, reads the matrix once.
- `k_head_thr`: computes `||x|| * 1.0001` and threshold `T = max_r(ap - bd*||x||) - delta` for K tokens (~20 µs).
- `k_head_i6_s2`: exact BF16 stage 2 only on surviving ~0.35% of rows; bit-identical to `k_bf16_gemv_u4` (verified by tests).
- `k_quant_head_i4` / `k_head_i4_t5`: 4-bit quantization and 4-bit draft head for 5 tokens (~0.75 ms), used by DSpark.
- `k_argmax_batch`: argmax over 1..K rows; `k_top_filter_batch`: GPU top-k extraction (threshold filter) for 1..8 rows × 512 slots.
- `k_quant_mk_i4`, `k_mk_i4_add`, `k_mk_i4_add_batch`, `k_mk_i4_add_m`: 4-bit DSpark Markov head (weighted token-row addition).

### 14.2 `kernels.py`

Generation entry point for DeepSeek-V4.1. It assembles:

- canonical MXFP4 expert kernels `k_p8_<K>_t<NT>` and `k_p8_<K>_t<NT>_me` for `K ∈ {5120, 2304}`, `NT ∈ {1,2,3,4}` (multi-expert `_me` variants for `t2..t4`): one wave handles 8 rows, E2M1 decode via LDS table, 8 accumulators per token, exact reduction tree, E8M0 scale `2^(scale+14-127)`;
- FP8S kernels `k_f8_{1152,1280,2304,4096,5120,6144,8192}_n1t{1..6}r16` (plus `r8` for 1152, `g1024` for 4096): 1 to 6 tokens, row replication 16 (or 8) to saturate CUs, grouped variant `g1024`;
- experimental probes only with `DS_PROBES` (`k_fm_*`, `k_fs_*`, `k_rd_*`) — never included in the default embedded module;
- calls to `ops_asm.build_all()`, `wmma_asm.build_all()`, `head_asm.emit_all()`, `wmma_v2.emit_all()`.

Development parameters: `DS_PARAMS` overrides kernel parameters (`base:key=value,...;...`), `DS_VARS` adds variants (`base:tag:knobs,...`), `DS_LIST` prints a dimensions table (threads, LDS, VGPR, SGPR). Total generated by default is **176 kernels** (verified by running `kernels.py`).

### 14.3 `ops_asm.py`

Main families:

- **Normalization / vectors**: `k_rmsnorm`, `k_vec_ss` (inverse RMS), `k_vec_ss_batch`, `k_tsum`, `k_reduce_add_rows`, `k_reduce_add_bf16`, `k_reduce_tok_bf16`, `k_gather_rows_bf16`, `k_copy_slot`, `k_copy_slot_dyn`, `k_copy_slot_multi`, `k_copy_slot_batch`, `k_copy_slot_ptrs`, `k_commit_win_kv`.
- **RoPE / attention**: `k_rope`, `k_rope_dyn`, `k_rope_multi`, `k_sparse_attn`, `k_sparse_attn_2kv`, `k_sparse_attn_2kv_dyn`, `k_sparse_attn_2kv_batch`, `k_sparse_attn_2kv_multi`.
- **Projections / MoE**: `k_bf16_gemv`, `k_bf16_gemv_u4`, `k_bf16_gemv_t2..6`, `k_f32_gemv_sk8`, `k_f32_gemv_sk8_t2..6/8/16`, `k_mxfp4_gemv`, `k_mxfp4_gemv_nt`, `k_mxfp4_w1w3_me`, `k_mxfp4_w2_me`, `k_swiglu`, `k_swiglu_me`, `k_add_scaled`, `k_f8sw_1280_l16`, `k_quant_mxfp4_128` (+ `_slot`, `_dyn`, `_multi`), `k_quant_fp4_512` (+ `_slot`, `_dyn`, `_multi`).
- **Indexer**: `k_indexer_score_fp4`, `k_indexer_score_fp4_cand` (block/candidate scoring and top-k selection up to 1M context).
- **Hyper-Connections**: `k_hc_pre`, `k_hc_pre_buf`, `k_hc_post`, `k_hc_post_bf16`, `k_hc_sinkhorn`, `k_hc_sinkhorn_sk8`, `k_hc_batch_pre`, `k_hc_batch_post`, `k_hc_batch_post_bf16`, `k_hc_sinkhorn_batch`, `k_hc_mean`.
- **Router / head**: `k_router_top6`, `k_router_top6_batch`, `k_engram_gate_batch`.
- **Compressor**: `k_comp_merge2`, `k_comp_merge2_multi`.

### 14.4 `wmma_asm.py`

- WMMA BF16: `k_wmma_bf16_gemm` (128×128×32 tile, 8 waves, 80 B/row LDS with no bank conflicts), `k_wmma_bf16_m64n16`.
- WMMA FP8 / MXFP4: `k_wmma_fp8_gemm`, `k_wmma_fp8_gemm_grp4`, `k_wmma_fp8_gemm_64`, `k_wmma_mxfp4_gemm_128`, `k_wmma_mxfp4_gemm_64x64`.
- Conversions / dequantization: `k_f32_to_bf16`, `k_f32_to_bf16_rn`, `k_bf16_to_f32`, `k_zero_f32`, `k_mxfp4_to_bf16`, `k_deq_fp4_512_bf16`, `k_engram_deq_bf16`.
- WMMA attention: `k_wmma_causal_win_attn` (causal-window FlashAttention), `k_wmma_mqa_2kv_batch` and `k_wmma_mqa_2kv_multi` (MQA 2-KV suite), `k_wmma_mqa_bf16_32h`, `k_causal_win_attn`, `k_rope_batch`.
- Batch / misc: `k_hc_batch_pre`, `k_hc_batch_post`, `k_hc_sinkhorn_batch`, `k_vec_ss_batch`, `k_copy_slice2d`, `k_gather_rows`, `k_scatter_add_w`, `k_bf16_add_f32`, `k_reduce_tok_w_f32`, `k_engram_gate_batch`.

### 14.5 `wmma_v2.py`

- **WMMA v2** (`k_wmma_fp8_v2`, `k_wmma_mxfp4_v2`, `k_wmma_fp8_v2_grp4`, `k_wmma_mxfp4_v2_me`): 64×128×64 tile, ROWB=144 (zero bank conflicts), global prefetch D=2, fragment double buffer FD=2, early skip of padding rows; LDS ~29.7 KB → 2 workgroups/CU.
- **WMMA v3** (`k_wmma_fp8_v3`, `k_wmma_fp8_v3_grp4`, `k_wmma_mxfp4_v3_me`): 64×64×64 tile, 4 waves, K staggered between waves, for small-batch WMMA phases (N=7..192, medium/DP); grouped and multi-expert variants.

### 14.6 Compact inventory of the 176 generated kernels

- 14 `k_p8_*`: `k_p8_5120_t{1..4}`, `k_p8_5120_t{2..4}_me`, `k_p8_2304_t{1..4}`, `k_p8_2304_t{2..4}_me`.
- 49 `k_f8_*`: `k_f8_{1152,1280,2304,5120,6144,8192}_n1t{1..6}r16`, `k_f8_4096_n1t{1..6}r16`, `k_f8_4096_n1t{1..6}r16g1024`, `k_f8_1152_n1t1r8`.
- The remaining 113 come from `ops_asm.py`, `wmma_asm.py`, `wmma_v2.py`, and `head_asm.py`, including:
  - `k_tsum`, `k_rmsnorm`, `k_rope`, `k_swiglu`, `k_bf16_gemv`, `k_bf16_gemv_u4`, `k_bf16_gemv_t{2..6}`;
  - `k_f32_gemv_sk8`, `k_f32_gemv_sk8_t{2..6,8,16}`, `k_hc_sinkhorn_sk8`, `k_hc_pre_buf`, `k_hc_post`, `k_hc_post_bf16`, `k_vec_ss`;
  - `k_sparse_attn`, `k_sparse_attn_2kv`, `k_sparse_attn_2kv_{dyn,batch,multi}`, `k_copy_slot`, `k_copy_slot_{dyn,batch,multi,ptrs}`, `k_commit_win_kv`, `k_comp_merge2`, `k_comp_merge2_multi`, `k_rope_dyn`, `k_rope_multi`, `k_rope_batch`;
  - `k_mxfp4_w1w3_me`, `k_mxfp4_w2_me`, `k_swiglu_me`, `k_reduce_add_rows`, `k_reduce_add_bf16`, `k_reduce_tok_bf16`, `k_reduce_tok_w_f32`, `k_gather_rows_bf16`, `k_f8sw_1280_l16`;
  - `k_router_top6`, `k_router_top6_batch`, `k_hc_mean`, `k_hc_batch_{post,post_bf16}`;
  - quantizers/dequantizers: `k_quant_{mxfp4_128,fp4_512}` (+ `_slot`, `_dyn`, `_multi`), `k_indexer_score_fp4`, `k_indexer_score_fp4_cand`, `k_bf16_to_f32`, `k_f32_to_bf16`, `k_f32_to_bf16_rn`, `k_zero_f32`, `k_mxfp4_to_bf16`, `k_deq_fp4_512_bf16`, `k_engram_deq_bf16`, `k_engram_gate_batch`;
  - WMMA: `k_wmma_bf16_gemm`, `k_wmma_bf16_m64n16`, `k_wmma_fp8_gemm`, `k_wmma_fp8_gemm_64`, `k_wmma_mxfp4_gemm_128`, `k_wmma_mxfp4_gemm_64x64`, `k_wmma_causal_win_attn`, `k_wmma_mqa_2kv_batch`, `k_wmma_mqa_2kv_multi`, `k_wmma_mqa_bf16_32h`, `k_wmma_fp8_v2`, `k_wmma_mxfp4_v2`, `k_wmma_fp8_v2_grp4`, `k_wmma_mxfp4_v2_me`, `k_wmma_fp8_v3`, `k_wmma_fp8_v3_grp4`, `k_wmma_mxfp4_v3_me`, `k_causal_win_attn`, `k_copy_slice2d`;
  - `k_argmax_batch`, `k_top_filter_batch`, `k_quant_head_i6`, `k_head_i6_s1_t{1..6}`, `k_head_thr`, `k_head_i6_s2`, `k_quant_head_i4`, `k_head_i4_t5`, `k_quant_mk_i4`, `k_mk_i4_add`, `k_mk_i4_add_batch`, `k_mk_i4_add_m`;
  - misc: `k_add_scaled`, `k_vec_ss_batch`, `k_hc_sinkhorn_batch`, `k_bf16_add_f32`, `k_hc_batch_pre`.

(The exact list is regenerated at every build in `build/models/deepseek_v41/kt.h` and visible via `./altas kernels deepseek_v41`.)

---

## 15. Serving: `altas_serve.py` and `server.py`

### 15.1 `RadixPrefixCache`

- LRU cache of KV snapshots keyed by exact token tuple (`OrderedDict`), capacity `max_entries` (default 32 in the class; server `max_sessions` defaults to 128).
- `put(tokens, snap)`: replaces an existing entry, moves it to the end (MRU), evicts oldest and calls `on_evict(snap)` (used to free the snapshot on rank 1).
- `snapshot_keys()`, `peek_match_len(tokens)`, `match_longest(tokens)`: find the entry whose exact prefix is the longest prefix of the prompt (returns `(snap, length)`), tracks hits/misses.
- `clear()` calls `on_evict` on all entries; `__len__`.
- The scheduler uses it to:
  - share system/tool prefixes across users and conversations;
  - reuse previous-turn KV (multi-turn);
  - prioritize waiting requests that match an existing prefix (except after 4 `bypasses`);
  - save a turn snapshot (`turn_snap`) before the last prompt token and a final snapshot on request retirement (unless cancelled), for instant continuation.

### 15.2 `ConversationRequest`

Main fields: `req_id`, `prompt_ids`, `max_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `stop_strs` (string or list), `seed`, `is_thinking`, output queue `out_q`, `slot_id`, `next_tok`, `gen_ids`, `seen_set`, UTF-8 decode counters, `finish_reason`, `cached_tokens`, metrics (`prefill_ms`, `t_decode0`, `t_submit`), `bypasses`, `done`, `cancelled`.

### 15.3 `ContinuousScheduler`

Single-loop thread (`altas-scheduler`):

1. **Reset**: if `reset_cache()` was requested, clears `RadixPrefixCache` and clears free slots; notifies callers.
2. **Admission** (`_admit_waiting`):
   - while free slots and waiting requests exist, picks the next request (preferring the best prefix match if >1 waiting);
   - restores a prefix snapshot if matched, otherwise clears the slot; reserves the slot;
   - **Packed CED prefill**: if the adapter exposes `prefill_slots_ced_pack`, `ALTAS_CED_PACK != 0`, at least 2 cold requests (`matched_len == 0`), lengths 2..1536, and zero `presence_penalty`, groups batches of <=64 requests with sum <= `ALTAS_CED_PACK_MAX` (default 2176, clamped 256..2304); calls `prefill_slots_ced_pack` and finishes admission with the first token for each request.
   - **Chunk-packed prefill**: for remaining requests (often prefix-cached) with remaining length 2..128 and no penalty, splits into micro-batches of at most 64 tokens (at most 32 tokens per prompt when >=2 remain) and calls `prefill_slots_batch`; each request gets its first token after its final chunk.
   - **Fallback**: individual `prefill_slot(sid, prompt_ids, matched_len, req)`.
   - Sends a `meta` event (`prompt_tokens`, `cached_tokens`, `prefill_ms`); adds to `_active` unless `max_tokens <= 0` (immediate retirement). An admission error frees slot/request, sends `error`, and a fatal transport error stops the loop.
3. **Retirement of cancelled requests** before any GPU compute.
4. **B=1**: if `use_speculative` and `step_speculative` available, no stop strings, and enough room before `max_seq`, calls `adapter.step_speculative(slot_id, req)` returning `(emitted_tokens, next_token)`; otherwise emits the current token then calls `step_batch` on one slot. Tokens are emitted through `_emit_token`, then the request is removed/retired if finished or cancelled.
5. **B>=2**:
   - refreshes the active conversation list;
   - enables **batched DSpark** if `use_speculative`, `2 <= B <= max_b_spec` (`64` if all greedy, else `ALTAS_BATCH_SPEC_MAX_SAMP`, default 16), `min(max_tokens - len(gen_ids)) >= 2`, the adapter exposes `step_decode_dspark_batch`, and all requests have no penalty, no stop strings, and enough room;
   - `draft_k` choice: greedy `5` if B<=32, `3` if B<=48, `2` otherwise; sampling `3` if B<=8, `2` otherwise; bounded by `min_rem - 1`;
   - if available, `acc_lists = step_decode_dspark_batch(...)`: emits `[current_token] + acc[:-1]` and sets `next_tok = acc[-1]`; otherwise emits current tokens then classic `step_batch`;
   - immediately retires finished requests at each step (true continuous batching).
6. **Emission and stopping** (`_emit_token`): stop tokens, `max_tokens`, incremental token decoding with stable prefix for incomplete UTF-8 characters (`\ufffd` held back), retaining `len(stop)-1` characters to avoid emitting a stop-string prefix, stop-string cut, `token` events to the queue.
7. **Retirement** (`_retire`): cleans RNG (`cleanup_request`), if not cancelled and properly finished saves the final snapshot into the prefix cache, frees the slot, logs request statistics, and sends the `done` event (`finish_reason`, prompt/cached/completion tokens, timings, throughput).
8. **`/v1/reset`**: clears the cache and resets all free slots in a way synchronized with the engine thread.
9. **`close(timeout)`**: stops the thread, returns `True` if it terminated; the server avoids GPU/peer teardown if the thread did not stop in time.
10. **`stats()`**: `scheduler_alive`, `active_conversations`, `waiting_conversations`, `max_batch`, `cached_prefixes`, `prefix_hits`, `prefix_misses`.

### 15.4 Model adapter contract

To plug another model under `models/<name>/`:

- attributes: `max_batch`, `max_seq`, `stop_token_ids`;
- encoding/decoding/chat: `encode_chat(messages, **kwargs) -> (ids, is_thinking)`, `encode_text(text) -> ids`, `decode_tokens(ids) -> str`, `parse_output(raw, is_thinking) -> (reasoning, content, tool_calls)`, `make_stream_splitter(is_thinking)`;
- slots: `alloc_slot(sid)`, `clear_slot(sid)`, `snapshot_slot(sid)`, `restore_slot(sid, snap)`, `free_snapshot(snap)` (optional), `cleanup_request(req_id)` (optional);
- inference: `prefill_slot(sid, token_ids, cached_len, req) -> (first_tok, turn_snap_or_None)`, `step_batch(slot_ids, tokens, reqs) -> next_tokens`;
- optional: `step_speculative(sid, req) -> (emitted_tokens, next_tok)`, `max_spec_tokens`, `prefill_slots_batch(items) -> first_tokens`, `prefill_slots_ced_pack(items) -> first_tokens`, `step_decode_dspark_batch(slot_ids, tokens, draft_k, reqs=None) -> acc_lists`.

`server.py` discovers the model without hardcoded names: it loads `models/<model>/model.py`, finds a class exposing `create_serve_adapter()`, and uses `mod.DEFAULT_WEIGHTS` and `mod.open_gpu(lock=True)`.

### 15.5 HTTP/SSE API (`server.py`)

`ThreadingHTTPServer` (CORS `*`, `allow_reuse_address`, `daemon_threads`, backlog 256). Body limit: **32 MiB** (`MAX_BODY_BYTES`), no `Transfer-Encoding: chunked` support (501). JSON requests only; responses `application/json; charset=utf-8` or `text/event-stream; charset=utf-8`.

#### `GET /health`

Returns 200 if the scheduler is alive, 503 otherwise, with:

- `status` (`ok`/`unhealthy`), `model`, `world`, `transport` (`local` on one machine), `dspark`, `max_seq`, `kernels` (loaded kernel count);
- scheduler stats (`active_conversations`, `waiting_conversations`, `max_batch`, `cached_prefixes`, `prefix_hits`, `prefix_misses`, `scheduler_alive`);
- `expert_cache`: `hits`, `misses`, `size`, `max`, `unique_reads`, `rereads`, `pf_keys`, `pf_rereads`, `pf_hits`, `pf_lens_submits`, `pf_lens_used`, `pf_lens_reaped`, `fast_cold_skipped`, `fast_cold_bg_submits`;
- `spec`: timings `t_step`, `t_draft`, `t_ver`, and `kstats` (per-K speculative counters).

#### `GET /v1/models`

Returns `{"object":"list","data":[{"id":<model>,"object":"model","owned_by":"altas"}]}`.

#### `POST /v1/reset`

Clears the prefix cache and resets slots; returns `{"status":"reset"}`.

#### `POST /v1/completions`

Accepted fields: `prompt` (or concatenated `messages` as fallback), `max_tokens` (or `max_completion_tokens`, default 512), `temperature` (default 0.0), `top_p` (default 0.95), `top_k` (default 40), `presence_penalty` (default 0.0), `stop` (string or list), `seed`, `stream`.

- Validation: non-empty prompt, length < `max_seq - 4`, `max_tokens >= 0`, finite temperature >= 0, `0 < top_p <= 1`, `top_k >= 0`, finite `presence_penalty`.
- Non-streaming response: `id` (`chatcmpl-` prefix used for all request types), `object: text_completion`, `created`, `model`, `choices[{index, text, finish_reason}]`, `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`).
- SSE streaming: `data: {"id":...,"object":"text_completion","choices":[{"index":0,"text":...,"finish_reason":null}]}` events, then a final chunk with `text:""` and `finish_reason`, then `data: [DONE]`.

#### `POST /v1/chat/completions`

Fields: `messages` (OpenAI format with `system`, `user`, `assistant`, `tool` roles, `content`/`content_blocks`), `tools`, `thinking_mode`, `thinking`, `enable_thinking`, `reasoning_effort` (default `high`), `drop_thinking` (default `true`), plus the same generation parameters.

- Non-streaming response: `id` (`chatcmpl-...`), `object: chat.completion`, `choices[0].message` = `{role:"assistant", content, reasoning_content?, tool_calls?}`, `finish_reason` (`tool_calls` if tool calls, otherwise scheduler reason), `usage`, `timings` (`prefill_ms`, `decode_ms`, `tok_per_sec`).
- SSE streaming: `chat.completion.chunk` events; deltas separate `reasoning_content` and `content` via `StreamSplitter`; at end of stream, parsed `tool_calls` are emitted in deltas with `index`, then a final chunk with `finish_reason` and `usage`, then `data: [DONE]`.
- If generation fails mid-stream, an SSE event `{"error":{"message":...,"type":"server_error"}}` is sent.
- Client cancellation (socket close) sets `creq.cancelled = True`, removing the request on the next scheduler turn.

#### Error codes

- `400`: invalid JSON, non-object body, invalid `Content-Length`, invalid parameters, empty/too-long prompt.
- `404`: unknown route.
- `413`: body > 32 MiB.
- `500`: internal generation error (non-streaming) or SSE `error` (streaming).
- `501`: `Transfer-Encoding: chunked`.
- `503`: `/health` if scheduler stopped.

### 15.6 Server CLI

`altas serve <model> [options]` (or `python server.py <model>`):

- `--host` (default `127.0.0.1`), `--port` (8080);
- `--weights`, `--two-machines`, `--peer`, `--peer2`, `--dist-port` (7741);
- `--transport tcp|usb4|tbstream` (default `ALTAS_TRANSPORT` or `tcp`);
- `--dspark` (enables verification/DSpark); `--no-lookup` (disables n-gram lookup); `--lookup-max-k`;
- `--preload-gb` (`auto` → 60 GiB), `--cache-gb` (default `ALTAS_CACHE_GB` or 64);
- `--max-seq` (1,048,576), `--max-batch` (64), `--max-sessions` (128).

In two-machine mode, `server.py`:
- for `usb4`/`tbstream`, does not use `peer2` (rails determine cable count);
- for `tcp`, determines `peer2` via `--peer2` or `detect_second_cable()` if `peer == DEFAULT_PEER`;
- launches the follower via `PeerProcess` with `--rank 1`, `--port`, `--preload-gb`, `--weights`, `--transport`, `--cache-gb`, `--no-lookup`, `--lookup-max-k`, and `--dual` if a second cable is used;
- connects with `Link.connect(..., timeout=900)`, then loads the model, creates the adapter and scheduler.

On shutdown (`SIGTERM`/`KeyboardInterrupt`): stops the HTTP server, closes the scheduler, sends `CMD_QUIT`, closes the link, stops the peer process, and releases the GPU if the scheduler stopped cleanly.

---

## 16. Data formats and auxiliary files

> **Repository contents:** none of the weight files, map files, containers, or checkpoints described in this section are stored in this repository. The repository contains only code/tools that generate, read, or verify them; the files live in external weights/checkpoint directories or runtime directories.

### 16.1 Original checkpoint (safetensors)

- `config.json` (or `text_config`): model hyperparameters.
- `tokenizer.json`: vocabulary and BPE merges.
- `model.safetensors.index.json`: `weight_map` tensor → `.safetensors` shard.
- `.safetensors` shards: JSON header prefixed by an 8-byte little-endian length; `data_offsets` per tensor.
- Optional files:
  - `ds41-pop.f32`: float32 routing counts of shape `n_layers × n_routed` (40×384), calibrated by `tools/calibrate_pop.py`;
  - `ds41-owners-asym.bin` / `ds41-owners.bin`: expert ownership, magic `DS41OWN1`, header `<II>` `(L, E)` then `L*E` bytes (0/1);
  - `ds41-predictor.bin`: n+1 predictor, magic `DS41PRD1`, header `<iii>` `(n_layers, dim, n_routed)`, then per layer `has` int32, if `has != 0`: BF16 matrix `n_routed × dim` (uint16) and f32 bias `n_routed`;
  - `repack_v2/engram_scales_l{L}.npz`: Engram scale cache;
  - `repack_v2/rank{r}_experts.bin` + `.idx.json`: v2 expert store.

### 16.2 Single `model.altas` container (`altas-pack` v1)

Produced by `tools/pack_single.py`:

- Header: `<Q` reserve length (8 MiB) + compact JSON padded with spaces, data at `data_start = 8 + 8 MiB`.
- JSON:
  - `format: "altas-pack"`, `version: 1`, `header_reserve`, `data_start`;
  - `tensors`: name → offsets/dtype/shape manifest (4 KiB aligned data);
  - `engram_scales`: per-Engram-layer metadata (`packed_off`, `exc_ids_off`, `exc_codes_off`, `raw_ids_off`, `raw_vals_off`, `table`, `exc_count`, `raw_count`, `bits`, `n_rows`);
  - `experts`: `version: 2`, `layout: "weights_first_compressed_scales"`, `weights_bytes = 17,694,720`, `slot_bytes = 18,800,640`, `record_align = 4096`, `owners_map`, `ranks` (lists `[L, eid, offset, scale_blob_len]`) or `mode: "split"` + `rank_file_pattern` + `rank_counts`;
  - `metadata`: source, ownership map, `hot_frac`, hot/cold ratios, layer count, experts, Engram layers, expert order.
- Read-optimized physical order: 1) dense/BF16/MTP tensors; 2) rank 0 then rank 1 expert stores sorted by popularity (sequential hot prefix), contiguous weights + compressed scale blob + 4 KiB padding; 3) Engram weight tables 2 MiB aligned; 4) compressed Engram scales 2 MiB aligned.
- Raw Engram scales are replaced by the compact 1-bit (or legacy 2-bit) representation.

### 16.3 Split container (`split_container.py`)

- `common.altas`: `altas-pack` v1 header with `experts.mode = "split"` and pattern `experts_rank{rank}.bin`; contains all non-expert tensors + Engram tables + compressed scales (no experts).
- `experts_rank{r}.bin`: `<Q` length header + `altas-experts` v1 JSON:
  `{"format":"altas-experts","version":1,"rank":r,"layout":"weights_first_compressed_scales","weights_bytes":...,"slot_bytes":...,"record_align":4096,"owners_map":...,"entries":[[L,eid,off,scale_len],...]}`, followed by 4 KiB-aligned expert records.
- Lets each node store only its own expert store + the common file, with strict ownership verification at load time.

### 16.4 v2 expert repack store (`repack_experts.py`)

- `rank{r}_experts.bin`: 4 KiB-aligned variable records: weights `[w1.weight | w3.weight | w2.weight]` (17,694,720 B, contiguous for one O_DIRECT `preadv`) + compressed scale blob (for `w1.scale`, `w3.scale`, `w2.scale`, ~145 KB instead of 1,105,920 B) + zero padding.
- `rank{r}_experts.bin.idx.json`: `version: 2`, `layout`, `rank`, `weights_bytes`, `slot_bytes`, `scales_raw_bytes`, `record_align`, `owners_map`, `order: "owners_popularity"`, `experts: [[L, eid, offset, scale_blob_len], ...]`.
- Weights are copied bit-for-bit; only scales are losslessly compressed through `repack_codec.py`.

### 16.5 Scale codec (`repack_codec.py`)

- For each E8M0 scale tensor (uint8), tries `bits=1` (top-2 table + escapes), `bits=2` (top-4), `bits=4` (top-16), and `bits=0` (raw), selecting the smallest blob.
- Per-tensor header: `<B bits><I n_esc>` + table `K=2^bits` bytes + packed data (little-endian packbits for 1 bit, 4 codes/byte for 2 bits, 2 codes/byte for 4 bits) + escape positions (`uint32`) + escape values (`uint8`).
- `encode_scales(scale_arrays)` concatenates three tensors (w1, w3, w2); `decode_scales_into(blob, out_arrays)` writes them directly into target NumPy views.

### 16.6 Engram scale caches (`engram_scales_l{L}.npz`)

- Produced by `tools/repack_engram_scales.py` or embedded in `model.altas`.
- 1-bit format: `table`, `packed (N,1)`, `exc_ids`, `exc_codes (M,2)`, `raw_ids`, `raw_vals (R,8)`.
- Legacy 2-bit format: `table`, `packed (N,2)`, `exc_ids`, `exc_vals (M,8)`.
- Loaded into RAM and pinned (`mlock`) by `EngramScaleTable`; built on the fly if absent.

### 16.7 KV snapshots

- Native model: 4-slot LRU snapshots (`_snaps`) containing position, tokens, KV windows, compressed/indexer KV, ratio>1 staging, DSpark windows, Engram history.
- Server slots: compact CPU snapshots via `DS41KVSlot.snapshot()` / `snapshot_active()` (~4–18 MB depending on length); in two-machine mode, snapshot ids are indexed and stored in mirror on rank 1 via `CMD_SRV_SLOT_OP` (op 3/5/6) and freed when `RadixPrefixCache` evicts them.

---

## 17. Preparation and verification tools (`tools/`)

### 17.1 `tools/kernel-table.py`

Reads an ELF64 `.hsaco`, extracts sections and symbols, parses `.amdhsa_kernels` msgpack metadata (built-in minimal msgpack reader), and generates a C header describing each kernel `kt_<model>`: mangled name, kernarg segment size, and each argument's offset, size, and kind (explicit/hidden). `altas_kfd.py` parses this table to pack arguments the way the compiler laid them out. Used by `altas build`.

### 17.2 `tools/repack_engram_scales.py`

- `--weights <dir>` (required), `--layers` (list, default all Engram layers from config), `--out-dir` (default `<weights>/repack_v2`).
- For each layer, reads `layers.{L}.engram.embed.scale` from safetensors (mmap), builds `EngramScaleTable` (lossless 1-bit), saves `engram_scales_l{L}.npz` (atomic), and prints bit width, exceptions, raw count, and RAM size.

### 17.3 `tools/repack_experts.py`

- `--weights <dir>`, `--rank 0|1`, `--owners-map` (default `ds41-pop.f32`), `--out-dir` (default `<weights>/repack_v2`), `--limit N` (debug), `--atomic` (writes `.tmp` then replaces).
- Computes ownership through `load_owners_asym` from the map (`hot_frac`, `hot_r0_ratio`, `cold_r0_ratio` read from environment or forced by parent tools).
- Sorts owned experts by descending normalized popularity, reads the 6 tensors in contiguous groups (O_DIRECT, 20 MiB buffers), writes weights + compressed scales + 4 KiB padding, then the JSON index; checks tensor sizes (`w1/w3/w2.weight` each 5,898,240 B, scales 368,640 B).

### 17.4 `tools/repack_all.py`

Full pipeline from an original checkpoint (read-only):

- `--weights <dir>` required (full index with routed experts required), separate `--out` (default `<weights>-repacked`), `--ranks 0,1`, `--owners-map`, `--hot-frac`, `--hot-r0-ratio`, `--cold-r0-ratio`, `--skip-engram`, `--skip-experts`, `--skip-verify`, `--with-slim`, `--cleanup-v1`, `--limit`.
- Steps: Engram scale repack + verification; per-rank expert repack with `--atomic` + bit-exact sample verification; optional slim (generated but not applied); optional deletion of old `repack` v1 store; writes `repack_v2/repack_manifest.json`.
- Estimates disk usage (~145 GB per rank) and warns if insufficient. Never modifies the source checkpoint.
- Built-in checks: `verify_engram` (sample + exceptions) and `verify_experts` (sample experts, weights and decoded scales).

### 17.5 `tools/slim_weights.py`

- `--weights <dir>`, `--out-dir`, `--prefix` (default `slim`), `--max-file-gb` (6.0), `--verify`.
- Removes `layers.*.ffn.experts.*` tensors from the checkpoint (now stored in `repack_v2/`); keeps Engram files (embed) and all other tensors (dense, MTP, Engram scales), copies them bit-for-bit into `slim-*.safetensors` shards (`--verify` uses SHA-256). Writes `slim.index.json` (with `slimmed`, sizes, files metadata) but **does not automatically replace** `model.safetensors.index.json`.

### 17.6 `tools/pack_single.py`

- `--weights <dir>`, `--out <model.altas file>`, `--owners-map`, `--hot-frac`, `--hot-r0-ratio`, `--cold-r0-ratio`, `--expert-order popularity|original`, `--runtime-dir <dir>`.
- Builds the single container described in §16.2; header contains offsets of all tensors and experts; uses `repack_codec` for expert scales and `EngramScaleTable` for 1-bit Engram scales (or 2-bit if needed).
- `--runtime-dir` creates a ready-to-run directory: `model.altas` symlink + copies of small support files (config, tokenizer, population maps), excluding shards, index, and existing stores.
- Validates alignment and sizes and writes atomically (`.tmp` then `os.replace`).

### 17.7 `tools/split_container.py`

- `--container model.altas`, `--out-dir <dir>`, `--ranks 0,1` (or a single rank), `--rank-pattern` (`experts_rank{rank}.bin`), `--common-name` (`common.altas`), `--runtime-dir`, `--weights` (to copy support files), `--skip-common` (reuses an existing `common.altas` while writing rank files).
- Reads the source container read-only; copies common tensors + Engram scales into `common.altas` (with split metadata and `rank_counts`), copies each rank's expert records into its rank file with its own JSON manifest, then verifies consistency.
- Can create a runtime directory with symlinks to produced files and copied support files.

### 17.8 `tools/verify_packed.py`

- `--weights <dir>`, `--container model.altas`, `--sample-experts N` (default 12).
- Bit-exact checks:
  1. a sample of dense/MTP/Engram tensors (start and end of data + random Engram rows) against safetensors;
  2. all Engram scale metadata, a sample of random rows + exceptions + raw rows against the source tensor, verifying `EngramScaleTable` decoding;
  3. experts: either 15,360 records in the unified file, or the present split files (check format/version/rank/layout/sizes and total 15,360 if both ranks are present); checks 4 KiB alignment, rereads weights + scale blob, decodes scales, and compares weights and scales to safetensors, including layer 38 experts (outlier values).
- Prints `[verify] ALL OK` if everything matches.

### 17.9 `tools/calibrate_pop.py`

- Calibrates a globally balanced routing map `ds41-pop.f32`: wiki texts by region (`europe`, `africa`, `asia`), Aya conversations (formatted with the chat template), and multilingual code samples (C, C++, Python, JS, TS, Java, Rust, Go, Shell, SQL, Web, config) — additional code roots via `ALTAS_CODE_ROOTS`.
- Options: `--weights`, `--corpus` (directory containing `wiki/` and `aya/`), `--peer`, `--port` (7751), `--transport`, `--tokens-per-lang` (1536), `--aya-tokens` (32768), `--code-tokens` (20480), `--chunk-len` (512), `--cache-gb` (96), `--preload-gb` (60), `--resume-from N`, `--out` (`ds41-pop.f32`), `--regions`, `--langs`.
- Launches a two-machine follower (`PeerProcess` + `Link.connect`), loads the model in full-prefill mode (`CMD_PREFILL_FULL`, `ced=False`) to count actual routing across all layers 0..39, accumulates in `model._pop_accum` (`n_layers × n_routed` float64), saves every 10 chunks, resumes from `--resume-from`, then writes the float32 file into `--weights` and prints concentration statistics per layer.

---

## 18. Tests

### 18.1 `tests/test_altas.py` (core, single machine)

Loads `build/smoke.hsaco` + `build/kt-smoke.h` and checks:

- `k_empty` dispatch time (200 launches);
- `k_fill` then 10 `k_inc` on 4096 u32, exact equality with `arange + 110`;
- `k_chain_inc` dependency ordering: 100 round trips `a ← b+1`, `b ← a+1` produce `a == 200.0`.

### 18.2 `tests/test_dist.py` (two-machine)

Modes: `--rank 0` (leader) or `--rank 1` (follower), `--peer`, `--peer2`, `--dual`, `--port`, `--transport tcp|usb4|tbstream`.

- 200 ping round trips.
- Allocates a 5120 f32 GPU buffer, `allreduce_sum` f32 (expects 3.5 from 2.25+2.25) and `allreduce_sum(..., bf16=True)` (tolerance 1e-2).
- Bandwidth sweep: 5120 f32, 5120 bf16, 256 KB f32, 4 MB f32 (5 warmups + 25 measurements, printing ms and GB/s each way), using the detected transport and cable count.
- Sends `CMD_QUIT`.

### 18.3 `models/deepseek_v41/test.py`

Isolated GPU tests using `open_gpu(lock=False)`:

- `k_tsum` (DPP sum tree), `k_rmsnorm` (NumPy comparison), `k_rope` (forward/inverse round trip), `k_swiglu` (clamp and SiLU), `k_bf16_gemv` (NumPy reference);
- 6-bit head: `k_quant_head_i6`, `k_head_i6_s1_t1`, `k_head_thr`, `k_head_i6_s2` — checks argmax and bit-exact equality on surviving rows vs `k_bf16_gemv_u4`, and 4-bit head `k_quant_head_i4` + `k_head_i4_t5` (5 tokens);
- `k_wmma_causal_win_attn` vs `k_causal_win_attn` (relative error < 5e-3);
- `k_sparse_attn` with `-1` indices (masking), NumPy comparison < 1e-5;
- if the default weights directory exists: tokenizer round trip and layer-5 FP8 `wo_a` projection (< 1e-5) on real weights.

### 18.4 Running

- `./altas build` then `./altas check` (core + model).
- `./altas check deepseek_v41` (model only).
- `./altas check --two-machines [--transport tcp|usb4|tbstream]` (adds distributed test).
- `altas check` serializes tests with an `flock` lock (`ALTAS_LOCK`) and runs tests with `.venv/bin/python`.

---

## 19. Environment variables

### 19.1 Build, paths, and GPU runtime

| Variable | Default / role |
|---|---|
| `GPUAS` | `/opt/rocm/llvm/bin/clang` — assembler used by `altas build`. |
| `ALTAS_LOCK` | GPU lock file (user-directory default); used by `altas check` and `Gpu(lock=True)`. |
| `DS41_MODEL` | Default DeepSeek-V4.1 weights directory (overridden by `--weights`). |
| `ALTAS_CACHE_GB` | Default 64.0 — max expert cache capacity per machine in GiB. |
| `ALTAS_MIN_FREE_GB` | Default 3.5 — minimum free-memory margin. |
| `ALTAS_MEM_TRACE_DIR` | Log directory for GPU allocations >= 1 MiB. |
| `ALTAS_C_FAST` | Default 1 — loads `build/libaltas_fast.so` if present; `0` disables. |
| `ALTAS_PACKED` | Default 1 — auto-detects `model.altas`/`common.altas`; `0` forces safetensors. |
| `ALTAS_REPACK` | Default 1 — uses v2 expert store; `0` disables. |
| `ALTAS_REPACK_DIR` | Alternate `repack_v2` store directory (relative to weights dir or absolute). |
| `ALTAS_TRACE_DIR` | JSON trace directory for expert accesses/preloads. |

### 19.2 Transport and distribution

| Variable | Default / role |
|---|---|
| `ALTAS_TRANSPORT` | `tcp` — default transport (`tcp`, `usb4`, `tbstream`). |
| `ALTAS_DIST_PORT` | `7741` — default control/data port. |
| `ALTAS_PEER` | Empty — peer address (rank 1). |
| `ALTAS_PEER2` | Empty — optional second TCP cable address. |
| `ALTAS_STRIPE_MIN` | `8192` — min size for two-cable TCP striping. |
| `ALTAS_USB4_SOCK0` | `/tmp/tbrelay.sock` — rail 0 Unix relay. |
| `ALTAS_USB4_SOCK1` | `/tmp/tbrelay1.sock` — rail 1 Unix relay. |
| `ALTAS_USB4_RAILS` | Unset — forces `1` or `2` rails (`usb4`/`tbstream`), otherwise auto. |
| `ALTAS_TBSTREAM0` | `/dev/tbstream1` — direct rail 0 device. |
| `ALTAS_TBSTREAM1` | `/dev/tbstream0` — direct rail 1 device. |
| `ALTAS_TBSTREAM_STRIPE_MIN` | `256` — min size for two-rail `tbstream` striping. |

### 19.3 Experts, cache, and preloading

| Variable | Default / role |
|---|---|
| `ALTAS_OWNERS_MAP` | `ds41-pop.f32` — map used for expert ownership and repacks. |
| `ALTAS_HOT_FRAC` | `0.80` — global fraction of experts considered hot. |
| `ALTAS_HOT_R0_RATIO` | `0.50` — rank 0 share in the hot tier. |
| `ALTAS_COLD_R0_RATIO` | `0.50` — rank 0 share in the cold tier (`repack_all` doc mentions 0.65 in production). |
| `ALTAS_PRELOAD_MAP` | Unset — priority map for RAM preloading. |
| `ALTAS_POP` | `ds41-pop.f32` — fallback preload map. |
| `ALTAS_PREFILL_ADMIT` | `512` — max cold experts admitted to cache during prefill. |
| `ALTAS_KEEP_PF_SCRATCH` | `1` — keeps `PrefillRunner` buffers <= 2304 tokens between requests. |
| `ALTAS_FAST_COLD_SKIP` | `0` — enables lossy fast mode that skips some cold experts. |
| `ALTAS_FAST_COLD_MAX_W` | `2.0` — max weight of a skippable cold expert. |
| `ALTAS_FAST_COLD_MIN_HITS` | `1` — minimum number of local experts kept. |
| `ALTAS_FAST_COLD_RENORM` | `1` — renormalizes kept weights in fast mode. |
| `ALTAS_FAST_COLD_BG` | `1` — async warmup of skipped experts. |
| `ALTAS_FAST_COLD_BG_INFLIGHT` | `2` — in-flight warmup reads. |
| `ALTAS_FAST_SPEC_BOOST` | `1.0` — optional >1 acceptance factor in T>0 speculation. |
| `ALTAS_EVICT_POLICY` | `unhit_decay` — eviction policy (`unhit_decay`, `unhit`, `unhit_lru`, `lru`, `lfu_lru`, `decay`). |
| `ALTAS_EVICT_WINDOW` | `128` — sampling window for eviction. |
| `ALTAS_EVICT_TAU` | `2048` — decay constant for `decay`/`unhit_decay`. |
| `ALTAS_BATCH_STREAM_THR` | Auto (`2` in prefill, `0` if N<8, `1` otherwise) — scratch streaming threshold in medium batch. |

### 19.4 Engram

| Variable | Default / role |
|---|---|
| `ALTAS_ENGRAM_WORKERS` | `64` — threads reading Engram weight rows. |
| `ALTAS_ENGRAM_PREFETCH` | `1` — async prefetch of Engram rows (L1/L14). |
| `ALTAS_ENGRAM_ODIRECT` | `1` — enables O_DIRECT for Engram row batches. |
| `ALTAS_ENGRAM_ODIRECT_MIN_ROWS` | `192` — row threshold to use O_DIRECT. |
| `ALTAS_ENGRAM_ROW_CACHE` | `0` — number of rows in host LRU cache (0 = disabled). |
| `ALTAS_MLOCK_ENGRAM` | `1` — pins Engram scale tables in RAM (`mlock`). |

### 19.5 Speculation, lookup, and verification

| Variable | Default / role |
|---|---|
| `ALTAS_LOOKUP` | `1` — enables n-gram lookup (`0` disables). |
| `ALTAS_LOOKUP_MIN` | `3` — minimum match length. |
| `ALTAS_LOOKUP_KEY` | `3` — SlotLookup key length. |
| `ALTAS_LOOKUP_MAX_K` | `6` — max drafts per lookup. |
| `ALTAS_LOOKUP_CAP` | `64` — max considered match length. |
| `ALTAS_LOOKUP_CHAIN` | `8` — max occurrences kept per key. |
| `ALTAS_LOOKUP_WINDOW` | `65536` — max indexed n-grams per slot. |
| `ALTAS_DSPARK_HEAD` | `i4` — draft head (`i4` or `i6` to reuse `head_i6`). |
| `ALTAS_DSPARK_KCAP` | `64` (clamped 32..256) — drafter internal capacity. |
| `ALTAS_DSPARK_PCUM` | `0.12` — cumulative confidence threshold on server path. |
| `ALTAS_SPLIT_MOE` | `1` — distinct/balanced 54/46 expert assignment during verification. |
| `ALTAS_PRED_PROBE` | Off — measures n+1 prediction accuracy. |
| `ALTAS_PREFETCH_LENS` | Off — prefetches predicted experts for L+1. |
| `ALTAS_PF_TOPK` | `2` — top-k of n+1 predictor. |
| `ALTAS_PF_MAX` | `1` — max prefetch layers. |
| `ALTAS_PF_INFLIGHT` | `8` — max in-flight prefetches. |
| `ALTAS_PF_MIN_LAYER` / `ALTAS_PF_MAX_LAYER` | `1` / `39` — layer range. |
| `ALTAS_PF_SKIP_LAYERS` | Empty — comma-separated layers to skip. |
| `ALTAS_PF_MIN_VOTES` | `1` — minimum predictor votes. |
| `ALTAS_PF_ALLOW_EVICT` | `0` — allows eviction during n+1 prefetch. |

### 19.6 Serving, prefill, profiling, and tools

| Variable | Default / role |
|---|---|
| `ALTAS_CED_PACK` | `1` — enables packed multi-slot CED prefill in scheduler. |
| `ALTAS_CED_PACK_MAX` | `2176` (clamped 256..2304) — max packed CED mega-batch size. |
| `ALTAS_BATCH_SPEC_MAX_SAMP` | `16` — max requests for batched DSpark in sampled mode. |
| `ALTAS_PREFILL_CONT_MAX` | `64` — max native continuation block size (7..64). |
| `ALTAS_PF_MAX_CHUNK` | `2048` — max initial `PrefillRunner` chunk. |
| `ALTAS_PF_SUBPROF` | Off — detailed prefill / sub-step profiling. |
| `ALTAS_PROFILE` | Off — enables prefill/verify/batch profiles. |
| `ALTAS_PROFILE_FILE` | Unset — output profile file prefix. |
| `ALTAS_MD_PROF` | Off — medium path (`_step_tokens_medium`) profile. |
| `ALTAS_DSB_PROF` | Off — batched DSpark (`step_dspark_batch`) profile. |
| `ALTAS_DSB_SUBPROF` | Off — internal batched drafter detailed profile. |
| `ALTAS_DS_DIAG` | Off — per-draft-position diagnostic log (confs/q/p). |
| `ALTAS_DS_PROF` | Off — feed/commit/DSpark profile. |
| `ALTAS_CODE_ROOTS` | Empty — additional roots (`:`-separated) for `calibrate_pop.py` code sampling. |
| `DS_PARAMS` | Empty — kernel parameter overrides for `kernels.py` (e.g. `name:BS=4,PIPE=1;...`). |
| `DS_VARS` | Empty — kernel variants for `kernels.py` (`base:tag:knobs`). |
| `DS_LIST` | Unset — lists generated kernels with threads/LDS/VGPR/SGPR. |
| `DS_PROBES` | Unset — includes measurement probes `k_fm_*`, `k_fs_*`, `k_rd_*`. |

---

## 20. Typical workflows

### 20.1 Development and tests

```sh
./altas build
./altas check
./altas check deepseek_v41
./altas kernels deepseek_v41
./altas doctor
```

### 20.2 Prepare a repacked checkpoint

```sh
python tools/repack_all.py \
  --weights /path/to/original-checkpoint \
  --out /path/to/repacked-checkpoint \
  --ranks 0,1
```

Then verify produced artifacts (the pipeline does so by default unless `--skip-verify`) and place `repack_v2/` next to the weights or in a directory pointed to by `ALTAS_REPACK_DIR`.

### 20.3 Build a single container and split it

```sh
python tools/pack_single.py \
  --weights /path/to/original-checkpoint \
  --out /path/to/model.altas \
  --runtime-dir /path/to/runtime

python tools/verify_packed.py \
  --weights /path/to/original-checkpoint \
  --container /path/to/model.altas

python tools/split_container.py \
  --container /path/to/model.altas \
  --out-dir /path/to/split-container \
  --ranks 0,1 \
  --weights /path/to/original-checkpoint \
  --runtime-dir /path/to/runtime2
```

### 20.4 Start the server

```sh
# single machine
./altas serve deepseek_v41 --port 8080 --dspark

# two machines over TCP (peer explicitly provided)
./altas serve deepseek_v41 --two-machines --peer <peer-address> --transport tcp --dspark

# two machines over USB4STREAM (tbrelay relays already started on the host)
./altas serve deepseek_v41 --two-machines --peer <peer-address> --transport usb4 --dspark
```

Example requests:

```sh
curl -s http://127.0.0.1:8080/health | python3 -m json.tool
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":32,"temperature":0}'
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain CED"}],"max_tokens":256,"stream":true}'
```

### 20.5 Calibrate a routing map

```sh
python tools/calibrate_pop.py \
  --weights /path/to/checkpoint \
  --corpus /path/to/corpus \
  --peer <peer-address> \
  --transport tcp \
  --out ds41-pop.f32
```

Then rerun repacks if you want expert stores and ownership to match the new map (with `--owners-map ds41-pop.f32` and desired ratios).

---

## 21. Caveats and guarantees

- **Lossless by default**: the standard path (expert cache, compressed Engram, 6-bit head, speculative verification, DSpark) is designed to be bit-exact or mathematically lossless. The only explicit lossy options are `ALTAS_FAST_COLD_SKIP`, `ALTAS_FAST_SPEC_BOOST` (>1), and experimental drafter quantization variants (the drafter does not affect the target distribution under exact verification).
- **Expert ownership**: in split container mode, `strict_owners` prevents any access outside the rank file; in unified or repack v2 mode, ownership maps must match between repack and runtime.
- **Two-machine consistency**: both ranks execute the same number of steps and the same commands; snapshots, slots, DSpark, and batches are mirrored by the leader. Any transport exception (`altas_dist:`) is treated as fatal by the scheduler.
- **Memory**: expert slabs, prefill buffers (<= 2304 tokens by default), pinned Engram tables, and per-slot KV caches (growing up to `max_seq`) consume GTT/RAM; `--cache-gb`, `--preload-gb`, `--max-seq`, `--max-batch`, and `ALTAS_MIN_FREE_GB` are the main knobs.
- **Format compatibility**: legacy 2-bit Engram scale caches remain readable; v1 expert stores are ignored by the v2 loader and can be removed with `--cleanup-v1`.
- **`tbstream` transport**: requires the compiled C library (`build/libaltas_fast.so`) and `/dev/tbstream*` devices; `usb4` requires external Unix relays; `tcp` remains the default transport available everywhere.
