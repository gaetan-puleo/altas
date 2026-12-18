# Altas / DeepSeek-V4.1 Performance Engineering Guide

This guide explains **why** each optimization helps and **how** to apply it in the current codebase across:

- **prefill**
- **decode**
- **greedy decoding** (`temperature=0`, no penalty)
- **sampled / non-greedy decoding** (`temperature>0`)
- **DSpark** (speculative decoding)
- **DSpark without greedy** (sampled DSpark with exact Leviathan rejection)

It is grounded in the implementation (`docs/CODEBASE.md`) and the measurement ledger (`docs/moe_expert_prediction_research.md`). Default paths are lossless; every explicit lossy option is marked.

> **Scope note:** measured millisecond/tok/s values quoted here come from the research ledger on its 2 × Strix Halo deployment. Use them as reference points and A/B test on your own hardware, model files, prompts, and memory map.

---

## 1. Performance model, telemetry, and benchmarking

### 1.1 Cost model of one decode step

On two machines, each rank holds half of the dense trunk and the LM head, plus a disjoint partition of routed experts:

| Component | Size / behavior |
|---|---|
| Dense weights per rank (40 layers) | ~3.961 GB |
| BF16 LM head per rank | ~0.662 GB |
| Shared dense + head per rank | ~4.623 GB |
| One MXFP4 routed expert in RAM slot | `slot_bytes = 18,800,640 B` (~17.93 MiB) |
| Expert weights in slot | `17,694,720 B` (3 × 5,898,240 B: `w1`, `w3`, `w2`) |
| Raw E8M0 scales in slot | `1,105,920 B` (3 × 368,640 B); on-disk compressed blob is ~145 KB |
| Expert slab | 32 slots × `18,800,640 B` ≈ 601.6 MB (~574 MiB) |
| Expert indexer cache to inspect | `/health` `expert_cache.size/max/hits/misses/rereads` |

Cache sizing formulas in `DeepSeekV41.__init__` and `load_all`:

```text
expert_gb            = 17.93 / 1024                      # GiB per expert
max_cached_experts   = max(n_routed, int(cache_gb / expert_gb))
preload_count        = int(preload_gb / expert_gb)        # per-rank target (before ownership/free-memory cap)
slab_slot_count      = 32
max_cached_experts is capped by free-memory logic during preload:
  safe_n = (mem_free_bytes - min_free_bytes - 1 GiB) // slot_size
```

Where `min_free_bytes = ALTAS_MIN_FREE_GB * GiB` (default 3.5 GiB; validated stable deployment example 5.5 GiB). `preload_count` is split by ownership: each rank only loads its own hot experts; the startup safety cap uses current free memory.

Memory-bandwidth floor and measured bottlenecks from the ledger:

- `K=1` decode reads ~6.879 GB → ~28.4 ms at 242 GB/s measured DRAM rate (≈35.2 tok/s upper bound).
- `K=4` verify (~15 active experts/layer) reads ~10.26 GB → ~42.4 ms (warm ceiling ~50–60 tok/s).
- `K=6` verify (~19 active experts/layer) reads ~11.84 GB → ~48.9 ms (~60–70 tok/s).
- Random 18 MB O_DIRECT NVMe read: `leader` ~3.76 ms (4.71 GB/s) at QD=1; `peer` ~4.66 ms (3.79 GB/s) at QD=1; deeper queues were slower in that test.
- Warm `Verify(K=6)` profile (~83–85 ms on ledger setup): `gpu_ar2` (MoE + shared FFN) **46.5 ms** against **46.0 ms theoretical LPDDR5X ceiling** (~208.5–212 GB/s, 98.3% saturation); `gpu_ar1` (40 attention layers) ~19.4 ms; `ffn_sh` ~3.1 ms; `net_ar1` 2.2–2.7 ms; `net_ar2` 6.4–7.4 ms; `engram` 1.9–2.3 ms; `head` 1.5–1.8 ms.

**Implications:**

1. At warm cache and deep verification, decode is memory-bandwidth bound. Extra compute micro-optimizations only help if they remove bytes, launches, synchronization, or cache misses.
2. Cold expert reads cost milliseconds each; a single miss can erase speculative gains. Cache ownership, preload, admission, and eviction usually dominate tok/s.
3. Speculative decoding pays off by amortizing one set of weight reads over several accepted tokens; its value depends on **acceptance×depth vs extra bytes/latency**.
4. Prefill is more compute/GEMM-heavy and benefits strongly from packing, WMMA tuning, SP encoder, and avoiding repeated expert reads.

### 1.2 Telemetry and profiler controls

#### `/health`

Returns scheduler and runtime counters. The most useful speed signals:

- `active_conversations`, `waiting_conversations`: queue pressure; waiting > 0 with idle slots indicates prefix/admission handling or GPU overload.
- `max_batch`, `cached_prefixes`, `prefix_hits`, `prefix_misses`: scheduler cache behavior. High misses mean little prefix reuse; inspect prompt prefix stability and `max_sessions`.
- `expert_cache.hits`, `misses`, `size`, `max`: overall cache pressure. `size` near `max` with rising `misses/rereads` means capacity/eviction policy or working-set growth.
- `unique_reads`, `rereads`: rereads are the clearest symptom of thrashing; zero rereads is the goal for stable conversations.
- `pf_keys`, `pf_rereads`, `pf_hits`, `pf_lens_submits`, `pf_lens_used`, `pf_lens_reaped`: effectiveness of n+1 / router-lens prefetch and speculative-style prefetch. If `pf_hits` is tiny relative to `pf_lens_submits`, disable or retune prefetch.
- `fast_cold_skipped`, `fast_cold_bg_submits`: lossy fast-mode activity; nonzero means exact path is broken intentionally.
- `spec.t_step`, `spec.t_draft`, `spec.t_ver`: live timings used by `SpecPilot`.
- `spec.kstats`: per-K counts (`[calls, accepted_tokens]`) for speculative steps; shows whether deep K is actually used.

#### Profiling flags (turn off for final benchmarks)

| Flag | What it profiles |
|---|---|
| `ALTAS_PROFILE=1` | Prefill/verify/batch high-level timings; optional output file prefix via `ALTAS_PROFILE_FILE`. |
| `ALTAS_PF_SUBPROF=1` | Detailed prefill sub-stage timings (`engram`, `read`, `hc`, `attn`, `ffn_sh`, `moe`, `allred`, SP encoder stages). |
| `ALTAS_MD_PROF=1` | Medium batch path (`_step_tokens_medium`) timings. |
| `ALTAS_DSB_PROF=1` | Batched DSpark (`step_dspark_batch`) high-level draft/save/ver/commit/feed times. |
| `ALTAS_DSB_SUBPROF=1` | Internal batched DSpark stages (`prep`, `attn`, `ar1`, `moe`, `ar2`, `head`, `mk`). |
| `ALTAS_DS_PROF=1` | Single-token DSpark `init/attn/net/rt/moe/pre/head/mk` timings. |
| `ALTAS_DS_DIAG=1` | Per-position draft confidence, q_tok, q_max, acceptance line on stderr. |
| `ALTAS_PRED_PROBE=1` | Router-lens / gate-in prediction accuracy measurement. |
| `ALTAS_TRACE_DIR=<dir>` | JSON trace of expert accesses and preloads for offline cache simulation. |
| `ALTAS_MEM_TRACE_DIR=<dir>` | Logs GPU allocations >= 1 MiB with Python caller. |

#### Exactness validation

Keep a regression check for any change to speculative/sampling/head paths:

- Greedy: compare output token IDs and logits/top-1 against a reference run.
- Sampled: use distinct conversations, `temperature=1.0`, `top_p=1.0`, check top-1 teacher-forcing parity or distribution tests.
- For cache/preload changes: compare greedy outputs and check `rereads`; exact path must remain bit-identical.

### 1.3 Benchmarking protocol

- **Never benchmark repeated prompts** if claiming real serving speed; prefix cache and warmed expert cache hide costs. Use distinct conversations/prompts and report cold vs warm separately.
- Use `temperature=1.0`, `top_p=1.0` for sampled workloads; use `temperature=0` for greedy workloads. Do not compare different sampling settings as if they were the same workload.
- Separate **prefill**, **time-to-first-token (TTFT)**, **decode tok/s**, **e2e tok/s**, **NVMe reads**, **misses/rereads**, and **swap growth**.
- Turn off all profiler/diagnostic env flags and ensure no stray `ALTAS_FAST_*` flags are set in exact runs.
- Run enough tokens/turns to pass warmup and measure steady state; the ledger runs 6–12 turns × 256 tokens for conversation benchmarks.
- Watch host `MemAvailable` and swap; a configuration with higher cache but `kswapd` activity can measure slower and unstable.

---

## 2. Prefill: detailed mechanisms and optimizations

### 2.1 Scheduler admission and path selection (exact thresholds)

`ContinuousScheduler._admit_waiting` handles admission from the waiting deque into free KV slots:

1. **Prefix-aware request choice**:
   - If multiple requests are waiting, it computes `RadixPrefixCache._match_len_keys` for each and picks the longest prefix match, provided the first request has `bypasses < 4`; otherwise it serves FIFO. A bypassed front request increments `bypasses`.
   - Once picked, it calls `prefix_cache.match_longest(prompt_ids)`; on a positive match it calls `adapter.restore_slot(sid, snap)` (restores KV from CPU snapshot); otherwise `adapter.clear_slot(sid)` and `matched_len = 0`.
2. **Packed CED prefill for multiple fresh prompts** (`prefill_slots_ced_pack`):
   - Enabled when `ALTAS_CED_PACK != "0"` (default on), the adapter has `prefill_slots_ced_pack`, and at least **2** staged requests exist.
   - Eligible request conditions: `matched_len == 0` (fresh, not prefix-cached), `2 <= len(prompt_ids) <= 1536`, and `presence_penalty == 0.0`.
   - Packing loop: up to **64 requests** per mega-batch, total tokens `<= ALTAS_CED_PACK_MAX` (default `2176`, clamped `256..2304`).
   - If fewer than 2 requests fit, they fall back to the other paths.
   - Calls `prefill_slots_ced_pack(items)` with `(sid, prompt_ids, req)` and returns one first token per request.
3. **Chunk-packed prefill for remaining multi-request cases** (`prefill_slots_batch`):
   - Enabled when the adapter has `prefill_slots_batch` and at least 2 staged requests remain.
   - Eligible when remaining prompt length `rem_len = len(prompt_ids) - matched_len` is `2..128` and `presence_penalty == 0.0`.
   - Packs micro-batches with total tokens `<= 64`; `cap_per = 32` tokens per prompt when at least 2 prompts remain, else `64`.
   - Repeated until each request finishes; a request receives its first token when its final chunk completes. A `tok_sum < 2` tail falls back to individual prefill.
4. **Single request path** (`prefill_slot(sid, token_ids, cached_len, req)`):
   - Cold path (`cached_len == 0 and len(rem) >= 64`):
     - takes `pf_cap = min(len(token_ids)-1, ALTAS_PF_MAX_CHUNK)` (default `2048`), sends `CMD_PREFILL_DSPARK`/`CMD_PREFILL` for that head;
     - runs `PrefillRunner.run(pf_head, ced=True, capture_dspark=use_ds and not pf_tail)`;
     - if a tail remains after the head, continues it in blocks of `cont_max = min(64, max(7, ALTAS_PREFILL_CONT_MAX))` (default 64) via `continue_native_prefill`, feeding DSpark from the last 128-token cone;
     - saves a snapshot of the active slot before the final prompt token and returns it as `turn_snap` to `RadixPrefixCache`;
     - steps the final token with `m.step(...)` to produce the first generated token (and feeds DSpark).
   - Cached/short path:
     - starts at `cached_len` and advances toward `n_ids - 1`;
     - `cont_max = min(64, max(0, ALTAS_PREFILL_CONT_MAX))`; if `cont_max >= 7` and `remain >= 7`, uses `continue_native_prefill` in blocks up to `cont_max`; otherwise splits into `VerifyRunner` chunks up to `vf.max_k` (6) and individual `step` calls for a single token;
     - snapshots before final prompt token, steps final token, samples first token, feeds DSpark if enabled.
   - `full_lg = req.temperature > 0.0 or req.presence_penalty != 0.0` decides whether final sampling uses full logits or greedy fast path.

**Practical consequence:** for multi-conversation traffic, having >=2 pending fresh prompts of moderate length (<=1536 each) unlocks the highest-throughput packed CED path. Very short requests (<2 tokens) or requests with `presence_penalty != 0` drop out of packed CED. Very long prompts fragment into `PF_MAX_CHUNK` + continuation blocks and can cost repeated expert reads if cache is small.

### 2.2 CED prefill algorithm in detail

`PrefillRunner.run(token_ids, ced=True, ...)`:

1. Resets Engram hasher and computes hashes for all tokens: `eng_all = stack([hasher.step(tid) for tid in token_ids])`.
2. If `world == 2 and ced and M_full >= 512`, runs `_run_sp_encoder` on layers `0..19`; otherwise starts at layer 0 with all `M_full` tokens embedded into `h0`.
3. For layers `0..19` (encoder): each layer embeds Engram (layers 1 and 14), attention, FFN/MoE. The encoder has no causal decoder truncation; all `M_full` tokens are processed.
4. At layer `20` (transition) when `ced and M_full > window`:
   - computes pre-collapsed `hc_batch_pre` and `attn_norm` on **all `M_full` tokens**;
   - projects global KV via `comp_wkv` (WMMA BF16), applies `comp_norm`, projects indexer K via `idx_wk`, applies `idx_knorm`, applies compressed RoPE to both, quantizes KV to FP4 (`k_quant_fp4_512` → 288 B/slot) and indexer K to MXFP4 (`k_quant_mxfp4_128` → 64 B + 4 B scales);
   - stores `dsa_comp_kv/dsa_idx_k/dsa_idx_ks` for the compressed global cache;
   - **truncates the decoder input** to the last `window = 128` tokens: `pos_off = M_full - window`, `h0[:128] = h0[pos_off:M_full]`, `pre0[:128] = pre0[pos_off:M_full]`, `M = 128`;
   - this is the CED win: decoder layers 20..39 run only on 128 tokens instead of the full prompt.
5. Layers 20..39 run on the decoder subset (`M=min(M_full, 128)` or full prompt if `M_full <= 128`), using window KV and compressed global KV/indexer.
6. If `capture_dspark`: for layers 37, 38, 39, before processing the layer, captures `k_hc_mean` of the last `min(M, 128)` tokens into `cap_h[L-37]`; records `cap_len` and `cap_pos0` for DSpark seeding.
7. Applies LM head for final next-token logits.

Profiling counters in `T`: `engram`, `read`, `hc`, `attn`, `ffn_sh`, `moe`, `allred` (plus SP encoder stages `e_eng`, `e_wkv`, `e_comp`, `e_h0`, `e_h1n`, `e_attn`, `e_ffn`, `e_ex1`, `e_mpk`, `e_mrd`, `e_mgpu`, `e_ex2`, `ced`).

**Why CED is faster:** decoder FLOPs, expert reads, and network allreduces scale with the decoder token count; truncating to 128 saves work proportional to `(M-128)/M` for decoder layers. Note layer 20 still needs global KV projection over all tokens; its cost is a WMMA BF16 projection plus RoPE/quantization.

### 2.3 Sequence-parallel encoder (two machines)

Single-prompt SP path:

- Condition: `world == 2`, `ced == True`, `M_full >= 512`.
- Split of token count `M_full`:
  ```text
  r0_frac = 0.50 if M_full <= 1024 else 0.54
  M0 = max(128, min(M_full - 128, ((int(M_full * r0_frac) + 32) // 64) * 64))
  M1 = M_full - M0
  ```
  Rank 0 owns tokens `[0, M0)`, rank 1 owns `[M0, M_full)`. Alignment is 64 tokens; the 54/46 split at long prompts compensates for causal KV/indexer cost (rank 0 has more past context).
- Each rank processes only its local token slice in layers 0..19:
  - **zero attention allreduce**: only boundary KV halo rows of shape `window × head_dim = 128 × 512` f32 = 262,144 B (256 KiB) are exchanged (`sp_halo_tx/rx`), so each rank can attend causally to the neighbor's boundary keys;
  - **zero Engram allreduce**: each rank reads/gathers Engram rows for its own local tokens (`eng_ew`, `eng_es`, `eng_wkv`); note that Engram weights are replicated/partitioned appropriately for SP encoder (`_ensure_sp_encoder` loads dense encoder weights ~1.69 GB/rank);
  - dense projections are TP=2 (each rank computes its half and allreduces); MoE routed experts are EP=2: routing/tokens are exchanged on `ex_rt`/`ex_xn` buffers (`k_reduce_tok_bf16` path), local experts computed, outputs exchanged/reduced;
  - layers are processed over micro-batches controlled by `self._sp_u` / `_sp_max_loc` (aligned up to `ubatch_size`/`M_loc`).
- `_ensure_sp_encoder(max_m_loc)` lazily loads dense encoder weights (`attn_sink`, `wq_b`, `wo_a`, `wo_b`, shared experts, engram `wkv`) once per model into `m._sp_weights`; `sp_bufs` are resized/reallocated when `max_m_loc` grows.
- Static prefill weights (`hc_attn_bf`, `hc_ffn_bf`, `dsa_wproj_bf`, `eng_qk_gpu`) are cached in `model._pf_static_w` so resizing `PrefillRunner` does not recopy them.

### 2.4 Packed multi-slot CED + request-boundary SP prefill (`run_packed`)

For K >= 2 requests packed into a total of `M_full <= batch_size` tokens:

1. **Input assembly**: reset Engram hasher per request and compute `eng_list[r]` (token count × hash shape); compute per-request token offsets `offs`; flatten tokens into `flat_toks`.
2. **Request-boundary SP split**:
   - `use_sp = (world == 2 and ced and M_full >= 256)` (note lower threshold than single-prompt SP).
   - Chooses `k_split` in `1..K-1` minimizing `abs(prefix_tokens * 2 - M_full)` over request boundaries (initialized with k_split=1, updates on strict improvement). Rank 0 processes requests `[0, k_split)`, rank 1 processes `[k_split, K)`.
   - Because split is at request boundaries, there is **no KV halo exchange** and no cross-rank encoder compressor dependency.
   - Requests are partitioned into SP ubatches at request boundaries with `<= U` tokens; local specs record `(local_offset, length, pos0=0, comp_offset)`.
3. **Per-request masking/attention**: block-diagonal causal attention across packed tokens; per-request RoPE via `k_rope_multi` with local positions; per-request Engram; compressed/indexer paths use request-local offsets and lengths.
4. **Layer-20 transition**:
   - projects global KV for every request's tokens directly from `H_20`;
   - writes flat compressed KV/index buffers `pk_l20_ckv (B,288)`, `pk_l20_ik (B,64)`, `pk_l20_iks (B,4)` when sized;
   - decoder processes only the last `min(len_r, 128)` tokens of each request (`n_dec[r]`, `dec_offs[r]`, `dec_pos0[r]`).
5. **Packed decoder optimizations**:
   - calls `batch_runner._ensure_medium()` before using `md_logits`;
   - `dec_idxs_cache` caches decoder index tables when `n_dec_ub > 1`, removing ~40k Python iterations on C8/C16/C32 in the ledger;
   - monotonic `_comp_bf_key` guard avoids redundant buffer copies;
   - `gate_w` is overlapped via `fence_g` using a dedicated `e_ha_bf` buffer for `sh_w2` (avoids overwriting shared-expert buffers while GPU is still using them).
6. **LM head for packed requests**:
   - greedy (`any_sample=False`): for each request, takes final decoder row, runs HC pre + final RMSNorm + 6-bit screened head (`k_head_i6_s1_t1`, `k_head_thr`, `k_head_i6_s2`) and `k_argmax_batch` into `s_am_id/val` slices; then one `greedy_tokens_from_am(K)` exchange returns all first tokens.
   - sampled (`any_sample=True`): reuses `_ensure_medium` logits and calls `sample_tokens_batch` on rank 0 (and follower exchange on rank 1).
7. **Finalization**:
   - updates each slot `pos`, `tokens`, `engram.history`, resets `_lk`/`_gate`;
   - if DSpark enabled, feeds captured decoder cones (<=128 tokens per slot) in batches <=64 rows via `feed_main_batch` using `pk_cap_h`.

**Packing benefits:** shared dense weights and WMMA batching turn many small prefill calls into larger GEMMs, and per-request Python overhead is amortized. Ledger measured packed `C4×517` ~899–905 tok/s, `C8×268` ~783 tok/s, `C16×102` ~539 tok/s, `C32×64` ~547–600 tok/s, vs ~90 tok/s baseline for C32-sized isolated requests.

### 2.5 PrefillRunner workspace, scratch reuse, and kernel dispatch

`PrefillRunner(model, batch_size=2048, ubatch_size=1024)`:

- Rounds `batch_size` and `ubatch_size` up to multiples of 128.
- Allocates workspace categories:
  - hidden/state `h0`, `h1` of shape `(B, hc, dim)`, pre/post HC, `rsq`, mix arrays;
  - projections `x_f32`, `xn_f32`, `sub_f32`, BF16 exchanges, `gate_f32`, shared-expert buffers, `qr/qrn/q`, KV, AO, WOA, `x_bf`;
  - expert workspaces: `MAX_TE = int(B * n_act * 0.72) + 256` (two machines) or `B * n_act` (one machine); buffers `e_x_bf`, `e_h1`, `e_h3`, alias `e_ha = e_h1` (in-place-safe `k_swiglu`, saves ~111 MB at B=2048), `e_ha_bf`, `e_out`, `g_idx`, token maps, multi-expert pointer tables (`me_w13`, `p8_*`, `wm_*`);
  - Engram input/scale buffers, DSA comp/index/query buffers, sparse attention index buffers;
  - `cap_h[3]` of shape `(window, dim)` for DSpark capture.
- Static weight cache on model: BF16 copies of `hc_attn_fn`, `hc_ffn_fn`; DSA `wproj` BF16; Engram `qk` f32.

`model._ensure_prefill_runner(n_tokens)`:

```text
want = max(128, ceil(n_tokens / 128) * 128)
if current.batch_size >= want and current.batch_size <= 2304: keep
elif current.batch_size >= want and current.batch_size <= max(want*2, 2304): keep
else: close current and construct new PrefillRunner(batch_size=want, ubatch_size=min(1280, want))
```

`model._release_prefill_scratch()`:

- keeps `PrefillRunner` resident when `ALTAS_KEEP_PF_SCRATCH=1` (default), `batch_size <= 2304`, and `/proc/meminfo MemAvailable >= 1536 * 1024 KiB` (1.5 GiB);
- otherwise frees `PrefillRunner` buffers and the prefill-only expert scratch slab (`_pf_tmp_slab`), dropping `_pf_tmp_slots`.

**Kernel-level levers verified in the ledger:**

- `k_wmma_mqa_bf16_32h` + `k_f32_to_bf16_rn` + `k_deq_fp4_512_bf16`: pre-dequantized BF16 32-head/WG MQA 2-KV attention; measured bit-identical (`max_abs_diff=0`) and faster than prior path (DSA ~9.43→5.76 ms/L; L0/L1 SWA ~4.57→1.60 ms/L).
- Dense FP8 128×128 WMMA (`k_wmma_fp8_gemm`): ~28.4–28.7 TFLOP/s at M=1024 in ledger; `k_wmma_fp8_v2_grp4` stayed 9–36% faster than `v3_grp4` on `wo_a` at M=1024 (worth preserving the kernel dispatch selection).
- MXFP4 MoE dispatch by count per expert in ledger: `cnt=5..16 → k_wmma_mxfp4_v3_me`, `cnt=17..64 → v2_me`, `cnt>=65 → v2`; code also uses `k_p8_*_t{2..4}_me` for small multi-token groups (2–4 tokens).
- Packed decoder micro-fixes: medium buffers created before logits access, decoder index cache, monotonic compressor key, `fence_g` overlap, and the KFD `_fence_put` fix (prevents wrong `wait()`/`submit()` behavior when mixing `g._kick()` with fences).

### 2.6 Prefill MoE and expert-cache interaction

`_run_moe_local(..., T, sub_S, finish_out)` uses hit-first split-launch:

1. Builds expert→token lists for local owner experts; launches cached experts immediately on GPU so hit compute overlaps with NVMe reads of cold misses.
2. Uses multi-expert kernels/pointer tables for small groups and WMMA for larger groups; keeps exact ascending-eid reduction order for bit-exactness.
3. For every cold expert in prefill, `_fetch_experts_begin(L, eids, is_prefill=True, counts=counts, ...)`:
   - `m._pf_admit_left` starts at `ALTAS_PREFILL_ADMIT` (default `512`) per prefill request/run;
   - selects cold candidates not in cache/prefetch;
   - sorts by token count descending (so experts chosen by many prompt tokens are admitted first);
   - `rem_layers = max(1, n_layers - L)`, `layer_budget = max(1, ceil(budget / rem_layers))`, admits up to `layer_budget` experts in this layer and decrements `_pf_admit_left`;
   - admitted experts are inserted into `exp_cache` and `_pf_keys` (for prefill reuse tracking); non-admitted cold experts may stream through a reusable 32-slot scratch ring (`_get_pf_tmp_slots`) when cache is full (`stream_cold`), instead of evicting hot decode experts;
   - `stream_max_cnt` (prefill default from `_fetch_experts_begin`/medium wrapper): if `cache_is_full and not _unhit_queue and count <= stream_max_cnt`, uses `_cold_seen` 2-hit ghost filter: first sight streams through scratch and records key in `_cold_seen` (bounded 4096 LRU entries); second sight promotes to cache. This stops 1-off prompt noise from thrashing hot experts while letting shared prompt experts enter cache after a second chunk sighting.
4. **No decode-step clock/frequency advance** during prefill (`if not is_prefill: step_touched/freq/move_to_end`); prefill uses count-based initial frequency `min(64, 1+count)` for admitted cold experts.
5. `_get_pf_tmp_slots(want)` allocates at most 32 scratch slots in a separate `_pf_tmp_slab`; they are reused only for prefill streaming and are not part of `exp_cache`; `_release_prefill_scratch` frees that slab when releasing prefill workspace.

**Tuning:**

- If `--preload-gb`/`--cache-gb` leave little free RAM, prefill admission + scratch keep decode safe but long prefills may still read many experts. Lower `ALTAS_PREFILL_ADMIT` if you see decode `rereads` rising after long requests; raise it (e.g. 1024) if your workload has heavily repeated prompt domains and spare cache.
- `ALTAS_KEEP_PF_SCRATCH=1` avoids reallocating ~scratch buffers per request but holds memory; set to 0 on memory-tight hosts.
- `ALTAS_PF_MAX_CHUNK` lower (e.g. 1024) can reduce peak scratch for very long prompts; check `prefill_ms` and memory.

### 2.7 Prefix cache: exact semantics and speed implications

`RadixPrefixCache` in `altas_serve.py` is implemented as an **exact token-prefix → KV snapshot map** (`OrderedDict` LRU), not a tree of partial token blocks:

- Key is the full token tuple of a prompt/turn snapshot (`put(tokens, snap)`).
- `match_longest(prompt_ids)` scans snapshot keys and returns the snapshot with the longest key that is an exact prefix of `prompt_ids`; returns `(None, 0)` on miss.
- `max_entries` is `--max-sessions` (server default `128`); `on_evict` calls `adapter.free_snapshot` to release rank 1's mirrored snapshot ID via `CMD_SRV_SLOT_OP` op 5.
- `snapshot_slot(sid)` / `snapshot_active_slot(sid)`:
  - if slot is currently bound to the native model, `snapshot_active_slot` captures directly from active GPU buffers without `_unbind/_bind` copy;
  - snapshot contains `(pos, tokens, engram_history, win_kv copies (min(pos,win)), comp_kv/idx_k/idx_ks prefixes per compressed layer (length ceil(pos/ratio)+1), ratio>1 staging (comp_kv_st/comp_sc_st), DSpark window copies (min(pos,win)))`;
  - typical size ~4–18 MB per slot depending on sequence length (from code docs); stored as NumPy CPU arrays;
  - in two-machine mode, leader sends `CMD_SRV_SLOT_OP` op 3/6 to store a mirror snapshot ID on rank 1; restore sends op 4; free sends op 5.
- Where snapshots are created:
  - `prefill_slot` saves a `turn_snap` right before the final token (`snap_target = n_ids - 1`); `_finish_admit` stores it in `RadixPrefixCache`.
  - `_retire` saves the final full state after generation (unless cancelled) so a subsequent turn that extends the previous conversation hits prefix cache.
- `reset_cache()` (`/v1/reset`) clears all snapshots and free slots synchronously with the scheduler loop.

**Speed tips:**

- Keep system prompt/tool schemas stable and ideally long-lived; repeated multi-turn prefixes hit snapshots and skip prefill/Verify chunks (`meta.cached_tokens` reports reuse).
- Increasing `--max-sessions` increases cache hits but holds more CPU snapshots (leader + rank-1 mirror IDs) and memory; size it to your active conversations and available RAM.
- Avoid unnecessary prompt-prefix mutations (timestamps, dynamic tool order, system prompt tweaks) that invalidate exact-prefix hits.
- The scheduler prefers prefix matches among waiting requests; keeping requests queued together can increase hits, but each bypass increments `bypasses` up to 4 to avoid starvation.

### 2.8 Engram prefill details

- `EngramHasher.step` produces 24 hash indices per Engram layer per token (using compressed vocabulary map, prime moduli per layer/order/head, deterministic multipliers).
- During prefill:
  - `PrefillRunner` computes `eng_all` once over all prompt tokens;
  - in `_run_sp_encoder`, Engram rows are fetched locally per rank via async prefetch (one future submitted per Engram layer, 1-worker pool) and overlapped with earlier layers; no Engram exchange between ranks in SP encoder;
  - weight table reads use `EngramWeightTable`: parallel `pread` workers (`ALTAS_ENGRAM_WORKERS=64`), O_DIRECT for batches >= `ALTAS_ENGRAM_ODIRECT_MIN_ROWS` (192) if enabled, dedup unique indices for batches >= 32; optional LRU row cache `ALTAS_ENGRAM_ROW_CACHE` (default 0 = off);
  - scale tables are lossless compressed 1-bit in RAM and mlocked (`ALTAS_MLOCK_ENGRAM` default 1); page-fault-free lookup.
- In decode, `_engram_prefetch_start` submits row reads for upcoming Engram layers before layer 0 (L1) and after L1 completes (L14); in two-machine 2-machine decode, rank 0 reads sparse rows and ships them to rank 1 via raw exchange (`_engram_fetch_rows`), keeping values bit-identical and avoiding peer NVMe in the critical path. In prefill SP encoder, each rank reads its own local tokens' rows.

### 2.9 Prefill optimization checklist (ordered by impact)

| Lever | Code / flag | Effect | Risk / validation |
|---|---|---|---|
| Pack fresh prompts | `ALTAS_CED_PACK=1`, `ALTAS_CED_PACK_MAX=2176` | Highest prefill throughput for concurrent requests; amortizes dense weights/WMMA | Keep request lengths <=1536 for eligibility; too-large cap stresses memory |
| Batch prompt chunks | `prefill_slots_batch`, 64-token micro-batches | Less launch overhead for prefix-continuation configs | Only 2..128 remaining tokens, zero presence penalty |
| Enable SP encoder | two machines, CED, prompt >=512 (packed >=256) | Halves encoder dense work; only 256 KiB KV halo exchanged | Ensure `_ensure_sp_encoder` fits ~1.69 GB/rank |
| Use fast transport | `--transport usb4` or `tbstream` | Cuts allreduce latency during prefill and decode | `tbstream` needs C lib + devices; measure first |
| Keep prefill scratch | `ALTAS_KEEP_PF_SCRATCH=1` | Avoids ~hundreds ms per-request allocation/faults | Only if MemAvailable >=1.5 GiB and batch<=2304 |
| Tune chunk/continuation | `ALTAS_PF_MAX_CHUNK`, `ALTAS_PREFILL_CONT_MAX` | Balance large single-prefill efficiency vs memory/scratch | Lower for low RAM; defaults 2048/64 |
| Expert admission | `ALTAS_PREFILL_ADMIT`, `--cache-gb`, `--preload-gb` | Avoid hot decode evictions while admitting reusable prompt experts | Watch decode rereads and free RAM |
| Engram prefetch/O_DIRECT | `ALTAS_ENGRAM_PREFETCH=1`, workers, optional row cache | Overlaps row gathers with compute; reduces page faults | Row cache costs RAM; tune workers if I/O bound |
| Prefix cache | `--max-sessions`, stable prefixes | Avoids re-prefill for identical/system/tool prefixes and turns | CPU snapshot memory; exact-prefix matching |
| Medium/head setup | `_ensure_medium` early, `dec_idxs_cache` | Removes Python iterations/lookup in packed decoder | Already default in `run_packed` |
| Optional compression of draft capture | DSpark enabled before prefill | Seeds drafter from layers 37..39 | Only if using DSpark |

**Measured reference points (ledger):**

- Single prompt: `C1×264` ~237–257 tok/s; `C1×596` ~527 tok/s; `C1×1177` ~782 tok/s; `C1×2007` ~934.8 tok/s (2147 ms, +77% vs 527 baseline).
- Packed: `C4×517` ~899–905 tok/s; `C8×268` ~783 tok/s; `C16×102` ~539 tok/s; `C32×64` ~547–600 tok/s vs ~90 baseline.
- Long multi-turn: suffix prefill often ~0.4–0.6 s with high prefix hits; some turns ~2.1–2.3 s due to cache/KV capacity behavior (ledger).
- `k_wmma_mqa_bf16_32h` attention prefill: DSA 9.43→5.76 ms/L, SWA L0/L1 4.57→1.60 ms/L; FP8 GEMM up to 28.7 TFLOP/s at M=1024.

---

## 3. Decode: detailed mechanisms and optimizations

### 3.1 Per-layer decode pipeline and PM4 graph orchestration

`DeepSeekV41.step(token_id, full_logits=False)` executes one token through 40 layers:

1. **Engram prefetch start**: `engram_hasher.step(token_id)` produces hash indices for layers 1 and 14; `_engram_prefetch_start` schedules row reads so they overlap with subsequent compute.
2. **Embedding**: BF16→f32 token embedding copied into `s_h0` (hc copies), `s_pre0 = [1,0,0,0]`.
3. For each layer `L`:
   - **Engram (L=1,14)** if present: fetch rows, dequantize `E4M3 * 2^(e8m0-127)` into `s_eng_in`, FP8 `eng_wkv` (rank-split 12800 columns each in TP=2), optional BF16/raw exchange, gate from RMS/dot product, residual add to `s_h0`;
   - **DSpark capture** if enabled and L∈{37,38,39}: `g.finish()`, copy mean of `s_h0` over HC copies into `cap_h1[L-37]`;
   - **Attention**:
     - short context (`pos < hp["index_topk"]`): launch prebuilt `gr_attn_full` or alternating `gr_attn_e0/e1` (one graph containing q/kv projections, norms, RoPE, KV write, compressor/indexer, sparse attention, inverse RoPE, `wo_a`/`wo_b`);
     - long context: `gr_attn_qkv` → barrier → RoPE/key copy → compressor/indexer → sparse attention → inverse RoPE → `gr_attn_o`;
   - if TP=2: `g.finish()`, `link.exchange_raw(self._tx_mv, self._rx_mv)` (BF16 activation exchange for attention sum);
   - **Overlapped FFN**:
     ```
     g.graph_launch(d["gr_ffn_gate"])
     fence_r = g.submit()
     g.graph_launch(d["gr_ffn_sh"])   # shared expert runs while CPU packs MoE
     g._kick()
     g.wait(fence_r)
     ```
     CPU unpacks top-6 expert IDs/weights (`s_top_e`/`s_top_w`), assigns owners `_assign_experts`, optionally lossy-filters (`ALTAS_FAST_COLD_SKIP`), fetches local expert slots (`_fetch_experts_parallel`), packs pointer arrays (C or Python), launches `gr_moe[ne]` (or `k_reduce_add_bf16`/`k_reduce_add_rows` then BF16 pack when `ne=0`/TP=2), optionally starts `_maybe_prefetch_next(L)` if cold streak active, then if `world>1` finishes and exchanges BF16 MoE result; otherwise `g.barrier()`;
   - `gr_ffn_post` (HC post FFN) writes back to `s_h0`.
4. **Final head graph**:
   - greedy default: `gr_head`: `k_hc_pre_buf` → RMSNorm final → `k_head_i6_s1_t1` → `k_head_thr` (delta=0) → `k_head_i6_s2` → `k_argmax_batch` into `s_am_id`/`s_am_val`;
   - `full_logits=True`: `gr_head_full`: HC pre → final RMSNorm → `k_bf16_gemv_u4` full local vocab into `s_logits` → `k_argmax_batch`.
5. Update `pos += 1`; cold-streak tracking: if `exp_misses` increased this step set `_cold_streak=2`, else decrement if >0.

**Why PM4 graphs matter:** each graph packs many kernel launches and barriers into one indirect buffer submitted with a single `PKT3_INDIRECT_BUFFER`; host-side launch/state setup amortizes to one kick. `_state` caching inside `Gpu` further avoids redundant `SET_SH_REG` packets.

**C fast paths:** with `build/libaltas_fast.so` and `ALTAS_C_FAST=1`:

- `c_verify_moe_fast`: balanced assignment + pointer packing + direct PM4 ring emission for all-hot experts (~1.5 µs/layer, ~0.06 ms across 40 layers vs ~6.0 ms Python in ledger), hidden behind shared-expert graph; fallback to Python when any expert is cold/untouched;
- `c_dspark_route_and_moe`: top-3 sqrt(softplus) routing + pointer packing + direct PM4 emission for the 3 DSpark layers;
- `c_medium_moe_prep`/`pack_wave`/`emit_wave`: C preparation and PM4 emission for medium multi-token batches;
- `c_engram_deq_f32`, `c_engram_unpack_bf16_pair`: dequant/unpack without CPU bounce;
- `c_exchange_raw`/`c_tbstream_exchange`: GIL-free socket/tbstream transport.

Build command:

```sh
gcc -O3 -march=native -shared -fPIC -pthread altas_fast.c -o build/libaltas_fast.so -lm
```

If the file is absent or `ALTAS_C_FAST=0`, pure-Python fallbacks work except direct `tbstream` transport, which requires `c_tbstream_exchange`.

### 3.2 Expert cache and memory subsystem (deep detail)

#### Slot layout and I/O

`_ensure_exp_layout` defines a weights-first layout inside each `18,800,640 B` slot:

```text
w1 = inter * (dim // 2) = 2304 * 2560 = 5,898,240 B
s1 = inter * (dim // 32) = 2304 * 160 = 368,640 B
offsets:
  view 0: [0, w1)                          w1.weight
  view 1: [3*w1, 3*w1+s1)                 w1.scale
  view 2: [w1, 2*w1)                      w3.weight
  view 3: [3*w1+s1, 3*w1+2*s1)            w3.scale
  view 4: [2*w1, 3*w1)                    w2.weight
  view 5: [3*w1+2*s1, 3*w1+3*s1)          w2.scale
  slot size = 3*(w1+s1) = 18,800,640 B (4 KiB multiple)
```

GPU pointer packing uses views 6..11 (device addresses of views 0..5). Weights are contiguous for a single O_DIRECT `preadv`; scales follow.

`_alloc_expert_slot` carves slots from ~574 MiB slabs (32 slots per slab) to avoid KFD `ioctl` calls during decode. `_fill_expert_slot(L,eid,slot)`:

- **v2 repacked store**: reads `weights_bytes=17,694,720` directly into slot base via `_preadv_into` (weights + aligned compressed scale buffer in one iovec pair); decompresses scales into slot views with `decode_scales_into`; no CPU copies of weights;
- **safetensors fallback**: groups the 6 tensor reads by fd and offset gap <=65,536 B; O_DIRECT `pread` into a 20 MiB per-thread mmap buffer (with aligned start/end), then copies tensors into slot views;
- `_od_tls` buffers (2 MiB scales / 20 MiB data per thread) are allocated once per thread; `_get_od_fd` tries O_DIRECT and falls back to buffered fd if unsupported.

#### Ownership map

`ssd_opt.load_owners_asym(weights_dir, n_layers, n_routed)` when `ALTAS_OWNERS_MAP` (`ds41-pop.f32` default) exists:

1. Reads float32 map of length `n_layers * n_routed`, reshapes `(L, E)`, normalizes each layer by its row sum `p_norm = pop / row_sum`.
2. Ranks all `L*E` normalized entries globally; top `hot_frac` (default `0.80`) are the **hot tier**, rest cold. Flattening normalized probabilities equalizes marginal hit probability across layers (flatter layers can receive more hot experts).
3. For each layer, iterates experts in descending layer popularity; hot experts use round-robin accumulator `acc_h += hot_r0_ratio` (default 0.50), assigning rank 0 when `acc_h >= 1.0` (subtract 1) else rank 1; cold experts use `acc_c += cold_r0_ratio` (default 0.50). This creates an exact fractional split with deterministic interleaving; `ALTAS_HOT_R0_RATIO` and `ALTAS_COLD_R0_RATIO` can bias ownership.
4. Fallback binary `ds41-owners-asym.bin`/`ds41-owners.bin` with magic `DS41OWN1`; else deterministic parity `(L+eid)&1`.

At runtime, `_assign_experts(L, eids)`:

- in strict split mode (`_strict_owners=True`), returns `hot_owner[L,eid]` (or parity if -1); **no spill** allowed; missing local expert raises `RuntimeError` in `_fill_expert_slot`;
- otherwise: pinned `hot_owner` experts keep their rank; unpinned experts rebalance toward `cap = ceil(6/2)=3`; extreme pinned splits (5/1 or 6/0) allow cap up to 4 by spilling only unpinned? Code: first loops over unpinned if count > cap; then loops all if count > cap_pin = min(6, cap+1)=4. This keeps strict disjoint hot sets mostly balanced.

#### Eviction policies

`_evict_lfu_lru(pinned=None)` picks a victim (slots protected by `pinned` set of current layer expert keys are skipped):

- `unhit_decay` (default):
  1. O(1) fast path: pop the first key from `_unhit_queue` (preloaded/untouched experts ordered by popularity insertion); skip if in pinned; this evicts never-used preloaded experts before touching active experts.
  2. Otherwise scans `ALTAS_EVICT_WINDOW` (default 128) entries from exp_cache LRU order; computes `stale = 1 if k in _step_touched or k in _prev_step_touched else 0`; if `stale` is worse (higher) than `best_stale`, skip; else `val = freq * exp((clock - last_used) * (-1/ALTAS_EVICT_TAU))` (tau default 2048; if age<=0 val=freq); chooses minimal `(stale, val)`.
  3. Removes victim from exp_cache, freq, last, preloaded, unhit; zeros `_slot_ptrs[L,eid,0]`.
- `unhit`: O(1) untouched preloaded first, then windowed LFU-LRU (minimum frequency, stale last).
- `unhit_lru` / `lru`: O(1) untouched first / pure LRU (break at first eligible in OrderedDict) with Least-Stale protection only in scanned variants (for `lru`, first non-pinned key immediately chosen).
- `decay` / `lfu_lru`: windowed decayed LFU-LRU / plain LFU-LRU without untouched fast path.

If all entries are pinned or cache cannot evict, `_acquire_expert_slot` may allocate new slab slot or, if memory pressure (`mem_free_bytes < min_free + slab_sz*32`) evict anyway (unless all pinned; then allocate/new may fail and reduce max cache).

`_touch_experts_hit`/`_fetch_experts_begin` update `exp_last`, `_step_touched`, move_to_end, increment frequency up to cap 64; `_begin_decode_step_cache` rotates `_step_touched` into `_prev_step_touched` each step so experts used in current+previous step avoid eviction (Least-Stale).

#### Preload algorithm

`_preload_hot_experts()`:

- chooses map name `ALTAS_PRELOAD_MAP` or `ALTAS_POP` or `ds41-pop.f32`;
- if population size = L*E normalizes rows, else uses flat; sorts flat indices descending stable;
- `want = min(preload_count, max_cached_experts)` then caps by free memory:
  `safe_n = max(0, (mem_free_bytes - min_free_bytes - 1 GiB) // slot_size)`; `want = min(want, safe_n)`;
- walks sorted global list, assigns `hot_owner` (if -1 picks `idx % world` and stores), collects `(L,eid)` owned by this rank up to `want`;
- allocates slots, reads in **I/O offset order** (repacked record offset if available else shard/offset) with 8-thread pool, then inserts into `exp_cache` in reverse popularity order so LRU head is least popular and tail is hottest;
- initializes `_exp_freq` tiers: first 40% of preloaded keys freq=12, next 30% freq=4, next 15% freq=2, rest freq=1; `_unhit_queue` contains all; `_slot_ptrs` filled only for non-`unhit*` policies (for `unhit*`, updated when first touched or lazily via `_gather_slot_ptrs` C / Python fallback).

#### Prefetch and cold-miss behavior

- `_maybe_prefetch_next(L)`:
  - called after MoE launch in `step` (and verify path analog) only if `_cold_streak > 0`, `L+1 < n_layers`, predictor loaded, `len(_prefetch_futs) < 4`;
  - `predictor.predict(L+1, self.s_xn, topk=8)` runs `k_bf16_gemv` (~17 µs) + CPU top-8;
  - takes at most 2 predicted experts that belong to this rank and are not in cache/prefetch, acquires slot and submits `_fill_expert_slot`; `_reap_prefetches(max_layer=...)` moves completed futures into cache and frees stale slots.
- `_fetch_experts_begin` resolves hits, in-flight prefetches (tracks `pf_hits`, `pf_lens_used`), counts misses (`exp_misses`, `_read_unique`, `_rereads`), and starts async reads; `_fetch_experts_wait` waits futures and sets `gpu._open=False` to invalidate GL2/GLK cache when newly CPU-filled GTT slots are read by GPU (prevents stale lines).
- `_cold_seen` 2-hit ghost filter applies when `stream_max_cnt > 0` and `_cache_is_full()` and no `_unhit_queue`: first mention streams through scratch (`_get_pf_tmp_slots(32)`), second promotes to cache. For decode medium, `stream_max_cnt` defaults: `2` if prefill, `0` if `N<8`, `1` otherwise (`ALTAS_BATCH_STREAM_THR` overrides).

**Tuning implications:**

- `--preload-gb` should target the hot tier but leave `ALTAS_MIN_FREE_GB` + kernel/scratch headroom. Ledger showed `--cache-gb 106 --preload-gb 104` + `ALTAS_MIN_FREE_GB=5.5` stable, while `108/106` + 3.5 caused `kswapd` 20–60 ms stalls on `t_draft`.
- Prefer `unhit_decay` + calibrated map; validate any policy change with `ALTAS_TRACE_DIR` replay and `/health` rereads.
- `ALTAS_PREFETCH_LENS`/`ALTAS_PRED_PROBE` default off; the ledger found naive router-lens only 17% cold precision and wasted 83–86% of reads when ~99.5% RAM-hot, and rejected zero-shot SP-MoE drafter prediction (0% cold precision). Only enable after tracing misses and validating per-layer accuracy.

### 3.3 Transport and collectives (deep detail)

`Link` supports 3 transports with the same control protocol (`ATHR` roles, `AT41` frames `<III>` magic/tag/len):

- **TCP** (`--transport tcp`):
  - control TCP socket + one data socket per cable (role 0/1/2); second cable via `peer2`/ICMP probe;
  - `_tune_sock`: `SO_BUSY_POLL=50` µs, `TCP_NODELAY`, `TCP_QUICKACK`, 8 MiB send/recv buffers;
  - small transfers (<128 KiB) go through direct non-blocking-ish paths; 8 KiB <= n < 128 KiB with 2 cables are striped (midpoint aligned 64 B); payload >= 128 KiB uses 3-thread pool for full-duplex send/recv; C `c_exchange_raw` bypasses GIL and Python exceptions for single/dual-rail send/recv.
- **USB4 relays** (`--transport usb4`):
  - control stays TCP; data rails attach to local Unix relay sockets (`ALTAS_USB4_SOCK0=/tmp/tbrelay.sock`, `ALTAS_USB4_SOCK1=/tmp/tbrelay1.sock`); `ALTAS_USB4_RAILS` forces 1/2 rails;
  - after attaching, exchange `CMD_READY` with rail count both ways and ping `ATHU` 4 bytes on each rail to guarantee relays bridged; if port/socket missing, fails fast with hint to start relays;
  - ledger: 2 usb4 rails reduced `K=2 BOTH_WARM net` from 14.3→8.5 ms/step and `K=4 ANY_COLD` by 17.1 ms.
- **Direct tbstream** (`--transport tbstream`):
  - `_RawCharFD` wraps `/dev/tbstream*` character devices (`ALTAS_TBSTREAM0=/dev/tbstream1`, `ALTAS_TBSTREAM1=/dev/tbstream0`); no TCP data sockets; control handshake + `ATHU` rail barrier same as usb4;
  - `c_tbstream_exchange` streams in lockstep chunks of 128 KiB per rail (so the 1 MiB RX ring is never overrun), supports 1 or 2 rails with striping threshold `ALTAS_TBSTREAM_STRIPE_MIN=256`;
  - requires `build/libaltas_fast.so`; ledger microbench: 10 KB BF16 ~29 µs, 20 KB f32 ~30 µs, 256 KB ~179 µs (1.46 GB/s/dir), 4 MB ~1.995 ms (2.10 GB/s/dir = 4.20 GB/s full-duplex), 0% idle CPU; warm verify `t_ver[2..6]` 53.2/59.6/67.8/80.8/85.8 ms and `T=1.0` warm 27.03 vs 25.98 tok/s under usb4.
- **Collectives**:
  - `exchange_raw`: headerless equal-size full-duplex; used for tensor BF16 activations (dim*2 bytes per token), hidden argmax (16 B/token), Sampled pack exchange;
  - `exchange_bytes`: tagged frames; used for control and signal/verify sampling exchanges (tags 901/902);
  - `allreduce_sum(..., bf16=True)`: f32→bf16 truncation (top 16 bits, deterministic), exchange, sum in fixed order `rank0 + rank1` on both ranks; used in decode TP activation reductions and prefill `_gpu_bf16_allreduce` (which converts on GPU and adds via `k_bf16_add_f32`);
  - `ALTAS_STRIPE_MIN` default 8192; ledger A/B 8192 (2 rails) vs 65536 (1 rail): 29.53 vs 28.98 tok/s greedy, so default kept.

### 3.4 Batching, slots, and scheduler mechanics

#### Scheduler loop

`ContinuousScheduler._engine_loop`:

- handles pending reset (clear prefix cache and free slots), then `_admit_waiting`, then cancels/retires cancelled requests before GPU work;
- if multiple active requests: snapshots `cur_batch = list(self._active)`; `slot_ids`, `in_toks = next_tok`;
- **B=1**:
  - `can_spec = use_speculative and hasattr(adapter,"step_speculative") and not req.stop_strs and (len(prompt)+len(gen)) < max_seq - max_step_toks - 2`;
  - if can_spec: calls `adapter.step_speculative(slot_id, req)` returning `(emitted_tokens, next_token)`; emits all `emitted_tokens` except sets `next_tok = nxt` (the last token is still pending emission? In scheduler code: `emitted, nxt = step_speculative`; loops `_emit_token` over `emitted`; `req.next_tok = nxt`. In `DS41ServeAdapter.step_speculative`, returned `em_kv = seq[:acc+1]` (includes accepted anchor + drafts) and `nxt_pred`; so emitted includes accepted sequence and `nxt_pred` becomes next pending token).
  - if not can_spec: emits current `next_tok`, then calls `adapter.step_batch([sid], [tok], [req])`.
  - Note: with stop strings, B=1 still works but bypasses spec; with prompt near `max_seq - max_step_toks - 2`, spec disabled for safety.
- **B>=2**:
  - batched DSpark eligibility: `use_speculative`, `2 <= len(cur_batch) <= max_b_spec` (`64` if all requests greedy else `ALTAS_BATCH_SPEC_MAX_SAMP`, default 16), `min_rem >= 2`, adapter has `step_decode_dspark_batch`, and every request satisfies `presence_penalty == 0`, `not stop_strs`, and enough `max_seq` room.
  - `dk_cur`: all-greedy -> 5 if `nb<=32`, 3 if `nb<=48`, else 2; else 3 if `nb<=8`, else 2; bounded by `min_rem - 1`.
  - if adapter returns `acc_lists` not None: for each request emits `[t0_in] + acc[:-1]` and sets `next_tok=acc[-1]`; else emits current tokens then calls `step_batch` for whole batch.
  - retires finished/cancelled requests each step.
- `_emit_token`: handles stop token (finish_reason stop), `max_tokens`, decodes token deltas via `adapter.decode_tokens` with stable prefix `_dec_prefix`/`_dec_tok_idx` until tail no longer ends with U+FFFD (to avoid splitting multibyte UTF-8), holds back up to `max(len(stop))-1` chars when stop strings configured, cuts on stop string, enforces `max_seq - 2`, flushes pending decoded text.
- `_retire`: calls `cleanup_request`, snapshots final slot into prefix cache if not cancelled, frees slot, logs request line `[serve] done pp=... tg=... tok/s spec=... cache=...`, pushes `done` event with timings; records `exp_hits/misses` deltas relative to admission.

#### Slots

`DS41KVSlot`:

- per slot `win_kv` list of `(window+64, head_dim)` f32 buffers per layer (~40 × 192×512×4 ≈ 15.7 MB/slot), plus compressed caches per layer with `has_comp` (`comp_kv (cap,288)`, `idx_k (cap,64)`, `idx_ks (cap,4)`) at initial capacity `min(max_seq,4096)//ratio+16`, growth ×4 up to `max_seq` in `ensure_capacity` (alloc new, copy prefix using `self.pos//ratio+2` rows, free old);
- ratio>1 staging `(ratio, hd)` f32 ×2 per compressed layer; `ds_win_kv` per DSpark block;
- `share_native=True` aliases model buffers (B=1 active slot and `continue_native_prefill`), avoiding copies; `copy_from_active`/`copy_to_active` transfer engram history, window rows (`[:win]`), compressed caches, ratio>1 staging, DSpark windows; note `copy_from_active` calls `g.finish()` before copying if DSpark windows exist.
- snapshot/restore copies CPU arrays; snapshot_active skips copy-through-active.

#### BatchDecodeRunner

- `BatchDecodeRunner.__init__` allocates `pos_arr`, `kv0_ptrs`, `kv1_ptrs`, `idxs`, `n_idxs`; `self.max_batch = max(verify_runner.max_k, max_batch)`.
- `_ensure_medium` allocates M=192 token workspace:
  - hidden buffers; gate `(256,n_routed)` (max 192 tokens); top_e/top_w `(M, n_act)`; logits `(256, local_vocab)`; head screening for 16 rows `(16, local_vocab)` / `(16,2)`; Engram buffers; compressor scratch and ptr tables for up to 6 sub-slots per layer; MoE scratch `MS=M*n_act=1152`; direct PM4 C table for 13 kernels; `md_pos`, `md_wpos`, `md_kv0/1` per layer pointer matrices; prebuilt index arrays.
- `_step_tokens_medium`:
  - for N<=6 chunks use verify-style kernels; for N>=7 uses WMMA v3 (`k_wmma_fp8_v3`/`k_wmma_mxfp4_v3_me`) in chunks/full; generic chunks split N into groups of 6 (or 5 to avoid a 1-token tail) inside `_get_md_graphs`;
  - supports `stage_win=True` for speculative staging into `win_kv[win:win+K]` and `st_snaps` GPU snapshot of ratio>1 staging for rollback;
  - `_commit_win_kv_batch` writes staged accepted rows into slot rings across all B slots ×40 layers in one `k_commit_win_kv` dispatch (~35 µs) when B<=64, else Python loops.
- `step_batch`:
  - `vf.max_k < B <=64` -> medium `_step_tokens_medium`, then updates slot `pos/tokens`, feeds DSpark batch if loaded and all slots have `ds_win_kv`;
  - `B>64` -> `_step_batch_large` (`_ensure_large` allocates B128 buffers, logits `(128, local_vocab)` ~32 MB, `lg_cap_h[3]`, etc.; supports B 7..128; `M_pad=64 if B<=64 else 128`).
- Large path uses WMMA FP8 v2 for dense weights, WMMA MXFP4/multi-expert for MoE, GPU Engram, BF16 WMMA chunks for LM head; batch graph code is not the default path when server `--max-batch 64` (because `B<=64` stays medium for 7..64).

#### Batch size guidance

- `B=1` maximizes single-stream latency and allows `SpecPilot` depth choice; `B=2..6` uses verify-graph reuse with multi-slot kernels; `B=7..64` uses medium WMMA; `B>64` uses large WMMA and is only reachable if adapter/server `max_batch` >64 (adapter accepts 1..128; scheduler caps `max_batch` at adapter max, server default 64).
- Aggregate throughput rises with B while working set fits cache; heterogeneous domains multiply expert union and misses. Ledger matrix: code greedy `B=32` ~83–94 tok/s, `B=64` ~110–118 tok/s; mixed 8-domain B=32/64 dropped to ~48/45 tok/s greedy and ~40/43 tok/s sampled due to 5,100–6,050 misses.
- `--max-sessions` affects prefix cache memory and hits; `--max-batch` affects KV slot memory; each slot holds window + compressed caches + staging + DSpark windows.

### 3.5 Decode optimization checklist

| Lever | Mechanism / flag | Notes |
|---|---|---|
| Keep graphs and C fast paths | build `libaltas_fast.so`, `ALTAS_C_FAST=1` | Removes host launch/packing overhead; required for tbstream |
| Fastest transport | `--transport usb4`/`tbstream`, `ALTAS_STRIPE_MIN=8192` | Measure `net` share/verify timings; tbstream best when available |
| Cache sizing/headroom | `--cache-gb`, `--preload-gb`, `ALTAS_MIN_FREE_GB` | Avoid swap/kswapd; watch MemAvailable |
| Calibrated ownership/preload | `ds41-pop*.f32`, `ALTAS_OWNERS_MAP`, `ALTAS_PRELOAD_MAP` | Reduces misses; maps must match repacked stores |
| Eviction policy | `ALTAS_EVICT_POLICY=unhit_decay`, `EVICT_WINDOW`, `EVICT_TAU` | O(1) untouched preload eviction + Least-Stale |
| Avoid hot expert replication | strict ownership/split container | Ledger rejected replica; parity/misses regressed |
| Prefill admission/scratch | `ALTAS_PREFILL_ADMIT`, `ALTAS_KEEP_PF_SCRATCH` | Protect decode cache during long prefills |
| Engram prefetch/O_DIRECT | `ALTAS_ENGRAM_PREFETCH=1`, workers/threshold | Overlaps row reads; rank0 centralization in decode |
| Batch sizing | `--max-batch`, domain-coherent batches | Throughput vs expert union/cache misses |
| Speculative decode | `--dspark`, tuning below | Huge B=1/medium gains; keep cache warm |
| Profiling flags | leave off in production | `ALTAS_PROFILE*`, `ALTAS_DS_*_PROF` |

---

## 4. Greedy decoding: detailed path and optimization

### 4.1 Eligibility and exact cost path

For a request with `temperature <= 0` and `presence_penalty == 0`:

- `full_lg = False` in `DS41ServeAdapter.prefill_slot` / `step_batch`; `m.step(tid, full_logits=False)` launches `gr_head`;
- `sample_token(local_logits, 0, ..., force_exchange=False)` immediately calls `greedy_token`, no sampling pack/exchange;
- `VerifyRunner.verify(seq, full_logits=False)` returns logits (or precomputed argmax via `gr_head_greedy`) and greedy acceptance compares `preds[pi] == drafts[pi]`; `greedy_tokens_from_am(K)` exchanges `K*16 B` for all verified tokens in one raw exchange;
- if B=1 and `--dspark` enabled + no stop strings + room before `max_seq`, scheduler uses `step_speculative`; greedy path does **not** run full BF16 head; it uses screened 6-bit head and scalar/short exchanges.
- `presence_penalty != 0` or `temperature > 0` forces `full_logits=True` in served path, a major cost increase.

### 4.2 Exact 6-bit Cauchy-Schwarz screened LM head (how it works)

At load, `gr_head` graph construction runs `k_quant_head_i6` over each rank's local `head.weight` BF16 (`rows = local_vocab`, `k = 5120`):

1. Per row, compute `ss = Σ w_i^2`, `wn = sqrt(ss)`, `step = max(1e-12, sqrt(ss/k) * 0.104)`.
2. Quantize each weight: `q_i = clamp(round(w_i / step), -32, 31)` (6-bit signed integer).
3. Compute residual `se = Σ (w_i - q_i*step)^2`.
4. Pack `q_i` into 6 bits each (16 weights → 12 bytes, `3/4*k` bytes/row) and store `sc = step`, `bd = (sqrt(se) + 5e-4*wn) * 1.002` (safe Cauchy-Schwarz error bound). `bd` is deliberately conservative (~0.2% slack) to guarantee exact pruning.

At decode, head computation is staged:

- **Stage 1** `k_head_i6_s1_t{1..6}`: computes `ap[t,r] = (Σ q_i[r] * x_i[t]) * sc[r]` across tokens `t` in one pass over the quantized matrix (reads ~265 MB once for local vocab in ledger; ~1.13 ms quoted in docstring; `RPW=2` for NT>=3 cuts L0 x traffic 2×; software pipelined `wbuf`/`xbuf` double buffering).
- **Threshold** `k_head_thr` for each token:
  - computes `xn = ||x||_2 * 1.0001`;
  - computes `T_t = max_r(ap[t,r] - bd[r] * xn) - delta` via 256-thread reduction (warp DPP + LDS):
    - `delta` is `0` for greedy verify `gr_head_greedy` (per `k_head_thr` call arg 0 in `gr_head`/verify); lowering `delta` (even 0) keeps pruning exact while controlling survivor set; positive delta increases safety/survivors.
- **Stage 2** `k_head_i6_s2`: for every row r and token t checks `ap[t,r] + bd[r]*xn >= T_t`. Non-survivors (~99.65% of rows) get `-1e30` in a few cycles; survivors (~0.35%) run the exact BF16 dot product loop identical to `k_bf16_gemv_u4`, keeping bit-exact logit values.
- **Argmax** `k_argmax_batch` over resulting logits (only 1 row per token needed) produces local best id/value; in two-machine mode `greedy_token` exchanges 16 bytes (`value` + global token id) and picks larger value, lower token id on tie.

**Why it is exact:** `ap` is the dot product of quantized weights `(q*sc)` with x; the exact BF16 weight dot can differ from `ap` by at most `||w - q*sc||_2 * ||x||_2 ≤ bd * xn`. Any row with `ap + bd*xn < T = max_r(ap - bd*xn)` cannot be the global maximum because the row achieving max lower bound `ap - bd*xn` already beats its upper bound. `xn` slack `1.0001` and `bd` slack `1.002` account for floating-point rounding; `k_head_i6_s2` verifies the inequality with exact BF16 computation on survivors.

**Verify graphs:** `VerifyRunner._build_graphs` uses `gr_head_greedy` fusing `k_head_i6_s1_t{K} + k_head_thr(delta=0) + k_head_i6_s2 + k_argmax_batch` into one PM4 graph for `full_logits=False`; ledger measured 2.82–3.09 ms → 1.29–1.62 ms (~-1.5 ms/step) bit-exact. Full-logits graph `gr_head_full` uses direct `k_bf16_gemv_u4` for exact BF16 logits (needed for sampling).

### 4.3 Greedy speculative decode mechanics

Single-slot B=1 (`DS41ServeAdapter.step_speculative` / `DeepSeekV41.generate_stream`):

1. If `req.next_tok` is stop token, step it normally, feed DSpark, return it as emitted/next.
2. Compute `max_k = vf.max_k - 1` (5; verify max 6 rows including anchor); `lookup_k = min(max_k, lookup_max_k or 6)`.
3. If `pilot.should_draft()`:
   - if lookup enabled (`ALTAS_LOOKUP != 0`) and `lookup_k > 0`: `SlotLookup.draft(history, max_k=lookup_k, last_tok=nxt)` returns `(lookup_drafts, match_len)`; `DraftGate.choose([0,0,0], pl, ml)` compares lookup vs DSpark expected value (passing zero placeholder DSpark list means lookup wins if its rate beats calibrated DSpark typical value; actual code uses `gate.choose([0,0,0], pl, ml)` here and in generate_stream). If lookup chosen, `drafts=pl`, `confs=gate.p[src][:len(pl)]`, `src=src`, `take_lk=True`; no DSpark draft pass paid.
   - if not lookup chosen: DSpark `draft(...)` with `pmin` encoding of cutoff (`pcum` passed as negative float bit pattern over control channel; `pmin_head`/`pcum` semantics), `max_k=eff_max_k=min(max_k, req.max_tokens - len(gen_ids) - 1)`; passes `pilot.export_gate()` 32-float tuple to `draft` so follower cuts identically without round trip; greedy uses `return_confs=True`, `pmin=0.0`, `pcum=pcum_cfg` (default 0.12; passed as negative pmin protocol), `ALTAS_DSPARK_KCAP`, `ALTAS_DSPARK_HEAD`; returns drafts/confs.
4. `k_use = min(len(drafts) if take_lk else pilot.choose_k(confs), rem_toks)`; `drafts = drafts[:k_use]`, `confs = confs[:k_use]`.
5. If no drafts: regular `step` (`gr_head` greedy) + `greedy_token`; `pilot.observe_step(ms, had_miss=...)`; `dspark.feed_main(cap_h1..., pos0, sync=False)`; append token; return `[nxt], pred`; update `_spec_kstats[1]`.
6. If drafts:
   - `seq = [nxt] + drafts` (K = len(seq) <= 6); sends `CMD_STEP_MULTI` for two-machine; `preds = vf.verify(seq)`; accepts consecutive prefix `preds[pi] == drafts[pi]` until first mismatch; `acc` = number accepted drafts; `nxt_pred = preds[acc]`.
   - `gate.update(src, len(drafts), acc+1)` updates EMA probabilities for the selected source (`ds`, `lkS`, `lkL`).
   - if DSpark source: `pilot.observe_verify(K, ver_ms, confs, acc, had_miss=...)` updates timings, acceptance buckets, cooldown, and `_spec_kstats[K]` (`calls++`, `total_accepted += len(em_kv)`).
   - `em = seq[:acc+1]`; truncate at first EOS/EOT (`cut_n` / `em_kv`) to avoid committing post-EOS; `dspark.feed_main_k(vf.cap_h..., len(em_kv), pos0, sync=False)`; `vf.commit(pos0 + len(em_kv))`; send `CMD_REWIND`; extend `m._kv_tokens`; return `em_kv, nxt_pred`.

Key observations for optimization:

- Verify cost for K tokens is paid once over shared dense/expert weights; deeper K saves steps only if acceptance remains high. `SpecPilot.choose_k` picks K maximizing `expected_tokens / (t_ver[k+1] + t_draft)` using confidence-bucketed acceptance and live timings, so leave it enabled and feed it accurate timing (turn off profiler overhead).
- `ALTAS_DSPARK_PCUM` controls cumulative confidence product threshold: code computes `cum_p *= eff_conf` per step; if `cum_p * conf < pcum` at position i, stops drafting there. Lower `pcum` lets chains run deeper; ledger used 0.08 productively.
- `ALTAS_DSPARK_KCAP` caps draft head top-k packing width; lower reduces draft sampling cost but can lose mass; default 64; `i4` head quantized 4-bit (32 weights/16 bytes), `i6` opt-in ~1% acceptance gain for ~+0.9 ms/step.
- `DraftGate` priors: `ds` starts [0.72,0.64,0.55,0.47,0.40,0.34,0.29,0.25], `lkS` [0.55..0.18], `lkL` [0.94..0.68]; value `(1 + expected_accept_tokens(depth))/(c0+n_drafts+1)` with `c0=2.0`; updates conditional acceptance probability at depths `k < nd` +1 and `k == nd` 0, alpha 0.1 (EMA factor 0.9). `refused` increments on loss; every 16 refusals probes the demoted source once (can recover after context shifts).
- Greedy batched path (`B=2..64`):
  - adapter `step_decode_dspark_batch` returns None if DSpark disabled/not loaded or B>64 (greedy `max_b_ds=64`); scheduler eligibility as in §3.4.
  - `BatchDecodeRunner.step_dspark_batch`: computes `dk = min(draft_k, max(1, 192//B - 1))`; `pcum_b = 0.18 if B<=4 else 0.20 if B<=16 else 0.22`; `draft_batch` produces drafts for all slots; leader computes per-slot lookups (`compute_lookup`) and `DraftGate` chooses lookup vs DSpark with `cap_b = min(lookup_max_k, 63, max(1, 192//B - 1))`; broadcasts `take_lens` (byte per slot) so follower uses same source/length; concatenates `[last_tok]+draft` per slot; flattens all tokens to `tok_slots`, `flat_toks`, `tok_pos`; calls `_step_tokens_medium(..., stage_win=True, win_guard=max_seq_k-1)`; greedy predictions from `m.greedy_tokens_from_am(N_tot)` or `preds` from `verify`? For medium returns logits/argmax IDs; compares each slot draft prefix; truncates EOS; rolls back ratio>1 staging using GPU snapshots `md_st_kv/md_st_sc` (when rejected at odd position); `sl.pos = p0+n_acc`; `_commit_win_kv_batch`; feeds `feed_main_batch` or single-slot `feed_main/feed_main_k` when B=1.
- `max_spec_tokens` adapter property = 1 + max(vf.max_k-1=5, lookup_max_k=6 if enabled) = 7, used by scheduler for `max_seq` safety margin.

### 4.4 Greedy tuning checklist

- Keep `temperature=0`, `presence_penalty=0`, no `stop` strings when maximum throughput is desired.
- Use `--dspark`; keep lookup enabled unless it overshoots budget; tune `ALTAS_DSPARK_PCUM` (try 0.08–0.12) and `ALTAS_DSPARK_KCAP` (64 default; lower e.g. 32–48 if `t_draft` bottleneck).
- Keep target cache warm (`--preload-gb`, `--cache-gb`, `ALTAS_MIN_FREE_GB`); cold misses during verify are expensive and trigger cold-step cooldowns only on warm steps in SpecPilot.
- Keep `ALTAS_SPLIT_MOE=1`; use C fast paths and fastest transport.
- For concurrent greedy, batch requests in domain-coherent groups; measure `kstats` and `expert_cache` alongside tok/s.

---

## 5. Non-greedy / sampled decoding: detailed mechanics and optimization

### 5.1 Why sampled decoding costs more

When `temperature > 0` or `presence_penalty != 0`, the code leaves the greedy-only path:

1. `full_lg = True` in `prefill_slot`, `step_batch`, and `step_speculative`; `step` launches `gr_head_full`:
   - `k_hc_pre_buf` + final RMSNorm + `k_bf16_gemv_u4` over local vocab (exact BF16 logits, `s_logits`) + `k_argmax_batch`.
2. Distributed sampling must combine the two rank halves of vocabulary:
   - `_gpu_pack_topk_rows(logits_k, K, k_cap=256, delta=14.0*max(1,temp), presence_penalty, seen_tokens)` packs top-256 values/global ids per row into float64 `tx` (K × 512 float64 = 4096 B/row exchanged).
   - `k_top_filter_batch`: 8 waves/wavegroup, 256 threads, each wave accumulates up to 64 hits above dynamic threshold into its 64 slots; total capacity 512 candidates/row. `_tf_val`/`_tf_id` shape `(8,512)`, `_tf_cnt` `(8,8)` (32 KiB). It computes threshold from row max and `d_eff = delta + presence_penalty` if any seen token is local.
   - If any wave overflows 64 hits, code retries up to 4 times with binary-search `d_try = (lo+hi)/2` on the GPU (aiming for `max_wave_hits<=64` and total hits >=k_cap) before falling back to CPU `np.argpartition`; exactness is preserved because all excluded logits are strictly below threshold ≤ min top-k_cap.
   - For presence penalty, seen tokens in the local vocabulary are detected with `_gpu_pack_topk_rows`'s local `pen_set` (subtract penalty before packing); follower receives rank-1 seen tokens through `CMD_STEP_FULL`/`CMD_STEP_MULTI_FULL` so both halves penalize identically.
   - Exchange: single request uses `exchange_bytes` tag 901; speculative multi-token uses tag 902; batch uses `exchange_raw` (equal-size B×4096 B) for all rows.
3. CPU sampling per request:
   - combine local and peer vals/ids; `np.lexsort((gids, -vals))` deterministic descending value, ascending token id;
   - `temperature <= 0` returns argmax; else truncate to `top_k` if >0, drop `-1e30` padded entries, compute `exp((vals - max)/max(temp,1e-5))` normalize, apply top-p cumulative cut (`np.searchsorted(cdf, top_p)+1`), renormalize, `rng.choice(gids,p)`; `seed` initializes `np.random.default_rng` per request (`self._rngs[req_id]`).
4. Speculative sampled decode adds DSpark `q` and Leviathan rejection (see §5.2 and §6).

### 5.2 Batched sampling and distributed details

- `_pack_topk_many(logits_b, B, k_cap=256, delta=16.0)` calls `_gpu_pack_topk_rows` in chunks of 8 rows (max GPU batch rows = 8); `sample_tokens_batch` uses `delta=14*max(1,max temperature)` and exchanges one `exchange_raw` for all B rows; follower `_follower_sample_tokens_batch` uses fixed `delta=20.0`.
- Mixed/mixed-penalty batches: if any request has `presence_penalty != 0`, `DS41ServeAdapter.step_batch` falls back to per-request `sample_token` over the batch logits (`force_exchange=True`), which means per-request exchange and extra latency; keep penalty 0 for batch throughput.
- `sample_tokens_batch` is used when `any_sample=True` and all request penalties are zero in batch path; it loops per request on CPU for `top_k/top_p`/RNG but shares one exchange.
- `CMD_SRV_BATCH_STEP` sends sampled flags and seen-token lists per slot; rank 1 runs `_srv_batch.step_batch(any_sample=True)` and either `_follower_sample_tokens_batch` (all zero penalty) or per-request `_follower_sample_exchange`.

### 5.3 Exact speculative rejection sampling details

`verify_sample_speculative(logits_k, drafts, temperature, top_p, top_k, presence_penalty, seen_tokens, rng, q_dists)` (single-slot) and `verify_sample_from_packed(tx, rx, drafts, ... q_dists)` (batched):

For each draft position `i`:

1. Build target distribution `p` over the combined top-256 logits (GPU-packed, reused via `tx/rx` exchange; `verify_sample_speculative` packs directly with k_cap=256 for K tokens; chunked by `k_top_filter_batch` K<=8? Actually `_gpu_pack_topk_rows` use_gpu requires `1 <= K <= 8`; K<=6 in verify so yes):
   - greedy (`temp<=0`): `p = delta(argmax)`; accept draft iff equals argmax; return first mismatch with target argmax.
   - sampled: apply `extra_seen` presence penalty for tokens accepted earlier in this speculative burst; sort; top_k/top_p/temp transform as in `sample_token`.
2. **With `q_dists` (DSpark sampled)**: `q_map = dict(q_gids→q_p)` from drafter position `i`; `p_d = p(draft)`; `q_d = q_map.get(draft, 0)`; accept probability:
   - normal: `alpha = 1.0 if q_d<=0 else min(1.0, p_d/q_d)`; optional `ALTAS_FAST_SPEC_BOOST > 1`: if boost>1 and `p_d>=0.05` and `p_d >= 0.25*p[0]`, `alpha = min(1.0, (p_d/q_d)*boost)` (lossy, off by default boost=1).
   - if accepted, continue; if rejected, sample from residual `p_res(x) = max(0, p(x)-q(x))`, normalized (fallback to `p` if sum<=1e-12), return `(acc, nxt)`.
3. **Without `q_dists` (lookup point proposals)**: `alpha = p_d`; if accepted continue; if rejected, sample from `p` excluding the draft token (renormalized; fallback p if degenerate); return `(acc,nxt)`. This is exact for point proposal `q=delta(draft)`.
4. If all drafts accepted, sample next token from target row `K-1` (the extra target position after `[anchor]+drafts` sequence; note `logits_k` has K rows for seq of length K, and drafts length K-1; loop consumes rows 0..K-2, then row K-1 is bonus token).
5. Presence penalty accumulated `extra_seen` for accepted tokens not already in `seen_tokens`; used for subsequent row distributions.

Batched `verify_sample_from_packed` is the same distribution/rejection logic on pre-exchanged top-256 slices for each slot, used in `BatchDecodeRunner.step_dspark_batch` when `temps` provided; rank 0 is sole authority for RNG/rejection decisions and broadcasts accepted token counts/ids via `exchange_raw` (`n_acc_tx/rx`, `dec_tx/rx`).

### 5.4 Sampled decoding optimization checklist

- Use greedy when acceptable: `temperature=0` removes full-logit head and top-256 exchange and enables deeper/cheaper greedy speculation.
- For sampled workloads, keep `presence_penalty=0` (avoids full per-request exchange fallback and keeps batched DSpark eligible) and avoid `stop` strings (scheduler disables B=1 speculation/batched DSpark eligibility if stop strings present).
- Batch sampled requests with zero penalty; `ALTAS_BATCH_SPEC_MAX_SAMP` default 16 controls max concurrent sampled requests considered for batched DSpark; adapter `step_decode_dspark_batch` accepts up to 16 sampled slots (`max_b_ds=16`), ledger validated mainly `B=2..8`; batches >16 fall back to non-speculative `step_batch`.
- Keep `top_k` moderate (default 40): the packed exchange is fixed at top-256 per rank, but sampling cost/quality depends on top_k/top_p; very high temperature triggers overflow retries in `k_top_filter_batch` and widens `delta`.
- Use `ALTAS_DSPARK_PCUM` tuning (default 0.12; 0.08 tested) and keep `ALTAS_FAST_SPEC_BOOST=1.0` for exactness.
- Turn off `ALTAS_DS_DIAG` in production; use it only to inspect per-position `conf:q_tok:q_max:accepted` lines.
- Measure by `/health` `spec.t_ver`, `t_draft`, `spec.kstats` and request timings; sample-only throughput is lower than greedy by design.

---

## 6. DSpark internals, tuning, and sampled DSpark strategies

### 6.1 DSpark architecture and execution

`DSparkDrafter` (3 blocks `mtp.0..2`, block size `B=5`, noise token id `128799`, 128 routed experts top-3 per layer, target layers 37..39):

- Loaded lazily by `enable_dspark()`; when two-machine, leader sends `CMD_DSPARK_LOAD`; follower constructs/loads `DSparkDrafter` in lockstep.
- Weights loaded from `mtp.*`:
  - `main_proj[0..2]` FP8S projecting the 3 target hidden states (`cap_h1[0..2]` or `VerifyRunner.cap_h[...]`), `main_norm` BF16, `final_norm` BF16;
  - per-block attention/KV/norm/shared expert/router weights (TP/EP partitioned); `n_experts=128`, top-3;
  - `conf_proj = mtp.2.confidence_head.proj.weight` CPU f32; `mtp.2.markov_head.embed.weight` BF16 `mk_embed_u16`; `markov_head.head.weight` quantized to 4 bits `mk_i4`, `mk_sc4` via `k_quant_mk_i4`;
  - draft LM head: `head_i4` + `head_sc4` via `k_quant_head_i4` (default `ALTAS_DSPARK_HEAD=i4`), or `i6` reuses `m.head_i6`/`m.head_sc6`; default head_i4 shape `(local_vocab, dim/2)` uint8.
- `feed_main(h37,h38,h39,pos,sync)` / `feed_main_k(...,K,pos0,sync)` / `feed_main_batch(...)`:
  - write projected hidden states into DSpark block hidden buffers, update DSpark KV windows and ring buffers for the accepted tokens.
  - `feed_main_k`/batch process up to K rows in one graph / batch, with barriers ordering slot copies; `sync=False` used to overlap feed with subsequent verification after prefill? In served path `feed_main_k(..., sync=False)` followed by commit/rewind; ensure before CPU copy in slot copy.
  - DSpark state seeded after CED prefill via `_seed_dspark_from_prefill`: captured `cap_h` (layers 37..39, last <=128 tokens) fed via `feed_main_batch` in chunks <=64 (or `feed_main_k` chunks 6 for older path), matching `cap_pos0`.
- `DSparkDrafter.draft` single-token pipeline:
  1. `h0[0] = embed(anchor_token)`, `h0[1:B] = self._noise_h0` (precomputed zeros/noise init), positions `pos+1..pos+5`, build attention index tables `self.idxs` cached across calls (recomputed only when window length changes).
  2. For each of 3 blocks:
     - launch fused `gr_attn` (HC + QKV + RoPE + attention + wo + BF16 pack); if world>1 finish + `exchange_raw`;
     - overlapped FFN: launch `gr3_gate` → `submit()` fence `fence_r` → launch `gr3_sh` → `_kick()` → wait `fence_r`;
     - routing/MoE: fast C `c_dspark_route_and_moe` if available (`_c_ds_ok`), else CPU `sqrt(softplus)+bias`, top-3 sorted per block, group tokens by local expert; supports `k_p8_5120_t{2,3,4}_me`/`k_p8_2304_t{2,3,4}_me`, `k_mxfp4_w1w3_me`/`w2_me` for cnt=1, `k_swiglu_me`, `k_reduce_tok_bf16`; if world>1 finish+exchange;
     - launch `gr4` HC post.
  3. `gr_pre` collapse+norm; compute `x_conf_dots = x[:B] @ conf_proj[:dim]`; `mk0 = embed(anchor_token)`; `c0 = sigmoid(x_conf_dots[0] + conf_proj[dim:]·mk0)`.
  4. Early cuts:
     - `lim_k = min(B, max_k)`;
     - `pmin_head = pcum if pcum>0 else min(pmin, 0.25)`;
     - `cut0 = lim_k<=0 or (pmin_head>0 and c0<pmin_head)`; if `pilot_gate` provided, `SpecPilot.can_improve_from(pilot_gate, 0, pchain=1, exp=1, best=1/(t_step+t_draft), c0, lim_k)` false ⇒ cut0.
     - if cut0 return empty drafts (or empty q/confs).
  5. Head + Markov:
     - launch `_gr_head` (`k_head_i4_t5` for 5 rows) then fused `k_mk_i4_add` on row 0 with `mk0`; barrier;
     - for `bi` 0..lim_k-1:
       - if bi>0 compute `conf` from `x_conf_dots[bi]` + `mk_embed(prev_tok)`; apply `pcum` (`cum_p*conf < pcum` break) or `pmin`/`pmin_head`; apply `pilot_gate.can_improve_from` early cut; launch `k_mk_i4_add` for Markov embedding of `prev_tok` into logits[bi];
       - greedy: `nxt = m.greedy_token(logits[bi])`; `q_dists.append(None)`, `eff_conf=conf`;
       - sampled (temperature>0): `_gpu_pack_topk_row_f32(logits[bi], _ds_tx, k_cap=..., delta=6.5*max(1,temp))` where `k_cap = min(self._ds_kcap, max(32, top_k))` if top_k>0 else `_ds_kcap`; exchange raw f32/i32 `k_cap*8 B` (512 B at k_cap=64) across ranks; combine/filter/sort; truncate top_k; softmax temp; top_p; RNG choice; retain `(gids,qp)`; `q_tok = qp[idx_ch]`; `eff_conf = sqrt(max(0, conf*q_tok))`; append q_dist.
       - `cum_p *= eff_conf`; update `pilot_gate` progress; append `nxt`, `confs`; `prev_tok=nxt`.
  6. Returns drafts / `(drafts, confs)` / `(drafts, confs, q_dists)` depending flags.

**Single-token ledger timings:** DSpark total `draft+feed+commit` reduced from 10.38→8.50 ms/step through fusion/async in ledger; head_i4_t5 optimized to ~765 µs (~216.7 GB/s within 2.4% load-only bound); `t_draft` later 5.31 ms / 4.9–5.3 ms with C fast paths; `t_ver[2..6]` ~53–88 ms depending K/transport.

### 6.2 Batched DSpark details

`DSparkDrafter.draft_batch(slots, last_tokens, draft_k, pmin=0.25, pcum=0.18, temps=None, top_ps=None, top_ks=None, rngs=None)`:

- B_s = len(slots); if B_s==1 delegates to single `draft` (handles q return).
- Builds N = B_s * BLK rows (each slot: anchor token + BLK-1 noise tokens); positions `p_b+1+j`, window positions `win+j`; prebuilt per-row block-diagonal window attention indices (`b_idxs` each row sees its own slot window plus its own 5 tail positions).
- Uses pre-recorded `_get_b_graphs(B_s)` per B_s (graphs for 3 attention blocks + gate/shared/post/pre) with WMMA v3/MXFP4 multi-expert, GPU Engram? Wait DSpark has no Engram blocks; uses its own buffers. C fast `c_dspark_batch_moe` processes all N rows' routing+MoE directly; fallback Python groups owners by `flat_e % W == R` and uses p8_me / WMMA; weighted reduction `k_reduce_tok_w_f32`; allreduce across machines (`b_tx_bf`).
- Head stage:
  - `eligible` slots with `pos>=1` and `c0 >= pmin_head` (`pmin_head=pcum if pcum>0 else min(pmin,0.25)`);
  - `dk_use = min(BLK, max(1, draft_k))`; if `B_s*dk_use > 192`: `dk_use = max(1, 192 // B_s)`;
  - position-major packed head: rows = bi * n_el + ei for eligible slots; `n_hd = n_el * dk_use`;
  - if `n_hd <= 20`: run `k_head_i4_t5` in chunks of 5 rows (reads head_i4 once per 5 rows); else convert BF16 and run `k_wmma_bf16_gemm` over full head BF16 (`m.head_w`) into `b_logits`.
  - Markov loop per depth `bi`: evaluate confidence per active slot (`x_conf_dots[b,bi]` + mk_embed), greedy `cum_p`/pcum or sampled; settle Markov bias via `k_mk_i4_add_m` (multi-row) or `_batch`; greedy uses `m.greedy_tokens_batch` for all active rows; sampled packs top-k each active row (`_gpu_pack_topk_row_f32`, `delta_q=6.5*max(1,max_t)`), exchange raw across ranks, rank 0 samples q and sends `dec_tx` (`nxt` or -1) to follower; accumulates `q_dists`, `eff_c = sqrt(conf*q_tok)`; stops per slot when `cum_p*eff_c < pcum`.
- `draft_batch` docstring: B=2..16 simultaneous (guaranteed buffer `_ensure_batch` for B 2..32, `MAX_B=64` in ledger later; actual N=B*5 up to 320, batch code uses 192-row verify budget). It reads 3 DSpark layers + head once for all slots (~5–12 ms total vs B×6 ms in docstring).

`BatchDecodeRunner.step_dspark_batch` orchestration (detailed in §4.3/§5):

- `pcum_b` per mode; draft_batch; greedy lookup competition only if `not do_samp`; sampled has no lookup in batch path.
- Staging: saves `(p0, w_idx, st_bak, eng_len)` per slot; flattens `tok_slots`, `flat_toks`, `tok_pos`; `N_tot <= 192` enforced by scheduler `dk` and adapter; `_step_tokens_medium(tok_slots, flat_toks, tok_pos, any_sample=do_samp, capture_h=True, win_guard=max_seq_k-1, st_snaps=st_snaps, stage_win=True)` verifies all rows in one shared pass; `greedy_tokens_from_am(N_tot)` for greedy; `md_cap_h` captures layer 37..39 means for DSpark feed.
- **Greedy acceptance**: per slot loop drafts comparing `preds[o0+j] == seq[j+1]`, appends bonus `preds[o0+Lk-1]` if all accepted; truncates at first EOS/EOT; if rejected before max, restores ratio>1 compressor staging from `md_st_kv/md_st_sc` at `even_ti` if needed, or CPU backup; updates `sl.engram.history`, `sl.pos`, `sl.tokens`; n_accs/pos0s; commit windows via `_commit_win_kv_batch`; feed DSpark: for B=1 restore `ds_win_kv` from slot, feed_main/feed_main_k, copy back; for B>1 `feed_main_batch(slots, cap_h, offsets, n_accs, pos0s)`.
- **Sampled acceptance**: `_pack_topk_many(lg_all, N_tot, k_cap=256, delta=14*max(1, max_t))`; exchange raw `rx_t`; rank 0 loops slots calling `verify_sample_from_packed(tx_t[o0:o1], rx_t[o0:o1], all_drafts[b], temp/top_p/top_k/rng, q_dists=all_q[b])`; sets accepted tokens `acc_toks = drafts[:acc]+[nxt]`, truncates EOS/EOT, sends `n_acc_tx` byte per slot to follower; both ranks apply same slot state updates/rollbacks/commit; DSpark `feed_main_batch`.
- In single-slot `DS41ServeAdapter.step_speculative` sampled path uses `vf.verify(seq, full_logits=True)` (because `full_lg=True`), then `verify_sample_speculative(lg_k, drafts, ..., q_dists=q_dists)`; `send_step_multi_full` sends ranks seen tokens/penalty; follower exchanges packed top-256; exact rejection.

### 6.3 SpecPilot internals (adaptive depth & cooldown)

`SpecPilot(max_k=5)` state/algorithm:

- Warm timings initialized: `_warm_step=48.0`, `_warm_ver={2:60,3:70,4:80,5:90,6:100}`, `_cold_extra=0.0`, `t_draft=6.0`.
- `_miss_scale(K) = 1 + 0.55*(K-1)` models sublinear increase in distinct cold experts with K consecutive tokens.
- Acceptance priors: 5 depth rows × 5 confidence buckets (`<0.22`, `0.22..0.42`, `0.42..0.65`, `0.65..0.85`, `>=0.85`); rows 0..4 initial `(hits, trials)` pairs with denominator `4.0`:
  ```text
  depth0: (0.6,4) (1.5,4) (2.2,4) (3.25,4) (3.85,4)
  depth1: (0.5,4) (1.2,4) (1.9,4) (2.90,4) (3.65,4)
  depth2: (0.4,4) (1.0,4) (1.7,4) (2.70,4) (3.55,4)
  depth3: (0.4,4) (0.9,4) (1.5,4) (2.50,4) (3.45,4)
  depth4: (0.4,4) (0.8,4) (1.4,4) (2.40,4) (3.35,4)
  ```
- `_sync_effective()` enforces physical warm slope: sorted K in `_warm_ver`, clamps each `_warm_ver[K]` into `[prev+5.0, prev+14.0]` ms so peer-only SSD misses can't create impossible drops; then
  `t_step = _warm_step + _cold_extra * _miss_scale(1)`, `t_ver[K] = _warm_ver[K] + _cold_extra * _miss_scale(K)`.
- `export_gate()` packs exactly 32 floats (little-endian `<32f`): `[t_step, t_draft, t_ver[2],...,t_ver[6]]` (7) + `stats[i][b][0]/stats[i][b][1]` for `i=0..4, b=0..4` (25). Sent to rank 1 / drafter for lockstep early cut.
- `can_improve_from(gate, bi, p_chain, exp_tok, best_rate, c_bi, lim_k)`:
  - bucket `b` from `c_bi`;
  - `p_i = gate[7 + bi*5 + b]`, `p_ch = p_chain*p_i`, `exp_t = exp_tok+p_ch`;
  - `r_now = exp_t / (gate[2+bi] + gate[1])`; if `r_now > best_rate` returns True;
  - optimistic future bound: multiply `p_opt` by `gate[7+j*5+4]` (best bucket 4) for `j=bi+1..lim_k-1`, accumulate `exp_opt`, check `exp_opt/(gate[2+j]+gate[1]) > best_rate`; if none, returns False and caller cuts draft immediately.
- `choose_k(confs)`:
  - `best_k=0`, `best_rate=1/(t_step + t_draft)` (undrafted step baseline with draft already paid);
  - `p_chain=1`, `exp_tok=1`; for `i, c in enumerate(confs[:max_k])`: bucket b, `p_i = hits/trials`; `p_chain *= p_i`; `exp_tok += p_chain`; `k=i+1`; `t_k = t_ver.get(k+1, t_step + 12*k) + t_draft`; `rate=exp_tok/t_k`; keeps highest `k`.
- `observe_step(ms, had_miss)`: if no miss and `ms <= _warm_step*1.25`: EMA with alpha `0.15` if `ms<_warm_step` else `0.04` and decay `_cold_extra *= 0.88`; else add cold extra clip `min(80, max(0, ms-_warm_step)/_miss_scale(1))` with `_cold_extra=0.88*prev+0.12*extra`; then sync.
- `observe_draft(ms)`: clipped `ms_c=min(ms, max(t_draft*1.5,12.0))`; EMA alpha `0.15` if below current else `0.05`.
- `observe_verify(K, ms, confs, acc, had_miss)`:
  - update warm verify if K in table and (`not had_miss and ms <= warm*1.22`): alpha 0.15 if faster else 0.04; else cold extra clip `min(80, max(0,ms-warm)/_miss_scale(K))` EMA 0.88/0.12; sync;
  - for `i in range(min(len(confs), K-1))`: bucket; `trials+=1`; `hits += 1 if i<acc`; if trials>40 scale both by 0.85; if `i==acc` break (later positions unreachable);
  - cooldown only on warm (`had_miss=False`): `rate_ver=(acc+1)/max(ms+t_draft,1)`; `rate_base=1/max(t_step,1)`; if `rate_ver < 0.90*rate_base` increment `bad_streak`; if >=3 set `skip_left=3`, reset bad_streak; else reset bad_streak=0. `should_draft()` decrements `skip_left` and skips drafting while >0.
- In sampled single draft: `eff_conf = sqrt(max(0, conf*q_tok))` passed as confidence into `confs`; in batched sampled draft same. This `q_tok`-aware confidence (ledger calls SpecPilot v2) isolates low-probability tail samples (q_tok<0.15: ~17–23% accepted) from confident draws (q_tok>=0.70: ~84–93% accepted), avoiding wasted target verification and unlocking deep K=5/6 chains.

### 6.4 SlotLookup and DraftGate internals

`SlotLookup` (per conversation slot, lazy-built in batch compute_lookup or `step_speculative`):

- `idx`: dict mapping tuple of last `LOOKUP_KEY` (default 3) tokens to an end index int or list of up to `LOOKUP_CHAIN` (default 8) end indices; `n` tracks extended length; `LOOKUP_WINDOW=65536` max n-grams, when `len(idx) > LOOKUP_WINDOW` clears dict and sets `n = max(mm, n - LOOKUP_WINDOW//2)`.
- `_extend(toks)`: if `n < self.n` resets; scans `i` from `max(mm, self.n)` to `len(toks)-1`, keys tuple `toks[i-mm:i]`, stores end `i-1`; keeps latest `LOOKUP_CHAIN` ends.
- `_draft_seq(toks, max_k)`: if len < mm+1 return `([],0)`; extends index; looks up key of last mm tokens; tries candidates latest-first; computes backward match length up to `LOOKUP_MATCH_CAP` (64) while `l <= e` and tokens match from end; ties keep latest (strict >); if best_len < `LOOKUP_MIN_MATCH` (3) return `([], best_len)`; else returns `toks[best_end+1 : best_end+1+max_k]`, best_len.
- `draft(toks, max_k, last_tok)`: appends `last_tok` temporarily to avoid list copy when provided.
- Scheduler/step budget: single-slot `lk_k = min(vf.max_k-1, LOOKUP_MAX_K or override)` (<=5); batch `cap_b = min(lk_k, 63, max(1, VERIFY_ROWS // B - 1))`.

`DraftGate`:

- Per-slot probabilities `p[src][depth]` for `src` in `ds`, `lkS` (match<8), `lkL` (match>=8), initialized as listed §4.3.
- `_expected(p, n) = Σ_{k=0}^{n-1} Π_{j=0}^k p[j]` (expected accepted tokens incl. anchor before n drafts? value `(1+expected)/(c0+n+1)`).
- `choose(dspark, lookup, match_len)`:
  - if no lookup or match_len < `LOOKUP_MIN_MATCH`: `(False, "ds")`;
  - `src = "lkL" if match_len >= 8 else "lkS"`;
  - `vl = (1 + _expected(p[src], len(lookup))) / (c0 + len(lookup) + 1)`;
  - `vd = (1 + _expected(p["ds"], len(dspark))) / (c0 + len(dspark) + 1)` if dspark list non-empty else 0;
  - if `vl > vd`: reset refused[src], `(True, src)`; else refused[src]++, if `probe_every>0 and refused[src] >= probe_every` (16): reset refused and return `(True, src)` as probe; else `(False, "ds")`.
- `update(src, n_used, n_acc)`: `nd=max(0,n_acc-1)`; for `k in range(min(nd+1,n_used,len(p)))`: `p[k] += 0.1 * ((1.0 if k<nd else 0.0) - p[k])`. This is conditional acceptance EMA for each depth given prefix survived.
- In single-slot greedy, `gate.choose([0,0,0], pl, ml)` is called with placeholder empty DSpark list; its `_expected(...,0)=0`, so `vd=0`, but probe behavior still applies (lookup can be probed); if lookup returns empty, no lookup; DSpark fallback.

### 6.5 Lossless DSpark improvement strategies (checklist)

1. **Keep target verify cache warm**: speculative steps are useless if `Verify(K)` hits many cold experts; use calibrated maps, adequate preload/cache, `ALTAS_MIN_FREE_GB` headroom, and monitor `rereads`.
2. **Tune depth with SpecPilot, not fixed K**: read `spec.t_*`/`kstats`; lower `ALTAS_DSPARK_PCUM` (0.08–0.12) to allow deeper chains when acceptance is high; raise if over-drafting/wasted verify rows appear. Use `ALTAS_DSPARK_KCAP` (default 64) to bound draft head exchange/time.
3. **Keep default `i4` draft head**; test `ALTAS_DSPARK_HEAD=i6` only with A/B showing acceptance gain > extra head time (~0.9 ms/step in ledger).
4. **Keep early cuts**: `pmin_head`, confidence head cutoff, `pilot_gate` lockstep; never bypass them unless debugging.
5. **Use prefill seeding** (`capture_dspark` + `CMD_CED_DSPARK_SEED`) so the drafter cone is populated for cold prompts; keep `--dspark` on when prefill runs.
6. **Batch greedy DSpark** for concurrent requests (`B=2..64` greedy; scheduler picks draft depth by B) and keep domain-coherent batches; batching shares draft layers and target verify reads.
7. **Use n-gram lookup where it wins**; keep gate adaptivity and periodic probes; reduce `--lookup-max-k` if lookup consumes verify budget or has poor acceptance; disable with `--no-lookup` only when measurements say so.
8. **Maintain exact batch eligibility**: avoid stop strings and nonzero penalties for speculative batches; keep `min_remaining_tokens >= 2` and `max_seq` room.
9. **Use C fast paths and graphs**: `libaltas_fast.so`, `c_dspark_route_and_moe`, `c_verify_moe_fast`, fused head/Markov kernels, async `feed_main_k(..., sync=False)` + commit overlap.
10. **Transport**: lower RTT/bandwidth via `usb4`/`tbstream` if available; avoid saturation; measure `net` time.
11. **Reject anti-patterns**: no 2-branch tree drafting (ledger cost model rejected: extra row needs p(top-2)>0.39), no hot-expert replication across ranks (changed reduction order/Top-1 parity and increased misses), no aggressive `ALTAS_REPLICA_TOP_K`.
12. **Future lossless avenues**: farthest-future/windowed eviction; layer-targeted n+1 router-lens prefetch (weak layers L1–L3/L15–L16, strong layers ~L29–L38 with per-layer accuracy map); verification-block expert prefetch from draft/verify hidden states; `q_tok`-aware SpecPilot (already present in draft) further tuned.

### 6.6 DSpark without greedy (sampled DSpark): deep strategies

**Path selection:** `--dspark`, `temperature > 0` (or mixed batch with some sampled), `presence_penalty == 0`, no `stop` strings, and enough remaining tokens.

**Exactness contract:** sampled DSpark must supply `q` distributions and use Leviathan exact rejection. The default flags are exact (`ALTAS_FAST_SPEC_BOOST=1.0`). Key implementation details:

- B=1 `step_speculative`:
  - `full_lg=True` triggers `verify(seq, full_logits=True)` (BF16 full logits rows for K tokens) then `verify_sample_speculative`; top-256 target pack and raw exchange; DSpark `draft` returns `q_dists` if `return_q=True` (it is passed `temperature, top_p, top_k, draft_seed, return_q=True`). It uses `draft_seed = rng.integers(...)` sent to rank 1 for lockstep sampling.
  - draft sampling details: `k_cap = min(_ds_kcap, max(32, top_k))` if top_k>0 else `_ds_kcap`; per-draft `delta_q=6.5*max(1,temp)`; pack top-k f32/i32; exchange raw `k_cap*8 B`; combined halves sorted; truncate top_k; softmax with temp; top_p cut; RNG choice; q distribution retained; `eff_conf = sqrt(conf * q_tok)`; `cum_p` cutoff `pcum`; `pilot_gate` progress.
  - lookup can be chosen in single-slot sampled path if gate selects it: then `q_dists` is `None` for that step? In `step_speculative`, `q_dists` only set in DSpark branch; if `take_lk=True`, `q_dists=None` -> point-proposal rejection path (`q=delta(draft)`) exact.
- Batched sampled DSpark:
  - adapter `step_decode_dspark_batch`: `do_samp = reqs is not None and any(temperature > 0)`; `max_b_ds = 16 if do_samp else 64`; returns None if DSpark disabled or B > max_b_ds. Scheduler max sampled B = `ALTAS_BATCH_SPEC_MAX_SAMP` (16); scheduler draft depth 3 if B<=8 else 2, then `dk = min(draft_k, max(1,192//B -1))`.
  - `draft_batch` sampled path: returns `(drafts, q_dists)`; uses `delta_q=6.5*max(1,max_t)`, `k_cap = _ds_kcap` (not constrained by top_k in batched draft; top_k applied when forming q after combining); rank 0 alone samples and broadcasts acceptance; follower returns empty accepted list? In `step_dspark_batch`, `r0_acc_toks` only rank 0; follower gets `n_acc` bytes and applies slot state with zero token placeholders (only states matter). The scheduler emits accepted tokens from leader.
  - target verification in batch: `N_tot = B + sum(len(drafts)) <= 192` rows; `_step_tokens_medium(any_sample=True)` computes sampled top logits; `_pack_topk_many` packs top-256; `exchange_raw`; rank 0 `verify_sample_from_packed` with q_dists; residual sampling exact; `n_acc_tx` byte exchange; EOS truncation; rollback staging; commit windows; feed batch.
  - `pcum_b = 0.14` for sampled batched draft (vs 0.18–0.22 greedy); single `pcum` from `ALTAS_DSPARK_PCUM` default 0.12.
  - `ALTAS_DSPARK_KCAP` applies to DSpark q pack width; note B=1 sampled `k_cap` additionally uses `max(32, top_k)` when top_k>0, so large top_k can increase exchange bytes/time; keep `top_k` reasonable (default 40) and `ALTAS_DSPARK_KCAP` at least top_k if needed.
  - `ALTAS_ACCESS` no such; use `ALTAS_BATCH_SPEC_MAX_SAMP` up to 16; ledger validated `B=2..8`; higher B reduces draft depth and increases verify rows/exchange.
  - presence penalty / stop strings disable batched sampled DSpark eligibility; if request has penalty, falls back to `step_batch` (full logits/sampling, no batch DSpark).
- Overheads to watch with `ALTAS_DS_DIAG=1` (diagnostic only):
  - `conf`, `q_tok` (probability of sampled draft under q), `q_max`, accepted flag per position; low `q_tok` (<0.15) positions have ~17–23% acceptance; high `q_tok` (>=0.70) ~84–93% from ledger; `eff_conf=sqrt(conf*q_tok)` and cumulative `pcum` cut doomed tail chains before verify.
- Exact sampled tuning strategies:
  1. Keep `ALTAS_FAST_SPEC_BOOST=1.0`; any value >1 biases acceptance toward plausible tokens and is **not lossless** (ledger observed typos without guard; `1.8` gave 28.57 vs 20.78 tok/s in one profile but quality shifted).
  2. Tune `ALTAS_DSPARK_PCUM` (0.08–0.14): lower allows longer stochastic draft chains when confidence/q_tok are high; higher cuts earlier to save target verify rows/exchange. Use distinct prompts and per-position `DS_DIAG` stats to choose.
  3. Keep sampled batches penalty-free and stop-free; use `ALTAS_BATCH_SPEC_MAX_SAMP=16` if wanting up to 16 sampled slots in scheduler (adapter max 16); start at B<=8 as ledger validated.
  4. Keep target cache warm; sampled validation includes `full_logits` and extra top-k exchange; cold misses hurt more than greedy.
  5. Reduce `top_k`/temperature if quality allows to reduce `q` truncation width and overflow retries; `delta_q` grows with max temperature across active slots in batched draft, so mixing a very high-temperature request slows the whole batch's draft packer.
  6. If a request uses `presence_penalty != 0` or `stop`, separate it from high-throughput batches; run it outside speculative batch eligibility or accept fallback.
  7. There is no per-request "disable DSpark only for sampled mode" flag; use `presence_penalty`/`stop` eligibility semantics only if intentional, or disable `--dspark` globally for exact non-speculative sampled runs.
  8. If exact sampling not required, `ALTAS_FAST_COLD_SKIP=1` and `ALTAS_FAST_SPEC_BOOST>1` trade quality for speed (ledger: fast A 24.90 tok/s, fast B 28.57 tok/s vs 20.78 exact on one profile; Top-1 teacher-forcing dropped 99.48→97.92/96.88/95.83% in respective modes). Keep these flags strictly out of exact runs.

---

## 7. Cross-cutting optimization playbook

### 7.1 Recommended profiles

#### Exact single-user, low latency, greedy

```sh
./altas serve deepseek_v41 \
  --two-machines --peer <peer-address> --transport usb4 \
  --dspark --max-batch 4 \
  --cache-gb 106 --preload-gb 104
# env: ALTAS_MIN_FREE_GB=5.5 ALTAS_C_FAST=1 ALTAS_DSPARK_PCUM=0.08
```

- Use `--transport tbstream` instead when `/dev/tbstream*` + `build/libaltas_fast.so` are available and measured faster.
- Cache/preload numbers are ledger deployment-specific; recalculate for your RAM and expert store ownership. Always keep `ALTAS_MIN_FREE_GB` headroom.

#### Exact sampled workload

```sh
./altas serve deepseek_v41 \
  --two-machines --peer <peer-address> --transport usb4 \
  --dspark --max-batch 16 --cache-gb 106 --preload-gb 104
# env: ALTAS_BATCH_SPEC_MAX_SAMP=16 ALTAS_DSPARK_PCUM=0.08 ALTAS_MIN_FREE_GB=5.5
# request: temperature>0, presence_penalty=0, no stop strings, reasonable top_k
```

Keep `ALTAS_FAST_SPEC_BOOST` unset/1.0 for exact sampling. Verify with distinct conversations and lossless checks.

#### High-throughput mixed/concurrent serving

```sh
./altas serve deepseek_v41 \
  --two-machines --peer <peer-address> --transport usb4 \
  --dspark --max-batch 64 --max-sessions 128 \
  --cache-gb 106 --preload-gb 104
# env: ALTAS_PREFILL_ADMIT=512 ALTAS_ENGRAM_PREFETCH=1 ALTAS_LOOKUP=1 ALTAS_C_FAST=1
```

- Pack multiple cold prompts (`ALTAS_CED_PACK=1`), keep batch domain-coherent; watch `/health` `expert_cache` and reduce `--max-batch` if misses/rereads spike.
- `--max-batch >64` selects large WMMA path (supports up to 128 adapter) but aggregate benefit depends on working set/cache; measure.

#### Memory-constrained

- Lower `--cache-gb`/`--preload-gb` to keep >= `ALTAS_MIN_FREE_GB` free (consider 5.5 GiB margin for stable Engram/read behavior).
- Lower `ALTAS_PF_MAX_CHUNK`, set `ALTAS_KEEP_PF_SCRATCH=0` if scratch memory matters; keep `ALTAS_ENGRAM_ROW_CACHE=0`; verify `ALTAS_MLOCK_ENGRAM=1` is permitted or disable on hosts with locked-memory limits.
- Avoid `--max-batch` spikes; lower `ALTAS_BATCH_SPEC_MAX_SAMP` or reduce concurrent sampled requests.

### 7.2 Knob reference by area

| Area | Knobs | Key details |
|---|---|---|
| Prefill | `ALTAS_CED_PACK`, `ALTAS_CED_PACK_MAX`, `ALTAS_PF_MAX_CHUNK`, `ALTAS_PREFILL_CONT_MAX`, `ALTAS_KEEP_PF_SCRATCH`, `ALTAS_PREFILL_ADMIT` | Eligibility and thresholds in §2.1; memory release threshold 1.5 GiB; admission budget per prefill |
| Prefill kernels/MoE | `ALTAS_PF_SUBPROF`, `ALTAS_PROFILE`, `ALTAS_PF_MAX_CHUNK`, cache/preload | WMMA v2/v3 selection, `k_wmma_mqa_bf16_32h`, hit-first MoE, scratch ring |
| Engram | `ALTAS_ENGRAM_PREFETCH`, `ALTAS_ENGRAM_WORKERS`, `ALTAS_ENGRAM_ODIRECT`, `ALTAS_ENGRAM_ODIRECT_MIN_ROWS`, `ALTAS_ENGRAM_ROW_CACHE`, `ALTAS_MLOCK_ENGRAM` | Prefetch layers 1/14; rank-0 ship in decode; O_DIRECT threshold 192 |
| Cache/ownership | `ALTAS_OWNERS_MAP`, `ALTAS_PRELOAD_MAP`, `ALTAS_POP`, `ALTAS_HOT_FRAC`, `ALTAS_HOT_R0_RATIO`, `ALTAS_COLD_R0_RATIO`, `ALTAS_EVICT_POLICY`, `ALTAS_EVICT_WINDOW`, `ALTAS_EVICT_TAU`, `--cache-gb`, `--preload-gb`, `ALTAS_MIN_FREE_GB` | Strict disjoint ownership; `unhit_decay` default; avoid swap |
| Batch/scheduler | `--max-batch`, `--max-sessions`, `ALTAS_BATCH_STREAM_THR`, `ALTAS_BATCH_SPEC_MAX_SAMP` | Slot/prefix memory; ghost filter threshold; sampled batched DSpark limit |
| Decode C/transport | `ALTAS_C_FAST`, `--transport`, `ALTAS_STRIPE_MIN`, `ALTAS_USB4_*`, `ALTAS_TBSTREAM*`, `ALTAS_TBSTREAM_STRIPE_MIN` | GIL-free exchanges; C symbols; tbstream needs lib and devices |
| Greedy/spec depth | `--dspark`, `ALTAS_DSPARK_HEAD`, `ALTAS_DSPARK_PCUM`, `ALTAS_DSPARK_KCAP`, `ALTAS_LOOKUP*`, `--no-lookup`, `ALTAS_SPLIT_MOE` | SpecPilot cost model; DraftGate; `kstats` |
| Sampled spec | `ALTAS_BATCH_SPEC_MAX_SAMP`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `stop`, `ALTAS_FAST_SPEC_BOOST` | Exact Leviathan path; eligibility restrictions |
| Diagnostics | `ALTAS_PROFILE`, `ALTAS_PF_SUBPROF`, `ALTAS_MD_PROF`, `ALTAS_DSB_*`, `ALTAS_DS_*`, `ALTAS_PRED_PROBE`, `ALTAS_PREFETCH_LENS`, `ALTAS_TRACE_DIR`, `ALTAS_MEM_TRACE_DIR` | Off for production; `ALTAS_DS_DIAG` prints draft positions |

### 7.3 High-risk anti-patterns and validation

- **Do not benchmark repeated prompts**: prefix cache/expert warm state inflate numbers. Use distinct prompts/conversations; report cold vs warm.
- **Do not fill RAM completely**: ledger `--cache-gb 108 --preload-gb 106` + `ALTAS_MIN_FREE_GB=3.5` triggered 20–60 ms `kswapd` stalls; `106/104` + `5.5` stable. Leave margin for Engram buffers, scratch, and OS.
- **Do not leave profiler/diagnostic flags on**: `ALTAS_PROFILE`, `ALTAS_PF_SUBPROF`, `ALTAS_DS_DIAG`, `ALTAS_TRACE_DIR`, `ALTAS_MEM_TRACE_DIR` add overhead/log noise.
- **Do not use lossy flags for exact workloads**: `ALTAS_FAST_COLD_SKIP=1` and `ALTAS_FAST_SPEC_BOOST>1` explicitly change outputs/acceptance. Default exact path has all fast flags off/1.0.
- **Do not enable `ALTAS_PREFETCH_LENS`/`ALTAS_PRED_PROBE` blindly**: ledger found naive router-lens wrong 83–86% of cold reads at ~99.5% RAM hit and SP-MoE zero-shot prediction 0% precision; enable only after `/health` shows real cold-miss bottleneck and per-layer tuning.
- **Do not replicate hot experts**: ledger `ALTAS_REPLICA_TOP_K=12` broke Top-1 parity (191/192→188/192) and increased misses +21% to +122%; keep strict disjoint ownership.
- **Do not use `stop` strings or nonzero `presence_penalty` in high-throughput batches**: they disable/limit B=1 speculation and batched DSpark eligibility; `presence_penalty` also activates full-logit per-request sampling.
- **Do not force deep `K`**: at low acceptance or cold cache, deep K increases verify rows and SSD reads; rely on `SpecPilot` and `kstats`, tune `pcum` with traces.
- **Rank-based expert rerouting is lossy**: substituting a cold expert with a resident rank-local expert avoids SSD reads but changes the MoE function/output; it is not implemented as a flag today and must never be reported as exact/lossless. See §8 for the full mechanism, implementation map, risks, and lossless alternatives.
- **Always validate changes**: greedy exactness/logits; sampled output distribution/teacher-forcing parity; negligible output drift from any lossy flag must be intentional; verify `git diff --check` if editing docs/code.

---

## 8. Rank-based lossy expert rerouting to avoid SSD reads

> **Status and warning:** the current code does **not** implement rank-based expert rerouting as a switch. The existing lossy decode option is `ALTAS_FAST_COLD_SKIP` (which skips cold experts rather than rerouting them). Rank-based rerouting to a resident expert is a **lossy** extension strategy: it changes the selected experts and therefore the model output. It must behave identically on both ranks and must never be used when exact/lossless decoding is claimed.

### 8.1 What rank-based rerouting means

In normal EP=2 decode, the router selects the top-6 experts per token (`top_e`, `top_w`). `_assign_experts(L, eids)` maps each selected `(L,eid)` to its owner rank using `hot_owner[L,eid]` (populated from `ds41-pop*` by `load_owners_asym` or deterministic parity). The owner rank looks up `(L,eid)` in its local `exp_cache`; on a miss, `_fill_expert_slot` reads the record from that rank's SSD store (`rank{r}_experts.bin`, 17,694,720 B weights + compressed scales, O_DIRECT `preadv`/`pread`). In the ledger, one random 18 MB expert read costs ~3.8–4.7 ms at QD=1, so a cold expert on the critical path can dominate a step and erase speculative gains.

**Rank-based expert rerouting** avoids that disk read by exploiting what is already resident on the ranks:

1. **Rank-local cached-expert substitution (the common "rerouting to avoid SSD" form):**
   - when a selected expert `(L,e)` is cold/not in cache (or assigned to the local rank and missing), replace its slot in the per-token local expert list with an expert `(L,e')` that is **already present in the local rank's `exp_cache`** (or is otherwise resident on that rank);
   - keep the original gate weight `w` (or redistribute/renormalize weights across kept experts), and execute the cached expert's MXFP4 FFN instead of reading `e` from SSD;
   - candidate rules: highest-popularity resident expert not already selected, highest router score among resident experts, least-recently-used-resident, or an expert from the same layer owned by this rank; avoid duplicating experts within a token's top-6.
2. **Rank-aware cross-rank rerouting:**
   - if a cold expert is owned by the peer rank and a substitute is resident locally, reroute the contribution to a local cached expert (this also removes an EP exchange, but changes the expert set);
   - if exact duplicate copies exist on multiple ranks (non-strict replication/peer cache), routing to a warm copy is mathematically lossless if weights and reduction order are identical, but it costs RAM/replication and is distinct from substituting a different expert. The ledger rejected hot-expert replication for strict ownership models because it changed BF16 reduction order/Top-1 parity and increased misses; strict split containers (`_strict_owners=True`) forbid any spill or local substitute for a non-local expert.
3. **Top-k filtering variants:**
   - skip cold experts entirely (closest to existing `ALTAS_FAST_COLD_SKIP`, with optional weight renormalization and background warming);
   - replace top-k slots with cached substitutes while preserving `ne` (number of executed experts) to keep kernel/pointer-table shapes stable;
   - reduce `ne` on a rank for that layer when all remaining local experts are cold, accepting a changed FFN shape/exchange size (more invasive; may unbalance ranks and change collective assembly).

### 8.2 Why rank-based rerouting is lossy

The MoE layer computes:

```text
FFN_out = shared_expert_out + Σ_{i in top-k} w_i * Expert_i(x)
```

Replacing a cold expert `e` with a resident expert `e'` (even if `e'` has high global popularity and similar layer statistics) changes `Expert_i(x)` to `Expert_{e'}(x)` for that token while keeping or renormalizing `w_i`. The resulting FFN output differs from the exact model at that layer; because residuals accumulate over 40 layers, differences can amplify:

- **Greedy decoding:** the argmax can flip immediately or after several tokens; once the KV cache contains a divergent token, the entire continuation diverges. Expect measurable Top-1/task-quality degradation.
- **Sampled decoding:** the target distribution shifts; speculative verification with Leviathan rejection remains valid only for the **modified** target model, not the original checkpoint distribution. DSpark acceptance and `q_tok` statistics also change because target logits change.
- **Sampling weights:** renormalizing kept weights (the codebase's existing lossy skip path uses `sc = min(2.5, orig_sum / kept_sum)` in `_fast_filter_tok_experts`) preserves gate mass scale but cannot recover the missing expert's output direction or variance; without renormalization, the FFN magnitude drops. Both are approximations.
- **Cache/ownership feedback:** rerouting reduces reads but shifts executed-expert statistics, can skew popularity/reuse estimates, and may affect load balance across ranks; if only one rank reroutes differently, collective/TP assembly and speculative lockstep can break.
- **Existing ledger context:** the project's invariant is “no routing changes, no expert substitution” for lossless results. The ledger's lossy fast mode (`ALTAS_FAST_COLD_SKIP=1`) skipped cold experts and renormalized weights, with measured Top-1 teacher-forcing drops (e.g. `99.48% → 97.92% / 96.88% / 95.83%` depending on `MAX_W/MIN_HITS/BG` on its test set). Rank-based substitution is expected to be at least as lossy because it changes both weights and the executed expert function; it cannot be labeled lossless.

### 8.3 Where it would plug in (implementation map)

If implementing this as an opt-in lossy experiment (not present today):

- **Single-token decode (`DeepSeekV41.step`):** after unpacking `s_top_e`/`s_top_w` and before `_assign_experts`/`_fetch_experts_parallel`; inspect local `exp_cache` keys `(L,eid)` and replace cold entries; update `eids_list`/`weights_list`, keep `ne` consistent; ensure `_slot_ptrs`/`gr_moe[ne]` and BF16 allreduce ordering stay deterministic.
- **Verify path (`VerifyRunner`):** apply the same reroute policy before `_assign_distinct_balanced`/MoE pointer packing, including both `full_logits` and greedy head paths, and before `c_verify_moe_fast` (whose fast path assumes selected hot experts; cold/rerouted experts fall back to Python). Both ranks must compute the same substitution; exchanging a small per-layer reroute decision or deriving it deterministically from shared state is required.
- **Batched/medium/large (`BatchDecodeRunner`):** apply before `_step_tokens_medium`/`c_medium_moe_prep` and in `_step_batch_large`; beware per-slot token positions and exact-order reductions; keep `top_e/top_w` shapes and slot masks consistent.
- **Prefill (`PrefillRunner`):** rerouting during prefill is riskier because many tokens share experts and admission already targets reusable prompt experts; if applied, use counts/per-token mapping and expect quality drift on the prompt's KV cache.
- **DSpark drafter/verify:** DSpark has its own 128-expert top-3 routing (`DSparkDrafter`, `c_dspark_route_and_moe`); rerouting there changes draft proposals and acceptance; target rerouting changes target logits. Keep both ranks in lockstep and re-tune `pcum`/SpecPilot because acceptance statistics change.
- **Instrumentation:** existing `/health` has `fast_cold_skipped`, `fast_cold_bg_submits`, `expert_cache.misses/rereads`; add explicit `rerouted`, `rerouted_by_layer`, `ssd_reads_avoided` counters for any experiment, otherwise the speedup is unmeasurable.

### 8.4 Practical tuning principles (if intentionally using lossy rerouting)

- **Preserve high-weight experts:** only reroute/skip low-weight cold experts (e.g. gate weight below a threshold such as `ALTAS_FAST_COLD_MAX_W=2.0` in existing skip mode, or lower for quality-sensitive use); the existing `_fast_filter_tok_experts` guarantees at least `ALTAS_FAST_COLD_MIN_HITS` local experts and renormalizes with cap 2.5. For rank substitution, require resident candidates on the same layer/rank and avoid replacing an expert that is already warm.
- **Prefer substitution over skipping when `ne` stability matters:** replacing one cold expert with one cached expert keeps pointer/kernel counts and EP exchange shapes closer to normal; skipping changes `ne` and may reduce FFN magnitude.
- **Warm the cache in background:** `ALTAS_FAST_COLD_BG=1`, `ALTAS_FAST_COLD_BG_INFLIGHT=2` can fetch skipped/rerouted experts asynchronously so later tokens use the real expert; count background reads separately.
- **Keep both ranks deterministic:** derive reroutes from shared inputs/metadata or broadcast decisions; a local-only cache-state-dependent substitution on one rank can break lockstep and verification.
- **Measure quality explicitly:** run distinct-prompt greedy and sampled evaluations, Top-1 teacher-forcing correlation, task benchmarks, and divergence-length statistics; do not quote lossless throughput numbers alongside lossy rerouting. Expect the biggest speed win when SSD reads dominate (cold first tokens, small cache, mixed-domain batches) and smaller gains when cache hit is already high (~99.5% RAM-hot in the ledger).
- **Monitor cache/network side effects:** rerouting changes `expert_cache.misses/rereads`, per-rank load balance, and allreduce traffic; a local substitution can reduce one rank's disk read while unbalancing the other rank's compute/EP exchange. Re-check `/health` and batch scaling after enabling.
- **Keep exact path available:** gate behind an explicit opt-in flag (like `ALTAS_FAST_COLD_SKIP`), default off, and log a startup warning and per-request marker; do not enable in production when lossless outputs/speculative exactness are required.

### 8.5 Lossless alternatives to avoid confusion

Before accepting the quality cost of lossy rank rerouting, consider the lossless levers that target the same SSD bottleneck:

- calibrated ownership/preload and more cache headroom (ledger `ds41-pop-eu.f32` reduced misses 31.5% vs old map; `--preload-gb`/`--cache-gb` with safe `ALTAS_MIN_FREE_GB`);
- `unhit_decay` + Least-Stale eviction and the 2-hit ghost scratch filter to avoid thrashing;
- prefill admission ranking (`ALTAS_PREFILL_ADMIT`) to cache reusable prompt experts;
- hit-first split-launch MoE (overlaps cold reads with hit compute);
- deterministic Engram prefetch and `c_verify_moe_fast`/`c_medium_moe_*` host fast paths;
- for peer-resident exact copies only: exact peer/cache transfer (if memory model permits) is lossless, whereas replacing an expert with a different local expert is lossy.

---

## 9. Expert maps: population, ownership, preload, and predictor maps

> **Repository contents:** **no map data file is stored in this repository.** The tracked repository contains only the code that generates, reads, and validates maps (`tools/calibrate_pop.py`, `models/deepseek_v41/ssd_opt.py`, `models/deepseek_v41/model.py`, `tools/repack_*.py`, `tools/pack_single.py`, etc.). The actual map files (`ds41-pop*.f32`, `ds41-owners*.bin`, `ds41-predictor.bin`, Engram scale `.npz`, `model.altas`/`common.altas`/`experts_rank*.bin`, `config.json`, `tokenizer.json`, safetensors) are external weights/checkpoint/runtime artifacts stored in the weights directory or a runtime directory outside version control. They must be produced/copied for your deployment (and match the ownership/repack configuration).

Maps are central to SSD-avoidance performance in Altas because they decide **which experts live in RAM**, **which rank owns them**, and **which experts are prefetched**. They are not all interchangeable:

| Map / file | Role | Used by | Changes on-disk layout? |
|---|---|---|---|
| `ds41-pop.f32` (or another `ALTAS_OWNERS_MAP` / `ALTAS_PRELOAD_MAP` map) | Float32 routing counts/frequencies of shape `n_layers × n_routed` (40×384) | Ownership split, preload ranking, repack ordering | No (counts only; ownership result depends on ratios/hot_frac) |
| `ALTAS_OWNERS_MAP` | Map used to compute `hot_owner[L,eid]` | `ssd_opt.load_owners_asym`, `pack_single`, `split_container`/`repack_all` metadata | **Yes** — strict split containers store only owned experts per rank |
| `ALTAS_PRELOAD_MAP` / `ALTAS_POP` | Hydration/ranking map used at startup to select which owned experts to preload first | `DeepSeekV41._preload_hot_experts` | No (can change independently of ownership) |
| `ds41-owners-asym.bin` / `ds41-owners.bin` | Precomputed binary ownership table | Fallback in `load_owners_asym` if no population map | Yes, equivalent to ownership map |
| `ds41-predictor.bin` (`DS41PRD1`) | Per-layer next-token expert predictor weights/biases | `ExpertPredictor`; `ALTAS_PREFETCH_LENS` / `ALTAS_PRED_PROBE` | No (prediction hint only) |

### 9.1 Population maps (`ds41-pop*.f32`)

- **Generation:** `tools/calibrate_pop.py` runs full 40-layer prefill (`CMD_PREFILL_FULL`, `ced=False`) on a balanced multilingual corpus and counts actual routing selections per layer/expert into `model._pop_accum` (`n_layers × n_routed` float64), then writes float32 `--out` (default `ds41-pop.f32`) into `--weights`.
- **Corpus composition:** wiki files by region (`europe`, `africa`, `asia`), Aya multilingual human chat JSONL formatted with `format_chat`, and balanced code samples across languages (C/C++/Python/JS/TS/Java/Rust/Go/Shell/SQL/Web/config); roots include `ALTAS_CODE_ROOTS` additions.
- **Options affecting map content:** `--tokens-per-lang` (1536), `--aya-tokens` (32768), `--code-tokens` (20480), `--chunk-len` (512), `--regions`, `--langs`, `--resume-from N` (resume after saving every 10 chunks), `--out`.
- **Interpretation:** larger values mean an expert is selected more often (raw counts, not normalized probabilities). Consumers normalize per layer:
  - ownership: `p_norm = pop / max(row_sum, 1e-12)` flattens layer scales so global ranking equalizes marginal probability across layers;
  - preload: same per-layer normalization and descending stable sort across flattened `L*E`.
- **Domain sensitivity:** a map calibrated on one corpus is biased to that corpus. The ledger measured `ds41-pop-eu.f32` at 2471 misses vs 3607 for an older `ds41-pop-fr-en-multicode.f32` (−31.5%) on its trace; blends with code/global were worse on that trace. Recalibrate on representative traffic (e.g. mixed French + code) and validate with `/health` misses/rereads or `ALTAS_TRACE_DIR`.
- **Map mismatch caution:** `repack_experts.py` and `pack_single.py` embed the map name/ratios in metadata; runtime ownership must use the same `ALTAS_OWNERS_MAP` and ratios as the built store, otherwise strict split containers can miss experts or raise strict-owner errors.

### 9.2 Ownership maps (`hot_owner`, strict split)

`load_owners_asym` builds the `int8 [n_layers, n_routed]` ownership table:

1. Reads `ALTAS_OWNERS_MAP` file (default `ds41-pop.f32`) from the weights directory.
2. Reshapes to `(L,E)`, computes per-layer normalized `p_norm`.
3. Sorts all flattened normalized entries descending; the global top `ALTAS_HOT_FRAC` (`0.80` default) form the hidden hot tier, rest cold. This is **global across layers**, not per-layer, so layers with flatter distributions receive more hot slots.
4. For each layer, iterates experts in descending layer popularity and assigns owners by fractional accumulator:
   - hot tier: `acc_h += ALTAS_HOT_R0_RATIO` (default 0.50), if `acc_h >= 1.0` owner=0 and subtract 1, else owner=1;
   - cold tier: analogous with `ALTAS_COLD_R0_RATIO` (default 0.50; `repack_all.py --cold-r0-ratio` mentions production 0.65);
   - result is deterministic interleaved hot/cold split; override ratios for asymmetric NVMe/RAM capacity.
5. Fallback: binary owner maps `ds41-owners-asym.bin` / `ds41-owners.bin` with magic `DS41OWN1`, header `<II>` `(L,E)` then `L*E` uint8 0/1; else parity `((L+eid)&1)`.

Runtime ownership use:

- `hot_owner[L,eid]` initializes `_assign_experts`, `_maybe_prefetch_next`, DSpark/served delivery, and `_preload_hot_experts`.
- **Strict split containers** (`common.altas` + `experts_rank{r}.bin`) set `_strict_owners=True` when `experts.mode == "split"`: any expert missing from the local rank file causes an error rather than spill/read from peer. The layout is built by `tools/repack_all.py`/`tools/repack_experts.py` or `tools/split_container.py` using the same ownership calculation and `owners_map` metadata.
- **Unified container / non-strict repack**: `_assign_experts` balances unpinned experts up to `cap=ceil(n/2)=3` (and pinned extreme splits up to `cap_pin=4`) while preserving pinned owners when possible; this changes which rank computes an expert, not the expert identity/math (subject to deterministic reduction order). It is not the same as lossy substitution.

**Key distinction:** ownership map changes which rank's local SSD store contains an expert; if you change it, you must rebuild/split/repack the expert stores (`--owners-map`, `--hot-frac`, `--hot-r0-ratio`, `--cold-r0-ratio`), otherwise the runtime looks for experts that are missing on the rank. By contrast, the preload/hydration map (`ALTAS_PRELOAD_MAP`/`ALTAS_POP`) can be changed without rebuilding stores.

### 9.3 Preload/hydration map (`ALTAS_PRELOAD_MAP`, `ALTAS_POP`)

`_preload_hot_experts()` picks the population filename in this priority order:

```text
ALTAS_PRELOAD_MAP  (if set)
  else ALTAS_POP   (if set)
  else "ds41-pop.f32"
```

It resolves the file in `weights_dir`, normalizes per layer if size matches `L*E`, sorts descending by normalized value, and uses `preload_count` as the **per-rank** target *before* ownership filtering and free-memory capping. Only experts whose `hot_owner[L,eid] == rank` are preloaded by that rank; ad-hoc owner assignment uses `idx % world` when `hot_owner == -1`.

Free-memory cap:

```text
safe_n = max(0, (gpu.mem_free_bytes() - min_free_bytes - 1 GiB) // slot_size)
want = min(preload_count, max_cached_experts, safe_n)
```

Preload reads are sorted by file offset (repacked record offset when v2 store) in an 8-thread I/O pool, inserted into `exp_cache` in reverse popularity order (hottest at MRU), and frequency tiers seed `_exp_freq` (12 for top 40%, 4 for next 30%, 2 for next 15%, 1 for rest). `_unhit_queue` tracks preloaded experts not yet touched for O(1) `unhit_decay` eviction.

**Why separate preload and owner maps?** The source comment in `ssd_opt.py` notes ownership is independent of `ALTAS_POP` (the hydration/ranking map) so repacked per-rank expert stores remain valid when switching hydration/ranking maps; use `ALTAS_OWNERS_MAP` for ownership/stores and `ALTAS_PRELOAD_MAP`/`ALTAS_POP` to rank what to load into RAM under a different deployment workload.

### 9.4 Predictor map (`ds41-predictor.bin`, `ALTAS_PRED_PROBE`, `ALTAS_PREFETCH_LENS`)

- File format: magic `DS41PRD1`, header `<iii>` `(n_layers, dim, n_routed)`, per-layer `int32 has`; when nonzero, a BF16 matrix `(n_routed, dim)` uint16 and f32 bias `(n_routed)`.
- `ExpertPredictor` loads it to GPU; `predict(target_layer, x_gpu, topk=8)` launches `k_bf16_gemv` over the layer matrix (~17 µs quoted in code docs) and returns top-k CPU expert IDs.
- Prefetch uses it in `_maybe_prefetch_next(L)`: only when `_cold_streak > 0`, predictor loaded, `<4` prefetch futures; predicts top-8 for L+1 and prefetches at most 2 own-rank missing experts asynchronously. The ledger rejected naive router-lens/SP-MoE cold prefetch at ~99.5% RAM hit rate (83–86% wasted reads, 0% cold precision for SP-MoE); use only when `/health` shows cold reads dominate and per-layer prediction accuracy is validated.
- `ALTAS_PRED_PROBE=1` (measurement only, off by default) logs router-lens vs gate-in accuracy in `VerifyRunner`; `ALTAS_PREFETCH_LENS=1` enables n+1 prefetch in verify with `ALTAS_PF_TOPK/MAX/INFLIGHT/MIN_LAYER/MAX_LAYER/SKIP_LAYERS/MIN_VOTES/ALLOW_EVICT` knobs.

### 9.5 Rank-based rerouting and maps

For the lossy rerouting strategy in §8, maps provide the rank/cache candidates but do not make the rerouting lossless:

- `hot_owner[L,eid]` tells which rank owns an expert in strict mode; `exp_cache` keys `(L,eid)` tell which experts are actually resident in each rank's RAM.
- A rank-aware reroute would replace a cold selected expert with a **different** resident expert in the same layer/rank (chosen using map popularity, router score, or LRU state); the population map can rank candidate substitutes, but substituting different weights is still lossy. If exact copies existed on another rank, routing to that warm copy would be exact (not substitution) — but strict split/ownership avoids duplication and the ledger rejected replication due reduction-order parity and miss regressions.
- Ownership/hot/cold ratios remain lossless planning decisions; do not conflate `ALTAS_HOT_FRAC`/ownership tuning (lossless placement) with expert substitution/rerouting (lossy execution).

### 9.6 Map-related tools and workflow

- `python tools/calibrate_pop.py --weights <dir> --corpus <corpus> --out ds41-pop-new.f32 ...` → writes map into weights dir (requires full-prefill hybrid setup; can run 1 or 2 machines).
- Rebuild ownership-dependent artifacts when changing ownership map/ratios:
  `python tools/repack_all.py --weights <dir> --out <out> --owners-map <map> --hot-frac ... --hot-r0-ratio ... --cold-r0-ratio ... --ranks 0,1`
  or `tools/pack_single.py` + `tools/split_container.py` with same options.
- Validate map/stores: `tools/verify_packed.py --weights <orig> --container <model.altas>` and `tools/repack_all.py` built-in verify; runtime `/health` `expert_cache` hits/misses/rereads; `tests/test_dist.py` for transport baseline.
- Common pitfall: changing `ALTAS_PRELOAD_MAP` at runtime without matching `ALTAS_OWNERS_MAP` can trigger strict-owner errors in split containers (because the preload ranking may point to experts not owned by that rank; `_preload_hot_experts` skips non-owned experts, but ownership itself comes from `ALTAS_OWNERS_MAP`). Keep ownership and repacked stores aligned; keep preload map as the rank-independent hydration/ranking input.
