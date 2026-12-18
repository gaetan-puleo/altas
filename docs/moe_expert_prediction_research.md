# MoE Expert Prediction, Prefetching, and Caching for Altas

**Date:** 17 December 2026
**Context:** Altas, 2 × Strix Halo deployment (leader + peer) of `DeepSeek-V4.1-Flash-1214`, CED/CSA2/Engram/DSpark architecture.
**Primary constraint:** all optimizations must remain **lossless** (no approximate quantization, no routing changes, no expert substitution, DSpark verified exactly at `temperature=1.0`, `top_p=1.0`).

---

## 1. Executive Summary

1. **Predicting the next layer (`n+1`) is realistic and inexpensive.**
   - The *router lens* (applying the native router of layer `L+1` to the hidden state of layer `L`) is the simplest training-free method.
   - Literature: ~83% of next-layer experts recovered without training (77–89% on 6 additional models, arXiv:2612.13265).
   - Live measurement on DeepSeek-V4.1-Flash (Altas, DSpark decoding): **r@6 = 0.724** (4.34 of 6 experts), predicted top-1 in real top-6 **72.1%** of the time, top-1 exact 59.0%.
   - Accuracy strongly depends on the layer: weak early and around L15–L16 (~0.40–0.51), strong in depth (~0.86–0.90 for L29–L35, 0.78 in L39) → **per-layer targeted prefetching** is mandatory.
2. **Beyond `n+1`, do not predict the exact step too far ahead.**
   - Predictability ceiling: median ~0.90 at 1 token, ~0.18 at 64 tokens; routing memory 6.9–15.5 steps.
   - Predicting an expert *within a 16–64-token window* remains very reliable (ceiling 0.89–0.96) and matches the need of a cache/eviction exactly.
3. **The largest remaining gain on Altas is probably eviction/admission, not deep prefetch.**
   - On our trace, the `ds41-pop-eu.f32` map yields 2471 offline misses vs 3607 for the old `ds41-pop-fr-en-multicode.f32` map (−31.5%), and the eu cache was validated live.
   - In long conversation (12 turns, 256 tokens/turn), the full cache reintroduces **47–79 rereads/turn** and 4–12 `pf_rereads/turn`.
   - Paper arXiv:2611.15842 shows that **farthest-future** eviction (without changing routing) makes **2.1× fewer copies than LRU**, at identical quality, and that **16 tokens of lookahead recover 96%** of this reduction (past-only counters only 27%).
4. **Compute windows are short compared to SSD reads.**
   - Altas expert: 17.93 MB (MXFP4), local SSD bandwidth ~2.2 GB/s → ~8 ms/expert.
   - SSD-LLaMA (arXiv:2609.18110) confirms that in general only a small fraction (~5% for GLM5.2) of SSD transfer time can be hidden behind compute: **reducing reads** (prefetching, admission, eviction) is more profitable than deep prefetch.
5. **DSpark is a lever specific to Altas.**
   - The DSpark drafter provides 5 parallel draft positions + a per-position **confidence head** (arXiv:2607.05147).
   - Lossless avenues: use confidence/prefix survival to choose verification length `K` (SpecPilot) and the prefetch budget, and use draft hidden states to predict target experts of the verification block (SP-MoE style), without modifying exact verification.
6. **2-Machine / Thunderbolt / NVMe Systems.**
   - Our TCP transport over `thunderbolt0` (33–90 µs for 20–60 KB, ~2.1 GB/s for large transfers) is much better than the Thunderbolt pitfalls documented on macOS by MiniMesh (arXiv:2612.03838).
   - MiniMesh, however, warns about the **prefill → decode routing shift** (prefill Top-16 covers only ~28.6% of per-prompt decode dispatches in their measurement) and about **GPU idle periods** (DVFS); our prefill admission must remain selective and validated on real traces.
   - System avenues: peer-to-peer cache (Harvest arXiv:2602.00328, DWDP arXiv:2604.01621), NVMe pipelines (SSD-LLaMA arXiv:2609.18110, Dual-Blade arXiv:2604.26557), flat KV layout on SSD (arXiv:2610.38355).
7. **Directly useful DeepSeek-V4/V4.1 papers:**
   - arXiv:2606.19348 (DeepSeek-V4);
   - arXiv:2609.19969 (**DeepSeek-V4.1-Flash**, our model: CED 20+20 layers, CSA2, FP4 KV 890 B/token, SWA Bounded Replay, Engram 196 B at layers 1 and 14, DSpark 3 blocks);
   - arXiv:2601.07372 (Engram);
   - arXiv:2607.05147 (DSpark).
8. **Evaluation methodology:** use an **event-atomic** replay (arXiv:2608.07911 shows that sequential replay inflates recency policies by 27–29% and can invert rankings), distinct conversations (no replayed prompt), `temperature=1.0`, `top_p=1.0`, and track reads/misses/rereads/tok/s.

---

## 2. Current State of Altas and Constraints

### 2.1 Hardware and Model

- **2 machines**: `leader` + `peer`.
- Link: `thunderbolt0`; only `thunderbolt0` is UP; `thunderbolt1` is DOWN.
- Active transport: **TCP** (`--transport tcp`); 20–60 KB exchanged in ~33–90 µs; large transfers ~2.1 GB/s (vs ~0.3 ms for the USB4 relay).
- Physical RAM = hard cache limit: GTT ~123 GB / 133.14 GB when cache ~6016; `MemAvailable` ~5–6 GB without SP weights, ~1.4 GB with SP weights cached; `ALTAS_MIN_FREE_GB=5.5`.
- Model: **DeepSeek-V4.1-Flash-1214**, 40 layers, hidden 5120, **384 routed experts**, top-6 + 1 shared expert, `moe_inter=2304`, `scoring_func=sqrtsoftplus`, `topk_method=noaux_tc`, `routed_scaling_factor=1.5`, `norm_topk_prob=true`.
- Experts: ~15,360 total; ~17.93 MB/expert (MXFP4); max cache ~6016 experts/rank (`--cache-gb 106`); preload 5482 experts/rank (`--preload-gb 96`).
- Strict split: `common.altas` (~216.4 GB) + `experts_rank0.bin` (~144.75 GB, 8113 records) / `experts_rank1.bin` (~129.3 GB, 7247 records), `_strict_owners=True`.
- Engram: centralized access on rank 0 in 2-machine mode, rows transferred to the peer (bit-exact); row cache disabled by default (`ALTAS_ENGRAM_ROW_CACHE=0`, opt-in).
- DSpark enabled (`--dspark --max-batch 4`).

### 2.2 Active Service Configuration

`llama-swap.yaml` (service `deepseek-v4.1-flash-1214:off`):

```yaml
env ALTAS_PRELOAD_MAP=ds41-pop-eu.f32 ALTAS_PREFILL_ADMIT=512 \
    ALTAS_COLD_R0_RATIO=0.65 ALTAS_MIN_FREE_GB=5.5
--host 127.0.0.1 --port ${PORT}
--two-machines --peer <peer-ip> --transport tcp
--dspark --max-batch 4 --cache-gb 106 --preload-gb 96
--weights /path/to/models/DeepSeek-V4.1-Flash-1214-split/run
```

- `ALTAS_TRACE_DIR` removed after collection; `ALTAS_PRED_PROBE` removed after the router-lens probe.
- Last verified healthy state: `/health` `status=ok`, DSpark active, `rereads=0`, cache 5627/6053 after a small request.
- OpenAI-compatible URL: `http://<leader-ip>:8080/v1`.

### 2.3 Testing Constraints

- **No benchmarking on repeated prompts** (the user explicitly requested this twice).
- **No greedy optimization**: use `temperature=1.0`, `top_p=1.0`.
- **Distinct multi-turn** conversations; do not replay the same prompt.
- Lossless: no lossy quantization, no modified routing, no expert substitution, exact DSpark verification.
- Preloaded weights and prediction parameters must be **settings** (env/CLI), not machine constants.

---

## 3. Work and Measurements Already Performed on Altas

### 3.1 Key Commits

| Commit | Content |
|---|---|
| `0e577d9` | Engram rank-0 shared row fetch, batched/deduplicated lookups, 64 workers, `ALTAS_PRELOAD_MAP`, `/health` stats |
| `5094d4f` | Batched continuation prefill on cached prefix (`CMD_PREFILL_CONT`, `continue_native_prefill()`, N≤64, `ALTAS_PREFILL_CONT_MAX`), real SpecPilot timings, `/health` stats |
| `a61a461` | Predictive expert admission at prefill, sampled LFU-LRU eviction, read/reuse counters, `gpu_wait/net` timers |
| `844198e` | Env-gated expert access trace (`ALTAS_TRACE_DIR`), off by default |
| `49a2c58` | `n+1` prediction probe (router lens vs gate-in) in `VerifyRunner`, gated by `ALTAS_PRED_PROBE`, off by default |

### 3.2 Expert Access Trace and Offline Simulations

Files: `/tmp/trace_local/rank0.jsonl` and `rank1.jsonl` (collected with `ALTAS_TRACE_DIR=/tmp/trace`, ~20,500 events per node, 40 layers, 384 experts, top-6). Scripts: `/tmp/sim_cache.py`, `/tmp/sim2.py`, `/tmp/sim3.py`, `/tmp/test_maps.py`, `/tmp/test_maps2.py`.

#### 3.2.1 Comparison of Preload Maps

Offline simulation, capacity 6016, preload 5482, current eviction policy (total expert misses on the trace):

| Preload Map | Total Misses |
|---|---:|
| `ds41-pop-fr-en-multicode.f32` (old) | 3607 |
| `ds41-pop-fr-en-code.f32` | 3456 |
| `ds41-pop.f32` (global) | 2989 |
| **`ds41-pop-eu.f32`** | **2471** |

- Gain: **−31.5%** expert reads with `ds41-pop-eu.f32`.
- Blends (`eu` + code or `eu` + global) are worse than pure `eu` on this trace (e.g., `eu+0.1 code` = 2755, `eu+0.1 global` = 2520).
- The traces are French + one software development prompt: synthetic bias; to be recalibrated on real OpenCode traffic (FR + code).

#### 3.2.2 Eviction / Admission Policies Tested Offline

- Belady (future oracle) on tested configuration: rank0 1565, rank1 1109 misses.
- Current LRU / LFU-LRU: rank0 2191, rank1 1416 (depending on the tested preload configuration; values are not directly comparable to the `eu` map, which changes the initial set).
- Policies tested and rejected: bypass/ghost admission, 2-hit, etc. (worse).
- Observable LFU: ~2185, nearly identical to sampled LFU-LRU.
- Future-preload oracle: rank0 329, rank1 0 (shows large potential for future prediction).

#### 3.2.3 Prefill Admission

On the trace with long prompt (SP prefill):
- rank0: 276 cold experts admitted, **108 reused later (39%)**;
- rank1: 159 admitted, **55 reused (35%)**;
- reuse rate by number of prompt tokens: 31% for `count=1` → **74% for `count≥5`**.
→ Justifies `ALTAS_PREFILL_ADMIT=512` and token-count ranking, but also suggests testing window/prediction-guided admission.

#### 3.2.4 Expert→Expert Table Prediction (ST-MoE Test on Our Trace)

Our trace contains only the experts owned by each rank; temporal 70/30 split on decoding groups (437 rank0 groups, 464 rank1):

| Method | Recall rank0 | Recall rank1 |
|---|---:|---:|
| Static popularity top-6 | 33.5% | 33.8% |
| CCT only (budget ~1×) | 36.2% | 36.3% |
| CCT + history table (budget ~1×) | 38.9% | 40.0% |
| CCT + history, permissive threshold | 57.9% (1.78× over-prediction) | 58.8% (1.81×) |
| Same-layer temporal recurrence (previous step, full set) | 40.7% | 40.6% |

- The **same-ID** overlap between adjacent layers is ~2.5% (close to chance): tables must learn co-activations `e → f`, not just reuse the ID.
- Conclusion: expert tables alone remain far from a hidden-state/router predictor; router lens is preferable.

### 3.3 Live Validations

#### 3.3.1 Short Conversations with `ds41-pop-eu.f32` (6 distinct turns, 96 tok/turn, temp=1.0 / top_p=1.0)

| Conversation | Turn | Prefix cache | Prefill | Decoding | Reads | Misses | Rereads |
|---|---:|---:|---:|---:|---:|---:|---:|
| Music | 1 | 0 | 2.19 s | 13.7 tok/s | 10.50 GB | 261 | 0 |
| Music | 2 | 142/162 | 1.15 s | 16.2 tok/s | 5.92 GB | 133 | 0 |
| Music | 3 | 258/277 | **0.52 s** | 18.4 tok/s | 3.38 GB | 83 | 0 |
| Cybersecurity | 1 | 0 | 1.04 s | 16.9 tok/s | 5.94 GB | 165 | 0 |
| Cybersecurity | 2 | 138/157 | **0.48 s** | 19.5 tok/s | 3.07 GB | 80 | 0 |
| Cybersecurity | 3 | 253/279 | 0.60 s | 21.2 tok/s | 3.32 GB | 86 | 0 |

- `rereads=0`, `pf_rereads=0` on all turns.
- Suffix prefill ~0.48–0.60 s; up to 21 tok/s at the end of the conversation.

#### 3.3.2 Long Conversation (12 distinct turns, 256 tokens/turn, temp=1.0 / top_p=1.0)

| Turn | ptok | ctok | cached | prefill | tok/s | reads | misses | rereads | pf_keys | pf_rereads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 273 | 256 | 0 | 2914 ms | 19.22 | 12.66 GB | 348 | 126 | 173 | 74 |
| 2 | 560 | 256 | 529 | 466 ms | 20.05 | 4.59 GB | 130 | 53 | 0 | 7 |
| 3 | 842 | 256 | 816 | 418 ms | 20.60 | 4.59 GB | 118 | 60 | 0 | 4 |
| 4 | 1120 | 256 | 841 | 2076 ms | 20.64 | 4.34 GB | 126 | 47 | 0 | 5 |
| 5 | 1404 | 256 | 1119 | 2196 ms | 20.05 | 4.55 GB | 139 | 77 | 0 | 12 |
| 6 | 1690 | 256 | 1660 | 473 ms | 17.69 | 5.75 GB | 150 | 75 | 0 | 7 |
| 7 | 1977 | 256 | 1689 | 2228 ms | 19.31 | 6.07 GB | 165 | 79 | 0 | 11 |
| 8 | 2260 | 256 | 2233 | 484 ms | 20.19 | 3.99 GB | 110 | 62 | 0 | 10 |
| 9 | 2541 | 256 | 2516 | 390 ms | 20.62 | 3.91 GB | 110 | 55 | 0 | 8 |
| 10 | 2828 | 256 | 2797 | 425 ms | 20.38 | 4.17 GB | 126 | 74 | 0 | 12 |
| 11 | 3109 | 256 | 3084 | 394 ms | 20.01 | 3.30 GB | 93 | 49 | 0 | 8 |
| 12 | 3395 | 256 | 3365 | 466 ms | 19.82 | 3.83 GB | 114 | 67 | 0 | 9 |

- Stable throughput ~19–21 tok/s; suffix prefill often ~0.4–0.5 s (but a few turns at 2.1–2.3 s, probably related to capacity/KV overflow or full evaluation).
- **The full cache introduces 47–79 rereads/turn** and 4–12 `pf_rereads/turn`: this is the main motivation for future-aware eviction and/or a policy protecting experts of the current pass.
- After this campaign, cumulative `/health`: hits 676778, misses 4204, size 6016/max 6053, unique_reads 3294, **rereads 910**, pf_keys 420, pf_rereads 172, pf_hits 4631.

### 3.4 `n+1` Router-Lens Probe (commit `49a2c58`)

Implementation: in `models/deepseek_v41/verify.py`, class `VerifyRunner`, enabled by `ALTAS_PRED_PROBE=1` (off by default). At each layer `L`, after computing the real routing of layer `L`:

1. **Router lens**: `RMSNorm_{ffn_norm, L+1}(x_L)` → `W_gate_{L+1}` → native `sqrt(softplus) + bias` scoring via `k_router_top6_batch` (all on `x = pre-FFN residual` of layer `L`).
2. **Gate-in (FATE)**: `xn_L` (normalized input of the current router) passed directly into `W_gate_{L+1}` → `k_router_top6_batch`.

No effect on routing/outputs: the probe only reads tensors and compares predictions to the real top-6 of the next layer.

**Live campaign**: distinct French botany conversation (2 requests, 32 + 77 tokens generated, temp=1.0, top_p=1.0), **40 verify calls**, **4,641 token-layer pairs**:

| Variant | r@1 | r@2 | r@4 | r@6 | top1 exact | top1 in top6 | top6 set identical |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Router lens** | 0.120 | 0.242 | 0.482 | **0.724** | 0.590 | 0.721 | 0.140 |
| Gate-in | 0.120 | 0.242 | 0.482 | 0.723 | 0.588 | 0.721 | 0.139 |

- Recall@6 = 0.724 means the predicted top-6 contains on average **4.34 of the 6 real experts**.
- r@1 = 0.120 = predicted top-1 in real top-6 72% of the time (divided by 6).
- Simple gate-in does almost as well (0.1 point gap): normalization by the target `ffn_norm` brings only a marginal gain on this model.

**Per-layer accuracy (r@6, router lens / gate-in)**:

| Layer | r@6 lens/gate | Layer | r@6 lens/gate | Layer | r@6 lens/gate |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.40/0.41 | 14 | 0.59/0.58 | 27 | 0.79/0.79 |
| 2 | 0.48/0.48 | 15 | 0.43/0.43 | 28 | 0.76/0.76 |
| 3 | 0.58/0.58 | 16 | 0.51/0.50 | 29 | 0.86/0.86 |
| 4 | 0.67/0.67 | 17 | 0.77/0.76 | 30 | 0.88/0.88 |
| 5 | 0.68/0.68 | 18 | 0.80/0.80 | 31 | 0.88/0.88 |
| 6 | 0.56/0.56 | 19 | 0.61/0.61 | 32 | 0.87/0.86 |
| 7 | 0.66/0.65 | 20 | 0.73/0.73 | 33 | 0.87/0.87 |
| 8 | 0.66/0.66 | 21 | 0.78/0.78 | 34 | 0.90/0.90 |
| 9 | 0.74/0.73 | 22 | 0.84/0.84 | 35 | 0.87/0.87 |
| 10 | 0.71/0.71 | 23 | 0.76/0.76 | 36 | 0.80/0.80 |
| 11 | 0.77/0.77 | 24 | 0.69/0.69 | 37 | 0.81/0.81 |
| 12 | 0.75/0.75 | 25 | 0.68/0.68 | 38 | 0.86/0.86 |
| 13 | 0.75/0.74 | 26 | 0.72/0.72 | 39 | 0.78/0.78 |

- Profile consistent with the literature: early layers harder, dip around L15–L16, deep layers highly predictable.
- The service was then restored with `ALTAS_PRED_PROBE` removed, restarted cleanly, `/health` OK (`rereads=0`).
- The probe code remains in the repo (off by default) to collect other regimes (prefill, multi-slot, etc. — currently only the `VerifyRunner` path is instrumented).

### 3.5 Live Test Campaign and Validated Optimizations (17 Dec. 2026)

#### 3.5.1 Measured Hardware Ceiling (2 × Strix Halo, lossless)
- Dense weights per rank (40 layers): `3.961 GB` + BF16 LM head: `0.662 GB` = **`4.623 GB` shared**; 1 routed MXFP4 expert = `18.80 MB`.
- DRAM floor (`÷ 242 GB/s` measured on the project halo machine): `K=1` = `6.879 GB` → `28.4 ms` (35.2 tok/s max); `K=4` (~15 exp/L) = `10.26 GB` → `42.4 ms` (realistic warm ceiling ~50–60 tok/s); `K=6` (~19 exp/L) = `11.84 GB` → `48.9 ms` (~60–70 tok/s).
- Random 18 MB `O_DIRECT` NVMe measured on this cluster: `leader` (`YMTC PC41Q-2TB-B`) = **`3.76 ms` (`4.71 GB/s`)** at QD=1 (QD=2/4/8 slower: `4.09–4.33 ms`); `peer` (`KINGSTON OM8TAP42048K1-A00`) = **`4.66 ms` (`3.79 GB/s`)** at QD=1 (QD=2/4/8: `5.10–5.27 ms`). Combined NVMe total = `8.50 GB/s`.

#### 3.5.2 Refuting Tests on Cold Prediction (Base-Rate Paradox at 99.5% RAM Hit)
Live measurements (`ALTAS_PRED_PROBE=1`, `temp=1.0`, `top_p=1.0`) on **cold experts owned by the rank only (`not in exp_cache`)**:

| Tested Method | Cold precision | Cold recall | Verdict |
|---|---:|---:|---|
| Router-lens `d=1` (`c@1` / `c@6`) | 17% / 14% | 8% / 37% | **Rejected by default** (83–86% wasted NVMe reads, overlap ≤1.1 ms) |
| Router-lens `d=1` votes ≥2 (`cv2`) | 45% (`9/20`) | 5% | Insufficient (too little coverage) |
| Router-lens `d=2 / 3 / 4` (`c@1`) | 8% / 7% / 3% | 6% / 5% / 3% | **Rejected** (92–97% wasted reads) |
| FATE confidence threshold `w >= 0.30` on `L28+` | **100%** (`3/3`) | 6% (1.3% overall) | Precise but coverage too low to pay for the GPU overhead |
| SP-MoE (`dspark.x → gate_w[35..39]`) | **0%** (`1/1141`) | 0–14% | **Rejected** (DSpark hidden state not zero-shot aligned with target gates) |

#### 3.5.3 Validated and Deployed Lossless Optimizations
1. **Transport `--transport usb4`** (2 `tbrelay` rails active): `K=2 BOTH_WARM net` **`14.3 → 8.5 ms`** (`−5.8 ms/step`), `K=4 ANY_COLD` `−17.1 ms`.
2. **Deterministic Engram prefetch** (`model.py` + `verify.py`, layers 1 & 14 launched before layer 0, bit-exact): `engram` **`4.7–9.1 ms → 1.8–3.6 ms`** (`−55%`).
3. **K-token batched indexer + `comp_len <= 512` fast-path** (`verify.py`, 1 `g.finish()`/indexer layer instead of `K`): `comp_idx` at `pos > 512` **`4.5–9.4 ms → 2.4–4.0 ms`** (`−55%`).
4. **Hit-First Split-Launch MoE** (`model.py` + `verify.py`, 100% bit-exact): immediately launches hit experts on GPU while the NVMe read of misses of the same layer is in progress (0 mispredictions).
5. **`O(1)` eviction `unhit_decay` + Least-Stale + `--preload-gb 104` + fair prefill admission across 40 layers** (`model.py`): first evicts in `O(1)` preloaded experts never touched, from least popular to most popular, then exponential-decay LFU with current/previous-pass protection.
6. **Monotonic `SpecPilot` protected from rank-1 misses + GPU binary search `_gpu_pack_topk_rows`** (`dspark.py`, `model.py`, `batch.py`): `K=1` fallbacks **`29% → 3–8%`**, CPU top-k fallbacks **`20% → 1.5%`**.
7. **Fix `parse_tool_calls` `.strip()`** (`chat.py`): avoids breaking the `RadixPrefixCache` on responses without tool calls.

#### 3.5.4 Benchmark 12 turns × 256 tokens (`temp=1.0, top_p=1.0`, distinct conversations)

| Metric | bio control (`tcp`, `lfu_lru`, `preload=96`) | **Optimized weather stack (`usb4`, `unhit_decay`, `preload=104`, all active)** | Delta |
|---|---:|---:|---:|
| **Global decode tok/s** | 18.54 (avg 18.61) | **20.78** (avg **20.94**, peaks **23.02**) | **+12.1%** |
| **Total prefill (12 turns)** | 14.50 s | **10.58 s** | **−27.0%** |
| **Total time (prefill+decode)** | 180.2 s (17.05 overall) | **158.4 s (19.39 overall)** | **+13.7%** |
| **Rank 0 misses** | 2,125 | **1,788** | **−15.9%** |
| **Expert rereads (12 turns)** | 33 | **9** (0 from T1 to T10) | **−72.7%** |
| **Cumulative NVMe reads** | 74.60 GB | **71.21 GB** | **−3.39 GB** |
| **`MemAvailable` end of run** | 5.6 / 7.0 GB | **5.3 / 5.7 GB** (0 swap growth) | Stable |

#### 3.5.5 Opt-in Fast Mode (lossy, disabled by default — explicit flags)
Strictly behind environment variables (all at `0` / `1.0` by default, zero impact on the exact path):
- `ALTAS_FAST_COLD_SKIP=1` (+ `ALTAS_FAST_COLD_MAX_W=2.0`, `ALTAS_FAST_COLD_MIN_HITS=0`, `ALTAS_FAST_COLD_RENORM=1`, `ALTAS_FAST_COLD_BG=1`): skips cold out-of-RAM experts during decode with local weight renormalization and asynchronous background warm-up (`BG=1`).
- `ALTAS_FAST_SPEC_BOOST` (default `1.0` = exact Leviathan) + `ALTAS_DSPARK_PCUM` (default `0.12`): optional speculative acceptance boost restricted to plausible tokens of the target model (`p_d >= 0.05` and `p_d >= 0.25 * p_max`).

Live measurements (6 turns × 256 tokens, `temp=1.0, top_p=1.0`, distinct conversations):

| Profile | Flags | Global decode | Turn 1 (cold) | NVMe reads (6 turns) | Observed quality |
|---|---|---:|---:|---:|---|
| **Lossless exact (default)** | *(none)* | `20.78 tok/s` | `17.09 tok/s` | ~46 GB | 100% bit-exact |
| **Fast A (cold-skip + BG, DSpark exact)** | `ALTAS_FAST_COLD_SKIP=1 MIN_HITS=0 BG=1` | **`24.90 tok/s`** | **`26.27 tok/s` (+54%)** | `47.7 GB` (0 decode stall) | Clean technical French (289 skips T1 → 108 T6, BG warms the cache) |
| **Fast B (0 read decode + boost 1.8)** | `... BG=0 SPEC_BOOST=1.8 PCUM=0.05` | **`28.57 tok/s`** (peaks `31.99`) | **`30.09 tok/s` (+76%)** | **`16.7 GB` (−64%)** | Typos observed without the `p_d >= 0.25*p_max` guard (guard added afterward) |

#### 3.5.6 Top-1 Teacher-Forcing (lossy vs exact, 192 cold positions, `T=0.0` direct `:10001`)
3 distinct prompts (FR prose, Python Dijkstra code, relativistic physics), 64 tokens each, cold restart between modes:

| Mode | Top-1 Teacher-Forcing | FR prose | Python code | Math/Phys | Identical free prefix | Skips / BG warm |
|---|---:|---:|---:|---:|---:|---:|
| **EXACT (`step` vs `verify` reference)** | **99.48%** (`191/192`) | 100.0% | 100.0% | 98.4% | `64 / 64 / 64` | `0 / 0` |
| **FAST_A_SAFE** (`MAX_W=0.30 MIN_HITS=1 BG=1`) | **97.92%** (`188/192`, `−1.56 pt`) | 98.4% | 98.4% | 96.9% | `47 / 53 / 10` | `601 / 566` |
| **FAST_A** (`MIN_HITS=0 BG=1`) | **96.88%** (`186/192`, `−2.60 pt`) | 100.0% | 96.9% | 93.8% | `47 / 48 / 10` | `1,047 / 704` |
| **FAST_B_NOBG** (`MIN_HITS=0 BG=0`) | **95.83%** (`184/192`, `−3.65 pt`) | 93.8% | 96.9% | 96.9% | `1 / 15 / 15` | `8,162 / 0` |

#### 3.5.7 Latest Lossless Pass (`gr_attn_full`, `dspark k_cap`, `cache=108/preload=106`, `pcum=0.08`)
- **Fused PM4 attention (`gr_attn_full` in `verify.py` via `k_rope_multi`)**: CPU `attn` **`2.5 ms → 0.60 ms`** (`−1.9 ms/step`, 100% bit-exact: `191/192` Top-1, `64/64` identical prefix). `BOTH_WARM wall`: `K=2` **`68.6 → 58.2 ms`**, `K=3` **`78.7 → 65.9 ms`**, `K=4` **`81.7 → 77.0 ms`**.
- **A/B test `ALTAS_STRIPE_MIN`** (`8192` 2-rail vs `65536` 1-rail): 2 rails slightly better (`29.53` vs `28.98 tok/s` greedy) → default `8192` kept.
- **DSpark `k_cap`** reduced from `256 → max(64, top_k)` (4× fewer USB4 bytes per draft position).
- **`--cache-gb 108 --preload-gb 106` + `ALTAS_MIN_FREE_GB=3.5` tested then reverted to `--cache-gb 106 --preload-gb 104` + `ALTAS_MIN_FREE_GB=5.5`**: `108/3.5` left only ~900 MB of `free` RAM under buffered Engram reads (triggering `kswapd` stalls of 20–60 ms on `t_draft`); at `106/104` + `MIN_FREE=5.5` (`6,016` experts/rank, `MemAvailable` `5.7 / 6.0 GB`), `t_draft` remains stable at `~7.9 ms`, `t_ver[2] = 72.7 ms`, `rereads = 0`.
- **`ALTAS_DSPARK_PCUM=0.08`** kept (lets `SpecPilot` evaluate `K=3..6` more freely while remaining 100% lossless).

#### 3.5.8 DSpark Optimization (`dspark.py`, `batch.py`, `verify.py`, `model.py` — 100% lossless)
- PM4 attention fused into 1 `gr_attn` graph across the 3 DSpark layers (`k_rope_multi` + `k_copy_slot_batch` replacing 30 Python launches), precomputed `_noise_h0` and cached `self.idxs` (`init`: `0.54 → 0.09 ms`).
- Fusion of `k_head_i4_t5` + `k_mk_i4_add(0)` into a single GPU submission (keeps `logits[0]` in the 32 MB MALL cache) + `delta_q=6.5` + batched `x_conf_dots` (`head+mk`: `3.11 → 2.25 ms`).
- Asynchronous `feed_main_k(..., sync=False)` overlapped by contiguous `vf.commit()` (`feed`: `0.73 → 0.27 ms`, `commit_rew`: `0.19 → 0.14 ms`) + `m.gpu.finish()` before CPU copy in `DS41KVSlot.copy_from_active()`.
- Total DSpark (`draft + feed + commit`): **`10.38 ms → 8.50 ms`** (`−1.88 ms/step`, `−18.1%`), **100% bit-exact** (`191/192` Top-1, `64/64` identical prefix FR prose & Python code).

#### 3.5.9 DSpark v2 & Multi-Expert VerifyRunner (`head_asm.py`, `dspark.py`, `verify.py`, `batch.py`, `model.py` — 100% lossless, commits `58445ad`..`907ab5e`)
- **`k_head_i4_t5` saturated (`head_asm.py`)**: `noarith` diagnostic (`747 µs`, `222 GB/s`) proving that `k_head_i4_t5` (`1074 µs`, `154 GB/s`) was bound by the 200 L0 `gload(128)` of `xv` and 896 VALU/step → rewrite with `v_dot2_f32_f16` + 1 KB LDS LUT `f16x2` + 2.5 KB LDS staging shared across the 4 waves + weight double-buffering (`95 VGPRs` ≤ 96) → **`1074 µs → 765 µs`** (`216.7 GB/s`, within **2.4%** of the `loads-only` bound).
- **`k_top_filter_batch` & `k_argmax_batch` vectorized `4× gload(128)` (`head_asm.py`)**: `112 µs → 30–50 µs` and `91 µs → 49 µs` (100% bit-exact, accelerates both DSpark and `verify_sample_speculative`).
- **PM4 graphs `feed_main_k(K=1..6)` + `exchange_raw` `f32/i32` (`k_cap=64`, `512 B` vs `4096 B` `exchange_bytes`) + early `SpecPilot` cutoff in lockstep inside `draft()`**: `0.0%` wasted drafts (`321/321`), `mk` `1.10 → 0.54 ms`, `feed` `0.27 → 0.10 ms` (`sync=False`), **`t_draft` `7.95 → 5.31 ms`**.
- **`SpecPilot v2` `q_tok`-aware (5 buckets `<0.22 / 0.42 / 0.65 / 0.85`)**: at `T>0`, `eff_conf = sqrt(conf * q_tok)` separates tail draws (`q_tok < 0.15`: `17–23%` acc → cut before `verify`, `−40%` useless SSD misses on warm `T=1.0`) from confident draws (`q_tok ≥ 0.70`: `84–93%` acc) and unlocks deep chains `K=5, 6` (`4.48–5.29 tok/step`). A/B `ALTAS_DSPARK_HEAD=i6` vs `i4`: `i6` gains ~1% acceptance but costs `+0.9 ms/step` → `i4` kept by default (`i6` opt-in).
- **Multi-expert `k_p8_5120_t{2..4}_me` / `k_p8_2304_t{2..4}_me` + batched compressor `k_bf16_gemv_t{K}` in `verify.py` & `dspark.py`**: replaces 18–36 launches/layer with 1 dispatch/size (`moe` `7.9 → 6.0 ms`, `attn` `1.55 → 1.0 ms`, `comp_idx` `1.45 → 0.90 ms` at `K=6`) + `fused_attn=False` fix for concurrent batching `B ≥ 2` in `batch.py`.
- **Unprofiled results (100% lossless, `191/192` TF Top-1)**:
  - Warm Python Dijkstra (`T=0.0`, 117 tok): **`39.42 → 47.13 tok/s`** (`2.48 s`, reproducible `47.13 / 47.11`).
  - 3-domain suite (`fr_prose` + `py_code` + `physics`): warm `T=0.0` **`32.06 tok/s`** (`t_draft = 5.40 ms`), cold `T=1.0` **`20.18 tok/s`**, concurrent `B=2` validated.
  - `tbrelay` note: `/dev/tbstream{0,1}` are `root:root 0600` (`NO_SUDO`), and the `verify` profile showed that `net` (80 USB4 all-reduces) costs only `11.1–13.4 ms/step` (`~139–167 µs`/AR). Note on 2-branch tree drafting: rejected by the MoE cost model (`+12.7 ms`/row requires `p(top-2) > 0.39`).

#### 3.5.10 C Fastpaths (`altas_fast.c`) + GPU Engram Gate + Exact 6-bit Greedy Head (`55 tok/s` push commits — 100% lossless)
- **`altas_fast.c` (`build/libaltas_fast.so`, `gcc -O3 -march=native`)**:
  - `c_exchange_raw`: full-duplex 1- or 2-rail exchange **without the GIL and without Python `BlockingIOError` exceptions** with interleaved polling of the 2 USB4 cables (`altas_dist.py`).
  - `c_verify_moe_fast`: balanced assignment + `me_*`/`p8_*` pointer packing + direct emission of KFD PM4 packets into the ring buffer for all hot experts (`~1.5 µs/layer`, `0.06 ms` across 40 layers vs `6.0 ms` in Python — **100% hidden behind `gr3_sh`**, transparent Python fallback as soon as an expert is cold or untouched).
  - `c_dspark_route_and_moe`: top-3 `sqrt(softplus)` routing + packing + direct PM4 emission of the 3 DSpark layers (`t_draft`: **`5.40 → 4.92–5.32 ms`**).
  - `c_engram_deq_f32` & `c_engram_unpack_bf16_pair` + **`k_engram_gate_batch` on GPU** + `exchange_raw` (zero CPU read/write of `h0` from GTT) + zero-allocation ring slices `w_ixs`.
- **Exact 6-bit Cauchy-Schwarz greedy head (`gr_head_greedy` in `verify.py`)**: for `full_logits=False`, `k_head_i6_s1_t{K} + k_head_thr(delta=0) + k_head_i6_s2 + k_argmax_batch` fused into a single PM4 graph (`2.82–3.09 ms → 1.29–1.62 ms`, `−1.50 ms/step`, 100% bit-exact).
- **Unprofiled results (100% bit-exact `191/192` TF Top-1, `64/64` exact prefix)**:
  - Warm `verify` latencies: **`t_ver[2..6] = 53.8 / 62.0 / 69.4 / 82.5 / 87.5 ms`** (vs `72.7 / 87.3 / 99.5 / 113.0 / 126.4 ms` before → **`−19 to −39 ms/step`**, `1.35×–1.44×` faster).
  - Warm Python Dijkstra (`T=0.0`, 117 tok): **`54.97 tok/s` wall (`2.129 s`)** (`K=6`: `5.87 tok/step` → **`63.2 tok/s` on `K=6` steps**), reproducible `54.84 / 54.97 tok/s`.
  - 3-domain suite `T=1.0`: cold **`20.90 tok/s`** (`t_draft = 4.92 ms`), warm **`25.98 tok/s`** (even with 464 misses); `eval_top1_local.py` free-run avg **`32.02 tok/s`** (`py_code` **`39.61 tok/s`** with misses).

#### 3.5.11 Direct `--transport tbstream` Transport (`/dev/tbstream{0,1}` without `tbrelay`) & Hardware Ceiling Audit (100% lossless)
- **Direct access `/dev/tbstream{0,1}` (`altas_fast.c`, `altas_dist.py`, `server.py`, `model.py`, `tests/test_dist.py`)**:
  - `c_tbstream_exchange` (lockstep `128 KiB/rail` chunking to never saturate the 1 MiB RX ring on prefill all-reduces), `_RawCharFD` (zero-copy read/write via `np.frombuffer` supporting read-only Engram `memoryview`s), `TBSTREAM_STRIPE_MIN=256`, `busy_poll=1`, `throttling=0`, `root:<user> 0660`, persisted in `/usr/local/sbin/usb4stream-rails.sh` on the leader and peer (`.bak` backup kept, `tbrelay` disabled).
  - Microbench `tests/test_dist.py --transport tbstream`: `10 KB BF16` **`29 µs`**, `20 KB F32` **`30 µs`**, `256 KB` **`179 µs`** (`1.46 GB/s`/dir), `4 MB` **`1.995 ms`** (`2.10 GB/s`/dir = `4.20 GB/s` full-duplex), **`0%` CPU idle** on both nodes (`vmstat`).
- **Unprofiled results (100% bit-exact `191/192` TF Top-1, `64/64` exact prefix)**:
  - Warm `verify` latencies: **`t_ver[2..6] = 53.2 / 59.6 / 67.8 / 80.8 / 85.8 ms`**; `t_draft = 4.72–5.20 ms`.
  - Warm Python Dijkstra (`T=0.0`, 117 tok): **`55.92 tok/s` wall (`2.092 s`)** (reproducible `55.72–55.92 tok/s`, 0 miss).
  - 3-domain suite `bench_ds_ab.py` (`T=1.0`): cold **`21.08 tok/s`** (`t_draft = 4.77 ms`), warm **`27.03 tok/s`** (`t_draft = 4.72 ms`, vs `25.98` under `usb4`); `T=0.0`: cold **`17.58`**, warm **`29.69 tok/s`**; `eval_top1_local.py` free-run avg **`33.45 tok/s`** (`py_code` **`41.62 tok/s`**).
- **Exact `verify(K=6)` profile (`83–85 ms`) & refuting test on hot-expert replication**:
  - Measured breakdown at 0 misses: `gpu_ar2` (MoE + shared FFN) **`46.5 ms`** vs **`46.0 ms` theoretical LPDDR5X ceiling (`208.5 / 212 GB/s`, 98.3% hardware saturation!)**; `gpu_ar1` (40 attention layers) **`19.4 ms`** (`151 GB/s` effective); `ffn_sh` (`gr3_gate`) **`3.1 ms`**; `net_ar1` **`2.2–2.7 ms`**; `net_ar2` **`6.4–7.4 ms`** (`1.1 ms` wire + strict-owner MoE asymmetry); `engram` **`1.9–2.3 ms`**; `head` **`1.5–1.8 ms`**.
  - Refuting test `ALTAS_REPLICA_TOP_K=12` (top-12/layer replication = 4.2 GiB/rank to balance `net_ar2`): **rejected** — breaks Top-1 parity (`191/192 → 188/192`, BF16 reduction order changes between ranks) and increases misses by `+21% to +122%` across the 3 domains (warm `T=1.0` `27.03 → 24.33 tok/s`, `eval_top1` `33.45 → 28.80 tok/s`). The strict disjoint partition (`100%` of `208 GiB` dedicated to unique experts) remains strictly optimal.

#### 3.5.12 Multi-slot Scaling (`B = 1..64`), Leviathan Batched DSpark `T > 0`, Anti-Thrash 2-Hit Ghost, Packed Prefill & C Fastpaths (100% lossless)
- **Deployed optimizations (`altas_fast.c`, `altas_serve.py`, `server.py`, `models/deepseek_v41/{model,batch,dspark}.py`)**:
  - **2-Hit Ghost Anti-Thrash (`_cold_seen` + `_get_pf_tmp_slots(32)` in `model.py`)**: low-multiplicity cold experts (`cnt <= 1..3` depending on `N`) stream through the 32-slot scratch ring on first sight and are promoted to `exp_cache` only on second sight — eliminates Belady thrashing (`97%` rereads at mixed `B = 64`) and protects the single-slot hot cache (`B = 1 T = 1.0` after `B=64`: **`16.9 → 38.0 tok/s`**, TTFT `4×` faster).
  - **Hit-First Split-Launch MoE + `c_medium_moe_prep` / `c_medium_moe_pack_wave` (`altas_fast.c`, `batch.py`)** + `GL2/GLK` invalidation (`self.gpu._open = False` in `_fetch_experts_wait`): overlaps NVMe reads behind GPU compute of hit experts on `B = 7..64`, Batched DSpark and `continue_native_prefill` (`B = 1`), and replaces the 20 Python packing lists with C.
  - **Extended batched DSpark**: greedy `T = 0.0` up to **`B = 32` (`dk = 1`, 64 rows)** and **lossless Leviathan `p/q` stochastic `T > 0` (`B = 2..8`)** + `c_verify_moe_fast` / `gr_head_greedy` / GPU Engram in `step_batch(B=2..6)` + batched distributed sampling `sample_tokens_batch` (a single `exchange_raw`) + batched `ratio = 1` & `ratio = 2` compressors.
  - **Packed multi-request prefill (`CMD_SRV_PREFILL_PACK` in `altas_serve.py`, `batch.py`, `model.py`)**: packs pending requests into 64-token micro-batches (`B = 64` prefill `22.25 s → 13.77–14.21 s`, **`−36%`**, `agg_wall` **`51.8 → 63.1 tok/s`**; `B = 32` `11.77 s → 7.11–7.26 s`, **`−39%`**, `agg_wall` **`43.0 → 57.2 tok/s`**).
- **Matrix `B = 1, 2, 4, 8, 12, 32, 64` (100% lossless, `191/192` cold TF Top-1, `B = 1` warm Dijkstra `55.52–55.79 tok/s`)**:
  - `code` `T = 0.0` (DSpark vs No-DSpark, `agg_dec` tok/s): `B=1` **33.5** vs 16.3 (`2.06×`) | `B=2` **36.4** vs 24.6 | `B=4` **35.3** vs 24.1 | `B=8` **39.6** vs 35.2 | `B=12` **63.0** vs 41.9 (`1.50×`) | `B=32` **83.2–94.2** vs 67.5 | `B=64` **110–117.6** vs 93.9 (`63.1 tok/s` wall).
  - `code` `T = 1.0` (DSpark Leviathan vs No-DSpark): `B=1` **38.0** vs 21.9 (`1.74×`) | `B=4` **37.8–42.1** vs 26.8 (`1.57×`) | `B=8` **50.7** vs 35.4 (`1.43×`) | `B=32` **76.6** vs 74.3 | `B=64` **84.1** vs 74.6 (`53.9 tok/s` wall).
  - `french` `T = 0.0 / 1.0` (DSpark): `B=32` **76.0 / 79.6 tok/s**, `B=64` **108.7 / 112.7 tok/s** (`114.5` No-DSpark `T=1.0`).
  - `math` `T = 0.0 / 1.0` (DSpark): `B=32` **77.9 / 77.7 tok/s**, `B=64` **94.5 / 90.8 tok/s** (`102.3` No-DSpark `T=1.0`).
  - `mixed` (8 distinct domains in parallel, `B=32/64`): **48.2 / 44.8 tok/s** (`T=0.0`) and **40.0 / 42.6 tok/s** (`T=1.0`) — directly illustrating the growth of the cross-domain MoE working set (5,100–6,050 NVMe misses at mixed `B = 64` vs ~1,050–1,400 on a homogeneous domain).
  - Profile `MD_PROF(N=34, 0 miss)`: `gpu_ar2 = 146.4 ms` for 1,624 experts (`30.5 GB / 208.5 GB/s = 98.3%` LPDDR5X) → actual hardware ceiling on 32 distinct conversations = ~120–142 tok/s without DSpark (~180–220 tok/s with warm DSpark at 0 miss).

#### 3.5.13 Prefill Passes 3–4 (100% lossless): `k_wmma_mqa_bf16_32h`, FP8 128×128, measured MoE split & kernarg-slab fix `altas_kfd.py`
- **Isolated KFD microbenchmark on gfx1151 (leader & peer)**:
  - **MQA 2-KV attention (`M=1024, nh=64`)**: new 32-head/WG pre-dequantized BF16 kernel `k_wmma_mqa_bf16_32h` + `k_f32_to_bf16_rn` + `k_deq_fp4_512_bf16` (`wmma_asm.py`, 176 HSACO kernels, 0 scratch) — **`max_abs_diff = 0.000e+00` (`bit_identical=True`)**, **`9.43 → 5.76 ms/L` (`1.64×`)** on DSA and **`4.57 → 1.60 ms/L` (`2.85×`)** on L0/L1 SWA (`win=128`).
  - **Dense FP8 GEMM (`M=1024`)**: `k_wmma_fp8_gemm` (128×128) reaches **28.4–28.7 TFLOP/s** (`wq_b 4.83 → 3.63 ms`, `wo_b 5.62 → 5.11 ms`) and `k_wmma_fp8_v2_grp4` remains **9–36%** faster than `v3_grp4` on `wo_a` (`2.68 ms` at `M=1024, og=8`).
  - **MXFP4 MoE (`64` experts, `cnt=5..128`)**: measured optimal dispatch `cnt=5..16 → v3_me`, `cnt=17..64 → v2_me`, `cnt>=65 → v2`.
  - **Multi-slot Packed Decoder (`prefill.py`)**: `batch_runner._ensure_medium()` before `md_logits`, `dec_idxs_cache` cache for `n_dec_ub > 1` (removes ~40,000 Python iterations on `C8/C16/C32`), monotonic `_comp_bf_key` guard, `gate_w` overlap via `fence_g` (dedicated `e_ha_bf` buffer for `sh_w2`), and **critical `altas_kfd.py` fix (`self._fence_put`)** preventing `g.wait(fence_g)` from resetting `self._koff = 0` or `submit()` from skipping a `RELEASE_MEM` after an asynchronous `g._kick()`.
- **Clean scores (zero profiling flags, `--cache-gb 100 --preload-gb 98`, `190/192` cold TF Top-1, 0 hang)**:
  - **Single-slot prefill (`C1`)**: `C1×264` **`237–257 tok/s`** (`1026–1116 ms`), `C1×596` **`527 tok/s`** (`1131 ms`), `C1×1177` **`782 tok/s`** (`1505 ms`), **`C1×2007 = 934.8 tok/s` (`2147 ms`, +77% vs 527 tok/s baseline)** (`938.3 tok/s` with 48 misses under `DPM=high`).
  - **Packed multi-slot prefill (`C4..C32`)**: **`C4×517 = 899.1–904.6 tok/s`** (`2286–2300 ms`, **+158%** vs ~350), **`C8×268 = 783.1 tok/s`** (`2738 ms`, **+213%**), **`C16×102 = 539.1 tok/s`** (`3027 ms`), **`C32×64 = 547.4–600.2 tok/s`** (`3412–3741 ms`, **+528–567%** vs ~90).
  - **Decode (`B=1..64`)**: greedy `B=64` **`101.1 tok/s`** (`90.5 tok/s` e2e), `B=32` **`68.3 tok/s`**, `B=12` **`44.2 tok/s`**, `B=8` **`30.4 / 32.0 tok/s`** (`T=0.0 / 1.0`), `B=4` **`20.1 / 24.2 tok/s`** (`T=0.0 / 1.0`), warm `B=1` `27.8–44.2 tok/s` (depending on prompt & misses); verified in prod `--cache-gb 106`: `t_ver[2..6] = 55.7 / 61.7 / 68.9 / 78.7 / 86.2 ms` (0 miss), `B=1` Dijkstra `51.52 tok/s` (`T=0.0`) and `43.40 tok/s` (`T=1.0`).
  - **Batched DSpark `M = 192` (`B = 2..64` greedy `dk = 5` up to `B = 32` / `dk = 2` at `B = 64`, `B = 2..16` sampling `T > 0`)**: `altas_fast.c` (`slot_w[2048]`, 64-row chunking in `c_medium_moe_pack_wave`, `N <= 320` in `c_dspark_batch_moe`), `batch.py` (`M = 192`, `gy64`/`gy128` grids, `md_head_ap` reduced to 16 rows, `md_eha = md_eh1` alias), `dspark.py` (`MAX_B = 64`, `b_logits` 192 rows), `model.py` (`s_am_*` 256), `prefill.py` (identity fix `is not old` in `_base_bufs`). First measured run at `B = 32 R1` (349 cold misses): **`140.3 tok/s` e2e (`163.8 tok/s` decode)** before peer network lockup.

---

## 4. DeepSeek-V4 / V4.1 / CED / Engram / DSpark Papers

### 4.1 “DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression” — arXiv:2609.19969 (17 Sep. 2026)

**Exact technical report for our model**:
- 552 B backbone + 196 B Engram parameters; 1M-token context; multimodal (DeepSeek-ViT).
- **CED (Causal Encoder-Decoder)**: 40 layers = 20 encoder + 20 decoder. For `l > L/2`, global KV is projected from `H_{L/2}`:
  `C_l = H_{L/2} W_l^{KV}`, `Z_l = H_{L/2} W_l^Z`.
  → prefill: 8 B active/token; decode: 16 B active/token; prefill complexity `O(NL) → O(NL/2 + n_win·L/2)`.
- **SWA Bounded Replay**: replays only the last `n_win=128` tokens of the prompt to rebuild SWA KV, instead of `L × n_win`. This is **approximate** (SWA truncated at the start of replay), with quality judged equivalent by DeepSeek. Reduces persistent KV to ~1/8 of V4-Flash.
- **CSA2 (Compressed Sparse Attention 2)**: three static modes per layer:
  - **Full**: computes main KV, projects indexer K, computes its Top-K indices;
  - **Reindex**: reuses main KV + indexer K from the last Full, recomputes its own Top-K with its indexer query;
  - **Reuse**: reuses main KV and Top-K indices without recomputing the indexer;
  - each layer keeps its global query and its SWA KV.
- **Hierarchical Sparse Indexer**: the first Full layer of the decoder builds a pool of candidate blocks from its Top-512; subsequent Reindex layers score only within this bounded pool.
- **FP4 main KV**: MXFP4 `E2M1` + one `E4M3` scale per 16 channels, quantized after RoPE, QAT; SWA KV stays in FP8. Global KV: **890 bytes/token** (~1/4 of V4-Flash, 437× less than V1).
- **Single-Pass mHC**: input mixing uses the coefficients of the previous block, enabling a fused kernel and halving activation memory traffic.
- **Engram**: 196 B split into 2 modules at layers **1 and 14**; orders `{2,3,4}`, 8 hash heads, embedding dimension 2048 per order, ~16M entries per head (distinct primes), FP8 tables and K/V projections. Deterministic addressing → **background prefetch from host memory via RDMA**, with the first module's prefetch overlapping the computation of the first Transformer block.
- **DSpark**: 3 Transformer blocks, sliding window 128; 5 parallel draft positions + low-rank Markov head + per-position confidence head; scheduler based on prefix survival and engine throughput curves.
- Fusions: a CSA2 Reuse layer runs in **15 kernels in prefill and 11 in decode**.

### 4.2 “DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence” — arXiv:2606.19348 (26 Apr. 2026)

- V4 preview: Pro 1.6 T (49 B active) / Flash 284 B (13 B active), 1M context.
- Hybrid **CSA + HCA** architecture, **mHC**, **Muon** optimizer.
- At 1M tokens: **27% of the FLOPs** and **10% of the KV cache** of DeepSeek-V3.2.
- V4.1-Flash is an architectural successor (40 layers, 384 experts, new CED/CSA2/Engram/DSpark).

### 4.3 “Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models” — arXiv:2601.07372 (Engram)

- Conditional memory via `O(1)` n-gram lookup: tokenizer compression, multi-head hashing, contextual gating, multi-branch integration.
- U-shaped allocation law: **~20–25%** of sparse parameters allocated to Engram, 75–80% to MoE.
- Engram-27B vs MoE-27B iso-parameter/iso-FLOPs: MMLU **+3.4**, CMMLU **+4.0**, BBH **+5.0**, ARC-C **+3.7**, HumanEval **+3.0**, MATH **+2.4**; Multi-Query NIAH **84.2 → 97.0**.
- Offloading a 100 B parameter table to host RAM (H800, 8 B dense backbone): **6315 → 6140 tok/s**, i.e., **−2.8%**.
- Hierarchical storage avenue based on the Zipf distribution of n-grams: hot rows in HBM/DRAM, cold rows on SSD.
- Deterministic addressing: row prefetch can be launched early from the CPU/host.

### 4.4 “DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation” — arXiv:2607.05147 (6 Jul. 2026)

- Drafter: 3 Transformer blocks, window 128; parallel backbone for 5 positions + low-rank **Markov head** (intra-block dependencies) + **confidence head** (conditional acceptance probability per position).
- Scheduler: combines prefix survival and profiled throughput curves to choose the verification length `K`.
- Accepted length vs EAGLE-3: **+30.9% / +26.7% / +30.0%** (Qwen3-4B/8B/14B); vs DFlash: **+16.3% / +18.4% / +18.3%**; gains also on Gemma4-12B.
- DeepSeek-V4 production: V4-Flash **+60–85%** per-user speed vs MTP-1; V4-Pro **+57–78%**.
- Code: `deepseek-ai/DeepSpec`.

---

## 5. General Literature: Expert Prediction and Routing

### 5.1 “How Predictable Is Expert Routing in MoE Models?” — arXiv:2612.13265 (8 Dec. 2026)

**Question:** how much of future routing is already fixed by the past?
- Sampling decoding (`temperature=0.8`, `top_p=0.95`), fork into 8 branches at the same state; 16 chat MoE models (6.9 B–355 B), + DeepSeek-V3-Base and R1-Zero (671 B); ~14,000 forks and ~113,000 branches over 5 checkpoints.
- Variance decomposition:
  - `σ_b²` = variance between fork means (fixed by the past);
  - `σ_w²` = intra-fork variance (decided by future sampling);
  - ceiling `ρ(N) = σ_b²/(σ_b²+σ_w²)`; captured share `κ = 1 − E‖q−q̂‖²/σ_b²`; `R² = ρ·κ`.
- Results:
  - `N=1`: median `ρ(1) ≈ 0.90` (0.86–0.95); `N=64`: median `ρ(64) ≈ 0.18` (0.12–0.33); routing memory `τ = 6.9–15.5` steps.
  - DeepSeek-V2-Lite: 0.86 / 0.12 / τ=7.4; DeepSeek-V3-Base: 0.77 / 0.12 / τ=4.4; DeepSeek-R1-Zero: 0.87 / 0.09 / τ=8.6; Qwen3-30B-Instruct: 0.94 / 0.33 / τ=13.6.
  - **Router lens**: applying the `L+1` router to the incoming hidden state of `L` recovers **~83%** of layer L+1 experts (77–89% on 6 additional models).
  - Best trained predictor: `κ = 0.55` at `N=1`, 0.39 at `N=2`, 0.26 at `N=4`, 0.35 at `N=16` (linear); recall ~**70%** at `N=1` vs ~**95%** for a perfect predictor.
  - Increasing data/capacity does not gain >0.02 of κ; the missing information is the **future token not yet sampled** (at `N=16`, giving the true target token raises recall from 40% to 56%).
  - Signal contribution at `N=1`: next-token distribution 0.03–0.10 of κ (~6 recall points), hidden states ≤0.05, attention <0.005; at `N=16`, no signal moves κ by more than ~0.02.
  - **Expert recurrence**: ~7× more likely than chance to return at the next step, still 3.9× at 64 steps.
  - **64-token window**: ceiling **0.89–0.96**, almost the `N=1` ceiling; narrower working set (e.g., Qwen3-Next-80B ~1/4 of experts/layer, DeepSeek-V2-Lite almost all).
  - **Cache**: Belady = 52% fewer bytes than LRU at 4k/layer batch 1 cache; prediction-guided eviction saves **12–14%** of simulated decoding time at 25 GB/s (batch 1), 11–15% per model, up to 20% (Moonlight) with 16-step window prediction; at 200 GB/s only 2–5%; at batch 8, 1.6–2.3% (next-step) / 0.7–1.4% (16-step).
  - Ranking near the cache boundary matters more than global κ; 66 comparisons where κ increased yielded fewer moved bytes in only 28 cases.
  - Post-training lengthens routing memory in all 6 tested families; a predictor transfers between post-training stages but not base↔SFT.
- Code/data: `github.com/DaizeDong/moe-routing-predictability`, Hugging Face predictors `DaizeDong/moe-routing-predictors`.

### 5.2 `n+1` Prediction Methods (Next Layer)

- **FATE** (arXiv:2502.12224):
  - mean cosine similarity of adjacent gate inputs ~88.8% (`Gate_in_i` vs `Gate_in_{i+1}`), 93.05% with `Attn_in_{i+1}`, 83.84% with `Attn_in_i`;
  - top-k accuracy ~78.8% in decoding without training; preloading experts above the 75th confidence percentile: **97.15%** accuracy;
  - up to **4.1×** decode / **4.5×** prefill vs load-on-demand (Qwen1.5-MoE);
  - *shallow-favoring* cache (layers 0–3 fully cached) + ARC; up to 99.08% hit.
- **MoE-CORE** (arXiv:2610.01950):
  - prediction `r̂_{l+1,t}=R_{l+1}(h_{l,t})`; budget `n_hide = floor((T_overlap − τ_launch)β / s_expert)`;
  - **RHAC** cache: recent frequency + EMA + current gate score − age;
  - **non-uniform per-layer** capacity allocation;
  - DeepSeek-V4-Flash (40 MoE layers, 256 experts, top-6): TPOT 38.0–44.8 ms vs 1268.9 ms for vLLM Prefetch; 1.15–1.75× vs load-on-demand; with MTP depth 2 + substitution: 21.5 ms TPOT; the substitution option is approximate, not the main exact path.
- **SpecPrefetch** (arXiv:2607.24787):
  - low-rank adapter per layer pair `ẑ^{l+1} = B_l A_l x_l`, distilled via KL from the frozen router;
  - 6.48 M parameters for Qwen3-VL-30B (0.5× a single MLP, 3.1% of ProMoE);
  - ExpertRecall@8 ~85–89%, @10 ~92–95%, +4–6 pts vs FATE;
  - prefetch budget `M_max` driven by the compute/I/O window; peak throughput at `M_max=8`, beyond that it degrades;
  - native router preserved → lossless; prediction/control overhead −0.5%;
  - the v2 abstract also mentions a shared lightweight adapter and code `github.com/wei390/SpecPrefetch`.
- **Speculating Experts** (arXiv:2603.19289):
  - quasi-hidden state `q_l = LN_{l+1}(r_l + Σ_{e∈S_l} g_{l,e} d_{l,e})` with `d_{l,e}` the offline average contribution of the expert;
  - recall ~90% beyond the first layers on Qwen3-30B; trained estimator 17 M params / 4 M tokens for the first layers;
  - TPOT reductions 9–14% (A6000), 5–8% (A100/GH200);
  - executing predicted experts changes routing → **lossy**; for us, prediction only for prefetching/caching.
- **ProMoE** (arXiv:2410.22134):
  - 2-layer MLP/layer ~2 M params, CPU ~200 µs, average accuracy **84.7%** (vs 58.3% token-based, 66.9% skip/gate on Qwen/DeepSeek);
  - *stride prefetching*: predict one layer further to hide the 200 µs, costing ~5% accuracy;
  - 2.20× prefill (max 3.21×), 2.07× decode (max 5.02×);
  - `GoodPred` metric, chunked prefetching, early preemption, reordered inference.
- **Pre-Attention Expert Prediction** (arXiv:2511.10676):
  - predicts the same layer **before the attention block** with 2 linear functions and a ranking-aware loss; also handles the first layer;
  - accuracy 93.03% DeepSeek-V2-Lite, 94.69% Qwen3-30B, 97.62% Phi-mini-MoE (+15 absolute points vs SOTA).
- **CommitMoE** (AAAI 2026):
  - lightweight MLP predicting the next layer; cross-token extension (last MoE layer of token `t` → first MoE layer of token `t+1`);
  - speculative execution of predicted experts = approximate, but the predictor architecture is reusable for prefetching.
- **PPLG** (ScienceDirect 2025):
  - lookahead gate predicting experts of the next `n` layers, *layer-wise gate alignment* to align experts across layers, *speculative expert scheduling*;
  - up to +62% throughput vs Mixtral-offloading (with 2–4-bit quantization → lossy).
- **ExpertFlow** (arXiv:2410.17954 / 2510.26730):
  - T5 encoder-decoder Transformer predictor predicting all layers in one pass; up to 95% accuracy, 91.96% cache hit, up to 10× throughput vs baselines;
  - version 2510.26730: adaptive per-token depth, trained predictor +21.8% (max +30.4%) vs pre-gate; DeepSeek pre-gate 26.4% vs 63.4% on their metric.
- **LayerScope / PreScope / LLaPor** (arXiv:2509.23638, ICS 2026):
  - layer-aware predictor: different architecture by layer groups (input/output vs intermediate), PCA of hidden states;
  - 0.5–2.8 MB per predictor, latency 0.12–0.48 ms/layer;
  - Top-2 100%, Top-3 97–100%, Top-4 94–99% (DeepSeek 94%); DPO/LLaVA generalization ~4–5% drop; +15–68% vs FATE;
  - PreSched: global prefetch vs on-demand cost, AsyncIO; ablation: removing LLaPor costs ~20% throughput.
- **OD-MoE** (arXiv:2512.03927):
  - quantized "shadow model" predictor that runs ahead (SEP): 99.94% recall in FP16, 97.34% INT8, 95.67% NF4;
  - cacheless, just-in-time loading on distributed edge nodes; ~75% of full-GPU speed with 1/3 of the memory; very expensive in practice (shadow model).
- **MoE-Beyond** (arXiv:2508.17137):
  - lightweight Transformer predictor with multi-label sequence prediction on **66 M** activation traces (DeepSeek-V2-Chat-Lite, LDJnr-Puffin);
  - WebGLM-QA: **97.5% accuracy**, **86.6% F1**; GPU cache hit **17% → 72%** when only 10% of experts fit in cache.
- **ST-MoE** (arXiv:2606.15453):
  - training-free predictor: **CCT** (co-activation table expert `e` layer `L` → top-k experts layer `L+1`, 2-bit confidence counters updated online) + **HT** (real top-k of the target layer at the previous token);
  - 85% claimed accuracy (Qwen/DeepSeek), simulated speedups 2.5×/2.2×/1.5× vs GPU/Adap-Gating/Pre-gated MoE;
  - our trace test: ~40% at equal budget, ~58–59% with 1.8× over-prediction (see §3.2.4).
- **Patterns behind Chaos: Forecasting Data Movement for Efficient Large-Scale MoE LLM Inference** (arXiv:2510.05497, ISCA 2026):
  - profiling of 4 large MoE models (200–1000 B), 24,000 requests, >150 GB of traces (public dataset);
  - six temporal/spatial insights; strong inter-layer and inter-token correlations;
  - coherent prefill/decode patterns (Spearman ≥ 0.7);
  - prefill-aware expert placement: up to 1.25× on MoE compute; wafer-scale 6.6× via architectural modifications.
- **Not All Models Suit Expert Offloading: On Local Routing Consistency of MoE Models** (arXiv:2505.16056):
  - SRP (Segment Routing Best Performance) and SCH (Segment Cache Best Hit Rate) metrics;
  - 20 MoE LLMs: strong trade-off between local consistency and local load balance; global balance can coexist with good local consistency;
  - shared experts reduce local consistency; domain-specialized experts contribute more than vocabulary-specialized ones;
  - most models have a good cache trade-off at ~2× the number of active experts.
- **Cache-Aware Joint Router Adaptation for Memory-Efficient MoE Inference** (arXiv:2609.04895):
  - Temporal Router (predicts reuse of an expert in the same layer across tokens) and Spatio-Temporal Router (uses the causal predecessor's hidden state to refine the cache before accessing the target layer);
  - preserves the native Top-K rule; on Qwen3: +1.15 to 18.03 points of adjusted hit rate, −4.6 to −53.3% traffic vs the best prefetching baseline; GPT-OSS competitive but task-dependent;
  - auxiliary training alone = modest gains; joint post-training = large gains (thus not directly applicable to the frozen model).
- **Sticky Routing** (arXiv:2607.08780):
  - differentiable consistency loss `λ‖g_t − g_{t−1}‖²` in pre-training;
  - on small models (8.8 M and 22 M): switch rate −59%, cache misses ÷3.92, perplexity improved by 4.1% at λ=0.05; post-hoc ReMoE fine-tuning ineffective (<0.5% change);
  - not applicable to a frozen model, but explains that locality is decided at training time.
- **PSR (Prefetch-Steered Routing)** (arXiv:2610.34721):
  - routing conditioned on a deterministic logical cache with a bonus for experts predicted by the next-layer router;
  - 2.2–2.3× vs exact routing + LRU on OLMoE (50%/25% residency), 1.9× on Moonlight-16B-A3B; routing is modified → **approximate**, not for us.
- **Read-ME** (arXiv:2410.19123, NeurIPS 2024):
  - router decoupled from the layer, a single gating network for all layers (pre-gating); shows that routing decisions between adjacent layers are highly correlated (nearly deterministic transition matrices on Mixtral);
  - conceptually useful, but requires refactoring the model (not applicable to a frozen checkpoint).
- **MoE-GPS** (arXiv:2506.07366):
  - guides predictor selection for dynamic expert duplication in load balancing; "distribution-only prediction" more effective than token-to-expert; +23% performance on Mixtral MMLU;
  - mostly relevant to multi-GPU distributed serving.
- **CoMoE** (arXiv:2508.09208):
  - joint optimization of expert aggregation + edge offloading; 2-layer MLP predictor using current experts + embedding + contextual features for `(l+1)`.
- **DAOP** (arXiv:2501.10375):
  - data-aware offloading, CPU precomputation of experts predicted for the next layer, dynamic CPU/GPU allocation based on activation pattern; "graceful degradation" (approximate).
- **DuoServe-MoE** (arXiv:2509.07379):
  - prefill/decode decoupling: prefill with a two-stream CUDA pipeline overlapping prefetch and non-MoE compute; decode with a lightweight per-layer predictor trained offline (popularity + inter-layer affinity + activation paths);
  - TTFT up to 5.34×, end-to-end latency up to 7.55×.
- **MoE-APEX** (ASPLOS 2026):
  - adaptive-precision offloading (replacing missing experts with low-precision variants), per-layer adaptive prefetching, cost-aware cache; 1.34–9.75×; **lossy** (mixed precision).

### 5.3 Multi-step Prediction and Speculative Decoding

- **SeqMoE** (arXiv:2609.12978):
  - prediction as **seq2seq** on the Full-layer activation state per generation step, **Mamba2** backbone (compact recurrent state); ranking + KL + scheduled sampling training; multi-step recursive rollout;
  - top(k+3) recall: 90.90% Qwen3, 88.39% Qwen3.6, 90.76% GPT-OSS, **85.81% DeepSeek-V4-Flash**; Seq-8 rollout loses only 3.58 points vs Seq-1;
  - **Probabilistic Belady** for eviction (retention score = weighted average of predicted probabilities over c steps);
  - **deadline-based prefetch scheduling** (greedy matroid, EDF);
  - 96.97% hit rate at 45% residency vs 88.5% for LRU; 80.22% of full-load performance vs 51.50% FreeToken and ≤28% others; prediction also used for eviction (CacheOnly ablation > history policies).
- **Diff-MoE** (SC 2025):
  - online GRU predictor for the next layer; prefetches 1 expert if batch ≤4, at most 2 otherwise; predicting several layers ahead hurts as batch grows (limited bandwidth);
  - top-1 accuracy 56.3% at batch 1, but >90% top-1/top-2 for batch ≥16 (distribution aggregation).
- **SP-MoE** (arXiv:2510.10302):
  - speculative prefetching using draft model hidden states + target model gates;
  - draft/target attention similarity up to 94.6% (DeepSeek-Lite), top-1 expert ~88–89%;
  - **cutoff layer** policy to bound prefetch depth; pipeline with async threads; 1.07–3.5× TPOT vs SD + offloading baselines; warns about over-prefetching and rejected tokens wasting bandwidth.
- **SPECMOE** (workshop 2026): same draft→target gates principle for prefetch before verification.
- **DraftExpert** (arXiv:2607.24434):
  - self-speculative fixed-footprint `shared + top-1 + one draft expert per layer` (distilled from the frozen target MoE: residual, logits/tokens, router agreement);
  - acceptance 84–87%, prefetch hit 86–88%, 1.45× throughput; exact final verification;
  - objective: *accepted tokens per expert-set expansion*; confidence-expansion truncation and target-expert prefetch.
- **EcoSpec** (arXiv:2607.12696):
  - expert-activation-cost-aware draft selection (avoids "expert scattering"); lightweight predictor + dynamic expert buffer;
  - up to 1.62× on DeepSeek-V3.1 / Qwen3-235B / GPT-OSS-120B; target verification rule unchanged.
- **SpecFit** (arXiv:2610.15417):
  - chooses the verified draft subtree maximizing predicted throughput; the union of experts activated by the subtree is a covering **monotone submodular** function; exact search over ancestor-closed subtrees;
  - +21.6% / +7.0% vs EAGLE-3 at equal cache, 1.72–1.97× vs vanilla EAGLE-3; training-free; the unmodified target model verifies exactly.
- **AcceptMoE** (arXiv:2608.02989):
  - self-sizing verifier expert sets weighted by "commitment-weighted demand" + residency-aware pruning;
  - restricts token routing to an eligible set → **changes the target computation** (not lossless).
- **Cascade** (arXiv:2506.20675):
  - utility-guided speculation (ratio of token gains / verification cost), dynamic disabling and `K` selection via short tests;
  - limits slowdown to 5% (vs 1.5×) and +7–14% vs fixed K.
- **Specter / MoE-SpeQ** (arXiv:2511.14102):
  - multi-step quantized draft model to organize expert movements before verification;
  - high acceptance (up to 99% DeepSeek-V2-Lite), 1.50× (max 1.88×) TPOT; the quantized draft serves as a prediction oracle, target verification must remain exact.
- **CCAMoE** (arXiv:2611.28550):
  - "cache-only drafting" reusing resident target experts to generate proposals and routing hints, without separate draft weights;
  - draft-guided cache updates + cost-aware draft length control; up to 2.33× vs baselines on Qwen3-30B-A3B and DeepSeek-V2-Lite.
- **MoE-Spec** (arXiv:2602.16052):
  - fixed per-layer expert budget during verification: loads only the experts that contribute most, drops the long tail;
  - 10–30% more throughput than EAGLE-3 at comparable quality;
  - dropping experts changes the target computation → **lossy**; usable for prefetch/draft budget, not for exact verification.
- **SPICE** (arXiv:2608.21240):
  - target-aligned draft + **adaptive lookahead** with early stop at a confidence threshold;
  - on miss: approximation by shared expert + LoRE surrogates for low-confidence misses; exact residual work executed on CPU in parallel;
  - up to 3.12× TPOT on DeepSeek-V2-Lite / Qwen2-57B-A14B; the approximation part is lossy, but CPU orchestration of exact misses and confidence lookahead are reusable.
- **SpecMoEOff** (arXiv:2508.21706):
  - speculative decoding to hide offloading latency, chunked CPU attention, speculation hyperparameter optimization; up to 2.5× throughput vs MoE-Lightning.

### 5.4 Eviction, Cache, Admission, Offloading

- **SpecMD / Least-Stale** (arXiv:2602.03921, ICML 2026):
  - MoE access follows sequential layer order, not temporal recency; Least-Stale separates "stale" queue (previous pass) and "current" queue (current pass);
  - up to 85× fewer collision misses than LRU at 1% capacity, >88% hit at 5% OLMoE cache, −34.7% TTFT;
  - caution: according to arXiv:2608.07911, without prefetching Least-Stale degenerates to LRU; and naive replay can inflate differences.
- **Fewer Expert Transfers Without Changing Routing** (arXiv:2611.15842):
  - real CPU→GPU copy on OLMoE-1B-7B (L40S): LRU = 38.3 tok/s, 9.6 copies/token, baseline NLL;
  - **farthest-future eviction** = 42.5 tok/s, 4.6 copies/token (**2.1× fewer**), identical NLL, within **3.5%** of optimum;
  - **16 tokens of lookahead** recover **96%** of the reduction; past-only rules only **27%**;
  - any policy that fixes an expert set to accelerate (Dwell-16/64, static, learned) increases NLL by at least **0.067 nat**;
  - conclusion: optimize eviction, not routing; the "next use" signal is the right target.
- **Who Should Own the Expert Cache? Kernel-Managed Tiering for Trillion-Parameter MoE Inference** (arXiv:2608.12103):
  - expert pool 1.45 TB on GH200; OS page cache serves 75.3% of demand at C=256 GB vs 74.6% for user arena; at 128 GB: 55.4% vs 57.0%;
  - **PILOT** (one-layer lookahead predictor, next-layer gate weights): recall **64.7%** in decoding, but **1–84% depending on the layer**; previous-token recurrence 32–36%;
  - deeper prediction = cumulative errors; **target well-predicted layers** and remove hints for poorly predicted layers;
  - **advisory readahead** delivery > blocking worker: oracle advice 1.134→1.077 s (−5.0%), PILOT advice 1.131 s (+0.3%, in the noise); blocking reads overwritten before use;
  - Belady 62% hit vs LRU 44% at B=32.
- **Cache Management for Mixture-of-Experts LLMs** (arXiv:2509.02408, Euro-Par 2025):
  - **layered paging** problem; competitive ratio bounds;
  - any fixed per-layer allocation has an unbounded competitive ratio; LRU-like has good guarantees; per-layer LRU extension beats standard LRU on real/synthetic traces.
- **Reproducible Evaluation of MoE Expert Caching** (arXiv:2608.07911v4):
  - three evaluation axes that change conclusions: event-atomic vs sequential replay (27–29% inflation of recency policies), workload contamination (prompts with the same template), operating regimes;
  - after correction: stable gap to offline optimum **44.2–45.9%**; **84.3–96.6%** of the gap attributable to knowing which resident expert will be used farthest in the future;
  - causal next-use predictor: −11.4% of the gap (worse than LRU/LFRU); LRU/LFRU choose the right victim 20.6–22.1% of the time vs 2.4% random.
- **FlashMoE** (arXiv:2601.17063):
  - SSD offloading of experts per layer/unit; ML cache combining recency and frequency to approach Belady;
  - +51% hit rate vs LRU/LFU, 2.6× speedup; startup 4× faster than llama.cpp, 6.8× vs Fiddler/DAOP;
  - observation: experts evicted by LRU are reused 34.2% of the time within the next 5 steps (Belady 0.1%); LRU beats LFU ~56% of the time on Qwen3-30B-A3B.
- **APRO-MoE** (arXiv:2612.16084):
  - resident Q4 base of all experts + Q8 refinement from SSD; exponentially decaying routing history `H=8192` tokens; coverage thresholds `θ1=θ2=0.015`;
  - huge gains (10–20.9× prefill, 2.1–2.6× decode; SSD reads 21–88× fewer than baselines; 19.75×/9.86× at concurrency 16);
  - Qwen3.5-122B quality: 87.43% MMLU vs 87.72% uniform Q4 (−0.28 pt), HellaSwag 86.33% vs 86.47%;
  - nested representation: upgrade 7 MiB vs 11.5 MiB (−39.13%), total storage −27.85%, reads −27–40%;
  - **lossy** (Q4/Q8 quantization); reusable idea: exponential-half-life demand estimator for admission/eviction priority.
- **Ferry** (arXiv:2612.14885, 9 Dec. 2026):
  - **lossless**; three components: (1) lookahead cache combining decaying access history + next-step predictions; (2) window-aware prefetcher measuring the overlap window online and adjusting depth; (3) pipeline transport with **lossless LCET** compression (68–69% of BF16 size, GPU decompression overlapped with transfer);
  - 1.18–2.95× decoding throughput vs best baseline (vLLM, llama.cpp, DeepSpeed, MoE-Infinity, Diff-MoE) at batch 1–32; TTFT −34% on average;
  - ablation: WARP prefetch added to LRU = +66%; compression + prefetch = 1.68× vs 1.59× product;
  - optimal depth 2 in raw weights, 3 with LCET; 1 on Mixtral.
- **APEX** (arXiv:2608.11688):
  - router prefetch before attention in the same layer; **adaptive per-token budget** `top-(k+δ̂(x))`, `δ̂` selected by a learned ordinal logistic CDF for a coverage probability τ;
  - exact "correctness-preserving" mode (lossless) and approximate "stall-free" mode;
  - >99% overlap accuracy; latency/token −26%, EDP −41%; router KL distillation (10 min–1 h).
- **SAEM** (arXiv:2608.21614):
  - expert management by **CoT reasoning stages**: transition detection, stage-aware cache, expert-aligned token repacking, in-situ CPU execution of rarely activated experts;
  - 1.33× average throughput, 1.54× with workload-aligned calibration.
- **MoEpic** (arXiv:2509.08342):
  - split experts into high/low segments, **LCP** cache policy, next-layer prefetch (last layer of the previous token for layer 0);
  - TTFT 1.21–1.80× better vs baselines, TPOT −37.5 to −65.7%; the split can be lossless if exact accumulation is preserved.
- **FineMoE** (arXiv:2502.05370, EuroSys 2026):
  - fine-grained activation patterns at iteration level + semantic prompt cues; lossless serving (no model modification);
  - −47% latency, +39% hit rate vs SOTA (Mixtral, Qwen1.5, Phi-3.5).
- **OD-MoE** (arXiv:2512.03927): see §5.2.
- **PRED-MoE** (SIGCOMM 2026 poster):
  - lightweight predictor for prefetching and eviction ranking by future activation probability;
  - up to 3.02× TPOT vs vLLM and 28.62× vs HuggingFace on Qwen3-30B-A3B/MMLU-Pro.
- **Director** (arXiv:2607.08782, INFOCOM 2026):
  - proactive expert placement in distributed serving: lightweight cascade predictor or low-precision replica for incoming request patterns; migration during compute-bound phases; `(1+ε)` approximation optimizer; end-to-end latency −11 to −55%.
- **PACER** (arXiv:2612.02987):
  - "resource-aware" expert prefetch/cache on HBF (High Bandwidth Flash): uses only inactive HBM bandwidth, HBM capacity not occupied by KV cache, and flash reads saved by the HBM cache;
  - runtime with "hint-protected" HBM cache (protects prefetched experts until the end of their layer's kernels); hardware controller: copy-preserving read, write throttling, lifetime control;
  - warning: a perfect prefetcher only helps at batch 1 (+10.7%); at batch 16, only **9–12%** of prefetched transfers serve a real read on 3 of 5 models and throughput becomes <1×;
  - 1.46× / 3.56× on average vs FLINT/H3 (max 2.71×/7.97×).
- **SSD-LLaMA** (arXiv:2609.18110): see §7.1.
- **Dual-Blade** (arXiv:2604.26557): see §7.1.
- **Flat KV Cache Storage Architecture** (arXiv:2610.38355): see §7.1.
- **ITME** (arXiv:2606.12556): see §7.1.
- **HBF Sucks?** (arXiv:2608.11668): see §7.1.
- **SSD Offloading ... Considered Harmful in Energy Efficiency** (arXiv:2508.06978):
  - offloading MoE experts to SSD increases energy per token by up to ~12× vs HBM; prefetching hides latency but not energy cost; ~10× less flash read energy would be needed to make SSD energy-viable.

### 5.5 Approximate / Lossy Methods to Know About but Avoid

| Method | Why it is not lossless |
|---|---|
| APRO-MoE (2612.16084) | Q4/Q8 quantization with refinement |
| SliceMoE (2512.12990) | Dynamic precision per slices/bits (AMAT) |
| PagedMoE (2611.03173) | Dynamic per-token precision 1–8 bits |
| MoE-APEX (ASPLOS 2026) | Adaptive mixed precision |
| CECAR (2611.20119) | Cache-co-aware routing / weight reassignment |
| PSR (2610.34721) | Logit bonus for resident experts |
| SMoE (2508.18983) | Substitution of low-score experts with similar resident experts |
| BuddyMoE (2511.10054) | Substitution with "buddy experts" |
| AcceptMoE (2608.02989) | Routing restricted to an eligible set |
| MoE-Spec (2602.16052) | Removal of experts from verification |
| SPICE (2608.21240) | Approximation of low-confidence misses with shared/LoRE |
| Sticky MoE (2607.08780) | Modifies routing during training |
| MoE-CORE substitution mode | Replacement of near-boundary experts |

---

## 6. Multi-Machine "Systems" Papers, Thunderbolt, Peer Memory

### 6.1 “MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters” — arXiv:2612.03838

- 7 × Mac mini M4 16 GB, dense 27 B q8 model (27.48 GiB) and sparse MoE 35B-A3B 4-bit model (19.03 GiB).
- Three walls:
  1. **Thunderbolt 4 cliff**: macOS L3 forwarding drops 1-hop links from 11.01 Gbps to **424–186 Mbps** (25.9–59.1×), slower than Gigabit Ethernet (915 Mbps).
  2. **M4 GPU DVFS**: collapse after 6–7 ms of pipeline inactivity (1577 → 799 MHz at 7 ms; 2.26–2.67× Stage-1, 5.39× at 850 ms); naive tensor parallelism becomes worse than pipeline parallelism (2.03 tok/s).
  3. **Prefill → decode routing shift**: prefill Top-16 experts capture only **28.6% ± 4.5%** of per-prompt decode dispatches (**12.5%** pooled over 40 public prompts); expert parallelism inflates decode network traffic by **91.8×**.
- MiniMesh solution: 100% 1-hop ring `1 Draft + (TP=2 × PP=3)`, **Single-Pass Snapshot Rollback** for `(K+1)` verification (commit without weight reread in 0.15–0.64 ms/round), decode-only GPU keep-warm, conservative UMA admission.
- Results: 9.35 ± 0.11 tok/s on 27B q8 (2.64× vs stock TB4), 23.63 ± 0.24 tok/s on 35B-A3B (1.55× vs PP=7, 13.96× vs EP=7), **100% bit-for-bit parity** in the topology, same HumanEval pass rates.
- **For Altas:** our TCP over `thunderbolt0` (33–90 µs) does not suffer from the macOS cliff; the prefill→decode routing point tempers the idea of relying on prefill (but our trace shows 35–39% reuse of admitted experts, 74% for count≥5); keep-warm and weight-reread-free rollback are useful principles.

### 6.2 “Harvest: Opportunistic Peer-to-Peer GPU Caching for LLM Inference” — arXiv:2602.00328

- Uses a peer's GPU memory (high-bandwidth P2P interconnect) as a **transient cache tier** for expert weights and KV cache, instead of host DRAM over PCIe.
- Reduces MoE expert transfer latency by up to **~10×** and improves end-to-end throughput by **1.5–2.0×** (Qwen, Phi-3.5); KV latency up to **5.65×** better than CPU offload.
- Preserves correctness, without modifying model code.
- **For Altas:** applicable concept if we want to serve experts from peer memory rather than SSD; but our ~5–6 GB of free RAM per node imposes a trade-off with the current cache; link ~2.1 GB/s ≈ local SSD, so the main benefit is avoiding SSD wear/peaks.

### 6.3 “DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72” — arXiv:2604.01621

- Collective-free data parallelism: attention replicated on each rank, experts partitioned across peers, on-demand retrieval of missing experts from peer GPUs with asynchronous prefetch.
- DeepSeek-R1 on GB200 NVL72: **+8.8%** TPS/GPU at comparable TPS/user (20–100 TPS/user, 8K in / 1K out).
- Effective when peer bandwidth is high and the per-layer compute window is sufficient (especially in the context phase).
- **For Altas:** same family of ideas as Harvest; possible if we add an expert cache on the peer.

### 6.4 “Pooling a Tablet and a Workstation Over Thunderbolt to Run a 177B Model” (blog, Sep. 2026)

- RTX A6000 48 GB + ROG Flow Z13 (Strix Halo 128 GB) via USB4; Qwen3.8-Flash-Next 177B, 262144 context, ~30 tok/s, but the cable slowed things down compared to local split due to RPC/placement; lessons: reversed `-ts` device order, only the last `-ot` is taken into account, `--fit off` breaks RPC offload.
- Outside academic literature but useful as practical Strix Halo + Thunderbolt experience feedback.

### 6.5 Open Source Projects Aligned with Strix Halo / USB4

- **`hyukudan/strix-halo-usb4-driver`**: Linux 7.3 patches turning the native USB4 controllers of two Strix Halo machines into direct DMA: USB4STREAM (`/dev/tbstreamN`), GPU-to-GPU DMA-BUF, ~**37 Gb/s per direction** over two 40 Gb/s USB4 cables with 4 streams, ~**8.35 µs RTT** for 64 B, ~34 Gb/s in the inference engine for large transfers. Tested on a pair of Ryzen AI Max+ 395 machines; experimental.
- **`uv-genai/gufo-tp`**: Gufo fork with **TP=2 RDMA across two Strix Halo machines** (two stripped USB4/Thunderbolt cables, ~37 Gb/s measured, or InfiniBand/RoCE v2); Qwen3.8-Flash-Next Q4/Q8; v0.35.0 TP2.
- **`ayysasha/Strix-halo-dual-optimized`**: vLLM TP=2 on 2 Strix Halo via USB4, IP-over-Thunderbolt tuning from ~65 µs to ~8 µs, fused MoE kernel, serialized serving.
- **`visorcraft/strix-halo-llm-perf`**, **`sybil-solutions/framework-research`**: llama.cpp/Vulkan/ROCm benchmarks, two-host distributed RPC, note `-dio` required to avoid loading hangs; ~9.4 Gbps effective on USB4 RPC.
- AMD reminder: 4 × Framework Desktop cluster over 5 Gb/s Ethernet, Kimi K2.5 375 GB at ~9.45 tok/s in Q2_K_XL; the link does not need to be very fast for a layer split, but long TTFT is painful.

---

## 7. NVMe / SSD / KV Cache Papers for Our Regime

### 7.1 “SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC” — arXiv:2609.18110

- **Executes every selected expert, without pruning or substitution** → lossless.
- Native SSD → RAM → VRAM hierarchy, dedicated expert I/O pipeline, "expert-pack", three-level cache, balanced hybrid CPU-GPU execution.
- Gains: prefill **1.52–4.19×**, decode **2.10–15.58×** vs evaluated baselines; >1 tok/s on a trillion-parameter model with a single RTX 5090 and ≤32 GB RAM.
- Key note: for GLM5.2, **only ~5%** of SSD transfer latency can be hidden behind compute, because the transfer is much longer than one layer's compute; even a correctly predicted expert often arrives too late.
- Reduces I/O traffic per token by 1.8× vs llama.cpp and 1.5× vs KTransformers.
- **For Altas:** supports that the priority is to **reduce reads** (preloading, admission, eviction) rather than deep prefetch; our 17.93 MB / ~2.2 GB/s ≈ 8 ms experts are consistent with this conclusion.

### 7.2 “Dual-Blade: Dual-Path NVMe-Direct KV-Cache Offloading for Edge LLM Inference” — arXiv:2604.26557

- Two paths for KV cache: **page cache** or **NVMe-direct** (contiguous LBA addressing, filesystem bypass), dynamic choice based on available memory; adaptive parallel I/O ↔ GPU DMA pipeline.
- Prefill −33.1%, decode −42.4%, SSD utilization 2.2×.
- **For Altas:** useful if KV/prefix caches spill to SSD; less critical with V4.1 global KV at 890 B/token and persistent KV ÷8.

### 7.3 “A Flat KV Cache Storage Architecture for LLM Serving” — arXiv:2610.38355

- Criticizes the DRAM/NVMe hierarchy for agentic workloads: DRAM staging and fragmented eviction block SSD restoration; proposes a **flat** SSD layout, size-sensitive prefetching (HRRN), and arrival-order re-admission.
- TTFT under load: 12.3 s Mooncake / 9.0 s Tutti → 4.95 s FlatCake.
- **For Altas:** relevant if our long sessions/prefix cache offload blocks to SSD.

### 7.4 “ITME: Inference Tiered Memory Expansion with Disaggregated CXL-Hybrid Memories” — arXiv:2606.12556

- Byte-addressable CXL-hybrid memory to extend KV/prefix capacity beyond host DRAM; multi-level pipelined DMA prefetch; +35.7% throughput vs CPU offloading, 1.80× vs NVMe-oF.
- **For Altas:** specific hardware, but validates the idea of a memory tier dedicated to persistent states.

### 7.5 “HBF Sucks? A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving” — arXiv:2608.11668

- For KV serving, HBF increases end-to-end latency by 2–5.5× and reduces max SLO goodput by 1.1–2.7× vs SSD at equal capacity; HBF writes are a trap (wear/thermal).
- **For Altas:** keep as a safeguard if considering high-bandwidth flash storage; our current problem is rather wear/thermal on the peer's QLC.

### 7.6 Other Related Systems

- **FluxMoE** (arXiv:2604.02715): expert paging, PagedTensor (stable virtual addressing + dynamic physical allocation without modifying kernels), compressed memory/DRAM hierarchy, budget-aware residency planner prioritizing KV cache and activation buffers; sliding residency window and `i+1` prefetch.
- **FreeToken** (arXiv:2608.16157): edge-native serving, bandwidth-adaptive execution, agentic state reuse, >20 MoE models, up to GLM-5.2 753 B on a single workstation.
- **vExpert** (arXiv:2611.06057): virtualization of HBM/DRAM expert storage on an 8×H100 cluster (DeepSeek-V3.1); +55% load balance, up to +20% end-to-end throughput.
- **MoE-GPS** (arXiv:2506.07366), **Director** (arXiv:2607.08782): expert placement/duplication in multi-GPU serving.
- **SSD Offloading ... Considered Harmful in Energy Efficiency** (arXiv:2508.06978): up to ~12× energy per token with SSD offload vs HBM; prefetching hides latency but not energy.

---

## 8. Comparative Synthesis

### 8.1 `n+1` and Multi-step Prediction

| Method | Type | Claimed precision / recall | Cost | Lossless as hint? |
|---|---|---|---|---|
| Router lens (2612.13265) | training-free | ~83% (77–89%) / Altas 72.4% r@6 | 1 GEMV + top-k / layer | yes |
| FATE (2502.12224) | training-free gate-in | 78.8% exact; 97.15% with 75th pct threshold | lightweight | yes |
| ProMoE (2410.22134) | 2-layer MLP/layer | 84.7% (CPU 200 µs); stride −5% | ~2 M params/layer | yes |
| SpecPrefetch (2607.24787) | low-rank adapter | R@8 85–89%, R@10 92–95% | ~6.48 M params (30B) | yes |
| LLaPor/PreScope (2509.23638) | layer-aware | Top-4 94–99%; 0.12–0.48 ms/layer | 0.5–2.8 MB/layer | yes |
| ExpertFlow (2410.17954) | all-layers Transformer | up to 95% | heavier | yes |
| Pre-Attention (2511.10676) | 2 linear functions before attention | 93–97.6% | lightweight | yes |
| ST-MoE (2606.15453) | CCT+HT tables | 85% claimed; Altas ~40–59% | very lightweight | yes |
| MoE-Beyond (2508.17137) | multi-label Transformer | 97.5% acc / 86.6% F1 | medium | yes |
| SeqMoE (2609.12978) | multi-step Mamba2 seq2seq | 85.81% DSV4 top(k+3); Seq-8 −3.58 pts | ~120–228 MB predictors | yes |
| Speculating Experts (2603.19289) | quasi-hidden state + estimator | ~90% recall@k beyond first layers | 17–45 M params | prediction yes, execution no |
| PILOT (2608.12103) | one-layer lookahead gate weights | 64.7% recall, 1–84% per layer | gate cache | yes |

### 8.2 Offloading / Cache Systems

| Paper | Lossless? | Key mechanism | Claimed gains |
|---|---|---|---|
| Ferry (2612.14885) | yes | lookahead cache + window prefetch + lossless compression | 1.18–2.95× throughput, TTFT −34% |
| APEX (2608.11688) | yes in exact mode | adaptive `k+δ̂` budget via CDF | −26% latency, −41% EDP |
| Fewer Expert Transfers (2611.15842) | yes | farthest-future eviction | 2.1× fewer copies, 16-step 96% |
| SSD-LLaMA (2609.18110) | yes | 3-tier SSD pipeline, expert-pack | prefill 1.52–4.19×, decode 2.10–15.58× |
| MoE-CORE (2610.01950) | exact mode | RHAC, bounded cross-layer prefetch, per-layer cache | TPOT 38–44.8 ms vs 1269 ms |
| ProMoE (2410.22134) | yes | prediction + chunked prefetch | 2.20× prefill / 2.07× decode |
| SpecPrefetch (2607.24787) | yes | low-rank adapters + window budget | +8–20% edge throughput |
| FlashMoE (2601.17063) | yes | recency+frequency ML cache, SSD | +51% hit, 2.6× |
| MoEpic (2509.08342) | yes if exact split | expert split, LCP cache | TTFT 1.21–1.80×, TPOT −37–66% |
| SAEM (2608.21614) | yes (exact CPU) | per-CoT-stage cache, repacking | 1.33–1.54× |
| SeqMoE (2609.12978) | yes | Mamba2 seq2seq + probabilistic Belady + deadline scheduling | 96.97% hit @45% |
| LLaPor/PreScope (2509.23638) | yes | layer-aware predictor + scheduler | +141% throughput, −74.6% latency |
| FATE (2502.12224) | yes | gate-in + shallow-favoring cache | 4.1× decode / 4.5× prefill |
| MoE-CORE substitution / SMoE / BuddyMoE | no | expert substitution | gains but lossy |
| APRO-MoE / SliceMoE / PagedMoE / MoE-APEX | no | quantization/adaptive precision | I/O gains but lossy |

### 8.3 2-Machine / Thunderbolt / NVMe Systems

| Paper | Platform | Key result | Altas relevance |
|---|---|---|---|
| MiniMesh (2612.03838) | 7 × M4 16GB TB4 | 9.35 tok/s 27B q8; 23.63 tok/s 35B-A3B; bit-exact parity | TB4/DVFS/routing-shift walls; keep-warm, rollback |
| Harvest (2602.00328) | P2P peer GPUs | expert transfer ~10×, e2e 1.5–2.0× | peer cache as tier |
| DWDP (2604.01621) | GB200 NVL72 | +8.8% TPS/GPU DeepSeek-R1 | on-demand remote experts |
| SSD-LLaMA (2609.18110) | RTX 5090 + 32GB RAM | 2.10–15.58× decode; SSD transfer barely maskable | reduce reads first |
| Dual-Blade (2604.26557) | direct NVMe KV | −33.1% prefill, −42.4% decode | KV/prefix on SSD |
| FlatCake (2610.38355) | flat SSD KV | TTFT 12.3→4.95 s | long sessions |
| USB4STREAM driver | 2 Strix Halo | ~37 Gb/s/dir, 8.35 µs RTT, DMA-BUF | alternative transport to TCP |
| gufo-tp | 2 Strix Halo | TP2 RDMA, ~37 Gb/s | TP=2 on Strix Halo |

---

## 9. Recommended Action Plan for Altas

### Priority 0 — Hygiene and Instrumentation
- Keep `ALTAS_PRED_PROBE=0` by default (done); extend the probe to prefill / decode batch if useful to compare regimes.
- Implement an **event-atomic** cache simulator (inspired by arXiv:2608.07911) rather than the current sequential replay; validate on distinct conversations.
- Monitor rereads/`pf_rereads` per turn in `/health`; optionally add a per-layer read counter.

### Priority 1 — Future-Aware Eviction (large expected gain)
1. Test an **approximate farthest-future** policy / 16–64-token window score (Fewer Expert Transfers, SeqMoE probabilistic Belady) instead of the current static LFU-LRU.
2. Combine with an **exponentially decaying** access history (Ferry lookahead cache) to prevent old LFU frequencies from clogging the cache.
3. Protect current-pass experts (Least-Stale / current queue) to eliminate intra-pass rereads.
4. Consider a lightweight multi-step MLP/Mamba predictor (SeqMoE/MoE-Beyond) trained on our own traces to score the window; start with a simple linear/MLP model on routing features + pop + age.

### Priority 2 — `n+1` Prefetch via Router Lens
- Use the measured per-layer accuracy map (§3.4): target layers with high r@6 (e.g., L29–L38 ~0.8–0.9), limit or disable prefetch on weak layers (L1–L3, L15–L16).
- Adaptive budget: start with top-1/2 **rank-owned** experts per layer, with a confidence threshold; adopt an APEX-like logic (`k+δ̂` via CDF) and a Ferry/MoE-CORE-like window.
- For batched DSpark (K verified tokens), aggregate predictions over the K tokens (as a batch) and prioritize union experts; mind PACER: do not prefetch beyond the overlap window, especially with K > 1.
- Compare live on distinct conversations; measure reads, misses, hits, tok/s, prefill.

### Priority 3 — DSpark and Verifier-Block Expert Prediction
- Check whether our drafter exposes the DSpark **confidence head**; use it for `K` selection (SpecPilot) and to modulate prefetch depth by draft position.
- During drafting, predict target experts of the verification block (SP-MoE / SPECMOE style) from draft hidden states + target gates; prefetch missing experts before verify, without ever modifying exact verification.
- Explore EcoSpec/SpecFit to choose/truncate the draft subtree based on the expert union (SpecFit is training-free and leaves the exact verifier intact).

### Priority 4 — Engram and I/O
- Leverage deterministic addressing: prefetch next-token Engram rows (layers 1 and 14) during computation of previous blocks; evaluate a bounded row cache if row traffic becomes a bottleneck.
- Check whether rank-0 centralization of Engram rows remains optimal with the current TCP transport; compare to local access if tables were replicated / a per-rank cache.

### Priority 5 — System Avenues
- Keep `--transport tcp` (33–90 µs, ~2.1 GB/s); only consider direct USB4 / USB4STREAM / TP2 RDMA if the link becomes a measured bottleneck.
- If SSD reads remain dominant: examine SSD-LLaMA ideas (expert-pack, per-shard I/O scheduling, 3-level cache) and Dual-Blade/FlatCake for prefix/KV cache.
- Exploratory avenue: peer-to-peer cache (Harvest/DWDP) if memory is freed on the nodes, or expert migration (Director); probably after local cache/prediction gains.

---

## 10. Bibliography

### DeepSeek-V4 / V4.1 / Components
- DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348.
- DeepSeek-AI, *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, arXiv:2609.19969.
- Xin Cheng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (Engram), arXiv:2601.07372.
- Xin Cheng et al., *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, arXiv:2607.05147.
- DeepSeek-AI, *mHC* (cited in V4/V4.1), arXiv:2512.24880.
- DeepSeek-AI, *DeepSpec* (DSpark/DFlash/Eagle3 code), `github.com/deepseek-ai/DeepSpec`.
- DeepSeek-AI, *Engram* (code), `github.com/deepseek-ai/Engram`.

### Prediction / Routing / Prefetching
- Daize Dong et al., *How Predictable Is Expert Routing in MoE Models?*, arXiv:2612.13265; code `github.com/DaizeDong/moe-routing-predictability`.
- Zhiyuan Fang et al., *FATE: Fast Edge Inference of Mixture-of-Experts Models via Cross-Layer Gate*, arXiv:2502.12224.
- Ke Yang et al., *MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference*, arXiv:2610.01950.
- Jinwei Kong et al., *SpecPrefetch: Parameter-Efficient Expert Prefetching for Sparse MoE Foundation Models*, arXiv:2607.24787.
- Vivan Madan et al., *Speculating Experts Accelerates Inference for Mixture-of-Experts*, arXiv:2603.19289.
- Xiaoniu Song et al., *ProMoE: Fast MoE-based LLM Serving using Proactive Caching*, arXiv:2410.22134.
- *Pre-Attention Expert Prediction and Prefetching for Mixture-of-Experts Large Language Models*, arXiv:2511.10676.
- *CommitMoE: Efficient Fallback-Free MoE Inference with Offloading Under GPU Memory Constraints*, AAAI 2026 (OJAS 39454).
- *Plug-and-play lookahead gate (PPLG)*, ScienceDirect S092054892500025X (2025).
- Xin He et al., *ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling*, arXiv:2410.17954 / arXiv:2510.26730.
- Enda Yu et al., *PreScope: Unleashing the Power of Prefetching for Resource-Constrained MoE Inference* / *LayerScope*, arXiv:2509.23638 (ICS 2026).
- Liujianfu Wang et al., *OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference*, arXiv:2512.03927.
- Nishant Gavhane et al., *MoE-Beyond: Learning-Based Expert Activation Prediction on Edge Devices*, arXiv:2508.17137.
- Yingnan Zhao et al., *A Spatio-Temporal Expert Prefetching Framework for Efficient MoE-based LLM Inference* (ST-MoE), arXiv:2606.15453.
- *Patterns behind Chaos: Forecasting Data Movement for Efficient Large-Scale MoE LLM Inference*, arXiv:2510.05497 (ISCA 2026).
- Jingcong Liang et al., *Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models*, arXiv:2505.16056.
- *Cache-Aware Joint Router Adaptation for Memory-Efficient MoE Inference*, arXiv:2609.04895.
- Ali Kayyam, *Sticky Routing: Training MoE Models for Memory-Efficient Inference*, arXiv:2607.08780.
- Siming Huang, *Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selection for Offloaded Mixture-of-Experts Decoding*, arXiv:2610.34721.
- Ruisi Cai et al., *Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design*, arXiv:2410.19123 (NeurIPS 2024).
- Haiyue Ma et al., *MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing*, arXiv:2506.07366.
- *CoMoE: Collaborative Optimization of Expert Aggregation and Offloading for MoE-based LLMs at Edge*, arXiv:2508.09208.
- *DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference*, arXiv:2501.10375.
- *DuoServe-MoE: Dual-Phase Expert Prefetch and Caching for LLM Inference QoS Assurance*, arXiv:2509.07379.

### Eviction / Cache / Offloading
- Duc N.M. Hoang et al., *SpecMD: A Comprehensive Study On Speculative Expert Prefetching* / Least-Stale, arXiv:2602.03921 (ICML 2026).
- Pierre-Luc Bacon et al., *Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading*, arXiv:2611.15842.
- *Who Should Own the Expert Cache? Kernel-Managed Tiering for Trillion-Parameter MoE Inference*, arXiv:2608.12103.
- Spyros Angelopoulos et al., *Cache Management for Mixture-of-Experts LLMs*, arXiv:2509.02408 (Euro-Par 2025).
- Yu Zhang, *Reproducible Evaluation of MoE Expert Caching: Replay Semantics, Workload Contamination, and Operating Regimes*, arXiv:2608.07911.
- *FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for Mixture-of-Experts Inference on Edge Devices*, arXiv:2601.17063.
- *SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency*, arXiv:2508.06978 (IEEE CAL 2025).
- Wei Xiong et al., *APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving*, arXiv:2612.16084.
- Lingtao Tang et al., *Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading*, arXiv:2612.14885.
- Alish Kanani et al., *APEX: Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference*, arXiv:2608.11688.
- *SAEM: Stage-Aware Expert Management for Memory-Efficient MoE Inference in Chain-of-Thought Reasoning*, arXiv:2608.21614.
- *MoEpic* (adaptive expert split), arXiv:2509.08342.
- Hanfei Yu et al., *FineMoE / Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading*, arXiv:2502.05370 (EuroSys 2026).
- *PRED-MoE: Prediction-Enhanced Expert Prefetching and Eviction for MoE Offloading*, SIGCOMM 2026 poster, DOI 10.1145/3789240.3830285.
- *Director: Accelerating Distributed MoE Serving via Online Proactive Expert Placement*, arXiv:2607.08782 (INFOCOM 2026).
- Geraldo F. Oliveira et al., *PACER: Accelerating Mixture-of-Experts LLM Inference on High Bandwidth Flash Memory via Resource-Aware Expert Prefetching and Caching*, arXiv:2612.02987.
- *MoE-APEX: An Efficient MoE Inference System with Adaptive Precision Expert Offloading*, ASPLOS 2026, DOI 10.1145/3779212.3790187.
- *CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs*, arXiv:2611.20119 (NeurIPS 2026).
- *SMoE: An Algorithm-System Co-Design for Pushing MoE to the Edge via Expert Substitution*, arXiv:2508.18983.
- *BuddyMoE: Exploiting Expert Redundancy to Accelerate Memory-Constrained Mixture-of-Experts Inference*, arXiv:2511.10054.
- *SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient MoE Inference*, arXiv:2512.12990.
- *PagedMoE: Cross-Precision Expert Caching for Token-Level Dynamic Precision in SSD-Resident MoE Inference*, arXiv:2611.03173.
- *FluxMoE: Decoupling Expert Residency for High-Performance MoE Serving*, arXiv:2604.02715.
- *OD-MoE* already listed above.
- *Prefetch-Steered Routing* already listed above.

### Speculative / DSpark
- Liangkun Chen et al., *SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference*, arXiv:2510.10302.
- *SPECMOE: Speculative Expert Prefetching for Resource-Constrained MoE Inference*, ACM workshop 2026, DOI 10.1145/3861042.3862357.
- Dengke Han, *DraftExpert: Expansion-Aware Self-Speculative Decoding for End-Device MoE Inference*, arXiv:2607.24434.
- *EcoSpec: Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts*, arXiv:2607.12696.
- *SpecFit: Not All Draft Tokens Cost the Same in Offloaded MoE Inference*, arXiv:2610.15417.
- *AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding*, arXiv:2608.02989.
- *Cascade: Utility-Driven Speculative Decoding for Mixture-of-Experts*, arXiv:2506.20675.
- *Specter / MoE-SpeQ: Speculative Quantized Decoding with Proactive Expert Prefetching and Offloading for Mixture-of-Experts*, arXiv:2511.14102.
- *CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE*, arXiv:2611.28550.
- *MoE-Spec: Expert Budgeting for Efficient Speculative Decoding*, arXiv:2602.16052.
- Yongxiang Lyu et al., *SPICE: Speculative Prefetching with Low-Rank Expert Surrogates and Heterogeneous Orchestration for MoE Inference Acceleration*, arXiv:2608.21240.
- *SpecMoEOff: Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding*, arXiv:2508.21706.

### 2-Machine / Thunderbolt / Peer Memory / NVMe Systems
- YinChing Zhao et al., *MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters*, arXiv:2612.03838.
- Nikhil Gopal, Kostis Kaffes, *Harvest: Opportunistic Peer-to-Peer GPU Caching for LLM Inference*, arXiv:2602.00328.
- Wanqian Li et al., *DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72*, arXiv:2604.01621.
- Fangzhou Liang et al., *SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC*, arXiv:2609.18110.
- Bodon Jeong et al., *Dual-Blade: Dual-Path NVMe-Direct KV-Cache Offloading for Edge LLM Inference*, arXiv:2604.26557.
- *A Flat KV Cache Storage Architecture for LLM Serving*, arXiv:2610.38355.
- *ITME: Inference Tiered Memory Expansion with Disaggregated CXL-Hybrid Memories*, arXiv:2606.12556.
- *HBF Sucks? A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving*, arXiv:2608.11668.
- *FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution*, arXiv:2608.16157.
- Wenxun Wang et al., *vExpert: Virtualizing Expert Storage for Adaptive Load Balancing in Distributed MoE Inference*, arXiv:2611.06057.
- *Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters*, arXiv:2611.20289.
- `hyukudan/strix-halo-usb4-driver` (GitHub) — USB4STREAM / DMA-BUF for two Strix Halo machines.
- `uv-genai/gufo-tp` (GitHub) — TP=2 RDMA across two Strix Halo machines.
- `ayysasha/Strix-halo-dual-optimized` (GitHub) — vLLM TP=2 USB4.
- `visorcraft/strix-halo-llm-perf`, `sybil-solutions/framework-research` (GitHub) — RPC/llama.cpp benchmarks on Strix Halo.
- Blog: *Pooling a Tablet and a Workstation Over Thunderbolt to Run a 177B Model* (Sep. 2026).

### Notes and Exclusions
- Some papers are approximate or lossy (see §5.5): do not integrate them into Altas as-is.
- The numbers in the papers are measurements on their respective models/hardware; do not treat them as guarantees for DeepSeek-V4.1-Flash.
- Offline cache gains must be revalidated in **event-atomic** mode and on distinct conversations.
