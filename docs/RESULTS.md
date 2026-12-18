# Altas / DeepSeek-V4.1 Speed Results

This document collects the measured speed and efficiency results recorded in the research ledger ([`moe_expert_prediction_research.md`](moe_expert_prediction_research.md), especially §3.5.1–§3.5.13)).

> **Measurement caveats**
> - Results were obtained on a 2 × AMD Strix Halo (gfx1151) deployment of `DeepSeek-V4.1-Flash-1214` (40 layers, 384 routed experts top-6 + 1 shared, FP8S dense + MXFP4 experts, 176 generated Forge kernels).
> - Numbers come from different runs, commits, cache/preload configurations, transports, and profiling states. Compare rows within a table, not across tables unless the configuration is identical.
> - Greedy runs use `temperature=0`; sampled runs use `temperature=1.0`, `top_p=1.0`; conversation benchmarks use distinct prompts/turns.
> - "Exact" means the default lossless path. Lossy fast-mode rows are explicitly marked and include quality impact.

---

## 1. Hardware/model ceilings (2 × Strix Halo, 2-machine)

| Metric | Value |
|---|---:|
| Shared dense weights per rank (40 layers) | ~3.961 GB |
| BF16 LM head per rank | ~0.662 GB |
| Combined shared dense + head per rank | ~4.623 GB |
| One MXFP4 expert slot in RAM | 18,800,640 B (~17.93 MiB) |
| Expert weights in slot | 17,694,720 B (3 × 5,898,240 B) |
| Raw E8M0 scales in slot | 1,105,920 B (3 × 368,640 B) |
| Expert slab (32 slots) | ~601.6 MB (~574 MiB) |
| Warm DRAM floor, `K=1` (6.879 GB read @ ~242 GB/s) | ~28.4 ms → ~35.2 tok/s upper bound |
| Warm DRAM floor, `K=4` (~10.26 GB, ~15 experts/layer) | ~42.4 ms → ~50–60 tok/s realistic warm ceiling |
| Warm DRAM floor, `K=6` (~11.84 GB, ~19 experts/layer) | ~48.9 ms → ~60–70 tok/s |
| Random 18 MB O_DIRECT NVMe read, rank 0 | ~3.76 ms (4.71 GB/s) at QD=1 |
| Random 18 MB O_DIRECT NVMe read, rank 1 | ~4.66 ms (3.79 GB/s) at QD=1 |
| Ledger measured `--cache-gb 106 --preload-gb 104` + `ALTAS_MIN_FREE_GB=5.5` | stable, `rereads=0`, ~5.3–6.0 GB `MemAvailable` |
| Ledger `--cache-gb 108 --preload-gb 106` + `ALTAS_MIN_FREE_GB=3.5` | rejected: ~900 MB free, `kswapd` stalls of 20–60 ms |

Warm `Verify(K=6)` profile (~83–85 ms, 0 misses, ledger §3.5.11):

| Stage | Time |
|---|---:|
| `gpu_ar2` (MoE + shared FFN) | 46.5 ms (vs ~46.0 ms theoretical LPDDR5X ceiling, ~98.3% saturation) |
| `gpu_ar1` (40 attention layers) | ~19.4 ms |
| `ffn_sh` (`gr3_gate`) | ~3.1 ms |
| `net_ar1` | 2.2–2.7 ms |
| `net_ar2` | 6.4–7.4 ms |
| `engram` | 1.9–2.3 ms |
| `head` | 1.5–1.8 ms |

---

## 2. Prefill results

### 2.1 Clean single-slot and packed multi-slot scores (ledger §3.5.13)

| Workload | Throughput | Latency | Gain |
|---|---:|---:|---:|
| `C1 × 264` | 237–257 tok/s | 1026–1116 ms | — |
| `C1 × 596` | 527 tok/s | 1131 ms | baseline |
| `C1 × 1177` | 782 tok/s | 1505 ms | — |
| `C1 × 2007` | **934.8 tok/s** | 2147 ms | +77% vs 527 tok/s |
| `C4 × 517` packed | **899.1–904.6 tok/s** | 2286–2300 ms | +158% vs ~350 tok/s |
| `C8 × 268` packed | **783.1 tok/s** | 2738 ms | +213% |
| `C16 × 102` packed | 539.1 tok/s | 3027 ms | — |
| `C32 × 64` packed | 547.4–600.2 tok/s | 3412–3741 ms | +528–567% vs ~90 tok/s |

Clean scores were measured with zero profiling flags and `--cache-gb 100 --preload-gb 98` (ledger §3.5.13). With `DPM=high` / 48 misses, `C1×2007` reached 938.3 tok/s.

### 2.2 Multi-request scheduling prefill (ledger §3.5.12)

| Batch | Isolated prefill | Packed prefill (64-token micro-batches) | `agg_wall` |
|---|---:|---:|---:|
| `B=32` | 11.77 s | 7.11–7.26 s (−39%) | 43.0→57.2 tok/s |
| `B=64` | 22.25 s | 13.77–14.21 s (−36%) | 51.8→63.1 tok/s |

### 2.3 Prefill kernel and component improvements

| Improvement | Measured effect |
|---|---|
| `k_wmma_mqa_bf16_32h` + `k_f32_to_bf16_rn` + `k_deq_fp4_512_bf16` | DSA attention 9.43→5.76 ms/layer (**1.64×**); L0/L1 SWA 4.57→1.60 ms/layer (**2.85×**); `max_abs_diff=0` (bit-identical) |
| `k_wmma_fp8_gemm` (128×128 dense FP8, M=1024) | 28.4–28.7 TFLOP/s; `wq_b` 4.83→3.63 ms; `wo_b` 5.62→5.11 ms |
| `k_wmma_fp8_v2_grp4` vs `v3_grp4` on `wo_a` (M=1024, og=8) | v2_grp4 9–36% faster (`2.68 ms` at M=1024) |
| Deterministic Engram prefetch (L1/L14) | 4.7–9.1→1.8–3.6 ms (**−55%**) |
| K-token batched indexer + `comp_len <= 512` fast path | `comp_idx` at `pos > 512`: 4.5–9.4→2.4–4.0 ms (**−55%**) |
| MXFP4 MoE dispatch tuning (ledger) | `cnt=5..16 → v3_me`; `cnt=17..64 → v2_me`; `cnt>=65 → v2` |

### 2.4 Prefill ledger optimization campaign (12 turns × 256 tokens, sampled)

| Metric | Control (`tcp`, `lfu_lru`, `preload=96`) | Optimized (`usb4`, `unhit_decay`, `preload=104`, all active) | Delta |
|---|---:|---:|---:|
| Global decode tok/s | 18.54 (avg 18.61) | **20.78** (avg 20.94, peaks 23.02) | +12.1% |
| Total prefill (12 turns) | 14.50 s | **10.58 s** | −27.0% |
| Total prefill+decode | 180.2 s (17.05 overall) | **158.4 s (19.39 overall)** | +13.7% |
| Rank-0 misses | 2,125 | **1,788** | −15.9% |
| Expert rereads (12 turns) | 33 | **9** (0 from T1 to T10) | −72.7% |
| Cumulative NVMe reads | 74.60 GB | **71.21 GB** | −3.39 GB |
| `MemAvailable` end of run | 5.6 / 7.0 GB | **5.3 / 5.7 GB** (0 swap growth) | Stable |

---

## 3. Single-slot decode and speculative decoding

### 3.1 Warm verify and draft timings

| Configuration | `t_ver[2..6]` (ms) | `t_draft` | Notes |
|---|---|---:|---|
| After C fast paths + 6-bit greedy head + `gr_attn` | 53.8 / 62.0 / 69.4 / 82.5 / 87.5 | ~4.92–5.32 ms | usb4 / tbrelay; ledger §3.5.10 |
| Direct `tbstream` transport | 53.2 / 59.6 / 67.8 / 80.8 / 85.8 | 4.72–5.20 ms | ledger §3.5.11 |
| Latest clean production check (`--cache-gb 106`) | 55.7 / 61.7 / 68.9 / 78.7 / 86.2 | — | 0 misses; ledger §3.5.13 |
| Before C fast paths / head optimization | 72.7 / 87.3 / 99.5 / 113.0 / 126.4 | — | ~1.35–1.44× slower than latest |

### 3.2 End-to-end single-slot throughput

| Workload | Result |
|---|---:|
| Warm Python Dijkstra, greedy `T=0`, `usb4` stack | **54.97 tok/s** wall (2.129 s; reproducible 54.84–54.97) |
| Warm Python Dijkstra, greedy `T=0`, direct `tbstream` | **55.92 tok/s** wall (2.092 s; reproducible 55.72–55.92) |
| Greedy `K=6` steps | 5.87 tok/step → **63.2 tok/s** on K=6 steps |
| 3-domain sampled `T=1.0`, cold, `usb4` (2M) | 20.90 tok/s (ledger §3.5.10) |
| 3-domain sampled `T=1.0`, warm, `usb4` | 25.98 tok/s (even with 464 misses) |
| 3-domain sampled `T=1.0`, cold/warm, `tbstream` | 21.08 / **27.03 tok/s** |
| 3-domain greedy `T=0`, cold/warm, `tbstream` | 17.58 / 29.69 tok/s |
| `eval_top1_local` free-run average, `usb4` / `tbstream` | 32.02 / **33.45 tok/s** (`py_code` 39.61 / **41.62 tok/s**) |
| Production `--cache-gb 106` single-slot check | B=1 Dijkstra 51.52 tok/s (`T=0`), 43.40 tok/s (`T=1`) |
| First batched DSpark `M=192`, `B=32 R1` (349 cold misses) | **140.3 tok/s e2e (163.8 tok/s decode)** |

### 3.3 Speculative/component gains (ledger §3.5.3, §3.5.7–§3.5.10)

| Change | Measured effect |
|---|---:|
| `gr_attn_full` fused PM4 attention (`k_rope_multi`) | CPU attn 2.5→0.60 ms (−1.9 ms/step); `K=2/3/4` BOTH_WARM wall 68.6→58.2 / 78.7→65.9 / 81.7→77.0 ms |
| 6-bit greedy head fused graph `gr_head_greedy` | 2.82–3.09→1.29–1.62 ms (−1.50 ms/step), bit-exact |
| DSpark total (`draft + feed + commit`) | 10.38→8.50 ms/step (−18.1%) |
| `k_head_i4_t5` rewrite | 1074→765 µs, 216.7 GB/s, within 2.4% of loads-only bound |
| Head + Markov fusion (`k_head_i4_t5` + `k_mk_i4_add(0)`, `delta_q=6.5`, batched conf dots) | 3.11→2.25 ms |
| `t_draft` after graphs / early cutoff / 512 B exchange | 7.95→5.31 ms |
| Async `feed_main_k(sync=False)` + commit overlap | feed 0.73→0.27 ms (later 0.27→0.10 ms); commit 0.19→0.14 ms |
| Engram gate GPU + zero-copy ring slices + C dequant/unpack | Engram 4.7–9.1→1.8–3.6 ms (−55%) |
| SpecPilot monotonic timings + GPU top-k packer | K=1 fallbacks 29%→3–8%; CPU top-k fallbacks 20%→1.5% |
| `usb4` two-rail transport vs baseline | `K=2 BOTH_WARM` net 14.3→8.5 ms (−5.8); `K=4 ANY_COLD` −17.1 ms |
| `tbstream` microbench | 10 KB BF16 ~29 µs; 20 KB f32 ~30 µs; 256 KB ~179 µs (1.46 GB/s/dir); 4 MB ~1.995 ms (2.10 GB/s/dir = 4.20 GB/s full-duplex); 0% idle CPU |

---

## 4. Multi-slot decode (`agg_dec` tok/s, code workload)

### 4.1 DSpark vs no-DSpark matrix (ledger §3.5.12)

| B | Greedy DSpark | Greedy no-DSpark | Sampled `T=1` DSpark | Sampled no-DSpark |
|---:|---:|---:|---:|---:|
| 1 | 33.5 | 16.3 (2.06×) | 38.0 | 21.9 (1.74×) |
| 2 | 36.4 | 24.6 | — | — |
| 4 | 35.3 | 24.1 | 37.8–42.1 | 26.8 (1.57×) |
| 8 | 39.6 | 35.2 | 50.7 | 35.4 (1.43×) |
| 12 | 63.0 | 41.9 (1.50×) | — | — |
| 32 | 83.2–94.2 | 67.5 | 76.6 | 74.3 |
| 64 | **110–117.6** | 93.9 (wall 63.1 tok/s) | 84.1 | 74.6 (wall 53.9 tok/s) |

### 4.2 Other domain and latest clean results

- French `T=0 / T=1` with DSpark: `B=32` 76.0 / 79.6 tok/s; `B=64` **108.7 / 112.7 tok/s** (114.5 no-DSpark `T=1`).
- Math `T=0 / T=1` with DSpark: `B=32` 77.9 / 77.7 tok/s; `B=64` 94.5 / 90.8 tok/s (102.3 no-DSpark `T=1`).
- Mixed 8-domain batch: `B=32 / 64` 48.2 / 44.8 tok/s (`T=0`) and 40.0 / 42.6 tok/s (`T=1`), illustrating the larger cross-domain working set (5,100–6,050 misses at `B=64` mixed vs ~1,050–1,400 homogeneous).
- Latest clean decode scores (ledger §3.5.13): greedy `B=64` **101.1 tok/s** (90.5 e2e), `B=32` 68.3, `B=12` 44.2, `B=8` 30.4 / 32.0 (`T=0/T=1`), `B=4` 20.1 / 24.2, warm `B=1` 27.8–44.2 depending prompt/misses.
- `MD_PROF(N=34, 0 miss)` profile: `gpu_ar2 = 146.4 ms` for 1,624 experts (30.5 GB / 208.5 GB/s = 98.3% LPDDR5X), giving a hardware ceiling ~120–142 tok/s without DSpark on 32 distinct conversations (~180–220 tok/s with warm DSpark at 0 miss).

---

## 5. Exact vs lossy fast-mode results

Lossy fast modes are opt-in and off by default (`ALTAS_FAST_COLD_SKIP=1`, `ALTAS_FAST_SPEC_BOOST>1`). They change output/acceptance behavior.

### 5.1 Six turns × 256 tokens, sampled `T=1.0`, `top_p=1.0`, distinct conversations

| Profile | Flags | Global decode | Turn 1 (cold) | NVMe reads (6 turns) | Observed quality |
|---|---|---:|---:|---:|---|
| Exact default | none | 20.78 tok/s | 17.09 tok/s | ~46 GB | 100% exact path |
| Fast A (cold-skip + BG, DSpark exact) | `ALTAS_FAST_COLD_SKIP=1`, `MIN_HITS=0`, `BG=1` | **24.90 tok/s** | **26.27 tok/s (+54%)** | 47.7 GB (0 decode stalls) | Clean output in ledger; cold skips 289 T1→108 T6 |
| Fast B (0 read decode + boost 1.8) | `... BG=0 SPEC_BOOST=1.8 PCUM=0.05` | **28.57 tok/s** (peaks 31.99) | **30.09 tok/s (+76%)** | **16.7 GB (−64%)** | Typos observed before guard; intentionally lossy |

### 5.2 Top-1 teacher-forcing (192 cold positions, `T=0.0`)

| Mode | Top-1 teacher-forcing | FR prose | Python code | Math/Phys | Identical free prefix | Skips / BG warm |
|---|---:|---:|---:|---:|---:|---:|
| Exact (`step` vs `verify` reference) | **99.48%** (191/192) | 100.0% | 100.0% | 98.4% | 64 / 64 / 64 | 0 / 0 |
| `FAST_A_SAFE` (`MAX_W=0.30 MIN_HITS=1 BG=1`) | 97.92% (188/192, −1.56 pt) | 98.4% | 98.4% | 96.9% | 47 / 53 / 10 | 601 / 566 |
| `FAST_A` (`MIN_HITS=0 BG=1`) | 96.88% (186/192, −2.60 pt) | 100.0% | 96.9% | 93.8% | 47 / 48 / 10 | 1,047 / 704 |
| `FAST_B_NOBG` (`MIN_HITS=0 BG=0`) | 95.83% (184/192, −3.65 pt) | 93.8% | 96.9% | 96.9% | 1 / 15 / 15 | 8,162 / 0 |

---

## 6. Map and cache-policy results (ledger §3.2–§3.4)

| Map / policy | Result |
|---|---|
| `ds41-pop-eu.f32` vs old `ds41-pop-fr-en-multicode.f32` | 2,471 vs 3,607 misses (−31.5%) on ledger trace |
| `ds41-pop.f32` global | 2,989 misses |
| `ds41-pop-fr-en-code.f32` | 3,456 misses |
| Blends (`eu + 0.1 code`, `eu + 0.1 global`) | 2,755 / 2,520 misses (worse than pure `eu`) |
| Prefill admission reuse | rank 0: 276 cold experts admitted, 108 reused later (39%); rank 1: 159 admitted, 55 reused (35%) |
| Prefill admission reuse by prompt count | 31% for `count=1` → **74% for `count>=5`** |
| Router-lens prediction | r@6 = 0.724, top-1 in real top-6 72.1%, top-1 exact 59.0% |
| Naive cold prediction probe at 99.5% RAM hit | Router-lens cold precision 17% (c@1) / 14% (c@6); rejected as default prefetch |
| Storage/traffic sweep on `stream_max_cnt` mixed batch | 97% rereads at mixed `B=64` eliminated by 2-hit ghost + 32-slot scratch; single-slot `B=1 T=1` after `B=64`: 16.9→38.0 tok/s, TTFT 4× faster |

---

## 7. Source sections

All raw details, conditions, and additional experiments are in [`moe_expert_prediction_research.md`](moe_expert_prediction_research.md):

- §3.5.1 hardware ceilings and DRAM/NVMe floors
- §3.5.4 optimization campaign (12 turns)
- §3.5.5 exact vs lossy fast mode
- §3.5.6 teacher-forcing quality
- §3.5.7–§3.5.11 kernel/head/transport/C fastpath improvements
- §3.5.12 multi-slot scaling and packed prefill
- §3.5.13 prefill passes 3–4 and latest clean scores
- §3.2–§3.4 map simulations, cache admission, and prediction probes
