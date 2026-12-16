"""Strix Halo SSD offloading & RAM cache optimizations for DeepSeek-V4.1-Flash (pure Python + gfx1151 ASM).

Combines all proven techniques from ds41x, FlashMoE, and SGLang SSD Expert Pack:
  1. Disjoint 2-machine ownership (`ds41-owners-asym.bin` / `ds41-pop.f32`): zero duplicated experts across 248 GiB RAM
  2. Two-tier pinned-LFU + dynamic-LRU GPU GTT cache (popular experts never evicted; session-hot experts cached in ring)
  3. Direct `os.pread` + `POSIX_FADV_DONTNEED` (eliminates Linux page-cache double-buffering)
  4. `ds41-predictor.bin` (DS41PRD1) GPU BF16 predictor (`k_bf16_gemv` in ~17 us) -> proactive async NVMe prefetch of layer L+1
  5. Zero-cost context n-gram lookup drafter (`prompt_lookup_draft`)
"""
import os, struct
import numpy as np
from athena_kfd import MEM_CACHED


def load_owners_asym(weights_dir, n_layers, n_routed, r0_ratio=None, hot_frac=None, cold_r0_ratio=None):
    """Build globally-optimal popularity-stratified disjoint ownership from ds41-pop.f32.
      - Hot tier (global top `hot_frac` marginal-probability experts across all layers -> flatter layers get more
        RAM slots, sharper layers get fewer): `r0_ratio` split (default 50/50 symmetric, env ATHENA_HOT_R0_RATIO).
      - Cold SSD tier (global bottom `1 - hot_frac` experts): `cold_r0_ratio` split (default 50/50 symmetric,
        env ATHENA_COLD_R0_RATIO — override via env per deployment when nodes have asymmetric NVMe speed)."""
    if r0_ratio is None:
        r0_ratio = float(os.environ.get("ATHENA_HOT_R0_RATIO", "0.50"))
    if hot_frac is None:
        hot_frac = float(os.environ.get("ATHENA_HOT_FRAC", "0.80"))
    if cold_r0_ratio is None:
        cold_r0_ratio = float(os.environ.get("ATHENA_COLD_R0_RATIO", "0.50"))
    # Ownership split is independent of ATHENA_POP (the hydration/ranking map) so repacked per-rank
    # expert stores stay valid when switching maps. Override with ATHENA_OWNERS_MAP if needed.
    pop_name = os.environ.get("ATHENA_OWNERS_MAP", "ds41-pop.f32")
    pop_p = os.path.join(weights_dir, pop_name)
    if os.path.isfile(pop_p):
        pop = np.fromfile(pop_p, dtype=np.float32)
        if pop.size == n_layers * n_routed:
            pop = pop.reshape(n_layers, n_routed)
            # Normalize per layer so global ranking equalizes marginal hit probability across all 40 layers
            row_sum = np.maximum(np.sum(pop, axis=1, keepdims=True), 1e-12)
            p_norm = pop / row_sum
            flat_order = np.argsort(-p_norm.reshape(-1), kind="stable")
            n_hot_global = int(round(p_norm.size * hot_frac))
            is_hot = np.zeros(p_norm.size, dtype=bool)
            is_hot[flat_order[:n_hot_global]] = True
            is_hot = is_hot.reshape(n_layers, n_routed)
            own = np.empty((n_layers, n_routed), dtype=np.int8)
            for L in range(n_layers):
                order = np.argsort(-pop[L], kind="stable")
                acc_h = 0.0; acc_c = 0.0
                for eid in order:
                    if is_hot[L, eid]:
                        acc_h += r0_ratio
                        if acc_h >= 1.0:
                            own[L, eid] = 0; acc_h -= 1.0
                        else:
                            own[L, eid] = 1
                    else:
                        acc_c += cold_r0_ratio
                        if acc_c >= 1.0:
                            own[L, eid] = 0; acc_c -= 1.0
                        else:
                            own[L, eid] = 1
            return own, f"{pop_name} (owners hot {int(round(r0_ratio*100))}/{int(round((1-r0_ratio)*100))}, cold {int(round(cold_r0_ratio*100))}/{int(round((1-cold_r0_ratio)*100))})"
    for fname in ("ds41-owners-asym.bin", "ds41-owners.bin"):
        p = os.path.join(weights_dir, fname)
        if not os.path.isfile(p):
            continue
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != b"DS41OWN1":
                continue
            L, E = struct.unpack("<II", f.read(8))
            if L == n_layers and E == n_routed:
                arr = np.frombuffer(f.read(L * E), dtype=np.uint8).reshape(L, E).astype(np.int8)
                return arr, fname
    return None, None


class ExpertPredictor:
    """Loads ds41-predictor.bin (DS41PRD1, 157 MB BF16) onto GPU and predicts layer L+1 experts in ~17 us."""

    def __init__(self, weights_dir, gpu, n_layers, dim, n_routed):
        self.gpu = gpu
        self.n_layers = n_layers
        self.dim = dim
        self.n_routed = n_routed
        self.W = [None] * n_layers
        self.B = [None] * n_layers
        self.out = gpu.alloc(n_routed, np.float32, MEM_CACHED)
        self.loaded = 0

        path = os.path.join(weights_dir, "ds41-predictor.bin")
        if not os.path.isfile(path):
            return
        with open(path, "rb") as f:
            if f.read(8) != b"DS41PRD1":
                return
            nl, d, e = struct.unpack("<iii", f.read(12))
            if d != dim or e != n_routed:
                return
            for l in range(min(nl, n_layers)):
                raw_has = f.read(4)
                if len(raw_has) < 4:
                    break
                (has,) = struct.unpack("<i", raw_has)
                if not has:
                    continue
                wb = gpu.alloc((e, d), np.uint16, MEM_CACHED)
                wb[:] = np.frombuffer(f.read(e * d * 2), dtype=np.uint16).reshape(e, d)
                b = np.frombuffer(f.read(e * 4), dtype=np.float32).copy()
                self.W[l] = wb
                self.B[l] = b
                self.loaded += 1

    def predict(self, target_layer, x_gpu, topk=8):
        """Predict top-k likely expert IDs for `target_layer` using k_bf16_gemv (~17 us)."""
        if target_layer >= self.n_layers or self.W[target_layer] is None:
            return ()
        g = self.gpu
        g.launch("k_bf16_gemv", ((self.n_routed + 3) // 4, 1, 1), (128, 1, 1),
                 [self.W[target_layer], x_gpu, self.out, self.n_routed, self.dim])
        g.finish()
        sc = self.out + self.B[target_layer]
        idx = np.argpartition(-sc, topk - 1)[:topk]
        return idx[np.argsort(-sc[idx])].tolist()


def prompt_lookup_draft(history, min_match=4, max_k=5):
    """Zero-cost speculative drafting: find longest suffix match in `history` and return up to max_k next tokens."""
    n = len(history)
    if n < min_match + 1:
        return []
    # Search backwards for the longest match up to 16 tokens
    max_len = min(16, n - 1)
    for mlen in range(max_len, min_match - 1, -1):
        needle = history[n - mlen:]
        # Scan backwards from n - mlen - 1
        for i in range(n - mlen - 1, -1, -1):
            if history[i:i + mlen] == needle:
                end = min(i + mlen + max_k, n)
                cand = history[i + mlen:end]
                if cand:
                    return cand
    return []


# ---- incremental n-gram lookup for BATCHED DSpark (O(chain) per accepted token) -----------
# Ported from halo's q4 engine (`Q4_PLD`, docs/Q4_VERIFY_LEDGER.md attempts 12-18):
#   * match the last LOOKUP_MIN_MATCH tokens against the history and keep the LONGEST earlier
#     match (not the latest one), up to LOOKUP_MATCH_CAP tokens;
#   * propose up to LOOKUP_MAX_K following tokens, bounded by the verify budget;
#   * the lookup and DSpark drafts COMPETE per slot through a learned cost gate; DSpark remains
#     the fallback on every step where lookup has no long match.
LOOKUP_ENABLED = os.environ.get("ATHENA_LOOKUP", "1") != "0"
LOOKUP_MIN_MATCH = int(os.environ.get("ATHENA_LOOKUP_MIN", "3"))    # min match length
LOOKUP_KEY = int(os.environ.get("ATHENA_LOOKUP_KEY", "3"))          # hash key length
LOOKUP_MAX_K = int(os.environ.get("ATHENA_LOOKUP_MAX_K", "6"))      # max lookup drafts
LOOKUP_MATCH_CAP = int(os.environ.get("ATHENA_LOOKUP_CAP", "64"))   # longest match considered
LOOKUP_CHAIN = int(os.environ.get("ATHENA_LOOKUP_CHAIN", "8"))      # candidates per key
LOOKUP_WINDOW = int(os.environ.get("ATHENA_LOOKUP_WINDOW", "65536"))  # max n-grams kept per slot
VERIFY_ROWS = 64                                                 # _step_tokens_medium hard limit


class SlotLookup:
    """Incremental longest-match prompter for one conversation slot.

    Index: {tuple(LOOKUP_KEY tokens) -> match-end position or list of up to LOOKUP_CHAIN ends}.
    A query takes the current suffix, inspects the up to LOOKUP_CHAIN earlier occurrences and
    keeps the longest one (ties -> latest), then returns up to max_k following tokens.
    """

    __slots__ = ("idx", "n", "mm")

    def __init__(self, min_match=LOOKUP_KEY):
        self.idx = {}
        self.n = 0
        self.mm = min_match

    def reset(self):
        self.idx.clear()
        self.n = 0

    def _extend(self, toks):
        mm = self.mm
        n = len(toks)
        if n < self.n:
            self.reset()
        if len(self.idx) > LOOKUP_WINDOW:   # bound dict memory on very long contexts
            self.idx.clear()
            self.n = max(mm, n - LOOKUP_WINDOW // 2)
        i = max(mm, self.n)
        idx = self.idx
        while i < n:
            key = tuple(toks[i - mm:i])
            end = i - 1                     # index of the last token of this occurrence
            v = idx.get(key)
            if v is None:
                idx[key] = end
            elif type(v) is int:
                idx[key] = [v, end]
            else:
                v.append(end)
                if len(v) > LOOKUP_CHAIN:
                    del v[0]
            i += 1
        self.n = n

    def _draft_seq(self, toks, max_k):
        mm = self.mm
        n = len(toks)
        if n < mm + 1:
            return [], 0
        self._extend(toks)
        v = self.idx.get(tuple(toks[-mm:]))
        if v is None:
            return [], 0
        cands = (v,) if type(v) is int else reversed(v)
        best_len = 0; best_end = -1
        cap = LOOKUP_MATCH_CAP
        for e in cands:                     # latest first: strict > keeps the latest on ties
            l = 0
            while l < cap and l <= e and toks[e - l] == toks[n - 1 - l]:
                l += 1
            if l > best_len:
                best_len = l; best_end = e
                if l >= cap:
                    break
        if best_len < LOOKUP_MIN_MATCH:
            return [], best_len
        start = best_end + 1
        return list(toks[start:start + max_k]), best_len

    def draft(self, toks, max_k=LOOKUP_MAX_K, last_tok=None):
        """Return (up to max_k tokens, match length) from the LONGEST earlier suffix match.
        When `last_tok` is supplied and `toks` is a list, avoids O(len(toks)) list copying."""
        if last_tok is None:
            return self._draft_seq(toks, max_k)
        if isinstance(toks, list):
            toks.append(last_tok)
            try:
                return self._draft_seq(toks, max_k)
            finally:
                toks.pop()
        return self._draft_seq(list(toks) + [last_tok], max_k)


class DraftGate:
    """Learned per-slot choice between DSpark and lookup (ported from halo q4's cost gate).

    Acceptance is an EMA of the conditional probability P(accept depth k | 0..k-1 accepted),
    tracked per source:
      ds   : DSpark drafts
      lkS  : lookup with a short match (< 8 tokens)
      lkL  : lookup with a long match (>= 8 tokens)
    A source is chosen when its expected accepted tokens (including the anchor) per unit
    step cost (c0 + n_drafts + 1) is higher, with a periodic probe so a demoted source
    can recover when the conversation shifts.
    """

    __slots__ = ("p", "alpha", "c0", "probe_every", "refused")

    def __init__(self, alpha=0.1, c0=2.0, probe_every=16):
        # priors from the old engine: DSpark ~2.5/3, short lookup cautious, long lookup precise
        self.p = {
            "ds":  [0.72, 0.64, 0.55, 0.47, 0.40, 0.34, 0.29, 0.25],
            "lkS": [0.55, 0.47, 0.40, 0.34, 0.29, 0.25, 0.21, 0.18],
            "lkL": [0.94, 0.91, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68],
        }
        self.alpha = alpha
        self.c0 = c0
        self.probe_every = probe_every
        self.refused = {"lkS": 0, "lkL": 0}

    @staticmethod
    def _expected(p, n):
        q = 1.0; e = 0.0
        for k in range(n):
            q *= p[k] if k < len(p) else p[-1]
            e += q
        return e

    def choose(self, dspark, lookup, match_len):
        if not lookup or match_len < LOOKUP_MIN_MATCH:
            return False, "ds"
        src = "lkL" if match_len >= 8 else "lkS"
        vl = (1.0 + self._expected(self.p[src], len(lookup))) / (self.c0 + len(lookup) + 1)
        vd = (1.0 + self._expected(self.p["ds"], len(dspark))) / (self.c0 + len(dspark) + 1) if dspark else 0.0
        if vl > vd:
            self.refused[src] = 0
            return True, src
        self.refused[src] += 1
        if self.probe_every > 0 and self.refused[src] >= self.probe_every:
            self.refused[src] = 0
            return True, src
        return False, "ds"

    def update(self, src, n_used, n_acc):
        if n_used <= 0:
            return
        p = self.p[src]
        nd = max(0, n_acc - 1)             # draft tokens accepted besides the anchor
        a = self.alpha
        # Conditional P(accept depth k | 0..k-1 accepted): observed 1 for k < nd, 0 ONLY at k == nd.
        for k in range(min(nd + 1, n_used, len(p))):
            p[k] += a * ((1.0 if k < nd else 0.0) - p[k])


def auto_preload_gb(reserve_gb=18.0):
    """Compute how many GiB of hot experts safely fit on this Strix Halo box without swapping."""
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.strip().split()[0]) / (1024.0 * 1024.0)  # GiB
        avail = info.get("MemAvailable", 64.0)
        return max(0.0, min(100.0, avail - reserve_gb))
    except Exception:
        return 60.0
