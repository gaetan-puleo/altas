"""Pure-Python / NumPy Engram n-gram hashing for DeepSeek-V4.1-Flash (zero torch/sympy/tokenizers)."""
import re, unicodedata
import numpy as np


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(start, seen):
    c = start + 1
    while not _is_prime(c) or c in seen:
        c += 1
    return c


_WS_RE = re.compile(r"\s+")


def _normalize_engram(text):
    s = unicodedata.normalize("NFKC", text)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = _WS_RE.sub(" ", s)
    if s == " ":
        return " "
    return s.strip()


def build_compressed_token_map(tokenizer):
    key_to_new = {}
    n = tokenizer.vocab_size
    lookup = np.zeros(n, dtype=np.int64)
    for tid in range(n):
        if tid not in tokenizer.id_to_tok:
            continue
        text = tokenizer.decode_single_raw(tid)
        if "\ufffd" in text:
            key = tokenizer.id_to_tok[tid]
        else:
            norm = _normalize_engram(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


class EngramHasher:
    """Computes the 24 n-gram hash indices per token for each Engram layer (layers 1 and 14)."""

    def __init__(self, hp, tokenizer):
        self.layer_ids = tuple(hp["engram_layers"])
        self.max_ngram = hp["engram_max_ngram"]
        self.n_heads = hp["engram_n_heads"]
        self.head_dim = hp["engram_head_dim"]
        self.vocab_size_bucket = hp["engram_vocab_size"]
        self.token_map, comp_vocab = build_compressed_token_map(tokenizer)
        self.comp_vocab = comp_vocab
        expected = hp["engram_compressed_vocab_size"]
        # Use expected compressed vocab size for multiplier bound if exact match or close
        self.pad_id = int(self.token_map[hp["engram_pad_id"]])

        primes, seen = [], set()
        for _ in self.layer_ids:
            per_ng = []
            for _ in range(self.max_ngram - 1):
                sizes, cur = [], self.vocab_size_bucket - 1
                for _ in range(self.n_heads):
                    cur = _next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ng.append(sizes)
            primes.append(per_ng)
        self.primes = np.array(primes, dtype=np.int64)  # [n_layers, max_ngram-1, n_heads]
        flat = [np.concatenate(layer) for layer in self.primes]
        self.offsets = np.array([np.cumsum(np.concatenate(([0], f[:-1]))) for f in flat], dtype=np.int64)

        max_long = np.iinfo(np.int64).max
        bound = max(1, (max_long // max(expected, comp_vocab)) // 2)
        rows = []
        for lid in self.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            vals = rng.integers(low=0, high=bound, size=(self.max_ngram,), dtype=np.int64)
            rows.append(vals * 2 + 1)
        self.multipliers = np.stack(rows)  # [n_layers, max_ngram]
        self.history = []

    def reset(self):
        self.history.clear()

    def step(self, token_id):
        """Append one token_id and return hash indices shaped [n_engram_layers, 24] int64."""
        comp = int(self.token_map[token_id])
        self.history.append(comp)
        pos = len(self.history) - 1
        toks = np.empty(self.max_ngram, dtype=np.int64)
        for shift in range(self.max_ngram):
            toks[shift] = self.history[pos - shift] if pos >= shift else self.pad_id
        # products: [n_layers, max_ngram]
        prods = toks[None, :] * self.multipliers
        rolling = prods[:, 0].copy()
        out = []
        for i in range(1, self.max_ngram):
            rolling = np.bitwise_xor(rolling, prods[:, i])
            out.append(rolling[:, None] % self.primes[:, i - 1, :])
        return np.concatenate(out, axis=-1) + self.offsets
