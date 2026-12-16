"""Pure-Python BPE tokenizer for DeepSeek-V4.1-Flash (reads tokenizer.json, zero external deps)."""
import json, os, re, unicodedata


def _gpt2_byte_maps():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_B2U, _U2B = _gpt2_byte_maps()
_ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_CJK_RE = re.compile(r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+")


def _cat(ch):
    c = unicodedata.category(ch)
    return c[0]  # 'L', 'M', 'N', 'P', 'S', 'Z', 'C'


def _split_isolated(pieces, fn):
    out = []
    for s in pieces:
        pos = 0
        for a, b in fn(s):
            if a > pos:
                out.append(s[pos:a])
            if b > a:
                out.append(s[a:b])
            pos = max(b, pos + 1)
        if pos < len(s):
            out.append(s[pos:])
    return [p for p in out if p]


def _find_nums(s):
    """\\p{N}{1,3}"""
    i, n = 0, len(s)
    while i < n:
        if _cat(s[i]) == "N":
            j = i + 1
            while j < n and j - i < 3 and _cat(s[j]) == "N":
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def _find_cjk(s):
    for m in _CJK_RE.finditer(s):
        yield m.start(), m.end()


def _find_main(s):
    """Pure-Python equivalent of DeepSeek's main Unicode pre-tokenizer regex."""
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        # 1. [ascii_punct][A-Za-z]+
        if ch in _ASCII_PUNCT and i + 1 < n and s[i + 1].isascii() and s[i + 1].isalpha():
            j = i + 2
            while j < n and s[j].isascii() and s[j].isalpha():
                j += 1
            yield i, j
            i = j
            continue
        # 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        c0 = _cat(ch)
        if c0 in ("L", "M"):
            j = i + 1
            while j < n and _cat(s[j]) in ("L", "M"):
                j += 1
            yield i, j
            i = j
            continue
        if ch not in ("\r", "\n") and c0 not in ("L", "P", "S") and i + 1 < n and _cat(s[i + 1]) in ("L", "M"):
            j = i + 2
            while j < n and _cat(s[j]) in ("L", "M"):
                j += 1
            yield i, j
            i = j
            continue
        # 3. ' '?[\p{P}\p{S}]+[\r\n]*
        if c0 in ("P", "S") or (ch == " " and i + 1 < n and _cat(s[i + 1]) in ("P", "S")):
            j = i + 1
            while j < n and _cat(s[j]) in ("P", "S"):
                j += 1
            while j < n and s[j] in ("\r", "\n"):
                j += 1
            yield i, j
            i = j
            continue
        # 4. \s*[\r\n]+
        if ch.isspace():
            j = i
            last_nl = -1
            while j < n and s[j].isspace():
                if s[j] in ("\r", "\n"):
                    last_nl = j + 1
                j += 1
            if last_nl != -1:
                yield i, last_nl
                i = last_nl
                continue
            # 5. \s+(?!\S) or \s+
            if j < n and j - i > 1:
                yield i, j - 1
                i = j - 1
            else:
                yield i, j
                i = j
            continue
        # Fallback single char
        i += 1


class Tokenizer:
    def __init__(self, model_dir):
        tj = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
        self.vocab = dict(tj["model"]["vocab"])
        self.added = {}
        self._special_ids = set()
        for at in tj.get("added_tokens", []):
            self.vocab[at["content"]] = at["id"]
            self.added[at["content"]] = at["id"]
            if at.get("special", False):
                self._special_ids.add(at["id"])
        self.id_to_tok = {i: t for t, i in self.vocab.items()}
        self.vocab_size = max(self.id_to_tok) + 1
        self._added_ids = set(self.added.values())
        self.merges = {}
        for r, m in enumerate(tj["model"]["merges"]):
            a, b = m.split(" ", 1) if isinstance(m, str) else tuple(m)
            self.merges[(a, b)] = r
        self._bpe_cache = {}
        self.bos_id = self.added.get("<｜begin▁of▁sentence｜>", 0)
        self.eos_id = self.added.get("<｜end▁of▁sentence｜>", 1)
        self.pad_id = self.added.get("<｜▁pad▁｜>", 2)
        if self.added:
            alts = sorted(self.added.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(t) for t in alts) + ")")
        else:
            self._special_re = None

    def _bpe(self, token):
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        merges = self.merges
        while len(word) > 1:
            best_rank = 1 << 30
            best_pair = None
            for a, b in zip(word, word[1:]):
                r = merges.get((a, b))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            nxt = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    nxt.append(merged)
                    i += 2
                else:
                    nxt.append(word[i])
                    i += 1
            word = nxt
        out = tuple(word)
        if len(self._bpe_cache) >= 65536:
            self._bpe_cache.clear()
        self._bpe_cache[token] = out
        return out

    def encode(self, text, add_bos=True):
        ids = [self.bos_id] if add_bos else []
        chunks = self._special_re.split(text) if self._special_re else [text]
        for chunk in chunks:
            if not chunk:
                continue
            sid = self.added.get(chunk)
            if sid is not None:
                ids.append(sid)
                continue
            pieces = _split_isolated([chunk], _find_nums)
            pieces = _split_isolated(pieces, _find_cjk)
            pieces = _split_isolated(pieces, _find_main)
            for p in pieces:
                mapped = "".join(_B2U[b] for b in p.encode("utf-8"))
                for sub in self._bpe(mapped):
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in sub:
                            cid = self.vocab.get(ch)
                            if cid is not None:
                                ids.append(cid)
                            else:
                                raw_b = _U2B.get(ch)
                                if raw_b is not None:
                                    ids.append(self.vocab[_B2U[raw_b]])
                                else:
                                    for b in ch.encode("utf-8"):
                                        ids.append(self.vocab[_B2U[b]])
        return ids

    def decode(self, ids, skip_special=False):
        buf = bytearray()
        out = []
        special_ids = self._special_ids
        added_ids = self._added_ids
        for tid in ids:
            if skip_special and tid in special_ids:
                continue
            tok = self.id_to_tok.get(tid, "")
            if tid in added_ids:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(tok)
            else:
                for ch in tok:
                    b = _U2B.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        if buf:
                            out.append(buf.decode("utf-8", errors="replace"))
                            buf.clear()
                        out.append(ch)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def decode_single_raw(self, tid):
        """Decode one token id matching Rust tokenizers' backend.decode([tid], skip_special_tokens=False)."""
        if tid in self._added_ids:
            return self.id_to_tok[tid]
        tok = self.id_to_tok.get(tid, "")
        raw = bytearray()
        for ch in tok:
            b = _U2B.get(ch)
            if b is not None:
                raw.append(b)
            else:
                raw.extend(ch.encode("utf-8"))
        return raw.decode("utf-8", errors="replace")
