#!/usr/bin/env python3
"""Calibrate a globally balanced multilingual ds41-pop.f32 across European, African, Asian languages, chat, and code.

Reads:
  - <corpus_dir>/wiki/{europe,africa,asia}_*.txt  (balanced tokens per language & per region!)
  - <corpus_dir>/aya/aya_chat_*.jsonl             (real multilingual human chat conversations!)
  - Balanced multi-language source files (C, C++, Python, JS, TS, Java, Rust, Go, Shell, SQL, Web) for code coverage

Runs full 40-layer prefill (`CMD_PREFILL_FULL`, ced=False) across 1 or 2 Strix Halos so EVERY layer 0..39
records exact routing counts on EVERY token, then writes `ds41-pop.f32` to `--weights`.
"""
import argparse, glob, json, os, random, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models/deepseek_v41"))

from athena_dist import Link, PeerProcess, DEFAULT_PEER, DEFAULT_PORT, DEFAULT_TRANSPORT
from model import DeepSeekV41, open_gpu, CMD_PREFILL_FULL, CMD_RESET, CMD_QUIT
from chat import format_chat


CODE_LANG_GROUPS = [
    ("c", (".c", ".h")),
    ("cpp", (".cpp", ".cc", ".cxx", ".hpp", ".hh")),
    ("python", (".py",)),
    ("javascript", (".js", ".mjs", ".jsx")),
    ("typescript", (".ts", ".tsx")),
    ("java", (".java",)),
    ("rust", (".rs",)),
    ("go", (".go",)),
    ("shell", (".sh",)),
    ("sql", (".sql",)),
    ("web", (".html", ".css")),
    ("config", (".json", ".yaml", ".yml", ".toml")),
]


def gather_code_samples(max_chars=180_000):
    """Collect balanced multi-language source snippets (C, C++, Python, JS, TS, Java, Rust, Go, Shell, SQL, Web)."""
    roots = [
        *os.environ.get("ATHENA_CODE_ROOTS", "").split(os.pathsep),
        os.path.expanduser("~/dev"),
        os.path.expanduser("~/.local"),
        "/usr/include",
        "/usr/share",
        "/usr/local",
        "/opt",
        "/usr/lib64/python3.12",
        "/usr/lib64/python3.13",
    ]
    skip_dirs = {".git", "build", ".venv", "__pycache__", "node_modules", "target", "dist", ".cache", "site-packages"}
    rng = random.Random(2026)
    per_lang_budget = max_chars // max(1, len(CODE_LANG_GROUPS))
    per_lang_pieces = {}
    seen = set()

    for lang, exts in CODE_LANG_GROUPS:
        cands = []
        for r in roots:
            if not os.path.isdir(r):
                continue
            for dp, dn, fn in os.walk(r):
                dn[:] = [d for d in dn if d not in skip_dirs]
                for f in fn:
                    if os.path.splitext(f)[1].lower() not in exts:
                        continue
                    p = os.path.join(dp, f)
                    if p in seen:
                        continue
                    try:
                        sz = os.path.getsize(p)
                    except OSError:
                        continue
                    if 800 <= sz <= 2_000_000:
                        seen.add(p)
                        cands.append(p)
        rng.shuffle(cands)
        pieces = []
        tot = 0
        for p in cands:
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read(4500)
            except OSError:
                continue
            if len(txt) < 300 or "\x00" in txt:
                continue
            piece = f"# File: {os.path.basename(p)} ({lang})\n```{lang}\n{txt[:4500]}\n```\n"
            pieces.append(piece)
            tot += len(piece)
            if tot >= per_lang_budget:
                break
        # Fallback: if no files found in configured roots for this language, retry scanning from /usr/share (except node_modules)
        if not pieces and lang in ("java", "rust", "go"):
            for r in ("/usr/share", "/opt"):
                if not os.path.isdir(r):
                    continue
                for dp, dn, fn in os.walk(r):
                    dn[:] = [d for d in dn if d not in skip_dirs]
                    for f in fn:
                        if os.path.splitext(f)[1].lower() not in exts:
                            continue
                        p = os.path.join(dp, f)
                        try:
                            if 800 <= os.path.getsize(p) <= 2_000_000:
                                with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                                    txt = fh.read(4500)
                                if len(txt) >= 300 and "\x00" not in txt:
                                    pieces.append(f"# File: {os.path.basename(p)} ({lang})\n```{lang}\n{txt[:4500]}\n```\n")
                        except OSError:
                            continue
                        if sum(len(x) for x in pieces) >= per_lang_budget:
                            break
                    if sum(len(x) for x in pieces) >= per_lang_budget:
                        break
                if pieces:
                    break
        if pieces:
            per_lang_pieces[lang] = pieces

    # Round-robin across languages so any token-budget prefix stays balanced across all languages.
    out = []
    lists = list(per_lang_pieces.values())
    idx = 0
    while any(idx < len(lst) for lst in lists):
        for lst in lists:
            if idx < len(lst):
                out.append(lst[idx])
        idx += 1
    return out


def build_token_chunks(tok, corpus_dir, tokens_per_lang=1500, aya_tokens=30000, code_tokens=20000, chunk_len=512, regions=None, langs=None):
    """Build balanced `chunk_len`-token windows spanning Europe, Africa, Asia, Aya Chat, and Code.
    If `regions` is given (e.g. ['europe']), only Wikipedia files from those regions are included.
    If `langs` is given (e.g. ['en','fr']), only Wikipedia files with those language codes are included."""
    rng = random.Random(42)
    chunks = []
    stats = {"europe": 0, "africa": 0, "asia": 0, "aya": 0, "code": 0}
    lang_counts = {}

    # 1. Wikipedia per-language balanced slices across Europe, Africa, Asia
    wiki_files = sorted(glob.glob(os.path.join(corpus_dir, "wiki", "*.txt")))
    reg_set = {r.lower() for r in regions} if regions else None
    lang_set = {l.lower() for l in langs} if langs else None
    for wf in wiki_files:
        base = os.path.basename(wf)[:-4]
        region, lang = base.split("_", 1)
        if reg_set is not None and region.lower() not in reg_set:
            continue
        if lang_set is not None and lang.lower() not in lang_set:
            continue
        try:
            txt = open(wf, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(txt) < 500:
            continue
        # Sample spread slices throughout the file so topics are diverse
        arts = [a.strip() for a in txt.split("\n\n# ") if len(a.strip()) > 200]
        rng.shuffle(arts)
        buf_ids = []
        for a in arts:
            ids = tok.encode(a)
            buf_ids.extend(ids)
            if len(buf_ids) >= tokens_per_lang:
                break
        buf_ids = buf_ids[:tokens_per_lang]
        for off in range(0, len(buf_ids), chunk_len):
            sub = buf_ids[off:off + chunk_len]
            if len(sub) >= 64:
                chunks.append((f"{region}/{lang}", sub))
                stats[region] = stats.get(region, 0) + len(sub)
                lang_counts[f"{region}/{lang}"] = lang_counts.get(f"{region}/{lang}", 0) + len(sub)

    # 2. Aya multilingual chat conversations (formatted with DeepSeek chat template!)
    aya_files = sorted(glob.glob(os.path.join(corpus_dir, "aya", "*.jsonl")))
    aya_rows = []
    for af in aya_files:
        with open(af, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    aya_rows.append(json.loads(line))
                except Exception:
                    pass
    rng.shuffle(aya_rows)
    aya_buf = []
    for row in aya_rows:
        if len(aya_buf) >= aya_tokens:
            break
        conv = [
            {"role": "user", "content": row["inputs"][:1200]},
            {"role": "assistant", "content": row["targets"][:1800]},
        ]
        pstr = format_chat(conv, thinking=False)
        if isinstance(pstr, tuple):
            pstr = pstr[0]
        aya_buf.extend(tok.encode(pstr))
    for off in range(0, min(len(aya_buf), aya_tokens), chunk_len):
        sub = aya_buf[off:off + chunk_len]
        if len(sub) >= 64:
            chunks.append(("aya_chat", sub))
            stats["aya"] += len(sub)

    # 3. Code samples
    code_buf = []
    for piece in gather_code_samples():
        code_buf.extend(tok.encode(piece))
        if len(code_buf) >= code_tokens:
            break
    for off in range(0, min(len(code_buf), code_tokens), chunk_len):
        sub = code_buf[off:off + chunk_len]
        if len(sub) >= 64:
            chunks.append(("code", sub))
            stats["code"] += len(sub)

    rng.shuffle(chunks)
    return chunks, stats, lang_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--corpus", default=os.path.expanduser("~/corpora/global_multilingual"))
    ap.add_argument("--peer", default=DEFAULT_PEER)
    ap.add_argument("--port", type=int, default=7751)
    ap.add_argument("--transport", default=DEFAULT_TRANSPORT)
    ap.add_argument("--tokens-per-lang", type=int, default=1536)
    ap.add_argument("--aya-tokens", type=int, default=32768)
    ap.add_argument("--code-tokens", type=int, default=20480)
    ap.add_argument("--chunk-len", type=int, default=512)
    ap.add_argument("--cache-gb", type=float, default=96.0)
    ap.add_argument("--preload-gb", type=float, default=60.0)
    ap.add_argument("--resume-from", type=int, default=0, help="Resume from saved ds41-pop.f32 at chunk index N")
    ap.add_argument("--out", default="ds41-pop.f32", help="Output filename inside --weights (e.g. ds41-pop-eu.f32)")
    ap.add_argument("--regions", default="", help="Comma-separated wiki regions to include (e.g. europe); empty = all")
    ap.add_argument("--langs", default="", help="Comma-separated wiki language codes to include (e.g. en,fr); empty = all")
    a = ap.parse_args()
    regions = [r.strip() for r in a.regions.split(",") if r.strip()] or None
    langs = [l.strip() for l in a.langs.split(",") if l.strip()] or None

    fargs = ["--rank", "1", "--port", str(a.port), "--preload-gb", str(a.preload_gb),
             "--weights", a.weights, "--transport", a.transport, "--cache-gb", str(a.cache_gb)]
    g = open_gpu(lock=True)
    with PeerProcess(a.peer, ROOT, "models/deepseek_v41/model.py", fargs, port=a.port):
        link = Link.connect(a.peer, port=a.port, spin=True, transport=a.transport, timeout=900.0)
        try:
            m = DeepSeekV41(a.weights, g, link=link, cache_gb=a.cache_gb, preload_gb=a.preload_gb, load_weights=True)
            chunks, stats, lang_counts = build_token_chunks(
                m.tokenizer, a.corpus,
                tokens_per_lang=a.tokens_per_lang,
                aya_tokens=a.aya_tokens,
                code_tokens=a.code_tokens,
                chunk_len=a.chunk_len,
                regions=regions,
                langs=langs,
            )
            tot_planned = sum(len(c[1]) for c in chunks)
            print(f"[calibrate] {len(chunks)} chunks | {tot_planned:,} tokens across {len(lang_counts)} languages + aya + code | out={a.out}", flush=True)
            print(f"[calibrate] breakdown: {stats}", flush=True)

            out_p = os.path.join(a.weights, a.out)
            if a.resume_from > 0 and os.path.isfile(out_p):
                m._pop_accum = np.fromfile(out_p, dtype=np.float32).reshape(m.hp["n_layers"], m.hp["n_routed"]).astype(np.float64)
                done_toks = sum(len(c[1]) for c in chunks[:a.resume_from])
                print(f"[calibrate] RESUMING at chunk {a.resume_from}/{len(chunks)} ({done_toks:,d} tokens already accumulated!)", flush=True)
            else:
                m._pop_accum = np.zeros((m.hp["n_layers"], m.hp["n_routed"]), dtype=np.float64)
                done_toks = 0
            m._ensure_prefill_runner(a.chunk_len)
            t0 = time.perf_counter()
            toks_this_run = 0
            for ci in range(a.resume_from, len(chunks)):
                tag, sub = chunks[ci]
                m.reset()
                link.send_cmd(CMD_RESET)
                link.send_cmd(CMD_PREFILL_FULL, f"<{len(sub)}i", *sub)
                lg = m._pf_runner.run(sub, ced=False, capture_dspark=False)
                m.greedy_token(lg)
                done_toks += len(sub)
                toks_this_run += len(sub)
                if (ci + 1) % 5 == 0 or ci + 1 == len(chunks):
                    dt = time.perf_counter() - t0
                    rate = toks_this_run / max(dt, 1e-6)
                    eta = (tot_planned - done_toks) / max(rate, 1e-6)
                    print(f"  [{ci+1:4d}/{len(chunks)}] {done_toks:7,d}/{tot_planned:,d} toks ({rate:5.1f} tok/s, elapsed={dt:.0f}s, ETA={eta/60:.1f}m) last={tag}", flush=True)
                if (ci + 1) % 10 == 0:
                    m._pop_accum.astype(np.float32).tofile(out_p)

            pop = m._pop_accum.astype(np.float32)
            pop.tofile(out_p)
            print(f"\n[calibrate] SAVED {out_p} ({done_toks:,d} tokens across all 40 layers in {time.perf_counter()-t0:.1f}s!)", flush=True)
            for L in [0, 1, 5, 10, 20, 30, 39]:
                p = np.sort(pop[L])[::-1]
                tot = float(np.sum(p))
                nz = int(np.sum(p > 0))
                print(f"  L={L:2d}: sum={tot:9.0f} nz={nz:3d}/384 | top70%={100*np.sum(p[:268])/tot:5.1f}% top75%={100*np.sum(p[:288])/tot:5.1f}% top80%={100*np.sum(p[:307])/tot:5.1f}% top82%={100*np.sum(p[:315])/tot:5.1f}%", flush=True)
        finally:
            try:
                link.send_cmd(CMD_QUIT)
            except Exception:
                pass
            link.close()


if __name__ == "__main__":
    main()
