#!/usr/bin/env python3
"""One-shot reproducible repack pipeline for DeepSeek-V4.1-Flash.

Redoes every lossless repack artifact from the ORIGINAL safetensors checkpoint, in order:
  1. Engram lossless 1-bit packed scale caches  -> <out>/repack_v2/engram_scales_l{L}.npz
  2. Expert repack v2 (weights contiguous + E8M0 scale compression) for the requested rank(s)
     -> <out>/repack_v2/rank{R}_experts.bin (+ .idx.json)
  3. Optional compact slim weights (removes duplicate main experts; keeps engram files intact)
     -> <weights>/slim-*.safetensors + <weights>/slim.index.json (not applied automatically)

The input `--weights` directory is READ-ONLY: all repacked artifacts are written under the
separate output directory `--out` (default: `<weights>-repacked`), mirroring the runtime layout:
    <out>/repack_v2/engram_scales_l{L}.npz
    <out>/repack_v2/rank{R}_experts.bin (+ .idx.json)
Example from original weights before splitting the model across the 2 nodes:
    python tools/repack_all.py --weights /path/to/DeepSeek-V4.1-Flash-1214 \
        --out /path/to/DeepSeek-V4.1-Flash-1214-repacked --ranks 0,1
Or only a node's own rank:
    python tools/repack_all.py --weights /path/to/DeepSeek-V4.1-Flash-1214 \
        --out /path/to/DeepSeek-V4.1-Flash-1214-repacked --ranks 0
Ownership env (ATHENA_OWNERS_MAP, ATHENA_HOT_FRAC, ATHENA_HOT_R0_RATIO,
ATHENA_COLD_R0_RATIO) must match the runtime configuration.
"""
import argparse, json, os, re, shutil, struct, subprocess, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models", "deepseek_v41"))


def run(cmd, log_path=None, env=None):
    print(f"\n[repack_all] $ {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    if log_path:
        with open(log_path, "w") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        # show tail
        tail = open(log_path).read().splitlines()[-8:]
        for line in tail:
            print("  " + line, flush=True)
    else:
        r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"[repack_all] FAILED rc={r.returncode}: {' '.join(cmd)}")
    print(f"[repack_all] done in {time.time()-t0:.1f}s", flush=True)


def load_idx(weights):
    return json.load(open(os.path.join(weights, "model.safetensors.index.json")))["weight_map"]


def verify_engram(weights, repack_dir, layers):
    from engram_cache import EngramScaleTable
    wmap = load_idx(weights)
    hdrs = {}
    rng = np.random.default_rng(20261216)
    for L in layers:
        name = f"layers.{L}.engram.embed.scale"
        fname = wmap[name]
        if fname not in hdrs:
            with open(os.path.join(weights, fname), "rb") as fp:
                hl = struct.unpack("<Q", fp.read(8))[0]
                hdrs[fname] = (json.loads(fp.read(hl)), 8 + hl)
        h, base = hdrs[fname]
        info = h[name]
        lo, hi = info["data_offsets"]
        n = int(info["shape"][0])
        cache_p = os.path.join(repack_dir, f"engram_scales_l{L}.npz")
        tab = EngramScaleTable.load_npz(cache_p, n)
        # sample including exception rows
        src_f = open(os.path.join(weights, fname), "rb")
        src_f.seek(base + lo + int(rng.integers(0, n)) * 8)
        rows = rng.integers(0, n, size=2000, dtype=np.int64)
        pos = 0
        if tab.exc_ids.size:
            k = min(16, tab.exc_ids.size); rows[pos:pos + k] = tab.exc_ids[:k]; pos += k
        if getattr(tab, "raw_ids", None) is not None and tab.raw_ids.size:
            k = min(16, tab.raw_ids.size); rows[pos:pos + k] = tab.raw_ids[:k]; pos += k
        ref = bytearray()
        for r in rows:
            src_f.seek(base + lo + int(r) * 8)
            ref += src_f.read(8)
        src_f.close()
        ref = np.frombuffer(bytes(ref), dtype=np.uint8).reshape(len(rows), 8)
        got = tab[rows]
        if not np.array_equal(got, ref):
            raise SystemExit(f"[repack_all] engines scale verify FAILED layer {L}")
        print(f"[repack_all] verify engram scales L{L}: OK ({len(rows)} rows, {tab.bits}-bit, "
              f"{tab.exc_ids.size} exceptions, {tab.nbytes/1e6:.0f} MB RAM)", flush=True)
        del tab


def verify_experts(weights, repack_dir, rank, owners_map):
    from repack_codec import decode_scales_into
    from ssd_opt import load_owners_asym
    idx_p = os.path.join(repack_dir, f"rank{rank}_experts.bin.idx.json")
    bin_p = os.path.join(repack_dir, f"rank{rank}_experts.bin")
    d = json.load(open(idx_p))
    if int(d.get("version", 0)) != 2 or d.get("layout") != "weights_first_compressed_scales":
        raise SystemExit(f"[repack_all] bad v2 manifest {idx_p}")
    wb = int(d["weights_bytes"])
    wmap = load_idx(weights)
    cfg = json.load(open(os.path.join(weights, "config.json")))
    t = cfg.get("text_config", cfg)
    nl, nr = int(t["num_hidden_layers"]), int(t["n_routed_experts"])
    own, label = load_owners_asym(weights, nl, nr)
    pred = {(L, e) for L in range(nl) for e in range(nr) if int(own[L, e]) == rank}
    keys = {(int(L), int(e)) for L, e, _, _ in d["experts"]}
    if keys != pred:
        raise SystemExit(f"[repack_all] rank {rank} ownership mismatch missing={len(pred-keys)} extra={len(keys-pred)} ({label})")
    hdr_cache = {}

    def src_meta(name):
        f = wmap[name]
        if f not in hdr_cache:
            with open(os.path.join(weights, f), "rb") as fp:
                hl = struct.unpack("<Q", fp.read(8))[0]
                hdr_cache[f] = (json.loads(fp.read(hl)), 8 + hl)
        h, base = hdr_cache[f]
        lo, hi = h[name]["data_offsets"]
        return os.path.join(weights, f), base + lo, hi - lo

    def read_src(L, e, tn):
        path, off, n = src_meta(f"layers.{L}.ffn.experts.{e}.{tn}")
        with open(path, "rb") as fp:
            fp.seek(off)
            return fp.read(n)

    W, S = 5898240, 368640
    entries = d["experts"]
    rng = np.random.default_rng(1234 + rank)
    sample = [entries[int(i)] for i in rng.integers(0, len(entries), size=min(12, len(entries)))]
    # force some layer-38 outliers if present
    layer38 = [x for x in entries if int(x[0]) == 38][:2]
    for x in layer38:
        if x not in sample:
            sample.append(x)
    f = open(bin_p, "rb")
    for L, e, off, sl in sample:
        L, e, off, sl = int(L), int(e), int(off), int(sl)
        f.seek(off)
        rec_w = f.read(wb)
        f.seek(off + wb)
        blob = f.read(sl)
        if len(rec_w) != wb or len(blob) != sl:
            raise SystemExit(f"[repack_all] short read L={L} e={e}")
        slot = np.empty(3 * (W + S), dtype=np.uint8)
        wv = [slot[0:W], slot[W:2 * W], slot[2 * W:3 * W]]
        sv = [slot[3 * W:3 * W + S], slot[3 * W + S:3 * W + 2 * S], slot[3 * W + 2 * S:3 * W + 3 * S]]
        slot[:wb] = np.frombuffer(rec_w, dtype=np.uint8)
        decode_scales_into(blob, sv)
        for tn, arr in zip(("w1.weight", "w3.weight", "w2.weight"), wv):
            if arr.tobytes() != read_src(L, e, tn):
                raise SystemExit(f"[repack_all] weight verify FAILED L={L} e={e} {tn}")
        for tn, arr in zip(("w1.scale", "w3.scale", "w2.scale"), sv):
            if arr.tobytes() != read_src(L, e, tn):
                raise SystemExit(f"[repack_all] scale verify FAILED L={L} e={e} {tn}")
    f.close()
    print(f"[repack_all] verify experts rank {rank}: OK ({len(sample)} experts bit-exact, {len(keys)}/{len(keys)} owned)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="original full safetensors checkpoint dir (read-only)")
    ap.add_argument("--out", default="", help="output dir for repacked weights (default: <weights>-repacked)")
    ap.add_argument("--ranks", default="0,1", help="comma-separated expert rank stores to build (default: 0,1)")
    ap.add_argument("--owners-map", default=os.environ.get("ATHENA_OWNERS_MAP", "ds41-pop.f32"))
    ap.add_argument("--hot-frac", type=float, default=None, help="override ATHENA_HOT_FRAC (default 0.80)")
    ap.add_argument("--hot-r0-ratio", type=float, default=None, help="override ATHENA_HOT_R0_RATIO (default 0.50)")
    ap.add_argument("--cold-r0-ratio", type=float, default=None, help="override ATHENA_COLD_R0_RATIO (default 0.50; prod uses 0.65)")
    ap.add_argument("--skip-engram", action="store_true")
    ap.add_argument("--skip-experts", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--with-slim", action="store_true",
                    help="also build compact slim-*.safetensors + slim.index.json (not applied)")
    ap.add_argument("--cleanup-v1", action="store_true", help="delete obsolete <weights>/repack v1 store")
    ap.add_argument("--limit", type=int, default=0, help="debug: limit owned experts per rank")
    a = ap.parse_args()
    weights = os.path.abspath(a.weights)
    out_root = os.path.abspath(a.out) if a.out else (weights.rstrip("/") + "-repacked")
    if out_root == weights:
        raise SystemExit("[repack_all] --out must be a separate directory from --weights (input is read-only)")
    repack_dir = os.path.join(out_root, "repack_v2")
    os.makedirs(repack_dir, exist_ok=True)
    os.environ["ATHENA_OWNERS_MAP"] = a.owners_map
    if a.hot_frac is not None: os.environ["ATHENA_HOT_FRAC"] = str(a.hot_frac)
    if a.hot_r0_ratio is not None: os.environ["ATHENA_HOT_R0_RATIO"] = str(a.hot_r0_ratio)
    if a.cold_r0_ratio is not None: os.environ["ATHENA_COLD_R0_RATIO"] = str(a.cold_r0_ratio)
    ranks = [int(x) for x in a.ranks.split(",") if x.strip() != ""]
    for r in ranks:
        if r not in (0, 1):
            raise SystemExit(f"bad rank {r}")

    cfg = json.load(open(os.path.join(weights, "config.json")))
    t = cfg.get("text_config", cfg)
    # Preflight: require original full index (experts not slimmed), source tools.
    wmap = load_idx(weights)
    if "layers.0.ffn.experts.0.w1.weight" not in wmap:
        raise SystemExit("[repack_all] main experts absent from model.safetensors.index.json; "
                         "restore the original full index first (e.g. .fullbak)")
    pop_p = os.path.join(weights, a.owners_map)
    if not os.path.isfile(pop_p):
        raise SystemExit(f"[repack_all] missing owners map {pop_p}")
    free = shutil.disk_usage(out_root).free
    est = 145e9 * len(ranks) + 1.6e9
    from ssd_opt import load_owners_asym
    _, owner_label = load_owners_asym(weights, int(t["num_hidden_layers"]), int(t["n_routed_experts"]))
    print(f"[repack_all] checkpoint={weights} out={out_root} ranks={ranks} owners={owner_label} "
          f"free={free/1e9:.0f} GB est_need~{est/1e9:.0f} GB", flush=True)
    if free < est:
        print("[repack_all] WARNING: low disk space for selected ranks", flush=True)

    engram_layers = list(t["engram_layer_ids"])

    if not a.skip_engram:
        run([sys.executable, os.path.join(TOOLS, "repack_engram_scales.py"),
             "--weights", weights, "--out-dir", repack_dir], log_path="/tmp/repack_all_engram.log")
        if not a.skip_verify:
            verify_engram(weights, repack_dir, engram_layers)

    if not a.skip_experts:
        for rank in ranks:
            cmd = [sys.executable, os.path.join(TOOLS, "repack_experts.py"),
                   "--weights", weights, "--rank", str(rank),
                   "--owners-map", a.owners_map, "--out-dir", repack_dir, "--atomic"]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            run(cmd, log_path=f"/tmp/repack_all_rank{rank}.log")
            if not a.skip_verify:
                verify_experts(weights, repack_dir, rank, a.owners_map)

    if a.with_slim:
        run([sys.executable, os.path.join(TOOLS, "slim_weights.py"), "--weights", weights,
             "--out-dir", out_root, "--verify"], log_path="/tmp/repack_all_slim.log")
        print(f"[repack_all] slim.* generated in {out_root} (NOT applied; references original engram files)", flush=True)

    if a.cleanup_v1:
        v1 = os.path.join(weights, "repack")
        if os.path.isdir(v1):
            shutil.rmtree(v1)
            print(f"[repack_all] removed obsolete v1 store {v1}", flush=True)

    manifest = {
        "source_weights": weights,
        "out_dir": out_root,
        "ranks": ranks,
        "owners_map": a.owners_map,
        "hot_frac": float(os.environ.get("ATHENA_HOT_FRAC", "0.80")),
        "hot_r0_ratio": float(os.environ.get("ATHENA_HOT_R0_RATIO", "0.50")),
        "cold_r0_ratio": float(os.environ.get("ATHENA_COLD_R0_RATIO", "0.50")),
        "engram_layers": engram_layers,
        "with_slim": bool(a.with_slim),
        "slim_applied": False,
    }
    with open(os.path.join(repack_dir, "repack_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("\n[repack_all] ALL DONE. Artifacts:", flush=True)
    for rank in ranks:
        for f in (f"rank{rank}_experts.bin", f"rank{rank}_experts.bin.idx.json"):
            p = os.path.join(repack_dir, f)
            if os.path.isfile(p):
                print(f"  {p}  ({os.path.getsize(p)/1e9:.2f} GB)", flush=True)
    for L in engram_layers:
        p = os.path.join(repack_dir, f"engram_scales_l{L}.npz")
        if os.path.isfile(p):
            print(f"  {p}  ({os.path.getsize(p)/1e6:.0f} MB)", flush=True)
    print("\nEach node needs its own rank store + the shared engram caches under <weights>/repack_v2/.\n"
          "Originals were NOT modified/deleted.", flush=True)


if __name__ == "__main__":
    main()
