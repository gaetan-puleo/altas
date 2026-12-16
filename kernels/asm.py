"""q4asm: a small assembler-generator library for gfx1151 (RDNA 3.5, wave32) compute kernels.

Every GPU kernel of the q4 engine is a Python function that drives one `Kernel` object; there is no HIP source.
What the library does so the kernels do not have to:
  - prologue + `.amdhsa_kernel` descriptor + metadata (no scratch: private_segment_fixed_size is always 0),
  - kernel arguments: byte offset o of the kernarg block lives in SGPR s(4 + o / 4), loaded in as few s_loads as possible,
  - register pools (VGPR / SGPR) with phases: registers taken inside `with k.phase():` are released at its end, so the
    staging / decode temporaries of one phase alias the compute registers of the next one,
  - pending-load tracking: global loads (vmcnt) and LDS / scalar loads (lgkmcnt) are queued when issued; an instruction
    that touches a register whose load is still pending gets the exact `s_waitcnt` in front of it (derived, never typed),
  - LDS allocation, labels, counted loops (with a check that the pending loads carried around the back edge are the same),
  - timing variants: `k.knob("x")` is true when the kernel is built as a variant with that knob (Q4_VARS), the variant
    is an extra kernel `<name>_<tag>` that runs beside the real one on scratch outputs,
  - self-checks at generation time: register budget, 16-bit conversion destinations below v128, LDS size, no pending
    load left at a label or at the end, every `phase` balanced,
  - LDS stores are tracked like loads: a barrier always waits for them (a wave that reaches the barrier with a
    store still in flight lets the other waves read the old value: measured as rare run-to-run differences).
"""
import re, struct
from contextlib import contextmanager

def fbits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

class R:
    """a register range: kind 'v' or 's', first index, count"""
    __slots__ = ("kind", "i", "n")
    def __init__(self, kind, i, n=1): self.kind, self.i, self.n = kind, i, n
    def __str__(self): return f"{self.kind}{self.i}" if self.n == 1 else f"{self.kind}[{self.i}:{self.i + self.n - 1}]"
    __repr__ = __str__
    def __getitem__(self, j):
        if isinstance(j, slice):
            a, b, _ = j.indices(self.n); return R(self.kind, self.i + a, b - a)
        if j < 0: j += self.n
        assert 0 <= j < self.n, (self, j)
        return R(self.kind, self.i + j)
    def __len__(self): return self.n
    def __iter__(self): return (R(self.kind, self.i + j) for j in range(self.n))
    def idx(self): return {(self.kind, self.i + j) for j in range(self.n)}

def V(i, n=1): return R("v", i, n)
def S(i, n=1): return R("s", i, n)

_REG = re.compile(r"\b([vs])(?:(\d+)|\[(\d+):(\d+)\])")
def regs_of(text):
    out = set()
    for m in _REG.finditer(text):
        if m.group(2) is not None: out.add((m.group(1), int(m.group(2))))
        else: out |= {(m.group(1), j) for j in range(int(m.group(3)), int(m.group(4)) + 1)}
    return out

class Pool:
    def __init__(self, kind, first, limit):
        self.kind, self.first, self.limit = kind, first, limit
        self.used = set(); self.high = first; self.marks = []
    def take(self, n=1, align=1, below=None, at=None):
        lim = self.limit if below is None else min(self.limit, below)
        i = self.first if at is None else at
        while True:
            if i % align: i += align - i % align
            if i + n > lim: raise RuntimeError(f"out of {self.kind} registers ({n} wanted, align {align}, below {lim})")
            if all((i + j) not in self.used for j in range(n)): break
            if at is not None: raise RuntimeError(f"{self.kind}{at} is taken")
            i += align
        for j in range(n): self.used.add(i + j)
        self.high = max(self.high, i + n)
        for m in self.marks: m.append((i, n))
        return R(self.kind, i, n)
    def free(self, r):
        for j in range(r.n): self.used.discard(r.i + j)
        for m in self.marks:
            if (r.i, r.n) in m: m.remove((r.i, r.n))

ALL = []          # every kernel generated (in order)

# ---- ordonnanceur d instructions -------------------------------------------------------------------------------
# Mesure (sonde k_fs_*, 08/12) : une instruction vectorielle dont un operande vient d etre produit attend ; une chaine
# dependante tourne a 76 M instr-vague / ms, 2 chaines entrelacees a 136, 3 a 164, 4 ou plus a 210-220 (1 par cycle).
# schedule() reordonne donc chaque troncon en ligne droite pour qu un consommateur soit a DIST instructions au moins de
# son producteur. Aucune instruction n est ajoutee, retiree ni modifiee : seules des instructions INDEPENDANTES sont
# permutees (dependances de registres lecture / ecriture, ordre des acces memoire et des s_waitcnt conserve), donc le
# resultat est identique au bit pres.
_RMW = ("v_fmac_", "v_mac_", "v_madmk", "v_madak")
_MOD = re.compile(r"\s+(quad_perm:|row_|bank_mask:|bound_ctrl:|offset:|src0_sel|wave_)")
def _ops_regs(text):
    out = set()
    for m in re.finditer(r"\b([vs])\[(\d+):(\d+)\]|\b([vs])(\d+)\b|\b(vcc_lo|vcc_hi|exec_lo|exec_hi|vcc|exec)\b", text):
        if m.group(1): out |= {(m.group(1), i) for i in range(int(m.group(2)), int(m.group(3)) + 1)}
        elif m.group(4): out.add((m.group(4), int(m.group(5))))
        else: out.add((m.group(6)[:3] if m.group(6).startswith("vcc") else "exec", 0))
    return out
def _parse(line):
    """-> (kind, reads, writes) ; kind : 'v' registres seuls, 'm' acces memoire ou s_waitcnt, None : barriere d ordonnancement"""
    t = line.strip()
    if not t or t.startswith((";", ".")) or t.endswith(":") or not line.startswith("\t"): return None, None, None
    op, _, rest = t.partition(" ")
    if op == "s_waitcnt": return "m", set(), set()
    if not (op.startswith("v_") or op.startswith("global_") or op.startswith("ds_")): return None, None, None
    mm = _MOD.search(" " + rest)
    body = rest if not mm else (" " + rest)[:mm.start()]
    parts = [x.strip() for x in body.split(",")]
    regs = [_ops_regs(x) for x in parts]
    if op.startswith("global_store") or op.startswith("ds_store"):
        return "m", set().union(*regs), set()
    if "_co_" in op or op.startswith("v_div_scale_"):
        w = (regs[0] | regs[1]) if len(regs) >= 2 else (regs[0] if regs else set())
        r = set().union(*regs[2:]) if len(regs) > 2 else set()
    else:
        w = regs[0] if regs else set()
        r = set().union(*regs[1:]) if len(regs) > 1 else set()
    if op.startswith(_RMW) or op.endswith("_dpp"): r = r | w
    if ("exec", 0) in w: return None, None, None
    return ("m" if (op.startswith("global_") or op.startswith("ds_")) else "v"), r, w
def schedule(lines, dist=4):
    out = []; seg = []
    def flush():
        n = len(seg)
        if n < 3:
            out.extend(l for (l, _, _, _) in seg); seg.clear(); return
        order = [set() for _ in range(n)]         # predecesseurs d ordre (doivent etre places avant)
        data = [set() for _ in range(n)]          # predecesseurs de donnee (distance voulue : dist)
        lastw = {}; readers = {}; lastm = None; vm_loaded = set(); lg_loaded = set()
        for i, (l, kind, r, w) in enumerate(seg):
            if kind == "m":
                if lastm is not None: order[i].add(lastm)
                lastm = i
            for x in r:
                if x in lastw: order[i].add(lastw[x]); data[i].add(lastw[x])
                readers.setdefault(x, []).append(i)
            ls = l.strip()
            if ls.startswith("s_waitcnt"):
                waited = set()
                if "vmcnt" in ls:
                    waited |= vm_loaded
                    if "vmcnt(0)" in ls: vm_loaded.clear()
                if "lgkmcnt" in ls:
                    waited |= lg_loaded
                    if "lgkmcnt(0)" in ls: lg_loaded.clear()
                for x in waited:
                    for q in readers.get(x, ()):
                        if q != i: order[i].add(q)
                    lastw[x] = i; readers[x] = []        # les lecteurs suivants dependent de l attente
            for x in w:
                if x in lastw: order[i].add(lastw[x])
                for q in readers.get(x, []):
                    if q != i: order[i].add(q)
                lastw[x] = i; readers[x] = []
                if kind == "m":
                    if ls.startswith("global_"): vm_loaded.add(x); lg_loaded.discard(x)
                    else: lg_loaded.add(x); vm_loaded.discard(x)
                else:
                    vm_loaded.discard(x); lg_loaded.discard(x)
        succ = [[] for _ in range(n)]; npred = [len(o) for o in order]
        for i in range(n):
            for q in order[i]: succ[q].append(i)
        slot = [-1] * n
        ready = [i for i in range(n) if npred[i] == 0]
        pos = 0
        while ready:
            best = None; bk = None
            for i in ready:
                est = max([slot[q] + dist for q in data[i]] + [0])
                key = (max(est - pos, 0), i)          # d abord sans attente, puis l ordre d origine
                if bk is None or key < bk: best, bk = i, key
            ready.remove(best); slot[best] = pos; pos += 1
            out.append(seg[best][0])
            for q in succ[best]:
                npred[q] -= 1
                if npred[q] == 0: ready.append(q)
        assert pos == n
        seg.clear()
    for l in lines:
        kind, r, w = _parse(l)
        if kind is None:
            flush(); out.append(l)
        else: seg.append((l, kind, r, w))
    flush()
    assert len(out) == len(lines) and sorted(out) == sorted(lines)
    return out

class Kernel:
    def __init__(self, name, args, threads=256, knobs=(), wgid=2, doc=""):
        """args: list of (name, 'p' | 'u' | 'f' | 'r' | 'q') - pointer (8 bytes), u32, f32. wgid: number of workgroup-id SGPRs (s2, s3, s4).
        'r' / 'q': a pointer into the buffers of a ROW: the kernel adds workgroup-id z times the argument rs / qs (bytes,
        appended to the arguments) to it, so that one dispatch with a z grid of k runs the kernel on k rows at once
        (rs / qs = 0 and z = 1: the plain kernel)."""
        rowk = [k_ for (_, k_) in args if k_ in ("r", "q")]
        if rowk:
            args = list(args) + ([("rs", "u")] if "r" in rowk else []) + ([("qs", "u")] if "q" in rowk else [])
            wgid = 3
        self.name, self.threads, self.knobs, self.doc = name, threads, set(knobs), doc
        self.out = []; self.late = []
        self.nlabel = 0
        self.lds_size = 0
        self.vm = []; self.lg = []            # pending queues: lists of (set of register ids, kind)
        self.depth = 0
        self.wgid = wgid
        # kernarg layout
        off = 0; self.arg = {}; self.argdefs = []
        first_arg = 2 + wgid
        if first_arg % 4: first_arg += 4 - first_arg % 4      # s_load_b128+ want a destination aligned on 4
        self.first_arg = first_arg
        for (an, kind) in args:
            sz = 8 if kind in "prq" else 4
            if off % sz: off += sz - off % sz
            self.arg[an] = S(first_arg + off // 4, sz // 4)
            self.argdefs.append((an, kind, off))
            off += sz
        if off % 8: off += 8 - off % 8
        self.kernarg = off
        self.sp = Pool("s", first_arg + off // 4, 100)
        self.vp = Pool("v", 1, 256)
        self.tid = V(0)
        self.wgx, self.wgy, self.wgz = S(2), S(3), S(4)
        self.o("\t.text"); self.o(f"\t.globl {name}"); self.o("\t.p2align 8"); self.o(f"\t.type {name},@function"); self.o(f"{name}:")
        # load the arguments
        n = off // 4; pos = 0
        while pos < n:
            for c in (16, 8, 4, 2, 1):
                if c <= n - pos and (c < 4 or (first_arg + pos) % 4 == 0):
                    self.o(f"\ts_load_b{c * 32} {S(first_arg + pos, c)}, s[0:1], {pos * 4:#x}")
                    self.lg.append(({("s", first_arg + pos + j) for j in range(c)}, "sm"))
                    pos += c; break
        if rowk:
            for kd in ("r", "q"):
                if kd not in rowk: continue
                t = S(self.first_arg + off // 4 + (0 if kd == "r" else 1))      # a scratch SGPR above the arguments
                self.sp.used.add(t.i); self.sp.high = max(self.sp.high, t.i + 1)
                self.i("s_mul_i32", t, self.wgz, self.arg["rs" if kd == "r" else "qs"])
                for (an, kind) in args:
                    if kind == kd: self.add64(self.arg[an], self.arg[an], t)
        ALL.append(self)

    # ---- raw output
    def o(self, line): self.out.append(line)
    def comment(self, text): self.o(f"\t; {text}")
    def knob(self, name): return name in self.knobs
    def label(self, hint="L"):
        self.nlabel += 1
        return f".L{self.name}_{hint}{self.nlabel}"
    def place(self, lab, pending_ok=False):
        if not pending_ok: self.drain()
        self.o(f"{lab}:")

    # ---- registers
    def v(self, n=1, align=1, below=None, at=None): return self.vp.take(n, align, below, at)
    def s(self, n=1, align=None, at=None): return self.sp.take(n, align if align else (4 if n >= 4 else n), None, at)
    def free(self, *rs):
        for r in rs: (self.vp if r.kind == "v" else self.sp).free(r)
    @contextmanager
    def phase(self):
        mv, ms = [], []
        self.vp.marks.append(mv); self.sp.marks.append(ms); self.depth += 1
        try: yield
        finally:
            self.vp.marks.remove(mv); self.sp.marks.remove(ms); self.depth -= 1
            for (i, n) in list(mv): self.vp.free(R("v", i, n))
            for (i, n) in list(ms): self.sp.free(R("s", i, n))

    # ---- LDS
    def lds(self, nbytes, align=4):
        if self.lds_size % align: self.lds_size += align - self.lds_size % align
        o = self.lds_size; self.lds_size += nbytes
        return o

    # ---- pending loads
    def _waits(self, touched, force_all=False):
        vm = lg = None
        idx = max([i for i, (rs, _) in enumerate(self.vm) if force_all or (rs & touched)], default=-1)
        if idx >= 0:
            vm = len(self.vm) - 1 - idx
            if vm > 62:
                vm = 62
                self.vm = self.vm[-62:]
            else:
                self.vm = self.vm[idx + 1:]
        idx = max([i for i, (rs, _) in enumerate(self.lg) if force_all or (rs & touched)], default=-1)
        if force_all and self.lg: idx = len(self.lg) - 1
        if idx >= 0:
            # scalar-memory loads may return out of order: when one of them is involved, wait for everything
            if any(kind == "sm" for (_, kind) in self.lg[:idx + 1]) or any(kind == "sm" for (_, kind) in self.lg[idx + 1:]):
                lg = 0; self.lg = []
            else:
                lg = len(self.lg) - 1 - idx
                if lg > 62:
                    lg = 62
                    self.lg = self.lg[-62:]
                else:
                    self.lg = self.lg[idx + 1:]
        if vm is not None or lg is not None:
            parts = []
            if vm is not None: parts.append(f"vmcnt({vm})")
            if lg is not None: parts.append(f"lgkmcnt({lg})")
            self.o("\ts_waitcnt " + " ".join(parts))
    def need(self, *rs):
        t = set()
        for r in rs: t |= r.idx()
        self._waits(t)
    def drain(self): self._waits(set(), force_all=True)
    def pending(self): return ([frozenset(rs) for rs, _ in self.vm], [frozenset(rs) for rs, _ in self.lg])

    # ---- instructions
    def fmt(self, x):
        if isinstance(x, R): return str(x)
        if isinstance(x, float): return f"{fbits(x):#x}"
        if isinstance(x, int): return f"{x & 0xffffffff:#x}" if (x < -16 or x > 64) else str(x)
        return str(x)
    def i(self, op, *ops, mod=""):
        text = ", ".join(self.fmt(x) for x in ops)
        touched = regs_of(text)
        self._waits(touched)
        if op.startswith("v_cvt_f16") or op in ("v_fma_mixlo_f16", "v_fma_mixhi_f16"):
            d = ops[0]
            if isinstance(d, R) and d.i >= 128: raise RuntimeError(f"{self.name}: {op} needs a destination below v128, got {d}")
        self.o(f"\t{op} {text}" + (f" {mod}" if mod else ""))
    def gload(self, bits, dst, addr, base="off", off=0, mod=""):
        """global_load_b<bits> dst, addr, base [offset]; addr: VGPR offset (with an SGPR pair base) or a VGPR pair (base 'off')"""
        self._waits(regs_of(f"{addr} {base}") | dst.idx())
        assert bits == 8 or dst.n == max(1, bits // 32), (dst, bits)
        assert -4096 <= off < 4096, f'{self.name}: load offset {off} outside 13 bits'
        if self.knob("noload") : return
        m = ((" offset:%d" % off) if off else "") + ((" " + mod) if mod else "")
        self.o("\t%s %s, %s, %s%s" % ("global_load_u8" if bits == 8 else ("global_load_u16" if bits == 16 else "global_load_b%d" % bits), dst, addr, base, m))
        self.vm.append((dst.idx(), "g"))
    def gstore(self, bits, addr, src, base="off", off=0, mod=""):
        self._waits(regs_of(f"{addr} {base} {src}"))
        assert -4096 <= off < 4096
        if self.knob("nostore"): return
        m = (f" offset:{off}" if off else "") + (f" {mod}" if mod else "")
        self.o(f"\tglobal_store_b{bits} {addr}, {src}, {base}{m}")
    def dload(self, bits, dst, addr, off=0):
        self._waits(regs_of(f"{addr}") | dst.idx())
        assert 0 <= off < 65536
        self.o(f"\tds_load_b{bits} {dst}, {addr}" + (f" offset:{off}" if off else ""))
        self.lg.append((dst.idx(), "ds"))
    def dstore(self, bits, addr, src, off=0):
        self._waits(regs_of(f"{addr} {src}"))
        assert 0 <= off < 65536
        self.o(f"\tds_store_b{bits} {addr}, {src}" + (f" offset:{off}" if off else ""))
        # an LDS store is counted by lgkmcnt like a load and is not visible to the other waves before it has
        # completed: it is queued here so that barrier() (which drains) waits for it
        self.lg.append((set(), "ds"))
    def dload16(self, dst, addr, off=0):
        """ds_load_u16 : entree de table f16 (2 octets, dst = un VGPR) - moitie du debit LDS d une table f32"""
        self._waits(regs_of(f"{addr}") | dst.idx())
        assert dst.n == 1 and 0 <= off < 65536
        self.o(f"\tds_load_u16 {dst}, {addr}" + (f" offset:{off}" if off else ""))
        self.lg.append((dst.idx(), "ds"))
    def dstore16(self, addr, src, off=0):
        self._waits(regs_of(f"{addr} {src}"))
        assert 0 <= off < 65536
        self.o(f"\tds_store_b16 {addr}, {src}" + (f" offset:{off}" if off else ""))
        self.lg.append((set(), "ds"))
    def sload(self, bits, dst, base, off):
        self._waits(regs_of(f"{base} {off}") | dst.idx())
        if dst.n >= 4: assert dst.i % 4 == 0, f"s_load_b{bits} destination {dst} must be aligned on 4"
        self.o(f"\ts_load_b{bits} {dst}, {base}, {self.fmt(off) if not isinstance(off, int) else hex(off)}")
        self.lg.append((dst.idx(), "sm"))
    def barrier(self):
        if self.vm or self.lg:
            self.drain()
        if not self.knob("nobar"): self.o("\ts_barrier")
    def store_wait(self): self.o("\ts_waitcnt_vscnt null, 0x0")

    # ---- control flow
    def br(self, cond, lab):
        """cond: scc0 scc1 vccz vccnz execz execnz or '' (always)"""
        if self.vm or self.lg:      # un saut ne demande une attente QUE si des chargements sont en vol
            self.drain()
        self.o(f"\ts_cbranch_{cond} {lab}" if cond else f"\ts_branch {lab}")
    @contextmanager
    def loop(self, ctr, carry=False):
        """do { body } while (--ctr != 0). carry: loads issued in the body may still be pending at the back edge (the
        prefetch of the next iteration); the set pending at the end must then be the one pending at the start."""
        lab = self.label("loop")
        if not carry: self.drain()
        snap = self.pending()
        self.o(f"{lab}:")
        yield lab
        if not carry: self.drain()
        elif self.pending() != snap: raise RuntimeError(f"{self.name}: pending loads differ around the loop: {snap} / {self.pending()}")
        self.o(f"\ts_sub_u32 {ctr}, {ctr}, 1"); self.o(f"\ts_cmp_lg_u32 {ctr}, 0"); self.o(f"\ts_cbranch_scc1 {lab}")

    # ---- common idioms
    def lane_ids(self, lane=None, wave=None):
        """lane = tid & 31, wave = tid >> 5 (registers allocated when not given)"""
        if lane is not None: self.i("v_and_b32", lane, 31, self.tid)
        if wave is not None: self.i("v_lshrrev_b32", wave, 5, self.tid)
    def wave_id(self, s):
        """the wave's index in its workgroup, as a scalar (lane 0's thread id >> 5)"""
        self.i("v_readfirstlane_b32", s, self.tid)
        self.i("s_lshr_b32", s, s, 5)
    def add64(self, dst, a, b):
        """dst (SGPR pair) = a (pair) + b (SGPR or literal)"""
        self.i("s_add_u32", dst[0], a[0], b)
        self.i("s_addc_u32", dst[1], a[1], 0)
    def wave_sum(self, a, t, selreg=None, op="v_add_f32"):
        """a[lane] = op-reduction over the 32 lanes, a fixed tree: pairs (xor 1), (xor 2), (xor 4), (xor 8), then the
        two halves (xor 16). Every lane ends with the same value. t: one temporary; selreg: SGPR pair holding the
        identity selectors 0x76543210, 0xfedcba98 (set here when None is given through k.permsel())."""
        for m in (1, 2, 4, 8):
            self.i("v_mov_b32_dpp", t, a, mod=f"row_xmask:{m} row_mask:0xf bank_mask:0xf")
            self.i(op, a, a, t)
        sel = selreg if selreg is not None else self.permsel()
        self.i("v_permlanex16_b32", t, a, sel[0], sel[1])
        self.i(op, a, a, t)
    def wave_sum_down(self, a, t, selreg=None):
        """a[lane] = reduction __shfl_down(16), (8), (4), (2), (1) : l'ordre EXACT du noyau HIP (la moitie haute
        d'abord). Different de wave_sum (arbre xor), donc pas interchangeable au bit pres."""
        sel = selreg if selreg is not None else self.permsel()
        self.i("v_permlanex16_b32", t, a, sel[0], sel[1])
        self.i("v_add_f32", a, a, t)
        for m in (8, 4, 2, 1):
            self.i("v_mov_b32_dpp", t, a, mod=f"row_shl:{m} row_mask:0xf bank_mask:0xf")
            self.i("v_add_f32", a, a, t)
    def permsel(self):
        if not hasattr(self, "_permsel"):
            self._permsel = self.s(2)
            self.i("s_mov_b32", self._permsel[0], 0x76543210)
            self.i("s_mov_b32", self._permsel[1], 0xfedcba98)
        return self._permsel
    def round_bf16(self, d, x, t):
        """d = x rounded to the nearest bf16 (ties to even), kept as f32 bits. t: temporary. Finite inputs."""
        self.i("v_bfe_u32", t, x, 16, 1)
        self.i("v_add_nc_u32", t, 0x7fff, t)
        self.i("v_add_nc_u32", d, x, t)
        self.i("v_and_b32", d, 0xffff0000, d)

    # ---- end
    def end(self):
        self.o("\ts_endpgm")
        if self.knob("sched") and not self.knob("nosched"): self.out = schedule(self.out)
        self.out.extend(self.late)
        if self.depth: raise RuntimeError(f"{self.name}: unbalanced phase")
        if self.lds_size > 65536: raise RuntimeError(f"{self.name}: LDS {self.lds_size} > 64 KB")
        nv, ns = self.vp.high, max(self.sp.high, self.first_arg + self.kernarg // 4)
        self.nv, self.ns = nv, ns
        n = self.name
        self.o(f".Lfunc_end_{n}:"); self.o(f"\t.size {n}, .Lfunc_end_{n}-{n}"); self.o("")
        self.o("\t.rodata"); self.o("\t.p2align 6"); self.o(f"\t.amdhsa_kernel {n}")
        lds = self.lds_size
        for kn in self.knobs:
            if kn.startswith("lds="): lds = int(kn[4:])          # timing variant: declared LDS size
        self.lds_decl = lds
        props = [("group_segment_fixed_size", lds), ("private_segment_fixed_size", 0), ("kernarg_size", self.kernarg),
                 ("user_sgpr_count", 2), ("user_sgpr_kernarg_segment_ptr", 1), ("wavefront_size32", 1)]
        for j, ax in enumerate("xyz"[:self.wgid]): props.append((f"system_sgpr_workgroup_id_{ax}", 1))
        for ax in "xyz"[self.wgid:]: props.append((f"system_sgpr_workgroup_id_{ax}", 0))
        props += [("system_vgpr_workitem_id", 0), ("next_free_vgpr", nv), ("next_free_sgpr", ns), ("reserve_vcc", 1),
                  ("float_denorm_mode_32", 3), ("float_denorm_mode_16_64", 3), ("float_round_mode_32", 0),
                  ("ieee_mode", 0), ("dx10_clamp", 0),
                  ("workgroup_processor_mode", 1), ("memory_ordered", 1), ("forward_progress", 1)]
        for kk, vv in props: self.o(f"\t\t.amdhsa_{kk} {vv}")
        self.o("\t.end_amdhsa_kernel"); self.o("")
        return self

    def meta(self):
        m = "  - .args:\n"
        for (an, kind, off) in self.argdefs:
            if kind in "prq": m += f"      - .address_space: global\n        .offset: {off}\n        .size: 8\n        .value_kind: global_buffer\n"
            else: m += f"      - .offset: {off}\n        .size: 4\n        .value_kind: by_value\n"
        return m + f"""    .group_segment_fixed_size: {self.lds_decl}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {self.kernarg}
    .max_flat_workgroup_size: {self.threads}
    .name: {self.name}
    .private_segment_fixed_size: 0
    .sgpr_count: {self.ns}
    .symbol: {self.name}.kd
    .vgpr_count: {self.nv}
    .wavefront_size: 32
    .workgroup_processor_mode: 1
"""
    def cstruct(self):
        """the C view of the kernel arguments"""
        f = []
        pos = 0
        for (an, kind, off) in self.argdefs:
            if off != pos: f.append(f"uint32_t _pad{pos};")
            f.append({"p": f"void *{an};", "r": f"void *{an};", "q": f"void *{an};", "u": f"uint32_t {an};", "f": f"float {an};"}[kind])
            pos = off + (8 if kind in "prq" else 4)
        if pos != self.kernarg: f.append(f"uint32_t _pad{pos};")
        return f"typedef struct {{ {' '.join(f)} }} a_{self.name};   // {self.threads} threads, LDS {self.lds_size}, {self.nv} VGPRs"

def emit(path_s, path_h):
    text = []
    for k in ALL: text.extend(k.out)
    text.append("\t.amdgpu_metadata"); text.append("---"); text.append("amdhsa.kernels:")
    body = "".join(k.meta() for k in ALL)
    text.append(body + "amdhsa.target: amdgcn-amd-amdhsa--gfx1151\namdhsa.version:\n  - 1\n  - 2\n...")
    text.append("\t.end_amdgpu_metadata")
    s = "\n".join(text) + "\n"
    if "private_segment_fixed_size 0" not in s or re.search(r"private_segment_fixed_size [1-9]", s): raise RuntimeError("scratch")
    open(path_s, "w").write(s)
    h = ["// generated by engine/q4asm/gen.py - kernel argument blocks", "#pragma once", "#include <stdint.h>"]
    for k in ALL:
        if k.doc: h.append("// " + k.doc.strip().replace("\n", "\n// "))
        h.append(k.cstruct())
        h.append(f"#define T_{k.name} {k.threads}")
    h.append("#define Q4_KERNELS(X) " + " ".join(f"X({k.name})" for k in ALL))
    open(path_h, "w").write("\n".join(h) + "\n")
