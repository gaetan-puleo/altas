#!/usr/bin/env python3
"""athena_kfd — 100% pure-Python /dev/kfd runtime for AMD Strix Halo (gfx1151).

No C code, no HIP, no ROCm at run time. Talks directly to /dev/kfd and /dev/dri/renderD*
using Linux ioctls, mmap, ELF64 .hsaco loading, and gfx1151 PM4 compute packets.
"""
import ctypes, errno, fcntl, os, re, struct, sys, time
import numpy as np

# ---- Linux mmap constants ----------------------------------------------------------------
PROT_NONE, PROT_READ, PROT_WRITE = 0x0, 0x1, 0x2
MAP_SHARED, MAP_PRIVATE, MAP_FIXED, MAP_ANON, MAP_NORESERVE = 0x01, 0x02, 0x10, 0x20, 0x4000
MAP_FAILED = ctypes.c_void_p(-1).value

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
_libc.mmap.restype = ctypes.c_void_p
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munmap.restype = ctypes.c_int

# ---- KFD ioctls & flags (Linux AMDKFD ABI) -----------------------------------------------
IOC_GET_VERSION           = 0x80084b01
IOC_CREATE_QUEUE          = 0xc0604b02
IOC_DESTROY_QUEUE         = 0xc0084b03
IOC_ACQUIRE_VM            = 0x40084b15
IOC_RUNTIME_ENABLE        = 0xc0104b25
IOC_ALLOC_MEMORY_OF_GPU   = 0xc0284b16
IOC_FREE_MEMORY_OF_GPU    = 0x40084b17
IOC_MAP_MEMORY_TO_GPU     = 0xc0184b18
IOC_UNMAP_MEMORY_FROM_GPU = 0xc0184b19

FLAG_VRAM          = 0x00000001
FLAG_GTT           = 0x00000002
FLAG_USERPTR       = 0x00000004
FLAG_WRITABLE      = 0x80000000
FLAG_EXECUTABLE    = 0x40000000
FLAG_PUBLIC        = 0x20000000
FLAG_NO_SUBSTITUTE = 0x10000000
FLAG_COHERENT      = 0x04000000
FLAG_UNCACHED      = 0x02000000

MEM_CACHED, MEM_UNCACHED, MEM_VRAM = 0, 1, 2
PAGE, HUGE = 4096, 2 << 20
RING_BYTES = 1 << 20
KARG_BYTES = 64 << 20

# ---- gfx1151 PM4 & hardware constants ----------------------------------------------------
GFX1151_TARGET_VERSION = 110501
GFX1151_CU = 40
GFX1151_LDS_BYTES = 65536
GPU_TICKS_PER_US = 100.0

def pkt3(op, n):
    return (3 << 30) | ((op & 0xff) << 8) | ((n & 0x3fff) << 16)

PKT3_NOP             = 0x10
PKT3_DISPATCH_DIRECT = 0x15
PKT3_INDIRECT_BUFFER = 0x3f
IB_VALID             = 1 << 23
GRAPH_IB_BYTES       = 2 << 20
GRAPH_KARG_BYTES     = 32 << 20
PKT3_COPY_DATA       = 0x40
PKT3_EVENT_WRITE     = 0x46
PKT3_RELEASE_MEM     = 0x49
PKT3_ACQUIRE_MEM     = 0x58
PKT3_SET_SH_REG      = 0x76
SH_REG_BASE          = 0x2c00

R_COMPUTE_START_X         = 0x2e04
R_COMPUTE_PGM_LO          = 0x2e0c
R_COMPUTE_PGM_RSRC1       = 0x2e12
R_COMPUTE_RESOURCE_LIMITS = 0x2e15
R_COMPUTE_RESTART_X       = 0x2e1b
R_COMPUTE_PGM_RSRC3       = 0x2e28
R_COMPUTE_USER_DATA_0     = 0x2e40

DISPATCH_INIT_W32 = (1 << 0) | (1 << 2) | (1 << 15)
RSRC1_PRIV        = 1 << 20

EV_CS_PARTIAL_FLUSH       = 7
EV_CACHE_FLUSH_AND_INV_TS = 20
EV_INDEX_PARTIAL_FLUSH    = 4
EV_INDEX_END_OF_PIPE      = 5

RM_GCR_ALL = (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 20) | (1 << 21) | (1 << 22)
AM_READ_INV = (1 << 7) | (1 << 8) | (1 << 9) | (1 << 5) | (1 << 4)
AM_BARRIER_INV = (1 << 7) | (1 << 8) | (1 << 9)
AM_CODE_INV = (1 << 0) | (1 << 14) | (1 << 15)

KCP_BAD = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 11)
KCP_DISPATCH_PTR = 1 << 1
KCP_KERNARG_PTR  = 1 << 3
KCP_WAVE32       = 1 << 10

def rup(x, align):
    return (x + align - 1) & ~(align - 1)

def _ioctl(fd, req, buf):
    while True:
        try:
            fcntl.ioctl(fd, req, buf, True)
            return
        except OSError as e:
            if e.errno in (errno.EINTR, errno.EAGAIN):
                continue
            raise

def _reserve_va(size, align):
    p = _libc.mmap(None, size + align, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0)
    if p == MAP_FAILED:
        raise MemoryError("mmap PROT_NONE failed")
    a = rup(p, align)
    if a > p:
        _libc.munmap(p, a - p)
    tail = (p + size + align) - (a + size)
    if tail:
        _libc.munmap(a + size, tail)
    return a


class Kernel:
    __slots__ = ("name", "pgm", "pgm_lo", "pgm_hi", "rsrc1", "rsrc2", "rsrc2_eff", "rsrc3", "lds", "kernarg_size", "kcp")
    def __init__(self, name, pgm, rsrc1, rsrc2, rsrc3, lds, kernarg_size, kcp):
        self.name = name
        self.pgm = pgm
        self.pgm_lo = (pgm >> 8) & 0xffffffff
        self.pgm_hi = (pgm >> 40) & 0xffffffff
        self.rsrc1 = rsrc1
        self.rsrc2 = rsrc2
        self.rsrc2_eff = rsrc2 | (((lds + 511) // 512 if lds else 0) << 15)
        self.rsrc3 = rsrc3
        self.lds = lds
        self.kernarg_size = kernarg_size
        self.kcp = kcp


def parse_table(path):
    """Parse tools/kernel-table.py header -> {name: (kernarg_size, [(offset, size, kind), ...])}."""
    txt = open(path).read()
    args = {}
    for m in re.finditer(r"static const AthArg a_(\w+)\[\] = \{(.*?)\};", txt, re.S):
        args[m.group(1)] = [
            (int(o), int(sz), int(k))
            for o, sz, k in re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", m.group(2))
        ]
    tab = {}
    for m in re.finditer(r'\{"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(nullptr|a_\w+)\}', txt):
        name, karg, _, _, arr = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
        tab[name] = (karg, args.get(arr[2:], []) if arr != "nullptr" else [])
    return tab


class Graph:
    __slots__ = ("ib_va", "ib_sz", "ib_h", "karg_va", "karg_sz", "karg_h", "dw", "koff", "ib")
    def __init__(self, ib_va, ib_sz, ib_h, karg_va, karg_sz, karg_h):
        self.ib_va, self.ib_sz, self.ib_h = ib_va, ib_sz, ib_h
        self.karg_va, self.karg_sz, self.karg_h = karg_va, karg_sz, karg_h
        self.dw = 0
        self.koff = 0
        self.ib = (ctypes.c_uint32 * (ib_sz // 4)).from_address(ib_va)


class Gpu:
    """Pure-Python /dev/kfd GPU device + compute queue for Strix Halo (gfx1151)."""

    def __init__(self, hsaco=None, table=None, lock=True):
        self._lockf = None
        self.kfd = -1
        self.drm = -1
        self.queue_id = None
        self._db_page = None
        self._bufs = []       # list of (ptr, size, handle)
        self._va_map = {}     # va -> (size, handle) for explicit free()
        self._gtt_paths = None
        self.kernels = {}     # name -> Kernel
        self.kt = {}          # name -> (kernarg_size, [(off, sz, kind), ...])
        self._kpack = {}      # name -> (kernarg_size, struct.Struct, masks)
        self._kabuf = bytearray(256)
        self.code_dirty = False
        try:
            if lock:
                lock_path = os.environ.get("ATHENA_LOCK", os.path.expanduser("~/gpu.lock"))
                self._lockf = open(lock_path, "w")
                fcntl.flock(self._lockf, fcntl.LOCK_EX)
            self._open_device()
            self._create_queue()
            self._ts = self.alloc(2, np.uint64, MEM_UNCACHED)
            if hsaco:
                self.load(hsaco, table)
        except Exception:
            self.release()
            raise

    # ---- device open ---------------------------------------------------------------------
    def _open_device(self):
        props = None
        node = None
        for i in range(16):
            p = f"/sys/class/kfd/kfd/topology/nodes/{i}/properties"
            if not os.path.exists(p):
                break
            d = {}
            for line in open(p):
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    d[parts[0]] = int(parts[1])
            if d.get("gfx_target_version") == GFX1151_TARGET_VERSION:
                props, node = d, i
                break
        if props is None:
            raise RuntimeError("no gfx1151 (Strix Halo) GPU found")
        if props["simd_count"] // props["simd_per_cu"] != GFX1151_CU:
            raise RuntimeError("unexpected CU count")
        self.cwsr_size = props["cwsr_size"]
        self.ctl_stack_size = props["ctl_stack_size"]
        waves = props["simd_count"] * props["max_waves_per_simd"]
        self.debug_mem = rup(waves * 32, 64)
        self.gpu_id = int(open(f"/sys/class/kfd/kfd/topology/nodes/{node}/gpu_id").read().strip())

        self.kfd = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
        self.drm = os.open(f"/dev/dri/renderD{props['drm_render_minor']}", os.O_RDWR | os.O_CLOEXEC)

        ver = bytearray(8)
        _ioctl(self.kfd, IOC_GET_VERSION, ver)
        maj, mn = struct.unpack("<II", ver)
        if maj != 1 or mn < 14:
            raise RuntimeError(f"unsupported KFD version {maj}.{mn}")

        _ioctl(self.kfd, IOC_ACQUIRE_VM, bytearray(struct.pack("<II", self.drm, self.gpu_id)))
        try:
            _ioctl(self.kfd, IOC_RUNTIME_ENABLE, bytearray(16))
        except OSError:
            pass

    # ---- GPU memory ----------------------------------------------------------------------
    def _alloc_raw(self, size, kind=MEM_CACHED):
        if size <= 0:
            raise ValueError(f"GPU allocation size must be > 0 (got {size})")
        size = rup(size, PAGE)
        va = _reserve_va(size, HUGE if size >= HUGE else PAGE)
        flags = (FLAG_VRAM if kind == MEM_VRAM else FLAG_GTT) | FLAG_WRITABLE | FLAG_EXECUTABLE | FLAG_NO_SUBSTITUTE | FLAG_PUBLIC
        if kind == MEM_UNCACHED:
            flags |= FLAG_COHERENT | FLAG_UNCACHED
        arg = bytearray(struct.pack("<QQQQII", va, size, 0, 0, self.gpu_id, flags))
        try:
            _ioctl(self.kfd, IOC_ALLOC_MEMORY_OF_GPU, arg)
        except Exception:
            _libc.munmap(va, size)
            raise
        _, _, handle, mmap_off, _, _ = struct.unpack("<QQQQII", arg)
        try:
            mapped = _libc.mmap(va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, self.drm, mmap_off)
            if mapped != va:
                raise OSError(ctypes.get_errno(), "mmap GTT failed")
            gpu_ids = (ctypes.c_uint32 * 1)(self.gpu_id)
            marg = bytearray(struct.pack("<QQII", handle, ctypes.addressof(gpu_ids), 1, 0))
            _ioctl(self.kfd, IOC_MAP_MEMORY_TO_GPU, marg)
        except Exception:
            try:
                _ioctl(self.kfd, IOC_FREE_MEMORY_OF_GPU, bytearray(struct.pack("<Q", handle)))
            except OSError:
                pass
            _libc.munmap(va, size)
            raise
        self._bufs.append((va, size, handle))
        self._va_map[va] = (size, handle)
        return va, size, handle

    def _free_raw(self, va, size, handle):
        gpu_ids = (ctypes.c_uint32 * 1)(self.gpu_id)
        uarg = bytearray(struct.pack("<QQII", handle, ctypes.addressof(gpu_ids), 1, 0))
        try:
            _ioctl(self.kfd, IOC_UNMAP_MEMORY_FROM_GPU, uarg)
        except OSError:
            pass
        try:
            _ioctl(self.kfd, IOC_FREE_MEMORY_OF_GPU, bytearray(struct.pack("<Q", handle)))
        except OSError:
            pass
        if size:
            _libc.munmap(va, size)

    def free(self, arr_or_va):
        """Explicitly unmap and release a GPU allocation created by alloc()/alloc_guarded()."""
        if arr_or_va is None:
            return False
        va = arr_or_va.ctypes.data if hasattr(arr_or_va, "ctypes") else int(arr_or_va)
        entry = self._va_map.pop(va, None)
        if entry is None:
            return False
        size, handle = entry
        try:
            self._bufs.remove((va, size, handle))
        except ValueError:
            pass
        self._free_raw(va, size, handle)
        return True

    def mem_free_bytes(self):
        """Return conservative available RAM/GTT headroom in bytes (min of MemAvailable and GTT free)."""
        avail = None
        try:
            with open("/proc/meminfo", "r") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        if self._gtt_paths is None:
            self._gtt_paths = ()
            try:
                for name in sorted(os.listdir("/sys/class/drm")):
                    if not name.startswith("card") or "-" in name:
                        continue
                    dev = f"/sys/class/drm/{name}/device"
                    pt = f"{dev}/mem_info_gtt_total"
                    pu = f"{dev}/mem_info_gtt_used"
                    if os.path.exists(pt) and os.path.exists(pu):
                        self._gtt_paths = (pt, pu)
                        break
            except OSError:
                pass
        if self._gtt_paths:
            try:
                tot = int(open(self._gtt_paths[0]).read().strip())
                used = int(open(self._gtt_paths[1]).read().strip())
                gtt_free = max(0, tot - used)
                avail = gtt_free if avail is None else min(avail, gtt_free)
            except OSError:
                pass
        return avail

    def alloc(self, shape, dtype=np.float32, kind=MEM_CACHED):
        """Allocate shared CPU/GPU memory and return a zeroed NumPy array view."""
        if isinstance(shape, int):
            shape = (shape,)
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        trace_dir = os.environ.get("ATHENA_MEM_TRACE_DIR")
        if trace_dir and nbytes >= (1 << 20):
            try:
                import sys as _sys
                f = _sys._getframe(1)
                while f is not None and os.path.basename(f.f_code.co_filename) == "athena_kfd.py":
                    f = f.f_back
                where = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}" if f else "?"
                with open(os.path.join(trace_dir, f"athena_mem_{os.getpid()}.log"), "a") as fh:
                    fh.write(f"{nbytes} {where}\n")
            except Exception:
                pass
        va, _, _ = self._alloc_raw(max(nbytes, 64), kind)
        raw = (ctypes.c_ubyte * nbytes).from_address(va)
        arr = np.frombuffer(raw, dtype=dt).reshape(shape)
        arr.fill(0)
        return arr

    def f32(self, n): return self.alloc(n, np.float32)
    def u32(self, n): return self.alloc(n, np.uint32)
    def u8(self, n):  return self.alloc(n, np.uint8)
    def bf16(self, n): return self.alloc(n, np.uint16)
    def i32(self, n): return self.alloc(n, np.int32)

    def alloc_guarded(self, shape, dtype=np.float32, kind=MEM_CACHED, guard_kb=256):
        """Allocate shared CPU/GPU memory with a zeroed guard region after it."""
        if isinstance(shape, int):
            shape = (shape,)
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        want = rup(max(nbytes, 64), PAGE)
        guard = guard_kb << 10
        va, alloc_sz, _ = self._alloc_raw(want + guard, kind)
        ctypes.memset(va, 0, alloc_sz)
        raw = (ctypes.c_ubyte * nbytes).from_address(va)
        return np.frombuffer(raw, dtype=dt).reshape(shape)
    def have(self, name): return name in self.kernels

    def register(self, ptr, size):
        """Register an existing page-aligned host mapping for zero-copy GPU reads (USERPTR)."""
        if ptr & (PAGE - 1):
            raise ValueError("register: pointer must be page-aligned")
        size = rup(size, PAGE)
        base = FLAG_USERPTR | FLAG_EXECUTABLE | FLAG_NO_SUBSTITUTE | FLAG_PUBLIC
        for w in (FLAG_WRITABLE, 0):
            arg = bytearray(struct.pack("<QQQQII", ptr, size, 0, ptr, self.gpu_id, base | w))
            handle = None
            try:
                _ioctl(self.kfd, IOC_ALLOC_MEMORY_OF_GPU, arg)
                _, _, handle, _, _, _ = struct.unpack("<QQQQII", arg)
                gpu_ids = (ctypes.c_uint32 * 1)(self.gpu_id)
                marg = bytearray(struct.pack("<QQII", handle, ctypes.addressof(gpu_ids), 1, 0))
                _ioctl(self.kfd, IOC_MAP_MEMORY_TO_GPU, marg)
                self._bufs.append((ptr, 0, handle))  # size 0 -> unmap/free KFD handle only, never munmap
                return handle
            except OSError:
                if handle is not None:
                    try:
                        _ioctl(self.kfd, IOC_FREE_MEMORY_OF_GPU, bytearray(struct.pack("<Q", handle)))
                    except OSError:
                        pass
                continue
        raise OSError("USERPTR register failed")

    # ---- ELF64 .hsaco loader -------------------------------------------------------------
    def load(self, hsaco_path, table_path=None):
        """Load an AMDGPU gfx1151 .hsaco code object into GPU memory."""
        data = open(hsaco_path, "rb").read()
        if data[:4] != b"\x7fELF":
            raise ValueError(f"{hsaco_path}: not an ELF file")
        e_type, e_machine, _, _, e_phoff, e_shoff, e_flags, _, e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from("<HHIQQQIHHHHH", data, 16)
        if e_machine != 224 or e_type != 3 or (e_flags & 0xff) != 0x4a:
            raise ValueError(f"{hsaco_path}: not a gfx1151 AMDGPU code object")

        # Load PT_LOAD segments into a single GPU allocation
        phdrs = [struct.unpack_from("<IIQQQQQQ", data, e_phoff + i * e_phentsize) for i in range(e_phnum)]
        span = max((vaddr + memsz for p_type, _, _, vaddr, _, _, memsz, _ in phdrs if p_type == 1), default=0)
        if span <= 0:
            raise ValueError(f"{hsaco_path}: no PT_LOAD segments")
        base, alloc_sz, _ = self._alloc_raw(span, MEM_CACHED)
        ctypes.memset(base, 0, alloc_sz)
        for p_type, _, p_offset, p_vaddr, _, p_filesz, _, _ in phdrs:
            if p_type == 1 and p_filesz:
                ctypes.memmove(base + p_vaddr, data[p_offset:p_offset + p_filesz], p_filesz)

        # Parse sections for relocations and symbol table
        shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
        sym_sec = None
        for s in shdrs:
            if s[1] == 4:  # SHT_RELA
                _, _, _, _, sh_off, sh_sz, _, _, _, sh_ent = s
                for off in range(sh_off, sh_off + sh_sz, sh_ent):
                    r_off, r_info, r_add = struct.unpack_from("<QQq", data, off)
                    if (r_info & 0xffffffff) != 13:  # R_AMDGPU_RELATIVE64
                        raise ValueError(f"unsupported reloc {r_info & 0xffffffff}")
                    ctypes.c_uint64.from_address(base + r_off).value = (base + r_add) & 0xffffffffffffffff
            elif s[1] == 2 or (s[1] == 11 and sym_sec is None):  # SHT_SYMTAB / SHT_DYNSYM
                sym_sec = s
        if sym_sec is None:
            raise ValueError(f"{hsaco_path}: no symbol table")

        _, _, _, _, sym_off, sym_sz, sym_link, _, _, sym_ent = sym_sec
        str_off, str_sz = shdrs[sym_link][4], shdrs[sym_link][5]
        strtab = data[str_off:str_off + str_sz]

        for off in range(sym_off, sym_off + sym_sz, sym_ent):
            st_name, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", data, off)
            end = strtab.find(b"\x00", st_name)
            name = strtab[st_name:end].decode("utf-8", "replace")
            if not name.endswith(".kd"):
                continue
            kname = name[:-3]
            kd_addr = base + st_value
            kd = (ctypes.c_ubyte * 64).from_address(kd_addr)
            lds, priv, karg_sz, entry_off = struct.unpack_from("<III4xq", kd, 0)
            rsrc3, rsrc1, rsrc2, kcp = struct.unpack_from("<IIIH", kd, 44)
            pgm = kd_addr + entry_off
            if priv or (kcp & KCP_BAD) or not (kcp & KCP_WAVE32) or lds > GFX1151_LDS_BYTES or (pgm & 0xff):
                continue
            self.kernels[kname] = Kernel(kname, pgm, rsrc1 | RSRC1_PRIV, rsrc2, rsrc3, lds, karg_sz, kcp)

        self.code_dirty = True
        if table_path:
            tab = parse_table(table_path)
            self.kt.update(tab)
            _sfmt = {8: "Q", 4: "I", 2: "H", 1: "B"}
            for kname, (ksz, decls) in tab.items():
                # Build single struct format for contiguous explicit-only args if offsets are sorted
                fmt = ["<"]
                pos = 0
                ok = all(kind == 0 and sz in _sfmt for _, sz, kind in decls)
                if ok:
                    for off, sz, _ in decls:
                        if off < pos:
                            ok = False
                            break
                        if off > pos:
                            fmt.append(f"{off - pos}x")
                        fmt.append(_sfmt[sz])
                        pos = off + sz
                if ok:
                    if ksz > pos:
                        fmt.append(f"{ksz - pos}x")
                    masks = [(1 << (sz * 8)) - 1 for _, sz, _ in decls]
                    self._kpack[kname] = (ksz, struct.Struct("".join(fmt)), masks)
                else:
                    self._kpack.pop(kname, None)

    def missing(self):
        return [n for n in self.kt if n not in self.kernels]

    # ---- compute queue & PM4 submission --------------------------------------------------
    def _create_queue(self):
        self._ring_va, _, _ = self._alloc_raw(RING_BYTES, MEM_UNCACHED)
        self._gart_va, _, _ = self._alloc_raw(PAGE, MEM_UNCACHED)
        self._eop_va,  _, _ = self._alloc_raw(PAGE, MEM_CACHED)
        self._cwsr_va, _, _ = self._alloc_raw(rup(self.cwsr_size + self.debug_mem, PAGE), MEM_CACHED)
        self._karg_va, self._karg_sz, _ = self._alloc_raw(KARG_BYTES, MEM_CACHED)
        self._sig_va,  _, _ = self._alloc_raw(PAGE, MEM_UNCACHED)
        ctypes.memset(self._ring_va, 0, RING_BYTES)
        ctypes.memset(self._gart_va, 0, PAGE)
        ctypes.memset(self._sig_va,  0, PAGE)

        self._ring = (ctypes.c_uint32 * (RING_BYTES // 4)).from_address(self._ring_va)
        self._ring_np = np.ctypeslib.as_array(self._ring)
        self._ring_mv = memoryview(self._ring_np).cast('B')
        self._karg_mv = memoryview((ctypes.c_ubyte * self._karg_sz).from_address(self._karg_va)).cast('B')
        self._st4 = struct.Struct('<4I')
        self._st8 = struct.Struct('<8I')
        self._st = {i: struct.Struct(f'<{i}I') for i in range(1, 48)}
        self._bar_words = (
            pkt3(PKT3_EVENT_WRITE, 0), EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8),
            pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0, AM_BARRIER_INV,
        )
        self._bar_bytes = struct.pack('<10I', *self._bar_words)
        self._rmask = (RING_BYTES // 4) - 1
        self._rptr = ctypes.c_uint64.from_address(self._gart_va)
        self._wptr = ctypes.c_uint64.from_address(self._gart_va + 64)
        self._fence_mem = ctypes.c_uint64.from_address(self._sig_va)

        cq = bytearray(struct.pack(
            "<QQQQIIIIIIQQQIIII",
            self._ring_va, self._gart_va + 64, self._gart_va, 0,
            RING_BYTES, self.gpu_id, 0, 100, 15, 0,
            self._eop_va, PAGE, self._cwsr_va, self.cwsr_size, self.ctl_stack_size, 0, 0,
        ))
        _ioctl(self.kfd, IOC_CREATE_QUEUE, cq)
        fields = struct.unpack("<QQQQIIIIIIQQQIIII", cq)
        db_off, self.queue_id = fields[3], fields[9]
        db_base = db_off & ~0x1fff
        db_page = _libc.mmap(None, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED, self.kfd, db_base)
        if db_page == MAP_FAILED:
            raise OSError(ctypes.get_errno(), "doorbell mmap failed")
        self._db_page = db_page
        self._doorbell = ctypes.c_uint64.from_address(self._db_page + (db_off - db_base))

        self._put = 0
        self._committed = 0
        self._fence = 0
        self._fence_put = 0
        self._koff = 0
        self._open = False
        self._state = None
        self._rec = None

        # Quick startup probe: verify the queue answers a fence
        self.barrier()
        f = self.submit()
        t0 = time.monotonic()
        while self._fence_mem.value < f and time.monotonic() - t0 < 0.5:
            pass
        if self._fence_mem.value < f:
            raise RuntimeError("GPU queue did not answer startup probe")
        self._koff = 0

    def _kick(self):
        self._wptr.value = self._put
        self._doorbell.value = self._put
        self._committed = self._put

    def _emit(self, words):
        n = len(words)
        if self._rec is not None:
            g = self._rec
            if (g.dw + n) * 4 > g.ib_sz:
                raise RuntimeError("graph IB overflow")
            ib = g.ib
            base = g.dw
            for i, w in enumerate(words):
                ib[base + i] = w & 0xffffffff
            g.dw = base + n
            return
        cap = self._rmask + 1
        if ((self._put - self._rptr.value) & self._rmask) + n > cap - 64:
            if self._committed != self._put:
                self._kick()
            t0 = time.monotonic()
            while ((self._put - self._rptr.value) & self._rmask) + n > cap - 64:
                if time.monotonic() - t0 > 5.0:
                    raise RuntimeError("GPU ring buffer stuck")
        cap = self._rmask + 1
        idx = self._put & self._rmask
        if idx + n <= cap:
            st = self._st.get(n)
            if st is not None:
                st.pack_into(self._ring_mv, idx << 2, *words)
            else:
                self._ring_np[idx:idx + n] = words
        else:
            first = cap - idx
            self._ring_np[idx:cap] = words[:first]
            self._ring_np[0:n - first] = words[first:]
        self._put += n

    def _stream_open(self):
        if self._rec is not None:
            return
        if self._open:
            if self.code_dirty:
                self.code_dirty = False
                self._emit([pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0, AM_CODE_INV])
            return
        self._open = True
        gcr = AM_READ_INV | (AM_CODE_INV if self.code_dirty else 0)
        self.code_dirty = False
        self._emit([pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0, gcr])

    def _karg_alloc(self, n):
        n = rup(n, 64)
        if self._rec is not None:
            g = self._rec
            if g.koff + n > g.karg_sz:
                raise RuntimeError("graph kernarg overflow")
            addr = g.karg_va + g.koff
            g.koff += n
            return addr
        if self._koff + n > self._karg_sz:
            self.finish()
            self._koff = 0
            self._stream_open()
        addr = self._karg_va + self._koff
        self._koff += n
        return addr

    def barrier(self):
        if self._rec is None and self._open and not self.code_dirty:
            idx = self._put & self._rmask
            if idx + 10 <= self._rmask + 1 and ((self._put - self._rptr.value) & self._rmask) + 10 <= self._rmask - 63:
                b = idx << 2
                self._ring_mv[b:b + 40] = self._bar_bytes
                self._put += 10
                return
        self._stream_open()
        self._emit(self._bar_words)

    def launch(self, name, grid, block, args=()):
        """Pack kernel arguments and enqueue a gfx1151 PM4 DISPATCH_DIRECT."""
        k = self.kernels[name]
        gx, gy, gz = grid
        bx, by, bz = block
        pk = self._kpack.get(name)
        self._stream_open()
        dptr = bool(k.kcp & KCP_DISPATCH_PTR)
        if pk is not None and args:
            karg_sz, st_fmt, masks = pk
            if len(args) != len(masks):
                raise ValueError(f"{name}: expected {len(masks)} args, got {len(args)}")
            vals = [v.ctypes.data if type(v) is np.ndarray else (int(v) & m if v < 0 else int(v))
                    for v, m in zip(args, masks)]
            ksz_b = st_fmt.size
            kas = k.kernarg_size if k.kernarg_size > ksz_b else ksz_b
            ka = self._karg_alloc(rup(kas, 64) + (64 if dptr else 0))
            if self._rec is None:
                st_fmt.pack_into(self._karg_mv, ka - self._karg_va, *vals)
            else:
                ctypes.memmove(ka, st_fmt.pack(*vals), ksz_b)
            if kas > ksz_b:
                ctypes.memset(ka + ksz_b, 0, kas - ksz_b)
        else:
            if args or (name in self.kt and any(kind != 0 for _, _, kind in self.kt[name][1])):
                if name not in self.kt:
                    raise ValueError(f"{name}: cannot pack {len(args)} args without a kernel table")
                karg_sz, decls = self.kt[name]
                explicit = [(off, sz) for off, sz, kind in decls if kind == 0]
                if len(args) != len(explicit):
                    raise ValueError(f"{name}: expected {len(explicit)} args, got {len(args)}")
                buf = bytearray(max(karg_sz, k.kernarg_size))
                _pfmt = {8: "<Q", 4: "<I", 2: "<H", 1: "<B"}
                ai = 0
                hidden = {1: gx, 2: gy, 3: gz, 4: bx, 5: by, 6: bz, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 3}
                for off, sz, kind in decls:
                    if kind == 0:
                        val = args[ai]; ai += 1
                        iv = val.ctypes.data if isinstance(val, np.ndarray) else int(val)
                    else:
                        iv = hidden.get(kind, 0)
                    struct.pack_into(_pfmt[sz], buf, off, iv & ((1 << (sz * 8)) - 1))
            else:
                buf = b""
            kas = max(k.kernarg_size, len(buf))
            ka = self._karg_alloc(rup(kas, 64) + (64 if dptr else 0))
            if buf:
                ctypes.memmove(ka, bytes(buf) if isinstance(buf, bytearray) else buf, len(buf))
            if kas > len(buf):
                ctypes.memset(ka + len(buf), 0, kas - len(buf))

        ud = []
        if dptr:
            pk = ka + rup(kas, 64)
            ctypes.memset(pk, 0, 64)
            pkt = struct.pack("<HHHHHHIII", 0, 3, bx, by, bz, 0, gx * bx, gy * by, gz * bz)
            ctypes.memmove(pk, pkt, len(pkt))
            ctypes.c_uint32.from_address(pk + 28).value = k.lds
            ctypes.c_uint64.from_address(pk + 40).value = ka
            ud += [pk & 0xffffffff, pk >> 32]
        if k.kcp & KCP_KERNARG_PTR:
            ud += [ka & 0xffffffff, ka >> 32]

        rsrc2 = k.rsrc2_eff
        w = []
        st = self._state
        if not st or st[0] != k.pgm:
            w.extend((pkt3(PKT3_SET_SH_REG, 2), R_COMPUTE_PGM_LO - SH_REG_BASE, k.pgm_lo, k.pgm_hi))
        if not st or st[1] != k.rsrc1 or st[2] != rsrc2:
            w.extend((pkt3(PKT3_SET_SH_REG, 2), R_COMPUTE_PGM_RSRC1 - SH_REG_BASE, k.rsrc1, rsrc2))
        if not st or st[3] != k.rsrc3:
            w.extend((pkt3(PKT3_SET_SH_REG, 1), R_COMPUTE_PGM_RSRC3 - SH_REG_BASE, k.rsrc3))
        if not st:
            w.extend((pkt3(PKT3_SET_SH_REG, 1), R_COMPUTE_RESOURCE_LIMITS - SH_REG_BASE, 0,
                      pkt3(PKT3_SET_SH_REG, 3), R_COMPUTE_RESTART_X - SH_REG_BASE, 0, 0, 0))
        if ud:
            w.append(pkt3(PKT3_SET_SH_REG, len(ud)))
            w.append(R_COMPUTE_USER_DATA_0 - SH_REG_BASE)
            w.extend(ud)
        if not st or st[4:] != (bx, by, bz):
            w.extend((pkt3(PKT3_SET_SH_REG, 6), R_COMPUTE_START_X - SH_REG_BASE, 0, 0, 0, bx, by, bz))
        w.extend((pkt3(PKT3_DISPATCH_DIRECT, 3), gx, gy, gz, DISPATCH_INIT_W32))
        self._emit(w)
        self._state = (k.pgm, k.rsrc1, rsrc2, k.rsrc3, bx, by, bz)

    def timestamp(self, slot_addr):
        self._stream_open()
        ctrl = 9 | (5 << 8) | (1 << 16) | (1 << 20)
        self._emit([pkt3(PKT3_COPY_DATA, 4), ctrl, 0, 0, slot_addr & 0xffffffff, slot_addr >> 32])

    def submit(self):
        if self._put == self._fence_put:
            return self._fence
        self._fence += 1
        f = self._fence
        a = self._sig_va
        ev = EV_CACHE_FLUSH_AND_INV_TS | (EV_INDEX_END_OF_PIPE << 8) | RM_GCR_ALL
        idx = self._put & self._rmask
        if idx + 8 <= self._rmask + 1 and ((self._put - self._rptr.value) & self._rmask) + 8 <= self._rmask - 63:
            self._st8.pack_into(self._ring_mv, idx << 2, pkt3(PKT3_RELEASE_MEM, 6), ev, 2 << 29, a & 0xffffffff, a >> 32, f & 0xffffffff, f >> 32, 0)
            self._put += 8
        else:
            self._emit([pkt3(PKT3_RELEASE_MEM, 6), ev, 2 << 29, a & 0xffffffff, a >> 32, f & 0xffffffff, f >> 32, 0])
        self._fence_put = self._put
        self._kick()
        self._open = False
        self._state = None
        return f

    def wait(self, fence):
        fm = self._fence_mem
        if fm.value < fence:
            t0 = time.monotonic()
            sp = 0
            while fm.value < fence:
                sp += 1
                if (sp & 16383) == 0 and time.monotonic() - t0 > 5.0:
                    raise RuntimeError(f"GPU hang: fence {fm.value} waiting {fence}")
        if fence >= self._fence and self._put == self._fence_put:
            self._koff = 0

    def _graph_slab(self):
        if not hasattr(self, "_g_slabs"):
            self._g_slabs = []
            self._g_ib_va = self._g_ib_off = self._g_ib_sz = 0
            self._g_ka_va = self._g_ka_off = self._g_ka_sz = 0
        if self._g_ib_off + GRAPH_IB_BYTES > self._g_ib_sz:
            va, sz, h = self._alloc_raw(16 << 20, MEM_UNCACHED)
            self._g_slabs.append(h)
            self._g_ib_va, self._g_ib_off, self._g_ib_sz = va, 0, sz
        if self._g_ka_off + GRAPH_IB_BYTES > self._g_ka_sz:
            va, sz, h = self._alloc_raw(GRAPH_KARG_BYTES, MEM_CACHED)
            self._g_slabs.append(h)
            self._g_ka_va, self._g_ka_off, self._g_ka_sz = va, 0, sz

    def graph_begin(self):
        if self._rec is not None:
            raise RuntimeError("nested graph")
        self._graph_slab()
        ib_va = self._g_ib_va + self._g_ib_off
        ka_va = self._g_ka_va + self._g_ka_off
        # PKT3_INDIRECT_BUFFER IB_SIZE is 20 bits (max 0xFFFFF dwords = 4,194,300 bytes)
        max_ib = min(self._g_ib_sz - self._g_ib_off, 0xFFFFF * 4)
        g = Graph(ib_va, max_ib, 0, ka_va, self._g_ka_sz - self._g_ka_off, 0)
        self._rec = g
        self._state = None
        return g

    def graph_abort(self):
        self._rec = None
        self._state = None

    def graph_end(self):
        g = self._rec
        if g is None:
            raise RuntimeError("graph_end without graph_begin")
        try:
            if g.dw == 0:
                self._emit([pkt3(PKT3_NOP, 0x3fff)] * 8)
            else:
                while g.dw & 7:
                    self._emit([pkt3(PKT3_NOP, 0x3fff)])
            self._g_ib_off += rup(g.dw * 4, 256)
            self._g_ka_off += rup(g.koff, 256)
        finally:
            self._rec = None
            self._state = None
        return g

    def graph_launch(self, g):
        if g.dw == 0:
            return
        if not self._open and self._rec is None:
            self._stream_open()
        a = g.ib_va
        if self._rec is None:
            idx = self._put & self._rmask
            if idx + 4 <= self._rmask + 1 and ((self._put - self._rptr.value) & self._rmask) + 4 <= self._rmask - 63:
                self._st4.pack_into(self._ring_mv, idx << 2, pkt3(PKT3_INDIRECT_BUFFER, 2), a & 0xffffffff, a >> 32, g.dw | IB_VALID)
                self._put += 4
                self._state = None
                return
        self._emit([pkt3(PKT3_INDIRECT_BUFFER, 2), a & 0xffffffff, a >> 32, g.dw | IB_VALID])
        self._state = None

    def finish(self):
        self.wait(self.submit())

    def time(self, name, grid, block, args=(), rounds=20):
        """Measure GPU time per launch in microseconds using the GPU clock."""
        self.finish()
        ts_addr = self._ts.ctypes.data
        self.timestamp(ts_addr)
        for _ in range(rounds):
            self.launch(name, grid, block, args)
        self.barrier()
        self.timestamp(ts_addr + 8)
        self.finish()
        return (int(self._ts[1]) - int(self._ts[0])) / GPU_TICKS_PER_US / rounds

    def release(self):
        if self.queue_id is not None:
            try:
                self.finish()
            except Exception:
                pass
            if self.kfd >= 0:
                try:
                    _ioctl(self.kfd, IOC_DESTROY_QUEUE, bytearray(struct.pack("<II", self.queue_id, 0)))
                except OSError:
                    pass
            self.queue_id = None
        if self._db_page not in (None, MAP_FAILED):
            _libc.munmap(self._db_page, 0x2000)
            self._db_page = None
        for va, sz, h in reversed(self._bufs):
            self._free_raw(va, sz, h)
        self._bufs.clear()
        self._va_map.clear()
        if self.drm >= 0:
            os.close(self.drm); self.drm = -1
        if self.kfd >= 0:
            os.close(self.kfd); self.kfd = -1
        if self._lockf:
            fcntl.flock(self._lockf, fcntl.LOCK_UN)
            self._lockf.close(); self._lockf = None
