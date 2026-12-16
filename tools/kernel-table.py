#!/usr/bin/env python3
# kernel-table.py <object.hsaco> <out.h> [<array-name>]
#
# Reads the amdhsa kernel metadata of an AMDGPU code object and writes a C table describing every kernel:
# mangled name, kernarg segment size, and the offset/size of each argument in that segment. The Athena launch layer
# (include/athena_kernel.h) uses that table to pack arguments the way the compiler laid them out, so a host call site
# names the kernel and passes the arguments in order, with no hand written arg buffer.
import re, struct, sys

def elf_sections(e):
    shoff, = struct.unpack_from("<Q", e, 40); shent, shnum, shstrndx = struct.unpack_from("<HHH", e, 58)
    sh = [struct.unpack_from("<IIQQQQIIQQ", e, shoff + k * shent) for k in range(shnum)]
    strs = sh[shstrndx][4]
    out = {}
    for s in sh:
        n = e[strs + s[0]:e.index(b"\0", strs + s[0])].decode()
        out.setdefault(n, s)
    return out, sh

def elf_symbols(e, sh):
    syms = {}
    for s in sh:
        if s[1] not in (2, 11): continue                       # SHT_SYMTAB, SHT_DYNSYM
        stro = sh[s[6]][4]
        for k in range(s[5] // 24):
            name, info, other, shndx, val, size = struct.unpack_from("<IBBHQQ", e, s[4] + k * 24)
            nm = e[stro + name:e.index(b"\0", stro + name)].decode("utf-8", "replace")
            if nm not in syms: syms[nm] = (val, size)
    return syms

# --- minimal msgpack reader (the subset the AMDGPU metadata uses)
def mp(b, i=0):
    t = b[i]
    if t <= 0x7f: return t, i + 1
    if 0x80 <= t <= 0x8f:
        n = t & 0x0f; m = {}; i += 1
        for _ in range(n): k, i = mp(b, i); v, i = mp(b, i); m[k] = v
        return m, i
    if 0x90 <= t <= 0x9f:
        n = t & 0x0f; a = []; i += 1
        for _ in range(n): v, i = mp(b, i); a.append(v)
        return a, i
    if 0xa0 <= t <= 0xbf:
        n = t & 0x1f; return b[i + 1:i + 1 + n].decode("utf-8", "replace"), i + 1 + n
    if t == 0xc0: return None, i + 1
    if t == 0xc2: return False, i + 1
    if t == 0xc3: return True, i + 1
    if t == 0xc4: n = b[i + 1]; return b[i + 2:i + 2 + n], i + 2 + n
    if t == 0xc5: n = int.from_bytes(b[i + 1:i + 3], "big"); return b[i + 3:i + 3 + n], i + 3 + n
    if t == 0xc6: n = int.from_bytes(b[i + 1:i + 5], "big"); return b[i + 5:i + 5 + n], i + 5 + n
    if t == 0xca: return struct.unpack_from(">f", b, i + 1)[0], i + 5
    if t == 0xcb: return struct.unpack_from(">d", b, i + 1)[0], i + 9
    if t == 0xcc: return b[i + 1], i + 2
    if t == 0xcd: return struct.unpack_from(">H", b, i + 1)[0], i + 3
    if t == 0xce: return struct.unpack_from(">I", b, i + 1)[0], i + 5
    if t == 0xcf: return struct.unpack_from(">Q", b, i + 1)[0], i + 9
    if t == 0xd0: return struct.unpack_from(">b", b, i + 1)[0], i + 2
    if t == 0xd1: return struct.unpack_from(">h", b, i + 1)[0], i + 3
    if t == 0xd2: return struct.unpack_from(">i", b, i + 1)[0], i + 5
    if t == 0xd3: return struct.unpack_from(">q", b, i + 1)[0], i + 9
    if 0xd9 <= t <= 0xdb:
        ln = {0xd9: 1, 0xda: 2, 0xdb: 4}[t]; n = int.from_bytes(b[i + 1:i + 1 + ln], "big")
        o = i + 1 + ln; return b[o:o + n].decode("utf-8", "replace"), o + n
    if 0xdc <= t <= 0xdd:
        ln = 2 if t == 0xdc else 4; n = int.from_bytes(b[i + 1:i + 1 + ln], "big"); i += 1 + ln; a = []
        for _ in range(n): v, i = mp(b, i); a.append(v)
        return a, i
    if 0xde <= t <= 0xdf:
        ln = 2 if t == 0xde else 4; n = int.from_bytes(b[i + 1:i + 1 + ln], "big"); i += 1 + ln; m = {}
        for _ in range(n): k, i = mp(b, i); v, i = mp(b, i); m[k] = v
        return m, i
    if t >= 0xe0: return t - 256, i + 1
    raise ValueError(f"msgpack byte 0x{t:02x} at {i}")

def kernels(path):
    e = open(path, "rb").read()
    sec, sh = elf_sections(e)
    syms = elf_symbols(e, sh)
    # Walk Elf64_Nhdr records across SHT_NOTE sections for NT_AMDGPU_METADATA (type 32, name "AMDGPU\0").
    md = None
    note_secs = [s for s in sh if s[1] == 7]  # SHT_NOTE = 7
    if not note_secs and sec.get(".note") is not None:
        note_secs = [sec[".note"]]
    for ns in note_secs:
        off, end = ns[4], ns[4] + ns[5]
        while off + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", e, off)
            off += 12
            name = e[off:off + namesz]
            off += (namesz + 3) & ~3
            desc_off = off
            off += (descsz + 3) & ~3
            if name == b"AMDGPU\x00" and ntype == 32:
                md, _ = mp(e, desc_off)
                break
        if md is not None:
            break
    if md is None:
        sys.exit(f"{path}: no NT_AMDGPU_METADATA note")
    def kind_code(vk):
        # 0 explicit, 1-3 block counts, 4-6 group sizes, 7-9 remainders, 10-12 global offsets, 13 grid dims
        for i, n in enumerate(("x", "y", "z")):
            if vk == f"hidden_block_count_{n}": return 1 + i
            if vk == f"hidden_group_size_{n}": return 4 + i
            if vk == f"hidden_remainder_{n}": return 7 + i
            if vk == f"hidden_global_offset_{n}": return 10 + i
        return 13 if vk == "hidden_grid_dims" else 0
    out = []
    for k in md.get("amdhsa.kernels", []):
        args = [(a.get(".offset", 0), a.get(".size", 8), kind_code(a.get(".value_kind", "by_value")))
                for a in k.get(".args", [])]
        end = max((o + sz for o, sz, _ in args), default=0)
        kargs = max((end + 7) & ~7, k.get(".kernarg_segment_size", 0))
        out.append((k[".name"], kargs, args, k.get(".private_segment_fixed_size", 0)))
    return out

def main():
    path, outp = sys.argv[1], sys.argv[2]
    arr = sys.argv[3] if len(sys.argv) > 3 else "athena_kernels"
    ks = kernels(path)
    with open(outp, "w") as f:
        f.write("// Generated by tools/kernel-table.py from " + path + ". Do not edit.\n#pragma once\n\n")
        f.write("#ifndef ATH_KERNEL_TYPES\n#define ATH_KERNEL_TYPES\n")
        f.write("struct AthArg { uint16_t off, size; uint8_t kind; uint8_t pad; };\n")
        f.write("// kind: 0 explicit argument, 1-3 block counts x/y/z, 4-6 group sizes, 7-9 remainders,\n")
        f.write("// 10-12 global offsets, 13 grid dimensions (filled by the launcher)\n")
        f.write("struct AthKernel { const char* name; uint16_t kernarg; uint8_t nargs, nall; const AthArg* args; };\n#endif\n\n")
        for name, karg, args, priv in ks:
            if not args: continue
            cid = re.sub(r"\W", "_", name)
            f.write("static const AthArg a_" + cid + "[] = {" +
                    ", ".join(f"{{{o},{s},{k}}}" for o, s, k in args) + "};\n")
        f.write("\nstatic const AthKernel " + arr + "[] = {\n")
        for name, karg, args, priv in ks:
            a = "nullptr" if not args else "a_" + re.sub(r"\W", "_", name)
            nex = sum(1 for x in args if x[2] == 0)
            f.write(f'  {{"{name}", {karg}, {nex}, {len(args)}, {a}}},\n')
        f.write("};\n")
        f.write(f"static const int {arr}_count = {len(ks)};\n")
    print(f"{outp}: {len(ks)} kernels, max kernarg {max((k[1] for k in ks), default=0)} bytes, "
          f"max args {max((len(k[2]) for k in ks), default=0)}, with scratch {sum(1 for k in ks if k[3])}")

if __name__ == "__main__": main()
