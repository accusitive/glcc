#!/usr/bin/env python3
"""Minimal ELFv1 (big-endian PowerPC64) static linker for the backend
tests.

Neither lld nor mold implements the big-endian ELFv1 function
descriptor rules, so this script links the small objects the tests
produce into a runnable executable. It handles the relocation set the
native backend emits:

  R_PPC64_REL24, REL32, ADDR32, ADDR64, ADDR16_HA, ADDR16_LO

Direct R_PPC64_REL24 calls to an ELFv1 function symbol are retargeted
through the descriptor's entry word, which is how a real ELFv1 linker
handles a global-entry call for code that does not need a TOC.
"""

import struct
import sys

BASE = 0x10000000
HEADER_ROOM = 0x1000

SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOBITS = 8
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
SHF_WRITE = 0x1
SHN_UNDEF = 0
SHN_ABS = 0xFFF1

STB_GLOBAL = 1

R_PPC64_ADDR32 = 1
R_PPC64_ADDR16_LO = 4
R_PPC64_ADDR16_HA = 6
R_PPC64_REL24 = 10
R_PPC64_REL32 = 26
R_PPC64_ADDR64 = 38
R_PPC64_TOC = 51


class Obj:
    def __init__(self, path):
        self.path = path
        data = open(path, "rb").read()
        assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 2, f"{path}: not ELF64 big-endian"
        self.osabi = data[7]
        e_shoff, = struct.unpack_from(">Q", data, 0x28)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(">HHH", data, 0x3A)
        self.sections = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            name, typ, flags, addr, soff, size, link, info, align, entsize = struct.unpack_from(">IIQQQQIIQQ", data, off)
            self.sections.append({
                "name_off": name, "type": typ, "flags": flags, "addr": addr,
                "data": b"" if typ == SHT_NOBITS else data[soff:soff + size],
                "size": size, "link": link, "info": info, "align": max(align, 1),
                "entsize": entsize,
            })
        shstr = self.sections[e_shstrndx]["data"]
        for s in self.sections:
            end = shstr.find(b"\0", s["name_off"])
            s["name"] = shstr[s["name_off"]:end].decode()
        self.syms = []
        for s in self.sections:
            if s["type"] != SHT_SYMTAB:
                continue
            strtab = self.sections[s["link"]]["data"]
            for off in range(0, len(s["data"]), 24):
                st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(">IBBHQQ", s["data"], off)
                end = strtab.find(b"\0", st_name)
                name = strtab[st_name:end].decode() if st_name else ""
                self.syms.append({
                    "name": name, "info": st_info, "shndx": st_shndx,
                    "value": st_value, "size": st_size,
                })

    def relocs(self):
        out = []
        for s in self.sections:
            if s["type"] != SHT_RELA:
                continue
            target = s["info"]
            symtab = self.sections[s["link"]]
            strtab = self.sections[symtab["link"]]["data"]
            for off in range(0, len(s["data"]), 24):
                r_offset, r_info, r_addend = struct.unpack_from(">QQq", s["data"], off)
                sym_idx = r_info >> 32
                r_type = r_info & 0xFFFFFFFF
                st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(">IBBHQQ", symtab["data"], sym_idx * 24)
                end = strtab.find(b"\0", st_name)
                name = strtab[st_name:end].decode() if st_name else ""
                out.append({
                    "target": target, "offset": r_offset, "type": r_type,
                    "addend": r_addend, "sym": name, "sym_shndx": st_shndx,
                    "sym_value": st_value,
                })
        return out


def align_up(v, a):
    return (v + a - 1) // a * a


def main(argv):
    if len(argv) < 3:
        print("usage: link.py INPUT.o... OUT", file=sys.stderr)
        return 2
    inputs = [Obj(p) for p in argv[1:-1]]
    output = argv[-1]
    # PS3 objects (EI_OSABI 0x66) use 8-byte descriptors with a 32-bit
    # code word; Linux ELFv1 objects use 24-byte descriptors.
    ps3 = any(o.osabi == 0x66 for o in inputs)
    entry_name = None
    # One output section per input section name, laid out in a fixed order.
    order = [".text", ".opd", ".rodata", ".data", ".sdata", ".bss"]
    merged = {}
    for o in inputs:
        for s in o.sections:
            if not s["flags"] & SHF_ALLOC:
                continue
            name = s["name"]
            if name not in order:
                continue
            m = merged.setdefault(name, {"align": 1, "size": 0, "chunks": []})
            m["align"] = max(m["align"], s["align"])
            m["chunks"].append((o, s))
    cursor = HEADER_ROOM
    for name in order:
        if name not in merged:
            continue
        m = merged[name]
        cursor = align_up(cursor, m["align"])
        m["addr"] = BASE + cursor
        off = 0
        for o, s in m["chunks"]:
            off = align_up(off, s["align"])
            s["out_off"] = off
            off += s["size"]
        m["size"] = off
        cursor += off
    file_size = cursor

    # Symbol resolution.
    globals_ = {}

    def sym_addr(rel):
        name = rel["sym"]
        if not name:
            # Section symbol: resolve through its section.
            return None
        if name == ".TOC":
            # PS3 descriptor TOC word: no TOC is set up in this test
            # binary, and PS3 indirect calls do not load r2 from it.
            return BASE
        if name in globals_:
            return globals_[name]
        if rel["sym_shndx"] == SHN_ABS:
            return rel["sym_value"]
        raise SystemExit(f"unresolved symbol {name}")

    for o in inputs:
        for i, sym in enumerate(o.syms):
            if not sym["name"] or sym["shndx"] == SHN_UNDEF:
                continue
            shndx = sym["shndx"]
            if shndx == SHN_ABS:
                globals_.setdefault(sym["name"], sym["value"])
                continue
            if shndx >= len(o.sections):
                continue
            s = o.sections[shndx]
            m = merged.get(s["name"])
            if m is None:
                continue
            addr = m["addr"] + s["out_off"] + sym["value"]
            bind = sym["info"] >> 4
            if bind == STB_GLOBAL:
                globals_[sym["name"]] = addr
            else:
                globals_.setdefault(sym["name"], addr)
        # Local symbols are also needed for relocations within the object.
        for sym in o.syms:
            if not sym["name"]:
                continue
            shndx = sym["shndx"]
            if shndx == SHN_UNDEF or shndx == SHN_ABS or shndx >= len(o.sections):
                continue
            s = o.sections[shndx]
            m = merged.get(s["name"])
            if m is not None:
                globals_.setdefault(sym["name"], m["addr"] + s["out_off"] + sym["value"])

    image = bytearray(file_size)
    for name, m in merged.items():
        for o, s in m["chunks"]:
            start = m["addr"] + s["out_off"] - BASE
            image[start:start + len(s["data"])] = s["data"]

    def field(addr, size):
        return addr - BASE, size

    def read_u64(addr):
        off, _ = field(addr, 8)
        return struct.unpack_from(">Q", image, off)[0]

    def put_u16(addr, value):
        off, _ = field(addr, 2)
        struct.pack_into(">H", image, off, value & 0xFFFF)

    def put_u32(addr, value):
        off, _ = field(addr, 4)
        struct.pack_into(">I", image, off, value & 0xFFFFFFFF)

    def put_u64(addr, value):
        off, _ = field(addr, 8)
        struct.pack_into(">Q", image, off, value & 0xFFFFFFFFFFFFFFFF)

    # All non-branch relocations first: they fill descriptors and data
    # that branch resolution may need to read.
    pending = []
    for o in inputs:
        for r in o.relocs():
            if r["target"] >= len(o.sections):
                continue
            ts = o.sections[r["target"]]
            m = merged.get(ts["name"])
            if m is None:
                continue
            addr = m["addr"] + ts["out_off"] + r["offset"]
            S = sym_addr(r)
            A = r["addend"]
            if r["type"] == R_PPC64_REL24:
                pending.append((addr, r))
                continue
            if S is None:
                continue
            if r["type"] in (R_PPC64_ADDR64,):
                put_u64(addr, S + A)
            elif r["type"] == R_PPC64_ADDR32:
                put_u32(addr, S + A)
            elif r["type"] == R_PPC64_ADDR16_HA:
                put_u16(addr, (S + A + 0x8000) >> 16)
            elif r["type"] == R_PPC64_ADDR16_LO:
                put_u16(addr, S + A)
            elif r["type"] == R_PPC64_REL32:
                put_u32(addr, S + A - addr)
            elif r["type"] == R_PPC64_TOC:
                pass
            else:
                raise SystemExit(f"unsupported relocation type {r['type']}")

    # Branch relocations: a call to a function symbol defined in .opd
    # goes through the descriptor's entry word.
    for addr, r in pending:
        S = sym_addr(r)
        if S is None:
            raise SystemExit(f"unresolved branch target {r['sym']}")
        target = S
        for name, m in merged.items():
            if name == ".opd" and m["addr"] <= S < m["addr"] + m["size"]:
                if ps3:
                    off, _ = field(S, 4)
                    target = struct.unpack_from(">I", image, off)[0]
                else:
                    target = read_u64(S)
                break
        if target == S and r["sym_shndx"] != SHN_UNDEF:
            # A plain code symbol may still have been emitted in .text.
            pass
        disp = target + r["addend"] - addr
        if disp & 3:
            raise SystemExit(f"misaligned branch at {addr:#x}")
        off, _ = field(addr, 4)
        word = struct.unpack_from(">I", image, off)[0]
        word = (word & 0xFC000003) | (disp & 0x03FFFFFC)
        struct.pack_into(">I", image, off, word)

    if entry_name is None:
        if "_start" in globals_:
            entry_name = "_start"
        elif "main" in globals_:
            entry_name = "main"
        else:
            raise SystemExit("no entry symbol")
    entry = globals_[entry_name]

    # ELF64 header + one RWE PT_LOAD covering the whole image.
    ehdr = struct.pack(
        ">16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x02\x01" + b"\0" * 9,
        2,  # ET_EXEC
        21,  # EM_PPC64
        1, entry,
        0x40,  # phoff: the ELF64 header is 64 bytes
        0,
        2,  # e_flags: ELFv2 tells the loader e_entry is code, not a descriptor
        64, 0x38, 1, 0, 0, 0,
    )
    phdr = struct.pack(">IIQQQQQQ", 1, 7, 0, BASE, BASE, file_size, file_size, 0x1000)
    image[:len(ehdr)] = ehdr
    image[len(ehdr):len(ehdr) + len(phdr)] = phdr
    open(output, "wb").write(image)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
