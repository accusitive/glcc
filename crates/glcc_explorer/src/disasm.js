// Browser-side disassembly for the explorer's Assembly panel.
//
// Capstone is a C library and needs an Emscripten runtime, so it cannot be
// linked into glcc_explorer's wasm32-unknown-unknown module. It is loaded
// separately by the page (see `ensureCapstone`) and handed to
// `disassembleObject` together with the emitted relocatable ELF bytes.
//
// The server path (`disasm.rs`) shells out to objdump. This module does the
// same job in the browser for ELF64 relocatable objects: parse the section
// table, symbol table, and relocations, then disassemble every executable
// section and resolve branch targets and external references to symbols.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.GlccDisasm = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const EM_X86_64 = 62;
  const EM_AARCH64 = 183;
  const EM_RISCV = 243;
  const EM_PPC64 = 21;

  const SHT_PROGBITS = 1;
  const SHT_SYMTAB = 2;
  const SHT_RELA = 4;
  const SHT_REL = 9;
  const SHF_EXECINSTR = 0x4;

  const STT_OBJECT = 1;
  const STT_FUNC = 2;
  const STT_SECTION = 3;
  const STT_FILE = 4;

  const MAX_SAFE = Number.MAX_SAFE_INTEGER;

  const X86_64_RELOCS = {
    0: 'R_X86_64_NONE',
    1: 'R_X86_64_64',
    2: 'R_X86_64_PC32',
    3: 'R_X86_64_GOT32',
    4: 'R_X86_64_PLT32',
    5: 'R_X86_64_COPY',
    6: 'R_X86_64_GLOB_DAT',
    7: 'R_X86_64_JUMP_SLOT',
    8: 'R_X86_64_RELATIVE',
    9: 'R_X86_64_GOTPCREL',
    10: 'R_X86_64_32',
    11: 'R_X86_64_32S',
    12: 'R_X86_64_16',
    13: 'R_X86_64_PC16',
    14: 'R_X86_64_8',
    15: 'R_X86_64_PC8',
    16: 'R_X86_64_DTPMOD64',
    17: 'R_X86_64_DTPOFF64',
    18: 'R_X86_64_TPOFF64',
    19: 'R_X86_64_TLSGD',
    20: 'R_X86_64_TLSLD',
    21: 'R_X86_64_DTPOFF32',
    22: 'R_X86_64_GOTTPOFF',
    23: 'R_X86_64_TPOFF32',
    24: 'R_X86_64_PC64',
    25: 'R_X86_64_GOTOFF64',
    26: 'R_X86_64_GOTPC32',
    41: 'R_X86_64_GOTPCRELX',
    42: 'R_X86_64_REX_GOTPCRELX',
  };

  const AARCH64_RELOCS = {
    256: 'R_AARCH64_NONE',
    257: 'R_AARCH64_ABS64',
    258: 'R_AARCH64_ABS32',
    259: 'R_AARCH64_ABS16',
    260: 'R_AARCH64_PREL64',
    261: 'R_AARCH64_PREL32',
    262: 'R_AARCH64_PREL16',
    274: 'R_AARCH64_ADR_PREL_LO21',
    275: 'R_AARCH64_ADR_PREL_PG_HI21',
    276: 'R_AARCH64_ADR_PREL_PG_HI21_NC',
    277: 'R_AARCH64_ADD_ABS_LO12_NC',
    278: 'R_AARCH64_LDST8_ABS_LO12_NC',
    282: 'R_AARCH64_JUMP26',
    283: 'R_AARCH64_CALL26',
    284: 'R_AARCH64_LDST16_ABS_LO12_NC',
    285: 'R_AARCH64_LDST32_ABS_LO12_NC',
    286: 'R_AARCH64_LDST64_ABS_LO12_NC',
    311: 'R_AARCH64_ADR_GOT_PAGE',
    312: 'R_AARCH64_LD64_GOT_LO12_NC',
  };

  const RISCV_RELOCS = {
    0: 'R_RISCV_NONE',
    1: 'R_RISCV_32',
    2: 'R_RISCV_64',
    3: 'R_RISCV_RELATIVE',
    4: 'R_RISCV_COPY',
    5: 'R_RISCV_JUMP_SLOT',
    16: 'R_RISCV_BRANCH',
    17: 'R_RISCV_JAL',
    18: 'R_RISCV_CALL',
    19: 'R_RISCV_CALL_PLT',
    20: 'R_RISCV_GOT_HI20',
    21: 'R_RISCV_TLS_GOT_HI20',
    22: 'R_RISCV_TLS_GD_HI20',
    23: 'R_RISCV_PCREL_HI20',
    24: 'R_RISCV_PCREL_LO12_I',
    25: 'R_RISCV_PCREL_LO12_S',
    26: 'R_RISCV_HI20',
    27: 'R_RISCV_LO12_I',
    28: 'R_RISCV_LO12_S',
    29: 'R_RISCV_TPREL_HI20',
    30: 'R_RISCV_TPREL_LO12_I',
    31: 'R_RISCV_TPREL_LO12_S',
    32: 'R_RISCV_TPREL_ADD',
    33: 'R_RISCV_ADD8',
    34: 'R_RISCV_ADD16',
    35: 'R_RISCV_ADD32',
    36: 'R_RISCV_ADD64',
    37: 'R_RISCV_SUB8',
    38: 'R_RISCV_SUB16',
    39: 'R_RISCV_SUB32',
    40: 'R_RISCV_SUB64',
    43: 'R_RISCV_ALIGN',
    44: 'R_RISCV_RVC_BRANCH',
    45: 'R_RISCV_RVC_JUMP',
    51: 'R_RISCV_RELAX',
    52: 'R_RISCV_SUB6',
  };

  const PPC64_RELOCS = {
    0: 'R_PPC64_NONE',
    1: 'R_PPC64_ADDR32',
    2: 'R_PPC64_ADDR24',
    3: 'R_PPC64_ADDR16',
    4: 'R_PPC64_ADDR16_LO',
    5: 'R_PPC64_ADDR16_HI',
    6: 'R_PPC64_ADDR16_HA',
    7: 'R_PPC64_ADDR14',
    10: 'R_PPC64_REL24',
    11: 'R_PPC64_REL14',
    14: 'R_PPC64_GOT16',
    15: 'R_PPC64_GOT16_LO',
    16: 'R_PPC64_GOT16_HI',
    17: 'R_PPC64_GOT16_HA',
    18: 'R_PPC64_PLTREL24',
    19: 'R_PPC64_COPY',
    20: 'R_PPC64_GLOB_DAT',
    21: 'R_PPC64_JMP_SLOT',
    22: 'R_PPC64_RELATIVE',
    26: 'R_PPC64_REL32',
    27: 'R_PPC64_PLT32',
    28: 'R_PPC64_PLTREL32',
    38: 'R_PPC64_ADDR64',
    39: 'R_PPC64_ADDR16_HIGHER',
    40: 'R_PPC64_ADDR16_HIGHERA',
    47: 'R_PPC64_TOC16',
    48: 'R_PPC64_TOC16_LO',
    49: 'R_PPC64_TOC16_HI',
    50: 'R_PPC64_TOC16_HA',
    56: 'R_PPC64_ADDR16_DS',
    57: 'R_PPC64_ADDR16_LO_DS',
    58: 'R_PPC64_GOT16_DS',
    59: 'R_PPC64_GOT16_LO_DS',
    64: 'R_PPC64_TOC16_LO_DS',
  };

  function archFor(machine) {
    switch (machine) {
      case EM_X86_64:
        return {
          name: 'x86-64',
          format: 'elf64-x86-64',
          capstoneArch: 'ARCH_X86',
          capstoneModes: ['MODE_64'],
          intel: true,
          branchRelocs: new Set([2, 4, 13, 15, 24]),
          relocNames: X86_64_RELOCS,
          relocPrefix: 'R_X86_64_',
        };
      case EM_AARCH64:
        return {
          name: 'aarch64',
          format: 'elf64-littleaarch64',
          capstoneArch: 'ARCH_ARM64',
          capstoneModes: ['MODE_ARM'],
          branchRelocs: new Set([282, 283]),
          relocNames: AARCH64_RELOCS,
          relocPrefix: 'R_AARCH64_',
        };
      case EM_RISCV:
        return {
          name: 'riscv64',
          format: 'elf64-littleriscv',
          capstoneArch: 'ARCH_RISCV',
          capstoneModes: ['MODE_RISCV64'],
          branchRelocs: new Set([16, 17, 18, 19, 44, 45]),
          relocNames: RISCV_RELOCS,
          relocPrefix: 'R_RISCV_',
        };
      case EM_PPC64:
        return {
          name: 'ppc64',
          format: 'elf64-powerpc',
          capstoneArch: 'ARCH_PPC',
          capstoneModes: ['MODE_64', 'MODE_BIG_ENDIAN'],
          branchRelocs: new Set([10, 11, 18, 26, 27, 28]),
          relocNames: PPC64_RELOCS,
          relocPrefix: 'R_PPC64_',
        };
      default:
        return null;
    }
  }

  function fail(message) {
    throw new Error(message);
  }

  function hex(value, width) {
    return value.toString(16).padStart(width || 0, '0');
  }

  function parseElf(bytes) {
    if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
    if (bytes.length < 64) fail('not an ELF object (file is too short)');
    if (bytes[0] !== 0x7f || bytes[1] !== 0x45 || bytes[2] !== 0x4c || bytes[3] !== 0x46) {
      fail('not an ELF object');
    }
    if (bytes[4] !== 2) fail('only 64-bit ELF objects are supported in the browser');
    if (bytes[5] !== 1 && bytes[5] !== 2) fail('only little- or big-endian ELF objects are supported in the browser');
    const littleEndian = bytes[5] === 1;

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const bound = (offset, size) => {
      if (offset < 0 || offset + size > view.byteLength) fail('truncated ELF object');
    };
    const u8 = (offset) => {
      bound(offset, 1);
      return view.getUint8(offset);
    };
    const u16 = (offset) => {
      bound(offset, 2);
      return view.getUint16(offset, littleEndian);
    };
    const u32 = (offset) => {
      bound(offset, 4);
      return view.getUint32(offset, littleEndian);
    };
    const u64 = (offset) => {
      bound(offset, 8);
      const value = view.getBigUint64(offset, littleEndian);
      if (value > BigInt(MAX_SAFE)) fail('ELF value is too large for the browser parser');
      return Number(value);
    };
    const i64 = (offset) => {
      bound(offset, 8);
      const value = view.getBigInt64(offset, littleEndian);
      if (value > BigInt(MAX_SAFE) || value < BigInt(-MAX_SAFE)) fail('ELF addend is too large');
      return Number(value);
    };

    const machine = u16(18);
    const sectionOffset = u64(40);
    const sectionEntrySize = u16(58);
    let sectionCount = u16(60);
    let sectionNameIndex = u16(62);
    if (sectionOffset === 0 || sectionEntrySize < 64) fail('ELF object has no section table');
    if (sectionCount === 0) sectionCount = u64(sectionOffset + 32);
    if (sectionNameIndex === 0xffff) sectionNameIndex = u32(sectionOffset + 40);
    bound(sectionOffset, sectionCount * sectionEntrySize);

    const section = (index) => {
      if (index >= sectionCount) fail('ELF section index is out of range');
      const at = sectionOffset + index * sectionEntrySize;
      return {
        index,
        nameOffset: u32(at),
        type: u32(at + 4),
        flags: u64(at + 8),
        address: u64(at + 16),
        offset: u64(at + 24),
        size: u64(at + 32),
        link: u32(at + 40),
        info: u32(at + 44),
        entrySize: u64(at + 56),
      };
    };

    const sections = [];
    for (let i = 0; i < sectionCount; i++) sections.push(section(i));

    const text = new TextDecoder();
    const stringAt = (table, offset) => {
      if (!table || offset >= table.size) return '';
      const start = table.offset + offset;
      const limit = Math.min(table.offset + table.size, bytes.length);
      let end = start;
      while (end < limit && bytes[end] !== 0) end++;
      return text.decode(bytes.subarray(start, end));
    };

    const nameTable = sections[sectionNameIndex];
    for (const item of sections) item.name = stringAt(nameTable, item.nameOffset);

    const symbolTables = new Map();
    for (const table of sections) {
      if (table.type !== SHT_SYMTAB) continue;
      const strings = sections[table.link];
      const entrySize = table.entrySize || 24;
      const count = Math.floor(table.size / entrySize);
      const symbols = [];
      for (let i = 0; i < count; i++) {
        const at = table.offset + i * entrySize;
        const info = u8(at + 4);
        const name = stringAt(strings, u32(at));
        symbols.push({
          index: i,
          name,
          binding: info >> 4,
          type: info & 0xf,
          section: u16(at + 6),
          value: u64(at + 8),
          size: u64(at + 16),
        });
      }
      symbolTables.set(table.index, symbols);
    }

    const relocations = new Map();
    for (const table of sections) {
      if (table.type !== SHT_RELA && table.type !== SHT_REL) continue;
      const symbols = symbolTables.get(table.link) || [];
      const entrySize = table.entrySize || (table.type === SHT_RELA ? 24 : 16);
      const count = Math.floor(table.size / entrySize);
      const entries = [];
      for (let i = 0; i < count; i++) {
        const at = table.offset + i * entrySize;
        const info = view.getBigUint64(at + 8, littleEndian);
        const symbolIndex = Number(info >> 32n);
        const type = Number(info & 0xffffffffn);
        const addend = table.type === SHT_RELA ? i64(at + 16) : 0;
        const symbol = symbols[symbolIndex];
        entries.push({
          offset: u64(at),
          type,
          symbolIndex,
          symbol: symbol && symbol.name ? symbol.name : '',
          addend,
        });
      }
      const target = table.info;
      if (!relocations.has(target)) relocations.set(target, []);
      relocations.get(target).push(...entries);
    }
    for (const entries of relocations.values()) entries.sort((a, b) => a.offset - b.offset);

    return { machine, format: archFor(machine), sections, symbolTables, relocations };
  }

  function symbolRank(symbol) {
    let rank = symbol.type === STT_FUNC ? 0 : symbol.type === STT_OBJECT ? 1 : 2;
    if (symbol.binding !== 1) rank += 3; // STB_GLOBAL = 1
    return rank;
  }

  function sectionSymbols(elf, sectionIndex) {
    const symbols = [];
    for (const table of elf.symbolTables.values()) {
      for (const symbol of table) {
        if (symbol.section !== sectionIndex || !symbol.name) continue;
        if (symbol.type === STT_SECTION || symbol.type === STT_FILE) continue;
        symbols.push(symbol);
      }
    }
    symbols.sort((a, b) => a.value - b.value || symbolRank(a) - symbolRank(b));
    return symbols;
  }

  // Resolve an address to the nearest symbol that contains it. Function sizes
  // are what let a branch into the middle of a function read as `name+0xN`;
  // zero-sized local labels are used only when the address matches exactly.
  function resolveAddress(symbols, address) {
    let lo = 0;
    let hi = symbols.length - 1;
    let best = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (symbols[mid].value <= address) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    for (let i = best; i >= 0; i--) {
      const symbol = symbols[i];
      const offset = address - symbol.value;
      if (offset === 0) return symbol.name;
      if (symbol.size > 0 && offset < symbol.size) return symbol.name + '+0x' + hex(offset);
    }
    return null;
  }

  function labelsByAddress(symbols) {
    const labels = new Map();
    for (const symbol of symbols) {
      const names = labels.get(symbol.value);
      if (!names) labels.set(symbol.value, [symbol.name]);
      else if (!names.includes(symbol.name)) names.push(symbol.name);
    }
    return labels;
  }

  function isDirectBranch(mnemonic) {
    return /^(call|j[a-z]+|loop[a-z]*|b[a-z]*|b\.[a-z]+|cbz|cbnz|tbz|tbnz|jal|j|beq|bne|blt|bge|bltu|bgeu|beqz|bnez|blez|bgez|bltz|bgtz|bgt|ble|bgtu|bleu|c\.j|c\.jal|c\.beqz|c\.bnez)$/.test(mnemonic);
  }

  function targetToken(operands) {
    const comma = operands.lastIndexOf(',');
    const head = comma < 0 ? 0 : comma + 1;
    const rest = operands.slice(head);
    const space = /^\s*/.exec(rest)[0];
    const token = rest.slice(space.length).trim();
    if (!/^#?-?(?:0x[0-9a-f]+|\d+)$/i.test(token)) return null;
    const number = token.replace(/^#/, '');
    const value = /^-?0x/i.test(number)
      ? (number.startsWith('-') ? -parseInt(number.slice(3), 16) : parseInt(number.slice(2), 16))
      : parseInt(number, 10);
    return {
      prefix: operands.slice(0, head) + space,
      value,
    };
  }

  function replaceTarget(operands, target, replacement) {
    return target.prefix + replacement;
  }

  function relocationText(relocation) {
    const name = relocation.symbol || 'sym' + relocation.symbolIndex;
    if (relocation.addend > 0) return name + '+0x' + hex(relocation.addend);
    if (relocation.addend < 0) return name + '-0x' + hex(-relocation.addend);
    return name;
  }

  function relocationTypeName(arch, relocation) {
    return arch.relocNames[relocation.type] || arch.relocPrefix + relocation.type;
  }

  function relocationsIn(entries, start, end) {
    if (!entries || !entries.length) return [];
    let lo = 0;
    let hi = entries.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (entries[mid].offset < start) lo = mid + 1;
      else hi = mid;
    }
    const found = [];
    for (let i = lo; i < entries.length && entries[i].offset < end; i++) found.push(entries[i]);
    return found;
  }

  function formatRelocations(arch, entries) {
    const lines = [];
    for (const entry of entries) {
      lines.push(
        '\t\t' + hex(entry.offset, 8) + ': ' + relocationTypeName(arch, entry) + '\t' + relocationText(entry),
      );
    }
    return lines;
  }

  function disassembleSection(bytes, section, elf, arch, decoder) {
    const symbols = sectionSymbols(elf, section.index);
    const labels = labelsByAddress(symbols);
    const relocations = elf.relocations.get(section.index);
    const code = bytes.subarray(section.offset, section.offset + section.size);
    const lines = ['Disassembly of section ' + section.name + ':', ''];
    const emittedLabels = new Set();
    const emittedRelocations = new Set();

    const emitLabel = (address) => {
      const names = labels.get(address);
      if (!names) return;
      const key = address + ':' + names.join(',');
      if (emittedLabels.has(key)) return;
      emittedLabels.add(key);
      if (lines[lines.length - 1] !== '') lines.push('');
      for (const name of names) lines.push(hex(address, 16) + ' <' + name + '>:');
    };

    const emitRelocations = (start, end) => {
      const entries = relocationsIn(relocations, start, end).filter((entry) => !emittedRelocations.has(entry.offset));
      if (!entries.length) return;
      for (const entry of entries) emittedRelocations.add(entry.offset);
      lines.push(...formatRelocations(arch, entries));
    };

    if (!labels.has(0)) lines.push(hex(0, 16) + ' <' + section.name + '>:');

    let position = 0;
    while (position < code.length) {
      let instructions = null;
      try {
        instructions = decoder.disasm(code.subarray(position), position);
      } catch (error) {
        instructions = null;
      }
      if (!instructions || instructions.length === 0) {
        emitLabel(position);
        lines.push('\t' + hex(position, 8) + ':\t.byte\t0x' + hex(code[position], 2));
        emitRelocations(position, position + 1);
        position += 1;
        continue;
      }
      let consumed = position;
      for (const instruction of instructions) {
        const address = Number(instruction.address);
        const size = instruction.size || 1;
        if (address < position || address >= code.length) break;
        emitLabel(address);
        let operands = instruction.op_str || '';
        if (isDirectBranch(instruction.mnemonic)) {
          const here = relocationsIn(relocations, address, address + size);
          const branchRelocation = here.find((entry) => arch.branchRelocs.has(entry.type));
          if (branchRelocation) {
            const target = targetToken(operands);
            if (target) operands = replaceTarget(operands, target, branchRelocation.symbol || relocationText(branchRelocation));
          } else {
            const target = targetToken(operands);
            if (target) {
              const symbol = resolveAddress(symbols, target.value);
              if (symbol) operands = replaceTarget(operands, target, symbol);
            }
          }
        }
        lines.push('\t' + hex(address, 8) + ':\t' + instruction.mnemonic + (operands ? '\t' + operands : ''));
        emitRelocations(address, address + size);
        consumed = address + size;
      }
      if (consumed <= position) {
        emitLabel(position);
        lines.push('\t' + hex(position, 8) + ':\t.byte\t0x' + hex(code[position], 2));
        emitRelocations(position, position + 1);
        position += 1;
      } else {
        position = consumed;
      }
    }
    emitRelocations(0, code.length);
    lines.push('');
    return lines;
  }

  function disassembleObject(bytes, capstone) {
    if (!capstone || typeof capstone.Capstone !== 'function') fail('Capstone is not loaded');
    const elf = parseElf(bytes);
    const arch = elf.format;
    if (!arch) fail('unsupported ELF machine type ' + elf.machine + ' in the browser');
    if (
      typeof capstone[arch.capstoneArch] !== 'number' ||
      !arch.capstoneModes.every((mode) => typeof capstone[mode] === 'number')
    ) {
      fail('this Capstone build does not support ' + arch.name);
    }
    const capstoneMode = arch.capstoneModes.reduce((mode, name) => mode | capstone[name], 0);

    let decoder = null;
    try {
      decoder = new capstone.Capstone(capstone[arch.capstoneArch], capstoneMode);
      if (arch.intel && typeof decoder.option === 'function') {
        decoder.option(capstone.OPT_SYNTAX, capstone.OPT_SYNTAX_INTEL);
      }
      const output = ['file format ' + arch.format, ''];
      const executable = elf.sections.filter(
        (section) => section.type === SHT_PROGBITS && (section.flags & SHF_EXECINSTR) && section.size > 0,
      );
      if (!executable.length) {
        output.push('(no executable sections)', '');
      } else {
        for (const section of executable) {
          output.push(...disassembleSection(bytes, section, elf, arch, decoder));
        }
      }
      return output.join('\n').replace(/\n+$/, '\n');
    } finally {
      if (decoder) {
        try {
          decoder.close();
        } catch (error) {
          // The instance may already be unusable after a decoding error.
        }
      }
    }
  }

  // ------------------------------------------------------------------------
  // WebAssembly -> WAT text (the wasm backend's panel view).
  //
  // A small disassembler for the modules glcc emits (MVP + bulk
  // memory): sections are decoded into WAT declarations with
  // resolved names (exports, env imports, types), and function
  // bodies are printed one instruction per line, indented by
  // block nesting. Anything outside that subset throws, and the
  // page falls back to its section summary.
  // ------------------------------------------------------------------------

  const WASM_VALTYPES = { 0x7f: 'i32', 0x7e: 'i64', 0x7d: 'f32', 0x7c: 'f64', 0x7b: 'v128', 0x70: 'funcref', 0x6f: 'externref' };
  const WASM_SIMPLE_OPS = {
    0x00: 'unreachable', 0x01: 'nop', 0x0f: 'return', 0x1a: 'drop', 0x1b: 'select',
    0x45: 'i32.eqz', 0x46: 'i32.eq', 0x47: 'i32.ne', 0x48: 'i32.lt_s', 0x49: 'i32.lt_u',
    0x4a: 'i32.gt_s', 0x4b: 'i32.gt_u', 0x4c: 'i32.le_s', 0x4d: 'i32.le_u', 0x4e: 'i32.ge_s', 0x4f: 'i32.ge_u',
    0x50: 'i64.eqz', 0x51: 'i64.eq', 0x52: 'i64.ne', 0x53: 'i64.lt_s', 0x54: 'i64.lt_u',
    0x55: 'i64.gt_s', 0x56: 'i64.gt_u', 0x57: 'i64.le_s', 0x58: 'i64.le_u', 0x59: 'i64.ge_s', 0x5a: 'i64.ge_u',
    0x5b: 'f32.eq', 0x5c: 'f32.ne', 0x5d: 'f32.lt', 0x5e: 'f32.gt', 0x5f: 'f32.le', 0x60: 'f32.ge',
    0x61: 'f64.eq', 0x62: 'f64.ne', 0x63: 'f64.lt', 0x64: 'f64.gt', 0x65: 'f64.le', 0x66: 'f64.ge',
    0x67: 'i32.clz', 0x68: 'i32.ctz', 0x69: 'i32.popcnt', 0x6a: 'i32.add', 0x6b: 'i32.sub', 0x6c: 'i32.mul',
    0x6d: 'i32.div_s', 0x6e: 'i32.div_u', 0x6f: 'i32.rem_s', 0x70: 'i32.rem_u', 0x71: 'i32.and', 0x72: 'i32.or',
    0x73: 'i32.xor', 0x74: 'i32.shl', 0x75: 'i32.shr_s', 0x76: 'i32.shr_u', 0x77: 'i32.rotl', 0x78: 'i32.rotr',
    0x79: 'i64.clz', 0x7a: 'i64.ctz', 0x7b: 'i64.popcnt', 0x7c: 'i64.add', 0x7d: 'i64.sub', 0x7e: 'i64.mul',
    0x7f: 'i64.div_s', 0x80: 'i64.div_u', 0x81: 'i64.rem_s', 0x82: 'i64.rem_u', 0x83: 'i64.and', 0x84: 'i64.or',
    0x85: 'i64.xor', 0x86: 'i64.shl', 0x87: 'i64.shr_s', 0x88: 'i64.shr_u', 0x89: 'i64.rotl', 0x8a: 'i64.rotr',
    0x8b: 'f32.abs', 0x8c: 'f32.neg', 0x8d: 'f32.ceil', 0x8e: 'f32.floor', 0x8f: 'f32.trunc', 0x90: 'f32.nearest',
    0x91: 'f32.sqrt', 0x92: 'f32.add', 0x93: 'f32.sub', 0x94: 'f32.mul', 0x95: 'f32.div', 0x96: 'f32.min',
    0x97: 'f32.max', 0x98: 'f32.copysign',
    0x99: 'f64.abs', 0x9a: 'f64.neg', 0x9b: 'f64.ceil', 0x9c: 'f64.floor', 0x9d: 'f64.trunc', 0x9e: 'f64.nearest',
    0x9f: 'f64.sqrt', 0xa0: 'f64.add', 0xa1: 'f64.sub', 0xa2: 'f64.mul', 0xa3: 'f64.div', 0xa4: 'f64.min',
    0xa5: 'f64.max', 0xa6: 'f64.copysign',
    0xa7: 'i32.wrap_i64', 0xa8: 'i32.trunc_f32_s', 0xa9: 'i32.trunc_f32_u', 0xaa: 'i32.trunc_f64_s',
    0xab: 'i32.trunc_f64_u', 0xac: 'i64.extend_i32_s', 0xad: 'i64.extend_i32_u', 0xae: 'i64.trunc_f32_s',
    0xaf: 'i64.trunc_f32_u', 0xb0: 'i64.trunc_f64_s', 0xb1: 'i64.trunc_f64_u', 0xb2: 'f32.convert_i32_s',
    0xb3: 'f32.convert_i32_u', 0xb4: 'f32.convert_i64_s', 0xb5: 'f32.convert_i64_u', 0xb6: 'f32.demote_f64',
    0xb7: 'f64.convert_i32_s', 0xb8: 'f64.convert_i32_u', 0xb9: 'f64.convert_i64_s', 0xba: 'f64.convert_i64_u',
    0xbb: 'f64.promote_f32', 0xbc: 'i32.reinterpret_f32', 0xbd: 'i64.reinterpret_f64', 0xbe: 'f32.reinterpret_i32',
    0xbf: 'f64.reinterpret_i64', 0xc0: 'i32.extend8_s', 0xc1: 'i32.extend16_s', 0xc2: 'i64.extend8_s',
    0xc3: 'i64.extend16_s', 0xc4: 'i64.extend32_s',
  };
  // Load/store opcodes 0x28..0x3e: [name, natural align log2].
  const WASM_MEM_OPS = {
    0x28: ['i32.load', 2], 0x29: ['i64.load', 3], 0x2a: ['f32.load', 2], 0x2b: ['f64.load', 3],
    0x2c: ['i32.load8_s', 0], 0x2d: ['i32.load8_u', 0], 0x2e: ['i32.load16_s', 1], 0x2f: ['i32.load16_u', 1],
    0x30: ['i64.load8_s', 0], 0x31: ['i64.load8_u', 0], 0x32: ['i64.load16_s', 1], 0x33: ['i64.load16_u', 1],
    0x34: ['i64.load32_s', 2], 0x35: ['i64.load32_u', 2],
    0x36: ['i32.store', 2], 0x37: ['i64.store', 3], 0x38: ['f32.store', 2], 0x39: ['f64.store', 3],
    0x3a: ['i32.store8', 0], 0x3b: ['i32.store16', 1], 0x3c: ['i64.store8', 0], 0x3d: ['i64.store16', 1],
    0x3e: ['i64.store32', 2],
  };
  const WASM_FC_OPS = {
    0: 'i32.trunc_sat_f32_s', 1: 'i32.trunc_sat_f32_u', 2: 'i32.trunc_sat_f64_s', 3: 'i32.trunc_sat_f64_u',
    4: 'i64.trunc_sat_f32_s', 5: 'i64.trunc_sat_f32_u', 6: 'i64.trunc_sat_f64_s', 7: 'i64.trunc_sat_f64_u',
  };

  function wasmReader(bytes, start, end) {
    let pos = start;
    const need = (n) => {
      if (pos + n > end) fail('truncated wasm module');
    };
    return {
      get pos() { return pos; },
      set pos(v) { pos = v; },
      get end() { return end; },
      byte() {
        need(1);
        return bytes[pos++];
      },
      bytes(n) {
        need(n);
        const out = bytes.subarray(pos, pos + n);
        pos += n;
        return out;
      },
      uleb() {
        let result = 0n;
        let shift = 0n;
        for (;;) {
          const b = this.byte();
          result |= BigInt(b & 0x7f) << shift;
          shift += 7n;
          if (!(b & 0x80)) break;
          if (shift > 64n) fail('oversized LEB128 in wasm module');
        }
        return result;
      },
      sleb() {
        let result = 0n;
        let shift = 0n;
        let b = 0;
        for (;;) {
          b = this.byte();
          result |= BigInt(b & 0x7f) << shift;
          shift += 7n;
          if (!(b & 0x80)) break;
          if (shift > 64n) fail('oversized LEB128 in wasm module');
        }
        if (b & 0x40) result -= 1n << shift;
        return result;
      },
      num() {
        return Number(this.uleb());
      },
      name() {
        const n = this.num();
        return new TextDecoder().decode(this.bytes(n));
      },
      valtype() {
        const b = this.byte();
        const t = WASM_VALTYPES[b];
        if (!t) fail('unknown wasm value type 0x' + hex(b, 2));
        return t;
      },
      limits() {
        const flag = this.byte();
        const min = this.num();
        const max = flag & 1 ? this.num() : null;
        return max === null ? String(min) : `${min} ${max}`;
      },
      done() {
        return pos >= end;
      },
    };
  }

  function wasmFloatText(v) {
    if (Number.isNaN(v)) return 'nan';
    if (v === Infinity) return 'inf';
    if (v === -Infinity) return '-inf';
    return Number.isInteger(v) ? v.toFixed(1) : String(v);
  }

  function wasmStringText(bytes) {
    let out = '';
    for (const b of bytes) {
      if (b === 0x22) out += '\\22';
      else if (b === 0x5c) out += '\\\\';
      else if (b >= 0x20 && b < 0x7f) out += String.fromCharCode(b);
      else out += '\\' + hex(b, 2);
    }
    return out;
  }

  function disassembleWasm(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.length < 8 || bytes[0] !== 0 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
      fail('not a WebAssembly module');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const top = wasmReader(bytes, 8, bytes.length);

    const types = []; // {params:[], results:[]}
    const funcTypes = []; // defined+imported func index -> type index
    const funcNames = new Map(); // func index -> display name (no $)
    const imports = []; // {module,name,kind,...}
    const globals = []; // {type,mut,init:[lines]}
    const exports = []; // {name,kind,index}
    const exportName = (kind, index) => {
      const hit = exports.find((e) => e.kind === kind && e.index === index);
      return hit ? hit.name : null;
    };
    const funcRef = (index) => '$' + (funcNames.get(index) || 'f' + index);
    const typeRef = (index) => '$t' + index;

    let startFunc = null;
    const elemLines = [];
    const dataLines = [];
    const tableLines = [];
    const memoryLines = [];
    let codeBodies = []; // raw {start,end} per defined func, filled in section 10

    // Decode one instruction at the reader; returns its WAT text
    // or special markers for block structure handled by caller.
    function decodeInstr(r) {
      const op = r.byte();
      const memarg = (natural) => {
        const align = r.num();
        const offset = r.num();
        const parts = [];
        if (offset) parts.push('offset=' + offset);
        if (align !== natural) parts.push('align=' + 2 ** align);
        return parts.length ? ' ' + parts.join(' ') : '';
      };
      switch (op) {
        case 0x02:
        case 0x03:
        case 0x04: {
          const kind = op === 0x02 ? 'block' : op === 0x03 ? 'loop' : 'if';
          const bt = r.sleb();
          let suffix = '';
          if (bt === -64n) {
            // empty blocktype
          } else if (bt < 0n) {
            const t = WASM_VALTYPES[Number(bt + 128n)];
            if (!t) fail('unknown blocktype in wasm module');
            suffix = ` (result ${t})`;
          } else {
            suffix = ` (type ${typeRef(Number(bt))})`;
          }
          return { text: kind + suffix, open: true };
        }
        case 0x05:
          return { text: 'else', else_: true };
        case 0x0b:
          return { text: 'end', close: true };
        case 0x0c:
          return { text: 'br ' + r.num() };
        case 0x0d:
          return { text: 'br_if ' + r.num() };
        case 0x0e: {
          const n = r.num();
          const targets = [];
          for (let i = 0; i < n; i++) targets.push(r.num());
          targets.push(r.num());
          return { text: 'br_table ' + targets.join(' ') };
        }
        case 0x10: {
          const idx = r.num();
          return { text: 'call ' + funcRef(idx) };
        }
        case 0x11: {
          const t = r.num();
          r.byte(); // table index
          return { text: `call_indirect (type ${typeRef(t)})` };
        }
        case 0x1c: {
          const n = r.num();
          const ts = [];
          for (let i = 0; i < n; i++) ts.push(r.valtype());
          return { text: 'select (result ' + ts.join(' ') + ')' };
        }
        case 0x20:
          return { text: 'local.get ' + r.num() };
        case 0x21:
          return { text: 'local.set ' + r.num() };
        case 0x22:
          return { text: 'local.tee ' + r.num() };
        case 0x23:
          return { text: 'global.get ' + r.num() };
        case 0x24:
          return { text: 'global.set ' + r.num() };
        case 0x3f:
          r.byte();
          return { text: 'memory.size' };
        case 0x40:
          r.byte();
          return { text: 'memory.grow' };
        case 0x41:
          return { text: 'i32.const ' + Number(r.sleb()) };
        case 0x42:
          return { text: 'i64.const ' + r.sleb().toString() };
        case 0x43: {
          const at = r.pos;
          r.bytes(4);
          return { text: 'f32.const ' + wasmFloatText(view.getFloat32(at, true)) };
        }
        case 0x44: {
          const at = r.pos;
          r.bytes(8);
          return { text: 'f64.const ' + wasmFloatText(view.getFloat64(at, true)) };
        }
        case 0xfc: {
          const sub = r.num();
          if (sub === 8) {
            const dataIdx = r.num();
            r.byte();
            return { text: `memory.init ${dataIdx}` };
          }
          if (sub === 9) return { text: 'data.drop ' + r.num() };
          if (sub === 10) {
            r.byte();
            r.byte();
            return { text: 'memory.copy' };
          }
          if (sub === 11) {
            r.byte();
            return { text: 'memory.fill' };
          }
          const name = WASM_FC_OPS[sub];
          if (!name) fail('unsupported 0xfc opcode ' + sub + ' in wasm module');
          return { text: name };
        }
        case 0xfe: {
          const sub = r.num();
          if (sub === 3) {
            r.byte();
            return { text: 'atomic.fence' };
          }
          const groups = [
            [0x10, 'load'], [0x17, 'store'], [0x1e, 'add'], [0x25, 'sub'], [0x2c, 'and'],
            [0x33, 'or'], [0x3a, 'xor'], [0x41, 'xchg'], [0x48, 'cmpxchg'],
          ];
          const g = groups.find(([base]) => sub >= base && sub < base + 7);
          if (!g) fail('unsupported 0xfe opcode ' + sub + ' in wasm module');
          const variants = ['i32', 'i64', 'i32_8u', 'i32_16u', 'i64_8u', 'i64_16u', 'i64_32u'];
          const align = r.num();
          const offset = r.num();
          return { text: `${variants[sub - g[0]]}.atomic.${g[1]} align=${2 ** align} offset=${offset}` };
        }
        default: {
          const mem = WASM_MEM_OPS[op];
          if (mem) return { text: mem[0] + memarg(mem[1]) };
          const simple = WASM_SIMPLE_OPS[op];
          if (simple) return { text: simple };
          fail('unsupported wasm opcode 0x' + hex(op, 2));
        }
      }
    }

    // Decode a flat instruction sequence (global init exprs) to
    // depth 0; returns the instruction texts.
    function decodeExpr(r) {
      const out = [];
      let depth = 0;
      for (;;) {
        const ins = decodeInstr(r);
        if (ins.close) {
          depth--;
          if (depth < 0) break;
          out.push(ins.text);
          continue;
        }
        if (ins.open) depth++;
        out.push(ins.text);
      }
      return out;
    }

    const lines = ['(module'];
    const sectionLines = { 1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 10: [], 11: [] };
    let funcSection = [];
    let codeSection = null;

    while (!top.done()) {
      const id = top.byte();
      const size = top.num();
      const secEnd = top.pos + size;
      if (secEnd > bytes.length) fail('truncated wasm section');
      const r = wasmReader(bytes, top.pos, secEnd);
      switch (id) {
        case 1: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            if (r.byte() !== 0x60) fail('unsupported wasm type form');
            const readVec = () => {
              const c = r.num();
              const ts = [];
              for (let j = 0; j < c; j++) ts.push(r.valtype());
              return ts;
            };
            const params = readVec();
            const results = readVec();
            types.push({ params, results });
            const ptxt = params.length ? ' (param' + params.map((t) => ' ' + t).join('') + ')' : '';
            const rtxt = results.length ? ' (result' + results.map((t) => ' ' + t).join('') + ')' : '';
            sectionLines[1].push(`  (type ${typeRef(i)} (func${ptxt}${rtxt}))`);
          }
          break;
        }
        case 2: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            const mod = r.name();
            const nm = r.name();
            const kind = r.byte();
            if (kind === 0) {
              const t = r.num();
              funcTypes.push(t);
              funcNames.set(funcTypes.length - 1, nm);
              imports.push({ module: mod, name: nm, kind, type: t });
              sectionLines[2].push(`  (import "${wasmStringText(new TextEncoder().encode(mod))}" "${wasmStringText(new TextEncoder().encode(nm))}" (func $${nm} (type ${typeRef(t)})))`);
            } else if (kind === 1) {
              const et = r.valtype();
              const lim = r.limits();
              imports.push({ module: mod, name: nm, kind });
              sectionLines[2].push(`  (import "${mod}" "${nm}" (table ${lim} ${et}))`);
            } else if (kind === 2) {
              const lim = r.limits();
              imports.push({ module: mod, name: nm, kind });
              sectionLines[2].push(`  (import "${mod}" "${nm}" (memory ${lim}))`);
            } else if (kind === 3) {
              const t = r.valtype();
              const mut = r.byte() ? ' (mut ' + t + ')' : ' ' + t;
              imports.push({ module: mod, name: nm, kind });
              sectionLines[2].push(`  (import "${mod}" "${nm}" (global${mut}))`);
            } else {
              fail('unsupported wasm import kind ' + kind);
            }
          }
          break;
        }
        case 3: {
          const n = r.num();
          for (let i = 0; i < n; i++) funcSection.push(r.num());
          break;
        }
        case 4: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            const et = r.valtype();
            const lim = r.limits();
            tableLines.push(`  (table ${lim} ${et})`);
          }
          break;
        }
        case 5: {
          const n = r.num();
          for (let i = 0; i < n; i++) memoryLines.push(`  (memory ${r.limits()})`);
          break;
        }
        case 6: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            const t = r.valtype();
            const mut = r.byte();
            const init = decodeExpr(r);
            globals.push({ type: t, mut: !!mut, init });
          }
          break;
        }
        case 7: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            const nm = r.name();
            const kind = r.byte();
            const index = r.num();
            exports.push({ name: nm, kind, index });
            if (kind === 0 && !funcNames.has(index)) funcNames.set(index, nm);
          }
          break;
        }
        case 8:
          startFunc = r.num();
          break;
        case 9: {
          const n = r.num();
          const readFuncVec = () => {
            const c = r.num();
            const fns = [];
            for (let i = 0; i < c; i++) fns.push(funcRef(r.num()));
            return fns;
          };
          for (let i = 0; i < n; i++) {
            const flag = r.num();
            if (flag === 0) {
              const off = decodeExpr(r);
              const fns = readFuncVec();
              elemLines.push(`  (elem (${off.join(' ')}) func ${fns.join(' ')})`);
            } else if (flag === 1 || flag === 3) {
              r.byte(); // elemkind
              const fns = readFuncVec();
              elemLines.push(`  (elem func ${fns.join(' ')})`);
            } else if (flag === 2 || flag === 5 || flag === 6 || flag === 7) {
              const tableIdx = flag === 2 || flag === 6 ? r.num() : 0;
              const off = flag === 2 || flag === 6 || flag === 7 ? decodeExpr(r) : [];
              r.byte(); // elemkind funcref
              const fns = readFuncVec();
              elemLines.push(`  (elem (table ${tableIdx}) (${off.join(' ')}) func ${fns.join(' ')})`);
            } else if (flag === 4) {
              const off = decodeExpr(r);
              const fns = readFuncVec();
              elemLines.push(`  (elem (${off.join(' ')}) func ${fns.join(' ')})`);
            } else {
              fail('unsupported wasm elem segment flag ' + flag);
            }
          }
          break;
        }
        case 10: {
          const n = r.num();
          codeSection = [];
          for (let i = 0; i < n; i++) {
            const bodySize = r.num();
            const bodyStart = r.pos;
            codeSection.push({ start: bodyStart, end: bodyStart + bodySize });
            r.pos = bodyStart + bodySize;
          }
          break;
        }
        case 11: {
          const n = r.num();
          for (let i = 0; i < n; i++) {
            const flag = r.num();
            if (flag === 0) {
              const off = decodeExpr(r);
              const len = r.num();
              const data = r.bytes(len);
              dataLines.push(wasmDataLine(off, data));
            } else if (flag === 1) {
              const len = r.num();
              dataLines.push(wasmDataLine(null, r.bytes(len)));
            } else if (flag === 2) {
              r.num(); // memory index
              const off = decodeExpr(r);
              const len = r.num();
              dataLines.push(wasmDataLine(off, r.bytes(len)));
            } else {
              fail('unsupported wasm data segment flag ' + flag);
            }
          }
          break;
        }
        default:
          break; // custom/other sections: skipped for display
      }
      top.pos = secEnd;
    }

    function wasmDataLine(off, data) {
      const shown = data.length > 64 ? data.subarray(0, 64) : data;
      const text = wasmStringText(shown) + (data.length > 64 ? '...' : '');
      const note = data.length > shown.length ? ` ;; ${data.length} bytes total` : '';
      return off ? `  (data (${off.join(' ')}) "${text}")${note}` : `  (data "${text}")${note}`;
    }

    for (const line of sectionLines[1]) lines.push(line);
    for (const line of sectionLines[2]) lines.push(line);
    for (const line of tableLines) lines.push(line);
    // Inline-exported memory/global declarations (wasm2wat style).
    const memExport = exportName(2, 0);
    memoryLines.forEach((line, i) => {
      lines.push(memExport && i === 0 ? line.replace('(memory ', `(memory (export "${memExport}") `) : line);
    });
    globals.forEach((g, i) => {
      const nm = exportName(3, i);
      const locked = g.mut ? `(mut ${g.type})` : g.type;
      lines.push(`  (global${nm ? ` (export "${nm}")` : ''} ${locked} (${g.init.join(' ')}))`);
    });
    for (const line of elemLines) lines.push(line);

    const nImports = funcTypes.length;
    funcSection.forEach((t) => funcTypes.push(t));

    if (codeSection) {
      codeSection.forEach((body, i) => {
        const funcIdx = nImports + i;
        const typeIdx = funcSection[i];
        const type = types[typeIdx] || { params: [], results: [] };
        const nm = funcNames.get(funcIdx);
        const exp = exportName(0, funcIdx);
        let header = `  (func $${nm || 'f' + funcIdx}`;
        if (exp) header += ` (export "${exp}")`;
        header += ` (type ${typeRef(typeIdx)})`;
        type.params.forEach((t, p) => {
          header += ` (param $p${p} ${t})`;
        });
        if (type.results.length) header += ` (result ${type.results.join(' ')})`;
        lines.push(header);

        const r = wasmReader(bytes, body.start, body.end);
        const localRuns = r.num();
        for (let runI = 0; runI < localRuns; runI++) {
          const count = r.num();
          const t = r.valtype();
          lines.push(`    (local ${Array(count).fill(t).join(' ')})`);
        }
        let depth = 0;
        while (!r.done()) {
          const ins = decodeInstr(r);
          if (ins.close) {
            depth--;
            if (depth < 0) break;
            lines.push('    ' + '  '.repeat(depth) + 'end');
            continue;
          }
          if (ins.else_) {
            lines.push('    ' + '  '.repeat(Math.max(depth - 1, 0)) + 'else');
            continue;
          }
          lines.push('    ' + '  '.repeat(depth) + ins.text);
          if (ins.open) depth++;
        }
        lines.push('  )');
      });
    }

    for (const line of dataLines) lines.push(line);
    if (startFunc !== null) lines.push(`  (start ${funcRef(startFunc)})`);
    lines.push(')');
    return lines.join('\n') + '\n';
  }

  return {
    disassembleObject,
    disassembleWasm,
    parseElf,
  };
});
