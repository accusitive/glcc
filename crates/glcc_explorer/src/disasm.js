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

  return {
    disassembleObject,
    parseElf,
  };
});
