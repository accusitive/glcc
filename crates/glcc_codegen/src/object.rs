//! Object emission: machine functions → bytes → a `glasm::assemble::Module`
//! → ELF. Intra-function branches and calls to strong local definitions
//! are patched directly; everything else becomes an ELF relocation with
//! an explicit type.

use glasm::assemble::{Module as AsmModule, Reloc, Section, Symbol, Target as RelocTarget};
use glasm::insn::SectionFlags;

use crate::FRAG_LOCAL;
use crate::frame;
use crate::isa::{EncOut, RelocReq, TargetIsa};
use crate::machine::{BlockId, MFunction, RelocKind, SymTarget};
use crate::ra;
use crate::sel;

use glcc_mir::{Const, DataReloc};

type NamedSyms = std::collections::HashMap<String, usize>;

pub struct Emitted {
    pub object: Vec<u8>,
    pub asm: String,
}

/// Encoded bytes of one function plus its pending link-time fields.
/// All offsets are function-relative until finalization.
struct TextBuilder {
    text: Vec<u8>,
    /// Byte offset of each block's first instruction.
    block_offsets: Vec<u32>,
    /// (field offset, target block).
    block_refs: Vec<(u32, u32)>,
    /// (table base, entry field offset, target block) for a jump table
    /// embedded in the instruction bytes.
    table_refs: Vec<(u32, u32, u32)>,
    /// (field offset, request, side-section occurrence) from instruction
    /// encoding. The third item names the `sides` entry a cross-section
    /// label resolves against, so repeated `.pushsection` blocks of the
    /// same name (e.g. many ALTERNATIVE sites) each reach their own copy.
    relocs: Vec<(u32, RelocReq, Option<usize>)>,
    /// Relocations against real symbols, resolved during finalization.
    out_relocs: Vec<Reloc>,
    /// Inline-asm side sections (fragment-relative reloc offsets).
    sides: Vec<crate::machine::AsmSideSection>,
    /// Half-open `sides` ranges, one per assembled asm fragment.
    side_groups: Vec<(usize, usize)>,
    /// Inline-asm text symbols at absolute offsets in `text`.
    text_symbols: Vec<(u32, crate::machine::AsmSideSymbol)>,
    /// (start, end, location) for each encoded instruction that came
    /// from source, function-relative.
    srclocs: Vec<(u32, u32, glcc_mir::Location)>,
    /// `(return address, landing pad)` per call instruction, function-
    /// relative once the blocks have all been encoded. A `None` landing pad
    /// is a call that has none: the entry keeps the personality from
    /// terminating on an IP it does not expect to throw.
    eh_sites: Vec<(u32, Option<BlockId>)>,
    /// End offset of each prologue instruction, function-relative.
    prologue_ends: Vec<u32>,
    /// `text` already appended to its section by the side-layout
    /// pass (subsection sides land after the function bytes).
    text_appended: bool,
}

/// Pad `data` with NOPs to an `align`-byte boundary. At speed
/// levels `align` is 16: hot loops are short, and whether one
/// straddles a fetch block decides how fast the front end feeds
/// it, an effect worth tens of percent on loop-buffer-bound code.
/// Size levels pass 1 and skip the padding entirely. Fixed-width
/// targets keep their instruction alignment (their lengths are
/// multiples of the pattern size by construction).
fn pad_nops(data: &mut Vec<u8>, isa: &'static dyn TargetIsa, align: usize) {
    if isa.name() == "riscv64" {
        // Compressed instructions keep lengths even but not
        // necessarily multiple of the 4-byte nop pattern; pad with
        // 2-byte c.nop units so the padding decodes as nops.
        debug_assert!(align % 2 == 0 && data.len() % 2 == 0);
        while !data.len().is_multiple_of(align) {
            data.extend_from_slice(&[0x01, 0x00]);
        }
        return;
    }
    let pat: &[u8] = match isa.name() {
        "x86_64" => &[0x90],
        "aarch64" => &[0x1f, 0x20, 0x03, 0xd5],
        "ppc64" => &[0x60, 0, 0, 0],
        other => panic!("pad_nops: no NOP pattern for target `{other}`; add one when adding the target"),
    };
    debug_assert_eq!(data.len() % pat.len(), 0, "fixed-width target lengths stay pattern-aligned");
    let mut i = 0;
    while !data.len().is_multiple_of(align) {
        data.push(pat[i % pat.len()]);
        i += 1;
    }
}

impl TextBuilder {
    fn new() -> Self {
        TextBuilder {
            text: Vec::new(),
            block_offsets: Vec::new(),
            block_refs: Vec::new(),
            table_refs: Vec::new(),
            relocs: Vec::new(),
            out_relocs: Vec::new(),
            sides: Vec::new(),
            side_groups: Vec::new(),
            text_symbols: Vec::new(),
            srclocs: Vec::new(),
            eh_sites: Vec::new(),
            prologue_ends: Vec::new(),
            text_appended: false,
        }
    }
}

pub fn emit(
    mir: &glcc_mir::Module,
    isa: &'static dyn TargetIsa,
    debug: bool,
    kernel_code_model: bool,
    pic: bool,
    want_asm: bool,
    asm_text: &str,
    opt_level: glcc_mir::OptLevel,
) -> Result<Emitted, String> {
    // Size levels trade alignment padding for bytes: functions and
    // loop headers pack back to back with no NOP sleds. Fixed-width
    // ISAs still need their minimum instruction alignment.
    let func_align: u64 = if opt_level.is_size() { isa.min_func_align() } else { 16 };
    // The printer's text is only wanted by humans (GLCC_NATIVE_DUMP)
    // or by callers that asked for it; the driver path throws it away,
    // so skip building ~11 MB of formatted text when nobody wants it.
    let want_asm = want_asm || std::env::var_os("GLCC_NATIVE_DUMP").is_some();
    let mut asm = AsmModule {
        sections: vec![Section {
            name: ".text".into(),
            flags: SectionFlags::Text,
            align: func_align,
            data: Vec::new(),
        }],
        symbols: Vec::new(),
        relocs: Vec::new(),
    };
    let mut printer = crate::printer::Printer::new();
    // COFF debug sections need the paired SECTION/SECREL relocations
    // the DWARF writer does not produce yet, so Windows objects drop
    // `-g` metadata for now rather than emitting something unlinkable.
    let debug = debug && !isa.coff();
    let mut debug_info = debug.then(|| {
        let mut lowered = glcc_dwarf::LoweredDebug::new();
        lowered.frame_base = glcc_dwarf::FrameBase::Register {
            register: crate::debug::frame_base_register(isa),
            offset: 0,
        };
        lowered
    });

    // Symbol indices, created lazily as targets appear.
    let mut func_syms: Vec<Option<usize>> = vec![None; mir.funcs.len()];
    let mut func_code_syms: Vec<Option<usize>> = vec![None; mir.funcs.len()];
    let mut extern_code_syms: Vec<Option<usize>> = vec![None; mir.externs.len()];
    let mut global_syms: Vec<Option<usize>> = vec![None; mir.globals.len()];
    let mut extern_syms: Vec<Option<usize>> = vec![None; mir.externs.len()];
    let mut func_text_offset: Vec<Option<u32>> = vec![None; mir.funcs.len()];
    let mut func_sections: Vec<Option<usize>> = vec![None; mir.funcs.len()];
    let mut named_syms: NamedSyms = NamedSyms::new();
    let (data_reloc64, data_reloc32) = isa.data_relocs();
    let descriptors = isa.function_descriptors();

    // Pre-create every symbol row so functions can reference data
    // defined later in the module. Pure declarations stay undeclared
    // unless something uses them: an unused undefined symbol is fatal
    // to MSVC's linker, and an included-but-unused header (tcl.h under
    // SQLITE_TEST, say) declares plenty of them.
    let used_globals = referenced_globals(mir);
    for (fi, f) in mir.funcs.iter_enumerated() {
        sym_index(&mut asm, &mut func_syms, fi.index(), true, &f.name, f.local, f.weak, false, false);
        if descriptors {
            sym_index(&mut asm, &mut func_code_syms, fi.index(), false, &format!(".{}", f.name), f.local, f.weak, false, false);
        }
    }
    for (gi, g) in mir.globals.iter_enumerated() {
        if g.external && !used_globals.contains(&gi) {
            continue;
        }
        sym_index(&mut asm, &mut global_syms, gi.index(), !g.external, &g.name, g.local, g.weak, g.external, g.tls);
    }
    // Global initializers can name externs without any function using
    // them; make those symbol rows now so emit_global can resolve them.
    for g in &mir.globals {
        for (_, reloc) in g.relocs.iter().chain(&g.relocs32) {
            if let DataReloc::FuncExtern { target } = reloc {
                let e = &mir.externs[target.index()];
                sym_index(&mut asm, &mut extern_syms, target.index(), false, &e.name, false, e.weak, true, false);
            }
        }
    }
    // GLCC_NATIVE_CENSUS=1: diagnostic mode — lower every function even
    // when unsupported features panic, emit an int3 stub for the
    // failures, and tally the panic messages. Used to survey which
    // feature gaps a large input hits.
    let census = std::env::var("GLCC_NATIVE_CENSUS").is_ok_and(|v| v == "1");
    let mut census_tally: Vec<(String, u32)> = Vec::new();
    let mut frames: Vec<crate::eh::FuncFrame> = Vec::new();

    for (fi, f) in mir.funcs.iter_enumerated() {
        if f.alias_of.is_some() {
            // Symbol aliases bind to the target definition after the
            // loop; emitting the forwarder body would re-resolve a
            // weak target to a strong override at link time.
            continue;
        }
        let lowered = if census {
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lower_function(isa, mir, fi, f, kernel_code_model, pic)));
            std::panic::set_hook(prev);
            match r {
                Ok(mf) => Some(mf),
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".into());
                    if let Some(e) = census_tally.iter_mut().find(|(m, _)| *m == msg) {
                        e.1 += 1;
                    } else {
                        census_tally.push((msg, 1));
                    }
                    None
                }
            }
        } else {
            Some(lower_function(isa, mir, fi, f, kernel_code_model, pic))
        };
        let sect = match &f.section {
            Some(name) => ensure_section(&mut asm, name, SectionFlags::Text),
            None => 0,
        };
        asm.sections[sect].align = asm.sections[sect].align.max(func_align);
        func_sections[fi.index()] = Some(sect);
        let Some(mf) = lowered else {
            let sym = func_syms[fi.index()].expect("function symbol");
            let start = asm.sections[sect].data.len() as u32;
            func_text_offset[fi.index()] = Some(start);
            if isa.big_endian() {
                asm.sections[sect].data.extend_from_slice(&[0x7F, 0xE0, 0x00, 0x08]); // trap
            } else {
                asm.sections[sect].data.push(0xCC); // int3 stub
            }
            define_function(
                &mut asm,
                sym,
                func_code_syms[fi.index()],
                sect,
                start,
                descriptors,
                data_reloc64,
                data_reloc32,
                isa.descriptor_bytes(),
            );
            continue;
        };
        if want_asm {
            printer.function(&mf, isa);
        }
        let sym = func_syms[fi.index()].expect("function symbol");
        // Functions start aligned (16 bytes at speed levels) so the
        // per-loop padding in `encode_function` (offsets relative
        // to the function) is also absolute alignment in the section.
        pad_nops(&mut asm.sections[sect].data, isa, func_align as usize);
        let start = asm.sections[sect].data.len() as u32;
        func_text_offset[fi.index()] = Some(start);
        let mut tb = TextBuilder::new();
        encode_function(isa, &mf, &mut tb, func_align as usize);
        emit_refptrs(&mut asm, &mut named_syms, &global_syms, &mf.refptrs, data_reloc64);
        if isa.float_pool_load_ops().is_some() {
            emit_float_pool(&mut asm, &mut named_syms, mir, isa.big_endian());
        }
        resolve_function_refs(
            isa,
            &mut tb,
            &mut asm,
            sect,
            start,
            &func_text_offset,
            &func_sections,
            &func_syms,
            &func_code_syms,
            &global_syms,
            &mut extern_syms,
            &mut extern_code_syms,
            &mut named_syms,
            mir,
            f.weak,
        );
        if !tb.text_appended {
            asm.sections[sect].data.extend_from_slice(&tb.text);
        }
        asm.relocs.append(&mut tb.out_relocs);
        define_function(
            &mut asm,
            sym,
            func_code_syms[fi.index()],
            sect,
            start,
            descriptors,
            data_reloc64,
            data_reloc32,
            isa.descriptor_bytes(),
        );
        if let Some(debug) = &mut debug_info {
            crate::debug::collect_function(debug, f, &mf, mir, tb.text.len() as u32, &tb.srclocs);
        }
        let sites: Vec<(u32, u32, Vec<u32>)> = tb
            .eh_sites
            .iter()
            .map(|&(ret, pad)| match pad {
                Some(b) => (ret, tb.block_offsets[b as usize], mf.blocks[b as usize].eh_filters.to_vec()),
                None => (ret, 0, Vec::new()),
            })
            .collect();
        let eh = mf.personality.map(|personality| {
            let ext = &mir.externs[personality.index()];
            let symbol = sym_index(&mut asm, &mut extern_syms, personality.index(), false, &ext.name, false, ext.weak, true, false);
            crate::eh::FuncEh {
                personality: symbol,
                personality_name: ext.name.clone(),
                type_table: mf.eh_type_table.clone(),
                sites,
                lsda: None,
            }
        });
        frames.push(crate::eh::FuncFrame {
            sect,
            start,
            len: tb.text.len() as u32,
            saved: mf.frame.saved_regs.iter().map(|p| p.hw).collect(),
            prologue_ends: tb.prologue_ends.clone(),
            stack_adjust: mf.frame.stack_adjust,
            no_frame_pointer: mf.frame.no_frame_pointer,
            eh,
        });
    }

    // Bind each alias symbol to its target definition's section and
    // offset (following chains), so the alias names this TU's body
    // even when the target is weak and a strong definition of the
    // target name wins the link.
    for (fi, f) in mir.funcs.iter_enumerated() {
        let Some(mut target) = f.alias_of else { continue };
        for _ in 0..mir.funcs.len() {
            match mir.funcs[target.index()].alias_of {
                Some(next) if next != target => target = next,
                _ => break,
            }
        }
        func_sections[fi.index()] = func_sections[target.index()];
        func_text_offset[fi.index()] = func_text_offset[target.index()];
        let sym = func_syms[fi.index()].expect("alias function symbol");
        let tsym = func_syms[target.index()].expect("alias target symbol");
        let (sect, value) = {
            let t = &asm.symbols[tsym];
            (t.sect, t.value)
        };
        asm.symbols[sym].sect = sect;
        asm.symbols[sym].value = value;
        asm.symbols[sym].defined = true;
        if descriptors {
            let csym = func_code_syms[fi.index()].expect("alias function code symbol");
            let ctsym = func_code_syms[target.index()].expect("alias target code symbol");
            let (csect, cvalue) = {
                let t = &asm.symbols[ctsym];
                (t.sect, t.value)
            };
            asm.symbols[csym].sect = csect;
            asm.symbols[csym].value = cvalue;
            asm.symbols[csym].defined = true;
        }
    }

    for (gi, g) in mir.globals.iter_enumerated() {
        if g.external {
            // Declarations only: no storage, an undefined symbol (when
            // something references it).
            if used_globals.contains(&gi) {
                sym_index(&mut asm, &mut global_syms, gi.index(), false, &g.name, g.local, g.weak, true, g.tls);
            }
            continue;
        }
        emit_global(
            &mut asm,
            &func_syms,
            &mut global_syms,
            &extern_syms,
            gi.index(),
            g,
            data_reloc64,
            data_reloc32,
            isa.big_endian(),
            isa.coff(),
        )?;
    }

    emit_init_array(&mut asm, isa, mir, &func_syms, data_reloc64);

    // Xenon objects carry MSVC's default-library directives so
    // `link.exe` pulls the XDK runtime (and the C library whose
    // startup calls `main`) without extra command-line libraries.
    if isa.xenon() {
        let section = ensure_section(
            &mut asm,
            ".drectve",
            SectionFlags::Custom {
                write: false,
                exec: false,
                nobits: false,
                align: None,
            },
        );
        asm.sections[section].data = b"   /DEFAULTLIB:\"OLDNAMES\" /DEFAULTLIB:\"LIBCMT\" /DEFAULTLIB:\"XAPILIB\" /DEFAULTLIB:\"XBOXKRNL\" ".to_vec();
    }

    crate::eh::emit(&mut asm, isa, mir, &global_syms, &mut frames)?;

    if census {
        let lowered = mir.funcs.len() as u32 - census_tally.iter().map(|(_, n)| *n).sum::<u32>();
        eprintln!("=== GLCC_NATIVE_CENSUS: {lowered} of {} functions lowered; panic tally:", mir.funcs.len());
        for (msg, n) in &census_tally {
            eprintln!("  [{n:5}x] {msg}");
        }
    }

    if let Some(debug) = &mut debug_info {
        for (gi, g) in mir.globals.iter_enumerated() {
            crate::debug::collect_global(debug, gi, g);
        }
        crate::debug::attach(&mut asm, debug, mir, isa)?;
    }

    if !asm_text.trim().is_empty() {
        merge_file_scope_asm(&mut asm, asm_text, isa.asm_arch())?;
    }

    let object = if isa.coff() {
        glasm::coff::write_module_coff(&asm, isa.asm_arch())?
    } else {
        glasm::elf::write_module_elf(&asm, isa.asm_arch())?
    };
    Ok(Emitted {
        object,
        asm: if want_asm { printer.finish() } else { String::new() },
    })
}

fn lower_function(isa: &'static dyn TargetIsa, mir: &glcc_mir::Module, fi: glcc_mir::Func, f: &glcc_mir::Function, kernel_code_model: bool, pic: bool) -> MFunction {
    let trace = std::env::var_os("GLCC_NATIVE_TRACE").is_some();
    if trace {
        eprintln!("TRACE: select {}", f.name);
    }
    let mut mf = sel::select_function(isa, mir, Some(fi), f, kernel_code_model, pic);
    // Fragment-local label relocations resolve against the enclosing
    // function's own symbol: the fragment's text lands inside its body.
    for block in &mut mf.blocks {
        for inst in &mut block.insts {
            if let Some(blob) = &mut inst.asm {
                for (_, symop) in &mut blob.sym_relocs {
                    if symop.target == crate::machine::SymTarget::Named(FRAG_LOCAL) {
                        symop.target = crate::machine::SymTarget::Func(fi);
                    }
                }
            }
        }
    }
    crate::peephole::fold_loads(&mut mf, isa);
    // Scaled-address merging must claim `index << k` uses before
    // lea_multiply rewrites those shifts into standalone leas.
    while crate::peephole::fold_scaled_adds(&mut mf, isa) {}
    crate::peephole::lea_multiply(&mut mf, isa);
    crate::peephole::fold_rotates(&mut mf, isa);
    crate::peephole::fold_addresses(&mut mf, isa);
    crate::peephole::fold_shifted_adds(&mut mf, isa);
    if trace {
        eprintln!("TRACE: ra {}", f.name);
    }
    if std::env::var_os("GLCC_PRE_RA_DUMP").is_some() {
        let mut p = crate::printer::Printer::new();
        p.function(&mf, isa);
        eprintln!("{}", p.finish());
    }
    let dump_fn = std::env::var("GLCC_DUMP_FN").ok();
    let dump_here = std::env::var_os("GLCC_NATIVE_DUMP").is_some() && dump_fn.as_deref().is_none_or(|n| n == f.name);
    if dump_here {
        let mut p = crate::printer::Printer::new();
        p.function(&mf, isa);
        eprintln!("=== before RA ==={}", p.finish());
    }
    // A naked body has no operands to allocate (its template names
    // registers directly) and no control flow to colour.
    if isa.needs_ra() && !f.naked {
        ra::allocate(&mut mf, isa);
        // Self-moves first: a `mov r, r` the allocator inserted between
        // a copy and its uses would otherwise read as a redefinition
        // that ends the copied value's life and block forwarding.
        crate::peephole::drop_self_moves(&mut mf, isa);
        crate::peephole::forward_copies(&mut mf, isa);
        crate::peephole::drop_self_moves(&mut mf, isa);
        crate::peephole::drop_redundant_vec_copies(&mut mf, isa);
        crate::peephole::drop_self_tests(&mut mf, isa);
        crate::peephole::drop_dead_moves(&mut mf, isa);
        crate::peephole::drop_dead_spill_stores(&mut mf);
        crate::sched::schedule(&mut mf, isa);
        crate::peephole::bypass_forwarding_blocks(&mut mf);
        sel::set_fallthrough(&mut mf);
    }
    if trace {
        eprintln!("TRACE: frame {}", f.name);
    }
    // A naked function is exactly the asm its body names: no prologue,
    // no epilogue, no frame.
    if !f.naked {
        frame::expand(&mut mf, isa);
        crate::peephole::tail_calls(&mut mf, isa);
    }
    if trace {
        eprintln!("TRACE: done {}", f.name);
    }
    if dump_here {
        let mut p = crate::printer::Printer::new();
        p.function(&mf, isa);
        eprintln!("=== after RA ==={}", p.finish());
    }
    mf
}

fn encode_function(isa: &'static dyn TargetIsa, f: &MFunction, tb: &mut TextBuilder, align: usize) {
    let prologue_len = f.frame.prologue_len as usize;
    // A block with a successor edge from itself or a later block is
    // a loop header in layout order; align those to `align` bytes
    // (see `pad_nops`). The entry block is never padded (the
    // function symbol must point at its first instruction).
    let mut is_header = vec![false; f.blocks.len()];
    for (j, b) in f.blocks.iter().enumerate() {
        for &s in &b.succs {
            if (s as usize) <= j {
                is_header[s as usize] = true;
            }
        }
    }
    for (block_index, block) in f.blocks.iter().enumerate() {
        if block_index > 0 && is_header[block_index] {
            pad_nops(&mut tb.text, isa, align);
        }
        tb.block_offsets.push(tb.text.len() as u32);
        for (inst_index, inst) in block.insts.iter().enumerate() {
            let inst_start = tb.text.len() as u32;
            let mut out = EncOut::new();
            isa.encode_inst(f, inst, &mut out);
            tb.text.extend_from_slice(&out.bytes);
            if block_index == 0 && inst_index < prologue_len {
                tb.prologue_ends.push(tb.text.len() as u32);
            }
            if inst.call_args.is_some() {
                tb.eh_sites.push((tb.text.len() as u32, inst.eh_unwind));
            }
            if let Some(loc) = inst.loc {
                let inst_end = tb.text.len() as u32;
                if inst_end > inst_start {
                    tb.srclocs.push((inst_start, inst_end, loc));
                }
            }
            for (at, target) in out.block_refs {
                tb.block_refs.push((inst_start + at, target));
            }
            if let Some(base) = out.table_base {
                for (at, target) in out.table_refs {
                    tb.table_refs.push((inst_start + base, inst_start + at, target));
                }
            }
            for sym in out.text_symbols {
                tb.text_symbols.push((inst_start + sym.value.max(0) as u32, sym));
            }
            let side_start = tb.sides.len();
            let mut side_names = Vec::new();
            for mut side in out.sides {
                for (rel, _) in &mut side.relocs {
                    // Side-section labels are addressed relative to
                    // their own output section; only text labels need
                    // the fragment's text offset folded in.
                    if rel.local.as_ref().is_some_and(|(section, _)| section == ".text") {
                        rel.addend += inst_start as i64;
                    }
                }
                side_names.push(side.name.clone());
                tb.sides.push(side);
            }
            if tb.sides.len() > side_start {
                tb.side_groups.push((side_start, tb.sides.len()));
            }
            for req in out.relocs {
                let side_ref = req.local.as_ref().and_then(|(section, _)| {
                    (section != ".text")
                        .then(|| side_names.iter().position(|name| name == section).map(|i| side_start + i))
                        .flatten()
                });
                tb.relocs.push((inst_start + req.at, req, side_ref));
            }
        }
    }
}

/// Output section a side section actually lands in: inline-asm
/// `.subsection` content (`.text.subsection1` and friends) belongs
/// to the base section's stream, appended after the enclosing
/// function, so the suffix strips off for placement while reloc
/// bases keep keying on the full side name.
fn base_section_name(name: &str) -> &str {
    name.strip_suffix(".subsection1").unwrap_or(name)
}

/// COFF PPCBE REFHI/REFLO relocation addresses name the whole
/// instruction; our internal field offsets name the low halfword
/// inside it, so those two kinds shift back by one halfword.
fn pair_adjust(isa: &'static dyn TargetIsa, kind: RelocKind) -> i64 {
    if isa.pair_reloc(kind).is_some() { -2 } else { 0 }
}

/// Append the COFF PPCBE `PAIR` companion a REFHI/REFLO relocation
/// needs (same field, null symbol), when the target asks for one.
fn push_pair(out: &mut Vec<Reloc>, isa: &'static dyn TargetIsa, kind: RelocKind, template: Reloc) {
    if let Some(pair_ty) = isa.pair_reloc(kind) {
        out.push(Reloc {
            section: template.section,
            offset: template.offset,
            size: template.size,
            pcrel: false,
            addend: 0,
            target: RelocTarget::Abs,
            r_type: pair_ty,
            elf_type: 0,
        });
    }
}

/// Patch intra-function branch fields in the function's own bytes and
/// queue relocations for everything else.
#[allow(clippy::too_many_arguments)]
fn resolve_function_refs(
    isa: &'static dyn TargetIsa,
    tb: &mut TextBuilder,
    asm: &mut AsmModule,
    func_sect: usize,
    func_start: u32,
    func_text_offset: &[Option<u32>],
    func_sections: &[Option<usize>],
    func_syms: &[Option<usize>],
    func_code_syms: &[Option<usize>],
    global_syms: &[Option<usize>],
    extern_syms: &mut [Option<usize>],
    extern_code_syms: &mut [Option<usize>],
    named_syms: &mut NamedSyms,
    mir: &glcc_mir::Module,
    func_weak: bool,
) {
    // Inline-asm side sections have to land before any relocations are
    // resolved: a `.text` label can target a label that a preceding
    // `.pushsection` moved into a side section (the kernel's
    // ALTERNATIVE blocks), and both kinds of relocation need the
    // output offset of every side section.
    // Inline-asm `.subsection` content rides in `<sect>.subsection1`
    // side sections; it belongs to the base section's stream (after
    // the enclosing function), so strip the suffix for placement.
    for (field_off, target) in &tb.block_refs {
        let target_off = tb.block_offsets[*target as usize];
        let value = target_off as i64 - *field_off as i64 - 4;
        isa.patch_branch_field(&mut tb.text, *field_off, value);
    }
    for (base, field_off, target) in &tb.table_refs {
        let target_off = tb.block_offsets[*target as usize] as i64;
        let value = (target_off - *base as i64) as i32;
        tb.text[*field_off as usize..*field_off as usize + 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut side_layout: Vec<(usize, i64)> = Vec::with_capacity(tb.sides.len());
    for side in &tb.sides {
        // A fragment `.text` subsection belongs to the enclosing
        // function's own output section (which may be `.init.text`),
        // exactly like the fragment main text stream.
        let idx = if side.name.ends_with(".subsection1") && base_section_name(&side.name) == ".text" {
            func_sect
        } else {
            match asm.sections.iter().position(|s| s.name == base_section_name(&side.name)) {
            Some(idx) => idx,
            None => {
                let flags = if side.nobits {
                    SectionFlags::Bss
                } else if side.exec {
                    SectionFlags::Text
                } else if side.write {
                    SectionFlags::Data
                } else {
                    SectionFlags::Rodata
                };
                asm.sections.push(Section {
                    name: base_section_name(&side.name).to_string(),
                    flags,
                    align: 1,
                    data: Vec::new(),
                });
                asm.sections.len() - 1
            }
            }
        };
        if idx == func_sect && !tb.text_appended {
            // Subsection sides targeting this section land after
            // the function's own bytes (never in the fallthrough
            // stream): append the patched text first.
            asm.sections[idx].data.extend_from_slice(&tb.text);
            tb.text_appended = true;
        }
        let base = asm.sections[idx].data.len() as i64;
        if !side.nobits {
            asm.sections[idx].data.extend_from_slice(&side.data);
        }
        for sym in &side.symbols {
            let name = sym.name.clone();
            if named_syms.contains_key(&name) {
                continue;
            }
            let index = asm.symbols.len();
            asm.symbols.push(Symbol {
                name: name.clone(),
                defined: true,
                seen: true,
                extern_: false,
                global: sym.global,
                local: false,
                weak: sym.weak,
                vis: 0,
                common: None,
                tls: false,
                size: 0,
                sect: Some(idx),
                value: base + sym.value,
                alias_of: None,
            });
            named_syms.insert(name, index);
        }
        side_layout.push((idx, base));
    }
    let side_bases: std::collections::HashMap<&str, i64> = tb.sides.iter().zip(&side_layout).map(|(side, (_, base))| (side.name.as_str(), *base)).collect();
    let side_flags = |name: &str| {
        tb.sides
            .iter()
            .find(|s| s.name == name)
            .map(|s| {
                if s.nobits {
                    SectionFlags::Bss
                } else if s.exec {
                    SectionFlags::Text
                } else if s.write {
                    SectionFlags::Data
                } else {
                    SectionFlags::Rodata
                }
            })
            .unwrap_or(SectionFlags::Data)
    };

    // Symbols defined by inline asm in the function's text. A C
    // reference to one (the kernel's `int3_selftest_ip`) is an extern
    // in MIR; bind that extern's symbol table row to the definition.
    for (offset, sym) in &tb.text_symbols {
        if let Some(ei) = mir.externs.iter().position(|e| e.name == sym.name) {
            let ext = &mir.externs[ei];
            let si = sym_index(asm, extern_syms, ei, false, &ext.name, false, ext.weak, true, false);
            let s = &mut asm.symbols[si];
            s.defined = true;
            s.extern_ = false;
            s.sect = Some(func_sect);
            s.value = func_start as i64 + *offset as i64;
            s.weak |= sym.weak;
            continue;
        }
        if asm.symbols.iter().any(|s| s.name == sym.name && s.defined) {
            continue;
        }
        asm.symbols.push(Symbol {
            name: sym.name.clone(),
            defined: true,
            seen: true,
            extern_: false,
            global: sym.global,
            local: false,
            weak: sym.weak,
            vis: 0,
            common: None,
            tls: false,
            size: 0,
            sect: Some(func_sect),
            value: func_start as i64 + *offset as i64,
            alias_of: None,
        });
    }
    for (field_off, req, side_ref) in &tb.relocs {
        if let Some((section, label)) = &req.local {
            let (r_type, pcrel, size) = isa.reloc(req.sym.reloc);
            // The field lives in the function's own text section:
            // `.text` names the enclosing function here, whatever
            // section (`__attribute__((section(...)))`) it landed in.
            let (target_sect, addend) = if section == ".text" {
                let inst_start = *field_off as i64 - req.at as i64;
                (func_sect, func_start as i64 + inst_start + *label + req.addend)
            } else {
                // `.text.subsection1` sides land in the enclosing
                // function's own section (see side placement), so
                // their relocs must target it, not the `.text` section.
                let target_sect = if section.ends_with(".subsection1") && base_section_name(section) == ".text" {
                    func_sect
                } else {
                    ensure_section(asm, base_section_name(section), side_flags(section))
                };
                let base = side_ref.map(|i| side_layout[i].1).unwrap_or_else(|| *side_bases.get(section.as_str()).unwrap_or(&0));
                (target_sect, base + *label + req.addend)
            };
            let field_va = (func_start + *field_off) as i64 + pair_adjust(isa, req.sym.reloc);
            // RISC-V %pcrel_lo against a fragment-local label: name
            // the paired auipc with a local label symbol (bfd rejects
            // section-symbol lo relocs with an addend).
            let (lo_label, addend) = if req.sym.reloc == RelocKind::RvPcrelLo12I {
                let label = asm.symbols.len();
                asm.symbols.push(Symbol {
                    name: format!(".Lpcrel{label}"),
                    defined: true,
                    seen: true,
                    extern_: false,
                    global: false,
                    local: false,
                    weak: false,
                    vis: 0,
                    common: None,
                    tls: false,
                    size: 0,
                    sect: Some(target_sect),
                    value: field_va - 4,
                    alias_of: None,
                });
                (Some(label), 0)
            } else {
                (None, addend)
            };
            let target = |label: &Option<usize>| match label {
                Some(idx) => RelocTarget::Symbol(*idx),
                None => RelocTarget::Section(target_sect),
            };
            tb.out_relocs.push(Reloc {
                section: func_sect,
                offset: field_va,
                size,
                pcrel,
                addend,
                target: target(&lo_label),
                r_type,
                elf_type: 0,
            });
            push_pair(
                &mut tb.out_relocs,
                isa,
                req.sym.reloc,
                Reloc {
                    section: func_sect,
                    offset: field_va,
                    size,
                    pcrel,
                    addend,
                    target: target(&lo_label),
                    r_type,
                    elf_type: 0,
                },
            );
            continue;
        }
        // Descriptor targets (ELFv1/PPC64, PS3): branch fields name
        // the local-entry code symbol `.<name>` directly (the PS3
        // linker does not retarget through `.opd`), while
        // address-taking fields keep the descriptor symbol.
        let branch_field = matches!(req.sym.reloc, RelocKind::PcRel32 | RelocKind::Plt32 | RelocKind::Call26 | RelocKind::RvCallPlt);
        let code_ref = branch_field && isa.function_descriptors();
        let sym = match &req.sym.target {
            SymTarget::Named(name) => {
                let key = if code_ref { format!(".{name}") } else { name.to_string() };
                let name = key.clone();
                *named_syms.entry(key).or_insert_with(|| {
                    asm.symbols.push(Symbol {
                        name,
                        defined: false,
                        seen: true,
                        extern_: true,
                        global: true,
                        local: false,
                        weak: false,
                        vis: 0,
                        common: None,
                        tls: false,
                        size: 0,
                        sect: None,
                        value: 0,
                        alias_of: None,
                    });
                    asm.symbols.len() - 1
                })
            }
            SymTarget::Func(f) => {
                // Direct call to a strong definition in this object;
                // weak definitions stay preemptible for interposition.
                // Only branch-style fields (rel32, imm26) patch in
                // place: address-taking fields (aarch64's adrp/add
                // pair) resolve through their own relocations below.
                let defined = !mir.funcs[*f].weak && !func_weak && func_text_offset[f.index()].is_some() && func_sections[f.index()] == Some(func_sect);
                if defined && branch_field {
                    let value = func_text_offset[f.index()].unwrap() as i64 - func_start as i64 - *field_off as i64 - 4;
                    isa.patch_branch_field(&mut tb.text, *field_off, value);
                    continue;
                }
                if code_ref {
                    func_code_syms[f.index()].expect("referenced function code symbol")
                } else {
                    func_syms[f.index()].expect("referenced function symbol")
                }
            }
            SymTarget::Global(g) => global_syms[g.index()].expect("referenced global symbol"),
            SymTarget::Extern(e) => {
                let ext = &mir.externs[e.index()];
                if code_ref {
                    sym_index(asm, extern_code_syms, e.index(), false, &format!(".{}", ext.name), false, ext.weak, true, false)
                } else {
                    sym_index(asm, extern_syms, e.index(), false, &ext.name, false, ext.weak, true, false)
                }
            }
        };
        let (r_type, pcrel, size) = isa.reloc(req.sym.reloc);
        let field_va = (func_start + *field_off) as i64 + pair_adjust(isa, req.sym.reloc);
        // RISC-V %pcrel_lo fields name the paired auipc through a
        // local label at its address (bfd rejects section-symbol
        // lo relocs with an addend; GNU as uses an internal label).
        let (target, addend) = if req.sym.reloc == RelocKind::RvPcrelLo12I {
            let label = asm.symbols.len();
            asm.symbols.push(Symbol {
                name: format!(".Lpcrel{label}"),
                defined: true,
                seen: true,
                extern_: false,
                global: false,
                local: false,
                weak: false,
                vis: 0,
                common: None,
                tls: false,
                size: 0,
                sect: Some(func_sect),
                value: field_va - 4,
                alias_of: None,
            });
            (RelocTarget::Symbol(label), 0)
        } else {
            (RelocTarget::Symbol(sym), req.addend)
        };
        tb.out_relocs.push(Reloc {
            section: func_sect,
            offset: field_va,
            size,
            pcrel,
            addend,
            target,
            r_type,
            elf_type: 0,
        });
        push_pair(
            &mut tb.out_relocs,
            isa,
            req.sym.reloc,
            Reloc {
                section: func_sect,
                offset: field_va,
                size,
                pcrel,
                addend,
                target: RelocTarget::Abs,
                r_type,
                elf_type: 0,
            },
        );
    }
    // Inline-asm side sections: relocate fields that live in those
    // sections. Fragment-local targets are rebased to their output
    // section, with `.text` labels anchored at the enclosing function.
    for (side_idx, (side, (idx, base))) in tb.sides.iter().zip(&side_layout).enumerate() {
        for (rel, symop) in &side.relocs {
            let (target, addend) = if let Some((section, label)) = &rel.local {
                let target_idx = if section == ".text" || (section.ends_with(".subsection1") && base_section_name(section) == ".text") {
                    func_sect
                } else {
                    ensure_section(asm, base_section_name(section), side_flags(section))
                };
                let target_base = if section == ".text" {
                    func_start as i64
                } else {
                    // A fragment's side relocs can only name labels from
                    // the same fragment (glasm assembles each asm block
                    // alone). Prefer that occurrence over the section's
                    // first copy in this function.
                    tb.side_groups
                        .iter()
                        .find(|(start, end)| *start <= side_idx && side_idx < *end)
                        .and_then(|(start, end)| (*start..*end).find(|j| &tb.sides[*j].name == section).map(|j| side_layout[j].1))
                        .unwrap_or_else(|| *side_bases.get(section.as_str()).unwrap_or(&0))
                };
                (RelocTarget::Section(target_idx), rel.addend + label + target_base)
            } else {
                let sym = match &symop.target {
                    SymTarget::Named(name) => *named_syms.entry(name.to_string()).or_insert_with(|| {
                        asm.symbols.push(Symbol {
                            name: name.to_string(),
                            defined: false,
                            seen: true,
                            extern_: true,
                            global: true,
                            local: false,
                            weak: false,
                            vis: 0,
                            common: None,
                            tls: false,
                            size: 0,
                            sect: None,
                            value: 0,
                            alias_of: None,
                        });
                        asm.symbols.len() - 1
                    }),
                    SymTarget::Func(f) => func_syms[f.index()].expect("referenced function symbol"),
                    SymTarget::Global(g) => global_syms[g.index()].expect("referenced global symbol"),
                    SymTarget::Extern(e) => {
                        let ext = &mir.externs[e.index()];
                        sym_index(asm, extern_syms, e.index(), false, &ext.name, false, ext.weak, true, false)
                    }
                };
                (RelocTarget::Symbol(sym), rel.addend)
            };
            let (r_type, pcrel, size) = isa.reloc(symop.reloc);
            let field_va = base + rel.offset as i64 + pair_adjust(isa, symop.reloc);
            tb.out_relocs.push(Reloc {
                section: *idx,
                offset: field_va,
                size,
                pcrel,
                addend,
                target,
                r_type,
                elf_type: 0,
            });
            push_pair(
                &mut tb.out_relocs,
                isa,
                symop.reloc,
                Reloc {
                    section: *idx,
                    offset: field_va,
                    size,
                    pcrel,
                    addend,
                    target: RelocTarget::Abs,
                    r_type,
                    elf_type: 0,
                },
            );
        }
    }
    // The side-layout pass appends `tb.text` early (so subsection
    // sides land after it); copy the fully patched bytes back over
    // that range now that reloc patching is done.
    if tb.text_appended {
        let start = func_start as usize;
        asm.sections[func_sect].data[start..start + tb.text.len()].copy_from_slice(&tb.text);
    }
}

/// Define a function symbol at its code offset, going through an
/// ELFv1 function descriptor first on big-endian PowerPC64. The code
/// symbol is the local-entry name (`.<name>`, matching the bind of
/// the descriptor symbol, as ppu-lv2 emits it); callers that take its
/// address see the descriptor, while direct calls patch to the code.
fn define_function(asm: &mut AsmModule, sym: usize, code_symbol: Option<usize>, sect: usize, start: u32, descriptors: bool, r_type64: u32, r_type32: u32, descriptor_bytes: u32) {
    if !descriptors {
        asm.symbols[sym].defined = true;
        asm.symbols[sym].sect = Some(sect);
        asm.symbols[sym].value = start as i64;
        return;
    }
    let code_symbol = code_symbol.expect("function code symbol");
    asm.symbols[code_symbol].defined = true;
    asm.symbols[code_symbol].sect = Some(sect);
    asm.symbols[code_symbol].value = start as i64;
    let opd = ensure_section(asm, ".opd", SectionFlags::Data);
    asm.sections[opd].align = if descriptor_bytes == 8 { 4 } else { 8 };
    let at = asm.sections[opd].data.len() as i64;
    asm.sections[opd].data.extend_from_slice(&vec![0u8; descriptor_bytes as usize]);
    if descriptor_bytes == 8 {
        // PS3 descriptor: two 32-bit words {code, toc}. The toc word
        // names this module's `.TOC` anchor; PS3 indirect calls from
        // this backend leave r2 alone (single-module TOC, set by the
        // startup code), and globals are addressed absolutely.
        let toc_sym = toc_anchor_symbol(asm);
        asm.relocs.push(Reloc {
            section: opd,
            offset: at,
            size: 4,
            pcrel: false,
            addend: 0,
            target: RelocTarget::Symbol(code_symbol),
            r_type: r_type32,
            elf_type: 0,
        });
        asm.relocs.push(Reloc {
            section: opd,
            offset: at + 4,
            size: 4,
            pcrel: false,
            addend: 0,
            target: RelocTarget::Symbol(toc_sym),
            r_type: r_type32,
            elf_type: 0,
        });
        asm.symbols[sym].defined = true;
        asm.symbols[sym].sect = Some(opd);
        asm.symbols[sym].value = at;
        return;
    }
    asm.relocs.push(Reloc {
        section: opd,
        offset: at,
        size: 8,
        pcrel: false,
        addend: 0,
        target: RelocTarget::Symbol(code_symbol),
        r_type: r_type64,
        elf_type: 0,
    });
    // Words 1 (TOC base) and 2 (environment pointer) stay zero: this
    // backend addresses globals absolutely and does not use a TOC.
    asm.symbols[sym].defined = true;
    asm.symbols[sym].sect = Some(opd);
    asm.symbols[sym].value = at;
}

/// The `.TOC` anchor symbol for PS3 descriptors, creating the `.toc`
/// section (one zero entry) and the symbol on first use.
fn toc_anchor_symbol(asm: &mut AsmModule) -> usize {
    if let Some(i) = asm.symbols.iter().position(|s| s.name == ".TOC") {
        return i;
    }
    let toc = ensure_section(asm, ".toc", SectionFlags::Data);
    asm.sections[toc].data.extend_from_slice(&[0u8; 8]);
    let idx = asm.symbols.len();
    asm.symbols.push(Symbol {
        name: ".TOC".into(),
        defined: true,
        seen: true,
        extern_: false,
        global: false,
        local: false,
        weak: false,
        vis: 0,
        common: None,
        tls: false,
        size: 0,
        sect: Some(toc),
        value: 0,
        alias_of: None,
    });
    idx
}

/// The globals some part of the module names: instruction operands,
/// landing-pad catch clauses, and data relocations. Everything else is a
/// declaration nothing will resolve against, so its symbol row is skipped.
fn referenced_globals(mir: &glcc_mir::Module) -> std::collections::HashSet<glcc_mir::Global> {
    use glcc_mir::{InstKind, LpadClause};
    let mut used = std::collections::HashSet::new();
    for func in &mir.funcs {
        // Orphaned arena instructions cannot execute and are not renumbered
        // when globals are merged, so their operands may name the wrong
        // global; only instructions still listed in a block count.
        let resident = func.resident_mask();
        for (id, inst) in func.insts.iter().enumerate() {
            if !resident[id] {
                continue;
            }
            match &inst.kind {
                InstKind::GlobalAddr { global } => {
                    used.insert(*global);
                }
                InstKind::EhTypeId { typeinfo } => {
                    used.insert(*typeinfo);
                }
                _ => {}
            }
        }
        for block in &func.blocks {
            for clause in block.lpad.iter().flatten() {
                if let LpadClause::Catch(global) = clause {
                    used.insert(*global);
                }
            }
        }
    }
    for global in &mir.globals {
        for (_, reloc) in global.relocs.iter().chain(&global.relocs32) {
            if let DataReloc::Global { target, .. } = reloc {
                used.insert(*target);
            }
        }
    }
    used
}

/// Assemble the TU's file-scope asm text with glasm and merge the
/// resulting module into the codegen module: section contents append
/// to same-named sections (creating them when absent), symbols dedupe
/// against the module's rows by name, and relocations are remapped
/// onto the merged sections and symbols. This replaces the driver's
/// assemble-then-`ld -r` sidecar merge for the native backend, whose
/// `ld -r` FILE symbols made objtool mistake the output for a linked
/// object.
#[cfg(not(feature = "inline-asm"))]
fn merge_file_scope_asm(_asm: &mut AsmModule, text: &str, _garch: glasm::Arch) -> Result<(), String> {
    if text.trim().is_empty() {
        Ok(())
    } else {
        Err("file-scope asm is disabled in this build (glcc_codegen `inline-asm` feature)".to_string())
    }
}

#[cfg(feature = "inline-asm")]
fn merge_file_scope_asm(asm: &mut AsmModule, text: &str, garch: glasm::Arch) -> Result<(), String> {
    let stmts = glasm::gas::parse_module(text, garch).map_err(|errs| errs.iter().map(|e| format!("line {}: {}", e.line, e.msg)).collect::<Vec<_>>().join("; "))?;
    let extra = glasm::assemble::assemble_with(&stmts, garch, false).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("; "))?;

    // Sections: same-named ones append; record the byte base each
    // asm section lands at so its symbol values and reloc offsets
    // shift by it.
    let mut sect_map: Vec<(usize, i64)> = Vec::with_capacity(extra.sections.len());
    for sec in &extra.sections {
        match asm.sections.iter().position(|s| s.name == sec.name) {
            Some(ti) => {
                let base = asm.sections[ti].data.len() as i64;
                asm.sections[ti].align = asm.sections[ti].align.max(sec.align);
                asm.sections[ti].data.extend_from_slice(&sec.data);
                sect_map.push((ti, base));
            }
            None => {
                sect_map.push((asm.sections.len(), 0));
                asm.sections.push(Section {
                    name: sec.name.clone(),
                    flags: sec.flags.clone(),
                    align: sec.align,
                    data: sec.data.clone(),
                });
            }
        }
    }
    let sect_base = |si: Option<usize>| si.map_or(0, |s| sect_map[s].1);

    // Symbols: a definition upgrades a same-named undefined global
    // placeholder the codegen created for C references (even when the
    // asm definition itself is local — the old sidecar path
    // globalized such labels); other locals get fresh rows.
    // Undefined asm references bind to a same-named defined row (a
    // TU-local static the asm names), else become extern rows.
    let find_named = |asm: &AsmModule, name: &str, defined_only: bool| asm.symbols.iter().position(|s| s.name == name && (!defined_only || s.defined));
    let mut sym_map: Vec<usize> = Vec::with_capacity(extra.symbols.len());
    // `.equ` aliases keep fragment-local target indices until the
    // map is complete; patched up after the loop.
    let mut alias_fixups: Vec<(usize, usize)> = Vec::new();
    for sym in &extra.symbols {
        if sym.defined && sym.common.is_none() {
            // An assembler-local definition still satisfies a global
            // undefined placeholder the C code references it through
            // (the driver's old sidecar path globalized such labels);
            // upgrade the placeholder row in place.
            if let Some(ti) = asm.symbols.iter().position(|s| s.name == sym.name && !s.defined && (s.global || s.extern_)) {
                let t = &mut asm.symbols[ti];
                t.defined = true;
                t.extern_ = false;
                t.seen = true;
                t.weak |= sym.weak;
                t.sect = sym.sect.map(|s| sect_map[s].0);
                t.value = sym.value + sect_base(sym.sect);
                if let Some(a) = sym.alias_of {
                    alias_fixups.push((ti, a));
                }
                sym_map.push(ti);
                continue;
            }
            if (sym.global || sym.weak)
                && let Some(ti) = asm.symbols.iter().position(|s| s.name == sym.name && s.defined && (s.global || s.weak))
            {
                let _ = ti;
                return Err(format!("duplicate symbol `{}` from file-scope asm", sym.name));
            }
        } else if !sym.defined
            && sym.common.is_none()
            && let Some(ti) = find_named(asm, &sym.name, true).or_else(|| find_named(asm, &sym.name, false))
        {
            sym_map.push(ti);
            continue;
        }
        let row = Symbol {
            name: sym.name.clone(),
            defined: sym.defined,
            seen: true,
            extern_: sym.extern_,
            global: sym.global,
            local: false,
            weak: sym.weak,
            vis: sym.vis,
            common: sym.common,
            tls: sym.tls,
            size: 0,
            sect: sym.sect.map(|s| sect_map[s].0),
            value: sym.value + sect_base(sym.sect),
            alias_of: None,
        };
        asm.symbols.push(row);
        if let Some(a) = sym.alias_of {
            alias_fixups.push((asm.symbols.len() - 1, a));
        }
        sym_map.push(asm.symbols.len() - 1);
    }
    for (row, a) in alias_fixups {
        asm.symbols[row].alias_of = sym_map.get(a).copied();
    }

    for r in &extra.relocs {
        let (target, addend) = match r.target {
            RelocTarget::Symbol(i) => (RelocTarget::Symbol(sym_map[i]), r.addend),
            RelocTarget::Section(s) => (RelocTarget::Section(sect_map[s].0), r.addend + sect_map[s].1),
            RelocTarget::Abs => (RelocTarget::Abs, r.addend),
        };
        asm.relocs.push(Reloc {
            section: sect_map[r.section].0,
            offset: r.offset + sect_map[r.section].1,
            size: r.size,
            pcrel: r.pcrel,
            addend,
            target,
            r_type: r.r_type,
            elf_type: r.elf_type,
        });
    }
    Ok(())
}

fn sym_index(asm: &mut AsmModule, table: &mut [Option<usize>], index: usize, defined: bool, name: &str, local: bool, weak: bool, extern_: bool, tls: bool) -> usize {
    if let Some(s) = table[index] {
        return s;
    }
    asm.symbols.push(Symbol {
        name: name.to_string(),
        defined,
        seen: true,
        extern_,
        global: !local,
        local,
        weak,
        vis: 0,
        common: None,
        tls,
        size: 0,
        sect: None,
        value: 0,
        alias_of: None,
    });
    table[index] = Some(asm.symbols.len() - 1);
    asm.symbols.len() - 1
}

fn emit_global(
    asm: &mut AsmModule,
    func_syms: &[Option<usize>],
    table: &mut [Option<usize>],
    extern_syms: &[Option<usize>],
    index: usize,
    g: &glcc_mir::GlobalData,
    r_type64: u32,
    r_type32: u32,
    big_endian: bool,
    coff: bool,
) -> Result<(), String> {
    let size = g.ty.size_bytes() as usize;
    let data = match &g.init {
        None | Some(Const::Zero) => vec![0u8; size],
        Some(Const::Bytes(b)) => {
            let mut image = b.clone();
            if big_endian {
                crate::endian::image_to_big(&g.ty, &mut image);
            }
            image
        }
        Some(c) => const_bytes(c, size, big_endian),
    };
    let zero = data.iter().all(|&b| b == 0) && g.relocs.is_empty() && g.relocs32.is_empty();
    let section = if let Some(name) = &g.section {
        if g.tls {
            ensure_section(asm, name, if zero { SectionFlags::TlsBss } else { SectionFlags::TlsData })
        } else {
            section_for_global(asm, g)
        }
    } else if g.tls {
        // ELF splits the TLS template into `.tdata` (initialized)
        // and `.tbss` (zero); COFF linkers build the TLS directory
        // from `.tls$` sections, zero template bytes included.
        if coff {
            ensure_section(asm, ".tls$", SectionFlags::TlsData)
        } else if zero {
            ensure_section(asm, ".tbss", SectionFlags::TlsBss)
        } else {
            ensure_section(asm, ".tdata", SectionFlags::TlsData)
        }
    } else if g.init.is_none() {
        ensure_section(asm, ".bss", SectionFlags::Bss)
    } else {
        section_for_global(asm, g)
    };
    let align = g.align.unwrap_or(1).max(1) as usize;
    let current = asm.sections[section].data.len();
    let start = (current + align - 1) & !(align - 1);
    if start > current {
        asm.sections[section].data.resize(start, 0);
    }
    asm.sections[section].align = asm.sections[section].align.max(align as u64);
    let start = start as u64;
    asm.sections[section].data.extend_from_slice(&data);

    let sym = sym_index(asm, table, index, true, &g.name, g.local, g.weak, false, g.tls);
    asm.symbols[sym].defined = true;
    asm.symbols[sym].sect = Some(section);
    asm.symbols[sym].value = start as i64;

    let relocs = g
        .relocs
        .iter()
        .map(|(off, r)| (*off, r, 8u8, r_type64))
        .chain(g.relocs32.iter().map(|(off, r)| (*off, r, 4u8, r_type32)));
    for (off, reloc, rsize, r_type) in relocs {
        let (target, addend) = match reloc {
            DataReloc::Global { target, addend } => (RelocTarget::Symbol(table[target.index()].expect("reloc global symbol")), *addend),
            DataReloc::Func { target } => (RelocTarget::Symbol(func_syms[target.index()].expect("reloc func symbol")), 0),
            DataReloc::FuncExtern { target } => (RelocTarget::Symbol(extern_syms[target.index()].expect("reloc extern symbol")), 0),
            DataReloc::Deferred { name, .. } => {
                return Err(format!("glcc native backend: deferred data relocation {name} is not yet supported"));
            }
        };
        asm.relocs.push(Reloc {
            section,
            offset: (start as i64) + off as i64,
            size: rsize,
            pcrel: false,
            addend,
            target,
            r_type,
            elf_type: 0,
        });
    }
    Ok(())
}

fn section_for_global(asm: &mut AsmModule, g: &glcc_mir::GlobalData) -> usize {
    if let Some(name) = &g.section {
        let flags = if g.writable {
            SectionFlags::Data
        } else if name.ends_with(".text") {
            SectionFlags::Text
        } else {
            SectionFlags::Rodata
        };
        return ensure_section(asm, name, flags);
    }
    if g.writable {
        ensure_section(asm, ".data", SectionFlags::Data)
    } else {
        ensure_section(asm, ".rodata", SectionFlags::Rodata)
    }
}

fn ensure_section(asm: &mut AsmModule, name: &str, flags: SectionFlags) -> usize {
    if let Some(i) = asm.sections.iter().position(|s| s.name == name) {
        return i;
    }
    asm.sections.push(Section {
        name: name.to_string(),
        flags,
        align: 1,
        data: Vec::new(),
    });
    asm.sections.len() - 1
}

/// Local pointer slots standing in for the address of external data
/// (see [`MFunction::refptrs`]). Each slot holds one pointer-sized
/// relocation against the external symbol, which works whether the
/// definition ends up in another object or in a DLL.
fn emit_refptrs(asm: &mut AsmModule, named_syms: &mut NamedSyms, global_syms: &[Option<usize>], refptrs: &[(String, glcc_mir::Global)], r_type64: u32) {
    if refptrs.is_empty() {
        return;
    }
    let section = ensure_section(asm, ".rdata", SectionFlags::Rodata);
    asm.sections[section].align = asm.sections[section].align.max(8);
    for (name, g) in refptrs {
        // Keyed by name, so a slot shared with an earlier function is
        // already emitted and relocated.
        if named_syms.contains_key(name) {
            continue;
        }
        let Some(target) = global_syms[g.index()] else { continue };
        let off = asm.sections[section].data.len();
        asm.sections[section].data.extend_from_slice(&[0u8; 8]);
        asm.symbols.push(Symbol {
            name: name.clone(),
            defined: true,
            seen: true,
            extern_: false,
            global: false,
            local: false,
            weak: false,
            vis: 0,
            common: None,
            tls: false,
            size: 0,
            sect: Some(section),
            value: off as i64,
            alias_of: None,
        });
        named_syms.insert(name.clone(), asm.symbols.len() - 1);
        asm.relocs.push(Reloc {
            section,
            offset: off as i64,
            size: 8,
            pcrel: false,
            addend: 0,
            target: RelocTarget::Symbol(target),
            r_type: r_type64,
            elf_type: 0,
        });
    }
}

/// Float-constant pool: deduplicated F32/F64 images as local
/// symbols in `.rdata`, named so selection can reference them by
/// the same deterministic names (`sel::float_pool_entries`).
fn emit_float_pool(asm: &mut AsmModule, named_syms: &mut NamedSyms, module: &glcc_mir::Module, big_endian: bool) {
    let entries = crate::sel::float_pool_entries(module);
    if entries.is_empty() {
        return;
    }
    let section = ensure_section(asm, ".rdata", SectionFlags::Rodata);
    for (name, mut bytes) in entries {
        if named_syms.contains_key(&name) {
            continue;
        }
        let align = bytes.len();
        let current = asm.sections[section].data.len();
        let off = current.next_multiple_of(align);
        asm.sections[section].data.resize(off, 0);
        asm.sections[section].align = asm.sections[section].align.max(align as u64);
        if big_endian {
            bytes.reverse();
        }
        asm.sections[section].data.extend_from_slice(&bytes);
        asm.symbols.push(Symbol {
            name: name.clone(),
            defined: true,
            seen: true,
            extern_: false,
            global: false,
            local: false,
            weak: false,
            vis: 0,
            common: None,
            tls: false,
            size: 0,
            sect: Some(section),
            value: off as i64,
            alias_of: None,
        });
        named_syms.insert(name, asm.symbols.len() - 1);
    }
}

/// Scalar/aggregate constant image bytes; aggregate-level relocations
/// ride separately in `GlobalData::relocs` over a zeroed image.
fn const_bytes(c: &Const, size: usize, big_endian: bool) -> Vec<u8> {
    let mut out = vec![0u8; size];
    let write = |raw_le: [u8; 16], width: usize, out: &mut [u8]| {
        let n = width.min(size);
        if big_endian {
            for i in 0..n {
                out[i] = raw_le[n - 1 - i];
            }
        } else {
            out[..n].copy_from_slice(&raw_le[..n]);
        }
    };
    match c {
        Const::Int { bits, value } => write(value.to_le_bytes(), (*bits as usize).div_ceil(8), &mut out),
        Const::Float { kind, bits } => {
            let width = match kind {
                glcc_mir::FloatKind::F32 => 4,
                glcc_mir::FloatKind::F64 => 8,
                _ => 16,
            };
            write(bits.to_le_bytes(), width, &mut out);
        }
        Const::Null | Const::Undef | Const::Zero | Const::Bytes(_) => {}
    }
    out
}

fn emit_init_array(asm: &mut AsmModule, isa: &'static dyn TargetIsa, mir: &glcc_mir::Module, func_syms: &[Option<usize>], r_type: u32) {
    if mir.init_funcs.is_empty() {
        return;
    }
    // MinGW's C runtime walks `.ctors`; ELF uses `.init_array`.
    let name = if isa.coff() { ".ctors" } else { ".init_array" };
    let section = ensure_section(asm, name, SectionFlags::Data);
    asm.sections[section].align = 8;
    let (width, rt): (u8, u32) = if isa.pointer_bytes() == 4 { (4, isa.data_relocs().1) } else { (8, r_type) };
    for f in &mir.init_funcs {
        let at = asm.sections[section].data.len() as i64;
        asm.sections[section].data.extend_from_slice(&vec![0u8; width as usize]);
        asm.relocs.push(Reloc {
            section,
            offset: at,
            size: width,
            pcrel: false,
            addend: 0,
            target: RelocTarget::Symbol(func_syms[f.index()].expect("init func symbol")),
            r_type: rt,
            elf_type: 0,
        });
    }
}
