//! Native-backend debug collection.
//!
//! Selection tags every machine instruction with the source location of
//! the MIR instruction it came from. After encoding, those tags become
//! the function's source map; frame slots become `DW_OP_fbreg` homes
//! once the frame is laid out. The DWARF writer (`glcc_dwarf`) is
//! shared with the Cranelift backend.

use std::collections::HashMap;

use glasm::assemble::{Module as AsmModule, Reloc, Section, Target as RelocTarget};
use glasm::insn::SectionFlags;
use glcc_dwarf::{FuncDebug, GlobalDebug, LoweredDebug, ScopeDebug, SrcLocRow, VarDebug, VarLoc};
use glcc_mir as mir;

use crate::isa::TargetIsa;
use crate::machine::MFunction;

/// Collect the debug record of one function after frame layout. Source
/// offsets are relative to the function's symbol.
pub(crate) fn collect_function(debug: &mut LoweredDebug, func: &mir::Function, mf: &MFunction, module: &mir::Module, size: u32, srclocs: &[(u32, u32, mir::Location)]) {
    let (decl, params, vars, scopes) = match &func.debug {
        Some(record) => (
            record.decl,
            record.params.iter().map(|var| lower_var(var, mf, module)).collect(),
            record.vars.iter().map(|var| lower_var(var, mf, module)).collect(),
            record.scopes.iter().map(|scope| lower_scope(scope, mf, module)).collect(),
        ),
        None => (None, Vec::new(), Vec::new(), Vec::new()),
    };
    let srclocs = srclocs
        .iter()
        .map(|(start, end, loc)| SrcLocRow {
            start: *start,
            end: *end,
            loc: debug.intern_location(Some(*loc)),
        })
        .collect();
    debug.funcs.push(FuncDebug {
        name: func.name.clone(),
        decl,
        size,
        srclocs,
        external: !func.local,
        params,
        vars,
        scopes,
    });
}

/// Collect one module-level object. Thread-locals are skipped: a plain
/// `DW_OP_addr` would be wrong for them. `extern` declarations have no
/// storage here, so they become location-less declaration DIEs.
pub(crate) fn collect_global(debug: &mut LoweredDebug, id: mir::Global, global: &mir::GlobalData) {
    let Some(record) = &global.debug else { return };
    if global.tls {
        return;
    }
    debug.globals.push(GlobalDebug {
        name: record.name.clone(),
        decl: record.decl,
        debug_ty: record.debug_ty,
        data: (!global.external).then_some(id),
        external: !global.local,
    });
}

/// Anchor variable homes at the frame pointer: the native backend keeps
/// `%rbp`/`x29` throughout and does not emit unwind CFI, so a CFA-based
/// frame base would not be resolvable by debuggers.
pub(crate) fn frame_base_register(isa: &dyn TargetIsa) -> u16 {
    match isa.asm_arch() {
        glasm::Arch::X86_64 => 6,                                                   // DWARF %rbp
        glasm::Arch::Aarch64 => 29,                                                 // DWARF x29
        glasm::Arch::Ppc64 | glasm::Arch::Ppc64Ps3 | glasm::Arch::Ppc64Xenon => 31, // DWARF r31
        glasm::Arch::Riscv64 | glasm::Arch::Riscv64Soft => 8,                                                 // DWARF x8 (s0)
        other => panic!("glcc native backend: no DWARF frame base for {}", other.name()),
    }
}

fn lower_var(var: &mir::VarDebug, mf: &MFunction, module: &mir::Module) -> VarDebug {
    let loc = match var.home {
        mir::VarHome::Slot(value) => mf
            .value_slots
            .iter()
            .find(|(candidate, _)| *candidate == value)
            .and_then(|(_, slot)| mf.frame.slots.get(*slot as usize))
            .map(|slot| VarLoc::Fbreg(-(slot.offset as i64)))
            .unwrap_or(VarLoc::OptimizedOut),
        mir::VarHome::Global(global) => {
            if module.globals.get(global).is_some_and(|object| !object.tls) {
                VarLoc::Static(global)
            } else {
                VarLoc::OptimizedOut
            }
        }
    };
    VarDebug {
        name: var.name.clone(),
        decl: var.decl,
        debug_ty: var.debug_ty,
        loc,
    }
}

fn lower_scope(scope: &mir::ScopeDebug, mf: &MFunction, module: &mir::Module) -> ScopeDebug {
    ScopeDebug {
        start: scope.start,
        end: scope.end,
        vars: scope.vars.iter().map(|var| lower_var(var, mf, module)).collect(),
        children: scope.children.iter().map(|child| lower_scope(child, mf, module)).collect(),
    }
}

/// Append the module's `.debug_*` sections to the glasm module.
pub(crate) fn attach(asm: &mut AsmModule, debug: &LoweredDebug, module: &mir::Module, isa: &dyn TargetIsa) -> Result<(), String> {
    let built = glcc_dwarf::build_sections(debug, module);
    if built.sections.is_empty() && built.relocs.is_empty() {
        return Ok(());
    }
    let mut section_indices: HashMap<&'static str, usize> = HashMap::new();
    for section in &built.sections {
        let index = asm.sections.len();
        asm.sections.push(Section {
            name: section.name.to_string(),
            flags: SectionFlags::Debug,
            align: section.align.max(1),
            data: section.data.clone(),
        });
        section_indices.insert(section.name, index);
    }

    let (r_type64, r_type32) = isa.data_relocs();
    // ELFv1 function symbols name their `.opd` descriptor; DWARF wants
    // the code address, which is the local-entry `.<name>` symbol.
    let function_name = |name: &str| -> String {
        if isa.function_descriptors() && module.funcs.iter().any(|f| f.name == name) {
            format!(".{name}")
        } else {
            name.to_string()
        }
    };
    for reloc in &built.relocs {
        let section_name = built.sections.get(reloc.section).ok_or("debug relocation in a missing section")?.name;
        let section = *section_indices.get(section_name).ok_or("debug section was not emitted")?;
        let (target, r_type) = match &reloc.target {
            glcc_dwarf::DebugRelocTarget::Symbol(name) => {
                let name = function_name(name);
                let symbol = asm
                    .symbols
                    .iter()
                    .position(|symbol| symbol.name == name)
                    .ok_or_else(|| format!("debug info references unknown symbol '{name}'"))?;
                let r_type = match reloc.size {
                    8 => r_type64,
                    4 => r_type32,
                    size => return Err(format!("unsupported debug relocation size {size}")),
                };
                (RelocTarget::Symbol(symbol), r_type)
            }
            glcc_dwarf::DebugRelocTarget::Section(name) => {
                let name = *name;
                let index = match section_indices.get(name) {
                    Some(&index) => index,
                    None => {
                        let index = asm.sections.len();
                        asm.sections.push(Section {
                            name: name.to_string(),
                            flags: SectionFlags::Debug,
                            align: 1,
                            data: Vec::new(),
                        });
                        section_indices.insert(name, index);
                        index
                    }
                };
                let r_type = match reloc.size {
                    8 => r_type64,
                    4 => r_type32,
                    size => return Err(format!("unsupported debug relocation size {size}")),
                };
                (RelocTarget::Section(index), r_type)
            }
        };
        asm.relocs.push(Reloc {
            section,
            offset: reloc.offset as i64,
            size: reloc.size,
            pcrel: false,
            addend: reloc.addend,
            target,
            r_type,
            elf_type: 0,
        });
    }
    Ok(())
}
