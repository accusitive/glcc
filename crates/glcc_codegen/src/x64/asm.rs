use glcc_mir::{Function, Inst, InstKind};

use crate::machine::{MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, value_width};

use super::regs;
use super::tables::{Op, op_id};

/// Placeholder target for fragment-local label relocations; the
/// object writer replaces it with a synthesized local symbol.
pub const FRAG_LOCAL: &str = "<glcc-frag-local>";

/// Resolve a template symbol name against the module's function,
/// global, and extern tables (in that order).
fn find_module_sym(module: &glcc_mir::Module, name: &str) -> Option<crate::machine::SymTarget> {
    if let Some(i) = module.funcs.iter().position(|f| f.name == name) {
        return Some(crate::machine::SymTarget::Func(glcc_mir::Func::from_usize(i)));
    }
    if let Some(i) = module.globals.iter().position(|g| g.name == name) {
        return Some(crate::machine::SymTarget::Global(glcc_mir::Global::from_usize(i)));
    }
    if let Some(i) = module.externs.iter().position(|e| e.name == name) {
        return Some(crate::machine::SymTarget::Extern(glcc_mir::Extern::from_usize(i)));
    }
    None
}

/// Inline asm: plan the block, emit operand setup, one `OpId::ASM`
/// pseudo-instruction (rendered with the allocated registers and
/// assembled by the encoder post-RA), and the output stores. An `asm
/// goto`'s selector rides the MIR result; the following `Switch`
/// dispatches on it.
pub(super) fn select_asm(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::InlineAsm { block } = &mir.insts[inst].kind else { unreachable!() };
    let outputs = block.outputs as usize;
    let is_goto = !block.labels.is_empty();
    let unique = crate::asm::next_site();

    let plan = crate::asm::plan_x86_64(block, mir, sel.module);

    // Probe: render the template with stand-in registers (real pregs
    // where a constraint pins one) and let glasm reject anything it
    // cannot encode — before any emission, with a diagnostic naming
    // the failure. The post-RA render draws from the same registers
    // the allocator may choose, so a passing probe guarantees the
    // encode-time render assembles too.
    let probe_of = |i: usize| plan.slots[i].pin.unwrap_or_else(|| PReg::gpr(regs::R11));
    let (sym_relocs, side_sections, text_symbols) = match crate::asm::blob_x86_64(&block.template, &plan.slots, &block.labels, block.is_basic, is_goto, unique, &probe_of) {
        Ok((_, relocs, sides, text_symbols)) => {
            let resolve_one = |rel: &crate::asm::FragmentReloc| -> (crate::machine::AsmSymReloc, crate::machine::SymOperand) {
                // A defined local label is rebased later against its
                // own output section. glasm reports a cross-section
                // label either as a section symbol (`<section X>`) or
                // with its (section, offset) pair; normalise both to the
                // latter. A label in `.text` lands inside the enclosing
                // function, everything else in a side section.
                let local = rel
                    .local
                    .clone()
                    .or_else(|| rel.sym.strip_prefix("<section ").and_then(|s| s.strip_suffix('>')).map(|s| (s.to_string(), 0)));
                // Local labels are section-relative data, not callable
                // symbols: use PC32 rather than PLT32 so the linker keeps
                // them relative to their section.
                let reloc = match (rel.pcrel, rel.size) {
                    (true, 4) if local.is_some() => crate::machine::RelocKind::PcRel32,
                    (true, 4) => crate::machine::RelocKind::Plt32,
                    (false, 8) => crate::machine::RelocKind::Abs64,
                    (false, 4) => crate::machine::RelocKind::Abs32S,
                    (p, s) => panic!("glcc native backend: inline asm symbol field (pcrel={p}, size={s}) is not supported"),
                };
                if let Some(local) = local {
                    return (
                        crate::machine::AsmSymReloc {
                            offset: rel.offset,
                            size: rel.size,
                            pcrel: rel.pcrel,
                            addend: rel.addend,
                            local: Some(local),
                            sym: rel.sym.clone(),
                        },
                        crate::machine::SymOperand {
                            target: crate::machine::SymTarget::Named(FRAG_LOCAL),
                            reloc,
                            addend: 0,
                        },
                    );
                }
                // Symbols the module does not declare (GCC asm may
                // reference undeclared externs) become lazy externs.
                let target = find_module_sym(sel.module, &rel.sym).unwrap_or_else(|| crate::machine::SymTarget::Named(Box::leak(rel.sym.clone().into_boxed_str())));
                (
                    crate::machine::AsmSymReloc {
                        offset: rel.offset,
                        size: rel.size,
                        pcrel: rel.pcrel,
                        addend: rel.addend,
                        local: None,
                        sym: rel.sym.clone(),
                    },
                    crate::machine::SymOperand { target, reloc, addend: 0 },
                )
            };
            let resolved = relocs.iter().map(resolve_one).collect();
            let sides = sides
                .into_iter()
                .map(|s| crate::machine::AsmSideSection {
                    name: s.name,
                    write: s.write,
                    exec: s.exec,
                    nobits: s.nobits,
                    data: s.data,
                    relocs: s.relocs.iter().map(resolve_one).collect(),
                    symbols: s
                        .symbols
                        .iter()
                        .map(|sym| crate::machine::AsmSideSymbol {
                            name: sym.name.clone(),
                            value: sym.value,
                            global: sym.global,
                            weak: sym.weak,
                        })
                        .collect(),
                })
                .collect();
            let text_symbols: Vec<crate::machine::AsmSideSymbol> = text_symbols
                .into_iter()
                .map(|sym| crate::machine::AsmSideSymbol {
                    name: sym.name,
                    value: sym.value,
                    global: sym.global,
                    weak: sym.weak,
                })
                .collect();
            (resolved, sides, text_symbols)
        }
        Err(reason) => panic!(
            "glcc native backend: inline asm cannot be lowered: {reason}
TEMPLATE:
{}",
            block.template
        ),
    };

    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::smallvec![];
    let mut slot_vregs: Vec<Option<crate::machine::VReg>> = vec![None; plan.slots.len()];
    for i in 0..plan.slots.len() {
        let slot = plan.slots[i].clone();
        match &slot.kind {
            crate::machine::AsmSlotKind::Imm(_) | crate::machine::AsmSlotKind::SymImm { .. } => {}
            crate::machine::AsmSlotKind::Mem => {
                let v = sel.value_vreg(mir, block.operands[i].value);
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
                slot_vregs[i] = Some(v);
            }
            crate::machine::AsmSlotKind::Sel => {
                let v = sel.alloc_vreg();
                ops.push(Operand::Reg(Reg::V(v)));
                slot_vregs[i] = Some(v);
            }
            // A tied input has no RA operand; it renders the target
            // output's register.
            crate::machine::AsmSlotKind::Reg if slot.rides.is_some() => {}
            crate::machine::AsmSlotKind::Reg if slot.is_use && slot.is_def => {
                // A read-modify-write output (`+`, or a `=` tied to an
                // input): the template reads the current value's
                // register and writes the output to the same register
                // (the def carries `Reuse` or the shared pin).
                let read_side = if block.operands[i].constraint.starts_with('+') {
                    let w = sel.alloc_vreg();
                    let mem = sel.mem_of(mir, block.operands[i].value);
                    sel.emit(MInst::new(
                        op_id(Op::Load),
                        value_width(&block.operands[i].ty),
                        smallvec::smallvec![Operand::Reg(Reg::V(w)), Operand::Mem(mem)],
                    ));
                    w
                } else {
                    let tied = block
                        .operands
                        .iter()
                        .skip(outputs)
                        .find(|op| op.tie == Some(i as u32))
                        .expect("read-modify-write output without `+` or a tied input");
                    let src = sel.value_vreg(mir, tied.value);
                    // A tied input narrower/wider than its output (the
                    // kernel's put_user: pointer `"0"` tied to an int
                    // `"=c"` output) must not ride the canonical value:
                    // its register is pinned for the template while the
                    // canonical value stays live across the block, and
                    // the allocator then settles the pair in a spare
                    // register the template never reads. A short-lived
                    // full-width copy pins cleanly.
                    let scalar = |ty: &glcc_mir::Ty| matches!(ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Ptr { .. } | glcc_mir::Ty::Bool);
                    if scalar(&tied.ty) && scalar(&block.operands[i].ty) && value_width(&tied.ty) != value_width(&block.operands[i].ty) {
                        let w = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            OpId::MOVE,
                            value_width(&tied.ty),
                            smallvec::smallvec![Operand::Reg(Reg::V(w)), Operand::Reg(Reg::V(src))],
                        ));
                        w
                    } else {
                        src
                    }
                };
                // For `+`, the load above wrote into a fresh vreg
                // nothing else reads: reuse it as the def too, so
                // the pair is one vreg the allocator must keep in
                // the pinned register (a separate def vreg with a
                // Reuse tie can be allocated elsewhere, and the
                // template's write to the pinned register is then
                // never read back — __sbi_ecall's "+r"(a1)).
                let d = if block.operands[i].constraint.starts_with('+') { read_side } else { sel.alloc_vreg() };
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(read_side), pin),
                    None => Operand::Reg(Reg::V(read_side)),
                });
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(d), pin),
                    None => Operand::Reg(Reg::V(d)),
                });
                slot_vregs[i] = Some(d);
            }
            crate::machine::AsmSlotKind::Reg if slot.is_def => {
                // A plain `=` output.
                let v = sel.alloc_vreg();
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
                slot_vregs[i] = Some(v);
            }
            crate::machine::AsmSlotKind::Reg => {
                // A plain input: its value's own vreg is the operand
                // (pinned to the constraint's register when named).
                let v = sel.value_vreg(mir, block.operands[i].value);
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
            }
        }
    }

    // A tied input whose target is a memory output: the input value
    // is stored into the location the template reads.
    for operand in block.operands.iter().skip(outputs) {
        let Some(tie) = operand.tie else { continue };
        let target = tie as usize;
        if !matches!(plan.slots[target].kind, crate::machine::AsmSlotKind::Mem) {
            continue;
        }
        let src = sel.value_vreg(mir, operand.value);
        let mem = sel.mem_of(mir, block.operands[target].value);
        sel.emit(MInst::new(
            op_id(Op::Store),
            value_width(&block.operands[target].ty),
            smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
        ));
    }

    // Output stores land after the block; the goto selector (the last
    // slot) feeds the MIR `Switch` instead.
    let reg_outputs: Vec<usize> = (0..outputs).filter(|&i| matches!(plan.slots[i].kind, crate::machine::AsmSlotKind::Reg)).collect();

    let mut asm_inst = MInst::new(OpId::ASM, Width::W64, ops);
    asm_inst.asm = Some(Box::new(crate::machine::AsmBlob {
        template: block.template.clone(),
        slots: plan.slots,
        clobbers: plan.clobbers,
        labels: block.labels.clone(),
        unique,
        is_basic: block.is_basic,
        is_goto,
        sym_relocs,
        side_sections,
        text_symbols: text_symbols
            .into_iter()
            .map(|sym| crate::machine::AsmSideSymbol {
                name: sym.name,
                value: sym.value,
                global: sym.global,
                weak: sym.weak,
            })
            .collect(),
        func_name: mir.name.clone(),
    }));
    sel.emit(asm_inst);

    for i in reg_outputs {
        let v = slot_vregs[i].expect("register output has a vreg");
        let mem = sel.mem_of(mir, block.operands[i].value);
        sel.emit(MInst::new(
            op_id(Op::Store),
            value_width(&block.operands[i].ty),
            smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)],
        ));
    }

    if is_goto {
        let result = mir.insts[inst].result.expect("asm goto has a selector result");
        let sel_vreg = (*slot_vregs.last().expect("goto block without a selector slot")).expect("selector vreg");
        sel.set_reg(result, sel_vreg);
    }
}
