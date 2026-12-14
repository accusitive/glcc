use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, MemOperand, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, gep_layout, result_vreg};

use super::tables::{Op, op_id};

/// Frame-slot-relative memory operand shared by the float, vector,
/// and select paths.
pub(super) fn slot_mem(slot: u32, disp: i64) -> MemOperand {
    MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

pub(super) fn addr(sel: &mut FuncSel, mir: &Function, inst: Inst, target: SymTarget) {
    let dst = result_vreg(sel, mir, inst);
    // Thread-local globals have no link-time address: ELF uses the
    // initial-exec model (the variable's GOT thread-pointer offset
    // plus this thread's `fs:0`), Windows the native `_tls_index`
    // block reached through the TEB. Both run before the
    // plain-address paths below.
    if let SymTarget::Global(g) = target
        && sel.module.globals[g].tls
    {
        tls_addr(sel, g, dst);
        return;
    }
    // An address that becomes an integer is a link-time constant under
    // the kernel code model, so use a 32-bit sign-extended absolute.
    // Early boot runs relocated before the kernel virtual mapping
    // exists; a RIP-relative value there is the physical load address,
    // not the virtual one __startup_64 subtracts from. Direct memory
    // accesses stay RIP-relative like GCC.
    if sel.kernel_code_model
        && matches!(target, SymTarget::Global(_) | SymTarget::Named(_))
        && addr_becomes_integer(mir, mir.insts[inst].result.expect("global address has a result"))
    {
        sel.emit(MInst::new(
            op_id(Op::MovSym32S),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Sym(SymOperand {
                    target,
                    reloc: crate::machine::RelocKind::Abs32S,
                    addend: 0
                })
            ],
        ));
        return;
    }
    // PE objects: an external data symbol may be imported from a DLL,
    // in which case the linker has no link-time address for it and
    // rewrites a RIP-relative reference into a 32-bit absolute that the
    // loader cannot widen. Route those through a local pointer slot the
    // linker fills in (the `.refptr.X` trick MinGW GCC uses).
    if sel.isa.coff()
        && let SymTarget::Global(g) = target
        && sel.module.globals[g].external
    {
        let name = format!("__glcc_refptr_{}", sel.module.globals[g].name);
        if !sel.f.refptrs.iter().any(|(n, _)| *n == name) {
            sel.f.refptrs.push((name.clone(), g));
        }
        let name: &'static str = Box::leak(name.into_boxed_str());
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: None,
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: Some(SymOperand {
                        target: SymTarget::Named(name),
                        reloc: crate::machine::RelocKind::PcRel32,
                        addend: 0
                    }),
                })
            ],
        ));
        return;
    }
    // ELF PIC: an external data symbol may be interposed or defined
    // in another shared object, so its address comes from its GOT
    // slot instead of a plain RIP-relative reference (which the
    // linker rejects for shared libraries against COPY symbols).
    if sel.pic
        && !sel.kernel_code_model
        && !sel.isa.coff()
        && let SymTarget::Global(g) = target
        && sel.module.globals[g].external
    {
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: None,
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: Some(SymOperand {
                        target,
                        reloc: crate::machine::RelocKind::GotPcRel,
                        addend: 0
                    }),
                })
            ],
        ));
        return;
    }
    // Function addresses use PLT32 like direct calls do: under PIE a
    // plain PC32 against an undefined function symbol (the linker does
    // not create a PLT entry for it) fails to link. The linker resolves
    // PLT32 to a direct PC reference for locally defined functions.
    let reloc = match target {
        SymTarget::Func(_) | SymTarget::Extern(_) => crate::machine::RelocKind::Plt32,
        SymTarget::Global(_) | SymTarget::Named(_) => crate::machine::RelocKind::PcRel32,
    };
    let mem = crate::machine::MemOperand {
        base: None,
        index: None,
        scale: 0,
        disp: 0,
        sym: Some(SymOperand { target, reloc, addend: 0 }),
    };
    sel.emit(MInst::new(op_id(Op::Lea), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

/// Materialize the current thread's address of TLS global `g` into
/// `dst`. The ELF initial-exec sequence loads the variable's
/// thread-pointer offset from its GOT slot and adds this thread's
/// `fs:0` (the global-dynamic call model would need the padded
/// `lea`/`call` shape the linker's GD relaxation recognizes); the
/// Windows sequence reads the linker-assigned `_tls_index`, loads
/// this thread's TLS block pointer from `gs:0x58`, and adds the
/// variable's offset within the block (the SECREL reloc).
fn tls_addr(sel: &mut FuncSel, g: glcc_mir::Global, dst: crate::machine::VReg) {
    if sel.kernel_code_model {
        panic!("glcc native backend: thread-local storage is not supported in the kernel code model");
    }
    if sel.isa.coff() {
        let index = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W32,
            smallvec::smallvec![
                Operand::Reg(Reg::V(index)),
                Operand::Mem(crate::machine::MemOperand {
                    base: None,
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: Some(SymOperand {
                        target: SymTarget::Named("_tls_index"),
                        reloc: crate::machine::RelocKind::PcRel32,
                        addend: 0
                    }),
                }),
            ],
        ));
        let teb = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::MovGs58), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(teb))]));
        let block = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(block)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(teb)),
                    index: Some(Reg::V(index)),
                    scale: 3,
                    disp: 0,
                    sym: None
                }),
            ],
        ));
        sel.emit(MInst::new(
            op_id(Op::Lea),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(block)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: Some(SymOperand {
                        target: SymTarget::Global(g),
                        reloc: crate::machine::RelocKind::SecRel32,
                        addend: 0
                    }),
                }),
            ],
        ));
        return;
    }
    let offset = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(offset)),
            Operand::Mem(crate::machine::MemOperand {
                base: None,
                index: None,
                scale: 0,
                disp: 0,
                sym: Some(SymOperand {
                    target: SymTarget::Global(g),
                    reloc: crate::machine::RelocKind::GotTpOff,
                    addend: 0
                }),
            }),
        ],
    ));
    let tp = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::MovFs0), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tp))]));
    sel.emit(MInst::new(
        op_id(Op::AddRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(offset)), Operand::Reg(Reg::V(tp))],
    ));
}

/// Address computation: constant steps fold into a displacement,
/// dynamic steps become an index register (scaled when the element
/// size is a power of two, multiplied into a temp otherwise).
pub(super) fn gep(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::GetElementPtr { base, indices } = mir.insts[inst].kind.clone() else {
        unreachable!()
    };
    let (disp, dyn_terms) = gep_layout(mir, base, &indices);
    let dst = result_vreg(sel, mir, inst);
    let base_reg = match sel.value_loc(mir, base) {
        ValLoc::Slot(s) => Reg::FI(s),
        ValLoc::Reg(vr) => Reg::V(vr),
    };

    // Reduce dynamic terms to one index register. A leading
    // power-of-two-sized term rides the ModRM scale; anything else is
    // multiplied into a temp and summed.
    let mut index: Option<(crate::machine::VReg, u8)> = None;
    for (v, size) in dyn_terms {
        let vr = sel.value_vreg(mir, v);
        if index.is_none() && (size == 1 || (size.is_power_of_two() && size <= 8)) {
            index = Some((vr, size.ilog2() as u8));
            continue;
        }
        let scaled = if size == 1 {
            vr
        } else {
            let tmp = sel.alloc_vreg_note("gep tmp");
            sel.emit(MInst::new(
                op_id(Op::ImulI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(vr)), Operand::Imm(size as i64)],
            ));
            tmp
        };
        index = Some(match index {
            None => (scaled, 0),
            Some((prev, _)) => {
                let sum = sel.alloc_vreg_note("gep sum");
                sel.emit(MInst::new(
                    op_id(Op::AddRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(sum)), Operand::Reg(Reg::V(prev)), Operand::Reg(Reg::V(scaled))],
                ));
                (sum, 0)
            }
        });
    }
    let (index, scale) = index.map(|(v, s)| (Some(v), s)).unwrap_or((None, 0));

    let mem = crate::machine::MemOperand {
        base: Some(base_reg),
        index: index.map(Reg::V),
        scale,
        disp,
        sym: None,
    };
    sel.emit(MInst::new(op_id(Op::Lea), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

/// memcpy/memset lowered as libcalls against the platform libc. The
/// length (and memset byte) are constants here, materialized into
/// fresh vregs. Arguments ride the call's `call_args` pins: the
/// post-RA move run resolves them as one parallel set (the constant
/// vregs may land in the very argument registers they feed).
pub(super) fn mem_intrinsic(sel: &mut FuncSel, mir: &Function, inst: Inst, name: &'static str, args: &[Value], extra: Option<(i64, i64)>) {
    let arg_regs = sel.isa.abi().arg_regs();
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    if let Some(res) = mir.insts[inst].result {
        ops.push(Operand::FixedReg(Reg::V(sel.value_vreg(mir, res)), sel.isa.abi().ret_reg()));
    }
    ops.push(Operand::Sym(SymOperand {
        target: SymTarget::Named(name),
        reloc: crate::machine::RelocKind::Plt32,
        addend: 0,
    }));

    let mut pregs: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    for (i, arg) in args.iter().enumerate() {
        ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
        pregs.push(arg_regs[i]);
    }
    if let Some((len, byte)) = extra {
        let imm_arg = |sel: &mut FuncSel, ops: &mut smallvec::SmallVec<[Operand; 4]>, pregs: &mut smallvec::SmallVec<[PReg; 8]>, slot: usize, v: i64, width: Width| {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(sel.isa.const_move_op(v), width, smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Imm(v)]));
            ops.push(Operand::Reg(Reg::V(vr)));
            pregs.push(arg_regs[slot]);
        };
        if name == "memset" {
            imm_arg(sel, &mut ops, &mut pregs, 1, byte, Width::W32);
        }
        imm_arg(sel, &mut ops, &mut pregs, 2, len, Width::W64);
    }
    let mut call = MInst::new(op_id(Op::Call), Width::W64, ops);
    call.call_args = Some(pregs);
    sel.emit(call);
}

/// Fill `len` bytes at `dst` with `byte`, inline. The byte pattern is
/// materialized once in a register; stores are 8-byte chunks (the
/// last one overlapping at `len - 8` when the length is not a
/// multiple), or shrinking front-to-back chunks below 8 bytes. Every
/// store stays within `[0, len)`, and unaligned MOV stores are
/// architectural on x86-64, so no alignment is assumed.
pub(super) fn memset_inline(sel: &mut FuncSel, dst: &crate::machine::MemOperand, byte: u8, len: u64) {
    let pattern = (byte as u64) * 0x0101_0101_0101_0101;
    // A pattern that fits the sign-extended imm32 store form (zero
    // and 0xff fills) stores as `movq $imm, mem` with no register
    // materialization at all.
    let fits_imm = (pattern as i32 as i64) == pattern as i64;
    let pv = if fits_imm && len >= 8 {
        None
    } else {
        let pv = sel.alloc_vreg();
        sel.emit(MInst::new(
            sel.isa.const_move_op(pattern as i64),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Imm(pattern as i64)],
        ));
        Some(pv)
    };
    let store_at = |sel: &mut FuncSel, off: i64, width: Width| {
        let mem = crate::machine::MemOperand {
            disp: dst.disp + off,
            ..dst.clone()
        };
        match pv {
            Some(pv) => sel.emit(MInst::new(op_id(Op::Store), width, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(mem)])),
            None => sel.emit(MInst::new(op_id(Op::MovIM), width, smallvec::smallvec![Operand::Mem(mem), Operand::Imm(pattern as i64)])),
        }
    };
    if len < 8 {
        let mut off = 0i64;
        while (off as u64) < len {
            let remaining = len - off as u64;
            let (unit, width) = if remaining >= 4 { (4, Width::W32) } else if remaining >= 2 { (2, Width::W16) } else { (1, Width::W8) };
            store_at(sel, off, width);
            off += unit;
        }
        return;
    }
    let mut off = 0i64;
    while (off as u64) + 8 <= len {
        store_at(sel, off, Width::W64);
        off += 8;
    }
    if off - 8 != len as i64 - 8 {
        store_at(sel, len as i64 - 8, Width::W64);
    }
}

/// Copy `len` bytes between two memory operands, chunked to the
/// narrower of the two sides' natural alignment (packed aggregates
/// force byte chunks).
pub(super) fn copy_bytes(sel: &mut FuncSel, dst: &crate::machine::MemOperand, src: &crate::machine::MemOperand, len: u64, align: u64) {
    let max_unit = align.clamp(1, 8);
    let mut off = 0i64;
    while (off as u64) < len {
        // The final chunk shrinks to the bytes left, so the copy never
        // writes past `len` into a neighbouring frame slot.
        let remaining = len - off as u64;
        let unit = if remaining >= max_unit {
            max_unit
        } else if remaining >= 4 && max_unit >= 4 {
            4
        } else if remaining >= 2 && max_unit >= 2 {
            2
        } else {
            1
        };
        let (op, width): (Op, Width) = match unit {
            8 => (Op::Load, Width::W64),
            4 => (Op::Load, Width::W32),
            2 => (Op::Load, Width::W16),
            _ => (Op::Load, Width::W8),
        };
        let tmp = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    disp: src.disp + off,
                    ..src.clone()
                })
            ],
        ));
        let (sop, swidth): (Op, Width) = match unit {
            8 => (Op::Store, Width::W64),
            4 => (Op::Store, Width::W32),
            2 => (Op::Store, Width::W16),
            _ => (Op::Store, Width::W8),
        };
        sel.emit(MInst::new(
            op_id(sop),
            swidth,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    disp: dst.disp + off,
                    ..dst.clone()
                })
            ],
        ));
        off += unit as i64;
    }
}

/// Whether `value` (or a bitcast of it) feeds a `ptrtoint`. That is the
/// address-arithmetic case where the kernel code model needs the
/// link-time virtual address rather than a relocated RIP-relative one.
fn addr_becomes_integer(mir: &Function, value: Value) -> bool {
    for block in &mir.blocks {
        for &i in &block.insts {
            let inst = &mir.insts[i];
            match &inst.kind {
                InstKind::PtrToInt(a) if *a == value => return true,
                InstKind::Bitcast(a) if *a == value => {
                    if let Some(result) = inst.result
                        && addr_becomes_integer(mir, result)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}
