//! System and privileged instructions lowered through inline asm.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_system(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::check::Ia32Op,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        match op {
            fe::check::Ia32Op::Rdtsc => {
                let out = self.asm_result_in_rax(func, frame, "rdtsc", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            fe::check::Ia32Op::Rdtscp => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let aux_slot = self.alloca(func, frame, mir::Ty::int(32));
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    "rdtscp",
                    vec![asm_operand(aux_slot, "=c", mir::Ty::int(32))],
                    vec![],
                );
                let aux = self.load(func, frame, aux_slot, mir::Ty::int(32), false);
                self.store(func, frame, ptr, aux, false);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            fe::check::Ia32Op::Rdpmc => {
                let counter = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    "rdpmc",
                    vec![],
                    vec![asm_operand(counter, "c", lower_ty(&args[0].ty, self.sema, self.interner))],
                );
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            fe::check::Ia32Op::Xgetbv => {
                let xcr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    "xgetbv",
                    vec![],
                    vec![asm_operand(xcr, "c", lower_ty(&args[0].ty, self.sema, self.interner))],
                );
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            // `crc32 %1, %0` accumulates the operand into the checksum
            // register; the `+r` output round-trips through a slot
            // like the asm statement lowering.
            fe::check::Ia32Op::Crc32 { width } => {
                let crc_bits = if *width == 8 { 64 } else { 32 };
                let crc_slot = self.alloca(func, frame, mir::Ty::int(crc_bits));
                let crc = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.store(func, frame, crc_slot, crc, false);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let mnemonic = match width {
                    1 => "crc32b",
                    2 => "crc32w",
                    4 => "crc32l",
                    _ => "crc32q",
                };
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} %1, %0"),
                    1,
                    vec![
                        asm_operand(crc_slot, "+r", mir::Ty::int(crc_bits)),
                        mir::AsmOperand {
                            value: v,
                            constraint: "r".into(),
                            ty: lower_ty(&args[1].ty, self.sema, self.interner),
                            tie: Some(0),
                            name: None,
                        },
                    ],
                    false,
                );
                let crc = self.load(func, frame, crc_slot, mir::Ty::int(crc_bits), false);
                self.convert(func, frame, crc, &fe::parse::Ty::UnsignedInt, fe_ty)
            }
            // `clzero`: the cache line at the address in `rax`.
            fe::check::Ia32Op::Clzero => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "clzero",
                    0,
                    vec![asm_operand(ptr, "a", mir::Ty::ptr(mir::Ty::Void))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // `movdiri`: the value goes to the memory operand.
            fe::check::Ia32Op::DirectStore { width } => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                self.asm(
                    func,
                    frame,
                    "movdiri %1, %0",
                    0,
                    vec![
                        asm_operand(ptr, "m", mir::Ty::ptr(mir::Ty::Void)),
                        asm_operand(v, "r", mir::Ty::int(u32::from(*width) * 8)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Movdir64b => {
                let dst = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let src = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                self.asm(
                    func,
                    frame,
                    "movdir64b %1, %0",
                    0,
                    vec![
                        asm_operand(dst, "m", mir::Ty::ptr(mir::Ty::Void)),
                        asm_operand(src, "r", mir::Ty::ptr(mir::Ty::Void)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // The extended-state save/restore family passes the state
            // bitmap's low and high halves in `eax`/`edx`.
            fe::check::Ia32Op::XSave { mnemonic } => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let mask = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let mask_lo = self.half(func, frame, mask, false);
                let mask_hi = self.half(func, frame, mask, true);
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} (%0)"),
                    0,
                    vec![
                        asm_operand(ptr, "m", mir::Ty::ptr(mir::Ty::Void)),
                        asm_operand(mask_lo, "a", mir::Ty::int(32)),
                        asm_operand(mask_hi, "d", mir::Ty::int(32)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::XSetBv => {
                let xcr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let v_lo = self.half(func, frame, v, false);
                let v_hi = self.half(func, frame, v, true);
                self.asm(
                    func,
                    frame,
                    "xsetbv",
                    0,
                    vec![
                        asm_operand(xcr, "c", mir::Ty::int(32)),
                        asm_operand(v_lo, "a", mir::Ty::int(32)),
                        asm_operand(v_hi, "d", mir::Ty::int(32)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // `xbegin` starts an RTM transaction; the fallback target
            // is the next instruction, so both the started (`eax` =
            // `-1`) and aborted paths continue here with the status in
            // `eax`.
            fe::check::Ia32Op::Xbegin => {
                let out = self.asm_result_in_rax(func, frame, "xbegin 1f\n1:", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedInt, fe_ty)
            }
            // `testui` reports the user-interrupt flag through `eax`.
            fe::check::Ia32Op::Testui => {
                let out = self.asm_result_in_rax(func, frame, "testui", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedChar, fe_ty)
            }
            fe::check::Ia32Op::Senduipi => {
                let target = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "senduipi %0",
                    0,
                    vec![asm_operand(target, "r", mir::Ty::int(64))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Xtest => {
                let out = self.asm_result_in_rax(func, frame, "xtest", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::Int, fe_ty)
            }
            fe::check::Ia32Op::Rdpid => {
                let out = self.asm_result_in_rax(func, frame, "rdpid", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedInt, fe_ty)
            }
            // The FSGSBASE accesses move the segment base through one
            // register operand.
            fe::check::Ia32Op::FsBase { write, width } => {
                let bits = u32::from(*width) * 8;
                let mnemonic = match (write, *width) {
                    (false, 4) => "rdfsbase",
                    (false, _) => "rdfsbaseq",
                    (true, 4) => "wrfsbase",
                    (true, _) => "wrfsbaseq",
                };
                if !*write {
                    let slot = self.alloca(func, frame, mir::Ty::int(bits));
                    self.asm(
                        func,
                        frame,
                        &format!("{mnemonic} %0"),
                        1,
                        vec![asm_operand(slot, "=r", mir::Ty::int(bits))],
                        true,
                    );
                    let out = self.load(func, frame, slot, mir::Ty::int(bits), false);
                    return self.convert(func, frame, out, &self.args_ty_of_width(*width), fe_ty);
                }
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} %0"),
                    0,
                    vec![asm_operand(v, "r", mir::Ty::int(bits))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Hreset => {
                let select = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "hreset %0",
                    0,
                    vec![asm_operand(select, "e", mir::Ty::int(32))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // `urdmsr` puts the MSR value in `edx:eax`; the two halves
            // are reassembled at full width.
            fe::check::Ia32Op::URdMsr => {
                let msr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let lo_slot = self.alloca(func, frame, mir::Ty::int(32));
                let hi_slot = self.alloca(func, frame, mir::Ty::int(32));
                self.asm(
                    func,
                    frame,
                    "urdmsr",
                    2,
                    vec![
                        asm_operand(lo_slot, "=a", mir::Ty::int(32)),
                        asm_operand(hi_slot, "=d", mir::Ty::int(32)),
                        asm_operand(msr, "c", mir::Ty::int(64)),
                    ],
                    true,
                );
                let lo = self.load(func, frame, lo_slot, mir::Ty::int(32), false);
                let hi = self.load(func, frame, hi_slot, mir::Ty::int(32), false);
                let lo = self.emit(func, frame, mir::InstKind::Zext(lo), mir::Ty::int(64));
                let hi = self.emit(func, frame, mir::InstKind::Zext(hi), mir::Ty::int(64));
                let shift = self.iconst(func, 64, 32);
                let hi = self.emit(func, frame, mir::InstKind::Shl(hi, shift), mir::Ty::int(64));
                let r = self.emit(func, frame, mir::InstKind::Or(lo, hi), mir::Ty::int(64));
                self.convert(func, frame, r, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            fe::check::Ia32Op::UWrMsr => {
                let msr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let value = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let value_lo = self.half(func, frame, value, false);
                let value_hi = self.half(func, frame, value, true);
                self.asm(
                    func,
                    frame,
                    "uwrmsr",
                    0,
                    vec![
                        asm_operand(value_lo, "a", mir::Ty::int(32)),
                        asm_operand(value_hi, "d", mir::Ty::int(32)),
                        asm_operand(msr, "c", mir::Ty::int(64)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::PtWrite { width } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "ptwrite %0",
                    0,
                    vec![asm_operand(v, "r", mir::Ty::int(u32::from(*width) * 8))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            _ => unreachable!("system ia32 operation routed to the wrong family"),
        }
    }
}
