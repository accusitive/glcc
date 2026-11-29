//! MMX register-file operations staged through 32-bit moves.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_mmx(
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
            // The MMX pairs stage both operands into `mm` registers
            // through 32-bit moves (the encoder has no 64-bit GPR↔mm
            // move): halves in via `%k`, halves out through `eax`/`edx`.
            // `emms` would leave the FPU state clean but callers issue
            // it themselves.
            fe::check::Ia32Op::MmxOp { mnemonic } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (a_lo, a_hi) = (self.half(func, frame, a, false), self.half(func, frame, a, true));
                let (b_lo, b_hi) = (self.half(func, frame, b, false), self.half(func, frame, b, true));
                let lo_slot = self.alloca(func, frame, mir::Ty::int(32));
                let hi_slot = self.alloca(func, frame, mir::Ty::int(32));
                self.asm_with_clobbers(
                    func,
                    frame,
                    &format!("movd %k2, %%mm0\n\tmovd %k3, %%mm1\n\tpunpckldq %%mm1, %%mm0\n\tmovd %k4, %%mm2\n\tmovd %k5, %%mm3\n\tpunpckldq %%mm3, %%mm2\n\t{mnemonic} %%mm2, %%mm0\n\tmovd %%mm0, %k0\n\tpunpckhdq %%mm0, %%mm0\n\tmovd %%mm0, %k1"),
                    2,
                    vec![
                        asm_operand(lo_slot, "=a", mir::Ty::int(32)),
                        asm_operand(hi_slot, "=d", mir::Ty::int(32)),
                        asm_operand(a_lo, "r", mir::Ty::int(32)),
                        asm_operand(a_hi, "r", mir::Ty::int(32)),
                        asm_operand(b_lo, "r", mir::Ty::int(32)),
                        asm_operand(b_hi, "r", mir::Ty::int(32)),
                    ],
                    &[],
                    true,
                );
                let lo = self.load(func, frame, lo_slot, mir::Ty::int(32), false);
                let hi = self.load(func, frame, hi_slot, mir::Ty::int(32), false);
                let out = self.join_halves(func, frame, lo, hi);
                self.convert(func, frame, out, &args[0].ty, fe_ty)
            }
            // The count forms shift exactly like the binary pairs; the
            // immediate forms take the count as an `"e"` operand. The
            // vector halves stage in and out through 32-bit moves, as
            // in [`Ia32Op::MmxOp`].
            fe::check::Ia32Op::MmxShift { mnemonic, imm } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let count = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (v_lo, v_hi) = (self.half(func, frame, v, false), self.half(func, frame, v, true));
                let (count_lo, count_hi) = (self.half(func, frame, count, false), self.half(func, frame, count, true));
                let lo_slot = self.alloca(func, frame, mir::Ty::int(32));
                let hi_slot = self.alloca(func, frame, mir::Ty::int(32));
                let stage_in = "movd %k2, %%mm0\n\tmovd %k3, %%mm1\n\tpunpckldq %%mm1, %%mm0";
                let stage_out = "movd %%mm0, %k0\n\tpunpckhdq %%mm0, %%mm0\n\tmovd %%mm0, %k1";
                let (template, count_operands) = if *imm {
                    (format!("{stage_in}\n\t{mnemonic} %4, %%mm0\n\t{stage_out}"), vec![asm_operand(count, "e", mir::Ty::int(64))])
                } else {
                    (
                        format!("{stage_in}\n\tmovd %k4, %%mm2\n\tmovd %k5, %%mm3\n\tpunpckldq %%mm3, %%mm2\n\t{mnemonic} %%mm2, %%mm0\n\t{stage_out}"),
                        vec![
                            asm_operand(count_lo, "r", mir::Ty::int(32)),
                            asm_operand(count_hi, "r", mir::Ty::int(32)),
                        ],
                    )
                };
                self.asm_with_clobbers(
                    func,
                    frame,
                    &template,
                    2,
                    vec![
                        asm_operand(lo_slot, "=a", mir::Ty::int(32)),
                        asm_operand(hi_slot, "=d", mir::Ty::int(32)),
                        asm_operand(v_lo, "r", mir::Ty::int(32)),
                        asm_operand(v_hi, "r", mir::Ty::int(32)),
                    ]
                    .into_iter()
                    .chain(count_operands)
                    .collect(),
                    &[],
                    true,
                );
                let lo = self.load(func, frame, lo_slot, mir::Ty::int(32), false);
                let hi = self.load(func, frame, hi_slot, mir::Ty::int(32), false);
                let out = self.join_halves(func, frame, lo, hi);
                self.convert(func, frame, out, &args[0].ty, fe_ty)
            }
            _ => unreachable!("mmx ia32 operation routed to the wrong family"),
        }
    }
}
