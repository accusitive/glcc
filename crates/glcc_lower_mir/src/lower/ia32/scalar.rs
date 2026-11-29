//! Scalar integer ops: bit scans, rotates, carry chains, and BMI extracts.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_scalar(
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
            // `sfence` orders stores; MIR's fence is a full barrier,
            // strictly stronger.
            fe::check::Ia32Op::Sfence => {
                self.emit_unit(func, frame, mir::InstKind::AtomicFence);
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::NoOperand { mnemonic } => {
                self.asm(func, frame, mnemonic, 0, vec![], true);
                self.iconst(func, 32, 0)
            }
            // `bsr(x)` = top_bit_index - clz(x); a zero operand is
            // undefined on x86, and `clz(0) == width` makes this
            // yield `-1`.
            fe::check::Ia32Op::Bsr32 | fe::check::Ia32Op::Bsr64 => {
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let operand_mir = lower_ty(&args[0].ty, self.sema, self.interner);
                let bits = int_bits(&operand_mir);
                let leading = self.emit(func, frame, mir::InstKind::Clz(x), operand_mir);
                let top = self.iconst(func, bits, i128::from(bits - 1));
                let r = self.emit(func, frame, mir::InstKind::Sub(top, leading), mir::Ty::int(bits));
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Rotate with the count masked to the width; the second
            // mask folds the `c == 0` case (then `bits - c` is
            // `bits`, which would shift the whole width away).
            fe::check::Ia32Op::Rol8 | fe::check::Ia32Op::Rol16 | fe::check::Ia32Op::Ror8 | fe::check::Ia32Op::Ror16 => {
                let bits = match op {
                    fe::check::Ia32Op::Rol8 | fe::check::Ia32Op::Ror8 => 8,
                    _ => 16,
                };
                let operand_mir = mir::Ty::int(bits);
                let mask = self.iconst(func, bits, i128::from(bits - 1));
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let c = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let c = self.convert(func, frame, c, &args[1].ty, &args[0].ty);
                let c = self.emit(func, frame, mir::InstKind::And(c, mask), operand_mir.clone());
                let width_const = self.iconst(func, bits, i128::from(bits));
                let complement = self.emit(func, frame, mir::InstKind::Sub(width_const, c), operand_mir.clone());
                let complement = self.emit(func, frame, mir::InstKind::And(complement, mask), operand_mir.clone());
                // Rotate left moves the high bits down (`x >> bits-c`
                // supplies them); rotate right swaps the two shifts'
                // roles.
                let (down_amt, up_amt) = match op {
                    fe::check::Ia32Op::Ror8 | fe::check::Ia32Op::Ror16 => (c, complement),
                    _ => (complement, c),
                };
                let down = self.emit(func, frame, mir::InstKind::LShr(x, down_amt), operand_mir.clone());
                let up = self.emit(func, frame, mir::InstKind::Shl(x, up_amt), operand_mir.clone());
                let r = self.emit(func, frame, mir::InstKind::Or(down, up), operand_mir);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The carry chain behind `_addcarry_u32/64`: the sum
            // overflows exactly when `a + b` wraps, or fills the
            // width and `cin` is set.
            fe::check::Ia32Op::AddCarry { width } => {
                let cin8 = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[2]);
                let out_ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[3]);
                let bits = u32::from(*width) * 8;
                let operand_mir = mir::Ty::int(bits);
                let zero = self.iconst(func, 8, 0);
                let cin_bool = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: cin8,
                        rhs: zero,
                    },
                    mir::Ty::Bool,
                );
                let cin = self.emit(func, frame, mir::InstKind::Zext(cin8), operand_mir.clone());
                let ab = self.emit(func, frame, mir::InstKind::Add(a, b), operand_mir.clone());
                let wrapped = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ult,
                        lhs: ab,
                        rhs: a,
                    },
                    mir::Ty::Bool,
                );
                let full = self.iconst(func, bits, (1i128 << bits) - 1);
                let at_full = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Eq,
                        lhs: ab,
                        rhs: full,
                    },
                    mir::Ty::Bool,
                );
                let at_full = self.emit(func, frame, mir::InstKind::And(at_full, cin_bool), mir::Ty::Bool);
                let carry = self.emit(func, frame, mir::InstKind::Or(wrapped, at_full), mir::Ty::Bool);
                let out = self.emit(func, frame, mir::InstKind::Add(ab, cin), operand_mir);
                self.store(func, frame, out_ptr, out, false);
                self.convert(func, frame, carry, &fe::parse::Ty::Bool, fe_ty)
            }
            // `_subborrow_u32/64`: `a - b - cin` borrows exactly when
            // `b + cin > a` without wrapping — `b > a`, or `b == a`
            // and `cin`.
            fe::check::Ia32Op::Sbb { width } => {
                let cin8 = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[2]);
                let out_ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[3]);
                let operand_mir = mir::Ty::int(u32::from(*width) * 8);
                let zero = self.iconst(func, 8, 0);
                let cin_bool = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: cin8,
                        rhs: zero,
                    },
                    mir::Ty::Bool,
                );
                let cin = self.emit(func, frame, mir::InstKind::Zext(cin8), operand_mir.clone());
                let out = self.emit(func, frame, mir::InstKind::Sub(a, b), operand_mir.clone());
                let out = self.emit(func, frame, mir::InstKind::Sub(out, cin), operand_mir.clone());
                self.store(func, frame, out_ptr, out, false);
                let gt = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ugt,
                        lhs: b,
                        rhs: a,
                    },
                    mir::Ty::Bool,
                );
                let eq = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Eq,
                        lhs: b,
                        rhs: a,
                    },
                    mir::Ty::Bool,
                );
                let with_cin = self.emit(func, frame, mir::InstKind::And(eq, cin_bool), mir::Ty::Bool);
                let bo = self.emit(func, frame, mir::InstKind::Or(gt, with_cin), mir::Ty::Bool);
                self.convert(func, frame, bo, &fe::parse::Ty::Bool, fe_ty)
            }
            // `tzcnt`/`lzcnt` are `ctz`/`clz` with the zero case
            // defined as the width (BMI1's contract; the plain count
            // leaves it undefined).
            fe::check::Ia32Op::Tzcnt { width } | fe::check::Ia32Op::Lzcnt { width } => {
                let bits = u32::from(*width) * 8;
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let operand_mir = mir::Ty::int(bits);
                let zero = self.iconst(func, bits, 0);
                let is_zero = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Eq,
                        lhs: x,
                        rhs: zero,
                    },
                    mir::Ty::Bool,
                );
                let count = self.emit(
                    func,
                    frame,
                    if matches!(op, fe::check::Ia32Op::Lzcnt { .. }) {
                        mir::InstKind::Clz(x)
                    } else {
                        mir::InstKind::Ctz(x)
                    },
                    operand_mir.clone(),
                );
                let width_case = self.iconst(func, bits, i128::from(bits));
                let r = self.emit(
                    func,
                    frame,
                    mir::InstKind::Select {
                        cond: is_zero,
                        then_val: width_case,
                        else_val: count,
                    },
                    operand_mir,
                );
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `bextr(x, y)`: extract `y[15:8]` bits from bit
            // `y[7:0]`, zero-filled above. The start clamps to the
            // width, the length to what remains; a clamped-away case
            // leaves an empty mask (the garbage shift is `And`ed off).
            fe::check::Ia32Op::Bextr { width } => {
                let bits = u32::from(*width) * 8;
                let operand_mir = mir::Ty::int(bits);
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let y = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let byte_mask = self.iconst(func, bits, 0xff);
                let start = self.emit(func, frame, mir::InstKind::And(y, byte_mask), operand_mir.clone());
                let eight = self.iconst(func, bits, 8);
                let len = self.emit(func, frame, mir::InstKind::LShr(y, eight), operand_mir.clone());
                let len = self.emit(func, frame, mir::InstKind::And(len, byte_mask), operand_mir.clone());
                let width_const = self.iconst(func, bits, i128::from(bits));
                let start = self.select_min(func, frame, start, width_const, operand_mir.clone());
                let rem = self.iconst(func, bits, i128::from(bits));
                let rem = self.emit(func, frame, mir::InstKind::Sub(rem, start), operand_mir.clone());
                let len = self.select_min(func, frame, len, rem, operand_mir.clone());
                let one = self.iconst(func, bits, 1);
                let mask = self.emit(func, frame, mir::InstKind::Shl(one, len), operand_mir.clone());
                let one = self.iconst(func, bits, 1);
                let mask = self.emit(func, frame, mir::InstKind::Sub(mask, one), operand_mir.clone());
                let shifted = self.emit(func, frame, mir::InstKind::LShr(x, start), operand_mir.clone());
                let r = self.emit(func, frame, mir::InstKind::And(shifted, mask), operand_mir);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `bzhi(x, y)`: zero from bit `y & 0xff` up. Below the
            // width the mask is `(1 << idx) - 1` (clamped so the
            // shift stays defined); at or beyond it, nothing zeroes.
            fe::check::Ia32Op::Bzhi { width } => {
                let bits = u32::from(*width) * 8;
                let operand_mir = mir::Ty::int(bits);
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let y = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let byte_mask = self.iconst(func, bits, 0xff);
                let idx = self.emit(func, frame, mir::InstKind::And(y, byte_mask), operand_mir.clone());
                let top = self.iconst(func, bits, i128::from(bits - 1));
                let clamped = self.select_min(func, frame, idx, top, operand_mir.clone());
                let one = self.iconst(func, bits, 1);
                let low_mask = self.emit(func, frame, mir::InstKind::Shl(one, clamped), operand_mir.clone());
                let one = self.iconst(func, bits, 1);
                let low_mask = self.emit(func, frame, mir::InstKind::Sub(low_mask, one), operand_mir.clone());
                let width_const = self.iconst(func, bits, i128::from(bits));
                let below = self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ult,
                        lhs: idx,
                        rhs: width_const,
                    },
                    mir::Ty::Bool,
                );
                let ones = self.iconst(func, bits, (1i128 << bits) - 1);
                let mask = self.emit(
                    func,
                    frame,
                    mir::InstKind::Select {
                        cond: below,
                        then_val: low_mask,
                        else_val: ones,
                    },
                    operand_mir.clone(),
                );
                let r = self.emit(func, frame, mir::InstKind::And(x, mask), operand_mir);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pdep`/`pext` are single BMI2 instructions.
            fe::check::Ia32Op::Pdep { width } | fe::check::Ia32Op::Pext { width } => {
                let bits = u32::from(*width) * 8;
                let x = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let mask = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let operand_mir = lower_ty(&args[0].ty, self.sema, self.interner);
                let mnemonic = if matches!(op, fe::check::Ia32Op::Pdep { .. }) { "pdep" } else { "pext" };
                let slot = self.alloca(func, frame, operand_mir.clone());
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} %2, %1, %0"),
                    1,
                    vec![
                        asm_operand(slot, "=r", operand_mir.clone()),
                        asm_operand(x, "r", operand_mir.clone()),
                        asm_operand(mask, "r", operand_mir),
                    ],
                    false,
                );
                let r = self.load(func, frame, slot, mir::Ty::int(bits), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            _ => unreachable!("scalar ia32 operation routed to the wrong family"),
        }
    }
}
