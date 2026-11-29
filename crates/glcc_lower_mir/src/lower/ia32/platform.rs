//! Monitor/wait, protection keys, flags, and CET shadow-stack ops.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_platform(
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
            fe::check::Ia32Op::UMonitor => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "umonitor %0",
                    0,
                    vec![asm_operand(ptr, "r", mir::Ty::ptr(mir::Ty::Void))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // `umwait`/`tpause` take the control word in `ecx` and the
            // deadline in `edx:eax`, reporting the wakeup in `eax`.
            fe::check::Ia32Op::UWait { tpause } => {
                let control = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let deadline = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let deadline_lo = self.half(func, frame, deadline, false);
                let deadline_hi = self.half(func, frame, deadline, true);
                let slot = self.alloca(func, frame, mir::Ty::int(32));
                self.asm(
                    func,
                    frame,
                    if *tpause { "tpause" } else { "umwait" },
                    1,
                    vec![
                        asm_operand(slot, "=a", mir::Ty::int(32)),
                        asm_operand(control, "c", mir::Ty::int(32)),
                        asm_operand(deadline_lo, "a", mir::Ty::int(32)),
                        asm_operand(deadline_hi, "d", mir::Ty::int(32)),
                    ],
                    true,
                );
                let out = self.load(func, frame, slot, mir::Ty::int(32), false);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedInt, fe_ty)
            }
            // EFLAGS round-trips through the stack: `pushf` spills
            // the flags, `popf` restores them.
            fe::check::Ia32Op::ReadFlags { width } => {
                let (bits, push, pop) = if *width == 4 {
                    (32, "pushfd", "popl %0")
                } else {
                    (64, "pushfq", "popq %0")
                };
                let slot = self.alloca(func, frame, mir::Ty::int(bits));
                self.asm(
                    func,
                    frame,
                    &format!("{push}\n\t{pop}"),
                    1,
                    vec![asm_operand(slot, "=r", mir::Ty::int(bits))],
                    true,
                );
                let out = self.load(func, frame, slot, mir::Ty::int(bits), false);
                self.convert(func, frame, out, &self.args_ty_of_width(*width), fe_ty)
            }
            fe::check::Ia32Op::WriteFlags { width } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let (push, pop) = if *width == 4 {
                    ("pushl %0", "popfd")
                } else {
                    ("pushq %0", "popfq")
                };
                self.asm(
                    func,
                    frame,
                    &format!("{push}\n\t{pop}"),
                    0,
                    vec![asm_operand(v, "r", mir::Ty::int(u32::from(*width) * 8))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // The CET shadow-stack builtins: each is one instruction.
            fe::check::Ia32Op::RdSsp { width } => {
                let bits = u32::from(*width) * 8;
                let slot = self.alloca(func, frame, mir::Ty::int(bits));
                let mnemonic = if *width == 4 { "rdsspd" } else { "rdsspq" };
                self.asm(
                    func,
                    frame,
                    mnemonic,
                    1,
                    vec![asm_operand(slot, "=a", mir::Ty::int(bits))],
                    true,
                );
                let out = self.load(func, frame, slot, mir::Ty::int(bits), false);
                self.convert(func, frame, out, &self.args_ty_of_width(*width), fe_ty)
            }
            // SSP increments take an immediate operand (the number of
            // slots), like GCC's `"e"` constraint.
            fe::check::Ia32Op::IncSsp { width } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let mnemonic = if *width == 4 { "incsspd" } else { "incsspq" };
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} (%0)"),
                    0,
                    vec![asm_operand(v, "e", mir::Ty::int(u32::from(*width) * 8))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // The shadow-stack token and opaque-store instructions
            // take a memory operand.
            fe::check::Ia32Op::RstorSsp | fe::check::Ia32Op::ClrSsbsy => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let mnemonic = if matches!(op, fe::check::Ia32Op::RstorSsp) { "rstorssp" } else { "clrssbsy" };
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} (%0)"),
                    0,
                    vec![asm_operand(ptr, "m", mir::Ty::ptr(mir::Ty::Void))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Wrss { uss, width } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let mnemonic = match (uss, *width) {
                    (false, 4) => "wrssd",
                    (false, _) => "wrssq",
                    (true, 4) => "wrussd",
                    (true, _) => "wrussq",
                };
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} %0, (%1)"),
                    0,
                    vec![
                        asm_operand(v, "r", mir::Ty::int(u32::from(*width) * 8)),
                        asm_operand(ptr, "m", mir::Ty::ptr(mir::Ty::Void)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // Cache-line hints and the FXSAVE/FXRSTOR pair: one
            // memory operand, no result.
            fe::check::Ia32Op::CacheOp { mnemonic } => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    &format!("{mnemonic} (%0)"),
                    0,
                    vec![asm_operand(ptr, "m", mir::Ty::ptr(mir::Ty::Void))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            // `enqcmd`/`enqcmds` enqueue the 64-byte store from the
            // register operand to the memory operand and report
            // acceptance in ZF, which the instruction leaves in `eax`.
            fe::check::Ia32Op::EnqCmd { ordered } => {
                let dst = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let src = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    if *ordered { "enqcmds (%1), %2" } else { "enqcmd (%1), %2" },
                    vec![],
                    vec![
                        asm_operand(dst, "m", mir::Ty::ptr(mir::Ty::Void)),
                        asm_operand(src, "r", mir::Ty::ptr(mir::Ty::Void)),
                    ],
                );
                self.convert(func, frame, out, &fe::parse::Ty::Int, fe_ty)
            }
            fe::check::Ia32Op::Llwpcb => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(
                    func,
                    frame,
                    "llwpcb %0",
                    0,
                    vec![asm_operand(ptr, "r", mir::Ty::ptr(mir::Ty::Void))],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Slwpcb => {
                let out = self.asm_result_in_rax(func, frame, "slwpcb", vec![], vec![]);
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            // The monitor/wait pairs pass the address in `eax`, the
            // extension word in `ecx`, and the hints in `edx`; the
            // `x` forms take an extra timer in `ebx`.
            fe::check::Ia32Op::Monitor { extended } => {
                let addr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let extensions = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let hints = self.expr_value(module, func, frame, funcs, externs, globals, &args[2]);
                self.asm(
                    func,
                    frame,
                    if *extended { "monitorx" } else { "monitor" },
                    0,
                    vec![
                        asm_operand(addr, "a", mir::Ty::ptr(mir::Ty::Void)),
                        asm_operand(extensions, "c", mir::Ty::int(32)),
                        asm_operand(hints, "d", mir::Ty::int(32)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            fe::check::Ia32Op::Mwait { extended } => {
                let extensions = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let hints = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let mut operands = vec![
                    asm_operand(extensions, "c", mir::Ty::int(32)),
                    asm_operand(hints, "a", mir::Ty::int(32)),
                ];
                if *extended {
                    let timer = self.expr_value(module, func, frame, funcs, externs, globals, &args[2]);
                    operands.push(asm_operand(timer, "b", mir::Ty::int(32)));
                }
                self.asm(func, frame, if *extended { "mwaitx" } else { "mwait" }, 0, operands, true);
                self.iconst(func, 32, 0)
            }
            // The protection-key register is read and written with
            // `ecx` = `edx` = 0 by instruction contract.
            fe::check::Ia32Op::Rdpkru => {
                let zero = self.iconst(func, 32, 0);
                let edx_zero = self.iconst(func, 32, 0);
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    "rdpkru",
                    vec![],
                    vec![
                        asm_operand(zero, "c", mir::Ty::int(32)),
                        asm_operand(edx_zero, "d", mir::Ty::int(32)),
                    ],
                );
                self.convert(func, frame, out, &fe::parse::Ty::UnsignedInt, fe_ty)
            }
            // `rdseed`/`rdrand` write the value to the operand and the
            // validity flag to CF; `setc %al` moves the flag into the
            // `=a` output's low byte, which is all the caller sees.
            fe::check::Ia32Op::RdStep { rand, width } => {
                let bits = u32::from(*width) * 8;
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let val_slot = self.alloca(func, frame, mir::Ty::int(bits));
                let ok_slot = self.alloca(func, frame, mir::Ty::int(64));
                self.asm(
                    func,
                    frame,
                    &format!("{} %1\n\tsetc %%al", if *rand { "rdrand" } else { "rdseed" }),
                    2,
                    vec![
                        asm_operand(ok_slot, "=a", mir::Ty::int(64)),
                        asm_operand(val_slot, "=r", mir::Ty::int(bits)),
                    ],
                    true,
                );
                let value = self.load(func, frame, val_slot, mir::Ty::int(bits), false);
                self.store(func, frame, ptr, value, false);
                let ok = self.load(func, frame, ok_slot, mir::Ty::int(64), false);
                self.convert(func, frame, ok, &fe::parse::Ty::UnsignedLongLong, fe_ty)
            }
            fe::check::Ia32Op::Wrpkru => {
                let key = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let zero = self.iconst(func, 32, 0);
                let edx_zero = self.iconst(func, 32, 0);
                self.asm(
                    func,
                    frame,
                    "wrpkru",
                    0,
                    vec![
                        asm_operand(key, "a", mir::Ty::int(32)),
                        asm_operand(zero, "c", mir::Ty::int(32)),
                        asm_operand(edx_zero, "d", mir::Ty::int(32)),
                    ],
                    true,
                );
                self.iconst(func, 32, 0)
            }
            _ => unreachable!("platform ia32 operation routed to the wrong family"),
        }
    }
}
