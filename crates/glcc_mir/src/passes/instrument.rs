//! `-finstrument-functions`: call `__cyg_profile_func_enter` on
//! entry and `__cyg_profile_func_exit` before every return of
//! every non-excluded function, passing the function's address
//! and the caller's return address (read from the frame-pointer
//! chain at `[fp + 8]`, the same slot `__builtin_return_address(0)`
//! reads). Runs before the other MIR passes at every optimization
//! level, like the legalization passes, so the hooks survive
//! inlining decisions the way GCC's profiling calls do.

use smallvec::SmallVec;

use crate::ir::{Block, Def, Extern, Function, Inst, InstData, InstKind, MemFlags, Module, Terminator, Value, ValueData};
use crate::pass::ModulePass;
use crate::ty::{Signature, Ty};

pub struct InstrumentFunctions {
    pub enabled: bool,
}

impl ModulePass for InstrumentFunctions {
    fn name(&self) -> &'static str {
        "instrument-functions"
    }

    fn run(&mut self, module: &mut Module) -> bool {
        if !self.enabled {
            return false;
        }
        let enter = profile_extern(module, "__cyg_profile_func_enter");
        let exit = profile_extern(module, "__cyg_profile_func_exit");
        let mut changed = false;
        for index in 0..module.funcs.len() {
            let func_id = crate::ir::Func::from_usize(index);
            let func = &mut module.funcs[func_id];
            if func.no_instrument_function || func.name == "__cyg_profile_func_enter" || func.name == "__cyg_profile_func_exit" {
                continue;
            }
            if func.blocks.is_empty() {
                continue;
            }
            instrument_function(func, func_id, enter, exit);
            changed = true;
        }
        changed
    }
}

fn profile_extern(module: &mut Module, name: &str) -> Extern {
    if let Some((id, _)) = module.externs.iter_enumerated().find(|(_, e)| e.name == name) {
        return id;
    }
    let sig = Signature::new(vec![Ty::ptr(Ty::Void), Ty::ptr(Ty::Void)], Ty::Void);
    module.push_extern(name, sig)
}

fn emit_val(func: &mut Function, block: Block, kind: InstKind, ty: Ty, out: &mut Vec<Inst>) -> Value {
    let value = func.values.push(ValueData {
        ty,
        def: Def::Inst(Inst::from_usize(0)),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(value),
        loc: None,
    });
    func.values[value].def = Def::Inst(inst);
    out.push(inst);
    value
}

fn emit_call(func: &mut Function, block: Block, target: Extern, args: &[Value], out: &mut Vec<Inst>) {
    let inst = func.insts.push(InstData {
        block,
        kind: InstKind::CallExtern {
            target,
            args: args.iter().copied().collect::<SmallVec<[Value; 4]>>(),
        },
        result: None,
        loc: None,
    });
    out.push(inst);
}

fn instrument_function(func: &mut Function, func_id: crate::ir::Func, enter: Extern, exit: Extern) {
    let entry = func.entry;
    let ptr = Ty::ptr(Ty::Void);
    let mut pre: Vec<Inst> = Vec::new();
    // fn_addr = &this function; caller = *(fp + 8).
    let fn_addr = emit_val(func, entry, InstKind::FuncAddr { func: func_id }, ptr.clone(), &mut pre);
    let fp = emit_val(func, entry, InstKind::GetFramePointer, Ty::ptr(Ty::Void), &mut pre);
    let fp_int = emit_val(func, entry, InstKind::PtrToInt(fp), Ty::int(64), &mut pre);
    let eight = func.values.push(ValueData {
        ty: Ty::int(64),
        def: Def::Const(crate::ir::Const::Int { bits: 64, value: 8 }),
    });
    let ret_addr_int = emit_val(func, entry, InstKind::Add(fp_int, eight), Ty::int(64), &mut pre);
    let ret_slot = emit_val(func, entry, InstKind::IntToPtr(ret_addr_int), ptr.clone(), &mut pre);
    let caller = emit_val(
        func,
        entry,
        InstKind::Load {
            addr: ret_slot,
            flags: MemFlags::default(),
        },
        ptr.clone(),
        &mut pre,
    );
    emit_call(func, entry, enter, &[fn_addr, caller], &mut pre);
    func.blocks[entry].insts.splice(0..0, pre.into_iter());

    // Exit hook at the tail of every returning block. The insts
    // are appended after the block's own, so the return value is
    // already computed; the call cannot disturb it.
    for b in 0..func.blocks.len() {
        let block = Block::from_usize(b);
        if matches!(func.blocks[b].term, Some(Terminator::Return { .. })) {
            let mut tail: Vec<Inst> = Vec::new();
            emit_call(func, block, exit, &[fn_addr, caller], &mut tail);
            func.blocks[b].insts.extend(tail);
        }
    }
}
