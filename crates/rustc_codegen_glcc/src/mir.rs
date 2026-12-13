//! rustc MIR -> glcc MIR translation.
//!
//! Strategy (the simple one that works first): every rustc local gets
//! a memory slot (`Alloca`) in the glcc entry block, function
//! parameters are stored into their slots on entry, and places are
//! evaluated to addresses by walking projections. Loads/stores do
//! the rest. This is exactly glcc's `-O0` discipline for C, so
//! `glcc_mir::optimize` (Mem2Reg and friends) promotes locals back
//! to SSA afterwards — the translator never builds phis.
//!
//! Unsupported constructs fail with a `rustc_codegen_glcc: ...`
//! fatal naming the construct, rather than silently mis-lowering.

use rustc_abi::{Primitive, Scalar as LayoutScalar, VariantIdx, Variants};
use rustc_middle::mir::interpret::{AllocId, ConstAllocation, GlobalAlloc, Scalar};
use rustc_middle::mir::{
    AggregateKind, BasicBlock, BinOp, BorrowKind, CastKind, ConstOperand, ConstValue, Local,
    Operand, Place, ProjectionElem, RawPtrKind, Rvalue, StatementKind, TerminatorKind, UnOp,
    UnwindAction,
};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::layout::TyAndLayout;
use rustc_middle::ty::{self, Instance, InstanceKind, Ty, TyCtxt};
use rustc_span::def_id::{DefId, LOCAL_CRATE};
use rustc_abi::CanonAbi;
use rustc_target::callconv::{FnAbi, PassMode};

use glcc_mir::{
    Block, Const as GConst, DataReloc, Def, Extern, FcmpPred, Func, Function, GepIndex, Global,
    IcmpPred, InstData, InstKind, InvokeCallee, LpadClause, MemFlags, Module, Signature,
    Terminator, Ty as GTy, Value, ValueData,
};

use crate::ctx::{Ctx, LayoutCx};
use crate::ty::{
    discriminant_value, enum_field_index, glcc_ty, is_zst, scalar_bits, trunc_i128,
};

type TResult<T> = Result<T, String>;

fn unsupported(what: impl std::fmt::Display) -> String {
    format!("unsupported: {what}")
}

// ---------------------------------------------------------------------
// Crate-level driver

/// Principal trait predicate of a dyn predicate list, as
/// `vtable_allocation` expects it.
fn principal_predicate<'tcx>(
    tcx: TyCtxt<'tcx>,
    preds: &'tcx ty::List<ty::PolyExistentialPredicate<'tcx>>,
) -> Option<ty::ExistentialTraitRef<'tcx>> {
    preds
        .principal()
        .map(|principal| tcx.instantiate_bound_regions_with_erased(principal))
}

pub fn translate_crate<'tcx>(tcx: TyCtxt<'tcx>) -> Module {
    let mut ctx = Ctx::new(tcx);
    let partitions = tcx.collect_and_partition_mono_items(());
    let mut items: Vec<MonoItem<'tcx>> = Vec::new();
    for cgu in partitions.codegen_units.iter() {
        for (item, _) in cgu.items().iter() {
            items.push(*item);
        }
    }

    // Pass 1: declare every function and static so bodies can refer
    // to them by index regardless of order.
    for item in &items {
        match item {
            MonoItem::Fn(instance) => {
                if let Err(e) = declare_instance(&mut ctx, *instance) {
                    ctx.fatal(e);
                }
            }
            MonoItem::Static(def_id) => {
                if let Err(e) = declare_static(&mut ctx, *def_id) {
                    ctx.fatal(e);
                }
            }
            MonoItem::GlobalAsm(_) => {
                ctx.fatal("unsupported: global_asm items are not lowered yet");
            }
        }
    }

    // Synthesized entry/allocator shims (declare their callees now
    // so the body worklist below translates them too).
    if let Err(e) = emit_allocator_shim(&mut ctx) {
        ctx.fatal(e);
    }
    if let Err(e) = emit_main_shim(&mut ctx) {
        ctx.fatal(e);
    }

    // Pass 2: static initializers (may reference functions/allocation
    // globals declared above), then function bodies.
    let statics: Vec<DefId> = items
        .iter()
        .filter_map(|i| match i {
            MonoItem::Static(d) => Some(*d),
            _ => None,
        })
        .collect();
    for def_id in statics {
        if let Err(e) = fill_static_init(&mut ctx, def_id) {
            ctx.fatal(e);
        }
    }
    // Translate bodies; declaring instances during translation
    // (drop glue, upstream generic copies reached late) can add
    // functions that also need bodies, so worklist until stable.
    let mut translated: std::collections::HashSet<Instance<'tcx>> =
        std::collections::HashSet::new();
    loop {
        let pending: Vec<Instance<'tcx>> = ctx
            .funcs
            .keys()
            .copied()
            .filter(|i| !translated.contains(i))
            .collect();
        if pending.is_empty() {
            break;
        }
        for instance in pending {
            translated.insert(instance);
            if let Err(e) = translate_fn(&mut ctx, instance) {
                ctx.fatal(e);
            }
        }
    }

    let mut level = match tcx.sess.opts.optimize {
        rustc_session::config::OptLevel::No => glcc_mir::OptLevel::None,
        rustc_session::config::OptLevel::Less => glcc_mir::OptLevel::One,
        rustc_session::config::OptLevel::More => glcc_mir::OptLevel::Speed,
        rustc_session::config::OptLevel::Aggressive => glcc_mir::OptLevel::Aggressive,
        rustc_session::config::OptLevel::Size => glcc_mir::OptLevel::Size,
        rustc_session::config::OptLevel::SizeMin => glcc_mir::OptLevel::MinSize,
    };
    if let Ok(v) = std::env::var("GLCC_OPT") {
        level = match v.as_str() {
            "0" | "none" => glcc_mir::OptLevel::None,
            "1" => glcc_mir::OptLevel::One,
            "2" | "speed" => glcc_mir::OptLevel::Speed,
            _ => level,
        };
    }
    if std::env::var_os("GLCC_DUMP_MIR").is_some() {
        eprintln!("{}", glcc_mir::display::dump_module_full(&ctx.module));
    }
    if std::env::var("GLCC_OPT").map(|v| v != "off").unwrap_or(true) {
        glcc_mir::optimize(&mut ctx.module, level);
    }
    if std::env::var_os("GLCC_DUMP_MIR").is_some() {
        eprintln!("=== optimized module ===\n{}", glcc_mir::display::dump_module_full(&ctx.module));
    }
    let errors = glcc_mir::verify::verify_module(&ctx.module);
    if !errors.is_empty() {
        if std::env::var_os("GLCC_DUMP_MIR").is_some() {
            eprintln!("=== optimized module ===\n{}", glcc_mir::display::dump_module_full(&ctx.module));
        }
        let shown: Vec<_> = errors.iter().take(10).cloned().collect();
        ctx.fatal(format!(
            "internal error: generated MIR failed verification:\n{}",
            shown.join("\n")
        ));
    }
    ctx.module
}

// ---------------------------------------------------------------------
// Signatures and declarations

fn fn_abi<'tcx>(ctx: &Ctx<'tcx>, instance: Instance<'tcx>) -> &'tcx FnAbi<'tcx, Ty<'tcx>> {
    use rustc_middle::ty::layout::FnAbiOf;
    let instance = Instance {
        def: instance.def,
        args: rustc_type_ir::set_aliases_to_non_rigid(ctx.tcx, instance.args)
            .skip_normalization(),
    };
    // FnAbi computation can ICE inside normalization for
    // projection-heavy signatures (FnOnce::Output of closures)
    // under the codegen env; retry under the instance's
    // post-analysis env.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ctx.layout_cx().fn_abi_of_instance(instance, ty::List::empty())
    })) {
        Ok(v) => v,
        Err(_) => {
            let cx = crate::ctx::LayoutCx {
                tcx: ctx.tcx,
                env: ty::TypingEnv::post_analysis(ctx.tcx, instance.def_id()),
            };
            cx.fn_abi_of_instance(instance, ty::List::empty())
        }
    }
}

fn fn_abi_of_ty<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>) -> TResult<&'tcx FnAbi<'tcx, Ty<'tcx>>> {
    use rustc_middle::ty::layout::FnAbiOf;
    let sig = ty.fn_sig(ctx.tcx);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ctx.layout_cx().fn_abi_of_fn_ptr(sig, ty::List::empty())
    })) {
        Ok(v) => Ok(v),
        Err(_) => {
            let env = match ctx.cur_def.get() {
                Some(def) => ty::TypingEnv::post_analysis(ctx.tcx, def),
                None => ty::TypingEnv::new(
                    ty::ParamEnv::empty(),
                    ty::TypingMode::PostAnalysis,
                ),
            };
            let cx = crate::ctx::LayoutCx { tcx: ctx.tcx, env };
            Ok(cx.fn_abi_of_fn_ptr(sig, ty::List::empty()))
        }
    }
}


/// glcc signature for a rustc FnAbi. ZST (`Ignore`) arguments drop
/// out; everything else maps through the layout type mapping and
/// glcc's backend does class-based placement itself (including
/// hidden-pointer returns for memory-class aggregates, which the
/// native backend derives from the return type).
fn glcc_sig<'tcx>(ctx: &Ctx<'tcx>, abi: &FnAbi<'tcx, Ty<'tcx>>) -> TResult<Signature> {
    match abi.conv {
        CanonAbi::C | CanonAbi::Rust => {}
        other => return Err(unsupported(format!("calling convention {other:?}"))),
    }
    let mut params = Vec::new();
    for arg in abi.args.iter() {
        match arg.mode {
            PassMode::Ignore => {}
            PassMode::Direct(_) | PassMode::Pair(..) | PassMode::Indirect { .. } | PassMode::IndirectUnsized { .. } => {
                params.push(glcc_ty(ctx, arg.layout.ty)?);
            }
            // `Cast` on SysV is small-struct-by-eightbytes packing;
            // mapping the layout type lets glcc's own classifier
            // reproduce it. Padded casts (i32 padding before an
            // f32) have no glcc equivalent and are rejected.
            PassMode::Cast { pad_i32_count: 0, .. } => {
                params.push(glcc_ty(ctx, arg.layout.ty)?);
            }
            PassMode::Cast { .. } => {
                return Err(unsupported(format!("padded Cast argument passing for `{}`", arg.layout.ty)));
            }
        }
    }
    let ret = if matches!(abi.ret.mode, PassMode::Ignore) {
        GTy::Void
    } else {
        glcc_ty(ctx, abi.ret.layout.ty)?
    };
    Ok(Signature { params, ret, variadic: abi.c_variadic, sret: false })
}

#[derive(Clone, Copy)]
enum Callee {
    Func(Func),
    Extern(Extern),
}

/// Instances whose MIR body rustc synthesizes (`instance_mir` handles
/// them): ordinary items plus the non-coroutine shims. Coroutine /
/// async-drop shims carry coroutine bodies we do not lower.
fn is_translatable_shim(def: InstanceKind<'_>) -> bool {
    match def {
        InstanceKind::Item(_) => true,
        InstanceKind::Shim(kind) => matches!(
            kind,
            ty::ShimKind::DropGlue(..)
                | ty::ShimKind::Clone(..)
                | ty::ShimKind::FnPtr(..)
                | ty::ShimKind::FnPtrAsPtr(..)
                | ty::ShimKind::FnPtrFromPtr(..)
                | ty::ShimKind::ClosureOnce { .. }
                | ty::ShimKind::ThreadLocal(_)
                | ty::ShimKind::VTable(_)
        ),
        _ => false,
    }
}

/// Ensure `instance` is declared (defined here or imported) and
/// return how to call it. Intrinsics are handled at the call site.
fn declare_instance<'tcx>(ctx: &mut Ctx<'tcx>, instance: Instance<'tcx>) -> TResult<Callee> {
    ctx.cur_def.set(Some(instance.def_id()));
    if let Some(f) = ctx.funcs.get(&instance) {
        return Ok(Callee::Func(*f));
    }
    if let Some(e) = ctx.externs.get(&instance) {
        return Ok(Callee::Extern(*e));
    }
    match instance.def {
        def if is_translatable_shim(def) => {
            let abi = fn_abi(ctx, instance);
            let sig = glcc_sig(ctx, abi)?;
            let name = ctx.tcx.symbol_name(instance).name.to_string();
            if ctx.tcx.should_codegen_locally(instance) {
                // Local-crate definitions are strong globals (the
                // mono collector only emits reachable ones);
                // upstream generic copies are weak so the same
                // instantiation in several crates cannot collide.
                let is_upstream = !instance.def_id().is_local();
                let fid = make_func_shell(ctx, &name, sig.clone(), false, is_upstream);
                ctx.funcs.insert(instance, fid);
                ctx.sigs.insert(instance, sig);
                Ok(Callee::Func(fid))
            } else {
                let ext = ctx.module.push_extern(&name, sig.clone());
                ctx.externs.insert(instance, ext);
                ctx.sigs.insert(instance, sig);
                Ok(Callee::Extern(ext))
            }
        }
        other => Err(unsupported(format!("declaration of instance kind {other:?}"))),
    }
}

fn make_func_shell<'tcx>(ctx: &mut Ctx<'tcx>, name: &str, sig: Signature, local: bool, weak: bool) -> Func {
    let (mut func, entry) = Function::new(name, sig.clone());
    func.local = local;
    func.weak = weak;
    let params: Vec<Value> = sig
        .params
        .iter()
        .enumerate()
        .map(|(index, ty)| {
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Param(entry, index as u32),
            })
        })
        .collect();
    func.blocks[entry].params = params;
    ctx.module.push_func(func)
}

/// Imported helper by symbol name (memcpy/abort/etc.).
fn extern_by_name<'tcx>(ctx: &mut Ctx<'tcx>, name: &str, sig: Signature) -> Extern {
    if let Some(e) = ctx.externs_by_name.get(name) {
        return *e;
    }
    let e = ctx.module.push_extern(name, sig);
    ctx.externs_by_name.insert(name.to_string(), e);
    e
}

fn static_name<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId) -> String {
    tcx.symbol_name(Instance::mono(tcx, def_id)).name.to_string()
}

fn declare_static<'tcx>(ctx: &mut Ctx<'tcx>, def_id: DefId) -> TResult<Global> {
    if let Some(g) = ctx.globals.get(&def_id) {
        return Ok(*g);
    }
    let ty = ctx.tcx.type_of(def_id).skip_binder();
    let gty = glcc_ty(ctx, ty)?;
    let align = ctx.layout_of(ty)?.align.abi.bytes();
    let name = static_name(ctx.tcx, def_id);
    let tls = ctx
        .tcx
        .codegen_fn_attrs(def_id)
        .flags
        .contains(rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags::THREAD_LOCAL);
    let gid = if def_id.krate == LOCAL_CRATE {
        let g = ctx.module.push_global(&name, gty, None);
        let data = &mut ctx.module.globals[g];
        data.writable = ctx.tcx.is_mutable_static(def_id);
        data.align = Some(align);
        data.tls = tls;
        g
    } else {
        // Upstream static: imported storage, defined in its own crate.
        // A thread-local upstream static still needs IE access on our
        // side: without the flag the backend PIC-loads the GOT offset
        // as if it were the address.
        let g = ctx.module.push_data_extern(&name, gty);
        ctx.module.globals[g].tls = tls;
        g
    };
    ctx.globals.insert(def_id, gid);
    ctx.global_names.insert(name, gid);
    Ok(gid)
}

/// Turn an allocation's image + relocations into glcc global data on
/// `gid` (whose type must be the byte-array of the right length, or
/// the static's own type for statics).
fn fill_from_alloc<'tcx>(ctx: &mut Ctx<'tcx>, gid: Global, alloc: ConstAllocation<'tcx>) -> TResult<()> {
    let inner = alloc.inner();
    let bytes = inner
        .inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len())
        .to_vec();
    let mut relocs: Vec<(u64, DataReloc)> = Vec::new();
    for (offset, prov) in inner.provenance().ptrs().iter() {
        let target_alloc = prov.alloc_id();
        // The target offset is stored in the alloc bytes themselves
        // (the pointer value at this slot), little-endian on all
        // targets glcc supports.
        let start = offset.bytes() as usize;
        let addend_bytes: [u8; 8] = bytes
            .get(start..start + 8)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 8]);
        let addend = i64::from_le_bytes(addend_bytes);
        let reloc = match ctx.tcx.global_alloc(target_alloc) {
            GlobalAlloc::Function { instance } => match declare_instance(ctx, instance)? {
                Callee::Func(f) => DataReloc::Func { target: f },
                Callee::Extern(e) => DataReloc::FuncExtern { target: e },
            },
            GlobalAlloc::Memory(_) => {
                let g = alloc_global(ctx, target_alloc)?;
                DataReloc::Global { target: g, addend }
            }
            GlobalAlloc::Static(def_id) => {
                let g = declare_static(ctx, def_id)?;
                DataReloc::Global { target: g, addend }
            }
            GlobalAlloc::VTable(..) => {
                let g = alloc_global(ctx, target_alloc)?;
                DataReloc::Global { target: g, addend }
            }
            GlobalAlloc::TypeId { .. } => {
                return Err(unsupported("TypeId allocation relocation"));
            }
        };
        relocs.push((offset.bytes(), reloc));
    }
    if std::env::var_os("GLCC_DEBUG_VTABLE").is_some() && bytes.len() >= 32 {
        eprintln!("alloc global gid={:?} len={} relocs={relocs:?}", gid.index(), bytes.len());
    }
    let data = &mut ctx.module.globals[gid];
    data.init = Some(GConst::Bytes(bytes));
    data.relocs = relocs;
    data.align = Some(inner.align.bytes());
    Ok(())
}

fn fill_static_init<'tcx>(ctx: &mut Ctx<'tcx>, def_id: DefId) -> TResult<()> {
    if def_id.krate != LOCAL_CRATE {
        return Ok(()); // imported storage, no image
    }
    let gid = declare_static(ctx, def_id)?;
    if ctx.module.globals[gid].init.is_some() {
        return Ok(());
    }
    let alloc = ctx.tcx.eval_static_initializer(def_id).unwrap();
    fill_from_alloc(ctx, gid, alloc)
}

/// Anonymous data for an allocation id (constant-pool bytes, string
/// literals, ...), as a byte-array global.
fn alloc_global<'tcx>(ctx: &mut Ctx<'tcx>, alloc_id: AllocId) -> TResult<Global> {
    if let Some(g) = ctx.alloc_globals.get(&alloc_id) {
        return Ok(*g);
    }
    let alloc = match ctx.tcx.global_alloc(alloc_id) {
        GlobalAlloc::Memory(alloc) => alloc,
        GlobalAlloc::Static(def_id) => {
            let g = declare_static(ctx, def_id)?;
            ctx.alloc_globals.insert(alloc_id, g);
            return Ok(g);
        }
        GlobalAlloc::VTable(ty, preds) => {
            if std::env::var_os("GLCC_DEBUG_VTABLE").is_some() {
                eprintln!("alloc_global {alloc_id:?} VTable ty={ty} preds={preds:?}");
            }
            // Canonical vtable allocation id (its global_alloc is
            // the Memory image with fn-pointer relocations).
            let alloc2 = ctx.tcx.vtable_allocation((ty, principal_predicate(ctx.tcx, preds)));
            let g = alloc_global(ctx, alloc2)?;
            ctx.alloc_globals.insert(alloc_id, g);
            return Ok(g);
        }
        other => return Err(unsupported(format!("global allocation {other:?}"))),
    };
    let name = format!(".rustc_alloc.{alloc_id:?}");
    let len = alloc.inner().len();
    if std::env::var_os("GLCC_DEBUG_VTABLE").is_some() && len >= 32 {
        eprintln!(
            "alloc_global {alloc_id:?} Memory len={len} prov={:?}",
            alloc.inner().provenance().ptrs().iter().collect::<Vec<_>>()
        );
    }
    let gty = GTy::Array { elem: Box::new(GTy::Int { bits: 8 }), len: len as u64 };
    let gid = ctx.module.push_global(&name, gty, None);
    ctx.module.globals[gid].writable = alloc.inner().mutability.is_mut();
    ctx.alloc_globals.insert(alloc_id, gid);
    ctx.global_names.insert(name, gid);
    fill_from_alloc(ctx, gid, alloc)?;
    Ok(gid)
}

// ---------------------------------------------------------------------
// Per-function translation state

/// Byte offset of a fat pair's metadata word inside `ty`, walking
/// single-field wrapper structs (`Box<dyn _>` is
/// `struct { struct { struct { ptr, ptr } } }`, so `Field(1)` on
/// the outer type does not exist). `None` if `ty` is not a
/// struct-wrapped fat pair.
fn fat_meta_offset(ty: &GTy) -> Option<i64> {
    match ty {
        GTy::Struct { fields, offsets, .. } => {
            // Zero-sized phantom fields (`PhantomData` in
            // `Box`/`Unique`/`NonNull`) are not part of the pair:
            // the metadata word is the second *non-empty* field,
            // or recurse into the sole non-empty field.
            let nz: Vec<(i64, &GTy)> = fields
                .iter()
                .zip(offsets.iter())
                .filter(|(f, _)| f.size_bytes() > 0)
                .map(|(f, o)| (*o as i64, f))
                .collect();
            match nz.len() {
                0 => None,
                1 => Some(nz[0].0 + fat_meta_offset(nz[0].1)?),
                _ => Some(nz[1].0),
            }
        }
        _ => None,
    }
}

/// Type of the `which`-th non-empty field of a fat pair inside
/// `ty`, walking single-field wrappers (see `fat_meta_offset`).
fn fat_nth_field_ty(ty: &GTy, which: usize) -> Option<GTy> {
    match ty {
        GTy::Struct { fields, .. } => {
            let nz: Vec<&GTy> = fields.iter().filter(|f| f.size_bytes() > 0).collect();
            match nz.len() {
                0 => None,
                1 => {
                    if which == 0 {
                        fat_nth_field_ty(nz[0], 0).or_else(|| Some((*nz[0]).clone()))
                    } else {
                        fat_nth_field_ty(nz[0], which)
                    }
                }
                _ => nz.get(which).map(|f| (*f).clone()),
            }
        }
        _ => None,
    }
}

/// Strip reference/raw-pointer/pattern-type wrappers to the
/// ultimate pointee type (for unsize metadata computation).
fn strip_layers<'tcx>(mut ty: Ty<'tcx>) -> Ty<'tcx> {
    loop {
        ty = match ty.kind() {
            ty::Ref(_, pointee, _) => *pointee,
            ty::RawPtr(pointee, _) => *pointee,
            ty::Pat(pointee, _) => *pointee,
            _ => return ty,
        };
    }
}

impl<'tcx> Placed<'tcx> {
    fn clone_placed(&self) -> Placed<'tcx> {
        Placed {
            addr: self.addr,
            rty: self.rty,
            gty: self.gty.clone(),
            variant: self.variant,
            meta: self.meta,
        }
    }
}

struct Placed<'tcx> {
    /// Address of the place; its glcc type is `Ptr { pointee: gty }`.
    addr: Value,
    rty: Ty<'tcx>,
    gty: GTy,
    variant: Option<VariantIdx>,
    /// Fat-pointer metadata (slice length) when this place was
    /// reached by dereferencing a fat pointer: used to materialize
    /// references to unsized places.
    meta: Option<Value>,
}

struct Fx<'a, 'tcx> {
    ctx: &'a mut Ctx<'tcx>,
    fid: Func,
    instance: Instance<'tcx>,
    abi: &'tcx FnAbi<'tcx, Ty<'tcx>>,
    local_tys: Vec<Ty<'tcx>>,
    slots: Vec<Option<Value>>,
    blocks: Vec<Block>,
    cur: Block,
    cur_bb: BasicBlock,
    body: &'tcx rustc_middle::mir::Body<'tcx>,
    panic_block: Option<Block>,
    /// glcc landing-pad block per rustc cleanup block.
    lpad_blocks: rustc_data_structures::fx::FxHashMap<BasicBlock, Block>,
    /// (exn, selector) block params of each cleanup *body* block.
    lpad_params: rustc_data_structures::fx::FxHashMap<BasicBlock, (Value, Value)>,
    /// Invoke-result stores to emit at a block's start:
    /// (param value, dest slot address).
    pending: rustc_data_structures::fx::FxHashMap<BasicBlock, Vec<(Value, Value)>>,
    abort_sink: Option<Block>,
    has_eh: bool,
}

impl<'a, 'tcx> Fx<'a, 'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.ctx.tcx
    }

    fn typename(&self) -> String {
        self.ctx.tcx.symbol_name(self.instance).name.to_string()
    }

    fn err<T>(&self, what: impl std::fmt::Display) -> TResult<T> {
        Err(format!("{}: in `{}`", unsupported(what), self.typename()))
    }

    fn emit(&mut self, kind: InstKind, result_ty: Option<GTy>) -> Option<Value> {
        let func = &mut self.ctx.module.funcs[self.fid];
        let result = result_ty.map(|ty| {
            func.values.push(ValueData {
                ty,
                def: Def::Inst(glcc_mir::Inst::from_usize(func.insts.len())),
            })
        });
        let inst = func.insts.push(InstData { block: self.cur, kind, result, loc: None });
        func.blocks[self.cur].insts.push(inst);
        result
    }

    fn emit_typed(&mut self, kind: InstKind, ty: GTy) -> Value {
        self.emit(kind, Some(ty)).unwrap()
    }

    fn push_value(&mut self, ty: GTy, def: Def) -> Value {
        self.ctx.module.funcs[self.fid].values.push(ValueData { ty, def })
    }

    fn iconst(&mut self, bits: u32, value: i128) -> Value {
        self.ctx.module.funcs[self.fid].push_const(GConst::Int { bits, value })
    }

    fn cur_ty(&self, v: Value) -> GTy {
        self.ctx.module.funcs[self.fid].values[v].ty.clone()
    }

    /// Re-tag a value to a different glcc type (bitcast). Used to
    /// give loaded pointers their pointee types for GEP stepping.
    /// Aggregate<->aggregate bitcasts go through memory: a register
    /// bitcast between different struct shapes is not a move the
    /// native backend (or SROA) handles reliably, while a
    /// store/load pair is plainly identity on the bytes.
    fn retag(&mut self, v: Value, ty: GTy) -> Value {
        let cur = self.cur_ty(v);
        if cur == ty {
            return v;
        }
        let both_agg = |t: &GTy| {
            matches!(t, GTy::Struct { .. } | GTy::Array { .. } | GTy::WideInt { .. } | GTy::Vector { .. })
        };
        // Equal-size reinterpretations involving an aggregate (in
        // either direction) also go through memory: register
        // bitcasts between scalar and aggregate shapes are not
        // reliably lowered by the native backend.
        if cur.size_bytes() == ty.size_bytes()
            && (both_agg(&cur) || both_agg(&ty))
            && !matches!(cur, GTy::Ptr { .. })
        {
            let tmp = self.emit_typed(
                InstKind::Alloca { pointee: ty.clone(), count: 1 },
                GTy::ptr(ty.clone()),
            );
            self.emit(
                InstKind::Store { addr: tmp, val: v, flags: MemFlags::plain() },
                None,
            );
            return self.emit_typed(
                InstKind::Load { addr: tmp, flags: MemFlags::plain() },
                ty,
            );
        }
        if matches!(&cur, GTy::Struct { fields, .. } if !fields.is_empty()) {
            if let GTy::Ptr { .. } = ty {
                // Fat pair -> thin pointer: field 0 is the address.
                let thin = self.emit_typed(
                    InstKind::ExtractValue { agg: v, index: 0 },
                    GTy::ptr(GTy::Void),
                );
                return if self.cur_ty(thin) == ty { thin } else { self.emit_typed(InstKind::Bitcast(thin), ty) };
            }
        }
        self.emit_typed(InstKind::Bitcast(v), ty)
    }

    /// Extract the `which`-th word of a fat pair that may be
    /// wrapped in single-field structs (`Box<dyn _>`), emitting
    /// each `ExtractValue` with its field's real type. Extracting
    /// `Field(0)`/`Field(1)` directly off the wrapper struct
    /// reads a phantom field instead. `None` if `v`'s type has
    /// no such field (a thin pointer).
    fn fat_field(&mut self, v: Value, which: usize) -> Option<Value> {
        let mut cur = v;
        loop {
            let ty = self.cur_ty(cur);
            match &ty {
                GTy::Struct { fields, .. } => {
                    let nz: Vec<u32> = fields
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| f.size_bytes() > 0)
                        .map(|(i, _)| i as u32)
                        .collect();
                    if nz.len() >= 2 {
                        let idx = nz[which.min(nz.len() - 1)];
                        let fty = fields[idx as usize].clone();
                        return Some(
                            self.emit_typed(InstKind::ExtractValue { agg: cur, index: idx }, fty),
                        );
                    } else if nz.len() == 1 {
                        let idx = nz[0];
                        let fty = fields[idx as usize].clone();
                        if fat_nth_field_ty(&fty, which).is_none() && which > 0 {
                            return None;
                        }
                        cur = self.emit_typed(InstKind::ExtractValue { agg: cur, index: idx }, fty);
                    } else {
                        return None;
                    }
                }
                _ => return if which == 0 { Some(cur) } else { None },
            }
        }
    }

    fn zero_value(&mut self, ty: &GTy) -> Value {
        match ty {
            GTy::Bool => self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 0 })),
            GTy::Int { bits } => self.iconst(*bits, 0),
            GTy::Float(_) => self.push_value(ty.clone(), Def::Const(GConst::Float {
                kind: match ty {
                    GTy::Float(k) => *k,
                    _ => unreachable!(),
                },
                bits: 0,
            })),
            GTy::Ptr { .. } => self.push_value(ty.clone(), Def::Const(GConst::Null)),
            _ => self.push_value(ty.clone(), Def::Const(GConst::Zero)),
        }
    }

    /// Substitute this instance's generic args into a body type
    /// (instance_mir returns the generic body; backends mono it).
    fn mono_ty(&self, ty: Ty<'tcx>) -> Ty<'tcx> {
        mono_ty_free(self.tcx(), self.instance, ty)
    }

    fn layout_of(&self, ty: Ty<'tcx>) -> TResult<TyAndLayout<'tcx>> {
        self.ctx.layout_of(self.mono_ty(ty))
    }

    fn glcc_ty(&self, ty: Ty<'tcx>) -> TResult<GTy> {
        glcc_ty(self.ctx, self.mono_ty(ty))
    }

    fn is_zst(&self, ty: Ty<'tcx>) -> bool {
        is_zst(self.ctx, ty)
    }

    fn is_cleanup_bb(&self, bb: BasicBlock) -> bool {
        self.body.basic_blocks[bb].is_cleanup
    }

    /// Landing-pad block for a rustc cleanup block: params
    /// (exn, selector), `Cleanup` clause, branching to the body
    /// block (the pre-created glcc block for `bb`, which gains the
    /// same two params for normal-edge entries from other cleanups).
    fn ensure_lpad(&mut self, bb: BasicBlock) -> Block {
        if let Some(b) = self.lpad_blocks.get(&bb) {
            return *b;
        }
        let body = self.blocks[bb.index()];
        let func = &mut self.ctx.module.funcs[self.fid];
        let base = func.blocks[body].params.len();
        let exn = func.values.push(ValueData {
            ty: GTy::ptr(GTy::Void),
            def: Def::Param(body, base as u32),
        });
        let sel = func.values.push(ValueData {
            ty: GTy::Int { bits: 32 },
            def: Def::Param(body, (base + 1) as u32),
        });
        func.blocks[body].params.push(exn);
        func.blocks[body].params.push(sel);
        let lpad = func.push_block(vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }]);
        func.blocks[lpad].lpad = Some([LpadClause::Cleanup].into_iter().collect());
        let lparams = func.blocks[lpad].params.clone();
        func.blocks[lpad].term = Some(Terminator::Br {
            dest: body,
            args: lparams.into_iter().collect(),
        });
        self.lpad_blocks.insert(bb, lpad);
        self.lpad_params.insert(bb, (exn, sel));
        self.has_eh = true;
        lpad
    }

    /// Sink landing pad for `unwind terminate(..)`: aborts.
    fn abort_sink_block(&mut self) -> Block {
        if let Some(b) = self.abort_sink {
            return b;
        }
        let ext = extern_by_name(
            self.ctx,
            "abort",
            Signature { params: vec![], ret: GTy::Void, variadic: false, sret: false },
        );
        let func = &mut self.ctx.module.funcs[self.fid];
        let body = func.push_block(vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }]);
        let lpad = func.push_block(vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }]);
        func.blocks[lpad].lpad = Some([LpadClause::Cleanup].into_iter().collect());
        let lparams = func.blocks[lpad].params.clone();
        func.blocks[lpad].term = Some(Terminator::Br {
            dest: body,
            args: lparams.into_iter().collect(),
        });
        let inst = func.insts.push(InstData {
            block: body,
            kind: InstKind::CallExtern { target: ext, args: [].into_iter().collect() },
            result: None,
            loc: None,
        });
        func.blocks[body].insts.push(inst);
        func.blocks[body].term = Some(Terminator::Unreachable);
        self.abort_sink = Some(lpad);
        self.has_eh = true;
        lpad
    }

    /// (dest block, args) for a normal edge to rustc `target`:
    /// cleanup targets are entered via their body block with the
    /// current cleanup's (exn, sel) forwarded.
    fn edge_dest(
        &mut self,
        target: BasicBlock,
    ) -> TResult<(Block, Vec<Value>)> {
        if self.is_cleanup_bb(target) {
            let _ = self.ensure_lpad(target);
            let body = self.blocks[target.index()];
            let (exn, sel) = match self.lpad_params.get(&self.cur_bb).copied() {
                Some(pair) => pair,
                // Normal edge into a cleanup block (only reachable
                // in dead code shapes): fabricate payload values.
                None => {
                    let exn = self.push_value(GTy::ptr(GTy::Void), Def::Const(GConst::Null));
                    let sel = self.iconst(32, 0);
                    (exn, sel)
                }
            };
            Ok((body, vec![exn, sel]))
        } else {
            Ok((self.blocks[target.index()], Vec::new()))
        }
    }

    /// Unwind landing block for a rustc unwind action, or None for
    /// a plain (non-unwinding) call.
    fn unwind_edge_block(&mut self, action: &UnwindAction) -> Block {
        match action {
            UnwindAction::Cleanup(bb) => self.ensure_lpad(*bb),
            UnwindAction::Terminate(_) => self.abort_sink_block(),
            UnwindAction::Continue | UnwindAction::Unreachable => {
                unreachable!("checked by caller")
            }
        }
    }

    /// Emit an Invoke terminator: result (if used) arrives as a new
    /// param on the normal block and is stored to `dest` at its
    /// start (see `pending` drain in translate_fn).
    #[allow(clippy::too_many_arguments)]
    fn emit_invoke(
        &mut self,
        callee: InvokeCallee,
        arg_vals: Vec<Value>,
        abi: &FnAbi<'tcx, Ty<'tcx>>,
        dest: &Placed<'tcx>,
        target: Option<BasicBlock>,
        unwind_block: Block,
    ) -> TResult<()> {
        let sig = glcc_sig(self.ctx, abi)?;
        // Call results are the normal block's leading params
        // (implicit); `normal_args` carries extra branch args. When
        // the normal target is itself a cleanup block, its body
        // block's (exn, sel) params are those extra args.
        let ret_used = !matches!(abi.ret.mode, PassMode::Ignore)
            && !self.is_zst(abi.ret.layout.ty);
        let (normal_bb, normal_glcc, mut normal_args): (BasicBlock, Block, Vec<Value>) =
            match target {
                // Diverging calls still unwind: dead normal block.
                None => {
                    let b = self.ctx.module.funcs[self.fid].push_block(vec![]);
                    self.ctx.module.funcs[self.fid].blocks[b].term =
                        Some(Terminator::Unreachable);
                    (self.cur_bb, b, Vec::new())
                }
                Some(bb) if self.is_cleanup_bb(bb) => {
                    let _ = self.ensure_lpad(bb);
                    let body = self.blocks[bb.index()];
                    let (exn, sel) = match self.lpad_params.get(&self.cur_bb).copied() {
                        Some(pair) => pair,
                        None => {
                            let exn = self
                                .push_value(GTy::ptr(GTy::Void), Def::Const(GConst::Null));
                            let sel = self.iconst(32, 0);
                            (exn, sel)
                        }
                    };
                    (bb, body, vec![exn, sel])
                }
                Some(bb) => (bb, self.blocks[bb.index()], Vec::new()),
            };
        if ret_used {
            if self.pending.contains_key(&normal_bb) {
                return self.err("shared invoke return block is not lowered yet");
            }
            // Insert the result param at index 0 (cleanup bodies
            // may already carry (exn, sel) params after it).
            let func = &mut self.ctx.module.funcs[self.fid];
            let pv = func.values.push(ValueData {
                ty: sig.ret.clone(),
                def: Def::Param(normal_glcc, 0),
            });
            for (i, param) in func.blocks[normal_glcc].params.iter().enumerate() {
                func.values[*param].def = Def::Param(normal_glcc, (i + 1) as u32);
            }
            func.blocks[normal_glcc].params.insert(0, pv);
            self.pending.entry(normal_bb).or_default().push((pv, dest.addr));
        }
        self.has_eh = true;
        self.ctx.module.funcs[self.fid].blocks[self.cur].term = Some(Terminator::Invoke {
            callee,
            args: arg_vals.into_iter().collect(),
            sig,
            normal: normal_glcc,
            normal_args: normal_args.drain(..).collect(),
            unwind: unwind_block,
        });
        Ok(())
    }

    fn const_int_of_operand(&mut self, op: &Operand<'tcx>) -> Option<i128> {
        let (v, _) = self.eval_operand(op).ok()?;
        match &self.ctx.module.funcs[self.fid].values[v].def {
            Def::Const(GConst::Int { value, .. }) => Some(*value),
            _ => None,
        }
    }

    fn local_ty(&self, local: Local) -> Ty<'tcx> {
        self.local_tys[local.index()]
    }

    fn dummy_addr(&mut self) -> Value {
        self.emit_typed(
            InstKind::Alloca { pointee: GTy::Int { bits: 8 }, count: 1 },
            GTy::ptr(GTy::Int { bits: 8 }),
        )
    }

    // -- places ------------------------------------------------------

    fn eval_place(&mut self, place: &Place<'tcx>) -> TResult<Placed<'tcx>> {
        let ty = self.local_ty(place.local);
        let mut cur = Placed {
            addr: match self.slots[place.local.index()] {
                Some(a) => a,
                None => self.dummy_addr(),
            },
            rty: ty,
            gty: self.glcc_ty(ty)?,
            variant: None,
            meta: None,
        };
        for proj in place.projection.iter() {
            cur = self.project(cur, &proj)?;
        }
        Ok(cur)
    }

    fn project(&mut self, base: Placed<'tcx>, proj: &ProjectionElem<Local, Ty<'tcx>>) -> TResult<Placed<'tcx>> {
        match proj {
            ProjectionElem::Deref => {
                let pointee = base.rty.builtin_deref(true).ok_or_else(|| {
                    unsupported(format!("Deref of non-pointer type {}", base.rty))
                })?;
                let gty = self.glcc_ty(pointee)?;
                let raw = self.load_at(&base, &base.gty.clone())?;
                // Fat pointers load as a {ptr, metadata} pair struct
                // (possibly wrapped in single-field structs, e.g.
                // `Box<dyn _>`): the data address is the pair's
                // first word, NOT a bitcast of the pair (which
                // would reinterpret both registers).
                let (thin, meta) = if matches!(base.gty, GTy::Struct { .. }) {
                    let data = self.fat_field(raw, 0).unwrap_or(raw);
                    let thin = self.retag(data, GTy::ptr(GTy::Void));
                    let meta = self.fat_field(raw, 1);
                    (thin, meta)
                } else {
                    (raw, None)
                };
                let addr = self.retag(thin, GTy::ptr(gty.clone()));
                Ok(Placed { addr, rty: pointee, gty, variant: None, meta })
            }
            ProjectionElem::Field(field, field_ty) => {
                let layout = self.layout_of(base.rty)?;
                let synth = enum_field_index(&layout, base.variant, field.index());
                let gty = self.glcc_ty(*field_ty)?;
                let addr = self.gep(base.addr, GepIndex::Field(synth as u32), gty.clone());
                Ok(Placed { addr, rty: *field_ty, gty, variant: base.variant, meta: base.meta })
            }
            ProjectionElem::Index(local) => {
                let layout = self.layout_of(base.rty)?;
                let elem_ty = self.ctx.field_layout(&layout, 0)?.ty;
                let gty = self.glcc_ty(elem_ty)?;
                let idx = self.load_local(*local)?;
                let addr = self.emit_typed(
                    InstKind::GetElementPtr {
                        base: base.addr,
                        indices: [GepIndex::Index(idx)].into_iter().collect(),
                    },
                    GTy::ptr(gty.clone()),
                );
                Ok(Placed { addr, rty: elem_ty, gty, variant: None, meta: None })
            }
            ProjectionElem::ConstantIndex { offset, from_end, .. } => {
                let layout = self.layout_of(base.rty)?;
                let elem_ty = self.ctx.field_layout(&layout, 0)?.ty;
                let gty = self.glcc_ty(elem_ty)?;
                let idx = if *from_end {
                    match base.rty.kind() {
                        ty::Array(_, len) => {
                            let count = len.try_to_target_usize(self.tcx());
                            match count.and_then(|c| c.checked_sub(*offset)) {
                                Some(i) => i,
                                None => return self.err(format!("ConstantIndex from_end {offset} out of range")),
                            }
                        }
                        _ => {
                            // Length is the fat-pointer metadata
                            // captured by the Deref projection.
                            let Some(parent_len) = base.meta else {
                                return self.err("ConstantIndex from_end on slice without known length");
                            };
                            let off = self.iconst(64, *offset as i128);
                            let idx_v = self.emit_typed(
                                InstKind::Sub(parent_len, off),
                                GTy::Int { bits: 64 },
                            );
                            let addr = self.emit_typed(
                                InstKind::GetElementPtr {
                                    base: base.addr,
                                    indices: [GepIndex::Index(idx_v)].into_iter().collect(),
                                },
                                GTy::ptr(gty.clone()),
                            );
                            return Ok(Placed { addr, rty: elem_ty, gty, variant: None, meta: None });
                        }
                    }
                } else {
                    *offset
                };
                let addr = self.emit_typed(
                    InstKind::GetElementPtr {
                        base: base.addr,
                        indices: [GepIndex::ConstIndex(idx)].into_iter().collect(),
                    },
                    GTy::ptr(gty.clone()),
                );
                Ok(Placed { addr, rty: elem_ty, gty, variant: None, meta: None })
            }
            ProjectionElem::Subslice { from, to, from_end } => {
                let layout = self.layout_of(base.rty)?;
                let elem_ty = self.ctx.field_layout(&layout, 0)?.ty;
                let gty = self.glcc_ty(elem_ty)?;
                let addr = self.emit_typed(
                    InstKind::GetElementPtr {
                        base: base.addr,
                        indices: [GepIndex::ConstIndex(*from)].into_iter().collect(),
                    },
                    GTy::ptr(gty.clone()),
                );
                // Adjusted length metadata for the subslice.
                let meta = if !from_end && *to != u64::MAX {
                    Some(self.iconst(64, (*to - *from) as i128))
                } else if let Some(parent_len) = base.meta {
                    let sub = self.iconst(64, (*from + if *from_end { *to } else { 0 }) as i128);
                    let len = self.emit_typed(
                        InstKind::Sub(parent_len, sub),
                        GTy::Int { bits: 64 },
                    );
                    Some(len)
                } else {
                    None
                };
                // NOTE: gty here is the *element* type (GEP result
                // pointee); keep place gty as the slice/array type
                // for later steps by reinterpreting via base.gty.
                Ok(Placed { addr, rty: base.rty, gty: base.gty.clone(), variant: None, meta })
            }
            ProjectionElem::Downcast(_, variant) => Ok(Placed { variant: Some(*variant), ..base }),
            ProjectionElem::OpaqueCast(new_ty) | ProjectionElem::UnwrapUnsafeBinder(new_ty) => {
                let gty = self.glcc_ty(*new_ty)?;
                // The underlying storage is unchanged; retag the
                // address so later GEP steps see the new pointee.
                let addr = self.retag(base.addr, GTy::ptr(gty.clone()));
                Ok(Placed { addr, rty: *new_ty, gty, ..base })
            }
            ProjectionElem::PhantomDeref => Ok(base),
        }
    }

    fn gep(&mut self, base: Value, idx: GepIndex, result_pointee: GTy) -> Value {
        self.emit_typed(
            InstKind::GetElementPtr { base, indices: [idx].into_iter().collect() },
            GTy::ptr(result_pointee),
        )
    }

    fn load_at(&mut self, p: &Placed<'tcx>, ty: &GTy) -> TResult<Value> {
        if self.is_zst(p.rty) {
            Ok(self.zero_value(ty))
        } else {
            Ok(self.emit_typed(
                InstKind::Load { addr: p.addr, flags: MemFlags::plain() },
                ty.clone(),
            ))
        }
    }

    fn load_place(&mut self, p: &Placed<'tcx>) -> TResult<Value> {
        self.load_at(p, &p.gty.clone())
    }

    fn load_local(&mut self, local: Local) -> TResult<Value> {
        let ty = self.local_ty(local);
        let gty = self.glcc_ty(ty)?;
        if self.is_zst(ty) {
            return Ok(self.zero_value(&gty));
        }
        let addr = self.slots[local.index()].unwrap();
        Ok(self.emit_typed(
            InstKind::Load { addr, flags: MemFlags::plain() },
            gty,
        ))
    }

    fn store_place(&mut self, p: &Placed<'tcx>, val: Value) -> TResult<()> {
        if self.is_zst(p.rty) {
            return Ok(());
        }
        self.emit(InstKind::Store { addr: p.addr, val, flags: MemFlags::plain() }, None);
        Ok(())
    }

    /// Store `val` (of glcc type `ty`) into field `synth` of `p`.
    fn store_field(&mut self, p: &Placed<'tcx>, synth: u32, ty: GTy, val: Value) -> TResult<()> {
        if ty.size_bytes() == 0 {
            return Ok(());
        }
        let addr = self.gep(p.addr, GepIndex::Field(synth), ty);
        self.emit(InstKind::Store { addr, val, flags: MemFlags::plain() }, None);
        Ok(())
    }

    fn load_field(&mut self, p: &Placed<'tcx>, synth: u32, ty: GTy) -> Value {
        let addr = self.gep(p.addr, GepIndex::Field(synth), ty.clone());
        self.emit_typed(InstKind::Load { addr, flags: MemFlags::plain() }, ty)
    }

    // -- discriminant helpers ----------------------------------------

    fn set_discriminant(&mut self, p: &Placed<'tcx>, variant: VariantIdx) -> TResult<()> {
        let layout = self.layout_of(p.rty)?;
        let Some(tag) = crate::ty::enum_tag(&layout) else {
            return Ok(()); // univariant: no tag to write
        };
        use crate::ty::TagInfo;
        match tag {
            TagInfo::Direct { prim, synth } => {
                let bits = scalar_bits(prim);
                let val = discriminant_value(self.tcx(), p.rty, variant);
                let tag_ty = crate::ty::scalar_ty(prim);
                let v = if matches!(prim, Primitive::Pointer(_)) {
                    let c = self.iconst(64, trunc_i128(val, 64));
                    self.emit_typed(InstKind::IntToPtr(c), tag_ty.clone())
                } else {
                    self.iconst(bits.max(1), trunc_i128(val, bits.max(1)))
                };
                self.store_field(p, synth as u32, tag_ty, v)
            }
            TagInfo::Niche { prim, synth, niche_start, niche_end, niche_start_value, .. } => {
                // Only niche-range variants write the tag field;
                // the untagged variant's payload store writes it.
                let vi = variant.index();
                if vi < niche_start.index() || vi > niche_end.index() {
                    return Ok(());
                }
                let stored = niche_start_value + (vi - niche_start.index()) as u128;
                let tag_ty = crate::ty::scalar_ty(prim);
                let v = if matches!(prim, Primitive::Pointer(_)) {
                    let c = self.iconst(64, stored as u64 as i128);
                    self.emit_typed(InstKind::IntToPtr(c), tag_ty.clone())
                } else {
                    let bits = scalar_bits(prim).max(1);
                    self.iconst(bits, trunc_i128(stored as i128, bits))
                };
                self.store_field(p, synth as u32, tag_ty, v)
            }
        }
    }

    fn needs_drop_ty(&self, ty: Ty<'tcx>) -> bool {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.tcx()
                .needs_drop_raw(ty::TypingEnv::fully_monomorphized().as_query_input(ty))
        })) {
            Ok(v) => v,
            Err(_) => true,
        }
    }

    /// Inline recursive drops (fallback when drop-glue resolution
    /// fails, e.g. closure types with escaping binders): drop each
    /// field/element that needs dropping. Panics during these drops
    /// do not unwind (plain calls) — accepted approximation.
    fn drop_place_inline(&mut self, p: &Placed<'tcx>) -> TResult<()> {
        let ty = self.mono_ty(p.rty);
        if !self.needs_drop_ty(ty) {
            return Ok(());
        }
        match ty.kind() {
            ty::Adt(def, args) => {
                let def = *def;
                let args = *args;
                if def.is_enum() {
                    // Switch on discriminant, drop the active
                    // variant's fields in each arm.
                    let layout = self.layout_of(ty)?;
                    if !matches!(layout.variants, Variants::Multiple { .. }) {
                        return self.drop_fields_inline(p, ty, def.non_enum_variant(), args)
                            .map_err(|e| {
                                format!("{e}: in `{}`", self.typename())
                            });
                    }
                    let discr = self.load_discriminant(p)?;
                    let discr_bits = self
                        .layout_of(ty.discriminant_ty(self.tcx()))?
                        .size
                        .bits() as u32;
                    let join = self.ctx.module.funcs[self.fid].push_block(vec![]);
                    let mut cur = self.cur;
                    for (vidx, variant) in def.variants().iter().enumerate() {
                        let vidx = rustc_abi::VariantIdx::from_usize(vidx);
                        let vblock = self.ctx.module.funcs[self.fid].push_block(vec![]);
                        // compare discr == discriminant_for_variant
                        let dv = discriminant_value(self.tcx(), ty, vidx);
                        let c = self.iconst(discr_bits.max(1), dv);
                        let cond = self.emit_typed(
                            InstKind::Icmp { pred: IcmpPred::Eq, lhs: discr, rhs: c },
                            GTy::Bool,
                        );
                        let next = self.ctx.module.funcs[self.fid].push_block(vec![]);
                        self.ctx.module.funcs[self.fid].blocks[cur].term =
                            Some(Terminator::CondBr {
                                cond,
                                then_block: vblock,
                                else_block: next,
                                then_args: [].into_iter().collect(),
                                else_args: [].into_iter().collect(),
                            });
                        self.cur = vblock;
                        let base = Placed {
                            addr: p.addr,
                            rty: ty,
                            gty: p.gty.clone(),
                            variant: Some(vidx),
                            meta: p.meta,
                        };
                        self.drop_fields_inline(&base, ty, variant, args)?;
                        self.br_to_glcc(join);
                        self.cur = next;
                        cur = next;
                    }
                    self.cur = join;
                    Ok(())
                } else {
                    self.drop_fields_inline(p, ty, def.non_enum_variant(), args)
                }
            }
            ty::Tuple(fields) => {
                let fields = fields.clone();
                for (i, fty) in fields.iter().enumerate() {
                    let fty = self.mono_ty(fty);
                    if self.needs_drop_ty(fty) {
                        let fp = self.project(
                            p.clone_placed(),
                            &ProjectionElem::Field(rustc_abi::FieldIdx::from_usize(i), fty),
                        )?;
                        self.drop_place_inline(&fp)?;
                    }
                }
                Ok(())
            }
            ty::Closure(..) => {
                let layout = self.layout_of(ty)?;
                let count = layout.fields.count();
                for i in 0..count {
                    let fty = self.ctx.field_layout(&layout, i)?.ty;
                    let fty = self.mono_ty(fty);
                    if self.needs_drop_ty(fty) {
                        let fp = self.project(
                            p.clone_placed(),
                            &ProjectionElem::Field(rustc_abi::FieldIdx::from_usize(i), fty),
                        )?;
                        self.drop_place_inline(&fp)?;
                    }
                }
                Ok(())
            }
            ty::Array(elem, len) => {
                let elem = *elem;
                let len = len
                    .try_to_target_usize(self.tcx())
                    .ok_or_else(|| unsupported("array drop with non-const length"))?;
                if !self.needs_drop_ty(elem) {
                    return Ok(());
                }
                let elem_gty = self.glcc_ty(elem)?;
                if len <= 64 {
                    for i in 0..len {
                        let addr = self.gep(p.addr, GepIndex::ConstIndex(i), elem_gty.clone());
                        let ep = Placed {
                            addr,
                            rty: elem,
                            gty: elem_gty.clone(),
                            variant: None,
                            meta: None,
                        };
                        self.drop_place_inline(&ep)?;
                    }
                    return Ok(());
                }
                // Loop over elements with a counter slot.
                let counter = self.emit_typed(
                    InstKind::Alloca { pointee: GTy::Int { bits: 64 }, count: 1 },
                    GTy::ptr(GTy::Int { bits: 64 }),
                );
                let zero = self.iconst(64, 0);
                self.emit(
                    InstKind::Store { addr: counter, val: zero, flags: MemFlags::plain() },
                    None,
                );
                let header = self.ctx.module.funcs[self.fid].push_block(vec![]);
                self.br_to_glcc(header);
                self.cur = header;
                let idx = self.emit_typed(
                    InstKind::Load { addr: counter, flags: MemFlags::plain() },
                    GTy::Int { bits: 64 },
                );
                let len_c = self.iconst(64, len as i128);
                let cond = self.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Ult, lhs: idx, rhs: len_c },
                    GTy::Bool,
                );
                let body_b = self.ctx.module.funcs[self.fid].push_block(vec![]);
                let done_b = self.ctx.module.funcs[self.fid].push_block(vec![]);
                self.ctx.module.funcs[self.fid].blocks[header].term =
                    Some(Terminator::CondBr {
                        cond,
                        then_block: body_b,
                        else_block: done_b,
                        then_args: [].into_iter().collect(),
                        else_args: [].into_iter().collect(),
                    });
                self.cur = body_b;
                let addr = self.emit_typed(
                    InstKind::GetElementPtr {
                        base: p.addr,
                        indices: [GepIndex::Index(idx)].into_iter().collect(),
                    },
                    GTy::ptr(elem_gty.clone()),
                );
                let ep = Placed { addr, rty: elem, gty: elem_gty, variant: None, meta: None };
                self.drop_place_inline(&ep)?;
                let idx2 = self.emit_typed(
                    InstKind::Load { addr: counter, flags: MemFlags::plain() },
                    GTy::Int { bits: 64 },
                );
                let one = self.iconst(64, 1);
                let next_idx = self.emit_typed(InstKind::Add(idx2, one), GTy::Int { bits: 64 });
                self.emit(
                    InstKind::Store { addr: counter, val: next_idx, flags: MemFlags::plain() },
                    None,
                );
                self.br_to_glcc(header);
                self.cur = done_b;
                Ok(())
            }
            ty::Dynamic(..) => {
                // Call vtable drop (slot 0) on the data pointer, if
                // non-null (mirroring cg_cl's dyn drop handling).
                // A place reached by dereferencing a fat pointer
                // already carries data+metadata split out
                // (`addr`/`meta`); only a place addressing a stored
                // pair needs loading it.
                let (data, vtable) = match p.meta {
                    Some(meta) => {
                        let data = self.retag(p.addr, GTy::ptr(GTy::Void));
                        let vtable = self.retag(meta, GTy::ptr(GTy::Void));
                        (data, vtable)
                    }
                    None => {
                        let pair = self.load_place(p)?;
                        let data_raw = self.fat_field(pair, 0).unwrap_or(pair);
                        let data = self.retag(data_raw, GTy::ptr(GTy::Void));
                        let vtable_raw = self.fat_field(pair, 1).unwrap_or(pair);
                        let vtable = self.retag(vtable_raw, GTy::ptr(GTy::Void));
                        (data, vtable)
                    }
                };
                let drop_fn = self.emit_typed(
                    InstKind::Load { addr: vtable, flags: MemFlags::plain() },
                    GTy::ptr(GTy::Void),
                );
                let nullv = self.push_value(GTy::ptr(GTy::Void), Def::Const(GConst::Null));
                let is_null = self.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Eq, lhs: drop_fn, rhs: nullv },
                    GTy::Bool,
                );
                let call_b = self.ctx.module.funcs[self.fid].push_block(vec![]);
                let done_b = self.ctx.module.funcs[self.fid].push_block(vec![]);
                self.ctx.module.funcs[self.fid].blocks[self.cur].term =
                    Some(Terminator::CondBr {
                        cond: is_null,
                        then_block: done_b,
                        else_block: call_b,
                        then_args: [].into_iter().collect(),
                        else_args: [].into_iter().collect(),
                    });
                self.cur = call_b;
                self.emit(
                    InstKind::CallIndirect {
                        callee: drop_fn,
                        args: [data].into_iter().collect(),
                        sig: Signature {
                            params: vec![GTy::ptr(GTy::Void)],
                            ret: GTy::Void,
                            variadic: false,
                            sret: false,
                        },
                    },
                    None,
                );
                self.br_to_glcc(done_b);
                self.cur = done_b;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn drop_fields_inline(
        &mut self,
        p: &Placed<'tcx>,
        _ty: Ty<'tcx>,
        variant: &rustc_middle::ty::VariantDef,
        args: ty::GenericArgsRef<'tcx>,
    ) -> TResult<()> {
        for (i, field) in variant.fields.iter().enumerate() {
            let fty = self.mono_ty(field.ty(self.tcx(), args).skip_norm_wip());
            if self.needs_drop_ty(fty) {
                let fp = self.project(
                    p.clone_placed(),
                    &ProjectionElem::Field(rustc_abi::FieldIdx::from_usize(i), fty),
                )?;
                self.drop_place_inline(&fp)?;
            }
        }
        Ok(())
    }

    fn br_to_glcc(&mut self, dest: Block) {
        self.ctx.module.funcs[self.fid].blocks[self.cur].term = Some(Terminator::Br {
            dest,
            args: [].into_iter().collect(),
        });
    }

    fn load_discriminant(&mut self, p: &Placed<'tcx>) -> TResult<Value> {
        let layout = self.layout_of(p.rty)?;
        let discr_ty = p.rty.discriminant_ty(self.tcx());
        let discr_bits = self.layout_of(discr_ty)?.size.bits() as u32;
        let Some(tag) = crate::ty::enum_tag(&layout) else {
            return Ok(self.iconst(discr_bits.max(1), 0));
        };
        use crate::ty::TagInfo;
        match tag {
            TagInfo::Direct { prim, synth } => {
                let tag_ty = crate::ty::scalar_ty(prim);
                let tag_bits = scalar_bits(prim);
                let raw = self.load_field(p, synth as u32, tag_ty);
                if tag_bits == discr_bits {
                    Ok(raw)
                } else if tag_bits < discr_bits {
                    let signed = matches!(prim, Primitive::Int(_, true));
                    let kind = if signed { InstKind::Sext(raw) } else { InstKind::Zext(raw) };
                    Ok(self.emit_typed(kind, GTy::Int { bits: discr_bits }))
                } else {
                    Ok(self.emit_typed(InstKind::Trunc(raw), GTy::Int { bits: discr_bits }))
                }
            }
            TagInfo::Niche {
                prim,
                synth,
                untagged,
                niche_start,
                niche_end,
                niche_start_value,
            } => {
                // Niche encodings: discriminant == variant index.
                let tag_ty = crate::ty::scalar_ty(prim);
                let raw = self.load_field(p, synth as u32, tag_ty);
                let val64: Value = if matches!(prim, Primitive::Pointer(_)) {
                    self.emit_typed(InstKind::PtrToInt(raw), GTy::Int { bits: 64 })
                } else {
                    let bits = scalar_bits(prim);
                    if bits == 64 {
                        raw
                    } else {
                        self.emit_typed(InstKind::Zext(raw), GTy::Int { bits: 64 })
                    }
                };
                let lo = self.iconst(64, niche_start_value as u64 as i128);
                let hi_count = (niche_end.index() - niche_start.index() + 1) as i128;
                let hi = self.iconst(64, niche_start_value as u64 as i128 + hi_count);
                let ge = self.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Uge, lhs: val64, rhs: lo },
                    GTy::Bool,
                );
                let lt = self.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Ult, lhs: val64, rhs: hi },
                    GTy::Bool,
                );
                let in_niche = self.emit_typed(InstKind::And(ge, lt), GTy::Bool);
                let diff = {
                    let c = self.iconst(64, niche_start_value as u64 as i128);
                    self.emit_typed(InstKind::Sub(val64, c), GTy::Int { bits: 64 })
                };
                let niche_idx = {
                    let c = self.iconst(64, niche_start.index() as i128);
                    self.emit_typed(InstKind::Add(diff, c), GTy::Int { bits: 64 })
                };
                let untagged_v = self.iconst(64, untagged.index() as i128);
                let variant = self.emit_typed(
                    InstKind::Select { cond: in_niche, then_val: niche_idx, else_val: untagged_v },
                    GTy::Int { bits: 64 },
                );
                if discr_bits == 64 {
                    Ok(variant)
                } else if discr_bits < 64 {
                    Ok(self.emit_typed(InstKind::Trunc(variant), GTy::Int { bits: discr_bits }))
                } else {
                    Ok(self.emit_typed(InstKind::Zext(variant), GTy::Int { bits: discr_bits }))
                }
            }
        }
    }

    // -- operands ----------------------------------------------------

    fn eval_operand(&mut self, op: &Operand<'tcx>) -> TResult<(Value, Ty<'tcx>)> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                let p = self.eval_place(place)?;
                let ty = p.rty;
                let v = self.load_place(&p)?;
                Ok((v, ty))
            }
            Operand::Constant(c) => self.eval_const(c),
            Operand::RuntimeChecks(_) => {
                // Only ub_checks is modeled honestly; the others are
                // off in release builds and approximated as such.
                Ok((
                    self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 0 })),
                    self.tcx().types.bool,
                ))
            }
        }
    }

    fn eval_const(&mut self, c: &ConstOperand<'tcx>) -> TResult<(Value, Ty<'tcx>)> {
        // FnDef constants evaluate to ZeroSized (the type is a ZST),
        // losing the function identity; resolve the instance here
        // and materialize its address directly (cg_cl does the same).
        let const_ty = self.mono_ty(c.const_.ty());
        if let ty::FnDef(def_id, args) = const_ty.kind() {
            if let Ok(Some(inst)) = Instance::try_resolve(
                self.tcx(),
                self.ctx.typing_env(),
                *def_id,
                rustc_type_ir::set_aliases_to_non_rigid(self.tcx(), args.skip_binder())
                    .skip_normalization(),
            ) {
                // Intrinsic fn items have no address; those only
                // appear as call targets, handled in translate_call.
                if is_translatable_shim(inst.def) {
                    // FnDef types are ZSTs (empty struct in glcc
                    // mapping); a function address is a pointer.
                    let gty = GTy::ptr(GTy::Void);
                    let v = match declare_instance(self.ctx, inst)
                        .map_err(|e| format!("{e}: in `{}`", self.typename()))?
                    {
                        Callee::Func(f) => self.emit_typed(InstKind::FuncAddr { func: f }, gty),
                        Callee::Extern(e) => self.emit_typed(InstKind::ExternAddr { target: e }, gty),
                    };
                    return Ok((v, const_ty));
                }
            }
        }
        let mono_const = self
            .instance
            .try_instantiate_mir_and_normalize_erasing_regions(
                self.tcx(),
                ty::TypingEnv::fully_monomorphized(),
                ty::EarlyBinder::bind_unchecked(c.const_),
            )
            .unwrap_or(c.const_);
        let cv = mono_const
            .eval(self.tcx(), ty::TypingEnv::fully_monomorphized(), c.span)
            .map_err(|e| unsupported(format!("const eval failed: {e:?}")))?;
        let ty = mono_const.ty();
        let v = self.const_value_to_value(cv, ty)?;
        Ok((v, ty))
    }

    fn const_value_to_value(&mut self, cv: ConstValue, ty: Ty<'tcx>) -> TResult<Value> {
        let layout = self.layout_of(ty)?;
        let gty = self.glcc_ty(ty)?;
        if layout.is_zst() && !matches!(cv, ConstValue::Scalar(Scalar::Ptr(..))) {
            return Ok(self.zero_value(&gty));
        }
        match cv {
            ConstValue::Scalar(s) => self.scalar_to_value(s, ty, &gty),
            ConstValue::ZeroSized => Ok(self.zero_value(&gty)),
            ConstValue::Slice { alloc_id, meta } => {
                let gid = alloc_global(self.ctx, alloc_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                let base = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let tmp = self.emit_typed(
                    InstKind::Alloca { pointee: gty.clone(), count: 1 },
                    GTy::ptr(gty.clone()),
                );
                let a0 = self.gep(tmp, GepIndex::Field(0), GTy::ptr(GTy::Void));
                let v0 = self.retag(base, GTy::ptr(GTy::Void));
                self.emit(
                    InstKind::Store { addr: a0, val: v0, flags: MemFlags::plain() },
                    None,
                );
                let a1 = self.gep(tmp, GepIndex::Field(1), GTy::Int { bits: 64 });
                let v1 = self.iconst(64, meta as i128);
                self.emit(
                    InstKind::Store { addr: a1, val: v1, flags: MemFlags::plain() },
                    None,
                );
                Ok(self.emit_typed(
                    InstKind::Load { addr: tmp, flags: MemFlags::plain() },
                    gty,
                ))
            }
            ConstValue::Indirect { alloc_id, offset } => {
                let gid = alloc_global(self.ctx, alloc_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                let base = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let addr = if offset.bits() == 0 {
                    base
                } else {
                    self.byte_add(base, offset.bytes() as i64)
                };
                Ok(self.emit_typed(
                    InstKind::Load { addr, flags: MemFlags::plain() },
                    gty,
                ))
            }
        }
    }

    fn global_ty(&self, gid: Global) -> GTy {
        self.ctx.module.globals[gid].ty.clone()
    }

    /// `addr + off` bytes via integer arithmetic (works for any
    /// pointee type, unlike GEP which needs structural steps).
    fn byte_add(&mut self, addr: Value, off: i64) -> Value {
        let target = self.cur_ty(addr);
        let as_int = self.emit_typed(InstKind::PtrToInt(addr), GTy::Int { bits: 64 });
        let c = self.iconst(64, off as i128);
        let sum = self.emit_typed(InstKind::Add(as_int, c), GTy::Int { bits: 64 });
        self.emit_typed(InstKind::IntToPtr(sum), target)
    }

    fn scalar_to_value(&mut self, s: Scalar, ty: Ty<'tcx>, gty: &GTy) -> TResult<Value> {
        match s {
            Scalar::Int(int) => {
                let size = int.size();
                let bits = size.bits() as u32;
                let raw = int.to_bits(size);
                if ty.is_bool() {
                    Ok(self.push_value(
                        GTy::Bool,
                        Def::Const(GConst::Int { bits: 1, value: (raw & 1) as i128 }),
                    ))
                } else if matches!(ty.kind(), ty::Float(ty::FloatTy::F32)) {
                    Ok(self.push_value(gty.clone(), Def::Const(GConst::Float {
                        kind: glcc_mir::FloatKind::F32,
                        bits: raw,
                    })))
                } else if matches!(ty.kind(), ty::Float(ty::FloatTy::F64)) {
                    Ok(self.push_value(gty.clone(), Def::Const(GConst::Float {
                        kind: glcc_mir::FloatKind::F64,
                        bits: raw,
                    })))
                } else if matches!(ty.kind(), ty::Float(ty::FloatTy::F16)) {
                    Ok(self.push_value(gty.clone(), Def::Const(GConst::Float {
                        kind: glcc_mir::FloatKind::F16,
                        bits: raw,
                    })))
                } else if matches!(ty.kind(), ty::Float(ty::FloatTy::F128)) {
                    Ok(self.push_value(gty.clone(), Def::Const(GConst::Float {
                        kind: glcc_mir::FloatKind::F128,
                        bits: raw,
                    })))
                } else {
                    let v = self.iconst(bits.max(1), raw as i128);
                    // A scalar-layout aggregate (e.g. `Circle(2.0)`,
                    // whose layout is one f64) const-evals to a bare
                    // scalar: retag the bits to the glcc type so
                    // callers see the aggregate value, not an `i64`
                    // holding a float's bits (which call marshaling
                    // would dereference as an address).
                    if self.cur_ty(v) == *gty {
                        Ok(v)
                    } else {
                        Ok(self.retag(v, gty.clone()))
                    }
                }
            }
            Scalar::Ptr(ptr, _size) => self.pointer_to_value(&ptr, gty),
        }
    }

    fn pointer_to_value(
        &mut self,
        ptr: &rustc_middle::mir::interpret::Pointer<rustc_middle::mir::interpret::CtfeProvenance>,
        gty: &GTy,
    ) -> TResult<Value> {
        let (prov, offset) = ptr.prov_and_relative_offset();
        let alloc_id = prov.alloc_id();
        match self.tcx().global_alloc(alloc_id) {
            GlobalAlloc::Function { instance } => {
                if offset.bits() != 0 {
                    return self.err("function pointer with nonzero offset");
                }
                match declare_instance(self.ctx, instance)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?
                {
                    Callee::Func(f) => Ok(self.emit_typed(InstKind::FuncAddr { func: f }, gty.clone())),
                    Callee::Extern(e) => {
                        Ok(self.emit_typed(InstKind::ExternAddr { target: e }, gty.clone()))
                    }
                }
            }
            GlobalAlloc::Memory(_) => {
                let gid = alloc_global(self.ctx, alloc_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                let base = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let base = if offset.bits() == 0 {
                    base
                } else {
                    self.byte_add(base, offset.bytes() as i64)
                };
                Ok(self.retag(base, gty.clone()))
            }
            GlobalAlloc::Static(def_id) => {
                let gid = declare_static(self.ctx, def_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                let base = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let base = if offset.bits() == 0 {
                    base
                } else {
                    self.byte_add(base, offset.bytes() as i64)
                };
                Ok(self.retag(base, gty.clone()))
            }
            GlobalAlloc::VTable(..) => {
                let gid = alloc_global(self.ctx, alloc_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                let base = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let base = if offset.bits() == 0 {
                    base
                } else {
                    self.byte_add(base, offset.bytes() as i64)
                };
                Ok(self.retag(base, gty.clone()))
            }
            GlobalAlloc::TypeId { .. } => self.err("TypeId pointer constant"),
        }
    }

    // -- casts -------------------------------------------------------

    fn cast(
        &mut self,
        kind: CastKind,
        v: Value,
        src_ty: Ty<'tcx>,
        dst_ty: Ty<'tcx>,
    ) -> TResult<Value> {
        let (src_ty, dst_ty) = (self.mono_ty(src_ty), self.mono_ty(dst_ty));
        let dgty = self.glcc_ty(dst_ty)?;
        let layout = self.layout_of(src_ty)?;
        let src_bits = layout.size.bits().max(1);
        let dst_bits = self.layout_of(dst_ty)?.size.bits().max(1);
        match kind {
            CastKind::IntToInt => {
                if dst_bits > src_bits {
                    let signed = int_signed(src_ty);
                    let k = if signed { InstKind::Sext(v) } else { InstKind::Zext(v) };
                    Ok(self.emit_typed(k, dgty))
                } else if dst_bits < src_bits {
                    Ok(self.emit_typed(InstKind::Trunc(v), dgty))
                } else {
                    Ok(self.retag(v, dgty))
                }
            }
            CastKind::FloatToInt => {
                let k = if int_signed(dst_ty) { InstKind::SFtoI(v) } else { InstKind::UFtoI(v) };
                Ok(self.emit_typed(k, dgty))
            }
            CastKind::IntToFloat => {
                let k = if int_signed(src_ty) { InstKind::SItoF(v) } else { InstKind::UItoF(v) };
                Ok(self.emit_typed(k, dgty))
            }
            CastKind::FloatToFloat => {
                if dst_bits < src_bits {
                    Ok(self.emit_typed(InstKind::Fptrunc(v), dgty))
                } else if dst_bits > src_bits {
                    Ok(self.emit_typed(InstKind::Fpext(v), dgty))
                } else {
                    Ok(self.retag(v, dgty))
                }
            }
            CastKind::PtrToPtr
            | CastKind::FnPtrToPtr
            | CastKind::Subtype
            | CastKind::BoxDerefTransmute => Ok(self.retag(v, dgty)),
            CastKind::PointerExposeProvenance => {
                Ok(self.emit_typed(InstKind::PtrToInt(v), dgty))
            }
            CastKind::PointerWithExposedProvenance => {
                Ok(self.emit_typed(InstKind::IntToPtr(v), dgty))
            }
            CastKind::PointerCoercion(coercion, _) => {
                use rustc_middle::ty::adjustment::PointerCoercion;
                match coercion {
                    PointerCoercion::MutToConstPointer
                    | PointerCoercion::ArrayToPointer
                    | PointerCoercion::UnsafeFnPointer
                    | PointerCoercion::ReifyFnPointer(_)
                    | PointerCoercion::ClosureFnPointer(_) => Ok(self.retag(v, dgty)),
                    PointerCoercion::Unsize => self.unsize_cast(v, src_ty, dst_ty),
                }
            }
            CastKind::Transmute => {
                if src_bits == dst_bits {
                    Ok(self.retag(v, dgty))
                } else {
                    // Retime through memory (sizes must agree for
                    // well-formed transmutes; UB otherwise).
                    let sgty = self.glcc_ty(src_ty)?;
                    let tmp = self.emit_typed(
                        InstKind::Alloca { pointee: sgty.clone(), count: 1 },
                        GTy::ptr(sgty),
                    );
                    self.emit(
                        InstKind::Store { addr: tmp, val: v, flags: MemFlags::plain() },
                        None,
                    );
                    Ok(self.emit_typed(
                        InstKind::Load { addr: tmp, flags: MemFlags::plain() },
                        dgty,
                    ))
                }
            }
        }
    }

    /// Unsize coercion (`&[T; N] as &[T]`, `&mut S<[T; N]> as
    /// &mut S<[T]>`, ...): the data pointer is unchanged; only the
    /// fat-pointer metadata (a slice length) is computed, by
    /// recursing into whichever ADT field's type actually changed.
    /// `dyn Trait` unsizing (which needs a synthesized vtable) is
    /// rejected.
    fn unsize_cast(&mut self, v: Value, src_ty: Ty<'tcx>, dst_ty: Ty<'tcx>) -> TResult<Value> {
        fn strip_ptr(mut ty: Ty<'_>) -> Ty<'_> {
            loop {
                ty = match ty.kind() {
                    ty::Ref(_, pointee, _) => *pointee,
                    ty::RawPtr(pointee, _) => *pointee,
                    // `pattern_type!(*const T is !null)` and friends
                    // wrap the underlying pointer type.
                    ty::Pat(pointee, _) => *pointee,
                    _ => return ty,
                };
            }
        }
        let dgty = self.glcc_ty(dst_ty)?;
        let (src_pointee, dst_pointee) = (strip_ptr(src_ty), strip_ptr(dst_ty));
        // Thin part of the source: if it is already fat, extract it.
        let src_is_fat = matches!(self.glcc_ty(src_ty)?, GTy::Struct { .. });
        let thin = if src_is_fat {
            // Field 0 of a wrapper struct (`Box<T>`) is itself a
            // struct, not the pointer: extract with real field
            // types via `fat_field`, then retag to a plain pointer.
            let data = self.fat_field(v, 0).unwrap_or(v);
            self.retag(data, GTy::ptr(GTy::Void))
        } else {
            self.retag(v, GTy::ptr(GTy::Void))
        };
        let meta = self.unsize_meta(src_ty, src_pointee, dst_pointee, v, src_is_fat)?;
        let tmp = self.emit_typed(
            InstKind::Alloca { pointee: dgty.clone(), count: 1 },
            GTy::ptr(dgty.clone()),
        );
        let a0 = self.gep(tmp, GepIndex::Field(0), GTy::ptr(GTy::Void));
        self.emit(InstKind::Store { addr: a0, val: thin, flags: MemFlags::plain() }, None);
        let meta_ty = self.cur_ty(meta);
        // `Field(1)` only exists on a flat fat pair; through
        // wrapper structs (`Box<dyn _>`, with phantom fields) the
        // metadata word sits at a byte offset instead.
        let a1 = match fat_meta_offset(&dgty) {
            Some(off) => {
                let base = self.retag(tmp, GTy::ptr(GTy::Void));
                self.byte_add(base, off)
            }
            None => self.gep(tmp, GepIndex::Field(1), meta_ty),
        };
        self.emit(InstKind::Store { addr: a1, val: meta, flags: MemFlags::plain() }, None);
        Ok(self.emit_typed(InstKind::Load { addr: tmp, flags: MemFlags::plain() }, dgty))
    }

    /// Slice-length metadata for an unsize from `src_pointee` to
    /// `dst_pointee` (both already stripped of one pointer layer).
    fn unsize_meta(
        &mut self,
        src_ty: Ty<'tcx>,
        src_pointee: Ty<'tcx>,
        dst_pointee: Ty<'tcx>,
        v: Value,
        src_is_fat: bool,
    ) -> TResult<Value> {
        let src_pointee = strip_layers(src_pointee);
        let dst_pointee = strip_layers(dst_pointee);
        // The vtable is for the type after exactly one dereference
        // of the cast source (`&&T as &dyn Debug` needs `&T`'s
        // vtable, not `T`'s); `src_pointee` strips every layer.
        // `pattern_type!` wrappers (e.g. `NonNull`'s
        // `pattern_type!(*const T is !null)` field, reached by the
        // `Box<T> -> Box<dyn _>` field recursion) are transparent:
        // strip through them, then take the one real dereference,
        // so `Box<Circle> -> Box<dyn Shape>` vends `Circle`'s
        // vtable instead of `*const Circle`'s (an empty one).
        let dyn_src = {
            let mut t = src_ty;
            loop {
                match t.kind() {
                    ty::Pat(pointee, _) => t = *pointee,
                    ty::Ref(_, pointee, _) | ty::RawPtr(pointee, _) => {
                        t = *pointee;
                        break t;
                    }
                    _ => break src_pointee,
                }
            }
        };
        match (src_pointee.kind(), dst_pointee.kind()) {
            (_, ty::Dynamic(preds, _)) => {
                let dst_principal = principal_predicate(self.tcx(), preds);
                if let ty::Dynamic(src_preds, _) = dyn_src.kind() {
                    // dyn -> dyn: same principal keeps the vtable;
                    // supertrait upcast loads the sub-vtable pointer
                    // from the old vtable at its slot.
                    let same_principal = principal_predicate(self.tcx(), src_preds).map(|b| b.def_id)
                        == dst_principal.map(|b| b.def_id);
                    let old_meta_raw = self.fat_field(v, 1);
                    let old_meta_v = match old_meta_raw {
                        Some(m) => m,
                        None => self.zero_value(&GTy::ptr(GTy::Void)),
                    };
                    let old_meta = self.retag(old_meta_v, GTy::ptr(GTy::Void));
                    if same_principal {
                        Ok(old_meta)
                    } else {
                        match self.tcx().supertrait_vtable_slot((src_pointee, dst_pointee)) {
                            Some(slot) => {
                                let addr = self.byte_add(old_meta, (slot * 8) as i64);
                                Ok(self.emit_typed(
                                    InstKind::Load { addr, flags: MemFlags::plain() },
                                    GTy::ptr(GTy::Void),
                                ))
                            }
                            None => Ok(old_meta),
                        }
                    }
                } else {
                    let alloc_id = self.tcx().vtable_allocation((dyn_src, dst_principal));
                    if std::env::var_os("GLCC_DEBUG_VTABLE").is_some() {
                        eprintln!(
                            "unsize_meta dyn_src={dyn_src} principal={dst_principal:?} alloc={alloc_id:?} src_ty={src_ty} src_pointee={src_pointee} dst_pointee={dst_pointee}"
                        );
                    }
                    let gid = alloc_global(self.ctx, alloc_id)
                        .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                    let base = self.emit_typed(
                        InstKind::GlobalAddr { global: gid },
                        GTy::ptr(self.global_ty(gid)),
                    );
                    Ok(self.retag(base, GTy::ptr(GTy::Void)))
                }
            }
            (_, ty::Slice(_)) => match src_pointee.kind() {
                ty::Array(_, len) => {
                    let n = len
                        .try_to_target_usize(self.tcx())
                        .ok_or_else(|| unsupported("Unsize with non-const array length"))?;
                    Ok(self.iconst(64, n as i128))
                }
                ty::Slice(_) if src_is_fat => {
                    let len_raw = self.fat_field(v, 1);
                    let len_v = match len_raw {
                        Some(m) => m,
                        None => self.iconst(64, 0),
                    };
                    Ok(self.retag(len_v, GTy::Int { bits: 64 }))
                }
                _ => self.err(format!(
                    "Unsize from `{src_pointee}` to `{dst_pointee}` (only array-to-slice tails are lowered)"
                )),
            },
            (ty::Adt(src_def, src_args), ty::Adt(dst_def, dst_args)) => {
                if src_def.did() != dst_def.did() {
                    return self.err(format!(
                        "Unsize between different ADTs `{src_pointee}` and `{dst_pointee}`"
                    ));
                }
                // Find the (single) field whose type changed and
                // recurse into it (struct tails, e.g. array iters).
                let variant = &src_def.non_enum_variant();
                for (i, field) in variant.fields.iter().enumerate() {
                    let sty = field.ty(self.tcx(), *src_args).skip_norm_wip();
                    let dty = field.ty(self.tcx(), *dst_args).skip_norm_wip();
                    if sty != dty {
                        // The changed field is a value stored inside
                        // the pointee at runtime; its unsizing is
                        // purely type-level here (the metadata is
                        // the tail's length), so recurse on types.
                        return self.unsize_meta(sty, sty, dty, v, false);
                    }
                    let _ = i;
                }
                self.err(format!("Unsize of `{src_pointee}` with no changed field"))
            }
            (ty::Tuple(src_fields), ty::Tuple(dst_fields)) => {
                for (sty, dty) in src_fields.iter().zip(dst_fields.iter()) {
                    if sty != dty {
                        return self.unsize_meta(sty, sty, dty, v, false);
                    }
                }
                self.err(format!("Unsize of tuple `{src_pointee}` with no changed field"))
            }
            _ => self.err(format!(
                "Unsize from `{src_pointee}` to `{dst_pointee}` (only slice tails are lowered)"
            )),
        }
    }

    // -- binary ops --------------------------------------------------

    fn binary_op(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        ty: Ty<'tcx>,
        gty: &GTy,
    ) -> TResult<Value> {
        let signed = int_signed(ty);
        let is_float = matches!(ty.kind(), ty::Float(_));
        let result = match op {
            BinOp::Add | BinOp::AddUnchecked => {
                if is_float { InstKind::FAdd(a, b) } else { InstKind::Add(a, b) }
            }
            BinOp::Sub | BinOp::SubUnchecked => {
                if is_float { InstKind::FSub(a, b) } else { InstKind::Sub(a, b) }
            }
            BinOp::Mul | BinOp::MulUnchecked => {
                if is_float { InstKind::FMul(a, b) } else { InstKind::Mul(a, b) }
            }
            BinOp::Div => {
                if is_float {
                    InstKind::FDiv(a, b)
                } else if signed {
                    InstKind::Sdiv(a, b)
                } else {
                    InstKind::Udiv(a, b)
                }
            }
            BinOp::Rem => {
                if is_float {
                    // No float-rem inst in glcc MIR; route through
                    // fmod via extern is wrong for f64-only targets —
                    // reject so it fails loudly.
                    return self.err("float remainder (`%` on floats) is not lowered yet");
                } else if signed {
                    InstKind::Srem(a, b)
                } else {
                    InstKind::Urem(a, b)
                }
            }
            BinOp::BitXor => InstKind::Xor(a, b),
            BinOp::BitAnd => InstKind::And(a, b),
            BinOp::BitOr => InstKind::Or(a, b),
            BinOp::Shl | BinOp::ShlUnchecked => {
                let bits = int_bits(ty);
                let b = self.trunc_to(b, int_bits_of_value(self, b), bits);
                InstKind::Shl(a, b)
            }
            BinOp::Shr | BinOp::ShrUnchecked => {
                let bits = int_bits(ty);
                let b = self.trunc_to(b, int_bits_of_value(self, b), bits);
                if signed { InstKind::AShr(a, b) } else { InstKind::LShr(a, b) }
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let pred = cmp_pred(op, signed, is_float);
                return Ok(self.emit_typed(
                    if is_float {
                        InstKind::Fcmp { pred: float_pred(pred), lhs: a, rhs: b }
                    } else {
                        InstKind::Icmp { pred, lhs: a, rhs: b }
                    },
                    GTy::Bool,
                ));
            }
            BinOp::Cmp => {
                return self.err("BinOp::Cmp outside assignment lowering");
            }
            BinOp::Offset => {
                // ptr.offset: GEP with a dynamic index over the
                // pointee. Aggregate pointees other than arrays have
                // no valid GEP step, so fall back to byte arithmetic.
                let pointee = ty.builtin_deref(true).unwrap_or(ty);
                let pgty = self.glcc_ty(pointee)?;
                if pgty.is_aggregate() && !matches!(pgty, GTy::Array { .. }) {
                    let base_ptr = if matches!(self.cur_ty(a), GTy::Struct { .. }) {
                        self.emit_typed(
                            InstKind::ExtractValue { agg: a, index: 0 },
                            GTy::ptr(GTy::Void),
                        )
                    } else {
                        a
                    };
                    let size = self.layout_of(pointee)?.size.bytes().max(1) as i128;
                    let off64 = match self.cur_ty(b) {
                        GTy::Int { bits: 64 } => b,
                        GTy::Int { bits } if bits < 64 => {
                            self.emit_typed(InstKind::Sext(b), GTy::Int { bits: 64 })
                        }
                        _ => b,
                    };
                    let bytes = if size == 1 {
                        off64
                    } else {
                        let c = self.iconst(64, size);
                        self.emit_typed(InstKind::Mul(off64, c), GTy::Int { bits: 64 })
                    };
                    let base = self.emit_typed(InstKind::PtrToInt(base_ptr), GTy::Int { bits: 64 });
                    let sum =
                        self.emit_typed(InstKind::Add(base, bytes), GTy::Int { bits: 64 });
                    return Ok(self.emit_typed(InstKind::IntToPtr(sum), GTy::ptr(pgty)));
                }
                let base = self.retag(a, GTy::ptr(pgty.clone()));
                return Ok(self.emit_typed(
                    InstKind::GetElementPtr {
                        base,
                        indices: [GepIndex::Index(b)].into_iter().collect(),
                    },
                    GTy::ptr(pgty),
                ));
            }
            BinOp::AddWithOverflow | BinOp::SubWithOverflow | BinOp::MulWithOverflow => {
                return self.err("WithOverflow op in scalar binary_op position");
            }
        };
        Ok(self.emit_typed(result, gty.clone()))
    }

    fn trunc_to(&mut self, v: Value, from_bits: u32, to_bits: u32) -> Value {
        if from_bits == to_bits {
            v
        } else if from_bits > to_bits {
            self.emit_typed(InstKind::Trunc(v), GTy::Int { bits: to_bits })
        } else {
            self.emit_typed(InstKind::Zext(v), GTy::Int { bits: to_bits })
        }
    }

    /// Widening overflow check for Add/Sub/MulWithOverflow.
    /// Returns (wrapped result, overflow flag as Bool).
    fn overflow_op(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        ty: Ty<'tcx>,
    ) -> TResult<(Value, Value)> {
        let bits = int_bits(ty);
        if bits >= 64 {
            return self.overflow_op_carry(op, a, b, ty);
        }
        let signed = int_signed(ty);
        // Widen past `bits` to a width the backend lowers (8/16/32/64/128);
        // bits+1 itself (9/17/33/65) is rejected by instruction selection.
        let wide = match bits {
            1..=7 => 8,
            8..=15 => 16,
            16..=31 => 32,
            32..=63 => 64,
            _ => 128,
        };
        let ext = |fx: &mut Fx<'a, 'tcx>, v: Value| {
            let k = if signed { InstKind::Sext(v) } else { InstKind::Zext(v) };
            fx.emit_typed(k, GTy::Int { bits: wide })
        };
        let (aw, bw) = (ext(self, a), ext(self, b));
        let wide_result = self.emit_typed(
            match op {
                BinOp::AddWithOverflow => InstKind::Add(aw, bw),
                BinOp::SubWithOverflow => InstKind::Sub(aw, bw),
                _ => InstKind::Mul(aw, bw),
            },
            GTy::Int { bits: wide },
        );
        let result = self.emit_typed(InstKind::Trunc(wide_result), GTy::Int { bits });
        let back = self.emit_typed(
            if signed { InstKind::Sext(result) } else { InstKind::Zext(result) },
            GTy::Int { bits: wide },
        );
        let overflow = self.emit_typed(
            InstKind::Icmp { pred: IcmpPred::Ne, lhs: back, rhs: wide_result },
            GTy::Bool,
        );
        Ok((result, overflow))
    }

    /// Overflow checks without a wider type (64/128-bit): sign/carry
    /// logic for add/sub; high-half multiply for 64-bit mul,
    /// divide-back for 128-bit mul.
    fn overflow_op_carry(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        ty: Ty<'tcx>,
    ) -> TResult<(Value, Value)> {
        let signed = int_signed(ty);
        let bits = int_bits(ty);
        let gty = GTy::Int { bits };
        let result = self.emit_typed(
            match op {
                BinOp::AddWithOverflow => InstKind::Add(a, b),
                BinOp::SubWithOverflow => InstKind::Sub(a, b),
                _ => InstKind::Mul(a, b),
            },
            gty.clone(),
        );
        let zero = self.iconst(bits, 0);
        let neg = |fx: &mut Fx<'a, 'tcx>, v: Value| {
            fx.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Slt, lhs: v, rhs: zero },
                GTy::Bool,
            )
        };
        let eq = |fx: &mut Fx<'a, 'tcx>, x: Value, y: Value| {
            fx.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: x, rhs: y },
                GTy::Bool,
            )
        };
        let overflow = match op {
            BinOp::AddWithOverflow => {
                if signed {
                    let sa = neg(self, a);
                    let sb = neg(self, b);
                    let sr = neg(self, result);
                    let same_ab = eq(self, sa, sb);
                    let diff_r = {
                        let one = self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 1 }));
                        self.emit_typed(InstKind::Xor(sr, one), GTy::Bool)
                    };
                    let _ = diff_r;
                    // overflow = (sa == sb) && (sr != sa)
                    let sr_ne = {
                        let one = self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 1 }));
                        self.emit_typed(InstKind::Xor(sr, one), GTy::Bool)
                    };
                    self.emit_typed(InstKind::And(same_ab, sr_ne), GTy::Bool)
                } else {
                    self.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Ult, lhs: result, rhs: a },
                        GTy::Bool,
                    )
                }
            }
            BinOp::SubWithOverflow => {
                if signed {
                    let sa = neg(self, a);
                    let sb = neg(self, b);
                    let sr = neg(self, result);
                    let diff_ab = self.emit_typed(InstKind::Xor(sa, sb), GTy::Bool);
                    let sr_ne = {
                        let one = self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 1 }));
                        self.emit_typed(InstKind::Xor(sr, one), GTy::Bool)
                    };
                    self.emit_typed(InstKind::And(diff_ab, sr_ne), GTy::Bool)
                } else {
                    self.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Ult, lhs: a, rhs: b },
                        GTy::Bool,
                    )
                }
            }
            _ => {
                if bits == 64 {
                    // overflow iff the high half is not the sign
                    // extension of the low half (signed), or nonzero
                    // (unsigned).
                    if signed {
                        let hi = self.emit_typed(InstKind::Smulh(a, b), gty.clone());
                        let sh = self.iconst(64, 63);
                        let expected = self.emit_typed(InstKind::AShr(result, sh), gty.clone());
                        self.emit_typed(
                            InstKind::Icmp { pred: IcmpPred::Ne, lhs: hi, rhs: expected },
                            GTy::Bool,
                        )
                    } else {
                        let hi = self.emit_typed(InstKind::Umulh(a, b), gty.clone());
                        let zero64 = self.iconst(64, 0);
                        self.emit_typed(
                            InstKind::Icmp { pred: IcmpPred::Ne, lhs: hi, rhs: zero64 },
                            GTy::Bool,
                        )
                    }
                } else {
                    // 128-bit: overflow iff a != 0 && (result / a) != b
                    // (with the signed MIN / -1 corner checked too).
                    let a_zero = eq(self, a, zero);
                    let q = self.emit_typed(
                        if signed { InstKind::Sdiv(result, a) } else { InstKind::Udiv(result, a) },
                        gty.clone(),
                    );
                    let ne = self.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Ne, lhs: q, rhs: b },
                        GTy::Bool,
                    );
                    if signed {
                        let m1 = self.iconst(bits, -1);
                        let a_neg1 = eq(self, a, m1);
                        let min = self.iconst(bits, i128::MIN as i128);
                        let b_min = eq(self, b, min);
                        let both = self.emit_typed(InstKind::And(a_neg1, b_min), GTy::Bool);
                        let either = self.emit_typed(InstKind::Or(ne, both), GTy::Bool);
                        let one = self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 1 }));
                        let not_zero = self.emit_typed(InstKind::Xor(a_zero, one), GTy::Bool);
                        self.emit_typed(InstKind::And(either, not_zero), GTy::Bool)
                    } else {
                        let one = self.push_value(GTy::Bool, Def::Const(GConst::Int { bits: 1, value: 1 }));
                        let not_zero = self.emit_typed(InstKind::Xor(a_zero, one), GTy::Bool);
                        self.emit_typed(InstKind::And(ne, not_zero), GTy::Bool)
                    }
                }
            }
        };
        Ok((result, overflow))
    }

    // -- assignment (rvalue into place) ------------------------------

    fn assign(&mut self, dest_place: &Place<'tcx>, rvalue: &Rvalue<'tcx>) -> TResult<()> {
        let dest = self.eval_place(dest_place)?;
        match rvalue {
            Rvalue::Use(op, _) => match op {
                Operand::Copy(src) | Operand::Move(src) => {
                    let srcp = self.eval_place(src)?;
                    self.copy_place(&dest, &srcp)
                }
                Operand::Constant(c) => {
                    let (v, _) = self.eval_const(c)?;
                    let v = self.retag(v, dest.gty.clone());
                    self.store_place(&dest, v)
                }
                Operand::RuntimeChecks(_) => {
                    let val = 0i128;
                    let v = self.push_value(
                        GTy::Bool,
                        Def::Const(GConst::Int { bits: 1, value: val }),
                    );
                    self.store_place(&dest, v)
                }
            },
            Rvalue::Ref(_, _, place) | Rvalue::Reborrow(_, _, place) => {
                self.assign_ref(&dest, place)
            }
            Rvalue::RawPtr(_, place) => self.assign_ref(&dest, place),
            Rvalue::Repeat(op, _len) => {
                let (v, _) = self.eval_operand(op)?;
                let layout = self.layout_of(dest.rty)?;
                let count = match &layout.fields {
                    rustc_abi::FieldsShape::Array { count, .. } => *count,
                    _ => return self.err(format!("Repeat into non-array `{}`", dest.rty)),
                };
                for i in 0..count {
                    let addr = self.gep(dest.addr, GepIndex::ConstIndex(i), match &dest.gty {
                        GTy::Array { elem, .. } => (**elem).clone(),
                        _ => dest.gty.clone(),
                    });
                    let p = Placed { addr, rty: dest.rty, gty: dest.gty.clone(), variant: None, meta: None };
                    let _ = p;
                    let vv = self.retag(v, self.cur_ty(v));
                    self.emit(
                        InstKind::Store { addr, val: vv, flags: MemFlags::plain() },
                        None,
                    );
                }
                Ok(())
            }
            Rvalue::Cast(kind, op, target_ty) => {
                let (v, src_ty) = self.eval_operand(op)?;
                let casted = self.cast(*kind, v, src_ty, *target_ty)?;
                self.store_place(&dest, casted)
            }
            Rvalue::BinaryOp(op, pair) => self.assign_binary(&dest, *op, &pair.0, &pair.1),
            Rvalue::UnaryOp(op, operand) => {
                let (v, ty) = self.eval_operand(operand)?;
                let gty = self.glcc_ty(ty)?;
                let result = match op {
                    UnOp::Not => {
                        if ty.is_bool() {
                            // `xor x, 1` on a byte Bool can be
                            // rewritten to `not x` downstream, which
                            // flips the padding bits too; compare
                            // against zero instead (canonical 0/1).
                            let zero = self.push_value(
                                GTy::Bool,
                                Def::Const(GConst::Int { bits: 1, value: 0 }),
                            );
                            self.emit_typed(
                                InstKind::Icmp { pred: IcmpPred::Eq, lhs: v, rhs: zero },
                                GTy::Bool,
                            )
                        } else {
                            self.emit_typed(InstKind::Not(v), gty)
                        }
                    }
                    UnOp::Neg => {
                        if matches!(ty.kind(), ty::Float(_)) {
                            self.emit_typed(InstKind::FNeg(v), gty)
                        } else {
                            self.emit_typed(InstKind::Neg(v), gty)
                        }
                    }
                    UnOp::PtrMetadata => {
                        // Metadata is field 1 of the fat-pointer pair.
                        self.emit_typed(
                            InstKind::ExtractValue { agg: v, index: 1 },
                            dest.gty.clone(),
                        )
                    }
                };
                self.store_place(&dest, result)
            }
            Rvalue::Discriminant(place) => {
                let p = self.eval_place(place)?;
                let d = self.load_discriminant(&p)?;
                let d = self.retag(d, dest.gty.clone());
                self.store_place(&dest, d)
            }
            Rvalue::Aggregate(kind, ops) => self.assign_aggregate(&dest, kind, ops),
            Rvalue::CopyForDeref(place) => {
                let srcp = self.eval_place(place)?;
                self.copy_place(&dest, &srcp)
            }
            Rvalue::ThreadLocalRef(def_id) => {
                let gid = declare_static(self.ctx, *def_id)
                    .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                if def_id.krate == LOCAL_CRATE {
                    fill_static_init(self.ctx, *def_id)
                        .map_err(|e| format!("{e}: in `{}`", self.typename()))?;
                }
                let addr = self.emit_typed(
                    InstKind::GlobalAddr { global: gid },
                    GTy::ptr(self.global_ty(gid)),
                );
                let v = self.retag(addr, dest.gty.clone());
                self.store_place(&dest, v)
            }
            Rvalue::WrapUnsafeBinder(op, _) => {
                let (v, _) = self.eval_operand(op)?;
                let v = self.retag(v, dest.gty.clone());
                self.store_place(&dest, v)
            }
        }
    }

    /// `&place` / `&raw place`: thin destinations take the address;
    /// fat destinations (unsized pointee) build {addr, metadata}.
    fn assign_ref(&mut self, dest: &Placed<'tcx>, place: &Place<'tcx>) -> TResult<()> {
        let p = self.eval_place(place)?;
        if let GTy::Struct { fields, .. } = &dest.gty {
            let meta_ty = fields.get(1).cloned().unwrap_or(GTy::Int { bits: 64 });
            let meta = match p.meta {
                Some(m) => m,
                None => match p.rty.kind() {
                    // Reference to a sized array place: metadata is
                    // its (static) length.
                    ty::Array(_, len) => {
                        let n = len
                            .try_to_target_usize(self.tcx())
                            .ok_or_else(|| unsupported("reference to array with non-const length"))?;
                        self.iconst(64, n as i128)
                    }
                    _ => {
                        return self.err(format!(
                            "reference to unsized place `{}` without known metadata",
                            p.rty
                        ))
                    }
                },
            };
            let tmp = self.emit_typed(
                InstKind::Alloca { pointee: dest.gty.clone(), count: 1 },
                GTy::ptr(dest.gty.clone()),
            );
            let tmp_p = Placed { addr: tmp, rty: dest.rty, gty: dest.gty.clone(), variant: None, meta: None };
            let data = self.retag(p.addr, GTy::ptr(GTy::Void));
            self.store_field(&tmp_p, 0, GTy::ptr(GTy::Void), data)?;
            let meta = self.retag(meta, meta_ty);
            self.store_field(&tmp_p, 1, self.cur_ty(meta), meta)?;
            let v = self.load_at(&tmp_p, &dest.gty.clone())?;
            self.store_place(dest, v)
        } else {
            let v = self.retag(p.addr, dest.gty.clone());
            self.store_place(dest, v)
        }
    }

    fn copy_place(&mut self, dest: &Placed<'tcx>, src: &Placed<'tcx>) -> TResult<()> {
        if dest.addr == src.addr || self.is_zst(dest.rty) {
            return Ok(());
        }
        let size = self.layout_of(dest.rty)?.size.bytes();
        if size == 0 {
            return Ok(());
        }
        if dest.gty.is_scalar() {
            let v = self.load_place(src)?;
            self.store_place(dest, v)
        } else {
            self.emit(
                InstKind::Memcpy { dst: dest.addr, src: src.addr, len: size },
                None,
            );
            Ok(())
        }
    }

    fn assign_binary(
        &mut self,
        dest: &Placed<'tcx>,
        op: BinOp,
        a_op: &Operand<'tcx>,
        b_op: &Operand<'tcx>,
    ) -> TResult<()> {
        match op {
            BinOp::AddWithOverflow | BinOp::SubWithOverflow | BinOp::MulWithOverflow => {
                let (a, aty) = self.eval_operand(a_op)?;
                let (b, _) = self.eval_operand(b_op)?;
                let (result, overflow) = self.overflow_op(op, a, b, aty)?;
                let rty = self.glcc_ty(aty)?;
                self.store_field(dest, 0, rty, result)?;
                self.store_field(dest, 1, GTy::Bool, overflow)
            }
            BinOp::Cmp => {
                // Result is the Ordering enum discriminant (-1/0/1).
                let (a, aty) = self.eval_operand(a_op)?;
                let (b, _) = self.eval_operand(b_op)?;
                let signed = int_signed(aty);
                let lt = self.emit_typed(
                    InstKind::Icmp { pred: if signed { IcmpPred::Slt } else { IcmpPred::Ult }, lhs: a, rhs: b },
                    GTy::Bool,
                );
                let gt = self.emit_typed(
                    InstKind::Icmp { pred: if signed { IcmpPred::Sgt } else { IcmpPred::Ugt }, lhs: a, rhs: b },
                    GTy::Bool,
                );
                let discr_ty = dest.rty.discriminant_ty(self.tcx());
                let bits = self.layout_of(discr_ty)?.size.bits().max(8) as u32;
                let neg = self.iconst(bits, -1);
                let zero = self.iconst(bits, 0);
                let one = self.iconst(bits, 1);
                let else_v = self.emit_typed(
                    InstKind::Select { cond: lt, then_val: neg, else_val: zero },
                    GTy::Int { bits },
                );
                let result = self.emit_typed(
                    InstKind::Select { cond: gt, then_val: one, else_val: else_v },
                    GTy::Int { bits },
                );
                // Ordering is a repr(C-like) discr enum: store into
                // the tag field if present, else the whole place.
                let layout = self.layout_of(dest.rty)?;
                match crate::ty::enum_tag(&layout) {
                    Some(crate::ty::TagInfo::Direct { synth, .. }) => {
                        self.store_field(dest, synth as u32, GTy::Int { bits }, result)
                    }
                    // Niche Ordering-like enums do not occur in
                    // practice (Ordering is a fieldless C enum).
                    _ => self.store_place(dest, result),
                }
            }
            BinOp::Offset => {
                let (a, aty) = self.eval_operand(a_op)?;
                let (b, _) = self.eval_operand(b_op)?;
                let v = self.binary_op(op, a, b, aty, &dest.gty)?;
                self.store_place(dest, v)
            }
            _ => {
                let (a, aty) = self.eval_operand(a_op)?;
                let (b, _) = self.eval_operand(b_op)?;
                let gty = if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge) {
                    GTy::Bool
                } else {
                    dest.gty.clone()
                };
                let v = self.binary_op(op, a, b, aty, &gty)?;
                self.store_place(dest, v)
            }
        }
    }

    fn assign_aggregate(
        &mut self,
        dest: &Placed<'tcx>,
        kind: &AggregateKind<'tcx>,
        ops: &rustc_index::IndexVec<rustc_abi::FieldIdx, Operand<'tcx>>,
    ) -> TResult<()> {
        match kind {
            AggregateKind::Array(_) => {
                let elem_gty = match &dest.gty {
                    GTy::Array { elem, .. } => (**elem).clone(),
                    _ => return self.err(format!("array aggregate into `{}`", dest.rty)),
                };
                for (i, op) in ops.iter().enumerate() {
                    let (v, _) = self.eval_operand(op)?;
                    let addr = self.gep(dest.addr, GepIndex::ConstIndex(i as u64), elem_gty.clone());
                    self.emit(
                        InstKind::Store { addr, val: v, flags: MemFlags::plain() },
                        None,
                    );
                }
                Ok(())
            }
            AggregateKind::Tuple => {
                let layout = self.layout_of(dest.rty)?;
                for (i, op) in ops.iter().enumerate() {
                    let (v, fty) = self.eval_operand(op)?;
                    if self.is_zst(fty) {
                        continue;
                    }
                    let fgty = self.glcc_ty(fty)?;
                    let _ = layout;
                    self.store_field(dest, i as u32, fgty, v)?;
                }
                Ok(())
            }
            AggregateKind::Adt(def_id, variant, args, _, active_field) => {
                let adt = match dest.rty.kind() {
                    ty::Adt(def, _) => *def,
                    _ => return self.err(format!("ADT aggregate into non-ADT `{}`", dest.rty)),
                };
                let _ = (def_id, args);
                if adt.is_union() {
                    let f = active_field.ok_or_else(|| unsupported("union aggregate without active field"))?;
                    // Union aggregates carry exactly one operand: the active field's value.
                    let (v, fty) = self.eval_operand(&ops[rustc_abi::FieldIdx::ZERO])?;
                    let fgty = self.glcc_ty(fty)?;
                    return self.store_field(dest, f.index() as u32, fgty, v);
                }
                let layout = self.layout_of(dest.rty)?;
                if matches!(layout.variants, Variants::Multiple { .. }) {
                    self.set_discriminant(dest, *variant)?;
                }
                let variant_def = adt.variant(*variant);
                for (i, op) in ops.iter().enumerate() {
                    let (v, _) = self.eval_operand(op)?;
                    let fty = variant_def.fields[rustc_abi::FieldIdx::from_usize(i)]
                        .ty(self.tcx(), *args)
                        .skip_norm_wip();
                    let fgty = self.glcc_ty(fty)?;
                    let synth = enum_field_index(&layout, dest.variant.or(Some(*variant)), i);
                    // For Multiple layouts dest.variant is None (no
                    // Downcast in an aggregate rvalue); pass the
                    // aggregate's own variant.
                    let synth = if matches!(layout.variants, Variants::Multiple { .. }) {
                        enum_field_index(&layout, Some(*variant), i)
                    } else {
                        synth
                    };
                    self.store_field(dest, synth as u32, fgty, v)?;
                }
                Ok(())
            }
            AggregateKind::RawPtr(_, _) => {
                // [ptr, metadata]: thin pointers take only the ptr.
                let (pv, _) = self.eval_operand(&ops[rustc_abi::FieldIdx::from_usize(0)])?;
                if matches!(dest.gty, GTy::Ptr { .. }) {
                    let pv = self.retag(pv, dest.gty.clone());
                    return self.store_place(dest, pv);
                }
                let (mv, _) = self.eval_operand(&ops[rustc_abi::FieldIdx::from_usize(1)])?;
                let pv = self.retag(pv, GTy::ptr(GTy::Void));
                self.store_field(dest, 0, GTy::ptr(GTy::Void), pv)?;
                let mty = self.cur_ty(mv);
                self.store_field(dest, 1, mty, mv)
            }
            AggregateKind::Closure(..) => {
                // Closure value = its captures in field order.
                for (i, op) in ops.iter().enumerate() {
                    let (v, fty) = self.eval_operand(op)?;
                    if self.is_zst(fty) {
                        continue;
                    }
                    let fgty = self.glcc_ty(fty)?;
                    self.store_field(dest, i as u32, fgty, v)?;
                }
                Ok(())
            }
            AggregateKind::Coroutine(..) => self.err("coroutine aggregate values are not lowered yet"),
            AggregateKind::CoroutineClosure(..) => {
                self.err("coroutine-closure aggregate values are not lowered yet")
            }
        }
    }

    // -- calls ---------------------------------------------------------

    /// Instance for a FnDef/Function-alloc constant operand, if any.
    fn operand_instance(&self, op: &Operand<'tcx>) -> Option<Instance<'tcx>> {
        let c = match op {
            Operand::Constant(c) => c,
            _ => return None,
        };
        let const_ty = self.mono_ty(c.const_.ty());
        if let ty::FnDef(def_id, args) = const_ty.kind() {
            if let Ok(Some(inst)) = Instance::try_resolve(
                self.tcx(),
                self.ctx.typing_env(),
                *def_id,
                rustc_type_ir::set_aliases_to_non_rigid(self.tcx(), args.skip_binder())
                    .skip_normalization(),
            ) {
                // try_resolve may return an intrinsic/virtual kind;
                // those are distinguished by the caller.
                return Some(inst);
            }
        }
        match &c.const_ {
            rustc_middle::mir::Const::Val(ConstValue::Scalar(Scalar::Ptr(ptr, _)), _) => {
                if let GlobalAlloc::Function { instance } = self.tcx().global_alloc(ptr.provenance.alloc_id()) {
                    Some(instance)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn eval_call_args(
        &mut self,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        abi: &FnAbi<'tcx, Ty<'tcx>>,
        callee: Option<Instance<'tcx>>,
    ) -> TResult<Vec<Value>> {
        // #[track_caller] callees carry an implicit &Location
        // argument in their FnAbi that MIR call operands omit;
        // fill it with null (our panic paths are unreachable).
        let track_caller = callee.map_or(false, |inst| {
            self.tcx()
                .codegen_fn_attrs(inst.def_id())
                .flags
                .contains(rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags::TRACK_CALLER)
        });
        if track_caller && abi.args.len() == args.len() + 1 {
            let mut out = Vec::new();
            for (i, abi_arg) in abi.args.iter().enumerate() {
                if matches!(abi_arg.mode, PassMode::Ignore) {
                    continue;
                }
                match args.get(i) {
                    Some(spanned) => {
                        let (v, _) = self.eval_operand(&spanned.node)?;
                        out.push(v);
                    }
                    None => {
                        let gty = self.glcc_ty(abi_arg.layout.ty)?;
                        out.push(self.zero_value(&gty));
                    }
                }
            }
            return Ok(out);
        }
        // Spread-tuple calls (rust-call shaped): MIR passes the
        // trailing arguments as one tuple operand; the FnAbi is
        // untupled. Expand the tuple place's fields into the
        // remaining abi slots.
        if abi.args.len() != args.len() {
            let (tuple_op, prefix) = args.split_last().ok_or_else(|| unsupported("rust-call with no args"))?;
            let mut out = Vec::new();
            for (i, abi_arg) in abi.args.iter().enumerate() {
                if matches!(abi_arg.mode, PassMode::Ignore) {
                    continue;
                }
                if i < prefix.len() {
                    // prefix arg: may itself be Ignore-skipped in
                    // abi.args indexing; mir prefix aligns by abi
                    // index for the non-spread part.
                    if let Some(spanned) = prefix.get(i) {
                        let (v, _) = self.eval_operand(&spanned.node)?;
                        out.push(v);
                        continue;
                    }
                }
                let field = i - prefix.len();
                let p = match &tuple_op.node {
                    Operand::Copy(place) | Operand::Move(place) => self.eval_place(place)?,
                    _ => {
                        return self.err(format!(
                            "spread tuple argument is not a place ({:?}); abi {} mir {} tys {:?}",
                            tuple_op.node, abi.args.len(), args.len(),
                            abi.args.iter().map(|a| a.layout.ty.to_string()).collect::<Vec<_>>()
                        ))
                    }
                };
                let fty = self.ctx.field_layout(&self.layout_of(p.rty)?, field)?.ty;
                if self.is_zst(fty) {
                    continue;
                }
                let fgty = self.glcc_ty(fty)?;
                let v = self.load_field(&p, field as u32, fgty);
                out.push(v);
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        for (i, abi_arg) in abi.args.iter().enumerate() {
            if matches!(abi_arg.mode, PassMode::Ignore) {
                continue;
            }
            let Some(spanned) = args.get(i) else {
                return self.err(format!(
                    "call arg count does not match fn abi (abi {}, mir {}, conv {:?}, abi tys {:?})",
                    abi.args.len(), args.len(), abi.conv,
                    abi.args.iter().map(|a| a.layout.ty.to_string()).collect::<Vec<_>>()
                ));
            };
            let (v, _) = self.eval_operand(&spanned.node)?;
            out.push(v);
        }
        Ok(out)
    }

    fn emit_call(
        &mut self,
        callee: Callee,
        args: Vec<Value>,
        ret_gty: &GTy,
        abi: &FnAbi<'tcx, Ty<'tcx>>,
    ) -> Option<Value> {
        let has_result = !matches!(abi.ret.mode, PassMode::Ignore) && !ret_gty.is_void();
        let rty = has_result.then(|| ret_gty.clone());
        match callee {
            Callee::Func(f) => {
                self.emit(InstKind::Call { callee: f, args: args.into_iter().collect() }, rty)
            }
            Callee::Extern(e) => self.emit(
                InstKind::CallExtern { target: e, args: args.into_iter().collect() },
                rty,
            ),
        }
    }

    fn extern_sig_memcpy(&self) -> Signature {
        Signature {
            params: vec![GTy::ptr(GTy::Void), GTy::ptr(GTy::Void), GTy::ptr(GTy::Void)],
            ret: GTy::ptr(GTy::Void),
            variadic: false,
            sret: false,
        }
    }

    fn call_extern_named(
        &mut self,
        name: &str,
        sig: Signature,
        args: Vec<Value>,
        ret: GTy,
    ) -> Option<Value> {
        let e = extern_by_name(self.ctx, name, sig);
        let rty = if ret.is_void() { None } else { Some(ret) };
        self.emit(InstKind::CallExtern { target: e, args: args.into_iter().collect() }, rty)
    }
}

fn int_signed(ty: Ty<'_>) -> bool {
    match ty.kind() {
        ty::Int(i) => matches!(i, ty::IntTy::I8 | ty::IntTy::I16 | ty::IntTy::I32 | ty::IntTy::I64 | ty::IntTy::I128),
        ty::Uint(_) => false,
        ty::Bool | ty::Char => false,
        _ => false,
    }
}

fn int_bits(ty: Ty<'_>) -> u32 {
    match ty.kind() {
        ty::Int(i) => i.bit_width().unwrap_or(64) as u32,
        ty::Uint(u) => u.bit_width().unwrap_or(64) as u32,
        ty::Bool => 1,
        ty::Char => 32,
        _ => 64,
    }
}

fn int_bits_of_value(fx: &Fx<'_, '_>, v: Value) -> u32 {
    match fx.cur_ty(v) {
        GTy::Int { bits } => bits,
        GTy::Bool => 1,
        GTy::Ptr { .. } => 64,
        other => other.size_bytes() as u32 * 8,
    }
}

fn cmp_pred(op: BinOp, signed: bool, _is_float: bool) -> IcmpPred {
    match (op, signed) {
        (BinOp::Eq, _) => IcmpPred::Eq,
        (BinOp::Ne, _) => IcmpPred::Ne,
        (BinOp::Lt, true) => IcmpPred::Slt,
        (BinOp::Lt, false) => IcmpPred::Ult,
        (BinOp::Le, true) => IcmpPred::Sle,
        (BinOp::Le, false) => IcmpPred::Ule,
        (BinOp::Gt, true) => IcmpPred::Sgt,
        (BinOp::Gt, false) => IcmpPred::Ugt,
        (BinOp::Ge, true) => IcmpPred::Sge,
        (BinOp::Ge, false) => IcmpPred::Uge,
        _ => unreachable!(),
    }
}

fn float_pred(p: IcmpPred) -> FcmpPred {
    match p {
        IcmpPred::Eq => FcmpPred::Eq,
        IcmpPred::Ne => FcmpPred::Ne,
        IcmpPred::Slt | IcmpPred::Ult => FcmpPred::Lt,
        IcmpPred::Sle | IcmpPred::Ule => FcmpPred::Le,
        IcmpPred::Sgt | IcmpPred::Ugt => FcmpPred::Gt,
        IcmpPred::Sge | IcmpPred::Uge => FcmpPred::Ge,
    }
}

// ---------------------------------------------------------------------
// Function translation

fn fx_name<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> String {
    tcx.symbol_name(instance).name.to_string()
}


// ---------------------------------------------------------------------
// Synthesized allocator + entry shims
//
// rustc_codegen_ssa normally produces these through
// ExtraBackendMethods; we bypass that machinery, so emit them here
// as hand-built glcc functions. The allocator bodies call libc
// directly instead of forwarding to the `__rdl_*` default-allocator
// instances the LLVM shim wrappers call.

struct ShimBuilder<'f> {
    func: &'f mut Function,
    cur: Block,
}

impl<'f> ShimBuilder<'f> {
    fn new(func: &'f mut Function) -> Self {
        let cur = func.entry;
        ShimBuilder { func, cur }
    }

    fn block(&mut self) -> Block {
        self.func.push_block(vec![])
    }

    fn switch(&mut self, b: Block) {
        self.cur = b;
    }

    fn emit(&mut self, kind: InstKind, result_ty: Option<GTy>) -> Option<Value> {
        let func = &mut *self.func;
        let result = result_ty.map(|ty| {
            func.values.push(ValueData {
                ty,
                def: Def::Inst(glcc_mir::Inst::from_usize(func.insts.len())),
            })
        });
        let inst = func.insts.push(InstData { block: self.cur, kind, result, loc: None });
        func.blocks[self.cur].insts.push(inst);
        result
    }

    fn emit_typed(&mut self, kind: InstKind, ty: GTy) -> Value {
        self.emit(kind, Some(ty)).unwrap()
    }

    fn iconst(&mut self, bits: u32, value: i128) -> Value {
        self.func.push_const(GConst::Int { bits, value })
    }

    fn ret(&mut self, val: Option<Value>) {
        self.func.blocks[self.cur].term = Some(Terminator::Return { val });
    }

    fn br(&mut self, dest: Block) {
        self.func.blocks[self.cur].term =
            Some(Terminator::Br { dest, args: [].into_iter().collect() });
    }

    fn cond_br(&mut self, cond: Value, then_b: Block, else_b: Block) {
        self.func.blocks[self.cur].term = Some(Terminator::CondBr {
            cond,
            then_block: then_b,
            else_block: else_b,
            then_args: [].into_iter().collect(),
            else_args: [].into_iter().collect(),
        });
    }

    fn unreachable(&mut self) {
        self.func.blocks[self.cur].term = Some(Terminator::Unreachable);
    }
}

const USIZE: u32 = 64;

fn usize_ty() -> GTy {
    GTy::Int { bits: USIZE }
}

fn ptr_ty() -> GTy {
    GTy::ptr(GTy::Void)
}

fn shim_sig(params: Vec<GTy>, ret: GTy) -> Signature {
    Signature { params, ret, variadic: false, sret: false }
}

fn make_shim_func<'tcx>(
    ctx: &mut Ctx<'tcx>,
    name: &str,
    sig: Signature,
    body: impl FnOnce(&mut Ctx<'tcx>, &mut ShimBuilder<'_>, &[Value]) -> TResult<()>,
) -> TResult<Func> {
    let (mut func, entry) = Function::new(name, sig.clone());
    let params: Vec<Value> = sig
        .params
        .iter()
        .enumerate()
        .map(|(index, ty)| {
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Param(entry, index as u32),
            })
        })
        .collect();
    func.blocks[entry].params = params.clone();
    {
        let mut b = ShimBuilder::new(&mut func);
        body(ctx, &mut b, &params)?;
    }
    Ok(ctx.module.push_func(func))
}

fn call_libc<'tcx>(
    b: &mut ShimBuilder<'_>,
    ctx: &mut Ctx<'tcx>,
    name: &str,
    sig: Signature,
    args: Vec<Value>,
) -> Option<Value> {
    let e = extern_by_name(ctx, name, sig.clone());
    let rty = if sig.ret.is_void() { None } else { Some(sig.ret) };
    b.emit(InstKind::CallExtern { target: e, args: args.into_iter().collect() }, rty)
}

/// `dangling = align as *mut u8` for zero-size allocations.
fn dangling(b: &mut ShimBuilder<'_>, align: Value) -> Value {
    b.emit_typed(InstKind::IntToPtr(align), ptr_ty())
}

/// Emit the allocator shim symbols (`__rust_alloc` & friends, with
/// rustc's internal mangling) backed directly by libc.
fn emit_allocator_shim<'tcx>(ctx: &mut Ctx<'tcx>) -> TResult<()> {
    use rustc_ast::expand::allocator::AllocatorKind;
    // Mirror rustc_codegen_ssa's allocator_kind_for_codegen: no
    // shim when every crate type is dynamic (a dylib dependency
    // already provides one).
    let all_dynamic = ctx
        .tcx
        .dependency_formats(())
        .iter()
        .all(|(_, list)| list.iter().any(|l| *l == rustc_middle::middle::dependency_format::Linkage::Dynamic));
    if all_dynamic {
        return Ok(());
    }
    let Some(kind) = ctx.tcx.allocator_kind(()) else {
        return Ok(());
    };
    if kind != AllocatorKind::Default {
        return Err(unsupported("custom #[global_allocator] shim generation"));
    }

    // __rust_alloc(size, align) -> *mut u8
    let alloc_fid = make_shim_func(
        ctx,
        &rustc_symbol_mangling::mangle_internal_symbol(ctx.tcx, "__rust_alloc"),
        shim_sig(vec![usize_ty(), usize_ty()], ptr_ty()),
        |ctx, b, p| {
            let (size, align) = (p[0], p[1]);
            let b_zero = b.block();
            let b_check = b.block();
            let b_malloc = b.block();
            let b_pmem = b.block();
            let zero = b.iconst(USIZE, 0);
            let is_zero = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: size, rhs: zero },
                GTy::Bool,
            );
            b.cond_br(is_zero, b_zero, b_check);
            b.switch(b_zero);
            let d = dangling(b, align);
            b.ret(Some(d));
            b.switch(b_check);
            let sixteen = b.iconst(USIZE, 16);
            let small = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ule, lhs: align, rhs: sixteen },
                GTy::Bool,
            );
            b.cond_br(small, b_malloc, b_pmem);
            b.switch(b_malloc);
            let r = call_libc(
                b,
                ctx,
                "malloc",
                shim_sig(vec![usize_ty()], ptr_ty()),
                vec![size],
            )
            .unwrap();
            b.ret(Some(r));
            b.switch(b_pmem);
            let out = b.emit_typed(
                InstKind::Alloca { pointee: ptr_ty(), count: 1 },
                GTy::ptr(ptr_ty()),
            );
            let rc = call_libc(
                b,
                ctx,
                "posix_memalign",
                shim_sig(vec![ptr_ty(), usize_ty(), usize_ty()], GTy::Int { bits: 32 }),
                vec![out, align, size],
            )
            .unwrap();
            let zero32 = b.iconst(32, 0);
            let ok = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: rc, rhs: zero32 },
                GTy::Bool,
            );
            let b_ok = b.block();
            let b_bad = b.block();
            b.cond_br(ok, b_ok, b_bad);
            b.switch(b_ok);
            let loaded = b.emit_typed(
                InstKind::Load { addr: out, flags: MemFlags::plain() },
                ptr_ty(),
            );
            b.ret(Some(loaded));
            b.switch(b_bad);
            let zero64 = b.iconst(USIZE, 0);
            let null = b.emit_typed(InstKind::Bitcast(zero64), ptr_ty());
            b.ret(Some(null));
            Ok(())
        },
    )?;

    // __rust_dealloc(ptr, size, align)
    make_shim_func(
        ctx,
        &rustc_symbol_mangling::mangle_internal_symbol(ctx.tcx, "__rust_dealloc"),
        shim_sig(vec![ptr_ty(), usize_ty(), usize_ty()], GTy::Void),
        |ctx, b, p| {
            let (ptr, size) = (p[0], p[1]);
            let b_free = b.block();
            let b_done = b.block();
            let zero = b.iconst(USIZE, 0);
            let nonzero = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ne, lhs: size, rhs: zero },
                GTy::Bool,
            );
            b.cond_br(nonzero, b_free, b_done);
            b.switch(b_free);
            call_libc(b, ctx, "free", shim_sig(vec![ptr_ty()], GTy::Void), vec![ptr]);
            b.br(b_done);
            b.switch(b_done);
            b.ret(None);
            Ok(())
        },
    )?;

    // __rust_realloc(ptr, size, align, new_size) -> *mut u8
    make_shim_func(
        ctx,
        &rustc_symbol_mangling::mangle_internal_symbol(ctx.tcx, "__rust_realloc"),
        shim_sig(vec![ptr_ty(), usize_ty(), usize_ty(), usize_ty()], ptr_ty()),
        |ctx, b, p| {
            let (ptr, size, align, new_size) = (p[0], p[1], p[2], p[3]);
            let b_zero = b.block();
            let b_check = b.block();
            let b_re = b.block();
            let b_pmem = b.block();
            let zero = b.iconst(USIZE, 0);
            let is_zero_new = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: new_size, rhs: zero },
                GTy::Bool,
            );
            b.cond_br(is_zero_new, b_zero, b_check);
            b.switch(b_zero);
            let nonzero_old = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ne, lhs: size, rhs: zero },
                GTy::Bool,
            );
            let b_free = b.block();
            let b_dangle = b.block();
            b.cond_br(nonzero_old, b_free, b_dangle);
            b.switch(b_free);
            call_libc(b, ctx, "free", shim_sig(vec![ptr_ty()], GTy::Void), vec![ptr]);
            b.br(b_dangle);
            b.switch(b_dangle);
            let d = dangling(b, align);
            b.ret(Some(d));
            b.switch(b_check);
            let sixteen = b.iconst(USIZE, 16);
            let small = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ule, lhs: align, rhs: sixteen },
                GTy::Bool,
            );
            b.cond_br(small, b_re, b_pmem);
            b.switch(b_re);
            let r = call_libc(
                b,
                ctx,
                "realloc",
                shim_sig(vec![ptr_ty(), usize_ty()], ptr_ty()),
                vec![ptr, new_size],
            )
            .unwrap();
            b.ret(Some(r));
            b.switch(b_pmem);
            // allocate new, copy min(size, new_size), free old
            let alloc_args = InstKind::Call {
                callee: alloc_fid,
                args: [new_size, align].into_iter().collect(),
            };
            let newp = b.emit_typed(alloc_args, ptr_ty());
            let zero64 = b.iconst(USIZE, 0);
            let nullv = b.emit_typed(InstKind::Bitcast(zero64), ptr_ty());
            let is_null = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: newp, rhs: nullv },
                GTy::Bool,
            );
            let b_copy = b.block();
            let b_done = b.block();
            b.cond_br(is_null, b_done, b_copy);
            b.switch(b_copy);
            let lt = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ult, lhs: size, rhs: new_size },
                GTy::Bool,
            );
            let n = b.emit_typed(
                InstKind::Select { cond: lt, then_val: size, else_val: new_size },
                usize_ty(),
            );
            call_libc(
                b,
                ctx,
                "memcpy",
                shim_sig(vec![ptr_ty(), ptr_ty(), usize_ty()], ptr_ty()),
                vec![newp, ptr, n],
            );
            let nonzero_old = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ne, lhs: size, rhs: zero },
                GTy::Bool,
            );
            let b_free2 = b.block();
            b.cond_br(nonzero_old, b_free2, b_done);
            b.switch(b_free2);
            call_libc(b, ctx, "free", shim_sig(vec![ptr_ty()], GTy::Void), vec![ptr]);
            b.br(b_done);
            b.switch(b_done);
            b.ret(Some(newp));
            Ok(())
        },
    )?;

    // __rust_alloc_zeroed(size, align) -> *mut u8
    make_shim_func(
        ctx,
        &rustc_symbol_mangling::mangle_internal_symbol(ctx.tcx, "__rust_alloc_zeroed"),
        shim_sig(vec![usize_ty(), usize_ty()], ptr_ty()),
        |ctx, b, p| {
            let (size, align) = (p[0], p[1]);
            let mem = b.emit_typed(
                InstKind::Call {
                    callee: alloc_fid,
                    args: [size, align].into_iter().collect(),
                },
                ptr_ty(),
            );
            let zero = b.iconst(USIZE, 0);
            let nonzero = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ne, lhs: size, rhs: zero },
                GTy::Bool,
            );
            let zero64 = b.iconst(USIZE, 0);
            let nullv = b.emit_typed(InstKind::Bitcast(zero64), ptr_ty());
            let not_null = b.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Ne, lhs: mem, rhs: nullv },
                GTy::Bool,
            );
            let do_cond = b.emit_typed(InstKind::And(nonzero, not_null), GTy::Bool);
            let b_do = b.block();
            let b_done = b.block();
            b.cond_br(do_cond, b_do, b_done);
            b.switch(b_do);
            let z32 = b.iconst(32, 0);
            call_libc(
                b,
                ctx,
                "memset",
                shim_sig(vec![ptr_ty(), GTy::Int { bits: 32 }, usize_ty()], ptr_ty()),
                vec![mem, z32, size],
            );
            b.br(b_done);
            b.switch(b_done);
            b.ret(Some(mem));
            Ok(())
        },
    )?;

    // Marker symbol the linker checks for the shim's presence.
    make_shim_func(
        ctx,
        &rustc_symbol_mangling::mangle_internal_symbol(ctx.tcx, rustc_ast::expand::allocator::NO_ALLOC_SHIM_IS_UNSTABLE),
        shim_sig(vec![], GTy::Void),
        |_ctx, b, _p| {
            b.ret(None);
            Ok(())
        },
    )?;
    Ok(())
}

/// Emit the C `main` entry wrapper calling `std::rt::lang_start`
/// (mirroring cg_cl's main_shim.rs).
fn emit_main_shim<'tcx>(ctx: &mut Ctx<'tcx>) -> TResult<()> {
    use rustc_attr_ir::lang_items::LangItem;
    use rustc_middle::ty::Instance;
    let Some((main_def_id, entry_ty)) = ctx.tcx.entry_fn(()) else {
        return Ok(());
    };
    let rustc_session::config::EntryFnType::Main { sigpipe } = entry_ty;
    let _ = sigpipe;

    let main_instance = Instance::mono(ctx.tcx, main_def_id);
    let callee = declare_instance(ctx, main_instance)?;

    // lang_start instance: lang item Start, generic over the main
    // return type.
    let main_ret_ty = ctx.tcx.fn_sig(main_def_id).skip_binder().output().skip_binder();
    let start_def_id = ctx.tcx.require_lang_item(LangItem::Start, rustc_span::DUMMY_SP);
    let start_instance = Instance::expect_resolve(
        ctx.tcx,
        ty::TypingEnv::fully_monomorphized(),
        start_def_id,
        ctx.tcx.mk_args(&[ty::GenericArg::from(main_ret_ty)]),
        rustc_span::DUMMY_SP,
    );
    let start_callee = declare_instance(ctx, start_instance)?;
    let start_abi = fn_abi(ctx, start_instance);

    let entry_name = ctx.tcx.sess.target.entry_name.to_string();
    make_shim_func(
        ctx,
        &entry_name,
        shim_sig(vec![GTy::Int { bits: 64 }, ptr_ty()], GTy::Int { bits: 32 }),
        |ctx, b, p| {
            let (argc, argv) = (p[0], p[1]);
            let main_val = match callee {
                Callee::Func(f) => b.emit_typed(InstKind::FuncAddr { func: f }, ptr_ty()),
                Callee::Extern(e) => b.emit_typed(InstKind::ExternAddr { target: e }, ptr_ty()),
            };
            let sigpipe_ty = start_abi
                .args
                .get(3)
                .map(|a| a.layout.ty)
                .unwrap_or(ctx.tcx.types.u8);
            let sigpipe_bits = ctx.layout_of(sigpipe_ty)?.size.bits() as u32;
            let sigpipe_val = b.iconst(sigpipe_bits.max(1), sigpipe as i128);
            let result = match start_callee {
                Callee::Func(f) => b.emit(
                    InstKind::Call {
                        callee: f,
                        args: [main_val, argc, argv, sigpipe_val].into_iter().collect(),
                    },
                    Some(GTy::Int { bits: 32 }),
                ),
                Callee::Extern(e) => b.emit(
                    InstKind::CallExtern {
                        target: e,
                        args: [main_val, argc, argv, sigpipe_val].into_iter().collect(),
                    },
                    Some(GTy::Int { bits: 32 }),
                ),
            }
            .unwrap();
            let _ = start_abi;
            b.ret(Some(result));
            Ok(())
        },
    )?;
    Ok(())
}

/// Monomorphize a body type with the instance's args. Types
/// containing their own binders (higher-ranked fn traits) cannot be
/// dummy-bound; those come from already-monomorphic shim bodies,
/// so identity is correct for them.
fn mono_ty_free<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>, ty: Ty<'tcx>) -> Ty<'tcx> {
    // bind_unchecked + try_instantiate: monomorphizing types that
    // contain their own binders (higher-ranked fn traits in
    // closures) must not panic on dummy-binder asserts.
    let eb = ty::EarlyBinder::bind_unchecked(ty);
    match instance.try_instantiate_mir_and_normalize_erasing_regions(
        tcx,
        ty::TypingEnv::post_analysis(tcx, instance.def_id()),
        eb,
    ) {
        Ok(v) => v,
        Err(e) => {
            if std::env::var_os("GLCC_DEBUG_MONO").is_some() {
                eprintln!("mono fallback for {ty:?}: {e:?} (instance {:?})", instance.def);
            }
            ty
        }
    }
}

fn translate_fn<'tcx>(ctx: &mut Ctx<'tcx>, instance: Instance<'tcx>) -> TResult<()> {
    ctx.cur_def.set(Some(instance.def_id()));
    let callee = declare_instance(ctx, instance)?;
    let fid = match callee {
        Callee::Func(f) => f,
        Callee::Extern(_) => return Ok(()), // imported: no body here
    };
    let abi = fn_abi(ctx, instance);
    let body: &'tcx rustc_middle::mir::Body<'tcx> = ctx.tcx.instance_mir(instance.def);
    let dump_filter = std::env::var_os("GLCC_DUMP_RUSTC_MIR").map(|v| v.to_string_lossy().into_owned());
    if dump_filter.as_ref().map_or(false, |needle| {
        needle.is_empty() || fx_name(ctx.tcx, instance).contains(needle.as_str())
    })
    {
        eprintln!("=== rustc MIR locals ===");
        for (i, d) in body.local_decls.iter_enumerated() {
            eprintln!("  _{}: {:?}", i.index(), d.ty);
        }
        for (bb, data) in body.basic_blocks.iter_enumerated() {
            for stmt in &data.statements {
                eprintln!("  bb{} {:?}", bb.index(), stmt.kind);
            }
            eprintln!("  bb{} term {:?}", bb.index(), data.terminator().kind);
        }
    }

    let func_entry = ctx.module.funcs[fid].entry;
    let entry_params: Vec<Value> = ctx.module.funcs[fid].blocks[func_entry].params.clone();

    // Pre-create one glcc block per rustc basic block.
    let mut blocks: Vec<Block> = Vec::with_capacity(body.basic_blocks.len());
    blocks.push(func_entry);
    for _ in 1..body.basic_blocks.len() {
        let b = ctx.module.funcs[fid].push_block(vec![]);
        blocks.push(b);
    }

    let local_tys: Vec<Ty<'tcx>> = body
        .local_decls
        .iter()
        .map(|d| mono_ty_free(ctx.tcx, instance, d.ty))
        .collect();

    let mut fx = Fx {
        ctx,
        fid,
        instance,
        abi,
        local_tys,
        slots: Vec::new(),
        blocks,
        cur: func_entry,
        cur_bb: BasicBlock::from_usize(0),
        body,
        panic_block: None,
        lpad_blocks: Default::default(),
        lpad_params: Default::default(),
        pending: Default::default(),
        abort_sink: None,
        has_eh: false,
    };

    // Entry block: allocate a slot per local, then home parameters.
    let mut slots: Vec<Option<Value>> = Vec::with_capacity(body.local_decls.len());
    for (i, decl) in body.local_decls.iter().enumerate() {
        let lty = fx.local_tys[i];
        if is_zst(fx.ctx, lty) {
            slots.push(None);
        } else {
            let gty = fx.glcc_ty(decl.ty)
                .map_err(|e| format!("{e}: in `{}`", fx.typename()))?;
            let v = fx.emit_typed(
                InstKind::Alloca { pointee: gty.clone(), count: 1 },
                GTy::ptr(gty),
            );
            slots.push(Some(v));
        }
    }
    fx.slots = slots;

    let spread = body.spread_arg;
    let mut param_idx = 0usize;
    let homed_args = if spread.is_some() { body.arg_count - 1 } else { body.arg_count };
    for arg_i in 0..homed_args {
        let local = Local::from_usize(arg_i + 1);
        let Some(abi_arg) = abi.args.get(arg_i) else {
            return fx.err("fn abi has fewer args than the MIR body");
        };
        if matches!(abi_arg.mode, PassMode::Ignore) {
            continue;
        }
        let Some(&pval) = entry_params.get(param_idx) else {
            return fx.err("glcc entry params do not cover fn abi args");
        };
        param_idx += 1;
        let ty = fx.local_ty(local);
        if fx.is_zst(ty) {
            continue;
        }
        let addr = fx.slots[local.index()].unwrap();
        fx.emit(
            InstKind::Store { addr, val: pval, flags: MemFlags::plain() },
            None,
        );
    }
    if let Some(spread_local) = spread {
        // Rust-call: remaining entry params are the spread tuple's
        // fields, in order (skipping Ignore abi args).
        let sty = fx.local_ty(spread_local);
        if !fx.is_zst(sty) {
            let p = Placed {
                addr: fx.slots[spread_local.index()].unwrap(),
                rty: sty,
                gty: fx.glcc_ty(sty)?,
                variant: None,
                meta: None,
            };
            let mut field = 0u32;
            for abi_arg in abi.args.iter().skip(homed_args) {
                if matches!(abi_arg.mode, PassMode::Ignore) {
                    continue;
                }
                let Some(&pval) = entry_params.get(param_idx) else {
                    return fx.err("glcc entry params do not cover rust-call spread args");
                };
                param_idx += 1;
                if fx.is_zst(abi_arg.layout.ty) {
                    field += 1;
                    continue;
                }
                let fgty = fx.glcc_ty(abi_arg.layout.ty)?;
                fx.store_field(&p, field, fgty, pval)?;
                field += 1;
            }
        }
    }

    // Bodies.
    for bb in body.basic_blocks.indices() {
        fx.cur = fx.blocks[bb.index()];
        fx.cur_bb = bb;
        if let Some(stores) = fx.pending.remove(&bb) {
            for (param, addr) in stores {
                fx.emit(
                    InstKind::Store { addr, val: param, flags: MemFlags::plain() },
                    None,
                );
            }
        }
        let data = &body.basic_blocks[bb];
        for stmt in &data.statements {
            match &stmt.kind {
                StatementKind::Assign(pair) => {
                    let (place, rvalue) = &**pair;
                    fx.assign(place, rvalue)?;
                }
                StatementKind::SetDiscriminant { place, variant_index } => {
                    let p = fx.eval_place(place)?;
                    fx.set_discriminant(&p, *variant_index)?;
                }
                StatementKind::Intrinsic(intrinsic) => {
                    use rustc_middle::mir::NonDivergingIntrinsic;
                    match &**intrinsic {
                        NonDivergingIntrinsic::Assume(_) => {}
                        NonDivergingIntrinsic::CopyNonOverlapping(c) => {
                            let (src, sty) = fx.eval_operand(&c.src)?;
                            let (dst, _) = fx.eval_operand(&c.dst)?;
                            let (count, _) = fx.eval_operand(&c.count)?;
                            let pointee = sty.builtin_deref(true).unwrap_or(sty);
                            let elem_size = fx.layout_of(pointee)?.size.bytes().max(1);
                            let bytes = if elem_size == 1 {
                                count
                            } else {
                                let cc = fx.iconst(64, elem_size as i128);
                                fx.emit_typed(InstKind::Mul(count, cc), GTy::Int { bits: 64 })
                            };
                            let d = fx.retag(dst, GTy::ptr(GTy::Void));
                            let sp = fx.retag(src, GTy::ptr(GTy::Void));
                            fx.call_extern_named(
                                "memcpy",
                                fx.extern_sig_memcpy(),
                                vec![d, sp, bytes],
                                GTy::ptr(GTy::Void),
                            );
                        }
                        other => {
                            return fx.err(format!("non-diverging intrinsic {other:?}"));
                        }
                    }
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::FakeRead(_)
                | StatementKind::PlaceMention(_)
                | StatementKind::AscribeUserType(..)
                | StatementKind::Coverage(_)
                | StatementKind::ConstEvalCounter
                | StatementKind::Nop
                | StatementKind::BackwardIncompatibleDropHint { .. } => {}
            }
        }
        translate_terminator(&mut fx, bb, data.terminator())?;
    }
    if fx.has_eh {
        let ext = extern_by_name(
            fx.ctx,
            "rust_eh_personality",
            Signature {
                params: vec![ptr_ty(), ptr_ty(), ptr_ty(), ptr_ty()],
                ret: GTy::Int { bits: 32 },
                variadic: false,
                sret: false,
            },
        );
        fx.ctx.module.funcs[fx.fid].personality = Some(ext);
    }
    Ok(())
}

fn set_term(fx: &mut Fx<'_, '_>, term: Terminator) {
    fx.ctx.module.funcs[fx.fid].blocks[fx.cur].term = Some(term);
}

fn br(fx: &mut Fx<'_, '_>, target: BasicBlock) -> TResult<()> {
    let (dest, args) = fx.edge_dest(target)?;
    set_term(fx, Terminator::Br { dest, args: args.into_iter().collect() });
    Ok(())
}

fn translate_terminator<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    bb: BasicBlock,
    term: &rustc_middle::mir::Terminator<'tcx>,
) -> TResult<()> {
    fx.cur_bb = bb;
    match &term.kind {
        TerminatorKind::Goto { target, .. } => br(fx, *target),
        TerminatorKind::SwitchInt { discr, targets } => {
            let (discr_val, discr_ty) = fx.eval_operand(discr)?;
            let bits = int_bits(discr_ty).max(1);
            let mut iter = targets.iter();
            let otherwise = targets.otherwise();
            while let Some((value, target)) = iter.next() {
                let raw = value;
                let constant = fx.iconst(bits, raw as i128);
                let cond = fx.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Eq, lhs: discr_val, rhs: constant },
                    GTy::Bool,
                );
                // Chain block for the remaining cases.
                let next = fx.ctx.module.funcs[fx.fid].push_block(vec![]);
                let (dest, dest_args) = fx.edge_dest(target)?;
                set_term(
                    fx,
                    Terminator::CondBr {
                        cond,
                        then_block: dest,
                        else_block: next,
                        then_args: dest_args.into_iter().collect(),
                        else_args: [].into_iter().collect(),
                    },
                );
                fx.cur = next;
            }
            br(fx, otherwise)
        }
        TerminatorKind::Return => {
            if matches!(fx.abi.ret.mode, PassMode::Ignore) {
                set_term(fx, Terminator::Return { val: None });
            } else {
                let ty = fx.local_ty(Local::from_usize(0));
                if fx.is_zst(ty) {
                    set_term(fx, Terminator::Return { val: None });
                } else {
                    let addr = fx.slots[0].unwrap();
                    let gty = fx.glcc_ty(ty)?;
                    let v = fx.emit_typed(
                        InstKind::Load { addr, flags: MemFlags::plain() },
                        gty,
                    );
                    set_term(fx, Terminator::Return { val: Some(v) });
                }
            }
            Ok(())
        }
        TerminatorKind::Unreachable => {
            set_term(fx, Terminator::Unreachable);
            Ok(())
        }
        TerminatorKind::Call { func, args, destination, target, unwind, .. } => {
            translate_call(fx, func, args, destination, *target, unwind)
        }
        TerminatorKind::TailCall { func, args, .. } => {
            // Tail call: result lands in _0, then return it.
            let dest = Place::from(Local::from_usize(0));
            translate_call_inner(fx, func, args, &dest, None, &UnwindAction::Unreachable, true)?;
            Ok(())
        }
        TerminatorKind::Drop { place, target, unwind, .. } => {
            let p = fx.eval_place(place)?;
            // Dropping a `dyn` place goes through its vtable
            // (slot 0): the resolved drop glue for a dyn type is
            // the dyn drop shim itself, whose body is exactly
            // this drop — calling it would recurse forever (and
            // with the fat pair mangled into a thin pointer).
            if matches!(p.rty.kind(), ty::Dynamic(..)) {
                fx.drop_place_inline(&p)?;
                br(fx, *target)?;
                return Ok(());
            }
            if fx.tcx().needs_drop_raw(ty::TypingEnv::fully_monomorphized().as_query_input(p.rty)) {
                // resolve_drop_glue expect_resolves (panics, and the
                // panic counts as a compile error even if caught);
                // use try_resolve and fall back to inline drops.
                let glue = {
                    let def_id = fx.tcx().require_lang_item(
                        rustc_attr_ir::lang_items::LangItem::DropGlue,
                        rustc_span::DUMMY_SP,
                    );
                    let args = fx.tcx().mk_args(&[ty::GenericArg::from(p.rty)]);
                    ty::Instance::try_resolve(fx.tcx(), fx.ctx.typing_env(), def_id, args)
                        .ok()
                        .flatten()
                };
                let Some(glue) = glue else {
                    // Closure-typed drops can fail resolution
                    // (escaping vars in the closure type): drop
                    // fields inline instead.
                    fx.drop_place_inline(&p)?;
                    br(fx, *target)?;
                    return Ok(());
                };
                let abi = fn_abi(fx.ctx, glue);
                let ret_gty = GTy::Void;
                let arg = fx.retag(p.addr, GTy::ptr(p.gty.clone()));
                let callee = declare_instance(fx.ctx, glue)
                    .map_err(|e| format!("{e}: in `{}`", fx.typename()))?;
                match unwind {
                    UnwindAction::Cleanup(_) | UnwindAction::Terminate(_) => {
                        let ub = fx.unwind_edge_block(unwind);
                        let ic = match callee {
                            Callee::Func(f) => InvokeCallee::Func(f),
                            Callee::Extern(e) => InvokeCallee::Extern(e),
                        };
                        fx.emit_invoke(ic, vec![arg], abi, &p, Some(*target), ub)?;
                        return Ok(());
                    }
                    _ => {
                        fx.emit_call(callee, vec![arg], &ret_gty, abi);
                    }
                }
            }
            br(fx, *target)
        }
        TerminatorKind::Assert { cond, expected, target, .. } => {
            let (v, _) = fx.eval_operand(cond)?;
            let panic = panic_block(fx);
            let (dest, dest_args) = fx.edge_dest(*target)?;
            let (then_b, else_b, then_args, else_args) = if *expected {
                (dest, panic, dest_args, Vec::new())
            } else {
                (panic, dest, Vec::new(), dest_args)
            };
            set_term(
                fx,
                Terminator::CondBr {
                    cond: v,
                    then_block: then_b,
                    else_block: else_b,
                    then_args: then_args.into_iter().collect(),
                    else_args: else_args.into_iter().collect(),
                },
            );
            Ok(())
        }
        TerminatorKind::FalseEdge { real_target, .. } => br(fx, *real_target),
        TerminatorKind::FalseUnwind { real_target, .. } => br(fx, *real_target),
        TerminatorKind::UnwindResume => {
            // The resume block may only be reached via a Terminate
            // unwind action (which targets our abort sink instead);
            // register its landing pad lazily so params exist.
            if !fx.lpad_params.contains_key(&bb) {
                let _ = fx.ensure_lpad(bb);
            }
            let (exn, sel) = fx.lpad_params[&bb];
            fx.has_eh = true;
            set_term(fx, Terminator::Resume { exn, sel });
            Ok(())
        }
        TerminatorKind::UnwindTerminate(_) => {
            // Panic during cleanup: terminate the process.
            let ext = extern_by_name(
                fx.ctx,
                "abort",
                Signature { params: vec![], ret: GTy::Void, variadic: false, sret: false },
            );
            fx.emit(
                InstKind::CallExtern { target: ext, args: [].into_iter().collect() },
                None,
            );
            set_term(fx, Terminator::Unreachable);
            Ok(())
        }
        TerminatorKind::Yield { .. } => fx.err("Yield (coroutines) is not lowered yet"),
        TerminatorKind::CoroutineDrop => fx.err("CoroutineDrop is not lowered yet"),
        TerminatorKind::InlineAsm { .. } => fx.err("inline asm is not lowered yet"),
    }
}

fn panic_block(fx: &mut Fx<'_, '_>) -> Block {
    if let Some(b) = fx.panic_block {
        return b;
    }
    let b = fx.ctx.module.funcs[fx.fid].push_block(vec![]);
    fx.ctx.module.funcs[fx.fid].blocks[b].term = Some(Terminator::Unreachable);
    fx.panic_block = Some(b);
    b
}

enum IntrinsicOutcome {
    /// Returns a value (to store into the call destination).
    Val(Value),
    /// Returns `()` — nothing to store.
    Unit,
    /// Does not return.
    Diverges,
}

fn translate_call<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    func: &Operand<'tcx>,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    destination: &Place<'tcx>,
    target: Option<BasicBlock>,
    unwind: &UnwindAction,
) -> TResult<()> {
    translate_call_inner(fx, func, args, destination, target, unwind, false)
}

fn translate_call_inner<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    func: &Operand<'tcx>,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    destination: &Place<'tcx>,
    target: Option<BasicBlock>,
    unwind: &UnwindAction,
    tail: bool,
) -> TResult<()> {
    let dest = fx.eval_place(destination)?;
    let func_ty = match func {
        Operand::Constant(c) => fx.mono_ty(c.const_.ty()),
        Operand::Copy(place) | Operand::Move(place) => fx.eval_place(place)?.rty,
        Operand::RuntimeChecks(_) => return fx.err("RuntimeChecks as call target"),
    };

    // Intrinsic / direct instance calls first.
    if let Some(instance) = fx.operand_instance(func) {
        match instance.def {
            InstanceKind::Intrinsic(def_id) | InstanceKind::LlvmIntrinsic(def_id) => {
                let name = fx.tcx().item_name(def_id).to_string();
                if name == "catch_unwind" {
                    return translate_catch_unwind(fx, args, &dest, target);
                }
                let outcome = handle_intrinsic_dest(fx, &name, args, Some(instance), Some(dest.rty))?;
                return finish_call_tail(fx, outcome, &dest, target, tail);
            }
            InstanceKind::Virtual(_, idx) => {
                // dyn dispatch: receiver is args[0] as a fat pair;
                // method ptr = vtable[idx]; self passes as thin
                // data pointer (mirroring cg_cl).
                let abi = fn_abi(fx.ctx, instance);
                let (recv, _) = fx.eval_operand(&args[0].node)?;
                let (data_ptr, vtable) = if matches!(fx.cur_ty(recv), GTy::Struct { .. }) {
                    let d = fx.emit_typed(
                        InstKind::ExtractValue { agg: recv, index: 0 },
                        GTy::ptr(GTy::Void),
                    );
                    let v = fx.emit_typed(
                        InstKind::ExtractValue { agg: recv, index: 1 },
                        GTy::ptr(GTy::Void),
                    );
                    (d, v)
                } else {
                    return fx.err(format!(
                        "virtual call receiver of type {} is not a fat pointer",
                        fx.cur_ty(recv).size_bytes()
                    ));
                };
                let vslot = fx.byte_add(vtable, (idx * 8) as i64);
                let method = fx.emit_typed(
                    InstKind::Load { addr: vslot, flags: MemFlags::plain() },
                    GTy::ptr(GTy::Void),
                );
                // Remaining args align with abi.args[1..] (rust-call
                // tupled operands are expanded by eval_call_args);
                // slot 0 (the fat receiver) is replaced by the thin
                // data pointer the vtable method expects.
                let mut arg_vals = fx.eval_call_args(args, abi, Some(instance))?;
                if matches!(abi.args.first().map(|a| &a.mode), Some(PassMode::Ignore)) {
                    arg_vals.insert(0, data_ptr);
                } else if !arg_vals.is_empty() {
                    arg_vals[0] = data_ptr;
                } else {
                    arg_vals.push(data_ptr);
                }
                if matches!(unwind, UnwindAction::Cleanup(_) | UnwindAction::Terminate(_)) {
                    let ub = fx.unwind_edge_block(unwind);
                    return fx.emit_invoke(
                        InvokeCallee::Indirect(method),
                        arg_vals,
                        abi,
                        &dest,
                        target,
                        ub,
                    );
                }
                let mut sig = glcc_sig(fx.ctx, abi)?;
                if !sig.params.is_empty() {
                    sig.params[0] = GTy::ptr(GTy::Void);
                }
                let ret_used = !matches!(abi.ret.mode, PassMode::Ignore) && !sig.ret.is_void();
                let result = fx.emit(
                    InstKind::CallIndirect {
                        callee: method,
                        args: arg_vals.into_iter().collect(),
                        sig,
                    },
                    ret_used.then(|| fx.glcc_ty(abi.ret.layout.ty)).transpose()?,
                );
                return finish_call_tail(
                    fx,
                    match result {
                        Some(v) => IntrinsicOutcome::Val(v),
                        None => IntrinsicOutcome::Unit,
                    },
                    &dest,
                    target,
                    tail,
                );
            }
            InstanceKind::Item(_)
            | InstanceKind::Shim(ty::ShimKind::DropGlue(..))
            | InstanceKind::Shim(ty::ShimKind::Clone(..))
            | InstanceKind::Shim(ty::ShimKind::FnPtr(..))
            | InstanceKind::Shim(ty::ShimKind::FnPtrAsPtr(..))
            | InstanceKind::Shim(ty::ShimKind::FnPtrFromPtr(..))
            | InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. })
            | InstanceKind::Shim(ty::ShimKind::ThreadLocal(_))
            | InstanceKind::Shim(ty::ShimKind::VTable(_)) => {
                let abi = fn_abi(fx.ctx, instance);
                // Overflow-check precondition helpers (core::num::*::precondition_check)
                // are rust-call shaped pure checks; like Assert
                // failures they are treated as unreachable-on-failure
                // and the call itself is a no-op here.
                if fx.tcx().symbol_name(instance).name.to_string().contains("precondition_check") {
                    for a in args {
                        let _ = fx.eval_operand(&a.node)?;
                    }
                    return finish_call(fx, IntrinsicOutcome::Unit, &dest, target);
                }
                let callee = declare_instance(fx.ctx, instance)
                    .map_err(|e| format!("{e}: in `{}`", fx.typename()))?;
                let arg_vals = fx.eval_call_args(args, abi, Some(instance))?;
                let ret_gty = if matches!(abi.ret.mode, PassMode::Ignore) {
                    GTy::Void
                } else {
                    fx.glcc_ty(abi.ret.layout.ty)?
                };
                if matches!(unwind, UnwindAction::Cleanup(_) | UnwindAction::Terminate(_)) {
                    let ub = fx.unwind_edge_block(unwind);
                    let ic = match callee {
                        Callee::Func(f) => InvokeCallee::Func(f),
                        Callee::Extern(e) => InvokeCallee::Extern(e),
                    };
                    fx.emit_invoke(ic, arg_vals, abi, &dest, target, ub)?;
                    return Ok(());
                }
                let result = fx.emit_call(callee, arg_vals, &ret_gty, abi);
                return finish_call_tail(
                    fx,
                    match result {
                        Some(v) => IntrinsicOutcome::Val(v),
                        None => IntrinsicOutcome::Unit,
                    },
                    &dest,
                    target,
                    tail,
                );
            }
            InstanceKind::Shim(_) => {
                return fx.err(format!("shim call instance {instance:?} is not lowered yet"));
            }
        }
    }

    match func_ty.kind() {
        ty::FnDef(_, _) => {
            // try_resolve failed above (e.g. coroutine shim): evaluate
            // as a constant function pointer instead.
            let (v, _) = fx.eval_operand(func)?;
            indirect_call(fx, v, func_ty, args, &dest, target, unwind, tail)
        }
        ty::FnPtr(..) => {
            let (v, _) = fx.eval_operand(func)?;
            indirect_call(fx, v, func_ty, args, &dest, target, unwind, tail)
        }
        ty::Closure(_, _) => fx.err("calling a closure value directly is not lowered yet (use the FnOnce::call_once shim instance)"),
        _ => fx.err(format!("call through a value of type `{func_ty}`")),
    }
}

fn indirect_call<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    callee_val: Value,
    func_ty: Ty<'tcx>,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    dest: &Placed<'tcx>,
    target: Option<BasicBlock>,
    unwind: &UnwindAction,
    tail: bool,
) -> TResult<()> {
    let abi = fn_abi_of_ty(fx.ctx, func_ty)?;
    let sig = glcc_sig(fx.ctx, abi)?;
    let arg_vals = fx.eval_call_args(args, abi, None)?;
    if matches!(unwind, UnwindAction::Cleanup(_) | UnwindAction::Terminate(_)) {
        let ub = fx.unwind_edge_block(unwind);
        fx.emit_invoke(InvokeCallee::Indirect(callee_val), arg_vals, abi, dest, target, ub)?;
        return Ok(());
    }
    let ret_gty = sig.ret.clone();
    let has_result = !matches!(abi.ret.mode, PassMode::Ignore) && !ret_gty.is_void();
    let result = fx.emit(
        InstKind::CallIndirect {
            callee: callee_val,
            args: arg_vals.into_iter().collect(),
            sig,
        },
        has_result.then_some(ret_gty),
    );
    finish_call_tail(
        fx,
        match result {
            Some(v) => IntrinsicOutcome::Val(v),
            None => IntrinsicOutcome::Unit,
        },
        dest,
        target,
        tail,
    )
}

fn finish_call<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    outcome: IntrinsicOutcome,
    dest: &Placed<'tcx>,
    target: Option<BasicBlock>,
) -> TResult<()> {
    finish_call_tail(fx, outcome, dest, target, false)
}

fn finish_call_tail<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    outcome: IntrinsicOutcome,
    dest: &Placed<'tcx>,
    target: Option<BasicBlock>,
    tail: bool,
) -> TResult<()> {
    if tail {
        // TailCall: result already stored to _0 by the caller path
        // below via Val outcome; return _0.
        if let IntrinsicOutcome::Val(v) = outcome {
            fx.store_place(dest, v)?;
        }
        let ty = fx.local_ty(Local::from_usize(0));
        if matches!(fx.abi.ret.mode, PassMode::Ignore) || fx.is_zst(ty) {
            set_term(fx, Terminator::Return { val: None });
        } else {
            let addr = fx.slots[0].unwrap();
            let gty = fx.glcc_ty(ty)?;
            let v = fx.emit_typed(InstKind::Load { addr, flags: MemFlags::plain() }, gty);
            set_term(fx, Terminator::Return { val: Some(v) });
        }
        return Ok(());
    }
    match target {
        None => {
            set_term(fx, Terminator::Unreachable);
        }
        Some(bb) => {
            match outcome {
                IntrinsicOutcome::Val(v) => {
                    fx.store_place(dest, v)?;
                }
                IntrinsicOutcome::Unit | IntrinsicOutcome::Diverges => {}
            }
            br(fx, bb)?;
        }
    }
    Ok(())
}


/// Integer constant of an operand (for simd lane indices), if it
/// folds to a plain `Const::Int` after evaluation.


fn simd_output_ty<'tcx>(fx: &Fx<'_, 'tcx>, instance: Instance<'tcx>) -> TResult<Ty<'tcx>> {
    let ty = instance.ty(fx.tcx(), ty::TypingEnv::fully_monomorphized());
    match ty.kind() {
        ty::FnPtr(sig, _) => Ok(sig.skip_binder().output()),
        ty::FnDef(def_id, _) => Ok(fx.mono_ty(
            fx.tcx().fn_sig(*def_id).skip_binder().output().skip_binder(),
        )),
        _ => fx.err(format!("simd intrinsic with non-fn type {ty}")),
    }
}

fn vector_lanes(fx: &Fx<'_, '_>, v: Value) -> u32 {
    match fx.cur_ty(v) {
        GTy::Vector { lanes, .. } => lanes,
        GTy::Struct { fields, .. } if fields.len() == 1 => match &fields[0] {
            GTy::Vector { lanes, .. } => *lanes,
            _ => 0,
        },
        GTy::Array { len, .. } => len as u32,
        _ => 0,
    }
}

/// Address of lane `idx` inside a vector-typed stack slot whose
/// glcc type is `vec_ty` (Vector / Array / single-field struct of
/// array): GEP chain matching the shape.
fn lane_addr(fx: &mut Fx<'_, '_>, base: Value, vec_ty: &GTy, idx: u64, elem_ty: GTy) -> Value {
    match vec_ty {
        GTy::Vector { elem, lanes } => {
            let arr = GTy::Array { elem: elem.clone(), len: *lanes as u64 };
            let base = fx.retag(base, GTy::ptr(arr));
            fx.gep(base, GepIndex::ConstIndex(idx), elem_ty)
        }
        GTy::Array { .. } => fx.gep(base, GepIndex::ConstIndex(idx), elem_ty),
        GTy::Struct { fields, .. } if fields.len() == 1 => {
            let inner = fx.gep(base, GepIndex::Field(0), fields[0].clone());
            fx.gep(inner, GepIndex::ConstIndex(idx), elem_ty)
        }
        _ => base,
    }
}

/// Lower the portable-SIMD intrinsic family (`simd_*`) onto glcc
/// vector instructions. Returns Ok(None) for names we do not map.
fn handle_simd_intrinsic<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    name: &str,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    instance: Option<Instance<'tcx>>,
    dest_ty: Option<Ty<'tcx>>,
) -> TResult<Option<IntrinsicOutcome>> {
    let arg = |fx: &mut Fx<'_, 'tcx>, i: usize| -> TResult<(Value, Ty<'tcx>)> {
        fx.eval_operand(&args[i].node)
    };
    let out_ty = match dest_ty {
        Some(t) => Some(t),
        None => instance.map(|i| simd_output_ty(fx, i)).transpose()?,
    };
    // Single-field aggregate wrappers (e.g. __m128i) around vectors:
    // operate on the inner vector, rewrap the result.
    let unwrap1 = |fx: &mut Fx<'_, 'tcx>, v: Value| -> (Value, GTy) {
        match fx.cur_ty(v) {
            GTy::Struct { fields, .. } if fields.len() == 1 => {
                let inner_ty = fields[0].clone();
                let inner = fx.emit_typed(
                    InstKind::ExtractValue { agg: v, index: 0 },
                    inner_ty.clone(),
                );
                // Struct-of-array wrappers (e.g. __m128i as
                // [i8; 16]) operate as vectors.
                if let GTy::Array { elem, len } = &inner_ty {
                    if elem.size_bytes() * len == 16 {
                        let vty = GTy::Vector { elem: elem.clone(), lanes: *len as u32 };
                        let inner = fx.retag(inner, vty.clone());
                        return (inner, vty);
                    }
                }
                (inner, inner_ty)
            }
            other => (v, other),
        }
    };
    let rewrap1 = |fx: &mut Fx<'_, 'tcx>, inner: Value, out: &GTy| -> Value {
        match out {
            GTy::Struct { fields, .. } if fields.len() == 1 => {
                let want = &fields[0];
                let inner = if fx.cur_ty(inner) != *want {
                    fx.retag(inner, want.clone())
                } else {
                    inner
                };
                let undef = fx.push_value(out.clone(), Def::Const(GConst::Undef));
                fx.emit_typed(
                    InstKind::InsertValue { agg: undef, elem: inner, index: 0 },
                    out.clone(),
                )
            }
            _ => inner,
        }
    };
    let inner_out_ty = |out: &GTy| -> GTy {
        match out {
            GTy::Struct { fields, .. } if fields.len() == 1 => fields[0].clone(),
            other => other.clone(),
        }
    };
    let out_gty = match &out_ty {
        Some(t) => fx.glcc_ty(*t)?,
        None => GTy::Void,
    };
    let binop = |fx: &mut Fx<'_, 'tcx>, kind: &str, i: usize, j: usize| -> TResult<Value> {
        let (a_raw, aty) = arg(fx, i)?;
        let (b_raw, _) = arg(fx, j)?;
        let _ = aty;
        let (a, _) = unwrap1(fx, a_raw);
        let (b, _) = unwrap1(fx, b_raw);
        let inst = match kind {
            "add" => InstKind::Add(a, b),
            "sub" => InstKind::Sub(a, b),
            "mul" => InstKind::Mul(a, b),
            "div" => InstKind::Sdiv(a, b),
            "div_unsigned" => InstKind::Udiv(a, b),
            "rem" => InstKind::Srem(a, b),
            "rem_unsigned" => InstKind::Urem(a, b),
            "and" => InstKind::And(a, b),
            "or" => InstKind::Or(a, b),
            "xor" => InstKind::Xor(a, b),
            "shl" => InstKind::Shl(a, b),
            "shr" => InstKind::AShr(a, b),
            "lshr" => InstKind::LShr(a, b),
            "fadd" => InstKind::FAdd(a, b),
            "fsub" => InstKind::FSub(a, b),
            "fmul" => InstKind::FMul(a, b),
            "fdiv" => InstKind::FDiv(a, b),
            _ => unreachable!(),
        };
        let inner_out = inner_out_ty(&out_gty);
        let r = fx.emit_typed(inst, inner_out);
        Ok(rewrap1(fx, r, &out_gty))
    };
    let outcome = match name {
        "simd_splat" => {
            let (v, _) = arg(fx, 0)?;
            if matches!(out_gty, GTy::Vector { .. }) {
                IntrinsicOutcome::Val(fx.emit_typed(InstKind::Splat(v), out_gty.clone()))
            } else {
                // Non-128-bit simd types (e.g. Simd<i8, 10>): fill
                // lanes through memory (struct-of-array or array).
                let lanes = match &out_ty {
                    Some(t) => {
                        let l = fx.layout_of(*t)?;
                        let elem_size = fx.cur_ty(v).size_bytes().max(1);
                        l.size.bytes() / elem_size
                    }
                    None => 0,
                };
                if lanes == 0 {
                    return fx.err("simd_splat on non-vector type");
                }
                let tmp = fx.emit_typed(
                    InstKind::Alloca { pointee: out_gty.clone(), count: 1 },
                    GTy::ptr(out_gty.clone()),
                );
                let elem_ty = fx.cur_ty(v);
                for i in 0..lanes {
                    let addr = lane_addr(fx, tmp, &out_gty, i, elem_ty.clone());
                    fx.emit(
                        InstKind::Store { addr, val: v, flags: MemFlags::plain() },
                        None,
                    );
                }
                let r = fx.emit_typed(
                    InstKind::Load { addr: tmp, flags: MemFlags::plain() },
                    out_gty.clone(),
                );
                IntrinsicOutcome::Val(r)
            }
        }
        "simd_extract" => {
            let (v, _) = arg(fx, 0)?;
            let idx = fx.const_int_of_operand(&args[1].node)
                .ok_or_else(|| unsupported("simd_extract with non-const index"))? as u64;
            if matches!(fx.cur_ty(v), GTy::Vector { .. }) {
                IntrinsicOutcome::Val(fx.emit_typed(
                    InstKind::ExtractLane { vec: v, lane: idx as u8 },
                    out_gty.clone(),
                ))
            } else {
                let tmp = fx.emit_typed(
                    InstKind::Alloca { pointee: fx.cur_ty(v), count: 1 },
                    GTy::ptr(fx.cur_ty(v)),
                );
                fx.emit(
                    InstKind::Store { addr: tmp, val: v, flags: MemFlags::plain() },
                    None,
                );
                let addr = lane_addr(fx, tmp, &fx.cur_ty(v), idx, out_gty.clone());
                IntrinsicOutcome::Val(fx.emit_typed(
                    InstKind::Load { addr, flags: MemFlags::plain() },
                    out_gty.clone(),
                ))
            }
        }
        "simd_insert" => {
            let (v, vty) = arg(fx, 0)?;
            let idx = fx.const_int_of_operand(&args[1].node)
                .ok_or_else(|| unsupported("simd_insert with non-const index"))? as u64;
            let (val, _) = arg(fx, 2)?;
            let _ = vty;
            // No InsertLane inst: go through memory.
            let tmp = fx.emit_typed(
                InstKind::Alloca { pointee: out_gty.clone(), count: 1 },
                GTy::ptr(out_gty.clone()),
            );
            fx.emit(
                InstKind::Store { addr: tmp, val: v, flags: MemFlags::plain() },
                None,
            );
            let elem_ty = fx.cur_ty(val);
            let addr = lane_addr(fx, tmp, &out_gty, idx, elem_ty);
            fx.emit(
                InstKind::Store { addr, val, flags: MemFlags::plain() },
                None,
            );
            let r = fx.emit_typed(
                InstKind::Load { addr: tmp, flags: MemFlags::plain() },
                out_gty.clone(),
            );
            IntrinsicOutcome::Val(r)
        }
        "simd_shuffle" => {
            let (a, _) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let mut lanes: Vec<u8> = Vec::new();
            for op in &args[2..] {
                let idx = fx.const_int_of_operand(&op.node)
                    .ok_or_else(|| unsupported("simd_shuffle with non-const index"))?;
                lanes.push(idx as u8);
            }
            IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::ShuffleVector { lhs: a, rhs: b, lanes: lanes.into_iter().collect() },
                out_gty.clone(),
            ))
        }
        "simd_add" => IntrinsicOutcome::Val(binop(fx, "add", 0, 1)?),
        "simd_sub" => IntrinsicOutcome::Val(binop(fx, "sub", 0, 1)?),
        "simd_mul" => IntrinsicOutcome::Val(binop(fx, "mul", 0, 1)?),
        "simd_div" => IntrinsicOutcome::Val(binop(fx, "div", 0, 1)?),
        "simd_div_unsigned" => IntrinsicOutcome::Val(binop(fx, "div_unsigned", 0, 1)?),
        "simd_rem" => IntrinsicOutcome::Val(binop(fx, "rem", 0, 1)?),
        "simd_rem_unsigned" => IntrinsicOutcome::Val(binop(fx, "rem_unsigned", 0, 1)?),
        "simd_and" => IntrinsicOutcome::Val(binop(fx, "and", 0, 1)?),
        "simd_or" => IntrinsicOutcome::Val(binop(fx, "or", 0, 1)?),
        "simd_xor" => IntrinsicOutcome::Val(binop(fx, "xor", 0, 1)?),
        "simd_shl" => IntrinsicOutcome::Val(binop(fx, "shl", 0, 1)?),
        "simd_shr" => IntrinsicOutcome::Val(binop(fx, "shr", 0, 1)?),
        "simd_lshr" => IntrinsicOutcome::Val(binop(fx, "lshr", 0, 1)?),
        "simd_fadd" => IntrinsicOutcome::Val(binop(fx, "fadd", 0, 1)?),
        "simd_fsub" => IntrinsicOutcome::Val(binop(fx, "fsub", 0, 1)?),
        "simd_fmul" => IntrinsicOutcome::Val(binop(fx, "fmul", 0, 1)?),
        "simd_fdiv" => IntrinsicOutcome::Val(binop(fx, "fdiv", 0, 1)?),
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge"
        | "simd_ult" | "simd_ule" | "simd_ugt" | "simd_uge" => {
            let (a_raw, aty) = arg(fx, 0)?;
            let (b_raw, _) = arg(fx, 1)?;
            let (a, _) = unwrap1(fx, a_raw);
            let (b, _) = unwrap1(fx, b_raw);
            let elem_is_float = matches!(fx.cur_ty(a), GTy::Vector { elem, .. } if matches!(*elem, GTy::Float(_)));
            // Lane signedness from the first arg's layout scalar.
            let elem_signed = !name.contains("_u");
            let pred = match name {
                "simd_eq" => IcmpPred::Eq,
                "simd_ne" => IcmpPred::Ne,
                "simd_lt" | "simd_ult" => {
                    if elem_signed { IcmpPred::Slt } else { IcmpPred::Ult }
                }
                "simd_le" | "simd_ule" => {
                    if elem_signed { IcmpPred::Sle } else { IcmpPred::Ule }
                }
                "simd_gt" | "simd_ugt" => {
                    if elem_signed { IcmpPred::Sgt } else { IcmpPred::Ugt }
                }
                _ => {
                    if elem_signed { IcmpPred::Sge } else { IcmpPred::Uge }
                }
            };
            let is_float = elem_is_float;
            let inst = if is_float {
                InstKind::Fcmp { pred: float_pred(pred), lhs: a, rhs: b }
            } else {
                InstKind::Icmp { pred, lhs: a, rhs: b }
            };
            let inner_out = inner_out_ty(&out_gty);
            let r = fx.emit_typed(inst, inner_out);
            IntrinsicOutcome::Val(rewrap1(fx, r, &out_gty))
        }
        "simd_neg" => {
            let (v_raw, _) = arg(fx, 0)?;
            let (v, ity) = unwrap1(fx, v_raw);
            let r = fx.emit_typed(InstKind::Neg(v), ity);
            IntrinsicOutcome::Val(rewrap1(fx, r, &out_gty))
        }
        "simd_fneg" => {
            let (v_raw, _) = arg(fx, 0)?;
            let (v, ity) = unwrap1(fx, v_raw);
            let r = fx.emit_typed(InstKind::FNeg(v), ity);
            IntrinsicOutcome::Val(rewrap1(fx, r, &out_gty))
        }
        "simd_not" => {
            let (v_raw, _) = arg(fx, 0)?;
            let (v, ity) = unwrap1(fx, v_raw);
            let r = fx.emit_typed(InstKind::Not(v), ity);
            IntrinsicOutcome::Val(rewrap1(fx, r, &out_gty))
        }
        "simd_fabs" => {
            let (v_raw, _) = arg(fx, 0)?;
            let (v, ity) = unwrap1(fx, v_raw);
            let neg = fx.emit_typed(InstKind::FNeg(v), ity.clone());
            let zero_v = fx.push_value(ity.clone(), Def::Const(GConst::Zero));
            let mask = fx.emit_typed(
                InstKind::Fcmp { pred: FcmpPred::Lt, lhs: v, rhs: zero_v },
                ity.clone(),
            );
            let r = fx.emit_typed(
                InstKind::Select { cond: mask, then_val: neg, else_val: v },
                ity,
            );
            IntrinsicOutcome::Val(rewrap1(fx, r, &out_gty))
        }
        "simd_movemask" | "simd_bitmask" => {
            // Bit i is the sign bit of lane i.
            let (v, _) = arg(fx, 0)?;
            let lanes = vector_lanes(fx, v);
            let elem_ty = match fx.cur_ty(v) {
                GTy::Vector { elem, .. } => (*elem).clone(),
                _ => GTy::Int { bits: 32 },
            };
            let elem_bits = elem_ty.size_bytes() as u32 * 8;
            let mut acc = fx.iconst(32, 0);
            for i in 0..lanes {
                let lane = fx.emit_typed(
                    InstKind::ExtractLane { vec: v, lane: i as u8 },
                    elem_ty.clone(),
                );
                let wide = fx.emit_typed(InstKind::Sext(lane), GTy::Int { bits: 32 });
                let sh = fx.iconst(32, (elem_bits - 1) as i128);
                let sign = fx.emit_typed(InstKind::AShr(wide, sh), GTy::Int { bits: 32 });
                let one = fx.iconst(32, 1);
                let bit = fx.emit_typed(InstKind::And(sign, one), GTy::Int { bits: 32 });
                let shifted = if i == 0 {
                    bit
                } else {
                    let c = fx.iconst(32, i as i128);
                    fx.emit_typed(InstKind::Shl(bit, c), GTy::Int { bits: 32 })
                };
                acc = fx.emit_typed(InstKind::Or(acc, shifted), GTy::Int { bits: 32 });
            }
            IntrinsicOutcome::Val(acc)
        }
        "simd_reduce_add" | "simd_reduce_mul" | "simd_reduce_and" | "simd_reduce_or"
        | "simd_reduce_xor" | "simd_reduce_min" | "simd_reduce_max" => {
            let (v, _) = arg(fx, 0)?;
            let lanes = vector_lanes(fx, v);
            if lanes == 0 {
                return fx.err(format!("{name} on non-vector"));
            }
            let elem_ty = out_gty.clone();
            let mut acc = fx.emit_typed(
                InstKind::ExtractLane { vec: v, lane: 0 },
                elem_ty.clone(),
            );
            for i in 1..lanes {
                let lane = fx.emit_typed(
                    InstKind::ExtractLane { vec: v, lane: i as u8 },
                    elem_ty.clone(),
                );
                let inst = match name {
                    "simd_reduce_add" => InstKind::Add(acc, lane),
                    "simd_reduce_mul" => InstKind::Mul(acc, lane),
                    "simd_reduce_and" => InstKind::And(acc, lane),
                    "simd_reduce_or" => InstKind::Or(acc, lane),
                    "simd_reduce_xor" => InstKind::Xor(acc, lane),
                    "simd_reduce_min" => InstKind::Min { a: acc, b: lane },
                    _ => InstKind::Max { a: acc, b: lane },
                };
                acc = fx.emit_typed(inst, elem_ty.clone());
            }
            IntrinsicOutcome::Val(acc)
        }
        "simd_cvt_int_to_float" | "simd_cvt_float_to_int" | "simd_cvt_float_to_float"
        | "simd_cvt_int_to_int" | "simd_cvt_float_to_int_unsigned" | "simd_cvt_int_unsigned_to_float" => {
            let (v, vty) = arg(fx, 0)?;
            let _ = vty;
            let inst = match name {
                "simd_cvt_int_to_float" => InstKind::SItoF(v),
                "simd_cvt_int_unsigned_to_float" => InstKind::UItoF(v),
                "simd_cvt_float_to_int" => InstKind::SFtoI(v),
                "simd_cvt_float_to_int_unsigned" => InstKind::UFtoI(v),
                "simd_cvt_float_to_float" => InstKind::Fpext(v),
                _ => InstKind::Bitcast(v),
            };
            IntrinsicOutcome::Val(fx.emit_typed(inst, out_gty.clone()))
        }
        "simd_cast" => {
            let (v, _) = arg(fx, 0)?;
            IntrinsicOutcome::Val(fx.retag(v, out_gty.clone()))
        }
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

/// `core::intrinsics::catch_unwind(data, f) -> u8`: invoke
/// `f(data)`; 0 on normal return, 1 if it unwound (caught).
/// Matches cg_cl's lowering via a catch-all landing pad.
fn translate_catch_unwind<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    dest: &Placed<'tcx>,
    target: Option<BasicBlock>,
) -> TResult<()> {
    let cont_bb = target.ok_or_else(|| unsupported("catch_unwind with diverging target"))?;
    let cont_glcc = fx.blocks[cont_bb.index()];
    let (data_ptr, _) = fx.eval_operand(&args[0].node)?;
    let (f_ptr, _) = fx.eval_operand(&args[1].node)?;

    // Normal continuation: store 0, branch to target.
    let func = &mut fx.ctx.module.funcs[fx.fid];
    let normal = func.push_block(vec![]);
    let catch_body = func.push_block(vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }]);
    let catch_lpad = func.push_block(vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }]);
    func.blocks[catch_lpad].lpad = Some([LpadClause::CatchAll].into_iter().collect());

    let dest_addr = dest.addr;
    let (dest_gty, dest_rty) = (dest.gty.clone(), dest.rty);
    let _ = dest_rty;
    {
        let func = &mut fx.ctx.module.funcs[fx.fid];
        let lparams = func.blocks[catch_lpad].params.clone();
        func.blocks[catch_lpad].term = Some(Terminator::Br {
            dest: catch_body,
            args: lparams.into_iter().collect(),
        });
        // catch body: dest = 1; br cont
        // (params appended below via insts referencing block params)
        let one = func.push_const(GConst::Int { bits: 8, value: 1 });
        let inst = func.insts.push(InstData {
            block: catch_body,
            kind: InstKind::Store {
                addr: dest_addr,
                val: one,
                flags: MemFlags::plain(),
            },
            result: None,
            loc: None,
        });
        func.blocks[catch_body].insts.push(inst);
        let (dest2, args2) = {
            // cont edge args: catch_body params are (exn, sel); the
            // continuation edge from catch_body carries none (cont
            // is a normal block without params).
            (cont_glcc, Vec::new())
        };
        func.blocks[catch_body].term = Some(Terminator::Br {
            dest: dest2,
            args: args2.into_iter().collect(),
        });
    }
    // normal block: dest = 0; br cont
    {
        let func = &mut fx.ctx.module.funcs[fx.fid];
        let zero = func.push_const(GConst::Int { bits: 8, value: 0 });
        let inst = func.insts.push(InstData {
            block: normal,
            kind: InstKind::Store { addr: dest_addr, val: zero, flags: MemFlags::plain() },
            result: None,
            loc: None,
        });
        func.blocks[normal].insts.push(inst);
        func.blocks[normal].term = Some(Terminator::Br {
            dest: cont_glcc,
            args: [].into_iter().collect(),
        });
        let _ = dest_gty;
    }
    fx.has_eh = true;
    let sig = Signature {
        params: vec![GTy::ptr(GTy::Void)],
        ret: GTy::Void,
        variadic: false,
        sret: false,
    };
    fx.ctx.module.funcs[fx.fid].blocks[fx.cur].term = Some(Terminator::Invoke {
        callee: InvokeCallee::Indirect(f_ptr),
        args: [data_ptr].into_iter().collect(),
        sig,
        normal,
        normal_args: [].into_iter().collect(),
        unwind: catch_lpad,
    });
    Ok(())
}

fn handle_intrinsic<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    name: &str,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    instance: Option<Instance<'tcx>>,
) -> TResult<IntrinsicOutcome> {
    handle_intrinsic_dest(fx, name, args, instance, None)
}

fn handle_intrinsic_dest<'tcx>(
    fx: &mut Fx<'_, 'tcx>,
    name: &str,
    args: &[rustc_span::Spanned<Operand<'tcx>>],
    instance: Option<Instance<'tcx>>,
    dest_ty: Option<Ty<'tcx>>,
) -> TResult<IntrinsicOutcome> {
    if name.starts_with("simd_") {
        if let Some(outcome) = handle_simd_intrinsic(fx, name, args, instance, dest_ty)? {
            return Ok(outcome);
        }
    }
    let arg = |fx: &mut Fx<'_, 'tcx>, i: usize| -> TResult<(Value, Ty<'tcx>)> {
        fx.eval_operand(&args[i].node)
    };
    match name {
        "abort" => {
            let sig = Signature {
                params: vec![],
                ret: GTy::Void,
                variadic: false,
                sret: false,
            };
            fx.call_extern_named("abort", sig, vec![], GTy::Void);
            Ok(IntrinsicOutcome::Diverges)
        }
        "unreachable" => Ok(IntrinsicOutcome::Diverges),
        "size_of_val" => {
            let (_, ty) = arg(fx, 0)?;
            let pointee = ty.builtin_deref(true).unwrap_or(ty);
            let size = fx.layout_of(pointee)?.size.bytes();
            Ok(IntrinsicOutcome::Val(fx.iconst(64, size as i128)))
        }
        "min_align_of_val" | "align_of_val" => {
            let (_, ty) = arg(fx, 0)?;
            let pointee = ty.builtin_deref(true).unwrap_or(ty);
            let align = fx.layout_of(pointee)?.align.abi.bytes();
            Ok(IntrinsicOutcome::Val(fx.iconst(64, align as i128)))
        }
        "copy_nonoverlapping" | "copy" => {
            let (src_ty_v, src_ty) = arg(fx, 0)?;
            let (dst, _) = arg(fx, 1)?;
            let (count, _) = arg(fx, 2)?;
            let pointee = src_ty.builtin_deref(true).unwrap_or(src_ty);
            let elem_size = fx.layout_of(pointee)?.size.bytes();
            let bytes = if elem_size == 1 {
                count
            } else {
                let c = fx.iconst(64, elem_size as i128);
                fx.emit_typed(InstKind::Mul(count, c), GTy::Int { bits: 64 })
            };
            let sig = fx.extern_sig_memcpy();
            let d = fx.retag(dst, GTy::ptr(GTy::Void));
            let sp = fx.retag(src_ty_v, GTy::ptr(GTy::Void));
            fx.call_extern_named("memcpy", sig, vec![d, sp, bytes], GTy::ptr(GTy::Void));
            Ok(IntrinsicOutcome::Unit)
        }
        "write_bytes" | "memset" => {
            let (dst, _) = arg(fx, 0)?;
            let (val, _) = arg(fx, 1)?;
            let (count, _) = arg(fx, 2)?;
            let sig = Signature {
                params: vec![GTy::ptr(GTy::Void), GTy::Int { bits: 32 }, GTy::ptr(GTy::Void)],
                ret: GTy::ptr(GTy::Void),
                variadic: false,
                sret: false,
            };
            let d = fx.retag(dst, GTy::ptr(GTy::Void));
            fx.call_extern_named("memset", sig, vec![d, val, count], GTy::ptr(GTy::Void));
            Ok(IntrinsicOutcome::Unit)
        }
        // Pure well-formedness assertions inserted by MIR opts.
        "assert_inhabited" | "assert_mutation" => {
            if !args.is_empty() {
                let _ = arg(fx, 0)?;
            }
            Ok(IntrinsicOutcome::Unit)
        }
        "prefetch_read_data" | "prefetch_write_data" | "prefetch_read" | "prefetch_write" => {
            Ok(IntrinsicOutcome::Unit)
        }
        "cold_path" => Ok(IntrinsicOutcome::Unit),
        "unchecked_funnel_shl" | "unchecked_funnel_shr" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let (shift, _) = arg(fx, 2)?;
            let gty = fx.glcc_ty(aty)?;
            let bits = match &gty {
                GTy::Int { bits } => *bits,
                _ => return fx.err(format!("{name} on non-integer")),
            };
            let shift_bits = match fx.cur_ty(shift) {
                GTy::Int { bits } => bits,
                _ => 32,
            };
            let sh = fx.trunc_to(shift, shift_bits, bits);
            let bits_c = fx.iconst(bits, bits as i128);
            let other = fx.emit_typed(InstKind::Sub(bits_c, sh), gty.clone());
            let is_full = {
                let c = fx.iconst(bits, bits as i128);
                fx.emit_typed(
                    InstKind::Icmp { pred: IcmpPred::Eq, lhs: sh, rhs: c },
                    GTy::Bool,
                )
            };
            let (main, full) = if name == "unchecked_funnel_shl" {
                let hi = fx.emit_typed(InstKind::Shl(a, sh), gty.clone());
                let lo = fx.emit_typed(InstKind::LShr(b, other), gty.clone());
                (fx.emit_typed(InstKind::Or(hi, lo), gty.clone()), b)
            } else {
                let hi = fx.emit_typed(InstKind::AShr(a, sh), gty.clone());
                let lo = fx.emit_typed(InstKind::Shl(b, other), gty.clone());
                (fx.emit_typed(InstKind::Or(hi, lo), gty.clone()), a)
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::Select { cond: is_full, then_val: full, else_val: main },
                gty,
            )))
        }
        "rotate_left" | "rotate_right" => {
            let (v, vty) = arg(fx, 0)?;
            let (n, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(vty)?;
            let bits = match &gty {
                GTy::Int { bits } => *bits,
                _ => return fx.err(format!("{name} on non-integer")),
            };
            // n %= bits (unsigned remainder on the widened count)
            let n_wide = {
                let z = fx.emit_typed(InstKind::Zext(n), GTy::Int { bits: 64 });
                let c = fx.iconst(64, bits as i128);
                fx.emit_typed(InstKind::Urem(z, c), GTy::Int { bits: 64 })
            };
            let n_t = fx.trunc_to(n_wide, 64, bits);
            let bits_c = fx.iconst(bits, bits as i128);
            let other = fx.emit_typed(InstKind::Sub(bits_c, n_t), gty.clone());
            let (shifted1, shifted2) = if name == "rotate_left" {
                (
                    fx.emit_typed(InstKind::Shl(v, n_t), gty.clone()),
                    fx.emit_typed(InstKind::LShr(v, other), gty.clone()),
                )
            } else {
                (
                    fx.emit_typed(InstKind::LShr(v, n_t), gty.clone()),
                    fx.emit_typed(InstKind::Shl(v, other), gty.clone()),
                )
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::Or(shifted1, shifted2),
                gty,
            )))
        }
        "arith_offset" => {
            let (ptr, pty) = arg(fx, 0)?;
            let (off, _) = arg(fx, 1)?;
            let pointee = pty.builtin_deref(true).unwrap_or(pty);
            let elem_size = fx.layout_of(pointee)?.size.bytes().max(1) as i128;
            let off64 = fx.emit_typed(InstKind::Sext(off), GTy::Int { bits: 64 });
            let bytes = if elem_size == 1 {
                off64
            } else {
                let c = fx.iconst(64, elem_size);
                fx.emit_typed(InstKind::Mul(off64, c), GTy::Int { bits: 64 })
            };
            let base = fx.emit_typed(InstKind::PtrToInt(ptr), GTy::Int { bits: 64 });
            let sum = fx.emit_typed(InstKind::Add(base, bytes), GTy::Int { bits: 64 });
            Ok(IntrinsicOutcome::Val(
                fx.emit_typed(InstKind::IntToPtr(sum), fx.glcc_ty(pty)?),
            ))
        }
        "typed_swap_nonoverlapping" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let pointee = aty.builtin_deref(true).unwrap_or(aty);
            let gty = fx.glcc_ty(pointee)?;
            let va = fx.emit_typed(
                InstKind::Load { addr: a, flags: MemFlags::plain() },
                gty.clone(),
            );
            let vb = fx.emit_typed(
                InstKind::Load { addr: b, flags: MemFlags::plain() },
                gty.clone(),
            );
            fx.emit(InstKind::Store { addr: a, val: vb, flags: MemFlags::plain() }, None);
            fx.emit(InstKind::Store { addr: b, val: va, flags: MemFlags::plain() }, None);
            Ok(IntrinsicOutcome::Unit)
        }
        "atomic_load" => {
            let (dst, dty) = arg(fx, 0)?;
            let pointee = dty.builtin_deref(true).unwrap_or(dty);
            let r = fx.emit_typed(InstKind::AtomicLoad { addr: dst }, fx.glcc_ty(pointee)?);
            Ok(IntrinsicOutcome::Val(r))
        }
        "atomic_store" => {
            let (dst, _) = arg(fx, 0)?;
            let (val, _) = arg(fx, 1)?;
            fx.emit(InstKind::AtomicStore { addr: dst, val }, None);
            Ok(IntrinsicOutcome::Unit)
        }
        "atomic_add" | "atomic_sub" | "atomic_and" | "atomic_or" | "atomic_xor"
        | "atomic_nand" | "atomic_xchg" | "atomic_xadd" | "atomic_xsub" | "atomic_max"
        | "atomic_min" | "atomic_umax" | "atomic_umin" => {
            let (dst, dty) = arg(fx, 0)?;
            let (val, _) = arg(fx, 1)?;
            let pointee = dty.builtin_deref(true).unwrap_or(dty);
            let out_gty = fx.glcc_ty(pointee)?;
            let op = match name {
                "atomic_add" | "atomic_xadd" => glcc_mir::AtomicRmwOp::Add,
                "atomic_sub" | "atomic_xsub" => glcc_mir::AtomicRmwOp::Sub,
                "atomic_and" => glcc_mir::AtomicRmwOp::And,
                "atomic_or" => glcc_mir::AtomicRmwOp::Or,
                "atomic_xor" => glcc_mir::AtomicRmwOp::Xor,
                "atomic_nand" => glcc_mir::AtomicRmwOp::Nand,
                "atomic_xchg" => glcc_mir::AtomicRmwOp::Xchg,
                "atomic_max" => glcc_mir::AtomicRmwOp::Smax,
                "atomic_min" => glcc_mir::AtomicRmwOp::Smin,
                "atomic_umax" => glcc_mir::AtomicRmwOp::Umax,
                _ => glcc_mir::AtomicRmwOp::Umin,
            };
            let r = fx.emit_typed(InstKind::AtomicRmw { op, addr: dst, val }, out_gty.clone());
            Ok(IntrinsicOutcome::Val(r))
        }
        "atomic_cas" | "atomic_cxchg" => {
            let (dst, _) = arg(fx, 0)?;
            let (expected, ety) = arg(fx, 1)?;
            let (new_val, _) = arg(fx, 2)?;
            let prev = fx.emit_typed(
                InstKind::AtomicCas { addr: dst, expected, replacement: new_val },
                fx.glcc_ty(ety)?,
            );
            // core::intrinsics::atomic_cas returns (bool, T): success
            // is prev == expected.
            let success = fx.emit_typed(
                InstKind::Icmp { pred: IcmpPred::Eq, lhs: prev, rhs: expected },
                GTy::Bool,
            );
            let out_gty = match instance {
                Some(inst) => fx.glcc_ty(simd_output_ty(fx, inst)?)?,
                None => return fx.err("atomic_cas without instance"),
            };
            // Materialize the (bool, T) pair.
            let tmp = fx.emit_typed(
                InstKind::Alloca { pointee: out_gty.clone(), count: 1 },
                GTy::ptr(out_gty.clone()),
            );
            let tmp_p = Placed { addr: tmp, rty: ety, gty: out_gty.clone(), variant: None, meta: None };
            if name == "atomic_cxchg" {
                // (T, bool) order for cxchg, (bool, T) for cas.
                fx.store_field(&tmp_p, 0, fx.cur_ty(prev), prev)?;
                fx.store_field(&tmp_p, 1, GTy::Bool, success)?;
            } else {
                fx.store_field(&tmp_p, 0, GTy::Bool, success)?;
                fx.store_field(&tmp_p, 1, fx.cur_ty(prev), prev)?;
            }
            let pair = fx.load_at(&tmp_p, &out_gty)?;
            Ok(IntrinsicOutcome::Val(pair))
        }
        "fence" | "atomic_fence" => {
            fx.emit(InstKind::AtomicFence, None);
            Ok(IntrinsicOutcome::Unit)
        }
        "abort_immediate" => {
            let sig = Signature {
                params: vec![],
                ret: GTy::Void,
                variadic: false,
                sret: false,
            };
            fx.call_extern_named("abort", sig, vec![], GTy::Void);
            Ok(IntrinsicOutcome::Diverges)
        }
        "fabs" => {
            let (v, vty) = arg(fx, 0)?;
            let gty = fx.glcc_ty(vty)?;
            let neg = fx.emit_typed(InstKind::FNeg(v), gty.clone());
            let zero = fx.push_value(gty.clone(), Def::Const(GConst::Zero));
            let mask = fx.emit_typed(
                InstKind::Fcmp { pred: FcmpPred::Lt, lhs: v, rhs: zero },
                GTy::Bool,
            );
            Ok(IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::Select { cond: mask, then_val: neg, else_val: v },
                gty,
            )))
        }
        "sqrt" | "ceil" | "floor" => {
            let (v, vty) = arg(fx, 0)?;
            let gty = fx.glcc_ty(vty)?;
            let inst = match name {
                "sqrt" => InstKind::Sqrt(v),
                "ceil" => InstKind::Ceil(v),
                _ => InstKind::Floor(v),
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(inst, gty)))
        }
        "compare_bytes" => {
            let (a, _) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let (len, _) = arg(fx, 2)?;
            let da = fx.retag(a, GTy::ptr(GTy::Void));
            let db = fx.retag(b, GTy::ptr(GTy::Void));
            let r = fx.call_extern_named(
                "memcmp",
                Signature {
                    params: vec![ptr_ty(), ptr_ty(), usize_ty()],
                    ret: GTy::Int { bits: 32 },
                    variadic: false,
                    sret: false,
                },
                vec![da, db, len],
                GTy::Int { bits: 32 },
            )
            .unwrap();
            Ok(IntrinsicOutcome::Val(r))
        }
        "disjoint_bitor" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(aty)?;
            Ok(IntrinsicOutcome::Val(fx.emit_typed(InstKind::Or(a, b), gty)))
        }
        "is_val_statically_known" => {
            // True iff the operand is a compile-time constant; our
            // conservative answer keeps runtime checks in place.
            let known = matches!(args[0].node, Operand::Constant(_));
            Ok(IntrinsicOutcome::Val(fx.push_value(
                GTy::Bool,
                Def::Const(GConst::Int { bits: 1, value: known as i128 }),
            )))
        }
        "unlikely" | "black_box" => {
            let (v, _) = arg(fx, 0)?;
            Ok(IntrinsicOutcome::Val(v))
        }
        "ptr_offset_from_unsigned" | "ptr_offset_from" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let pointee = aty.builtin_deref(true).unwrap_or(aty);
            let elem_size = fx.layout_of(pointee)?.size.bytes().max(1);
            let ai = fx.emit_typed(InstKind::PtrToInt(a), GTy::Int { bits: 64 });
            let bi = fx.emit_typed(InstKind::PtrToInt(b), GTy::Int { bits: 64 });
            let diff = fx.emit_typed(InstKind::Sub(ai, bi), GTy::Int { bits: 64 });
            if elem_size == 1 {
                Ok(IntrinsicOutcome::Val(diff))
            } else {
                let c = fx.iconst(64, elem_size as i128);
                let div = if name == "ptr_offset_from_unsigned" {
                    InstKind::Udiv(diff, c)
                } else {
                    InstKind::Sdiv(diff, c)
                };
                Ok(IntrinsicOutcome::Val(fx.emit_typed(div, GTy::Int { bits: 64 })))
            }
        }
        "ctpop" | "cttz" | "ctlz" | "bswap" | "cttz_nonzero" | "ctlz_nonzero" => {
            let (v, ty) = arg(fx, 0)?;
            let gty = fx.glcc_ty(ty)?;
            let kind = match name {
                "ctpop" => InstKind::Popcnt(v),
                "cttz" | "cttz_nonzero" => InstKind::Ctz(v),
                "ctlz" | "ctlz_nonzero" => InstKind::Clz(v),
                _ => InstKind::Bswap(v),
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(kind, gty)))
        }
        "integer_max" | "integer_min" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(aty)?;
            let pred = if name == "integer_max" {
                if int_signed(aty) { IcmpPred::Slt } else { IcmpPred::Ult }
            } else if int_signed(aty) {
                IcmpPred::Sgt
            } else {
                IcmpPred::Ugt
            };
            let cond = fx.emit_typed(
                InstKind::Icmp { pred, lhs: a, rhs: b },
                GTy::Bool,
            );
            // max: a<b ? b : a ; min: a>b ? b : a
            Ok(IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::Select { cond, then_val: b, else_val: a },
                gty,
            )))
        }
        "float_min" | "float_max" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(aty)?;
            let inst = if name == "float_max" {
                InstKind::Max { a, b }
            } else {
                InstKind::Min { a, b }
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(inst, gty)))
        }
        "saturating_add" | "saturating_sub" | "saturating_mul" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(aty)?;
            let op = match name {
                "saturating_add" => BinOp::AddWithOverflow,
                "saturating_sub" => BinOp::SubWithOverflow,
                _ => BinOp::MulWithOverflow,
            };
            let (result, ovf) = fx.overflow_op(op, a, b, aty)?;
            let bits = int_bits(aty);
            let sat_val: Value = if int_signed(aty) {
                // overflow direction follows the true sign: for
                // add/sub from a's sign, for mul from a^b sign.
                let neg_source = if name == "saturating_mul" {
                    let zero = fx.iconst(bits, 0);
                    let sa = fx.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Slt, lhs: a, rhs: zero },
                        GTy::Bool,
                    );
                    let sb = fx.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Slt, lhs: b, rhs: zero },
                        GTy::Bool,
                    );
                    fx.emit_typed(InstKind::Xor(sa, sb), GTy::Bool)
                } else {
                    let zero = fx.iconst(bits, 0);
                    fx.emit_typed(
                        InstKind::Icmp { pred: IcmpPred::Slt, lhs: a, rhs: zero },
                        GTy::Bool,
                    )
                };
                let minv = fx.iconst(bits, i128::MIN >> (128 - bits));
                let maxv = fx.iconst(bits, i128::MAX >> (128 - bits));
                let sat = fx.emit_typed(
                    InstKind::Select { cond: neg_source, then_val: minv, else_val: maxv },
                    gty.clone(),
                );
                sat
            } else if name == "saturating_sub" {
                fx.iconst(bits, 0)
            } else {
                fx.iconst(bits, -1)
            };
            Ok(IntrinsicOutcome::Val(fx.emit_typed(
                InstKind::Select { cond: ovf, then_val: sat_val, else_val: result },
                gty,
            )))
        }
        // Wrapping arithmetic intrinsics: plain ops (overflow is UB
        // at the source level for non-unchecked variants checked by
        // precondition_check calls we elide).
        "unchecked_add" | "unchecked_sub" | "unchecked_mul" => {
            let (a, aty) = arg(fx, 0)?;
            let (b, _) = arg(fx, 1)?;
            let gty = fx.glcc_ty(aty)?;
            let op = match name {
                "unchecked_add" => BinOp::Add,
                "unchecked_sub" => BinOp::Sub,
                _ => BinOp::Mul,
            };
            Ok(IntrinsicOutcome::Val(fx.binary_op(op, a, b, aty, &gty)?))
        }
        _ if name.starts_with("llvm.memcpy") => {
            // Same shape as copy_nonoverlapping.
            handle_intrinsic(fx, "copy_nonoverlapping", args, None)
        }
        _ if name.starts_with("llvm.memset") => handle_intrinsic(fx, "write_bytes", args, None),
        _ if name.starts_with("llvm.prefetch") => Ok(IntrinsicOutcome::Unit),
        _ => fx.err(format!("intrinsic `{name}`")),
    }
}

// Keep `LayoutScalar` referenced for documentation value in casts.
#[allow(dead_code)]
fn _layout_scalar_kind(s: LayoutScalar) -> u32 {
    match s {
        LayoutScalar::Initialized { .. } => 0,
        LayoutScalar::Union { .. } => 1,
    }
}

// BorrowKind/RawPtrKind are matched by wildcard patterns above; keep
// the imports used for future variants.
#[allow(dead_code)]
fn _kinds(_: BorrowKind, _: RawPtrKind) {}
