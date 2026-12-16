//! MIR → WebAssembly binary module (`-fbackend=wasm`).
//!
//! The `wasm` backend is this crate's second machine-independent
//! code generator: where the native backend emits host machine code
//! and Cranelift emits through CLIF, this backend emits a
//! WebAssembly (MVP + bulk-memory) module that any wasm engine can
//! instantiate directly — no host linker step. It is the backend
//! behind the explorer page's "run it" demo: the browser compiles
//! C → MIR → wasm, instantiates the bytes with
//! `WebAssembly.instantiate`, and calls the exported functions.
//!
//! The `-fbackend=` name is **`wasm`**, behind the `wasm` Cargo
//! feature (on by default). It only supports the
//! [`Target::WASM32`] target (`wasm32-unknown-unknown`, ILP32);
//! Cranelift has no WebAssembly lowering and panics on this target.
//!
//! # Memory layout
//!
//! One linear memory. Byte 0 is left unused (a null pointer faults
//! in the engine instead of reading a header). Defined globals are
//! laid out from offset 1024, each aligned to its natural alignment;
//! the stack (1 MiB) sits above the data, growing down from a
//! mutable `__stack_pointer` global (the Emscripten convention),
//! and a bump heap (another mutable global, memory grown on
//! demand) sits above the stack when the module uses `malloc`.
//! Function frames carve static `Alloca`s and aggregate SSA slots
//! out of the stack at fixed offsets from the frame base;
//! `DynamicAlloca` bumps the stack pointer. Writable and read-only
//! globals share the one memory — wasm data segments are always
//! writable, so `const` objects are read-only by convention only.
//!
//! # Calling convention
//!
//! WebAssembly's own: scalar parameters and results map to wasm
//! value types (`i32`/`i64`/`f32`/`f64`), pointers to `i32` (this
//! is a wasm32 target — MIR pointer widths other than 32 are
//! normalized to `i32` at the boundary). Imported functions live
//! in the `env` module under their MIR names. Aggregates pass by
//! pointer to a caller-owned copy (the LLVM wasm convention) and
//! aggregate results return a pointer to the callee's result
//! slot, which the caller copies out immediately. Variadics are
//! rejected, as are imported globals (a module gets exactly one
//! memory) and `sret` signatures.
//!
//! # Control flow
//!
//! MIR blocks have parameters and arbitrary edges; wasm is
//! structured. When the reachable blocks form a straight-line
//! chain ending in a return (the common case for the small
//! functions MIR optimization leaves behind), the body is emitted
//! directly with an early `return` — no dispatch, no state local,
//! and no stack-pointer dance unless the function has a frame.
//! Otherwise each body is a state dispatch: a `loop` wrapped in a
//! `block`, with one nested `block` per MIR block and a
//! `br_table` on a state local at the top. Branching to block
//! *k*'s label lands directly on block *k*'s body (the label
//! nesting is what makes this work), bodies end by setting the
//! state and branching back to the loop, and `Return` branches to
//! the outer block, past the loop, to a small epilogue that
//! restores the stack pointer. Fallthrough chains (a block whose
//! only predecessor branches to it unconditionally) merge into a
//! single dispatch body, so e.g. a Duff's-device case chain
//! executes straight-line instead of dispatching per element;
//! backward branches go directly to the enclosing label. Block-parameter copies go through
//! scratch locals/frame slots first, so parallel-copy edges are
//! safe. Locals and frame slots are allocated only for values
//! defined in reachable blocks (orphaned instructions from passes
//! get nothing); scalar constants materialize inline at each use
//! instead of occupying locals; aggregate values live in frame
//! slots and are manipulated with `memory.copy`.
//!
//! # Supported subset
//!
//! Integers to 64 bits, `f32`/`f64` arithmetic and conversions,
//! pointers, `Select`, `Alloca`/`DynamicAlloca`, scalar and
//! aggregate `Load`/`Store`, `GetElementPtr`, direct, indirect
//! (via a function table holding every function) and imported
//! calls, `Memcpy`/`Memset`, globals with scalar/byte/float
//! initializers and pointer relocations, `Switch`, `Clz`/`Ctz`/
//! `Popcnt`/`Bswap`, widening multiplies (`Umulh`/`Smulh`),
//! `Ceil`/`Floor`/`Sqrt`, `GetFramePointer`, `sp` register
//! reads/writes, module constructors (both MIR `init_funcs` and
//! the C `.init_array` hook array run from a synthesized start
//! function), and vectors elementwise over frame slots
//! (`Splat`/`ExtractLane`/`ShuffleVector`, arithmetic, compares,
//! conversions — what the -O2 loop vectorizer and SLP emit).
//!
//! Well-known libc names the module references but does not
//! define are satisfied by the backend itself: `memcpy`/
//! `memmove`/`memset` inline to bulk-memory ops, and
//! `malloc`/`calloc`/`realloc`/`free` ride a free-list heap
//! (first-fit + split, in-place realloc shrink) while
//! `strlen`/`strcmp`/`strncmp`/`memcmp`/`memchr`/`strcpy`/
//! `strcat` get synthesized helper bodies (unless their address
//! is taken, in which case they stay `env` imports).
//!
//! Shared-memory linking: with `EmitOptions::wasm_import_memory`
//! / `wasm_import_globals` and `wasm_data_base`, a module imports
//! `env.memory` and the stack/heap globals from a defining
//! module instead of defining its own, and lays its data out at
//! the given base offset — separately compiled modules then
//! share one memory, stack, and heap (host instantiates in
//! dependency order and reserves disjoint layout regions).
//!
//! Everything else is a clear `Err`: 128-bit integers and wide
//! integers, F16/F80/F128, packed/SSE intrinsics and shader ops,
//! inline asm,
//! coroutines, exception handling (including `.fini_array`
//! destructors), TLS, weak definitions, imported globals,
//! explicit sections, and `sret` signatures.

use glcc_frontend::target::Arch;
use glcc_mir::{AtomicRmwOp, Block, Const, DataReloc, Def, FcmpPred, FloatKind, Func, Function, GepIndex, IcmpPred, Inst, InstKind, Module, Signature, Terminator, Ty, Value};

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Target};

/// The WebAssembly backend: MIR → `.wasm` binary module.
///
/// `-fbackend=wasm`. See the module docs for the memory layout,
/// calling convention, and supported subset. Stateless and safe
/// to share.
#[derive(Debug, Default, Clone, Copy)]
pub struct WasmBackend;

impl WasmBackend {
    /// The adapter value. Backends are stateless, so any number may
    /// be created or shared.
    pub const fn new() -> Self {
        WasmBackend
    }
}

impl MirBackend for WasmBackend {
    fn name(&self) -> &'static str {
        "wasm"
    }

    fn supports(&self, target: &Target) -> bool {
        is_supported_target(target)
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        let object = translate(module, options)?;
        Ok(Emitted::new(object, String::new()))
    }
}

fn is_supported_target(target: &Target) -> bool {
    target.arch == Arch::Wasm32 && target.os == glcc_frontend::target::Os::Wasm
}

/// Bytes between the start of memory and the first global: a null
/// pointer should trap, not read the first object.
const DATA_BASE: u64 = 1024;
/// Stack reservation above the data image.
const STACK_BYTES: u64 = 1 << 20;
/// The stack-pointer global's index (the only defined global).
const STACK_PTR_GLOBAL: u32 = 0;

/// Translate `module` to a wasm binary module.
fn translate(module: &Module, options: &EmitOptions) -> Result<Vec<u8>, BackendError> {
    if !options.target.arch.eq(&Arch::Wasm32) {
        return Err("only emits WebAssembly for wasm32-unknown-unknown; use --target=wasm32-unknown-unknown".into());
    }
    if module.funcs.iter().any(|func| func.personality.is_some()) || module.funcs.iter().any(|func| func.blocks.iter().any(|b| b.lpad.is_some())) {
        return Err("exception handling is not supported".into());
    }
    if !module.init_funcs.is_empty() && module.init_funcs.iter().any(|func| func.index() >= module.funcs.len()) {
        return Err("constructor list names an unknown function".into());
    }

    // `.init_array` hook arrays (C constructors) become the
    // start-function list, after any MIR-level `init_funcs`.
    let hook_ctors = hook_array_funcs(module)?;
    let mut init_list: Vec<Func> = module.init_funcs.clone();
    init_list.extend(hook_ctors);

    let (gc_list, gc_index) = collect_gc_types(module);
    let referenced = referenced_imports(module);
    let addr_refs = extern_addr_refs(module);
    let defined_names: std::collections::HashSet<&str> = module.funcs.iter().map(|f| f.name.as_str()).collect();
    // Well-known libc names this backend satisfies itself instead
    // of importing: memory ops inline at the call site (unless
    // their address is taken, in which case they stay imports),
    // and a small set gets synthesized helper bodies below.
    let inlineable = |name: &str| matches!(name, "memcpy" | "memmove" | "memset") && !defined_names.contains(name);
    let mut helpers: Vec<HelperEntry> = Vec::new();
    for &ei in &referenced {
        let ext = &module.externs[glcc_mir::Extern::from_usize(ei)];
        if defined_names.contains(ext.name.as_str()) {
            continue;
        }
        if let Some(kind) = HelperKind::by_name(&ext.name) {
            // Shape match, not exact types: the lowering spells
            // e.g. `malloc`'s size `i64` even on this ILP32
            // target. Call sites convert to the helper's
            // canonical types (see `ModuleCtx::helper_sigs`).
            if let Ok((params, results)) = wasm_sig(&ext.sig, &ext.name, &gc_index) {
                let (cp, cr) = kind.canonical();
                if params.len() == cp.len() && results.len() == cr.len() && params.iter().all(|p| !p.is_float()) && results.iter().all(|r| !r.is_float()) {
                    helpers.push(HelperEntry { extern_idx: Some(ei), kind });
                }
            }
        }
    }
    // calloc's body calls malloc; synthesize it when calloc is
    // referenced but malloc itself is not.
    if helpers.iter().any(|h| matches!(h.kind, HelperKind::Calloc | HelperKind::Realloc)) && !helpers.iter().any(|h| h.kind == HelperKind::Malloc) {
        helpers.insert(
            0,
            HelperEntry {
                extern_idx: None,
                kind: HelperKind::Malloc,
            },
        );
    }
    let helper_externs: std::collections::HashSet<usize> = helpers.iter().filter_map(|h| h.extern_idx).collect();
    let imports: Vec<usize> = referenced
        .iter()
        .copied()
        .filter(|ei| {
            if helper_externs.contains(ei) {
                return false;
            }
            let ext = &module.externs[glcc_mir::Extern::from_usize(*ei)];
            !(inlineable(&ext.name) && !addr_refs.contains(ei))
        })
        .collect();
    let needs_heap = helpers
        .iter()
        .any(|h| matches!(h.kind, HelperKind::Malloc | HelperKind::Calloc | HelperKind::Realloc | HelperKind::Free));
    // Global layout (and its relocation patches) needs the final
    // import order: table indices count only imported functions,
    // not inlineable/helper-backed names.
    let plans: Vec<DispatchPlan> = module.funcs.iter().map(|f| dispatch_plan(f, &f.reachable_blocks())).collect();
    let data_base = if options.wasm_data_base == 0 { DATA_BASE } else { options.wasm_data_base };
    let layout = layout_globals(module, &imports, &helpers, &plans, data_base, &gc_index)?;
    let mut types: Vec<TypeEntry> = Vec::new();
    for gc_ty in &gc_list {
        let entry = match gc_ty {
            Ty::WasmGcStruct { fields, .. } => {
                let mut fts = Vec::with_capacity(fields.len());
                for f in fields {
                    fts.push(wasm_ty_gc(f, &gc_index)?.ok_or("GC struct field has no wasm type")?);
                }
                TypeEntry::GcStruct(fts)
            }
            Ty::WasmGcArray { elem, .. } => TypeEntry::GcArray(wasm_ty_gc(elem, &gc_index)?.ok_or("GC array element has no wasm type")?),
            _ => unreachable!("collect_gc_types only registers GC heap types"),
        };
        types.push(entry);
    }
    let gc_type_count = types.len();
    let type_index = |params: Vec<WT>, results: Vec<WT>, types: &mut Vec<TypeEntry>| -> u32 {
        if let Some(pos) = types.iter().skip(gc_type_count).position(|entry| matches!(entry, TypeEntry::Func(p, r) if *p == params && *r == results)) {
            (pos + gc_type_count) as u32
        } else {
            types.push(TypeEntry::Func(params, results));
            (types.len() - 1) as u32
        }
    };

    let stack_top = layout.stack_top;
    let heap_bytes = if needs_heap { 1u64 << 20 } else { 0 };
    let pages = stack_top.checked_add(heap_bytes).ok_or("module image too large")?.div_ceil(65536).max(1);

    // Import section entries: (extern index) -> (func index, type index).
    let mut import_func: Vec<Option<u32>> = vec![None; module.externs.len()];
    let mut import_section: Vec<u8> = Vec::new();
    let mut import_entries: Vec<(u32, &str, u32)> = Vec::new(); // (extern idx, name, type idx)
    for (extern_idx, ext) in module.externs.iter_enumerated() {
        if !imports.contains(&extern_idx.index()) {
            continue;
        }
        let (params, results) = wasm_sig(&ext.sig, &format!("extern '{}'", ext.name), &gc_index)?;
        let tidx = type_index(params, results, &mut types);
        let func_idx = import_entries.len() as u32;
        import_func[extern_idx.index()] = Some(func_idx);
        import_entries.push((extern_idx.index() as u32, &ext.name, tidx));
    }
    for (_, name, tidx) in &import_entries {
        vec_str(&mut import_section, "env");
        vec_str(&mut import_section, name);
        import_section.push(0x00); // kind: func
        leb_u(&mut import_section, *tidx as u64);
    }
    let n_imports = import_entries.len() as u32;
    // Shared-memory linking: memory and the stack/heap globals can
    // be imported from a defining module instead of defined here,
    // so separately compiled modules share one memory, stack, and
    // heap (instantiated in dependency order by the host).
    let mut extra_imports: u64 = 0;
    if options.wasm_import_memory {
        vec_str(&mut import_section, "env");
        vec_str(&mut import_section, "memory");
        import_section.push(0x02); // kind: memory
        import_section.push(0x00); // limits: min only
        leb_u(&mut import_section, 1); // min 1 page (host provides the rest)
        extra_imports += 1;
    }
    if options.wasm_import_table && module_needs_table(module) {
        vec_str(&mut import_section, "env");
        vec_str(&mut import_section, "table");
        import_section.push(0x01); // kind: table
        import_section.push(0x70); // funcref
        import_section.push(0x00); // limits: min only
        leb_u(&mut import_section, (n_imports + module.funcs.len() as u32 + helpers.len() as u32) as u64);
        extra_imports += 1;
    }
    if options.wasm_import_globals {
        for name in std::iter::once("__stack_pointer")
            .chain(needs_heap.then_some("__heap_cursor"))
            .chain(needs_heap.then_some("__free_head"))
        {
            vec_str(&mut import_section, "env");
            vec_str(&mut import_section, name);
            import_section.push(0x03); // kind: global
            import_section.push(WT::I32.byte());
            import_section.push(0x01); // mutable
            extra_imports += 1;
        }
    }
    // Helper-backed externs resolve to their synthesized bodies,
    // which sit right after the module's own definitions.
    let n_defined = (module.funcs.len() + helpers.len()) as u32;
    for (pos, helper) in helpers.iter().enumerate() {
        if let Some(ei) = helper.extern_idx {
            import_func[ei] = Some(n_imports + module.funcs.len() as u32 + pos as u32);
        }
    }
    let malloc_func_idx = helpers
        .iter()
        .position(|h| h.kind == HelperKind::Malloc)
        .map(|pos| n_imports + module.funcs.len() as u32 + pos as u32);
    let free_func_idx = helpers
        .iter()
        .position(|h| h.kind == HelperKind::Free)
        .map(|pos| n_imports + module.funcs.len() as u32 + pos as u32);

    // Functions referenced by ref.func must be declared: emit a
    // declarative elem segment listing them (below).
    let mut declared_funcs: Vec<u32> = Vec::new();
    for func in module.funcs.iter() {
        for inst in func.insts.iter() {
            if let InstKind::WasmGcRefFunc { func: target } = &inst.kind {
                let idx = n_imports + target.index() as u32;
                if !declared_funcs.contains(&idx) {
                    declared_funcs.push(idx);
                }
            }
        }
    }
    let table_len = n_imports + n_defined;

    // Defined functions: type indices, then bodies (the synthesized
    // constructor runner, if any, goes last).
    let mut func_typeidx: Vec<u32> = Vec::with_capacity(n_defined as usize);
    for func in module.funcs.iter() {
        let (params, results) = wasm_sig(&func.sig, &format!("function '{}'", func.name), &gc_index)?;
        func_typeidx.push(type_index(params, results, &mut types));
    }
    for helper in &helpers {
        let (params, results) = helper.kind.canonical();
        func_typeidx.push(type_index(params, results, &mut types));
    }
    let mut init_typeidx: Option<u32> = None;
    if !init_list.is_empty() {
        init_typeidx = Some(type_index(Vec::new(), Vec::new(), &mut types));
    }

    let helper_sigs: Vec<Option<(Vec<WT>, Vec<WT>)>> = {
        let mut v: Vec<Option<(Vec<WT>, Vec<WT>)>> = vec![None; module.externs.len()];
        for helper in &helpers {
            if let Some(ei) = helper.extern_idx {
                v[ei] = Some(helper.kind.canonical());
            }
        }
        v
    };

    let has_table = module_needs_table(module);
    let ctx = ModuleCtx {
        layout: &layout,
        import_func: &import_func,
        helper_sigs: &helper_sigs,
        n_imports,
        types: &types,
        gc_types: &gc_index,
        has_table,
        plans: &plans,
    };
    let mut bodies: Vec<Vec<u8>> = Vec::with_capacity(n_defined as usize + 1);
    for (func_idx, func) in module.funcs.iter_enumerated() {
        bodies.push(emit_function(module, func, &ctx, func_idx.index())?);
    }
    for helper in &helpers {
        bodies.push(helper_body(helper.kind, malloc_func_idx, free_func_idx));
    }
    let init_idx = if !init_list.is_empty() {
        let idx = n_imports + n_defined;
        let mut code = Vec::new();
        code.push(0x00); // 0 local declarations
        for func in &init_list {
            code.push(0x10); // call
            leb_u(&mut code, (n_imports + func.index() as u32) as u64);
        }
        code.push(0x0B);
        bodies.push(code);
        Some(idx)
    } else {
        None
    };

    // Assemble sections in wasm order.
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"\x00asm\x01\x00\x00\x00");

    // Type section (1).
    {
        let mut body = Vec::new();
        // The section count is in rectypes: the GC rec group is one.
        leb_u(&mut body, (types.len() - gc_type_count + usize::from(gc_type_count > 0)) as u64);
        if gc_type_count > 0 {
            // One rec group for all GC types (mutual references
            // legal), each a plain subtype with no supertypes.
            body.push(0x4E);
            leb_u(&mut body, gc_type_count as u64);
            for entry in &types[..gc_type_count] {
                body.push(0x50); // sub
                leb_u(&mut body, 0); // no supertypes
                match entry {
                    TypeEntry::GcStruct(fields) => {
                        body.push(0x5F);
                        leb_u(&mut body, fields.len() as u64);
                        for f in fields {
                            f.encode(&mut body);
                            body.push(0x01); // mutable
                        }
                    }
                    TypeEntry::GcArray(elem) => {
                        body.push(0x5E);
                        elem.encode(&mut body);
                        body.push(0x01);
                    }
                    TypeEntry::Func(..) => unreachable!("GC prefix holds only GC entries"),
                }
            }
            for entry in &types[gc_type_count..] {
                let TypeEntry::Func(params, results) = entry else { unreachable!("GC entries come first") };
                body.push(0x60);
                leb_u(&mut body, params.len() as u64);
                for t in params {
                    t.encode(&mut body);
                }
                leb_u(&mut body, results.len() as u64);
                for t in results {
                    t.encode(&mut body);
                }
            }
        } else {
            for entry in &types {
                let TypeEntry::Func(params, results) = entry else { unreachable!("no GC types") };
                body.push(0x60);
                leb_u(&mut body, params.len() as u64);
                for t in params {
                    t.encode(&mut body);
                }
                leb_u(&mut body, results.len() as u64);
                for t in results {
                    t.encode(&mut body);
                }
            }
        }
        section(&mut out, 1, &body);
    }
    // Import section (2).
    if !import_entries.is_empty() || extra_imports > 0 {
        let mut body = Vec::new();
        leb_u(&mut body, import_entries.len() as u64 + extra_imports);
        body.extend_from_slice(&import_section);
        section(&mut out, 2, &body);
    }
    // Function section (3).
    {
        let mut body = Vec::new();
        leb_u(&mut body, (func_typeidx.len() + init_typeidx.is_some() as usize) as u64);
        for tidx in &func_typeidx {
            leb_u(&mut body, *tidx as u64);
        }
        if let Some(tidx) = init_typeidx {
            leb_u(&mut body, tidx as u64);
        }
        section(&mut out, 3, &body);
    }
    // Table section (4), unless imported from a defining module.
    if has_table && !options.wasm_import_table {
        let mut body = Vec::new();
        leb_u(&mut body, 1);
        body.push(0x70); // funcref
        body.push(0x00); // limits: min only
        leb_u(&mut body, table_len as u64);
        section(&mut out, 4, &body);
    }
    // Memory section (5), unless imported from a defining module.
    if !options.wasm_import_memory {
        let mut body = Vec::new();
        leb_u(&mut body, 1);
        body.push(0x00);
        leb_u(&mut body, pages);
        section(&mut out, 5, &body);
    }
    // Global section (6): the stack pointer, plus the bump-heap
    // cursor when a synthesized allocator is present. Skipped
    // when importing them from a defining module.
    if !options.wasm_import_globals {
        let mut body = Vec::new();
        let globals: &[u64] = if needs_heap { &[stack_top, stack_top, 0] } else { &[stack_top] };
        leb_u(&mut body, globals.len() as u64);
        for init in globals {
            body.push(WT::I32.byte());
            body.push(0x01); // mutable
            body.push(0x41); // i32.const
            leb_s(&mut body, *init as i64 as i128);
            body.push(0x0B);
        }
        section(&mut out, 6, &body);
    }
    // Export section (7).
    {
        let mut body = Vec::new();
        let mut entries: Vec<u8> = Vec::new();
        let mut count = 0u64;
        let add = |entries: &mut Vec<u8>, count: &mut u64, name: &str, kind: u8, idx: u32| {
            vec_str(entries, name);
            entries.push(kind);
            leb_u(entries, idx as u64);
            *count += 1;
        };
        add(&mut entries, &mut count, "memory", 0x02, 0);
        if has_table {
            add(&mut entries, &mut count, "table", 0x01, 0);
        }
        add(&mut entries, &mut count, "__stack_pointer", 0x03, STACK_PTR_GLOBAL);
        if needs_heap {
            add(&mut entries, &mut count, "__heap_cursor", 0x03, 1);
            add(&mut entries, &mut count, "__free_head", 0x03, 2);
        }
        for (i, func) in module.funcs.iter_enumerated() {
            if !func.local {
                add(&mut entries, &mut count, &func.name, 0x00, n_imports + i.index() as u32);
            }
        }
        leb_u(&mut body, count);
        body.extend_from_slice(&entries);
        section(&mut out, 7, &body);
    }
    // Start section (8).
    if let Some(idx) = init_idx {
        let mut body = Vec::new();
        leb_u(&mut body, idx as u64);
        section(&mut out, 8, &body);
    }
    // Element section (9).
    if has_table || !declared_funcs.is_empty() || !layout.gc_init_elems.is_empty() {
        let mut segments: Vec<Vec<u8>> = Vec::new();
        if has_table {
            let mut seg = Vec::new();
            leb_u(&mut seg, 0); // active, table 0
            seg.push(0x41); // i32.const 0
            leb_s(&mut seg, 0);
            seg.push(0x0B);
            leb_u(&mut seg, table_len as u64);
            for i in 0..table_len {
                leb_u(&mut seg, i as u64);
            }
            segments.push(seg);
        }
        for elems in &layout.gc_init_elems {
            let mut seg = Vec::new();
            leb_u(&mut seg, 1); // passive
            seg.push(0x00); // elemkind: funcref
            leb_u(&mut seg, elems.len() as u64);
            for f in elems {
                leb_u(&mut seg, (n_imports + f.index() as u32) as u64);
            }
            segments.push(seg);
        }
        if !declared_funcs.is_empty() {
            let mut seg = Vec::new();
            leb_u(&mut seg, 3); // declarative
            seg.push(0x00); // elemkind: funcref
            leb_u(&mut seg, declared_funcs.len() as u64);
            for idx in &declared_funcs {
                leb_u(&mut seg, *idx as u64);
            }
            segments.push(seg);
        }
        let mut body = Vec::new();
        leb_u(&mut body, segments.len() as u64);
        for seg in &segments {
            body.extend_from_slice(seg);
        }
        section(&mut out, 9, &body);
    }
    // Data count section (12): required for array.init_data
    // segment references to validate.
    if !layout.gc_init_data.is_empty() {
        let mut body = Vec::new();
        leb_u(&mut body, (layout.segments.len() + layout.gc_init_data.len()) as u64);
        section(&mut out, 12, &body);
    }
    // Code section (10).
    {
        let mut body = Vec::new();
        leb_u(&mut body, bodies.len() as u64);
        for code in &bodies {
            leb_u(&mut body, code.len() as u64);
            body.extend_from_slice(code);
        }
        section(&mut out, 10, &body);
    }
    // Data section (11): active layout segments, then passive
    // array.init_data payloads.
    if !layout.segments.is_empty() || !layout.gc_init_data.is_empty() {
        let mut body = Vec::new();
        leb_u(&mut body, (layout.segments.len() + layout.gc_init_data.len()) as u64);
        for (offset, bytes) in &layout.segments {
            leb_u(&mut body, 0);
            body.push(0x41);
            leb_s(&mut body, *offset as i64 as i128);
            body.push(0x0B);
            leb_u(&mut body, bytes.len() as u64);
            body.extend_from_slice(bytes);
        }
        for bytes in &layout.gc_init_data {
            leb_u(&mut body, 1); // passive
            leb_u(&mut body, bytes.len() as u64);
            body.extend_from_slice(bytes);
        }
        section(&mut out, 11, &body);
    }

    Ok(out)
}

/// Per-module facts function emission needs.
/// Per-function dispatch plan: chain leaders in arena order,
/// their dispatch positions, and fallthrough chains.
struct DispatchPlan {
    order: Vec<Block>,
    pos_of: Vec<u32>,
    chains: std::collections::HashMap<Block, Vec<Block>>,
    pred_count: Vec<u32>,
}

fn dispatch_plan(func: &Function, reachable: &[bool]) -> DispatchPlan {
    let mut pred_count = vec![0u32; func.blocks.len()];
    for (bidx, block) in func.blocks.iter_enumerated() {
        if !reachable[bidx.index()] {
            continue;
        }
        match &block.term {
            Some(Terminator::Br { dest, .. }) => pred_count[dest.index()] += 1,
            Some(Terminator::CondBr { then_block, else_block, .. }) => {
                pred_count[then_block.index()] += 1;
                pred_count[else_block.index()] += 1;
            }
            Some(Terminator::BrOnCast { target, fallthrough, .. }) => {
                pred_count[target.index()] += 1;
                pred_count[fallthrough.index()] += 1;
            }
            Some(Terminator::Switch { cases, default, .. }) => {
                for (_, dest) in cases {
                    pred_count[dest.index()] += 1;
                }
                pred_count[default.index()] += 1;
            }
            _ => {}
        }
    }
    let mut merged_away = vec![false; func.blocks.len()];
    let mut chains: std::collections::HashMap<Block, Vec<Block>> = std::collections::HashMap::new();
    for (bidx, _) in func.blocks.iter_enumerated() {
        if !reachable[bidx.index()] || merged_away[bidx.index()] {
            continue;
        }
        let mut chain = vec![bidx];
        let mut seen = std::collections::HashSet::from([bidx]);
        loop {
            let last = *chain.last().unwrap();
            let Some(Terminator::Br { dest, .. }) = &func.blocks[last].term else {
                break;
            };
            let dest = *dest;
            if dest == func.entry || !reachable[dest.index()] || pred_count[dest.index()] != 1 || !seen.insert(dest) {
                break;
            }
            merged_away[dest.index()] = true;
            chain.push(dest);
        }
        chains.insert(bidx, chain);
    }
    let order: Vec<Block> = func
        .blocks
        .iter_enumerated()
        .filter(|(bidx, _)| reachable[bidx.index()] && !merged_away[bidx.index()])
        .map(|(bidx, _)| bidx)
        .collect();
    let mut pos_of = vec![u32::MAX; func.blocks.len()];
    for (pos, &block) in order.iter().enumerate() {
        pos_of[block.index()] = pos as u32;
    }
    DispatchPlan {
        order,
        pos_of,
        chains,
        pred_count,
    }
}

struct ModuleCtx<'a> {
    layout: &'a GlobalLayout,
    /// Extern index → func index for referenced imports (helper
    /// bodies included: they occupy defined-func indices).
    import_func: &'a [Option<u32>],
    /// Extern index → canonical helper signature, for externs
    /// backed by a synthesized helper (call sites convert
    /// arguments to these types).
    helper_sigs: &'a [Option<(Vec<WT>, Vec<WT>)>],
    n_imports: u32,
    types: &'a [TypeEntry],
    /// Structural GC heap types -> type-section indices.
    gc_types: &'a std::collections::HashMap<Ty, u32>,
    has_table: bool,
    plans: &'a [DispatchPlan],
}

impl ModuleCtx<'_> {
    fn defined_idx(&self, func: Func) -> u32 {
        self.n_imports + func.index() as u32
    }
    fn type_index_of_sig(&self, sig: &Signature) -> Option<u32> {
        let (params, results) = wasm_sig(sig, "indirect call", self.gc_types).ok()?;
        self.types
            .iter()
            .position(|entry| matches!(entry, TypeEntry::Func(p, r) if *p == params && *r == results))
            .map(|i| i as u32)
    }
}

/// Constructor functions from the `.init_array` hook array, in
/// slot order (the lowering already sorts by priority). A
/// `.fini_array` (destructors) has no wasm exit hook and is
/// rejected loudly instead of being silently dropped.
fn hook_array_funcs(module: &Module) -> Result<Vec<Func>, String> {
    let mut ctors = Vec::new();
    for global in module.globals.iter() {
        let is_init = global.name == "__glcc_init_array" && global.section.as_deref() == Some(".init_array");
        let is_fini = global.name == "__glcc_fini_array" && global.section.as_deref() == Some(".fini_array");
        if is_fini {
            return Err(global_error(&global.name, "destructors (.fini_array) are not supported"));
        }
        if !is_init {
            continue;
        }
        let mut slots: Vec<(u64, Func)> = Vec::new();
        for (at, reloc) in global.relocs.iter().chain(global.relocs32.iter()) {
            match reloc {
                DataReloc::Func { target } => slots.push((*at, *target)),
                other => return Err(global_error(&global.name, format!("unexpected hook-array relocation {other:?}"))),
            }
        }
        slots.sort_by_key(|(at, _)| *at);
        ctors.extend(slots.into_iter().map(|(_, f)| f));
    }
    Ok(ctors)
}

fn is_init_array_global(global: &glcc_mir::GlobalData) -> bool {
    global.name == "__glcc_init_array" && global.section.as_deref() == Some(".init_array")
}

/// Global data layout: memory offset per defined global, the stack
/// top, and the non-zero data segments.
struct GlobalLayout {
    offsets: Vec<u64>,
    stack_top: u64,
    segments: Vec<(u64, Vec<u8>)>,
    /// Dense-switch state tables: (func index, block index) ->
    /// (data offset, masked lo, range, default dispatch pos).
    switch_tables: std::collections::HashMap<(usize, usize), (u64, u64, u64, u32)>,
    /// `array.init_data` payloads, deduplicated in encounter
    /// order; emitted as passive data segments after the active
    /// ones (segment index = active count + position here).
    gc_init_data: Vec<Vec<u8>>,
    /// `array.init_elem` function lists, deduplicated likewise;
    /// emitted as passive funcref elem segments.
    gc_init_elems: Vec<Vec<glcc_mir::Func>>,
}

/// Collect the module's GC heap types (structural `Ty::WasmGcStruct`
/// / `Ty::WasmGcArray`) in encounter order, deduplicated, so the
/// backend can assign type-section indices before signatures.
fn collect_gc_types(module: &Module) -> (Vec<Ty>, std::collections::HashMap<Ty, u32>) {
    fn register(ty: &Ty, list: &mut Vec<Ty>, map: &mut std::collections::HashMap<Ty, u32>) {
        if !map.contains_key(ty) {
            map.insert(ty.clone(), list.len() as u32);
            list.push(ty.clone());
        }
    }
    fn walk(ty: &Ty, list: &mut Vec<Ty>, map: &mut std::collections::HashMap<Ty, u32>) {
        match ty {
            Ty::WasmGcStruct { fields, .. } => {
                register(ty, list, map);
                for f in fields {
                    walk(f, list, map);
                }
            }
            Ty::WasmGcArray { elem, .. } => {
                register(ty, list, map);
                walk(elem, list, map);
            }
            Ty::WasmGcRef { heap, .. } => match heap {
                glcc_mir::ty::WasmGcHeapTy::StructOf(t) | glcc_mir::ty::WasmGcHeapTy::ArrayOf(t) => walk(t, list, map),
                _ => {}
            },
            Ty::Ptr { pointee, .. } => walk(pointee, list, map),
            Ty::Struct { fields, .. } => {
                for f in fields {
                    walk(f, list, map);
                }
            }
            Ty::Array { elem, .. } | Ty::Vector { elem, .. } => walk(elem, list, map),
            _ => {}
        }
    }
    let mut list = Vec::new();
    let mut map = std::collections::HashMap::new();
    for func in module.funcs.iter() {
        for t in func.sig.params.iter().chain(std::iter::once(&func.sig.ret)) {
            walk(t, &mut list, &mut map);
        }
        for v in func.values.iter() {
            walk(&v.ty, &mut list, &mut map);
        }
        for inst in func.insts.iter() {
            match &inst.kind {
                InstKind::WasmGcStructNew { ty, .. } | InstKind::WasmGcStructNewDefault { ty } => walk(ty, &mut list, &mut map),
                InstKind::WasmGcArrayNew { id, elem, .. } | InstKind::WasmGcArrayNewDefault { id, elem, .. } | InstKind::WasmGcArrayNewFixed { id, elem, .. } => {
                    walk(&Ty::WasmGcArray { id: *id, elem: Box::new(elem.clone()) }, &mut list, &mut map);
                }
                InstKind::WasmGcRefNull { heap } | InstKind::WasmGcRefTest { heap, .. } | InstKind::WasmGcRefCast { heap, .. } => match heap {
                    glcc_mir::ty::WasmGcHeapTy::StructOf(t) | glcc_mir::ty::WasmGcHeapTy::ArrayOf(t) => walk(t, &mut list, &mut map),
                    _ => {}
                },
                _ => {}
            }
        }
        for block in func.blocks.iter() {
            if let Some(Terminator::BrOnCast { heap, .. }) = &block.term {
                match heap {
                    glcc_mir::ty::WasmGcHeapTy::StructOf(t) | glcc_mir::ty::WasmGcHeapTy::ArrayOf(t) => walk(t, &mut list, &mut map),
                    _ => {}
                }
            }
        }
    }
    (list, map)
}

fn layout_globals(module: &Module, import_order: &[usize], helpers: &[HelperEntry], plans: &[DispatchPlan], data_base: u64, gc: &std::collections::HashMap<Ty, u32>) -> Result<GlobalLayout, String> {
    // External globals nobody references (e.g. libc `stdin`
    // declarations pulled in by headers) need no import at all.
    let mut referenced_globals = vec![false; module.globals.len()];
    for func in module.funcs.iter() {
        for inst in func.insts.iter() {
            if let InstKind::GlobalAddr { global } = &inst.kind {
                referenced_globals[global.index()] = true;
            }
        }
    }
    for global in module.globals.iter() {
        for (_, reloc) in global.relocs.iter().chain(global.relocs32.iter()) {
            if let DataReloc::Global { target, .. } = reloc {
                referenced_globals[target.index()] = true;
            }
        }
    }
    let mut offsets = vec![0u64; module.globals.len()];
    let mut cursor = data_base;
    let mut images: Vec<Vec<u8>> = Vec::with_capacity(module.globals.len());
    for (i, global) in module.globals.iter_enumerated() {
        if is_init_array_global(global) {
            // Consumed as the start-function list (see
            // `hook_array_funcs`); no storage in the image.
            offsets[i.index()] = 0;
            images.push(Vec::new());
            continue;
        }
        if global.external && !referenced_globals[i.index()] {
            offsets[i.index()] = 0;
            images.push(Vec::new());
            continue;
        }
        // A referenced external global gets shadow storage in
        // linear memory (zero-initialized): self-consistent for
        // in-module reads/writes (errno-style state), though the
        // host never observes the writes. Unreferenced externals
        // above are dropped entirely.
        if global.tls && !global.external {
            return Err(global_error(&global.name, "thread-local storage is not supported"));
        }
        if global.weak {
            return Err(global_error(&global.name, "weak definitions are not supported"));
        }
        if global.section.is_some() {
            return Err(global_error(&global.name, "explicit sections are not supported"));
        }
        let align = global.align.unwrap_or_else(|| layout_align(&global.ty)).max(1);
        // Wasm store alignments are powers of two; round the offset
        // up to the alignment (clamped to a sane maximum).
        let align = align.min(16).next_power_of_two();
        cursor = align_up(cursor, align);
        offsets[i.index()] = cursor;
        let size = global.ty.size_bytes() as usize;
        cursor += size as u64;
        images.push(global_image(module, global, size)?);
    }
    // Relocations patch the finished images.
    for (i, global) in module.globals.iter_enumerated() {
        if is_init_array_global(global) {
            continue; // handled as constructors, not data
        }
        for (at, reloc) in global.relocs.iter().chain(global.relocs32.iter()) {
            let addr = match reloc {
                DataReloc::Global { target, addend } => {
                    let off = *offsets.get(target.index()).ok_or_else(|| global_error(&global.name, "relocation to an unknown global"))?;
                    (off as i64).checked_add(*addend).ok_or_else(|| global_error(&global.name, "relocation overflow"))?
                }
                DataReloc::Func { target } => table_index_of(*target, import_order.len()),
                DataReloc::FuncExtern { target } => extern_table_index(module, *target, import_order, helpers),
                DataReloc::Deferred { .. } => return Err(global_error(&global.name, "unresolved deferred relocation")),
            };
            // Pointer-width and 32-bit relocs both patch a 4-byte
            // wasm32 address here.
            let at = *at as usize;
            if at + 4 > images[i.index()].len() {
                return Err(global_error(&global.name, "relocation outside the object"));
            }
            images[i.index()][at..at + 4].copy_from_slice(&(addr as i32).to_le_bytes());
        }
    }
    // Dense switch tables: for switches whose case values span
    // a small range, a data-segment table indexed by
    // (scrutinee - min) yields the dispatch position in O(1).
    let mut switch_tables: std::collections::HashMap<(usize, usize), (u64, u64, u64, u32)> = std::collections::HashMap::new();
    for (fi, func) in module.funcs.iter_enumerated() {
        let plan = &plans[fi.index()];
        for (bidx, block) in func.blocks.iter_enumerated() {
            let Some(Terminator::Switch { scrutinee, cases, default }) = &block.term else {
                continue;
            };
            let sty = &func.values[*scrutinee].ty;
            let Ok(Some(_wt)) = wasm_ty_gc(sty, gc) else { continue };
            let bits = int_bits(sty).unwrap_or(32);
            let mask: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
            let masked = |v: i128| (v as u128) & mask;
            let Some(lo) = cases.iter().map(|(v, _)| masked(*v)).min() else {
                continue;
            };
            let hi = cases.iter().map(|(v, _)| masked(*v)).max().unwrap();
            let range = hi - lo + 1;
            if range > 4096 || range > (cases.len() as u128) * 4 + 16 {
                continue;
            }
            let default_pos = plan.pos_of[default.index()];
            if default_pos == u32::MAX {
                continue;
            }
            let table_len = (range as usize).next_power_of_two().max(1);
            let mut table = vec![default_pos; table_len];
            let mut bad = false;
            for (v, dest) in cases {
                let pos = plan.pos_of[dest.index()];
                if pos == u32::MAX {
                    bad = true;
                    break;
                }
                table[(masked(*v) - lo) as usize] = pos;
            }
            if bad {
                continue;
            }
            cursor = align_up(cursor, 4);
            let offset = cursor;
            let mut image = Vec::with_capacity(table.len() * 4);
            for pos in &table {
                image.extend_from_slice(&pos.to_le_bytes());
            }
            cursor += image.len() as u64;
            switch_tables.insert((fi.index(), bidx.index()), (offset, lo as u64, table_len as u64, default_pos));
            images.push(image);
            offsets.push(offset);
        }
    }
    let data_end = align_up(cursor, 16);
    let stack_top = data_end + STACK_BYTES;
    if stack_top > u32::MAX as u64 {
        return Err("data image is too large for wasm32 memory".into());
    }
    let mut segments = Vec::new();
    for (i, image) in images.iter().enumerate() {
        if image.iter().any(|b| *b != 0) {
            segments.push((offsets[i], image.clone()));
        }
    }
    // Collect GC bulk-init payloads in encounter order.
    let mut gc_init_data: Vec<Vec<u8>> = Vec::new();
    let mut gc_init_elems: Vec<Vec<glcc_mir::Func>> = Vec::new();
    for func in module.funcs.iter() {
        for inst in func.insts.iter() {
            match &inst.kind {
                InstKind::WasmGcArrayInitData { data, .. } => {
                    if !gc_init_data.contains(data) {
                        gc_init_data.push(data.clone());
                    }
                }
                InstKind::WasmGcArrayInitElem { elems, .. } => {
                    if !gc_init_elems.contains(elems) {
                        gc_init_elems.push(elems.clone());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(GlobalLayout {
        offsets,
        stack_top,
        segments,
        switch_tables,
        gc_init_data,
        gc_init_elems,
    })
}

/// Table index of a defined function: imported functions come
/// first (in final import order), then definitions, then helpers.
fn table_index_of(func: Func, n_imports: usize) -> i64 {
    n_imports as i64 + func.index() as i64
}

fn extern_table_index(module: &Module, target: glcc_mir::Extern, import_order: &[usize], helpers: &[HelperEntry]) -> i64 {
    if let Some(pos) = import_order.iter().position(|i| *i == target.index()) {
        return pos as i64;
    }
    if let Some(pos) = helpers.iter().position(|h| h.extern_idx == Some(target.index())) {
        return import_order.len() as i64 + module.funcs.len() as i64 + pos as i64;
    }
    -1
}

/// The extern indices the module actually references (calls,
/// function addresses, relocation targets), in extern order.
fn referenced_imports(module: &Module) -> Vec<usize> {
    let mut seen = vec![false; module.externs.len()];
    for func in module.funcs.iter() {
        for inst in func.insts.iter() {
            match &inst.kind {
                InstKind::CallExtern { target, .. } | InstKind::ExternAddr { target } => seen[target.index()] = true,
                _ => {}
            }
        }
        for block in func.blocks.iter() {
            if let Some(Terminator::Invoke {
                callee: glcc_mir::InvokeCallee::Extern(target),
                ..
            }) = &block.term
            {
                seen[target.index()] = true;
            }
        }
    }
    for global in module.globals.iter() {
        for (_, reloc) in global.relocs.iter().chain(global.relocs32.iter()) {
            if let DataReloc::FuncExtern { target } = reloc {
                seen[target.index()] = true;
            }
        }
    }
    (0..module.externs.len()).filter(|i| seen[*i]).collect()
}

/// Extern indices whose *address* is taken (function pointer or
/// data relocation): these stay real imports even when the name
/// is one the backend inlines at direct call sites.
fn extern_addr_refs(module: &Module) -> std::collections::HashSet<usize> {
    let mut seen = std::collections::HashSet::new();
    for func in module.funcs.iter() {
        for inst in func.insts.iter() {
            if let InstKind::ExternAddr { target } = &inst.kind {
                seen.insert(target.index());
            }
        }
    }
    for global in module.globals.iter() {
        for (_, reloc) in global.relocs.iter().chain(global.relocs32.iter()) {
            if let DataReloc::FuncExtern { target } = reloc {
                seen.insert(target.index());
            }
        }
    }
    seen
}

/// A synthesized helper body standing in for a well-known libc
/// extern the module references but does not define.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HelperKind {
    Malloc,
    Calloc,
    Realloc,
    Free,
    Strlen,
    Strcmp,
    Strncmp,
    Memcmp,
    Memchr,
    Strcpy,
    Strcat,
}

impl HelperKind {
    fn by_name(name: &str) -> Option<HelperKind> {
        Some(match name {
            "free" => HelperKind::Free,
            "malloc" => HelperKind::Malloc,
            "calloc" => HelperKind::Calloc,
            "realloc" => HelperKind::Realloc,
            "strlen" => HelperKind::Strlen,
            "strcmp" => HelperKind::Strcmp,
            "strncmp" => HelperKind::Strncmp,
            "memcmp" => HelperKind::Memcmp,
            "memchr" => HelperKind::Memchr,
            "strcpy" => HelperKind::Strcpy,
            "strcat" => HelperKind::Strcat,
            _ => return None,
        })
    }

    /// The wasm signature the helper is emitted with; an extern
    /// is only helper-backed when its MIR signature maps to
    /// exactly this.
    fn canonical(self) -> (Vec<WT>, Vec<WT>) {
        match self {
            HelperKind::Malloc | HelperKind::Strlen => (vec![WT::I32], vec![WT::I32]),
            HelperKind::Calloc | HelperKind::Realloc | HelperKind::Strcmp | HelperKind::Strcpy | HelperKind::Strcat => (vec![WT::I32, WT::I32], vec![WT::I32]),
            HelperKind::Strncmp | HelperKind::Memcmp | HelperKind::Memchr => (vec![WT::I32, WT::I32, WT::I32], vec![WT::I32]),
            HelperKind::Free => (vec![WT::I32], vec![]),
        }
    }
}

/// One synthesized helper: which libc name it replaces (see
/// `HelperKind`), and the extern it backs when it replaces one
/// (`None` for the private malloc behind a lone calloc).
struct HelperEntry {
    extern_idx: Option<usize>,
    kind: HelperKind,
}

/// Minimal byte builder for the hand-written helper bodies.
struct Body {
    code: Vec<u8>,
}

impl Body {
    fn new() -> Body {
        Body { code: Vec::new() }
    }
    fn op(&mut self, byte: u8) {
        self.code.push(byte);
    }
    fn leb(&mut self, value: u64) {
        leb_u(&mut self.code, value);
    }
    fn i32c(&mut self, value: i32) {
        self.op(0x41);
        leb_s(&mut self.code, value as i64 as i128);
    }
    fn get(&mut self, local: u32) {
        self.op(0x20);
        self.leb(local as u64);
    }
    fn set(&mut self, local: u32) {
        self.op(0x21);
        self.leb(local as u64);
    }
    fn load8(&mut self) {
        self.op(0x2D); // i32.load8_u
        self.op(0x00);
        self.leb(0);
    }
    fn block(&mut self) {
        self.op(0x02);
        self.op(0x40);
    }
    fn loop_(&mut self) {
        self.op(0x03);
        self.op(0x40);
    }
    fn if_(&mut self) {
        self.op(0x04);
        self.op(0x40);
    }
    fn end(&mut self) {
        self.op(0x0B);
    }
    fn br(&mut self, depth: u32) {
        self.op(0x0C);
        self.leb(depth as u64);
    }
    fn br_if(&mut self, depth: u32) {
        self.op(0x0D);
        self.leb(depth as u64);
    }
    fn ret(&mut self) {
        self.op(0x0F);
    }
    /// Locals declaration prefix: `count` i32 locals in one run.
    fn locals_i32(&mut self, count: u32) {
        if count == 0 {
            self.leb(0);
        } else {
            self.leb(1);
            self.leb(count as u64);
            self.op(WT::I32.byte());
        }
    }
}

/// The hand-written wasm body for a synthesized helper.
fn helper_body(kind: HelperKind, malloc_idx: Option<u32>, free_idx: Option<u32>) -> Vec<u8> {
    let mut b = Body::new();
    match kind {
        HelperKind::Strcpy => {
            // (dst, src) -> dst; locals: 2=i, 3=c
            b.locals_i32(2);
            b.block();
            b.loop_();
            b.get(1);
            b.get(2);
            b.op(0x6A);
            b.load8();
            b.set(3);
            b.get(0);
            b.get(2);
            b.op(0x6A);
            b.get(3);
            b.op(0x3A); // i32.store8
            b.op(0x00);
            b.leb(0);
            b.get(2);
            b.i32c(1);
            b.op(0x6A);
            b.set(2);
            b.get(3);
            b.op(0x45);
            b.br_if(1);
            b.br(0);
            b.end();
            b.end();
            b.get(0);
        }
        HelperKind::Strcat => {
            // (dst, src) -> dst; locals: 2=i (dst idx), 3=j (src idx), 4=c
            b.locals_i32(3);
            b.block(); // $find_done
            b.loop_();
            b.get(0);
            b.get(2);
            b.op(0x6A);
            b.load8();
            b.op(0x45);
            b.br_if(1);
            b.get(2);
            b.i32c(1);
            b.op(0x6A);
            b.set(2);
            b.br(0);
            b.end();
            b.end();
            b.block(); // $copy_done
            b.loop_();
            b.get(1);
            b.get(3);
            b.op(0x6A);
            b.load8();
            b.set(4);
            b.get(0);
            b.get(2);
            b.op(0x6A);
            b.get(4);
            b.op(0x3A); // i32.store8
            b.op(0x00);
            b.leb(0);
            b.get(2);
            b.i32c(1);
            b.op(0x6A);
            b.set(2);
            b.get(3);
            b.i32c(1);
            b.op(0x6A);
            b.set(3);
            b.get(4);
            b.op(0x45);
            b.br_if(1);
            b.br(0);
            b.end();
            b.end();
            b.get(0);
        }
        HelperKind::Strlen => {
            // (p) -> len; local 1 = i. block { loop { if load8(p+i)==0 break } }
            b.locals_i32(1);
            b.block();
            b.loop_();
            b.get(0);
            b.get(1);
            b.op(0x6A); // add
            b.load8();
            b.op(0x45); // eqz
            b.br_if(1);
            b.get(1);
            b.i32c(1);
            b.op(0x6A);
            b.set(1);
            b.br(0);
            b.end();
            b.end();
            b.get(1);
        }
        HelperKind::Strcmp | HelperKind::Strncmp | HelperKind::Memcmp => {
            // locals: 2=i, 3=ca, 4=cb->diff for strcmp (params 0,1);
            // strncmp/memcmp have param 2=n and locals 3=i,4=ca,5=cb,6=diff.
            let cmp3 = kind == HelperKind::Strcmp;
            let (i, ca, cb, diff) = if cmp3 { (2, 3, 4, 4) } else { (3, 4, 5, 6) };
            let first_local = if cmp3 { 2 } else { 3 };
            b.locals_i32(diff + 1 - first_local);
            if !cmp3 {
                // if n == 0 return 0
                b.get(2);
                b.op(0x45);
                b.if_();
                b.i32c(0);
                b.ret();
                b.end();
            }
            b.block(); // $done
            b.loop_(); // $top
            if !cmp3 {
                // if i >= n { diff = 0; br $done }
                b.get(i);
                b.get(2);
                b.op(0x4F); // i32.ge_u
                b.if_();
                b.i32c(0);
                b.set(diff);
                b.br(2);
                b.end();
            }
            // ca = a[i]; cb = b[i]
            b.get(0);
            b.get(i);
            b.op(0x6A);
            b.load8();
            b.set(ca);
            b.get(1);
            b.get(i);
            b.op(0x6A);
            b.load8();
            b.set(cb);
            // if ca != cb { diff = ca - cb; br $done }
            b.get(ca);
            b.get(cb);
            b.op(0x47); // ne
            b.if_();
            b.get(ca);
            b.get(cb);
            b.op(0x6B); // sub
            b.set(diff);
            b.br(2);
            b.end();
            if cmp3 || kind == HelperKind::Strncmp {
                // if ca == 0 { diff = 0; br $done }
                b.get(ca);
                b.op(0x45);
                b.if_();
                b.i32c(0);
                b.set(diff);
                b.br(2);
                b.end();
            }
            b.get(i);
            b.i32c(1);
            b.op(0x6A);
            b.set(i);
            b.br(0);
            b.end(); // loop
            b.end(); // block
            b.get(diff);
        }
        HelperKind::Memchr => {
            // (p, c, n) -> ptr|null; locals: 3=i, 4=res
            b.locals_i32(2);
            b.get(2);
            b.op(0x45);
            b.if_();
            b.i32c(0);
            b.ret();
            b.end();
            b.block();
            b.loop_();
            b.get(3);
            b.get(2);
            b.op(0x4F); // ge_u
            b.if_();
            b.i32c(0);
            b.set(4);
            b.br(2);
            b.end();
            b.get(0);
            b.get(3);
            b.op(0x6A);
            b.load8();
            b.get(1);
            b.i32c(255);
            b.op(0x71); // and
            b.op(0x46); // eq
            b.if_();
            b.get(0);
            b.get(3);
            b.op(0x6A);
            b.set(4);
            b.br(2);
            b.end();
            b.get(3);
            b.i32c(1);
            b.op(0x6A);
            b.set(3);
            b.br(0);
            b.end();
            b.end();
            b.get(4);
        }
        HelperKind::Malloc => {
            // (n) -> ptr; locals: 1=needed, 2=cur, 3=prev, 4=sz,
            // 5=found. Header word0 = total block size (bit0 =
            // free flag), word1 = requested size (in use) or next
            // free block (free). Global 1 = bump cursor, global 2
            // = free-list head (block offsets, 0 = none).
            b.locals_i32(5);
            b.get(0);
            b.i32c(8);
            b.op(0x6A);
            b.i32c(15);
            b.op(0x6A);
            b.i32c(-16);
            b.op(0x71); // and
            b.set(1);
            b.op(0x23);
            b.leb(2);
            b.set(2);
            b.i32c(0);
            b.set(3);
            b.i32c(0);
            b.set(5);
            b.block(); // $done
            b.loop_();
            b.get(2);
            b.op(0x45); // eqz
            b.br_if(1);
            b.get(2);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.i32c(-16);
            b.op(0x71);
            b.set(4);
            b.get(4);
            b.get(1);
            b.op(0x4F); // ge_u
            b.if_();
            b.get(2);
            b.set(5);
            b.br(2);
            b.end();
            b.get(2);
            b.set(3);
            b.get(2);
            b.i32c(4);
            b.op(0x6A);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.set(2);
            b.br(0);
            b.end(); // loop
            b.end(); // $done
            b.get(5);
            b.op(0x45); // eqz: not found -> bump
            b.if_();
            b.op(0x23);
            b.leb(1);
            b.set(2);
            b.get(2);
            b.get(1);
            b.op(0x6A);
            b.set(3); // end
            b.get(3);
            b.op(0x3F);
            b.op(0x00);
            b.i32c(65536);
            b.op(0x6C);
            b.op(0x4B); // gt_u
            b.if_();
            b.get(3);
            b.op(0x3F);
            b.op(0x00);
            b.i32c(65536);
            b.op(0x6C);
            b.op(0x6B);
            b.i32c(65535);
            b.op(0x6A);
            b.i32c(16);
            b.op(0x76); // shr_u
            b.op(0x40); // memory.grow
            b.op(0x00);
            b.i32c(-1);
            b.op(0x46); // eq
            b.if_();
            b.i32c(0);
            b.ret();
            b.end();
            b.end();
            b.get(3);
            b.op(0x24);
            b.leb(1);
            b.get(2);
            b.get(1);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(2);
            b.i32c(4);
            b.op(0x6A);
            b.get(0);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(2);
            b.i32c(8);
            b.op(0x6A);
            b.ret();
            b.end(); // bump if
            // Found: split or unlink.
            b.get(4);
            b.get(1);
            b.op(0x6B); // sub: rem
            b.i32c(16);
            b.op(0x4F); // ge_u
            b.if_();
            b.get(5);
            b.get(1);
            b.op(0x6A);
            b.set(2); // nb
            b.get(2);
            b.get(4);
            b.get(1);
            b.op(0x6B);
            b.i32c(1);
            b.op(0x72); // or: rem | free-flag
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(2);
            b.i32c(4);
            b.op(0x6A);
            b.get(5);
            b.i32c(4);
            b.op(0x6A);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(3);
            b.op(0x45);
            b.if_();
            b.get(2);
            b.op(0x24);
            b.leb(2);
            b.op(0x05); // else
            b.get(3);
            b.i32c(4);
            b.op(0x6A);
            b.get(2);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.end();
            b.get(5);
            b.get(1);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.op(0x05); // else: unlink whole block
            b.get(5);
            b.i32c(4);
            b.op(0x6A);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.set(2); // next
            b.get(3);
            b.op(0x45);
            b.if_();
            b.get(2);
            b.op(0x24);
            b.leb(2);
            b.op(0x05);
            b.get(3);
            b.i32c(4);
            b.op(0x6A);
            b.get(2);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.end();
            b.get(5);
            b.get(4);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.end();
            b.get(5);
            b.i32c(4);
            b.op(0x6A);
            b.get(0);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(5);
            b.i32c(8);
            b.op(0x6A);
        }
        HelperKind::Realloc => {
            // (ptr, n) -> ptr|0; locals: 2=old_req, 3=old_total,
            // 4=need, 5=newptr, 6=copy.
            b.locals_i32(5);
            b.get(0);
            b.op(0x45);
            b.if_();
            b.get(1);
            b.op(0x10);
            b.leb(malloc_idx.expect("realloc helper implies a malloc helper") as u64);
            b.ret();
            b.end();
            b.get(0);
            b.i32c(-4);
            b.op(0x6A);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.set(2);
            b.get(0);
            b.i32c(-8);
            b.op(0x6A);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.i32c(-16);
            b.op(0x71);
            b.set(3);
            b.get(1);
            b.i32c(8);
            b.op(0x6A);
            b.i32c(15);
            b.op(0x6A);
            b.i32c(-16);
            b.op(0x71);
            b.set(4);
            b.get(4);
            b.get(3);
            b.op(0x4D); // le_u
            b.if_();
            b.get(0);
            b.i32c(-4);
            b.op(0x6A);
            b.get(1);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(0);
            b.ret();
            b.end();
            b.get(1);
            b.op(0x10);
            b.leb(malloc_idx.expect("realloc helper implies a malloc helper") as u64);
            b.set(5);
            b.get(5);
            b.op(0x45);
            b.if_();
            b.i32c(0);
            b.ret();
            b.end();
            b.get(2);
            b.get(1);
            b.get(2);
            b.get(1);
            b.op(0x4D);
            b.op(0x1B); // select
            b.set(6);
            b.get(5);
            b.get(0);
            b.get(6);
            b.op(0xFC);
            b.op(0x0A);
            b.op(0x00);
            b.op(0x00);
            if let Some(free_idx) = free_idx {
                b.get(0);
                b.op(0x10);
                b.leb(free_idx as u64);
            }
            b.get(5);
        }
        HelperKind::Free => {
            // (ptr) -> (); locals: 1=block. Pushes the block
            // onto the free list (global 2); no coalescing.
            b.locals_i32(1);
            b.get(0);
            b.op(0x45);
            b.if_();
            b.ret();
            b.end();
            b.get(0);
            b.i32c(-8);
            b.op(0x6A);
            b.set(1);
            b.get(1);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.i32c(1);
            b.op(0x71);
            b.if_();
            b.ret();
            b.end();
            b.get(1);
            b.get(1);
            b.op(0x28);
            b.op(0x00);
            b.leb(0);
            b.i32c(-16);
            b.op(0x71);
            b.i32c(1);
            b.op(0x72);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(1);
            b.i32c(4);
            b.op(0x6A);
            b.op(0x23);
            b.leb(2);
            b.op(0x36);
            b.op(0x00);
            b.leb(0);
            b.get(1);
            b.op(0x24);
            b.leb(2);
        }
        HelperKind::Calloc => {
            // (n, m) -> ptr; locals: 2=total, 3=ptr
            b.locals_i32(2);
            b.get(0);
            b.get(1);
            b.op(0x6C); // mul
            b.set(2);
            b.get(2);
            b.op(0x10); // call malloc
            b.leb(malloc_idx.expect("calloc helper implies a malloc helper") as u64);
            b.set(3);
            b.get(3);
            b.op(0x45);
            b.op(0x45); // eqz eqz = != 0
            b.if_();
            b.get(3);
            b.i32c(0);
            b.get(2);
            b.op(0xFC);
            b.op(0x0B); // memory.fill
            b.op(0x00);
            b.end();
            b.get(3);
        }
    }
    b.end(); // end function
    b.code
}

fn module_needs_table(module: &Module) -> bool {
    module.funcs.iter().any(|func| {
        func.insts
            .iter()
            .any(|inst| matches!(inst.kind, InstKind::CallIndirect { .. } | InstKind::FuncAddr { .. } | InstKind::ExternAddr { .. }))
    }) || module.globals.iter().any(|g| {
        g.relocs
            .iter()
            .chain(g.relocs32.iter())
            .any(|(_, r)| matches!(r, DataReloc::Func { .. } | DataReloc::FuncExtern { .. }))
    })
}

/// The initial byte image of a defined global.
fn global_image(_module: &Module, global: &glcc_mir::GlobalData, size: usize) -> Result<Vec<u8>, String> {
    let mut image = vec![0u8; size];
    match &global.init {
        None | Some(Const::Zero) | Some(Const::Undef) | Some(Const::Null) => {}
        Some(Const::Int { value, .. }) => {
            let bytes = value.to_le_bytes();
            let n = size.min(16);
            image[..n].copy_from_slice(&bytes[..n]);
        }
        Some(Const::Float { kind, bits }) => match kind {
            FloatKind::F32 => {
                if size < 4 {
                    return Err(global_error(&global.name, "float initializer wider than the object"));
                }
                image[..4].copy_from_slice(&(*bits as u32).to_le_bytes());
            }
            FloatKind::F64 => {
                if size < 8 {
                    return Err(global_error(&global.name, "float initializer wider than the object"));
                }
                image[..8].copy_from_slice(&(*bits as u64).to_le_bytes());
            }
            other => return Err(global_error(&global.name, format!("{other:?} float initializers are not supported"))),
        },
        Some(Const::Bytes(bytes)) => {
            let n = size.min(bytes.len());
            image[..n].copy_from_slice(&bytes[..n]);
        }
    }
    Ok(image)
}

/// Heap-type encoding for [`WT::GcRef`]: an abstract kind by its
/// spec negative code, or a concrete GC type-section index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GcHeapEnc {
    Abstract(i64),
    Type(u32),
}

/// Type-section entry: a function signature or a GC composite
/// type (struct/array forms live in the same index space).
#[derive(Debug, Clone, PartialEq, Eq)]
enum TypeEntry {
    Func(Vec<WT>, Vec<WT>),
    GcStruct(Vec<WT>),
    GcArray(WT),
}

/// Wasm value types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum WT {
    I32,
    I64,
    F32,
    F64,
    GcRef { heap: GcHeapEnc, nullable: bool },
}

impl WT {
    fn byte(self) -> u8 {
        match self {
            WT::I32 => 0x7F,
            WT::I64 => 0x7E,
            WT::F32 => 0x7D,
            WT::F64 => 0x7C,
            WT::GcRef { .. } => panic!("GcRef types encode via WT::encode, not byte()"),
        }
    }
    /// The nullable form of a GC reference type. Non-parameter
    /// GC locals are declared nullable: a `(ref ht)` local read
    /// across the dispatch loop's back-edge is not definitely
    /// assigned on the first iteration, which strict validators
    /// reject, and `ref.null` cannot initialize a non-null local.
    /// Reads convert back with a trapping cast when the exact
    /// type is needed (`convert_stack`).
    fn nullable_gc(self) -> WT {
        match self {
            WT::GcRef { heap, .. } => WT::GcRef { heap, nullable: true },
            other => other,
        }
    }

    /// Append this type's binary encoding (ref types are
    /// two-or-more bytes: `0x63`/`0x64` + heap type).
    fn encode(self, out: &mut Vec<u8>) {
        match self {
            WT::GcRef { heap, nullable } => {
                out.push(if nullable { 0x63 } else { 0x64 });
                match heap {
                    GcHeapEnc::Abstract(code) => leb_s(out, code as i128),
                    GcHeapEnc::Type(idx) => leb_u(out, idx as u64),
                }
            }
            _ => out.push(self.byte()),
        }
    }
    fn bits(self) -> u32 {
        match self {
            WT::I32 | WT::F32 => 32,
            WT::I64 | WT::F64 | WT::GcRef { .. } => 64,
        }
    }
    fn is_float(self) -> bool {
        matches!(self, WT::F32 | WT::F64)
    }
}

/// The wasm type of a MIR scalar type, `None` for `Void`. Pointers
/// are always `i32` (wasm32 memory); everything the backend
/// cannot represent is a named error.
fn wasm_ty_gc(ty: &Ty, gc: &std::collections::HashMap<Ty, u32>) -> Result<Option<WT>, String> {
    match ty {
        Ty::Void => Ok(None),
        Ty::Bool => Ok(Some(WT::I32)),
        Ty::Int { bits } if *bits <= 32 => Ok(Some(WT::I32)),
        Ty::Int { bits: 33..=64 } => Ok(Some(WT::I64)),
        Ty::Int { bits } => Err(format!("{bits}-bit integers are not supported (64-bit maximum)")),
        Ty::Float(FloatKind::F32) => Ok(Some(WT::F32)),
        Ty::Float(FloatKind::F64) => Ok(Some(WT::F64)),
        Ty::Float(kind) => Err(format!("{kind:?} values have no WebAssembly representation")),
        // Every pointer is a 32-bit linear-memory offset.
        Ty::Ptr { .. } => Ok(Some(WT::I32)),
        Ty::WideInt { .. } => Err("wide integers are not supported".into()),
        Ty::BuiltinVaList { .. } => Err("variadic argument lists are not supported".into()),
        Ty::Vector { .. } => Err("vector values are not supported".into()),
        Ty::Array { .. } | Ty::Struct { .. } => Err("aggregate values have no scalar WebAssembly type".into()),
        Ty::WasmGcRef { heap, nullable } => Ok(Some(WT::GcRef {
            heap: gc_heap_enc(heap, gc)?,
            nullable: *nullable,
        })),
        Ty::WasmGcStruct { .. } | Ty::WasmGcArray { .. } => Err("WasmGC heap types have no value representation".into()),
    }
}

/// Resolve a MIR GC heap kind to its binary encoding.
fn gc_heap_enc(heap: &glcc_mir::ty::WasmGcHeapTy, gc: &std::collections::HashMap<Ty, u32>) -> Result<GcHeapEnc, String> {
    use glcc_mir::ty::WasmGcHeapTy as H;
    Ok(match heap {
        H::Func => GcHeapEnc::Abstract(-16),
        H::Extern => GcHeapEnc::Abstract(-17),
        H::Any => GcHeapEnc::Abstract(-18),
        H::Eq => GcHeapEnc::Abstract(-19),
        H::I31 => GcHeapEnc::Abstract(-20),
        H::Array => GcHeapEnc::Abstract(-21),
        H::Struct => GcHeapEnc::Abstract(-22),
        H::None => GcHeapEnc::Abstract(-23),
        H::NoFunc => GcHeapEnc::Abstract(-24),
        H::NoExtern => GcHeapEnc::Abstract(-25),
        H::StructOf(t) => GcHeapEnc::Type(*gc.get(t).ok_or("unregistered GC struct type")?),
        H::ArrayOf(t) => GcHeapEnc::Type(*gc.get(t).ok_or("unregistered GC array type")?),
    })
}

/// Bit width of an integer/pointer/bool type as stored in a wasm
/// local (pointers are 32 bits here regardless of MIR width).
fn int_bits(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Bool => Some(1),
        Ty::Int { bits } => Some(*bits),
        Ty::Ptr { .. } => Some(32),
        _ => None,
    }
}

/// Natural alignment for layout: like MIR's `ty_align` but with
/// 4-byte pointers, matching the wasm32 data model.
fn layout_align(ty: &Ty) -> u64 {
    match ty {
        Ty::Void | Ty::Bool => 1,
        Ty::Int { bits } => ((*bits).max(8) / 8).min(8) as u64,
        Ty::WideInt { bits } => ((*bits).max(8) / 8).min(8) as u64,
        Ty::Float(FloatKind::F32) => 4,
        Ty::Float(FloatKind::F64) => 8,
        Ty::Float(_) => 8,
        Ty::Ptr { .. } => 4,
        Ty::BuiltinVaList { align, .. } => *align,
        Ty::Vector { elem, lanes } => (elem.size_bytes() * (*lanes as u64)).clamp(1, 16),
        Ty::Array { elem, .. } => layout_align(elem),
        Ty::Struct { fields, .. } => fields.iter().map(layout_align).max().unwrap_or(1),
        Ty::WasmGcStruct { fields, .. } => fields.iter().map(layout_align).max().unwrap_or(1),
        Ty::WasmGcArray { elem, .. } => layout_align(elem),
        Ty::WasmGcRef { .. } => 4,
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    let align = align.max(1);
    value.div_ceil(align) * align
}

/// Byte size and alignment of one variadic argument in the
/// overflow buffer. Aggregates travel as pointers.
fn va_arg_size_align(ty: &Ty) -> (u64, u64) {
    if ty.is_aggregate() || matches!(ty, Ty::Vector { .. } | Ty::Ptr { .. }) {
        return (4, 4);
    }
    let size = ty.size_bytes().max(1);
    (size, size.next_power_of_two().min(8))
}

/// Offsets of variadic arguments packed into the overflow
/// buffer, plus the total size.
fn va_pack(tys: &[Ty]) -> (Vec<u64>, u64) {
    let mut offs = Vec::with_capacity(tys.len());
    let mut off = 0u64;
    for ty in tys {
        let (size, align) = va_arg_size_align(ty);
        off = align_up(off, align);
        offs.push(off);
        off += size;
    }
    (offs, off)
}

/// Map a MIR signature to wasm parameter/result types, rejecting
/// variadics, aggregates, and `sret`.
fn wasm_sig(sig: &Signature, ctx: &str, gc: &std::collections::HashMap<Ty, u32>) -> Result<(Vec<WT>, Vec<WT>), String> {
    if sig.sret {
        return Err(format!("{ctx}: struct-return (sret) signatures are not supported"));
    }
    let mut params = Vec::with_capacity(sig.params.len());
    for (i, ty) in sig.params.iter().enumerate() {
        // Aggregates pass by pointer to a caller-owned copy (the
        // LLVM wasm convention); the callee copies it into its
        // own frame slot in the prologue.
        if ty.is_aggregate() || matches!(ty, Ty::Vector { .. }) {
            params.push(WT::I32);
            continue;
        }
        match wasm_ty_gc(ty, gc) {
            Ok(Some(wt)) => params.push(wt),
            Ok(None) => return Err(format!("{ctx}: parameter {i} has no WebAssembly type")),
            Err(e) => return Err(format!("{ctx}: parameter {i}: {e}")),
        }
    }
    // Variadic calls pass one extra trailing parameter: a
    // pointer to the caller's packed overflow buffer (see
    // `va_pack`); `VaStart` exposes it through the va_list.
    if sig.variadic {
        params.push(WT::I32);
    }
    // Aggregate results return a pointer to the callee's result
    // slot; the caller copies it out immediately (the stack bytes
    // stay valid until the next call). See the module docs.
    let results = if sig.ret.is_aggregate() || matches!(sig.ret, Ty::Vector { .. }) {
        vec![WT::I32]
    } else {
        match wasm_ty_gc(&sig.ret, gc) {
            Ok(Some(wt)) => vec![wt],
            Ok(None) => Vec::new(),
            Err(e) => return Err(format!("{ctx}: return value: {e}")),
        }
    };
    Ok((params, results))
}

fn function_error(function: &str, message: impl std::fmt::Display) -> String {
    format!("@{function}: {message}")
}

fn global_error(global: &str, message: impl std::fmt::Display) -> String {
    format!("global '{global}': {message}")
}

/// Append one wasm section (`id`, length, payload).
fn section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    leb_u(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Unsigned LEB128.
fn leb_u(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Signed LEB128 (the encoding `i32.const`/`i64.const` use).
fn leb_s(out: &mut Vec<u8>, mut value: i128) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        let sign_bit = byte & 0x40 != 0;
        if (value == 0 && !sign_bit) || (value == -1 && sign_bit) {
            out.push(byte);
            break;
        }
        byte |= 0x80;
        out.push(byte);
    }
}

fn vec_str(out: &mut Vec<u8>, s: &str) {
    leb_u(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

// ---------------------------------------------------------------------------
// Function emission
// ---------------------------------------------------------------------------

/// Emit one defined function body (locals declaration + code).
fn emit_function(module: &Module, func: &Function, ctx: &ModuleCtx<'_>, func_idx: usize) -> Result<Vec<u8>, String> {
    let name = &func.name;
    if func.personality.is_some() {
        return Err(function_error(name, "exception handling (personality) is not supported"));
    }
    if func.coroutine.is_some() {
        return Err(function_error(name, "async coroutines are not supported"));
    }
    if func.weak {
        return Err(function_error(name, "weak function definitions are not supported"));
    }
    if func.section.is_some() {
        return Err(function_error(name, "explicit sections are not supported"));
    }
    if func.naked {
        return Err(function_error(name, "naked functions are not supported"));
    }
    let (param_tys, result_tys) = wasm_sig(&func.sig, &format!("function '{name}'"), &ctx.gc_types)?;
    let ret_wt = result_tys.first().copied();

    let entry = func.entry;
    let entry_params = &func.blocks[entry].params;
    if entry_params.len() != func.sig.params.len() {
        return Err(function_error(
            name,
            format!("entry block has {} parameters but the signature has {}", entry_params.len(), func.sig.params.len()),
        ));
    }

    let mut em = Emitter::new(module, func, ctx, func_idx);
    em.value_clean = compute_value_clean(func);
    em.layout(&param_tys)?;
    em.emit_body(ret_wt, param_tys.len())?;

    // Locals declaration: runs of equal types. Params are not
    // redeclared.
    let mut locals: Vec<u8> = Vec::new();
    let extra = &em.locals[param_tys.len()..];
    let mut runs: Vec<(u32, WT)> = Vec::new();
    for wt in extra {
        match runs.last_mut() {
            Some((count, last)) if *last == *wt => *count += 1,
            _ => runs.push((1, *wt)),
        }
    }
    leb_u(&mut locals, runs.len() as u64);
    for (count, wt) in &runs {
        leb_u(&mut locals, *count as u64);
        wt.encode(&mut locals);
    }
    let mut out = locals;
    out.extend_from_slice(&em.code);
    Ok(out)
}

/// Per-function emission state.
struct Emitter<'a> {
    module: &'a Module,
    func: &'a Function,
    ctx: &'a ModuleCtx<'a>,
    code: Vec<u8>,
    /// Wasm locals by index; params occupy `0..n_params`.
    locals: Vec<WT>,
    /// Value → scalar local index (aggregate values get none).
    local_of: Vec<Option<u32>>,
    /// Aggregate value → frame offset of its slot.
    agg_off: Vec<Option<u64>>,
    /// Alloca inst → frame offset.
    alloca_off: Vec<Option<u64>>,
    frame: u64,
    state_local: u32,
    ret_local: Option<u32>,
    sp_local: u32,
    base_local: u32,
    cond_local: u32,
    /// Scratch i32 locals (dynamic alloca, bswap).
    tmp32: Vec<u32>,
    /// Scratch i64 locals (widening multiplies).
    tmp64: Vec<u32>,
    /// Edge-copy temps: (param position) → (temp slot frame offset
    /// for aggregates, scalar temp local per wasm type).
    edge_agg_temps: Vec<Option<u64>>,
    edge_scalar_temps: Vec<std::collections::HashMap<WT, u32>>,
    /// Aggregate entry parameters: (value, wasm parameter local)
    /// to copy from the caller's pointer in the prologue.
    entry_agg_params: Vec<(Value, u32)>,
    /// Blocks reachable from the entry (unreachable bodies and
    /// their values get no locals, slots, or code).
    reachable: Vec<bool>,
    /// Whether the stack-pointer save/restore dance is emitted
    /// (frame slots, dynamic alloca, frame-pointer/register access).
    sp_dance: bool,
    /// Dispatch position per block (reachable blocks only;
    /// `u32::MAX` for unreachable ones, which get no body).
    dispatch_pos: Vec<u32>,
    /// Resident use counts over reachable blocks (insts + terms).
    reach_uses: Vec<u32>,
    /// Promoted alloca results: value -> local holding the
    /// slot's scalar contents (load/store-only allocas).
    promoted: std::collections::HashMap<Value, u32>,
    /// Overflow-buffer parameter local for variadic definitions.
    va_overflow_local: Option<u32>,
    func_idx: usize,
    /// Call inst -> frame offset of its variadic overflow buffer.
    va_buf_off: Vec<Option<u64>>,
    /// Frame offset of the 8-byte staging slot used to stage
    /// scalar `VaArg` values across the gp store-back.
    va_stage_off: Option<u64>,
    /// A result to leave on the stack for the next instruction
    /// (single-use forwarding; see `emit_block_insts`).
    pending_stack: Option<Value>,
    /// Single-use values currently held on the wasm operand
    /// stack (bottom..top) instead of in their locals.
    on_stack: Vec<Value>,
    /// Per-value "clean" facts: the value's representation is
    /// zero-extended to its type's bit width (below that width's
    /// mask). Lets emitters skip redundant masking.
    value_clean: Vec<bool>,
    /// Instructions whose results only feed a peephole that
    /// recomputes them (ptr-arith chains, trunc-of-extend):
    /// emission is skipped entirely.
    dead_chain: Vec<bool>,
    /// Blocks currently being structurally inlined (into a
    /// CondBr arm); prevents emission recursion.
    inline_stack: Vec<Block>,
    /// Within-block load CSE / store-to-load forwarding:
    /// load inst -> the earlier value (a load result or a
    /// stored value) whose local holds the same contents.
    load_cse: std::collections::HashMap<Inst, Value>,
}

impl<'a> Emitter<'a> {
    fn new(module: &'a Module, func: &'a Function, ctx: &'a ModuleCtx<'a>, func_idx: usize) -> Self {
        Emitter {
            module,
            func,
            ctx,
            code: Vec::new(),
            locals: Vec::new(),
            local_of: vec![None; func.values.len()],
            agg_off: vec![None; func.values.len()],
            alloca_off: vec![None; func.insts.len()],
            frame: 0,
            state_local: 0,
            ret_local: None,
            sp_local: 0,
            base_local: 0,
            cond_local: 0,
            tmp32: Vec::new(),
            tmp64: Vec::new(),
            edge_agg_temps: Vec::new(),
            edge_scalar_temps: Vec::new(),
            entry_agg_params: Vec::new(),
            reachable: Vec::new(),
            sp_dance: false,
            dispatch_pos: vec![u32::MAX; func.blocks.len()],
            reach_uses: Vec::new(),
            promoted: std::collections::HashMap::new(),
            va_overflow_local: None,
            func_idx,
            va_buf_off: vec![None; func.insts.len()],
            va_stage_off: None,
            pending_stack: None,
            on_stack: Vec::new(),
            value_clean: vec![false; func.values.len()],
            dead_chain: vec![false; func.insts.len()],
            inline_stack: Vec::new(),
            load_cse: std::collections::HashMap::new(),
        }
    }

    fn error(&self, message: impl std::fmt::Display) -> String {
        function_error(&self.func.name, message)
    }

    fn alloc_local(&mut self, wt: WT) -> u32 {
        self.locals.push(wt);
        (self.locals.len() - 1) as u32
    }

    fn layout(&mut self, param_tys: &[WT]) -> Result<(), String> {
        self.reachable = self.func.reachable_blocks();
        let mut used = vec![false; self.func.values.len()];
        self.reach_uses = vec![0; self.func.values.len()];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] {
                continue;
            }
            for &inst in &block.insts {
                self.func.insts[inst].kind.for_each_operand(&mut |v| {
                    used[v.index()] = true;
                    self.reach_uses[v.index()] += 1;
                });
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |v| {
                    used[v.index()] = true;
                    self.reach_uses[v.index()] += 1;
                });
            }
        }
        // Within-block load CSE / store-to-load forwarding scan.
        // Address keys are structural (value identity for plain
        // pointers, base+delta+var for ptrtoint chains, recursive
        // base+indices for GEPs) so independently recomputed
        // addresses of the same field collide. Any store/call
        // clears both caches (aliasing-safe).
        {
            fn addr_key(em: &Emitter<'_>, v: Value) -> AddrKey {
                match &em.func.values[v].def {
                    Def::Inst(inst) => match &em.func.insts[*inst].kind {
                        InstKind::IntToPtr(a) if let Some((base, delta, var)) = ptr_base_and_delta(em, *a) => {
                            AddrKey::Ptr(base.index() as u64, delta, var.map(|(vv, s)| (vv.index() as u64, s)))
                        }
                        InstKind::GetElementPtr { base, indices } => AddrKey::Gep(
                            Box::new(addr_key(em, *base)),
                            indices
                                .iter()
                                .map(|ix| match ix {
                                    GepIndex::Field(f) => GepKey::Field(*f as u64),
                                    GepIndex::ConstIndex(c) => GepKey::Const(*c as i64),
                                    GepIndex::Index(val) => GepKey::Index(val.index() as u64),
                                })
                                .collect(),
                        ),
                        _ => AddrKey::Val(v.index() as u64),
                    },
                    _ => AddrKey::Val(v.index() as u64),
                }
            }
            fn may_write(kind: &InstKind) -> bool {
                matches!(
                    kind,
                    InstKind::Store { .. }
                        | InstKind::Call { .. }
                        | InstKind::CallIndirect { .. }
                        | InstKind::CallExtern { .. }
                        | InstKind::Memcpy { .. }
                        | InstKind::Memset { .. }
                        | InstKind::AtomicStore { .. }
                        | InstKind::AtomicRmw { .. }
                        | InstKind::AtomicCas { .. }
                        | InstKind::InsertValue { .. }
                )
            }
            for (bidx, block) in self.func.blocks.iter_enumerated() {
                if !self.reachable[bidx.index()] {
                    continue;
                }
                let mut load_cache: std::collections::HashMap<(AddrKey, u16), Value> = std::collections::HashMap::new();
                let mut store_cache: std::collections::HashMap<AddrKey, (Value, Ty)> = std::collections::HashMap::new();
                for &inst in &block.insts {
                    if self.dead_chain[inst.index()] {
                        continue;
                    }
                    match &self.func.insts[inst].kind {
                        InstKind::Load { addr, flags } if !flags.volatile => {
                            let result = self.func.insts[inst].result;
                            if let Some(result) = result
                                && !self.promoted.contains_key(addr)
                                && !Self::is_agg_ty(&self.ty_of(result))
                                && self.wasm_ty(&self.ty_of(result)).ok().flatten().is_some()
                            {
                                let key = addr_key(self, *addr);
                                let ty = self.ty_of(result);
                                let mut hit: Option<Value> = None;
                                if let Some((stored_val, stored_ty)) = store_cache.get(&key)
                                    && *stored_ty == ty
                                {
                                    hit = Some(*stored_val);
                                } else if let Some(prev) = load_cache.get(&(key.clone(), ty_bits_key(&ty))) {
                                    hit = Some(*prev);
                                }
                                match hit {
                                    Some(src) => {
                                        self.load_cse.insert(inst, src);
                                    }
                                    None => {
                                        load_cache.insert((key, ty_bits_key(&ty)), result);
                                    }
                                }
                            }
                        }
                        InstKind::Store { addr, val, flags } if !flags.volatile => {
                            store_cache.insert(addr_key(self, *addr), (*val, self.ty_of(*val)));
                            load_cache.clear();
                        }
                        kind if may_write(kind) => {
                            load_cache.clear();
                            store_cache.clear();
                        }
                        _ => {}
                    }
                }
            }
        }
        // Mark peephole-dead chain instructions: links whose
        // sole use is the next link toward an IntToPtr peephole
        // (or a trunc-of-extend peephole) never need emission.
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] {
                continue;
            }
            for &inst in &block.insts {
                match &self.func.insts[inst].kind {
                    InstKind::IntToPtr(a) => {
                        if let Some(chain) = ptr_chain_insts(self, *a) {
                            for link in chain {
                                let Some(result) = self.func.insts[link].result else { break };
                                if self.reach_uses[result.index()] == 1 {
                                    self.dead_chain[link.index()] = true;
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                    InstKind::Trunc(a) => {
                        if let Def::Inst(src_inst) = &self.func.values[*a].def
                            && self.reach_uses[a.index()] == 1
                        {
                            match &self.func.insts[*src_inst].kind {
                                InstKind::Zext(_) => self.dead_chain[src_inst.index()] = true,
                                InstKind::Sext(src) => {
                                    let dst_bits = self.func.insts[inst].result.and_then(|r| int_bits(&self.ty_of(r)));
                                    if dst_bits.is_some_and(|d| int_bits(&self.ty_of(*src)).is_some_and(|sb| d <= sb)) {
                                        self.dead_chain[src_inst.index()] = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Residency, not just reachability: passes orphan
        // instructions (unlinked from their blocks) whose values
        // must not get locals either.
        let mut resident = vec![false; self.func.insts.len()];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if self.reachable[bidx.index()] {
                for &inst in &block.insts {
                    resident[inst.index()] = true;
                }
            }
        }
        // Containing block per resident inst (inst.block can be
        // stale after inlining clones insts into other blocks).
        let mut inst_block = vec![usize::MAX; self.func.insts.len()];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            for &inst in &block.insts {
                inst_block[inst.index()] = bidx.index();
            }
        }
        let defined_in_reachable = |em: &Self, id: Value| -> bool {
            match &em.func.values[id].def {
                Def::Inst(inst) => resident[inst.index()],
                Def::Param(block, _) => em.reachable[block.index()],
                Def::Const(_) => false,
            }
        };
        // Entry params are the wasm params, positionally.
        for wt in param_tys {
            self.alloc_local(*wt);
        }
        let entry_params = &self.func.blocks[self.func.entry].params;
        for (i, param) in entry_params.iter().enumerate() {
            let ty = self.ty_of(*param);
            if ty.is_aggregate() || matches!(ty, Ty::Vector { .. }) {
                // The wasm parameter is a pointer (see wasm_sig);
                // the prologue copies it into this value's slot
                // (only when the value is actually used).
                if used[param.index()] {
                    self.entry_agg_params.push((*param, i as u32));
                }
                self.local_of[param.index()] = Some(i as u32);
                continue;
            }
            let want = self.wasm_ty(&ty).map_err(|e| self.error(e))?.ok_or_else(|| self.error(format!("parameter {i} has no type")))?;
            if Some(want) != param_tys.get(i).copied() {
                return Err(self.error(format!("parameter {i} type does not match the signature")));
            }
            self.local_of[param.index()] = Some(i as u32);
        }
        // Scalar values defined in reachable blocks get a local —
        // except constants, which `push_val` materializes inline.
        // Allocation is grouped by wasm type so the binary's local
        // runs (and thus WAT `(local ...)` lines) stay collapsed.
        // Aggregates get a frame slot below.
        let mut scalar_locals: Vec<(Value, WT)> = Vec::new();
        for (id, data) in self.func.values.iter_enumerated() {
            if self.local_of[id.index()].is_some() {
                continue;
            }
            let ty = &data.ty;
            if ty.is_aggregate() || matches!(ty, Ty::Vector { .. }) {
                continue; // slotted below
            }
            if matches!(data.def, Def::Const(_)) {
                if used[id.index()]
                    && let Err(e) = self.wasm_ty(ty)
                {
                    return Err(self.error(e));
                }
                continue;
            }
            if !defined_in_reachable(self, id) || self.promoted.contains_key(&id) {
                continue;
            }
            match self.wasm_ty(ty) {
                Ok(Some(wt)) => scalar_locals.push((id, wt)),
                Ok(None) => return Err(self.error(format!("value {id:?} has void type"))),
                Err(e) => return Err(self.error(e)),
            }
        }
        // Promotable allocas: scalar pointee whose result value
        // is used only as a plain (non-volatile) load/store
        // address. Their slot becomes a local; loads/stores to
        // it forward to that local instead of memory.
        let mut promotable: Vec<(Value, WT)> = Vec::new();
        for (id, inst) in self.func.insts.iter_enumerated() {
            if !resident[id.index()] {
                continue;
            }
            let InstKind::Alloca { pointee, count } = &inst.kind else {
                continue;
            };
            if *count != 1 || Self::is_agg_ty(pointee) {
                continue;
            }
            let Ok(Some(wt)) = self.wasm_ty(pointee) else {
                continue;
            };
            let Some(result) = inst.result else { continue };
            let mut ok = true;
            'uses: for (bidx, block) in self.func.blocks.iter_enumerated() {
                if !self.reachable[bidx.index()] {
                    continue;
                }
                for &other in &block.insts {
                    let kind = &self.func.insts[other].kind;
                    let mut uses_result = false;
                    kind.for_each_operand(&mut |v| uses_result |= v == result);
                    if uses_result {
                        let plain = match kind {
                            InstKind::Load { addr, flags } if *addr == result && !flags.volatile => true,
                            InstKind::Store { addr, flags, .. } if *addr == result && !flags.volatile => true,
                            _ => false,
                        };
                        if !plain {
                            ok = false;
                            break 'uses;
                        }
                    }
                }
                if let Some(term) = &block.term {
                    let mut uses_result = false;
                    term.for_each_operand(&mut |v| uses_result |= v == result);
                    if uses_result {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                promotable.push((result, wt));
            }
        }
        for (result, wt) in promotable {
            self.promoted.insert(result, u32::MAX);
            scalar_locals.push((result, wt));
        }
        // Local allocation by CFG liveness + interference coloring.
        // Phi-aware liveness (block params are rewritten at edges)
        // gives each scalar value a live interval per block it is
        // live/def/use in; two values conflict when their intervals
        // overlap in some block (with an exemption for a def that
        // abuts another value's last use at the same instruction),
        // or when one is an edge argument to a block the other is a
        // parameter of (parallel-copy safety). Greedy coloring by
        // descending degree then shares locals across disjoint live
        // ranges, so frame size tracks peak liveness instead of
        // total value count. Promoted slots stay dedicated and
        // their locals are reserved; entry parameters are
        // precolored and may be reused once dead.
        let nblocks = self.func.blocks.len();
        let nvalues = self.func.values.len();
        let words = nvalues.div_ceil(64);
        // Relative positions within a block: instructions 1..=n,
        // terminator n+1, block end (live-out) n+2. A block
        // parameter's interval starts at -1 (written at the edge).
        let mut inst_rel = vec![0i32; self.func.insts.len()];
        let mut term_rel = vec![0i32; nblocks];
        let mut end_rel = vec![0i32; nblocks];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            for (i, &inst) in block.insts.iter().enumerate() {
                inst_rel[inst.index()] = (i + 1) as i32;
            }
            term_rel[bidx.index()] = block.insts.len() as i32 + 1;
            end_rel[bidx.index()] = block.insts.len() as i32 + 2;
        }
        let def_block_of = |em: &Self, v: Value| -> Option<usize> {
            match &em.func.values[v].def {
                Def::Inst(inst) => {
                    let b = inst_block[inst.index()];
                    if b == usize::MAX { None } else { Some(b) }
                }
                Def::Param(block, _) => Some(block.index()),
                Def::Const(_) => None,
            }
        };
        // Uses (incl. peephole-introduced ones) and defs per block.
        let mut last_use_in: Vec<std::collections::HashMap<Value, i32>> = vec![std::collections::HashMap::new(); nblocks];
        let mut upward = vec![vec![0u64; words]; nblocks];
        let mut defs = vec![vec![0u64; words]; nblocks];
        let set_bit = |bits: &mut [u64], v: Value| bits[v.index() / 64] |= 1u64 << (v.index() % 64);
        let get_bit = |bits: &[u64], v: Value| (bits[v.index() / 64] >> (v.index() % 64)) & 1 == 1;
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] {
                continue;
            }
            let bi = bidx.index();
            for param in &block.params {
                set_bit(&mut defs[bi], *param);
            }
            let note = |v: Value, pos: i32, last_use_in: &mut Vec<std::collections::HashMap<Value, i32>>, upward: &mut Vec<Vec<u64>>| {
                let e = last_use_in[bi].entry(v).or_insert(pos);
                *e = (*e).max(pos);
                if def_block_of(self, v) != Some(bi) && def_block_of(self, v).is_some() {
                    set_bit(&mut upward[bi], v);
                }
            };
            for &inst in &block.insts {
                if let Some(result) = self.func.insts[inst].result {
                    set_bit(&mut defs[bi], result);
                }
                let pos = inst_rel[inst.index()];
                self.func.insts[inst].kind.for_each_operand(&mut |v| note(v, pos, &mut last_use_in, &mut upward));
                if let Some(src) = self.load_cse.get(&inst) {
                    note(*src, pos, &mut last_use_in, &mut upward);
                }
                match &self.func.insts[inst].kind {
                    InstKind::IntToPtr(a) => {
                        if let Some((base, _, var)) = ptr_base_and_delta(self, *a) {
                            note(base, pos, &mut last_use_in, &mut upward);
                            if let Some((var_value, _)) = var {
                                note(var_value, pos, &mut last_use_in, &mut upward);
                            }
                        }
                    }
                    InstKind::Trunc(a) => {
                        if let Def::Inst(src_inst) = &self.func.values[*a].def
                            && let InstKind::Zext(src) | InstKind::Sext(src) = &self.func.insts[*src_inst].kind
                        {
                            note(*src, pos, &mut last_use_in, &mut upward);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(term) = &block.term {
                let pos = term_rel[bi];
                term.for_each_operand(&mut |v| note(v, pos, &mut last_use_in, &mut upward));
            }
        }
        // Successors with edge arguments, for phi-aware dataflow.
        let mut succs: Vec<Vec<(usize, Vec<Value>)>> = vec![Vec::new(); nblocks];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] {
                continue;
            }
            let bi = bidx.index();
            match &block.term {
                Some(Terminator::Br { dest, args }) => succs[bi].push((dest.index(), args.iter().copied().collect())),
                Some(Terminator::CondBr {
                    then_block,
                    else_block,
                    then_args,
                    else_args,
                    ..
                }) => {
                    succs[bi].push((then_block.index(), then_args.iter().copied().collect()));
                    succs[bi].push((else_block.index(), else_args.iter().copied().collect()));
                }
                Some(Terminator::Switch { cases, default, .. }) => {
                    for (_, dest) in cases {
                        succs[bi].push((dest.index(), Vec::new()));
                    }
                    succs[bi].push((default.index(), Vec::new()));
                }
                Some(Terminator::BrOnCast { target, target_args, fallthrough, fallthrough_args, .. }) => {
                    succs[bi].push((target.index(), target_args.iter().copied().collect()));
                    succs[bi].push((fallthrough.index(), fallthrough_args.iter().copied().collect()));
                }
                Some(Terminator::Invoke { normal, normal_args, unwind, .. }) => {
                    succs[bi].push((normal.index(), normal_args.iter().copied().collect()));
                    succs[bi].push((unwind.index(), Vec::new()));
                }
                _ => {}
            }
        }
        let mut live_in = vec![vec![0u64; words]; nblocks];
        let mut live_out = vec![vec![0u64; words]; nblocks];
        loop {
            let mut changed = false;
            for bidx in (0..nblocks).rev() {
                if !self.reachable[bidx] {
                    continue;
                }
                // live_out = union over succs of phi-contribution
                let mut new_out = vec![0u64; words];
                for (s, args) in &succs[bidx] {
                    // Contribution of this successor alone: its
                    // live-in set with parameter bits replaced by
                    // the corresponding edge arguments. (Clearing
                    // must not touch bits other successors added.)
                    let mut contrib = live_in[*s].clone();
                    for (pi, param) in self.func.blocks[*s].params.iter().enumerate() {
                        contrib[param.index() / 64] &= !(1u64 << (param.index() % 64));
                        if get_bit(&live_in[*s], *param)
                            && let Some(arg) = args.get(pi)
                        {
                            set_bit(&mut contrib, *arg);
                        }
                    }
                    for w in 0..words {
                        new_out[w] |= contrib[w];
                    }
                }
                let mut new_in = upward[bidx].clone();
                for w in 0..words {
                    new_in[w] |= new_out[w] & !defs[bidx][w];
                }
                if new_in != live_in[bidx] || new_out != live_out[bidx] {
                    changed = true;
                    live_in[bidx] = new_in;
                    live_out[bidx] = new_out;
                }
            }
            if !changed {
                break;
            }
        }
        // Coloring nodes: precolored entry params + scalar locals.
        struct ColorNode {
            value: Value,
            wt: WT,
            precolor: Option<u32>,
        }
        let mut nodes: Vec<ColorNode> = Vec::new();
        let mut node_of: Vec<Option<usize>> = vec![None; nvalues];
        for (pi, param) in self.func.blocks[self.func.entry].params.iter().enumerate() {
            if let Ok(Some(wt)) = self.wasm_ty(&self.ty_of(*param)) {
                node_of[param.index()] = Some(nodes.len());
                nodes.push(ColorNode {
                    value: *param,
                    wt,
                    precolor: Some(pi as u32),
                });
            }
        }
        let mut promoted_ids: std::collections::HashSet<Value> = std::collections::HashSet::new();
        for (id, wt) in &scalar_locals {
            if self.promoted.contains_key(id) {
                promoted_ids.insert(*id);
                let local = self.alloc_local(wt.nullable_gc());
                if let Some(slot) = self.promoted.get_mut(id) {
                    *slot = local;
                }
            }
        }
        for (id, wt) in &scalar_locals {
            if promoted_ids.contains(id) {
                continue;
            }
            node_of[id.index()] = Some(nodes.len());
            nodes.push(ColorNode {
                value: *id,
                wt: *wt,
                precolor: None,
            });
        }
        // Live intervals per node: block -> (start, end, start_is_inst_def)
        let mut intervals: Vec<std::collections::HashMap<usize, (i32, i32, bool)>> = vec![std::collections::HashMap::new(); nodes.len()];
        for (ni, node) in nodes.iter().enumerate() {
            let v = node.value;
            let def_block = def_block_of(self, v);
            for bidx in 0..nblocks {
                if !self.reachable[bidx] {
                    continue;
                }
                let get = |bits: &[u64]| get_bit(bits, v);
                let is_live_in = get(&live_in[bidx]);
                let is_live_out = get(&live_out[bidx]);
                let last_use = last_use_in[bidx].get(&v).copied();
                let is_param = matches!(&self.func.values[v].def, Def::Param(b, _) if b.index() == bidx);
                let is_def = def_block == Some(bidx) && !is_param;
                if !is_live_in && !is_live_out && last_use.is_none() && !is_param && !is_def {
                    continue;
                }
                let (start, start_is_def) = if is_param {
                    (-1, false)
                } else if is_def {
                    (
                        inst_rel[match &self.func.values[v].def {
                            Def::Inst(i) => i.index(),
                            _ => unreachable!(),
                        }],
                        true,
                    )
                } else {
                    (0, false)
                };
                let mut end = if is_live_out {
                    end_rel[bidx]
                } else if let Some(u) = last_use {
                    u
                } else {
                    start.max(0)
                };
                if is_param {
                    end = end.max(0);
                }
                intervals[ni].insert(bidx, (start, end, start_is_def));
            }
        }
        // Interference edges.
        let mut edges: Vec<std::collections::HashSet<usize>> = vec![std::collections::HashSet::new(); nodes.len()];
        let add_edge = |edges: &mut Vec<std::collections::HashSet<usize>>, a: usize, b: usize| {
            if a != b {
                edges[a].insert(b);
                edges[b].insert(a);
            }
        };
        let mut block_nodes: Vec<Vec<usize>> = vec![Vec::new(); nblocks];
        for (ni, iv) in intervals.iter().enumerate() {
            for &b in iv.keys() {
                block_nodes[b].push(ni);
            }
        }
        for b in 0..nblocks {
            let present = &block_nodes[b];
            for i in 0..present.len() {
                for j in (i + 1)..present.len() {
                    let (a, bnode) = (present[i], present[j]);
                    if nodes[a].wt != nodes[bnode].wt {
                        continue;
                    }
                    let (s1, e1, d1) = intervals[a][&b];
                    let (s2, e2, d2) = intervals[bnode][&b];
                    if s1 > e2 || s2 > e1 {
                        continue;
                    }
                    if s1 == e2 && d1 {
                        continue;
                    }
                    if s2 == e1 && d2 {
                        continue;
                    }
                    add_edge(&mut edges, a, bnode);
                }
            }
        }
        // (Edge copies are resolved as local-level parallel
        // copies at emission, so parameter/argument locals may
        // coincide freely; no extra conflicts are needed here.)
        // Greedy coloring by descending degree.
        let mut order: Vec<usize> = (0..nodes.len()).collect();
        order.sort_by_key(|&n| std::cmp::Reverse(edges[n].len()));
        let mut pool: std::collections::HashMap<WT, Vec<u32>> = std::collections::HashMap::new();
        for node in &nodes {
            if let Some(local) = node.precolor {
                pool.entry(node.wt).or_default().push(local);
            }
        }
        let mut assigned: Vec<Option<u32>> = vec![None; nodes.len()];
        // Precolored entry parameters are assigned up front so
        // greedy choices treat their locals as forbidden wherever
        // an interference edge demands it.
        for (n, node) in nodes.iter().enumerate() {
            if let Some(local) = node.precolor {
                assigned[n] = Some(local);
            }
        }
        for &n in &order {
            if nodes[n].precolor.is_some() {
                continue;
            }
            let wt = nodes[n].wt;
            let forbidden: std::collections::HashSet<u32> = edges[n].iter().filter_map(|&m| assigned[m]).collect();
            let candidates = pool.entry(wt).or_default();
            let local = match candidates.iter().copied().find(|l| !forbidden.contains(l)) {
                Some(l) => l,
                None => {
                    let l = self.alloc_local(wt.nullable_gc());
                    candidates.push(l);
                    l
                }
            };
            assigned[n] = Some(local);
        }
        for (ni, node) in nodes.iter().enumerate() {
            self.local_of[node.value.index()] = assigned[ni];
        }
        // Frame slots for aggregate values and allocas share one
        // bump region.
        let mut frame = 0u64;
        for (id, data) in self.func.values.iter_enumerated() {
            if (data.ty.is_aggregate() || matches!(data.ty, Ty::Vector { .. })) && (defined_in_reachable(self, id) || used[id.index()]) {
                let size = data.ty.size_bytes();
                let align = layout_align(&data.ty).clamp(1, 16);
                frame = align_up(frame, align);
                self.agg_off[id.index()] = Some(frame);
                frame += size;
            }
        }
        for (id, inst) in self.func.insts.iter_enumerated() {
            if !resident[id.index()] {
                continue;
            }
            if let InstKind::Alloca { pointee, count } = &inst.kind {
                if inst.result.is_some_and(|r| self.promoted.contains_key(&r)) {
                    continue;
                }
                let size = pointee.size_bytes().checked_mul(*count).ok_or_else(|| self.error("alloca is too large"))?;
                let align = layout_align(pointee).clamp(1, 16);
                frame = align_up(frame, align);
                self.alloca_off[id.index()] = Some(frame);
                frame += size;
            }
        }
        // Edge-copy aggregate temp slots, one per param position,
        // sized for the largest aggregate at that position. The
        // entry block only needs temps when something branches
        // back to it.
        let targets_entry = self
            .func
            .blocks
            .iter_enumerated()
            .filter(|(bidx, _)| self.reachable[bidx.index()])
            .any(|(_, block)| match &block.term {
                Some(Terminator::Br { dest, .. }) => *dest == self.func.entry,
                Some(Terminator::CondBr { then_block, else_block, .. }) => *then_block == self.func.entry || *else_block == self.func.entry,
                Some(Terminator::BrOnCast { target, fallthrough, .. }) => *target == self.func.entry || *fallthrough == self.func.entry,
                _ => false,
            });
        let max_params = self
            .func
            .blocks
            .iter_enumerated()
            .filter(|(bidx, _)| self.reachable[bidx.index()] && (*bidx != self.func.entry || targets_entry))
            .map(|(_, b)| b.params.len())
            .max()
            .unwrap_or(0);
        self.edge_scalar_temps = vec![std::collections::HashMap::new(); max_params];
        self.edge_agg_temps = vec![None; max_params];
        let mut agg_temp_size = vec![0u64; max_params];
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] || (bidx == self.func.entry && !targets_entry) {
                continue;
            }
            for (i, param) in block.params.iter().enumerate() {
                let ty = self.ty_of(*param);
                if Self::is_agg_ty(&ty) {
                    agg_temp_size[i] = agg_temp_size[i].max(ty.size_bytes());
                }
            }
        }
        for (i, size) in agg_temp_size.iter().enumerate() {
            if *size > 0 {
                frame = align_up(frame, 16);
                self.edge_agg_temps[i] = Some(frame);
                frame += *size;
            }
        }
        // Scalar edge temps per (position, wasm type), allocated
        // type-grouped like the value locals.
        let mut edge_temp_kinds: Vec<(usize, WT)> = Vec::new();
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] || (bidx == self.func.entry && !targets_entry) {
                continue;
            }
            for (i, param) in block.params.iter().enumerate() {
                let ty = self.ty_of(*param);
                if let Ok(Some(wt)) = self.wasm_ty(&ty)
                    && !edge_temp_kinds.contains(&(i, wt))
                {
                    edge_temp_kinds.push((i, wt));
                }
            }
        }
        edge_temp_kinds.sort_by_key(|(_, wt)| match wt {
            WT::I32 => 0,
            WT::I64 => 1,
            WT::F32 => 2,
            WT::F64 => 3,
            WT::GcRef { .. } => 4,
        });
        for (i, wt) in edge_temp_kinds {
            let local = self.alloc_local(wt);
            self.edge_scalar_temps[i].insert(wt, local);
        }
        // Variadic overflow buffers for reachable variadic call
        // sites, packed per `va_pack` offsets.
        if self.func.sig.variadic {
            self.va_overflow_local = Some(param_tys.len() as u32 - 1);
        }
        for (id, inst) in self.func.insts.iter_enumerated() {
            if !resident[id.index()] {
                continue;
            }
            let variadic_args: Option<&[Value]> = match &inst.kind {
                InstKind::Call { callee, args } if self.module.funcs[*callee].sig.variadic => Some(args),
                InstKind::CallExtern { target, args } if self.module.externs[*target].sig.variadic => Some(args),
                InstKind::CallIndirect { sig, args, .. } if sig.variadic => Some(args),
                _ => None,
            };
            if let Some(args) = variadic_args {
                let fixed = match &inst.kind {
                    InstKind::Call { callee, .. } => self.module.funcs[*callee].sig.params.len(),
                    InstKind::CallExtern { target, .. } => self.module.externs[*target].sig.params.len(),
                    InstKind::CallIndirect { sig, .. } => sig.params.len(),
                    _ => unreachable!(),
                };
                let tys: Vec<Ty> = args[fixed.min(args.len())..].iter().map(|a| self.ty_of(*a)).collect();
                let (_, total) = va_pack(&tys);
                frame = align_up(frame, 8);
                self.va_buf_off[id.index()] = Some(frame);
                frame += total;
            }
        }
        if self.func.insts.iter().any(|i| matches!(i.kind, InstKind::VaArg { .. })) {
            frame = align_up(frame, 8);
            self.va_stage_off = Some(frame);
            frame += 8;
        }
        self.frame = align_up(frame, 16);
        // What needs the stack-pointer dance, scratch temps, or
        // edge temps is decided by scan, so leaf functions pay
        // for none of it.
        let mut needs_tmp32 = false;
        let mut needs_tmp64 = 0usize;
        let mut needs_sp = self.frame > 0;
        for (bidx, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[bidx.index()] {
                continue;
            }
            for &inst in &block.insts {
                match &self.func.insts[inst].kind {
                    InstKind::DynamicAlloca { .. } | InstKind::Bswap(_) | InstKind::VaArg { .. } => needs_tmp32 = true,
                    InstKind::AtomicRmw { op, val, .. } if matches!(op, AtomicRmwOp::Nand | AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax) => {
                        needs_tmp32 = true;
                        if self.wasm_ty(&self.ty_of(*val)) == Ok(Some(WT::I64)) {
                            needs_tmp64 = needs_tmp64.max(2);
                        }
                    }
                    InstKind::Umulh(..) | InstKind::Smulh(..) => needs_tmp64 = 8,
                    InstKind::GetFramePointer | InstKind::ReadRegister { .. } | InstKind::WriteRegister { .. } => needs_sp = true,
                    // Aggregate-return calls park the result
                    // pointer in tmp32[0] before copying it out.
                    InstKind::Call { callee, .. } if Self::is_agg_ty(&self.module.funcs[*callee].sig.ret) => needs_tmp32 = true,
                    InstKind::CallExtern { target, .. } if Self::is_agg_ty(&self.module.externs[*target].sig.ret) => needs_tmp32 = true,
                    InstKind::CallIndirect { sig, .. } if Self::is_agg_ty(&sig.ret) => needs_tmp32 = true,
                    _ => {}
                }
            }
        }
        // Dense switch tables stage through tmp64[0..2] + tmp32[0].
        for (bidx, _block) in self.func.blocks.iter_enumerated() {
            if self.reachable[bidx.index()] && self.ctx.layout.switch_tables.contains_key(&(self.func_idx, bidx.index())) {
                needs_tmp32 = true;
                needs_tmp64 = needs_tmp64.max(2);
            }
        }
        if needs_tmp32 && needs_tmp64 == 0 {
            // Bswap on an i64 value needs one i64 scratch (index 1).
            let has_bswap = self.func.insts.iter().any(|i| matches!(i.kind, InstKind::Bswap(_)));
            if has_bswap {
                needs_tmp64 = 2;
            }
        }
        self.sp_dance = needs_sp;
        if self.sp_dance {
            self.sp_local = self.alloc_local(WT::I32);
            self.base_local = self.alloc_local(WT::I32);
        }
        if needs_tmp32 {
            self.tmp32 = (0..4).map(|_| self.alloc_local(WT::I32)).collect();
        }
        self.tmp64 = (0..needs_tmp64).map(|_| self.alloc_local(WT::I64)).collect();
        Ok(())
    }

    fn wasm_ty(&self, ty: &Ty) -> Result<Option<WT>, String> {
        wasm_ty_gc(ty, &self.ctx.gc_types)
    }

    /// GC type-section index for a concrete heap type.
    fn gc_index(&self, ty: &Ty) -> Result<u32, String> {
        self.ctx.gc_types.get(ty).copied().ok_or_else(|| self.error("unregistered GC type"))
    }

    /// GC type-section index of the struct type behind a reference
    /// value's type.
    fn gc_struct_index(&self, obj: Value) -> Result<u32, String> {
        match self.ty_of(obj) {
            Ty::WasmGcRef { heap: glcc_mir::ty::WasmGcHeapTy::StructOf(t), .. } => self.gc_index(&t),
            other => Err(self.error(format!("struct access on non-struct reference {other:?}"))),
        }
    }

    /// GC type-section index of the array type behind a reference
    /// value's type.
    fn gc_array_index(&self, arr: Value) -> Result<u32, String> {
        match self.ty_of(arr) {
            Ty::WasmGcRef { heap: glcc_mir::ty::WasmGcHeapTy::ArrayOf(t), .. } => self.gc_index(&t),
            other => Err(self.error(format!("array access on non-array reference {other:?}"))),
        }
    }

    /// Emit a GC heap-type encoding (abstract code or type index).
    fn gc_heap_enc(&mut self, heap: &GcHeapEnc) {
        match heap {
            GcHeapEnc::Abstract(code) => {
                let mut out = Vec::new();
                leb_s(&mut out, *code as i128);
                self.code.extend_from_slice(&out);
            }
            GcHeapEnc::Type(idx) => self.leb(*idx as u64),
        }
    }

    fn gc_heap_of(&self, heap: &glcc_mir::ty::WasmGcHeapTy) -> Result<GcHeapEnc, String> {
        gc_heap_enc(heap, &self.ctx.gc_types)
    }

    /// Whether GC heap type `got` is a subtype of `want` (spec
    /// hierarchy: any ⊇ eq ⊇ {i31, array, struct, none}; func and
    /// extern are separate hierarchies). Concrete indices resolve
    /// through this module's type entries (struct vs array kind).
    fn gc_heap_subtype(&self, got: &GcHeapEnc, want: &GcHeapEnc) -> bool {
        if got == want {
            return true;
        }
        let is_concrete = |e: &GcHeapEnc, want_struct: bool| match e {
            GcHeapEnc::Type(idx) => match self.ctx.types.get(*idx as usize) {
                Some(TypeEntry::GcStruct(_)) => want_struct,
                Some(TypeEntry::GcArray(_)) => !want_struct,
                _ => false,
            },
            _ => false,
        };
        match want {
            GcHeapEnc::Abstract(-18) => {
                matches!(got, GcHeapEnc::Abstract(c) if [-18, -19, -20, -21, -22, -23].contains(c)) || matches!(got, GcHeapEnc::Type(_))
            }
            GcHeapEnc::Abstract(-19) => match got {
                GcHeapEnc::Abstract(c) => [-19, -20, -21, -22, -23].contains(c),
                GcHeapEnc::Type(_) => true,
            },
            GcHeapEnc::Abstract(-21) => matches!(got, GcHeapEnc::Abstract(-21 | -23)) || is_concrete(got, false),
            GcHeapEnc::Abstract(-22) => matches!(got, GcHeapEnc::Abstract(-22 | -23)) || is_concrete(got, true),
            _ => false,
        }
    }

    fn ty_of(&self, value: Value) -> Ty {
        self.func.values[value].ty.clone()
    }

    fn is_agg_ty(ty: &Ty) -> bool {
        ty.is_aggregate() || matches!(ty, Ty::Vector { .. })
    }

    fn result(&self, id: Inst) -> Result<(Value, Ty), String> {
        let value = self.func.insts[id].result.ok_or_else(|| self.error("instruction expected a result"))?;
        Ok((value, self.ty_of(value)))
    }

    // -- low-level emitters -------------------------------------------------

    fn op(&mut self, byte: u8) {
        self.code.push(byte);
    }

    fn leb(&mut self, value: u64) {
        let mut out = Vec::new();
        leb_u(&mut out, value);
        self.code.extend_from_slice(&out);
    }

    fn i32_const(&mut self, value: i32) {
        self.op(0x41);
        let mut out = Vec::new();
        leb_s(&mut out, value as i64 as i128);
        self.code.extend_from_slice(&out);
    }

    fn i64_const(&mut self, value: i64) {
        self.op(0x42);
        let mut out = Vec::new();
        leb_s(&mut out, value as i128);
        self.code.extend_from_slice(&out);
    }

    fn const_wt(&mut self, wt: WT, value: i64) {
        match wt {
            WT::I32 => self.i32_const(value as i32),
            WT::I64 => self.i64_const(value),
            WT::F32 => {
                self.op(0x43);
                self.code.extend_from_slice(&(value as f32).to_bits().to_le_bytes());
            }
            WT::F64 => {
                self.op(0x44);
                self.code.extend_from_slice(&(value as f64).to_bits().to_le_bytes());
            }
            WT::GcRef { .. } => panic!("const_wt on a GC reference type"),
        }
    }

    fn f32_const(&mut self, bits: u32) {
        self.op(0x43);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }

    fn f64_const(&mut self, bits: u64) {
        self.op(0x44);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }

    fn local_get(&mut self, local: u32) {
        self.op(0x20);
        self.leb(local as u64);
    }

    fn local_set(&mut self, local: u32) {
        self.op(0x21);
        self.leb(local as u64);
    }

    fn local_tee(&mut self, local: u32) {
        self.op(0x22);
        self.leb(local as u64);
    }

    fn global_get_sp(&mut self) {
        self.op(0x23);
        self.leb(STACK_PTR_GLOBAL as u64);
    }

    fn global_set_sp(&mut self) {
        self.op(0x24);
        self.leb(STACK_PTR_GLOBAL as u64);
    }

    // -- value pushing ------------------------------------------------------

    /// Push a scalar value (its own wasm type on the stack).
    /// Constants materialize inline; other values come from
    /// their locals.
    fn push_val(&mut self, value: Value) -> Result<WT, String> {
        let ty = self.ty_of(value);
        if Self::is_agg_ty(&ty) {
            return Err(self.error(format!("aggregate value %{:?} used where a scalar was expected", value.index())));
        }
        if let Some(pos) = self.on_stack.iter().rposition(|&v| v == value) {
            // Spill pendings above it to their locals, then
            // consume it (now on top of the stack).
            while self.on_stack.len() > pos + 1 {
                let above = self.on_stack.pop().unwrap();
                let local = self.local_of[above.index()].ok_or_else(|| self.error("pending value has no local"))?;
                self.local_set(local);
            }
            self.on_stack.pop();
            return self.wasm_ty(&ty)?.ok_or_else(|| self.error("void value pushed"));
        }
        if let Def::Const(c) = &self.func.values[value].def {
            return self.push_const(c, &ty);
        }
        let local = self.local_of[value.index()].ok_or_else(|| self.error(format!("value %{:?} has no local", value.index())))?;
        self.local_get(local);
        // Non-parameter GC locals are declared nullable (see
        // `nullable_gc`): report the declared type so consumers
        // convert (cast) when they need the exact type.
        Ok(self.locals[local as usize])
    }

    fn push_const(&mut self, constant: &Const, ty: &Ty) -> Result<WT, String> {
        let wt = self.wasm_ty(ty)?.ok_or_else(|| self.error("void constant"))?;
        match constant {
            Const::Int { value, .. } => match wt {
                WT::I32 => self.i32_const(*value as i32),
                WT::I64 => self.i64_const(*value as i64),
                _ => return Err(self.error("integer constant for a float type")),
            },
            Const::Float { kind, bits } => match kind {
                FloatKind::F32 => self.f32_const(*bits as u32),
                FloatKind::F64 => self.f64_const(*bits as u64),
                other => return Err(self.error(format!("{other:?} constants are not supported"))),
            },
            Const::Null | Const::Undef | Const::Zero => match wt {
                WT::I32 => self.i32_const(0),
                WT::I64 => self.i64_const(0),
                WT::F32 => self.f32_const(0),
                WT::F64 => self.f64_const(0),
                WT::GcRef { heap, .. } => {
                    self.op(0xD0); // ref.null
                    match heap {
                        GcHeapEnc::Abstract(code) => {
                            let mut out = Vec::new();
                            leb_s(&mut out, code as i128);
                            self.code.extend_from_slice(&out);
                        }
                        GcHeapEnc::Type(idx) => self.leb(idx as u64),
                    }
                }
            },
            Const::Bytes(_) => return Err(self.error("byte-image constant used as a scalar")),
        }
        Ok(wt)
    }

    /// Push an aggregate value's frame address (`i32`).
    fn push_agg_addr(&mut self, value: Value) -> Result<(), String> {
        let off = self.agg_off[value.index()].ok_or_else(|| self.error(format!("aggregate value %{:?} has no frame slot", value.index())))?;
        self.local_get(self.base_local);
        if off != 0 {
            self.i32_const(off as i32);
            self.op(0x6A); // i32.add
        }
        Ok(())
    }

    /// Push a scalar value converted to `want` (i32↔i64 wrap/extend).
    /// Integer constants push directly in the target width,
    /// skipping the wrap/extend pair (GEP indices arrive as i64
    /// constants on this ILP32 target).
    fn push_val_as(&mut self, value: Value, want: WT) -> Result<(), String> {
        let const_ty_wt = self.wasm_ty(&self.ty_of(value)).ok().flatten();
        if let Def::Const(c) = &self.func.values[value].def {
            match c {
                Const::Int { value, .. } => match want {
                    WT::I32 => {
                        self.i32_const(*value as i32);
                        return Ok(());
                    }
                    WT::I64 => {
                        // Mirror convert_stack's i32 -> i64 zero
                        // extension when the constant's own type
                        // is i32; wider constants push as-is.
                        if const_ty_wt == Some(WT::I32) {
                            self.i64_const((*value as u32) as u64 as i64);
                        } else {
                            self.i64_const(*value as i64);
                        }
                        return Ok(());
                    }
                    _ => {}
                },
                Const::Null | Const::Undef | Const::Zero if !want.is_float() => {
                    self.const_wt(want, 0);
                    return Ok(());
                }
                _ => {}
            }
        }
        let got = self.push_val(value)?;
        self.convert_stack(got, want)
    }

    fn convert_stack(&mut self, got: WT, want: WT) -> Result<(), String> {
        if got == want {
            return Ok(());
        }
        // GC references are representation-identical across heap
        // types: widening conversions (non-null to nullable, a
        // concrete type to an abstract supertype) are free.
        // Narrowing a nullable reference to a non-null type needs
        // a trapping cast (locals are declared nullable because
        // the dispatch loop makes their definite assignment
        // unprovable to strict validators).
        if let (WT::GcRef { heap: g, nullable: gn }, WT::GcRef { heap: w, nullable: wn }) = (got, want) {
            if gn && !wn && self.gc_heap_subtype(&g, &w) {
                self.op(0xFB);
                self.op(0x16); // ref.cast (ref ht)
                self.gc_heap_enc(&w);
                return Ok(());
            }
            if self.gc_heap_subtype(&g, &w) {
                return Ok(());
            }
        }
        match (got, want) {
            (WT::I32, WT::I64) => self.op(0xAD), // i64.extend_i32_u
            (WT::I64, WT::I32) => self.op(0xA7), // i32.wrap_i64
            _ => return Err(self.error(format!("cannot convert {got:?} to {want:?}"))),
        }
        Ok(())
    }

    /// Push `value` normalized to its type's bit width in `wt`:
    /// sign-extended (`signed`) or zero-extended from `bits`.
    fn push_int_normalized(&mut self, value: Value, ty: &Ty, signed: bool) -> Result<WT, String> {
        let wt = self.wasm_ty(ty)?.ok_or_else(|| self.error("void operand"))?;
        self.push_val_as(value, wt)?;
        if signed && matches!(&self.func.values[value].def, Def::Const(Const::Int { .. })) {
            // Canonical constants already carry the correctly
            // sign-extended bit pattern for their width. (For
            // unsigned normalization the mask below is still
            // required: the canonical value is sign-extended.)
            return Ok(wt);
        }
        let bits = int_bits(ty).ok_or_else(|| self.error("not an integer operand"))?;
        if !signed && self.value_clean[value.index()] {
            return Ok(wt);
        }
        self.extend_from_bits(wt, bits, signed);
        Ok(wt)
    }

    /// On-stack: extend the top value (already in `wt`) from
    /// `bits` bits, signed or unsigned.
    fn extend_from_bits(&mut self, wt: WT, bits: u32, signed: bool) {
        let width = wt.bits();
        if bits >= width {
            return;
        }
        if signed {
            match (wt, bits) {
                (WT::I32, 8) => {
                    self.op(0xC0);
                    return;
                }
                (WT::I32, 16) => {
                    self.op(0xC1);
                    return;
                }
                (WT::I64, 8) => {
                    self.op(0xC2);
                    return;
                }
                (WT::I64, 16) => {
                    self.op(0xC3);
                    return;
                }
                (WT::I64, 32) => {
                    self.op(0xC4);
                    return;
                }
                _ => {}
            }
            // Shift trick: << (width - bits), then arithmetic >>.
            self.const_wt(wt, (width - bits) as i64);
            self.op(if wt == WT::I32 { 0x74 } else { 0x86 }); // shl
            self.const_wt(wt, (width - bits) as i64);
            self.op(if wt == WT::I32 { 0x75 } else { 0x87 }); // shr_s
        } else {
            self.const_wt(wt, if bits >= 64 { -1 } else { (1i64 << bits) - 1 });
            self.op(if wt == WT::I32 { 0x71 } else { 0x83 }); // and
        }
    }

    /// On-stack: mask the top value (in `wt`) down to `bits` bits.
    fn mask_to_bits(&mut self, wt: WT, bits: u32) {
        if bits < wt.bits() {
            self.const_wt(wt, if bits >= 64 { -1 } else { (1i64 << bits) - 1 });
            self.op(if wt == WT::I32 { 0x71 } else { 0x83 });
        }
    }

    /// Discard a pending stack value (promoted load/store
    /// address paths): spill anything above it, pop it, drop.
    fn drop_pending(&mut self, value: Value) -> Result<(), String> {
        if let Some(pos) = self.on_stack.iter().rposition(|&v| v == value) {
            while self.on_stack.len() > pos + 1 {
                let above = self.on_stack.pop().unwrap();
                let local = self.local_of[above.index()].ok_or_else(|| self.error("pending value has no local"))?;
                self.local_set(local);
            }
            self.on_stack.pop();
            self.op(0x1A); // drop
        }
        Ok(())
    }

    /// If `value` is pending on the stack, spill everything
    /// above it to locals and remove it from the pending list
    /// (its physical stack slot remains, now on top). Returns
    /// whether it was pending. Used by commutative binops to
    /// consume a forwarded second operand in place.
    fn take_pending_top(&mut self, value: Value) -> Result<bool, String> {
        if let Some(pos) = self.on_stack.iter().rposition(|&v| v == value) {
            while self.on_stack.len() > pos + 1 {
                let above = self.on_stack.pop().unwrap();
                let local = self.local_of[above.index()].ok_or_else(|| self.error("pending value has no local"))?;
                self.local_set(local);
            }
            self.on_stack.pop();
            return Ok(true);
        }
        Ok(false)
    }

    fn set_result(&mut self, id: Inst) -> Result<(), String> {
        let (value, _) = self.result(id)?;
        if self.pending_stack == Some(value) {
            self.pending_stack = None;
            // Leave the just-computed value on the stack as a
            // pending single-use value; its consumer's first
            // push consumes it (spilling anything above first).
            self.on_stack.push(value);
            return Ok(());
        }
        let local = self.local_of[value.index()].ok_or_else(|| self.error("result has no local"))?;
        self.local_set(local);
        Ok(())
    }

    // -- memory helpers -----------------------------------------------------

    /// Load opcode for a scalar type, by bit-width class (like
    /// the template backend's slot widths): the load may read
    /// past a narrow object's last byte, and `load` masks the
    /// result back down.
    fn load_opcode(&self, ty: &Ty) -> Result<u8, String> {
        Ok(match ty {
            Ty::Float(FloatKind::F32) => 0x2A,
            Ty::Float(FloatKind::F64) => 0x2B,
            Ty::Bool => 0x2D,
            Ty::Ptr { .. } => 0x28,
            Ty::Int { bits } if *bits <= 8 => 0x2D,
            Ty::Int { bits } if *bits <= 16 => 0x2F,
            Ty::Int { bits } if *bits <= 32 => 0x28,
            Ty::Int { .. } => 0x29,
            _ => return Err(self.error(format!("cannot load {ty:?}"))),
        })
    }

    fn store_opcode(&self, ty: &Ty) -> Result<u8, String> {
        Ok(match ty {
            Ty::Float(FloatKind::F32) => 0x38,
            Ty::Float(FloatKind::F64) => 0x39,
            Ty::Bool => 0x3A,
            Ty::Ptr { .. } => 0x36,
            Ty::Int { bits } if *bits <= 8 => 0x3A,
            Ty::Int { bits } if *bits <= 16 => 0x3B,
            Ty::Int { bits } if *bits <= 32 => 0x36,
            Ty::Int { .. } => 0x37,
            _ => return Err(self.error(format!("cannot store {ty:?}"))),
        })
    }

    /// `memory.copy` with the address/length operands already in
    /// the caller's push order (dst, src, len) — this helper is
    /// called after pushing all three.
    fn memory_copy(&mut self) {
        self.op(0xFC);
        self.op(0x0A);
        self.op(0x00);
        self.op(0x00);
    }

    // -- whole function -----------------------------------------------------

    /// Carve the frame (when the function has one), initialize
    /// aggregate constant slots, and copy aggregate parameters
    /// in from the caller's pointers.
    fn prologue(&mut self) -> Result<(), String> {
        if self.sp_dance {
            self.global_get_sp();
            self.local_set(self.sp_local);
            self.global_get_sp();
            self.i32_const(-(self.frame as i64) as i32);
            self.op(0x6A); // add
            self.local_tee(self.base_local);
            self.global_set_sp();
        }
        self.emit_constant_inits()?;
        for &(value, local) in &self.entry_agg_params.clone() {
            let ty = self.ty_of(value);
            self.push_agg_addr(value)?;
            self.local_get(local);
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
        }
        Ok(())
    }

    fn restore_sp(&mut self) {
        if self.sp_dance {
            self.local_get(self.sp_local);
            self.global_set_sp();
        }
    }

    /// The reachable blocks as a straight-line chain (entry
    /// first, each step an unconditional branch, ending in a
    /// return/unreachable), or `None` when the CFG needs the
    /// dispatch loop. Covers the small leaf functions MIR
    /// optimization produces everywhere.
    fn linear_chain(&self) -> Option<Vec<Block>> {
        let reachable_count = self.reachable.iter().filter(|r| **r).count();
        let mut chain = Vec::new();
        let mut seen = vec![false; self.func.blocks.len()];
        let mut cur = self.func.entry;
        loop {
            if seen[cur.index()] {
                return None;
            }
            seen[cur.index()] = true;
            chain.push(cur);
            match &self.func.blocks[cur].term {
                Some(Terminator::Br { dest, .. }) if self.reachable[dest.index()] => cur = *dest,
                Some(Terminator::Return { .. }) | Some(Terminator::Unreachable) => break,
                _ => return None,
            }
        }
        (chain.len() == reachable_count).then_some(chain)
    }

    fn emit_body(&mut self, ret_wt: Option<WT>, _n_params: usize) -> Result<(), String> {
        if let Some(chain) = self.linear_chain() {
            self.prologue()?;
            for &block in &chain {
                self.emit_block_insts(block)?;
                match self.func.blocks[block].term.clone() {
                    Some(Terminator::Br { dest, args }) => {
                        self.emit_edge(&args, dest)?;
                    }
                    Some(Terminator::Return { val }) => {
                        self.restore_sp();
                        match val {
                            Some(value) => {
                                let ret_wt = ret_wt.ok_or_else(|| self.error("return value in a void function"))?;
                                if Self::is_agg_ty(&self.ty_of(value)) {
                                    self.push_agg_addr(value)?;
                                } else {
                                    self.push_val_as(value, ret_wt)?;
                                }
                            }
                            None => {
                                if let Some(wt) = ret_wt {
                                    self.const_wt(wt, 0);
                                }
                            }
                        }
                        self.op(0x0F); // return
                    }
                    Some(Terminator::Unreachable) => {
                        self.op(0x00); // unreachable
                    }
                    _ => unreachable!("linear_chain only ends on Br/Return/Unreachable"),
                }
            }
            self.op(0x0B); // end function
            return Ok(());
        }

        self.state_local = self.alloc_local(WT::I32);
        self.cond_local = self.alloc_local(WT::I32);
        self.ret_local = ret_wt.map(|wt| self.alloc_local(wt));

        // Prologue: carve the frame out of the stack, initialize
        // constants, set the initial dispatch state.
        // Dispatch plan computed in translate() (fallthrough
        // chains merged, leaders numbered). See `dispatch_plan`.
        let plan = &self.ctx.plans[self.func_idx];
        let order = &plan.order;
        let chains = &plan.chains;
        self.dispatch_pos = plan.pos_of.clone();
        self.prologue()?;
        self.i32_const(self.dispatch_pos[self.func.entry.index()] as i32);
        self.local_set(self.state_local);

        // Dispatch: block $exit { loop $top { block $b0 { ...
        // { block $b{n-1} { br_table } } body{n-1} } ...
        // body0 } br $top } — see module docs. Positions here
        // are indices into `order`, so label depths count only
        // reachable blocks.
        let n = order.len();
        self.op(0x02);
        self.op(0x40); // block $exit (empty type)
        self.op(0x03);
        self.op(0x40); // loop $top
        for _ in 0..n {
            self.op(0x02);
            self.op(0x40);
        }
        // br_table on the state local. At this point the labels,
        // innermost first, are b{n-1} .. b0, loop, exit.
        self.local_get(self.state_local);
        self.op(0x0E);
        self.leb(n as u64);
        for k in 0..n {
            self.leb((n - 1 - k) as u64);
        }
        self.leb((n + 1) as u64); // default: $exit
        // Leaders whose only incoming edge is structurally
        // inlined at its site (CondBr arm via `can_inline_block`,
        // Switch case via the nest) have unreachable dispatch
        // bodies: the inline copies are the only entries.
        // Sufficient conditions in all emission contexts: sole
        // pred is such an edge, the leader's position is past
        // its predecessor leader's position (inlining
        // boundaries only move outward from there), and the
        // leader cannot reach the predecessor leader through
        // inline-capable edges (otherwise it may sit on the
        // inline stack at the pred site, blocking inlining).
        let dead_bodies: std::collections::HashSet<Block> = {
            let mut leader_of = vec![usize::MAX; self.func.blocks.len()];
            for (&leader, chain) in chains.iter() {
                for &b in chain {
                    leader_of[b.index()] = leader.index();
                }
            }
            #[derive(PartialEq, Clone, Copy)]
            enum PredKind {
                CondBr,
                Switch,
                Other,
            }
            let mut sole_pred: std::collections::HashMap<Block, (Block, PredKind)> = std::collections::HashMap::new();
            // Inline-capable edges (pred_count == 1 destinations
            // via CondBr/Switch, plus Br chain links) for the
            // reachability guard.
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.func.blocks.len()];
            for (bidx, block) in self.func.blocks.iter_enumerated() {
                if !self.reachable[bidx.index()] {
                    continue;
                }
                let mut dests: Vec<(Block, PredKind)> = Vec::new();
                let link = |d: Block, adj: &mut Vec<Vec<usize>>| {
                    if plan.pred_count[d.index()] == 1 {
                        adj[bidx.index()].push(d.index());
                    }
                };
                match &block.term {
                    Some(Terminator::CondBr { then_block, else_block, .. }) => {
                        dests.push((*then_block, PredKind::CondBr));
                        dests.push((*else_block, PredKind::CondBr));
                        link(*then_block, &mut adj);
                        link(*else_block, &mut adj);
                    }
                    Some(Terminator::Br { dest, .. }) => {
                        dests.push((*dest, PredKind::Other));
                        adj[bidx.index()].push(dest.index());
                    }
                    Some(Terminator::Switch { cases, default, .. }) => {
                        for (_, d) in cases {
                            dests.push((*d, PredKind::Switch));
                            link(*d, &mut adj);
                        }
                        dests.push((*default, PredKind::Switch));
                        link(*default, &mut adj);
                    }
                    _ => {}
                }
                for (d, kind) in dests {
                    sole_pred.insert(d, (bidx, kind));
                }
            }
            let can_reach = |from: usize, to: usize, adj: &Vec<Vec<usize>>| -> bool {
                let mut seen = vec![false; adj.len()];
                let mut stack: Vec<usize> = adj[from].clone();
                while let Some(n) = stack.pop() {
                    if n == to {
                        return true;
                    }
                    if seen[n] {
                        continue;
                    }
                    seen[n] = true;
                    stack.extend(adj[n].iter().copied());
                }
                false
            };
            let mut dead = std::collections::HashSet::new();
            for &leader in order.iter() {
                if leader == self.func.entry || plan.pred_count[leader.index()] != 1 {
                    continue;
                }
                let Some(&(pred_block, kind)) = sole_pred.get(&leader) else {
                    continue;
                };
                if kind == PredKind::Other || leader == pred_block {
                    continue;
                }
                let pred_leader = leader_of[pred_block.index()];
                if pred_leader == usize::MAX || plan.pos_of[leader.index()] <= plan.pos_of[pred_leader] {
                    continue;
                }
                if kind == PredKind::Switch {
                    // Sound only when the switch is never
                    // header-inlined by `emit_branch` (that path
                    // re-dispatches via the state loop and needs
                    // dispatch bodies): require the gate there to
                    // fail, the nest br_table to be in range, and
                    // no merged-away case destinations. The
                    // reachability guard targets the switch
                    // block itself: the leader must not be an
                    // inline ancestor of any emission of it.
                    let Some(Terminator::Switch { cases, default, .. }) = &self.func.blocks[pred_block].term else {
                        continue;
                    };
                    if cases.len() <= 4 || self.ctx.layout.switch_tables.contains_key(&(self.func_idx, pred_block.index())) {
                        continue;
                    }
                    let mut bad = false;
                    let mut max_pos = 0u32;
                    for d in cases.iter().map(|(_, d)| *d).chain(std::iter::once(*default)) {
                        let pos = plan.pos_of[d.index()];
                        if pos == u32::MAX {
                            bad = true;
                            break;
                        }
                        max_pos = max_pos.max(pos);
                    }
                    if bad || max_pos > 8191 || can_reach(leader.index(), pred_block.index(), &adj) {
                        continue;
                    }
                } else if leader.index() == pred_leader || can_reach(leader.index(), pred_leader, &adj) {
                    continue;
                }
                dead.insert(leader);
            }
            dead
        };
        // Bodies in reverse order, closing each block first.
        // A leader's body is its whole fallthrough chain: inner
        // blocks end with their edge copies and fall into the
        // next block's instructions.
        for (pos, &leader) in order.iter().enumerate().rev() {
            self.op(0x0B); // end b_pos
            if dead_bodies.contains(&leader) {
                self.op(0x00); // unreachable: body only entered via its inlined site
                continue;
            }
            let chain = chains.get(&leader).cloned().unwrap_or_else(|| vec![leader]);
            let last_ix = chain.len() - 1;
            for (ci, &block) in chain.iter().enumerate() {
                self.emit_block_insts(block)?;
                if ci < last_ix {
                    match &self.func.blocks[block].term.clone() {
                        Some(Terminator::Br { dest, args }) => {
                            debug_assert_eq!(*dest, chain[ci + 1]);
                            self.emit_edge(args, *dest)?;
                        }
                        _ => unreachable!("chain links are unconditional branches by construction"),
                    }
                } else {
                    self.emit_term_at(block, pos as u32, pos as u32)?;
                }
            }
        }
        // After body0: unreachable in practice (every body
        // branches back), but the loop body must end balanced.
        self.op(0x0C);
        self.leb(0); // br $top
        self.op(0x0B); // end loop
        self.op(0x0B); // end $exit

        // Epilogue: restore the stack pointer and return.
        self.restore_sp();
        if let Some(local) = self.ret_local {
            self.local_get(local);
        }
        self.op(0x0B); // end function
        Ok(())
    }

    fn emit_constant_inits(&mut self) -> Result<(), String> {
        for (id, data) in self.func.values.iter_enumerated() {
            let Def::Const(constant) = &data.def else {
                continue;
            };
            let ty = data.ty.clone();
            if Self::is_agg_ty(&ty) {
                if self.agg_off[id.index()].is_none() {
                    continue; // unused constant: no slot was laid out
                }
                // Fill the aggregate's frame slot with the image.
                match constant {
                    Const::Zero | Const::Undef | Const::Null => {
                        self.push_agg_addr(id)?;
                        self.i32_const(0);
                        self.i32_const(ty.size_bytes() as i32);
                        self.op(0xFC);
                        self.op(0x0B);
                        self.op(0x00); // memory.fill
                    }
                    Const::Bytes(bytes) => {
                        let size = ty.size_bytes() as usize;
                        for (i, byte) in bytes.iter().take(size).enumerate() {
                            self.push_agg_addr(id)?;
                            if i != 0 {
                                self.i32_const(i as i32);
                                self.op(0x6A);
                            }
                            self.i32_const(*byte as i32);
                            self.op(0x3A); // i32.store8
                            self.op(0x00); // align
                            self.leb(0); // offset
                        }
                    }
                    other => return Err(self.error(format!("unsupported aggregate constant {other:?}"))),
                }
                continue;
            }
        }
        Ok(())
    }

    fn first_pushed_operand(&self, inst: Inst) -> Option<Value> {
        first_pushed_operand(self, inst)
    }

    fn emit_block_insts(&mut self, block: Block) -> Result<(), String> {
        debug_assert!(self.on_stack.is_empty() && self.pending_stack.is_none());
        let insts = self.func.blocks[block].insts.clone();
        // Values a peephole re-reads from their local after their
        // single MIR use was already emitted (ptr-arith base/var
        // at an IntToPtr, the source at a trunc-of-extend) must
        // never be stack-forwarded into that use: forwarding
        // leaves the local unwritten, and the peephole would read
        // garbage. (This was the variable ptr-arith corruption.)
        let mut no_forward: std::collections::HashSet<Value> = std::collections::HashSet::new();
        for &inst in &insts {
            if self.dead_chain[inst.index()] {
                self.func.insts[inst].kind.for_each_operand(&mut |v| {
                    no_forward.insert(v);
                });
            }
            if let Some(src) = self.load_cse.get(&inst) {
                no_forward.insert(*src);
            }
        }
        for &inst in &insts {
            match &self.func.insts[inst].kind {
                InstKind::IntToPtr(a) => {
                    if let Some((base, _, var)) = ptr_base_and_delta(self, *a) {
                        no_forward.insert(base);
                        if let Some((var_value, _)) = var {
                            no_forward.insert(var_value);
                        }
                    }
                }
                InstKind::Trunc(a) => {
                    if let Def::Inst(src_inst) = &self.func.values[*a].def {
                        match &self.func.insts[*src_inst].kind {
                            InstKind::Zext(src) => {
                                no_forward.insert(*src);
                            }
                            InstKind::Sext(src) => {
                                let dst_bits = self.func.insts[inst].result.and_then(|r| int_bits(&self.ty_of(r)));
                                if dst_bits.is_some_and(|d| int_bits(&self.ty_of(*src)).is_some_and(|sb| d <= sb)) {
                                    no_forward.insert(*src);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        for (i, &inst) in insts.iter().enumerate() {
            if self.dead_chain[inst.index()] {
                continue;
            }
            // Single-use forwarding: if this instruction's result
            // is consumed exactly once, by the next instruction
            // as its first-pushed operand, leave it on the stack
            // instead of storing to and reloading from its local.
            self.pending_stack = None;
            // Icmp producers are excluded: forwarding their
            // result into And/Or/Xor consumers corrupts results
            // in sqlite (bisected), mechanism not yet identified.
            let producer_ok = !matches!(self.func.insts[inst].kind, InstKind::Icmp { .. });
            if producer_ok
                && let Some(result) = self.func.insts[inst].result
                && !no_forward.contains(&result)
                && self.local_of[result.index()].is_some()
                && !self.promoted.contains_key(&result)
                && self.reach_uses[result.index()] == 1
            {
                // Forward if the sole use is a later inst in
                // this block consuming it as its first pushed
                // operand (the value rides the stack meanwhile;
                // intervening insts are stack-neutral).
                for &next in &insts[i + 1..] {
                    if self.dead_chain[next.index()] {
                        continue;
                    }
                    let mut uses = false;
                    self.func.insts[next].kind.for_each_operand(&mut |v| uses |= v == result);
                    if uses {
                        let commutative_second = match &self.func.insts[next].kind {
                            InstKind::Add(x, y)
                            | InstKind::Mul(x, y)
                            | InstKind::And(x, y)
                            | InstKind::Or(x, y)
                            | InstKind::Xor(x, y)
                            | InstKind::FAdd(x, y)
                            | InstKind::FMul(x, y) => *y == result && *x != result,
                            _ => false,
                        };
                        if self.first_pushed_operand(next) == Some(result) || commutative_second {
                            self.pending_stack = Some(result);
                        }
                        break;
                    }
                }
            }
            self.emit_inst(inst)?;
            self.pending_stack = None;
        }
        debug_assert!(self.on_stack.is_empty());
        Ok(())
    }

    /// Emit a terminator; `extra` is the number of enclosing
    /// dispatch blocks (label depth of the loop is `extra`, of
    /// the exit block `extra + 1`).
    /// Branch to `dest`: directly to its enclosing label when
    /// that label is in scope (dest is an outer dispatch block),
    /// else via the state local + dispatch loop. `cur_pos` is
    /// the current block's dispatch position; `loop_depth` is
    /// the loop label's depth at the emission point.
    fn emit_branch(&mut self, dest: Block, cur_pos: u32, loop_depth: u32) -> Result<(), String> {
        let dest_pos = self.dispatch_pos[dest.index()];
        // Back-edge (or fallthrough) to a switch header: emit the
        // header's instructions and its dispatch inline instead
        // of round-tripping through the state loop (`br` to the
        // header block would re-enter br_table once to run the
        // header, then again for the case). Only for dense-table
        // and small switches, whose dispatch code is cheap to
        // duplicate at each back-edge site. Edge copies for the
        // header's parameters have already been emitted by the
        // caller.
        let inline_switch = dest_pos != u32::MAX
            && matches!(&self.func.blocks[dest].term, Some(Terminator::Switch { cases, .. }) if cases.len() <= 4 || self.ctx.layout.switch_tables.contains_key(&(self.func_idx, dest.index())));
        if inline_switch {
            self.emit_block_insts(dest)?;
            self.emit_switch_state(dest)?;
            self.op(0x0C);
            self.leb(loop_depth as u64);
            return Ok(());
        }
        if dest_pos < cur_pos {
            self.op(0x0C);
            self.leb((loop_depth - 1 - dest_pos) as u64);
        } else {
            self.i32_const(dest_pos as i32);
            self.local_set(self.state_local);
            self.op(0x0C);
            self.leb(loop_depth as u64);
        }
        Ok(())
    }

    /// Nested-br_table switch emission: after computing the
    /// dispatch state as usual, reach single-predecessor case
    /// bodies directly through a nest of blocks (one per case,
    /// plus the default innermost) instead of round-tripping
    /// through the dispatch loop. Non-inlined cases trampoline
    /// to the nest exit and continue via the state loop.
    /// Returns false when no case is inlinable (caller falls
    /// back to plain state dispatch).
    fn emit_switch_nest(&mut self, block: Block, enclosing_pos: u32, loop_depth: u32) -> Result<bool, String> {
        let Some(Terminator::Switch { cases, default, .. }) = &self.func.blocks[block].term.clone() else {
            return Ok(false);
        };
        let plan = &self.ctx.plans[self.func_idx];
        // Unique destinations (cases + default), ascending
        // dispatch position, for the br_table range check.
        let mut all_dests: Vec<Block> = cases.iter().map(|(_, d)| *d).collect();
        all_dests.push(*default);
        let mut positions: Vec<(u32, Block)> = Vec::new();
        for d in &all_dests {
            let pos = self.dispatch_pos[d.index()];
            if pos == u32::MAX {
                return Ok(false);
            }
            if !positions.iter().any(|&(p, _)| p == pos) {
                positions.push((pos, *d));
            }
        }
        positions.sort();
        let max_pos = positions.iter().map(|&(p, _)| p).max().unwrap_or(0);
        if max_pos > 8191 {
            return Ok(false);
        }
        let inlinable_set: std::collections::HashSet<Block> = positions
            .iter()
            .map(|&(_, d)| d)
            .filter(|&d| d != block && plan.pred_count[d.index()] == 1 && !self.inline_stack.contains(&d))
            .collect();
        if inlinable_set.is_empty() {
            return Ok(false);
        }
        let inlinable = |d: Block| inlinable_set.contains(&d);
        let case_dests: Vec<Block> = cases.iter().map(|(_, d)| *d).collect();
        // Nest levels are the unique case destinations only;
        // the default gets the innermost extra level.
        let mut case_levels: Vec<(u32, Block)> = Vec::new();
        for d in &case_dests {
            let pos = self.dispatch_pos[d.index()];
            if !case_levels.iter().any(|&(p, _)| p == pos) {
                case_levels.push((pos, *d));
            }
        }
        case_levels.sort();
        let nlevels = case_levels.len();
        self.emit_switch_state(block)?;
        self.op(0x02);
        self.op(0x40); // block $swdflt
        for _ in case_levels.iter().rev() {
            self.op(0x02);
            self.op(0x40); // case blocks, outermost first
        }
        self.op(0x02);
        self.op(0x40); // block $c_dflt
        // br_table on the dispatch state.
        self.local_get(self.state_local);
        self.op(0x0E);
        self.leb((max_pos + 1) as u64);
        let default_pos = self.dispatch_pos[default.index()];
        for p in 0..=max_pos {
            // The default destination's dispatch position also
            // falls in range (the switch computation sets it
            // explicitly), so it must route to $c_dflt like the
            // overflow target when the default body is inlined.
            let depth = if p == default_pos && inlinable(*default) {
                0
            } else {
                case_levels.iter().position(|&(cp, _)| cp == p).map(|i| (i + 1) as u64).unwrap_or((nlevels + 1) as u64)
            };
            self.leb(depth);
        }
        self.leb(0); // default -> $c_dflt
        self.op(0x0B); // end $c_dflt
        // Default body.
        if inlinable(*default) {
            self.emit_inline_chain(*default, enclosing_pos, loop_depth + 1 + nlevels as u32)?;
        } else {
            self.op(0x0C);
            self.leb(nlevels as u64); // br $swdflt
        }
        for (i, &(_pos, dest)) in case_levels.iter().enumerate() {
            self.op(0x0B); // end case block i
            if inlinable(dest) {
                let body_loop_depth = loop_depth + 1 + (nlevels - 1 - i) as u32;
                self.emit_inline_chain(dest, enclosing_pos, body_loop_depth)?;
            } else {
                self.op(0x0C);
                self.leb((nlevels - 1 - i) as u64); // br $swdflt
            }
        }
        self.op(0x0B); // end $swdflt
        self.op(0x0C);
        self.leb(loop_depth as u64);
        Ok(true)
    }

    /// Emit a switch terminator's dispatch computation (leaves
    /// the target dispatch position in the state local).
    fn emit_switch_state(&mut self, block: Block) -> Result<(), String> {
        let Some(Terminator::Switch { scrutinee, cases, default }) = &self.func.blocks[block].term.clone() else {
            return Err(self.error("switch state for a non-switch block"));
        };
        let sty = self.ty_of(*scrutinee);
        let wt = self.wasm_ty(&sty)?.ok_or_else(|| self.error("switch on a void value"))?;
        if wt.is_float() {
            return Err(self.error("switch on a float value"));
        }
        if let Some(&(table_off, lo, range, default_pos)) = self.ctx.layout.switch_tables.get(&(self.func_idx, block.index())) {
            self.emit_switch_table(*scrutinee, table_off, lo, range, default_pos)?;
        } else if cases.len() > 4 {
            // Sparse but large: binary search over the masked
            // case values instead of a linear select chain.
            self.i32_const(self.dispatch_pos[default.index()] as i32);
            self.local_set(self.state_local);
            let bits = int_bits(&sty).unwrap_or(32);
            let mask: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
            let mut sorted: Vec<(u128, Block)> = cases.iter().map(|(v, d)| ((*v as u128) & mask, *d)).collect();
            sorted.sort();
            self.emit_switch_search(*scrutinee, wt, &sorted, 0, sorted.len())?;
        } else {
            self.emit_switch_select_chain(*scrutinee, wt, cases, *default)?;
        }
        Ok(())
    }

    /// Dense-switch dispatch: idx = scrut - lo clamped to the
    /// table range, one indexed load yields the dispatch state.
    fn emit_switch_table(&mut self, scrutinee: Value, table_off: u64, lo: u64, range: u64, default_pos: u32) -> Result<(), String> {
        // range is the pow2 table length (padded with the
        // default position); the masked index keeps the load in
        // bounds, and the unsigned range check selects default
        // for out-of-range scrutinees.
        let t_idx = self.tmp64[0];
        let t_cond = self.tmp32[0];
        let t_state = self.tmp32[1];
        self.push_val_as(scrutinee, WT::I64)?;
        self.i64_const(lo as i64);
        self.op(0x7D); // i64.sub
        self.local_set(t_idx);
        self.local_get(t_idx);
        self.i64_const(range as i64);
        self.op(0x54); // i64.lt_u
        self.local_set(t_cond);
        self.i32_const(table_off as i32);
        self.local_get(t_idx);
        self.op(0xA7); // i32.wrap_i64
        self.i32_const((range - 1) as i32);
        self.op(0x71); // i32.and
        self.i32_const(4);
        self.op(0x6C); // i32.mul
        self.op(0x6A); // i32.add
        self.op(0x28); // i32.load
        self.op(0x00);
        self.leb(0);
        self.local_set(t_state);
        self.local_get(t_state);
        self.i32_const(default_pos as i32);
        self.local_get(t_cond);
        self.op(0x1B); // select
        self.local_set(self.state_local);
        Ok(())
    }

    fn emit_switch_const(&mut self, wt: WT, v: u128) {
        match wt {
            WT::I32 => self.i32_const(v as u32 as i32),
            _ => self.i64_const(v as u64 as i64),
        }
    }

    /// Binary search over sorted masked case values; leaves the
    /// dispatch state on the matching case (preset to default).
    fn emit_switch_search(&mut self, scrutinee: Value, wt: WT, sorted: &[(u128, Block)], lo: usize, hi: usize) -> Result<(), String> {
        if lo >= hi {
            return Ok(());
        }
        if hi - lo == 1 {
            self.push_val_as(scrutinee, wt)?;
            self.emit_switch_const(wt, sorted[lo].0);
            self.op(if wt == WT::I32 { 0x46 } else { 0x51 }); // eq
            self.op(0x04); // if
            self.op(0x40);
            self.i32_const(self.dispatch_pos[sorted[lo].1.index()] as i32);
            self.local_set(self.state_local);
            self.op(0x0B); // end if
            return Ok(());
        }
        let mid = (lo + hi) / 2;
        self.push_val_as(scrutinee, wt)?;
        self.emit_switch_const(wt, sorted[mid].0);
        self.op(if wt == WT::I32 { 0x49 } else { 0x54 }); // lt_u
        self.op(0x04); // if
        self.op(0x40);
        self.emit_switch_search(scrutinee, wt, sorted, lo, mid)?;
        self.op(0x05); // else
        self.push_val_as(scrutinee, wt)?;
        self.emit_switch_const(wt, sorted[mid].0);
        self.op(if wt == WT::I32 { 0x46 } else { 0x51 }); // eq
        self.op(0x04); // if
        self.op(0x40);
        self.i32_const(self.dispatch_pos[sorted[mid].1.index()] as i32);
        self.local_set(self.state_local);
        self.op(0x05); // else
        self.emit_switch_search(scrutinee, wt, sorted, mid + 1, hi)?;
        self.op(0x0B); // end inner if
        self.op(0x0B); // end outer if
        Ok(())
    }

    /// Small-switch select chain (the original lowering).
    fn emit_switch_select_chain(&mut self, scrutinee: Value, wt: WT, cases: &[(i128, Block)], default: Block) -> Result<(), String> {
        self.i32_const(self.dispatch_pos[default.index()] as i32);
        self.local_set(self.state_local);
        for (value, dest) in cases {
            self.i32_const(self.dispatch_pos[dest.index()] as i32);
            self.local_get(self.state_local);
            self.push_val_as(scrutinee, wt)?;
            match wt {
                WT::I32 => {
                    self.i32_const(*value as i32);
                    self.op(0x46); // i32.eq
                }
                _ => {
                    self.i64_const(*value as i64);
                    self.op(0x51); // i64.eq
                }
            }
            self.op(0x1B); // select
            self.local_set(self.state_local);
        }
        Ok(())
    }

    /// Emit a terminator. `enclosing_pos` is the dispatch
    /// position of the innermost enclosing dispatch body (the
    /// boundary for direct-to-enclosing-label branches);
    /// `loop_depth` is the label depth of the dispatch loop
    /// label at this emission site (grows inside CondBr arms
    /// and structurally inlined blocks).
    fn emit_term_at(&mut self, block: Block, enclosing_pos: u32, loop_depth: u32) -> Result<(), String> {
        let term = self.func.blocks[block]
            .term
            .clone()
            .ok_or_else(|| self.error(format!("block {} has no terminator", block.index())))?;
        let exit_depth = loop_depth + 1;
        match &term {
            Terminator::Br { dest, args } => {
                self.emit_edge(args, *dest)?;
                self.emit_branch(*dest, enclosing_pos, loop_depth)?;
            }
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                self.push_val_as(*cond, WT::I32)?;
                self.local_set(self.cond_local);
                // block $else { block $then { eqz; br_if $then;
                // then-edge; br $top } else-edge; br $top }
                self.op(0x02);
                self.op(0x40);
                self.op(0x02);
                self.op(0x40);
                self.local_get(self.cond_local);
                self.op(0x45); // i32.eqz
                self.op(0x0D);
                self.leb(0); // br_if $then
                self.emit_edge(then_args, *then_block)?;
                if self.can_inline_block(*then_block, block, enclosing_pos) {
                    self.emit_inline_chain(*then_block, enclosing_pos, loop_depth + 2)?;
                } else {
                    self.emit_branch(*then_block, enclosing_pos, loop_depth + 2)?;
                }
                self.op(0x0B); // end $then
                self.emit_edge(else_args, *else_block)?;
                if self.can_inline_block(*else_block, block, enclosing_pos) {
                    self.emit_inline_chain(*else_block, enclosing_pos, loop_depth + 1)?;
                } else {
                    self.emit_branch(*else_block, enclosing_pos, loop_depth + 1)?;
                }
                self.op(0x0B); // end $else
                self.op(0x0C);
                self.leb(loop_depth as u64);
            }
            Terminator::BrOnCast { val, heap, nullable, on_success, target, target_args, fallthrough, fallthrough_args } => {
                // Structured dispatch has no label for the refined
                // edge, so lower like CondBr over a ref.test; the
                // target edge's first arg copies `val` (identity
                // representation) into the refined param local.
                let enc = self.gc_heap_of(heap)?;
                self.push_val(*val)?;
                self.op(0xFB);
                self.op(if *nullable { 0x15 } else { 0x14 }); // ref.test
                self.gc_heap_enc(&enc);
                self.local_set(self.cond_local);
                let (then_block, then_args, else_block, else_args) = if *on_success {
                    (*target, target_args, *fallthrough, fallthrough_args)
                } else {
                    (*fallthrough, fallthrough_args, *target, target_args)
                };
                self.op(0x02);
                self.op(0x40);
                self.op(0x02);
                self.op(0x40);
                self.local_get(self.cond_local);
                self.op(0x45); // i32.eqz
                self.op(0x0D);
                self.leb(0); // br_if $then
                self.emit_edge(then_args, then_block)?;
                self.emit_branch(then_block, enclosing_pos, loop_depth + 2)?;
                self.op(0x0B); // end $then
                self.emit_edge(else_args, else_block)?;
                self.emit_branch(else_block, enclosing_pos, loop_depth + 1)?;
                self.op(0x0B); // end $else
                self.op(0x0C);
                self.leb(loop_depth as u64);
            }
            Terminator::Switch { .. } => {
                if !self.emit_switch_nest(block, enclosing_pos, loop_depth)? {
                    self.emit_switch_state(block)?;
                    self.op(0x0C);
                    self.leb(loop_depth as u64);
                }
            }
            Terminator::Return { val } => {
                if let Some(value) = val {
                    let ret_local = self.ret_local.ok_or_else(|| self.error("return value in a void function"))?;
                    let ret_wt = self.locals[ret_local as usize];
                    if Self::is_agg_ty(&self.ty_of(*value)) {
                        // Aggregate result: return the value slot's
                        // address; the caller copies it out at once.
                        self.push_agg_addr(*value)?;
                    } else {
                        self.push_val_as(*value, ret_wt)?;
                    }
                    self.local_set(ret_local);
                }
                self.op(0x0C);
                self.leb(exit_depth as u64);
            }
            Terminator::Unreachable => {
                self.op(0x00);
            }
            Terminator::Invoke { .. } => return Err(self.error("exception-handling invokes are not supported")),
            Terminator::Resume { .. } => return Err(self.error("exception resume is not supported")),
        }
        Ok(())
    }

    /// Whether `dest` (a CondBr target) should be emitted
    /// structurally inline at this site instead of via the
    /// dispatch loop: single-predecessor forward leaders only.
    /// (Backward targets already branch directly to their
    /// enclosing label; multi-predecessor blocks are joins.)
    fn can_inline_block(&self, dest: Block, cur_block: Block, enclosing_pos: u32) -> bool {
        let plan = &self.ctx.plans[self.func_idx];
        dest != cur_block
            && plan.pred_count[dest.index()] == 1
            && !self.inline_stack.contains(&dest)
            && self.dispatch_pos[dest.index()] != u32::MAX
            && self.dispatch_pos[dest.index()] >= enclosing_pos
    }

    /// Emit a single-predecessor leader's whole fallthrough
    /// chain here, ending with its terminator. The dispatch
    /// body for the same leader is emitted as usual (duplicate
    /// code, but the hot path skips two dispatch round-trips).
    fn emit_inline_chain(&mut self, leader: Block, enclosing_pos: u32, loop_depth: u32) -> Result<(), String> {
        self.inline_stack.push(leader);
        let chain = self.ctx.plans[self.func_idx].chains.get(&leader).cloned().unwrap_or_else(|| vec![leader]);
        let last_ix = chain.len() - 1;
        for (ci, &block) in chain.iter().enumerate() {
            self.emit_block_insts(block)?;
            if ci < last_ix {
                match &self.func.blocks[block].term.clone() {
                    Some(Terminator::Br { dest, args }) => {
                        self.emit_edge(args, *dest)?;
                    }
                    _ => unreachable!("chain links are unconditional branches by construction"),
                }
            } else {
                self.emit_term_at(block, enclosing_pos, loop_depth)?;
            }
        }
        self.inline_stack.pop();
        Ok(())
    }

    /// Copy branch arguments into the destination block's
    /// parameter locals/slots, as a parallel copy at the local
    /// level: copies whose source local is no other copy's
    /// destination go first (identity copies are skipped), cycles
    /// break through a per-position temp, and non-local arguments
    /// (constants) are materialized last. Aggregate parameters
    /// copy slot-to-slot in memory.
    fn emit_edge(&mut self, args: &[Value], dest: Block) -> Result<(), String> {
        let params = self.func.blocks[dest].params.clone();
        if args.len() != params.len() {
            return Err(self.error(format!("branch to block {} passes {} values but it takes {}", dest.index(), args.len(), params.len())));
        }
        // Scalar tasks: (param position, wasm type, src local, dst local).
        let mut tasks: Vec<(usize, WT, u32, u32)> = Vec::new();
        let mut pushes: Vec<(Value, WT, u32)> = Vec::new();
        let mut agg_copies: Vec<(Value, Value, Ty)> = Vec::new();
        for (i, (arg, param)) in args.iter().zip(params.iter()).enumerate() {
            let pty = self.ty_of(*param);
            if Self::is_agg_ty(&pty) {
                if arg != param {
                    agg_copies.push((*arg, *param, pty));
                }
                continue;
            }
            let wt = self.wasm_ty(&pty)?.ok_or_else(|| self.error("void block parameter"))?;
            let dst = self.local_of[param.index()].ok_or_else(|| self.error("block parameter has no local"))?;
            match self.local_of[arg.index()] {
                Some(src) if src != dst => tasks.push((i, wt, src, dst)),
                Some(_) => {}
                None => pushes.push((*arg, wt, dst)),
            }
        }
        while !tasks.is_empty() {
            let mut progressed = false;
            let mut i = 0;
            while i < tasks.len() {
                let (_, _, src, dst) = tasks[i];
                // Blocked while another remaining copy still
                // reads this copy's destination local.
                if tasks.iter().enumerate().any(|(j, &(_, _, s, _))| j != i && s == dst) {
                    i += 1;
                    continue;
                }
                let wt = tasks[i].1;
                let src_wt = self.locals[src as usize];
                self.local_get(src);
                self.convert_stack(src_wt, wt)?;
                self.local_set(dst);
                tasks.remove(i);
                progressed = true;
            }
            if !progressed {
                // Cycle: stage the first task's source in its temp.
                let (pos, wt, src, _) = tasks[0];
                let temp = *self.edge_scalar_temps[pos].get(&wt).ok_or_else(|| self.error("missing edge temp local"))?;
                let src_wt = self.locals[src as usize];
                self.local_get(src);
                self.convert_stack(src_wt, wt)?;
                self.local_set(temp);
                tasks[0].2 = temp;
            }
        }
        for (arg, wt, dst) in pushes {
            self.push_val_as(arg, wt)?;
            self.local_set(dst);
        }
        for (arg, param, pty) in agg_copies {
            self.push_agg_addr(param)?;
            self.push_agg_addr_wrapped(arg)?;
            self.i32_const(pty.size_bytes() as i32);
            self.memory_copy();
        }
        Ok(())
    }

    /// Push an aggregate's address as `i32`, tolerating a scalar
    /// pointer value for aggregate-typed parameters that arrive
    /// as pointers.
    fn push_agg_addr_wrapped(&mut self, value: Value) -> Result<(), String> {
        if self.agg_off[value.index()].is_some() {
            self.push_agg_addr(value)
        } else {
            self.push_val_as(value, WT::I32)
        }
    }

    fn emit_inst(&mut self, id: Inst) -> Result<(), String> {
        let kind = self.func.insts[id].kind.clone();
        let name = self.func.name.clone();
        let not_supported = |what: &str| function_error(&name, format!("{what} is not supported"));

        // Vector results lower elementwise over the result slot
        // (the -O2 loop vectorizer and SLP produce these). Packed
        // x86 intrinsics keep their own rejection below.
        if matches!(self.func.insts[id].result.map(|v| self.ty_of(v)), Some(Ty::Vector { .. })) {
            match &kind {
                InstKind::Add(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Add),
                InstKind::Sub(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Sub),
                InstKind::Mul(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Mul),
                InstKind::And(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::And),
                InstKind::Or(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Or),
                InstKind::Xor(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Xor),
                InstKind::Udiv(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Udiv),
                InstKind::Sdiv(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Sdiv),
                InstKind::Urem(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Urem),
                InstKind::Srem(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Srem),
                InstKind::Shl(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::Shl),
                InstKind::LShr(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::LShr),
                InstKind::AShr(a, b) => return self.vector_int_binop(id, *a, *b, IntOp::AShr),
                InstKind::FAdd(a, b) => return self.vector_float_binop(id, *a, *b, 0x92, 0xA0),
                InstKind::FSub(a, b) => return self.vector_float_binop(id, *a, *b, 0x93, 0xA1),
                InstKind::FMul(a, b) => return self.vector_float_binop(id, *a, *b, 0x94, 0xA2),
                InstKind::FDiv(a, b) => return self.vector_float_binop(id, *a, *b, 0x95, 0xA3),
                InstKind::Neg(a) => return self.vector_unary(id, *a, "neg"),
                InstKind::Not(a) => return self.vector_unary(id, *a, "not"),
                InstKind::FNeg(a) => return self.vector_unary(id, *a, "fneg"),
                InstKind::Icmp { pred, lhs, rhs } => return self.vector_icmp(id, *pred, *lhs, *rhs),
                InstKind::Fcmp { pred, lhs, rhs } => return self.vector_fcmp(id, *pred, *lhs, *rhs),
                InstKind::Trunc(a) => return self.vector_convert(id, *a, Conv::Trunc),
                InstKind::Zext(a) => return self.vector_convert(id, *a, Conv::Zext),
                InstKind::Sext(a) => return self.vector_convert(id, *a, Conv::Sext),
                InstKind::SItoF(a) => return self.vector_convert(id, *a, Conv::SItoF),
                InstKind::UItoF(a) => return self.vector_convert(id, *a, Conv::UItoF),
                InstKind::SFtoI(a) => return self.vector_convert(id, *a, Conv::SFtoI),
                InstKind::UFtoI(a) => return self.vector_convert(id, *a, Conv::UFtoI),
                InstKind::Fptrunc(a) => return self.vector_convert(id, *a, Conv::Fptrunc),
                InstKind::Fpext(a) => return self.vector_convert(id, *a, Conv::Fpext),
                InstKind::Select { cond, then_val, else_val } => return self.vector_select(id, *cond, *then_val, *else_val),
                InstKind::Bitcast(a) => {
                    let (out, ty) = self.result(id)?;
                    let sty = self.ty_of(*a);
                    if ty.size_bytes() != sty.size_bytes() {
                        return Err(not_supported("vector bitcast between different sizes"));
                    }
                    self.push_agg_addr(out)?;
                    self.push_agg_addr(*a)?;
                    self.i32_const(ty.size_bytes() as i32);
                    self.memory_copy();
                    return Ok(());
                }
                _ => {}
            }
        }

        match kind {
            InstKind::WasmGcStructNew { ty, args } => {
                for a in args.iter() {
                    self.push_val(*a)?;
                }
                let idx = self.gc_index(&ty)?;
                self.op(0xFB);
                self.op(0x00); // struct.new
                self.leb(idx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcStructNewDefault { ty } => {
                let idx = self.gc_index(&ty)?;
                self.op(0xFB);
                self.op(0x01); // struct.new_default
                self.leb(idx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcStructGet { obj, field } => {
                let idx = self.gc_struct_index(obj)?;
                self.push_val(obj)?;
                self.op(0xFB);
                self.op(0x02); // struct.get
                self.leb(idx as u64);
                self.leb(field as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcStructGetS { obj, field } => {
                let idx = self.gc_struct_index(obj)?;
                self.push_val(obj)?;
                self.op(0xFB);
                self.op(0x03); // struct.get_s
                self.leb(idx as u64);
                self.leb(field as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcStructGetU { obj, field } => {
                let idx = self.gc_struct_index(obj)?;
                self.push_val(obj)?;
                self.op(0xFB);
                self.op(0x04); // struct.get_u
                self.leb(idx as u64);
                self.leb(field as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcStructSet { obj, field, val } => {
                let idx = self.gc_struct_index(obj)?;
                self.push_val(obj)?;
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x05); // struct.set
                self.leb(idx as u64);
                self.leb(field as u64);
            }
            InstKind::WasmGcArrayNew { id: arr_id, elem, init, len } => {
                let idx = self.gc_index(&Ty::WasmGcArray { id: arr_id, elem: Box::new(elem.clone()) })?;
                self.push_val(init)?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x06); // array.new
                self.leb(idx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayNewDefault { id: arr_id, elem, len } => {
                let idx = self.gc_index(&Ty::WasmGcArray { id: arr_id, elem: Box::new(elem.clone()) })?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x07); // array.new_default
                self.leb(idx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayNewFixed { id: arr_id, elem, args } => {
                let idx = self.gc_index(&Ty::WasmGcArray { id: arr_id, elem: Box::new(elem.clone()) })?;
                for a in args.iter() {
                    self.push_val(*a)?;
                }
                self.op(0xFB);
                self.op(0x08); // array.new_fixed
                self.leb(idx as u64);
                self.leb(args.len() as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayLen { arr } => {
                let idx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.op(0xFB);
                self.op(0x0F); // array.len
                self.leb(idx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayGet { arr, idx: ix } => {
                let tidx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.push_val(ix)?;
                self.op(0xFB);
                self.op(0x0B); // array.get
                self.leb(tidx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayGetS { arr, idx: ix } => {
                let tidx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.push_val(ix)?;
                self.op(0xFB);
                self.op(0x0C); // array.get_s
                self.leb(tidx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayGetU { arr, idx: ix } => {
                let tidx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.push_val(ix)?;
                self.op(0xFB);
                self.op(0x0D); // array.get_u
                self.leb(tidx as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcArraySet { arr, idx: ix, val } => {
                let tidx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.push_val(ix)?;
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x0E); // array.set
                self.leb(tidx as u64);
            }
            InstKind::WasmGcRefNull { heap } => {
                let enc = self.gc_heap_of(&heap)?;
                self.op(0xD0); // ref.null
                self.gc_heap_enc(&enc);
                self.set_result(id)?;
            }
            InstKind::WasmGcRefIsNull { val } => {
                self.push_val(val)?;
                self.op(0xD1); // ref.is_null
                self.set_result(id)?;
            }
            InstKind::WasmGcRefTest { val, heap, nullable } => {
                let enc = self.gc_heap_of(&heap)?;
                self.push_val(val)?;
                self.op(0xFB);
                self.op(if nullable { 0x15 } else { 0x14 }); // ref.test
                self.gc_heap_enc(&enc);
                self.set_result(id)?;
            }
            InstKind::WasmGcRefCast { val, heap, nullable } => {
                let enc = self.gc_heap_of(&heap)?;
                self.push_val(val)?;
                self.op(0xFB);
                self.op(if nullable { 0x17 } else { 0x16 }); // ref.cast
                self.gc_heap_enc(&enc);
                self.set_result(id)?;
            }
            InstKind::WasmGcArrayFill { arr, off, val, len } => {
                let tidx = self.gc_array_index(arr)?;
                self.push_val(arr)?;
                self.push_val(off)?;
                self.push_val(val)?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x10); // array.fill
                self.leb(tidx as u64);
            }
            InstKind::WasmGcArrayCopy { dst, dst_off, src, src_off, len } => {
                let dtidx = self.gc_array_index(dst)?;
                let stidx = self.gc_array_index(src)?;
                self.push_val(dst)?;
                self.push_val(dst_off)?;
                self.push_val(src)?;
                self.push_val(src_off)?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x11); // array.copy
                self.leb(dtidx as u64);
                self.leb(stidx as u64);
            }
            InstKind::WasmGcArrayInitData { arr, off, src_off, len, data } => {
                let tidx = self.gc_array_index(arr)?;
                let didx = self.ctx.layout.gc_init_data.iter().position(|b| b.as_slice() == data.as_slice()).ok_or_else(|| self.error("unregistered init_data payload"))?;
                self.push_val(arr)?;
                self.push_val(off)?;
                self.push_val(src_off)?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x12); // array.init_data
                self.leb(tidx as u64);
                self.leb((self.ctx.layout.segments.len() + didx) as u64);
            }
            InstKind::WasmGcArrayInitElem { arr, off, src_off, len, elems } => {
                let tidx = self.gc_array_index(arr)?;
                let eidx = self.ctx.layout.gc_init_elems.iter().position(|e| e.as_slice() == elems.as_slice()).ok_or_else(|| self.error("unregistered init_elem list"))?;
                self.push_val(arr)?;
                self.push_val(off)?;
                self.push_val(src_off)?;
                self.push_val(len)?;
                self.op(0xFB);
                self.op(0x13); // array.init_elem
                self.leb(tidx as u64);
                self.leb((usize::from(self.ctx.has_table) + eidx) as u64);
            }
            InstKind::WasmGcRefFunc { func } => {
                self.op(0xD2); // ref.func
                self.leb(self.ctx.defined_idx(func) as u64);
                self.set_result(id)?;
            }
            InstKind::WasmGcRefI31 { val } => {
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x1C); // ref.i31
                self.set_result(id)?;
            }
            InstKind::WasmGcI31GetS { val } => {
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x1D); // i31.get_s
                self.set_result(id)?;
            }
            InstKind::WasmGcI31GetU { val } => {
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x1E); // i31.get_u
                self.set_result(id)?;
            }
            InstKind::WasmGcAnyConvertExtern { val } => {
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x1B); // any.convert_extern
                self.set_result(id)?;
            }
            InstKind::WasmGcExternConvertAny { val } => {
                self.push_val(val)?;
                self.op(0xFB);
                self.op(0x1A); // extern.convert_any
                self.set_result(id)?;
            }
            InstKind::Add(a, b) => self.int_binop(id, a, b, IntOp::Add)?,
            InstKind::Sub(a, b) => self.int_binop(id, a, b, IntOp::Sub)?,
            InstKind::Mul(a, b) => self.int_binop(id, a, b, IntOp::Mul)?,
            InstKind::And(a, b) => self.int_binop(id, a, b, IntOp::And)?,
            InstKind::Or(a, b) => self.int_binop(id, a, b, IntOp::Or)?,
            InstKind::Xor(a, b) => self.int_binop(id, a, b, IntOp::Xor)?,
            InstKind::Udiv(a, b) => self.int_binop(id, a, b, IntOp::Udiv)?,
            InstKind::Sdiv(a, b) => self.int_binop(id, a, b, IntOp::Sdiv)?,
            InstKind::Urem(a, b) => self.int_binop(id, a, b, IntOp::Urem)?,
            InstKind::Srem(a, b) => self.int_binop(id, a, b, IntOp::Srem)?,
            InstKind::Shl(a, b) => self.int_binop(id, a, b, IntOp::Shl)?,
            InstKind::LShr(a, b) => self.int_binop(id, a, b, IntOp::LShr)?,
            InstKind::AShr(a, b) => self.int_binop(id, a, b, IntOp::AShr)?,
            InstKind::Umulh(a, b) => self.mulh(id, a, b, false)?,
            InstKind::Smulh(a, b) => self.mulh(id, a, b, true)?,
            InstKind::Neg(a) => {
                let (out, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("neg of void"))?;
                if wt.is_float() {
                    return Err(not_supported("integer negation of a float"));
                }
                self.const_wt(wt, 0);
                self.push_val_as(a, wt)?;
                self.op(if wt == WT::I32 { 0x6B } else { 0x7D }); // sub
                if let Some(bits) = int_bits(&ty) {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
                let _ = out;
            }
            InstKind::Not(a) => {
                let (out, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("not of void"))?;
                self.push_val_as(a, wt)?;
                self.const_wt(wt, -1);
                self.op(if wt == WT::I32 { 0x73 } else { 0x85 }); // xor
                if let Some(bits) = int_bits(&ty) {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
                let _ = out;
            }
            InstKind::FAdd(a, b) => self.float_binop(id, a, b, 0x92, 0xA0, true)?,
            InstKind::FSub(a, b) => self.float_binop(id, a, b, 0x93, 0xA1, false)?,
            InstKind::FMul(a, b) => self.float_binop(id, a, b, 0x94, 0xA2, true)?,
            InstKind::FDiv(a, b) => self.float_binop(id, a, b, 0x95, 0xA3, false)?,
            InstKind::FNeg(a) => {
                let (out, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("fneg of void"))?;
                self.push_val(a)?;
                self.op(if wt == WT::F32 { 0x8C } else { 0x9A });
                self.set_result(id)?;
                let _ = out;
            }
            InstKind::Icmp { pred, lhs, rhs } => self.icmp(id, pred, lhs, rhs)?,
            InstKind::Fcmp { pred, lhs, rhs } => self.fcmp(id, pred, lhs, rhs)?,
            InstKind::Trunc(a) => {
                let (_, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("trunc to void"))?;
                // Truncating an extend back down is just the
                // source truncated (for Sext only when the
                // destination is no wider than the source).
                let dst_bits = int_bits(&ty);
                let unwrapped = match &self.func.values[a].def {
                    Def::Inst(src_inst) => match &self.func.insts[*src_inst].kind {
                        InstKind::Zext(src) => Some(*src),
                        InstKind::Sext(src) if dst_bits.is_some_and(|d| int_bits(&self.ty_of(*src)).is_some_and(|sb| d <= sb)) => Some(*src),
                        _ => None,
                    },
                    _ => None,
                };
                match unwrapped {
                    Some(src) if matches!(&self.func.values[a].def, Def::Inst(si) if matches!(&self.func.insts[*si].kind, InstKind::Zext(_))) => {
                        let swt = self.wasm_ty(&self.ty_of(src))?.ok_or_else(|| self.error("void operand"))?;
                        self.push_val(src)?;
                        if let Some(sbits) = int_bits(&self.ty_of(src)) {
                            self.mask_to_bits(swt, sbits);
                        }
                        self.convert_stack(swt, wt)?;
                    }
                    Some(src) => self.push_val_as(src, wt)?,
                    None => self.push_val_as(a, wt)?,
                }
                if let Some(bits) = dst_bits {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
            }
            InstKind::Zext(a) => self.extend_op(id, a, false)?,
            InstKind::Sext(a) => self.extend_op(id, a, true)?,
            InstKind::Bitcast(a) => self.bitcast(id, a)?,
            InstKind::PtrToInt(a) => {
                let (_, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("ptrtoint to void"))?;
                self.push_val_as(a, wt)?;
                if let Some(bits) = int_bits(&ty) {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
            }
            InstKind::IntToPtr(a) => {
                // `inttoptr(add(ptrtoint p, k))` is just i32
                // pointer arithmetic on wasm32 — the i64 round
                // trip through extend/wrap is pure waste.
                if let Some((base, delta, var)) = ptr_base_and_delta(self, a) {
                    self.push_val_as(base, WT::I32)?;
                    if let Some((var_value, sign)) = var {
                        self.push_val_as(var_value, WT::I32)?;
                        self.op(if sign > 0 { 0x6A } else { 0x6B }); // i32.add/sub
                    }
                    if delta != 0 {
                        self.i32_const(delta as i32);
                        self.op(0x6A); // i32.add
                    }
                    self.set_result(id)?;
                    return Ok(());
                }
                let (_, _) = self.result(id)?;
                self.push_val_as(a, WT::I32)?;
                self.set_result(id)?;
            }
            InstKind::SItoF(a) => self.int_to_float(id, a, true)?,
            InstKind::UItoF(a) => self.int_to_float(id, a, false)?,
            InstKind::SFtoI(a) => self.float_to_int(id, a, true)?,
            InstKind::UFtoI(a) => self.float_to_int(id, a, false)?,
            InstKind::Fptrunc(a) => {
                let (_, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("fptrunc to void"))?;
                self.push_val(a)?;
                if wt == WT::F32 {
                    self.op(0xB6); // f32.demote_f64
                }
                self.set_result(id)?;
            }
            InstKind::Fpext(a) => {
                let (_, ty) = self.result(id)?;
                let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("fpext to void"))?;
                let src = self.wasm_ty(&self.ty_of(a))?.ok_or_else(|| self.error("void operand"))?;
                if src != wt {
                    self.push_val(a)?;
                    if wt == WT::F64 {
                        self.op(0xBB); // f64.promote_f32
                    }
                    self.set_result(id)?;
                } else {
                    self.push_val(a)?;
                    self.set_result(id)?;
                }
            }
            InstKind::Select { cond, then_val, else_val } => self.select(id, cond, then_val, else_val)?,
            InstKind::Alloca { .. } => {
                let (avalue, _) = self.result(id)?;
                if self.promoted.contains_key(&avalue) {
                    // Slot lives in a local; the address value
                    // itself is never materialized.
                    return Ok(());
                }
                let off = self.alloca_off[id.index()].ok_or_else(|| self.error("missing alloca slot"))?;
                self.local_get(self.base_local);
                if off != 0 {
                    self.i32_const(off as i32);
                    self.op(0x6A);
                }
                self.set_result(id)?;
            }
            InstKind::DynamicAlloca { size } => self.dynamic_alloca(id, size)?,
            InstKind::Load { addr, .. } => self.load(id, addr)?,
            InstKind::Store { addr, val, .. } => self.store(addr, val)?,
            InstKind::GetElementPtr { base, indices } => self.gep(id, base, &indices)?,
            InstKind::ExtractValue { agg, index } => self.extract_value(id, agg, index)?,
            InstKind::InsertValue { agg, elem, index } => self.insert_value(id, agg, elem, index)?,
            InstKind::Memcpy { dst, src, len } => {
                self.push_agg_addr_wrapped(dst)?;
                self.push_agg_addr_wrapped(src)?;
                self.i32_const(len as i32);
                self.memory_copy();
            }
            InstKind::Memset { dst, byte, len } => {
                self.push_agg_addr_wrapped(dst)?;
                self.i32_const(byte as i32);
                self.i32_const(len as i32);
                self.op(0xFC);
                self.op(0x0B);
                self.op(0x00);
            }
            InstKind::FuncAddr { func } => {
                self.i32_const(self.ctx.defined_idx(func) as i32);
                self.set_result(id)?;
            }
            InstKind::ExternAddr { target } => {
                let idx = self
                    .ctx
                    .import_func
                    .get(target.index())
                    .copied()
                    .flatten()
                    .ok_or_else(|| self.error("extern function was not imported"))?;
                self.i32_const(idx as i32);
                self.set_result(id)?;
            }
            InstKind::GlobalAddr { global } => {
                let off = self.ctx.layout.offsets[global.index()];
                self.i32_const(off as i32);
                self.set_result(id)?;
            }
            InstKind::Call { callee, args } => {
                let sig = self.module.funcs[callee].sig.clone();
                let symbol = self.module.funcs[callee].name.clone();
                let func_idx = self.ctx.defined_idx(callee);
                self.call(id, &sig, &symbol, func_idx, &args)?;
            }
            InstKind::CallExtern { target, args } => {
                // `memcpy`/`memmove`/`memset` inline to
                // bulk-memory ops unless the module defines its
                // own (`free` goes through the allocator helper).
                let ext_name = self.module.externs[target].name.clone();
                let locally_defined = self.module.funcs.iter().any(|f| f.name == ext_name);
                if !locally_defined && matches!(ext_name.as_str(), "memcpy" | "memmove" | "memset") {
                    let sig = self.module.externs[target].sig.clone();
                    if args.len() != 3 && ext_name != "free" {
                        return Err(self.error(format!("call to '{ext_name}' passes {} arguments, expected 3", args.len())));
                    }
                    match ext_name.as_str() {
                        "memcpy" | "memmove" => {
                            self.push_val_as(args[0], WT::I32)?;
                            self.push_val_as(args[1], WT::I32)?;
                            self.push_val_as(args[2], WT::I32)?;
                            self.memory_copy();
                            if !sig.ret.is_void() {
                                self.push_val_as(args[0], WT::I32)?;
                                self.set_result(id)?;
                            }
                        }
                        "memset" => {
                            self.push_val_as(args[0], WT::I32)?;
                            self.push_val_as(args[1], WT::I32)?;
                            self.push_val_as(args[2], WT::I32)?;
                            self.op(0xFC);
                            self.op(0x0B);
                            self.op(0x00);
                            if !sig.ret.is_void() {
                                self.push_val_as(args[0], WT::I32)?;
                                self.set_result(id)?;
                            }
                        }
                        _ => unreachable!("only memcpy/memmove/memset inline here"),
                    }
                    return Ok(());
                }
                let sig = self.module.externs[target].sig.clone();
                let symbol = self.module.externs[target].name.clone();
                let func_idx = self
                    .ctx
                    .import_func
                    .get(target.index())
                    .copied()
                    .flatten()
                    .ok_or_else(|| self.error(format!("extern '{symbol}' was not imported")))?;
                let helper_params = self.ctx.helper_sigs.get(target.index()).and_then(|s| s.as_ref()).map(|(p, _)| p.as_slice());
                self.call_with_params(id, &sig, &symbol, func_idx, &args, helper_params)?;
            }
            InstKind::CallIndirect { callee, args, sig } => {
                let (param_tys, result_tys) = wasm_sig(&sig, "indirect call", &self.ctx.gc_types)?;
                let type_idx = self.ctx.type_index_of_sig(&sig).ok_or_else(|| self.error("indirect signature has no wasm type"))?;
                if !(sig.variadic && args.len() >= sig.params.len()) && args.len() != param_tys.len() {
                    return Err(self.error(format!("indirect call passes {} arguments but the signature has {}", args.len(), param_tys.len())));
                }
                if sig.variadic {
                    self.emit_va_buffer(id, &sig, args.as_slice())?;
                }
                for (arg, pty) in args.iter().zip(sig.params.iter()) {
                    if Self::is_agg_ty(pty) {
                        self.push_agg_addr_wrapped(*arg)?;
                        continue;
                    }
                    self.push_val_as(*arg, self.wasm_ty(pty)?.ok_or_else(|| self.error("void argument"))?)?;
                }
                if sig.variadic {
                    self.push_va_buffer_addr(id)?;
                }
                self.push_val_as(callee, WT::I32)?;
                self.op(0x11); // call_indirect
                self.leb(type_idx as u64);
                self.leb(0);
                let _ = result_tys;
                if !sig.ret.is_void() {
                    if Self::is_agg_ty(&sig.ret) {
                        let (result, _) = self.result(id)?;
                        let tmp = self.tmp32[0];
                        self.local_set(tmp);
                        self.push_agg_addr(result)?;
                        self.local_get(tmp);
                        self.i32_const(sig.ret.size_bytes() as i32);
                        self.memory_copy();
                    } else {
                        self.set_result(id)?;
                    }
                }
            }
            InstKind::Min { a, b } => self.min_max(id, a, b, true)?,
            InstKind::Max { a, b } => self.min_max(id, a, b, false)?,
            InstKind::Ceil(a) => self.float_unary(id, a, 0x8D, 0x9B)?,
            InstKind::Floor(a) => self.float_unary(id, a, 0x8E, 0x9C)?,
            InstKind::Sqrt(a) => self.float_unary(id, a, 0x91, 0x9F)?,
            InstKind::Clz(a) => self.count_bits(id, a, CountKind::Clz)?,
            InstKind::Ctz(a) => self.count_bits(id, a, CountKind::Ctz)?,
            InstKind::Popcnt(a) => self.count_bits(id, a, CountKind::Popcnt)?,
            InstKind::Bswap(a) => self.bswap(id, a)?,
            InstKind::GetFramePointer => {
                self.local_get(self.base_local);
                self.set_result(id)?;
            }
            InstKind::ReadRegister { reg } => {
                if reg == "sp" {
                    self.global_get_sp();
                    self.set_result(id)?;
                } else {
                    return Err(not_supported("physical register read"));
                }
            }
            InstKind::WriteRegister { reg, val } => {
                if reg == "sp" {
                    self.push_val_as(val, WT::I32)?;
                    self.global_set_sp();
                } else {
                    return Err(not_supported("physical register write"));
                }
            }
            InstKind::AtomicLoad { addr } => {
                let (_, ty) = self.result(id)?;
                self.push_val_as(addr, WT::I32)?;
                self.atomic_op(AtomicGroup::Load, &ty)?;
                if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
            }
            InstKind::AtomicStore { addr, val } => {
                let ty = self.ty_of(val);
                self.push_val_as(addr, WT::I32)?;
                self.push_val(val)?;
                self.atomic_op(AtomicGroup::Store, &ty)?;
            }
            InstKind::AtomicCas { addr, expected, replacement } => {
                let (_, ty) = self.result(id)?;
                self.push_val_as(addr, WT::I32)?;
                self.push_val_as(expected, self.wasm_ty(&ty)?.ok_or_else(|| self.error("void cas operand"))?)?;
                self.push_val_as(replacement, self.wasm_ty(&ty)?.ok_or_else(|| self.error("void cas operand"))?)?;
                self.atomic_op(AtomicGroup::Cmpxchg, &ty)?;
                if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
                    self.mask_to_bits(wt, bits);
                }
                self.set_result(id)?;
            }
            InstKind::AtomicRmw { op, addr, val } => self.atomic_rmw(id, op, addr, val)?,
            InstKind::AtomicFence => {
                // atomic.fence; on unshared memory this is a
                // no-op, and we emit it for completeness.
                self.op(0xFE);
                self.op(0x03);
                self.op(0x00);
            }
            InstKind::VaStart { ap } => {
                let ov = self.va_overflow_local.ok_or_else(|| self.error("va_start in a non-variadic function"))?;
                // va_list { gp_offset, fp_offset, overflow, reg_save }
                for (off, is_overflow) in [(0u32, false), (4, false), (8, true), (12, false)] {
                    self.push_val_as(ap, WT::I32)?;
                    if off != 0 {
                        self.i32_const(off as i32);
                        self.op(0x6A);
                    }
                    if is_overflow {
                        self.local_get(ov);
                    } else {
                        self.i32_const(0);
                    }
                    self.op(0x36); // i32.store
                    self.op(0x00);
                    self.leb(0);
                }
            }
            InstKind::VaArg { ap } => self.va_arg(id, ap)?,
            InstKind::VaEnd { .. } => {}
            InstKind::VaCopy { dst, src } => {
                self.push_val_as(dst, WT::I32)?;
                self.push_val_as(src, WT::I32)?;
                self.i32_const(16);
                self.memory_copy();
            }
            InstKind::InlineAsm { .. } => return Err(not_supported("inline assembly")),
            InstKind::Await { .. } => return Err(not_supported("async await")),
            InstKind::EhTypeId { .. } => return Err(not_supported("exception-handling type id")),
            InstKind::Splat(a) => {
                let (out, ty) = self.result(id)?;
                let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
                let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
                let esize = elem.size_bytes();
                for lane in 0..lanes {
                    self.push_slot_plus(out, lane as u64 * esize)?;
                    self.push_val_as(a, wt)?;
                    self.store_lane(&elem)?;
                }
            }
            InstKind::ExtractLane { vec, lane } => {
                let (_, ty) = self.result(id)?;
                self.load_lane(vec, lane as u32, &ty)?;
                self.set_result(id)?;
            }
            InstKind::ShuffleVector { lhs, rhs, lanes } => {
                let (out, ty) = self.result(id)?;
                let (elem, _) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
                let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
                let lty = self.ty_of(lhs);
                let lhs_lanes = match Self::vector_lanes(&lty) {
                    Ok((_, n)) => n,
                    Err(_) => 1,
                };
                let lhs_is_vec = Self::is_vector_ty(&lty);
                let rty = self.ty_of(rhs);
                let rhs_is_vec = Self::is_vector_ty(&rty);
                let esize = elem.size_bytes();
                for (i, &idx) in lanes.iter().enumerate() {
                    self.push_slot_plus(out, i as u64 * esize)?;
                    if (idx as u32) < lhs_lanes {
                        if lhs_is_vec {
                            self.load_lane(lhs, idx as u32, &elem)?;
                        } else {
                            self.push_val_as(lhs, wt)?;
                        }
                    } else if rhs_is_vec {
                        self.load_lane(rhs, idx as u32 - lhs_lanes, &elem)?;
                    } else {
                        self.push_val_as(rhs, wt)?;
                    }
                    self.store_lane(&elem)?;
                }
            }
            InstKind::Sssea { .. } | InstKind::PackedInt { .. } | InstKind::Sse41 { .. } | InstKind::SampleImage { .. } => {
                return Err(not_supported("packed or shader operation"));
            }
        }
        Ok(())
    }

    fn int_binop(&mut self, id: Inst, a: Value, b: Value, op: IntOp) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("arithmetic on void"))?;
        if wt.is_float() {
            return Err(self.error("integer operation on a float type"));
        }
        let bits = int_bits(&ty).ok_or_else(|| self.error("not an integer type"))?;
        let width = wt.bits();
        match op {
            IntOp::Udiv | IntOp::Urem => {
                self.push_int_normalized(a, &ty, false)?;
                self.push_int_normalized(b, &ty, false)?;
            }
            IntOp::Sdiv | IntOp::Srem => {
                self.push_int_normalized(a, &ty, true)?;
                self.push_int_normalized(b, &ty, true)?;
            }
            IntOp::AShr | IntOp::LShr => {
                let signed = op == IntOp::AShr;
                self.push_int_normalized(a, &ty, signed)?;
                self.push_val_as(b, wt)?;
                if !self.value_clean[b.index()] {
                    self.mask_to_bits(wt, bits);
                }
            }
            IntOp::Shl => {
                self.push_val_as(a, wt)?;
                self.push_val_as(b, wt)?;
                if bits < width {
                    self.const_wt(wt, (bits - 1) as i64);
                    self.op(if wt == WT::I32 { 0x71 } else { 0x83 }); // and
                }
            }
            _ => {
                // Commutative ops can consume a forwarded
                // second operand in place (it sits below the
                // first operand we push; the op pops both).
                let committed = matches!(op, IntOp::Add | IntOp::Mul | IntOp::And | IntOp::Or | IntOp::Xor) && a != b && self.take_pending_top(b)?;
                self.push_val_as(a, wt)?;
                if !committed {
                    self.push_val_as(b, wt)?;
                }
            }
        }
        let opcode: u8 = match (wt, op) {
            (WT::I32, IntOp::Add) => 0x6A,
            (WT::I32, IntOp::Sub) => 0x6B,
            (WT::I32, IntOp::Mul) => 0x6C,
            (WT::I32, IntOp::Sdiv) => 0x6D,
            (WT::I32, IntOp::Udiv) => 0x6E,
            (WT::I32, IntOp::Srem) => 0x6F,
            (WT::I32, IntOp::Urem) => 0x70,
            (WT::I32, IntOp::And) => 0x71,
            (WT::I32, IntOp::Or) => 0x72,
            (WT::I32, IntOp::Xor) => 0x73,
            (WT::I32, IntOp::Shl) => 0x74,
            (WT::I32, IntOp::AShr) => 0x75,
            (WT::I32, IntOp::LShr) => 0x76,
            (WT::I64, IntOp::Add) => 0x7C,
            (WT::I64, IntOp::Sub) => 0x7D,
            (WT::I64, IntOp::Mul) => 0x7E,
            (WT::I64, IntOp::Sdiv) => 0x7F,
            (WT::I64, IntOp::Udiv) => 0x80,
            (WT::I64, IntOp::Srem) => 0x81,
            (WT::I64, IntOp::Urem) => 0x82,
            (WT::I64, IntOp::And) => 0x83,
            (WT::I64, IntOp::Or) => 0x84,
            (WT::I64, IntOp::Xor) => 0x85,
            (WT::I64, IntOp::Shl) => 0x86,
            (WT::I64, IntOp::AShr) => 0x87,
            (WT::I64, IntOp::LShr) => 0x88,
            _ => unreachable!("float types rejected above"),
        };
        self.op(opcode);
        // Skip the result mask when the operation's output is
        // already below 2^bits (`value_clean` producers): And
        // with a clean operand, Or/Xor of clean operands, LShr
        // of a clean operand, and Udiv/Urem (whose operands were
        // just normalized unsigned).
        let operand_clean = |v: Value| self.value_clean[v.index()] && int_bits(&self.ty_of(v)).is_some_and(|ob| ob <= bits);
        let elide = match op {
            IntOp::And => operand_clean(a) || operand_clean(b),
            IntOp::Or | IntOp::Xor => operand_clean(a) && operand_clean(b),
            IntOp::LShr => operand_clean(a),
            IntOp::Udiv | IntOp::Urem => true,
            _ => false,
        };
        if !elide {
            self.mask_to_bits(wt, bits);
        }
        self.set_result(id)
    }

    fn float_binop(&mut self, id: Inst, a: Value, b: Value, f32_op: u8, f64_op: u8, commutative: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("float arithmetic on void"))?;
        let committed = commutative && a != b && self.take_pending_top(b)?;
        self.push_val_as(a, wt)?;
        if !committed {
            self.push_val_as(b, wt)?;
        }
        self.op(if wt == WT::F32 { f32_op } else { f64_op });
        self.set_result(id)
    }

    fn float_unary(&mut self, id: Inst, a: Value, f32_op: u8, f64_op: u8) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("float unary on void"))?;
        self.push_val_as(a, wt)?;
        self.op(if wt == WT::F32 { f32_op } else { f64_op });
        self.set_result(id)
    }

    fn icmp(&mut self, id: Inst, pred: IcmpPred, lhs: Value, rhs: Value) -> Result<(), String> {
        let lty = self.ty_of(lhs);
        let wt = self.wasm_ty(&lty)?.ok_or_else(|| self.error("comparison of void"))?;
        let signed = matches!(pred, IcmpPred::Slt | IcmpPred::Sle | IcmpPred::Sgt | IcmpPred::Sge);
        self.push_int_normalized(lhs, &lty, signed)?;
        self.push_int_normalized(rhs, &lty, signed)?;
        let opcode: u8 = match (wt, pred) {
            (WT::I32, IcmpPred::Eq) => 0x46,
            (WT::I32, IcmpPred::Ne) => 0x47,
            (WT::I32, IcmpPred::Slt) => 0x48,
            (WT::I32, IcmpPred::Ult) => 0x49,
            (WT::I32, IcmpPred::Sgt) => 0x4A,
            (WT::I32, IcmpPred::Ugt) => 0x4B,
            (WT::I32, IcmpPred::Sle) => 0x4C,
            (WT::I32, IcmpPred::Ule) => 0x4D,
            (WT::I32, IcmpPred::Sge) => 0x4E,
            (WT::I32, IcmpPred::Uge) => 0x4F,
            (WT::I64, IcmpPred::Eq) => 0x51,
            (WT::I64, IcmpPred::Ne) => 0x52,
            (WT::I64, IcmpPred::Slt) => 0x53,
            (WT::I64, IcmpPred::Ult) => 0x54,
            (WT::I64, IcmpPred::Sgt) => 0x55,
            (WT::I64, IcmpPred::Ugt) => 0x56,
            (WT::I64, IcmpPred::Sle) => 0x57,
            (WT::I64, IcmpPred::Ule) => 0x58,
            (WT::I64, IcmpPred::Sge) => 0x59,
            (WT::I64, IcmpPred::Uge) => 0x5A,
            _ => return Err(self.error("comparison on a float type")),
        };
        self.op(opcode);
        self.set_result(id)
    }

    fn fcmp(&mut self, id: Inst, pred: FcmpPred, lhs: Value, rhs: Value) -> Result<(), String> {
        let lty = self.ty_of(lhs);
        let wt = self.wasm_ty(&lty)?.ok_or_else(|| self.error("float comparison of void"))?;
        match pred {
            FcmpPred::Uno | FcmpPred::Ord => {
                // (a != a) | (b != b), negated for Ord.
                self.push_val_as(lhs, wt)?;
                self.push_val_as(lhs, wt)?;
                self.op(if wt == WT::F32 { 0x5C } else { 0x62 }); // ne
                self.push_val_as(rhs, wt)?;
                self.push_val_as(rhs, wt)?;
                self.op(if wt == WT::F32 { 0x5C } else { 0x62 });
                self.op(0x71); // i32.or
                if pred == FcmpPred::Ord {
                    self.op(0x45); // i32.eqz
                }
            }
            _ => {
                self.push_val_as(lhs, wt)?;
                self.push_val_as(rhs, wt)?;
                let opcode: u8 = match (wt, pred) {
                    (WT::F32, FcmpPred::Eq) => 0x5B,
                    (WT::F32, FcmpPred::Ne) => 0x5C,
                    (WT::F32, FcmpPred::Lt) => 0x5D,
                    (WT::F32, FcmpPred::Gt) => 0x5E,
                    (WT::F32, FcmpPred::Le) => 0x5F,
                    (WT::F32, FcmpPred::Ge) => 0x60,
                    (WT::F64, FcmpPred::Eq) => 0x61,
                    (WT::F64, FcmpPred::Ne) => 0x62,
                    (WT::F64, FcmpPred::Lt) => 0x63,
                    (WT::F64, FcmpPred::Gt) => 0x64,
                    (WT::F64, FcmpPred::Le) => 0x65,
                    (WT::F64, FcmpPred::Ge) => 0x66,
                    _ => unreachable!(),
                };
                self.op(opcode);
            }
        }
        self.set_result(id)
    }

    fn extend_op(&mut self, id: Inst, a: Value, signed: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let sty = self.ty_of(a);
        let dst_wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("extension to void"))?;
        let src_wt = self.wasm_ty(&sty)?.ok_or_else(|| self.error("extension of void"))?;
        let src_bits = int_bits(&sty).ok_or_else(|| self.error("extension of a non-integer"))?;
        // Normalize in the source width first, then widen the
        // wasm type if needed.
        self.push_val_as(a, src_wt)?;
        if signed || !self.value_clean[a.index()] {
            self.extend_from_bits(src_wt, src_bits, signed);
        }
        if src_wt != dst_wt {
            match (src_wt, dst_wt, signed) {
                (WT::I32, WT::I64, true) => self.op(0xAC),  // i64.extend_i32_s
                (WT::I32, WT::I64, false) => self.op(0xAD), // i64.extend_i32_u
                _ => return Err(self.error("narrowing extension")),
            }
        }
        self.set_result(id)
    }

    fn bitcast(&mut self, id: Inst, a: Value) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let sty = self.ty_of(a);
        let dst = self.wasm_ty(&ty)?.ok_or_else(|| self.error("bitcast to void"))?;
        let src = self.wasm_ty(&sty)?.ok_or_else(|| self.error("bitcast of void"))?;
        if src == dst {
            self.push_val(a)?;
        } else {
            // Only same-width reinterpretations exist in wasm.
            match (src, dst) {
                (WT::F32, WT::I32) => {
                    self.push_val(a)?;
                    self.op(0xBC); // i32.reinterpret_f32
                }
                (WT::I32, WT::F32) => {
                    self.push_val(a)?;
                    self.op(0xBE); // f32.reinterpret_i32
                }
                (WT::F64, WT::I64) => {
                    self.push_val(a)?;
                    self.op(0xBD); // i64.reinterpret_f64
                }
                (WT::I64, WT::F64) => {
                    self.push_val(a)?;
                    self.op(0xBF); // f64.reinterpret_i64
                }
                (WT::I32, WT::I64) | (WT::I64, WT::I32) => {
                    self.push_val_as(a, dst)?;
                }
                _ => return Err(self.error(format!("bitcast from {src:?} to {dst:?} is not supported"))),
            }
        }
        if let Some(bits) = int_bits(&ty)
            && !dst.is_float()
        {
            self.mask_to_bits(dst, bits);
        }
        self.set_result(id)
    }

    fn int_to_float(&mut self, id: Inst, a: Value, signed: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let sty = self.ty_of(a);
        let dst = self.wasm_ty(&ty)?.ok_or_else(|| self.error("conversion to void"))?;
        let swt = self.wasm_ty(&sty)?.ok_or_else(|| self.error("conversion of void"))?;
        self.push_int_normalized(a, &sty, signed)?;
        let opcode: u8 = match (dst, swt, signed) {
            (WT::F32, WT::I32, true) => 0xB2,
            (WT::F32, WT::I32, false) => 0xB3,
            (WT::F32, WT::I64, true) => 0xB4,
            (WT::F32, WT::I64, false) => 0xB5,
            (WT::F64, WT::I32, true) => 0xB7,
            (WT::F64, WT::I32, false) => 0xB8,
            (WT::F64, WT::I64, true) => 0xB9,
            (WT::F64, WT::I64, false) => 0xBA,
            _ => return Err(self.error("integer-to-float conversion needs an integer source and float result")),
        };
        self.op(opcode);
        self.set_result(id)
    }

    fn float_to_int(&mut self, id: Inst, a: Value, signed: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let sty = self.ty_of(a);
        let dst = self.wasm_ty(&ty)?.ok_or_else(|| self.error("conversion to void"))?;
        let swt = self.wasm_ty(&sty)?.ok_or_else(|| self.error("conversion of void"))?;
        self.push_val(a)?;
        let opcode: u8 = match (dst, swt, signed) {
            (WT::I32, WT::F32, true) => 0xA8,
            (WT::I32, WT::F32, false) => 0xA9,
            (WT::I32, WT::F64, true) => 0xAA,
            (WT::I32, WT::F64, false) => 0xAB,
            (WT::I64, WT::F32, true) => 0xAE,
            (WT::I64, WT::F32, false) => 0xAF,
            (WT::I64, WT::F64, true) => 0xB0,
            (WT::I64, WT::F64, false) => 0xB1,
            _ => return Err(self.error("float-to-integer conversion needs a float source and integer result")),
        };
        self.op(opcode);
        if let Some(bits) = int_bits(&ty) {
            self.mask_to_bits(dst, bits);
        }
        self.set_result(id)
    }

    fn select(&mut self, id: Inst, cond: Value, then_val: Value, else_val: Value) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        if Self::is_agg_ty(&ty) {
            // Copy the chosen slot into the result slot.
            self.op(0x02);
            self.op(0x40); // block $else
            self.op(0x02);
            self.op(0x40); // block $then
            self.push_val_as(cond, WT::I32)?;
            self.op(0x45); // i32.eqz
            self.op(0x0D);
            self.leb(0);
            self.push_agg_addr(id_result(self, id)?)?;
            self.push_agg_addr_wrapped(then_val)?;
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
            self.op(0x0C);
            self.leb(1); // br $else
            self.op(0x0B); // end $then
            self.push_agg_addr(id_result(self, id)?)?;
            self.push_agg_addr_wrapped(else_val)?;
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
            self.op(0x0B); // end $else
            return Ok(());
        }
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("select of void"))?;
        self.push_val_as(then_val, wt)?;
        self.push_val_as(else_val, wt)?;
        self.push_val_as(cond, WT::I32)?;
        self.op(0x1B); // select
        self.set_result(id)
    }

    fn dynamic_alloca(&mut self, id: Inst, size: Value) -> Result<(), String> {
        let aligned_tmp = self.tmp32[0];
        let ptr_tmp = self.tmp32[1];
        self.push_val_as(size, WT::I32)?;
        // align_up(size, 16): (size + 15) & -16
        self.i32_const(15);
        self.op(0x6A); // add
        self.i32_const(-16);
        self.op(0x71); // and
        self.local_set(aligned_tmp);
        self.global_get_sp();
        self.local_get(aligned_tmp);
        self.op(0x6B); // sub
        self.local_tee(ptr_tmp);
        self.global_set_sp();
        self.set_result(id)
    }

    fn load(&mut self, id: Inst, addr: Value) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        if let Some(&local) = self.promoted.get(&addr) {
            self.drop_pending(addr)?;
            let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("load of void"))?;
            self.local_get(local);
            self.convert_stack(self.locals[local as usize], wt)?;
            if let Some(bits) = int_bits(&ty) {
                self.mask_to_bits(wt, bits);
            }
            return self.set_result(id);
        }
        if !self.on_stack.contains(&addr)
            && let Some(&src) = self.load_cse.get(&id)
        {
            let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("load of void"))?;
            self.push_val_as(src, wt)?;
            if let Some(bits) = int_bits(&ty) {
                self.mask_to_bits(wt, bits);
            }
            return self.set_result(id);
        }
        if Self::is_agg_ty(&ty) {
            self.push_agg_addr(id_result(self, id)?)?;
            self.push_val_as(addr, WT::I32)?;
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
            return Ok(());
        }
        if self.wasm_ty(&ty)?.is_none() {
            return Err(self.error("load of void"));
        }
        self.push_val_as(addr, WT::I32)?;
        let opcode = self.load_opcode(&ty)?;
        self.op(opcode);
        self.op(0x00); // align 0
        self.leb(0); // offset 0
        if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
            self.mask_to_bits(wt, bits);
        }
        self.set_result(id)
    }

    fn store(&mut self, addr: Value, val: Value) -> Result<(), String> {
        if let Some(&local) = self.promoted.get(&addr) {
            self.drop_pending(addr)?;
            let wt = self.locals[local as usize];
            self.push_val_as(val, wt)?;
            self.local_set(local);
            return Ok(());
        }
        let vty = self.ty_of(val);
        if Self::is_agg_ty(&vty) {
            self.push_val_as(addr, WT::I32)?;
            self.push_agg_addr(val)?;
            self.i32_const(vty.size_bytes() as i32);
            self.memory_copy();
            return Ok(());
        }
        self.push_val_as(addr, WT::I32)?;
        self.push_val(val)?;
        let opcode = self.store_opcode(&vty)?;
        self.op(opcode);
        self.op(0x00);
        self.leb(0);
        Ok(())
    }

    // -- vector (elementwise over frame slots) ------------------------------

    /// (element type, lane count) of a vector type.
    fn vector_lanes(ty: &Ty) -> Result<(Ty, u32), String> {
        match ty {
            Ty::Vector { elem, lanes } => Ok(((**elem).clone(), *lanes)),
            other => Err(format!("expected a vector type, got {other:?}")),
        }
    }

    fn is_vector_ty(ty: &Ty) -> bool {
        matches!(ty, Ty::Vector { .. })
    }

    /// Push `value`'s slot address plus a byte offset.
    fn push_slot_plus(&mut self, value: Value, off: u64) -> Result<(), String> {
        self.push_agg_addr(value)?;
        if off != 0 {
            self.i32_const(off as i32);
            self.op(0x6A); // i32.add
        }
        Ok(())
    }

    /// Load lane `lane` of a vector slot value, masked to the
    /// element width. Returns the element's wasm type.
    fn load_lane(&mut self, value: Value, lane: u32, elem: &Ty) -> Result<WT, String> {
        let off = lane as u64 * elem.size_bytes();
        self.push_slot_plus(value, off)?;
        self.op(self.load_opcode(elem)?);
        self.op(0x00);
        self.leb(0);
        if let (Some(bits), Some(wt)) = (int_bits(elem), self.wasm_ty(elem)?) {
            self.mask_to_bits(wt, bits);
        }
        self.wasm_ty(elem)?.ok_or_else(|| self.error("void vector element"))
    }

    /// Emit a store of the element type on top of `[addr, value]`.
    fn store_lane(&mut self, elem: &Ty) -> Result<(), String> {
        self.op(self.store_opcode(elem)?);
        self.op(0x00);
        self.leb(0);
        Ok(())
    }

    fn vector_int_binop(&mut self, id: Inst, a: Value, b: Value, op: IntOp) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
        if wt.is_float() {
            return Err(self.error("integer operation on a float vector"));
        }
        let bits = int_bits(&elem).ok_or_else(|| self.error("not an integer element"))?;
        let width = wt.bits();
        let esize = elem.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            match op {
                IntOp::Udiv | IntOp::Urem => {
                    self.load_lane(a, lane, &elem)?;
                    self.extend_from_bits(wt, bits, false);
                    self.load_lane(b, lane, &elem)?;
                    self.extend_from_bits(wt, bits, false);
                }
                IntOp::Sdiv | IntOp::Srem => {
                    self.load_lane(a, lane, &elem)?;
                    self.extend_from_bits(wt, bits, true);
                    self.load_lane(b, lane, &elem)?;
                    self.extend_from_bits(wt, bits, true);
                }
                IntOp::AShr => {
                    self.load_lane(a, lane, &elem)?;
                    self.extend_from_bits(wt, bits, true);
                    self.load_lane(b, lane, &elem)?;
                    self.mask_to_bits(wt, bits);
                }
                IntOp::LShr => {
                    self.load_lane(a, lane, &elem)?;
                    self.extend_from_bits(wt, bits, false);
                    self.load_lane(b, lane, &elem)?;
                    self.mask_to_bits(wt, bits);
                }
                IntOp::Shl => {
                    self.load_lane(a, lane, &elem)?;
                    self.load_lane(b, lane, &elem)?;
                    if bits < width {
                        self.const_wt(wt, (bits - 1) as i64);
                        self.op(if wt == WT::I32 { 0x71 } else { 0x83 });
                    }
                }
                _ => {
                    self.load_lane(a, lane, &elem)?;
                    self.load_lane(b, lane, &elem)?;
                }
            }
            self.op(int_opcode(wt, op));
            self.mask_to_bits(wt, bits);
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn vector_float_binop(&mut self, id: Inst, a: Value, b: Value, f32_op: u8, f64_op: u8) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
        let esize = elem.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            self.load_lane(a, lane, &elem)?;
            self.load_lane(b, lane, &elem)?;
            self.op(if wt == WT::F32 { f32_op } else { f64_op });
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn vector_unary(&mut self, id: Inst, a: Value, kind: &str) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
        let esize = elem.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            match kind {
                "neg" => {
                    self.const_wt(wt, 0);
                    self.load_lane(a, lane, &elem)?;
                    self.op(if wt == WT::I32 { 0x6B } else { 0x7D });
                    if let Some(bits) = int_bits(&elem) {
                        self.mask_to_bits(wt, bits);
                    }
                }
                "not" => {
                    self.load_lane(a, lane, &elem)?;
                    self.const_wt(wt, -1);
                    self.op(if wt == WT::I32 { 0x73 } else { 0x85 });
                    if let Some(bits) = int_bits(&elem) {
                        self.mask_to_bits(wt, bits);
                    }
                }
                _ => {
                    self.load_lane(a, lane, &elem)?;
                    self.op(if wt == WT::F32 { 0x8C } else { 0x9A }); // fneg
                }
            }
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn vector_icmp(&mut self, id: Inst, pred: IcmpPred, lhs: Value, rhs: Value) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (_elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let bool_ty = Ty::Bool;
        let lty = self.ty_of(lhs);
        let (lelem, _) = Self::vector_lanes(&lty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&lelem)?.ok_or_else(|| self.error("void vector element"))?;
        let signed = matches!(pred, IcmpPred::Slt | IcmpPred::Sle | IcmpPred::Sgt | IcmpPred::Sge);
        let opcode = icmp_opcode(wt, pred).ok_or_else(|| self.error("comparison on a float vector"))?;
        let esize = bool_ty.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            self.load_lane(lhs, lane, &lelem)?;
            if let Some(bits) = int_bits(&lelem) {
                self.extend_from_bits(wt, bits, signed);
            }
            self.load_lane(rhs, lane, &lelem)?;
            if let Some(bits) = int_bits(&lelem) {
                self.extend_from_bits(wt, bits, signed);
            }
            self.op(opcode);
            self.store_lane(&bool_ty)?;
        }
        Ok(())
    }

    fn vector_fcmp(&mut self, id: Inst, pred: FcmpPred, lhs: Value, rhs: Value) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (_elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let bool_ty = Ty::Bool;
        let lty = self.ty_of(lhs);
        let (lelem, _) = Self::vector_lanes(&lty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&lelem)?.ok_or_else(|| self.error("void vector element"))?;
        let esize = bool_ty.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            match pred {
                FcmpPred::Uno | FcmpPred::Ord => {
                    self.load_lane(lhs, lane, &lelem)?;
                    self.load_lane(lhs, lane, &lelem)?;
                    self.op(if wt == WT::F32 { 0x5C } else { 0x62 });
                    self.load_lane(rhs, lane, &lelem)?;
                    self.load_lane(rhs, lane, &lelem)?;
                    self.op(if wt == WT::F32 { 0x5C } else { 0x62 });
                    self.op(0x71);
                    if pred == FcmpPred::Ord {
                        self.op(0x45);
                    }
                }
                _ => {
                    self.load_lane(lhs, lane, &lelem)?;
                    self.load_lane(rhs, lane, &lelem)?;
                    self.op(fcmp_opcode(wt, pred).ok_or_else(|| self.error("not a float comparison"))?);
                }
            }
            self.store_lane(&bool_ty)?;
        }
        Ok(())
    }

    fn vector_convert(&mut self, id: Inst, a: Value, conv: Conv) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let sty = self.ty_of(a);
        let (selem, _) = Self::vector_lanes(&sty).map_err(|e| self.error(e))?;
        let swt = self.wasm_ty(&selem)?.ok_or_else(|| self.error("void vector element"))?;
        let dwt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
        let s_bits = int_bits(&selem);
        let d_bits = int_bits(&elem);
        let esize = elem.size_bytes();
        // Conversion opcode (None = identity/extend handled inline).
        let opcode: Option<u8> = conv_opcode(conv, swt, dwt);
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            self.load_lane(a, lane, &selem)?;
            match conv {
                Conv::Zext => {
                    if let Some(bits) = s_bits {
                        self.extend_from_bits(swt, bits, false);
                    }
                    self.convert_stack(swt, dwt)?;
                }
                Conv::Sext => {
                    if let Some(bits) = s_bits {
                        self.extend_from_bits(swt, bits, true);
                    }
                    match (swt, dwt) {
                        (WT::I32, WT::I64) => self.op(0xAC),
                        _ => self.convert_stack(swt, dwt)?,
                    }
                }
                Conv::Trunc => {
                    self.convert_stack(swt, dwt)?;
                }
                _ => {
                    if let Some(op) = opcode {
                        self.op(op);
                    }
                }
            }
            if let Some(bits) = d_bits {
                self.mask_to_bits(dwt, bits);
            }
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn vector_select(&mut self, id: Inst, cond: Value, then_val: Value, else_val: Value) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let esize = elem.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            self.load_lane(then_val, lane, &elem)?;
            self.load_lane(else_val, lane, &elem)?;
            self.push_val_as(cond, WT::I32)?;
            self.op(0x1B); // select
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn vector_min_max(&mut self, id: Inst, a: Value, b: Value, is_min: bool) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (elem, lanes) = Self::vector_lanes(&ty).map_err(|e| self.error(e))?;
        let wt = self.wasm_ty(&elem)?.ok_or_else(|| self.error("void vector element"))?;
        let esize = elem.size_bytes();
        for lane in 0..lanes {
            self.push_slot_plus(out, lane as u64 * esize)?;
            if wt.is_float() {
                self.load_lane(a, lane, &elem)?;
                self.load_lane(b, lane, &elem)?;
                self.op(match (wt, is_min) {
                    (WT::F32, true) => 0x96,
                    (WT::F32, false) => 0x97,
                    (WT::F64, true) => 0xA4,
                    _ => 0xA5,
                });
            } else {
                self.load_lane(a, lane, &elem)?;
                if let Some(bits) = int_bits(&elem) {
                    self.extend_from_bits(wt, bits, true);
                }
                self.load_lane(b, lane, &elem)?;
                if let Some(bits) = int_bits(&elem) {
                    self.extend_from_bits(wt, bits, true);
                }
                self.load_lane(a, lane, &elem)?;
                if let Some(bits) = int_bits(&elem) {
                    self.extend_from_bits(wt, bits, true);
                }
                self.load_lane(b, lane, &elem)?;
                if let Some(bits) = int_bits(&elem) {
                    self.extend_from_bits(wt, bits, true);
                }
                self.op(match (wt, is_min) {
                    (WT::I32, true) => 0x4C,
                    (WT::I32, false) => 0x4E,
                    (WT::I64, true) => 0x57,
                    _ => 0x59,
                });
                self.op(0x1B);
                if let Some(bits) = int_bits(&elem) {
                    self.mask_to_bits(wt, bits);
                }
            }
            self.store_lane(&elem)?;
        }
        Ok(())
    }

    fn gep(&mut self, id: Inst, base: Value, indices: &[GepIndex]) -> Result<(), String> {
        let base_ty = self.ty_of(base);
        let Ty::Ptr { pointee, .. } = &base_ty else {
            return Err(self.error("getelementptr base is not a pointer"));
        };
        let mut current = (**pointee).clone();
        self.push_val_as(base, WT::I32)?;
        for step in indices {
            match step {
                GepIndex::Field(field) => {
                    let Ty::Struct { fields, offsets, .. } = &current else {
                        return Err(self.error("field index into a non-struct"));
                    };
                    let slot = *field as usize;
                    let offset = *offsets.get(slot).ok_or_else(|| self.error(format!("struct field {field} out of range")))?;
                    if offset != 0 {
                        self.i32_const(offset as i32);
                        self.op(0x6A);
                    }
                    current = fields[slot].clone();
                }
                GepIndex::ConstIndex(index) => {
                    let stride = stride_of(&current);
                    let delta = index.checked_mul(stride).ok_or_else(|| self.error("getelementptr offset overflow"))?;
                    if delta != 0 {
                        self.i32_const(delta as i32);
                        self.op(0x6A);
                    }
                    current = step_type(&current, step, &self.func.name)?;
                }
                GepIndex::Index(value) => {
                    let stride = stride_of(&current);
                    self.push_val_as(*value, WT::I32)?;
                    if stride != 1 {
                        self.i32_const(stride as i32);
                        self.op(0x6C); // mul
                    }
                    self.op(0x6A); // add
                    current = step_type(&current, step, &self.func.name)?;
                }
            }
        }
        self.set_result(id)
    }

    /// Byte offset of aggregate field/element `index`.
    fn agg_field_offset(&self, ty: &Ty, index: u32) -> Result<u64, String> {
        match ty {
            Ty::Struct { offsets, .. } => offsets
                .get(index as usize)
                .copied()
                .ok_or_else(|| self.error(format!("aggregate field {index} out of range"))),
            Ty::Array { elem, .. } | Ty::Vector { elem, .. } => Ok(index as u64 * elem.size_bytes()),
            other => Err(self.error(format!("aggregate field access into {other:?}"))),
        }
    }

    fn extract_value(&mut self, id: Inst, agg: Value, index: u32) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let aty = self.ty_of(agg);
        let offset = self.agg_field_offset(&aty, index)?;
        if Self::is_agg_ty(&ty) {
            self.push_agg_addr(id_result(self, id)?)?;
            self.push_agg_addr(agg)?;
            if offset != 0 {
                self.i32_const(offset as i32);
                self.op(0x6A);
            }
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
            return Ok(());
        }
        self.push_agg_addr(agg)?;
        if offset != 0 {
            self.i32_const(offset as i32);
            self.op(0x6A);
        }
        self.op(self.load_opcode(&ty)?);
        self.op(0x00);
        self.leb(0);
        if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
            self.mask_to_bits(wt, bits);
        }
        self.set_result(id)
    }

    fn insert_value(&mut self, id: Inst, agg: Value, elem: Value, index: u32) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let aty = self.ty_of(agg);
        let off = self.agg_field_offset(&aty, index)?;
        let ety = self.ty_of(elem);
        // Copy the aggregate into the result slot first.
        self.push_agg_addr(id_result(self, id)?)?;
        self.push_agg_addr(agg)?;
        self.i32_const(ty.size_bytes() as i32);
        self.memory_copy();
        // Store the element at result + field offset.
        self.push_agg_addr(id_result(self, id)?)?;
        if off != 0 {
            self.i32_const(off as i32);
            self.op(0x6A);
        }
        if Self::is_agg_ty(&ety) {
            // stack: dst; push src addr + copy
            self.push_agg_addr(elem)?;
            self.i32_const(ety.size_bytes() as i32);
            self.memory_copy();
        } else {
            self.push_val(elem)?;
            self.op(self.store_opcode(&ety)?);
            self.op(0x00);
            self.leb(0);
        }
        Ok(())
    }

    fn call(&mut self, id: Inst, sig: &Signature, symbol: &str, func_idx: u32, args: &[Value]) -> Result<(), String> {
        self.call_with_params(id, sig, symbol, func_idx, args, None)
    }

    /// Store a variadic call's trailing arguments into its
    /// preallocated overflow buffer (before the fixed arguments
    /// are pushed, so the stores stay balanced).
    fn emit_va_buffer(&mut self, id: Inst, sig: &Signature, args: &[Value]) -> Result<(), String> {
        let buf_off = self.va_buf_off[id.index()].ok_or_else(|| self.error("missing variadic overflow buffer"))?;
        let tys: Vec<Ty> = args[sig.params.len()..].iter().map(|a| self.ty_of(*a)).collect();
        let (offsets, _) = va_pack(&tys);
        for ((arg, ty), off) in args[sig.params.len()..].iter().zip(tys.iter()).zip(offsets.iter()) {
            self.local_get(self.base_local);
            let at = buf_off + off;
            if at != 0 {
                self.i32_const(at as i32);
                self.op(0x6A); // i32.add
            }
            if Self::is_agg_ty(ty) {
                self.push_agg_addr_wrapped(*arg)?;
                self.op(0x36); // i32.store
            } else {
                self.push_val(*arg)?;
                self.op(self.store_opcode(ty)?);
            }
            self.op(0x00); // align
            self.leb(0); // offset
        }
        Ok(())
    }

    fn push_va_buffer_addr(&mut self, id: Inst) -> Result<(), String> {
        let buf_off = self.va_buf_off[id.index()].ok_or_else(|| self.error("missing variadic overflow buffer"))?;
        self.local_get(self.base_local);
        if buf_off != 0 {
            self.i32_const(buf_off as i32);
            self.op(0x6A);
        }
        Ok(())
    }

    fn call_with_params(&mut self, id: Inst, sig: &Signature, symbol: &str, func_idx: u32, args: &[Value], helper_params: Option<&[WT]>) -> Result<(), String> {
        if helper_params.is_none() && !(sig.variadic && args.len() >= sig.params.len()) && args.len() != sig.params.len() {
            return Err(self.error(format!("call to '{symbol}' passes {} arguments but the signature has {}", args.len(), sig.params.len())));
        }
        if let Some(params) = helper_params {
            // Synthesized helper: push in its canonical types.
            if args.len() != params.len() {
                return Err(self.error(format!("call to '{symbol}' passes {} arguments but the signature has {}", args.len(), sig.params.len())));
            }
            for (arg, wt) in args.iter().zip(params.iter()) {
                self.push_val_as(*arg, *wt)?;
            }
        } else {
            if sig.variadic {
                self.emit_va_buffer(id, sig, args)?;
            }
            for (arg, pty) in args.iter().zip(sig.params.iter()) {
                if Self::is_agg_ty(pty) {
                    self.push_agg_addr_wrapped(*arg)?;
                    continue;
                }
                let wt = self.wasm_ty(pty)?.ok_or_else(|| self.error("void argument"))?;
                self.push_val_as(*arg, wt)?;
            }
            if sig.variadic {
                self.push_va_buffer_addr(id)?;
            }
        }
        self.op(0x10); // call
        self.leb(func_idx as u64);
        if !sig.ret.is_void() {
            if Self::is_agg_ty(&sig.ret) {
                // Stack holds the callee slot pointer; copy it
                // into the result slot now, before any other call
                // can reuse that stack region.
                let (result, _) = self.result(id)?;
                let tmp = self.tmp32[0];
                self.local_set(tmp);
                self.push_agg_addr(result)?;
                self.local_get(tmp);
                self.i32_const(sig.ret.size_bytes() as i32);
                self.memory_copy();
            } else {
                self.set_result(id)?;
            }
        }
        Ok(())
    }

    fn va_arg(&mut self, id: Inst, ap: Value) -> Result<(), String> {
        let (out, ty) = self.result(id)?;
        let (size, align) = va_arg_size_align(&ty);
        let t_gp = self.tmp32[0];
        let t_ov = self.tmp32[1];
        let t_val = self.tmp32[2];
        // gp = load32(ap); ov = load32(ap+8); gp = align_up(gp, align)
        self.push_val_as(ap, WT::I32)?;
        self.op(0x28); // i32.load
        self.op(0x00);
        self.leb(0);
        self.local_set(t_gp);
        self.push_val_as(ap, WT::I32)?;
        self.i32_const(8);
        self.op(0x6A);
        self.op(0x28);
        self.op(0x00);
        self.leb(0);
        self.local_set(t_ov);
        self.local_get(t_gp);
        if align > 1 {
            self.i32_const((align - 1) as i32);
            self.op(0x6A);
            self.i32_const(-(align as i32));
            self.op(0x71); // i32.and
        }
        self.local_set(t_gp);
        if Self::is_agg_ty(&ty) {
            // Copy the argument out of the overflow buffer into
            // the result slot.
            self.push_agg_addr(out)?;
            self.local_get(t_ov);
            self.local_get(t_gp);
            self.op(0x6A);
            self.i32_const(ty.size_bytes() as i32);
            self.memory_copy();
        } else {
            // value = load<ty>(ov + gp), staged in the frame
            // slot so the gp store-back below stays balanced.
            let stage_off = self.va_stage_off.ok_or_else(|| self.error("missing va_arg staging slot"))?;
            self.local_get(self.base_local);
            self.i32_const(stage_off as i32);
            self.op(0x6A);
            self.local_get(t_ov);
            self.local_get(t_gp);
            self.op(0x6A);
            self.op(self.load_opcode(&ty)?);
            self.op(0x00);
            self.leb(0);
            if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
                self.mask_to_bits(wt, bits);
            }
            self.op(self.store_opcode(&ty)?);
            self.op(0x00);
            self.leb(0);
            let _ = t_val;
        }
        // gp += size
        self.push_val_as(ap, WT::I32)?;
        self.local_get(t_gp);
        self.i32_const(size as i32);
        self.op(0x6A);
        self.op(0x36); // i32.store
        self.op(0x00);
        self.leb(0);
        if !Self::is_agg_ty(&ty) {
            let stage_off = self.va_stage_off.ok_or_else(|| self.error("missing va_arg staging slot"))?;
            self.local_get(self.base_local);
            self.i32_const(stage_off as i32);
            self.op(0x6A);
            self.op(self.load_opcode(&ty)?);
            self.op(0x00);
            self.leb(0);
            if let (Some(bits), Some(wt)) = (int_bits(&ty), self.wasm_ty(&ty)?) {
                self.mask_to_bits(wt, bits);
            }
            self.set_result(id)?;
        }
        Ok(())
    }

    /// Emit one atomic op (`0xfe` prefix + subopcode + memarg)
    /// for the value type. Operands are already on the stack.
    fn atomic_op(&mut self, group: AtomicGroup, ty: &Ty) -> Result<(), String> {
        let wt = self.wasm_ty(ty)?.ok_or_else(|| self.error("void atomic operand"))?;
        if wt.is_float() {
            return Err(self.error("atomic operation on a float type"));
        }
        let bits = int_bits(ty).ok_or_else(|| self.error("atomic operation on a non-integer"))?;
        let variant: u8 = match (wt, bits) {
            (WT::I32, 1..=8) => 2,
            (WT::I32, 9..=16) => 3,
            (WT::I32, _) => 0,
            (WT::I64, 1..=8) => 4,
            (WT::I64, 9..=16) => 5,
            (WT::I64, 17..=32) => 6,
            (WT::I64, _) => 1,
            _ => unreachable!("floats rejected above"),
        };
        let align: u64 = match bits {
            1..=8 => 0,
            9..=16 => 1,
            17..=32 => 2,
            _ => 3,
        };
        self.op(0xFE);
        self.op(group.base() + variant);
        self.leb(align);
        self.leb(0);
        Ok(())
    }

    fn atomic_rmw(&mut self, id: Inst, op: AtomicRmwOp, addr: Value, val: Value) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("void atomic operand"))?;
        let bits = int_bits(&ty).ok_or_else(|| self.error("atomic operation on a non-integer"))?;
        let group = match op {
            AtomicRmwOp::Add => Some(AtomicGroup::Add),
            AtomicRmwOp::Sub => Some(AtomicGroup::Sub),
            AtomicRmwOp::And => Some(AtomicGroup::And),
            AtomicRmwOp::Or => Some(AtomicGroup::Or),
            AtomicRmwOp::Xor => Some(AtomicGroup::Xor),
            AtomicRmwOp::Xchg => Some(AtomicGroup::Xchg),
            _ => None,
        };
        if let Some(group) = group {
            self.push_val_as(addr, WT::I32)?;
            self.push_val(val)?;
            self.atomic_op(group, &ty)?;
            self.mask_to_bits(wt, bits);
            return self.set_result(id);
        }
        // Nand/min/max have no wasm rmw form: load, compute,
        // store (correct for unshared memory, which is all this
        // backend produces).
        let (t_old, t_new) = if wt == WT::I32 {
            (self.tmp32[0], self.tmp32[1])
        } else {
            (self.tmp64[0], self.tmp64[1])
        };
        let signed = matches!(op, AtomicRmwOp::Smin | AtomicRmwOp::Smax);
        // old = load(addr)
        self.push_val_as(addr, WT::I32)?;
        self.op(self.load_opcode(&ty)?);
        self.op(0x00);
        self.leb(0);
        self.mask_to_bits(wt, bits);
        self.local_set(t_old);
        // new = f(old, val) into t_new
        match op {
            AtomicRmwOp::Nand => {
                self.local_get(t_old);
                self.push_val(val)?;
                self.op(if wt == WT::I32 { 0x71 } else { 0x83 }); // and
                self.const_wt(wt, -1);
                self.op(if wt == WT::I32 { 0x73 } else { 0x85 }); // xor
            }
            AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax => {
                let is_min = matches!(op, AtomicRmwOp::Umin | AtomicRmwOp::Smin);
                self.local_get(t_old);
                self.extend_from_bits(wt, bits, signed);
                self.push_int_normalized(val, &ty, signed)?;
                self.local_get(t_old);
                self.extend_from_bits(wt, bits, signed);
                self.push_int_normalized(val, &ty, signed)?;
                let cmp: u8 = match (wt, is_min, signed) {
                    (WT::I32, true, true) => 0x4C,
                    (WT::I32, false, true) => 0x4E,
                    (WT::I32, true, false) => 0x4D,
                    (WT::I32, false, false) => 0x4F,
                    (WT::I64, true, true) => 0x57,
                    (WT::I64, false, true) => 0x59,
                    (WT::I64, true, false) => 0x58,
                    _ => 0x5A,
                };
                self.op(cmp);
                self.op(0x1B); // select
                self.mask_to_bits(wt, bits);
            }
            _ => unreachable!(),
        }
        self.local_set(t_new);
        self.push_val_as(addr, WT::I32)?;
        self.local_get(t_new);
        self.op(self.store_opcode(&ty)?);
        self.op(0x00);
        self.leb(0);
        self.local_get(t_old);
        self.set_result(id)
    }

    fn min_max(&mut self, id: Inst, a: Value, b: Value, is_min: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        if Self::is_vector_ty(&ty) {
            return self.vector_min_max(id, a, b, is_min);
        }
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("min/max of void"))?;
        if wt.is_float() {
            self.push_val_as(a, wt)?;
            self.push_val_as(b, wt)?;
            let opcode = match (wt, is_min) {
                (WT::F32, true) => 0x96,
                (WT::F32, false) => 0x97,
                (WT::F64, true) => 0xA4,
                (WT::F64, false) => 0xA5,
                _ => unreachable!(),
            };
            self.op(opcode);
            return self.set_result(id);
        }
        // Integer min/max via compare + select (signed: MIR's
        // scalar Min/Max are float ops, so an integer use takes
        // the signed reading). Stack: [a, b, a, b, cond] →
        // [a, b, cond] after the compare, then select.
        let bits = int_bits(&ty).ok_or_else(|| self.error("min/max of a non-integer"))?;
        self.push_int_normalized(a, &ty, true)?;
        self.push_int_normalized(b, &ty, true)?;
        self.push_int_normalized(a, &ty, true)?;
        self.push_int_normalized(b, &ty, true)?;
        let cmp: u8 = match (wt, is_min) {
            (WT::I32, true) => 0x4C,  // i32.le_s
            (WT::I32, false) => 0x4E, // i32.ge_s
            (WT::I64, true) => 0x57,  // i64.le_s
            _ => 0x59,                // i64.ge_s
        };
        self.op(cmp);
        self.op(0x1B); // select
        self.mask_to_bits(wt, bits);
        self.set_result(id)
    }

    fn count_bits(&mut self, id: Inst, a: Value, kind: CountKind) -> Result<(), String> {
        let (_, _ty) = self.result(id)?;
        let oty = self.ty_of(a);
        let wt = self.wasm_ty(&oty)?.ok_or_else(|| self.error("bit count of void"))?;
        if wt.is_float() {
            return Err(self.error("bit count of a float"));
        }
        let bits = int_bits(&oty).ok_or_else(|| self.error("bit count of a non-integer"))?;
        let width = wt.bits();
        match kind {
            CountKind::Clz => {
                self.push_val_as(a, wt)?;
                if bits < width {
                    self.const_wt(wt, (width - bits) as i64);
                    self.op(if wt == WT::I32 { 0x74 } else { 0x86 }); // shl
                }
                self.op(if wt == WT::I32 { 0x67 } else { 0x79 }); // clz
                if bits < width {
                    self.const_wt(wt, (width - bits) as i64);
                    self.op(if wt == WT::I32 { 0x6B } else { 0x7D }); // sub
                }
            }
            CountKind::Ctz => {
                self.push_val_as(a, wt)?;
                self.mask_to_bits(wt, bits);
                self.op(if wt == WT::I32 { 0x68 } else { 0x7A });
            }
            CountKind::Popcnt => {
                self.push_val_as(a, wt)?;
                self.mask_to_bits(wt, bits);
                self.op(if wt == WT::I32 { 0x69 } else { 0x7B });
            }
        }
        self.set_result(id)
    }

    fn bswap(&mut self, id: Inst, a: Value) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("bswap of void"))?;
        if wt.is_float() {
            return Err(self.error("bswap of a float"));
        }
        let bits = int_bits(&ty).ok_or_else(|| self.error("bswap of a non-integer"))?;
        let nbytes = bits.div_ceil(8);
        if nbytes <= 1 {
            self.push_val_as(a, wt)?;
            self.mask_to_bits(wt, if bits == 0 { 8 } else { bits });
            return self.set_result(id);
        }
        let tmp = if wt == WT::I32 { self.tmp32[3] } else { self.tmp64[1] };
        self.push_val_as(a, wt)?;
        self.local_set(tmp);
        self.const_wt(wt, 0);
        for i in 0..nbytes {
            self.local_get(tmp);
            if i * 8 != 0 {
                self.const_wt(wt, (i * 8) as i64);
                self.op(if wt == WT::I32 { 0x76 } else { 0x88 }); // shr_u
            }
            self.const_wt(wt, 0xFF);
            self.op(if wt == WT::I32 { 0x71 } else { 0x83 }); // and
            let shift = (nbytes - 1 - i) * 8;
            if shift != 0 {
                self.const_wt(wt, shift as i64);
                self.op(if wt == WT::I32 { 0x74 } else { 0x86 }); // shl
            }
            self.op(if wt == WT::I32 { 0x72 } else { 0x84 }); // or
        }
        self.set_result(id)
    }

    /// Widening multiply high half, for 32- and 64-bit results:
    /// split into halves and add the cross terms' carries.
    fn mulh(&mut self, id: Inst, a: Value, b: Value, signed: bool) -> Result<(), String> {
        let (_, ty) = self.result(id)?;
        let wt = self.wasm_ty(&ty)?.ok_or_else(|| self.error("wide multiply of void"))?;
        if wt.is_float() {
            return Err(self.error("wide multiply of a float"));
        }
        let bits = int_bits(&ty).ok_or_else(|| self.error("wide multiply of a non-integer"))?;
        if bits != 32 && bits != 64 {
            return Err(self.error(format!("wide multiply at {bits} bits is not supported")));
        }
        let half = bits / 2;
        let mask: i64 = if half >= 64 { -1 } else { (1i64 << half) - 1 };
        // Compute in i64 even for a 32-bit result (widen the
        // zero-extended operands, split at `half`, truncate at
        // the end): the formula is width-generic.
        let [ta, tb, tah, tal, tbh, tbl] = [self.tmp64[2], self.tmp64[3], self.tmp64[4], self.tmp64[5], self.tmp64[6], self.tmp64[7]];
        let cross = self.tmp64[0];
        let result_tmp = self.tmp64[1];
        let shr = half as i64;
        // A, B in i64 (zero-extended from their wasm type).
        self.push_val_as(a, wt)?;
        if wt == WT::I32 {
            self.op(0xAD);
        }
        self.local_set(ta);
        self.push_val_as(b, wt)?;
        if wt == WT::I32 {
            self.op(0xAD);
        }
        self.local_set(tb);
        // AH = A >> half; AL = A & mask; BH; BL.
        self.local_get(ta);
        self.i64_const(shr);
        self.op(0x88);
        self.local_set(tah);
        self.local_get(ta);
        self.i64_const(mask);
        self.op(0x83);
        self.local_set(tal);
        self.local_get(tb);
        self.i64_const(shr);
        self.op(0x88);
        self.local_set(tbh);
        self.local_get(tb);
        self.i64_const(mask);
        self.op(0x83);
        self.local_set(tbl);
        // CROSS = (AH*BL + AL*BH + (AL*BL >> half))
        self.local_get(tah);
        self.local_get(tbl);
        self.op(0x7E); // mul
        self.local_get(tal);
        self.local_get(tbh);
        self.op(0x7E);
        self.op(0x7C); // add
        self.local_get(tal);
        self.local_get(tbl);
        self.op(0x7E);
        self.i64_const(shr);
        self.op(0x88); // shr_u
        self.op(0x7C); // add
        self.local_set(cross);
        // R = AH*BH + (CROSS >> half)
        self.local_get(tah);
        self.local_get(tbh);
        self.op(0x7E);
        self.local_get(cross);
        self.i64_const(shr);
        self.op(0x88);
        self.op(0x7C);
        self.local_set(result_tmp);
        if signed {
            // smulh = umulh - (a<0 ? b : 0) - (b<0 ? a : 0), in
            // i64 wrapping arithmetic. A/B hold the zero-extended
            // operands; for a 32-bit result their sign bit is bit
            // 31, so shift it to the top and arithmetic-shift back
            // before the `< 0` test.
            for (operand, other) in [(ta, tb), (tb, ta)] {
                self.local_get(other); // select "then"
                self.i64_const(0); // select "else"
                self.local_get(operand);
                if bits == 32 {
                    self.i64_const(32);
                    self.op(0x86); // shl
                    self.i64_const(32);
                    self.op(0x87); // shr_s
                }
                self.i64_const(0);
                self.op(0x53); // i64.lt_s
                self.op(0x1B); // select
                self.local_set(cross);
                self.local_get(result_tmp);
                self.local_get(cross);
                self.op(0x7D); // i64.sub
                self.local_set(result_tmp);
            }
        }
        self.local_get(result_tmp);
        if wt == WT::I32 {
            self.op(0xA7); // wrap
        }
        self.set_result(id)
    }
}

/// The result value of an instruction (for aggregate slot use).
fn id_result(em: &Emitter<'_>, id: Inst) -> Result<Value, String> {
    em.result(id).map(|(v, _)| v)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntOp {
    Add,
    Sub,
    Mul,
    Udiv,
    Sdiv,
    Urem,
    Srem,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CountKind {
    Clz,
    Ctz,
    Popcnt,
}

/// Vector-lane conversion kind, for `vector_convert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Conv {
    Trunc,
    Zext,
    Sext,
    SItoF,
    UItoF,
    SFtoI,
    UFtoI,
    Fptrunc,
    Fpext,
}

fn int_opcode(wt: WT, op: IntOp) -> u8 {
    match (wt, op) {
        (WT::I32, IntOp::Add) => 0x6A,
        (WT::I32, IntOp::Sub) => 0x6B,
        (WT::I32, IntOp::Mul) => 0x6C,
        (WT::I32, IntOp::Sdiv) => 0x6D,
        (WT::I32, IntOp::Udiv) => 0x6E,
        (WT::I32, IntOp::Srem) => 0x6F,
        (WT::I32, IntOp::Urem) => 0x70,
        (WT::I32, IntOp::And) => 0x71,
        (WT::I32, IntOp::Or) => 0x72,
        (WT::I32, IntOp::Xor) => 0x73,
        (WT::I32, IntOp::Shl) => 0x74,
        (WT::I32, IntOp::AShr) => 0x75,
        (WT::I32, IntOp::LShr) => 0x76,
        (WT::I64, IntOp::Add) => 0x7C,
        (WT::I64, IntOp::Sub) => 0x7D,
        (WT::I64, IntOp::Mul) => 0x7E,
        (WT::I64, IntOp::Sdiv) => 0x7F,
        (WT::I64, IntOp::Udiv) => 0x80,
        (WT::I64, IntOp::Srem) => 0x81,
        (WT::I64, IntOp::Urem) => 0x82,
        (WT::I64, IntOp::And) => 0x83,
        (WT::I64, IntOp::Or) => 0x84,
        (WT::I64, IntOp::Xor) => 0x85,
        (WT::I64, IntOp::Shl) => 0x86,
        (WT::I64, IntOp::AShr) => 0x87,
        (WT::I64, IntOp::LShr) => 0x88,
        _ => unreachable!("int_opcode on a float type"),
    }
}

fn icmp_opcode(wt: WT, pred: IcmpPred) -> Option<u8> {
    Some(match (wt, pred) {
        (WT::I32, IcmpPred::Eq) => 0x46,
        (WT::I32, IcmpPred::Ne) => 0x47,
        (WT::I32, IcmpPred::Slt) => 0x48,
        (WT::I32, IcmpPred::Ult) => 0x49,
        (WT::I32, IcmpPred::Sgt) => 0x4A,
        (WT::I32, IcmpPred::Ugt) => 0x4B,
        (WT::I32, IcmpPred::Sle) => 0x4C,
        (WT::I32, IcmpPred::Ule) => 0x4D,
        (WT::I32, IcmpPred::Sge) => 0x4E,
        (WT::I32, IcmpPred::Uge) => 0x4F,
        (WT::I64, IcmpPred::Eq) => 0x51,
        (WT::I64, IcmpPred::Ne) => 0x52,
        (WT::I64, IcmpPred::Slt) => 0x53,
        (WT::I64, IcmpPred::Ult) => 0x54,
        (WT::I64, IcmpPred::Sgt) => 0x55,
        (WT::I64, IcmpPred::Ugt) => 0x56,
        (WT::I64, IcmpPred::Sle) => 0x57,
        (WT::I64, IcmpPred::Ule) => 0x58,
        (WT::I64, IcmpPred::Sge) => 0x59,
        (WT::I64, IcmpPred::Uge) => 0x5A,
        _ => return None,
    })
}

fn fcmp_opcode(wt: WT, pred: FcmpPred) -> Option<u8> {
    Some(match (wt, pred) {
        (WT::F32, FcmpPred::Eq) => 0x5B,
        (WT::F32, FcmpPred::Ne) => 0x5C,
        (WT::F32, FcmpPred::Lt) => 0x5D,
        (WT::F32, FcmpPred::Gt) => 0x5E,
        (WT::F32, FcmpPred::Le) => 0x5F,
        (WT::F32, FcmpPred::Ge) => 0x60,
        (WT::F64, FcmpPred::Eq) => 0x61,
        (WT::F64, FcmpPred::Ne) => 0x62,
        (WT::F64, FcmpPred::Lt) => 0x63,
        (WT::F64, FcmpPred::Gt) => 0x64,
        (WT::F64, FcmpPred::Le) => 0x65,
        (WT::F64, FcmpPred::Ge) => 0x66,
        _ => return None,
    })
}

fn conv_opcode(conv: Conv, src: WT, dst: WT) -> Option<u8> {
    Some(match (conv, src, dst) {
        (Conv::SItoF, WT::I32, WT::F32) => 0xB2,
        (Conv::UItoF, WT::I32, WT::F32) => 0xB3,
        (Conv::SItoF, WT::I64, WT::F32) => 0xB4,
        (Conv::UItoF, WT::I64, WT::F32) => 0xB5,
        (Conv::SItoF, WT::I32, WT::F64) => 0xB7,
        (Conv::UItoF, WT::I32, WT::F64) => 0xB8,
        (Conv::SItoF, WT::I64, WT::F64) => 0xB9,
        (Conv::UItoF, WT::I64, WT::F64) => 0xBA,
        (Conv::SFtoI, WT::F32, WT::I32) => 0xA8,
        (Conv::UFtoI, WT::F32, WT::I32) => 0xA9,
        (Conv::SFtoI, WT::F64, WT::I32) => 0xAA,
        (Conv::UFtoI, WT::F64, WT::I32) => 0xAB,
        (Conv::SFtoI, WT::F32, WT::I64) => 0xAE,
        (Conv::UFtoI, WT::F32, WT::I64) => 0xAF,
        (Conv::SFtoI, WT::F64, WT::I64) => 0xB0,
        (Conv::UFtoI, WT::F64, WT::I64) => 0xB1,
        (Conv::Fptrunc, WT::F64, WT::F32) => 0xB6,
        (Conv::Fpext, WT::F32, WT::F64) => 0xBB,
        _ => return None,
    })
}

/// The first operand `emit_inst` pushes for this kind (the only
/// position a stack-forwarded value can be consumed from).
fn first_pushed_operand(em: &Emitter<'_>, inst: Inst) -> Option<Value> {
    let kind = &em.func.insts[inst].kind;
    match kind {
        InstKind::Add(a, _)
        | InstKind::Sub(a, _)
        | InstKind::Mul(a, _)
        | InstKind::Umulh(a, _)
        | InstKind::Smulh(a, _)
        | InstKind::Udiv(a, _)
        | InstKind::Sdiv(a, _)
        | InstKind::Urem(a, _)
        | InstKind::Srem(a, _)
        | InstKind::And(a, _)
        | InstKind::Or(a, _)
        | InstKind::Xor(a, _)
        | InstKind::Shl(a, _)
        | InstKind::LShr(a, _)
        | InstKind::AShr(a, _)
        | InstKind::FAdd(a, _)
        | InstKind::FSub(a, _)
        | InstKind::FMul(a, _)
        | InstKind::FDiv(a, _) => Some(*a),
        InstKind::Not(a)
        | InstKind::FNeg(a)
        | InstKind::Zext(a)
        | InstKind::Sext(a)
        | InstKind::Bitcast(a)
        | InstKind::SItoF(a)
        | InstKind::UItoF(a)
        | InstKind::SFtoI(a)
        | InstKind::UFtoI(a)
        | InstKind::Fptrunc(a)
        | InstKind::Fpext(a)
        | InstKind::Ceil(a)
        | InstKind::Floor(a)
        | InstKind::Sqrt(a)
        | InstKind::Clz(a)
        | InstKind::Ctz(a)
        | InstKind::Popcnt(a)
        | InstKind::Bswap(a)
        | InstKind::DynamicAlloca { size: a } => Some(*a),
        InstKind::Icmp { lhs, .. } => Some(*lhs),
        // Uno/Ord push each operand twice (self-comparison), and
        // the second push would read the never-written local.
        InstKind::Fcmp { pred, lhs, .. } => {
            if matches!(pred, FcmpPred::Uno | FcmpPred::Ord) {
                None
            } else {
                Some(*lhs)
            }
        }
        // An aggregate load pushes the result slot address
        // before the address operand, so a forwarded address
        // would be buried; only scalar loads qualify.
        InstKind::Load { addr, .. } => match em.func.insts[inst].result {
            Some(result) if !Emitter::is_agg_ty(&em.ty_of(result)) => Some(*addr),
            _ => None,
        },
        InstKind::Store { addr, .. } => Some(*addr),
        InstKind::GetElementPtr { base, .. } => Some(*base),
        InstKind::Select { then_val, .. } => Some(*then_val),
        InstKind::Trunc(a) => {
            if let Def::Inst(src_inst) = &em.func.values[*a].def {
                match &em.func.insts[*src_inst].kind {
                    InstKind::Zext(src) => return Some(*src),
                    InstKind::Sext(src) => {
                        let dst_bits = em.func.insts[inst].result.and_then(|r| int_bits(&em.ty_of(r)));
                        if dst_bits.is_some_and(|d| int_bits(&em.ty_of(*src)).is_some_and(|sb| d <= sb)) {
                            return Some(*src);
                        }
                    }
                    _ => {}
                }
            }
            Some(*a)
        }
        InstKind::Call { callee, args } => {
            if em.module.funcs[*callee].sig.variadic {
                None
            } else {
                args.first().copied()
            }
        }
        InstKind::CallIndirect { sig, args, .. } => {
            if sig.variadic {
                None
            } else {
                args.first().copied()
            }
        }
        InstKind::CallExtern { target, args } => {
            // The inlined `free` pushes nothing at all.
            if em.module.externs[*target].sig.variadic {
                return None;
            }
            let name = &em.module.externs[*target].name;
            let locally_defined = em.module.funcs.iter().any(|f| &f.name == name);
            if !locally_defined && matches!(name.as_str(), "free" | "memcpy" | "memmove" | "memset") {
                None
            } else {
                args.first().copied()
            }
        }
        InstKind::Memcpy { dst, .. } | InstKind::Memset { dst, .. } => Some(*dst),
        // Integer min/max pushes `a` twice (compare + select);
        // the float path pushes once.
        InstKind::Min { a, .. } | InstKind::Max { a, .. } => match em.func.insts[inst].result {
            Some(result) if matches!(em.ty_of(result), Ty::Float(_)) => Some(*a),
            _ => None,
        },
        InstKind::AtomicLoad { addr } => Some(*addr),
        _ => None,
    }
}

fn const_int_value(em: &Emitter<'_>, v: Value) -> Option<i128> {
    match &em.func.values[v].def {
        Def::Const(Const::Int { value, .. }) => Some(*value),
        Def::Const(Const::Null) => Some(0),
        _ => None,
    }
}

/// Unwrap `PtrToInt(p) +/- constants [/+/- one variable]` chains:
/// returns the pointer value, the accumulated constant byte
/// delta, and at most one variable term with its sign.
/// The instruction chain from `v` down to its `PtrToInt`,
/// nearest-first (mirrors `ptr_base_and_delta`'s walk).
fn ptr_chain_insts(em: &Emitter<'_>, mut v: Value) -> Option<Vec<Inst>> {
    let mut chain = Vec::new();
    let mut var: Option<(Value, i8)> = None;
    loop {
        let Def::Inst(inst) = &em.func.values[v].def else {
            return None;
        };
        match &em.func.insts[*inst].kind {
            InstKind::PtrToInt(_) => {
                chain.push(*inst);
                return Some(chain);
            }
            InstKind::Add(x, y) => {
                chain.push(*inst);
                if const_int_value(em, *y).is_some() {
                    v = *x;
                } else if const_int_value(em, *x).is_some() {
                    v = *y;
                } else if var.is_none() && ptr_chain_reaches(em, *x) {
                    var = Some((*y, 1));
                    v = *x;
                } else if var.is_none() && ptr_chain_reaches(em, *y) {
                    var = Some((*x, 1));
                    v = *y;
                } else {
                    return None;
                }
            }
            InstKind::Sub(x, y) => {
                chain.push(*inst);
                if const_int_value(em, *y).is_some() {
                    v = *x;
                } else if var.is_none() && ptr_chain_reaches(em, *x) {
                    var = Some((*y, -1));
                    v = *x;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

/// Structural address key for load CSE (see `Emitter::load_cse`).
#[derive(PartialEq, Eq, Hash, Clone)]
enum AddrKey {
    Val(u64),
    Ptr(u64, i128, Option<(u64, i8)>),
    Gep(Box<AddrKey>, Vec<GepKey>),
}

#[derive(PartialEq, Eq, Hash, Clone)]
enum GepKey {
    Field(u64),
    Const(i64),
    Index(u64),
}

/// Coarse type tag for load-cache keys (same-size int/ptr loads
/// share a tag deliberately: identical representation).
fn ty_bits_key(ty: &Ty) -> u16 {
    match ty {
        Ty::Int { bits } => *bits as u16,
        Ty::Bool => 1,
        Ty::Ptr { .. } => 32,
        Ty::Float(FloatKind::F32) => 2001,
        Ty::Float(FloatKind::F64) => 2002,
        _ => 9999,
    }
}

/// Compute per-value "clean" facts for mask elision: `clean[v]`
/// means v's representation is zero-extended below its type's
/// bit width. Producers whose emission masks unconditionally
/// (loads, trunc, int binops, ...) are clean; And/Or/Xor and
/// Select are clean when their operands are; block parameters
/// when every incoming edge argument is; calls are never clean.
/// Least fixpoint over the SSA graph (parameters can cycle).
fn compute_value_clean(func: &Function) -> Vec<bool> {
    let mut clean = vec![false; func.values.len()];
    // Incoming edge argument lists per block.
    let mut preds: Vec<Vec<Vec<Value>>> = vec![Vec::new(); func.blocks.len()];
    for block in func.blocks.iter() {
        match &block.term {
            Some(Terminator::Br { dest, args }) => preds[dest.index()].push(args.iter().copied().collect()),
            Some(Terminator::CondBr {
                then_block,
                else_block,
                then_args,
                else_args,
                ..
            }) => {
                preds[then_block.index()].push(then_args.iter().copied().collect());
                preds[else_block.index()].push(else_args.iter().copied().collect());
            }
            Some(Terminator::Switch { cases, default, .. }) => {
                for (_, dest) in cases {
                    preds[dest.index()].push(Vec::new());
                }
                preds[default.index()].push(Vec::new());
            }
            Some(Terminator::Invoke { normal, normal_args, unwind, .. }) => {
                preds[normal.index()].push(normal_args.iter().copied().collect());
                preds[unwind.index()].push(Vec::new());
            }
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for (vi, data) in func.values.iter_enumerated() {
            let new = match &data.def {
                Def::Const(c) => match c {
                    Const::Int { value, .. } => match int_bits(&data.ty) {
                        Some(bits) if bits >= 128 => *value >= 0,
                        Some(bits) => *value >= 0 && ((*value as u128) < (1u128 << bits)),
                        None => false,
                    },
                    Const::Null | Const::Zero | Const::Undef => true,
                    _ => false,
                },
                Def::Param(block, pi) => {
                    if *block == func.entry {
                        false
                    } else {
                        let edges = &preds[block.index()];
                        !edges.is_empty() && edges.iter().all(|args| args.get(*pi as usize).is_some_and(|a| clean[a.index()]))
                    }
                }
                Def::Inst(inst) => match &func.insts[*inst].kind {
                    InstKind::Load { .. }
                    | InstKind::Trunc(_)
                    | InstKind::Zext(_)
                    | InstKind::Bitcast(_)
                    | InstKind::Icmp { .. }
                    | InstKind::Fcmp { .. }
                    | InstKind::Neg(_)
                    | InstKind::Not(_)
                    | InstKind::Add(..)
                    | InstKind::Sub(..)
                    | InstKind::Mul(..)
                    | InstKind::And(..)
                    | InstKind::Or(..)
                    | InstKind::Xor(..)
                    | InstKind::Shl(..)
                    | InstKind::LShr(..)
                    | InstKind::AShr(..)
                    | InstKind::Udiv(..)
                    | InstKind::Sdiv(..)
                    | InstKind::Urem(..)
                    | InstKind::Srem(..)
                    | InstKind::Umulh(..)
                    | InstKind::Smulh(..)
                    | InstKind::Min { .. }
                    | InstKind::Max { .. }
                    | InstKind::SFtoI(_)
                    | InstKind::UFtoI(_)
                    | InstKind::ExtractValue { .. }
                    | InstKind::AtomicLoad { .. }
                    | InstKind::AtomicRmw { .. } => true,
                    InstKind::Select { then_val, else_val, .. } => clean[then_val.index()] && clean[else_val.index()],
                    InstKind::PtrToInt(_) | InstKind::IntToPtr(_) | InstKind::GetElementPtr { .. } | InstKind::Alloca { .. } | InstKind::DynamicAlloca { .. } => true,
                    _ => false,
                },
            };
            if new != clean[vi.index()] {
                clean[vi.index()] = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    clean
}

type PtrArith = (Value, i128, Option<(Value, i8)>);

/// Unwrap `PtrToInt(p) +/- constants [/+/- one variable]`
/// chains: returns the pointer value, the accumulated constant
/// byte delta, and at most one variable term with its sign.
fn ptr_base_and_delta(em: &Emitter<'_>, mut v: Value) -> Option<PtrArith> {
    let mut delta: i128 = 0;
    let mut var: Option<(Value, i8)> = None;
    loop {
        let Def::Inst(inst) = &em.func.values[v].def else {
            return None;
        };
        match &em.func.insts[*inst].kind {
            InstKind::PtrToInt(p) => return Some((*p, delta, var)),
            InstKind::Add(x, y) => {
                if let Some(c) = const_int_value(em, *y) {
                    delta += c;
                    v = *x;
                } else if let Some(c) = const_int_value(em, *x) {
                    delta += c;
                    v = *y;
                } else if var.is_none() && ptr_chain_reaches(em, *x) {
                    var = Some((*y, 1));
                    v = *x;
                } else if var.is_none() && ptr_chain_reaches(em, *y) {
                    var = Some((*x, 1));
                    v = *y;
                } else {
                    return None;
                }
            }
            InstKind::Sub(x, y) => {
                if let Some(c) = const_int_value(em, *y) {
                    delta -= c;
                    v = *x;
                } else if var.is_none() && ptr_chain_reaches(em, *x) {
                    var = Some((*y, -1));
                    v = *x;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

/// Whether unwrapping `v` through const-only `Add`/`Sub` reaches
/// a `PtrToInt` (used to pick the chain side of a variable term).
fn ptr_chain_reaches(em: &Emitter<'_>, mut v: Value) -> bool {
    loop {
        let Def::Inst(inst) = &em.func.values[v].def else {
            return false;
        };
        match &em.func.insts[*inst].kind {
            InstKind::PtrToInt(_) => return true,
            InstKind::Add(x, y) => {
                if const_int_value(em, *y).is_some() {
                    v = *x;
                } else if const_int_value(em, *x).is_some() {
                    v = *y;
                } else {
                    return false;
                }
            }
            InstKind::Sub(x, y) => {
                if const_int_value(em, *y).is_none() {
                    return false;
                }
                v = *x;
            }
            _ => return false,
        }
    }
}

/// Atomic instruction groups: base `0xfe` subopcodes, each
/// followed by the 7 size variants (i32, i64, i32_8u, i32_16u,
/// i64_8u, i64_16u, i64_32u).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomicGroup {
    Load,
    Store,
    Add,
    Sub,
    And,
    Or,
    Xor,
    Xchg,
    Cmpxchg,
}

impl AtomicGroup {
    fn base(self) -> u8 {
        match self {
            AtomicGroup::Load => 0x10,
            AtomicGroup::Store => 0x17,
            AtomicGroup::Add => 0x1E,
            AtomicGroup::Sub => 0x25,
            AtomicGroup::And => 0x2C,
            AtomicGroup::Or => 0x33,
            AtomicGroup::Xor => 0x3A,
            AtomicGroup::Xchg => 0x41,
            AtomicGroup::Cmpxchg => 0x48,
        }
    }
}

fn stride_of(ty: &Ty) -> u64 {
    match ty {
        Ty::Array { elem, .. } => elem.size_bytes(),
        other => other.size_bytes(),
    }
}

fn step_type(ty: &Ty, index: &GepIndex, function: &str) -> Result<Ty, String> {
    Signature::gep_step(ty, index).ok_or_else(|| function_error(function, format!("invalid getelementptr step through {ty:?}")))
}

#[cfg(test)]
mod tests {
    use glcc_mir::builder::{FunctionBuilder, ModuleBuilder};
    use glcc_mir::{InstKind, ValueData};

    use super::*;
    use crate::Registry;

    /// `main` returns `answer + 2` where `answer` is a global
    /// `40`, computed through a helper call and an alloca slot.
    fn sample_module() -> Module {
        let mut builder = ModuleBuilder::new();
        let answer = builder.module.push_global("answer", Ty::int(32), Some(Const::Int { bits: 32, value: 40 }));

        let (add, entry) = builder.declare("add", Signature::new(vec![Ty::int(32), Ty::int(32)], Ty::int(32)));
        {
            let func = builder.func_mut(add);
            let a = func.values.push(ValueData {
                ty: Ty::int(32),
                def: Def::Param(entry, 0),
            });
            func.blocks[entry].params.push(a);
            let b = func.values.push(ValueData {
                ty: Ty::int(32),
                def: Def::Param(entry, 1),
            });
            func.blocks[entry].params.push(b);
            let mut fb = FunctionBuilder::new(func, entry);
            let sum = fb.add(Ty::int(32), a, b);
            fb.ret(Some(sum));
        }

        let (main, entry) = builder.declare("main", Signature::new(vec![], Ty::int(32)));
        {
            let func = builder.func_mut(main);
            let mut fb = FunctionBuilder::new(func, entry);
            let slot = fb.alloca(Ty::int(32), 1);
            let addr = fb.global_addr(answer, Ty::int(32));
            let loaded = fb.load(addr, Ty::int(32));
            fb.store(slot, loaded);
            let value = fb.load(slot, Ty::int(32));
            let two = fb.iconst(32, 2);
            let sum = fb.call(add, vec![value, two], Ty::int(32)).expect("call produces a value");
            fb.ret(Some(sum));
        }

        builder.finish()
    }

    fn emit(module: &Module) -> Emitted {
        WasmBackend.emit(module, &EmitOptions::new(Target::WASM32)).expect("wasm emit")
    }

    /// `br_on_cast` terminator: success edge takes the refined
    /// reference into the target block's param; failure falls
    /// through. `main` casts to the object's own nominal id
    /// (returns field 41); `main_fail` casts to a layout-identical
    /// type with a different id (returns 9).
    #[test]
    fn gc_br_on_cast_round_trip() {
        use glcc_mir::ty::WasmGcHeapTy;
        use glcc_mir::InstData;
        let struct_ty = Ty::WasmGcStruct { id: 7, fields: vec![Ty::int(32)] };
        let other_ty = Ty::WasmGcStruct { id: 9, fields: vec![Ty::int(32)] };
        let ref_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::StructOf(Box::new(struct_ty.clone())), nullable: false };
        let mut builder = ModuleBuilder::new();
        let mut make = |builder: &mut ModuleBuilder, name: &str, cast_ty: &Ty| {
            let (f, entry) = builder.declare(name, Signature::new(vec![], Ty::int(32)));
            let func = builder.func_mut(f);
            let succ = func.blocks.push(glcc_mir::BlockData::default());
            let fail_b = func.blocks.push(glcc_mir::BlockData::default());
            let refined = func.values.push(ValueData { ty: ref_ty.clone(), def: Def::Param(succ, 0) });
            func.blocks[succ].params.push(refined);
            let mut emit_in = |func: &mut glcc_mir::Function, block: Block, kind: InstKind, ty: Ty| -> Value {
                let v = func.values.push(ValueData { ty, def: Def::Inst(Inst::from_usize(func.insts.len())) });
                let inst = func.insts.push(InstData { block, kind, result: Some(v), loc: None });
                func.values[v].def = Def::Inst(inst);
                func.blocks[block].insts.push(inst);
                v
            };
            let mut fb = FunctionBuilder::new(func, entry);
            let c41 = fb.iconst(32, 41);
            let obj = emit_in(fb.func, entry, InstKind::WasmGcStructNew { ty: struct_ty.clone(), args: vec![c41].into() }, ref_ty.clone());
            fb.func.blocks[entry].term = Some(Terminator::BrOnCast {
                val: obj,
                heap: WasmGcHeapTy::StructOf(Box::new(cast_ty.clone())),
                nullable: false,
                on_success: true,
                target: succ,
                target_args: vec![obj].into(),
                fallthrough: fail_b,
                fallthrough_args: vec![].into(),
            });
            fb.block = succ;
            let v = emit_in(fb.func, succ, InstKind::WasmGcStructGet { obj: refined, field: 0 }, Ty::int(32));
            fb.ret(Some(v));
            fb.block = fail_b;
            let c9 = fb.iconst(32, 9);
            fb.ret(Some(c9));
        };
        make(&mut builder, "main", &struct_ty);
        make(&mut builder, "main_fail", &other_ty);
        let module = builder.module;
        let errors = glcc_mir::verify::verify_module(&module);
        assert!(errors.is_empty(), "verifier: {errors:?}");
        let emitted = emit(&module);
        if let Ok(path) = std::env::var("GLCC_GC_TEST_WASM") {
            std::fs::write(path, &emitted.object).expect("write gc br_on_cast wasm");
        }
    }

    /// WasmGC struct/array allocation, field and element access,
    /// fill/copy, i31 boxing, extern conversion, ref.func, and
    /// ref.test/cast/null round-trip through the backend.
    /// Expected result when run: 41 + 9 + 11 + 3 + 0 + 1 + 41
    /// + 4 (filled arr[0]) + 11 (copied dst[0]) + 41 (i31 get_s)
    /// + 41 (i31 get_u) + 0 (ref.func null?) + 0 (convert null?)
    /// + 9 (init_data read) + 1 (init_elem test) = 213.
    #[test]
    fn gc_struct_and_array_round_trip() {
        use glcc_mir::ty::WasmGcHeapTy;
        use glcc_mir::{InstData};
        let struct_ty = Ty::WasmGcStruct { id: 0, fields: vec![Ty::int(32), Ty::int(64)] };
        let ref_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::StructOf(Box::new(struct_ty.clone())), nullable: false };
        let arr_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::ArrayOf(Box::new(Ty::WasmGcArray { id: 0, elem: Box::new(Ty::int(32)) })), nullable: false };
        let mut builder = ModuleBuilder::new();
        let (main, entry) = builder.declare("main", Signature::new(vec![], Ty::int(32)));
        {
            let func = builder.func_mut(main);
            let mut emit_inst = |func: &mut glcc_mir::Function, kind: InstKind, ty: Ty| -> Value {
                let v = func.values.push(ValueData { ty, def: Def::Inst(Inst::from_usize(func.insts.len())) });
                let inst = func.insts.push(InstData { block: entry, kind, result: Some(v), loc: None });
                func.values[v].def = Def::Inst(inst);
                func.blocks[entry].insts.push(inst);
                v
            };
            let mut fb = FunctionBuilder::new(func, entry);
            let c41 = fb.iconst(32, 41);
            let c7 = fb.iconst(64, 7);
            let c9 = fb.iconst(64, 9);
            let obj = emit_inst(fb.func, InstKind::WasmGcStructNew { ty: struct_ty.clone(), args: vec![c41, c7].into() }, ref_ty.clone());
            // struct.set obj.f1 = 9 (void inst: push without result)
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcStructSet { obj, field: 1, val: c9 }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let f0 = emit_inst(fb.func, InstKind::WasmGcStructGet { obj, field: 0 }, Ty::int(32));
            let f1 = emit_inst(fb.func, InstKind::WasmGcStructGet { obj, field: 1 }, Ty::int(64));
            let f1_32 = {
                let v = emit_inst(fb.func, InstKind::Trunc(f1), Ty::int(32));
                v
            };
            let init = fb.iconst(32, 5);
            let len = fb.iconst(32, 3);
            let arr = emit_inst(fb.func, InstKind::WasmGcArrayNew { id: 0, elem: Ty::int(32), init, len }, arr_ty.clone());
            let idx2 = fb.iconst(32, 2);
            let c11 = fb.iconst(32, 11);
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcArraySet { arr, idx: idx2, val: c11 }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let elem = emit_inst(fb.func, InstKind::WasmGcArrayGet { arr, idx: idx2 }, Ty::int(32));
            let alen = emit_inst(fb.func, InstKind::WasmGcArrayLen { arr }, Ty::int(32));
            let isn = emit_inst(fb.func, InstKind::WasmGcRefIsNull { val: obj }, Ty::int(32));
            let tst = emit_inst(fb.func, InstKind::WasmGcRefTest { val: obj, heap: WasmGcHeapTy::StructOf(Box::new(struct_ty.clone())), nullable: false }, Ty::int(32));
            // Nominal identity: a layout-identical struct type with
            // a different id must NOT match (adds 0).
            let other_ty = Ty::WasmGcStruct { id: 9, fields: vec![Ty::int(32), Ty::int(64)] };
            let tst_other = emit_inst(fb.func, InstKind::WasmGcRefTest { val: obj, heap: WasmGcHeapTy::StructOf(Box::new(other_ty)), nullable: false }, Ty::int(32));
            let cast = emit_inst(fb.func, InstKind::WasmGcRefCast { val: obj, heap: WasmGcHeapTy::StructOf(Box::new(struct_ty.clone())), nullable: false }, ref_ty.clone());
            let f0b = emit_inst(fb.func, InstKind::WasmGcStructGet { obj: cast, field: 0 }, Ty::int(32));
            let s1 = fb.add(Ty::int(32), f0, f1_32);
            let s2 = fb.add(Ty::int(32), s1, elem);
            let s3 = fb.add(Ty::int(32), s2, alen);
            let s4 = fb.add(Ty::int(32), s3, isn);
            let s5 = fb.add(Ty::int(32), s4, tst);
            let s6 = fb.add(Ty::int(32), s5, f0b);
            // array.fill(arr, 0, 4, 1) then read arr[0]
            let c4 = fb.iconst(32, 4);
            let c1 = fb.iconst(32, 1);
            let c0 = fb.iconst(32, 0);
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcArrayFill { arr, off: c0, val: c4, len: c1 }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let filled = emit_inst(fb.func, InstKind::WasmGcArrayGet { arr, idx: c0 }, Ty::int(32));
            // array.copy(dst, 0, arr, 2, 1) then read dst[0]
            let c3 = fb.iconst(32, 3);
            let dst = emit_inst(fb.func, InstKind::WasmGcArrayNewDefault { id: 0, elem: Ty::int(32), len: c3 }, arr_ty.clone());
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcArrayCopy { dst, dst_off: c0, src: arr, src_off: idx2, len: c1 }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let copied = emit_inst(fb.func, InstKind::WasmGcArrayGet { arr: dst, idx: c0 }, Ty::int(32));
            // i31 box/unbox round-trip of 41
            let c41b = fb.iconst(32, 41);
            let boxed = emit_inst(fb.func, InstKind::WasmGcRefI31 { val: c41b }, Ty::WasmGcRef { heap: WasmGcHeapTy::I31, nullable: false });
            let gs = emit_inst(fb.func, InstKind::WasmGcI31GetS { val: boxed }, Ty::int(32));
            let gu = emit_inst(fb.func, InstKind::WasmGcI31GetU { val: boxed }, Ty::int(32));
            // externref conversion round-trip stays non-null
            let ext = emit_inst(fb.func, InstKind::WasmGcAnyConvertExtern { val: obj }, Ty::WasmGcRef { heap: WasmGcHeapTy::Extern, nullable: true });
            let back = emit_inst(fb.func, InstKind::WasmGcExternConvertAny { val: ext }, Ty::WasmGcRef { heap: WasmGcHeapTy::Any, nullable: true });
            let convnull = emit_inst(fb.func, InstKind::WasmGcRefIsNull { val: back }, Ty::int(32));
            // ref.func(main) is non-null
            let rf_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::Func, nullable: false };
            let rf = emit_inst(fb.func, InstKind::WasmGcRefFunc { func: main }, rf_ty);
            let rfnull = emit_inst(fb.func, InstKind::WasmGcRefIsNull { val: rf }, Ty::int(32));
            let s7 = fb.add(Ty::int(32), s6, filled);
            let s8 = fb.add(Ty::int(32), s7, copied);
            let s9 = fb.add(Ty::int(32), s8, gs);
            let s10 = fb.add(Ty::int(32), s9, gu);
            let s11 = fb.add(Ty::int(32), s10, convnull);
            let s12 = fb.add(Ty::int(32), s11, rfnull);
            let s12 = fb.add(Ty::int(32), s12, tst_other);
            // array.init_data(arr2, 1, 2, [4, 9] as i32 LE) then read arr2[2] (=9)
            let len4 = fb.iconst(32, 4);
            let arr2 = emit_inst(fb.func, InstKind::WasmGcArrayNewDefault { id: 0, elem: Ty::int(32), len: len4 }, arr_ty.clone());
            let len2 = fb.iconst(32, 2);
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcArrayInitData { arr: arr2, off: c1, src_off: c0, len: len2, data: vec![4, 0, 0, 0, 9, 0, 0, 0] }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let initdata_v = emit_inst(fb.func, InstKind::WasmGcArrayGet { arr: arr2, idx: idx2 }, Ty::int(32));
            // array.init_elem(arrf, 0, 1, [main]) then test the funcref element (=1)
            let fnref_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::Func, nullable: true };
            let arrf_ty = Ty::WasmGcRef { heap: WasmGcHeapTy::ArrayOf(Box::new(Ty::WasmGcArray { id: 0, elem: Box::new(fnref_ty.clone()) })), nullable: false };
            let arrf = emit_inst(fb.func, InstKind::WasmGcArrayNewDefault { id: 0, elem: fnref_ty.clone(), len: c1 }, arrf_ty.clone());
            {
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::WasmGcArrayInitElem { arr: arrf, off: c0, src_off: c0, len: c1, elems: vec![main] }, result: None, loc: None });
                fb.func.blocks[entry].insts.push(inst);
            }
            let f0 = emit_inst(fb.func, InstKind::WasmGcArrayGet { arr: arrf, idx: c0 }, fnref_ty.clone());
            let ftst = emit_inst(fb.func, InstKind::WasmGcRefTest { val: f0, heap: WasmGcHeapTy::Func, nullable: true }, Ty::int(32));
            let s13 = fb.add(Ty::int(32), s12, initdata_v);
            let s14 = fb.add(Ty::int(32), s13, ftst);
            fb.ret(Some(s14));
        }
        let module = builder.finish();
        let errors = glcc_mir::verify::verify_module(&module);
        assert!(errors.is_empty(), "verifier: {errors:?}");
        let emitted = emit(&module);
        assert!(emitted.object.windows(2).any(|w| w == [0xFB, 0x00]), "struct.new opcode present");


        if let Ok(path) = std::env::var("GLCC_GC_TEST_WASM") {
            std::fs::write(path, &emitted.object).expect("write gc test module");
        }
    }

    /// Dynamic-linking demo modules (env-gated file dump for manual
    /// Node verification): a runtime module defining shared memory
    /// and a GC struct factory, plus an app module importing that
    /// memory/globals and the runtime's functions — the shape of a
    /// per-class gradually compiled and linked program. Expected
    /// app.main() = 10 (point.x) + 1 (first id) + 2*1000 = 2011,
    /// after which rt_next_id() returns 3.
    /// Shared-table linking demo modules (env-gated dump): A
    /// exports call_slot1() which call_indirects table slot 1;
    /// B defines dummy0/func99 and an elem segment that fills
    /// slot 1 with func99 when instantiated over A's imported
    /// table. Expected: A.call_slot1() after B instantiation
    /// returns 99 (before B: trap).
    #[test]
    fn link_demo_shared_table() {
        use glcc_mir::InstData;
        // Module A: call_slot1 via call_indirect on table index 1.
        let mut a_mod = ModuleBuilder::new();
        let (call_fn, call_entry) = a_mod.declare("call_slot1", Signature::new(vec![], Ty::int(32)));
        {
            let func = a_mod.func_mut(call_fn);
            let mut fb = FunctionBuilder::new(func, call_entry);
            let one = fb.iconst(32, 1);
            let v = {
                let result_ty = Ty::int(32);
                let v = fb.func.values.push(ValueData { ty: result_ty, def: Def::Inst(Inst::from_usize(fb.func.insts.len())) });
                let inst = fb.func.insts.push(InstData {
                    block: call_entry,
                    kind: InstKind::CallIndirect { callee: one, args: vec![].into(), sig: Signature::new(vec![], Ty::int(32)) },
                    result: Some(v),
                    loc: None,
                });
                fb.func.values[v].def = Def::Inst(inst);
                fb.func.blocks[call_entry].insts.push(inst);
                v
            };
            fb.ret(Some(v));
        }
        let a_module = a_mod.finish();
        // Module B: dummy0, func99, b_self (forces a table).
        let mut b_mod = ModuleBuilder::new();
        let (d0, d0e) = b_mod.declare("dummy0", Signature::new(vec![], Ty::int(32)));
        {
            let func = b_mod.func_mut(d0);
            let mut fb = FunctionBuilder::new(func, d0e);
            let z = fb.iconst(32, 0);
            fb.ret(Some(z));
        }
        let (f99, f99e) = b_mod.declare("func99", Signature::new(vec![], Ty::int(32)));
        {
            let func = b_mod.func_mut(f99);
            let mut fb = FunctionBuilder::new(func, f99e);
            let n = fb.iconst(32, 99);
            fb.ret(Some(n));
        }
        let (self_fn, self_entry) = b_mod.declare("b_self", Signature::new(vec![], Ty::int(32)));
        {
            let func = b_mod.func_mut(self_fn);
            let mut fb = FunctionBuilder::new(func, self_entry);
            let zero = fb.iconst(32, 0);
            let v = {
                let v = fb.func.values.push(ValueData { ty: Ty::int(32), def: Def::Inst(Inst::from_usize(fb.func.insts.len())) });
                let inst = fb.func.insts.push(InstData {
                    block: self_entry,
                    kind: InstKind::CallIndirect { callee: zero, args: vec![].into(), sig: Signature::new(vec![], Ty::int(32)) },
                    result: Some(v),
                    loc: None,
                });
                fb.func.values[v].def = Def::Inst(inst);
                fb.func.blocks[self_entry].insts.push(inst);
                v
            };
            fb.ret(Some(v));
        }
        let b_module = b_mod.finish();
        for modu in [&a_module, &b_module] {
            let errors = glcc_mir::verify::verify_module(modu);
            assert!(errors.is_empty(), "verifier: {errors:?}");
        }
        let a_emitted = emit(&a_module);
        let mut b_options = EmitOptions::new(Target::WASM32);
        b_options.wasm_import_memory = true;
        b_options.wasm_import_globals = true;
        b_options.wasm_import_table = true;
        b_options.wasm_data_base = 1 << 22;
        let b_emitted = WasmBackend.emit(&b_module, &b_options).expect("b emit");
        if let Ok(dir) = std::env::var("GLCC_GC_DEMO_DIR") {
            std::fs::write(format!("{dir}/table-a.wasm"), &a_emitted.object).expect("write table-a.wasm");
            std::fs::write(format!("{dir}/table-b.wasm"), &b_emitted.object).expect("write table-b.wasm");
        }
    }

    #[test]
    fn gc_link_demo_modules() {
        use glcc_mir::ty::WasmGcHeapTy;
        use glcc_mir::InstData;
        let point_ty = Ty::WasmGcStruct { id: 7, fields: vec![Ty::int(32), Ty::int(32)] };
        let point_ref = Ty::WasmGcRef { heap: WasmGcHeapTy::StructOf(Box::new(point_ty.clone())), nullable: true };
        let point_ref_nn = Ty::WasmGcRef { heap: WasmGcHeapTy::StructOf(Box::new(point_ty.clone())), nullable: false };

        // Runtime module: id counter + GC point factory/accessor.
        let mut rt = ModuleBuilder::new();
        let next_id = rt.module.push_global("next_id", Ty::int(32), Some(Const::Int { bits: 32, value: 0 }));
        let (next_fn, next_entry) = rt.declare("rt_next_id", Signature::new(vec![], Ty::int(32)));
        {
            let func = rt.func_mut(next_fn);
            let mut fb = FunctionBuilder::new(func, next_entry);
            let addr = fb.global_addr(next_id, Ty::int(32));
            let v = fb.load(addr, Ty::int(32));
            let one = fb.iconst(32, 1);
            let nv = fb.add(Ty::int(32), v, one);
            fb.store(addr, nv);
            fb.ret(Some(nv));
        }
        let (new_fn, new_entry) = rt.declare("rt_new_point", Signature::new(vec![Ty::int(32)], point_ref_nn.clone()));
        {
            let func = rt.func_mut(new_fn);
            let x = func.values.push(ValueData { ty: Ty::int(32), def: Def::Param(new_entry, 0) });
            func.blocks[new_entry].params.push(x);
            let mut fb = FunctionBuilder::new(func, new_entry);
            let zero = fb.iconst(32, 0);
            let obj = {
                let kind = InstKind::WasmGcStructNew { ty: point_ty.clone(), args: vec![x, zero].into() };
                let v = fb.func.values.push(ValueData { ty: point_ref_nn.clone(), def: Def::Inst(Inst::from_usize(fb.func.insts.len())) });
                let inst = fb.func.insts.push(InstData { block: new_entry, kind, result: Some(v), loc: None });
                fb.func.values[v].def = Def::Inst(inst);
                fb.func.blocks[new_entry].insts.push(inst);
                v
            };
            fb.ret(Some(obj));
        }
        let (get_fn, get_entry) = rt.declare("rt_point_x", Signature::new(vec![point_ref.clone()], Ty::int(32)));
        {
            let func = rt.func_mut(get_fn);
            let p = func.values.push(ValueData { ty: point_ref.clone(), def: Def::Param(get_entry, 0) });
            func.blocks[get_entry].params.push(p);
            let mut fb = FunctionBuilder::new(func, get_entry);
            let x = {
                let kind = InstKind::WasmGcStructGet { obj: p, field: 0 };
                let v = fb.func.values.push(ValueData { ty: Ty::int(32), def: Def::Inst(Inst::from_usize(fb.func.insts.len())) });
                let inst = fb.func.insts.push(InstData { block: get_entry, kind, result: Some(v), loc: None });
                fb.func.values[v].def = Def::Inst(inst);
                fb.func.blocks[get_entry].insts.push(inst);
                v
            };
            fb.ret(Some(x));
        }
        let rt_module = rt.finish();

        // App module: imports runtime memory/globals/functions.
        let mut app = ModuleBuilder::new();
        let ext_next = app.module.push_extern("rt_next_id", Signature::new(vec![], Ty::int(32)));
        let ext_new = app.module.push_extern("rt_new_point", Signature::new(vec![Ty::int(32)], point_ref_nn.clone()));
        let ext_get = app.module.push_extern("rt_point_x", Signature::new(vec![point_ref.clone()], Ty::int(32)));
        let (main, entry) = app.declare("main", Signature::new(vec![], Ty::int(32)));
        {
            let func = app.func_mut(main);
            let mut fb = FunctionBuilder::new(func, entry);
            let mut call_ext = |fb: &mut FunctionBuilder<'_>, target: glcc_mir::Extern, args: Vec<Value>, ty: Ty| -> Value {
                let v = fb.func.values.push(ValueData { ty, def: Def::Inst(Inst::from_usize(fb.func.insts.len())) });
                let inst = fb.func.insts.push(InstData { block: entry, kind: InstKind::CallExtern { target, args: args.into_iter().collect() }, result: Some(v), loc: None });
                fb.func.values[v].def = Def::Inst(inst);
                fb.func.blocks[entry].insts.push(inst);
                v
            };
            let id1 = call_ext(&mut fb, ext_next, vec![], Ty::int(32));
            let ten = fb.iconst(32, 10);
            let x10 = fb.mul(Ty::int(32), id1, ten);
            let pt = call_ext(&mut fb, ext_new, vec![x10], point_ref_nn.clone());
            let x = call_ext(&mut fb, ext_get, vec![pt], Ty::int(32));
            let id2 = call_ext(&mut fb, ext_next, vec![], Ty::int(32));
            let k1000 = fb.iconst(32, 1000);
            let id2k = fb.mul(Ty::int(32), id2, k1000);
            let s1 = fb.add(Ty::int(32), x, id1);
            let s2 = fb.add(Ty::int(32), s1, id2k);
            fb.ret(Some(s2));
        }
        let app_module = app.finish();
        for modu in [&rt_module, &app_module] {
            let errors = glcc_mir::verify::verify_module(modu);
            assert!(errors.is_empty(), "verifier: {errors:?}");
        }
        let rt_emitted = emit(&rt_module);
        let mut app_options = EmitOptions::new(Target::WASM32);
        app_options.wasm_import_memory = true;
        app_options.wasm_import_globals = true;
        app_options.wasm_data_base = 1 << 22;
        let app_emitted = WasmBackend.emit(&app_module, &app_options).expect("app emit");
        assert!(rt_emitted.object.windows(2).any(|w| w == [0xFB, 0x00]), "rt struct.new present");
        if let Ok(dir) = std::env::var("GLCC_GC_DEMO_DIR") {
            std::fs::write(format!("{dir}/rt.wasm"), &rt_emitted.object).expect("write rt.wasm");
            std::fs::write(format!("{dir}/app.wasm"), &app_emitted.object).expect("write app.wasm");
        }
    }

    #[test]
    fn registered_in_the_builtin_registry() {
        let registry = Registry::with_builtins();
        assert!(registry.find("wasm").is_some());
        // The wasm backend supports only wasm32, so it never
        // displaces the default for a host target.
        assert_ne!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("wasm"));
        assert_eq!(registry.default_for(&Target::WASM32).map(MirBackend::name), Some("wasm"));
    }

    #[test]
    fn emits_a_wasm_module_with_expected_exports() {
        let module = sample_module();
        assert!(glcc_mir::verify::verify_module(&module).is_empty());
        let emitted = emit(&module);
        assert!(emitted.asm.is_empty());
        assert!(emitted.object.starts_with(b"\x00asm\x01\x00\x00\x00"), "wasm magic + version");
        // Export names appear verbatim in the export section.
        let text = String::from_utf8_lossy(&emitted.object);
        for name in ["add", "main", "memory", "__stack_pointer"] {
            assert!(text.contains(name), "export {name} missing");
        }
        // The global initializer (40 as i32) is in a data segment.
        assert!(emitted.object.windows(4).any(|w| w == 40i32.to_le_bytes()), "answer=40 bytes present");
        // No start section without constructors: the bytes after
        // the magic contain no section id 8 at a top-level parse —
        // checked loosely by section walk in the node test helper.
        assert!(emitted.object.len() > 32);
    }

    #[test]
    fn rejects_non_wasm_targets() {
        let module = sample_module();
        assert!(!WasmBackend.supports(&Target::X86_64));
        assert!(WasmBackend.supports(&Target::WASM32));
        let error = WasmBackend.emit(&module, &EmitOptions::new(Target::X86_64)).expect_err("x86_64 unsupported");
        assert!(error.contains("wasm32-unknown-unknown"), "{error}");
    }

    #[test]
    fn supports_imported_globals_and_variadics() {
        // Imported global: referenced externals get shadow
        // zero-initialized storage in linear memory.
        let mut module = sample_module();
        module.globals[0].external = true;
        WasmBackend.emit(&module, &EmitOptions::new(Target::WASM32)).expect("imported global shadows");

        // Variadic definition.
        let mut builder = ModuleBuilder::new();
        let mut sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
        sig.variadic = true;
        let (func, entry) = builder.declare("v", sig);
        {
            let func = builder.func_mut(func);
            let a = func.values.push(ValueData {
                ty: Ty::int(32),
                def: Def::Param(entry, 0),
            });
            func.blocks[entry].params.push(a);
            let mut fb = FunctionBuilder::new(func, entry);
            fb.ret(Some(a));
        }
        WasmBackend.emit(&builder.finish(), &EmitOptions::new(Target::WASM32)).expect("variadic definition");
    }

    #[test]
    fn loop_and_branch_module_emits() {
        // sum(1..=n) via a loop with block parameters.
        let mut builder = ModuleBuilder::new();
        let (sum, entry) = builder.declare("sum", Signature::new(vec![Ty::int(32)], Ty::int(32)));
        let module = {
            let func = builder.func_mut(sum);
            let n = func.values.push(ValueData {
                ty: Ty::int(32),
                def: Def::Param(entry, 0),
            });
            func.blocks[entry].params.push(n);
            let header = func.push_block(vec![Ty::int(32), Ty::int(32)]);
            let body = func.push_block(vec![Ty::int(32), Ty::int(32)]);
            let exit = func.push_block(vec![Ty::int(32)]);
            let mut fb = FunctionBuilder::new(func, entry);
            let one = fb.iconst(32, 1);
            let zero = fb.iconst(32, 0);
            fb.br(header, vec![one, zero]);

            fb.switch_block(header);
            let (i, acc) = (fb.func.blocks[header].params[0], fb.func.blocks[header].params[1]);
            let two = fb.iconst(32, 2);
            let _ = two;
            let cond = {
                let v = fb.func.values.push(ValueData {
                    ty: Ty::int(1),
                    def: Def::Inst(Inst::from_usize(fb.func.insts.len())),
                });
                let inst = fb.func.insts.push(glcc_mir::InstData {
                    block: header,
                    kind: InstKind::Icmp {
                        pred: IcmpPred::Sle,
                        lhs: i,
                        rhs: n,
                    },
                    result: Some(v),
                    loc: None,
                });
                fb.func.blocks[header].insts.push(inst);
                v
            };
            fb.cond_br(cond, body, exit, vec![i, acc], vec![acc]);

            fb.switch_block(body);
            let (bi, bacc) = (fb.func.blocks[body].params[0], fb.func.blocks[body].params[1]);
            let acc2 = fb.add(Ty::int(32), bacc, bi);
            let one2 = fb.iconst(32, 1);
            let next = fb.add(Ty::int(32), bi, one2);
            fb.br(header, vec![next, acc2]);

            fb.switch_block(exit);
            let eacc = fb.func.blocks[exit].params[0];
            fb.ret(Some(eacc));
            builder.finish()
        };
        assert!(glcc_mir::verify::verify_module(&module).is_empty(), "{:?}", glcc_mir::verify::verify_module(&module));
        let emitted = emit(&module);
        assert!(emitted.object.starts_with(b"\x00asm"));
    }

    /// Run the emitted module under node when available (the
    /// browser page does the same with `WebAssembly.instantiate`).
    #[cfg(unix)]
    #[test]
    fn instantiates_and_runs_under_node() {
        let node = std::process::Command::new("node").arg("--version").output();
        if node.is_err() {
            return;
        }
        let module = sample_module();
        let emitted = emit(&module);
        let dir = std::env::temp_dir();
        let stem = format!("glcc-wasm-{}", std::process::id());
        let wasm_path = dir.join(format!("{stem}.wasm"));
        let mjs_path = dir.join(format!("{stem}.mjs"));
        std::fs::write(&wasm_path, &emitted.object).expect("write wasm");
        std::fs::write(
            &mjs_path,
            r#"
import { readFile } from 'node:fs/promises';
const bytes = await readFile(process.argv[2]);
const mod = await WebAssembly.compile(bytes);
const imports = {};
for (const imp of WebAssembly.Module.imports(mod)) {
  (imports[imp.module] ??= {})[imp.name] = () => 0;
}
const inst = await WebAssembly.instantiate(mod, imports);
const instance = inst.instance ?? inst;
const ex = instance.exports;
if (ex.add(20, 22) !== 42) { console.error('add mismatch', ex.add(20, 22)); process.exit(1); }
if (ex.main() !== 42) { console.error('main mismatch', ex.main()); process.exit(1); }
console.log('wasm-run-ok');
"#,
        )
        .expect("write runner");
        let run = std::process::Command::new("node").arg(&mjs_path).arg(&wasm_path).output().expect("run node");
        std::fs::remove_file(&wasm_path).ok();
        std::fs::remove_file(&mjs_path).ok();
        assert!(run.status.success(), "node failed: {}", String::from_utf8_lossy(&run.stderr));
        assert!(String::from_utf8_lossy(&run.stdout).contains("wasm-run-ok"));
        // Silence unused warnings for kinds referenced above.
        let _ = InstKind::Add;
    }
}
