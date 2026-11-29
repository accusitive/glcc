//! A deliberately small, complete reference backend: MIR → x86-64 ELF.
//!
//! This is the "afternoon backend" example. It is not trying to be fast,
//! clever, or complete. Its job is to show the whole shape of a glcc
//! backend in one readable file and to be a copy-paste starting point
//! for niche code generators (research ISAs, instrumentation, teaching,
//! a shader-style lowering that still wants an object file, ...).
//!
//! The `-fbackend=` name is **`template`**. It is behind the `template`
//! Cargo feature (off by default):
//!
//! ```text
//! cargo run --features template -- -fbackend=template -c foo.c
//! ```
//!
//! # The MIR you have to walk
//!
//! A verified [`Module`] is three arenas plus some metadata:
//!
//! - [`Module::funcs`]: every function definition, with its own value,
//!   instruction, and block arenas;
//! - [`Module::globals`]: data definitions and data imports;
//! - [`Module::externs`]: external function declarations.
//!
//! Inside a [`Function`]:
//!
//! - `values` are typed SSA values. A value is defined by an instruction
//!   (`Def::Inst`), by a block parameter (`Def::Param`), or is a constant
//!   (`Def::Const`). Constants are not instructions and have no block.
//! - `blocks` are basic blocks. Each block lists its instructions (by
//!   arena id) and has exactly one [`Terminator`]. A non-entry block may
//!   have parameters; predecessors pass values to them on the edge.
//! - instructions produce at most one value (`InstData::result`). Memory
//!   and calls have their side effects implicitly.
//!
//! The entry block's parameters correspond positionally to
//! [`Function::sig`]'s parameters. That is the function's ABI entry.
//!
//! # Translation strategy
//!
//! There is **no register allocator** and **no optimization**. Every SSA
//! value gets a fixed 8-byte stack slot; every `Alloca` gets its own
//! frame region. Each instruction loads its operands from those slots,
//! computes in `rax`/`rcx`/`rdx`, and stores the result back. Block
//! parameters are copied into their slots on each branch.
//!
//! The prologue is `push rbp; mov rbp, rsp; sub rsp, frame`. `frame` is
//! rounded to 16 bytes, so `rsp` is 16-byte aligned at every `call`.
//! Only caller-saved registers are used, so there is nothing to save.
//! Calls follow the System V integer convention: arguments in
//! `rdi, rsi, rdx, rcx, r8, r9`, result in `rax`.
//!
//! Function and global symbols use exactly the names MIR gives them.
//! Generated text is assembled by the in-repo assembler,
//! [`glasm::assemble_to_elf64`], and returned as [`Emitted::object`].
//!
//! # Supported subset
//!
//! Targets: x86-64 Linux (System V ELF) only.
//!
//! Types: `Bool`, integer `Int` up to 64 bits, and pointers. Values are
//! held in slots at their natural width.
//!
//! Instructions:
//!
//! - `Alloca`, `Load`, `Store` (scalar widths 1/2/4/8);
//! - `Add`, `Sub`, `Mul`, `Udiv`, `Sdiv`, `Urem`, `Srem`, `And`, `Or`,
//!   `Xor`, `Shl`, `LShr`, `AShr`, `Neg`, `Not`;
//! - `Icmp`, `Select`, `Trunc`, `Zext`, `Sext`, `Bitcast`, `PtrToInt`,
//!   `IntToPtr`;
//! - `GetElementPtr` with any mix of field and constant/dynamic indices;
//! - `GlobalAddr`, `FuncAddr`, `ExternAddr`, `GetFramePointer`;
//! - direct `Call` and `CallExtern` with up to six integer arguments.
//!
//! Terminators: `Br`, `CondBr`, `Return`, `Unreachable`.
//!
//! Globals: integer/pointer/byte-image initializers; zero-initialized
//! storage. (Pointer-bearing initializers use MIR relocations, which this
//! backend does not implement.)
//!
//! Everything else is a clear `Err`: floating point, aggregates by
//! value, vectors, varargs, indirect calls, atomics, inline asm,
//! `Switch`, exception handling, module constructors, weak symbols, TLS,
//! and non-Linux/Windows targets. The error names the construct so
//! growing the subset is mechanical.
//!
//! `EmitOptions::pic` and `EmitOptions::debug` are accepted but ignored:
//! the generated code already uses RIP-relative addressing and PLT-style
//! direct calls, so it links into PIE/shared objects, and no debug
//! metadata is emitted. `-g` therefore produces a working object without
//! DWARF, rather than an error.
//!
//! # How to grow it
//!
//! 1. Pick one `InstKind` variant. Decide its operand and result widths.
//! 2. Add a match arm in [`Emitter::emit_inst`]. Load operands with
//!    `load_to`, compute, then call `store_result`.
//! 3. If it needs a new instruction, check the glasm table
//!    (`crates/glasm_data`) or add the encoding there; this file only
//!    writes text.
//! 4. Add a small MIR test in this module's test section. Prefer a
//!    link-and-run test when the instruction changes observable results.
//! 5. For a new scalar width or ABI class, extend `scalar_size`/`op_width`
//!    and the argument-register spill. For aggregates, stop: this
//!    backend deliberately does not model them.
//!
//! If you are starting a real backend from this file, the natural first
//! upgrade is to replace the slot-per-value scheme with a trivial linear
//! scan allocator; the instruction table and ABI code then stay put.

use std::fmt::Write as _;

use glcc_frontend::target::{Arch, Os};
use glcc_mir::{Block, Const, Def, Function, GepIndex, IcmpPred, Inst, InstKind, Module, Signature, Terminator, Ty, Value};

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Target};

/// The reference backend: integer-only x86-64 System V.
///
/// `-fbackend=template`. See the module docs for the supported subset and
/// the translation strategy. Stateless and safe to share.
#[derive(Debug, Default, Clone, Copy)]
pub struct TemplateBackend;

impl TemplateBackend {
    /// The adapter value. Backends are stateless, so any number may be
    /// created or shared.
    pub const fn new() -> Self {
        TemplateBackend
    }
}

impl MirBackend for TemplateBackend {
    fn name(&self) -> &'static str {
        "template"
    }

    fn supports(&self, target: &Target) -> bool {
        target.arch == Arch::X86_64 && target.os == Os::Linux
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        let object = translate(module, options)?;
        Ok(Emitted::new(object, String::new()))
    }
}

/// Translate `module` to assembler text, assemble it, and return the ELF
/// object image.
fn translate(module: &Module, options: &EmitOptions) -> Result<Vec<u8>, BackendError> {
    if !(options.target.arch == Arch::X86_64 && options.target.os == Os::Linux) {
        return Err("only emits x86-64 System V ELF for Linux; use --target=x86_64 or pick another backend".into());
    }
    if !module.init_funcs.is_empty() {
        return Err("does not support module constructors (.init_array) yet".into());
    }

    let mut text = String::from("; glcc template backend: integer-only x86-64 System V\n");
    for externed in module.externs.iter() {
        writeln!(text, "extern {}", externed.name).expect("writing to a String cannot fail");
    }
    for global in module.globals.iter() {
        if global.external {
            writeln!(text, "extern {}", global.name).expect("writing to a String cannot fail");
        }
    }

    for func in module.funcs.iter() {
        emit_function(module, func, &mut text)?;
    }
    for global in module.globals.iter() {
        if !global.external {
            emit_global(global, &mut text)?;
        }
    }

    glasm::assemble_to_elf64(&text).map_err(|errors| {
        let mut message = String::from("generated assembly failed to assemble");
        for error in errors.iter().take(8) {
            let _ = write!(message, "\n  line {}: {}", error.line, error.msg);
        }
        message
    })
}

fn emit_function(module: &Module, func: &Function, text: &mut String) -> Result<(), String> {
    if func.personality.is_some() {
        return Err(format!("@{}: exception handling (personality) is not supported", func.name));
    }
    if func.coroutine.is_some() {
        return Err(format!("@{}: async coroutines are not supported", func.name));
    }
    if func.sig.variadic {
        return Err(format!("@{}: variadic function definitions are not supported", func.name));
    }
    if func.weak {
        return Err(format!("@{}: weak function definitions are not supported", func.name));
    }
    for (index, ty) in func.sig.params.iter().enumerate() {
        check_scalar(ty, "parameter", &func.name, index)?;
    }
    if !func.sig.ret.is_void() {
        check_scalar(&func.sig.ret, "return value", &func.name, 0)?;
    }

    let entry = func.entry;
    let entry_params = &func.blocks[entry].params;
    if entry_params.len() != func.sig.params.len() {
        return Err(format!(
            "@{}: entry block has {} parameters but the signature has {}",
            func.name,
            entry_params.len(),
            func.sig.params.len()
        ));
    }
    if entry_params.len() > ARG_REGS.len() {
        return Err(format!(
            "@{}: {} arguments exceed the {} SysV integer argument registers",
            func.name,
            entry_params.len(),
            ARG_REGS.len()
        ));
    }

    let mut emitter = Emitter::new(module, func);
    emitter.layout()?;

    if !func.local {
        emitter.line(format_args!("global {}", func.name));
    }
    emitter.line(format_args!("section .text"));
    emitter.line(format_args!("{}:", func.name));
    emitter.line(format_args!("    push rbp"));
    emitter.line(format_args!("    mov rbp, rsp"));
    if emitter.frame != 0 {
        let frame = emitter.frame;
        emitter.line(format_args!("    sub rsp, {frame}"));
    }

    for (register, param) in ARG_REGS.iter().zip(entry_params) {
        let ty = emitter.ty_of(*param);
        emitter.store_from_reg(register, *param, &ty)?;
    }

    for (block_id, block) in func.blocks.iter_enumerated() {
        emitter.line(format_args!(".Lbb{}:", block_id.index()));
        if block_id == entry {
            emitter.emit_constants()?;
        }
        for &inst in &block.insts {
            emitter.emit_inst(inst)?;
        }
        let term = block.term.as_ref().ok_or_else(|| format!("@{}: block {} has no terminator", func.name, block_id.index()))?;
        emitter.emit_term(term)?;
    }

    text.push_str(&emitter.out);
    Ok(())
}

fn emit_global(global: &glcc_mir::GlobalData, text: &mut String) -> Result<(), String> {
    if global.tls {
        return Err(format!("global '{}': thread-local storage is not supported", global.name));
    }
    if global.weak {
        return Err(format!("global '{}': weak definitions are not supported", global.name));
    }
    if global.section.is_some() {
        return Err(format!("global '{}': explicit sections are not supported", global.name));
    }
    if !global.relocs.is_empty() || !global.relocs32.is_empty() {
        return Err(format!("global '{}': pointer-bearing initializers (relocations) are not supported", global.name));
    }
    if has_float(&global.ty) {
        return Err(format!("global '{}': floating-point objects are not supported", global.name));
    }

    let size = global.ty.size_bytes();
    let align = global.align.unwrap_or_else(|| glcc_mir::ty::ty_align(&global.ty)).max(1);
    let zero_initialized = matches!(global.init, None | Some(Const::Zero) | Some(Const::Undef));

    let section = if zero_initialized && global.writable {
        ".bss"
    } else if global.writable {
        ".data"
    } else {
        ".rodata"
    };
    writeln!(text, "section {section}").expect("writing to a String cannot fail");
    writeln!(text, "align {align}").expect("writing to a String cannot fail");
    if !global.local {
        writeln!(text, "global {}", global.name).expect("writing to a String cannot fail");
    }
    writeln!(text, "{}:", global.name).expect("writing to a String cannot fail");

    match &global.init {
        None | Some(Const::Zero) | Some(Const::Undef) => {
            let count = size.max(1);
            if zero_initialized && global.writable {
                writeln!(text, "    resb {count}").expect("writing to a String cannot fail");
            } else {
                writeln!(text, "    times {count} db 0").expect("writing to a String cannot fail");
            }
        }
        Some(Const::Int { value, .. }) => {
            let directive = match size {
                1 => "db",
                2 => "dw",
                4 => "dd",
                8 => "dq",
                other => {
                    return Err(format!("global '{}': {other}-byte integer initializers are not supported", global.name));
                }
            };
            writeln!(text, "    {directive} {}", signed_for_size(*value, size)).expect("writing to a String cannot fail");
        }
        Some(Const::Null) => {
            if size > 8 || size == 0 {
                return Err(format!("global '{}': unusual pointer size {size}", global.name));
            }
            let directive = ["db", "dw", "dd", "dq"][size.trailing_zeros() as usize];
            writeln!(text, "    {directive} 0").expect("writing to a String cannot fail");
        }
        Some(Const::Bytes(bytes)) => {
            let mut image = bytes.clone();
            image.resize(size as usize, 0);
            for chunk in image.chunks(16) {
                let items: Vec<String> = chunk.iter().map(u8::to_string).collect();
                writeln!(text, "    db {}", items.join(", ")).expect("writing to a String cannot fail");
            }
        }
        Some(Const::Float { .. }) => {
            return Err(format!("global '{}': floating-point initializers are not supported", global.name));
        }
    }
    Ok(())
}

/// Frame layout and instruction selection for one function.
struct Emitter<'a> {
    module: &'a Module,
    func: &'a Function,
    out: String,
    /// Distance below `rbp` of each value's 8-byte slot.
    value_off: Vec<u64>,
    /// Distance below `rbp` of each `Alloca` region's start.
    alloca_off: Vec<Option<u64>>,
    /// Total frame size, rounded to 16 bytes.
    frame: u64,
    /// Monotonic counter for unique local labels within this function.
    next_label: usize,
}

impl<'a> Emitter<'a> {
    fn new(module: &'a Module, func: &'a Function) -> Self {
        Emitter {
            module,
            func,
            out: String::new(),
            value_off: vec![0; func.values.len()],
            alloca_off: vec![None; func.insts.len()],
            frame: 0,
            next_label: 0,
        }
    }

    fn line(&mut self, args: std::fmt::Arguments<'_>) {
        self.out.write_fmt(args).expect("writing to a String cannot fail");
        self.out.push('\n');
    }

    fn fresh_label(&mut self, stem: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!(".L{stem}{id}")
    }

    fn layout(&mut self) -> Result<(), String> {
        for (id, _) in self.func.values.iter_enumerated() {
            self.value_off[id.index()] = allocate(&mut self.frame, 8, 8)?;
        }
        for (id, inst) in self.func.insts.iter_enumerated() {
            if let InstKind::Alloca { pointee, count } = &inst.kind {
                let size = pointee
                    .size_bytes()
                    .checked_mul(*count)
                    .ok_or_else(|| format!("@{}: alloca is too large", self.func.name))?;
                let align = glcc_mir::ty::ty_align(pointee).max(1);
                self.alloca_off[id.index()] = Some(allocate(&mut self.frame, size, align)?);
            }
        }
        self.frame = align_up(self.frame, 16);
        Ok(())
    }

    fn ty_of(&self, value: Value) -> Ty {
        self.func.values[value].ty.clone()
    }

    fn value_slot(&self, value: Value) -> String {
        format!("[rbp-{}]", self.value_off[value.index()])
    }

    /// Emit the initial value of every constant into its stack slot.
    fn emit_constants(&mut self) -> Result<(), String> {
        for (id, data) in self.func.values.iter_enumerated() {
            let Def::Const(constant) = &data.def else {
                continue;
            };
            let ty = self.ty_of(id);
            match constant {
                Const::Int { value: number, .. } => {
                    self.load_immediate(*number, &ty)?;
                }
                Const::Null | Const::Undef => {
                    self.line(format_args!("    xor eax, eax"));
                }
                Const::Zero => {
                    if ty.size_bytes() > 8 {
                        return Err(format!("@{}: aggregate constant values are not supported", self.func.name));
                    }
                    self.line(format_args!("    xor eax, eax"));
                }
                Const::Float { .. } => {
                    return Err(format!("@{}: floating-point constants are not supported", self.func.name));
                }
                Const::Bytes(_) => {
                    return Err(format!("@{}: byte-image constants are not supported as values", self.func.name));
                }
            }
            self.store_from_reg("rax", id, &ty)?;
        }
        Ok(())
    }

    fn emit_inst(&mut self, id: Inst) -> Result<(), String> {
        let kind = self.func.insts[id].kind.clone();
        let result = self.func.insts[id].result;
        let name = self.func.name.clone();
        let context = |what: &str| format!("@{name}: {what} is not supported");

        match kind {
            InstKind::Add(a, b) => self.binary(id, result, a, b, "add")?,
            InstKind::Sub(a, b) => self.binary(id, result, a, b, "sub")?,
            InstKind::Mul(a, b) => self.binary(id, result, a, b, "imul")?,
            InstKind::And(a, b) => self.binary(id, result, a, b, "and")?,
            InstKind::Or(a, b) => self.binary(id, result, a, b, "or")?,
            InstKind::Xor(a, b) => self.binary(id, result, a, b, "xor")?,
            InstKind::Udiv(a, b) => self.division(result, a, b, false, false)?,
            InstKind::Sdiv(a, b) => self.division(result, a, b, true, false)?,
            InstKind::Urem(a, b) => self.division(result, a, b, false, true)?,
            InstKind::Srem(a, b) => self.division(result, a, b, true, true)?,
            InstKind::Shl(a, b) => self.shift(id, result, a, b, "shl")?,
            InstKind::LShr(a, b) => self.shift(id, result, a, b, "shr")?,
            InstKind::AShr(a, b) => self.shift(id, result, a, b, "sar")?,
            InstKind::Neg(a) => {
                let ty = self.result_ty(id)?;
                let width = op_width(&ty)?;
                self.load_to(a, "rax")?;
                self.line(format_args!("    neg {}", reg("rax", width / 8)));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Not(a) => {
                let ty = self.result_ty(id)?;
                let width = op_width(&ty)?;
                self.load_to(a, "rax")?;
                self.line(format_args!("    not {}", reg("rax", width / 8)));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Icmp { pred, lhs, rhs } => self.compare(result, pred, lhs, rhs)?,
            InstKind::FAdd(..) | InstKind::FSub(..) | InstKind::FMul(..) | InstKind::FDiv(..) | InstKind::FNeg(..) => {
                return Err(context("floating-point arithmetic"));
            }
            InstKind::Fcmp { .. } => return Err(context("floating-point comparison")),
            InstKind::Trunc(a) => {
                let ty = self.result_ty(id)?;
                self.load_to(a, "rax")?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Zext(a) => {
                let ty = self.result_ty(id)?;
                self.load_to(a, "rax")?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Sext(a) => {
                let ty = self.result_ty(id)?;
                self.load_sext_to_rax(a)?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Bitcast(a) => {
                let ty = self.result_ty(id)?;
                let source_ty = self.ty_of(a);
                if scalar_size(&source_ty)? != scalar_size(&ty)? {
                    return Err(format!("@{name}: bitcast between different-size values is not supported"));
                }
                self.load_to(a, "rax")?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::SItoF(_) | InstKind::UItoF(_) | InstKind::SFtoI(_) | InstKind::UFtoI(_) | InstKind::Fptrunc(_) | InstKind::Fpext(_) => {
                return Err(context("floating-point conversion"));
            }
            InstKind::PtrToInt(a) => {
                let ty = self.result_ty(id)?;
                self.load_to(a, "rax")?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::IntToPtr(a) => {
                let ty = self.result_ty(id)?;
                self.load_to(a, "rax")?;
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Select { cond, then_val, else_val } => {
                let ty = self.result_ty(id)?;
                let out = result_value(id, result)?;
                let else_label = self.fresh_label("sel");
                let done_label = self.fresh_label("sel");
                self.load_to(cond, "rax")?;
                self.line(format_args!("    test rax, rax"));
                self.line(format_args!("    jz {else_label}"));
                self.load_to(then_val, "rax")?;
                self.store_from_reg("rax", out, &ty)?;
                self.line(format_args!("    jmp {done_label}"));
                self.line(format_args!("{else_label}:"));
                self.load_to(else_val, "rax")?;
                self.store_from_reg("rax", out, &ty)?;
                self.line(format_args!("{done_label}:"));
            }
            InstKind::Alloca { .. } => {
                let ty = self.result_ty(id)?;
                let offset = self.alloca_off[id.index()].ok_or_else(|| format!("@{name}: missing alloca frame slot"))?;
                self.line(format_args!("    lea rax, [rbp-{offset}]"));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Load { addr, .. } => {
                let ty = self.result_ty(id)?;
                let size = scalar_size(&ty)?;
                self.load_to(addr, "rcx")?;
                match size {
                    1 => self.line(format_args!("    movzx eax, byte [rcx]")),
                    2 => self.line(format_args!("    movzx eax, word [rcx]")),
                    4 => self.line(format_args!("    mov eax, dword [rcx]")),
                    8 => self.line(format_args!("    mov rax, qword [rcx]")),
                    _ => unreachable!("scalar_size only returns 1/2/4/8"),
                }
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Store { addr, val, .. } => {
                let ty = self.ty_of(val);
                let size = scalar_size(&ty)?;
                self.load_to(val, "rax")?;
                self.load_to(addr, "rcx")?;
                match size {
                    1 => self.line(format_args!("    mov byte [rcx], al")),
                    2 => self.line(format_args!("    mov word [rcx], ax")),
                    4 => self.line(format_args!("    mov dword [rcx], eax")),
                    8 => self.line(format_args!("    mov qword [rcx], rax")),
                    _ => unreachable!("scalar_size only returns 1/2/4/8"),
                }
            }
            InstKind::GetElementPtr { base, indices } => {
                let ty = self.result_ty(id)?;
                let base_ty = self.ty_of(base);
                let Ty::Ptr { pointee, .. } = base_ty else {
                    return Err(format!("@{name}: getelementptr base is not a pointer"));
                };
                let mut current = *pointee;
                self.load_to(base, "rax")?;
                for step in indices.iter() {
                    match step {
                        GepIndex::Field(field) => {
                            let Ty::Struct { fields, offsets, .. } = &current else {
                                return Err(format!("@{name}: field index into a non-struct"));
                            };
                            let slot = *field as usize;
                            let offset = *offsets.get(slot).ok_or_else(|| format!("@{name}: struct field {field} out of range"))?;
                            if offset != 0 {
                                self.line(format_args!("    add rax, {offset}"));
                            }
                            current = fields[slot].clone();
                        }
                        GepIndex::ConstIndex(index) => {
                            let stride = stride_of(&current);
                            let delta = index.checked_mul(stride).ok_or_else(|| format!("@{name}: getelementptr offset overflow"))?;
                            if delta != 0 {
                                self.line(format_args!("    add rax, {delta}"));
                            }
                            current = step_type(&current, step, &name)?;
                        }
                        GepIndex::Index(value) => {
                            let stride = stride_of(&current);
                            // GEP indices are signed; MIR usually widens them
                            // to i64 already, but sign-extend narrow ones.
                            self.load_sext_to(*value, "rcx")?;
                            if stride != 1 {
                                self.line(format_args!("    imul rcx, {stride}"));
                            }
                            self.line(format_args!("    add rax, rcx"));
                            current = step_type(&current, step, &name)?;
                        }
                    }
                }
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::ExtractValue { .. }
            | InstKind::InsertValue { .. }
            | InstKind::Splat(_)
            | InstKind::ExtractLane { .. }
            | InstKind::ShuffleVector { .. }
            | InstKind::SampleImage { .. } => {
                return Err(context("aggregate or vector value"));
            }
            InstKind::Min { .. } | InstKind::Max { .. } => {
                return Err(context("floating-point min/max"));
            }
            InstKind::Memcpy { .. } | InstKind::Memset { .. } => {
                return Err(context("bulk memory operation"));
            }
            InstKind::FuncAddr { func } => {
                let ty = self.result_ty(id)?;
                let target = self.module.funcs[func].name.clone();
                self.line(format_args!("    lea rax, [rel {target}]"));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::ExternAddr { target } => {
                let ty = self.result_ty(id)?;
                let symbol = self.module.externs[target].name.clone();
                self.line(format_args!("    lea rax, [rel {symbol}]"));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::GlobalAddr { global } => {
                let ty = self.result_ty(id)?;
                let symbol = self.module.globals[global].name.clone();
                self.line(format_args!("    lea rax, [rel {symbol}]"));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Call { callee, args } => {
                let sig = self.module.funcs[callee].sig.clone();
                let symbol = self.module.funcs[callee].name.clone();
                self.direct_call(&symbol, &sig, &args, id, result)?;
            }
            InstKind::CallExtern { target, args } => {
                let sig = self.module.externs[target].sig.clone();
                let symbol = self.module.externs[target].name.clone();
                self.direct_call(&symbol, &sig, &args, id, result)?;
            }
            InstKind::CallIndirect { .. } => return Err(context("indirect call")),
            InstKind::VaStart { .. } | InstKind::VaArg { .. } | InstKind::VaEnd { .. } | InstKind::VaCopy { .. } => return Err(context("variadic argument handling")),
            InstKind::AtomicLoad { .. } | InstKind::AtomicStore { .. } | InstKind::AtomicRmw { .. } | InstKind::AtomicCas { .. } | InstKind::AtomicFence => {
                return Err(context("atomic operation"));
            }
            InstKind::InlineAsm { .. } => return Err(context("inline assembly")),
            InstKind::Await { .. } => return Err(context("async await")),
            InstKind::GetFramePointer => {
                let ty = self.result_ty(id)?;
                self.line(format_args!("    mov rax, rbp"));
                self.store_from_reg("rax", result_value(id, result)?, &ty)?;
            }
            InstKind::Ceil(_) | InstKind::Floor(_) | InstKind::Sqrt(_) | InstKind::Clz(_) | InstKind::Ctz(_) | InstKind::Popcnt(_) | InstKind::Bswap(_) => {
                return Err(context("this builtin/float operation"));
            }
            InstKind::Umulh(..) | InstKind::Smulh(..) => return Err(context("wide multiply")),
            InstKind::EhTypeId { .. } => return Err(context("exception-handling type id")),
        }
        Ok(())
    }

    fn emit_term(&mut self, term: &Terminator) -> Result<(), String> {
        match term {
            Terminator::Br { dest, args } => {
                self.copy_branch_args(args, *dest)?;
                self.line(format_args!("    jmp .Lbb{}", dest.index()));
            }
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                let else_label = self.fresh_label("cb");
                self.load_to(*cond, "rax")?;
                self.line(format_args!("    test rax, rax"));
                self.line(format_args!("    jz {else_label}"));
                self.copy_branch_args(then_args, *then_block)?;
                self.line(format_args!("    jmp .Lbb{}", then_block.index()));
                self.line(format_args!("{else_label}:"));
                self.copy_branch_args(else_args, *else_block)?;
                self.line(format_args!("    jmp .Lbb{}", else_block.index()));
            }
            Terminator::Switch { .. } => {
                return Err(format!("@{}: switch terminators are not supported", self.func.name));
            }
            Terminator::Invoke { .. } => {
                return Err(format!("@{}: exception-handling invokes are not supported", self.func.name));
            }
            Terminator::Return { val } => {
                if let Some(value) = val {
                    self.load_to(*value, "rax")?;
                }
                self.line(format_args!("    leave"));
                self.line(format_args!("    ret"));
            }
            Terminator::Resume { .. } => {
                return Err(format!("@{}: exception resume is not supported", self.func.name));
            }
            Terminator::Unreachable => {
                self.line(format_args!("    ud2"));
            }
        }
        Ok(())
    }

    fn copy_branch_args(&mut self, args: &[Value], dest: Block) -> Result<(), String> {
        let params = &self.func.blocks[dest].params;
        if args.len() != params.len() {
            return Err(format!(
                "@{}: branch to block {} passes {} values but it takes {}",
                self.func.name,
                dest.index(),
                args.len(),
                params.len()
            ));
        }
        for (arg, param) in args.iter().zip(params) {
            let ty = self.ty_of(*param);
            self.load_to(*arg, "rax")?;
            self.store_from_reg("rax", *param, &ty)?;
        }
        Ok(())
    }

    fn direct_call(&mut self, symbol: &str, sig: &Signature, args: &[Value], id: Inst, result: Option<Value>) -> Result<(), String> {
        if sig.variadic {
            return Err(format!("@{}: call to variadic '{symbol}' is not supported", self.func.name));
        }
        if args.len() > ARG_REGS.len() {
            return Err(format!(
                "@{}: call to '{symbol}' has {} arguments; at most {} fit in registers",
                self.func.name,
                args.len(),
                ARG_REGS.len()
            ));
        }
        if args.len() != sig.params.len() {
            return Err(format!(
                "@{}: call to '{symbol}' passes {} arguments but the signature has {}",
                self.func.name,
                args.len(),
                sig.params.len()
            ));
        }
        for (index, ty) in sig.params.iter().enumerate() {
            check_scalar(ty, "call argument", &self.func.name, index)?;
        }
        if !sig.ret.is_void() {
            check_scalar(&sig.ret, "call result", &self.func.name, 0)?;
        }

        for (register, arg) in ARG_REGS.iter().zip(args) {
            self.load_to(*arg, register)?;
        }
        self.line(format_args!("    call {symbol}"));
        if !sig.ret.is_void() {
            let out = result_value(id, result)?;
            self.store_from_reg("rax", out, &sig.ret)?;
        }
        Ok(())
    }

    fn binary(&mut self, id: Inst, result: Option<Value>, a: Value, b: Value, mnemonic: &str) -> Result<(), String> {
        let ty = self.result_ty(id)?;
        let width = op_width(&ty)? / 8;
        self.load_to(a, "rax")?;
        self.load_to(b, "rcx")?;
        self.line(format_args!("    {mnemonic} {}, {}", reg("rax", width), reg("rcx", width)));
        self.store_from_reg("rax", result_value(id, result)?, &ty)?;
        Ok(())
    }

    fn division(&mut self, result: Option<Value>, a: Value, b: Value, signed: bool, remainder: bool) -> Result<(), String> {
        let ty = match result {
            Some(value) => self.ty_of(value),
            None => return Err(format!("@{}: division without a result", self.func.name)),
        };
        let width = op_width(&ty)? / 8;
        self.load_to(a, "rax")?;
        self.load_to(b, "rcx")?;
        if signed {
            self.line(format_args!("    {}", if width == 8 { "cqo" } else { "cdq" }));
            self.line(format_args!("    idiv {}", reg("rcx", width)));
        } else {
            self.line(format_args!("    xor {}, {}", reg("rdx", width), reg("rdx", width)));
            self.line(format_args!("    div {}", reg("rcx", width)));
        }
        let source = if remainder { "rdx" } else { "rax" };
        self.store_from_reg(source, result_value(Inst::from_usize(0), result)?, &ty)
    }

    fn shift(&mut self, id: Inst, result: Option<Value>, a: Value, b: Value, mnemonic: &str) -> Result<(), String> {
        let ty = self.result_ty(id)?;
        let width = op_width(&ty)? / 8;
        self.load_to(a, "rax")?;
        self.load_to(b, "rcx")?;
        self.line(format_args!("    {mnemonic} {}, cl", reg("rax", width)));
        self.store_from_reg("rax", result_value(id, result)?, &ty)?;
        Ok(())
    }

    fn compare(&mut self, result: Option<Value>, pred: IcmpPred, lhs: Value, rhs: Value) -> Result<(), String> {
        let out = result_value(Inst::from_usize(0), result)?;
        let operand_ty = self.ty_of(lhs);
        let width = op_width(&operand_ty)? / 8;
        self.load_to(lhs, "rax")?;
        self.load_to(rhs, "rcx")?;
        self.line(format_args!("    cmp {}, {}", reg("rax", width), reg("rcx", width)));
        let condition = match pred {
            IcmpPred::Eq => "sete",
            IcmpPred::Ne => "setne",
            IcmpPred::Ult => "setb",
            IcmpPred::Ule => "setbe",
            IcmpPred::Ugt => "seta",
            IcmpPred::Uge => "setae",
            IcmpPred::Slt => "setl",
            IcmpPred::Sle => "setle",
            IcmpPred::Sgt => "setg",
            IcmpPred::Sge => "setge",
        };
        self.line(format_args!("    {condition} al"));
        self.line(format_args!("    movzx eax, al"));
        let result_ty = self.ty_of(out);
        self.store_from_reg("rax", out, &result_ty)
    }

    fn result_ty(&self, id: Inst) -> Result<Ty, String> {
        let result = self.func.insts[id].result.ok_or_else(|| format!("@{}: instruction expected a result", self.func.name))?;
        Ok(self.ty_of(result))
    }

    /// Load `value` zero-extended into a 64-bit register name (`rax`,
    /// `rcx`, ...). Sub-64-bit types use `movzx` into the 32-bit form.
    fn load_to(&mut self, value: Value, register: &str) -> Result<(), String> {
        let ty = self.ty_of(value);
        let size = scalar_size(&ty)?;
        let slot = self.value_slot(value);
        match size {
            1 => self.line(format_args!("    movzx {}, byte {slot}", reg(register, 4))),
            2 => self.line(format_args!("    movzx {}, word {slot}", reg(register, 4))),
            4 => self.line(format_args!("    mov {}, dword {slot}", reg(register, 4))),
            8 => self.line(format_args!("    mov {}, qword {slot}", reg(register, 8))),
            _ => unreachable!("scalar_size only returns 1/2/4/8"),
        }
        Ok(())
    }

    /// Load `value` sign-extended to 64 bits in `rax`.
    fn load_sext_to_rax(&mut self, value: Value) -> Result<(), String> {
        self.load_sext_to(value, "rax")
    }

    /// Load `value` sign-extended to 64 bits in `register`.
    fn load_sext_to(&mut self, value: Value, register: &str) -> Result<(), String> {
        let ty = self.ty_of(value);
        let size = scalar_size(&ty)?;
        let slot = self.value_slot(value);
        match size {
            1 => self.line(format_args!("    movsx {}, byte {slot}", reg(register, 8))),
            2 => self.line(format_args!("    movsx {}, word {slot}", reg(register, 8))),
            4 => self.line(format_args!("    movsxd {}, dword {slot}", reg(register, 8))),
            8 => self.line(format_args!("    mov {}, qword {slot}", reg(register, 8))),
            _ => unreachable!("scalar_size only returns 1/2/4/8"),
        }
        Ok(())
    }

    /// Store the low `ty.size_bytes()` bytes of `register` into `value`'s
    /// slot.
    fn store_from_reg(&mut self, register: &str, value: Value, ty: &Ty) -> Result<(), String> {
        let size = scalar_size(ty)?;
        let slot = self.value_slot(value);
        let source = reg(register, size);
        let prefix = match size {
            1 => "byte",
            2 => "word",
            4 => "dword",
            8 => "qword",
            _ => unreachable!("scalar_size only returns 1/2/4/8"),
        };
        self.line(format_args!("    mov {prefix} {slot}, {source}"));
        Ok(())
    }

    fn load_immediate(&mut self, number: i128, ty: &Ty) -> Result<(), String> {
        let size = scalar_size(ty)?;
        if size == 8 {
            let value = number as i64;
            if value == 0 {
                self.line(format_args!("    xor eax, eax"));
            } else {
                self.line(format_args!("    mov rax, {value}"));
            }
        } else {
            let value = (number as u128 & ((1u128 << (size * 8)) - 1)) as u32 as i32;
            if value == 0 {
                self.line(format_args!("    xor eax, eax"));
            } else {
                self.line(format_args!("    mov eax, {value}"));
            }
        }
        Ok(())
    }
}

/// SysV integer argument registers, in order.
const ARG_REGS: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];

fn allocate(frame: &mut u64, size: u64, align: u64) -> Result<u64, String> {
    let align = align.max(1).min(16);
    let need = frame.checked_add(size).ok_or_else(|| "frame is too large".to_string())?;
    let offset = align_up(need, align);
    *frame = offset;
    Ok(offset)
}

fn align_up(value: u64, align: u64) -> u64 {
    let align = align.max(1);
    value.div_ceil(align) * align
}

fn result_value(id: Inst, result: Option<Value>) -> Result<Value, String> {
    result.ok_or_else(|| format!("instruction {id:?} expected a result"))
}

/// Byte width of a scalar value, or an actionable error.
fn scalar_size(ty: &Ty) -> Result<u32, String> {
    match ty {
        Ty::Bool => Ok(1),
        Ty::Int { bits } if *bits <= 8 => Ok(1),
        Ty::Int { bits } if *bits <= 16 => Ok(2),
        Ty::Int { bits } if *bits <= 32 => Ok(4),
        Ty::Int { bits: 64 } => Ok(8),
        Ty::Int { bits } => Err(format!("{bits}-bit integers are not supported (64-bit maximum)")),
        Ty::Ptr { bits, .. } if *bits <= 32 => Ok(4),
        Ty::Ptr { .. } => Ok(8),
        Ty::Float(_) => Err("floating-point values are not supported".into()),
        Ty::WideInt { .. } => Err("wide integers are not supported".into()),
        Ty::BuiltinVaList { .. } => Err("variadic argument lists are not supported".into()),
        Ty::Vector { .. } => Err("vector values are not supported".into()),
        Ty::Array { .. } | Ty::Struct { .. } => Err("aggregate values are not supported".into()),
        Ty::Void => Err("void values cannot be loaded or stored".into()),
    }
}

/// Register width (32 or 64 bits) for integer arithmetic on `ty`.
fn op_width(ty: &Ty) -> Result<u32, String> {
    match ty {
        Ty::Bool | Ty::Int { bits: 1..=32 } => Ok(32),
        Ty::Int { bits: 33..=64 } => Ok(64),
        Ty::Int { .. } => Err("integers wider than 64 bits are not supported".into()),
        Ty::Ptr { bits, .. } if *bits <= 32 => Ok(32),
        Ty::Ptr { .. } => Ok(64),
        other => scalar_size(other).map(|size| if size == 8 { 64 } else { 32 }),
    }
}

fn check_scalar(ty: &Ty, role: &str, function: &str, index: usize) -> Result<(), String> {
    scalar_size(ty).map(|_| ()).map_err(|error| {
        if index == 0 {
            format!("@{function}: {role}: {error}")
        } else {
            format!("@{function}: {role} {index}: {error}")
        }
    })
}

fn stride_of(ty: &Ty) -> u64 {
    match ty {
        Ty::Array { elem, .. } => elem.size_bytes(),
        other => other.size_bytes(),
    }
}

fn step_type(ty: &Ty, index: &GepIndex, function: &str) -> Result<Ty, String> {
    Signature::gep_step(ty, index).ok_or_else(|| format!("@{function}: invalid getelementptr step through {ty:?}"))
}

fn has_float(ty: &Ty) -> bool {
    match ty {
        Ty::Float(_) => true,
        Ty::Array { elem, .. } => has_float(elem),
        Ty::Struct { fields, .. } => fields.iter().any(has_float),
        Ty::Vector { elem, .. } => has_float(elem),
        Ty::Ptr { .. } | Ty::Bool | Ty::Int { .. } | Ty::WideInt { .. } | Ty::BuiltinVaList { .. } | Ty::Void => false,
    }
}

fn signed_for_size(value: i128, size: u64) -> i64 {
    match size {
        1 => value as u8 as i8 as i64,
        2 => value as u16 as i16 as i64,
        4 => value as u32 as i32 as i64,
        _ => value as i64,
    }
}

/// The requested byte-width spelling of a 64-bit register.
fn reg(register: &str, size: u32) -> &'static str {
    match (register, size) {
        ("rax", 1) => "al",
        ("rax", 2) => "ax",
        ("rax", 4) => "eax",
        ("rax", 8) => "rax",
        ("rcx", 1) => "cl",
        ("rcx", 2) => "cx",
        ("rcx", 4) => "ecx",
        ("rcx", 8) => "rcx",
        ("rdx", 1) => "dl",
        ("rdx", 2) => "dx",
        ("rdx", 4) => "edx",
        ("rdx", 8) => "rdx",
        ("rdi", 1) => "dil",
        ("rdi", 2) => "di",
        ("rdi", 4) => "edi",
        ("rdi", 8) => "rdi",
        ("rsi", 1) => "sil",
        ("rsi", 2) => "si",
        ("rsi", 4) => "esi",
        ("rsi", 8) => "rsi",
        ("r8", 1) => "r8b",
        ("r8", 2) => "r8w",
        ("r8", 4) => "r8d",
        ("r8", 8) => "r8",
        ("r9", 1) => "r9b",
        ("r9", 2) => "r9w",
        ("r9", 4) => "r9d",
        ("r9", 8) => "r9",
        ("r10", 1) => "r10b",
        ("r10", 2) => "r10w",
        ("r10", 4) => "r10d",
        ("r10", 8) => "r10",
        ("r11", 1) => "r11b",
        ("r11", 2) => "r11w",
        ("r11", 4) => "r11d",
        ("r11", 8) => "r11",
        _ => panic!("unsupported register {register} at width {size}"),
    }
}

#[cfg(test)]
mod tests {
    use glcc_mir::builder::{FunctionBuilder, ModuleBuilder};
    use glcc_mir::{Block, ValueData};
    use object::read::{Object, ObjectSymbol};

    use super::*;
    use crate::Registry;

    fn entry_param(func: &mut Function, entry: Block, ty: Ty, index: u32) -> Value {
        let value = func.values.push(ValueData {
            ty,
            def: Def::Param(entry, index),
        });
        func.blocks[entry].params.push(value);
        value
    }

    /// A module exercising a global, a direct call, `Alloca`/`Load`/`Store`,
    /// and integer arithmetic. `main` returns 42.
    fn sample_module() -> Module {
        let mut builder = ModuleBuilder::new();
        let answer = builder.module.push_global("answer", Ty::int(32), Some(Const::Int { bits: 32, value: 40 }));

        let (add, entry) = builder.declare("add", Signature::new(vec![Ty::int(32), Ty::int(32)], Ty::int(32)));
        {
            let func = builder.func_mut(add);
            let a = entry_param(func, entry, Ty::int(32), 0);
            let b = entry_param(func, entry, Ty::int(32), 1);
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
        TemplateBackend.emit(module, &EmitOptions::new(Target::X86_64)).expect("template emit")
    }

    #[test]
    fn registered_in_the_builtin_registry() {
        let registry = Registry::with_builtins();
        assert!(registry.find("template").is_some());
        // Registered last: it does not displace a backend that already
        // handles the target. (With template as the only backend it is
        // naturally the default.)
        if cfg!(feature = "native") || cfg!(feature = "cranelift") {
            assert_ne!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("template"));
        }
    }

    #[test]
    fn emits_an_object_with_the_expected_symbols() {
        let module = sample_module();
        assert!(glcc_mir::verify::verify_module(&module).is_empty());
        let emitted = emit(&module);
        assert!(emitted.asm.is_empty());

        let object = object::File::parse(&*emitted.object).expect("parse object");
        assert_eq!(object.architecture(), object::Architecture::X86_64);

        let symbols: Vec<_> = object
            .symbols()
            .map(|symbol| (symbol.name().unwrap_or("").to_string(), symbol.is_definition(), symbol.is_global()))
            .collect();
        for name in ["add", "main", "answer"] {
            let symbol = symbols
                .iter()
                .find(|(symbol, ..)| symbol == name)
                .unwrap_or_else(|| panic!("missing symbol {name}: {symbols:?}"));
            assert!(symbol.1, "{name} should be defined");
            assert!(symbol.2, "{name} should be global");
        }
        assert!(object.section_by_name(".text").is_some());
        assert!(object.section_by_name(".data").is_some() || object.section_by_name(".bss").is_some());
    }

    #[test]
    fn rejects_unsupported_targets_and_accepts_pic() {
        let module = sample_module();
        let error = TemplateBackend
            .emit(&module, &EmitOptions::new(Target::WINDOWS_X86_64))
            .expect_err("Windows is unsupported");
        assert!(error.contains("x86-64 System V"), "{error}");

        // The driver defaults to PIC; the generated RIP-relative code is
        // already suitable for PIE/shared links, so the option is accepted.
        let options = EmitOptions {
            pic: true,
            ..EmitOptions::new(Target::X86_64)
        };
        let emitted = TemplateBackend.emit(&module, &options).expect("PIC is accepted");
        assert!(emitted.object.starts_with(b"\x7fELF"));
    }

    #[test]
    fn rejects_floating_point_and_wide_calls() {
        let float_module = glcc_mir::parse_module(
            ".func @f sig=(f64) -> f64\n\
             .params %0:f64\n\
             b0:\n\
             \x20 ret %0\n",
        )
        .expect("float module parses");
        let error = TemplateBackend
            .emit(&float_module, &EmitOptions::new(Target::X86_64))
            .expect_err("floating point is unsupported");
        assert!(error.contains("floating-point"), "{error}");

        let mut builder = ModuleBuilder::new();
        let params = (0..7).map(|_| Ty::int(64)).collect();
        let (func, entry) = builder.declare("many", Signature::new(params, Ty::int(64)));
        {
            let func = builder.func_mut(func);
            let values: Vec<Value> = (0..7u32).map(|index| entry_param(func, entry, Ty::int(64), index)).collect();
            let mut fb = FunctionBuilder::new(func, entry);
            fb.ret(Some(values[0]));
        }
        let error = TemplateBackend
            .emit(&builder.finish(), &EmitOptions::new(Target::X86_64))
            .expect_err("seven arguments do not fit in registers");
        assert!(error.contains("argument registers"), "{error}");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn links_with_host_cc_and_runs() {
        if std::process::Command::new("cc").arg("--version").output().is_err() {
            return;
        }

        let module = sample_module();
        let emitted = emit(&module);
        let dir = std::env::temp_dir();
        let stem = format!("glcc-template-{}", std::process::id());
        let object_path = dir.join(format!("{stem}.o"));
        let exe_path = dir.join(format!("{stem}.out"));
        std::fs::write(&object_path, &emitted.object).expect("write object");

        let linked = std::process::Command::new("cc").arg(&object_path).arg("-o").arg(&exe_path).output().expect("run cc");
        assert!(linked.status.success(), "cc failed: {}", String::from_utf8_lossy(&linked.stderr));

        let run = std::process::Command::new(&exe_path).status().expect("run program");
        std::fs::remove_file(&object_path).ok();
        std::fs::remove_file(&exe_path).ok();
        assert_eq!(run.code(), Some(42));
    }
}
