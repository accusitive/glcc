//! Inline-asm planning for the native backend: constraint parsing,
//! clobber collection, and template rendering, all table-driven per
//! architecture. x86-64, PowerPC64, and AArch64 are implemented;
//! riscv64 grows parallel `plan_*`/`render_*` functions when its
//! backend takes inline asm.
//!
//! Blocks become one `OpId::ASM` machine instruction whose operands are
//! register-allocated (uses @Early, defs @Late, named constraints
//! pinned); the template is rendered post-RA with the assigned physical
//! registers and assembled by glasm, so the bytes land directly in
//! `.text` — true in-place asm, no wrapper call.

use crate::machine::{AsmSlot, AsmSlotKind, PReg, Width};
use glasm::Arch as GArch;
use glcc_mir as mir;
use std::sync::atomic::{AtomicU32, Ordering};

static ASM_SITES: AtomicU32 = AtomicU32::new(0);

/// A module-wide unique number per asm site, substituted for `%=` (each
/// block is assembled as its own glasm module, so blob-local labels are
/// already distinct; the counter only keeps the rendered text readable).
pub fn next_site() -> u32 {
    ASM_SITES.fetch_add(1, Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// x86-64 register tables
// ---------------------------------------------------------------------------

const GPR_Q: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
const GPR_K: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
];
const GPR_W: [&str; 16] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
const GPR_B: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
];
const GPR_H: [&str; 16] = ["ah", "ch", "dh", "bh", "", "", "", "", "", "", "", "", "", "", "", ""];
const XMM_NAMES: [&str; 16] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
];

/// The full AT&T name of a GPR at a template modifier (`b`/`w`/`k`/`q`/`h`)
/// or, with no modifier, at the operand's own width.
fn gpr_name(hw: u8, modifier: Option<char>, width: Width) -> &'static str {
    let name = match modifier {
        None => match width {
            Width::W8 => GPR_B[hw as usize],
            Width::W16 => GPR_W[hw as usize],
            Width::W32 => GPR_K[hw as usize],
            Width::W64 | Width::W128 => GPR_Q[hw as usize],
        },
        Some('b') => GPR_B[hw as usize],
        Some('w') => GPR_W[hw as usize],
        Some('k') => GPR_K[hw as usize],
        Some('q') => GPR_Q[hw as usize],
        Some('h') => GPR_H[hw as usize],
        Some(other) => panic!("unsupported asm modifier %{other} on a register operand"),
    };
    if name.is_empty() {
        panic!("glcc native backend: register {} has no high-byte form", GPR_Q[hw as usize]);
    }
    name
}

/// Canonical register for any spelling a clobber list or template can
/// use (any GPR width, `xmmN`).
fn reg_by_name(name: &str) -> Option<PReg> {
    if let Some(hw) = GPR_SPELLINGS.iter().find(|(spelling, _)| *spelling == name).map(|(_, hw)| *hw) {
        return Some(PReg::gpr(hw));
    }
    if let Some(rest) = name.strip_prefix("xmm") {
        return rest.parse::<u8>().ok().filter(|&n| n < 16).map(PReg::vec);
    }
    None
}

/// Every spelling a template or clobber list can use for a GPR, with
/// the hardware encoding it names.
const GPR_SPELLINGS: [(&str, u8); 68] = {
    let mut out: [(&str, u8); 68] = [("", 0); 68];
    let mut n = 0;
    let mut hw = 0;
    while hw < 16 {
        let spellings = [GPR_Q[hw], GPR_K[hw], GPR_W[hw], GPR_B[hw], GPR_H[hw]];
        let mut si = 0;
        while si < 5 {
            let name = spellings[si];
            if !name.is_empty() {
                out[n] = (name, hw as u8);
                n += 1;
            }
            si += 1;
        }
        hw += 1;
    }
    out
};

// ---------------------------------------------------------------------------
// Constraint parsing
// ---------------------------------------------------------------------------

/// How an operand reaches the template.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Reg,
    Mem,
    Imm,
}

struct Constraint {
    kind: Kind,
    /// Pinned GPR (`"a"` is rax), by hardware encoding.
    named: Option<u8>,
    /// The output this input shares a location with.
    tie: Option<u32>,
    inout: bool,
    /// The output is written before the inputs are consumed (`&`).
    early: bool,
    reg_alt: bool,
    mem_alt: bool,
    /// The operand must be in a/b/c/d ("Q" / gcc's rh set).
    abcd: bool,
}

fn parse_constraint(constraint: &str) -> Constraint {
    parse_constraint_checked(constraint).unwrap_or_else(|reason| panic!("glcc native backend: {reason}"))
}

fn parse_constraint_checked(constraint: &str) -> Result<Constraint, String> {
    let mut rest = constraint;
    let mut inout = false;
    let mut early = false;
    loop {
        if let Some(r) = rest.strip_prefix('=') {
            rest = r;
        } else if let Some(r) = rest.strip_prefix('+') {
            inout = true;
            rest = r;
        } else if let Some(r) = rest.strip_prefix('&') {
            early = true;
            rest = r;
        } else {
            break;
        }
    }
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        return Ok(Constraint {
            kind: Kind::Reg,
            named: None,
            tie: rest.parse().ok(),
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
            abcd: false,
        });
    }
    let mut named = None;
    let mut kind = None;
    let mut reg_alt = false;
    let mut mem_alt = false;
    let mut abcd = false;
    while let Some(first) = rest.chars().next() {
        let (letter, tail) = rest.split_at(first.len_utf8());
        rest = tail;
        let (k, n) = match letter {
            "r" | "q" | "g" | "X" => {
                reg_alt = true;
                (Some(Kind::Reg), None)
            }
            // `"A"` nominally selects the rdx:rax pair; like the wrapper
            // path, only rax is carried.
            "a" | "A" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(0))
            }
            "b" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(3))
            }
            "c" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(1))
            }
            "d" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(2))
            }
            "S" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(6))
            }
            "D" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(7))
            }
            // "Q" is any high-byte-addressable register: a, b, c, d.
            "Q" => {
                reg_alt = true;
                abcd = true;
                (Some(Kind::Reg), None)
            }
            "x" | "v" => return Err("vector register operands are not supported by the native backend yet".to_string()),
            "m" | "o" | "V" => {
                mem_alt = true;
                (Some(Kind::Mem), None)
            }
            "i" | "n" | "s" | "I" | "J" | "K" | "L" | "M" | "N" | "Z" | "e" => (Some(Kind::Imm), None),
            "f" | "t" | "u" | "y" => {
                return Err(format!(
                    "asm constraint '{letter}' selects a floating-point register, which is not supported by the native backend"
                ));
            }
            _ => return Err(format!("unsupported asm constraint '{letter}'")),
        };
        if let Some(n) = n {
            named = Some(n);
        }
        // Register classes beat memory, memory beats immediates.
        if (k == Some(Kind::Reg) && kind != Some(Kind::Imm)) || (k.is_some() && kind.is_none()) {
            kind = k;
        }
    }
    if named.is_some() {
        kind = Some(Kind::Reg);
    }
    Ok(Constraint {
        kind: kind.ok_or_else(|| "empty asm constraint".to_string())?,
        named,
        tie: None,
        inout,
        early,
        reg_alt,
        mem_alt,
        abcd,
    })
}

/// Size in bytes of an operand's type.
fn ty_size(ty: &mir::Ty) -> u64 {
    match ty {
        mir::Ty::Bool => 1,
        mir::Ty::Int { bits } => u64::from(bits.div_ceil(8)).max(1),
        mir::Ty::WideInt { bits } => u64::from(bits.div_ceil(8)).max(1),
        mir::Ty::Float(mir::FloatKind::F32) => 4,
        mir::Ty::Float(mir::FloatKind::F64) => 8,
        mir::Ty::Float(_) => 16,
        mir::Ty::Ptr { .. } => 8,
        mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::Vector { .. } => ty.size_bytes(),
        mir::Ty::BuiltinVaList { size, .. } => *size,
        mir::Ty::Void => panic!("glcc native backend: void asm operand"),
        mir::Ty::WasmGcStruct { .. } | mir::Ty::WasmGcArray { .. } | mir::Ty::WasmGcRef { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
    }
}

fn width_of(size: u64) -> Width {
    match size {
        1 => Width::W8,
        2 => Width::W16,
        4 => Width::W32,
        _ => Width::W64,
    }
}

fn const_int(func: &mir::Function, value: mir::Value) -> i64 {
    match &func.values[value].def {
        mir::Def::Const(mir::Const::Int { value, .. }) => i64::try_from(*value).unwrap_or_else(|_| panic!("glcc native backend: asm immediate operand does not fit in 64 bits")),
        mir::Def::Const(mir::Const::Null) | mir::Def::Const(mir::Const::Undef) => 0,
        _ => panic!("glcc native backend: asm operand constraint requires an integer constant"),
    }
}

/// Whether `value` reduces to `global address + constant byte offset`:
/// the shape of GCC's relocatable `"i"` operands (`&string`,
/// `&struct.field`). Walks small arithmetic chains (`ptrtoint(g) + 12`,
/// geps with constant indices) symbolically; a runtime term anywhere
/// returns `None`. Returns `(None, v)` for a plain integer constant.
fn sym_imm_of(module: &mir::Module, func: &mir::Function, value: mir::Value) -> Option<(Option<String>, i128)> {
    if let mir::Def::Const(c) = &func.values[value].def {
        return match c {
            mir::Const::Int { value, .. } => Some((None, *value)),
            mir::Const::Null | mir::Const::Undef => Some((None, 0)),
            _ => None,
        };
    }
    let idx = match &func.values[value].def {
        mir::Def::Inst(i) => *i,
        _ => return None,
    };
    match &func.insts[idx].kind {
        mir::InstKind::PtrToInt(v) | mir::InstKind::IntToPtr(v) | mir::InstKind::Bitcast(v) => sym_imm_of(module, func, *v),
        mir::InstKind::Sext(v) | mir::InstKind::Zext(v) | mir::InstKind::Trunc(v) => sym_imm_of(module, func, *v),
        mir::InstKind::GlobalAddr { global } => Some((Some(module.globals[*global].name.clone()), 0)),
        mir::InstKind::FuncAddr { func } => Some((Some(module.funcs[*func].name.clone()), 0)),
        mir::InstKind::ExternAddr { target } => Some((Some(module.externs[*target].name.clone()), 0)),
        mir::InstKind::Add(a, b) => {
            let (sa, va) = sym_imm_of(module, func, *a)?;
            let (sb, vb) = sym_imm_of(module, func, *b)?;
            match (sa, sb) {
                (None, None) => Some((None, va.wrapping_add(vb))),
                (Some(s), None) | (None, Some(s)) => Some((Some(s), va.wrapping_add(vb))),
                (Some(_), Some(_)) => None,
            }
        }
        mir::InstKind::Sub(a, b) => {
            let (sa, va) = sym_imm_of(module, func, *a)?;
            let (sb, vb) = sym_imm_of(module, func, *b)?;
            match (sa, sb) {
                (None, None) => Some((None, va.wrapping_sub(vb))),
                (Some(s), None) => Some((Some(s), va.wrapping_sub(vb))),
                _ => None,
            }
        }
        mir::InstKind::Mul(a, b) => {
            let (sa, va) = sym_imm_of(module, func, *a)?;
            let (sb, vb) = sym_imm_of(module, func, *b)?;
            if sa.is_some() || sb.is_some() {
                return None;
            }
            Some((None, va.wrapping_mul(vb)))
        }
        mir::InstKind::GetElementPtr { base, indices } => {
            let (sym, mut off) = sym_imm_of(module, func, *base)?;
            let mut ty = match &func.values[*base].ty {
                mir::Ty::Ptr { pointee, .. } => (**pointee).clone(),
                _ => return None,
            };
            for idx in indices {
                match idx {
                    mir::GepIndex::Field(i) => {
                        let mir::Ty::Struct { fields, offsets, .. } = &ty else { return None };
                        off += offsets[*i as usize] as i128;
                        ty = fields[*i as usize].clone();
                    }
                    mir::GepIndex::ConstIndex(c) => {
                        let elem = match &ty {
                            mir::Ty::Array { elem, .. } | mir::Ty::Vector { elem, .. } => (**elem).clone(),
                            _ => return None,
                        };
                        off += *c as i128 * elem.size_bytes() as i128;
                        ty = elem;
                    }
                    mir::GepIndex::Index(_) => return None,
                }
            }
            Some((sym, off))
        }
        _ => None,
    }
}

fn is_int_const(func: &mir::Function, value: mir::Value) -> bool {
    matches!(&func.values[value].def, mir::Def::Const(mir::Const::Int { .. } | mir::Const::Null | mir::Const::Undef))
}

/// Whether `value` addresses the per-TU placeholder object for a GCC
/// global register variable naming the stack pointer
/// (`current_stack_pointer asm("rsp")`): the register itself is not
/// modeled, so the object is inert storage and asm operands on it —
/// the kernel headers' ASM_CALL_CONSTRAINT `"+r"(current_stack_pointer)`
/// — carry no template-visible value. Materializing them as a
/// load/store round-trip through the placeholder is actively wrong
/// when the template is a literal call that clobbers the address
/// register chosen for the round-trip.
fn is_sp_placeholder_operand(module: &mir::Module, func: &mir::Function, value: mir::Value) -> bool {
    let Some(v) = func.values.get(value) else { return false };
    let mir::Def::Inst(inst) = v.def else { return false };
    let Some(i) = func.insts.get(inst) else { return false };
    let mir::InstKind::GlobalAddr { global } = &i.kind else { return false };
    let Some(g) = module.globals.get(*global) else { return false };
    g.local && matches!(g.name.as_str(), "rsp" | "sp" | "wsp")
}

/// Canonical pregs a clobber string names; `None` for `memory`/`cc` and
/// other non-register names. Stack/frame pointer clobbers panic.
fn parse_clobber(clobber: &str) -> Option<PReg> {
    let name = clobber.strip_prefix('%').unwrap_or(clobber);
    match reg_by_name(name) {
        Some(preg) if preg.class == crate::machine::RegClass::Gpr && matches!(preg.hw, 4 | 5) => {
            panic!("glcc native backend: clobbering the {} is not supported", GPR_Q[preg.hw as usize])
        }
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Template register detection
// ---------------------------------------------------------------------------

/// Whether `text` mentions `name` as a standalone token.
fn mentions_token(text: &str, name: &str) -> bool {
    let bytes = text.as_bytes();
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut from = 0;
    while let Some(pos) = text[from..].find(name) {
        let at = from + pos;
        let end = at + name.len();
        let before_ok = at == 0 || !ident(bytes[at - 1]);
        let after_ok = end >= bytes.len() || !ident(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        from = end;
    }
    false
}

/// Registers the template mentions literally (`%%rax`, `%%xmm3`, `%%al`).
/// The scan works over a copy with `%`-escapes blanked, so `%%` opens a
/// literal token while `%N`/`%[name]`/`%l[name]` are operand references.
fn mentioned_regs(template: &str) -> Vec<&'static str> {
    // Register names in assembler directives are arguments, not uses:
    // the extable macro lists every GPR in `.irp rs,rax,rcx,...`, and
    // treating those as clobbers leaves the allocator no registers.
    let instructions: String = template
        .lines()
        .map(|line| if line.trim_start().starts_with('.') { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n");
    let template = &instructions;
    let mut literal = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            literal.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
            }
            Some('[') => {
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                }
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    for c in chars.by_ref() {
                        if c == ']' {
                            break;
                        }
                    }
                } else {
                    while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                        chars.next();
                    }
                }
            }
            _ => {
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
                while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    chars.next();
                }
            }
        }
        literal.push(' ');
    }
    let mut found = Vec::new();
    for (spelling, _) in GPR_SPELLINGS {
        if mentions_token(&literal, spelling) && !found.contains(&spelling) {
            found.push(spelling);
        }
    }
    for name in XMM_NAMES {
        if mentions_token(&literal, name) {
            found.push(name);
        }
    }
    found
}

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

/// Operands the template reads through the high-byte modifier (`%hN`).
/// Named operands can't carry a modifier in the render grammar, so the
/// scan only needs the `%h<digit>` form.
fn hi_byte_refs(template: &str) -> Vec<usize> {
    let b = template.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'%' {
            i += 1;
            continue;
        }
        if i + 1 < b.len() && b[i + 1] == b'%' {
            i += 2;
            continue;
        }
        let mut j = i + 1;
        let modified = j < b.len() && b[j].is_ascii_alphabetic();
        if modified {
            j += 1;
        }
        let start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if modified && b[i + 1] == b'h' && j > start {
            out.push(template[start..j].parse().unwrap());
        }
        i = j.max(i + 1);
    }
    out
}

/// Operand references (`%N`, `%[name]`) in one template line, resolved
/// through the slot names.
fn operand_refs_in(line: &str, names: &[Option<String>]) -> Vec<usize> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] != b'%' {
            i += 1;
            continue;
        }
        if b[i + 1] == b'%' {
            i += 2;
            continue;
        }
        let mut j = i + 1;
        if b[j] == b'[' {
            let start = j + 1;
            while j < b.len() && b[j] != b']' {
                j += 1;
            }
            let name = &line[start..j.min(b.len())];
            j += 1;
            let mut digits = String::new();
            while j < b.len() && b[j].is_ascii_digit() {
                digits.push(b[j] as char);
                j += 1;
            }
            if !digits.is_empty() {
                out.push(digits.parse().unwrap());
            } else if let Some(idx) = names.iter().position(|n| n.as_deref() == Some(name)) {
                out.push(idx);
            }
            i = j;
            continue;
        }
        if b[j].is_ascii_alphabetic() {
            j += 1;
        }
        let start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > start {
            out.push(line[start..j].parse().unwrap());
        }
        i = j.max(i + 1);
    }
    out
}

/// The selection-side plan for one asm block.
pub struct AsmPlan {
    pub slots: Vec<AsmSlot>,
    /// Registers written by the template beyond its operand defs: named
    /// clobbers plus literal register mentions. Never includes rsp/rbp.
    pub clobbers: Vec<PReg>,
}

/// Plan one asm block for the x86-64 native backend. Panics loudly on
/// shapes the backend cannot honor (stable messages; tests match on
/// them), mirroring the rest of the native backend.
pub fn plan_x86_64(block: &mir::AsmBlock, func: &mir::Function, module: &mir::Module) -> AsmPlan {
    let outputs = block.outputs as usize;
    let mut slots: Vec<AsmSlot> = Vec::with_capacity(block.operands.len());
    let mut abcd_ops: Vec<usize> = Vec::new();

    for (i, operand) in block.operands.iter().enumerate() {
        // A bracketed constraint names another operand: `[sum]` is the
        // named spelling of a matching `"0"`-style tie.
        let constraint_text = if operand.constraint.starts_with('[') && operand.constraint.ends_with(']') {
            let name = &operand.constraint[1..operand.constraint.len() - 1];
            let target = block
                .operands
                .iter()
                .position(|op| op.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("glcc native backend: asm constraint names unknown operand [{name}]"));
            target.to_string()
        } else {
            operand.constraint.clone()
        };
        let constraint = parse_constraint(&constraint_text);
        let is_output = i < outputs;
        if is_output && constraint.tie.is_some() {
            panic!("glcc native backend: asm output cannot be a matching constraint");
        }
        if is_output && constraint.kind == Kind::Imm {
            panic!("glcc native backend: asm output cannot be an immediate");
        }
        // A tied input rides its target output's slot: the output's
        // read side carries the input value (selection wires that up),
        // the def carries the tie, and this slot renders the target's
        // register so GCC numbering keeps working.
        if !is_output && let Some(tie) = constraint.tie {
            let target = tie as usize;
            if target >= outputs {
                panic!("glcc native backend: asm operand number out of range");
            }
            let target_slot = &slots[target];
            slots.push(AsmSlot {
                kind: target_slot.kind.clone(),
                width: target_slot.width,
                is_use: false,
                is_def: false,
                early: false,
                pin: target_slot.pin,
                class: target_slot.class,
                rides: Some(target),
                name: operand.name.clone(),
            });
            continue;
        }
        let size = ty_size(&operand.ty);
        // An operand with several alternatives (`"Ir"`) takes the
        // immediate only when the value is a constant, matching GCC's
        // constraint matching; otherwise a register or memory
        // alternative carries it.
        let mut kind = constraint.kind;
        let mut imm = None;
        let mut sym_imm = None;
        match kind {
            Kind::Imm if is_int_const(func, operand.value) => {
                let value = const_int(func, operand.value);
                // "Ir" means the I range (0..31) or a register, like
                // GCC. The register spelling is not just a fallback for
                // large values: bts/bt with an immediate indexes within
                // the addressed word, so a bit number past 31 must be
                // in a register for the CPU to select the right word.
                if constraint.reg_alt && !(0..=31).contains(&value) {
                    kind = Kind::Reg;
                } else {
                    imm = Some(value);
                }
            }
            Kind::Imm if constraint.reg_alt => kind = Kind::Reg,
            Kind::Imm if constraint.mem_alt => kind = Kind::Mem,
            // GCC's "i" also accepts relocatable constants: a global
            // address (+ constant offset), rendered as the symbol name.
            Kind::Imm => match sym_imm_of(module, func, operand.value) {
                // A plain constant (the chain folded away the symbol).
                Some((None, v)) => imm = Some(i64::try_from(v).unwrap_or_else(|_| panic!("glcc native backend: asm immediate operand does not fit in 64 bits"))),
                Some((Some(sym), addend)) => {
                    let addend = i64::try_from(addend).unwrap_or_else(|_| panic!("glcc native backend: asm symbol offset does not fit in 64 bits"));
                    sym_imm = Some(AsmSlotKind::SymImm { sym, addend });
                }
                None => panic!(
                    "glcc native backend: asm operand constraint requires an integer constant in {} (operand {i}, constraint {:?}, value {:?})
TEMPLATE:
{}",
                    func.name, operand.constraint, operand.value, block.template
                ),
            },
            _ => {}
        }
        if kind == Kind::Reg {
            if size > 8 {
                panic!("glcc native backend: asm register operand is wider than a register");
            }
            if matches!(operand.ty, mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::Vector { .. } | mir::Ty::Float(_)) {
                panic!("glcc native backend: aggregate and floating-point register asm operands are not supported yet");
            }
        }
        // Memory slots are always address uses: the template reads and
        // writes the location in place, so even a `+m` output carries
        // no register def. A register output's read side (its `+`
        // current value or a tied input's value) is carried by the
        // slot's use operand; the def ties to it.
        let tied_by_input = is_output && block.operands.iter().skip(outputs).any(|op| op.tie == Some(i as u32));
        let (is_use, is_def) = match kind {
            Kind::Mem => (true, false),
            _ => (!is_output || constraint.inout || tied_by_input, is_output),
        };
        if constraint.abcd && kind == Kind::Reg {
            abcd_ops.push(i);
        }
        let (slot_kind, is_use, is_def) = if is_sp_placeholder_operand(module, func, operand.value) {
            (AsmSlotKind::Imm(0), false, false)
        } else {
            (
                match kind {
                    Kind::Reg => AsmSlotKind::Reg,
                    Kind::Mem => AsmSlotKind::Mem,
                    Kind::Imm => sym_imm.unwrap_or_else(|| AsmSlotKind::Imm(imm.expect("immediate operand without a value"))),
                },
                is_use,
                is_def,
            )
        };
        slots.push(AsmSlot {
            kind: slot_kind,
            width: width_of(size),
            class: crate::machine::RegClass::Gpr,
            is_use,
            is_def,
            early: is_output && constraint.early,
            pin: constraint.named.map(PReg::gpr),
            rides: None,
            name: operand.name.clone(),
        });
    }

    let mut clobbers: Vec<PReg> = Vec::new();
    for clobber in &block.clobbers {
        if let Some(preg) = parse_clobber(clobber)
            && !clobbers.contains(&preg)
        {
            clobbers.push(preg);
        }
    }

    // Registers the template mentions literally are clobbered even when
    // undeclared — a template scratch register must not hold a live
    // value across the block. rsp/rbp are never allocatable so their
    // mentions need no clobber (reading them is legitimate).
    let explicit_pins: Vec<PReg> = slots.iter().filter_map(|slot| slot.pin).collect();
    for name in mentioned_regs(&block.template) {
        let Some(preg) = reg_by_name(name) else { continue };
        if preg.class == crate::machine::RegClass::Gpr && matches!(preg.hw, 4 | 5) {
            continue;
        }
        if !clobbers.contains(&preg) && !explicit_pins.contains(&preg) {
            clobbers.push(preg);
        }
    }

    // `%hN` and "Q" operands must land in a/b/c/d (gcc's rh set), and
    // a high-byte register cannot share an instruction with a REX
    // operand — so every operand referenced on a `%h` line joins the
    // same set. Regalloc has no class subsets, so pin each such slot to
    // a distinct register the rest of the plan leaves free.
    let mut pinned = explicit_pins;
    let mut used: Vec<u8> = pinned.iter().map(|p| p.hw).chain(clobbers.iter().map(|p| p.hw)).collect();
    let names: Vec<Option<String>> = slots.iter().map(|s| s.name.clone()).collect();
    let mut refs = abcd_ops;
    if !hi_byte_refs(&block.template).is_empty() {
        for line in block.template.lines() {
            if !line.contains("%h") {
                continue;
            }
            for idx in operand_refs_in(line, &names) {
                if idx < slots.len() && !refs.contains(&idx) {
                    refs.push(idx);
                }
            }
        }
    }
    for op_idx in refs {
        let target = slots[op_idx].rides.unwrap_or(op_idx);
        if slots[target].pin.is_some() {
            continue;
        }
        let Some(hw) = (0u8..4).find(|hw| !used.contains(hw)) else {
            panic!("glcc native backend: no free a/b/c/d register for the asm's high-byte operands");
        };
        let preg = PReg::gpr(hw);
        slots[target].pin = Some(preg);
        pinned.push(preg);
        used.push(hw);
    }

    // A declared clobber may not name a register an operand pins.
    for pin in &pinned {
        if clobbers.contains(pin) {
            panic!("glcc native backend: asm constraint names the clobbered register {}", GPR_Q[pin.hw as usize]);
        }
    }

    if !block.labels.is_empty() {
        slots.push(AsmSlot {
            kind: AsmSlotKind::Sel,
            width: Width::W32,
            class: crate::machine::RegClass::Gpr,
            is_use: false,
            is_def: true,
            early: false,
            pin: None,
            rides: None,
            name: None,
        });
    }

    AsmPlan { slots, clobbers }
}

// ---------------------------------------------------------------------------
// Template rendering and blob assembly
// ---------------------------------------------------------------------------

/// Render context: the physical register assigned to each RA operand of
/// the block (probe mode passes a stand-in for every slot).
pub struct RenderCx<'a> {
    pub slots: &'a [AsmSlot],
    /// Physical register of slot `i` (Reg/Mem/Sel slots only).
    pub preg_of: &'a dyn Fn(usize) -> PReg,
    pub labels: &'a [String],
    pub unique: u32,
}

/// Read a `[...]` name, leaving the cursor just past the `]`.
fn bracket_name(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut name = String::new();
    for c in chars.by_ref() {
        if c == ']' {
            break;
        }
        name.push(c);
    }
    name
}

fn named_slot(cx: &RenderCx, name: &str) -> usize {
    cx.slots
        .iter()
        .position(|slot| slot.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("glcc native backend: asm template references unknown operand name [{name}]"))
}

/// Render the template for x86-64: `%%`, `%N`, `%cN`/`%nN`,
/// `%bN`/`%wN`/`%kN`/`%qN`/`%hN`, `%[name]`, `%l[name]`, and `%=`.
pub fn render_x86_64(template: &str, cx: &RenderCx) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
                out.push('%');
            }
            Some('=') => {
                chars.next();
                out.push_str(&cx.unique.to_string());
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let Some(index) = cx.labels.iter().position(|label| *label == name) else {
                        panic!("glcc native backend: asm template references unknown label [{name}]");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                } else {
                    // `%lN` numbers labels in the operand space, after
                    // the C operands (the goto selector is not one).
                    let mut digits = String::new();
                    while let Some(c) = chars.peek() {
                        if c.is_ascii_digit() {
                            digits.push(*c);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    let Ok(number) = digits.parse::<usize>() else {
                        panic!(
                            "expected label number or '[' after %l in asm template
TEMPLATE:
{}",
                            template
                        );
                    };
                    let operands = cx.slots.len() - usize::from(matches!(cx.slots.last(), Some(AsmSlot { kind: AsmSlotKind::Sel, .. })));
                    let Some(index) = number.checked_sub(operands).filter(|index| *index < cx.labels.len()) else {
                        panic!("glcc native backend: asm template references unknown label %l{number}");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                }
            }
            Some('[') => {
                chars.next();
                let name = bracket_name(&mut chars);
                let index = named_slot(cx, &name);
                out.push_str(&expand_x86_64(cx, index, None));
            }
            _ => {
                let modifier = match chars.peek() {
                    Some(c) if c.is_ascii_alphabetic() => {
                        let c = *c;
                        chars.next();
                        Some(c)
                    }
                    _ => None,
                };
                // A modifier may apply to a named operand too
                // (`%c[size]` prints the constant without the `$`).
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let index = named_slot(cx, &name);
                    out.push_str(&expand_x86_64(cx, index, modifier));
                    continue;
                }
                let mut digits = String::new();
                while let Some(c) = chars.peek() {
                    if c.is_ascii_digit() {
                        digits.push(*c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let Ok(index) = digits.parse::<usize>() else {
                    panic!(
                        "bad `%` sequence in asm template: %{}{modifier:?}
TEMPLATE:
{}",
                        digits, template
                    );
                };
                if index >= cx.slots.len() {
                    panic!("glcc native backend: asm template references operand {index} which does not exist");
                }
                out.push_str(&expand_x86_64(cx, index, modifier));
            }
        }
    }
    out
}

fn expand_x86_64(cx: &RenderCx, index: usize, modifier: Option<char>) -> String {
    let slot = &cx.slots[index];
    match &slot.kind {
        AsmSlotKind::Imm(value) => match modifier {
            // `%nN` prints the negated constant (xor-style templates).
            Some('n') => format!("{}", -value),
            Some('c') => format!("{value}"),
            Some('b' | 'w' | 'k' | 'q') | None => format!("${value}"),
            Some(other) => panic!("unsupported asm modifier %{other} on an immediate"),
        },
        AsmSlotKind::SymImm { sym, addend } => {
            // `.long sym - .` style references need the bare symbol;
            // anything else takes the AT&T immediate form. The symbol
            // rides the fragment's relocation pass unchanged.
            let text = if *addend == 0 { sym.clone() } else { format!("{sym}{addend:+}") };
            match modifier {
                // `%a`/`%p` print the bare symbol like `%c` (GCC prints
                // a symbol operand's address as an absolute reference).
                Some('a' | 'c' | 'p') => text,
                Some('b' | 'w' | 'k' | 'q') | None => format!("${text}"),
                Some(other) => panic!("unsupported asm modifier %{other} on a symbol immediate"),
            }
        }
        AsmSlotKind::Mem => {
            let preg = (cx.preg_of)(index);
            match modifier {
                None => format!("(%{})", GPR_Q[preg.hw as usize]),
                Some(other) => panic!("unsupported asm modifier %{other} on a memory operand"),
            }
        }
        AsmSlotKind::Reg => format!("%{}", gpr_name((cx.preg_of)(index).hw, modifier, slot.width)),
        AsmSlotKind::Sel => panic!("glcc native backend: the asm goto selector is not a numbered operand"),
    }
}

/// A relocation the assembled fragment needs, carrying the glasm
/// symbol name for the caller to resolve.
#[derive(Clone, Debug)]
pub struct FragmentReloc {
    pub offset: u32,
    pub size: u8,
    pub pcrel: bool,
    pub addend: i64,
    /// The ELF relocation type glasm assigned (arch-specific; PPC64
    /// selection maps these to `RelocKind`s, where size+pc-rel alone
    /// cannot tell `ADDR16_HA` from `ADDR16_LO`).
    pub r_type: u32,
    /// `None`: the relocation targets the named symbol in `sym`.
    /// `Some((section, offset))`: it targets a fragment-local label
    /// defined at that position — the caller synthesizes a symbol.
    pub local: Option<(String, i64)>,
    pub sym: String,
}

/// A non-`.text` section the fragment's `.pushsection` wrote (the
/// kernel's ALTERNATIVE/ANNOTATE blocks emit metadata this way).
#[derive(Clone, Debug)]
pub struct FragmentSection {
    pub name: String,
    pub write: bool,
    pub exec: bool,
    pub nobits: bool,
    pub data: Vec<u8>,
    pub relocs: Vec<FragmentReloc>,
    /// Symbols defined by the fragment in this section (the kernel's
    /// `__SCT__*` static-call trampolines are global labels emitted
    /// into `.static_call.text` by inline asm).
    pub symbols: Vec<FragmentSymbol>,
}

#[derive(Clone, Debug)]
pub struct FragmentSymbol {
    pub name: String,
    pub value: i64,
    pub global: bool,
    pub weak: bool,
}

/// An assembled fragment: `.text` bytes, its relocations, any side
/// sections it created, and the symbols defined in `.text`.
/// The fragment-local (section, offset) a fragment relocation
/// targets, normalized from either glasm's local pair or its
/// `<section X>` marker. Encode-time fragments are authoritative:
/// the selection-time probe renders with stand-in registers whose
/// encodings can differ in length (RISC-V compression, x86 register
/// widths), shifting every later local label, so probe label
/// offsets must never be paired with encode-time addends.
pub fn reloc_local(rel: &FragmentReloc) -> Option<(String, i64)> {
    rel.local.clone().or_else(|| rel.sym.strip_prefix("<section ").and_then(|s| s.strip_suffix('>')).map(|s| (s.to_string(), 0)))
}

pub type FragmentAssembly = (Vec<u8>, Vec<FragmentReloc>, Vec<FragmentSection>, Vec<FragmentSymbol>);

/// Assemble AT&T x86-64 text into `.text` bytes, its symbol
/// relocations, and any side sections the fragment created (the caller
/// resolves relocation names).
pub fn assemble_x86_64(text: &str) -> Result<FragmentAssembly, String> {
    assemble_fragment(text, GArch::X86_64)
}

fn assemble_fragment(text: &str, arch: GArch) -> Result<FragmentAssembly, String> {
    let stmts = glasm::gas::parse_module(text, arch).map_err(|errs| errs.iter().map(|e| format!("line {}: {}", e.line, e.msg)).collect::<Vec<_>>().join("; "))?;
    // Subsections stay unmerged: merged bytes would land in the
    // middle of the enclosing function's stream (fallthrough into
    // the alternative replacement). They are re-homed below as
    // `<section>.subsection1` side sections appended after the
    // function's text in the output section.
    let module = glasm::assemble::assemble_keep_subsections(&stmts, arch).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("; "))?;

    // Subsection shadow sections (`<real>\\u{1}sub<n>`) group by real
    // section name, concatenated in subsection-number order.
    let sub_no = |name: &str| -> usize { name.split('\u{1}').nth(1).and_then(|t| t.strip_prefix("sub")).and_then(|d| d.parse().ok()).unwrap_or(0) };
    let mut sub_info: std::collections::HashMap<usize, (String, i64)> = std::collections::HashMap::new();
    let mut sub_by_name: std::collections::HashMap<String, (String, i64)> = std::collections::HashMap::new();
    {
        let mut groups: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
        for (idx, sec) in module.sections.iter().enumerate() {
            if sec.name.contains('\u{1}') {
                groups.entry(sec.name.split('\u{1}').next().unwrap_or("").to_string()).or_default().push(idx);
            }
        }
        for (real, mut idxs) in groups {
            idxs.sort_by_key(|&i| (sub_no(&module.sections[i].name), i));
            let combined = format!("{real}.subsection1");
            let mut base = 0i64;
            for idx in idxs {
                sub_info.insert(idx, (combined.clone(), base));
                sub_by_name.insert(module.sections[idx].name.clone(), (combined.clone(), base));
                base += module.sections[idx].data.len() as i64;
            }
        }
    }
    // Combined subsection side sections, created up front (data
    // concatenated in sub order) so relocs/symbols attach by name.
    let mut sides: Vec<FragmentSection> = Vec::new();
    {
        let mut combined_names: Vec<String> = Vec::new();
        for (idx, sec) in module.sections.iter().enumerate() {
            if let Some((combined, _)) = sub_info.get(&idx)
                && !combined_names.contains(combined)
            {
                combined_names.push(combined.clone());
            }
            let _ = sec;
        }
        for combined in combined_names {
            let mut data = Vec::new();
            let mut flags = (false, true, false);
            for (idx, sec) in module.sections.iter().enumerate() {
                let Some((name, _)) = sub_info.get(&idx) else { continue };
                if *name != combined {
                    continue;
                }
                if data.is_empty() {
                    flags = match sec.flags {
                        glasm::insn::SectionFlags::Text => (false, true, false),
                        glasm::insn::SectionFlags::Data => (true, false, false),
                        glasm::insn::SectionFlags::Bss => (true, false, true),
                        glasm::insn::SectionFlags::TlsData => (true, false, false),
                        glasm::insn::SectionFlags::TlsBss => (true, false, true),
                        glasm::insn::SectionFlags::Rodata | glasm::insn::SectionFlags::Debug | glasm::insn::SectionFlags::RiscvAttributes => (false, false, false),
                        glasm::insn::SectionFlags::Custom { write, exec, nobits, .. } => (write, exec, nobits),
                    };
                }
                data.extend_from_slice(&sec.data);
            }
            sides.push(FragmentSection {
                name: combined,
                write: flags.0,
                exec: flags.1,
                nobits: flags.2,
                data,
                relocs: Vec::new(),
                symbols: Vec::new(),
            });
        }
    }

    let local_of = |r: &glasm::assemble::Reloc| -> Result<Option<(String, i64)>, String> {
        match &r.target {
            glasm::assemble::Target::Symbol(i) => {
                let s = &module.symbols[*i];
                if s.defined
                    && !s.extern_
                    && let Some(sect) = s.sect
                {
                    return Ok(Some((module.sections[sect].name.clone(), s.value)));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    };
    let name_of = |r: &glasm::assemble::Reloc| -> Result<String, String> {
        match &r.target {
            glasm::assemble::Target::Symbol(i) => Ok(module.symbols[*i].name.clone()),
            // A fragment-local target (a local label's section) gets an
            // unambiguous marker; the caller retargets it to the
            // enclosing function.
            glasm::assemble::Target::Section(s) => Ok(format!("<section {}>", module.sections[*s].name)),
            glasm::assemble::Target::Abs => Err("inline asm references the null symbol".to_string()),
        }
    };
    let mut relocs = Vec::new();
    for r in &module.relocs {
        let mut rel = FragmentReloc {
            offset: r.offset as u32,
            size: r.size,
            pcrel: r.pcrel,
            addend: r.addend,
            r_type: r.r_type,
            local: local_of(r)?,
            sym: name_of(r)?,
        };
        if let Some((section, label)) = &rel.local
            && let Some((combined, base)) = sub_by_name.get(section)
        {
            rel.local = Some((combined.clone(), base + label));
        }
        if rel.sym.starts_with("<section ")
            && let Some(inner) = rel.sym.strip_prefix("<section ").and_then(|x| x.strip_suffix('>'))
            && let Some((combined, _)) = sub_by_name.get(inner)
        {
            rel.sym = format!("<section {combined}>");
        }
        if let Some((combined, base)) = sub_info.get(&r.section) {
            rel.offset = (rel.offset as i64 + base) as u32;
            let side = sides.iter_mut().find(|s| s.name == *combined).expect("combined subsection side");
            side.relocs.push(rel);
        } else if r.section == 0 && module.sections[0].name == ".text" {
            relocs.push(rel);
        } else {
            let sect = &module.sections[r.section];
            match sides.iter_mut().find(|s| s.name == sect.name) {
                Some(side) => side.relocs.push(rel),
                None => sides.push(FragmentSection {
                    name: sect.name.clone(),
                    write: false,
                    exec: false,
                    nobits: false,
                    data: Vec::new(),
                    relocs: vec![rel],
                    symbols: Vec::new(),
                }),
            }
        }
    }
    let mut code = Vec::new();
    for (idx, section) in module.sections.iter().enumerate() {
        if sub_info.contains_key(&idx) {
            continue;
        }
        if section.name == ".text" {
            code.extend_from_slice(&section.data);
            continue;
        }
        if section.data.is_empty() {
            continue;
        }
        let (write, exec, nobits) = match section.flags {
            glasm::insn::SectionFlags::Text => (false, true, false),
            glasm::insn::SectionFlags::Data => (true, false, false),
            glasm::insn::SectionFlags::Bss => (true, false, true),
            glasm::insn::SectionFlags::TlsData => (true, false, false),
            glasm::insn::SectionFlags::TlsBss => (true, false, true),
            glasm::insn::SectionFlags::Rodata | glasm::insn::SectionFlags::Debug | glasm::insn::SectionFlags::RiscvAttributes => (false, false, false),
            glasm::insn::SectionFlags::Custom { write, exec, nobits, .. } => (write, exec, nobits),
        };
        match sides.iter_mut().find(|s| s.name == section.name) {
            Some(side) => {
                side.data = section.data.clone();
                side.write = write;
                side.exec = exec;
                side.nobits = nobits;
            }
            None => sides.push(FragmentSection {
                name: section.name.clone(),
                write,
                exec,
                nobits,
                data: section.data.clone(),
                relocs: Vec::new(),
                symbols: Vec::new(),
            }),
        }
    }
    let mut text_symbols = Vec::new();
    for sym in &module.symbols {
        if !sym.defined || sym.extern_ {
            continue;
        }
        let Some(sect) = sym.sect else { continue };
        let section = &module.sections[sect];
        if let Some((combined, base)) = sub_info.get(&sect) {
            if let Some(side) = sides.iter_mut().find(|s| s.name == *combined) {
                side.symbols.push(FragmentSymbol {
                    name: sym.name.clone(),
                    value: sym.value + base,
                    global: sym.global,
                    weak: sym.weak,
                });
            }
            continue;
        }
        let symbol = FragmentSymbol {
            name: sym.name.clone(),
            value: sym.value,
            global: sym.global,
            weak: sym.weak,
        };
        if section.name == ".text" {
            text_symbols.push(symbol);
        } else if let Some(side) = sides.iter_mut().find(|s| s.name == section.name) {
            side.symbols.push(symbol);
        }
    }
    Ok((code, relocs, sides, text_symbols))
}

/// The complete assembled blob for one block: rendered template plus,
/// for `asm goto`, the per-label selector stubs (defined before the
/// template, so execution falls into no stub) and the fallthrough clear.
pub fn blob_x86_64(
    template: &str,
    slots: &[AsmSlot],
    labels: &[String],
    is_basic: bool,
    is_goto: bool,
    unique: u32,
    preg_of: &dyn Fn(usize) -> PReg,
) -> Result<FragmentAssembly, String> {
    let cx = RenderCx { slots, preg_of, labels, unique };
    let selector = if is_goto {
        let slot = slots
            .iter()
            .position(|slot| matches!(slot.kind, AsmSlotKind::Sel))
            .expect("goto block without a selector slot");
        Some(GPR_K[(cx.preg_of)(slot).hw as usize])
    } else {
        None
    };
    let mut text = String::new();
    if let Some(sel) = selector {
        // The stubs live before the template: control enters the blob
        // at its start, so a jump skips over them, and each stub writes
        // its selector number and rejoins after the fallthrough clear.
        text.push_str(&format!("\tjmp .Lasm{unique}_entry\n"));
        for i in 0..labels.len() {
            text.push_str(&format!(".Lasm{unique}_{i}:\n\tmovl ${}, %{sel}\n\tjmp .Lasm{unique}_merge\n", i + 1));
        }
        text.push_str(&format!(".Lasm{unique}_entry:\n"));
    }
    if is_basic {
        text.push_str(template);
    } else {
        text.push_str(&render_x86_64(template, &cx));
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if let Some(sel) = selector {
        text.push_str(&format!("\txorl %{sel}, %{sel}\n\t.Lasm{unique}_merge:\n"));
    }
    if let Some(path) = std::env::var_os("GLCC_ASM_TEXT_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "--- asm {unique} ---\n{text}");
        }
    }
    assemble_x86_64(&text)
}

// ---------------------------------------------------------------------------
// PowerPC64
// ---------------------------------------------------------------------------
//
// Parallel to the x86-64 planner above: same slot protocol, PPC64
// constraint letters and register classes. The template is rendered
// post-RA and assembled by glasm's PPC64 GAS backend (core integer/FP
// today; VMX/VSX mnemonics ride in via glasm). Notable differences
// from x86-64: registers render bare (`r3`, `f1`, `v2` — no `%`),
// immediates render bare (no `$`), and memory operands render
// `0(rN)` (the address rides in a GPR, displacement zero).

/// Canonical template name of a PPC64 register by class.
fn ppc_reg_name(preg: PReg) -> String {
    match preg.class {
        crate::machine::RegClass::Gpr => format!("r{}", preg.hw),
        crate::machine::RegClass::Vec => format!("f{}", preg.hw),
        crate::machine::RegClass::Vmx => format!("v{}", preg.hw),
    }
}

/// Parse a PPC64 register spelling (`r3`, `f1`, `v2`) to its preg.
fn ppc_reg_by_name(name: &str) -> Option<PReg> {
    let (class, rest) = match name.as_bytes().first() {
        Some(b'r') => (crate::machine::RegClass::Gpr, &name[1..]),
        Some(b'f') => (crate::machine::RegClass::Vec, &name[1..]),
        Some(b'v') => (crate::machine::RegClass::Vmx, &name[1..]),
        _ => return None,
    };
    let hw: u8 = rest.parse().ok()?;
    if hw > 31 {
        return None;
    }
    Some(PReg { hw, class })
}

struct PpcConstraint {
    kind: Kind,
    /// Register class for `Kind::Reg` operands.
    class: crate::machine::RegClass,
    pin: Option<PReg>,
    tie: Option<u32>,
    inout: bool,
    early: bool,
    reg_alt: bool,
    mem_alt: bool,
}

fn parse_constraint_ppc_checked(constraint: &str) -> Result<PpcConstraint, String> {
    let mut rest = constraint;
    let mut inout = false;
    let mut early = false;
    loop {
        if let Some(r) = rest.strip_prefix('=') {
            rest = r;
        } else if let Some(r) = rest.strip_prefix('+') {
            inout = true;
            rest = r;
        } else if let Some(r) = rest.strip_prefix('&') {
            early = true;
            rest = r;
        } else {
            break;
        }
    }
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        return Ok(PpcConstraint {
            kind: Kind::Reg,
            class: crate::machine::RegClass::Gpr,
            pin: None,
            tie: rest.parse().ok(),
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
        });
    }
    // A register-variable pin rewritten by lowering (`r5`, `f1`, `v2`).
    if let Some(preg) = ppc_reg_by_name(rest) {
        return Ok(PpcConstraint {
            kind: Kind::Reg,
            class: preg.class,
            pin: Some(preg),
            tie: None,
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
        });
    }
    let mut kind: Option<Kind> = None;
    let mut class = crate::machine::RegClass::Gpr;
    let mut reg_alt = false;
    let mut mem_alt = false;
    while let Some(first) = rest.chars().next() {
        let (letter, tail) = rest.split_at(first.len_utf8());
        rest = tail;
        let (k, kc): (Option<Kind>, Option<crate::machine::RegClass>) = match letter {
            "r" | "q" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(crate::machine::RegClass::Gpr))
            }
            "g" => {
                reg_alt = true;
                mem_alt = true;
                (Some(Kind::Reg), Some(crate::machine::RegClass::Gpr))
            }
            "f" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(crate::machine::RegClass::Vec))
            }
            "v" => {
                reg_alt = true;
                (Some(Kind::Reg), Some(crate::machine::RegClass::Vmx))
            }
            "m" | "o" => {
                mem_alt = true;
                (Some(Kind::Mem), None)
            }
            "i" | "n" | "s" => (Some(Kind::Imm), None),
            "w" => return Err("asm constraint 'w' selects a VSX register, which is not supported by the native backend yet".to_string()),
            "b" => return Err("asm constraint 'b' selects a condition-register bit, which is not supported by the native backend yet".to_string()),
            other => return Err(format!("unsupported asm constraint '{other}'")),
        };
        if let Some(kc) = kc
            && kind != Some(Kind::Reg)
        {
            class = kc;
        }
        // Register classes beat memory, memory beats immediates.
        if (k == Some(Kind::Reg) && kind != Some(Kind::Imm)) || (k.is_some() && kind.is_none()) {
            kind = k;
        }
    }
    Ok(PpcConstraint {
        kind: kind.ok_or_else(|| "empty asm constraint".to_string())?,
        class,
        pin: None,
        tie: None,
        inout,
        early,
        reg_alt,
        mem_alt,
    })
}

fn parse_constraint_ppc(constraint: &str) -> PpcConstraint {
    parse_constraint_ppc_checked(constraint).unwrap_or_else(|reason| panic!("glcc native backend: {reason}"))
}

/// Canonical preg a PPC64 clobber string names; `None` for
/// `memory`/`cc`/`lr`/`ctr`/`xer`/`crN` (no allocatable class — the
/// template may set CR/LR/CTR freely for its own branches). Stack
/// pointer, TOC, and frame-pointer clobbers panic.
fn parse_clobber_ppc(clobber: &str) -> Option<PReg> {
    let name = clobber.strip_prefix('%').unwrap_or(clobber);
    match name {
        "memory" | "cc" | "lr" | "ctr" | "xer" => None,
        _ if name.starts_with("cr") && name[2..].chars().all(|c| c.is_ascii_digit()) && name.len() > 2 => None,
        _ => match ppc_reg_by_name(name) {
            Some(preg) if preg.class == crate::machine::RegClass::Gpr && matches!(preg.hw, 1 | 2 | 31) => {
                panic!("glcc native backend: clobbering the {} is not supported", ppc_reg_name(preg))
            }
            other => other,
        },
    }
}

/// Registers the template mentions literally (`%%r3`, `%%f1`, `%%v2`),
/// scanned over a copy with `%`-escapes blanked, mirroring the x86-64
/// scan: `%N`/`%[name]`/`%l[...]` operand references are blanked too.
fn mentioned_regs_ppc(template: &str) -> Vec<PReg> {
    let instructions: String = template
        .lines()
        .map(|line| if line.trim_start().starts_with('.') { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n");
    let mut literal = String::with_capacity(instructions.len());
    let mut chars = instructions.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            literal.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
            }
            Some('[') => {
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                }
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    for c in chars.by_ref() {
                        if c == ']' {
                            break;
                        }
                    }
                } else {
                    while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                        chars.next();
                    }
                }
            }
            _ => {
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
                while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    chars.next();
                }
            }
        }
        literal.push(' ');
    }
    let mut found = Vec::new();
    for hw in 0..32u8 {
        for preg in [PReg::gpr(hw), PReg::vec(hw), PReg::vmx(hw)] {
            if mentions_token(&literal, &ppc_reg_name(preg)) && !found.contains(&preg) {
                found.push(preg);
            }
        }
    }
    found
}

/// Plan one asm block for the PowerPC64 native backend. Panics loudly
/// on shapes the backend cannot honor (stable messages; tests match
/// on them), mirroring the x86-64 planner.
pub fn plan_ppc64(block: &mir::AsmBlock, func: &mir::Function, module: &mir::Module) -> AsmPlan {
    use crate::machine::RegClass;
    let outputs = block.outputs as usize;
    let mut slots: Vec<AsmSlot> = Vec::with_capacity(block.operands.len());

    for (i, operand) in block.operands.iter().enumerate() {
        let constraint_text = if operand.constraint.starts_with('[') && operand.constraint.ends_with(']') {
            let name = &operand.constraint[1..operand.constraint.len() - 1];
            let target = block
                .operands
                .iter()
                .position(|op| op.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("glcc native backend: asm constraint names unknown operand [{name}]"));
            target.to_string()
        } else {
            operand.constraint.clone()
        };
        let constraint = parse_constraint_ppc(&constraint_text);
        let is_output = i < outputs;
        if is_output && constraint.tie.is_some() {
            panic!("glcc native backend: asm output cannot be a matching constraint");
        }
        if is_output && constraint.kind == Kind::Imm {
            panic!("glcc native backend: asm output cannot be an immediate");
        }
        if !is_output && let Some(tie) = constraint.tie {
            let target = tie as usize;
            if target >= outputs {
                panic!("glcc native backend: asm operand number out of range");
            }
            let target_slot = &slots[target];
            slots.push(AsmSlot {
                kind: target_slot.kind.clone(),
                width: target_slot.width,
                is_use: false,
                is_def: false,
                early: false,
                pin: target_slot.pin,
                class: target_slot.class,
                rides: Some(target),
                name: operand.name.clone(),
            });
            continue;
        }
        let size = ty_size(&operand.ty);
        let mut kind = constraint.kind;
        let mut imm = None;
        let mut sym_imm = None;
        match kind {
            Kind::Imm if is_int_const(func, operand.value) => {
                imm = Some(const_int(func, operand.value));
            }
            Kind::Imm if constraint.reg_alt => kind = Kind::Reg,
            Kind::Imm if constraint.mem_alt => kind = Kind::Mem,
            Kind::Imm => match sym_imm_of(module, func, operand.value) {
                Some((None, v)) => imm = Some(i64::try_from(v).unwrap_or_else(|_| panic!("glcc native backend: asm immediate operand does not fit in 64 bits"))),
                Some((Some(sym), addend)) => {
                    let addend = i64::try_from(addend).unwrap_or_else(|_| panic!("glcc native backend: asm symbol offset does not fit in 64 bits"));
                    sym_imm = Some(AsmSlotKind::SymImm { sym, addend });
                }
                None => panic!(
                    "glcc native backend: asm operand constraint requires an integer constant in {} (operand {i}, constraint {:?}, value {:?})
TEMPLATE:
{}",
                    func.name, operand.constraint, operand.value, block.template
                ),
            },
            _ => {}
        }
        if kind == Kind::Reg {
            if size > 16 {
                panic!("glcc native backend: asm register operand is wider than a register");
            }
            match constraint.class {
                RegClass::Gpr => {
                    if size > 8 || matches!(operand.ty, mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::Vector { .. } | mir::Ty::Float(_)) {
                        panic!("glcc native backend: asm register operand is wider than a register");
                    }
                }
                RegClass::Vec => {
                    if !matches!(operand.ty, mir::Ty::Float(mir::FloatKind::F32) | mir::Ty::Float(mir::FloatKind::F64)) {
                        panic!("glcc native backend: asm 'f' operand must have a 32-bit or 64-bit floating-point type");
                    }
                }
                RegClass::Vmx => {
                    if !matches!(operand.ty, mir::Ty::Vector { .. }) {
                        panic!("glcc native backend: asm 'v' operand must have a vector type");
                    }
                    if size != 16 {
                        panic!("glcc native backend: asm vector operand is not 128 bits wide");
                    }
                }
            }
        }
        let tied_by_input = is_output && block.operands.iter().skip(outputs).any(|op| op.tie == Some(i as u32));
        let (is_use, is_def) = match kind {
            Kind::Mem => (true, false),
            _ => (!is_output || constraint.inout || tied_by_input, is_output),
        };
        slots.push(AsmSlot {
            kind: match kind {
                Kind::Reg => AsmSlotKind::Reg,
                Kind::Mem => AsmSlotKind::Mem,
                Kind::Imm => sym_imm.unwrap_or_else(|| AsmSlotKind::Imm(imm.expect("immediate operand without a value"))),
            },
            width: width_of(size),
            class: if kind == Kind::Reg { constraint.class } else { crate::machine::RegClass::Gpr },
            is_use,
            is_def,
            early: is_output && constraint.early,
            pin: constraint.pin,
            rides: None,
            name: operand.name.clone(),
        });
    }

    let mut clobbers: Vec<PReg> = Vec::new();
    for clobber in &block.clobbers {
        if let Some(preg) = parse_clobber_ppc(clobber)
            && !clobbers.contains(&preg)
        {
            clobbers.push(preg);
        }
    }

    // Literally mentioned registers are clobbered even when
    // undeclared. r1 (stack pointer) is never allocatable, so its
    // mention needs no clobber (reading it is legitimate); r2 (TOC)
    // and r31 (frame pointer) are likewise excluded — but a template
    // that writes them corrupts the frame either way, which no
    // clobber list can make safe.
    let explicit_pins: Vec<PReg> = slots.iter().filter_map(|slot| slot.pin).collect();
    for preg in mentioned_regs_ppc(&block.template) {
        if preg.class == RegClass::Gpr && matches!(preg.hw, 1 | 2 | 31) {
            continue;
        }
        if !clobbers.contains(&preg) && !explicit_pins.contains(&preg) {
            clobbers.push(preg);
        }
    }

    for pin in &explicit_pins {
        if clobbers.contains(pin) {
            panic!("glcc native backend: asm constraint names the clobbered register {}", ppc_reg_name(*pin));
        }
    }

    if !block.labels.is_empty() {
        slots.push(AsmSlot {
            kind: AsmSlotKind::Sel,
            width: Width::W32,
            class: crate::machine::RegClass::Gpr,
            is_use: false,
            is_def: true,
            early: false,
            pin: None,
            rides: None,
            name: None,
        });
    }

    AsmPlan { slots, clobbers }
}

/// Render the template for PowerPC64: `%%`, `%N`, `%cN`/`%nN`/`%aN`
/// on immediates, `%[name]`, `%l[name]`, and `%=`. Register operands
/// render bare (`r3`/`f1`/`v2`); memory operands render `0(rN)`.
pub fn render_ppc64(template: &str, cx: &RenderCx) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
                out.push('%');
            }
            Some('=') => {
                chars.next();
                out.push_str(&cx.unique.to_string());
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let Some(index) = cx.labels.iter().position(|label| *label == name) else {
                        panic!("glcc native backend: asm template references unknown label [{name}]");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                } else {
                    let mut digits = String::new();
                    while let Some(c) = chars.peek() {
                        if c.is_ascii_digit() {
                            digits.push(*c);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    let Ok(number) = digits.parse::<usize>() else {
                        panic!(
                            "expected label number or '[' after %l in asm template
TEMPLATE:
{}",
                            template
                        );
                    };
                    let operands = cx.slots.len() - usize::from(matches!(cx.slots.last(), Some(AsmSlot { kind: AsmSlotKind::Sel, .. })));
                    let Some(index) = number.checked_sub(operands).filter(|index| *index < cx.labels.len()) else {
                        panic!("glcc native backend: asm template references unknown label %l{number}");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                }
            }
            Some('[') => {
                chars.next();
                let name = bracket_name(&mut chars);
                let index = named_slot(cx, &name);
                out.push_str(&expand_ppc64(cx, index, None));
            }
            _ => {
                let modifier = match chars.peek() {
                    Some(c) if c.is_ascii_alphabetic() => {
                        let c = *c;
                        chars.next();
                        Some(c)
                    }
                    _ => None,
                };
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let index = named_slot(cx, &name);
                    out.push_str(&expand_ppc64(cx, index, modifier));
                    continue;
                }
                let mut digits = String::new();
                while let Some(c) = chars.peek() {
                    if c.is_ascii_digit() {
                        digits.push(*c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let Ok(index) = digits.parse::<usize>() else {
                    panic!(
                        "bad `%` sequence in asm template: %{}{modifier:?}
TEMPLATE:
{}",
                        digits, template
                    );
                };
                if index >= cx.slots.len() {
                    panic!("glcc native backend: asm template references operand {index} which does not exist");
                }
                out.push_str(&expand_ppc64(cx, index, modifier));
            }
        }
    }
    out
}

fn expand_ppc64(cx: &RenderCx, index: usize, modifier: Option<char>) -> String {
    let slot = &cx.slots[index];
    match &slot.kind {
        AsmSlotKind::Imm(value) => match modifier {
            Some('n') => format!("{}", -value),
            Some('c' | 'a') | None => format!("{value}"),
            Some(other) => panic!("unsupported asm modifier %{other} on an immediate"),
        },
        AsmSlotKind::SymImm { sym, addend } => {
            let text = if *addend == 0 { sym.clone() } else { format!("{sym}{addend:+}") };
            match modifier {
                Some('a' | 'c' | 'p') | None => text,
                Some(other) => panic!("unsupported asm modifier %{other} on a symbol immediate"),
            }
        }
        AsmSlotKind::Mem => {
            let preg = (cx.preg_of)(index);
            if preg.class != crate::machine::RegClass::Gpr {
                panic!("glcc native backend: asm memory operand address is not in a general-purpose register");
            }
            match modifier {
                None => format!("0({})", ppc_reg_name(preg)),
                Some(other) => panic!("unsupported asm modifier %{other} on a memory operand"),
            }
        }
        AsmSlotKind::Reg => match modifier {
            None => ppc_reg_name((cx.preg_of)(index)),
            Some(other) => panic!("unsupported asm modifier %{other} on a register operand"),
        },
        AsmSlotKind::Sel => panic!("glcc native backend: the asm goto selector is not a numbered operand"),
    }
}

/// Assemble PowerPC64 text into `.text` bytes plus fragment relocs
/// and side sections (the caller resolves relocation names).
pub fn assemble_ppc64(text: &str, arch: GArch) -> Result<FragmentAssembly, String> {
    assemble_fragment(text, arch)
}

/// The complete assembled blob for one PPC64 block: rendered template
/// plus, for `asm goto`, the per-label selector stubs (defined
/// before the template, so execution falls into no stub) and the
/// fallthrough clear.
pub fn blob_ppc64(
    template: &str,
    slots: &[AsmSlot],
    labels: &[String],
    is_basic: bool,
    is_goto: bool,
    unique: u32,
    preg_of: &dyn Fn(usize) -> PReg,
    arch: GArch,
) -> Result<FragmentAssembly, String> {
    let cx = RenderCx { slots, preg_of, labels, unique };
    let selector = if is_goto {
        let slot = slots
            .iter()
            .position(|slot| matches!(slot.kind, AsmSlotKind::Sel))
            .expect("goto block without a selector slot");
        Some(ppc_reg_name((cx.preg_of)(slot)))
    } else {
        None
    };
    let mut text = String::new();
    if let Some(sel) = &selector {
        text.push_str(&format!("\tb .Lasm{unique}_entry\n"));
        for i in 0..labels.len() {
            text.push_str(&format!(".Lasm{unique}_{i}:\n\tli {sel}, {}\n\tb .Lasm{unique}_merge\n", i + 1));
        }
        text.push_str(&format!(".Lasm{unique}_entry:\n"));
    }
    if is_basic {
        text.push_str(template);
    } else {
        text.push_str(&render_ppc64(template, &cx));
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if let Some(sel) = &selector {
        text.push_str(&format!("\tli {sel}, 0\n.Lasm{unique}_merge:\n"));
    }
    if let Some(path) = std::env::var_os("GLCC_ASM_TEXT_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "--- asm {unique} ---\n{text}");
        }
    }
    assemble_ppc64(&text, arch)
}

// ---------------------------------------------------------------------------
// AArch64
// ---------------------------------------------------------------------------
//
// Parallel to the PowerPC64 planner: GPR operands only (the frontend
// already rejects the FP/SIMD constraint letters on this target).
// Register operands render as `xN`/`wN` — bare `%N` follows the
// operand width, `%xN`/`%wN` force it — memory operands render
// `[xN]` (GCC's `Q`/`m` expansion; templates that want a bare address
// register take an `"r"` operand and write the brackets themselves),
// and immediates render bare (templates write the `#`).

/// AArch64 register name for a preg: `xN` when `wide`, else `wN`;
/// encoding 31 is the stack pointer (`sp`/`wsp`).
fn a64_reg_name(preg: PReg, wide: bool) -> String {
    if preg.class != crate::machine::RegClass::Gpr {
        panic!("glcc native backend: asm register operand is not a general-purpose register");
    }
    match preg.hw {
        31 if wide => "sp".to_string(),
        31 => "wsp".to_string(),
        hw if wide => format!("x{hw}"),
        hw => format!("w{hw}"),
    }
}

/// Parse an AArch64 GPR spelling (`x5`, `w5`, `sp`, `wsp`, `fp`, `lr`)
/// to its preg. `xzr`/`wzr` (also encoding 31) do not parse: naming
/// the zero register in a clobber or pin is meaningless here.
fn a64_reg_by_name(name: &str) -> Option<PReg> {
    match name {
        "sp" | "wsp" => return Some(PReg::gpr(31)),
        "fp" => return Some(PReg::gpr(29)),
        "lr" => return Some(PReg::gpr(30)),
        _ => {}
    }
    let (prefix, digits) = name.split_at(1.min(name.len()));
    let n: u8 = digits.parse().ok()?;
    match prefix {
        "x" | "w" if n <= 30 && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) => Some(PReg::gpr(n)),
        _ => None,
    }
}

/// Parse a vector-register spelling (`v5`, `s5`, `d5`, `q5`) in a
/// clobber list to its preg.
fn a64_vec_by_name(name: &str) -> Option<PReg> {
    let (prefix, digits) = name.split_at(1.min(name.len()));
    if !matches!(prefix, "v" | "s" | "d" | "q") || digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: u8 = digits.parse().ok()?;
    (n <= 31).then(|| PReg::vec(n))
}

/// Whether the register allocator may assign this preg (mirrors the
/// aarch64 REGINFO allocatable set: x8 and x16-x18 are scratch or
/// platform registers, x29/x30 frame/link, x31 the stack pointer).
fn a64_allocatable(preg: PReg) -> bool {
    match preg.class {
        crate::machine::RegClass::Gpr => !(8..=18).contains(&preg.hw) && preg.hw != 29 && preg.hw != 30 && preg.hw != 31,
        crate::machine::RegClass::Vec => preg.hw != 17,
        crate::machine::RegClass::Vmx => false,
    }
}

struct A64Constraint {
    kind: Kind,
    pin: Option<PReg>,
    tie: Option<u32>,
    inout: bool,
    early: bool,
    reg_alt: bool,
    mem_alt: bool,
    /// `K` (32-bit) / `L` (64-bit) logical-immediate alternative.
    logical_imm: Option<bool>,
    /// `I` (+) / `J` (-) add/sub imm12 alternative.
    imm12_sign: Option<i8>,
}

fn parse_constraint_a64_checked(constraint: &str) -> Result<A64Constraint, String> {
    let mut rest = constraint;
    let mut inout = false;
    let mut early = false;
    loop {
        if let Some(r) = rest.strip_prefix('=') {
            rest = r;
        } else if let Some(r) = rest.strip_prefix('+') {
            inout = true;
            rest = r;
        } else if let Some(r) = rest.strip_prefix('&') {
            early = true;
            rest = r;
        } else {
            break;
        }
    }
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        return Ok(A64Constraint {
            kind: Kind::Reg,
            pin: None,
            tie: rest.parse().ok(),
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
            logical_imm: None,
            imm12_sign: None,
        });
    }
    // A register-variable pin rewritten by lowering (`x5`, `w5`).
    if let Some(preg) = a64_reg_by_name(rest).filter(|preg| preg.hw != 31) {
        return Ok(A64Constraint {
            kind: Kind::Reg,
            pin: Some(preg),
            tie: None,
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
            logical_imm: None,
            imm12_sign: None,
        });
    }
    // Tokenize like the frontend: an AArch64 `U`-prefixed form takes
    // its lowercase suffix with it (`Ump`, `Uci`, ...).
    let mut kind: Option<Kind> = None;
    let mut reg_alt = false;
    let mut mem_alt = false;
    let mut logical_imm: Option<bool> = None;
    let mut imm12_sign: Option<i8> = None;
    let mut rest = rest;
    while !rest.is_empty() {
        let tok_len = if rest.starts_with('U') {
            1 + rest[1..]
                .find(|c: char| !c.is_ascii_lowercase())
                .unwrap_or(rest.len() - 1)
        } else {
            rest.chars().next().unwrap().len_utf8()
        };
        let (letter, tail) = rest.split_at(tok_len);
        rest = tail;
        let k = match letter {
            "r" | "q" | "g" | "X" => {
                reg_alt = true;
                Some(Kind::Reg)
            }
            // `p` (a pointer held in a register, printed via `%a`)
            // rides the same slot shape as a memory operand.
            "Q" | "m" | "o" | "p" => {
                mem_alt = true;
                Some(Kind::Mem)
            }
            "Uci" | "Ucj" => {
                reg_alt = true;
                Some(Kind::Reg)
            }
            _ if letter.starts_with('U') => {
                mem_alt = true;
                Some(Kind::Mem)
            }
            "K" => {
                logical_imm = Some(false);
                Some(Kind::Imm)
            }
            "L" => {
                logical_imm = Some(true);
                Some(Kind::Imm)
            }
            "I" => {
                imm12_sign = Some(1);
                Some(Kind::Imm)
            }
            "J" => {
                imm12_sign = Some(-1);
                Some(Kind::Imm)
            }
            "i" | "n" | "s" | "M" | "N" | "Z" => Some(Kind::Imm),
            "w" | "x" | "y" | "z" => {
                return Err("asm constraint selects a floating-point or SIMD register, which is not supported by the native backend yet".to_string());
            }
            "k" => return Err("asm constraint 'k' selects the stack pointer, which is not supported by the native backend".to_string()),
            "S" => return Err("asm constraint 'S' selects a symbolic address, which is not supported by the native backend".to_string()),
            "f" | "t" | "u" => return Err(format!("asm constraint '{letter}' selects a floating-point register, which is not supported by the native backend")),
            other => return Err(format!("unsupported asm constraint '{other}'")),
        };
        // Register beats memory, memory beats immediates.
        if (k == Some(Kind::Reg) && kind != Some(Kind::Imm)) || (k.is_some() && kind.is_none()) {
            kind = k;
        }
    }
    Ok(A64Constraint {
        kind: kind.ok_or_else(|| "empty asm constraint".to_string())?,
        pin: None,
        tie: None,
        inout,
        early,
        reg_alt,
        mem_alt,
        logical_imm,
        imm12_sign,
    })
}

fn parse_constraint_a64(constraint: &str) -> A64Constraint {
    parse_constraint_a64_checked(constraint).unwrap_or_else(|reason| panic!("glcc native backend: {reason}"))
}

/// Canonical preg an AArch64 clobber string names; `None` for
/// `memory`/`cc`, for the zero register, and for registers the
/// allocator never assigns (x8, x16-x18, x29, x30: a template that
/// writes them corrupts state the frame layout restores or never
/// holds live across the block — `x30` is the return address the
/// epilogue reloads). Stack-pointer clobbers panic.
fn parse_clobber_a64(clobber: &str) -> Option<PReg> {
    let name = clobber.strip_prefix('%').unwrap_or(clobber);
    match name {
        "memory" | "cc" | "zr" | "xzr" | "wzr" => None,
        "sp" | "wsp" => panic!("glcc native backend: clobbering the stack pointer is not supported"),
        _ => a64_reg_by_name(name)
            .filter(|preg| a64_allocatable(*preg))
            .or_else(|| a64_vec_by_name(name).filter(|preg| a64_allocatable(*preg))),
    }
}

/// Registers the template mentions literally (`%%x9`, `%%w9`, `%%v3`),
/// scanned over a copy with `%`-escapes blanked, mirroring the
/// PowerPC64 scan. `sp`, `x29`, `x30`, and the other non-allocatable
/// registers are excluded: reading them is legitimate and the
/// allocator never places a live value there.
fn mentioned_regs_a64(template: &str) -> Vec<PReg> {
    let instructions: String = template
        .lines()
        .map(|line| if line.trim_start().starts_with('.') { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n");
    let mut literal = String::with_capacity(instructions.len());
    let mut chars = instructions.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            literal.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
            }
            Some('[') => {
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                }
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    for c in chars.by_ref() {
                        if c == ']' {
                            break;
                        }
                    }
                } else {
                    while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                        chars.next();
                    }
                }
            }
            _ => {
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
                while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    chars.next();
                }
            }
        }
        literal.push(' ');
    }
    let mut found = Vec::new();
    for hw in 0..31u8 {
        for name in [format!("x{hw}"), format!("w{hw}")] {
            let preg = PReg::gpr(hw);
            if a64_allocatable(preg) && mentions_token(&literal, &name) && !found.contains(&preg) {
                found.push(preg);
            }
        }
    }
    for hw in 0..32u8 {
        let preg = PReg::vec(hw);
        if a64_allocatable(preg) && mentions_token(&literal, &format!("v{hw}")) && !found.contains(&preg) {
            found.push(preg);
        }
    }
    found
}

/// Plan one asm block for the AArch64 native backend. Panics loudly
/// on shapes the backend cannot honor (stable messages; tests match
/// on them), mirroring the PowerPC64 planner.
pub fn plan_aarch64(block: &mir::AsmBlock, func: &mir::Function, module: &mir::Module) -> AsmPlan {
    let outputs = block.outputs as usize;
    let mut slots: Vec<AsmSlot> = Vec::with_capacity(block.operands.len());

    for (i, operand) in block.operands.iter().enumerate() {
        let constraint_text = if operand.constraint.starts_with('[') && operand.constraint.ends_with(']') {
            let name = &operand.constraint[1..operand.constraint.len() - 1];
            let target = block
                .operands
                .iter()
                .position(|op| op.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("glcc native backend: asm constraint names unknown operand [{name}]"));
            target.to_string()
        } else {
            operand.constraint.clone()
        };
        let constraint = parse_constraint_a64(&constraint_text);
        let is_output = i < outputs;
        if is_output && constraint.tie.is_some() {
            panic!("glcc native backend: asm output cannot be a matching constraint");
        }
        if is_output && constraint.kind == Kind::Imm {
            panic!("glcc native backend: asm output cannot be an immediate");
        }
        if !is_output && let Some(tie) = constraint.tie {
            let target = tie as usize;
            if target >= outputs {
                panic!("glcc native backend: asm operand number out of range");
            }
            let target_slot = &slots[target];
            slots.push(AsmSlot {
                kind: target_slot.kind.clone(),
                width: target_slot.width,
                is_use: false,
                is_def: false,
                early: false,
                pin: target_slot.pin,
                class: target_slot.class,
                rides: Some(target),
                name: operand.name.clone(),
            });
            continue;
        }
        let size = ty_size(&operand.ty);
        let mut kind = constraint.kind;
        let mut imm = None;
        let mut sym_imm = None;
        match kind {
            Kind::Imm if is_int_const(func, operand.value) => {
                let value = const_int(func, operand.value);
                // `K`/`L` alternatives only carry constants that are
                // valid logical immediates at the operand width;
                // anything else (e.g. 0) takes the register
                // alternative, as GCC's constraint matching does.
                let logical_ok = match constraint.logical_imm {
                    Some(wide64) => glasm::aarch64::encode_logical_imm(value as u64, wide64).is_some(),
                    None => match constraint.imm12_sign {
                        // `I`: imm12 (optionally shifted by 12);
                        // `J`: the negative mirror.
                        Some(1) => (0..=0xfff).contains(&value) || (value % 4096 == 0 && (0..=0xfff).contains(&(value / 4096))),
                        Some(-1) => match value.checked_neg() {
                            Some(m) => (0..=0xfff).contains(&m) || (m % 4096 == 0 && (0..=0xfff).contains(&(m / 4096))),
                            None => false,
                        },
                        _ => true,
                    },
                };
                if logical_ok || !constraint.reg_alt {
                    imm = Some(value);
                } else {
                    kind = Kind::Reg;
                }
            }
            Kind::Imm if constraint.reg_alt => kind = Kind::Reg,
            Kind::Imm if constraint.mem_alt => kind = Kind::Mem,
            Kind::Imm => match sym_imm_of(module, func, operand.value) {
                Some((None, v)) => imm = Some(i64::try_from(v).unwrap_or_else(|_| panic!("glcc native backend: asm immediate operand does not fit in 64 bits"))),
                Some((Some(sym), addend)) => {
                    let addend = i64::try_from(addend).unwrap_or_else(|_| panic!("glcc native backend: asm symbol offset does not fit in 64 bits"));
                    sym_imm = Some(AsmSlotKind::SymImm { sym, addend });
                }
                None => panic!(
                    "glcc native backend: asm operand constraint requires an integer constant in {} (operand {i}, constraint {:?}, value {:?})
TEMPLATE:
{}",
                    func.name, operand.constraint, operand.value, block.template
                ),
            },
            _ => {}
        }
        if kind == Kind::Reg {
            if size > 8 || matches!(operand.ty, mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::Vector { .. } | mir::Ty::Float(_)) {
                panic!("glcc native backend: asm register operand is wider than a register");
            }
        }
        let tied_by_input = is_output && block.operands.iter().skip(outputs).any(|op| op.tie == Some(i as u32));
        let (is_use, is_def) = match kind {
            Kind::Mem => (true, false),
            _ => (!is_output || constraint.inout || tied_by_input, is_output),
        };
        let (slot_kind, is_use, is_def) = if is_sp_placeholder_operand(module, func, operand.value) {
            (AsmSlotKind::Imm(0), false, false)
        } else {
            (
                match kind {
                    Kind::Reg => AsmSlotKind::Reg,
                    Kind::Mem => AsmSlotKind::Mem,
                    Kind::Imm => sym_imm.unwrap_or_else(|| AsmSlotKind::Imm(imm.expect("immediate operand without a value"))),
                },
                is_use,
                is_def,
            )
        };
        slots.push(AsmSlot {
            kind: slot_kind,
            width: width_of(size),
            class: crate::machine::RegClass::Gpr,
            is_use,
            is_def,
            early: is_output && constraint.early,
            pin: constraint.pin,
            rides: None,
            name: operand.name.clone(),
        });
    }

    let mut clobbers: Vec<PReg> = Vec::new();
    for clobber in &block.clobbers {
        if let Some(preg) = parse_clobber_a64(clobber)
            && !clobbers.contains(&preg)
        {
            clobbers.push(preg);
        }
    }

    // Literally mentioned registers are clobbered even when
    // undeclared (non-allocatable registers are excluded inside
    // `mentioned_regs_a64`).
    let explicit_pins: Vec<PReg> = slots.iter().filter_map(|slot| slot.pin).collect();
    for preg in mentioned_regs_a64(&block.template) {
        if !clobbers.contains(&preg) && !explicit_pins.contains(&preg) {
            clobbers.push(preg);
        }
    }

    for pin in &explicit_pins {
        if clobbers.contains(pin) {
            panic!("glcc native backend: asm constraint names the clobbered register {}", a64_reg_name(*pin, true));
        }
    }

    if !block.labels.is_empty() {
        slots.push(AsmSlot {
            kind: AsmSlotKind::Sel,
            width: Width::W32,
            class: crate::machine::RegClass::Gpr,
            is_use: false,
            is_def: true,
            early: false,
            pin: None,
            rides: None,
            name: None,
        });
    }

    AsmPlan { slots, clobbers }
}

/// Render the template for AArch64: `%%`, `%N`, `%wN`/`%xN` on
/// registers, `%cN`/`%nN`/`%aN` on immediates, `%[name]`, `%l[name]`,
/// and `%=`. Memory operands render `[xN]`.
pub fn render_aarch64(template: &str, cx: &RenderCx) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
                out.push('%');
            }
            Some('=') => {
                chars.next();
                out.push_str(&cx.unique.to_string());
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let Some(index) = cx.labels.iter().position(|label| *label == name) else {
                        panic!("glcc native backend: asm template references unknown label [{name}]");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                } else {
                    let mut digits = String::new();
                    while let Some(c) = chars.peek() {
                        if c.is_ascii_digit() {
                            digits.push(*c);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    let Ok(number) = digits.parse::<usize>() else {
                        panic!(
                            "expected label number or '[' after %l in asm template
TEMPLATE:
{}",
                            template
                        );
                    };
                    let operands = cx.slots.len() - usize::from(matches!(cx.slots.last(), Some(AsmSlot { kind: AsmSlotKind::Sel, .. })));
                    let Some(index) = number.checked_sub(operands).filter(|index| *index < cx.labels.len()) else {
                        panic!("glcc native backend: asm template references unknown label %l{number}");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                }
            }
            Some('[') => {
                chars.next();
                let name = bracket_name(&mut chars);
                let index = named_slot(cx, &name);
                out.push_str(&expand_aarch64(cx, index, None));
            }
            _ => {
                let modifier = match chars.peek() {
                    Some(c) if c.is_ascii_alphabetic() => {
                        let c = *c;
                        chars.next();
                        Some(c)
                    }
                    _ => None,
                };
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let index = named_slot(cx, &name);
                    out.push_str(&expand_aarch64(cx, index, modifier));
                    continue;
                }
                let mut digits = String::new();
                while let Some(c) = chars.peek() {
                    if c.is_ascii_digit() {
                        digits.push(*c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let Ok(index) = digits.parse::<usize>() else {
                    panic!(
                        "bad `%` sequence in asm template: %{}{modifier:?}
TEMPLATE:
{}",
                        digits, template
                    );
                };
                if index >= cx.slots.len() {
                    panic!("glcc native backend: asm template references operand {index} which does not exist");
                }
                out.push_str(&expand_aarch64(cx, index, modifier));
            }
        }
    }
    out
}

fn expand_aarch64(cx: &RenderCx, index: usize, modifier: Option<char>) -> String {
    let slot = &cx.slots[index];
    match &slot.kind {
        AsmSlotKind::Imm(value) => match modifier {
            Some('n') => format!("{}", -value),
            // `%w`/`%x` on an immediate operand print the bare
            // constant (the width choice is meaningless there).
            Some('c' | 'a' | 'w' | 'x') | None => format!("{value}"),
            Some(other) => panic!("unsupported asm modifier %{other} on an immediate"),
        },
        AsmSlotKind::SymImm { sym, addend } => {
            let text = if *addend == 0 { sym.clone() } else { format!("{sym}{addend:+}") };
            match modifier {
                Some('a' | 'c' | 'p' | 'w' | 'x') | None => text,
                Some(other) => panic!("unsupported asm modifier %{other} on a symbol immediate"),
            }
        }
        AsmSlotKind::Mem => {
            let preg = (cx.preg_of)(index);
            match modifier {
                // `%a` (the `p` constraint's address printing) is the
                // same bracketed register form.
                None | Some('x' | 'a') => format!("[{}]", a64_reg_name(preg, true)),
                Some(other) => panic!("unsupported asm modifier %{other} on a memory operand"),
            }
        }
        AsmSlotKind::Reg => {
            let preg = (cx.preg_of)(index);
            match modifier {
                None => a64_reg_name(preg, matches!(slot.width, Width::W64 | Width::W128)),
                Some('x') => a64_reg_name(preg, true),
                Some('w') => a64_reg_name(preg, false),
                Some(other) => panic!("unsupported asm modifier %{other} on a register operand"),
            }
        }
        AsmSlotKind::Sel => panic!("glcc native backend: the asm goto selector is not a numbered operand"),
    }
}

/// Assemble AArch64 text into `.text` bytes plus fragment relocs and
/// side sections (the caller resolves relocation names).
pub fn assemble_aarch64(text: &str) -> Result<FragmentAssembly, String> {
    assemble_fragment(text, GArch::Aarch64)
}

/// The complete assembled blob for one AArch64 block: rendered
/// template plus, for `asm goto`, the per-label selector stubs
/// (defined before the template, so execution falls into no stub)
/// and the fallthrough clear.
pub fn blob_aarch64(
    template: &str,
    slots: &[AsmSlot],
    labels: &[String],
    is_basic: bool,
    is_goto: bool,
    unique: u32,
    preg_of: &dyn Fn(usize) -> PReg,
) -> Result<FragmentAssembly, String> {
    let cx = RenderCx { slots, preg_of, labels, unique };
    let selector = if is_goto {
        let slot = slots
            .iter()
            .position(|slot| matches!(slot.kind, AsmSlotKind::Sel))
            .expect("goto block without a selector slot");
        Some(a64_reg_name((cx.preg_of)(slot), false))
    } else {
        None
    };
    let mut text = String::new();
    if let Some(sel) = &selector {
        text.push_str(&format!("\tb .Lasm{unique}_entry\n"));
        for i in 0..labels.len() {
            text.push_str(&format!(".Lasm{unique}_{i}:\n\tmov {sel}, #{}\n\tb .Lasm{unique}_merge\n", i + 1));
        }
        text.push_str(&format!(".Lasm{unique}_entry:\n"));
    }
    if is_basic {
        text.push_str(template);
    } else {
        text.push_str(&render_aarch64(template, &cx));
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if let Some(sel) = &selector {
        text.push_str(&format!("\tmov {sel}, #0\n.Lasm{unique}_merge:\n"));
    }
    if let Some(path) = std::env::var_os("GLCC_ASM_TEXT_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "--- asm {unique} ---\n{text}");
        }
    }
    assemble_aarch64(&text)
}

// ---------------------------------------------------------------------------
// RISC-V inline asm
// ---------------------------------------------------------------------------

/// RISC-V GPR name for a preg (psABI spelling; glasm's parser accepts
/// both ABI names and x-numbers).
fn rv64_reg_name(preg: PReg) -> String {
    const NAMES: [&str; 32] = [
        "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4",
        "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
    ];
    match preg.class {
        crate::machine::RegClass::Gpr => NAMES[preg.hw as usize].to_string(),
        crate::machine::RegClass::Vec => format!("f{}", preg.hw),
        _ => panic!("glcc native backend: asm register operand is not a general-purpose register"),
    }
}

fn rv64_freg_by_name(name: &str) -> Option<PReg> {
    // fa0-fa7 = f10-f17, ft0-ft11 = f0-f7/f28-f31, fs0-fs11 = f8/f9/f18-f27.
    let digits = |s: &str| -> Option<u8> {
        if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        s.parse().ok()
    };
    if let Some(rest) = name.strip_prefix("fa") {
        return digits(rest).filter(|n| *n < 8).map(|n| PReg::vec(10 + n));
    }
    if let Some(rest) = name.strip_prefix("ft") {
        return digits(rest).and_then(|n| match n {
            0..=7 => Some(PReg::vec(n)),
            8..=11 => Some(PReg::vec(20 + n)),
            _ => None,
        });
    }
    if let Some(rest) = name.strip_prefix("fs") {
        return digits(rest).and_then(|n| match n {
            0 | 1 => Some(PReg::vec(8 + n)),
            2..=11 => Some(PReg::vec(16 + n)),
            _ => None,
        });
    }
    if let Some(rest) = name.strip_prefix('f') {
        return digits(rest).filter(|n| *n < 32).map(PReg::vec);
    }
    None
}

fn rv64_reg_by_name(name: &str) -> Option<PReg> {
    glasm::riscv::gpr(name).map(PReg::gpr).or_else(|| rv64_freg_by_name(name))
}

fn rv64_allocatable(preg: PReg) -> bool {
    crate::riscv64::tables::REGINFO.info(preg).allocatable
}

struct RvConstraint {
    kind: Kind,
    pin: Option<PReg>,
    tie: Option<u32>,
    inout: bool,
    early: bool,
    reg_alt: bool,
    mem_alt: bool,
    /// Immediate class: 1=`I` (imm12), 2=`J` (zero), 3=`K` (0..31),
    /// 4=`L` (lui-style multiple of 4096); `None` is a plain `i`.
    imm_tag: Option<i8>,
    /// An immediate letter precedes `r`: GCC prefers the register
    /// alternative otherwise (`rK` renders a register even for
    /// constants that would fit `K`).
    imm_first: bool,
}

fn parse_constraint_rv_checked(constraint: &str) -> Result<RvConstraint, String> {
    let mut rest = constraint;
    let mut inout = false;
    let mut early = false;
    loop {
        if let Some(r) = rest.strip_prefix('=') {
            rest = r;
        } else if let Some(r) = rest.strip_prefix('+') {
            inout = true;
            rest = r;
        } else if let Some(r) = rest.strip_prefix('&') {
            early = true;
            rest = r;
        } else {
            break;
        }
    }
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        return Ok(RvConstraint {
            kind: Kind::Reg,
            pin: None,
            tie: rest.parse().ok(),
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
            imm_tag: None,
            imm_first: false,
        });
    }
    if let Some(preg) = rv64_reg_by_name(rest).filter(|preg| preg.class == crate::machine::RegClass::Gpr && preg.hw != 0 && preg.hw != 2) {
        return Ok(RvConstraint {
            kind: Kind::Reg,
            pin: Some(preg),
            tie: None,
            inout,
            early,
            reg_alt: true,
            mem_alt: false,
            imm_tag: None,
            imm_first: false,
        });
    }
    let mut kind: Option<Kind> = None;
    let mut reg_alt = false;
    let mut mem_alt = false;
    let mut imm_tag: Option<i8> = None;
    let mut first_reg: Option<usize> = None;
    let mut first_imm: Option<usize> = None;
    for (pos, letter) in rest.chars().enumerate() {
        match letter {
            'r' => {
                if first_reg.is_none() {
                    first_reg = Some(pos);
                }
                reg_alt = true;
                kind = Some(Kind::Reg);
            }
            'm' | 'A' | 'o' => {
                mem_alt = true;
                kind = Some(Kind::Mem);
            }
            'I' => {
                if first_imm.is_none() {
                    first_imm = Some(pos);
                }
                imm_tag = Some(1);
                kind = Some(Kind::Imm);
            }
            'J' => {
                if first_imm.is_none() {
                    first_imm = Some(pos);
                }
                imm_tag = Some(2);
                kind = Some(Kind::Imm);
            }
            'K' => {
                if first_imm.is_none() {
                    first_imm = Some(pos);
                }
                imm_tag = Some(3);
                kind = Some(Kind::Imm);
            }
            'L' => {
                if first_imm.is_none() {
                    first_imm = Some(pos);
                }
                imm_tag = Some(4);
                kind = Some(Kind::Imm);
            }
            'i' => {
                if first_imm.is_none() {
                    first_imm = Some(pos);
                }
                kind = Some(Kind::Imm);
            }
            'f' | 'D' | 'v' => {
                return Err(format!("floating-point/vector asm constraints are not supported on riscv64 ({letter})"));
            }
            other => return Err(format!("unknown riscv64 asm constraint letter `{other}`")),
        }
    }
    let Some(kind) = kind else {
        return Err("empty riscv64 asm constraint".into());
    };
    let imm_first = matches!((first_imm, first_reg), (Some(i), Some(r)) if i < r) || (first_imm.is_some() && first_reg.is_none());
    Ok(RvConstraint {
        kind,
        pin: None,
        tie: None,
        inout,
        early,
        reg_alt,
        mem_alt,
        imm_tag,
        imm_first,
    })
}

fn parse_constraint_rv(constraint: &str) -> RvConstraint {
    parse_constraint_rv_checked(constraint).unwrap_or_else(|reason| panic!("glcc native backend: {reason} in constraint {constraint:?}"))
}

fn rv64_imm_ok(tag: Option<i8>, value: i64) -> bool {
    match tag {
        Some(1) => (-2048..=2047).contains(&value),
        Some(2) => value == 0,
        Some(3) => (0..=31).contains(&value),
        Some(4) => value % 4096 == 0 && (-0x8000_0000..=0x7fff_ffff).contains(&value),
        _ => true,
    }
}

fn parse_clobber_rv(clobber: &str) -> Option<PReg> {
    let name = clobber.strip_prefix('%').unwrap_or(clobber);
    match name {
        "memory" | "cc" => None,
        "sp" => panic!("glcc native backend: clobbering the stack pointer is not supported"),
        _ => rv64_reg_by_name(name).filter(|preg| rv64_allocatable(*preg)),
    }
}

fn mentioned_regs_rv(template: &str) -> Vec<PReg> {
    let instructions: String = template
        .lines()
        .map(|line| if line.trim_start().starts_with('.') { "" } else { line })
        .collect::<Vec<_>>()
        .join("\n");
    let mut literal = String::with_capacity(instructions.len());
    let mut chars = instructions.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            literal.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
            }
            Some('[') => {
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                }
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    for c in chars.by_ref() {
                        if c == ']' {
                            break;
                        }
                    }
                } else {
                    while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                        chars.next();
                    }
                }
            }
            _ => {
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
                while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    chars.next();
                }
            }
        }
        literal.push(' ');
    }
    let mut found = Vec::new();
    for hw in 0..32u8 {
        let preg = PReg::gpr(hw);
        if rv64_allocatable(preg) && (mentions_token(&literal, &format!("x{hw}")) || mentions_token(&literal, rv64_reg_name(preg).as_str())) && !found.contains(&preg) {
            found.push(preg);
        }
    }
    for hw in 0..32u8 {
        let preg = PReg::vec(hw);
        if rv64_allocatable(preg) && mentions_token(&literal, &format!("f{hw}")) && !found.contains(&preg) {
            found.push(preg);
        }
    }
    found
}

/// Plan one asm block for the RISC-V native backend. Panics loudly
/// on shapes the backend cannot honor, mirroring the AArch64 planner.
pub fn plan_riscv64(block: &mir::AsmBlock, func: &mir::Function, module: &mir::Module) -> AsmPlan {
    let outputs = block.outputs as usize;
    let mut slots: Vec<AsmSlot> = Vec::with_capacity(block.operands.len());

    for (i, operand) in block.operands.iter().enumerate() {
        let constraint_text = if operand.constraint.starts_with('[') && operand.constraint.ends_with(']') {
            let name = &operand.constraint[1..operand.constraint.len() - 1];
            let target = block
                .operands
                .iter()
                .position(|op| op.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("glcc native backend: asm constraint names unknown operand [{name}]"));
            target.to_string()
        } else {
            operand.constraint.clone()
        };
        let constraint = parse_constraint_rv(&constraint_text);
        let is_output = i < outputs;
        if is_output && constraint.tie.is_some() {
            panic!("glcc native backend: asm output cannot be a matching constraint");
        }
        if is_output && constraint.kind == Kind::Imm {
            panic!("glcc native backend: asm output cannot be an immediate");
        }
        if !is_output && let Some(tie) = constraint.tie {
            let target = tie as usize;
            if target >= outputs {
                panic!("glcc native backend: asm operand number out of range");
            }
            let target_slot = &slots[target];
            slots.push(AsmSlot {
                kind: target_slot.kind.clone(),
                width: target_slot.width,
                is_use: false,
                is_def: false,
                early: false,
                pin: target_slot.pin,
                class: target_slot.class,
                rides: Some(target),
                name: operand.name.clone(),
            });
            continue;
        }
        let size = ty_size(&operand.ty);
        let mut kind = constraint.kind;
        let mut imm = None;
        let mut sym_imm = None;
        match kind {
            Kind::Imm if is_int_const(func, operand.value) => {
                let value = const_int(func, operand.value);
                if (rv64_imm_ok(constraint.imm_tag, value) && constraint.imm_first) || !constraint.reg_alt {
                    imm = Some(value);
                } else {
                    kind = Kind::Reg;
                }
            }
            Kind::Imm if constraint.reg_alt => kind = Kind::Reg,
            Kind::Imm if constraint.mem_alt => kind = Kind::Mem,
            Kind::Imm => match sym_imm_of(module, func, operand.value) {
                Some((None, v)) => imm = Some(i64::try_from(v).unwrap_or_else(|_| panic!("glcc native backend: asm immediate operand does not fit in 64 bits"))),
                Some((Some(sym), addend)) => {
                    let addend = i64::try_from(addend).unwrap_or_else(|_| panic!("glcc native backend: asm symbol offset does not fit in 64 bits"));
                    sym_imm = Some(AsmSlotKind::SymImm { sym, addend });
                }
                None => panic!(
                    "glcc native backend: asm operand constraint requires an integer constant in {} (operand {i}, constraint {:?}, value {:?})
TEMPLATE:
{}",
                    func.name, operand.constraint, operand.value, block.template
                ),
            },
            _ => {}
        }
        if kind == Kind::Reg {
            if size > 8 || matches!(operand.ty, mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::Vector { .. } | mir::Ty::Float(_)) {
                panic!("glcc native backend: asm register operand is wider than a register");
            }
        }
        let tied_by_input = is_output && block.operands.iter().skip(outputs).any(|op| op.tie == Some(i as u32));
        let (is_use, is_def) = match kind {
            Kind::Mem => (true, false),
            _ => (!is_output || constraint.inout || tied_by_input, is_output),
        };
        let (slot_kind, is_use, is_def) = if is_sp_placeholder_operand(module, func, operand.value) {
            (AsmSlotKind::Imm(0), false, false)
        } else {
            (
                match kind {
                    Kind::Reg => AsmSlotKind::Reg,
                    Kind::Mem => AsmSlotKind::Mem,
                    Kind::Imm => sym_imm.unwrap_or_else(|| AsmSlotKind::Imm(imm.expect("immediate operand without a value"))),
                },
                is_use,
                is_def,
            )
        };
        slots.push(AsmSlot {
            kind: slot_kind,
            width: width_of(size),
            class: crate::machine::RegClass::Gpr,
            is_use,
            is_def,
            early: is_output && constraint.early,
            pin: constraint.pin,
            rides: None,
            name: operand.name.clone(),
        });
    }

    let mut clobbers: Vec<PReg> = Vec::new();
    for clobber in &block.clobbers {
        if let Some(preg) = parse_clobber_rv(clobber)
            && !clobbers.contains(&preg)
        {
            clobbers.push(preg);
        }
    }

    let explicit_pins: Vec<PReg> = slots.iter().filter_map(|slot| slot.pin).collect();
    for preg in mentioned_regs_rv(&block.template) {
        if !clobbers.contains(&preg) && !explicit_pins.contains(&preg) {
            clobbers.push(preg);
        }
    }

    for pin in &explicit_pins {
        if clobbers.contains(pin) {
            panic!("glcc native backend: asm constraint names the clobbered register {}", rv64_reg_name(*pin));
        }
    }

    if !block.labels.is_empty() {
        slots.push(AsmSlot {
            kind: AsmSlotKind::Sel,
            width: Width::W32,
            class: crate::machine::RegClass::Gpr,
            is_use: false,
            is_def: true,
            early: false,
            pin: None,
            rides: None,
            name: None,
        });
    }

    AsmPlan { slots, clobbers }
}

/// Render the template for RISC-V: `%%`, `%N` on registers (psABI
/// names), `%cN`/`%nN`/`%aN` on immediates, `%[name]`, `%l[name]`,
/// and `%=`. Memory operands render `0(reg)`.
pub fn render_riscv64(template: &str, cx: &RenderCx) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            Some('%') => {
                chars.next();
                out.push('%');
            }
            Some('=') => {
                chars.next();
                out.push_str(&cx.unique.to_string());
            }
            Some('l') => {
                chars.next();
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let Some(index) = cx.labels.iter().position(|label| *label == name) else {
                        panic!("glcc native backend: asm template references unknown label [{name}]");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                } else {
                    let mut digits = String::new();
                    while let Some(c) = chars.peek() {
                        if c.is_ascii_digit() {
                            digits.push(*c);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    let Ok(number) = digits.parse::<usize>() else {
                        panic!(
                            "expected label number or '[' after %l in asm template
TEMPLATE:
{}",
                            template
                        );
                    };
                    let operands = cx.slots.len() - usize::from(matches!(cx.slots.last(), Some(AsmSlot { kind: AsmSlotKind::Sel, .. })));
                    let Some(index) = number.checked_sub(operands).filter(|index| *index < cx.labels.len()) else {
                        panic!("glcc native backend: asm template references unknown label %l{number}");
                    };
                    out.push_str(&format!(".Lasm{}_{index}", cx.unique));
                }
            }
            Some('[') => {
                chars.next();
                let name = bracket_name(&mut chars);
                let index = named_slot(cx, &name);
                out.push_str(&expand_riscv64(cx, index, None));
            }
            _ => {
                let modifier = match chars.peek() {
                    Some(c) if c.is_ascii_alphabetic() => {
                        let c = *c;
                        chars.next();
                        Some(c)
                    }
                    _ => None,
                };
                if chars.peek() == Some(&'[') {
                    chars.next();
                    let name = bracket_name(&mut chars);
                    let index = named_slot(cx, &name);
                    out.push_str(&expand_riscv64(cx, index, modifier));
                    continue;
                }
                let mut digits = String::new();
                while let Some(c) = chars.peek() {
                    if c.is_ascii_digit() {
                        digits.push(*c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let Ok(index) = digits.parse::<usize>() else {
                    panic!(
                        "bad `%` sequence in asm template: %{}{modifier:?}
TEMPLATE:
{}",
                        digits, template
                    );
                };
                if index >= cx.slots.len() {
                    panic!("glcc native backend: asm template references operand {index} which does not exist");
                }
                out.push_str(&expand_riscv64(cx, index, modifier));
            }
        }
    }
    out
}

fn expand_riscv64(cx: &RenderCx, index: usize, modifier: Option<char>) -> String {
    let slot = &cx.slots[index];
    match &slot.kind {
        AsmSlotKind::Imm(value) => match modifier {
            Some('n') => format!("{}", -value),
            Some('c' | 'a' | 'w' | 'x' | 'p' | 'z') | None => format!("{value}"),
            Some(other) => panic!("unsupported asm modifier %{other} on an immediate"),
        },
        AsmSlotKind::SymImm { sym, addend } => {
            let text = if *addend == 0 { sym.clone() } else { format!("{sym}{addend:+}") };
            match modifier {
                Some('a' | 'c' | 'p' | 'w' | 'x') | None => text,
                Some(other) => panic!("unsupported asm modifier %{other} on a symbol immediate"),
            }
        }
        AsmSlotKind::Mem => {
            let preg = (cx.preg_of)(index);
            match modifier {
                None | Some('x' | 'w') => format!("0({})", rv64_reg_name(preg)),
                // `%a` prints the address: for a memory operand the
                // template wants the bare base register.
                Some('a') => rv64_reg_name(preg),
                Some(other) => panic!("unsupported asm modifier %{other} on a memory operand"),
            }
        }
        AsmSlotKind::Reg => {
            let preg = (cx.preg_of)(index);
            match modifier {
                //  (GCC's zero-extend printing) is the plain name.
                None | Some('x' | 'w' | 'a' | 'z') => rv64_reg_name(preg),
                Some(other) => panic!("unsupported asm modifier %{other} on a register operand"),
            }
        }
        AsmSlotKind::Sel => panic!("glcc native backend: the asm goto selector is not a numbered operand"),
    }
}

/// Assemble RISC-V text into `.text` bytes plus fragment relocs and
/// side sections (the caller resolves relocation names).
pub fn assemble_riscv64(text: &str) -> Result<FragmentAssembly, String> {
    assemble_fragment(text, GArch::Riscv64)
}

/// The complete assembled blob for one RISC-V block: rendered
/// template plus, for `asm goto`, the per-label selector stubs
/// (defined before the template, so execution falls into no stub)
/// and the fallthrough clear.
pub fn blob_riscv64(
    template: &str,
    slots: &[AsmSlot],
    labels: &[String],
    is_basic: bool,
    is_goto: bool,
    unique: u32,
    preg_of: &dyn Fn(usize) -> PReg,
) -> Result<FragmentAssembly, String> {
    let cx = RenderCx { slots, preg_of, labels, unique };
    let selector = if is_goto {
        let slot = slots
            .iter()
            .position(|slot| matches!(slot.kind, AsmSlotKind::Sel))
            .expect("goto block without a selector slot");
        Some(rv64_reg_name((cx.preg_of)(slot)))
    } else {
        None
    };
    let mut text = String::new();
    if let Some(sel) = &selector {
        text.push_str(&format!("\tj .Lasm{unique}_entry\n"));
        for i in 0..labels.len() {
            text.push_str(&format!(".Lasm{unique}_{i}:\n\tli {sel}, {}\n\tj .Lasm{unique}_merge\n", i + 1));
        }
        text.push_str(&format!(".Lasm{unique}_entry:\n"));
    }
    if is_basic {
        text.push_str(template);
    } else {
        text.push_str(&render_riscv64(template, &cx));
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if let Some(sel) = &selector {
        text.push_str(&format!("\tli {sel}, 0\n.Lasm{unique}_merge:\n"));
    }
    if let Some(path) = std::env::var_os("GLCC_ASM_TEXT_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "--- asm {unique} ---\n{text}");
        }
    }
    assemble_riscv64(&text)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{AsmSlotKind, Width};
    use glcc_mir::{Function, Signature};

    fn func_with_const(value: i128) -> (Function, mir::Value) {
        let (mut f, _entry) = Function::new("t", Signature::new(vec![], mir::Ty::Void));
        let v = f.push_const(mir::Const::Int { value, bits: 64 });
        (f, v)
    }

    fn block(template: &str, operands: Vec<mir::AsmOperand>, outputs: u32, clobbers: &[&str]) -> mir::AsmBlock {
        mir::AsmBlock {
            template: template.to_string(),
            operands,
            outputs,
            clobbers: clobbers.iter().map(|c| c.to_string()).collect(),
            labels: vec![],
            is_volatile: false,
            is_basic: false,
        }
    }

    fn reg_operand(constraint: &str) -> mir::AsmOperand {
        mir::AsmOperand {
            value: mir::Value::from_usize(0),
            constraint: constraint.to_string(),
            ty: mir::Ty::Int { bits: 64 },
            tie: None,
            name: None,
        }
    }

    #[test]
    fn parses_register_mem_and_pinned_constraints() {
        let c = parse_constraint("=r");
        assert_eq!(c.kind, Kind::Reg);
        assert!(c.named.is_none());
        let c = parse_constraint("a");
        assert_eq!(c.named, Some(0));
        let c = parse_constraint("=D");
        assert_eq!(c.named, Some(7));
        let c = parse_constraint("+m");
        assert_eq!(c.kind, Kind::Mem);
        let c = parse_constraint("=rm");
        assert_eq!(c.kind, Kind::Reg, "register beats memory");
        assert!(c.mem_alt);
        let c = parse_constraint("0");
        assert_eq!(c.tie, Some(0));
    }

    #[test]
    #[should_panic = "asm constraint 't' selects a floating-point register"]
    fn rejects_x87_constraints() {
        parse_constraint("=t");
    }

    #[test]
    fn immediates_need_constants() {
        let (f, _) = func_with_const(42);
        let mut op = reg_operand("i");
        op.ty = mir::Ty::Int { bits: 32 };
        let plan = plan_x86_64(&block("", vec![op], 0, &[]), &f, &mir::Module::new());
        assert!(matches!(plan.slots[0].kind, AsmSlotKind::Imm(42)));
    }

    #[test]
    fn wide_ir_immediate_falls_back_to_a_register() {
        let (f, val) = func_with_const(117);
        let op = mir::AsmOperand {
            value: val,
            constraint: "Ir".to_string(),
            ty: mir::Ty::Int { bits: 64 },
            tie: None,
            name: None,
        };
        let plan = plan_x86_64(&block("bt %1, (%0)", vec![reg_operand("r"), op], 0, &[]), &f, &mir::Module::new());
        assert!(matches!(plan.slots[1].kind, AsmSlotKind::Reg), "bit 117 needs the register form to select the right word");
        let (f, val) = func_with_const(31);
        let op = mir::AsmOperand {
            value: val,
            constraint: "Ir".to_string(),
            ty: mir::Ty::Int { bits: 64 },
            tie: None,
            name: None,
        };
        let plan = plan_x86_64(&block("bt %1, (%0)", vec![reg_operand("r"), op], 0, &[]), &f, &mir::Module::new());
        assert!(matches!(plan.slots[1].kind, AsmSlotKind::Imm(31)));
    }

    #[test]
    fn tied_input_rides_its_output() {
        let (mut f, _) = Function::new("t", Signature::new(vec![], mir::Ty::Void));
        let val = f.push_const(mir::Const::Int { value: 7, bits: 64 });
        let out = reg_operand("=r");
        let mut tied = reg_operand("0");
        tied.tie = Some(0);
        tied.value = val;
        let plan = plan_x86_64(&block("", vec![out, tied], 1, &[]), &f, &mir::Module::new());
        assert_eq!(plan.slots.len(), 2);
        assert!(plan.slots[0].is_def);
        assert_eq!(plan.slots[1].rides, Some(0), "tied input renders the output's register");
    }

    #[test]
    fn detects_literal_register_mentions() {
        let found = mentioned_regs("movl $0, %%eax; cpuid");
        assert!(found.contains(&"eax"));
        assert!(!mentioned_regs("%0").contains(&"rax"), "operand refs are not literal registers");
        assert!(!mentioned_regs("%[rax]").contains(&"rax"), "named operand refs are not literal registers");
        assert!(mentioned_regs("movb %%al, (%rdi)").contains(&"al"));
        assert!(mentioned_regs("pxor %%xmm3, %%xmm3").contains(&"xmm3"));
    }

    #[test]
    fn x87_naked_text_assembles() {
        let text = "fldt (%rsi)\n\tfldt (%rdx)\n\tfaddp %st, %st(1)\n\tfstpt (%rdi)\n\tret\n";
        match glasm::gas::assemble_to_elf(text, GArch::X86_64) {
            Ok(_) => eprintln!("assemble_to_elf OK"),
            Err(e) => panic!("assemble_to_elf failed: {e:?}"),
        }
        let (bytes, ..) = assemble_x86_64(text).expect("x87 text assembles");
        assert_eq!(bytes, [0xdb, 0x2e, 0xdb, 0x2a, 0xde, 0xc1, 0xdb, 0x3f, 0xc3]);
    }

    #[test]
    fn renders_and_assembles_a_blob() {
        // Two register operands at stand-in r11: %0 is the output.
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W64,
                is_use: true,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W64,
                is_use: false,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        let (bytes, relocs, sides, _) = blob_x86_64("movq %1, %0\n\tincq %0", &slots, &[], false, false, 0, &|_| PReg::gpr(11)).expect("assembles");
        assert!(!bytes.is_empty());
        assert!(relocs.is_empty() && sides.is_empty());
    }

    #[test]
    fn goto_blob_clears_and_sets_the_selector() {
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W64,
                is_use: false,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Sel,
                width: Width::W32,
                is_use: false,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        // The stub and merge labels resolve inside the blob; the stub
        // writes 1 and the fallthrough clears the selector.
        let (bytes, _, _, _) = blob_x86_64("jmp %l[done]", &slots, &["done".to_string()], false, true, 7, &|_| PReg::gpr(11)).expect("goto stubs assemble");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn renders_immediate_modifiers() {
        let slots = vec![AsmSlot {
            kind: AsmSlotKind::Imm(-3),
            width: Width::W32,
            is_use: false,
            is_def: false,
            early: false,
            pin: None,
            rides: None,
            name: None,
            class: crate::machine::RegClass::Gpr,
        }];
        let cx = RenderCx {
            slots: &slots,
            preg_of: &|_| PReg::gpr(11),
            labels: &[],
            unique: 4,
        };
        assert_eq!(render_x86_64("%0 %c0 %n0 %=", &cx), "$-3 -3 3 4");
    }

    #[test]
    fn parses_q_as_the_high_byte_class() {
        let c = parse_constraint("Q");
        assert_eq!(c.kind, Kind::Reg);
        assert!(c.abcd);
        assert!(c.named.is_none());
    }

    #[test]
    fn high_byte_operands_pin_to_a_b_c_d() {
        let (f, _) = Function::new("t", Signature::new(vec![], mir::Ty::Void));
        // Both operands of the %h line need a/b/c/d: the %h output and
        // the other operand of the same instruction (a REX register
        // cannot coexist with a high-byte register).
        let plan = plan_x86_64(&block("movb %1, %h0", vec![reg_operand("=r"), reg_operand("r")], 1, &[]), &f, &mir::Module::new());
        let hw0 = plan.slots[0].pin.expect("%h output pins into a/b/c/d").hw;
        let hw1 = plan.slots[1].pin.expect("same-line operand pins into a/b/c/d too").hw;
        assert!(hw0 < 4 && hw1 < 4);
        assert_ne!(hw0, hw1, "the two operands get distinct a/b/c/d registers");
    }

    #[test]
    fn q_constraint_pins_outside_the_high_byte_lines() {
        let (f, _) = Function::new("t", Signature::new(vec![], mir::Ty::Void));
        // A "Q" operand on a %h-free line still needs a/b/c/d.
        let plan = plan_x86_64(&block("movb %1, %0", vec![reg_operand("=Q"), reg_operand("r")], 1, &[]), &f, &mir::Module::new());
        assert_eq!(plan.slots[0].pin, Some(PReg::gpr(0)));
        assert_eq!(plan.slots[1].pin, None, "plain r operands stay free");
    }

    #[test]
    fn ppc_parses_register_classes() {
        let c = parse_constraint_ppc("=r");
        assert_eq!(c.kind, Kind::Reg);
        assert_eq!(c.class, crate::machine::RegClass::Gpr);
        let c = parse_constraint_ppc("=f");
        assert_eq!(c.class, crate::machine::RegClass::Vec);
        let c = parse_constraint_ppc("=v");
        assert_eq!(c.class, crate::machine::RegClass::Vmx);
        let c = parse_constraint_ppc("+m");
        assert_eq!(c.kind, Kind::Mem);
        assert!(c.inout);
        let c = parse_constraint_ppc("r5");
        assert_eq!(c.pin, Some(PReg::gpr(5)));
        let c = parse_constraint_ppc("0");
        assert_eq!(c.tie, Some(0));
    }

    #[test]
    fn ppc_plan_validates_operand_classes() {
        let (f, _) = Function::new("t", Signature::new(vec![], mir::Ty::Void));
        // `f` on an integer operand is a type error.
        let bad = mir::AsmOperand {
            value: mir::Value::from_usize(0),
            constraint: "=f".to_string(),
            ty: mir::Ty::Int { bits: 64 },
            tie: None,
            name: None,
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| plan_ppc64(&block("", vec![bad], 1, &[]), &f, &mir::Module::new())));
        assert!(result.is_err(), "'f' on an integer must be rejected");
        // `r` on a float operand is a type error.
        let bad = mir::AsmOperand {
            value: mir::Value::from_usize(0),
            constraint: "=r".to_string(),
            ty: mir::Ty::Float(glcc_mir::FloatKind::F64),
            tie: None,
            name: None,
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| plan_ppc64(&block("", vec![bad], 1, &[]), &f, &mir::Module::new())));
        assert!(result.is_err(), "'r' on a float must be rejected");
        // `v` on a 128-bit vector is fine.
        let vec_ty = glcc_mir::Ty::Vector {
            elem: Box::new(mir::Ty::Float(glcc_mir::FloatKind::F32)),
            lanes: 4,
        };
        let ok = mir::AsmOperand {
            value: mir::Value::from_usize(0),
            constraint: "=v".to_string(),
            ty: vec_ty,
            tie: None,
            name: None,
        };
        let plan = plan_ppc64(&block("", vec![ok], 1, &[]), &f, &mir::Module::new());
        assert!(matches!(plan.slots[0].kind, AsmSlotKind::Reg));
    }

    #[test]
    fn ppc_renders_and_assembles_cntlzw() {
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W32,
                is_use: false,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W32,
                is_use: true,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        let preg_of = |i: usize| if i == 0 { PReg::gpr(3) } else { PReg::gpr(4) };
        let (bytes, relocs, sides, _) = blob_ppc64("cntlzw %0, %1", &slots, &[], false, false, 0, &preg_of, GArch::Ppc64).expect("cntlzw assembles");
        // cntlzw r3, r4
        assert_eq!(bytes, [0x7C, 0x83, 0x00, 0x34]);
        assert!(relocs.is_empty() && sides.is_empty());
        // Rendered text: registers are bare, no `$` on immediates.
        let cx = RenderCx {
            slots: &slots,
            preg_of: &preg_of,
            labels: &[],
            unique: 9,
        };
        assert_eq!(render_ppc64("cntlzw %0,%1 %%r5 %=", &cx), "cntlzw r3,r4 %r5 9");
    }

    #[test]
    fn ppc_goto_blob_assembles() {
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W32,
                is_use: true,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Sel,
                width: Width::W32,
                is_use: false,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        let (bytes, _, _, _) = blob_ppc64(
            "cmpwi %0, 0\n\tbeq %l[done]",
            &slots,
            &["done".to_string()],
            false,
            true,
            7,
            &|_| PReg::gpr(11),
            GArch::Ppc64,
        )
        .expect("goto blob assembles");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn high_byte_modifier_rejects_r11() {
        let slots = vec![AsmSlot {
            kind: AsmSlotKind::Reg,
            width: Width::W8,
            is_use: false,
            is_def: false,
            early: false,
            pin: None,
            rides: None,
            name: None,
            class: crate::machine::RegClass::Gpr,
        }];
        let cx = RenderCx {
            slots: &slots,
            preg_of: &|_| PReg::gpr(11),
            labels: &[],
            unique: 0,
        };
        let _cx_ref = &cx;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| render_x86_64("%h0", &cx)));
        assert!(result.is_err(), "%h on r11 has no high-byte form");
    }

    #[test]
    fn aarch64_constraints_parse() {
        let c = parse_constraint_a64("=&r");
        assert_eq!(c.kind, Kind::Reg);
        assert!(c.early);
        let c = parse_constraint_a64("rZ");
        assert_eq!(c.kind, Kind::Reg, "register beats immediate");
        let c = parse_constraint_a64("+Q");
        assert_eq!(c.kind, Kind::Mem);
        assert!(c.inout);
        let c = parse_constraint_a64("Ir");
        assert_eq!(c.kind, Kind::Imm);
        assert!(c.reg_alt);
        let c = parse_constraint_a64("x5");
        assert_eq!(c.pin, Some(PReg::gpr(5)));
        let c = parse_constraint_a64("0");
        assert_eq!(c.tie, Some(0));
        // `x30` (the link register) is non-allocatable: a clobber of
        // it is dropped, never handed to the allocator.
        let plan = plan_aarch64(&block("", vec![], 0, &["x30", "memory"]), &func_with_const(0).0, &mir::Module::new());
        assert!(plan.clobbers.is_empty());
        let plan = plan_aarch64(&block("", vec![], 0, &["x0"]), &func_with_const(0).0, &mir::Module::new());
        assert_eq!(plan.clobbers, vec![PReg::gpr(0)]);
    }

    #[test]
    fn aarch64_blob_and_render() {
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W32,
                is_use: false,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W64,
                is_use: true,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Mem,
                width: Width::W64,
                is_use: true,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Imm(5),
                width: Width::W32,
                is_use: false,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        let preg_of = |i: usize| PReg::gpr([3, 4, 5, 6][i] as u8);
        let (bytes, relocs, sides, _) = blob_aarch64("rev %w0, %1\n\tldr %x0, %2\n\tmov %w0, #%3", &slots, &[], false, false, 0, &preg_of).expect("blob assembles");
        // rev w3, w4; ldr x3, [x5]; mov w3, #5 (little-endian words).
        assert_eq!(bytes, [0x83, 0x08, 0xC0, 0x5A, 0xA3, 0x00, 0x40, 0xF9, 0xA3, 0x00, 0x80, 0x52]);
        assert!(relocs.is_empty() && sides.is_empty());
        let cx = RenderCx {
            slots: &slots,
            preg_of: &preg_of,
            labels: &[],
            unique: 9,
        };
        assert_eq!(render_aarch64("rev %w0,%1 %%x9 %=", &cx), "rev w3,x4 %x9 9");
    }

    #[test]
    fn aarch64_goto_blob_assembles() {
        let slots = vec![
            AsmSlot {
                kind: AsmSlotKind::Reg,
                width: Width::W64,
                is_use: true,
                is_def: false,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
            AsmSlot {
                kind: AsmSlotKind::Sel,
                width: Width::W32,
                is_use: false,
                is_def: true,
                early: false,
                pin: None,
                rides: None,
                name: None,
                class: crate::machine::RegClass::Gpr,
            },
        ];
        let (bytes, _, _, _) = blob_aarch64("cmp %0, #0\n\tb.eq %l[done]", &slots, &["done".to_string()], false, true, 7, &|_| PReg::gpr(9)).expect("goto blob assembles");
        assert!(!bytes.is_empty());
    }
}
