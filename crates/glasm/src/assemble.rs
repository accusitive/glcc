//! The assembly driver: section/symbol state and the multi-pass loop
//! (reference: nasm's `asm/nasm.c` assembly loop and `asm/labels.c`).

use crate::arch::{Backend, Insn};
use crate::encoding::FieldLayout;
use crate::expr::{EvalCtx, Expr, ModKind, RValue, SymLookup, SymbolVal};
use crate::insn::*;
use std::cell::RefCell;
use std::collections::HashMap;

type DataVal = (Option<RValue>, Option<ModKind>, u8, Vec<u8>);
type ImmItem = (Option<i64>, Option<RValue>, usize, Option<bool>);

#[derive(Debug)]
pub struct AsmError {
    pub line: u32,
    pub msg: String,
}

impl std::fmt::Display for AsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

pub struct Section {
    pub name: String,
    pub flags: SectionFlags,
    pub align: u64,
    /// For bss sections this is zero-filled bookkeeping; the writer uses
    /// its length as the section size.
    pub data: Vec<u8>,
}

pub struct Symbol {
    pub name: String,
    pub defined: bool,
    /// Defined in any earlier pass; values from previous passes are
    /// valid estimates for forward references.
    pub seen: bool,
    pub extern_: bool,
    pub global: bool,
    /// GAS `.local` marking (a `.comm` for such a symbol allocates
    /// in `.bss` instead of taking SHN_COMMON storage).
    pub local: bool,
    /// GAS `.weak`: weak binding in the emitted object.
    pub weak: bool,
    /// ELF STV_* visibility (0 = default).
    pub vis: u8,
    /// SHN_COMMON storage (size, align) from `.comm`.
    pub common: Option<(u64, u64)>,
    /// ELF `STT_TLS`: the symbol names thread-local storage.
    pub tls: bool,
    /// `.size` directive value (0 when unset).
    pub size: i64,
    pub sect: Option<usize>,
    pub value: i64,
    /// `.set`/`.equ` alias to another symbol (`.equ r, xtrn`):
    /// lookups resolve through to the target symbol.
    pub alias_of: Option<usize>,
}

/// Where a finalized field points.
pub enum Target {
    Section(usize),
    Symbol(usize),
    /// The null symbol (R_RISCV_RELAX and other marker relocs).
    Abs,
}

pub struct Reloc {
    pub section: usize,
    pub offset: i64,
    pub size: u8,
    pub pcrel: bool,
    pub addend: i64,
    pub target: Target,
    /// ELF relocation type constant for the target architecture.
    pub r_type: u32,
    /// ELF relocation type when it differs from the shape-derived
    /// default and from `r_type` (x86 PLT32/32S choices); 0 = derive.
    pub elf_type: u32,
}

pub struct Module {
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
    pub relocs: Vec<Reloc>,
}

/// Read-only symbol view handed to the expression evaluator.
struct SymTab<'a> {
    syms: &'a [Symbol],
    undefined: &'a RefCell<Vec<String>>,
}

impl SymTab<'_> {
    fn lookup_named(&self, name: &str) -> Option<SymbolVal> {
        let mut index = self.syms.iter().position(|s| s.name == name)?;
        // Follow `.set` symbol aliases to their target.
        for _ in 0..16 {
            match self.syms[index].alias_of {
                Some(target) => index = target,
                None => break,
            }
        }
        let s = &self.syms[index];
        if !s.defined && !s.extern_ {
            // Forward/weak-undefined reference: record it so the
            // stable pass can adopt it as an extern if it never
            // gets defined (weak-undefined symbols included).
            self.undefined.borrow_mut().push(name.to_string());
        }
        Some(SymbolVal {
            index,
            defined: s.defined,
            extern_: s.extern_,
            sect: s.sect,
            value: s.value,
            size: s.size,
            global: s.global || s.weak,
            seen: s.seen,
        })
    }
}

impl SymLookup for SymTab<'_> {
    fn lookup(&self, name: &str) -> Option<SymbolVal> {
        // A register name in an expression is its GAS register number
        // (`movl %eax, %gs:sym(%rip)` aside, `.set x, %rdi` aliases).
        if let Some(reg) = name.strip_prefix('%') {
            #[cfg(feature = "text-asm")]
            let n = crate::gas::gas_reg_number(reg).or_else(|| crate::regs::lookup(reg).map(|r| crate::regs::info(r).val as i64));
            #[cfg(not(feature = "text-asm"))]
            let n = crate::regs::lookup(reg).map(|r| crate::regs::info(r).val as i64);
            if let Some(n) = n {
                return Some(SymbolVal {
                    index: 0,
                    defined: true,
                    extern_: false,
                    sect: None,
                    value: n,
                    size: 0,
                    global: false,
                    seen: true,
                });
            }
        }
        match self.lookup_named(name) {
            Some(v) => Some(v),
            None => {
                self.undefined.borrow_mut().push(name.to_string());
                None
            }
        }
    }

    fn lookup_bare(&self, name: &str) -> Option<SymbolVal> {
        // Quoted names (`"%eax"`) are literal symbols: no register
        // number resolution.
        match self.lookup_named(name) {
            Some(v) => Some(v),
            None => {
                self.undefined.borrow_mut().push(name.to_string());
                None
            }
        }
    }
}

pub(crate) struct Fixup {
    pub section: usize,
    /// Absolute section offset of the field to patch.
    pub offset: i64,
    /// Offset of the field within its instruction.
    pub at: u32,
    pub size: u8,
    pub val: RValue,
    pub pcrel: bool,
    /// PC-relative base distance from the instruction start (x86: the
    /// whole instruction; RISC-V branches: zero).
    pub rel_base: u32,
    pub layout: FieldLayout,
    /// Which instruction (by occurrence index) produced this, for
    /// branch-length relaxation.
    pub insn: Option<usize>,
    /// x86 4-byte field kind: 0 = other/data, 1 = immediate,
    /// 2 = ModRM displacement (see FixupReq).
    pub field_kind: u8,
    /// x86: this field takes R_X86_64_32S.
    pub rel32s: bool,
}

impl Fixup {
    /// Absolute section offset a PC-relative displacement is measured
    /// from.
    pub(crate) fn pcrel_base(&self) -> i64 {
        self.offset - self.at as i64 + self.rel_base as i64
    }

    /// Addend for an ELF relocation of this field against `off`. For
    /// PC-relative fields the base is the end of the field (x86's old
    /// `off - size - tail`, i.e. `off - rel_base + at`).
    pub(crate) fn reloc_addend(&self, off: i64) -> i64 {
        if self.pcrel { off - self.rel_base as i64 + self.at as i64 } else { off }
    }
}

const MAX_PASSES: usize = 32;

pub fn assemble(stmts: &[Stmt], arch: crate::arch::Arch) -> Result<Module, Vec<AsmError>> {
    // GNU as auto-externs referenced-but-undeclared symbols (kernel .S
    // files rely on it), so leniency is the default; nothing calls the
    // strict form today.
    assemble_with(stmts, arch, false)
}

/// `strict_undefined` on rejects referenced-but-undeclared symbols.
pub fn assemble_with(stmts: &[Stmt], arch: crate::arch::Arch, strict_undefined: bool) -> Result<Module, Vec<AsmError>> {
    assemble_impl(stmts, arch, strict_undefined, true)
}

/// Like `assemble_with`, but `.subsection` contents stay in their
/// shadow sections instead of merging into the main section. Inline
/// asm fragments need this: merged subsection bytes would land in
/// the middle of the enclosing function's instruction stream
/// (fallthrough into the alternative replacement), so the caller
/// re-homes them as a side section instead.
pub fn assemble_keep_subsections(stmts: &[Stmt], arch: crate::arch::Arch) -> Result<Module, Vec<AsmError>> {
    assemble_impl(stmts, arch, false, false)
}

fn assemble_impl(stmts: &[Stmt], arch: crate::arch::Arch, strict_undefined: bool, merge_subs: bool) -> Result<Module, Vec<AsmError>> {
    let backend = arch.backend();
    let backend = backend.as_ref();
    let mut sections: Vec<Section> = Vec::new();
    let mut symbols: Vec<Symbol> = Vec::new();
    ensure_section(&mut sections, ".text", SectionFlags::Text);
    ensure_section(&mut sections, ".data", SectionFlags::Data);
    ensure_section(&mut sections, ".bss", SectionFlags::Bss);
    // Section symbols (for `@SIZE` folding): their `.size` is refreshed
    // from the previous pass's section lengths at each pass start.
    for (i, name) in [".text", ".data", ".bss"].iter().enumerate() {
        let sym = intern(&mut symbols, name);
        symbols[sym].defined = true;
        symbols[sym].sect = Some(i);
    }

    // Collect symbols before the first pass so forward references resolve.
    for stmt in stmts {
        match stmt {
            Stmt::Global(names, _line) => {
                for n in names {
                    let sym = intern(&mut symbols, n);
                    symbols[sym].global = true;
                    symbols[sym].local = false;
                }
            }
            Stmt::Local(names, _line) => {
                for n in names {
                    let sym = intern(&mut symbols, n);
                    symbols[sym].global = false;
                    symbols[sym].local = true;
                }
            }
            Stmt::Weak(names, _line) => {
                for n in names {
                    let sym = intern(&mut symbols, n);
                    let s = &mut symbols[sym];
                    s.global = true;
                    s.weak = true;
                }
            }
            Stmt::Visibility { names, vis, .. } => {
                for n in names {
                    let sym = intern(&mut symbols, n);
                    symbols[sym].vis = *vis;
                }
            }
            Stmt::Extern(names, line) => {
                for n in names {
                    let sym = intern(&mut symbols, n);
                    let s = &mut symbols[sym];
                    if s.defined {
                        return Err(vec![AsmError {
                            line: *line,
                            msg: format!("symbol `{n}' both defined and extern"),
                        }]);
                    }
                    s.extern_ = true;
                }
            }
            _ => {}
        }
    }

    // Relaxation state per instruction (0 = most optimistic form; the
    // backend defines the meaning of higher states).
    let mut force_long: HashMap<usize, u8> = HashMap::new();
    for _attempt in 0..MAX_PASSES {
        let undefined = RefCell::new(Vec::new());
        // Every pass starts from empty section buffers; symbol values
        // persist as the previous pass's estimates.
        let prev_lens: Vec<i64> = sections.iter().map(|s| s.data.len() as i64).collect();
        let prev_syms: Vec<i64> = symbols.iter().map(|s| s.value).collect();
        for (i, s) in symbols.iter_mut().enumerate() {
            if matches!(s.name.as_str(), ".text" | ".data" | ".bss")
                && let Some(sect) = s.sect
                && sect < prev_lens.len()
            {
                s.size = prev_lens[sect];
            }
            let _ = i;
        }
        for s in &mut sections {
            s.data.clear();
        }
        for s in &mut symbols {
            // Values/sections persist across passes as forward-reference
            // estimates; only definedness resets each pass.
            s.defined = matches!(s.name.as_str(), ".text" | ".data" | ".bss");
        }
        let (mut fixups, mut errors) = run_pass(&mut sections, &mut symbols, stmts, &force_long, &undefined, backend);
        // A pass converges once no section grew/shrank and no symbol
        // moved relative to the previous pass.
        let lens_changed = sections.iter().map(|s| s.data.len() as i64).collect::<Vec<_>>() != prev_lens;
        let syms_changed = symbols.iter().map(|s| s.value).collect::<Vec<_>>() != prev_syms;
        let changed = lens_changed || syms_changed;

        // Relax branches whose displacement outgrew their field, based on
        // real section-relative targets. Externs and other sections have
        // unknown reach; GNU as assumes the far forms for them.
        let mut relaxed = false;
        for f in &fixups {
            if !f.pcrel {
                continue;
            }
            let d = match f.val {
                RValue::SectVal { sect, off, .. } if sect == f.section => Some(off - f.pcrel_base()),
                RValue::SectVal { .. } | RValue::ExternRef { .. } | RValue::RelDiff { .. } | RValue::RelDiffExtern { .. } | RValue::AbsDiff { .. } => Some(i64::MAX),
                RValue::Const(v) => Some(v - f.pcrel_base()),
            };
            if let Some(d) = d {
                let insn = f.insn.unwrap_or(usize::MAX);
                let current = force_long.get(&insn).copied().unwrap_or(0);
                if let Some(next) = backend.relax_step(f, d, current)
                    && next > current
                {
                    force_long.insert(insn, next);
                    relaxed = true;
                }
            }
        }

        if !changed && !relaxed {
            // Stable layout: either finalize or, in lenient mode, adopt
            // undeclared references as externs and run one more pass so
            // their fixups relocate.
            if !strict_undefined {
                errors.retain(|e| !e.msg.starts_with("undefined symbol"));
            }
            if !errors.is_empty() {
                return Err(errors);
            }
            let mut unresolved = undefined.borrow().clone();
            unresolved.retain(|n| symbols.iter().find(|s| &s.name == n).is_none_or(|s| !s.defined && !s.extern_));
            if strict_undefined {
                if let Some(name) = unresolved.first() {
                    return Err(vec![AsmError {
                        line: 0,
                        msg: format!("undefined symbol `{name}'"),
                    }]);
                }
            } else if !unresolved.is_empty() {
                for name in &unresolved {
                    let i = intern(&mut symbols, name);
                    symbols[i].extern_ = true;
                    symbols[i].global = true;
                }
                // The pass loop must re-run so fixups see the externs.
                continue;
            }
            if merge_subs {
                merge_subsections(&mut sections, &mut symbols, &mut fixups);
            }
            if merge_subs && matches!(arch, crate::arch::Arch::Riscv32 | crate::arch::Arch::Riscv64 | crate::arch::Arch::Riscv64Soft) {
                let bits = if arch == crate::arch::Arch::Riscv32 { 32 } else { 64 };
                let data = crate::riscv::riscv_attributes_blob(stmts, bits);
                sections.push(Section {
                    name: ".riscv.attributes".to_string(),
                    flags: SectionFlags::RiscvAttributes,
                    align: 1,
                    data,
                });
            }
            let mut relocs = Vec::new();
            backend
                .finalize_all(sections.as_mut_slice(), &mut symbols, fixups, &mut relocs)
                .map_err(|msgs| msgs.into_iter().map(|m| AsmError { line: 0, msg: m }).collect::<Vec<_>>())?;
            // Drop the `.struct` scratch section (removing it shifts
            // later section indices; remap symbols and relocations).
            if let Some(si) = sections.iter().position(|s| s.name == "\u{2}struct") {
                sections.remove(si);
                for sym in &mut symbols {
                    match sym.sect {
                        Some(x) if x == si => sym.sect = None,
                        Some(x) if x > si => sym.sect = Some(x - 1),
                        _ => {}
                    }
                }
                relocs.retain(|r| r.section != si);
                for r in &mut relocs {
                    if r.section > si {
                        r.section -= 1;
                    }
                    if let Target::Section(t) = &mut r.target {
                        if *t == si {
                            *t = 0;
                        } else if *t > si {
                            *t -= 1;
                        }
                    }
                }
            }
            return Ok(Module { sections, symbols, relocs });
        }
        if !errors.is_empty() && !changed {
            return Err(errors);
        }
    }
    Err(vec![AsmError {
        line: 0,
        msg: "assembly did not converge".into(),
    }])
}

fn intern(symbols: &mut Vec<Symbol>, name: &str) -> usize {
    if let Some(i) = symbols.iter().position(|s| s.name == name) {
        return i;
    }
    symbols.push(Symbol {
        name: name.to_string(),
        defined: false,
        seen: false,
        extern_: false,
        global: false,
        local: false,
        weak: false,
        vis: 0,
        common: None,
        tls: false,
        size: 0,
        sect: None,
        value: 0,
        alias_of: None,
    });
    symbols.len() - 1
}

/// Concatenate subsection shadow sections (`<name>\u{1}sub<n>`) into
/// their main section (main first, then subsections in numeric
/// order — GNU as's layout), remapping symbol sections/values and
/// fixup offsets to the merged section. Runs once, on the converged
/// pass layout, before fixup finalization patches section bytes.
/// Replace `.` (Here) with a plain constant offset (used for
/// `.equiv name, .` measurement captures inside `.struct`).
fn replace_here(e: &Expr, off: i64) -> Expr {
    use crate::expr::Expr as E;
    match e {
        E::Here => E::Int(off),
        E::Mod { kind, inner } => E::Mod {
            kind: *kind,
            inner: Box::new(replace_here(inner, off)),
        },
        E::Add(a, b) => E::Add(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Sub(a, b) => E::Sub(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Mul(a, b) => E::Mul(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Div(a, b) => E::Div(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Shl(a, b) => E::Shl(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Shr(a, b) => E::Shr(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::And(a, b) => E::And(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Or(a, b) => E::Or(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Xor(a, b) => E::Xor(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::Neg(a) => E::Neg(Box::new(replace_here(a, off))),
        E::BitNot(a) => E::BitNot(Box::new(replace_here(a, off))),
        E::Cmp { op, l, r } => E::Cmp {
            op: *op,
            l: Box::new(replace_here(l, off)),
            r: Box::new(replace_here(r, off)),
        },
        E::LogAnd(a, b) => E::LogAnd(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        E::LogOr(a, b) => E::LogOr(Box::new(replace_here(a, off)), Box::new(replace_here(b, off))),
        other => other.clone(),
    }
}

/// End a `.struct` measurement: discard the scratch section's
/// contents and return to the section that was active before it.
fn end_struct_section(sections: &mut Vec<Section>, cur_sect: &mut usize, cur_off: &mut i64, prev: &mut Option<usize>) {
    if let Some(p) = prev.take() {
        if let Some(si) = sections.iter().position(|s| s.name == "\u{2}struct") {
            sections[si].data.clear();
        }
        *cur_sect = p;
        *cur_off = sections[p].data.len() as i64;
    }
}

fn merge_subsections(sections: &mut Vec<Section>, symbols: &mut Vec<Symbol>, fixups: &mut Vec<Fixup>) {
    if !sections.iter().any(|s| s.name.contains('\u{1}')) {
        return;
    }
    let real_of = |name: &str| name.split('\u{1}').next().unwrap_or("").to_string();
    let sub_no = |name: &str| -> usize { name.split('\u{1}').nth(1).and_then(|t| t.strip_prefix("sub")).and_then(|d| d.parse().ok()).unwrap_or(0) };
    let mut order: Vec<String> = Vec::new();
    for s in sections.iter() {
        let r = real_of(&s.name);
        if !order.contains(&r) {
            order.push(r);
        }
    }
    let mut new_sections: Vec<Section> = Vec::new();
    let mut remap: Vec<(usize, i64)> = vec![(0, 0); sections.len()];
    for real in &order {
        let mut idxs: Vec<usize> = sections
            .iter()
            .enumerate()
            .filter(|(_, s)| real_of(&s.name) == *real)
            .map(|(i, _)| i)
            .collect();
        idxs.sort_by_key(|&i| (sub_no(&sections[i].name), i));
        let new_idx = new_sections.len();
        let mut data = Vec::new();
        let mut align = 1u64;
        for &i in &idxs {
            remap[i] = (new_idx, data.len() as i64);
            data.extend_from_slice(&sections[i].data);
            align = align.max(sections[i].align);
        }
        new_sections.push(Section {
            name: real.clone(),
            flags: sections[idxs[0]].flags.clone(),
            align,
            data,
        });
    }
    for sym in symbols.iter_mut() {
        if let Some(old) = sym.sect {
            let (nidx, base) = remap[old];
            sym.sect = Some(nidx);
            sym.value += base;
        }
    }
    for f in fixups.iter_mut() {
        let (nidx, base) = remap[f.section];
        f.section = nidx;
        f.offset += base;
        match &mut f.val {
            RValue::SectVal { sect, off, .. } | RValue::RelDiff { sect, off, .. } => {
                let (n2, b2) = remap[*sect];
                *sect = n2;
                *off += b2;
            }
            RValue::AbsDiff { pos, neg } => {
                fn remap_term(v: &mut crate::expr::AbsTerm, remap: &[(usize, i64)]) {
                    if let Some(sect) = v.sect {
                        let (n2, b2) = remap[sect];
                        v.sect = Some(n2);
                        v.off += b2;
                    }
                }
                remap_term(pos, &remap);
                remap_term(neg, &remap);
            }
            _ => {}
        }
    }
    *sections = new_sections;
}

fn ensure_section(sections: &mut Vec<Section>, name: &str, flags: SectionFlags) -> usize {
    if let Some(i) = sections.iter().position(|s| s.name == name) {
        return i;
    }
    sections.push(Section {
        name: name.to_string(),
        flags,
        align: 1,
        data: Vec::new(),
    });
    sections.len() - 1
}

type PassResult = (Vec<Fixup>, Vec<AsmError>);

fn run_pass(
    sections: &mut Vec<Section>,
    symbols: &mut Vec<Symbol>,
    stmts: &[Stmt],
    force_long: &HashMap<usize, u8>,
    undefined: &RefCell<Vec<String>>,
    backend: &dyn Backend,
) -> PassResult {
    let mut fixups = Vec::new();
    let mut errors = Vec::new();
    let mut cur_sect = 0usize;
    let mut cur_off = 0i64;
    let mut insn_index = 0usize;
    // RISC-V `.option norvc` state (`Stmt::OptionCtl`).
    let mut norvc = false;
    let mut norvc_stack: Vec<bool> = Vec::new();
    let mut pic = false;
    let mut pic_stack: Vec<bool> = Vec::new();
    // GAS section stack: `.section`/`.pushsection` save the section
    // active before them, `.previous`/`.popsection` restore it.
    let mut prev_sect: Option<usize> = None;
    let mut sect_stack: Vec<(Option<usize>, usize)> = Vec::new();
    // Whether the last item emitted into each section was an
    // instruction (x86 alignment padding depends on it).
    let mut prev_insn: HashMap<usize, bool> = HashMap::new();
    // `.bundle_lock` alignment state (bundle size 2^exp, default 32).
    let mut bundle_align: i64 = 32;
    let mut bundle_mode = false;
    let mut struct_prev: Option<usize> = None;
    // Literal-pool requests (`ldr x, =expr`) collected during the
    // pass; entries are appended to their sections at pass end.
    let mut pools: Vec<(String, Expr, usize, u8)> = Vec::new();
    // Deferred local commons (`.lcomm` / local `.comm`), allocated
    // at pass end like GNU as.
    let mut local_comms: Vec<(usize, i64, i64)> = Vec::new();
    // Deferred `.rept` blocks (label-difference counts the
    // preprocessor cannot evaluate) splice their body into the
    // stream `count` times; the multi-pass loop re-evaluates the
    // count as label offsets converge.
    let mut work: Vec<Stmt> = stmts.to_vec();
    let mut stmt_idx = 0usize;
    while stmt_idx < work.len() {
        if let Stmt::Rept { count, body, line } = &work[stmt_idx] {
            let (count, body, line) = (count.clone(), body.clone(), *line);
            let n = match eval_expr(symbols, undefined, cur_sect, cur_off, &count) {
                Ok(RValue::Const(n)) => n.max(0),
                Ok(_) => {
                    errors.push(AsmError {
                        line,
                        msg: "rept count must be constant".into(),
                    });
                    0
                }
                Err(m) => {
                    errors.push(AsmError { line, msg: m });
                    0
                }
            };
            let mut repeated: Vec<Stmt> = Vec::with_capacity((n as usize).saturating_mul(body.len()));
            for _ in 0..n {
                repeated.extend(body.iter().cloned());
            }
            work.splice(stmt_idx + 1..stmt_idx + 1, repeated);
            stmt_idx += 1;
            continue;
        }
        let stmt = &work[stmt_idx];
        let prev_before = prev_insn.get(&cur_sect).copied().unwrap_or(false);
        match stmt {
            Stmt::Insn(_) => {
                prev_insn.insert(cur_sect, true);
            }
            Stmt::Data { .. } | Stmt::Inst4 { .. } | Stmt::Reserve { .. } | Stmt::Lleb { .. } | Stmt::Nops { .. } | Stmt::IncBin { .. } | Stmt::Times { .. } | Stmt::Org(..) | Stmt::Comm { .. } => {
                prev_insn.insert(cur_sect, false);
            }
            _ => {}
        }
        match stmt {
            Stmt::Label(name, line) => {
                let i = intern(symbols, name);
                let s = &mut symbols[i];
                if s.defined || s.extern_ {
                    errors.push(AsmError {
                        line: *line,
                        msg: format!("symbol `{name}' redefined"),
                    });
                }
                s.defined = true;
                s.seen = true;
                s.extern_ = false;
                s.sect = Some(cur_sect);
                s.value = cur_off;
            }
            Stmt::Global(..) | Stmt::Local(..) | Stmt::Weak(..) | Stmt::Extern(..) | Stmt::Visibility { .. } | Stmt::IntelSyntax(..) | Stmt::Arch(..) | Stmt::RiscvAttribute { .. } => {}
            Stmt::BundleLock(on, _) => {
                if *on {
                    // The locked sequence must fit within one
                    // bundle: pad before it when it would cross a
                    // bundle boundary (lengths estimated by encoding
                    // ahead with current symbol estimates).
                    let mut seq_len: i64 = 0;
                    let mut est_off = cur_off;
                    for s in &work[stmt_idx + 1..] {
                        match s {
                            Stmt::BundleLock(false, _) => break,
                            Stmt::BundleLock(true, _) => break,
                            Stmt::Insn(ins) => {
                                let tab = SymTab { syms: symbols, undefined };
                                let ctx = EvalCtx {
                                    cur_sect,
                                    cur_off: est_off,
                                    syms: &tab,
                                    optimistic: true,
                                    unknown_hit: None,
                                    norvc,
                                    pic,
                                };
                                match backend.encode(ins, &ctx, 0) {
                                    Ok(e) => {
                                        seq_len += e.bytes.len() as i64;
                                        est_off += e.bytes.len() as i64;
                                    }
                                    Err(_) => break,
                                }
                            }
                            Stmt::Data { size, items, .. } => {
                                let n: i64 = items
                                    .iter()
                                    .map(|it| match it {
                                        DataItem::Str(b) => b.len() as i64,
                                        DataItem::Expr(_) => *size as i64,
                                    })
                                    .sum();
                                seq_len += n;
                                est_off += n;
                            }
                            _ => break,
                        }
                    }
                    let pos = cur_off.rem_euclid(bundle_align);
                    if seq_len > 0 && pos + seq_len > bundle_align {
                        let pad = bundle_align - pos;
                        let bytes = backend.align_pad(pad, prev_insn.get(&cur_sect).copied().unwrap_or(false), cur_off);
                        sections[cur_sect].data.extend_from_slice(&bytes);
                        cur_off += bytes.len() as i64;
                    }
                }
            }
            Stmt::BundleAlign(exp, _) => {
                bundle_align = 1i64 << (*exp).clamp(0, 12);
                bundle_mode = true;
            }
            Stmt::Section(spec) => {
                end_struct_section(sections, &mut cur_sect, &mut cur_off, &mut struct_prev);
                prev_sect = Some(cur_sect);
                cur_sect = ensure_section(sections, &spec.name, spec.flags.clone());
                if let Some(a) = spec.align {
                    sections[cur_sect].align = a.max(sections[cur_sect].align);
                }
                cur_off = sections[cur_sect].data.len() as i64;
            }
            Stmt::PushSection(spec) => {
                end_struct_section(sections, &mut cur_sect, &mut cur_off, &mut struct_prev);
                sect_stack.push((prev_sect, cur_sect));
                prev_sect = Some(cur_sect);
                cur_sect = ensure_section(sections, &spec.name, spec.flags.clone());
                if let Some(a) = spec.align {
                    sections[cur_sect].align = a.max(sections[cur_sect].align);
                }
                cur_off = sections[cur_sect].data.len() as i64;
            }
            Stmt::PopSection(line) => match sect_stack.pop() {
                Some((prev, sect)) => {
                    prev_sect = prev;
                    cur_sect = sect;
                    cur_off = sections[cur_sect].data.len() as i64;
                }
                None => errors.push(AsmError {
                    line: *line,
                    msg: ".popsection without matching .pushsection".into(),
                }),
            },
            Stmt::Subsection(n, _line) => {
                end_struct_section(sections, &mut cur_sect, &mut cur_off, &mut struct_prev);
                // Subsections ride in shadow sections named
                // `<section>\u{1}sub<n>`, merged into the main section
                // before fixup finalization (see merge_subsections).
                let real = sections[cur_sect].name.split('\u{1}').next().unwrap_or("").to_string();
                prev_sect = Some(cur_sect);
                cur_sect = if *n == 0 {
                    sections.iter().position(|s| !s.name.contains('\u{1}') && s.name == real).unwrap_or(cur_sect)
                } else {
                    let sub_name = format!("{real}\u{1}sub{n}");
                    let flags = sections[cur_sect].flags.clone();
                    ensure_section(sections, &sub_name, flags)
                };
                cur_off = sections[cur_sect].data.len() as i64;
            }
            Stmt::Previous(line) => match prev_sect {
                Some(sect) => {
                    prev_sect = Some(cur_sect);
                    cur_sect = sect;
                    cur_off = sections[cur_sect].data.len() as i64;
                }
                None => errors.push(AsmError {
                    line: *line,
                    msg: ".previous without matching .section".into(),
                }),
            },
            Stmt::StructStart(_) => {
                let scratch = ensure_section(sections, "\u{2}struct", SectionFlags::Text);
                sections[scratch].data.clear();
                if struct_prev.is_none() {
                    struct_prev = Some(cur_sect);
                }
                cur_sect = scratch;
                cur_off = 0;
            }
            Stmt::EndStruct(_) => {
                end_struct_section(sections, &mut cur_sect, &mut cur_off, &mut struct_prev);
            }
            Stmt::Size { name, value, line } => {
                match eval_expr(symbols, undefined, cur_sect, cur_off, value) {
                    Ok(RValue::Const(v)) => {
                        let i = intern(symbols, name);
                        symbols[i].size = v;
                    }
                    // Non-constant sizes (label differences like
                    // `.size f, .-f`) are accepted and ignored, as
                    // `.size` only feeds `@SIZE` folding.
                    Ok(_) => {}
                    Err(m) => errors.push(AsmError { line: *line, msg: m }),
                }
            }
            Stmt::Set { name, value, line } => {
                // Inside `.struct`, `.` is a plain measurement offset,
                // not a section-relative address.
                let value = if sections[cur_sect].name == "\u{2}struct" {
                    replace_here(value, cur_off)
                } else {
                    value.clone()
                };
                let evaluated = eval_expr(symbols, undefined, cur_sect, cur_off, &value);
                match evaluated {
                    Ok(RValue::Const(c)) => {
                        let i = intern(symbols, name);
                        let s = &mut symbols[i];
                        s.defined = true;
                        s.seen = true;
                        s.extern_ = false;
                        s.sect = None;
                        s.value = c;
                        s.alias_of = None;
                    }
                    Ok(RValue::SectVal { sect, off, .. }) => {
                        let i = intern(symbols, name);
                        let in_struct = sections.get(sect).is_some_and(|sc| sc.name == "\u{2}struct");
                        let s = &mut symbols[i];
                        s.defined = true;
                        s.seen = true;
                        s.extern_ = false;
                        // Measurement symbols capture a length, not a
                        // section-relative address: store absolute.
                        s.sect = if in_struct { None } else { Some(sect) };
                        s.value = off;
                        s.alias_of = None;
                    }
                    Ok(RValue::ExternRef { sym, .. }) | Ok(RValue::RelDiffExtern { sym, .. }) => {
                        // `.set alias, external`: lookups of the alias
                        // resolve to the target symbol (the kernel's
                        // weak `compat_sys_* = sys_ni_syscall` shape).
                        let i = intern(symbols, name);
                        let s = &mut symbols[i];
                        s.defined = true;
                        s.seen = true;
                        s.extern_ = false;
                        s.sect = None;
                        s.value = 0;
                        s.alias_of = Some(sym);
                    }
                    // Cross-section differences (`.set size_sym, .-sym`
                    // written while a side section is active) have no
                    // absolute value; nothing consumes them here (.size
                    // is ignored), so just skip the definition.
                    Ok(RValue::RelDiff { .. }) | Ok(RValue::AbsDiff { .. }) => {}
                    Err(m) => errors.push(AsmError { line: *line, msg: m }),
                }
            }
            // Width selection is stamped onto instructions at parse
            // time (see gas::parse_module); nothing to do here.
            Stmt::Bits(..) | Stmt::BitsGcc16(..) | Stmt::Ignored(..) => {}
            Stmt::OptionCtl(kind, _) => match kind {
                0 => {
                    norvc_stack.push(norvc);
                    pic_stack.push(pic);
                }
                1 => {
                    if let Some(v) = norvc_stack.pop() {
                        norvc = v;
                    }
                    if let Some(v) = pic_stack.pop() {
                        pic = v;
                    }
                }
                2 => norvc = true,
                3 => norvc = false,
                4 => pic = true,
                _ => pic = false,
            },
            Stmt::Align { value, fill, max, line } => {
                let eval_const = |e: &Expr, errors: &mut Vec<AsmError>| match eval_expr(symbols, undefined, cur_sect, cur_off, e) {
                    Ok(RValue::Const(n)) => Some(n),
                    Ok(_) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: "align argument must be constant".into(),
                        });
                        None
                    }
                    Err(m) => {
                        errors.push(AsmError { line: *line, msg: m });
                        None
                    }
                };
                match eval_const(value, &mut errors) {
                    Some(a) if a > 0 && (a & (a - 1)) == 0 => {
                        // A leading `.balign` is not only intra-section
                        // padding: the section itself must be aligned
                        // (kernel page tables declare PAGE_SIZE here).
                        sections[cur_sect].align = (a as u64).max(sections[cur_sect].align);
                        let pad = pad_to(cur_off, a);
                        // GAS `, max`: padding beyond max skips the
                        // alignment entirely.
                        let skip = max.as_ref().and_then(|e| eval_const(e, &mut errors)).is_some_and(|m| pad > m);
                        if !skip {
                            let fill = fill.as_ref().and_then(|e| eval_const(e, &mut errors));
                            let exec = matches!(sections[cur_sect].flags, SectionFlags::Text | SectionFlags::Custom { exec: true, .. });
                            let bytes: Vec<u8> = match fill {
                                Some(f) if backend.default_align_fill() == Some(f as u8) && exec => backend.align_pad(pad, prev_insn.get(&cur_sect).copied().unwrap_or(false), cur_off),
                                Some(f) => vec![f as u8; pad.max(0) as usize],
                                None if exec => backend.align_pad(pad, prev_insn.get(&cur_sect).copied().unwrap_or(false), cur_off),
                                None => vec![0; pad.max(0) as usize],
                            };
                            for b in bytes {
                                sections[cur_sect].data.push(b);
                                cur_off += 1;
                            }
                        }
                        prev_insn.insert(cur_sect, false);
                    }
                    Some(_) => errors.push(AsmError {
                        line: *line,
                        msg: "align must be a power of two".into(),
                    }),
                    None => {}
                }
            }
            Stmt::Org(e, line) => {
                match eval_expr(symbols, undefined, cur_sect, cur_off, e) {
                    // A same-section label operand (`2b+12`) reads as a
                    // section-relative value; patch counts stay within
                    // the section, so the offset is directly comparable.
                    Ok(RValue::SectVal { sect, off, .. }) if sect == cur_sect => {
                        let target = off;
                        let pad = target - cur_off;
                        if pad < 0 && target >= 0 {
                            // GNU as lets `.org` rewind within the
                            // section (the alternative-patch padding
                            // idiom pads then rewinds): truncate the
                            // fill and any fixups in the rewound part.
                            sections[cur_sect].data.truncate(target as usize);
                            fixups.retain(|f: &Fixup| f.section != cur_sect || f.offset < target);
                            cur_off = target;
                        } else if pad < 0 {
                            errors.push(AsmError {
                                line: *line,
                                msg: "org moves the location counter backwards".into(),
                            });
                        } else {
                            emit_fill(sections, cur_sect, &mut cur_off, pad, &[0]);
                        }
                    }
                    Ok(RValue::Const(c)) => {
                        let pad = c - cur_off;
                        if pad < 0 && c >= 0 {
                            sections[cur_sect].data.truncate(c as usize);
                            fixups.retain(|f: &Fixup| f.section != cur_sect || f.offset < c);
                            cur_off = c;
                        } else if pad < 0 {
                            errors.push(AsmError {
                                line: *line,
                                msg: "org moves the location counter backwards".into(),
                            });
                        } else {
                            emit_fill(sections, cur_sect, &mut cur_off, pad, &[0]);
                        }
                    }
                    Ok(_) => errors.push(AsmError {
                        line: *line,
                        msg: "org target must be a constant or a same-section label".into(),
                    }),
                    Err(m) => errors.push(AsmError { line: *line, msg: m }),
                }
            }
            Stmt::Inst4 { items, line } => {
                let exec = matches!(sections[cur_sect].flags, SectionFlags::Text | SectionFlags::Custom { exec: true, .. });
                if exec {
                    sections[cur_sect].align = sections[cur_sect].align.max(4);
                    let pad = pad_to(cur_off, 4);
                    for _ in 0..pad {
                        sections[cur_sect].data.push(0);
                        cur_off += 1;
                    }
                }
                let mut vals: Vec<DataVal> = Vec::new();
                for item in items {
                    match item {
                        DataItem::Str(bytes) => vals.push((None, None, 4, bytes.clone())),
                        DataItem::Expr(e) => match eval_mod_expr(symbols, undefined, cur_sect, cur_off, e) {
                            Ok((kind, v)) => vals.push((Some(v), kind, 4, Vec::new())),
                            Err(m) => errors.push(AsmError { line: *line, msg: m }),
                        },
                    }
                }
                for (v, kind, size, bytes) in vals {
                    match v {
                        None => {
                            let data = &mut sections[cur_sect].data;
                            for b in bytes {
                                data.push(b);
                                cur_off += 1;
                            }
                        }
                        Some(v) => emit_field(
                            sections,
                            cur_sect,
                            &mut cur_off,
                            &mut fixups,
                            v,
                            size,
                            backend.endianness() == object::Endianness::Big,
                            kind,
                        ),
                    }
                }
            }
            Stmt::Data { size, items, line } => {
                let mut vals: Vec<DataVal> = Vec::new();
                for item in items {
                    match item {
                        DataItem::Str(bytes) => vals.push((None, None, *size, bytes.clone())),
                        DataItem::Expr(e) => match eval_mod_expr(symbols, undefined, cur_sect, cur_off, e) {
                            Ok((kind, v)) => vals.push((Some(v), kind, *size, Vec::new())),
                            Err(m) => errors.push(AsmError { line: *line, msg: m }),
                        },
                    }
                }
                for (v, kind, size, bytes) in vals {
                    match v {
                        None => {
                            let data = &mut sections[cur_sect].data;
                            for b in bytes {
                                data.push(b);
                                cur_off += 1;
                            }
                        }
                        Some(v) => emit_field(
                            sections,
                            cur_sect,
                            &mut cur_off,
                            &mut fixups,
                            v,
                            size,
                            backend.endianness() == object::Endianness::Big,
                            kind,
                        ),
                    }
                }
            }
            Stmt::Lleb { signed, items, line } => {
                for e in items {
                    match eval_expr(symbols, undefined, cur_sect, cur_off, e) {
                        Ok(RValue::Const(v)) => {
                            let mut bytes = Vec::new();
                            if *signed {
                                let mut x = v;
                                loop {
                                    let mut b = (x & 0x7f) as u8;
                                    x >>= 7;
                                    let done = (x == 0 && b & 0x40 == 0) || (x == -1 && b & 0x40 != 0);
                                    if !done {
                                        b |= 0x80;
                                    }
                                    bytes.push(b);
                                    if done {
                                        break;
                                    }
                                }
                            } else {
                                let mut x = v as u64;
                                loop {
                                    let mut b = (x & 0x7f) as u8;
                                    x >>= 7;
                                    if x != 0 {
                                        b |= 0x80;
                                    }
                                    bytes.push(b);
                                    if x == 0 {
                                        break;
                                    }
                                }
                            }
                            for b in bytes {
                                sections[cur_sect].data.push(b);
                                cur_off += 1;
                            }
                        }
                        Ok(_) => errors.push(AsmError {
                            line: *line,
                            msg: "leb128 value must be an absolute constant".into(),
                        }),
                        Err(m) => errors.push(AsmError { line: *line, msg: m }),
                    }
                }
            }
            Stmt::Nops { count, max, line } => {
                let count = match eval_expr(symbols, undefined, cur_sect, cur_off, count) {
                    Ok(RValue::Const(n)) => n.max(0),
                    Ok(_) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: ".nops count must be constant".into(),
                        });
                        0
                    }
                    Err(m) => {
                        errors.push(AsmError { line: *line, msg: m });
                        0
                    }
                };
                let max = match max {
                    None => 11,
                    Some(e) => match eval_expr(symbols, undefined, cur_sect, cur_off, e) {
                        Ok(RValue::Const(n)) => n,
                        Ok(_) => {
                            errors.push(AsmError {
                                line: *line,
                                msg: ".nops size must be constant".into(),
                            });
                            11
                        }
                        Err(m) => {
                            errors.push(AsmError { line: *line, msg: m });
                            11
                        }
                    },
                };
                match backend.nops(count, max) {
                    Ok(bytes) => {
                        for b in bytes {
                            sections[cur_sect].data.push(b);
                            cur_off += 1;
                        }
                    }
                    Err(m) => errors.push(AsmError { line: *line, msg: m }),
                }
            }
            Stmt::Reserve { size, count, line } => {
                let evaluated = eval_expr(symbols, undefined, cur_sect, cur_off, count);
                match evaluated {
                    Ok(RValue::Const(n)) if n >= 0 => {
                        let nobits = matches!(sections[cur_sect].flags, SectionFlags::Bss | SectionFlags::TlsBss)
                            || matches!(sections[cur_sect].flags, SectionFlags::Custom { nobits: true, .. });
                        if !nobits {
                            errors.push(AsmError {
                                line: *line,
                                msg: "attempt to reserve space in an initialized section".into(),
                            });
                        } else {
                            // data.len() doubles as the bss size.
                            for _ in 0..n * *size as i64 {
                                sections[cur_sect].data.push(0);
                                cur_off += 1;
                            }
                        }
                    }
                    Ok(_) => errors.push(AsmError {
                        line: *line,
                        msg: "reserve count must be constant".into(),
                    }),
                    Err(m) => errors.push(AsmError { line: *line, msg: m }),
                }
            }
            Stmt::IncBin { path, skip, count, line } => {
                let skip = match eval_expr(symbols, undefined, cur_sect, cur_off, skip) {
                    Ok(RValue::Const(v)) => v.max(0) as usize,
                    Ok(_) | Err(_) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: "incbin skip must be constant".into(),
                        });
                        0
                    }
                };
                let count = match eval_expr(symbols, undefined, cur_sect, cur_off, count) {
                    Ok(RValue::Const(v)) => v.max(0),
                    Ok(_) | Err(_) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: "incbin count must be constant".into(),
                        });
                        i64::MAX
                    }
                };
                match std::fs::read(path.as_str()) {
                    Ok(bytes) => {
                        for b in bytes.into_iter().skip(skip).take(count as usize) {
                            sections[cur_sect].data.push(b);
                            cur_off += 1;
                        }
                    }
                    Err(e) => errors.push(AsmError {
                        line: *line,
                        msg: format!("cannot read `.incbin' file `{path}': {e}"),
                    }),
                }
            }
            Stmt::Times { count, inner, line } => {
                let count = match eval_expr(symbols, undefined, cur_sect, cur_off, count) {
                    // Negative counts clamp to zero (GAS); the kernel's
                    // `.skip -((diff) > 0) * diff` guards emit exactly -1.
                    Ok(RValue::Const(n)) => n.max(0),
                    Ok(_) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: "times count must be constant".into(),
                        });
                        0
                    }
                    Err(m) => {
                        errors.push(AsmError { line: *line, msg: m });
                        0
                    }
                };
                // Inner data items are evaluated once here and repeated.
                let mut vals: Vec<DataVal> = Vec::new();
                if let Stmt::Data { size, items, .. } = inner.as_ref() {
                    for item in items {
                        match item {
                            DataItem::Str(bytes) => vals.push((None, None, *size, bytes.clone())),
                            DataItem::Expr(e) => match eval_mod_expr(symbols, undefined, cur_sect, cur_off, e) {
                                Ok((kind, v)) => vals.push((Some(v), kind, *size, Vec::new())),
                                Err(m) => errors.push(AsmError { line: *line, msg: m }),
                            },
                        }
                    }
                }
                for _ in 0..count {
                    match inner.as_ref() {
                        Stmt::Data { .. } => {
                            for (v, kind, size, bytes) in &vals {
                                match v {
                                    None => {
                                        for b in bytes {
                                            sections[cur_sect].data.push(*b);
                                            cur_off += 1;
                                        }
                                    }
                                    Some(v) => emit_field(
                                        sections,
                                        cur_sect,
                                        &mut cur_off,
                                        &mut fixups,
                                        *v,
                                        *size,
                                        backend.endianness() == object::Endianness::Big,
                                        *kind,
                                    ),
                                }
                            }
                        }
                        Stmt::Reserve { size, .. } => {
                            for _ in 0..*size as i64 {
                                sections[cur_sect].data.push(0);
                                cur_off += 1;
                            }
                        }
                        Stmt::Insn(insn) => {
                            emit_insn(
                                backend,
                                sections,
                                &mut cur_off,
                                cur_sect,
                                &mut fixups,
                                &mut errors,
                                insn,
                                symbols,
                                undefined,
                                0,
                                Some(insn_index),
                                norvc,
                                pic,
                            );
                            insn_index += 1;
                        }
                        _ => errors.push(AsmError {
                            line: *line,
                            msg: "times only supports data, reserve and instructions".into(),
                        }),
                    }
                }
            }
            Stmt::Rept { .. } => unreachable!("deferred rept is spliced before the match"),
            Stmt::Comm { name, size, align, global, line } => {
                let default_align = |n: i64| (1..=63).find(|p| (1i64 << p) >= n).map_or(16, |p| (1i64 << p).min(16));
                let align_explicit = align.is_some();
                let (size, align) = match (eval_expr(symbols, undefined, cur_sect, cur_off, size), align) {
                    (Ok(RValue::Const(n)), a) if n > 0 => (n, a.unwrap_or(default_align(n) as u64) as i64),
                    (Ok(_), _) => {
                        errors.push(AsmError {
                            line: *line,
                            msg: format!("common symbol `{name}' needs a positive size"),
                        });
                        (0, 1)
                    }
                    (Err(m), _) => {
                        errors.push(AsmError { line: *line, msg: m });
                        (0, 1)
                    }
                };
                let i = intern(symbols, name);
                if symbols[i].defined || (symbols[i].extern_ && symbols[i].common.is_none()) {
                    errors.push(AsmError {
                        line: *line,
                        msg: format!("symbol `{name}' redefined"),
                    });
                }
                if *global && !symbols[i].local {
                    // `.comm`: an SHN_COMMON symbol; references resolve
                    // like externs with a zero addend.
                    let sym = &mut symbols[i];
                    sym.defined = true;
                    sym.seen = true;
                    sym.global = true;
                    sym.extern_ = true;
                    sym.common = Some((size.max(0) as u64, align.max(1) as u64));
                    sym.sect = None;
                    sym.value = 0;
                } else {
                    // `.lcomm` (or a `.local` `.comm`): GNU as allocates
                    // these at the end of .bss (deferred commons), not
                    // at the directive point; record for pass-end
                    // allocation. A local `.comm` without an alignment
                    // argument aligns only to the size's low bit.
                    let align = if *global && !align_explicit && size > 0 { (size & -size).max(1) } else { align };
                    let sym = &mut symbols[i];
                    sym.defined = true;
                    sym.seen = true;
                    sym.global = false;
                    sym.size = size;
                    local_comms.push((i, size, align.max(1)));
                }
            }
            Stmt::InsnRaw {
                prefix,
                opcode,
                reg_field,
                rm,
                imm,
                disp_shift,
                force_disp8,
                force_disp32,
                line,
            } => {
                let disp_shift = *disp_shift;
                let start = cur_off;
                // Immediates first (their sizes feed RIP-relative layout).
                let mut imm_items: Vec<ImmItem> = Vec::new();
                let mut imm_total: usize = 0;
                for (e, hint) in imm.iter() {
                    match eval_expr(symbols, undefined, cur_sect, cur_off, e) {
                        Ok(RValue::Const(v)) => {
                            let sz = hint.map(|h| (h & 0x7f) as usize).unwrap_or_else(|| {
                                if (-128..=255).contains(&v) {
                                    1
                                } else if (-32768..=65535).contains(&v) {
                                    2
                                } else if v >= i32::MIN as i64 && v <= u32::MAX as i64 {
                                    4
                                } else {
                                    8
                                }
                            });
                            imm_items.push((Some(v), None, sz, None));
                            imm_total += sz;
                        }
                        Ok(v) => {
                            let sz = hint.map(|h| (h & 0x7f) as usize).unwrap_or(4);
                            let signed = hint.map(|h| h & 0x80 != 0);
                            imm_items.push((None, Some(v), sz, signed));
                            imm_total += sz;
                        }
                        Err(m) => errors.push(AsmError { line: *line, msg: m }),
                    }
                }
                let imm_size = imm_total;
                for b in prefix.iter().chain(opcode.iter()) {
                    sections[cur_sect].data.push(*b);
                    cur_off += 1;
                }
                if let Some(rm) = rm {
                    match rm {
                        RawRm::Reg(id) => {
                            let m = 0xc0 | (reg_field << 3) | (crate::insns_gen::REGS[*id as usize].val as u8 & 7);
                            sections[cur_sect].data.push(m);
                            cur_off += 1;
                        }
                        RawRm::Mem {
                            base,
                            index,
                            scale,
                            disp,
                            rel,
                            force_sib,
                        } => {
                            let bv = base.map(|id| crate::insns_gen::REGS[id as usize].val);
                            let iv = index.map(|id| crate::insns_gen::REGS[id as usize].val);
                            let evald = eval_expr(symbols, undefined, cur_sect, cur_off, disp);
                            let known: Option<i64> = match &evald {
                                Ok(RValue::Const(v)) => Some(*v),
                                Ok(RValue::SectVal { sect, off, .. }) if *sect == cur_sect => Some(*off),
                                _ => None,
                            };
                            let addr32 = prefix.contains(&0x67);
                            // (modrm, sib, disp_size, rip_rel_field)
                            let (modrm, sib, disp_size): (u8, Option<u8>, usize) = if *rel && base.is_none() && index.is_none() {
                                ((reg_field << 3) | 5, None, 4)
                            } else if base.is_none() && index.is_none() {
                                if addr32 {
                                    ((reg_field << 3) | 5, None, 4)
                                } else {
                                    ((reg_field << 3) | 4, Some(0x25), 4)
                                }
                            } else {
                                let base_rm = bv.map_or(5, |b| (b & 7) as u8);
                                let need_sib = index.is_some() || base.is_none() || base_rm == 4 || *force_sib;
                                let (mod_, dsize) = if base.is_none() {
                                    (0u8, 4usize)
                                } else if let Some(v) = known {
                                    if *force_disp32 {
                                        (2, 4)
                                    } else if (((v >> disp_shift) as i8 as i64) << disp_shift) == v {
                                        if v == 0 && bv.is_some_and(|b| b & 7 != 5) && !*force_disp8 { (0, 0) } else { (1, 1) }
                                    } else {
                                        (2, 4)
                                    }
                                } else if *force_disp8 {
                                    (1, 1)
                                } else {
                                    (2, 4)
                                };
                                let sib = if need_sib {
                                    let sc = match scale {
                                        1 => 0u8,
                                        2 => 1,
                                        4 => 2,
                                        _ => 3,
                                    };
                                    let ib = iv.map_or(4, |i| (i & 7) as u8);
                                    let bb = bv.map_or(5, |b| (b & 7) as u8);
                                    Some((sc << 6) | (ib << 3) | bb)
                                } else {
                                    None
                                };
                                let rm_bits = if need_sib { 4 } else { base_rm };
                                ((mod_ << 6) | (reg_field << 3) | rm_bits, sib, if base.is_none() { 4 } else { dsize })
                            };
                            sections[cur_sect].data.push(modrm);
                            cur_off += 1;
                            if let Some(s) = sib {
                                sections[cur_sect].data.push(s);
                                cur_off += 1;
                            }
                            if disp_size > 0 {
                                let at = (cur_off - start) as u32;
                                match (&evald, known) {
                                    (Ok(RValue::Const(v)), _) => {
                                        let dv = if disp_size == 1 { v >> disp_shift } else { *v };
                                        for i in 0..disp_size {
                                            sections[cur_sect].data.push((dv >> (i * 8)) as u8);
                                            cur_off += 1;
                                        }
                                    }
                                    (Ok(_), Some(v)) if !*rel => {
                                        let dv = if disp_size == 1 { v >> disp_shift } else { v };
                                        for i in 0..disp_size {
                                            sections[cur_sect].data.push((dv >> (i * 8)) as u8);
                                            cur_off += 1;
                                        }
                                    }
                                    (Ok(RValue::SectVal { sect, off, .. }), Some(v)) if *rel => {
                                        let _ = sect;
                                        let total = (cur_off - start) + disp_size as i64 + imm_size as i64;
                                        let field = v - start - total;
                                        for i in 0..disp_size {
                                            sections[cur_sect].data.push((field >> (i * 8)) as u8);
                                            cur_off += 1;
                                        }
                                        let _ = off;
                                    }
                                    (Ok(v), _) => {
                                        let rel_base = ((cur_off - start) as usize + disp_size + imm_size) as u32;
                                        insn_raw_fixup(
                                            &mut fixups,
                                            sections.as_mut_slice(),
                                            cur_sect,
                                            &mut cur_off,
                                            *v,
                                            disp_size as u8,
                                            *rel,
                                            at,
                                            rel_base,
                                            0,
                                            false,
                                        );
                                    }
                                    (Err(m), _) => {
                                        errors.push(AsmError { line: *line, msg: m.clone() });
                                        for _ in 0..disp_size {
                                            sections[cur_sect].data.push(0);
                                            cur_off += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (imm_const, imm_val, sz, signed) in imm_items {
                    if let Some(v) = imm_const {
                        for i in 0..sz {
                            sections[cur_sect].data.push((v >> (i * 8)) as u8);
                            cur_off += 1;
                        }
                    } else if let Some(v) = imm_val {
                        let at = (cur_off - start) as u32;
                        let (field_kind, rel32s) = match signed {
                            Some(s) => (2, s),
                            None => (0, false),
                        };
                        insn_raw_fixup(&mut fixups, sections.as_mut_slice(), cur_sect, &mut cur_off, v, sz as u8, false, at, at, field_kind, rel32s);
                    }
                }
                prev_insn.insert(cur_sect, true);
            }
            Stmt::Insn(insn) => {
                if let Insn::Aarch64(a) = insn {
                    for op in &a.operands {
                        if let crate::aarch64::Operand::LitPool(e) = op {
                            // GNU as sizes the entry by the destination:
                            // 4 bytes for `ldr w`, 8 for `ldr x`.
                            let size = match a.operands.first() {
                                Some(crate::aarch64::Operand::Reg(r)) => {
                                    if r.wide {
                                        8
                                    } else {
                                        4
                                    }
                                }
                                Some(crate::aarch64::Operand::VecReg(_, szlog)) => 1u8 << szlog,
                                _ => 8,
                            };
                            pools.push((crate::aarch64::pool_sym_name(a.line, e), e.clone(), cur_sect, size));
                        }
                    }
                }
                if bundle_mode {
                    // `.bundle_align_mode`: pad so no instruction
                    // crosses a bundle boundary (length estimated by
                    // encoding ahead, as for `.bundle_lock`).
                    let tab = SymTab { syms: symbols, undefined };
                    let ctx = EvalCtx {
                        cur_sect,
                        cur_off,
                        syms: &tab,
                        optimistic: true,
                        unknown_hit: None,
                        norvc,
                        pic,
                    };
                    let relax_state = force_long.get(&insn_index).copied().unwrap_or(0);
                    if let Ok(e) = backend.encode(insn, &ctx, relax_state) {
                        let pos = cur_off.rem_euclid(bundle_align);
                        let len = e.bytes.len() as i64;
                        if pos + len > bundle_align {
                            let pad = bundle_align - pos;
                            let bytes = backend.align_pad(pad, prev_before, cur_off);
                            sections[cur_sect].data.extend_from_slice(&bytes);
                            cur_off += bytes.len() as i64;
                        }
                    }
                }
                emit_insn(
                    backend,
                    sections,
                    &mut cur_off,
                    cur_sect,
                    &mut fixups,
                    &mut errors,
                    insn,
                    symbols,
                    undefined,
                    force_long.get(&insn_index).copied().unwrap_or(0),
                    Some(insn_index),
                    norvc,
                    pic,
                );
                insn_index += 1;
            }
        }
        stmt_idx += 1;
    }

    // Allocate deferred local commons at the end of .bss.
    if !local_comms.is_empty() {
        let bss = ensure_section(sections, ".bss", SectionFlags::Bss);
        for (i, size, align) in local_comms {
            let pad = pad_to(sections[bss].data.len() as i64, align);
            for _ in 0..pad {
                sections[bss].data.push(0);
            }
            let sym = &mut symbols[i];
            sym.sect = Some(bss);
            sym.value = sections[bss].data.len() as i64;
            for _ in 0..size {
                sections[bss].data.push(0);
            }
        }
    }

    // Append literal pools at the end of each referencing section,
    // each entry aligned to (and sized by) its destination width
    // (GNU as layout). Pool symbols defined here carry their offsets
    // into the next pass, where the `ldr` literal fixups resolve
    // against them.
    {
        let mut seen: Vec<String> = Vec::new();
        let mut sects: Vec<usize> = Vec::new();
        for (_, _, sect, _) in &pools {
            if !sects.contains(sect) {
                sects.push(*sect);
            }
        }
        for sect in sects {
            let mut off = sections[sect].data.len() as i64;
            for (name, expr, s, size) in &pools {
                if *s != sect || seen.contains(name) {
                    continue;
                }
                let align = *size as i64;
                for _ in 0..(-off).rem_euclid(align) {
                    sections[sect].data.push(0);
                    off += 1;
                }
                seen.push(name.clone());
                let i = intern(symbols, name);
                symbols[i].defined = true;
                symbols[i].seen = true;
                symbols[i].extern_ = false;
                symbols[i].sect = Some(sect);
                symbols[i].value = off;
                symbols[i].alias_of = None;
                match eval_expr(symbols, undefined, sect, off, expr) {
                    Ok(v) => emit_field(sections, sect, &mut off, &mut fixups, v, *size, backend.endianness() == object::Endianness::Big, None),
                    Err(m) => errors.push(AsmError { line: 0, msg: m }),
                }
            }
        }
    }

    (fixups, errors)
}

fn pad_to(off: i64, align: i64) -> i64 {
    (-off).rem_euclid(align)
}

/// Evaluate one expression against the current symbol table. Optimistic:
/// a forward reference uses the previous pass's value as an estimate.
fn eval_expr(syms: &[Symbol], undefined: &RefCell<Vec<String>>, cur_sect: usize, cur_off: i64, e: &Expr) -> Result<RValue, String> {
    let tab = SymTab { syms, undefined };
    let ctx = EvalCtx {
        cur_sect,
        cur_off,
        syms: &tab,
        optimistic: true,
        unknown_hit: None,
        norvc: false,
        pic: false,
    };
    e.eval(&ctx)
}

fn eval_mod_expr(syms: &[Symbol], undefined: &RefCell<Vec<String>>, cur_sect: usize, cur_off: i64, e: &Expr) -> Result<(Option<ModKind>, RValue), String> {
    let tab = SymTab { syms, undefined };
    let ctx = EvalCtx {
        cur_sect,
        cur_off,
        syms: &tab,
        optimistic: true,
        unknown_hit: None,
        norvc: false,
        pic: false,
    };
    // `@SIZE`: local symbols fold to their `.size` value; global,
    // weak, extern and common symbols keep a SIZE relocation.
    let (rewritten, size_reloc) = crate::expr::rewrite_size(e, |name| {
        syms.iter()
            .find(|s| s.name == name)
            .map(|s| if !s.global && !s.weak { Some(s.size) } else { None })
    });
    let (kind, stripped) = rewritten.strip_mod();
    let kind = if size_reloc { Some(ModKind::Size) } else { kind };
    Ok((kind, stripped.eval(&ctx)?))
}

fn emit_fill(sections: &mut [Section], sect: usize, cur_off: &mut i64, mut pad: i64, pattern: &[u8]) {
    let pattern: &[u8] = match sections[sect].flags {
        SectionFlags::Text | SectionFlags::Custom { exec: true, .. } => pattern,
        _ => &[0],
    };
    let mut i = 0;
    while pad > 0 {
        sections[sect].data.push(pattern[i % pattern.len()]);
        *cur_off += 1;
        pad -= 1;
        i += 1;
    }
}

/// Manual fixup for `.insn` fields (tagged with a dummy instruction
/// index so instruction-field reloc types apply).
#[allow(clippy::too_many_arguments)]
fn insn_raw_fixup(
    fixups: &mut Vec<Fixup>,
    sections: &mut [Section],
    cur_sect: usize,
    cur_off: &mut i64,
    val: RValue,
    size: u8,
    pcrel: bool,
    at: u32,
    rel_base: u32,
    field_kind: u8,
    rel32s: bool,
) {
    fixups.push(Fixup {
        section: cur_sect,
        offset: *cur_off,
        at,
        size,
        val,
        pcrel,
        rel_base,
        layout: FieldLayout::Flat,
        insn: Some(usize::MAX),
        field_kind,
        rel32s,
    });
    for _ in 0..size {
        sections[cur_sect].data.push(0);
        *cur_off += 1;
    }
}

/// Emits one data field of `size` bytes, recording a fixup when the value
/// is not a plain constant. Constants land in target byte order.
fn emit_field(sections: &mut [Section], sect: usize, cur_off: &mut i64, fixups: &mut Vec<Fixup>, val: RValue, size: u8, big_endian: bool, kind: Option<ModKind>) {
    let data = &mut sections[sect].data;
    match &val {
        RValue::Const(v) => {
            for i in 0..size as u16 {
                let shift = if big_endian { (size as u16 - 1 - i) * 8 } else { i * 8 };
                data.push((v >> shift) as u8);
            }
        }
        v => {
            fixups.push(Fixup {
                section: sect,
                offset: *cur_off,
                at: 0,
                size,
                val: *v,
                pcrel: false,
                rel_base: 0,
                layout: kind.map(FieldLayout::X86Mod).unwrap_or(FieldLayout::Flat),
                insn: None,
                field_kind: 0,
                rel32s: false,
            });
            for _ in 0..size {
                data.push(0);
            }
        }
    }
    *cur_off += size as i64;
}

#[allow(clippy::too_many_arguments)]
fn emit_insn(
    backend: &dyn Backend,
    sections: &mut [Section],
    cur_off: &mut i64,
    cur_sect: usize,
    fixups: &mut Vec<Fixup>,
    errors: &mut Vec<AsmError>,
    insn: &Insn,
    symbols: &[Symbol],
    undefined: &RefCell<Vec<String>>,
    relax_state: u8,
    insn_index: Option<usize>,
    norvc: bool,
    pic: bool,
) {
    let tab = SymTab { syms: symbols, undefined };
    let ctx = EvalCtx {
        cur_sect,
        cur_off: *cur_off,
        syms: &tab,
        optimistic: true,
        unknown_hit: None,
        norvc,
        pic,
    };
    let encoded = backend.encode(insn, &ctx, relax_state);
    match encoded {
        Ok(encoded) => {
            let start = *cur_off;
            for f in encoded.fixups {
                fixups.push(Fixup {
                    section: cur_sect,
                    offset: start + f.at as i64,
                    at: f.at as u32,
                    size: f.size,
                    val: f.val,
                    pcrel: f.pcrel,
                    rel_base: f.rel_base,
                    layout: f.layout,
                    insn: insn_index,
                    field_kind: f.field_kind,
                    rel32s: f.rel32s,
                });
            }
            for b in encoded.bytes {
                sections[cur_sect].data.push(b);
                *cur_off += 1;
            }
        }
        Err(m) => errors.push(AsmError { line: insn.line(), msg: m }),
    }
}
